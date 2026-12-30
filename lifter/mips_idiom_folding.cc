#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"
#include "absl/types/span.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "lifter/mips_idiom_utils.h"
#include "lifter/rtl_cfg_utils.h"

namespace rom_nom_nom::lifter {
namespace {

bool IsReturnParallelTop(const RtlExpr& expr) {
  return expr.op == RtlOp::kParallel && !expr.children.empty() &&
         expr.children[0].op == RtlOp::kReturn;
}

const RtlExpr* GetSeqOrCondJumpIfThenElse(const RtlExpr& expr) {
  if (expr.op == RtlOp::kSequence && !expr.children.empty() &&
      expr.children[0].op == RtlOp::kJumpInsn && !expr.children[0].children.empty()) {
    return GetCondJumpIfThenElse(expr.children[0].children[0]);
  }
  return GetCondJumpIfThenElse(expr);
}

std::vector<MipsHardRegSet> ComputeBlockHardRegLiveAfter(
    const RtlControlFlowGraph& cfg, size_t b, const std::vector<RtlPatternAndNotes>& insns,
    bool gp64, bool fp64,
    const std::optional<RtlPatternAndNotes>* epilogue_delay_override = nullptr,
    bool compute_live_in_when_sideband_empty = false, bool include_unannotated_call_arg_uses = true,
    const std::vector<MipsHardRegSet>* live_in_override = nullptr) {
  MipsHardRegSet cur_live;
  const auto& blk = cfg.rpo_blocks[b];
  if (blk.successors.empty()) {
    cur_live.Set(29);
    cur_live.Set(31);
    if (cfg.sideband.frame_pointer_needed) {
      cur_live.Set(30);
    }
    if (epilogue_delay_override != nullptr && epilogue_delay_override->has_value()) {
      MipsHardRegSet ep_defs;
      MipsHardRegSet ep_uses;
      CollectHardRegDefsAndUses((*epilogue_delay_override)->pattern, gp64, fp64, &ep_defs,
                                &ep_uses);
      cur_live.AndNot(ep_defs);
      cur_live.Or(ep_uses);
    } else if (cfg.sideband.epilogue_delay_pattern.has_value() &&
               !cfg.sideband.epilogue_delay_pattern->empty()) {
      auto ep = ParsePatternAndNotes(*cfg.sideband.epilogue_delay_pattern);
      if (ep.ok()) {
        MipsHardRegSet ep_defs;
        MipsHardRegSet ep_uses;
        CollectHardRegDefsAndUses(ep->pattern, gp64, fp64, &ep_defs, &ep_uses);
        cur_live.AndNot(ep_defs);
        cur_live.Or(ep_uses);
      }
    }
  } else if (live_in_override != nullptr) {
    for (size_t succ : blk.successors) {
      if (succ < live_in_override->size()) {
        cur_live.Or((*live_in_override)[succ]);
      }
    }
  } else if (!cfg.sideband.basic_block_live_at_start.empty()) {
    for (size_t succ : blk.successors) {
      auto it = cfg.sideband.basic_block_live_at_start.find(static_cast<int>(succ));
      if (it != cfg.sideband.basic_block_live_at_start.end()) {
        for (int r : it->second) {
          cur_live.Set(r);
        }
      }
    }
  } else if (compute_live_in_when_sideband_empty) {
    const std::vector<MipsHardRegSet> computed_live_in = ComputeHardRegLiveIn(cfg, gp64, fp64);
    for (size_t succ : blk.successors) {
      if (succ < computed_live_in.size()) {
        cur_live.Or(computed_live_in[succ]);
      }
    }
  }

  std::vector<MipsHardRegSet> live_after(insns.size());
  for (size_t idx = insns.size(); idx > 0; --idx) {
    const size_t i = idx - 1;
    live_after[i] = cur_live;
    const RtlExpr& pat = insns[i].pattern;
    if (pat.op == RtlOp::kNote) {
      continue;
    }
    if (pat.op == RtlOp::kSequence && pat.children.size() >= 2 &&
        !pat.children[0].children.empty() && !pat.children[1].children.empty()) {
      MipsHardRegSet head_defs;
      MipsHardRegSet head_uses;
      CollectHardRegDefsAndUses(pat.children[0].children[0], gp64, fp64, &head_defs, &head_uses);
      const bool is_call_seq =
          pat.children[0].op == RtlOp::kCallInsn || ContainsCallInExpr(pat.children[0].children[0]);
      if (is_call_seq) {
        auto sub0 = RtlPatternAndNotes::FromSequenceSubInsn(pat.children[0]);
        if (sub0.ok() && sub0->has_explicit_call_fusage) {
          ApplyCallClobbersAndUses(*sub0, gp64, fp64, &head_defs, &head_uses,
                                   include_unannotated_call_arg_uses);
        } else {
          ApplyCallClobbersAndUses(insns[i], gp64, fp64, &head_defs, &head_uses,
                                   include_unannotated_call_arg_uses);
        }
      }
      MipsHardRegSet slot_defs;
      MipsHardRegSet slot_uses;
      CollectHardRegDefsAndUses(pat.children[1].children[0], gp64, fp64, &slot_defs, &slot_uses);
      if (is_call_seq) {
        cur_live.AndNot(head_defs);
        cur_live.Or(head_uses);
        cur_live.AndNot(slot_defs);
        cur_live.Or(slot_uses);
      } else {
        cur_live.AndNot(slot_defs);
        cur_live.Or(slot_uses);
        cur_live.AndNot(head_defs);
        cur_live.Or(head_uses);
      }
      cur_live.Clear(0);
      continue;
    }
    MipsHardRegSet defs;
    MipsHardRegSet uses;
    CollectHardRegDefsAndUses(pat, gp64, fp64, &defs, &uses);
    if (ContainsCallInExpr(pat)) {
      ApplyCallClobbersAndUses(insns[i], gp64, fp64, &defs, &uses,
                               include_unannotated_call_arg_uses);
    }
    cur_live.AndNot(defs);
    cur_live.Or(uses);
    cur_live.Clear(0);
  }
  return live_after;
}

int PickDeadCallerSavedGpr(const MipsHardRegSet& live_after, const MipsHardRegSet& forbidden) {
  static constexpr int kCallerSavedGprs[] = {
      2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 24, 25,
  };
  for (int r : kCallerSavedGprs) {
    if (!live_after.Test(r) && !forbidden.Test(r)) {
      return r;
    }
  }
  return -1;
}

// Mirrors `local-alloc.c:1266-1296` (`combine_regs`): returns true iff `regno`
// appears as a register/subreg operand in `expr` outside any `MEM` address
// subtree (MIPS has no `"p"` address-operand constraints, so `MEM` base regs
// never trigger `combine_regs`).
bool ExprUsesRegOutsideMem(const RtlExpr& expr, int regno) {
  if (expr.op == RtlOp::kMem) {
    return false;
  }
  if (expr.op == RtlOp::kSubreg && expr.children.size() == 1 &&
      expr.children[0].op == RtlOp::kReg && !expr.children[0].IsArgPointerReg()) {
    const int base = expr.children[0].RegNo();
    const int sub_r = base + static_cast<int>(expr.int_val);
    const int nregs =
        std::max(1, HardRegModeSpan(sub_r, expr.mode, /*gp64=*/false, /*fp64=*/false));
    return regno >= sub_r && regno < sub_r + nregs;
  }
  if (expr.op == RtlOp::kReg) {
    if (expr.IsArgPointerReg()) {
      return false;
    }
    const int base = expr.RegNo();
    const int nregs = std::max(1, HardRegModeSpan(base, expr.mode, /*gp64=*/false, /*fp64=*/false));
    return regno >= base && regno < base + nregs;
  }
  for (const RtlExpr& ch : expr.children) {
    if (ExprUsesRegOutsideMem(ch, regno)) {
      return true;
    }
  }
  return false;
}

// Per `optabs.c:2485-2525` (`emit_no_conflict_block`) and `local-alloc.c:1317-1352`
// (`combine_regs`), when a live single-word GPR `src` later feeds an overlapping
// `extendsidi2` (`move dl, src; sra dh, src, 31` with `dh == src || dl == src`),
// `local-alloc` ties `src` and `(reg:DI dh)` into a single 2-word `DImode` qty
// spanning `src`'s entire lifetime, so both `dh` and `dl` are occupied while
// `src` is live and cannot be chosen as an unused `match_scratch` clobber.
void MarkForwardOverlapExtendsidi2PartnerRegsForbidden(absl::Span<const RtlPatternAndNotes> insns,
                                                       size_t start_idx,
                                                       const MipsHardRegSet& live_after_at_start,
                                                       MipsHardRegSet* forbidden) {
  if (forbidden == nullptr) {
    return;
  }
  MipsHardRegSet still_live = live_after_at_start;
  for (size_t k = start_idx + 1; k < insns.size(); ++k) {
    const RtlExpr& pat = insns[k].pattern;
    int dl = -1;
    int src = -1;
    if (pat.IsSet() && IsPlainSiGpr(pat.SetDest(), &dl) && IsPlainSiGpr(pat.SetSrc(), &src) &&
        still_live.Test(src) && (dl % 2) == 1 && IsValidGp32DiPair(dl - 1)) {
      const int dh = dl - 1;
      if (dh == src || dl == src) {
        for (size_t m = k + 1; m < insns.size(); ++m) {
          const RtlExpr& mpat = insns[m].pattern;
          if (ContainsCallInExpr(mpat) || mpat.op == RtlOp::kSequence) {
            break;
          }
          int m_dst = -1;
          int m_src = -1;
          if (mpat.IsSet() && IsPlainSiGpr(mpat.SetDest(), &m_dst) && m_dst == dh &&
              mpat.SetSrc().op == RtlOp::kAshiftrt && mpat.SetSrc().children.size() == 2 &&
              IsPlainSiGpr(mpat.SetSrc().children[0], &m_src) && (m_src == src || m_src == dl) &&
              mpat.SetSrc().children[1].IsConstInt() && mpat.SetSrc().children[1].int_val == 31) {
            forbidden->Set(dh);
            forbidden->Set(dl);
            break;
          }
          MipsHardRegSet m_defs;
          MipsHardRegSet m_uses;
          CollectHardRegDefsAndUses(mpat, /*gp64=*/false, /*fp64=*/false, &m_defs, &m_uses);
          if (m_defs.Test(src) || m_defs.Test(dh) || m_defs.Test(dl)) {
            break;
          }
        }
      }
    }
    MipsHardRegSet defs;
    MipsHardRegSet uses;
    CollectHardRegDefsAndUses(pat, /*gp64=*/false, /*fp64=*/false, &defs, &uses);
    if (ContainsCallInExpr(pat)) {
      ApplyCallClobbersAndUses(insns[k], /*gp64=*/false, /*fp64=*/false, &defs, &uses);
    } else {
      // Mirrors `local-alloc.c:1211-1297, 1855-1880` (`combine_regs`) and
      // `config/mips/mips.md:1285-1308, 1335-1358` (`divmodsi4`/`udivmodsi4`):
      // a non-earlyclobber `SImode` RMW instruction tying a dying register
      // input (never a `MEM` base pointer) to `recog_operand[0]` (`children[0]`
      // dest on `PARALLEL`) preserves `dst_r`'s quantity chain into a later
      // overlapping `extendsidi2`.
      const RtlExpr* sset = nullptr;
      if (pat.IsSet()) {
        sset = &pat;
      } else if (pat.op == RtlOp::kParallel && !pat.children.empty() && pat.children[0].IsSet()) {
        size_t clobber_start = 1;
        if (pat.children.size() >= 2 && pat.children[1].IsSet()) {
          const RtlOp op0 = pat.children[0].SetSrc().op;
          const RtlOp op1 = pat.children[1].SetSrc().op;
          if ((op0 == RtlOp::kDiv && op1 == RtlOp::kMod) ||
              (op0 == RtlOp::kUdiv && op1 == RtlOp::kUmod)) {
            clobber_start = 2;
          }
        }
        bool only_clobbers_rest = true;
        for (size_t ci = clobber_start; ci < pat.children.size(); ++ci) {
          if (pat.children[ci].op != RtlOp::kClobber) {
            only_clobbers_rest = false;
            break;
          }
        }
        if (only_clobbers_rest) {
          sset = &pat.children[0];
        }
      }
      int dst_r = -1;
      if (sset != nullptr && IsPlainSiGpr(sset->SetDest(), &dst_r) &&
          sset->SetSrc().op != RtlOp::kFfs && sset->SetSrc().op != RtlOp::kUnspec &&
          still_live.Test(dst_r) && ExprUsesRegOutsideMem(sset->SetSrc(), dst_r)) {
        defs.Clear(dst_r);
      }
    }
    still_live.AndNot(defs);
  }
}

RtlExpr MakeDiConstDouble(int64_t lo_word, int64_t hi_word) {
  RtlExpr cd;
  cd.op = RtlOp::kConstDouble;
  cd.mode = RtlMachineMode::kNone;
  cd.children = {RtlExpr::MakeConstInt(0)};
  cd.int_val = lo_word;
  cd.int_val_high = hi_word;
  return cd;
}

RtlPatternAndNotes MakeFoldedInsn(RtlExpr pattern, bool mark_newly_folded_sentinel) {
  RtlPatternAndNotes pn;
  pn.pattern = std::move(pattern);
  if (mark_newly_folded_sentinel) {
    pn.reg_notes.push_back(RtlRegNote{.kind = RtlMachineMode::kVoid, .datum = RtlExpr::MakeNil()});
  }
  return pn;
}

bool IsBarrierForFolding(const RtlExpr& pat) {
  return pat.op == RtlOp::kNote || pat.op == RtlOp::kUse || pat.op == RtlOp::kClobber ||
         pat.op == RtlOp::kSequence || IsAnyJumpOrReturnTopExpr(pat) || ContainsCallInExpr(pat) ||
         ExprHasVolatileOrAsm(pat);
}

bool TryMatchAddrPlusFour(const RtlExpr& addr0, const RtlExpr& addr4, int* out_base_reg,
                          int64_t* out_offset) {
  if (out_base_reg != nullptr) {
    *out_base_reg = -1;
  }
  if (out_offset != nullptr) {
    *out_offset = 0;
  }
  int b0 = -1;
  if (IsPlainSiGpr(addr0, &b0)) {
    int b4 = -1;
    if (addr4.op == RtlOp::kPlus && addr4.mode == RtlMachineMode::kSi &&
        addr4.children.size() == 2 && IsPlainSiGpr(addr4.children[0], &b4) && b4 == b0 &&
        addr4.children[1].IsConstInt() && addr4.children[1].int_val == 4) {
      if (out_base_reg != nullptr) {
        *out_base_reg = b0;
      }
      return true;
    }
    return false;
  }
  if (addr0.op == RtlOp::kPlus && addr0.mode == RtlMachineMode::kSi && addr0.children.size() == 2 &&
      IsPlainSiGpr(addr0.children[0], &b0) && addr0.children[1].IsConstInt()) {
    const int64_t off0 = addr0.children[1].int_val;
    int b4 = -1;
    if (off0 + 4 == 0 && IsPlainSiGpr(addr4, &b4) && b4 == b0) {
      if (out_base_reg != nullptr) {
        *out_base_reg = b0;
      }
      if (out_offset != nullptr) {
        *out_offset = off0;
      }
      return true;
    }
    if (addr4.op == RtlOp::kPlus && addr4.mode == RtlMachineMode::kSi &&
        addr4.children.size() == 2 && IsPlainSiGpr(addr4.children[0], &b4) && b4 == b0 &&
        addr4.children[1].IsConstInt() && addr4.children[1].int_val == off0 + 4) {
      if (out_base_reg != nullptr) {
        *out_base_reg = b0;
      }
      if (out_offset != nullptr) {
        *out_offset = off0;
      }
      return true;
    }
    return false;
  }
  if (addr0.op == RtlOp::kSymbolRef && addr0.mode == RtlMachineMode::kSi) {
    return addr4.op == RtlOp::kConst && addr4.mode == RtlMachineMode::kSi &&
           addr4.children.size() == 1 && addr4.children[0].op == RtlOp::kPlus &&
           addr4.children[0].mode == RtlMachineMode::kSi &&
           addr4.children[0].children.size() == 2 &&
           addr4.children[0].children[0].op == RtlOp::kSymbolRef &&
           addr4.children[0].children[0].str_val == addr0.str_val &&
           addr4.children[0].children[1].IsConstInt() && addr4.children[0].children[1].int_val == 4;
  }
  if (addr0.op == RtlOp::kConst && addr0.mode == RtlMachineMode::kSi &&
      addr0.children.size() == 1 && addr0.children[0].op == RtlOp::kPlus &&
      addr0.children[0].mode == RtlMachineMode::kSi && addr0.children[0].children.size() == 2 &&
      addr0.children[0].children[0].op == RtlOp::kSymbolRef &&
      addr0.children[0].children[1].IsConstInt()) {
    const std::string& sym = addr0.children[0].children[0].str_val;
    const int64_t off0 = addr0.children[0].children[1].int_val;
    if (off0 + 4 == 0 && addr4.op == RtlOp::kSymbolRef && addr4.str_val == sym) {
      return true;
    }
    if (addr4.op == RtlOp::kConst && addr4.mode == RtlMachineMode::kSi &&
        addr4.children.size() == 1 && addr4.children[0].op == RtlOp::kPlus &&
        addr4.children[0].children.size() == 2 &&
        addr4.children[0].children[0].op == RtlOp::kSymbolRef &&
        addr4.children[0].children[0].str_val == sym &&
        addr4.children[0].children[1].IsConstInt() &&
        addr4.children[0].children[1].int_val == off0 + 4) {
      return true;
    }
  }
  return false;
}

bool MatchMovstrLoad(const RtlExpr& pat, int* out_reg, int* out_base, int64_t* out_off,
                     int* out_width) {
  if (!pat.IsSet() || !IsPlainSiGpr(pat.SetDest(), out_reg) || *out_reg < 1 || *out_reg > 25) {
    return false;
  }
  const RtlExpr& src = pat.SetSrc();
  if (src.IsMem() && src.mode == RtlMachineMode::kSi && !src.flags.volatil &&
      !src.flags.in_struct && src.children.size() == 1 &&
      ExtractBasePlusConstAddr(src.children[0], out_base, out_off)) {
    *out_width = 4;
    return *out_reg != *out_base;
  }
  if (src.op == RtlOp::kSignExtend && src.mode == RtlMachineMode::kSi && src.children.size() == 1 &&
      src.children[0].IsMem() && !src.children[0].flags.volatil &&
      !src.children[0].flags.in_struct && src.children[0].children.size() == 1 &&
      ExtractBasePlusConstAddr(src.children[0].children[0], out_base, out_off)) {
    if (src.children[0].mode == RtlMachineMode::kHi) {
      *out_width = 2;
      return *out_reg != *out_base;
    }
    if (src.children[0].mode == RtlMachineMode::kQi) {
      *out_width = 1;
      return *out_reg != *out_base;
    }
  }
  return false;
}

RtlExpr MakeMovstrsiAddr(int base_reg, int64_t base_off) {
  RtlExpr base = RtlExpr::MakeReg(RtlMachineMode::kSi, base_reg);
  if (base_reg == 30) {
    // Mirrors `config/mips/mips.h` (`REGISTER_NAMES`): hard frame pointer reg 30
    // prints as `$fp` in post-reload RTL (`print-rtl.c:33-41`).
    base.str_val = "$fp";
  }
  if (base_off == 0) {
    return base;
  }
  return RtlExpr::MakeBinary(RtlOp::kPlus, RtlMachineMode::kSi, std::move(base),
                             RtlExpr::MakeConstInt(base_off));
}

RtlExpr MakeMovstrsiParallelWithAddrs(RtlExpr dst_addr, RtlExpr src_addr, const int temps[4],
                                      int64_t total_bytes, int align, int split_kind) {
  return RtlExpr::MakeParallel({
      RtlExpr::MakeSet(RtlExpr::MakeMem(RtlMachineMode::kBlk, std::move(dst_addr)),
                       RtlExpr::MakeMem(RtlMachineMode::kBlk, std::move(src_addr))),
      RtlExpr::MakeClobber(RtlExpr::MakeReg(RtlMachineMode::kSi, temps[0])),
      RtlExpr::MakeClobber(RtlExpr::MakeReg(RtlMachineMode::kSi, temps[1])),
      RtlExpr::MakeClobber(RtlExpr::MakeReg(RtlMachineMode::kSi, temps[2])),
      RtlExpr::MakeClobber(RtlExpr::MakeReg(RtlMachineMode::kSi, temps[3])),
      RtlExpr::MakeUse(RtlExpr::MakeConstInt(total_bytes)),
      RtlExpr::MakeUse(RtlExpr::MakeConstInt(align)),
      RtlExpr::MakeUse(RtlExpr::MakeConstInt(split_kind)),
  });
}

RtlExpr MakeMovstrsiParallel(int dst_base, int64_t dst_base_off, int src_base, int64_t src_base_off,
                             const int temps[4], int64_t total_bytes, int align, int split_kind) {
  return MakeMovstrsiParallelWithAddrs(MakeMovstrsiAddr(dst_base, dst_base_off),
                                       MakeMovstrsiAddr(src_base, src_base_off), temps, total_bytes,
                                       align, split_kind);
}

bool IsUnfilledUncondJumpOrReturn(const RtlExpr& pat) {
  if (pat.op == RtlOp::kReturn || IsReturnParallelTop(pat)) {
    return true;
  }
  return pat.IsSet() && pat.SetDest().op == RtlOp::kPc && pat.SetSrc().op == RtlOp::kLabelRef;
}

// In `!TARGET_64BIT`, `convert_move` (`expr.c:936-984`) expands signed
// `QImode`/`HImode` -> `DImode` extension via `extendqisi2`/`extendhisi2`
// (`sll tmp, src, 24|16`) followed by two `SImode` arithmetic right shifts
// (`sra dL, tmp, 24|16` and `sra dH, tmp, 31`), leaving `tmp` as a 32-bit
// `SImode` temporary rather than a `DImode` register pair `(tmp, tmp + 1)`.
bool IsNarrowSignExtendShiftTemp(const std::vector<RtlPatternAndNotes>& insns, size_t idx, int s0,
                                 int64_t k_lo, int dst_hi, const MipsHardRegSet& live_after_pair) {
  if ((k_lo != 16 && k_lo != 24) || (s0 != dst_hi && live_after_pair.Test(s0))) {
    return false;
  }
  auto is_plain_or_subword_si_gpr = [](const RtlExpr& e) {
    int r = -1;
    if (IsPlainSiGpr(e, &r)) {
      return true;
    }
    return e.op == RtlOp::kSubreg && e.mode == RtlMachineMode::kSi && e.children.size() == 1 &&
           e.int_val == 0 && e.children[0].IsHardReg() && !e.children[0].flags.integrated &&
           (e.children[0].mode == RtlMachineMode::kQi ||
            e.children[0].mode == RtlMachineMode::kHi) &&
           e.children[0].RegNo() >= 1 && e.children[0].RegNo() <= 30;
  };
  for (size_t rev = idx; rev > 0; --rev) {
    const RtlExpr& prev = insns[rev - 1].pattern;
    if (prev.op == RtlOp::kNote) {
      continue;
    }
    if (IsAnyJumpOrReturnTopExpr(prev) || ContainsCallInExpr(prev) || prev.op == RtlOp::kSequence) {
      return false;
    }
    MipsHardRegSet defs;
    MipsHardRegSet uses;
    CollectHardRegDefsAndUses(prev, /*gp64=*/false, /*fp64=*/false, &defs, &uses);
    if (defs.Test(s0)) {
      if (defs.Test(s0 + 1) || !prev.IsSet()) {
        return false;
      }
      int dst = -1;
      return IsPlainSiGpr(prev.SetDest(), &dst) && dst == s0 &&
             prev.SetSrc().op == RtlOp::kAshift && prev.SetSrc().children.size() == 2 &&
             is_plain_or_subword_si_gpr(prev.SetSrc().children[0]) &&
             prev.SetSrc().children[1].IsConstInt() && prev.SetSrc().children[1].int_val == k_lo;
    }
  }
  return false;
}

bool IsGp32CallerSavedGpr(int r) {
  return (r >= 2 && r <= 15) || r == 24 || r == 25;
}

// Mirrors `config/mips/mips.c:4679-4695` (`save_restore_insns` in
// `function_epilogue`): callee-saved GP restores emitted by the epilogue are
// never read by subsequent instructions in the exit block. Returns true if
// `hi_reg` or `hi_reg + 1` is read before being redefined in
// `insns[start_idx .. end)`.
bool IsGp32PairReadLaterInBlock(absl::Span<const RtlPatternAndNotes> insns, size_t start_idx,
                                int hi_reg) {
  if (hi_reg < 0 || hi_reg + 1 >= 32) {
    return false;
  }
  bool hi_live = true;
  bool lo_live = true;
  for (size_t k = start_idx; k < insns.size() && (hi_live || lo_live); ++k) {
    const RtlExpr& pat = insns[k].pattern;
    if (pat.op == RtlOp::kNote || pat.op == RtlOp::kBarrier || pat.op == RtlOp::kCodeLabel) {
      continue;
    }
    auto check_one = [&](const RtlExpr& e) -> bool {
      MipsHardRegSet defs, uses;
      CollectHardRegDefsAndUses(e, /*gp64=*/false, /*fp64=*/false, &defs, &uses);
      if ((hi_live && uses.Test(hi_reg)) || (lo_live && uses.Test(hi_reg + 1))) {
        return true;
      }
      if (defs.Test(hi_reg)) hi_live = false;
      if (defs.Test(hi_reg + 1)) lo_live = false;
      return false;
    };
    if (pat.op == RtlOp::kSequence && pat.children.size() >= 2) {
      if (!pat.children[0].children.empty() && check_one(pat.children[0].children[0])) {
        return true;
      }
      if (!pat.children[1].children.empty() && check_one(pat.children[1].children[0])) {
        return true;
      }
    } else if (check_one(pat)) {
      return true;
    }
  }
  return false;
}

bool IsGp32EpilogueCalleeRestoreLoad(bool is_exit_blk, int base_reg, int hi_reg, int64_t off0,
                                     int frame_size, absl::Span<const RtlPatternAndNotes> insns,
                                     size_t after_idx) {
  return is_exit_blk && base_reg == 29 && IsSavedGprOrRaRegno(hi_reg) && off0 >= 0 &&
         off0 + 4 < frame_size && !IsGp32PairReadLaterInBlock(insns, after_idx, hi_reg);
}

// On big-endian MIPS32 (`WORDS_BIG_ENDIAN == 1`, `config/mips/mips.h:168`),
// truncating `(reg:DI hi_reg)` to `HImode`/`QImode` reads the low word
// `hi_reg + 1` (`emit-rtl.c:gen_lowpart`), never the high word `hi_reg`. If
// `hi_reg` is directly stored as `HImode`/`QImode` before redefinition, the
// two adjacent `lw` instructions are independent `SImode`-promoted narrow
// values (e.g. `-O0` incoming stack parameters in `function.c:assign_parms`),
// not a `DImode` `movdi` load.
bool IsGp32HiWordConsumedBySubwordStore(absl::Span<const RtlPatternAndNotes> insns,
                                        size_t start_idx, int hi_reg) {
  if (hi_reg < 0 || hi_reg >= 32) {
    return false;
  }
  auto is_hi_subword_store = [hi_reg](const RtlExpr& pat) -> bool {
    if (!pat.IsSet() || !pat.SetDest().IsMem() ||
        (pat.SetDest().mode != RtlMachineMode::kHi && pat.SetDest().mode != RtlMachineMode::kQi)) {
      return false;
    }
    const RtlExpr& src = pat.SetSrc();
    if (src.IsHardReg() && !src.IsArgPointerReg() && src.RegNo() == hi_reg &&
        src.mode == pat.SetDest().mode) {
      return true;
    }
    return src.op == RtlOp::kSubreg && src.mode == pat.SetDest().mode && src.int_val == 0 &&
           src.children.size() == 1 && src.children[0].IsHardReg() &&
           !src.children[0].IsArgPointerReg() && src.children[0].RegNo() == hi_reg &&
           src.children[0].mode == RtlMachineMode::kSi;
  };
  auto step = [&](const RtlExpr& e, const RtlPatternAndNotes& note_src, bool is_call,
                  bool* killed) -> bool {
    if (is_hi_subword_store(e)) {
      return true;
    }
    MipsHardRegSet defs, uses;
    CollectHardRegDefsAndUses(e, /*gp64=*/false, /*fp64=*/false, &defs, &uses);
    if (is_call || ContainsCallInExpr(e)) {
      ApplyCallClobbersAndUses(note_src, /*gp64=*/false, /*fp64=*/false, &defs, &uses,
                               /*include_unannotated_call_arg_uses=*/false);
    }
    if (defs.Test(hi_reg)) {
      *killed = true;
    }
    return false;
  };
  for (size_t k = start_idx; k < insns.size(); ++k) {
    const RtlExpr& pat = insns[k].pattern;
    if (pat.op == RtlOp::kNote || pat.op == RtlOp::kBarrier || pat.op == RtlOp::kCodeLabel) {
      continue;
    }
    bool killed = false;
    if (pat.op == RtlOp::kSequence && pat.children.size() >= 2) {
      const bool is_call_seq =
          pat.children[0].op == RtlOp::kCallInsn ||
          (!pat.children[0].children.empty() && ContainsCallInExpr(pat.children[0].children[0]));
      if (is_call_seq) {
        // Mirrors MIPS call-delay execution order and
        // `ComputeBlockHardRegLiveAfter:96-115`: delay slot (`children[1]`)
        // executes before the call (`children[0]`).
        if (!pat.children[1].children.empty() &&
            step(pat.children[1].children[0], insns[k], /*is_call=*/false, &killed)) {
          return true;
        }
        if (killed) return false;
        if (!pat.children[0].children.empty()) {
          auto sub0 = RtlPatternAndNotes::FromSequenceSubInsn(pat.children[0]);
          const RtlPatternAndNotes& call_src =
              (sub0.ok() && sub0->has_explicit_call_fusage) ? *sub0 : insns[k];
          if (step(pat.children[0].children[0], call_src, /*is_call=*/true, &killed)) {
            return true;
          }
          if (killed) return false;
        }
      } else {
        if (!pat.children[0].children.empty() &&
            step(pat.children[0].children[0], insns[k], /*is_call=*/false, &killed)) {
          return true;
        }
        if (killed) return false;
        if (!pat.children[1].children.empty() &&
            step(pat.children[1].children[0], insns[k], /*is_call=*/false, &killed)) {
          return true;
        }
        if (killed) return false;
      }
    } else {
      if (step(pat, insns[k], /*is_call=*/false, &killed)) return true;
      if (killed) return false;
    }
  }
  return false;
}

bool ExtractGp32FrameMemOffset(const RtlExpr& mem, int* base_out, int64_t* off_out) {
  if (!mem.IsMem() || mem.children.size() != 1 || mem.flags.volatil || mem.flags.in_struct) {
    return false;
  }
  const RtlExpr& addr = mem.children[0];
  if (addr.op == RtlOp::kReg && (addr.RegNo() == 29 || addr.RegNo() == 30)) {
    *base_out = addr.RegNo();
    *off_out = 0;
    return true;
  }
  if (addr.op == RtlOp::kPlus && addr.children.size() == 2 && addr.children[0].op == RtlOp::kReg &&
      (addr.children[0].RegNo() == 29 || addr.children[0].RegNo() == 30) &&
      addr.children[1].IsConstInt()) {
    *base_out = addr.children[0].RegNo();
    *off_out = addr.children[1].int_val;
    return true;
  }
  return false;
}

// Identifies O32 (`!gp64`) `caller-save.c:283, 687` single-word frame save
// slot pairs `(base, off0)` / `(base, off0 + 4)` (`MOVE_MAX / UNITS_PER_WORD
// == 1`) that must not be coalesced into `(mem:DI ...)`.
absl::btree_set<std::pair<int, int64_t>> CollectGp32CallerSavePairSlots(
    const std::vector<std::vector<RtlPatternAndNotes>>& blocks, int frame_size) {
  struct SlotInfo {
    int reg = -1;  // -1: unseen, -2: invalidated, >=0: exclusive caller-saved GPR.
    bool has_save_before_call = false;
    bool has_restore = false;
  };
  absl::btree_map<std::pair<int, int64_t>, SlotInfo> slots;
  auto invalidate_mem = [&](const RtlExpr& mem) {
    int base = -1;
    int64_t off = 0;
    if (!ExtractGp32FrameMemOffset(mem, &base, &off)) {
      return;
    }
    slots[{base, off}].reg = -2;
    if (mem.mode == RtlMachineMode::kDi || mem.mode == RtlMachineMode::kDf) {
      slots[{base, off + 4}].reg = -2;
    }
  };
  auto observe_insn = [&](const RtlExpr& pat, bool has_call_after,
                          const MipsHardRegSet& defs_before_call) {
    if (pat.IsSet() && pat.children.size() == 2) {
      int r = -1;
      int base = -1;
      int64_t off = 0;
      if (pat.SetDest().IsMem() && pat.SetDest().mode == RtlMachineMode::kSi &&
          ExtractGp32FrameMemOffset(pat.SetDest(), &base, &off) && IsPlainSiGpr(pat.SetSrc(), &r)) {
        SlotInfo& info = slots[{base, off}];
        if (!IsGp32CallerSavedGpr(r) || (info.reg >= 0 && info.reg != r)) {
          info.reg = -2;
        } else if (info.reg != -2) {
          info.reg = r;
          if (has_call_after && !defs_before_call.Test(r)) {
            info.has_save_before_call = true;
          }
        }
        return;
      }
      if (IsPlainSiGpr(pat.SetDest(), &r) && pat.SetSrc().IsMem() &&
          pat.SetSrc().mode == RtlMachineMode::kSi &&
          ExtractGp32FrameMemOffset(pat.SetSrc(), &base, &off)) {
        SlotInfo& info = slots[{base, off}];
        if (!IsGp32CallerSavedGpr(r) || (info.reg >= 0 && info.reg != r)) {
          info.reg = -2;
        } else if (info.reg != -2) {
          info.reg = r;
          info.has_restore = true;
        }
        return;
      }
    }
    pat.Visit([&](const RtlExpr& n) {
      if (n.IsMem()) {
        invalidate_mem(n);
      }
    });
  };

  for (const auto& insns : blocks) {
    const size_t n = insns.size();
    std::vector<bool> call_after(n, false);
    std::vector<MipsHardRegSet> defs_to_call(n);
    bool seen_call = false;
    MipsHardRegSet defs_since_call;
    for (size_t i = n; i > 0; --i) {
      const size_t idx = i - 1;
      const RtlExpr& pat = insns[idx].pattern;
      const bool is_call_here = pat.op == RtlOp::kCallInsn || ContainsCallInExpr(pat);
      if (is_call_here) {
        seen_call = true;
        defs_since_call = MipsHardRegSet{};
        call_after[idx] = true;
        defs_to_call[idx] = MipsHardRegSet{};
      } else {
        call_after[idx] = seen_call;
        defs_to_call[idx] = defs_since_call;
        if (seen_call) {
          MipsHardRegSet d, u;
          CollectHardRegDefsAndUses(pat, /*gp64=*/false, /*fp64=*/false, &d, &u);
          defs_since_call.Or(d);
        }
      }
    }
    for (size_t i = 0; i < n; ++i) {
      const RtlExpr& pat = insns[i].pattern;
      if (pat.op == RtlOp::kSequence && pat.children.size() >= 2) {
        const bool seq_is_call =
            pat.children[0].op == RtlOp::kCallInsn || ContainsCallInExpr(pat.children[0]);
        if (!pat.children[0].children.empty()) {
          observe_insn(pat.children[0].children[0], call_after[i], defs_to_call[i]);
        }
        if (!pat.children[1].children.empty()) {
          observe_insn(pat.children[1].children[0], seq_is_call || call_after[i],
                       seq_is_call ? MipsHardRegSet{} : defs_to_call[i]);
        }
      } else {
        observe_insn(pat, call_after[i], defs_to_call[i]);
      }
    }
  }

  absl::btree_set<std::pair<int, int64_t>> out;
  for (const auto& [key, info0] : slots) {
    const auto [base, off0] = key;
    if ((off0 % 8) != 0 || off0 < 0 || (frame_size > 0 && off0 + 8 > frame_size)) {
      continue;
    }
    if (info0.reg < 0 || !IsValidGp32DiPair(info0.reg) || !IsGp32CallerSavedGpr(info0.reg) ||
        !IsGp32CallerSavedGpr(info0.reg + 1) || !info0.has_save_before_call || !info0.has_restore) {
      continue;
    }
    const auto it1 = slots.find({base, off0 + 4});
    if (it1 == slots.end()) {
      continue;
    }
    const SlotInfo& info1 = it1->second;
    if (info1.reg == info0.reg + 1 && info1.has_save_before_call && info1.has_restore) {
      out.insert({base, off0});
    }
  }
  return out;
}

// Mirrors `config/mips/mips.md:407-480, 482-540, 641-704, 1763-1990,
// 3789-3802, 3862-3893, 4015-4028, 4087-4118, 4241-4254, 4313-4344`
// (`define_split`s triggered by `reorg.c:3057-3081` `try_split`): accepts either
// bare `(reg:SI r)` or big-endian `(subreg:SI (reg:DI r_even) 0/1)`.
bool ExtractGp32SiWordGpr(const RtlExpr& expr, int* out_reg, RtlFlags* out_flags = nullptr) {
  if (IsPlainSiGpr(expr, out_reg)) {
    // Bare `SImode` `REG_USERVAR_P` (`flags.volatil`) is a 32-bit user
    // variable, never a `final.c`-erased `DImode` half (`subreg:SI (reg:DI)`).
    if (expr.flags.volatil) {
      return false;
    }
    if (out_flags != nullptr) *out_flags = expr.flags;
    return true;
  }
  if (expr.IsSubreg() && expr.mode == RtlMachineMode::kSi && expr.children.size() == 1 &&
      (expr.int_val == 0 || expr.int_val == 1) && expr.children[0].IsHardReg() &&
      expr.children[0].mode == RtlMachineMode::kDi && IsValidGp32DiPair(expr.children[0].RegNo())) {
    *out_reg = expr.children[0].RegNo() + static_cast<int>(expr.int_val);
    if (out_flags != nullptr) *out_flags = expr.children[0].flags;
    return true;
  }
  return false;
}

bool HasRealRegNotes(const RtlPatternAndNotes& pn) {
  return std::any_of(pn.reg_notes.begin(), pn.reg_notes.end(),
                     [](const RtlRegNote& n) { return n.kind != RtlMachineMode::kVoid; });
}

bool IsExplicitDiSubreg(const RtlExpr& n) {
  return n.IsSubreg() && n.mode == RtlMachineMode::kSi && n.children.size() == 1 &&
         (n.int_val == 0 || n.int_val == 1) && n.children[0].IsHardReg() &&
         n.children[0].mode == RtlMachineMode::kDi;
}

bool HasAnyExplicitDiSubregInRange(const std::vector<RtlPatternAndNotes>& insns, size_t start,
                                   size_t count) {
  bool found = false;
  for (size_t k = 0; k < count && start + k < insns.size() && !found; ++k) {
    insns[start + k].pattern.Visit([&found](const RtlExpr& n) {
      if (IsExplicitDiSubreg(n)) {
        found = true;
      }
    });
  }
  return found;
}

// Mirrors `emit-rtl.c:2006-2078` (`try_split` -> `make_insn_raw`) and
// `reorg.c:3057-3081`: post-reload `define_split` expansions emit explicit
// `(subreg:SI (reg:DI ...) 0/1)` word accesses with `REG_NOTES == NULL`.
// Reject spans carrying `REG_NOTES` (pre-reload `optabs.c` expansions or
// delay-slot insns bearing `REG_DEAD (const_int 0)`).
bool HasExplicitDiSubregInRange(const std::vector<RtlPatternAndNotes>& insns, size_t start,
                                size_t count) {
  for (size_t k = 0; k < count && start + k < insns.size(); ++k) {
    if (HasRealRegNotes(insns[start + k])) {
      return false;
    }
  }
  return HasAnyExplicitDiSubregInRange(insns, start, count);
}

bool HasReorgZeroedDeadNote(const RtlPatternAndNotes& pn) {
  return std::any_of(pn.reg_notes.begin(), pn.reg_notes.end(), [](const RtlRegNote& n) {
    return n.kind == RtlMachineMode::kRegDead && n.datum.IsConstInt() && n.datum.int_val == 0;
  });
}

// Mirrors `emit-rtl.c:2006-2078` + `reorg.c:2283-2306`: `reorg.c:try_split`
// creates split pieces with `REG_NOTES == NULL`, so a `(REG_DEAD (const_int 0))`
// note proves the instruction already existed with `REG_DEAD` BEFORE `reorg.c`.
bool HasReorgZeroedDeadNoteInRange(const std::vector<RtlPatternAndNotes>& insns, size_t start,
                                   size_t count) {
  for (size_t k = 0; k < count && start + k < insns.size(); ++k) {
    if (HasReorgZeroedDeadNote(insns[start + k])) {
      return true;
    }
  }
  return false;
}

// Mirrors `optabs.c:746-855` (`expand_binop` double-word constant rotate):
// detects when the 4-insn prefix matching `ashldi3_internal3` /
// `lshrdi3_internal3` is actually the first 4 insns of a 6-insn `rotldi3` /
// `rotrdi3` whose second half follows with `tmp2 = opp_op(other_src, 32 - k);
// other_dst = ior(other_dst, tmp2)`.
bool HasTrailingDiRotatePartner(const std::vector<RtlPatternAndNotes>& insns, size_t start_idx,
                                int other_dst, int other_src, RtlOp opp_op, int64_t opp_shift) {
  int tmp2 = -1;
  for (size_t j = start_idx; j < insns.size(); ++j) {
    const RtlExpr& p = insns[j].pattern;
    if (IsBarrierForFolding(p)) {
      return false;
    }
    int d = -1, s0 = -1, s1 = -1;
    if (tmp2 < 0 && p.IsSet() && ExtractGp32SiWordGpr(p.SetDest(), &d) && p.SetSrc().op == opp_op &&
        p.SetSrc().children.size() == 2 && ExtractGp32SiWordGpr(p.SetSrc().children[0], &s0) &&
        s0 == other_src && p.SetSrc().children[1].IsConstInt() &&
        p.SetSrc().children[1].int_val == opp_shift && d != other_dst) {
      tmp2 = d;
      continue;
    }
    if (tmp2 >= 0 && p.IsSet() && ExtractGp32SiWordGpr(p.SetDest(), &d) && d == other_dst &&
        p.SetSrc().op == RtlOp::kIor && p.SetSrc().children.size() == 2 &&
        ExtractGp32SiWordGpr(p.SetSrc().children[0], &s0) &&
        ExtractGp32SiWordGpr(p.SetSrc().children[1], &s1) &&
        ((s0 == other_dst && s1 == tmp2) || (s0 == tmp2 && s1 == other_dst))) {
      return true;
    }
    MipsHardRegSet defs, uses;
    CollectHardRegDefsAndUses(p, /*gp64=*/false, /*fp64=*/false, &defs, &uses);
    if (defs.Test(other_dst) || uses.Test(other_dst) || (tmp2 < 0 && defs.Test(other_src)) ||
        (tmp2 >= 0 && defs.Test(tmp2))) {
      return false;
    }
  }
  return false;
}

}  // namespace

void CollectCompareDiamondDiPairs(const std::vector<std::vector<RtlPatternAndNotes>>& blocks,
                                  absl::btree_set<int>* out_di_even_regs) {
  auto block_has_pair_cmp = [](const std::vector<RtlPatternAndNotes>& insns, int r_a, int r_b) {
    bool found = false;
    for (const auto& pn : insns) {
      pn.pattern.Visit([&](const RtlExpr& n) {
        if (n.IsComparison() && n.children.size() == 2) {
          int x = -1;
          int y = -1;
          if (IsPlainSiGpr(n.children[0], &x) && IsPlainSiGpr(n.children[1], &y) &&
              ((x == r_a && y == r_b) || (x == r_b && y == r_a))) {
            found = true;
          }
        }
      });
    }
    return found;
  };
  for (size_t b = 0; b + 1 < blocks.size(); ++b) {
    if (blocks[b].empty()) {
      continue;
    }
    const RtlExpr* ite = GetSeqOrCondJumpIfThenElse(blocks[b].back().pattern);
    if (ite == nullptr ||
        (ite->children[0].op != RtlOp::kNe && ite->children[0].op != RtlOp::kEq) ||
        ite->children[0].children.size() != 2) {
      continue;
    }
    int p_hi = -1;
    int q_hi = -1;
    if (!IsPlainSiGpr(ite->children[0].children[0], &p_hi) ||
        !IsPlainSiGpr(ite->children[0].children[1], &q_hi) || p_hi == q_hi ||
        !IsValidGp32DiPair(p_hi) || !IsValidGp32DiPair(q_hi)) {
      continue;
    }
    // Require ordered 64-bit compare diamond (`lt`/`ltu` on `(p_hi, q_hi)` in `b - 1`
    // and `ltu` on `(p_hi + 1, q_hi + 1)` in `b` or `b + 1`) so plain 32-bit equality
    // chains are never mistaken for `DImode`.
    const bool prev_has_hi_cmp = b > 0 && block_has_pair_cmp(blocks[b - 1], p_hi, q_hi);
    const bool lo_cmp_present = block_has_pair_cmp(blocks[b + 1], p_hi + 1, q_hi + 1) ||
                                block_has_pair_cmp(blocks[b], p_hi + 1, q_hi + 1);
    if (prev_has_hi_cmp && lo_cmp_present) {
      out_di_even_regs->insert(p_hi);
      out_di_even_regs->insert(q_hi);
    }
  }
}

// Collects genuine `DImode` storage witnesses (`(reg:DI ...)` / `(mem:DI ...)`),
// excluding internal `DImode` intermediate arithmetic inside 32-bit
// `smulsi3_highpart` / `umulsi3_highpart` (`config/mips/mips.md:994-1049`).
void CollectExistingDiEvenRegs(const std::vector<std::vector<RtlPatternAndNotes>>& blocks,
                               absl::btree_set<int>* out_di_even_regs, bool* out_has_any_di) {
  for (const auto& blk : blocks) {
    for (const auto& pn : blk) {
      pn.pattern.Visit([&](const RtlExpr& n) {
        if (n.mode == RtlMachineMode::kDi && (n.IsReg() || n.IsMem())) {
          *out_has_any_di = true;
          if (n.IsReg() && IsValidGp32DiPair(n.RegNo())) {
            out_di_even_regs->insert(n.RegNo());
          }
        }
      });
    }
  }
}

// Mirrors `config/mips/mips.md:482-494` (`adddi3_internal_2`, `small_int`
// `-32767 <= C <= 32767`, `C != 0`):
//   C > 0 (3 insns): `addiu dL, aL, C; sltiu tmp, dL, C; addu dH, aH, tmp`
//   C < 0 (4 insns): `addiu dL, aL, C; sltiu tmp, dL, C; addiu dH, aH, -1; addu dH, dH, tmp`
bool TryFoldAdddi3SmallIntAt(size_t i, const std::vector<MipsHardRegSet>& live_after_scratch,
                             bool mark_newly_folded_sentinel, bool require_explicit_di_subreg,
                             std::vector<RtlPatternAndNotes>* insns) {
  if (i + 2 >= insns->size()) return false;
  const RtlExpr& p0 = (*insns)[i].pattern;
  const RtlExpr& p1 = (*insns)[i + 1].pattern;
  int d_lo = -1, a_lo = -1, tmp = -1, cmp_lo = -1;
  if (!(p0.IsSet() && ExtractGp32SiWordGpr(p0.SetDest(), &d_lo) && p0.SetSrc().op == RtlOp::kPlus &&
        p0.SetSrc().children.size() == 2 && ExtractGp32SiWordGpr(p0.SetSrc().children[0], &a_lo) &&
        p0.SetSrc().children[1].IsConstInt() && p1.IsSet() &&
        ExtractGp32SiWordGpr(p1.SetDest(), &tmp) &&
        (p1.SetSrc().op == RtlOp::kLtu || p1.SetSrc().op == RtlOp::kEq) &&
        p1.SetSrc().children.size() == 2 &&
        ExtractGp32SiWordGpr(p1.SetSrc().children[0], &cmp_lo) &&
        p1.SetSrc().children[1].IsConstInt())) {
    return false;
  }
  const int64_t c_val = p0.SetSrc().children[1].int_val;
  const bool is_neg = (c_val >= -32767 && c_val < 0);
  const bool is_pos = (c_val > 0 && c_val < 32768);
  const size_t span = is_neg ? 4 : 3;
  if ((!is_neg && !is_pos) || i + span > insns->size() || cmp_lo != d_lo) return false;
  if (require_explicit_di_subreg && !HasExplicitDiSubregInRange(*insns, i, span)) return false;
  const bool carry_ok =
      (p1.SetSrc().op == RtlOp::kLtu && p1.SetSrc().children[1].int_val == c_val) ||
      (c_val == 1 && p1.SetSrc().op == RtlOp::kEq && p1.SetSrc().children[1].int_val == 0);
  if (!carry_ok) return false;
  int d_hi = -1, a_hi = -1;
  RtlFlags dst_flags, a_flags;
  const RtlExpr& p2 = (*insns)[i + 2].pattern;
  if (is_pos) {
    int rhs = -1;
    if (!(p2.IsSet() && ExtractGp32SiWordGpr(p2.SetDest(), &d_hi, &dst_flags) &&
          p2.SetSrc().op == RtlOp::kPlus && p2.SetSrc().children.size() == 2 &&
          ExtractGp32SiWordGpr(p2.SetSrc().children[0], &a_hi, &a_flags) &&
          ExtractGp32SiWordGpr(p2.SetSrc().children[1], &rhs) && rhs == tmp)) {
      return false;
    }
  } else {
    const RtlExpr& p3 = (*insns)[i + 3].pattern;
    int d_hi2 = -1, sum_lhs = -1, sum_rhs = -1;
    if (!(p2.IsSet() && ExtractGp32SiWordGpr(p2.SetDest(), &d_hi) &&
          p2.SetSrc().op == RtlOp::kPlus && p2.SetSrc().children.size() == 2 &&
          ExtractGp32SiWordGpr(p2.SetSrc().children[0], &a_hi, &a_flags) &&
          p2.SetSrc().children[1].IsConstInt() && p2.SetSrc().children[1].int_val == -1 &&
          p3.IsSet() && ExtractGp32SiWordGpr(p3.SetDest(), &d_hi2, &dst_flags) &&
          p3.SetSrc().op == RtlOp::kPlus && p3.SetSrc().children.size() == 2 &&
          ExtractGp32SiWordGpr(p3.SetSrc().children[0], &sum_lhs) &&
          ExtractGp32SiWordGpr(p3.SetSrc().children[1], &sum_rhs) && d_hi2 == d_hi &&
          ((sum_lhs == d_hi && sum_rhs == tmp) || (sum_lhs == tmp && sum_rhs == d_hi)) &&
          tmp != a_hi)) {
      return false;
    }
  }
  if (!(IsValidGp32DiPair(d_hi) && d_lo == d_hi + 1 && IsValidGp32DiPair(a_hi) &&
        a_lo == a_hi + 1 && tmp != d_hi && tmp != d_lo &&
        !live_after_scratch[i + span - 1].Test(tmp))) {
    return false;
  }
  (*insns)[i] = MakeFoldedInsn(
      RtlExpr::MakeParallel({
          RtlExpr::MakeSet(RtlExpr::MakeReg(RtlMachineMode::kDi, d_hi, dst_flags),
                           RtlExpr::MakeBinary(RtlOp::kPlus, RtlMachineMode::kDi,
                                               RtlExpr::MakeReg(RtlMachineMode::kDi, a_hi, a_flags),
                                               RtlExpr::MakeConstInt(c_val))),
          RtlExpr::MakeClobber(MakeGccHardReg(RtlMachineMode::kSi, tmp)),
      }),
      mark_newly_folded_sentinel);
  insns->erase(insns->begin() + static_cast<ptrdiff_t>(i + 1),
               insns->begin() + static_cast<ptrdiff_t>(i + span));
  return true;
}

// Mirrors `config/mips/mips.md:1705-1717` (`negdi2_internal`):
// `subu dL, $0, xL; subu dH, $0, xH; sltu tmp, $0, dL; subu dH, dH, tmp`.
bool TryFoldNegdi2InternalAt(size_t i, const std::vector<MipsHardRegSet>& live_after_scratch,
                             bool mark_newly_folded_sentinel,
                             std::vector<RtlPatternAndNotes>* insns) {
  if (i + 3 >= insns->size()) {
    return false;
  }
  const RtlExpr& p0 = (*insns)[i].pattern;
  const RtlExpr& p1 = (*insns)[i + 1].pattern;
  const RtlExpr& p2 = (*insns)[i + 2].pattern;
  const RtlExpr& p3 = (*insns)[i + 3].pattern;
  int d_lo = -1, x_lo = -1, d_hi = -1, x_hi = -1;
  int tmp = -1, cmp_lo = -1, d_hi2 = -1, sum_lhs = -1, sum_rhs = -1;
  RtlFlags dst_flags, x_flags;
  if (!(p0.IsSet() && ExtractGp32SiWordGpr(p0.SetDest(), &d_lo) && p0.SetSrc().op == RtlOp::kNeg &&
        p0.SetSrc().children.size() == 1 && ExtractGp32SiWordGpr(p0.SetSrc().children[0], &x_lo) &&
        p1.IsSet() && ExtractGp32SiWordGpr(p1.SetDest(), &d_hi) && p1.SetSrc().op == RtlOp::kNeg &&
        p1.SetSrc().children.size() == 1 &&
        ExtractGp32SiWordGpr(p1.SetSrc().children[0], &x_hi, &x_flags) && p2.IsSet() &&
        ExtractGp32SiWordGpr(p2.SetDest(), &tmp) && p2.SetSrc().op == RtlOp::kNe &&
        p2.SetSrc().children.size() == 2 &&
        ExtractGp32SiWordGpr(p2.SetSrc().children[0], &cmp_lo) &&
        p2.SetSrc().children[1].IsConstInt() && p2.SetSrc().children[1].int_val == 0 &&
        p3.IsSet() && ExtractGp32SiWordGpr(p3.SetDest(), &d_hi2, &dst_flags) &&
        p3.SetSrc().op == RtlOp::kMinus && p3.SetSrc().children.size() == 2 &&
        ExtractGp32SiWordGpr(p3.SetSrc().children[0], &sum_lhs) &&
        ExtractGp32SiWordGpr(p3.SetSrc().children[1], &sum_rhs) && IsValidGp32DiPair(d_hi) &&
        d_lo == d_hi + 1 && IsValidGp32DiPair(x_hi) && x_lo == x_hi + 1 && cmp_lo == d_lo &&
        d_hi2 == d_hi && sum_lhs == d_hi && sum_rhs == tmp && tmp != d_hi && tmp != d_lo &&
        !live_after_scratch[i + 3].Test(tmp))) {
    return false;
  }
  (*insns)[i] = MakeFoldedInsn(
      RtlExpr::MakeParallel({
          RtlExpr::MakeSet(
              RtlExpr::MakeReg(RtlMachineMode::kDi, d_hi, dst_flags),
              RtlExpr::MakeUnary(RtlOp::kNeg, RtlMachineMode::kDi,
                                 RtlExpr::MakeReg(RtlMachineMode::kDi, x_hi, x_flags))),
          RtlExpr::MakeClobber(RtlExpr::MakeReg(RtlMachineMode::kSi, tmp)),
      }),
      mark_newly_folded_sentinel);
  insns->erase(insns->begin() + static_cast<ptrdiff_t>(i + 1),
               insns->begin() + static_cast<ptrdiff_t>(i + 4));
  return true;
}

// Mirrors `config/mips/mips.md:3805-3893, 4031-4118, 4257-4344`
// (`ashldi3_internal3`, `ashrdi3_internal3`, `lshrdi3_internal3`, `1 <= k <= 31`).
bool TryFoldDiShift4InsnAt(size_t i, const std::vector<MipsHardRegSet>& live_after_scratch,
                           bool mark_newly_folded_sentinel,
                           std::vector<RtlPatternAndNotes>* insns) {
  if (i + 3 >= insns->size()) {
    return false;
  }
  const RtlExpr& p0 = (*insns)[i].pattern;
  const RtlExpr& p1 = (*insns)[i + 1].pattern;
  const RtlExpr& p2 = (*insns)[i + 2].pattern;
  const RtlExpr& p3 = (*insns)[i + 3].pattern;
  int d_hi = -1, d_lo = -1, tmp = -1;
  int s_hi = -1, s_lo = -1, s_lo2 = -1, d_hi_or = -1, or_lhs = -1, or_rhs = -1;
  RtlFlags dst_flags, src_flags;

  // 4a. 4-insn `ashldi3_internal3`: `sll dH, sH, k; srl tmp, sL, 32-k;
  // or dH, dH, tmp; sll dL, sL, k`.
  if (p0.IsSet() && ExtractGp32SiWordGpr(p0.SetDest(), &d_hi) && p0.SetSrc().op == RtlOp::kAshift &&
      p0.SetSrc().children.size() == 2 &&
      ExtractGp32SiWordGpr(p0.SetSrc().children[0], &s_hi, &src_flags) &&
      p0.SetSrc().children[1].IsConstInt() && p1.IsSet() &&
      ExtractGp32SiWordGpr(p1.SetDest(), &tmp) && p1.SetSrc().op == RtlOp::kLshiftrt &&
      p1.SetSrc().children.size() == 2 && ExtractGp32SiWordGpr(p1.SetSrc().children[0], &s_lo) &&
      p1.SetSrc().children[1].IsConstInt() && p2.IsSet() &&
      ExtractGp32SiWordGpr(p2.SetDest(), &d_hi_or, &dst_flags) && p2.SetSrc().op == RtlOp::kIor &&
      p2.SetSrc().children.size() == 2 && ExtractGp32SiWordGpr(p2.SetSrc().children[0], &or_lhs) &&
      ExtractGp32SiWordGpr(p2.SetSrc().children[1], &or_rhs) && p3.IsSet() &&
      ExtractGp32SiWordGpr(p3.SetDest(), &d_lo) && p3.SetSrc().op == RtlOp::kAshift &&
      p3.SetSrc().children.size() == 2 && ExtractGp32SiWordGpr(p3.SetSrc().children[0], &s_lo2) &&
      p3.SetSrc().children[1].IsConstInt()) {
    const int64_t k = p0.SetSrc().children[1].int_val;
    if (k >= 1 && k <= 31 && p1.SetSrc().children[1].int_val == 32 - k &&
        p3.SetSrc().children[1].int_val == k && IsValidGp32DiPair(d_hi) && d_lo == d_hi + 1 &&
        IsValidGp32DiPair(s_hi) && s_lo == s_hi + 1 && s_lo2 == s_lo && d_hi_or == d_hi &&
        ((or_lhs == d_hi && or_rhs == tmp) || (or_lhs == tmp && or_rhs == d_hi)) && tmp != d_hi &&
        tmp != d_lo && !live_after_scratch[i + 3].Test(tmp) &&
        !HasTrailingDiRotatePartner(*insns, i + 4, d_lo, s_hi, RtlOp::kLshiftrt, 32 - k)) {
      (*insns)[i] = MakeFoldedInsn(
          RtlExpr::MakeParallel({
              RtlExpr::MakeSet(
                  RtlExpr::MakeReg(RtlMachineMode::kDi, d_hi, dst_flags),
                  RtlExpr::MakeBinary(RtlOp::kAshift, RtlMachineMode::kDi,
                                      RtlExpr::MakeReg(RtlMachineMode::kDi, s_hi, src_flags),
                                      RtlExpr::MakeConstInt(k))),
              RtlExpr::MakeClobber(RtlExpr::MakeReg(RtlMachineMode::kSi, tmp)),
          }),
          mark_newly_folded_sentinel);
      insns->erase(insns->begin() + static_cast<ptrdiff_t>(i + 1),
                   insns->begin() + static_cast<ptrdiff_t>(i + 4));
      return true;
    }
  }

  // 5a. 4-insn `ashrdi3_internal3` / `lshrdi3_internal3`: `srl dL, sL, k;
  // sll tmp, sH, 32-k; or dL, dL, tmp; sra|srl dH, sH, k`.
  int d_lo_or = -1, s_hi2 = -1;
  if (p0.IsSet() && ExtractGp32SiWordGpr(p0.SetDest(), &d_lo) &&
      p0.SetSrc().op == RtlOp::kLshiftrt && p0.SetSrc().children.size() == 2 &&
      ExtractGp32SiWordGpr(p0.SetSrc().children[0], &s_lo) &&
      p0.SetSrc().children[1].IsConstInt() && p1.IsSet() &&
      ExtractGp32SiWordGpr(p1.SetDest(), &tmp) && p1.SetSrc().op == RtlOp::kAshift &&
      p1.SetSrc().children.size() == 2 &&
      ExtractGp32SiWordGpr(p1.SetSrc().children[0], &s_hi, &src_flags) &&
      p1.SetSrc().children[1].IsConstInt() && p2.IsSet() &&
      ExtractGp32SiWordGpr(p2.SetDest(), &d_lo_or) && p2.SetSrc().op == RtlOp::kIor &&
      p2.SetSrc().children.size() == 2 && ExtractGp32SiWordGpr(p2.SetSrc().children[0], &or_lhs) &&
      ExtractGp32SiWordGpr(p2.SetSrc().children[1], &or_rhs) && p3.IsSet() &&
      ExtractGp32SiWordGpr(p3.SetDest(), &d_hi, &dst_flags) &&
      (p3.SetSrc().op == RtlOp::kAshiftrt || p3.SetSrc().op == RtlOp::kLshiftrt) &&
      p3.SetSrc().children.size() == 2 && ExtractGp32SiWordGpr(p3.SetSrc().children[0], &s_hi2) &&
      p3.SetSrc().children[1].IsConstInt()) {
    const int64_t k = p0.SetSrc().children[1].int_val;
    const RtlOp shr_op = p3.SetSrc().op;
    const bool is_rotr =
        (shr_op == RtlOp::kLshiftrt) &&
        HasTrailingDiRotatePartner(*insns, i + 4, d_hi, s_lo, RtlOp::kAshift, 32 - k);
    if (k >= 1 && k <= 31 && p1.SetSrc().children[1].int_val == 32 - k &&
        p3.SetSrc().children[1].int_val == k && IsValidGp32DiPair(d_hi) && d_lo == d_hi + 1 &&
        IsValidGp32DiPair(s_hi) && s_lo == s_hi + 1 && s_hi2 == s_hi && d_lo_or == d_lo &&
        ((or_lhs == d_lo && or_rhs == tmp) || (or_lhs == tmp && or_rhs == d_lo)) && tmp != d_hi &&
        tmp != d_lo && !live_after_scratch[i + 3].Test(tmp) && !is_rotr) {
      (*insns)[i] = MakeFoldedInsn(
          RtlExpr::MakeParallel({
              RtlExpr::MakeSet(
                  RtlExpr::MakeReg(RtlMachineMode::kDi, d_hi, dst_flags),
                  RtlExpr::MakeBinary(shr_op, RtlMachineMode::kDi,
                                      RtlExpr::MakeReg(RtlMachineMode::kDi, s_hi, src_flags),
                                      RtlExpr::MakeConstInt(k))),
              RtlExpr::MakeClobber(RtlExpr::MakeReg(RtlMachineMode::kSi, tmp)),
          }),
          mark_newly_folded_sentinel);
      insns->erase(insns->begin() + static_cast<ptrdiff_t>(i + 1),
                   insns->begin() + static_cast<ptrdiff_t>(i + 4));
      return true;
    }
  }
  return false;
}

// Mirrors `config/mips/mips.md:3756-3802, 3983-4028, 4208-4254`
// (`ashldi3_internal2`, `ashrdi3_internal2`, `lshrdi3_internal2`, `32 <= k <= 63`).
bool TryFoldDiShift2InsnAt(size_t i, const std::vector<MipsHardRegSet>& live_after,
                           bool mark_newly_folded_sentinel,
                           std::vector<RtlPatternAndNotes>* insns) {
  if (i + 1 >= insns->size()) {
    return false;
  }
  const RtlExpr& p0 = (*insns)[i].pattern;
  const RtlExpr& p1 = (*insns)[i + 1].pattern;
  int r0 = -1, s0 = -1, r1 = -1, s1 = -1;
  RtlFlags dst0_flags, dst1_flags, src0_flags;
  if (!(p0.IsSet() && p1.IsSet() && ExtractGp32SiWordGpr(p0.SetDest(), &r0, &dst0_flags) &&
        ExtractGp32SiWordGpr(p1.SetDest(), &r1, &dst1_flags))) {
    return false;
  }
  auto emit_shift2 = [&](int dst_hi, RtlFlags dst_flags, RtlOp op, int src_hi, RtlFlags src_flags,
                         int64_t k_lo) -> bool {
    MipsHardRegSet forbidden;
    forbidden.Set(dst_hi);
    forbidden.Set(dst_hi + 1);
    forbidden.Set(src_hi);
    forbidden.Set(src_hi + 1);
    MarkForwardOverlapExtendsidi2PartnerRegsForbidden(*insns, i + 1, live_after[i + 1], &forbidden);
    int scratch = PickDeadCallerSavedGpr(live_after[i + 1], forbidden);
    if (scratch < 2) {
      // `ashldi3_internal2`, `ashrdi3_internal2`, and `lshrdi3_internal2`
      // (`config/mips/mips.md:3756-3760, 3983-3987, 4208-4212`) declare
      // operand 3 `(clobber (match_operand:SI 3 "register_operand" "=d"))`
      // without earlyclobber (`&`), so `local-alloc.c:1032-1047` /
      // `global.c:838-849` / `reload` allow operand 3 to reuse a dead input
      // word (`src_hi` or `src_hi + 1`) when all other caller-saved GPRs are
      // live after the shift.
      MipsHardRegSet dst_only_forbidden;
      dst_only_forbidden.Set(dst_hi);
      dst_only_forbidden.Set(dst_hi + 1);
      MarkForwardOverlapExtendsidi2PartnerRegsForbidden(*insns, i + 1, live_after[i + 1],
                                                        &dst_only_forbidden);
      scratch = PickDeadCallerSavedGpr(live_after[i + 1], dst_only_forbidden);
    }
    if (scratch < 2) {
      return false;
    }
    (*insns)[i] = MakeFoldedInsn(
        RtlExpr::MakeParallel({
            RtlExpr::MakeSet(
                RtlExpr::MakeReg(RtlMachineMode::kDi, dst_hi, dst_flags),
                RtlExpr::MakeBinary(op, RtlMachineMode::kDi,
                                    RtlExpr::MakeReg(RtlMachineMode::kDi, src_hi, src_flags),
                                    RtlExpr::MakeConstInt(32 + k_lo))),
            RtlExpr::MakeClobber(RtlExpr::MakeReg(RtlMachineMode::kSi, scratch)),
        }),
        mark_newly_folded_sentinel);
    insns->erase(insns->begin() + static_cast<ptrdiff_t>(i + 1));
    return true;
  };

  if (p0.SetSrc().op == RtlOp::kAshift && p0.SetSrc().children.size() == 2 &&
      ExtractGp32SiWordGpr(p0.SetSrc().children[0], &s0, &src0_flags) &&
      p0.SetSrc().children[1].IsConstInt() && p1.SetSrc().IsConstInt() &&
      p1.SetSrc().int_val == 0) {
    const int64_t k_lo = p0.SetSrc().children[1].int_val;
    const int s_hi = s0 - 1;
    if (k_lo >= 0 && k_lo <= 31 && IsValidGp32DiPair(r0) && r1 == r0 + 1 &&
        IsValidGp32DiPair(s_hi)) {
      return emit_shift2(r0, dst0_flags, RtlOp::kAshift, s_hi, src0_flags, k_lo);
    }
  }
  if (p0.SetSrc().op == RtlOp::kLshiftrt && p0.SetSrc().children.size() == 2 &&
      ExtractGp32SiWordGpr(p0.SetSrc().children[0], &s0, &src0_flags) &&
      p0.SetSrc().children[1].IsConstInt() && p1.SetSrc().IsConstInt() &&
      p1.SetSrc().int_val == 0) {
    const int64_t k_lo = p0.SetSrc().children[1].int_val;
    if (k_lo >= 0 && k_lo <= 31 && IsValidGp32DiPair(r1) && r0 == r1 + 1 && IsValidGp32DiPair(s0)) {
      return emit_shift2(r1, dst1_flags, RtlOp::kLshiftrt, s0, src0_flags, k_lo);
    }
  }
  if (p0.SetSrc().op == RtlOp::kAshiftrt && p0.SetSrc().children.size() == 2 &&
      ExtractGp32SiWordGpr(p0.SetSrc().children[0], &s0, &src0_flags) &&
      p0.SetSrc().children[1].IsConstInt() && p1.SetSrc().op == RtlOp::kAshiftrt &&
      p1.SetSrc().children.size() == 2 && ExtractGp32SiWordGpr(p1.SetSrc().children[0], &s1) &&
      p1.SetSrc().children[1].IsConstInt() && p1.SetSrc().children[1].int_val == 31) {
    const int64_t k_lo = p0.SetSrc().children[1].int_val;
    // `config/mips/mips.md:3983-3996, 4015-4028` (`ashrdi3_internal2` and
    // its post-reload big-endian `define_split`): shift counts in `[32, 62]`
    // emit `sra d_lo, s_hi, (amt & 31); sra d_hi, s_hi, 31`, so `k_lo == 0`
    // uniquely identifies `amt == 32` (GCC never emits a 32-bit `sra r, s, 0`).
    // Partial-word liveness (`flow.c:2529-2553`) preserves `s0 + 1` live
    // via a single-word `(REG_DEAD (reg:SI s0))` when `s0 + 1` is still read.
    if (k_lo >= 0 && k_lo <= 30 && IsValidGp32DiPair(r1) && r0 == r1 + 1 && IsValidGp32DiPair(s0) &&
        s1 == s0 && !IsNarrowSignExtendShiftTemp(*insns, i, s0, k_lo, r1, live_after[i + 1])) {
      return emit_shift2(r1, dst1_flags, RtlOp::kAshiftrt, s0, src0_flags, k_lo);
    }
  }
  return false;
}

bool TryFoldGp32DiMultiInsnIdiomsInBlock(
    const RtlControlFlowGraph& cfg, size_t b, bool mark_newly_folded_sentinel,
    std::vector<RtlPatternAndNotes>* insns, bool compute_live_in_when_sideband_empty,
    bool require_explicit_di_subreg, bool* out_folded_bare_si,
    const std::vector<MipsHardRegSet>* scratch_live_in_override) {
  bool changed = false;
  if (out_folded_bare_si != nullptr) {
    *out_folded_bare_si = false;
  }
  auto recompute_live_after = [&]() {
    return ComputeBlockHardRegLiveAfter(cfg, b, *insns, /*gp64=*/false, /*fp64=*/false,
                                        /*epilogue_delay_override=*/nullptr,
                                        compute_live_in_when_sideband_empty);
  };
  // Per `mips.md` (`adddi3_internal_1`, `subdi3_internal`, `ashldi3_internal3`,
  // `ashrdi3_internal3`, `lshrdi3_internal3`, `adddi3_internal_2`), the carry/
  // shift temp `tmp` is a `match_scratch` already overwritten by the assembly
  // sequence and never live into an unannotated `CALL_INSN` unless explicitly
  // referenced in `call_fusage`.
  auto recompute_live_after_scratch = [&]() {
    return ComputeBlockHardRegLiveAfter(
        cfg, b, *insns, /*gp64=*/false, /*fp64=*/false,
        /*epilogue_delay_override=*/nullptr, compute_live_in_when_sideband_empty,
        /*include_unannotated_call_arg_uses=*/false, scratch_live_in_override);
  };
  std::vector<MipsHardRegSet> live_after = recompute_live_after();
  std::vector<MipsHardRegSet> live_after_scratch = recompute_live_after_scratch();
  auto refresh_liveness = [&]() {
    live_after = recompute_live_after();
    live_after_scratch = recompute_live_after_scratch();
  };

  for (size_t i = 0; i < insns->size(); ++i) {
    // 1. Widening 32x32->64 multiply (`mulsidi3_internal` / `umulsidi3_internal`),
    // supporting both `[mfhi; mflo]` and `[mflo; mfhi]`.
    const RtlExpr& pat_i = (*insns)[i].pattern;
    if (!require_explicit_di_subreg && pat_i.op == RtlOp::kParallel && pat_i.children.size() == 3 &&
        pat_i.children[0].IsSet() && pat_i.children[0].SetDest().IsReg() &&
        pat_i.children[0].SetDest().mode == RtlMachineMode::kSi &&
        pat_i.children[0].SetDest().RegNo() == 64 && pat_i.children[1].op == RtlOp::kClobber &&
        !pat_i.children[1].children.empty() && pat_i.children[1].children[0].IsReg() &&
        pat_i.children[1].children[0].RegNo() == 65 && pat_i.children[2].op == RtlOp::kClobber &&
        !pat_i.children[2].children.empty() && pat_i.children[2].children[0].IsReg() &&
        pat_i.children[2].children[0].RegNo() == 66) {
      const RtlExpr& trunc = pat_i.children[0].SetSrc();
      if (trunc.op == RtlOp::kTruncate && trunc.children.size() == 1 &&
          trunc.children[0].op == RtlOp::kLshiftrt && trunc.children[0].children.size() == 2 &&
          trunc.children[0].children[0].op == RtlOp::kMult &&
          trunc.children[0].children[0].mode == RtlMachineMode::kDi &&
          trunc.children[0].children[1].IsConstInt() &&
          trunc.children[0].children[1].int_val == 32) {
        for (size_t j = i + 1; j + 1 < insns->size(); ++j) {
          const RtlExpr& p0 = (*insns)[j].pattern;
          const RtlExpr& p1 = (*insns)[j + 1].pattern;
          int r_hi = -1;
          int r_lo = -1;
          bool matched_mf = false;
          RtlFlags dst_flags;
          if (p0.IsSet() && p1.IsSet() && IsPlainSiGpr(p0.SetDest(), &r_hi) &&
              !p0.SetDest().flags.volatil && IsPlainSiGpr(p1.SetDest(), &r_lo) &&
              !p1.SetDest().flags.volatil && p0.SetSrc().IsReg() && p1.SetSrc().IsReg()) {
            if (p0.SetSrc().RegNo() == 64 && p1.SetSrc().RegNo() == 65 && IsValidGp32DiPair(r_hi) &&
                r_lo == r_hi + 1) {
              matched_mf = true;
              dst_flags = p0.SetDest().flags;
            } else if (p0.SetSrc().RegNo() == 65 && p1.SetSrc().RegNo() == 64 &&
                       IsValidGp32DiPair(r_lo) && r_hi == r_lo + 1) {
              std::swap(r_hi, r_lo);
              matched_mf = true;
              dst_flags = p1.SetDest().flags;
            }
          }
          if (matched_mf && !live_after[j + 1].Test(64) && !live_after[j + 1].Test(65)) {
            RtlExpr mult_di = trunc.children[0].children[0];
            (*insns)[i] = MakeFoldedInsn(
                RtlExpr::MakeParallel({
                    RtlExpr::MakeSet(RtlExpr::MakeReg(RtlMachineMode::kDi, 64), std::move(mult_di)),
                    RtlExpr::MakeClobber(RtlExpr::MakeReg(RtlMachineMode::kSi, 66)),
                }),
                mark_newly_folded_sentinel);
            (*insns)[j] = MakeFoldedInsn(
                RtlExpr::MakeSet(RtlExpr::MakeReg(RtlMachineMode::kDi, r_hi, dst_flags),
                                 RtlExpr::MakeReg(RtlMachineMode::kDi, 64)),
                mark_newly_folded_sentinel);
            insns->erase(insns->begin() + static_cast<ptrdiff_t>(j + 1));
            refresh_liveness();
            changed = true;
            if (out_folded_bare_si != nullptr) *out_folded_bare_si = true;
            break;
          }
          if (IsBarrierForFolding(p0) || p0.ContainsReg(64) || p0.ContainsReg(65)) {
            break;
          }
        }
      }
    }

    // 2a-5a. 4-instruction `DImode` idioms.
    if (i + 3 < insns->size() &&
        (!require_explicit_di_subreg || HasExplicitDiSubregInRange(*insns, i, 4))) {
      const bool has_subreg_4 = HasAnyExplicitDiSubregInRange(*insns, i, 4);
      const RtlExpr& p0 = (*insns)[i].pattern;
      const RtlExpr& p1 = (*insns)[i + 1].pattern;
      const RtlExpr& p2 = (*insns)[i + 2].pattern;
      const RtlExpr& p3 = (*insns)[i + 3].pattern;
      int d_lo = -1, x_lo = -1, y_lo = -1;
      int tmp = -1, cmp_lo = -1, carry_rhs = -1;
      int d_hi = -1, x_hi = -1, y_hi = -1;
      int d_hi2 = -1, sum_lhs = -1, sum_rhs = -1;
      RtlFlags dst_flags, x_flags, y_flags;
      if (p0.IsSet() && ExtractGp32SiWordGpr(p0.SetDest(), &d_lo) &&
          p0.SetSrc().op == RtlOp::kPlus && p0.SetSrc().children.size() == 2 &&
          ExtractGp32SiWordGpr(p0.SetSrc().children[0], &x_lo) &&
          ExtractGp32SiWordGpr(p0.SetSrc().children[1], &y_lo) && p1.IsSet() &&
          ExtractGp32SiWordGpr(p1.SetDest(), &tmp) && p1.SetSrc().op == RtlOp::kLtu &&
          p1.SetSrc().children.size() == 2 &&
          ExtractGp32SiWordGpr(p1.SetSrc().children[0], &cmp_lo) &&
          ExtractGp32SiWordGpr(p1.SetSrc().children[1], &carry_rhs) && p2.IsSet() &&
          ExtractGp32SiWordGpr(p2.SetDest(), &d_hi) && p2.SetSrc().op == RtlOp::kPlus &&
          p2.SetSrc().children.size() == 2 &&
          ExtractGp32SiWordGpr(p2.SetSrc().children[0], &x_hi, &x_flags) &&
          ExtractGp32SiWordGpr(p2.SetSrc().children[1], &y_hi, &y_flags) && p3.IsSet() &&
          ExtractGp32SiWordGpr(p3.SetDest(), &d_hi2, &dst_flags) &&
          p3.SetSrc().op == RtlOp::kPlus && p3.SetSrc().children.size() == 2 &&
          ExtractGp32SiWordGpr(p3.SetSrc().children[0], &sum_lhs) &&
          ExtractGp32SiWordGpr(p3.SetSrc().children[1], &sum_rhs)) {
        const bool sum_matches =
            (sum_lhs == d_hi && sum_rhs == tmp) || (sum_lhs == tmp && sum_rhs == d_hi);
        int a_hi = -1;
        int b_hi = -1;
        RtlFlags a_flags, b_flags;
        if ((x_lo == x_hi + 1 && y_lo == y_hi + 1) || (x_lo == y_hi + 1 && y_lo == x_hi + 1)) {
          a_hi = x_hi;
          b_hi = y_hi;
          a_flags = x_flags;
          b_flags = y_flags;
        }
        if (a_hi != -1 && carry_rhs == a_hi + 1 && carry_rhs != b_hi + 1 && d_hi != b_hi) {
          std::swap(a_hi, b_hi);
          std::swap(a_flags, b_flags);
        }
        if (IsValidGp32DiPair(d_hi) && d_lo == d_hi + 1 && d_hi2 == d_hi && cmp_lo == d_lo &&
            sum_matches && a_hi != -1 && IsValidGp32DiPair(a_hi) && IsValidGp32DiPair(b_hi) &&
            carry_rhs == b_hi + 1 && tmp != d_hi && tmp != d_lo &&
            !live_after_scratch[i + 3].Test(tmp)) {
          (*insns)[i] = MakeFoldedInsn(
              RtlExpr::MakeParallel({
                  RtlExpr::MakeSet(
                      RtlExpr::MakeReg(RtlMachineMode::kDi, d_hi, dst_flags),
                      RtlExpr::MakeBinary(RtlOp::kPlus, RtlMachineMode::kDi,
                                          RtlExpr::MakeReg(RtlMachineMode::kDi, a_hi, a_flags),
                                          RtlExpr::MakeReg(RtlMachineMode::kDi, b_hi, b_flags))),
                  RtlExpr::MakeClobber(RtlExpr::MakeReg(RtlMachineMode::kSi, tmp)),
              }),
              mark_newly_folded_sentinel);
          insns->erase(insns->begin() + static_cast<ptrdiff_t>(i + 1),
                       insns->begin() + static_cast<ptrdiff_t>(i + 4));
          refresh_liveness();
          changed = true;
          if (!has_subreg_4 && out_folded_bare_si != nullptr) *out_folded_bare_si = true;
          continue;
        }
      }

      // 2b. Self-double `adddi3_internal_1` (`srl tmp, dL, 31; sll dH, dH, 1; sll dL, dL, 1;
      // addu dH, dH, tmp`).
      if (p0.IsSet() && ExtractGp32SiWordGpr(p0.SetDest(), &tmp) &&
          p0.SetSrc().op == RtlOp::kLshiftrt && p0.SetSrc().children.size() == 2 &&
          ExtractGp32SiWordGpr(p0.SetSrc().children[0], &d_lo) &&
          p0.SetSrc().children[1].IsConstInt() && p0.SetSrc().children[1].int_val == 31 &&
          p1.IsSet() && ExtractGp32SiWordGpr(p1.SetDest(), &d_hi) &&
          p1.SetSrc().op == RtlOp::kAshift && p1.SetSrc().children.size() == 2 &&
          ExtractGp32SiWordGpr(p1.SetSrc().children[0], &x_hi, &x_flags) &&
          p1.SetSrc().children[1].IsConstInt() && p1.SetSrc().children[1].int_val == 1 &&
          p2.IsSet() && ExtractGp32SiWordGpr(p2.SetDest(), &y_lo) &&
          p2.SetSrc().op == RtlOp::kAshift && p2.SetSrc().children.size() == 2 &&
          ExtractGp32SiWordGpr(p2.SetSrc().children[0], &x_lo) &&
          p2.SetSrc().children[1].IsConstInt() && p2.SetSrc().children[1].int_val == 1 &&
          p3.IsSet() && ExtractGp32SiWordGpr(p3.SetDest(), &d_hi2, &dst_flags) &&
          p3.SetSrc().op == RtlOp::kPlus && p3.SetSrc().children.size() == 2 &&
          ExtractGp32SiWordGpr(p3.SetSrc().children[0], &sum_lhs) &&
          ExtractGp32SiWordGpr(p3.SetSrc().children[1], &sum_rhs) && IsValidGp32DiPair(d_hi) &&
          d_lo == d_hi + 1 && x_hi == d_hi && y_lo == d_lo && x_lo == d_lo && d_hi2 == d_hi &&
          ((sum_lhs == d_hi && sum_rhs == tmp) || (sum_lhs == tmp && sum_rhs == d_hi)) &&
          tmp != d_hi && tmp != d_lo && !live_after_scratch[i + 3].Test(tmp)) {
        (*insns)[i] = MakeFoldedInsn(
            RtlExpr::MakeParallel({
                RtlExpr::MakeSet(
                    RtlExpr::MakeReg(RtlMachineMode::kDi, d_hi, dst_flags),
                    RtlExpr::MakeBinary(RtlOp::kPlus, RtlMachineMode::kDi,
                                        RtlExpr::MakeReg(RtlMachineMode::kDi, d_hi, x_flags),
                                        RtlExpr::MakeReg(RtlMachineMode::kDi, d_hi, x_flags))),
                RtlExpr::MakeClobber(RtlExpr::MakeReg(RtlMachineMode::kSi, tmp)),
            }),
            mark_newly_folded_sentinel);
        insns->erase(insns->begin() + static_cast<ptrdiff_t>(i + 1),
                     insns->begin() + static_cast<ptrdiff_t>(i + 4));
        refresh_liveness();
        changed = true;
        if (!has_subreg_4 && out_folded_bare_si != nullptr) *out_folded_bare_si = true;
        continue;
      }

      // 3. 4-insn `subdi3_internal` (`sltu tmp, aL, bL; subu dL, aL, bL; subu dH, aH, bH;
      // subu dH, dH, tmp`).
      if (p0.IsSet() && ExtractGp32SiWordGpr(p0.SetDest(), &tmp) && p0.SetSrc().op == RtlOp::kLtu &&
          p0.SetSrc().children.size() == 2 &&
          ExtractGp32SiWordGpr(p0.SetSrc().children[0], &x_lo) &&
          ExtractGp32SiWordGpr(p0.SetSrc().children[1], &y_lo) && p1.IsSet() &&
          ExtractGp32SiWordGpr(p1.SetDest(), &d_lo) && p1.SetSrc().op == RtlOp::kMinus &&
          p1.SetSrc().children.size() == 2 &&
          ExtractGp32SiWordGpr(p1.SetSrc().children[0], &cmp_lo) &&
          ExtractGp32SiWordGpr(p1.SetSrc().children[1], &carry_rhs) && p2.IsSet() &&
          ExtractGp32SiWordGpr(p2.SetDest(), &d_hi) && p2.SetSrc().op == RtlOp::kMinus &&
          p2.SetSrc().children.size() == 2 &&
          ExtractGp32SiWordGpr(p2.SetSrc().children[0], &x_hi, &x_flags) &&
          ExtractGp32SiWordGpr(p2.SetSrc().children[1], &y_hi, &y_flags) && p3.IsSet() &&
          ExtractGp32SiWordGpr(p3.SetDest(), &d_hi2, &dst_flags) &&
          p3.SetSrc().op == RtlOp::kMinus && p3.SetSrc().children.size() == 2 &&
          ExtractGp32SiWordGpr(p3.SetSrc().children[0], &sum_lhs) &&
          ExtractGp32SiWordGpr(p3.SetSrc().children[1], &sum_rhs) && IsValidGp32DiPair(d_hi) &&
          d_lo == d_hi + 1 && IsValidGp32DiPair(x_hi) && x_lo == x_hi + 1 &&
          IsValidGp32DiPair(y_hi) && y_lo == y_hi + 1 && cmp_lo == x_lo && carry_rhs == y_lo &&
          d_hi2 == d_hi && sum_lhs == d_hi && sum_rhs == tmp && tmp != d_hi && tmp != d_lo &&
          !live_after_scratch[i + 3].Test(tmp)) {
        (*insns)[i] = MakeFoldedInsn(
            RtlExpr::MakeParallel({
                RtlExpr::MakeSet(
                    RtlExpr::MakeReg(RtlMachineMode::kDi, d_hi, dst_flags),
                    RtlExpr::MakeBinary(RtlOp::kMinus, RtlMachineMode::kDi,
                                        RtlExpr::MakeReg(RtlMachineMode::kDi, x_hi, x_flags),
                                        RtlExpr::MakeReg(RtlMachineMode::kDi, y_hi, y_flags))),
                RtlExpr::MakeClobber(RtlExpr::MakeReg(RtlMachineMode::kSi, tmp)),
            }),
            mark_newly_folded_sentinel);
        insns->erase(insns->begin() + static_cast<ptrdiff_t>(i + 1),
                     insns->begin() + static_cast<ptrdiff_t>(i + 4));
        refresh_liveness();
        changed = true;
        if (!has_subreg_4 && out_folded_bare_si != nullptr) *out_folded_bare_si = true;
        continue;
      }

      // 3b. 4-insn `negdi2_internal` (`config/mips/mips.md:1705-1717`).
      if (TryFoldNegdi2InternalAt(i, live_after_scratch, mark_newly_folded_sentinel, insns)) {
        refresh_liveness();
        changed = true;
        if (!has_subreg_4 && out_folded_bare_si != nullptr) *out_folded_bare_si = true;
        continue;
      }

      // 4a & 5a. 4-insn `ashldi3_internal3` / `ashrdi3_internal3` / `lshrdi3_internal3`.
      if (TryFoldDiShift4InsnAt(i, live_after_scratch, mark_newly_folded_sentinel, insns)) {
        refresh_liveness();
        changed = true;
        if (!has_subreg_4 && out_folded_bare_si != nullptr) *out_folded_bare_si = true;
        continue;
      }
    }

    // 2c. 3/4-insn `adddi3_internal_2` (`config/mips/mips.md:482-494`, `small_int`).
    const bool has_subreg_add = HasAnyExplicitDiSubregInRange(*insns, i, 3);
    if (TryFoldAdddi3SmallIntAt(i, live_after_scratch, mark_newly_folded_sentinel,
                                require_explicit_di_subreg, insns)) {
      refresh_liveness();
      changed = true;
      if (!has_subreg_add && out_folded_bare_si != nullptr) *out_folded_bare_si = true;
      continue;
    }

    // 4b & 5b. 2-insn `ashldi3_internal2` / `lshrdi3_internal2` / `ashrdi3_internal2`.
    const bool has_subreg_2 = i + 1 < insns->size() && HasAnyExplicitDiSubregInRange(*insns, i, 2);
    if (i + 1 < insns->size() &&
        (!require_explicit_di_subreg || HasExplicitDiSubregInRange(*insns, i, 2)) &&
        TryFoldDiShift2InsnAt(i, live_after, mark_newly_folded_sentinel, insns)) {
      refresh_liveness();
      changed = true;
      if (!has_subreg_2 && out_folded_bare_si != nullptr) *out_folded_bare_si = true;
      continue;
    }
  }
  return changed;
}

// Mirrors `config/mips/mips.c:1368-1402` (`mips_move_2words`) and
// `config/mips/mips.md:3037-3059` (`movdi_internal`, which has no splitter for
// `const_double`): returns true if scanning forward from `start_idx` in `insns`
// encounters a plain `SImode` read of `d_hi` or `d_lo` before any `DImode` read
// (or call consuming arg pair `$a0:$a1`/`$a2:$a3`), or kills both halves without
// any `DImode` read.
bool PairConsumedAsPlainSiInBlock(const std::vector<RtlPatternAndNotes>& insns, size_t start_idx,
                                  int d_hi, int d_lo) {
  bool hi_live = true;
  bool lo_live = true;
  for (size_t k = start_idx; k < insns.size() && (hi_live || lo_live); ++k) {
    bool saw_di_read = false;
    bool saw_si_read = false;
    bool saw_call = false;
    bool def_hi = false;
    bool def_lo = false;
    auto inspect_read = [&](const RtlExpr& expr) {
      expr.Visit([&](const RtlExpr& n) {
        if (n.op == RtlOp::kCall) {
          saw_call = true;
        }
        if (!n.IsReg() || n.IsArgPointerReg()) return;
        const int r = n.RegNo();
        if (n.mode == RtlMachineMode::kDi && r == d_hi) {
          saw_di_read = true;
        } else if (n.mode == RtlMachineMode::kSi &&
                   ((hi_live && r == d_hi) || (lo_live && r == d_lo))) {
          saw_si_read = true;
        }
      });
    };
    auto inspect_elem = [&](const auto& self, const RtlExpr& e) -> void {
      if (e.op == RtlOp::kNote) return;
      if (e.op == RtlOp::kParallel) {
        for (const RtlExpr& ch : e.children) self(self, ch);
        return;
      }
      if (e.op == RtlOp::kSequence) {
        for (const RtlExpr& sub : e.children) {
          if (!sub.children.empty()) self(self, sub.children[0]);
        }
        return;
      }
      if (e.IsSet() && e.children.size() == 2) {
        inspect_read(e.SetSrc());
        const RtlExpr& dst = e.SetDest();
        if (dst.IsMem()) {
          inspect_read(dst);
        } else if (dst.IsReg() && !dst.IsArgPointerReg()) {
          const int dr = dst.RegNo();
          if (dr == d_hi) def_hi = true;
          if (dr == d_lo || (dst.mode == RtlMachineMode::kDi && dr == d_hi)) def_lo = true;
        } else if (dst.IsSubreg() && !dst.children.empty() && dst.children[0].IsReg() &&
                   !dst.children[0].IsArgPointerReg()) {
          const int dr = dst.children[0].RegNo() + static_cast<int>(dst.int_val);
          if (dr == d_hi) def_hi = true;
          if (dr == d_lo) def_lo = true;
        } else {
          inspect_read(dst);
        }
        return;
      }
      if (e.op == RtlOp::kClobber && !e.children.empty()) {
        const RtlExpr& c = e.children[0];
        if (c.IsReg() && !c.IsArgPointerReg()) {
          const int cr = c.RegNo();
          if (cr == d_hi) def_hi = true;
          if (cr == d_lo || (c.mode == RtlMachineMode::kDi && cr == d_hi)) def_lo = true;
        } else if (c.IsMem()) {
          inspect_read(c);
        }
        return;
      }
      inspect_read(e);
    };
    inspect_elem(inspect_elem, insns[k].pattern);
    if (saw_di_read) return false;
    if (saw_call) {
      if (d_hi == 4 || d_hi == 6) return false;
      if (d_hi < 16 || d_hi == 24) return true;
    }
    if (saw_si_read) return true;
    if (def_hi) hi_live = false;
    if (def_lo) lo_live = false;
  }
  return !hi_live && !lo_live;
}

bool FoldGp32DiConstLoadsAndExitUse(const absl::btree_set<int>& compare_di_pairs,
                                    const MipsWitnessedDiFoldOptions& options,
                                    std::vector<std::vector<RtlPatternAndNotes>>* blocks,
                                    std::vector<bool>* out_block_folded_bare_si) {
  bool changed = false;
  // 3. Collect all even GPRs now known to hold `DImode` values, and fold contiguous
  // 64-bit constant loads into `(dH, dL = dH + 1)`, where each 32-bit half is
  // either a 1-insn `const_int`/`ori $r, $0, C` or a 2-insn GAS-expanded
  // `lui $r, HI; ori $r, $r, LO` (`config/mips/mips.c:1368-1402`, `mips_move_2words`).
  absl::btree_set<int> di_even_regs = compare_di_pairs;
  bool dummy_any_di = false;
  CollectExistingDiEvenRegs(*blocks, &di_even_regs, &dummy_any_di);

  auto parse_si_const_half = [](const std::vector<RtlPatternAndNotes>& blk_insns, size_t pos,
                                int* out_reg, int64_t* out_val, size_t* out_len,
                                bool* out_was_split) -> bool {
    if (pos >= blk_insns.size()) {
      return false;
    }
    const RtlExpr& p0 = blk_insns[pos].pattern;
    int r0 = -1;
    if (!p0.IsSet() || !IsPlainSiGpr(p0.SetDest(), &r0) || p0.SetDest().flags.volatil) {
      return false;
    }
    if (pos + 1 < blk_insns.size() && p0.SetSrc().IsConstInt()) {
      const int64_t hi = p0.SetSrc().int_val;
      const RtlExpr& p1 = blk_insns[pos + 1].pattern;
      int r1 = -1;
      if (hi != 0 && (hi & 0xffff) == 0 && p1.IsSet() && IsPlainSiGpr(p1.SetDest(), &r1) &&
          r1 == r0 && p1.SetSrc().op == RtlOp::kIor && p1.SetSrc().mode == RtlMachineMode::kSi &&
          p1.SetSrc().children.size() == 2 && p1.SetSrc().children[0].IsReg() &&
          p1.SetSrc().children[0].mode == RtlMachineMode::kSi &&
          p1.SetSrc().children[0].RegNo() == r0 && p1.SetSrc().children[1].IsConstInt() &&
          p1.SetSrc().children[1].int_val > 0 && p1.SetSrc().children[1].int_val <= 0xffff) {
        const uint32_t combined =
            static_cast<uint32_t>(hi) | static_cast<uint32_t>(p1.SetSrc().children[1].int_val);
        *out_reg = r0;
        *out_val = static_cast<int32_t>(combined);
        *out_len = 2;
        *out_was_split = true;
        return true;
      }
    }
    if (p0.SetSrc().IsConstInt()) {
      *out_reg = r0;
      *out_val = p0.SetSrc().int_val;
      *out_len = 1;
      *out_was_split = false;
      return true;
    }
    if (p0.SetSrc().op == RtlOp::kIor && p0.SetSrc().mode == RtlMachineMode::kSi &&
        p0.SetSrc().children.size() == 2 && p0.SetSrc().children[0].IsReg() &&
        !p0.SetSrc().children[0].IsArgPointerReg() && p0.SetSrc().children[0].RegNo() == 0 &&
        p0.SetSrc().children[1].IsConstInt() && p0.SetSrc().children[1].int_val >= 0 &&
        p0.SetSrc().children[1].int_val <= 0xffff) {
      *out_reg = r0;
      *out_val = p0.SetSrc().children[1].int_val;
      *out_len = 1;
      *out_was_split = false;
      return true;
    }
    return false;
  };

  for (size_t b = 0; b < blocks->size(); ++b) {
    auto& insns = (*blocks)[b];
    for (size_t i = 0; i + 1 < insns.size(); ++i) {
      int d_hi = -1, d_lo = -1;
      int64_t hi_val = 0, lo_val = 0;
      size_t len0 = 0, len1 = 0;
      bool split0 = false, split1 = false;
      if (parse_si_const_half(insns, i, &d_hi, &hi_val, &len0, &split0) &&
          IsValidGp32DiPair(d_hi) && di_even_regs.contains(d_hi) &&
          parse_si_const_half(insns, i + len0, &d_lo, &lo_val, &len1, &split1) &&
          d_lo == d_hi + 1) {
        const size_t total_len = len0 + len1;
        // Mirrors `config/mips/mips.md:3037-3059, 3208-3221`: `movdi_internal`
        // has no splitter for `const_double`, so a split `lui + ori` carrying
        // `REG_EQUAL` originated from `movsi_internal` `large_int` splitting
        // rather than `mips_move_2words`.
        auto has_reg_equal = [](const RtlPatternAndNotes& pn) {
          return std::any_of(pn.reg_notes.begin(), pn.reg_notes.end(), [](const RtlRegNote& note) {
            return note.kind == RtlMachineMode::kRegEqual;
          });
        };
        if ((split0 && has_reg_equal(insns[i + len0 - 1])) ||
            (split1 && has_reg_equal(insns[i + total_len - 1]))) {
          continue;
        }
        // Guard against folding two unrelated 32-bit constants in `(d_hi, d_lo)`
        // when any later in-block consumer reads `d_hi` or `d_lo` in plain
        // `SImode` before a `DImode` use (outside a 64-bit compare).
        if (i + total_len < insns.size() && !compare_di_pairs.contains(d_hi) &&
            PairConsumedAsPlainSiInBlock(insns, i + total_len, d_hi, d_lo)) {
          continue;
        }
        const RtlFlags dst_flags = insns[i].pattern.SetDest().flags;
        RtlExpr src_const = (hi_val == 0 && lo_val == 0)
                                ? RtlExpr::MakeConstInt(0)
                                : (((split0 || split1) &&
                                    ((hi_val == 0 && lo_val > 0) || (hi_val == -1 && lo_val < 0)))
                                       ? RtlExpr::MakeConstInt(lo_val)
                                       : MakeDiConstDouble(lo_val, hi_val));
        insns[i] =
            MakeFoldedInsn(RtlExpr::MakeSet(RtlExpr::MakeReg(RtlMachineMode::kDi, d_hi, dst_flags),
                                            std::move(src_const)),
                           options.mark_newly_folded_sentinel);
        insns.erase(insns.begin() + static_cast<ptrdiff_t>(i + 1),
                    insns.begin() + static_cast<ptrdiff_t>(i + total_len));
        if (out_block_folded_bare_si != nullptr && b < out_block_folded_bare_si->size()) {
          (*out_block_folded_bare_si)[b] = true;
        }
        changed = true;
      }
    }

    // Upgrade `(use (reg/i:SI 2))` to `(use (reg/i:DI 2))` if `$2` is defined as `DImode`
    // in this exit block without being overwritten in `SImode`.
    bool reg2_defined_di_in_blk = false;
    bool reg2_defined_si_after_di = false;
    for (const auto& pn : insns) {
      auto check_set_reg2 = [&](const RtlExpr& elem) {
        if (elem.IsSet() && elem.SetDest().IsReg() && elem.SetDest().RegNo() == 2) {
          if (elem.SetDest().mode == RtlMachineMode::kDi) {
            reg2_defined_di_in_blk = true;
            reg2_defined_si_after_di = false;
          } else {
            reg2_defined_si_after_di = true;
          }
        }
      };
      auto inspect_pat = [&](const RtlExpr& pat) {
        if (pat.IsParallel()) {
          for (const RtlExpr& ch : pat.children) {
            check_set_reg2(ch);
          }
        } else {
          check_set_reg2(pat);
        }
      };
      if (pn.pattern.op == RtlOp::kSequence && pn.pattern.children.size() >= 2 &&
          !pn.pattern.children[1].children.empty()) {
        inspect_pat(pn.pattern.children[1].children[0]);
      } else {
        inspect_pat(pn.pattern);
      }
    }
    if (reg2_defined_di_in_blk && !reg2_defined_si_after_di) {
      for (auto& pn : insns) {
        if (pn.pattern.op == RtlOp::kUse && pn.pattern.children.size() == 1 &&
            pn.pattern.children[0].IsReg() && pn.pattern.children[0].RegNo() == 2 &&
            pn.pattern.children[0].mode == RtlMachineMode::kSi) {
          pn.pattern.children[0].mode = RtlMachineMode::kDi;
          for (RtlRegNote& note : pn.reg_notes) {
            if (note.kind == RtlMachineMode::kRegDead && note.datum.IsReg() &&
                note.datum.RegNo() == 2 && note.datum.mode == RtlMachineMode::kSi) {
              note.datum.mode = RtlMachineMode::kDi;
            }
          }
          changed = true;
        }
      }
    }
  }
  return changed;
}

bool TryFoldGp32DiWitnessedIdioms(const RtlControlFlowGraph& cfg, int frame_size,
                                  const absl::btree_set<int>& compare_di_pairs,
                                  const absl::btree_set<int>& existing_di_regs,
                                  const MipsWitnessedDiFoldOptions& options,
                                  std::vector<std::vector<RtlPatternAndNotes>>* blocks,
                                  std::vector<bool>* out_block_folded_bare_si) {
  const absl::btree_set<std::pair<int, int64_t>> caller_save_pair_slots =
      CollectGp32CallerSavePairSlots(*blocks, frame_size);
  if (out_block_folded_bare_si != nullptr) {
    out_block_folded_bare_si->assign(blocks->size(), false);
  }
  auto mark_bare_si = [&](size_t blk_idx) {
    if (out_block_folded_bare_si != nullptr && blk_idx < out_block_folded_bare_si->size()) {
      (*out_block_folded_bare_si)[blk_idx] = true;
    }
  };
  bool changed = false;
  for (size_t b = 0; b < blocks->size(); ++b) {
    auto& insns = (*blocks)[b];
    const bool is_exit_blk = cfg.rpo_blocks[b].successors.empty();
    MipsHardRegSet defined_so_far;

    for (size_t i = 0; i < insns.size(); ++i) {
      // 1. Contiguous 2-insn `anddi3`, `iordi3`, `xordi3`, `movdi` load, and `movdi` store.
      if (i + 1 < insns.size()) {
        const RtlExpr& p0 = insns[i].pattern;
        const RtlExpr& p1 = insns[i + 1].pattern;

        if (p0.IsSet() && p1.IsSet()) {
          int d_hi = -1, d_lo = -1, a_hi = -1, b_hi = -1, a_lo = -1, b_lo = -1;
          RtlFlags d_flags, a_flags, b_flags;
          const RtlOp op0 = p0.SetSrc().op;
          if ((op0 == RtlOp::kAnd || op0 == RtlOp::kIor || op0 == RtlOp::kXor) &&
              p1.SetSrc().op == op0 && p0.SetSrc().children.size() == 2 &&
              p1.SetSrc().children.size() == 2 &&
              ExtractGp32SiWordGpr(p0.SetDest(), &d_hi, &d_flags) &&
              ExtractGp32SiWordGpr(p1.SetDest(), &d_lo) && IsValidGp32DiPair(d_hi) &&
              d_lo == d_hi + 1 && ExtractGp32SiWordGpr(p0.SetSrc().children[0], &a_hi, &a_flags) &&
              ExtractGp32SiWordGpr(p0.SetSrc().children[1], &b_hi, &b_flags) &&
              ExtractGp32SiWordGpr(p1.SetSrc().children[0], &a_lo) &&
              ExtractGp32SiWordGpr(p1.SetSrc().children[1], &b_lo)) {
            const bool all_subreg = IsExplicitDiSubreg(p0.SetDest()) &&
                                    IsExplicitDiSubreg(p1.SetDest()) &&
                                    IsExplicitDiSubreg(p0.SetSrc().children[0]) &&
                                    IsExplicitDiSubreg(p0.SetSrc().children[1]) &&
                                    IsExplicitDiSubreg(p1.SetSrc().children[0]) &&
                                    IsExplicitDiSubreg(p1.SetSrc().children[1]);
            if (a_lo == b_hi + 1 && b_lo == a_hi + 1) {
              std::swap(a_lo, b_lo);
            }
            if (!(all_subreg && HasReorgZeroedDeadNoteInRange(insns, i, 2)) &&
                IsValidGp32DiPair(a_hi) && a_lo == a_hi + 1 && IsValidGp32DiPair(b_hi) &&
                b_lo == b_hi + 1) {
              insns[i] = MakeFoldedInsn(
                  RtlExpr::MakeSet(
                      RtlExpr::MakeReg(RtlMachineMode::kDi, d_hi, d_flags),
                      RtlExpr::MakeBinary(op0, RtlMachineMode::kDi,
                                          RtlExpr::MakeReg(RtlMachineMode::kDi, a_hi, a_flags),
                                          RtlExpr::MakeReg(RtlMachineMode::kDi, b_hi, b_flags))),
                  options.mark_newly_folded_sentinel);
              insns.erase(insns.begin() + static_cast<ptrdiff_t>(i + 1));
              defined_so_far.Set(d_hi);
              defined_so_far.Set(d_lo);
              if (!all_subreg) mark_bare_si(b);
              changed = true;
              continue;
            }
          }
          if (op0 == RtlOp::kNot && p1.SetSrc().op == RtlOp::kNot &&
              p0.SetSrc().children.size() == 1 && p1.SetSrc().children.size() == 1 &&
              ExtractGp32SiWordGpr(p0.SetDest(), &d_hi, &d_flags) &&
              ExtractGp32SiWordGpr(p1.SetDest(), &d_lo) && IsValidGp32DiPair(d_hi) &&
              d_lo == d_hi + 1 && ExtractGp32SiWordGpr(p0.SetSrc().children[0], &a_hi, &a_flags) &&
              ExtractGp32SiWordGpr(p1.SetSrc().children[0], &a_lo) && IsValidGp32DiPair(a_hi) &&
              a_lo == a_hi + 1) {
            const bool all_subreg = IsExplicitDiSubreg(p0.SetDest()) &&
                                    IsExplicitDiSubreg(p1.SetDest()) &&
                                    IsExplicitDiSubreg(p0.SetSrc().children[0]) &&
                                    IsExplicitDiSubreg(p1.SetSrc().children[0]);
            if (!(all_subreg && HasReorgZeroedDeadNoteInRange(insns, i, 2))) {
              insns[i] = MakeFoldedInsn(
                  RtlExpr::MakeSet(
                      RtlExpr::MakeReg(RtlMachineMode::kDi, d_hi, d_flags),
                      RtlExpr::MakeUnary(RtlOp::kNot, RtlMachineMode::kDi,
                                         RtlExpr::MakeReg(RtlMachineMode::kDi, a_hi, a_flags))),
                  options.mark_newly_folded_sentinel);
              insns.erase(insns.begin() + static_cast<ptrdiff_t>(i + 1));
              defined_so_far.Set(d_hi);
              defined_so_far.Set(d_lo);
              if (!all_subreg) mark_bare_si(b);
              changed = true;
              continue;
            }
          }

          // `movdi` load (`[dH <- mem(addr0), dL <- mem(addr4)]` when `dH != base`, or
          // `[dL <- mem(addr4), dH <- mem(addr0)]` when `dH == base`).
          int r0 = -1, r1 = -1;
          if (IsPlainSiGpr(p0.SetDest(), &r0) && !p0.SetDest().flags.volatil &&
              IsPlainSiGpr(p1.SetDest(), &r1) && !p1.SetDest().flags.volatil &&
              p0.SetSrc().IsMem() && p0.SetSrc().mode == RtlMachineMode::kSi &&
              !p0.SetSrc().flags.volatil && !p0.SetSrc().flags.in_struct &&
              p0.SetSrc().children.size() == 1 && p1.SetSrc().IsMem() &&
              p1.SetSrc().mode == RtlMachineMode::kSi && !p1.SetSrc().flags.volatil &&
              !p1.SetSrc().flags.in_struct && p1.SetSrc().children.size() == 1) {
            int base_reg = -1;
            int64_t off0 = 0;
            int fold_d_hi = -1;
            RtlExpr fold_addr0;
            RtlFlags dst_flags;
            if (IsValidGp32DiPair(r0) && r1 == r0 + 1 &&
                TryMatchAddrPlusFour(p0.SetSrc().children[0], p1.SetSrc().children[0], &base_reg,
                                     &off0) &&
                r0 != base_reg) {
              fold_d_hi = r0;
              fold_addr0 = p0.SetSrc().children[0];
              dst_flags = p0.SetDest().flags;
            } else if (IsValidGp32DiPair(r1) && r0 == r1 + 1 &&
                       TryMatchAddrPlusFour(p1.SetSrc().children[0], p0.SetSrc().children[0],
                                            &base_reg, &off0) &&
                       r1 == base_reg) {
              fold_d_hi = r1;
              fold_addr0 = p1.SetSrc().children[0];
              dst_flags = p1.SetDest().flags;
            }
            const bool is_epilogue_callee_restore = IsGp32EpilogueCalleeRestoreLoad(
                is_exit_blk, base_reg, fold_d_hi, off0, frame_size, insns, i + 2);
            const bool hi_subword_store =
                IsGp32HiWordConsumedBySubwordStore(insns, i + 2, fold_d_hi);
            const bool aligned_frame_off = (base_reg != 29 && base_reg != 30) || (off0 % 8) == 0;
            const bool is_caller_save_pair = caller_save_pair_slots.contains({base_reg, off0});
            if (fold_d_hi != -1 && !is_epilogue_callee_restore && !hi_subword_store &&
                aligned_frame_off && !is_caller_save_pair) {
              insns[i] = MakeFoldedInsn(
                  RtlExpr::MakeSet(RtlExpr::MakeReg(RtlMachineMode::kDi, fold_d_hi, dst_flags),
                                   RtlExpr::MakeMem(RtlMachineMode::kDi, std::move(fold_addr0))),
                  options.mark_newly_folded_sentinel);
              insns.erase(insns.begin() + static_cast<ptrdiff_t>(i + 1));
              defined_so_far.Set(fold_d_hi);
              defined_so_far.Set(fold_d_hi + 1);
              mark_bare_si(b);
              changed = true;
              continue;
            }
          }

          // `movdi` store (`[mem(addr0) <- sH, mem(addr4) <- sL]`).
          int s0 = -1, s1 = -1;
          if (p0.SetDest().IsMem() && p0.SetDest().mode == RtlMachineMode::kSi &&
              !p0.SetDest().flags.volatil && !p0.SetDest().flags.in_struct &&
              p0.SetDest().children.size() == 1 && p1.SetDest().IsMem() &&
              p1.SetDest().mode == RtlMachineMode::kSi && !p1.SetDest().flags.volatil &&
              !p1.SetDest().flags.in_struct && p1.SetDest().children.size() == 1 &&
              IsPlainSiGpr(p0.SetSrc(), &s0) && !p0.SetSrc().flags.volatil &&
              IsPlainSiGpr(p1.SetSrc(), &s1) && !p1.SetSrc().flags.volatil &&
              IsValidGp32DiPair(s0) && s1 == s0 + 1) {
            int base_reg = -1;
            int64_t off0 = 0;
            if (TryMatchAddrPlusFour(p0.SetDest().children[0], p1.SetDest().children[0], &base_reg,
                                     &off0)) {
              const bool is_prologue_callee_save =
                  b == 0 && base_reg == 29 && IsSavedGprOrRaRegno(s0) && off0 >= 0 &&
                  off0 + 4 < frame_size && !defined_so_far.Test(s0) && !defined_so_far.Test(s1);
              const bool is_prologue_variadic_save =
                  b == 0 && frame_size > 0 && base_reg == 29 && !defined_so_far.Test(29) &&
                  (s0 == 4 || s0 == 6) && off0 == (s0 - 4) * 4 && !defined_so_far.Test(s0) &&
                  !defined_so_far.Test(s1);
              const bool aligned_frame_off = (base_reg != 29 && base_reg != 30) || (off0 % 8) == 0;
              bool separate_si_frame_slots = false;
              if (aligned_frame_off && (base_reg == 29 || base_reg == 30)) {
                bool saw_di_slot = false;
                bool saw_si_read_lo = false;
                bool saw_si_read_hi = false;
                auto extract_base_disp = [&](const RtlExpr& addr, int64_t* out_disp) -> bool {
                  if (addr.op == RtlOp::kReg && addr.RegNo() == base_reg) {
                    *out_disp = 0;
                    return true;
                  }
                  if (addr.op == RtlOp::kPlus && addr.children.size() == 2 &&
                      addr.children[0].op == RtlOp::kReg && addr.children[0].RegNo() == base_reg &&
                      addr.children[1].IsConstInt()) {
                    *out_disp = addr.children[1].int_val;
                    return true;
                  }
                  return false;
                };
                for (size_t qb = 0; qb < blocks->size() && !saw_di_slot; ++qb) {
                  const bool q_is_exit_blk = cfg.rpo_blocks[qb].successors.empty();
                  for (size_t qi = 0; qi < (*blocks)[qb].size(); ++qi) {
                    if (qb == b && (qi == i || qi == i + 1)) {
                      continue;
                    }
                    const RtlExpr& qpat = (*blocks)[qb][qi].pattern;
                    if (qi + 1 < (*blocks)[qb].size() && (qb != b || qi + 1 != i)) {
                      const RtlExpr& qnext = (*blocks)[qb][qi + 1].pattern;
                      int qr0 = -1, qr1 = -1, qbase = -1;
                      int64_t qload_off = 0;
                      if (qpat.IsSet() && qnext.IsSet() && IsPlainSiGpr(qpat.SetDest(), &qr0) &&
                          IsPlainSiGpr(qnext.SetDest(), &qr1) && qpat.SetSrc().IsMem() &&
                          qpat.SetSrc().mode == RtlMachineMode::kSi &&
                          !qpat.SetSrc().flags.volatil && !qpat.SetSrc().flags.in_struct &&
                          qpat.SetSrc().children.size() == 1 && qnext.SetSrc().IsMem() &&
                          qnext.SetSrc().mode == RtlMachineMode::kSi &&
                          !qnext.SetSrc().flags.volatil && !qnext.SetSrc().flags.in_struct &&
                          qnext.SetSrc().children.size() == 1) {
                        int fold_qr = -1;
                        if (IsValidGp32DiPair(qr0) && qr1 == qr0 + 1 &&
                            TryMatchAddrPlusFour(qpat.SetSrc().children[0],
                                                 qnext.SetSrc().children[0], &qbase, &qload_off) &&
                            qr0 != qbase) {
                          fold_qr = qr0;
                        } else if (IsValidGp32DiPair(qr1) && qr0 == qr1 + 1 &&
                                   TryMatchAddrPlusFour(qnext.SetSrc().children[0],
                                                        qpat.SetSrc().children[0], &qbase,
                                                        &qload_off) &&
                                   qr1 == qbase) {
                          fold_qr = qr1;
                        }
                        const bool is_epilogue_restore = IsGp32EpilogueCalleeRestoreLoad(
                            q_is_exit_blk, qbase, fold_qr, qload_off, frame_size, (*blocks)[qb],
                            qi + 2);
                        const bool hi_subword_store =
                            IsGp32HiWordConsumedBySubwordStore((*blocks)[qb], qi + 2, fold_qr);
                        if (fold_qr != -1 && !is_epilogue_restore && !hi_subword_store &&
                            qbase == base_reg && qload_off == off0) {
                          saw_di_slot = true;
                          break;
                        }
                      }
                    }
                    qpat.Visit([&](const RtlExpr& n) {
                      if (n.op != RtlOp::kMem || n.children.empty()) {
                        return;
                      }
                      int64_t qoff = 0;
                      if (!extract_base_disp(n.children[0], &qoff)) {
                        return;
                      }
                      if (n.mode == RtlMachineMode::kDi && qoff == off0) {
                        saw_di_slot = true;
                        return;
                      }
                      const bool is_lhs = qpat.IsSet() && &qpat.SetDest() == &n;
                      if (!is_lhs && n.mode == RtlMachineMode::kSi) {
                        if (qoff == off0) {
                          saw_si_read_lo = true;
                        } else if (qoff == off0 + 4) {
                          saw_si_read_hi = true;
                        }
                      }
                    });
                  }
                }
                separate_si_frame_slots = !saw_di_slot && saw_si_read_lo && saw_si_read_hi;
              }
              if (!is_prologue_callee_save && !is_prologue_variadic_save && aligned_frame_off &&
                  !separate_si_frame_slots && !caller_save_pair_slots.contains({base_reg, off0})) {
                insns[i] = MakeFoldedInsn(
                    RtlExpr::MakeSet(
                        RtlExpr::MakeMem(RtlMachineMode::kDi, p0.SetDest().children[0]),
                        RtlExpr::MakeReg(RtlMachineMode::kDi, s0)),
                    options.mark_newly_folded_sentinel);
                insns.erase(insns.begin() + static_cast<ptrdiff_t>(i + 1));
                mark_bare_si(b);
                changed = true;
                continue;
              }
            }
          }
        }
      }

      // 2. `movdi` reg-reg / HILO move (`[dH <- sH, dL <- sL]` or `[dL <- sL, dH <- sH]`
      // including `[mfhi; mflo]` and `[mflo; mfhi]`).
      auto is_si_gpr_or_hilo = [](const RtlExpr& expr, int* out_reg,
                                  RtlFlags* out_flags = nullptr) -> bool {
        if (ExtractGp32SiWordGpr(expr, out_reg, out_flags)) {
          return true;
        }
        if (expr.op != RtlOp::kReg || expr.mode != RtlMachineMode::kSi) {
          return false;
        }
        const int r = expr.RegNo();
        if (r != 64 && r != 65) {
          return false;
        }
        *out_reg = r;
        if (out_flags != nullptr) *out_flags = expr.flags;
        return true;
      };
      const RtlExpr& pi = insns[i].pattern;
      int di0 = -1, si0 = -1;
      RtlFlags di0_flags, si0_flags;
      if (pi.IsSet() && is_si_gpr_or_hilo(pi.SetDest(), &di0, &di0_flags) &&
          is_si_gpr_or_hilo(pi.SetSrc(), &si0, &si0_flags)) {
        int d_hi = -1, s_hi = -1;
        bool first_is_hi = true;
        if ((IsValidGp32DiPair(di0) || di0 == 64) && (IsValidGp32DiPair(si0) || si0 == 64) &&
            di0 != si0) {
          d_hi = di0;
          s_hi = si0;
        } else if (si0 == 65 && IsValidGp32DiPair(di0 - 1)) {
          d_hi = di0 - 1;
          s_hi = 64;
          first_is_hi = false;
        } else if (IsValidGp32DiPair(di0 - 1) && IsValidGp32DiPair(si0 - 1) && di0 - 1 == si0) {
          d_hi = di0 - 1;
          s_hi = si0 - 1;
          first_is_hi = false;
        }
        bool allow_pair = (d_hi != -1);
        if (allow_pair && (d_hi == 64 || s_hi == 64)) {
          const int gpr_hi = (s_hi == 64) ? d_hi : s_hi;
          allow_pair = existing_di_regs.contains(gpr_hi) || compare_di_pairs.contains(gpr_hi);
          if (allow_pair && s_hi == 64) {
            for (size_t rev = i; rev > 0; --rev) {
              const RtlExpr& prev = insns[rev - 1].pattern;
              if (!prev.ContainsReg(64) && !prev.ContainsReg(65)) {
                continue;
              }
              bool is_divmod = false;
              prev.Visit([&](const RtlExpr& node) {
                if (node.op == RtlOp::kDiv || node.op == RtlOp::kUdiv || node.op == RtlOp::kMod ||
                    node.op == RtlOp::kUmod) {
                  is_divmod = true;
                }
              });
              if (is_divmod) {
                allow_pair = false;
              }
              break;
            }
          }
        }
        if (allow_pair) {
          const int d_lo = d_hi + 1;
          const int s_lo = s_hi + 1;
          const int want_dj = first_is_hi ? d_lo : d_hi;
          const int want_sj = first_is_hi ? s_lo : s_hi;
          const size_t max_j =
              options.allow_noncontiguous_reg_move ? insns.size() : std::min(insns.size(), i + 2);
          bool folded_reg_move = false;
          for (size_t j = i + 1; j < max_j; ++j) {
            const RtlExpr& pj = insns[j].pattern;
            int dj = -1, sj = -1;
            RtlFlags dj_flags, sj_flags;
            if (pj.IsSet() && is_si_gpr_or_hilo(pj.SetDest(), &dj, &dj_flags) &&
                is_si_gpr_or_hilo(pj.SetSrc(), &sj, &sj_flags) && dj == want_dj && sj == want_sj) {
              const bool all_subreg =
                  IsExplicitDiSubreg(pi.SetDest()) && IsExplicitDiSubreg(pi.SetSrc()) &&
                  IsExplicitDiSubreg(pj.SetDest()) && IsExplicitDiSubreg(pj.SetSrc());
              if (all_subreg &&
                  (HasReorgZeroedDeadNote(insns[i]) || HasReorgZeroedDeadNote(insns[j]))) {
                continue;
              }
              const RtlFlags dst_flags = first_is_hi ? di0_flags : dj_flags;
              const RtlFlags src_flags = first_is_hi ? si0_flags : sj_flags;
              insns[i] = MakeFoldedInsn(
                  RtlExpr::MakeSet(RtlExpr::MakeReg(RtlMachineMode::kDi, d_hi, dst_flags),
                                   RtlExpr::MakeReg(RtlMachineMode::kDi, s_hi, src_flags)),
                  options.mark_newly_folded_sentinel);
              insns.erase(insns.begin() + static_cast<ptrdiff_t>(j));
              defined_so_far.Set(d_hi);
              defined_so_far.Set(d_lo);
              if (!all_subreg) mark_bare_si(b);
              changed = true;
              folded_reg_move = true;
              break;
            }
            if (IsBarrierForFolding(pj) || pj.ContainsReg(d_hi) || pj.ContainsReg(d_lo) ||
                pj.ContainsReg(s_hi) || pj.ContainsReg(s_lo)) {
              break;
            }
          }
          if (folded_reg_move) {
            continue;
          }
        }
      }

      MipsHardRegSet defs_i;
      MipsHardRegSet uses_i;
      CollectHardRegDefsAndUses(insns[i].pattern, /*gp64=*/false, /*fp64=*/false, &defs_i, &uses_i);
      defined_so_far.Or(defs_i);
    }
  }

  if (FoldGp32DiConstLoadsAndExitUse(compare_di_pairs, options, blocks, out_block_folded_bare_si)) {
    changed = true;
  }
  return changed;
}

bool IsMovstrsiConstantAddrExpr(const RtlExpr& expr) {
  if (expr.op == RtlOp::kSymbolRef || expr.op == RtlOp::kLabelRef) {
    return true;
  }
  if (expr.op == RtlOp::kConst && expr.children.size() == 1 &&
      expr.children[0].op == RtlOp::kPlus && expr.children[0].children.size() == 2 &&
      (expr.children[0].children[0].op == RtlOp::kSymbolRef ||
       expr.children[0].children[0].op == RtlOp::kLabelRef) &&
      expr.children[0].children[1].IsConstInt()) {
    return true;
  }
  return false;
}

bool MatchConstAddrLoadInsn(const RtlExpr& pat, int* out_reg, const RtlExpr** out_addr) {
  if (!pat.IsSet() || !pat.SetDest().IsReg() || pat.SetDest().mode != RtlMachineMode::kSi) {
    return false;
  }
  const int r = pat.SetDest().RegNo();
  if (r < 2 || r >= 32 || !IsMovstrsiConstantAddrExpr(pat.SetSrc())) {
    return false;
  }
  *out_reg = r;
  *out_addr = &pat.SetSrc();
  return true;
}

// Mirrors `config/mips/mips.c:2581-2664, 2678-2735` (`output_block_move`):
// merges a full 4-chunk `movstrsi_internal` (`kind == 0`) with an immediately
// following `num == 1` scalar load+store tail reusing `clobbers[0]` (e.g.,
// `10B + 1B = 11B`, `16B + 1B = 17B`, `16B + 2B = 18B` upgrading `align 1->2`,
// `16B + 4B = 20B`), and handles `BLOCK_MOVE_NOT_LAST`/`BLOCK_MOVE_LAST` when
// the trailing `num == 1` store fills a delay slot.
bool TryCoalesceTrailingSingleChunkMovstrsiInBlock(
    const RtlControlFlowGraph& cfg, size_t b, const MipsMovstrsiFoldOptions& options,
    std::vector<RtlPatternAndNotes>* insns, std::optional<RtlPatternAndNotes>* epilogue_delay_pn,
    std::vector<MipsHardRegSet>* live_after) {
  const int64_t max_move_bytes = 4 * (options.gp64 ? 8 : 4);
  bool changed = false;
  for (size_t i = 0; i + 1 < insns->size(); ++i) {
    ParsedMovstrsiInsn a;
    if (!ParseMovstrsiInsn((*insns)[i].pattern, &a) || a.kind != 0) {
      continue;
    }
    const int chunks_a = CountOutputBlockMoveChunks(a.bytes, a.align, options.gp64);
    if (chunks_a <= 0 || (chunks_a % 4) != 0) {
      continue;
    }
    int lk_reg = -1, lk_base = -1, lk_w = 0;
    int64_t lk_off = -1;
    if (!MatchMovstrLoad((*insns)[i + 1].pattern, &lk_reg, &lk_base, &lk_off, &lk_w) ||
        lk_base != a.src_base || lk_off != a.src_off + a.bytes || lk_reg != a.clobbers[0] ||
        a.bytes + lk_w > 2 * max_move_bytes) {
      continue;
    }
    int64_t new_align = a.align;
    bool width_ok = false;
    if (a.align >= 4) {
      width_ok = (lk_w <= a.align) && ((a.bytes % 4) == 0 || lk_w <= (a.bytes % 4));
    } else if (a.align == 2) {
      width_ok = (lk_w == 2 && (a.bytes % 4) == 0) || lk_w == 1;
    } else if (a.align == 1) {
      if (lk_w == 2 && a.bytes == max_move_bytes) {
        width_ok = true;
        new_align = 2;
      } else if (lk_w == 1) {
        width_ok = true;
      }
    }
    if (!width_ok ||
        CountOutputBlockMoveChunks(a.bytes + lk_w, new_align, options.gp64) != chunks_a + 1) {
      continue;
    }

    // Normal `BLOCK_MOVE_NORMAL` case: scalar store at `i + 2`.
    if (i + 2 < insns->size()) {
      int sk_reg = -1, sk_base = -1, sk_w = 0;
      int64_t sk_off = -1;
      if (MatchMovstrStore((*insns)[i + 2].pattern, &sk_reg, &sk_base, &sk_off, &sk_w) &&
          sk_reg == lk_reg && sk_w == lk_w && sk_base == a.dst_base &&
          sk_off == a.dst_off + a.bytes && !(*live_after)[i + 2].Test(lk_reg)) {
        RtlExpr merged = (*insns)[i].pattern;
        merged.children[5] = RtlExpr::MakeUse(RtlExpr::MakeConstInt(a.bytes + lk_w));
        merged.children[6] = RtlExpr::MakeUse(RtlExpr::MakeConstInt(new_align));
        (*insns)[i] = MakeFoldedInsn(std::move(merged), options.mark_newly_folded_sentinel);
        insns->erase(insns->begin() + static_cast<ptrdiff_t>(i + 1),
                     insns->begin() + static_cast<ptrdiff_t>(i + 3));
        *live_after = ComputeBlockHardRegLiveAfter(cfg, b, *insns, options.gp64, options.fp64,
                                                   epilogue_delay_pn,
                                                   options.compute_live_in_when_sideband_empty);
        changed = true;
        continue;
      }
    }

    // Split `BLOCK_MOVE_NOT_LAST` + `BLOCK_MOVE_LAST` case: scalar store sits
    // in the delay slot of the immediately following `SEQUENCE` or exit epilogue.
    if (options.allow_delay_slot_split_movstrsi && a.src_off == 0 && a.dst_off == 0) {
      size_t tail_idx = i + 2;
      while (tail_idx < insns->size() && ((*insns)[tail_idx].pattern.op == RtlOp::kUse ||
                                          (*insns)[tail_idx].pattern.op == RtlOp::kClobber)) {
        ++tail_idx;
      }
      RtlExpr* slot_pat = nullptr;
      bool slot_in_seq = false;
      if (tail_idx < insns->size() && (*insns)[tail_idx].pattern.op == RtlOp::kSequence &&
          (*insns)[tail_idx].pattern.children.size() >= 2 &&
          !(*insns)[tail_idx].pattern.children[0].flags.unchanging &&
          !(*insns)[tail_idx].pattern.children[1].flags.in_struct &&
          !(*insns)[tail_idx].pattern.children[1].children.empty()) {
        slot_pat = &(*insns)[tail_idx].pattern.children[1].children[0];
        slot_in_seq = true;
      } else if (tail_idx == insns->size() && epilogue_delay_pn != nullptr &&
                 epilogue_delay_pn->has_value()) {
        slot_pat = &(*epilogue_delay_pn)->pattern;
      }
      bool lk_used_before_slot = false;
      for (size_t u = i + 2; u < tail_idx; ++u) {
        MipsHardRegSet u_defs, u_uses;
        CollectHardRegDefsAndUses((*insns)[u].pattern, options.gp64, options.fp64, &u_defs,
                                  &u_uses);
        if (u_uses.Test(lk_reg)) {
          lk_used_before_slot = true;
          break;
        }
      }
      if (!lk_used_before_slot && slot_in_seq &&
          !(*insns)[tail_idx].pattern.children[0].children.empty()) {
        MipsHardRegSet head_defs, head_uses;
        CollectHardRegDefsAndUses((*insns)[tail_idx].pattern.children[0].children[0], options.gp64,
                                  options.fp64, &head_defs, &head_uses);
        if ((*insns)[tail_idx].pattern.children[0].op == RtlOp::kCallInsn ||
            ContainsCallInExpr((*insns)[tail_idx].pattern.children[0].children[0])) {
          auto sub0 =
              RtlPatternAndNotes::FromSequenceSubInsn((*insns)[tail_idx].pattern.children[0]);
          if (sub0.ok() && sub0->has_explicit_call_fusage) {
            ApplyCallClobbersAndUses(*sub0, options.gp64, options.fp64, &head_defs, &head_uses);
          } else {
            ApplyCallClobbersAndUses((*insns)[tail_idx], options.gp64, options.fp64, &head_defs,
                                     &head_uses);
          }
        }
        if (head_uses.Test(lk_reg)) {
          lk_used_before_slot = true;
        }
      }
      int sk_reg = -1, sk_base = -1, sk_w = 0;
      int64_t sk_off = -1;
      if (slot_pat != nullptr && !lk_used_before_slot &&
          MatchMovstrStore(*slot_pat, &sk_reg, &sk_base, &sk_off, &sk_w) && sk_reg == lk_reg &&
          sk_w == lk_w && sk_base == a.dst_base && sk_off == a.dst_off + a.bytes &&
          (!slot_in_seq || !(*live_after)[tail_idx].Test(lk_reg))) {
        RtlExpr part1 = (*insns)[i].pattern;
        part1.children[5] = RtlExpr::MakeUse(RtlExpr::MakeConstInt(a.bytes + lk_w));
        part1.children[6] = RtlExpr::MakeUse(RtlExpr::MakeConstInt(new_align));
        part1.children[7] = RtlExpr::MakeUse(RtlExpr::MakeConstInt(1));
        RtlExpr part2 = part1;
        part2.children[7] = RtlExpr::MakeUse(RtlExpr::MakeConstInt(2));
        *slot_pat = std::move(part2);
        (*insns)[i] = MakeFoldedInsn(std::move(part1), options.mark_newly_folded_sentinel);
        insns->erase(insns->begin() + static_cast<ptrdiff_t>(i + 1));
        *live_after = ComputeBlockHardRegLiveAfter(cfg, b, *insns, options.gp64, options.fp64,
                                                   epilogue_delay_pn,
                                                   options.compute_live_in_when_sideband_empty);
        changed = true;
      }
    }
  }
  return changed;
}

// Mirrors `config/mips/mips.c:2497-2532` (`output_block_move` `CONSTANT_P` `la`
// scratch allocation): folds `la r_src, src_sym; [la r_dst, dst_sym]` followed
// by `num_regs = 2` (both-const) or `num_regs = 3` (single-const) batches back
// into a single `movstrsi_internal` with constant `(mem:BLK ...)` address(es)
// and clobbers `[clob0, clob1, r_dst, r_src]` / `[clob0, clob1, clob2, r_const]`.
bool TryFoldConstantAddrMovstrsiInBlock(const RtlControlFlowGraph& cfg, size_t b,
                                        const MipsMovstrsiFoldOptions& options,
                                        std::vector<RtlPatternAndNotes>* insns,
                                        std::optional<RtlPatternAndNotes>* epilogue_delay_pn,
                                        std::vector<MipsHardRegSet>* live_after) {
  // `config/mips/mips.c:2350-2364` (`expand_block_move`): initial RTL always
  // copies both addresses into registers via `copy_addr_to_reg`; `CONSTANT_P`
  // `(mem:BLK (symbol_ref ...))` only reaches `movstrsi_internal` via
  // `cse`/`combine` when `optimize > 0` (`toplev.c:2709`).
  if (!options.allow_constant_addr_movstrsi) {
    return false;
  }
  const int64_t max_move_bytes = 4 * (options.gp64 ? 8 : 4);
  bool changed = false;

  for (size_t pos = 0; pos + 1 < insns->size(); ++pos) {
    int r0 = -1;
    const RtlExpr* addr0 = nullptr;
    if (!MatchConstAddrLoadInsn((*insns)[pos].pattern, &r0, &addr0)) {
      continue;
    }
    int r1 = -1;
    const RtlExpr* addr1 = nullptr;
    const bool has_two_la =
        MatchConstAddrLoadInsn((*insns)[pos + 1].pattern, &r1, &addr1) && r1 != r0;

    // Try both-const (`num_regs = 2`: `la src; la dst`) first, then single-const
    // (`num_regs = 3`: `la src` or `la dst`).
    for (int mode = has_two_la ? 0 : 1; mode <= 2; ++mode) {
      if (mode == 0 && !has_two_la) {
        continue;
      }
      const size_t body_start = (mode == 0) ? (pos + 2) : (pos + 1);
      if (body_start >= insns->size()) {
        continue;
      }
      const int num_regs = (mode == 0) ? 2 : 3;
      int src_reg = (mode == 0 || mode == 1) ? r0 : -1;
      int dst_reg = (mode == 0) ? r1 : (mode == 2 ? r0 : -1);

      int64_t total_bytes = 0;
      int64_t eff_align = 0;
      int batch_clobs[3] = {-1, -1, -1};
      int num_batch_clobs = 0;
      int batch_count = 0;
      int prev_chunks = num_regs;
      size_t cur = body_start;
      bool valid = true;

      while (cur < insns->size() && total_bytes < 2 * max_move_bytes) {
        if (batch_count > 0 && prev_chunks < num_regs) {
          break;  // Previous batch was partial -> must be the final batch.
        }
        ParsedMovstrsiInsn mi;
        int chunks = 0;
        int64_t batch_bytes = 0;
        int64_t batch_align = 0;
        int cur_clobs[3] = {-1, -1, -1};
        size_t next_cur = cur;

        if (ParseMovstrsiInsn((*insns)[cur].pattern, &mi) && mi.kind == 0) {
          if (src_reg < 0) src_reg = mi.src_base;
          if (dst_reg < 0) dst_reg = mi.dst_base;
          if (mi.src_base != src_reg || mi.dst_base != dst_reg || mi.src_off != total_bytes ||
              mi.dst_off != total_bytes || src_reg == dst_reg) {
            break;
          }
          chunks = CountOutputBlockMoveChunks(mi.bytes, mi.align, options.gp64);
          if (chunks < 1 || chunks > num_regs) {
            break;
          }
          batch_bytes = mi.bytes;
          batch_align = mi.align;
          for (int k = 0; k < chunks; ++k) {
            cur_clobs[k] = mi.clobbers[k];
          }
          next_cur = cur + 1;
        } else {
          // Match a raw scalar `1..num_regs`-chunk load+store batch (e.g. `num == 1`
          // tail or `num == 2` batch skipped by `has_di_witness`).
          bool matched_raw = false;
          for (int try_k = num_regs; try_k >= 1; --try_k) {
            if (cur + static_cast<size_t>(2 * try_k) > insns->size()) {
              continue;
            }
            int raw_src = src_reg;
            int raw_dst = dst_reg;
            int raw_regs[3] = {-1, -1, -1};
            int raw_w[3] = {0, 0, 0};
            int64_t off_acc = total_bytes;
            bool raw_ok = true;
            for (int k = 0; k < try_k; ++k) {
              int lr = -1, lb = -1, lw = 0;
              int64_t lo = -1;
              if (!MatchMovstrLoad((*insns)[cur + static_cast<size_t>(k)].pattern, &lr, &lb, &lo,
                                   &lw)) {
                raw_ok = false;
                break;
              }
              if (raw_src < 0) raw_src = lb;
              if (lb != raw_src || lo != off_acc || (lo % lw) != 0 ||
                  (k > 0 && lw > raw_w[k - 1])) {
                raw_ok = false;
                break;
              }
              for (int prev_k = 0; prev_k < k; ++prev_k) {
                if (raw_regs[prev_k] == lr) raw_ok = false;
              }
              if (!raw_ok) break;
              raw_regs[k] = lr;
              raw_w[k] = lw;
              off_acc += lw;
            }
            int64_t st_acc = total_bytes;
            for (int k = 0; raw_ok && k < try_k; ++k) {
              int sr = -1, sb = -1, sw = 0;
              int64_t so = -1;
              if (!MatchMovstrStore((*insns)[cur + static_cast<size_t>(try_k + k)].pattern, &sr,
                                    &sb, &so, &sw)) {
                raw_ok = false;
                break;
              }
              if (raw_dst < 0) raw_dst = sb;
              if (sb != raw_dst || sr != raw_regs[k] || sw != raw_w[k] || so != st_acc ||
                  (so % sw) != 0) {
                raw_ok = false;
                break;
              }
              st_acc += sw;
            }
            if (raw_ok && raw_src >= 0 && raw_dst >= 0 && raw_src != raw_dst) {
              src_reg = raw_src;
              dst_reg = raw_dst;
              chunks = try_k;
              batch_bytes = off_acc - total_bytes;
              batch_align = raw_w[0];
              for (int k = 0; k < try_k; ++k) {
                cur_clobs[k] = raw_regs[k];
              }
              next_cur = cur + static_cast<size_t>(2 * try_k);
              matched_raw = true;
              break;
            }
          }
          if (!matched_raw) {
            break;
          }
        }

        if (batch_count == 0) {
          eff_align = batch_align;
          num_batch_clobs = chunks;
          for (int k = 0; k < chunks; ++k) {
            batch_clobs[k] = cur_clobs[k];
          }
        } else {
          if (eff_align == 1 && batch_align == 2 && (total_bytes % 4) == 0) {
            eff_align = 2;
          } else if (batch_align > eff_align) {
            valid = false;
            break;
          }
          if (chunks > num_batch_clobs) {
            valid = false;
            break;
          }
          for (int k = 0; k < chunks; ++k) {
            if (cur_clobs[k] != batch_clobs[k]) {
              valid = false;
              break;
            }
          }
          if (!valid) break;
        }
        total_bytes += batch_bytes;
        prev_chunks = chunks;
        ++batch_count;
        cur = next_cur;
      }

      if (!valid || batch_count == 0 || num_batch_clobs != num_regs ||
          total_bytes <= 2 * eff_align || total_bytes > 2 * max_move_bytes) {
        continue;
      }
      const MipsHardRegSet& live_end = (*live_after)[cur - 1];
      MipsHardRegSet used_clobs;
      bool clobs_ok = true;
      int final_clobs[4] = {-1, -1, -1, -1};
      for (int k = 0; k < num_regs; ++k) {
        const int cr = batch_clobs[k];
        if (cr < 2 || cr >= 32 || cr == src_reg || cr == dst_reg || used_clobs.Test(cr) ||
            live_end.Test(cr)) {
          clobs_ok = false;
          break;
        }
        used_clobs.Set(cr);
        final_clobs[k] = cr;
      }
      if (!clobs_ok) {
        continue;
      }
      if (mode == 0) {
        if (live_end.Test(src_reg) || live_end.Test(dst_reg)) {
          continue;
        }
        // `config/mips/mips.c:2504, 2521`: `src_reg = operands[7]`, `dest_reg = operands[6]`.
        final_clobs[2] = dst_reg;
        final_clobs[3] = src_reg;
      } else if (mode == 1) {
        if (live_end.Test(src_reg)) {
          continue;
        }
        final_clobs[3] = src_reg;
      } else {
        if (live_end.Test(dst_reg)) {
          continue;
        }
        final_clobs[3] = dst_reg;
      }

      RtlExpr dst_expr = (mode == 0) ? *addr1 : (mode == 2 ? *addr0 : MakeMovstrsiAddr(dst_reg, 0));
      RtlExpr src_expr = (mode == 0 || mode == 1) ? *addr0 : MakeMovstrsiAddr(src_reg, 0);
      (*insns)[pos] = MakeFoldedInsn(
          MakeMovstrsiParallelWithAddrs(std::move(dst_expr), std::move(src_expr), final_clobs,
                                        total_bytes, static_cast<int>(eff_align), 0),
          options.mark_newly_folded_sentinel);
      insns->erase(insns->begin() + static_cast<ptrdiff_t>(pos + 1),
                   insns->begin() + static_cast<ptrdiff_t>(cur));
      *live_after = ComputeBlockHardRegLiveAfter(cfg, b, *insns, options.gp64, options.fp64,
                                                 epilogue_delay_pn,
                                                 options.compute_live_in_when_sideband_empty);
      changed = true;
      break;
    }
  }
  return changed;
}

bool TryFoldMovstrsiBlockMovesInBlock(const RtlControlFlowGraph& cfg, size_t b,
                                      const MipsMovstrsiFoldOptions& options,
                                      std::vector<RtlPatternAndNotes>* insns,
                                      std::optional<RtlPatternAndNotes>* epilogue_delay_pn) {
  bool changed = false;
  auto recompute_live_after = [&]() {
    return ComputeBlockHardRegLiveAfter(cfg, b, *insns, options.gp64, options.fp64,
                                        epilogue_delay_pn,
                                        options.compute_live_in_when_sideband_empty);
  };
  auto recompute_live_after_no_call = [&]() {
    return ComputeBlockHardRegLiveAfter(cfg, b, *insns, options.gp64, options.fp64,
                                        epilogue_delay_pn,
                                        options.compute_live_in_when_sideband_empty,
                                        /*include_unannotated_call_arg_uses=*/false);
  };
  std::vector<MipsHardRegSet> live_after = recompute_live_after();
  std::vector<MipsHardRegSet> live_after_no_call = options.allow_speculative_call_arg_clobber
                                                       ? recompute_live_after_no_call()
                                                       : std::vector<MipsHardRegSet>{};

  for (size_t pos = 0; pos < insns->size(); ++pos) {
    bool folded_here = false;
    for (size_t n = 4; n >= 2; --n) {
      if (pos + 2 * n <= insns->size()) {
        int src_base = -1;
        int64_t src_base_off = 0;
        int dst_base = -1;
        int64_t dst_base_off = 0;
        int temps[4] = {-1, -1, -1, -1};
        int widths[4] = {0, 0, 0, 0};
        int64_t expected_off = 0;
        bool ok = true;
        MipsHardRegSet temp_set;

        for (size_t k = 0; k < n; ++k) {
          int lk_reg = -1, lk_base = -1, lk_w = 0;
          int64_t lk_off = -1;
          if (!MatchMovstrLoad((*insns)[pos + k].pattern, &lk_reg, &lk_base, &lk_off, &lk_w)) {
            ok = false;
            break;
          }
          if (k == 0) {
            src_base = lk_base;
            src_base_off = lk_off;
          } else if (lk_base != src_base) {
            ok = false;
            break;
          }
          const int64_t rel_off = lk_off - src_base_off;
          if (rel_off != expected_off || (lk_off % lk_w) != 0 || temp_set.Test(lk_reg)) {
            ok = false;
            break;
          }
          temp_set.Set(lk_reg);
          temps[k] = lk_reg;
          widths[k] = lk_w;
          expected_off += lk_w;
        }
        if (ok) {
          const int64_t total_bytes = expected_off;
          const int align = widths[0];
          int64_t rem = total_bytes;
          for (size_t k = 0; k < n; ++k) {
            if (k > 0 && widths[k] > widths[k - 1]) {
              ok = false;
              break;
            }
            if (k > 0 && widths[k] < widths[k - 1] && rem >= widths[k - 1]) {
              ok = false;
              break;
            }
            rem -= widths[k];
          }
          int64_t store_off = 0;
          for (size_t k = 0; ok && k < n; ++k) {
            int sk_reg = -1, sk_base = -1, sk_w = 0;
            int64_t sk_off = -1;
            if (!MatchMovstrStore((*insns)[pos + n + k].pattern, &sk_reg, &sk_base, &sk_off,
                                  &sk_w)) {
              ok = false;
              break;
            }
            if (k == 0) {
              dst_base = sk_base;
              dst_base_off = sk_off;
            } else if (sk_base != dst_base) {
              ok = false;
              break;
            }
            const int64_t rel_store_off = sk_off - dst_base_off;
            if (sk_reg != temps[k] || sk_w != widths[k] || rel_store_off != store_off ||
                (sk_off % sk_w) != 0) {
              ok = false;
              break;
            }
            store_off += sk_w;
          }
          if (ok && options.has_di_witness && n == 2 && widths[0] == 4 && widths[1] == 4 &&
              IsValidGp32DiPair(temps[0]) && temps[1] == temps[0] + 1) {
            ok = false;
          }
          if (ok && options.skip_unfilled_dbr_jump_tail && src_base_off == 0 && dst_base_off == 0) {
            size_t next_idx = pos + 2 * n;
            while (next_idx < insns->size() && ((*insns)[next_idx].pattern.op == RtlOp::kUse ||
                                                (*insns)[next_idx].pattern.op == RtlOp::kClobber)) {
              ++next_idx;
            }
            if ((next_idx < insns->size() &&
                 IsUnfilledUncondJumpOrReturn((*insns)[next_idx].pattern)) ||
                (next_idx == insns->size() && epilogue_delay_pn != nullptr &&
                 !epilogue_delay_pn->has_value() && cfg.rpo_blocks[b].successors.empty())) {
              ok = false;
            }
          }
          const bool disjoint_mem = (src_base != dst_base) ||
                                    (dst_base_off + total_bytes <= src_base_off) ||
                                    (src_base_off + total_bytes <= dst_base_off);
          if (ok && disjoint_mem && !temp_set.Test(dst_base) && !temp_set.Test(src_base)) {
            const MipsHardRegSet& live_end = live_after[pos + 2 * n - 1];
            const MipsHardRegSet* live_end_no_call = options.allow_speculative_call_arg_clobber
                                                         ? &live_after_no_call[pos + 2 * n - 1]
                                                         : nullptr;
            for (size_t k = 0; k < n; ++k) {
              if (live_end.Test(temps[k])) {
                // At Stage 0 before `movstrsi` folding, an unfolded 4-word
                // `movstrsi_internal` scratch load into `$a1..$a3` can spuriously
                // enter a later `CALL_INSN`'s speculative `call_fusage` when `$a0`
                // (`4`) is overwritten before the call; Stage 0 immediately clears
                // and recomputes `call_fusage` after `FoldFinalScanMultiInsnTemplates`.
                const bool speculative_arg_only =
                    live_end_no_call != nullptr && n == 4 && temps[k] >= 5 && temps[k] <= 7 &&
                    !live_end_no_call->Test(temps[k]) && !live_end.Test(4);
                if (!speculative_arg_only) {
                  ok = false;
                  break;
                }
              }
            }
            bool is_first_nonnote = true;
            for (size_t prev = 0; prev < pos; ++prev) {
              if ((*insns)[prev].pattern.op != RtlOp::kNote) {
                is_first_nonnote = false;
                break;
              }
            }
            if (is_first_nonnote && !live_end.Test(src_base) && src_base >= 2 && src_base <= 25) {
              MipsHardRegSet la_forbidden = temp_set;
              for (size_t k = n; ok && k < 4; ++k) {
                const int extra = PickDeadCallerSavedGpr(live_end, la_forbidden);
                if (extra < 2) {
                  ok = false;
                  break;
                }
                temps[k] = extra;
                la_forbidden.Set(extra);
              }
              if (ok) {
                MipsHardRegSet rl_forbidden = temp_set;
                rl_forbidden.Set(src_base);
                rl_forbidden.Set(dst_base);
                for (size_t k = n; k < 4; ++k) {
                  if (temps[k] != src_base && temps[k] != dst_base) {
                    rl_forbidden.Set(temps[k]);
                  }
                }
                for (size_t k = n; k < 4; ++k) {
                  if (temps[k] == src_base || temps[k] == dst_base) {
                    const int repl = PickDeadCallerSavedGpr(live_end, rl_forbidden);
                    if (repl < 2) {
                      ok = false;
                      break;
                    }
                    temps[k] = repl;
                    rl_forbidden.Set(repl);
                  }
                }
              }
            } else {
              MipsHardRegSet forbidden = temp_set;
              forbidden.Set(src_base);
              forbidden.Set(dst_base);
              for (size_t k = n; ok && k < 4; ++k) {
                const int extra = PickDeadCallerSavedGpr(live_end, forbidden);
                if (extra < 2) {
                  ok = false;
                  break;
                }
                temps[k] = extra;
                forbidden.Set(extra);
              }
            }
            if (ok) {
              (*insns)[pos] =
                  MakeFoldedInsn(MakeMovstrsiParallel(dst_base, dst_base_off, src_base,
                                                      src_base_off, temps, total_bytes, align, 0),
                                 options.mark_newly_folded_sentinel);
              insns->erase(insns->begin() + static_cast<ptrdiff_t>(pos + 1),
                           insns->begin() + static_cast<ptrdiff_t>(pos + 2 * n));
              live_after = recompute_live_after();
              if (options.allow_speculative_call_arg_clobber) {
                live_after_no_call = recompute_live_after_no_call();
              }
              changed = true;
              folded_here = true;
              break;
            }
          }
        }
      }

      // Check `reorg.c` `define_split` (`mips.md:3609`): `2 * n - 1` (`n` loads + `n - 1` stores)
      // immediately preceding a `SEQUENCE` (or exit `epilogue_delay_pattern`) whose delay slot is
      // the matching `n`-th store (`movstrsi_internal2` + `movstrsi_internal3`).
      if (!folded_here && options.allow_delay_slot_split_movstrsi &&
          pos + 2 * n - 1 <= insns->size()) {
        size_t tail_idx = pos + 2 * n - 1;
        while (tail_idx < insns->size() && ((*insns)[tail_idx].pattern.op == RtlOp::kUse ||
                                            (*insns)[tail_idx].pattern.op == RtlOp::kClobber)) {
          ++tail_idx;
        }
        const RtlExpr* slot_store_pat = nullptr;
        bool slot_in_sequence = false;
        bool slot_in_epilogue_delay = false;
        if (tail_idx < insns->size() && (*insns)[tail_idx].pattern.op == RtlOp::kSequence &&
            (*insns)[tail_idx].pattern.children.size() >= 2 &&
            !(*insns)[tail_idx].pattern.children[1].children.empty()) {
          slot_store_pat = &(*insns)[tail_idx].pattern.children[1].children[0];
          slot_in_sequence = true;
        } else if (tail_idx == insns->size() && epilogue_delay_pn != nullptr &&
                   epilogue_delay_pn->has_value()) {
          slot_store_pat = &(*epilogue_delay_pn)->pattern;
          slot_in_epilogue_delay = true;
        }
        if (slot_store_pat != nullptr) {
          int src_base = -1;
          int dst_base = -1;
          int temps[4] = {-1, -1, -1, -1};
          int widths[4] = {0, 0, 0, 0};
          int64_t expected_off = 0;
          bool ok = true;
          MipsHardRegSet temp_set;
          for (size_t k = 0; k < n; ++k) {
            int lk_reg = -1, lk_base = -1, lk_w = 0;
            int64_t lk_off = -1;
            if (!MatchMovstrLoad((*insns)[pos + k].pattern, &lk_reg, &lk_base, &lk_off, &lk_w)) {
              ok = false;
              break;
            }
            if (k == 0) {
              src_base = lk_base;
            } else if (lk_base != src_base) {
              ok = false;
              break;
            }
            if (lk_off != expected_off || (lk_off % lk_w) != 0 || temp_set.Test(lk_reg)) {
              ok = false;
              break;
            }
            temp_set.Set(lk_reg);
            temps[k] = lk_reg;
            widths[k] = lk_w;
            expected_off += lk_w;
          }
          if (ok) {
            const int64_t total_bytes = expected_off;
            const int align = widths[0];
            int64_t rem = total_bytes;
            for (size_t k = 0; k < n; ++k) {
              if (k > 0 && widths[k] > widths[k - 1]) {
                ok = false;
                break;
              }
              if (k > 0 && widths[k] < widths[k - 1] && rem >= widths[k - 1]) {
                ok = false;
                break;
              }
              rem -= widths[k];
            }
            int64_t store_off = 0;
            for (size_t k = 0; ok && k < n; ++k) {
              const RtlExpr& st_pat = (k + 1 < n) ? (*insns)[pos + n + k].pattern : *slot_store_pat;
              int sk_reg = -1, sk_base = -1, sk_w = 0;
              int64_t sk_off = -1;
              if (!MatchMovstrStore(st_pat, &sk_reg, &sk_base, &sk_off, &sk_w)) {
                ok = false;
                break;
              }
              if (k == 0) {
                dst_base = sk_base;
              } else if (sk_base != dst_base) {
                ok = false;
                break;
              }
              if (sk_reg != temps[k] || sk_w != widths[k] || sk_off != store_off) {
                ok = false;
                break;
              }
              store_off += sk_w;
            }
            if (ok && src_base != dst_base && !temp_set.Test(dst_base)) {
              MipsHardRegSet live_constraint =
                  slot_in_sequence ? live_after[tail_idx] : live_after[pos + 2 * n - 2];
              if (slot_in_epilogue_delay) {
                live_constraint = MipsHardRegSet{};
                live_constraint.Set(29);
                live_constraint.Set(31);
                if (cfg.sideband.frame_pointer_needed) {
                  live_constraint.Set(30);
                }
                for (size_t u = pos + 2 * n - 1; u < tail_idx; ++u) {
                  MipsHardRegSet u_defs, u_uses;
                  CollectHardRegDefsAndUses((*insns)[u].pattern, options.gp64, options.fp64,
                                            &u_defs, &u_uses);
                  live_constraint.Or(u_uses);
                }
              } else if (slot_in_sequence) {
                MipsHardRegSet head_defs, head_uses;
                CollectHardRegDefsAndUses((*insns)[tail_idx].pattern.children[0].children[0],
                                          options.gp64, options.fp64, &head_defs, &head_uses);
                if ((*insns)[tail_idx].pattern.children[0].op == RtlOp::kCallInsn ||
                    ContainsCallInExpr((*insns)[tail_idx].pattern.children[0].children[0])) {
                  auto sub0 = RtlPatternAndNotes::FromSequenceSubInsn(
                      (*insns)[tail_idx].pattern.children[0]);
                  if (sub0.ok() && sub0->has_explicit_call_fusage) {
                    ApplyCallClobbersAndUses(*sub0, options.gp64, options.fp64, &head_defs,
                                             &head_uses);
                  } else {
                    ApplyCallClobbersAndUses((*insns)[tail_idx], options.gp64, options.fp64,
                                             &head_defs, &head_uses);
                  }
                }
                live_constraint.Or(head_uses);
                for (size_t u = pos + 2 * n - 1; u < tail_idx; ++u) {
                  MipsHardRegSet u_defs, u_uses;
                  CollectHardRegDefsAndUses((*insns)[u].pattern, options.gp64, options.fp64,
                                            &u_defs, &u_uses);
                  live_constraint.Or(u_uses);
                }
              }
              for (size_t k = 0; k < n; ++k) {
                const bool dead_at_end = slot_in_sequence ? !live_after[tail_idx].Test(temps[k])
                                                          : !live_constraint.Test(temps[k]);
                if (!dead_at_end) {
                  ok = false;
                  break;
                }
              }
              MipsHardRegSet forbidden = temp_set;
              forbidden.Set(src_base);
              forbidden.Set(dst_base);
              for (size_t k = n; ok && k < 4; ++k) {
                const int extra = PickDeadCallerSavedGpr(live_constraint, forbidden);
                if (extra < 2) {
                  ok = false;
                  break;
                }
                temps[k] = extra;
                forbidden.Set(extra);
              }
              if (ok) {
                RtlExpr part1 =
                    MakeMovstrsiParallel(dst_base, 0, src_base, 0, temps, total_bytes, align, 1);
                RtlExpr part2 =
                    MakeMovstrsiParallel(dst_base, 0, src_base, 0, temps, total_bytes, align, 2);
                if (slot_in_sequence) {
                  (*insns)[tail_idx].pattern.children[1].children[0] = std::move(part2);
                } else if (slot_in_epilogue_delay) {
                  (*epilogue_delay_pn)->pattern = std::move(part2);
                }
                (*insns)[pos] =
                    MakeFoldedInsn(std::move(part1), options.mark_newly_folded_sentinel);
                insns->erase(insns->begin() + static_cast<ptrdiff_t>(pos + 1),
                             insns->begin() + static_cast<ptrdiff_t>(pos + 2 * n - 1));
                live_after = recompute_live_after();
                if (options.allow_speculative_call_arg_clobber) {
                  live_after_no_call = recompute_live_after_no_call();
                }
                changed = true;
                folded_here = true;
                break;
              }
            }
          }
        }
      }
    }
  }

  if (TryCoalesceMultiBatchMovstrsiInBlock(insns, options.gp64,
                                           options.mark_newly_folded_sentinel)) {
    live_after = recompute_live_after();
    changed = true;
  }
  if (TryCoalesceTrailingSingleChunkMovstrsiInBlock(cfg, b, options, insns, epilogue_delay_pn,
                                                    &live_after)) {
    changed = true;
  }
  if (TryFoldConstantAddrMovstrsiInBlock(cfg, b, options, insns, epilogue_delay_pn, &live_after)) {
    changed = true;
  }

  // Sanitize any padded earlyclobber `"=&d"` scratch operands on
  // `movstrsi_internal` (`kind == 0`, e.g. `align == 1` moves disassembled by
  // `InvertFinalScanInsn` where trailing clobber slots were padded with
  // `src_base`) so all 4 clobber registers are distinct GPRs non-overlapping
  // `src_base` and `dst_base` (`local-alloc.c:1553-1557`), without perturbing
  // distinct clobber registers already present in `.12.dbr` snapshots.
  for (size_t pos = 0; pos < insns->size(); ++pos) {
    ParsedMovstrsiInsn info;
    if (!ParseMovstrsiInsn((*insns)[pos].pattern, &info) || info.kind != 0) {
      continue;
    }
    MipsHardRegSet forbidden;
    forbidden.Set(info.src_base);
    forbidden.Set(info.dst_base);
    std::vector<size_t> slots_to_fix;
    for (size_t k = 0; k < 4; ++k) {
      const int hr = info.clobbers[k];
      if (hr < 2 || hr >= 32 || forbidden.Test(hr)) {
        slots_to_fix.push_back(k);
      } else {
        forbidden.Set(hr);
      }
    }
    if (slots_to_fix.empty()) {
      continue;
    }
    RtlExpr updated = (*insns)[pos].pattern;
    bool all_fixed = true;
    for (size_t k : slots_to_fix) {
      const int extra = PickDeadCallerSavedGpr(live_after[pos], forbidden);
      if (extra < 2) {
        all_fixed = false;
        break;
      }
      updated.children[1 + k] = RtlExpr::MakeClobber(RtlExpr::MakeReg(RtlMachineMode::kSi, extra));
      forbidden.Set(extra);
    }
    if (all_fixed) {
      (*insns)[pos] = MakeFoldedInsn(std::move(updated), options.mark_newly_folded_sentinel);
      live_after = recompute_live_after();
      changed = true;
    }
  }

  return changed;
}

RtlExpr MakeDfConstZero() {
  RtlExpr cd;
  cd.op = RtlOp::kConstDouble;
  cd.mode = RtlMachineMode::kDf;
  RtlExpr cc0;
  cc0.op = RtlOp::kCc0;
  cd.children = {std::move(cc0)};
  cd.int_val = 0;
  cd.int_val_high = 0;
  return cd;
}

bool ExprReadsDfGprPair(const RtlExpr& expr, int r0) {
  bool found = false;
  auto scan_read = [&](const RtlExpr& e) {
    e.Visit([&](const RtlExpr& n) {
      if (!found && n.op == RtlOp::kReg && !n.IsArgPointerReg() && n.mode == RtlMachineMode::kDf &&
          n.RegNo() == r0) {
        found = true;
      }
    });
  };
  auto scan_stmt = [&](const RtlExpr& stmt) {
    if (stmt.IsSet()) {
      scan_read(stmt.SetSrc());
      if (stmt.SetDest().IsMem() && !stmt.SetDest().children.empty()) {
        scan_read(stmt.SetDest().children[0]);
      }
    } else if (stmt.op != RtlOp::kClobber) {
      scan_read(stmt);
    }
  };
  if (expr.IsParallel()) {
    for (const RtlExpr& ch : expr.children) scan_stmt(ch);
  } else {
    scan_stmt(expr);
  }
  return found;
}

// Returns true iff GPR pair `(r0, r0+1)` defined immediately before
// `(start_b, start_i)` reaches an explicit `(reg:DF r0)` read along some CFG
// path without first being read in non-`DF` mode, overwritten, or clobbered.
bool HasReachingDfGprPairRead(const RtlControlFlowGraph& cfg,
                              const std::vector<std::vector<RtlPatternAndNotes>>& blocks,
                              size_t start_b, size_t start_i, int r0) {
  const bool call_clobbers_pair = (r0 < 16 || r0 > 22);
  auto check_step = [&](const RtlPatternAndNotes& pn) -> int {
    const RtlExpr& pat = pn.pattern;
    if (pat.op == RtlOp::kNote || pat.op == RtlOp::kCodeLabel || pat.op == RtlOp::kBarrier) {
      return 0;
    }
    if (ExprReadsDfGprPair(pat, r0)) return 1;
    if (ContainsCallInExpr(pat)) {
      for (const RtlExpr& fu : pn.call_fusage) {
        if (fu.op == RtlOp::kUse && !fu.children.empty() && fu.children[0].IsHardReg() &&
            fu.children[0].mode == RtlMachineMode::kDf && fu.children[0].RegNo() == r0) {
          return 1;
        }
      }
      return call_clobbers_pair ? -1 : 0;
    }
    MipsHardRegSet defs, uses;
    CollectHardRegDefsAndUses(pat, /*gp64=*/false, /*fp64=*/false, &defs, &uses);
    if (uses.Test(r0) || uses.Test(r0 + 1) || defs.Test(r0) || defs.Test(r0 + 1)) {
      return -1;
    }
    return 0;
  };
  auto check_insn = [&](const RtlPatternAndNotes& pn) -> int {
    if (pn.pattern.op == RtlOp::kSequence && pn.pattern.children.size() == 2) {
      auto head_pn = RtlPatternAndNotes::FromSequenceSubInsn(pn.pattern.children[0]);
      auto slot_pn = RtlPatternAndNotes::FromSequenceSubInsn(pn.pattern.children[1]);
      if (!head_pn.ok() || !slot_pn.ok()) return -1;
      const bool is_call_seq = (pn.pattern.children[0].op == RtlOp::kCallInsn);
      if (is_call_seq && !head_pn->has_explicit_call_fusage && pn.has_explicit_call_fusage) {
        head_pn->has_explicit_call_fusage = true;
        head_pn->call_fusage = pn.call_fusage;
      }
      const int r1 = check_step(is_call_seq ? *slot_pn : *head_pn);
      if (r1 != 0) return r1;
      return check_step(is_call_seq ? *head_pn : *slot_pn);
    }
    return check_step(pn);
  };
  auto scan_block = [&](size_t b, size_t from_i) -> int {
    for (size_t k = from_i; k < blocks[b].size(); ++k) {
      const int res = check_insn(blocks[b][k]);
      if (res != 0) return res;
    }
    return 0;
  };

  const int local_res = scan_block(start_b, start_i);
  if (local_res != 0) return local_res > 0;

  std::vector<size_t> worklist;
  absl::btree_set<size_t> visited;
  auto push_succs = [&](size_t u) {
    if (u >= cfg.rpo_blocks.size()) return;
    for (size_t v : cfg.rpo_blocks[u].successors) {
      if (v < blocks.size() && visited.insert(v).second) worklist.push_back(v);
    }
    for (size_t v : cfg.rpo_blocks[u].addr_vec_targets) {
      if (v < blocks.size() && visited.insert(v).second) worklist.push_back(v);
    }
  };
  push_succs(start_b);
  for (size_t wi = 0; wi < worklist.size(); ++wi) {
    const size_t u = worklist[wi];
    const int res = scan_block(u, 0);
    if (res > 0) return true;
    if (res == 0) push_succs(u);
  }
  return false;
}

bool TryFoldGp32DfInGprPairMoves(const RtlControlFlowGraph& cfg, int frame_size,
                                 const absl::btree_set<int>& compare_di_pairs,
                                 const absl::btree_set<int>& existing_di_regs,
                                 bool mark_newly_folded_sentinel,
                                 std::vector<std::vector<RtlPatternAndNotes>>* blocks) {
  absl::btree_set<int> df_gpr_pairs;
  for (const auto& blk : *blocks) {
    for (const RtlPatternAndNotes& pn : blk) {
      pn.pattern.Visit([&](const RtlExpr& n) {
        if (n.op == RtlOp::kReg && n.mode == RtlMachineMode::kDf) {
          const int r = n.RegNo();
          if (IsValidGp32DiPair(r) && !existing_di_regs.contains(r) &&
              !compare_di_pairs.contains(r)) {
            df_gpr_pairs.insert(r);
          }
        }
      });
    }
  }
  if (df_gpr_pairs.empty()) {
    return false;
  }

  bool changed = false;
  for (size_t b = 0; b < blocks->size(); ++b) {
    auto& insns = (*blocks)[b];
    const bool is_exit_blk = cfg.rpo_blocks[b].successors.empty();
    MipsHardRegSet defined_so_far;
    for (size_t i = 0; i < insns.size(); ++i) {
      if (i + 1 < insns.size() && insns[i].pattern.IsSet() && insns[i + 1].pattern.IsSet()) {
        const RtlExpr& p0 = insns[i].pattern;
        const RtlExpr& p1 = insns[i + 1].pattern;
        int r0 = -1;
        int r1 = -1;
        if (IsPlainSiGpr(p0.SetDest(), &r0) && IsPlainSiGpr(p1.SetDest(), &r1) &&
            p0.SetSrc().IsMem() && p0.SetSrc().mode == RtlMachineMode::kSi &&
            !p0.SetSrc().flags.volatil && !p0.SetSrc().flags.in_struct &&
            p0.SetSrc().children.size() == 1 && p1.SetSrc().IsMem() &&
            p1.SetSrc().mode == RtlMachineMode::kSi && !p1.SetSrc().flags.volatil &&
            !p1.SetSrc().flags.in_struct && p1.SetSrc().children.size() == 1) {
          int base_reg = -1;
          int64_t off0 = 0;
          int fold_d_hi = -1;
          RtlExpr fold_addr0;
          RtlFlags dst_flags;
          if (df_gpr_pairs.contains(r0) && r1 == r0 + 1 &&
              TryMatchAddrPlusFour(p0.SetSrc().children[0], p1.SetSrc().children[0], &base_reg,
                                   &off0) &&
              r0 != base_reg) {
            fold_d_hi = r0;
            fold_addr0 = p0.SetSrc().children[0];
            dst_flags = p0.SetDest().flags;
          } else if (df_gpr_pairs.contains(r1) && r0 == r1 + 1 &&
                     TryMatchAddrPlusFour(p1.SetSrc().children[0], p0.SetSrc().children[0],
                                          &base_reg, &off0) &&
                     r1 == base_reg) {
            fold_d_hi = r1;
            fold_addr0 = p1.SetSrc().children[0];
            dst_flags = p1.SetDest().flags;
          }
          const bool is_epilogue_callee_restore = IsGp32EpilogueCalleeRestoreLoad(
              is_exit_blk, base_reg, fold_d_hi, off0, frame_size, insns, i + 2);
          if (fold_d_hi != -1 && !is_epilogue_callee_restore) {
            insns[i] = MakeFoldedInsn(
                RtlExpr::MakeSet(RtlExpr::MakeReg(RtlMachineMode::kDf, fold_d_hi, dst_flags),
                                 RtlExpr::MakeMem(RtlMachineMode::kDf, std::move(fold_addr0))),
                mark_newly_folded_sentinel);
            insns.erase(insns.begin() + static_cast<ptrdiff_t>(i + 1));
            defined_so_far.Set(fold_d_hi);
            defined_so_far.Set(fold_d_hi + 1);
            changed = true;
            continue;
          }
        }
        int s0 = -1;
        int s1 = -1;
        if (p0.SetDest().IsMem() && p0.SetDest().mode == RtlMachineMode::kSi &&
            !p0.SetDest().flags.volatil && !p0.SetDest().flags.in_struct &&
            p0.SetDest().children.size() == 1 && p1.SetDest().IsMem() &&
            p1.SetDest().mode == RtlMachineMode::kSi && !p1.SetDest().flags.volatil &&
            !p1.SetDest().flags.in_struct && p1.SetDest().children.size() == 1 &&
            IsPlainSiGpr(p0.SetSrc(), &s0) && IsPlainSiGpr(p1.SetSrc(), &s1) &&
            df_gpr_pairs.contains(s0) && s1 == s0 + 1) {
          int base_reg = -1;
          int64_t off0 = 0;
          if (TryMatchAddrPlusFour(p0.SetDest().children[0], p1.SetDest().children[0], &base_reg,
                                   &off0)) {
            const bool is_prologue_callee_save =
                b == 0 && base_reg == 29 && IsSavedGprOrRaRegno(s0) && off0 >= 0 &&
                off0 + 4 < frame_size && !defined_so_far.Test(s0) && !defined_so_far.Test(s1);
            // `mips.c:4998-5020` (`mips_expand_prologue`): variadic GP arg home
            // stores (`$a0..$a3` -> `0..12($sp)`) are emitted as separate `SImode`
            // stores before `$sp` adjustment, never as a folded `DFmode` store.
            const bool is_prologue_variadic_arg_home =
                b == 0 && base_reg == 29 && (s0 == 4 || s0 == 6) && off0 == (s0 - 4) * 4 &&
                !defined_so_far.Test(29) && !defined_so_far.Test(s0) && !defined_so_far.Test(s1);
            if (!is_prologue_callee_save && !is_prologue_variadic_arg_home) {
              insns[i] = MakeFoldedInsn(
                  RtlExpr::MakeSet(RtlExpr::MakeMem(RtlMachineMode::kDf, p0.SetDest().children[0]),
                                   RtlExpr::MakeReg(RtlMachineMode::kDf, s0)),
                  mark_newly_folded_sentinel);
              insns.erase(insns.begin() + static_cast<ptrdiff_t>(i + 1));
              changed = true;
              continue;
            }
          }
        }
      }
      MipsHardRegSet defs;
      MipsHardRegSet uses;
      CollectHardRegDefsAndUses(insns[i].pattern, /*gp64=*/false, /*fp64=*/false, &defs, &uses);
      defined_so_far.Or(defs);
    }
  }

  // Pass 2: fold `movdf_internal1` alt 8 (`config/mips/mips.md:3497-3509`,
  // `config/mips/mips.c:1358-1414`):
  //   - `move %0,$0 ; move %D0,$0` -> `(set (reg:DF r0) (const_double:DF (cc0) 0 0))`
  //   - `move %0,%1 ; move %D0,%D1` -> `(set (reg:DF r0) (reg:DF s0))`
  // strictly gated on `HasReachingDfGprPairRead` so unrelated `SImode` pairs
  // sharing the same even/odd GPRs are never folded.
  for (size_t b = 0; b < blocks->size(); ++b) {
    auto& insns = (*blocks)[b];
    for (size_t i = 0; i + 1 < insns.size(); ++i) {
      if (!insns[i].pattern.IsSet() || !insns[i + 1].pattern.IsSet()) continue;
      const RtlExpr& p0 = insns[i].pattern;
      const RtlExpr& p1 = insns[i + 1].pattern;
      int r0 = -1;
      int r1 = -1;
      if (!IsPlainSiGpr(p0.SetDest(), &r0) || !IsPlainSiGpr(p1.SetDest(), &r1) ||
          !df_gpr_pairs.contains(r0) || r1 != r0 + 1) {
        continue;
      }
      if (p0.SetSrc().IsConstInt() && p0.SetSrc().IntVal() == 0 && p1.SetSrc().IsConstInt() &&
          p1.SetSrc().IntVal() == 0 && HasReachingDfGprPairRead(cfg, *blocks, b, i + 2, r0)) {
        insns[i] = MakeFoldedInsn(
            RtlExpr::MakeSet(RtlExpr::MakeReg(RtlMachineMode::kDf, r0, p0.SetDest().flags),
                             MakeDfConstZero()),
            mark_newly_folded_sentinel);
        insns.erase(insns.begin() + static_cast<ptrdiff_t>(i + 1));
        changed = true;
        continue;
      }
      int s0 = -1;
      int s1 = -1;
      if (IsPlainSiGpr(p0.SetSrc(), &s0) && IsPlainSiGpr(p1.SetSrc(), &s1) &&
          IsValidGp32DiPair(s0) && s1 == s0 + 1 && s0 != r0 &&
          HasReachingDfGprPairRead(cfg, *blocks, b, i + 2, r0)) {
        insns[i] = MakeFoldedInsn(
            RtlExpr::MakeSet(RtlExpr::MakeReg(RtlMachineMode::kDf, r0, p0.SetDest().flags),
                             RtlExpr::MakeReg(RtlMachineMode::kDf, s0, p0.SetSrc().flags)),
            mark_newly_folded_sentinel);
        insns.erase(insns.begin() + static_cast<ptrdiff_t>(i + 1));
        changed = true;
      }
    }
  }
  return changed;
}

bool TryFoldAdjacentDiSubregCopyPairInBlock(std::vector<std::string>* instructions) {
  if (instructions == nullptr) {
    return false;
  }
  bool changed = false;
  for (size_t i = 0; i + 1 < instructions->size(); ++i) {
    auto p0 = ParsePatternAndNotes((*instructions)[i]);
    auto p1 = ParsePatternAndNotes((*instructions)[i + 1]);
    if (!p0.ok() || !p1.ok() || !p0->pattern.IsSet() || !p1->pattern.IsSet()) {
      continue;
    }
    const RtlExpr& d0 = p0->pattern.SetDest();
    const RtlExpr& s0 = p0->pattern.SetSrc();
    const RtlExpr& d1 = p1->pattern.SetDest();
    const RtlExpr& s1 = p1->pattern.SetSrc();
    if (!d0.IsSubreg() || !s0.IsSubreg() || !d1.IsSubreg() || !s1.IsSubreg() ||
        d0.mode != RtlMachineMode::kSi || s0.mode != RtlMachineMode::kSi ||
        d1.mode != RtlMachineMode::kSi || s1.mode != RtlMachineMode::kSi || d0.children.empty() ||
        s0.children.empty() || d1.children.empty() || s1.children.empty() ||
        !d0.children[0].IsReg() || !s0.children[0].IsReg() || !d1.children[0].IsReg() ||
        !s1.children[0].IsReg() || d0.children[0].mode != RtlMachineMode::kDi ||
        s0.children[0].mode != RtlMachineMode::kDi || d1.children[0].mode != RtlMachineMode::kDi ||
        s1.children[0].mode != RtlMachineMode::kDi) {
      continue;
    }
    const int dst_r = d0.children[0].RegNo();
    const int src_r = s0.children[0].RegNo();
    if (dst_r != d1.children[0].RegNo() || src_r != s1.children[0].RegNo() || dst_r == src_r) {
      continue;
    }
    const bool matched_subreg_pair =
        (d0.int_val == 0 && s0.int_val == 0 && d1.int_val == 1 && s1.int_val == 1) ||
        (d0.int_val == 1 && s0.int_val == 1 && d1.int_val == 0 && s1.int_val == 0);
    if (!matched_subreg_pair) {
      continue;
    }
    RtlPatternAndNotes combined;
    combined.pattern = RtlExpr::MakeSet(d0.children[0], s0.children[0]);
    bool had_const_zero_dead = false;
    auto collect_notes = [&](const std::vector<RtlRegNote>& notes) {
      for (const RtlRegNote& n : notes) {
        if (n.kind == RtlMachineMode::kRegDead && n.datum.IsReg() && n.datum.RegNo() == src_r &&
            combined.reg_notes.empty()) {
          combined.reg_notes.push_back(n);
        } else if (n.kind == RtlMachineMode::kRegDead && n.datum.IsConstInt() &&
                   n.datum.int_val == 0) {
          had_const_zero_dead = true;
        }
      }
    };
    collect_notes(p0->reg_notes);
    collect_notes(p1->reg_notes);
    if (had_const_zero_dead && combined.reg_notes.empty()) {
      bool restored_on_use = false;
      if (i + 2 < instructions->size()) {
        if (auto p2 = ParsePatternAndNotes((*instructions)[i + 2]);
            p2.ok() && p2->pattern.op == RtlOp::kUse && p2->pattern.children.size() == 1 &&
            p2->pattern.children[0].IsReg() && p2->pattern.children[0].RegNo() == dst_r &&
            p2->pattern.children[0].mode == RtlMachineMode::kDi) {
          bool use_has_dead = false;
          for (const RtlRegNote& n : p2->reg_notes) {
            if (n.kind == RtlMachineMode::kRegDead && n.datum.IsReg() && n.datum.RegNo() == dst_r) {
              use_has_dead = true;
              break;
            }
          }
          if (!use_has_dead) {
            p2->reg_notes.push_back(RtlRegNote{
                .kind = RtlMachineMode::kRegDead,
                .list_op = RtlOp::kExprList,
                .datum = p2->pattern.children[0],
            });
            (*instructions)[i + 2] = p2->ToGccPrintRtlString();
            restored_on_use = true;
          }
        }
      }
      if (!restored_on_use) {
        combined.reg_notes.push_back(RtlRegNote{
            .kind = RtlMachineMode::kRegDead,
            .list_op = RtlOp::kExprList,
            .datum = RtlExpr::MakeConstInt(0),
        });
      }
    }
    (*instructions)[i] = combined.ToGccPrintRtlString();
    instructions->erase(instructions->begin() + static_cast<ptrdiff_t>(i + 1));
    changed = true;
  }
  return changed;
}

}  // namespace rom_nom_nom::lifter
