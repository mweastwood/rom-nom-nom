#include "lifter/mips_idiom_utils.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/btree_set.h"
#include "absl/functional/function_ref.h"
#include "absl/types/span.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "lifter/mips_reg_alloc_common.h"
#include "lifter/rtl_cfg_utils.h"
#include "lifter/sched_model.h"

namespace rom_nom_nom::lifter {
namespace {

sched_model::MachineModel ResolveIdiomMachineModel(bool gp64, bool fp64,
                                                   const CompilationProfile* profile) {
  if (profile != nullptr) {
    return sched_model::MachineModel::FromProfile(*profile);
  }
  CompilationProfile default_profile;
  default_profile.optimize_level = 2;
  default_profile.c_flags = {gp64 ? "-mips3" : "-mips2", gp64 ? "-mgp64" : "-mgp32",
                             fp64 ? "-mfp64" : "-mfp32", "-mcpu=r4000"};
  return sched_model::MachineModel::FromProfile(default_profile);
}

bool IsIdiomControlTopExpr(const RtlExpr& expr) {
  return IsAnyJumpOrReturnTopExpr(expr) || expr.op == RtlOp::kAddrVec ||
         expr.op == RtlOp::kAddrDiffVec;
}

RtlPatternAndNotes MakeFoldedInsn(RtlExpr pattern, bool mark_newly_folded_sentinel) {
  RtlPatternAndNotes pn;
  pn.pattern = std::move(pattern);
  if (mark_newly_folded_sentinel) {
    pn.reg_notes.push_back(RtlRegNote{.kind = RtlMachineMode::kVoid, .datum = RtlExpr::MakeNil()});
  }
  return pn;
}

bool MatchGp32WordDest(const RtlExpr& dst, int expected_regno) {
  if (dst.op == RtlOp::kReg && dst.mode == RtlMachineMode::kSi && !dst.flags.volatil &&
      dst.RegNo() == expected_regno) {
    return true;
  }
  if (dst.op == RtlOp::kSubreg && dst.mode == RtlMachineMode::kSi && dst.children.size() == 1 &&
      dst.children[0].op == RtlOp::kReg && dst.children[0].mode == RtlMachineMode::kDi) {
    return dst.children[0].RegNo() + static_cast<int>(dst.int_val) == expected_regno;
  }
  return false;
}

bool ExprReadsExplicitDiReg(const RtlExpr& expr, int di_regno, bool in_dest = false) {
  if (expr.op == RtlOp::kSequence && expr.children.size() >= 2) {
    for (size_t sub = 0; sub < 2; ++sub) {
      if (!expr.children[sub].children.empty() &&
          ExprReadsExplicitDiReg(expr.children[sub].children[0], di_regno, false)) {
        return true;
      }
    }
    return false;
  }
  if (expr.op == RtlOp::kSet && expr.children.size() == 2) {
    const bool dst_mem = (expr.children[0].op == RtlOp::kMem);
    if (dst_mem && ExprReadsExplicitDiReg(expr.children[0], di_regno, false)) {
      return true;
    }
    return ExprReadsExplicitDiReg(expr.children[1], di_regno, false);
  }
  if (expr.op == RtlOp::kParallel) {
    for (const RtlExpr& elem : expr.children) {
      if (ExprReadsExplicitDiReg(elem, di_regno, false)) {
        return true;
      }
    }
    return false;
  }
  if (expr.op == RtlOp::kClobber) {
    return false;
  }
  if (expr.op == RtlOp::kSubreg) {
    return !in_dest && expr.children.size() == 1 && expr.children[0].op == RtlOp::kReg &&
           expr.children[0].mode == RtlMachineMode::kDi && expr.children[0].RegNo() == di_regno;
  }
  if (!in_dest && expr.op == RtlOp::kReg && expr.mode == RtlMachineMode::kDi &&
      expr.RegNo() == di_regno) {
    return true;
  }
  for (const RtlExpr& ch : expr.children) {
    if (ExprReadsExplicitDiReg(ch, di_regno, in_dest)) {
      return true;
    }
  }
  return false;
}

struct NoConflictBlockInsn {
  RtlPatternAndNotes parsed;
  MipsHardRegSet read_regs;
  MipsHardRegSet write_regs;
  bool is_call = false;
  bool is_jump_or_ret = false;
};

NoConflictBlockInsn BuildNoConflictBlockInsn(RtlPatternAndNotes parsed, bool gp64, bool fp64,
                                             const std::optional<RtlInsn>& orig_rinsn) {
  if (orig_rinsn.has_value() && orig_rinsn->has_explicit_call_fusage &&
      !parsed.has_explicit_call_fusage) {
    parsed.has_explicit_call_fusage = true;
    parsed.call_fusage = orig_rinsn->call_fusage;
  }
  NoConflictBlockInsn out{.parsed = std::move(parsed)};
  const RtlExpr& pat = out.parsed.pattern;
  out.is_jump_or_ret = IsIdiomControlTopExpr(pat);
  if (pat.op == RtlOp::kSequence && pat.children.size() >= 2 && !pat.children[0].children.empty() &&
      !pat.children[1].children.empty()) {
    CollectHardRegDefsAndUses(pat.children[0].children[0], gp64, fp64, &out.write_regs,
                              &out.read_regs);
    out.is_call =
        pat.children[0].op == RtlOp::kCallInsn || ContainsCallInExpr(pat.children[0].children[0]);
    if (out.is_call) {
      auto sub0 = RtlPatternAndNotes::FromSequenceSubInsn(pat.children[0]);
      if (sub0.ok() && sub0->has_explicit_call_fusage) {
        ApplyCallClobbersAndUses(*sub0, gp64, fp64, &out.write_regs, &out.read_regs);
      } else {
        ApplyCallClobbersAndUses(out.parsed, gp64, fp64, &out.write_regs, &out.read_regs);
      }
    }
    CollectHardRegDefsAndUses(pat.children[1].children[0], gp64, fp64, &out.write_regs,
                              &out.read_regs);
    return out;
  }
  CollectHardRegDefsAndUses(pat, gp64, fp64, &out.write_regs, &out.read_regs);
  out.is_call = ContainsCallInExpr(pat);
  if (out.is_call) {
    ApplyCallClobbersAndUses(out.parsed, gp64, fp64, &out.write_regs, &out.read_regs);
  }
  return out;
}

bool IsNoConflictPrologueSaveStore(const RtlExpr& pat) {
  if (pat.op != RtlOp::kSet || pat.children.size() != 2) {
    return false;
  }
  const RtlExpr& dst = pat.children[0];
  const RtlExpr& src = pat.children[1];
  if (dst.op != RtlOp::kMem || dst.children.size() != 1 || dst.flags.volatil ||
      dst.flags.in_struct || src.op != RtlOp::kReg || src.flags.volatil || src.flags.in_struct) {
    return false;
  }
  const int regno = src.RegNo();
  const bool is_saved =
      (regno >= 16 && regno <= 23) || regno == 30 || regno == 31 || (regno >= 52 && regno <= 63);
  if (!is_saved) {
    return false;
  }
  const RtlExpr& addr = dst.children[0];
  if (addr.op == RtlOp::kReg) {
    return addr.RegNo() == 29 || addr.RegNo() == 13;
  }
  return addr.op == RtlOp::kPlus && addr.children.size() == 2 &&
         addr.children[0].op == RtlOp::kReg &&
         (addr.children[0].RegNo() == 29 || addr.children[0].RegNo() == 13) &&
         addr.children[1].op == RtlOp::kConstInt && addr.children[1].int_val >= 0;
}

std::optional<int64_t> ExtractBaseRegAddrOffset(const RtlExpr& addr, int base_reg) {
  if (addr.op == RtlOp::kReg && !addr.IsArgPointerReg() && addr.RegNo() == base_reg) return 0;
  if (addr.op == RtlOp::kPlus && addr.children.size() == 2 && addr.children[0].op == RtlOp::kReg &&
      !addr.children[0].IsArgPointerReg() && addr.children[0].RegNo() == base_reg &&
      addr.children[1].IsConstInt()) {
    return addr.children[1].int_val;
  }
  return std::nullopt;
}

// Extracts non-volatile stack slot offset from `(mem:SI (+ (reg base_reg) off))`.
std::optional<int64_t> ExtractNoConflictSpSiMemOffset(const RtlExpr& expr, int base_reg = 29) {
  if (expr.op != RtlOp::kMem || expr.mode != RtlMachineMode::kSi || expr.flags.volatil ||
      expr.children.size() != 1) {
    return std::nullopt;
  }
  return ExtractBaseRegAddrOffset(expr.children[0], base_reg);
}

// Extracts `[offset, offset + byte_size)` from a non-volatile `base_reg`-based `MEM`.
std::optional<std::pair<int64_t, int64_t>> ExtractNoConflictSpMemRange(const RtlExpr& expr,
                                                                       int base_reg = 29) {
  const int bytes = (expr.op == RtlOp::kMem && !expr.flags.volatil && expr.children.size() == 1)
                        ? ModeAccessByteSize(expr.mode)
                        : 0;
  if (bytes <= 0) return std::nullopt;
  const auto off = ExtractBaseRegAddrOffset(expr.children[0], base_reg);
  return off.has_value() ? std::make_optional(std::make_pair(*off, *off + bytes)) : std::nullopt;
}

// Returns true if `pat` modifies `base_reg`, contains volatile/asm, or
// writes/clobbers any `MEM` that may overlap `[base_reg + slot_off, +4)`.
// When `frame_only` is true, inspects only `base_reg`-anchored `MEM` destinations
// (including `DI`/`HI`/`QI`/`BLK`/volatile) for non-addressable spill slots.
bool PatMayOverwriteNoConflictSpSiSlot(const RtlExpr& pat, int64_t slot_off, int base_reg = 29,
                                       bool frame_only = false) {
  if (!frame_only) {
    if (ExprHasVolatileOrAsm(pat)) return true;
    MipsHardRegSet defs, uses;
    CollectHardRegDefsAndUses(pat, /*gp64=*/false, /*fp64=*/false, &defs, &uses);
    if (defs.Test(base_reg)) return true;
  }
  auto check_dest = [&](const RtlExpr& raw_dst) -> bool {
    const RtlExpr* dst = &raw_dst;
    while ((dst->op == RtlOp::kSubreg || dst->op == RtlOp::kStrictLowPart ||
            dst->op == RtlOp::kZeroExtract || dst->op == RtlOp::kSignExtract) &&
           !dst->children.empty()) {
      dst = &dst->children[0];
    }
    if (dst->op != RtlOp::kMem) return false;
    if (frame_only) {
      if (dst->children.empty()) return false;
      const RtlExpr& a = dst->children[0];
      const bool is_base =
          (a.op == RtlOp::kReg && !a.IsArgPointerReg() && a.RegNo() == base_reg) ||
          (a.op == RtlOp::kPlus && a.children.size() == 2 && a.children[0].op == RtlOp::kReg &&
           !a.children[0].IsArgPointerReg() && a.children[0].RegNo() == base_reg);
      if (!is_base) return false;
    }
    const auto range = ExtractNoConflictSpMemRange(*dst, base_reg);
    return !range.has_value() || (range->first < slot_off + 4 && slot_off < range->second);
  };
  auto check_stmt = [&](const RtlExpr& stmt) -> bool {
    if (stmt.IsSet() && stmt.children.size() == 2) return check_dest(stmt.SetDest());
    return stmt.op == RtlOp::kClobber && stmt.children.size() == 1 && check_dest(stmt.children[0]);
  };
  if (pat.op == RtlOp::kParallel) {
    return std::any_of(pat.children.begin(), pat.children.end(), check_stmt);
  }
  return check_stmt(pat);
}

// Traces the sign-bit provenance of an `SImode` hard GPR or non-volatile
// `[sp + off]` slot backward within a block across reg copies, spill
// stores/loads, and sign-preserving arithmetic right shifts (`ashiftrt 16|24`)
// (`expr.c:936-985`, `cse.c`). Returns the defining instruction index and
// whether an `ashiftrt 16|24` was traversed.
std::optional<std::pair<size_t, bool>> ResolveSignBitOriginInBlock(
    const std::vector<NoConflictBlockInsn>& insns, size_t start_idx, int init_reg,
    std::optional<int64_t> init_sp_off) {
  int cur_reg = init_reg;
  std::optional<int64_t> cur_sp_off = init_sp_off;
  bool saw_sign_ext_sra = false;
  auto is_callee_saved_gpr = [](int r) { return (r >= 16 && r <= 23) || r == 30; };
  auto step_pat = [&](size_t k, const RtlExpr& pat, bool is_call) -> int {
    // Returns: 0 = continue, 1 = found origin at `k`, -1 = abort.
    if (cur_reg >= 0) {
      if (is_call && !is_callee_saved_gpr(cur_reg)) {
        return -1;
      }
      MipsHardRegSet defs;
      MipsHardRegSet uses;
      CollectHardRegDefsAndUses(pat, /*gp64=*/false, /*fp64=*/false, &defs, &uses);
      if (!defs.Test(cur_reg)) {
        return 0;
      }
      if (pat.IsSet() && pat.children.size() == 2 && pat.SetDest().IsHardReg() &&
          pat.SetDest().mode == RtlMachineMode::kSi && pat.SetDest().RegNo() == cur_reg) {
        const RtlExpr& rhs = pat.SetSrc();
        if (rhs.IsHardReg() && rhs.mode == RtlMachineMode::kSi && rhs.RegNo() >= 1 &&
            rhs.RegNo() <= 30) {
          cur_reg = rhs.RegNo();
          return 0;
        }
        if (const auto off = ExtractNoConflictSpSiMemOffset(rhs); off.has_value()) {
          cur_reg = -1;
          cur_sp_off = *off;
          return 0;
        }
        if (rhs.op == RtlOp::kAshiftrt && rhs.mode == RtlMachineMode::kSi &&
            rhs.children.size() == 2 && rhs.children[0].IsHardReg() &&
            rhs.children[0].mode == RtlMachineMode::kSi && rhs.children[0].RegNo() >= 1 &&
            rhs.children[0].RegNo() <= 30 && rhs.children[1].IsConstInt() &&
            (rhs.children[1].int_val == 16 || rhs.children[1].int_val == 24)) {
          cur_reg = rhs.children[0].RegNo();
          saw_sign_ext_sra = true;
          return 0;
        }
      }
      return 1;
    }
    if (cur_sp_off.has_value()) {
      if (pat.IsSet() && pat.children.size() == 2) {
        if (const auto dst_off = ExtractNoConflictSpSiMemOffset(pat.SetDest());
            dst_off.has_value() && *dst_off == *cur_sp_off) {
          if (!ExprHasVolatileOrAsm(pat) && pat.SetSrc().IsHardReg() &&
              pat.SetSrc().mode == RtlMachineMode::kSi && pat.SetSrc().RegNo() >= 1 &&
              pat.SetSrc().RegNo() <= 30) {
            cur_reg = pat.SetSrc().RegNo();
            cur_sp_off.reset();
            return 0;
          }
          return -1;
        }
      }
      if (PatMayOverwriteNoConflictSpSiSlot(pat, *cur_sp_off)) {
        return -1;
      }
      return 0;
    }
    return -1;
  };
  for (size_t rev = start_idx; rev > 0; --rev) {
    const size_t k = rev - 1;
    const RtlExpr& pat = insns[k].parsed.pattern;
    if (pat.op == RtlOp::kSequence && pat.children.size() == 2) {
      auto head_pn = RtlPatternAndNotes::FromSequenceSubInsn(pat.children[0]);
      auto slot_pn = RtlPatternAndNotes::FromSequenceSubInsn(pat.children[1]);
      if (!head_pn.ok() || !slot_pn.ok()) {
        return std::nullopt;
      }
      const bool head_is_call =
          pat.children[0].op == RtlOp::kCallInsn || ContainsCallInExpr(head_pn->pattern);
      const int hr = step_pat(k, head_pn->pattern, head_is_call);
      if (hr < 0) return std::nullopt;
      if (hr > 0) return std::make_pair(k, saw_sign_ext_sra);
      if (!pat.children[1].flags.in_struct) {
        const int sr = step_pat(k, slot_pn->pattern, /*is_call=*/false);
        if (sr < 0) return std::nullopt;
        if (sr > 0) return std::make_pair(k, saw_sign_ext_sra);
      }
      continue;
    }
    if (insns[k].is_jump_or_ret) {
      return std::nullopt;
    }
    const int res = step_pat(k, pat, insns[k].is_call);
    if (res < 0) return std::nullopt;
    if (res > 0) return std::make_pair(k, saw_sign_ext_sra);
  }
  return std::nullopt;
}

// Returns true if stack slot `[frame_base + sp_off]` is written in `cfg`
// exclusively by a sign-fill `(ashiftrt:SI ... (const_int 31))` with no
// overlapping non-`SI` (`DI`/`HI`/`QI`/`BLK`) stack overwrite (`optabs.c:2429-2526`).
bool IsSpilledSignFillStackSlot(const RtlControlFlowGraph& cfg, int64_t sp_off) {
  const int frame_base = cfg.sideband.frame_pointer_needed ? 30 : 29;
  bool found_sign_store = false;
  for (const RtlBasicBlock& pb : cfg.rpo_blocks) {
    std::vector<RtlExpr> flat;
    flat.reserve(pb.instructions.size() + 2);
    for (const std::string& raw : pb.instructions) {
      auto parsed = ParsePatternAndNotes(raw);
      if (!parsed.ok()) continue;
      if (parsed->pattern.op == RtlOp::kSequence && parsed->pattern.children.size() == 2) {
        for (const RtlExpr& sub : parsed->pattern.children) {
          if (!sub.children.empty()) flat.push_back(sub.children[0]);
        }
      } else {
        flat.push_back(std::move(parsed->pattern));
      }
    }
    for (size_t k = 0; k < flat.size(); ++k) {
      const RtlExpr& p = flat[k];
      if (!p.IsSet() || ExtractNoConflictSpSiMemOffset(p.SetDest(), frame_base) != sp_off) {
        if (PatMayOverwriteNoConflictSpSiSlot(p, sp_off, frame_base, /*frame_only=*/true)) {
          return false;
        }
        continue;
      }
      if (!p.SetSrc().IsHardReg() || p.SetSrc().mode != RtlMachineMode::kSi) return false;
      const int val_reg = p.SetSrc().RegNo();
      bool matched_sra = false;
      for (size_t rev = k; rev > 0; --rev) {
        const RtlExpr& prev = flat[rev - 1];
        if (prev.IsSet() && prev.SetDest().IsHardReg() &&
            prev.SetDest().mode == RtlMachineMode::kSi && prev.SetDest().RegNo() == val_reg &&
            prev.SetSrc().op == RtlOp::kAshiftrt && prev.SetSrc().mode == RtlMachineMode::kSi &&
            prev.SetSrc().children.size() == 2 && prev.SetSrc().children[1].IsConstInt() &&
            prev.SetSrc().children[1].int_val == 31) {
          matched_sra = true;
          break;
        }
        MipsHardRegSet d, u;
        CollectHardRegDefsAndUses(prev, /*gp64=*/false, /*fp64=*/false, &d, &u);
        if (d.Test(val_reg) || ContainsCallInExpr(prev)) break;
      }
      if (!matched_sra) return false;
      found_sign_store = true;
    }
  }
  return found_sign_store;
}

bool TryMatchExtendHighWordFill(const RtlControlFlowGraph& cfg,
                                const std::vector<NoConflictBlockInsn>& insns, size_t i,
                                int src_reg, RtlMachineMode src_mode,
                                std::optional<size_t> narrow_sll_idx, int dh,
                                const absl::btree_set<size_t>& used_indices, size_t* out_j,
                                std::optional<size_t>* out_hilo_sra_idx,
                                bool* out_hi_is_spilled_sign_fill) {
  *out_hi_is_spilled_sign_fill = false;
  const int dl = dh + 1;
  const RtlExpr& pi = insns[i].parsed.pattern;
  const std::optional<int64_t> lo_mem_off = (src_reg < 0 && pi.IsSet() && pi.children.size() == 2)
                                                ? ExtractNoConflictSpSiMemOffset(pi.children[1])
                                                : std::nullopt;
  for (size_t j = 0; j < insns.size(); ++j) {
    if (j == i || (narrow_sll_idx.has_value() && j <= *narrow_sll_idx) ||
        used_indices.contains(j)) {
      continue;
    }
    const RtlExpr& pj = insns[j].parsed.pattern;
    if (pj.op != RtlOp::kSet || pj.children.size() != 2 || !MatchGp32WordDest(pj.children[0], dh)) {
      continue;
    }
    const RtlExpr& hi_src = pj.children[1];
    const bool is_zero_hi = !narrow_sll_idx.has_value() &&
                            (hi_src.op == RtlOp::kConstInt && hi_src.int_val == 0) &&
                            !(j < i && insns[i].read_regs.Test(dh));
    const bool hi_is_sra31 = hi_src.op == RtlOp::kAshiftrt && hi_src.mode == RtlMachineMode::kSi &&
                             hi_src.children.size() == 2 && hi_src.children[0].op == RtlOp::kReg &&
                             hi_src.children[0].mode == RtlMachineMode::kSi &&
                             hi_src.children[1].op == RtlOp::kConstInt &&
                             hi_src.children[1].int_val == 31;
    bool is_sign_hi = src_reg >= 0 && src_mode == RtlMachineMode::kSi && hi_is_sra31 &&
                      (hi_src.children[0].RegNo() == src_reg ||
                       (!narrow_sll_idx.has_value() && i < j && hi_src.children[0].RegNo() == dl));
    int cse_hi_sign_reg = -1;
    // Mirrors `expr.c:936-985` + `cse.c`: when `lowfrom` was CSE'd from an
    // earlier `(ashiftrt:SI tmp 16|24)` (kept in a register or spilled to
    // `[sp + off]`), `combine`/`cse` simplifies `(ashiftrt:SI lowfrom 31)` to
    // `(ashiftrt:SI tmp 31)` because the sign bit is invariant under arithmetic
    // right shift.
    if (!is_zero_hi && !is_sign_hi && !narrow_sll_idx.has_value() && i < j && hi_is_sra31 &&
        src_mode == RtlMachineMode::kSi && (src_reg >= 0 || lo_mem_off.has_value())) {
      const int hi_r = hi_src.children[0].RegNo();
      if (hi_r >= 1 && hi_r <= 30 && hi_r != dh && hi_r != dl) {
        const auto lo_orig = ResolveSignBitOriginInBlock(insns, i, src_reg, lo_mem_off);
        const auto hi_orig = ResolveSignBitOriginInBlock(insns, j, hi_r, std::nullopt);
        if (lo_orig.has_value() && hi_orig.has_value() && lo_orig->second &&
            lo_orig->first == hi_orig->first) {
          is_sign_hi = true;
          cse_hi_sign_reg = hi_r;
        }
      }
    }
    std::optional<size_t> hilo_sra_idx;
    if (src_reg >= 0 && !is_zero_hi && !is_sign_hi && dh == 64 && hi_src.op == RtlOp::kReg &&
        hi_src.mode == RtlMachineMode::kSi) {
      const int tmp_reg = hi_src.RegNo();
      for (size_t rev = j; rev > 0; --rev) {
        const size_t cand_sra = rev - 1;
        if (cand_sra == i || (narrow_sll_idx.has_value() && cand_sra <= *narrow_sll_idx)) {
          continue;
        }
        const RtlExpr& ps = insns[cand_sra].parsed.pattern;
        if (ps.op == RtlOp::kSet && ps.children.size() == 2 && ps.children[0].op == RtlOp::kReg &&
            ps.children[0].mode == RtlMachineMode::kSi && ps.children[0].RegNo() == tmp_reg &&
            ps.children[1].op == RtlOp::kAshiftrt && ps.children[1].mode == RtlMachineMode::kSi &&
            ps.children[1].children.size() == 2 && ps.children[1].children[0].op == RtlOp::kReg &&
            ps.children[1].children[0].mode == RtlMachineMode::kSi &&
            ps.children[1].children[0].RegNo() == src_reg &&
            ps.children[1].children[1].op == RtlOp::kConstInt &&
            ps.children[1].children[1].int_val == 31 && (tmp_reg != src_reg || cand_sra >= i)) {
          hilo_sra_idx = cand_sra;
          is_sign_hi = true;
          break;
        }
        if (insns[cand_sra].write_regs.Test(tmp_reg) || insns[cand_sra].is_call ||
            insns[cand_sra].is_jump_or_ret) {
          break;
        }
      }
    }
    bool hi_is_spilled_sign = false;
    if (!is_zero_hi && !is_sign_hi && !narrow_sll_idx.has_value() &&
        !(j < i && insns[i].read_regs.Test(dh)) && src_reg >= 0 &&
        src_mode == RtlMachineMode::kSi && dh != 64) {
      const int frame_base = cfg.sideband.frame_pointer_needed ? 30 : 29;
      if (const auto sp_off = ExtractNoConflictSpSiMemOffset(hi_src, frame_base);
          sp_off.has_value() && IsSpilledSignFillStackSlot(cfg, *sp_off)) {
        is_sign_hi = true;
        hi_is_spilled_sign = true;
      }
    }
    if (!is_zero_hi && !is_sign_hi) {
      continue;
    }
    size_t lo_pos = std::min(i, j);
    if (hilo_sra_idx.has_value()) {
      lo_pos = std::min(lo_pos, *hilo_sra_idx);
    }
    if (narrow_sll_idx.has_value()) {
      lo_pos = std::min(lo_pos, *narrow_sll_idx);
    }
    const size_t hi_pos = std::max(i, j);
    const bool hi_reads_src = !is_zero_hi && !hi_is_spilled_sign && !hilo_sra_idx.has_value() &&
                              hi_src.children[0].RegNo() == src_reg;
    const size_t src_live_start =
        narrow_sll_idx.has_value()
            ? *narrow_sll_idx
            : (hilo_sra_idx.has_value() ? std::min(i, *hilo_sra_idx) : (hi_reads_src ? lo_pos : i));
    const size_t src_live_end = hilo_sra_idx.has_value() ? std::max(i, *hilo_sra_idx)
                                : hi_reads_src           ? hi_pos
                                                         : i;
    bool span_clean = true;
    for (size_t k = lo_pos; k < hi_pos; ++k) {
      if (k == i || k == j || (hilo_sra_idx.has_value() && k == *hilo_sra_idx) ||
          (narrow_sll_idx.has_value() && k == *narrow_sll_idx)) {
        continue;
      }
      if (insns[k].is_call || insns[k].is_jump_or_ret || insns[k].write_regs.Test(dh) ||
          insns[k].write_regs.Test(dl) ||
          (src_reg >= 0 && k >= src_live_start && k < src_live_end &&
           insns[k].write_regs.Test(src_reg)) ||
          (cse_hi_sign_reg >= 0 && insns[k].write_regs.Test(cse_hi_sign_reg)) ||
          insns[k].read_regs.Test(dh) || insns[k].read_regs.Test(dl)) {
        span_clean = false;
        break;
      }
    }
    if (!span_clean) {
      continue;
    }
    *out_j = j;
    *out_hilo_sra_idx = hilo_sra_idx;
    *out_hi_is_spilled_sign_fill = hi_is_spilled_sign;
    return true;
  }
  return false;
}

struct NoConflictExtendMatch {
  int src_reg = -1;
  RtlMachineMode src_mode = RtlMachineMode::kSi;
  int dh = -1;
  size_t lo_idx = 0;
  size_t hi_idx = 0;
  size_t lo_pos = 0;
  bool hi_is_spilled_sign_fill = false;
  std::optional<size_t> di_consumer_idx;
};

// Helper 1 of `RestoreNoConflictExtendClobbersInBlock`: identifies a
// `!TARGET_64BIT` `emit_no_conflict_block` (`optabs.c:2429-2526`) 32-to-64-bit
// extension anchored at `lo_idx` (`i`) whose `DImode` result is consumed in the
// same block and does not already have an explicit `(clobber (reg:DI dh))`.
std::optional<NoConflictExtendMatch> FindNoConflictExtendMatch(
    const RtlControlFlowGraph& cfg, size_t b, const std::vector<NoConflictBlockInsn>& insns,
    size_t i, bool gp64, bool fp64, bool runs_sched2, const absl::btree_set<size_t>& used_indices,
    std::optional<TailDelaySlotDiConsumerFn> tail_di_consumer_check) {
  const RtlExpr& pi = insns[i].parsed.pattern;
  if (pi.op != RtlOp::kSet || pi.children.size() != 2) {
    return std::nullopt;
  }
  int src_reg = -1;
  RtlMachineMode src_mode = RtlMachineMode::kSi;
  bool is_mem_src = false;
  std::optional<size_t> narrow_sll_idx;
  if (pi.children[1].op == RtlOp::kReg && pi.children[1].mode == RtlMachineMode::kSi) {
    src_reg = pi.children[1].RegNo();
  } else if (pi.children[1].op == RtlOp::kZeroExtend &&
             pi.children[1].mode == RtlMachineMode::kSi && pi.children[1].children.size() == 1 &&
             pi.children[1].children[0].IsHardReg() &&
             !pi.children[1].children[0].IsArgPointerReg() &&
             (pi.children[1].children[0].mode == RtlMachineMode::kQi ||
              pi.children[1].children[0].mode == RtlMachineMode::kHi)) {
    // Mirrors `config/mips/mips.md:2190-2263` (`zero_extendhisi2`/
    // `zero_extendqisi2`) + `optabs.c:2429-2526` (`emit_no_conflict_block`).
    src_reg = pi.children[1].children[0].RegNo();
    src_mode = pi.children[1].children[0].mode;
  } else if ((pi.children[1].op == RtlOp::kMem && pi.children[1].mode == RtlMachineMode::kSi &&
              !pi.children[1].flags.volatil) ||
             (pi.children[1].op == RtlOp::kZeroExtend &&
              pi.children[1].mode == RtlMachineMode::kSi && pi.children[1].children.size() == 1 &&
              pi.children[1].children[0].op == RtlOp::kMem &&
              !pi.children[1].children[0].flags.volatil &&
              (pi.children[1].children[0].mode == RtlMachineMode::kQi ||
               pi.children[1].children[0].mode == RtlMachineMode::kHi))) {
    // Mirrors `optabs.c:2429-2526` (`emit_no_conflict_block`),
    // `config/mips/mips.md:2190-2263` (`zero_extend*`),
    // and `reload1.c:1980-1988`: `zero_extend*di2` from a non-volatile `MEM`
    // emits `(clobber (reg:DI dh)) (REG_LIBCALL)` + `(subreg:SI (reg:DI dh) 1)`
    // load + `(subreg:SI (reg:DI dh) 0) = (const_int 0)`.
    is_mem_src = true;
  } else if (pi.children[1].op == RtlOp::kAshiftrt && pi.children[1].mode == RtlMachineMode::kSi &&
             pi.children[1].children.size() == 2 && pi.children[1].children[0].op == RtlOp::kReg &&
             pi.children[1].children[0].mode == RtlMachineMode::kSi &&
             pi.children[1].children[1].op == RtlOp::kConstInt &&
             (pi.children[1].children[1].int_val == 16 ||
              pi.children[1].children[1].int_val == 24)) {
    const int cand_src = pi.children[1].children[0].RegNo();
    const int64_t sh = pi.children[1].children[1].int_val;
    for (size_t rev = i; rev > 0; --rev) {
      const size_t k = rev - 1;
      if (used_indices.contains(k) || insns[k].is_call || insns[k].is_jump_or_ret) {
        break;
      }
      if (insns[k].write_regs.Test(cand_src)) {
        const RtlExpr& pk = insns[k].parsed.pattern;
        const auto is_sll_src_gpr = [](const RtlExpr& e) {
          if (e.op == RtlOp::kReg && e.mode == RtlMachineMode::kSi) {
            return true;
          }
          return e.op == RtlOp::kSubreg && e.mode == RtlMachineMode::kSi &&
                 e.children.size() == 1 && e.int_val == 0 && e.children[0].IsHardReg() &&
                 !e.children[0].flags.integrated &&
                 (e.children[0].mode == RtlMachineMode::kQi ||
                  e.children[0].mode == RtlMachineMode::kHi) &&
                 e.children[0].RegNo() >= 1 && e.children[0].RegNo() <= 30;
        };
        if (pk.op == RtlOp::kSet && pk.children.size() == 2 && pk.children[0].op == RtlOp::kReg &&
            pk.children[0].mode == RtlMachineMode::kSi && pk.children[0].RegNo() == cand_src &&
            pk.children[1].op == RtlOp::kAshift && pk.children[1].mode == RtlMachineMode::kSi &&
            pk.children[1].children.size() == 2 && is_sll_src_gpr(pk.children[1].children[0]) &&
            pk.children[1].children[1].op == RtlOp::kConstInt &&
            pk.children[1].children[1].int_val == sh) {
          src_reg = cand_src;
          narrow_sll_idx = k;
        }
        break;
      }
    }
  }
  const bool valid_src_gpr =
      (src_reg >= 1 && src_reg <= 25) || (src_reg == 30 && !cfg.sideband.frame_pointer_needed);
  if (!is_mem_src && !valid_src_gpr) {
    return std::nullopt;
  }

  static constexpr int kCandidateDiRegs[] = {2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 64};
  for (int dh : kCandidateDiRegs) {
    const int dl = dh + 1;
    if ((src_mode == RtlMachineMode::kSi && src_reg == dl) ||
        !MatchGp32WordDest(pi.children[0], dl)) {
      continue;
    }
    size_t j = 0;
    std::optional<size_t> hilo_sra_idx;
    bool hi_is_spilled_sign_fill = false;
    if (!TryMatchExtendHighWordFill(cfg, insns, i, src_reg, src_mode, narrow_sll_idx, dh,
                                    used_indices, &j, &hilo_sra_idx, &hi_is_spilled_sign_fill)) {
      continue;
    }
    size_t lo_pos = std::min(i, j);
    if (hilo_sra_idx.has_value()) {
      lo_pos = std::min(lo_pos, *hilo_sra_idx);
    }
    // Mirrors `optabs.c:2469-2488` (`emit_no_conflict_block`): pre-`sched2`,
    // `sll tmp, src, 16|24` precedes `(clobber (reg:DI dh))`; under `sched2`,
    // the zero-cost clobber can hoist ahead of `sll`.
    if (runs_sched2 && narrow_sll_idx.has_value()) {
      lo_pos = std::min(lo_pos, *narrow_sll_idx);
    }
    const size_t hi_pos = std::max(i, j);

    bool di_consumed = false;
    std::optional<size_t> di_consumer_idx;
    for (size_t k = hi_pos + 1; k < insns.size(); ++k) {
      if (ExprReadsExplicitDiReg(insns[k].parsed.pattern, dh)) {
        di_consumed = true;
        di_consumer_idx = k;
        break;
      }
      if (insns[k].write_regs.Test(dh) || insns[k].write_regs.Test(dl) || insns[k].is_call) {
        break;
      }
    }
    if (!di_consumed && tail_di_consumer_check.has_value()) {
      std::vector<RtlPatternAndNotes> tail_insns;
      tail_insns.reserve(insns.size() - (hi_pos + 1));
      for (size_t k = hi_pos + 1; k < insns.size(); ++k) {
        tail_insns.push_back(insns[k].parsed);
      }
      if ((*tail_di_consumer_check)(cfg, b, tail_insns, dh, gp64, fp64)) {
        di_consumed = true;
        di_consumer_idx = insns.size() - 1;
      }
    }
    if (!di_consumed) {
      continue;
    }

    bool already_has_clobber = false;
    for (size_t rev = lo_pos; rev > 0; --rev) {
      const RtlExpr& prev_pat = insns[rev - 1].parsed.pattern;
      if (prev_pat.op == RtlOp::kClobber && prev_pat.children.size() == 1 &&
          prev_pat.children[0].op == RtlOp::kReg &&
          prev_pat.children[0].mode == RtlMachineMode::kDi && prev_pat.children[0].RegNo() == dh) {
        already_has_clobber = true;
        break;
      }
      // `sched.c:2201-2234` + `config/mips/mips.h:1203-1210`
      // (`CALL_USED_REGISTERS`): `sched2` can hoist a callee-saved
      // `(clobber (reg:DI s_even))` (`$s0-$s7`, even pairs `16, 18, 20, 22`)
      // across a `CALL_INSN` because calls do not clobber callee-saved regs.
      const bool call_clobbers_pair = insns[rev - 1].is_call && (dh < 16 || dh > 22);
      if (insns[rev - 1].write_regs.Test(dh) || insns[rev - 1].write_regs.Test(dl) ||
          insns[rev - 1].read_regs.Test(dh) || insns[rev - 1].read_regs.Test(dl) ||
          call_clobbers_pair) {
        break;
      }
    }
    if (already_has_clobber) {
      return std::nullopt;
    }
    return NoConflictExtendMatch{
        .src_reg = src_reg,
        .src_mode = src_mode,
        .dh = dh,
        .lo_idx = i,
        .hi_idx = j,
        .lo_pos = lo_pos,
        .hi_is_spilled_sign_fill = hi_is_spilled_sign_fill,
        .di_consumer_idx = di_consumer_idx,
    };
  }
  return std::nullopt;
}

// Helper 2 of `RestoreNoConflictExtendClobbersInBlock`: computes the exact
// block insertion position for `(clobber (reg:DI match.dh))` accounting for
// `sched2` (`sched.c:1382, 2384-2430`, `config/mips/mips.md:153-163`) load-stall
// hoisting, prologue saves, consumer-fed loads, and callee-saved cross-call FP
// stall slots.
size_t ComputeClobberInsertPos(const std::vector<NoConflictBlockInsn>& insns,
                               const NoConflictExtendMatch& match, bool runs_sched2,
                               const sched_model::MachineModel& mm) {
  const int dh = match.dh;
  const int dl = dh + 1;
  const int src_reg = match.src_reg;
  const size_t lo_pos = match.lo_pos;
  size_t insert_pos = lo_pos;

  const bool is_zero_extend_hi_after_lo =
      runs_sched2 && match.hi_idx > match.lo_idx && insns[match.hi_idx].parsed.pattern.IsSet() &&
      insns[match.hi_idx].parsed.pattern.SetSrc().IsConstInt() &&
      insns[match.hi_idx].parsed.pattern.SetSrc().int_val == 0;

  // Mirrors `optabs.c:2445-2488` + `sched.c:2469-2501` (`birthing_insn_p`) +
  // `reload1.c:5641`: when `lo_pos` was stepped back to a `QI`/`HI` sign-extend
  // `ashift` (`src_reg = ashift(sub_r, 24|16)`), `sched1` hoisted
  // `(clobber (reg:DI dh))` (`birthing_insn_p == 0`) ahead of `ashift`
  // (`birthing_insn_p == 1`), so `reload1.c` emitted any stack-slot reload of
  // `sub_r` *after* `(clobber (reg:DI dh))`. When `sched2` hoists that stack
  // reload earlier, `(clobber (reg:DI dh))` stays ahead of the reload provided
  // `dh`/`dl` are untouched in between.
  if (runs_sched2 && src_reg >= 0 && lo_pos < match.lo_idx) {
    const RtlExpr& sll_pat = insns[lo_pos].parsed.pattern;
    if (sll_pat.IsSet() && sll_pat.SetDest().IsHardReg() && sll_pat.SetDest().RegNo() == src_reg &&
        sll_pat.SetSrc().op == RtlOp::kAshift && sll_pat.SetSrc().children.size() == 2 &&
        sll_pat.SetSrc().children[1].IsConstInt() &&
        (sll_pat.SetSrc().children[1].int_val == 24 ||
         sll_pat.SetSrc().children[1].int_val == 16)) {
      int sub_r = -1;
      const RtlExpr& aop = sll_pat.SetSrc().children[0];
      if (aop.IsHardReg()) {
        sub_r = aop.RegNo();
      } else if (aop.IsSubreg() && !aop.children.empty() && aop.children[0].IsHardReg()) {
        sub_r = aop.children[0].RegNo();
      }
      if (sub_r >= 0 && sub_r != dh && sub_r != dl) {
        for (size_t srev = lo_pos; srev > 0; --srev) {
          const size_t sc = srev - 1;
          if (insns[sc].is_call || insns[sc].is_jump_or_ret || insns[sc].read_regs.Test(dh) ||
              insns[sc].read_regs.Test(dl) || insns[sc].write_regs.Test(dh) ||
              insns[sc].write_regs.Test(dl)) {
            break;
          }
          if (insns[sc].write_regs.Test(sub_r)) {
            const RtlExpr& spat = insns[sc].parsed.pattern;
            if (spat.IsSet() && spat.SetDest().IsHardReg() && spat.SetDest().RegNo() == sub_r &&
                spat.SetSrc().IsMem() && !spat.SetSrc().flags.volatil &&
                !spat.SetSrc().children.empty()) {
              const RtlExpr& addr = spat.SetSrc().children[0];
              const bool is_stack_addr =
                  (addr.IsHardReg() && (addr.RegNo() == 29 || addr.RegNo() == 30)) ||
                  (addr.op == RtlOp::kPlus && addr.children.size() == 2 &&
                   addr.children[0].IsHardReg() &&
                   (addr.children[0].RegNo() == 29 || addr.children[0].RegNo() == 30) &&
                   addr.children[1].IsConstInt());
              if (is_stack_addr) {
                return sc;
              }
            }
            break;
          }
        }
      }
    }
  }

  for (size_t rev = lo_pos; rev > 0; --rev) {
    const size_t cand = rev - 1;
    const RtlExpr& cpat = insns[cand].parsed.pattern;
    if (insns[cand].is_call || insns[cand].is_jump_or_ret || insns[cand].read_regs.Test(dh) ||
        insns[cand].read_regs.Test(dl) || insns[cand].write_regs.Test(dh) ||
        insns[cand].write_regs.Test(dl)) {
      break;
    }
    if (src_reg >= 0 && insns[cand].write_regs.Test(src_reg)) {
      // `optabs.c:2429-2526` + `sched.c:1382, 2384-2430` +
      // `config/mips/mips.md:153-163`: when a zero-extend `lo` consumer
      // immediately follows an ALU producer of `src_reg` that is stalled on an
      // earlier load (`result_ready_cost > distance`), `sched2` schedules the
      // zero-cost `clobber` into the unfilled load-delay stall ahead of `cand`.
      if (is_zero_extend_hi_after_lo && cand == lo_pos - 1 && cand > 0) {
        bool stalled_on_recent_load = false;
        const int max_load_ready =
            mm.UnitOf(sched_model::InsnType::kLoad, RtlMachineMode::kSi).ready;
        const size_t max_dist = (max_load_ready > 1) ? static_cast<size_t>(max_load_ready - 1) : 0;
        const size_t lo_win = (cand > max_dist) ? (cand - max_dist) : 0;
        for (size_t m = lo_win; m < cand; ++m) {
          const RtlExpr& mpat = insns[m].parsed.pattern;
          if (mpat.IsSet() && mpat.SetDest().IsHardReg() &&
              mm.TypeOf(insns[m].parsed, sched_model::Phase::kSched2) ==
                  sched_model::InsnType::kLoad &&
              mm.ResultReadyCost(insns[m].parsed, sched_model::Phase::kSched2) >
                  static_cast<int>(cand - m) &&
              insns[cand].read_regs.Test(mpat.SetDest().RegNo())) {
            stalled_on_recent_load = true;
            break;
          }
        }
        if (stalled_on_recent_load) {
          insert_pos = cand;
        }
      }
      // Mirrors `sched.c:2469-2501` (`birthing_insn_p`) + `local-alloc.c:2104-2181`
      // (`find_free_reg`): under `sched1`/`sched2`, if `cand` is a `PARALLEL`
      // producing `src_reg > dl` with a call-used GPR scratch clobber `cr > dl`
      // (skipping call-used pair `dh..dl`), `sched1` hoisted
      // `(clobber (reg:DI dh))` ahead of `cand` so `dh..dl` was live across `cand`.
      if (runs_sched2 && dh >= 2 && dl < 16 && src_reg > dl && IsMipsMatchScratchParallel(cpat)) {
        for (const RtlExpr& ch : cpat.children) {
          if (ch.op == RtlOp::kClobber && !ch.children.empty() && ch.children[0].IsHardReg()) {
            const int cr = ch.children[0].RegNo();
            if (cr > dl && ((cr >= 2 && cr <= 15) || cr == 24 || cr == 25)) {
              insert_pos = cand;
              break;
            }
          }
        }
      }
      break;
    }
    if (IsNoConflictPrologueSaveStore(cpat)) {
      if (runs_sched2) {
        insert_pos = cand;
      }
      continue;
    }
    if (match.di_consumer_idx.has_value() && cpat.op == RtlOp::kSet && cpat.children.size() == 2 &&
        cpat.children[0].op == RtlOp::kReg && cpat.children[1].op == RtlOp::kMem &&
        !cpat.children[1].flags.volatil) {
      const int load_reg = cpat.children[0].RegNo();
      const bool load_is_pair = (cpat.children[0].mode == RtlMachineMode::kDi ||
                                 cpat.children[0].mode == RtlMachineMode::kDf);
      bool fed_to_di_consumer = insns[*match.di_consumer_idx].read_regs.Test(load_reg);
      if (fed_to_di_consumer) {
        for (size_t m = cand + 1; m < *match.di_consumer_idx; ++m) {
          if (insns[m].read_regs.Test(load_reg) || insns[m].write_regs.Test(load_reg) ||
              (load_is_pair &&
               (insns[m].read_regs.Test(load_reg + 1) || insns[m].write_regs.Test(load_reg + 1)))) {
            fed_to_di_consumer = false;
            break;
          }
        }
      }
      bool overlap_src_def_precedes_loads = false;
      if (!fed_to_di_consumer && runs_sched2 && src_reg >= 0 && (dh == src_reg || dl == src_reg)) {
        for (size_t prev_k = cand; prev_k > 0; --prev_k) {
          const auto& pk = insns[prev_k - 1];
          if (pk.is_call || pk.is_jump_or_ret) {
            break;
          }
          if (pk.write_regs.Test(src_reg)) {
            if (pk.parsed.pattern.IsSet() && pk.parsed.pattern.SetDest().IsHardReg() &&
                pk.parsed.pattern.SetDest().RegNo() == src_reg &&
                pk.parsed.pattern.SetDest().mode != RtlMachineMode::kDi) {
              overlap_src_def_precedes_loads = true;
            }
            break;
          }
          if (pk.read_regs.Test(dh) || pk.read_regs.Test(dl) || pk.write_regs.Test(dh) ||
              pk.write_regs.Test(dl)) {
            break;
          }
          const RtlExpr& pkpat = pk.parsed.pattern;
          const bool is_save_or_load = IsNoConflictPrologueSaveStore(pkpat) ||
                                       (pkpat.IsSet() && pkpat.SetDest().IsHardReg() &&
                                        pkpat.SetSrc().IsMem() && !pkpat.SetSrc().flags.volatil);
          if (!is_save_or_load) {
            break;
          }
        }
      }
      if (fed_to_di_consumer || overlap_src_def_precedes_loads) {
        insert_pos = cand;
        continue;
      }
    }
    break;
  }

  // `config/mips/mips.c:4891-5063` (`mips_expand_prologue` emits callee-saved
  // GPR saves in descending order `$s7..$s0`) + `sched.c:2001-2120` (anti-dep
  // from `(clobber (reg:DI dh))` onto `sw $dl` / `sw $dh`): if `sched2` placed
  // `dh`/`dl`'s prologue save strictly ahead of a higher-numbered callee-saved
  // GPR prologue save (`> dl`), `(clobber (reg:DI dh))` sat immediately after
  // `dh`/`dl`'s prologue save.
  if (runs_sched2 && insert_pos == lo_pos && dh >= 16 && dh <= 22 && (dh % 2) == 0) {
    bool saw_higher_gpr_prologue_save = false;
    for (size_t rev = lo_pos; rev > 0; --rev) {
      const size_t cand = rev - 1;
      if (insns[cand].is_call || insns[cand].is_jump_or_ret || insns[cand].write_regs.Test(dh) ||
          insns[cand].write_regs.Test(dl)) {
        break;
      }
      const RtlExpr& cpat = insns[cand].parsed.pattern;
      if (IsNoConflictPrologueSaveStore(cpat)) {
        const int sr = cpat.children[1].RegNo();
        if (sr == dh || sr == dl) {
          if (saw_higher_gpr_prologue_save) {
            insert_pos = cand + 1;
          }
          break;
        }
        if (sr > dl && sr <= 23) {
          saw_higher_gpr_prologue_save = true;
        }
        continue;
      }
      if (insns[cand].read_regs.Test(dh) || insns[cand].read_regs.Test(dl)) {
        break;
      }
    }
  }

  // `optabs.c:2429-2526` + `sched.c:1382, 2384-2430` +
  // `config/mips/mips.md:153-163`: `sched1` may hoist a callee-saved
  // `(clobber (reg:DI dh))` across a `CALL_INSN`, and `sched2` may schedule it
  // into an unfilled `const_double -> FP arith` stall (`result_ready_cost > dist`).
  if (runs_sched2 && insert_pos == lo_pos && dh >= 16 && dh <= 22 && (dh % 2) == 0) {
    bool crossed_call = false;
    for (size_t rev = lo_pos; rev > 0; --rev) {
      const size_t u = rev - 1;
      if (insns[u].is_jump_or_ret || insns[u].read_regs.Test(dh) || insns[u].read_regs.Test(dl) ||
          insns[u].write_regs.Test(dh) || insns[u].write_regs.Test(dl)) {
        break;
      }
      if (insns[u].is_call) {
        if (crossed_call) {
          break;
        }
        crossed_call = true;
        continue;
      }
      if (!crossed_call || u == 0 || u + 1 >= lo_pos) {
        continue;
      }
      auto is_fp_const_load = [](const RtlExpr& p) {
        return p.IsSet() && p.SetDest().IsHardReg() && p.SetDest().RegNo() >= 32 &&
               p.SetDest().RegNo() < 64 && p.SetSrc().op == RtlOp::kConstDouble;
      };
      auto is_fp_arith_using = [&](size_t idx, int fp_reg) {
        const RtlExpr& p = insns[idx].parsed.pattern;
        return p.IsSet() && p.SetDest().IsHardReg() && p.SetDest().RegNo() >= 32 &&
               p.SetDest().RegNo() < 64 &&
               (p.SetSrc().op == RtlOp::kPlus || p.SetSrc().op == RtlOp::kMinus ||
                p.SetSrc().op == RtlOp::kMult || p.SetSrc().op == RtlOp::kDiv) &&
               insns[idx].read_regs.Test(fp_reg);
      };
      auto is_gpr_reg_move = [&](size_t idx) {
        const RtlExpr& p = insns[idx].parsed.pattern;
        return !insns[idx].is_call && !insns[idx].is_jump_or_ret && p.IsSet() &&
               p.SetDest().IsHardReg() && p.SetDest().RegNo() >= 1 && p.SetDest().RegNo() < 32 &&
               p.SetSrc().IsHardReg() && p.SetSrc().RegNo() >= 1 && p.SetSrc().RegNo() < 32;
      };
      auto gpr_indep_of = [&](size_t gpr_idx, size_t a_idx, size_t b_idx) {
        const int gd = insns[gpr_idx].parsed.pattern.SetDest().RegNo();
        const int gs = insns[gpr_idx].parsed.pattern.SetSrc().RegNo();
        return !insns[a_idx].read_regs.Test(gd) && !insns[a_idx].write_regs.Test(gd) &&
               !insns[a_idx].write_regs.Test(gs) && !insns[b_idx].read_regs.Test(gd) &&
               !insns[b_idx].write_regs.Test(gd) && !insns[b_idx].write_regs.Test(gs);
      };
      const RtlExpr& p_u = insns[u].parsed.pattern;
      const RtlExpr& p_prev = insns[u - 1].parsed.pattern;
      const bool order_move_then_xfer =
          is_fp_const_load(p_u) &&
          mm.ResultReadyCost(insns[u].parsed, sched_model::Phase::kSched2) > 1 &&
          is_fp_arith_using(u + 1, p_u.SetDest().RegNo()) && is_gpr_reg_move(u - 1) &&
          gpr_indep_of(u - 1, u, u + 1);
      const bool order_xfer_then_move =
          is_fp_const_load(p_prev) &&
          mm.ResultReadyCost(insns[u - 1].parsed, sched_model::Phase::kSched2) > 2 &&
          is_fp_arith_using(u + 1, p_prev.SetDest().RegNo()) && is_gpr_reg_move(u) &&
          gpr_indep_of(u, u - 1, u + 1);
      if (order_move_then_xfer || order_xfer_then_move) {
        insert_pos = u + 1;
        break;
      }
    }
  }
  return insert_pos;
}

// Helper 3 of `RestoreNoConflictExtendClobbersInBlock`: restores
// `alter_subreg`-collapsed `(subreg:SI (reg:DI dh) 1/0)` destinations
// (`final.c:1928-1946, 2095-2107`), `REG_NO_CONFLICT` (`optabs.c:2495-2502`,
// `local-alloc.c:1317-1352`), and `REG_DEAD` (`sched.c:2971`) notes in `blk`.
void ApplyExtendSubregAndNoConflictNotes(const RtlControlFlowGraph& cfg, bool gp64, bool fp64,
                                         bool runs_sched2, const NoConflictExtendMatch& match,
                                         size_t matched_insert_pos,
                                         std::vector<NoConflictBlockInsn>* insns_ptr,
                                         RtlBasicBlock* blk) {
  auto& insns = *insns_ptr;
  const int matched_dh = match.dh;
  const int src_reg = match.src_reg;
  const size_t i = match.lo_idx;
  const size_t matched_hi_idx = match.hi_idx;

  bool inter_src_read = false;
  bool dst_overlaps_src_with_prior_read = false;
  if (src_reg >= 0 && matched_dh >= 2 && matched_dh <= 24 && match.di_consumer_idx.has_value()) {
    const size_t first_ext = std::min(i, matched_hi_idx);
    const size_t second_ext = std::max(i, matched_hi_idx);
    for (size_t k = first_ext + 1; k < *match.di_consumer_idx; ++k) {
      if (k != second_ext && insns[k].read_regs.Test(src_reg)) {
        inter_src_read = true;
        break;
      }
    }
    if ((matched_dh == src_reg || matched_dh + 1 == src_reg) && matched_insert_pos > 0) {
      for (size_t k = 0; k < matched_insert_pos; ++k) {
        if (insns[k].read_regs.Test(src_reg)) {
          dst_overlaps_src_with_prior_read = true;
          break;
        }
      }
      const bool is_overlap_sign_extend_hi_after_lo =
          matched_hi_idx > i && insns[i].parsed.pattern.IsSet() &&
          insns[i].parsed.pattern.SetSrc().IsHardReg() &&
          insns[i].parsed.pattern.SetSrc().RegNo() == src_reg &&
          insns[matched_hi_idx].parsed.pattern.IsSet() &&
          insns[matched_hi_idx].parsed.pattern.SetSrc().op == RtlOp::kAshiftrt &&
          insns[matched_hi_idx].parsed.pattern.SetSrc().children.size() == 2 &&
          insns[matched_hi_idx].parsed.pattern.SetSrc().children[1].IsConstInt() &&
          insns[matched_hi_idx].parsed.pattern.SetSrc().children[1].int_val == 31;
      const bool is_overlap_subword_zext_hi_after_lo =
          matched_hi_idx > i && match.src_mode != RtlMachineMode::kSi &&
          insns[matched_hi_idx].parsed.pattern.IsSet() &&
          insns[matched_hi_idx].parsed.pattern.SetSrc().IsConstInt() &&
          insns[matched_hi_idx].parsed.pattern.SetSrc().int_val == 0;
      if (!dst_overlaps_src_with_prior_read &&
          (is_overlap_sign_extend_hi_after_lo || is_overlap_subword_zext_hi_after_lo)) {
        // `local-alloc.c:1317-1352, 1722-1838` (`combine_regs`): tying a dying
        // `SImode` input pseudo `r1` (`src_reg`) onto a `DImode` destination
        // `r0` (`matched_dh`) requires `r0` to be block-local.
        bool di_live_past_block_or_return = false;
        bool di_killed_in_block = false;
        bool di_killed_by_return_rmw = false;
        auto extract_single_set = [](const RtlExpr& pat) -> const RtlExpr* {
          if (pat.IsSet()) return &pat;
          if (!pat.IsParallel()) return nullptr;
          const RtlExpr* found = nullptr;
          for (const RtlExpr& ch : pat.children) {
            if (ch.IsSet()) {
              if (found != nullptr) return nullptr;
              found = &ch;
            }
          }
          return found;
        };
        const RtlExpr* prev_def_set = nullptr;
        for (size_t k = matched_insert_pos; k > 0; --k) {
          const auto& prev = insns[k - 1];
          if (!prev.write_regs.Test(src_reg)) {
            continue;
          }
          if (!prev.is_call) {
            prev_def_set = extract_single_set(prev.parsed.pattern);
          }
          break;
        }
        for (size_t m = matched_hi_idx + 1; m < insns.size(); ++m) {
          const RtlExpr& p = insns[m].parsed.pattern;
          if (p.op == RtlOp::kUse && !p.children.empty() && p.children[0].IsHardReg()) {
            const int ur = p.children[0].RegNo();
            if (ur == matched_dh || ur == matched_dh + 1) {
              di_live_past_block_or_return = true;
              break;
            }
          }
          if (insns[m].is_call && matched_dh < 16) {
            di_killed_in_block = true;
            break;
          }
          if (!insns[m].read_regs.Test(matched_dh) && !insns[m].read_regs.Test(matched_dh + 1) &&
              insns[m].write_regs.Test(matched_dh) && insns[m].write_regs.Test(matched_dh + 1)) {
            di_killed_in_block = true;
            break;
          }
          const RtlExpr* mset = extract_single_set(p);
          if (mset != nullptr && mset->SetDest().IsHardReg() &&
              mset->SetDest().mode == RtlMachineMode::kDi &&
              mset->SetDest().RegNo() == matched_dh && mset->SetDest().flags.integrated &&
              !mset->SetSrc().IsHardReg()) {
            di_killed_in_block = true;
            di_killed_by_return_rmw = true;
            break;
          }
          for (const RtlRegNote& rn : insns[m].parsed.reg_notes) {
            if (rn.kind == RtlMachineMode::kRegDead && rn.datum.IsHardReg() &&
                rn.datum.mode == RtlMachineMode::kDi && rn.datum.RegNo() == matched_dh) {
              di_killed_in_block = true;
              break;
            }
          }
          if (di_killed_in_block) {
            break;
          }
        }
        if (!di_live_past_block_or_return && !di_killed_in_block) {
          if (blk->successors.empty() && blk->addr_vec_targets.empty()) {
            if (matched_dh == 2) {
              di_live_past_block_or_return = true;
            }
          } else {
            const bool has_full_sideband_live_in =
                (cfg.sideband.basic_block_live_at_start.size() == cfg.rpo_blocks.size());
            std::optional<std::vector<MipsHardRegSet>> fallback_live_in;
            auto succ_uses_di = [&](size_t succ) -> bool {
              if (has_full_sideband_live_in) {
                if (const auto it =
                        cfg.sideband.basic_block_live_at_start.find(static_cast<int>(succ));
                    it != cfg.sideband.basic_block_live_at_start.end()) {
                  return it->second.contains(matched_dh) || it->second.contains(matched_dh + 1);
                }
              }
              if (!fallback_live_in.has_value()) {
                fallback_live_in = ComputeHardRegLiveIn(cfg, gp64, fp64);
              }
              return succ < fallback_live_in->size() &&
                     ((*fallback_live_in)[succ].Test(matched_dh) ||
                      (*fallback_live_in)[succ].Test(matched_dh + 1));
            };
            for (size_t succ : blk->successors) {
              if (succ_uses_di(succ)) {
                di_live_past_block_or_return = true;
                break;
              }
            }
            for (size_t succ : blk->addr_vec_targets) {
              if (di_live_past_block_or_return || succ_uses_di(succ)) {
                di_live_past_block_or_return = true;
                break;
              }
            }
          }
        }
        if (!di_live_past_block_or_return && prev_def_set != nullptr &&
            prev_def_set->SetDest().IsHardReg() && prev_def_set->SetDest().RegNo() == src_reg &&
            prev_def_set->SetDest().mode != RtlMachineMode::kDi &&
            !(di_killed_by_return_rmw && prev_def_set->SetSrc().IsHardReg())) {
          dst_overlaps_src_with_prior_read = true;
        }
      }
    }
  }

  bool src_defined_before_lo = false;
  bool src_read_after_lo = false;
  if (src_reg >= 0) {
    for (size_t k = 0; k < i; ++k) {
      if (insns[k].write_regs.Test(src_reg)) {
        src_defined_before_lo = true;
        break;
      }
    }
    if (matched_dh >= 2 && matched_dh <= 24 && matched_dh != src_reg && matched_dh + 1 != src_reg) {
      for (size_t k = i + 1; k < insns.size(); ++k) {
        if (k == matched_hi_idx) continue;
        if (insns[k].read_regs.Test(src_reg)) {
          src_read_after_lo = true;
          break;
        }
        if (insns[k].write_regs.Test(src_reg) || (insns[k].is_call && src_reg < 16)) {
          break;
        }
      }
    }
  }
  // `optabs.c:2485-2525`, `final.c:1928-1946`, `sched.c:1659-1792` (`sched_analyze_1`),
  // `local-alloc.c:810-846` (`optimize_reg_copy_1`): restore `(subreg:SI (reg:DI dh) 0/1)`
  // when `zero_extendsidi2` high-word zero clear was hoisted before `lo_idx` while `src_reg`
  // remains live past `lo_idx`, preventing invalid `optimize_reg_copy_1` note splicing.
  const bool hi_is_zero_fill = insns[matched_hi_idx].parsed.pattern.IsSet() &&
                               insns[matched_hi_idx].parsed.pattern.SetSrc().IsConstInt() &&
                               insns[matched_hi_idx].parsed.pattern.SetSrc().int_val == 0;
  const bool is_zero_extend_hi_after_lo =
      runs_sched2 && src_reg >= 0 && matched_dh != src_reg && matched_dh + 1 != src_reg &&
      hi_is_zero_fill && ((src_defined_before_lo && matched_hi_idx > i) || src_read_after_lo);
  // `optabs.c:2429-2526` + `reload1.c:1980-1988`: `MEM`-sourced
  // `zero_extendsidi2` wraps both subwords in `(subreg:SI (reg:DI dh) 1/0)`.
  const bool is_mem_zero_extend = src_reg < 0 && insns[matched_hi_idx].parsed.pattern.IsSet() &&
                                  insns[matched_hi_idx].parsed.pattern.SetSrc().IsConstInt() &&
                                  insns[matched_hi_idx].parsed.pattern.SetSrc().int_val == 0;
  const bool hi_is_sign_fill =
      match.hi_is_spilled_sign_fill ||
      (insns[matched_hi_idx].parsed.pattern.IsSet() &&
       insns[matched_hi_idx].parsed.pattern.SetSrc().op == RtlOp::kAshiftrt &&
       insns[matched_hi_idx].parsed.pattern.SetSrc().children.size() == 2 &&
       insns[matched_hi_idx].parsed.pattern.SetSrc().children[1].IsConstInt() &&
       insns[matched_hi_idx].parsed.pattern.SetSrc().children[1].int_val == 31);
  // `expr.c:936-985`, `emit-rtl.c:1040-1050` (`operand_subword`),
  // `optabs.c:2485-2526` (`emit_no_conflict_block`), `final.c:1928-1946`,
  // `local-alloc.c:966-1080` (`optimize_reg_copy_1`): restore
  // `(subreg:SI (reg:DI dh) 1/0)` on disjoint `extendsidi2` (whether `src_reg`
  // is defined in-block or live-in), `MEM`-sourced CSE'd `sign_extend`, and
  // narrowed shift `sign_extend` so `optimize_reg_copy_1` / `sched2` see exact
  // `emit_no_conflict_block` word writes.
  const bool is_sign_extend_hi_after_lo =
      src_reg >= 0 && matched_dh != src_reg && matched_dh + 1 != src_reg && matched_hi_idx > i &&
      insns[i].parsed.pattern.IsSet() && insns[i].parsed.pattern.SetSrc().IsHardReg() &&
      insns[i].parsed.pattern.SetSrc().RegNo() == src_reg && hi_is_sign_fill;
  const bool is_mem_sign_extend = src_reg < 0 && matched_hi_idx > i && hi_is_sign_fill;
  const bool is_narrow_shift_sign_extend =
      src_reg >= 0 && matched_dh != src_reg && matched_dh + 1 != src_reg && matched_hi_idx > i &&
      insns[i].parsed.pattern.IsSet() && insns[i].parsed.pattern.SetSrc().op == RtlOp::kAshiftrt &&
      hi_is_sign_fill;
  // Mirrors `optabs.c:2485-2510`: if either half already carries a
  // `(subreg:SI (reg:DI dh) 1/0)` destination (e.g. after Stage 1 restores a
  // delay-slot-stolen low half), wrap both halves consistently.
  const bool other_half_is_subreg =
      (insns[i].parsed.pattern.children[0].op == RtlOp::kSubreg) ||
      (insns[matched_hi_idx].parsed.pattern.children[0].op == RtlOp::kSubreg);
  const bool wrap_di_subregs = inter_src_read || dst_overlaps_src_with_prior_read ||
                               is_zero_extend_hi_after_lo || is_sign_extend_hi_after_lo ||
                               is_mem_zero_extend || is_mem_sign_extend ||
                               is_narrow_shift_sign_extend || other_half_is_subreg;
  auto append_note_if_missing = [&](size_t idx, RtlMachineMode kind, int regno) {
    RtlPatternAndNotes& pn = insns[idx].parsed;
    const bool exists =
        std::any_of(pn.reg_notes.begin(), pn.reg_notes.end(), [&](const RtlRegNote& n) {
          return n.kind == kind && n.datum.IsReg() && n.datum.RegNo() == regno;
        });
    if (!exists) {
      pn.reg_notes.push_back(RtlRegNote{.kind = kind,
                                        .list_op = RtlOp::kExprList,
                                        .datum = RtlExpr::MakeReg(match.src_mode, regno)});
    }
  };
  auto sync_insn = [&](size_t idx) {
    std::string updated = insns[idx].parsed.ToGccPrintRtlString();
    if (blk->rtl_insns.size() == blk->instructions.size()) {
      blk->rtl_insns[idx].canonical_pattern = updated;
    }
    blk->instructions[idx] = std::move(updated);
  };
  if ((matched_dh == 64 || wrap_di_subregs) &&
      insns[i].parsed.pattern.children[0].op == RtlOp::kReg) {
    insns[i].parsed.pattern.children[0] = RtlExpr::MakeSubreg(
        RtlMachineMode::kSi, RtlExpr::MakeReg(RtlMachineMode::kDi, matched_dh), 1);
    if (dst_overlaps_src_with_prior_read) {
      append_note_if_missing(i, RtlMachineMode::kRegNoConflict, src_reg);
    }
    sync_insn(i);
  }
  if (wrap_di_subregs && insns[matched_hi_idx].parsed.pattern.children[0].op == RtlOp::kReg) {
    insns[matched_hi_idx].parsed.pattern.children[0] = RtlExpr::MakeSubreg(
        RtlMachineMode::kSi, RtlExpr::MakeReg(RtlMachineMode::kDi, matched_dh), 0);
    if (dst_overlaps_src_with_prior_read) {
      append_note_if_missing(matched_hi_idx, RtlMachineMode::kRegNoConflict, src_reg);
    }
    sync_insn(matched_hi_idx);
  }
  if (dst_overlaps_src_with_prior_read) {
    const size_t last_ext =
        insns[matched_hi_idx].read_regs.Test(src_reg) ? std::max(i, matched_hi_idx) : i;
    // `sched.c:2971-3018` (`attach_deaths_insn`): `REG_DEAD` prepends ahead of
    // `REG_NO_CONFLICT`.
    RtlPatternAndNotes& last_pn = insns[last_ext].parsed;
    const bool has_dead =
        std::any_of(last_pn.reg_notes.begin(), last_pn.reg_notes.end(), [&](const RtlRegNote& n) {
          return n.kind == RtlMachineMode::kRegDead && n.datum.IsReg() &&
                 n.datum.RegNo() == src_reg;
        });
    if (!has_dead) {
      last_pn.reg_notes.insert(last_pn.reg_notes.begin(),
                               RtlRegNote{.kind = RtlMachineMode::kRegDead,
                                          .list_op = RtlOp::kExprList,
                                          .datum = RtlExpr::MakeReg(match.src_mode, src_reg)});
    }
    sync_insn(last_ext);
  }
  if (match.di_consumer_idx.has_value()) {
    RtlPatternAndNotes& cons_pn = insns[*match.di_consumer_idx].parsed;
    const RtlExpr* cons_set = nullptr;
    if (cons_pn.pattern.IsSet()) {
      cons_set = &cons_pn.pattern;
    } else if (cons_pn.pattern.IsParallel()) {
      for (const RtlExpr& elem : cons_pn.pattern.children) {
        if (elem.IsSet()) {
          cons_set = (cons_set == nullptr) ? &elem : nullptr;
          if (cons_set == nullptr) {
            break;
          }
        }
      }
    }
    const bool has_retval_or_dead =
        std::any_of(cons_pn.reg_notes.begin(), cons_pn.reg_notes.end(), [&](const RtlRegNote& n) {
          return n.kind == RtlMachineMode::kRegRetval ||
                 (n.kind == RtlMachineMode::kRegDead && n.datum.IsReg() &&
                  n.datum.RegNo() == matched_dh);
        });
    if (cons_set != nullptr && !has_retval_or_dead && cons_set->SetDest().IsHardReg() &&
        cons_set->SetDest().mode == RtlMachineMode::kDi &&
        cons_set->SetDest().RegNo() == matched_dh && !cons_set->SetDest().flags.integrated) {
      auto first_preorder_pos = [](const RtlExpr& root, int regno) {
        int idx = 0;
        int found = -1;
        root.Visit([&](const RtlExpr& n) {
          ++idx;
          if (found < 0 && n.IsReg() && !n.IsArgPointerReg() && n.RegNo() == regno) {
            found = idx;
          }
        });
        return (found < 0) ? idx : found;
      };
      const int my_ord = first_preorder_pos(cons_set->SetSrc(), matched_dh);
      auto ins_it = std::find_if(
          cons_pn.reg_notes.begin(), cons_pn.reg_notes.end(), [&](const RtlRegNote& ex) {
            if (ex.kind == RtlMachineMode::kRegEquiv) {
              return false;
            }
            if (ex.kind != RtlMachineMode::kRegDead || !ex.datum.IsReg() ||
                ex.datum.IsArgPointerReg()) {
              return true;
            }
            return first_preorder_pos(cons_set->SetSrc(), ex.datum.RegNo()) > my_ord;
          });
      cons_pn.reg_notes.insert(ins_it,
                               RtlRegNote{
                                   .kind = RtlMachineMode::kRegDead,
                                   .list_op = RtlOp::kExprList,
                                   .datum = RtlExpr::MakeReg(RtlMachineMode::kDi, matched_dh),
                               });
      sync_insn(*match.di_consumer_idx);
    }
  }
}

// Helper 4 of `RestoreNoConflictExtendClobbersInBlock`: splices sorted
// `(clobber (reg:DI dh)) (insn_list:REG_LIBCALL (nil))` markers
// (`optabs.c:2487-2523`, skipped in `final.c:1548-1550`) into `blk`.
void SpliceClobberInsnsIntoBlock(std::vector<std::pair<size_t, int>> insertions,
                                 RtlBasicBlock* blk) {
  if (insertions.empty()) {
    return;
  }
  std::sort(insertions.begin(), insertions.end());
  const bool had_synced_rtl = (blk->rtl_insns.size() == blk->instructions.size());
  std::vector<std::string> new_instructions;
  std::vector<RtlInsn> new_rtl_insns;
  new_instructions.reserve(blk->instructions.size() + insertions.size());
  if (had_synced_rtl) {
    new_rtl_insns.reserve(blk->rtl_insns.size() + insertions.size());
  }
  size_t ins_cursor = 0;
  for (size_t idx = 0; idx < blk->instructions.size(); ++idx) {
    while (ins_cursor < insertions.size() && insertions[ins_cursor].first == idx) {
      RtlPatternAndNotes clob_pn;
      clob_pn.pattern = RtlExpr::MakeClobber(
          RtlExpr::MakeReg(RtlMachineMode::kDi, insertions[ins_cursor].second));
      clob_pn.reg_notes.push_back(RtlRegNote{
          .kind = RtlMachineMode::kRegLibcall,
          .list_op = RtlOp::kInsnList,
          .datum = RtlExpr::MakeNil(),
      });
      std::string clob_str = clob_pn.ToGccPrintRtlString();
      if (had_synced_rtl) {
        RtlInsn clob_rinsn;
        clob_rinsn.canonical_pattern = clob_str;
        new_rtl_insns.push_back(std::move(clob_rinsn));
      }
      new_instructions.push_back(std::move(clob_str));
      ++ins_cursor;
    }
    new_instructions.push_back(std::move(blk->instructions[idx]));
    if (had_synced_rtl) {
      new_rtl_insns.push_back(std::move(blk->rtl_insns[idx]));
    }
  }
  blk->instructions = std::move(new_instructions);
  if (had_synced_rtl) {
    blk->rtl_insns = std::move(new_rtl_insns);
  } else {
    blk->SyncRtlInsnsFromInstructions();
  }
}

void RealignNoConflictClobbersInBlock(const RtlControlFlowGraph& cfg, size_t b, bool gp64,
                                      bool fp64, const sched_model::MachineModel& mm,
                                      const CompilationProfile* profile, RtlBasicBlock* blk) {
  if (blk->instructions.empty()) {
    return;
  }
  const sched_model::ParsedSchedRegion region =
      sched_model::ParseBlockForSchedModel(*blk, b, sched_model::Phase::kSched2);
  if (!region.valid || region.sched_block.empty() || region.has_mid_block_loop_barrier) {
    return;
  }
  std::vector<uint8_t> is_invisible_clobber(region.sched_block.size(), 0);
  bool any_in_sched = false;
  for (size_t s = 0; s < region.sched_block.size(); ++s) {
    const RtlPatternAndNotes& pn = region.sched_block[s].pn;
    if (pn.pattern.op == RtlOp::kSequence) {
      return;
    }
    const bool is_reg_libcall_clobber =
        pn.pattern.op == RtlOp::kClobber && pn.pattern.children.size() == 1 &&
        pn.pattern.children[0].IsHardReg() && pn.pattern.children[0].mode == RtlMachineMode::kDi &&
        std::any_of(pn.reg_notes.begin(), pn.reg_notes.end(),
                    [](const RtlRegNote& n) { return n.kind == RtlMachineMode::kRegLibcall; });
    // Mirrors `reload1.c:2928-2934`: synthetic post-`flow` SUBREG-of-MEM `USE`
    // markers emitted during reload carry no `REG_NOTES`, whereas pre-reload
    // `(use (mem ...))` insns carrying `REG_DEAD` notes are fixed in place
    // (`reorg.c:2917, 3026, 3191`).
    const bool is_mem_invisible = pn.pattern.children.size() == 1 &&
                                  pn.pattern.children[0].IsMem() &&
                                  (pn.pattern.op == RtlOp::kClobber ||
                                   (pn.pattern.op == RtlOp::kUse && pn.reg_notes.empty()));
    if (is_reg_libcall_clobber) {
      // Mirrors `optabs.c:2487-2523` + `reorg.c:3316-3388`: a `REG_LIBCALL`
      // `(clobber (reg:DI dh))` always precedes its `SUBREG` word writes in
      // `Im(F_sched2)`. If an uncovered, unconsumed eager-stolen `(set
      // (subreg:SI (reg:DI dh) 0/1) ...)` sits ahead of it, do not realign the
      // block's clobbers against the non-`sched2` order.
      const int dh = pn.pattern.children[0].RegNo();
      bool saw_unconsumed_subreg_write = false;
      bool covered_by_earlier_clobber = false;
      for (size_t prev = s; prev > 0; --prev) {
        const RtlExpr& ppat = region.sched_block[prev - 1].pn.pattern;
        if (ppat.op == RtlOp::kClobber && ppat.children.size() == 1 &&
            ppat.children[0].IsHardReg() && ppat.children[0].mode == RtlMachineMode::kDi &&
            ppat.children[0].RegNo() == dh) {
          covered_by_earlier_clobber = true;
          break;
        }
        if (ppat.IsSet() && ppat.SetDest().IsSubreg() &&
            ppat.SetDest().mode == RtlMachineMode::kSi && ppat.SetDest().children.size() == 1 &&
            ppat.SetDest().children[0].IsHardReg() &&
            ppat.SetDest().children[0].mode == RtlMachineMode::kDi &&
            ppat.SetDest().children[0].RegNo() == dh) {
          saw_unconsumed_subreg_write = true;
          continue;
        }
        if (!saw_unconsumed_subreg_write) {
          MipsHardRegSet pdefs, puses;
          CollectHardRegDefsAndUses(ppat, gp64, fp64, &pdefs, &puses);
          if (puses.Test(dh) || puses.Test(dh + 1) || pdefs.Test(dh) || pdefs.Test(dh + 1)) {
            break;
          }
        }
      }
      if (saw_unconsumed_subreg_write && !covered_by_earlier_clobber) {
        return;
      }
    }
    if (is_reg_libcall_clobber || is_mem_invisible) {
      is_invisible_clobber[s] = 1;
      any_in_sched = true;
    }
  }
  if (!any_in_sched) {
    return;
  }
  sched_model::RegFacts facts;
  if (profile != nullptr) {
    facts = sched_model::RegFacts::FromCfg(cfg, *profile, sched_model::Phase::kSched2);
  } else {
    facts.frame_pointer_needed = cfg.sideband.frame_pointer_needed;
    facts.max_reg_num = kMipsFirstPseudoRegister;
  }
  absl::btree_set<int> live_at_end;
  if (!blk->successors.empty() || !blk->addr_vec_targets.empty()) {
    std::optional<std::vector<MipsHardRegSet>> fallback_live_in;
    auto union_succ = [&](size_t succ) {
      if (const auto it = cfg.sideband.basic_block_live_at_start.find(static_cast<int>(succ));
          it != cfg.sideband.basic_block_live_at_start.end()) {
        live_at_end.insert(it->second.begin(), it->second.end());
        return;
      }
      if (!fallback_live_in.has_value()) fallback_live_in = ComputeHardRegLiveIn(cfg, gp64, fp64);
      for (int r = 0; succ < fallback_live_in->size() && r < kMipsFirstPseudoRegister; ++r) {
        if ((*fallback_live_in)[succ].Test(r)) live_at_end.insert(r);
      }
    };
    for (size_t succ : blk->successors) union_succ(succ);
    for (size_t succ : blk->addr_vec_targets) union_succ(succ);
  }
  const std::optional<std::vector<int>> perm =
      sched_model::detail::AlignInvisibleNoConflictClobbersForSched2(
          region.sched_block, is_invisible_clobber, facts, mm, live_at_end);
  if (!perm.has_value() || perm->size() != region.sched_orig_indices.size()) {
    return;
  }
  const bool had_synced_rtl = (blk->rtl_insns.size() == blk->instructions.size());
  const std::vector<std::string> orig_insns = blk->instructions;
  const std::vector<RtlInsn> orig_rtl = blk->rtl_insns;
  for (size_t s = 0; s < perm->size(); ++s) {
    const size_t dst_idx = region.sched_orig_indices[s];
    const size_t src_idx = region.sched_orig_indices[static_cast<size_t>((*perm)[s])];
    blk->instructions[dst_idx] = orig_insns[src_idx];
    if (had_synced_rtl) {
      blk->rtl_insns[dst_idx] = orig_rtl[src_idx];
    }
  }
  if (!had_synced_rtl) {
    blk->SyncRtlInsnsFromInstructions();
  }
}

void RestoreNoConflictExtendClobbersInBlock(
    const RtlControlFlowGraph& cfg, size_t b, bool gp64, bool fp64, bool runs_sched2,
    const sched_model::MachineModel& mm,
    std::optional<TailDelaySlotDiConsumerFn> tail_di_consumer_check, RtlBasicBlock* blk) {
  if (blk->instructions.size() < 2) {
    return;
  }
  std::vector<NoConflictBlockInsn> insns;
  insns.reserve(blk->instructions.size());
  for (size_t i = 0; i < blk->instructions.size(); ++i) {
    auto parsed = ParsePatternAndNotes(blk->instructions[i]);
    if (!parsed.ok()) {
      return;
    }
    std::optional<RtlInsn> orig;
    if (blk->rtl_insns.size() == blk->instructions.size()) {
      orig = blk->rtl_insns[i];
    }
    insns.push_back(BuildNoConflictBlockInsn(std::move(*parsed), gp64, fp64, orig));
  }

  std::vector<std::pair<size_t, int>> insertions;
  absl::btree_set<size_t> used_indices;
  for (size_t i = 0; i < insns.size(); ++i) {
    if (used_indices.contains(i)) {
      continue;
    }
    std::optional<NoConflictExtendMatch> match = FindNoConflictExtendMatch(
        cfg, b, insns, i, gp64, fp64, runs_sched2, used_indices, tail_di_consumer_check);
    if (!match.has_value()) {
      continue;
    }
    const size_t insert_pos = ComputeClobberInsertPos(insns, *match, runs_sched2, mm);
    ApplyExtendSubregAndNoConflictNotes(cfg, gp64, fp64, runs_sched2, *match, insert_pos, &insns,
                                        blk);
    used_indices.insert(match->lo_idx);
    used_indices.insert(match->hi_idx);
    insertions.push_back({insert_pos, match->dh});
  }
  SpliceClobberInsnsIntoBlock(std::move(insertions), blk);
}

// Restores `flow.c:1907, 2537-2550` and `sched.c:2855-2920` `REG_DEAD` /
// `REG_UNUSED` notes on the two cross-multiply instructions of a 32-bit
// `muldi3` sequence after wrapping their `SUBREG` operands.
void UpdateMuldi3CrossMulNotes(const RtlControlFlowGraph& cfg, const RtlBasicBlock& blk, bool fp64,
                               size_t first_mul, size_t last_mul, int a_hi, int a_lo, int b_hi,
                               int b_lo, bool wrap_a, bool wrap_b, bool runs_sched2,
                               std::vector<NoConflictBlockInsn>* insns_ptr) {
  auto& insns = *insns_ptr;
  bool stripped_first_a = false;
  bool stripped_first_b = false;

  // Drop premature single-word `REG_DEAD` on `first_mul` and restore canonical
  // forward `flow.c:1907` (`mark_set_regs`) `REG_UNUSED` scratch order.
  auto& first_notes = insns[first_mul].parsed.reg_notes;
  first_notes.erase(std::remove_if(first_notes.begin(), first_notes.end(),
                                   [&](const RtlRegNote& rn) {
                                     if (rn.kind != RtlMachineMode::kRegDead ||
                                         !rn.datum.IsHardReg() ||
                                         rn.datum.mode != RtlMachineMode::kSi) {
                                       return false;
                                     }
                                     const int nr = rn.datum.RegNo();
                                     if (wrap_a && (nr == a_hi || nr == a_lo)) {
                                       stripped_first_a = true;
                                       return true;
                                     }
                                     if (wrap_b && (nr == b_hi || nr == b_lo)) {
                                       stripped_first_b = true;
                                       return true;
                                     }
                                     return false;
                                   }),
                    first_notes.end());
  const RtlExpr& first_dst = insns[first_mul].parsed.pattern.children[0].SetDest();
  if ((stripped_first_a || stripped_first_b) && first_dst.IsHardReg() && !first_dst.flags.Any() &&
      first_dst.RegNo() >= 3 && first_dst.RegNo() <= 25) {
    std::vector<int> clobber_order;
    for (size_t ci = 1; ci < insns[first_mul].parsed.pattern.children.size(); ++ci) {
      const RtlExpr& ch = insns[first_mul].parsed.pattern.children[ci];
      if (ch.op == RtlOp::kClobber && ch.children.size() == 1 && ch.children[0].IsHardReg()) {
        clobber_order.push_back(ch.children[0].RegNo());
      }
    }
    if (clobber_order.size() >= 2) {
      std::vector<size_t> note_slots;
      std::vector<RtlRegNote> ordered_notes;
      for (size_t ni = 0; ni < first_notes.size(); ++ni) {
        if (first_notes[ni].kind == RtlMachineMode::kRegUnused &&
            first_notes[ni].datum.IsHardReg() &&
            std::find(clobber_order.begin(), clobber_order.end(), first_notes[ni].datum.RegNo()) !=
                clobber_order.end()) {
          note_slots.push_back(ni);
        }
      }
      if (note_slots.size() == clobber_order.size()) {
        for (int cr : clobber_order) {
          for (size_t ni : note_slots) {
            if (first_notes[ni].datum.RegNo() == cr) {
              ordered_notes.push_back(first_notes[ni]);
              break;
            }
          }
        }
        if (ordered_notes.size() == note_slots.size()) {
          for (size_t si = 0; si < note_slots.size(); ++si) {
            first_notes[note_slots[si]] = std::move(ordered_notes[si]);
          }
        }
      }
    }
  }

  auto has_intervening_reg_dead = [&](int target_reg) {
    for (size_t k = first_mul + 1; k < last_mul; ++k) {
      for (const RtlRegNote& krn : insns[k].parsed.reg_notes) {
        if (krn.kind == RtlMachineMode::kRegDead && krn.datum.IsHardReg() &&
            krn.datum.RegNo() == target_reg) {
          return true;
        }
      }
    }
    return false;
  };
  std::optional<std::vector<MipsHardRegSet>> fallback_live_in;
  auto other_word_dead_from_first_mul = [&](int other_w) -> bool {
    if (!insns[first_mul].read_regs.Test(other_w) || insns[first_mul].write_regs.Test(other_w) ||
        has_intervening_reg_dead(other_w) || insns[last_mul].read_regs.Test(other_w)) {
      return false;
    }
    for (size_t k = first_mul + 1; k < last_mul; ++k) {
      if (insns[k].read_regs.Test(other_w) || insns[k].write_regs.Test(other_w)) {
        return false;
      }
    }
    if (insns[last_mul].write_regs.Test(other_w)) {
      return true;
    }
    for (size_t k = last_mul + 1; k < insns.size(); ++k) {
      if (insns[k].read_regs.Test(other_w)) {
        return false;
      }
      const bool is_annulled_seq = insns[k].parsed.pattern.op == RtlOp::kSequence &&
                                   !insns[k].parsed.pattern.children.empty() &&
                                   insns[k].parsed.pattern.children[0].flags.unchanging;
      if (!is_annulled_seq && insns[k].write_regs.Test(other_w)) {
        return true;
      }
    }
    if (blk.successors.empty() && blk.addr_vec_targets.empty()) {
      return false;
    }
    auto live_in_succ = [&](size_t succ) -> bool {
      if (const auto it = cfg.sideband.basic_block_live_at_start.find(static_cast<int>(succ));
          it != cfg.sideband.basic_block_live_at_start.end()) {
        return it->second.contains(other_w);
      }
      if (!fallback_live_in.has_value()) {
        fallback_live_in = ComputeHardRegLiveIn(cfg, /*gp64=*/false, fp64);
      }
      return succ < fallback_live_in->size() && (*fallback_live_in)[succ].Test(other_w);
    };
    for (size_t succ : blk.successors) {
      if (live_in_succ(succ)) return false;
    }
    for (size_t succ : blk.addr_vec_targets) {
      if (live_in_succ(succ)) return false;
    }
    return true;
  };
  bool has_dead_a = false;
  bool has_dead_b = false;
  for (RtlRegNote& rn : insns[last_mul].parsed.reg_notes) {
    if (rn.kind != RtlMachineMode::kRegDead || !rn.datum.IsHardReg()) {
      continue;
    }
    const int nr = rn.datum.RegNo();
    if (nr == a_hi || nr == a_lo) {
      has_dead_a = true;
    }
    if (nr == b_hi || nr == b_lo) {
      has_dead_b = true;
    }
    if (rn.datum.mode != RtlMachineMode::kSi) {
      continue;
    }
    if (wrap_a && (nr == a_lo || nr == a_hi) &&
        (stripped_first_a || other_word_dead_from_first_mul((nr == a_lo) ? a_hi : a_lo) ||
         (insns[last_mul].write_regs.Test(a_hi) && !insns[last_mul].write_regs.Test(a_lo) &&
          (!runs_sched2 || !has_intervening_reg_dead(a_hi))))) {
      rn.datum = RtlExpr::MakeReg(RtlMachineMode::kDi, a_hi);
    } else if (wrap_b && (nr == b_lo || nr == b_hi) &&
               (stripped_first_b || other_word_dead_from_first_mul((nr == b_lo) ? b_hi : b_lo) ||
                (insns[last_mul].write_regs.Test(b_hi) && !insns[last_mul].write_regs.Test(b_lo) &&
                 (!runs_sched2 || !has_intervening_reg_dead(b_hi))))) {
      rn.datum = RtlExpr::MakeReg(RtlMachineMode::kDi, b_hi);
    }
  }
  // Per `flow.c:2510-2534` and `sched.c:2872-2956, 3764`: pre-reload `flow` /
  // `sched1` attach `(REG_DEAD (reg:DI x_hi))` to `last_mul` when the other
  // word died at `first_mul` and the `SET_DEST` pseudo merely shares `x`'s
  // read word post-reload (`reload1.c` / `sched2` preserve that `REG_DEAD` note
  // verbatim, whereas post-reload hard-reg liveness suppressed the `SI` note
  // because `last_mul` overwrites that word).
  const RtlExpr& last_mult = insns[last_mul].parsed.pattern.children[0].children[1];
  auto match_word_reg = [](const RtlExpr& e) -> int {
    if (e.IsHardReg() && e.mode == RtlMachineMode::kSi) return e.RegNo();
    if (e.op == RtlOp::kSubreg && e.mode == RtlMachineMode::kSi && e.children.size() == 1 &&
        e.children[0].IsHardReg() && e.children[0].mode == RtlMachineMode::kDi &&
        (e.int_val == 0 || e.int_val == 1)) {
      return e.children[0].RegNo() + static_cast<int>(e.int_val);
    }
    return -1;
  };
  const int op0_word = match_word_reg(last_mult.children[0]);
  const int op1_word = match_word_reg(last_mult.children[1]);
  auto restore_overwritten_di_dead = [&](bool wrap_x, bool stripped_first_x, bool has_dead_x,
                                         int x_hi, int x_lo) {
    if (!wrap_x || has_dead_x) return;
    const bool is_op0 = (op0_word == x_hi || op0_word == x_lo);
    const bool is_op1 = (op1_word == x_hi || op1_word == x_lo);
    if (!is_op0 && !is_op1) return;
    const int last_word = is_op0 ? op0_word : op1_word;
    const int other_word = (last_word == x_hi) ? x_lo : x_hi;
    if (!(stripped_first_x || other_word_dead_from_first_mul(other_word))) return;
    if (!insns[last_mul].write_regs.Test(last_word) ||
        insns[last_mul].write_regs.Test(other_word) ||
        (runs_sched2 && has_intervening_reg_dead(last_word))) {
      return;
    }
    auto& last_notes = insns[last_mul].parsed.reg_notes;
    auto ins_it = std::find_if(last_notes.begin(), last_notes.end(), [&](const RtlRegNote& n) {
      return is_op0 ? (n.kind == RtlMachineMode::kRegDead || n.kind == RtlMachineMode::kRegUnused)
                    : (n.kind != RtlMachineMode::kRegDead);
    });
    last_notes.insert(ins_it, RtlRegNote{
                                  .kind = RtlMachineMode::kRegDead,
                                  .list_op = RtlOp::kExprList,
                                  .datum = RtlExpr::MakeReg(RtlMachineMode::kDi, x_hi),
                              });
  };
  restore_overwritten_di_dead(wrap_a, stripped_first_a, has_dead_a, a_hi, a_lo);
  restore_overwritten_di_dead(wrap_b, stripped_first_b, has_dead_b, b_hi, b_lo);
}

// Returns true if the reaching intra-block definition of `(dh_p, dl_p)` before
// `idx` is a full `(reg:DI dh_p)` set without intervening overwrite of either
// word (`final.c:1928-1946` `alter_subreg`, `optabs.c:1030-1154`).
bool PairDefinedAsDiBefore(absl::Span<const NoConflictBlockInsn> insns, size_t idx, int dh_p,
                           int dl_p) {
  for (size_t rev = idx; rev > 0; --rev) {
    const size_t k = rev - 1;
    if (insns[k].is_call || insns[k].is_jump_or_ret) {
      return false;
    }
    if (!insns[k].write_regs.Test(dh_p) && !insns[k].write_regs.Test(dl_p)) {
      continue;
    }
    auto set_writes_full_di = [&](const RtlExpr& e) {
      return e.IsSet() && e.SetDest().IsHardReg() && e.SetDest().mode == RtlMachineMode::kDi &&
             e.SetDest().RegNo() == dh_p;
    };
    const RtlExpr& p = insns[k].parsed.pattern;
    if (set_writes_full_di(p)) {
      return true;
    }
    if (p.op == RtlOp::kParallel) {
      for (const RtlExpr& elem : p.children) {
        if (set_writes_full_di(elem)) {
          return true;
        }
      }
    }
    if (p.IsSet() && p.SetDest().IsSubreg() && p.SetDest().mode == RtlMachineMode::kSi &&
        p.SetDest().children.size() == 1 && p.SetDest().children[0].IsHardReg() &&
        p.SetDest().children[0].mode == RtlMachineMode::kDi &&
        p.SetDest().children[0].RegNo() == dh_p) {
      continue;
    }
    return false;
  }
  return false;
}

// Per `optabs.c:expand_binop` (`muldi3`), `final.c:1928-1946, 2095-2107`
// (`alter_subreg`), `config/mips/mips.md:860-878` (`mulsi3_r4000`), and
// `sched.c:1797-2005` (`sched_analyze_2`): restores `alter_subreg`-collapsed
// `(subreg:SI (reg:DI A/B) 0/1)` operands on 32-bit `muldi3` 3-multiply
// sequences.
void RestoreMuldi3SubregOperandsInBlock(const RtlControlFlowGraph& cfg, bool gp64, bool fp64,
                                        bool runs_sched2, const sched_model::MachineModel& mm,
                                        RtlBasicBlock* blk) {
  if (gp64 || blk->instructions.size() < 3) {
    return;
  }
  const size_t n = blk->instructions.size();
  std::vector<NoConflictBlockInsn> insns;
  insns.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    auto parsed = ParsePatternAndNotes(blk->instructions[i]);
    if (!parsed.ok()) {
      return;
    }
    std::optional<RtlInsn> orig;
    if (blk->rtl_insns.size() == n) {
      orig = blk->rtl_insns[i];
    }
    insns.push_back(BuildNoConflictBlockInsn(std::move(*parsed), gp64, fp64, orig));
  }

  auto extract_si_hard_word = [](const RtlExpr& e) -> int {
    if (e.IsHardReg() && e.mode == RtlMachineMode::kSi && !e.flags.volatil) {
      return e.RegNo();
    }
    if (e.op == RtlOp::kSubreg && e.mode == RtlMachineMode::kSi && e.children.size() == 1 &&
        e.children[0].IsHardReg() && e.children[0].mode == RtlMachineMode::kDi &&
        (e.int_val == 0 || e.int_val == 1)) {
      return e.children[0].RegNo() + static_cast<int>(e.int_val);
    }
    return -1;
  };
  auto match_umulsidi3 = [&](const RtlExpr& pat, int* r0, int* r1) -> bool {
    if (pat.op != RtlOp::kParallel || pat.children.empty() || !pat.children[0].IsSet()) {
      return false;
    }
    const RtlExpr& s = pat.children[0];
    if (!s.SetDest().IsHardReg() || s.SetDest().mode != RtlMachineMode::kDi ||
        s.SetDest().RegNo() != 64 || s.SetSrc().op != RtlOp::kMult ||
        s.SetSrc().mode != RtlMachineMode::kDi || s.SetSrc().children.size() != 2) {
      return false;
    }
    const RtlExpr& c0 = s.SetSrc().children[0];
    const RtlExpr& c1 = s.SetSrc().children[1];
    if (c0.op != RtlOp::kZeroExtend || c0.children.size() != 1 || c1.op != RtlOp::kZeroExtend ||
        c1.children.size() != 1) {
      return false;
    }
    const int w0 = extract_si_hard_word(c0.children[0]);
    const int w1 = extract_si_hard_word(c1.children[0]);
    if (w0 < 0 || w1 < 0) {
      return false;
    }
    *r0 = w0;
    *r1 = w1;
    return true;
  };
  auto match_mulsi3 = [&](const RtlExpr& pat, int* r0, int* r1) -> bool {
    if (pat.op != RtlOp::kParallel || pat.children.empty() || !pat.children[0].IsSet()) {
      return false;
    }
    const RtlExpr& s = pat.children[0];
    if (!s.SetDest().IsHardReg() || s.SetDest().mode != RtlMachineMode::kSi ||
        (s.SetDest().RegNo() != 65 && (s.SetDest().RegNo() < 2 || s.SetDest().RegNo() > 25)) ||
        s.SetSrc().op != RtlOp::kMult || s.SetSrc().mode != RtlMachineMode::kSi ||
        s.SetSrc().children.size() != 2) {
      return false;
    }
    const int w0 = extract_si_hard_word(s.SetSrc().children[0]);
    const int w1 = extract_si_hard_word(s.SetSrc().children[1]);
    if (w0 < 0 || w1 < 0) {
      return false;
    }
    *r0 = w0;
    *r1 = w1;
    return true;
  };

  bool any_changed = false;
  for (size_t i = 0; i < n; ++i) {
    int a_lo = -1;
    int b_lo = -1;
    if (!match_umulsidi3(insns[i].parsed.pattern, &a_lo, &b_lo)) {
      continue;
    }
    if (a_lo < 3 || a_lo > 25 || (a_lo % 2) != 1 || b_lo < 3 || b_lo > 25 || (b_lo % 2) != 1 ||
        a_lo == b_lo) {
      continue;
    }
    const int a_hi = a_lo - 1;
    const int b_hi = b_lo - 1;
    std::optional<size_t> cross_ab;
    std::optional<size_t> cross_ba;
    for (size_t k = i + 1; k < n; ++k) {
      if (insns[k].is_call || insns[k].is_jump_or_ret) {
        break;
      }
      int m0 = -1;
      int m1 = -1;
      if (match_mulsi3(insns[k].parsed.pattern, &m0, &m1)) {
        if (!cross_ab.has_value() && ((m0 == a_lo && m1 == b_hi) || (m0 == b_hi && m1 == a_lo))) {
          cross_ab = k;
        } else if (!cross_ba.has_value() &&
                   ((m0 == b_lo && m1 == a_hi) || (m0 == a_hi && m1 == b_lo))) {
          cross_ba = k;
        }
        if (cross_ab.has_value() && cross_ba.has_value()) {
          break;
        }
      }
      if (insns[k].write_regs.Test(a_hi) || insns[k].write_regs.Test(a_lo) ||
          insns[k].write_regs.Test(b_hi) || insns[k].write_regs.Test(b_lo)) {
        break;
      }
    }
    if (!cross_ab.has_value() || !cross_ba.has_value()) {
      continue;
    }
    const size_t last_mul = std::max(*cross_ab, *cross_ba);
    bool wrap_a = false;
    bool wrap_b = false;
    if ((insns[last_mul].write_regs.Test(a_hi) && !insns[last_mul].write_regs.Test(a_lo)) ||
        (insns[last_mul].write_regs.Test(b_hi) && !insns[last_mul].write_regs.Test(b_lo))) {
      wrap_a = true;
      wrap_b = true;
    }
    // `config/mips/mips.md:169-183, 835-855` + `sched.c:1382`: `-mips1`
    // `mulsi3_internal` writes `lo` (`reg 65`) followed by `mflo` overwriting
    // `a_hi` or `b_hi` (and under `sched2`, independent subword overwrites can
    // also interleave inside the `imul` result-ready latency shadow).
    const size_t scan_limit =
        runs_sched2 ? std::min(n, last_mul + 1 +
                                      static_cast<size_t>(std::max(
                                          1, mm.ResultReadyCost(insns[last_mul].parsed,
                                                                sched_model::Phase::kSched2))))
                    : std::min(n, last_mul + 2);
    for (size_t k = last_mul + 1; k < scan_limit; ++k) {
      if (insns[k].is_call || insns[k].is_jump_or_ret) break;
      const bool reads_lo = insns[k].read_regs.Test(65);
      const bool wa = insns[k].write_regs.Test(a_hi) && !insns[k].write_regs.Test(a_lo);
      const bool wb = insns[k].write_regs.Test(b_hi) && !insns[k].write_regs.Test(b_lo);
      if (wa && (runs_sched2 || reads_lo)) wrap_a = true;
      if (wb && (runs_sched2 || reads_lo)) wrap_b = true;
      if (reads_lo) {
        if (wa) wrap_b = true;
        if (wb) wrap_a = true;
        break;
      }
    }
    auto pair_defined_by_extend_before_i = [&](int dh_p, int dl_p) -> bool {
      std::optional<size_t> hi_def;
      std::optional<size_t> lo_def;
      for (size_t rev = i; rev > 0; --rev) {
        const size_t k = rev - 1;
        if (insns[k].is_call || insns[k].is_jump_or_ret) {
          break;
        }
        if (!hi_def.has_value() && insns[k].write_regs.Test(dh_p)) {
          if (insns[k].write_regs.Test(dl_p)) {
            return false;
          }
          hi_def = k;
        }
        if (!lo_def.has_value() && insns[k].write_regs.Test(dl_p)) {
          if (insns[k].write_regs.Test(dh_p)) {
            return false;
          }
          lo_def = k;
        }
        if (hi_def.has_value() && lo_def.has_value()) {
          break;
        }
      }
      if (!hi_def.has_value() || !lo_def.has_value()) {
        return false;
      }
      const RtlExpr& p_lo = insns[*lo_def].parsed.pattern;
      const RtlExpr& p_hi = insns[*hi_def].parsed.pattern;
      if (!p_lo.IsSet() || !p_hi.IsSet() || !MatchGp32WordDest(p_lo.SetDest(), dl_p) ||
          !MatchGp32WordDest(p_hi.SetDest(), dh_p)) {
        return false;
      }
      int ext_src = -1;
      bool lo_is_reg_copy = false;
      const RtlExpr& lo_src = p_lo.SetSrc();
      if (lo_src.IsHardReg() && lo_src.mode == RtlMachineMode::kSi) {
        ext_src = lo_src.RegNo();
        lo_is_reg_copy = true;
      } else if (lo_src.op == RtlOp::kAshiftrt && lo_src.mode == RtlMachineMode::kSi &&
                 lo_src.children.size() == 2 && lo_src.children[0].IsHardReg() &&
                 lo_src.children[0].mode == RtlMachineMode::kSi &&
                 lo_src.children[1].IsConstInt() &&
                 (lo_src.children[1].int_val == 16 || lo_src.children[1].int_val == 24)) {
        ext_src = lo_src.children[0].RegNo();
      }
      if (ext_src < 1 || ext_src > 25 || ext_src == dl_p) {
        return false;
      }
      const RtlExpr& hi_src = p_hi.SetSrc();
      if (hi_src.IsConstInt() && hi_src.int_val == 0) {
        return true;
      }
      if (lo_is_reg_copy) {
        if (const auto sp_off =
                ExtractNoConflictSpSiMemOffset(hi_src, cfg.sideband.frame_pointer_needed ? 30 : 29);
            sp_off.has_value() && IsSpilledSignFillStackSlot(cfg, *sp_off)) {
          return true;
        }
      }
      if (hi_src.op != RtlOp::kAshiftrt || hi_src.mode != RtlMachineMode::kSi ||
          hi_src.children.size() != 2 || !hi_src.children[0].IsHardReg() ||
          hi_src.children[0].mode != RtlMachineMode::kSi || !hi_src.children[1].IsConstInt() ||
          hi_src.children[1].int_val != 31) {
        return false;
      }
      const int hi_src_reg = hi_src.children[0].RegNo();
      if (*lo_def < *hi_def && hi_src_reg == dl_p) {
        return true;
      }
      if (hi_src_reg != ext_src) {
        return false;
      }
      const size_t first_def = std::min(*lo_def, *hi_def);
      const size_t second_def = std::max(*lo_def, *hi_def);
      for (size_t m = first_def + 1; m < second_def; ++m) {
        if (insns[m].write_regs.Test(ext_src)) {
          return false;
        }
      }
      return true;
    };
    if (!wrap_a && (pair_defined_by_extend_before_i(a_hi, a_lo) ||
                    PairDefinedAsDiBefore(insns, i, a_hi, a_lo))) {
      wrap_a = true;
    }
    if (!wrap_b && (pair_defined_by_extend_before_i(b_hi, b_lo) ||
                    PairDefinedAsDiBefore(insns, i, b_hi, b_lo))) {
      wrap_b = true;
    }
    if (!wrap_a && !wrap_b) {
      continue;
    }
    auto wrap_operand = [&](RtlExpr* expr) {
      if (!expr->IsHardReg() || expr->mode != RtlMachineMode::kSi) {
        return;
      }
      const int r = expr->RegNo();
      if (wrap_a && r == a_hi) {
        *expr = RtlExpr::MakeSubreg(RtlMachineMode::kSi,
                                    RtlExpr::MakeReg(RtlMachineMode::kDi, a_hi), 0);
      } else if (wrap_a && r == a_lo) {
        *expr = RtlExpr::MakeSubreg(RtlMachineMode::kSi,
                                    RtlExpr::MakeReg(RtlMachineMode::kDi, a_hi), 1);
      } else if (wrap_b && r == b_hi) {
        *expr = RtlExpr::MakeSubreg(RtlMachineMode::kSi,
                                    RtlExpr::MakeReg(RtlMachineMode::kDi, b_hi), 0);
      } else if (wrap_b && r == b_lo) {
        *expr = RtlExpr::MakeSubreg(RtlMachineMode::kSi,
                                    RtlExpr::MakeReg(RtlMachineMode::kDi, b_hi), 1);
      }
    };
    auto update_insn = [&](size_t idx) {
      std::string updated = insns[idx].parsed.ToGccPrintRtlString();
      if (updated == blk->instructions[idx]) {
        return;
      }
      if (blk->rtl_insns.size() == blk->instructions.size()) {
        blk->rtl_insns[idx].canonical_pattern = updated;
      }
      blk->instructions[idx] = std::move(updated);
      any_changed = true;
    };

    RtlExpr& mult0 = insns[i].parsed.pattern.children[0].children[1];
    wrap_operand(&mult0.children[0].children[0]);
    wrap_operand(&mult0.children[1].children[0]);
    update_insn(i);

    const size_t first_mul = (*cross_ab == last_mul) ? *cross_ba : *cross_ab;
    for (size_t idx : {first_mul, last_mul}) {
      RtlExpr& multk = insns[idx].parsed.pattern.children[0].children[1];
      wrap_operand(&multk.children[0]);
      wrap_operand(&multk.children[1]);
    }
    UpdateMuldi3CrossMulNotes(cfg, *blk, fp64, first_mul, last_mul, a_hi, a_lo, b_hi, b_lo, wrap_a,
                              wrap_b, runs_sched2, &insns);
    update_insn(first_mul);
    update_insn(last_mul);
  }
  if (any_changed && blk->rtl_insns.size() != blk->instructions.size()) {
    blk->SyncRtlInsnsFromInstructions();
  }
}

// Per `optabs.c:746-855` (`expand_binop` double-word constant rotate),
// `optabs.c:2485-2526` (`emit_no_conflict_block`), and `final.c:1928-1946`
// (`alter_subreg`): restores `(clobber (reg:DI dh)) (insn_list:REG_LIBCALL
// (nil))` and big-endian `(subreg:SI (reg:DI dh/sh) 0/1)` operands on `!gp64`
// 6-insn `rotldi3` / `rotrdi3` sequences.
void RestoreNoConflictDiRotateClobbersInBlock(
    const RtlControlFlowGraph& cfg, size_t b, bool gp64, bool fp64, bool runs_sched2,
    std::optional<TailDelaySlotDiConsumerFn> tail_di_consumer_check, RtlBasicBlock* blk) {
  const size_t n = blk->instructions.size();
  if (gp64 || n < 6) return;
  std::vector<NoConflictBlockInsn> insns;
  insns.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    auto parsed = ParsePatternAndNotes(blk->instructions[i]);
    if (!parsed.ok()) return;
    std::optional<RtlInsn> orig =
        (blk->rtl_insns.size() == n) ? std::optional<RtlInsn>(blk->rtl_insns[i]) : std::nullopt;
    insns.push_back(BuildNoConflictBlockInsn(std::move(*parsed), gp64, fp64, orig));
  }
  auto extract_word = [](const RtlExpr& e, int* out_reg) -> bool {
    if (IsPlainSiGpr(e, out_reg) && !e.flags.volatil) return true;
    if (e.IsSubreg() && e.mode == RtlMachineMode::kSi && e.children.size() == 1 &&
        (e.int_val == 0 || e.int_val == 1) && e.children[0].IsHardReg() &&
        e.children[0].mode == RtlMachineMode::kDi && IsValidGp32DiPair(e.children[0].RegNo())) {
      *out_reg = e.children[0].RegNo() + static_cast<int>(e.int_val);
      return true;
    }
    return false;
  };
  auto match_shift = [&](size_t idx, RtlOp op, int64_t amt, int* dst, int* src) -> bool {
    const RtlExpr& p = insns[idx].parsed.pattern;
    return !insns[idx].is_call && !insns[idx].is_jump_or_ret && p.IsSet() &&
           extract_word(p.SetDest(), dst) && p.SetSrc().op == op &&
           p.SetSrc().children.size() == 2 && extract_word(p.SetSrc().children[0], src) &&
           p.SetSrc().children[1].IsConstInt() && p.SetSrc().children[1].int_val == amt;
  };
  std::vector<uint8_t> used(n, 0);
  auto find_lane = [&](size_t sh_idx, int d_w, int s_oth, RtlOp opp_op, int64_t k_opp,
                       size_t* out_opp, size_t* out_or) -> bool {
    for (size_t k = sh_idx + 1; k < n; ++k) {
      if (used[k] || insns[k].is_call || insns[k].is_jump_or_ret) return false;
      const RtlExpr& pk = insns[k].parsed.pattern;
      int od = -1, oa = -1, ob = -1;
      if (pk.IsSet() && extract_word(pk.SetDest(), &od) && od == d_w &&
          pk.SetSrc().op == RtlOp::kIor && pk.SetSrc().children.size() == 2 &&
          extract_word(pk.SetSrc().children[0], &oa) &&
          extract_word(pk.SetSrc().children[1], &ob) && (oa == d_w || ob == d_w)) {
        const int tmp = (oa == d_w) ? ob : oa;
        if (tmp == d_w) return false;
        for (size_t rev = k; rev > 0; --rev) {
          const size_t u = rev - 1;
          if (insns[u].is_call || insns[u].is_jump_or_ret) break;
          int ud = -1, us = -1;
          if (!used[u] && match_shift(u, opp_op, k_opp, &ud, &us) && ud == tmp && us == s_oth) {
            *out_opp = u;
            *out_or = k;
            return true;
          }
          if (insns[u].write_regs.Test(tmp) || insns[u].write_regs.Test(s_oth)) break;
        }
        return false;
      }
      if (insns[k].write_regs.Test(d_w) || insns[k].read_regs.Test(d_w)) return false;
    }
    return false;
  };
  auto wrap_reg = [](RtlExpr* expr, int pair_hi) {
    if (expr->IsHardReg() && expr->mode == RtlMachineMode::kSi &&
        (expr->RegNo() == pair_hi || expr->RegNo() == pair_hi + 1)) {
      *expr =
          RtlExpr::MakeSubreg(RtlMachineMode::kSi, RtlExpr::MakeReg(RtlMachineMode::kDi, pair_hi),
                              expr->RegNo() - pair_hi);
    }
  };
  auto wrap_exact_word = [](RtlExpr* expr, int exact_reg, int pair_hi) {
    if (expr->IsHardReg() && expr->mode == RtlMachineMode::kSi && expr->RegNo() == exact_reg) {
      *expr = RtlExpr::MakeSubreg(
          RtlMachineMode::kSi, RtlExpr::MakeReg(RtlMachineMode::kDi, pair_hi), exact_reg - pair_hi);
    }
  };
  auto sync_idx = [&](size_t idx) {
    std::string updated = insns[idx].parsed.ToGccPrintRtlString();
    if (blk->rtl_insns.size() == blk->instructions.size()) {
      blk->rtl_insns[idx].canonical_pattern = updated;
    }
    blk->instructions[idx] = std::move(updated);
  };

  std::vector<std::pair<size_t, int>> insertions;
  for (size_t i = 0; i < n; ++i) {
    if (used[i] || insns[i].is_call || insns[i].is_jump_or_ret) continue;
    const RtlExpr& p0 = insns[i].parsed.pattern;
    if (!p0.IsSet() || (p0.SetSrc().op != RtlOp::kAshift && p0.SetSrc().op != RtlOp::kLshiftrt) ||
        p0.SetSrc().children.size() != 2 || !p0.SetSrc().children[1].IsConstInt()) {
      continue;
    }
    const RtlOp op_a = p0.SetSrc().op;
    const RtlOp op_b = (op_a == RtlOp::kAshift) ? RtlOp::kLshiftrt : RtlOp::kAshift;
    const int64_t k = p0.SetSrc().children[1].int_val;
    int d0 = -1, s0 = -1;
    if (k < 1 || k > 31 || !extract_word(p0.SetDest(), &d0) ||
        !extract_word(p0.SetSrc().children[0], &s0)) {
      continue;
    }
    const int dh = d0 & ~1, sh = s0 & ~1, w0 = d0 & 1, w1 = 1 - w0;
    size_t opp0 = 0, or0 = 0, opp1 = 0, or1 = 0;
    if (!IsValidGp32DiPair(dh) || !IsValidGp32DiPair(sh) || dh == sh || (s0 & 1) != w0 ||
        !find_lane(i, dh + w0, sh + w1, op_b, 32 - k, &opp0, &or0)) {
      continue;
    }
    std::optional<size_t> sh1_opt;
    for (size_t j = i + 1; j < n; ++j) {
      if (used[j] || insns[j].is_call || insns[j].is_jump_or_ret) break;
      int d1 = -1, s1 = -1;
      if (match_shift(j, op_a, k, &d1, &s1) && d1 == dh + w1 && s1 == sh + w1 &&
          find_lane(j, dh + w1, sh + w0, op_b, 32 - k, &opp1, &or1)) {
        sh1_opt = j;
        break;
      }
      if (insns[j].write_regs.Test(dh + w1) || insns[j].read_regs.Test(dh + w1) ||
          insns[j].write_regs.Test(sh) || insns[j].write_regs.Test(sh + 1)) {
        break;
      }
    }
    if (!sh1_opt.has_value()) continue;
    const size_t sh1 = *sh1_opt;
    const size_t last_or = std::max(or0, or1);
    bool di_consumed = false;
    for (size_t m = last_or + 1; m < n; ++m) {
      if (ExprReadsExplicitDiReg(insns[m].parsed.pattern, dh)) {
        di_consumed = true;
        break;
      }
      if (insns[m].write_regs.Test(dh) || insns[m].write_regs.Test(dh + 1) || insns[m].is_call) {
        break;
      }
    }
    if (!di_consumed && tail_di_consumer_check.has_value()) {
      std::vector<RtlPatternAndNotes> tail_insns;
      for (size_t m = last_or + 1; m < n; ++m) tail_insns.push_back(insns[m].parsed);
      di_consumed = (*tail_di_consumer_check)(cfg, b, tail_insns, dh, gp64, fp64);
    }
    if (!di_consumed) continue;
    bool already_has_clobber = false;
    for (size_t rev = i; rev > 0; --rev) {
      const auto& prev = insns[rev - 1];
      if (prev.parsed.pattern.op == RtlOp::kClobber && prev.parsed.pattern.children.size() == 1 &&
          prev.parsed.pattern.children[0].IsHardReg() &&
          prev.parsed.pattern.children[0].mode == RtlMachineMode::kDi &&
          prev.parsed.pattern.children[0].RegNo() == dh) {
        already_has_clobber = true;
        break;
      }
      if (prev.write_regs.Test(dh) || prev.write_regs.Test(dh + 1) || prev.read_regs.Test(dh) ||
          prev.read_regs.Test(dh + 1) || (prev.is_call && (dh < 16 || dh > 22))) {
        break;
      }
    }
    if (already_has_clobber) continue;
    for (size_t idx : {i, sh1}) {
      wrap_reg(&insns[idx].parsed.pattern.children[0], dh);
      wrap_reg(&insns[idx].parsed.pattern.children[1].children[0], sh);
      sync_idx(idx);
    }
    for (size_t idx : {opp0, opp1}) {
      wrap_reg(&insns[idx].parsed.pattern.children[1].children[0], sh);
      sync_idx(idx);
    }
    for (const auto& pair :
         std::array<std::pair<size_t, int>, 2>{{{or0, dh + w0}, {or1, dh + w1}}}) {
      const size_t idx = pair.first;
      const int d_w = pair.second;
      RtlExpr& pat = insns[idx].parsed.pattern;
      wrap_exact_word(&pat.children[0], d_w, dh);
      wrap_exact_word(&pat.children[1].children[0], d_w, dh);
      wrap_exact_word(&pat.children[1].children[1], d_w, dh);
      auto& notes = insns[idx].parsed.reg_notes;
      notes.erase(std::remove_if(notes.begin(), notes.end(),
                                 [d_w](const RtlRegNote& rn) {
                                   return rn.kind == RtlMachineMode::kRegDead &&
                                          rn.datum.IsHardReg() &&
                                          rn.datum.mode == RtlMachineMode::kSi &&
                                          rn.datum.RegNo() == d_w;
                                 }),
                  notes.end());
      sync_idx(idx);
    }
    size_t insert_pos = i;
    if (runs_sched2) {
      for (size_t rev = i; rev > 0; --rev) {
        const auto& cand = insns[rev - 1];
        if (cand.read_regs.Test(dh) || cand.read_regs.Test(dh + 1) || cand.write_regs.Test(dh) ||
            cand.write_regs.Test(dh + 1) || !IsNoConflictPrologueSaveStore(cand.parsed.pattern)) {
          break;
        }
        insert_pos = rev - 1;
      }
    }
    insertions.push_back({insert_pos, dh});
    used[i] = used[opp0] = used[or0] = used[sh1] = used[opp1] = used[or1] = 1;
  }
  SpliceClobberInsnsIntoBlock(std::move(insertions), blk);
}

// Per `final.c:1928-1946` (`alter_subreg`), `optabs.c:1120-1143` (`muldi3`
// `product_high` additions), and `sched.c:1669-1708, 1854-1874`: restores
// `alter_subreg`-collapsed `(subreg:SI (reg:DI dh) 0/1)` reads and partial
// subword updates on `!gp64` GPR pairs whose reaching intra-block definition
// and future intra-block consumer are both in `DImode`.
void RestoreDiSubwordAccessesInBlock(bool gp64, bool fp64, const sched_model::MachineModel& mm,
                                     RtlBasicBlock* blk) {
  const size_t n = blk->instructions.size();
  if (gp64 || n < 2) {
    return;
  }
  std::vector<NoConflictBlockInsn> insns;
  insns.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    auto parsed = ParsePatternAndNotes(blk->instructions[i]);
    if (!parsed.ok()) {
      return;
    }
    std::optional<RtlInsn> orig =
        (blk->rtl_insns.size() == n) ? std::optional<RtlInsn>(blk->rtl_insns[i]) : std::nullopt;
    insns.push_back(BuildNoConflictBlockInsn(std::move(*parsed), gp64, fp64, orig));
  }

  auto is_stack_mem_dest = [](const RtlExpr& pat) {
    if (!pat.IsSet() || pat.SetDest().op != RtlOp::kMem || pat.SetDest().children.empty()) {
      return false;
    }
    bool uses_stack = false;
    pat.SetDest().children[0].Visit([&](const RtlExpr& e) {
      if (e.IsHardReg() && (e.RegNo() == 29 || e.RegNo() == 30)) {
        uses_stack = true;
      }
    });
    return uses_stack;
  };
  auto is_subreg_di_dest = [](const RtlExpr& dst, int* out_dh) {
    if (dst.IsSubreg() && dst.mode == RtlMachineMode::kSi && dst.children.size() == 1 &&
        (dst.int_val == 0 || dst.int_val == 1) && dst.children[0].IsHardReg() &&
        dst.children[0].mode == RtlMachineMode::kDi && IsValidGp32DiPair(dst.children[0].RegNo())) {
      *out_dh = dst.children[0].RegNo();
      return true;
    }
    return false;
  };
  auto expr_reads_di = [](const RtlExpr& expr, int dh, bool require_full_di) -> bool {
    bool found = false;
    auto walk = [&](auto&& self, const RtlExpr& node, bool inside_subreg) -> void {
      if (found) return;
      if (node.op == RtlOp::kSubreg) {
        for (const RtlExpr& ch : node.children) {
          self(self, ch, /*inside_subreg=*/true);
        }
        return;
      }
      if (node.IsHardReg() && node.mode == RtlMachineMode::kDi && node.RegNo() == dh) {
        if (!require_full_di || !inside_subreg) {
          found = true;
        }
        return;
      }
      for (const RtlExpr& ch : node.children) {
        self(self, ch, /*inside_subreg=*/false);
      }
    };
    walk(walk, expr, /*inside_subreg=*/false);
    return found;
  };
  auto insn_reads_di = [&](const RtlExpr& pat, int dh, bool require_full_di) -> bool {
    auto check_item = [&](const RtlExpr& item) -> bool {
      if (item.IsSet()) {
        if (expr_reads_di(item.SetSrc(), dh, require_full_di)) return true;
        if (item.SetDest().op == RtlOp::kMem &&
            expr_reads_di(item.SetDest(), dh, require_full_di)) {
          return true;
        }
        return false;
      }
      if (item.op == RtlOp::kClobber) return false;
      return expr_reads_di(item, dh, require_full_di);
    };
    if (pat.op == RtlOp::kParallel) {
      return std::any_of(pat.children.begin(), pat.children.end(), check_item);
    }
    return check_item(pat);
  };
  auto has_future_di_consumer = [&](size_t start, int dh, int modified_word) -> bool {
    const bool require_full_di = (modified_word >= 0);
    const int other_word = (modified_word >= 0) ? (dh + (1 - modified_word)) : -1;
    for (size_t k = start; k < n; ++k) {
      if (insns[k].is_call) {
        if (mm.CallUsed(dh) || mm.CallUsed(dh + 1)) {
          return false;
        }
        continue;
      }
      const RtlExpr& pk = insns[k].parsed.pattern;
      if (insn_reads_di(pk, dh, require_full_di)) {
        return true;
      }
      if (insns[k].is_jump_or_ret) {
        return false;
      }
      if (!insns[k].write_regs.Test(dh) && !insns[k].write_regs.Test(dh + 1)) {
        continue;
      }
      int sub_dh = -1;
      if (pk.IsSet() && is_subreg_di_dest(pk.SetDest(), &sub_dh) && sub_dh == dh) {
        continue;
      }
      if (modified_word >= 0 && !insns[k].write_regs.Test(other_word) && pk.IsSet() &&
          pk.SetDest().IsHardReg() && pk.SetDest().mode == RtlMachineMode::kSi &&
          pk.SetDest().RegNo() == dh + modified_word) {
        continue;
      }
      return false;
    }
    return false;
  };
  auto has_reg_dead_for_pair = [](const RtlPatternAndNotes& pn, int dh) {
    return std::any_of(pn.reg_notes.begin(), pn.reg_notes.end(), [&](const RtlRegNote& note) {
      return note.kind == RtlMachineMode::kRegDead && note.datum.IsHardReg() &&
             (note.datum.RegNo() == dh || note.datum.RegNo() == dh + 1);
    });
  };

  std::array<int, 32> active_di_def_idx;
  active_di_def_idx.fill(-1);
  auto sync_insn = [&](size_t idx) {
    std::string updated = insns[idx].parsed.ToGccPrintRtlString();
    if (updated != blk->instructions[idx]) {
      if (blk->rtl_insns.size() == blk->instructions.size()) {
        blk->rtl_insns[idx].canonical_pattern = updated;
      }
      blk->instructions[idx] = std::move(updated);
      return true;
    }
    return false;
  };
  bool any_changed = false;
  for (size_t i = 0; i < n; ++i) {
    if (insns[i].is_call || insns[i].is_jump_or_ret) {
      if (insns[i].is_call) {
        for (int dh = 2; dh <= 24; dh += 2) {
          if (mm.CallUsed(dh) || mm.CallUsed(dh + 1)) {
            active_di_def_idx[static_cast<size_t>(dh)] = -1;
          }
        }
      }
      continue;
    }
    RtlExpr& pat = insns[i].parsed.pattern;
    bool changed_i = false;
    int wrapped_subreg_dest_dh = -1;
    if (pat.IsSet() && pat.SetDest().IsHardReg() && pat.SetDest().mode == RtlMachineMode::kSi &&
        !pat.SetDest().flags.integrated && !pat.SetDest().flags.volatil &&
        pat.SetSrc().op != RtlOp::kAsmOperands && pat.SetSrc().op != RtlOp::kAsmInput) {
      const int dr = pat.SetDest().RegNo();
      const int dh = dr & ~1;
      const int def_idx = IsValidGp32DiPair(dh) ? active_di_def_idx[static_cast<size_t>(dh)] : -1;
      if (def_idx >= 0 && !has_reg_dead_for_pair(insns[i].parsed, dh) &&
          has_future_di_consumer(i + 1, dh, dr - dh)) {
        pat.children[0] = RtlExpr::MakeSubreg(RtlMachineMode::kSi,
                                              RtlExpr::MakeReg(RtlMachineMode::kDi, dh), dr - dh);
        wrapped_subreg_dest_dh = dh;
        changed_i = true;
        // Per `flow.c:1943-1958` (`mark_set_1`): a partial `(set (subreg:SI
        // (reg:DI dh) w) ...)` treats `dh` as read-modify-write rather than
        // killing bare `(reg:SI dr)`, so strip any spurious `(REG_UNUSED
        // (reg:SI dr))` that post-`alter_subreg` liveness placed on `def_idx`.
        auto& def_notes = insns[static_cast<size_t>(def_idx)].parsed.reg_notes;
        const size_t before_sz = def_notes.size();
        def_notes.erase(std::remove_if(def_notes.begin(), def_notes.end(),
                                       [dr](const RtlRegNote& note) {
                                         return note.kind == RtlMachineMode::kRegUnused &&
                                                note.datum.IsHardReg() &&
                                                note.datum.mode == RtlMachineMode::kSi &&
                                                note.datum.RegNo() == dr;
                                       }),
                        def_notes.end());
        if (def_notes.size() != before_sz && sync_insn(static_cast<size_t>(def_idx))) {
          any_changed = true;
        }
      }
    }
    int preserved_sub_dh = wrapped_subreg_dest_dh;
    if (preserved_sub_dh < 0 && pat.IsSet()) {
      is_subreg_di_dest(pat.SetDest(), &preserved_sub_dh);
    }
    if (!is_stack_mem_dest(pat)) {
      std::array<int8_t, 32> read_ok{};
      auto can_wrap_read = [&](int dh) -> bool {
        if (!IsValidGp32DiPair(dh) || active_di_def_idx[static_cast<size_t>(dh)] < 0) {
          return false;
        }
        if (dh != preserved_sub_dh &&
            (insns[i].write_regs.Test(dh) || insns[i].write_regs.Test(dh + 1))) {
          return false;
        }
        int8_t& cached = read_ok[static_cast<size_t>(dh)];
        if (cached == 0) {
          cached = (dh == wrapped_subreg_dest_dh ||
                    has_future_di_consumer(i + 1, dh, /*modified_word=*/-1))
                       ? 1
                       : -1;
        }
        return cached > 0;
      };
      auto wrap_reads = [&](auto&& self, RtlExpr* node) -> void {
        if (node->op == RtlOp::kMem || node->op == RtlOp::kSubreg || node->op == RtlOp::kClobber ||
            node->op == RtlOp::kUse || node->op == RtlOp::kCall ||
            node->op == RtlOp::kAsmOperands || node->op == RtlOp::kAsmInput) {
          return;
        }
        if (node->IsHardReg() && node->mode == RtlMachineMode::kSi && !node->flags.integrated &&
            !node->flags.volatil) {
          const int r = node->RegNo();
          const int dh = r & ~1;
          if (can_wrap_read(dh)) {
            *node = RtlExpr::MakeSubreg(RtlMachineMode::kSi,
                                        RtlExpr::MakeReg(RtlMachineMode::kDi, dh), r - dh);
            changed_i = true;
          }
          return;
        }
        for (RtlExpr& ch : node->children) {
          self(self, &ch);
        }
      };
      auto process_item = [&](RtlExpr* item) {
        if (item->IsSet()) {
          wrap_reads(wrap_reads, &item->children[1]);
        } else if (item->op != RtlOp::kClobber && item->op != RtlOp::kUse) {
          wrap_reads(wrap_reads, item);
        }
      };
      if (pat.op == RtlOp::kParallel) {
        for (RtlExpr& elem : pat.children) {
          process_item(&elem);
        }
      } else {
        process_item(&pat);
      }
    }
    if (changed_i && sync_insn(i)) {
      any_changed = true;
    }
    for (int dh = 2; dh <= 24; dh += 2) {
      if (dh == preserved_sub_dh) continue;
      if (insns[i].write_regs.Test(dh) || insns[i].write_regs.Test(dh + 1)) {
        active_di_def_idx[static_cast<size_t>(dh)] = -1;
      }
    }
    auto activate_full_di_def = [&](const RtlExpr& elem) {
      if (elem.IsSet() && elem.SetDest().IsHardReg() &&
          elem.SetDest().mode == RtlMachineMode::kDi && IsValidGp32DiPair(elem.SetDest().RegNo())) {
        active_di_def_idx[static_cast<size_t>(elem.SetDest().RegNo())] = static_cast<int>(i);
      }
    };
    if (pat.op == RtlOp::kParallel) {
      for (const RtlExpr& elem : pat.children) {
        activate_full_di_def(elem);
      }
    } else {
      activate_full_di_def(pat);
    }
  }
  if (any_changed && blk->rtl_insns.size() != blk->instructions.size()) {
    blk->SyncRtlInsnsFromInstructions();
  }
}

void RestoreNoConflictExtendClobbersImpl(
    RtlControlFlowGraph* cfg, bool gp64, bool fp64, bool runs_sched2,
    std::optional<TailDelaySlotDiConsumerFn> tail_di_consumer_check,
    const CompilationProfile* profile) {
  if (cfg == nullptr || gp64) {
    return;
  }
  const sched_model::MachineModel mm = ResolveIdiomMachineModel(gp64, fp64, profile);
  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    RestoreMuldi3SubregOperandsInBlock(*cfg, gp64, fp64, runs_sched2, mm, &cfg->rpo_blocks[b]);
    RestoreNoConflictDiRotateClobbersInBlock(*cfg, b, gp64, fp64, runs_sched2,
                                             tail_di_consumer_check, &cfg->rpo_blocks[b]);
    RestoreNoConflictExtendClobbersInBlock(*cfg, b, gp64, fp64, runs_sched2, mm,
                                           tail_di_consumer_check, &cfg->rpo_blocks[b]);
    RestoreDiSubwordAccessesInBlock(gp64, fp64, mm, &cfg->rpo_blocks[b]);
  }
}

}  // namespace

bool IsSavedGprOrRaRegno(int r) {
  return (r >= 16 && r <= 23) || r == 30 || r == 31;
}

bool IsValidGp32DiPair(int reg_hi) {
  return reg_hi >= 2 && reg_hi <= 24 && (reg_hi % 2) == 0;
}

bool ExprHasVolatileOrAsm(const RtlExpr& expr) {
  bool found = false;
  expr.Visit([&found](const RtlExpr& n) {
    if (((n.op == RtlOp::kMem || n.op == RtlOp::kAsmOperands) && n.flags.volatil) ||
        n.op == RtlOp::kAsmInput || n.op == RtlOp::kUnspecVolatile) {
      found = true;
    }
  });
  return found;
}

bool IsPlainSiGpr(const RtlExpr& expr, int* out_reg) {
  if (expr.op != RtlOp::kReg || expr.mode != RtlMachineMode::kSi) {
    return false;
  }
  const int r = expr.RegNo();
  if (r < 1 || r > 31) {
    return false;
  }
  if (out_reg != nullptr) {
    *out_reg = r;
  }
  return true;
}

int DetectStackFrameSize(const RtlControlFlowGraph& cfg) {
  if (cfg.rpo_blocks.empty()) {
    return 0;
  }
  for (const std::string& s : cfg.rpo_blocks[0].instructions) {
    auto p = ParsePatternAndNotes(s);
    if (!p.ok() || !p->pattern.IsSet() || !p->pattern.SetDest().IsReg() ||
        p->pattern.SetDest().RegNo() != 29) {
      continue;
    }
    const RtlExpr& src = p->pattern.SetSrc();
    if (src.op == RtlOp::kPlus && src.children.size() == 2 && src.children[0].IsReg() &&
        src.children[0].RegNo() == 29 && src.children[1].IsConstInt() &&
        src.children[1].int_val < 0) {
      return static_cast<int>(-src.children[1].int_val);
    }
    if (src.op == RtlOp::kMinus && src.children.size() == 2 && src.children[0].IsReg() &&
        src.children[0].RegNo() == 29 && src.children[1].IsConstInt() &&
        src.children[1].int_val > 0) {
      return static_cast<int>(src.children[1].int_val);
    }
  }
  return 0;
}

int ModeAccessByteSize(RtlMachineMode mode) {
  switch (mode) {
    case RtlMachineMode::kQi:
      return 1;
    case RtlMachineMode::kHi:
      return 2;
    case RtlMachineMode::kSi:
    case RtlMachineMode::kSf:
      return 4;
    case RtlMachineMode::kDi:
    case RtlMachineMode::kDf:
      return 8;
    default:
      return 0;
  }
}

int HardRegModeSpan(int regno, RtlMachineMode mode, bool gp64, bool fp64) {
  // Mirrors `HARD_REGNO_NREGS` (`config/mips/mips.h:1255-1258`).
  int bytes = ModeAccessByteSize(mode);
  if (bytes == 0) {
    if (mode == RtlMachineMode::kTi || mode == RtlMachineMode::kTf) {
      bytes = 16;
    } else {
      bytes = 4;
    }
  }
  const bool is_fp = (regno >= 32 && regno < 64);
  const int unit_bytes = is_fp ? (fp64 ? 8 : 4) : (gp64 ? 8 : 4);
  return std::max(1, (bytes + unit_bytes - 1) / unit_bytes);
}

bool ExtractBasePlusConstAddr(const RtlExpr& addr, int* out_base, int64_t* out_off) {
  int base = -1;
  if (IsPlainSiGpr(addr, &base)) {
    *out_base = base;
    *out_off = 0;
    return true;
  }
  if (addr.op == RtlOp::kPlus && addr.mode == RtlMachineMode::kSi && addr.children.size() == 2 &&
      IsPlainSiGpr(addr.children[0], &base) && addr.children[1].IsConstInt()) {
    *out_base = base;
    *out_off = addr.children[1].int_val;
    return true;
  }
  return false;
}

bool ExtractMovstrsiAddrsAndBytes(const RtlExpr& pat, int* out_dst_reg, int64_t* out_dst_off,
                                  int* out_src_reg, int64_t* out_src_off, int* out_bytes) {
  if (pat.op != RtlOp::kParallel || pat.children.size() != 8) {
    return false;
  }
  if (!pat.children[0].IsSet() || !pat.children[0].SetDest().IsMem() ||
      pat.children[0].SetDest().mode != RtlMachineMode::kBlk ||
      pat.children[0].SetDest().children.size() != 1 ||
      !ExtractBasePlusConstAddr(pat.children[0].SetDest().children[0], out_dst_reg, out_dst_off) ||
      !pat.children[0].SetSrc().IsMem() || pat.children[0].SetSrc().mode != RtlMachineMode::kBlk ||
      pat.children[0].SetSrc().children.size() != 1 ||
      !ExtractBasePlusConstAddr(pat.children[0].SetSrc().children[0], out_src_reg, out_src_off)) {
    return false;
  }
  if (pat.children[5].op != RtlOp::kUse || pat.children[5].children.size() != 1 ||
      !pat.children[5].children[0].IsConstInt() || pat.children[5].children[0].int_val <= 0) {
    return false;
  }
  *out_bytes = static_cast<int>(pat.children[5].children[0].int_val);
  return true;
}

bool MatchMovstrStore(const RtlExpr& pat, int* out_reg, int* out_base, int64_t* out_off,
                      int* out_width) {
  if (!pat.IsSet() || !pat.SetDest().IsMem() || pat.SetDest().flags.volatil ||
      pat.SetDest().flags.in_struct || pat.SetDest().children.size() != 1) {
    return false;
  }
  const RtlMachineMode mem_mode = pat.SetDest().mode;
  const RtlExpr& src = pat.SetSrc();
  int r = -1;
  if (src.IsReg() && src.mode == mem_mode) {
    r = src.RegNo();
  } else if (src.IsSubreg() && src.mode == mem_mode && src.int_val == 0 &&
             src.children.size() == 1 && src.children[0].IsReg() &&
             (mem_mode == RtlMachineMode::kQi || mem_mode == RtlMachineMode::kHi) &&
             src.children[0].mode == RtlMachineMode::kSi) {
    r = src.children[0].RegNo();
  } else {
    return false;
  }
  if (r < 1 || r > 25) {
    return false;
  }
  if (!ExtractBasePlusConstAddr(pat.SetDest().children[0], out_base, out_off) || r == *out_base) {
    return false;
  }
  *out_reg = r;
  if (mem_mode == RtlMachineMode::kSi) {
    *out_width = 4;
    return true;
  }
  if (mem_mode == RtlMachineMode::kHi) {
    *out_width = 2;
    return true;
  }
  if (mem_mode == RtlMachineMode::kQi) {
    *out_width = 1;
    return true;
  }
  return false;
}

bool IsMovstrsiSplitPart(const RtlExpr& pat, int64_t expected_split_kind) {
  if (pat.op != RtlOp::kParallel || pat.children.size() != 8) {
    return false;
  }
  if (!pat.children[0].IsSet() || !pat.children[0].SetDest().IsMem() ||
      pat.children[0].SetDest().mode != RtlMachineMode::kBlk || !pat.children[0].SetSrc().IsMem() ||
      pat.children[0].SetSrc().mode != RtlMachineMode::kBlk) {
    return false;
  }
  for (size_t k = 1; k <= 4; ++k) {
    if (pat.children[k].op != RtlOp::kClobber) {
      return false;
    }
  }
  for (size_t k = 5; k <= 7; ++k) {
    if (pat.children[k].op != RtlOp::kUse || pat.children[k].children.size() != 1 ||
        !pat.children[k].children[0].IsConstInt()) {
      return false;
    }
  }
  return pat.children[7].children[0].int_val == expected_split_kind;
}

void CollectHardRegReads(const RtlExpr& expr, bool gp64, bool fp64, MipsHardRegSet* uses) {
  if (expr.IsReg()) {
    const int r = expr.RegNo();
    if (r >= 0 && r < 68) {
      const int span = HardRegModeSpan(r, expr.mode, gp64, fp64);
      for (int k = 0; k < span; ++k) {
        uses->Set(r + k);
      }
    }
    return;
  }
  if (expr.IsSubreg() && !expr.children.empty() && expr.children[0].IsReg()) {
    const int base = expr.children[0].RegNo();
    if (base >= 0 && base < 68) {
      const int r = base + static_cast<int>(expr.int_val);
      const int span = HardRegModeSpan(r, expr.mode, gp64, fp64);
      for (int k = 0; k < span; ++k) {
        uses->Set(r + k);
      }
    }
    return;
  }
  for (const RtlExpr& c : expr.children) {
    CollectHardRegReads(c, gp64, fp64, uses);
  }
}

void CollectHardRegDefsAndUses(const RtlExpr& pat, bool gp64, bool fp64, MipsHardRegSet* defs,
                               MipsHardRegSet* uses) {
  if (pat.op == RtlOp::kSequence) {
    for (const RtlExpr& sub : pat.children) {
      if (!sub.children.empty()) {
        CollectHardRegDefsAndUses(sub.children[0], gp64, fp64, defs, uses);
      }
    }
    return;
  }
  auto handle_dest = [&](const RtlExpr& dst) {
    if (dst.IsReg()) {
      const int r = dst.RegNo();
      if (r >= 0 && r < 68) {
        const int span = HardRegModeSpan(r, dst.mode, gp64, fp64);
        for (int k = 0; k < span; ++k) {
          defs->Set(r + k);
        }
      }
    } else if (dst.IsSubreg() && !dst.children.empty() && dst.children[0].IsReg()) {
      const int base = dst.children[0].RegNo();
      if (base >= 0 && base < 68) {
        const int r = base + static_cast<int>(dst.int_val);
        const int span = HardRegModeSpan(r, dst.mode, gp64, fp64);
        for (int k = 0; k < span; ++k) {
          defs->Set(r + k);
        }
      }
    } else if (dst.IsMem() && !dst.children.empty()) {
      CollectHardRegReads(dst.children[0], gp64, fp64, uses);
    } else {
      CollectHardRegReads(dst, gp64, fp64, uses);
    }
  };
  auto visit_stmt = [&](const RtlExpr& stmt) {
    if (stmt.IsSet()) {
      if (stmt.SetDest().op != RtlOp::kPc) {
        handle_dest(stmt.SetDest());
      }
      CollectHardRegReads(stmt.SetSrc(), gp64, fp64, uses);
    } else if (stmt.op == RtlOp::kClobber && !stmt.children.empty()) {
      handle_dest(stmt.children[0]);
    } else {
      CollectHardRegReads(stmt, gp64, fp64, uses);
    }
  };
  if (pat.op == RtlOp::kParallel) {
    for (const RtlExpr& elem : pat.children) {
      visit_stmt(elem);
    }
  } else {
    visit_stmt(pat);
  }
}

void ApplyCallClobbersAndUses(const RtlPatternAndNotes& call_pn, bool gp64, bool fp64,
                              MipsHardRegSet* defs, MipsHardRegSet* uses,
                              bool include_call_arg_uses) {
  // `config/mips/mips.h:1203-1210` (`CALL_USED_REGISTERS`).
  static constexpr int kCallClobbered[] = {
      1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15, 24, 25, 31, 32, 33, 34,
      35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 64, 65, 66, 67,
  };
  for (int r : kCallClobbered) {
    defs->Set(r);
  }
  if (!include_call_arg_uses) {
    return;
  }
  if (call_pn.has_explicit_call_fusage) {
    for (const RtlExpr& fu : call_pn.call_fusage) {
      CollectHardRegReads(fu, gp64, fp64, uses);
    }
    return;
  }
  for (int r : {4, 5, 6, 7, 44, 45, 46, 47}) {
    uses->Set(r);
  }
}

std::vector<MipsHardRegSet> ComputeHardRegLiveIn(const RtlControlFlowGraph& cfg, bool gp64,
                                                 bool fp64) {
  const size_t n = cfg.rpo_blocks.size();
  std::vector<MipsHardRegSet> live_in(n);
  if (n == 0) {
    return live_in;
  }
  std::vector<std::vector<RtlPatternAndNotes>> parsed_blocks(n);
  MipsHardRegSet integrated_ret_regs;
  for (size_t b = 0; b < n; ++b) {
    const RtlBasicBlock& blk = cfg.rpo_blocks[b];
    parsed_blocks[b].reserve(blk.instructions.size());
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      auto parsed = ParsePatternAndNotes(blk.instructions[i]);
      if (!parsed.ok()) {
        continue;
      }
      if (blk.rtl_insns.size() == blk.instructions.size() &&
          blk.rtl_insns[i].has_explicit_call_fusage && !parsed->has_explicit_call_fusage) {
        parsed->has_explicit_call_fusage = true;
        parsed->call_fusage = blk.rtl_insns[i].call_fusage;
      }
      parsed->pattern.Visit([&](const RtlExpr& node) {
        if (node.IsHardReg() && node.flags.integrated && node.RegNo() >= 0 && node.RegNo() < 68) {
          const int span = HardRegModeSpan(node.RegNo(), node.mode, gp64, fp64);
          for (int k = 0; k < span; ++k) {
            integrated_ret_regs.Set(node.RegNo() + k);
          }
        }
      });
      parsed_blocks[b].push_back(std::move(*parsed));
    }
  }

  MipsHardRegSet exit_seed;
  exit_seed.Set(29);
  exit_seed.Set(31);
  if (cfg.sideband.frame_pointer_needed) {
    exit_seed.Set(30);
  }
  exit_seed.Or(integrated_ret_regs);
  if (cfg.sideband.epilogue_delay_pattern.has_value() &&
      !cfg.sideband.epilogue_delay_pattern->empty()) {
    auto ep = ParsePatternAndNotes(*cfg.sideband.epilogue_delay_pattern);
    if (ep.ok()) {
      MipsHardRegSet ep_defs;
      MipsHardRegSet ep_uses;
      CollectHardRegDefsAndUses(ep->pattern, gp64, fp64, &ep_defs, &ep_uses);
      exit_seed.AndNot(ep_defs);
      exit_seed.Or(ep_uses);
    }
  }
  exit_seed.Clear(0);

  bool changed = true;
  while (changed) {
    changed = false;
    for (size_t b = n; b-- > 0;) {
      const RtlBasicBlock& blk = cfg.rpo_blocks[b];
      MipsHardRegSet cur;
      if (blk.successors.empty()) {
        cur = exit_seed;
      } else {
        for (size_t succ : blk.successors) {
          if (succ < n) {
            cur.Or(live_in[succ]);
          }
        }
        for (size_t succ : blk.addr_vec_targets) {
          if (succ < n) {
            cur.Or(live_in[succ]);
          }
        }
      }
      for (size_t i = parsed_blocks[b].size(); i-- > 0;) {
        const RtlPatternAndNotes& pn = parsed_blocks[b][i];
        const RtlExpr& pat = pn.pattern;
        if (pat.op == RtlOp::kNote) {
          continue;
        }
        if (pat.op == RtlOp::kSequence && pat.children.size() >= 2 &&
            !pat.children[0].children.empty() && !pat.children[1].children.empty()) {
          MipsHardRegSet head_defs;
          MipsHardRegSet head_uses;
          CollectHardRegDefsAndUses(pat.children[0].children[0], gp64, fp64, &head_defs,
                                    &head_uses);
          const bool is_call_seq = pat.children[0].op == RtlOp::kCallInsn ||
                                   ContainsCallInExpr(pat.children[0].children[0]);
          if (is_call_seq) {
            auto sub0 = RtlPatternAndNotes::FromSequenceSubInsn(pat.children[0]);
            if (sub0.ok() && sub0->has_explicit_call_fusage) {
              ApplyCallClobbersAndUses(*sub0, gp64, fp64, &head_defs, &head_uses);
            } else {
              ApplyCallClobbersAndUses(pn, gp64, fp64, &head_defs, &head_uses);
            }
          }
          MipsHardRegSet slot_defs;
          MipsHardRegSet slot_uses;
          CollectHardRegDefsAndUses(pat.children[1].children[0], gp64, fp64, &slot_defs,
                                    &slot_uses);
          if (is_call_seq) {
            cur.AndNot(head_defs);
            cur.Or(head_uses);
            cur.AndNot(slot_defs);
            cur.Or(slot_uses);
          } else {
            cur.AndNot(slot_defs);
            cur.Or(slot_uses);
            cur.AndNot(head_defs);
            cur.Or(head_uses);
          }
          cur.Clear(0);
          continue;
        }
        MipsHardRegSet defs;
        MipsHardRegSet uses;
        CollectHardRegDefsAndUses(pat, gp64, fp64, &defs, &uses);
        if (ContainsCallInExpr(pat)) {
          ApplyCallClobbersAndUses(pn, gp64, fp64, &defs, &uses);
        }
        cur.AndNot(defs);
        cur.Or(uses);
        cur.Clear(0);
      }
      if (cur != live_in[b]) {
        live_in[b] = cur;
        changed = true;
      }
    }
  }
  return live_in;
}

bool ParseMovstrsiInsn(const RtlExpr& pat, ParsedMovstrsiInsn* out) {
  if (pat.op != RtlOp::kParallel || pat.children.size() != 8 || !pat.children[0].IsSet()) {
    return false;
  }
  const RtlExpr& dst_mem = pat.children[0].SetDest();
  const RtlExpr& src_mem = pat.children[0].SetSrc();
  if (!dst_mem.IsMem() || dst_mem.mode != RtlMachineMode::kBlk || dst_mem.children.size() != 1 ||
      !src_mem.IsMem() || src_mem.mode != RtlMachineMode::kBlk || src_mem.children.size() != 1) {
    return false;
  }
  ParsedMovstrsiInsn info;
  if (!ExtractBasePlusConstAddr(dst_mem.children[0], &info.dst_base, &info.dst_off) ||
      !ExtractBasePlusConstAddr(src_mem.children[0], &info.src_base, &info.src_off)) {
    return false;
  }
  for (size_t k = 0; k < 4; ++k) {
    const RtlExpr& clob = pat.children[1 + k];
    if (clob.op != RtlOp::kClobber || clob.children.size() != 1 || !clob.children[0].IsReg()) {
      return false;
    }
    info.clobbers[k] = clob.children[0].RegNo();
  }
  for (size_t k = 5; k <= 7; ++k) {
    if (pat.children[k].op != RtlOp::kUse || pat.children[k].children.size() != 1 ||
        !pat.children[k].children[0].IsConstInt()) {
      return false;
    }
  }
  info.bytes = pat.children[5].children[0].int_val;
  info.align = pat.children[6].children[0].int_val;
  info.kind = pat.children[7].children[0].int_val;
  *out = info;
  return true;
}

int CountOutputBlockMoveChunks(int64_t bytes, int64_t align, bool gp64) {
  int chunks = 0;
  int64_t rem = bytes;
  while (rem > 0) {
    if (gp64 && rem >= 8) {
      rem -= 8;
    } else if (rem >= 4) {
      rem -= 4;
    } else if (rem >= 2 && align >= 2) {
      rem -= 2;
    } else {
      rem -= 1;
    }
    ++chunks;
  }
  return chunks;
}

bool TryCoalesceMultiBatchMovstrsiInBlock(std::vector<RtlPatternAndNotes>* insns, bool gp64,
                                          bool mark_newly_folded_sentinel) {
  bool changed = false;
  // `config/mips/mips.c:2217, 2361, 2540-2660`: `MAX_MOVE_BYTES = 4 * UNITS_PER_WORD`,
  // and `output_block_move` flushes a batch whenever `++num == 4` scratch slots fill
  // (cumulative chunk count is any positive multiple of 4).
  const int64_t max_move_bytes = 4 * (gp64 ? 8 : 4);
  size_t i = 0;
  while (i + 1 < insns->size()) {
    ParsedMovstrsiInsn a;
    ParsedMovstrsiInsn b;
    if (ParseMovstrsiInsn((*insns)[i].pattern, &a) &&
        ParseMovstrsiInsn((*insns)[i + 1].pattern, &b) && a.kind == 0 && b.kind == 0 &&
        a.bytes > 0 && b.bytes > 0 && a.bytes + b.bytes <= 2 * max_move_bytes &&
        a.dst_base == b.dst_base && a.src_base == b.src_base && b.dst_off == a.dst_off + a.bytes &&
        b.src_off == a.src_off + a.bytes &&
        (a.align == b.align || (a.align == 1 && b.align == 2 && a.bytes == max_move_bytes))) {
      const int64_t merged_align = (a.align == 1 && b.align == 2) ? 2 : a.align;
      const int chunks_a = CountOutputBlockMoveChunks(a.bytes, a.align, gp64);
      const int chunks_b = CountOutputBlockMoveChunks(b.bytes, b.align, gp64);
      const int a_last_w =
          (gp64 && (a.bytes % 8) == 0)
              ? 8
              : ((a.bytes % 4) == 0 ? 4 : ((a.align >= 2 && (a.bytes % 2) == 0) ? 2 : 1));
      const int b_first_w =
          (gp64 && b.bytes >= 8)
              ? 8
              : (b.bytes >= 4 ? 4 : ((merged_align >= 2 && b.bytes >= 2) ? 2 : 1));
      if (chunks_a > 0 && (chunks_a % 4) == 0 && b_first_w <= a_last_w &&
          CountOutputBlockMoveChunks(a.bytes + b.bytes, merged_align, gp64) ==
              chunks_a + chunks_b) {
        RtlExpr merged = (*insns)[i].pattern;
        merged.children[5] = RtlExpr::MakeUse(RtlExpr::MakeConstInt(a.bytes + b.bytes));
        merged.children[6] = RtlExpr::MakeUse(RtlExpr::MakeConstInt(merged_align));
        (*insns)[i] = MakeFoldedInsn(std::move(merged), mark_newly_folded_sentinel);
        insns->erase(insns->begin() + static_cast<ptrdiff_t>(i + 1));
        changed = true;
        continue;
      }
    }
    ++i;
  }
  return changed;
}

bool TryRecombineAdjacentSplitMovstrsiInBlock(std::vector<RtlPatternAndNotes>* insns,
                                              bool mark_newly_folded_sentinel, bool gp64) {
  bool changed = false;
  for (size_t i = 0; i + 1 < insns->size(); ++i) {
    const RtlExpr& p0 = (*insns)[i].pattern;
    if (!IsMovstrsiSplitPart(p0, 1)) {
      continue;
    }
    ParsedMovstrsiInsn first;
    const bool parsed_first = ParseMovstrsiInsn(p0, &first);
    for (size_t j = i + 1; j < insns->size(); ++j) {
      const RtlExpr& pj = (*insns)[j].pattern;
      bool matched = false;
      if (IsMovstrsiSplitPart(pj, 2)) {
        bool same_operands = true;
        for (size_t k = 0; k < 7; ++k) {
          if (p0.children[k] != pj.children[k]) {
            same_operands = false;
            break;
          }
        }
        if (same_operands) {
          matched = true;
        } else if (parsed_first) {
          ParsedMovstrsiInsn second;
          if (ParseMovstrsiInsn(pj, &second) && second.dst_base == first.dst_base &&
              second.align == first.align) {
            if (second.dst_off == first.dst_off && second.bytes == first.bytes) {
              matched = true;
            } else if (first.align == 1 && first.bytes >= 4 && (first.bytes % 4) == 0 &&
                       (first.bytes / 4) <= 4 && second.bytes == 4 &&
                       second.dst_off == first.dst_off + first.bytes - 4 &&
                       second.clobbers[0] == first.clobbers[(first.bytes / 4) - 1]) {
              matched = true;
            }
          }
        }
      } else if (parsed_first && ((first.align == 1 && (first.bytes % 4) != 0) ||
                                  (first.align == 2 && (first.bytes % 4) == 2))) {
        const int64_t tail_w = (first.align == 2) ? 2 : 1;
        const int64_t used_slots =
            (first.align == 2) ? ((first.bytes / 4) + 1) : ((first.bytes / 4) + (first.bytes % 4));
        int sk_reg = -1;
        int sk_base = -1;
        int64_t sk_off = -1;
        int sk_w = 0;
        if (used_slots >= 1 && used_slots <= 4 &&
            MatchMovstrStore(pj, &sk_reg, &sk_base, &sk_off, &sk_w) && sk_w == tail_w &&
            sk_base == first.dst_base && sk_off == first.dst_off + first.bytes - tail_w &&
            sk_reg == first.clobbers[used_slots - 1]) {
          matched = true;
        }
      }

      if (matched) {
        RtlExpr merged = p0;
        merged.children[7].children[0].int_val = 0;
        (*insns)[i] = MakeFoldedInsn(std::move(merged), mark_newly_folded_sentinel);
        insns->erase(insns->begin() + static_cast<ptrdiff_t>(j));
        changed = true;
        break;
      }

      if (ExprHasMem(pj) || pj.op == RtlOp::kSequence || IsIdiomControlTopExpr(pj) ||
          ContainsCallInExpr(pj) || ExprHasVolatileOrAsm(pj)) {
        break;
      }
      if (parsed_first) {
        MipsHardRegSet defs_j;
        MipsHardRegSet uses_j;
        CollectHardRegDefsAndUses(pj, gp64, /*fp64=*/false, &defs_j, &uses_j);
        if (defs_j.Test(first.dst_base) || defs_j.Test(first.src_base)) {
          break;
        }
      } else {
        break;
      }
    }
  }
  if (TryCoalesceMultiBatchMovstrsiInBlock(insns, gp64, mark_newly_folded_sentinel)) {
    changed = true;
  }
  return changed;
}

void RestoreNoConflictExtendClobbers(RtlControlFlowGraph* cfg, bool gp64, bool fp64,
                                     bool runs_sched2, const CompilationProfile* profile) {
  RestoreNoConflictExtendClobbersImpl(cfg, gp64, fp64, runs_sched2, std::nullopt, profile);
}

void RestoreNoConflictExtendClobbersWithTailCheck(RtlControlFlowGraph* cfg, bool gp64, bool fp64,
                                                  bool runs_sched2,
                                                  TailDelaySlotDiConsumerFn tail_di_consumer_check,
                                                  const CompilationProfile* profile) {
  RestoreNoConflictExtendClobbersImpl(cfg, gp64, fp64, runs_sched2, tail_di_consumer_check,
                                      profile);
}

void RealignNoConflictClobbersForSched2(RtlControlFlowGraph* cfg, bool gp64, bool fp64,
                                        const CompilationProfile* profile,
                                        const absl::btree_set<size_t>* only_blocks) {
  if (cfg == nullptr || gp64) {
    return;
  }
  const sched_model::MachineModel mm = ResolveIdiomMachineModel(gp64, fp64, profile);
  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    if (only_blocks != nullptr && !only_blocks->contains(b)) {
      continue;
    }
    RealignNoConflictClobbersInBlock(*cfg, b, gp64, fp64, mm, profile, &cfg->rpo_blocks[b]);
  }
}

}  // namespace rom_nom_nom::lifter
