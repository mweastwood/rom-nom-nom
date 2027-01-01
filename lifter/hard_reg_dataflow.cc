#include "lifter/hard_reg_dataflow.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "core/compiler_flags.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "lifter/mips_reg_alloc_common.h"
#include "lifter/stack_frame_slot_classifier.h"

namespace rom_nom_nom::lifter {
namespace {

using RegMask = HardRegMask;

void CollectReadRegs(const RtlExpr& expr, bool gp64, bool fp64, HardRegElemSummary* out) {
  if (expr.IsReg()) {
    const int regno = expr.RegNo();
    if (regno >= 0 && regno < kMipsFirstPseudoRegister) {
      const RegMask m = HardRegBitMask(regno, expr.mode, gp64, fp64);
      const bool had_reg = (out->uses & (RegMask{1} << regno)) != 0;
      const int new_nregs = MipsHardRegNregs(regno, expr.mode, gp64, fp64);
      const int old_nregs =
          had_reg ? MipsHardRegNregs(regno, out->use_modes[regno], gp64, fp64) : 0;
      out->uses |= m;
      if (!had_reg || new_nregs >= old_nregs) {
        out->use_modes[regno] = expr.mode;
        out->use_raw_modes[regno] = expr.raw_mode;
      }
      for (int k = 1; k < new_nregs && regno + k < kMipsFirstPseudoRegister; ++k) {
        if ((out->uses & (RegMask{1} << (regno + k))) == 0 ||
            out->use_modes[regno + k] == RtlMachineMode::kSi) {
          out->use_modes[regno + k] = (regno + k < 32)
                                          ? (gp64 ? RtlMachineMode::kDi : RtlMachineMode::kSi)
                                          : (fp64 ? RtlMachineMode::kDf : RtlMachineMode::kSf);
          out->use_raw_modes[regno + k].clear();
        }
      }
      if (expr.flags.integrated) {
        out->integrated_ret_regs |= (m & kRetCandMask);
      }
    }
    return;
  }
  if (expr.IsSubreg() && !expr.children.empty() && expr.children[0].IsReg()) {
    // Both `flow.c:2387-2405` (`mark_used_regs`, `case SUBREG:`) and
    // `sched.c:2937-2942` (`attach_deaths`, `case SUBREG:`) treat a read of
    // `(subreg:M1 (reg:M2 base) word)` identically to a read of `(reg:M2 base)`.
    CollectReadRegs(expr.children[0], gp64, fp64, out);
    return;
  }
  for (const RtlExpr& child : expr.children) {
    CollectReadRegs(child, gp64, fp64, out);
  }
}

absl::btree_set<std::string> CollectJumpTableLabels(const RtlControlFlowGraph& cfg) {
  absl::btree_set<std::string> labels;
  for (const RtlBasicBlock& blk : cfg.rpo_blocks) {
    for (const std::string& insn_str : blk.instructions) {
      auto pn = ParsePatternAndNotes(insn_str);
      if (!pn.ok()) {
        continue;
      }
      pn->pattern.Visit([&](const RtlExpr& node) {
        if (node.op == RtlOp::kUse && !node.children.empty() &&
            node.children[0].op == RtlOp::kLabelRef && !node.children[0].str_val.empty()) {
          labels.insert(node.children[0].str_val);
        }
      });
    }
  }
  return labels;
}

bool PatternSrcContainsAnyLabelRef(const RtlExpr& pat, const absl::btree_set<std::string>& labels) {
  if (labels.empty() || !pat.IsSet()) {
    return false;
  }
  bool found = false;
  pat.SetSrc().Visit([&](const RtlExpr& node) {
    if (node.op == RtlOp::kLabelRef && labels.contains(node.str_val)) {
      found = true;
    }
  });
  return found;
}

void ComputeSpLocalLimitAndAddrTakenOffsets(const RtlControlFlowGraph& cfg,
                                            const CompilationProfile* profile, bool is_unoptimized,
                                            const HardRegDataflowResult& res,
                                            int64_t* out_effective_sp_local_limit,
                                            absl::btree_set<int64_t>* out_addr_taken) {
  int64_t effective_sp_local_limit = cfg.sideband.frame_size_bytes;
  const size_t n_blocks = cfg.rpo_blocks.size();
  if (!cfg.sideband.frame_pointer_needed && n_blocks > 0) {
    int64_t b0_tsize = 0;
    int64_t min_prologue_save_off = std::numeric_limits<int64_t>::max();
    bool saw_b0_sp_dec = false;
    for (const HardRegInsnSummary& isum : res.block_summaries[0]) {
      if (!isum.valid) continue;
      auto inspect_prologue_pat = [&](const RtlExpr& pat, const HardRegElemSummary& esum) -> bool {
        if (esum.is_call || IsAnyControlTransferPattern(pat)) {
          return false;
        }
        if (!saw_b0_sp_dec) {
          if (pat.IsSet() && pat.SetDest().IsReg() && pat.SetDest().RegNo() == 29 &&
              pat.SetSrc().op == RtlOp::kPlus && pat.SetSrc().children.size() == 2 &&
              pat.SetSrc().children[0].IsReg() && pat.SetSrc().children[0].RegNo() == 29 &&
              pat.SetSrc().children[1].IsConstInt() && pat.SetSrc().children[1].int_val < 0) {
            b0_tsize = -pat.SetSrc().children[1].int_val;
            saw_b0_sp_dec = true;
          }
          return true;
        }
        if (pat.IsSet() && pat.SetDest().IsMem() && !pat.SetDest().children.empty() &&
            pat.SetSrc().IsReg()) {
          const int sr = pat.SetSrc().RegNo();
          const bool is_callee_saved_reg =
              (sr >= 16 && sr <= 23) || sr == 30 || sr == 31 || (sr >= 52 && sr <= 63);
          if (is_callee_saved_reg) {
            const auto off = ExtractStackBaseOffset(pat.SetDest().children[0], 29);
            if (off.has_value() && *off >= 0 && *off < b0_tsize) {
              min_prologue_save_off = std::min(min_prologue_save_off, *off);
            }
          }
        }
        return true;
      };
      if (isum.is_sequence) {
        if (!inspect_prologue_pat(isum.head_pn.pattern, isum.head) ||
            !inspect_prologue_pat(isum.slot_pn.pattern, isum.slot)) {
          break;
        }
      } else if (!inspect_prologue_pat(isum.top_pn.pattern, isum.single)) {
        break;
      }
    }
    if (b0_tsize > 0) {
      const int64_t derived_limit =
          (min_prologue_save_off < b0_tsize) ? min_prologue_save_off : b0_tsize;
      effective_sp_local_limit = std::max(effective_sp_local_limit, derived_limit);
    }
  }
  out_addr_taken->clear();
  const int64_t scan_limit = std::max<int64_t>(
      effective_sp_local_limit,
      static_cast<int64_t>(cfg.sideband.outgoing_args_size) + cfg.sideband.frame_size_bytes);
  if (profile != nullptr && !is_unoptimized && !cfg.sideband.frame_pointer_needed &&
      scan_limit > 0) {
    auto scan_sp_addr_taken = [&](const auto& self, const RtlExpr& expr) -> void {
      if (expr.op == RtlOp::kMem) {
        return;
      }
      if (expr.op == RtlOp::kPlus && expr.children.size() == 2 && expr.children[0].IsReg() &&
          expr.children[0].RegNo() == 29 && expr.children[1].IsConstInt()) {
        out_addr_taken->insert(expr.children[1].int_val);
        return;
      }
      for (const RtlExpr& ch : expr.children) {
        self(self, ch);
      }
    };
    for (size_t b = 0; b < n_blocks; ++b) {
      for (const HardRegInsnSummary& isum : res.block_summaries[b]) {
        if (!isum.valid) continue;
        auto scan_pat = [&](const RtlExpr& pat) {
          if (pat.IsSet() && pat.SetDest().IsReg() && pat.SetDest().RegNo() == 29) {
            return;
          }
          scan_sp_addr_taken(scan_sp_addr_taken, pat);
        };
        if (isum.is_sequence) {
          scan_pat(isum.head_pn.pattern);
          scan_pat(isum.slot_pn.pattern);
        } else {
          scan_pat(isum.top_pn.pattern);
        }
      }
    }
  }
  *out_effective_sp_local_limit = effective_sp_local_limit;
}

// Mirrors `calls.c:1850-1915`, `local-alloc.c:2158`: classifies computed
// pointer-address defs `(set (reg:SI a_r) (plus:SI ...))` and `$a0..$a3`
// registers read only inside `MEM` addresses.
RegMask ClassifyAddrScratchArgDef(const RtlExpr& pat, bool gp64, bool fp64) {
  if (!pat.IsSet() || !pat.SetDest().IsReg() || IsCallPattern(pat)) {
    return 0;
  }
  const int dst_r = pat.SetDest().RegNo();
  if (dst_r < 4 || dst_r > 7 || pat.SetSrc().op != RtlOp::kPlus) {
    return 0;
  }
  return HardRegBitMask(dst_r, pat.SetDest().mode, gp64, fp64) & (RegMask{0xF} << 4);
}

RegMask CollectMemAddrOnlyGprArgReads(const RtlExpr& pat, bool gp64, bool fp64) {
  if (IsCallPattern(pat)) {
    return 0;
  }
  RegMask in_mem_addr = 0;
  RegMask outside_mem_addr = 0;
  auto walk = [&](const auto& self, const RtlExpr& e, bool in_mem, bool is_set_dest) -> void {
    if (e.op == RtlOp::kSet && e.children.size() >= 2) {
      if (e.children[0].op == RtlOp::kMem) {
        self(self, e.children[0], true, false);
      } else {
        self(self, e.children[0], in_mem, true);
      }
      for (size_t k = 1; k < e.children.size(); ++k) {
        self(self, e.children[k], in_mem, false);
      }
      return;
    }
    if (e.op == RtlOp::kMem) {
      for (const RtlExpr& ch : e.children) {
        self(self, ch, true, false);
      }
      return;
    }
    if (e.IsReg() && !is_set_dest) {
      const int r = e.RegNo();
      if (r >= 4 && r <= 7) {
        const RegMask bit = HardRegBitMask(r, e.mode, gp64, fp64) & (RegMask{0xF} << 4);
        if (in_mem) {
          in_mem_addr |= bit;
        } else {
          outside_mem_addr |= bit;
        }
      }
      return;
    }
    for (const RtlExpr& ch : e.children) {
      self(self, ch, in_mem, is_set_dest);
    }
  };
  walk(walk, pat, false, false);
  return in_mem_addr & ~outside_mem_addr;
}

RegMask CloseO32ArgPrefix(RegMask args, RegMask allowed_valid, RegMask unread_args = 0) {
  RegMask out_args = args;
  const bool has_fp_lead = ((out_args & ((RegMask{1} << 44) | (RegMask{1} << 46))) != 0);
  if ((out_args & (RegMask{1} << 46)) != 0) {
    out_args |= (RegMask{1} << 44) & allowed_valid;
  }
  if ((out_args & (RegMask{1} << 7)) != 0) {
    out_args |= (RegMask{1} << 6) & allowed_valid;
    // Mirrors `config/mips/mips.c:2790-2945` (`function_arg_advance` /
    // `function_arg`): word 2 is never skipped by 64-bit alignment (`2 & 1 == 0`),
    // so an already-consumed `$a3` (word 3, not in `unread_args`) can only be
    // an argument when word 2 is occupied by `$a2` (6) or `$f14` (46). An
    // unread explicit write to `$a3` is preserved because `$a2` may be an
    // untouched passthrough incoming parameter not visible in `allowed_valid`.
    if ((out_args & ((RegMask{1} << 6) | (RegMask{1} << 46))) == 0 &&
        (unread_args & (RegMask{1} << 7)) == 0) {
      out_args &= ~(RegMask{1} << 7);
    }
  }
  if (!has_fp_lead) {
    if ((out_args & (RegMask{1} << 6)) != 0) {
      out_args |= (RegMask{1} << 5) & allowed_valid;
    }
    if ((out_args & (RegMask{1} << 5)) != 0) {
      out_args |= (RegMask{1} << 4) & allowed_valid;
    }
  }
  return out_args;
}

RegMask DeadArgMaskFromNotes(const RtlPatternAndNotes& pn, bool gp64, bool fp64) {
  RegMask dead = 0;
  for (const RtlRegNote& note : pn.reg_notes) {
    if (note.kind == RtlMachineMode::kRegDead && note.datum.IsReg()) {
      dead |= HardRegBitMask(note.datum.RegNo(), note.datum.mode, gp64, fp64) & kArgRegMask;
    }
  }
  return dead;
}

struct ArgScratchState {
  RegMask in_scratch = 0;
  RegMask out_spill_cand = 0;
  RegMask addr_scratch = 0;
  RegMask cmp_scratch = 0;
  RegMask bit_test_scratch = 0;
  RegMask loop_iv_cand = 0;
  RegMask di_pair_even = 0;
  std::array<int, 2> di_ext_odd_src_reg = {-1, -1};  // slot 0 -> $a1, slot 1 -> $a3
  bool block_has_backedge = false;
};

// Mirrors `stmt.c:4700-4900` (`expand_end_case` / `emit_case_nodes`) +
// `config/mips/mips.md` (`tablejump`): identifies switch jump-table index scale
// insns `(set dst (ashift idx (const_int 2|3)))` whose shifted output feeds a
// `jt_table_labels` table load in the same block or the immediate fallthrough
// jump-table block. Returns per-insn `$a0..$a3` masks to clear from
// `may_explicit` (retaining `must_valid` for `CloseO32ArgPrefix`).
std::vector<std::vector<RegMask>> CollectJumpTableIndexArgClears(
    const RtlControlFlowGraph& cfg, const HardRegDataflowResult& res,
    const absl::btree_set<std::string>& jt_table_labels) {
  const size_t n_blocks = cfg.rpo_blocks.size();
  std::vector<std::vector<RegMask>> clears(n_blocks);
  for (size_t b = 0; b < n_blocks; ++b) {
    clears[b].assign(res.block_summaries[b].size(), 0);
  }
  if (jt_table_labels.empty()) {
    return clears;
  }
  auto is_jt_label = [&](const RtlExpr& e) {
    return e.op == RtlOp::kLabelRef && jt_table_labels.contains(e.str_val);
  };
  auto match_jt_index_shift = [&](const RtlExpr& pat, int expected_dst) -> RegMask {
    if (!pat.IsSet() || !pat.SetDest().IsHardReg() || pat.SetDest().IsArgPointerReg() ||
        pat.SetDest().RegNo() != expected_dst) {
      return 0;
    }
    const RtlExpr& src = pat.SetSrc();
    if (src.op != RtlOp::kAshift || src.children.size() != 2 || !src.children[0].IsHardReg() ||
        src.children[0].IsArgPointerReg() || !src.children[1].IsConstInt()) {
      return 0;
    }
    const int64_t sh = src.children[1].int_val;
    if (sh != 2 && !(res.gp64 && sh == 3)) {
      return 0;
    }
    const int idx_r = src.children[0].RegNo();
    RegMask m = 0;
    if (idx_r >= 4 && idx_r <= 7) {
      m |= (RegMask{1} << idx_r);
    }
    if (expected_dst >= 4 && expected_dst <= 7) {
      m |= (RegMask{1} << expected_dst);
    }
    return m;
  };
  for (size_t b = 0; b < n_blocks; ++b) {
    if (cfg.rpo_blocks[b].addr_vec_targets.empty()) {
      continue;
    }
    const auto& bsums = res.block_summaries[b];
    RegMask jt_base_regs = 0;
    for (size_t i = 0; i < bsums.size(); ++i) {
      if (!bsums[i].valid || bsums[i].is_sequence) {
        continue;
      }
      const RtlExpr& pat = bsums[i].top_pn.pattern;
      if (!pat.IsSet()) {
        continue;
      }
      if (pat.SetDest().IsHardReg() && !pat.SetDest().IsArgPointerReg() &&
          PatternSrcContainsAnyLabelRef(pat, jt_table_labels) && !pat.SetSrc().IsMem()) {
        const int br = pat.SetDest().RegNo();
        if (br >= 0 && br < 64) {
          jt_base_regs |= (RegMask{1} << br);
        }
        continue;
      }
      const RtlExpr* plus_expr = nullptr;
      if (pat.SetSrc().IsMem() && !pat.SetSrc().children.empty() &&
          pat.SetSrc().children[0].op == RtlOp::kPlus &&
          pat.SetSrc().children[0].children.size() == 2) {
        plus_expr = &pat.SetSrc().children[0];
      } else if (pat.SetSrc().op == RtlOp::kPlus && pat.SetSrc().children.size() == 2) {
        plus_expr = &pat.SetSrc();
      }
      if (plus_expr == nullptr) {
        continue;
      }
      const RtlExpr& c0 = plus_expr->children[0];
      const RtlExpr& c1 = plus_expr->children[1];
      auto is_jt_base = [&](const RtlExpr& e) {
        return is_jt_label(e) ||
               (e.IsHardReg() && !e.IsArgPointerReg() && e.RegNo() >= 0 && e.RegNo() < 64 &&
                (jt_base_regs & (RegMask{1} << e.RegNo())) != 0);
      };
      int scaled_r = -1;
      if (c0.IsHardReg() && !c0.IsArgPointerReg() && is_jt_base(c1)) {
        scaled_r = c0.RegNo();
      } else if (c1.IsHardReg() && !c1.IsArgPointerReg() && is_jt_base(c0)) {
        scaled_r = c1.RegNo();
      }
      if (scaled_r < 0 || scaled_r >= 64) {
        continue;
      }
      bool found_def_in_b = false;
      for (size_t k = i; k > 0;) {
        --k;
        if (!bsums[k].valid || bsums[k].is_sequence) {
          continue;
        }
        if ((bsums[k].single.defs & (RegMask{1} << scaled_r)) != 0) {
          clears[b][k] |= match_jt_index_shift(bsums[k].top_pn.pattern, scaled_r);
          found_def_in_b = true;
          break;
        }
      }
      if (!found_def_in_b && b > 0 && !cfg.rpo_blocks[b].has_label &&
          !res.block_summaries[b - 1].empty()) {
        const size_t prev_last = res.block_summaries[b - 1].size() - 1;
        const HardRegInsnSummary& psum = res.block_summaries[b - 1][prev_last];
        if (psum.valid && psum.is_sequence && !psum.is_call_seq &&
            !psum.seq_slot_wrap.flags.in_struct) {
          clears[b - 1][prev_last] |= match_jt_index_shift(psum.slot_pn.pattern, scaled_r);
        } else if (psum.valid && !psum.is_sequence) {
          clears[b - 1][prev_last] |= match_jt_index_shift(psum.top_pn.pattern, scaled_r);
        }
      }
      break;
    }
  }
  return clears;
}

struct CallArgFusageContext {
  const RtlControlFlowGraph& cfg;
  const CompilationProfile* profile = nullptr;
  bool is_unoptimized = false;
  const absl::btree_set<std::string>& jt_table_labels;
  int64_t effective_sp_local_limit = 0;
  int64_t spill_sp_limit = 0;
  absl::btree_set<int64_t> addr_taken_sp_offsets;
  absl::btree_set<int64_t> proven_gpr_spill_offsets;
  bool gp64 = false;
  bool fp64 = false;

  bool ExtractLocalSpDisp(const RtlExpr& mem_expr, int64_t* out_off) const {
    if (!mem_expr.IsMem() || mem_expr.flags.volatil || mem_expr.children.empty()) {
      return false;
    }
    const auto off = ExtractStackBaseOffset(mem_expr.children[0], 29);
    if (!off.has_value() || *off < 0 || *off >= effective_sp_local_limit ||
        addr_taken_sp_offsets.contains(*off)) {
      return false;
    }
    *out_off = *off;
    return true;
  }

  RegMask ClassifyReloadScratchArgDef(const RtlExpr& pat, bool saw_call_in_block,
                                      const absl::btree_set<uint64_t>& saved_before_call) const {
    if (profile == nullptr || is_unoptimized || !pat.IsSet() || !pat.SetDest().IsReg()) {
      return 0;
    }
    const int dst_r = pat.SetDest().RegNo();
    if (dst_r < 4 || dst_r > 7) {
      return 0;
    }
    const RegMask dst_bits =
        HardRegBitMask(dst_r, pat.SetDest().mode, gp64, fp64) & (RegMask{0xF} << 4);
    const RtlExpr& src = pat.SetSrc();
    if (src.IsReg() && (src.RegNo() == 64 || src.RegNo() == 65)) {
      return dst_bits;
    }
    if (!cfg.sideband.frame_pointer_needed && effective_sp_local_limit > 0) {
      int64_t off = 0;
      if (ExtractLocalSpDisp(src, &off)) {
        const uint64_t key = (static_cast<uint64_t>(off) << 8) | static_cast<uint64_t>(dst_r);
        if (!(saw_call_in_block && saved_before_call.contains(key))) {
          return dst_bits;
        }
      }
    }
    return 0;
  }

  RegMask ClassifyOutSpillScratchDef(const RtlExpr& pat) const {
    if (proven_gpr_spill_offsets.empty() || !pat.IsSet() || !pat.SetDest().IsReg() ||
        IsCallPattern(pat)) {
      return 0;
    }
    const int dst_r = pat.SetDest().RegNo();
    const RtlExpr& src = pat.SetSrc();
    if (dst_r < 4 || dst_r > 7 || src.op == RtlOp::kReg || src.op == RtlOp::kMem) {
      return 0;
    }
    return HardRegBitMask(dst_r, pat.SetDest().mode, gp64, fp64) & (RegMask{0xF} << 4);
  }

  RegMask MatchProvenGprSpillStore(const RtlExpr& pat) const {
    if (proven_gpr_spill_offsets.empty() || !pat.IsSet() || !pat.SetSrc().IsReg()) {
      return 0;
    }
    const int s_r = pat.SetSrc().RegNo();
    const RtlExpr& dst = pat.SetDest();
    if (s_r < 4 || s_r > 7 || !dst.IsMem() || dst.flags.volatil || dst.children.size() != 1) {
      return 0;
    }
    const auto s_off = ExtractStackBaseOffset(dst.children[0], 29);
    if (s_off.has_value() && *s_off >= 0 && *s_off < spill_sp_limit &&
        proven_gpr_spill_offsets.contains(*s_off)) {
      return HardRegBitMask(s_r, pat.SetSrc().mode, gp64, fp64) & (RegMask{0xF} << 4);
    }
    return 0;
  }

  // Recognizes basic loop induction-variable updates (`loop.c:4819-4880`
  // `basic_induction_var`) allocated to an outgoing argument GPR `$a0..$a3`
  // inside a back-edge block: once consumed by the loop-exit comparison
  // (`lt/ltu/le/leu/gt/gtu/ge/geu/eq/ne` or `if_then_else`), the IV is dead on
  // the loop exit rather than an outgoing argument (`calls.c:1886-1904, 2483`).
  RegMask ClassifyLoopIvArgDef(const RtlExpr& pat, bool block_has_backedge) const {
    if (profile == nullptr || is_unoptimized || !block_has_backedge || !pat.IsSet() ||
        !pat.SetDest().IsReg() || pat.SetDest().IsArgPointerReg()) {
      return 0;
    }
    const int dst_r = pat.SetDest().RegNo();
    if (dst_r < 4 || dst_r > 7) return 0;
    const RtlExpr& src = pat.SetSrc();
    if ((src.op == RtlOp::kPlus || src.op == RtlOp::kMinus) && src.children.size() == 2 &&
        src.children[0].IsReg() && !src.children[0].IsArgPointerReg() &&
        src.children[0].RegNo() == dst_r && src.children[1].IsConstInt()) {
      return RegMask{1} << dst_r;
    }
    return 0;
  }

  static bool IsLoopExitComparePattern(const RtlExpr& pat) {
    if (!pat.IsSet()) return false;
    if (pat.SetDest().op == RtlOp::kPc && pat.SetSrc().op == RtlOp::kIfThenElse) return true;
    if (!pat.SetDest().IsReg()) return false;
    switch (pat.SetSrc().op) {
      case RtlOp::kLt:
      case RtlOp::kLtu:
      case RtlOp::kLe:
      case RtlOp::kLeu:
      case RtlOp::kGt:
      case RtlOp::kGtu:
      case RtlOp::kGe:
      case RtlOp::kGeu:
      case RtlOp::kEq:
      case RtlOp::kNe:
        return true;
      default:
        return false;
    }
  }

  // Mirrors `config/mips/mips.c:1734-2030` (`gen_int_relational` /
  // `gen_conditional_branch`) and `config/mips/mips.md:458-770, 4853-5440`
  // (`adddi3`/`subdi3` carry/borrow + `s<cond>`): MIPS lowers relational
  // comparisons and multi-word carry/borrow bits into a GPR `s<cond>` setcc.
  // When `local_alloc` assigns that temporary to `$a0..$a3` and a subsequent
  // non-copy instruction consumes it, clear `*may_explicit` (while retaining
  // `*must_valid` for `CloseO32ArgPrefix`).
  RegMask ClassifyCmpScratchArgDef(const RtlExpr& pat) const {
    if (profile == nullptr || is_unoptimized || !pat.IsSet() || !pat.SetDest().IsReg() ||
        pat.SetDest().IsArgPointerReg()) {
      return 0;
    }
    const int dst_r = pat.SetDest().RegNo();
    if (dst_r < 4 || dst_r > 7 || !IsLoopExitComparePattern(pat)) {
      return 0;
    }
    return RegMask{1} << dst_r;
  }

  // Mirrors `dojump.c:520-580` (`do_jump` `case BIT_AND_EXPR`): a single-bit
  // flag mask `(set a_r (and ... (const_int 1<<k)))` consumed directly by a
  // zero-compare conditional branch `(if_then_else (eq|ne a_r 0) ...)` is a
  // boolean branch temporary, so clear `*may_explicit` (retaining
  // `*must_valid` for `CloseO32ArgPrefix`).
  RegMask ClassifyBitTestScratchArgDef(const RtlExpr& pat) const {
    if (profile == nullptr || is_unoptimized || !pat.IsSet() || !pat.SetDest().IsReg() ||
        pat.SetDest().IsArgPointerReg()) {
      return 0;
    }
    const int dst_r = pat.SetDest().RegNo();
    const RtlExpr& src = pat.SetSrc();
    if (dst_r < 4 || dst_r > 7 || src.op != RtlOp::kAnd || src.children.size() != 2 ||
        !src.children[1].IsConstInt()) {
      return 0;
    }
    const int64_t mask = src.children[1].int_val;
    if (mask <= 0 || (mask & (mask - 1)) != 0) {
      return 0;
    }
    return RegMask{1} << dst_r;
  }

  static bool IsZeroCompareCondBranchPattern(const RtlExpr& pat) {
    if (!pat.IsSet() || pat.SetDest().op != RtlOp::kPc || pat.SetSrc().op != RtlOp::kIfThenElse ||
        pat.SetSrc().children.empty()) {
      return false;
    }
    const RtlExpr& cond = pat.SetSrc().children[0];
    return (cond.op == RtlOp::kEq || cond.op == RtlOp::kNe) && cond.children.size() == 2 &&
           cond.children[1].IsConstInt() && cond.children[1].int_val == 0;
  }

  // Mirrors `caller-save.c:455-463, 536-543` (`save_call_clobbered_regs` +
  // `set_reg_live`): a genuine caller-save store `(set [sp+off] (reg r))` is
  // never followed by a redefinition of `r` before the `CALL_INSN`, and any
  // post-call write to `r` that is not restoring `(off, r)` from
  // `active_call_saves` clears `hard_regs_saved[r]` / `hard_regs_need_restore[r]`.
  void InvalidateSavedArgSlotsOnDef(RegMask def_mask, const RtlExpr& pat, bool saw_call,
                                    absl::btree_set<uint64_t>* pending_saves,
                                    absl::btree_set<uint64_t>* active_call_saves) const {
    const RegMask arg_defs = def_mask & (RegMask{0xF} << 4);
    if (arg_defs == 0) {
      return;
    }
    std::optional<uint64_t> restored_key;
    if (saw_call && !cfg.sideband.frame_pointer_needed && effective_sp_local_limit > 0 &&
        pat.IsSet() && pat.SetDest().IsReg()) {
      const int dst_r = pat.SetDest().RegNo();
      int64_t off = 0;
      if (dst_r >= 4 && dst_r <= 7 && ExtractLocalSpDisp(pat.SetSrc(), &off)) {
        const uint64_t key = (static_cast<uint64_t>(off) << 8) | static_cast<uint64_t>(dst_r);
        if (active_call_saves->contains(key)) {
          restored_key = key;
        }
      }
    }
    for (auto it = pending_saves->begin(); it != pending_saves->end();) {
      const int saved_r = static_cast<int>(*it & 0xFFu);
      if ((arg_defs & (RegMask{1} << saved_r)) != 0) {
        it = pending_saves->erase(it);
      } else {
        ++it;
      }
    }
    if (saw_call) {
      for (auto it = active_call_saves->begin(); it != active_call_saves->end();) {
        const int saved_r = static_cast<int>(*it & 0xFFu);
        if ((arg_defs & (RegMask{1} << saved_r)) != 0 &&
            (!restored_key.has_value() || *restored_key != *it)) {
          it = active_call_saves->erase(it);
        } else {
          ++it;
        }
      }
    }
  }

  void StepArgElem(const HardRegElemSummary& e, const RtlPatternAndNotes& pn,
                   bool* saw_call_in_block, absl::btree_set<uint64_t>* pending_saves,
                   absl::btree_set<uint64_t>* active_call_saves, RegMask* must_valid,
                   RegMask* may_explicit, RegMask* may_unread_explicit,
                   ArgScratchState* active_scratch, RegMask* local_unread = nullptr,
                   RegMask jt_index_clear_mask = 0) const {
    if (e.is_call) {
      *saw_call_in_block = true;
      active_call_saves->insert(pending_saves->begin(), pending_saves->end());
      pending_saves->clear();
      *must_valid = 0;
      *may_explicit = 0;
      *may_unread_explicit = 0;
      if (local_unread != nullptr) *local_unread = 0;
      const bool keep_be = active_scratch->block_has_backedge;
      *active_scratch = {.block_has_backedge = keep_be};
      return;
    }
    if (pn.pattern.op == RtlOp::kNote) {
      return;
    }
    if (is_unoptimized && (e.defs & ((RegMask{1} << 29) | (RegMask{1} << 30))) != 0) {
      *must_valid = 0;
      *may_explicit = 0;
      *may_unread_explicit = 0;
      if (local_unread != nullptr) *local_unread = 0;
      const bool keep_be = active_scratch->block_has_backedge;
      *active_scratch = {.block_has_backedge = keep_be};
      return;
    }
    if (!is_unoptimized && !cfg.sideband.frame_pointer_needed &&
        cfg.sideband.frame_size_bytes > 0 && pn.pattern.IsSet() && pn.pattern.SetSrc().IsReg()) {
      const int s_r = pn.pattern.SetSrc().RegNo();
      int64_t s_off = 0;
      if (s_r >= 4 && s_r <= 7 && ExtractLocalSpDisp(pn.pattern.SetDest(), &s_off)) {
        pending_saves->insert((static_cast<uint64_t>(s_off) << 8) | static_cast<uint64_t>(s_r));
      }
    }
    const bool is_jt_base_set = PatternSrcContainsAnyLabelRef(pn.pattern, jt_table_labels);
    const RegMask arg_explicit_sets =
        is_jt_base_set ? RegMask{0} : (e.explicit_sets & ~jt_index_clear_mask);
    const RegMask dead_notes = DeadArgMaskFromNotes(pn, gp64, fp64) & ~arg_explicit_sets;
    RegMask clobbered = (e.defs & ~arg_explicit_sets) | dead_notes;
    if (!fp64) {
      for (int even_fpr : {44, 46}) {
        if ((arg_explicit_sets & (RegMask{1} << even_fpr)) != 0 &&
            (arg_explicit_sets & (RegMask{1} << (even_fpr + 1))) == 0) {
          clobbered |= (RegMask{1} << (even_fpr + 1));
        }
      }
    }
    // Mirrors `config/mips/mips.h:1255-1258` (`HARD_REGNO_NREGS`) +
    // `config/mips/mips.c:2925-2929` (`function_arg` `case DImode`): in 32-bit
    // O32 (`!gp64`), a `DImode` value occupies an aligned GPR pair `($a0/$a1)`
    // or `($a2/$a3)`. A subsequent single-word overwrite of the even half
    // destroys that 64-bit value, so the stale odd half cannot survive as an
    // independent trailing call argument register.
    RegMask di_subreg_dest_even = 0;
    if (!gp64 && pn.pattern.IsSet() && pn.pattern.SetDest().op == RtlOp::kSubreg &&
        !pn.pattern.SetDest().children.empty() && pn.pattern.SetDest().children[0].IsHardReg() &&
        pn.pattern.SetDest().children[0].mode == RtlMachineMode::kDi) {
      const int dr = pn.pattern.SetDest().children[0].RegNo();
      if (dr == 4 || dr == 6) {
        di_subreg_dest_even = RegMask{1} << dr;
      }
    }
    if (!gp64) {
      // Mirrors `optabs.c:2485-2526` (`extendsidi2` / `extendhidi2` /
      // `extendqidi2`): before `RestoreStage0DbrNoConflictExtendClobbers` wraps
      // `(subreg:SI (reg:DI even_gpr) 1/0)`, an `extendsidi2` into `($a0/$a1)`
      // or `($a2/$a3)` writes `odd_gpr` from `x` (or `(ashiftrt:SI x 16|24)`)
      // and then sign-fills `even_gpr = (ashiftrt:SI x 31)`. Track `x` so the
      // sign-fill marks `di_pair_even` without clobbering `odd_gpr`.
      for (int idx = 0; idx < 2; ++idx) {
        const int even_gpr = (idx == 0) ? 4 : 6;
        const int odd_gpr = even_gpr + 1;
        const RegMask even_bit = RegMask{1} << even_gpr;
        const RegMask odd_bit = RegMask{1} << odd_gpr;
        if (pn.pattern.IsSet() && pn.pattern.SetDest().IsHardReg() &&
            pn.pattern.SetDest().mode == RtlMachineMode::kSi &&
            pn.pattern.SetDest().RegNo() == even_gpr &&
            pn.pattern.SetSrc().op == RtlOp::kAshiftrt &&
            pn.pattern.SetSrc().children.size() == 2 &&
            pn.pattern.SetSrc().children[0].IsHardReg() &&
            pn.pattern.SetSrc().children[1].IsConstInt() &&
            pn.pattern.SetSrc().children[1].int_val == 31 &&
            active_scratch->di_ext_odd_src_reg[idx] == pn.pattern.SetSrc().children[0].RegNo()) {
          di_subreg_dest_even |= even_bit;
        }
        if ((active_scratch->di_pair_even & even_bit) != 0 &&
            (di_subreg_dest_even & even_bit) == 0 && (arg_explicit_sets & even_bit) != 0 &&
            (arg_explicit_sets & odd_bit) == 0) {
          clobbered |= odd_bit;
        }
      }
    }
    *must_valid = ((*must_valid & ~clobbered) | (arg_explicit_sets & kArgRegMask)) & kArgRegMask;
    if (profile != nullptr) {
      const RegMask read_without_set = (e.uses & kArgRegMask) & ~arg_explicit_sets;
      *may_unread_explicit &= ~read_without_set;
      if (local_unread != nullptr) *local_unread &= ~read_without_set;
      if (is_unoptimized) {
        *must_valid &= ~read_without_set;
        *may_explicit &= ~read_without_set;
      } else {
        const RegMask spill_st_reg = MatchProvenGprSpillStore(pn.pattern);
        const RegMask addr_only_read =
            CollectMemAddrOnlyGprArgReads(pn.pattern, gp64, fp64) & read_without_set;
        const RegMask consumed_iv = IsLoopExitComparePattern(pn.pattern)
                                        ? (active_scratch->loop_iv_cand & read_without_set)
                                        : RegMask{0};
        const bool is_reg_copy = pn.pattern.IsSet() && pn.pattern.SetSrc().IsReg();
        const RegMask consumed_cmp_scratch =
            !is_reg_copy ? (active_scratch->cmp_scratch & read_without_set) : RegMask{0};
        const RegMask consumed_bit_test =
            IsZeroCompareCondBranchPattern(pn.pattern)
                ? (active_scratch->bit_test_scratch & read_without_set)
                : RegMask{0};
        const RegMask consumed_scratch = (active_scratch->in_scratch & read_without_set) |
                                         (active_scratch->out_spill_cand & spill_st_reg) |
                                         consumed_iv;
        const RegMask consumed_addr_scratch = active_scratch->addr_scratch & addr_only_read;
        *must_valid &= ~consumed_scratch;
        *may_explicit &= ~(consumed_scratch | consumed_addr_scratch | consumed_cmp_scratch |
                           consumed_bit_test | jt_index_clear_mask);
        *may_unread_explicit &= ~jt_index_clear_mask;
        if (local_unread != nullptr) *local_unread &= ~jt_index_clear_mask;
        active_scratch->in_scratch &= ~read_without_set;
        active_scratch->out_spill_cand &= ~read_without_set;
        active_scratch->addr_scratch &= ~read_without_set;
        active_scratch->cmp_scratch &= ~read_without_set;
        active_scratch->bit_test_scratch &= ~read_without_set;
        active_scratch->loop_iv_cand &= ~read_without_set;
      }
    }
    active_scratch->in_scratch &= ~(clobbered | arg_explicit_sets);
    active_scratch->out_spill_cand &= ~(clobbered | arg_explicit_sets);
    active_scratch->addr_scratch &= ~(clobbered | arg_explicit_sets);
    active_scratch->cmp_scratch &= ~(clobbered | arg_explicit_sets);
    active_scratch->bit_test_scratch &= ~(clobbered | arg_explicit_sets);
    active_scratch->loop_iv_cand &= ~(clobbered | arg_explicit_sets);
    if (!gp64) {
      for (int idx = 0; idx < 2; ++idx) {
        const int even_gpr = (idx == 0) ? 4 : 6;
        const int odd_gpr = even_gpr + 1;
        const RegMask even_bit = RegMask{1} << even_gpr;
        const RegMask odd_bit = RegMask{1} << odd_gpr;
        const RegMask pair_mask = even_bit | odd_bit;
        if (active_scratch->di_ext_odd_src_reg[idx] >= 0 &&
            ((e.defs | clobbered) & (RegMask{1} << active_scratch->di_ext_odd_src_reg[idx])) != 0) {
          active_scratch->di_ext_odd_src_reg[idx] = -1;
        }
        if (((clobbered | arg_explicit_sets) & odd_bit) != 0) {
          active_scratch->di_ext_odd_src_reg[idx] = -1;
          if (pn.pattern.IsSet() && pn.pattern.SetDest().IsHardReg() &&
              pn.pattern.SetDest().mode == RtlMachineMode::kSi &&
              pn.pattern.SetDest().RegNo() == odd_gpr) {
            const RtlExpr& s = pn.pattern.SetSrc();
            if (s.IsHardReg() && s.mode == RtlMachineMode::kSi) {
              active_scratch->di_ext_odd_src_reg[idx] = s.RegNo();
            } else if (s.op == RtlOp::kAshiftrt && s.children.size() == 2 &&
                       s.children[0].IsHardReg() && s.children[1].IsConstInt() &&
                       (s.children[1].int_val == 16 || s.children[1].int_val == 24)) {
              active_scratch->di_ext_odd_src_reg[idx] = s.children[0].RegNo();
            }
          }
        }
        if (((clobbered | arg_explicit_sets) & pair_mask) != 0 &&
            (di_subreg_dest_even & even_bit) == 0) {
          active_scratch->di_pair_even &= ~even_bit;
        }
        if ((arg_explicit_sets & pair_mask) == pair_mask || (di_subreg_dest_even & even_bit) != 0) {
          active_scratch->di_pair_even |= even_bit;
        }
      }
    }
    active_scratch->in_scratch |=
        ClassifyReloadScratchArgDef(pn.pattern, *saw_call_in_block, *active_call_saves);
    InvalidateSavedArgSlotsOnDef(e.defs | arg_explicit_sets, pn.pattern, *saw_call_in_block,
                                 pending_saves, active_call_saves);
    active_scratch->out_spill_cand |= ClassifyOutSpillScratchDef(pn.pattern);
    active_scratch->addr_scratch |= ClassifyAddrScratchArgDef(pn.pattern, gp64, fp64);
    active_scratch->cmp_scratch |= ClassifyCmpScratchArgDef(pn.pattern);
    active_scratch->bit_test_scratch |= ClassifyBitTestScratchArgDef(pn.pattern);
    active_scratch->loop_iv_cand |=
        ClassifyLoopIvArgDef(pn.pattern, active_scratch->block_has_backedge);
    *may_explicit =
        ((*may_explicit & ~clobbered) | (arg_explicit_sets & kArgRegMask)) & kArgRegMask;
    *may_unread_explicit =
        ((*may_unread_explicit & ~clobbered) | (arg_explicit_sets & kArgRegMask)) & kArgRegMask;
    if (local_unread != nullptr) {
      *local_unread =
          ((*local_unread & ~clobbered) | (arg_explicit_sets & kArgRegMask)) & kArgRegMask;
    }
  }
};

// Phase 1 of `RefineCallArgumentFusageAcrossCfg`: applies exact `optabs.c` /
// `expr.c` argument masks to unannotated compiler runtime calls.
void ApplyKnownLibcallArgMasks(const CompilationProfile* profile, HardRegDataflowResult* res) {
  for (auto& blk_sums : res->block_summaries) {
    for (HardRegInsnSummary& isum : blk_sums) {
      if (!isum.valid) continue;
      auto apply_one = [&](HardRegElemSummary* call_elem, const RtlPatternAndNotes& call_pn) {
        if (call_pn.has_explicit_call_fusage) {
          return;
        }
        const std::optional<RegMask> known_mask = LookupKnownGccLibcallArgMask(
            ExtractCalleeSymbolRef(call_pn.pattern), res->gp64, res->fp64, profile);
        if (!known_mask.has_value()) {
          return;
        }
        HardRegElemSummary direct_only;
        AnalyzeHardRegPatternAst(call_pn.pattern, res->gp64, res->fp64, &direct_only);
        call_elem->arg_fusage_uses = *known_mask;
        call_elem->uses = direct_only.uses | *known_mask;
      };
      if (isum.is_sequence && isum.is_call_seq) {
        apply_one(&isum.head, isum.head_pn);
      } else if (!isum.is_sequence && isum.single.is_call) {
        apply_one(&isum.single, isum.top_pn);
      }
    }
  }
}

// Phase 2 of `RefineCallArgumentFusageAcrossCfg`: computes incoming parameter
// registers at Block 0 via backward non-call read reachability and checks for
// Block-0 forwarded incoming explicit arguments.
RegMask ComputeIncomingParamArgRegs(const RtlControlFlowGraph& cfg,
                                    const HardRegDataflowResult& res,
                                    const std::vector<bool>& arg_reachable,
                                    const CompilationProfile* profile, bool is_unoptimized,
                                    RegMask* out_b0_forwarded_explicit) {
  const size_t n_blocks = cfg.rpo_blocks.size();
  std::vector<RegMask> noncall_arg_in(n_blocks, 0);
  auto step_noncall_bwd = [](const HardRegElemSummary& e, RegMask cur) -> RegMask {
    if (e.is_call) {
      return 0;
    }
    return ((cur & ~(e.defs | e.explicit_sets)) | (e.uses & kArgRegMask)) & kArgRegMask;
  };
  bool changed_nc = true;
  while (changed_nc) {
    changed_nc = false;
    for (size_t rev = n_blocks; rev > 0; --rev) {
      const size_t b = rev - 1;
      RegMask cur = 0;
      for (size_t sb : cfg.rpo_blocks[b].successors) {
        if (sb < n_blocks) {
          cur |= noncall_arg_in[sb];
        }
      }
      for (auto it = res.block_summaries[b].rbegin(); it != res.block_summaries[b].rend(); ++it) {
        if (!it->valid) continue;
        if (it->is_sequence) {
          if (it->is_call_seq) {
            cur = step_noncall_bwd(it->slot, step_noncall_bwd(it->head, cur));
          } else if (it->is_annulled_target_seq && b + 1 < n_blocks &&
                     std::find(cfg.rpo_blocks[b].successors.begin(),
                               cfg.rpo_blocks[b].successors.end(),
                               b + 1) != cfg.rpo_blocks[b].successors.end()) {
            RegMask taken_nc = 0;
            for (size_t sb : cfg.rpo_blocks[b].successors) {
              if (sb != b + 1 && sb < n_blocks) {
                taken_nc |= noncall_arg_in[sb];
              }
            }
            cur = step_noncall_bwd(it->head,
                                   step_noncall_bwd(it->slot, taken_nc) | noncall_arg_in[b + 1]);
          } else {
            cur = step_noncall_bwd(it->head, step_noncall_bwd(it->slot, cur));
          }
        } else {
          cur = step_noncall_bwd(it->single, cur);
        }
      }
      if (cur != noncall_arg_in[b]) {
        noncall_arg_in[b] = cur;
        changed_nc = true;
      }
    }
  }
  const RegMask incoming_param_regs = CloseO32ArgPrefix(noncall_arg_in[0], kArgRegMask);
  *out_b0_forwarded_explicit = 0;
  if (is_unoptimized || profile == nullptr || n_blocks == 0 || incoming_param_regs == 0) {
    return incoming_param_regs;
  }

  bool any_reachable_call = false;
  RegMask noncall_reads_outside_b0 = 0;
  RegMask all_reads_outside_b0 = 0;
  for (size_t b = 0; b < n_blocks; ++b) {
    if (!arg_reachable[b]) continue;
    for (const HardRegInsnSummary& isum : res.block_summaries[b]) {
      if (!isum.valid) continue;
      auto scan_e = [&](const HardRegElemSummary& e) {
        if (e.is_call) {
          any_reachable_call = true;
        } else if (b > 0) {
          noncall_reads_outside_b0 |= (e.uses & kArgRegMask);
          all_reads_outside_b0 |= e.uses;
        }
      };
      if (isum.is_sequence) {
        scan_e(isum.head);
        scan_e(isum.slot);
      } else {
        scan_e(isum.single);
      }
    }
  }
  if (!any_reachable_call) {
    return incoming_param_regs;
  }

  struct B0Step {
    const HardRegElemSummary* esum = nullptr;
    const RtlPatternAndNotes* pn = nullptr;
  };
  std::vector<B0Step> b0_steps;
  for (const HardRegInsnSummary& isum : res.block_summaries[0]) {
    if (!isum.valid) continue;
    if (isum.is_sequence) {
      if (isum.is_call_seq) {
        b0_steps.push_back({&isum.slot, &isum.slot_pn});
        b0_steps.push_back({&isum.head, &isum.head_pn});
      } else {
        b0_steps.push_back({&isum.head, &isum.head_pn});
        if (!isum.seq_slot_wrap.flags.in_struct) {
          b0_steps.push_back({&isum.slot, &isum.slot_pn});
        }
      }
    } else {
      b0_steps.push_back({&isum.single, &isum.top_pn});
    }
  }

  for (int arg_r = 4; arg_r <= 7; ++arg_r) {
    const RegMask arg_bit = (RegMask{1} << arg_r);
    if ((incoming_param_regs & arg_bit) == 0 || (noncall_reads_outside_b0 & arg_bit) != 0) {
      continue;
    }
    bool modified_in_b0 = false;
    size_t first_call_s = b0_steps.size();
    size_t last_read_s = b0_steps.size();
    for (size_t s = 0; s < b0_steps.size(); ++s) {
      if (b0_steps[s].esum->is_call) {
        if (first_call_s == b0_steps.size()) first_call_s = s;
        continue;
      }
      if ((b0_steps[s].esum->defs & arg_bit) != 0) {
        modified_in_b0 = true;
        break;
      }
      if ((b0_steps[s].esum->uses & arg_bit) != 0) {
        last_read_s = s;
      }
    }
    if (modified_in_b0 || last_read_s >= first_call_s) {
      continue;
    }
    const RtlExpr& pat = b0_steps[last_read_s].pn->pattern;
    if (!pat.IsSet() || !pat.SetDest().IsReg() || pat.SetDest().IsArgPointerReg() ||
        pat.SetDest().flags.integrated) {
      continue;
    }
    const int dst_r = pat.SetDest().RegNo();
    const RtlMachineMode dm = pat.SetDest().mode;
    const bool word_or_subword_int = dm == RtlMachineMode::kQi || dm == RtlMachineMode::kHi ||
                                     dm == RtlMachineMode::kSi ||
                                     (res.gp64 && dm == RtlMachineMode::kDi);
    if (!word_or_subword_int || dst_r == arg_r || dst_r < 3 ||
        (dst_r > 15 && dst_r != 24 && dst_r != 25)) {
      continue;
    }
    const RtlExpr& rhs = pat.SetSrc();
    if (rhs.op == RtlOp::kMult || rhs.children.empty() || !rhs.children[0].IsReg() ||
        rhs.children[0].RegNo() != arg_r || rhs.children[0].mode != dm) {
      continue;
    }
    const RegMask dst_bit = (RegMask{1} << dst_r);
    if ((incoming_param_regs & dst_bit) != 0) {
      continue;
    }
    bool dst_touched_before = false;
    for (size_t s = 0; s < last_read_s; ++s) {
      if (((b0_steps[s].esum->defs | b0_steps[s].esum->uses) & dst_bit) != 0) {
        dst_touched_before = true;
        break;
      }
    }
    bool dst_used_in_call_or_copy = false;
    bool dst_redefined_in_b0 = false;
    for (size_t s = last_read_s + 1; s < b0_steps.size(); ++s) {
      if (b0_steps[s].esum->is_call && (b0_steps[s].esum->uses & dst_bit) != 0) {
        dst_used_in_call_or_copy = true;
        break;
      }
      const RtlExpr& sp = b0_steps[s].pn->pattern;
      if (sp.IsSet() && sp.SetDest().IsReg() && sp.SetSrc().IsReg() &&
          sp.SetSrc().RegNo() == dst_r) {
        dst_used_in_call_or_copy = true;
        break;
      }
      if ((b0_steps[s].esum->defs & dst_bit) != 0) {
        dst_redefined_in_b0 = true;
        break;
      }
    }
    if (!dst_touched_before && !dst_used_in_call_or_copy &&
        (dst_redefined_in_b0 || (all_reads_outside_b0 & dst_bit) == 0)) {
      *out_b0_forwarded_explicit |= arg_bit;
    }
  }
  return incoming_param_regs;
}

// Phase 3 of `RefineCallArgumentFusageAcrossCfg`: prunes intra-block reload
// scratch writes into `$a0..$a3` that are consumed before an unannotated call.
void PruneIntraBlockReloadScratchCallArgs(const CallArgFusageContext& ctx,
                                          HardRegDataflowResult* res) {
  if (ctx.profile == nullptr || ctx.is_unoptimized) {
    return;
  }
  const size_t n_blocks = ctx.cfg.rpo_blocks.size();
  for (size_t b = 0; b < n_blocks; ++b) {
    bool saw_call = false;
    absl::btree_set<uint64_t> pending_saves;
    absl::btree_set<uint64_t> active_call_saves;
    RegMask active_scratch = 0;
    RegMask active_out_spill_cand = 0;
    RegMask active_cmp_scratch = 0;
    RegMask consumed_scratch = 0;
    auto prune_elem = [&](HardRegElemSummary* e, const RtlPatternAndNotes& pn) {
      if (e->is_call) {
        if (!pn.has_explicit_call_fusage &&
            !LookupKnownGccLibcallArgMask(ExtractCalleeSymbolRef(pn.pattern), res->gp64, res->fp64,
                                          ctx.profile)
                 .has_value() &&
            consumed_scratch != 0) {
          const RegMask dead_on_call = DeadArgMaskFromNotes(pn, res->gp64, res->fp64);
          const RegMask drop = consumed_scratch & ~dead_on_call;
          if (drop != 0) {
            HardRegElemSummary direct_only;
            AnalyzeHardRegPatternAst(pn.pattern, res->gp64, res->fp64, &direct_only);
            e->arg_fusage_uses &= ~drop;
            e->uses = (e->uses & ~drop) | (direct_only.uses & drop) | e->arg_fusage_uses;
          }
        }
        saw_call = true;
        active_call_saves.insert(pending_saves.begin(), pending_saves.end());
        pending_saves.clear();
        active_scratch = 0;
        active_out_spill_cand = 0;
        active_cmp_scratch = 0;
        consumed_scratch = 0;
        return;
      }
      if (pn.pattern.op == RtlOp::kNote) {
        return;
      }
      if (!ctx.cfg.sideband.frame_pointer_needed && ctx.cfg.sideband.frame_size_bytes > 0 &&
          pn.pattern.IsSet() && pn.pattern.SetSrc().IsReg()) {
        const int s_r = pn.pattern.SetSrc().RegNo();
        int64_t s_off = 0;
        if (s_r >= 4 && s_r <= 7 && ctx.ExtractLocalSpDisp(pn.pattern.SetDest(), &s_off)) {
          pending_saves.insert((static_cast<uint64_t>(s_off) << 8) | static_cast<uint64_t>(s_r));
        }
      }
      const bool is_jt_base_set = PatternSrcContainsAnyLabelRef(pn.pattern, ctx.jt_table_labels);
      const RegMask arg_explicit_sets = is_jt_base_set ? RegMask{0} : e->explicit_sets;
      const RegMask read_without_set = (e->uses & kArgRegMask) & ~arg_explicit_sets;
      const RegMask spill_st_reg = ctx.MatchProvenGprSpillStore(pn.pattern);
      const bool is_reg_copy = pn.pattern.IsSet() && pn.pattern.SetSrc().IsReg();
      consumed_scratch &= ~(read_without_set & ~spill_st_reg);
      consumed_scratch |= (active_scratch & read_without_set) |
                          (active_out_spill_cand & spill_st_reg) |
                          (!is_reg_copy ? (active_cmp_scratch & read_without_set) : RegMask{0});
      active_scratch &= ~(read_without_set | e->defs | arg_explicit_sets);
      active_out_spill_cand &= ~(read_without_set | e->defs | arg_explicit_sets);
      active_cmp_scratch &= ~(read_without_set | e->defs | arg_explicit_sets);
      consumed_scratch &= ~(e->defs | arg_explicit_sets);
      active_scratch |= ctx.ClassifyReloadScratchArgDef(pn.pattern, saw_call, active_call_saves);
      ctx.InvalidateSavedArgSlotsOnDef(e->defs | arg_explicit_sets, pn.pattern, saw_call,
                                       &pending_saves, &active_call_saves);
      active_out_spill_cand |= ctx.ClassifyOutSpillScratchDef(pn.pattern);
      active_cmp_scratch |= ctx.ClassifyCmpScratchArgDef(pn.pattern);
    };
    for (HardRegInsnSummary& isum : res->block_summaries[b]) {
      if (!isum.valid) continue;
      if (isum.is_sequence) {
        if (isum.is_call_seq) {
          prune_elem(&isum.slot, isum.slot_pn);
          prune_elem(&isum.head, isum.head_pn);
        } else {
          prune_elem(&isum.head, isum.head_pn);
          prune_elem(&isum.slot, isum.slot_pn);
        }
      } else {
        prune_elem(&isum.single, isum.top_pn);
      }
    }
  }
}

// Enforces `config/mips/mips.h:1633` (`#define ABI_64BIT 0`) and
// `config/mips/mips.c:2790-2945` (`function_arg_advance` / `function_arg`)
// word-slot mutual exclusion between leading FPR arguments (`$f12` = 44,
// `$f14` = 46) and GPR argument registers (`$a0..$a3` = 4..7). Ranks
// conflicting definitions by 3-tier unread freshness (`local_unread >
// interblock_unread > already_consumed`) so intra-block outgoing-argument setup
// dominates speculative predecessor delay-slot writes (`reorg.c:3025-3115`).
RegMask ResolveMipsFprGprCallArgExclusivity(RegMask candidate, RegMask cur_unread,
                                            RegMask cur_local_unread, bool gp64, bool fp64) {
  auto tier_of = [&](RegMask bits) -> int {
    if ((cur_local_unread & bits) != 0) return 2;
    if ((cur_unread & bits) != 0) return 1;
    return 0;
  };
  constexpr RegMask kAllFprArgs = RegMask{0xF} << 44;
  constexpr RegMask kF12Bits = (RegMask{1} << 44) | (RegMask{1} << 45);
  constexpr RegMask kF14Bits = (RegMask{1} << 46) | (RegMask{1} << 47);

  if ((candidate & (RegMask{1} << 44)) != 0) {
    const bool f12_df_o32 = !gp64 && !fp64 && (candidate & (RegMask{1} << 45)) != 0;
    const RegMask f12_gpr_conflict =
        candidate & ((RegMask{1} << 4) | (f12_df_o32 ? (RegMask{1} << 5) : RegMask{0}));
    if (f12_gpr_conflict != 0) {
      const int f12_tier = tier_of(kF12Bits & candidate);
      int max_gpr_tier = 0;
      for (int r : {4, 5}) {
        if ((f12_gpr_conflict & (RegMask{1} << r)) != 0) {
          max_gpr_tier = std::max(max_gpr_tier, tier_of(RegMask{1} << r));
        }
      }
      if (f12_tier > max_gpr_tier) {
        candidate &= ~f12_gpr_conflict;
      } else {
        candidate &= ~kAllFprArgs;
        return candidate;
      }
    }
  }

  if ((candidate & (RegMask{1} << 46)) != 0) {
    // Under `mips.h:1633` (`ABI_64BIT == 0`) and `mips.c:2872-2899`, `$f14` (46)
    // is always forbidden whenever `$f12` was not selected
    // (`cum->gp_reg_found || cum->arg_number >= 2`), regardless of `gp64`.
    if ((candidate & (RegMask{1} << 44)) == 0) {
      candidate &= ~kF14Bits;
      return candidate;
    }
    const bool f12_df_o32 = !gp64 && !fp64 && (candidate & (RegMask{1} << 45)) != 0;
    const bool f14_df = !fp64 && (candidate & (RegMask{1} << 47)) != 0;
    const bool f14_df_o32 = !gp64 && f14_df;
    RegMask f14_excl_gprs = (RegMask{1} << 4) | (RegMask{1} << 5);
    if (f14_df || f12_df_o32) {
      f14_excl_gprs |= (RegMask{1} << 6) | (f14_df_o32 ? (RegMask{1} << 7) : RegMask{0});
    }
    const RegMask f14_gpr_conflict = candidate & f14_excl_gprs;
    if (f14_gpr_conflict != 0) {
      const int f14_tier = tier_of(kF14Bits & candidate);
      int max_gpr_tier = 0;
      for (int r = 4; r <= 7; ++r) {
        if ((f14_gpr_conflict & (RegMask{1} << r)) != 0) {
          max_gpr_tier = std::max(max_gpr_tier, tier_of(RegMask{1} << r));
        }
      }
      if (f14_tier > max_gpr_tier) {
        candidate &= ~f14_gpr_conflict;
      } else {
        candidate &= ~kF14Bits;
      }
    }
  }
  return candidate;
}

// Phase 4 of `RefineCallArgumentFusageAcrossCfg`: forward inter-block dataflow
// + two-pass per-callee call-site `CALL_INSN_FUNCTION_USAGE` synthesis.
void SolveInterBlockCallFusage(const CallArgFusageContext& ctx,
                               const std::vector<bool>& arg_reachable, RegMask incoming_param_regs,
                               RegMask b0_forwarded_incoming_explicit,
                               const std::vector<std::vector<uint64_t>>& caller_saved_arg_masks,
                               HardRegDataflowResult* res) {
  const size_t n_blocks = ctx.cfg.rpo_blocks.size();
  const std::vector<std::vector<RegMask>> jt_index_clears =
      (!ctx.is_unoptimized && ctx.profile != nullptr)
          ? CollectJumpTableIndexArgClears(ctx.cfg, *res, ctx.jt_table_labels)
          : std::vector<std::vector<RegMask>>{};
  auto jt_clear_at = [&](size_t b, size_t i) -> RegMask {
    return (b < jt_index_clears.size() && i < jt_index_clears[b].size()) ? jt_index_clears[b][i]
                                                                         : RegMask{0};
  };
  constexpr RegMask kDiArgPairEvenMask = (RegMask{1} << 4) | (RegMask{1} << 6);
  std::vector<RegMask> must_valid_in(n_blocks, ctx.is_unoptimized ? RegMask{0} : kArgRegMask);
  std::vector<RegMask> may_explicit_in(n_blocks, 0);
  std::vector<RegMask> may_unread_in(n_blocks, 0);
  std::vector<RegMask> must_di_pair_in(n_blocks, 0);
  std::vector<bool> has_arg_init(n_blocks, ctx.is_unoptimized);
  if (!ctx.is_unoptimized && ctx.profile != nullptr && n_blocks > 0 && incoming_param_regs != 0) {
    must_valid_in[0] = incoming_param_regs;
    may_explicit_in[0] = b0_forwarded_incoming_explicit;
    has_arg_init[0] = true;
  }

  bool changed_arg_fwd = !ctx.is_unoptimized;
  while (changed_arg_fwd) {
    changed_arg_fwd = false;
    std::vector<RegMask> next_valid_in(n_blocks, kArgRegMask);
    std::vector<RegMask> next_explicit_in(n_blocks, 0);
    std::vector<RegMask> next_unread_in(n_blocks, 0);
    std::vector<RegMask> next_di_pair_in(n_blocks, kDiArgPairEvenMask);
    std::vector<bool> next_init(n_blocks, false);
    next_valid_in[0] = incoming_param_regs;
    next_explicit_in[0] = b0_forwarded_incoming_explicit;
    next_di_pair_in[0] = 0;
    next_init[0] = true;

    for (size_t b = 0; b < n_blocks; ++b) {
      if (!arg_reachable[b] || !has_arg_init[b]) {
        continue;
      }
      bool saw_call_in_block = false;
      absl::btree_set<uint64_t> pending_saves;
      absl::btree_set<uint64_t> active_call_saves;
      RegMask cur_valid = must_valid_in[b];
      RegMask cur_explicit = may_explicit_in[b];
      RegMask cur_unread = may_unread_in[b];
      ArgScratchState cur_scratch{
          .di_pair_even = must_di_pair_in[b],
          .block_has_backedge = std::any_of(ctx.cfg.rpo_blocks[b].successors.begin(),
                                            ctx.cfg.rpo_blocks[b].successors.end(),
                                            [b](size_t sb) { return sb <= b; }),
      };
      RegMask ft_valid = 0;
      RegMask ft_explicit = 0;
      RegMask ft_unread = 0;
      RegMask ft_di_pair = 0;
      RegMask taken_valid = 0;
      RegMask taken_explicit = 0;
      RegMask taken_unread = 0;
      RegMask taken_di_pair = 0;
      bool split_edges = false;
      const size_t n_insns = res->block_summaries[b].size();
      const bool is_cond = (ctx.cfg.rpo_blocks[b].successors.size() >= 2);

      for (size_t i = 0; i < n_insns; ++i) {
        const HardRegInsnSummary& isum = res->block_summaries[b][i];
        if (!isum.valid) continue;
        if (isum.is_sequence && !isum.is_call_seq && is_cond && i + 1 == n_insns &&
            isum.is_annulled_target_seq) {
          ctx.StepArgElem(isum.head, isum.head_pn, &saw_call_in_block, &pending_saves,
                          &active_call_saves, &cur_valid, &cur_explicit, &cur_unread, &cur_scratch);
          ft_valid = cur_valid;
          ft_explicit = cur_explicit;
          ft_unread = cur_unread;
          ft_di_pair = cur_scratch.di_pair_even;
          taken_valid = cur_valid;
          taken_explicit = cur_explicit;
          taken_unread = cur_unread;
          bool taken_saw_call = saw_call_in_block;
          absl::btree_set<uint64_t> taken_pending_saves = pending_saves;
          absl::btree_set<uint64_t> taken_active_saves = active_call_saves;
          ArgScratchState taken_scratch = cur_scratch;
          ctx.StepArgElem(isum.slot, isum.slot_pn, &taken_saw_call, &taken_pending_saves,
                          &taken_active_saves, &taken_valid, &taken_explicit, &taken_unread,
                          &taken_scratch);
          taken_di_pair = taken_scratch.di_pair_even;
          split_edges = true;
          break;
        }
        if (isum.is_sequence) {
          if (isum.is_call_seq) {
            ctx.StepArgElem(isum.slot, isum.slot_pn, &saw_call_in_block, &pending_saves,
                            &active_call_saves, &cur_valid, &cur_explicit, &cur_unread,
                            &cur_scratch);
            ctx.StepArgElem(isum.head, isum.head_pn, &saw_call_in_block, &pending_saves,
                            &active_call_saves, &cur_valid, &cur_explicit, &cur_unread,
                            &cur_scratch);
          } else {
            ctx.StepArgElem(isum.head, isum.head_pn, &saw_call_in_block, &pending_saves,
                            &active_call_saves, &cur_valid, &cur_explicit, &cur_unread,
                            &cur_scratch);
            ctx.StepArgElem(isum.slot, isum.slot_pn, &saw_call_in_block, &pending_saves,
                            &active_call_saves, &cur_valid, &cur_explicit, &cur_unread,
                            &cur_scratch, /*local_unread=*/nullptr, jt_clear_at(b, i));
          }
        } else {
          ctx.StepArgElem(isum.single, isum.top_pn, &saw_call_in_block, &pending_saves,
                          &active_call_saves, &cur_valid, &cur_explicit, &cur_unread, &cur_scratch,
                          /*local_unread=*/nullptr, jt_clear_at(b, i));
        }
      }

      for (size_t sb : ctx.cfg.rpo_blocks[b].successors) {
        if (sb >= n_blocks || !arg_reachable[sb]) continue;
        const RegMask edge_valid =
            split_edges ? ((sb == b + 1) ? ft_valid : taken_valid) : cur_valid;
        const RegMask edge_explicit =
            split_edges ? ((sb == b + 1) ? ft_explicit : taken_explicit) : cur_explicit;
        const RegMask edge_unread =
            split_edges ? ((sb == b + 1) ? ft_unread : taken_unread) : cur_unread;
        const RegMask edge_di_pair =
            split_edges ? ((sb == b + 1) ? ft_di_pair : taken_di_pair) : cur_scratch.di_pair_even;
        next_valid_in[sb] &= edge_valid;
        next_explicit_in[sb] |= edge_explicit;
        next_unread_in[sb] |= edge_unread;
        next_di_pair_in[sb] &= edge_di_pair;
        next_init[sb] = true;
      }
    }

    for (size_t b = 0; b < n_blocks; ++b) {
      if (!arg_reachable[b]) continue;
      const RegMask next_dp = next_init[b] ? next_di_pair_in[b] : RegMask{0};
      if (next_init[b] != has_arg_init[b] || next_valid_in[b] != must_valid_in[b] ||
          next_explicit_in[b] != may_explicit_in[b] || next_unread_in[b] != may_unread_in[b] ||
          next_dp != must_di_pair_in[b]) {
        has_arg_init[b] = next_init[b];
        must_valid_in[b] = next_valid_in[b];
        may_explicit_in[b] = next_explicit_in[b];
        may_unread_in[b] = next_unread_in[b];
        must_di_pair_in[b] = next_dp;
        changed_arg_fwd = true;
      }
    }
  }

  absl::btree_map<std::string, RegMask> callee_observed_args;
  absl::btree_map<std::string, RegMask> callee_valid_intersection;
  absl::btree_map<std::string, RegMask> callee_unread_args;
  absl::btree_map<std::string, int> callee_call_count;
  for (int pass_idx = 0; pass_idx < 2; ++pass_idx) {
    for (size_t b = 0; b < n_blocks; ++b) {
      if (!arg_reachable[b] || !has_arg_init[b]) {
        continue;
      }
      bool saw_call_in_block = false;
      absl::btree_set<uint64_t> pending_saves;
      absl::btree_set<uint64_t> active_call_saves;
      RegMask cur_valid = must_valid_in[b];
      RegMask cur_explicit = may_explicit_in[b];
      RegMask cur_unread = may_unread_in[b];
      RegMask cur_local_unread = 0;
      ArgScratchState cur_scratch{
          .di_pair_even = must_di_pair_in[b],
          .block_has_backedge = std::any_of(ctx.cfg.rpo_blocks[b].successors.begin(),
                                            ctx.cfg.rpo_blocks[b].successors.end(),
                                            [b](size_t sb) { return sb <= b; }),
      };
      for (size_t i = 0; i < res->block_summaries[b].size(); ++i) {
        HardRegInsnSummary& isum = res->block_summaries[b][i];
        if (!isum.valid) continue;
        auto process_call = [&](HardRegElemSummary* call_elem, const RtlPatternAndNotes& call_pn) {
          const std::string sym = ExtractCalleeSymbolRef(call_pn.pattern);
          if (call_pn.has_explicit_call_fusage ||
              LookupKnownGccLibcallArgMask(sym, res->gp64, res->fp64, ctx.profile).has_value()) {
            ctx.StepArgElem(*call_elem, call_pn, &saw_call_in_block, &pending_saves,
                            &active_call_saves, &cur_valid, &cur_explicit, &cur_unread,
                            &cur_scratch, &cur_local_unread);
            return;
          }
          const RegMask cs_mask = static_cast<RegMask>(caller_saved_arg_masks[b][i]);
          const RegMask call_valid = cur_valid & ~cs_mask;
          const RegMask base_explicit =
              (call_elem->arg_fusage_uses | (call_valid & cur_explicit)) & ~cs_mask;
          const RegMask closed_explicit = ResolveMipsFprGprCallArgExclusivity(
              CloseO32ArgPrefix(base_explicit, call_valid, cur_unread), cur_unread,
              cur_local_unread, res->gp64, res->fp64);
          if (pass_idx == 0) {
            if (!ctx.is_unoptimized && !sym.empty()) {
              callee_observed_args[sym] |= closed_explicit;
              ++callee_call_count[sym];
              callee_unread_args[sym] |= (call_valid & cur_unread);
              auto [vit, inserted] = callee_valid_intersection.emplace(sym, call_valid);
              if (!inserted) {
                vit->second &= call_valid;
              }
            }
          } else {
            RegMask inferred = closed_explicit;
            if (!ctx.is_unoptimized && !sym.empty()) {
              if (auto it = callee_observed_args.find(sym); it != callee_observed_args.end()) {
                inferred |= (call_valid & it->second);
              }
            }
            RegMask candidate = ResolveMipsFprGprCallArgExclusivity(
                (call_elem->arg_fusage_uses | inferred) & ~cs_mask, cur_unread, cur_local_unread,
                res->gp64, res->fp64);
            // Mirrors `config/mips/mips.c:2790-2945`: drop an already-consumed
            // `$a3` when word 2 (`$a2` / `$f14`) is unoccupied and `$a3` is
            // neither unread nor explicitly marked `REG_DEAD` on the call.
            if ((candidate & (RegMask{1} << 7)) != 0 &&
                (candidate & ((RegMask{1} << 6) | (RegMask{1} << 46))) == 0 &&
                (cur_unread & (RegMask{1} << 7)) == 0 &&
                (DeadArgMaskFromNotes(call_pn, res->gp64, res->fp64) & (RegMask{1} << 7)) == 0) {
              candidate &= ~(RegMask{1} << 7);
            }
            if (!ctx.is_unoptimized && !sym.empty() && callee_call_count[sym] >= 2) {
              const RegMask dead_on_call = DeadArgMaskFromNotes(call_pn, res->gp64, res->fp64);
              const RegMask drop_cand = candidate & ~cur_unread & ~dead_on_call &
                                        ~callee_valid_intersection[sym] & ~callee_unread_args[sym];
              if (drop_cand != 0) {
                const RegMask pruned = candidate & ~drop_cand;
                candidate = CloseO32ArgPrefix(pruned, call_valid, cur_unread) & candidate;
              }
            }
            candidate = ResolveMipsFprGprCallArgExclusivity(candidate, cur_unread, cur_local_unread,
                                                            res->gp64, res->fp64);
            HardRegElemSummary direct_only;
            AnalyzeHardRegPatternAst(call_pn.pattern, res->gp64, res->fp64, &direct_only);
            call_elem->arg_fusage_uses = candidate;
            call_elem->uses = direct_only.uses | candidate;
          }
          ctx.StepArgElem(*call_elem, call_pn, &saw_call_in_block, &pending_saves,
                          &active_call_saves, &cur_valid, &cur_explicit, &cur_unread, &cur_scratch,
                          &cur_local_unread);
        };

        if (isum.is_sequence) {
          if (isum.is_call_seq) {
            ctx.StepArgElem(isum.slot, isum.slot_pn, &saw_call_in_block, &pending_saves,
                            &active_call_saves, &cur_valid, &cur_explicit, &cur_unread,
                            &cur_scratch, &cur_local_unread);
            process_call(&isum.head, isum.head_pn);
          } else {
            ctx.StepArgElem(isum.head, isum.head_pn, &saw_call_in_block, &pending_saves,
                            &active_call_saves, &cur_valid, &cur_explicit, &cur_unread,
                            &cur_scratch, &cur_local_unread);
            ctx.StepArgElem(isum.slot, isum.slot_pn, &saw_call_in_block, &pending_saves,
                            &active_call_saves, &cur_valid, &cur_explicit, &cur_unread,
                            &cur_scratch, &cur_local_unread, jt_clear_at(b, i));
          }
        } else if (isum.single.is_call) {
          process_call(&isum.single, isum.top_pn);
        } else {
          ctx.StepArgElem(isum.single, isum.top_pn, &saw_call_in_block, &pending_saves,
                          &active_call_saves, &cur_valid, &cur_explicit, &cur_unread, &cur_scratch,
                          &cur_local_unread, jt_clear_at(b, i));
        }
      }
    }
  }
}

struct EntryPreCallElem {
  const HardRegElemSummary* esum = nullptr;
  const RtlPatternAndNotes* pn = nullptr;
};

struct EntryPreCallCopyCand {
  size_t copy_pos = 0;
  int saved_reg = -1;
  int arg_reg = -1;
  int saved_span = 1;
  int arg_span = 1;
  bool saved_reg_read_before_call = false;
};

bool IsCalleeSavedMipsReg(int r) {
  // Callee-saved GPRs (`$s0..$s7`, `$fp`) and FPRs (`$f20..$f30`) per
  // `config/mips/mips.h:1203-1210` (`CALL_USED_REGISTERS`).
  return (r >= 16 && r <= 23) || r == 30 || (r >= 52 && r < 64);
}

bool MatchPrologueSpCalleeSave(const RtlExpr& pat, int* out_reg, RtlMachineMode* out_mode) {
  if (!pat.IsSet() || pat.SetDest().op != RtlOp::kMem || pat.SetSrc().op != RtlOp::kReg ||
      pat.SetDest().children.size() != 1) {
    return false;
  }
  const auto off = ExtractStackBaseOffset(pat.SetDest().children[0], 29);
  if (!off.has_value() || *off < 0) {
    return false;
  }
  *out_reg = pat.SetSrc().RegNo();
  *out_mode = pat.SetSrc().mode;
  return true;
}

void CollectEntryPreCallSaveCandidates(
    const HardRegDataflowResult& res, const std::vector<EntryPreCallElem>& pre_elems,
    const HardRegElemSummary& first_call_elem, RegMask read_after_first_call,
    RegMask* out_arg_gpr_live_into_call, RegMask* out_arg_word_occupied_by_fpr,
    RegMask* out_arg_gpr_saved_in_callee_reg, std::vector<EntryPreCallCopyCand>* out_cands) {
  constexpr RegMask kGprArgMask =
      (RegMask{1} << 4) | (RegMask{1} << 5) | (RegMask{1} << 6) | (RegMask{1} << 7);
  RegMask arg_gpr_live_into_call = first_call_elem.arg_fusage_uses & kGprArgMask;
  for (int r = 4; r <= 7; ++r) {
    int last_def = -1;
    for (size_t idx = 0; idx < pre_elems.size(); ++idx) {
      if ((pre_elems[idx].esum->defs & (RegMask{1} << r)) != 0) {
        last_def = ((pre_elems[idx].esum->explicit_sets & (RegMask{1} << r)) != 0)
                       ? static_cast<int>(idx)
                       : -1;
      }
    }
    if (last_def >= 0) {
      arg_gpr_live_into_call |= (RegMask{1} << r);
    }
  }

  auto fpr_live_into_call = [&](int regno, bool* out_is_df) -> bool {
    if ((first_call_elem.arg_fusage_uses & (RegMask{1} << regno)) != 0) {
      if (out_is_df != nullptr) {
        *out_is_df = ((first_call_elem.arg_fusage_uses & (RegMask{1} << (regno + 1))) != 0);
      }
      return true;
    }
    int last_def = -1;
    for (size_t idx = 0; idx < pre_elems.size(); ++idx) {
      if ((pre_elems[idx].esum->defs & (RegMask{1} << regno)) != 0) {
        last_def = ((pre_elems[idx].esum->explicit_sets & (RegMask{1} << regno)) != 0)
                       ? static_cast<int>(idx)
                       : -1;
      }
    }
    if (last_def < 0) {
      return false;
    }
    if (out_is_df != nullptr) {
      *out_is_df = res.fp64 ? (pre_elems[static_cast<size_t>(last_def)].esum->def_modes[regno] ==
                               RtlMachineMode::kDf)
                            : ((pre_elems[static_cast<size_t>(last_def)].esum->explicit_sets &
                                (RegMask{1} << (regno + 1))) != 0);
    }
    return true;
  };

  RegMask arg_word_occupied_by_fpr = 0;
  bool f12_is_df = false;
  if (fpr_live_into_call(44, &f12_is_df)) {
    arg_word_occupied_by_fpr |= (RegMask{1} << 4);
    if (!res.gp64 && f12_is_df) {
      arg_word_occupied_by_fpr |= (RegMask{1} << 5);
    }
    bool f14_is_df = false;
    if (fpr_live_into_call(46, &f14_is_df)) {
      if (res.gp64) {
        arg_word_occupied_by_fpr |= (RegMask{1} << 5);
      } else if (f12_is_df) {
        arg_word_occupied_by_fpr |= (RegMask{1} << 6);
        if (f14_is_df) {
          arg_word_occupied_by_fpr |= (RegMask{1} << 7);
        }
      } else {
        arg_word_occupied_by_fpr |= (RegMask{1} << 5);
        if (f14_is_df) {
          arg_word_occupied_by_fpr |= (RegMask{1} << 6) | (RegMask{1} << 7);
        }
      }
    }
  }

  RegMask arg_gpr_saved_in_callee_reg = 0;
  for (size_t idx = 0; idx < pre_elems.size(); ++idx) {
    const RtlExpr& pat = pre_elems[idx].pn->pattern;
    if (pre_elems[idx].esum->is_call || pre_elems[idx].esum->is_note_or_pseudo || !pat.IsSet() ||
        pat.SetDest().op != RtlOp::kReg || pat.SetSrc().op != RtlOp::kReg) {
      continue;
    }
    const RtlMachineMode mode = pat.SetDest().mode;
    if (mode != pat.SetSrc().mode || (mode != RtlMachineMode::kSi && mode != RtlMachineMode::kSf &&
                                      mode != RtlMachineMode::kDi && mode != RtlMachineMode::kDf)) {
      continue;
    }
    const int saved_reg = pat.SetDest().RegNo();
    const int arg_reg = pat.SetSrc().RegNo();
    const int saved_span = MipsHardRegNregs(saved_reg, mode, res.gp64, res.fp64);
    const int arg_span = MipsHardRegNregs(arg_reg, mode, res.gp64, res.fp64);
    if (!IsCalleeSavedMipsReg(saved_reg) || arg_reg < 4 || arg_reg + arg_span - 1 > 7) {
      continue;
    }
    if (saved_span == 2 && !IsCalleeSavedMipsReg(saved_reg + 1)) {
      continue;
    }
    bool valid = true;
    bool saved_reg_read_before_call = false;
    for (int off = 0; off < saved_span; ++off) {
      const int sr = saved_reg + off;
      if ((read_after_first_call & (RegMask{1} << sr)) == 0) {
        valid = false;
      }
      // Per `jump.c:434-465` (`find_equiv_reg`), reading `saved_reg` before
      // the call preserves `saved_reg == arg_reg`; only a write invalidates it.
      for (size_t k = idx + 1; k < pre_elems.size(); ++k) {
        if ((pre_elems[k].esum->defs & (RegMask{1} << sr)) != 0) {
          valid = false;
        }
        if ((pre_elems[k].esum->uses & (RegMask{1} << sr)) != 0) {
          saved_reg_read_before_call = true;
        }
      }
    }
    for (int off = 0; off < arg_span; ++off) {
      const int ar = arg_reg + off;
      if ((arg_word_occupied_by_fpr & (RegMask{1} << ar)) != 0) {
        valid = false;
      }
      for (size_t k = 0; k < idx; ++k) {
        if ((pre_elems[k].esum->defs & (RegMask{1} << ar)) != 0) {
          valid = false;
        }
      }
      for (size_t k = idx + 1; k < pre_elems.size(); ++k) {
        if ((pre_elems[k].esum->defs & (RegMask{1} << ar)) != 0 ||
            (pre_elems[k].esum->uses & (RegMask{1} << ar)) != 0) {
          valid = false;
        }
      }
    }
    if (!valid) {
      continue;
    }
    out_cands->push_back(EntryPreCallCopyCand{idx, saved_reg, arg_reg, saved_span, arg_span,
                                              saved_reg_read_before_call});
    for (int off = 0; off < arg_span; ++off) {
      arg_gpr_saved_in_callee_reg |= (RegMask{1} << (arg_reg + off));
    }
  }
  *out_arg_gpr_live_into_call = arg_gpr_live_into_call;
  *out_arg_word_occupied_by_fpr = arg_word_occupied_by_fpr;
  *out_arg_gpr_saved_in_callee_reg = arg_gpr_saved_in_callee_reg;
}

// Accounts for `jump.c:434-465` (`jump_optimize` with `noop_moves = 1`), which
// deletes redundant `(set (reg:M arg_reg) (reg:M saved_reg))` moves before
// `B0`'s first `CALL_INSN` while keeping `(use (reg:M arg_reg))` in
// `CALL_INSN_FUNCTION_USAGE` and stripping `REG_DEAD(arg_reg)` via
// `remove_death`.
void InferEntryFirstCallDeletedNoopArgMoves(const CompilationProfile* profile,
                                            HardRegDataflowResult* res) {
  if (profile == nullptr || profile->optimize_level <= 0 || res->block_summaries.empty()) {
    return;
  }
  const size_t n_blocks = res->block_summaries.size();
  std::vector<EntryPreCallElem> pre_elems;
  HardRegElemSummary* first_call_elem = nullptr;
  const RtlPatternAndNotes* first_call_pn = nullptr;
  size_t first_call_insn_idx = 0;
  bool b0_ok = true;
  for (size_t i = 0; i < res->block_summaries[0].size(); ++i) {
    HardRegInsnSummary& isum = res->block_summaries[0][i];
    if (!isum.valid) {
      b0_ok = false;
      break;
    }
    if (isum.is_sequence) {
      if (isum.is_call_seq) {
        pre_elems.push_back(EntryPreCallElem{&isum.slot, &isum.slot_pn});
        first_call_elem = &isum.head;
        first_call_pn = &isum.head_pn;
        first_call_insn_idx = i;
      }
      break;
    }
    if (IsAnyControlTransferPattern(isum.top_pn.pattern)) {
      break;
    }
    if (isum.single.is_call) {
      first_call_elem = &isum.single;
      first_call_pn = &isum.top_pn;
      first_call_insn_idx = i;
      break;
    }
    pre_elems.push_back(EntryPreCallElem{&isum.single, &isum.top_pn});
  }
  if (!b0_ok || first_call_elem == nullptr || first_call_pn->has_explicit_call_fusage ||
      LookupKnownGccLibcallArgMask(ExtractCalleeSymbolRef(first_call_pn->pattern), res->gp64,
                                   res->fp64, profile)
          .has_value()) {
    return;
  }

  int ra_save_pos = -1;
  absl::btree_map<int, size_t> callee_save_pos;
  for (size_t idx = 0; idx < pre_elems.size(); ++idx) {
    int saved_reg = -1;
    RtlMachineMode save_mode = RtlMachineMode::kSi;
    if (MatchPrologueSpCalleeSave(pre_elems[idx].pn->pattern, &saved_reg, &save_mode)) {
      if (saved_reg == 31 && ra_save_pos < 0) {
        ra_save_pos = static_cast<int>(idx);
      } else if (IsCalleeSavedMipsReg(saved_reg)) {
        const int span = MipsHardRegNregs(saved_reg, save_mode, res->gp64, res->fp64);
        for (int off = 0; off < span; ++off) {
          if (IsCalleeSavedMipsReg(saved_reg + off)) {
            callee_save_pos.try_emplace(saved_reg + off, idx);
          }
        }
      }
    }
  }
  if (ra_save_pos < 0) {
    return;
  }

  RegMask read_after_first_call = 0;
  for (size_t i = first_call_insn_idx + 1; i < res->block_summaries[0].size(); ++i) {
    const HardRegInsnSummary& s = res->block_summaries[0][i];
    if (!s.valid) continue;
    read_after_first_call |= s.is_sequence ? (s.head.uses | s.slot.uses) : s.single.uses;
  }
  for (size_t b = 1; b < n_blocks; ++b) {
    for (const HardRegInsnSummary& s : res->block_summaries[b]) {
      if (!s.valid) continue;
      read_after_first_call |= s.is_sequence ? (s.head.uses | s.slot.uses) : s.single.uses;
    }
  }

  RegMask arg_gpr_live_into_call = 0;
  RegMask arg_word_occupied_by_fpr = 0;
  RegMask arg_gpr_saved_in_callee_reg = 0;
  std::vector<EntryPreCallCopyCand> cands;
  CollectEntryPreCallSaveCandidates(*res, pre_elems, *first_call_elem, read_after_first_call,
                                    &arg_gpr_live_into_call, &arg_word_occupied_by_fpr,
                                    &arg_gpr_saved_in_callee_reg, &cands);

  auto has_cand = [&](int sr, int ar) -> bool {
    for (const EntryPreCallCopyCand& c : cands) {
      if (c.saved_reg == sr && c.arg_reg == ar && c.saved_span == 1 && c.arg_span == 1) {
        return true;
      }
    }
    return false;
  };

  const bool runs_sched2 = ParseCompilationProfileFlags(*profile).RunsSched2();
  bool ra_sank_into_indirect_target_load_shadow = false;
  if (runs_sched2) {
    int indirect_target_reg = -1;
    first_call_pn->pattern.Visit([&indirect_target_reg](const RtlExpr& n) {
      if (n.op == RtlOp::kCall && !n.children.empty() && n.children[0].op == RtlOp::kMem &&
          !n.children[0].children.empty() && n.children[0].children[0].op == RtlOp::kReg) {
        indirect_target_reg = n.children[0].children[0].RegNo();
      }
    });
    if (indirect_target_reg >= 1 && indirect_target_reg < 32 &&
        (indirect_target_reg < 4 || indirect_target_reg > 7)) {
      std::optional<size_t> target_def_pos;
      bool target_def_is_mem_load = false;
      for (size_t idx = 0; idx < pre_elems.size(); ++idx) {
        if ((pre_elems[idx].esum->defs & (RegMask{1} << indirect_target_reg)) != 0) {
          target_def_pos = idx;
          const RtlExpr& dpat = pre_elems[idx].pn->pattern;
          bool has_mem = false;
          if (dpat.IsSet()) {
            dpat.SetSrc().Visit([&has_mem](const RtlExpr& n) {
              if (n.op == RtlOp::kMem) has_mem = true;
            });
          }
          target_def_is_mem_load = has_mem;
        }
      }
      if (target_def_pos.has_value() && target_def_is_mem_load &&
          *target_def_pos < static_cast<size_t>(ra_save_pos)) {
        ra_sank_into_indirect_target_load_shadow = true;
      }
    }
  }

  int64_t call_arg_bytes = 0;
  first_call_pn->pattern.Visit([&call_arg_bytes](const RtlExpr& n) {
    if (n.op == RtlOp::kCall && n.children.size() >= 2 && n.children[1].op == RtlOp::kConstInt) {
      call_arg_bytes = std::max(call_arg_bytes, n.children[1].int_val);
    }
  });

  bool arg6_written_as_8byte = false;
  if (!res->gp64 && (arg_gpr_live_into_call & (RegMask{1} << 6)) != 0 &&
      (arg_gpr_live_into_call & (RegMask{1} << 7)) != 0) {
    for (size_t k = pre_elems.size(); k > 0; --k) {
      const RegMask d = pre_elems[k - 1].esum->defs;
      if ((d & ((RegMask{1} << 6) | (RegMask{1} << 7))) != 0) {
        const RtlExpr& kp = pre_elems[k - 1].pn->pattern;
        if (kp.IsSet() && kp.SetDest().IsHardReg() && kp.SetDest().RegNo() == 6 &&
            (kp.SetDest().mode == RtlMachineMode::kDf ||
             kp.SetDest().mode == RtlMachineMode::kDi)) {
          arg6_written_as_8byte = true;
        }
        break;
      }
    }
  }

  for (const EntryPreCallCopyCand& cand : cands) {
    bool save_hoisted_before_ra = false;
    if (!ra_sank_into_indirect_target_load_shadow && !cand.saved_reg_read_before_call) {
      for (int off = 0; off < cand.saved_span; ++off) {
        auto it = callee_save_pos.find(cand.saved_reg + off);
        if (it != callee_save_pos.end() && it->second < static_cast<size_t>(ra_save_pos) &&
            it->second < cand.copy_pos) {
          bool preceded_by_non_copy_gpr_alu = false;
          if (runs_sched2 && cand.saved_reg >= 32 && call_arg_bytes <= 16) {
            for (size_t k = 0; k < it->second; ++k) {
              const RtlExpr& kp = pre_elems[k].pn->pattern;
              if (kp.IsSet() && kp.SetDest().IsHardReg() && kp.SetDest().RegNo() >= 2 &&
                  kp.SetDest().RegNo() < 29 && !kp.SetSrc().IsHardReg() && !kp.SetSrc().IsMem()) {
                preceded_by_non_copy_gpr_alu = true;
                break;
              }
            }
          }
          if (!preceded_by_non_copy_gpr_alu) {
            save_hoisted_before_ra = true;
          }
        }
      }
      if (!res->gp64 && cand.saved_span == 1 && cand.arg_span == 1 && (cand.saved_reg % 2) == 1 &&
          cand.arg_reg == 7 && has_cand(cand.saved_reg - 1, 6)) {
        auto it_hi = callee_save_pos.find(cand.saved_reg - 1);
        if (it_hi != callee_save_pos.end() && it_hi->second < static_cast<size_t>(ra_save_pos) &&
            it_hi->second < cand.copy_pos) {
          save_hoisted_before_ra = true;
        }
      }
    }

    bool higher_arg_written = false;
    for (int r = cand.arg_reg + cand.arg_span; r <= 7; ++r) {
      if (cand.arg_reg == 5 && cand.arg_span == 1 && arg6_written_as_8byte) {
        break;
      }
      if ((arg_gpr_live_into_call & (RegMask{1} << r)) != 0) {
        higher_arg_written = true;
      }
    }

    const bool is_o32_aligned_pair_at_6 =
        (cand.arg_span == 2 && cand.arg_reg == 6) ||
        (!res->gp64 && cand.saved_span == 1 && cand.arg_span == 1 &&
         ((cand.arg_reg == 6 && (cand.saved_reg % 2) == 0 && has_cand(cand.saved_reg + 1, 7)) ||
          (cand.arg_reg == 7 && (cand.saved_reg % 2) == 1 && has_cand(cand.saved_reg - 1, 6))));

    bool all_lower_args_supplied = true;
    for (int r = 4; r < cand.arg_reg; ++r) {
      if (is_o32_aligned_pair_at_6 && r == 5) {
        continue;
      }
      if (((arg_gpr_live_into_call | arg_gpr_saved_in_callee_reg | arg_word_occupied_by_fpr) &
           (RegMask{1} << r)) == 0) {
        all_lower_args_supplied = false;
      }
    }

    if (all_lower_args_supplied && (save_hoisted_before_ra || higher_arg_written)) {
      for (int off = 0; off < cand.arg_span; ++off) {
        const RegMask bit = RegMask{1} << (cand.arg_reg + off);
        first_call_elem->arg_fusage_uses |= bit;
        first_call_elem->uses |= bit;
      }
    }
  }

  // Mirrors `jump.c:434-465` (`noop_moves`) + `local-alloc.c:2104-2181`
  // (`find_free_reg`): an unmodified incoming `$a0..$a3` argument kept until
  // `B0`'s first call stays live across intervening `match_scratch` `PARALLEL`
  // insns. Because `find_free_reg` scans call-used GPRs in ascending order, a
  // single-reg GPR clobber `h > arg_r` after `arg_r`'s last read (with `h` or a
  // lower clobbered scratch `c < arg_r` already used/defined before `s`, ruling
  // out `reload`'s unused-first `order_regs_for_reload`) proves `arg_r` is live
  // into the first call.
  auto is_call_used_gpr = [](int r) { return (r >= 2 && r <= 15) || r == 24 || r == 25; };
  auto has_dep_chain = [&](size_t from_idx, size_t to_idx) -> bool {
    if (!runs_sched2) return true;
    auto writes_mem = [](const RtlExpr& e) {
      bool w = false;
      e.Visit([&w](const RtlExpr& n) { w |= (n.IsSet() && n.SetDest().op == RtlOp::kMem); });
      return w;
    };
    RegMask dep_regs = pre_elems[from_idx].esum->defs;
    bool dep_mem = writes_mem(pre_elems[from_idx].pn->pattern);
    for (size_t k = from_idx + 1; k <= to_idx; ++k) {
      bool mem_hit = false;
      if (dep_mem) {
        pre_elems[k].pn->pattern.Visit([&mem_hit](const RtlExpr& n) { mem_hit |= n.IsMem(); });
      }
      if (((pre_elems[k].esum->uses | pre_elems[k].esum->defs) & dep_regs) != 0 || mem_hit) {
        if (k == to_idx) return true;
        dep_regs |= pre_elems[k].esum->defs;
        dep_mem |= writes_mem(pre_elems[k].pn->pattern);
      }
    }
    return false;
  };
  RegMask touched = 0;
  std::vector<RegMask> touched_before(pre_elems.size(), 0);
  for (size_t k = 0; k < pre_elems.size(); ++k) {
    touched_before[k] = touched;
    touched |= pre_elems[k].esum->uses | pre_elems[k].esum->explicit_sets;
  }
  for (int arg_r = 4; arg_r <= 7; ++arg_r) {
    const RegMask arg_bit = RegMask{1} << arg_r;
    const RegMask supplied = arg_gpr_live_into_call | arg_gpr_saved_in_callee_reg |
                             arg_word_occupied_by_fpr | first_call_elem->arg_fusage_uses;
    const RegMask lower_mask = ((RegMask{1} << arg_r) - 1) & ~((RegMask{1} << 4) - 1);
    if ((supplied & arg_bit) != 0 || (supplied & lower_mask) != lower_mask) continue;
    int last_read = -1;
    bool defined = false;
    for (size_t k = 0; k < pre_elems.size(); ++k) {
      if ((pre_elems[k].esum->defs & arg_bit) != 0) {
        defined = true;
        break;
      }
      if ((pre_elems[k].esum->uses & arg_bit) != 0) last_read = static_cast<int>(k);
    }
    if (defined || last_read < 0) continue;
    for (size_t s = static_cast<size_t>(last_read) + 1; s < pre_elems.size(); ++s) {
      const RtlExpr& pat = pre_elems[s].pn->pattern;
      if (pre_elems[s].esum->is_call || pre_elems[s].esum->is_note_or_pseudo ||
          !IsMipsMatchScratchParallel(pat) || !has_dep_chain(static_cast<size_t>(last_read), s)) {
        continue;
      }
      bool clobbers_higher = false, has_used_anchor = false;
      for (const RtlExpr& ch : pat.children) {
        if (ch.op != RtlOp::kClobber || ch.children.empty() || !ch.children[0].IsHardReg()) {
          continue;
        }
        const int cr = ch.children[0].RegNo();
        if (!is_call_used_gpr(cr) ||
            MipsHardRegNregs(cr, ch.children[0].mode, res->gp64, res->fp64) != 1) {
          continue;
        }
        const bool was_used = (touched_before[s] & (RegMask{1} << cr)) != 0;
        if (cr > arg_r) {
          clobbers_higher = true;
          has_used_anchor |= was_used;
        } else if (cr < arg_r) {
          has_used_anchor |= was_used;
        }
      }
      if (clobbers_higher && has_used_anchor) {
        first_call_elem->arg_fusage_uses |= arg_bit;
        first_call_elem->uses |= arg_bit;
        break;
      }
    }
  }
}

void RefineCallArgumentFusageAcrossCfg(
    const RtlControlFlowGraph& cfg, const CompilationProfile* profile, bool is_unoptimized,
    const absl::btree_set<std::string>& jt_table_labels,
    const std::vector<std::vector<RtlPatternAndNotes>>& top_level_blocks,
    const std::vector<std::vector<uint64_t>>& caller_saved_arg_masks, HardRegDataflowResult* res) {
  const size_t n_blocks = cfg.rpo_blocks.size();
  if (n_blocks == 0) {
    return;
  }
  ApplyKnownLibcallArgMasks(profile, res);

  std::vector<bool> arg_reachable(n_blocks, false);
  std::vector<size_t> wl = {0};
  arg_reachable[0] = true;
  while (!wl.empty()) {
    const size_t u = wl.back();
    wl.pop_back();
    for (size_t v : cfg.rpo_blocks[u].successors) {
      if (v < n_blocks && !arg_reachable[v]) {
        arg_reachable[v] = true;
        wl.push_back(v);
      }
    }
  }

  RegMask b0_forwarded_explicit = 0;
  const RegMask incoming_param_regs = ComputeIncomingParamArgRegs(
      cfg, *res, arg_reachable, profile, is_unoptimized, &b0_forwarded_explicit);

  int64_t effective_sp_local_limit = 0;
  absl::btree_set<int64_t> addr_taken_sp_offsets;
  ComputeSpLocalLimitAndAddrTakenOffsets(cfg, profile, is_unoptimized, *res,
                                         &effective_sp_local_limit, &addr_taken_sp_offsets);
  const int64_t spill_sp_limit = std::max<int64_t>(
      effective_sp_local_limit,
      static_cast<int64_t>(cfg.sideband.outgoing_args_size) + cfg.sideband.frame_size_bytes);
  absl::btree_set<int64_t> proven_gpr_spill_offsets;
  if (profile != nullptr && !is_unoptimized) {
    proven_gpr_spill_offsets = CollectProvenGprSpillOffsetsForCallFusage(
        cfg, top_level_blocks, res->gp64, spill_sp_limit, addr_taken_sp_offsets);
  }

  const CallArgFusageContext ctx{
      .cfg = cfg,
      .profile = profile,
      .is_unoptimized = is_unoptimized,
      .jt_table_labels = jt_table_labels,
      .effective_sp_local_limit = effective_sp_local_limit,
      .spill_sp_limit = spill_sp_limit,
      .addr_taken_sp_offsets = std::move(addr_taken_sp_offsets),
      .proven_gpr_spill_offsets = std::move(proven_gpr_spill_offsets),
      .gp64 = res->gp64,
      .fp64 = res->fp64,
  };
  PruneIntraBlockReloadScratchCallArgs(ctx, res);
  SolveInterBlockCallFusage(ctx, arg_reachable, incoming_param_regs, b0_forwarded_explicit,
                            caller_saved_arg_masks, res);
  if (!is_unoptimized) {
    InferEntryFirstCallDeletedNoopArgMoves(profile, res);
  }
}

std::vector<RegMask> ComputeMayRetDefExit(const RtlControlFlowGraph& cfg,
                                          const HardRegDataflowResult& res, RegMask ret_cand_mask) {
  const size_t n_blocks = cfg.rpo_blocks.size();
  std::vector<RegMask> may_ret_def_in(n_blocks, 0);
  std::vector<RegMask> may_ret_def_exit(n_blocks, 0);
  if ((res.live_at_exit & ret_cand_mask) == 0 || n_blocks == 0) {
    return may_ret_def_exit;
  }
  bool changed_may = true;
  while (changed_may) {
    changed_may = false;
    for (size_t b = 0; b < n_blocks; ++b) {
      RegMask cur = may_ret_def_in[b];
      RegMask taken_may = 0;
      RegMask ft_may = 0;
      bool split_edges = false;
      const size_t n_insns = res.block_summaries[b].size();
      const bool is_cond = (cfg.rpo_blocks[b].successors.size() >= 2) ||
                           (res.can_exit[b] && !cfg.rpo_blocks[b].successors.empty()) ||
                           (!res.block_summaries[b].empty() &&
                            res.block_summaries[b].back().is_annulled_target_seq &&
                            !cfg.rpo_blocks[b].successors.empty());
      for (size_t i = 0; i < n_insns; ++i) {
        const HardRegInsnSummary& isum = res.block_summaries[b][i];
        if (!isum.valid) continue;
        if (isum.is_sequence && !isum.is_call_seq && is_cond && i + 1 == n_insns &&
            isum.is_annulled_target_seq) {
          ft_may = cur | (isum.head.explicit_sets & ret_cand_mask);
          taken_may = ft_may | (isum.slot.explicit_sets & ret_cand_mask);
          cur = ft_may;
          split_edges = true;
          break;
        }
        if (isum.is_sequence) {
          cur |= ((isum.head.explicit_sets | isum.slot.explicit_sets) & ret_cand_mask);
        } else {
          cur |= (isum.single.explicit_sets & ret_cand_mask);
        }
      }
      RegMask ex_may = cur;
      if (res.uses_epilogue_delay_at_exit[b]) {
        ex_may |= (res.epilogue_delay.explicit_sets & ret_cand_mask);
      }
      if (ex_may != may_ret_def_exit[b]) {
        may_ret_def_exit[b] = ex_may;
        changed_may = true;
      }
      const bool both_may_to_ft =
          split_edges && !cfg.rpo_blocks[b].successors.empty() &&
          std::all_of(cfg.rpo_blocks[b].successors.begin(), cfg.rpo_blocks[b].successors.end(),
                      [b](size_t s) { return s == b + 1; });
      for (size_t sb : cfg.rpo_blocks[b].successors) {
        if (sb >= n_blocks) continue;
        const RegMask edge_may = both_may_to_ft
                                     ? (ft_may | taken_may)
                                     : (split_edges ? ((sb == b + 1) ? ft_may : taken_may) : cur);
        if ((may_ret_def_in[sb] | edge_may) != may_ret_def_in[sb]) {
          may_ret_def_in[sb] |= edge_may;
          changed_may = true;
        }
      }
    }
  }
  return may_ret_def_exit;
}

bool InferExitV0LivenessFromBlockReads(const RtlControlFlowGraph& cfg,
                                       const HardRegDataflowResult& res,
                                       const std::vector<bool>& reachable) {
  const size_t n_blocks = cfg.rpo_blocks.size();
  for (size_t b = 0; b < n_blocks; ++b) {
    if (!reachable[b] || !res.can_exit[b]) {
      continue;
    }
    bool v0_read_in_succ = false;
    RegMask succ_reads_all = 0;
    std::vector<bool> vis(n_blocks, false);
    std::vector<size_t> q(cfg.rpo_blocks[b].successors.begin(), cfg.rpo_blocks[b].successors.end());
    while (!q.empty()) {
      const size_t sb = q.back();
      q.pop_back();
      if (sb >= n_blocks || vis[sb]) continue;
      vis[sb] = true;
      for (const HardRegInsnSummary& ss : res.block_summaries[sb]) {
        if (!ss.valid) continue;
        const RegMask u = ss.is_sequence ? (ss.head.uses | ss.slot.uses) : ss.single.uses;
        succ_reads_all |= u;
        if ((u & (RegMask{1} << 2)) != 0) {
          v0_read_in_succ = true;
        }
      }
      for (size_t nxt : cfg.rpo_blocks[sb].successors) {
        if (nxt < n_blocks && !vis[nxt]) q.push_back(nxt);
      }
    }
    if (v0_read_in_succ) {
      continue;
    }
    struct ExitStep {
      const HardRegElemSummary* esum = nullptr;
      const RtlExpr* pat = nullptr;
    };
    std::vector<ExitStep> b_steps;
    for (const HardRegInsnSummary& isum : res.block_summaries[b]) {
      if (!isum.valid) continue;
      if (isum.is_sequence) {
        if (isum.is_call_seq) {
          b_steps.push_back({&isum.slot, &isum.slot_pn.pattern});
          b_steps.push_back({&isum.head, &isum.head_pn.pattern});
        } else {
          if (!isum.seq_slot_wrap.flags.in_struct) {
            b_steps.push_back({&isum.slot, &isum.slot_pn.pattern});
          }
          b_steps.push_back({&isum.head, &isum.head_pn.pattern});
        }
      } else {
        b_steps.push_back({&isum.single, &isum.top_pn.pattern});
      }
    }
    RtlExpr ep_pat;
    if (res.uses_epilogue_delay_at_exit[b] && cfg.sideband.epilogue_delay_pattern.has_value()) {
      if (auto ep = ParsePatternAndNotes(*cfg.sideband.epilogue_delay_pattern); ep.ok()) {
        ep_pat = std::move(ep->pattern);
        b_steps.push_back({&res.epilogue_delay, &ep_pat});
      }
    }
    size_t last_v0_s = b_steps.size();
    size_t def_v0_s = b_steps.size();
    int v0_defs_in_b = 0;
    for (size_t s = 0; s < b_steps.size(); ++s) {
      if ((b_steps[s].esum->defs & (RegMask{1} << 2)) != 0) {
        if (!b_steps[s].esum->is_call) {
          ++v0_defs_in_b;
          def_v0_s = s;
        }
        last_v0_s = s;
      } else if ((b_steps[s].esum->uses & (RegMask{1} << 2)) != 0) {
        last_v0_s = s;
      }
    }
    if (last_v0_s >= b_steps.size() || (b_steps[last_v0_s].esum->uses & (RegMask{1} << 2)) == 0 ||
        (b_steps[last_v0_s].esum->defs & (RegMask{1} << 2)) != 0) {
      continue;
    }
    bool call_after = false;
    for (size_t s = last_v0_s + 1; s < b_steps.size(); ++s) {
      if (b_steps[s].esum->is_call) {
        call_after = true;
        break;
      }
    }
    if (call_after) {
      continue;
    }
    const RtlExpr& pat = *b_steps[last_v0_s].pat;
    if (n_blocks == 1 && b == 0 && v0_defs_in_b == 1 && def_v0_s < last_v0_s) {
      const RtlExpr& def_pat = *b_steps[def_v0_s].pat;
      const RtlMachineMode ptr_m = res.gp64 ? RtlMachineMode::kDi : RtlMachineMode::kSi;
      if (def_pat.IsSet() && def_pat.SetDest().IsHardReg() && def_pat.SetDest().RegNo() == 2 &&
          def_pat.SetDest().mode == ptr_m && def_pat.SetSrc().IsHardReg() &&
          def_pat.SetSrc().RegNo() == 4 && def_pat.SetSrc().mode == ptr_m) {
        bool a0_read_before_redef = false;
        for (size_t s = def_v0_s + 1; s < b_steps.size(); ++s) {
          if ((b_steps[s].esum->uses & (RegMask{1} << 4)) != 0) {
            a0_read_before_redef = true;
            break;
          }
          if ((b_steps[s].esum->defs & (RegMask{1} << 4)) != 0) {
            break;
          }
        }
        const bool stores_via_v0 =
            (pat.IsSet() && pat.SetDest().op == RtlOp::kMem && pat.SetDest().ContainsReg(2)) ||
            (pat.op == RtlOp::kParallel && !pat.children.empty() && pat.children[0].IsSet() &&
             pat.children[0].SetDest().op == RtlOp::kMem &&
             pat.children[0].SetDest().ContainsReg(2));
        if (!a0_read_before_redef && stores_via_v0) {
          return true;
        }
      }
    }
    // Mirrors `local-alloc.c:1277-1696` (`qty_compare_1`, `REG_ALLOC_ORDER`):
    // in a single-block leaf function whose last non-return step stores `$v0`
    // to memory, if an interfering pure-born `$v1` chain has higher local_alloc
    // priority (`v1_refs >= v0_refs` and shorter span or equal span with earlier
    // birth), `$v0` could only have claimed `REG_ALLOC_ORDER[0]` via a return
    // `(set (reg/i:SI 2 v0) ...)` / `(use (reg/i:SI 2 v0))` preference.
    if (n_blocks == 1 && b == 0 && def_v0_s < last_v0_s && pat.IsSet() &&
        pat.SetDest().op == RtlOp::kMem &&
        ((pat.SetSrc().IsHardReg() && pat.SetSrc().RegNo() == 2) ||
         (pat.SetSrc().IsSubreg() && !pat.SetSrc().children.empty() &&
          pat.SetSrc().children[0].IsHardReg() && pat.SetSrc().children[0].RegNo() == 2))) {
      bool any_call_in_b = false;
      bool active_after_v0_store = false;
      for (size_t s = 0; s < b_steps.size(); ++s) {
        if (b_steps[s].esum->is_call) {
          any_call_in_b = true;
          break;
        }
        if (s > last_v0_s && !b_steps[s].esum->is_note_or_pseudo &&
            !IsReturnJumpPattern(*b_steps[s].pat)) {
          active_after_v0_store = true;
        }
      }
      auto is_reg_to_reg_copy_into = [](const RtlExpr& e, int r) {
        return e.IsSet() && e.SetDest().IsHardReg() && e.SetDest().RegNo() == r &&
               e.SetSrc().IsHardReg();
      };
      auto count_hard_reg_refs = [&](const auto& self, const RtlExpr& e, int r) -> int {
        if (e.IsHardReg()) {
          return (HardRegBitMask(e.RegNo(), e.mode, res.gp64, res.fp64) & (RegMask{1} << r)) != 0
                     ? 1
                     : 0;
        }
        int n = 0;
        for (const RtlExpr& c : e.children) {
          n += self(self, c, r);
        }
        return n;
      };
      if (!any_call_in_b && !active_after_v0_store) {
        size_t v0_first_def = b_steps.size();
        size_t v1_first_def = b_steps.size();
        size_t v1_last_use = b_steps.size();
        int v0_refs = 0;
        int v1_refs = 0;
        bool v0_single_chain = true;
        bool v1_single_chain = true;
        for (size_t s = 0; s < b_steps.size(); ++s) {
          const bool d2 = (b_steps[s].esum->defs & (RegMask{1} << 2)) != 0;
          const bool u2 = (b_steps[s].esum->uses & (RegMask{1} << 2)) != 0;
          if (d2 || u2) {
            v0_refs += count_hard_reg_refs(count_hard_reg_refs, *b_steps[s].pat, 2);
          }
          if (d2) {
            if (v0_first_def == b_steps.size()) {
              if (u2 || is_reg_to_reg_copy_into(*b_steps[s].pat, 2)) v0_single_chain = false;
              v0_first_def = s;
            } else if (!u2) {
              v0_single_chain = false;
            }
          }
          if (u2) {
            if (v0_first_def == b_steps.size()) v0_single_chain = false;
          }
          const bool d3 = (b_steps[s].esum->defs & (RegMask{1} << 3)) != 0;
          const bool u3 = (b_steps[s].esum->uses & (RegMask{1} << 3)) != 0;
          if (d3 || u3) {
            v1_refs += count_hard_reg_refs(count_hard_reg_refs, *b_steps[s].pat, 3);
          }
          if (d3) {
            if (v1_first_def == b_steps.size()) {
              if (u3 || is_reg_to_reg_copy_into(*b_steps[s].pat, 3)) v1_single_chain = false;
              v1_first_def = s;
            } else if (!u3) {
              v1_single_chain = false;
            }
          }
          if (u3) {
            if (v1_first_def == b_steps.size()) v1_single_chain = false;
            v1_last_use = s;
          }
        }
        if (v0_single_chain && v1_single_chain && v0_first_def < last_v0_s &&
            v1_first_def < v1_last_use && v1_last_use < last_v0_s && v0_first_def < v1_last_use &&
            v1_refs >= v0_refs) {
          const size_t v0_span = last_v0_s - v0_first_def;
          const size_t v1_span = v1_last_use - v1_first_def;
          if (v1_span < v0_span || (v1_span == v0_span && v1_first_def < v0_first_def)) {
            return true;
          }
        }
      }
    }
    if (!pat.IsSet() || !pat.SetDest().IsReg() || pat.SetDest().IsArgPointerReg() ||
        pat.SetDest().flags.integrated) {
      continue;
    }
    const int dst_r = pat.SetDest().RegNo();
    const RtlMachineMode dm = pat.SetDest().mode;
    const bool word_or_subword_int = dm == RtlMachineMode::kQi || dm == RtlMachineMode::kHi ||
                                     dm == RtlMachineMode::kSi ||
                                     (res.gp64 && dm == RtlMachineMode::kDi);
    if (!word_or_subword_int || dst_r < 3 || (dst_r > 15 && dst_r != 24 && dst_r != 25) ||
        (succ_reads_all & (RegMask{1} << dst_r)) != 0) {
      continue;
    }
    bool dst_copied_to_reg = false;
    for (size_t s = last_v0_s + 1; s < b_steps.size(); ++s) {
      const RtlExpr& sp = *b_steps[s].pat;
      if (sp.IsSet() && sp.SetDest().IsReg() && sp.SetSrc().IsReg() &&
          sp.SetSrc().RegNo() == dst_r) {
        dst_copied_to_reg = true;
        break;
      }
      if ((b_steps[s].esum->defs & (RegMask{1} << dst_r)) != 0) {
        break;
      }
    }
    if (dst_copied_to_reg) {
      continue;
    }
    const bool witness_a = (dst_r == 3 && (b_steps[last_v0_s].esum->uses & (RegMask{1} << 3)) == 0);
    const RtlExpr& rhs = pat.SetSrc();
    bool v0_born_pure_in_b = false;
    if (def_v0_s < last_v0_s) {
      for (size_t s = def_v0_s + 1; s > 0; --s) {
        const size_t idx = s - 1;
        if ((b_steps[idx].esum->defs & (RegMask{1} << 2)) != 0) {
          if ((b_steps[idx].esum->uses & (RegMask{1} << 2)) == 0 && !b_steps[idx].esum->is_call) {
            v0_born_pure_in_b = true;
            break;
          }
        } else if ((b_steps[idx].esum->uses & (RegMask{1} << 2)) != 0) {
          break;
        }
      }
    }
    const bool witness_b =
        (v0_born_pure_in_b && rhs.op != RtlOp::kMult && !rhs.children.empty() &&
         rhs.children[0].IsReg() && rhs.children[0].RegNo() == 2 && rhs.children[0].mode == dm);
    if (witness_a || witness_b) {
      return true;
    }
  }
  return false;
}

// Mirrors `optabs.c:2488-2525` (`emit_no_conflict_block`) + `flow.c:1917,1933,2387-2406`:
// for a post-reload `(clobber (reg:M target))` tagged `REG_LIBCALL`, kill target
// hard-register words overwritten before any exact subword read inside the
// `REG_LIBCALL..REG_RETVAL` span while preserving words that may carry a
// coalesced `REG_NO_CONFLICT` input live across the `CLOBBER`.
void CollectExactHardRegReadsForLibcall(const RtlExpr& expr, bool gp64, bool fp64,
                                        HardRegMask* reads) {
  switch (expr.op) {
    case RtlOp::kReg: {
      const int r = expr.RegNo();
      if (r >= 0 && r < kMipsFirstPseudoRegister) {
        *reads |= HardRegBitMask(r, expr.mode, gp64, fp64);
      }
      return;
    }
    case RtlOp::kSubreg: {
      if (!expr.children.empty() && expr.children[0].IsReg()) {
        const int base = expr.children[0].RegNo();
        if (base >= 0 && base < kMipsFirstPseudoRegister) {
          const int r = base + static_cast<int>(expr.int_val);
          if (r >= 0 && r < kMipsFirstPseudoRegister) {
            *reads |= HardRegBitMask(r, expr.mode, gp64, fp64);
          }
        }
        return;
      }
      break;
    }
    case RtlOp::kSet: {
      CollectExactHardRegReadsForLibcall(expr.SetSrc(), gp64, fp64, reads);
      const RtlExpr& dst = expr.SetDest();
      if (dst.op == RtlOp::kMem && !dst.children.empty()) {
        CollectExactHardRegReadsForLibcall(dst.children[0], gp64, fp64, reads);
      } else if (dst.op == RtlOp::kSubreg && !dst.children.empty() &&
                 dst.children[0].op == RtlOp::kMem && !dst.children[0].children.empty()) {
        CollectExactHardRegReadsForLibcall(dst.children[0].children[0], gp64, fp64, reads);
      } else if (dst.op == RtlOp::kZeroExtract || dst.op == RtlOp::kSignExtract ||
                 dst.op == RtlOp::kStrictLowPart) {
        CollectExactHardRegReadsForLibcall(dst, gp64, fp64, reads);
      }
      return;
    }
    case RtlOp::kClobber:
      return;
    default:
      break;
  }
  for (const RtlExpr& child : expr.children) {
    CollectExactHardRegReadsForLibcall(child, gp64, fp64, reads);
  }
}

void ApplyReloadLibcallClobberKillsInBlock(std::vector<HardRegInsnSummary>* block_sum, bool gp64,
                                           bool fp64) {
  for (size_t i = 0; i < block_sum->size(); ++i) {
    HardRegInsnSummary& isum = (*block_sum)[i];
    if (!isum.valid || isum.is_sequence || isum.top_pn.pattern.op != RtlOp::kClobber ||
        isum.top_pn.pattern.children.empty() || !isum.top_pn.pattern.children[0].IsHardReg()) {
      continue;
    }
    bool has_libcall = false;
    for (const RtlRegNote& note : isum.top_pn.reg_notes) {
      if (note.kind == RtlMachineMode::kRegLibcall) {
        has_libcall = true;
        break;
      }
    }
    if (!has_libcall) continue;
    const RtlExpr& target_reg = isum.top_pn.pattern.children[0];
    const HardRegMask target_mask = HardRegBitMask(target_reg.RegNo(), target_reg.mode, gp64, fp64);
    HardRegMask written = 0;
    HardRegMask read_before_write = 0;
    auto step = [&](const RtlPatternAndNotes& pn, const HardRegElemSummary& esum) -> bool {
      HardRegMask exact_reads = 0;
      CollectExactHardRegReadsForLibcall(pn.pattern, gp64, fp64, &exact_reads);
      read_before_write |= (exact_reads & ~written);
      written |= (esum.defs | esum.explicit_sets);
      for (const RtlRegNote& note : pn.reg_notes) {
        if (note.kind == RtlMachineMode::kRegRetval) return false;
      }
      return (written & target_mask) != target_mask;
    };
    for (size_t j = i + 1; j < block_sum->size(); ++j) {
      const HardRegInsnSummary& s = (*block_sum)[j];
      if (!s.valid || (!s.is_sequence && s.top_pn.pattern.op == RtlOp::kNote)) continue;
      if (s.is_call_seq || s.is_annulled_target_seq || (!s.is_sequence && s.single.is_call)) break;
      if (s.is_sequence) {
        if (!step(s.head_pn, s.head) || !step(s.slot_pn, s.slot)) break;
        continue;
      }
      if (!step(s.top_pn, s.single)) break;
    }
    const HardRegMask preserve = (read_before_write | ~written) & target_mask;
    isum.single.defs |= (target_mask & ~preserve);
  }
}

// Phase 1 of `RunHardRegDataflow`: parses all blocks, builds top-level
// instruction summaries, and populates `top_level_blocks` for
// `stack_frame_slot_classifier`.
RegMask SummarizeCfgBlocksForHardRegDataflow(
    const RtlControlFlowGraph& cfg, bool is_unoptimized,
    const absl::btree_set<std::string>& jt_table_labels,
    std::vector<std::vector<RtlPatternAndNotes>>* top_level_blocks, HardRegDataflowResult* res) {
  const size_t n_blocks = cfg.rpo_blocks.size();
  res->can_exit.assign(n_blocks, false);
  res->uses_epilogue_delay_at_exit.assign(n_blocks, false);
  res->live_in.assign(n_blocks, 0);
  res->live_out.assign(n_blocks, 0);
  res->block_summaries.resize(n_blocks);
  top_level_blocks->resize(n_blocks);

  RegMask any_integrated_ret = 0;
  if (cfg.sideband.epilogue_delay_pattern.has_value() &&
      !cfg.sideband.epilogue_delay_pattern->empty()) {
    auto ep_pn = ParsePatternAndNotes(*cfg.sideband.epilogue_delay_pattern);
    if (ep_pn.ok()) {
      RegMask dummy_args = 0;
      res->epilogue_delay =
          SummarizeHardRegSingleElem(*ep_pn, /*force_call=*/false, res->gp64, res->fp64,
                                     is_unoptimized, jt_table_labels, &dummy_args);
      res->has_epilogue_delay = true;
      any_integrated_ret |= res->epilogue_delay.integrated_ret_regs;
    }
  }

  for (size_t b = 0; b < n_blocks; ++b) {
    const RtlBasicBlock& blk = cfg.rpo_blocks[b];
    res->can_exit[b] = blk.successors.empty();
    bool ends_with_ret_insn = false;
    if (!blk.instructions.empty()) {
      auto last_p = ParsePatternAndNotes(blk.instructions.back());
      if (last_p.ok()) {
        if (IsReturnJumpPattern(last_p->pattern)) {
          ends_with_ret_insn = true;
          res->can_exit[b] = true;
        } else if (b + 1 == n_blocks && blk.successors.size() == 1 &&
                   IsConditionalJumpPattern(last_p->pattern)) {
          res->can_exit[b] = true;
        }
      }
    }
    res->uses_epilogue_delay_at_exit[b] =
        res->can_exit[b] && !ends_with_ret_insn && res->has_epilogue_delay;

    RegMask pending_arg_defs = 0;
    RegMask pending_di_pair_even = 0;
    res->block_summaries[b].resize(blk.instructions.size());
    (*top_level_blocks)[b].resize(blk.instructions.size());
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      HardRegInsnSummary& isum = res->block_summaries[b][i];
      auto pn = ParsePatternAndNotes(blk.instructions[i]);
      if (!pn.ok()) {
        continue;
      }
      isum.valid = true;
      isum.top_pn = std::move(*pn);
      const RtlInsn* src_rinsn = (i < blk.rtl_insns.size()) ? &blk.rtl_insns[i] : nullptr;
      if (isum.top_pn.pattern.op == RtlOp::kSequence && isum.top_pn.pattern.children.size() == 2) {
        auto h_pn = RtlPatternAndNotes::FromSequenceSubInsn(isum.top_pn.pattern.children[0]);
        auto s_pn = RtlPatternAndNotes::FromSequenceSubInsn(isum.top_pn.pattern.children[1]);
        if (h_pn.ok() && s_pn.ok()) {
          isum.is_sequence = true;
          isum.seq_head_wrap = isum.top_pn.pattern.children[0];
          isum.seq_slot_wrap = isum.top_pn.pattern.children[1];
          isum.head_pn = std::move(*h_pn);
          isum.slot_pn = std::move(*s_pn);
          isum.is_call_seq = (isum.seq_head_wrap.op == RtlOp::kCallInsn);
          if (isum.is_call_seq && !isum.head_pn.has_explicit_call_fusage && src_rinsn != nullptr &&
              src_rinsn->has_explicit_call_fusage) {
            isum.head_pn.has_explicit_call_fusage = true;
            isum.head_pn.call_fusage = src_rinsn->call_fusage;
            isum.top_pn.has_explicit_call_fusage = true;
            isum.top_pn.call_fusage = src_rinsn->call_fusage;
          }
          isum.is_annulled_target_seq =
              (isum.seq_head_wrap.op == RtlOp::kJumpInsn && isum.seq_head_wrap.flags.unchanging &&
               isum.seq_slot_wrap.flags.in_struct && i + 1 == blk.instructions.size());
          if (isum.is_call_seq) {
            isum.slot = SummarizeHardRegSingleElem(isum.slot_pn, /*force_call=*/false, res->gp64,
                                                   res->fp64, is_unoptimized, jt_table_labels,
                                                   &pending_arg_defs, &pending_di_pair_even);
            isum.head = SummarizeHardRegSingleElem(isum.head_pn, /*force_call=*/true, res->gp64,
                                                   res->fp64, is_unoptimized, jt_table_labels,
                                                   &pending_arg_defs, &pending_di_pair_even);
          } else {
            isum.head = SummarizeHardRegSingleElem(isum.head_pn, /*force_call=*/false, res->gp64,
                                                   res->fp64, is_unoptimized, jt_table_labels,
                                                   &pending_arg_defs, &pending_di_pair_even);
            isum.slot = SummarizeHardRegSingleElem(isum.slot_pn, /*force_call=*/false, res->gp64,
                                                   res->fp64, is_unoptimized, jt_table_labels,
                                                   &pending_arg_defs, &pending_di_pair_even);
          }
          any_integrated_ret |= isum.head.integrated_ret_regs | isum.slot.integrated_ret_regs;
          (*top_level_blocks)[b][i] = isum.top_pn;
          continue;
        }
      }
      if (!isum.top_pn.has_explicit_call_fusage && src_rinsn != nullptr &&
          src_rinsn->has_explicit_call_fusage) {
        isum.top_pn.has_explicit_call_fusage = true;
        isum.top_pn.call_fusage = src_rinsn->call_fusage;
      }
      isum.single = SummarizeHardRegSingleElem(isum.top_pn, /*force_call=*/false, res->gp64,
                                               res->fp64, is_unoptimized, jt_table_labels,
                                               &pending_arg_defs, &pending_di_pair_even);
      any_integrated_ret |= isum.single.integrated_ret_regs;
      (*top_level_blocks)[b][i] = isum.top_pn;
    }
    ApplyReloadLibcallClobberKillsInBlock(&res->block_summaries[b], res->gp64, res->fp64);
  }
  return any_integrated_ret;
}

// Phase 2 of `RunHardRegDataflow`: infers non-void scalar return registers
// (`$v0`/`$v1` or `$f0`/`$f1`) reaching all function exits when Stage 0 assembly
// lacks `REG_FUNCTION_VALUE_P` (`reg/i`) annotations.
RegMask InferStage0ExitReturnRegisterMask(const RtlControlFlowGraph& cfg, bool is_unoptimized,
                                          const HardRegDataflowResult& res) {
  const size_t n_blocks = cfg.rpo_blocks.size();
  if (n_blocks == 0) {
    return 0;
  }
  std::vector<bool> reachable(n_blocks, false);
  std::vector<size_t> worklist = {0};
  reachable[0] = true;
  while (!worklist.empty()) {
    const size_t u = worklist.back();
    worklist.pop_back();
    for (size_t v : cfg.rpo_blocks[u].successors) {
      if (v < n_blocks && !reachable[v]) {
        reachable[v] = true;
        worklist.push_back(v);
      }
    }
  }

  std::vector<RegMask> live_no_exit_in(n_blocks, 0);
  auto has_ft_edge = [&](size_t b) -> bool {
    if (b + 1 >= n_blocks) return false;
    const auto& succs = cfg.rpo_blocks[b].successors;
    return std::find(succs.begin(), succs.end(), b + 1) != succs.end();
  };
  bool changed_no_exit = true;
  while (changed_no_exit) {
    changed_no_exit = false;
    for (size_t rev = n_blocks; rev > 0; --rev) {
      const size_t b = rev - 1;
      RegMask up = 0;
      for (size_t sb : cfg.rpo_blocks[b].successors) {
        if (sb < n_blocks) up |= live_no_exit_in[sb];
      }
      for (auto it = res.block_summaries[b].rbegin(); it != res.block_summaries[b].rend(); ++it) {
        if (!it->valid) continue;
        if (it->is_sequence) {
          if (it->is_call_seq) {
            up = (up & ~it->head.defs) | it->head.uses;
            up = (up & ~it->slot.defs) | it->slot.uses;
          } else if (it->is_annulled_target_seq && has_ft_edge(b)) {
            RegMask taken_up = 0;
            for (size_t sb : cfg.rpo_blocks[b].successors) {
              if (sb != b + 1 && sb < n_blocks) taken_up |= live_no_exit_in[sb];
            }
            const RegMask before_slot =
                ((taken_up & ~it->slot.defs) | it->slot.uses) | live_no_exit_in[b + 1];
            up = (before_slot & ~it->head.defs) | it->head.uses;
          } else {
            up = (up & ~it->slot.defs) | it->slot.uses;
            up = (up & ~it->head.defs) | it->head.uses;
          }
        } else {
          up = (up & ~it->single.defs) | it->single.uses;
        }
      }
      up &= ~RegMask{1};
      if (up != live_no_exit_in[b]) {
        live_no_exit_in[b] = up;
        changed_no_exit = true;
      }
    }
  }

  auto step_def = [](const HardRegElemSummary& e, RegMask state) -> RegMask {
    state &= ~(e.defs & ~e.explicit_sets);
    state |= (e.explicit_sets & kRetCandMask);
    return state;
  };
  auto step_unread_any = [](const HardRegElemSummary& e, RegMask state) -> RegMask {
    state &= ~(e.uses | e.defs);
    state |= (e.explicit_sets & kRetCandMask);
    return state;
  };
  auto step_unread_noncall = [](const HardRegElemSummary& e, RegMask state) -> RegMask {
    state &= ~(e.uses | e.defs);
    if (!e.is_call) {
      state |= (e.explicit_sets & kRetCandMask);
    }
    return state;
  };

  std::vector<RegMask> must_def_in(n_blocks, kRetCandMask);
  std::vector<RegMask> must_unread_in(n_blocks, kRetCandMask);
  std::vector<RegMask> may_noncall_in(n_blocks, 0);
  must_def_in[0] = 0;
  must_unread_in[0] = 0;
  std::vector<RegMask> must_def_exit(n_blocks, kRetCandMask);
  std::vector<RegMask> must_unread_exit(n_blocks, kRetCandMask);
  std::vector<RegMask> may_noncall_exit(n_blocks, 0);
  std::vector<bool> has_pred_init(n_blocks, false);
  has_pred_init[0] = true;

  bool changed_fwd = true;
  while (changed_fwd) {
    changed_fwd = false;
    std::vector<RegMask> next_def_in(n_blocks, kRetCandMask);
    std::vector<RegMask> next_unread_in(n_blocks, kRetCandMask);
    std::vector<RegMask> next_noncall_in = may_noncall_in;
    std::vector<bool> next_has_pred(n_blocks, false);
    next_def_in[0] = 0;
    next_unread_in[0] = 0;
    next_has_pred[0] = true;

    for (size_t b = 0; b < n_blocks; ++b) {
      if (!reachable[b] || !has_pred_init[b]) continue;
      RegMask cur_def = must_def_in[b];
      RegMask cur_unread = must_unread_in[b];
      RegMask cur_noncall = may_noncall_in[b];
      const size_t n_insns = res.block_summaries[b].size();
      const bool is_cond_branch_blk = (cfg.rpo_blocks[b].successors.size() >= 2) ||
                                      (res.can_exit[b] && !cfg.rpo_blocks[b].successors.empty()) ||
                                      (!res.block_summaries[b].empty() &&
                                       res.block_summaries[b].back().is_annulled_target_seq &&
                                       !cfg.rpo_blocks[b].successors.empty());
      RegMask taken_def = 0;
      RegMask taken_unread = 0;
      RegMask taken_noncall = 0;
      RegMask ft_def = 0;
      RegMask ft_unread = 0;
      RegMask ft_noncall = 0;
      bool split_branch_edges = false;

      for (size_t i = 0; i < n_insns; ++i) {
        const HardRegInsnSummary& isum = res.block_summaries[b][i];
        if (!isum.valid) continue;
        if (isum.is_sequence && !isum.is_call_seq && is_cond_branch_blk && i + 1 == n_insns) {
          const RegMask h_def = step_def(isum.head, cur_def);
          const RegMask h_unread = step_unread_any(isum.head, cur_unread);
          const RegMask h_noncall = step_unread_noncall(isum.head, cur_noncall);
          if (isum.is_annulled_target_seq) {
            ft_def = h_def;
            ft_unread = h_unread;
            ft_noncall = h_noncall;
            taken_def = step_def(isum.slot, h_def);
            taken_unread = step_unread_any(isum.slot, h_unread);
            taken_noncall = step_unread_noncall(isum.slot, h_noncall);
          } else {
            const RegMask raw_def = step_def(isum.slot, h_def);
            const RegMask raw_unread = step_unread_any(isum.slot, h_unread);
            const RegMask raw_noncall = step_unread_noncall(isum.slot, h_noncall);
            RegMask taken_live_no_exit = 0;
            for (size_t sb : cfg.rpo_blocks[b].successors) {
              if (sb != b + 1 && sb < n_blocks) taken_live_no_exit |= live_no_exit_in[sb];
            }
            const RegMask ft_live_no_exit = (b + 1 < n_blocks) ? live_no_exit_in[b + 1] : 0;
            const RegMask stolen_ft =
                isum.slot.explicit_sets & ft_live_no_exit & ~taken_live_no_exit;
            const RegMask stolen_tgt =
                isum.slot.explicit_sets & isum.head.uses & taken_live_no_exit & ~ft_live_no_exit;
            ft_def = (raw_def & ~stolen_tgt) | (h_def & ~isum.slot.defs);
            ft_unread = raw_unread & ~stolen_tgt;
            ft_noncall = raw_noncall & ~stolen_tgt;
            taken_def = raw_def;
            taken_unread = raw_unread & ~stolen_ft;
            taken_noncall = raw_noncall & ~stolen_ft;
          }
          cur_def = ft_def;
          cur_unread = ft_unread;
          cur_noncall = ft_noncall;
          split_branch_edges = true;
          break;
        }
        if (isum.is_sequence) {
          if (isum.is_call_seq) {
            cur_def = step_def(isum.head, step_def(isum.slot, cur_def));
            cur_unread = step_unread_any(isum.head, step_unread_any(isum.slot, cur_unread));
            cur_noncall =
                step_unread_noncall(isum.head, step_unread_noncall(isum.slot, cur_noncall));
          } else {
            cur_def = step_def(isum.slot, step_def(isum.head, cur_def));
            cur_unread = step_unread_any(isum.slot, step_unread_any(isum.head, cur_unread));
            cur_noncall =
                step_unread_noncall(isum.slot, step_unread_noncall(isum.head, cur_noncall));
          }
        } else {
          cur_def = step_def(isum.single, cur_def);
          cur_unread = step_unread_any(isum.single, cur_unread);
          cur_noncall = step_unread_noncall(isum.single, cur_noncall);
        }
      }

      must_def_exit[b] = cur_def;
      must_unread_exit[b] = cur_unread;
      may_noncall_exit[b] = cur_noncall;

      const bool both_edges_to_ft =
          split_branch_edges && !cfg.rpo_blocks[b].successors.empty() &&
          std::all_of(cfg.rpo_blocks[b].successors.begin(), cfg.rpo_blocks[b].successors.end(),
                      [b](size_t s) { return s == b + 1; });
      for (size_t sb : cfg.rpo_blocks[b].successors) {
        if (sb >= n_blocks) continue;
        const bool is_ft = (sb == b + 1);
        RegMask e_def = both_edges_to_ft
                            ? (ft_def & taken_def)
                            : (split_branch_edges ? (is_ft ? ft_def : taken_def) : cur_def);
        const RegMask e_unread =
            both_edges_to_ft
                ? (ft_unread & taken_unread)
                : (split_branch_edges ? (is_ft ? ft_unread : taken_unread) : cur_unread);
        RegMask e_noncall =
            both_edges_to_ft
                ? (ft_noncall | taken_noncall)
                : (split_branch_edges ? (is_ft ? ft_noncall : taken_noncall) : cur_noncall);
        if (cfg.rpo_blocks[b].successors.size() >= 2 &&
            (live_no_exit_in[sb] & (RegMask{1} << 3)) == 0) {
          bool sibling_uses_r3_only = false;
          for (size_t other_sb : cfg.rpo_blocks[b].successors) {
            if (other_sb != sb && other_sb < n_blocks &&
                (live_no_exit_in[other_sb] & (RegMask{1} << 3)) != 0 &&
                (live_no_exit_in[other_sb] & (RegMask{1} << 2)) == 0) {
              sibling_uses_r3_only = true;
              break;
            }
          }
          if (sibling_uses_r3_only) {
            e_def &= ~(RegMask{1} << 3);
            e_noncall &= ~(RegMask{1} << 3);
          }
        }
        if (sb != 0) {
          next_def_in[sb] &= e_def;
          next_unread_in[sb] &= e_unread;
          next_has_pred[sb] = true;
        }
        next_noncall_in[sb] |= e_noncall;
      }
    }

    for (size_t b = 0; b < n_blocks; ++b) {
      if (!reachable[b]) continue;
      if (next_has_pred[b] != has_pred_init[b] || next_def_in[b] != must_def_in[b] ||
          next_unread_in[b] != must_unread_in[b] || next_noncall_in[b] != may_noncall_in[b]) {
        has_pred_init[b] = next_has_pred[b];
        must_def_in[b] = next_def_in[b];
        must_unread_in[b] = next_unread_in[b];
        may_noncall_in[b] = next_noncall_in[b];
        changed_fwd = true;
      }
    }
  }

  RegMask all_exits_def = kRetCandMask;
  RegMask all_exits_unread = kRetCandMask;
  RegMask any_exit_noncall = 0;
  bool saw_reachable_exit = false;
  for (size_t b = 0; b < n_blocks; ++b) {
    if (!reachable[b] || !res.can_exit[b]) continue;
    saw_reachable_exit = true;
    RegMask ex_def = must_def_exit[b];
    RegMask ex_unread = must_unread_exit[b];
    RegMask ex_noncall = may_noncall_exit[b];
    if (res.uses_epilogue_delay_at_exit[b]) {
      ex_def = step_def(res.epilogue_delay, ex_def);
      ex_unread = step_unread_any(res.epilogue_delay, ex_unread);
      ex_noncall = step_unread_noncall(res.epilogue_delay, ex_noncall);
    }
    all_exits_def &= ex_def;
    all_exits_unread &= ex_unread;
    any_exit_noncall |= ex_noncall;
  }
  if (!saw_reachable_exit) {
    return 0;
  }

  RegMask inferred = ((all_exits_def & any_exit_noncall) | all_exits_unread) & kRetCandMask;
  if ((inferred & (RegMask{1} << 32)) != 0) {
    const bool prefer_f0 =
        ((all_exits_unread & (RegMask{1} << 2)) == 0 ||
         (all_exits_unread & (RegMask{1} << 32)) != 0) &&
        (res.epilogue_delay.explicit_sets & ((RegMask{1} << 2) | (RegMask{1} << 3))) == 0;
    if (prefer_f0) {
      inferred &= ~((RegMask{1} << 2) | (RegMask{1} << 3));
    } else {
      inferred &= ~((RegMask{1} << 32) | (RegMask{1} << 33));
    }
  } else {
    inferred &= ~(RegMask{1} << 33);
  }
  if ((inferred & (RegMask{1} << 2)) == 0) {
    inferred &= ~(RegMask{1} << 3);
  }
  if (!res.gp64 && (inferred & (RegMask{1} << 3)) != 0) {
    bool has_di_v0 = false;
    bool loop_derefs_and_bumps_v1 = false;
    bool exit_sets_narrow_v0_without_v1 = false;
    bool narrow_v1_feeds_v0 = false;
    auto check_di_v0 = [&](const RtlExpr& pat) {
      pat.Visit([&](const RtlExpr& n) {
        if (n.IsReg() && !n.IsArgPointerReg() && n.RegNo() == 2 && n.mode == RtlMachineMode::kDi) {
          has_di_v0 = true;
        }
      });
    };
    auto expr_derefs_v1 = [](const RtlExpr& pat) {
      bool hit = false;
      pat.Visit([&](const RtlExpr& n) {
        if (n.op == RtlOp::kMem) {
          n.Visit([&](const RtlExpr& ch) {
            if (ch.IsReg() && !ch.IsArgPointerReg() && ch.RegNo() == 3) hit = true;
          });
        }
      });
      return hit;
    };
    auto expr_narrow_v1_feeds_v0 = [](const RtlExpr& root) {
      bool hit = false;
      root.Visit([&](const RtlExpr& n) {
        if (n.IsSet() && n.SetDest().IsReg() && !n.SetDest().IsArgPointerReg() &&
            n.SetDest().RegNo() == 2 && n.SetDest().mode != RtlMachineMode::kDi) {
          n.SetSrc().Visit([&](const RtlExpr& ch) {
            if (ch.IsReg() && !ch.IsArgPointerReg() && ch.RegNo() == 3 &&
                ch.mode != RtlMachineMode::kDi) {
              hit = true;
            }
          });
        }
      });
      return hit;
    };
    for (size_t b = 0; b < n_blocks; ++b) {
      if (!reachable[b]) continue;
      bool has_backedge = false;
      for (size_t succ : cfg.rpo_blocks[b].successors) {
        if (succ <= b) has_backedge = true;
      }
      bool b_derefs_v1 = false;
      RegMask b_defs = 0;
      for (const HardRegInsnSummary& isum : res.block_summaries[b]) {
        if (!isum.valid) continue;
        if (isum.is_sequence) {
          check_di_v0(isum.head_pn.pattern);
          check_di_v0(isum.slot_pn.pattern);
          b_derefs_v1 = b_derefs_v1 || expr_derefs_v1(isum.head_pn.pattern) ||
                        expr_derefs_v1(isum.slot_pn.pattern);
          narrow_v1_feeds_v0 = narrow_v1_feeds_v0 ||
                               expr_narrow_v1_feeds_v0(isum.head_pn.pattern) ||
                               expr_narrow_v1_feeds_v0(isum.slot_pn.pattern);
          b_defs |= isum.head.defs | isum.slot.defs;
        } else {
          check_di_v0(isum.top_pn.pattern);
          b_derefs_v1 = b_derefs_v1 || expr_derefs_v1(isum.top_pn.pattern);
          narrow_v1_feeds_v0 = narrow_v1_feeds_v0 || expr_narrow_v1_feeds_v0(isum.top_pn.pattern);
          b_defs |= isum.single.defs;
        }
      }
      if (has_backedge && (b_defs & (RegMask{1} << 3)) != 0 && b_derefs_v1) {
        loop_derefs_and_bumps_v1 = true;
      }
      if (res.can_exit[b]) {
        RegMask ex_b_defs = b_defs;
        if (res.uses_epilogue_delay_at_exit[b]) ex_b_defs |= res.epilogue_delay.defs;
        if ((ex_b_defs & (RegMask{1} << 2)) != 0 && (ex_b_defs & (RegMask{1} << 3)) == 0) {
          exit_sets_narrow_v0_without_v1 = true;
        }
      }
    }
    if (cfg.sideband.epilogue_delay_pattern.has_value()) {
      if (auto ep = ParsePatternAndNotes(*cfg.sideband.epilogue_delay_pattern); ep.ok()) {
        check_di_v0(ep->pattern);
        narrow_v1_feeds_v0 = narrow_v1_feeds_v0 || expr_narrow_v1_feeds_v0(ep->pattern);
      }
    }
    if (!has_di_v0 && (loop_derefs_and_bumps_v1 || narrow_v1_feeds_v0) &&
        exit_sets_narrow_v0_without_v1) {
      inferred &= ~(RegMask{1} << 3);
    }
  }
  if (!is_unoptimized && (res.live_at_exit & kRetCandMask) == 0 && (inferred & kRetCandMask) == 0 &&
      (all_exits_def & (RegMask{1} << 2)) != 0 &&
      InferExitV0LivenessFromBlockReads(cfg, res, reachable)) {
    inferred |= (RegMask{1} << 2);
  }
  return inferred;
}

// Computes per-instruction suppressed-use masks in `B0` for MIPS prologue
// callee-saved register save stores emitted by `mips_expand_prologue` ->
// `save_restore_insns(TRUE, ...)` (`config/mips/mips.c:4587-4820, 5022-5053`).
// Because `toplev.c:2983` (`flow_analysis`) computes `basic_block_live_at_start`
// BEFORE `toplev.c:3103` (`thread_prologue_and_epilogue_insns`), prologue saves
// never mark saved registers live at entry of `B0` (which `reorg.c:2193-2208,
// 2512-2664` reads when `find_basic_block` walks back past a fallthrough into
// `B0`).
std::vector<std::pair<RegMask, RegMask>> ComputeB0PrologueSaveSuppressedUsesFromSummaries(
    const std::vector<HardRegInsnSummary>& b0_sums, bool gp64, bool fp64) {
  std::vector<std::pair<RegMask, RegMask>> suppressed;
  if (b0_sums.empty()) return suppressed;
  suppressed.assign(b0_sums.size(), {0, 0});

  bool saw_sp_dec = false;
  int64_t b0_tsize = 0;
  bool large_frame_base_live = false;
  RegMask defined_in_b0 = 0;
  RegMask saved_in_b0 = 0;

  auto is_sp_alloc = [&](const RtlExpr& pat, int64_t* out_tsize) -> bool {
    if (!pat.IsSet() || !pat.SetDest().IsHardReg() || pat.SetDest().RegNo() != 29) return false;
    const RtlExpr& src = pat.SetSrc();
    if (src.children.size() != 2 || !src.children[0].IsHardReg() || src.children[0].RegNo() != 29) {
      return false;
    }
    if (src.op == RtlOp::kMinus) {
      if (src.children[1].IsConstInt() && src.children[1].int_val > 0) {
        *out_tsize = src.children[1].int_val;
        return true;
      }
      if (src.children[1].IsHardReg()) {
        *out_tsize = 0;  // Large-frame `tsize > 32767` (`config/mips/mips.c:5029-5041`).
        return true;
      }
    } else if (src.op == RtlOp::kPlus && src.children[1].IsConstInt() &&
               src.children[1].int_val < 0) {
      *out_tsize = -src.children[1].int_val;
      return true;
    }
    return false;
  };
  auto is_large_frame_base_setup = [](const RtlExpr& pat) -> bool {
    // `config/mips/mips.c:4639-4667, 4750-4778`: `MIPS_TEMP2_REGNUM` (13)
    // initialized as `large_reg + sp` or `tmp + sp`.
    if (!pat.IsSet() || !pat.SetDest().IsHardReg() || pat.SetDest().RegNo() != 13) return false;
    const RtlExpr& src = pat.SetSrc();
    return src.op == RtlOp::kPlus && src.children.size() == 2 &&
           ((src.children[0].IsHardReg() && src.children[0].RegNo() == 29) ||
            (src.children[1].IsHardReg() && src.children[1].RegNo() == 29));
  };
  auto check_elem = [&](const RtlPatternAndNotes& pn, const HardRegElemSummary& esum,
                        RegMask* out_suppressed) -> bool {
    if (esum.is_call) return false;
    const RtlExpr& pat = pn.pattern;
    if (!saw_sp_dec) {
      int64_t tsize = 0;
      if (is_sp_alloc(pat, &tsize)) {
        saw_sp_dec = true;
        b0_tsize = tsize;
      }
      defined_in_b0 |= esum.defs;
      return true;
    }
    if (is_large_frame_base_setup(pat)) {
      large_frame_base_live = true;
      defined_in_b0 |= esum.defs;
      return true;
    }
    if (pat.IsSet() && pat.SetDest().IsMem() && pat.SetDest().children.size() == 1 &&
        !pat.SetDest().flags.volatil && !pat.SetDest().flags.in_struct &&
        !pat.SetDest().flags.unchanging && pat.SetSrc().IsHardReg()) {
      const int sr = pat.SetSrc().RegNo();
      const bool is_saveable_reg = IsCalleeSavedMipsReg(sr) || sr == 31;
      const auto sp_off = ExtractStackBaseOffset(pat.SetDest().children[0], 29);
      const bool sp_addr_ok =
          sp_off.has_value() && *sp_off >= 0 && (b0_tsize <= 0 || *sp_off < b0_tsize);
      const bool large_addr_ok = large_frame_base_live &&
                                 ExtractStackBaseOffset(pat.SetDest().children[0], 13).has_value();
      if (is_saveable_reg && (sp_addr_ok || large_addr_ok) &&
          !HasRegNote(pn.reg_notes, RtlMachineMode::kRegDead, sr)) {
        const RegMask rm = HardRegBitMask(sr, pat.SetSrc().mode, gp64, fp64);
        if ((defined_in_b0 & rm) == 0 && (saved_in_b0 & rm) == 0) {
          *out_suppressed |= rm;
          saved_in_b0 |= rm;
        }
      }
    }
    if ((esum.defs & (RegMask{1} << 13)) != 0) large_frame_base_live = false;
    defined_in_b0 |= esum.defs;
    return true;
  };

  for (size_t i = 0; i < b0_sums.size(); ++i) {
    const HardRegInsnSummary& isum = b0_sums[i];
    if (!isum.valid) continue;
    if (isum.is_sequence) {
      if (isum.is_call_seq) {
        // Delay slot executes before the call transfers control.
        check_elem(isum.slot_pn, isum.slot, &suppressed[i].second);
        break;
      }
      if (!check_elem(isum.head_pn, isum.head, &suppressed[i].first)) break;
      if (isum.seq_slot_wrap.flags.in_struct ||
          !check_elem(isum.slot_pn, isum.slot, &suppressed[i].second)) {
        break;
      }
    } else if (!check_elem(isum.top_pn, isum.single, &suppressed[i].first)) {
      break;
    }
  }
  return suppressed;
}

// Phase 3 of `RunHardRegDataflow`: solves the backward liveness fixed point
// across `cfg` (including `reorg.c:2699-2748` `mark_target_live_regs` markers
// when `dbr_post_simple_markers` is true).
void SolveBackwardHardRegLivenessFixpoint(const RtlControlFlowGraph& cfg,
                                          bool dbr_post_simple_markers,
                                          HardRegDataflowResult* res) {
  const size_t n_blocks = cfg.rpo_blocks.size();
  res->live_di_pairs_in.assign(n_blocks, 0);
  res->live_di_pairs_out.assign(n_blocks, 0);
  const std::vector<RegMask> may_ret_def_exit = ComputeMayRetDefExit(cfg, *res, kRetCandMask);
  const std::vector<std::pair<RegMask, RegMask>> b0_prologue_suppressed =
      res->block_summaries.empty() ? std::vector<std::pair<RegMask, RegMask>>{}
                                   : ComputeB0PrologueSaveSuppressedUsesFromSummaries(
                                         res->block_summaries[0], res->gp64, res->fp64);
  std::optional<RtlPatternAndNotes> epilogue_delay_pn;
  if (res->has_epilogue_delay && cfg.sideband.epilogue_delay_pattern.has_value() &&
      !cfg.sideband.epilogue_delay_pattern->empty()) {
    if (auto ep = ParsePatternAndNotes(*cfg.sideband.epilogue_delay_pattern); ep.ok()) {
      epilogue_delay_pn = std::move(*ep);
    }
  }
  auto exit_live_for_block = [&](size_t b) -> std::pair<RegMask, uint32_t> {
    if (!res->can_exit[b]) return {0, 0};
    const RegMask base_exit_live = (res->live_at_exit & ~kRetCandMask) |
                                   (res->live_at_exit & kRetCandMask & may_ret_def_exit[b]);
    uint32_t base_exit_di =
        (!res->gp64 && (base_exit_live & (RegMask{3} << 2)) == (RegMask{3} << 2))
            ? (uint32_t{1} << 1)
            : 0;
    if (res->uses_epilogue_delay_at_exit[b]) {
      RegMask ep_defs_to_kill = res->epilogue_delay.defs;
      if (epilogue_delay_pn.has_value()) {
        ep_defs_to_kill &= ~NonKillPartialMultiWordWriteMask(
            *epilogue_delay_pn, res->gp64, res->fp64, base_exit_di, base_exit_live);
      }
      const RegMask before_ep = (base_exit_live & ~ep_defs_to_kill) | res->epilogue_delay.uses;
      const uint32_t before_ep_di =
          epilogue_delay_pn.has_value()
              ? StepDiPairsBackward(*epilogue_delay_pn, res->gp64, ep_defs_to_kill, before_ep,
                                    base_exit_di)
              : (base_exit_di & DiPairMaskFromLiveHardRegs(before_ep));
      return {before_ep, before_ep_di};
    }
    return {base_exit_live, base_exit_di};
  };
  auto has_fallthrough_edge = [&](size_t b) -> bool {
    if (b + 1 >= n_blocks) return false;
    const auto& succs = cfg.rpo_blocks[b].successors;
    return std::find(succs.begin(), succs.end(), b + 1) != succs.end();
  };
  auto taken_also_goes_to_ft = [&](size_t b) -> bool {
    if (b + 1 >= n_blocks) return false;
    const auto& succs = cfg.rpo_blocks[b].successors;
    return !succs.empty() &&
           std::all_of(succs.begin(), succs.end(), [b](size_t s) { return s == b + 1; });
  };
  auto step_elem = [&](const RtlPatternAndNotes& pn, const HardRegElemSummary& es,
                       RegMask suppress_uses, RegMask after_live,
                       uint32_t after_di) -> std::pair<RegMask, uint32_t> {
    const RegMask non_kill =
        NonKillPartialMultiWordWriteMask(pn, res->gp64, res->fp64, after_di, after_live);
    const RegMask defs_to_kill = es.defs & ~non_kill;
    const RegMask before_live = (after_live & ~defs_to_kill) | (es.uses & ~suppress_uses);
    const uint32_t before_di =
        StepDiPairsBackward(pn, res->gp64, defs_to_kill, before_live, after_di);
    return {before_live, before_di};
  };
  auto backward_transfer = [&](const HardRegInsnSummary& isum, size_t b, size_t i,
                               RegMask after_live,
                               uint32_t after_di) -> std::pair<RegMask, uint32_t> {
    if (!isum.valid) return {after_live, after_di};
    const RegMask suppress_head =
        (b == 0 && i < b0_prologue_suppressed.size()) ? b0_prologue_suppressed[i].first : 0;
    const RegMask suppress_slot =
        (b == 0 && i < b0_prologue_suppressed.size()) ? b0_prologue_suppressed[i].second : 0;
    if (isum.is_sequence) {
      if (isum.is_call_seq) {
        const auto [before_call, di_before_call] =
            step_elem(isum.head_pn, isum.head, suppress_head, after_live, after_di);
        return step_elem(isum.slot_pn, isum.slot, suppress_slot, before_call, di_before_call);
      }
      if (isum.is_annulled_target_seq && has_fallthrough_edge(b)) {
        auto [taken_live, taken_di] = exit_live_for_block(b);
        for (size_t sb : cfg.rpo_blocks[b].successors) {
          if ((sb != b + 1 || taken_also_goes_to_ft(b)) && sb < n_blocks) {
            taken_live |= res->live_in[sb];
            taken_di |= res->live_di_pairs_in[sb];
          }
        }
        const auto [slot_taken_live, slot_taken_di] =
            step_elem(isum.slot_pn, isum.slot, suppress_slot, taken_live, taken_di);
        const RegMask before_slot = slot_taken_live | res->live_in[b + 1];
        const uint32_t di_before_slot = slot_taken_di | res->live_di_pairs_in[b + 1];
        return step_elem(isum.head_pn, isum.head, suppress_head, before_slot, di_before_slot);
      }
      const auto [before_slot, di_before_slot] =
          step_elem(isum.slot_pn, isum.slot, suppress_slot, after_live, after_di);
      return step_elem(isum.head_pn, isum.head, suppress_head, before_slot, di_before_slot);
    }
    return step_elem(isum.top_pn, isum.single, suppress_head, after_live, after_di);
  };

  bool changed_bwd = true;
  while (changed_bwd) {
    changed_bwd = false;
    for (size_t rev = n_blocks; rev > 0; --rev) {
      const size_t b = rev - 1;
      auto [out_mask, out_di] = exit_live_for_block(b);
      for (size_t sb : cfg.rpo_blocks[b].successors) {
        if (sb < n_blocks) {
          out_mask |= res->live_in[sb];
          out_di |= res->live_di_pairs_in[sb];
        }
      }
      res->live_out[b] = out_mask;
      res->live_di_pairs_out[b] = out_di;
      RegMask cur = out_mask;
      uint32_t cur_di = out_di;
      for (size_t rev_i = res->block_summaries[b].size(); rev_i > 0; --rev_i) {
        const size_t i = rev_i - 1;
        const HardRegInsnSummary& isum = res->block_summaries[b][i];
        if (isum.valid && !isum.is_sequence && isum.top_pn.pattern.op == RtlOp::kUse &&
            i + 1 < res->block_summaries[b].size() && res->block_summaries[b][i + 1].valid &&
            res->block_summaries[b][i + 1].is_sequence &&
            IsReturnJumpPattern(res->block_summaries[b][i + 1].top_pn.pattern)) {
          cur = (cur & ~isum.single.defs) |
                (isum.single.uses & ~res->block_summaries[b][i + 1].slot.defs);
          cur_di = StepDiPairsBackward(isum.top_pn, res->gp64, isum.single.defs, cur, cur_di) &
                   DiPairMaskFromLiveHardRegs(cur);
          continue;
        }
        std::tie(cur, cur_di) = backward_transfer(isum, b, i, cur, cur_di);
      }
      if (b == 0 && cfg.sideband.frame_pointer_needed) {
        // `reload1.c:1948`: `HARD_FRAME_POINTER_REGNUM` is marked live in
        // `basic_block_live_at_start` for every block when `frame_pointer_needed`.
        cur |= (RegMask{1} << 30);
      }
      cur &= ~RegMask{1};
      cur_di &= DiPairMaskFromLiveHardRegs(cur);
      if (cur != res->live_in[b] || cur_di != res->live_di_pairs_in[b]) {
        res->live_in[b] = cur;
        res->live_di_pairs_in[b] = cur_di;
        changed_bwd = true;
      }
    }
  }

  if (dbr_post_simple_markers) {
    // `reorg.c:2681-2780` (`mark_target_live_regs`): a non-annulled `SEQUENCE`
    // whose jump breaks the forward scan (`reorg.c:2725-2740`, i.e., a
    // conditional branch or `(parallel [(return) ...])` whose `GET_CODE` is
    // `PARALLEL` rather than `RETURN`) and whose slot was moved forward by
    // `fill_simple_delay_slots` leaves an `update_block` `(use (insn slot))`
    // marker (`reorg.c:2245, 2704-2705`) that sets `slot.explicit_sets` in
    // `res->regs`. A register in `slot.explicit_sets` stays set unless a
    // subsequent active prefix insn clears it via `scratch = set.regs &
    // ~needed.regs` (`reorg.c:2745-2747`); if the final prefix insn defines a
    // reg that `slot` reads and writes, `reorg.c:2922-2924` guarantees the
    // marker sits immediately before the breaking jump with no later active
    // insn to clear it. Forward scanning breaks at conditional/parallel-return
    // jumps, so these marker bits propagate backward only across
    // single-successor fallthrough or unconditional-jump chains.
    std::vector<RegMask> marker_live(n_blocks, 0);
    std::vector<RegMask> marker_needed(n_blocks, 0);
    for (size_t b = 0; b < n_blocks; ++b) {
      if (res->block_summaries[b].size() < 2) {
        continue;
      }
      std::vector<const HardRegInsnSummary*> active_insns;
      active_insns.reserve(res->block_summaries[b].size());
      for (const HardRegInsnSummary& s : res->block_summaries[b]) {
        if (s.valid && (s.is_sequence || !s.single.is_note_or_pseudo)) {
          active_insns.push_back(&s);
        }
      }
      if (active_insns.size() < 2) {
        continue;
      }
      const HardRegInsnSummary* last_active = active_insns.back();
      const bool is_breaking_jump_seq =
          cfg.rpo_blocks[b].successors.size() >= 2 ||
          (cfg.rpo_blocks[b].successors.empty() && last_active->head_pn.pattern.IsParallel() &&
           IsReturnJumpPattern(last_active->head_pn.pattern));
      if (!is_breaking_jump_seq || !last_active->is_sequence || last_active->is_call_seq ||
          last_active->is_annulled_target_seq || last_active->seq_slot_wrap.flags.in_struct ||
          last_active->slot.explicit_sets == 0) {
        continue;
      }
      bool has_prefix_seq = false;
      RegMask prefix_defs = 0;
      RegMask prefix_uses = 0;
      for (size_t ai = 0; ai + 1 < active_insns.size(); ++ai) {
        const HardRegInsnSummary* prefix = active_insns[ai];
        if (prefix->is_sequence) {
          has_prefix_seq = true;
          break;
        }
        prefix_defs |= prefix->single.defs;
        prefix_uses |= prefix->single.uses;
      }
      if (has_prefix_seq) {
        continue;
      }
      const HardRegInsnSummary* last_prefix = active_insns[active_insns.size() - 2];
      const bool marker_immediately_before_jump =
          (last_prefix->single.defs & last_active->slot.uses & last_active->slot.explicit_sets) !=
          0;
      const RegMask killed_by_prefix =
          marker_immediately_before_jump ? 0 : (prefix_defs & ~prefix_uses);
      const RegMask surviving =
          (last_active->slot.explicit_sets & ~last_active->head.uses) & ~killed_by_prefix;
      marker_live[b] = surviving & ~RegMask{1};
      marker_needed[b] = marker_live[b] & prefix_uses;
    }

    bool changed_marker = true;
    while (changed_marker) {
      changed_marker = false;
      for (size_t rev = n_blocks; rev > 0; --rev) {
        const size_t b = rev - 1;
        if (cfg.rpo_blocks[b].successors.size() != 1 ||
            !cfg.rpo_blocks[b].addr_vec_targets.empty()) {
          continue;
        }
        const size_t succ = cfg.rpo_blocks[b].successors[0];
        if (succ >= n_blocks || marker_live[succ] == 0) {
          continue;
        }
        RegMask b_defs = 0;
        RegMask b_uses = 0;
        for (const HardRegInsnSummary& s : res->block_summaries[b]) {
          if (!s.valid) {
            continue;
          }
          if (s.is_sequence) {
            b_defs |= s.head.defs | s.slot.defs;
            b_uses |= s.head.uses | s.slot.uses;
          } else if (!s.single.is_note_or_pseudo) {
            b_defs |= s.single.defs;
            b_uses |= s.single.uses;
          }
        }
        const RegMask prop = marker_live[succ] & ~((b_defs & ~b_uses) & ~marker_needed[succ]);
        const RegMask next_live = marker_live[b] | prop;
        const RegMask next_needed = marker_needed[b] | (prop & (marker_needed[succ] | b_uses));
        if (next_live != marker_live[b] || next_needed != marker_needed[b]) {
          marker_live[b] = next_live;
          marker_needed[b] = next_needed;
          changed_marker = true;
        }
      }
    }

    for (size_t b = 0; b < n_blocks; ++b) {
      res->live_in[b] |= (marker_live[b] & ~RegMask{1});
    }
  }
}

}  // namespace

HardRegMask HardRegBitMask(int regno, RtlMachineMode mode, bool gp64, bool fp64) {
  if (regno < 0 || regno >= kMipsFirstPseudoRegister) {
    return 0;
  }
  const int nregs = MipsHardRegNregs(regno, mode, gp64, fp64);
  HardRegMask mask = 0;
  for (int r = regno; r < regno + nregs && r < kMipsFirstPseudoRegister; ++r) {
    mask |= (HardRegMask{1} << r);
  }
  return mask;
}

void DetectMipsRegisterWidthFlags(const RtlControlFlowGraph& cfg, const CompilationProfile* profile,
                                  bool* gp64, bool* fp64) {
  *gp64 = false;
  *fp64 = false;
  if (profile != nullptr && !profile->c_flags.empty()) {
    int cc1_isa = 0;
    bool has_msingle_float = false;
    bool has_m4650 = false;
    for (const std::string& flag : profile->c_flags) {
      if (flag == "-mips1") {
        cc1_isa = 1;
      } else if (flag == "-mips2") {
        cc1_isa = 2;
      } else if (flag == "-mips3") {
        cc1_isa = 3;
      } else if (flag == "-mips4") {
        cc1_isa = 4;
      } else if (flag == "-msingle-float") {
        has_msingle_float = true;
      } else if (flag == "-mdouble-float") {
        has_msingle_float = false;
      } else if (flag == "-m4650") {
        has_m4650 = true;
      } else if (flag == "-mno-4650") {
        has_m4650 = false;
      }
    }
    if (cc1_isa == 3 || cc1_isa == 4) {
      *gp64 = true;
      if (!has_msingle_float && !has_m4650) {
        *fp64 = true;
      }
    }
    for (const std::string& flag : profile->c_flags) {
      if (flag == "-mgp64") {
        *gp64 = true;
      } else if (flag == "-mgp32") {
        *gp64 = false;
      } else if (flag == "-mfp64") {
        *fp64 = true;
      } else if (flag == "-mfp32") {
        *fp64 = false;
      }
    }
    return;
  }
  auto check_di_alu_set = [&](const RtlExpr& set_expr, bool has_si_clobber) {
    if (has_si_clobber || !set_expr.IsSet() || !set_expr.SetDest().IsReg() ||
        set_expr.SetDest().RegNo() >= 32 || set_expr.SetSrc().mode != RtlMachineMode::kDi) {
      return;
    }
    const RtlOp op = set_expr.SetSrc().op;
    if (op == RtlOp::kPlus || op == RtlOp::kMinus || op == RtlOp::kAshift ||
        op == RtlOp::kAshiftrt || op == RtlOp::kLshiftrt || op == RtlOp::kSignExtend ||
        op == RtlOp::kZeroExtend) {
      *gp64 = true;
    }
  };
  auto check_top_expr = [&](const RtlExpr& top) {
    if (top.IsParallel()) {
      bool has_si_clobber = false;
      for (const RtlExpr& c : top.children) {
        if (c.op == RtlOp::kClobber && !c.children.empty() &&
            c.children[0].mode == RtlMachineMode::kSi) {
          has_si_clobber = true;
          break;
        }
      }
      for (const RtlExpr& c : top.children) {
        check_di_alu_set(c, has_si_clobber);
      }
    } else {
      check_di_alu_set(top, /*has_si_clobber=*/false);
    }
  };
  for (const auto& blk : cfg.rpo_blocks) {
    for (const std::string& s : blk.instructions) {
      auto parsed = ParsePatternAndNotes(s);
      if (!parsed.ok()) continue;
      if (parsed->pattern.op == RtlOp::kSequence) {
        for (const RtlExpr& sub : parsed->pattern.children) {
          auto sub_pn = RtlPatternAndNotes::FromSequenceSubInsn(sub);
          if (sub_pn.ok()) check_top_expr(sub_pn->pattern);
        }
      } else {
        check_top_expr(parsed->pattern);
      }
      parsed->pattern.Visit([&](const RtlExpr& node) {
        if (node.IsReg() && node.RegNo() >= 32 && node.RegNo() < 64 && (node.RegNo() % 2) == 1) {
          *fp64 = true;
        }
        if (node.IsReg() && node.RegNo() >= 1 && node.RegNo() < 32 && (node.RegNo() % 2) == 1 &&
            node.mode == RtlMachineMode::kDi) {
          *gp64 = true;
        }
      });
    }
  }
}

ParsedCompilerFlags ParseCompilationProfileFlags(const CompilationProfile& profile) {
  std::vector<std::string> tokens;
  tokens.reserve(profile.c_flags.size() + 1);
  tokens.push_back(absl::StrCat("-O", profile.optimize_level));
  tokens.insert(tokens.end(), profile.c_flags.begin(), profile.c_flags.end());
  return ParsedCompilerFlags::Parse(tokens);
}

bool IsUnoptimizedProfile(const CompilationProfile* profile) {
  if (profile == nullptr) {
    return false;
  }
  if (!profile->c_flags.empty()) {
    return ParsedCompilerFlags::Parse(profile->c_flags).opt_level == 0;
  }
  return profile->optimize_level == 0;
}

bool IsReturnJumpPattern(const RtlExpr& pat) {
  if (pat.op == RtlOp::kReturn) return true;
  if (pat.IsParallel() && !pat.children.empty() && pat.children[0].op == RtlOp::kReturn) {
    return true;
  }
  if (pat.op == RtlOp::kSequence && !pat.children.empty() &&
      pat.children[0].op == RtlOp::kJumpInsn && !pat.children[0].children.empty()) {
    return IsReturnJumpPattern(pat.children[0].children[0]);
  }
  return false;
}

bool IsConditionalJumpPattern(const RtlExpr& pat) {
  if (pat.IsSet() && pat.SetDest().op == RtlOp::kPc) {
    return pat.SetSrc().op == RtlOp::kIfThenElse;
  }
  if (pat.IsParallel() && !pat.children.empty() && pat.children[0].IsSet() &&
      pat.children[0].SetDest().op == RtlOp::kPc) {
    return pat.children[0].SetSrc().op == RtlOp::kIfThenElse;
  }
  if (pat.op == RtlOp::kSequence && !pat.children.empty() &&
      pat.children[0].op == RtlOp::kJumpInsn && !pat.children[0].children.empty()) {
    return IsConditionalJumpPattern(pat.children[0].children[0]);
  }
  return false;
}

bool IsAnyControlTransferPattern(const RtlExpr& pat) {
  if (IsReturnJumpPattern(pat)) return true;
  if (pat.IsSet() && pat.SetDest().op == RtlOp::kPc) return true;
  if (pat.IsParallel() && !pat.children.empty() && pat.children[0].IsSet() &&
      pat.children[0].SetDest().op == RtlOp::kPc) {
    return true;
  }
  if (pat.op == RtlOp::kSequence && !pat.children.empty() &&
      pat.children[0].op == RtlOp::kJumpInsn && !pat.children[0].children.empty()) {
    return IsAnyControlTransferPattern(pat.children[0].children[0]);
  }
  return false;
}

bool HasExistingReturnUse(const RtlControlFlowGraph& cfg) {
  for (const auto& blk : cfg.rpo_blocks) {
    for (const std::string& pat : blk.instructions) {
      auto parsed = ParsePatternAndNotes(pat);
      if (!parsed.ok() || parsed->pattern.op != RtlOp::kUse) continue;
      bool has_ret_reg = false;
      parsed->pattern.Visit([&has_ret_reg](const RtlExpr& node) {
        if (node.IsReg()) {
          const int r = node.RegNo();
          if (r == 2 || r == 3 || r == 32 || r == 33) has_ret_reg = true;
        }
      });
      if (has_ret_reg) return true;
    }
  }
  return false;
}

bool HasRegNote(const std::vector<RtlRegNote>& notes, RtlMachineMode kind, int regno) {
  for (const RtlRegNote& n : notes) {
    if (n.kind == kind && n.datum.IsReg() && n.datum.RegNo() == regno) return true;
  }
  return false;
}

RtlExpr MakeGccHardRegWithRawMode(RtlMachineMode mode, int regno, RtlFlags flags,
                                  std::string_view raw_mode) {
  RtlExpr reg = RtlExpr::MakeReg(mode, regno, flags);
  if (!raw_mode.empty()) reg.raw_mode = std::string(raw_mode);
  if (regno == 30) reg.str_val = "$fp";
  return reg;
}

size_t CountConstZeroRegDeadNotes(const std::vector<RtlRegNote>& notes) {
  size_t count = 0;
  for (const RtlRegNote& n : notes) {
    if (n.kind == RtlMachineMode::kRegDead && n.datum.IsConstInt() && n.datum.int_val == 0) {
      ++count;
    }
  }
  return count;
}

std::string ExtractCalleeSymbolRef(const RtlExpr& pat) {
  const RtlExpr* call_node = nullptr;
  if (pat.op == RtlOp::kCall) {
    call_node = &pat;
  } else if (pat.IsSet() && pat.SetSrc().op == RtlOp::kCall) {
    call_node = &pat.SetSrc();
  } else if (pat.IsParallel() && !pat.children.empty()) {
    const RtlExpr& c0 = pat.children[0];
    if (c0.op == RtlOp::kCall) {
      call_node = &c0;
    } else if (c0.IsSet() && c0.SetSrc().op == RtlOp::kCall) {
      call_node = &c0.SetSrc();
    }
  }
  if (call_node != nullptr && !call_node->children.empty() && call_node->children[0].IsMem() &&
      !call_node->children[0].children.empty() &&
      call_node->children[0].children[0].IsSymbolRef()) {
    return std::string(call_node->children[0].children[0].SymbolName());
  }
  return "";
}

std::optional<HardRegMask> LookupKnownGccLibcallArgMask(std::string_view sym, bool gp64, bool fp64,
                                                        const CompilationProfile* profile) {
  if (sym.empty()) {
    return std::nullopt;
  }
  bool soft_float = false;
  bool single_float = false;
  if (profile != nullptr) {
    const ParsedCompilerFlags flags = ParseCompilationProfileFlags(*profile);
    single_float = flags.flag_single_float;
    for (const std::string& tok : profile->c_flags) {
      if (tok == "-msoft-float") {
        soft_float = true;
      } else if (tok == "-mhard-float") {
        soft_float = false;
      }
    }
  }
  // Unary C libm builtins (`expr.c:7239-7285`).
  if (sym == "sqrtf" || sym == "sinf" || sym == "cosf") {
    return HardRegBitMask(soft_float ? 4 : 44, RtlMachineMode::kSf, gp64, fp64);
  }
  if (sym == "sqrt" || sym == "sin" || sym == "cos") {
    return HardRegBitMask((soft_float || single_float) ? 4 : 44, RtlMachineMode::kDf, gp64, fp64);
  }
  if (sym.size() < 4 || !absl::StartsWith(sym, "__")) {
    return std::nullopt;
  }
  if (sym == "__fixsfsi" || sym == "__fixsfdi" || sym == "__fixunssfsi" || sym == "__fixunssfdi" ||
      sym == "__extendsfdf2" || sym == "__ftruncsf2" || sym == "__negsf2") {
    return HardRegBitMask(soft_float ? 4 : 44, RtlMachineMode::kSf, gp64, fp64);
  }
  if (sym == "__fixdfsi" || sym == "__fixdfdi" || sym == "__fixunsdfsi" || sym == "__fixunsdfdi" ||
      sym == "__truncdfsf2" || sym == "__ftruncdf2" || sym == "__negdf2") {
    return HardRegBitMask((soft_float || single_float) ? 4 : 44, RtlMachineMode::kDf, gp64, fp64);
  }
  if (sym == "__floatsisf" || sym == "__floatsidf" || sym == "__negsi2" || sym == "__one_cmplsi2" ||
      sym == "__ffssi2") {
    return HardRegBitMask(4, RtlMachineMode::kSi, gp64, fp64);
  }
  if (sym == "__floatdisf" || sym == "__floatdidf" || sym == "__negdi2" || sym == "__one_cmpldi2" ||
      sym == "__ffsdi2") {
    return HardRegBitMask(4, RtlMachineMode::kDi, gp64, fp64);
  }
  if (sym == "__addsi3" || sym == "__subsi3" || sym == "__mulsi3" || sym == "__divsi3" ||
      sym == "__udivsi3" || sym == "__modsi3" || sym == "__umodsi3" || sym == "__andsi3" ||
      sym == "__iorsi3" || sym == "__xorsi3" || sym == "__ashlsi3" || sym == "__ashrsi3" ||
      sym == "__lshrsi3" || sym == "__cmpsi2" || sym == "__ucmpsi2") {
    return HardRegBitMask(4, RtlMachineMode::kSi, gp64, fp64) |
           HardRegBitMask(5, RtlMachineMode::kSi, gp64, fp64);
  }
  if (sym == "__ashldi3" || sym == "__ashrdi3" || sym == "__lshrdi3") {
    return HardRegBitMask(4, RtlMachineMode::kDi, gp64, fp64) |
           HardRegBitMask(gp64 ? 5 : 6, gp64 ? RtlMachineMode::kDi : RtlMachineMode::kSi, gp64,
                          fp64);
  }
  if (sym == "__adddi3" || sym == "__subdi3" || sym == "__muldi3" || sym == "__divdi3" ||
      sym == "__udivdi3" || sym == "__moddi3" || sym == "__umoddi3" || sym == "__anddi3" ||
      sym == "__iordi3" || sym == "__xordi3" || sym == "__cmpdi2" || sym == "__ucmpdi2" ||
      sym == "__mindi3" || sym == "__maxdi3" || sym == "__umindi3" || sym == "__umaxdi3") {
    return HardRegBitMask(4, RtlMachineMode::kDi, gp64, fp64) |
           HardRegBitMask(gp64 ? 5 : 6, RtlMachineMode::kDi, gp64, fp64);
  }
  if (sym == "__addsf3" || sym == "__subsf3" || sym == "__mulsf3" || sym == "__divsf3" ||
      sym == "__eqsf2" || sym == "__nesf2" || sym == "__gtsf2" || sym == "__gesf2" ||
      sym == "__ltsf2" || sym == "__lesf2" || sym == "__cmpsf2") {
    return soft_float ? (HardRegBitMask(4, RtlMachineMode::kSf, gp64, fp64) |
                         HardRegBitMask(5, RtlMachineMode::kSf, gp64, fp64))
                      : (HardRegBitMask(44, RtlMachineMode::kSf, gp64, fp64) |
                         HardRegBitMask(46, RtlMachineMode::kSf, gp64, fp64));
  }
  if (sym == "__adddf3" || sym == "__subdf3" || sym == "__muldf3" || sym == "__divdf3" ||
      sym == "__eqdf2" || sym == "__nedf2" || sym == "__gtdf2" || sym == "__gedf2" ||
      sym == "__ltdf2" || sym == "__ledf2" || sym == "__cmpdf2") {
    return (soft_float || single_float)
               ? (HardRegBitMask(4, RtlMachineMode::kDf, gp64, fp64) |
                  HardRegBitMask(gp64 ? 5 : 6, RtlMachineMode::kDf, gp64, fp64))
               : (HardRegBitMask(44, RtlMachineMode::kDf, gp64, fp64) |
                  HardRegBitMask(46, RtlMachineMode::kDf, gp64, fp64));
  }
  return std::nullopt;
}

void AnalyzeHardRegPatternAst(const RtlExpr& pat, bool gp64, bool fp64, HardRegElemSummary* out) {
  if (pat.op == RtlOp::kAddrVec || pat.op == RtlOp::kAddrDiffVec || pat.op == RtlOp::kNote) {
    return;
  }
  if (pat.IsParallel()) {
    for (const RtlExpr& child : pat.children) {
      AnalyzeHardRegPatternAst(child, gp64, fp64, out);
    }
    return;
  }
  if (pat.IsSet()) {
    const RtlExpr& dst = pat.SetDest();
    const RtlExpr& src = pat.SetSrc();
    CollectReadRegs(src, gp64, fp64, out);
    if (dst.IsReg()) {
      const int regno = dst.RegNo();
      if (regno >= 0 && regno < kMipsFirstPseudoRegister) {
        const RegMask m = HardRegBitMask(regno, dst.mode, gp64, fp64);
        out->defs |= m;
        out->explicit_sets |= m;
        out->def_modes[regno] = dst.mode;
        out->def_raw_modes[regno] = dst.raw_mode;
        if (dst.flags.integrated) {
          out->integrated_ret_regs |= (m & kRetCandMask);
        }
      }
    } else if (dst.IsSubreg() && !dst.children.empty() && dst.children[0].IsReg()) {
      const int base_regno = dst.children[0].RegNo();
      if (base_regno >= 0 && base_regno < kMipsFirstPseudoRegister) {
        const int regno = base_regno + static_cast<int>(dst.int_val);
        if (regno >= 0 && regno < kMipsFirstPseudoRegister) {
          const RegMask m = HardRegBitMask(regno, dst.mode, gp64, fp64);
          out->defs |= m;
          out->explicit_sets |= m;
          out->def_modes[regno] = dst.mode;
          out->def_raw_modes[regno] = dst.raw_mode;
          if (dst.children[0].flags.integrated) {
            out->integrated_ret_regs |= (m & kRetCandMask);
          }
        }
      }
    } else {
      CollectReadRegs(dst, gp64, fp64, out);
    }
    return;
  }
  if (pat.op == RtlOp::kClobber) {
    if (!pat.children.empty()) {
      const RtlExpr* dst = &pat.children[0];
      RtlMachineMode mode = dst->mode;
      std::string raw_mode = dst->raw_mode;
      int word_off = 0;
      if (dst->IsSubreg() && !dst->children.empty()) {
        word_off = static_cast<int>(dst->int_val);
        dst = &dst->children[0];
      }
      if (dst->IsReg()) {
        const int base_regno = dst->RegNo();
        if (base_regno >= 0 && base_regno < kMipsFirstPseudoRegister) {
          const int regno = base_regno + word_off;
          if (regno >= 0 && regno < kMipsFirstPseudoRegister) {
            out->defs |= HardRegBitMask(regno, mode, gp64, fp64);
            out->def_modes[regno] = mode;
            out->def_raw_modes[regno] = raw_mode;
          }
        }
      }
    }
    return;
  }
  if (pat.op == RtlOp::kUse || pat.op == RtlOp::kCall || pat.op == RtlOp::kReturn) {
    CollectReadRegs(pat, gp64, fp64, out);
  }
}

HardRegElemSummary SummarizeHardRegSingleElem(const RtlPatternAndNotes& pn, bool force_call,
                                              bool gp64, bool fp64, bool is_unoptimized,
                                              const absl::btree_set<std::string>& jt_table_labels,
                                              HardRegMask* pending_arg_defs,
                                              HardRegMask* pending_di_pair_even) {
  HardRegElemSummary s;
  s.use_modes.fill(RtlMachineMode::kSi);
  s.def_modes.fill(RtlMachineMode::kSi);
  const RtlExpr& pat = pn.pattern;
  if (pat.op == RtlOp::kNote || pat.op == RtlOp::kUse || pat.op == RtlOp::kClobber) {
    s.is_note_or_pseudo = true;
  }
  s.is_call = force_call || IsCallPattern(pat);
  bool is_no_conflict_libcall_clobber = false;
  if (pat.op == RtlOp::kClobber) {
    for (const RtlRegNote& note : pn.reg_notes) {
      if (note.kind == RtlMachineMode::kRegLibcall) {
        is_no_conflict_libcall_clobber = true;
        break;
      }
    }
  }
  if (!is_no_conflict_libcall_clobber) {
    AnalyzeHardRegPatternAst(pat, gp64, fp64, &s);
    // Mirrors `flow.c:2093-2136` (`mark_set_1`): a `PARALLEL` `SET` arm already
    // marked `REG_UNUSED` (e.g., the discarded arm of `divmodsi4`,
    // `config/mips/mips.md:1285-1369`) is dead after the insn and never feeds a
    // function return value or outgoing call argument (unlike single-`SET`
    // delay-slot `update_block` markers whose `explicit_sets` are tracked by
    // `dbr_post_simple_markers`).
    if (pat.IsParallel()) {
      for (const RtlRegNote& note : pn.reg_notes) {
        if (note.kind == RtlMachineMode::kRegUnused && note.datum.IsHardReg() &&
            !note.datum.IsArgPointerReg()) {
          s.explicit_sets &= ~HardRegBitMask(note.datum.RegNo(), note.datum.mode, gp64, fp64);
        }
      }
    }
  }

  if (s.is_call) {
    if (pn.has_explicit_call_fusage) {
      for (const RtlExpr& item : pn.call_fusage) {
        if (item.op == RtlOp::kUse && !item.children.empty() && item.children[0].IsReg()) {
          const int r = item.children[0].RegNo();
          s.arg_fusage_uses |= HardRegBitMask(r, item.children[0].mode, gp64, fp64) & kArgRegMask;
        }
      }
      s.uses |= s.arg_fusage_uses;
    } else {
      s.arg_fusage_uses |= *pending_arg_defs;
      for (const RtlRegNote& note : pn.reg_notes) {
        if (note.kind == RtlMachineMode::kRegDead && note.datum.IsReg()) {
          const int r = note.datum.RegNo();
          s.arg_fusage_uses |= HardRegBitMask(r, note.datum.mode, gp64, fp64) & kArgRegMask;
        }
      }
      s.uses |= s.arg_fusage_uses;
    }
    s.defs |= kCallClobberedMask;
    *pending_arg_defs = 0;
    if (pending_di_pair_even != nullptr) *pending_di_pair_even = 0;
  } else if (pat.op != RtlOp::kNote) {
    if (is_unoptimized && (s.defs & ((RegMask{1} << 29) | (RegMask{1} << 30))) != 0) {
      *pending_arg_defs = 0;
      if (pending_di_pair_even != nullptr) *pending_di_pair_even = 0;
    } else {
      const bool is_jt_base_set = PatternSrcContainsAnyLabelRef(pat, jt_table_labels);
      const RegMask arg_explicit_sets = is_jt_base_set ? RegMask{0} : s.explicit_sets;
      *pending_arg_defs &= ~(s.defs & ~arg_explicit_sets);
      if (is_unoptimized) {
        *pending_arg_defs &= ~((s.uses & kArgRegMask) & ~arg_explicit_sets);
      }
      if (!fp64) {
        for (int even_fpr : {44, 46}) {
          if ((arg_explicit_sets & (RegMask{1} << even_fpr)) != 0 &&
              (arg_explicit_sets & (RegMask{1} << (even_fpr + 1))) == 0) {
            *pending_arg_defs &= ~(RegMask{1} << (even_fpr + 1));
          }
        }
      }
      if (!gp64 && pending_di_pair_even != nullptr) {
        // Mirrors `config/mips/mips.h:1255-1258` + `config/mips/mips.c:2925-2929`:
        // overwriting the even half of a 32-bit `DImode` GPR pair destroys the
        // stale odd half.
        for (int even_gpr : {4, 6}) {
          const RegMask even_bit = RegMask{1} << even_gpr;
          const RegMask odd_bit = RegMask{1} << (even_gpr + 1);
          const RegMask pair_mask = even_bit | odd_bit;
          if ((*pending_di_pair_even & even_bit) != 0 && (arg_explicit_sets & even_bit) != 0 &&
              (arg_explicit_sets & odd_bit) == 0) {
            *pending_arg_defs &= ~odd_bit;
          }
          if (((s.defs | arg_explicit_sets) & pair_mask) != 0) {
            *pending_di_pair_even &= ~even_bit;
          }
          if ((arg_explicit_sets & pair_mask) == pair_mask) {
            *pending_di_pair_even |= even_bit;
          }
        }
      }
      *pending_arg_defs |= (arg_explicit_sets & kArgRegMask);
    }
  }
  return s;
}

bool MarkExitReachingReturnSetsInExpr(RtlExpr* pat, HardRegMask needed_ret, bool gp64, bool fp64) {
  if (needed_ret == 0) return false;
  bool changed = false;
  auto mark_one_set = [&](RtlExpr* elem) {
    if (!elem->IsSet()) return;
    RtlExpr* dst = &elem->MutableSetDest();
    RtlMachineMode dst_mode = dst->mode;
    int word_off = 0;
    if (dst->IsSubreg() && !dst->children.empty()) {
      word_off = static_cast<int>(dst->int_val);
      dst = &dst->children[0];
    }
    if (dst->IsReg()) {
      const int base_regno = dst->RegNo();
      const int regno = (base_regno >= 0 && base_regno < kMipsFirstPseudoRegister)
                            ? (base_regno + word_off)
                            : base_regno;
      const RegMask m = HardRegBitMask(regno, dst_mode, gp64, fp64);
      if ((m & needed_ret) != 0 && !dst->flags.integrated) {
        dst->flags.integrated = true;
        changed = true;
      }
    }
  };
  if (pat->IsParallel()) {
    for (RtlExpr& child : pat->children) mark_one_set(&child);
  } else {
    mark_one_set(pat);
  }
  return changed;
}

bool AttachHardRegNotesToElem(RtlPatternAndNotes* pn, const HardRegElemSummary& esum,
                              HardRegMask live_after, HardRegMask fixed_mask, bool gp64, bool fp64,
                              bool in_delay_slot, HardRegMask call_arg_need_after,
                              bool force_reverse_clobbers, bool runs_sched2) {
  if (esum.is_call || esum.is_note_or_pseudo) return false;
  bool changed = false;
  // Mirrors `flow.c:2506-2515` + `reload1.c:2309-2326`: a multi-`SET`
  // `PARALLEL` (e.g., `divmodsi4`, `config/mips/mips.md:1285-1369`) can reuse
  // a dying input hard reg for its `REG_UNUSED` output arm because the unused
  // arm was a distinct fresh pseudo before `alter_reg`; do not let a
  // `REG_UNUSED`-only write suppress `REG_DEAD` on that dying input.
  RegMask unused_only_defs = 0;
  if (pn->pattern.IsParallel()) {
    RegMask live_arm_defs = 0;
    RegMask unused_arm_defs = 0;
    for (const RtlExpr& ch : pn->pattern.children) {
      if (ch.IsSet() && ch.SetDest().IsHardReg() && !ch.SetDest().IsArgPointerReg()) {
        const int dr = ch.SetDest().RegNo();
        const RegMask dm = HardRegBitMask(dr, ch.SetDest().mode, gp64, fp64);
        if (HasRegNote(pn->reg_notes, RtlMachineMode::kRegUnused, dr)) {
          unused_arm_defs |= dm;
        } else {
          live_arm_defs |= dm;
        }
      } else if (ch.op == RtlOp::kClobber && !ch.children.empty() && ch.children[0].IsHardReg() &&
                 !ch.children[0].IsArgPointerReg()) {
        live_arm_defs |= HardRegBitMask(ch.children[0].RegNo(), ch.children[0].mode, gp64, fp64);
      }
    }
    unused_only_defs = unused_arm_defs & ~live_arm_defs;
  }
  const RegMask dead_mask =
      esum.uses & ~(esum.defs & ~unused_only_defs) & ~live_after & ~fixed_mask;
  const RegMask unused_mask = esum.defs & ~live_after & ~fixed_mask;
  auto is_two_word_use_partially_overwritten_dead = [&](int r) -> bool {
    if ((esum.uses & ~fixed_mask & (RegMask{1} << r)) == 0) return false;
    const int nregs = MipsHardRegNregs(r, esum.use_modes[r], gp64, fp64);
    if (nregs != 2 || r + 1 >= kMipsFirstPseudoRegister) return false;
    return (esum.defs & (RegMask{1} << r)) != 0 && (dead_mask & (RegMask{1} << (r + 1))) != 0;
  };
  auto all_words_dead = [&](int r, RtlMachineMode mode) -> bool {
    const int nregs = MipsHardRegNregs(r, mode, gp64, fp64);
    for (int k = 0; k < nregs && r + k < kMipsFirstPseudoRegister; ++k) {
      if ((dead_mask & (RegMask{1} << (r + k))) == 0) return false;
    }
    return true;
  };
  // Checks whether `pn->pattern` writes a standalone 1-word hard register
  // `target_r` (not a `(subreg ... (reg:DI/DF r) ...)` partial write of the
  // same multi-word pseudo), so under `!runs_sched2` (`flow.c:2510-2534` +
  // `reload1.c:2309-2326` `alter_reg`) a dying 2-word input pseudo whose low
  // word `r + 1` is overwritten retains its full wide `(REG_DEAD (reg:DI/DF r))`.
  auto has_distinct_single_word_set_dest = [&](int target_r) -> bool {
    auto check_arm = [&](const RtlExpr& arm) -> bool {
      if (!arm.IsSet() || !arm.SetDest().IsHardReg() || arm.SetDest().IsArgPointerReg()) {
        return false;
      }
      return arm.SetDest().RegNo() == target_r &&
             MipsHardRegNregs(target_r, arm.SetDest().mode, gp64, fp64) == 1;
    };
    if (pn->pattern.IsParallel()) {
      for (const RtlExpr& ch : pn->pattern.children) {
        if (check_arm(ch)) return true;
      }
      return false;
    }
    return check_arm(pn->pattern);
  };
  auto is_pre_sched2_two_word_lo_overwritten_dead = [&](int r, RtlMachineMode mode) -> bool {
    return !runs_sched2 && MipsHardRegNregs(r, mode, gp64, fp64) == 2 &&
           r + 1 < kMipsFirstPseudoRegister && (esum.defs & (RegMask{1} << (r + 1))) != 0 &&
           (esum.defs & (RegMask{1} << r)) == 0 && (live_after & (RegMask{1} << r)) == 0 &&
           has_distinct_single_word_set_dest(r + 1);
  };
  if (in_delay_slot) {
    // `reorg.c:915-920` (`emit_delay_sequence`): `REG_DEAD` notes on delay-slot
    // instructions carry `(const_int 0)` (`const0_rtx`).
    size_t expected_dead_count = 0;
    for (int r = 1; r < kMipsFirstPseudoRegister;) {
      if ((dead_mask & (RegMask{1} << r)) != 0) {
        ++expected_dead_count;
        const RtlMachineMode mode = esum.use_modes[r];
        const bool emit_wide =
            all_words_dead(r, mode) || is_pre_sched2_two_word_lo_overwritten_dead(r, mode);
        r += emit_wide ? MipsHardRegNregs(r, mode, gp64, fp64) : 1;
      } else if (is_two_word_use_partially_overwritten_dead(r)) {
        ++expected_dead_count;
        r += 2;
      } else {
        ++r;
      }
    }
    size_t existing_zero_dead = CountConstZeroRegDeadNotes(pn->reg_notes);
    while (existing_zero_dead < expected_dead_count) {
      pn->reg_notes.push_back(RtlRegNote{
          .kind = RtlMachineMode::kRegDead,
          .list_op = RtlOp::kExprList,
          .datum = RtlExpr::MakeConstInt(0),
      });
      ++existing_zero_dead;
      changed = true;
    }
  } else {
    for (int r = 1; r < kMipsFirstPseudoRegister;) {
      if ((dead_mask & (RegMask{1} << r)) != 0) {
        const RtlMachineMode mode = esum.use_modes[r];
        const bool full_dead = all_words_dead(r, mode);
        const bool emit_wide = full_dead || is_pre_sched2_two_word_lo_overwritten_dead(r, mode);
        // `flow.c:2510-2553` + `reload1.c:2309-2326` / `sched.c:2872-2907`:
        // full wide `REG_DEAD` when all words die (or under `!runs_sched2` when
        // a distinct single-word dest overwrites word `r + 1`), else per-word
        // `reg_raw_mode` partial `REG_DEAD` notes.
        const RtlMachineMode note_mode =
            emit_wide ? mode
                      : ((r < 32) ? (gp64 ? RtlMachineMode::kDi : RtlMachineMode::kSi)
                                  : (fp64 ? RtlMachineMode::kDf : RtlMachineMode::kSf));
        const std::string& raw_mode = emit_wide ? esum.use_raw_modes[r] : std::string();
        if (!HasRegNote(pn->reg_notes, RtlMachineMode::kRegDead, r)) {
          pn->reg_notes.push_back(RtlRegNote{
              .kind = RtlMachineMode::kRegDead,
              .list_op = RtlOp::kExprList,
              .datum = MakeGccHardRegWithRawMode(note_mode, r, {}, raw_mode),
          });
          changed = true;
        }
        r += emit_wide ? MipsHardRegNregs(r, mode, gp64, fp64) : 1;
      } else if (is_two_word_use_partially_overwritten_dead(r)) {
        const RtlMachineMode mode = esum.use_modes[r];
        if (!HasRegNote(pn->reg_notes, RtlMachineMode::kRegDead, r)) {
          pn->reg_notes.push_back(RtlRegNote{
              .kind = RtlMachineMode::kRegDead,
              .list_op = RtlOp::kExprList,
              .datum = MakeGccHardRegWithRawMode(mode, r, {}, esum.use_raw_modes[r]),
          });
          changed = true;
        }
        r += MipsHardRegNregs(r, mode, gp64, fp64);
      } else {
        ++r;
      }
    }
  }
  RegMask emitted_unused = 0;
  auto emit_unused_for_reg = [&](int r) -> int {
    if (r <= 0 || r >= kMipsFirstPseudoRegister ||
        ((unused_mask & ~emitted_unused) & (RegMask{1} << r)) == 0) {
      return 1;
    }
    const RtlMachineMode mode = esum.def_modes[r];
    const int nregs = MipsHardRegNregs(r, mode, gp64, fp64);
    bool all_unused = true;
    for (int k = 1; k < nregs && r + k < kMipsFirstPseudoRegister; ++k) {
      if ((unused_mask & (RegMask{1} << (r + k))) == 0) {
        all_unused = false;
        break;
      }
    }
    const RtlMachineMode note_mode =
        all_unused ? mode : ((gp64 && r < 32) ? RtlMachineMode::kDi : RtlMachineMode::kSi);
    const int span = all_unused ? nregs : 1;
    for (int k = 0; k < span && r + k < kMipsFirstPseudoRegister; ++k) {
      emitted_unused |= (RegMask{1} << (r + k));
    }
    if (!HasRegNote(pn->reg_notes, RtlMachineMode::kRegUnused, r)) {
      pn->reg_notes.push_back(RtlRegNote{
          .kind = RtlMachineMode::kRegUnused,
          .list_op = RtlOp::kExprList,
          .datum =
              MakeGccHardRegWithRawMode(note_mode, r, {}, all_unused ? esum.def_raw_modes[r] : ""),
      });
      changed = true;
    }
    return span;
  };

  if (pn->pattern.IsParallel()) {
    bool has_pinned_low_set_dest = false;
    bool has_truncate = false;
    pn->pattern.Visit([&](const RtlExpr& n) {
      if (n.op == RtlOp::kTruncate) has_truncate = true;
    });
    std::vector<int> clobber_regs;
    std::vector<RtlExpr> clobber_scratches;
    for (const RtlExpr& elem : pn->pattern.children) {
      if (elem.IsSet() && elem.SetDest().IsReg() && !elem.SetDest().IsArgPointerReg()) {
        const int sr = elem.SetDest().RegNo();
        emit_unused_for_reg(sr);
        if ((sr >= 0 && sr < 64 &&
             (elem.SetDest().flags.integrated || elem.SetDest().flags.frame_related || sr == 1 ||
              sr == 28 || sr == 29 || ((call_arg_need_after & (RegMask{1} << sr)) != 0))) ||
            (sr == 65 && ((call_arg_need_after & (RegMask{1} << 65)) != 0))) {
          has_pinned_low_set_dest = true;
        }
      } else if (elem.op == RtlOp::kClobber && elem.children.size() == 1 &&
                 elem.children[0].IsReg() && !elem.children[0].IsArgPointerReg()) {
        const int cr = elem.children[0].RegNo();
        if (cr > 0 && cr < kMipsFirstPseudoRegister && cr != 31) {
          clobber_regs.push_back(cr);
        }
      } else if (elem.op == RtlOp::kClobber && elem.children.size() == 1 &&
                 elem.children[0].op == RtlOp::kScratch) {
        clobber_scratches.push_back(elem.children[0]);
      }
    }
    const bool reverse_clobbers =
        clobber_regs.size() >= 2 &&
        (has_pinned_low_set_dest || has_truncate || force_reverse_clobbers);
    const size_t notes_before_clobbers = pn->reg_notes.size();
    if (reverse_clobbers) {
      for (auto it = clobber_regs.rbegin(); it != clobber_regs.rend(); ++it) {
        emit_unused_for_reg(*it);
      }
    } else {
      for (int cr : clobber_regs) emit_unused_for_reg(cr);
    }
    // Mirrors `combine.c:2134-2160` (`i3_subst_into_i2`): when neither `sched1`
    // nor `sched2` runs (`-O1`, `!runs_sched2`), `combine` places the reversed
    // `REG_UNUSED` clobber notes of a `fix_trunc*` `i3_subst_into_i2` `PARALLEL`
    // ahead of `REG_DEAD` notes, and `local-alloc`/`reload` preserve that order.
    const bool is_fix_parallel = !pn->pattern.children.empty() && pn->pattern.children[0].IsSet() &&
                                 pn->pattern.children[0].SetSrc().op == RtlOp::kFix;
    if (!runs_sched2 && reverse_clobbers && is_fix_parallel &&
        pn->reg_notes.size() > notes_before_clobbers && notes_before_clobbers > 0) {
      std::rotate(pn->reg_notes.begin(),
                  pn->reg_notes.begin() + static_cast<ptrdiff_t>(notes_before_clobbers),
                  pn->reg_notes.end());
    }
    // Mirrors `flow.c:2131-2136` (`mark_set_1`): unallocated `(clobber
    // (scratch:M))` arms (e.g., `*X` alternative on `fix_trunc*`) retain
    // `(REG_UNUSED (scratch:M))` in forward arm order.
    if (!clobber_scratches.empty()) {
      absl::btree_map<RtlMachineMode, size_t> existing_scratch_counts;
      for (const RtlRegNote& note : pn->reg_notes) {
        if (note.kind == RtlMachineMode::kRegUnused && note.datum.op == RtlOp::kScratch) {
          ++existing_scratch_counts[note.datum.mode];
        }
      }
      absl::btree_map<RtlMachineMode, size_t> seen_scratch_counts;
      for (const RtlExpr& scr : clobber_scratches) {
        const size_t idx = seen_scratch_counts[scr.mode]++;
        if (idx >= existing_scratch_counts[scr.mode]) {
          pn->reg_notes.push_back(RtlRegNote{
              .kind = RtlMachineMode::kRegUnused,
              .list_op = RtlOp::kExprList,
              .datum = scr,
          });
          changed = true;
        }
      }
    }
  }

  for (int r = 1; r < kMipsFirstPseudoRegister;) {
    if (((unused_mask & ~emitted_unused) & (RegMask{1} << r)) != 0) {
      r += emit_unused_for_reg(r);
    } else {
      ++r;
    }
  }
  return changed;
}

HardRegDataflowResult RunHardRegDataflow(const RtlControlFlowGraph& cfg,
                                         const CompilationProfile* profile,
                                         bool dbr_post_simple_markers) {
  HardRegDataflowResult res;
  DetectMipsRegisterWidthFlags(cfg, profile, &res.gp64, &res.fp64);
  const bool is_unoptimized = IsUnoptimizedProfile(profile);
  const absl::btree_set<std::string> jt_table_labels = CollectJumpTableLabels(cfg);
  const size_t n_blocks = cfg.rpo_blocks.size();

  std::vector<std::vector<RtlPatternAndNotes>> top_level_blocks;
  const RegMask any_integrated_ret = SummarizeCfgBlocksForHardRegDataflow(
      cfg, is_unoptimized, jt_table_labels, &top_level_blocks, &res);

  bool caller_saves_enabled = true;
  if (profile != nullptr) {
    const ParsedCompilerFlags flags = ParseCompilationProfileFlags(*profile);
    caller_saves_enabled = (flags.opt_level > 0 && flags.flag_caller_saves);
  }
  const std::vector<std::vector<uint64_t>> caller_saved_arg_masks =
      ComputeCallerSavedArgMasksForCallFusage(top_level_blocks, caller_saves_enabled, res.gp64,
                                              res.fp64);
  for (size_t b = 0; b < n_blocks; ++b) {
    for (size_t i = 0; i < res.block_summaries[b].size(); ++i) {
      const RegMask cs_mask = static_cast<RegMask>(caller_saved_arg_masks[b][i]);
      if (cs_mask == 0) continue;
      HardRegInsnSummary& isum = res.block_summaries[b][i];
      auto strip_cs = [&](HardRegElemSummary* call_elem, const RtlPatternAndNotes& call_pn) {
        HardRegElemSummary direct_only;
        AnalyzeHardRegPatternAst(call_pn.pattern, res.gp64, res.fp64, &direct_only);
        call_elem->arg_fusage_uses &= ~cs_mask;
        call_elem->uses = (call_elem->uses & ~cs_mask) | (direct_only.uses & cs_mask);
      };
      if (isum.is_sequence && isum.is_call_seq) {
        strip_cs(&isum.head, isum.head_pn);
      } else if (!isum.is_sequence && isum.single.is_call) {
        strip_cs(&isum.single, isum.top_pn);
      }
    }
  }

  RefineCallArgumentFusageAcrossCfg(cfg, profile, is_unoptimized, jt_table_labels, top_level_blocks,
                                    caller_saved_arg_masks, &res);

  res.live_at_exit = (RegMask{1} << 29) | (RegMask{1} << 31) | any_integrated_ret;
  if (cfg.sideband.frame_pointer_needed) {
    res.live_at_exit |= (RegMask{1} << 30);
  }
  if (profile != nullptr && any_integrated_ret == 0 && n_blocks > 0) {
    res.live_at_exit |= InferStage0ExitReturnRegisterMask(cfg, is_unoptimized, res);
  }
  SolveBackwardHardRegLivenessFixpoint(cfg, dbr_post_simple_markers, &res);
  return res;
}

void WriteLiveInToSideband(const HardRegDataflowResult& df, RtlControlFlowGraph* cfg) {
  cfg->sideband.basic_block_live_at_start.clear();
  for (size_t b = 0; b < df.live_in.size(); ++b) {
    const RegMask mask = df.live_in[b];
    if (mask == 0) continue;
    auto& dst_set = cfg->sideband.basic_block_live_at_start[static_cast<int>(b)];
    for (int r = 1; r < kMipsFirstPseudoRegister; ++r) {
      if ((mask & (RegMask{1} << r)) != 0) dst_set.insert(r);
    }
  }
}

void ApplyMissingCallFusageFromDataflow(const HardRegDataflowResult& df, RtlControlFlowGraph* cfg) {
  auto build_call_fusage_exprs = [&](RegMask arg_mask) -> std::vector<RtlExpr> {
    std::vector<RtlExpr> fusage;
    const RtlMachineMode gpr_mode = df.gp64 ? RtlMachineMode::kDi : RtlMachineMode::kSi;
    for (int r = 7; r >= 4; --r) {
      if ((arg_mask & (RegMask{1} << r)) != 0) {
        fusage.push_back(RtlExpr::MakeUse(RtlExpr::MakeReg(gpr_mode, r)));
      }
    }
    if (!df.fp64) {
      for (int r : {46, 44}) {
        const bool lo = (arg_mask & (RegMask{1} << r)) != 0;
        const bool hi = (arg_mask & (RegMask{1} << (r + 1))) != 0;
        if (lo || hi) {
          fusage.push_back(RtlExpr::MakeUse(
              RtlExpr::MakeReg(hi ? RtlMachineMode::kDf : RtlMachineMode::kSf, r)));
        }
      }
    } else {
      for (int r : {47, 46, 45, 44}) {
        if ((arg_mask & (RegMask{1} << r)) != 0) {
          fusage.push_back(RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kDf, r)));
        }
      }
    }
    return fusage;
  };

  // Mirrors `calls.c:1847-1907, 2483, 2835` (`use_reg` / `use_regs`): GCC 2.7.2
  // populates `CALL_INSN_FUNCTION_USAGE` exclusively with `(use (reg ...))`
  // entries for register arguments (never `(use (mem ...))` for outgoing stack
  // slots, which instead synchronize via `sched.c` `flush_pending_lists`
  // `REG_DEP_ANTI`).
  const size_t n_blocks = cfg->rpo_blocks.size();
  for (size_t b = 0; b < n_blocks; ++b) {
    RtlBasicBlock& blk = cfg->rpo_blocks[b];
    if (blk.rtl_insns.size() != blk.instructions.size()) {
      blk.SyncRtlInsnsFromInstructions();
    }
    const size_t limit = std::min(blk.rtl_insns.size(), df.block_summaries[b].size());
    for (size_t i = 0; i < limit; ++i) {
      const HardRegInsnSummary& isum = df.block_summaries[b][i];
      if (!isum.valid || (!isum.is_call_seq && (isum.is_sequence || !isum.single.is_call))) {
        continue;
      }
      RtlInsn& rinsn = blk.rtl_insns[i];
      if (!rinsn.has_explicit_call_fusage) {
        const RegMask fusage_mask =
            isum.is_call_seq ? isum.head.arg_fusage_uses : isum.single.arg_fusage_uses;
        rinsn.has_explicit_call_fusage = true;
        rinsn.call_fusage = build_call_fusage_exprs(fusage_mask);
      }
    }
  }
}

void ReconstructMissingCallFusage(RtlControlFlowGraph* cfg, const CompilationProfile& profile) {
  if (cfg == nullptr || cfg->rpo_blocks.empty()) return;
  bool has_missing_call_fusage = false;
  for (RtlBasicBlock& blk : cfg->rpo_blocks) {
    if (blk.rtl_insns.size() != blk.instructions.size()) {
      blk.SyncRtlInsnsFromInstructions();
    }
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      if (blk.rtl_insns[i].has_explicit_call_fusage) continue;
      auto pn = ParsePatternAndNotes(blk.instructions[i]);
      if (!pn.ok()) continue;
      if (pn->has_explicit_call_fusage) {
        blk.rtl_insns[i].has_explicit_call_fusage = true;
        blk.rtl_insns[i].call_fusage = std::move(pn->call_fusage);
        continue;
      }
      if (IsCallPattern(pn->pattern) ||
          (pn->pattern.op == RtlOp::kSequence && !pn->pattern.children.empty() &&
           pn->pattern.children[0].op == RtlOp::kCallInsn)) {
        has_missing_call_fusage = true;
      }
    }
  }
  if (!has_missing_call_fusage) return;
  const HardRegDataflowResult df =
      RunHardRegDataflow(*cfg, &profile, /*dbr_post_simple_markers=*/false);
  ApplyMissingCallFusageFromDataflow(df, cfg);
}

void RecomputePostReloadLiveAtStart(RtlControlFlowGraph* cfg, const CompilationProfile& profile) {
  if (cfg == nullptr || cfg->rpo_blocks.empty() ||
      static_cast<int>(cfg->pass) <= static_cast<int>(RtlPassKind::kGreg)) {
    return;
  }
  const ParsedCompilerFlags flags = ParseCompilationProfileFlags(profile);
  if (flags.opt_level <= 0) {
    cfg->sideband.basic_block_live_at_start.clear();
    return;
  }
  bool has_pseudo = false;
  auto check_pseudo = [&has_pseudo](const RtlExpr& node) {
    if (node.IsReg() && node.RegNo() >= kMipsFirstPseudoRegister) has_pseudo = true;
  };
  if (cfg->sideband.epilogue_delay_pattern.has_value() &&
      !cfg->sideband.epilogue_delay_pattern->empty()) {
    if (auto ep_parsed = ParsePatternAndNotes(*cfg->sideband.epilogue_delay_pattern);
        ep_parsed.ok()) {
      ep_parsed->pattern.Visit(check_pseudo);
    }
    if (has_pseudo) return;
  }
  for (const auto& blk : cfg->rpo_blocks) {
    for (const std::string& pat : blk.instructions) {
      auto parsed = ParsePatternAndNotes(pat);
      if (!parsed.ok()) continue;
      parsed->pattern.Visit(check_pseudo);
      if (has_pseudo) return;
    }
  }
  const HardRegDataflowResult df = RunHardRegDataflow(
      *cfg, &profile, /*dbr_post_simple_markers=*/(cfg->pass == RtlPassKind::kDbr));
  WriteLiveInToSideband(df, cfg);
}

void RecomputePostReloadLiveAtStart(RtlControlFlowGraph* cfg) {
  const CompilationProfile default_profile{.optimize_level = 2};
  RecomputePostReloadLiveAtStart(cfg, default_profile);
}

bool IsAnyDefinedHardRegLiveAtBlockEntry(const RtlControlFlowGraph& cfg, const RtlExpr& def_pat,
                                         size_t block_idx) {
  if (block_idx >= cfg.rpo_blocks.size()) return false;
  const HardRegDataflowResult df = RunHardRegDataflow(
      cfg, /*profile=*/nullptr, /*dbr_post_simple_markers=*/(cfg.pass == RtlPassKind::kDbr));
  HardRegElemSummary sum;
  AnalyzeHardRegPatternAst(def_pat, df.gp64, df.fp64, &sum);
  return (df.live_in[block_idx] & sum.defs) != 0;
}

std::vector<std::vector<int>> ComputePostReloadHardRegLiveIn(const RtlControlFlowGraph& cfg) {
  std::vector<std::vector<int>> out(cfg.rpo_blocks.size());
  if (cfg.rpo_blocks.empty()) return out;
  const HardRegDataflowResult df = RunHardRegDataflow(
      cfg, /*profile=*/nullptr, /*dbr_post_simple_markers=*/(cfg.pass == RtlPassKind::kDbr));
  for (size_t b = 0; b < cfg.rpo_blocks.size(); ++b) {
    const RegMask mask = df.live_in[b];
    for (int r = 0; r < kMipsFirstPseudoRegister; ++r) {
      if ((mask & (RegMask{1} << r)) != 0) out[b].push_back(r);
    }
  }
  return out;
}

std::vector<std::pair<HardRegMask, HardRegMask>> ComputeB0PrologueSaveSuppressedUses(
    const RtlControlFlowGraph& cfg, bool gp64, bool fp64) {
  if (cfg.rpo_blocks.empty()) {
    return {};
  }
  const RtlBasicBlock& b0 = cfg.rpo_blocks[0];
  std::vector<HardRegInsnSummary> b0_sums(b0.instructions.size());
  for (size_t i = 0; i < b0.instructions.size(); ++i) {
    auto pn = ParsePatternAndNotes(b0.instructions[i]);
    if (!pn.ok()) {
      continue;
    }
    HardRegInsnSummary& isum = b0_sums[i];
    isum.valid = true;
    isum.top_pn = std::move(*pn);
    if (isum.top_pn.pattern.op == RtlOp::kSequence && isum.top_pn.pattern.children.size() == 2) {
      auto h_pn = RtlPatternAndNotes::FromSequenceSubInsn(isum.top_pn.pattern.children[0]);
      auto s_pn = RtlPatternAndNotes::FromSequenceSubInsn(isum.top_pn.pattern.children[1]);
      if (h_pn.ok() && s_pn.ok()) {
        isum.is_sequence = true;
        isum.seq_head_wrap = isum.top_pn.pattern.children[0];
        isum.seq_slot_wrap = isum.top_pn.pattern.children[1];
        isum.head_pn = std::move(*h_pn);
        isum.slot_pn = std::move(*s_pn);
        isum.is_call_seq = (isum.seq_head_wrap.op == RtlOp::kCallInsn);
        AnalyzeHardRegPatternAst(isum.head_pn.pattern, gp64, fp64, &isum.head);
        if (isum.is_call_seq) {
          isum.head.is_call = true;
        }
        AnalyzeHardRegPatternAst(isum.slot_pn.pattern, gp64, fp64, &isum.slot);
        continue;
      }
    }
    AnalyzeHardRegPatternAst(isum.top_pn.pattern, gp64, fp64, &isum.single);
  }
  return ComputeB0PrologueSaveSuppressedUsesFromSummaries(b0_sums, gp64, fp64);
}

uint32_t CollectDiGprPairsInExpr(const RtlExpr& expr, bool gp64) {
  if (gp64) return 0;
  uint32_t pairs = 0;
  expr.Visit([&](const RtlExpr& nd) {
    if (nd.IsHardReg() && !nd.IsArgPointerReg() && nd.mode == RtlMachineMode::kDi) {
      const int r = nd.RegNo();
      if (r >= 2 && r <= 24 && (r % 2) == 0) {
        pairs |= (uint32_t{1} << (r / 2));
      }
    }
  });
  return pairs;
}

uint32_t CollectDiGprPairReadsInPattern(const RtlPatternAndNotes& pn, bool gp64) {
  if (gp64) return 0;
  uint32_t pairs = 0;
  const bool has_no_conflict =
      std::any_of(pn.reg_notes.begin(), pn.reg_notes.end(),
                  [](const RtlRegNote& n) { return n.kind == RtlMachineMode::kRegNoConflict; });
  auto mark_di_reg = [&](const RtlExpr& nd) {
    if (nd.IsHardReg() && !nd.IsArgPointerReg() && nd.mode == RtlMachineMode::kDi) {
      const int r = nd.RegNo();
      if (r >= 2 && r <= 24 && (r % 2) == 0) {
        pairs |= (uint32_t{1} << (r / 2));
      }
    }
  };
  auto scan_reads = [&](auto&& self, const RtlExpr& nd) -> void {
    switch (nd.op) {
      case RtlOp::kReg:
        mark_di_reg(nd);
        return;
      case RtlOp::kClobber:
        return;
      case RtlOp::kSet: {
        if (nd.children.size() < 2) return;
        self(self, nd.SetSrc());
        const RtlExpr& dst = nd.SetDest();
        if (dst.IsMem()) {
          if (!dst.children.empty()) self(self, dst.children[0]);
        } else if (dst.IsSubreg() && !dst.children.empty()) {
          if (dst.children[0].IsMem()) {
            if (!dst.children[0].children.empty()) self(self, dst.children[0].children[0]);
          } else if (!has_no_conflict) {
            mark_di_reg(dst.children[0]);
          }
        } else if (dst.op == RtlOp::kStrictLowPart || dst.op == RtlOp::kZeroExtract ||
                   dst.op == RtlOp::kSignExtract) {
          self(self, dst);
        }
        return;
      }
      default:
        for (const RtlExpr& ch : nd.children) {
          self(self, ch);
        }
        return;
    }
  };
  scan_reads(scan_reads, pn.pattern);
  for (const RtlExpr& fu : pn.call_fusage) {
    scan_reads(scan_reads, fu);
  }
  return pairs;
}

uint32_t DiPairMaskFromLiveHardRegs(HardRegMask live) {
  uint32_t pairs = 0;
  for (int r = 2; r <= 24; r += 2) {
    if ((live & (HardRegMask{3} << r)) == (HardRegMask{3} << r)) {
      pairs |= (uint32_t{1} << (r / 2));
    }
  }
  return pairs;
}

uint32_t StepDiPairsBackward(const RtlPatternAndNotes& pn, bool gp64, HardRegMask defs_to_kill,
                             HardRegMask live_before, uint32_t live_di_pairs_after) {
  if (gp64) return 0;
  uint32_t surviving = live_di_pairs_after;
  for (int r = 2; r <= 24; r += 2) {
    if ((defs_to_kill & (HardRegMask{3} << r)) != 0) {
      surviving &= ~(uint32_t{1} << (r / 2));
    }
  }
  surviving &= DiPairMaskFromLiveHardRegs(live_before);
  return surviving | CollectDiGprPairReadsInPattern(pn, /*gp64=*/false);
}

uint32_t CollectDiGprPairsInDf(const HardRegDataflowResult& df) {
  if (df.gp64) return 0;
  uint32_t pairs = 0;
  for (const auto& blk_sums : df.block_summaries) {
    for (const HardRegInsnSummary& isum : blk_sums) {
      if (!isum.valid) continue;
      if (isum.is_sequence) {
        pairs |= CollectDiGprPairsInExpr(isum.head_pn.pattern, /*gp64=*/false);
        pairs |= CollectDiGprPairsInExpr(isum.slot_pn.pattern, /*gp64=*/false);
      } else {
        pairs |= CollectDiGprPairsInExpr(isum.top_pn.pattern, /*gp64=*/false);
      }
    }
  }
  return pairs;
}

uint32_t CollectDiGprPairsInCfg(const RtlControlFlowGraph& cfg, bool gp64) {
  if (gp64) return 0;
  uint32_t pairs = 0;
  for (const RtlBasicBlock& blk : cfg.rpo_blocks) {
    for (const std::string& insn : blk.instructions) {
      auto pn = ParsePatternAndNotes(insn);
      if (pn.ok()) {
        pairs |= CollectDiGprPairsInExpr(pn->pattern, /*gp64=*/false);
      }
    }
  }
  if (cfg.sideband.epilogue_delay_pattern.has_value() &&
      !cfg.sideband.epilogue_delay_pattern->empty()) {
    if (auto ep_pn = ParsePatternAndNotes(*cfg.sideband.epilogue_delay_pattern); ep_pn.ok()) {
      pairs |= CollectDiGprPairsInExpr(ep_pn->pattern, /*gp64=*/false);
    }
  }
  return pairs;
}

HardRegMask NonKillPartialMultiWordWriteMask(const RtlPatternAndNotes& pn, bool gp64, bool fp64,
                                             uint32_t live_di_pairs, HardRegMask live_after) {
  const RtlExpr& pat = pn.pattern;
  if (!pat.IsSet() || pat.children.size() < 2) return 0;
  const RtlExpr& dst = pat.SetDest();
  const RtlExpr& src = pat.SetSrc();
  // 1) Narrowing multi-word `SUBREG` set (`flow.c:1943-1958, 2599-2625`,
  // `sched.c:2293-2325, 3764` `subreg_p = 1`): when `!REG_NO_CONFLICT` and
  // every word of the enclosing multi-word hard register is live in
  // `live_after`, the partial subword write does not kill its word.
  if (dst.IsSubreg() && !dst.children.empty() && dst.children[0].IsReg() &&
      !dst.children[0].IsArgPointerReg()) {
    const int base_r = dst.children[0].RegNo();
    if (base_r >= 0 && base_r < kMipsFirstPseudoRegister) {
      const int sub_r = base_r + static_cast<int>(dst.int_val);
      const int inner_span = MipsHardRegNregs(base_r, dst.children[0].mode, gp64, fp64);
      const int dst_span = (sub_r >= 0 && sub_r < kMipsFirstPseudoRegister)
                               ? MipsHardRegNregs(sub_r, dst.mode, gp64, fp64)
                               : 0;
      const bool has_no_conflict =
          std::any_of(pn.reg_notes.begin(), pn.reg_notes.end(),
                      [](const RtlRegNote& n) { return n.kind == RtlMachineMode::kRegNoConflict; });
      if (!has_no_conflict && inner_span > dst_span && dst_span > 0 &&
          base_r + inner_span <= kMipsFirstPseudoRegister) {
        const HardRegMask inner_mask = HardRegBitMask(base_r, dst.children[0].mode, gp64, fp64);
        if (inner_mask != 0 && (live_after & inner_mask) == inner_mask) {
          return HardRegBitMask(sub_r, dst.mode, gp64, fp64);
        }
      }
    }
    return 0;
  }
  // 2) Post-reload cross-bank `SFmode` GPR<-FPR output reload into one word of
  // a live 32-bit `DImode` GPR pair (`reload1.c:6243-6450, 6688-6714`).
  if (gp64 || live_di_pairs == 0 || !dst.IsHardReg() || dst.IsArgPointerReg() ||
      dst.mode != RtlMachineMode::kSf || !src.IsHardReg() || src.IsArgPointerReg() ||
      src.mode != RtlMachineMode::kSf) {
    return 0;
  }
  const int dr = dst.RegNo();
  const int sr = src.RegNo();
  const int dh = dr & ~1;
  if (dr >= 2 && dr <= 25 && sr >= 32 && sr < kMipsFirstPseudoRegister &&
      (live_di_pairs & (uint32_t{1} << (dh / 2))) != 0 &&
      (live_after & (HardRegMask{3} << dh)) == (HardRegMask{3} << dh)) {
    return HardRegMask{1} << dr;
  }
  return 0;
}

bool HardRegReferencedInBody(const RtlExpr& reg_x, const RtlExpr& body, bool gp64, bool fp64) {
  if (!reg_x.IsHardReg() || reg_x.IsArgPointerReg()) {
    return false;
  }
  const HardRegMask x_mask = HardRegBitMask(reg_x.RegNo(), reg_x.mode, gp64, fp64);
  if (x_mask == 0) {
    return false;
  }
  auto overlaps_expr = [&](const RtlExpr& e) -> bool {
    bool hit = false;
    e.Visit([&](const RtlExpr& node) {
      if (!hit && node.IsHardReg() && !node.IsArgPointerReg()) {
        if ((HardRegBitMask(node.RegNo(), node.mode, gp64, fp64) & x_mask) != 0) {
          hit = true;
        }
      }
    });
    return hit;
  };
  switch (body.op) {
    case RtlOp::kSet: {
      if (body.children.size() < 2) {
        return false;
      }
      if (overlaps_expr(body.SetSrc())) {
        return true;
      }
      // Mirrors `rtlanal.c:344-357`: if `SET_DEST` is anything other than
      // `CC0`, `PC`, `REG`, or a `SUBREG` of a `REG` occupying all words of
      // the inner `REG`, the insn references `reg_x` if mentioned in `SET_DEST`.
      const RtlExpr& dst = body.SetDest();
      if (dst.op == RtlOp::kCc0 || dst.op == RtlOp::kPc || dst.IsReg()) {
        return false;
      }
      if (dst.IsSubreg() && !dst.children.empty() && dst.children[0].IsReg()) {
        const int units_per_word = gp64 ? 8 : 4;
        const int inner_bytes = MipsModeByteSize(dst.children[0].mode);
        const int dst_bytes = MipsModeByteSize(dst.mode);
        const int inner_words = (inner_bytes + units_per_word - 1) / units_per_word;
        const int dst_words = (dst_bytes + units_per_word - 1) / units_per_word;
        if (inner_words > 0 && inner_words == dst_words) {
          return false;
        }
        if (dst.children[0].IsHardReg() && !dst.children[0].IsArgPointerReg()) {
          const int inner_r = dst.children[0].RegNo();
          if (MipsHardRegNregs(inner_r, dst.mode, gp64, fp64) ==
              MipsHardRegNregs(inner_r, dst.children[0].mode, gp64, fp64)) {
            return false;
          }
        }
      }
      return overlaps_expr(dst);
    }
    case RtlOp::kAsmOperands:
      for (const RtlExpr& ch : body.children) {
        if (overlaps_expr(ch)) {
          return true;
        }
      }
      return false;
    case RtlOp::kCall:
    case RtlOp::kUse:
      return overlaps_expr(body);
    case RtlOp::kUnspec:
    case RtlOp::kUnspecVolatile:
    case RtlOp::kParallel:
      for (const RtlExpr& ch : body.children) {
        if (HardRegReferencedInBody(reg_x, ch, gp64, fp64)) {
          return true;
        }
      }
      return false;
    default:
      return false;
  }
}

}  // namespace rom_nom_nom::lifter
