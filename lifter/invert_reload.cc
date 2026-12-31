#include "lifter/invert_reload.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "absl/types/span.h"
#include "core/compiler_flags.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "lifter/local_alloc_model.h"
#include "lifter/mips_reg_alloc_common.h"
#include "lifter/reconstruct_hard_reg_liveness.h"
#include "lifter/rtl_liveness.h"
#include "lifter/sched_model.h"
#include "lifter/stack_frame_slot_classifier.h"

namespace rom_nom_nom::lifter {
namespace {

constexpr int kStackPointerRegnum = 29;
constexpr int kReturnAddressRegnum = 31;

bool IsControlFlowBoundaryPattern(const RtlExpr& pat) {
  if (IsCallPattern(pat) || pat.op == RtlOp::kCodeLabel || pat.op == RtlOp::kBarrier ||
      pat.op == RtlOp::kReturn || pat.op == RtlOp::kAddrVec || pat.op == RtlOp::kAddrDiffVec) {
    return true;
  }
  if (pat.op == RtlOp::kSet && !pat.children.empty() && pat.children[0].op == RtlOp::kPc) {
    return true;
  }
  if (pat.op == RtlOp::kParallel) {
    for (const RtlExpr& elem : pat.children) {
      if (IsControlFlowBoundaryPattern(elem)) {
        return true;
      }
    }
  }
  return false;
}

bool IsFloatingPointMode(RtlMachineMode mode) {
  return mode == RtlMachineMode::kSF || mode == RtlMachineMode::kDF || mode == RtlMachineMode::kTF;
}

int EffectiveHardReg(int regno, const absl::flat_hash_map<int, int>& reg_renumber) {
  if (regno >= 0 && regno < kFirstPseudoRegister) {
    return regno;
  }
  if (regno >= kFirstPseudoRegister) {
    auto it = reg_renumber.find(regno);
    if (it != reg_renumber.end() && it->second >= 0 && it->second < kFirstPseudoRegister) {
      return it->second;
    }
  }
  return -1;
}

bool SingleElementModifiesStackPointer(const RtlExpr& expr) {
  if ((expr.op == RtlOp::kSet || expr.op == RtlOp::kClobber) && !expr.children.empty()) {
    const RtlExpr* dst = &expr.children[0];
    while (dst->op == RtlOp::kSubreg && !dst->children.empty()) {
      dst = &dst->children[0];
    }
    if (dst->IsHardReg() && dst->RegNo() == kStackPointerRegnum) {
      return true;
    }
  }
  return false;
}

bool InsnCallsAllocaPattern(const RtlExpr& pat) {
  auto check_elem = [](const RtlExpr& elem) -> bool {
    if (elem.op != RtlOp::kSet || elem.children.size() < 2) {
      return false;
    }
    const RtlExpr& dst = elem.children[0];
    const RtlExpr& src = elem.children[1];
    if (!dst.IsHardReg() || dst.RegNo() != kStackPointerRegnum) {
      return false;
    }
    if (src.op == RtlOp::kMinus && src.children.size() == 2 && src.children[0].IsHardReg() &&
        src.children[0].RegNo() == kStackPointerRegnum) {
      return true;
    }
    if (src.op == RtlOp::kPlus && src.children.size() == 2 && src.children[0].IsHardReg() &&
        src.children[0].RegNo() == kStackPointerRegnum && src.children[1].op != RtlOp::kConstInt) {
      return true;
    }
    return false;
  };
  if (pat.op == RtlOp::kParallel) {
    for (const RtlExpr& elem : pat.children) {
      if (check_elem(elem)) {
        return true;
      }
    }
    return false;
  }
  return check_elem(pat);
}

struct MipsReloadFrameLayout {
  bool gp64 = false;
  bool fp64 = false;
  bool single_float = false;
  bool float_store = false;
  int units_per_word = 4;
  int units_per_fpreg = 4;
  bool calls_alloca = false;
  int elim_to_reg = kStackPointerRegnum;
  int64_t starting_frame_offset = 0;
  int64_t post_reload_var_size = 0;
  int64_t gp_reg_rounded = 0;
  int64_t fp_reg_rounded = 0;
  int64_t post_reload_tsize = 0;
  bool has_incoming_arg_mem_access = false;
};

MipsReloadFrameLayout ComputeMipsReloadFrameLayout(
    const RtlControlFlowGraph& reload_cfg, const CompilationProfile& profile,
    const ParsedCompilerFlags& parsed_flags,
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks,
    const absl::flat_hash_map<int, RtlMachineMode>& pseudo_mode_map) {
  MipsReloadFrameLayout layout;
  DetectMipsRegisterWidthFlags(reload_cfg, &profile, &layout.gp64, &layout.fp64);
  layout.single_float = parsed_flags.flag_single_float;
  layout.float_store = parsed_flags.flag_float_store;
  layout.units_per_word = layout.gp64 ? 8 : 4;
  layout.units_per_fpreg = layout.fp64 ? 8 : 4;
  layout.elim_to_reg =
      reload_cfg.sideband.frame_pointer_needed ? kFramePointerRegnum : kStackPointerRegnum;
  layout.starting_frame_offset = reload_cfg.sideband.outgoing_args_size;
  // Reconstruct `compute_frame_size(get_frame_size())` (`mips.c:4534-4666`) as it
  // stood during `reload()` (`reload1.c:2958` `INITIAL_ELIMINATION_OFFSET`):
  //   - At `-O0`, upstream `InvertAlterReg` already lifted each unallocated pseudo's
  //     8-byte `$fp` `alter_reg` slot and subtracted `8` per slot from
  //     `sideband.frame_size_bytes` (`lifter/invert_alter_reg.cc:1897-1900`), whereas
  //     during `reload()` those slots were part of `get_frame_size()`. Adding back
  //     `8 * count(reg_renumber == -1)` restores the exact post-`alter_reg`
  //     `var_size` used by `eliminate_regs`.
  //   - On non-PIC N64 (`TARGET_ABICALLS == 0`), `extra_size` (`$gp` save slot) is
  //     always `0`.
  int64_t pre_lifted_unalloc_slots = 0;
  for (const auto& [regno, hr] : reload_cfg.sideband.reg_renumber) {
    if (regno >= kFirstPseudoRegister && hr == -1) {
      ++pre_lifted_unalloc_slots;
    }
  }
  layout.post_reload_var_size =
      ((std::max<int64_t>(0, reload_cfg.sideband.frame_size_bytes) + 7) & ~int64_t{7}) +
      8 * pre_lifted_unalloc_slots;

  std::array<bool, kFirstPseudoRegister> ever_live{};
  for (int gpr : reload_cfg.sideband.saved_gpr_regnos) {
    if (gpr >= 0 && gpr < 32) {
      ever_live[gpr] = true;
    }
  }
  for (int fpr : reload_cfg.sideband.saved_fpr_regnos) {
    if (fpr >= 32 && fpr < 64) {
      ever_live[fpr] = true;
    }
  }
  for (const auto& [regno, hr] : reload_cfg.sideband.reg_renumber) {
    if (regno >= kFirstPseudoRegister && hr >= 0 && hr < kFirstPseudoRegister) {
      auto mode_it = pseudo_mode_map.find(regno);
      const RtlMachineMode mode =
          (mode_it != pseudo_mode_map.end()) ? mode_it->second : RtlMachineMode::kSI;
      const int nregs = std::max(1, MipsHardRegNregs(hr, mode, layout.gp64, layout.fp64));
      for (int k = 0; k < nregs && hr + k < kFirstPseudoRegister; ++k) {
        ever_live[hr + k] = true;
      }
    }
  }

  auto mark_written_hard_regs = [&](const RtlExpr& elem) {
    if ((elem.op == RtlOp::kSet || elem.op == RtlOp::kClobber) && !elem.children.empty()) {
      const RtlExpr* dst = &elem.children[0];
      while (dst->op == RtlOp::kSubreg && !dst->children.empty()) {
        dst = &dst->children[0];
      }
      if (dst->IsHardReg()) {
        const int hr = dst->RegNo();
        const int nregs = std::max(1, MipsHardRegNregs(hr, dst->mode, layout.gp64, layout.fp64));
        for (int k = 0; k < nregs && hr + k < kFirstPseudoRegister; ++k) {
          ever_live[hr + k] = true;
        }
      }
    }
  };

  for (const std::vector<RtlPatternAndNotes>& blk_insns : all_parsed_blocks) {
    for (const RtlPatternAndNotes& insn : blk_insns) {
      if (InsnCallsAllocaPattern(insn.pattern)) {
        layout.calls_alloca = true;
      }
      if (IsCallPattern(insn.pattern)) {
        ever_live[kReturnAddressRegnum] = true;
      }
      if (insn.pattern.op == RtlOp::kParallel) {
        for (const RtlExpr& elem : insn.pattern.children) {
          mark_written_hard_regs(elem);
        }
      } else {
        mark_written_hard_regs(insn.pattern);
      }
    }
  }

  int64_t args_size = (std::max<int64_t>(0, layout.starting_frame_offset) + 7) & ~int64_t{7};
  if (args_size == 0 && layout.calls_alloca) {
    args_size = 4 * int64_t{layout.units_per_word};
  }

  int64_t gp_reg_size = 0;
  for (int r = 0; r < 32; ++r) {
    const bool callee_saved_gpr = (r >= 16 && r <= 23) || r == kFramePointerRegnum;
    const bool must_save = (ever_live[r] && callee_saved_gpr) ||
                           (r == kFramePointerRegnum && reload_cfg.sideband.frame_pointer_needed) ||
                           (r == kReturnAddressRegnum && ever_live[kReturnAddressRegnum]);
    if (must_save) {
      gp_reg_size += layout.units_per_word;
    }
  }

  const int fp_inc = (layout.fp64 || layout.single_float) ? 1 : 2;
  int64_t fp_reg_size = 0;
  for (int r = 32; r < 64; r += fp_inc) {
    if (r >= 52 && ever_live[r]) {
      fp_reg_size += int64_t{fp_inc} * layout.units_per_fpreg;
    }
  }

  layout.gp_reg_rounded = (gp_reg_size + 7) & ~int64_t{7};
  layout.fp_reg_rounded = (fp_reg_size + 7) & ~int64_t{7};
  layout.post_reload_tsize =
      layout.post_reload_var_size + args_size + layout.gp_reg_rounded + layout.fp_reg_rounded;

  return layout;
}

bool IsElimToRegExpr(const RtlExpr& expr, int elim_to_reg) {
  return expr.IsHardReg() && expr.mode == RtlMachineMode::kSI && !expr.flags.Any() &&
         expr.RegNo() == elim_to_reg;
}

std::optional<int64_t> ExtractElimToRegOffset(const RtlExpr& addr, int elim_to_reg) {
  if (IsElimToRegExpr(addr, elim_to_reg)) {
    return 0;
  }
  if (addr.op == RtlOp::kPlus && addr.mode == RtlMachineMode::kSI && addr.children.size() == 2) {
    if (IsElimToRegExpr(addr.children[0], elim_to_reg) && addr.children[1].op == RtlOp::kConstInt) {
      return addr.children[1].int_val;
    }
    if (addr.children[0].op == RtlOp::kPlus && addr.children[0].mode == RtlMachineMode::kSI &&
        addr.children[0].children.size() == 2 && addr.children[1].op == RtlOp::kConstInt) {
      if (IsElimToRegExpr(addr.children[0].children[0], elim_to_reg) ||
          IsElimToRegExpr(addr.children[0].children[1], elim_to_reg)) {
        return addr.children[1].int_val;
      }
    }
    if (IsElimToRegExpr(addr.children[0], elim_to_reg) ||
        IsElimToRegExpr(addr.children[1], elim_to_reg)) {
      return 0;
    }
  }
  return std::nullopt;
}

struct PseudoUseSummary {
  int def_count = 0;
  int use_count = 0;
  size_t only_block = 0;
  size_t first_idx = 0;
  size_t last_idx = 0;
  bool multi_block = false;
  bool used_in_special_context = false;
};

absl::flat_hash_map<int, PseudoUseSummary> BuildPseudoUseSummaries(
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks) {
  absl::flat_hash_map<int, PseudoUseSummary> summaries;
  size_t cur_idx = 0;

  auto record_reg = [&](int regno, size_t b, bool is_def, bool special) {
    if (regno < kFirstPseudoRegister) {
      return;
    }
    auto [it, inserted] = summaries.try_emplace(
        regno, PseudoUseSummary{.only_block = b, .first_idx = cur_idx, .last_idx = cur_idx});
    if (!inserted) {
      if (it->second.only_block != b) {
        it->second.multi_block = true;
      } else {
        it->second.last_idx = cur_idx;
      }
    }
    if (is_def) {
      ++it->second.def_count;
    } else {
      ++it->second.use_count;
    }
    if (special) {
      it->second.used_in_special_context = true;
    }
  };

  auto scan_expr_reads = [&](const RtlExpr& root, size_t b, bool special) {
    root.Visit([&](const RtlExpr& node) {
      if (node.IsPseudoReg()) {
        record_reg(node.RegNo(), b, /*is_def=*/false, special);
      }
    });
  };

  auto scan_elem = [&](const RtlExpr& elem, size_t b, bool is_call_insn) {
    if (elem.op == RtlOp::kUse || elem.op == RtlOp::kClobber) {
      const bool is_clobber_reg =
          elem.op == RtlOp::kClobber && !elem.children.empty() && elem.children[0].IsPseudoReg();
      if (is_clobber_reg) {
        record_reg(elem.children[0].RegNo(), b, /*is_def=*/true, /*special=*/true);
      } else {
        scan_expr_reads(elem, b, /*special=*/true);
      }
      return;
    }
    if (elem.op == RtlOp::kSet && elem.children.size() >= 2) {
      const RtlExpr& dst = elem.children[0];
      const RtlExpr* base_dst = &dst;
      while (base_dst->op == RtlOp::kSubreg && !base_dst->children.empty()) {
        base_dst = &base_dst->children[0];
      }
      if (base_dst->IsPseudoReg()) {
        record_reg(base_dst->RegNo(), b, /*is_def=*/true, /*special=*/is_call_insn);
        if (dst.op == RtlOp::kZeroExtract || dst.op == RtlOp::kSignExtract ||
            dst.op == RtlOp::kStrictLowPart) {
          scan_expr_reads(dst, b, /*special=*/is_call_insn);
        }
      } else {
        scan_expr_reads(dst, b, /*special=*/is_call_insn);
      }
      for (size_t k = 1; k < elem.children.size(); ++k) {
        scan_expr_reads(elem.children[k], b, /*special=*/is_call_insn);
      }
      return;
    }
    scan_expr_reads(elem, b, /*special=*/is_call_insn);
  };

  for (size_t b = 0; b < all_parsed_blocks.size(); ++b) {
    for (size_t i = 0; i < all_parsed_blocks[b].size(); ++i) {
      cur_idx = i;
      const RtlPatternAndNotes& insn = all_parsed_blocks[b][i];
      const bool is_call = IsCallPattern(insn.pattern);
      if (insn.pattern.op == RtlOp::kParallel) {
        for (const RtlExpr& elem : insn.pattern.children) {
          scan_elem(elem, b, is_call);
        }
      } else {
        scan_elem(insn.pattern, b, is_call);
      }
      for (const RtlExpr& fu : insn.call_fusage) {
        scan_expr_reads(fu, b, /*special=*/true);
      }
    }
  }
  return summaries;
}

bool IsSingleBlockScratchPseudo(int regno, size_t block_idx,
                                const absl::flat_hash_map<int, int>& reg_renumber,
                                const absl::flat_hash_map<int, PseudoUseSummary>& summaries) {
  if (regno < kFirstPseudoRegister || !reg_renumber.contains(regno)) {
    return false;
  }
  auto it = summaries.find(regno);
  if (it == summaries.end()) {
    return false;
  }
  return !it->second.multi_block && it->second.only_block == block_idx &&
         it->second.def_count == 1 && !it->second.used_in_special_context;
}

void RemoveDeadOrUnusedNotesForReg(std::vector<RtlRegNote>* notes, int regno) {
  if (notes == nullptr || notes->empty()) {
    return;
  }
  notes->erase(std::remove_if(notes->begin(), notes->end(),
                              [regno](const RtlRegNote& note) {
                                return (note.kind == RtlMachineMode::kRegDead ||
                                        note.kind == RtlMachineMode::kRegUnused) &&
                                       note.datum.op == RtlOp::kReg &&
                                       !note.datum.IsArgPointerReg() && note.datum.RegNo() == regno;
                              }),
               notes->end());
}

bool InsnHasOnlyOptionalDeadNoteOn(const RtlPatternAndNotes& insn, int allowed_dead_regno) {
  for (const RtlRegNote& note : insn.reg_notes) {
    if (note.kind == RtlMachineMode::kRegDead && note.datum.op == RtlOp::kReg &&
        !note.datum.IsArgPointerReg() && note.datum.RegNo() == allowed_dead_regno) {
      continue;
    }
    return false;
  }
  return true;
}

bool InsnHasOnlyDeadOrUnusedNotes(const RtlPatternAndNotes& insn) {
  for (const RtlRegNote& note : insn.reg_notes) {
    if (note.kind != RtlMachineMode::kRegDead && note.kind != RtlMachineMode::kRegUnused) {
      return false;
    }
  }
  return true;
}

bool InsnWritesOrClobbersRegOrEffHr(const RtlExpr& pat,
                                    const absl::flat_hash_map<int, int>& reg_renumber, bool gp64,
                                    bool fp64, int target_regno, int target_eff_hr) {
  auto check_elem = [&](const RtlExpr& elem) -> bool {
    if ((elem.op == RtlOp::kSet || elem.op == RtlOp::kClobber) && !elem.children.empty()) {
      const RtlExpr* dst = &elem.children[0];
      while (dst->op == RtlOp::kSubreg && !dst->children.empty()) {
        dst = &dst->children[0];
      }
      if (dst->op == RtlOp::kReg && !dst->IsArgPointerReg()) {
        const int wr = dst->RegNo();
        if (wr == target_regno) {
          return true;
        }
        if (target_eff_hr >= 0) {
          const int wr_hr = EffectiveHardReg(wr, reg_renumber);
          if (wr_hr >= 0) {
            const int nw = std::max(1, MipsHardRegNregs(wr_hr, dst->mode, gp64, fp64));
            if (target_eff_hr >= wr_hr && target_eff_hr < wr_hr + nw) {
              return true;
            }
          }
        }
      }
    }
    return false;
  };
  if (pat.op == RtlOp::kParallel) {
    for (const RtlExpr& elem : pat.children) {
      if (check_elem(elem)) {
        return true;
      }
    }
    return false;
  }
  return check_elem(pat);
}

// Reverses large-frame (`|offset| >= 32768`) stack-offset reloads emitted by
// `reload.c:find_reloads_address_part` / `reload1.c:gen_reload` (`li r_tmp, C`
// + `addu r_addr, r_tmp, $sp/$fp` -> `(mem (reg r_addr))`) and `addsi3`
// constant-operand reloads (`li r_tmp, C` + `addu dst, $sp/$fp, r_tmp`) back
// into `(plus:SI (reg:SI to_reg) (const_int C))` prior to 3-region stack
// address un-elimination.
void ReverseLargeStackOffsetReloadsInBlock(
    size_t block_idx, int elim_to_reg, bool gp64, bool fp64,
    const absl::flat_hash_map<int, int>& reg_renumber,
    const absl::flat_hash_map<int, PseudoUseSummary>& summaries,
    std::vector<RtlPatternAndNotes>* insns, absl::flat_hash_set<int>* reversed_reload_regs,
    absl::flat_hash_set<int>* proven_spill_regs, absl::flat_hash_set<int>* folded_scratch_pseudos) {
  if (insns == nullptr || insns->size() < 2) {
    return;
  }

  auto is_local_scratch_reg = [&](int r) -> bool {
    if (r >= 0 && r < kFirstPseudoRegister) {
      return r >= 2 && r <= 25;
    }
    return IsSingleBlockScratchPseudo(r, block_idx, reg_renumber, summaries);
  };

  std::vector<bool> drop(insns->size(), false);

  for (size_t i = 0; i + 1 < insns->size(); ++i) {
    if (drop[i]) {
      continue;
    }
    const RtlPatternAndNotes& li_insn = (*insns)[i];
    if (!InsnHasOnlyDeadOrUnusedNotes(li_insn) || li_insn.pattern.op != RtlOp::kSet ||
        li_insn.pattern.children.size() != 2) {
      continue;
    }
    const RtlExpr& li_dst = li_insn.pattern.children[0];
    const RtlExpr& li_src = li_insn.pattern.children[1];
    if (li_dst.op != RtlOp::kReg || li_dst.IsArgPointerReg() ||
        li_dst.mode != RtlMachineMode::kSI || li_src.op != RtlOp::kConstInt) {
      continue;
    }
    const int64_t big_off = li_src.int_val;
    if (big_off >= -32768 && big_off < 32768) {
      continue;
    }
    const int r_const = li_dst.RegNo();
    if (!is_local_scratch_reg(r_const)) {
      continue;
    }
    const int hr_const = EffectiveHardReg(r_const, reg_renumber);

    RtlPatternAndNotes& add_insn = (*insns)[i + 1];
    if (add_insn.pattern.op != RtlOp::kSet || add_insn.pattern.children.size() != 2) {
      continue;
    }
    const RtlExpr& add_dst = add_insn.pattern.children[0];
    const RtlExpr& add_src = add_insn.pattern.children[1];
    if (add_dst.op != RtlOp::kReg || add_dst.IsArgPointerReg() ||
        add_dst.mode != RtlMachineMode::kSI || add_src.op != RtlOp::kPlus ||
        add_src.mode != RtlMachineMode::kSI || add_src.children.size() != 2) {
      continue;
    }
    const RtlExpr& lhs = add_src.children[0];
    const RtlExpr& rhs = add_src.children[1];
    const bool const_is_lhs = lhs.op == RtlOp::kReg && !lhs.IsArgPointerReg() &&
                              lhs.RegNo() == r_const && IsElimToRegExpr(rhs, elim_to_reg);
    const bool const_is_rhs = IsElimToRegExpr(lhs, elim_to_reg) && rhs.op == RtlOp::kReg &&
                              !rhs.IsArgPointerReg() && rhs.RegNo() == r_const;
    if (!const_is_lhs && !const_is_rhs) {
      continue;
    }

    // Check that `r_const` is not referenced anywhere after `i + 1` in this block.
    bool r_const_used_later = false;
    if (r_const >= kFirstPseudoRegister) {
      auto sum_it = summaries.find(r_const);
      if (sum_it == summaries.end() || sum_it->second.use_count != 1) {
        r_const_used_later = true;
      }
    } else {
      for (size_t k = i + 2; k < insns->size(); ++k) {
        if ((*insns)[k].pattern.ContainsReg(r_const)) {
          r_const_used_later = true;
          break;
        }
        if (InsnWritesOrClobbersRegOrEffHr((*insns)[k].pattern, reg_renumber, gp64, fp64, r_const,
                                           hr_const)) {
          break;
        }
      }
    }
    if (r_const_used_later) {
      continue;
    }

    const int r_addr = add_dst.RegNo();
    const int hr_addr = EffectiveHardReg(r_addr, reg_renumber);

    // Form 1: `gen_reload` address reload (`hr_addr == hr_const`) feeding
    // `(mem:M (reg:SI r_addr))` in subsequent instruction(s).
    if (hr_addr >= 0 && hr_addr == hr_const && is_local_scratch_reg(r_addr) &&
        InsnHasOnlyDeadOrUnusedNotes(add_insn) && i + 2 < insns->size()) {
      bool valid_mem_only = true;
      int mem_replacements = 0;
      size_t end_use = i + 1;
      for (size_t k = i + 2; k < insns->size(); ++k) {
        const RtlExpr& pat = (*insns)[k].pattern;
        int total_reg_hits = 0;
        int mem_addr_hits = 0;
        pat.Visit([&](const RtlExpr& node) {
          if (node.op == RtlOp::kReg && !node.IsArgPointerReg() && node.RegNo() == r_addr) {
            ++total_reg_hits;
          }
          if (node.op == RtlOp::kMem && node.children.size() == 1) {
            const RtlExpr& maddr = node.children[0];
            if (maddr.op == RtlOp::kReg && !maddr.IsArgPointerReg() && maddr.RegNo() == r_addr &&
                maddr.mode == RtlMachineMode::kSI) {
              ++mem_addr_hits;
            }
          }
        });
        if (total_reg_hits > 0) {
          // If `r_addr` is also the `SET_DEST` of `k` (overwriting `r_addr`),
          // subtract that write hit.
          int write_hits = 0;
          if (pat.op == RtlOp::kSet && !pat.children.empty() && pat.children[0].op == RtlOp::kReg &&
              !pat.children[0].IsArgPointerReg() && pat.children[0].RegNo() == r_addr) {
            write_hits = 1;
          }
          if (total_reg_hits - write_hits != mem_addr_hits || mem_addr_hits == 0) {
            valid_mem_only = false;
            break;
          }
          mem_replacements += mem_addr_hits;
          end_use = k;
        }
        if (InsnWritesOrClobbersRegOrEffHr(pat, reg_renumber, gp64, fp64, r_addr, hr_addr) ||
            IsControlFlowBoundaryPattern(pat)) {
          break;
        }
      }

      if (r_addr >= kFirstPseudoRegister) {
        auto sum_it = summaries.find(r_addr);
        if (sum_it == summaries.end() || sum_it->second.use_count != mem_replacements) {
          valid_mem_only = false;
        }
      }

      if (valid_mem_only && mem_replacements > 0) {
        const RtlExpr stack_plus = RtlExpr::MakeBinary(
            RtlOp::kPlus, RtlMachineMode::kSI, RtlExpr::MakeReg(RtlMachineMode::kSI, elim_to_reg),
            RtlExpr::MakeConstInt(big_off));
        bool consumer_writes_hr_addr = false;
        for (size_t k = i + 2; k <= end_use; ++k) {
          if (hr_addr >= 0 &&
              InsnWritesOrClobbersRegOrEffHr((*insns)[k].pattern, reg_renumber, gp64, fp64,
                                             /*target_regno=*/-1, hr_addr)) {
            consumer_writes_hr_addr = true;
          }
          (*insns)[k].pattern.Mutate([&](RtlExpr& node) {
            if (node.op == RtlOp::kMem && node.children.size() == 1 &&
                node.children[0].op == RtlOp::kReg && !node.children[0].IsArgPointerReg() &&
                node.children[0].RegNo() == r_addr &&
                node.children[0].mode == RtlMachineMode::kSI) {
              node.children[0] = stack_plus;
            }
          });
          RemoveDeadOrUnusedNotesForReg(&(*insns)[k].reg_notes, r_addr);
        }
        drop[i] = true;
        drop[i + 1] = true;
        if (reversed_reload_regs != nullptr && hr_addr >= 0) {
          reversed_reload_regs->insert(hr_addr);
        }
        if (proven_spill_regs != nullptr && hr_addr >= 0 && !consumer_writes_hr_addr) {
          proven_spill_regs->insert(hr_addr);
        }
        if (folded_scratch_pseudos != nullptr) {
          if (r_const >= kFirstPseudoRegister) folded_scratch_pseudos->insert(r_const);
          if (r_addr >= kFirstPseudoRegister) folded_scratch_pseudos->insert(r_addr);
        }
        ++i;
        continue;
      }
    }

    // Form 2: `addsi3` constant-operand reload `(set dst (plus to_reg r_const))`.
    if (const_is_rhs) {
      const int add_dst_hr = EffectiveHardReg(add_dst.RegNo(), reg_renumber);
      add_insn.pattern.children[1] = RtlExpr::MakeBinary(
          RtlOp::kPlus, RtlMachineMode::kSI, RtlExpr::MakeReg(RtlMachineMode::kSI, elim_to_reg),
          RtlExpr::MakeConstInt(big_off));
      RemoveDeadOrUnusedNotesForReg(&add_insn.reg_notes, r_const);
      drop[i] = true;
      if (reversed_reload_regs != nullptr && hr_const >= 0) {
        reversed_reload_regs->insert(hr_const);
      }
      if (proven_spill_regs != nullptr && hr_const >= 0 && add_dst_hr != hr_const) {
        proven_spill_regs->insert(hr_const);
      }
      if (folded_scratch_pseudos != nullptr && r_const >= kFirstPseudoRegister) {
        folded_scratch_pseudos->insert(r_const);
      }
    }
  }

  std::vector<RtlPatternAndNotes> out;
  out.reserve(insns->size());
  for (size_t i = 0; i < insns->size(); ++i) {
    if (!drop[i]) {
      out.push_back(std::move((*insns)[i]));
    }
  }
  *insns = std::move(out);
}

struct CallerSaveHardSaveLift {
  size_t save_insn_idx = 0;
  size_t call_insn_idx = 0;
  int hard_regno = -1;
  int target_pseudo = -1;
  RtlMachineMode mode = RtlMachineMode::kSI;
  std::vector<size_t> hard_restore_indices;
};

struct CallerSaveHardRestoreMove {
  size_t restore_insn_idx = 0;
  int hard_regno = -1;
  int src_pseudo = -1;
  RtlMachineMode mode = RtlMachineMode::kSI;
};

struct CallerSaveBlockActions {
  std::vector<bool> drop_insn;
  std::vector<bool> replaced_caller_save_insn;
  std::vector<CallerSaveHardSaveLift> hard_save_lifts;
  std::vector<CallerSaveHardRestoreMove> hard_restore_moves;
};

struct CallerSaveReversalOutcome {
  bool stripped_any = false;
  int64_t pre_caller_save_top = 0;
  int64_t cs_slot_lo = -1;
  int64_t cs_slot_hi = -1;
  absl::btree_set<int> unified_pseudos;
};

// Handles the `cls.hr_slot_bounds.empty()` fallback where `setup_save_areas()`
// (`caller-save.c:315`, `reload1.c:663`) allocated an unreferenced caller-save
// slot (either for `rtl_cross_call_hrs` or an odd trailing 4-byte GPR word
// above the 8-byte `assign_stack_local(BLKmode, 0, 0)` boundary).
void TryStripSilentCallerSaveSlot(
    const ParsedCompilerFlags& parsed_flags, const MipsReloadFrameLayout& layout,
    bool frame_pointer_needed, int64_t max_frame_top,
    const absl::flat_hash_set<int>& rtl_cross_call_hrs,
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks,
    CallerSaveReversalOutcome* outcome) {
  if (parsed_flags.opt_level <= 0 || !parsed_flags.flag_caller_saves) {
    return;
  }
  int64_t silent_cs_bytes = 0;
  for (int cand_hr : rtl_cross_call_hrs) {
    silent_cs_bytes += (cand_hr < 32) ? layout.units_per_word : layout.units_per_fpreg;
  }
  int64_t pre_cs_top = max_frame_top;
  if (silent_cs_bytes > 0) {
    const int64_t rel_est = (max_frame_top - silent_cs_bytes) - layout.starting_frame_offset;
    if (rel_est >= 0) {
      pre_cs_top = layout.starting_frame_offset + (rel_est & ~int64_t{7});
    }
  } else {
    const int64_t rel_top = max_frame_top - layout.starting_frame_offset;
    if (rel_top >= 4 && (rel_top % 8) == 4) {
      pre_cs_top = max_frame_top - 4;
    }
  }
  if (pre_cs_top >= max_frame_top) {
    return;
  }
  for (const auto& blk_insns : all_parsed_blocks) {
    for (const RtlPatternAndNotes& insn : blk_insns) {
      if (ExprOverlapsMipsStackInterval(insn.pattern, frame_pointer_needed, layout.elim_to_reg,
                                        pre_cs_top, max_frame_top)) {
        return;
      }
      for (const RtlRegNote& note : insn.reg_notes) {
        if (ExprOverlapsMipsStackInterval(note.datum, frame_pointer_needed, layout.elim_to_reg,
                                          pre_cs_top, max_frame_top)) {
          return;
        }
      }
    }
  }
  outcome->pre_caller_save_top = pre_cs_top;
  outcome->stripped_any = true;
}

void RewriteHardRegReadsToPseudo(RtlExpr* pat, int target_hr, RtlMachineMode target_mode,
                                 int target_pseudo) {
  auto rewrite_elem = [&](RtlExpr* elem) {
    if (elem->op == RtlOp::kUse || elem->op == RtlOp::kClobber) {
      return;
    }
    auto mut = [&](RtlExpr& node) {
      if (node.IsHardReg() && node.RegNo() == target_hr && node.mode == target_mode) {
        node = RtlExpr::MakeReg(target_mode, target_pseudo, node.flags);
      }
    };
    if (elem->op == RtlOp::kSet && !elem->children.empty()) {
      RtlExpr& dst = elem->children[0];
      if (dst.op == RtlOp::kMem) {
        dst.Mutate(mut);
      } else if ((dst.op == RtlOp::kZeroExtract || dst.op == RtlOp::kSignExtract) &&
                 dst.children.size() >= 3) {
        for (size_t k = 1; k < dst.children.size(); ++k) {
          dst.children[k].Mutate(mut);
        }
      }
      for (size_t k = 1; k < elem->children.size(); ++k) {
        elem->children[k].Mutate(mut);
      }
      return;
    }
    elem->Mutate(mut);
  };
  if (pat->op == RtlOp::kParallel) {
    for (RtlExpr& elem : pat->children) {
      rewrite_elem(&elem);
    }
  } else {
    rewrite_elem(pat);
  }
}

CallerSaveBlockActions BuildCallerSaveBlockActions(
    size_t num_insns, const std::vector<MatchedCallerSaveGroup>& matches,
    std::vector<std::pair<int, int>>* pseudo_unions) {
  CallerSaveBlockActions actions;
  actions.drop_insn.assign(num_insns, false);
  actions.replaced_caller_save_insn.assign(num_insns, false);
  for (const MatchedCallerSaveGroup& grp : matches) {
    const bool save_is_pseudo = (grp.save_regno >= kFirstPseudoRegister);
    bool has_lift = false;
    CallerSaveHardSaveLift lift;
    for (const MatchedCallerSaveRestore& rest : grp.restores) {
      const bool rest_is_pseudo = (rest.restore_regno >= kFirstPseudoRegister);
      if (save_is_pseudo && rest_is_pseudo) {
        actions.drop_insn[rest.restore_idx] = true;
        if (rest.restore_regno != grp.save_regno) {
          pseudo_unions->emplace_back(rest.restore_regno, grp.save_regno);
        }
      } else if (!save_is_pseudo && rest_is_pseudo) {
        actions.drop_insn[rest.restore_idx] = true;
        if (!has_lift) {
          has_lift = true;
          lift = CallerSaveHardSaveLift{
              .save_insn_idx = grp.save_idx,
              .call_insn_idx = grp.call_idx,
              .hard_regno = grp.save_regno,
              .target_pseudo = rest.restore_regno,
              .mode = rest.mode,
          };
        } else if (rest.restore_regno != lift.target_pseudo) {
          pseudo_unions->emplace_back(rest.restore_regno, lift.target_pseudo);
        }
      } else if (save_is_pseudo && !rest_is_pseudo) {
        actions.replaced_caller_save_insn[rest.restore_idx] = true;
        actions.hard_restore_moves.push_back(CallerSaveHardRestoreMove{
            .restore_insn_idx = rest.restore_idx,
            .hard_regno = rest.restore_regno,
            .src_pseudo = grp.save_regno,
            .mode = rest.mode,
        });
      } else if (rest.lift_both_hard_webs) {
        actions.drop_insn[rest.restore_idx] = true;
        if (!has_lift) {
          has_lift = true;
          lift = CallerSaveHardSaveLift{
              .save_insn_idx = grp.save_idx,
              .call_insn_idx = grp.call_idx,
              .hard_regno = grp.save_regno,
              .target_pseudo = -1,
              .mode = rest.mode,
          };
        }
        lift.hard_restore_indices.push_back(rest.restore_idx);
      } else {
        actions.drop_insn[rest.restore_idx] = true;
      }
    }
    if (has_lift) {
      actions.replaced_caller_save_insn[grp.save_idx] = true;
      actions.hard_save_lifts.push_back(std::move(lift));
    } else {
      actions.drop_insn[grp.save_idx] = true;
    }
  }
  return actions;
}

void ApplyCallerSaveRewritesInBlock(const MipsReloadFrameLayout& layout,
                                    const absl::btree_map<int, int>& parent,
                                    const absl::btree_set<int>& replaced_from_pseudos,
                                    CallerSaveBlockActions* actions, int* max_existing_regno,
                                    absl::flat_hash_map<int, RtlMachineMode>* pseudo_widest_mode,
                                    absl::flat_hash_map<int, int>* reg_renumber,
                                    std::vector<RtlPatternAndNotes>* blk_insns_ptr,
                                    CallerSaveReversalOutcome* outcome) {
  std::vector<RtlPatternAndNotes>& blk_insns = *blk_insns_ptr;
  auto resolve_root = [&](int p) {
    int cur = p;
    for (auto it = parent.find(cur); it != parent.end() && it->second != cur;
         it = parent.find(cur)) {
      cur = it->second;
    }
    return cur;
  };

  absl::btree_map<size_t, std::vector<RtlPatternAndNotes>> insert_before;
  absl::btree_map<size_t, std::vector<RtlPatternAndNotes>> insert_after;

  std::vector<CallerSaveHardSaveLift> sorted_lifts = actions->hard_save_lifts;
  std::sort(sorted_lifts.begin(), sorted_lifts.end(),
            [](const auto& a, const auto& c) { return a.save_insn_idx < c.save_insn_idx; });
  absl::btree_map<int, int> fresh_pseudo_by_hr;
  const absl::flat_hash_map<int, int> empty_renum;

  for (const CallerSaveHardSaveLift& lift : sorted_lifts) {
    const int nregs =
        std::max(1, MipsHardRegNregs(lift.hard_regno, lift.mode, layout.gp64, layout.fp64));
    std::optional<size_t> def_idx;
    for (int idx = static_cast<int>(lift.save_insn_idx) - 1; idx >= 0; --idx) {
      bool writes = false;
      for (int k = 0; k < nregs; ++k) {
        if (InsnWritesOrClobbersRegOrEffHr(blk_insns[static_cast<size_t>(idx)].pattern, empty_renum,
                                           layout.gp64, layout.fp64, lift.hard_regno + k,
                                           lift.hard_regno + k)) {
          writes = true;
          break;
        }
      }
      if (writes) {
        def_idx = static_cast<size_t>(idx);
        break;
      }
    }

    int p_dst = -1;
    if (lift.target_pseudo >= kFirstPseudoRegister) {
      p_dst = resolve_root(lift.target_pseudo);
    } else if (def_idx.has_value() && actions->drop_insn[*def_idx] &&
               fresh_pseudo_by_hr.contains(lift.hard_regno)) {
      p_dst = fresh_pseudo_by_hr.at(lift.hard_regno);
    } else {
      *max_existing_regno = std::max(kFirstPseudoRegister - 1, *max_existing_regno) + 1;
      p_dst = *max_existing_regno;
      fresh_pseudo_by_hr[lift.hard_regno] = p_dst;
      (*reg_renumber)[p_dst] = lift.hard_regno;
      if (pseudo_widest_mode != nullptr) {
        (*pseudo_widest_mode)[p_dst] = lift.mode;
      }
    }
    outcome->unified_pseudos.insert(p_dst);

    size_t rewrite_from = 0;
    if (def_idx.has_value()) {
      rewrite_from = *def_idx + 1;
      if (!actions->drop_insn[*def_idx]) {
        RtlPatternAndNotes& def_insn = blk_insns[*def_idx];
        if (!IsCallPattern(def_insn.pattern) && def_insn.pattern.IsSet() &&
            def_insn.pattern.SetDest().IsHardReg() &&
            def_insn.pattern.SetDest().RegNo() == lift.hard_regno &&
            def_insn.pattern.SetDest().mode == lift.mode) {
          def_insn.pattern.MutableSetDest() =
              RtlExpr::MakeReg(lift.mode, p_dst, def_insn.pattern.SetDest().flags);
          RemoveDeadOrUnusedNotesForReg(&def_insn.reg_notes, lift.hard_regno);
        } else {
          insert_after[*def_idx].push_back(RtlPatternAndNotes{
              .pattern = RtlExpr::MakeSet(RtlExpr::MakeReg(lift.mode, p_dst),
                                          RtlExpr::MakeReg(lift.mode, lift.hard_regno)),
          });
        }
      }
    } else {
      insert_before[0].push_back(RtlPatternAndNotes{
          .pattern = RtlExpr::MakeSet(RtlExpr::MakeReg(lift.mode, p_dst),
                                      RtlExpr::MakeReg(lift.mode, lift.hard_regno)),
      });
    }

    bool overwritten_before_call = false;
    for (size_t m = rewrite_from; m < lift.call_insn_idx && m < blk_insns.size(); ++m) {
      if (actions->drop_insn[m] || actions->replaced_caller_save_insn[m] ||
          m == lift.save_insn_idx) {
        continue;
      }
      RewriteHardRegReadsToPseudo(&blk_insns[m].pattern, lift.hard_regno, lift.mode, p_dst);
      RemoveDeadOrUnusedNotesForReg(&blk_insns[m].reg_notes, lift.hard_regno);
      for (int k = 0; k < nregs; ++k) {
        if (InsnWritesOrClobbersRegOrEffHr(blk_insns[m].pattern, empty_renum, layout.gp64,
                                           layout.fp64, lift.hard_regno + k, lift.hard_regno + k)) {
          overwritten_before_call = true;
          break;
        }
      }
      if (overwritten_before_call) {
        break;
      }
    }
    if (!overwritten_before_call && lift.call_insn_idx < blk_insns.size()) {
      RewriteHardRegReadsToPseudo(&blk_insns[lift.call_insn_idx].pattern, lift.hard_regno,
                                  lift.mode, p_dst);
    }
    for (size_t rest_idx : lift.hard_restore_indices) {
      actions->drop_insn[rest_idx] = true;
      for (size_t m = rest_idx + 1; m < blk_insns.size(); ++m) {
        if (actions->drop_insn[m] || actions->replaced_caller_save_insn[m]) {
          continue;
        }
        RewriteHardRegReadsToPseudo(&blk_insns[m].pattern, lift.hard_regno, lift.mode, p_dst);
        for (RtlRegNote& note : blk_insns[m].reg_notes) {
          if (note.kind != RtlMachineMode::kRegDead && note.kind != RtlMachineMode::kRegUnused) {
            note.datum.Mutate([&](RtlExpr& node) {
              if (node.IsHardReg() && node.RegNo() == lift.hard_regno && node.mode == lift.mode) {
                node = RtlExpr::MakeReg(lift.mode, p_dst, node.flags);
              }
            });
          }
        }
        RemoveDeadOrUnusedNotesForReg(&blk_insns[m].reg_notes, lift.hard_regno);
        bool overwritten_post = false;
        for (int k = 0; k < nregs; ++k) {
          if (InsnWritesOrClobbersRegOrEffHr(blk_insns[m].pattern, empty_renum, layout.gp64,
                                             layout.fp64, lift.hard_regno + k,
                                             lift.hard_regno + k)) {
            overwritten_post = true;
            break;
          }
        }
        if (overwritten_post || IsControlFlowBoundaryPattern(blk_insns[m].pattern)) {
          break;
        }
      }
    }
    actions->drop_insn[lift.save_insn_idx] = true;
  }

  for (const CallerSaveHardRestoreMove& hrm : actions->hard_restore_moves) {
    const int p_src = resolve_root(hrm.src_pseudo);
    outcome->unified_pseudos.insert(p_src);
    blk_insns[hrm.restore_insn_idx] = RtlPatternAndNotes{
        .pattern = RtlExpr::MakeSet(RtlExpr::MakeReg(hrm.mode, hrm.hard_regno),
                                    RtlExpr::MakeReg(hrm.mode, p_src)),
    };
    outcome->stripped_any = true;
  }

  std::vector<RtlPatternAndNotes> kept;
  kept.reserve(blk_insns.size() + insert_before.size() + insert_after.size());
  for (size_t i = 0; i < blk_insns.size(); ++i) {
    if (auto pre_it = insert_before.find(i); pre_it != insert_before.end()) {
      for (RtlPatternAndNotes& ins : pre_it->second) {
        kept.push_back(std::move(ins));
      }
    }
    if (actions->drop_insn[i]) {
      outcome->stripped_any = true;
    } else {
      if (!replaced_from_pseudos.empty()) {
        blk_insns[i].RewriteRegs([&](RtlExpr& reg) {
          if (reg.IsPseudoReg() && parent.contains(reg.RegNo())) {
            const int root = resolve_root(reg.RegNo());
            if (root != reg.RegNo()) {
              reg.SetRegNo(root);
            }
          }
        });
      }
      // Strip any stale intermediate `REG_DEAD`/`REG_UNUSED` notes on unified
      // cross-call pseudos; exact pre-reload death notes are re-synthesized by
      // `ReconstructRtlLiveness`.
      for (int u_p : outcome->unified_pseudos) {
        RemoveDeadOrUnusedNotesForReg(&blk_insns[i].reg_notes, u_p);
      }
      kept.push_back(std::move(blk_insns[i]));
    }
    if (auto post_it = insert_after.find(i); post_it != insert_after.end()) {
      for (RtlPatternAndNotes& ins : post_it->second) {
        kept.push_back(std::move(ins));
      }
    }
  }
  blk_insns = std::move(kept);
}

CallerSaveReversalOutcome ReverseCallerSaveAcrossCfg(
    const ParsedCompilerFlags& parsed_flags, const MipsReloadFrameLayout& layout,
    bool frame_pointer_needed, int frame_size_bytes,
    const absl::flat_hash_set<int>& rtl_cross_call_hrs, int* max_existing_regno,
    absl::flat_hash_map<int, RtlMachineMode>* pseudo_widest_mode,
    std::vector<std::vector<RtlPatternAndNotes>>* all_parsed_blocks,
    absl::flat_hash_map<int, int>* reg_renumber) {
  CallerSaveReversalOutcome outcome;
  const int64_t max_frame_top = layout.starting_frame_offset + std::max(0, frame_size_bytes);
  outcome.pre_caller_save_top = max_frame_top;

  const bool caller_save_enabled =
      !rtl_cross_call_hrs.empty() || (parsed_flags.opt_level > 0 && parsed_flags.flag_caller_saves);
  if (!caller_save_enabled || frame_size_bytes <= 0) {
    return outcome;
  }

  absl::btree_map<int, int> reg_renumber_btree(reg_renumber->begin(), reg_renumber->end());
  absl::btree_set<int> cross_call_hrs_btree(rtl_cross_call_hrs.begin(), rtl_cross_call_hrs.end());
  const CallerSaveCfgClassification cls = ClassifyCallerSavePairsAcrossCfg(
      *all_parsed_blocks, CallerSaveMatchOptions{
                              .frame_pointer_needed = frame_pointer_needed,
                              .frame_size_bytes = frame_size_bytes,
                              .outgoing_args_size = static_cast<int>(layout.starting_frame_offset),
                              .gp64 = layout.gp64,
                              .fp64 = layout.fp64,
                              .opt_caller_saves_enabled = caller_save_enabled,
                              .reg_renumber = &reg_renumber_btree,
                              .rtl_cross_call_hrs = &cross_call_hrs_btree,
                              .allow_uneliminated_fp_slots = true,
                          });
  if (cls.had_bound_conflict) {
    return outcome;
  }
  if (cls.hr_slot_bounds.empty()) {
    TryStripSilentCallerSaveSlot(parsed_flags, layout, frame_pointer_needed, max_frame_top,
                                 rtl_cross_call_hrs, *all_parsed_blocks, &outcome);
    return outcome;
  }

  const int min_hr = cls.hr_slot_bounds.begin()->first;
  const int64_t min_off = cls.hr_slot_bounds.begin()->second.offset;
  int64_t earlier_bytes = 0;
  for (int cand_hr : cross_call_hrs_btree) {
    if (cand_hr < min_hr && !cls.hr_slot_bounds.contains(cand_hr)) {
      earlier_bytes += (cand_hr < 32) ? layout.units_per_word : layout.units_per_fpreg;
    }
  }
  const int64_t rel_est_off = (min_off - earlier_bytes) - layout.starting_frame_offset;
  if (rel_est_off < 0) {
    return outcome;
  }
  const int64_t pre_cs_top =
      AlignDownToSpillBucket(min_off - earlier_bytes, layout.starting_frame_offset);
  if (pre_cs_top < cls.aligned_caller_save_base) {
    for (size_t b = 0; b < all_parsed_blocks->size(); ++b) {
      const auto& blk_insns = (*all_parsed_blocks)[b];
      for (size_t i = 0; i < blk_insns.size(); ++i) {
        for (const RtlRegNote& note : blk_insns[i].reg_notes) {
          if (ExprOverlapsMipsStackInterval(note.datum, frame_pointer_needed, layout.elim_to_reg,
                                            pre_cs_top, cls.aligned_caller_save_base)) {
            return outcome;
          }
        }
        if (cls.save_span[b][i] > 0 || cls.restore_span[b][i] > 0) {
          continue;
        }
        if (ExprOverlapsMipsStackInterval(blk_insns[i].pattern, frame_pointer_needed,
                                          layout.elim_to_reg, pre_cs_top,
                                          cls.aligned_caller_save_base)) {
          return outcome;
        }
      }
    }
  }

  std::vector<CallerSaveBlockActions> block_actions(all_parsed_blocks->size());
  std::vector<std::pair<int, int>> all_pseudo_unions;
  for (size_t b = 0; b < all_parsed_blocks->size(); ++b) {
    block_actions[b] = BuildCallerSaveBlockActions((*all_parsed_blocks)[b].size(),
                                                   cls.block_matches[b], &all_pseudo_unions);
  }

  absl::btree_map<int, int> parent;
  auto find_root = [&](int p) {
    int cur = p;
    while (parent.contains(cur) && parent[cur] != cur) {
      cur = parent[cur];
    }
    int walk = p;
    while (parent.contains(walk) && parent[walk] != cur) {
      int nxt = parent[walk];
      parent[walk] = cur;
      walk = nxt;
    }
    return cur;
  };
  for (const auto& [from_p, to_p] : all_pseudo_unions) {
    parent.try_emplace(from_p, from_p);
    parent.try_emplace(to_p, to_p);
    const int r_from = find_root(from_p);
    const int r_to = find_root(to_p);
    if (r_from != r_to) {
      parent[r_from] = r_to;
    }
  }

  absl::btree_set<int> replaced_from_pseudos;
  for (const auto& [p, _] : parent) {
    const int root = find_root(p);
    if (root != p) {
      replaced_from_pseudos.insert(p);
      outcome.unified_pseudos.insert(root);
    }
  }
  // Mirrors `caller-save.c:455-467` + `sched.c:2971`: a caller-saved pseudo
  // whose save slot is reused across a subsequent call without a re-save may
  // carry a stale mid-lifetime `(REG_DEAD p)`; include it in `unified_pseudos`.
  for (const auto& entry : reg_renumber_btree) {
    const int p = entry.first;
    const int hr = entry.second;
    if (p < kFirstPseudoRegister || hr < 0 || hr >= kFirstPseudoRegister ||
        replaced_from_pseudos.contains(p) || outcome.unified_pseudos.contains(p)) {
      continue;
    }
    RtlMachineMode pm = RtlMachineMode::kSi;
    if (pseudo_widest_mode != nullptr) {
      if (const auto mit = pseudo_widest_mode->find(p); mit != pseudo_widest_mode->end()) {
        pm = mit->second;
      }
    }
    const int nw = std::max(1, MipsHardRegNregs(hr, pm, layout.gp64, layout.fp64));
    bool overlaps_cs = false;
    for (int w = 0; w < nw && !overlaps_cs; ++w) overlaps_cs = cls.hr_slot_bounds.contains(hr + w);
    if (!overlaps_cs) continue;
    for (const auto& blk_insns : *all_parsed_blocks) {
      bool saw_dead = false;
      for (const RtlPatternAndNotes& insn : blk_insns) {
        if (saw_dead && insn.pattern.ContainsReg(p)) {
          outcome.unified_pseudos.insert(p);
          break;
        }
        saw_dead |= std::any_of(insn.reg_notes.begin(), insn.reg_notes.end(), [&](const auto& n) {
          return n.kind == RtlMachineMode::kRegDead && n.datum.IsPseudoReg() &&
                 n.datum.RegNo() == p;
        });
      }
      if (outcome.unified_pseudos.contains(p)) break;
    }
  }

  for (size_t b = 0; b < all_parsed_blocks->size(); ++b) {
    ApplyCallerSaveRewritesInBlock(layout, parent, replaced_from_pseudos, &block_actions[b],
                                   max_existing_regno, pseudo_widest_mode, reg_renumber,
                                   &(*all_parsed_blocks)[b], &outcome);
  }
  for (int dead_p : replaced_from_pseudos) {
    reg_renumber->erase(dead_p);
  }

  // Record the stripped `caller-save` interval `[cs_slot_lo, cs_slot_hi)` and
  // ensure `pre_caller_save_top` still spans any Zone-3 spill-loop stack slots
  // allocated by `new_spill_reg` -> `alter_reg(i, regno)` (`reload1.c:2365,
  // 3499`) above `setup_save_areas()` (`reload1.c:1446`).
  int64_t max_cs_end = pre_cs_top;
  for (const auto& [hr, bound] : cls.hr_slot_bounds) {
    max_cs_end = std::max<int64_t>(max_cs_end, bound.offset + bound.byte_size);
  }
  const int64_t cs_slot_hi = layout.starting_frame_offset +
                             (((max_cs_end - layout.starting_frame_offset) + 7) & ~int64_t{7});
  int64_t max_surviving_local_end = pre_cs_top;
  const int64_t post_var_limit = layout.starting_frame_offset + layout.post_reload_var_size;
  auto record_surviving_mem = [&](const RtlExpr& node) {
    if (node.op == RtlOp::kMem && node.children.size() == 1) {
      std::optional<int64_t> off = ExtractMipsStackSlotOffset(
          node.children[0], frame_pointer_needed, layout.starting_frame_offset);
      if (off.has_value() && *off < post_var_limit) {
        max_surviving_local_end =
            std::max<int64_t>(max_surviving_local_end, *off + MipsModeByteSize(node.mode));
      }
    }
  };
  for (const auto& blk_insns : *all_parsed_blocks) {
    for (const RtlPatternAndNotes& insn : blk_insns) {
      insn.pattern.Visit(record_surviving_mem);
      for (const RtlRegNote& note : insn.reg_notes) {
        note.datum.Visit(record_surviving_mem);
      }
    }
  }
  if (outcome.stripped_any && cs_slot_hi > pre_cs_top) {
    outcome.cs_slot_lo = pre_cs_top;
    outcome.cs_slot_hi = cs_slot_hi;
  }
  if (max_surviving_local_end > pre_cs_top) {
    max_surviving_local_end =
        layout.starting_frame_offset +
        (((max_surviving_local_end - layout.starting_frame_offset) + 7) & ~int64_t{7});
  }
  outcome.pre_caller_save_top = std::max(pre_cs_top, max_surviving_local_end);
  return outcome;
}

bool ReplaceRegInExpr(RtlExpr* expr, int target_regno, RtlMachineMode target_mode,
                      const RtlExpr& replacement) {
  if (expr == nullptr) {
    return false;
  }
  if (expr->op == RtlOp::kReg && !expr->IsArgPointerReg() && expr->RegNo() == target_regno &&
      (target_mode == RtlMachineMode::kNone || expr->mode == target_mode)) {
    *expr = replacement;
    return true;
  }
  bool changed = false;
  for (RtlExpr& child : expr->children) {
    if (ReplaceRegInExpr(&child, target_regno, target_mode, replacement)) {
      changed = true;
    }
  }
  return changed;
}

bool ReplaceReadRegInPattern(RtlExpr* pat, int target_regno, RtlMachineMode target_mode,
                             const RtlExpr& replacement) {
  auto replace_elem = [&](RtlExpr* elem) -> bool {
    if (elem->op == RtlOp::kUse || elem->op == RtlOp::kClobber) {
      return false;
    }
    if (elem->op == RtlOp::kSet && !elem->children.empty()) {
      bool changed = false;
      RtlExpr& dst = elem->children[0];
      if (dst.op == RtlOp::kMem) {
        if (ReplaceRegInExpr(&dst, target_regno, target_mode, replacement)) {
          changed = true;
        }
      } else if ((dst.op == RtlOp::kZeroExtract || dst.op == RtlOp::kSignExtract) &&
                 dst.children.size() >= 3) {
        for (size_t k = 1; k < dst.children.size(); ++k) {
          if (ReplaceRegInExpr(&dst.children[k], target_regno, target_mode, replacement)) {
            changed = true;
          }
        }
      }
      for (size_t k = 1; k < elem->children.size(); ++k) {
        if (ReplaceRegInExpr(&elem->children[k], target_regno, target_mode, replacement)) {
          changed = true;
        }
      }
      return changed;
    }
    return ReplaceRegInExpr(elem, target_regno, target_mode, replacement);
  };
  if (pat->op == RtlOp::kParallel) {
    bool changed = false;
    for (RtlExpr& elem : pat->children) {
      if (replace_elem(&elem)) {
        changed = true;
      }
    }
    return changed;
  }
  return replace_elem(pat);
}

std::optional<std::pair<int64_t, RtlMachineMode>> MatchScalarSpillSlotMem(const RtlExpr& mem_expr,
                                                                          bool frame_pointer_needed,
                                                                          int64_t min_offset,
                                                                          int64_t max_offset) {
  if (mem_expr.op != RtlOp::kMem || mem_expr.flags.volatil || mem_expr.flags.in_struct ||
      mem_expr.mode == RtlMachineMode::kBLK || mem_expr.children.size() != 1) {
    return std::nullopt;
  }
  std::optional<int64_t> off =
      ExtractMipsStackSlotOffset(mem_expr.children[0], frame_pointer_needed, min_offset);
  if (!off.has_value() || *off >= max_offset) {
    return std::nullopt;
  }
  return std::make_pair(*off, mem_expr.mode);
}

bool CanDirectMoveBetweenMemAndHardReg(int eff_hr, RtlMachineMode mode) {
  if (eff_hr < 0) {
    return false;
  }
  if (eff_hr >= 0 && eff_hr < 32) {
    return true;
  }
  if (eff_hr >= 32 && eff_hr < 64) {
    return mode == RtlMachineMode::kSF || mode == RtlMachineMode::kDF ||
           mode == RtlMachineMode::kSI || mode == RtlMachineMode::kDI;
  }
  return false;
}

// Mirrors `reload1.c:2941-2970` (`eliminate_regs`, `case SUBREG` on big-endian
// MIPS): when a spilled pseudo (`wide_mode` of 2, 4, or 8 bytes at
// `wide_off = slot_base + (8 - wide_sz)`) is accessed through a narrower or
// same-size cross-bank (`SI <-> SF` / `DI <-> DF`) `SUBREG`, `reload` replaces
// `(subreg:M (reg:W p) word)` with
// `(mem:M (plus sp (wide_off + word * unit + (min(unit, wide_sz) - min(unit, sz)))))`.
std::optional<int> TryComputeBigEndianSubregWord(int64_t slot_base, int64_t off,
                                                 RtlMachineMode sub_mode, RtlMachineMode wide_mode,
                                                 bool gp64) {
  const int wide_sz = MipsModeByteSize(wide_mode);
  const int sz = MipsModeByteSize(sub_mode);
  const int64_t wide_off = slot_base + (8 - wide_sz);
  if (wide_sz >= 4 && wide_sz <= 8 && sz == wide_sz && off == wide_off &&
      IsSameSizeScalarGpFpModePun(sub_mode, wide_mode)) {
    return 0;
  }
  if (wide_sz <= 1 || wide_sz > 8 || sz <= 0 || sz >= wide_sz) {
    return std::nullopt;
  }
  const int unit = gp64 ? 8 : 4;
  const int64_t rel = off - wide_off;
  if (rel < 0 || rel + sz > wide_sz) {
    return std::nullopt;
  }
  const int word_size = std::min(unit, wide_sz);
  const int expected_rem = word_size - std::min(unit, sz);
  if ((rel % unit) != expected_rem) {
    return std::nullopt;
  }
  return static_cast<int>(rel / unit);
}

std::optional<RtlExpr> LookupContainingSpilledSlotSubreg(
    int64_t slot_base, int64_t off, RtlMachineMode sub_mode, bool unchanging, bool gp64,
    const absl::flat_hash_map<int64_t, RtlExpr>& slot_to_pseudo) {
  for (int64_t cand_off : {slot_base, slot_base + 4, slot_base + 6}) {
    auto wide_it = slot_to_pseudo.find(cand_off);
    if (wide_it == slot_to_pseudo.end()) {
      continue;
    }
    if (const std::optional<int> word =
            TryComputeBigEndianSubregWord(slot_base, off, sub_mode, wide_it->second.mode, gp64);
        word.has_value()) {
      RtlExpr inner = wide_it->second;
      if (unchanging) {
        inner.flags.unchanging = true;
      }
      return RtlExpr::MakeSubreg(sub_mode, std::move(inner), *word);
    }
  }
  return std::nullopt;
}

int SpilledExprBaseRegNo(const RtlExpr& expr) {
  if (expr.IsReg()) {
    return expr.RegNo();
  }
  if (expr.op == RtlOp::kSubreg && expr.children.size() == 1 && expr.children[0].IsReg()) {
    return expr.children[0].RegNo();
  }
  return -1;
}

void ReplaceSpillSlotMemsInExpr(RtlExpr* expr, bool frame_pointer_needed, bool gp64,
                                int64_t min_offset, int64_t max_offset,
                                const absl::flat_hash_map<int64_t, RtlExpr>& slot_to_pseudo) {
  if (expr == nullptr) {
    return;
  }
  std::optional<std::pair<int64_t, RtlMachineMode>> m =
      MatchScalarSpillSlotMem(*expr, frame_pointer_needed, min_offset, max_offset);
  if (m.has_value()) {
    auto it = slot_to_pseudo.find(m->first);
    if (it != slot_to_pseudo.end() && it->second.mode == m->second) {
      RtlExpr repl = it->second;
      if (expr->flags.unchanging) {
        repl.flags.unchanging = true;
      }
      *expr = std::move(repl);
      return;
    }
    const int64_t slot_base = min_offset + ((m->first - min_offset) / 8) * 8;
    if (std::optional<RtlExpr> sub = LookupContainingSpilledSlotSubreg(
            slot_base, m->first, m->second, expr->flags.unchanging, gp64, slot_to_pseudo);
        sub.has_value()) {
      *expr = std::move(*sub);
      return;
    }
  }
  for (RtlExpr& child : expr->children) {
    ReplaceSpillSlotMemsInExpr(&child, frame_pointer_needed, gp64, min_offset, max_offset,
                               slot_to_pseudo);
  }
}

// Rewrites spill-slot `MEM`s inside `REG_NOTES` back to their spilled pseudos.
// Mirrors `global.c:1477-1505` (`mark_reg_death`) and `flow.c:2106, 2506`:
// register-only notes (`REG_DEAD`, `REG_UNUSED`, `REG_NO_CONFLICT`, `REG_INC`)
// must carry a bare `(reg ...)` datum—never a `(subreg ...)`, which causes
// `REGNO(note)` to read a pointer as an integer and segfault in `global_alloc`.
void RewriteSpillSlotMemsInRegNotes(const RtlExpr& pattern, bool frame_pointer_needed, bool gp64,
                                    int64_t min_offset, int64_t max_offset,
                                    const absl::flat_hash_map<int64_t, RtlExpr>& slot_to_pseudo,
                                    std::vector<RtlRegNote>* reg_notes) {
  if (reg_notes == nullptr || reg_notes->empty()) return;
  std::vector<RtlRegNote> kept;
  kept.reserve(reg_notes->size());
  for (RtlRegNote& note : *reg_notes) {
    ReplaceSpillSlotMemsInExpr(&note.datum, frame_pointer_needed, gp64, min_offset, max_offset,
                               slot_to_pseudo);
    const bool reg_only =
        note.kind == RtlMachineMode::kRegDead || note.kind == RtlMachineMode::kRegUnused ||
        note.kind == RtlMachineMode::kRegNoConflict || note.kind == RtlMachineMode::kRegInc;
    if (reg_only && note.datum.op == RtlOp::kSubreg && !note.datum.children.empty() &&
        note.datum.children[0].op == RtlOp::kReg) {
      RtlExpr base_reg = std::move(note.datum.children[0]);
      if ((note.kind == RtlMachineMode::kRegDead || note.kind == RtlMachineMode::kRegUnused) &&
          !pattern.ContainsReg(base_reg.RegNo())) {
        continue;
      }
      note.datum = std::move(base_reg);
    }
    if ((note.kind == RtlMachineMode::kRegDead || note.kind == RtlMachineMode::kRegUnused) &&
        note.datum.op == RtlOp::kReg && !note.datum.IsArgPointerReg()) {
      const int regno = note.datum.RegNo();
      const bool dup = std::any_of(kept.begin(), kept.end(), [&](const RtlRegNote& prev) {
        return prev.kind == note.kind && prev.datum.op == RtlOp::kReg &&
               !prev.datum.IsArgPointerReg() && prev.datum.RegNo() == regno;
      });
      if (dup) continue;
    }
    kept.push_back(std::move(note));
  }
  *reg_notes = std::move(kept);
}

// Mirrors `reload1.c:5186-5258` (`choose_reload_regs`: `reload_override_in[r] =
// reg_last_reload_reg[regno]`) and `reload1.c:6583, 6631` (`emit_reload_insns`):
// when a spilled pseudo `P` was inherited from its previous spill register `S`
// into the destination register `R` of an immediately following non-move
// instruction `I` (emitting `(set R S)` before `I` and substituting `R` for `P`
// in `I`'s inputs), Pass 2 rewrites `(set R S)` to `(set R P)`. Fold `(set R P)`
// back into `I`'s reads whenever `I` overwrites `R`, restoring the pre-reload
// `P` operand so `reload()` re-triggers `reg_last_reload_reg` inheritance.
void FoldInheritedReloadInputMoves(const absl::flat_hash_map<int, int>& reg_renumber,
                                   const absl::flat_hash_map<int, PseudoUseSummary>& summaries,
                                   bool gp64, bool fp64, const std::vector<bool>& was_inherited,
                                   const std::vector<int>& output_reload_regnos,
                                   const std::vector<uint64_t>& output_reload_write_masks,
                                   std::vector<RtlPatternAndNotes>* insns,
                                   absl::flat_hash_set<int>* folded_scratch_pseudos,
                                   absl::flat_hash_set<int>* target_note_pseudos) {
  if (insns == nullptr || insns->size() < 2 || was_inherited.size() != insns->size() ||
      output_reload_regnos.size() != insns->size()) {
    return;
  }
  auto insn_sets_exact_reg = [](const RtlExpr& pat, int regno, RtlMachineMode mode) {
    auto check = [&](const RtlExpr& e) {
      return e.op == RtlOp::kSet && e.children.size() == 2 && e.children[0].op == RtlOp::kReg &&
             !e.children[0].IsArgPointerReg() && e.children[0].RegNo() == regno &&
             e.children[0].mode == mode;
    };
    if (pat.op == RtlOp::kParallel) {
      return std::any_of(pat.children.begin(), pat.children.end(), check);
    }
    return check(pat);
  };
  std::vector<bool> drop(insns->size(), false);
  for (size_t k = 0; k + 1 < insns->size(); ++k) {
    if (drop[k]) {
      continue;
    }
    const RtlPatternAndNotes& mv = (*insns)[k];
    if (!was_inherited[k] && !mv.reg_notes.empty()) {
      continue;
    }
    if (mv.pattern.op != RtlOp::kSet || mv.pattern.children.size() != 2 ||
        mv.pattern.children[0].op != RtlOp::kReg || mv.pattern.children[0].IsArgPointerReg() ||
        !mv.pattern.children[1].IsPseudoReg()) {
      continue;
    }
    const RtlExpr& r_dst = mv.pattern.children[0];
    const RtlExpr& p_src = mv.pattern.children[1];
    if (r_dst.mode != p_src.mode || r_dst.RegNo() == p_src.RegNo() ||
        reg_renumber.contains(p_src.RegNo())) {
      continue;
    }
    bool mv_has_special_note = false;
    for (const RtlRegNote& n : mv.reg_notes) {
      if (n.kind != RtlMachineMode::kRegDead) {
        mv_has_special_note = true;
        break;
      }
    }
    if (mv_has_special_note) {
      continue;
    }
    const int r_eff_hr = EffectiveHardReg(r_dst.RegNo(), reg_renumber);
    const int r_nw = (r_dst.IsHardReg() && r_eff_hr >= 0)
                         ? std::max(1, MipsHardRegNregs(r_eff_hr, r_dst.mode, gp64, fp64))
                         : 1;
    auto hard_reg_dead_after = [&](size_t after_j) -> bool {
      if (!r_dst.IsHardReg() || r_eff_hr < 0) {
        return false;
      }
      auto overlaps_r = [&](int regno, RtlMachineMode mode) -> bool {
        const int h = EffectiveHardReg(regno, reg_renumber);
        if (h < 0) {
          return false;
        }
        const int nw = std::max(1, MipsHardRegNregs(h, mode, gp64, fp64));
        return std::max(h, r_eff_hr) < std::min(h + nw, r_eff_hr + r_nw);
      };
      auto pattern_reads_r = [&](const RtlExpr& pat) -> bool {
        bool reads = false;
        auto scan_expr = [&](const RtlExpr& expr) {
          expr.Visit([&](const RtlExpr& n) {
            if (!reads && n.op == RtlOp::kReg && !n.IsArgPointerReg() &&
                overlaps_r(n.RegNo(), n.mode)) {
              reads = true;
            }
          });
        };
        auto check_elem = [&](const RtlExpr& elem) {
          if (elem.op == RtlOp::kClobber) {
            return;
          }
          if (elem.op == RtlOp::kSet && !elem.children.empty()) {
            const RtlExpr& dst = elem.children[0];
            if (dst.op == RtlOp::kMem) {
              scan_expr(dst);
            } else if ((dst.op == RtlOp::kZeroExtract || dst.op == RtlOp::kSignExtract) &&
                       dst.children.size() >= 3) {
              for (size_t c = 1; c < dst.children.size(); ++c) {
                scan_expr(dst.children[c]);
              }
            }
            for (size_t c = 1; c < elem.children.size(); ++c) {
              scan_expr(elem.children[c]);
            }
            return;
          }
          scan_expr(elem);
        };
        if (pat.op == RtlOp::kParallel) {
          for (const RtlExpr& ch : pat.children) {
            check_elem(ch);
          }
        } else {
          check_elem(pat);
        }
        return reads;
      };
      auto is_arg_reg = [](int h) { return (h >= 4 && h <= 7) || (h >= 44 && h <= 47); };
      auto is_ret_or_fixed_reg = [](int h) {
        return h == 0 || h == 2 || h == 3 || (h >= 28 && h <= 33);
      };
      for (size_t m = after_j + 1; m < insns->size(); ++m) {
        if (drop[m]) {
          continue;
        }
        const RtlExpr& mpat = (*insns)[m].pattern;
        if (pattern_reads_r(mpat)) {
          return false;
        }
        if (IsCallPattern(mpat)) {
          bool call_reads_r = false;
          if ((*insns)[m].has_explicit_call_fusage) {
            for (const RtlExpr& fu : (*insns)[m].call_fusage) {
              fu.Visit([&](const RtlExpr& n) {
                if (!call_reads_r && n.IsHardReg() && !n.IsArgPointerReg() &&
                    overlaps_r(n.RegNo(), n.mode)) {
                  call_reads_r = true;
                }
              });
            }
          } else {
            for (int w = 0; w < r_nw; ++w) {
              if (is_arg_reg(r_eff_hr + w)) {
                call_reads_r = true;
                break;
              }
            }
          }
          if (call_reads_r) {
            return false;
          }
          bool all_call_used = true;
          for (int w = 0; w < r_nw; ++w) {
            const int h = r_eff_hr + w;
            if ((h >= 16 && h <= 23) || h == 30 || (h >= 52 && h <= 63)) {
              all_call_used = false;
            }
          }
          if (all_call_used) {
            return true;
          }
          continue;
        }
        bool writes_all = true;
        for (int w = 0; w < r_nw; ++w) {
          if (!InsnWritesOrClobbersRegOrEffHr(mpat, reg_renumber, gp64, fp64, r_eff_hr + w,
                                              r_eff_hr + w)) {
            writes_all = false;
            break;
          }
        }
        if (writes_all) {
          return true;
        }
        if (IsControlFlowBoundaryPattern(mpat)) {
          break;
        }
      }
      for (int w = 0; w < r_nw; ++w) {
        const int h = r_eff_hr + w;
        if (is_arg_reg(h) || is_ret_or_fixed_reg(h)) {
          return false;
        }
      }
      return true;
    };
    auto pseudo_dead_after = [&](size_t after_j) -> bool {
      if (!r_dst.IsPseudoReg()) {
        return false;
      }
      const auto sit = summaries.find(r_dst.RegNo());
      if (sit == summaries.end() || sit->second.multi_block) {
        return false;
      }
      for (size_t m = after_j + 1; m < insns->size(); ++m) {
        if (drop[m]) {
          continue;
        }
        const RtlExpr& mpat = (*insns)[m].pattern;
        bool reads_r = false;
        auto scan = [&](const RtlExpr& e) {
          e.Visit([&](const RtlExpr& n) {
            if (!reads_r && n.IsPseudoReg() && n.RegNo() == r_dst.RegNo()) {
              reads_r = true;
            }
          });
        };
        auto check_elem = [&](const RtlExpr& elem) {
          if (elem.op == RtlOp::kClobber) {
            return;
          }
          if (elem.op == RtlOp::kSet && !elem.children.empty()) {
            const RtlExpr& dst = elem.children[0];
            if (!dst.IsPseudoReg() || dst.RegNo() != r_dst.RegNo()) {
              scan(dst);
            }
            for (size_t c = 1; c < elem.children.size(); ++c) {
              scan(elem.children[c]);
            }
            return;
          }
          scan(elem);
        };
        if (mpat.op == RtlOp::kParallel) {
          for (const RtlExpr& ch : mpat.children) {
            check_elem(ch);
          }
        } else {
          check_elem(mpat);
        }
        if (reads_r) {
          return false;
        }
        if (insn_sets_exact_reg(mpat, r_dst.RegNo(), r_dst.mode)) {
          return true;
        }
      }
      return true;
    };
    size_t target_j = insns->size();
    for (size_t j = k + 1; j < insns->size(); ++j) {
      if (drop[j]) {
        continue;
      }
      const RtlPatternAndNotes& cand = (*insns)[j];
      if (IsCallPattern(cand.pattern) || IsControlFlowBoundaryPattern(cand.pattern)) {
        break;
      }
      if (cand.pattern.ContainsReg(r_dst.RegNo())) {
        const bool not_plain_reg_move = cand.pattern.op != RtlOp::kSet ||
                                        cand.pattern.children.size() != 2 ||
                                        cand.pattern.children[1].op != RtlOp::kReg;
        const uint64_t r_mask =
            (r_dst.IsHardReg() && r_eff_hr >= 0 && r_nw > 0 && r_nw < 64 && r_eff_hr + r_nw <= 64)
                ? (((uint64_t{1} << r_nw) - 1) << r_eff_hr)
                : 0;
        const bool output_reload_overwrites_r =
            output_reload_regnos[j] == r_dst.RegNo() ||
            (r_mask != 0 && j < output_reload_write_masks.size() &&
             (output_reload_write_masks[j] & r_mask) == r_mask);
        if (not_plain_reg_move &&
            (insn_sets_exact_reg(cand.pattern, r_dst.RegNo(), r_dst.mode) ||
             (was_inherited[k] &&
              (output_reload_overwrites_r || (r_dst.IsHardReg() && hard_reg_dead_after(j)) ||
               (r_dst.IsPseudoReg() && pseudo_dead_after(j)))))) {
          target_j = j;
        }
        break;
      }
      if (InsnWritesOrClobbersRegOrEffHr(cand.pattern, reg_renumber, gp64, fp64, r_dst.RegNo(),
                                         r_eff_hr) ||
          InsnWritesOrClobbersRegOrEffHr(cand.pattern, reg_renumber, gp64, fp64, p_src.RegNo(),
                                         /*target_eff_hr=*/-1)) {
        break;
      }
    }
    if (target_j >= insns->size()) {
      continue;
    }
    RtlPatternAndNotes& next = (*insns)[target_j];
    if (!was_inherited[k]) {
      // Mirrors `reload.c:1313, 1624` (`find_dummy_reload`): an output-register
      // input reload `(set R P)` (no `REG_DEAD`) followed by an `R`-overwriting
      // insn carrying an orphaned `REG_DEAD P` note while not mentioning `P`.
      const bool has_orphaned_dead =
          !next.pattern.ContainsReg(p_src.RegNo()) &&
          std::any_of(next.reg_notes.begin(), next.reg_notes.end(), [&](const RtlRegNote& ex) {
            return ex.kind == RtlMachineMode::kRegDead && ex.datum.IsPseudoReg() &&
                   ex.datum.RegNo() == p_src.RegNo();
          });
      if (!has_orphaned_dead) {
        continue;
      }
    }
    if (!ReplaceReadRegInPattern(&next.pattern, r_dst.RegNo(), r_dst.mode, p_src)) {
      continue;
    }
    for (const RtlRegNote& n : mv.reg_notes) {
      if (n.kind == RtlMachineMode::kRegDead && n.datum.IsPseudoReg() &&
          n.datum.RegNo() == p_src.RegNo()) {
        const bool already_dead =
            std::any_of(next.reg_notes.begin(), next.reg_notes.end(), [&](const RtlRegNote& ex) {
              return ex.kind == RtlMachineMode::kRegDead && ex.datum.IsPseudoReg() &&
                     ex.datum.RegNo() == p_src.RegNo();
            });
        if (!already_dead) {
          auto ins_it = next.reg_notes.begin();
          if (next.pattern.op == RtlOp::kSet && next.pattern.children.size() >= 2) {
            auto first_preorder = [&](int target_r) -> int {
              int idx = 0;
              int found = std::numeric_limits<int>::max();
              next.pattern.children[1].Visit([&](const RtlExpr& node) {
                if (node.op == RtlOp::kReg && !node.IsArgPointerReg()) {
                  if (node.RegNo() == target_r && found == std::numeric_limits<int>::max()) {
                    found = idx;
                  }
                  ++idx;
                }
              });
              return found;
            };
            const int my_ord = first_preorder(p_src.RegNo());
            ins_it = std::find_if(next.reg_notes.begin(), next.reg_notes.end(),
                                  [&](const RtlRegNote& ex) {
                                    if (ex.kind == RtlMachineMode::kRegEquiv) return false;
                                    if (ex.kind != RtlMachineMode::kRegDead ||
                                        ex.datum.op != RtlOp::kReg || ex.datum.IsArgPointerReg()) {
                                      return true;
                                    }
                                    return first_preorder(ex.datum.RegNo()) > my_ord;
                                  });
          }
          next.reg_notes.insert(ins_it, n);
        }
      }
    }
    if (r_dst.IsHardReg() && !next.pattern.ContainsReg(r_dst.RegNo())) {
      RemoveDeadOrUnusedNotesForReg(&next.reg_notes, r_dst.RegNo());
    }
    if (r_dst.IsPseudoReg() && !next.pattern.ContainsReg(r_dst.RegNo())) {
      RemoveDeadOrUnusedNotesForReg(&next.reg_notes, r_dst.RegNo());
    }
    if (folded_scratch_pseudos != nullptr && r_dst.IsPseudoReg()) {
      folded_scratch_pseudos->insert(r_dst.RegNo());
    }
    if (target_note_pseudos != nullptr) {
      target_note_pseudos->insert(p_src.RegNo());
    }
    drop[k] = true;
  }
  std::vector<RtlPatternAndNotes> out;
  out.reserve(insns->size());
  for (size_t k = 0; k < insns->size(); ++k) {
    if (!drop[k]) {
      out.push_back(std::move((*insns)[k]));
    }
  }
  *insns = std::move(out);
}

struct FallthroughInheritedReload {
  int r_rel = -1;
  RtlMachineMode mode = RtlMachineMode::kSi;
  int eff_hr = -1;
  RtlExpr pseudo;
};

bool IsConditionalJumpPattern(const RtlExpr& pat) {
  return pat.op == RtlOp::kSet && pat.children.size() == 2 && pat.children[0].op == RtlOp::kPc &&
         pat.children[1].op == RtlOp::kIfThenElse;
}

void PushFallthroughInheritedReload(int r_rel, RtlMachineMode mode, int eff_hr,
                                    const RtlExpr& pseudo, bool gp64, bool fp64,
                                    std::vector<FallthroughInheritedReload>* fallthrough_out) {
  if (fallthrough_out == nullptr || r_rel < 0 || r_rel >= kFirstPseudoRegister) {
    return;
  }
  const int r_nw = std::max(1, MipsHardRegNregs(r_rel, mode, gp64, fp64));
  const int e_nw = (eff_hr >= 0) ? std::max(1, MipsHardRegNregs(eff_hr, mode, gp64, fp64)) : 0;
  auto overlaps = [](int a, int anw, int b, int bnw) {
    return a >= 0 && b >= 0 && anw > 0 && bnw > 0 && a < b + bnw && b < a + anw;
  };
  fallthrough_out->erase(
      std::remove_if(fallthrough_out->begin(), fallthrough_out->end(),
                     [&](const FallthroughInheritedReload& prev) {
                       const int prev_rnw =
                           (prev.r_rel >= 0 && prev.r_rel < kFirstPseudoRegister)
                               ? std::max(1, MipsHardRegNregs(prev.r_rel, prev.mode, gp64, fp64))
                               : 0;
                       const int prev_enw =
                           (prev.eff_hr >= 0)
                               ? std::max(1, MipsHardRegNregs(prev.eff_hr, prev.mode, gp64, fp64))
                               : 0;
                       return overlaps(r_rel, r_nw, prev.r_rel, prev_rnw) ||
                              overlaps(r_rel, r_nw, prev.eff_hr, prev_enw) ||
                              overlaps(eff_hr, e_nw, prev.r_rel, prev_rnw) ||
                              overlaps(eff_hr, e_nw, prev.eff_hr, prev_enw);
                     }),
      fallthrough_out->end());
  fallthrough_out->push_back(
      FallthroughInheritedReload{.r_rel = r_rel, .mode = mode, .eff_hr = eff_hr, .pseudo = pseudo});
}

// Per `reload1.c:3965-3981` (`reload_as_needed`), reload register inheritance
// (`reg_reloaded_contents[]`) is cleared at `CODE_LABEL` and (for call-used
// hard regs) at `CALL_INSN`, NOT at a conditional `JUMP_INSN`. Apply surviving
// hard-register output-reload inheritance from the preceding fallthrough block
// into a non-labeled successor block.
void ApplyFallthroughInheritedReloads(const absl::flat_hash_map<int, int>& reg_renumber, bool gp64,
                                      bool fp64,
                                      std::vector<FallthroughInheritedReload>* active_reloads,
                                      std::vector<RtlPatternAndNotes>* insns) {
  if (active_reloads == nullptr || active_reloads->empty() || insns == nullptr) {
    return;
  }
  std::vector<FallthroughInheritedReload> surviving;
  for (const FallthroughInheritedReload& entry : *active_reloads) {
    bool killed = false;
    for (size_t m = 0; m < insns->size(); ++m) {
      if (ReplaceReadRegInPattern(&(*insns)[m].pattern, entry.r_rel, entry.mode, entry.pseudo)) {
        if (!(*insns)[m].pattern.ContainsReg(entry.r_rel)) {
          RemoveDeadOrUnusedNotesForReg(&(*insns)[m].reg_notes, entry.r_rel);
        }
      }
      const RtlExpr& pat = (*insns)[m].pattern;
      if (InsnWritesOrClobbersRegOrEffHr(pat, reg_renumber, gp64, fp64, entry.r_rel,
                                         entry.eff_hr) ||
          InsnWritesOrClobbersRegOrEffHr(pat, reg_renumber, gp64, fp64, entry.pseudo.RegNo(),
                                         /*target_eff_hr=*/-1) ||
          (IsControlFlowBoundaryPattern(pat) && !IsConditionalJumpPattern(pat))) {
        killed = true;
        break;
      }
    }
    if (!killed) {
      surviving.push_back(entry);
    }
  }
  *active_reloads = std::move(surviving);
}

bool IsScalarIntMode(RtlMachineMode mode) {
  return mode == RtlMachineMode::kQI || mode == RtlMachineMode::kHI ||
         mode == RtlMachineMode::kSI || mode == RtlMachineMode::kDI;
}

std::optional<RtlExpr> MatchSpilledSlotPseudo(
    const RtlExpr& expr, bool frame_pointer_needed, bool gp64, int64_t min_offset,
    int64_t max_offset, const absl::flat_hash_map<int64_t, RtlExpr>& slot_to_pseudo) {
  // Per `reload.c:818-884, 5027` (`find_reloads`), when `reload` substitutes a
  // spilled pseudo's stack slot inside `(subreg:M1 (reg:M2 p) w)` prior to
  // `alter_subreg`, the input reload source is `(subreg:M1 (mem:M2 [slot]) w)`.
  if (expr.op == RtlOp::kSubreg && expr.children.size() == 1 &&
      expr.children[0].op == RtlOp::kMem) {
    std::optional<RtlExpr> inner = MatchSpilledSlotPseudo(
        expr.children[0], frame_pointer_needed, gp64, min_offset, max_offset, slot_to_pseudo);
    if (inner.has_value() && inner->op == RtlOp::kReg) {
      return RtlExpr::MakeSubreg(expr.mode, std::move(*inner), static_cast<int>(expr.int_val));
    }
    return std::nullopt;
  }
  std::optional<std::pair<int64_t, RtlMachineMode>> m =
      MatchScalarSpillSlotMem(expr, frame_pointer_needed, min_offset, max_offset);
  if (!m.has_value()) {
    return std::nullopt;
  }
  auto it = slot_to_pseudo.find(m->first);
  if (it != slot_to_pseudo.end() && it->second.mode == m->second) {
    RtlExpr repl = it->second;
    if (expr.flags.unchanging) {
      repl.flags.unchanging = true;
    }
    return repl;
  }
  const int64_t slot_base = min_offset + ((m->first - min_offset) / 8) * 8;
  return LookupContainingSpilledSlotSubreg(slot_base, m->first, m->second, expr.flags.unchanging,
                                           gp64, slot_to_pseudo);
}

// Replaces reads of `target_regno` with `pseudo`, preserving any enclosing
// `(subreg:M1 (reg:M2 target_regno) 0)` (`reload.c:818-884`, `5027`) and, when
// `allow_paradoxical_subreg` is set (post-`final.c:2095` `alter_subreg` on a
// hard reload reg), lifting paradoxical integer reads `(reg:M1 target_regno)`
// (`M1 > slot_mode`, `M1 <= word`) back to `(subreg:M1 pseudo 0)`
// (`reload.c:825-839`, `config/mips/mips.h:1163`).
bool ReplaceSpilledReadInExpr(RtlExpr* expr, int target_regno, RtlMachineMode slot_mode,
                              const RtlExpr& pseudo, bool allow_paradoxical_subreg,
                              int units_per_word, bool inside_subreg) {
  if (expr == nullptr) {
    return false;
  }
  if (expr->op == RtlOp::kReg && !expr->IsArgPointerReg() && expr->RegNo() == target_regno) {
    if (expr->mode == slot_mode && (!inside_subreg || pseudo.op != RtlOp::kSubreg)) {
      *expr = pseudo;
      return true;
    }
    if (allow_paradoxical_subreg && !inside_subreg && pseudo.op != RtlOp::kSubreg &&
        IsScalarIntMode(slot_mode) && IsScalarIntMode(expr->mode) &&
        MipsModeByteSize(expr->mode) > MipsModeByteSize(slot_mode) &&
        MipsModeByteSize(expr->mode) <= units_per_word) {
      *expr = RtlExpr::MakeSubreg(expr->mode, pseudo, /*word_num=*/0);
      return true;
    }
    return false;
  }
  bool changed = false;
  // Mirrors `config/mips/mips.h` (`GO_IF_LEGITIMATE_ADDRESS`): never substitute
  // a `SUBREG` inside another `SUBREG` or inside a `MEM` address.
  const bool child_in_subreg =
      inside_subreg || (expr->op == RtlOp::kSubreg) || (expr->op == RtlOp::kMem);
  for (RtlExpr& child : expr->children) {
    if (ReplaceSpilledReadInExpr(&child, target_regno, slot_mode, pseudo, allow_paradoxical_subreg,
                                 units_per_word, child_in_subreg)) {
      changed = true;
    }
  }
  return changed;
}

bool ReplaceSpilledReadInPattern(RtlExpr* pat, int target_regno, RtlMachineMode slot_mode,
                                 const RtlExpr& pseudo, bool allow_paradoxical_subreg,
                                 int units_per_word) {
  auto replace_elem = [&](RtlExpr* elem) -> bool {
    if (elem->op == RtlOp::kUse || elem->op == RtlOp::kClobber) {
      return false;
    }
    if (elem->op == RtlOp::kSet && !elem->children.empty()) {
      bool changed = false;
      RtlExpr& dst = elem->children[0];
      if (dst.op == RtlOp::kMem) {
        if (ReplaceSpilledReadInExpr(&dst, target_regno, slot_mode, pseudo,
                                     allow_paradoxical_subreg, units_per_word,
                                     /*inside_subreg=*/false)) {
          changed = true;
        }
      } else if ((dst.op == RtlOp::kZeroExtract || dst.op == RtlOp::kSignExtract) &&
                 dst.children.size() >= 3) {
        for (size_t k = 1; k < dst.children.size(); ++k) {
          if (ReplaceSpilledReadInExpr(&dst.children[k], target_regno, slot_mode, pseudo,
                                       allow_paradoxical_subreg, units_per_word,
                                       /*inside_subreg=*/false)) {
            changed = true;
          }
        }
      }
      for (size_t k = 1; k < elem->children.size(); ++k) {
        if (ReplaceSpilledReadInExpr(&elem->children[k], target_regno, slot_mode, pseudo,
                                     allow_paradoxical_subreg, units_per_word,
                                     /*inside_subreg=*/false)) {
          changed = true;
        }
      }
      return changed;
    }
    return ReplaceSpilledReadInExpr(elem, target_regno, slot_mode, pseudo, allow_paradoxical_subreg,
                                    units_per_word, /*inside_subreg=*/false);
  };
  if (pat->op == RtlOp::kParallel) {
    bool changed = false;
    for (RtlExpr& elem : pat->children) {
      if (replace_elem(&elem)) {
        changed = true;
      }
    }
    return changed;
  }
  return replace_elem(pat);
}

// On `InvertAlterReg` outputs at `-O1+`: `reload.c` emits single-consumer input
// reloads immediately adjacent to their consumer; hoisting the consumer back to
// `reload_idx + 1` restores its pre-`reload` `INSN_LUID` order across pure
// register ALU insns and not-yet-folded spill-slot loads, without crossing any
// instruction that itself requires a reload or depends on `cons_pat`.
void TryHoistSingleConsumerToInputReload(
    size_t reload_idx, size_t last_replaced_idx, int opt_level, bool frame_pointer_needed,
    bool gp64, bool fp64, int64_t min_offset, int64_t max_offset,
    const absl::flat_hash_map<int, int>& reg_renumber,
    const absl::flat_hash_map<int64_t, RtlExpr>& slot_to_pseudo,
    std::vector<RtlPatternAndNotes>* insns, std::vector<bool>* drop_input,
    std::vector<bool>* input_inherited) {
  const RtlExpr& cons_pat = (*insns)[last_replaced_idx].pattern;
  bool cons_has_mem = false;
  cons_pat.Visit([&](const RtlExpr& n) {
    if (n.op == RtlOp::kMem) cons_has_mem = true;
  });
  if (cons_has_mem || cons_pat.op != RtlOp::kSet || cons_pat.children.size() != 2 ||
      cons_pat.children[0].op != RtlOp::kReg || cons_pat.children[0].IsArgPointerReg()) {
    return;
  }
  const int cons_dst = cons_pat.children[0].RegNo();
  const int cons_dst_hr = EffectiveHardReg(cons_dst, reg_renumber);
  const int cons_dst_nw =
      (cons_dst_hr >= 0)
          ? std::max(1, MipsHardRegNregs(cons_dst_hr, cons_pat.children[0].mode, gp64, fp64))
          : 1;
  std::vector<std::pair<int, std::pair<int, int>>> cons_reads;
  cons_pat.children[1].Visit([&](const RtlExpr& n) {
    if (n.op == RtlOp::kReg && !n.IsArgPointerReg()) {
      const int rr = n.RegNo();
      const int rhr = EffectiveHardReg(rr, reg_renumber);
      const int rnw = (rhr >= 0) ? std::max(1, MipsHardRegNregs(rhr, n.mode, gp64, fp64)) : 1;
      cons_reads.push_back({rr, {rhr, rnw}});
    }
  });

  bool can_hoist = true;
  for (size_t k = reload_idx + 1; k < last_replaced_idx && can_hoist; ++k) {
    if ((*drop_input)[k] || IsCallPattern((*insns)[k].pattern) ||
        IsControlFlowBoundaryPattern((*insns)[k].pattern)) {
      can_hoist = false;
      break;
    }
    const RtlExpr& mid_pat = (*insns)[k].pattern;
    if (opt_level >= 2) {
      if (mid_pat.op == RtlOp::kSet && mid_pat.children.size() == 2 &&
          mid_pat.children[0].op == RtlOp::kReg && !mid_pat.children[0].IsArgPointerReg() &&
          mid_pat.children[1].op == RtlOp::kReg && !mid_pat.children[1].IsArgPointerReg()) {
        const int md_hr = EffectiveHardReg(mid_pat.children[0].RegNo(), reg_renumber);
        const int ms_hr = EffectiveHardReg(mid_pat.children[1].RegNo(), reg_renumber);
        const bool md_fpr = (md_hr >= 32 && md_hr < 64);
        const bool ms_fpr = (ms_hr >= 32 && ms_hr < 64);
        const bool md_hilo = (md_hr >= 64 && md_hr < 66);
        const bool ms_hilo = (ms_hr >= 64 && ms_hr < 66);
        if ((md_hr >= 0 && ms_hr >= 0 && md_fpr != ms_fpr) || md_hilo || ms_hilo) {
          can_hoist = false;
          break;
        }
      }
      mid_pat.Visit([&](const RtlExpr& n) {
        if (n.op == RtlOp::kMem && !MatchSpilledSlotPseudo(n, frame_pointer_needed, gp64,
                                                           min_offset, max_offset, slot_to_pseudo)
                                        .has_value()) {
          can_hoist = false;
        } else if (n.IsPseudoReg() && !reg_renumber.contains(n.RegNo())) {
          can_hoist = false;
        } else if (n.op == RtlOp::kReg && !n.IsArgPointerReg()) {
          const int nhr = EffectiveHardReg(n.RegNo(), reg_renumber);
          if (nhr >= 64 && nhr < 66) {
            can_hoist = false;
          }
        }
      });
      if (!can_hoist) {
        break;
      }
    }
    if (mid_pat.ContainsReg(cons_dst)) {
      can_hoist = false;
      break;
    }
    if (cons_dst_hr >= 0) {
      for (int h = cons_dst_hr; h < cons_dst_hr + cons_dst_nw; ++h) {
        if (InsnWritesOrClobbersRegOrEffHr(mid_pat, reg_renumber, gp64, fp64, cons_dst, h)) {
          can_hoist = false;
          break;
        }
      }
      mid_pat.Visit([&](const RtlExpr& n) {
        if (n.op == RtlOp::kReg && !n.IsArgPointerReg()) {
          const int nhr = EffectiveHardReg(n.RegNo(), reg_renumber);
          if (nhr >= 0) {
            const int nnw = std::max(1, MipsHardRegNregs(nhr, n.mode, gp64, fp64));
            if (nhr < cons_dst_hr + cons_dst_nw && cons_dst_hr < nhr + nnw) {
              can_hoist = false;
            }
          }
        }
      });
    }
    for (const auto& [rr, hr_span] : cons_reads) {
      if (InsnWritesOrClobbersRegOrEffHr(mid_pat, reg_renumber, gp64, fp64, rr, -1)) {
        can_hoist = false;
        break;
      }
      if (hr_span.first >= 0) {
        for (int h = hr_span.first; h < hr_span.first + hr_span.second; ++h) {
          if (InsnWritesOrClobbersRegOrEffHr(mid_pat, reg_renumber, gp64, fp64, rr, h)) {
            can_hoist = false;
            break;
          }
        }
      }
    }
  }
  if (can_hoist) {
    std::rotate(insns->begin() + static_cast<ptrdiff_t>(reload_idx + 1),
                insns->begin() + static_cast<ptrdiff_t>(last_replaced_idx),
                insns->begin() + static_cast<ptrdiff_t>(last_replaced_idx + 1));
    std::rotate(drop_input->begin() + static_cast<ptrdiff_t>(reload_idx + 1),
                drop_input->begin() + static_cast<ptrdiff_t>(last_replaced_idx),
                drop_input->begin() + static_cast<ptrdiff_t>(last_replaced_idx + 1));
    std::rotate(input_inherited->begin() + static_cast<ptrdiff_t>(reload_idx + 1),
                input_inherited->begin() + static_cast<ptrdiff_t>(last_replaced_idx),
                input_inherited->begin() + static_cast<ptrdiff_t>(last_replaced_idx + 1));
  }
}

// Pass 1 (`reload.c:818-884`, `reload1.c:6075-6235`): fold input reloads
// `(set (reg:M r_rel) slot_mem_k)` into subsequent consumer instructions reading
// `r_rel` (including `(subreg:M1 (reg:M r_rel) 0)` and `alter_subreg`-collapsed
// paradoxical integer reads on hard reload regs) before `r_rel` is overwritten.
// Mirrors `reload1.c:4128-4380, 6929-6974` (`emit_reload_insns` +
// `delete_output_reload`) and `local-alloc.c:1058`: when `reload` uses the same
// spill register `hr` for both an input address reload `(set hr slot_mem)` and
// an immediately following `delete_output_reload` `REG_EQUIV` definition
// `(set hr rhs(hr))` carrying `(REG_EQUIV rhs(slot_mem))`, `InvertAlterReg`
// unifies both instructions into a single 2-def pseudo `r_rel`. Fold the input
// reload back into `next_insn` and record `r_rel` as a self-reused
// `delete_output_reload` orphan.
bool TryFoldSelfReusedEquivInputReload(size_t block_idx, int opt_level,
                                       bool allow_pseudo_reload_reg, bool gp64, bool fp64,
                                       const absl::flat_hash_map<int, int>& reg_renumber,
                                       const absl::flat_hash_map<int, PseudoUseSummary>& summaries,
                                       const RtlPatternAndNotes& cur_insn, const RtlExpr& dst,
                                       const RtlExpr& pseudo, RtlPatternAndNotes* next_insn,
                                       absl::flat_hash_set<int>* reversed_reload_regs,
                                       absl::btree_set<int>* self_reused_output_orphans) {
  if (!allow_pseudo_reload_reg || opt_level < 1 || next_insn == nullptr || !dst.IsPseudoReg()) {
    return false;
  }
  const int r_rel = dst.RegNo();
  const auto rit = reg_renumber.find(r_rel);
  const auto sum_it = summaries.find(r_rel);
  if (rit == reg_renumber.end() || rit->second < 0 || sum_it == summaries.end() ||
      sum_it->second.multi_block || sum_it->second.only_block != block_idx ||
      sum_it->second.def_count != 2 || sum_it->second.used_in_special_context) {
    return false;
  }
  if (next_insn->pattern.op != RtlOp::kSet || next_insn->pattern.children.size() != 2 ||
      !next_insn->pattern.children[0].IsPseudoReg() ||
      next_insn->pattern.children[0].RegNo() != r_rel ||
      next_insn->pattern.children[0].mode != dst.mode) {
    return false;
  }
  const RtlExpr& slot_mem = cur_insn.pattern.children[1];
  const int units_per_word = gp64 ? 8 : 4;
  RtlExpr rhs_with_slot = next_insn->pattern.children[1];
  if (!rhs_with_slot.ContainsReg(r_rel)) {
    return false;
  }
  auto subst_reg_in_expr = [&](const auto& self, RtlExpr* expr, const RtlExpr& repl) -> void {
    if (expr->IsPseudoReg() && expr->RegNo() == r_rel && expr->mode == dst.mode) {
      *expr = repl;
      return;
    }
    for (RtlExpr& ch : expr->children) {
      self(self, &ch, repl);
    }
  };
  subst_reg_in_expr(subst_reg_in_expr, &rhs_with_slot, slot_mem);
  if (rhs_with_slot.ContainsReg(r_rel)) {
    return false;
  }
  const bool equiv_matches = std::any_of(
      next_insn->reg_notes.begin(), next_insn->reg_notes.end(), [&](const RtlRegNote& note) {
        return note.kind == RtlMachineMode::kRegEquiv && note.datum == rhs_with_slot;
      });
  if (!equiv_matches) {
    return false;
  }
  RtlExpr probe_pat = next_insn->pattern;
  if (!ReplaceSpilledReadInPattern(&probe_pat, r_rel, dst.mode, pseudo,
                                   /*allow_paradoxical_subreg=*/false, units_per_word) ||
      probe_pat.children[1].ContainsReg(r_rel)) {
    return false;
  }
  next_insn->pattern = std::move(probe_pat);
  const int eff_hr = rit->second;
  const int eff_nw = std::max(1, MipsHardRegNregs(eff_hr, dst.mode, gp64, fp64));
  if (reversed_reload_regs != nullptr) {
    for (int w = 0; w < eff_nw; ++w) {
      reversed_reload_regs->insert(eff_hr + w);
    }
  }
  if (self_reused_output_orphans != nullptr) {
    self_reused_output_orphans->insert(r_rel);
  }
  return true;
}

std::vector<RtlPatternAndNotes> FoldSpilledPseudoInputReloadsInBlock(
    size_t block_idx, int opt_level, bool frame_pointer_needed, bool gp64, bool fp64,
    bool allow_pseudo_reload_reg, int64_t min_offset, int64_t max_offset,
    const absl::flat_hash_map<int, int>& reg_renumber,
    const absl::flat_hash_map<int, PseudoUseSummary>& summaries,
    const absl::flat_hash_map<int64_t, RtlExpr>& slot_to_pseudo,
    std::vector<RtlPatternAndNotes>* insns, std::vector<bool>* input_inherited_reads,
    absl::flat_hash_set<int>* reversed_reload_regs, absl::flat_hash_set<int>* proven_spill_regs,
    absl::flat_hash_set<int>* folded_scratch_pseudos,
    std::vector<FallthroughInheritedReload>* fallthrough_out = nullptr,
    std::vector<uint64_t>* dropped_input_kill_masks = nullptr,
    absl::btree_set<int>* self_reused_output_orphans = nullptr) {
  const int units_per_word = gp64 ? 8 : 4;
  auto is_eligible_reload_reg = [&](int regno) -> bool {
    if (regno >= 0 && regno < kFirstPseudoRegister) {
      return true;
    }
    return allow_pseudo_reload_reg &&
           IsSingleBlockScratchPseudo(regno, block_idx, reg_renumber, summaries);
  };

  std::vector<bool> drop_input(insns->size(), false);
  std::vector<bool> input_inherited(insns->size(), false);
  for (size_t i = 0; i < insns->size(); ++i) {
    const RtlPatternAndNotes& insn = (*insns)[i];
    if (!insn.reg_notes.empty() || insn.pattern.op != RtlOp::kSet ||
        insn.pattern.children.size() != 2) {
      continue;
    }
    const RtlExpr& dst = insn.pattern.children[0];
    if (dst.op != RtlOp::kReg || dst.IsArgPointerReg()) {
      continue;
    }
    std::optional<RtlExpr> pseudo =
        MatchSpilledSlotPseudo(insn.pattern.children[1], frame_pointer_needed, gp64, min_offset,
                               max_offset, slot_to_pseudo);
    if (!pseudo.has_value() || pseudo->mode != dst.mode) {
      continue;
    }
    if (!is_eligible_reload_reg(dst.RegNo())) {
      if (i + 1 < insns->size() && !drop_input[i + 1] &&
          TryFoldSelfReusedEquivInputReload(block_idx, opt_level, allow_pseudo_reload_reg, gp64,
                                            fp64, reg_renumber, summaries, insn, dst, *pseudo,
                                            &(*insns)[i + 1], reversed_reload_regs,
                                            self_reused_output_orphans)) {
        drop_input[i] = true;
      }
      continue;
    }

    const int r_rel = dst.RegNo();
    const int pseudo_base_regno = SpilledExprBaseRegNo(*pseudo);
    const int eff_hr = EffectiveHardReg(r_rel, reg_renumber);
    const bool allow_paradoxical = (r_rel < kFirstPseudoRegister);

    // Check whether the sole consumer of `r_rel` is a plain register-to-register
    // move `(set (reg:M r_dst) (reg:M r_rel))` where `r_dst` could load directly
    // from memory in `mips.md` without an input reload (meaning `.08.lreg` had
    // an explicit move through `r_rel`).
    if (r_rel >= kFirstPseudoRegister && i + 1 < insns->size()) {
      const RtlExpr& next_pat = (*insns)[i + 1].pattern;
      if (next_pat.op == RtlOp::kSet && next_pat.children.size() == 2 &&
          next_pat.children[0].op == RtlOp::kReg && !next_pat.children[0].IsArgPointerReg() &&
          next_pat.children[1].op == RtlOp::kReg && !next_pat.children[1].IsArgPointerReg() &&
          next_pat.children[1].RegNo() == r_rel && next_pat.children[0].mode == dst.mode) {
        const int dst_hr = EffectiveHardReg(next_pat.children[0].RegNo(), reg_renumber);
        auto sum_it = summaries.find(r_rel);
        if (CanDirectMoveBetweenMemAndHardReg(dst_hr, dst.mode) && sum_it != summaries.end() &&
            sum_it->second.use_count == 1) {
          continue;
        }
      }
    }

    // For pseudo `r_rel`, confirm ALL uses of `r_rel` fall within the foldable
    // consumer window before `eff_hr` is overwritten or control flow splits.
    if (r_rel >= kFirstPseudoRegister) {
      int replaceable_reads = 0;
      for (size_t j = i + 1; j < insns->size(); ++j) {
        if (drop_input[j]) {
          continue;
        }
        RtlExpr probe = (*insns)[j].pattern;
        int before_hits = 0;
        probe.Visit([&](const RtlExpr& node) {
          if (node.op == RtlOp::kReg && !node.IsArgPointerReg() && node.RegNo() == r_rel) {
            ++before_hits;
          }
        });
        if (before_hits > 0 &&
            ReplaceSpilledReadInPattern(&probe, r_rel, dst.mode, *pseudo,
                                        /*allow_paradoxical_subreg=*/false, units_per_word)) {
          int after_hits = 0;
          probe.Visit([&](const RtlExpr& node) {
            if (node.op == RtlOp::kReg && !node.IsArgPointerReg() && node.RegNo() == r_rel) {
              ++after_hits;
            }
          });
          replaceable_reads += (before_hits - after_hits);
        }
        if (InsnWritesOrClobbersRegOrEffHr((*insns)[j].pattern, reg_renumber, gp64, fp64, r_rel,
                                           eff_hr) ||
            InsnWritesOrClobbersRegOrEffHr((*insns)[j].pattern, reg_renumber, gp64, fp64,
                                           pseudo_base_regno, /*target_eff_hr=*/-1) ||
            IsControlFlowBoundaryPattern((*insns)[j].pattern)) {
          break;
        }
      }
      auto sum_it = summaries.find(r_rel);
      if (sum_it == summaries.end() || replaceable_reads != sum_it->second.use_count ||
          replaceable_reads == 0) {
        continue;
      }
    }

    const int eff_nw =
        (eff_hr >= 0) ? std::max(1, MipsHardRegNregs(eff_hr, dst.mode, gp64, fp64)) : 1;
    // Mirrors `reload1.c:5275-5310` (`choose_reload_regs` -> `find_equiv_reg`):
    // a real MIPS ABI call-argument load `(set (reg:M arg_hr) slot_mem)`
    // (`$a0..$a3` / `$f12..$f15`) surviving alive into a `CALL_INSN` must NOT
    // be deleted as an input reload, even when a subsequent pre-call insn
    // inherited `slot_mem` from `arg_hr`. Keep `[i]` (Pass 3 rewrites it to
    // `(set arg_hr *pseudo)`) and mark inherited consumers for
    // `FoldInheritedReloadInputMoves`.
    bool survives_into_call = false;
    if (r_rel < kFirstPseudoRegister) {
      bool is_abi_arg = false;
      for (int w = 0; w < eff_nw; ++w) {
        const int h = r_rel + w;
        if ((h >= 4 && h <= 7) || (h >= 44 && h <= 47)) {
          is_abi_arg = true;
          break;
        }
      }
      if (is_abi_arg) {
        for (size_t j = i + 1; j < insns->size(); ++j) {
          if (drop_input[j]) {
            continue;
          }
          const RtlPatternAndNotes& cand = (*insns)[j];
          if (IsCallPattern(cand.pattern)) {
            // Mirrors `calls.c:422-433` (`CALL_INSN_FUNCTION_USAGE`): when
            // explicit `call_fusage` is present and empty, the call consumes
            // zero register arguments.
            if (!cand.has_explicit_call_fusage) {
              survives_into_call = true;
            } else {
              for (const RtlExpr& fu : cand.call_fusage) {
                fu.Visit([&](const RtlExpr& n) {
                  if (n.IsHardReg() && !n.IsArgPointerReg()) {
                    const int nw = std::max(1, MipsHardRegNregs(n.RegNo(), n.mode, gp64, fp64));
                    if (std::max(n.RegNo(), r_rel) < std::min(n.RegNo() + nw, r_rel + eff_nw)) {
                      survives_into_call = true;
                    }
                  }
                });
              }
            }
            break;
          }
          bool has_dead = false;
          for (const RtlRegNote& note : cand.reg_notes) {
            if (note.kind == RtlMachineMode::kRegDead && note.datum.IsHardReg() &&
                !note.datum.IsArgPointerReg()) {
              const int nw =
                  std::max(1, MipsHardRegNregs(note.datum.RegNo(), note.datum.mode, gp64, fp64));
              if (std::max(note.datum.RegNo(), r_rel) <
                  std::min(note.datum.RegNo() + nw, r_rel + eff_nw)) {
                has_dead = true;
                break;
              }
            }
          }
          if (has_dead) {
            break;
          }
          bool writes_r = false;
          for (int w = 0; w < eff_nw; ++w) {
            if (InsnWritesOrClobbersRegOrEffHr(cand.pattern, reg_renumber, gp64, fp64, r_rel + w,
                                               r_rel + w)) {
              writes_r = true;
              break;
            }
          }
          if (writes_r || IsControlFlowBoundaryPattern(cand.pattern)) {
            break;
          }
        }
      }
    }

    int replaced_insn_count = 0;
    size_t last_replaced_idx = 0;
    bool consumer_writes_eff_hr = false;
    bool survived_to_block_end = true;
    for (size_t j = i + 1; j < insns->size(); ++j) {
      if (drop_input[j]) {
        continue;
      }
      if (survives_into_call && IsCallPattern((*insns)[j].pattern)) {
        survived_to_block_end = false;
        break;
      }
      if (ReplaceSpilledReadInPattern(&(*insns)[j].pattern, r_rel, dst.mode, *pseudo,
                                      allow_paradoxical, units_per_word)) {
        ++replaced_insn_count;
        last_replaced_idx = j;
        if (survives_into_call) {
          input_inherited[j] = true;
        }
        if (eff_hr >= 0) {
          for (int w = 0; w < eff_nw; ++w) {
            if (InsnWritesOrClobbersRegOrEffHr((*insns)[j].pattern, reg_renumber, gp64, fp64,
                                               /*target_regno=*/-1, eff_hr + w)) {
              consumer_writes_eff_hr = true;
            }
          }
        }
        if (!(*insns)[j].pattern.ContainsReg(r_rel)) {
          RemoveDeadOrUnusedNotesForReg(&(*insns)[j].reg_notes, r_rel);
        }
      }
      const RtlExpr& jpat = (*insns)[j].pattern;
      // Mirrors `reload1.c:3973-3981` (`reload_as_needed`): reload inheritance
      // (`reg_reloaded_contents[]`) survives across a `CALL_INSN` when all hard
      // register words of `eff_hr` are callee-saved (`!call_used_regs[r]`) and
      // the call does not reference `r_rel`, `eff_hr`, or `pseudo_base_regno`.
      if (!survives_into_call && IsCallPattern(jpat) && eff_hr >= 0 &&
          !InsnWritesOrClobbersRegOrEffHr(jpat, reg_renumber, gp64, fp64, r_rel, eff_hr) &&
          !InsnWritesOrClobbersRegOrEffHr(jpat, reg_renumber, gp64, fp64, pseudo_base_regno,
                                          /*target_eff_hr=*/-1) &&
          !jpat.ContainsReg(r_rel)) {
        bool all_callee_saved = true;
        for (int w = 0; w < eff_nw; ++w) {
          const int h = eff_hr + w;
          const bool is_cs_gpr = (h >= 16 && h <= 23) || h == 30;
          const bool is_cs_fpr = (h >= 52 && h <= 63);
          if (!is_cs_gpr && !is_cs_fpr) {
            all_callee_saved = false;
            break;
          }
        }
        if (all_callee_saved) {
          bool used_in_fusage = false;
          for (const RtlExpr& fu : (*insns)[j].call_fusage) {
            if (fu.ContainsReg(r_rel)) {
              used_in_fusage = true;
              break;
            }
            for (int w = 0; w < eff_nw && !used_in_fusage; ++w) {
              if (fu.ContainsReg(eff_hr + w)) {
                used_in_fusage = true;
              }
            }
          }
          if (!used_in_fusage) {
            continue;
          }
        }
      }
      if (InsnWritesOrClobbersRegOrEffHr(jpat, reg_renumber, gp64, fp64, r_rel, eff_hr) ||
          InsnWritesOrClobbersRegOrEffHr(jpat, reg_renumber, gp64, fp64, pseudo_base_regno,
                                         /*target_eff_hr=*/-1) ||
          IsControlFlowBoundaryPattern(jpat)) {
        // Per `reload1.c:3965-3981` (`reload_as_needed`), input-reload register
        // inheritance (`reg_reloaded_contents[]`) survives across a trailing
        // conditional `JUMP_INSN` into a non-labeled fallthrough block.
        if (!IsConditionalJumpPattern(jpat) || j + 1 != insns->size() ||
            InsnWritesOrClobbersRegOrEffHr(jpat, reg_renumber, gp64, fp64, r_rel, eff_hr) ||
            InsnWritesOrClobbersRegOrEffHr(jpat, reg_renumber, gp64, fp64, pseudo_base_regno,
                                           /*target_eff_hr=*/-1)) {
          survived_to_block_end = false;
        }
        break;
      }
    }
    if (replaced_insn_count > 0 && !survives_into_call) {
      drop_input[i] = true;
      if (survived_to_block_end && fallthrough_out != nullptr && r_rel < kFirstPseudoRegister) {
        PushFallthroughInheritedReload(r_rel, dst.mode, eff_hr, *pseudo, gp64, fp64,
                                       fallthrough_out);
      }
      if (reversed_reload_regs != nullptr && eff_hr >= 0) {
        for (int w = 0; w < eff_nw; ++w) {
          reversed_reload_regs->insert(eff_hr + w);
        }
      }
      if (proven_spill_regs != nullptr && eff_hr >= 0 && !consumer_writes_eff_hr) {
        for (int w = 0; w < eff_nw; ++w) {
          proven_spill_regs->insert(eff_hr + w);
        }
      }
      if (folded_scratch_pseudos != nullptr && r_rel >= kFirstPseudoRegister) {
        folded_scratch_pseudos->insert(r_rel);
      }
      if (allow_pseudo_reload_reg && opt_level >= 1 && replaced_insn_count == 1 &&
          last_replaced_idx > i + 1) {
        TryHoistSingleConsumerToInputReload(i, last_replaced_idx, opt_level, frame_pointer_needed,
                                            gp64, fp64, min_offset, max_offset, reg_renumber,
                                            slot_to_pseudo, insns, &drop_input, &input_inherited);
      }
    }
  }

  std::vector<RtlPatternAndNotes> after_inputs;
  after_inputs.reserve(insns->size());
  if (input_inherited_reads != nullptr) {
    input_inherited_reads->clear();
    input_inherited_reads->reserve(insns->size());
  }
  if (dropped_input_kill_masks != nullptr) {
    dropped_input_kill_masks->clear();
    dropped_input_kill_masks->reserve(insns->size() + 1);
  }
  uint64_t pending_kill = 0;
  for (size_t i = 0; i < insns->size(); ++i) {
    if (drop_input[i]) {
      if (dropped_input_kill_masks != nullptr && (*insns)[i].pattern.op == RtlOp::kSet &&
          (*insns)[i].pattern.children.size() == 2 &&
          (*insns)[i].pattern.children[0].op == RtlOp::kReg &&
          !(*insns)[i].pattern.children[0].IsArgPointerReg()) {
        const RtlExpr& dst = (*insns)[i].pattern.children[0];
        const int eff_hr = EffectiveHardReg(dst.RegNo(), reg_renumber);
        if (eff_hr >= 0) {
          const int nw = std::max(1, MipsHardRegNregs(eff_hr, dst.mode, gp64, fp64));
          pending_kill |= HardRegSpanMask64FromCount(eff_hr, nw);
        }
      }
      continue;
    }
    if (dropped_input_kill_masks != nullptr) {
      dropped_input_kill_masks->push_back(pending_kill);
      pending_kill = 0;
    }
    after_inputs.push_back(std::move((*insns)[i]));
    if (input_inherited_reads != nullptr) {
      input_inherited_reads->push_back(input_inherited[i]);
    }
  }
  if (dropped_input_kill_masks != nullptr) {
    dropped_input_kill_masks->push_back(pending_kill);
  }
  return after_inputs;
}

// When `sched2` hoisted a `spill_regs`-scratch `def_insn`
// (`!rhs_mentions_eff_hr`) above an intervening instruction whose own
// spilled-pseudo reload was folded in Pass 1 (which would otherwise contend for
// `spill_regs` scratch `eff_hr` and break post-store reload inheritance),
// verifies whether `def_insn` can be dependency-free sunk back to `store_idx`.
// Never sinks `find_dummy_reload` (`rhs_mentions_eff_hr`) definitions.
bool CanSinkSpilledOutputDefToStore(const std::vector<RtlPatternAndNotes>& after_inputs,
                                    const std::vector<bool>& drop_output, size_t def_idx,
                                    size_t store_idx, bool allow_pseudo_reload_reg,
                                    bool rhs_mentions_eff_hr, int pre_store_inherited_reads,
                                    int post_store_inherited_reads, bool gp64, bool fp64,
                                    const absl::flat_hash_map<int, int>& reg_renumber) {
  if (!allow_pseudo_reload_reg || rhs_mentions_eff_hr || store_idx <= def_idx + 1 ||
      pre_store_inherited_reads != 0 || post_store_inherited_reads <= 0) {
    return false;
  }
  bool intervening_spilled_pseudo_ref = false;
  for (size_t k = def_idx + 1; k < store_idx && !intervening_spilled_pseudo_ref; ++k) {
    if (drop_output[k]) {
      continue;
    }
    after_inputs[k].pattern.Visit([&](const RtlExpr& n) {
      if (n.IsPseudoReg() && !reg_renumber.contains(n.RegNo())) {
        intervening_spilled_pseudo_ref = true;
      }
    });
  }
  if (!intervening_spilled_pseudo_ref) {
    return false;
  }

  std::vector<std::pair<int, RtlMachineMode>> rhs_regs;
  bool rhs_reads_mem = false;
  after_inputs[def_idx].pattern.children[1].Visit([&](const RtlExpr& n) {
    if (n.op == RtlOp::kMem) {
      rhs_reads_mem = true;
    } else if (n.op == RtlOp::kReg && !n.IsArgPointerReg()) {
      rhs_regs.emplace_back(n.RegNo(), n.mode);
    }
  });

  auto writes_mem = [](const RtlExpr& e) {
    return e.op == RtlOp::kSet && !e.children.empty() && e.children[0].op == RtlOp::kMem;
  };
  for (size_t k = def_idx + 1; k < store_idx; ++k) {
    if (drop_output[k]) {
      continue;
    }
    const RtlExpr& mid = after_inputs[k].pattern;
    if (IsCallPattern(mid) || IsControlFlowBoundaryPattern(mid)) {
      return false;
    }
    if (rhs_reads_mem) {
      if (writes_mem(mid)) {
        return false;
      }
      if (mid.op == RtlOp::kParallel) {
        for (const RtlExpr& ch : mid.children) {
          if (writes_mem(ch)) {
            return false;
          }
        }
      }
    }
    for (const auto& [rr, rmode] : rhs_regs) {
      const int rr_hr = EffectiveHardReg(rr, reg_renumber);
      const int rr_nw = (rr_hr >= 0) ? std::max(1, MipsHardRegNregs(rr_hr, rmode, gp64, fp64)) : 1;
      for (int w = 0; w < rr_nw; ++w) {
        if (InsnWritesOrClobbersRegOrEffHr(mid, reg_renumber, gp64, fp64, rr,
                                           rr_hr >= 0 ? rr_hr + w : -1)) {
          return false;
        }
      }
      if (rr < kFirstPseudoRegister) {
        for (const RtlRegNote& note : after_inputs[k].reg_notes) {
          if (note.kind == RtlMachineMode::kRegDead && note.datum.IsHardReg() &&
              note.datum.RegNo() == rr) {
            return false;
          }
        }
      }
    }
  }
  return true;
}

bool IsHardReloadRegDeadAfterStore(const std::vector<RtlPatternAndNotes>& insns,
                                   const std::vector<bool>& drop_output, size_t store_idx,
                                   int r_rel, bool gp64, bool fp64,
                                   const absl::flat_hash_map<int, int>& reg_renumber) {
  auto reg_overlaps_r_rel = [&](const RtlExpr& n) -> bool {
    if (n.op != RtlOp::kReg || n.IsArgPointerReg()) {
      return false;
    }
    if (n.RegNo() == r_rel) {
      return true;
    }
    const int eff = EffectiveHardReg(n.RegNo(), reg_renumber);
    if (eff < 0) {
      return false;
    }
    const int nw = std::max(1, MipsHardRegNregs(eff, n.mode, gp64, fp64));
    return r_rel >= eff && r_rel < eff + nw;
  };
  auto expr_overlaps_r_rel = [&](const RtlExpr& e) -> bool {
    bool hit = false;
    e.Visit([&](const RtlExpr& n) {
      if (!hit && reg_overlaps_r_rel(n)) {
        hit = true;
      }
    });
    return hit;
  };
  for (const RtlRegNote& note : insns[store_idx].reg_notes) {
    if (note.kind == RtlMachineMode::kRegDead && reg_overlaps_r_rel(note.datum)) {
      return true;
    }
  }
  for (size_t m = store_idx + 1; m < insns.size(); ++m) {
    if (drop_output[m]) {
      continue;
    }
    const RtlExpr& pat = insns[m].pattern;
    if (IsCallPattern(pat)) {
      if (expr_overlaps_r_rel(pat) ||
          std::any_of(insns[m].call_fusage.begin(), insns[m].call_fusage.end(),
                      [&](const RtlExpr& fu) { return expr_overlaps_r_rel(fu); })) {
        return false;
      }
      // Mirrors `config/mips/mips.h:1203-1225` (`CALL_USED_REGISTERS`): non-arg
      // call-clobbered temporaries die at a `CALL_INSN`.
      const bool is_non_arg_call_clobbered =
          (r_rel >= 2 && r_rel <= 3) || (r_rel >= 8 && r_rel <= 15) || r_rel == 24 || r_rel == 25 ||
          (r_rel >= 32 && r_rel <= 43) || (r_rel >= 48 && r_rel <= 51);
      return is_non_arg_call_clobbered;
    }
    if (IsControlFlowBoundaryPattern(pat)) {
      return false;
    }
    bool reads_r_rel = false;
    auto check_elem = [&](const RtlExpr& e) {
      if (e.op == RtlOp::kClobber) return;
      if (e.op == RtlOp::kSet && e.children.size() >= 2) {
        if (e.children[0].op != RtlOp::kReg) {
          if (expr_overlaps_r_rel(e.children[0])) reads_r_rel = true;
        }
        for (size_t c = 1; c < e.children.size(); ++c) {
          if (expr_overlaps_r_rel(e.children[c])) reads_r_rel = true;
        }
        return;
      }
      if (expr_overlaps_r_rel(e)) reads_r_rel = true;
    };
    if (pat.op == RtlOp::kParallel) {
      for (const RtlExpr& ch : pat.children) check_elem(ch);
    } else {
      check_elem(pat);
    }
    if (reads_r_rel) {
      return false;
    }
    if (InsnWritesOrClobbersRegOrEffHr(pat, reg_renumber, gp64, fp64, r_rel, r_rel)) {
      return true;
    }
  }
  return false;
}

// Mirrors `reload1.c:6890-6925` (`delete_output_reload`) vs `reload.c:1713-1719`
// (`find_dummy_reload`): when a spilled pseudo `p` is computed by a single-block
// producer `k_root` (e.g. `lshiftrt:DI`) and immediately read-modify-written by
// `def_idx` (`p = op(p, y)`) using the same reload register `r_rel`, `reload`
// deletes `k_root`'s intermediate spill store (`reload_out[j] == reload_in[j]`)
// without attaching `REG_DEAD r_rel` to `def_idx` (unlike `find_dummy_reload`,
// which requires `REG_DEAD` on `real_in`). Walk backward across unrelated
// non-call/non-boundary insns to fold the deleted-output-reload chain into `p`.
bool TryFoldDeletedOutputReloadChain(size_t def_idx, int opt_level, int r_rel, int eff_hr,
                                     int rel_nw, int pseudo_base_regno, RtlMachineMode store_mode,
                                     bool frame_pointer_needed, bool gp64, bool fp64,
                                     int64_t min_offset, int64_t max_offset, const RtlExpr& pseudo,
                                     const absl::flat_hash_map<int, int>& reg_renumber,
                                     const absl::flat_hash_map<int64_t, RtlExpr>& slot_to_pseudo,
                                     const std::vector<uint64_t>& dropped_input_kill_masks,
                                     const std::vector<bool>& drop_output, RtlExpr* def_set,
                                     std::vector<RtlPatternAndNotes>* after_inputs_ptr,
                                     std::vector<int>* output_reload_regno_ptr,
                                     std::vector<uint64_t>* output_reload_write_masks_ptr) {
  if (opt_level <= 0 || r_rel >= kFirstPseudoRegister || eff_hr < 0 || eff_hr >= 64 ||
      !pseudo.IsPseudoReg() || pseudo.mode != store_mode || def_set == nullptr ||
      after_inputs_ptr == nullptr) {
    return false;
  }
  auto& after_inputs = *after_inputs_ptr;
  const uint64_t eff_mask = HardRegSpanMask64FromCount(eff_hr, rel_nw);
  auto overlaps_eff = [&](int regno, RtlMachineMode mode) -> bool {
    const int hr = EffectiveHardReg(regno, reg_renumber);
    if (hr < 0) return false;
    const int nw = std::max(1, MipsHardRegNregs(hr, mode, gp64, fp64));
    return hr < eff_hr + rel_nw && eff_hr < hr + nw;
  };
  auto expr_overlaps_eff = [&](const RtlExpr& expr) -> bool {
    bool hit = false;
    expr.Visit([&](const RtlExpr& n) {
      if (!hit && n.op == RtlOp::kReg && !n.IsArgPointerReg() && overlaps_eff(n.RegNo(), n.mode)) {
        hit = true;
      }
    });
    return hit;
  };
  auto rhs_only_exact_rel = [&](const RtlExpr& rhs) -> bool {
    bool saw_exact = false, bad_overlap = false;
    rhs.Visit([&](const RtlExpr& n) {
      if (n.op == RtlOp::kReg && !n.IsArgPointerReg() && overlaps_eff(n.RegNo(), n.mode)) {
        if (n.IsHardReg() && n.RegNo() == r_rel && n.mode == store_mode && !n.flags.Any()) {
          saw_exact = true;
        } else {
          bad_overlap = true;
        }
      }
    });
    return saw_exact && !bad_overlap;
  };
  auto has_disqualifying_notes = [&](const RtlPatternAndNotes& pn, bool forbid_dead_eff) -> bool {
    for (const RtlRegNote& note : pn.reg_notes) {
      if (note.kind == RtlMachineMode::kRegEquiv || note.kind == RtlMachineMode::kRegLibcall ||
          note.kind == RtlMachineMode::kRegRetval ||
          ((note.kind == RtlMachineMode::kRegUnused || note.kind == RtlMachineMode::kRegEqual) &&
           expr_overlaps_eff(note.datum)) ||
          (forbid_dead_eff && note.kind == RtlMachineMode::kRegDead &&
           expr_overlaps_eff(note.datum))) {
        return true;
      }
    }
    return false;
  };
  auto extract_exact_set_to_rel = [&](RtlExpr* pat) -> RtlExpr* {
    auto is_exact_dst = [&](const RtlExpr& d) {
      return d.IsHardReg() && d.RegNo() == r_rel && d.mode == store_mode && !d.flags.Any();
    };
    if (pat->op == RtlOp::kSet && pat->children.size() == 2 && is_exact_dst(pat->children[0])) {
      return pat;
    }
    if (pat->op != RtlOp::kParallel) return nullptr;
    RtlExpr* found = nullptr;
    for (RtlExpr& ch : pat->children) {
      if (ch.op == RtlOp::kSet && ch.children.size() == 2 && is_exact_dst(ch.children[0])) {
        if (found != nullptr) return nullptr;
        found = &ch;
      } else if (ch.op != RtlOp::kClobber || expr_overlaps_eff(ch)) {
        return nullptr;
      }
    }
    return found;
  };

  if (extract_exact_set_to_rel(&after_inputs[def_idx].pattern) != def_set ||
      has_disqualifying_notes(after_inputs[def_idx], /*forbid_dead_eff=*/true) ||
      !rhs_only_exact_rel(def_set->children[1])) {
    return false;
  }
  bool def_uses_rel_in_mem = false;
  def_set->children[1].Visit([&](const RtlExpr& n) {
    if (n.op == RtlOp::kMem && expr_overlaps_eff(n)) def_uses_rel_in_mem = true;
  });
  auto mentions_pseudo_or_slot = [&](const RtlExpr& pat) -> bool {
    bool hit = false;
    pat.Visit([&](const RtlExpr& n) {
      if (hit) return;
      if (n.IsPseudoReg() && n.RegNo() == pseudo_base_regno) {
        hit = true;
      } else if (n.op == RtlOp::kMem) {
        const std::optional<RtlExpr> sp = MatchSpilledSlotPseudo(
            n, frame_pointer_needed, gp64, min_offset, max_offset, slot_to_pseudo);
        if (sp.has_value() && ((sp->op == RtlOp::kSubreg && !sp->children.empty())
                                   ? sp->children[0].RegNo()
                                   : sp->RegNo()) == pseudo_base_regno) {
          hit = true;
        }
      }
    });
    return hit;
  };
  // Reject RHS forms that `reload1.c:6688-6879` (`gen_reload`, `PLUS` handling
  // at `6715-6775`) can emit for an unrelated `RELOAD_FOR_INPUT` sharing
  // `r_rel` with `RELOAD_FOR_OUTPUT`.
  auto is_possible_input_reload_rhs = [&](const RtlExpr& rhs) -> bool {
    if (rhs.op == RtlOp::kConstInt || rhs.op == RtlOp::kConstDouble ||
        rhs.op == RtlOp::kSymbolRef || rhs.op == RtlOp::kConst || rhs.op == RtlOp::kLabelRef ||
        rhs.op == RtlOp::kMem || rhs.op == RtlOp::kReg || rhs.op == RtlOp::kSubreg) {
      return true;
    }
    if (rhs.op != RtlOp::kPlus) return false;
    if (def_uses_rel_in_mem) return true;
    return std::any_of(rhs.children.begin(), rhs.children.end(), [](const RtlExpr& ch) {
      return ch.IsHardReg() &&
             (ch.RegNo() == kStackPointerRegnum || ch.RegNo() == kFramePointerRegnum);
    });
  };

  std::vector<size_t> chain_idxs;
  std::vector<size_t> read_idxs;
  bool found_root = false;
  for (size_t idx = def_idx; idx > 0; --idx) {
    if (idx < dropped_input_kill_masks.size() && (dropped_input_kill_masks[idx] & eff_mask) != 0) {
      return false;
    }
    const size_t k = idx - 1;
    const bool k_out_mask_hit = output_reload_write_masks_ptr != nullptr &&
                                k < output_reload_write_masks_ptr->size() &&
                                ((*output_reload_write_masks_ptr)[k] & eff_mask) != 0;
    if (drop_output[k]) {
      if (k_out_mask_hit) return false;
      continue;
    }
    const RtlPatternAndNotes& k_pn = after_inputs[k];
    if (IsCallPattern(k_pn.pattern) || IsControlFlowBoundaryPattern(k_pn.pattern) ||
        mentions_pseudo_or_slot(k_pn.pattern) || k_out_mask_hit) {
      return false;
    }
    if (!expr_overlaps_eff(k_pn.pattern)) continue;
    if (output_reload_regno_ptr != nullptr && k < output_reload_regno_ptr->size() &&
        (*output_reload_regno_ptr)[k] >= 0) {
      return false;
    }
    RtlExpr* k_set = extract_exact_set_to_rel(&after_inputs[k].pattern);
    if (k_set == nullptr) {
      // Mirrors `reload1.c:6890-6925` (`delete_output_reload`) +
      // `reload1.c:5534-5560` (`choose_reload_regs` inheritance): intermediate
      // non-writing instructions between `k_root` and `def_idx` can inherit
      // `r_rel` as a pure read operand of the spilled pseudo `p` (without
      // carrying `REG_DEAD r_rel`, since `def_idx` still reads `p`).
      bool writes_eff = false;
      for (int h = eff_hr; h < eff_hr + rel_nw; ++h) {
        if (InsnWritesOrClobbersRegOrEffHr(k_pn.pattern, reg_renumber, gp64, fp64, r_rel, h)) {
          writes_eff = true;
          break;
        }
      }
      const bool has_note_mentioning_eff =
          std::any_of(k_pn.reg_notes.begin(), k_pn.reg_notes.end(),
                      [&](const RtlRegNote& note) { return expr_overlaps_eff(note.datum); });
      if (writes_eff || k_pn.pattern.op == RtlOp::kUse || has_note_mentioning_eff ||
          has_disqualifying_notes(k_pn, /*forbid_dead_eff=*/true) ||
          !rhs_only_exact_rel(k_pn.pattern)) {
        return false;
      }
      read_idxs.push_back(k);
      continue;
    }
    const bool k_rhs_mentions_eff = expr_overlaps_eff(k_set->children[1]);
    if (has_disqualifying_notes(k_pn, /*forbid_dead_eff=*/k_rhs_mentions_eff)) return false;
    if (!k_rhs_mentions_eff) {
      if (is_possible_input_reload_rhs(k_set->children[1])) return false;
      chain_idxs.push_back(k);
      found_root = true;
      break;
    }
    if (!rhs_only_exact_rel(k_set->children[1])) return false;
    chain_idxs.push_back(k);
  }
  if (!found_root || chain_idxs.empty()) return false;

  ReplaceRegInExpr(&def_set->children[1], r_rel, store_mode, pseudo);
  for (size_t k : read_idxs) {
    ReplaceRegInExpr(&after_inputs[k].pattern, r_rel, store_mode, pseudo);
  }
  for (size_t ci = 0; ci < chain_idxs.size(); ++ci) {
    const size_t k = chain_idxs[ci];
    RtlExpr* k_set = extract_exact_set_to_rel(&after_inputs[k].pattern);
    if (ci + 1 < chain_idxs.size()) {
      ReplaceRegInExpr(&k_set->children[1], r_rel, store_mode, pseudo);
    }
    k_set->children[0] = pseudo;
    if (output_reload_regno_ptr != nullptr && k < output_reload_regno_ptr->size()) {
      (*output_reload_regno_ptr)[k] = r_rel;
    }
    if (output_reload_write_masks_ptr != nullptr && k < output_reload_write_masks_ptr->size()) {
      (*output_reload_write_masks_ptr)[k] |= eff_mask;
    }
  }
  return true;
}

void CommitFoldedSpilledPseudoOutputReload(
    size_t def_idx, size_t store_idx, int opt_level, int r_rel, int eff_hr, int pseudo_base_regno,
    RtlMachineMode store_mode, RtlMachineMode def_outer_mode, bool frame_pointer_needed,
    bool is_parallel, bool is_clobber_child, bool def_was_subreg, bool collapsed_paradoxical,
    bool allow_pseudo_reload_reg, bool allow_paradoxical_read, bool gp64, bool fp64,
    int64_t min_offset, int64_t max_offset, int units_per_word, int pre_store_inherited_reads,
    int post_store_inherited_reads, const std::vector<size_t>& set_child_indices,
    const RtlExpr& pseudo, const absl::flat_hash_map<int, int>& reg_renumber,
    const absl::flat_hash_map<int64_t, RtlExpr>& slot_to_pseudo,
    const std::vector<uint64_t>& dropped_input_kill_masks, RtlExpr* def_set,
    absl::flat_hash_map<int, int>* remaining_pseudo_uses,
    std::vector<RtlPatternAndNotes>* after_inputs_ptr, std::vector<bool>* drop_output_ptr,
    std::vector<bool>* rewritten_inherited_read_ptr, std::vector<int>* output_reload_regno_ptr,
    std::vector<uint64_t>* output_reload_write_masks_ptr,
    absl::flat_hash_set<int>* reversed_reload_regs, absl::flat_hash_set<int>* proven_spill_regs,
    absl::flat_hash_set<int>* folded_scratch_pseudos, absl::flat_hash_set<int>* target_note_pseudos,
    std::vector<FallthroughInheritedReload>* fallthrough_out) {
  std::vector<RtlPatternAndNotes>& after_inputs = *after_inputs_ptr;
  std::vector<bool>& drop_output = *drop_output_ptr;
  std::vector<bool>& rewritten_inherited_read = *rewritten_inherited_read_ptr;
  std::vector<int>& output_reload_regno = *output_reload_regno_ptr;
  RtlPatternAndNotes& def_insn = after_inputs[def_idx];

  if (r_rel >= kFirstPseudoRegister) {
    (*remaining_pseudo_uses)[r_rel] =
        std::max(0, (*remaining_pseudo_uses)[r_rel] -
                        (1 + pre_store_inherited_reads + post_store_inherited_reads));
  }
  bool rhs_mentions_eff_hr = false;
  std::vector<int> rhs_eff_regnos;
  const int rel_nw =
      (eff_hr >= 0) ? std::max(1, MipsHardRegNregs(eff_hr, def_outer_mode, gp64, fp64)) : 1;
  if (eff_hr >= 0) {
    auto scan_rhs_eff_hr = [&](const RtlExpr& rhs_expr) {
      rhs_expr.Visit([&](const RtlExpr& n) {
        if (n.op == RtlOp::kReg && !n.IsArgPointerReg()) {
          const int nhr = EffectiveHardReg(n.RegNo(), reg_renumber);
          if (nhr >= 0) {
            const int nnw = std::max(1, MipsHardRegNregs(nhr, n.mode, gp64, fp64));
            if (nhr < eff_hr + rel_nw && eff_hr < nhr + nnw) {
              rhs_mentions_eff_hr = true;
              rhs_eff_regnos.push_back(n.RegNo());
            }
          }
        }
      });
    };
    if (is_parallel) {
      for (size_t c : set_child_indices) {
        if (def_insn.pattern.children[c].op == RtlOp::kSet &&
            def_insn.pattern.children[c].children.size() == 2) {
          scan_rhs_eff_hr(def_insn.pattern.children[c].children[1]);
        }
      }
    } else if (!is_clobber_child) {
      scan_rhs_eff_hr(def_set->children[1]);
    }
  }
  if (rhs_mentions_eff_hr && !is_clobber_child && !def_was_subreg && !collapsed_paradoxical &&
      TryFoldDeletedOutputReloadChain(
          def_idx, opt_level, r_rel, eff_hr, rel_nw, pseudo_base_regno, store_mode,
          frame_pointer_needed, gp64, fp64, min_offset, max_offset, pseudo, reg_renumber,
          slot_to_pseudo, dropped_input_kill_masks, drop_output, def_set, after_inputs_ptr,
          output_reload_regno_ptr, output_reload_write_masks_ptr)) {
    rhs_mentions_eff_hr = false;
  }
  if (rhs_mentions_eff_hr && target_note_pseudos != nullptr) {
    for (int r : rhs_eff_regnos) {
      target_note_pseudos->insert(r);
    }
  }
  if (def_was_subreg) {
    def_set->children[0].children[0] = pseudo;
  } else if (collapsed_paradoxical) {
    def_set->children[0] = RtlExpr::MakeSubreg(def_outer_mode, pseudo, /*word_num=*/0);
  } else {
    def_set->children[0] = pseudo;
  }
  if (def_insn.pattern.ContainsReg(r_rel)) {
    def_insn.reg_notes.erase(std::remove_if(def_insn.reg_notes.begin(), def_insn.reg_notes.end(),
                                            [&](const RtlRegNote& n) {
                                              return n.kind == RtlMachineMode::kRegUnused &&
                                                     n.datum.op == RtlOp::kReg &&
                                                     !n.datum.IsArgPointerReg() &&
                                                     n.datum.RegNo() == r_rel;
                                            }),
                             def_insn.reg_notes.end());
  } else {
    RemoveDeadOrUnusedNotesForReg(&def_insn.reg_notes, r_rel);
  }
  if (reversed_reload_regs != nullptr && eff_hr >= 0) {
    for (int w = 0; w < rel_nw; ++w) {
      reversed_reload_regs->insert(eff_hr + w);
    }
  }
  if (proven_spill_regs != nullptr && eff_hr >= 0 && !rhs_mentions_eff_hr) {
    for (int w = 0; w < rel_nw; ++w) {
      proven_spill_regs->insert(eff_hr + w);
    }
  }
  if (folded_scratch_pseudos != nullptr && r_rel >= kFirstPseudoRegister) {
    folded_scratch_pseudos->insert(r_rel);
  }

  for (size_t k = def_idx + 1; k < store_idx; ++k) {
    if (!drop_output[k] &&
        ReplaceSpilledReadInPattern(&after_inputs[k].pattern, r_rel, store_mode, pseudo,
                                    allow_paradoxical_read, units_per_word)) {
      rewritten_inherited_read[k] = true;
      if (!after_inputs[k].pattern.ContainsReg(r_rel)) {
        RemoveDeadOrUnusedNotesForReg(&after_inputs[k].reg_notes, r_rel);
      }
    }
  }
  const uint64_t eff_mask = (eff_hr >= 0) ? HardRegSpanMask64FromCount(eff_hr, rel_nw) : 0;
  bool survived_to_block_end =
      !collapsed_paradoxical && !def_was_subreg && pseudo.op != RtlOp::kSubreg;
  for (size_t m = store_idx + 1;
       m < after_inputs.size() && (!collapsed_paradoxical || r_rel < kFirstPseudoRegister); ++m) {
    if (m < dropped_input_kill_masks.size() && (dropped_input_kill_masks[m] & eff_mask) != 0) {
      survived_to_block_end = false;
      break;
    }
    if (drop_output[m]) {
      if (output_reload_write_masks_ptr != nullptr && m < output_reload_write_masks_ptr->size() &&
          ((*output_reload_write_masks_ptr)[m] & eff_mask) != 0) {
        survived_to_block_end = false;
        break;
      }
      continue;
    }
    if (ReplaceSpilledReadInPattern(&after_inputs[m].pattern, r_rel, store_mode, pseudo,
                                    allow_paradoxical_read, units_per_word)) {
      rewritten_inherited_read[m] = true;
      if (!after_inputs[m].pattern.ContainsReg(r_rel)) {
        RemoveDeadOrUnusedNotesForReg(&after_inputs[m].reg_notes, r_rel);
      }
    }
    const RtlExpr& mpat = after_inputs[m].pattern;
    const bool m_kills_eff =
        InsnWritesOrClobbersRegOrEffHr(mpat, reg_renumber, gp64, fp64, r_rel, eff_hr) ||
        InsnWritesOrClobbersRegOrEffHr(mpat, reg_renumber, gp64, fp64, pseudo_base_regno,
                                       /*target_eff_hr=*/-1) ||
        (output_reload_write_masks_ptr != nullptr && m < output_reload_write_masks_ptr->size() &&
         ((*output_reload_write_masks_ptr)[m] & eff_mask) != 0);
    if (m_kills_eff || IsControlFlowBoundaryPattern(mpat)) {
      if (m_kills_eff || !IsConditionalJumpPattern(mpat) || m + 1 != after_inputs.size()) {
        survived_to_block_end = false;
      }
      break;
    }
  }
  if (survived_to_block_end && after_inputs.size() < dropped_input_kill_masks.size() &&
      (dropped_input_kill_masks[after_inputs.size()] & eff_mask) != 0) {
    survived_to_block_end = false;
  }
  if (survived_to_block_end && fallthrough_out != nullptr && r_rel < kFirstPseudoRegister) {
    PushFallthroughInheritedReload(r_rel, store_mode, eff_hr, pseudo, gp64, fp64, fallthrough_out);
  }

  if (!is_parallel && CanSinkSpilledOutputDefToStore(
                          after_inputs, drop_output, def_idx, store_idx, allow_pseudo_reload_reg,
                          rhs_mentions_eff_hr, pre_store_inherited_reads,
                          post_store_inherited_reads, gp64, fp64, reg_renumber)) {
    after_inputs[store_idx] = std::move(def_insn);
    output_reload_regno[store_idx] = r_rel;
    drop_output[def_idx] = true;
    if (output_reload_write_masks_ptr != nullptr) {
      (*output_reload_write_masks_ptr)[def_idx] |= eff_mask;
      (*output_reload_write_masks_ptr)[store_idx] |= eff_mask;
    }
  } else {
    output_reload_regno[def_idx] = r_rel;
    drop_output[store_idx] = true;
    if (output_reload_write_masks_ptr != nullptr) {
      (*output_reload_write_masks_ptr)[def_idx] |= eff_mask;
    }
  }
}

// Matches an output-reload store source `src` referencing `r_rel`: either a
// direct `(reg:M r_rel)` or a lowpart `(subreg:M (reg:W r_rel) 0)` emitted when
// an `alter_subreg`-collapsed paradoxical output reload was lifted into a
// word-sized scratch pseudo (`reload.c:916-972`, `reload1.c:6237-6315`).
bool MatchOutputReloadStoreSrc(const RtlExpr& src, int r_rel, int units_per_word,
                               RtlMachineMode* out_store_mode, bool* out_was_lowpart_subreg) {
  if (src.op == RtlOp::kReg && !src.IsArgPointerReg() && src.RegNo() == r_rel) {
    *out_store_mode = src.mode;
    *out_was_lowpart_subreg = false;
    return true;
  }
  if (src.op == RtlOp::kSubreg && src.int_val == 0 && src.children.size() == 1 &&
      src.children[0].op == RtlOp::kReg && !src.children[0].IsArgPointerReg() &&
      src.children[0].RegNo() == r_rel && IsScalarIntMode(src.mode) &&
      IsScalarIntMode(src.children[0].mode) &&
      MipsModeByteSize(src.mode) < MipsModeByteSize(src.children[0].mode) &&
      MipsModeByteSize(src.children[0].mode) <= units_per_word) {
    *out_store_mode = src.mode;
    *out_was_lowpart_subreg = true;
    return true;
  }
  return false;
}

// Pass 2 (`reload.c:922-972, 5189-5195`, `reload1.c:6237-6315`): fold output
// reloads `(set (reg:M r_rel) <rhs>)`, `(set (subreg:M1 (reg:M2 r_rel) 0)
// <rhs>)`, or `alter_subreg`-collapsed paradoxical `(set (reg:M1 r_rel) <rhs>)`
// followed by `(set slot_mem_k (reg:M2 r_rel))` or
// `(set slot_mem_k (subreg:M2 (reg:M1 r_rel) 0))` (with optional `REG_DEAD`),
// propagating `pseudo_k` to any reload-inherited reads.
void FoldSpilledPseudoOutputReloadsInBlock(
    size_t block_idx, int opt_level, bool frame_pointer_needed, bool gp64, bool fp64,
    bool allow_pseudo_reload_reg, int64_t min_offset, int64_t max_offset,
    const absl::flat_hash_map<int, int>& reg_renumber,
    const absl::flat_hash_map<int, PseudoUseSummary>& summaries,
    const absl::flat_hash_map<int64_t, RtlExpr>& slot_to_pseudo,
    const std::vector<uint64_t>& dropped_input_kill_masks,
    std::vector<RtlPatternAndNotes>* after_inputs_ptr, std::vector<bool>* drop_output_ptr,
    std::vector<bool>* rewritten_inherited_read_ptr, std::vector<int>* output_reload_regno_ptr,
    std::vector<uint64_t>* output_reload_write_masks_ptr,
    absl::flat_hash_set<int>* reversed_reload_regs, absl::flat_hash_set<int>* proven_spill_regs,
    absl::flat_hash_set<int>* folded_scratch_pseudos, absl::flat_hash_set<int>* target_note_pseudos,
    std::vector<FallthroughInheritedReload>* fallthrough_out) {
  std::vector<RtlPatternAndNotes>& after_inputs = *after_inputs_ptr;
  std::vector<bool>& drop_output = *drop_output_ptr;
  std::vector<bool>& rewritten_inherited_read = *rewritten_inherited_read_ptr;
  std::vector<int>& output_reload_regno = *output_reload_regno_ptr;
  const int units_per_word = gp64 ? 8 : 4;

  auto is_single_block_multidef_scratch = [&](int regno) -> bool {
    if (regno < kFirstPseudoRegister || !reg_renumber.contains(regno)) {
      return false;
    }
    const auto it = summaries.find(regno);
    return it != summaries.end() && !it->second.multi_block && it->second.only_block == block_idx &&
           it->second.def_count >= 2 && !it->second.used_in_special_context;
  };
  auto is_eligible_reload_reg = [&](int regno) -> bool {
    if (regno >= 0 && regno < kFirstPseudoRegister) {
      return true;
    }
    return allow_pseudo_reload_reg &&
           (IsSingleBlockScratchPseudo(regno, block_idx, reg_renumber, summaries) ||
            is_single_block_multidef_scratch(regno));
  };
  auto count_reads_of_reg = [](const RtlExpr& pat, int regno) -> int {
    int reads = 0;
    auto check_elem = [&](const RtlExpr& elem) {
      if (elem.op == RtlOp::kClobber) {
        return;
      }
      if (elem.op == RtlOp::kSet && elem.children.size() >= 2) {
        const RtlExpr& dst = elem.children[0];
        const bool direct_dst =
            (dst.op == RtlOp::kReg && !dst.IsArgPointerReg() && dst.RegNo() == regno) ||
            (dst.op == RtlOp::kSubreg && dst.children.size() == 1 &&
             dst.children[0].op == RtlOp::kReg && !dst.children[0].IsArgPointerReg() &&
             dst.children[0].RegNo() == regno);
        if (!direct_dst) {
          dst.Visit([&](const RtlExpr& n) {
            if (n.op == RtlOp::kReg && !n.IsArgPointerReg() && n.RegNo() == regno) {
              ++reads;
            }
          });
        }
        for (size_t k = 1; k < elem.children.size(); ++k) {
          elem.children[k].Visit([&](const RtlExpr& n) {
            if (n.op == RtlOp::kReg && !n.IsArgPointerReg() && n.RegNo() == regno) {
              ++reads;
            }
          });
        }
      } else {
        elem.Visit([&](const RtlExpr& n) {
          if (n.op == RtlOp::kReg && !n.IsArgPointerReg() && n.RegNo() == regno) {
            ++reads;
          }
        });
      }
    };
    if (pat.op == RtlOp::kParallel) {
      for (const RtlExpr& ch : pat.children) {
        check_elem(ch);
      }
    } else {
      check_elem(pat);
    }
    return reads;
  };
  auto insn_fully_overwrites_pseudo = [](const RtlExpr& pat, int regno) -> bool {
    auto check = [&](const RtlExpr& e) {
      return (e.op == RtlOp::kSet || e.op == RtlOp::kClobber) && !e.children.empty() &&
             e.children[0].IsPseudoReg() && e.children[0].RegNo() == regno;
    };
    if (pat.op == RtlOp::kParallel) {
      return std::any_of(pat.children.begin(), pat.children.end(), check);
    }
    return check(pat);
  };

  absl::flat_hash_map<int, int> remaining_pseudo_uses;
  for (const RtlPatternAndNotes& insn : after_inputs) {
    auto count_reads = [&](const RtlExpr& elem) {
      if (elem.op == RtlOp::kSet && elem.children.size() >= 2) {
        const RtlExpr& dst = elem.children[0];
        const bool direct_pseudo_dst =
            dst.IsPseudoReg() ||
            (dst.op == RtlOp::kSubreg && dst.children.size() == 1 && dst.children[0].IsPseudoReg());
        if (!direct_pseudo_dst) {
          dst.Visit([&](const RtlExpr& n) {
            if (n.IsPseudoReg()) ++remaining_pseudo_uses[n.RegNo()];
          });
        }
        for (size_t k = 1; k < elem.children.size(); ++k) {
          elem.children[k].Visit([&](const RtlExpr& n) {
            if (n.IsPseudoReg()) ++remaining_pseudo_uses[n.RegNo()];
          });
        }
      } else {
        elem.Visit([&](const RtlExpr& n) {
          if (n.IsPseudoReg()) ++remaining_pseudo_uses[n.RegNo()];
        });
      }
    };
    if (insn.pattern.op == RtlOp::kParallel) {
      for (const RtlExpr& elem : insn.pattern.children) {
        count_reads(elem);
      }
    } else {
      count_reads(insn.pattern);
    }
  }

  for (size_t i = 0; i + 1 < after_inputs.size(); ++i) {
    if (drop_output[i]) {
      continue;
    }
    RtlPatternAndNotes& def_insn = after_inputs[i];
    if (IsCallPattern(def_insn.pattern)) {
      continue;
    }
    const bool is_parallel = (def_insn.pattern.op == RtlOp::kParallel);
    const bool is_match_scratch_par = is_parallel && IsMipsMatchScratchParallel(def_insn.pattern);
    std::vector<size_t> set_child_indices;
    if (def_insn.pattern.op == RtlOp::kSet && def_insn.pattern.children.size() == 2) {
      set_child_indices.push_back(0);
    } else if (is_parallel && !def_insn.pattern.children.empty()) {
      for (size_t c = 0; c < def_insn.pattern.children.size(); ++c) {
        const RtlExpr& ch = def_insn.pattern.children[c];
        if ((ch.op == RtlOp::kSet && ch.children.size() == 2) ||
            (!is_match_scratch_par && ch.op == RtlOp::kClobber && ch.children.size() == 1 &&
             ch.children[0].op == RtlOp::kReg && !ch.children[0].IsArgPointerReg())) {
          set_child_indices.push_back(c);
        }
      }
    }
    if (set_child_indices.empty()) {
      continue;
    }

    for (size_t set_idx : set_child_indices) {
      if (drop_output[i]) {
        break;
      }
      RtlExpr* def_set = is_parallel ? &def_insn.pattern.children[set_idx] : &def_insn.pattern;
      const bool is_clobber_child = (def_set->op == RtlOp::kClobber);
      const RtlExpr& def_dst = def_set->children[0];
      int r_rel = -1;
      RtlMachineMode def_outer_mode = RtlMachineMode::kNone;
      RtlMachineMode def_inner_mode = RtlMachineMode::kNone;
      bool def_was_subreg = false;
      auto is_eligible_for_def = [&](int regno) -> bool {
        if (!is_clobber_child) {
          return is_eligible_reload_reg(regno);
        }
        if (regno >= 0 && regno < kFirstPseudoRegister) {
          return true;
        }
        if (!allow_pseudo_reload_reg || !reg_renumber.contains(regno)) {
          return false;
        }
        const auto it = summaries.find(regno);
        return it != summaries.end() && !it->second.multi_block &&
               it->second.only_block == block_idx && it->second.def_count == 1 &&
               it->second.use_count == 1;
      };
      if (def_dst.op == RtlOp::kReg && !def_dst.IsArgPointerReg() &&
          is_eligible_for_def(def_dst.RegNo())) {
        r_rel = def_dst.RegNo();
        def_outer_mode = def_dst.mode;
        def_inner_mode = def_dst.mode;
      } else if (!is_clobber_child && def_dst.op == RtlOp::kSubreg && def_dst.int_val == 0 &&
                 def_dst.children.size() == 1 && def_dst.children[0].op == RtlOp::kReg &&
                 !def_dst.children[0].IsArgPointerReg() &&
                 is_eligible_reload_reg(def_dst.children[0].RegNo()) &&
                 IsScalarIntMode(def_dst.mode) && IsScalarIntMode(def_dst.children[0].mode) &&
                 def_dst.mode != def_dst.children[0].mode &&
                 MipsModeByteSize(def_dst.mode) <= units_per_word &&
                 MipsModeByteSize(def_dst.children[0].mode) <= units_per_word) {
        r_rel = def_dst.children[0].RegNo();
        def_outer_mode = def_dst.mode;
        def_inner_mode = def_dst.children[0].mode;
        def_was_subreg = true;
      } else {
        continue;
      }
      const int eff_hr = EffectiveHardReg(r_rel, reg_renumber);
      const int def_rel_nw =
          (eff_hr >= 0) ? std::max(1, MipsHardRegNregs(eff_hr, def_outer_mode, gp64, fp64)) : 1;
      const uint64_t eff_mask = (eff_hr >= 0) ? HardRegSpanMask64FromCount(eff_hr, def_rel_nw) : 0;

      if (is_parallel) {
        bool par_conflict = false;
        for (size_t c = 0; c < def_insn.pattern.children.size(); ++c) {
          if (c == set_idx) {
            continue;
          }
          const RtlExpr& other = def_insn.pattern.children[c];
          if (other.op == RtlOp::kClobber && other.ContainsReg(r_rel)) {
            par_conflict = true;
            break;
          }
          if (other.op == RtlOp::kSet && !other.children.empty() &&
              other.children[0].ContainsReg(r_rel)) {
            par_conflict = true;
            break;
          }
        }
        if (par_conflict) {
          continue;
        }
      }

      // Do not fold a plain register-to-register copy `(set r_rel r_src)` if
      // `r_src` could store directly to `slot_mem` without a reload.
      if (!is_parallel && !def_was_subreg && r_rel >= kFirstPseudoRegister &&
          def_set->children[1].op == RtlOp::kReg && !def_set->children[1].IsArgPointerReg()) {
        const int src_hr = EffectiveHardReg(def_set->children[1].RegNo(), reg_renumber);
        if (CanDirectMoveBetweenMemAndHardReg(src_hr, def_inner_mode) &&
            (remaining_pseudo_uses[r_rel] == 1 || is_single_block_multidef_scratch(r_rel))) {
          continue;
        }
      }

      // Per `reload1.c:6237-6315`, a multi-`SET` `PARALLEL` (e.g., `divmodsi4`
      // with two spilled outputs) emits one consecutive output-reload store per
      // spilled `SET` immediately after `def_insn`.
      const size_t max_store_idx =
          allow_pseudo_reload_reg ? (after_inputs.size() - 1)
                                  : std::min(after_inputs.size() - 1, i + set_child_indices.size());
      for (size_t store_idx = i + 1; store_idx <= max_store_idx; ++store_idx) {
        if (store_idx < dropped_input_kill_masks.size() &&
            (dropped_input_kill_masks[store_idx] & eff_mask) != 0) {
          break;
        }
        if (drop_output[store_idx]) {
          continue;
        }
        const RtlPatternAndNotes& store_insn = after_inputs[store_idx];
        RtlMachineMode store_mode = RtlMachineMode::kNone;
        bool store_src_was_lowpart_subreg = false;
        if (store_insn.pattern.op == RtlOp::kSet && store_insn.pattern.children.size() == 2 &&
            MatchOutputReloadStoreSrc(store_insn.pattern.children[1], r_rel, units_per_word,
                                      &store_mode, &store_src_was_lowpart_subreg) &&
            InsnHasOnlyOptionalDeadNoteOn(store_insn, r_rel)) {
          const bool exact_or_explicit_subreg =
              !store_src_was_lowpart_subreg && (store_mode == def_inner_mode);
          const bool pseudo_paradoxical_ok =
              (r_rel >= kFirstPseudoRegister) && allow_pseudo_reload_reg && opt_level > 0 &&
              !is_single_block_multidef_scratch(r_rel) && def_set->children[1].op != RtlOp::kMem &&
              def_set->children[1].op != RtlOp::kConstInt &&
              def_set->children[1].op != RtlOp::kConstDouble &&
              !IsCallPattern(def_set->children[1]);
          const bool collapsed_paradoxical =
              !is_clobber_child && !def_was_subreg &&
              (r_rel < kFirstPseudoRegister || pseudo_paradoxical_ok) &&
              IsScalarIntMode(def_inner_mode) && IsScalarIntMode(store_mode) &&
              MipsModeByteSize(def_inner_mode) > MipsModeByteSize(store_mode) &&
              MipsModeByteSize(def_inner_mode) <= units_per_word &&
              def_set->children[1].op != RtlOp::kReg;
          std::optional<RtlExpr> pseudo =
              (exact_or_explicit_subreg || collapsed_paradoxical)
                  ? MatchSpilledSlotPseudo(store_insn.pattern.children[0], frame_pointer_needed,
                                           gp64, min_offset, max_offset, slot_to_pseudo)
                  : std::nullopt;
          if (pseudo.has_value() && pseudo->mode == store_mode &&
              (pseudo->op != RtlOp::kSubreg || (!def_was_subreg && !collapsed_paradoxical))) {
            const int pseudo_base_regno = SpilledExprBaseRegNo(*pseudo);
            const bool allow_paradoxical_read = (r_rel < kFirstPseudoRegister);
            bool pre_store_conflict = false;
            int pre_store_inherited_reads = 0;
            for (size_t k = i + 1; k < store_idx; ++k) {
              if (drop_output[k]) {
                continue;
              }
              if (InsnWritesOrClobbersRegOrEffHr(after_inputs[k].pattern, reg_renumber, gp64, fp64,
                                                 pseudo_base_regno, /*target_eff_hr=*/-1)) {
                pre_store_conflict = true;
                break;
              }
              bool accesses_same_slot = false;
              after_inputs[k].pattern.Visit([&](const RtlExpr& n) {
                std::optional<RtlExpr> sp = MatchSpilledSlotPseudo(
                    n, frame_pointer_needed, gp64, min_offset, max_offset, slot_to_pseudo);
                if (sp.has_value() && SpilledExprBaseRegNo(*sp) == pseudo_base_regno) {
                  accesses_same_slot = true;
                }
              });
              if (accesses_same_slot) {
                pre_store_conflict = true;
                break;
              }
              int before_hits = 0;
              after_inputs[k].pattern.Visit([&](const RtlExpr& n) {
                if (n.op == RtlOp::kReg && !n.IsArgPointerReg() && n.RegNo() == r_rel) {
                  ++before_hits;
                }
              });
              if (before_hits > 0) {
                RtlExpr probe = after_inputs[k].pattern;
                int after_hits = before_hits;
                if (ReplaceSpilledReadInPattern(&probe, r_rel, store_mode, *pseudo,
                                                allow_paradoxical_read, units_per_word)) {
                  after_hits = 0;
                  probe.Visit([&](const RtlExpr& n) {
                    if (n.op == RtlOp::kReg && !n.IsArgPointerReg() && n.RegNo() == r_rel) {
                      ++after_hits;
                    }
                  });
                }
                if (after_hits != 0) {
                  pre_store_conflict = true;
                  break;
                }
                pre_store_inherited_reads += before_hits;
              }
            }

            if (!pre_store_conflict && collapsed_paradoxical && pre_store_inherited_reads > 0) {
              pre_store_conflict = true;
            }

            if (!pre_store_conflict) {
              const bool is_multidef_pseudo =
                  (r_rel >= kFirstPseudoRegister) && is_single_block_multidef_scratch(r_rel);
              const bool scan_paradoxical_hard_inh =
                  collapsed_paradoxical && (r_rel < kFirstPseudoRegister);
              int post_store_inherited_reads = 0;
              bool multidef_unreplaced_read = false;
              bool paradoxical_inh_ok = true;
              size_t last_paradoxical_inh_m = store_idx;
              size_t multidef_stop_idx = after_inputs.size();
              bool multidef_stopped_at_overwrite = false;
              for (size_t m = store_idx + 1;
                   m < after_inputs.size() && (!collapsed_paradoxical || scan_paradoxical_hard_inh);
                   ++m) {
                if (m < dropped_input_kill_masks.size() &&
                    (dropped_input_kill_masks[m] & eff_mask) != 0) {
                  multidef_stop_idx = m - 1;
                  break;
                }
                if (drop_output[m]) {
                  if (output_reload_write_masks_ptr != nullptr &&
                      m < output_reload_write_masks_ptr->size() &&
                      ((*output_reload_write_masks_ptr)[m] & eff_mask) != 0) {
                    multidef_stop_idx = m;
                    break;
                  }
                  continue;
                }
                RtlExpr probe = after_inputs[m].pattern;
                int before_hits = 0;
                probe.Visit([&](const RtlExpr& n) {
                  if (n.op == RtlOp::kReg && !n.IsArgPointerReg() && n.RegNo() == r_rel) {
                    ++before_hits;
                  }
                });
                if (before_hits > 0 &&
                    ReplaceSpilledReadInPattern(&probe, r_rel, store_mode, *pseudo,
                                                allow_paradoxical_read, units_per_word)) {
                  int after_hits = 0;
                  probe.Visit([&](const RtlExpr& n) {
                    if (n.op == RtlOp::kReg && !n.IsArgPointerReg() && n.RegNo() == r_rel) {
                      ++after_hits;
                    }
                  });
                  post_store_inherited_reads += (before_hits - after_hits);
                  if (scan_paradoxical_hard_inh && before_hits > after_hits) {
                    const bool has_hard_dead =
                        std::any_of(after_inputs[m].reg_notes.begin(),
                                    after_inputs[m].reg_notes.end(), [&](const RtlRegNote& n) {
                                      return n.kind == RtlMachineMode::kRegDead &&
                                             n.datum.IsHardReg() && n.datum.RegNo() == r_rel;
                                    });
                    if (has_hard_dead) {
                      paradoxical_inh_ok = false;
                      break;
                    }
                    last_paradoxical_inh_m = m;
                  }
                }
                if (scan_paradoxical_hard_inh && count_reads_of_reg(probe, r_rel) > 0) {
                  paradoxical_inh_ok = false;
                  break;
                }
                if (is_multidef_pseudo && count_reads_of_reg(probe, r_rel) > 0) {
                  multidef_unreplaced_read = true;
                  break;
                }
                if (is_multidef_pseudo &&
                    insn_fully_overwrites_pseudo(after_inputs[m].pattern, r_rel)) {
                  multidef_stop_idx = m;
                  multidef_stopped_at_overwrite = true;
                  break;
                }
                if (InsnWritesOrClobbersRegOrEffHr(after_inputs[m].pattern, reg_renumber, gp64,
                                                   fp64, r_rel, eff_hr) ||
                    InsnWritesOrClobbersRegOrEffHr(after_inputs[m].pattern, reg_renumber, gp64,
                                                   fp64, pseudo_base_regno, /*target_eff_hr=*/-1) ||
                    IsControlFlowBoundaryPattern(after_inputs[m].pattern)) {
                  multidef_stop_idx = m;
                  break;
                }
              }
              if (scan_paradoxical_hard_inh &&
                  (!paradoxical_inh_ok ||
                   !IsHardReloadRegDeadAfterStore(after_inputs, drop_output, last_paradoxical_inh_m,
                                                  r_rel, gp64, fp64, reg_renumber))) {
                continue;
              }

              bool multidef_ok = false;
              if (is_multidef_pseudo && !multidef_unreplaced_read && !def_was_subreg &&
                  !collapsed_paradoxical) {
                multidef_ok = true;
                if (!multidef_stopped_at_overwrite && multidef_stop_idx < after_inputs.size()) {
                  for (size_t m2 = multidef_stop_idx + 1; m2 < after_inputs.size(); ++m2) {
                    if (drop_output[m2]) {
                      continue;
                    }
                    if (count_reads_of_reg(after_inputs[m2].pattern, r_rel) > 0) {
                      multidef_ok = false;
                      break;
                    }
                    if (insn_fully_overwrites_pseudo(after_inputs[m2].pattern, r_rel)) {
                      break;
                    }
                  }
                }
              }

              const bool count_ok =
                  (r_rel < kFirstPseudoRegister) ||
                  (is_multidef_pseudo
                       ? multidef_ok
                       : (1 + pre_store_inherited_reads + post_store_inherited_reads ==
                          remaining_pseudo_uses[r_rel]));
              if (count_ok) {
                CommitFoldedSpilledPseudoOutputReload(
                    i, store_idx, opt_level, r_rel, eff_hr, pseudo_base_regno, store_mode,
                    def_outer_mode, frame_pointer_needed, is_parallel, is_clobber_child,
                    def_was_subreg, collapsed_paradoxical, allow_pseudo_reload_reg,
                    allow_paradoxical_read, gp64, fp64, min_offset, max_offset, units_per_word,
                    pre_store_inherited_reads, post_store_inherited_reads, set_child_indices,
                    *pseudo, reg_renumber, slot_to_pseudo, dropped_input_kill_masks, def_set,
                    &remaining_pseudo_uses, &after_inputs, &drop_output, &rewritten_inherited_read,
                    &output_reload_regno, output_reload_write_masks_ptr, reversed_reload_regs,
                    proven_spill_regs, folded_scratch_pseudos, target_note_pseudos,
                    fallthrough_out);
                break;
              }
            }
          }
        }

        if (IsCallPattern(store_insn.pattern) || IsControlFlowBoundaryPattern(store_insn.pattern) ||
            InsnWritesOrClobbersRegOrEffHr(store_insn.pattern, reg_renumber, gp64, fp64, r_rel,
                                           eff_hr)) {
          break;
        }
      }
    }
  }
}

void ReconstructSpilledPseudosInBlock(
    size_t block_idx, int opt_level, bool frame_pointer_needed, bool gp64, bool fp64,
    bool allow_pseudo_reload_reg, int64_t min_offset, int64_t max_offset,
    const absl::flat_hash_map<int, int>& reg_renumber,
    const absl::flat_hash_map<int, PseudoUseSummary>& summaries,
    const absl::flat_hash_map<int64_t, RtlExpr>& slot_to_pseudo,
    const absl::flat_hash_set<int>& pseudos_with_subreg_slot_access,
    std::vector<RtlPatternAndNotes>* insns, absl::flat_hash_set<int>* reversed_reload_regs,
    absl::flat_hash_set<int>* proven_spill_regs, absl::flat_hash_set<int>* folded_scratch_pseudos,
    absl::flat_hash_set<int>* target_note_pseudos,
    std::vector<FallthroughInheritedReload>* fallthrough_out = nullptr,
    absl::btree_set<int>* self_reused_output_orphans = nullptr) {
  if (insns == nullptr || insns->empty() || slot_to_pseudo.empty()) {
    return;
  }

  // Mirrors `reload1.c:2928-2934` (`eliminate_regs`, `case SUBREG`): when
  // lowering `(subreg (pseudo))` for a spilled pseudo to a narrowed/re-moded
  // stack `MEM`, `reload` emits a synthetic `(use (mem:W slot))` before the
  // consumer so `delete_output_reload` sees the full pseudo use. Strip ONLY
  // `(use (mem:W slot))` insns whose slot actually has a `SUBREG` access in the
  // CFG, preserving original pre-reload `(use (reg:W p))` insns whose sole
  // occurrence is the `USE` itself.
  insns->erase(std::remove_if(insns->begin(), insns->end(),
                              [&](const RtlPatternAndNotes& insn) {
                                if (insn.pattern.op != RtlOp::kUse ||
                                    insn.pattern.children.size() != 1 || !insn.reg_notes.empty()) {
                                  return false;
                                }
                                const std::optional<RtlExpr> use_sp = MatchSpilledSlotPseudo(
                                    insn.pattern.children[0], frame_pointer_needed, gp64,
                                    min_offset, max_offset, slot_to_pseudo);
                                return use_sp.has_value() && use_sp->IsPseudoReg() &&
                                       pseudos_with_subreg_slot_access.contains(use_sp->RegNo());
                              }),
               insns->end());

  std::vector<bool> rewritten_inherited_read;
  std::vector<uint64_t> dropped_input_kill_masks;
  std::vector<RtlPatternAndNotes> after_inputs = FoldSpilledPseudoInputReloadsInBlock(
      block_idx, opt_level, frame_pointer_needed, gp64, fp64, allow_pseudo_reload_reg, min_offset,
      max_offset, reg_renumber, summaries, slot_to_pseudo, insns, &rewritten_inherited_read,
      reversed_reload_regs, proven_spill_regs, folded_scratch_pseudos, fallthrough_out,
      &dropped_input_kill_masks, self_reused_output_orphans);

  std::vector<bool> drop_output(after_inputs.size(), false);
  rewritten_inherited_read.resize(after_inputs.size(), false);
  std::vector<int> output_reload_regno(after_inputs.size(), -1);
  std::vector<uint64_t> output_reload_write_masks(after_inputs.size(), 0);
  FoldSpilledPseudoOutputReloadsInBlock(
      block_idx, opt_level, frame_pointer_needed, gp64, fp64, allow_pseudo_reload_reg, min_offset,
      max_offset, reg_renumber, summaries, slot_to_pseudo, dropped_input_kill_masks, &after_inputs,
      &drop_output, &rewritten_inherited_read, &output_reload_regno, &output_reload_write_masks,
      reversed_reload_regs, proven_spill_regs, folded_scratch_pseudos, target_note_pseudos,
      fallthrough_out);

  struct DirectCopyStoreSeed {
    size_t result_idx = 0;
    int hr = -1;
    RtlMachineMode mode = RtlMachineMode::kSI;
    RtlExpr pseudo;
  };
  std::vector<DirectCopyStoreSeed> copy_store_seeds;
  std::vector<RtlPatternAndNotes> result;
  std::vector<bool> result_was_inherited;
  std::vector<int> result_output_reload_regno;
  std::vector<uint64_t> pre_result_hr_kills;
  std::vector<uint64_t> at_result_hr_kills;
  result.reserve(after_inputs.size());
  result_was_inherited.reserve(after_inputs.size());
  result_output_reload_regno.reserve(after_inputs.size());
  pre_result_hr_kills.reserve(after_inputs.size() + 1);
  at_result_hr_kills.reserve(after_inputs.size());
  uint64_t pending_kill = 0;
  for (size_t i = 0; i < after_inputs.size(); ++i) {
    if (i < dropped_input_kill_masks.size()) {
      pending_kill |= dropped_input_kill_masks[i];
    }
    if (drop_output[i]) {
      pending_kill |= output_reload_write_masks[i];
      continue;
    }
    pre_result_hr_kills.push_back(pending_kill);
    pending_kill = 0;
    at_result_hr_kills.push_back(output_reload_write_masks[i]);
    // Detect direct spilled-slot copy stores `(set (mem:M slot) (reg:M hr))`
    // that already carry `REG_DEAD (reg:M hr)` before Pass 3 rewrites `MEM` to
    // `(reg:M p)`: per `reload1.c:5276-5356, 5733-5751` (`choose_reload_regs` /
    // `emit_reload_insns` -> `find_equiv_reg`), subsequent same-block reads of
    // `hr` before `hr` or `p` is redefined were inherited from `p`.
    if (after_inputs[i].pattern.op == RtlOp::kSet && after_inputs[i].pattern.children.size() == 2 &&
        after_inputs[i].pattern.children[0].op == RtlOp::kMem &&
        after_inputs[i].pattern.children[1].IsHardReg()) {
      const RtlExpr& src_hr = after_inputs[i].pattern.children[1];
      const int hr = src_hr.RegNo();
      const bool valid_hr = hr >= 2 && hr < 64 && hr != 28 && hr != kStackPointerRegnum &&
                            hr != kFramePointerRegnum && hr != kReturnAddressRegnum;
      if (valid_hr) {
        const std::optional<RtlExpr> dst_sp =
            MatchSpilledSlotPseudo(after_inputs[i].pattern.children[0], frame_pointer_needed, gp64,
                                   min_offset, max_offset, slot_to_pseudo);
        if (dst_sp.has_value() && dst_sp->IsPseudoReg() && dst_sp->mode == src_hr.mode) {
          bool has_hr_dead = false;
          for (const RtlRegNote& note : after_inputs[i].reg_notes) {
            if (note.kind == RtlMachineMode::kRegDead && note.datum.IsHardReg() &&
                note.datum.RegNo() == hr && note.datum.mode == src_hr.mode) {
              has_hr_dead = true;
              break;
            }
          }
          if (has_hr_dead) {
            copy_store_seeds.push_back(DirectCopyStoreSeed{
                .result_idx = result.size(),
                .hr = hr,
                .mode = src_hr.mode,
                .pseudo = *dst_sp,
            });
          }
        }
      }
    }
    // Pass 3: Rewrite any remaining direct `alter_reg` spill slot `MEM`s in
    // patterns and `REG_NOTES` (such as `mov*` direct reg<->mem moves or
    // `REG_DEAD (mem:SI [sp + off_k])`) back to `(reg:M p_k)`.
    ReplaceSpillSlotMemsInExpr(&after_inputs[i].pattern, frame_pointer_needed, gp64, min_offset,
                               max_offset, slot_to_pseudo);
    RewriteSpillSlotMemsInRegNotes(after_inputs[i].pattern, frame_pointer_needed, gp64, min_offset,
                                   max_offset, slot_to_pseudo, &after_inputs[i].reg_notes);
    result.push_back(std::move(after_inputs[i]));
    result_was_inherited.push_back(rewritten_inherited_read[i]);
    result_output_reload_regno.push_back(output_reload_regno[i]);
  }
  if (after_inputs.size() < dropped_input_kill_masks.size()) {
    pending_kill |= dropped_input_kill_masks[after_inputs.size()];
  }
  pre_result_hr_kills.push_back(pending_kill);
  const int units_per_word = gp64 ? 8 : 4;
  for (const DirectCopyStoreSeed& seed : copy_store_seeds) {
    const int nw = std::max(1, MipsHardRegNregs(seed.hr, seed.mode, gp64, fp64));
    const uint64_t seed_mask = HardRegSpanMask64FromCount(seed.hr, nw);
    const int p_reg = seed.pseudo.RegNo();
    bool survived_to_block_end = true;
    for (size_t j = seed.result_idx + 1; j < result.size(); ++j) {
      if ((pre_result_hr_kills[j] & seed_mask) != 0) {
        survived_to_block_end = false;
        break;
      }
      if (IsCallPattern(result[j].pattern)) {
        survived_to_block_end = false;
        break;
      }
      if (ReplaceSpilledReadInPattern(&result[j].pattern, seed.hr, seed.mode, seed.pseudo,
                                      /*allow_paradoxical_subreg=*/false, units_per_word)) {
        result_was_inherited[j] = true;
      }
      const bool is_non_cond_cf = IsControlFlowBoundaryPattern(result[j].pattern) &&
                                  !IsConditionalJumpPattern(result[j].pattern);
      bool stopped = is_non_cond_cf || ((at_result_hr_kills[j] & seed_mask) != 0) ||
                     InsnWritesOrClobbersRegOrEffHr(result[j].pattern, reg_renumber, gp64, fp64,
                                                    p_reg, /*target_eff_hr=*/-1);
      for (int w = 0; w < nw && !stopped; ++w) {
        if (InsnWritesOrClobbersRegOrEffHr(result[j].pattern, reg_renumber, gp64, fp64, seed.hr,
                                           seed.hr + w)) {
          stopped = true;
        }
      }
      if (stopped) {
        survived_to_block_end = false;
        break;
      }
    }
    if (survived_to_block_end && (pre_result_hr_kills[result.size()] & seed_mask) != 0) {
      survived_to_block_end = false;
    }
    if (survived_to_block_end && fallthrough_out != nullptr) {
      PushFallthroughInheritedReload(seed.hr, seed.mode, seed.hr, seed.pseudo, gp64, fp64,
                                     fallthrough_out);
    }
  }
  FoldInheritedReloadInputMoves(reg_renumber, summaries, gp64, fp64, result_was_inherited,
                                result_output_reload_regno, at_result_hr_kills, &result,
                                folded_scratch_pseudos, target_note_pseudos);

  *insns = std::move(result);
}

struct Zone3SpillPseudo {
  int pseudo = -1;
  RtlMachineMode mode = RtlMachineMode::kSI;
  int access_count = 0;
};

struct SpillReversalOutcome {
  int64_t pre_reload_frame_top = 0;
  absl::flat_hash_set<int> reconstructed_pseudos;
  std::vector<int> phantom_pseudos;
  size_t trailing_phantom_count = 0;
  // Number of unaccessed 8-byte slots at the top of `frame_size_bytes` when
  // zero stack slots in the spill zone were directly referenced in RTL (e.g.,
  // all `spill_hard_reg` stores were deleted by `delete_output_reload`).
  size_t unaccessed_top_slots = 0;
  std::vector<Zone3SpillPseudo> zone3_spill_pseudos;
  // Single-block `REG_EQUIV` pseudos whose input address reload reused the
  // same spill register as their `delete_output_reload` definition.
  absl::btree_set<int> self_reused_output_orphans;
};

// When `InvertAlterReg` lifts a `reload`-emitted spill register (`reload1.c:
// 3965-3981`) across an unlabeled fallthrough edge or across multiple defs of
// the same reload scratch (e.g., load-RMW-store), the lifted pseudo has
// `multi_block` or `def_count > 1` and would be skipped by
// `IsSingleBlockScratchPseudo`. Demote any such pure spill-reload scratch
// pseudo back to its physical hard register so `FoldSpilledPseudo*` and
// `ApplyFallthroughInheritedReloads` fold it uniformly.
void DemoteMultiDefOrFallthroughSpillScratchPseudos(
    int opt_level, bool frame_pointer_needed, bool gp64, bool fp64, int64_t min_offset,
    int64_t max_offset, const absl::flat_hash_map<int, PseudoUseSummary>& summaries,
    const absl::flat_hash_map<int64_t, RtlExpr>& slot_to_pseudo,
    absl::flat_hash_map<int, int>* reg_renumber,
    std::vector<std::vector<RtlPatternAndNotes>>* all_parsed_blocks,
    absl::flat_hash_set<int>* folded_scratch_pseudos) {
  if (opt_level <= 0 || reg_renumber == nullptr || all_parsed_blocks == nullptr ||
      slot_to_pseudo.empty()) {
    return;
  }
  absl::btree_map<int, int> to_demote;
  for (const auto& [p, sum] : summaries) {
    if (p < kFirstPseudoRegister || sum.def_count == 0 || sum.used_in_special_context ||
        (!sum.multi_block && sum.def_count <= 1)) {
      continue;
    }
    const auto rit = reg_renumber->find(p);
    if (rit == reg_renumber->end()) {
      continue;
    }
    const int hr = rit->second;
    if (hr < 2 || hr >= 64 || hr == 28 || hr == kStackPointerRegnum || hr == kFramePointerRegnum ||
        hr == kReturnAddressRegnum) {
      continue;
    }
    bool all_defs_spill_reloads = true;
    bool has_spill_or_md_def = false;
    int verified_defs = 0;
    for (size_t b = 0; b < all_parsed_blocks->size() && all_defs_spill_reloads; ++b) {
      const auto& insns = (*all_parsed_blocks)[b];
      for (size_t i = 0; i < insns.size() && all_defs_spill_reloads; ++i) {
        const RtlPatternAndNotes& pn = insns[i];
        const bool is_spill_store_of_p =
            pn.pattern.op == RtlOp::kSet && pn.pattern.children.size() == 2 &&
            pn.pattern.children[1].IsPseudoReg() && pn.pattern.children[1].RegNo() == p &&
            MatchSpilledSlotPseudo(pn.pattern.children[0], frame_pointer_needed, gp64, min_offset,
                                   max_offset, slot_to_pseudo)
                .has_value();
        const RtlExpr* set_p = nullptr;
        if (pn.pattern.op == RtlOp::kSet && pn.pattern.children.size() == 2 &&
            pn.pattern.children[0].IsPseudoReg() && pn.pattern.children[0].RegNo() == p) {
          set_p = &pn.pattern;
        } else if (pn.pattern.op == RtlOp::kParallel && !IsCallPattern(pn.pattern)) {
          for (const RtlExpr& ch : pn.pattern.children) {
            if (ch.op == RtlOp::kSet && ch.children.size() == 2 && ch.children[0].IsPseudoReg() &&
                ch.children[0].RegNo() == p) {
              set_p = &ch;
              break;
            }
          }
        }
        // Reload-emitted spill scratches never carry `REG_EQUIV` on their own
        // definition (`local-alloc.c:1049`, `reload1.c:541-595`), nor
        // `REG_LIBCALL`/`REG_RETVAL`, nor `REG_DEAD` on non-store consumers.
        // An in-place output-reloaded instruction `(set p RHS) ; (set slot p)`
        // (`reload1.c:6237-6315`) CAN still carry the original spilled pseudo's
        // `REG_EQUAL` note (when `note.datum` does not reference `p`).
        bool has_def_reg_equal = false;
        for (const RtlRegNote& note : pn.reg_notes) {
          if (note.kind == RtlMachineMode::kRegEquiv) {
            if (set_p != nullptr || note.datum.ContainsReg(p)) {
              all_defs_spill_reloads = false;
              break;
            }
          }
          if (note.kind == RtlMachineMode::kRegEqual) {
            if (note.datum.ContainsReg(p)) {
              all_defs_spill_reloads = false;
              break;
            }
            if (set_p != nullptr) {
              has_def_reg_equal = true;
            }
          }
          if (note.kind == RtlMachineMode::kRegLibcall || note.kind == RtlMachineMode::kRegRetval) {
            if (pn.pattern.ContainsReg(p) || note.datum.ContainsReg(p)) {
              all_defs_spill_reloads = false;
              break;
            }
          }
          if ((note.kind == RtlMachineMode::kRegDead || note.kind == RtlMachineMode::kRegUnused) &&
              note.datum.IsPseudoReg() && note.datum.RegNo() == p && !is_spill_store_of_p) {
            all_defs_spill_reloads = false;
            break;
          }
        }
        if (!all_defs_spill_reloads) {
          break;
        }
        if (set_p == nullptr) {
          continue;
        }
        ++verified_defs;
        const RtlMachineMode def_mode = set_p->children[0].mode;
        // Input reload: `(set (reg:M p) spill_slot_mem)` with no reg notes.
        if (!has_def_reg_equal && pn.pattern.op == RtlOp::kSet && pn.reg_notes.empty()) {
          std::optional<RtlExpr> sp =
              MatchSpilledSlotPseudo(set_p->children[1], frame_pointer_needed, gp64, min_offset,
                                     max_offset, slot_to_pseudo);
          if (sp.has_value() && sp->mode == def_mode) {
            has_spill_or_md_def = true;
            continue;
          }
          // Rematerialized `REG_EQUIV` constant input reload sharing the same
          // spill register (`reload1.c:546-570, 5641-5900`).
          const RtlOp src_op = set_p->children[1].op;
          if (src_op == RtlOp::kConstInt || src_op == RtlOp::kConstDouble ||
              src_op == RtlOp::kSymbolRef || src_op == RtlOp::kLabelRef ||
              src_op == RtlOp::kConst) {
            continue;
          }
        }
        // Cross-class `MD_REGS` (`64 hi` / `65 lo`) -> `GR_REGS` input reload
        // (`reload1.c:4903` `choose_reload_regs`, `reload1.c:5641`
        // `emit_reload_insns`, `config/mips/mips.md` `"d"` constraint) that
        // shares the same reload scratch with a following output reload.
        if (!has_def_reg_equal && pn.pattern.op == RtlOp::kSet && hr >= 2 && hr < 32 &&
            def_mode == RtlMachineMode::kSI && set_p->children[1].IsPseudoReg() &&
            set_p->children[1].mode == RtlMachineMode::kSI &&
            InsnHasOnlyOptionalDeadNoteOn(pn, set_p->children[1].RegNo())) {
          const int src_hr = EffectiveHardReg(set_p->children[1].RegNo(), *reg_renumber);
          if (src_hr == 64 || src_hr == 65) {
            has_spill_or_md_def = true;
            continue;
          }
        }
        // Output reload: `(set (reg:M p) RHS)` followed in the same block by
        // `(set spill_slot_mem (reg:M p))`.
        bool found_store = false;
        for (size_t s = i + 1; s < insns.size(); ++s) {
          const RtlPatternAndNotes& st = insns[s];
          if (st.pattern.op == RtlOp::kSet && st.pattern.children.size() == 2 &&
              st.pattern.children[1].IsPseudoReg() && st.pattern.children[1].RegNo() == p &&
              st.pattern.children[1].mode == def_mode && InsnHasOnlyOptionalDeadNoteOn(st, p)) {
            std::optional<RtlExpr> sp =
                MatchSpilledSlotPseudo(st.pattern.children[0], frame_pointer_needed, gp64,
                                       min_offset, max_offset, slot_to_pseudo);
            if (sp.has_value() && sp->mode == def_mode) {
              found_store = true;
              has_spill_or_md_def = true;
              break;
            }
          }
          if (IsCallPattern(st.pattern) || IsControlFlowBoundaryPattern(st.pattern) ||
              InsnWritesOrClobbersRegOrEffHr(st.pattern, *reg_renumber, gp64, fp64, p, hr)) {
            break;
          }
        }
        if (!found_store) {
          all_defs_spill_reloads = false;
        }
      }
    }
    if (all_defs_spill_reloads && has_spill_or_md_def && verified_defs > 0) {
      to_demote.emplace(p, hr);
    }
  }
  if (to_demote.empty()) {
    return;
  }
  for (auto& blk_insns : *all_parsed_blocks) {
    for (RtlPatternAndNotes& pn : blk_insns) {
      pn.RewriteRegs([&](RtlExpr& reg) {
        if (reg.IsPseudoReg()) {
          if (const auto it = to_demote.find(reg.RegNo()); it != to_demote.end()) {
            reg.SetRegNo(it->second);
          }
        }
      });
    }
  }
  for (const auto& [p, _] : to_demote) {
    reg_renumber->erase(p);
    if (folded_scratch_pseudos != nullptr) {
      folded_scratch_pseudos->insert(p);
    }
  }
}

// Mirrors `reload1.c:2363-2400` (`alter_reg` `spill_stack_slot[from_reg]`
// sharing): when a single-block spilled pseudo `base_p` recovered from a
// `spill_hard_reg(hr)` slot has multiple disjoint clean definitions in the same
// block, split each subsequent live range onto a fresh pseudo assigned to `hr`
// so `stupid_life_analysis` (`stupid.c:216, 364-370`) reproduces each range's
// original span and hard-register assignment.
void SplitDisjointSingleBlockSpillPseudoRanges(
    int base_p, int hr, std::vector<std::vector<RtlPatternAndNotes>>* all_parsed_blocks,
    absl::flat_hash_map<int, int>* reg_renumber, int* max_existing_regno,
    absl::flat_hash_set<int>* reconstructed_pseudos) {
  (*reg_renumber)[base_p] = hr;
  if (reconstructed_pseudos != nullptr) {
    reconstructed_pseudos->insert(base_p);
  }
  int def_block = -1;
  int def_count = 0;
  for (size_t b = 0; b < all_parsed_blocks->size(); ++b) {
    bool blk_has = false;
    for (const RtlPatternAndNotes& insn : (*all_parsed_blocks)[b]) {
      if (insn.pattern.ContainsReg(base_p)) {
        blk_has = true;
      }
      if (insn.pattern.op == RtlOp::kSet && insn.pattern.children.size() == 2 &&
          insn.pattern.children[0].IsPseudoReg() && insn.pattern.children[0].RegNo() == base_p &&
          !insn.pattern.children[1].ContainsReg(base_p)) {
        ++def_count;
      }
    }
    if (blk_has) {
      if (def_block >= 0) {
        return;
      }
      def_block = static_cast<int>(b);
    }
  }
  if (def_block < 0 || def_count < 2) {
    return;
  }
  auto& blk_insns = (*all_parsed_blocks)[static_cast<size_t>(def_block)];
  bool first_is_clean_def = false;
  for (const RtlPatternAndNotes& insn : blk_insns) {
    if (insn.pattern.ContainsReg(base_p)) {
      first_is_clean_def =
          (insn.pattern.op == RtlOp::kSet && insn.pattern.children.size() == 2 &&
           insn.pattern.children[0].IsPseudoReg() && insn.pattern.children[0].RegNo() == base_p &&
           !insn.pattern.children[1].ContainsReg(base_p));
      break;
    }
  }
  if (!first_is_clean_def) {
    return;
  }
  int cur_p = base_p;
  int seen_defs = 0;
  for (RtlPatternAndNotes& insn : blk_insns) {
    if (!insn.pattern.ContainsReg(base_p)) {
      continue;
    }
    const bool is_clean_def =
        (insn.pattern.op == RtlOp::kSet && insn.pattern.children.size() == 2 &&
         insn.pattern.children[0].IsPseudoReg() && insn.pattern.children[0].RegNo() == base_p &&
         !insn.pattern.children[1].ContainsReg(base_p));
    if (is_clean_def) {
      ++seen_defs;
      if (seen_defs > 1) {
        cur_p = ++(*max_existing_regno);
        (*reg_renumber)[cur_p] = hr;
        if (reconstructed_pseudos != nullptr) {
          reconstructed_pseudos->insert(cur_p);
        }
      }
    }
    if (cur_p != base_p) {
      insn.RewriteRegs([&](RtlExpr& r) {
        if (r.IsPseudoReg() && r.RegNo() == base_p) {
          r.SetRegNo(cur_p);
        }
      });
    }
  }
}

struct EightByteSlotInfo {
  bool invalidated = false;
  bool has_access = false;
  bool has_load = false;
  bool has_store = false;
  bool has_liveness_note = false;
  bool mode_from_liveness_note = false;
  bool mode_from_store = false;
  bool has_unnoted_exit_direct_read = false;
  bool saw_non_bigend_sub_offset = false;
  bool saw_explicit_di_mem = false;
  bool is_parallel_clobber_output_reload = false;
  bool has_hard_reg_or_scratch_access = false;
  bool has_non_call_crossing_cs_scratch = false;
  bool has_other_bank_reg_access = false;
  bool o0_all_plain_reg_moves = true;
  bool o0_is_mulsidi3_slot = false;
  int o0_spill_hard_reg = -1;
  int o0_store_count = 0;
  int o0_md_secondary_store_count = 0;
  int access_count = 0;
  int first_suid = std::numeric_limits<int>::max();
  int last_suid = -1;
  RtlMachineMode mode = RtlMachineMode::kNone;
  int64_t exact_offset = -1;
  absl::btree_set<int> o0_access_hrs;
  absl::btree_set<int> o0_md_secondary_spill_hrs;
};

// Mirrors `reload1.c:2363-2401, 3445-3508` (`alter_reg`, `spill_hard_reg`) and
// `config/mips/mips.h` (`SECONDARY_OUTPUT_RELOAD_CLASS(MD_REGS) == GR_REGS`):
// at `-O0` (`global == 0`), a spilled `SImode` `HI`/`LO` multiply output
// (`smulsi3_highpart`/`umulsi3_highpart`/`mulsi3_internal` and `-mgp64`
// `DImode` counterparts, `config/mips/mips.md:848-854, 912-922, 963-1077`)
// stores to `spill_stack_slot[64/65]` via a 3-insn secondary-reload chain:
//   [idx-2]: (parallel [(set (reg:M md_r) (truncate/mult ...)) (clobber ...)])
//   [idx-1]: (set (reg:M tmp) (reg:M md_r))
//   [idx  ]: (set (mem:M slot) (reg:M tmp))
// Returns `64` or `65` when `blk_insns[idx]` matches this secondary output
// store, or `-1` otherwise.
int DetectO0MdSecondarySpillHr(const std::vector<RtlPatternAndNotes>& blk_insns, size_t idx,
                               const absl::flat_hash_map<int, int>& reg_renumber, bool gp64) {
  if (idx < 2) {
    return -1;
  }
  const RtlExpr& st = blk_insns[idx].pattern;
  if (st.op != RtlOp::kSet || st.children.size() != 2 || st.children[0].op != RtlOp::kMem ||
      st.children[0].children.size() != 1 || st.children[1].op != RtlOp::kReg ||
      st.children[1].IsArgPointerReg()) {
    return -1;
  }
  const RtlMachineMode m = st.children[0].mode;
  if ((m != RtlMachineMode::kSi && !(gp64 && m == RtlMachineMode::kDi)) ||
      st.children[1].mode != m) {
    return -1;
  }
  const int store_r = st.children[1].RegNo();
  const int store_hr = EffectiveHardReg(store_r, reg_renumber);
  if (store_hr < 2 || store_hr >= 32) {
    return -1;
  }
  const RtlExpr& mv = blk_insns[idx - 1].pattern;
  if (mv.op != RtlOp::kSet || mv.children.size() != 2 || mv.children[0].op != RtlOp::kReg ||
      mv.children[0].IsArgPointerReg() || mv.children[0].mode != m ||
      mv.children[0].RegNo() != store_r || mv.children[1].op != RtlOp::kReg ||
      mv.children[1].IsArgPointerReg() || mv.children[1].mode != m) {
    return -1;
  }
  const int md_r = mv.children[1].RegNo();
  const int md_hr = EffectiveHardReg(md_r, reg_renumber);
  if (md_hr != 64 && md_hr != 65) {
    return -1;
  }
  const RtlExpr& prod = blk_insns[idx - 2].pattern;
  if (prod.op != RtlOp::kParallel || prod.children.size() < 2 || !prod.children[0].IsSet() ||
      prod.children[0].children.size() != 2 || prod.children[0].children[0].op != RtlOp::kReg ||
      prod.children[0].children[0].IsArgPointerReg() || prod.children[0].children[0].mode != m ||
      prod.children[0].children[0].RegNo() != md_r) {
    return -1;
  }
  const RtlExpr& rhs = prod.children[0].children[1];
  const bool valid_hi =
      (md_hr == 64 && rhs.op == RtlOp::kTruncate && rhs.children.size() == 1 &&
       rhs.children[0].op == RtlOp::kLshiftrt && !rhs.children[0].children.empty() &&
       rhs.children[0].children[0].op == RtlOp::kMult);
  const bool valid_lo = (md_hr == 65 && rhs.op == RtlOp::kMult);
  return (valid_hi || valid_lo) ? md_hr : -1;
}

struct SpillSlotScanState {
  std::vector<EightByteSlotInfo> slots;
  int min_escaped_slot = 0;
  bool calls_returns_twice = false;
  std::array<std::vector<std::pair<int, int>>, kFirstPseudoRegister> o0_hr_intervals;
  absl::btree_map<int, std::pair<int, int>> o0_pseudo_suids;
  absl::btree_map<int, RtlMachineMode> seen_pseudo_modes;
  absl::btree_set<int> o0_match_scratch_clobber_hrs;
  absl::btree_set<int> o1_used_hrs;
  std::vector<int> o0_call_suids;
};

SpillSlotScanState ScanEightByteSpillSlotsAcrossCfg(
    const std::vector<RtlBasicBlock>& rpo_blocks, int num_slots,
    const ParsedCompilerFlags& parsed_flags, const MipsReloadFrameLayout& layout,
    bool frame_pointer_needed, int64_t pre_caller_save_top,
    const absl::flat_hash_map<int, int>& reg_renumber,
    const absl::flat_hash_map<int, PseudoUseSummary>& summaries,
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks) {
  SpillSlotScanState st;
  st.slots.resize(num_slots);
  st.min_escaped_slot = num_slots;

  absl::btree_set<int> pseudo_has_dead_note;
  if (parsed_flags.opt_level > 0) {
    for (const auto& blk_insns : all_parsed_blocks) {
      for (const RtlPatternAndNotes& insn : blk_insns) {
        for (const RtlRegNote& note : insn.reg_notes) {
          if ((note.kind == RtlMachineMode::kRegDead || note.kind == RtlMachineMode::kRegUnused) &&
              note.datum.IsPseudoReg()) {
            pseudo_has_dead_note.insert(note.datum.RegNo());
          }
        }
      }
    }
  }
  int current_suid = 0;

  auto analyze_expr = [&](size_t blk_idx, size_t insn_idx, const RtlExpr& root, bool in_reg_note,
                          bool is_liveness_note, bool is_equiv_note,
                          const RtlPatternAndNotes* enclosing_insn) {
    auto walk = [&](auto& self, const RtlExpr& expr, bool inside_mem_addr,
                    bool is_set_dest) -> void {
      if (expr.op == RtlOp::kSet && expr.children.size() == 2) {
        self(self, expr.children[0], /*inside_mem_addr=*/false, /*is_set_dest=*/true);
        self(self, expr.children[1], /*inside_mem_addr=*/false, /*is_set_dest=*/false);
        return;
      }
      if (expr.op == RtlOp::kClobber && !expr.children.empty()) {
        self(self, expr.children[0], /*inside_mem_addr=*/false, /*is_set_dest=*/true);
        return;
      }
      if (expr.op == RtlOp::kMem && expr.children.size() == 1) {
        std::optional<int64_t> off = ExtractMipsStackSlotOffset(
            expr.children[0], frame_pointer_needed, layout.starting_frame_offset);
        if (off.has_value() && *off < pre_caller_save_top) {
          const int sz = std::max(1, MipsModeByteSize(expr.mode));
          const int64_t rel_lo = *off - layout.starting_frame_offset;
          const int64_t rel_hi = rel_lo + sz;
          const int first_s = static_cast<int>(rel_lo / 8);
          const int last_s = static_cast<int>(std::min<int64_t>(num_slots - 1, (rel_hi - 1) / 8));
          // Mirrors `local-alloc.c:990-1055` (`update_equiv_regs`): any stack
          // `MEM` referenced by a `REG_EQUIV` note existed prior to
          // `reload1.c:658` (`alter_reg`) and cannot be a reload spill slot.
          if ((is_equiv_note && !inside_mem_addr) || expr.flags.volatil || expr.flags.in_struct ||
              expr.mode == RtlMachineMode::kBLK || sz > 8 || first_s != last_s ||
              (layout.float_store && IsFloatingPointMode(expr.mode))) {
            for (int s = std::max(0, first_s); s <= last_s; ++s) {
              st.slots[s].invalidated = true;
            }
            return;
          }
          const int64_t slot_base = layout.starting_frame_offset + 8 * int64_t{first_s};
          const int64_t expected_bigend_off = slot_base + (8 - sz);
          EightByteSlotInfo& info = st.slots[first_s];
          if (expr.mode == RtlMachineMode::kDi || expr.mode == RtlMachineMode::kDf) {
            info.saw_explicit_di_mem = true;
          }
          if (*off != expected_bigend_off) {
            // Mirrors `reload1.c:2959-2969`: big-endian word-0 `SUBREG` of an
            // 8-byte spilled pseudo (`DI`/`DF`) accesses `slot_base + (unit - sz)`.
            if (TryComputeBigEndianSubregWord(slot_base, *off, expr.mode, RtlMachineMode::kDI,
                                              layout.gp64)
                    .has_value()) {
              info.saw_non_bigend_sub_offset = true;
            } else {
              info.invalidated = true;
              return;
            }
          }
          if (!info.has_access) {
            info.has_access = true;
            info.mode = expr.mode;
            info.exact_offset = *off;
            info.mode_from_liveness_note = is_liveness_note;
            info.mode_from_store = !in_reg_note && is_set_dest;
          } else if (info.mode == expr.mode && info.exact_offset == *off) {
            // Exact mode and offset match.
            if (is_liveness_note) info.mode_from_liveness_note = true;
            if (!in_reg_note && is_set_dest) info.mode_from_store = true;
          } else if (info.exact_offset == *off &&
                     IsSameSizeScalarGpFpModePun(info.mode, expr.mode)) {
            // Mirrors `reload1.c:2941-2970` + `flow.c:2506`: a spilled scalar
            // pseudo accessed via a same-size cross-bank `SUBREG` (`SI <-> SF`
            // or `DI <-> DF`) shares the exact big-endian slot offset. Prefer
            // the mode carried by `(REG_DEAD (mem ...))` / `(REG_UNUSED ...)`
            // (preserving the underlying pseudo's mode), else the defining
            // store's mode (`reload1.c:6583`).
            info.has_other_bank_reg_access = true;
            if (is_liveness_note) {
              info.mode = expr.mode;
              info.mode_from_liveness_note = true;
            } else if (!info.mode_from_liveness_note && !in_reg_note && is_set_dest &&
                       !info.mode_from_store) {
              info.mode = expr.mode;
              info.mode_from_store = true;
            }
          } else if (MipsModeByteSize(info.mode) > MipsModeByteSize(expr.mode) &&
                     info.exact_offset == slot_base + (8 - MipsModeByteSize(info.mode)) &&
                     TryComputeBigEndianSubregWord(slot_base, *off, expr.mode, info.mode,
                                                   layout.gp64)
                         .has_value()) {
            // Narrower big-endian `SUBREG` access of a wider spilled pseudo
            // (`reload1.c:2941-2970`).
          } else if (MipsModeByteSize(expr.mode) > MipsModeByteSize(info.mode) &&
                     *off == slot_base + (8 - MipsModeByteSize(expr.mode)) &&
                     TryComputeBigEndianSubregWord(slot_base, info.exact_offset, info.mode,
                                                   expr.mode, layout.gp64)
                         .has_value()) {
            info.mode = expr.mode;
            info.exact_offset = *off;
          } else if (!layout.gp64 && info.mode == RtlMachineMode::kSi &&
                     expr.mode == RtlMachineMode::kSi && info.exact_offset != *off &&
                     TryComputeBigEndianSubregWord(slot_base, info.exact_offset, info.mode,
                                                   RtlMachineMode::kDi, layout.gp64)
                         .has_value() &&
                     TryComputeBigEndianSubregWord(slot_base, *off, expr.mode, RtlMachineMode::kDi,
                                                   layout.gp64)
                         .has_value()) {
            // Mirrors `reload1.c:2941-2970` + `optabs.c:2429-2526`: when both
            // big-endian `SImode` words (`slot_base` and `slot_base + 4`) of a
            // spilled `DImode` pseudo are written before any full `DImode`
            // access, promote the bucket summary to `DImode` at `slot_base`.
            info.mode = RtlMachineMode::kDi;
            info.exact_offset = slot_base;
          } else {
            info.invalidated = true;
          }
          if (is_liveness_note) {
            info.has_liveness_note = true;
          } else if (!in_reg_note) {
            ++info.access_count;
            info.first_suid = std::min(info.first_suid, current_suid);
            info.last_suid = std::max(info.last_suid, current_suid);
            if (is_set_dest) {
              info.has_store = true;
              if (parsed_flags.opt_level <= 0) {
                ++info.o0_store_count;
              }
            } else {
              info.has_load = true;
            }
            const RtlExpr* enclosing_pat =
                (enclosing_insn != nullptr) ? &enclosing_insn->pattern : nullptr;
            int peer_hr = -1;
            const RtlExpr* peer_reg = nullptr;
            if (enclosing_pat != nullptr && enclosing_pat->op == RtlOp::kSet &&
                enclosing_pat->children.size() == 2) {
              const RtlExpr& other =
                  is_set_dest ? enclosing_pat->children[1] : enclosing_pat->children[0];
              const RtlExpr& self_side =
                  is_set_dest ? enclosing_pat->children[0] : enclosing_pat->children[1];
              if (&self_side == &expr && other.op == RtlOp::kReg && !other.IsArgPointerReg()) {
                peer_reg = &other;
                peer_hr = EffectiveHardReg(other.RegNo(), reg_renumber);
              } else if (&self_side == &expr && !is_set_dest && other.op == RtlOp::kSubreg &&
                         other.children.size() == 1 && other.children[0].op == RtlOp::kReg &&
                         !other.children[0].IsArgPointerReg() && other.mode == expr.mode) {
                // Mirrors `optabs.c:2429-2526` + `reload1.c:1980-1988`: a
                // `NO_CONFLICT` subword load `(set (subreg:M (reg:W r) w)
                // (mem:M slot))` is a direct spill-slot move, not an arithmetic
                // consumer.
                peer_reg = &other.children[0];
                peer_hr = EffectiveHardReg(other.children[0].RegNo(), reg_renumber);
              }
            }
            if (peer_reg == nullptr) {
              info.has_hard_reg_or_scratch_access = true;
              // Mirrors `flow.c:2506-2560` + `reload1.c:2844-2854, 6475-6490`: at
              // `-O1+`, a direct non-move read of a spilled pseudo's `MEM` slot
              // (such as `(zero_extend:SI (mem:QI slot))`) at its final use in an
              // exit block carries `(REG_DEAD (mem ...))`; a reload-emitted
              // `(set (reg r) (subreg (mem slot) w))` move does not.
              const bool is_subreg_mem_move = !is_set_dest && enclosing_pat != nullptr &&
                                              enclosing_pat->IsSet() &&
                                              enclosing_pat->SetDest().op == RtlOp::kReg &&
                                              !enclosing_pat->SetDest().IsArgPointerReg() &&
                                              enclosing_pat->SetSrc().op == RtlOp::kSubreg &&
                                              enclosing_pat->SetSrc().children.size() == 1 &&
                                              &enclosing_pat->SetSrc().children[0] == &expr;
              if (!is_subreg_mem_move && parsed_flags.opt_level > 0 && !is_set_dest &&
                  enclosing_insn != nullptr && enclosing_pat != nullptr &&
                  enclosing_pat->op != RtlOp::kUse && blk_idx < rpo_blocks.size() &&
                  rpo_blocks[blk_idx].successors.empty() &&
                  rpo_blocks[blk_idx].addr_vec_targets.empty()) {
                auto overlaps_slot = [&](const RtlExpr& e) {
                  return ExprOverlapsMipsStackInterval(e, frame_pointer_needed, layout.elim_to_reg,
                                                       slot_base, slot_base + 8);
                };
                const auto& blk_insns = all_parsed_blocks[blk_idx];
                if (std::none_of(enclosing_insn->reg_notes.begin(), enclosing_insn->reg_notes.end(),
                                 [&](const RtlRegNote& note) {
                                   return note.kind == RtlMachineMode::kRegDead &&
                                          overlaps_slot(note.datum);
                                 }) &&
                    std::none_of(blk_insns.begin() + static_cast<ptrdiff_t>(insn_idx + 1),
                                 blk_insns.end(), [&](const RtlPatternAndNotes& later) {
                                   return overlaps_slot(later.pattern);
                                 })) {
                  info.has_unnoted_exit_direct_read = true;
                }
              }
            } else {
              const bool is_single_blk_scratch =
                  peer_reg->IsPseudoReg() && enclosing_insn->reg_notes.empty() &&
                  IsSingleBlockScratchPseudo(peer_reg->RegNo(), blk_idx, reg_renumber, summaries);
              if (peer_reg->IsHardReg() ||
                  (is_single_blk_scratch && !pseudo_has_dead_note.contains(peer_reg->RegNo()))) {
                info.has_hard_reg_or_scratch_access = true;
              } else if (parsed_flags.opt_level > 0 && is_single_blk_scratch &&
                         ((peer_hr >= 16 && peer_hr <= 23) || peer_hr == kFramePointerRegnum ||
                          (peer_hr >= 52 && peer_hr <= 63))) {
                const int peer_p = peer_reg->RegNo();
                const auto& blk_insns = all_parsed_blocks[blk_idx];
                size_t first_i = blk_insns.size();
                size_t last_i = 0;
                for (size_t bi = 0; bi < blk_insns.size(); ++bi) {
                  if (blk_insns[bi].pattern.ContainsReg(peer_p)) {
                    first_i = std::min(first_i, bi);
                    last_i = std::max(last_i, bi);
                  }
                }
                bool crosses_call = false;
                for (size_t bi = first_i + 1; bi < last_i; ++bi) {
                  if (IsCallPattern(blk_insns[bi].pattern)) {
                    crosses_call = true;
                    break;
                  }
                }
                if (!crosses_call) {
                  info.has_non_call_crossing_cs_scratch = true;
                }
              }
              const bool slot_fp = IsFloatingPointMode(expr.mode);
              const bool peer_in_bank =
                  slot_fp ? (peer_hr >= 32 && peer_hr < 64) : (peer_hr >= 0 && peer_hr < 32);
              if (!peer_in_bank) {
                info.has_other_bank_reg_access = true;
              }
            }
            if (parsed_flags.opt_level <= 0) {
              if (peer_hr >= 0 && peer_hr < kFirstPseudoRegister) {
                info.o0_access_hrs.insert(peer_hr);
              } else {
                info.o0_all_plain_reg_moves = false;
              }
            }
          }
          return;
        }
        self(self, expr.children[0], /*inside_mem_addr=*/true, /*is_set_dest=*/false);
        return;
      }
      if (!inside_mem_addr) {
        std::optional<int64_t> addr_off = ExtractElimToRegOffset(expr, layout.elim_to_reg);
        if (addr_off.has_value() && *addr_off >= layout.starting_frame_offset &&
            *addr_off < pre_caller_save_top) {
          const int s = static_cast<int>((*addr_off - layout.starting_frame_offset) / 8);
          if (s >= 0 && s < num_slots) {
            st.slots[s].invalidated = true;
            st.min_escaped_slot = std::min(st.min_escaped_slot, s);
          }
          return;
        }
      }
      const bool pass_dest =
          is_set_dest && (expr.op == RtlOp::kSubreg || expr.op == RtlOp::kStrictLowPart ||
                          expr.op == RtlOp::kZeroExtract || expr.op == RtlOp::kSignExtract);
      for (size_t ci = 0; ci < expr.children.size(); ++ci) {
        self(self, expr.children[ci], inside_mem_addr, pass_dest && ci == 0);
      }
    };
    walk(walk, root, /*inside_mem_addr=*/false, /*is_set_dest=*/false);
  };

  for (size_t blk_idx = 0; blk_idx < all_parsed_blocks.size(); ++blk_idx) {
    const auto& blk_insns = all_parsed_blocks[blk_idx];
    for (size_t idx = 0; idx < blk_insns.size(); ++idx) {
      const RtlPatternAndNotes& insn = blk_insns[idx];
      ++current_suid;
      if (IsMipsReturnsTwiceCallPattern(insn.pattern)) {
        st.calls_returns_twice = true;
      }
      if (idx > 0 && insn.pattern.op == RtlOp::kSet && insn.pattern.children.size() == 2 &&
          insn.pattern.children[0].op == RtlOp::kMem &&
          insn.pattern.children[0].children.size() == 1 &&
          insn.pattern.children[1].op == RtlOp::kReg &&
          !insn.pattern.children[1].IsArgPointerReg()) {
        const RtlExpr& prev_pat = blk_insns[idx - 1].pattern;
        if (prev_pat.op == RtlOp::kParallel && !IsMipsMatchScratchParallel(prev_pat)) {
          const int store_r = insn.pattern.children[1].RegNo();
          const RtlMachineMode store_m = insn.pattern.children[1].mode;
          bool matches_clobber = false;
          for (const RtlExpr& ch : prev_pat.children) {
            if (ch.op == RtlOp::kClobber && ch.children.size() == 1 &&
                ch.children[0].op == RtlOp::kReg && !ch.children[0].IsArgPointerReg() &&
                ch.children[0].RegNo() == store_r && ch.children[0].mode == store_m) {
              matches_clobber = true;
              break;
            }
          }
          if (matches_clobber) {
            const std::optional<int64_t> off =
                ExtractMipsStackSlotOffset(insn.pattern.children[0].children[0],
                                           frame_pointer_needed, layout.starting_frame_offset);
            if (off.has_value() && *off < pre_caller_save_top) {
              const int s = static_cast<int>((*off - layout.starting_frame_offset) / 8);
              if (s >= 0 && s < num_slots) {
                st.slots[s].is_parallel_clobber_output_reload = true;
              }
            }
          }
        }
      }
      if (parsed_flags.opt_level <= 0) {
        if (!layout.gp64 && idx > 0 && insn.pattern.op == RtlOp::kSet &&
            insn.pattern.children.size() == 2 && insn.pattern.children[0].op == RtlOp::kMem &&
            insn.pattern.children[0].mode == RtlMachineMode::kDi &&
            insn.pattern.children[0].children.size() == 1 &&
            insn.pattern.children[1].op == RtlOp::kReg &&
            !insn.pattern.children[1].IsArgPointerReg() &&
            insn.pattern.children[1].mode == RtlMachineMode::kDi) {
          const int store_r = insn.pattern.children[1].RegNo();
          auto is_di_mult_into = [](const RtlExpr& pat, int dst_r) {
            return pat.op == RtlOp::kParallel && !pat.children.empty() && pat.children[0].IsSet() &&
                   pat.children[0].children.size() == 2 &&
                   pat.children[0].children[0].op == RtlOp::kReg &&
                   !pat.children[0].children[0].IsArgPointerReg() &&
                   pat.children[0].children[0].mode == RtlMachineMode::kDi &&
                   pat.children[0].children[0].RegNo() == dst_r &&
                   pat.children[0].children[1].op == RtlOp::kMult;
          };
          bool from_mulsidi3 = is_di_mult_into(blk_insns[idx - 1].pattern, store_r);
          if (!from_mulsidi3 && idx >= 2 && blk_insns[idx - 1].pattern.IsSet() &&
              blk_insns[idx - 1].pattern.children.size() == 2 &&
              blk_insns[idx - 1].pattern.children[0].op == RtlOp::kReg &&
              !blk_insns[idx - 1].pattern.children[0].IsArgPointerReg() &&
              blk_insns[idx - 1].pattern.children[0].RegNo() == store_r &&
              blk_insns[idx - 1].pattern.children[1].op == RtlOp::kReg &&
              !blk_insns[idx - 1].pattern.children[1].IsArgPointerReg()) {
            from_mulsidi3 = is_di_mult_into(blk_insns[idx - 2].pattern,
                                            blk_insns[idx - 1].pattern.children[1].RegNo());
          }
          if (from_mulsidi3) {
            const std::optional<int64_t> off =
                ExtractMipsStackSlotOffset(insn.pattern.children[0].children[0],
                                           frame_pointer_needed, layout.starting_frame_offset);
            if (off.has_value() && *off < pre_caller_save_top) {
              const int s = static_cast<int>((*off - layout.starting_frame_offset) / 8);
              if (s >= 0 && s < num_slots) {
                st.slots[s].o0_is_mulsidi3_slot = true;
              }
            }
          }
        }
        if (const int o0_md_hr =
                DetectO0MdSecondarySpillHr(blk_insns, idx, reg_renumber, layout.gp64);
            o0_md_hr >= 64) {
          const std::optional<int64_t> off =
              ExtractMipsStackSlotOffset(insn.pattern.children[0].children[0], frame_pointer_needed,
                                         layout.starting_frame_offset);
          if (off.has_value() && *off < pre_caller_save_top) {
            const int s = static_cast<int>((*off - layout.starting_frame_offset) / 8);
            if (s >= 0 && s < num_slots) {
              ++st.slots[s].o0_md_secondary_store_count;
              st.slots[s].o0_md_secondary_spill_hrs.insert(o0_md_hr);
            }
          }
        }
        if (IsCallPattern(insn.pattern)) {
          st.o0_call_suids.push_back(current_suid);
        }
        if (IsMipsMatchScratchParallel(insn.pattern)) {
          for (size_t k = 1; k < insn.pattern.children.size(); ++k) {
            const RtlExpr& elem = insn.pattern.children[k];
            if (elem.op == RtlOp::kClobber && elem.children.size() == 1 &&
                elem.children[0].op == RtlOp::kReg && !elem.children[0].IsArgPointerReg()) {
              const int ch_hr = EffectiveHardReg(elem.children[0].RegNo(), reg_renumber);
              if (ch_hr >= 0 && ch_hr < kFirstPseudoRegister) {
                const int nw = std::max(
                    1, MipsHardRegNregs(ch_hr, elem.children[0].mode, layout.gp64, layout.fp64));
                for (int w = 0; w < nw && ch_hr + w < kFirstPseudoRegister; ++w) {
                  st.o0_match_scratch_clobber_hrs.insert(ch_hr + w);
                }
              }
            }
          }
        }
      }
      auto record_regs = [&](const RtlExpr& root) {
        root.Visit([&](const RtlExpr& n) {
          if (n.op == RtlOp::kReg && !n.IsArgPointerReg()) {
            const int r = n.RegNo();
            if (r >= kFirstPseudoRegister) {
              if (parsed_flags.opt_level <= 0) {
                auto [it, inserted] =
                    st.o0_pseudo_suids.emplace(r, std::make_pair(current_suid, current_suid));
                if (!inserted) {
                  it->second.first = std::min(it->second.first, current_suid);
                  it->second.second = std::max(it->second.second, current_suid);
                }
              }
              if (n.mode != RtlMachineMode::kNone) {
                auto mit = st.seen_pseudo_modes.find(r);
                if (mit == st.seen_pseudo_modes.end() ||
                    MipsModeByteSize(n.mode) > MipsModeByteSize(mit->second)) {
                  st.seen_pseudo_modes[r] = n.mode;
                }
              }
            } else if (r >= 0 && r < kFirstPseudoRegister) {
              const int nw = std::max(1, MipsHardRegNregs(r, n.mode, layout.gp64, layout.fp64));
              for (int w = 0; w < nw && r + w < kFirstPseudoRegister; ++w) {
                if (parsed_flags.opt_level <= 0) {
                  st.o0_hr_intervals[r + w].emplace_back(current_suid, current_suid);
                } else {
                  st.o1_used_hrs.insert(r + w);
                }
              }
            }
          }
        });
      };
      record_regs(insn.pattern);
      for (const RtlExpr& fu : insn.call_fusage) {
        record_regs(fu);
      }
      analyze_expr(blk_idx, idx, insn.pattern, /*in_reg_note=*/false, /*is_liveness_note=*/false,
                   /*is_equiv_note=*/false, &insn);
      for (const RtlRegNote& note : insn.reg_notes) {
        const bool is_live_note =
            (note.kind == RtlMachineMode::kRegDead || note.kind == RtlMachineMode::kRegUnused);
        const bool is_equiv_note = (note.kind == RtlMachineMode::kRegEquiv);
        analyze_expr(blk_idx, idx, note.datum, /*in_reg_note=*/true, is_live_note, is_equiv_note,
                     /*enclosing_insn=*/nullptr);
      }
      for (const RtlExpr& fu : insn.call_fusage) {
        analyze_expr(blk_idx, idx, fu, /*in_reg_note=*/false, /*is_liveness_note=*/false,
                     /*is_equiv_note=*/false, /*enclosing_insn=*/nullptr);
      }
    }
  }

  for (int s = 0; s < num_slots; ++s) {
    // Mirrors `reload1.c:2928-2970`: any `SUBREG` access of a spilled `DImode`
    // pseudo emits `(use (mem:DI slot_base))` or accesses `(mem:DI slot_base)`
    // directly; two bare `SImode` slots with zero `DImode` mentions are
    // independent 4-byte stack variables, not one spilled `DImode` pseudo.
    if ((st.slots[s].saw_non_bigend_sub_offset && MipsModeByteSize(st.slots[s].mode) < 8) ||
        (st.slots[s].mode == RtlMachineMode::kDi && !st.slots[s].saw_explicit_di_mem)) {
      st.slots[s].invalidated = true;
    }
  }
  return st;
}

void ValidateSpillCandidateSlotsByOptLevel(const ParsedCompilerFlags& parsed_flags,
                                           const MipsReloadFrameLayout& layout,
                                           bool frame_pointer_needed,
                                           const absl::flat_hash_map<int, int>& reg_renumber,
                                           SpillSlotScanState* st) {
  const int num_slots = static_cast<int>(st->slots.size());
  if (parsed_flags.opt_level > 0) {
    // Mirrors `global.c:962-982` (`find_reg`) and `reload1.c:658, 1917`: at
    // `-O1+`, a pre-existing `stmt.c` local stack slot accessed exclusively by
    // regular allocated pseudos (no raw hard-reg/reload-scratch accesses, no
    // `REG_DEAD (mem slot)` liveness notes) cannot be a `reload` spill slot if
    // a callee-saved register in that slot's register bank is completely unused
    // across the entire function.
    for (const auto& [p, hr] : reg_renumber) {
      if (p < kFirstPseudoRegister || hr < 0 || hr >= kFirstPseudoRegister) {
        continue;
      }
      const auto mit = st->seen_pseudo_modes.find(p);
      const RtlMachineMode pm =
          (mit != st->seen_pseudo_modes.end()) ? mit->second : RtlMachineMode::kSI;
      const int nw = std::max(1, MipsHardRegNregs(hr, pm, layout.gp64, layout.fp64));
      for (int w = 0; w < nw && hr + w < kFirstPseudoRegister; ++w) {
        st->o1_used_hrs.insert(hr + w);
      }
    }
    uint64_t o1_used_hrs_mask = 0;
    for (int hr : st->o1_used_hrs) {
      if (hr >= 0 && hr < 64) {
        o1_used_hrs_mask |= (uint64_t{1} << hr);
      }
    }
    auto has_unused_cs_for_mode = [&](RtlMachineMode m) -> bool {
      return !st->calls_returns_twice &&
             HasUnusedMipsCalleeSavedRegForMode(m, layout.gp64, layout.fp64, o1_used_hrs_mask);
    };
    auto has_unused_call_used_for_mode = [&](RtlMachineMode m) -> bool {
      if (IsFloatingPointMode(m)) {
        const int nw = std::max(1, MipsHardRegNregs(32, m, layout.gp64, layout.fp64));
        for (int r = 32; r <= 50; r += 2) {
          bool free_all = true;
          for (int w = 0; w < nw; ++w) {
            if (st->o1_used_hrs.contains(r + w)) {
              free_all = false;
              break;
            }
          }
          if (free_all) {
            return true;
          }
        }
        return false;
      }
      const int nw = std::max(1, MipsHardRegNregs(2, m, layout.gp64, layout.fp64));
      const int step = (nw == 2) ? 2 : 1;
      for (int r = 2; r + nw - 1 <= 15; r += step) {
        bool free_all = true;
        for (int w = 0; w < nw; ++w) {
          if (st->o1_used_hrs.contains(r + w)) {
            free_all = false;
            break;
          }
        }
        if (free_all) {
          return true;
        }
      }
      for (int r = 24; r + nw - 1 <= 25; r += step) {
        bool free_all = true;
        for (int w = 0; w < nw; ++w) {
          if (st->o1_used_hrs.contains(r + w)) {
            free_all = false;
            break;
          }
        }
        if (free_all) {
          return true;
        }
      }
      return false;
    };
    for (int s = 0; s < num_slots; ++s) {
      if (!st->slots[s].invalidated && st->slots[s].has_unnoted_exit_direct_read &&
          !st->slots[s].has_liveness_note) {
        st->slots[s].invalidated = true;
        continue;
      }
      // Mirrors `local-alloc.c:2158-2182` (`find_free_reg`) and
      // `global.c:962-988` (`find_reg`): neither allocator assigns a
      // non-call-crossing single-block pseudo to a callee-saved register while
      // a call-used register in the same bank is completely unused, proving
      // such an access is an `InvertAlterReg`-lifted callee-saved reload
      // scratch (`reload1.c:3690-3711`).
      const bool has_lifted_cs_scratch = st->slots[s].has_non_call_crossing_cs_scratch &&
                                         has_unused_call_used_for_mode(st->slots[s].mode);
      if (st->slots[s].invalidated || !st->slots[s].has_access || st->slots[s].has_liveness_note ||
          st->slots[s].is_parallel_clobber_output_reload ||
          st->slots[s].has_hard_reg_or_scratch_access || has_lifted_cs_scratch ||
          st->slots[s].has_other_bank_reg_access) {
        continue;
      }
      if (has_unused_cs_for_mode(st->slots[s].mode)) {
        st->slots[s].invalidated = true;
      }
    }
  } else {
    for (const auto& [p, span] : st->o0_pseudo_suids) {
      const auto ren_it = reg_renumber.find(p);
      if (ren_it == reg_renumber.end() || ren_it->second < 0 ||
          ren_it->second >= kFirstPseudoRegister) {
        continue;
      }
      const int hr = ren_it->second;
      const auto mit = st->seen_pseudo_modes.find(p);
      const RtlMachineMode pm =
          (mit != st->seen_pseudo_modes.end()) ? mit->second : RtlMachineMode::kSI;
      const int nw = std::max(1, MipsHardRegNregs(hr, pm, layout.gp64, layout.fp64));
      for (int w = 0; w < nw && hr + w < kFirstPseudoRegister; ++w) {
        st->o0_hr_intervals[hr + w].push_back(span);
      }
    }
    auto hr_busy_in = [&](int hr, int lo, int hi) {
      for (const auto& [a, b] : st->o0_hr_intervals[hr]) {
        if (a <= hi && lo <= b) {
          return true;
        }
      }
      return false;
    };
    absl::btree_map<std::pair<int, int>, int> last_o0_spill_slot_by_hr_size;
    for (int s = 0; s < num_slots; ++s) {
      if (st->slots[s].invalidated || !st->slots[s].has_access) {
        continue;
      }
      // Write-only output reload of a spilled non-`match_scratch` `PARALLEL`
      // `(clobber (reg))` operand (`reload1.c:6237-6315`) has only a store and
      // zero loads; always recognize it as a spilled pseudo slot.
      if (st->slots[s].is_parallel_clobber_output_reload && st->slots[s].access_count == 1 &&
          st->slots[s].has_store && !st->slots[s].has_load) {
        continue;
      }
      // Leave `-O0` `DImode` top-of-frame `mulsidi3` spills to
      // `FoldO0Mulsidi3TopStackSpills`, and require both a store and load.
      if (!st->slots[s].has_store || !st->slots[s].has_load || st->slots[s].o0_is_mulsidi3_slot) {
        st->slots[s].invalidated = true;
        continue;
      }
      const int lo = st->slots[s].first_suid;
      const int hi = st->slots[s].last_suid;
      bool crosses_call = false;
      for (int c_suid : st->o0_call_suids) {
        if (lo < c_suid && c_suid < hi) {
          crosses_call = true;
          break;
        }
      }
      // Per `reload1.c:2363-2401, 3445-3508` (`alter_reg`, `spill_hard_reg`)
      // and `config/mips/mips.h` (`SECONDARY_OUTPUT_RELOAD_CLASS(MD_REGS)`),
      // when every store to a `-O0` stack slot is an `MD` (`64 hi`/`65 lo`) ->
      // GPR -> `slot` secondary output reload, attribute the slot to `md_hr`
      // rather than its secondary reload GPR (and never invalidate it for
      // having free non-MD GPRs).
      const bool proven_o0_md_secondary_spill_slot =
          st->slots[s].o0_all_plain_reg_moves && st->slots[s].o0_store_count > 0 &&
          st->slots[s].o0_md_secondary_store_count == st->slots[s].o0_store_count &&
          st->slots[s].o0_md_secondary_spill_hrs.size() == 1;
      if (proven_o0_md_secondary_spill_slot) {
        // `64 hi` and `65 lo` are `CALL_USED_REGISTERS`
        // (`config/mips/mips.h:1203-1210`), so `stupid_find_reg`
        // (`stupid.c:340-341`) never assigns them across a call. Keep a
        // call-crossing slot valid as an unallocated `reload1.c:658` pre-spill.
        if (!crosses_call) {
          const int md_hr = *st->slots[s].o0_md_secondary_spill_hrs.begin();
          last_o0_spill_slot_by_hr_size[{md_hr, MipsModeByteSize(st->slots[s].mode)}] = s;
        }
        continue;
      }
      // Per `reload1.c:2363-2401, 2441-2450, 3450` (`alter_reg`,
      // `spill_hard_reg`) and `stupid.c:340-341`, at `-O0` (`global == 0`), any
      // hard register appearing in a `match_scratch` `PARALLEL` clobber had all
      // pseudos allocated to it spilled into one shared `spill_stack_slot[hr]`.
      // However, `stupid_find_reg` never assigns a call-crossing pseudo to a
      // call-used hard register (`call_used_reg_set`), so call-crossing slots
      // accessed via a call-used spill reg remain unallocated `reload1.c:658`
      // pre-spills.
      const bool proven_o0_spill_hard_reg_slot =
          st->slots[s].o0_all_plain_reg_moves && !st->slots[s].o0_access_hrs.empty() &&
          std::all_of(st->slots[s].o0_access_hrs.begin(), st->slots[s].o0_access_hrs.end(),
                      [&](int h) { return st->o0_match_scratch_clobber_hrs.contains(h); });
      if (proven_o0_spill_hard_reg_slot) {
        const int hr = *st->slots[s].o0_access_hrs.begin();
        const bool hr_call_used =
            (hr >= 2 && hr <= 15) || hr == 24 || hr == 25 || (hr >= 32 && hr <= 51);
        if (!(crosses_call && hr_call_used)) {
          last_o0_spill_slot_by_hr_size[{hr, MipsModeByteSize(st->slots[s].mode)}] = s;
        }
        continue;
      }
      const bool is_fp = IsFloatingPointMode(st->slots[s].mode);
      const bool is_gp32_di = !layout.gp64 && st->slots[s].mode == RtlMachineMode::kDI;
      bool all_eligible_busy = true;
      if (is_fp) {
        const int r_begin = crosses_call ? 52 : 32;
        for (int r = r_begin; r <= 62; r += 2) {
          if (!hr_busy_in(r, lo, hi)) {
            all_eligible_busy = false;
            break;
          }
        }
      } else if (is_gp32_di) {
        // Mirrors `stupid.c:340-397` (`stupid_find_reg`) and
        // `config/mips/mips.h:1273` (`HARD_REGNO_MODE_OK`): on `-mgp32`,
        // `DImode` GPRs require an even-aligned consecutive pair `(r, r+1)`.
        const int r_begin = crosses_call ? 16 : 2;
        const int r_end = crosses_call ? 22 : 24;
        for (int r = r_begin; r <= r_end; r += 2) {
          if (!hr_busy_in(r, lo, hi) && !hr_busy_in(r + 1, lo, hi)) {
            all_eligible_busy = false;
            break;
          }
        }
      } else {
        if (crosses_call) {
          for (int r = 16; r <= 23; ++r) {
            if (!hr_busy_in(r, lo, hi)) {
              all_eligible_busy = false;
              break;
            }
          }
          if (all_eligible_busy && !frame_pointer_needed && !hr_busy_in(30, lo, hi)) {
            all_eligible_busy = false;
          }
        } else {
          for (int r = 2; r <= 25; ++r) {
            if (!hr_busy_in(r, lo, hi)) {
              all_eligible_busy = false;
              break;
            }
          }
        }
      }
      if (!all_eligible_busy) {
        st->slots[s].invalidated = true;
      }
    }
    for (const auto& [hr_size, last_s] : last_o0_spill_slot_by_hr_size) {
      st->slots[last_s].o0_spill_hard_reg = hr_size.first;
    }
  }

  for (int s = st->min_escaped_slot; s < num_slots; ++s) {
    if (st->slots[s].has_store && !st->slots[s].has_load && !st->slots[s].has_liveness_note &&
        !st->slots[s].is_parallel_clobber_output_reload) {
      st->slots[s].invalidated = true;
    }
  }
}

bool IsHardRegRangeDeadAfterInsn(
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks,
    const std::vector<RtlBasicBlock>& rpo_blocks, size_t block_idx,
    const std::vector<RtlPatternAndNotes>& cur_insns, size_t after_idx,
    const std::vector<bool>* cur_dropped, int start_hr, int nwords,
    const absl::flat_hash_map<int, int>& reg_renumber, bool gp64, bool fp64,
    bool check_implicit_return_regs = true);

// Mirrors `reload1.c:2910-2934` (`eliminate_regs`, `case SUBREG`),
// `reload.c:find_reloads` (`RELOAD_FOR_OUTPUT` on `mov*` `=d,m` alternatives),
// and `reload1.c:5641-5920` (`emit_reload_insns`): when a pre-reload scalar
// store `(set (mem:M dst) (reg:M p_sp))` or `(set (mem:M dst) (subreg:M (reg:W
// p_sp) off))` has a spilled source pseudo `p_sp`, `eliminate_regs` replaces
// the source with the spill-slot `MEM` and `reload` pushes `RELOAD_FOR_OUTPUT`
// on the destination `MEM`, emitting:
//   `k`:   `(set (reg:M r_rel) <spilled_src>)` (retaining original `REG_NOTES`)
//   `k+1`: `(set (mem:M dst) (reg:M r_rel))`   (empty `REG_NOTES` at `-O1+`)
// After Pass 3 restores `<spilled_src>` to the reconstructed spilled pseudo (or
// `SUBREG` thereof), fold the dead reload scratch `r_rel` back into the single
// store `(set (mem:M dst) <spilled_src>)`.
void FoldSpilledMemToMemOutputReloadsAcrossCfg(
    int opt_level, const MipsReloadFrameLayout& layout,
    const std::vector<RtlBasicBlock>& rpo_blocks, const absl::flat_hash_map<int, int>& reg_renumber,
    const absl::flat_hash_map<int, PseudoUseSummary>& summaries,
    const absl::flat_hash_set<int>& reconstructed_pseudos,
    std::vector<std::vector<RtlPatternAndNotes>>* all_parsed_blocks,
    absl::flat_hash_set<int>* reversed_reload_regs, absl::flat_hash_set<int>* proven_spill_regs,
    absl::flat_hash_set<int>* folded_scratch_pseudos,
    absl::flat_hash_set<int>* target_note_pseudos) {
  if (all_parsed_blocks == nullptr || reconstructed_pseudos.empty()) {
    return;
  }
  for (size_t b = 0; b < all_parsed_blocks->size(); ++b) {
    auto& insns = (*all_parsed_blocks)[b];
    if (insns.size() < 2) {
      continue;
    }
    std::vector<bool> drop(insns.size(), false);
    for (size_t k = 0; k + 1 < insns.size(); ++k) {
      if (drop[k] || drop[k + 1]) {
        continue;
      }
      const RtlPatternAndNotes& load_pn = insns[k];
      const RtlPatternAndNotes& store_pn = insns[k + 1];
      if (load_pn.pattern.op != RtlOp::kSet || load_pn.pattern.children.size() != 2 ||
          store_pn.pattern.op != RtlOp::kSet || store_pn.pattern.children.size() != 2) {
        continue;
      }
      const RtlExpr& rel_dst = load_pn.pattern.children[0];
      const RtlExpr& spilled_src = load_pn.pattern.children[1];
      const RtlExpr& mem_dst = store_pn.pattern.children[0];
      const RtlExpr& rel_src = store_pn.pattern.children[1];
      if (rel_dst.op != RtlOp::kReg || rel_dst.IsArgPointerReg() || rel_dst.flags.Any() ||
          spilled_src.mode != rel_dst.mode || mem_dst.op != RtlOp::kMem ||
          mem_dst.mode != rel_dst.mode || rel_src.op != RtlOp::kReg || rel_src.IsArgPointerReg() ||
          rel_src.RegNo() != rel_dst.RegNo() || rel_src.mode != rel_dst.mode) {
        continue;
      }
      const bool spilled_src_is_reg_or_subreg =
          spilled_src.IsReg() ||
          (spilled_src.op == RtlOp::kSubreg && spilled_src.children.size() == 1 &&
           spilled_src.children[0].IsReg());
      if (!spilled_src_is_reg_or_subreg) {
        continue;
      }
      const int sp_base = SpilledExprBaseRegNo(spilled_src);
      if (sp_base < kFirstPseudoRegister || !reconstructed_pseudos.contains(sp_base)) {
        continue;
      }
      if (opt_level > 0 && !store_pn.reg_notes.empty()) {
        continue;
      }
      bool has_equiv_note = false;
      for (const RtlRegNote& note : load_pn.reg_notes) {
        if (note.kind == RtlMachineMode::kRegEquiv || note.kind == RtlMachineMode::kRegEqual) {
          has_equiv_note = true;
          break;
        }
      }
      if (has_equiv_note) {
        continue;
      }
      const int r_rel = rel_dst.RegNo();
      const bool is_hard_rel = (r_rel < kFirstPseudoRegister);
      int eff_hr = -1;
      if (is_hard_rel) {
        eff_hr = r_rel;
      } else {
        if (!IsSingleBlockScratchPseudo(r_rel, b, reg_renumber, summaries)) {
          continue;
        }
        const auto sit = summaries.find(r_rel);
        if (sit == summaries.end() || sit->second.def_count != 1 || sit->second.use_count != 1) {
          continue;
        }
        eff_hr = EffectiveHardReg(r_rel, reg_renumber);
      }
      if (eff_hr < 2 || eff_hr >= kFirstPseudoRegister || eff_hr == 28 ||
          eff_hr == kStackPointerRegnum || eff_hr == kFramePointerRegnum ||
          eff_hr == kReturnAddressRegnum) {
        continue;
      }
      const int nw = std::max(1, MipsHardRegNregs(eff_hr, rel_dst.mode, layout.gp64, layout.fp64));
      bool addr_overlaps_rel = false;
      mem_dst.Visit([&](const RtlExpr& n) {
        if (addr_overlaps_rel || !n.IsReg() || n.IsArgPointerReg()) {
          return;
        }
        if (n.RegNo() == r_rel) {
          addr_overlaps_rel = true;
          return;
        }
        const int nhr = EffectiveHardReg(n.RegNo(), reg_renumber);
        if (nhr < 0) {
          return;
        }
        const int nnw = std::max(1, MipsHardRegNregs(nhr, n.mode, layout.gp64, layout.fp64));
        if (nhr < eff_hr + nw && eff_hr < nhr + nnw) {
          addr_overlaps_rel = true;
        }
      });
      if (addr_overlaps_rel) {
        continue;
      }
      if (is_hard_rel) {
        if (!IsHardRegRangeDeadAfterInsn(*all_parsed_blocks, rpo_blocks, b, insns, k + 1, &drop,
                                         eff_hr, nw, reg_renumber, layout.gp64, layout.fp64,
                                         /*check_implicit_return_regs=*/true)) {
          continue;
        }
      } else {
        bool later_use = false;
        for (size_t m = k + 2; m < insns.size(); ++m) {
          if (!drop[m] && insns[m].pattern.ContainsReg(r_rel)) {
            later_use = true;
            break;
          }
        }
        if (later_use) {
          continue;
        }
      }

      insns[k].pattern.children[0] = store_pn.pattern.children[0];
      drop[k + 1] = true;
      for (int w = 0; w < nw; ++w) {
        if (reversed_reload_regs != nullptr) {
          reversed_reload_regs->insert(eff_hr + w);
        }
        if (proven_spill_regs != nullptr) {
          proven_spill_regs->insert(eff_hr + w);
        }
      }
      if (!is_hard_rel && folded_scratch_pseudos != nullptr) {
        folded_scratch_pseudos->insert(r_rel);
      }
      if (target_note_pseudos != nullptr) {
        target_note_pseudos->insert(sp_base);
      }
    }
    if (std::any_of(drop.begin(), drop.end(), [](bool d) { return d; })) {
      std::vector<RtlPatternAndNotes> kept;
      kept.reserve(insns.size());
      for (size_t k = 0; k < insns.size(); ++k) {
        if (!drop[k]) {
          kept.push_back(std::move(insns[k]));
        }
      }
      insns = std::move(kept);
    }
  }
}

SpillReversalOutcome ReconstructSpilledPseudosAcrossCfg(
    const std::vector<RtlBasicBlock>& rpo_blocks, const ParsedCompilerFlags& parsed_flags,
    const MipsReloadFrameLayout& layout, bool frame_pointer_needed, int64_t pre_caller_save_top,
    int64_t cs_slot_lo, int64_t cs_slot_hi, absl::flat_hash_map<int, int>* reg_renumber_ptr,
    int* max_existing_regno, std::vector<std::vector<RtlPatternAndNotes>>* all_parsed_blocks,
    absl::flat_hash_set<int>* reversed_reload_regs, absl::flat_hash_set<int>* proven_spill_regs,
    absl::flat_hash_set<int>* folded_scratch_pseudos,
    absl::flat_hash_set<int>* target_note_pseudos) {
  SpillReversalOutcome outcome;
  outcome.pre_reload_frame_top = pre_caller_save_top;

  if (pre_caller_save_top <= layout.starting_frame_offset || reg_renumber_ptr == nullptr) {
    return outcome;
  }
  absl::flat_hash_map<int, int>& reg_renumber = *reg_renumber_ptr;

  absl::flat_hash_map<int, PseudoUseSummary> summaries =
      BuildPseudoUseSummaries(*all_parsed_blocks);

  // `alter_reg(p, -1)` allocates 8-byte `BIGGEST_ALIGNMENT` big-endian stack
  // slots at the top of the pre-`caller-save` frame (`rel_slot_base = 8 * k`,
  // accessed at `slot_base + (8 - ModeByteSize(M))`, `reload1.c:657-663,
  // 2331-2358`).
  const int64_t rel_top = pre_caller_save_top - layout.starting_frame_offset;
  if (rel_top < 8 || (rel_top % 8) != 0) {
    return outcome;
  }

  const int num_slots = static_cast<int>(rel_top / 8);
  SpillSlotScanState scan_state = ScanEightByteSpillSlotsAcrossCfg(
      rpo_blocks, num_slots, parsed_flags, layout, frame_pointer_needed, pre_caller_save_top,
      reg_renumber, summaries, *all_parsed_blocks);
  ValidateSpillCandidateSlotsByOptLevel(parsed_flags, layout, frame_pointer_needed, reg_renumber,
                                        &scan_state);
  const std::vector<EightByteSlotInfo>& slots = scan_state.slots;

  // Find the contiguous suffix `[non_invalidated_begin, num_slots)` of
  // 8-byte-aligned local slots not invalidated by pre-reload local aggregates,
  // address-taken variables, or non-big-endian-aligned accesses.
  int non_invalidated_begin = num_slots;
  while (non_invalidated_begin > 0 && !slots[non_invalidated_begin - 1].invalidated) {
    --non_invalidated_begin;
  }

  // If pre-reload local frame slots exist (`non_invalidated_begin > 0`, e.g.,
  // an address-taken local array whose base slot was invalidated above), any
  // contiguous unaccessed slots immediately above `non_invalidated_begin - 1`
  // stay in `pre_reload_frame_size` as upper elements of that local aggregate.
  // When `non_invalidated_begin == 0`, no RTL-referenced pre-reload local
  // aggregate exists and `[0, num_slots)` starts directly at
  // `starting_frame_offset` (see residual ambiguity #4 below).
  // If no slot in `[non_invalidated_begin, num_slots)` is actually accessed as a
  // spill (`!any_accessed_spill`), keep the entire unaccessed region in
  // `pre_reload_frame_size` (`frame_offset`) rather than synthesizing phantom
  // `alter_reg(i, -1)` (`reload1.c:658`) pseudos for dead local stack storage
  // (e.g., an unreferenced 32KB local buffer). Likewise, if a large contiguous
  // run of unaccessed 8-byte slots (`>= kMaxPlausiblePhantomGapSlots`, 128+
  // bytes) trails `last_accessed` or precedes spills (e.g. a large unreferenced
  // local array whose accesses were outside `[starting_frame_offset, +32767]`
  // or removed), keep everything through that unaccessed buffer in
  // `pre_reload_frame_size` instead of synthesizing hundreds/thousands of
  // phantom `alter_reg` pseudos.
  constexpr int kMaxPlausiblePhantomGapSlots = 16;
  int last_accessed = -1;
  for (int s = num_slots - 1; s >= non_invalidated_begin; --s) {
    if (slots[s].has_access) {
      last_accessed = s;
      break;
    }
  }
  if (last_accessed < 0 || (num_slots - 1 - last_accessed) >= kMaxPlausiblePhantomGapSlots) {
    if (last_accessed < 0 && num_slots > non_invalidated_begin) {
      outcome.unaccessed_top_slots = static_cast<size_t>(num_slots - non_invalidated_begin);
    }
    return outcome;
  }

  int first_spill_slot = non_invalidated_begin;
  // Advance past the last large contiguous unaccessed run before `last_accessed`.
  int unaccessed_run = 0;
  for (int s = non_invalidated_begin; s <= last_accessed; ++s) {
    if (!slots[s].has_access) {
      ++unaccessed_run;
    } else {
      if (unaccessed_run >= kMaxPlausiblePhantomGapSlots) {
        first_spill_slot = s;
      }
      unaccessed_run = 0;
    }
  }
  if (non_invalidated_begin > 0 || parsed_flags.opt_level <= 0) {
    while (first_spill_slot < num_slots && !slots[first_spill_slot].has_access) {
      ++first_spill_slot;
    }
  }
  if (first_spill_slot == num_slots) {
    return outcome;
  }

  // Across `[first_spill_slot, num_slots)`, allocate pseudo numbers in ascending
  // 8-byte slot order (`reload1.c:654-658` runs `alter_reg(i, -1)` in ascending
  // regno order before `reload1.c:663` and `setup_save_areas()` at `reload1.c:1446`).
  // Each accessed slot becomes a real spilled pseudo, and each unreferenced
  // 8-byte gap becomes a synthesized phantom spilled pseudo (`combine.c:56`
  // leaves `reg_n_refs > 0, reg_n_sets == 0` when `combine` eliminates all RTL
  // references to a temporary after `flow_analysis`, so under high register
  // pressure `local-alloc`/`global-alloc` leave `reg_renumber[p] == -1` and
  // `alter_reg(p, -1)` allocates an unused 8-byte slot).
  //
  // Structural distinction from iteration-0 `caller-save` (`setup_save_areas`,
  // `caller-save.c:224-227, 315`) unused slots:
  //   1. `alter_reg(p, -1)` runs BEFORE `setup_save_areas()`, so whenever any
  //      active caller-save `MEM` or call-crossing call-clobbered hard reg
  //      exists, `ReverseCallerSaveAcrossCfg` sets `pre_caller_save_top` at the
  //      base of the caller-save region, excluding unused `setup_save_areas()`
  //      slots above `pre_caller_save_top`.
  //   2. `setup_save_areas()` uses `align = 0` (4-byte GPR alignment) whereas
  //      `alter_reg(p, -1)` and `reload1.c:663` use 8-byte `BIGGEST_ALIGNMENT`,
  //      so any trailing 4-byte odd-GPR `setup_save_areas()` slot is stripped
  //      by `ReverseCallerSaveAcrossCfg`.
  //   3. Residual structural ambiguity (unused `caller-save` multiple-of-8 gap):
  //      if `flag_caller_saves` is active on a non-leaf function that exhausted
  //      all callee-saved regs (`global.c:1078-1094`), iteration 0
  //      `setup_save_areas()` allocated an exact multiple of 8 bytes (e.g., two
  //      4-byte GPRs), AND `reload` subsequently spilled *every* such
  //      call-clobbered hard reg onto rematerializable constants (leaving zero
  //      active caller-save `MEM`s and zero call-crossing call-clobbered hard
  //      regs in `.09.greg`), the resulting 8-byte unused frame gap is
  //      bit-for-bit indistinguishable in `.09.greg` from an unused `combine`
  //      phantom `alter_reg` slot and is attributed to a phantom spilled pseudo.
  //   4. Residual structural ambiguity (`non_invalidated_begin == 0` with an
  //      unreferenced local aggregate): when a function declares an unreferenced
  //      8-byte-aligned local aggregate at `starting_frame_offset` (e.g.,
  //      `char buf[8];` allocated by `stmt.c:expand_decl` -> `assign_stack_local`
  //      with zero RTL occurrences in `.08.lreg` and no invalidated local slot
  //      above it), `reload` preserves that unaccessed 8-byte frame gap
  //      identically to an unallocated phantom `alter_reg(p, -1)` pseudo slot.
  //      Both pre-images satisfy $f(g(x)) = x$ across `SubfunctionId::kReload`;
  //      `InvertReload` canonically attributes the gap to a phantom spilled
  //      pseudo (`frame_size_bytes == 0` plus phantom `p`), which upstream
  //      `InvertGlobalAlloc`..`InvertExpandDecl` must be aware of.
  int next_pseudo = std::max(kFirstPseudoRegister, *max_existing_regno + 1);
  absl::flat_hash_map<int64_t, RtlExpr> slot_to_pseudo;
  std::vector<std::pair<int, int>> o0_spill_hr_pseudos;
  for (int s = first_spill_slot; s < num_slots; ++s) {
    const int64_t slot_base = layout.starting_frame_offset + 8 * int64_t{s};
    // Skip the stripped `caller-save` interval `[cs_slot_lo, cs_slot_hi)`
    // (`reload1.c:1446`, `setup_save_areas`); never synthesize phantom
    // `alter_reg(i, -1)` pseudos for caller-save slots or unaccessed Zone-3
    // slots above `cs_slot_hi`.
    if (cs_slot_lo >= 0 && cs_slot_hi > cs_slot_lo && slot_base >= cs_slot_lo &&
        slot_base < cs_slot_hi) {
      continue;
    }
    const bool in_zone3 = (cs_slot_hi > 0 && slot_base >= cs_slot_hi);
    if (slots[s].has_access) {
      const int p = next_pseudo++;
      slot_to_pseudo.emplace(slots[s].exact_offset, RtlExpr::MakeReg(slots[s].mode, p));
      outcome.reconstructed_pseudos.insert(p);
      if (slots[s].o0_spill_hard_reg >= 0) {
        o0_spill_hr_pseudos.emplace_back(p, slots[s].o0_spill_hard_reg);
      }
      if (in_zone3) {
        outcome.zone3_spill_pseudos.push_back(Zone3SpillPseudo{
            .pseudo = p,
            .mode = slots[s].mode,
            .access_count = slots[s].access_count,
        });
      }
    } else if (!in_zone3 && parsed_flags.opt_level > 0) {
      const int p = next_pseudo++;
      outcome.phantom_pseudos.push_back(p);
      if (s > last_accessed) {
        ++outcome.trailing_phantom_count;
      }
    }
  }
  *max_existing_regno = std::max(*max_existing_regno, next_pseudo - 1);

  const int64_t min_spill_base = layout.starting_frame_offset + 8 * int64_t{first_spill_slot};
  DemoteMultiDefOrFallthroughSpillScratchPseudos(
      parsed_flags.opt_level, frame_pointer_needed, layout.gp64, layout.fp64, min_spill_base,
      pre_caller_save_top, summaries, slot_to_pseudo, &reg_renumber, all_parsed_blocks,
      folded_scratch_pseudos);
  // Pre-collect spilled pseudos that have at least one `SUBREG`/narrowed stack
  // `MEM` access across the CFG so `ReconstructSpilledPseudosInBlock` strips
  // only synthetic `reload1.c:2928-2934` `(use (mem:W slot))` insns.
  absl::flat_hash_set<int> pseudos_with_subreg_slot_access;
  for (const auto& blk_insns : *all_parsed_blocks) {
    for (const RtlPatternAndNotes& insn : blk_insns) {
      if (insn.pattern.op == RtlOp::kUse) {
        continue;
      }
      insn.pattern.Visit([&](const RtlExpr& node) {
        if (node.op != RtlOp::kMem && node.op != RtlOp::kSubreg) {
          return;
        }
        const std::optional<RtlExpr> m =
            MatchSpilledSlotPseudo(node, frame_pointer_needed, layout.gp64, min_spill_base,
                                   pre_caller_save_top, slot_to_pseudo);
        if (m.has_value() && m->op == RtlOp::kSubreg && !m->children.empty() &&
            m->children[0].IsPseudoReg()) {
          pseudos_with_subreg_slot_access.insert(m->children[0].RegNo());
        }
      });
    }
  }
  std::vector<FallthroughInheritedReload> fallthrough_reloads;
  for (size_t b = 0; b < all_parsed_blocks->size(); ++b) {
    bool can_fallthrough =
        (b > 0 && b < rpo_blocks.size() && !rpo_blocks[b].has_label &&
         std::find(rpo_blocks[b - 1].successors.begin(), rpo_blocks[b - 1].successors.end(), b) !=
             rpo_blocks[b - 1].successors.end());
    if (can_fallthrough && !(*all_parsed_blocks)[b - 1].empty()) {
      const RtlExpr& prev_last = (*all_parsed_blocks)[b - 1].back().pattern;
      if (IsControlFlowBoundaryPattern(prev_last) && !IsConditionalJumpPattern(prev_last)) {
        can_fallthrough = false;
      }
    }
    if (!can_fallthrough) {
      fallthrough_reloads.clear();
    } else if (!fallthrough_reloads.empty()) {
      ApplyFallthroughInheritedReloads(reg_renumber, layout.gp64, layout.fp64, &fallthrough_reloads,
                                       &(*all_parsed_blocks)[b]);
    }
    ReconstructSpilledPseudosInBlock(
        b, parsed_flags.opt_level, frame_pointer_needed, layout.gp64, layout.fp64,
        /*allow_pseudo_reload_reg=*/true, min_spill_base, pre_caller_save_top, reg_renumber,
        summaries, slot_to_pseudo, pseudos_with_subreg_slot_access, &(*all_parsed_blocks)[b],
        reversed_reload_regs, proven_spill_regs, folded_scratch_pseudos, target_note_pseudos,
        &fallthrough_reloads, &outcome.self_reused_output_orphans);
  }
  FoldSpilledMemToMemOutputReloadsAcrossCfg(
      parsed_flags.opt_level, layout, rpo_blocks, reg_renumber, summaries,
      outcome.reconstructed_pseudos, all_parsed_blocks, reversed_reload_regs, proven_spill_regs,
      folded_scratch_pseudos, target_note_pseudos);
  for (const auto& [base_p, hr] : o0_spill_hr_pseudos) {
    SplitDisjointSingleBlockSpillPseudoRanges(base_p, hr, all_parsed_blocks, &reg_renumber,
                                              max_existing_regno, &outcome.reconstructed_pseudos);
  }
  outcome.pre_reload_frame_top = min_spill_base;
  return outcome;
}

// At `-O0`, `InvertAlterReg::AssignUnoptimizedStackSlotPseudos` has already
// lifted spilled `$fp`-relative stack slots into unallocated pseudos
// (`reg_renumber[p] == -1`) and lifted reload scratch registers into
// single-block temporary pseudos (`reg_renumber[tmp] == spill_hr`). Fold
// input reloads `(set tmp p_unalloc) ; op(..., tmp, ...)` and output reloads
// `(set tmp RHS) ; (set p_unalloc tmp)` whenever `spill_hr` is not in
// `regs_explicitly_used` (`reload1.c:486, 3651-3660`, where MIPS forbids
// explicitly used hard registers as reload spill registers).
// Mirrors `reload.c:1661-1703` (`find_dummy_reload`): `reload` can reuse the
// consumer instruction's own output register (`OUT`) for an input reload even
// when `hr` is in `regs_explicitly_used` (e.g. `$a0 = 4`).
bool IsO0DummyOutputReuseInsn(const RtlExpr& next_pat, int p_tmp, int p_unalloc, int hr,
                              RtlMachineMode mode, const MipsReloadFrameLayout& layout,
                              const absl::flat_hash_map<int, int>& reg_renumber) {
  const int nw_chk = std::max(1, MipsHardRegNregs(hr, mode, layout.gp64, layout.fp64));
  auto matches_out_dst = [&](const RtlExpr& s) {
    if (s.op != RtlOp::kSet || s.children.size() != 2 || !s.children[0].IsPseudoReg() ||
        s.children[0].RegNo() == p_tmp || s.children[0].RegNo() == p_unalloc) {
      return false;
    }
    const int dhr = EffectiveHardReg(s.children[0].RegNo(), reg_renumber);
    if (dhr < 0) {
      return false;
    }
    const int dnw =
        std::max(1, MipsHardRegNregs(dhr, s.children[0].mode, layout.gp64, layout.fp64));
    return dhr <= hr && hr + nw_chk <= dhr + dnw;
  };
  if (next_pat.op == RtlOp::kSet) {
    return matches_out_dst(next_pat);
  }
  if (next_pat.op == RtlOp::kParallel) {
    for (const RtlExpr& ch : next_pat.children) {
      if (matches_out_dst(ch)) {
        return true;
      }
    }
  }
  return false;
}

// Per `reload1.c:2363-2401, 2441-2450, 3445-3508` (`alter_reg`, `spill_hard_reg`)
// and `stupid.c:340-341, 364-370`, at `-O0` (`global == 0`), all pseudos spilled
// from `hr` share one `spill_stack_slot[hr]` allocated after `reload1.c:658`'s
// pre-spilled slots, and `stupid_find_reg` never assigns a call-crossing pseudo
// to a call-used hard register (`call_used_reg_set`). Recovers both
// `match_scratch`-evicted occupants and pressure-evicted occupants where
// `[hr, hr + nw)` is empty across `[lo, hi]` while a strictly higher same-bank
// hard register `r > hr` IS occupied across `[lo, hi]`.
void RestoreO0SpillHardRegOccupants(
    const MipsReloadFrameLayout& layout, const absl::btree_set<int>& o0_match_scratch_clobber_hrs,
    const absl::btree_map<int, absl::btree_set<int>>& folded_unalloc_hrs,
    const absl::btree_map<int, int>& folded_unalloc_byte_size,
    const absl::flat_hash_set<int>* proven_spill_regs, int* max_existing_regno,
    std::vector<std::vector<RtlPatternAndNotes>>* all_blocks, RtlControlFlowGraph* out,
    absl::flat_hash_set<int>* reconstructed_pseudos = nullptr) {
  if (max_existing_regno == nullptr || folded_unalloc_hrs.empty()) {
    return;
  }
  absl::flat_hash_map<int, int>& reg_renumber = out->sideband.reg_renumber;
  std::vector<int> call_suids;
  absl::btree_map<int, std::pair<int, int>> unalloc_spans;
  absl::btree_map<int, std::pair<int, int>> alloc_pseudo_spans;
  absl::btree_map<int, RtlMachineMode> alloc_pseudo_modes;
  int suid = 0;
  for (const auto& blk : *all_blocks) {
    for (const RtlPatternAndNotes& pn : blk) {
      ++suid;
      if (IsCallPattern(pn.pattern)) {
        call_suids.push_back(suid);
      }
      pn.pattern.Visit([&](const RtlExpr& n) {
        if (!n.IsPseudoReg()) {
          return;
        }
        const int p = n.RegNo();
        if (folded_unalloc_hrs.contains(p)) {
          auto [it, inserted] = unalloc_spans.emplace(p, std::make_pair(suid, suid));
          if (!inserted) {
            it->second.first = std::min(it->second.first, suid);
            it->second.second = std::max(it->second.second, suid);
          }
        } else if (const auto rit = reg_renumber.find(p); rit != reg_renumber.end() &&
                                                          rit->second >= 0 &&
                                                          rit->second < kFirstPseudoRegister) {
          auto [it, inserted] = alloc_pseudo_spans.emplace(p, std::make_pair(suid, suid));
          if (!inserted) {
            it->second.first = std::min(it->second.first, suid);
            it->second.second = std::max(it->second.second, suid);
          }
          auto mit = alloc_pseudo_modes.find(p);
          if (mit == alloc_pseudo_modes.end() ||
              MipsModeByteSize(n.mode) > MipsModeByteSize(mit->second)) {
            alloc_pseudo_modes[p] = n.mode;
          }
        }
      });
    }
  }
  std::array<std::vector<std::pair<int, int>>, kFirstPseudoRegister> alloc_hr_spans;
  for (const auto& [p, span] : alloc_pseudo_spans) {
    const int hr = reg_renumber.at(p);
    const RtlMachineMode pm = alloc_pseudo_modes.at(p);
    const int nw = std::max(1, MipsHardRegNregs(hr, pm, layout.gp64, layout.fp64));
    for (int w = 0; w < nw && hr + w < kFirstPseudoRegister; ++w) {
      alloc_hr_spans[hr + w].push_back(span);
    }
  }
  auto alloc_hr_overlaps = [&](int hr, int lo, int hi) {
    for (const auto& [a, b] : alloc_hr_spans[hr]) {
      if (a <= hi && lo <= b) {
        return true;
      }
    }
    return false;
  };

  // Exclude `-O0` `MD_REGS` (`64 hi`/`65 lo`/`66 accum`) secondary spill slots
  // (`reload1.c:3442-3500` `spill_hard_reg(64/65)` -> `(set tmp 64/65) ;
  // (set p_unalloc tmp)`, or already folded into an `MD_REGS`-output `PARALLEL`
  // `smul*3_highpart` / `umul*3_highpart` / `mul*3_internal` / `*mulsidi3_*` /
  // `mad*` per `config/mips/mips.md:848-854, 912-918, 963-1147`, whose
  // clobbers may already be restored to `(scratch:...)` by
  // `RestoreO0MdScratchClobbers`): their reload GPR `tmp` may also appear in a
  // `match_scratch` clobber, so they must not be misattributed as GPR
  // `spill_stack_slot[hr]` occupants.
  absl::btree_set<int> md_secondary_spill_unalloc;
  for (const auto& blk : *all_blocks) {
    for (size_t i = 0; i < blk.size(); ++i) {
      const RtlExpr& p1 = blk[i].pattern;
      if (p1.op == RtlOp::kParallel && p1.children.size() >= 2 && p1.children.size() <= 3 &&
          p1.children[0].IsSet() && p1.children[0].SetDest().IsPseudoReg() &&
          folded_unalloc_hrs.contains(p1.children[0].SetDest().RegNo())) {
        bool all_tail_clobbers = true;
        for (size_t ci = 1; ci < p1.children.size(); ++ci) {
          if (p1.children[ci].op != RtlOp::kClobber) {
            all_tail_clobbers = false;
            break;
          }
        }
        const RtlExpr& rhs = p1.children[0].SetSrc();
        const bool is_md_output_rhs =
            rhs.op == RtlOp::kMult ||
            (rhs.op == RtlOp::kTruncate && rhs.children.size() == 1 &&
             rhs.children[0].op == RtlOp::kLshiftrt && !rhs.children[0].children.empty() &&
             rhs.children[0].children[0].op == RtlOp::kMult) ||
            (rhs.op == RtlOp::kPlus && rhs.children.size() == 2 &&
             rhs.children[0].op == RtlOp::kMult);
        if (all_tail_clobbers && is_md_output_rhs) {
          md_secondary_spill_unalloc.insert(p1.children[0].SetDest().RegNo());
        }
      }
      if (i == 0) {
        continue;
      }
      const RtlExpr& p0 = blk[i - 1].pattern;
      if (p0.IsSet() && p0.SetDest().IsReg() && !p0.SetDest().IsArgPointerReg() &&
          p0.SetSrc().IsReg() && !p0.SetSrc().IsArgPointerReg() && p1.IsSet() &&
          p1.SetDest().IsPseudoReg() && folded_unalloc_hrs.contains(p1.SetDest().RegNo()) &&
          p1.SetSrc().IsReg() && !p1.SetSrc().IsArgPointerReg() &&
          p1.SetSrc().RegNo() == p0.SetDest().RegNo()) {
        const int src_hr = EffectiveHardReg(p0.SetSrc().RegNo(), reg_renumber);
        if (src_hr >= 64 && src_hr <= 66) {
          md_secondary_spill_unalloc.insert(p1.SetDest().RegNo());
        }
      }
    }
  }

  absl::btree_map<std::pair<int, int>, int> last_unalloc_by_hr_size;
  struct PressureSpillCandidate {
    int p_unalloc = -1;
    int hr = -1;
    int nw = 1;
  };
  std::vector<PressureSpillCandidate> pressure_candidates;
  for (const auto& [p_unalloc, hrs] : folded_unalloc_hrs) {
    if (hrs.empty() || md_secondary_spill_unalloc.contains(p_unalloc)) {
      continue;
    }
    const int hr = *hrs.begin();
    const bool hr_call_used =
        (hr >= 2 && hr <= 15) || hr == 24 || hr == 25 || (hr >= 32 && hr <= 51);
    bool crosses_call = false;
    int lo = 0;
    int hi = -1;
    if (const auto sp_it = unalloc_spans.find(p_unalloc); sp_it != unalloc_spans.end()) {
      lo = sp_it->second.first;
      hi = sp_it->second.second;
      for (int cs : call_suids) {
        if (lo < cs && cs < hi) {
          crosses_call = true;
          break;
        }
      }
    }
    if (crosses_call && hr_call_used) {
      continue;
    }
    const auto sz_it = folded_unalloc_byte_size.find(p_unalloc);
    const int byte_size = (sz_it != folded_unalloc_byte_size.end()) ? sz_it->second : 4;
    const bool all_match_scratch_hrs =
        !o0_match_scratch_clobber_hrs.empty() && std::all_of(hrs.begin(), hrs.end(), [&](int h) {
          return o0_match_scratch_clobber_hrs.contains(h);
        });
    if (all_match_scratch_hrs) {
      last_unalloc_by_hr_size[{hr, byte_size}] = p_unalloc;
      continue;
    }
    if (hrs.size() == 1 && proven_spill_regs != nullptr && lo <= hi) {
      const bool is_fp = (hr >= 32 && hr < 64);
      const RtlMachineMode repr_mode = (byte_size > 4)
                                           ? (is_fp ? RtlMachineMode::kDf : RtlMachineMode::kDi)
                                           : (is_fp ? RtlMachineMode::kSf : RtlMachineMode::kSi);
      const int nw = std::max(1, MipsHardRegNregs(hr, repr_mode, layout.gp64, layout.fp64));
      if (!is_fp && !layout.gp64 && byte_size > 4 && (hr % 2) != 0) {
        continue;
      }
      bool all_proven_and_free = true;
      for (int w = 0; w < nw; ++w) {
        if (hr + w >= kFirstPseudoRegister || !proven_spill_regs->contains(hr + w) ||
            alloc_hr_overlaps(hr + w, lo, hi)) {
          all_proven_and_free = false;
          break;
        }
      }
      if (!all_proven_and_free) {
        continue;
      }
      bool has_higher_same_bank_occupant = false;
      const int bank_end = is_fp ? 64 : 31;
      for (int r = hr + nw; r < bank_end; ++r) {
        if (!is_fp && (r == 26 || r == 27 || r == 28 || r == 29)) {
          continue;
        }
        if (alloc_hr_overlaps(r, lo, hi)) {
          has_higher_same_bank_occupant = true;
          break;
        }
      }
      if (has_higher_same_bank_occupant) {
        pressure_candidates.push_back(
            PressureSpillCandidate{.p_unalloc = p_unalloc, .hr = hr, .nw = nw});
      }
    }
  }
  absl::btree_set<int> claimed_hrs;
  for (const auto& [hr_size, p_unalloc] : last_unalloc_by_hr_size) {
    const bool is_fp = (hr_size.first >= 32 && hr_size.first < 64);
    const RtlMachineMode repr_mode = (hr_size.second > 4)
                                         ? (is_fp ? RtlMachineMode::kDf : RtlMachineMode::kDi)
                                         : (is_fp ? RtlMachineMode::kSf : RtlMachineMode::kSi);
    const int nw =
        std::max(1, MipsHardRegNregs(hr_size.first, repr_mode, layout.gp64, layout.fp64));
    for (int w = 0; w < nw && hr_size.first + w < kFirstPseudoRegister; ++w) {
      claimed_hrs.insert(hr_size.first + w);
    }
    SplitDisjointSingleBlockSpillPseudoRanges(p_unalloc, hr_size.first, all_blocks, &reg_renumber,
                                              max_existing_regno, reconstructed_pseudos);
  }
  std::sort(pressure_candidates.begin(), pressure_candidates.end(),
            [](const PressureSpillCandidate& a, const PressureSpillCandidate& b) {
              return a.p_unalloc > b.p_unalloc;
            });
  for (const PressureSpillCandidate& cand : pressure_candidates) {
    bool busy = false;
    for (int w = 0; w < cand.nw; ++w) {
      if (claimed_hrs.contains(cand.hr + w)) {
        busy = true;
        break;
      }
    }
    if (busy) {
      continue;
    }
    for (int w = 0; w < cand.nw; ++w) {
      claimed_hrs.insert(cand.hr + w);
    }
    SplitDisjointSingleBlockSpillPseudoRanges(cand.p_unalloc, cand.hr, all_blocks, &reg_renumber,
                                              max_existing_regno, reconstructed_pseudos);
  }
  out->sideband.max_regno = std::max(out->sideband.max_regno, *max_existing_regno + 1);
}

// Mirrors `reload1.c:3965-3981, 5641-5920` (`reload_as_needed` /
// `emit_reload_insns`) at `-O0`: when an unallocated pseudo `p_unalloc` is
// updated in-place via a 3-insn load-RMW-store reload sequence
//   `(set p_tmp p_unalloc) ; (set p_tmp RHS(p_tmp)) ; (set p_unalloc p_tmp)`
// `InvertAlterReg` lifts the spill hard register into a `def_count == 2`
// single-block scratch pseudo `p_tmp`, which the single-def input/output
// folders skip. Fold the triple back to `(set p_unalloc RHS(p_unalloc))`.
void FoldO0UnallocatedRmwScratchReloads(
    const MipsReloadFrameLayout& layout, const absl::btree_set<int>& explicit_hard_regs,
    std::vector<std::vector<RtlPatternAndNotes>>* all_blocks,
    absl::flat_hash_map<int, int>* reg_renumber,
    absl::btree_map<int, absl::btree_set<int>>* folded_unalloc_hrs,
    absl::btree_map<int, int>* folded_unalloc_byte_size,
    absl::flat_hash_set<int>* reversed_reload_regs, absl::flat_hash_set<int>* proven_spill_regs,
    absl::flat_hash_set<int>* folded_scratch_pseudos) {
  auto is_unallocated_pseudo = [&](int regno) {
    if (regno < kFirstPseudoRegister) {
      return false;
    }
    const auto it = reg_renumber->find(regno);
    return it == reg_renumber->end() || it->second < 0;
  };
  auto is_valid_o0_spill_hr = [&](int hr, RtlMachineMode mode) {
    if (hr < 2 || hr >= 64 || hr == 28 || hr == kStackPointerRegnum || hr == kFramePointerRegnum ||
        hr == kReturnAddressRegnum) {
      return false;
    }
    const int nw = std::max(1, MipsHardRegNregs(hr, mode, layout.gp64, layout.fp64));
    for (int w = 0; w < nw; ++w) {
      if (explicit_hard_regs.contains(hr + w)) {
        return false;
      }
    }
    return true;
  };
  const int units_per_word = layout.gp64 ? 8 : 4;
  const absl::flat_hash_map<int, PseudoUseSummary> summaries = BuildPseudoUseSummaries(*all_blocks);
  for (size_t b = 0; b < all_blocks->size(); ++b) {
    std::vector<RtlPatternAndNotes>& insns = (*all_blocks)[b];
    if (insns.size() < 3) {
      continue;
    }
    std::vector<bool> drop(insns.size(), false);
    for (size_t i = 0; i + 2 < insns.size(); ++i) {
      if (drop[i] || drop[i + 1] || drop[i + 2]) {
        continue;
      }
      const RtlPatternAndNotes& ld_pn = insns[i];
      if (!ld_pn.reg_notes.empty() || ld_pn.pattern.op != RtlOp::kSet ||
          ld_pn.pattern.children.size() != 2) {
        continue;
      }
      const RtlExpr& ld_dst = ld_pn.pattern.children[0];
      const RtlExpr& ld_src = ld_pn.pattern.children[1];
      if (!ld_dst.IsPseudoReg() || ld_dst.flags.volatil || !ld_src.IsPseudoReg() ||
          ld_dst.mode != ld_src.mode || ld_dst.RegNo() == ld_src.RegNo() ||
          !is_unallocated_pseudo(ld_src.RegNo())) {
        continue;
      }
      const int p_tmp = ld_dst.RegNo();
      const int p_unalloc = ld_src.RegNo();
      const int hr = EffectiveHardReg(p_tmp, *reg_renumber);
      if (!is_valid_o0_spill_hr(hr, ld_dst.mode)) {
        continue;
      }
      const auto sum_it = summaries.find(p_tmp);
      if (sum_it == summaries.end() || sum_it->second.multi_block ||
          sum_it->second.only_block != b || sum_it->second.used_in_special_context ||
          sum_it->second.def_count != 2 || sum_it->second.use_count < 2) {
        continue;
      }
      RtlPatternAndNotes& rmw_pn = insns[i + 1];
      if (IsCallPattern(rmw_pn.pattern) || IsControlFlowBoundaryPattern(rmw_pn.pattern)) {
        continue;
      }
      RtlExpr* rmw_set = nullptr;
      if (rmw_pn.pattern.op == RtlOp::kSet && rmw_pn.pattern.children.size() == 2 &&
          rmw_pn.pattern.children[0].IsPseudoReg() && rmw_pn.pattern.children[0].RegNo() == p_tmp &&
          rmw_pn.pattern.children[0].mode == ld_dst.mode) {
        rmw_set = &rmw_pn.pattern;
      } else if (rmw_pn.pattern.op == RtlOp::kParallel && rmw_pn.pattern.children.size() >= 2 &&
                 rmw_pn.pattern.children[0].op == RtlOp::kSet &&
                 rmw_pn.pattern.children[0].children.size() == 2 &&
                 rmw_pn.pattern.children[0].children[0].IsPseudoReg() &&
                 rmw_pn.pattern.children[0].children[0].RegNo() == p_tmp &&
                 rmw_pn.pattern.children[0].children[0].mode == ld_dst.mode) {
        bool tail_ok = true;
        for (size_t ci = 1; ci < rmw_pn.pattern.children.size(); ++ci) {
          if (rmw_pn.pattern.children[ci].op != RtlOp::kClobber ||
              rmw_pn.pattern.children[ci].ContainsReg(p_tmp)) {
            tail_ok = false;
            break;
          }
        }
        if (tail_ok) {
          rmw_set = &rmw_pn.pattern.children[0];
        }
      }
      if (rmw_set == nullptr || !rmw_set->children[1].ContainsReg(p_tmp) ||
          rmw_set->children[1].op == RtlOp::kReg) {
        continue;
      }
      bool bad_note = false;
      for (const RtlRegNote& note : rmw_pn.reg_notes) {
        if (note.kind == RtlMachineMode::kRegEquiv || note.kind == RtlMachineMode::kRegLibcall ||
            note.kind == RtlMachineMode::kRegRetval || note.datum.ContainsReg(p_tmp)) {
          bad_note = true;
          break;
        }
      }
      if (bad_note) {
        continue;
      }
      const RtlPatternAndNotes& st_pn = insns[i + 2];
      if (!st_pn.reg_notes.empty() || st_pn.pattern.op != RtlOp::kSet ||
          st_pn.pattern.children.size() != 2 || !st_pn.pattern.children[0].IsPseudoReg() ||
          !st_pn.pattern.children[1].IsPseudoReg() ||
          st_pn.pattern.children[0].RegNo() != p_unalloc ||
          st_pn.pattern.children[1].RegNo() != p_tmp ||
          st_pn.pattern.children[0].mode != ld_dst.mode ||
          st_pn.pattern.children[1].mode != ld_dst.mode) {
        continue;
      }
      RtlExpr probe_rhs = rmw_set->children[1];
      int before_hits = 0;
      probe_rhs.Visit([&](const RtlExpr& n) {
        if (n.IsPseudoReg() && n.RegNo() == p_tmp) {
          ++before_hits;
        }
      });
      if (before_hits == 0 ||
          !ReplaceSpilledReadInPattern(&probe_rhs, p_tmp, ld_dst.mode, ld_src,
                                       /*allow_paradoxical_subreg=*/false, units_per_word)) {
        continue;
      }
      int after_hits = 0;
      probe_rhs.Visit([&](const RtlExpr& n) {
        if (n.IsPseudoReg() && n.RegNo() == p_tmp) {
          ++after_hits;
        }
      });
      if (after_hits != 0 || before_hits + 1 != sum_it->second.use_count) {
        continue;
      }
      rmw_set->children[0] = st_pn.pattern.children[0];
      rmw_set->children[1] = std::move(probe_rhs);
      RemoveDeadOrUnusedNotesForReg(&rmw_pn.reg_notes, p_tmp);
      drop[i] = true;
      drop[i + 2] = true;
      reg_renumber->erase(p_tmp);
      (*folded_unalloc_hrs)[p_unalloc].insert(hr);
      (*folded_unalloc_byte_size)[p_unalloc] =
          std::max((*folded_unalloc_byte_size)[p_unalloc], MipsModeByteSize(ld_dst.mode));
      const int nw = std::max(1, MipsHardRegNregs(hr, ld_dst.mode, layout.gp64, layout.fp64));
      for (int w = 0; w < nw; ++w) {
        if (reversed_reload_regs != nullptr) reversed_reload_regs->insert(hr + w);
        if (proven_spill_regs != nullptr) proven_spill_regs->insert(hr + w);
      }
      if (folded_scratch_pseudos != nullptr) folded_scratch_pseudos->insert(p_tmp);
    }
    if (std::any_of(drop.begin(), drop.end(), [](bool d) { return d; })) {
      std::vector<RtlPatternAndNotes> kept;
      kept.reserve(insns.size());
      for (size_t i = 0; i < insns.size(); ++i) {
        if (!drop[i]) {
          kept.push_back(std::move(insns[i]));
        }
      }
      insns = std::move(kept);
    }
  }
}

// Mirrors `config/mips/mips.md:407-412` (`adddi3_internal_1` matching
// constraint `"0"` on operand 1) and `reload.c:1313, 1624-1707, 2781-2788`
// (`push_reload` / `find_dummy_reload`): at `-O0 && !gp64`, when operand 1 of
// `adddi3_internal_1` is an unallocated `DImode` pseudo `p_unalloc`, `reload`
// reuses operand 0 (`p_out`) as a dummy reload register by emitting
// `(set (reg:DI p_out) (reg:DI p_unalloc))` immediately before
// `(parallel [(set (reg:DI p_out) (plus:DI (reg:DI p_out) op2)) (clobber c)])`.
// Folding restores `p_unalloc` into operand 1 and restores adjacency with
// preceding insns so `stupid_life_analysis` reproduces the `clobber` register.
void FoldO0DummyOutputSelfReuseReloads(const MipsReloadFrameLayout& layout,
                                       std::vector<std::vector<RtlPatternAndNotes>>* all_blocks,
                                       const absl::flat_hash_map<int, int>& reg_renumber) {
  if (layout.gp64 || all_blocks == nullptr) {
    return;
  }
  auto is_unallocated_pseudo = [&](int regno) {
    if (regno < kFirstPseudoRegister) {
      return false;
    }
    const auto it = reg_renumber.find(regno);
    return it == reg_renumber.end() || it->second < 0;
  };
  auto is_call_used_gpr = [](int hr) { return (hr >= 2 && hr <= 15) || hr == 24 || hr == 25; };

  for (auto& insns : *all_blocks) {
    if (insns.size() < 2) {
      continue;
    }
    std::vector<bool> drop(insns.size(), false);
    for (size_t i = 0; i + 1 < insns.size(); ++i) {
      if (drop[i] || !insns[i].reg_notes.empty() || insns[i].pattern.op != RtlOp::kSet ||
          insns[i].pattern.children.size() != 2) {
        continue;
      }
      const RtlExpr& dst = insns[i].pattern.children[0];
      const RtlExpr& src = insns[i].pattern.children[1];
      if (!dst.IsPseudoReg() || !src.IsPseudoReg() || dst.mode != RtlMachineMode::kDi ||
          src.mode != RtlMachineMode::kDi || dst.RegNo() == src.RegNo() ||
          !is_unallocated_pseudo(src.RegNo())) {
        continue;
      }
      const int p_out = dst.RegNo();
      const int out_hr = EffectiveHardReg(p_out, reg_renumber);
      if (out_hr < 2 || out_hr >= 32 || out_hr == 28 || out_hr == kStackPointerRegnum ||
          out_hr == kFramePointerRegnum || out_hr == kReturnAddressRegnum) {
        continue;
      }
      RtlExpr& next_pat = insns[i + 1].pattern;
      if (next_pat.op != RtlOp::kParallel || next_pat.children.size() != 2) {
        continue;
      }
      RtlExpr& main_set = next_pat.children[0];
      const RtlExpr& clob = next_pat.children[1];
      if (main_set.op != RtlOp::kSet || main_set.children.size() != 2 ||
          !main_set.children[0].IsPseudoReg() || main_set.children[0].RegNo() != p_out ||
          main_set.children[0].mode != RtlMachineMode::kDi ||
          main_set.children[1].op != RtlOp::kPlus ||
          main_set.children[1].mode != RtlMachineMode::kDi ||
          main_set.children[1].children.size() != 2 ||
          !main_set.children[1].children[0].IsPseudoReg() ||
          main_set.children[1].children[0].RegNo() != p_out ||
          main_set.children[1].children[0].mode != RtlMachineMode::kDi ||
          clob.op != RtlOp::kClobber || clob.children.size() != 1 ||
          clob.children[0].op != RtlOp::kReg || clob.children[0].IsArgPointerReg() ||
          clob.children[0].mode != RtlMachineMode::kSi) {
        continue;
      }
      // Mirrors `config/mips/mips.md:407-412` (`adddi3_internal_1` `"0,d"`):
      // require `op2` to be a register so sibling `adddi3_internal_2`
      // (`config/mips/mips.md:482-486`, `small_int` `op2`, no `"0"` matching
      // constraint) is rejected.
      const RtlExpr& op2 = main_set.children[1].children[1];
      const bool op2_is_reg = op2.IsReg() || (op2.op == RtlOp::kSubreg && !op2.children.empty() &&
                                              op2.children[0].IsReg());
      if (!op2_is_reg || op2.ContainsReg(p_out) || clob.children[0].ContainsReg(p_out)) {
        continue;
      }
      const int clob_hr = EffectiveHardReg(clob.children[0].RegNo(), reg_renumber);
      if (clob_hr < 2 || clob_hr >= 32) {
        continue;
      }
      // Guard against folding a genuine 2-insn `x = y; x = x + z;` when the
      // preceding instruction already touches `clob_hr` (or is a call while
      // `clob_hr` is call-used, per `stupid.c:224-228, 470-483`).
      size_t prev_idx = i;
      while (prev_idx > 0 && drop[prev_idx - 1]) {
        --prev_idx;
      }
      if (prev_idx > 0) {
        const RtlExpr& prev_pat = insns[prev_idx - 1].pattern;
        if ((IsCallPattern(prev_pat) && is_call_used_gpr(clob_hr)) ||
            InsnWritesOrClobbersRegOrEffHr(prev_pat, reg_renumber, layout.gp64, layout.fp64,
                                           clob.children[0].RegNo(), clob_hr)) {
          continue;
        }
      }
      main_set.children[1].children[0] = src;
      drop[i] = true;
    }
    if (std::any_of(drop.begin(), drop.end(), [](bool d) { return d; })) {
      std::vector<RtlPatternAndNotes> kept;
      kept.reserve(insns.size());
      for (size_t i = 0; i < insns.size(); ++i) {
        if (!drop[i]) {
          kept.push_back(std::move(insns[i]));
        }
      }
      insns = std::move(kept);
    }
  }
}

void FoldO0UnallocatedPseudoReloads(const MipsReloadFrameLayout& layout, int* max_existing_regno,
                                    std::vector<std::vector<RtlPatternAndNotes>>* all_blocks,
                                    RtlControlFlowGraph* out,
                                    absl::flat_hash_set<int>* reversed_reload_regs,
                                    absl::flat_hash_set<int>* proven_spill_regs,
                                    absl::flat_hash_set<int>* folded_scratch_pseudos,
                                    absl::flat_hash_set<int>* reconstructed_pseudos = nullptr) {
  if (all_blocks == nullptr || out == nullptr) {
    return;
  }
  absl::flat_hash_map<int, int>& reg_renumber = out->sideband.reg_renumber;
  auto is_unallocated_pseudo = [&](int regno) {
    if (regno < kFirstPseudoRegister) {
      return false;
    }
    const auto it = reg_renumber.find(regno);
    return it == reg_renumber.end() || it->second < 0;
  };
  bool any_unallocated = false;
  for (const auto& blk : *all_blocks) {
    for (const RtlPatternAndNotes& pn : blk) {
      pn.pattern.Visit([&](const RtlExpr& n) {
        if (n.IsPseudoReg() && is_unallocated_pseudo(n.RegNo())) {
          any_unallocated = true;
        }
      });
    }
  }
  if (!any_unallocated) {
    return;
  }

  // Collect `regs_explicitly_used` (`reload1.c:486, 3651-3660`): explicit hard
  // registers in non-`CLOBBER` pattern nodes or `call_fusage`, plus
  // `match_scratch` `PARALLEL` clobber hard registers (`reload1.c:2441-2450,
  // 3450` `spill_hard_reg`).
  absl::btree_set<int> explicit_hard_regs;
  absl::btree_set<int> o0_match_scratch_clobber_hrs;
  for (const auto& blk : *all_blocks) {
    for (const RtlPatternAndNotes& pn : blk) {
      if (IsMipsMatchScratchParallel(pn.pattern)) {
        for (size_t k = 1; k < pn.pattern.children.size(); ++k) {
          const RtlExpr& elem = pn.pattern.children[k];
          if (elem.op == RtlOp::kClobber && elem.children.size() == 1 &&
              elem.children[0].op == RtlOp::kReg && !elem.children[0].IsArgPointerReg()) {
            const int ch_hr = EffectiveHardReg(elem.children[0].RegNo(), reg_renumber);
            if (ch_hr >= 0 && ch_hr < kFirstPseudoRegister) {
              const int nw = std::max(
                  1, MipsHardRegNregs(ch_hr, elem.children[0].mode, layout.gp64, layout.fp64));
              for (int w = 0; w < nw && ch_hr + w < kFirstPseudoRegister; ++w) {
                o0_match_scratch_clobber_hrs.insert(ch_hr + w);
              }
            }
          }
        }
      }
      auto mark_explicit = [&](const RtlExpr& root) {
        root.Visit([&](const RtlExpr& n) {
          if (n.IsHardReg() && !n.IsArgPointerReg()) {
            const int hr = n.RegNo();
            const int nw = std::max(1, MipsHardRegNregs(hr, n.mode, layout.gp64, layout.fp64));
            for (int w = 0; w < nw && hr + w < kFirstPseudoRegister; ++w) {
              explicit_hard_regs.insert(hr + w);
            }
          }
        });
      };
      if (pn.pattern.op == RtlOp::kParallel) {
        for (const RtlExpr& ch : pn.pattern.children) {
          if (ch.op != RtlOp::kClobber) {
            mark_explicit(ch);
          }
        }
      } else if (pn.pattern.op != RtlOp::kClobber) {
        mark_explicit(pn.pattern);
      }
      for (const RtlExpr& fu : pn.call_fusage) {
        mark_explicit(fu);
      }
    }
  }

  auto is_valid_o0_spill_hr = [&](int hr, RtlMachineMode mode) {
    if (hr < 2 || hr >= 64 || hr == 28 || hr == kStackPointerRegnum || hr == kFramePointerRegnum ||
        hr == kReturnAddressRegnum) {
      return false;
    }
    const int nw = std::max(1, MipsHardRegNregs(hr, mode, layout.gp64, layout.fp64));
    for (int w = 0; w < nw; ++w) {
      if (explicit_hard_regs.contains(hr + w)) {
        return false;
      }
    }
    return true;
  };

  absl::btree_map<int, absl::btree_set<int>> folded_unalloc_hrs;
  absl::btree_map<int, int> folded_unalloc_byte_size;
  FoldO0UnallocatedRmwScratchReloads(
      layout, explicit_hard_regs, all_blocks, &reg_renumber, &folded_unalloc_hrs,
      &folded_unalloc_byte_size, reversed_reload_regs, proven_spill_regs, folded_scratch_pseudos);
  FoldO0DummyOutputSelfReuseReloads(layout, all_blocks, reg_renumber);
  const int units_per_word = layout.gp64 ? 8 : 4;
  const absl::flat_hash_map<int, PseudoUseSummary> in_summaries =
      BuildPseudoUseSummaries(*all_blocks);
  for (size_t b = 0; b < all_blocks->size(); ++b) {
    std::vector<RtlPatternAndNotes>& insns = (*all_blocks)[b];
    std::vector<bool> drop_in(insns.size(), false);
    for (size_t i = 0; i < insns.size(); ++i) {
      const RtlPatternAndNotes& pn = insns[i];
      if (!pn.reg_notes.empty() || pn.pattern.op != RtlOp::kSet ||
          pn.pattern.children.size() != 2) {
        continue;
      }
      const RtlExpr& dst = pn.pattern.children[0];
      const RtlExpr& src = pn.pattern.children[1];
      if (!dst.IsPseudoReg() || !src.IsPseudoReg() || dst.mode != src.mode ||
          dst.RegNo() == src.RegNo() || !is_unallocated_pseudo(src.RegNo())) {
        continue;
      }
      const int p_tmp = dst.RegNo();
      const int p_unalloc = src.RegNo();
      const int hr = EffectiveHardReg(p_tmp, reg_renumber);
      const bool is_valid_spill = is_valid_o0_spill_hr(hr, dst.mode);
      bool is_dummy_out_reuse = false;
      if (!is_valid_spill && hr >= 2 && hr < 64 && hr != 28 && hr != kStackPointerRegnum &&
          hr != kFramePointerRegnum && hr != kReturnAddressRegnum && i + 1 < insns.size()) {
        const auto sum_it_chk = in_summaries.find(p_tmp);
        if (sum_it_chk != in_summaries.end() && sum_it_chk->second.use_count == 1) {
          is_dummy_out_reuse = IsO0DummyOutputReuseInsn(insns[i + 1].pattern, p_tmp, p_unalloc, hr,
                                                        dst.mode, layout, reg_renumber);
        }
      }
      if ((!is_valid_spill && !is_dummy_out_reuse) ||
          !IsSingleBlockScratchPseudo(p_tmp, b, reg_renumber, in_summaries)) {
        continue;
      }
      const auto sum_it = in_summaries.find(p_tmp);
      if (sum_it == in_summaries.end() || sum_it->second.use_count == 0) {
        continue;
      }
      // Do not fold when the sole consumer is a direct register-to-register
      // move whose destination can load from stack memory directly in `mips.md`.
      if (i + 1 < insns.size() && sum_it->second.use_count == 1) {
        const RtlExpr& np = insns[i + 1].pattern;
        if (np.op == RtlOp::kSet && np.children.size() == 2 && np.children[0].op == RtlOp::kReg &&
            !np.children[0].IsArgPointerReg() && np.children[1].IsPseudoReg() &&
            np.children[1].RegNo() == p_tmp && np.children[0].mode == dst.mode) {
          const int dst_hr = EffectiveHardReg(np.children[0].RegNo(), reg_renumber);
          if (CanDirectMoveBetweenMemAndHardReg(dst_hr, dst.mode)) {
            continue;
          }
        }
      }
      int replaceable_reads = 0;
      for (size_t j = i + 1; j < insns.size(); ++j) {
        if (drop_in[j]) {
          continue;
        }
        RtlExpr probe = insns[j].pattern;
        int before_hits = 0;
        probe.Visit([&](const RtlExpr& n) {
          if (n.IsPseudoReg() && n.RegNo() == p_tmp) {
            ++before_hits;
          }
        });
        if (before_hits > 0 &&
            ReplaceSpilledReadInPattern(&probe, p_tmp, dst.mode, src,
                                        /*allow_paradoxical_subreg=*/false, units_per_word)) {
          int after_hits = 0;
          probe.Visit([&](const RtlExpr& n) {
            if (n.IsPseudoReg() && n.RegNo() == p_tmp) {
              ++after_hits;
            }
          });
          replaceable_reads += (before_hits - after_hits);
        }
        if (InsnWritesOrClobbersRegOrEffHr(insns[j].pattern, reg_renumber, layout.gp64, layout.fp64,
                                           p_tmp, hr) ||
            InsnWritesOrClobbersRegOrEffHr(insns[j].pattern, reg_renumber, layout.gp64, layout.fp64,
                                           p_unalloc, /*target_eff_hr=*/-1) ||
            IsCallPattern(insns[j].pattern) || IsControlFlowBoundaryPattern(insns[j].pattern)) {
          break;
        }
      }
      if (replaceable_reads != sum_it->second.use_count) {
        continue;
      }
      for (size_t j = i + 1; j < insns.size(); ++j) {
        if (drop_in[j]) {
          continue;
        }
        if (ReplaceSpilledReadInPattern(&insns[j].pattern, p_tmp, dst.mode, src,
                                        /*allow_paradoxical_subreg=*/false, units_per_word) &&
            !insns[j].pattern.ContainsReg(p_tmp)) {
          RemoveDeadOrUnusedNotesForReg(&insns[j].reg_notes, p_tmp);
        }
        if (InsnWritesOrClobbersRegOrEffHr(insns[j].pattern, reg_renumber, layout.gp64, layout.fp64,
                                           p_tmp, hr) ||
            InsnWritesOrClobbersRegOrEffHr(insns[j].pattern, reg_renumber, layout.gp64, layout.fp64,
                                           p_unalloc, /*target_eff_hr=*/-1) ||
            IsCallPattern(insns[j].pattern) || IsControlFlowBoundaryPattern(insns[j].pattern)) {
          break;
        }
      }
      drop_in[i] = true;
      reg_renumber.erase(p_tmp);
      folded_unalloc_hrs[p_unalloc].insert(hr);
      folded_unalloc_byte_size[p_unalloc] =
          std::max(folded_unalloc_byte_size[p_unalloc], MipsModeByteSize(dst.mode));
      const int nw = std::max(1, MipsHardRegNregs(hr, dst.mode, layout.gp64, layout.fp64));
      for (int w = 0; w < nw; ++w) {
        if (reversed_reload_regs != nullptr) reversed_reload_regs->insert(hr + w);
        if (is_valid_spill && proven_spill_regs != nullptr) proven_spill_regs->insert(hr + w);
      }
      if (folded_scratch_pseudos != nullptr) folded_scratch_pseudos->insert(p_tmp);
    }
    if (std::any_of(drop_in.begin(), drop_in.end(), [](bool d) { return d; })) {
      std::vector<RtlPatternAndNotes> kept;
      kept.reserve(insns.size());
      for (size_t i = 0; i < insns.size(); ++i) {
        if (!drop_in[i]) {
          kept.push_back(std::move(insns[i]));
        }
      }
      insns = std::move(kept);
    }
  }

  const absl::flat_hash_map<int, PseudoUseSummary> out_summaries =
      BuildPseudoUseSummaries(*all_blocks);
  for (size_t b = 0; b < all_blocks->size(); ++b) {
    std::vector<RtlPatternAndNotes>& insns = (*all_blocks)[b];
    std::vector<bool> drop_out(insns.size(), false);
    for (size_t i = 0; i + 1 < insns.size(); ++i) {
      if (drop_out[i]) {
        continue;
      }
      RtlPatternAndNotes& def_pn = insns[i];
      const bool is_parallel = (def_pn.pattern.op == RtlOp::kParallel);
      const bool is_match_scratch_par = is_parallel && IsMipsMatchScratchParallel(def_pn.pattern);
      struct DefCandidate {
        RtlExpr* elem = nullptr;
        size_t child_idx = 0;
        bool is_clobber = false;
      };
      std::vector<DefCandidate> def_candidates;
      if (def_pn.pattern.op == RtlOp::kSet && def_pn.pattern.children.size() == 2) {
        def_candidates.push_back(DefCandidate{.elem = &def_pn.pattern, .child_idx = 0});
      } else if (is_parallel && def_pn.pattern.children.size() >= 2) {
        bool all_tail_clobbers = true;
        for (size_t ci = 1; ci < def_pn.pattern.children.size(); ++ci) {
          if (def_pn.pattern.children[ci].op != RtlOp::kClobber) {
            all_tail_clobbers = false;
            break;
          }
        }
        if (all_tail_clobbers && def_pn.pattern.children[0].op == RtlOp::kSet &&
            def_pn.pattern.children[0].children.size() == 2) {
          def_candidates.push_back(
              DefCandidate{.elem = &def_pn.pattern.children[0], .child_idx = 0});
        }
        if (!is_match_scratch_par) {
          for (size_t ci = 0; ci < def_pn.pattern.children.size(); ++ci) {
            RtlExpr& ch = def_pn.pattern.children[ci];
            if (ch.op == RtlOp::kClobber && ch.children.size() == 1 &&
                ch.children[0].IsPseudoReg()) {
              def_candidates.push_back(
                  DefCandidate{.elem = &ch, .child_idx = ci, .is_clobber = true});
            }
          }
        }
      }
      if (def_candidates.empty()) {
        continue;
      }
      for (const DefCandidate& cand : def_candidates) {
        RtlExpr* def_set = cand.elem;
        const RtlExpr& def_dst = def_set->children[0];
        if (!def_dst.IsPseudoReg()) {
          continue;
        }
        if (!cand.is_clobber) {
          const RtlExpr& def_rhs = def_set->children[1];
          if (def_rhs.op == RtlOp::kReg ||
              (def_rhs.op == RtlOp::kConstInt && def_rhs.int_val == 0)) {
            continue;
          }
        }
        const int p_tmp = def_dst.RegNo();
        if (is_parallel) {
          bool other_mentions_tmp = false;
          for (size_t ci = 0; ci < def_pn.pattern.children.size(); ++ci) {
            if (ci == cand.child_idx) {
              continue;
            }
            const RtlExpr& other = def_pn.pattern.children[ci];
            if (other.op == RtlOp::kClobber && other.ContainsReg(p_tmp)) {
              other_mentions_tmp = true;
              break;
            }
            if (other.op == RtlOp::kSet && !other.children.empty() &&
                other.children[0].ContainsReg(p_tmp)) {
              other_mentions_tmp = true;
              break;
            }
          }
          if (other_mentions_tmp) {
            continue;
          }
        }
        const int hr = EffectiveHardReg(p_tmp, reg_renumber);
        const auto sum_it = out_summaries.find(p_tmp);
        const bool scratch_ok =
            cand.is_clobber ? (reg_renumber.contains(p_tmp) && sum_it != out_summaries.end() &&
                               !sum_it->second.multi_block && sum_it->second.only_block == b &&
                               sum_it->second.def_count == 1 && sum_it->second.use_count == 1)
                            : IsSingleBlockScratchPseudo(p_tmp, b, reg_renumber, out_summaries);
        if (!is_valid_o0_spill_hr(hr, def_dst.mode) || !scratch_ok ||
            sum_it == out_summaries.end() || sum_it->second.use_count == 0) {
          continue;
        }
        size_t store_idx = i + 1;
        while (store_idx < insns.size() && drop_out[store_idx]) {
          ++store_idx;
        }
        if (store_idx >= insns.size()) {
          continue;
        }
        const RtlPatternAndNotes& st_pn = insns[store_idx];
        if (!st_pn.reg_notes.empty() || st_pn.pattern.op != RtlOp::kSet ||
            st_pn.pattern.children.size() != 2 || !st_pn.pattern.children[0].IsPseudoReg() ||
            !st_pn.pattern.children[1].IsPseudoReg() ||
            st_pn.pattern.children[1].RegNo() != p_tmp ||
            st_pn.pattern.children[0].mode != def_dst.mode ||
            !is_unallocated_pseudo(st_pn.pattern.children[0].RegNo())) {
          continue;
        }
        const RtlExpr p_unalloc_expr = st_pn.pattern.children[0];
        const int p_unalloc = p_unalloc_expr.RegNo();
        int inh_reads = 0;
        for (size_t m = store_idx + 1; m < insns.size() && !cand.is_clobber; ++m) {
          if (drop_out[m]) {
            continue;
          }
          RtlExpr probe = insns[m].pattern;
          int before_hits = 0;
          probe.Visit([&](const RtlExpr& n) {
            if (n.IsPseudoReg() && n.RegNo() == p_tmp) {
              ++before_hits;
            }
          });
          if (before_hits > 0 &&
              ReplaceSpilledReadInPattern(&probe, p_tmp, def_dst.mode, p_unalloc_expr,
                                          /*allow_paradoxical_subreg=*/false, units_per_word)) {
            int after_hits = 0;
            probe.Visit([&](const RtlExpr& n) {
              if (n.IsPseudoReg() && n.RegNo() == p_tmp) {
                ++after_hits;
              }
            });
            inh_reads += (before_hits - after_hits);
          }
          if (InsnWritesOrClobbersRegOrEffHr(insns[m].pattern, reg_renumber, layout.gp64,
                                             layout.fp64, p_tmp, hr) ||
              InsnWritesOrClobbersRegOrEffHr(insns[m].pattern, reg_renumber, layout.gp64,
                                             layout.fp64, p_unalloc, /*target_eff_hr=*/-1) ||
              IsCallPattern(insns[m].pattern) || IsControlFlowBoundaryPattern(insns[m].pattern)) {
            break;
          }
        }
        if (1 + inh_reads != sum_it->second.use_count) {
          continue;
        }
        def_set->children[0] = p_unalloc_expr;
        RemoveDeadOrUnusedNotesForReg(&def_pn.reg_notes, p_tmp);
        for (size_t m = store_idx + 1; m < insns.size() && !cand.is_clobber; ++m) {
          if (drop_out[m]) {
            continue;
          }
          if (ReplaceSpilledReadInPattern(&insns[m].pattern, p_tmp, def_dst.mode, p_unalloc_expr,
                                          /*allow_paradoxical_subreg=*/false, units_per_word) &&
              !insns[m].pattern.ContainsReg(p_tmp)) {
            RemoveDeadOrUnusedNotesForReg(&insns[m].reg_notes, p_tmp);
          }
          if (InsnWritesOrClobbersRegOrEffHr(insns[m].pattern, reg_renumber, layout.gp64,
                                             layout.fp64, p_tmp, hr) ||
              InsnWritesOrClobbersRegOrEffHr(insns[m].pattern, reg_renumber, layout.gp64,
                                             layout.fp64, p_unalloc, /*target_eff_hr=*/-1) ||
              IsCallPattern(insns[m].pattern) || IsControlFlowBoundaryPattern(insns[m].pattern)) {
            break;
          }
        }
        drop_out[store_idx] = true;
        reg_renumber.erase(p_tmp);
        folded_unalloc_hrs[p_unalloc].insert(hr);
        folded_unalloc_byte_size[p_unalloc] =
            std::max(folded_unalloc_byte_size[p_unalloc], MipsModeByteSize(def_dst.mode));
        const int nw = std::max(1, MipsHardRegNregs(hr, def_dst.mode, layout.gp64, layout.fp64));
        for (int w = 0; w < nw; ++w) {
          if (reversed_reload_regs != nullptr) reversed_reload_regs->insert(hr + w);
          if (proven_spill_regs != nullptr) proven_spill_regs->insert(hr + w);
        }
        if (folded_scratch_pseudos != nullptr) folded_scratch_pseudos->insert(p_tmp);
      }
    }
    if (std::any_of(drop_out.begin(), drop_out.end(), [](bool d) { return d; })) {
      std::vector<RtlPatternAndNotes> kept;
      kept.reserve(insns.size());
      for (size_t i = 0; i < insns.size(); ++i) {
        if (!drop_out[i]) {
          kept.push_back(std::move(insns[i]));
        }
      }
      insns = std::move(kept);
    }
  }

  RestoreO0SpillHardRegOccupants(layout, o0_match_scratch_clobber_hrs, folded_unalloc_hrs,
                                 folded_unalloc_byte_size, proven_spill_regs, max_existing_regno,
                                 all_blocks, out, reconstructed_pseudos);
}

bool ShouldSkipStackAddressUneliminationForInsn(const RtlExpr& pattern, bool frame_pointer_needed) {
  if ((pattern.op == RtlOp::kUse || pattern.op == RtlOp::kClobber) && !pattern.children.empty() &&
      pattern.children[0].op != RtlOp::kMem) {
    return true;
  }
  if (SingleElementModifiesStackPointer(pattern)) {
    return true;
  }
  if (pattern.op == RtlOp::kParallel) {
    for (const RtlExpr& elem : pattern.children) {
      if (SingleElementModifiesStackPointer(elem)) {
        return true;
      }
    }
  }
  if (frame_pointer_needed && pattern.op == RtlOp::kSet && !pattern.children.empty() &&
      pattern.children[0].IsHardReg() && pattern.children[0].RegNo() == kFramePointerRegnum) {
    return true;
  }
  return false;
}

enum class StackOffsetRegion {
  kOutgoingArgsSp,
  kLocalFrameFp,
  kIncomingArgsArgp,
};

StackOffsetRegion ClassifyStackOffsetRegion(int64_t offset, bool inside_mem,
                                            bool frame_pointer_needed, bool is_variadic,
                                            const MipsReloadFrameLayout& layout) {
  if (!frame_pointer_needed && offset < layout.starting_frame_offset) {
    // Special case: when `post_reload_tsize == 0` (meaning `starting_frame_offset == 0`
    // as well), `offset < 0` stays in local frame while `offset >= 0` is handled below.
    if (offset >= 0) {
      return StackOffsetRegion::kOutgoingArgsSp;
    }
    return StackOffsetRegion::kLocalFrameFp;
  }
  if (offset > layout.post_reload_tsize) {
    return StackOffsetRegion::kIncomingArgsArgp;
  }
  if (offset == layout.post_reload_tsize) {
    if (inside_mem) {
      return StackOffsetRegion::kIncomingArgsArgp;
    }
    // Outside `MEM` (`(plus to_reg (const_int tsize))` or bare `to_reg` when
    // `tsize == 0`): `fp + post_reload_var_size + starting_frame_offset` and
    // `argp + 0` coincide whenever `gp_reg_rounded == 0 && fp_reg_rounded == 0`.
    //   - When `post_reload_var_size > 0` in a non-variadic function with zero
    //     saved registers (`gp_reg_rounded == 0 && fp_reg_rounded == 0`) and no
    //     direct `MEM` access to incoming stack arguments
    //     (`!layout.has_incoming_arg_mem_access`), `offset == tsize` has a
    //     residual many-to-one ambiguity: pre-reload `$fp + tsize`
    //     (`&local_buf[N]` one-past-the-end of the local stack buffer) and
    //     pre-reload `(reg:SI 0 argp)` (taking `&stack_param` of an incoming
    //     stack parameter without ever loading any stack parameter via `MEM`)
    //     eliminate to the exact same `.09.greg` expression `$sp + tsize`, so
    //     both pre-images compile to identical `reload` output ($f(g(x)) = x$
    //     holds for both). `InvertReload` canonically chooses `kLocalFrameFp`
    //     (`&local_buf[N]`), because forming a one-past-the-end sentinel pointer
    //     to an already-allocated local buffer is standard in leaf loops whereas
    //     taking `&stack_param` in a zero-saved-reg leaf that allocates local
    //     stack storage yet never reads any stack parameter is pathological.
    //   - Otherwise (including `post_reload_tsize == 0` on a zero-frame leaf
    //     taking `&stack_param` or `va_start`, where no local stack object exists
    //     to form a one-past-the-end pointer), `offset == tsize` belongs to the
    //     caller's incoming argument build area `kIncomingArgsArgp` (`(reg:SI 0 argp)`).
    if (layout.gp_reg_rounded == 0 && layout.fp_reg_rounded == 0 &&
        layout.post_reload_var_size > 0 && !is_variadic && !layout.has_incoming_arg_mem_access) {
      return StackOffsetRegion::kLocalFrameFp;
    }
    return StackOffsetRegion::kIncomingArgsArgp;
  }
  return StackOffsetRegion::kLocalFrameFp;
}

bool ReverseEliminateRegsInExpr(RtlExpr* expr, bool inside_mem, bool frame_pointer_needed,
                                bool is_variadic, const MipsReloadFrameLayout& layout,
                                bool* restored_any_fp) {
  if (expr == nullptr) {
    return false;
  }

  const int to_reg = layout.elim_to_reg;

  if (expr->op == RtlOp::kMem && expr->children.size() == 1) {
    return ReverseEliminateRegsInExpr(&expr->children[0], /*inside_mem=*/true, frame_pointer_needed,
                                      is_variadic, layout, restored_any_fp);
  }

  if (expr->op == RtlOp::kSet && expr->children.size() >= 2) {
    bool changed = false;
    // Never rewrite bare `(reg:SI 29 sp)` / `(reg:SI 30 fp)` as direct `SET_DEST`,
    // because `eliminate_regs_in_insn` deletes any single-set whose `SET_DEST` is
    // an eliminable register (`fp` or `argp`).
    if (!IsElimToRegExpr(expr->children[0], to_reg)) {
      if (ReverseEliminateRegsInExpr(&expr->children[0], /*inside_mem=*/false, frame_pointer_needed,
                                     is_variadic, layout, restored_any_fp)) {
        changed = true;
      }
    }
    for (size_t i = 1; i < expr->children.size(); ++i) {
      if (ReverseEliminateRegsInExpr(&expr->children[i], /*inside_mem=*/false, frame_pointer_needed,
                                     is_variadic, layout, restored_any_fp)) {
        changed = true;
      }
    }
    return changed;
  }

  // Case 1: `(plus:SI (reg:SI to_reg) (const_int off))`.
  if (expr->op == RtlOp::kPlus && expr->mode == RtlMachineMode::kSI && expr->children.size() == 2 &&
      IsElimToRegExpr(expr->children[0], to_reg) && expr->children[1].op == RtlOp::kConstInt) {
    const int64_t off = expr->children[1].int_val;
    const StackOffsetRegion region =
        ClassifyStackOffsetRegion(off, inside_mem, frame_pointer_needed, is_variadic, layout);
    if (region == StackOffsetRegion::kOutgoingArgsSp) {
      return false;
    }
    if (region == StackOffsetRegion::kLocalFrameFp) {
      if (!frame_pointer_needed) {
        expr->children[0].SetRegNo(kFramePointerRegnum);
        expr->children[0].str_val = "$fp";
        if (restored_any_fp != nullptr) *restored_any_fp = true;
        return true;
      }
      return false;
    }
    const int64_t arg_off = off - layout.post_reload_tsize;
    if (arg_off == 0) {
      *expr = RtlExpr::MakeArgPointerReg();
    } else {
      expr->children[0] = RtlExpr::MakeArgPointerReg();
      expr->children[1] = RtlExpr::MakeConstInt(arg_off);
    }
    return true;
  }

  // Case 2: Indexed `form_sum` `(plus:SI (plus:SI (reg:SI to_reg) <idx>) (const_int off))`
  // or `(plus:SI <idx> (plus:SI (reg:SI to_reg) (const_int off)))`.
  if (expr->op == RtlOp::kPlus && expr->mode == RtlMachineMode::kSI && expr->children.size() == 2 &&
      expr->children[0].op == RtlOp::kPlus && expr->children[0].mode == RtlMachineMode::kSI &&
      expr->children[0].children.size() == 2 && expr->children[1].op == RtlOp::kConstInt) {
    RtlExpr& inner = expr->children[0];
    const int to_idx = IsElimToRegExpr(inner.children[0], to_reg)
                           ? 0
                           : (IsElimToRegExpr(inner.children[1], to_reg) ? 1 : -1);
    if (to_idx >= 0) {
      const int other_idx = 1 - to_idx;
      bool changed =
          ReverseEliminateRegsInExpr(&inner.children[other_idx], /*inside_mem=*/false,
                                     frame_pointer_needed, is_variadic, layout, restored_any_fp);
      const int64_t off = expr->children[1].int_val;
      const StackOffsetRegion region =
          ClassifyStackOffsetRegion(off, inside_mem, frame_pointer_needed, is_variadic, layout);
      if (region == StackOffsetRegion::kLocalFrameFp && !frame_pointer_needed) {
        inner.children[to_idx].SetRegNo(kFramePointerRegnum);
        inner.children[to_idx].str_val = "$fp";
        if (restored_any_fp != nullptr) *restored_any_fp = true;
        changed = true;
      } else if (region == StackOffsetRegion::kIncomingArgsArgp) {
        const int64_t arg_off = off - layout.post_reload_tsize;
        inner.children[to_idx] = RtlExpr::MakeArgPointerReg();
        if (arg_off == 0) {
          RtlExpr collapsed = std::move(inner);
          *expr = std::move(collapsed);
        } else {
          expr->children[1] = RtlExpr::MakeConstInt(arg_off);
        }
        changed = true;
      }
      return changed;
    }
  }

  // Case 3: Bare `(reg:SI to_reg)` (`offset == 0`, including inside
  // `(plus:SI (reg:SI to_reg) <idx>)` when `off == 0`).
  if (IsElimToRegExpr(*expr, to_reg)) {
    const StackOffsetRegion region = ClassifyStackOffsetRegion(
        /*offset=*/0, inside_mem, frame_pointer_needed, is_variadic, layout);
    if (region == StackOffsetRegion::kOutgoingArgsSp) {
      return false;
    }
    if (region == StackOffsetRegion::kLocalFrameFp) {
      if (!frame_pointer_needed) {
        expr->SetRegNo(kFramePointerRegnum);
        expr->str_val = "$fp";
        if (restored_any_fp != nullptr) *restored_any_fp = true;
        return true;
      }
      return false;
    }
    *expr = RtlExpr::MakeArgPointerReg();
    return true;
  }

  bool changed = false;
  for (RtlExpr& child : expr->children) {
    if (ReverseEliminateRegsInExpr(&child, inside_mem, frame_pointer_needed, is_variadic, layout,
                                   restored_any_fp)) {
      changed = true;
    }
  }
  return changed;
}

// Reverses `reload1.c:emit_reload_insns` / `subst_reloads` for earlyclobber
// `(clobber (reg:M ...))` operands in a `PARALLEL` instruction where `reload`
// substituted a reload register `r_reload` into `(clobber (reg:M r_reload))`
// and emitted `(set (reg:M r_orig) (reg:M r_reload))` immediately after the
// `PARALLEL`. Supports both raw hard-register post-states and `InvertAlterReg`
// pseudo-lifted post-states.
void ReverseParallelClobberOutputReloads(
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks,
    const std::vector<RtlBasicBlock>& rpo_blocks, size_t block_idx,
    std::vector<RtlPatternAndNotes>* insns, int opt_level, bool gp64, bool fp64,
    absl::flat_hash_map<int, int>* reg_renumber_ptr, int* max_existing_regno,
    const absl::flat_hash_map<int, PseudoUseSummary>& summaries,
    absl::flat_hash_set<int>* reversed_reload_regs, absl::flat_hash_set<int>* proven_spill_regs,
    absl::flat_hash_set<int>* folded_scratch_pseudos,
    absl::flat_hash_map<int, int>* unify_pseudo_map,
    absl::flat_hash_set<int>* unified_target_pseudos) {
  if (insns == nullptr || insns->empty() || reg_renumber_ptr == nullptr) {
    return;
  }
  absl::flat_hash_map<int, int>& reg_renumber = *reg_renumber_ptr;
  std::vector<RtlPatternAndNotes> out;
  out.reserve(insns->size());

  for (size_t i = 0; i < insns->size(); ++i) {
    RtlPatternAndNotes current = (*insns)[i];
    if (current.pattern.op == RtlOp::kParallel) {
      absl::flat_hash_set<int> set_dest_hrs;
      absl::flat_hash_map<int, RtlExpr> set_hr_to_reg_expr;
      absl::flat_hash_map<int, size_t> clobber_hr_to_child_idx;

      for (size_t c = 0; c < current.pattern.children.size(); ++c) {
        const RtlExpr& elem = current.pattern.children[c];
        if (elem.op == RtlOp::kSet && elem.children.size() >= 2) {
          if (elem.children[0].op == RtlOp::kReg && !elem.children[0].IsArgPointerReg()) {
            const int d_hr = EffectiveHardReg(elem.children[0].RegNo(), reg_renumber);
            if (d_hr >= 0) {
              set_dest_hrs.insert(d_hr);
            }
          }
          elem.Visit([&](const RtlExpr& node) {
            if (node.op == RtlOp::kReg && !node.IsArgPointerReg()) {
              const int hr = EffectiveHardReg(node.RegNo(), reg_renumber);
              if (hr >= 0) {
                set_hr_to_reg_expr.try_emplace(hr, node);
              }
            }
          });
        } else if (elem.op == RtlOp::kClobber && !elem.children.empty() &&
                   elem.children[0].op == RtlOp::kReg && !elem.children[0].IsArgPointerReg()) {
          const int clob_hr = EffectiveHardReg(elem.children[0].RegNo(), reg_renumber);
          if (clob_hr >= 0) {
            clobber_hr_to_child_idx[clob_hr] = c;
          }
        }
      }

      bool consumed_set_dest_reload = false;
      if (i + 1 < insns->size() && !current.pattern.children.empty() &&
          current.pattern.children[0].op == RtlOp::kSet &&
          current.pattern.children[0].children.size() == 2) {
        const RtlExpr& set_dst = current.pattern.children[0].children[0];
        const RtlExpr& set_rhs = current.pattern.children[0].children[1];
        const RtlPatternAndNotes& mv = (*insns)[i + 1];
        if (set_dst.op == RtlOp::kReg && !set_dst.IsArgPointerReg() &&
            InsnHasOnlyDeadOrUnusedNotes(mv) && mv.pattern.op == RtlOp::kSet &&
            mv.pattern.children.size() == 2) {
          const RtlExpr& dst = mv.pattern.children[0];
          const RtlExpr& src = mv.pattern.children[1];
          if (dst.op == RtlOp::kReg && src.op == RtlOp::kReg && !dst.IsArgPointerReg() &&
              !src.IsArgPointerReg() && (opt_level > 0 || !dst.flags.integrated) &&
              dst.mode == set_dst.mode && src.mode == set_dst.mode &&
              src.RegNo() == set_dst.RegNo()) {
            const int orig_hr = EffectiveHardReg(dst.RegNo(), reg_renumber);
            const int reload_hr = EffectiveHardReg(src.RegNo(), reg_renumber);
            const int nw = (dst.mode == RtlMachineMode::kDi) ? 2 : 1;
            bool scratch_single_use = false;
            if (src.IsPseudoReg()) {
              auto sum_it = summaries.find(src.RegNo());
              scratch_single_use = sum_it != summaries.end() && !sum_it->second.multi_block &&
                                   sum_it->second.def_count == 1 && sum_it->second.use_count == 1;
            } else if (src.IsHardReg() && reload_hr >= 2 && reload_hr < 32 &&
                       mv.reg_notes.empty()) {
              scratch_single_use = IsHardRegRangeDeadAfterInsn(
                  all_parsed_blocks, rpo_blocks, block_idx, *insns, i + 1,
                  /*cur_dropped=*/nullptr, reload_hr, nw, reg_renumber, gp64, fp64);
            }
            bool clobber_overlaps_orig = false;
            for (int w = 0; w < nw; ++w) {
              if (clobber_hr_to_child_idx.contains(orig_hr + w)) {
                clobber_overlaps_orig = true;
              }
            }
            bool earlyclobber_triggered = false;
            if (orig_hr >= 2 && orig_hr < 32 && reload_hr >= 2 && reload_hr < 32 &&
                orig_hr != reload_hr && scratch_single_use && !clobber_overlaps_orig) {
              const bool is_di_bin_or_shift =
                  dst.mode == RtlMachineMode::kDi &&
                  (set_rhs.op == RtlOp::kPlus || set_rhs.op == RtlOp::kMinus ||
                   set_rhs.op == RtlOp::kAshift || set_rhs.op == RtlOp::kAshiftrt ||
                   set_rhs.op == RtlOp::kLshiftrt);
              // Per `config/mips/mips.md:407-411` (`adddi3_internal_1`,
              // `"=d,&d"` / `"0,d"`) and `config/mips/mips.md:482-486`
              // (`adddi3_internal_2`, `"=d,d,d"`): `(plus:DI op1 op2)` matches
              // a non-earlyclobber alternative whenever `op0 == op1` or `op2`
              // is a `CONST_INT`.
              const bool plus_non_earlyclobber =
                  set_rhs.op == RtlOp::kPlus && set_rhs.children.size() == 2 &&
                  ((set_rhs.children[0].op == RtlOp::kReg &&
                    !set_rhs.children[0].IsArgPointerReg() &&
                    EffectiveHardReg(set_rhs.children[0].RegNo(), reg_renumber) == orig_hr) ||
                   set_rhs.children[1].op == RtlOp::kConstInt);
              if ((is_di_bin_or_shift && !plus_non_earlyclobber) || set_rhs.op == RtlOp::kFfs) {
                set_rhs.Visit([&](const RtlExpr& n) {
                  if (n.op == RtlOp::kReg && !n.IsArgPointerReg()) {
                    const int in_hr = EffectiveHardReg(n.RegNo(), reg_renumber);
                    const int in_nw = (n.mode == RtlMachineMode::kDi) ? 2 : 1;
                    if (in_hr >= 0 &&
                        std::max(orig_hr, in_hr) < std::min(orig_hr + nw, in_hr + in_nw)) {
                      earlyclobber_triggered = true;
                    }
                  }
                });
              }
            }
            if (earlyclobber_triggered) {
              // Per `flow.c:2504-2515` (`mark_used_regs`), `REG_DEAD` is
              // omitted when `dead_or_set_p(insn, x)` holds (the same pseudo is
              // both read and written by `insn`). When `.09.greg` has
              // `REG_DEAD dst` on `current`, `dst` was coalesced by
              // `InvertAlterReg` from distinct input/output pseudos on
              // `orig_hr`; split them back apart so `flow` preserves `REG_DEAD`.
              RtlExpr resolved_dst = dst;
              bool has_input_dead_on_dst = false;
              if (dst.IsPseudoReg() && max_existing_regno != nullptr &&
                  set_rhs.ContainsReg(dst.RegNo())) {
                for (const RtlRegNote& note : current.reg_notes) {
                  if (note.kind == RtlMachineMode::kRegDead && note.datum.IsPseudoReg() &&
                      note.datum.RegNo() == dst.RegNo()) {
                    has_input_dead_on_dst = true;
                    break;
                  }
                }
              }
              if (has_input_dead_on_dst) {
                const int dst_p = dst.RegNo();
                auto insn_sets_exact_dst = [&](const RtlExpr& pat) {
                  auto sets_it = [&](const RtlExpr& e) {
                    return (e.op == RtlOp::kSet || e.op == RtlOp::kClobber) &&
                           !e.children.empty() && e.children[0].IsPseudoReg() &&
                           e.children[0].RegNo() == dst_p && e.children[0].mode == dst.mode;
                  };
                  if (pat.op == RtlOp::kParallel) {
                    return std::any_of(pat.children.begin(), pat.children.end(), sets_it);
                  }
                  return sets_it(pat);
                };
                auto insn_partial_writes_dst = [&](const RtlExpr& pat) {
                  auto partial = [&](const RtlExpr& e) {
                    if ((e.op != RtlOp::kSet && e.op != RtlOp::kClobber) || e.children.empty()) {
                      return false;
                    }
                    const RtlExpr& d = e.children[0];
                    if (d.op == RtlOp::kMem) {
                      return false;
                    }
                    if (d.IsPseudoReg() && d.RegNo() == dst_p && d.mode == dst.mode) {
                      return false;
                    }
                    return d.ContainsReg(dst_p);
                  };
                  if (pat.op == RtlOp::kParallel) {
                    return std::any_of(pat.children.begin(), pat.children.end(), partial);
                  }
                  return partial(pat);
                };

                bool split_done = false;
                // Case 1: Split intra-block output lifetime `[i+2 .. end_j]`.
                bool can_split_output = false;
                bool killed_by_write = false;
                size_t end_j = insns->size();
                for (size_t j = i + 2; j < insns->size(); ++j) {
                  const RtlPatternAndNotes& pn = (*insns)[j];
                  if (insn_partial_writes_dst(pn.pattern)) {
                    break;
                  }
                  if (insn_sets_exact_dst(pn.pattern)) {
                    can_split_output = true;
                    killed_by_write = true;
                    end_j = j;
                    break;
                  }
                  bool has_dead = false;
                  for (const RtlRegNote& n : pn.reg_notes) {
                    if (n.kind == RtlMachineMode::kRegDead && n.datum.IsPseudoReg() &&
                        n.datum.RegNo() == dst_p) {
                      has_dead = true;
                      break;
                    }
                  }
                  if (has_dead) {
                    can_split_output = true;
                    end_j = j;
                    break;
                  }
                }
                if (!can_split_output && end_j == insns->size() && block_idx < rpo_blocks.size() &&
                    rpo_blocks[block_idx].successors.empty()) {
                  bool any_partial = false;
                  for (size_t j = i + 2; j < insns->size(); ++j) {
                    if (insn_partial_writes_dst((*insns)[j].pattern)) {
                      any_partial = true;
                      break;
                    }
                  }
                  if (!any_partial) {
                    can_split_output = true;
                    end_j = insns->size() - 1;
                  }
                }
                if (can_split_output) {
                  const int new_p = ++(*max_existing_regno);
                  reg_renumber[new_p] = orig_hr;
                  resolved_dst.SetRegNo(new_p);
                  for (size_t j = i + 2; j <= end_j && j < insns->size(); ++j) {
                    if (j == end_j && killed_by_write) {
                      ReplaceReadRegInPattern(&(*insns)[j].pattern, dst_p, dst.mode, resolved_dst);
                      for (RtlRegNote& n : (*insns)[j].reg_notes) {
                        if (n.kind == RtlMachineMode::kRegDead) {
                          ReplaceRegInExpr(&n.datum, dst_p, dst.mode, resolved_dst);
                        }
                      }
                    } else {
                      (*insns)[j].RewriteRegs([&](RtlExpr& r) {
                        if (r.IsPseudoReg() && r.RegNo() == dst_p) {
                          r.SetRegNo(new_p);
                        }
                      });
                    }
                  }
                  if (unified_target_pseudos != nullptr) {
                    unified_target_pseudos->insert(new_p);
                  }
                  split_done = true;
                }

                // Case 2: Fallback — split intra-block input lifetime `[def_k .. i]`.
                if (!split_done) {
                  for (size_t rk = out.size(); rk > 0; --rk) {
                    const size_t k = rk - 1;
                    if (insn_partial_writes_dst(out[k].pattern)) {
                      break;
                    }
                    if (insn_sets_exact_dst(out[k].pattern)) {
                      const int new_p = ++(*max_existing_regno);
                      reg_renumber[new_p] = orig_hr;
                      RtlExpr new_in = dst;
                      new_in.SetRegNo(new_p);
                      auto replace_lhs = [&](RtlExpr* e) {
                        if ((e->op == RtlOp::kSet || e->op == RtlOp::kClobber) &&
                            !e->children.empty() && e->children[0].IsPseudoReg() &&
                            e->children[0].RegNo() == dst_p && e->children[0].mode == dst.mode) {
                          e->children[0].SetRegNo(new_p);
                        }
                      };
                      if (out[k].pattern.op == RtlOp::kParallel) {
                        for (RtlExpr& ch : out[k].pattern.children) {
                          replace_lhs(&ch);
                        }
                      } else {
                        replace_lhs(&out[k].pattern);
                      }
                      for (size_t u = k + 1; u < out.size(); ++u) {
                        out[u].RewriteRegs([&](RtlExpr& r) {
                          if (r.IsPseudoReg() && r.RegNo() == dst_p) {
                            r.SetRegNo(new_p);
                          }
                        });
                      }
                      ReplaceReadRegInPattern(&current.pattern, dst_p, dst.mode, new_in);
                      for (RtlRegNote& n : current.reg_notes) {
                        if (n.kind == RtlMachineMode::kRegDead) {
                          ReplaceRegInExpr(&n.datum, dst_p, dst.mode, new_in);
                        }
                      }
                      if (unified_target_pseudos != nullptr) {
                        unified_target_pseudos->insert(new_p);
                      }
                      break;
                    }
                  }
                }
              }

              current.pattern.children[0].children[0] = resolved_dst;
              if (!out.empty() && out.back().pattern.IsSet() &&
                  out.back().pattern.children.size() == 2 &&
                  out.back().pattern.children[0].op == RtlOp::kReg &&
                  !out.back().pattern.children[0].IsArgPointerReg() &&
                  out.back().pattern.children[0].RegNo() == src.RegNo() &&
                  out.back().pattern.children[0].mode == src.mode &&
                  out.back().pattern.children[1].op == RtlOp::kReg &&
                  !out.back().pattern.children[1].IsArgPointerReg() &&
                  out.back().pattern.children[1].mode == src.mode &&
                  InsnHasOnlyOptionalDeadNoteOn(out.back(),
                                                out.back().pattern.children[1].RegNo())) {
                const int md_hr =
                    EffectiveHardReg(out.back().pattern.children[1].RegNo(), reg_renumber);
                int rhs_occ = 0;
                current.pattern.children[0].children[1].Visit([&](const RtlExpr& n) {
                  if (n.op == RtlOp::kReg && !n.IsArgPointerReg() && n.RegNo() == src.RegNo()) {
                    ++rhs_occ;
                  }
                });
                if (md_hr >= 64 && md_hr <= 66 && rhs_occ == 1) {
                  ReplaceRegInExpr(&current.pattern.children[0].children[1], src.RegNo(), src.mode,
                                   out.back().pattern.children[1]);
                  out.pop_back();
                }
              }
              if (reversed_reload_regs != nullptr) {
                for (int w = 0; w < nw; ++w) {
                  reversed_reload_regs->insert(reload_hr + w);
                }
              }
              if (proven_spill_regs != nullptr) {
                for (int w = 0; w < nw; ++w) {
                  proven_spill_regs->insert(reload_hr + w);
                }
              }
              if (folded_scratch_pseudos != nullptr && src.IsPseudoReg()) {
                folded_scratch_pseudos->insert(src.RegNo());
              }
              if (unified_target_pseudos != nullptr && dst.IsPseudoReg()) {
                unified_target_pseudos->insert(dst.RegNo());
              }
              consumed_set_dest_reload = true;
            }
          }
        }
      }

      std::vector<RtlPatternAndNotes> pre_copies;
      if (!clobber_hr_to_child_idx.empty()) {
        size_t lookahead = i + (consumed_set_dest_reload ? 2 : 1);
        while (lookahead < insns->size()) {
          const RtlPatternAndNotes& mv = (*insns)[lookahead];
          if (!InsnHasOnlyDeadOrUnusedNotes(mv) || mv.pattern.op != RtlOp::kSet ||
              mv.pattern.children.size() != 2) {
            break;
          }
          const RtlExpr& dst = mv.pattern.children[0];
          const RtlExpr& src = mv.pattern.children[1];
          if (dst.op != RtlOp::kReg || src.op != RtlOp::kReg || dst.IsArgPointerReg() ||
              src.IsArgPointerReg() || dst.mode != src.mode) {
            break;
          }
          const int orig_hr = EffectiveHardReg(dst.RegNo(), reg_renumber);
          const int reload_hr = EffectiveHardReg(src.RegNo(), reg_renumber);
          auto clob_it = clobber_hr_to_child_idx.find(reload_hr);
          auto orig_it = set_hr_to_reg_expr.find(orig_hr);
          if (clob_it == clobber_hr_to_child_idx.end() || set_dest_hrs.contains(reload_hr) ||
              orig_it == set_hr_to_reg_expr.end() || orig_it->second.mode != dst.mode) {
            break;
          }
          if (src.IsPseudoReg()) {
            auto sum_it = summaries.find(src.RegNo());
            if (sum_it == summaries.end() || sum_it->second.multi_block ||
                sum_it->second.use_count != 1 || sum_it->second.def_count != 0) {
              break;
            }
          }
          const RtlExpr orig_in_par = orig_it->second;
          bool lifted_addr_pseudo_copy = false;
          if (dst.IsPseudoReg() && !orig_in_par.IsPseudoReg()) {
            auto dst_sum_it = summaries.find(dst.RegNo());
            if (dst_sum_it == summaries.end() || dst_sum_it->second.multi_block ||
                dst_sum_it->second.def_count != 1) {
              break;
            }
            if (dst_sum_it->second.use_count > 0) {
              if (!orig_in_par.IsHardReg() || set_dest_hrs.contains(orig_hr) ||
                  current.pattern.children.empty() ||
                  current.pattern.children[0].op != RtlOp::kSet) {
                break;
              }
              const bool referenced_at_or_before =
                  std::any_of(insns->begin(), insns->begin() + static_cast<std::ptrdiff_t>(i + 1),
                              [&](const RtlPatternAndNotes& prev) {
                                return prev.pattern.ContainsReg(dst.RegNo());
                              });
              if (referenced_at_or_before ||
                  !ReplaceRegInExpr(&current.pattern.children[0], orig_in_par.RegNo(),
                                    orig_in_par.mode, dst)) {
                break;
              }
              RtlPatternAndNotes pre_copy;
              pre_copy.pattern = RtlExpr::MakeSet(dst, orig_in_par);
              pre_copies.push_back(std::move(pre_copy));
              RemoveDeadOrUnusedNotesForReg(&current.reg_notes, orig_in_par.RegNo());
              if (unified_target_pseudos != nullptr) {
                unified_target_pseudos->insert(dst.RegNo());
              }
              lifted_addr_pseudo_copy = true;
            }
          }
          const size_t child_idx = clob_it->second;
          current.pattern.children[child_idx].children[0] = orig_in_par;
          clobber_hr_to_child_idx.erase(clob_it);
          if (reversed_reload_regs != nullptr && reload_hr >= 0) {
            reversed_reload_regs->insert(reload_hr);
          }
          if (proven_spill_regs != nullptr && reload_hr >= 0) {
            proven_spill_regs->insert(reload_hr);
          }
          if (folded_scratch_pseudos != nullptr && src.IsPseudoReg()) {
            folded_scratch_pseudos->insert(src.RegNo());
          }
          if (folded_scratch_pseudos != nullptr && dst.IsPseudoReg() &&
              !orig_in_par.IsPseudoReg() && !lifted_addr_pseudo_copy) {
            folded_scratch_pseudos->insert(dst.RegNo());
          }
          if (dst.IsPseudoReg() && orig_in_par.IsPseudoReg() &&
              dst.RegNo() != orig_in_par.RegNo()) {
            if (unify_pseudo_map != nullptr) {
              (*unify_pseudo_map)[dst.RegNo()] = orig_in_par.RegNo();
            }
            if (unified_target_pseudos != nullptr) {
              unified_target_pseudos->insert(orig_in_par.RegNo());
            }
            RemoveDeadOrUnusedNotesForReg(&current.reg_notes, orig_in_par.RegNo());
          }
          ++lookahead;
        }
        i = lookahead - 1;
      } else if (consumed_set_dest_reload) {
        ++i;
      }
      for (auto it = pre_copies.rbegin(); it != pre_copies.rend(); ++it) {
        out.push_back(std::move(*it));
      }
    }
    out.push_back(std::move(current));
  }

  *insns = std::move(out);
}

bool IsFprOnlyRhsExpr(const RtlExpr& rhs) {
  const bool fp_mode = (rhs.mode == RtlMachineMode::kSF || rhs.mode == RtlMachineMode::kDF);
  switch (rhs.op) {
    case RtlOp::kPlus:
    case RtlOp::kMinus:
    case RtlOp::kMult:
    case RtlOp::kDiv:
    case RtlOp::kNeg:
    case RtlOp::kAbs:
    case RtlOp::kSqrt:
    case RtlOp::kFloat:
    case RtlOp::kUnsignedFloat:
    case RtlOp::kFloatExtend:
    case RtlOp::kFloatTruncate:
      return fp_mode;
    case RtlOp::kFix:
    case RtlOp::kUnsignedFix:
      return !rhs.children.empty() && (rhs.children[0].mode == RtlMachineMode::kSF ||
                                       rhs.children[0].mode == RtlMachineMode::kDF);
    case RtlOp::kEq:
    case RtlOp::kNe:
    case RtlOp::kLt:
    case RtlOp::kLe:
    case RtlOp::kGt:
    case RtlOp::kGe:
      return !rhs.children.empty() && (rhs.children[0].mode == RtlMachineMode::kSF ||
                                       rhs.children[0].mode == RtlMachineMode::kDF);
    default:
      return false;
  }
}

bool IsFprOnlyDestRhsExpr(const RtlExpr& rhs) {
  if (rhs.mode != RtlMachineMode::kSF && rhs.mode != RtlMachineMode::kDF) {
    return false;
  }
  switch (rhs.op) {
    case RtlOp::kPlus:
    case RtlOp::kMinus:
    case RtlOp::kMult:
    case RtlOp::kDiv:
    case RtlOp::kNeg:
    case RtlOp::kAbs:
    case RtlOp::kSqrt:
    case RtlOp::kFloat:
    case RtlOp::kUnsignedFloat:
    case RtlOp::kFloatExtend:
    case RtlOp::kFloatTruncate:
      return true;
    default:
      return false;
  }
}

bool IsHardRegRangeDeadFromInsn(
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks,
    const std::vector<RtlBasicBlock>& rpo_blocks, size_t block_idx,
    const std::vector<RtlPatternAndNotes>& cur_insns, size_t start_idx,
    const std::vector<bool>* cur_dropped, int start_hr, int nwords,
    const absl::flat_hash_map<int, int>& reg_renumber, bool gp64, bool fp64,
    bool check_implicit_return_regs) {
  if (start_hr < 0 || nwords <= 0) {
    return false;
  }
  const uint32_t init_mask = (nwords >= 32) ? ~uint32_t{0} : ((uint32_t{1} << nwords) - 1);
  auto overlaps_word_mask = [&](int r, RtlMachineMode m) -> uint32_t {
    const int hr = EffectiveHardReg(r, reg_renumber);
    if (hr < 0) {
      return 0;
    }
    const int nw = std::max(1, MipsHardRegNregs(hr, m, gp64, fp64));
    uint32_t mask = 0;
    for (int k = 0; k < nw; ++k) {
      const int off = (hr + k) - start_hr;
      if (off >= 0 && off < nwords) {
        mask |= (uint32_t{1} << off);
      }
    }
    return mask;
  };

  auto step_insn_mask = [&](const RtlPatternAndNotes& pn, uint32_t* mask) -> bool {
    const RtlExpr& pat = pn.pattern;
    uint32_t read_mask = 0;
    auto scan_reads = [&](const RtlExpr& elem) {
      if (elem.op == RtlOp::kClobber) {
        return;
      }
      if (elem.op == RtlOp::kSet && elem.children.size() >= 2) {
        const RtlExpr& d = elem.children[0];
        if (d.op != RtlOp::kReg) {
          d.Visit([&](const RtlExpr& n) {
            if (n.op == RtlOp::kReg && !n.IsArgPointerReg()) {
              read_mask |= overlaps_word_mask(n.RegNo(), n.mode);
            }
          });
        }
        for (size_t c = 1; c < elem.children.size(); ++c) {
          elem.children[c].Visit([&](const RtlExpr& n) {
            if (n.op == RtlOp::kReg && !n.IsArgPointerReg()) {
              read_mask |= overlaps_word_mask(n.RegNo(), n.mode);
            }
          });
        }
        return;
      }
      elem.Visit([&](const RtlExpr& n) {
        if (n.op == RtlOp::kReg && !n.IsArgPointerReg()) {
          read_mask |= overlaps_word_mask(n.RegNo(), n.mode);
        }
      });
    };
    if (pat.op == RtlOp::kParallel) {
      for (const RtlExpr& elem : pat.children) {
        scan_reads(elem);
      }
    } else {
      scan_reads(pat);
    }
    for (const RtlExpr& fu : pn.call_fusage) {
      scan_reads(fu);
    }
    if ((read_mask & *mask) != 0) {
      return false;
    }

    if (IsCallPattern(pat)) {
      for (int w = 0; w < nwords; ++w) {
        const int hr = start_hr + w;
        if ((hr >= 0 && hr <= 15) || hr == 24 || hr == 25 || hr == 31 || (hr >= 32 && hr <= 51) ||
            (hr >= 64 && hr <= 67)) {
          *mask &= ~(uint32_t{1} << w);
        }
      }
    }
    auto scan_kills = [&](const RtlExpr& elem) {
      if ((elem.op == RtlOp::kSet || elem.op == RtlOp::kClobber) && !elem.children.empty() &&
          elem.children[0].op == RtlOp::kReg && !elem.children[0].IsArgPointerReg()) {
        *mask &= ~overlaps_word_mask(elem.children[0].RegNo(), elem.children[0].mode);
      }
    };
    if (pat.op == RtlOp::kParallel) {
      for (const RtlExpr& elem : pat.children) {
        scan_kills(elem);
      }
    } else {
      scan_kills(pat);
    }
    return true;
  };

  // Per `flow.c:1020-1075` (`life_analysis`), only `STACK_POINTER_REGNUM` (29),
  // `FRAME_POINTER_REGNUM` (30), and `global_regs` are implicitly live at
  // function exit; return values are kept live solely by the explicit
  // `(use (reg/i:...))` emitted by `function.c:5380-5428`. When any exit block
  // already carries an explicit `(use (reg/i:...))`, `step_insn_mask` checks
  // the actual return register(s), so other return regs (e.g. `$f1` when the
  // function returns in `v0`) are not implicitly live at exit. Even without an
  // explicit return `USE`, `config/mips/mips.h:1891-1912`
  // (`FUNCTION_VALUE_REGNO_P`) only starts return values at `2` (`v0`) or `32`
  // (`$f0`), so trailing word `3` / `33` is not live once word `2` / `32` of
  // the same range has been killed.
  bool has_explicit_return_use = false;
  if (check_implicit_return_regs) {
    const size_t nb = std::min(all_parsed_blocks.size(), rpo_blocks.size());
    for (size_t b_idx = 0; b_idx < nb && !has_explicit_return_use; ++b_idx) {
      if (!rpo_blocks[b_idx].successors.empty() || !rpo_blocks[b_idx].addr_vec_targets.empty()) {
        continue;
      }
      const std::vector<RtlPatternAndNotes>& exit_insns =
          (b_idx == block_idx) ? cur_insns : all_parsed_blocks[b_idx];
      for (size_t k = 0; k < exit_insns.size(); ++k) {
        if (b_idx == block_idx && cur_dropped != nullptr && k < cur_dropped->size() &&
            (*cur_dropped)[k]) {
          continue;
        }
        const RtlExpr& pat = exit_insns[k].pattern;
        if (pat.op == RtlOp::kUse && pat.children.size() == 1 && pat.children[0].IsHardReg() &&
            pat.children[0].flags.integrated) {
          has_explicit_return_use = true;
          break;
        }
      }
    }
  }

  auto has_live_exit_reg = [&](uint32_t mask) -> bool {
    for (int w = 0; w < nwords; ++w) {
      if ((mask & (uint32_t{1} << w)) != 0) {
        const int hr = start_hr + w;
        if (hr == 29 || hr == 30) {
          return true;
        }
        if (check_implicit_return_regs && !has_explicit_return_use) {
          if (hr == 2 || hr == 32) {
            return true;
          }
          if ((hr == 3 && (start_hr != 2 || (mask & uint32_t{1}) != 0)) ||
              (hr == 33 && (start_hr != 32 || (mask & uint32_t{1}) != 0))) {
            return true;
          }
        }
      }
    }
    return false;
  };

  uint32_t alive_mask = init_mask;
  for (size_t k = start_idx; k < cur_insns.size() && alive_mask != 0; ++k) {
    if (cur_dropped != nullptr && k < cur_dropped->size() && (*cur_dropped)[k]) {
      continue;
    }
    if (!step_insn_mask(cur_insns[k], &alive_mask)) {
      return false;
    }
  }

  if (alive_mask == 0) {
    return true;
  }
  if (block_idx >= rpo_blocks.size()) {
    return false;
  }
  if (rpo_blocks[block_idx].successors.empty() && rpo_blocks[block_idx].addr_vec_targets.empty()) {
    return !has_live_exit_reg(alive_mask);
  }

  std::vector<uint32_t> seen_entry_masks(all_parsed_blocks.size(), 0);
  std::vector<std::pair<size_t, uint32_t>> worklist;
  auto push_succs = [&](size_t b_idx, uint32_t mask) -> bool {
    auto push_one = [&](size_t succ) -> bool {
      if (succ >= all_parsed_blocks.size() || succ >= rpo_blocks.size()) {
        return false;
      }
      const uint32_t new_bits = mask & ~seen_entry_masks[succ];
      if (new_bits != 0) {
        seen_entry_masks[succ] |= new_bits;
        worklist.emplace_back(succ, new_bits);
      }
      return true;
    };
    for (size_t succ : rpo_blocks[b_idx].successors) {
      if (!push_one(succ)) {
        return false;
      }
    }
    for (size_t succ : rpo_blocks[b_idx].addr_vec_targets) {
      if (!push_one(succ)) {
        return false;
      }
    }
    return true;
  };
  if (!push_succs(block_idx, alive_mask)) {
    return false;
  }

  while (!worklist.empty()) {
    auto [blk, mask] = worklist.back();
    worklist.pop_back();
    const std::vector<RtlPatternAndNotes>& blk_insns = all_parsed_blocks[blk];
    for (size_t k = 0; k < blk_insns.size() && mask != 0; ++k) {
      if (blk == block_idx && cur_dropped != nullptr && k < cur_dropped->size() &&
          (*cur_dropped)[k]) {
        continue;
      }
      if (!step_insn_mask(blk_insns[k], &mask)) {
        return false;
      }
    }
    if (mask == 0) {
      continue;
    }
    if (rpo_blocks[blk].successors.empty() && rpo_blocks[blk].addr_vec_targets.empty()) {
      if (has_live_exit_reg(mask)) {
        return false;
      }
      continue;
    }
    if (!push_succs(blk, mask)) {
      return false;
    }
  }
  return true;
}

bool IsHardRegRangeDeadAfterInsn(
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks,
    const std::vector<RtlBasicBlock>& rpo_blocks, size_t block_idx,
    const std::vector<RtlPatternAndNotes>& cur_insns, size_t after_idx,
    const std::vector<bool>* cur_dropped, int start_hr, int nwords,
    const absl::flat_hash_map<int, int>& reg_renumber, bool gp64, bool fp64,
    bool check_implicit_return_regs) {
  return IsHardRegRangeDeadFromInsn(all_parsed_blocks, rpo_blocks, block_idx, cur_insns,
                                    after_idx + 1, cur_dropped, start_hr, nwords, reg_renumber,
                                    gp64, fp64, check_implicit_return_regs);
}

// Mirrors `reload1.c:3965-3981` (`reload_as_needed`): reload-register
// inheritance (`reg_reloaded_contents[]`) is invalidated at `CODE_LABEL`s and
// `CALL_INSN`s, NOT at conditional `JUMP_INSN`s. Inheritance may therefore
// continue linearly from `cur_b` into unlabeled fallthrough block `cur_b + 1`
// provided `cur_b + 1` has no `CODE_LABEL`, `cur_b` is its sole predecessor,
// `cur_b` does not end in a barrier/unconditional jump, and `[hr, hr + nw)` is
// dead on every taken-branch successor of `cur_b`.
bool IsCondJumpPattern(const RtlExpr& pat) {
  return pat.op == RtlOp::kSet && pat.children.size() == 2 && pat.children[0].op == RtlOp::kPc &&
         pat.children[1].op == RtlOp::kIfThenElse;
}

bool CanFallthroughContinueReloadInheritance(
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks,
    const std::vector<RtlBasicBlock>& rpo_blocks, size_t cur_b, int hr, int nw,
    const absl::flat_hash_map<int, int>& reg_renumber, bool gp64, bool fp64) {
  const size_t next_b = cur_b + 1;
  if (next_b >= all_parsed_blocks.size() || next_b >= rpo_blocks.size() ||
      rpo_blocks[next_b].has_label || rpo_blocks[cur_b].has_trailing_barrier) {
    return false;
  }
  const auto& succs = rpo_blocks[cur_b].successors;
  if (std::find(succs.begin(), succs.end(), next_b) == succs.end()) {
    return false;
  }
  const auto& cur_insns = all_parsed_blocks[cur_b];
  if (!cur_insns.empty() && IsControlFlowBoundaryPattern(cur_insns.back().pattern) &&
      !IsCondJumpPattern(cur_insns.back().pattern)) {
    return false;
  }
  for (size_t other_b = 0; other_b < rpo_blocks.size(); ++other_b) {
    if (other_b == cur_b) {
      continue;
    }
    const auto& os = rpo_blocks[other_b].successors;
    const auto& oa = rpo_blocks[other_b].addr_vec_targets;
    if (std::find(os.begin(), os.end(), next_b) != os.end() ||
        std::find(oa.begin(), oa.end(), next_b) != oa.end()) {
      return false;
    }
  }
  for (size_t succ : succs) {
    if (succ == next_b) {
      continue;
    }
    if (succ >= all_parsed_blocks.size() ||
        !IsHardRegRangeDeadFromInsn(all_parsed_blocks, rpo_blocks, succ, all_parsed_blocks[succ],
                                    /*start_idx=*/0, /*cur_dropped=*/nullptr, hr, nw, reg_renumber,
                                    gp64, fp64, /*check_implicit_return_regs=*/true)) {
      return false;
    }
  }
  for (size_t succ : rpo_blocks[cur_b].addr_vec_targets) {
    if (succ == next_b) {
      continue;
    }
    if (succ >= all_parsed_blocks.size() ||
        !IsHardRegRangeDeadFromInsn(all_parsed_blocks, rpo_blocks, succ, all_parsed_blocks[succ],
                                    /*start_idx=*/0, /*cur_dropped=*/nullptr, hr, nw, reg_renumber,
                                    gp64, fp64, /*check_implicit_return_regs=*/true)) {
      return false;
    }
  }
  return true;
}

int FirstRegPreorderIndex(const RtlExpr& expr, int target_regno) {
  int idx = 0;
  int found = -1;
  expr.Visit([&](const RtlExpr& n) {
    if (found < 0 && n.op == RtlOp::kReg && !n.IsArgPointerReg() && n.RegNo() == target_regno) {
      found = idx;
    }
    ++idx;
  });
  return (found >= 0) ? found : idx;
}

int CountRegOccurrencesInExpr(const RtlExpr& expr, int target_regno) {
  int count = 0;
  expr.Visit([&](const RtlExpr& n) {
    if (n.op == RtlOp::kReg && !n.IsArgPointerReg() && n.RegNo() == target_regno) {
      ++count;
    }
  });
  return count;
}

bool ExprContainsRegInsideMem(const RtlExpr& expr, int target_regno, bool inside_mem) {
  if (expr.op == RtlOp::kReg && !expr.IsArgPointerReg() && expr.RegNo() == target_regno) {
    return inside_mem;
  }
  const bool next_inside_mem = inside_mem || expr.op == RtlOp::kMem;
  for (const RtlExpr& ch : expr.children) {
    if (ExprContainsRegInsideMem(ch, target_regno, next_inside_mem)) {
      return true;
    }
  }
  return false;
}

bool FoldMdGprInputReloads(const std::vector<RtlBasicBlock>& rpo_blocks, int opt_level, bool gp64,
                           bool fp64, const absl::flat_hash_map<int, int>& reg_renumber,
                           const absl::flat_hash_map<int, PseudoUseSummary>& summaries,
                           std::vector<std::vector<RtlPatternAndNotes>>* all_parsed_blocks,
                           absl::flat_hash_set<int>* reversed_reload_regs,
                           absl::flat_hash_set<int>* proven_spill_regs,
                           absl::flat_hash_set<int>* folded_scratch_pseudos,
                           absl::flat_hash_set<int>* target_note_pseudos) {
  bool any_folded = false;
  for (size_t b = 0; b < all_parsed_blocks->size(); ++b) {
    std::vector<RtlPatternAndNotes>& insns = (*all_parsed_blocks)[b];
    if (insns.size() < 2) {
      continue;
    }
    std::vector<bool> drop_md_in(insns.size(), false);
    for (int idx = static_cast<int>(insns.size()) - 2; idx >= 0; --idx) {
      const size_t i = static_cast<size_t>(idx);
      if (drop_md_in[i]) {
        continue;
      }
      const RtlPatternAndNotes& in_insn = insns[i];
      if (in_insn.pattern.op != RtlOp::kSet || in_insn.pattern.children.size() != 2) {
        continue;
      }
      const RtlExpr& r_gpr_expr = in_insn.pattern.children[0];
      const RtlExpr& p_md_expr = in_insn.pattern.children[1];
      const bool is_o0_di_md_input = opt_level == 0 && !gp64 &&
                                     r_gpr_expr.mode == RtlMachineMode::kDI &&
                                     p_md_expr.mode == RtlMachineMode::kDI;
      if (r_gpr_expr.op != RtlOp::kReg || !p_md_expr.IsPseudoReg() ||
          r_gpr_expr.IsArgPointerReg() || r_gpr_expr.flags.Any() || p_md_expr.flags.Any() ||
          (!is_o0_di_md_input &&
           (r_gpr_expr.mode != RtlMachineMode::kSI || p_md_expr.mode != RtlMachineMode::kSI)) ||
          !InsnHasOnlyOptionalDeadNoteOn(in_insn, p_md_expr.RegNo())) {
        continue;
      }
      const int r_gpr = r_gpr_expr.RegNo();
      const int p_md = p_md_expr.RegNo();
      const int gpr_hr = EffectiveHardReg(r_gpr, reg_renumber);
      const int md_hr = EffectiveHardReg(p_md, reg_renumber);
      if (gpr_hr < 2 || gpr_hr >= 32 ||
          (is_o0_di_md_input ? (md_hr != 64) : (md_hr != 64 && md_hr != 65))) {
        continue;
      }
      if (r_gpr >= kFirstPseudoRegister) {
        auto sum_it = summaries.find(r_gpr);
        if (sum_it == summaries.end() || sum_it->second.multi_block ||
            sum_it->second.def_count != 1 || sum_it->second.use_count != 1) {
          continue;
        }
      }

      for (size_t op_idx = i + 1; op_idx < insns.size(); ++op_idx) {
        if (drop_md_in[op_idx]) {
          continue;
        }
        RtlPatternAndNotes& op_insn = insns[op_idx];
        const RtlOp rhs_op =
            (op_insn.pattern.op == RtlOp::kSet && op_insn.pattern.children.size() == 2)
                ? op_insn.pattern.children[1].op
                : RtlOp::kUnknown;
        const bool is_opt_mem_store = (opt_level > 0 || is_o0_di_md_input) &&
                                      rhs_op == RtlOp::kReg && op_insn.pattern.op == RtlOp::kSet &&
                                      !op_insn.pattern.children.empty() &&
                                      op_insn.pattern.children[0].op == RtlOp::kMem;
        const bool unsupported_rhs_op =
            is_o0_di_md_input
                ? !is_opt_mem_store
                : ((!is_opt_mem_store && rhs_op == RtlOp::kReg) || rhs_op == RtlOp::kMem ||
                   rhs_op == RtlOp::kDiv || rhs_op == RtlOp::kUdiv || rhs_op == RtlOp::kMod ||
                   rhs_op == RtlOp::kUmod || rhs_op == RtlOp::kMult);
        if (op_insn.pattern.op == RtlOp::kSet && op_insn.pattern.children.size() == 2 &&
            !IsCallPattern(op_insn.pattern) && !IsControlFlowBoundaryPattern(op_insn.pattern) &&
            !unsupported_rhs_op &&
            !(op_insn.pattern.children[0].op != RtlOp::kReg &&
              op_insn.pattern.children[0].ContainsReg(r_gpr)) &&
            CountRegOccurrencesInExpr(op_insn.pattern.children[1], r_gpr) == 1 &&
            !ExprContainsRegInsideMem(op_insn.pattern.children[1], r_gpr, false)) {
          const bool overwritten_by_op =
              op_insn.pattern.children[0].op == RtlOp::kReg &&
              !op_insn.pattern.children[0].IsArgPointerReg() &&
              EffectiveHardReg(op_insn.pattern.children[0].RegNo(), reg_renumber) == gpr_hr &&
              op_insn.pattern.children[0].mode == r_gpr_expr.mode;
          const int gpr_nw = std::max(1, MipsHardRegNregs(gpr_hr, r_gpr_expr.mode, gp64, fp64));
          if (r_gpr < kFirstPseudoRegister && !overwritten_by_op &&
              !IsHardRegRangeDeadAfterInsn(*all_parsed_blocks, rpo_blocks, b, insns, op_idx,
                                           &drop_md_in, gpr_hr, gpr_nw, reg_renumber, gp64, fp64,
                                           /*check_implicit_return_regs=*/false)) {
            break;
          }
          if (!ReplaceRegInExpr(&op_insn.pattern.children[1], r_gpr, r_gpr_expr.mode, p_md_expr)) {
            break;
          }
          if (!overwritten_by_op) {
            RemoveDeadOrUnusedNotesForReg(&op_insn.reg_notes, r_gpr);
          }
          if (p_md >= kFirstPseudoRegister) {
            for (RtlRegNote& ex : op_insn.reg_notes) {
              if (ex.kind == RtlMachineMode::kRegDead && ex.datum.IsHardReg() &&
                  !ex.datum.IsArgPointerReg() && ex.datum.RegNo() == md_hr) {
                ex.datum.SetRegNo(p_md);
              }
            }
            RemoveDeadOrUnusedNotesForReg(&op_insn.reg_notes, md_hr);
            if (target_note_pseudos != nullptr) {
              target_note_pseudos->insert(p_md);
            }
          }
          for (const RtlRegNote& n : in_insn.reg_notes) {
            if (n.kind == RtlMachineMode::kRegDead && n.datum.op == RtlOp::kReg &&
                !n.datum.IsArgPointerReg()) {
              const int dead_reg = n.datum.RegNo();
              const bool already_has_dead = std::any_of(
                  op_insn.reg_notes.begin(), op_insn.reg_notes.end(), [&](const RtlRegNote& ex) {
                    return ex.kind == RtlMachineMode::kRegDead && ex.datum.op == RtlOp::kReg &&
                           !ex.datum.IsArgPointerReg() && ex.datum.RegNo() == dead_reg;
                  });
              if (!already_has_dead) {
                const int my_ord = FirstRegPreorderIndex(op_insn.pattern.children[1], dead_reg);
                auto ins_it = std::find_if(
                    op_insn.reg_notes.begin(), op_insn.reg_notes.end(), [&](const RtlRegNote& ex) {
                      if (ex.kind == RtlMachineMode::kRegEquiv) {
                        return false;
                      }
                      if (ex.kind != RtlMachineMode::kRegDead || ex.datum.op != RtlOp::kReg ||
                          ex.datum.IsArgPointerReg()) {
                        return true;
                      }
                      return FirstRegPreorderIndex(op_insn.pattern.children[1], ex.datum.RegNo()) >
                             my_ord;
                    });
                op_insn.reg_notes.insert(ins_it, n);
              }
              if (target_note_pseudos != nullptr && n.datum.IsPseudoReg() &&
                  r_gpr >= kFirstPseudoRegister) {
                target_note_pseudos->insert(dead_reg);
              }
            }
          }
          drop_md_in[i] = true;
          any_folded = true;
          if (reversed_reload_regs != nullptr) {
            reversed_reload_regs->insert(gpr_hr);
          }
          if (proven_spill_regs != nullptr && !overwritten_by_op) {
            proven_spill_regs->insert(gpr_hr);
          }
          if (folded_scratch_pseudos != nullptr && r_gpr >= kFirstPseudoRegister) {
            folded_scratch_pseudos->insert(r_gpr);
          }
          break;
        }

        const bool inter_conflict =
            (r_gpr < kFirstPseudoRegister) || opt_level < 2 || op_insn.pattern.op == RtlOp::kNote ||
            IsCallPattern(op_insn.pattern) || IsControlFlowBoundaryPattern(op_insn.pattern) ||
            op_insn.pattern.ContainsReg(r_gpr) ||
            InsnWritesOrClobbersRegOrEffHr(op_insn.pattern, reg_renumber, gp64, fp64, p_md,
                                           md_hr) ||
            InsnWritesOrClobbersRegOrEffHr(op_insn.pattern, reg_renumber, gp64, fp64, r_gpr,
                                           gpr_hr);
        if (inter_conflict) {
          break;
        }
      }
    }
    std::vector<RtlPatternAndNotes> compact;
    compact.reserve(insns.size());
    for (size_t i = 0; i < insns.size(); ++i) {
      if (!drop_md_in[i]) {
        compact.push_back(std::move(insns[i]));
      }
    }
    insns = std::move(compact);
  }
  return any_folded;
}

bool IsSingleUseMdScratchHardGprBeforeCall(const std::vector<RtlPatternAndNotes>& insns,
                                           size_t mv_idx, const std::vector<bool>& drop_hi,
                                           int dst_hr,
                                           const absl::flat_hash_map<int, int>& reg_renumber,
                                           bool gp64, bool fp64) {
  if (dst_hr < 2 || dst_hr >= 32) {
    return false;
  }
  size_t op_idx = insns.size();
  for (size_t k = mv_idx + 1; k < insns.size(); ++k) {
    if (drop_hi[k]) {
      continue;
    }
    const RtlPatternAndNotes& op_insn = insns[k];
    if (op_insn.pattern.op == RtlOp::kSet && op_insn.pattern.children.size() == 2 &&
        !IsCallPattern(op_insn.pattern) && !IsControlFlowBoundaryPattern(op_insn.pattern) &&
        !op_insn.pattern.children[0].ContainsReg(dst_hr) &&
        CountRegOccurrencesInExpr(op_insn.pattern.children[1], dst_hr) == 1 &&
        !ExprContainsRegInsideMem(op_insn.pattern.children[1], dst_hr, false)) {
      const RtlOp rhs_op = op_insn.pattern.children[1].op;
      if (rhs_op != RtlOp::kReg && rhs_op != RtlOp::kMem && rhs_op != RtlOp::kDiv &&
          rhs_op != RtlOp::kUdiv && rhs_op != RtlOp::kMod && rhs_op != RtlOp::kUmod &&
          rhs_op != RtlOp::kMult) {
        op_idx = k;
      }
      break;
    }
    if (op_insn.pattern.ContainsReg(dst_hr) || IsCallPattern(op_insn.pattern) ||
        IsControlFlowBoundaryPattern(op_insn.pattern) ||
        InsnWritesOrClobbersRegOrEffHr(op_insn.pattern, reg_renumber, gp64, fp64, dst_hr, dst_hr)) {
      return false;
    }
  }
  if (op_idx >= insns.size()) {
    return false;
  }
  bool saw_arg0_setup = false;
  for (size_t k = op_idx + 1; k < insns.size(); ++k) {
    if (drop_hi[k]) {
      continue;
    }
    const RtlPatternAndNotes& cur = insns[k];
    if (IsCallPattern(cur.pattern)) {
      return saw_arg0_setup;
    }
    if (cur.pattern.ContainsReg(dst_hr) || IsControlFlowBoundaryPattern(cur.pattern) ||
        InsnWritesOrClobbersRegOrEffHr(cur.pattern, reg_renumber, gp64, fp64, dst_hr, dst_hr)) {
      return false;
    }
    if (cur.pattern.op == RtlOp::kSet && cur.pattern.children.size() == 2 &&
        cur.pattern.children[0].IsHardReg() && cur.pattern.children[0].RegNo() == 4) {
      saw_arg0_setup = true;
    }
  }
  return false;
}

// Mirrors `reload1.c:5641-6130` (`emit_reload_insns`) & `global.c:594-607`:
// returns true when `(set (reg:SI mv_dst) (reg:SI 64/65))` at `mv_idx > i + 1`
// is an input reload of a `HI_REG`/`LO_REG`-allocated single-block single-def
// single-use pseudo whose sole consumer lies after `mv_idx` without any
// intervening `MD_REGS` clobber or control-flow boundary.
bool CanFoldMdInputReloadPseudo(const std::vector<RtlPatternAndNotes>& insns,
                                const std::vector<bool>& drop_hi, size_t mv_idx, int opt_level,
                                int md_regno, int md_hr, RtlMachineMode md_mode,
                                const RtlExpr& mv_dst,
                                const absl::flat_hash_map<int, int>& reg_renumber,
                                const absl::flat_hash_map<int, PseudoUseSummary>& summaries,
                                bool gp64, bool fp64) {
  if (md_regno >= kFirstPseudoRegister || md_mode != RtlMachineMode::kSI ||
      (md_hr != 64 && md_hr != 65) || !mv_dst.IsPseudoReg() || mv_dst.flags.Any()) {
    return false;
  }
  const auto dst_sum = summaries.find(mv_dst.RegNo());
  if (dst_sum == summaries.end() || dst_sum->second.multi_block || dst_sum->second.def_count != 1 ||
      dst_sum->second.use_count != 1 || dst_sum->second.used_in_special_context) {
    return false;
  }
  for (size_t k = mv_idx + 1; k < insns.size(); ++k) {
    if (drop_hi[k]) {
      continue;
    }
    const RtlPatternAndNotes& cur = insns[k];
    if (cur.pattern.ContainsReg(mv_dst.RegNo())) {
      if (IsControlFlowBoundaryPattern(cur.pattern) || IsCallPattern(cur.pattern) ||
          ExprContainsRegInsideMem(cur.pattern, mv_dst.RegNo(), /*inside_mem=*/false)) {
        return false;
      }
      if (cur.pattern.IsSet() && cur.pattern.children.size() == 2) {
        const RtlExpr& cdst = cur.pattern.SetDest();
        const RtlExpr& csrc = cur.pattern.SetSrc();
        // Mirrors `config/mips/mips.md:3290-3292` (`movsi_internal2` `=d,*x`)
        // and `FoldMdGprInputReloads`: plain reg-to-reg moves match `HI`/`LO`
        // directly without an input reload, and `MD_REGS`-clobbering ops
        // (`div`/`udiv`/`mod`/`umod`/`mult`) cannot keep the operand in `HI`/`LO`.
        if ((cdst.IsReg() && csrc.IsReg()) || csrc.op == RtlOp::kDiv || csrc.op == RtlOp::kUdiv ||
            csrc.op == RtlOp::kMod || csrc.op == RtlOp::kUmod || csrc.op == RtlOp::kMult) {
          return false;
        }
      }
      return !InsnWritesOrClobbersRegOrEffHr(cur.pattern, reg_renumber, gp64, fp64, md_regno, 64) &&
             !InsnWritesOrClobbersRegOrEffHr(cur.pattern, reg_renumber, gp64, fp64, md_regno, 65) &&
             !InsnWritesOrClobbersRegOrEffHr(cur.pattern, reg_renumber, gp64, fp64, md_regno, 66);
    }
    if (opt_level < 2 || IsControlFlowBoundaryPattern(cur.pattern) || IsCallPattern(cur.pattern) ||
        InsnWritesOrClobbersRegOrEffHr(cur.pattern, reg_renumber, gp64, fp64, md_regno, 64) ||
        InsnWritesOrClobbersRegOrEffHr(cur.pattern, reg_renumber, gp64, fp64, md_regno, 65) ||
        InsnWritesOrClobbersRegOrEffHr(cur.pattern, reg_renumber, gp64, fp64, md_regno, 66)) {
      return false;
    }
  }
  return false;
}

bool FoldMdOutputReloads(const std::vector<RtlBasicBlock>& rpo_blocks, int opt_level, bool gp64,
                         bool fp64, absl::flat_hash_map<int, int>* reg_renumber_ptr,
                         const absl::flat_hash_map<int, PseudoUseSummary>& summaries,
                         std::vector<std::vector<RtlPatternAndNotes>>* all_parsed_blocks,
                         absl::flat_hash_set<int>* reversed_reload_regs,
                         absl::flat_hash_set<int>* proven_spill_regs,
                         absl::flat_hash_set<int>* folded_scratch_pseudos,
                         absl::flat_hash_set<int>* target_note_pseudos) {
  const absl::flat_hash_map<int, int>& reg_renumber = *reg_renumber_ptr;
  const auto saved_blocks_before_md = *all_parsed_blocks;
  absl::btree_set<int> md_folded_scratches;
  absl::btree_set<int> md_proven_scratches;
  absl::btree_set<int> md_reversed_gprs;
  absl::btree_set<int> md_target_notes;
  absl::btree_map<int, int> md_reassigned_renumber;
  bool folded_md_64 = false;
  bool folded_md_65 = false;

  for (size_t b = 0; b < all_parsed_blocks->size(); ++b) {
    std::vector<RtlPatternAndNotes>& insns = (*all_parsed_blocks)[b];
    if (insns.size() < 2) {
      continue;
    }
    std::vector<bool> drop_hi(insns.size(), false);
    for (size_t i = 0; i + 1 < insns.size(); ++i) {
      if (drop_hi[i]) {
        continue;
      }
      RtlPatternAndNotes& mul_insn = insns[i];
      if (mul_insn.pattern.op != RtlOp::kParallel || mul_insn.pattern.children.size() < 2) {
        continue;
      }
      RtlExpr& elem0 = mul_insn.pattern.children[0];
      if (elem0.op != RtlOp::kSet || elem0.children.size() != 2 ||
          elem0.children[0].op != RtlOp::kReg || elem0.children[0].IsArgPointerReg() ||
          elem0.children[0].flags.Any()) {
        continue;
      }
      const int md_regno = elem0.children[0].RegNo();
      const int md_hr = EffectiveHardReg(md_regno, reg_renumber);
      const RtlMachineMode md_mode = elem0.children[0].mode;
      const RtlOp rhs_op = elem0.children[1].op;
      const bool valid_md_pattern =
          (md_hr == 64 && md_mode == RtlMachineMode::kDI && rhs_op == RtlOp::kMult) ||
          (md_hr == 65 && md_mode == RtlMachineMode::kSI && rhs_op == RtlOp::kMult) ||
          (md_hr == 64 && md_mode == RtlMachineMode::kSI && rhs_op == RtlOp::kTruncate);
      if (!valid_md_pattern) {
        continue;
      }
      const int md_nw = std::max(1, MipsHardRegNregs(md_hr, md_mode, gp64, fp64));
      if (md_regno >= kFirstPseudoRegister) {
        auto sum_it = summaries.find(md_regno);
        if (sum_it == summaries.end() || sum_it->second.multi_block ||
            sum_it->second.def_count != 1 || sum_it->second.use_count != 1) {
          continue;
        }
      }

      const size_t max_md_mv_idx = insns.size() - 1;
      for (size_t mv_idx = i + 1; mv_idx <= max_md_mv_idx; ++mv_idx) {
        if (drop_hi[mv_idx]) {
          continue;
        }
        const RtlPatternAndNotes& mv_insn = insns[mv_idx];
        if (mv_insn.pattern.op == RtlOp::kSet && mv_insn.pattern.children.size() == 2) {
          const RtlExpr& mv_dst = mv_insn.pattern.children[0];
          const RtlExpr& mv_src = mv_insn.pattern.children[1];
          const bool valid_mv_dst =
              mv_dst.IsPseudoReg() || (mv_dst.IsHardReg() && mv_dst.RegNo() < 32);
          const bool matches_primary = mv_src.op == RtlOp::kReg && !mv_src.IsArgPointerReg() &&
                                       mv_src.mode == md_mode && mv_src.RegNo() == md_regno &&
                                       InsnHasOnlyOptionalDeadNoteOn(mv_insn, md_regno);
          const bool pseudo_md_dies_at_mv =
              md_regno < kFirstPseudoRegister ||
              std::any_of(
                  mv_insn.reg_notes.begin(), mv_insn.reg_notes.end(), [&](const RtlRegNote& n) {
                    return n.kind == RtlMachineMode::kRegDead && n.datum.op == RtlOp::kReg &&
                           !n.datum.IsArgPointerReg() && n.datum.RegNo() == md_regno;
                  });
          const bool is_md_input_reload_pseudo =
              mv_idx > i + 1 &&
              CanFoldMdInputReloadPseudo(insns, drop_hi, mv_idx, opt_level, md_regno, md_hr,
                                         md_mode, mv_dst, reg_renumber, summaries, gp64, fp64);
          bool allowed_non_adjacent_output_reload = true;
          if (mv_idx > i + 1 && (md_regno < kFirstPseudoRegister || opt_level < 2)) {
            allowed_non_adjacent_output_reload = false;
            if (opt_level >= 2) {
              // Mirrors `config/mips/mips.md:848-854, 963-1049` & `sched.c`:
              // at `-O2+`, `sched2` delays `mfhi`/`mflo` output reloads past
              // independent insns for all `MD_REGS` multiply patterns.
              allowed_non_adjacent_output_reload = true;
            } else if (opt_level == 0) {
              if (mv_dst.IsPseudoReg()) {
                auto dst_sum = summaries.find(mv_dst.RegNo());
                if (dst_sum != summaries.end() && !dst_sum->second.multi_block &&
                    dst_sum->second.def_count == 1 && dst_sum->second.use_count == 1) {
                  allowed_non_adjacent_output_reload = true;
                }
              } else if (mv_dst.IsHardReg() && mv_dst.RegNo() >= 2 && mv_dst.RegNo() < 32) {
                allowed_non_adjacent_output_reload = IsSingleUseMdScratchHardGprBeforeCall(
                    insns, mv_idx, drop_hi, mv_dst.RegNo(), reg_renumber, gp64, fp64);
              }
            }
          }
          if (valid_mv_dst && mv_dst.mode == md_mode && matches_primary && pseudo_md_dies_at_mv &&
              (allowed_non_adjacent_output_reload || is_md_input_reload_pseudo)) {
            const int dst_hr = EffectiveHardReg(mv_dst.RegNo(), reg_renumber);
            const bool is_self_md_pseudo = (mv_idx == i + 1 && md_regno < kFirstPseudoRegister &&
                                            mv_dst.IsPseudoReg() && dst_hr == md_hr);
            if (dst_hr < 32 || is_self_md_pseudo) {
              const int dst_nw =
                  (dst_hr >= 0) ? std::max(1, MipsHardRegNregs(dst_hr, mv_dst.mode, gp64, fp64))
                                : 1;
              bool intervening_pseudo_conflict = false;
              bool intervening_hr_conflict = false;
              for (size_t k = i + 1; k < mv_idx; ++k) {
                if (drop_hi[k]) {
                  continue;
                }
                if (insns[k].pattern.ContainsReg(mv_dst.RegNo())) {
                  intervening_pseudo_conflict = true;
                  break;
                }
                if (dst_hr >= 0 && !intervening_hr_conflict) {
                  for (int h = dst_hr; h < dst_hr + dst_nw; ++h) {
                    if (InsnWritesOrClobbersRegOrEffHr(insns[k].pattern, reg_renumber, gp64, fp64,
                                                       mv_dst.RegNo(), h)) {
                      intervening_hr_conflict = true;
                      break;
                    }
                  }
                  if (!intervening_hr_conflict) {
                    insns[k].pattern.Visit([&](const RtlExpr& n) {
                      if (n.op == RtlOp::kReg && !n.IsArgPointerReg()) {
                        const int nhr = EffectiveHardReg(n.RegNo(), reg_renumber);
                        if (nhr >= 0) {
                          const int nnw = std::max(1, MipsHardRegNregs(nhr, n.mode, gp64, fp64));
                          if (nhr < dst_hr + dst_nw && dst_hr < nhr + nnw) {
                            intervening_hr_conflict = true;
                          }
                        }
                      }
                    });
                  }
                }
              }
              const bool use_output_reload_fold = allowed_non_adjacent_output_reload &&
                                                  !intervening_pseudo_conflict &&
                                                  !intervening_hr_conflict;
              const bool use_input_reload_fold = !use_output_reload_fold &&
                                                 is_md_input_reload_pseudo &&
                                                 !intervening_pseudo_conflict;
              auto md_dead_after_mv = [&]() {
                if (md_regno >= kFirstPseudoRegister) {
                  return true;
                }
                if (!is_self_md_pseudo) {
                  return IsHardRegRangeDeadAfterInsn(*all_parsed_blocks, rpo_blocks, b, insns,
                                                     mv_idx, &drop_hi, md_hr, md_nw, reg_renumber,
                                                     gp64, fp64);
                }
                absl::flat_hash_map<int, int> renum_without_dst = reg_renumber;
                renum_without_dst.erase(mv_dst.RegNo());
                return IsHardRegRangeDeadAfterInsn(*all_parsed_blocks, rpo_blocks, b, insns, mv_idx,
                                                   &drop_hi, md_hr, md_nw, renum_without_dst, gp64,
                                                   fp64);
              };
              if ((use_output_reload_fold || use_input_reload_fold) && md_dead_after_mv()) {
                if (use_input_reload_fold) {
                  md_reassigned_renumber[mv_dst.RegNo()] = md_hr;
                  if (dst_hr >= 2 && dst_hr < 32) {
                    md_reversed_gprs.insert(dst_hr);
                  }
                } else if (md_regno < kFirstPseudoRegister && mv_dst.IsHardReg() &&
                           !mv_dst.flags.Any() && mv_dst.mode == RtlMachineMode::kSI &&
                           IsSingleUseMdScratchHardGprBeforeCall(insns, mv_idx, drop_hi, dst_hr,
                                                                 reg_renumber, gp64, fp64)) {
                  md_proven_scratches.insert(dst_hr);
                }
                elem0.children[0] = mv_dst;
                RemoveDeadOrUnusedNotesForReg(&mul_insn.reg_notes, md_regno);
                if (mv_dst.IsPseudoReg()) {
                  md_target_notes.insert(mv_dst.RegNo());
                  for (size_t k = mv_idx + 1; k < insns.size(); ++k) {
                    if (drop_hi[k]) {
                      continue;
                    }
                    if (insns[k].pattern.ContainsReg(mv_dst.RegNo())) {
                      const bool already_dead_dst = std::any_of(
                          insns[k].reg_notes.begin(), insns[k].reg_notes.end(),
                          [&](const RtlRegNote& ex) {
                            return ex.kind == RtlMachineMode::kRegDead && ex.datum.IsPseudoReg() &&
                                   ex.datum.RegNo() == mv_dst.RegNo();
                          });
                      if (already_dead_dst) {
                        auto& rn_vec = insns[k].reg_notes;
                        rn_vec.erase(std::remove_if(rn_vec.begin(), rn_vec.end(),
                                                    [&](const RtlRegNote& rn) {
                                                      return rn.kind == RtlMachineMode::kRegDead &&
                                                             rn.datum.IsHardReg() &&
                                                             !rn.datum.IsArgPointerReg() &&
                                                             rn.datum.RegNo() == md_hr;
                                                    }),
                                     rn_vec.end());
                      } else {
                        for (RtlRegNote& rn : insns[k].reg_notes) {
                          if (rn.kind == RtlMachineMode::kRegDead && rn.datum.IsHardReg() &&
                              !rn.datum.IsArgPointerReg() && rn.datum.RegNo() == md_hr) {
                            rn.datum = mv_dst;
                          }
                        }
                      }
                    }
                    if (IsControlFlowBoundaryPattern(insns[k].pattern) ||
                        InsnWritesOrClobbersRegOrEffHr(insns[k].pattern, reg_renumber, gp64, fp64,
                                                       mv_dst.RegNo(), md_hr)) {
                      break;
                    }
                  }
                }
                drop_hi[mv_idx] = true;
                if (md_mode == RtlMachineMode::kDI) {
                  folded_md_64 = true;
                  folded_md_65 = true;
                } else if (md_hr == 64) {
                  folded_md_64 = true;
                } else if (md_hr == 65) {
                  folded_md_65 = true;
                }
                if (md_regno >= kFirstPseudoRegister) {
                  md_folded_scratches.insert(md_regno);
                }
              }
            }
            break;
          }
        }
        if (IsControlFlowBoundaryPattern(mv_insn.pattern) || IsCallPattern(mv_insn.pattern) ||
            mv_insn.pattern.ContainsReg(md_regno) ||
            InsnWritesOrClobbersRegOrEffHr(mv_insn.pattern, reg_renumber, gp64, fp64, md_regno,
                                           64) ||
            InsnWritesOrClobbersRegOrEffHr(mv_insn.pattern, reg_renumber, gp64, fp64, md_regno,
                                           65) ||
            InsnWritesOrClobbersRegOrEffHr(mv_insn.pattern, reg_renumber, gp64, fp64, md_regno,
                                           66)) {
          break;
        }
      }
    }
    std::vector<RtlPatternAndNotes> compact;
    compact.reserve(insns.size());
    for (size_t i = 0; i < insns.size(); ++i) {
      if (!drop_hi[i]) {
        compact.push_back(std::move(insns[i]));
      }
    }
    insns = std::move(compact);
  }

  bool explicit_md_survives = false;
  if (folded_md_64 || folded_md_65) {
    auto check_non_clobber_md = [&](const auto& self, const RtlExpr& expr) -> void {
      if (expr.op == RtlOp::kClobber) {
        return;
      }
      if (expr.IsHardReg()) {
        const int hr = expr.RegNo();
        const int nw = std::max(1, MipsHardRegNregs(hr, expr.mode, gp64, fp64));
        if (folded_md_64 && hr <= 64 && 64 < hr + nw) {
          explicit_md_survives = true;
        }
        if (folded_md_65 && hr <= 65 && 65 < hr + nw) {
          explicit_md_survives = true;
        }
        return;
      }
      for (const RtlExpr& ch : expr.children) {
        self(self, ch);
      }
    };
    for (const auto& blk_insns : *all_parsed_blocks) {
      for (const RtlPatternAndNotes& insn : blk_insns) {
        check_non_clobber_md(check_non_clobber_md, insn.pattern);
      }
    }
  }
  if (explicit_md_survives) {
    *all_parsed_blocks = saved_blocks_before_md;
    return false;
  }
  for (const auto& [regno, md_hr] : md_reassigned_renumber) {
    (*reg_renumber_ptr)[regno] = md_hr;
  }
  if (folded_scratch_pseudos != nullptr) {
    folded_scratch_pseudos->insert(md_folded_scratches.begin(), md_folded_scratches.end());
  }
  if (reversed_reload_regs != nullptr) {
    reversed_reload_regs->insert(md_proven_scratches.begin(), md_proven_scratches.end());
    reversed_reload_regs->insert(md_reversed_gprs.begin(), md_reversed_gprs.end());
  }
  if (proven_spill_regs != nullptr) {
    proven_spill_regs->insert(md_proven_scratches.begin(), md_proven_scratches.end());
  }
  if (target_note_pseudos != nullptr) {
    target_note_pseudos->insert(md_target_notes.begin(), md_target_notes.end());
  }
  return folded_md_64 || folded_md_65;
}

bool RestoreO0MdScratchClobbers(bool gp64, bool fp64,
                                const absl::flat_hash_map<int, int>& reg_renumber,
                                const absl::flat_hash_map<int, PseudoUseSummary>& summaries,
                                std::vector<std::vector<RtlPatternAndNotes>>* all_parsed_blocks,
                                absl::flat_hash_set<int>* folded_scratch_pseudos) {
  bool non_clobber_md_used[3] = {false, false, false};
  auto mark_non_clobber_md = [&](const auto& self, const RtlExpr& expr) -> void {
    if (expr.op == RtlOp::kClobber) {
      return;
    }
    if (expr.IsHardReg()) {
      const int hr = expr.RegNo();
      const int nw = std::max(1, MipsHardRegNregs(hr, expr.mode, gp64, fp64));
      for (int h = std::max(64, hr); h <= std::min(66, hr + nw - 1); ++h) {
        non_clobber_md_used[h - 64] = true;
      }
      return;
    }
    for (const RtlExpr& ch : expr.children) {
      self(self, ch);
    }
  };
  for (const auto& blk_insns : *all_parsed_blocks) {
    for (const RtlPatternAndNotes& insn : blk_insns) {
      mark_non_clobber_md(mark_non_clobber_md, insn.pattern);
    }
  }

  bool any_restored = false;
  for (auto& blk_insns : *all_parsed_blocks) {
    for (RtlPatternAndNotes& insn : blk_insns) {
      if (!IsMipsMatchScratchParallel(insn.pattern)) {
        continue;
      }
      for (size_t c_idx = 1; c_idx < insn.pattern.children.size(); ++c_idx) {
        RtlExpr& clob = insn.pattern.children[c_idx];
        if (clob.op != RtlOp::kClobber || clob.children.size() != 1 ||
            clob.children[0].op != RtlOp::kReg || clob.children[0].IsArgPointerReg()) {
          continue;
        }
        const int c_reg = clob.children[0].RegNo();
        const int c_hr = EffectiveHardReg(c_reg, reg_renumber);
        if (c_hr < 64 || c_hr > 66) {
          continue;
        }
        const int c_nw = std::max(1, MipsHardRegNregs(c_hr, clob.children[0].mode, gp64, fp64));
        bool md_busy = false;
        for (int h = c_hr; h < c_hr + c_nw && h <= 66; ++h) {
          if (non_clobber_md_used[h - 64]) {
            md_busy = true;
            break;
          }
        }
        if (md_busy) {
          continue;
        }
        if (c_reg >= kFirstPseudoRegister) {
          auto sum_it = summaries.find(c_reg);
          if (sum_it == summaries.end() || sum_it->second.use_count != 0) {
            continue;
          }
          if (folded_scratch_pseudos != nullptr) {
            folded_scratch_pseudos->insert(c_reg);
          }
        }
        RemoveDeadOrUnusedNotesForReg(&insn.reg_notes, c_reg);
        clob.children[0] = RtlExpr::MakeScratch(clob.children[0].mode);
        any_restored = true;
      }
    }
  }
  return any_restored;
}

void ReverseMdAndDiZeroConstraintReloads(
    const std::vector<RtlBasicBlock>& rpo_blocks, int opt_level, bool gp64, bool fp64,
    absl::flat_hash_map<int, int>* reg_renumber_ptr,
    std::vector<std::vector<RtlPatternAndNotes>>* all_parsed_blocks,
    absl::flat_hash_map<int, PseudoUseSummary>* summaries_ptr,
    absl::flat_hash_set<int>* reversed_reload_regs, absl::flat_hash_set<int>* proven_spill_regs,
    absl::flat_hash_set<int>* folded_scratch_pseudos,
    absl::flat_hash_set<int>* target_note_pseudos) {
  const absl::flat_hash_map<int, int>& reg_renumber = *reg_renumber_ptr;
  absl::flat_hash_map<int, PseudoUseSummary>& summaries = *summaries_ptr;

  // Pass A.0: Fold `DImode` `(const_int 0)` store reloads on 32-bit GPR MIPS.
  if (!gp64) {
    bool folded_di_zero = false;
    for (size_t b = 0; b < all_parsed_blocks->size(); ++b) {
      std::vector<RtlPatternAndNotes>& insns = (*all_parsed_blocks)[b];
      if (insns.size() < 2) {
        continue;
      }
      std::vector<bool> drop_zero(insns.size(), false);
      for (size_t i = 0; i + 1 < insns.size(); ++i) {
        if (drop_zero[i]) {
          continue;
        }
        const RtlPatternAndNotes& ld_zero = insns[i];
        RtlPatternAndNotes& st_mem = insns[i + 1];
        if (ld_zero.pattern.op != RtlOp::kSet || ld_zero.pattern.children.size() != 2 ||
            !ld_zero.reg_notes.empty() || st_mem.pattern.op != RtlOp::kSet ||
            st_mem.pattern.children.size() != 2) {
          continue;
        }
        const RtlExpr& r_tmp = ld_zero.pattern.children[0];
        const RtlExpr& zero_rhs = ld_zero.pattern.children[1];
        const RtlExpr& mem_dst = st_mem.pattern.children[0];
        const RtlExpr& st_src = st_mem.pattern.children[1];
        if (!r_tmp.IsPseudoReg() || r_tmp.flags.Any() || r_tmp.mode != RtlMachineMode::kDI ||
            zero_rhs.op != RtlOp::kConstInt || zero_rhs.int_val != 0 || mem_dst.op != RtlOp::kMem ||
            mem_dst.mode != RtlMachineMode::kDI || !st_src.IsPseudoReg() || st_src.flags.Any() ||
            st_src.mode != RtlMachineMode::kDI || st_src.RegNo() != r_tmp.RegNo()) {
          continue;
        }
        const int p_tmp = r_tmp.RegNo();
        const int tmp_hr = EffectiveHardReg(p_tmp, reg_renumber);
        if (tmp_hr < 2 || tmp_hr >= 31) {
          continue;
        }
        auto sum_it = summaries.find(p_tmp);
        if (sum_it == summaries.end() || sum_it->second.multi_block ||
            sum_it->second.def_count != 1 || sum_it->second.use_count != 1) {
          continue;
        }
        bool addr_conflicts = false;
        mem_dst.Visit([&](const RtlExpr& n) {
          if (n.op == RtlOp::kReg && !n.IsArgPointerReg()) {
            const int nhr = EffectiveHardReg(n.RegNo(), reg_renumber);
            if (n.RegNo() == p_tmp || nhr == tmp_hr || nhr == tmp_hr + 1) {
              addr_conflicts = true;
            }
          }
        });
        if (addr_conflicts) {
          continue;
        }
        st_mem.pattern.children[1] = RtlExpr::MakeConstInt(0);
        RemoveDeadOrUnusedNotesForReg(&st_mem.reg_notes, p_tmp);
        drop_zero[i] = true;
        folded_di_zero = true;
        if (folded_scratch_pseudos != nullptr) {
          folded_scratch_pseudos->insert(p_tmp);
        }
      }
      std::vector<RtlPatternAndNotes> compact;
      compact.reserve(insns.size());
      for (size_t i = 0; i < insns.size(); ++i) {
        if (!drop_zero[i]) {
          compact.push_back(std::move(insns[i]));
        }
      }
      insns = std::move(compact);
    }
    if (folded_di_zero) {
      summaries = BuildPseudoUseSummaries(*all_parsed_blocks);
    }
  }

  // Pass A.1: Fold `"d"` GPR input reloads from `MD_REGS`-allocated pseudos
  // (`64 hi` / `65 lo`) before `Pass A` folds multi-use / address / copy output
  // reloads into `GR_REGS`.
  if (FoldMdGprInputReloads(rpo_blocks, opt_level, gp64, fp64, reg_renumber, summaries,
                            all_parsed_blocks, reversed_reload_regs, proven_spill_regs,
                            folded_scratch_pseudos, target_note_pseudos)) {
    summaries = BuildPseudoUseSummaries(*all_parsed_blocks);
  }

  // Pass A: Fold remaining `MD_REGS` (`64 hi` / `65 lo`) output reloads into
  // `GR_REGS` and `HI_REG`/`LO_REG`-allocated pseudo input reloads.
  if (FoldMdOutputReloads(rpo_blocks, opt_level, gp64, fp64, reg_renumber_ptr, summaries,
                          all_parsed_blocks, reversed_reload_regs, proven_spill_regs,
                          folded_scratch_pseudos, target_note_pseudos)) {
    summaries = BuildPseudoUseSummaries(*all_parsed_blocks);
  }

  // Pass A.3: At `-O0`, restore `(clobber (scratch:...))` on `match_scratch`
  // `MD_REGS` clobbers so `stupid_mark_refs` does not mark `MD_REGS` live.
  if (opt_level == 0 && RestoreO0MdScratchClobbers(gp64, fp64, reg_renumber, summaries,
                                                   all_parsed_blocks, folded_scratch_pseudos)) {
    summaries = BuildPseudoUseSummaries(*all_parsed_blocks);
  }
}

struct UnwrappedRegOperand {
  int regno = -1;
  int eff_hr = -1;
  int eff_nw = 1;
  bool is_pseudo = false;
  bool is_subreg = false;
  RtlMachineMode inner_mode = RtlMachineMode::kSi;
};

// Unwraps `(reg:M r)` or `(subreg:M (reg:M_in r) w)` for `reload.c:818-1002`
// `push_reload` operand matching, preserving the outer `SUBREG` on replacement.
std::optional<UnwrappedRegOperand> UnwrapRegOrSubregOperand(
    const RtlExpr& expr, const absl::flat_hash_map<int, int>& reg_renumber, bool gp64, bool fp64) {
  const RtlExpr* inner = &expr;
  bool is_subreg = false;
  int word_off = 0;
  if (expr.op == RtlOp::kSubreg && expr.children.size() == 1 &&
      expr.children[0].op == RtlOp::kReg) {
    is_subreg = true;
    word_off = static_cast<int>(expr.int_val);
    inner = &expr.children[0];
  }
  if (inner->op != RtlOp::kReg || inner->IsArgPointerReg()) {
    return std::nullopt;
  }
  const int regno = inner->RegNo();
  const int base_hr = EffectiveHardReg(regno, reg_renumber);
  const int eff_hr = (base_hr >= 0 && is_subreg && base_hr < kFirstPseudoRegister)
                         ? (base_hr + word_off)
                         : base_hr;
  const int eff_nw =
      (base_hr >= 0)
          ? std::max(1, MipsHardRegNregs(base_hr, is_subreg ? expr.mode : inner->mode, gp64, fp64))
          : 1;
  return UnwrappedRegOperand{
      .regno = regno,
      .eff_hr = eff_hr,
      .eff_nw = eff_nw,
      .is_pseudo = regno >= kFirstPseudoRegister,
      .is_subreg = is_subreg,
      .inner_mode = inner->mode,
  };
}

void TransferRegDeadNotesToConsumer(const std::vector<RtlRegNote>& src_notes,
                                    bool mark_pseudo_targets, RtlPatternAndNotes* consumer,
                                    absl::flat_hash_set<int>* target_note_pseudos) {
  for (const RtlRegNote& n : src_notes) {
    if (n.kind != RtlMachineMode::kRegDead || n.datum.op != RtlOp::kReg ||
        n.datum.IsArgPointerReg()) {
      continue;
    }
    const int dead_reg = n.datum.RegNo();
    const bool already_has_dead = std::any_of(
        consumer->reg_notes.begin(), consumer->reg_notes.end(), [&](const RtlRegNote& ex) {
          return ex.kind == RtlMachineMode::kRegDead && ex.datum.op == RtlOp::kReg &&
                 !ex.datum.IsArgPointerReg() && ex.datum.RegNo() == dead_reg;
        });
    if (!already_has_dead) {
      const int my_ord = FirstRegPreorderIndex(consumer->pattern.children[1], dead_reg);
      auto ins_it = std::find_if(
          consumer->reg_notes.begin(), consumer->reg_notes.end(), [&](const RtlRegNote& ex) {
            if (ex.kind == RtlMachineMode::kRegEquiv) {
              return false;
            }
            if (ex.kind != RtlMachineMode::kRegDead || ex.datum.op != RtlOp::kReg ||
                ex.datum.IsArgPointerReg()) {
              return true;
            }
            return FirstRegPreorderIndex(consumer->pattern.children[1], ex.datum.RegNo()) > my_ord;
          });
      consumer->reg_notes.insert(ins_it, n);
    }
    if (target_note_pseudos != nullptr && n.datum.IsPseudoReg() && mark_pseudo_targets) {
      target_note_pseudos->insert(dead_reg);
    }
  }
}

// Pass B (`reload.c:818-884`, `reload1.c:5186-5258`): fold FPR (`32..63`) input
// reloads `(set (reg:SF/DF r_fpr) <gpr_reg_or_subreg>)` into one or more
// `"f"`-only FP consumers, preserving any outer `SUBREG` on the source operand.
// Mirrors `reload1.c:3965-3981, 5186-5258` (`reload_as_needed` +
// `choose_reload_regs`): scans unlabeled single-predecessor fallthrough blocks
// `cur_b > b` for inherited FP-only consumers of a hard-reg or single-def
// scratch-pseudo FPR input reload `r_fpr` loaded from `src_info` before any
// Mirrors `config/mips/mips.md:2485-2575` (`fix_trunc*` `PARALLEL` with
// `CLOBBER` scratches) as well as single-`SET` FPR-only ops: returns the `SET`
// node whose RHS is `IsFprOnlyRhsExpr`, or `nullptr` otherwise.
RtlExpr* GetFprOnlyConsumerSet(RtlExpr* pat) {
  if (pat == nullptr) {
    return nullptr;
  }
  if (pat->op == RtlOp::kSet && pat->children.size() == 2 && IsFprOnlyRhsExpr(pat->children[1])) {
    return pat;
  }
  if (pat->op == RtlOp::kParallel && pat->children.size() >= 2 &&
      pat->children[0].op == RtlOp::kSet && pat->children[0].children.size() == 2 &&
      IsFprOnlyRhsExpr(pat->children[0].children[1])) {
    for (size_t k = 1; k < pat->children.size(); ++k) {
      if (pat->children[k].op != RtlOp::kClobber) {
        return nullptr;
      }
    }
    return &pat->children[0];
  }
  return nullptr;
}

const RtlExpr* GetFprOnlyConsumerSet(const RtlExpr& pat) {
  return GetFprOnlyConsumerSet(const_cast<RtlExpr*>(&pat));
}

// Mirrors `reload1.c:4010-4050` (`forget_old_reloads_1`): returns the bitmask
// of word offsets `w in [0, nw)` within `[fpr_hr, fpr_hr + nw)` written by
// `cset` (unwrapping `SUBREG` destinations per `reload1.c:4020-4029`) or
// clobbered by `pat`. Any non-zero mask invalidates reload inheritance past
// this insn; only bits NOT in the mask can remain live from the reload.
uint32_t PatternOverwrittenFprWordMaskForInputReload(
    const RtlExpr& pat, const RtlExpr& cset, int fpr_hr, int nw,
    const absl::flat_hash_map<int, int>& reg_renumber, bool gp64, bool fp64) {
  uint32_t mask = 0;
  auto mark_range = [&](int hr, int span) {
    for (int w = 0; w < nw && w < 32; ++w) {
      if (fpr_hr + w >= hr && fpr_hr + w < hr + span) {
        mask |= (uint32_t{1} << w);
      }
    }
  };
  if (const std::optional<UnwrappedRegOperand> dst =
          UnwrapRegOrSubregOperand(cset.children[0], reg_renumber, gp64, fp64);
      dst.has_value() && dst->eff_hr >= 0) {
    mark_range(dst->eff_hr, dst->eff_nw);
  }
  if (pat.op == RtlOp::kParallel) {
    for (size_t k = 1; k < pat.children.size(); ++k) {
      const RtlExpr& cl = pat.children[k];
      if (cl.op == RtlOp::kClobber && !cl.children.empty()) {
        if (const std::optional<UnwrappedRegOperand> cl_info =
                UnwrapRegOrSubregOperand(cl.children[0], reg_renumber, gp64, fp64);
            cl_info.has_value() && cl_info->eff_hr >= 0) {
          mark_range(cl_info->eff_hr, cl_info->eff_nw);
        }
      }
    }
  }
  return mask;
}

// `CODE_LABEL`, `CALL_INSN`, or write/clobber of `fpr_hr` or `src_info`.
bool ScanCrossBlockFprInputConsumers(
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks,
    const std::vector<RtlBasicBlock>& rpo_blocks, size_t b, int r_fpr, int fpr_hr, int nw,
    const UnwrappedRegOperand& src_info, int src_outer_reg, bool has_src_dead_note,
    int target_pseudo_uses, const absl::flat_hash_map<int, int>& reg_renumber, bool gp64, bool fp64,
    int* pseudo_reads_covered, std::vector<std::pair<size_t, size_t>>* consumers,
    bool* last_overwritten) {
  for (size_t cur_b = b + 1; cur_b < all_parsed_blocks.size(); ++cur_b) {
    if (!CanFallthroughContinueReloadInheritance(all_parsed_blocks, rpo_blocks, cur_b - 1, fpr_hr,
                                                 nw, reg_renumber, gp64, fp64)) {
      return false;
    }
    if (has_src_dead_note && src_info.eff_hr >= 0 &&
        !CanFallthroughContinueReloadInheritance(all_parsed_blocks, rpo_blocks, cur_b - 1,
                                                 src_info.eff_hr, src_info.eff_nw, reg_renumber,
                                                 gp64, fp64)) {
      return false;
    }
    const auto& cur_insns = all_parsed_blocks[cur_b];
    for (size_t k = 0; k < cur_insns.size(); ++k) {
      const RtlPatternAndNotes& op_insn = cur_insns[k];
      if (const RtlExpr* cset = GetFprOnlyConsumerSet(op_insn.pattern);
          cset != nullptr && cset->children[1].ContainsReg(r_fpr)) {
        int rhs_hits = 0;
        cset->children[1].Visit([&](const RtlExpr& node) {
          if (node.op == RtlOp::kReg && !node.IsArgPointerReg() && node.RegNo() == r_fpr) {
            ++rhs_hits;
          }
        });
        const uint32_t overwritten_mask = PatternOverwrittenFprWordMaskForInputReload(
            op_insn.pattern, *cset, fpr_hr, nw, reg_renumber, gp64, fp64);
        consumers->emplace_back(cur_b, k);
        *pseudo_reads_covered += rhs_hits;
        if (overwritten_mask != 0) {
          *last_overwritten = true;
          if (r_fpr >= kFirstPseudoRegister) {
            return *pseudo_reads_covered >= target_pseudo_uses;
          }
          for (int w = 0; w < nw; ++w) {
            if ((overwritten_mask & (uint32_t{1} << w)) == 0 &&
                !IsHardRegRangeDeadAfterInsn(all_parsed_blocks, rpo_blocks, cur_b, cur_insns, k,
                                             /*cur_dropped=*/nullptr, fpr_hr + w, 1, reg_renumber,
                                             gp64, fp64)) {
              return false;
            }
          }
          return true;
        }
        if (r_fpr < kFirstPseudoRegister) {
          if (IsHardRegRangeDeadAfterInsn(all_parsed_blocks, rpo_blocks, cur_b, cur_insns, k,
                                          /*cur_dropped=*/nullptr, fpr_hr, nw, reg_renumber, gp64,
                                          fp64)) {
            return true;
          }
        } else if (*pseudo_reads_covered >= target_pseudo_uses) {
          return true;
        }
        bool writes_src =
            InsnWritesOrClobbersRegOrEffHr(op_insn.pattern, reg_renumber, gp64, fp64,
                                           src_info.regno, -1) ||
            (src_outer_reg >= 0 && InsnWritesOrClobbersRegOrEffHr(op_insn.pattern, reg_renumber,
                                                                  gp64, fp64, src_outer_reg, -1));
        for (int w = 0; src_info.eff_hr >= 0 && w < src_info.eff_nw && !writes_src; ++w) {
          if (InsnWritesOrClobbersRegOrEffHr(op_insn.pattern, reg_renumber, gp64, fp64, -1,
                                             src_info.eff_hr + w)) {
            writes_src = true;
          }
        }
        if (writes_src) {
          return false;
        }
        continue;
      }
      if (k + 1 == cur_insns.size() && IsCondJumpPattern(op_insn.pattern) &&
          !op_insn.pattern.ContainsReg(r_fpr)) {
        bool jump_clobbers = false;
        for (int w = 0; w < nw && !jump_clobbers; ++w) {
          if (InsnWritesOrClobbersRegOrEffHr(op_insn.pattern, reg_renumber, gp64, fp64, r_fpr,
                                             fpr_hr + w)) {
            jump_clobbers = true;
          }
        }
        for (int w = 0; src_info.eff_hr >= 0 && w < src_info.eff_nw && !jump_clobbers; ++w) {
          if (InsnWritesOrClobbersRegOrEffHr(op_insn.pattern, reg_renumber, gp64, fp64,
                                             src_info.regno, src_info.eff_hr + w)) {
            jump_clobbers = true;
          }
        }
        if (!jump_clobbers) {
          continue;
        }
      }
      bool inter_conflict =
          IsCallPattern(op_insn.pattern) || IsControlFlowBoundaryPattern(op_insn.pattern) ||
          op_insn.pattern.ContainsReg(r_fpr) ||
          InsnWritesOrClobbersRegOrEffHr(op_insn.pattern, reg_renumber, gp64, fp64, src_info.regno,
                                         -1) ||
          (src_outer_reg >= 0 && InsnWritesOrClobbersRegOrEffHr(op_insn.pattern, reg_renumber, gp64,
                                                                fp64, src_outer_reg, -1));
      for (int w = 0; w < nw && !inter_conflict; ++w) {
        if (InsnWritesOrClobbersRegOrEffHr(op_insn.pattern, reg_renumber, gp64, fp64, r_fpr,
                                           fpr_hr + w)) {
          inter_conflict = true;
        }
      }
      for (int w = 0; src_info.eff_hr >= 0 && w < src_info.eff_nw && !inter_conflict; ++w) {
        if (InsnWritesOrClobbersRegOrEffHr(op_insn.pattern, reg_renumber, gp64, fp64, -1,
                                           src_info.eff_hr + w)) {
          inter_conflict = true;
        }
      }
      if (inter_conflict) {
        return false;
      }
    }
  }
  return false;
}

void FoldFprInputConstraintReloadsInBlock(
    std::vector<std::vector<RtlPatternAndNotes>>* all_parsed_blocks_ptr,
    const std::vector<RtlBasicBlock>& rpo_blocks, size_t b, int opt_level, bool gp64, bool fp64,
    bool frame_pointer_needed, const absl::flat_hash_map<int, int>& reg_renumber,
    const absl::flat_hash_map<int, PseudoUseSummary>& summaries,
    absl::flat_hash_set<int>* reversed_reload_regs, absl::flat_hash_set<int>* proven_spill_regs,
    absl::flat_hash_set<int>* folded_scratch_pseudos,
    absl::flat_hash_set<int>* target_note_pseudos) {
  auto& all_parsed_blocks = *all_parsed_blocks_ptr;
  std::vector<RtlPatternAndNotes>& insns = all_parsed_blocks[b];
  std::vector<bool> drop_fp_in(insns.size(), false);
  for (int idx = static_cast<int>(insns.size()) - 2; idx >= 0; --idx) {
    const size_t i = static_cast<size_t>(idx);
    if (drop_fp_in[i]) {
      continue;
    }
    const RtlPatternAndNotes& in_insn = insns[i];
    if (in_insn.pattern.op != RtlOp::kSet || in_insn.pattern.children.size() != 2) {
      continue;
    }
    const RtlExpr& r_fpr_expr = in_insn.pattern.children[0];
    const RtlExpr& r_src_expr = in_insn.pattern.children[1];
    if (r_fpr_expr.op != RtlOp::kReg || r_fpr_expr.IsArgPointerReg() || r_fpr_expr.flags.Any() ||
        r_fpr_expr.mode != r_src_expr.mode ||
        (r_fpr_expr.mode != RtlMachineMode::kSF && r_fpr_expr.mode != RtlMachineMode::kDF)) {
      continue;
    }
    const std::optional<UnwrappedRegOperand> src_info =
        UnwrapRegOrSubregOperand(r_src_expr, reg_renumber, gp64, fp64);
    if (!src_info.has_value()) {
      continue;
    }
    if (!src_info->is_pseudo && (src_info->regno < 2 || src_info->regno >= 32)) {
      continue;
    }
    const std::optional<RtlExpr> reconstructed_src =
        !src_info->is_pseudo
            ? TryReconstructAlteredGprSubregInBlock(
                  insns, i, /*is_write=*/false, reg_renumber, r_src_expr, opt_level, gp64, fp64,
                  frame_pointer_needed, &all_parsed_blocks, &rpo_blocks, b)
            : std::nullopt;
    const int src_outer_reg =
        (reconstructed_src.has_value() && reconstructed_src->IsSubreg() &&
         !reconstructed_src->children.empty() && reconstructed_src->children[0].IsPseudoReg())
            ? reconstructed_src->children[0].RegNo()
            : -1;
    const bool dead_note_ok = InsnHasOnlyOptionalDeadNoteOn(in_insn, src_info->regno) ||
                              (src_outer_reg >= kFirstPseudoRegister &&
                               InsnHasOnlyOptionalDeadNoteOn(in_insn, src_outer_reg));
    if (!dead_note_ok) {
      continue;
    }
    const int r_fpr = r_fpr_expr.RegNo();
    const int fpr_hr = EffectiveHardReg(r_fpr, reg_renumber);
    const int src_hr = src_info->eff_hr;
    if (fpr_hr < 32 || fpr_hr >= 64 || src_hr >= 32) {
      continue;
    }
    const bool src_is_pseudo_or_reconstructed =
        src_info->is_pseudo || reconstructed_src.has_value();
    auto sum_it = summaries.find(r_fpr);
    const bool is_multi_block_fallthrough_scratch =
        !r_fpr_expr.IsHardReg() && src_is_pseudo_or_reconstructed && opt_level > 0 &&
        fpr_hr >= 32 && fpr_hr < 52 && src_hr >= 2 && src_hr < 32 && reg_renumber.contains(r_fpr) &&
        sum_it != summaries.end() && sum_it->second.multi_block && sum_it->second.def_count == 1 &&
        !sum_it->second.used_in_special_context && sum_it->second.use_count >= 1;
    const bool is_scratch_pseudo_fpr =
        is_multi_block_fallthrough_scratch ||
        (!r_fpr_expr.IsHardReg() && src_is_pseudo_or_reconstructed && opt_level > 0 &&
         fpr_hr >= 32 && fpr_hr < 52 && src_hr >= 2 && src_hr < 32 &&
         reg_renumber.contains(r_fpr) && sum_it != summaries.end() && !sum_it->second.multi_block &&
         sum_it->second.only_block == b && !sum_it->second.used_in_special_context &&
         sum_it->second.use_count >= 1);
    if (!r_fpr_expr.IsHardReg() && !is_scratch_pseudo_fpr) {
      continue;
    }
    int local_pseudo_uses = 0;
    if (is_multi_block_fallthrough_scratch) {
      local_pseudo_uses = sum_it->second.use_count;
    } else if (is_scratch_pseudo_fpr) {
      for (size_t m = i + 1; m < insns.size(); ++m) {
        if (drop_fp_in[m]) {
          continue;
        }
        const RtlExpr& mpat = insns[m].pattern;
        if (mpat.op == RtlOp::kSet && mpat.children.size() == 2) {
          if (mpat.children[0].op != RtlOp::kReg) {
            mpat.children[0].Visit([&](const RtlExpr& n) {
              if (n.IsPseudoReg() && n.RegNo() == r_fpr) ++local_pseudo_uses;
            });
          }
          mpat.children[1].Visit([&](const RtlExpr& n) {
            if (n.IsPseudoReg() && n.RegNo() == r_fpr) ++local_pseudo_uses;
          });
        } else {
          mpat.Visit([&](const RtlExpr& n) {
            if (n.IsPseudoReg() && n.RegNo() == r_fpr) ++local_pseudo_uses;
          });
        }
        if (InsnWritesOrClobbersRegOrEffHr(mpat, reg_renumber, gp64, fp64, r_fpr, -1)) {
          break;
        }
      }
      if (local_pseudo_uses <= 0) {
        continue;
      }
    }
    const int nw = std::max(1, MipsHardRegNregs(fpr_hr, r_fpr_expr.mode, gp64, fp64));
    const int src_nw = src_info->eff_nw;
    const RtlExpr& effective_src_expr =
        reconstructed_src.has_value() ? *reconstructed_src : r_src_expr;

    // Per `reload1.c:3965-3981, 5186-5258` (`reload_as_needed` /
    // `choose_reload_regs` / `emit_reload_insns`), a cross-bank GPR->FPR input
    // reload can be inherited by multiple consecutive FP-only consumers (and
    // across unlabeled fallthrough blocks) before `r_fpr` dies or is
    // overwritten.
    const size_t max_op_idx =
        (opt_level == 0) ? std::min(i + 2, insns.size() - 1) : (insns.size() - 1);
    std::vector<std::pair<size_t, size_t>> consumers;
    int pseudo_reads_covered = 0;
    bool last_overwritten = false;
    bool closed = false;
    bool hit_conflict = false;
    for (size_t op_idx = i + 1; op_idx <= max_op_idx; ++op_idx) {
      if (drop_fp_in[op_idx]) {
        continue;
      }
      const RtlPatternAndNotes& op_insn = insns[op_idx];
      if (const RtlExpr* cset = GetFprOnlyConsumerSet(op_insn.pattern);
          cset != nullptr && cset->children[1].ContainsReg(r_fpr)) {
        int rhs_hits = 0;
        cset->children[1].Visit([&](const RtlExpr& node) {
          if (node.op == RtlOp::kReg && !node.IsArgPointerReg() && node.RegNo() == r_fpr) {
            ++rhs_hits;
          }
        });
        const uint32_t overwritten_mask = PatternOverwrittenFprWordMaskForInputReload(
            op_insn.pattern, *cset, fpr_hr, nw, reg_renumber, gp64, fp64);
        consumers.emplace_back(b, op_idx);
        pseudo_reads_covered += rhs_hits;
        if (overwritten_mask != 0) {
          last_overwritten = true;
          if (r_fpr >= kFirstPseudoRegister) {
            closed = (pseudo_reads_covered >= local_pseudo_uses);
          } else {
            closed = true;
            for (int w = 0; w < nw; ++w) {
              if ((overwritten_mask & (uint32_t{1} << w)) == 0 &&
                  !IsHardRegRangeDeadAfterInsn(all_parsed_blocks, rpo_blocks, b, insns, op_idx,
                                               &drop_fp_in, fpr_hr + w, 1, reg_renumber, gp64,
                                               fp64)) {
                closed = false;
                break;
              }
            }
          }
          if (!closed) {
            hit_conflict = true;
          }
          break;
        }
        if (r_fpr < kFirstPseudoRegister) {
          if (IsHardRegRangeDeadAfterInsn(all_parsed_blocks, rpo_blocks, b, insns, op_idx,
                                          &drop_fp_in, fpr_hr, nw, reg_renumber, gp64, fp64)) {
            closed = true;
            break;
          }
        } else if (pseudo_reads_covered >= local_pseudo_uses) {
          closed = true;
          break;
        }
        bool writes_src =
            InsnWritesOrClobbersRegOrEffHr(op_insn.pattern, reg_renumber, gp64, fp64,
                                           src_info->regno, -1) ||
            (src_outer_reg >= 0 && InsnWritesOrClobbersRegOrEffHr(op_insn.pattern, reg_renumber,
                                                                  gp64, fp64, src_outer_reg, -1));
        for (int w = 0; src_hr >= 0 && w < src_nw && !writes_src; ++w) {
          if (InsnWritesOrClobbersRegOrEffHr(op_insn.pattern, reg_renumber, gp64, fp64, -1,
                                             src_hr + w)) {
            writes_src = true;
          }
        }
        if (writes_src || opt_level == 0) {
          hit_conflict = true;
          break;
        }
        continue;
      }

      const bool allow_cross_block_fallthrough =
          opt_level > 0 && ((r_fpr < kFirstPseudoRegister && in_insn.reg_notes.empty()) ||
                            is_multi_block_fallthrough_scratch);
      if (allow_cross_block_fallthrough && op_idx == insns.size() - 1 &&
          IsCondJumpPattern(op_insn.pattern) && !op_insn.pattern.ContainsReg(r_fpr)) {
        bool jump_clobbers = InsnWritesOrClobbersRegOrEffHr(op_insn.pattern, reg_renumber, gp64,
                                                            fp64, src_info->regno, -1);
        for (int w = 0; w < nw && !jump_clobbers; ++w) {
          if (InsnWritesOrClobbersRegOrEffHr(op_insn.pattern, reg_renumber, gp64, fp64, r_fpr,
                                             fpr_hr + w)) {
            jump_clobbers = true;
          }
        }
        for (int w = 0; src_hr >= 0 && w < src_nw && !jump_clobbers; ++w) {
          if (InsnWritesOrClobbersRegOrEffHr(op_insn.pattern, reg_renumber, gp64, fp64, -1,
                                             src_hr + w)) {
            jump_clobbers = true;
          }
        }
        if (!jump_clobbers) {
          continue;
        }
      }

      bool inter_conflict =
          (opt_level == 0) || IsCallPattern(op_insn.pattern) ||
          IsControlFlowBoundaryPattern(op_insn.pattern) || op_insn.pattern.ContainsReg(r_fpr) ||
          InsnWritesOrClobbersRegOrEffHr(op_insn.pattern, reg_renumber, gp64, fp64, src_info->regno,
                                         -1) ||
          (src_outer_reg >= 0 && InsnWritesOrClobbersRegOrEffHr(op_insn.pattern, reg_renumber, gp64,
                                                                fp64, src_outer_reg, -1));
      for (int w = 0; w < nw && !inter_conflict; ++w) {
        if (InsnWritesOrClobbersRegOrEffHr(op_insn.pattern, reg_renumber, gp64, fp64, r_fpr,
                                           fpr_hr + w)) {
          inter_conflict = true;
        }
      }
      for (int w = 0; src_hr >= 0 && w < src_nw && !inter_conflict; ++w) {
        if (InsnWritesOrClobbersRegOrEffHr(op_insn.pattern, reg_renumber, gp64, fp64, -1,
                                           src_hr + w)) {
          inter_conflict = true;
        }
      }
      if (inter_conflict) {
        hit_conflict = true;
        break;
      }
    }
    if (!closed && !hit_conflict && !last_overwritten && opt_level > 0 &&
        ((r_fpr < kFirstPseudoRegister && in_insn.reg_notes.empty()) ||
         is_multi_block_fallthrough_scratch)) {
      closed = ScanCrossBlockFprInputConsumers(
          all_parsed_blocks, rpo_blocks, b, r_fpr, fpr_hr, nw, *src_info, src_outer_reg,
          !in_insn.reg_notes.empty(), local_pseudo_uses, reg_renumber, gp64, fp64,
          &pseudo_reads_covered, &consumers, &last_overwritten);
    }
    if (!closed || consumers.empty()) {
      continue;
    }
    bool all_replaceable = true;
    for (const auto& [cb, c_idx] : consumers) {
      const RtlExpr* cset = GetFprOnlyConsumerSet(all_parsed_blocks[cb][c_idx].pattern);
      if (cset == nullptr) {
        all_replaceable = false;
        break;
      }
      RtlExpr probe = cset->children[1];
      if (!ReplaceRegInExpr(&probe, r_fpr, r_fpr_expr.mode, effective_src_expr)) {
        all_replaceable = false;
        break;
      }
    }
    if (!all_replaceable) {
      continue;
    }
    for (size_t ci = 0; ci < consumers.size(); ++ci) {
      const auto [cb, c_idx] = consumers[ci];
      RtlPatternAndNotes& op_insn = all_parsed_blocks[cb][c_idx];
      RtlExpr* cset = GetFprOnlyConsumerSet(&op_insn.pattern);
      ReplaceRegInExpr(&cset->children[1], r_fpr, r_fpr_expr.mode, effective_src_expr);
      if (reconstructed_src.has_value()) {
        for (RtlRegNote& note : op_insn.reg_notes) {
          if (note.kind == RtlMachineMode::kRegEqual || note.kind == RtlMachineMode::kRegEquiv) {
            ReplaceRegInExpr(&note.datum, r_src_expr.RegNo(), r_src_expr.mode, *reconstructed_src);
          }
        }
      }
      const bool is_last = (ci + 1 == consumers.size());
      if (!is_last || !last_overwritten) {
        RemoveDeadOrUnusedNotesForReg(&op_insn.reg_notes, r_fpr);
      }
    }
    const auto [last_cb, last_c_idx] = consumers.back();
    TransferRegDeadNotesToConsumer(in_insn.reg_notes,
                                   /*mark_pseudo_targets=*/r_fpr >= kFirstPseudoRegister,
                                   &all_parsed_blocks[last_cb][last_c_idx], target_note_pseudos);
    if (target_note_pseudos != nullptr && src_outer_reg >= kFirstPseudoRegister) {
      target_note_pseudos->insert(src_outer_reg);
    }
    drop_fp_in[i] = true;
    if (reversed_reload_regs != nullptr) {
      for (int k = 0; k < nw; ++k) {
        reversed_reload_regs->insert(fpr_hr + k);
      }
    }
    if (proven_spill_regs != nullptr && (!last_overwritten || consumers.size() > 1)) {
      for (int k = 0; k < nw; ++k) {
        proven_spill_regs->insert(fpr_hr + k);
      }
    }
    if (folded_scratch_pseudos != nullptr && r_fpr >= kFirstPseudoRegister) {
      folded_scratch_pseudos->insert(r_fpr);
    }
  }
  std::vector<RtlPatternAndNotes> compact;
  compact.reserve(insns.size());
  for (size_t i = 0; i < insns.size(); ++i) {
    if (!drop_fp_in[i]) {
      compact.push_back(std::move(insns[i]));
    }
  }
  insns = std::move(compact);
}

int CountFprReadHitsInPattern(const RtlExpr& pat, int r_fpr, int fpr_hr, int nw, bool gp64,
                              bool fp64) {
  int hits = 0;
  auto visit_read = [&](const RtlExpr& sub) {
    sub.Visit([&](const RtlExpr& n) {
      if (n.op == RtlOp::kReg && !n.IsArgPointerReg()) {
        if (r_fpr >= kFirstPseudoRegister) {
          if (n.RegNo() == r_fpr) ++hits;
        } else if (n.IsHardReg()) {
          const int nhr = n.RegNo();
          const int nnw = std::max(1, MipsHardRegNregs(nhr, n.mode, gp64, fp64));
          if (nhr < fpr_hr + nw && fpr_hr < nhr + nnw) ++hits;
        }
      }
    });
  };
  auto scan_elem = [&](const RtlExpr& elem) {
    if (elem.op == RtlOp::kClobber) {
      return;
    }
    if (elem.op == RtlOp::kSet && elem.children.size() >= 2) {
      if (elem.children[0].op != RtlOp::kReg) {
        visit_read(elem.children[0]);
      }
      for (size_t c = 1; c < elem.children.size(); ++c) {
        visit_read(elem.children[c]);
      }
      return;
    }
    visit_read(elem);
  };
  if (pat.op == RtlOp::kParallel) {
    for (const RtlExpr& elem : pat.children) {
      scan_elem(elem);
    }
  } else {
    scan_elem(pat);
  }
  return hits;
}

bool CanSinkFprOutputOpToMove(const std::vector<RtlPatternAndNotes>& insns,
                              const std::vector<bool>& drop_fp_out, size_t op_idx, size_t mv_idx,
                              int opt_level, bool gp64, bool fp64,
                              const absl::flat_hash_map<int, int>& reg_renumber) {
  if (opt_level < 2) {
    return false;
  }
  bool rhs_has_mem = false;
  std::vector<std::pair<int, RtlMachineMode>> rhs_regs;
  insns[op_idx].pattern.children[1].Visit([&](const RtlExpr& n) {
    if (n.op == RtlOp::kMem) {
      rhs_has_mem = true;
    } else if (n.op == RtlOp::kReg && !n.IsArgPointerReg()) {
      rhs_regs.emplace_back(n.RegNo(), n.mode);
    }
  });
  auto insn_writes_mem = [](const RtlExpr& pat) {
    auto elem_writes_mem = [](const RtlExpr& elem) {
      if ((elem.op == RtlOp::kSet || elem.op == RtlOp::kClobber) && !elem.children.empty()) {
        const RtlExpr* d = &elem.children[0];
        while (d->op == RtlOp::kSubreg && !d->children.empty()) {
          d = &d->children[0];
        }
        return d->op == RtlOp::kMem;
      }
      return false;
    };
    if (pat.op == RtlOp::kParallel) {
      return std::any_of(pat.children.begin(), pat.children.end(), elem_writes_mem);
    }
    return elem_writes_mem(pat);
  };
  for (size_t k = op_idx + 1; k < mv_idx; ++k) {
    if (drop_fp_out[k]) {
      continue;
    }
    const RtlExpr& mid = insns[k].pattern;
    if (rhs_has_mem && insn_writes_mem(mid)) {
      return false;
    }
    for (const auto& [r_no, r_mode] : rhs_regs) {
      if (InsnWritesOrClobbersRegOrEffHr(mid, reg_renumber, gp64, fp64, r_no, -1)) {
        return false;
      }
      const int r_hr = EffectiveHardReg(r_no, reg_renumber);
      if (r_hr >= 0) {
        const int r_nw = std::max(1, MipsHardRegNregs(r_hr, r_mode, gp64, fp64));
        for (int w = 0; w < r_nw; ++w) {
          if (InsnWritesOrClobbersRegOrEffHr(mid, reg_renumber, gp64, fp64, r_no, r_hr + w)) {
            return false;
          }
        }
      }
    }
  }
  return true;
}

struct FprOutputInheritedScan {
  bool uses_ok = false;
  int inherited_reads = 0;
  size_t last_inh_idx = 0;
};

FprOutputInheritedScan ScanFprOutputReloadInheritedReads(
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks,
    const std::vector<RtlBasicBlock>& rpo_blocks, size_t b,
    const std::vector<RtlPatternAndNotes>& insns, const std::vector<bool>& drop_fp_out,
    size_t op_idx, size_t mv_idx, int r_fpr, int fpr_hr, int nw, RtlMachineMode fpr_mode,
    const RtlExpr& mv_dst, const UnwrappedRegOperand& dst_info, bool gp64, bool fp64,
    bool allow_dead_input_reuse, const absl::flat_hash_map<int, int>& reg_renumber,
    const absl::flat_hash_map<int, PseudoUseSummary>& summaries) {
  FprOutputInheritedScan res{.uses_ok = true, .inherited_reads = 0, .last_inh_idx = mv_idx};
  bool last_inh_overwrote_fpr = false;
  for (size_t m = mv_idx + 1; m < insns.size(); ++m) {
    if (drop_fp_out[m]) {
      continue;
    }
    const int before_hits =
        CountFprReadHitsInPattern(insns[m].pattern, r_fpr, fpr_hr, nw, gp64, fp64);
    if (before_hits > 0) {
      RtlExpr probe = insns[m].pattern;
      int after_hits = before_hits;
      if (IsFprOnlyRhsExpr(probe.op == RtlOp::kSet && probe.children.size() == 2 ? probe.children[1]
                                                                                 : probe) &&
          ReplaceReadRegInPattern(&probe, r_fpr, fpr_mode, mv_dst)) {
        after_hits = CountFprReadHitsInPattern(probe, r_fpr, fpr_hr, nw, gp64, fp64);
      }
      if (after_hits != 0) {
        res.uses_ok = false;
        return res;
      }
      res.inherited_reads += before_hits;
      res.last_inh_idx = m;
      // Mirrors `reload1.c:6583-6675`: if the inherited consumer itself
      // overwrites the entire reload hard-register range `[fpr_hr, fpr_hr+nw)`
      // (e.g., `(set (reg:DF p) (float_extend:DF (reg:SF $f0)))` where `p` is
      // allocated to `$f0`), the old reload value dies here and subsequent
      // reads of `$f0` read the newly written value, not the old reload.
      if (insns[m].pattern.op == RtlOp::kSet && insns[m].pattern.children.size() == 2 &&
          insns[m].pattern.children[0].op == RtlOp::kReg &&
          !insns[m].pattern.children[0].IsArgPointerReg()) {
        const RtlExpr& mdst = insns[m].pattern.children[0];
        const int dhr = EffectiveHardReg(mdst.RegNo(), reg_renumber);
        if (dhr >= 0) {
          const int dnw = std::max(1, MipsHardRegNregs(dhr, mdst.mode, gp64, fp64));
          if (dhr <= fpr_hr && dhr + dnw >= fpr_hr + nw) {
            last_inh_overwrote_fpr = true;
          }
        }
      }
    }

    bool kills_fpr_or_dst = InsnWritesOrClobbersRegOrEffHr(insns[m].pattern, reg_renumber, gp64,
                                                           fp64, dst_info.regno, -1) ||
                            IsControlFlowBoundaryPattern(insns[m].pattern) ||
                            IsCallPattern(insns[m].pattern);
    for (int k = 0; k < nw && !kills_fpr_or_dst; ++k) {
      if (InsnWritesOrClobbersRegOrEffHr(insns[m].pattern, reg_renumber, gp64, fp64, r_fpr,
                                         fpr_hr + k)) {
        kills_fpr_or_dst = true;
      }
    }
    if (dst_info.eff_hr >= 0 && !kills_fpr_or_dst) {
      for (int k = 0; k < dst_info.eff_nw; ++k) {
        if (InsnWritesOrClobbersRegOrEffHr(insns[m].pattern, reg_renumber, gp64, fp64,
                                           dst_info.regno, dst_info.eff_hr + k)) {
          kills_fpr_or_dst = true;
          break;
        }
      }
    }
    if (kills_fpr_or_dst) {
      break;
    }
  }

  if (r_fpr >= kFirstPseudoRegister) {
    int rem_uses = 0;
    for (size_t m = op_idx + 1; m < insns.size(); ++m) {
      if (drop_fp_out[m]) continue;
      rem_uses += CountFprReadHitsInPattern(insns[m].pattern, r_fpr, fpr_hr, nw, gp64, fp64);
      if (InsnWritesOrClobbersRegOrEffHr(insns[m].pattern, reg_renumber, gp64, fp64, r_fpr, -1)) {
        break;
      }
    }
    auto sum_it = summaries.find(r_fpr);
    const bool single_block_ok = sum_it != summaries.end() && !sum_it->second.multi_block &&
                                 1 + res.inherited_reads == rem_uses;
    const bool dead_input_reuse_ok =
        allow_dead_input_reuse && 1 + res.inherited_reads == rem_uses &&
        (last_inh_overwrote_fpr ||
         IsHardRegRangeDeadAfterInsn(all_parsed_blocks, rpo_blocks, b, insns, res.last_inh_idx,
                                     &drop_fp_out, fpr_hr, nw, reg_renumber, gp64, fp64));
    if (!single_block_ok && !dead_input_reuse_ok) {
      res.uses_ok = false;
    }
  } else if (!last_inh_overwrote_fpr &&
             !IsHardRegRangeDeadAfterInsn(all_parsed_blocks, rpo_blocks, b, insns, res.last_inh_idx,
                                          &drop_fp_out, fpr_hr, nw, reg_renumber, gp64, fp64)) {
    res.uses_ok = false;
  }
  return res;
}

// Pass C (`reload.c:922-972`, `reload1.c:6237-6315`): fold FPR (`32..63`)
// output reloads `(set (reg:SF/DF r_fpr) <fp_only_dest_rhs>)` + `(set dst r_fpr)`
// targeting a GPR/unallocated reg or `SUBREG`, preserving any outer `SUBREG`.
void FoldFprOutputConstraintReloadsInBlock(
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks,
    const std::vector<RtlBasicBlock>& rpo_blocks, size_t b, int opt_level, bool gp64, bool fp64,
    bool frame_pointer_needed, const absl::flat_hash_map<int, int>& reg_renumber,
    const absl::flat_hash_map<int, PseudoUseSummary>& summaries,
    std::vector<RtlPatternAndNotes>* insns_ptr, absl::flat_hash_set<int>* reversed_reload_regs,
    absl::flat_hash_set<int>* proven_spill_regs, absl::flat_hash_set<int>* folded_scratch_pseudos,
    absl::flat_hash_set<int>* target_note_pseudos,
    absl::flat_hash_set<int>* combine_priority_dead_regs) {
  std::vector<RtlPatternAndNotes>& insns = *insns_ptr;
  std::vector<bool> drop_fp_out(insns.size(), false);
  for (size_t i = 0; i + 1 < insns.size(); ++i) {
    if (drop_fp_out[i]) {
      continue;
    }
    RtlPatternAndNotes& op_insn = insns[i];
    if (op_insn.pattern.op != RtlOp::kSet || op_insn.pattern.children.size() != 2) {
      continue;
    }
    const RtlExpr& r_fpr_expr = op_insn.pattern.children[0];
    if (r_fpr_expr.op != RtlOp::kReg || r_fpr_expr.IsArgPointerReg() || r_fpr_expr.flags.Any() ||
        !IsFprOnlyDestRhsExpr(op_insn.pattern.children[1])) {
      continue;
    }
    const int r_fpr = r_fpr_expr.RegNo();
    const int fpr_hr = EffectiveHardReg(r_fpr, reg_renumber);
    if (fpr_hr < 32 || fpr_hr >= 64) {
      continue;
    }
    auto sum_it = summaries.find(r_fpr);
    bool o0_proven_fpr_output_reload = false;
    const int nw = std::max(1, MipsHardRegNregs(fpr_hr, r_fpr_expr.mode, gp64, fp64));
    if (opt_level == 0 && !r_fpr_expr.IsHardReg() && fpr_hr >= 32 && fpr_hr < 52 &&
        reg_renumber.contains(r_fpr) && sum_it != summaries.end() && !sum_it->second.multi_block &&
        sum_it->second.only_block == b && !sum_it->second.used_in_special_context &&
        sum_it->second.def_count == 1 && sum_it->second.use_count == 1) {
      // Mirrors `stupid.c:322-395` (`stupid_find_reg`) and `reload1.c:3628-3711`:
      // at `-O0`, `stupid_find_reg` scans FPRs ascending (`32, 34, ...`) and
      // reuses an FPR whose previous pseudo dies at instruction `i`, whereas
      // `reload` (without `REG_DEAD` notes) allocates an unused higher FPR
      // `fpr_hr`. If an input operand of `op_insn` occupies a lower FPR `lo_hr
      // < fpr_hr` and dies at `i` with no overlapping occupant across `[i, i+1]`,
      // `r_fpr -> fpr_hr` is proven to be a `reload` FPR output reload.
      absl::btree_set<int> lower_rhs_fpr_hrs;
      op_insn.pattern.children[1].Visit([&](const RtlExpr& n) {
        if (n.op == RtlOp::kReg && !n.IsArgPointerReg()) {
          const int nhr = EffectiveHardReg(n.RegNo(), reg_renumber);
          if (nhr >= 32 && nhr < fpr_hr && (fp64 || (nhr % 2) == 0)) {
            if (n.IsPseudoReg()) {
              const auto nsum = summaries.find(n.RegNo());
              if (nsum != summaries.end() && !nsum->second.multi_block &&
                  nsum->second.only_block == b) {
                bool used_after = false;
                for (size_t k = i + 1; k < insns.size(); ++k) {
                  if (!drop_fp_out[k] && insns[k].pattern.ContainsReg(n.RegNo())) {
                    used_after = true;
                    break;
                  }
                }
                if (!used_after) {
                  lower_rhs_fpr_hrs.insert(nhr);
                }
              }
            }
          }
        }
      });
      for (int lo_hr : lower_rhs_fpr_hrs) {
        if (MipsHardRegNregs(lo_hr, r_fpr_expr.mode, gp64, fp64) != nw) {
          continue;
        }
        bool straddles_lo = false;
        for (size_t k = i + 1; k < insns.size() && !straddles_lo; ++k) {
          if (drop_fp_out[k]) {
            continue;
          }
          bool touches_lo = false;
          insns[k].pattern.Visit([&](const RtlExpr& n) {
            if (n.op == RtlOp::kReg && !n.IsArgPointerReg()) {
              const int nhr = EffectiveHardReg(n.RegNo(), reg_renumber);
              if (nhr >= 32 && nhr < 64) {
                const int nnw = std::max(1, MipsHardRegNregs(nhr, n.mode, gp64, fp64));
                if (nhr < lo_hr + nw && lo_hr < nhr + nnw) {
                  touches_lo = true;
                }
              }
            }
          });
          if (!touches_lo) {
            continue;
          }
          const bool clean_set_of_lo =
              insns[k].pattern.op == RtlOp::kSet && insns[k].pattern.children.size() == 2 &&
              insns[k].pattern.children[0].op == RtlOp::kReg &&
              !insns[k].pattern.children[0].IsArgPointerReg() &&
              EffectiveHardReg(insns[k].pattern.children[0].RegNo(), reg_renumber) == lo_hr &&
              !insns[k].pattern.children[1].ContainsReg(insns[k].pattern.children[0].RegNo());
          if (clean_set_of_lo) {
            break;
          }
          straddles_lo = true;
        }
        if (!straddles_lo) {
          o0_proven_fpr_output_reload = true;
          break;
        }
      }
      // Also check any lower caller-saved aligned FPR `lo_hr in [32, fpr_hr)`
      // that is completely unoccupied across `[i, i+1]` (`stupid.c:322-370`
      // `stupid_find_reg` would have assigned `lo_hr` instead of `fpr_hr` if
      // `r_fpr` were a genuine pre-reload pseudo rather than a `reload` spill).
      if (!o0_proven_fpr_output_reload) {
        std::optional<size_t> prev_call;
        for (size_t k = i; k > 0; --k) {
          if (!drop_fp_out[k - 1] && IsCallPattern(insns[k - 1].pattern)) {
            prev_call = k - 1;
            break;
          }
        }
        std::optional<size_t> next_call;
        for (size_t k = i + 2; k < insns.size(); ++k) {
          if (!drop_fp_out[k] && IsCallPattern(insns[k].pattern)) {
            next_call = k;
            break;
          }
        }
        const int step = fp64 ? 1 : 2;
        for (int lo_hr = 32; lo_hr < fpr_hr && !o0_proven_fpr_output_reload; lo_hr += step) {
          if (MipsHardRegNregs(lo_hr, r_fpr_expr.mode, gp64, fp64) != nw) {
            continue;
          }
          // Check whether any pseudo mapped to `[lo_hr, lo_hr + nw)` can be
          // live across `[i, i+1]` (call-clobbered FPRs `< 52` cannot cross a
          // `CALL_INSN`, `stupid.c:340-341`).
          bool lo_busy = false;
          if (!prev_call.has_value() || !next_call.has_value()) {
            for (const auto& [p, phr] : reg_renumber) {
              if (p < kFirstPseudoRegister || p == r_fpr || phr < 32 || phr >= 64) {
                continue;
              }
              const auto psum = summaries.find(p);
              if (psum == summaries.end() || psum->second.multi_block) {
                if (phr < lo_hr + nw && lo_hr < phr + 2) {
                  lo_busy = true;
                  break;
                }
              }
            }
          }
          if (lo_busy) {
            continue;
          }
          const size_t scan_lo = prev_call.has_value() ? (*prev_call + 1) : 0;
          const size_t scan_hi = next_call.has_value() ? *next_call : insns.size();
          // Ensure no pseudo overlapping `[lo_hr, lo_hr + nw)` straddles
          // `[i, i+1]` and no hard-reg occurrence overlaps `[i, i+1]` or is
          // read in `[i+1, scan_hi)` before being cleanly written.
          absl::btree_set<int> pseudos_before_i;
          for (size_t k = scan_lo; k < scan_hi && !lo_busy; ++k) {
            if (drop_fp_out[k]) {
              continue;
            }
            bool touches_lo_hr = false;
            bool touches_lo_hard = false;
            insns[k].pattern.Visit([&](const RtlExpr& n) {
              if (n.op == RtlOp::kReg && !n.IsArgPointerReg()) {
                const int nhr = EffectiveHardReg(n.RegNo(), reg_renumber);
                if (nhr >= 32 && nhr < 64) {
                  const int nnw = std::max(1, MipsHardRegNregs(nhr, n.mode, gp64, fp64));
                  if (nhr < lo_hr + nw && lo_hr < nhr + nnw) {
                    touches_lo_hr = true;
                    if (n.IsPseudoReg()) {
                      if (k < i) {
                        pseudos_before_i.insert(n.RegNo());
                      } else if (k == i || k == i + 1 || pseudos_before_i.contains(n.RegNo())) {
                        lo_busy = true;
                      }
                    } else {
                      touches_lo_hard = true;
                    }
                  }
                }
              }
            });
            if (!lo_busy && touches_lo_hard) {
              if (k == i || k == i + 1) {
                lo_busy = true;
              } else if (k > i + 1) {
                const bool clean_set = insns[k].pattern.op == RtlOp::kSet &&
                                       insns[k].pattern.children.size() == 2 &&
                                       insns[k].pattern.children[0].IsHardReg() &&
                                       insns[k].pattern.children[0].RegNo() == lo_hr &&
                                       !insns[k].pattern.children[1].ContainsReg(lo_hr);
                if (clean_set) {
                  // Only breaks hard-reg liveness; still check remaining
                  // pseudos? Since `lo_hr` is cleanly overwritten here, no
                  // pseudo from `< i` can survive past `k` either.
                  break;
                }
                lo_busy = true;
              }
            }
          }
          if (!lo_busy && !next_call.has_value() && lo_hr == 32 &&
              !rpo_blocks[b].successors.empty()) {
            lo_busy = true;
          }
          if (!lo_busy) {
            o0_proven_fpr_output_reload = true;
          }
        }
      }
    }
    const bool is_scratch_pseudo_fpr =
        o0_proven_fpr_output_reload ||
        (!r_fpr_expr.IsHardReg() && opt_level > 0 && fpr_hr >= 32 && fpr_hr < 52 &&
         reg_renumber.contains(r_fpr) && sum_it != summaries.end() && !sum_it->second.multi_block &&
         sum_it->second.only_block == b && !sum_it->second.used_in_special_context &&
         sum_it->second.use_count >= 1);
    // Mirrors `reload.c:1575-1606` + `reload1.c:6243-6330`: an FPR output
    // reload can also reuse a dying input FPR (including a callee-saved or
    // multi-block pseudo's hard reg) as `reload_reg_rtx`, preserving
    // `(REG_DEAD r_fpr)` on the rewritten RMW `op_insn` and emitting a
    // note-free `(set dst_gpr r_fpr)` copy after which `r_fpr` is dead.
    const bool op_has_dead_fpr =
        std::any_of(op_insn.reg_notes.begin(), op_insn.reg_notes.end(), [&](const RtlRegNote& n) {
          return n.kind == RtlMachineMode::kRegDead && n.datum.op == RtlOp::kReg &&
                 !n.datum.IsArgPointerReg() && n.datum.RegNo() == r_fpr;
        });
    const bool is_dead_input_reuse_fpr = !r_fpr_expr.IsHardReg() && opt_level > 0 && fpr_hr >= 32 &&
                                         fpr_hr < 64 && reg_renumber.contains(r_fpr) &&
                                         op_has_dead_fpr &&
                                         op_insn.pattern.children[1].ContainsReg(r_fpr);
    if (!r_fpr_expr.IsHardReg() && !is_scratch_pseudo_fpr && !is_dead_input_reuse_fpr) {
      continue;
    }
    bool rhs_uses_fpr_hr = false;
    std::optional<RtlExpr> rhs_fpr_input_reg;
    op_insn.pattern.children[1].Visit([&](const RtlExpr& n) {
      if (n.op == RtlOp::kReg && !n.IsArgPointerReg()) {
        const int nhr = EffectiveHardReg(n.RegNo(), reg_renumber);
        if (nhr >= 0) {
          const int nnw = std::max(1, MipsHardRegNregs(nhr, n.mode, gp64, fp64));
          if (nhr < fpr_hr + nw && fpr_hr < nhr + nnw) {
            rhs_uses_fpr_hr = true;
            if (!rhs_fpr_input_reg.has_value()) {
              rhs_fpr_input_reg = n;
            }
          }
        }
      }
    });

    const size_t max_mv_idx = (opt_level < 2) ? (i + 1) : (insns.size() - 1);
    for (size_t mv_idx = i + 1; mv_idx <= max_mv_idx; ++mv_idx) {
      if (drop_fp_out[mv_idx]) {
        continue;
      }
      const RtlPatternAndNotes& mv_insn = insns[mv_idx];
      if (mv_insn.pattern.op == RtlOp::kSet && mv_insn.pattern.children.size() == 2) {
        const RtlExpr& mv_dst = mv_insn.pattern.children[0];
        const RtlExpr& mv_src = mv_insn.pattern.children[1];
        const std::optional<UnwrappedRegOperand> dst_info =
            UnwrapRegOrSubregOperand(mv_dst, reg_renumber, gp64, fp64);
        const int dst_hr = dst_info.has_value() ? dst_info->eff_hr : 64;
        if (opt_level == 0 && r_fpr >= kFirstPseudoRegister &&
            (!dst_info.has_value() || dst_hr < 2 || dst_hr >= 32 ||
             (!dst_info->is_pseudo && (!o0_proven_fpr_output_reload || mv_dst.flags.integrated)))) {
          break;
        }
        // `dst_hr` in `[0, 32)` (GPR or GPR-allocated pseudo) or `-1`
        // (unallocated pseudo) requires an `"=f"` FPR output reload.
        const std::optional<RtlExpr> reconstructed_dst =
            (dst_info.has_value() && !dst_info->is_pseudo && mv_src.op == RtlOp::kReg &&
             !mv_src.IsArgPointerReg() && r_fpr == mv_src.RegNo() &&
             r_fpr_expr.mode == mv_src.mode && mv_dst.mode == mv_src.mode && dst_hr < 32)
                ? TryReconstructAlteredGprSubregInBlock(
                      insns, mv_idx, /*is_write=*/true, reg_renumber, mv_dst, opt_level, gp64, fp64,
                      frame_pointer_needed, &all_parsed_blocks, &rpo_blocks, b)
                : std::nullopt;
        const bool dead_input_reuse_match = is_dead_input_reuse_fpr && mv_insn.reg_notes.empty();
        const bool pseudo_fpr_allowed =
            r_fpr_expr.IsHardReg() || is_scratch_pseudo_fpr || dead_input_reuse_match;
        const bool scratch_pseudo_dst_ok =
            !is_scratch_pseudo_fpr || o0_proven_fpr_output_reload || dead_input_reuse_match ||
            reconstructed_dst.has_value() || (dst_hr >= 16 && dst_hr <= 23) || dst_hr == 30 ||
            dst_hr < 0 || (proven_spill_regs != nullptr && proven_spill_regs->contains(fpr_hr));
        if (pseudo_fpr_allowed && scratch_pseudo_dst_ok && dst_info.has_value() &&
            mv_src.op == RtlOp::kReg && !mv_src.IsArgPointerReg() && r_fpr == mv_src.RegNo() &&
            r_fpr_expr.mode == mv_src.mode && mv_dst.mode == mv_src.mode && dst_hr < 32 &&
            InsnHasOnlyOptionalDeadNoteOn(mv_insn, mv_src.RegNo())) {
          const RtlExpr mv_dst_copy = reconstructed_dst.has_value() ? *reconstructed_dst : mv_dst;
          const int dst_outer_reg =
              (reconstructed_dst.has_value() && reconstructed_dst->IsSubreg() &&
               !reconstructed_dst->children.empty() && reconstructed_dst->children[0].IsPseudoReg())
                  ? reconstructed_dst->children[0].RegNo()
                  : -1;
          bool fpr_or_cfg_conflict = (mv_idx > i + 1 && dst_hr >= 0 && rhs_uses_fpr_hr);
          bool dst_interferes_before_mv = false;
          for (size_t k = i + 1; k < mv_idx && !fpr_or_cfg_conflict; ++k) {
            if (drop_fp_out[k]) {
              continue;
            }
            const RtlExpr& mid = insns[k].pattern;
            if (IsCallPattern(mid) || IsControlFlowBoundaryPattern(mid) || mid.ContainsReg(r_fpr)) {
              fpr_or_cfg_conflict = true;
              break;
            }
            for (int w = 0; w < nw && !fpr_or_cfg_conflict; ++w) {
              if (InsnWritesOrClobbersRegOrEffHr(mid, reg_renumber, gp64, fp64, r_fpr,
                                                 fpr_hr + w)) {
                fpr_or_cfg_conflict = true;
              }
            }
            if (fpr_or_cfg_conflict) {
              break;
            }
            if (mid.ContainsReg(dst_info->regno) ||
                InsnWritesOrClobbersRegOrEffHr(mid, reg_renumber, gp64, fp64, dst_info->regno,
                                               -1)) {
              dst_interferes_before_mv = true;
            }
            if (dst_hr >= 0 && !dst_interferes_before_mv) {
              for (int w = 0; w < dst_info->eff_nw; ++w) {
                if (InsnWritesOrClobbersRegOrEffHr(mid, reg_renumber, gp64, fp64, dst_info->regno,
                                                   dst_hr + w)) {
                  dst_interferes_before_mv = true;
                  break;
                }
              }
              if (!dst_interferes_before_mv) {
                mid.Visit([&](const RtlExpr& n) {
                  if (n.op == RtlOp::kReg && !n.IsArgPointerReg()) {
                    const int nhr = EffectiveHardReg(n.RegNo(), reg_renumber);
                    if (nhr >= 0) {
                      const int nnw = std::max(1, MipsHardRegNregs(nhr, n.mode, gp64, fp64));
                      if (nhr < dst_hr + dst_info->eff_nw && dst_hr < nhr + nnw) {
                        dst_interferes_before_mv = true;
                      }
                    }
                  }
                });
              }
            }
          }

          bool sink_op_to_mv = false;
          bool pre_mv_conflict = fpr_or_cfg_conflict;
          if (!pre_mv_conflict && dst_interferes_before_mv) {
            if (CanSinkFprOutputOpToMove(insns, drop_fp_out, i, mv_idx, opt_level, gp64, fp64,
                                         reg_renumber)) {
              sink_op_to_mv = true;
            } else {
              pre_mv_conflict = true;
            }
          }

          if (!pre_mv_conflict) {
            const FprOutputInheritedScan inh = ScanFprOutputReloadInheritedReads(
                all_parsed_blocks, rpo_blocks, b, insns, drop_fp_out, i, mv_idx, r_fpr, fpr_hr, nw,
                r_fpr_expr.mode, mv_dst, *dst_info, gp64, fp64, dead_input_reuse_match,
                reg_renumber, summaries);
            if (inh.uses_ok) {
              const RtlExpr saved_r_fpr_expr = r_fpr_expr;
              op_insn.pattern.children[0] = mv_dst_copy;
              if (op_insn.pattern.children[1].ContainsReg(r_fpr)) {
                op_insn.reg_notes.erase(
                    std::remove_if(op_insn.reg_notes.begin(), op_insn.reg_notes.end(),
                                   [&](const RtlRegNote& n) {
                                     return n.kind == RtlMachineMode::kRegUnused &&
                                            n.datum.op == RtlOp::kReg &&
                                            !n.datum.IsArgPointerReg() && n.datum.RegNo() == r_fpr;
                                   }),
                    op_insn.reg_notes.end());
              } else {
                RemoveDeadOrUnusedNotesForReg(&op_insn.reg_notes, r_fpr);
              }
              if (rhs_fpr_input_reg.has_value()) {
                const int prio_reg = rhs_fpr_input_reg->RegNo();
                op_insn.reg_notes.erase(
                    std::remove_if(op_insn.reg_notes.begin(), op_insn.reg_notes.end(),
                                   [&](const RtlRegNote& n) {
                                     return n.kind == RtlMachineMode::kRegDead &&
                                            n.datum.op == RtlOp::kReg &&
                                            !n.datum.IsArgPointerReg() &&
                                            n.datum.RegNo() == prio_reg;
                                   }),
                    op_insn.reg_notes.end());
                auto prio_ins_it = std::find_if(
                    op_insn.reg_notes.begin(), op_insn.reg_notes.end(),
                    [](const RtlRegNote& ex) { return ex.kind != RtlMachineMode::kRegEquiv; });
                op_insn.reg_notes.insert(prio_ins_it, RtlRegNote{
                                                          .kind = RtlMachineMode::kRegDead,
                                                          .datum = *rhs_fpr_input_reg,
                                                      });
                if (combine_priority_dead_regs != nullptr) {
                  combine_priority_dead_regs->insert(prio_reg);
                }
              }
              if (inh.inherited_reads > 0) {
                for (size_t m = mv_idx + 1; m <= inh.last_inh_idx; ++m) {
                  if (!drop_fp_out[m] &&
                      ReplaceReadRegInPattern(&insns[m].pattern, r_fpr, saved_r_fpr_expr.mode,
                                              mv_dst_copy)) {
                    if (reconstructed_dst.has_value() && mv_dst.IsHardReg()) {
                      for (RtlRegNote& note : insns[m].reg_notes) {
                        if (note.kind == RtlMachineMode::kRegEqual ||
                            note.kind == RtlMachineMode::kRegEquiv) {
                          ReplaceRegInExpr(&note.datum, mv_dst.RegNo(), mv_dst.mode,
                                           *reconstructed_dst);
                        }
                      }
                    }
                    if (!insns[m].pattern.ContainsReg(r_fpr)) {
                      RemoveDeadOrUnusedNotesForReg(&insns[m].reg_notes, r_fpr);
                    }
                  }
                }
                if (target_note_pseudos != nullptr &&
                    (dst_info->is_pseudo || dst_outer_reg >= kFirstPseudoRegister)) {
                  target_note_pseudos->insert(dst_info->is_pseudo ? dst_info->regno
                                                                  : dst_outer_reg);
                }
              }
              if (sink_op_to_mv) {
                insns[mv_idx] = std::move(op_insn);
                drop_fp_out[i] = true;
              } else {
                drop_fp_out[mv_idx] = true;
              }
              if (reversed_reload_regs != nullptr && !rhs_uses_fpr_hr) {
                for (int k = 0; k < nw; ++k) {
                  reversed_reload_regs->insert(fpr_hr + k);
                }
              }
              if (proven_spill_regs != nullptr && !rhs_uses_fpr_hr) {
                for (int k = 0; k < nw; ++k) {
                  proven_spill_regs->insert(fpr_hr + k);
                }
              }
              if (folded_scratch_pseudos != nullptr && r_fpr >= kFirstPseudoRegister &&
                  !rhs_uses_fpr_hr && sum_it != summaries.end() && !sum_it->second.multi_block) {
                folded_scratch_pseudos->insert(r_fpr);
              }
              break;
            }
          }
        }
      }

      bool stop_scan = IsCallPattern(mv_insn.pattern) ||
                       IsControlFlowBoundaryPattern(mv_insn.pattern) ||
                       mv_insn.pattern.ContainsReg(r_fpr);
      for (int w = 0; w < nw && !stop_scan; ++w) {
        if (InsnWritesOrClobbersRegOrEffHr(mv_insn.pattern, reg_renumber, gp64, fp64, r_fpr,
                                           fpr_hr + w)) {
          stop_scan = true;
        }
      }
      if (stop_scan) {
        break;
      }
    }
  }
  std::vector<RtlPatternAndNotes> compact;
  compact.reserve(insns.size());
  for (size_t i = 0; i < insns.size(); ++i) {
    if (!drop_fp_out[i]) {
      compact.push_back(std::move(insns[i]));
    }
  }
  insns = std::move(compact);
}

// Pass D: Reverse `reload()` inheritance of an FPR-allocated pseudo `p_fpr`
// past its own pre-reload `REG_DEAD p_fpr` note on `(set (reg:SF/DF r_gpr) (reg:SF/DF p_fpr))`.
void ReverseFprDeadCopyInheritanceInBlock(const absl::flat_hash_map<int, int>& reg_renumber,
                                          bool gp64, bool fp64,
                                          std::vector<RtlPatternAndNotes>* insns_ptr) {
  std::vector<RtlPatternAndNotes>& insns = *insns_ptr;
  for (size_t i = 0; i + 1 < insns.size(); ++i) {
    const RtlPatternAndNotes& mv_insn = insns[i];
    if (mv_insn.pattern.op != RtlOp::kSet || mv_insn.pattern.children.size() != 2) {
      continue;
    }
    const RtlExpr& r_gpr_expr = mv_insn.pattern.children[0];
    const RtlExpr& p_fpr_expr = mv_insn.pattern.children[1];
    if (!r_gpr_expr.IsHardReg() || r_gpr_expr.RegNo() >= 32 || !p_fpr_expr.IsPseudoReg() ||
        r_gpr_expr.mode != p_fpr_expr.mode ||
        (r_gpr_expr.mode != RtlMachineMode::kSF && r_gpr_expr.mode != RtlMachineMode::kDF)) {
      continue;
    }
    const int r_gpr = r_gpr_expr.RegNo();
    const int p_fpr = p_fpr_expr.RegNo();
    const int fpr_hr = EffectiveHardReg(p_fpr, reg_renumber);
    if (fpr_hr < 32 || fpr_hr >= 64) {
      continue;
    }
    const bool has_dead_p =
        std::any_of(mv_insn.reg_notes.begin(), mv_insn.reg_notes.end(), [&](const RtlRegNote& n) {
          return n.kind == RtlMachineMode::kRegDead && n.datum.IsPseudoReg() &&
                 n.datum.RegNo() == p_fpr;
        });
    if (!has_dead_p) {
      continue;
    }
    const int gpr_nw = std::max(1, MipsHardRegNregs(r_gpr, r_gpr_expr.mode, gp64, fp64));
    const int fpr_nw = std::max(1, MipsHardRegNregs(fpr_hr, p_fpr_expr.mode, gp64, fp64));
    for (size_t m = i + 1; m < insns.size(); ++m) {
      RtlExpr& m_pat = insns[m].pattern;
      if (m_pat.op == RtlOp::kSet && m_pat.children.size() == 2 &&
          IsFprOnlyRhsExpr(m_pat.children[1]) && m_pat.children[1].ContainsReg(p_fpr)) {
        if (ReplaceReadRegInPattern(&m_pat, p_fpr, p_fpr_expr.mode,
                                    RtlExpr::MakeReg(r_gpr_expr.mode, r_gpr)) &&
            !m_pat.ContainsReg(p_fpr)) {
          RemoveDeadOrUnusedNotesForReg(&insns[m].reg_notes, p_fpr);
        }
      }
      bool stop = IsCallPattern(m_pat) || IsControlFlowBoundaryPattern(m_pat);
      for (int w = 0; w < fpr_nw && !stop; ++w) {
        if (InsnWritesOrClobbersRegOrEffHr(m_pat, reg_renumber, gp64, fp64, p_fpr, fpr_hr + w)) {
          stop = true;
        }
      }
      for (int w = 0; w < gpr_nw && !stop; ++w) {
        if (InsnWritesOrClobbersRegOrEffHr(m_pat, reg_renumber, gp64, fp64, r_gpr + w, r_gpr + w)) {
          stop = true;
        }
      }
      if (stop) {
        break;
      }
    }
  }
}

// Pass E (`reload.c:840-854, 893-913, 933-944, 981-1002`, `reload.c:5168-5180`):
// On MIPS (`config/mips/mips.c:3431-3465`), FPR hard registers (`32..63`) reject
// integer modes (`!HARD_REGNO_MODE_OK(fpr, int_mode)`), so `push_reload` reloads
// the inner `SF`/`DF` FPR operand into a GPR while keeping the outer integer
// `SUBREG` (`(subreg:M_int (reg:SF/DF r_gpr) w)`). Fold both input and output
// `SUBREG` inner-FPR reloads while preserving the outer `SUBREG`.
void FoldFprToGprSubregReloadsInBlock(
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks,
    const std::vector<RtlBasicBlock>& rpo_blocks, size_t b, int opt_level, bool gp64, bool fp64,
    const absl::flat_hash_map<int, int>& reg_renumber,
    const absl::flat_hash_map<int, PseudoUseSummary>& summaries,
    std::vector<RtlPatternAndNotes>* insns_ptr, absl::flat_hash_set<int>* reversed_reload_regs,
    absl::flat_hash_set<int>* proven_spill_regs, absl::flat_hash_set<int>* folded_scratch_pseudos,
    absl::flat_hash_set<int>* target_note_pseudos) {
  std::vector<RtlPatternAndNotes>& insns = *insns_ptr;
  auto is_int_subreg_mode = [](RtlMachineMode m) {
    return m == RtlMachineMode::kQi || m == RtlMachineMode::kHi || m == RtlMachineMode::kSi ||
           m == RtlMachineMode::kDi;
  };

  // E.1: Input reload `(set (reg:SF/DF r_gpr) (reg:SF/DF p_fpr))` -> consumer
  // reading `(subreg:M_int (reg:SF/DF r_gpr) w)` (`reload.c:840-854, 893-913`).
  {
    std::vector<bool> drop_in(insns.size(), false);
    for (int idx = static_cast<int>(insns.size()) - 2; idx >= 0; --idx) {
      const size_t i = static_cast<size_t>(idx);
      if (drop_in[i]) {
        continue;
      }
      const RtlPatternAndNotes& in_insn = insns[i];
      if (in_insn.pattern.op != RtlOp::kSet || in_insn.pattern.children.size() != 2) {
        continue;
      }
      const RtlExpr& r_gpr_expr = in_insn.pattern.children[0];
      const RtlExpr& p_fpr_expr = in_insn.pattern.children[1];
      if (r_gpr_expr.op != RtlOp::kReg || p_fpr_expr.op != RtlOp::kReg ||
          r_gpr_expr.IsArgPointerReg() || p_fpr_expr.IsArgPointerReg() || r_gpr_expr.flags.Any() ||
          r_gpr_expr.mode != p_fpr_expr.mode ||
          (r_gpr_expr.mode != RtlMachineMode::kSF && r_gpr_expr.mode != RtlMachineMode::kDF) ||
          !InsnHasOnlyOptionalDeadNoteOn(in_insn, p_fpr_expr.RegNo())) {
        continue;
      }
      const int r_gpr = r_gpr_expr.RegNo();
      const int gpr_hr = EffectiveHardReg(r_gpr, reg_renumber);
      const int fpr_hr = EffectiveHardReg(p_fpr_expr.RegNo(), reg_renumber);
      if (gpr_hr < 2 || gpr_hr >= 32 || fpr_hr < 32 || fpr_hr >= 64) {
        continue;
      }
      if (r_gpr >= kFirstPseudoRegister) {
        auto sum_it = summaries.find(r_gpr);
        if (sum_it == summaries.end() || sum_it->second.multi_block ||
            sum_it->second.only_block != b || sum_it->second.def_count != 1 ||
            sum_it->second.use_count != 1 || sum_it->second.used_in_special_context) {
          continue;
        }
      }
      const int gpr_nw = std::max(1, MipsHardRegNregs(gpr_hr, r_gpr_expr.mode, gp64, fp64));
      const int fpr_nw = std::max(1, MipsHardRegNregs(fpr_hr, p_fpr_expr.mode, gp64, fp64));
      const size_t max_op_idx = (opt_level >= 2) ? (insns.size() - 1) : (i + 1);
      for (size_t op_idx = i + 1; op_idx <= max_op_idx; ++op_idx) {
        if (drop_in[op_idx]) {
          continue;
        }
        RtlPatternAndNotes& op_insn = insns[op_idx];
        if (IsCallPattern(op_insn.pattern) || IsControlFlowBoundaryPattern(op_insn.pattern)) {
          break;
        }
        int subreg_hits = 0;
        int bare_hits = 0;
        auto inspect_reads = [&](const auto& self, const RtlExpr& e, bool in_int_subreg) -> void {
          if (e.op == RtlOp::kSubreg && e.children.size() == 1 && e.children[0].op == RtlOp::kReg &&
              !e.children[0].IsArgPointerReg() && e.children[0].RegNo() == r_gpr &&
              e.children[0].mode == r_gpr_expr.mode && is_int_subreg_mode(e.mode)) {
            ++subreg_hits;
            return;
          }
          if (e.op == RtlOp::kReg && !e.IsArgPointerReg() && e.RegNo() == r_gpr && !in_int_subreg) {
            ++bare_hits;
            return;
          }
          for (const RtlExpr& ch : e.children) {
            self(self, ch, false);
          }
        };
        if (op_insn.pattern.op == RtlOp::kSet && op_insn.pattern.children.size() == 2) {
          if (op_insn.pattern.children[0].op != RtlOp::kReg &&
              op_insn.pattern.children[0].op != RtlOp::kSubreg) {
            inspect_reads(inspect_reads, op_insn.pattern.children[0], false);
          }
          inspect_reads(inspect_reads, op_insn.pattern.children[1], false);
        }
        if (subreg_hits > 0 && bare_hits == 0) {
          // Guard plain same-size copy `(set dst (subreg:SI (reg:SF r_gpr) 0))`
          // where `dst` is a distinct GPR (`find_dummy_reload` would pick `dst`).
          bool plain_mismatched_copy = false;
          if (op_insn.pattern.children[0].op == RtlOp::kReg &&
              !op_insn.pattern.children[0].IsArgPointerReg() &&
              op_insn.pattern.children[1].op == RtlOp::kSubreg &&
              MipsModeByteSize(op_insn.pattern.children[1].mode) ==
                  MipsModeByteSize(r_gpr_expr.mode)) {
            const int dst_hr = EffectiveHardReg(op_insn.pattern.children[0].RegNo(), reg_renumber);
            if (dst_hr >= 0 && dst_hr < 32 && dst_hr != gpr_hr) {
              plain_mismatched_copy = true;
            }
          }
          const RtlExpr& op_dst = op_insn.pattern.children[0];
          const bool overwritten =
              (op_dst.op == RtlOp::kReg && !op_dst.IsArgPointerReg() &&
               EffectiveHardReg(op_dst.RegNo(), reg_renumber) == gpr_hr &&
               MipsModeByteSize(op_dst.mode) >= MipsModeByteSize(r_gpr_expr.mode)) ||
              (op_dst.op == RtlOp::kSubreg && op_dst.int_val == 0 && op_dst.children.size() == 1 &&
               op_dst.children[0].op == RtlOp::kReg && !op_dst.children[0].IsArgPointerReg() &&
               EffectiveHardReg(op_dst.children[0].RegNo(), reg_renumber) == gpr_hr &&
               MipsModeByteSize(op_dst.mode) >= MipsModeByteSize(r_gpr_expr.mode));
          const bool dead_after =
              (r_gpr >= kFirstPseudoRegister) || overwritten ||
              IsHardRegRangeDeadAfterInsn(all_parsed_blocks, rpo_blocks, b, insns, op_idx, &drop_in,
                                          gpr_hr, gpr_nw, reg_renumber, gp64, fp64,
                                          /*check_implicit_return_regs=*/false);
          if (!plain_mismatched_copy && dead_after) {
            auto replace_inner = [&](RtlExpr* root) {
              root->Mutate([&](RtlExpr& e) {
                if (e.op == RtlOp::kSubreg && e.children.size() == 1 &&
                    e.children[0].op == RtlOp::kReg && !e.children[0].IsArgPointerReg() &&
                    e.children[0].RegNo() == r_gpr && e.children[0].mode == r_gpr_expr.mode &&
                    is_int_subreg_mode(e.mode)) {
                  e.children[0] = p_fpr_expr;
                }
              });
            };
            if (op_insn.pattern.children[0].op != RtlOp::kReg &&
                op_insn.pattern.children[0].op != RtlOp::kSubreg) {
              replace_inner(&op_insn.pattern.children[0]);
            }
            replace_inner(&op_insn.pattern.children[1]);
            if (!overwritten) {
              RemoveDeadOrUnusedNotesForReg(&op_insn.reg_notes, r_gpr);
            }
            TransferRegDeadNotesToConsumer(in_insn.reg_notes,
                                           /*mark_pseudo_targets=*/r_gpr >= kFirstPseudoRegister,
                                           &op_insn, target_note_pseudos);
            drop_in[i] = true;
            if (reversed_reload_regs != nullptr) {
              for (int w = 0; w < gpr_nw; ++w) reversed_reload_regs->insert(gpr_hr + w);
            }
            if (proven_spill_regs != nullptr && !overwritten) {
              for (int w = 0; w < gpr_nw; ++w) proven_spill_regs->insert(gpr_hr + w);
            }
            if (folded_scratch_pseudos != nullptr && r_gpr >= kFirstPseudoRegister) {
              folded_scratch_pseudos->insert(r_gpr);
            }
          }
          break;
        }
        bool conflict = op_insn.pattern.ContainsReg(r_gpr) ||
                        InsnWritesOrClobbersRegOrEffHr(op_insn.pattern, reg_renumber, gp64, fp64,
                                                       p_fpr_expr.RegNo(), -1);
        for (int w = 0; w < gpr_nw && !conflict; ++w) {
          if (InsnWritesOrClobbersRegOrEffHr(op_insn.pattern, reg_renumber, gp64, fp64, r_gpr,
                                             gpr_hr + w)) {
            conflict = true;
          }
        }
        for (int w = 0; w < fpr_nw && !conflict; ++w) {
          if (InsnWritesOrClobbersRegOrEffHr(op_insn.pattern, reg_renumber, gp64, fp64, -1,
                                             fpr_hr + w)) {
            conflict = true;
          }
        }
        if (conflict) {
          break;
        }
      }
    }
    std::vector<RtlPatternAndNotes> compact;
    compact.reserve(insns.size());
    for (size_t i = 0; i < insns.size(); ++i) {
      if (!drop_in[i]) compact.push_back(std::move(insns[i]));
    }
    insns = std::move(compact);
  }

  // E.2: Output reload `(set (subreg:M_int (reg:SF/DF r_gpr) 0) rhs)` followed
  // by `(set (reg:SF/DF p_fpr) (reg:SF/DF r_gpr))` (`reload.c:933-944, 981-1002`).
  {
    std::vector<bool> drop_out(insns.size(), false);
    for (size_t i = 0; i + 1 < insns.size(); ++i) {
      if (drop_out[i]) {
        continue;
      }
      RtlPatternAndNotes& def_insn = insns[i];
      if (def_insn.pattern.op != RtlOp::kSet || def_insn.pattern.children.size() != 2) {
        continue;
      }
      RtlExpr& def_dst = def_insn.pattern.children[0];
      if (def_dst.op != RtlOp::kSubreg || def_dst.int_val != 0 || def_dst.children.size() != 1 ||
          !is_int_subreg_mode(def_dst.mode) || def_dst.children[0].op != RtlOp::kReg ||
          def_dst.children[0].IsArgPointerReg() || def_dst.children[0].flags.Any()) {
        continue;
      }
      const RtlExpr& r_gpr_expr = def_dst.children[0];
      if (r_gpr_expr.mode != RtlMachineMode::kSF && r_gpr_expr.mode != RtlMachineMode::kDF) {
        continue;
      }
      const int r_gpr = r_gpr_expr.RegNo();
      const int gpr_hr = EffectiveHardReg(r_gpr, reg_renumber);
      if (gpr_hr < 2 || gpr_hr >= 32) {
        continue;
      }
      if (r_gpr >= kFirstPseudoRegister) {
        auto sum_it = summaries.find(r_gpr);
        if (sum_it == summaries.end() || sum_it->second.multi_block ||
            sum_it->second.only_block != b || sum_it->second.def_count != 1 ||
            sum_it->second.use_count != 1 || sum_it->second.used_in_special_context) {
          continue;
        }
      }
      const int gpr_nw = std::max(1, MipsHardRegNregs(gpr_hr, r_gpr_expr.mode, gp64, fp64));
      const size_t max_mv_idx = (opt_level >= 2) ? (insns.size() - 1) : (i + 1);
      for (size_t mv_idx = i + 1; mv_idx <= max_mv_idx; ++mv_idx) {
        if (drop_out[mv_idx]) {
          continue;
        }
        const RtlPatternAndNotes& mv_insn = insns[mv_idx];
        if (mv_insn.pattern.op == RtlOp::kSet && mv_insn.pattern.children.size() == 2) {
          const RtlExpr& p_fpr_expr = mv_insn.pattern.children[0];
          const RtlExpr& mv_src = mv_insn.pattern.children[1];
          if (p_fpr_expr.op == RtlOp::kReg && !p_fpr_expr.IsArgPointerReg() &&
              mv_src.op == RtlOp::kReg && !mv_src.IsArgPointerReg() && mv_src.RegNo() == r_gpr &&
              mv_src.mode == r_gpr_expr.mode && p_fpr_expr.mode == r_gpr_expr.mode &&
              InsnHasOnlyOptionalDeadNoteOn(mv_insn, r_gpr)) {
            const int fpr_hr = EffectiveHardReg(p_fpr_expr.RegNo(), reg_renumber);
            if (fpr_hr >= 32 && fpr_hr < 64) {
              const int fpr_nw = std::max(1, MipsHardRegNregs(fpr_hr, p_fpr_expr.mode, gp64, fp64));
              bool fpr_conflict = false;
              for (size_t k = i + 1; k < mv_idx && !fpr_conflict; ++k) {
                if (drop_out[k]) continue;
                const RtlExpr& mid = insns[k].pattern;
                if (mid.ContainsReg(p_fpr_expr.RegNo())) {
                  fpr_conflict = true;
                  break;
                }
                for (int w = 0; w < fpr_nw; ++w) {
                  if (InsnWritesOrClobbersRegOrEffHr(mid, reg_renumber, gp64, fp64,
                                                     p_fpr_expr.RegNo(), fpr_hr + w)) {
                    fpr_conflict = true;
                    break;
                  }
                }
                if (!fpr_conflict) {
                  mid.Visit([&](const RtlExpr& n) {
                    if (n.op == RtlOp::kReg && !n.IsArgPointerReg()) {
                      const int nhr = EffectiveHardReg(n.RegNo(), reg_renumber);
                      if (nhr >= 0) {
                        const int nnw = std::max(1, MipsHardRegNregs(nhr, n.mode, gp64, fp64));
                        if (nhr < fpr_hr + fpr_nw && fpr_hr < nhr + nnw) {
                          fpr_conflict = true;
                        }
                      }
                    }
                  });
                }
              }
              const bool dead_after =
                  (r_gpr >= kFirstPseudoRegister) ||
                  IsHardRegRangeDeadAfterInsn(all_parsed_blocks, rpo_blocks, b, insns, mv_idx,
                                              &drop_out, gpr_hr, gpr_nw, reg_renumber, gp64, fp64,
                                              /*check_implicit_return_regs=*/false);
              if (!fpr_conflict && dead_after) {
                def_dst.children[0] = p_fpr_expr;
                if (def_insn.pattern.children[1].ContainsReg(r_gpr)) {
                  def_insn.reg_notes.erase(
                      std::remove_if(def_insn.reg_notes.begin(), def_insn.reg_notes.end(),
                                     [&](const RtlRegNote& n) {
                                       return n.kind == RtlMachineMode::kRegUnused &&
                                              n.datum.op == RtlOp::kReg &&
                                              !n.datum.IsArgPointerReg() &&
                                              n.datum.RegNo() == r_gpr;
                                     }),
                      def_insn.reg_notes.end());
                } else {
                  RemoveDeadOrUnusedNotesForReg(&def_insn.reg_notes, r_gpr);
                }
                drop_out[mv_idx] = true;
                if (reversed_reload_regs != nullptr) {
                  for (int w = 0; w < gpr_nw; ++w) reversed_reload_regs->insert(gpr_hr + w);
                }
                if (proven_spill_regs != nullptr &&
                    !def_insn.pattern.children[1].ContainsReg(r_gpr)) {
                  for (int w = 0; w < gpr_nw; ++w) proven_spill_regs->insert(gpr_hr + w);
                }
                if (folded_scratch_pseudos != nullptr && r_gpr >= kFirstPseudoRegister) {
                  folded_scratch_pseudos->insert(r_gpr);
                }
                if (target_note_pseudos != nullptr && p_fpr_expr.IsPseudoReg()) {
                  target_note_pseudos->insert(p_fpr_expr.RegNo());
                }
              }
              break;
            }
          }
        }
        bool stop = IsCallPattern(mv_insn.pattern) ||
                    IsControlFlowBoundaryPattern(mv_insn.pattern) ||
                    mv_insn.pattern.ContainsReg(r_gpr);
        for (int w = 0; w < gpr_nw && !stop; ++w) {
          if (InsnWritesOrClobbersRegOrEffHr(mv_insn.pattern, reg_renumber, gp64, fp64, r_gpr,
                                             gpr_hr + w)) {
            stop = true;
          }
        }
        if (stop) {
          break;
        }
      }
    }
    std::vector<RtlPatternAndNotes> compact;
    compact.reserve(insns.size());
    for (size_t i = 0; i < insns.size(); ++i) {
      if (!drop_out[i]) compact.push_back(std::move(insns[i]));
    }
    insns = std::move(compact);
  }
}

void ReverseFprConstraintReloads(const std::vector<RtlBasicBlock>& rpo_blocks, int opt_level,
                                 bool gp64, bool fp64, bool frame_pointer_needed,
                                 const absl::flat_hash_map<int, int>& reg_renumber,
                                 const absl::flat_hash_map<int, PseudoUseSummary>& summaries,
                                 std::vector<std::vector<RtlPatternAndNotes>>* all_parsed_blocks,
                                 absl::flat_hash_set<int>* reversed_reload_regs,
                                 absl::flat_hash_set<int>* proven_spill_regs,
                                 absl::flat_hash_set<int>* folded_scratch_pseudos,
                                 absl::flat_hash_set<int>* target_note_pseudos,
                                 absl::flat_hash_set<int>* combine_priority_dead_regs) {
  for (size_t b = 0; b < all_parsed_blocks->size(); ++b) {
    std::vector<RtlPatternAndNotes>& insns = (*all_parsed_blocks)[b];
    if (insns.size() < 2) {
      continue;
    }
    FoldFprInputConstraintReloadsInBlock(all_parsed_blocks, rpo_blocks, b, opt_level, gp64, fp64,
                                         frame_pointer_needed, reg_renumber, summaries,
                                         reversed_reload_regs, proven_spill_regs,
                                         folded_scratch_pseudos, target_note_pseudos);
    FoldFprOutputConstraintReloadsInBlock(
        *all_parsed_blocks, rpo_blocks, b, opt_level, gp64, fp64, frame_pointer_needed,
        reg_renumber, summaries, &insns, reversed_reload_regs, proven_spill_regs,
        folded_scratch_pseudos, target_note_pseudos, combine_priority_dead_regs);
    ReverseFprDeadCopyInheritanceInBlock(reg_renumber, gp64, fp64, &insns);
    FoldFprToGprSubregReloadsInBlock(
        *all_parsed_blocks, rpo_blocks, b, opt_level, gp64, fp64, reg_renumber, summaries, &insns,
        reversed_reload_regs, proven_spill_regs, folded_scratch_pseudos, target_note_pseudos);
  }
}

void ReverseRegisterConstraintReloadsAcrossCfg(
    const std::vector<RtlBasicBlock>& rpo_blocks, int opt_level, bool gp64, bool fp64,
    bool frame_pointer_needed, absl::flat_hash_map<int, int>* reg_renumber_ptr,
    std::vector<std::vector<RtlPatternAndNotes>>* all_parsed_blocks,
    absl::flat_hash_set<int>* reversed_reload_regs, absl::flat_hash_set<int>* proven_spill_regs,
    absl::flat_hash_set<int>* folded_scratch_pseudos, absl::flat_hash_set<int>* target_note_pseudos,
    absl::flat_hash_set<int>* combine_priority_dead_regs) {
  absl::flat_hash_map<int, PseudoUseSummary> summaries =
      BuildPseudoUseSummaries(*all_parsed_blocks);
  ReverseMdAndDiZeroConstraintReloads(
      rpo_blocks, opt_level, gp64, fp64, reg_renumber_ptr, all_parsed_blocks, &summaries,
      reversed_reload_regs, proven_spill_regs, folded_scratch_pseudos, target_note_pseudos);
  ReverseFprConstraintReloads(rpo_blocks, opt_level, gp64, fp64, frame_pointer_needed,
                              *reg_renumber_ptr, summaries, all_parsed_blocks, reversed_reload_regs,
                              proven_spill_regs, folded_scratch_pseudos, target_note_pseudos,
                              combine_priority_dead_regs);
}

// Mirrors `reload1.c:2204-2240` (`order_regs_for_reload`): detects prologue-saved
// callee-saved FPRs (`52..63`) that are never read before local definition in any
// block, have zero non-`const_double` defs across the function, and carry >= 2
// note-less `const_double` rematerialization loads.
void CollectRematerializedCalleeSavedFpSpillRegs(
    const RtlControlFlowGraph& cfg, const MipsReloadFrameLayout& layout,
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks,
    absl::btree_set<int>* effective_fp_spill_regs) {
  const int span_w = layout.fp64 ? 1 : 2;
  for (int fpr : cfg.sideband.saved_fpr_regnos) {
    if (fpr < 52 || fpr >= 64 || (!layout.fp64 && (fpr % 2) != 0) ||
        effective_fp_spill_regs->contains(fpr)) {
      continue;
    }
    int cd_defs = 0;
    int max_nw = 1;
    bool valid = true;
    for (size_t b = 0; b < all_parsed_blocks.size() && valid; ++b) {
      bool defined_in_b = false;
      for (const RtlPatternAndNotes& insn : all_parsed_blocks[b]) {
        const RtlExpr& pat = insn.pattern;
        bool is_cd_def = false;
        if (insn.reg_notes.empty() && pat.op == RtlOp::kSet && pat.children.size() == 2) {
          const RtlExpr& dst = pat.children[0];
          const RtlExpr& src = pat.children[1];
          if (dst.op == RtlOp::kReg && !dst.IsArgPointerReg() && !dst.flags.Any() &&
              EffectiveHardReg(dst.RegNo(), cfg.sideband.reg_renumber) == fpr &&
              src.op == RtlOp::kConstDouble && dst.mode == src.mode &&
              (dst.mode == RtlMachineMode::kSF || dst.mode == RtlMachineMode::kDF)) {
            is_cd_def = true;
            ++cd_defs;
            defined_in_b = true;
            max_nw = std::max(max_nw, MipsHardRegNregs(fpr, dst.mode, layout.gp64, layout.fp64));
          }
        }
        if (is_cd_def) continue;
        bool writes_fpr = false;
        for (int w = 0; w < span_w && fpr + w < 64; ++w) {
          if (InsnWritesOrClobbersRegOrEffHr(pat, cfg.sideband.reg_renumber, layout.gp64,
                                             layout.fp64, fpr + w, fpr + w)) {
            writes_fpr = true;
            break;
          }
        }
        bool mentions_fpr = false;
        pat.Visit([&](const RtlExpr& n) {
          if (n.op == RtlOp::kReg && !n.IsArgPointerReg()) {
            const int eh = EffectiveHardReg(n.RegNo(), cfg.sideband.reg_renumber);
            if (eh >= fpr && eh < fpr + span_w) mentions_fpr = true;
          }
        });
        if (writes_fpr || (mentions_fpr && !defined_in_b)) {
          valid = false;
          break;
        }
      }
    }
    if (valid && cd_defs >= 2) {
      for (int w = 0; w < max_nw && fpr + w < 64; ++w) {
        effective_fp_spill_regs->insert(fpr + w);
      }
    }
  }
}

struct ConstDoubleValKey {
  RtlMachineMode mode = RtlMachineMode::kNone;
  int64_t int_val = 0;
  int64_t int_val_high = 0;
  std::vector<int64_t> extra_ints;

  bool operator<(const ConstDoubleValKey& other) const {
    return std::tie(mode, int_val, int_val_high, extra_ints) <
           std::tie(other.mode, other.int_val, other.int_val_high, other.extra_ints);
  }
  bool operator==(const ConstDoubleValKey& other) const {
    return std::tie(mode, int_val, int_val_high, extra_ints) ==
           std::tie(other.mode, other.int_val, other.int_val_high, other.extra_ints);
  }
};

// Computes exact RPO dominators (`dom[b][d] == 1` iff block `d` dominates `b`).
void ComputeCfgDominators(size_t nb, const std::vector<absl::btree_set<size_t>>& cfg_preds,
                          const std::vector<RtlBasicBlock>& rpo_blocks,
                          std::vector<std::vector<uint8_t>>* dom_out) {
  dom_out->assign(nb, std::vector<uint8_t>(nb, 0));
  if (nb == 0) {
    return;
  }
  std::vector<uint8_t> from_entry(nb, 0);
  from_entry[0] = 1;
  std::vector<size_t> work = {0};
  while (!work.empty()) {
    const size_t cur = work.back();
    work.pop_back();
    for (size_t succ : rpo_blocks[cur].successors) {
      if (succ < nb && from_entry[succ] == 0) {
        from_entry[succ] = 1;
        work.push_back(succ);
      }
    }
    for (size_t succ : rpo_blocks[cur].addr_vec_targets) {
      if (succ < nb && from_entry[succ] == 0) {
        from_entry[succ] = 1;
        work.push_back(succ);
      }
    }
  }
  (*dom_out)[0][0] = 1;
  for (size_t b = 1; b < nb; ++b) {
    if (from_entry[b] != 0) {
      (*dom_out)[b].assign(nb, 1);
    } else {
      (*dom_out)[b][b] = 1;
    }
  }
  bool changed = true;
  while (changed) {
    changed = false;
    for (size_t b = 1; b < nb; ++b) {
      if (from_entry[b] == 0) {
        continue;
      }
      std::vector<uint8_t> next_dom(nb, 1);
      bool has_reachable_pred = false;
      for (size_t p : cfg_preds[b]) {
        if (p >= nb || from_entry[p] == 0) {
          continue;
        }
        has_reachable_pred = true;
        for (size_t d = 0; d < nb; ++d) {
          next_dom[d] &= (*dom_out)[p][d];
        }
      }
      if (!has_reachable_pred) {
        next_dom.assign(nb, 0);
      }
      next_dom[b] = 1;
      if (next_dom != (*dom_out)[b]) {
        (*dom_out)[b] = std::move(next_dom);
        changed = true;
      }
    }
  }
}

// Mirrors `flow.c:2504-2555` (`mark_used_regs`): returns true iff reload site
// `(b, reload_idx)` can reach an orphan `REG_DEAD` consumer at
// `(ob, max_consumer_idx)` without passing through a redefinition at `def_b`:
//  - either in the same block before the death consumer
//    (`ob == b && reload_idx < max_consumer_idx`),
//  - or along a non-empty `def_b`-avoiding path `b -> succ -> ... -> ob`.
bool CanReachOrphanWithoutRedef(size_t b, size_t reload_idx, size_t ob, size_t max_consumer_idx,
                                size_t def_b, const std::vector<RtlBasicBlock>& rpo_blocks) {
  if (ob == b && reload_idx < max_consumer_idx) {
    return true;
  }
  const size_t nb = rpo_blocks.size();
  if (b >= nb || ob >= nb) {
    return false;
  }
  std::vector<uint8_t> visited(nb, 0);
  std::vector<size_t> work;
  auto enqueue = [&](size_t succ) {
    if (succ < nb && succ != def_b && visited[succ] == 0) {
      visited[succ] = 1;
      work.push_back(succ);
    }
  };
  for (size_t succ : rpo_blocks[b].successors) {
    enqueue(succ);
  }
  for (size_t succ : rpo_blocks[b].addr_vec_targets) {
    enqueue(succ);
  }
  while (!work.empty()) {
    const size_t cur = work.back();
    work.pop_back();
    if (cur == ob) {
      return true;
    }
    for (size_t succ : rpo_blocks[cur].successors) {
      enqueue(succ);
    }
    for (size_t succ : rpo_blocks[cur].addr_vec_targets) {
      enqueue(succ);
    }
  }
  return false;
}

struct ConstDoubleReloadMatch {
  int r_fpr = -1;
  int fpr_hr = -1;
  RtlMachineMode mode = RtlMachineMode::kNone;
  ConstDoubleValKey val_key;
  std::vector<size_t> consumers;
  bool last_overwritten = false;
};

// Matches a foldable `(set (reg:SF/DF spill_fpr) (const_double:SF/DF ...))`
// reload at `insns[i]` and collects its closed FP-only consumer chain.
std::optional<ConstDoubleReloadMatch> MatchFoldableConstDoubleReload(
    const MipsReloadFrameLayout& layout, const absl::btree_set<int>& effective_fp_spill_regs,
    const absl::flat_hash_map<int, PseudoUseSummary>& summaries,
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks,
    const RtlControlFlowGraph& out, size_t b, size_t i, const std::vector<bool>* drop,
    int probe_pseudo) {
  const auto& insns = all_parsed_blocks[b];
  if (i + 1 >= insns.size() || (drop != nullptr && (*drop)[i]) || !insns[i].reg_notes.empty()) {
    return std::nullopt;
  }
  const RtlExpr& pat = insns[i].pattern;
  if (pat.op != RtlOp::kSet || pat.children.size() != 2) {
    return std::nullopt;
  }
  const RtlExpr& dst = pat.children[0];
  const RtlExpr& src = pat.children[1];
  if (dst.op != RtlOp::kReg || dst.IsArgPointerReg() || dst.flags.Any() ||
      src.op != RtlOp::kConstDouble ||
      (dst.mode != RtlMachineMode::kSF && dst.mode != RtlMachineMode::kDF) ||
      src.mode != dst.mode) {
    return std::nullopt;
  }
  const int r_fpr = dst.RegNo();
  const int fpr_hr = EffectiveHardReg(r_fpr, out.sideband.reg_renumber);
  if (fpr_hr < 32 || fpr_hr >= 64 || !effective_fp_spill_regs.contains(fpr_hr)) {
    return std::nullopt;
  }
  const bool is_scratch_pseudo =
      !dst.IsHardReg() &&
      IsSingleBlockScratchPseudo(r_fpr, b, out.sideband.reg_renumber, summaries) &&
      summaries.contains(r_fpr) && summaries.at(r_fpr).use_count >= 1;
  if (!dst.IsHardReg() && !is_scratch_pseudo) {
    return std::nullopt;
  }
  const int nw = std::max(1, MipsHardRegNregs(fpr_hr, dst.mode, layout.gp64, layout.fp64));
  ConstDoubleReloadMatch match;
  match.r_fpr = r_fpr;
  match.fpr_hr = fpr_hr;
  match.mode = dst.mode;
  match.val_key = ConstDoubleValKey{
      .mode = dst.mode,
      .int_val = src.int_val,
      .int_val_high = src.int_val_high,
      .extra_ints = src.extra_ints,
  };
  int pseudo_reads_covered = 0;
  bool closed = false;
  for (size_t op_idx = i + 1; op_idx < insns.size(); ++op_idx) {
    if (drop != nullptr && (*drop)[op_idx]) {
      continue;
    }
    const RtlPatternAndNotes& op_insn = insns[op_idx];
    if (op_insn.pattern.op == RtlOp::kSet && op_insn.pattern.children.size() == 2 &&
        IsFprOnlyRhsExpr(op_insn.pattern.children[1]) &&
        op_insn.pattern.children[1].ContainsReg(r_fpr)) {
      int rhs_hits = 0;
      op_insn.pattern.children[1].Visit([&](const RtlExpr& node) {
        if (node.op == RtlOp::kReg && !node.IsArgPointerReg() && node.RegNo() == r_fpr) {
          ++rhs_hits;
        }
      });
      const bool overwritten_by_op = op_insn.pattern.children[0].op == RtlOp::kReg &&
                                     !op_insn.pattern.children[0].IsArgPointerReg() &&
                                     EffectiveHardReg(op_insn.pattern.children[0].RegNo(),
                                                      out.sideband.reg_renumber) == fpr_hr &&
                                     op_insn.pattern.children[0].mode == dst.mode;
      match.consumers.push_back(op_idx);
      pseudo_reads_covered += rhs_hits;
      if (overwritten_by_op) {
        match.last_overwritten = true;
        closed = true;
        break;
      }
      if (r_fpr < kFirstPseudoRegister) {
        if (IsHardRegRangeDeadAfterInsn(all_parsed_blocks, out.rpo_blocks, b, insns, op_idx, drop,
                                        fpr_hr, nw, out.sideband.reg_renumber, layout.gp64,
                                        layout.fp64, /*check_implicit_return_regs=*/false)) {
          closed = true;
          break;
        }
      } else if (pseudo_reads_covered >= summaries.at(r_fpr).use_count) {
        closed = true;
        break;
      }
      continue;
    }
    bool inter_conflict = IsCallPattern(op_insn.pattern) ||
                          IsControlFlowBoundaryPattern(op_insn.pattern) ||
                          op_insn.pattern.ContainsReg(r_fpr);
    for (int w = 0; w < nw && !inter_conflict; ++w) {
      if (InsnWritesOrClobbersRegOrEffHr(op_insn.pattern, out.sideband.reg_renumber, layout.gp64,
                                         layout.fp64, r_fpr, fpr_hr + w)) {
        inter_conflict = true;
      }
    }
    if (inter_conflict) {
      break;
    }
  }
  if (!closed || match.consumers.empty()) {
    return std::nullopt;
  }
  for (size_t c_idx : match.consumers) {
    RtlExpr probe = insns[c_idx].pattern.children[1];
    if (!ReplaceRegInExpr(&probe, r_fpr, dst.mode, RtlExpr::MakeReg(dst.mode, probe_pseudo))) {
      return std::nullopt;
    }
  }
  return match;
}

// Mirrors `reload1.c:541-595, 1917-1929` and `flow.c:2504-2555`: pre-scans
// foldable `const_double` reloads across all blocks to map each
// `(ConstDoubleValKey, orphan_pseudo)` to `{block -> max_consumer_idx}` where
// consumers retain an orphaned unallocated `REG_DEAD (reg:SF/DF orphan_pseudo)`
// note.
absl::btree_map<ConstDoubleValKey, absl::btree_map<int, absl::btree_map<size_t, size_t>>>
CollectConstDoubleOrphanBlocks(
    const MipsReloadFrameLayout& layout, const absl::btree_set<int>& effective_fp_spill_regs,
    const absl::flat_hash_map<int, PseudoUseSummary>& summaries,
    const absl::btree_set<int>& pattern_pseudos,
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks,
    const RtlControlFlowGraph& out, int probe_pseudo) {
  absl::btree_map<ConstDoubleValKey, absl::btree_map<int, absl::btree_map<size_t, size_t>>> result;
  for (size_t b = 0; b < all_parsed_blocks.size(); ++b) {
    const auto& insns = all_parsed_blocks[b];
    if (insns.size() < 2) {
      continue;
    }
    for (size_t i = 0; i + 1 < insns.size(); ++i) {
      const std::optional<ConstDoubleReloadMatch> match = MatchFoldableConstDoubleReload(
          layout, effective_fp_spill_regs, summaries, all_parsed_blocks, out, b, i,
          /*drop=*/nullptr, probe_pseudo);
      if (!match.has_value()) {
        continue;
      }
      for (size_t c_idx : match->consumers) {
        for (const RtlRegNote& note : insns[c_idx].reg_notes) {
          if (note.kind == RtlMachineMode::kRegDead && note.datum.IsPseudoReg() &&
              note.datum.mode == match->mode) {
            const int np = note.datum.RegNo();
            if (!pattern_pseudos.contains(np)) {
              const auto ren_it = out.sideband.reg_renumber.find(np);
              if (ren_it == out.sideband.reg_renumber.end() || ren_it->second < 0) {
                auto& blk_map = result[match->val_key][np];
                auto [it, inserted] = blk_map.emplace(b, c_idx);
                if (!inserted) {
                  it->second = std::max(it->second, c_idx);
                }
              }
            }
          }
        }
      }
    }
  }
  return result;
}

// Mirrors `reload1.c:517, 569, 2769-2782, 6583`: when a `REG_EQUIV`
// `const_double:SF/DF` pseudo is unallocated (`reg_renumber[p] = -1`), `reload`
// deletes its defining insn and rematerializes `(set (reg:SF/DF spill_fpr)
// (const_double:SF/DF ...))` into a `proven_spill_regs` FPR before each FP-only
// consumer. Reconstruct the spilled `REG_EQUIV` pseudo (placed in the enclosing
// natural loop preheader when `b` belongs to a reducible loop with a unique
// preheader, or at a dominating block matching a downstream orphan `REG_DEAD`
// per `flow.c:2504-2555`, else before the first consumer) so `spill_fpr`
// carries no spurious unspilled pseudos into `kReload`.
void FoldSpilledConstDoubleReloads(int opt_level, const MipsReloadFrameLayout& layout,
                                   const absl::flat_hash_set<int>& proven_spill_regs,
                                   int* max_existing_regno, RtlControlFlowGraph* out,
                                   std::vector<std::vector<RtlPatternAndNotes>>* all_parsed_blocks,
                                   absl::flat_hash_set<int>* folded_scratch_pseudos,
                                   absl::flat_hash_set<int>* target_note_pseudos) {
  if (opt_level <= 0 || all_parsed_blocks == nullptr) {
    return;
  }
  absl::btree_set<int> effective_fp_spill_regs;
  for (int r : proven_spill_regs) {
    if (r >= 32 && r < 64) {
      effective_fp_spill_regs.insert(r);
    }
  }
  CollectRematerializedCalleeSavedFpSpillRegs(*out, layout, *all_parsed_blocks,
                                              &effective_fp_spill_regs);
  if (effective_fp_spill_regs.empty()) {
    return;
  }
  const absl::flat_hash_map<int, PseudoUseSummary> summaries =
      BuildPseudoUseSummaries(*all_parsed_blocks);
  int max_reg = std::max(kFirstPseudoRegister - 1, out->sideband.max_regno - 1);
  if (max_existing_regno != nullptr) {
    max_reg = std::max(max_reg, *max_existing_regno);
  }
  for (const auto& [r, _] : out->sideband.reg_renumber) {
    max_reg = std::max(max_reg, r);
  }
  absl::btree_set<int> pattern_pseudos;
  for (const auto& blk_insns : *all_parsed_blocks) {
    for (const RtlPatternAndNotes& insn : blk_insns) {
      insn.pattern.Visit([&](const RtlExpr& node) {
        if (node.IsPseudoReg()) {
          max_reg = std::max(max_reg, node.RegNo());
          pattern_pseudos.insert(node.RegNo());
        }
      });
    }
  }

  const size_t nb = out->rpo_blocks.size();
  std::vector<absl::btree_set<size_t>> cfg_preds(nb);
  for (size_t u = 0; u < nb; ++u) {
    for (size_t succ : out->rpo_blocks[u].successors) {
      if (succ < nb) cfg_preds[succ].insert(u);
    }
    for (size_t succ : out->rpo_blocks[u].addr_vec_targets) {
      if (succ < nb) cfg_preds[succ].insert(u);
    }
  }
  std::vector<std::vector<uint8_t>> dom;
  ComputeCfgDominators(nb, cfg_preds, out->rpo_blocks, &dom);
  const auto orphan_blocks_by_key =
      CollectConstDoubleOrphanBlocks(layout, effective_fp_spill_regs, summaries, pattern_pseudos,
                                     *all_parsed_blocks, *out, max_reg + 1);
  absl::btree_map<int, size_t> claimed_orphan_def_block;
  absl::btree_map<int, ConstDoubleValKey> claimed_orphan_val_key;
  absl::btree_map<ConstDoubleValKey, std::vector<int>> claimed_cross_block_orphans;

  auto find_loop_preheader = [&](size_t b) -> std::optional<size_t> {
    if (b >= nb) return std::nullopt;
    for (size_t rev_h = b + 1; rev_h > 0; --rev_h) {
      const size_t h = rev_h - 1;
      absl::btree_set<size_t> body = {h};
      std::vector<size_t> work;
      for (size_t p : cfg_preds[h]) {
        if (p >= h && body.insert(p).second) work.push_back(p);
      }
      if (work.empty() && !cfg_preds[h].contains(h)) continue;
      bool reducible = true;
      for (size_t wi = 0; wi < work.size() && reducible; ++wi) {
        for (size_t p : cfg_preds[work[wi]]) {
          if (p < h) {
            reducible = false;
            break;
          }
          if (body.insert(p).second) work.push_back(p);
        }
      }
      if (!reducible || !body.contains(b)) continue;
      std::optional<size_t> pre_b;
      bool unique_pre = true;
      for (size_t p : cfg_preds[h]) {
        if (body.contains(p)) continue;
        if (pre_b.has_value()) {
          unique_pre = false;
          break;
        }
        pre_b = p;
      }
      if (!unique_pre || !pre_b.has_value() || !out->rpo_blocks[*pre_b].addr_vec_targets.empty()) {
        continue;
      }
      const auto& pre_insns = (*all_parsed_blocks)[*pre_b];
      if (out->rpo_blocks[*pre_b].successors.size() == 1) {
        if (!pre_insns.empty() && IsControlFlowBoundaryPattern(pre_insns.back().pattern)) continue;
        return pre_b;
      }
      if (!pre_insns.empty() && IsConditionalJumpPattern(pre_insns.back().pattern)) return pre_b;
    }
    return std::nullopt;
  };

  absl::btree_map<std::pair<size_t, ConstDoubleValKey>, int> key_to_pseudo;
  absl::btree_map<int, absl::btree_set<size_t>> folded_cd_blocks;
  absl::btree_set<int> folded_cd_orphan_pseudos;
  std::vector<std::pair<size_t, RtlPatternAndNotes>> preheader_inserts;

  for (size_t b = 0; b < all_parsed_blocks->size(); ++b) {
    auto& insns = (*all_parsed_blocks)[b];
    if (insns.size() < 2) {
      continue;
    }
    const std::optional<size_t> preheader_b = find_loop_preheader(b);
    const size_t def_block = preheader_b.has_value() ? *preheader_b : b;
    std::vector<bool> drop(insns.size(), false);
    std::vector<std::pair<size_t, RtlPatternAndNotes>> local_inserts;

    for (size_t i = 0; i + 1 < insns.size(); ++i) {
      const std::optional<ConstDoubleReloadMatch> match =
          MatchFoldableConstDoubleReload(layout, effective_fp_spill_regs, summaries,
                                         *all_parsed_blocks, *out, b, i, &drop, max_reg + 1);
      if (!match.has_value()) {
        continue;
      }
      const RtlExpr src = insns[i].pattern.children[1];
      const int r_fpr = match->r_fpr;
      const RtlMachineMode dst_mode = match->mode;

      // Per `reload1.c:541-595, 1917-1929` and `flow.c:2504-2555`, when `reload`
      // deletes a spilled `REG_EQUIV (const_double ...)` def and rematerializes
      // it into a spill FPR before each consumer, the final consumer along a
      // path retains an orphaned unallocated `REG_DEAD (reg:SF/DF p)` note
      // (while dominating earlier consumers carry no `REG_DEAD`). Reclaim `p`
      // at the dominating first reload and reuse it without duplicate defs at
      // dominated consumers.
      int orphan_pseudo = -1;
      for (size_t c_idx : match->consumers) {
        for (const RtlRegNote& note : insns[c_idx].reg_notes) {
          if (note.kind == RtlMachineMode::kRegDead && note.datum.IsPseudoReg() &&
              note.datum.mode == dst_mode) {
            const int np = note.datum.RegNo();
            if (pattern_pseudos.contains(np)) {
              continue;
            }
            const auto ren_it = out->sideband.reg_renumber.find(np);
            if (ren_it != out->sideband.reg_renumber.end() && ren_it->second >= 0) {
              continue;
            }
            const auto def_it = claimed_orphan_def_block.find(np);
            if (def_it == claimed_orphan_def_block.end() ||
                (def_it->second < nb && b < nb && dom[b][def_it->second] != 0 &&
                 claimed_orphan_val_key.at(np) == match->val_key)) {
              orphan_pseudo = np;
              break;
            }
          }
        }
        if (orphan_pseudo >= 0) {
          break;
        }
      }

      int p = -1;
      bool need_def_insert = true;
      if (orphan_pseudo >= 0) {
        p = orphan_pseudo;
        if (claimed_orphan_def_block.contains(p)) {
          need_def_insert = false;
        } else {
          claimed_orphan_def_block[p] = def_block;
          claimed_orphan_val_key[p] = match->val_key;
        }
      } else {
        if (const auto cross_it = claimed_cross_block_orphans.find(match->val_key);
            cross_it != claimed_cross_block_orphans.end()) {
          const auto ob_key_it = orphan_blocks_by_key.find(match->val_key);
          for (int cand_p : cross_it->second) {
            const size_t cand_def_b = claimed_orphan_def_block.at(cand_p);
            if (cand_def_b >= nb || b >= nb || dom[b][cand_def_b] == 0) {
              continue;
            }
            bool reaches_orphan = false;
            if (ob_key_it != orphan_blocks_by_key.end()) {
              if (const auto ob_p_it = ob_key_it->second.find(cand_p);
                  ob_p_it != ob_key_it->second.end()) {
                for (const auto& [ob, max_c] : ob_p_it->second) {
                  if (CanReachOrphanWithoutRedef(b, i, ob, max_c, cand_def_b, out->rpo_blocks)) {
                    reaches_orphan = true;
                    break;
                  }
                }
              }
            }
            if (reaches_orphan) {
              p = cand_p;
              need_def_insert = false;
              break;
            }
          }
        }
        if (p < 0) {
          if (const auto ob_key_it = orphan_blocks_by_key.find(match->val_key);
              ob_key_it != orphan_blocks_by_key.end() && def_block < nb) {
            int same_block_cand = -1;
            int remote_cand = -1;
            for (const auto& [cand_p, orphan_blk_map] : ob_key_it->second) {
              if (claimed_orphan_def_block.contains(cand_p) || orphan_blk_map.empty()) {
                continue;
              }
              bool all_valid_dom = true;
              bool reaches_any = false;
              bool has_same_block_later = false;
              for (const auto& [ob, max_c] : orphan_blk_map) {
                if (ob >= nb || dom[ob][def_block] == 0) {
                  all_valid_dom = false;
                  break;
                }
                if (ob == def_block && !(ob == b && max_c > i)) {
                  all_valid_dom = false;
                  break;
                }
                if (ob == b && max_c > i) {
                  has_same_block_later = true;
                }
                if (CanReachOrphanWithoutRedef(b, i, ob, max_c, def_block, out->rpo_blocks)) {
                  reaches_any = true;
                }
              }
              if (!all_valid_dom || !reaches_any) {
                continue;
              }
              if (has_same_block_later) {
                if (same_block_cand < 0) {
                  same_block_cand = cand_p;
                }
              } else if (remote_cand < 0) {
                remote_cand = cand_p;
              }
            }
            const int chosen = (same_block_cand >= 0) ? same_block_cand : remote_cand;
            if (chosen >= 0) {
              p = chosen;
              claimed_orphan_def_block[p] = def_block;
              claimed_orphan_val_key[p] = match->val_key;
              claimed_cross_block_orphans[match->val_key].push_back(p);
              need_def_insert = true;
            }
          }
        }
        if (p < 0) {
          const auto cd_key = std::make_pair(def_block, match->val_key);
          const auto it = key_to_pseudo.find(cd_key);
          if (it != key_to_pseudo.end()) {
            p = it->second;
            need_def_insert = false;
          } else {
            // Mirrors `reload1.c:541-595, 1917-1929` and `cse.c`: when no
            // orphan `REG_DEAD` exists in `.09.greg` (e.g. post-Stage-0 binary
            // lifting), unify dominated non-loop rematerializations of the same
            // `const_double` value into the dominating block's cross-block
            // `REG_EQUIV` pseudo so `reg_basic_block[p] == REG_BLOCK_GLOBAL`
            // (`local-alloc.c:472, 2092-2093`).
            if (!preheader_b.has_value() && b < nb) {
              for (const auto& [existing_key, existing_p] : key_to_pseudo) {
                if (existing_key.second == match->val_key && existing_key.first < nb &&
                    dom[b][existing_key.first] != 0) {
                  p = existing_p;
                  need_def_insert = false;
                  break;
                }
              }
            }
            if (p < 0) {
              p = ++max_reg;
              key_to_pseudo.emplace(cd_key, p);
            }
          }
        }
      }
      if (need_def_insert) {
        RtlPatternAndNotes def_pn;
        def_pn.pattern = RtlExpr::MakeSet(RtlExpr::MakeReg(dst_mode, p), src);
        def_pn.reg_notes.push_back(RtlRegNote{
            .kind = RtlMachineMode::kRegEquiv,
            .list_op = RtlOp::kExprList,
            .datum = src,
        });
        if (preheader_b.has_value()) {
          preheader_inserts.emplace_back(*preheader_b, std::move(def_pn));
        } else {
          local_inserts.emplace_back(i, std::move(def_pn));
        }
      }
      const RtlExpr p_expr = RtlExpr::MakeReg(dst_mode, p);
      for (size_t ci = 0; ci < match->consumers.size(); ++ci) {
        RtlPatternAndNotes& op_insn = insns[match->consumers[ci]];
        ReplaceRegInExpr(&op_insn.pattern.children[1], r_fpr, dst_mode, p_expr);
        const bool is_last = (ci + 1 == match->consumers.size());
        if (!is_last || !match->last_overwritten) {
          RemoveDeadOrUnusedNotesForReg(&op_insn.reg_notes, r_fpr);
        }
      }
      drop[i] = true;
      folded_cd_blocks[p].insert(b);
      if (need_def_insert) {
        folded_cd_blocks[p].insert(def_block);
      }
      if (orphan_pseudo >= 0 || claimed_orphan_def_block.contains(p)) {
        folded_cd_orphan_pseudos.insert(p);
      }
      if (r_fpr >= kFirstPseudoRegister) {
        out->sideband.reg_renumber.erase(r_fpr);
        if (folded_scratch_pseudos != nullptr) {
          folded_scratch_pseudos->insert(r_fpr);
        }
      }
    }

    if (!local_inserts.empty() || std::any_of(drop.begin(), drop.end(), [](bool d) { return d; })) {
      std::vector<RtlPatternAndNotes> rebuilt;
      rebuilt.reserve(insns.size() + local_inserts.size());
      size_t li = 0;
      for (size_t i = 0; i < insns.size(); ++i) {
        while (li < local_inserts.size() && local_inserts[li].first == i) {
          rebuilt.push_back(std::move(local_inserts[li].second));
          ++li;
        }
        if (!drop[i]) {
          rebuilt.push_back(std::move(insns[i]));
        }
      }
      insns = std::move(rebuilt);
    }
  }

  for (auto& [pre_b, def_pn] : preheader_inserts) {
    auto& pre_insns = (*all_parsed_blocks)[pre_b];
    size_t ins_pos = pre_insns.size();
    while (ins_pos > 0 && (IsConditionalJumpPattern(pre_insns[ins_pos - 1].pattern) ||
                           pre_insns[ins_pos - 1].pattern.op == RtlOp::kNote)) {
      --ins_pos;
    }
    pre_insns.insert(pre_insns.begin() + static_cast<ptrdiff_t>(ins_pos), std::move(def_pn));
  }
  // Mirrors `reload1.c:569, 3948` and `local-alloc.c:472, 2092-2093`:
  // `reload` preserves `REG_DEAD (reg:SF/DF p)` verbatim on unallocated
  // `REG_EQUIV (const_double)` pseudos, while `local-alloc` (`find_free_reg`)
  // requires every single-block pseudo (`reg_basic_block[p] >= 0`) to carry a
  // `REG_DEAD` note. Register `p` in `target_note_pseudos` when either an
  // orphan `REG_DEAD` existed in `.09.greg` or `p` is single-block; cross-block
  // non-orphan pseudos (`reg_basic_block[p] == REG_BLOCK_GLOBAL`) skip
  // `block_alloc` and keep note-less consumers across `reload` and `sched1`
  // (`sched.c:3545-3625`).
  if (target_note_pseudos != nullptr) {
    for (const auto& [fp, blks] : folded_cd_blocks) {
      if (folded_cd_orphan_pseudos.contains(fp) || blks.size() <= 1) {
        target_note_pseudos->insert(fp);
      }
    }
  }
  if (max_existing_regno != nullptr) {
    *max_existing_regno = std::max(*max_existing_regno, max_reg);
  }
  out->sideband.max_regno = std::max(out->sideband.max_regno, max_reg + 1);
}

bool ReplaceRegInEquivConsumerPattern(RtlExpr* pat, int r_rel, RtlMachineMode mode,
                                      const RtlExpr& replacement) {
  auto replace_set = [&](RtlExpr* set_expr) -> bool {
    if (set_expr->op != RtlOp::kSet || set_expr->children.size() != 2) {
      return false;
    }
    const bool rep_rhs = ReplaceRegInExpr(&set_expr->children[1], r_rel, mode, replacement);
    const bool rep_lhs = (set_expr->children[0].op == RtlOp::kMem) &&
                         ReplaceRegInExpr(&set_expr->children[0], r_rel, mode, replacement);
    return rep_rhs || rep_lhs;
  };
  if (pat->op == RtlOp::kSet && pat->children.size() == 2) {
    return replace_set(pat);
  }
  if (pat->op == RtlOp::kParallel) {
    bool changed = false;
    for (RtlExpr& ch : pat->children) {
      if (replace_set(&ch)) {
        changed = true;
      }
    }
    return changed;
  }
  return false;
}

// Mirrors `reload1.c:550-575, 1917-1929`: when an unallocated pseudo
// (`reg_renumber[p] == -1`) has `REG_EQUIV (const_int C)` or `REG_EQUIV (mem
// M)`, `reload()` deletes its defining insn and rematerializes `(set (reg:M
// spill_hr) C/M)` into a reload spill GPR before each register-requiring
// consumer (or inherits `spill_hr` across a `lui`+`ori` RMW pair for an
// unallocated spilled pseudo). Fold those rematerializations back into
// unallocated `REG_EQUIV` (or RMW spilled) pseudos before
// `CleanupReversedReloadRegsExplicitUses` lifts surviving explicit uses of
// `proven_spill_regs`.
// Mirrors `reload1.c:564-595, 1952` (`reload`): when a spilled single-set
// `REG_EQUIV (mem ...)` pseudo has its store deleted as `reg_equiv_init` and
// re-emitted immediately after its defining insn via an output reload (using a
// dummy reload hard register with no `REG_DEAD` note on the store), lift the
// `(def, store)` pair back onto a fresh unallocated pseudo so the literal hard
// register does not leak into `global.c:695-775` `hard_regs_live`.
void LiftSpilledRegEquivOutputReloads(
    int opt_level, const MipsReloadFrameLayout& layout, int* max_reg, RtlControlFlowGraph* out,
    std::vector<std::vector<RtlPatternAndNotes>>* all_parsed_blocks) {
  if (opt_level <= 0 || max_reg == nullptr || out == nullptr || all_parsed_blocks == nullptr) {
    return;
  }
  for (size_t b = 0; b < all_parsed_blocks->size(); ++b) {
    auto& insns = (*all_parsed_blocks)[b];
    if (insns.size() < 2) {
      continue;
    }
    const std::vector<bool> no_drop(insns.size(), false);
    for (size_t i = 0; i + 1 < insns.size(); ++i) {
      const RtlExpr& def_pat = insns[i].pattern;
      if (def_pat.op != RtlOp::kSet || def_pat.children.size() != 2) {
        continue;
      }
      const RtlExpr& dst = def_pat.children[0];
      const RtlExpr& src = def_pat.children[1];
      if (!dst.IsHardReg() || dst.IsArgPointerReg() || dst.flags.Any() || src.op == RtlOp::kMem) {
        continue;
      }
      const int hr = dst.RegNo();
      const bool valid_hr = (hr >= 2 && hr <= 25) || (hr >= 32 && hr <= 63);
      if (!valid_hr) {
        continue;
      }
      const RtlExpr* equiv_mem = nullptr;
      for (const RtlRegNote& note : insns[i].reg_notes) {
        if (note.kind == RtlMachineMode::kRegEquiv && note.datum.op == RtlOp::kMem &&
            !note.datum.flags.volatil && note.datum.mode == dst.mode) {
          equiv_mem = &note.datum;
          break;
        }
      }
      if (equiv_mem == nullptr) {
        continue;
      }
      const int nw = std::max(1, MipsHardRegNregs(hr, dst.mode, layout.gp64, layout.fp64));
      bool mem_uses_hr = false;
      for (int w = 0; w < nw; ++w) {
        if (equiv_mem->ContainsReg(hr + w)) {
          mem_uses_hr = true;
          break;
        }
      }
      if (mem_uses_hr) {
        continue;
      }
      const RtlPatternAndNotes& st_insn = insns[i + 1];
      if (!st_insn.reg_notes.empty() || st_insn.pattern.op != RtlOp::kSet ||
          st_insn.pattern.children.size() != 2 || st_insn.pattern.children[1] != dst ||
          st_insn.pattern.children[0] != *equiv_mem) {
        continue;
      }
      if (!IsHardRegRangeDeadAfterInsn(*all_parsed_blocks, out->rpo_blocks, b, insns, i + 1,
                                       &no_drop, hr, nw, out->sideband.reg_renumber, layout.gp64,
                                       layout.fp64, /*check_implicit_return_regs=*/true)) {
        continue;
      }
      const int p_new = ++(*max_reg);
      const RtlExpr p_expr = RtlExpr::MakeReg(dst.mode, p_new);
      insns[i].pattern.children[0] = p_expr;
      insns[i + 1].pattern.children[1] = p_expr;
      insns[i + 1].reg_notes.push_back(RtlRegNote{
          .kind = RtlMachineMode::kRegDead,
          .list_op = RtlOp::kExprList,
          .datum = p_expr,
      });
      ++i;
    }
  }
}

struct RegEquivConsumerScan {
  std::vector<std::pair<size_t, size_t>> consumers;
  bool last_overwritten = false;
  bool closed = false;
  bool invalid_consumer = false;
};

bool ExprWritesAnyNonFrameBaseOfMem(const RtlExpr& opat, const RtlExpr& src,
                                    const absl::flat_hash_map<int, int>& reg_renumber, bool gp64,
                                    bool fp64) {
  if (src.op != RtlOp::kMem || src.children.empty()) {
    return false;
  }
  bool clobbers = false;
  src.children[0].Visit([&](const RtlExpr& n) {
    if (clobbers || n.op != RtlOp::kReg || n.IsArgPointerReg()) {
      return;
    }
    const int r = n.RegNo();
    const int hr = EffectiveHardReg(r, reg_renumber);
    if (hr == kStackPointerRegnum || hr == kFramePointerRegnum) {
      return;
    }
    if (InsnWritesOrClobbersRegOrEffHr(opat, reg_renumber, gp64, fp64, r, hr)) {
      clobbers = true;
    }
  });
  return clobbers;
}

bool RegEquivInsnReadsRel(const RtlExpr& opat, int r_rel) {
  if (opat.op == RtlOp::kSet && opat.children.size() == 2) {
    return opat.children[1].ContainsReg(r_rel) ||
           (opat.children[0].op == RtlOp::kMem && opat.children[0].ContainsReg(r_rel));
  }
  if (opat.op == RtlOp::kParallel) {
    for (const RtlExpr& ch : opat.children) {
      if (ch.op == RtlOp::kSet && ch.children.size() == 2) {
        if (ch.children[1].ContainsReg(r_rel) ||
            (ch.children[0].op == RtlOp::kMem && ch.children[0].ContainsReg(r_rel))) {
          return true;
        }
      } else if (ch.op != RtlOp::kClobber && ch.ContainsReg(r_rel)) {
        return true;
      }
    }
    return false;
  }
  return opat.ContainsReg(r_rel);
}

bool RegEquivInsnOverwritesRel(const RtlExpr& opat, int r_rel, RtlMachineMode dst_mode) {
  auto sets_exact_rel = [&](const RtlExpr& se) {
    return se.op == RtlOp::kSet && se.children.size() == 2 && se.children[0].op == RtlOp::kReg &&
           !se.children[0].IsArgPointerReg() && se.children[0].RegNo() == r_rel &&
           se.children[0].mode == dst_mode;
  };
  if (sets_exact_rel(opat)) {
    return true;
  }
  if (opat.op == RtlOp::kParallel) {
    for (const RtlExpr& ch : opat.children) {
      if (sets_exact_rel(ch)) {
        return true;
      }
    }
  }
  return false;
}

// Mirrors `reload1.c:3836-3841, 3965-3981` (`reload_as_needed`): reload
// inheritance of a hard-reg `REG_EQUIV (const / imm_mem)` value survives
// conditional `JUMP_INSN`s into unlabeled single-pred fallthrough blocks and
// across `USE (MEM)` markers until a `CODE_LABEL`, `CALL_INSN` (for call-used
// regs), or write/clobber of `[hr, hr + nw)` or `src`'s base register.
void ScanCrossBlockRegEquivConsumers(
    size_t b, int r_rel, int hr, int nw, bool is_scratch_pseudo, int expected_pseudo_uses,
    int* scratch_read_hits, bool is_const_int, bool is_mem, bool is_immutable_mem,
    RtlMachineMode dst_mode, const RtlExpr& src, const MipsReloadFrameLayout& layout,
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks,
    const RtlControlFlowGraph& out, RegEquivConsumerScan* res) {
  bool all_callee_saved = true;
  for (int w = 0; w < nw; ++w) {
    const int h = hr + w;
    if (!((h >= 16 && h <= 23) || (h >= 52 && h <= 63))) {
      all_callee_saved = false;
      break;
    }
  }
  for (size_t cur_b = b + 1; cur_b < all_parsed_blocks.size(); ++cur_b) {
    if (!CanFallthroughContinueReloadInheritance(all_parsed_blocks, out.rpo_blocks, cur_b - 1, hr,
                                                 nw, out.sideband.reg_renumber, layout.gp64,
                                                 layout.fp64)) {
      return;
    }
    const auto& cur_insns = all_parsed_blocks[cur_b];
    for (size_t op_idx = 0; op_idx < cur_insns.size(); ++op_idx) {
      const RtlExpr& opat = cur_insns[op_idx].pattern;
      if (opat.op == RtlOp::kUse && !opat.children.empty() && opat.children[0].op == RtlOp::kMem &&
          !opat.ContainsReg(r_rel)) {
        continue;
      }
      if (opat.op == RtlOp::kUse || opat.op == RtlOp::kClobber || opat.op == RtlOp::kReturn) {
        res->invalid_consumer = true;
        return;
      }
      if (IsCallPattern(opat)) {
        if (all_callee_saved && !opat.ContainsReg(r_rel) &&
            (is_const_int || (is_mem && is_immutable_mem))) {
          continue;
        }
        res->invalid_consumer = true;
        return;
      }
      if (RegEquivInsnReadsRel(opat, r_rel)) {
        if (opat.op == RtlOp::kSet && opat.children.size() == 2 && opat.children[0].IsHardReg() &&
            opat.children[1].op == RtlOp::kReg && !opat.children[1].IsArgPointerReg() &&
            opat.children[1].RegNo() == r_rel) {
          res->invalid_consumer = true;
          return;
        }
        // Mirror `ScanRegEquivReloadConsumers`: a genuine pre-reload allocated
        // pseudo carries `REG_DEAD`/`REG_UNUSED (reg r_rel)` on its consumer,
        // whereas reload-emitted rematerializations lifted by `InvertAlterReg`
        // do not.
        if (is_scratch_pseudo) {
          for (const RtlRegNote& note : cur_insns[op_idx].reg_notes) {
            if ((note.kind == RtlMachineMode::kRegDead ||
                 note.kind == RtlMachineMode::kRegUnused) &&
                note.datum.IsPseudoReg() && note.datum.RegNo() == r_rel) {
              res->invalid_consumer = true;
              return;
            }
          }
        }
        res->consumers.emplace_back(cur_b, op_idx);
        if (is_scratch_pseudo && scratch_read_hits != nullptr) {
          auto count_set_reads = [&](const RtlExpr& se) {
            if (se.op == RtlOp::kSet && se.children.size() == 2) {
              se.children[1].Visit([&](const RtlExpr& n) {
                if (n.IsPseudoReg() && n.RegNo() == r_rel) ++(*scratch_read_hits);
              });
              if (se.children[0].op == RtlOp::kMem) {
                se.children[0].Visit([&](const RtlExpr& n) {
                  if (n.IsPseudoReg() && n.RegNo() == r_rel) ++(*scratch_read_hits);
                });
              }
            }
          };
          if (opat.op == RtlOp::kParallel) {
            for (const RtlExpr& ch : opat.children) count_set_reads(ch);
          } else {
            count_set_reads(opat);
          }
        }
        if (RegEquivInsnOverwritesRel(opat, r_rel, dst_mode)) {
          if (!is_scratch_pseudo ||
              (scratch_read_hits != nullptr && *scratch_read_hits == expected_pseudo_uses)) {
            res->last_overwritten = true;
            res->closed = true;
          }
          return;
        }
        if (is_scratch_pseudo) {
          if (scratch_read_hits != nullptr && *scratch_read_hits == expected_pseudo_uses &&
              IsHardRegRangeDeadAfterInsn(all_parsed_blocks, out.rpo_blocks, cur_b, cur_insns,
                                          op_idx, /*cur_dropped=*/nullptr, hr, nw,
                                          out.sideband.reg_renumber, layout.gp64, layout.fp64,
                                          /*check_implicit_return_regs=*/false)) {
            res->closed = true;
            return;
          }
        } else if (IsHardRegRangeDeadAfterInsn(all_parsed_blocks, out.rpo_blocks, cur_b, cur_insns,
                                               op_idx, /*cur_dropped=*/nullptr, hr, nw,
                                               out.sideband.reg_renumber, layout.gp64, layout.fp64,
                                               /*check_implicit_return_regs=*/false)) {
          res->closed = true;
          return;
        }
        if (ExprWritesAnyNonFrameBaseOfMem(opat, src, out.sideband.reg_renumber, layout.gp64,
                                           layout.fp64)) {
          return;
        }
        continue;
      }
      if (op_idx + 1 == cur_insns.size() && IsCondJumpPattern(opat) && !opat.ContainsReg(r_rel)) {
        bool clob = ExprWritesAnyNonFrameBaseOfMem(opat, src, out.sideband.reg_renumber,
                                                   layout.gp64, layout.fp64);
        for (int w = 0; w < nw && !clob; ++w) {
          if (InsnWritesOrClobbersRegOrEffHr(opat, out.sideband.reg_renumber, layout.gp64,
                                             layout.fp64, r_rel, hr + w)) {
            clob = true;
          }
        }
        if (!clob) {
          continue;
        }
      }
      bool inter_conflict = IsControlFlowBoundaryPattern(opat) || opat.ContainsReg(r_rel) ||
                            ExprWritesAnyNonFrameBaseOfMem(opat, src, out.sideband.reg_renumber,
                                                           layout.gp64, layout.fp64);
      for (int w = 0; w < nw && !inter_conflict; ++w) {
        if (InsnWritesOrClobbersRegOrEffHr(opat, out.sideband.reg_renumber, layout.gp64,
                                           layout.fp64, r_rel, hr + w)) {
          inter_conflict = true;
        }
      }
      if (inter_conflict) {
        return;
      }
    }
  }
}

RegEquivConsumerScan ScanRegEquivReloadConsumers(
    size_t b, size_t def_idx, int opt_level, int r_rel, int hr, int nw, bool is_scratch_pseudo,
    bool allow_cross_block_multi_pseudo, bool is_const_int, bool is_mem, bool is_immutable_mem,
    RtlMachineMode dst_mode, const RtlExpr& src, const MipsReloadFrameLayout& layout,
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks,
    const RtlControlFlowGraph& out, const absl::flat_hash_map<int, PseudoUseSummary>& summaries,
    const std::vector<bool>& drop) {
  RegEquivConsumerScan res;
  const auto& insns = all_parsed_blocks[b];
  int scratch_read_hits = 0;
  bool hit_conflict = false;
  for (size_t op_idx = def_idx + 1; op_idx < insns.size(); ++op_idx) {
    if (drop[op_idx]) {
      continue;
    }
    const RtlPatternAndNotes& op_insn = insns[op_idx];
    const RtlExpr& opat = op_insn.pattern;
    if (opat.op == RtlOp::kUse && !opat.children.empty() && opat.children[0].op == RtlOp::kMem &&
        !opat.ContainsReg(r_rel)) {
      continue;
    }
    if (opat.op == RtlOp::kUse || opat.op == RtlOp::kClobber || opat.op == RtlOp::kReturn) {
      res.invalid_consumer = true;
      break;
    }
    if (IsCallPattern(opat)) {
      // Mirrors `reload1.c:3973-3981` (`reload_as_needed`): reload inheritance
      // (`reg_reloaded_contents[]`) survives across a `CALL_INSN` for
      // callee-saved hard registers (`!call_used_regs[r]`). On MIPS,
      // callee-saved GPRs are `$s0..$s7` (`16..23`); continue scanning past
      // calls when the value is an immutable `REG_EQUIV` (`const_int` or
      // immutable `mem`) and the call does not reference `r_rel`.
      bool all_callee_saved = true;
      for (int w = 0; w < nw; ++w) {
        const int h = hr + w;
        if (!((h >= 16 && h <= 23) || (h >= 52 && h <= 63))) {
          all_callee_saved = false;
          break;
        }
      }
      if (all_callee_saved && !opat.ContainsReg(r_rel) &&
          (is_const_int || (is_mem && is_immutable_mem))) {
        continue;
      }
      res.invalid_consumer = true;
      break;
    }
    const bool reads_rel = RegEquivInsnReadsRel(opat, r_rel);
    if (reads_rel) {
      // Reject plain register-to-hard-register moves (e.g., setting return
      // value `$v0` or call argument `$a0..$a3`).
      if (opat.op == RtlOp::kSet && opat.children.size() == 2 && opat.children[0].IsHardReg() &&
          opat.children[1].op == RtlOp::kReg && !opat.children[1].IsArgPointerReg() &&
          opat.children[1].RegNo() == r_rel) {
        res.invalid_consumer = true;
        break;
      }
      // A genuine pre-reload allocated pseudo carries `REG_DEAD (reg r_rel)`
      // on its consumer; reload-emitted rematerializations lifted by
      // `InvertAlterReg` carry no `REG_DEAD` note on `r_rel`.
      if (is_scratch_pseudo) {
        for (const RtlRegNote& note : op_insn.reg_notes) {
          if ((note.kind == RtlMachineMode::kRegDead || note.kind == RtlMachineMode::kRegUnused) &&
              note.datum.IsPseudoReg() && note.datum.RegNo() == r_rel) {
            res.invalid_consumer = true;
            break;
          }
        }
        if (res.invalid_consumer) {
          break;
        }
        auto count_set_reads = [&](const RtlExpr& se) {
          if (se.op == RtlOp::kSet && se.children.size() == 2) {
            se.children[1].Visit([&](const RtlExpr& n) {
              if (n.IsPseudoReg() && n.RegNo() == r_rel) ++scratch_read_hits;
            });
            if (se.children[0].op == RtlOp::kMem) {
              se.children[0].Visit([&](const RtlExpr& n) {
                if (n.IsPseudoReg() && n.RegNo() == r_rel) ++scratch_read_hits;
              });
            }
          }
        };
        if (opat.op == RtlOp::kParallel) {
          for (const RtlExpr& ch : opat.children) {
            count_set_reads(ch);
          }
        } else {
          count_set_reads(opat);
        }
      }
      res.consumers.emplace_back(b, op_idx);
      if (RegEquivInsnOverwritesRel(opat, r_rel, dst_mode)) {
        res.last_overwritten = true;
        res.closed = true;
        break;
      }
      if (is_scratch_pseudo) {
        const auto sum_it = summaries.find(r_rel);
        if (sum_it != summaries.end() && scratch_read_hits == sum_it->second.use_count) {
          res.closed = true;
          break;
        }
      } else if (IsHardRegRangeDeadAfterInsn(all_parsed_blocks, out.rpo_blocks, b, insns, op_idx,
                                             &drop, hr, nw, out.sideband.reg_renumber, layout.gp64,
                                             layout.fp64,
                                             /*check_implicit_return_regs=*/false)) {
        res.closed = true;
        break;
      }
      if (ExprWritesAnyNonFrameBaseOfMem(opat, src, out.sideband.reg_renumber, layout.gp64,
                                         layout.fp64)) {
        hit_conflict = true;
        break;
      }
      continue;
    }
    const bool can_cross_cond_jump = opt_level > 0 &&
                                     (!is_scratch_pseudo || allow_cross_block_multi_pseudo) &&
                                     (is_const_int || (is_mem && is_immutable_mem));
    if (can_cross_cond_jump && op_idx + 1 == insns.size() && IsCondJumpPattern(opat) &&
        !opat.ContainsReg(r_rel)) {
      bool clob = ExprWritesAnyNonFrameBaseOfMem(opat, src, out.sideband.reg_renumber, layout.gp64,
                                                 layout.fp64);
      for (int w = 0; w < nw && !clob; ++w) {
        if (InsnWritesOrClobbersRegOrEffHr(opat, out.sideband.reg_renumber, layout.gp64,
                                           layout.fp64, r_rel, hr + w)) {
          clob = true;
        }
      }
      if (!clob) {
        continue;
      }
    }
    bool inter_conflict = IsControlFlowBoundaryPattern(opat) || opat.ContainsReg(r_rel);
    for (int w = 0; w < nw && !inter_conflict; ++w) {
      if (InsnWritesOrClobbersRegOrEffHr(opat, out.sideband.reg_renumber, layout.gp64, layout.fp64,
                                         r_rel, hr + w)) {
        inter_conflict = true;
      }
    }
    if (inter_conflict) {
      hit_conflict = true;
      break;
    }
    if (ExprWritesAnyNonFrameBaseOfMem(opat, src, out.sideband.reg_renumber, layout.gp64,
                                       layout.fp64)) {
      hit_conflict = true;
      break;
    }
  }
  if (!res.closed && !res.invalid_consumer && !hit_conflict && opt_level > 0 &&
      (!is_scratch_pseudo || allow_cross_block_multi_pseudo) &&
      (is_const_int || (is_mem && is_immutable_mem))) {
    const auto sum_it = summaries.find(r_rel);
    const int expected_uses =
        (is_scratch_pseudo && sum_it != summaries.end()) ? sum_it->second.use_count : -1;
    ScanCrossBlockRegEquivConsumers(b, r_rel, hr, nw, is_scratch_pseudo, expected_uses,
                                    &scratch_read_hits, is_const_int, is_mem, is_immutable_mem,
                                    dst_mode, src, layout, all_parsed_blocks, out, &res);
  }
  return res;
}

// Mirrors `function.c:3817-3833` (`assign_parms`): matches a leading incoming
// register-argument copy `(set (reg dst) (reg a0..a3/$f12..$f14))`.
bool IsLeadingRegArgCopyInsn(const RtlPatternAndNotes& insn) {
  const RtlExpr& pat = insn.pattern;
  if (!pat.IsSet() || pat.children.size() != 2 || !pat.SetDest().IsReg() ||
      pat.SetDest().IsArgPointerReg() || !pat.SetSrc().IsHardReg() ||
      pat.SetSrc().IsArgPointerReg()) {
    return false;
  }
  const int sr = pat.SetSrc().RegNo();
  return (sr >= 4 && sr <= 7) || (sr >= 44 && sr <= 47);
}

// Mirrors `function.c:3817-3833` (`assign_parms`) + `sched.c:1620-1622,
// 2251-2257, 2385, 3020-3030`: incoming stack-arg `REG_EQUIV (mem)` loads
// follow leading incoming register-arg copies `(set (reg p) (reg
// a0..a3/$f12..$f14))` so `sched1`'s B0 prefix skip stays intact. At `-O2+`, an
// incoming-arg `REG_EQUIV (mem)` def with no consumer in `B0` is scheduled
// late before `B0`'s first `CALL_INSN` (`flush_pending_lists`) or trailing
// control-flow boundary.
void InsertReconstructedEntryBlockEquivDefs(int opt_level,
                                            std::vector<RtlPatternAndNotes>* entry_block_inserts,
                                            std::vector<RtlPatternAndNotes>* entry_insns,
                                            absl::btree_set<int>* reconstructed_entry_pseudos) {
  if (entry_block_inserts == nullptr || entry_block_inserts->empty() || entry_insns == nullptr) {
    return;
  }
  size_t after_arg_copies = 0;
  while (after_arg_copies < entry_insns->size() &&
         IsLeadingRegArgCopyInsn((*entry_insns)[after_arg_copies])) {
    ++after_arg_copies;
  }
  size_t before_b0_tail = entry_insns->size();
  for (size_t i = after_arg_copies; i < entry_insns->size(); ++i) {
    if (IsCallPattern((*entry_insns)[i].pattern) ||
        IsControlFlowBoundaryPattern((*entry_insns)[i].pattern)) {
      before_b0_tail = i;
      break;
    }
  }
  while (before_b0_tail > after_arg_copies &&
         (*entry_insns)[before_b0_tail - 1].pattern.op == RtlOp::kNote) {
    --before_b0_tail;
  }
  std::vector<RtlPatternAndNotes> early_inserts;
  std::vector<RtlPatternAndNotes> tail_inserts;
  for (RtlPatternAndNotes& def_pn : *entry_block_inserts) {
    bool sink_to_b0_tail = false;
    if (opt_level >= 2 && def_pn.pattern.op == RtlOp::kSet && def_pn.pattern.children.size() == 2 &&
        def_pn.pattern.children[0].IsPseudoReg() && def_pn.pattern.children[1].op == RtlOp::kMem) {
      const int dp = def_pn.pattern.children[0].RegNo();
      if (reconstructed_entry_pseudos != nullptr) {
        reconstructed_entry_pseudos->insert(dp);
      }
      const bool used_in_b0 = std::any_of(
          entry_insns->begin(), entry_insns->end(),
          [dp](const RtlPatternAndNotes& insn) { return insn.pattern.ContainsReg(dp); });
      if (!used_in_b0) {
        sink_to_b0_tail = true;
      }
    }
    if (sink_to_b0_tail) {
      tail_inserts.push_back(std::move(def_pn));
    } else {
      early_inserts.push_back(std::move(def_pn));
    }
  }
  std::vector<RtlPatternAndNotes> rebuilt;
  rebuilt.reserve(entry_insns->size() + early_inserts.size() + tail_inserts.size());
  for (size_t i = 0; i < after_arg_copies; ++i) {
    rebuilt.push_back(std::move((*entry_insns)[i]));
  }
  for (RtlPatternAndNotes& def_pn : early_inserts) {
    rebuilt.push_back(std::move(def_pn));
  }
  for (size_t i = after_arg_copies; i < before_b0_tail; ++i) {
    rebuilt.push_back(std::move((*entry_insns)[i]));
  }
  for (RtlPatternAndNotes& def_pn : tail_inserts) {
    rebuilt.push_back(std::move(def_pn));
  }
  for (size_t i = before_b0_tail; i < entry_insns->size(); ++i) {
    rebuilt.push_back(std::move((*entry_insns)[i]));
  }
  *entry_insns = std::move(rebuilt);
}

// Mirrors `function.c:3803-3835`, `loop.c:1529-1860` (`move_movables`, `1810,
// 1854`), `sched.c:2251-2257, 2385-2429`, and `reload1.c:1917-1929`: aligns
// reconstructed `B0` incoming-arg and loop-preheader `REG_EQUIV`/`REG_EQUAL`
// defs to their exact `kSched1` slot when `-O2+` `sched1` reorders them past
// or ahead of surrounding instructions.
void AlignReconstructedEquivDefsForSched1(
    const CompilationProfile& profile, const ParsedCompilerFlags& parsed_flags,
    const absl::btree_map<size_t, absl::btree_set<int>>& reconstructed_equiv_by_block,
    RtlControlFlowGraph* out) {
  if (reconstructed_equiv_by_block.empty() || !parsed_flags.RunsSched1() || out == nullptr ||
      out->rpo_blocks.empty()) {
    return;
  }
  const sched_model::MachineModel mm = sched_model::MachineModel::FromProfile(profile);
  const sched_model::RegFacts facts = sched_model::RegFacts::FromPrecomputedLiveness(*out);
  absl::btree_set<int> aligned_pseudos;
  for (const auto& entry : reconstructed_equiv_by_block) {
    const size_t b = entry.first;
    const auto& reconst_pseudos = entry.second;
    if (b >= out->rpo_blocks.size() || reconst_pseudos.empty()) {
      continue;
    }
    RtlBasicBlock& blk = out->rpo_blocks[b];
    sched_model::ParsedSchedRegion reg =
        sched_model::ParseBlockForSchedModel(blk, b, sched_model::Phase::kSched1);
    const int m = static_cast<int>(reg.sched_block.size());
    if (!reg.valid || reg.has_mid_block_loop_barrier || m <= 1 ||
        static_cast<int>(reg.sched_orig_indices.size()) != m) {
      continue;
    }
    // Mirrors `local-alloc.c:1200-1315` (`block_alloc` scratch allocation) +
    // `sched.c:1681`: during `Phase::kSched1` (before `local_alloc`), non-call
    // `PARALLEL` `(clobber (match_scratch ...))` operands carrying `REG_UNUSED`
    // (e.g. `divmodsi4`/`mulsi3` `hi`/`lo`/`accum` clobbers) were
    // `(clobber (scratch:M))` with zero output dependences. Normalize them in
    // this read-only `kSched1` probe so spurious MD output-dep chains do not
    // inflate `ComputePriority`.
    for (sched_model::Insn& insn : reg.sched_block) {
      if (insn.kind != sched_model::Insn::Kind::kInsn || !insn.pn.pattern.IsParallel()) {
        continue;
      }
      for (RtlExpr& ch : insn.pn.pattern.children) {
        if (ch.op != RtlOp::kClobber || ch.children.size() != 1 || !ch.children[0].IsHardReg() ||
            ch.children[0].IsArgPointerReg()) {
          continue;
        }
        const int cr = ch.children[0].RegNo();
        const RtlMachineMode cmode = ch.children[0].mode;
        const bool has_reg_unused = std::any_of(
            insn.pn.reg_notes.begin(), insn.pn.reg_notes.end(), [&](const RtlRegNote& note) {
              return note.kind == RtlMachineMode::kRegUnused && note.datum.IsHardReg() &&
                     note.datum.RegNo() == cr && note.datum.mode == cmode;
            });
        if (has_reg_unused) {
          ch.children[0] = RtlExpr::MakeScratch(cmode);
        }
      }
    }
    absl::btree_set<int> live_at_end;
    if (blk.successors.empty() && blk.addr_vec_targets.empty()) {
      live_at_end = {2, 3, 29, 30, 31, 32, 33};
    } else {
      for (size_t succ : blk.successors) {
        if (auto it = out->sideband.basic_block_live_at_start.find(static_cast<int>(succ));
            it != out->sideband.basic_block_live_at_start.end()) {
          live_at_end.insert(it->second.begin(), it->second.end());
        }
      }
      for (size_t succ : blk.addr_vec_targets) {
        if (auto it = out->sideband.basic_block_live_at_start.find(static_cast<int>(succ));
            it != out->sideband.basic_block_live_at_start.end()) {
          live_at_end.insert(it->second.begin(), it->second.end());
        }
      }
    }
    if (sched_model::IsAchievable(reg.sched_block, facts, mm, sched_model::Phase::kSched1,
                                  live_at_end)) {
      continue;
    }
    const sched_model::DepGraph g_s1 =
        sched_model::Analyze(reg.sched_block, facts, mm, sched_model::Phase::kSched1);
    const sched_model::ScheduleResult sr = sched_model::Schedule(
        reg.sched_block, g_s1, facts, mm, sched_model::Phase::kSched1, live_at_end);
    if (static_cast<int>(sr.order.size()) != m) continue;
    std::vector<int> sched_rank(static_cast<size_t>(m), m);
    for (int pos = 0; pos < m; ++pos) sched_rank[static_cast<size_t>(sr.order[pos])] = pos;

    auto is_reconst_def = [&](int idx, int* out_p) {
      const sched_model::Insn& si = reg.sched_block[static_cast<size_t>(idx)];
      if (si.kind != sched_model::Insn::Kind::kInsn ||
          g_s1.sched_group_p[static_cast<size_t>(idx)]) {
        return false;
      }
      const RtlExpr& pat = si.pn.pattern;
      if (pat.op != RtlOp::kSet || pat.children.size() != 2 || !pat.children[0].IsPseudoReg() ||
          !reconst_pseudos.contains(pat.children[0].RegNo())) {
        return false;
      }
      const RtlExpr& src = pat.children[1];
      const bool pure_equiv_src = (src.op == RtlOp::kMem && !src.flags.volatil) ||
                                  src.op == RtlOp::kConstInt || src.op == RtlOp::kConstDouble ||
                                  src.op == RtlOp::kSymbolRef || src.op == RtlOp::kLabelRef ||
                                  src.op == RtlOp::kConst;
      if (!pure_equiv_src) {
        return false;
      }
      if (out_p != nullptr) *out_p = pat.children[0].RegNo();
      return true;
    };
    absl::btree_set<int> moved;
    absl::btree_map<int, std::vector<int>> insert_before;
    for (int i = 0; i < m; ++i) {
      int p = -1;
      if (!is_reconst_def(i, &p)) continue;
      int lo_limit = 0;
      for (const sched_model::Link& link : g_s1.log_links[static_cast<size_t>(i)]) {
        lo_limit = std::max(lo_limit, link.target + 1);
      }
      for (int k = i - 1; k >= lo_limit; --k) {
        if (reg.sched_block[static_cast<size_t>(k)].kind == sched_model::Insn::Kind::kJump) {
          lo_limit = k + 1;
          break;
        }
      }
      while (lo_limit < i && g_s1.sched_group_p[static_cast<size_t>(lo_limit)]) {
        ++lo_limit;
      }
      int hi_limit = m;
      for (int k = i + 1; k < m; ++k) {
        const sched_model::Insn& ki = reg.sched_block[static_cast<size_t>(k)];
        bool depends_on_i = false;
        for (const sched_model::Link& link : g_s1.log_links[static_cast<size_t>(k)]) {
          if (link.target == i) {
            depends_on_i = true;
            break;
          }
        }
        if (ki.kind == sched_model::Insn::Kind::kJump || depends_on_i ||
            ki.pn.pattern.ContainsReg(p)) {
          hi_limit = k;
          break;
        }
      }
      while (hi_limit > i + 1 && hi_limit < m &&
             g_s1.sched_group_p[static_cast<size_t>(hi_limit)]) {
        --hi_limit;
      }
      int target = hi_limit;
      for (int k = lo_limit; k < hi_limit; ++k) {
        if (!g_s1.sched_group_p[static_cast<size_t>(k)] && !is_reconst_def(k, nullptr) &&
            sched_rank[static_cast<size_t>(k)] > sched_rank[static_cast<size_t>(i)]) {
          target = k;
          break;
        }
      }
      if (target < i || target > i + 1) {
        moved.insert(i);
        insert_before[target].push_back(i);
      }
    }
    if (moved.empty()) continue;
    for (auto& [_, bucket] : insert_before) {
      std::stable_sort(bucket.begin(), bucket.end(), [&](int a, int b_i) {
        return sched_rank[static_cast<size_t>(a)] < sched_rank[static_cast<size_t>(b_i)];
      });
    }
    std::vector<int> perm;
    perm.reserve(static_cast<size_t>(m));
    for (int i = 0; i <= m; ++i) {
      if (auto it = insert_before.find(i); it != insert_before.end()) {
        perm.insert(perm.end(), it->second.begin(), it->second.end());
      }
      if (i < m && !moved.contains(i)) perm.push_back(i);
    }
    std::vector<sched_model::Insn> cand(static_cast<size_t>(m));
    for (int pos = 0; pos < m; ++pos) {
      cand[static_cast<size_t>(pos)] = reg.sched_block[static_cast<size_t>(perm[pos])];
      cand[static_cast<size_t>(pos)].luid = pos;
    }
    bool accept_cand =
        sched_model::IsAchievable(cand, facts, mm, sched_model::Phase::kSched1, live_at_end);
    if (!accept_cand) {
      // Even when a later unrelated instruction in the block still awaits
      // Stage 3 `kSched1` guidance, move reconstructed `REG_EQUIV` defs to
      // their `kSched1` slot when doing so resolves a leading conflict on a
      // moved def (or advances the first conflict) and strictly reduces
      // forward `kSched1` displacement so Stage 6 guidance targets real insns.
      const sched_model::detail::ForcedReplayResult base_fr = sched_model::detail::RunForcedReplay(
          reg.sched_block, g_s1, facts, mm, sched_model::Phase::kSched1, live_at_end,
          /*continue_on_conflict=*/false);
      const sched_model::DepGraph cand_g =
          sched_model::Analyze(cand, facts, mm, sched_model::Phase::kSched1);
      const sched_model::detail::ForcedReplayResult cand_fr = sched_model::detail::RunForcedReplay(
          cand, cand_g, facts, mm, sched_model::Phase::kSched1, live_at_end,
          /*continue_on_conflict=*/false);
      const sched_model::ScheduleResult cand_sr =
          sched_model::Schedule(cand, cand_g, facts, mm, sched_model::Phase::kSched1, live_at_end);
      size_t base_diffs = 0;
      for (int pos = 0; pos < m; ++pos) {
        if (sr.order[static_cast<size_t>(pos)] != pos) ++base_diffs;
      }
      size_t cand_diffs = 0;
      if (static_cast<int>(cand_sr.order.size()) == m) {
        for (int pos = 0; pos < m; ++pos) {
          if (cand_sr.order[static_cast<size_t>(pos)] != pos) ++cand_diffs;
        }
      } else {
        cand_diffs = base_diffs;
      }
      const bool conflict_not_regressed =
          !cand_fr.had_conflict ||
          (base_fr.had_conflict && cand_fr.first_conflict_target >= base_fr.first_conflict_target);
      if (cand_diffs < base_diffs && conflict_not_regressed) {
        accept_cand = true;
      }
    }
    if (!accept_cand) {
      continue;
    }
    const std::vector<std::string> orig_instrs = blk.instructions;
    const std::vector<RtlInsn> orig_rtl = blk.rtl_insns;
    for (int pos = 0; pos < m; ++pos) {
      const size_t dst = reg.sched_orig_indices[static_cast<size_t>(pos)];
      const size_t src = reg.sched_orig_indices[static_cast<size_t>(perm[pos])];
      blk.instructions[dst] = orig_instrs[src];
      if (dst < blk.rtl_insns.size() && src < orig_rtl.size()) blk.rtl_insns[dst] = orig_rtl[src];
    }
    aligned_pseudos.insert(reconst_pseudos.begin(), reconst_pseudos.end());
  }
  if (aligned_pseudos.empty()) {
    return;
  }
  RtlControlFlowGraph tmp = *out;
  ReconstructRtlLiveness(&tmp, profile, {.reload_completed = false, .update_reg_notes = false});
  for (int p : aligned_pseudos) {
    if (auto it = tmp.sideband.reg_live_length.find(p); it != tmp.sideband.reg_live_length.end()) {
      out->sideband.reg_live_length[p] = it->second;
    }
    if (auto it = tmp.sideband.reg_n_calls_crossed.find(p);
        it != tmp.sideband.reg_n_calls_crossed.end()) {
      out->sideband.reg_n_calls_crossed[p] = it->second;
    } else {
      out->sideband.reg_n_calls_crossed.erase(p);
    }
  }
}

// Mirrors `reload1.c:1917-1929`: when `reload` substitutes a dying spilled
// `REG_EQUIV (mem ...)` pseudo directly into a register copy
// `(set dst (reg:M p)) (REG_DEAD (reg:M p))`, `insn` itself carries
// `(REG_DEAD src)` without a separate reload insn.
bool IsImmutableRegEquivMem(const RtlExpr& mem, const MipsReloadFrameLayout& layout,
                            bool frame_pointer_needed);
bool IsIntScalarRegEquivMode(RtlMachineMode mode);

// Mirrors `reload1.c:1917-1988`: recognizes a direct copy from an immutable
// `REG_EQUIV (MEM)` source into a register or `SUBREG` destination where the
// instruction carries `REG_DEAD (mem ...)` (and optional `REG_NO_CONFLICT`).
bool IsDirectImmutableMemEquivCopyInsn(const RtlPatternAndNotes& insn, int opt_level,
                                       const MipsReloadFrameLayout& layout,
                                       bool frame_pointer_needed) {
  if (opt_level <= 0 || insn.reg_notes.empty() || insn.pattern.op != RtlOp::kSet ||
      insn.pattern.children.size() != 2) {
    return false;
  }
  const RtlExpr& dst = insn.pattern.children[0];
  const RtlExpr& src = insn.pattern.children[1];
  const bool dst_is_reg_or_subreg =
      (dst.op == RtlOp::kReg && !dst.IsArgPointerReg()) ||
      (dst.op == RtlOp::kSubreg && dst.children.size() == 1 && dst.children[0].op == RtlOp::kReg &&
       !dst.children[0].IsArgPointerReg());
  const bool dst_mode_ok = IsIntScalarRegEquivMode(dst.mode) || dst.mode == RtlMachineMode::kSf ||
                           dst.mode == RtlMachineMode::kDf;
  if (!dst_is_reg_or_subreg || !dst_mode_ok || src.op != RtlOp::kMem || src.flags.volatil ||
      !IsImmutableRegEquivMem(src, layout, frame_pointer_needed)) {
    return false;
  }
  const std::string src_str = src.ToSexprString();
  bool has_mem_dead = false;
  for (const RtlRegNote& note : insn.reg_notes) {
    if (note.kind == RtlMachineMode::kRegDead) {
      if (note.datum.op == RtlOp::kMem && note.datum.ToSexprString() == src_str) {
        has_mem_dead = true;
      }
    } else if (note.kind != RtlMachineMode::kRegNoConflict) {
      return false;
    }
  }
  return has_mem_dead;
}

bool TryFoldDirectImmutableMemEquivCopy(
    size_t b, size_t i, const MipsReloadFrameLayout& layout, bool frame_pointer_needed,
    std::vector<RtlPatternAndNotes>* insns, int* max_reg,
    absl::btree_set<std::string>* dead_in_block_mem_keys,
    absl::btree_map<std::string, int>* global_reusable_mem_pseudo,
    std::vector<RtlPatternAndNotes>* entry_block_inserts,
    std::vector<std::pair<size_t, RtlPatternAndNotes>>* local_inserts,
    absl::btree_set<int>* pattern_pseudos, absl::flat_hash_set<int>* target_note_pseudos) {
  RtlPatternAndNotes* insn = &(*insns)[i];
  const RtlExpr dst = insn->pattern.children[0];
  const RtlExpr src = insn->pattern.children[1];
  const std::string direct_src_str = src.ToSexprString();
  const bool self_has_mem_dead =
      std::any_of(insn->reg_notes.begin(), insn->reg_notes.end(), [&](const RtlRegNote& note) {
        return note.kind == RtlMachineMode::kRegDead && note.datum.op == RtlOp::kMem &&
               note.datum.ToSexprString() == direct_src_str;
      });
  if (!self_has_mem_dead) {
    return false;
  }
  const std::string key = std::to_string(static_cast<int>(dst.mode)) + ":M:" + direct_src_str;
  int p = -1;
  bool need_def = true;
  if (!dead_in_block_mem_keys->contains(key)) {
    if (auto it = global_reusable_mem_pseudo->find(key); it != global_reusable_mem_pseudo->end()) {
      p = it->second;
      need_def = false;
    }
  }
  if (p < 0) p = ++(*max_reg);
  dead_in_block_mem_keys->insert(key);
  if (b == 0) global_reusable_mem_pseudo->erase(key);
  const RtlExpr p_expr = RtlExpr::MakeReg(dst.mode, p);
  if (need_def) {
    RtlPatternAndNotes def_pn;
    def_pn.pattern = RtlExpr::MakeSet(p_expr, src);
    def_pn.reg_notes.push_back(RtlRegNote{.kind = RtlMachineMode::kRegEquiv, .datum = src});
    const std::optional<int64_t> arg_off =
        ExtractMipsStackSlotOffset(src.children[0], frame_pointer_needed, 0);
    if (b > 0 || (arg_off.has_value() && *arg_off >= layout.post_reload_tsize)) {
      entry_block_inserts->push_back(std::move(def_pn));
    } else {
      local_inserts->emplace_back(i, std::move(def_pn));
    }
  }
  insn->pattern.children[1] = p_expr;
  bool has_no_conflict_mem = false;
  for (RtlRegNote& note : insn->reg_notes) {
    if ((note.kind == RtlMachineMode::kRegDead || note.kind == RtlMachineMode::kRegNoConflict) &&
        note.datum.op == RtlOp::kMem && note.datum.ToSexprString() == direct_src_str) {
      if (note.kind == RtlMachineMode::kRegNoConflict) {
        has_no_conflict_mem = true;
      }
      note.datum = p_expr;
    }
  }
  // Mirrors `reload1.c:1917-1988`: inside a `REG_LIBCALL`..`REG_RETVAL`
  // multi-insn sequence (e.g. `zero_extend:DI` / `sign_extend:DI`), `reload`
  // substituted `equiv_mem` across `REG_NO_CONFLICT` notes on subsequent insns
  // and inside the closing `REG_RETVAL`'s `REG_EQUAL` note. Restore `p_expr`.
  if (has_no_conflict_mem) {
    for (size_t k = i + 1; k < insns->size(); ++k) {
      RtlPatternAndNotes& follow = (*insns)[k];
      if (IsControlFlowBoundaryPattern(follow.pattern)) {
        break;
      }
      bool is_libcall = false;
      bool is_retval = false;
      for (const RtlRegNote& note : follow.reg_notes) {
        if (note.kind == RtlMachineMode::kRegLibcall) is_libcall = true;
        if (note.kind == RtlMachineMode::kRegRetval) is_retval = true;
      }
      if (is_libcall) {
        break;
      }
      for (RtlRegNote& note : follow.reg_notes) {
        if (note.kind == RtlMachineMode::kRegNoConflict && note.datum.op == RtlOp::kMem &&
            note.datum.ToSexprString() == direct_src_str) {
          note.datum = p_expr;
        } else if (is_retval && note.kind == RtlMachineMode::kRegEqual) {
          note.datum.Mutate([&](RtlExpr& sub) {
            if (sub.op == RtlOp::kMem && sub == src) {
              sub = p_expr;
            }
          });
        }
      }
      if (is_retval) {
        break;
      }
    }
  }
  pattern_pseudos->insert(p);
  if (target_note_pseudos != nullptr) target_note_pseudos->insert(p);
  return true;
}

// Mirrors `reload1.c:6972` (`delete_output_reload`) + `reload1.c:3660-3712`
// (`order_regs_for_reload`): `delete_output_reload` overwrites
// `reg_renumber[p] = hr` even when `p` entered `reload()` unallocated (`-1`).
// Because `order_regs_for_reload` strictly prefers any unused same-bank
// caller-saved register (`badness == 0`) over any register holding a pseudo
// (`badness > 0`), if another same-bank caller-saved register is completely
// unused across the CFG, `hr` must have been unused entering `reload()` —
// proving `p` was unallocated (`-1`) and occupied one `alter_reg(p, -1)`
// phantom slot. Restore `reg_renumber[p] = -1` and compact the preceding
// reconstructed spilled pseudos into unused regno gaps `< p` (guaranteed by
// pigeonhole from `reload1.c:654-658`) so every `alter_reg` slot offset stays
// bit-for-bit identical on replay.
std::vector<std::vector<int>> ComputePerInsnLoopDepths(
    const RtlControlFlowGraph& cfg,
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks);

absl::btree_set<int> CollectProvenDiSpillPairs(
    const RtlControlFlowGraph& input_reload_cfg, const MipsReloadFrameLayout& layout,
    const absl::flat_hash_set<int>& proven_spill_regs,
    const absl::flat_hash_set<int>& folded_scratch_pseudos,
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks);

// Mirrors `reload1.c:852-882` and `config/mips/mips.h:2284-2353`: when an
// unallocated pseudo carries `REG_EQUIV (MEM)` whose address after hard-reg
// substitution/elimination is neither `strict_memory_address_p` nor
// `CONSTANT_P` / hard-reg / `(plus hard-reg const)`, `reload` clears
// `reg_equiv_memory_loc[i]` and calls `alter_reg(i, -1)` to allocate a
// fallback stack slot (in ascending regno order after the initial
// non-`REG_EQUIV` `alter_reg` pass at `reload1.c:657`).
bool RegEquivMemNeedsFallbackStackSlot(const RtlExpr& equiv_mem,
                                       const absl::flat_hash_map<int, int>& reg_renumber) {
  if (equiv_mem.op != RtlOp::kMem || equiv_mem.children.empty()) {
    return false;
  }
  const RtlExpr& addr = equiv_mem.children[0];
  auto is_const_addr = [](const RtlExpr& e) {
    return e.op == RtlOp::kConstInt || e.op == RtlOp::kSymbolRef || e.op == RtlOp::kLabelRef ||
           e.op == RtlOp::kConst;
  };
  auto is_hard_or_allocated_reg = [&](const RtlExpr& e) {
    if (e.IsHardReg() || e.IsArgPointerReg()) {
      return true;
    }
    if (e.IsPseudoReg()) {
      const auto it = reg_renumber.find(e.RegNo());
      return it != reg_renumber.end() && it->second >= 0;
    }
    return false;
  };
  if (is_const_addr(addr) || is_hard_or_allocated_reg(addr)) {
    return false;
  }
  if (addr.op == RtlOp::kPlus && addr.children.size() == 2) {
    if ((is_hard_or_allocated_reg(addr.children[0]) && is_const_addr(addr.children[1])) ||
        (is_const_addr(addr.children[0]) && is_hard_or_allocated_reg(addr.children[1]))) {
      return false;
    }
  }
  return true;
}

void UnallocateOrphanDeleteOutputReloadPseudos(
    int opt_level, const MipsReloadFrameLayout& layout,
    const absl::flat_hash_set<int>& proven_spill_regs,
    const absl::btree_set<int>& proven_di_spill_pairs,
    const absl::btree_set<int>& claimed_orphan_pseudos,
    std::vector<std::vector<RtlPatternAndNotes>>* all_parsed_blocks, RtlControlFlowGraph* out,
    SpillReversalOutcome* spill_outcome, absl::flat_hash_set<int>* target_note_pseudos,
    bool reg_equiv_only = false) {
  if (opt_level <= 0 || spill_outcome == nullptr || claimed_orphan_pseudos.empty()) {
    return;
  }
  absl::btree_set<int> used_hard_regs;
  absl::btree_set<int> explicit_non_clobber_hrs;
  absl::btree_set<int> all_mentioned_pseudos;
  absl::btree_set<int> reg_equiv_pseudos;
  absl::btree_map<int, RtlExpr> reg_equiv_mem_by_pseudo;
  absl::btree_map<int, RtlMachineMode> pseudo_widest_mode;
  absl::btree_map<int, int> pseudo_ref_count;
  const std::vector<std::vector<int>> insn_loop_depths =
      ComputePerInsnLoopDepths(*out, *all_parsed_blocks);
  auto record_pseudo_mode = [&](const RtlExpr& n) {
    if (!n.IsPseudoReg() || n.mode == RtlMachineMode::kNone) {
      return;
    }
    const auto mit = pseudo_widest_mode.find(n.RegNo());
    if (mit == pseudo_widest_mode.end() ||
        MipsModeByteSize(n.mode) > MipsModeByteSize(mit->second)) {
      pseudo_widest_mode[n.RegNo()] = n.mode;
    }
  };
  for (size_t b = 0; b < all_parsed_blocks->size(); ++b) {
    const auto& blk_insns = (*all_parsed_blocks)[b];
    for (size_t idx = 0; idx < blk_insns.size(); ++idx) {
      const RtlPatternAndNotes& insn = blk_insns[idx];
      const int insn_depth = insn_loop_depths[b][idx];
      if (insn.pattern.op == RtlOp::kSet && insn.pattern.children.size() == 2 &&
          insn.pattern.children[0].IsPseudoReg()) {
        for (const RtlRegNote& note : insn.reg_notes) {
          if (note.kind == RtlMachineMode::kRegEquiv &&
              (note.datum.op == RtlOp::kMem || note.datum.op == RtlOp::kConstInt ||
               note.datum.op == RtlOp::kConstDouble)) {
            const int dst_p = insn.pattern.children[0].RegNo();
            reg_equiv_pseudos.insert(dst_p);
            if (note.datum.op == RtlOp::kMem) {
              reg_equiv_mem_by_pseudo[dst_p] = note.datum;
            }
            break;
          }
        }
      }
      auto scan_pat = [&](const RtlExpr& root, bool skip_hard_regs) {
        root.Visit([&](const RtlExpr& n) {
          if (n.IsPseudoReg()) {
            all_mentioned_pseudos.insert(n.RegNo());
            // Mirrors `flow.c:2501` and `reload1.c:3635` (`reg_n_refs`).
            pseudo_ref_count[n.RegNo()] += insn_depth;
            record_pseudo_mode(n);
          } else if (n.IsHardReg() && !n.IsArgPointerReg()) {
            const int r = n.RegNo();
            const int nw_r = std::max(1, MipsHardRegNregs(r, n.mode, layout.gp64, layout.fp64));
            for (int w = 0; w < nw_r && r + w < kFirstPseudoRegister; ++w) {
              used_hard_regs.insert(r + w);
              if (!skip_hard_regs) {
                explicit_non_clobber_hrs.insert(r + w);
              }
            }
          }
        });
      };
      // Match `BuildTailSpillCfgSummary`: only `match_scratch` `PARALLEL`
      // clobbers are skipped from `explicit_non_clobber_hrs`, while
      // `CALL_INSN_FUNCTION_USAGE` `USE` hard regs mark `regs_ever_live` ->
      // `regs_explicitly_used` (`flow.c:1599-1604`, `reload1.c:486, 3651-3661`).
      if (IsMipsMatchScratchParallel(insn.pattern) && insn.pattern.op == RtlOp::kParallel) {
        for (const RtlExpr& ch : insn.pattern.children) {
          scan_pat(ch, /*skip_hard_regs=*/ch.op == RtlOp::kClobber);
        }
      } else {
        scan_pat(insn.pattern, /*skip_hard_regs=*/false);
      }
      for (const RtlExpr& fu : insn.call_fusage) {
        if (fu.op == RtlOp::kUse) {
          fu.Visit([&](const RtlExpr& n) {
            if (n.IsHardReg() && !n.IsArgPointerReg()) {
              const int r = n.RegNo();
              const int nw_r = std::max(1, MipsHardRegNregs(r, n.mode, layout.gp64, layout.fp64));
              for (int w = 0; w < nw_r && r + w < kFirstPseudoRegister; ++w) {
                used_hard_regs.insert(r + w);
                explicit_non_clobber_hrs.insert(r + w);
              }
            }
          });
        }
      }
      for (const RtlRegNote& note : insn.reg_notes) {
        note.datum.Visit([&](const RtlExpr& n) {
          if (n.IsPseudoReg()) {
            all_mentioned_pseudos.insert(n.RegNo());
            record_pseudo_mode(n);
          }
        });
      }
    }
  }
  std::array<int, kFirstPseudoRegister> hr_total_refs{};
  for (const auto& [regno, hr_val] : out->sideband.reg_renumber) {
    if (regno >= kFirstPseudoRegister && hr_val >= 0 && hr_val < kFirstPseudoRegister) {
      const auto mit = pseudo_widest_mode.find(regno);
      const RtlMachineMode pm =
          (mit != pseudo_widest_mode.end()) ? mit->second : RtlMachineMode::kSi;
      const int nw_r = std::max(1, MipsHardRegNregs(hr_val, pm, layout.gp64, layout.fp64));
      const int refs = pseudo_ref_count.contains(regno) ? pseudo_ref_count.at(regno) : 0;
      for (int w = 0; w < nw_r && hr_val + w < kFirstPseudoRegister; ++w) {
        used_hard_regs.insert(hr_val + w);
        hr_total_refs[hr_val + w] += refs;
      }
    }
  }
  auto is_cs_gpr = [](int h) { return (h >= 2 && h <= 15) || h == 24 || h == 25; };
  auto in_proven_di_pair = [&](int hr_cand) {
    return !layout.gp64 && hr_cand >= 2 && hr_cand <= 25 &&
           proven_di_spill_pairs.contains(hr_cand & ~1);
  };
  auto has_unused_caller_saved_peer = [&](int hr_cand, int nw_cand) -> bool {
    if (nw_cand <= 0) {
      return false;
    }
    // Mirrors `reload1.c:1629-1742`: a single-word half of a proven 2-reg
    // `DImode` spill pair (`group_size == 2`) can be spilled to complete its
    // partner even when an unrelated single caller-saved GPR is unused.
    if (nw_cand == 1 && in_proven_di_pair(hr_cand)) {
      return false;
    }
    for (int w = 0; w < nw_cand; ++w) {
      if (!is_cs_gpr(hr_cand + w)) {
        return false;
      }
    }
    for (int h : {2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 24, 25}) {
      if (nw_cand > 1 && (h % nw_cand) != 0) {
        continue;
      }
      if (h < hr_cand + nw_cand && hr_cand < h + nw_cand) {
        continue;
      }
      bool all_free = true;
      for (int w = 0; w < nw_cand; ++w) {
        if (!is_cs_gpr(h + w) || used_hard_regs.contains(h + w) ||
            proven_spill_regs.contains(h + w)) {
          all_free = false;
          break;
        }
      }
      if (all_free) {
        return true;
      }
    }
    return false;
  };
  // Mirrors `reload1.c:3591-3712` (`hard_reg_use_compare` +
  // `order_regs_for_reload`) and `reload1.c:1629-1742` (`group_size == 2`): if
  // another eligible non-spilled, non-explicit same-bank register has strictly
  // smaller `(uses, regno)` rank than `op_hr` under the current `reg_renumber`
  // (and `op_hr` is not one half of a proven 2-reg `DImode` spill pair),
  // `order_regs_for_reload` could never have picked `op_hr` ahead of that peer
  // while all of `op_hr`'s current occupants lived in `op_hr` — proving
  // `delete_output_reload` (`reload1.c:6972`) overwrote `reg_renumber[op]`
  // from `-1`.
  auto has_strictly_cheaper_non_spill_peer = [&](int hr_cand, int nw_cand) -> bool {
    if (nw_cand != 1) {
      return false;
    }
    const bool is_gpr = (hr_cand >= 2 && hr_cand <= 25);
    const bool is_fpr = (hr_cand >= 32 && hr_cand <= 63);
    if (!is_gpr && !is_fpr) {
      return false;
    }
    if (is_gpr && in_proven_di_pair(hr_cand)) {
      return false;
    }
    const std::pair<int, int> cand_rank = {hr_total_refs[hr_cand], hr_cand};
    const int lo = is_gpr ? 2 : 32;
    const int hi = is_gpr ? 25 : 63;
    const int step = (is_fpr && !layout.fp64) ? 2 : 1;
    for (int h = lo; h <= hi; h += step) {
      if (h == hr_cand || proven_spill_regs.contains(h) || explicit_non_clobber_hrs.contains(h)) {
        continue;
      }
      if (std::make_pair(hr_total_refs[h], h) < cand_rank) {
        return true;
      }
    }
    return false;
  };
  auto is_pass2_equiv_slot = [&](int p) -> bool {
    const auto mit = reg_equiv_mem_by_pseudo.find(p);
    return mit != reg_equiv_mem_by_pseudo.end() &&
           RegEquivMemNeedsFallbackStackSlot(mit->second, out->sideband.reg_renumber);
  };
  auto erase_op_and_update_refs = [&](int op, int op_hr, int op_nw) {
    out->sideband.reg_renumber.erase(op);
    const int op_refs = pseudo_ref_count.contains(op) ? pseudo_ref_count.at(op) : 0;
    for (int w = 0; w < op_nw && op_hr + w < kFirstPseudoRegister; ++w) {
      hr_total_refs[op_hr + w] = std::max(0, hr_total_refs[op_hr + w] - op_refs);
    }
  };
  for (int op : claimed_orphan_pseudos) {
    if (reg_equiv_only && !reg_equiv_pseudos.contains(op)) {
      continue;
    }
    const auto rit = out->sideband.reg_renumber.find(op);
    if (rit == out->sideband.reg_renumber.end() || rit->second < 0) {
      continue;
    }
    const int op_hr = rit->second;
    const auto op_mit = pseudo_widest_mode.find(op);
    const RtlMachineMode op_mode =
        (op_mit != pseudo_widest_mode.end()) ? op_mit->second : RtlMachineMode::kSi;
    const int op_nw = std::max(1, MipsHardRegNregs(op_hr, op_mode, layout.gp64, layout.fp64));
    bool all_op_proven = true;
    for (int w = 0; w < op_nw; ++w) {
      if (!proven_spill_regs.contains(op_hr + w)) {
        all_op_proven = false;
        break;
      }
    }
    const bool op_is_pass2 = is_pass2_equiv_slot(op);
    // Mirrors `reload1.c:657-658, 852-882, 2331-2334, 3499`: `reload` allocates
    // stack slots in three monotonic phases: (1) Pass-1 non-`REG_EQUIV`
    // unallocated pseudos (`657-658`), (2) Pass-2 non-addressable `REG_EQUIV
    // (MEM)` fallback pseudos (`852-882`), and (3) Pass-3 `spill_hard_reg` tail
    // evictions (`3499`). An evicted `REG_EQUIV (MEM)` pseudo skips
    // `alter_reg(op, hr)` at `2334` and allocates a brand-new slot via
    // `alter_reg(op, -1)` at `879` AFTER Pass 3 — it can NEVER occupy an
    // interior Pass-2 phantom strictly below a Pass-3 non-`REG_EQUIV` slot.
    std::optional<size_t> pass2_ph_idx;
    bool pass2_has_interior_phantom = false;
    if (op_is_pass2 && !spill_outcome->phantom_pseudos.empty()) {
      int min_pass2_rp = std::numeric_limits<int>::max();
      int max_unalloc_non_equiv_rp = -1;
      for (int rp : spill_outcome->reconstructed_pseudos) {
        if (out->sideband.reg_renumber.contains(rp)) {
          continue;
        }
        if (is_pass2_equiv_slot(rp)) {
          min_pass2_rp = std::min(min_pass2_rp, rp);
        } else if (!reg_equiv_pseudos.contains(rp)) {
          max_unalloc_non_equiv_rp = std::max(max_unalloc_non_equiv_rp, rp);
        }
      }
      int max_unalloc_pass1_rp = -1;
      for (int rp : spill_outcome->reconstructed_pseudos) {
        if (rp < min_pass2_rp && !out->sideband.reg_renumber.contains(rp) &&
            !reg_equiv_pseudos.contains(rp)) {
          max_unalloc_pass1_rp = std::max(max_unalloc_pass1_rp, rp);
        }
      }
      for (size_t idx = 0; idx < spill_outcome->phantom_pseudos.size(); ++idx) {
        const int ph = spill_outcome->phantom_pseudos[idx];
        if (ph > max_unalloc_pass1_rp) {
          pass2_ph_idx = idx;
          pass2_has_interior_phantom = (ph < max_unalloc_non_equiv_rp);
          break;
        }
      }
    }
    const bool contradicted =
        has_unused_caller_saved_peer(op_hr, op_nw) ||
        (reg_equiv_pseudos.contains(op) && has_strictly_cheaper_non_spill_peer(op_hr, op_nw)) ||
        pass2_has_interior_phantom;
    if (!all_op_proven || !contradicted) {
      continue;
    }
    const bool op_allocates_no_slot = reg_equiv_pseudos.contains(op) && !op_is_pass2;
    if (op_allocates_no_slot || spill_outcome->phantom_pseudos.empty()) {
      erase_op_and_update_refs(op, op_hr, op_nw);
      continue;
    }
    size_t ph_idx = 0;
    if (op_is_pass2) {
      if (!pass2_ph_idx.has_value()) {
        continue;
      }
      ph_idx = *pass2_ph_idx;
    }
    const int p_ph = spill_outcome->phantom_pseudos[ph_idx];
    // Collect earlier unallocated pseudos of the same `reload` slot-allocation
    // pass (`reload1.c:657` non-`REG_EQUIV` pass vs `reload1.c:852-882`
    // non-addressable `REG_EQUIV (MEM)` fallback pass) that must precede `op`.
    // Pseudos already `< op` stay fixed; pseudos `> op` are remapped into free
    // regnos strictly between the highest fixed lower pseudo and `op`.
    int lower_bound = kFirstPseudoRegister + 4;
    std::vector<int> earlier_spills_to_remap;
    for (int rp : spill_outcome->reconstructed_pseudos) {
      if (rp >= p_ph || out->sideband.reg_renumber.contains(rp)) {
        continue;
      }
      const bool rp_same_pass =
          op_is_pass2 ? is_pass2_equiv_slot(rp) : !reg_equiv_pseudos.contains(rp);
      if (!rp_same_pass) {
        continue;
      }
      if (rp < op) {
        lower_bound = std::max(lower_bound, rp + 1);
      } else if (rp > op) {
        earlier_spills_to_remap.push_back(rp);
      }
    }
    std::sort(earlier_spills_to_remap.begin(), earlier_spills_to_remap.end());
    std::vector<int> free_below_op;
    // Start at `lower_bound` (>= `FIRST_PSEUDO_REGISTER + 4` = 72, skipping
    // virtual registers `68..71`, `rtl.h:892-918`).
    for (int cand = lower_bound; cand < op && free_below_op.size() < earlier_spills_to_remap.size();
         ++cand) {
      if (!all_mentioned_pseudos.contains(cand) && !out->sideband.reg_renumber.contains(cand) &&
          !spill_outcome->reconstructed_pseudos.contains(cand)) {
        free_below_op.push_back(cand);
      }
    }
    if (free_below_op.size() == earlier_spills_to_remap.size()) {
      erase_op_and_update_refs(op, op_hr, op_nw);
      absl::btree_map<int, int> remap;
      for (size_t k = 0; k < earlier_spills_to_remap.size(); ++k) {
        remap[earlier_spills_to_remap[k]] = free_below_op[k];
        all_mentioned_pseudos.insert(free_below_op[k]);
      }
      if (!remap.empty()) {
        for (auto& blk_insns : *all_parsed_blocks) {
          for (RtlPatternAndNotes& insn : blk_insns) {
            insn.RewriteRegs([&](RtlExpr& reg) {
              if (reg.IsPseudoReg()) {
                if (const auto mit = remap.find(reg.RegNo()); mit != remap.end()) {
                  reg.SetRegNo(mit->second);
                }
              }
            });
          }
        }
        for (const auto& [old_p, new_p] : remap) {
          if (spill_outcome->reconstructed_pseudos.erase(old_p) > 0) {
            spill_outcome->reconstructed_pseudos.insert(new_p);
          }
          if (target_note_pseudos != nullptr && target_note_pseudos->erase(old_p) > 0) {
            target_note_pseudos->insert(new_p);
          }
          if (reg_equiv_pseudos.erase(old_p) > 0) {
            reg_equiv_pseudos.insert(new_p);
          }
          if (const auto em_it = reg_equiv_mem_by_pseudo.find(old_p);
              em_it != reg_equiv_mem_by_pseudo.end()) {
            RtlExpr moved_mem = std::move(em_it->second);
            reg_equiv_mem_by_pseudo.erase(em_it);
            reg_equiv_mem_by_pseudo[new_p] = std::move(moved_mem);
          }
        }
      }
      const size_t total_ph = spill_outcome->phantom_pseudos.size();
      const bool was_trailing = (spill_outcome->trailing_phantom_count > 0 &&
                                 ph_idx >= total_ph - spill_outcome->trailing_phantom_count);
      spill_outcome->phantom_pseudos.erase(spill_outcome->phantom_pseudos.begin() +
                                           static_cast<ptrdiff_t>(ph_idx));
      if (was_trailing) {
        --spill_outcome->trailing_phantom_count;
      }
      spill_outcome->reconstructed_pseudos.insert(op);
    } else if (!all_mentioned_pseudos.contains(p_ph) &&
               !out->sideband.reg_renumber.contains(p_ph) &&
               !spill_outcome->reconstructed_pseudos.contains(p_ph)) {
      // Mirrors `reload1.c:657-658, 852-882`: when no free regno strictly
      // below `op` exists to relocate earlier same-pass spilled pseudos, remap
      // `op` directly into the unreferenced phantom regno `p_ph` so `reload`'s
      // ascending regno scan allocates `p_ph` in its exact original slot order.
      erase_op_and_update_refs(op, op_hr, op_nw);
      for (auto& blk_insns : *all_parsed_blocks) {
        for (RtlPatternAndNotes& insn : blk_insns) {
          insn.RewriteRegs([&](RtlExpr& reg) {
            if (reg.IsPseudoReg() && reg.RegNo() == op) {
              reg.SetRegNo(p_ph);
            }
          });
        }
      }
      for (int& ptr_p : out->sideband.pointer_regnos) {
        if (ptr_p == op) {
          ptr_p = p_ph;
        }
      }
      out->sideband.max_regno = std::max(out->sideband.max_regno, p_ph + 1);
      all_mentioned_pseudos.erase(op);
      all_mentioned_pseudos.insert(p_ph);
      if (target_note_pseudos != nullptr && target_note_pseudos->erase(op) > 0) {
        target_note_pseudos->insert(p_ph);
      }
      if (reg_equiv_pseudos.erase(op) > 0) {
        reg_equiv_pseudos.insert(p_ph);
      }
      if (const auto em_it = reg_equiv_mem_by_pseudo.find(op);
          em_it != reg_equiv_mem_by_pseudo.end()) {
        RtlExpr moved_mem = std::move(em_it->second);
        reg_equiv_mem_by_pseudo.erase(em_it);
        reg_equiv_mem_by_pseudo[p_ph] = std::move(moved_mem);
      }
      if (const auto r_it = pseudo_ref_count.find(op); r_it != pseudo_ref_count.end()) {
        pseudo_ref_count[p_ph] = r_it->second;
        pseudo_ref_count.erase(r_it);
      }
      if (const auto m_it = pseudo_widest_mode.find(op); m_it != pseudo_widest_mode.end()) {
        pseudo_widest_mode[p_ph] = m_it->second;
        pseudo_widest_mode.erase(m_it);
      }
      const size_t total_ph = spill_outcome->phantom_pseudos.size();
      const bool was_trailing = (spill_outcome->trailing_phantom_count > 0 &&
                                 ph_idx >= total_ph - spill_outcome->trailing_phantom_count);
      spill_outcome->phantom_pseudos.erase(spill_outcome->phantom_pseudos.begin() +
                                           static_cast<ptrdiff_t>(ph_idx));
      if (was_trailing) {
        --spill_outcome->trailing_phantom_count;
      }
      spill_outcome->reconstructed_pseudos.insert(p_ph);
    }
  }
}

// Mirrors `loop.c:433-438` (`loop_optimize` scanning nested loops innermost to
// outermost so loop-invariant constants hoist out of every enclosing loop):
// returns true if block `b` belongs to a CFG cycle (strongly connected
// component with a self-reachable path via `successors` / `addr_vec_targets`),
// and if that outermost SCC has a single external entry predecessor `p` (strictly
// dominating the SCC via normal `successors` edges, never `addr_vec_targets`)
// whose end is safe to insert a hoisted `REG_EQUIV` definition before its
// terminator, sets `*out_preheader = p`.
bool IsBlockInCfgCycle(const std::vector<RtlBasicBlock>& rpo_blocks, size_t b,
                       const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks,
                       std::optional<size_t>* out_preheader) {
  if (out_preheader != nullptr) *out_preheader = std::nullopt;
  const size_t n = rpo_blocks.size();
  if (b >= n) return false;
  std::vector<uint8_t> fwd_vis(n, 0);
  std::vector<size_t> q;
  auto push_fwd = [&](size_t u) {
    for (size_t s : rpo_blocks[u].successors) {
      if (s < n && !fwd_vis[s]) {
        fwd_vis[s] = 1;
        q.push_back(s);
      }
    }
    for (size_t s : rpo_blocks[u].addr_vec_targets) {
      if (s < n && !fwd_vis[s]) {
        fwd_vis[s] = 1;
        q.push_back(s);
      }
    }
  };
  push_fwd(b);
  bool in_cycle = false;
  for (size_t head = 0; head < q.size(); ++head) {
    if (q[head] == b) in_cycle = true;
    push_fwd(q[head]);
  }
  if (!in_cycle) return false;
  if (out_preheader == nullptr || b == 0) return true;

  std::vector<std::vector<size_t>> rev_edges(n);
  for (size_t u = 0; u < n; ++u) {
    for (size_t s : rpo_blocks[u].successors) {
      if (s < n) rev_edges[s].push_back(u);
    }
    for (size_t s : rpo_blocks[u].addr_vec_targets) {
      if (s < n) rev_edges[s].push_back(u);
    }
  }
  std::vector<uint8_t> bwd_vis(n, 0);
  q.clear();
  bwd_vis[b] = 1;
  q.push_back(b);
  for (size_t head = 0; head < q.size(); ++head) {
    for (size_t p : rev_edges[q[head]]) {
      if (!bwd_vis[p]) {
        bwd_vis[p] = 1;
        q.push_back(p);
      }
    }
  }
  std::vector<uint8_t> in_scc(n, 0);
  for (size_t u = 0; u < n; ++u) {
    if (fwd_vis[u] && bwd_vis[u]) in_scc[u] = 1;
  }
  if (in_scc[0]) return true;

  std::optional<size_t> pre_b;
  std::optional<size_t> entry_h;
  for (size_t p = 0; p < n; ++p) {
    if (in_scc[p]) continue;
    for (size_t s : rpo_blocks[p].addr_vec_targets) {
      if (s < n && in_scc[s]) return true;
    }
    for (size_t s : rpo_blocks[p].successors) {
      if (s >= n || !in_scc[s]) continue;
      if (p >= s) return true;
      if (pre_b.has_value() && *pre_b != p) return true;
      if (entry_h.has_value() && *entry_h != s) return true;
      pre_b = p;
      entry_h = s;
    }
  }
  if (!pre_b.has_value() || *pre_b >= all_parsed_blocks.size()) {
    return true;
  }
  const auto& pre_insns = all_parsed_blocks[*pre_b];
  if (rpo_blocks[*pre_b].successors.size() == 1) {
    if (pre_insns.empty() || !IsControlFlowBoundaryPattern(pre_insns.back().pattern)) {
      *out_preheader = pre_b;
    }
  } else if (!pre_insns.empty() && IsConditionalJumpPattern(pre_insns.back().pattern)) {
    *out_preheader = pre_b;
  }
  return true;
}

void CollectPatternPseudosAndEquivMems(
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks,
    absl::btree_set<int>* pattern_pseudos, absl::btree_set<std::string>* proven_equiv_mem_exprs,
    int* max_reg) {
  for (const auto& blk_insns : all_parsed_blocks) {
    for (const RtlPatternAndNotes& insn : blk_insns) {
      insn.pattern.Visit([&](const RtlExpr& node) {
        if (node.IsPseudoReg()) {
          pattern_pseudos->insert(node.RegNo());
          *max_reg = std::max(*max_reg, node.RegNo());
        }
      });
      for (const RtlRegNote& note : insn.reg_notes) {
        if (note.kind == RtlMachineMode::kRegDead && note.datum.op == RtlOp::kMem &&
            !note.datum.flags.volatil) {
          proven_equiv_mem_exprs->insert(note.datum.ToSexprString());
        }
        note.datum.Visit([&](const RtlExpr& node) {
          if (node.IsPseudoReg()) *max_reg = std::max(*max_reg, node.RegNo());
        });
      }
    }
  }
}

void InsertPreheaderEquivDefs(
    std::vector<std::pair<size_t, RtlPatternAndNotes>>* preheader_inserts,
    std::vector<std::vector<RtlPatternAndNotes>>* all_parsed_blocks,
    absl::btree_map<size_t, absl::btree_set<int>>* reconstructed_equiv_by_block) {
  for (auto& [pre_b, def_pn] : *preheader_inserts) {
    if (pre_b >= all_parsed_blocks->size()) continue;
    if (reconstructed_equiv_by_block != nullptr && def_pn.pattern.op == RtlOp::kSet &&
        def_pn.pattern.children.size() == 2 && def_pn.pattern.children[0].IsPseudoReg()) {
      (*reconstructed_equiv_by_block)[pre_b].insert(def_pn.pattern.children[0].RegNo());
    }
    auto& pre_insns = (*all_parsed_blocks)[pre_b];
    size_t ins_pos = pre_insns.size();
    while (ins_pos > 0 && (IsConditionalJumpPattern(pre_insns[ins_pos - 1].pattern) ||
                           pre_insns[ins_pos - 1].pattern.op == RtlOp::kNote)) {
      --ins_pos;
    }
    pre_insns.insert(pre_insns.begin() + static_cast<ptrdiff_t>(ins_pos), std::move(def_pn));
  }
}

struct RegEquivConsumerNoteInfo {
  int orphan_pseudo = -1;
  int delete_output_orphan = -1;
  bool has_matching_mem_dead = false;
  bool has_rel_reg_dead = false;
};

RegEquivConsumerNoteInfo ScanRegEquivConsumerDeadNotes(
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks,
    const std::vector<std::pair<size_t, size_t>>& consumers, RtlMachineMode dst_mode, int r_rel,
    int hr, bool is_const_equiv, bool is_mem, const std::string& src_str,
    const absl::btree_set<int>& pattern_pseudos, const absl::btree_set<int>& claimed_orphan_pseudos,
    const absl::flat_hash_map<int, int>& reg_renumber) {
  RegEquivConsumerNoteInfo info;
  for (size_t ci = 0; ci < consumers.size(); ++ci) {
    const auto [cb, c_idx] = consumers[ci];
    const bool is_last = (ci + 1 == consumers.size());
    for (const RtlRegNote& note : all_parsed_blocks[cb][c_idx].reg_notes) {
      if (note.kind != RtlMachineMode::kRegDead) continue;
      if (note.datum.op == RtlOp::kReg && !note.datum.IsArgPointerReg() &&
          note.datum.RegNo() == r_rel) {
        info.has_rel_reg_dead = true;
      }
      if (note.datum.IsPseudoReg() && note.datum.mode == dst_mode) {
        const int np = note.datum.RegNo();
        if (!pattern_pseudos.contains(np) && !claimed_orphan_pseudos.contains(np)) {
          const auto ren_it = reg_renumber.find(np);
          if (is_const_equiv && info.orphan_pseudo < 0 && ren_it == reg_renumber.end()) {
            info.orphan_pseudo = np;
          } else if (info.delete_output_orphan < 0 && is_last && ren_it != reg_renumber.end() &&
                     ren_it->second == hr) {
            info.delete_output_orphan = np;
          }
        }
      } else if (is_mem && note.datum.op == RtlOp::kMem && note.datum.ToSexprString() == src_str) {
        info.has_matching_mem_dead = true;
      }
    }
  }
  return info;
}

bool TryFoldConstIntRmwSpilledConsumer(size_t def_idx, size_t consumer_idx, int r_rel,
                                       bool is_scratch_pseudo, RtlMachineMode dst_mode,
                                       std::vector<RtlPatternAndNotes>* insns,
                                       RtlControlFlowGraph* out,
                                       absl::flat_hash_set<int>* folded_scratch_pseudos) {
  RtlPatternAndNotes& op_insn = (*insns)[consumer_idx];
  if (op_insn.pattern.op != RtlOp::kSet || op_insn.pattern.children.size() != 2 ||
      !op_insn.pattern.children[0].IsPseudoReg() || op_insn.pattern.children[0].mode != dst_mode) {
    return false;
  }
  const int p_dst = op_insn.pattern.children[0].RegNo();
  const auto ren_it = out->sideband.reg_renumber.find(p_dst);
  const bool dst_is_unallocated =
      (ren_it == out->sideband.reg_renumber.end() || ren_it->second < 0);
  if (!dst_is_unallocated || op_insn.pattern.children[1].ContainsReg(p_dst)) {
    return false;
  }
  RtlExpr probe = op_insn.pattern.children[1];
  const RtlExpr p_dst_expr = RtlExpr::MakeReg(dst_mode, p_dst);
  if (!ReplaceRegInExpr(&probe, r_rel, dst_mode, p_dst_expr)) {
    return false;
  }
  (*insns)[def_idx].pattern.children[0] = p_dst_expr;
  op_insn.pattern.children[1] = std::move(probe);
  RemoveDeadOrUnusedNotesForReg(&op_insn.reg_notes, r_rel);
  if (is_scratch_pseudo) {
    out->sideband.reg_renumber.erase(r_rel);
    if (folded_scratch_pseudos != nullptr) {
      folded_scratch_pseudos->insert(r_rel);
    }
  }
  return true;
}

// Mirrors `reload1.c:546-585, 852-882` and `config/mips/mips.h:2284-2353`: at
// `-O0`, `reload` rematerializes an unallocated `REG_EQUIV (mem ...)` pseudo
// into a proven spill reg only when `src` is a non-volatile non-local-frame
// `MEM` whose address is `CONSTANT_P`, `REG`, or `PLUS(REG, CONSTANT_P)` with
// no nested `MEM` and whose base register (if any) is an allocated
// call-preserved hard reg unmodified across `[*last_call_idx, def_idx)`.
bool CanFoldO0SpilledNonImmutableMemEquiv(const RtlExpr& src, size_t def_idx,
                                          const std::optional<size_t>& last_call_idx,
                                          bool frame_pointer_needed,
                                          const MipsReloadFrameLayout& layout,
                                          const std::vector<RtlPatternAndNotes>& insns,
                                          const absl::flat_hash_map<int, int>& reg_renumber) {
  if (!last_call_idx.has_value() || src.op != RtlOp::kMem || src.children.size() != 1 ||
      src.flags.volatil) {
    return false;
  }
  if (auto off = ExtractMipsStackSlotOffset(src.children[0], frame_pointer_needed, 0);
      off.has_value() && *off < layout.post_reload_tsize) {
    return false;
  }
  auto is_preserved_hr = [](int r) {
    return r == 28 || r == kStackPointerRegnum || r == kFramePointerRegnum || (r >= 16 && r <= 23);
  };
  auto is_const_addr = [](const RtlExpr& e) {
    return e.op == RtlOp::kConstInt || e.op == RtlOp::kConstDouble || e.op == RtlOp::kSymbolRef ||
           e.op == RtlOp::kLabelRef || e.op == RtlOp::kConst;
  };
  const RtlExpr& addr = src.children[0];
  const RtlExpr* base_reg = nullptr;
  if (addr.op == RtlOp::kReg) {
    base_reg = &addr;
  } else if (addr.op == RtlOp::kPlus && addr.children.size() == 2) {
    if (addr.children[0].op == RtlOp::kReg && is_const_addr(addr.children[1])) {
      base_reg = &addr.children[0];
    } else if (addr.children[1].op == RtlOp::kReg && is_const_addr(addr.children[0])) {
      base_reg = &addr.children[1];
    } else {
      return false;
    }
  } else if (!is_const_addr(addr)) {
    return false;
  }
  if (base_reg != nullptr && !base_reg->IsArgPointerReg()) {
    const int r = base_reg->RegNo(), hr = EffectiveHardReg(r, reg_renumber);
    if (hr < 0 || !is_preserved_hr(hr)) {
      return false;
    }
    for (size_t k = *last_call_idx; k < def_idx; ++k) {
      if (InsnWritesOrClobbersRegOrEffHr(insns[k].pattern, reg_renumber, layout.gp64, layout.fp64,
                                         r, hr)) {
        return false;
      }
    }
  }
  return true;
}

bool IsImmutableRegEquivMem(const RtlExpr& mem, const MipsReloadFrameLayout& layout,
                            bool frame_pointer_needed) {
  if (mem.op != RtlOp::kMem || mem.children.size() != 1) {
    return false;
  }
  if (mem.flags.unchanging) {
    return true;
  }
  const std::optional<int64_t> off =
      ExtractMipsStackSlotOffset(mem.children[0], frame_pointer_needed, 0);
  return off.has_value() && *off >= layout.post_reload_tsize;
}

bool IsIntScalarRegEquivMode(RtlMachineMode mode) {
  return mode == RtlMachineMode::kQI || mode == RtlMachineMode::kHI ||
         mode == RtlMachineMode::kSI || mode == RtlMachineMode::kDI;
}

struct RegEquivReloadCandidate {
  bool has_def_notes = false;
  bool is_fp_mode = false;
  int r_rel = -1;
  bool is_scratch_pseudo = false;
  int hr = -1;
  int nw = 1;
  bool is_const_int = false;
  bool is_sym_const_ref = false;
  bool is_const_equiv = false;
  bool is_mem = false;
  bool is_imm_mem = false;
  bool is_delete_output_expr = false;
  bool is_proven_spill = false;
  bool is_dead_no_note_loop_sym_ref_reload = false;
  std::vector<std::pair<size_t, size_t>> consumers;
  bool last_overwritten = false;
  std::string src_str;
  RegEquivConsumerNoteInfo note_info;
  int delete_output_orphan = -1;
  bool is_proven_equiv_mem = false;
  bool post_alter_delete_output_expr = false;
};

bool AreRegEquivConsumersReplaceable(
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks,
    const std::vector<std::pair<size_t, size_t>>& consumers, int r_rel, RtlMachineMode mode,
    int max_reg) {
  const RtlExpr dummy = RtlExpr::MakeReg(mode, max_reg + 1);
  for (const auto& [cb, c_idx] : consumers) {
    RtlExpr probe = all_parsed_blocks[cb][c_idx].pattern;
    if (!ReplaceRegInEquivConsumerPattern(&probe, r_rel, mode, dummy)) {
      return false;
    }
  }
  return true;
}

// Shared candidate matcher for both `PreseedProvenSpillRegsFromRegEquivReloads`
// (`preseed_only = true`, requiring an independent spill proof) and
// `FoldSpilledRegEquivReloads` (`preseed_only = false`).
std::optional<RegEquivReloadCandidate> MatchRegEquivReloadCandidate(
    size_t b, size_t i, int opt_level, bool block_in_cycle, const MipsReloadFrameLayout& layout,
    bool frame_pointer_needed, const absl::flat_hash_map<int, PseudoUseSummary>& summaries,
    const absl::btree_set<int>& pattern_pseudos,
    const absl::btree_set<std::string>& proven_equiv_mem_exprs,
    const absl::btree_set<int>& claimed_orphan_pseudos, const std::vector<bool>& drop,
    const RtlControlFlowGraph& out,
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks,
    const absl::flat_hash_set<int>* proven_spill_regs, std::optional<size_t> last_call_idx,
    const std::vector<int>* phantom_pseudos, bool preseed_only,
    const absl::flat_hash_set<int>* reconstructed_spill_pseudos = nullptr) {
  const auto& insns = all_parsed_blocks[b];
  const bool has_def_notes = !insns[i].reg_notes.empty();
  if (has_def_notes &&
      std::any_of(insns[i].reg_notes.begin(), insns[i].reg_notes.end(),
                  [](const RtlRegNote& n) { return n.kind != RtlMachineMode::kRegDead; })) {
    return std::nullopt;
  }
  const RtlExpr& pat = insns[i].pattern;
  if (pat.op != RtlOp::kSet || pat.children.size() != 2) {
    return std::nullopt;
  }
  const RtlExpr& dst = pat.children[0];
  const RtlExpr& src = pat.children[1];
  // Mirrors `reload1.c:1917-1929`: spilled `REG_EQUIV (MEM)` pseudos in
  // `SF`/`DF` mode reload into an FPR spill register and leave a matching
  // `REG_DEAD (mem ...)` note on their dying consumer.
  const bool is_fp_mode = (dst.mode == RtlMachineMode::kSf || dst.mode == RtlMachineMode::kDf);
  if (dst.op != RtlOp::kReg || dst.IsArgPointerReg() || dst.flags.Any() ||
      (!IsIntScalarRegEquivMode(dst.mode) && !is_fp_mode)) {
    return std::nullopt;
  }
  const int r_rel = dst.RegNo();
  const bool is_scratch_pseudo = dst.IsPseudoReg();
  // Mirrors `reload1.c:2363-2400`: a pseudo already reconstructed from a stack
  // spill slot (including ranges split from a shared `spill_hard_reg` slot) is
  // the spilled pseudo itself, never a reload scratch register.
  if (is_scratch_pseudo && reconstructed_spill_pseudos != nullptr &&
      reconstructed_spill_pseudos->contains(r_rel)) {
    return std::nullopt;
  }
  const int hr = EffectiveHardReg(r_rel, out.sideband.reg_renumber);
  const bool valid_gpr = (hr >= 2 && hr < 32 && hr != 28 && hr != kStackPointerRegnum &&
                          hr != kFramePointerRegnum && hr != kReturnAddressRegnum);
  const bool valid_fpr = is_fp_mode && (hr >= 32 && hr < 64);
  if ((!is_fp_mode && !valid_gpr) || (is_fp_mode && !valid_fpr)) {
    return std::nullopt;
  }
  const bool is_const_int = (!is_fp_mode && src.op == RtlOp::kConstInt);
  const bool is_sym_const_ref =
      (!is_fp_mode && (src.op == RtlOp::kSymbolRef || src.op == RtlOp::kConst));
  const bool is_const_equiv =
      is_const_int || is_sym_const_ref || (!is_fp_mode && src.op == RtlOp::kLabelRef);
  const bool is_mem = (src.op == RtlOp::kMem && !src.flags.volatil && !src.ContainsReg(r_rel) &&
                       !src.ContainsReg(hr));
  const bool is_delete_output_expr = !is_const_equiv && !is_mem && opt_level > 0 &&
                                     !IsCallPattern(pat) && !src.ContainsReg(r_rel) &&
                                     !src.ContainsReg(hr);
  if (!is_const_equiv && !is_mem && !is_delete_output_expr) {
    return std::nullopt;
  }
  const bool is_imm_mem = is_mem && IsImmutableRegEquivMem(src, layout, frame_pointer_needed);
  if (opt_level > 0 && has_def_notes && is_imm_mem) {
    return std::nullopt;
  }
  const auto scratch_sum_it = is_scratch_pseudo ? summaries.find(r_rel) : summaries.end();
  const bool is_multi_block_fallthrough_imm_mem_scratch =
      is_scratch_pseudo && opt_level > 0 && !has_def_notes && is_imm_mem &&
      scratch_sum_it != summaries.end() && scratch_sum_it->second.multi_block &&
      scratch_sum_it->second.def_count == 1 && !scratch_sum_it->second.used_in_special_context &&
      out.sideband.reg_renumber.contains(r_rel);
  if (is_scratch_pseudo &&
      !IsSingleBlockScratchPseudo(r_rel, b, out.sideband.reg_renumber, summaries) &&
      !is_multi_block_fallthrough_imm_mem_scratch) {
    return std::nullopt;
  }
  const int nw = std::max(1, MipsHardRegNregs(hr, dst.mode, layout.gp64, layout.fp64));
  bool is_proven_spill = !preseed_only && proven_spill_regs != nullptr;
  if (is_proven_spill) {
    for (int w = 0; w < nw; ++w) {
      if (!proven_spill_regs->contains(hr + w)) {
        is_proven_spill = false;
        break;
      }
    }
  }

  // Scan forward for consumer(s) until `r_rel` is overwritten or dies.
  const RegEquivConsumerScan scan = ScanRegEquivReloadConsumers(
      b, i, opt_level, r_rel, hr, nw, is_scratch_pseudo, is_multi_block_fallthrough_imm_mem_scratch,
      is_const_equiv, is_mem, is_imm_mem, dst.mode, src, layout, all_parsed_blocks, out, summaries,
      drop);
  if (scan.invalid_consumer || !scan.closed || scan.consumers.empty()) {
    return std::nullopt;
  }
  const std::string src_str = is_mem ? src.ToSexprString() : "";
  const RegEquivConsumerNoteInfo note_info = ScanRegEquivConsumerDeadNotes(
      all_parsed_blocks, scan.consumers, dst.mode, r_rel, hr, is_const_equiv, is_mem, src_str,
      pattern_pseudos, claimed_orphan_pseudos, out.sideband.reg_renumber);
  const int orphan_pseudo = note_info.orphan_pseudo;
  int delete_output_orphan = note_info.delete_output_orphan;
  const bool has_matching_mem_dead = note_info.has_matching_mem_dead;
  const std::optional<int64_t> imm_stack_off =
      is_imm_mem ? ExtractMipsStackSlotOffset(src.children[0], frame_pointer_needed, 0)
                 : std::nullopt;
  // Mirrors `flow.c:2506-2515` vs `reload1.c:1917-1929, 5641-6150`: a bare
  // hard-reg load of an incoming stack argument (`off >= post_reload_tsize`)
  // emitted contiguously before its consumer with no `REG_NOTES` on the load
  // and no `REG_DEAD` on `hr` at its final non-overwriting consumer, while `hr`
  // is dead across all CFG exits, is a reload-emitted rematerialization of a
  // spilled `REG_EQUIV (mem [argp+...])` pseudo live across loop iterations.
  bool adjacent_to_first_consumer = !scan.consumers.empty() && scan.consumers.front().first == b;
  for (size_t m = i + 1; adjacent_to_first_consumer && m < scan.consumers.front().second; ++m) {
    if (drop[m]) continue;
    const RtlExpr& mp = insns[m].pattern;
    const bool mp_dst_ok =
        mp.IsSet() && mp.SetDest().IsReg() && !mp.SetDest().IsArgPointerReg() &&
        !mp.SetDest().flags.integrated &&
        (mp.SetDest().IsHardReg() ||
         (is_multi_block_fallthrough_imm_mem_scratch && mp.SetDest().IsPseudoReg()));
    if (!mp_dst_ok || mp.SetSrc().op != RtlOp::kMem || mp.SetSrc().flags.volatil) {
      adjacent_to_first_consumer = false;
    } else {
      const int m_hr = EffectiveHardReg(mp.SetDest().RegNo(), out.sideband.reg_renumber);
      if (m_hr < 0) {
        adjacent_to_first_consumer = false;
      } else {
        const int m_nw =
            std::max(1, MipsHardRegNregs(m_hr, mp.SetDest().mode, layout.gp64, layout.fp64));
        adjacent_to_first_consumer = (m_hr + m_nw <= hr || hr + nw <= m_hr);
      }
    }
  }
  const auto [last_cb, last_ci] = scan.consumers.back();
  const bool hr_dead_after_last_consumer = IsHardRegRangeDeadAfterInsn(
      all_parsed_blocks, out.rpo_blocks, last_cb, all_parsed_blocks[last_cb], last_ci,
      last_cb == b ? &drop : nullptr, hr, nw, out.sideband.reg_renumber, layout.gp64, layout.fp64,
      /*check_implicit_return_regs=*/true);
  const bool is_dead_no_note_incoming_arg_reload =
      opt_level > 0 && (!is_scratch_pseudo || is_multi_block_fallthrough_imm_mem_scratch) &&
      !has_def_notes && imm_stack_off.has_value() && *imm_stack_off >= layout.post_reload_tsize &&
      !scan.last_overwritten && !note_info.has_rel_reg_dead && adjacent_to_first_consumer &&
      hr_dead_after_last_consumer;
  // Mirrors `loop.c` (`move_movables`, `CONSTANT_P`) + `flow.c:2506-2515` vs
  // `reload1.c:546-585, 1917-1929`: a note-less bare hard-reg load of a
  // `symbol_ref`/`const` inside a loop cycle consumed contiguously without
  // `REG_DEAD hr` (while `hr` is dead across all CFG exits) is a reload
  // rematerialization of a loop-hoisted spilled `REG_EQUIV (symbol_ref/const)`.
  const bool is_dead_no_note_loop_sym_ref_reload =
      opt_level > 0 && is_sym_const_ref && block_in_cycle && !is_scratch_pseudo && !has_def_notes &&
      !scan.last_overwritten && !note_info.has_rel_reg_dead && adjacent_to_first_consumer &&
      hr_dead_after_last_consumer;
  const bool is_proven_equiv_mem = is_imm_mem && (proven_equiv_mem_exprs.contains(src_str) ||
                                                  is_dead_no_note_incoming_arg_reload);
  if (has_matching_mem_dead || is_proven_equiv_mem || is_imm_mem) {
    delete_output_orphan = -1;
  }
  const bool post_alter_delete_output_expr =
      !preseed_only && is_delete_output_expr && delete_output_orphan < 0 && !is_scratch_pseudo &&
      is_proven_spill && !scan.last_overwritten && last_cb == b && phantom_pseudos != nullptr &&
      !phantom_pseudos->empty() &&
      std::any_of(insns[last_ci].reg_notes.begin(), insns[last_ci].reg_notes.end(),
                  [&](const RtlRegNote& note) {
                    return note.kind == RtlMachineMode::kRegDead && note.datum.IsHardReg() &&
                           note.datum.RegNo() == hr && note.datum.mode == dst.mode;
                  });
  if (is_delete_output_expr && delete_output_orphan < 0 && !post_alter_delete_output_expr) {
    return std::nullopt;
  }
  const bool hoistable_proven_sym_ref = is_sym_const_ref && is_proven_spill && block_in_cycle &&
                                        !note_info.has_rel_reg_dead && !is_scratch_pseudo &&
                                        !has_def_notes;
  if (is_const_equiv && !is_const_int && orphan_pseudo < 0 && delete_output_orphan < 0 &&
      !is_dead_no_note_loop_sym_ref_reload && !hoistable_proven_sym_ref) {
    return std::nullopt;
  }
  const bool o0_non_imm_mem_equiv =
      (!preseed_only && opt_level <= 0 && is_proven_spill && is_mem && !is_imm_mem &&
       CanFoldO0SpilledNonImmutableMemEquiv(src, i, last_call_idx, frame_pointer_needed, layout,
                                            insns, out.sideband.reg_renumber));
  if (opt_level <= 0 &&
      (!is_proven_spill || (!is_const_int && !(is_mem && (is_imm_mem || o0_non_imm_mem_equiv))))) {
    return std::nullopt;
  }
  if (has_def_notes &&
      (opt_level <= 0 || (delete_output_orphan < 0 && !post_alter_delete_output_expr))) {
    return std::nullopt;
  }
  if (is_fp_mode && opt_level > 0 && !has_matching_mem_dead && !is_proven_equiv_mem) {
    return std::nullopt;
  }
  if (!is_proven_spill && orphan_pseudo < 0 && delete_output_orphan < 0 && !has_matching_mem_dead &&
      !is_proven_equiv_mem && !is_dead_no_note_loop_sym_ref_reload) {
    return std::nullopt;
  }

  RegEquivReloadCandidate cand;
  cand.has_def_notes = has_def_notes;
  cand.is_fp_mode = is_fp_mode;
  cand.r_rel = r_rel;
  cand.is_scratch_pseudo = is_scratch_pseudo;
  cand.hr = hr;
  cand.nw = nw;
  cand.is_const_int = is_const_int;
  cand.is_sym_const_ref = is_sym_const_ref;
  cand.is_const_equiv = is_const_equiv;
  cand.is_mem = is_mem;
  cand.is_imm_mem = is_imm_mem;
  cand.is_delete_output_expr = is_delete_output_expr;
  cand.is_proven_spill = is_proven_spill;
  cand.is_dead_no_note_loop_sym_ref_reload = is_dead_no_note_loop_sym_ref_reload;
  cand.consumers = scan.consumers;
  cand.last_overwritten = scan.last_overwritten;
  cand.src_str = src_str;
  cand.note_info = note_info;
  cand.delete_output_orphan = delete_output_orphan;
  cand.is_proven_equiv_mem = is_proven_equiv_mem;
  cand.post_alter_delete_output_expr = post_alter_delete_output_expr;
  return cand;
}

// Mirrors `reload1.c:171, 2229, 1844-1890, 1917-1929, 5926-5931, 6929-6974`:
// `spill_regs[]` is function-global across all basic blocks, so a spill
// register proven in block `b2` via `REG_DEAD (mem ...)`, `orphan_pseudo`,
// `delete_output_orphan`, or `proven_equiv_mem_exprs` is equally valid for
// rematerialized `REG_EQUIV (const_int C)` reloads in earlier blocks `b1 < b2`.
void PreseedProvenSpillRegsFromRegEquivReloads(
    int opt_level, const MipsReloadFrameLayout& layout, bool frame_pointer_needed,
    const absl::flat_hash_map<int, PseudoUseSummary>& summaries,
    const absl::btree_set<int>& pattern_pseudos,
    const absl::btree_set<std::string>& proven_equiv_mem_exprs, int max_reg,
    const RtlControlFlowGraph& out,
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks,
    absl::flat_hash_set<int>* proven_spill_regs) {
  if (opt_level <= 0 || proven_spill_regs == nullptr) {
    return;
  }
  const absl::btree_set<int> empty_claimed;
  for (size_t b = 0; b < all_parsed_blocks.size(); ++b) {
    const auto& insns = all_parsed_blocks[b];
    if (insns.size() < 2) {
      continue;
    }
    const std::vector<bool> empty_drop(insns.size(), false);
    const bool block_in_cycle =
        (b > 0) && IsBlockInCfgCycle(out.rpo_blocks, b, all_parsed_blocks, /*preheader=*/nullptr);
    for (size_t i = 0; i + 1 < insns.size(); ++i) {
      const std::optional<RegEquivReloadCandidate> cand = MatchRegEquivReloadCandidate(
          b, i, opt_level, block_in_cycle, layout, frame_pointer_needed, summaries, pattern_pseudos,
          proven_equiv_mem_exprs, empty_claimed, empty_drop, out, all_parsed_blocks,
          /*proven_spill_regs=*/nullptr, /*last_call_idx=*/std::nullopt,
          /*phantom_pseudos=*/nullptr, /*preseed_only=*/true);
      if (!cand.has_value()) {
        continue;
      }
      const RtlMachineMode dst_mode = insns[i].pattern.children[0].mode;
      if (!AreRegEquivConsumersReplaceable(all_parsed_blocks, cand->consumers, cand->r_rel,
                                           dst_mode, max_reg)) {
        continue;
      }
      for (int w = 0; w < cand->nw; ++w) {
        proven_spill_regs->insert(cand->hr + w);
      }
    }
  }
}

// Mirrors `reload1.c:1980-1988`: when `reload` mutated a spilled
// `REG_EQUIV (MEM)` pseudo `p` in place (`regno_reg_rtx[p] = equiv_mem`),
// nested occurrences of `p` inside another insn's `REG_EQUIV`/`REG_EQUAL`
// `MEM` address became nested `MEM`s `(mem (plus (mem ...) off))`. Restore
// matching nested `MEM` bases inside `pn` back to `p_expr` without touching
// top-level `REG_EQUIV` datums.
void RewriteNestedEquivMemNotesInInsn(RtlPatternAndNotes* pn, const RtlExpr& mem_src,
                                      const RtlExpr& p_expr) {
  for (RtlRegNote& note : pn->reg_notes) {
    if ((note.kind != RtlMachineMode::kRegEquiv && note.kind != RtlMachineMode::kRegEqual) ||
        note.datum.op != RtlOp::kMem || note.datum.children.size() != 1) {
      continue;
    }
    note.datum.children[0].Mutate([&](RtlExpr& sub) {
      if (sub.op == RtlOp::kMem && sub == mem_src) {
        sub = p_expr;
      }
    });
  }
}

// Mirrors `reload1.c:2915-2955` (`eliminate_regs` on `SUBREG` of spilled `DI`
// `REG_EQUIV (MEM)` pseudos): collects `DImode` incoming stack-argument `MEM`
// slots (`off >= post_reload_tsize`) so word-0/word-1 `SImode` reloads of the
// same incoming argument unify onto a single `DImode` `REG_EQUIV` pseudo via
// `(subreg:SI (reg:DI p) 0/1)` rather than splitting into disjoint `SImode`
// pseudos.
absl::btree_map<int64_t, RtlExpr> CollectDiIncomingArgEquivMems(
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks,
    const MipsReloadFrameLayout& layout, bool frame_pointer_needed) {
  absl::btree_map<int64_t, RtlExpr> di_mems;
  for (const auto& blk_insns : all_parsed_blocks) {
    for (const RtlPatternAndNotes& pn : blk_insns) {
      pn.pattern.Visit([&](const RtlExpr& n) {
        if (n.op == RtlOp::kMem && n.mode == RtlMachineMode::kDI && !n.flags.volatil &&
            n.children.size() == 1) {
          if (const std::optional<int64_t> off =
                  ExtractMipsStackSlotOffset(n.children[0], frame_pointer_needed, 0);
              off.has_value() && *off >= layout.post_reload_tsize) {
            di_mems.try_emplace(*off, n);
          }
        }
      });
    }
  }
  return di_mems;
}

// Mirrors `reload1.c:2928-2934`: drops `(use (mem:DI ...))` markers synthesized
// by `eliminate_regs` before reloading a `SUBREG` of a spilled `DImode`
// incoming-argument `REG_EQUIV (MEM)` pseudo once that pseudo is reconstructed.
void DropReloadSynthesizedUseDiEquivMems(
    const absl::btree_map<int64_t, RtlExpr>& di_incoming_arg_mems,
    const absl::btree_set<int64_t>& reconstructed_di_arg_offsets, bool frame_pointer_needed,
    std::vector<std::vector<RtlPatternAndNotes>>* all_parsed_blocks) {
  if (reconstructed_di_arg_offsets.empty()) {
    return;
  }
  for (auto& blk_insns : *all_parsed_blocks) {
    blk_insns.erase(std::remove_if(blk_insns.begin(), blk_insns.end(),
                                   [&](const RtlPatternAndNotes& pn) {
                                     if (pn.pattern.op != RtlOp::kUse ||
                                         pn.pattern.children.size() != 1 || !pn.reg_notes.empty()) {
                                       return false;
                                     }
                                     const RtlExpr& u = pn.pattern.children[0];
                                     if (u.op != RtlOp::kMem || u.mode != RtlMachineMode::kDI ||
                                         u.children.size() != 1) {
                                       return false;
                                     }
                                     const std::optional<int64_t> off = ExtractMipsStackSlotOffset(
                                         u.children[0], frame_pointer_needed, 0);
                                     return off.has_value() &&
                                            reconstructed_di_arg_offsets.contains(*off) &&
                                            di_incoming_arg_mems.contains(*off);
                                   }),
                    blk_insns.end());
  }
}

void RewriteRegEquivFoldedConsumers(
    const std::vector<std::pair<size_t, size_t>>& consumers, int r_rel, RtlMachineMode dst_mode,
    const RtlExpr& p_reg_expr, const RtlExpr& p_expr, bool last_overwritten, bool is_mem,
    bool has_matching_mem_dead, const std::optional<int>& subreg_word, const std::string& src_str,
    const std::string& def_src_str,
    std::vector<std::vector<RtlPatternAndNotes>>* all_parsed_blocks) {
  for (size_t ci = 0; ci < consumers.size(); ++ci) {
    const auto [cb, c_idx] = consumers[ci];
    RtlPatternAndNotes& op_insn = (*all_parsed_blocks)[cb][c_idx];
    ReplaceRegInEquivConsumerPattern(&op_insn.pattern, r_rel, dst_mode, p_expr);
    const bool is_last = (ci + 1 == consumers.size());
    if (!is_last || !last_overwritten) {
      // Mirrors `reload.c:4550` / `reload1.c:6257`: a non-earlyclobber
      // `PARALLEL` `(clobber (reg r_rel))` may share the dying input reload
      // hard register `r_rel`; preserve its `REG_UNUSED` note so
      // `RestoreParallelScratchClobbers` can lift the clobber pseudo.
      const bool still_clobbers_rel =
          op_insn.pattern.op == RtlOp::kParallel &&
          std::any_of(
              op_insn.pattern.children.begin(), op_insn.pattern.children.end(),
              [&](const RtlExpr& ch) { return ch.op == RtlOp::kClobber && ch.ContainsReg(r_rel); });
      if (still_clobbers_rel) {
        op_insn.reg_notes.erase(std::remove_if(op_insn.reg_notes.begin(), op_insn.reg_notes.end(),
                                               [&](const RtlRegNote& n) {
                                                 return n.kind == RtlMachineMode::kRegDead &&
                                                        n.datum.op == RtlOp::kReg &&
                                                        !n.datum.IsArgPointerReg() &&
                                                        n.datum.RegNo() == r_rel;
                                               }),
                                op_insn.reg_notes.end());
      } else {
        RemoveDeadOrUnusedNotesForReg(&op_insn.reg_notes, r_rel);
      }
    }
    if (is_mem) {
      for (RtlRegNote& note : op_insn.reg_notes) {
        if (note.kind == RtlMachineMode::kRegDead && note.datum.op == RtlOp::kMem) {
          const std::string note_str = note.datum.ToSexprString();
          if (has_matching_mem_dead && note_str == src_str) {
            note.datum = p_reg_expr;
          } else if (subreg_word.has_value() && note_str == def_src_str) {
            note.datum = p_reg_expr;
          }
        }
      }
    }
  }
}

// Mirrors `sched.c:398-439` (`init_alias_analysis`, invoked by
// `local-alloc.c:956`): builds `RegFacts` (`reg_known_value` /
// `reg_known_equiv_p`) for `sched_model::TrueDependence`.
sched_model::RegFacts BuildRegEquivAliasFacts(
    bool frame_pointer_needed, int max_reg,
    const absl::flat_hash_map<int, PseudoUseSummary>& summaries,
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks) {
  sched_model::RegFacts facts;
  facts.frame_pointer_needed = frame_pointer_needed;
  facts.max_reg_num = std::max(kFirstPseudoRegister, max_reg + 1);
  for (const auto& blk_insns : all_parsed_blocks) {
    for (const RtlPatternAndNotes& pn : blk_insns) {
      if (pn.pattern.op != RtlOp::kSet || pn.pattern.children.size() != 2 ||
          !pn.pattern.children[0].IsPseudoReg()) {
        continue;
      }
      const int regno = pn.pattern.children[0].RegNo();
      const auto sit = summaries.find(regno);
      const int n_sets = (sit != summaries.end()) ? sit->second.def_count : 0;
      const RtlRegNote* chosen = nullptr;
      for (const RtlRegNote& note : pn.reg_notes) {
        if (note.kind == RtlMachineMode::kRegEqual && n_sets == 1) {
          chosen = &note;
          break;
        }
      }
      if (chosen == nullptr) {
        for (const RtlRegNote& note : pn.reg_notes) {
          if (note.kind == RtlMachineMode::kRegEquiv) {
            chosen = &note;
            break;
          }
        }
      }
      if (chosen != nullptr && chosen->datum.op != RtlOp::kExprList) {
        facts.reg_known_value[regno] = chosen->datum;
        if (chosen->kind == RtlMachineMode::kRegEquiv) {
          facts.reg_known_equiv_p.insert(regno);
        }
      }
    }
  }
  return facts;
}

// Mirrors `calls.c:436-437, 2225-2236` and `optabs.c:2485-2526`: computes
// `CONST_CALL_P` per instruction using `sched_model::UpdateConstCallAndLibcallStack`.
std::vector<std::vector<bool>> ComputePerInsnConstCallFlags(
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks) {
  std::vector<std::vector<bool>> result(all_parsed_blocks.size());
  for (size_t b = 0; b < all_parsed_blocks.size(); ++b) {
    result[b].resize(all_parsed_blocks[b].size(), false);
    std::vector<sched_model::LibcallScopeEntry> open_libcalls;
    for (size_t i = 0; i < all_parsed_blocks[b].size(); ++i) {
      sched_model::Insn tmp;
      tmp.pn = all_parsed_blocks[b][i];
      tmp.kind = IsCallPattern(tmp.pn.pattern) ? sched_model::Insn::Kind::kCall
                                               : sched_model::Insn::Kind::kInsn;
      sched_model::UpdateConstCallAndLibcallStack(&tmp, &open_libcalls);
      result[b][i] = tmp.is_const_call;
    }
  }
  return result;
}

// Invalidates active same-block `REG_EQUIV (MEM)` reuse entries when `insn`
// is a non-const `CALL_INSN` (`local-alloc.c:583-585`), stores/clobbers an
// aliasing `MEM` (`local-alloc.c:540-549`, `rtlanal.c:1035-1072`,
// `sched.c:614-840`), or modifies any register appearing in its address
// (`local-alloc.c:544-545`).
void InvalidateReusableEquivMemsOnInsn(const RtlExpr& pat, bool is_const_call,
                                       const sched_model::RegFacts& alias_facts,
                                       const absl::flat_hash_map<int, int>& reg_renumber, bool gp64,
                                       bool fp64,
                                       absl::btree_map<std::string, int>* reusable_equiv_pseudo,
                                       absl::btree_map<std::string, RtlExpr>* reusable_mem_exprs) {
  if (reusable_mem_exprs->empty()) {
    return;
  }
  const bool is_call = IsCallPattern(pat);
  std::vector<std::string> stale_keys;
  for (const auto& entry : *reusable_mem_exprs) {
    const std::string& key = entry.first;
    const RtlExpr& mem_expr = entry.second;
    bool invalidated = is_call && !is_const_call && !mem_expr.flags.unchanging;
    auto check_write = [&](const RtlExpr& elem) {
      if (invalidated) {
        return;
      }
      if ((elem.op == RtlOp::kSet || elem.op == RtlOp::kClobber) && !elem.children.empty()) {
        const RtlExpr* dest = &elem.children[0];
        while ((dest->op == RtlOp::kSubreg || dest->op == RtlOp::kStrictLowPart ||
                dest->op == RtlOp::kZeroExtract || dest->op == RtlOp::kSignExtract) &&
               !dest->children.empty()) {
          dest = &dest->children[0];
        }
        if (dest->op == RtlOp::kMem && sched_model::TrueDependence(*dest, mem_expr, alias_facts,
                                                                   sched_model::Phase::kSched2)) {
          invalidated = true;
        }
      }
    };
    if (!invalidated) {
      if (pat.op == RtlOp::kParallel) {
        for (const RtlExpr& ch : pat.children) {
          check_write(ch);
        }
      } else {
        check_write(pat);
      }
    }
    if (!invalidated && !mem_expr.children.empty()) {
      mem_expr.children[0].Visit([&](const RtlExpr& n) {
        if (invalidated || !n.IsReg() || n.IsArgPointerReg()) {
          return;
        }
        const int r = n.RegNo();
        const int hr = EffectiveHardReg(r, reg_renumber);
        if (InsnWritesOrClobbersRegOrEffHr(pat, reg_renumber, gp64, fp64, r, hr)) {
          invalidated = true;
          return;
        }
        if (is_call && hr >= 0 && (hr <= 15 || hr == 24 || hr == 25 || (hr >= 32 && hr <= 51))) {
          invalidated = true;
        }
      });
    }
    if (invalidated) {
      stale_keys.push_back(key);
    }
  }
  for (const std::string& key : stale_keys) {
    reusable_equiv_pseudo->erase(key);
    reusable_mem_exprs->erase(key);
  }
}

// Mirrors `reload1.c:550-585, 5641-5920`: an incoming-arg `REG_EQUIV (MEM)`
// pseudo (even when redefined later in the function, `reg_n_sets > 1`) uses
// its `argp + off` slot as its spill home for both reads and writes. Fold
// output reloads `(set (reg:M r_rel) <rhs>) ; (set <equiv_mem> (reg:M r_rel))`
// (and `PARALLEL` defs setting `r_rel`) as well as direct copy reloads
// `(set (reg:M dst) <equiv_mem>)` back into the reconstructed entry-block
// `REG_EQUIV` pseudo.
void FoldEntryEquivMemOutputAndDirectReloads(
    int opt_level, const MipsReloadFrameLayout& layout,
    const absl::flat_hash_map<int, PseudoUseSummary>& summaries,
    const absl::btree_map<std::string, std::pair<RtlExpr, RtlExpr>>& entry_equiv_mem_to_pseudo,
    std::vector<std::vector<RtlPatternAndNotes>>* all_parsed_blocks, RtlControlFlowGraph* out,
    absl::flat_hash_set<int>* proven_spill_regs, absl::flat_hash_set<int>* reversed_reload_regs,
    absl::flat_hash_set<int>* folded_scratch_pseudos,
    absl::flat_hash_set<int>* target_note_pseudos) {
  if (opt_level <= 0 || entry_equiv_mem_to_pseudo.empty() || all_parsed_blocks == nullptr) {
    return;
  }
  auto find_set_to_reg = [](RtlExpr* pat, int r_rel, RtlMachineMode mode) -> RtlExpr* {
    RtlExpr* hit = nullptr;
    auto check = [&](RtlExpr& elem) -> bool {
      if (elem.op == RtlOp::kSet && elem.children.size() == 2 &&
          elem.children[0].op == RtlOp::kReg && !elem.children[0].IsArgPointerReg() &&
          !elem.children[0].flags.Any() && elem.children[0].RegNo() == r_rel &&
          elem.children[0].mode == mode) {
        if (hit != nullptr) {
          return false;
        }
        hit = &elem;
      }
      return true;
    };
    if (pat->op == RtlOp::kParallel) {
      for (RtlExpr& ch : pat->children) {
        if (!check(ch)) {
          return nullptr;
        }
      }
    } else {
      check(*pat);
    }
    return hit;
  };
  absl::btree_set<std::string> redefined_keys;
  for (size_t b = 0; b < all_parsed_blocks->size(); ++b) {
    auto& insns = (*all_parsed_blocks)[b];
    std::vector<bool> drop(insns.size(), false);
    for (size_t k = 0; k < insns.size(); ++k) {
      if (drop[k]) {
        continue;
      }
      // 1. Fold output reload: `k` writes `r_rel`, `k + 1` stores `r_rel` to
      //    `equiv_mem` with empty `REG_NOTES`, and `r_rel` is dead after `k + 1`.
      if (k + 1 < insns.size() && !drop[k + 1] && insns[k + 1].reg_notes.empty() &&
          insns[k + 1].pattern.op == RtlOp::kSet && insns[k + 1].pattern.children.size() == 2 &&
          insns[k + 1].pattern.children[0].op == RtlOp::kMem &&
          insns[k + 1].pattern.children[1].op == RtlOp::kReg &&
          !insns[k + 1].pattern.children[1].IsArgPointerReg() &&
          !insns[k + 1].pattern.children[1].flags.Any()) {
        const RtlExpr& store_mem = insns[k + 1].pattern.children[0];
        const RtlExpr& store_reg = insns[k + 1].pattern.children[1];
        const std::string store_key = store_mem.ToSexprString();
        const auto eit = entry_equiv_mem_to_pseudo.find(store_key);
        if (eit != entry_equiv_mem_to_pseudo.end() && eit->second.first == store_mem &&
            eit->second.second.IsPseudoReg() && eit->second.second.mode == store_reg.mode &&
            store_mem.mode == store_reg.mode) {
          const int r_rel = store_reg.RegNo();
          const bool is_hard_rel = (r_rel < kFirstPseudoRegister);
          int eff_hr = -1;
          if (is_hard_rel) {
            eff_hr = r_rel;
          } else if (IsSingleBlockScratchPseudo(r_rel, b, out->sideband.reg_renumber, summaries)) {
            const auto sit = summaries.find(r_rel);
            if (sit != summaries.end() && sit->second.def_count == 1 &&
                sit->second.use_count == 1) {
              eff_hr = EffectiveHardReg(r_rel, out->sideband.reg_renumber);
            }
          }
          const bool valid_hr = eff_hr >= 2 && eff_hr < kFirstPseudoRegister && eff_hr != 28 &&
                                eff_hr != kStackPointerRegnum && eff_hr != kFramePointerRegnum &&
                                eff_hr != kReturnAddressRegnum;
          RtlExpr* def_set = (valid_hr && !IsCallPattern(insns[k].pattern))
                                 ? find_set_to_reg(&insns[k].pattern, r_rel, store_reg.mode)
                                 : nullptr;
          if (def_set != nullptr) {
            const int nw =
                std::max(1, MipsHardRegNregs(eff_hr, store_reg.mode, layout.gp64, layout.fp64));
            bool dead_after = false;
            if (is_hard_rel) {
              dead_after = IsHardRegRangeDeadAfterInsn(
                  *all_parsed_blocks, out->rpo_blocks, b, insns, k + 1, &drop, eff_hr, nw,
                  out->sideband.reg_renumber, layout.gp64, layout.fp64,
                  /*check_implicit_return_regs=*/true);
            } else {
              dead_after = true;
              for (size_t m = k + 2; m < insns.size(); ++m) {
                if (!drop[m] && insns[m].pattern.ContainsReg(r_rel)) {
                  dead_after = false;
                  break;
                }
              }
            }
            if (dead_after) {
              // Mirrors `reload.c:1661-1703` (`find_dummy_reload`): if
              // `insns[k]` also reads `r_rel` (or an overlapping effective
              // hard reg), `eff_hr` may have been reused as a dummy output
              // reload register without spilling `eff_hr`.
              auto expr_reads_r_rel_or_eff_hr = [&](const RtlExpr& expr) {
                bool hit = false;
                expr.Visit([&](const RtlExpr& n) {
                  if (hit || !n.IsReg() || n.IsArgPointerReg()) {
                    return;
                  }
                  if (n.RegNo() == r_rel) {
                    hit = true;
                    return;
                  }
                  const int n_hr = EffectiveHardReg(n.RegNo(), out->sideband.reg_renumber);
                  if (n_hr >= 0) {
                    const int n_nw =
                        std::max(1, MipsHardRegNregs(n_hr, n.mode, layout.gp64, layout.fp64));
                    if (n_hr < eff_hr + nw && eff_hr < n_hr + n_nw) {
                      hit = true;
                    }
                  }
                });
                return hit;
              };
              bool insn_reads_r_rel = expr_reads_r_rel_or_eff_hr(def_set->children[1]);
              if (!insn_reads_r_rel && insns[k].pattern.op == RtlOp::kParallel) {
                for (const RtlExpr& ch : insns[k].pattern.children) {
                  if (&ch != def_set && expr_reads_r_rel_or_eff_hr(ch)) {
                    insn_reads_r_rel = true;
                    break;
                  }
                }
              }
              def_set->children[0] = eit->second.second;
              drop[k + 1] = true;
              redefined_keys.insert(store_key);
              for (int w = 0; w < nw; ++w) {
                if (!insn_reads_r_rel) {
                  proven_spill_regs->insert(eff_hr + w);
                }
                if (reversed_reload_regs != nullptr) {
                  reversed_reload_regs->insert(eff_hr + w);
                }
              }
              if (!is_hard_rel) {
                out->sideband.reg_renumber.erase(r_rel);
                if (folded_scratch_pseudos != nullptr) {
                  folded_scratch_pseudos->insert(r_rel);
                }
              }
              if (target_note_pseudos != nullptr) {
                target_note_pseudos->insert(eit->second.second.RegNo());
              }
              continue;
            }
          }
        }
      }
    }
    if (std::any_of(drop.begin(), drop.end(), [](bool d) { return d; })) {
      std::vector<RtlPatternAndNotes> kept;
      kept.reserve(insns.size());
      for (size_t k = 0; k < insns.size(); ++k) {
        if (!drop[k]) {
          kept.push_back(std::move(insns[k]));
        }
      }
      insns = std::move(kept);
    }
  }
  if (redefined_keys.empty()) {
    return;
  }
  // 2. Only for incoming-arg slots proven to be redefined (`reg_n_sets > 1`)
  //    in Pass 1 above, fold direct moves `(set (reg:M dst) <equiv_mem>)` (no
  //    `REG_EQUIV`, and never before `p_equiv`'s definition in block 0) into
  //    `(set (reg:M dst) p_equiv)`.
  absl::btree_map<int, size_t> entry_def_idx;
  if (!all_parsed_blocks->empty()) {
    const auto& b0 = (*all_parsed_blocks)[0];
    for (size_t k = 0; k < b0.size(); ++k) {
      if (b0[k].pattern.op == RtlOp::kSet && b0[k].pattern.children.size() == 2 &&
          b0[k].pattern.children[0].IsPseudoReg()) {
        entry_def_idx.try_emplace(b0[k].pattern.children[0].RegNo(), k);
      }
    }
  }
  for (size_t b = 0; b < all_parsed_blocks->size(); ++b) {
    auto& insns = (*all_parsed_blocks)[b];
    for (size_t k = 0; k < insns.size(); ++k) {
      if (insns[k].pattern.op == RtlOp::kSet && insns[k].pattern.children.size() == 2 &&
          insns[k].pattern.children[0].op == RtlOp::kReg &&
          !insns[k].pattern.children[0].IsArgPointerReg() &&
          insns[k].pattern.children[1].op == RtlOp::kMem && insns[k].reg_notes.empty()) {
        const RtlExpr& mv_dst = insns[k].pattern.children[0];
        const RtlExpr& mv_src = insns[k].pattern.children[1];
        const std::string mv_key = mv_src.ToSexprString();
        if (!redefined_keys.contains(mv_key)) {
          continue;
        }
        const auto eit = entry_equiv_mem_to_pseudo.find(mv_key);
        if (eit != entry_equiv_mem_to_pseudo.end() && eit->second.first == mv_src &&
            eit->second.second.IsPseudoReg() && eit->second.second.mode == mv_dst.mode &&
            mv_src.mode == mv_dst.mode &&
            (!mv_dst.IsPseudoReg() || mv_dst.RegNo() != eit->second.second.RegNo())) {
          const int eq_p = eit->second.second.RegNo();
          if (b == 0) {
            const auto dit = entry_def_idx.find(eq_p);
            if (dit != entry_def_idx.end() && k <= dit->second) {
              continue;
            }
          }
          insns[k].pattern.children[1] = eit->second.second;
          if (target_note_pseudos != nullptr) {
            target_note_pseudos->insert(eq_p);
          }
        }
      }
    }
  }
}

struct BlockEquivMemSegment {
  size_t start_idx = 0;
  size_t end_idx = 0;
  RtlExpr mem_src;
  RtlExpr p_expr;
};

void RecordFoldedEquivMemSegment(
    int p, size_t b, size_t block_size, size_t local_insert_pos, bool need_def_insert,
    bool insert_at_entry, bool has_matching_mem_dead,
    const std::vector<std::pair<size_t, size_t>>& consumers, const std::string& src_str,
    const RtlExpr& src, const RtlExpr& p_expr, const absl::flat_hash_map<int, int>& reg_renumber,
    std::vector<BlockEquivMemSegment>* block_equiv_mem_segments,
    absl::btree_set<std::string>* block_dead_equiv_mem_srcs,
    absl::btree_set<std::string>* invalidated_entry_equiv_mem_keys,
    absl::btree_map<std::string, std::pair<RtlExpr, RtlExpr>>* entry_equiv_mem_to_pseudo) {
  const auto rit = reg_renumber.find(p);
  if (rit != reg_renumber.end() && rit->second >= 0) {
    return;
  }
  const auto entry_it = entry_equiv_mem_to_pseudo->find(src_str);
  const bool reused_entry_pseudo = !need_def_insert &&
                                   entry_it != entry_equiv_mem_to_pseudo->end() &&
                                   entry_it->second.second.RegNo() == p;
  const size_t seg_start =
      ((insert_at_entry || reused_entry_pseudo) && !block_dead_equiv_mem_srcs->contains(src_str))
          ? 0
          : local_insert_pos;
  const size_t seg_end =
      (has_matching_mem_dead && !consumers.empty() && consumers.back().first == b)
          ? consumers.back().second
          : (block_size - 1);
  for (BlockEquivMemSegment& prev_seg : *block_equiv_mem_segments) {
    if (prev_seg.mem_src == src && prev_seg.end_idx >= seg_start) {
      prev_seg.end_idx = (seg_start > 0) ? (seg_start - 1) : 0;
    }
  }
  block_equiv_mem_segments->push_back(BlockEquivMemSegment{
      .start_idx = seg_start,
      .end_idx = seg_end,
      .mem_src = src,
      .p_expr = p_expr,
  });
  if (has_matching_mem_dead) {
    block_dead_equiv_mem_srcs->insert(src_str);
    invalidated_entry_equiv_mem_keys->insert(src_str);
    entry_equiv_mem_to_pseudo->erase(src_str);
  } else if (need_def_insert) {
    if (insert_at_entry && !invalidated_entry_equiv_mem_keys->contains(src_str)) {
      auto [it, inserted] =
          entry_equiv_mem_to_pseudo->emplace(src_str, std::make_pair(src, p_expr));
      if (!inserted && it->second.second.RegNo() != p) {
        invalidated_entry_equiv_mem_keys->insert(src_str);
        entry_equiv_mem_to_pseudo->erase(it);
      }
    } else {
      invalidated_entry_equiv_mem_keys->insert(src_str);
      entry_equiv_mem_to_pseudo->erase(src_str);
    }
  }
}

void FoldSpilledRegEquivReloads(
    const RtlControlFlowGraph& input_reload_cfg, int opt_level, const MipsReloadFrameLayout& layout,
    bool frame_pointer_needed, absl::flat_hash_set<int>* proven_spill_regs, int* max_existing_regno,
    RtlControlFlowGraph* out, std::vector<std::vector<RtlPatternAndNotes>>* all_parsed_blocks,
    absl::flat_hash_set<int>* reversed_reload_regs,
    absl::flat_hash_set<int>* folded_scratch_pseudos, absl::flat_hash_set<int>* target_note_pseudos,
    SpillReversalOutcome* spill_outcome,
    absl::btree_map<size_t, absl::btree_set<int>>* reconstructed_equiv_by_block,
    absl::btree_set<size_t>* delete_output_blocks,
    absl::btree_map<std::string, std::pair<RtlExpr, RtlExpr>>* reconstructed_incoming_arg_mems_out =
        nullptr) {
  if (all_parsed_blocks == nullptr || out == nullptr || proven_spill_regs == nullptr) {
    return;
  }
  std::vector<int>* phantom_pseudos =
      (spill_outcome != nullptr) ? &spill_outcome->phantom_pseudos : nullptr;

  const absl::flat_hash_map<int, PseudoUseSummary> summaries =
      BuildPseudoUseSummaries(*all_parsed_blocks);
  int max_reg = std::max(kFirstPseudoRegister - 1, out->sideband.max_regno - 1);
  if (max_existing_regno != nullptr) {
    max_reg = std::max(max_reg, *max_existing_regno);
  }
  for (const auto& [r, _] : out->sideband.reg_renumber) {
    max_reg = std::max(max_reg, r);
  }
  absl::btree_set<int> pattern_pseudos;
  // Per `reload1.c:1917-1929`, a `REG_DEAD (mem ...)` note in `.09.greg` is
  // only produced when a spilled `REG_EQUIV (mem ...)` pseudo died on that
  // insn. Pre-collect all such `MEM` expressions so earlier non-death reloads
  // of the same immutable `REG_EQUIV (mem ...)` pseudo are folded too.
  absl::btree_set<std::string> proven_equiv_mem_exprs;
  CollectPatternPseudosAndEquivMems(*all_parsed_blocks, &pattern_pseudos, &proven_equiv_mem_exprs,
                                    &max_reg);
  absl::btree_set<int> claimed_orphan_pseudos;

  LiftSpilledRegEquivOutputReloads(opt_level, layout, &max_reg, out, all_parsed_blocks);
  PreseedProvenSpillRegsFromRegEquivReloads(opt_level, layout, frame_pointer_needed, summaries,
                                            pattern_pseudos, proven_equiv_mem_exprs, max_reg, *out,
                                            *all_parsed_blocks, proven_spill_regs);

  absl::btree_map<std::string, int> global_reusable_mem_pseudo;
  const absl::btree_map<int64_t, RtlExpr> di_incoming_arg_mems =
      (opt_level > 0)
          ? CollectDiIncomingArgEquivMems(*all_parsed_blocks, layout, frame_pointer_needed)
          : absl::btree_map<int64_t, RtlExpr>{};
  absl::btree_set<int64_t> reconstructed_di_arg_offsets;
  absl::btree_map<std::string, int> preheader_reusable_const_pseudo;
  absl::btree_map<std::string, std::pair<RtlExpr, RtlExpr>> entry_equiv_mem_to_pseudo;
  absl::btree_map<std::string, std::pair<RtlExpr, RtlExpr>> reconstructed_incoming_arg_mems;
  absl::btree_set<std::string> invalidated_entry_equiv_mem_keys;
  std::vector<RtlPatternAndNotes> entry_block_inserts;
  std::vector<std::pair<size_t, RtlPatternAndNotes>> preheader_inserts;

  const sched_model::RegFacts alias_facts =
      BuildRegEquivAliasFacts(frame_pointer_needed, max_reg, summaries, *all_parsed_blocks);
  const std::vector<std::vector<bool>> const_call_flags =
      ComputePerInsnConstCallFlags(*all_parsed_blocks);

  for (size_t b = 0; b < all_parsed_blocks->size(); ++b) {
    auto& insns = (*all_parsed_blocks)[b];
    if (insns.size() < 2) {
      continue;
    }
    std::optional<size_t> cycle_preheader_b;
    const bool block_in_cycle =
        (opt_level > 0 && b > 0) &&
        IsBlockInCfgCycle(out->rpo_blocks, b, *all_parsed_blocks, &cycle_preheader_b);
    std::vector<bool> drop(insns.size(), false);
    std::vector<std::pair<size_t, RtlPatternAndNotes>> local_inserts;
    std::vector<BlockEquivMemSegment> block_equiv_mem_segments;
    absl::btree_set<std::string> block_dead_equiv_mem_srcs;
    absl::btree_map<std::string, int> reusable_equiv_pseudo;
    absl::btree_map<std::string, RtlExpr> reusable_mem_exprs;
    absl::btree_set<std::string> dead_in_block_mem_keys;
    std::optional<size_t> last_call_idx;

    for (size_t i = 0; i + 1 < insns.size(); ++i) {
      const bool is_const_call =
          (b < const_call_flags.size() && i < const_call_flags[b].size()) && const_call_flags[b][i];
      if (IsCallPattern(insns[i].pattern)) {
        last_call_idx = i;
      }
      if (drop[i]) {
        continue;
      }
      if (IsDirectImmutableMemEquivCopyInsn(insns[i], opt_level, layout, frame_pointer_needed)) {
        TryFoldDirectImmutableMemEquivCopy(b, i, layout, frame_pointer_needed, &insns, &max_reg,
                                           &dead_in_block_mem_keys, &global_reusable_mem_pseudo,
                                           &entry_block_inserts, &local_inserts, &pattern_pseudos,
                                           target_note_pseudos);
        InvalidateReusableEquivMemsOnInsn(insns[i].pattern, is_const_call, alias_facts,
                                          out->sideband.reg_renumber, layout.gp64, layout.fp64,
                                          &reusable_equiv_pseudo, &reusable_mem_exprs);
        continue;
      }
      const absl::flat_hash_set<int>* reconstructed_spill_pseudos =
          (spill_outcome != nullptr) ? &spill_outcome->reconstructed_pseudos : nullptr;
      const std::optional<RegEquivReloadCandidate> cand = MatchRegEquivReloadCandidate(
          b, i, opt_level, block_in_cycle, layout, frame_pointer_needed, summaries, pattern_pseudos,
          proven_equiv_mem_exprs, claimed_orphan_pseudos, drop, *out, *all_parsed_blocks,
          proven_spill_regs, last_call_idx, phantom_pseudos, /*preseed_only=*/false,
          reconstructed_spill_pseudos);
      if (!cand.has_value()) {
        InvalidateReusableEquivMemsOnInsn(insns[i].pattern, is_const_call, alias_facts,
                                          out->sideband.reg_renumber, layout.gp64, layout.fp64,
                                          &reusable_equiv_pseudo, &reusable_mem_exprs);
        continue;
      }
      const RtlExpr& dst = insns[i].pattern.children[0];
      const RtlExpr& src = insns[i].pattern.children[1];
      const bool has_def_notes = cand->has_def_notes;
      const int r_rel = cand->r_rel;
      const bool is_scratch_pseudo = cand->is_scratch_pseudo;
      const int hr = cand->hr;
      const int nw = cand->nw;
      const bool is_const_int = cand->is_const_int;
      const bool is_sym_const_ref = cand->is_sym_const_ref;
      const bool is_mem = cand->is_mem;
      const bool is_imm_mem = cand->is_imm_mem;
      const bool is_proven_spill = cand->is_proven_spill;
      const std::vector<std::pair<size_t, size_t>>& consumers = cand->consumers;
      const bool last_overwritten = cand->last_overwritten;
      const std::string& src_str = cand->src_str;
      const RegEquivConsumerNoteInfo& note_info = cand->note_info;
      const int orphan_pseudo = note_info.orphan_pseudo;
      const int delete_output_orphan = cand->delete_output_orphan;
      const bool has_matching_mem_dead = note_info.has_matching_mem_dead;
      const bool is_proven_equiv_mem = cand->is_proven_equiv_mem;
      const bool post_alter_delete_output_expr = cand->post_alter_delete_output_expr;

      // Case A: RMW inherited reload into an unallocated spilled pseudo (e.g.,
      // `lui` + `ori` writing the same spilled pseudo `p_dst`, where `reload`
      // omitted the intermediate stack store and inherited `r_rel`).
      if (opt_level > 0 && is_const_int && is_proven_spill && orphan_pseudo < 0 &&
          delete_output_orphan < 0 && consumers.size() == 1 && consumers[0].first == b &&
          TryFoldConstIntRmwSpilledConsumer(i, consumers[0].second, r_rel, is_scratch_pseudo,
                                            dst.mode, &insns, out, folded_scratch_pseudos)) {
        InvalidateReusableEquivMemsOnInsn(insns[i].pattern, is_const_call, alias_facts,
                                          out->sideband.reg_renumber, layout.gp64, layout.fp64,
                                          &reusable_equiv_pseudo, &reusable_mem_exprs);
        continue;
      }

      // Case B: Rematerialized spilled `REG_EQUIV (const_int C / mem M)` pseudo
      // or `delete_output_reload` / `emit_reload_insns` pseudo.
      if (!AreRegEquivConsumersReplaceable(*all_parsed_blocks, consumers, r_rel, dst.mode,
                                           max_reg)) {
        InvalidateReusableEquivMemsOnInsn(insns[i].pattern, is_const_call, alias_facts,
                                          out->sideband.reg_renumber, layout.gp64, layout.fp64,
                                          &reusable_equiv_pseudo, &reusable_mem_exprs);
        continue;
      }

      int p = -1;
      bool need_def_insert = true;
      bool insert_at_entry = false;
      std::optional<size_t> insert_at_preheader;
      bool attach_reg_equiv = true;
      size_t local_insert_pos = i;
      RtlMachineMode def_mode = dst.mode;
      RtlExpr def_src = src;
      std::optional<int> subreg_word;
      if (opt_level <= 0) {
        // Mirrors `reload1.c:546-569` and `stupid.c:287-306`: at `-O0`, allocate
        // a fresh high-regno `REG_EQUIV` pseudo and hoist its def right before
        // the immediately preceding `CALL_INSN` in the block (if any) so
        // `stupid_life_analysis` sorts it last (shortest call-crossing span,
        // highest regno) and spills it while `reload` rematerializes it at `i`.
        p = ++max_reg;
        if (last_call_idx.has_value()) {
          local_insert_pos = *last_call_idx;
        }
      } else if (delete_output_orphan >= 0) {
        // Mirrors `reload1.c:6929-6974` (`delete_output_reload`) and
        // `reload1.c:5926-5931` (`emit_reload_insns`): `reload` deleted the
        // stack store of single-block pseudo `delete_output_orphan`, left
        // `REG_DEAD (reg:M p)` on the sole consumer, and set
        // `reg_renumber[p] = hr` (proving `hr` was a reload spill register).
        // Restore `p` without `REG_EQUIV` while preserving `reg_renumber[p] == hr`.
        p = delete_output_orphan;
        claimed_orphan_pseudos.insert(p);
        attach_reg_equiv = false;
      } else if (post_alter_delete_output_expr) {
        // Mirrors `reload1.c:6929-6974` (`delete_output_reload`) after
        // `alter_reg`: `alter_reg` replaced `REG_DEAD (reg:M p)` with
        // `REG_DEAD (reg:M hr)` on proven spill register `hr`; reclaim the
        // phantom stack-slot pseudo (`reg_renumber == -1`) and record it in
        // `reconstructed_pseudos`.
        const size_t total_ph = phantom_pseudos->size();
        const bool was_trailing = (spill_outcome->trailing_phantom_count > 0 &&
                                   spill_outcome->trailing_phantom_count >= total_ph);
        p = phantom_pseudos->front();
        phantom_pseudos->erase(phantom_pseudos->begin());
        if (was_trailing) {
          --spill_outcome->trailing_phantom_count;
        }
        spill_outcome->reconstructed_pseudos.insert(p);
        attach_reg_equiv = false;
      } else if (is_mem && !is_imm_mem && !has_matching_mem_dead && !is_proven_equiv_mem &&
                 is_proven_spill && consumers[0].first == b && consumers[0].second > i + 1 &&
                 phantom_pseudos != nullptr && !phantom_pseudos->empty()) {
        // Mirrors `reload1.c:5926-5931, 6234, 6890` (`delete_output_reload`)
        // after `alter_reg` (`.09.greg`) when the orphan pseudo ID is no longer
        // visible in `REG_DEAD`: reuse a phantom slot without `REG_EQUIV` and
        // preserve `reg_renumber[p] = hr` so disjoint `delete_output_reload`
        // pseudos consolidate onto a shared `spill_stack_slot[from_reg]`.
        p = phantom_pseudos->front();
        phantom_pseudos->erase(phantom_pseudos->begin());
        attach_reg_equiv = false;
        if (opt_level > 0 && nw == 1) {
          out->sideband.reg_renumber[p] = hr;
        }
      } else if (orphan_pseudo >= 0) {
        p = orphan_pseudo;
        claimed_orphan_pseudos.insert(p);
      } else if (is_imm_mem) {
        const std::optional<int64_t> arg_off =
            ExtractMipsStackSlotOffset(src.children[0], frame_pointer_needed, 0);
        // Mirrors `reload1.c:2959-2965`: splitting a `DImode` incoming-arg
        // `REG_EQUIV (MEM)` into `subreg_word = 0 / 1` (`+0` / `+4`) applies
        // only when `UNITS_PER_WORD == 4 && BYTES_BIG_ENDIAN == 1` (`!gp64`).
        if (!layout.gp64 && dst.mode == RtlMachineMode::kSI && arg_off.has_value()) {
          if (auto di_it = di_incoming_arg_mems.find(*arg_off);
              di_it != di_incoming_arg_mems.end()) {
            def_mode = RtlMachineMode::kDI;
            def_src = di_it->second;
            subreg_word = 0;
            reconstructed_di_arg_offsets.insert(*arg_off);
          } else if (auto di_hi = di_incoming_arg_mems.find(*arg_off - 4);
                     di_hi != di_incoming_arg_mems.end()) {
            def_mode = RtlMachineMode::kDI;
            def_src = di_hi->second;
            subreg_word = 1;
            reconstructed_di_arg_offsets.insert(*arg_off - 4);
          }
        } else if (dst.mode == RtlMachineMode::kDI && arg_off.has_value() &&
                   di_incoming_arg_mems.contains(*arg_off)) {
          reconstructed_di_arg_offsets.insert(*arg_off);
        }
        const std::string key_src_str = subreg_word.has_value() ? def_src.ToSexprString() : src_str;
        const std::string key = std::to_string(static_cast<int>(def_mode)) + ":M:" + key_src_str;
        if (subreg_word.has_value() || !dead_in_block_mem_keys.contains(key)) {
          if (auto it = global_reusable_mem_pseudo.find(key);
              it != global_reusable_mem_pseudo.end()) {
            p = it->second;
            need_def_insert = false;
          }
        }
        if (p < 0) {
          p = ++max_reg;
          dead_in_block_mem_keys.erase(key);
          global_reusable_mem_pseudo[key] = p;
          const bool is_incoming_arg = arg_off.has_value() && *arg_off >= layout.post_reload_tsize;
          insert_at_entry = (b > 0) || is_incoming_arg;
          if (is_incoming_arg) {
            reconstructed_incoming_arg_mems.try_emplace(
                def_src.ToSexprString(), std::make_pair(def_src, RtlExpr::MakeReg(def_mode, p)));
          }
        }
        // Mirrors `reload1.c:1917-1929`: a consumer `REG_DEAD (mem ...)` note
        // proves this spilled `REG_EQUIV` pseudo died here, so later reloads
        // in the same block (or globally if `b == 0` dominates the CFG) belong
        // to a distinct pseudo rather than extending this dead one.
        if (has_matching_mem_dead && !subreg_word.has_value()) {
          dead_in_block_mem_keys.insert(key);
          if (b == 0 || consumers.back().first > b) {
            global_reusable_mem_pseudo.erase(key);
          }
        }
      } else if ((is_const_int || is_sym_const_ref) && block_in_cycle &&
                 !note_info.has_rel_reg_dead) {
        // Mirrors `loop.c` + `reload1.c:546-585, 1917-1929`: a spilled
        // `REG_EQUIV (const_int C / symbol_ref / const)` pseudo used inside a
        // loop without a consumer `REG_DEAD` note was hoisted out of the loop
        // (so it stays live along the backedge). Hoist its reconstructed def to
        // the loop preheader (or entry block 0) so `life_analysis` does not
        // attach a spurious `REG_DEAD` note inside the loop body.
        const size_t hoist_blk = cycle_preheader_b.value_or(0);
        const std::string key =
            std::to_string(hoist_blk) + ":" + std::to_string(static_cast<int>(dst.mode)) +
            (is_const_int ? (":C:" + std::to_string(src.int_val)) : (":S:" + src.ToSexprString()));
        if (auto it = preheader_reusable_const_pseudo.find(key);
            it != preheader_reusable_const_pseudo.end()) {
          p = it->second;
          need_def_insert = false;
        } else {
          p = ++max_reg;
          preheader_reusable_const_pseudo.emplace(key, p);
          if (cycle_preheader_b.has_value()) {
            insert_at_preheader = *cycle_preheader_b;
          } else {
            insert_at_entry = true;
          }
        }
      } else {
        // Mirrors `reload1.c:550-585, 1917-1929`: a same-block `REG_EQUIV
        // (MEM)` reload without consumer `REG_DEAD (mem ...)` remains live for
        // later reloads of the same `MEM` in this block until a consumer kills
        // it with `REG_DEAD` or an intervening insn invalidates the `MEM`.
        const bool can_reuse = is_const_int || is_mem;
        const std::string key =
            can_reuse ? (std::to_string(static_cast<int>(dst.mode)) + ":" +
                         (is_const_int ? ("C:" + std::to_string(src.int_val)) : ("M:" + src_str)))
                      : "";
        if (can_reuse) {
          if (auto it = reusable_equiv_pseudo.find(key); it != reusable_equiv_pseudo.end()) {
            p = it->second;
            need_def_insert = false;
          }
        }
        if (p < 0) {
          p = ++max_reg;
          if (can_reuse && (!is_mem || !has_matching_mem_dead)) {
            reusable_equiv_pseudo.emplace(key, p);
            if (is_mem) {
              reusable_mem_exprs.emplace(key, src);
            }
          }
        }
        if (can_reuse && has_matching_mem_dead) {
          reusable_equiv_pseudo.erase(key);
          reusable_mem_exprs.erase(key);
        }
      }

      if (need_def_insert) {
        RtlPatternAndNotes def_pn;
        def_pn.pattern = RtlExpr::MakeSet(RtlExpr::MakeReg(def_mode, p), def_src);
        if (has_def_notes && (delete_output_orphan >= 0 || post_alter_delete_output_expr)) {
          def_pn.reg_notes = insns[i].reg_notes;
        }
        if (attach_reg_equiv) {
          def_pn.reg_notes.push_back(RtlRegNote{
              .kind = RtlMachineMode::kRegEquiv,
              .list_op = RtlOp::kExprList,
              .datum = def_src,
          });
        }
        if (insert_at_preheader.has_value()) {
          preheader_inserts.emplace_back(*insert_at_preheader, std::move(def_pn));
        } else if (insert_at_entry) {
          entry_block_inserts.push_back(std::move(def_pn));
        } else {
          local_inserts.emplace_back(local_insert_pos, std::move(def_pn));
        }
      }

      const RtlExpr p_reg_expr = RtlExpr::MakeReg(def_mode, p);
      const RtlExpr p_expr = subreg_word.has_value()
                                 ? RtlExpr::MakeSubreg(dst.mode, p_reg_expr, *subreg_word)
                                 : p_reg_expr;
      const std::string def_src_str = subreg_word.has_value() ? def_src.ToSexprString() : src_str;
      RewriteRegEquivFoldedConsumers(consumers, r_rel, dst.mode, p_reg_expr, p_expr,
                                     last_overwritten, is_mem, has_matching_mem_dead, subreg_word,
                                     src_str, def_src_str, all_parsed_blocks);
      if (is_mem && attach_reg_equiv) {
        RecordFoldedEquivMemSegment(p, b, insns.size(), local_insert_pos, need_def_insert,
                                    insert_at_entry, has_matching_mem_dead, consumers, src_str, src,
                                    p_expr, out->sideband.reg_renumber, &block_equiv_mem_segments,
                                    &block_dead_equiv_mem_srcs, &invalidated_entry_equiv_mem_keys,
                                    &entry_equiv_mem_to_pseudo);
      }
      drop[i] = true;
      if (delete_output_orphan >= 0 || orphan_pseudo >= 0 || has_matching_mem_dead ||
          is_proven_equiv_mem || cand->is_dead_no_note_loop_sym_ref_reload) {
        for (int w = 0; w < nw; ++w) {
          proven_spill_regs->insert(hr + w);
        }
        if (delete_output_orphan >= 0 && delete_output_blocks != nullptr) {
          delete_output_blocks->insert(b);
        }
      }
      if (reversed_reload_regs != nullptr) {
        for (int w = 0; w < nw; ++w) {
          reversed_reload_regs->insert(hr + w);
        }
      }
      if (is_scratch_pseudo) {
        out->sideband.reg_renumber.erase(r_rel);
        if (folded_scratch_pseudos != nullptr) {
          folded_scratch_pseudos->insert(r_rel);
        }
      }
      pattern_pseudos.insert(p);
      if (target_note_pseudos != nullptr) {
        target_note_pseudos->insert(p);
      }
    }

    for (const BlockEquivMemSegment& seg : block_equiv_mem_segments) {
      for (size_t idx = seg.start_idx; idx <= seg.end_idx && idx < insns.size(); ++idx) {
        if (!drop[idx]) {
          RewriteNestedEquivMemNotesInInsn(&insns[idx], seg.mem_src, seg.p_expr);
        }
      }
    }

    if (!local_inserts.empty() || std::any_of(drop.begin(), drop.end(), [](bool d) { return d; })) {
      std::stable_sort(local_inserts.begin(), local_inserts.end(),
                       [](const auto& a, const auto& b) { return a.first < b.first; });
      std::vector<RtlPatternAndNotes> rebuilt;
      rebuilt.reserve(insns.size() + local_inserts.size());
      size_t li = 0;
      for (size_t i = 0; i < insns.size(); ++i) {
        while (li < local_inserts.size() && local_inserts[li].first == i) {
          rebuilt.push_back(std::move(local_inserts[li].second));
          ++li;
        }
        if (!drop[i]) {
          rebuilt.push_back(std::move(insns[i]));
        }
      }
      insns = std::move(rebuilt);
    }
  }

  DropReloadSynthesizedUseDiEquivMems(di_incoming_arg_mems, reconstructed_di_arg_offsets,
                                      frame_pointer_needed, all_parsed_blocks);

  // Export reconstructed incoming-arg `REG_EQUIV (MEM)` entries so
  // `FoldEntryEquivMemOutputAndDirectReloads` can run AFTER
  // `RestoreFindEquivRegInheritedMemEquivReloads` (preserving raw
  // `(set dst (mem arg_slot))` moves until inherited-base rewrites finish).
  if (reconstructed_incoming_arg_mems_out != nullptr && !reconstructed_incoming_arg_mems.empty()) {
    *reconstructed_incoming_arg_mems_out = std::move(reconstructed_incoming_arg_mems);
  }
  if (!entry_equiv_mem_to_pseudo.empty()) {
    for (auto& blk_insns : *all_parsed_blocks) {
      for (RtlPatternAndNotes& pn : blk_insns) {
        for (const auto& [mem_key, kv] : entry_equiv_mem_to_pseudo) {
          RewriteNestedEquivMemNotesInInsn(&pn, kv.first, kv.second);
        }
      }
    }
  }

  if (!preheader_inserts.empty()) {
    InsertPreheaderEquivDefs(&preheader_inserts, all_parsed_blocks, reconstructed_equiv_by_block);
  }
  if (!entry_block_inserts.empty() && !all_parsed_blocks->empty()) {
    absl::btree_set<int>* entry_pseudos =
        (reconstructed_equiv_by_block != nullptr) ? &(*reconstructed_equiv_by_block)[0] : nullptr;
    InsertReconstructedEntryBlockEquivDefs(opt_level, &entry_block_inserts,
                                           &(*all_parsed_blocks)[0], entry_pseudos);
  }

  const absl::flat_hash_set<int> empty_folded_scratch;
  const absl::btree_set<int> local_di_spill_pairs = CollectProvenDiSpillPairs(
      input_reload_cfg, layout, *proven_spill_regs,
      folded_scratch_pseudos != nullptr ? *folded_scratch_pseudos : empty_folded_scratch,
      *all_parsed_blocks);
  UnallocateOrphanDeleteOutputReloadPseudos(
      opt_level, layout, *proven_spill_regs, local_di_spill_pairs, claimed_orphan_pseudos,
      all_parsed_blocks, out, spill_outcome, target_note_pseudos);

  if (max_existing_regno != nullptr) {
    *max_existing_regno = std::max(*max_existing_regno, max_reg);
  }
  out->sideband.max_regno = std::max(out->sideband.max_regno, max_reg + 1);
}

// Mirrors `reload1.c:1616-1742` (`max_groups`, `group_size == 2`,
// `HARD_REGNO_MODE_OK(j, DImode)`): identifies even-aligned GPR pairs
// `(hr, hr + 1)` on `-mgp32` that actually carried a `DImode` reload in the
// input `.09.greg` CFG (either via raw hard reg `(reg:DI hr)` or a folded
// `InvertAlterReg` scratch pseudo mapped to `hr`) and belong to
// `proven_spill_regs` without surviving as explicit non-clobber hard regs.
absl::btree_set<int> CollectProvenDiSpillPairs(
    const RtlControlFlowGraph& input_reload_cfg, const MipsReloadFrameLayout& layout,
    const absl::flat_hash_set<int>& proven_spill_regs,
    const absl::flat_hash_set<int>& folded_scratch_pseudos,
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks) {
  absl::btree_set<int> pairs;
  if (layout.gp64 || proven_spill_regs.empty()) {
    return pairs;
  }
  absl::btree_set<int> surviving_explicit_gprs;
  auto scan_surviving = [&](const auto& self, const RtlExpr& expr) -> void {
    if (expr.op == RtlOp::kClobber) {
      return;
    }
    if (expr.IsHardReg() && !expr.IsArgPointerReg()) {
      const int hr = expr.RegNo();
      const int nw = std::max(1, MipsHardRegNregs(hr, expr.mode, layout.gp64, layout.fp64));
      for (int w = 0; w < nw && hr + w < 32; ++w) {
        surviving_explicit_gprs.insert(hr + w);
      }
      return;
    }
    for (const RtlExpr& ch : expr.children) {
      self(self, ch);
    }
  };
  for (const auto& blk_insns : all_parsed_blocks) {
    for (const RtlPatternAndNotes& insn : blk_insns) {
      scan_surviving(scan_surviving, insn.pattern);
      for (const RtlExpr& fu : insn.call_fusage) {
        scan_surviving(scan_surviving, fu);
      }
    }
  }
  auto scan_input_di = [&](const auto& self, const RtlExpr& expr) -> void {
    if (expr.op == RtlOp::kClobber) {
      return;
    }
    if (expr.op == RtlOp::kReg && !expr.IsArgPointerReg() && expr.mode == RtlMachineMode::kDi) {
      const int r = expr.RegNo();
      const bool is_reload_carrier =
          (r >= 2 && r <= 24) || (r >= kFirstPseudoRegister && folded_scratch_pseudos.contains(r));
      if (is_reload_carrier) {
        const int hr = EffectiveHardReg(r, input_reload_cfg.sideband.reg_renumber);
        if (hr >= 2 && hr <= 24 && (hr & 1) == 0 && proven_spill_regs.contains(hr) &&
            proven_spill_regs.contains(hr + 1) && !surviving_explicit_gprs.contains(hr) &&
            !surviving_explicit_gprs.contains(hr + 1)) {
          pairs.insert(hr);
        }
      }
      return;
    }
    for (const RtlExpr& ch : expr.children) {
      self(self, ch);
    }
  };
  for (const RtlBasicBlock& blk : input_reload_cfg.rpo_blocks) {
    for (const std::string& raw_insn : blk.instructions) {
      if (auto parsed = ParsePatternAndNotes(raw_insn); parsed.ok()) {
        scan_input_di(scan_input_di, parsed->pattern);
      }
    }
  }
  return pairs;
}

// Mirrors `reload.c:5348-5696` (`find_equiv_reg`) + `reload1.c:1396, 1809,
// 1968-1988, 3855, 5265-5325, 6398` (`choose_reload_regs`): when `find_reloads`
// counted a 2nd single-word `GR_REGS` reload need on an insn accessing a spilled
// pseudo alongside an incoming-arg `REG_EQUIV (MEM)` pseudo `p_mem`,
// `reload_as_needed` inherited `p_mem` from an earlier same-block `(set (reg:M
// r_val) mem_src)` load (walking past intervening `GET_MODE == VOIDmode`
// spilled-pseudo register stores whose `SET_DEST` is still `REG` during
// `reload_as_needed`). When `proven_spill_regs` proves >= 2 non-`DImode` GPR
// spill regs while no lifted insn currently demands >= 2 unallocated GPR
// reloads, restore the inherited `r_val` address operand back to `p_mem` and
// hoist `p_mem`'s `REG_EQUIV` def.
void RestoreFindEquivRegInheritedMemEquivReloads(
    int opt_level, const MipsReloadFrameLayout& layout,
    const absl::flat_hash_set<int>& proven_spill_regs,
    const absl::btree_set<int>& proven_di_spill_pairs,
    std::vector<std::vector<RtlPatternAndNotes>>* all_parsed_blocks, RtlControlFlowGraph* out,
    absl::flat_hash_set<int>* target_note_pseudos) {
  if (opt_level <= 0 || all_parsed_blocks == nullptr || all_parsed_blocks->empty() ||
      out == nullptr) {
    return;
  }
  int proven_single_gpr_spills = 0;
  for (int hr : proven_spill_regs) {
    if (hr >= 2 && hr <= 25 && !proven_di_spill_pairs.contains(hr) &&
        !proven_di_spill_pairs.contains(hr - 1)) {
      ++proven_single_gpr_spills;
    }
  }
  if (proven_single_gpr_spills < 2) {
    return;
  }

  const auto& reg_renumber = out->sideband.reg_renumber;
  auto is_unalloc_gpr_pseudo = [&](const RtlExpr& n) {
    if (!n.IsPseudoReg() || IsFloatingPointMode(n.mode)) {
      return false;
    }
    const auto it = reg_renumber.find(n.RegNo());
    return it == reg_renumber.end() || it->second < 0;
  };
  auto is_reg_equiv_def_insn = [](const RtlPatternAndNotes& insn, int* out_p,
                                  const RtlExpr** out_mem) -> bool {
    if (!insn.pattern.IsSet() || insn.pattern.children.size() != 2 ||
        !insn.pattern.SetDest().IsPseudoReg() || insn.pattern.SetSrc().op != RtlOp::kMem) {
      return false;
    }
    for (const RtlRegNote& note : insn.reg_notes) {
      if (note.kind == RtlMachineMode::kRegEquiv && note.datum == insn.pattern.SetSrc()) {
        if (out_p != nullptr) *out_p = insn.pattern.SetDest().RegNo();
        if (out_mem != nullptr) *out_mem = &insn.pattern.SetSrc();
        return true;
      }
    }
    return false;
  };

  for (const auto& blk : *all_parsed_blocks) {
    for (const RtlPatternAndNotes& insn : blk) {
      if (insn.pattern.op == RtlOp::kNote || insn.pattern.op == RtlOp::kUse ||
          insn.pattern.op == RtlOp::kClobber || IsCallPattern(insn.pattern) ||
          is_reg_equiv_def_insn(insn, nullptr, nullptr)) {
        continue;
      }
      absl::btree_set<int> unalloc_gprs;
      insn.pattern.Visit([&](const RtlExpr& n) {
        if (is_unalloc_gpr_pseudo(n)) {
          unalloc_gprs.insert(n.RegNo());
        }
      });
      if (unalloc_gprs.size() >= 2) {
        return;
      }
    }
  }

  struct EntryMemEquivInfo {
    int pseudo = -1;
    size_t def_idx = 0;
    RtlMachineMode mode = RtlMachineMode::kSI;
    RtlExpr mem_src;
    int64_t base_off = 0;
    int base_reg = kStackPointerRegnum;
  };
  std::vector<EntryMemEquivInfo> entry_mem_equivs;
  absl::btree_set<int> unalloc_mem_equiv_pseudos;
  const int frame_base_reg =
      out->sideband.frame_pointer_needed ? kFramePointerRegnum : kStackPointerRegnum;
  const auto& b0 = (*all_parsed_blocks)[0];
  for (size_t idx = 0; idx < b0.size(); ++idx) {
    int p = -1;
    const RtlExpr* mem_ptr = nullptr;
    if (!is_reg_equiv_def_insn(b0[idx], &p, &mem_ptr)) {
      continue;
    }
    const auto rit = reg_renumber.find(p);
    if (rit != reg_renumber.end() && rit->second >= 0) {
      continue;
    }
    const RtlMachineMode pm = b0[idx].pattern.SetDest().mode;
    if (IsFloatingPointMode(pm) || MipsModeByteSize(pm) > (layout.gp64 ? 8 : 4) ||
        mem_ptr->flags.volatil || mem_ptr->children.size() != 1) {
      continue;
    }
    const std::optional<int64_t> base_off =
        ExtractElimToRegOffset(mem_ptr->children[0], frame_base_reg);
    if (!base_off.has_value()) {
      continue;
    }
    unalloc_mem_equiv_pseudos.insert(p);
    entry_mem_equivs.push_back(EntryMemEquivInfo{
        .pseudo = p,
        .def_idx = idx,
        .mode = pm,
        .mem_src = *mem_ptr,
        .base_off = *base_off,
        .base_reg = frame_base_reg,
    });
  }
  if (entry_mem_equivs.empty()) {
    return;
  }

  auto pattern_writes_raw_mem = [](const RtlExpr& pat) {
    auto check_elem = [](const RtlExpr& e) {
      if ((e.op != RtlOp::kSet && e.op != RtlOp::kClobber) || e.children.empty()) {
        return false;
      }
      const RtlExpr* d = &e.children[0];
      while ((d->op == RtlOp::kSubreg || d->op == RtlOp::kStrictLowPart ||
              d->op == RtlOp::kZeroExtract || d->op == RtlOp::kSignExtract) &&
             !d->children.empty()) {
        d = &d->children[0];
      }
      return d->op == RtlOp::kMem;
    };
    if (pat.op == RtlOp::kParallel) {
      for (const RtlExpr& ch : pat.children) {
        if (check_elem(ch)) return true;
      }
      return false;
    }
    return check_elem(pat);
  };
  auto is_eliminable_reg_store = [&](const RtlPatternAndNotes& insn) {
    if (!insn.pattern.IsSet() || insn.pattern.children.size() != 2 ||
        !insn.pattern.SetDest().IsPseudoReg()) {
      return false;
    }
    return unalloc_mem_equiv_pseudos.contains(insn.pattern.SetDest().RegNo());
  };

  for (size_t b = 0; b < all_parsed_blocks->size(); ++b) {
    auto& insns = (*all_parsed_blocks)[b];
    for (size_t j = 0; j < insns.size(); ++j) {
      const RtlExpr& pat = insns[j].pattern;
      if (!pat.IsSet() || pat.children.size() != 2 || pat.SetDest().op != RtlOp::kMem) {
        continue;
      }
      bool has_unalloc_gpr_operand = false;
      pat.SetSrc().Visit([&](const RtlExpr& n) {
        if (is_unalloc_gpr_pseudo(n)) {
          has_unalloc_gpr_operand = true;
        }
      });
      if (!has_unalloc_gpr_operand) {
        continue;
      }
      absl::btree_set<int> addr_alloc_gprs;
      pat.SetDest().children[0].Visit([&](const RtlExpr& n) {
        if (!n.IsPseudoReg() || IsFloatingPointMode(n.mode) ||
            MipsModeByteSize(n.mode) > (layout.gp64 ? 8 : 4)) {
          return;
        }
        const auto rit = reg_renumber.find(n.RegNo());
        if (rit != reg_renumber.end() && rit->second >= 2 && rit->second <= 25 &&
            !proven_spill_regs.contains(rit->second)) {
          addr_alloc_gprs.insert(n.RegNo());
        }
      });
      if (addr_alloc_gprs.empty()) {
        continue;
      }
      for (int r_val : addr_alloc_gprs) {
        const int r_val_hr = reg_renumber.at(r_val);
        size_t match_i = insns.size();
        const EntryMemEquivInfo* match_equiv = nullptr;
        for (size_t k = j; k-- > 0;) {
          const RtlPatternAndNotes& cand = insns[k];
          if (cand.pattern.op == RtlOp::kNote) {
            continue;
          }
          if (IsCallPattern(cand.pattern) || IsControlFlowBoundaryPattern(cand.pattern)) {
            break;
          }
          if (cand.pattern.IsSet() && cand.pattern.children.size() == 2 &&
              cand.pattern.SetDest().IsPseudoReg() && cand.pattern.SetDest().RegNo() == r_val &&
              cand.pattern.SetSrc().op == RtlOp::kMem) {
            const bool has_unused =
                std::any_of(cand.reg_notes.begin(), cand.reg_notes.end(), [&](const RtlRegNote& n) {
                  return n.kind == RtlMachineMode::kRegUnused && n.datum.IsPseudoReg() &&
                         n.datum.RegNo() == r_val;
                });
            if (!has_unused && !cand.pattern.SetSrc().ContainsReg(r_val)) {
              for (const EntryMemEquivInfo& eq : entry_mem_equivs) {
                if (eq.mode == cand.pattern.SetDest().mode && eq.mem_src == cand.pattern.SetSrc()) {
                  match_i = k;
                  match_equiv = &eq;
                  break;
                }
              }
            }
            break;
          }
          if (pattern_writes_raw_mem(cand.pattern) || is_eliminable_reg_store(cand) ||
              InsnWritesOrClobbersRegOrEffHr(cand.pattern, reg_renumber, layout.gp64, layout.fp64,
                                             r_val, r_val_hr) ||
              InsnWritesOrClobbersRegOrEffHr(cand.pattern, reg_renumber, layout.gp64, layout.fp64,
                                             kStackPointerRegnum, kStackPointerRegnum) ||
              InsnWritesOrClobbersRegOrEffHr(cand.pattern, reg_renumber, layout.gp64, layout.fp64,
                                             kFramePointerRegnum, kFramePointerRegnum)) {
            break;
          }
        }
        if (match_equiv == nullptr) {
          continue;
        }
        auto has_reg_dead_for = [](const std::vector<RtlPatternAndNotes>& blk, size_t limit_excl,
                                   int target_p) {
          for (size_t m = 0; m < limit_excl && m < blk.size(); ++m) {
            for (const RtlRegNote& n : blk[m].reg_notes) {
              if (n.kind == RtlMachineMode::kRegDead && n.datum.IsPseudoReg() &&
                  n.datum.RegNo() == target_p) {
                return true;
              }
            }
          }
          return false;
        };
        if (has_reg_dead_for(insns, j + 1, match_equiv->pseudo) ||
            (b > 0 && has_reg_dead_for((*all_parsed_blocks)[0], (*all_parsed_blocks)[0].size(),
                                       match_equiv->pseudo))) {
          continue;
        }
        auto can_rotate_def_to = [&](size_t dest_pos) {
          const bool is_incoming_arg_slot = match_equiv->base_off >= layout.post_reload_tsize;
          const int64_t slot_bytes = std::max<int64_t>(1, MipsModeByteSize(match_equiv->mode));
          auto writes_same_frame_slot = [&](const RtlExpr& pat) {
            auto check_elem = [&](const RtlExpr& e) {
              if ((e.op != RtlOp::kSet && e.op != RtlOp::kClobber) || e.children.empty()) {
                return false;
              }
              const RtlExpr* d = &e.children[0];
              while ((d->op == RtlOp::kSubreg || d->op == RtlOp::kStrictLowPart ||
                      d->op == RtlOp::kZeroExtract || d->op == RtlOp::kSignExtract) &&
                     !d->children.empty()) {
                d = &d->children[0];
              }
              if (d->op != RtlOp::kMem || d->children.size() != 1) {
                return false;
              }
              const std::optional<int64_t> dst_off =
                  ExtractElimToRegOffset(d->children[0], match_equiv->base_reg);
              if (!dst_off.has_value()) {
                return false;
              }
              const int64_t dst_bytes = std::max<int64_t>(1, MipsModeByteSize(d->mode));
              return *dst_off < match_equiv->base_off + slot_bytes &&
                     match_equiv->base_off < *dst_off + dst_bytes;
            };
            if (pat.op == RtlOp::kParallel) {
              return std::any_of(pat.children.begin(), pat.children.end(), check_elem);
            }
            return check_elem(pat);
          };
          for (size_t k = dest_pos; k < match_equiv->def_idx; ++k) {
            if (InsnWritesOrClobbersRegOrEffHr(insns[k].pattern, reg_renumber, layout.gp64,
                                               layout.fp64, match_equiv->base_reg,
                                               match_equiv->base_reg)) {
              return false;
            }
            if (is_incoming_arg_slot) {
              if (writes_same_frame_slot(insns[k].pattern)) {
                return false;
              }
            } else {
              if (pattern_writes_raw_mem(insns[k].pattern) || is_eliminable_reg_store(insns[k]) ||
                  IsCallPattern(insns[k].pattern)) {
                return false;
              }
            }
          }
          return true;
        };
        if (b == 0 && match_equiv->def_idx < insns.size() && match_equiv->def_idx > match_i &&
            !can_rotate_def_to(match_i)) {
          continue;
        }
        const RtlExpr p_expr = RtlExpr::MakeReg(match_equiv->mode, match_equiv->pseudo);
        insns[match_i].pattern.children[1] = p_expr;
        insns[j].pattern.children[0].children[0].Mutate([&](RtlExpr& node) {
          if (node.IsPseudoReg() && node.RegNo() == r_val && node.mode == match_equiv->mode) {
            node = p_expr;
          }
        });
        if (!insns[j].pattern.ContainsReg(r_val)) {
          RemoveDeadOrUnusedNotesForReg(&insns[j].reg_notes, r_val);
          if (target_note_pseudos != nullptr) {
            target_note_pseudos->insert(r_val);
          }
        }
        if (target_note_pseudos != nullptr) {
          target_note_pseudos->insert(match_equiv->pseudo);
        }
        if (b == 0 && match_equiv->def_idx < insns.size()) {
          size_t early_pos = 0;
          while (early_pos < match_i && early_pos < insns.size()) {
            if (!IsLeadingRegArgCopyInsn(insns[early_pos]) &&
                !is_reg_equiv_def_insn(insns[early_pos], nullptr, nullptr)) {
              break;
            }
            ++early_pos;
          }
          size_t target_def_pos = std::min(early_pos, match_i);
          if (match_equiv->def_idx > target_def_pos && !can_rotate_def_to(target_def_pos)) {
            target_def_pos = match_i;
          }
          if (match_equiv->def_idx > target_def_pos) {
            std::rotate(insns.begin() + static_cast<ptrdiff_t>(target_def_pos),
                        insns.begin() + static_cast<ptrdiff_t>(match_equiv->def_idx),
                        insns.begin() + static_cast<ptrdiff_t>(match_equiv->def_idx + 1));
          }
        }
        return;
      }
    }
  }
}

// Mirrors `reload1.c:2331-2401, 3476-3499, 6929-6974`: when `spill_hard_reg(hr)`
// spilled one or more pseudos `p` (`reg_renumber[p] == hr`, without `REG_EQUIV`)
// in a block requiring spills, `alter_reg(p, hr)` allocated a shared
// `spill_stack_slot[hr]` at the top of the frame (after `reload1.c:658`'s
// pre-spilled slots), and `delete_output_reload` subsequently deleted all stack
// stores to that slot while restoring `reg_renumber[p] = hr`. Because those
// surviving allocated pseudos will be spilled again by `spill_hard_reg(hr)` on
// replay, reclaim one trailing unaccessed phantom slot (`s > last_accessed`)
// per distinct such `hr` in `proven_spill_regs`.
void ReclaimDeleteOutputReloadTrailingPhantoms(
    int opt_level, const MipsReloadFrameLayout& layout,
    const absl::flat_hash_set<int>& proven_spill_regs,
    const absl::btree_set<size_t>& delete_output_blocks,
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks,
    absl::flat_hash_map<int, int>* reg_renumber_ptr, int* frame_size_bytes,
    SpillReversalOutcome* spill_outcome, absl::btree_set<int>* already_reclaimed_hrs = nullptr,
    absl::btree_map<int, int>* unreclaimed_will_spill_hr_max_bytes = nullptr,
    absl::btree_set<int>* actually_reclaimed_hrs = nullptr) {
  if (opt_level <= 0 || reg_renumber_ptr == nullptr || spill_outcome == nullptr ||
      proven_spill_regs.empty()) {
    return;
  }
  absl::flat_hash_map<int, int>& reg_renumber = *reg_renumber_ptr;
  absl::btree_set<size_t> spilled_blocks(delete_output_blocks.begin(), delete_output_blocks.end());
  if (spilled_blocks.empty() && spill_outcome->reconstructed_pseudos.empty() &&
      all_parsed_blocks.size() == 1) {
    spilled_blocks.insert(0);
  }
  absl::btree_map<int, absl::btree_set<size_t>> pseudo_blocks;
  absl::btree_map<int, RtlMachineMode> pseudo_modes;
  absl::btree_map<int, std::pair<size_t, size_t>> single_block_span;
  absl::btree_map<int, int> pseudo_ref_count;
  absl::btree_set<int> reg_equiv_pseudos;
  absl::btree_set<int> explicit_hrs;
  std::vector<std::vector<size_t>> call_indices(all_parsed_blocks.size());
  for (size_t b = 0; b < all_parsed_blocks.size(); ++b) {
    for (size_t idx = 0; idx < all_parsed_blocks[b].size(); ++idx) {
      const RtlPatternAndNotes& insn = all_parsed_blocks[b][idx];
      if (IsCallPattern(insn.pattern)) {
        call_indices[b].push_back(idx);
      }
      bool has_reg_equiv = false;
      for (const RtlRegNote& note : insn.reg_notes) {
        if (note.kind == RtlMachineMode::kRegEquiv &&
            (note.datum.op == RtlOp::kConstInt || note.datum.op == RtlOp::kConstDouble ||
             note.datum.op == RtlOp::kSymbolRef || note.datum.op == RtlOp::kConst ||
             note.datum.op == RtlOp::kMem)) {
          has_reg_equiv = true;
          break;
        }
      }
      if (has_reg_equiv && insn.pattern.op == RtlOp::kSet && insn.pattern.children.size() == 2 &&
          insn.pattern.children[0].IsPseudoReg()) {
        reg_equiv_pseudos.insert(insn.pattern.children[0].RegNo());
      }
      auto scan_expr = [&](const RtlExpr& root, bool skip_hard_regs) {
        root.Visit([&](const RtlExpr& n) {
          if (n.IsPseudoReg()) {
            const int p = n.RegNo();
            ++pseudo_ref_count[p];
            if (spill_outcome->reconstructed_pseudos.contains(p)) {
              spilled_blocks.insert(b);
            }
            pseudo_blocks[p].insert(b);
            auto sit = single_block_span.find(p);
            if (sit == single_block_span.end()) {
              single_block_span.emplace(p, std::make_pair(idx, idx));
            } else {
              sit->second.first = std::min(sit->second.first, idx);
              sit->second.second = std::max(sit->second.second, idx);
            }
            auto mit = pseudo_modes.find(p);
            if (mit == pseudo_modes.end() ||
                MipsModeByteSize(n.mode) > MipsModeByteSize(mit->second)) {
              pseudo_modes[p] = n.mode;
            }
          } else if (!skip_hard_regs && n.IsHardReg()) {
            const int hr = n.RegNo();
            const int nw = std::max(1, MipsHardRegNregs(hr, n.mode, layout.gp64, layout.fp64));
            for (int w = 0; w < nw && hr + w < kFirstPseudoRegister; ++w) {
              explicit_hrs.insert(hr + w);
            }
          }
        });
      };
      if (insn.pattern.op == RtlOp::kParallel && !IsCallPattern(insn.pattern)) {
        for (const RtlExpr& ch : insn.pattern.children) {
          scan_expr(ch, /*skip_hard_regs=*/ch.op == RtlOp::kClobber);
        }
      } else {
        scan_expr(insn.pattern, /*skip_hard_regs=*/false);
      }
    }
  }
  absl::btree_set<int> non_clobber_pseudos;
  for (const auto& blk_insns : all_parsed_blocks) {
    for (const RtlPatternAndNotes& insn : blk_insns) {
      auto mark_non_clob = [&](const RtlExpr& expr) {
        expr.Visit([&](const RtlExpr& n) {
          if (n.IsPseudoReg()) non_clobber_pseudos.insert(n.RegNo());
        });
      };
      if (insn.pattern.op == RtlOp::kParallel) {
        for (const RtlExpr& ch : insn.pattern.children) {
          if (ch.op != RtlOp::kClobber) mark_non_clob(ch);
        }
      } else if (insn.pattern.op != RtlOp::kClobber) {
        mark_non_clob(insn.pattern);
      }
    }
  }
  absl::btree_set<int> will_spill_hrs;
  absl::btree_set<int> will_spill_has_non_clobber;
  absl::btree_set<int> will_spill_has_multiword;
  absl::btree_map<int, std::vector<int>> will_spill_pseudos_by_hr;
  bool has_unalloc_multiword_reconstructed = false;
  for (int rp : spill_outcome->reconstructed_pseudos) {
    if (reg_renumber.contains(rp)) continue;
    if (const auto mit = pseudo_modes.find(rp);
        mit != pseudo_modes.end() && MipsModeByteSize(mit->second) > 4) {
      has_unalloc_multiword_reconstructed = true;
      break;
    }
  }
  for (const auto& [p, blks] : pseudo_blocks) {
    if (reg_equiv_pseudos.contains(p)) {
      continue;
    }
    const auto rit = reg_renumber.find(p);
    if (rit == reg_renumber.end() || rit->second < 0 || rit->second >= kFirstPseudoRegister) {
      continue;
    }
    const bool in_spilled_region =
        (blks.size() > 1) || (!blks.empty() && spilled_blocks.contains(*blks.begin()));
    if (!in_spilled_region) {
      continue;
    }
    const int hr = rit->second;
    const auto mit = pseudo_modes.find(p);
    const RtlMachineMode m = (mit != pseudo_modes.end()) ? mit->second : RtlMachineMode::kSI;
    const int nw = std::max(1, MipsHardRegNregs(hr, m, layout.gp64, layout.fp64));
    int first_spill_hr = -1;
    for (int w = 0; w < nw && hr + w < kFirstPseudoRegister; ++w) {
      // Mirrors `reload1.c:486, 709, 2221, 3646-3665`: on MIPS (not
      // `SMALL_REGISTER_CLASSES`), registers explicitly used in RTL
      // (`regs_explicitly_used`) and `HARD_FRAME_POINTER_REGNUM` (30) are in
      // `bad_spill_regs` / `forbidden_regs` and cannot be chosen by
      // `new_spill_reg` -> `spill_hard_reg`. A reload that reused such a reg
      // (e.g. dying-input reuse) never spills other pseudos assigned to it.
      if (proven_spill_regs.contains(hr + w) && !explicit_hrs.contains(hr + w) &&
          hr + w != kFramePointerRegnum) {
        first_spill_hr = hr + w;
        break;
      }
    }
    if (first_spill_hr >= 0 &&
        (already_reclaimed_hrs == nullptr || !already_reclaimed_hrs->contains(first_spill_hr))) {
      will_spill_hrs.insert(first_spill_hr);
      if (non_clobber_pseudos.contains(p)) {
        will_spill_has_non_clobber.insert(first_spill_hr);
      }
      if (nw > 1) {
        will_spill_has_multiword.insert(first_spill_hr);
      }
      if (nw == 1) {
        will_spill_pseudos_by_hr[hr].push_back(p);
      }
    }
  }
  // Mirrors `reload1.c:2363-2401, 5926-5931`: `emit_reload_insns` may update
  // `reg_renumber[p]` to the temporary reload register after `delete_output_reload`,
  // splitting disjoint pseudos that originally shared `spill_stack_slot[from_reg]`
  // across distinct hard registers. When `will_spill_hrs.size()` exceeds the
  // trailing unaccessed phantom slots available in the frame, consolidate
  // non-overlapping single-block pseudos onto a shared same-bank `from_reg`.
  auto same_bank = [](int h1, int h2) {
    return (h1 >= 0 && h1 < 32 && h2 >= 0 && h2 < 32) ||
           (h1 >= 32 && h1 < 64 && h2 >= 32 && h2 < 64);
  };
  auto is_call_used_hr = [](int hr) {
    return (hr >= 2 && hr <= 15) || hr == 24 || hr == 25 || (hr >= 32 && hr <= 51);
  };
  auto pseudo_conflicts_hr = [&](int p, int target_hr) -> bool {
    const auto bit = pseudo_blocks.find(p);
    if (bit == pseudo_blocks.end() || bit->second.size() != 1) {
      return true;
    }
    const size_t pb = *bit->second.begin();
    const auto [p_lo, p_hi] = single_block_span.at(p);
    if (is_call_used_hr(target_hr)) {
      for (size_t ci : call_indices[pb]) {
        if (ci > p_lo && ci < p_hi) {
          return true;
        }
      }
    }
    for (const auto& [q, q_hr] : reg_renumber) {
      if (q == p || q_hr < 0) {
        continue;
      }
      const auto qmit = pseudo_modes.find(q);
      const RtlMachineMode qm = (qmit != pseudo_modes.end()) ? qmit->second : RtlMachineMode::kSI;
      const int qnw = std::max(1, MipsHardRegNregs(q_hr, qm, layout.gp64, layout.fp64));
      if (target_hr < q_hr || target_hr >= q_hr + qnw) {
        continue;
      }
      const auto qbit = pseudo_blocks.find(q);
      if (qbit == pseudo_blocks.end() || !qbit->second.contains(pb)) {
        continue;
      }
      if (qbit->second.size() > 1) {
        return true;
      }
      const auto [q_lo, q_hi] = single_block_span.at(q);
      if (std::max(p_lo, q_lo) < std::min(p_hi, q_hi)) {
        return true;
      }
    }
    return false;
  };
  if (spill_outcome->trailing_phantom_count > 0) {
    while (will_spill_hrs.size() > spill_outcome->trailing_phantom_count) {
      bool merged = false;
      for (auto src_it = will_spill_hrs.rbegin(); src_it != will_spill_hrs.rend() && !merged;
           ++src_it) {
        const int hr_src = *src_it;
        const auto pit = will_spill_pseudos_by_hr.find(hr_src);
        if (pit == will_spill_pseudos_by_hr.end() || pit->second.empty()) {
          continue;
        }
        for (int hr_dst : will_spill_hrs) {
          if (hr_dst >= hr_src || !same_bank(hr_src, hr_dst)) {
            continue;
          }
          // Mirrors `reload1.c:2362-2401, 6254-6262`: when `hr_src` holds only
          // `REG_UNUSED` `PARALLEL` clobbers (which allocate an unaccessed
          // `spill_stack_slot[hr_src]`) on the odd half of a 2-reg group whose
          // even half `hr_dst` holds a multi-word non-clobber occupant that
          // can share its accessed slot with an unallocated multi-word spill
          // pseudo, keep `hr_src` distinct so `hr_src` accounts for the
          // unaccessed trailing phantom slot.
          if (!will_spill_has_non_clobber.contains(hr_src) &&
              will_spill_has_non_clobber.contains(hr_dst) &&
              will_spill_has_multiword.contains(hr_dst) && has_unalloc_multiword_reconstructed) {
            continue;
          }
          bool all_ok = true;
          for (int p : pit->second) {
            if (pseudo_conflicts_hr(p, hr_dst)) {
              all_ok = false;
              break;
            }
          }
          if (all_ok) {
            for (int p : pit->second) {
              reg_renumber[p] = hr_dst;
              will_spill_pseudos_by_hr[hr_dst].push_back(p);
            }
            will_spill_pseudos_by_hr.erase(hr_src);
            will_spill_hrs.erase(hr_src);
            merged = true;
            break;
          }
        }
      }
      if (!merged) {
        break;
      }
    }
  }

  // Mirrors `reload1.c:3591-3599, 3628-3711, 5926-5931`: because
  // `emit_reload_insns` overwrote `reg_renumber[p]` with the temporary reload
  // register, a surviving `will_spill_hr` may now sit at a higher regno than a
  // non-spill register with equal `uses`, losing the `hard_reg_use_compare` tie
  // on replay. Relocate its `delete_output_reload` pseudos onto the lowest
  // unoccupied compatible same-bank register in `proven_spill_regs`.
  absl::btree_map<int, int> hr_uses;
  for (const auto& [p, hr] : reg_renumber) {
    if (p < kFirstPseudoRegister || hr < 0 || hr >= kFirstPseudoRegister) {
      continue;
    }
    const auto mit = pseudo_modes.find(p);
    const RtlMachineMode m = (mit != pseudo_modes.end()) ? mit->second : RtlMachineMode::kSI;
    const int p_refs = pseudo_ref_count.contains(p) ? pseudo_ref_count.at(p) : 0;
    const int nw = std::max(1, MipsHardRegNregs(hr, m, layout.gp64, layout.fp64));
    for (int w = 0; w < nw && hr + w < kFirstPseudoRegister; ++w) {
      hr_uses[hr + w] += p_refs;
    }
  }
  absl::btree_set<int> sorted_proven_spill(proven_spill_regs.begin(), proven_spill_regs.end());
  const std::vector<int> spill_hr_snapshot(will_spill_hrs.begin(), will_spill_hrs.end());
  for (int hr_src : spill_hr_snapshot) {
    const auto pit = will_spill_pseudos_by_hr.find(hr_src);
    if (pit == will_spill_pseudos_by_hr.end() || pit->second.empty()) {
      continue;
    }
    const bool is_fpr = (hr_src >= 32 && hr_src < 64);
    const int bank_lo = is_fpr ? 32 : 2;
    const int bank_hi = is_fpr ? 63 : 25;
    const int bank_step = (is_fpr && !layout.fp64) ? 2 : 1;
    std::pair<int, int> min_non_spill_rank = {std::numeric_limits<int>::max(),
                                              std::numeric_limits<int>::max()};
    for (int r = bank_lo; r <= bank_hi; r += bank_step) {
      if (proven_spill_regs.contains(r) || explicit_hrs.contains(r)) {
        continue;
      }
      const int r_uses = hr_uses.contains(r) ? hr_uses.at(r) : 0;
      min_non_spill_rank = std::min(min_non_spill_rank, std::make_pair(r_uses, r));
    }
    const int src_uses = hr_uses.contains(hr_src) ? hr_uses.at(hr_src) : 0;
    if (std::make_pair(src_uses, hr_src) < min_non_spill_rank) {
      continue;
    }
    for (int hr_dst : sorted_proven_spill) {
      if (hr_dst >= hr_src || !same_bank(hr_src, hr_dst) || hr_dst < bank_lo || hr_dst > bank_hi ||
          ((hr_dst - bank_lo) % bank_step) != 0 || explicit_hrs.contains(hr_dst) ||
          will_spill_hrs.contains(hr_dst) || (hr_uses.contains(hr_dst) && hr_uses.at(hr_dst) > 0) ||
          std::make_pair(src_uses, hr_dst) >= min_non_spill_rank) {
        continue;
      }
      bool all_ok = true;
      for (int p : pit->second) {
        if (pseudo_conflicts_hr(p, hr_dst)) {
          all_ok = false;
          break;
        }
      }
      if (all_ok) {
        std::vector<int> moved = std::move(pit->second);
        for (int p : moved) {
          reg_renumber[p] = hr_dst;
        }
        hr_uses[hr_dst] = src_uses;
        hr_uses[hr_src] = 0;
        will_spill_pseudos_by_hr.erase(hr_src);
        will_spill_pseudos_by_hr[hr_dst] = std::move(moved);
        will_spill_hrs.erase(hr_src);
        will_spill_hrs.insert(hr_dst);
        break;
      }
    }
  }

  size_t reclaim = std::min({will_spill_hrs.size(), spill_outcome->trailing_phantom_count,
                             spill_outcome->phantom_pseudos.size()});
  const size_t reclaimed_phantoms = reclaim;
  while (reclaim > 0) {
    spill_outcome->phantom_pseudos.pop_back();
    --spill_outcome->trailing_phantom_count;
    --reclaim;
  }
  // Mirrors `reload1.c:2331-2401, 6929-6974`: when `delete_output_reload`
  // deleted EVERY store to `spill_stack_slot[hr]`, Step 3 saw zero referenced
  // spill slots (`last_accessed < 0`) and left those `8`-byte slots inside
  // `frame_size_bytes` (`unaccessed_top_slots`). Subtract one `8`-byte slot per
  // remaining `will_spill_hr` so replay `spill_hard_reg(hr)` re-allocates into
  // the exact original frame size.
  size_t frame_slots_reclaimed = 0;
  if (will_spill_hrs.size() > reclaimed_phantoms && spill_outcome->unaccessed_top_slots > 0 &&
      frame_size_bytes != nullptr) {
    frame_slots_reclaimed =
        std::min(will_spill_hrs.size() - reclaimed_phantoms, spill_outcome->unaccessed_top_slots);
    *frame_size_bytes =
        std::max(0, *frame_size_bytes - static_cast<int>(8 * frame_slots_reclaimed));
    spill_outcome->unaccessed_top_slots -= frame_slots_reclaimed;
  }
  const size_t total_reclaimed = reclaimed_phantoms + frame_slots_reclaimed;
  if ((unreclaimed_will_spill_hr_max_bytes != nullptr && will_spill_hrs.size() > total_reclaimed) ||
      (actually_reclaimed_hrs != nullptr && total_reclaimed > 0)) {
    std::vector<std::tuple<int, int, int>> ranked_hrs;
    ranked_hrs.reserve(will_spill_hrs.size());
    for (int hr : will_spill_hrs) {
      int max_bytes = 0;
      if (const auto pit = will_spill_pseudos_by_hr.find(hr);
          pit != will_spill_pseudos_by_hr.end()) {
        for (int p : pit->second) {
          const auto mit = pseudo_modes.find(p);
          const RtlMachineMode m = (mit != pseudo_modes.end()) ? mit->second : RtlMachineMode::kSI;
          max_bytes = std::max(max_bytes, MipsModeByteSize(m));
        }
      }
      // A `will_spill_hr` whose occupants are all `REG_UNUSED` `PARALLEL`
      // clobbers always allocates an unaccessed `spill_stack_slot[hr]`
      // (`reload1.c:2331-2385, 6254-6262`), so it accounts for reclaimed
      // unaccessed phantom slots ahead of non-clobber `will_spill_hrs`.
      const int clobber_only_prio = will_spill_has_non_clobber.contains(hr) ? 0 : 1;
      ranked_hrs.emplace_back(clobber_only_prio, max_bytes, hr);
    }
    std::sort(ranked_hrs.begin(), ranked_hrs.end(), [](const auto& a, const auto& b) {
      if (std::get<0>(a) != std::get<0>(b)) return std::get<0>(a) > std::get<0>(b);
      if (std::get<1>(a) != std::get<1>(b)) return std::get<1>(a) > std::get<1>(b);
      return std::get<2>(a) < std::get<2>(b);
    });
    if (actually_reclaimed_hrs != nullptr) {
      for (size_t idx = 0; idx < total_reclaimed && idx < ranked_hrs.size(); ++idx) {
        actually_reclaimed_hrs->insert(std::get<2>(ranked_hrs[idx]));
      }
    }
    if (unreclaimed_will_spill_hr_max_bytes != nullptr) {
      for (size_t idx = total_reclaimed; idx < ranked_hrs.size(); ++idx) {
        const int max_bytes = std::get<1>(ranked_hrs[idx]);
        const int hr = std::get<2>(ranked_hrs[idx]);
        (*unreclaimed_will_spill_hr_max_bytes)[hr] =
            std::max((*unreclaimed_will_spill_hr_max_bytes)[hr], max_bytes);
      }
    }
  }
  if (already_reclaimed_hrs != nullptr) {
    already_reclaimed_hrs->insert(will_spill_hrs.begin(), will_spill_hrs.end());
  }
}

// Mirrors `reload1.c:2331-2401` (specifically `2362-2401`, `alter_reg` slot
// reuse/widening) and `reload1.c:3499` (`spill_hard_reg`): when an existing
// smaller-mode pseudo (e.g., an `SImode` `match_scratch` clobber pseudo)
// occupies proven spill hard reg `hr` alongside a wider-mode (`DImode`)
// tail-spilled pseudo re-attached to `hr` by `RestoreTailSpilledHardRegOccupants`,
// `spill_hard_reg(hr)` allocates an unaccessed `spill_stack_slot[hr]` ahead of
// the wider tail spill because `alter_reg` cannot reuse a narrower slot. Once
// tail spills above that interior phantom are re-attached, reclaim the newly
// trailing phantom so replay does not allocate an extra 8-byte slot.
void ReclaimInteriorSpillSlotPhantomsAfterTailRestore(
    int opt_level, const absl::btree_map<int, int>& unreclaimed_will_spill_hr_max_bytes,
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks,
    const absl::flat_hash_map<int, int>& reg_renumber, SpillReversalOutcome* spill_outcome) {
  if (opt_level <= 0 || spill_outcome == nullptr || spill_outcome->phantom_pseudos.empty() ||
      unreclaimed_will_spill_hr_max_bytes.empty()) {
    return;
  }
  absl::btree_map<int, int> reconstructed_max_bytes;
  for (const auto& blk_insns : all_parsed_blocks) {
    for (const RtlPatternAndNotes& insn : blk_insns) {
      insn.pattern.Visit([&](const RtlExpr& n) {
        if (n.IsPseudoReg() && spill_outcome->reconstructed_pseudos.contains(n.RegNo())) {
          const int p = n.RegNo();
          reconstructed_max_bytes[p] =
              std::max(reconstructed_max_bytes[p], MipsModeByteSize(n.mode));
        }
      });
    }
  }
  size_t extra_unaccessed_slots = 0;
  for (const auto& [hr, existing_bytes] : unreclaimed_will_spill_hr_max_bytes) {
    if (existing_bytes <= 0) continue;
    bool has_wider = false, has_narrow_or_eq = false;
    for (int s : spill_outcome->reconstructed_pseudos) {
      const auto rit = reg_renumber.find(s);
      if (rit == reg_renumber.end() || rit->second != hr) continue;
      const auto mit = reconstructed_max_bytes.find(s);
      const int sb = (mit != reconstructed_max_bytes.end() && mit->second > 0) ? mit->second : 4;
      if (sb > existing_bytes) {
        has_wider = true;
      } else {
        has_narrow_or_eq = true;
        break;
      }
    }
    if (has_wider && !has_narrow_or_eq) ++extra_unaccessed_slots;
  }
  while (extra_unaccessed_slots > 0 && !spill_outcome->phantom_pseudos.empty()) {
    const int ph = spill_outcome->phantom_pseudos.back();
    const bool has_unallocated_above =
        std::any_of(spill_outcome->reconstructed_pseudos.begin(),
                    spill_outcome->reconstructed_pseudos.end(), [&](int p) {
                      if (p <= ph) return false;
                      const auto rit = reg_renumber.find(p);
                      return rit == reg_renumber.end() || rit->second < 0;
                    });
    if (has_unallocated_above) break;
    spill_outcome->phantom_pseudos.pop_back();
    if (spill_outcome->trailing_phantom_count > 0) --spill_outcome->trailing_phantom_count;
    --extra_unaccessed_slots;
  }
}

// Mirrors `reload1.c:2182, 3476-3499, 3628-3712` (`alter_reg`, `spill_hard_reg`,
// `order_regs_for_reload`): when a proven spill register `hr` was occupied
// pre-reload by a `REG_EQUIV (const_int / const_double)` pseudo `q`, `reload`
// Mirrors `reload1.c:3445-3508, 3690-3711` (`spill_hard_reg`,
// `order_regs_for_reload`) and `global.c:614-775`: when `global_alloc`
// allocated a `REG_EQUIV (const_int / const_double)` pseudo `q` to `hr`,
// `reload` spilled `hr` and rematerialized `q` without allocating a stack
// slot, leaving `hr` empty in `reg_renumber`. If an unallocated spilled pseudo
// `s` (or a higher-numbered allocated FP pseudo when every non-spill FPR is
// occupied) could now grab that empty `hr` during `global_alloc`, re-attach an
// overlapping unallocated `REG_EQUIV (const_int / const_double)` pseudo `q`
// onto `hr` so `global_alloc` preserves the remaining assignments while
// `reload` spills `hr` cleanly with zero extra stack slots.
// Mirrors `flow.c:434-472, 1385-1455, 2067, 2501` (`basic_block_loop_depth` /
// `loop_depth`): computes per-instruction loop depth using explicit
// `NOTE_INSN_LOOP_BEG`/`NOTE_INSN_LOOP_END` notes when present, falling back to
// dominator natural-loop block depths when loop notes are absent.
std::vector<std::vector<int>> ComputePerInsnLoopDepths(
    const RtlControlFlowGraph& cfg,
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks) {
  const size_t n_blocks = all_parsed_blocks.size();
  std::vector<std::vector<int>> depths(n_blocks);
  bool has_loop_notes = false;
  for (size_t b = 0; b < n_blocks && !has_loop_notes; ++b) {
    for (const RtlPatternAndNotes& insn : all_parsed_blocks[b]) {
      if (insn.pattern.op == RtlOp::kNote && !insn.pattern.generic_items.empty() &&
          (insn.pattern.generic_items[0].text == "NOTE_INSN_LOOP_BEG" ||
           insn.pattern.generic_items[0].text == "NOTE_INSN_LOOP_END")) {
        has_loop_notes = true;
        break;
      }
    }
  }
  if (has_loop_notes) {
    int depth = 1;
    for (size_t b = 0; b < n_blocks; ++b) {
      depths[b].reserve(all_parsed_blocks[b].size());
      for (const RtlPatternAndNotes& insn : all_parsed_blocks[b]) {
        if (insn.pattern.op == RtlOp::kNote && !insn.pattern.generic_items.empty()) {
          if (insn.pattern.generic_items[0].text == "NOTE_INSN_LOOP_BEG") {
            ++depth;
          } else if (insn.pattern.generic_items[0].text == "NOTE_INSN_LOOP_END") {
            depth = std::max(1, depth - 1);
          }
        }
        depths[b].push_back(depth);
      }
    }
    return depths;
  }
  const std::vector<int> block_depths = ComputeNaturalLoopBlockDepths(cfg);
  for (size_t b = 0; b < n_blocks; ++b) {
    const int d = (b < block_depths.size()) ? block_depths[b] : 1;
    depths[b].assign(all_parsed_blocks[b].size(), d);
  }
  return depths;
}

absl::btree_set<int> ComputeCallCrossingPseudos(
    const RtlControlFlowGraph& cfg,
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks);

void RestoreSpilledRegEquivSpillRegOccupants(
    int opt_level, const MipsReloadFrameLayout& layout,
    const absl::flat_hash_set<int>& proven_spill_regs, const SpillReversalOutcome& spill_outcome,
    std::vector<std::vector<RtlPatternAndNotes>>* all_parsed_blocks_ptr,
    absl::btree_set<int>* reattached_const_equiv_out, RtlControlFlowGraph* out) {
  if (opt_level <= 0 || out == nullptr || all_parsed_blocks_ptr == nullptr ||
      proven_spill_regs.empty()) {
    return;
  }
  auto& all_parsed_blocks = *all_parsed_blocks_ptr;
  auto is_gpr_alloc = [](int hr) { return hr >= 2 && hr <= 25; };
  auto is_fpr_alloc = [](int hr) { return hr >= 32 && hr <= 63; };
  auto is_call_used_hr = [](int hr) {
    return (hr >= 2 && hr <= 15) || hr == 24 || hr == 25 || (hr >= 32 && hr <= 51);
  };

  absl::btree_set<int> occupied_hrs;
  absl::btree_map<int, int> orig_uses;
  absl::btree_map<int, int> pseudo_ref_count;
  absl::btree_map<int, RtlMachineMode> pseudo_modes;
  absl::btree_map<int, absl::btree_set<size_t>> pseudo_blocks;
  absl::btree_map<int, std::pair<size_t, size_t>> single_block_span;
  absl::btree_map<int, std::pair<size_t, size_t>> pseudo_def_loc;
  absl::btree_set<int> const_equiv_pseudos;
  absl::btree_map<int, int> pseudo_set_count;
  absl::btree_set<int> explicit_hrs;
  const std::vector<std::vector<int>> insn_loop_depths =
      ComputePerInsnLoopDepths(*out, all_parsed_blocks);

  for (size_t b = 0; b < all_parsed_blocks.size(); ++b) {
    for (size_t idx = 0; idx < all_parsed_blocks[b].size(); ++idx) {
      const RtlPatternAndNotes& insn = all_parsed_blocks[b][idx];
      const int insn_depth = insn_loop_depths[b][idx];
      int def_p = -1;
      if (insn.pattern.op == RtlOp::kSet && insn.pattern.children.size() == 2 &&
          insn.pattern.children[0].IsPseudoReg()) {
        def_p = insn.pattern.children[0].RegNo();
        ++pseudo_set_count[def_p];
        pseudo_def_loc[def_p] = {b, idx};
        for (const RtlRegNote& note : insn.reg_notes) {
          if (note.kind == RtlMachineMode::kRegEquiv &&
              (note.datum.op == RtlOp::kConstInt || note.datum.op == RtlOp::kConstDouble)) {
            const_equiv_pseudos.insert(def_p);
            break;
          }
        }
      }
      insn.pattern.Visit([&](const RtlExpr& n) {
        if (n.IsPseudoReg()) {
          const int p = n.RegNo();
          pseudo_ref_count[p] += insn_depth;
          pseudo_blocks[p].insert(b);
          auto sit = single_block_span.find(p);
          if (sit == single_block_span.end()) {
            single_block_span.emplace(p, std::make_pair(idx, idx));
          } else {
            sit->second.first = std::min(sit->second.first, idx);
            sit->second.second = std::max(sit->second.second, idx);
          }
          auto mit = pseudo_modes.find(p);
          if (mit == pseudo_modes.end() ||
              MipsModeByteSize(n.mode) > MipsModeByteSize(mit->second)) {
            pseudo_modes[p] = n.mode;
          }
        } else if (n.IsHardReg()) {
          const int hr = n.RegNo();
          const int nw = std::max(1, MipsHardRegNregs(hr, n.mode, layout.gp64, layout.fp64));
          for (int w = 0; w < nw && hr + w < kFirstPseudoRegister; ++w) {
            explicit_hrs.insert(hr + w);
          }
        }
      });
    }
  }
  if (const_equiv_pseudos.empty()) {
    return;
  }
  for (const auto& [p, hr] : out->sideband.reg_renumber) {
    if (p < kFirstPseudoRegister || hr < 0 || hr >= kFirstPseudoRegister) {
      continue;
    }
    const auto rit = pseudo_ref_count.find(p);
    if (rit == pseudo_ref_count.end() || rit->second <= 0) {
      continue;
    }
    const auto mit = pseudo_modes.find(p);
    const RtlMachineMode m = (mit != pseudo_modes.end()) ? mit->second : RtlMachineMode::kSI;
    const int p_refs = rit->second;
    const int nw = std::max(1, MipsHardRegNregs(hr, m, layout.gp64, layout.fp64));
    for (int w = 0; w < nw && hr + w < kFirstPseudoRegister; ++w) {
      occupied_hrs.insert(hr + w);
      orig_uses[hr + w] += p_refs;
    }
  }

  const absl::btree_set<int> call_crossing_pseudos =
      ComputeCallCrossingPseudos(*out, all_parsed_blocks);

  absl::btree_set<int> unoccupied_spill_hrs;
  for (int hr : proven_spill_regs) {
    if ((is_gpr_alloc(hr) || is_fpr_alloc(hr)) && !occupied_hrs.contains(hr) &&
        !explicit_hrs.contains(hr)) {
      unoccupied_spill_hrs.insert(hr);
    }
  }
  if (unoccupied_spill_hrs.empty()) {
    return;
  }

  // Identify unallocated spilled pseudos (or higher-regno allocated FP pseudos
  // when every non-spill FPR is occupied) that could legally grab an unoccupied
  // proven spill register during `global_alloc`.
  absl::btree_set<int> claimed_const_equiv;
  for (int hr : unoccupied_spill_hrs) {
    if (occupied_hrs.contains(hr)) {
      continue;
    }
    const bool hr_is_fpr = is_fpr_alloc(hr);
    const bool hr_call_used = is_call_used_hr(hr);

    // Mirrors `reload1.c:3690-3711` (`order_regs_for_reload`): `uses == 0`
    // registers always precede `uses > 0` registers, and non-zero registers
    // sort ascending by `(uses, regno)`. Never populate `hr` if any allocatable
    // non-spill, non-explicit register in the same bank is still unoccupied
    // (`uses == 0`), and only pick a `REG_EQUIV` pseudo whose `(q_refs, hr)`
    // remains strictly before every occupied non-spill register in that bank.
    const int bank_lo = hr_is_fpr ? 32 : 2;
    const int bank_hi = hr_is_fpr ? 63 : 25;
    const int bank_step = (hr_is_fpr && !layout.fp64) ? 2 : 1;
    bool has_free_non_spill_reg = false;
    std::pair<int, int> min_non_spill_rank = {std::numeric_limits<int>::max(),
                                              std::numeric_limits<int>::max()};
    for (int r = bank_lo; r <= bank_hi; r += bank_step) {
      if (proven_spill_regs.contains(r) || explicit_hrs.contains(r)) {
        continue;
      }
      if (!occupied_hrs.contains(r)) {
        has_free_non_spill_reg = true;
        break;
      }
      const int r_uses = orig_uses.contains(r) ? orig_uses.at(r) : 0;
      min_non_spill_rank = std::min(min_non_spill_rank, std::make_pair(r_uses, r));
    }
    if (has_free_non_spill_reg || min_non_spill_rank.first == std::numeric_limits<int>::max()) {
      continue;
    }

    absl::btree_set<int> threatened;
    for (int s : spill_outcome.reconstructed_pseudos) {
      if (out->sideband.reg_renumber.contains(s)) {
        continue;
      }
      const auto mit = pseudo_modes.find(s);
      if (mit == pseudo_modes.end()) {
        continue;
      }
      const bool s_is_fp =
          (mit->second == RtlMachineMode::kSF || mit->second == RtlMachineMode::kDF);
      if (s_is_fp != hr_is_fpr) {
        continue;
      }
      const auto bit = pseudo_blocks.find(s);
      if (bit == pseudo_blocks.end() || bit->second.empty()) {
        continue;
      }
      if (hr_call_used && call_crossing_pseudos.contains(s)) {
        continue;
      }
      threatened.insert(s);
    }
    if (threatened.empty() && hr_is_fpr) {
      // Every non-spill FPR is occupied (`!has_free_non_spill_reg`). Any
      // allocated FP pseudo occupying a higher-numbered non-spill FPR `p_hr > hr`
      // could otherwise steal this empty spill FPR during `global_alloc`
      // (`global.c:614-775`).
      for (const auto& [p, p_hr] : out->sideband.reg_renumber) {
        if (p < kFirstPseudoRegister || p_hr <= hr || !is_fpr_alloc(p_hr) ||
            proven_spill_regs.contains(p_hr)) {
          continue;
        }
        const auto bit = pseudo_blocks.find(p);
        if (bit == pseudo_blocks.end() || bit->second.empty()) {
          continue;
        }
        if (hr_call_used && call_crossing_pseudos.contains(p)) {
          continue;
        }
        threatened.insert(p);
      }
    }
    if (threatened.empty()) {
      continue;
    }

    int best_q = -1;
    int best_nw = 1;
    int best_hits = 0;
    for (int q : const_equiv_pseudos) {
      if (claimed_const_equiv.contains(q) || out->sideband.reg_renumber.contains(q)) {
        continue;
      }
      const auto set_it = pseudo_set_count.find(q);
      if (set_it == pseudo_set_count.end() || set_it->second != 1) {
        continue;
      }
      const auto qbit = pseudo_blocks.find(q);
      if (qbit == pseudo_blocks.end() || qbit->second.empty()) {
        continue;
      }
      const auto qmit = pseudo_modes.find(q);
      if (qmit == pseudo_modes.end()) {
        continue;
      }
      const bool q_is_fp =
          (qmit->second == RtlMachineMode::kSF || qmit->second == RtlMachineMode::kDF);
      if (q_is_fp != hr_is_fpr) {
        continue;
      }
      const int nw = std::max(1, MipsHardRegNregs(hr, qmit->second, layout.gp64, layout.fp64));
      if (nw > 1) {
        if (nw != 2 || (hr & 1) != 0 || !unoccupied_spill_hrs.contains(hr + 1) ||
            occupied_hrs.contains(hr + 1)) {
          continue;
        }
      }
      const int q_refs = pseudo_ref_count.contains(q) ? pseudo_ref_count.at(q) : 2;
      if (std::make_pair(q_refs, hr) >= min_non_spill_rank ||
          (nw == 2 && std::make_pair(q_refs, hr + 1) >= min_non_spill_rank)) {
        continue;
      }
      const bool span_call_used = hr_call_used || (nw == 2 && is_call_used_hr(hr + 1));
      if (span_call_used && call_crossing_pseudos.contains(q)) {
        continue;
      }
      int hits = 0;
      for (int s : threatened) {
        const auto sbit = pseudo_blocks.find(s);
        if (sbit == pseudo_blocks.end()) {
          continue;
        }
        bool shares_block = false;
        for (size_t qb : qbit->second) {
          if (sbit->second.contains(qb)) {
            shares_block = true;
            break;
          }
        }
        if (!shares_block) {
          continue;
        }
        if (qbit->second.size() > 1 || sbit->second.size() > 1) {
          ++hits;
        } else {
          const auto [q_lo, q_hi] = single_block_span.at(q);
          const auto [s_lo, s_hi] = single_block_span.at(s);
          if (std::max(q_lo, s_lo) < std::min(q_hi, s_hi)) {
            ++hits;
          }
        }
      }
      if (hits > best_hits || (hits == best_hits && hits > 0 && (best_q < 0 || q < best_q))) {
        best_q = q;
        best_nw = nw;
        best_hits = hits;
      }
    }
    if (best_q >= 0) {
      out->sideband.reg_renumber[best_q] = hr;
      claimed_const_equiv.insert(best_q);
      if (reattached_const_equiv_out != nullptr) {
        reattached_const_equiv_out->insert(best_q);
      }
      for (int w = 0; w < best_nw; ++w) {
        occupied_hrs.insert(hr + w);
      }
    }
  }

  // Mirrors `global.c:586-608` (`allocno_compare`): in a dedicated loop
  // preheader holding multiple `const_double` `REG_EQUIV` defs (including
  // freshly restored spill-reg occupants), order contiguous `const_double`
  // `REG_EQUIV` defs by descending assigned hard-reg number so shorter
  // `live_length` naturally receives lower hard-reg numbers (`32, 34, 36, ...`)
  // without inflating `reg_n_refs`.
  if (!claimed_const_equiv.empty()) {
    absl::btree_set<size_t> touched_blocks;
    for (int q : claimed_const_equiv) {
      if (const auto it = pseudo_def_loc.find(q); it != pseudo_def_loc.end()) {
        touched_blocks.insert(it->second.first);
      }
    }
    auto get_cd_equiv_hr = [&](const RtlPatternAndNotes& insn) -> int {
      if (insn.pattern.op != RtlOp::kSet || insn.pattern.children.size() != 2 ||
          !insn.pattern.children[0].IsPseudoReg() ||
          insn.pattern.children[1].op != RtlOp::kConstDouble) {
        return -1;
      }
      const auto ren_it = out->sideband.reg_renumber.find(insn.pattern.children[0].RegNo());
      if (ren_it == out->sideband.reg_renumber.end() || ren_it->second < 32 ||
          ren_it->second >= 64) {
        return -1;
      }
      const bool has_equiv =
          std::any_of(insn.reg_notes.begin(), insn.reg_notes.end(), [](const RtlRegNote& n) {
            return n.kind == RtlMachineMode::kRegEquiv && n.datum.op == RtlOp::kConstDouble;
          });
      return has_equiv ? ren_it->second : -1;
    };
    for (size_t b : touched_blocks) {
      auto& insns = all_parsed_blocks[b];
      for (size_t run_begin = 0; run_begin < insns.size();) {
        if (get_cd_equiv_hr(insns[run_begin]) < 0) {
          ++run_begin;
          continue;
        }
        size_t run_end = run_begin + 1;
        while (run_end < insns.size() && get_cd_equiv_hr(insns[run_end]) >= 0) ++run_end;
        if (run_end - run_begin >= 2) {
          std::stable_sort(insns.begin() + static_cast<ptrdiff_t>(run_begin),
                           insns.begin() + static_cast<ptrdiff_t>(run_end),
                           [&](const RtlPatternAndNotes& a, const RtlPatternAndNotes& b_insn) {
                             return get_cd_equiv_hr(a) > get_cd_equiv_hr(b_insn);
                           });
        }
        run_begin = run_end;
      }
    }
  }
}

// Mirrors `reload1.c:658, 2221, 2253, 3493-3531, 3628-3721, 5926-5931, 6929-6974`
// (`alter_reg`, `new_spill_reg`, `spill_hard_reg`, `order_regs_for_reload`,
// `compare_spill_regs`, `delete_output_reload`): when `spill_hard_reg(hr)`
// spilled pseudos that `global_alloc` had allocated to `hr` onto tail stack
// slots (after `reload1.c:658` `alter_reg(i, -1)`), `hr` becomes unoccupied in
// `.09.greg` while those tail pseudos look like unallocated spills. If zero
// non-spill registers remain free in that bank, `global_alloc` would assign a
// spilled pseudo into the empty `hr` and perturb stack-slot order or prevent
// spilling. Consolidate any `delete_output_reload`-occupied `match_scratch`
// clobber reg onto its sibling spill reg and re-attach the tail spilled pseudos
// + `delete_output_reload` groups onto the bank's `proven_spill_regs` in strict
// ascending `(uses, regno) < min_non_spill_rank` order (`reload1.c:3702-3711`).
// Mirrors `reload1.c:658, 1577-1584, 2363-2400, 3499, 6257-6261`: when
// `RestoreTailSpilledHardRegOccupants` promotes sibling `match_scratch`
// `(clobber (reg:M c_hr))` hard registers to proven spill regs, reclaim their
// corresponding trailing phantom slots (so `reload1.c:658` does not allocate
// an extra pre-loop stack slot ahead of `spill_hard_reg`), convert each
// promoted clobber back to `(scratch:M)`, and lift any non-return (`/i` clear)
// single-block hard-reg `SET_DEST` on a `>= 2`-scratch parallel whose
// `REG_UNUSED` notes appear in forward clobber order so `REG_UNUSED` scratch
// binding preserves forward order on replay.
void ApplyPromotedMatchScratchClobbers(
    const absl::btree_set<int>& promoted_match_scratch_hrs, const MipsReloadFrameLayout& layout,
    int* max_existing_regno, SpillReversalOutcome* spill_outcome,
    absl::flat_hash_set<int>* proven_spill_regs, absl::flat_hash_set<int>* reversed_reload_regs,
    std::vector<std::vector<RtlPatternAndNotes>>* all_parsed_blocks, RtlControlFlowGraph* out) {
  if (promoted_match_scratch_hrs.empty()) {
    return;
  }
  for (int c_hr : promoted_match_scratch_hrs) {
    proven_spill_regs->insert(c_hr);
    reversed_reload_regs->insert(c_hr);
  }
  size_t reclaim =
      std::min({promoted_match_scratch_hrs.size(), spill_outcome->trailing_phantom_count,
                spill_outcome->phantom_pseudos.size()});
  while (reclaim > 0) {
    spill_outcome->phantom_pseudos.pop_back();
    --spill_outcome->trailing_phantom_count;
    --reclaim;
  }

  for (size_t b = 0; b < all_parsed_blocks->size(); ++b) {
    std::vector<RtlPatternAndNotes>& blk_insns = (*all_parsed_blocks)[b];
    for (size_t i = 0; i < blk_insns.size(); ++i) {
      RtlPatternAndNotes& insn = blk_insns[i];
      if (!IsMipsMatchScratchParallel(insn.pattern)) {
        continue;
      }
      // Record whether any promoted hard-reg clobber appears before an
      // already-restored `(scratch:...)` clobber and whether its `REG_UNUSED`
      // note appears in the same (forward) relative order before rewriting.
      int first_promoted_clobber_hr = -1;
      int first_promoted_clobber_pos = -1;
      int first_existing_scratch_pos = -1;
      for (size_t k = 1; k < insn.pattern.children.size(); ++k) {
        const RtlExpr& elem = insn.pattern.children[k];
        if (elem.op != RtlOp::kClobber || elem.children.size() != 1) {
          continue;
        }
        if (elem.children[0].IsHardReg() &&
            promoted_match_scratch_hrs.contains(elem.children[0].RegNo()) &&
            first_promoted_clobber_hr < 0) {
          first_promoted_clobber_hr = elem.children[0].RegNo();
          first_promoted_clobber_pos = static_cast<int>(k);
        } else if (elem.children[0].op == RtlOp::kScratch && first_existing_scratch_pos < 0) {
          first_existing_scratch_pos = static_cast<int>(k);
        }
      }
      if (first_promoted_clobber_hr < 0) {
        continue;
      }
      int note_promoted_pos = -1;
      int note_scratch_pos = -1;
      for (size_t ni = 0; ni < insn.reg_notes.size(); ++ni) {
        const RtlRegNote& note = insn.reg_notes[ni];
        if (note.kind != RtlMachineMode::kRegUnused) {
          continue;
        }
        if (note.datum.op == RtlOp::kReg && !note.datum.IsArgPointerReg() &&
            note.datum.RegNo() == first_promoted_clobber_hr && note_promoted_pos < 0) {
          note_promoted_pos = static_cast<int>(ni);
        } else if (note.datum.op == RtlOp::kScratch && note_scratch_pos < 0) {
          note_scratch_pos = static_cast<int>(ni);
        }
      }
      const bool forward_unused_order =
          first_existing_scratch_pos >= 0 && note_promoted_pos >= 0 && note_scratch_pos >= 0 &&
          ((first_promoted_clobber_pos < first_existing_scratch_pos) ==
           (note_promoted_pos < note_scratch_pos));

      int total_scratches = 0;
      for (size_t k = 1; k < insn.pattern.children.size(); ++k) {
        RtlExpr& elem = insn.pattern.children[k];
        if (elem.op != RtlOp::kClobber || elem.children.size() != 1) {
          continue;
        }
        if (elem.children[0].op == RtlOp::kScratch) {
          ++total_scratches;
          continue;
        }
        if (!elem.children[0].IsHardReg()) {
          continue;
        }
        const int c_hr = elem.children[0].RegNo();
        if (!promoted_match_scratch_hrs.contains(c_hr)) {
          continue;
        }
        const RtlExpr scratch_expr = RtlExpr::MakeScratch(elem.children[0].mode);
        for (RtlRegNote& note : insn.reg_notes) {
          if (note.kind == RtlMachineMode::kRegUnused && note.datum.op == RtlOp::kReg &&
              !note.datum.IsArgPointerReg() && note.datum.RegNo() == c_hr) {
            note.datum = scratch_expr;
          }
        }
        RemoveDeadOrUnusedNotesForReg(&insn.reg_notes, c_hr);
        elem = RtlExpr::MakeClobber(scratch_expr);
        ++total_scratches;
      }

      if (total_scratches >= 2 && forward_unused_order && max_existing_regno != nullptr &&
          i + 1 < blk_insns.size() && !insn.pattern.children.empty() &&
          insn.pattern.children[0].op == RtlOp::kSet &&
          insn.pattern.children[0].children.size() == 2 &&
          insn.pattern.children[0].children[0].IsHardReg() &&
          !insn.pattern.children[0].children[0].flags.integrated) {
        const RtlExpr dst = insn.pattern.children[0].children[0];
        const int dst_hr = dst.RegNo();
        const int nw = std::max(1, MipsHardRegNregs(dst_hr, dst.mode, layout.gp64, layout.fp64));
        const RtlPatternAndNotes& next_insn = blk_insns[i + 1];
        const bool next_kills_dst = std::any_of(
            next_insn.reg_notes.begin(), next_insn.reg_notes.end(), [&](const RtlRegNote& n) {
              return n.kind == RtlMachineMode::kRegDead && n.datum == dst;
            });
        if (nw == 1 && ((dst_hr >= 2 && dst_hr <= 25) || (dst_hr >= 32 && dst_hr <= 63)) &&
            next_insn.pattern.op == RtlOp::kSet && next_insn.pattern.children.size() == 2 &&
            next_insn.pattern.children[1] == dst &&
            !next_insn.pattern.children[0].ContainsReg(dst_hr) && next_kills_dst) {
          const int p_new = ++(*max_existing_regno);
          const RtlExpr p_expr = RtlExpr::MakeReg(dst.mode, p_new);
          insn.pattern.children[0].children[0] = p_expr;
          blk_insns[i + 1].pattern.children[1] = p_expr;
          for (RtlRegNote& n : blk_insns[i + 1].reg_notes) {
            if (n.kind == RtlMachineMode::kRegDead && n.datum == dst) {
              n.datum = p_expr;
            }
          }
          out->sideband.reg_renumber[p_new] = dst_hr;
          out->sideband.max_regno = std::max(out->sideband.max_regno, p_new + 1);
        }
      }
    }
  }
}

struct TailSpillCfgSummary {
  absl::btree_set<size_t> spilled_blocks;
  absl::btree_map<int, int> pseudo_ref_count;
  absl::btree_map<int, RtlMachineMode> pseudo_modes;
  absl::btree_map<int, absl::btree_set<size_t>> pseudo_blocks;
  absl::btree_map<int, absl::btree_map<size_t, std::pair<size_t, size_t>>> pseudo_block_spans;
  absl::btree_map<int, absl::btree_set<size_t>> pseudo_live_in_blocks;
  absl::btree_map<int, absl::btree_set<size_t>> pseudo_live_out_blocks;
  absl::btree_map<int, absl::btree_set<size_t>> pseudo_active_blocks;
  std::vector<size_t> block_insn_counts;
  absl::btree_set<int> reg_equiv_pseudos;
  absl::btree_set<int> non_clobber_explicit_hrs;
  std::vector<std::vector<size_t>> call_indices;
  bool cfg_has_any_call = false;
  absl::btree_set<int> occupied_hrs;
  absl::btree_map<int, int> orig_uses;
  absl::btree_map<int, std::vector<int>> hr_pseudos;

  static bool IsCallUsedHr(int hr) {
    return (hr >= 2 && hr <= 15) || hr == 24 || hr == 25 || (hr >= 32 && hr <= 51);
  }

  std::pair<int, int> BlockInterval(int p, size_t b) const {
    const auto lin_it = pseudo_live_in_blocks.find(p);
    const bool p_in = (lin_it != pseudo_live_in_blocks.end() && lin_it->second.contains(b));
    const auto lout_it = pseudo_live_out_blocks.find(p);
    const bool p_out = (lout_it != pseudo_live_out_blocks.end() && lout_it->second.contains(b));
    const int n_insns = (b < block_insn_counts.size()) ? static_cast<int>(block_insn_counts[b]) : 0;
    const auto sp_it = pseudo_block_spans.find(p);
    const bool has_span = (sp_it != pseudo_block_spans.end() && sp_it->second.contains(b));
    const int lo = p_in ? -1 : (has_span ? static_cast<int>(sp_it->second.at(b).first) : n_insns);
    const int hi = p_out ? n_insns : (has_span ? static_cast<int>(sp_it->second.at(b).second) : -1);
    return {lo, hi};
  }

  bool PseudoCrossesCall(int p) const {
    if (!cfg_has_any_call) {
      return false;
    }
    const auto abit = pseudo_active_blocks.find(p);
    if (abit == pseudo_active_blocks.end() || abit->second.empty()) {
      return false;
    }
    for (size_t b : abit->second) {
      if (b >= call_indices.size() || call_indices[b].empty()) {
        continue;
      }
      const auto [lo, hi] = BlockInterval(p, b);
      for (size_t ci : call_indices[b]) {
        const int ci_i = static_cast<int>(ci);
        if (ci_i > lo && ci_i < hi) {
          return true;
        }
      }
    }
    return false;
  }

  bool PseudosOverlap(int p, int q) const {
    const auto pbit = pseudo_active_blocks.find(p);
    const auto qbit = pseudo_active_blocks.find(q);
    if (pbit == pseudo_active_blocks.end() || qbit == pseudo_active_blocks.end()) {
      return false;
    }
    const auto& smaller =
        (pbit->second.size() <= qbit->second.size()) ? pbit->second : qbit->second;
    const auto& larger = (pbit->second.size() <= qbit->second.size()) ? qbit->second : pbit->second;
    for (size_t b : smaller) {
      if (!larger.contains(b)) {
        continue;
      }
      const auto [plo, phi] = BlockInterval(p, b);
      const auto [qlo, qhi] = BlockInterval(q, b);
      if (std::max(plo, qlo) < std::min(phi, qhi)) {
        return true;
      }
      if (plo == phi && plo >= 0 && qlo < plo && plo < qhi) {
        return true;
      }
      if (qlo == qhi && qlo >= 0 && plo < qlo && qlo < phi) {
        return true;
      }
      if (plo == phi && qlo == qhi && plo == qlo && plo >= 0) {
        return true;
      }
    }
    return false;
  }

  bool AllSingleBlockDelCandidates(int hr, const MipsReloadFrameLayout& layout) const {
    const auto pit = hr_pseudos.find(hr);
    if (pit == hr_pseudos.end() || pit->second.empty()) {
      return false;
    }
    for (int p : pit->second) {
      if (reg_equiv_pseudos.contains(p)) {
        return false;
      }
      const auto bit = pseudo_blocks.find(p);
      if (bit == pseudo_blocks.end() || bit->second.size() != 1 ||
          !spilled_blocks.contains(*bit->second.begin())) {
        return false;
      }
      const auto mit = pseudo_modes.find(p);
      const RtlMachineMode pm = (mit != pseudo_modes.end()) ? mit->second : RtlMachineMode::kSI;
      if (MipsHardRegNregs(hr, pm, layout.gp64, layout.fp64) != 1) {
        return false;
      }
    }
    return true;
  }
};

// Computes exact backward CFG pseudo liveness (including `addr_vec_targets`)
// so `TailSpillCfgSummary::PseudosOverlap` and `PseudoCrossesCall` capture
// live-through ranges across multi-block loops and branches
// (`flow.c:1088-1193, 1356-1651`).
void ComputeTailSpillPseudoLiveness(
    const RtlControlFlowGraph& cfg,
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks,
    TailSpillCfgSummary* summary, std::vector<absl::btree_set<int>>* out_live_out = nullptr) {
  const size_t n_blocks = all_parsed_blocks.size();
  std::vector<std::vector<size_t>> succs(n_blocks);
  for (size_t b = 0; b < n_blocks && b < cfg.rpo_blocks.size(); ++b) {
    absl::btree_set<size_t> unique_succs;
    for (size_t s : cfg.rpo_blocks[b].successors) {
      if (s < n_blocks) unique_succs.insert(s);
    }
    for (size_t s : cfg.rpo_blocks[b].addr_vec_targets) {
      if (s < n_blocks) unique_succs.insert(s);
    }
    succs[b].assign(unique_succs.begin(), unique_succs.end());
  }

  auto collect_uses_in = [](const RtlExpr& expr, absl::btree_set<int>* uses) {
    expr.Visit([&](const RtlExpr& n) {
      if (n.IsPseudoReg()) uses->insert(n.RegNo());
    });
  };
  auto collect_atomic = [&](const RtlExpr& elem, absl::btree_set<int>* defs,
                            absl::btree_set<int>* uses) {
    if (elem.op == RtlOp::kSet && elem.children.size() == 2) {
      if (elem.children[0].IsPseudoReg()) {
        defs->insert(elem.children[0].RegNo());
      } else {
        collect_uses_in(elem.children[0], uses);
      }
      collect_uses_in(elem.children[1], uses);
    } else if (elem.op == RtlOp::kClobber && elem.children.size() == 1) {
      if (elem.children[0].IsPseudoReg()) {
        defs->insert(elem.children[0].RegNo());
      } else {
        collect_uses_in(elem.children[0], uses);
      }
    } else {
      collect_uses_in(elem, uses);
    }
  };
  auto apply_pattern_backward = [&](const RtlExpr& pat, absl::btree_set<int>* live,
                                    absl::btree_set<int>* killed) {
    absl::btree_set<int> defs;
    absl::btree_set<int> uses;
    if (pat.op == RtlOp::kParallel) {
      for (const RtlExpr& ch : pat.children) collect_atomic(ch, &defs, &uses);
    } else {
      collect_atomic(pat, &defs, &uses);
    }
    for (int d : defs) {
      live->erase(d);
      killed->insert(d);
    }
    for (int u : uses) {
      live->insert(u);
    }
  };

  std::vector<absl::btree_set<int>> use_before_def(n_blocks);
  std::vector<absl::btree_set<int>> full_def(n_blocks);
  for (size_t b = 0; b < n_blocks; ++b) {
    const auto& insns = all_parsed_blocks[b];
    absl::btree_set<int> live;
    absl::btree_set<int> killed;
    for (size_t idx = insns.size(); idx-- > 0;) {
      const RtlPatternAndNotes& insn = insns[idx];
      if (insn.pattern.op == RtlOp::kSequence) {
        for (size_t k = insn.pattern.children.size(); k-- > 0;) {
          const absl::StatusOr<RtlPatternAndNotes> sub_pn =
              RtlPatternAndNotes::FromSequenceSubInsn(insn.pattern.children[k]);
          if (sub_pn.ok()) {
            apply_pattern_backward(sub_pn->pattern, &live, &killed);
            for (const RtlExpr& fu : sub_pn->call_fusage) {
              collect_uses_in(fu, &live);
            }
          } else {
            apply_pattern_backward(insn.pattern.children[k], &live, &killed);
          }
        }
      } else {
        apply_pattern_backward(insn.pattern, &live, &killed);
      }
      for (const RtlExpr& fu : insn.call_fusage) {
        collect_uses_in(fu, &live);
      }
    }
    use_before_def[b] = std::move(live);
    full_def[b] = std::move(killed);
  }

  std::vector<absl::btree_set<int>> live_in = use_before_def;
  std::vector<absl::btree_set<int>> live_out(n_blocks);
  bool changed = true;
  while (changed) {
    changed = false;
    for (size_t b = n_blocks; b-- > 0;) {
      absl::btree_set<int> new_out;
      for (size_t s : succs[b]) {
        new_out.insert(live_in[s].begin(), live_in[s].end());
      }
      absl::btree_set<int> new_in = use_before_def[b];
      for (int p : new_out) {
        if (!full_def[b].contains(p)) new_in.insert(p);
      }
      if (new_out != live_out[b] || new_in != live_in[b]) {
        live_out[b] = std::move(new_out);
        live_in[b] = std::move(new_in);
        changed = true;
      }
    }
  }

  for (const auto& [p, blks] : summary->pseudo_blocks) {
    summary->pseudo_active_blocks[p].insert(blks.begin(), blks.end());
  }
  for (size_t b = 0; b < n_blocks; ++b) {
    for (int p : live_in[b]) {
      summary->pseudo_live_in_blocks[p].insert(b);
      summary->pseudo_active_blocks[p].insert(b);
    }
    for (int p : live_out[b]) {
      summary->pseudo_live_out_blocks[p].insert(b);
      summary->pseudo_active_blocks[p].insert(b);
    }
  }
  if (out_live_out != nullptr) {
    *out_live_out = std::move(live_out);
  }
}

// Mirrors `flow.c:1088-1193, 1356-1651` (`1640-1651` for
// `reg_n_calls_crossed`): returns all pseudo registers (single-block,
// multi-block, and multi-def) that are live strictly across a `CALL_INSN`,
// computed via exact backward per-insn liveness sweeps from `live_out[b]`.
absl::btree_set<int> ComputeCallCrossingPseudos(
    const RtlControlFlowGraph& cfg,
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks) {
  TailSpillCfgSummary summary;
  summary.call_indices.resize(all_parsed_blocks.size());
  summary.block_insn_counts.resize(all_parsed_blocks.size());
  for (size_t b = 0; b < all_parsed_blocks.size(); ++b) {
    summary.block_insn_counts[b] = all_parsed_blocks[b].size();
    for (size_t idx = 0; idx < all_parsed_blocks[b].size(); ++idx) {
      const RtlPatternAndNotes& insn = all_parsed_blocks[b][idx];
      if (IsCallPattern(insn.pattern)) {
        summary.call_indices[b].push_back(idx);
        summary.cfg_has_any_call = true;
      }
      insn.pattern.Visit([&](const RtlExpr& n) {
        if (n.IsPseudoReg()) {
          summary.pseudo_blocks[n.RegNo()].insert(b);
        }
      });
    }
  }
  absl::btree_set<int> result;
  if (!summary.cfg_has_any_call) {
    return result;
  }
  std::vector<absl::btree_set<int>> live_out;
  ComputeTailSpillPseudoLiveness(cfg, all_parsed_blocks, &summary, &live_out);

  auto collect_uses_in = [](const RtlExpr& expr, absl::btree_set<int>* uses) {
    expr.Visit([&](const RtlExpr& n) {
      if (n.IsPseudoReg()) uses->insert(n.RegNo());
    });
  };
  auto collect_atomic = [&](const RtlExpr& elem, absl::btree_set<int>* defs,
                            absl::btree_set<int>* uses) {
    if (elem.op == RtlOp::kSet && elem.children.size() == 2) {
      if (elem.children[0].IsPseudoReg()) {
        defs->insert(elem.children[0].RegNo());
      } else {
        collect_uses_in(elem.children[0], uses);
      }
      collect_uses_in(elem.children[1], uses);
    } else if (elem.op == RtlOp::kClobber && elem.children.size() == 1) {
      if (elem.children[0].IsPseudoReg()) {
        defs->insert(elem.children[0].RegNo());
      } else {
        collect_uses_in(elem.children[0], uses);
      }
    } else {
      collect_uses_in(elem, uses);
    }
  };
  auto step_pattern = [&](const RtlExpr& pat, absl::btree_set<int>* live) {
    absl::btree_set<int> defs;
    absl::btree_set<int> uses;
    if (pat.op == RtlOp::kParallel) {
      for (const RtlExpr& ch : pat.children) collect_atomic(ch, &defs, &uses);
    } else {
      collect_atomic(pat, &defs, &uses);
    }
    for (int d : defs) live->erase(d);
    if (IsCallPattern(pat)) {
      result.insert(live->begin(), live->end());
    }
    for (int u : uses) live->insert(u);
  };

  for (size_t b = 0; b < all_parsed_blocks.size(); ++b) {
    if (summary.call_indices[b].empty()) {
      continue;
    }
    absl::btree_set<int> live = live_out[b];
    const auto& insns = all_parsed_blocks[b];
    for (size_t idx = insns.size(); idx-- > 0;) {
      const RtlPatternAndNotes& insn = insns[idx];
      if (insn.pattern.op == RtlOp::kSequence) {
        for (size_t k = insn.pattern.children.size(); k-- > 0;) {
          const absl::StatusOr<RtlPatternAndNotes> sub_pn =
              RtlPatternAndNotes::FromSequenceSubInsn(insn.pattern.children[k]);
          if (sub_pn.ok()) {
            step_pattern(sub_pn->pattern, &live);
            for (const RtlExpr& fu : sub_pn->call_fusage) collect_uses_in(fu, &live);
          } else {
            step_pattern(insn.pattern.children[k], &live);
          }
        }
      } else {
        step_pattern(insn.pattern, &live);
      }
      for (const RtlExpr& fu : insn.call_fusage) collect_uses_in(fu, &live);
    }
  }
  return result;
}

TailSpillCfgSummary BuildTailSpillCfgSummary(
    const RtlControlFlowGraph& cfg, const MipsReloadFrameLayout& layout,
    const SpillReversalOutcome& spill_outcome,
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks,
    bool skip_all_parallel_clobbers = false) {
  TailSpillCfgSummary summary;
  summary.call_indices.resize(all_parsed_blocks.size());
  summary.block_insn_counts.resize(all_parsed_blocks.size());
  const std::vector<std::vector<int>> insn_loop_depths =
      ComputePerInsnLoopDepths(cfg, all_parsed_blocks);
  for (size_t b = 0; b < all_parsed_blocks.size(); ++b) {
    summary.block_insn_counts[b] = all_parsed_blocks[b].size();
    absl::btree_map<int, int> libcall_clobber_depth;
    absl::btree_set<int> subreg_set_pseudos;
    absl::btree_set<int> self_move_pseudos;
    for (size_t idx = 0; idx < all_parsed_blocks[b].size(); ++idx) {
      const RtlPatternAndNotes& insn = all_parsed_blocks[b][idx];
      const int insn_depth = insn_loop_depths[b][idx];
      if (IsCallPattern(insn.pattern)) {
        summary.call_indices[b].push_back(idx);
        summary.cfg_has_any_call = true;
      }
      if (insn.pattern.op == RtlOp::kClobber && insn.pattern.children.size() == 1 &&
          insn.pattern.children[0].IsPseudoReg()) {
        for (const RtlRegNote& note : insn.reg_notes) {
          if (note.kind == RtlMachineMode::kRegLibcall) {
            libcall_clobber_depth.try_emplace(insn.pattern.children[0].RegNo(), insn_depth);
            break;
          }
        }
      }
      if (insn.pattern.op == RtlOp::kSet && insn.pattern.children.size() == 2) {
        const RtlExpr& dst = insn.pattern.children[0];
        const RtlExpr& src = insn.pattern.children[1];
        if (dst.op == RtlOp::kSubreg && !dst.children.empty() && dst.children[0].IsPseudoReg()) {
          const int dp = dst.children[0].RegNo();
          subreg_set_pseudos.insert(dp);
          // Mirrors `flow.c:2599-2603` (`mark_used_regs` `mark_dest = 1`):
          // storing into a narrower `SUBREG` of a multi-word pseudo counts as
          // both a set (`mark_set_1`) and a read-modify-write use.
          if (MipsModeByteSize(dst.children[0].mode) > MipsModeByteSize(dst.mode) &&
              MipsModeByteSize(dst.children[0].mode) > (layout.gp64 ? 8 : 4)) {
            summary.pseudo_ref_count[dp] += insn_depth;
          }
        } else if (dst.IsPseudoReg() && src.IsPseudoReg() && dst.RegNo() == src.RegNo() &&
                   dst.mode == src.mode) {
          self_move_pseudos.insert(dst.RegNo());
        }
        if (dst.IsPseudoReg()) {
          for (const RtlRegNote& note : insn.reg_notes) {
            if (note.kind == RtlMachineMode::kRegEquiv &&
                (note.datum.op == RtlOp::kConstInt || note.datum.op == RtlOp::kConstDouble ||
                 note.datum.op == RtlOp::kMem)) {
              summary.reg_equiv_pseudos.insert(dst.RegNo());
              break;
            }
          }
        }
      }
      const bool skip_par_clobbers =
          skip_all_parallel_clobbers || IsMipsMatchScratchParallel(insn.pattern);
      auto scan_expr = [&](const RtlExpr& root, bool skip_hard_regs) {
        root.Visit([&](const RtlExpr& n) {
          if (n.IsPseudoReg()) {
            const int p = n.RegNo();
            summary.pseudo_ref_count[p] += insn_depth;
            if (spill_outcome.reconstructed_pseudos.contains(p)) {
              summary.spilled_blocks.insert(b);
            }
            summary.pseudo_blocks[p].insert(b);
            auto& spans_p = summary.pseudo_block_spans[p];
            auto sit = spans_p.find(b);
            if (sit == spans_p.end()) {
              spans_p.emplace(b, std::make_pair(idx, idx));
            } else {
              sit->second.first = std::min(sit->second.first, idx);
              sit->second.second = std::max(sit->second.second, idx);
            }
            auto mit = summary.pseudo_modes.find(p);
            if (mit == summary.pseudo_modes.end() ||
                MipsModeByteSize(n.mode) > MipsModeByteSize(mit->second)) {
              summary.pseudo_modes[p] = n.mode;
            }
          } else if (!skip_hard_regs && n.IsHardReg()) {
            const int hr = n.RegNo();
            const int nw = std::max(1, MipsHardRegNregs(hr, n.mode, layout.gp64, layout.fp64));
            for (int w = 0; w < nw && hr + w < kFirstPseudoRegister; ++w) {
              summary.non_clobber_explicit_hrs.insert(hr + w);
            }
          }
        });
      };
      if (skip_par_clobbers && insn.pattern.op == RtlOp::kParallel) {
        for (const RtlExpr& ch : insn.pattern.children) {
          scan_expr(ch, /*skip_hard_regs=*/ch.op == RtlOp::kClobber);
        }
      } else {
        scan_expr(insn.pattern, /*skip_hard_regs=*/false);
      }
    }
    // Mirrors `optabs.c:2485-2526`, `flow.c:2063-2067, 2501`, and
    // `sched.c:4803-4821`: account for deleted `REG_RETVAL` self-moves in
    // `pseudo_ref_count` so `orig_uses` matches `flow.c` `reg_n_refs`.
    for (const auto& [p, depth] : libcall_clobber_depth) {
      if (subreg_set_pseudos.contains(p) && !self_move_pseudos.contains(p) &&
          summary.pseudo_ref_count.contains(p)) {
        summary.pseudo_ref_count[p] += 2 * depth;
      }
    }
  }
  ComputeTailSpillPseudoLiveness(cfg, all_parsed_blocks, &summary);
  for (const auto& [p, hr] : cfg.sideband.reg_renumber) {
    if (p < kFirstPseudoRegister || hr < 0 || hr >= kFirstPseudoRegister) {
      continue;
    }
    const auto rit = summary.pseudo_ref_count.find(p);
    if (rit == summary.pseudo_ref_count.end() || rit->second <= 0) {
      continue;
    }
    const auto mit = summary.pseudo_modes.find(p);
    const RtlMachineMode m =
        (mit != summary.pseudo_modes.end()) ? mit->second : RtlMachineMode::kSI;
    const int p_refs = rit->second;
    const int nw = std::max(1, MipsHardRegNregs(hr, m, layout.gp64, layout.fp64));
    for (int w = 0; w < nw && hr + w < kFirstPseudoRegister; ++w) {
      summary.occupied_hrs.insert(hr + w);
      summary.orig_uses[hr + w] += p_refs;
      summary.hr_pseudos[hr + w].push_back(p);
    }
  }
  for (auto& [hr, pseudos] : summary.hr_pseudos) {
    std::sort(pseudos.begin(), pseudos.end());
  }
  return summary;
}

void PromoteMatchScratchDeleteOutputReloadClobbers(
    int bank_lo, int bank_hi, int bank_step, const MipsReloadFrameLayout& layout,
    TailSpillCfgSummary* summary, absl::flat_hash_set<int>* proven_spill_regs,
    absl::flat_hash_set<int>* reversed_reload_regs, absl::btree_set<int>* unoccupied_spill_hrs,
    std::vector<std::vector<RtlPatternAndNotes>>* all_parsed_blocks, RtlControlFlowGraph* out) {
  auto in_bank = [&](int hr) {
    return hr >= bank_lo && hr <= bank_hi && ((hr - bank_lo) % bank_step) == 0;
  };
  for (auto& blk_insns : *all_parsed_blocks) {
    for (RtlPatternAndNotes& insn : blk_insns) {
      if (!IsMipsMatchScratchParallel(insn.pattern)) {
        continue;
      }
      bool has_scratch_clobber = false;
      for (size_t k = 1; k < insn.pattern.children.size(); ++k) {
        const RtlExpr& elem = insn.pattern.children[k];
        if (elem.op == RtlOp::kClobber && elem.children.size() == 1 &&
            elem.children[0].op == RtlOp::kScratch) {
          has_scratch_clobber = true;
          break;
        }
      }
      if (!has_scratch_clobber) {
        continue;
      }
      for (size_t k = 1; k < insn.pattern.children.size(); ++k) {
        RtlExpr& elem = insn.pattern.children[k];
        if (elem.op != RtlOp::kClobber || elem.children.size() != 1 ||
            !elem.children[0].IsHardReg()) {
          continue;
        }
        const int c_hr = elem.children[0].RegNo();
        if (!in_bank(c_hr) || proven_spill_regs->contains(c_hr) ||
            summary->non_clobber_explicit_hrs.contains(c_hr) ||
            !summary->occupied_hrs.contains(c_hr) ||
            MipsHardRegNregs(c_hr, elem.children[0].mode, layout.gp64, layout.fp64) != 1 ||
            !summary->AllSingleBlockDelCandidates(c_hr, layout)) {
          continue;
        }
        std::pair<int, int> min_other_rank = {std::numeric_limits<int>::max(),
                                              std::numeric_limits<int>::max()};
        for (int r = bank_lo; r <= bank_hi; r += bank_step) {
          if (r == c_hr || proven_spill_regs->contains(r) ||
              summary->non_clobber_explicit_hrs.contains(r)) {
            continue;
          }
          const int ru = summary->orig_uses.contains(r) ? summary->orig_uses.at(r) : 0;
          min_other_rank = std::min(min_other_rank, std::make_pair(ru, r));
        }
        int target_del_hr = -1;
        for (int hr_del : *proven_spill_regs) {
          if (!in_bank(hr_del) || summary->non_clobber_explicit_hrs.contains(hr_del) ||
              !summary->occupied_hrs.contains(hr_del) ||
              !summary->AllSingleBlockDelCandidates(hr_del, layout)) {
            continue;
          }
          const int combined_uses = summary->orig_uses[hr_del] + summary->orig_uses[c_hr];
          if (std::make_pair(combined_uses, hr_del) >= min_other_rank) {
            continue;
          }
          bool legal = true;
          for (int p : summary->hr_pseudos[c_hr]) {
            if (TailSpillCfgSummary::IsCallUsedHr(hr_del) && summary->PseudoCrossesCall(p)) {
              legal = false;
              break;
            }
            for (int q : summary->hr_pseudos[hr_del]) {
              if (summary->PseudosOverlap(p, q)) {
                legal = false;
                break;
              }
            }
            if (!legal) {
              break;
            }
          }
          if (legal && (target_del_hr < 0 || hr_del < target_del_hr)) {
            target_del_hr = hr_del;
          }
        }
        if (target_del_hr < 0) {
          continue;
        }
        for (int p : summary->hr_pseudos[c_hr]) {
          out->sideband.reg_renumber[p] = target_del_hr;
          summary->hr_pseudos[target_del_hr].push_back(p);
        }
        summary->orig_uses[target_del_hr] += summary->orig_uses[c_hr];
        summary->orig_uses[c_hr] = 0;
        summary->hr_pseudos.erase(c_hr);
        summary->occupied_hrs.erase(c_hr);
        proven_spill_regs->insert(c_hr);
        reversed_reload_regs->insert(c_hr);
        unoccupied_spill_hrs->insert(c_hr);
        const RtlExpr scratch_expr = RtlExpr::MakeScratch(elem.children[0].mode);
        for (RtlRegNote& note : insn.reg_notes) {
          if (note.kind == RtlMachineMode::kRegUnused && note.datum.op == RtlOp::kReg &&
              !note.datum.IsArgPointerReg() && note.datum.RegNo() == c_hr) {
            note.datum = scratch_expr;
          }
        }
        RemoveDeadOrUnusedNotesForReg(&insn.reg_notes, c_hr);
        elem = RtlExpr::MakeClobber(scratch_expr);
      }
    }
  }
}

struct BankNonSpillRanks {
  std::pair<int, int> min_single = {std::numeric_limits<int>::max(),
                                    std::numeric_limits<int>::max()};
  std::pair<int, int> min_even_pair = {std::numeric_limits<int>::max(),
                                       std::numeric_limits<int>::max()};
};

// Mirrors `reload1.c:1616-1742, 1855-1895, 3690-3711`: single-register spills
// (`max_needs`) compete against every unspilled non-explicit register in
// `(uses, regno)` order, whereas aligned 2-register group spills (`group_size
// == 2`, `HARD_REGNO_MODE_OK(j, DImode)`) start only at even unspilled pairs
// `(r, r + 1)` where neither register is explicitly used or already spilled
// (`reload1.c:1708-1725`), and immediately complete `r + 1` via
// `reload1.c:1632-1677`.
BankNonSpillRanks ComputeMinNonSpillRanksForBank(int bank_lo, int bank_hi, int bank_step,
                                                 const TailSpillCfgSummary& summary,
                                                 const absl::flat_hash_set<int>& proven_spill_regs,
                                                 const absl::btree_set<int>& extra_spill_hrs) {
  BankNonSpillRanks ranks;
  auto is_excluded = [&](int r) {
    return proven_spill_regs.contains(r) || extra_spill_hrs.contains(r) ||
           summary.non_clobber_explicit_hrs.contains(r);
  };
  for (int r = bank_lo; r <= bank_hi; r += bank_step) {
    if (is_excluded(r)) {
      continue;
    }
    const int ru = summary.orig_uses.contains(r) ? summary.orig_uses.at(r) : 0;
    const std::pair<int, int> r_rank(ru, r);
    ranks.min_single = std::min(ranks.min_single, r_rank);
    if (bank_step == 1 && (r & 1) == 0 && r + 1 <= bank_hi && !is_excluded(r + 1)) {
      ranks.min_even_pair = std::min(ranks.min_even_pair, r_rank);
    }
  }
  return ranks;
}

struct TailSpillGroup {
  std::vector<int> pseudos;
  int uses = 0;
  int orig_hr = -1;
  int nw = 1;
};

// Mirrors `local-alloc.c:1598-1623` (`qty_compare_1`) + `reload1.c:1710-1741,
// 3591-3711` (`order_regs_for_reload`, `hard_reg_use_compare`): when two
// overlapping single-block tail-spilled pseudos `p_i` (spilled earlier) and
// `p_j` (spilled later) satisfy `qty_pri(p_j) > qty_pri(p_i)` while
// `uses(p_j) <= uses(p_i)`, `local_alloc` assigns `p_j` the lower hard reg
// ahead of `p_i`. That spill order is only possible when an unallocated
// disjoint `REG_EQUIV` pseudo `q` shared `p_j`'s base hard reg, lifting its
// `hard_reg_n_uses` above `p_i` so `reload1.c:1710-1741` spilled `p_i`'s pair
// first. Attach such disjoint `REG_EQUIV` riders to `groups[gj]`.
bool TryAttachSpilledRegEquivRidersToTailGroups(bool is_fpr, int bank_lo,
                                                const MipsReloadFrameLayout& layout,
                                                const TailSpillCfgSummary& summary,
                                                const SpillReversalOutcome& spill_outcome,
                                                const RtlControlFlowGraph& out,
                                                std::vector<TailSpillGroup>* groups) {
  if (groups == nullptr || groups->size() < 2 || summary.reg_equiv_pseudos.empty()) {
    return false;
  }
  auto mode_in_bank = [&](RtlMachineMode m) {
    const bool m_fp = (m == RtlMachineMode::kSF || m == RtlMachineMode::kDF);
    return m_fp == is_fpr;
  };
  auto local_alloc_priority = [&](int p) -> std::optional<int> {
    const auto bit = summary.pseudo_blocks.find(p);
    if (bit == summary.pseudo_blocks.end() || bit->second.size() != 1) return std::nullopt;
    const size_t b = *bit->second.begin();
    const auto sit = summary.pseudo_block_spans.find(p);
    const auto rit = summary.pseudo_ref_count.find(p);
    const auto mit = summary.pseudo_modes.find(p);
    if (sit == summary.pseudo_block_spans.end() || !sit->second.contains(b) ||
        rit == summary.pseudo_ref_count.end() || rit->second <= 0 ||
        mit == summary.pseudo_modes.end()) {
      return std::nullopt;
    }
    const auto [birth, death] = sit->second.at(b);
    if (death <= birth) return std::nullopt;
    int fl = 0;
    for (int v = rit->second; v > 1; v >>= 1) ++fl;
    const int byte_sz = MipsModeByteSize(mit->second);
    return static_cast<int>((static_cast<double>(fl * rit->second * byte_sz) /
                             static_cast<double>(2 * (death - birth))) *
                            10000.0);
  };

  std::vector<int> riders;
  for (int q : summary.reg_equiv_pseudos) {
    if (out.sideband.reg_renumber.contains(q) || spill_outcome.reconstructed_pseudos.contains(q)) {
      continue;
    }
    const auto mit = summary.pseudo_modes.find(q);
    const auto bit = summary.pseudo_blocks.find(q);
    const auto rit = summary.pseudo_ref_count.find(q);
    if (mit == summary.pseudo_modes.end() || !mode_in_bank(mit->second) ||
        MipsHardRegNregs(bank_lo, mit->second, layout.gp64, layout.fp64) != 1 ||
        bit == summary.pseudo_blocks.end() || bit->second.size() != 1 ||
        rit == summary.pseudo_ref_count.end() || rit->second <= 0) {
      continue;
    }
    riders.push_back(q);
  }
  if (riders.empty()) return false;

  absl::btree_set<int> used_riders;
  bool attached_any = false;
  for (size_t gi = 0; gi < groups->size(); ++gi) {
    const TailSpillGroup& g_early = (*groups)[gi];
    if (g_early.orig_hr >= 0 || g_early.nw != 2 || g_early.pseudos.size() != 1) continue;
    const int p_early = g_early.pseudos[0];
    const std::optional<int> pri_early = local_alloc_priority(p_early);
    if (!pri_early.has_value()) continue;
    const size_t blk = *summary.pseudo_blocks.at(p_early).begin();
    for (size_t gj = gi + 1; gj < groups->size(); ++gj) {
      TailSpillGroup& g_late = (*groups)[gj];
      if (g_late.orig_hr >= 0 || g_late.nw != 2 || g_late.pseudos.empty() ||
          g_late.uses > g_early.uses) {
        continue;
      }
      const int p_late = g_late.pseudos[0];
      const std::optional<int> pri_late = local_alloc_priority(p_late);
      if (!pri_late.has_value() || *summary.pseudo_blocks.at(p_late).begin() != blk ||
          *pri_late <= *pri_early || !summary.PseudosOverlap(p_early, p_late)) {
        continue;
      }
      const bool late_cc = summary.PseudoCrossesCall(p_late);
      for (int q : riders) {
        if (used_riders.contains(q)) continue;
        if (summary.PseudoCrossesCall(q) && !late_cc) continue;
        if (std::any_of(g_late.pseudos.begin(), g_late.pseudos.end(),
                        [&](int existing) { return summary.PseudosOverlap(existing, q); })) {
          continue;
        }
        g_late.pseudos.push_back(q);
        g_late.uses += summary.pseudo_ref_count.at(q);
        used_riders.insert(q);
        attached_any = true;
        if (g_late.uses > g_early.uses) break;
      }
    }
  }
  return attached_any;
}

// Mirrors `combine.c:55-58` (`reg_n_refs` is not decremented when `combine`
// folds an expression to fewer insns) + `reload1.c:3604-3613`
// (`hard_reg_use_compare`, `order_regs_for_reload`): collect occupied non-spill
// hard registers in `[bank_lo, bank_hi]` whose post-`combine` static
// `orig_uses` has an exact per-group tie (`orig_uses == grp.uses` with
// `r < max_pool_hr`) matching either a single-word (`nw == 1`) or even-pair
// (`nw == 2`, `bank_step == 1`) tail spill group. Never overrides strict
// inequalities (`orig_uses < grp.uses`).
absl::btree_set<int> CollectCombineStaleRefTieBlockingHrs(
    int bank_lo, int bank_hi, int bank_step, const TailSpillCfgSummary& summary,
    const SpillReversalOutcome& spill_outcome, const absl::flat_hash_set<int>& proven_spill_regs,
    const std::vector<int>& pool_vec, const std::vector<TailSpillGroup>& groups,
    const RtlControlFlowGraph& out) {
  absl::btree_set<int> tie_blocked;
  if (groups.empty() || pool_vec.empty()) {
    return tie_blocked;
  }
  absl::btree_set<int> nw1_group_uses;
  absl::btree_set<int> nw2_group_uses;
  for (const TailSpillGroup& grp : groups) {
    if (grp.nw == 1) {
      nw1_group_uses.insert(grp.uses);
    } else if (grp.nw == 2 && bank_step == 1) {
      nw2_group_uses.insert(grp.uses);
    }
  }
  if (nw1_group_uses.empty() && nw2_group_uses.empty()) {
    return tie_blocked;
  }
  const int max_pool_hr_nw1 = pool_vec.back();
  int max_pool_hr_nw2 = -1;
  if (!nw2_group_uses.empty()) {
    absl::btree_set<int> pool_set(pool_vec.begin(), pool_vec.end());
    for (int hr : pool_vec) {
      if ((hr & 1) == 0 && pool_set.contains(hr + 1)) {
        max_pool_hr_nw2 = std::max(max_pool_hr_nw2, hr);
      }
    }
  }
  auto is_excluded = [&](int reg) {
    return proven_spill_regs.contains(reg) || summary.non_clobber_explicit_hrs.contains(reg);
  };
  for (int r = bank_lo; r <= bank_hi; r += bank_step) {
    if (is_excluded(r) || !summary.occupied_hrs.contains(r)) {
      continue;
    }
    const auto uit = summary.orig_uses.find(r);
    if (uit == summary.orig_uses.end() || uit->second <= 0) {
      continue;
    }
    const bool blocks_nw1 = nw1_group_uses.contains(uit->second) && r < max_pool_hr_nw1;
    const bool blocks_nw2 = (r & 1) == 0 && r + 1 <= bank_hi && !is_excluded(r + 1) &&
                            nw2_group_uses.contains(uit->second) && r < max_pool_hr_nw2;
    if (!blocks_nw1 && !blocks_nw2) {
      continue;
    }
    const auto pit = summary.hr_pseudos.find(r);
    if (pit == summary.hr_pseudos.end()) {
      continue;
    }
    bool has_non_reconstructed_occ = false;
    for (int p : pit->second) {
      if (!spill_outcome.reconstructed_pseudos.contains(p)) {
        const auto rit = out.sideband.reg_renumber.find(p);
        if (rit != out.sideband.reg_renumber.end() && rit->second == r) {
          has_non_reconstructed_occ = true;
          break;
        }
      }
    }
    if (has_non_reconstructed_occ) {
      tie_blocked.insert(r);
    }
  }
  return tie_blocked;
}

void RecordCombineStaleRefMinUses(const std::vector<TailSpillGroup>& groups,
                                  const std::vector<int>& chosen,
                                  const absl::btree_set<int>& combine_stale_tie_blocked_hrs,
                                  const TailSpillCfgSummary& summary, int bank_hi, int bank_step,
                                  const absl::flat_hash_set<int>& proven_spill_regs,
                                  absl::btree_map<int, int>* min_combine_hr_uses) {
  if (min_combine_hr_uses == nullptr || combine_stale_tie_blocked_hrs.empty()) {
    return;
  }
  std::pair<int, int> max_rank_nw1(0, -1);
  std::pair<int, int> max_rank_nw2(0, -1);
  for (size_t gi = 0; gi < groups.size(); ++gi) {
    const std::pair<int, int> rnk(groups[gi].uses, chosen[gi]);
    if (groups[gi].nw == 1) {
      max_rank_nw1 = std::max(max_rank_nw1, rnk);
    } else if (groups[gi].nw == 2 && bank_step == 1) {
      max_rank_nw2 = std::max(max_rank_nw2, rnk);
    }
  }
  for (int r : combine_stale_tie_blocked_hrs) {
    const auto uit = summary.orig_uses.find(r);
    const int ru = (uit != summary.orig_uses.end()) ? uit->second : 0;
    int req = 0;
    if (max_rank_nw1.first > 0 && std::make_pair(ru, r) <= max_rank_nw1) {
      req = std::max(req, max_rank_nw1.first + (r < max_rank_nw1.second ? 1 : 0));
    }
    const bool even_pair_ok = (bank_step == 1) && (r & 1) == 0 && r + 1 <= bank_hi &&
                              !proven_spill_regs.contains(r + 1) &&
                              !summary.non_clobber_explicit_hrs.contains(r + 1);
    if (even_pair_ok && max_rank_nw2.first > 0 && std::make_pair(ru, r) <= max_rank_nw2) {
      req = std::max(req, max_rank_nw2.first + (r < max_rank_nw2.second ? 1 : 0));
    }
    if (req > ru) {
      (*min_combine_hr_uses)[r] = std::max((*min_combine_hr_uses)[r], req);
    }
  }
}

// Mirrors `reload1.c:1616-1742, 1809-1891, 3690-3711` (`max_groups` before
// `max_needs`, `order_regs_for_reload`) and `global.c:586-608, 964-990`:
// assigns `groups` onto `pool_vec` in exact `spill_hard_reg` order. When
// `proven_di_spill_pairs` contains an even GPR pair `(e, e + 1)` both present
// in `pool_vec`, `max_groups` (`group_size == 2`) spills `e` strictly before
// immediately completing `e + 1` (regardless of `uses[e]` vs `uses[e + 1]`),
// and spills all `max_groups` pairs before single-register `max_needs` regs.
bool AssignTailSpillGroupsToPool(const std::vector<TailSpillGroup>& groups,
                                 const std::vector<int>& pool_vec, int bank_hi, int bank_step,
                                 const BankNonSpillRanks& non_spill_ranks,
                                 const TailSpillCfgSummary& summary,
                                 const absl::flat_hash_set<int>& proven_spill_regs,
                                 const absl::btree_set<int>& active_di_pairs,
                                 std::vector<int>* chosen_out) {
  std::vector<int> chosen(groups.size(), -1);
  std::vector<bool> used_pool(pool_vec.size(), false);
  auto assign_bt = [&](auto& self, size_t g_idx) -> bool {
    if (g_idx == groups.size()) {
      *chosen_out = chosen;
      return true;
    }
    const TailSpillGroup& grp = groups[g_idx];
    const bool needs_pair_slot = (grp.nw == 2 && bank_step == 1);
    const bool must_complete_di_odd =
        (g_idx > 0 && groups[g_idx - 1].nw == 1 && active_di_pairs.contains(chosen[g_idx - 1]));
    if (must_complete_di_odd && grp.nw != 1) {
      return false;
    }
    bool any_unused_di_pair = false;
    if (!active_di_pairs.empty() && !must_complete_di_odd) {
      for (size_t pi = 0; pi < pool_vec.size(); ++pi) {
        if (!used_pool[pi] && active_di_pairs.contains(pool_vec[pi])) {
          any_unused_di_pair = true;
          break;
        }
      }
    }
    for (size_t pi = pool_vec.size(); pi-- > 0;) {
      if (used_pool[pi]) {
        continue;
      }
      const int cand_hr = pool_vec[pi];
      const bool is_di_even = active_di_pairs.contains(cand_hr);
      const bool is_di_odd = (cand_hr > 0 && active_di_pairs.contains(cand_hr - 1));
      if (must_complete_di_odd) {
        if (cand_hr != chosen[g_idx - 1] + 1) {
          continue;
        }
      } else {
        if (is_di_odd) {
          continue;
        }
        if (any_unused_di_pair && !is_di_even) {
          continue;
        }
      }
      if (grp.nw == 2) {
        if ((cand_hr & 1) != 0 || cand_hr + 1 > bank_hi) {
          continue;
        }
        if (needs_pair_slot) {
          if (pi + 1 >= pool_vec.size() || used_pool[pi + 1] || pool_vec[pi + 1] != cand_hr + 1) {
            continue;
          }
        } else if (summary.occupied_hrs.contains(cand_hr + 1) ||
                   summary.non_clobber_explicit_hrs.contains(cand_hr + 1) ||
                   !proven_spill_regs.contains(cand_hr + 1)) {
          continue;
        }
      }
      const std::pair<int, int> rank(grp.uses, cand_hr);
      if (!must_complete_di_odd) {
        if (needs_pair_slot || is_di_even) {
          if (rank >= non_spill_ranks.min_even_pair) {
            continue;
          }
        } else if (rank >= non_spill_ranks.min_single) {
          continue;
        }
        if (is_di_even) {
          for (size_t prev_g = g_idx; prev_g-- > 0;) {
            if (active_di_pairs.contains(chosen[prev_g])) {
              if (std::make_pair(groups[prev_g].uses, chosen[prev_g]) >= rank) {
                goto next_pool_idx;
              }
              break;
            }
          }
        } else if (g_idx > 0 && !active_di_pairs.contains(chosen[g_idx - 1]) &&
                   !(chosen[g_idx - 1] > 0 && active_di_pairs.contains(chosen[g_idx - 1] - 1)) &&
                   std::make_pair(groups[g_idx - 1].uses, chosen[g_idx - 1]) >= rank) {
          continue;
        }
      }
      {
        bool legal = true;
        for (int w = 0; w < grp.nw && legal; ++w) {
          if (TailSpillCfgSummary::IsCallUsedHr(cand_hr + w)) {
            for (int p : grp.pseudos) {
              if (summary.PseudoCrossesCall(p)) {
                legal = false;
                break;
              }
            }
          }
        }
        if (!legal) {
          continue;
        }
      }
      used_pool[pi] = true;
      if (needs_pair_slot) {
        used_pool[pi + 1] = true;
      }
      chosen[g_idx] = cand_hr;
      if (self(self, g_idx + 1)) {
        return true;
      }
      used_pool[pi] = false;
      if (needs_pair_slot) {
        used_pool[pi + 1] = false;
      }
    next_pool_idx:;
    }
    return false;
  };
  return assign_bt(assign_bt, 0);
}

// Computes the maximum same-bank reload register slots needed simultaneously
// by any single instruction in `all_parsed_blocks` under `reg_renumber`
// (`reload1.c:725-1100, 1917-1929`, `find_reloads` / `max_needs`,
// `mips.md:3038, 3062, 3291, 3365, 3417, 3450, 3498`).
size_t MaxSameBankReloadSlotsNeeded(
    bool is_fpr, int bank_lo, int bank_step, const MipsReloadFrameLayout& layout,
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks,
    const absl::flat_hash_map<int, int>& reg_renumber) {
  auto mode_in_bank = [&](RtlMachineMode m) {
    const bool m_fp = (m == RtlMachineMode::kSF || m == RtlMachineMode::kDF);
    return m_fp == is_fpr;
  };
  auto slots_for_mode = [&](RtlMachineMode m) -> size_t {
    const int nw = std::max(1, MipsHardRegNregs(bank_lo, m, layout.gp64, layout.fp64));
    return static_cast<size_t>((nw + bank_step - 1) / bank_step);
  };
  auto is_zero_const_double = [](const RtlExpr& e) {
    return e.op == RtlOp::kConstDouble && !e.extra_ints.empty() &&
           std::all_of(e.extra_ints.begin(), e.extra_ints.end(), [](int64_t w) { return w == 0; });
  };
  auto resolve_hr = [&](const RtlExpr& r) -> int {
    if (r.IsArgPointerReg()) {
      return kStackPointerRegnum;
    }
    if (r.IsHardReg()) {
      return r.RegNo();
    }
    const auto rit = reg_renumber.find(r.RegNo());
    return (rit != reg_renumber.end()) ? rit->second : -1;
  };
  size_t max_slots = 0;
  for (const auto& blk_insns : all_parsed_blocks) {
    for (const RtlPatternAndNotes& pn : blk_insns) {
      const RtlExpr& pat = pn.pattern;
      if (pat.op == RtlOp::kNote || pat.op == RtlOp::kUse || pat.op == RtlOp::kClobber) {
        continue;
      }
      if (pat.op == RtlOp::kSet && pat.children.size() == 2 && pat.children[0].IsPseudoReg()) {
        const int dst_p = pat.children[0].RegNo();
        const auto d_it = reg_renumber.find(dst_p);
        const bool dst_unalloc = (d_it == reg_renumber.end() || d_it->second < 0);
        if (dst_unalloc) {
          // Skip `reg_equiv_init[p]` insns deleted by `reload1.c:581-583, 1917-1929`.
          bool is_deleted_equiv_init = false;
          for (const RtlRegNote& note : pn.reg_notes) {
            if (note.kind == RtlMachineMode::kRegEquiv &&
                (note.datum.op == RtlOp::kConstInt || note.datum.op == RtlOp::kConstDouble ||
                 (note.datum.op == RtlOp::kMem && note.datum == pat.children[1]))) {
              is_deleted_equiv_init = true;
              break;
            }
          }
          if (is_deleted_equiv_init) {
            continue;
          }
          // `mips.md:3062, 3291, 3365, 3417, 3450, 3498`: `=m,J` / `=m,G` stores
          // integer `0` (except 32-bit `movdi_internal`, `mips.md:3038`) or FP
          // `0.0` directly to an unallocated pseudo's stack slot with 0 reloads.
          const RtlExpr& src = pat.children[1];
          const RtlMachineMode dm = pat.children[0].mode;
          const bool zero_store_ok = (src.op == RtlOp::kConstInt && src.int_val == 0 &&
                                      (dm != RtlMachineMode::kDI || layout.gp64)) ||
                                     ((dm == RtlMachineMode::kSF || dm == RtlMachineMode::kDF) &&
                                      is_zero_const_double(src));
          if (zero_store_ok) {
            continue;
          }
        }
      }
      if (pat.op == RtlOp::kSet && pat.children.size() == 2 && pat.children[0].IsReg() &&
          pat.children[1].IsReg()) {
        const RtlExpr& dst = pat.children[0];
        const RtlExpr& src = pat.children[1];
        const int d_hr = resolve_hr(dst);
        const int s_hr = resolve_hr(src);
        const bool d_alloc = (d_hr >= 0);
        const bool s_alloc = (s_hr >= 0);
        const bool move_fp = (dst.mode == RtlMachineMode::kSF || dst.mode == RtlMachineMode::kDF);
        size_t mv_slots = 0;
        if (!d_alloc && !s_alloc) {
          // Both sides unallocated (mem-to-mem): needs 1 reload reg in the move's bank.
          if (mode_in_bank(dst.mode)) {
            mv_slots = slots_for_mode(dst.mode);
          }
        } else if (d_alloc != s_alloc) {
          // Single-side-spilled moves (`=d,m` / `=m,d` / `=f,m` / `=m,f`,
          // `mips.md:3038, 3291, 3450, 3498`) need 0 reload regs unless the
          // allocated side is bank-incompatible (HI/LO `>= 64`, or FPR for an
          // integer move).
          const int alloc_hr = d_alloc ? d_hr : s_hr;
          const bool compat = move_fp ? (alloc_hr < 64) : (alloc_hr < 32);
          if (!compat && mode_in_bank(dst.mode)) {
            mv_slots = slots_for_mode(dst.mode);
          }
        } else {
          // Both sides allocated: 0 reload regs unless HI/LO <-> FPR (`mips.md`).
          const bool cross_md_fp =
              ((d_hr >= 64 && s_hr >= 32 && s_hr < 64) || (s_hr >= 64 && d_hr >= 32 && d_hr < 64));
          if (cross_md_fp && !is_fpr) {
            mv_slots = slots_for_mode(dst.mode);
          }
        }
        max_slots = std::max(max_slots, mv_slots);
        continue;
      }
      auto needs_bank_reload = [&](const RtlExpr& reg) -> bool {
        if (!reg.IsPseudoReg() || !mode_in_bank(reg.mode)) {
          return false;
        }
        const auto rit = reg_renumber.find(reg.RegNo());
        if (rit == reg_renumber.end() || rit->second < 0) {
          return true;
        }
        // In non-move FP instructions, an `SFmode`/`DFmode` pseudo allocated
        // to a GPR (`< 32`) still requires an FPR reload register (`mips.md`).
        return is_fpr && rit->second < 32;
      };
      absl::btree_map<int, size_t> in_pseudos;
      absl::btree_map<int, size_t> out_pseudos;
      size_t scratch_slots = 0;
      bool has_mem_to_mem = false;
      auto record_reads = [&](const RtlExpr& expr) {
        expr.Visit([&](const RtlExpr& n) {
          if (needs_bank_reload(n)) {
            size_t& s = in_pseudos[n.RegNo()];
            s = std::max(s, slots_for_mode(n.mode));
          }
        });
      };
      auto scan_elem = [&](const RtlExpr& elem) {
        if (elem.op == RtlOp::kClobber) {
          if (elem.children.size() == 1 && elem.children[0].op == RtlOp::kScratch &&
              mode_in_bank(elem.children[0].mode)) {
            scratch_slots += slots_for_mode(elem.children[0].mode);
          }
          return;
        }
        if (elem.op == RtlOp::kSet && elem.children.size() == 2) {
          const RtlExpr& d = elem.children[0];
          if (!is_fpr && d.op == RtlOp::kMem && elem.children[1].op == RtlOp::kMem &&
              mode_in_bank(d.mode)) {
            has_mem_to_mem = true;
          }
          if (d.IsPseudoReg()) {
            if (needs_bank_reload(d)) {
              size_t& s = out_pseudos[d.RegNo()];
              s = std::max(s, slots_for_mode(d.mode));
            }
          } else if (d.op == RtlOp::kSubreg && d.children.size() == 1 &&
                     d.children[0].IsPseudoReg()) {
            const RtlExpr& inner = d.children[0];
            if (needs_bank_reload(inner)) {
              size_t& s = out_pseudos[inner.RegNo()];
              s = std::max(s, slots_for_mode(inner.mode));
            }
          } else {
            record_reads(d);
          }
          record_reads(elem.children[1]);
          return;
        }
        record_reads(elem);
      };
      if (pat.op == RtlOp::kParallel) {
        for (const RtlExpr& ch : pat.children) {
          scan_elem(ch);
        }
      } else {
        scan_elem(pat);
      }
      size_t in_total = 0;
      for (const auto& [_, sc] : in_pseudos) in_total += sc;
      size_t out_total = 0;
      for (const auto& [_, sc] : out_pseudos) out_total += sc;
      size_t insn_slots = std::max(in_total, out_total) + scratch_slots;
      if (has_mem_to_mem && insn_slots == 0) {
        insn_slots = 1;
      }
      max_slots = std::max(max_slots, insn_slots);
    }
  }
  return max_slots;
}

// Simulates `reload1.c:745-1900`'s iterative spill fixed point on the proposed
// tail-spill `groups -> chosen` assignment: starting from all `groups`
// attached, seeds already-available unoccupied proven same-bank spill slots
// (`uses == 0`) and iteratively evicts the lowest-`(uses, hr)` remaining
// occupied spill unit (counting actual bank slots `pool_slots_for_nw(grp.nw)`
// per evicted group) whenever `MaxSameBankReloadSlotsNeeded` exceeds the
// already-spilled slot count. Returns true iff the fixed point stalls strictly
// below `bank_spill_slots` even though `before_reload_slots >= bank_spill_slots`.
bool TailGroupsCollapseReloadNeedFixedPoint(
    bool is_fpr, int bank_lo, int bank_hi, int bank_step, size_t bank_spill_slots,
    const MipsReloadFrameLayout& layout, const TailSpillCfgSummary& summary,
    const absl::flat_hash_set<int>& proven_spill_regs, const std::vector<TailSpillGroup>& groups,
    const std::vector<int>& chosen,
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks,
    const absl::flat_hash_map<int, int>& base_renumber) {
  if (bank_spill_slots == 0) {
    return false;
  }
  if (MaxSameBankReloadSlotsNeeded(is_fpr, bank_lo, bank_step, layout, all_parsed_blocks,
                                   base_renumber) < bank_spill_slots) {
    return false;
  }
  auto pool_slots_for_nw = [&](int nw) -> size_t {
    return static_cast<size_t>((nw + bank_step - 1) / bank_step);
  };
  struct SimSpillUnit {
    int hr = -1;
    size_t slots = 1;
    int uses = 0;
    std::vector<int> pseudos;
  };
  absl::flat_hash_map<int, int> probe = base_renumber;
  std::vector<SimSpillUnit> units;
  absl::btree_set<int> covered_slots;
  absl::btree_set<int> moved_del_orig_hrs;
  for (size_t gi = 0; gi < groups.size(); ++gi) {
    const int hr = chosen[gi];
    const size_t unit_slots = pool_slots_for_nw(groups[gi].nw);
    if (groups[gi].orig_hr >= 0) {
      moved_del_orig_hrs.insert(groups[gi].orig_hr);
    }
    int unit_uses = 0;
    for (int p : groups[gi].pseudos) {
      probe[p] = hr;
      unit_uses += summary.pseudo_ref_count.contains(p) ? summary.pseudo_ref_count.at(p) : 2;
    }
    for (size_t s = 0; s < unit_slots; ++s) {
      covered_slots.insert(hr + static_cast<int>(s) * bank_step);
    }
    units.push_back(SimSpillUnit{
        .hr = hr,
        .slots = unit_slots,
        .uses = unit_uses,
        .pseudos = groups[gi].pseudos,
    });
  }
  size_t sim_spilled_slots = 0;
  for (int r = bank_lo; r <= bank_hi; r += bank_step) {
    if (!proven_spill_regs.contains(r) || summary.non_clobber_explicit_hrs.contains(r) ||
        covered_slots.contains(r)) {
      continue;
    }
    if (!summary.occupied_hrs.contains(r) || moved_del_orig_hrs.contains(r)) {
      ++sim_spilled_slots;
    } else {
      const auto pit = summary.hr_pseudos.find(r);
      units.push_back(SimSpillUnit{
          .hr = r,
          .slots = 1,
          .uses = summary.orig_uses.contains(r) ? summary.orig_uses.at(r) : 0,
          .pseudos = (pit != summary.hr_pseudos.end()) ? pit->second : std::vector<int>{},
      });
    }
  }
  std::vector<bool> evicted(units.size(), false);
  while (sim_spilled_slots < bank_spill_slots) {
    const size_t need =
        MaxSameBankReloadSlotsNeeded(is_fpr, bank_lo, bank_step, layout, all_parsed_blocks, probe);
    if (need <= sim_spilled_slots) {
      break;
    }
    int next_idx = -1;
    std::pair<int, int> best_rank = {std::numeric_limits<int>::max(),
                                     std::numeric_limits<int>::max()};
    for (size_t ui = 0; ui < units.size(); ++ui) {
      if (evicted[ui]) {
        continue;
      }
      const std::pair<int, int> r = {units[ui].uses, units[ui].hr};
      if (r < best_rank) {
        best_rank = r;
        next_idx = static_cast<int>(ui);
      }
    }
    if (next_idx < 0) {
      break;
    }
    evicted[static_cast<size_t>(next_idx)] = true;
    sim_spilled_slots += units[static_cast<size_t>(next_idx)].slots;
    for (int p : units[static_cast<size_t>(next_idx)].pseudos) {
      probe.erase(p);
    }
  }
  return sim_spilled_slots < bank_spill_slots;
}

void RestoreTailSpilledHardRegOccupantsForBank(
    bool is_fpr, const MipsReloadFrameLayout& layout,
    const absl::btree_set<int>& proven_di_spill_pairs, int* max_existing_regno,
    SpillReversalOutcome* spill_outcome, TailSpillCfgSummary* summary,
    absl::flat_hash_set<int>* proven_spill_regs, absl::flat_hash_set<int>* reversed_reload_regs,
    std::vector<std::vector<RtlPatternAndNotes>>* all_parsed_blocks, RtlControlFlowGraph* out,
    absl::btree_map<int, int>* min_combine_hr_uses) {
  const int bank_lo = is_fpr ? 32 : 2;
  const int bank_hi = is_fpr ? 63 : 25;
  const int bank_step = (is_fpr && !layout.fp64) ? 2 : 1;
  auto in_bank = [&](int hr) {
    return hr >= bank_lo && hr <= bank_hi && ((hr - bank_lo) % bank_step) == 0;
  };
  auto mode_in_bank = [&](RtlMachineMode m) {
    const bool m_fp = (m == RtlMachineMode::kSF || m == RtlMachineMode::kDF);
    return m_fp == is_fpr;
  };

  for (int r = bank_lo; r <= bank_hi; r += bank_step) {
    if (proven_spill_regs->contains(r) || summary->non_clobber_explicit_hrs.contains(r)) {
      continue;
    }
    if (!summary->occupied_hrs.contains(r)) {
      return;
    }
  }

  absl::btree_set<int> unoccupied_spill_hrs;
  for (int hr : *proven_spill_regs) {
    if (in_bank(hr) && !summary->occupied_hrs.contains(hr) &&
        !summary->non_clobber_explicit_hrs.contains(hr)) {
      unoccupied_spill_hrs.insert(hr);
    }
  }
  if (unoccupied_spill_hrs.empty()) {
    return;
  }

  std::vector<int> tail_candidates;
  bool any_threatened = false;
  for (int s : spill_outcome->reconstructed_pseudos) {
    if (out->sideband.reg_renumber.contains(s)) {
      continue;
    }
    const auto mit = summary->pseudo_modes.find(s);
    if (mit == summary->pseudo_modes.end() || !mode_in_bank(mit->second)) {
      continue;
    }
    const int s_nw = std::max(1, MipsHardRegNregs(bank_lo, mit->second, layout.gp64, layout.fp64));
    if (s_nw > 2) {
      continue;
    }
    tail_candidates.push_back(s);
    const bool s_cc = summary->PseudoCrossesCall(s);
    for (int hr : unoccupied_spill_hrs) {
      if (s_nw == 2) {
        if ((hr & 1) != 0 || hr + 1 > bank_hi) {
          continue;
        }
        const bool hi_avail = (bank_step == 1)
                                  ? unoccupied_spill_hrs.contains(hr + 1)
                                  : (!summary->occupied_hrs.contains(hr + 1) &&
                                     !summary->non_clobber_explicit_hrs.contains(hr + 1) &&
                                     proven_spill_regs->contains(hr + 1));
        if (!hi_avail) {
          continue;
        }
      }
      bool call_ok = true;
      for (int w = 0; w < s_nw; ++w) {
        if (s_cc && TailSpillCfgSummary::IsCallUsedHr(hr + w)) {
          call_ok = false;
          break;
        }
      }
      if (call_ok) {
        any_threatened = true;
        break;
      }
    }
  }
  std::sort(tail_candidates.begin(), tail_candidates.end());
  if (!any_threatened || tail_candidates.empty()) {
    return;
  }

  // Part 1: If a `match_scratch` `PARALLEL` already has a restored
  // `(clobber (scratch:M))` alongside a remaining `(clobber (reg:M c_hr))`
  // whose sole occupants are `delete_output_reload` pseudos that can
  // consolidate onto an existing `proven_spill_regs` `hr_del`, restore
  // `(clobber (reg:M c_hr))` to `(clobber (scratch:M))` and add `c_hr` to
  // `proven_spill_regs` / `unoccupied_spill_hrs`.
  PromoteMatchScratchDeleteOutputReloadClobbers(bank_lo, bank_hi, bank_step, layout, summary,
                                                proven_spill_regs, reversed_reload_regs,
                                                &unoccupied_spill_hrs, all_parsed_blocks, out);

  // Recompute `non_spill_ranks` after any Part-1 promotions.
  const absl::btree_set<int> empty_extra_spill_hrs;
  BankNonSpillRanks non_spill_ranks = ComputeMinNonSpillRanksForBank(
      bank_lo, bank_hi, bank_step, *summary, *proven_spill_regs, empty_extra_spill_hrs);

  // Part 2: Re-attach the trailing spilled pseudos that fit in
  // `unoccupied_spill_hrs` + any `delete_output_reload` spill groups onto
  // `H_pool` in strict ascending `(uses, regno) < min_non_spill_rank` order.
  std::vector<TailSpillGroup> del_groups;
  absl::btree_set<int> h_pool = unoccupied_spill_hrs;
  for (int hr_d : *proven_spill_regs) {
    if (!in_bank(hr_d) || summary->non_clobber_explicit_hrs.contains(hr_d) ||
        !summary->occupied_hrs.contains(hr_d) ||
        !summary->AllSingleBlockDelCandidates(hr_d, layout)) {
      continue;
    }
    del_groups.push_back(TailSpillGroup{
        .pseudos = summary->hr_pseudos[hr_d],
        .uses = summary->orig_uses[hr_d],
        .orig_hr = hr_d,
        .nw = 1,
    });
    h_pool.insert(hr_d);
  }
  std::sort(del_groups.begin(), del_groups.end(),
            [](const TailSpillGroup& a, const TailSpillGroup& b) {
              return std::tie(a.uses, a.orig_hr) < std::tie(b.uses, b.orig_hr);
            });

  auto pool_slots_for_nw = [&](int nw) -> size_t {
    return static_cast<size_t>((nw + bank_step - 1) / bank_step);
  };
  absl::btree_map<int, size_t> merged_del_for_tail;
  absl::btree_set<size_t> used_merged_dels;
  size_t tail_start = tail_candidates.size();
  size_t tail_pool_slots = 0;
  while (tail_start > 0) {
    const int s = tail_candidates[tail_start - 1];
    const int s_nw = std::max(
        1, MipsHardRegNregs(bank_lo, summary->pseudo_modes.at(s), layout.gp64, layout.fp64));
    const size_t need = pool_slots_for_nw(s_nw);
    if (tail_pool_slots + need <= unoccupied_spill_hrs.size()) {
      tail_pool_slots += need;
      --tail_start;
      continue;
    }
    bool merged = false;
    if (s_nw == 2 && bank_step == 1 && tail_pool_slots + 1 <= unoccupied_spill_hrs.size()) {
      for (size_t di = 0; di < del_groups.size(); ++di) {
        const int hr_d = del_groups[di].orig_hr;
        if (used_merged_dels.contains(di) || (hr_d & 1) != 0 ||
            !unoccupied_spill_hrs.contains(hr_d + 1) ||
            std::any_of(del_groups[di].pseudos.begin(), del_groups[di].pseudos.end(),
                        [&](int q) { return summary->PseudosOverlap(s, q); })) {
          continue;
        }
        merged_del_for_tail[s] = di;
        used_merged_dels.insert(di);
        ++tail_pool_slots;
        --tail_start;
        merged = true;
        break;
      }
    }
    if (!merged) break;
  }
  std::vector<TailSpillGroup> groups;
  groups.reserve((tail_candidates.size() - tail_start) + del_groups.size());
  bool tail_blocked_from_non_spill = true;
  for (size_t i = tail_start; i < tail_candidates.size(); ++i) {
    const int s = tail_candidates[i];
    const int s_nw = std::max(
        1, MipsHardRegNregs(bank_lo, summary->pseudo_modes.at(s), layout.gp64, layout.fp64));
    const bool s_cc = summary->PseudoCrossesCall(s);
    const bool s_single_block =
        summary->pseudo_blocks.contains(s) && summary->pseudo_blocks.at(s).size() == 1;
    // Verify `retry_global_alloc(s, forbidden_regs)` (`reload1.c:3497`)
    // cannot re-allocate `s` into any non-spill non-explicit register. For
    // multi-block `s`, every eligible non-spill reg must be occupied at `s`;
    // for single-block `s` (`global.c:388, 614-775, 1141-1150`), uncovered
    // non-spill regs may have been occupied by evicted local residents that
    // remain as other overlapping unallocated spilled pseudos.
    int uncovered_call_used = 0;
    int uncovered_callee_saved = 0;
    for (int r = bank_lo; r <= bank_hi; r += bank_step) {
      if (s_nw == 2 && ((r & 1) != 0 || r + 1 > bank_hi)) {
        continue;
      }
      bool eligible_non_spill = true;
      bool any_call_used = false;
      for (int w = 0; w < s_nw; ++w) {
        const int rw = r + w;
        if (proven_spill_regs->contains(rw) || summary->non_clobber_explicit_hrs.contains(rw) ||
            (s_cc && TailSpillCfgSummary::IsCallUsedHr(rw))) {
          eligible_non_spill = false;
          break;
        }
        if (TailSpillCfgSummary::IsCallUsedHr(rw)) {
          any_call_used = true;
        }
      }
      if (!eligible_non_spill) {
        continue;
      }
      bool overlaps_r = false;
      for (int w = 0; w < s_nw && !overlaps_r; ++w) {
        if (const auto pit = summary->hr_pseudos.find(r + w); pit != summary->hr_pseudos.end()) {
          for (int q : pit->second) {
            if (summary->PseudosOverlap(s, q)) {
              overlaps_r = true;
              break;
            }
          }
        }
      }
      if (!overlaps_r) {
        if (!s_single_block) {
          tail_blocked_from_non_spill = false;
          break;
        }
        if (any_call_used) {
          ++uncovered_call_used;
        } else {
          ++uncovered_callee_saved;
        }
      }
    }
    if (tail_blocked_from_non_spill && (uncovered_call_used > 0 || uncovered_callee_saved > 0)) {
      int overlap_non_cc = 0;
      int overlap_total = 0;
      for (size_t j = 0; j < tail_start; ++j) {
        const int other = tail_candidates[j];
        if (!summary->PseudosOverlap(s, other)) {
          continue;
        }
        ++overlap_total;
        if (!summary->PseudoCrossesCall(other)) {
          ++overlap_non_cc;
        }
      }
      if (overlap_non_cc < uncovered_call_used ||
          overlap_total < uncovered_call_used + uncovered_callee_saved) {
        tail_blocked_from_non_spill = false;
      }
    }
    if (!tail_blocked_from_non_spill) {
      break;
    }
    TailSpillGroup grp{
        .pseudos = {s},
        .uses = summary->pseudo_ref_count.contains(s) ? summary->pseudo_ref_count.at(s) : 2,
        .orig_hr = -1,
        .nw = s_nw,
    };
    if (const auto mit = merged_del_for_tail.find(s); mit != merged_del_for_tail.end()) {
      const TailSpillGroup& dg = del_groups[mit->second];
      grp.pseudos.insert(grp.pseudos.end(), dg.pseudos.begin(), dg.pseudos.end());
      grp.uses += dg.uses;
    }
    groups.push_back(std::move(grp));
  }
  if (!tail_blocked_from_non_spill) {
    return;
  }
  for (size_t di = 0; di < del_groups.size(); ++di) {
    if (!used_merged_dels.contains(di)) groups.push_back(del_groups[di]);
  }
  size_t total_pool_needed = 0;
  for (const TailSpillGroup& grp : groups) {
    total_pool_needed += pool_slots_for_nw(grp.nw);
  }
  if (groups.empty() || total_pool_needed > h_pool.size() || groups.size() > 6) {
    return;
  }

  const std::vector<TailSpillGroup> base_groups = groups;
  const bool attached_equiv_rider = TryAttachSpilledRegEquivRidersToTailGroups(
      is_fpr, bank_lo, layout, *summary, *spill_outcome, *out, &groups);

  std::vector<int> pool_vec(h_pool.begin(), h_pool.end());
  absl::btree_set<int> active_di_pairs;
  if (!is_fpr && bank_step == 1) {
    for (int e : proven_di_spill_pairs) {
      if (h_pool.contains(e) && h_pool.contains(e + 1)) {
        active_di_pairs.insert(e);
      }
    }
  }
  std::vector<int> chosen(groups.size(), -1);
  bool assigned =
      AssignTailSpillGroupsToPool(groups, pool_vec, bank_hi, bank_step, non_spill_ranks, *summary,
                                  *proven_spill_regs, active_di_pairs, &chosen);
  if (!assigned && attached_equiv_rider) {
    groups = base_groups;
    assigned = AssignTailSpillGroupsToPool(groups, pool_vec, bank_hi, bank_step, non_spill_ranks,
                                           *summary, *proven_spill_regs, active_di_pairs, &chosen);
  }
  absl::btree_set<int> promoted_match_scratch_hrs;
  if (!assigned) {
    // Mirrors `reload1.c:1577-1584, 3497, 3628-3711`: when `reload` rotated a
    // spilled occupant back into an earlier spill reg after clearing
    // `forbidden_regs`, a sibling `match_scratch` `(clobber (reg:M c_hr))`
    // whose occupant died before the `match_scratch` insn may still sit in
    // `c_hr` with equal `uses`, artificially lowering `min_non_spill_rank`.
    // Treat such `c_hr`s as promoted spill regs (keeping their existing
    // occupants fixed on `c_hr`) and retry assignment.
    absl::btree_set<int> cand_clobber_hrs;
    for (const auto& blk_insns : *all_parsed_blocks) {
      for (const RtlPatternAndNotes& insn : blk_insns) {
        if (!IsMipsMatchScratchParallel(insn.pattern)) {
          continue;
        }
        bool has_scratch_clobber = false;
        for (size_t k = 1; k < insn.pattern.children.size(); ++k) {
          const RtlExpr& elem = insn.pattern.children[k];
          if (elem.op == RtlOp::kClobber && elem.children.size() == 1 &&
              elem.children[0].op == RtlOp::kScratch) {
            has_scratch_clobber = true;
            break;
          }
        }
        if (!has_scratch_clobber) {
          continue;
        }
        for (size_t k = 1; k < insn.pattern.children.size(); ++k) {
          const RtlExpr& elem = insn.pattern.children[k];
          if (elem.op != RtlOp::kClobber || elem.children.size() != 1 ||
              !elem.children[0].IsHardReg()) {
            continue;
          }
          const int c_hr = elem.children[0].RegNo();
          if (in_bank(c_hr) && !proven_spill_regs->contains(c_hr) &&
              !summary->non_clobber_explicit_hrs.contains(c_hr) &&
              summary->occupied_hrs.contains(c_hr) &&
              MipsHardRegNregs(c_hr, elem.children[0].mode, layout.gp64, layout.fp64) == 1 &&
              summary->AllSingleBlockDelCandidates(c_hr, layout)) {
            cand_clobber_hrs.insert(c_hr);
          }
        }
      }
    }
    if (!cand_clobber_hrs.empty()) {
      const BankNonSpillRanks saved_ranks = non_spill_ranks;
      non_spill_ranks = ComputeMinNonSpillRanksForBank(bank_lo, bank_hi, bank_step, *summary,
                                                       *proven_spill_regs, cand_clobber_hrs);
      if (AssignTailSpillGroupsToPool(groups, pool_vec, bank_hi, bank_step, non_spill_ranks,
                                      *summary, *proven_spill_regs, active_di_pairs, &chosen)) {
        assigned = true;
        promoted_match_scratch_hrs = std::move(cand_clobber_hrs);
      } else {
        non_spill_ranks = saved_ranks;
      }
    }
  }
  absl::btree_set<int> combine_stale_tie_blocked_hrs;
  if (!assigned && min_combine_hr_uses != nullptr) {
    absl::btree_set<int> cand_tie_hrs =
        CollectCombineStaleRefTieBlockingHrs(bank_lo, bank_hi, bank_step, *summary, *spill_outcome,
                                             *proven_spill_regs, pool_vec, groups, *out);
    if (!cand_tie_hrs.empty()) {
      const BankNonSpillRanks saved_ranks = non_spill_ranks;
      non_spill_ranks = ComputeMinNonSpillRanksForBank(bank_lo, bank_hi, bank_step, *summary,
                                                       *proven_spill_regs, cand_tie_hrs);
      if (AssignTailSpillGroupsToPool(groups, pool_vec, bank_hi, bank_step, non_spill_ranks,
                                      *summary, *proven_spill_regs, active_di_pairs, &chosen)) {
        assigned = true;
        combine_stale_tie_blocked_hrs = std::move(cand_tie_hrs);
      } else {
        non_spill_ranks = saved_ranks;
      }
    }
  }
  if (!assigned) {
    return;
  }
  // Mirrors `reload1.c:657-658, 2331-2352, 3499`: every remaining Pass-1
  // phantom pseudo (`reg_renumber == -1`, `reg_n_refs > 0`) allocates its
  // stack slot in `reload()` Pass 1 strictly ahead of Pass-2 `spill_hard_reg`
  // evictions. Never re-attach a Pass-1 tail candidate `s` (`orig_hr < 0`) to
  // a spill hard reg when an unreclaimed phantom pseudo `ph > s` would remain
  // in Pass 1 and steal `s`'s lower frame offset.
  const size_t reclaimed_phantoms =
      std::min({promoted_match_scratch_hrs.size(), spill_outcome->trailing_phantom_count,
                spill_outcome->phantom_pseudos.size()});
  const size_t remaining_phantom_count = spill_outcome->phantom_pseudos.size() - reclaimed_phantoms;
  int max_remaining_phantom = -1;
  for (size_t pi = 0; pi < remaining_phantom_count; ++pi) {
    max_remaining_phantom = std::max(max_remaining_phantom, spill_outcome->phantom_pseudos[pi]);
  }
  if (max_remaining_phantom >= 0) {
    for (const TailSpillGroup& grp : groups) {
      if (grp.orig_hr >= 0) {
        continue;
      }
      for (int p : grp.pseudos) {
        if (spill_outcome->reconstructed_pseudos.contains(p) && p < max_remaining_phantom) {
          return;
        }
      }
    }
  }
  // Mirrors `reload1.c:725-1900` (`find_reloads` / `max_needs` fixed point):
  // commit any promoted `match_scratch` clobbers cleanly, then attach `groups`
  // unless the iterative spill fixed point stalls strictly below
  // `bank_spill_slots` AND unallocated single-set same-bank `REG_EQUIV
  // (const_int / const_double)` candidates exist for the downstream guarded
  // `RestoreSpilledRegEquivSpillRegOccupants` pass to occupy
  // `unoccupied_spill_hrs` instead.
  ApplyPromotedMatchScratchClobbers(promoted_match_scratch_hrs, layout, max_existing_regno,
                                    spill_outcome, proven_spill_regs, reversed_reload_regs,
                                    all_parsed_blocks, out);
  size_t bank_spill_slots = 0;
  for (int r = bank_lo; r <= bank_hi; r += bank_step) {
    if (proven_spill_regs->contains(r) && !summary->non_clobber_explicit_hrs.contains(r)) {
      ++bank_spill_slots;
    }
  }
  auto has_const_equiv_fallback = [&]() -> bool {
    absl::btree_map<int, int> set_counts;
    absl::btree_set<int> cands;
    for (const auto& blk_insns : *all_parsed_blocks) {
      for (const RtlPatternAndNotes& pn : blk_insns) {
        if (pn.pattern.op != RtlOp::kSet || pn.pattern.children.size() != 2 ||
            !pn.pattern.children[0].IsPseudoReg()) {
          continue;
        }
        const int p = pn.pattern.children[0].RegNo();
        ++set_counts[p];
        if (out->sideband.reg_renumber.contains(p) ||
            spill_outcome->reconstructed_pseudos.contains(p) ||
            !mode_in_bank(pn.pattern.children[0].mode)) {
          continue;
        }
        for (const RtlRegNote& note : pn.reg_notes) {
          if (note.kind == RtlMachineMode::kRegEquiv &&
              (note.datum.op == RtlOp::kConstInt || note.datum.op == RtlOp::kConstDouble)) {
            cands.insert(p);
            break;
          }
        }
      }
    }
    size_t eligible = 0;
    for (int p : cands) {
      if (set_counts[p] == 1) {
        ++eligible;
      }
    }
    return eligible >= unoccupied_spill_hrs.size();
  };
  const bool decline_for_const_equiv =
      TailGroupsCollapseReloadNeedFixedPoint(is_fpr, bank_lo, bank_hi, bank_step, bank_spill_slots,
                                             layout, *summary, *proven_spill_regs, groups, chosen,
                                             *all_parsed_blocks, out->sideband.reg_renumber) &&
      has_const_equiv_fallback();
  if (!decline_for_const_equiv) {
    for (size_t gi = 0; gi < groups.size(); ++gi) {
      for (int p : groups[gi].pseudos) {
        out->sideband.reg_renumber[p] = chosen[gi];
      }
    }
    RecordCombineStaleRefMinUses(groups, chosen, combine_stale_tie_blocked_hrs, *summary, bank_hi,
                                 bank_step, *proven_spill_regs, min_combine_hr_uses);
  }
}

// Mirrors `reload1.c:1671, 3445-3507, 3591-3665` (`spill_hard_reg`,
// `order_regs_for_reload`) and `global.c:383, 1203-1227` (`retry_global_alloc`):
// when `FP_REGS` is completely exhausted by `global_alloc` and `reload` spills
// one or more lowest-use proven spill FPRs, `retry_global_alloc` relocates
// their `SFmode`/`DFmode` occupants (`pref = FP_REGS, alt = GR_REGS`) into
// fallback `GR_REGS` rather than stack slots. Restore those relocated FP
// pseudos back onto the unoccupied proven spill FPRs so the pre-reload
// `kGlobalAlloc` boundary preserves `global_alloc`'s `FP_REGS` assignment.
void RestoreRetryRelocatedFprPseudosInGprs(
    const ParsedCompilerFlags& parsed_flags, const MipsReloadFrameLayout& layout,
    const absl::flat_hash_set<int>& proven_spill_regs,
    const absl::flat_hash_map<int, RtlMachineMode>& pseudo_widest_mode,
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks,
    RtlControlFlowGraph* out) {
  if (parsed_flags.opt_level <= 0 || out == nullptr || proven_spill_regs.empty()) {
    return;
  }
  const int bank_lo = 32;
  const int bank_hi = 63;
  const int bank_step = layout.fp64 ? 1 : 2;

  absl::btree_set<int> non_clobber_explicit_hrs;
  for (const auto& blk_insns : all_parsed_blocks) {
    for (const RtlPatternAndNotes& insn : blk_insns) {
      const bool is_match_scratch = IsMipsMatchScratchParallel(insn.pattern);
      auto scan_expr = [&](const RtlExpr& root) {
        root.Visit([&](const RtlExpr& n) {
          if (n.IsHardReg()) {
            const int hr = n.RegNo();
            const int nw = std::max(1, MipsHardRegNregs(hr, n.mode, layout.gp64, layout.fp64));
            for (int w = 0; w < nw && hr + w < kFirstPseudoRegister; ++w) {
              non_clobber_explicit_hrs.insert(hr + w);
            }
          }
        });
      };
      if (is_match_scratch && insn.pattern.op == RtlOp::kParallel) {
        for (const RtlExpr& ch : insn.pattern.children) {
          if (ch.op != RtlOp::kClobber) {
            scan_expr(ch);
          }
        }
      } else {
        scan_expr(insn.pattern);
      }
    }
  }

  absl::btree_set<int> occupied_hrs;
  absl::btree_map<int, int> hr_uses;
  for (const auto& [p, hr] : out->sideband.reg_renumber) {
    if (p < kFirstPseudoRegister || hr < 0 || hr >= kFirstPseudoRegister) {
      continue;
    }
    const auto mit = pseudo_widest_mode.find(p);
    const RtlMachineMode pm = (mit != pseudo_widest_mode.end()) ? mit->second : RtlMachineMode::kSI;
    const auto rit = out->sideband.reg_n_refs.find(p);
    const int p_refs = (rit != out->sideband.reg_n_refs.end() && rit->second > 0) ? rit->second : 0;
    const int nw = std::max(1, MipsHardRegNregs(hr, pm, layout.gp64, layout.fp64));
    for (int w = 0; w < nw && hr + w < kFirstPseudoRegister; ++w) {
      occupied_hrs.insert(hr + w);
      hr_uses[hr + w] += p_refs;
    }
  }

  std::vector<int> unoccupied_spill_fprs;
  std::pair<int, int> min_non_spill_rank = {std::numeric_limits<int>::max(),
                                            std::numeric_limits<int>::max()};
  for (int r = bank_lo; r <= bank_hi; r += bank_step) {
    const bool is_spill =
        proven_spill_regs.contains(r) && (layout.fp64 || proven_spill_regs.contains(r + 1));
    const bool is_explicit = non_clobber_explicit_hrs.contains(r) ||
                             (!layout.fp64 && non_clobber_explicit_hrs.contains(r + 1));
    if (is_explicit) {
      continue;
    }
    const bool is_occ = occupied_hrs.contains(r) || (!layout.fp64 && occupied_hrs.contains(r + 1));
    if (is_spill) {
      if (!is_occ) {
        unoccupied_spill_fprs.push_back(r);
      }
    } else {
      if (!is_occ) {
        return;
      }
      const int ru = hr_uses.contains(r) ? hr_uses.at(r) : 0;
      min_non_spill_rank = std::min(min_non_spill_rank, std::make_pair(ru, r));
    }
  }
  if (unoccupied_spill_fprs.empty()) {
    return;
  }

  absl::btree_map<int, RegModeInfo> pseudo_modes;
  for (const auto& [p, m] : pseudo_widest_mode) {
    if (p >= kFirstPseudoRegister) {
      pseudo_modes[p] = RegModeInfo{m, ""};
    }
  }
  const MipsTargetConfig mips_cfg = ExtractMipsTargetConfig(parsed_flags);
  const absl::btree_map<int, PseudoRegClassChoice> float_classes =
      ComputeMipsFloatPseudoRegClasses(*out, mips_cfg, pseudo_modes);

  struct RelocatedFpCand {
    int regno = -1;
    int gpr_hr = -1;
    int refs = 0;
    bool crosses_call = false;
  };
  std::vector<RelocatedFpCand> cands;
  for (const auto& [p, hr] : out->sideband.reg_renumber) {
    if (p < kFirstPseudoRegister || hr < 2 || hr >= 32 || proven_spill_regs.contains(hr)) {
      continue;
    }
    const auto mit = pseudo_widest_mode.find(p);
    if (mit == pseudo_widest_mode.end() ||
        (mit->second != RtlMachineMode::kSF && mit->second != RtlMachineMode::kDF)) {
      continue;
    }
    const auto cit = float_classes.find(p);
    if (cit == float_classes.end() || cit->second.pref_class != MipsRegClass::kFpRegs ||
        cit->second.alt_class != MipsRegClass::kGrRegs) {
      continue;
    }
    const auto rit = out->sideband.reg_n_refs.find(p);
    const int refs = (rit != out->sideband.reg_n_refs.end() && rit->second > 0) ? rit->second : 0;
    const auto ccit = out->sideband.reg_n_calls_crossed.find(p);
    const bool crosses_call = (ccit != out->sideband.reg_n_calls_crossed.end() && ccit->second > 0);
    cands.push_back(RelocatedFpCand{
        .regno = p,
        .gpr_hr = hr,
        .refs = refs,
        .crosses_call = crosses_call,
    });
  }
  if (cands.empty()) {
    return;
  }
  // `global.c:964-990` fills overflowed `FP_REGS`->`GR_REGS` allocnos into
  // ascending free GPRs first; `reload1.c:3497, 3591-3638` + `global.c:1203`
  // (`retry_global_alloc`) then relocate spilled lowest-use FPR occupants into
  // the remaining higher GPRs in ascending spill order. Select candidates by
  // `(refs asc, gpr_hr desc)` so restoring them never leaves an impossible
  // lower-GPR hole, then pair chosen candidates with ascending spill FPRs by
  // `(refs asc, gpr_hr asc)`.
  std::sort(cands.begin(), cands.end(), [](const RelocatedFpCand& a, const RelocatedFpCand& b) {
    return std::tie(a.refs, b.gpr_hr, a.regno) < std::tie(b.refs, a.gpr_hr, b.regno);
  });

  std::vector<bool> fpr_reserved(unoccupied_spill_fprs.size(), false);
  std::vector<RelocatedFpCand> chosen;
  std::vector<int> chosen_fprs;
  for (const RelocatedFpCand& cand : cands) {
    for (size_t i = 0; i < unoccupied_spill_fprs.size(); ++i) {
      if (fpr_reserved[i]) {
        continue;
      }
      const int fpr_hr = unoccupied_spill_fprs[i];
      if ((cand.crosses_call && TailSpillCfgSummary::IsCallUsedHr(fpr_hr)) ||
          std::make_pair(cand.refs, fpr_hr) >= min_non_spill_rank) {
        continue;
      }
      fpr_reserved[i] = true;
      chosen.push_back(cand);
      chosen_fprs.push_back(fpr_hr);
      break;
    }
  }
  std::sort(chosen.begin(), chosen.end(), [](const RelocatedFpCand& a, const RelocatedFpCand& b) {
    return std::tie(a.refs, a.gpr_hr, a.regno) < std::tie(b.refs, b.gpr_hr, b.regno);
  });
  std::sort(chosen_fprs.begin(), chosen_fprs.end());
  std::vector<bool> fpr_assigned(chosen_fprs.size(), false);
  for (const RelocatedFpCand& cand : chosen) {
    for (size_t i = 0; i < chosen_fprs.size(); ++i) {
      if (fpr_assigned[i]) {
        continue;
      }
      const int fpr_hr = chosen_fprs[i];
      if ((cand.crosses_call && TailSpillCfgSummary::IsCallUsedHr(fpr_hr)) ||
          std::make_pair(cand.refs, fpr_hr) >= min_non_spill_rank) {
        continue;
      }
      out->sideband.reg_renumber[cand.regno] = fpr_hr;
      fpr_assigned[i] = true;
      break;
    }
  }
}

void RestoreTailSpilledHardRegOccupants(
    int opt_level, const MipsReloadFrameLayout& layout,
    const absl::btree_set<int>& proven_di_spill_pairs, int* max_existing_regno,
    SpillReversalOutcome* spill_outcome, absl::flat_hash_set<int>* proven_spill_regs,
    absl::flat_hash_set<int>* reversed_reload_regs,
    std::vector<std::vector<RtlPatternAndNotes>>* all_parsed_blocks, RtlControlFlowGraph* out,
    absl::btree_map<int, int>* min_combine_hr_uses) {
  if (opt_level <= 0 || out == nullptr || spill_outcome == nullptr ||
      proven_spill_regs == nullptr || reversed_reload_regs == nullptr ||
      all_parsed_blocks == nullptr || proven_spill_regs->empty() ||
      spill_outcome->reconstructed_pseudos.empty()) {
    return;
  }

  TailSpillCfgSummary summary =
      BuildTailSpillCfgSummary(*out, layout, *spill_outcome, *all_parsed_blocks);
  for (bool is_fpr : {false, true}) {
    RestoreTailSpilledHardRegOccupantsForBank(
        is_fpr, layout, proven_di_spill_pairs, max_existing_regno, spill_outcome, &summary,
        proven_spill_regs, reversed_reload_regs, all_parsed_blocks, out, min_combine_hr_uses);
  }
}

// Mirrors `reload1.c:2362-2401, 3492-3500` (`alter_reg` `spill_stack_slot`
// sharing): when a reconstructed spilled pseudo `base_p` attached to a proven
// spill hard register `hr` has multiple clean full-register definitions within
// the same basic block `b`, every earlier range `[d_j, d_{j+1})` ends strictly
// before the next clean overwrite `d_{j+1}` and cannot escape `b`. Split each
// such earlier single-block range onto a fresh pseudo `new_p > base_p` assigned
// to `hr` so `local_alloc` can combine its dying inputs while `spill_hard_reg(hr)`
// reuses `base_p`'s `spill_stack_slot[hr]` with zero extra frame bytes.
void SplitDisjointCleanSingleBlockSpillRanges(
    int base_p, int hr, RtlMachineMode mode, int* max_existing_regno,
    std::vector<std::vector<RtlPatternAndNotes>>* all_parsed_blocks,
    SpillReversalOutcome* spill_outcome,
    absl::flat_hash_map<int, RtlMachineMode>* pseudo_widest_mode,
    absl::flat_hash_set<int>* target_note_pseudos, RtlControlFlowGraph* out) {
  if (all_parsed_blocks == nullptr || spill_outcome == nullptr || out == nullptr ||
      max_existing_regno == nullptr || base_p < kFirstPseudoRegister || hr < 0 ||
      hr >= kFirstPseudoRegister) {
    return;
  }
  const bool hr_call_used = TailSpillCfgSummary::IsCallUsedHr(hr);
  auto is_clean_full_def = [&](const RtlPatternAndNotes& insn) -> bool {
    if (IsCallPattern(insn.pattern)) {
      return false;
    }
    for (const RtlExpr& fu : insn.call_fusage) {
      if (fu.ContainsReg(base_p)) {
        return false;
      }
    }
    const RtlExpr* set_elem = nullptr;
    if (insn.pattern.op == RtlOp::kSet && insn.pattern.children.size() == 2) {
      set_elem = &insn.pattern;
    } else if (insn.pattern.op == RtlOp::kParallel) {
      for (const RtlExpr& ch : insn.pattern.children) {
        if (ch.op == RtlOp::kSet && ch.children.size() == 2) {
          if (set_elem != nullptr) {
            return false;
          }
          set_elem = &ch;
        } else if (ch.ContainsReg(base_p)) {
          return false;
        }
      }
    }
    return set_elem != nullptr && set_elem->children[0].IsPseudoReg() &&
           set_elem->children[0].RegNo() == base_p && !set_elem->children[1].ContainsReg(base_p);
  };

  int max_reg = std::max(
      {kFirstPseudoRegister - 1, out->sideband.max_regno - 1, *max_existing_regno, base_p});
  bool any_split = false;
  for (auto& blk_insns : *all_parsed_blocks) {
    std::vector<size_t> clean_defs;
    for (size_t i = 0; i < blk_insns.size(); ++i) {
      if (is_clean_full_def(blk_insns[i])) {
        clean_defs.push_back(i);
      }
    }
    if (clean_defs.size() < 2) {
      continue;
    }
    for (size_t di = 0; di + 1 < clean_defs.size(); ++di) {
      const size_t lo = clean_defs[di];
      const size_t hi = clean_defs[di + 1];
      size_t last_use = lo;
      for (size_t i = lo + 1; i < hi; ++i) {
        if (blk_insns[i].pattern.ContainsReg(base_p)) {
          last_use = i;
        }
      }
      if (hr_call_used) {
        bool crosses_call = false;
        for (size_t i = lo + 1; i < last_use; ++i) {
          if (IsCallPattern(blk_insns[i].pattern)) {
            crosses_call = true;
            break;
          }
        }
        if (crosses_call) {
          continue;
        }
      }
      const int new_p = ++max_reg;
      out->sideband.reg_renumber[new_p] = hr;
      if (pseudo_widest_mode != nullptr) {
        (*pseudo_widest_mode)[new_p] = mode;
      }
      spill_outcome->reconstructed_pseudos.insert(new_p);
      if (target_note_pseudos != nullptr) {
        target_note_pseudos->insert(new_p);
      }
      for (size_t i = lo; i < hi; ++i) {
        blk_insns[i].RewriteRegs([&](RtlExpr& reg) {
          if (reg.IsPseudoReg() && reg.RegNo() == base_p) {
            reg.SetRegNo(new_p);
          }
        });
      }
      any_split = true;
    }
  }
  if (any_split) {
    *max_existing_regno = std::max(*max_existing_regno, max_reg);
    out->sideband.max_regno = std::max(out->sideband.max_regno, max_reg + 1);
  }
}

struct PriorClobberEvacBudget {
  int evacuated_uses = 0;
  int max_extra_uses = 0;
};

// Mirrors `reload1.c:651-670, 1671, 1708-1726, 2362-2401, 3463-3500`
// (`alter_reg` Pass-1 vs Pass-2 slot ordering and slot-width enlargement on
// ascending `spill_hard_reg` pseudo scan) and `local-alloc.c:472-474,
// 2158-2182`: after `s_tail` (size `s_bytes`) is re-attached to `hr` and split,
// an earlier strictly narrower single-block reconstructed spill pseudo
// `s_narrow < s_tail` with no remaining unallocated Pass-1 spilled pseudo
// `u > s_narrow`, no existing non-evacuated occupant `< first_wider_occ` on
// `hr`, disjoint from every permanent occupant of `hr` (only skipping
// `dedicated_clobber_pseudos` whose evacuation onto an order-safe sibling spill
// register is verified and committed atomically), blocked on every lower hard
// register `[bank_lo, hr)` in its bank, and keeping
// `(eff_hr_uses + s_narrow_uses, hr) < min_rank` must have been allocated to
// `hr` by `local_alloc` with regno strictly below `first_wider_occ` so
// `alter_reg(s_narrow, hr)` opened its narrower stack slot before the wider
// occupants enlarged `spill_stack_slot[hr]`.
void AttachDisjointNarrowerLocalSpillToSpillReg(
    bool is_fpr, int bank_lo, int bank_step, int hr, int s_tail, int s_bytes,
    int max_non_trailing_phantom, const absl::flat_hash_set<int>& proven_spill_regs,
    const absl::btree_set<int>& proven_di_spill_pairs,
    const absl::btree_set<int>& dedicated_clobber_pseudos, const MipsReloadFrameLayout& layout,
    const BankNonSpillRanks& non_spill_ranks,
    std::vector<std::vector<RtlPatternAndNotes>>* all_parsed_blocks,
    SpillReversalOutcome* spill_outcome, absl::flat_hash_set<int>* folded_scratch_pseudos,
    absl::flat_hash_set<int>* target_note_pseudos,
    absl::flat_hash_set<int>* combine_priority_dead_regs,
    absl::flat_hash_map<int, RtlMachineMode>* pseudo_widest_mode,
    absl::btree_map<size_t, absl::btree_set<int>>* reconstructed_equiv_by_block,
    absl::btree_map<int, PriorClobberEvacBudget>* prior_clobber_evac_budget,
    RtlControlFlowGraph* out) {
  if (all_parsed_blocks == nullptr || spill_outcome == nullptr || out == nullptr || s_bytes <= 4) {
    return;
  }
  const TailSpillCfgSummary updated = BuildTailSpillCfgSummary(
      *out, layout, *spill_outcome, *all_parsed_blocks, /*skip_all_parallel_clobbers=*/true);
  auto mode_in_bank = [&](RtlMachineMode m) { return IsFloatingPointMode(m) == is_fpr; };

  int first_wider_occ = std::numeric_limits<int>::max();
  for (const auto& [q, q_hr] : out->sideband.reg_renumber) {
    if (q < kFirstPseudoRegister || q_hr != hr) {
      continue;
    }
    const auto mit = updated.pseudo_modes.find(q);
    if (mit != updated.pseudo_modes.end() && MipsModeByteSize(mit->second) > 4) {
      first_wider_occ = std::min(first_wider_occ, q);
    }
  }
  if (first_wider_occ == std::numeric_limits<int>::max()) {
    return;
  }

  // Pass-1 vs Pass-2 stack-slot ordering guard (`reload1.c:651-670, 3463-3500`):
  // moving `s_narrow` from Pass-1 into Pass-2 (`reg_renumber[s_narrow] = hr`)
  // must never reorder `s_narrow` after a remaining unallocated Pass-1 spilled
  // pseudo `u > s_narrow`.
  int max_unalloc_pass1 = -1;
  for (int u : spill_outcome->reconstructed_pseudos) {
    if (!out->sideband.reg_renumber.contains(u) && !updated.reg_equiv_pseudos.contains(u)) {
      max_unalloc_pass1 = std::max(max_unalloc_pass1, u);
    }
  }
  std::vector<int> narrow_cands;
  for (int s : spill_outcome->reconstructed_pseudos) {
    if (s >= s_tail || s <= max_non_trailing_phantom || s < max_unalloc_pass1 ||
        out->sideband.reg_renumber.contains(s)) {
      continue;
    }
    const auto mit = updated.pseudo_modes.find(s);
    if (mit == updated.pseudo_modes.end() || !mode_in_bank(mit->second)) {
      continue;
    }
    const int nb = MipsModeByteSize(mit->second);
    const int nnw = std::max(1, MipsHardRegNregs(hr, mit->second, layout.gp64, layout.fp64));
    if (nb >= s_bytes || nnw != 1) {
      continue;
    }
    const auto bit = updated.pseudo_blocks.find(s);
    if (bit == updated.pseudo_blocks.end() || bit->second.size() != 1 ||
        !updated.spilled_blocks.contains(*bit->second.begin()) ||
        updated.reg_equiv_pseudos.contains(s)) {
      continue;
    }
    if (updated.PseudoCrossesCall(s) && TailSpillCfgSummary::IsCallUsedHr(hr)) {
      continue;
    }
    narrow_cands.push_back(s);
  }
  if (narrow_cands.empty()) {
    return;
  }
  std::sort(narrow_cands.begin(), narrow_cands.end());

  // Deterministic sorted list of order-safe sibling spill registers (`sib != hr`)
  // onto which a single-reg dedicated `PARALLEL` clobber pseudo on `hr` may be
  // soundly evacuated (`reload1.c:1671, 1708-1726`: odd half of a proven 2-reg
  // `DImode` spill pair does not alter `order_regs_for_reload` group ordering).
  std::vector<int> order_safe_evac_sibs;
  if (!is_fpr && !layout.gp64) {
    for (int sib = 3; sib < 32; sib += 2) {
      if (sib != hr && proven_spill_regs.contains(sib) && proven_di_spill_pairs.contains(sib - 1) &&
          !updated.non_clobber_explicit_hrs.contains(sib)) {
        order_safe_evac_sibs.push_back(sib);
      }
    }
  }
  auto find_verified_evac_sib =
      [&](int occ, const absl::btree_map<int, std::vector<int>>& planned_by_sib) -> int {
    const auto omit = updated.pseudo_modes.find(occ);
    const RtlMachineMode occ_mode =
        (omit != updated.pseudo_modes.end()) ? omit->second : RtlMachineMode::kSi;
    for (int sib : order_safe_evac_sibs) {
      if (MipsHardRegNregs(sib, occ_mode, layout.gp64, layout.fp64) != 1) {
        continue;
      }
      bool blocked = false;
      if (const auto pit = updated.hr_pseudos.find(sib); pit != updated.hr_pseudos.end()) {
        for (int q : pit->second) {
          if (updated.PseudosOverlap(occ, q)) {
            blocked = true;
            break;
          }
        }
      }
      if (!blocked) {
        if (const auto ppit = planned_by_sib.find(sib); ppit != planned_by_sib.end()) {
          for (int q : ppit->second) {
            if (updated.PseudosOverlap(occ, q)) {
              blocked = true;
              break;
            }
          }
        }
      }
      if (!blocked) {
        if (const auto bit = updated.pseudo_blocks.find(occ); bit != updated.pseudo_blocks.end()) {
          for (size_t ob : bit->second) {
            for (const RtlPatternAndNotes& insn : (*all_parsed_blocks)[ob]) {
              if (insn.pattern.ContainsReg(occ) && insn.pattern.ContainsReg(sib)) {
                blocked = true;
                break;
              }
            }
            if (blocked) break;
          }
        }
      }
      if (!blocked) {
        return sib;
      }
    }
    return -1;
  };

  int cur_hr_uses = updated.orig_uses.contains(hr) ? updated.orig_uses.at(hr) : 0;
  const auto& min_rank =
      (bank_step == 1) ? non_spill_ranks.min_even_pair : non_spill_ranks.min_single;
  for (int s_narrow : narrow_cands) {
    const size_t sb = *updated.pseudo_blocks.at(s_narrow).begin();
    int def_count = 0;
    for (const RtlPatternAndNotes& insn : (*all_parsed_blocks)[sb]) {
      if (insn.pattern.op == RtlOp::kSet && insn.pattern.children.size() == 2 &&
          insn.pattern.children[0].IsPseudoReg() && insn.pattern.children[0].RegNo() == s_narrow) {
        ++def_count;
      }
    }
    if (def_count != 1) {
      continue;
    }
    const int s_narrow_bytes = MipsModeByteSize(updated.pseudo_modes.at(s_narrow));
    bool hr_blocked = false;
    int mandatory_evac_uses = 0;
    std::vector<std::pair<int, int>> committed_evacs;
    absl::btree_map<int, std::vector<int>> planned_by_sib;
    std::vector<int> optional_clobber_occs;
    if (const auto pit = updated.hr_pseudos.find(hr); pit != updated.hr_pseudos.end()) {
      for (int occ : pit->second) {
        const auto omit = updated.pseudo_modes.find(occ);
        const int occ_bytes =
            (omit != updated.pseudo_modes.end()) ? MipsModeByteSize(omit->second) : 4;
        const bool overlaps_occ = updated.PseudosOverlap(s_narrow, occ);
        // Existing occupant `< first_wider_occ` with `byte_size <= s_narrow_bytes`
        // (or any pre-wider occupant on `hr`, which already opened a narrower
        // slot before `first_wider_occ`) blocks attaching another narrower slot.
        const bool blocks_before_wider = (occ < first_wider_occ) && (occ_bytes <= s_narrow_bytes);
        if (dedicated_clobber_pseudos.contains(occ)) {
          if (overlaps_occ || blocks_before_wider) {
            const int sib = find_verified_evac_sib(occ, planned_by_sib);
            if (sib < 0) {
              hr_blocked = true;
              break;
            }
            committed_evacs.emplace_back(occ, sib);
            planned_by_sib[sib].push_back(occ);
            mandatory_evac_uses +=
                updated.pseudo_ref_count.contains(occ) ? updated.pseudo_ref_count.at(occ) : 1;
          } else {
            optional_clobber_occs.push_back(occ);
          }
          continue;
        }
        if (overlaps_occ || blocks_before_wider) {
          hr_blocked = true;
          break;
        }
      }
    }
    if (hr_blocked) {
      continue;
    }
    const bool s_cc = updated.PseudoCrossesCall(s_narrow);
    bool blocked_below_hr = true;
    for (int r = bank_lo; r < hr; r += bank_step) {
      if (updated.non_clobber_explicit_hrs.contains(r) ||
          (s_cc && TailSpillCfgSummary::IsCallUsedHr(r))) {
        continue;
      }
      bool overlaps_r = false;
      if (const auto pit = updated.hr_pseudos.find(r); pit != updated.hr_pseudos.end()) {
        for (int q : pit->second) {
          if (updated.PseudosOverlap(s_narrow, q)) {
            overlaps_r = true;
            break;
          }
        }
      }
      if (!overlaps_r) {
        blocked_below_hr = false;
        break;
      }
    }
    if (!blocked_below_hr) {
      continue;
    }
    const int s_uses =
        updated.pseudo_ref_count.contains(s_narrow) ? updated.pseudo_ref_count.at(s_narrow) : 2;
    int evacuated_hr_clobber_uses = mandatory_evac_uses;
    if (std::make_pair(std::max(0, cur_hr_uses - evacuated_hr_clobber_uses) + s_uses, hr) >=
        min_rank) {
      for (int occ : optional_clobber_occs) {
        const int sib = find_verified_evac_sib(occ, planned_by_sib);
        if (sib < 0) continue;
        committed_evacs.emplace_back(occ, sib);
        planned_by_sib[sib].push_back(occ);
        evacuated_hr_clobber_uses +=
            updated.pseudo_ref_count.contains(occ) ? updated.pseudo_ref_count.at(occ) : 1;
        if (std::make_pair(std::max(0, cur_hr_uses - evacuated_hr_clobber_uses) + s_uses, hr) <
            min_rank) {
          break;
        }
      }
    }
    const int eff_hr_uses = std::max(0, cur_hr_uses - evacuated_hr_clobber_uses);
    if (std::make_pair(eff_hr_uses + s_uses, hr) >= min_rank) {
      continue;
    }
    // Commit every verified clobber evacuation off `hr` atomically before
    // rotating `[first_wider_occ, s_narrow]` and attaching `s_narrow` onto `hr`.
    for (const auto& [occ, sib] : committed_evacs) {
      out->sideband.reg_renumber[occ] = sib;
    }
    if (prior_clobber_evac_budget != nullptr && evacuated_hr_clobber_uses > 0) {
      const int post_attach_uses = eff_hr_uses + s_uses;
      const int headroom =
          (min_rank.first == std::numeric_limits<int>::max())
              ? evacuated_hr_clobber_uses
              : std::max(0, (hr < min_rank.second ? min_rank.first : min_rank.first - 1) -
                                post_attach_uses);
      PriorClobberEvacBudget& budget = (*prior_clobber_evac_budget)[hr];
      budget.evacuated_uses += evacuated_hr_clobber_uses;
      budget.max_extra_uses = std::min(budget.evacuated_uses, headroom);
    }
    // Mirrors `reload1.c:2325, 2362-2401, 3463-3500`: `spill_hard_reg(hr)` only
    // needs `s_narrow < first_wider_occ`, and `alter_reg` never renumbers
    // surviving non-spilled pseudos. Prefer placing `s_narrow` into an unused
    // gap `< first_wider_occ` (leaving all existing pseudos unchanged), falling
    // back to rotating `[first_wider_occ, s_narrow]` right by 1 only when no
    // gap exists below `first_wider_occ`.
    if (s_narrow > first_wider_occ) {
      absl::btree_set<int> used_pseudos;
      auto mark_used = [&](int p) {
        if (p >= kFirstPseudoRegister) used_pseudos.insert(p);
      };
      for (const auto& blk_insns : *all_parsed_blocks) {
        for (const RtlPatternAndNotes& insn : blk_insns) {
          auto visit_p = [&](const RtlExpr& e) {
            e.Visit([&](const RtlExpr& n) {
              if (n.IsPseudoReg()) mark_used(n.RegNo());
            });
          };
          visit_p(insn.pattern);
          for (const RtlRegNote& note : insn.reg_notes) visit_p(note.datum);
          for (const RtlExpr& fu : insn.call_fusage) visit_p(fu);
        }
      }
      for (const auto& [k, _] : out->sideband.reg_renumber) mark_used(k);
      if (pseudo_widest_mode != nullptr) {
        for (const auto& [k, _] : *pseudo_widest_mode) mark_used(k);
      }
      for (int k : spill_outcome->reconstructed_pseudos) mark_used(k);
      for (int k : spill_outcome->phantom_pseudos) mark_used(k);
      for (const Zone3SpillPseudo& z3 : spill_outcome->zone3_spill_pseudos) mark_used(z3.pseudo);
      if (folded_scratch_pseudos != nullptr) {
        for (int k : *folded_scratch_pseudos) mark_used(k);
      }
      if (target_note_pseudos != nullptr) {
        for (int k : *target_note_pseudos) mark_used(k);
      }
      if (combine_priority_dead_regs != nullptr) {
        for (int k : *combine_priority_dead_regs) mark_used(k);
      }
      if (reconstructed_equiv_by_block != nullptr) {
        for (const auto& [_, eq_set] : *reconstructed_equiv_by_block) {
          for (int k : eq_set) mark_used(k);
        }
      }
      for (const RtlSpillSlotInfo& slot : out->sideband.spill_slots) {
        mark_used(slot.recovered_pseudo_regno);
      }
      for (int ptr_p : out->sideband.pointer_regnos) mark_used(ptr_p);

      int free_gap = -1;
      for (int g = first_wider_occ - 1; g >= kFirstPseudoRegister + 4; --g) {
        if (!used_pseudos.contains(g)) {
          free_gap = g;
          break;
        }
      }
      const int target_p = (free_gap >= kFirstPseudoRegister + 4) ? free_gap : first_wider_occ;
      auto map_p = [&](int p) -> int {
        if (p == s_narrow) return target_p;
        if (free_gap < 0 && p >= first_wider_occ && p < s_narrow) return p + 1;
        return p;
      };
      for (auto& blk_insns : *all_parsed_blocks) {
        for (RtlPatternAndNotes& insn : blk_insns) {
          insn.RewriteRegs([&](RtlExpr& reg) {
            if (reg.IsPseudoReg()) {
              reg.SetRegNo(map_p(reg.RegNo()));
            }
          });
        }
      }
      auto remap_map = [&](auto* m) {
        std::decay_t<decltype(*m)> next;
        for (auto& [k, v] : *m) {
          next.emplace(map_p(k), std::move(v));
        }
        *m = std::move(next);
      };
      auto remap_set = [&](auto* s) {
        std::decay_t<decltype(*s)> next;
        for (int k : *s) {
          next.insert(map_p(k));
        }
        *s = std::move(next);
      };
      remap_map(&out->sideband.reg_renumber);
      if (pseudo_widest_mode != nullptr) remap_map(pseudo_widest_mode);
      remap_set(&spill_outcome->reconstructed_pseudos);
      for (int& ph : spill_outcome->phantom_pseudos) ph = map_p(ph);
      for (Zone3SpillPseudo& z3 : spill_outcome->zone3_spill_pseudos) {
        z3.pseudo = map_p(z3.pseudo);
      }
      if (folded_scratch_pseudos != nullptr) remap_set(folded_scratch_pseudos);
      if (target_note_pseudos != nullptr) remap_set(target_note_pseudos);
      if (combine_priority_dead_regs != nullptr) remap_set(combine_priority_dead_regs);
      if (reconstructed_equiv_by_block != nullptr) {
        for (auto& [_, eq_set] : *reconstructed_equiv_by_block) {
          absl::btree_set<int> next_eq;
          for (int k : eq_set) next_eq.insert(map_p(k));
          eq_set = std::move(next_eq);
        }
      }
      for (RtlSpillSlotInfo& slot : out->sideband.spill_slots) {
        slot.recovered_pseudo_regno = map_p(slot.recovered_pseudo_regno);
      }
      for (int& ptr_p : out->sideband.pointer_regnos) {
        ptr_p = map_p(ptr_p);
      }
      out->sideband.reg_renumber[target_p] = hr;
      if (pseudo_widest_mode != nullptr) {
        (*pseudo_widest_mode)[target_p] = updated.pseudo_modes.at(s_narrow);
      }
    } else {
      out->sideband.reg_renumber[s_narrow] = hr;
    }
    break;
  }
}

// Mirrors `reload1.c:2362-2367, 3445-3508, 6929-6974` (`alter_reg` slot reuse,
// `spill_hard_reg`, `delete_output_reload`): when every proven spill hard reg
// in an exhausted bank is already covered by a single-block
// `delete_output_reload` occupant `occ` (so `RestoreTailSpilledHardRegOccupants`
// sees zero unoccupied spill regs), re-attach the trailing unallocated
// reconstructed spilled pseudo `s_tail` onto `hr` when `s_tail` is disjoint
// from every occupant of `[hr, hr + s_nw)`, fits within `occ`'s existing
// `spill_stack_slot[hr]` byte width (0 extra stack slots), is blocked from all
// non-spill registers, and keeps `(uses[hr] + uses[s_tail], hr)` strictly
// below the bank's minimum non-spill rank.
void AttachDisjointTailSpillToDeleteOutputSpillReg(
    int opt_level, const MipsReloadFrameLayout& layout,
    const absl::flat_hash_set<int>& proven_spill_regs,
    const absl::btree_set<int>& proven_di_spill_pairs,
    const absl::btree_set<int>& actually_reclaimed_delete_output_hrs, int* max_existing_regno,
    SpillReversalOutcome* spill_outcome,
    std::vector<std::vector<RtlPatternAndNotes>>* all_parsed_blocks,
    absl::flat_hash_set<int>* folded_scratch_pseudos, absl::flat_hash_set<int>* target_note_pseudos,
    absl::flat_hash_set<int>* combine_priority_dead_regs,
    absl::flat_hash_map<int, RtlMachineMode>* pseudo_widest_mode,
    absl::btree_map<size_t, absl::btree_set<int>>* reconstructed_equiv_by_block,
    absl::btree_map<int, PriorClobberEvacBudget>* prior_clobber_evac_budget,
    RtlControlFlowGraph* out) {
  if (opt_level <= 0 || out == nullptr || spill_outcome == nullptr ||
      all_parsed_blocks == nullptr || proven_spill_regs.empty() ||
      spill_outcome->reconstructed_pseudos.empty()) {
    return;
  }
  const TailSpillCfgSummary summary = BuildTailSpillCfgSummary(
      *out, layout, *spill_outcome, *all_parsed_blocks, /*skip_all_parallel_clobbers=*/true);
  const absl::btree_set<int> empty_extra;
  for (bool is_fpr : {false, true}) {
    const int bank_lo = is_fpr ? 32 : 2;
    const int bank_hi = is_fpr ? 63 : 25;
    const int bank_step = (is_fpr && !layout.fp64) ? 2 : 1;
    auto in_bank = [&](int hr) {
      return hr >= bank_lo && hr <= bank_hi && ((hr - bank_lo) % bank_step) == 0;
    };
    auto mode_in_bank = [&](RtlMachineMode m) { return IsFloatingPointMode(m) == is_fpr; };

    bool bank_exhausted = true;
    for (int r = bank_lo; r <= bank_hi; r += bank_step) {
      if (proven_spill_regs.contains(r) || summary.non_clobber_explicit_hrs.contains(r)) {
        continue;
      }
      if (!summary.occupied_hrs.contains(r)) {
        bank_exhausted = false;
        break;
      }
    }
    if (!bank_exhausted) {
      continue;
    }

    bool any_unoccupied_spill = false;
    absl::btree_set<int> del_occupied_spill_hrs;
    for (int hr : proven_spill_regs) {
      if (!in_bank(hr) || summary.non_clobber_explicit_hrs.contains(hr)) {
        continue;
      }
      if (!summary.occupied_hrs.contains(hr)) {
        any_unoccupied_spill = true;
        break;
      }
      if (actually_reclaimed_delete_output_hrs.contains(hr)) {
        continue;
      }
      const auto pit = summary.hr_pseudos.find(hr);
      if (pit == summary.hr_pseudos.end() || pit->second.empty()) {
        continue;
      }
      bool all_single_blk_del = true;
      for (int occ : pit->second) {
        if (spill_outcome->reconstructed_pseudos.contains(occ) ||
            summary.reg_equiv_pseudos.contains(occ)) {
          all_single_blk_del = false;
          break;
        }
        const auto bit = summary.pseudo_blocks.find(occ);
        const auto rit = out->sideband.reg_renumber.find(occ);
        if (bit == summary.pseudo_blocks.end() || bit->second.size() != 1 ||
            !summary.spilled_blocks.contains(*bit->second.begin()) ||
            rit == out->sideband.reg_renumber.end() || rit->second != hr) {
          all_single_blk_del = false;
          break;
        }
      }
      if (all_single_blk_del) {
        del_occupied_spill_hrs.insert(hr);
      }
    }
    if (any_unoccupied_spill || del_occupied_spill_hrs.empty()) {
      continue;
    }

    int max_non_trailing_phantom = -1;
    const size_t non_trailing =
        (spill_outcome->phantom_pseudos.size() > spill_outcome->trailing_phantom_count)
            ? (spill_outcome->phantom_pseudos.size() - spill_outcome->trailing_phantom_count)
            : 0;
    for (size_t pi = 0; pi < non_trailing; ++pi) {
      max_non_trailing_phantom =
          std::max(max_non_trailing_phantom, spill_outcome->phantom_pseudos[pi]);
    }
    int s_tail = -1;
    for (int s : spill_outcome->reconstructed_pseudos) {
      if (out->sideband.reg_renumber.contains(s) || s <= max_non_trailing_phantom) {
        continue;
      }
      const auto mit = summary.pseudo_modes.find(s);
      if (mit == summary.pseudo_modes.end() || !mode_in_bank(mit->second)) {
        continue;
      }
      s_tail = std::max(s_tail, s);
    }
    if (s_tail < 0) {
      continue;
    }
    const RtlMachineMode s_mode = summary.pseudo_modes.at(s_tail);
    const int s_nw = std::max(1, MipsHardRegNregs(bank_lo, s_mode, layout.gp64, layout.fp64));
    if (s_nw > 2) {
      continue;
    }
    const int s_bytes = MipsModeByteSize(s_mode);
    const bool s_cc = summary.PseudoCrossesCall(s_tail);
    const int s_uses =
        summary.pseudo_ref_count.contains(s_tail) ? summary.pseudo_ref_count.at(s_tail) : 2;
    const BankNonSpillRanks non_spill_ranks = ComputeMinNonSpillRanksForBank(
        bank_lo, bank_hi, bank_step, summary, proven_spill_regs, empty_extra);

    bool blocked_from_non_spill = true;
    for (int r = bank_lo; r <= bank_hi; r += bank_step) {
      if (s_nw == 2 && ((r & 1) != 0 || r + 1 > bank_hi)) {
        continue;
      }
      bool eligible = true;
      for (int w = 0; w < s_nw; ++w) {
        const int rw = r + w;
        if (proven_spill_regs.contains(rw) || summary.non_clobber_explicit_hrs.contains(rw) ||
            (s_cc && TailSpillCfgSummary::IsCallUsedHr(rw))) {
          eligible = false;
          break;
        }
      }
      if (!eligible) {
        continue;
      }
      bool overlaps_r = false;
      for (int w = 0; w < s_nw && !overlaps_r; ++w) {
        if (const auto pit = summary.hr_pseudos.find(r + w); pit != summary.hr_pseudos.end()) {
          for (int q : pit->second) {
            if (summary.PseudosOverlap(s_tail, q)) {
              overlaps_r = true;
              break;
            }
          }
        }
      }
      if (!overlaps_r) {
        blocked_from_non_spill = false;
        break;
      }
    }
    if (!blocked_from_non_spill) {
      continue;
    }

    const absl::btree_set<int> dedicated_clobber_pseudos =
        CollectDedicatedParallelClobberPseudos(*all_parsed_blocks, /*require_single_unused=*/true);
    // Compute true per-block disjoint live sub-intervals of `s_tail` when
    // `s_tail` has multiple clean full definitions in the same block
    // (`reload1.c:2362-2401` shared `spill_stack_slot[hr]` ranges), so
    // occupants lying strictly inside dead gaps between disjoint definitions
    // do not falsely block re-attachment onto `hr`.
    auto s_tail_overlaps_occ = [&](int occ) -> bool {
      if (!summary.PseudosOverlap(s_tail, occ)) {
        return false;
      }
      const auto obit = summary.pseudo_active_blocks.find(occ);
      const auto sbit = summary.pseudo_active_blocks.find(s_tail);
      if (obit == summary.pseudo_active_blocks.end() ||
          sbit == summary.pseudo_active_blocks.end()) {
        return false;
      }
      auto is_clean_s_def = [&](const RtlPatternAndNotes& insn) -> bool {
        if (IsCallPattern(insn.pattern)) return false;
        const RtlExpr* set_elem = nullptr;
        if (insn.pattern.op == RtlOp::kSet && insn.pattern.children.size() == 2) {
          set_elem = &insn.pattern;
        } else if (insn.pattern.op == RtlOp::kParallel) {
          for (const RtlExpr& ch : insn.pattern.children) {
            if (ch.op == RtlOp::kSet && ch.children.size() == 2) {
              if (set_elem != nullptr) return false;
              set_elem = &ch;
            } else if (ch.ContainsReg(s_tail)) {
              return false;
            }
          }
        }
        return set_elem != nullptr && set_elem->children[0].IsPseudoReg() &&
               set_elem->children[0].RegNo() == s_tail &&
               !set_elem->children[1].ContainsReg(s_tail);
      };
      for (size_t b : obit->second) {
        if (!sbit->second.contains(b)) continue;
        const auto [olo, ohi] = summary.BlockInterval(occ, b);
        const auto& blk_insns = (*all_parsed_blocks)[b];
        std::vector<size_t> clean_defs;
        for (size_t i = 0; i < blk_insns.size(); ++i) {
          if (is_clean_s_def(blk_insns[i])) clean_defs.push_back(i);
        }
        if (clean_defs.size() < 2) {
          const auto [slo, shi] = summary.BlockInterval(s_tail, b);
          if (std::max(slo, olo) < std::min(shi, ohi) ||
              (slo == shi && slo >= 0 && olo < slo && slo < ohi) ||
              (olo == ohi && olo >= 0 && slo < olo && olo < shi) ||
              (slo == shi && olo == ohi && slo == olo && slo >= 0)) {
            return true;
          }
          continue;
        }
        std::vector<std::pair<int, int>> segs;
        if (summary.pseudo_live_in_blocks.contains(s_tail) &&
            summary.pseudo_live_in_blocks.at(s_tail).contains(b)) {
          int last_pre = -1;
          for (size_t i = 0; i < clean_defs[0]; ++i) {
            if (blk_insns[i].pattern.ContainsReg(s_tail)) last_pre = static_cast<int>(i);
          }
          segs.emplace_back(-1, last_pre);
        }
        for (size_t di = 0; di < clean_defs.size(); ++di) {
          const size_t lo = clean_defs[di];
          const size_t hi_lim =
              (di + 1 < clean_defs.size()) ? clean_defs[di + 1] : blk_insns.size();
          int seg_hi = static_cast<int>(lo);
          for (size_t i = lo + 1; i < hi_lim; ++i) {
            if (blk_insns[i].pattern.ContainsReg(s_tail)) seg_hi = static_cast<int>(i);
          }
          if (di + 1 == clean_defs.size() && summary.pseudo_live_out_blocks.contains(s_tail) &&
              summary.pseudo_live_out_blocks.at(s_tail).contains(b)) {
            seg_hi = static_cast<int>(blk_insns.size());
          }
          segs.emplace_back(static_cast<int>(lo), seg_hi);
        }
        for (const auto& [slo, shi] : segs) {
          if (std::max(slo, olo) < std::min(shi, ohi) ||
              (slo == shi && slo >= 0 && olo < slo && slo < ohi) ||
              (olo == ohi && olo >= 0 && slo < olo && olo < shi) ||
              (slo == shi && olo == ohi && slo == olo && slo >= 0)) {
            return true;
          }
        }
      }
      return false;
    };

    for (int hr : del_occupied_spill_hrs) {
      if (s_nw == 2 && ((hr & 1) != 0 || hr + 1 > bank_hi)) {
        continue;
      }
      bool span_ok = true;
      for (int w = 0; w < s_nw; ++w) {
        if (!proven_spill_regs.contains(hr + w) ||
            summary.non_clobber_explicit_hrs.contains(hr + w) ||
            (s_cc && TailSpillCfgSummary::IsCallUsedHr(hr + w))) {
          span_ok = false;
          break;
        }
      }
      if (!span_ok) {
        continue;
      }
      int max_occ_bytes = 0;
      int max_occ_bytes_before_s_tail = 0;
      int max_occ_bytes_after_s_tail = 0;
      bool overlaps_occ = false;
      for (int w = 0; w < s_nw && !overlaps_occ; ++w) {
        if (const auto pit = summary.hr_pseudos.find(hr + w); pit != summary.hr_pseudos.end()) {
          for (int occ : pit->second) {
            if (w == 0) {
              const auto mit = summary.pseudo_modes.find(occ);
              if (mit != summary.pseudo_modes.end()) {
                const int occ_bytes = MipsModeByteSize(mit->second);
                max_occ_bytes = std::max(max_occ_bytes, occ_bytes);
                if (occ < s_tail) {
                  max_occ_bytes_before_s_tail = std::max(max_occ_bytes_before_s_tail, occ_bytes);
                } else if (occ > s_tail) {
                  max_occ_bytes_after_s_tail = std::max(max_occ_bytes_after_s_tail, occ_bytes);
                }
              }
            }
            if (s_tail_overlaps_occ(occ)) {
              overlaps_occ = true;
              break;
            }
          }
        }
      }
      // Mirrors `reload1.c:2363-2401, 3463` (`spill_hard_reg` ascending regno
      // scan): `s_tail` must fit inside `max_occ_bytes` AND must not open a
      // narrower slot ahead of a higher-regno wider occupant `occ > s_tail`.
      if (overlaps_occ || max_occ_bytes < s_bytes ||
          max_occ_bytes_after_s_tail > std::max(s_bytes, max_occ_bytes_before_s_tail)) {
        continue;
      }
      const int base_uses = summary.orig_uses.contains(hr) ? summary.orig_uses.at(hr) : 0;
      const std::pair<int, int> new_rank(base_uses + s_uses, hr);
      const auto& min_rank = (s_nw == 2 && bank_step == 1) ? non_spill_ranks.min_even_pair
                                                           : non_spill_ranks.min_single;
      if (new_rank >= min_rank) {
        continue;
      }
      out->sideband.reg_renumber[s_tail] = hr;
      SplitDisjointCleanSingleBlockSpillRanges(s_tail, hr, s_mode, max_existing_regno,
                                               all_parsed_blocks, spill_outcome, pseudo_widest_mode,
                                               target_note_pseudos, out);
      AttachDisjointNarrowerLocalSpillToSpillReg(
          is_fpr, bank_lo, bank_step, hr, s_tail, s_bytes, max_non_trailing_phantom,
          proven_spill_regs, proven_di_spill_pairs, dedicated_clobber_pseudos, layout,
          non_spill_ranks, all_parsed_blocks, spill_outcome, folded_scratch_pseudos,
          target_note_pseudos, combine_priority_dead_regs, pseudo_widest_mode,
          reconstructed_equiv_by_block, prior_clobber_evac_budget, out);
      break;
    }
  }
}

// Mirrors `reload1.c:658, 1446, 2363-2400, 3499, 3628-3711`: Zone-3 stack slots
// allocated above the `setup_save_areas()` caller-save region come from
// `local-alloc` pseudos originally allocated to spill hard registers
// (`reg_renumber[p] = spill_hr`) that `new_spill_reg` -> `spill_hard_reg` ->
// `alter_reg(p, spill_hr)` spilled after `setup_save_areas()`, with disjoint
// live ranges on the same `spill_hr` sharing `spill_stack_slot[spill_hr]`.
// Re-attach each Zone-3 pseudo to a matching-class `proven_spill_regs` hard
// register (splitting disjoint single-block `def -> ... -> REG_DEAD` ranges
// onto distinct pseudos sharing `spill_hr` so `reg_n_sets == 1` preserves
// `local-alloc` `reg_allocno == -1` and prevents `retry_global_alloc` from
// re-allocating them to a free GPR), pairing strictly smaller `access_count`
// groups with larger `spill_hr` (and ascending within ties) so
// `order_regs_for_reload` + `hard_reg_use_compare` spills them in ascending
// stack-slot order while winning ascending-regno ties against non-spill regs.
void AssignZone3SpillLoopPseudoHardRegs(
    const MipsReloadFrameLayout& layout, const std::vector<Zone3SpillPseudo>& zone3_spill_pseudos,
    const absl::flat_hash_set<int>& proven_spill_regs,
    const absl::flat_hash_set<int>& folded_scratch_pseudos, int* max_existing_regno,
    std::vector<std::vector<RtlPatternAndNotes>>* all_parsed_blocks, RtlControlFlowGraph* out,
    absl::flat_hash_map<int, RtlMachineMode>* pseudo_widest_mode,
    absl::flat_hash_set<int>* target_note_pseudos) {
  if (zone3_spill_pseudos.empty() || proven_spill_regs.empty() || out == nullptr ||
      all_parsed_blocks == nullptr) {
    return;
  }
  absl::flat_hash_map<int, int>& reg_renumber = out->sideband.reg_renumber;
  absl::flat_hash_set<int> live_pseudos;
  for (const auto& blk_insns : *all_parsed_blocks) {
    for (const RtlPatternAndNotes& insn : blk_insns) {
      insn.pattern.Visit([&](const RtlExpr& n) {
        if (n.IsPseudoReg()) {
          live_pseudos.insert(n.RegNo());
        }
      });
    }
  }
  absl::flat_hash_set<int> occupied_hrs;
  for (const auto& [p, hr] : reg_renumber) {
    if (hr < 0 || hr >= kFirstPseudoRegister ||
        (folded_scratch_pseudos.contains(p) && !live_pseudos.contains(p))) {
      continue;
    }
    RtlMachineMode m = RtlMachineMode::kSI;
    if (pseudo_widest_mode != nullptr) {
      if (auto it = pseudo_widest_mode->find(p); it != pseudo_widest_mode->end()) {
        m = it->second;
      }
    }
    const int nw = std::max(1, MipsHardRegNregs(hr, m, layout.gp64, layout.fp64));
    for (int k = 0; k < nw; ++k) {
      occupied_hrs.insert(hr + k);
    }
  }

  int max_reg = std::max(kFirstPseudoRegister - 1, out->sideband.max_regno - 1);
  if (max_existing_regno != nullptr) {
    max_reg = std::max(max_reg, *max_existing_regno);
  }
  for (int p : live_pseudos) {
    max_reg = std::max(max_reg, p);
  }

  // If a Zone-3 pseudo `p` has multiple disjoint single-block definitions
  // (where every prior definition ends before the next overwrite in the same
  // block, as produced by `spill_stack_slot[hr]` sharing at `reload1.c:2365`),
  // split subsequent live ranges into fresh pseudos assigned to the same `hr`.
  auto split_disjoint_ranges = [&](int base_p, RtlMachineMode mode, int hr) {
    int def_block = -1;
    bool multi_block = false;
    int def_count = 0;
    for (size_t b = 0; b < all_parsed_blocks->size(); ++b) {
      bool blk_has = false;
      for (const RtlPatternAndNotes& insn : (*all_parsed_blocks)[b]) {
        if (insn.pattern.ContainsReg(base_p)) {
          blk_has = true;
        }
        if (insn.pattern.op == RtlOp::kSet && insn.pattern.children.size() == 2 &&
            insn.pattern.children[0].IsPseudoReg() && insn.pattern.children[0].RegNo() == base_p &&
            !insn.pattern.children[1].ContainsReg(base_p)) {
          ++def_count;
        }
      }
      if (blk_has) {
        if (def_block < 0) {
          def_block = static_cast<int>(b);
        } else {
          multi_block = true;
        }
      }
    }
    if (multi_block || def_block < 0 || def_count < 2) {
      return;
    }
    auto& blk_insns = (*all_parsed_blocks)[static_cast<size_t>(def_block)];
    // Verify the first reference in the block is a clean definition (not live-in).
    bool first_is_clean_def = false;
    for (const RtlPatternAndNotes& insn : blk_insns) {
      if (insn.pattern.ContainsReg(base_p)) {
        first_is_clean_def =
            (insn.pattern.op == RtlOp::kSet && insn.pattern.children.size() == 2 &&
             insn.pattern.children[0].IsPseudoReg() && insn.pattern.children[0].RegNo() == base_p &&
             !insn.pattern.children[1].ContainsReg(base_p));
        break;
      }
    }
    if (!first_is_clean_def) {
      return;
    }
    int cur_p = base_p;
    int seen_defs = 0;
    for (RtlPatternAndNotes& insn : blk_insns) {
      if (!insn.pattern.ContainsReg(base_p)) {
        continue;
      }
      const bool is_clean_def =
          (insn.pattern.op == RtlOp::kSet && insn.pattern.children.size() == 2 &&
           insn.pattern.children[0].IsPseudoReg() && insn.pattern.children[0].RegNo() == base_p &&
           !insn.pattern.children[1].ContainsReg(base_p));
      if (is_clean_def) {
        ++seen_defs;
        if (seen_defs > 1) {
          cur_p = ++max_reg;
          reg_renumber[cur_p] = hr;
          if (pseudo_widest_mode != nullptr) {
            (*pseudo_widest_mode)[cur_p] = mode;
          }
          if (target_note_pseudos != nullptr) {
            target_note_pseudos->insert(cur_p);
          }
        }
      }
      if (cur_p != base_p) {
        insn.RewriteRegs([&](RtlExpr& reg) {
          if (reg.IsPseudoReg() && reg.RegNo() == base_p) {
            reg.SetRegNo(cur_p);
          }
        });
      }
    }
  };

  auto assign_class = [&](bool is_fp_class) {
    std::vector<Zone3SpillPseudo> class_pseudos;
    for (const Zone3SpillPseudo& z : zone3_spill_pseudos) {
      if (IsFloatingPointMode(z.mode) == is_fp_class && !reg_renumber.contains(z.pseudo)) {
        class_pseudos.push_back(z);
      }
    }
    if (class_pseudos.empty()) {
      return;
    }
    std::vector<int> cand_hrs;
    for (int hr : proven_spill_regs) {
      if (is_fp_class) {
        if (hr >= 32 && hr < 52 && (hr % 2) == 0 && !occupied_hrs.contains(hr)) {
          cand_hrs.push_back(hr);
        }
      } else {
        if (hr >= 2 && hr < 26 && !occupied_hrs.contains(hr)) {
          cand_hrs.push_back(hr);
        }
      }
    }
    std::sort(cand_hrs.begin(), cand_hrs.end());
    if (cand_hrs.size() < class_pseudos.size()) {
      return;
    }
    std::vector<size_t> order(class_pseudos.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
      return class_pseudos[a].access_count < class_pseudos[b].access_count;
    });
    // Per `config/mips/mips.h:1273` (`HARD_REGNO_MODE_OK`), 32-bit `DImode`
    // GPRs require an aligned even pair `(hr, hr + 1)` in `cand_hrs`.
    absl::btree_set<int> avail_hrs(cand_hrs.begin(), cand_hrs.end());
    size_t idx = 0;
    while (idx < order.size()) {
      size_t grp_end = idx + 1;
      while (grp_end < order.size() &&
             class_pseudos[order[grp_end]].access_count == class_pseudos[order[idx]].access_count) {
        ++grp_end;
      }
      std::vector<int> picked_hrs;
      picked_hrs.reserve(grp_end - idx);
      for (size_t k = idx; k < grp_end; ++k) {
        const Zone3SpillPseudo& z = class_pseudos[order[k]];
        int chosen = -1;
        for (auto it = avail_hrs.rbegin(); it != avail_hrs.rend(); ++it) {
          const int hr = *it;
          const int nw = std::max(1, MipsHardRegNregs(hr, z.mode, layout.gp64, layout.fp64));
          if (!is_fp_class && nw > 1 && (hr % 2) != 0) {
            continue;
          }
          bool ok = true;
          for (int w = 0; w < nw; ++w) {
            if (!avail_hrs.contains(hr + w) || occupied_hrs.contains(hr + w)) {
              ok = false;
              break;
            }
          }
          if (ok) {
            chosen = hr;
            break;
          }
        }
        if (chosen < 0) {
          return;
        }
        const int nw = std::max(1, MipsHardRegNregs(chosen, z.mode, layout.gp64, layout.fp64));
        for (int w = 0; w < nw; ++w) {
          avail_hrs.erase(chosen + w);
        }
        picked_hrs.push_back(chosen);
      }
      // Preserve ascending `hr` order within each equal-`access_count` group.
      std::sort(picked_hrs.begin(), picked_hrs.end());
      for (size_t k = 0; k < picked_hrs.size(); ++k) {
        const Zone3SpillPseudo& z = class_pseudos[order[idx + k]];
        const int hr = picked_hrs[k];
        reg_renumber[z.pseudo] = hr;
        if (pseudo_widest_mode != nullptr) {
          (*pseudo_widest_mode)[z.pseudo] = z.mode;
        }
        split_disjoint_ranges(z.pseudo, z.mode, hr);
        const int nw = std::max(1, MipsHardRegNregs(hr, z.mode, layout.gp64, layout.fp64));
        for (int w = 0; w < nw; ++w) {
          occupied_hrs.insert(hr + w);
        }
      }
      idx = grp_end;
    }
  };
  assign_class(/*is_fp_class=*/true);
  assign_class(/*is_fp_class=*/false);
  if (max_existing_regno != nullptr) {
    *max_existing_regno = std::max(*max_existing_regno, max_reg);
  }
  out->sideband.max_regno = std::max(out->sideband.max_regno, max_reg + 1);
}

// On MIPS (`#ifndef SMALL_REGISTER_CLASSES`), `reload1.c:486, 709, 2221, 3660`
// places every hard register in `regs_explicitly_used` (including
// `CALL_INSN_FUNCTION_USAGE`) into `bad_spill_regs` / `forbidden_regs`,
// forbidding `reload()` from ever choosing it as a `spill_regs` reload scratch
// register (`new_spill_reg` aborts if `forbidden_regs[hr]` is set). Therefore,
// any hard register `hr` in `proven_spill_regs` (excluding `combine_reloads` /
// `find_dummy_reload` operand reuse) could NOT have been in
// `CALL_INSN_FUNCTION_USAGE` or explicitly referenced as a non-`scratch_list`
// hard register in pre-reload RTL.
// Mirrors `reload1.c:6929-6974` (`delete_output_reload`): when a single-block
// spilled pseudo `p` on `hr` had its store deleted and its pattern references
// replaced by `hr`, GCC left `REG_DEAD (reg:M p)` intact on its killing
// consumer insn. Locate that unique orphan `p` (zero pattern occurrences across
// the CFG) so lifting `hr` reclaims `p` instead of minting a duplicate pseudo.
int FindOrphanDeleteOutputReloadPseudo(const std::vector<RtlPatternAndNotes>& blk_insns,
                                       size_t def_idx, int hr, RtlMachineMode def_mode, bool gp64,
                                       bool fp64, const absl::btree_set<int>& pattern_pseudos,
                                       const absl::btree_set<int>& reclaimed_orphans,
                                       const absl::flat_hash_map<int, int>& reg_renumber) {
  const int nw = std::max(1, MipsHardRegNregs(hr, def_mode, gp64, fp64));
  auto expr_reads_hr_range = [&](const RtlExpr& e) {
    bool reads = false;
    e.Visit([&](const RtlExpr& n) {
      if (reads || n.op != RtlOp::kReg || n.IsArgPointerReg()) {
        return;
      }
      const int n_hr = EffectiveHardReg(n.RegNo(), reg_renumber);
      if (n_hr < 0 || n_hr >= kFirstPseudoRegister) {
        return;
      }
      const int n_nw = std::max(1, MipsHardRegNregs(n_hr, n.mode, gp64, fp64));
      if (n_hr < hr + nw && hr < n_hr + n_nw) {
        reads = true;
      }
    });
    return reads;
  };
  auto elem_reads_hr_range = [&](const RtlExpr& elem) {
    if (elem.op == RtlOp::kClobber) {
      return false;
    }
    if (elem.op == RtlOp::kSet && elem.children.size() == 2) {
      if (expr_reads_hr_range(elem.children[1])) {
        return true;
      }
      const RtlExpr* dst = &elem.children[0];
      while ((dst->op == RtlOp::kSubreg || dst->op == RtlOp::kStrictLowPart ||
              dst->op == RtlOp::kZeroExtract || dst->op == RtlOp::kSignExtract) &&
             !dst->children.empty()) {
        for (size_t ci = 1; ci < dst->children.size(); ++ci) {
          if (expr_reads_hr_range(dst->children[ci])) {
            return true;
          }
        }
        dst = &dst->children[0];
      }
      return dst->op == RtlOp::kMem && !dst->children.empty() &&
             expr_reads_hr_range(dst->children[0]);
    }
    return expr_reads_hr_range(elem);
  };
  auto pat_reads_hr_range = [&](const RtlExpr& pat) {
    if (pat.op == RtlOp::kParallel) {
      for (const RtlExpr& ch : pat.children) {
        if (elem_reads_hr_range(ch)) {
          return true;
        }
      }
      return false;
    }
    return elem_reads_hr_range(pat);
  };
  auto writes_or_clobbers_hr_range = [&](const RtlExpr& pat) {
    for (int w = 0; w < nw && hr + w < kFirstPseudoRegister; ++w) {
      if (InsnWritesOrClobbersRegOrEffHr(pat, reg_renumber, gp64, fp64, hr + w, hr + w)) {
        return true;
      }
    }
    return false;
  };
  size_t last_use_idx = blk_insns.size();
  for (size_t k = def_idx + 1; k < blk_insns.size(); ++k) {
    const RtlExpr& p = blk_insns[k].pattern;
    if (IsCallPattern(p)) break;
    if (pat_reads_hr_range(p)) {
      last_use_idx = k;
    }
    if (writes_or_clobbers_hr_range(p) || IsControlFlowBoundaryPattern(p)) break;
  }
  if (last_use_idx >= blk_insns.size()) {
    return -1;
  }
  int found = -1;
  for (const RtlRegNote& note : blk_insns[last_use_idx].reg_notes) {
    if (note.kind != RtlMachineMode::kRegDead || !note.datum.IsPseudoReg() ||
        note.datum.mode != def_mode) {
      continue;
    }
    const int cand = note.datum.RegNo();
    if (cand < kFirstPseudoRegister || pattern_pseudos.contains(cand) ||
        reclaimed_orphans.contains(cand)) {
      continue;
    }
    const auto rit = reg_renumber.find(cand);
    if (rit != reg_renumber.end() && rit->second >= 0 && rit->second != hr) {
      continue;
    }
    if (found >= 0 && found != cand) {
      return -1;
    }
    found = cand;
  }
  return found;
}

void CleanupReversedReloadRegsExplicitUses(
    const MipsReloadFrameLayout& layout, const absl::flat_hash_set<int>& proven_spill_regs,
    int* max_existing_regno, RtlControlFlowGraph* out,
    std::vector<std::vector<RtlPatternAndNotes>>* all_parsed_blocks,
    absl::flat_hash_map<int, RtlMachineMode>* pseudo_widest_mode,
    absl::flat_hash_set<int>* target_note_pseudos,
    absl::btree_set<size_t>* reclaimed_orphan_blocks = nullptr,
    absl::btree_set<int>* reclaimed_orphan_pseudos = nullptr) {
  if (proven_spill_regs.empty()) {
    return;
  }

  // Lift any surviving explicit hard-register def/use web for `hr` in
  // `proven_spill_regs` to an allocated pseudo `p` with `reg_renumber[p] = hr`.
  int max_reg = std::max(kFirstPseudoRegister - 1, out->sideband.max_regno - 1);
  if (max_existing_regno != nullptr) {
    max_reg = std::max(max_reg, *max_existing_regno);
  }
  for (const auto& [r, _] : out->sideband.reg_renumber) {
    max_reg = std::max(max_reg, r);
  }
  absl::btree_set<int> pattern_pseudos;
  for (const auto& blk_insns : *all_parsed_blocks) {
    for (const RtlPatternAndNotes& insn : blk_insns) {
      insn.pattern.Visit([&](const RtlExpr& node) {
        if (node.IsPseudoReg()) {
          max_reg = std::max(max_reg, node.RegNo());
          pattern_pseudos.insert(node.RegNo());
        }
      });
    }
  }
  absl::btree_set<int> reclaimed_orphans;

  auto non_clobber_mentions_hr = [](const RtlExpr& pat, int hr) -> bool {
    if (pat.op == RtlOp::kClobber) {
      return false;
    }
    if (pat.op == RtlOp::kParallel) {
      for (const RtlExpr& elem : pat.children) {
        if (elem.op != RtlOp::kClobber && elem.ContainsReg(hr)) {
          return true;
        }
      }
      return false;
    }
    return pat.ContainsReg(hr);
  };

  std::vector<int> sorted_proven_spill_regs(proven_spill_regs.begin(), proven_spill_regs.end());
  std::sort(sorted_proven_spill_regs.begin(), sorted_proven_spill_regs.end());
  for (int hr : sorted_proven_spill_regs) {
    if (hr < 2 || hr >= 64 || hr == 28 || hr == kStackPointerRegnum || hr == kFramePointerRegnum ||
        hr == kReturnAddressRegnum) {
      continue;
    }

    // Check whether `hr` is referenced outside `PARALLEL` `scratch_list`
    // `(clobber (reg hr))` elements, and reject if `hr` appears in a `USE` /
    // `CALL_INSN` or can be read along an unkilled path from entry block 0.
    bool blocked = false;
    bool has_ref = false;
    bool has_distinct_modes = false;
    RtlMachineMode first_mode = RtlMachineMode::kNone;
    RtlMachineMode widest_mode = RtlMachineMode::kSI;
    const size_t nblocks = all_parsed_blocks->size();
    std::vector<bool> blk_reads_before_write(nblocks, false);
    std::vector<bool> blk_writes(nblocks, false);

    auto find_unique_set_writing_hr = [](RtlExpr* pat, int target_hr,
                                         bool* multiple_writes) -> RtlExpr* {
      *multiple_writes = false;
      if (pat->op == RtlOp::kSet && pat->children.size() == 2 && pat->children[0].IsHardReg() &&
          pat->children[0].RegNo() == target_hr) {
        return pat;
      }
      if (pat->op == RtlOp::kParallel) {
        RtlExpr* found = nullptr;
        for (RtlExpr& ch : pat->children) {
          if (ch.op == RtlOp::kSet && ch.children.size() == 2 && ch.children[0].IsHardReg() &&
              ch.children[0].RegNo() == target_hr) {
            if (found != nullptr) {
              *multiple_writes = true;
              return nullptr;
            }
            found = &ch;
          }
        }
        return found;
      }
      return nullptr;
    };

    for (size_t b = 0; b < nblocks && !blocked; ++b) {
      bool written_in_blk = false;
      for (const RtlPatternAndNotes& insn : (*all_parsed_blocks)[b]) {
        if (!non_clobber_mentions_hr(insn.pattern, hr)) {
          if (insn.pattern.op == RtlOp::kClobber && insn.pattern.ContainsReg(hr)) {
            blocked = true;
            break;
          }
          continue;
        }
        if (insn.pattern.op == RtlOp::kUse || insn.pattern.op == RtlOp::kClobber ||
            IsCallPattern(insn.pattern)) {
          blocked = true;
          break;
        }
        if (insn.pattern.op == RtlOp::kParallel) {
          for (const RtlExpr& elem : insn.pattern.children) {
            if (elem.op == RtlOp::kUse && elem.ContainsReg(hr)) {
              blocked = true;
              break;
            }
          }
          if (blocked) {
            break;
          }
        }
        if (!written_in_blk) {
          RtlExpr probe = insn.pattern;
          if (ReplaceReadRegInPattern(&probe, hr, RtlMachineMode::kNone,
                                      RtlExpr::MakeReg(RtlMachineMode::kSI, 0))) {
            blk_reads_before_write[b] = true;
          }
          if (insn.pattern.op == RtlOp::kSet && !insn.pattern.children.empty() &&
              insn.pattern.children[0].IsHardReg() && insn.pattern.children[0].RegNo() == hr) {
            written_in_blk = true;
          } else if (insn.pattern.op == RtlOp::kParallel && !insn.pattern.children.empty() &&
                     insn.pattern.children[0].op == RtlOp::kSet &&
                     !insn.pattern.children[0].children.empty() &&
                     insn.pattern.children[0].children[0].IsHardReg() &&
                     insn.pattern.children[0].children[0].RegNo() == hr) {
            written_in_blk = true;
          } else {
            blocked = true;
            break;
          }
        }
        auto scan_mode = [&](const RtlExpr& sub) {
          sub.Visit([&](const RtlExpr& n) {
            if (n.IsHardReg() && n.RegNo() == hr) {
              if (!has_ref) {
                first_mode = n.mode;
                widest_mode = n.mode;
              } else {
                if (n.mode != first_mode) {
                  has_distinct_modes = true;
                }
                if (MipsModeByteSize(n.mode) > MipsModeByteSize(widest_mode)) {
                  widest_mode = n.mode;
                }
              }
              has_ref = true;
            }
          });
        };
        if (insn.pattern.op == RtlOp::kParallel) {
          for (const RtlExpr& elem : insn.pattern.children) {
            if (elem.op != RtlOp::kClobber) {
              scan_mode(elem);
            }
          }
        } else {
          scan_mode(insn.pattern);
        }
      }
      blk_writes[b] = written_in_blk;
    }
    if (!blocked && has_ref && nblocks > 0) {
      std::vector<bool> entry_reaches(nblocks, false);
      entry_reaches[0] = true;
      bool changed = true;
      while (changed) {
        changed = false;
        for (size_t b = 0; b < nblocks; ++b) {
          if (!entry_reaches[b] || blk_writes[b]) {
            continue;
          }
          for (size_t succ : out->rpo_blocks[b].successors) {
            if (succ < nblocks && !entry_reaches[succ]) {
              entry_reaches[succ] = true;
              changed = true;
            }
          }
        }
      }
      for (size_t b = 0; b < nblocks; ++b) {
        if (entry_reaches[b] && blk_reads_before_write[b]) {
          blocked = true;
          break;
        }
      }
    }
    if (blocked || !has_ref) {
      continue;
    }

    int cross_block_pseudo = -1;
    bool used_across_blocks = false;
    int seen_blocks = 0;
    for (const auto& blk_insns : *all_parsed_blocks) {
      bool blk_has = false;
      for (const RtlPatternAndNotes& insn : blk_insns) {
        if (non_clobber_mentions_hr(insn.pattern, hr)) {
          blk_has = true;
          break;
        }
      }
      if (blk_has) {
        ++seen_blocks;
      }
    }
    // Per `emit-rtl.c:515-520` (`gen_reg_rtx`), every GCC pseudo register
    // `regno_reg_rtx[p]` has a single fixed `GET_MODE`. Never collapse
    // distinct-mode hard-register references into one pseudo.
    if (seen_blocks > 1) {
      if (has_distinct_modes) {
        continue;
      }
      used_across_blocks = true;
      cross_block_pseudo = ++max_reg;
      out->sideband.reg_renumber[cross_block_pseudo] = hr;
      (*pseudo_widest_mode)[cross_block_pseudo] = widest_mode;
      target_note_pseudos->insert(cross_block_pseudo);
    } else {
      bool single_block_mode_conflict = false;
      for (auto& blk_insns : *all_parsed_blocks) {
        RtlMachineMode active_mode = RtlMachineMode::kNone;
        for (RtlPatternAndNotes& insn : blk_insns) {
          if (!non_clobber_mentions_hr(insn.pattern, hr)) {
            continue;
          }
          bool multi_w = false;
          RtlExpr* set_elem = find_unique_set_writing_hr(&insn.pattern, hr, &multi_w);
          if (multi_w) {
            single_block_mode_conflict = true;
            break;
          }
          auto check_reads_mode = [&](const RtlExpr& sub) {
            sub.Visit([&](const RtlExpr& n) {
              if (n.IsHardReg() && n.RegNo() == hr &&
                  (active_mode == RtlMachineMode::kNone || n.mode != active_mode)) {
                single_block_mode_conflict = true;
              }
            });
          };
          if (set_elem != nullptr) {
            check_reads_mode(set_elem->children[1]);
            if (insn.pattern.op == RtlOp::kParallel) {
              for (const RtlExpr& ch : insn.pattern.children) {
                if (&ch != set_elem && ch.op != RtlOp::kClobber) {
                  check_reads_mode(ch);
                }
              }
            }
            active_mode = set_elem->children[0].mode;
          } else if (insn.pattern.op == RtlOp::kParallel) {
            for (const RtlExpr& ch : insn.pattern.children) {
              if (ch.op != RtlOp::kClobber) {
                check_reads_mode(ch);
              }
            }
          } else {
            check_reads_mode(insn.pattern);
          }
          if (single_block_mode_conflict) {
            break;
          }
        }
        if (single_block_mode_conflict) {
          break;
        }
      }
      if (single_block_mode_conflict) {
        continue;
      }
    }

    auto rewrite_expr_hr = [](auto& self, RtlExpr& e, int target_hr, int new_p) -> void {
      if (e.IsHardReg() && e.RegNo() == target_hr) {
        e = RtlExpr::MakeReg(e.mode, new_p, e.flags);
        return;
      }
      for (RtlExpr& ch : e.children) {
        self(self, ch, target_hr, new_p);
      }
    };

    for (size_t blk_idx = 0; blk_idx < all_parsed_blocks->size(); ++blk_idx) {
      auto& blk_insns = (*all_parsed_blocks)[blk_idx];
      int active_p = cross_block_pseudo;
      for (size_t insn_idx = 0; insn_idx < blk_insns.size(); ++insn_idx) {
        RtlPatternAndNotes& insn = blk_insns[insn_idx];
        if (!non_clobber_mentions_hr(insn.pattern, hr)) {
          continue;
        }
        bool multi_w = false;
        RtlExpr* set_elem =
            !used_across_blocks ? find_unique_set_writing_hr(&insn.pattern, hr, &multi_w) : nullptr;
        if (set_elem != nullptr) {
          if (active_p >= kFirstPseudoRegister) {
            rewrite_expr_hr(rewrite_expr_hr, set_elem->children[1], hr, active_p);
            if (insn.pattern.op == RtlOp::kParallel) {
              for (RtlExpr& ch : insn.pattern.children) {
                if (&ch != set_elem && ch.op != RtlOp::kClobber) {
                  rewrite_expr_hr(rewrite_expr_hr, ch, hr, active_p);
                }
              }
            }
          }
          const int orphan_p = FindOrphanDeleteOutputReloadPseudo(
              blk_insns, insn_idx, hr, set_elem->children[0].mode, layout.gp64, layout.fp64,
              pattern_pseudos, reclaimed_orphans, out->sideband.reg_renumber);
          if (orphan_p >= kFirstPseudoRegister) {
            active_p = orphan_p;
            reclaimed_orphans.insert(orphan_p);
            pattern_pseudos.insert(orphan_p);
            max_reg = std::max(max_reg, orphan_p);
            if (reclaimed_orphan_blocks != nullptr) {
              reclaimed_orphan_blocks->insert(blk_idx);
            }
            if (reclaimed_orphan_pseudos != nullptr) {
              reclaimed_orphan_pseudos->insert(orphan_p);
            }
          } else {
            active_p = ++max_reg;
          }
          out->sideband.reg_renumber[active_p] = hr;
          (*pseudo_widest_mode)[active_p] = set_elem->children[0].mode;
          target_note_pseudos->insert(active_p);
          set_elem->children[0] =
              RtlExpr::MakeReg(set_elem->children[0].mode, active_p, set_elem->children[0].flags);
          RemoveDeadOrUnusedNotesForReg(&insn.reg_notes, hr);
          continue;
        }
        if (active_p < kFirstPseudoRegister) {
          active_p = ++max_reg;
          out->sideband.reg_renumber[active_p] = hr;
          (*pseudo_widest_mode)[active_p] = widest_mode;
          target_note_pseudos->insert(active_p);
        }
        if (insn.pattern.op == RtlOp::kParallel) {
          for (RtlExpr& elem : insn.pattern.children) {
            if (elem.op != RtlOp::kClobber) {
              rewrite_expr_hr(rewrite_expr_hr, elem, hr, active_p);
            }
          }
          for (RtlRegNote& note : insn.reg_notes) {
            if (note.kind != RtlMachineMode::kRegUnused || !insn.pattern.ContainsReg(hr)) {
              rewrite_expr_hr(rewrite_expr_hr, note.datum, hr, active_p);
            }
          }
        } else {
          insn.RewriteRegs([&](RtlExpr& reg) {
            if (reg.IsHardReg() && reg.RegNo() == hr) {
              reg = RtlExpr::MakeReg(reg.mode, active_p, reg.flags);
            }
          });
        }
      }
    }
  }
  if (max_existing_regno != nullptr) {
    *max_existing_regno = std::max(*max_existing_regno, max_reg);
  }
  out->sideband.max_regno = std::max(out->sideband.max_regno, max_reg + 1);
}

// Reverses `reload` in-place reassignment of `local-alloc` earlyclobber
// `match_scratch` hard registers (`reload.c:3146-3218` `immune_p` earlyclobber
// conflict detection, `reload1.c:504-506, 2441-2450, 6254-6276`
// `mark_scratch_live` / `emit_reload_insns`) by querying the exact forward
// `local_alloc_model` (`local-alloc.c:306-389` `alloc_qty_for_scratch`,
// `local-alloc.c:1370-1417` `block_alloc`, `local-alloc.c:2073-2217`
// `find_free_reg` natural MIPS register order) and `CollectMipsMatchScratchSpecs`
// (`config/mips/mips.md:1596-1636, 2485-2514, 3587-3668`).
void RestorePreReloadMatchScratchConflicts(
    const CompilationProfile& profile, bool gp64, bool fp64,
    std::vector<std::vector<RtlPatternAndNotes>>* all_parsed_blocks_ptr, RtlControlFlowGraph* out,
    absl::flat_hash_set<int>* reversed_reload_regs) {
  if (profile.optimize_level <= 0) {
    return;
  }
  const MipsTargetConfig mips_cfg = ExtractMipsTargetConfig(ParseProfileFlags(profile));
  auto& all_parsed_blocks = *all_parsed_blocks_ptr;

  // Quickly find which blocks contain at least one `match_scratch` `PARALLEL`
  // with an allocated earlyclobber (`&`) hard-register scratch.
  std::vector<size_t> candidate_blocks;
  for (size_t b = 0; b < all_parsed_blocks.size() && b < out->rpo_blocks.size(); ++b) {
    for (const RtlPatternAndNotes& pn : all_parsed_blocks[b]) {
      const std::vector<MipsMatchScratchSpec> specs =
          CollectMipsMatchScratchSpecs(pn.pattern, mips_cfg);
      const bool has_earlyclobber_hard =
          std::any_of(specs.begin(), specs.end(), [](const MipsMatchScratchSpec& s) {
            return s.earlyclobber && s.allocated_hard_reg >= 0;
          });
      if (has_earlyclobber_hard) {
        candidate_blocks.push_back(b);
        break;
      }
    }
  }
  if (candidate_blocks.empty()) {
    return;
  }

  RtlControlFlowGraph live_cfg = *out;
  ReconstructRtlLiveness(&live_cfg, profile,
                         RtlLivenessOptions{.reload_completed = false, .update_reg_notes = false});
  const MipsCfgRegAllocSummary alloc_summary =
      AnalyzeCfgForMipsRegAlloc(live_cfg, live_cfg, mips_cfg);

  // Mirrors `reload.c:3178-3206`: collects hard registers read in any input
  // operand or `MEM` address of `pat` that an earlyclobber (`&`) scratch
  // operand is not `immune_p` to.
  auto collect_earlyclobber_conflict_hrs = [&](const RtlExpr& pat) -> HardRegSet {
    HardRegSet conflict_hrs;
    auto mark_expr = [&](const RtlExpr& expr) {
      expr.Visit([&](const RtlExpr& node) {
        if (node.op == RtlOp::kReg && !node.IsArgPointerReg()) {
          const int hr = EffectiveHardReg(node.RegNo(), out->sideband.reg_renumber);
          if (hr >= 0 && hr < kFirstPseudoRegister) {
            const int nw = std::max(1, MipsHardRegNregs(hr, node.mode, gp64, fp64));
            for (int w = 0; w < nw && hr + w < kFirstPseudoRegister; ++w) {
              conflict_hrs.SetBit(hr + w);
            }
          }
        }
      });
    };
    auto inspect_elem = [&](const RtlExpr& elem) {
      if (elem.op == RtlOp::kClobber) {
        return;
      }
      if (elem.op == RtlOp::kSet && elem.children.size() == 2) {
        if (elem.children[0].op != RtlOp::kReg) {
          mark_expr(elem.children[0]);
        }
        mark_expr(elem.children[1]);
        return;
      }
      mark_expr(elem);
    };
    if (pat.op == RtlOp::kParallel) {
      for (const RtlExpr& elem : pat.children) {
        inspect_elem(elem);
      }
    } else {
      inspect_elem(pat);
    }
    return conflict_hrs;
  };

  auto range_overlaps_set = [&](int hr, RtlMachineMode mode, const HardRegSet& hrs) -> bool {
    if (hr < 0 || hr >= kFirstPseudoRegister) {
      return false;
    }
    const int nw = std::max(1, MipsHardRegNregs(hr, mode, gp64, fp64));
    for (int w = 0; w < nw && hr + w < kFirstPseudoRegister; ++w) {
      if (hrs.TestBit(hr + w)) {
        return true;
      }
    }
    return false;
  };

  for (size_t b : candidate_blocks) {
    std::optional<LocalBlockAllocModel> model = BuildSingleBlockLocalAllocModel(
        b, &live_cfg, live_cfg, mips_cfg, alloc_summary.live_at_any_block_start,
        alloc_summary.pseudo_summaries, alloc_summary.pseudo_modes,
        alloc_summary.float_pseudo_reg_classes, /*bump_caller_saves_refs=*/false,
        /*include_scratch_only_blocks=*/true);
    if (!model.has_value()) {
      continue;
    }
    absl::btree_map<std::pair<size_t, size_t>, int> sim_scratch_hrs;
    SimulateLocalBlockAlloc(*model, /*custom_pass2_order=*/nullptr, /*sim_hr_out=*/nullptr,
                            &sim_scratch_hrs);

    bool block_changed = false;
    for (size_t i = 0; i < all_parsed_blocks[b].size(); ++i) {
      RtlPatternAndNotes& pn = all_parsed_blocks[b][i];
      const std::vector<MipsMatchScratchSpec> specs =
          CollectMipsMatchScratchSpecs(pn.pattern, mips_cfg);
      if (specs.empty()) {
        continue;
      }
      bool has_earlyclobber = false;
      bool all_have_sim = true;
      for (const MipsMatchScratchSpec& spec : specs) {
        if (spec.earlyclobber) {
          has_earlyclobber = true;
        }
        auto it = sim_scratch_hrs.find({i, spec.parallel_child_idx});
        if (spec.allocated_hard_reg < 0 || it == sim_scratch_hrs.end() || it->second < 0) {
          all_have_sim = false;
          break;
        }
      }
      if (!has_earlyclobber || !all_have_sim) {
        continue;
      }

      const HardRegSet conflict_hrs = collect_earlyclobber_conflict_hrs(pn.pattern);
      bool non_colliding_match = true;
      bool any_colliding_diff = false;
      for (const MipsMatchScratchSpec& spec : specs) {
        const int cur_hr = spec.allocated_hard_reg;
        const int pre_hr = sim_scratch_hrs.at({i, spec.parallel_child_idx});
        const bool collides =
            spec.earlyclobber && range_overlaps_set(pre_hr, spec.mode.mode, conflict_hrs);
        if (!collides) {
          if (cur_hr != pre_hr) {
            non_colliding_match = false;
            break;
          }
        } else if (cur_hr != pre_hr) {
          any_colliding_diff = true;
        }
      }
      if (!non_colliding_match || !any_colliding_diff) {
        continue;
      }

      for (const MipsMatchScratchSpec& spec : specs) {
        const int cur_hr = spec.allocated_hard_reg;
        const int pre_hr = sim_scratch_hrs.at({i, spec.parallel_child_idx});
        if (cur_hr == pre_hr || !spec.earlyclobber ||
            !range_overlaps_set(pre_hr, spec.mode.mode, conflict_hrs)) {
          continue;
        }
        if (reversed_reload_regs != nullptr && cur_hr >= 0 && cur_hr < kFirstPseudoRegister) {
          const int cur_nw = std::max(1, MipsHardRegNregs(cur_hr, spec.mode.mode, gp64, fp64));
          for (int w = 0; w < cur_nw && cur_hr + w < kFirstPseudoRegister; ++w) {
            reversed_reload_regs->insert(cur_hr + w);
          }
        }
        pn.pattern.children[spec.parallel_child_idx].children[0].SetRegNo(pre_hr);
        for (RtlRegNote& n : pn.reg_notes) {
          if (n.kind == RtlMachineMode::kRegUnused && n.datum.IsHardReg() &&
              n.datum.RegNo() == cur_hr) {
            n.datum.SetRegNo(pre_hr);
            break;
          }
        }
      }
      out->rpo_blocks[b].instructions[i] = FormatGccPrintRtlPatternAndNotes(
          pn.pattern, pn.reg_notes, pn.bracketed_notes, /*call_fusage=*/{});
      block_changed = true;
    }
    if (block_changed) {
      out->rpo_blocks[b].SyncRtlInsnsFromInstructions();
      for (size_t i = 0; i < out->rpo_blocks[b].rtl_insns.size() && i < all_parsed_blocks[b].size();
           ++i) {
        if (all_parsed_blocks[b][i].has_explicit_call_fusage &&
            !out->rpo_blocks[b].rtl_insns[i].has_explicit_call_fusage) {
          out->rpo_blocks[b].rtl_insns[i].has_explicit_call_fusage = true;
          out->rpo_blocks[b].rtl_insns[i].call_fusage = all_parsed_blocks[b][i].call_fusage;
        }
      }
    }
  }
}

// Mirrors `reload1.c:3493-3499, 6254-6262` (`spill_hard_reg`, `emit_reload_insns`
// `REG_UNUSED` scratch clobber reassignment from `spill_regs`) and
// `local-alloc.c:2073-2217` (`find_free_reg`): when `reload` spilled hard
// registers in `proven_spill_regs`, dedicated single-insn unused non-call
// `PARALLEL` `(clobber (reg:M p))` scratch pseudos evicted from one spill
// register were re-assigned round-robin across `spill_regs`. Restore each such
// pseudo's pre-reload `reg_renumber[p]` to its `local_alloc_model` assignment
// whenever both the current and simulated hard registers lie in the same bank
// of `proven_spill_regs` and updating `reg_renumber` preserves
// `order_regs_for_reload` (`reload1.c:1671, 1708-1726`).
void RestoreSpilledParallelClobberPseudosToLocalAlloc(
    const ParsedCompilerFlags& parsed_flags, const MipsReloadFrameLayout& layout,
    const absl::flat_hash_set<int>& proven_spill_regs,
    const absl::btree_set<int>& proven_di_spill_pairs,
    const absl::btree_map<int, PriorClobberEvacBudget>& prior_clobber_evac_budget,
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks,
    RtlControlFlowGraph* out) {
  if (parsed_flags.opt_level <= 0 || out == nullptr || proven_spill_regs.empty()) {
    return;
  }
  const absl::btree_set<int> dedicated_clobber_pseudos =
      CollectDedicatedParallelClobberPseudos(all_parsed_blocks, /*require_single_unused=*/true);

  absl::btree_map<size_t, std::vector<std::pair<int, RtlMachineMode>>> cands_by_block;
  for (size_t b = 0; b < all_parsed_blocks.size() && b < out->rpo_blocks.size(); ++b) {
    for (const RtlPatternAndNotes& pn : all_parsed_blocks[b]) {
      if (pn.pattern.op != RtlOp::kParallel || IsCallPattern(pn.pattern)) {
        continue;
      }
      for (const RtlExpr& ch : pn.pattern.children) {
        if (ch.op != RtlOp::kClobber || ch.children.size() != 1 || !ch.children[0].IsPseudoReg()) {
          continue;
        }
        const int p = ch.children[0].RegNo();
        if (!dedicated_clobber_pseudos.contains(p)) {
          continue;
        }
        const auto rit = out->sideband.reg_renumber.find(p);
        if (rit == out->sideband.reg_renumber.end() || !proven_spill_regs.contains(rit->second)) {
          continue;
        }
        const auto ref_it = out->sideband.reg_n_refs.find(p);
        const auto dth_it = out->sideband.reg_n_deaths.find(p);
        if (ref_it == out->sideband.reg_n_refs.end() || ref_it->second != 1 ||
            dth_it == out->sideband.reg_n_deaths.end() || dth_it->second != 1) {
          continue;
        }
        if (MipsHardRegNregs(rit->second, ch.children[0].mode, layout.gp64, layout.fp64) == 1) {
          cands_by_block[b].emplace_back(p, ch.children[0].mode);
        }
      }
    }
  }
  if (cands_by_block.empty()) {
    return;
  }

  const MipsTargetConfig mips_cfg = ExtractMipsTargetConfig(parsed_flags);
  const MipsCfgRegAllocSummary alloc_summary = AnalyzeCfgForMipsRegAlloc(*out, *out, mips_cfg);
  auto same_bank = [](int h1, int h2) {
    return (h1 >= 0 && h1 < 32 && h2 >= 0 && h2 < 32) ||
           (h1 >= 32 && h1 < 64 && h2 >= 32 && h2 < 64);
  };

  absl::btree_map<int, int> remaining_evac_headroom;
  for (const auto& [hr, budget] : prior_clobber_evac_budget) {
    remaining_evac_headroom[hr] = budget.max_extra_uses;
  }

  for (const auto& [b, cands] : cands_by_block) {
    RtlControlFlowGraph probe = *out;
    std::optional<LocalBlockAllocModel> model = BuildSingleBlockLocalAllocModel(
        b, &probe, *out, mips_cfg, alloc_summary.live_at_any_block_start,
        alloc_summary.pseudo_summaries, alloc_summary.pseudo_modes,
        alloc_summary.float_pseudo_reg_classes, /*bump_caller_saves_refs=*/false,
        /*include_scratch_only_blocks=*/false);
    if (!model.has_value()) {
      continue;
    }
    absl::btree_map<int, int> sim_hr;
    SimulateLocalBlockAlloc(*model, /*custom_pass2_order=*/nullptr, &sim_hr);
    std::vector<std::pair<int, int>> proposed;
    absl::btree_map<int, int> hr_delta;
    for (const auto& [p, mode] : cands) {
      const auto sit = sim_hr.find(p);
      if (sit == sim_hr.end() || sit->second < 0) {
        continue;
      }
      const int cur_hr = out->sideband.reg_renumber.at(p);
      const int new_hr = sit->second;
      if (new_hr == cur_hr || !proven_spill_regs.contains(new_hr) || !same_bank(cur_hr, new_hr) ||
          MipsHardRegNregs(new_hr, mode, layout.gp64, layout.fp64) != 1) {
        continue;
      }
      proposed.emplace_back(p, new_hr);
      --hr_delta[cur_hr];
      ++hr_delta[new_hr];
    }
    if (proposed.empty()) {
      continue;
    }
    // Verify net per-hard-reg use deltas cannot push a group-start or single
    // spill register above its pre-existing use count (`reload1.c:1671,
    // 1708-1726`; odd halves of 2-reg `proven_di_spill_pairs` do not affect
    // group ordering) and never completely empty a previously occupied spill
    // hard register (`alter_reg` `spill_stack_slot[hr]` preservation).
    absl::btree_map<int, int> hr_occ_count;
    for (const auto& [p_occ, occ_hr] : out->sideband.reg_renumber) {
      if (p_occ >= kFirstPseudoRegister && occ_hr >= 0 && occ_hr < kFirstPseudoRegister) {
        ++hr_occ_count[occ_hr];
      }
    }
    bool order_safe = true;
    for (const auto& [hr, delta] : hr_delta) {
      if (delta < 0 && hr_occ_count[hr] + delta <= 0) {
        order_safe = false;
        break;
      }
      if (delta <= 0) {
        continue;
      }
      const bool odd_half_of_di_pair = !layout.gp64 && hr >= 2 && hr < 32 && (hr & 1) == 1 &&
                                       proven_di_spill_pairs.contains(hr - 1);
      const auto hit = remaining_evac_headroom.find(hr);
      const bool covered_by_prior_evac =
          (hit != remaining_evac_headroom.end() && delta <= hit->second);
      if (!odd_half_of_di_pair && !covered_by_prior_evac) {
        order_safe = false;
        break;
      }
    }
    if (!order_safe) {
      continue;
    }
    for (const auto& [hr, delta] : hr_delta) {
      if (delta <= 0) {
        continue;
      }
      const bool odd_half_of_di_pair = !layout.gp64 && hr >= 2 && hr < 32 && (hr & 1) == 1 &&
                                       proven_di_spill_pairs.contains(hr - 1);
      if (!odd_half_of_di_pair) {
        if (auto hit = remaining_evac_headroom.find(hr); hit != remaining_evac_headroom.end()) {
          hit->second = std::max(0, hit->second - delta);
        }
      }
    }
    for (const auto& [p, new_hr] : proposed) {
      out->sideband.reg_renumber[p] = new_hr;
    }
  }
}

// Mirrors `caller-save.c:110-126, 261-276` (`init_caller_save` /
// `setup_save_areas`), `caller-save.c:395-488` (`save_call_clobbered_regs`),
// `reload1.c:1905` (`if (caller_save_needed)`), and `global.c:1078-1095` /
// `local-alloc.c:2206-2214`: returns the bitmask of call-used non-call-fixed
// hard registers `[0, 64)` that would still appear live in `hard_regs_live` at
// a `CALL_INSN` under the current `REG_DEAD` / `REG_UNUSED` notes while having
// `regno_save_mem[regno][1] == 0` (triggering `abort()` at
// `caller-save.c:665`).
uint64_t ComputeCallerSaveMissingNoteHardMask(
    const RtlControlFlowGraph& out, const RtlControlFlowGraph& liveness_cfg,
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks, bool gp64, bool fp64) {
  const bool any_pseudo_crosses_call =
      std::any_of(liveness_cfg.sideband.reg_n_calls_crossed.begin(),
                  liveness_cfg.sideband.reg_n_calls_crossed.end(),
                  [](const auto& kv) { return kv.first >= kFirstPseudoRegister && kv.second > 0; });
  if (!any_pseudo_crosses_call) {
    return 0;
  }
  auto is_caller_savable = [fp64](int r) {
    return IsMipsCallerSavableHardReg(r) && (fp64 || r < 32 || (r & 1) == 0);
  };
  absl::btree_map<int, RtlMachineMode> pseudo_mode;
  for (const auto& blk : all_parsed_blocks) {
    for (const RtlPatternAndNotes& pn : blk) {
      pn.pattern.Visit([&](const RtlExpr& n) {
        if (n.IsPseudoReg() && n.mode != RtlMachineMode::kNone) {
          auto it = pseudo_mode.find(n.RegNo());
          if (it == pseudo_mode.end() || MipsModeByteSize(n.mode) > MipsModeByteSize(it->second)) {
            pseudo_mode[n.RegNo()] = n.mode;
          }
        }
      });
    }
  }
  uint64_t setup_save_areas_mask = 0;
  for (const auto& [p, hr] : out.sideband.reg_renumber) {
    if (p < kFirstPseudoRegister || hr < 0 || hr >= 64) {
      continue;
    }
    const auto cit = liveness_cfg.sideband.reg_n_calls_crossed.find(p);
    if (cit == liveness_cfg.sideband.reg_n_calls_crossed.end() || cit->second <= 0) {
      continue;
    }
    const auto mit = pseudo_mode.find(p);
    const RtlMachineMode pm = (mit != pseudo_mode.end()) ? mit->second : RtlMachineMode::kSI;
    const int nw = std::max(1, MipsHardRegNregs(hr, pm, gp64, fp64));
    for (int w = 0; w < nw && hr + w < 64; ++w) {
      if (is_caller_savable(hr + w)) {
        setup_save_areas_mask |= (uint64_t{1} << (hr + w));
      }
    }
  }

  auto reg_hard_mask = [&](const RtlExpr& expr) -> uint64_t {
    const RtlExpr* inner = &expr;
    int word = 0;
    const RtlMachineMode dm = expr.mode;
    if (inner->op == RtlOp::kSubreg && !inner->children.empty()) {
      word = static_cast<int>(inner->int_val);
      inner = &inner->children[0];
    }
    if (!inner->IsReg() || inner->IsArgPointerReg()) {
      return 0;
    }
    int hr = -1;
    if (inner->IsHardReg()) {
      hr = inner->RegNo() + word;
    } else {
      const auto rit = out.sideband.reg_renumber.find(inner->RegNo());
      if (rit != out.sideband.reg_renumber.end() && rit->second >= 0) {
        hr = rit->second + word;
      }
    }
    if (hr < 0 || hr >= 64) {
      return 0;
    }
    const int nw = std::max(1, MipsHardRegNregs(hr, dm, gp64, fp64));
    uint64_t mask = 0;
    for (int w = 0; w < nw && hr + w < 64; ++w) {
      mask |= (uint64_t{1} << (hr + w));
    }
    return mask;
  };

  auto note_stores_mask = [&](const RtlExpr& pat) -> uint64_t {
    uint64_t mask = 0;
    auto handle_elem = [&](const RtlExpr& elem) {
      if ((elem.op == RtlOp::kSet || elem.op == RtlOp::kClobber) && !elem.children.empty()) {
        mask |= reg_hard_mask(elem.children[0]);
      }
    };
    if (pat.op == RtlOp::kParallel) {
      for (const RtlExpr& ch : pat.children) {
        handle_elem(ch);
      }
    } else {
      handle_elem(pat);
    }
    return mask;
  };

  uint64_t leaked_mask = 0;
  for (size_t b = 0; b < all_parsed_blocks.size() && b < out.rpo_blocks.size(); ++b) {
    uint64_t hard_regs_live = 0;
    const auto live_it = liveness_cfg.sideband.basic_block_live_at_start.find(out.rpo_blocks[b].id);
    if (live_it != liveness_cfg.sideband.basic_block_live_at_start.end()) {
      for (int r : live_it->second) {
        if (r >= 0 && r < 64) {
          hard_regs_live |= (uint64_t{1} << r);
        } else if (r >= kFirstPseudoRegister) {
          const auto rit = out.sideband.reg_renumber.find(r);
          if (rit != out.sideband.reg_renumber.end() && rit->second >= 0 && rit->second < 64) {
            const auto mit = pseudo_mode.find(r);
            const RtlMachineMode pm =
                (mit != pseudo_mode.end()) ? mit->second : RtlMachineMode::kSI;
            const int nw = std::max(1, MipsHardRegNregs(rit->second, pm, gp64, fp64));
            for (int w = 0; w < nw && rit->second + w < 64; ++w) {
              hard_regs_live |= (uint64_t{1} << (rit->second + w));
            }
          }
        }
      }
    }
    for (const RtlPatternAndNotes& pn : all_parsed_blocks[b]) {
      for (const RtlRegNote& note : pn.reg_notes) {
        if (note.kind == RtlMachineMode::kRegDead) {
          hard_regs_live &= ~reg_hard_mask(note.datum);
        }
      }
      if (IsCallPattern(pn.pattern)) {
        for (const RtlExpr& fu : pn.call_fusage) {
          if (fu.op == RtlOp::kUse && !fu.children.empty()) {
            hard_regs_live &= ~reg_hard_mask(fu.children[0]);
          }
        }
        const uint64_t this_call_sets = note_stores_mask(pn.pattern);
        for (int r = 0; r < 64; ++r) {
          if (is_caller_savable(r) && ((hard_regs_live >> r) & uint64_t{1}) != 0 &&
              ((this_call_sets >> r) & uint64_t{1}) == 0 &&
              ((setup_save_areas_mask >> r) & uint64_t{1}) == 0) {
            leaked_mask |= (uint64_t{1} << r);
          }
        }
        hard_regs_live |= this_call_sets;
      } else {
        hard_regs_live |= note_stores_mask(pn.pattern);
      }
      // Mirrors `caller-save.c:485-487`: `REG_UNUSED` clears `hard_regs_live`
      // on both `CALL_INSN`s and non-call insns.
      for (const RtlRegNote& note : pn.reg_notes) {
        if (note.kind == RtlMachineMode::kRegUnused) {
          hard_regs_live &= ~reg_hard_mask(note.datum);
        }
      }
    }
  }
  return leaked_mask;
}

void FinalizePreReloadLivenessAndSideband(
    const CompilationProfile& profile, int input_max_regno, bool restored_any_fp,
    const absl::flat_hash_set<int>& target_note_pseudos,
    const absl::flat_hash_set<int>& combine_priority_dead_regs,
    const std::vector<int>& phantom_pseudos,
    std::vector<std::vector<RtlPatternAndNotes>>* all_parsed_blocks_ptr, RtlControlFlowGraph* out,
    absl::flat_hash_set<int>* reversed_reload_regs) {
  std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks = *all_parsed_blocks_ptr;
  bool gp64 = false;
  bool fp64 = false;
  DetectMipsRegisterWidthFlags(*out, &profile, &gp64, &fp64);
  RestorePreReloadMatchScratchConflicts(profile, gp64, fp64, &all_parsed_blocks, out,
                                        reversed_reload_regs);

  auto compute_insn_tied_hard_dead_mask = [&](const RtlExpr& pat) -> uint64_t {
    uint64_t alloc_pseudo_set_mask = 0;
    uint64_t direct_hard_set_mask = 0;
    auto collect_elem = [&](const RtlExpr& elem) {
      if ((elem.op != RtlOp::kSet && elem.op != RtlOp::kClobber) || elem.children.empty()) {
        return;
      }
      const RtlExpr* dst = &elem.children[0];
      int woff = 0;
      RtlMachineMode dm = dst->mode;
      if (dst->op == RtlOp::kSubreg && !dst->children.empty()) {
        woff = static_cast<int>(dst->int_val);
        dst = &dst->children[0];
      }
      if (dst->IsPseudoReg()) {
        const auto rit = out->sideband.reg_renumber.find(dst->RegNo());
        if (rit != out->sideband.reg_renumber.end() && rit->second >= 0 && rit->second < 64) {
          const int hr = rit->second + woff;
          const int nw = std::max(1, MipsHardRegNregs(hr, dm, gp64, fp64));
          for (int w = 0; w < nw && hr + w < 64; ++w) {
            if (hr + w >= 0) {
              alloc_pseudo_set_mask |= (uint64_t{1} << (hr + w));
            }
          }
        }
      } else if (dst->IsHardReg() && !dst->IsArgPointerReg()) {
        const int hr = dst->RegNo() + woff;
        const int nw = std::max(1, MipsHardRegNregs(hr, dm, gp64, fp64));
        for (int w = 0; w < nw && hr + w < 64; ++w) {
          if (hr + w >= 0) {
            direct_hard_set_mask |= (uint64_t{1} << (hr + w));
          }
        }
      }
    };
    if (pat.op == RtlOp::kParallel) {
      for (const RtlExpr& ch : pat.children) {
        collect_elem(ch);
      }
    } else {
      collect_elem(pat);
    }
    return alloc_pseudo_set_mask & ~direct_hard_set_mask;
  };

  // Mirrors `toplev.c:320, 554, 3387-3395`: `flag_caller_saves` is enabled at
  // `-O2+` or explicit `-fcaller-saves` (unless overridden by `-fno-caller-saves`).
  bool caller_saves_enabled = profile.optimize_level >= 2;
  for (const std::string& f : profile.c_flags) {
    if (f == "-fcaller-saves") caller_saves_enabled = true;
    if (f == "-fno-caller-saves") caller_saves_enabled = false;
  }
  bool has_tied_hard_dead_cand = false;
  bool has_caller_saves_call = false;
  if (profile.optimize_level > 0) {
    for (const auto& blk : all_parsed_blocks) {
      for (const RtlPatternAndNotes& pn : blk) {
        if (IsCallPattern(pn.pattern)) {
          if (caller_saves_enabled) has_caller_saves_call = true;
        } else if (compute_insn_tied_hard_dead_mask(pn.pattern) != 0) {
          has_tied_hard_dead_cand = true;
        }
      }
    }
  }
  const bool run_note_updates =
      !target_note_pseudos.empty() || has_tied_hard_dead_cand || has_caller_saves_call;

  RtlControlFlowGraph liveness_cfg = *out;
  ReconstructRtlLiveness(&liveness_cfg, profile,
                         RtlLivenessOptions{
                             .reload_completed = false,
                             .update_reg_notes = run_note_updates,
                             .infer_natural_loop_depth_if_no_notes = true,
                         });
  // Mirrors `sched.c:2779-3018` (`attach_deaths_insn`): when `sched1` ran
  // immediately before `local_alloc`, `.08.lreg` `REG_DEAD` notes follow
  // `sched1` operand order rather than `flow.c`'s reverse-operand order.
  if (run_note_updates && ParseProfileFlags(profile).RunsSched1()) {
    CanonicalizeCfgLivenessNoteOrder(&liveness_cfg, profile, /*sched_note_order=*/true,
                                     /*reload_completed=*/false);
  }
  const uint64_t caller_save_missing_note_mask =
      has_caller_saves_call
          ? ComputeCallerSaveMissingNoteHardMask(*out, liveness_cfg, all_parsed_blocks, gp64, fp64)
          : 0;

  auto same_reg_note = [](const RtlRegNote& a, const RtlRegNote& b) {
    return a.kind == b.kind && a.datum.op == RtlOp::kReg && b.datum.op == RtlOp::kReg &&
           !a.datum.IsArgPointerReg() && !b.datum.IsArgPointerReg() &&
           a.datum.RegNo() == b.datum.RegNo();
  };
  auto format_cfg_insn = [](const RtlPatternAndNotes& pn) {
    const bool is_top_call = pn.pattern.op != RtlOp::kSequence && IsCallPattern(pn.pattern);
    return FormatGccPrintRtlPatternAndNotes(
        pn.pattern, is_top_call ? absl::Span<const RtlRegNote>{} : pn.reg_notes, pn.bracketed_notes,
        /*call_fusage=*/{});
  };

  if (run_note_updates) {
    for (size_t b = 0; b < out->rpo_blocks.size(); ++b) {
      RtlBasicBlock& blk = out->rpo_blocks[b];
      const RtlBasicBlock& live_blk = liveness_cfg.rpo_blocks[b];
      bool block_notes_changed = false;
      for (size_t i = 0; i < all_parsed_blocks[b].size() && i < live_blk.instructions.size(); ++i) {
        absl::StatusOr<RtlPatternAndNotes> live_pn = ParsePatternAndNotes(live_blk.instructions[i]);
        if (!live_pn.ok()) {
          continue;
        }
        RtlPatternAndNotes& dst_pn = all_parsed_blocks[b][i];
        if (IsCallPattern(dst_pn.pattern)) {
          continue;
        }
        if (dst_pn.pattern.op == RtlOp::kUse && dst_pn.pattern.children.size() == 1 &&
            dst_pn.pattern.children[0].IsPseudoReg()) {
          const int up = dst_pn.pattern.children[0].RegNo();
          const auto sets_it = liveness_cfg.sideband.reg_n_sets.find(up);
          if (sets_it == liveness_cfg.sideband.reg_n_sets.end() || sets_it->second == 0) {
            continue;
          }
        }
        const bool is_unallocated_pseudo_def =
            dst_pn.pattern.op == RtlOp::kSet && dst_pn.pattern.children.size() == 2 &&
            dst_pn.pattern.children[0].IsPseudoReg() &&
            !out->sideband.reg_renumber.contains(dst_pn.pattern.children[0].RegNo());
        const uint64_t tied_hard_dead_mask =
            (profile.optimize_level > 0) ? compute_insn_tied_hard_dead_mask(dst_pn.pattern) : 0;
        auto is_erasable_managed_note = [&](const RtlRegNote& note) {
          if (note.kind != RtlMachineMode::kRegDead && note.kind != RtlMachineMode::kRegUnused) {
            return false;
          }
          if (note.datum.IsPseudoReg()) {
            if (target_note_pseudos.contains(note.datum.RegNo())) {
              return true;
            }
            if (caller_save_missing_note_mask != 0 && dst_pn.pattern.op != RtlOp::kUse) {
              const int p = note.datum.RegNo();
              const auto rit = out->sideband.reg_renumber.find(p);
              const auto cit = liveness_cfg.sideband.reg_n_calls_crossed.find(p);
              const bool crosses_call =
                  (cit != liveness_cfg.sideband.reg_n_calls_crossed.end() && cit->second > 0);
              if (!crosses_call && rit != out->sideband.reg_renumber.end() && rit->second >= 0 &&
                  rit->second < 64) {
                const int hr = rit->second;
                const int nw = std::max(1, MipsHardRegNregs(hr, note.datum.mode, gp64, fp64));
                for (int w = 0; w < nw && hr + w < 64; ++w) {
                  if ((caller_save_missing_note_mask & (uint64_t{1} << (hr + w))) != 0) {
                    return true;
                  }
                }
              }
            }
            return false;
          }
          if (note.datum.IsHardReg() && !note.datum.IsArgPointerReg()) {
            const int hr = note.datum.RegNo();
            if (hr >= 0 && hr < 64 && caller_save_missing_note_mask != 0 &&
                dst_pn.pattern.op != RtlOp::kUse) {
              const int nw = std::max(1, MipsHardRegNregs(hr, note.datum.mode, gp64, fp64));
              for (int w = 0; w < nw && hr + w < 64; ++w) {
                if ((caller_save_missing_note_mask & (uint64_t{1} << (hr + w))) != 0) {
                  return true;
                }
              }
            }
            if (note.kind == RtlMachineMode::kRegDead) {
              if (is_unallocated_pseudo_def && target_note_pseudos.contains(hr)) {
                return true;
              }
              if (hr >= 0 && hr < 64 && tied_hard_dead_mask != 0) {
                const int nw = std::max(1, MipsHardRegNregs(hr, note.datum.mode, gp64, fp64));
                for (int w = 0; w < nw && hr + w < 64; ++w) {
                  if ((tied_hard_dead_mask & (uint64_t{1} << (hr + w))) != 0) {
                    return true;
                  }
                }
              }
            }
          }
          return false;
        };

        std::vector<size_t> wanted_live_indices;
        for (size_t ni = 0; ni < live_pn->reg_notes.size(); ++ni) {
          const RtlRegNote& note = live_pn->reg_notes[ni];
          if (is_erasable_managed_note(note)) {
            wanted_live_indices.push_back(ni);
          }
        }
        const size_t before_sz = dst_pn.reg_notes.size();
        absl::flat_hash_set<size_t> matched_wanted;
        std::vector<RtlRegNote> kept_notes;
        kept_notes.reserve(dst_pn.reg_notes.size());
        dst_pn.reg_notes.erase(
            std::remove_if(
                dst_pn.reg_notes.begin(), dst_pn.reg_notes.end(),
                [&](const RtlRegNote& existing) {
                  const bool is_dup =
                      (existing.kind == RtlMachineMode::kRegDead ||
                       existing.kind == RtlMachineMode::kRegUnused) &&
                      std::any_of(kept_notes.begin(), kept_notes.end(),
                                  [&](const RtlRegNote& k) { return same_reg_note(k, existing); });
                  if (is_dup && is_erasable_managed_note(existing)) {
                    return true;
                  }
                  for (size_t wi : wanted_live_indices) {
                    if (!matched_wanted.contains(wi) &&
                        same_reg_note(existing, live_pn->reg_notes[wi])) {
                      matched_wanted.insert(wi);
                      kept_notes.push_back(existing);
                      return false;
                    }
                    // `flow.c:2507-2550`: when `existing` records a
                    // single-word `SImode` death `(reg:SI hr+w)` for
                    // a `(subreg:SI (reg:DI hr) w)` operand whose
                    // other word already died earlier, preserve the
                    // narrower subword death note instead of widening
                    // it to `(reg:DI hr)`.
                    if (!matched_wanted.contains(wi) && existing.kind == RtlMachineMode::kRegDead &&
                        live_pn->reg_notes[wi].kind == RtlMachineMode::kRegDead &&
                        existing.datum.IsHardReg() && existing.datum.mode == RtlMachineMode::kSi &&
                        live_pn->reg_notes[wi].datum.IsHardReg() &&
                        live_pn->reg_notes[wi].datum.mode == RtlMachineMode::kDi && !gp64) {
                      const int base_hr = live_pn->reg_notes[wi].datum.RegNo();
                      const int sub_hr = existing.datum.RegNo();
                      if (sub_hr == base_hr || sub_hr == base_hr + 1) {
                        bool has_matching_subreg = false;
                        dst_pn.pattern.Visit([&](const RtlExpr& n) {
                          if (n.op == RtlOp::kSubreg && n.mode == RtlMachineMode::kSi &&
                              n.int_val == (sub_hr - base_hr) && n.children.size() == 1 &&
                              n.children[0].IsHardReg() &&
                              n.children[0].mode == RtlMachineMode::kDi &&
                              n.children[0].RegNo() == base_hr) {
                            has_matching_subreg = true;
                          }
                        });
                        if (has_matching_subreg) {
                          matched_wanted.insert(wi);
                          kept_notes.push_back(existing);
                          return false;
                        }
                      }
                    }
                  }
                  if (is_erasable_managed_note(existing)) {
                    return true;
                  }
                  kept_notes.push_back(existing);
                  return false;
                }),
            dst_pn.reg_notes.end());
        if (dst_pn.reg_notes.size() != before_sz) {
          block_notes_changed = true;
        }
        for (size_t wi : wanted_live_indices) {
          if (matched_wanted.contains(wi)) {
            continue;
          }
          const RtlRegNote& wanted = live_pn->reg_notes[wi];
          auto insert_pos = dst_pn.reg_notes.end();
          for (size_t succ_i = wi + 1; succ_i < live_pn->reg_notes.size(); ++succ_i) {
            const RtlRegNote& succ = live_pn->reg_notes[succ_i];
            if (succ.kind == RtlMachineMode::kRegEquiv) {
              continue;
            }
            if (succ.kind == RtlMachineMode::kRegDead && succ.datum.op == RtlOp::kReg &&
                !succ.datum.IsArgPointerReg() &&
                combine_priority_dead_regs.contains(succ.datum.RegNo())) {
              continue;
            }
            auto found_it = std::find_if(
                dst_pn.reg_notes.begin(), dst_pn.reg_notes.end(),
                [&](const RtlRegNote& existing) { return same_reg_note(existing, succ); });
            if (found_it != dst_pn.reg_notes.end()) {
              insert_pos = found_it;
              break;
            }
          }
          dst_pn.reg_notes.insert(insert_pos, wanted);
          block_notes_changed = true;
        }
        if (block_notes_changed) {
          blk.instructions[i] = format_cfg_insn(dst_pn);
        }
      }
      if (block_notes_changed) {
        blk.SyncRtlInsnsFromInstructions();
        for (size_t i = 0; i < blk.rtl_insns.size() && i < all_parsed_blocks[b].size(); ++i) {
          if (all_parsed_blocks[b][i].has_explicit_call_fusage &&
              !blk.rtl_insns[i].has_explicit_call_fusage) {
            blk.rtl_insns[i].has_explicit_call_fusage = true;
            blk.rtl_insns[i].call_fusage = all_parsed_blocks[b][i].call_fusage;
          }
        }
      }
    }
  }

  // `global.c:720-722` (`global_conflicts` -> `mark_reg_death`) reads
  // `REGNO(XEXP(link, 0))` on every `REG_DEAD` note and segfaults if a
  // post-reload `REG_DEAD (mem ...)` / `REG_UNUSED (mem ...)` survives into
  // pre-reload `.08.lreg`. Strip any residual non-register liveness notes.
  for (size_t b = 0; b < out->rpo_blocks.size(); ++b) {
    RtlBasicBlock& blk = out->rpo_blocks[b];
    bool stripped_mem_note = false;
    for (size_t i = 0; i < all_parsed_blocks[b].size() && i < blk.instructions.size(); ++i) {
      RtlPatternAndNotes& dst_pn = all_parsed_blocks[b][i];
      const size_t before_sz = dst_pn.reg_notes.size();
      dst_pn.reg_notes.erase(std::remove_if(dst_pn.reg_notes.begin(), dst_pn.reg_notes.end(),
                                            [](const RtlRegNote& note) {
                                              return (note.kind == RtlMachineMode::kRegDead ||
                                                      note.kind == RtlMachineMode::kRegUnused) &&
                                                     note.datum.op == RtlOp::kMem;
                                            }),
                             dst_pn.reg_notes.end());
      if (dst_pn.reg_notes.size() != before_sz) {
        blk.instructions[i] = format_cfg_insn(dst_pn);
        stripped_mem_note = true;
      }
    }
    if (stripped_mem_note) {
      blk.SyncRtlInsnsFromInstructions();
      for (size_t i = 0; i < blk.rtl_insns.size() && i < all_parsed_blocks[b].size(); ++i) {
        if (all_parsed_blocks[b][i].has_explicit_call_fusage &&
            !blk.rtl_insns[i].has_explicit_call_fusage) {
          blk.rtl_insns[i].has_explicit_call_fusage = true;
          blk.rtl_insns[i].call_fusage = all_parsed_blocks[b][i].call_fusage;
        }
      }
    }
  }

  out->sideband.basic_block_live_at_start =
      std::move(liveness_cfg.sideband.basic_block_live_at_start);
  out->sideband.reg_n_refs = std::move(liveness_cfg.sideband.reg_n_refs);
  RestoreDeletedNoConflictRetvalRefCounts(out, profile);
  out->sideband.reg_n_sets = std::move(liveness_cfg.sideband.reg_n_sets);
  out->sideband.reg_n_deaths = std::move(liveness_cfg.sideband.reg_n_deaths);
  out->sideband.reg_live_length = std::move(liveness_cfg.sideband.reg_live_length);
  out->sideband.reg_n_calls_crossed = std::move(liveness_cfg.sideband.reg_n_calls_crossed);
  out->sideband.max_regno = std::max(input_max_regno, liveness_cfg.sideband.max_regno);
  std::vector<int> unalloc_reg_entries;
  for (const auto& [reg_p, hr] : out->sideband.reg_renumber) {
    out->sideband.max_regno = std::max(out->sideband.max_regno, reg_p + 1);
    if (hr < 0) {
      unalloc_reg_entries.push_back(reg_p);
    }
  }
  for (int reg_p : unalloc_reg_entries) {
    out->sideband.reg_renumber.erase(reg_p);
  }
  for (int phantom_p : phantom_pseudos) {
    out->sideband.reg_renumber.erase(phantom_p);
    out->sideband.reg_n_sets.erase(phantom_p);
    out->sideband.reg_n_calls_crossed.erase(phantom_p);
    out->sideband.reg_n_refs[phantom_p] = 2;
    out->sideband.reg_n_deaths[phantom_p] = 0;
    // `global.c:388` skips `reg_live_length[i] == -1`, leaving the phantom
    // unallocated through `global_alloc()` so `reload1.c:658` assigns its
    // 8-byte stack slot before `spill_hard_reg()` spills live pseudos.
    out->sideband.reg_live_length[phantom_p] = -1;
    out->sideband.max_regno = std::max(out->sideband.max_regno, phantom_p + 1);
  }
  {
    bool any_pseudo_live_len = false;
    for (const auto& [r, len] : out->sideband.reg_live_length) {
      if (r >= kFirstPseudoRegister && len != 0) {
        any_pseudo_live_len = true;
        break;
      }
    }
    if (!any_pseudo_live_len) {
      out->sideband.reg_live_length.try_emplace(kFirstPseudoRegister, -1);
      out->sideband.basic_block_live_at_start.try_emplace(0);
    }
  }

  if (restored_any_fp && !out->sideband.basic_block_live_at_start.empty()) {
    out->sideband.basic_block_live_at_start[0].insert(kFramePointerRegnum);
  }
}

// Mirrors `local-alloc.c:424, 1399-1401, 1544-1565, 2158-2182` (`block_alloc` /
// `find_free_reg`) + `reload1.c:3509-3531` (`spill_hard_reg`): when `reload`
// spills a hard reg `r_orig` that `local_alloc` had assigned into
// `scratch_list`, `spill_hard_reg` resets `scratch_list[i]` to `(scratch:M)`
// and `reload_as_needed` refills it with a higher-ranked spill reg `c_hr`.
// Return `r_orig` when `local_alloc` must have originally assigned `r_orig`
// (`prev_hr < r_orig < c_hr`, and `< next_kept_hr` when a later kept clobber
// exists) before `spill_hard_reg` evicted it.
int FindSpilledLocalAllocGprScratchHr(const std::vector<RtlPatternAndNotes>& blk_insns,
                                      size_t insn_idx, size_t clob_idx, int c_hr,
                                      const absl::flat_hash_set<int>& proven_spill_regs,
                                      const absl::btree_set<int>& occupied_hrs,
                                      const absl::btree_set<int>& non_clobber_explicit_hrs,
                                      const absl::flat_hash_map<int, int>& reg_renumber,
                                      const MipsReloadFrameLayout& layout,
                                      const absl::btree_set<int>& already_claimed_clobbers) {
  const RtlExpr& pat = blk_insns[insn_idx].pattern;
  if (c_hr < 2 || c_hr > 25 || pat.op != RtlOp::kParallel || pat.children.size() < 3) {
    return -1;
  }
  int prev_hr = 1;
  int next_kept_hr = -1;
  for (size_t k = 1; k < pat.children.size(); ++k) {
    const RtlExpr& elem = pat.children[k];
    if (elem.op != RtlOp::kClobber || elem.children.size() != 1 || !elem.children[0].IsHardReg()) {
      continue;
    }
    const int hr = elem.children[0].RegNo();
    if (hr < 2 || hr > 25) {
      continue;
    }
    if (k < clob_idx) {
      prev_hr = std::max(prev_hr, hr);
    } else if (k > clob_idx && !proven_spill_regs.contains(hr)) {
      next_kept_hr = hr;
      break;
    }
  }
  const int hi_lim = (next_kept_hr >= 0) ? std::min(c_hr, next_kept_hr) : c_hr;
  if (prev_hr + 1 >= hi_lim) {
    return -1;
  }
  auto expr_reads_hr = [&](const auto& self, const RtlExpr& e, int h) -> bool {
    if (e.op == RtlOp::kClobber) {
      return false;
    }
    if (e.op == RtlOp::kSet && e.children.size() == 2) {
      return (e.children[0].op == RtlOp::kMem && !e.children[0].children.empty() &&
              self(self, e.children[0].children[0], h)) ||
             self(self, e.children[1], h);
    }
    if (e.op == RtlOp::kReg && !e.IsArgPointerReg()) {
      const int eff = EffectiveHardReg(e.RegNo(), reg_renumber);
      return eff >= 0 && h >= eff &&
             h < eff + std::max(1, MipsHardRegNregs(eff, e.mode, layout.gp64, layout.fp64));
    }
    return std::any_of(e.children.begin(), e.children.end(),
                       [&](const RtlExpr& ch) { return self(self, ch, h); });
  };
  auto is_gpr_busy_at_insn = [&](int h) -> bool {
    if (already_claimed_clobbers.contains(h) || occupied_hrs.contains(h) ||
        expr_reads_hr(expr_reads_hr, pat, h) ||
        InsnWritesOrClobbersRegOrEffHr(pat, reg_renumber, layout.gp64, layout.fp64, h, h)) {
      return true;
    }
    for (size_t j = insn_idx + 1; j < blk_insns.size(); ++j) {
      if (IsCallPattern(blk_insns[j].pattern)) {
        return std::any_of(blk_insns[j].call_fusage.begin(), blk_insns[j].call_fusage.end(),
                           [h](const RtlExpr& fu) { return fu.ContainsReg(h); });
      }
      if (expr_reads_hr(expr_reads_hr, blk_insns[j].pattern, h)) {
        return true;
      }
      if (InsnWritesOrClobbersRegOrEffHr(blk_insns[j].pattern, reg_renumber, layout.gp64,
                                         layout.fp64, h, h)) {
        break;
      }
    }
    return false;
  };
  for (int h = prev_hr + 1; h < hi_lim; ++h) {
    if (!((h >= 2 && h <= 15) || h == 24 || h == 25) || is_gpr_busy_at_insn(h)) {
      continue;
    }
    return (proven_spill_regs.contains(h) && !non_clobber_explicit_hrs.contains(h)) ? h : -1;
  }
  return -1;
}

// Mirrors `local-alloc.c:2104-2181` (`find_free_reg`) vs `reload1.c:3628-3711`
// (`order_regs_for_reload`): `local_alloc` allocates scratches to the lowest
// locally-free hard reg in `0..FIRST_PSEUDO_REGISTER-1`, never skipping one
// solely because it is occupied outside `(b, i)`. Only `reload` skips `h < c_hr`.
bool HasLocallyFreeOccupiedLowerHardReg(size_t b, size_t i, int c_hr, RtlMachineMode c_mode,
                                        const RtlExpr& pat,
                                        const absl::flat_hash_map<int, PseudoUseSummary>& summaries,
                                        const absl::flat_hash_map<int, int>& reg_renumber,
                                        const absl::btree_map<int, RtlMachineMode>& pseudo_modes,
                                        const absl::btree_set<int>& occupied_hrs,
                                        const absl::btree_set<int>& non_clobber_explicit_hrs,
                                        const absl::flat_hash_set<int>* proven_spill_regs,
                                        const MipsReloadFrameLayout& layout) {
  const bool c_is_fpr = (c_hr >= 32 && c_hr < 64);
  const int c_nw = std::max(1, MipsHardRegNregs(c_hr, c_mode, layout.gp64, layout.fp64));
  const int step = ((c_is_fpr && !layout.fp64) || c_nw >= 2) ? 2 : 1;
  HardRegSet pat_hard_regs;
  pat.Visit([&](const RtlExpr& n) {
    if (!n.IsHardReg() || n.IsArgPointerReg()) return;
    const int r = n.RegNo();
    if (r < 0 || r >= 64) return;
    const int nw = std::max(1, MipsHardRegNregs(r, n.mode, layout.gp64, layout.fp64));
    for (int w = 0; w < nw && r + w < 64; ++w) {
      pat_hard_regs.SetBit(r + w);
    }
  });
  for (int h = c_is_fpr ? 32 : 2; h + c_nw <= c_hr; h += step) {
    if (!c_is_fpr && h >= 26 && h <= 31) continue;
    bool ok = true;
    for (int w = 0; w < c_nw && ok; ++w) {
      const int hw = h + w;
      if (!occupied_hrs.contains(hw) || non_clobber_explicit_hrs.contains(hw) ||
          (proven_spill_regs && proven_spill_regs->contains(hw)) || pat_hard_regs.TestBit(hw)) {
        ok = false;
        break;
      }
      bool has_owner = false;
      for (const auto& [q, qhr] : reg_renumber) {
        if (q < kFirstPseudoRegister || qhr < 0 || qhr > hw) continue;
        const auto mit = pseudo_modes.find(q);
        const int qnw = std::max(
            1, MipsHardRegNregs(qhr, mit != pseudo_modes.end() ? mit->second : RtlMachineMode::kSI,
                                layout.gp64, layout.fp64));
        if (hw >= qhr + qnw) continue;
        has_owner = true;
        const auto sit = summaries.find(q);
        if (sit != summaries.end() && (sit->second.multi_block ||
                                       (sit->second.only_block == b && sit->second.first_idx <= i &&
                                        i <= sit->second.last_idx))) {
          ok = false;
          break;
        }
      }
      if (!has_owner) ok = false;
    }
    if (ok) return true;
  }
  return false;
}

// Mirrors `reload1.c:6257-6261`: when `>= 2` clobbers were restored with
// forward-ordered `REG_UNUSED` notes, lift the hard-reg `SET` destination's
// local `def -> ... -> REG_DEAD` range back to a pseudo.
void LiftMultiScratchParallelHardRegDest(size_t i, const std::vector<int>& restored_unused_note_pos,
                                         const MipsReloadFrameLayout& layout,
                                         int* max_existing_regno,
                                         std::vector<RtlPatternAndNotes>* blk_insns,
                                         RtlControlFlowGraph* out) {
  RtlExpr& pat = (*blk_insns)[i].pattern;
  if (max_existing_regno == nullptr || restored_unused_note_pos.size() < 2 ||
      pat.children.empty() || pat.children[0].op != RtlOp::kSet ||
      pat.children[0].children.size() != 2 || !pat.children[0].children[0].IsHardReg() ||
      pat.children[0].children[0].flags.integrated || pat.children[0].children[0].RegNo() >= 64 ||
      std::adjacent_find(restored_unused_note_pos.begin(), restored_unused_note_pos.end(),
                         std::greater_equal<int>()) != restored_unused_note_pos.end()) {
    return;
  }
  const int hr = pat.children[0].children[0].RegNo();
  const RtlMachineMode dst_mode = pat.children[0].children[0].mode;
  const int nw = std::max(1, MipsHardRegNregs(hr, dst_mode, layout.gp64, layout.fp64));
  size_t dead_j = blk_insns->size();
  for (size_t j = i + 1; j < blk_insns->size(); ++j) {
    const RtlPatternAndNotes& u = (*blk_insns)[j];
    if (IsCallPattern(u.pattern) || IsControlFlowBoundaryPattern(u.pattern)) break;
    bool bad_mode = false, reads_hr = false, writes_hr = false;
    u.pattern.Visit([&](const RtlExpr& n) {
      if (!n.IsHardReg()) return;
      const int nhr = n.RegNo(),
                nnw = std::max(1, MipsHardRegNregs(nhr, n.mode, layout.gp64, layout.fp64));
      if (std::max(hr, nhr) < std::min(hr + nw, nhr + nnw)) {
        bad_mode |= (nhr != hr || n.mode != dst_mode);
        reads_hr |= !bad_mode;
      }
    });
    if (bad_mode) break;
    const bool has_dead =
        std::any_of(u.reg_notes.begin(), u.reg_notes.end(), [&](const RtlRegNote& n) {
          return n.kind == RtlMachineMode::kRegDead && n.datum.IsHardReg() &&
                 n.datum.RegNo() == hr && n.datum.mode == dst_mode;
        });
    for (int w = 0; w < nw && !writes_hr; ++w) {
      writes_hr = InsnWritesOrClobbersRegOrEffHr(u.pattern, out->sideband.reg_renumber, layout.gp64,
                                                 layout.fp64, hr, hr + w);
    }
    if (has_dead && reads_hr && !writes_hr) {
      dead_j = j;
      break;
    }
    if (writes_hr) break;
  }
  if (dead_j >= blk_insns->size()) return;
  const int p_new = ++(*max_existing_regno);
  const RtlExpr p_expr = RtlExpr::MakeReg(dst_mode, p_new);
  pat.children[0].children[0] = p_expr;
  for (size_t j = i + 1; j <= dead_j; ++j) {
    ReplaceRegInExpr(&(*blk_insns)[j].pattern, hr, dst_mode, p_expr);
    for (RtlRegNote& n : (*blk_insns)[j].reg_notes) {
      if (n.kind == RtlMachineMode::kRegDead && n.datum.IsHardReg() && n.datum.RegNo() == hr &&
          n.datum.mode == dst_mode) {
        n.datum = p_expr;
      }
    }
  }
  out->sideband.reg_renumber[p_new] = hr;
  out->sideband.max_regno = std::max(out->sideband.max_regno, p_new + 1);
}

void RestoreParallelScratchClobbers(int opt_level, absl::flat_hash_set<int>* proven_spill_regs,
                                    const MipsReloadFrameLayout& layout, int* max_existing_regno,
                                    SpillReversalOutcome* spill_outcome,
                                    std::vector<std::vector<RtlPatternAndNotes>>* all_blocks,
                                    RtlControlFlowGraph* out,
                                    absl::flat_hash_set<int>* reversed_reload_regs,
                                    absl::flat_hash_set<int>* folded_scratch_pseudos,
                                    absl::flat_hash_set<int>* target_note_pseudos) {
  const auto post_cleanup_summaries = BuildPseudoUseSummaries(*all_blocks);
  bool non_clobber_md_used[3] = {false, false, false};
  absl::btree_set<int> non_clobber_explicit_hrs;
  absl::btree_map<int, RtlMachineMode> pseudo_modes;
  auto mark_non_clobber_regs = [&](const auto& self, const RtlExpr& expr) -> void {
    if (expr.op == RtlOp::kClobber) {
      return;
    }
    if (expr.op == RtlOp::kReg && !expr.IsArgPointerReg()) {
      if (expr.IsPseudoReg()) {
        const int p = expr.RegNo();
        auto mit = pseudo_modes.find(p);
        if (mit == pseudo_modes.end() ||
            MipsModeByteSize(expr.mode) > MipsModeByteSize(mit->second)) {
          pseudo_modes[p] = expr.mode;
        }
      } else {
        const int hr = expr.RegNo();
        const int nw = std::max(1, MipsHardRegNregs(hr, expr.mode, layout.gp64, layout.fp64));
        for (int w = 0; w < nw && hr + w < kFirstPseudoRegister; ++w) {
          non_clobber_explicit_hrs.insert(hr + w);
        }
      }
      const int hr = EffectiveHardReg(expr.RegNo(), out->sideband.reg_renumber);
      if (hr >= 0) {
        const int nw = std::max(1, MipsHardRegNregs(hr, expr.mode, layout.gp64, layout.fp64));
        for (int h = std::max(64, hr); h <= std::min(66, hr + nw - 1); ++h) {
          non_clobber_md_used[h - 64] = true;
        }
      }
      return;
    }
    for (const RtlExpr& ch : expr.children) {
      self(self, ch);
    }
  };
  for (const auto& blk_insns : *all_blocks) {
    for (const RtlPatternAndNotes& insn : blk_insns) {
      mark_non_clobber_regs(mark_non_clobber_regs, insn.pattern);
      for (const RtlExpr& fu : insn.call_fusage) {
        mark_non_clobber_regs(mark_non_clobber_regs, fu);
      }
    }
  }
  absl::btree_set<int> occupied_hrs;
  absl::btree_set<int> direct_occupied_hrs;
  absl::btree_set<int> hrs_with_reconstructed_spill;
  absl::btree_map<int, int> occupied_multiword_base;
  for (const auto& [p, hr] : out->sideband.reg_renumber) {
    if (p < kFirstPseudoRegister || hr < 0 || hr >= kFirstPseudoRegister) {
      continue;
    }
    const auto mit = pseudo_modes.find(p);
    const RtlMachineMode pm = (mit != pseudo_modes.end()) ? mit->second : RtlMachineMode::kSI;
    const int nw = std::max(1, MipsHardRegNregs(hr, pm, layout.gp64, layout.fp64));
    direct_occupied_hrs.insert(hr);
    if (spill_outcome != nullptr && spill_outcome->reconstructed_pseudos.contains(p)) {
      hrs_with_reconstructed_spill.insert(hr);
    }
    for (int w = 0; w < nw && hr + w < kFirstPseudoRegister; ++w) {
      occupied_hrs.insert(hr + w);
      if (w > 0 && !occupied_multiword_base.contains(hr + w)) {
        occupied_multiword_base[hr + w] = hr;
      }
    }
  }
  auto is_call_used_hr = [](int hr) {
    return (hr >= 2 && hr <= 15) || hr == 24 || hr == 25 || (hr >= 32 && hr <= 51);
  };
  // Mirrors `reload1.c:3690-3711` (`order_regs_for_reload`): `uses == 0 &&
  // call_used` (rank 0) precedes `uses == 0 && !call_used` (rank 1), which
  // precedes `uses > 0` (rank 2). Compute the worst (highest) rank among
  // `proven_spill_regs` in each register bank (`GPR 2..25`, `FPR 32..63`).
  auto order_rank = [&](int hr) -> std::pair<int, int> {
    if (occupied_hrs.contains(hr)) {
      return {2, hr};
    }
    return {is_call_used_hr(hr) ? 0 : 1, hr};
  };
  std::pair<int, int> worst_gpr_spill_rank = {-1, -1};
  std::pair<int, int> worst_fpr_spill_rank = {-1, -1};
  if (proven_spill_regs != nullptr) {
    for (int sr : *proven_spill_regs) {
      if (sr >= 2 && sr <= 25) {
        worst_gpr_spill_rank = std::max(worst_gpr_spill_rank, order_rank(sr));
      } else if (sr >= 32 && sr < 64) {
        worst_fpr_spill_rank = std::max(worst_fpr_spill_rank, order_rank(sr));
      }
    }
  }

  for (size_t b = 0; b < all_blocks->size(); ++b) {
    auto& blk_insns = (*all_blocks)[b];
    for (size_t i = 0; i < blk_insns.size(); ++i) {
      RtlPatternAndNotes& insn = blk_insns[i];
      RtlExpr& pat = insn.pattern;
      // Delegate to the single cited `config/mips/mips.md` `match_scratch` table
      // (`mips_reg_alloc_common::IsMipsMatchScratchParallel`, covering `mul*`,
      // `madd*`, `div*`/`mod*`, `ffssi2`/`ffsdi2`, `fix_trunc*`, and
      // `movstrsi_internal*` while excluding `asm_operands`, `call`, and
      // non-scratch `match_operand` clobbers).
      if (!IsMipsMatchScratchParallel(pat)) {
        // Mirrors `reload1.c:6257-6262` (`emit_reload_insns`): for a non-
        // `match_scratch` `PARALLEL` `(clobber (reg:M p))` (e.g., `mips.md`
        // `adddi3`/`subdi3` `SImode` temp) whose pseudo `p` was spilled and
        // carried `REG_UNUSED`, `reload` substituted a spill hard register
        // directly into both the `CLOBBER` and its `REG_UNUSED` note without
        // emitting an output store. Lift it back to a pseudo so `c_hr` is not
        // treated as `regs_explicitly_used` on replay.
        if (opt_level > 0 && pat.op == RtlOp::kParallel && !IsCallPattern(pat) &&
            proven_spill_regs != nullptr && spill_outcome != nullptr) {
          for (size_t k = 1; k < pat.children.size(); ++k) {
            RtlExpr& elem = pat.children[k];
            if (elem.op != RtlOp::kClobber || elem.children.size() != 1 ||
                !elem.children[0].IsHardReg()) {
              continue;
            }
            const int c_hr = elem.children[0].RegNo();
            const RtlMachineMode c_mode = elem.children[0].mode;
            if ((c_hr < 2 || c_hr > 25) && (c_hr < 32 || c_hr >= 64)) {
              continue;
            }
            const int c_nw = std::max(1, MipsHardRegNregs(c_hr, c_mode, layout.gp64, layout.fp64));
            bool all_proven_spill = true;
            bool all_occupied = true;
            for (int w = 0; w < c_nw; ++w) {
              const int h = c_hr + w;
              if (!proven_spill_regs->contains(h) || non_clobber_explicit_hrs.contains(h)) {
                all_proven_spill = false;
                break;
              }
              if (!occupied_hrs.contains(h)) {
                all_occupied = false;
              }
            }
            if (!all_proven_spill) {
              continue;
            }
            bool has_reg_unused = false;
            for (const RtlRegNote& note : insn.reg_notes) {
              if (note.kind == RtlMachineMode::kRegUnused && note.datum.IsHardReg() &&
                  note.datum.RegNo() == c_hr && note.datum.mode == c_mode) {
                has_reg_unused = true;
                break;
              }
            }
            if (!has_reg_unused) {
              continue;
            }
            int lifted_p = -1;
            const bool upper_word_with_paid_base =
                (all_occupied && c_nw == 1 && !direct_occupied_hrs.contains(c_hr) &&
                 occupied_multiword_base.contains(c_hr) &&
                 hrs_with_reconstructed_spill.contains(occupied_multiword_base.at(c_hr)));
            bool has_free_non_spill_in_bank = false;
            if (!all_occupied || upper_word_with_paid_base) {
              const int bank_lo = (c_hr >= 32) ? 32 : 2;
              const int bank_hi = (c_hr >= 32) ? 63 : 25;
              const int bank_step = (c_hr >= 32 && !layout.fp64) ? 2 : 1;
              for (int h = bank_lo; h <= bank_hi; h += bank_step) {
                if (h == c_hr || occupied_hrs.contains(h) || proven_spill_regs->contains(h) ||
                    non_clobber_explicit_hrs.contains(h)) {
                  continue;
                }
                has_free_non_spill_in_bank = true;
                break;
              }
            }
            if (!spill_outcome->phantom_pseudos.empty() &&
                spill_outcome->trailing_phantom_count > 0 &&
                (!all_occupied || upper_word_with_paid_base) && !has_free_non_spill_in_bank) {
              // Mirrors `reload1.c:657-658, 3445-3535` (`reload` /
              // `spill_hard_reg`): a non-`match_scratch` `PARALLEL` clobber
              // pseudo (`adddi3`/`subdi3`) initially allocated to `c_hr` and
              // evicted by `spill_hard_reg(c_hr)` receives a *trailing*
              // `alter_reg` spill slot after pre-reload unallocated pseudos;
              // keep `reg_renumber[lifted_p] = c_hr` so `reload` re-evicts it
              // into that trailing slot and `global_alloc` assigns `c_hr`.
              lifted_p = spill_outcome->phantom_pseudos.back();
              spill_outcome->phantom_pseudos.pop_back();
              --spill_outcome->trailing_phantom_count;
              out->sideband.reg_renumber[lifted_p] = c_hr;
              direct_occupied_hrs.insert(c_hr);
              for (int w = 0; w < c_nw && c_hr + w < kFirstPseudoRegister; ++w) {
                occupied_hrs.insert(c_hr + w);
              }
            } else if (all_occupied && max_existing_regno != nullptr) {
              // Mirrors `reload1.c:2362-2367, 3499`: when `c_hr` is already
              // occupied by another evicted pseudo (e.g., a Zone-3 `DImode`
              // spill on `(base_hr, c_hr)`), reuse `base_hr`'s existing
              // `spill_stack_slot[base_hr]` (0 extra stack bytes) rather than
              // allocating a separate `spill_stack_slot[c_hr]` or stealing an
              // unrelated Zone-1 `alter_reg(i, -1)` phantom slot.
              lifted_p = ++(*max_existing_regno);
              int share_hr = c_hr;
              if (c_nw == 1 && !direct_occupied_hrs.contains(c_hr)) {
                if (const auto bit = occupied_multiword_base.find(c_hr);
                    bit != occupied_multiword_base.end() &&
                    proven_spill_regs->contains(bit->second)) {
                  share_hr = bit->second;
                }
              }
              out->sideband.reg_renumber[lifted_p] = share_hr;
              out->sideband.max_regno = std::max(out->sideband.max_regno, lifted_p + 1);
            } else if (!spill_outcome->phantom_pseudos.empty()) {
              lifted_p = spill_outcome->phantom_pseudos.front();
              spill_outcome->phantom_pseudos.erase(spill_outcome->phantom_pseudos.begin());
              spill_outcome->trailing_phantom_count = std::min(
                  spill_outcome->trailing_phantom_count, spill_outcome->phantom_pseudos.size());
              if (!all_occupied && !has_free_non_spill_in_bank) {
                // Mirrors `reload1.c:2362-2376, 3493-3500`: when the bank has no
                // free non-spill register, a spilled single-insn `PARALLEL`
                // clobber pseudo was allocated to `c_hr` and evicted into an
                // interior narrow slot ahead of a wider occupant on `c_hr`.
                out->sideband.reg_renumber[lifted_p] = c_hr;
              } else {
                out->sideband.reg_renumber.erase(lifted_p);
              }
            } else {
              continue;
            }
            const RtlExpr p_expr = RtlExpr::MakeReg(c_mode, lifted_p);
            elem.children[0] = p_expr;
            for (RtlRegNote& note : insn.reg_notes) {
              if (note.kind == RtlMachineMode::kRegUnused && note.datum.IsHardReg() &&
                  note.datum.RegNo() == c_hr && note.datum.mode == c_mode) {
                note.datum = p_expr;
              }
            }
            for (int w = 0; w < c_nw && c_hr + w < 64; ++w) {
              reversed_reload_regs->insert(c_hr + w);
            }
            if (target_note_pseudos != nullptr) {
              target_note_pseudos->insert(lifted_p);
            }
          }
        }
        continue;
      }
      std::vector<int> restored_unused_note_pos;
      absl::btree_set<int> restored_local_scratch_hrs;
      std::array<bool, 2> parallel_has_proven_spill_clobber = {false, false};
      if (opt_level > 0 && proven_spill_regs != nullptr) {
        for (size_t k = 1; k < pat.children.size(); ++k) {
          const RtlExpr& ce = pat.children[k];
          if (ce.op == RtlOp::kClobber && ce.children.size() == 1 &&
              ce.children[0].op == RtlOp::kReg && !ce.children[0].IsArgPointerReg()) {
            const int chr = EffectiveHardReg(ce.children[0].RegNo(), out->sideband.reg_renumber);
            if (chr < 0 || chr >= 64) continue;
            const int bank = (chr >= 32) ? 1 : 0;
            const int bank_end = (bank == 1) ? 64 : 32;
            const int nw =
                std::max(1, MipsHardRegNregs(chr, ce.children[0].mode, layout.gp64, layout.fp64));
            bool all_ok = true;
            for (int w = 0; w < nw; ++w) {
              const int hw = chr + w;
              if (hw >= bank_end || !proven_spill_regs->contains(hw) || occupied_hrs.contains(hw) ||
                  non_clobber_explicit_hrs.contains(hw)) {
                all_ok = false;
                break;
              }
            }
            if (all_ok) {
              parallel_has_proven_spill_clobber[bank] = true;
            }
          }
        }
      }
      for (size_t k = 1; k < pat.children.size(); ++k) {
        RtlExpr& elem = pat.children[k];
        if (elem.op != RtlOp::kClobber || elem.children.size() != 1 ||
            elem.children[0].op != RtlOp::kReg || elem.children[0].IsArgPointerReg()) {
          continue;
        }
        const int c_reg = elem.children[0].RegNo();
        const int c_hr = EffectiveHardReg(c_reg, out->sideband.reg_renumber);
        if (opt_level > 0) {
          // Mirrors `reload1.c:486, 3509-3531, 3690-3711, 6257`: at `-O1+`,
          // `local_alloc` allocates unspilled `match_scratch` clobbers into
          // `scratch_list`, while `reload` refills spilled or unallocated
          // `SCRATCH` operands from `potential_reload_regs`. A clobber hard reg
          // `c_hr < 64` is proven to have been allocated by `reload` if every
          // subreg is in `proven_spill_regs` OR is unoccupied, not explicitly
          // used outside clobbers, and strictly precedes a same-bank proven
          // spill reg in `order_regs_for_reload`.
          if (c_hr < 0 || c_hr >= 64) {
            continue;
          }
          // Per `reload1.c:6257-6261` (`emit_reload_insns`), whenever `reload`
          // allocates a `SCRATCH` operand on an insn carrying `flow`
          // `REG_UNUSED (scratch:...)` notes, it rewrites that note's datum to
          // `reload_reg_rtx`. A clobber without a matching `REG_UNUSED (reg)`
          // note on such an insn was allocated by `local_alloc`, not `reload`.
          bool has_scratch_unused_note = false;
          bool has_reg_unused_for_c = false;
          for (const RtlRegNote& note : insn.reg_notes) {
            if (note.kind != RtlMachineMode::kRegUnused) {
              continue;
            }
            if (note.datum.op == RtlOp::kScratch) {
              has_scratch_unused_note = true;
            } else if (note.datum.op == RtlOp::kReg && !note.datum.IsArgPointerReg() &&
                       note.datum.RegNo() == c_reg) {
              has_reg_unused_for_c = true;
            }
          }
          if (has_scratch_unused_note && !has_reg_unused_for_c) {
            continue;
          }
          bool has_spilled_pseudo_in_bank = false;
          const bool c_is_fpr = (c_hr >= 32 && c_hr < 64);
          auto is_allocated_pseudo = [&](int sp) {
            const auto rit = out->sideband.reg_renumber.find(sp);
            return rit != out->sideband.reg_renumber.end() && rit->second >= 0;
          };
          for (const auto& [sp, sm] : pseudo_modes) {
            if (is_allocated_pseudo(sp)) {
              continue;
            }
            if (IsFloatingPointMode(sm) == c_is_fpr) {
              has_spilled_pseudo_in_bank = true;
              break;
            }
          }
          if (!has_spilled_pseudo_in_bank && spill_outcome != nullptr) {
            for (int sp : spill_outcome->reconstructed_pseudos) {
              if (is_allocated_pseudo(sp)) {
                continue;
              }
              const auto mit = pseudo_modes.find(sp);
              const RtlMachineMode sm =
                  (mit != pseudo_modes.end()) ? mit->second : RtlMachineMode::kSI;
              if (IsFloatingPointMode(sm) == c_is_fpr) {
                has_spilled_pseudo_in_bank = true;
                break;
              }
            }
          }
          const int c_nw =
              std::max(1, MipsHardRegNregs(c_hr, elem.children[0].mode, layout.gp64, layout.fp64));
          bool all_proven_spill = true;
          bool all_proven_spill_non_tier0 = true;
          bool all_unoccupied_non_explicit = true;
          bool all_precede_proven_spill = (proven_spill_regs != nullptr);
          bool all_precede_proven_spill_tier = (proven_spill_regs != nullptr);
          for (int w = 0; w < c_nw; ++w) {
            const int h = c_hr + w;
            if (occupied_hrs.contains(h) || non_clobber_explicit_hrs.contains(h)) {
              all_unoccupied_non_explicit = false;
            }
            if (proven_spill_regs == nullptr || !proven_spill_regs->contains(h)) {
              all_proven_spill = false;
              all_proven_spill_non_tier0 = false;
            } else if (order_rank(h).first == 0) {
              all_proven_spill_non_tier0 = false;
            }
            const bool h_is_gpr = (h >= 2 && h <= 25);
            const bool h_is_fpr = (h >= 32 && h < 64);
            const std::pair<int, int>& worst_rank =
                h_is_gpr ? worst_gpr_spill_rank : worst_fpr_spill_rank;
            if ((!h_is_gpr && !h_is_fpr) || worst_rank.first < 0 || occupied_hrs.contains(h) ||
                non_clobber_explicit_hrs.contains(h) || !(order_rank(h) < worst_rank)) {
              all_precede_proven_spill = false;
              all_precede_proven_spill_tier = false;
            } else if (!(order_rank(h).first < worst_rank.first)) {
              all_precede_proven_spill_tier = false;
            }
          }
          // Mirrors `reload1.c:3690-3711` (`order_regs_for_reload`) and
          // `local-alloc.c:2104-2181` (`find_free_reg`): a globally unused
          // clobber that skipped a locally-free globally-occupied lower reg
          // on a `match_scratch` `PARALLEL` carrying a proven spill clobber
          // (e.g., two-scratch `ffssi2`) must have been allocated by `reload`.
          const bool allow_reload_skipped_local =
              !has_spilled_pseudo_in_bank && all_unoccupied_non_explicit &&
              (all_proven_spill || parallel_has_proven_spill_clobber[c_is_fpr ? 1 : 0]) &&
              HasLocallyFreeOccupiedLowerHardReg(
                  b, i, c_hr, elem.children[0].mode, pat, post_cleanup_summaries,
                  out->sideband.reg_renumber, pseudo_modes, occupied_hrs, non_clobber_explicit_hrs,
                  proven_spill_regs, layout);
          const bool allow_precede =
              has_spilled_pseudo_in_bank ? all_precede_proven_spill : all_precede_proven_spill_tier;
          const bool allow_proven =
              has_spilled_pseudo_in_bank ? all_proven_spill : all_proven_spill_non_tier0;
          if (!allow_proven && !allow_precede && !allow_reload_skipped_local) {
            continue;
          }
          if ((allow_precede || allow_reload_skipped_local) && proven_spill_regs != nullptr) {
            for (int w = 0; w < c_nw; ++w) {
              proven_spill_regs->insert(c_hr + w);
            }
          }
        }
        if (c_hr >= 64 && c_hr <= 66) {
          const int c_nw =
              std::max(1, MipsHardRegNregs(c_hr, elem.children[0].mode, layout.gp64, layout.fp64));
          bool md_busy = false;
          for (int h = c_hr; h < c_hr + c_nw && h <= 66; ++h) {
            if (non_clobber_md_used[h - 64]) {
              md_busy = true;
              break;
            }
          }
          if (md_busy) {
            continue;
          }
        }
        if (c_reg >= kFirstPseudoRegister) {
          auto sum_it = post_cleanup_summaries.find(c_reg);
          if (sum_it == post_cleanup_summaries.end() || sum_it->second.use_count != 0) {
            continue;
          }
          folded_scratch_pseudos->insert(c_reg);
          out->sideband.reg_renumber.erase(c_reg);
        }
        if (c_hr >= 0 && c_hr < 64) {
          const int c_nw =
              std::max(1, MipsHardRegNregs(c_hr, elem.children[0].mode, layout.gp64, layout.fp64));
          for (int w = 0; w < c_nw && c_hr + w < 64; ++w) {
            reversed_reload_regs->insert(c_hr + w);
          }
        }
        const int orig_local_hr =
            (opt_level > 0 && proven_spill_regs != nullptr && spill_outcome != nullptr &&
             !spill_outcome->reconstructed_pseudos.empty() && c_hr >= 2 && c_hr <= 25 &&
             MipsHardRegNregs(c_hr, elem.children[0].mode, layout.gp64, layout.fp64) == 1)
                ? FindSpilledLocalAllocGprScratchHr(blk_insns, i, k, c_hr, *proven_spill_regs,
                                                    occupied_hrs, non_clobber_explicit_hrs,
                                                    out->sideband.reg_renumber, layout,
                                                    restored_local_scratch_hrs)
                : -1;
        const RtlExpr replacement_expr =
            (orig_local_hr >= 0) ? RtlExpr::MakeReg(elem.children[0].mode, orig_local_hr)
                                 : RtlExpr::MakeScratch(elem.children[0].mode);
        if (orig_local_hr >= 0 || (c_hr >= 2 && c_hr <= 25)) {
          restored_local_scratch_hrs.insert(orig_local_hr >= 0 ? orig_local_hr : c_hr);
        }
        if (opt_level > 0) {
          int note_pos = -1;
          for (size_t n_idx = 0; n_idx < insn.reg_notes.size(); ++n_idx) {
            RtlRegNote& note = insn.reg_notes[n_idx];
            if (note.kind == RtlMachineMode::kRegUnused && note.datum.op == RtlOp::kReg &&
                !note.datum.IsArgPointerReg() && note.datum.RegNo() == c_reg) {
              note.datum = replacement_expr;
              if (note_pos < 0) {
                note_pos = static_cast<int>(n_idx);
              }
            }
          }
          if (orig_local_hr < 0 && note_pos >= 0) {
            restored_unused_note_pos.push_back(note_pos);
          }
          RemoveDeadOrUnusedNotesForReg(&insn.reg_notes, c_reg);
        } else {
          RemoveDeadOrUnusedNotesForReg(&insn.reg_notes, c_reg);
        }
        elem = RtlExpr::MakeClobber(replacement_expr);
      }

      if (opt_level > 0) {
        LiftMultiScratchParallelHardRegDest(i, restored_unused_note_pos, layout, max_existing_regno,
                                            &blk_insns, out);
      }
    }
  }
}

// Mirrors `reload1.c:3445-3508` (`spill_hard_reg`) and `local-alloc.c:472-474`
// (`CLASS_LIKELY_SPILLED_P`): at `-O1+` (`global == 1`), `local_alloc` skips
// single-reg MD-class pseudos (`HI_REG = 64`, `LO_REG = 65`, `HILO_REG = 66`)
// with `def_count == 1`, `use_count <= 1`, and no memory-address use.
// `global_alloc` allocates a non-conflicting such pseudo to its preferred MD
// hard reg (`64`/`65`/`66`), and `reload` subsequently spills that MD hard reg
// (`spill_hard_reg`) when another insn in the same basic block needs it as a
// reload reg, reallocating the pseudo to a GPR via `retry_global_alloc`.
// Restore its pre-reload `reg_renumber` back to `64`/`65`/`66` so `kGlobalAlloc`
// and `kReload` both invert cleanly.
// Mirrors `reload1.c:486, 709, 1611-1677, 3445, 3651-3711`
// (`order_regs_for_reload` + `GR_REGS` `max_groups` before `max_needs` and
// `GR_REGS` before `MD_REGS` spill-reg selection) and `global.c:1203`
// (`retry_global_alloc`): if promoting single-MD pseudo `dst_p` from call-used
// GPR `cand_hr` back to `HI`/`LO` leaves `cand_hr` as the lowest unoccupied,
// non-explicitly-used call-used GPR while `dst_p` is read in a non-move GPR
// instruction (and `proven_spill_regs` does not already supply a lower GPR or
// `DI` spill pairs that `cand_hr` cannot start), `reload()` will pick `cand_hr`
// as a `GR_REGS` spill register into `forbidden_regs` before spilling
// `MD_REGS`, making `cand_hr` unreachable by `retry_global_alloc`.
bool WouldPromoteMdCandLoseGprToGrSpillReg(int dst_p, int cand_hr, bool gp64, bool fp64,
                                           const absl::flat_hash_set<int>& proven_spill_regs,
                                           const std::vector<RtlPatternAndNotes>& blk, size_t def_i,
                                           size_t use_i, const absl::btree_set<int>& explicit_gprs,
                                           const absl::btree_map<int, RtlMachineMode>& pseudo_modes,
                                           const absl::flat_hash_map<int, int>& reg_renumber) {
  auto is_call_used_gpr = [](int r) { return (r >= 2 && r <= 15) || r == 24 || r == 25; };
  if (!is_call_used_gpr(cand_hr) || explicit_gprs.contains(cand_hr)) {
    return false;
  }
  bool read_in_non_move_insn = false;
  for (size_t k = def_i + 1; k <= use_i && k < blk.size(); ++k) {
    const RtlExpr& pat = blk[k].pattern;
    if (pat.op == RtlOp::kUse || !pat.ContainsReg(dst_p)) {
      continue;
    }
    const bool is_plain_reg_move = pat.IsSet() && pat.children.size() == 2 &&
                                   pat.children[0].IsReg() && pat.children[1].IsReg();
    if (!is_plain_reg_move) {
      read_in_non_move_insn = true;
      break;
    }
  }
  if (!read_in_non_move_insn) {
    return false;
  }
  std::array<bool, 32> occupied_gprs{};
  for (const auto& [q, q_mode] : pseudo_modes) {
    if (q == dst_p) {
      continue;
    }
    const auto q_it = reg_renumber.find(q);
    if (q_it == reg_renumber.end() || q_it->second < 0 || q_it->second >= 32) {
      continue;
    }
    const int q_hr = q_it->second;
    const int q_nw = std::max(1, MipsHardRegNregs(q_hr, q_mode, gp64, fp64));
    for (int w = 0; w < q_nw && q_hr + w < 32; ++w) {
      occupied_gprs[q_hr + w] = true;
    }
  }
  if (occupied_gprs[cand_hr]) {
    return false;
  }
  if (!proven_spill_regs.empty()) {
    bool has_proven_gpr_spill = false;
    bool all_proven_gprs_in_di_pairs = !gp64;
    int min_proven_gpr = 32;
    for (int hr : proven_spill_regs) {
      if (hr >= 2 && hr < 32) {
        has_proven_gpr_spill = true;
        min_proven_gpr = std::min(min_proven_gpr, hr);
        if (all_proven_gprs_in_di_pairs) {
          const int partner = (hr % 2 == 0) ? (hr + 1) : (hr - 1);
          if (!proven_spill_regs.contains(partner)) {
            all_proven_gprs_in_di_pairs = false;
          }
        }
      }
    }
    if (has_proven_gpr_spill) {
      if (min_proven_gpr < cand_hr) {
        return false;
      }
      const bool cand_can_start_free_di_pair =
          !gp64 && (cand_hr % 2 == 0) && is_call_used_gpr(cand_hr + 1) &&
          !explicit_gprs.contains(cand_hr + 1) && !occupied_gprs[cand_hr + 1];
      if (all_proven_gprs_in_di_pairs && !cand_can_start_free_di_pair) {
        return false;
      }
    }
  }
  for (int r = 2; r < cand_hr; ++r) {
    if (is_call_used_gpr(r) && !explicit_gprs.contains(r) && !occupied_gprs[r]) {
      return false;
    }
  }
  return true;
}

struct SingleMdCand {
  size_t def_i = 0;
  size_t use_i = 0;
  size_t eff_len = 0;
  int dst_p = -1;
  int md_hr = -1;
  bool is_spilled = false;
};

// Mirrors `reload1.c:654-658` vs `reload1.c:3499`: `alter_reg(i, -1)` allocates
// stack slots for all pre-spilled pseudos in ascending regno order BEFORE
// `spill_hard_reg` spills `MD` registers. If `pseudo`'s reconstructed stack
// slot precedes another unallocated spilled pseudo (`q > pseudo`), `pseudo`
// entered `reload` unallocated (`-1`) and must not be re-assigned to `MD`.
bool IsPreSpilledBelowOtherSpilledPseudo(
    int pseudo, const absl::flat_hash_set<int>& reconstructed_spilled_pseudos,
    const std::vector<int>& phantom_pseudos, const absl::flat_hash_map<int, int>& reg_renumber) {
  if (!reconstructed_spilled_pseudos.contains(pseudo)) {
    return false;
  }
  for (int ph : phantom_pseudos) {
    if (ph > pseudo) {
      return true;
    }
  }
  for (int q : reconstructed_spilled_pseudos) {
    if (q > pseudo) {
      const auto qit = reg_renumber.find(q);
      if (qit == reg_renumber.end() || qit->second < 0) {
        return true;
      }
    }
  }
  return false;
}

// Mirrors `global.c:955-988` (`find_reg` ascending GPR scan): if promoting
// `cand` from `cand_hr` (`2..31`) back to `md_hr` would leave `cand_hr`
// completely free across an overlapping pseudo `other_p` whose GPR
// `other_hr > cand_hr` (with matching call-usedness and
// `!proven_spill_regs.contains(cand_hr)`), then `cand` must have held
// `cand_hr` during `global_alloc` to push `other_p` up to `other_hr`.
bool CandBlocksHigherOverlappingGpr(const SingleMdCand& cand,
                                    const std::vector<SingleMdCand>& cands,
                                    const std::vector<RtlPatternAndNotes>& blk, bool gp64,
                                    bool fp64, const absl::flat_hash_set<int>& proven_spill_regs,
                                    const absl::flat_hash_map<int, int>& reg_renumber) {
  const auto ren_it = reg_renumber.find(cand.dst_p);
  if (ren_it == reg_renumber.end() || ren_it->second < 2 || ren_it->second >= 32) {
    return false;
  }
  const int cand_hr = ren_it->second;
  if (proven_spill_regs.contains(cand_hr) || cand_hr == 28 || cand_hr == kStackPointerRegnum ||
      cand_hr == kFramePointerRegnum || cand_hr == kReturnAddressRegnum) {
    return false;
  }
  auto is_call_used_gpr = [](int r) { return (r >= 2 && r <= 15) || r == 24 || r == 25; };
  const bool cand_call_used = is_call_used_gpr(cand_hr);
  for (const SingleMdCand& other : cands) {
    if (other.dst_p == cand.dst_p || other.def_i > cand.use_i || cand.def_i > other.use_i) {
      continue;
    }
    const auto o_it = reg_renumber.find(other.dst_p);
    if (o_it == reg_renumber.end() || o_it->second <= cand_hr || o_it->second >= 32) {
      continue;
    }
    if (is_call_used_gpr(o_it->second) != cand_call_used) {
      continue;
    }
    bool cand_hr_busy_for_other = false;
    for (size_t k = other.def_i; k <= other.use_i && !cand_hr_busy_for_other; ++k) {
      if (cand_call_used && IsCallPattern(blk[k].pattern)) {
        cand_hr_busy_for_other = true;
        break;
      }
      auto check_expr = [&](const RtlExpr& root) {
        root.Visit([&](const RtlExpr& n) {
          if (cand_hr_busy_for_other || n.op != RtlOp::kReg || n.IsArgPointerReg() ||
              n.RegNo() == cand.dst_p) {
            return;
          }
          const int nhr = EffectiveHardReg(n.RegNo(), reg_renumber);
          if (nhr >= 0) {
            const int nw = std::max(1, MipsHardRegNregs(nhr, n.mode, gp64, fp64));
            if (cand_hr >= nhr && cand_hr < nhr + nw) {
              cand_hr_busy_for_other = true;
            }
          }
        });
      };
      if (k == other.use_i && blk[k].pattern.IsSet() && blk[k].pattern.children.size() == 2 &&
          blk[k].pattern.children[0].op == RtlOp::kReg) {
        // Mirrors `global.c:722-729` (`mark_reg_death` runs before
        // `note_stores(..., mark_reg_store)`): a register written by
        // `other`'s dying insn does not conflict with `other`.
        check_expr(blk[k].pattern.children[1]);
      } else {
        check_expr(blk[k].pattern);
      }
    }
    if (!cand_hr_busy_for_other) {
      return true;
    }
  }
  return false;
}

void RestoreSpilledSingleMdRegRenumber(
    int opt_level, bool gp64, bool fp64, const absl::flat_hash_set<int>& proven_spill_regs,
    const absl::flat_hash_set<int>& reconstructed_spilled_pseudos,
    const std::vector<int>& phantom_pseudos,
    const std::vector<std::vector<RtlPatternAndNotes>>& blocks,
    absl::flat_hash_map<int, int>* reg_renumber, bool spilled_only = false,
    absl::btree_map<int, int>* restored_md_post_reload_gprs = nullptr) {
  if (opt_level <= 0 || reg_renumber == nullptr) {
    return;
  }
  const absl::flat_hash_map<int, PseudoUseSummary> summaries = BuildPseudoUseSummaries(blocks);
  absl::btree_set<int> explicit_gprs;
  absl::btree_map<int, RtlMachineMode> pseudo_modes;
  auto scan_fn_regs = [&](const auto& self, const RtlExpr& expr, bool in_clobber) -> void {
    if (expr.op == RtlOp::kClobber) {
      for (const RtlExpr& ch : expr.children) {
        self(self, ch, /*in_clobber=*/true);
      }
      return;
    }
    if (expr.op == RtlOp::kReg && !expr.IsArgPointerReg()) {
      if (expr.IsPseudoReg()) {
        const int p = expr.RegNo();
        auto mit = pseudo_modes.find(p);
        if (mit == pseudo_modes.end() ||
            MipsModeByteSize(expr.mode) > MipsModeByteSize(mit->second)) {
          pseudo_modes[p] = expr.mode;
        }
      } else if (!in_clobber && expr.RegNo() >= 0 && expr.RegNo() < 32) {
        const int hr = expr.RegNo();
        const int nw = std::max(1, MipsHardRegNregs(hr, expr.mode, gp64, fp64));
        for (int w = 0; w < nw && hr + w < 32; ++w) {
          explicit_gprs.insert(hr + w);
        }
      }
      return;
    }
    for (const RtlExpr& ch : expr.children) {
      self(self, ch, in_clobber);
    }
  };
  for (const auto& blk : blocks) {
    for (const RtlPatternAndNotes& insn : blk) {
      scan_fn_regs(scan_fn_regs, insn.pattern, /*in_clobber=*/false);
      for (const RtlExpr& fu : insn.call_fusage) {
        scan_fn_regs(scan_fn_regs, fu, /*in_clobber=*/false);
      }
    }
  }
  auto match_single_md_insn = [&](const RtlExpr& pat, int* out_dst_regno, int* out_md_hr) -> bool {
    if (pat.op != RtlOp::kParallel || pat.children.size() < 2) {
      return false;
    }
    const RtlExpr& e0 = pat.children[0];
    if (!e0.IsSet() || e0.children.size() != 2 || e0.children[0].op != RtlOp::kReg ||
        e0.children[0].IsArgPointerReg()) {
      return false;
    }
    const int dst = e0.children[0].RegNo();
    const RtlExpr& src = e0.children[1];
    if (src.op == RtlOp::kTruncate && src.children.size() == 1 &&
        src.children[0].op == RtlOp::kLshiftrt && src.children[0].children.size() == 2 &&
        src.children[0].children[0].op == RtlOp::kMult) {
      *out_dst_regno = dst;
      *out_md_hr = 64;
      return true;
    }
    if (pat.children.size() == 3 && src.op == RtlOp::kMult &&
        pat.children[1].op == RtlOp::kClobber && pat.children[2].op == RtlOp::kClobber &&
        (e0.children[0].mode != RtlMachineMode::kDi || gp64)) {
      *out_dst_regno = dst;
      *out_md_hr = 65;
      return true;
    }
    if (gp64 && e0.children[0].mode == RtlMachineMode::kDi && src.op == RtlOp::kMult &&
        src.mode == RtlMachineMode::kDi) {
      *out_dst_regno = dst;
      *out_md_hr = 66;
      return true;
    }
    return false;
  };

  auto insn_needs_md_reload = [&](const RtlExpr& pat, int md_hr) -> bool {
    int dst = -1;
    int req_hr = -1;
    if (match_single_md_insn(pat, &dst, &req_hr) && req_hr == md_hr) {
      return EffectiveHardReg(dst, *reg_renumber) != md_hr;
    }
    if (!gp64 && pat.op == RtlOp::kParallel && !pat.children.empty() && pat.children[0].IsSet() &&
        pat.children[0].children.size() == 2 && pat.children[0].children[0].op == RtlOp::kReg &&
        !pat.children[0].children[0].IsArgPointerReg() &&
        pat.children[0].children[0].mode == RtlMachineMode::kDi &&
        pat.children[0].children[1].op == RtlOp::kMult && (md_hr == 64 || md_hr == 65)) {
      return EffectiveHardReg(pat.children[0].children[0].RegNo(), *reg_renumber) != 64;
    }
    return false;
  };

  auto expr_uses_pseudo_in_mem_addr = [](const RtlExpr& root, int regno) {
    bool found = false;
    root.Visit([&](const RtlExpr& n) {
      if (!found && n.op == RtlOp::kMem && n.ContainsReg(regno)) {
        found = true;
      }
    });
    return found;
  };

  auto is_lui_followed_by_ori_same_reg = [](const std::vector<RtlPatternAndNotes>& blk,
                                            size_t idx) {
    if (idx + 1 >= blk.size()) {
      return false;
    }
    const RtlExpr& p0 = blk[idx].pattern;
    const RtlExpr& p1 = blk[idx + 1].pattern;
    return p0.IsSet() && p0.SetDest().IsReg() && p0.SetSrc().IsConstInt() &&
           (p0.SetSrc().int_val & 0xffff) == 0 && p1.IsSet() && p1.SetDest().IsReg() &&
           p1.SetDest().RegNo() == p0.SetDest().RegNo() && p1.SetSrc().op == RtlOp::kIor &&
           p1.SetSrc().children.size() == 2 && p1.SetSrc().children[0].IsReg() &&
           p1.SetSrc().children[0].RegNo() == p0.SetDest().RegNo() &&
           p1.SetSrc().children[1].IsConstInt();
  };

  for (const auto& blk : blocks) {
    std::vector<SingleMdCand> cands;
    for (size_t i = 0; i < blk.size(); ++i) {
      int dst_p = -1;
      int md_hr = -1;
      if (!match_single_md_insn(blk[i].pattern, &dst_p, &md_hr) || dst_p < kFirstPseudoRegister) {
        continue;
      }
      auto ren_it = reg_renumber->find(dst_p);
      const bool is_spilled = (ren_it == reg_renumber->end() || ren_it->second < 0);
      if (!is_spilled && ren_it->second >= 32) {
        continue;
      }
      // Mirrors `reload1.c:3445-3508` (`spill_hard_reg`): a reconstructed
      // spilled pseudo already re-attached onto a `proven_spill_regs` GPR by
      // tail/Zone-3 spill restoration belongs on that spill GPR so
      // `spill_hard_reg` evicts it to its stack slot, not on `HI`/`LO`.
      if (!is_spilled && reconstructed_spilled_pseudos.contains(dst_p) &&
          proven_spill_regs.contains(ren_it->second)) {
        continue;
      }
      if (is_spilled && !reconstructed_spilled_pseudos.contains(dst_p)) {
        continue;
      }
      auto sum_it = summaries.find(dst_p);
      if (sum_it == summaries.end() || sum_it->second.multi_block ||
          sum_it->second.def_count != 1 || sum_it->second.use_count > 1 ||
          (is_spilled && sum_it->second.use_count != 1)) {
        continue;
      }
      size_t use_i = i;
      bool used_in_addr = false;
      for (size_t k = i + 1; k < blk.size(); ++k) {
        if (blk[k].pattern.ContainsReg(dst_p)) {
          use_i = k;
          if (expr_uses_pseudo_in_mem_addr(blk[k].pattern, dst_p)) {
            used_in_addr = true;
          }
        }
      }
      if (used_in_addr) {
        continue;
      }
      // Count split `lui`+`ori` large-constant loads as 1 instruction so
      // `eff_len` matches pre-`final` `movsi_internal2` `reg_live_length`
      // (`global.c:594-607`).
      size_t eff_len = 0;
      for (size_t k = i + 1; k <= use_i; ++k) {
        ++eff_len;
        if (k < use_i && is_lui_followed_by_ori_same_reg(blk, k)) {
          ++k;
        }
      }
      cands.push_back({i, use_i, eff_len, dst_p, md_hr, is_spilled});
    }
    auto cand_skipped_proven_spill_gpr = [&](const SingleMdCand& cand) {
      const auto ren_it = reg_renumber->find(cand.dst_p);
      if (ren_it == reg_renumber->end() || ren_it->second < 2 || ren_it->second >= 32 ||
          proven_spill_regs.contains(ren_it->second)) {
        return false;
      }
      const int cand_hr = ren_it->second;
      for (int spill_hr : proven_spill_regs) {
        if (spill_hr < 2 || spill_hr >= cand_hr || spill_hr == 28 ||
            spill_hr == kStackPointerRegnum || spill_hr == kFramePointerRegnum ||
            spill_hr == kReturnAddressRegnum) {
          continue;
        }
        bool busy = false;
        for (size_t k = cand.def_i; k <= cand.use_i && !busy; ++k) {
          blk[k].pattern.Visit([&](const RtlExpr& n) {
            if (!busy && n.op == RtlOp::kReg && !n.IsArgPointerReg()) {
              const int nhr = EffectiveHardReg(n.RegNo(), *reg_renumber);
              if (nhr >= 0) {
                const int nw = std::max(1, MipsHardRegNregs(nhr, n.mode, gp64, fp64));
                if (spill_hr >= nhr && spill_hr < nhr + nw) {
                  busy = true;
                }
              }
            }
          });
        }
        if (!busy) {
          return true;
        }
      }
      return false;
    };
    // Prioritize any candidate whose final GPR skipped an unused
    // `proven_spill_regs` register (`reload1.c:3497` `retry_global_alloc`
    // around `forbidden_regs`), then mirror `global.c:allocno_compare`
    // (`global.c:594-607`): shorter `allocno_live_length`, tie-breaking by
    // original definition order (`def_i`, matching pre-reload `REGNO` order).
    std::sort(cands.begin(), cands.end(), [&](const SingleMdCand& a, const SingleMdCand& b) {
      const bool sa = cand_skipped_proven_spill_gpr(a);
      const bool sb = cand_skipped_proven_spill_gpr(b);
      if (sa != sb) {
        return sa;
      }
      if (a.eff_len != b.eff_len) {
        return a.eff_len < b.eff_len;
      }
      return a.def_i < b.def_i;
    });

    absl::flat_hash_map<int, std::vector<std::pair<size_t, size_t>>> assigned_ranges;
    for (size_t i = 0; i < blk.size(); ++i) {
      int dst_p = -1;
      int md_hr = -1;
      if (!match_single_md_insn(blk[i].pattern, &dst_p, &md_hr) || dst_p < kFirstPseudoRegister) {
        continue;
      }
      const auto ren_it = reg_renumber->find(dst_p);
      if (ren_it != reg_renumber->end() && ren_it->second == md_hr) {
        size_t use_i = i;
        for (size_t k = i + 1; k < blk.size(); ++k) {
          if (blk[k].pattern.ContainsReg(dst_p)) {
            use_i = k;
          }
        }
        assigned_ranges[md_hr].push_back({i, use_i});
      }
    }
    // On 32-bit GP targets (`!gp64`), `DI` `mulsidi3`/`umulsidi3` pseudos
    // require `MD_REGS` (`{64, 65}`, `reg_class_size == 2`, allocated by
    // `local_alloc` to `64 hi` and spilled to the stack by `reload1.c:3445`
    // when another insn in the block needs `64`/`65` as a reload reg). Restore
    // spilled single-block `DI` `mult:DI` pseudos to `64` and reserve `{64, 65}`
    // across their live ranges — UNLESS an overlapping single-MD `SingleMdCand`
    // holds a GPR strictly higher than a `proven_spill_regs` GPR unused during
    // that candidate's live range (indicating `global.c:1102-1157` evicted `dp`
    // from `64..65` in favor of the single-MD candidate, which `reload1.c:3497`
    // `retry_global_alloc` then reallocated around `forbidden_regs`).
    // Keep GPR-allocated `DI` `mulsidi3` pseudos on their GPR pair rather than
    // collapsing them onto `64` so `InvertReload` preserves injectivity between
    // stack-spilled (`reg_allocno == -1`) and GPR-relocated (`retry_global_alloc`)
    // outcomes and satisfies its own `kReload` right-inverse law.
    if (!gp64) {
      for (size_t i = 0; i < blk.size(); ++i) {
        const RtlExpr& pat = blk[i].pattern;
        if (pat.op == RtlOp::kParallel && !pat.children.empty() && pat.children[0].IsSet() &&
            pat.children[0].children.size() == 2 && pat.children[0].children[0].op == RtlOp::kReg &&
            !pat.children[0].children[0].IsArgPointerReg() &&
            pat.children[0].children[0].mode == RtlMachineMode::kDi &&
            pat.children[0].children[1].op == RtlOp::kMult) {
          const int dp = pat.children[0].children[0].RegNo();
          if (dp >= kFirstPseudoRegister) {
            size_t d_use = i;
            for (size_t k = i + 1; k < blk.size(); ++k) {
              if (blk[k].pattern.ContainsReg(dp)) {
                d_use = k;
              }
            }
            auto ren_it = reg_renumber->find(dp);
            const bool is_spilled_di = (ren_it == reg_renumber->end() || ren_it->second < 0);
            // Mirrors `reload1.c:3493-3499` (`spill_hard_reg`) & `global.c:1203`
            // (`retry_global_alloc`): if `dp` (`DI` `mulsidi3`) entered `reload`
            // on `64 hi` as a global allocno (`reg_allocno >= 0`), `reload`
            // relocates `dp` to a GPR pair (`2..31`) instead of spilling it to
            // the stack. Restore `dp` to `64` while keeping `dp` absent from
            // `sideband.spill_slots` so `InvertGlobalAlloc` distinguishes
            // `retry_global_alloc`-relocated global allocnos from stack-spilled
            // local-alloc residents (`reg_allocno == -1`).
            const bool is_retry_gpr_di =
                (ren_it != reg_renumber->end() && ren_it->second >= 2 && ren_it->second < 32 &&
                 !proven_spill_regs.contains(ren_it->second));
            bool evicted_by_single_md = false;
            if (is_spilled_di) {
              for (const SingleMdCand& cand : cands) {
                if ((cand.md_hr == 64 || cand.md_hr == 65) && cand.def_i <= d_use &&
                    i <= cand.use_i && cand_skipped_proven_spill_gpr(cand)) {
                  evicted_by_single_md = true;
                  break;
                }
              }
            }
            if (evicted_by_single_md) {
              continue;
            }
            const bool pre_spilled_below_other =
                is_spilled_di &&
                IsPreSpilledBelowOtherSpilledPseudo(dp, reconstructed_spilled_pseudos,
                                                    phantom_pseudos, *reg_renumber);
            auto sum_it = summaries.find(dp);
            if ((is_spilled_di || is_retry_gpr_di) && !pre_spilled_below_other &&
                sum_it != summaries.end() && !sum_it->second.multi_block &&
                sum_it->second.def_count == 1) {
              bool di_md_conflict = false;
              for (size_t k = i + 1; k <= d_use && !di_md_conflict; ++k) {
                if (IsCallPattern(blk[k].pattern) ||
                    InsnWritesOrClobbersRegOrEffHr(blk[k].pattern, *reg_renumber, gp64, fp64, 64,
                                                   64) ||
                    InsnWritesOrClobbersRegOrEffHr(blk[k].pattern, *reg_renumber, gp64, fp64, 65,
                                                   65)) {
                  di_md_conflict = true;
                  break;
                }
              }
              for (const auto& [lo, hi] : assigned_ranges[64]) {
                if (i <= hi && lo <= d_use) {
                  di_md_conflict = true;
                  break;
                }
              }
              if (!di_md_conflict) {
                bool other_needs_md = false;
                for (size_t j = 0; j < blk.size(); ++j) {
                  if (j != i && (insn_needs_md_reload(blk[j].pattern, 64) ||
                                 insn_needs_md_reload(blk[j].pattern, 65))) {
                    other_needs_md = true;
                    break;
                  }
                }
                if (other_needs_md && !spilled_only) {
                  if (restored_md_post_reload_gprs != nullptr && is_retry_gpr_di) {
                    (*restored_md_post_reload_gprs)[dp] = ren_it->second;
                  }
                  (*reg_renumber)[dp] = 64;
                }
              }
            }
            if (EffectiveHardReg(dp, *reg_renumber) == 64) {
              assigned_ranges[64].push_back({i, d_use});
              assigned_ranges[65].push_back({i, d_use});
            }
          }
        }
      }
    }
    for (const SingleMdCand& cand : cands) {
      if (cand.is_spilled &&
          IsPreSpilledBelowOtherSpilledPseudo(cand.dst_p, reconstructed_spilled_pseudos,
                                              phantom_pseudos, *reg_renumber)) {
        continue;
      }
      if (CandBlocksHigherOverlappingGpr(cand, cands, blk, gp64, fp64, proven_spill_regs,
                                         *reg_renumber)) {
        continue;
      }
      const auto cand_ren_it = reg_renumber->find(cand.dst_p);
      if (cand_ren_it != reg_renumber->end() && cand_ren_it->second >= 0 &&
          WouldPromoteMdCandLoseGprToGrSpillReg(cand.dst_p, cand_ren_it->second, gp64, fp64,
                                                proven_spill_regs, blk, cand.def_i, cand.use_i,
                                                explicit_gprs, pseudo_modes, *reg_renumber)) {
        continue;
      }
      const size_t i = cand.def_i;
      const size_t use_i = cand.use_i;
      const int dst_p = cand.dst_p;
      const int md_hr = cand.md_hr;
      bool md_conflict = false;
      for (size_t k = i + 1; k <= use_i && !md_conflict; ++k) {
        // Mirrors `global.c:1303-1317` (`mark_reg_store` called by `global_conflicts`):
        // an intervening pseudo output that merely requires an `MD_REGS` reload in
        // `reload1.c` does not clobber `md_hr` during `global_alloc`; only explicit
        // hard-reg writes/clobbers of `md_hr`, calls, or an already-assigned `md_hr`
        // occupant (`assigned_ranges[md_hr]`) conflict with `cand`.
        if (IsCallPattern(blk[k].pattern) ||
            InsnWritesOrClobbersRegOrEffHr(blk[k].pattern, *reg_renumber, gp64, fp64, md_hr,
                                           md_hr)) {
          md_conflict = true;
          break;
        }
        blk[k].pattern.Visit([&](const RtlExpr& n) {
          if (n.op == RtlOp::kReg && !n.IsArgPointerReg()) {
            const int nhr = EffectiveHardReg(n.RegNo(), *reg_renumber);
            if (nhr >= 0) {
              const int nw = std::max(1, MipsHardRegNregs(nhr, n.mode, gp64, fp64));
              if (md_hr >= nhr && md_hr < nhr + nw) {
                md_conflict = true;
              }
            }
          }
        });
      }
      if (md_conflict) {
        continue;
      }
      for (const auto& [lo, hi] : assigned_ranges[md_hr]) {
        if (i <= hi && lo <= use_i) {
          md_conflict = true;
          break;
        }
      }
      if (md_conflict) {
        continue;
      }
      bool another_insn_needs_md = false;
      for (size_t j = 0; j < blk.size(); ++j) {
        if (j != i && insn_needs_md_reload(blk[j].pattern, md_hr)) {
          another_insn_needs_md = true;
          break;
        }
      }
      if (!another_insn_needs_md) {
        continue;
      }
      if (!spilled_only || cand.is_spilled) {
        if (restored_md_post_reload_gprs != nullptr && !cand.is_spilled &&
            cand_ren_it != reg_renumber->end() && cand_ren_it->second >= 0 &&
            cand_ren_it->second < 32) {
          (*restored_md_post_reload_gprs)[dst_p] = cand_ren_it->second;
        }
        (*reg_renumber)[dst_p] = md_hr;
      }
      assigned_ranges[md_hr].push_back({i, use_i});
    }
  }
}

void FoldO0DiZeroMemStoreReloads(const MipsReloadFrameLayout& layout,
                                 std::vector<std::vector<RtlPatternAndNotes>>* all_parsed_blocks,
                                 RtlControlFlowGraph* out,
                                 absl::flat_hash_set<int>* reversed_reload_regs,
                                 absl::flat_hash_set<int>* folded_scratch_pseudos) {
  const auto di_zero_summaries = BuildPseudoUseSummaries(*all_parsed_blocks);
  absl::btree_set<int> use_insn_pseudos;
  for (const auto& blk : *all_parsed_blocks) {
    for (const RtlPatternAndNotes& pn : blk) {
      if (pn.pattern.op == RtlOp::kUse && !pn.pattern.children.empty() &&
          pn.pattern.children[0].IsPseudoReg()) {
        use_insn_pseudos.insert(pn.pattern.children[0].RegNo());
      }
    }
  }
  for (size_t b = 0; b < all_parsed_blocks->size(); ++b) {
    auto& blk = (*all_parsed_blocks)[b];
    for (size_t i = 0; i + 1 < blk.size(); ++i) {
      if (!blk[i].pattern.IsSet() || !blk[i].pattern.SetDest().IsReg() ||
          blk[i].pattern.SetDest().IsArgPointerReg() || blk[i].pattern.SetDest().flags.volatil ||
          blk[i].pattern.SetDest().flags.integrated ||
          blk[i].pattern.SetDest().mode != RtlMachineMode::kDi ||
          !blk[i].pattern.SetSrc().IsConstInt() || blk[i].pattern.SetSrc().int_val != 0 ||
          !blk[i + 1].pattern.IsSet() || !blk[i + 1].pattern.SetDest().IsMem() ||
          blk[i + 1].pattern.SetDest().mode != RtlMachineMode::kDi ||
          !blk[i + 1].pattern.SetSrc().IsReg() ||
          blk[i + 1].pattern.SetSrc().mode != RtlMachineMode::kDi ||
          blk[i + 1].pattern.SetSrc().RegNo() != blk[i].pattern.SetDest().RegNo()) {
        continue;
      }
      const int zr = blk[i].pattern.SetDest().RegNo();
      if (blk[i + 1].pattern.SetDest().ContainsReg(zr) ||
          (zr < kFirstPseudoRegister && blk[i + 1].pattern.SetDest().ContainsReg(zr + 1))) {
        continue;
      }
      const int zhr = EffectiveHardReg(zr, out->sideband.reg_renumber);
      bool single_pair = false;
      if (zr >= kFirstPseudoRegister) {
        auto sit = di_zero_summaries.find(zr);
        single_pair = sit != di_zero_summaries.end() && sit->second.def_count == 1 &&
                      sit->second.use_count == 1 && !sit->second.multi_block &&
                      !use_insn_pseudos.contains(zr);
      } else if (zr >= 2 && zr <= 24 && (zr % 2) == 0 && blk[i].reg_notes.empty()) {
        bool has_dead_note = false;
        for (const RtlRegNote& n : blk[i + 1].reg_notes) {
          if (n.kind == RtlMachineMode::kRegDead && n.datum.IsHardReg() &&
              (n.datum.RegNo() == zr || n.datum.RegNo() == zr + 1)) {
            has_dead_note = true;
            break;
          }
        }
        single_pair = !has_dead_note && IsHardRegRangeDeadAfterInsn(
                                            *all_parsed_blocks, out->rpo_blocks, b, blk, i + 1,
                                            /*cur_dropped=*/nullptr, zr, 2,
                                            out->sideband.reg_renumber, layout.gp64, layout.fp64,
                                            /*check_implicit_return_regs=*/true);
      }
      if (single_pair && zhr >= 2 && zhr <= 24) {
        blk[i + 1].pattern.children[1] = RtlExpr::MakeConstInt(0);
        RemoveDeadOrUnusedNotesForReg(&blk[i + 1].reg_notes, zr);
        reversed_reload_regs->insert(zhr);
        reversed_reload_regs->insert(zhr + 1);
        if (zr >= kFirstPseudoRegister) {
          folded_scratch_pseudos->insert(zr);
        }
        blk.erase(blk.begin() + static_cast<ptrdiff_t>(i));
        if (i > 0) {
          --i;
        }
      }
    }
  }
}

void FoldO0Mulsidi3TopStackSpills(const MipsReloadFrameLayout& /*layout*/, int* max_existing_regno,
                                  std::vector<std::vector<RtlPatternAndNotes>>* all_blocks,
                                  RtlControlFlowGraph* out,
                                  absl::flat_hash_set<int>* reversed_reload_regs,
                                  absl::flat_hash_set<int>* folded_scratch_pseudos) {
  auto record_folded_reg = [&](int r) {
    const int hr = EffectiveHardReg(r, out->sideband.reg_renumber);
    if (hr >= 0 && hr < kFirstPseudoRegister) {
      reversed_reload_regs->insert(hr);
      if (hr < 64) {
        reversed_reload_regs->insert(hr + 1);
      }
    }
    if (r >= kFirstPseudoRegister) {
      folded_scratch_pseudos->insert(r);
    }
  };

  auto match_top_fp_di_mem = [&](const RtlExpr& expr) -> bool {
    if (out->sideband.frame_size_bytes < 8 || expr.op != RtlOp::kMem || expr.flags.volatil ||
        expr.mode != RtlMachineMode::kDi || expr.children.size() != 1) {
      return false;
    }
    const int64_t expected_off = out->sideband.frame_size_bytes - 8;
    const RtlExpr& addr = expr.children[0];
    if (expected_off == 0) {
      return addr.op == RtlOp::kReg && addr.RegNo() == kFramePointerRegnum;
    }
    return addr.op == RtlOp::kPlus && addr.children.size() == 2 &&
           addr.children[0].op == RtlOp::kReg && addr.children[0].RegNo() == kFramePointerRegnum &&
           addr.children[1].op == RtlOp::kConstInt && addr.children[1].int_val == expected_off;
  };

  for (auto& blk : *all_blocks) {
    for (size_t i = 0; i + 2 < blk.size(); ++i) {
      const RtlExpr& mpat = blk[i].pattern;
      if (mpat.op != RtlOp::kParallel || mpat.children.empty() || !mpat.children[0].IsSet() ||
          mpat.children[0].SetDest().mode != RtlMachineMode::kDi ||
          !mpat.children[0].SetDest().IsReg() || mpat.children[0].SetSrc().op != RtlOp::kMult) {
        continue;
      }
      const int mul_r = mpat.children[0].SetDest().RegNo();
      int sec_r = -1;
      int spill_p = -1;
      bool from_fp_mem = false;
      size_t store_end = 0;
      const RtlExpr& s1 = blk[i + 1].pattern;
      if (s1.IsSet() && s1.SetSrc().IsReg() && s1.SetSrc().RegNo() == mul_r) {
        if (s1.SetDest().IsPseudoReg() && s1.SetDest().mode == RtlMachineMode::kDi) {
          const int cand_p = s1.SetDest().RegNo();
          auto ren_it = out->sideband.reg_renumber.find(cand_p);
          if (ren_it != out->sideband.reg_renumber.end() && ren_it->second < 0) {
            spill_p = cand_p;
            store_end = i + 1;
          }
        } else if (match_top_fp_di_mem(s1.SetDest())) {
          from_fp_mem = true;
          store_end = i + 1;
        }
      }
      if (spill_p < 0 && !from_fp_mem && i + 3 < blk.size() &&
          EffectiveHardReg(mul_r, out->sideband.reg_renumber) == 64 && s1.IsSet() &&
          s1.SetDest().IsReg() && s1.SetDest().mode == RtlMachineMode::kDi && s1.SetSrc().IsReg() &&
          s1.SetSrc().RegNo() == mul_r) {
        const int cand_sec = s1.SetDest().RegNo();
        const RtlExpr& s2 = blk[i + 2].pattern;
        if (s2.IsSet() && s2.SetSrc().IsReg() && s2.SetSrc().RegNo() == cand_sec) {
          if (s2.SetDest().IsPseudoReg() && s2.SetDest().mode == RtlMachineMode::kDi) {
            const int cand_p = s2.SetDest().RegNo();
            auto ren_it = out->sideband.reg_renumber.find(cand_p);
            if (ren_it != out->sideband.reg_renumber.end() && ren_it->second < 0) {
              sec_r = cand_sec;
              spill_p = cand_p;
              store_end = i + 2;
            }
          } else if (match_top_fp_di_mem(s2.SetDest())) {
            sec_r = cand_sec;
            from_fp_mem = true;
            store_end = i + 2;
          }
        }
      }
      if (spill_p < 0 && !from_fp_mem) {
        continue;
      }
      size_t load_idx = blk.size();
      for (size_t k = store_end + 1; k + 1 < blk.size(); ++k) {
        if (blk[k].pattern.IsSet() && blk[k].pattern.SetDest().IsReg() &&
            !blk[k].pattern.SetDest().IsArgPointerReg() &&
            blk[k].pattern.SetDest().mode == RtlMachineMode::kDi) {
          if (!from_fp_mem && blk[k].pattern.SetSrc().IsPseudoReg() &&
              blk[k].pattern.SetSrc().RegNo() == spill_p) {
            load_idx = k;
            break;
          }
          if (from_fp_mem && match_top_fp_di_mem(blk[k].pattern.SetSrc())) {
            load_idx = k;
            break;
          }
        }
      }
      if (load_idx >= blk.size()) {
        continue;
      }
      if (from_fp_mem) {
        const int64_t top_off = out->sideband.frame_size_bytes - 8;
        bool other_fp_ref = false;
        for (size_t b2 = 0; b2 < all_blocks->size() && !other_fp_ref; ++b2) {
          for (size_t j2 = 0; j2 < (*all_blocks)[b2].size(); ++j2) {
            if (&(*all_blocks)[b2] == &blk && (j2 == store_end || j2 == load_idx)) {
              continue;
            }
            (*all_blocks)[b2][j2].pattern.Visit([&](const RtlExpr& n) {
              if (n.op == RtlOp::kMem && n.children.size() == 1) {
                const RtlExpr& a = n.children[0];
                if ((top_off == 0 && a.op == RtlOp::kReg && a.RegNo() == kFramePointerRegnum) ||
                    (a.op == RtlOp::kPlus && a.children.size() == 2 &&
                     a.children[0].op == RtlOp::kReg &&
                     a.children[0].RegNo() == kFramePointerRegnum &&
                     a.children[1].op == RtlOp::kConstInt && a.children[1].int_val >= top_off)) {
                  other_fp_ref = true;
                }
              }
            });
          }
        }
        if (other_fp_ref) {
          continue;
        }
      }
      const int load_r = blk[load_idx].pattern.SetDest().RegNo();
      RtlExpr& upat = blk[load_idx + 1].pattern;
      RtlExpr* u_set =
          upat.IsSet() ? &upat
          : (upat.op == RtlOp::kParallel && !upat.children.empty() && upat.children[0].IsSet())
              ? &upat.children[0]
              : nullptr;
      if (u_set == nullptr || !u_set->SetSrc().ContainsReg(load_r)) {
        continue;
      }
      bool md_busy_between = false;
      for (size_t k = store_end + 1; k < load_idx && !md_busy_between; ++k) {
        if (IsCallPattern(blk[k].pattern)) {
          md_busy_between = true;
          break;
        }
        blk[k].pattern.Visit([&](const RtlExpr& n) {
          if (n.op == RtlOp::kReg && !n.IsArgPointerReg()) {
            const int nhr = EffectiveHardReg(n.RegNo(), out->sideband.reg_renumber);
            if (nhr == 64 || nhr == 65) {
              md_busy_between = true;
            }
          }
        });
      }
      if (from_fp_mem) {
        spill_p = ++(*max_existing_regno);
        out->sideband.frame_size_bytes -= 8;
      }
      out->sideband.reg_renumber[spill_p] = md_busy_between ? -1 : 64;
      blk[i].pattern.children[0].children[0] = RtlExpr::MakeReg(RtlMachineMode::kDi, spill_p);
      u_set->children[1].Mutate([&](RtlExpr& n) {
        if (n.IsReg() && !n.IsArgPointerReg() && n.RegNo() == load_r &&
            n.mode == RtlMachineMode::kDi) {
          n = RtlExpr::MakeReg(RtlMachineMode::kDi, spill_p);
        }
      });
      record_folded_reg(mul_r);
      if (sec_r >= 0) {
        record_folded_reg(sec_r);
      }
      if (!u_set->SetDest().IsPseudoReg() || u_set->SetDest().RegNo() != load_r) {
        record_folded_reg(load_r);
      } else {
        const int hr = EffectiveHardReg(load_r, out->sideband.reg_renumber);
        if (hr >= 0 && hr < kFirstPseudoRegister) {
          reversed_reload_regs->insert(hr);
          if (hr < 64) {
            reversed_reload_regs->insert(hr + 1);
          }
        }
      }
      blk.erase(blk.begin() + static_cast<ptrdiff_t>(load_idx));
      blk.erase(blk.begin() + static_cast<ptrdiff_t>(i + 1),
                blk.begin() + static_cast<ptrdiff_t>(store_end + 1));
    }
  }
}

// Inverts GCC 2.7.2 `reload()`'s additions to `regs_ever_live`, restoring the
// pre-reload `regs_explicitly_used` set (`reload1.c:483-486`):
//   1. `mark_home_live(i)` (`reload1.c:501-502, 2426-2436`) and
//      `retry_global_alloc()` -> `mark_home_live(regno)` (`global.c:1224`) for
//      all allocated pseudos (both local- and global-allocated),
//   2. `mark_scratch_live(scratch_list[i])` (`reload1.c:504-506, 2441-2450`)
//      for `local-alloc` `(match_scratch ...)` hard-register clobbers, and
//   3. `new_spill_reg()` (`reload1.c:2268-2271`) and `-O0` reload scratches
//      tracked in `reversed_reload_regs`.
// Neither `local_alloc()` (`local-alloc.c`) nor `global_alloc()` prior to
// calling `reload()` (`global.c:353-360, 580`) modifies `regs_ever_live`.
// Hard registers genuinely referenced explicitly in the pre-reload RTL
// (`flow.c:1599-1604, 1976-1977, 2035-2049, 2427-2446, 2476-2487`;
// `stupid.c:237, 441-460, 519-528`) or required as a non-eliminable frame
// pointer (`reload1.c:713-715, 1520-1526, 3457-3458`) are preserved untouched.
void PruneReloadMarkedRegsEverLive(
    const RtlControlFlowGraph& input_reload_cfg,
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks,
    const absl::flat_hash_set<int>& reversed_reload_regs,
    const absl::flat_hash_map<int, RtlMachineMode>& input_pseudo_widest_mode,
    const MipsReloadFrameLayout& layout, const ParsedCompilerFlags& parsed_flags,
    RtlControlFlowGraph* out) {
  MipsTargetConfig mips_cfg = ExtractMipsTargetConfig(parsed_flags);
  mips_cfg.gp_64bit = layout.gp64;
  mips_cfg.float_64bit = layout.fp64;
  const HardRegSet fixed_regs = FixedRegSet(mips_cfg);

  absl::btree_map<int, RegModeInfo> pseudo_modes;
  auto record_pseudo_mode = [&](const RtlExpr& node) {
    if (!node.IsPseudoReg()) {
      return;
    }
    const RegModeInfo info{node.mode, node.raw_mode};
    auto it = pseudo_modes.find(node.RegNo());
    if (it == pseudo_modes.end() || ModeByteSize(info) > ModeByteSize(it->second)) {
      pseudo_modes[node.RegNo()] = info;
    }
  };
  for (const auto& blk_insns : all_parsed_blocks) {
    for (const RtlPatternAndNotes& pn : blk_insns) {
      pn.pattern.Visit(record_pseudo_mode);
      for (const RtlRegNote& note : pn.reg_notes) {
        note.datum.Visit(record_pseudo_mode);
      }
    }
  }
  for (const auto& [p, m] : input_pseudo_widest_mode) {
    pseudo_modes.try_emplace(p, RegModeInfo{m, ""});
  }

  HardRegSet reload_marked_hard_regs;
  for (int hr : reversed_reload_regs) {
    if (hr >= 0 && hr < kFirstPseudoRegister) {
      reload_marked_hard_regs.SetBit(hr);
    }
  }
  auto mark_renumber_homes = [&](const auto& renum) {
    for (const auto& [pseudo, hr] : renum) {
      if (pseudo >= kFirstPseudoRegister && hr >= 0 && hr < kFirstPseudoRegister) {
        const auto m_it = pseudo_modes.find(pseudo);
        const RegModeInfo pmode =
            (m_it != pseudo_modes.end()) ? m_it->second : RegModeInfo{RtlMachineMode::kSi, ""};
        const int nregs = HardRegnoNregs(hr, pmode, mips_cfg);
        for (int k = hr; k < hr + nregs && k < kFirstPseudoRegister; ++k) {
          reload_marked_hard_regs.SetBit(k);
        }
      }
    }
  };
  mark_renumber_homes(out->sideband.reg_renumber);
  mark_renumber_homes(input_reload_cfg.sideband.reg_renumber);

  HardRegSet explicit_hard_regs;
  if (out->sideband.frame_pointer_needed) {
    explicit_hard_regs.SetBit(kFramePointerRegnum);
  }

  auto mark_explicit_reg = [&](const RtlExpr& reg_node) {
    if (!reg_node.IsReg() || reg_node.IsArgPointerReg()) {
      return;
    }
    const int r0 = reg_node.RegNo();
    if (r0 < 0 || r0 >= kFirstPseudoRegister || r0 == kArgPointerRegnum) {
      return;
    }
    // `flow.c:1976-1977` (`mark_set_1`) and `flow.c:2427-2446`
    // (`mark_used_regs` + `config/mips/mips.h:1734-1737` `ELIMINABLE_REGS`):
    // at `-O > 0`, `flow.c` never sets `regs_ever_live[30]` on either explicit
    // `SET`/`CLOBBER` or reads of `$fp` (`30`). At `-O0`,
    // `stupid.c:441-460, 519-528` marks `$fp` on both writes and reads.
    if (parsed_flags.opt_level > 0 && r0 == kFramePointerRegnum) {
      return;
    }
    const int nregs = HardRegnoNregs(r0, {reg_node.mode, reg_node.raw_mode}, mips_cfg);
    for (int k = r0; k < r0 + nregs && k < kFirstPseudoRegister; ++k) {
      explicit_hard_regs.SetBit(k);
    }
  };

  for (const auto& blk_insns : all_parsed_blocks) {
    for (const RtlPatternAndNotes& pn : blk_insns) {
      if (pn.pattern.op == RtlOp::kNote || pn.pattern.op == RtlOp::kCodeLabel ||
          pn.pattern.op == RtlOp::kBarrier) {
        continue;
      }
      const RtlExpr* inner = &pn.pattern;
      if ((inner->op == RtlOp::kInsn || inner->op == RtlOp::kJumpInsn ||
           inner->op == RtlOp::kCallInsn) &&
          !inner->children.empty()) {
        inner = &inner->children[0];
      }

      std::vector<bool> is_scratch_clobber_child;
      if (pn.pattern.op != RtlOp::kCallInsn && IsMipsMatchScratchParallel(*inner)) {
        // `config/mips/mips.md:2485-2574` (`fix_trunc*`): when the destination
        // is an FPR (`alternative 1`), the FPR scratch constraint is `*X`.
        bool is_fpr_dest_fix = false;
        for (const RtlExpr& elem : inner->children) {
          if (elem.op == RtlOp::kSet && elem.children.size() == 2 &&
              elem.children[1].op == RtlOp::kFix && elem.children[0].IsReg() &&
              !elem.children[0].IsArgPointerReg() && elem.children[0].RegNo() >= kFirstFprRegnum &&
              elem.children[0].RegNo() <= kLastFprRegnum) {
            is_fpr_dest_fix = true;
            break;
          }
        }
        is_scratch_clobber_child.assign(inner->children.size(), false);
        for (size_t idx = 0; idx < inner->children.size(); ++idx) {
          const RtlExpr& elem = inner->children[idx];
          if (elem.op == RtlOp::kClobber && elem.children.size() == 1 && elem.children[0].IsReg() &&
              !elem.children[0].IsArgPointerReg()) {
            const int hr = elem.children[0].RegNo();
            if (is_fpr_dest_fix && hr >= kFirstFprRegnum && hr <= kLastFprRegnum) {
              continue;
            }
            if (hr >= 0 && hr < kFirstPseudoRegister && !fixed_regs.TestBit(hr)) {
              is_scratch_clobber_child[idx] = true;
              const int nregs =
                  HardRegnoNregs(hr, {elem.children[0].mode, elem.children[0].raw_mode}, mips_cfg);
              for (int k = hr; k < hr + nregs && k < kFirstPseudoRegister; ++k) {
                reload_marked_hard_regs.SetBit(k);
              }
            }
          }
        }
      }

      if (inner->op == RtlOp::kParallel) {
        for (size_t idx = 0; idx < inner->children.size(); ++idx) {
          if (idx < is_scratch_clobber_child.size() && is_scratch_clobber_child[idx]) {
            continue;
          }
          inner->children[idx].Visit(mark_explicit_reg);
        }
      } else {
        inner->Visit(mark_explicit_reg);
      }
      // `flow.c:1599-1604`: at `-O > 0`, only `(use ...)` entries in
      // `CALL_INSN_FUNCTION_USAGE` mark `regs_ever_live`; at `-O0`,
      // `stupid.c:237` scans all of `CALL_INSN_FUNCTION_USAGE`.
      for (const RtlExpr& fu : pn.call_fusage) {
        if (parsed_flags.opt_level == 0 || fu.op == RtlOp::kUse) {
          fu.Visit(mark_explicit_reg);
        }
      }
    }
  }

  if (reload_marked_hard_regs.IsEmpty()) {
    return;
  }

  auto& saved_gprs = out->sideband.saved_gpr_regnos;
  saved_gprs.erase(std::remove_if(saved_gprs.begin(), saved_gprs.end(),
                                  [&](int gpr) {
                                    return reload_marked_hard_regs.TestBit(gpr) &&
                                           !explicit_hard_regs.TestBit(gpr);
                                  }),
                   saved_gprs.end());
  auto& saved_fprs = out->sideband.saved_fpr_regnos;
  saved_fprs.erase(std::remove_if(saved_fprs.begin(), saved_fprs.end(),
                                  [&](int fpr) {
                                    return reload_marked_hard_regs.TestBit(fpr) &&
                                           !explicit_hard_regs.TestBit(fpr);
                                  }),
                   saved_fprs.end());
}

absl::Status ValidateRtlExprRegisters(const RtlExpr& expr) {
  if (expr.op == RtlOp::kReg) {
    if (expr.int_val < 0) {
      return absl::InvalidArgumentError(
          absl::StrFormat("InvertReload: invalid negative register number %d", expr.int_val));
    }
  }
  for (const RtlExpr& child : expr.children) {
    if (absl::Status st = ValidateRtlExprRegisters(child); !st.ok()) {
      return st;
    }
  }
  return absl::OkStatus();
}

// Mirrors `emit-rtl.c:515-518` (`gen_reg_rtx`) and `global.c:586-608`
// (`allocno_compare` regno tie-breaker): when `RestoreTailSpilledHardRegOccupants`
// or `RestoreSpilledRegEquivSpillRegOccupants` re-attached a late-synthesized
// reconstructed pseudo `rp` onto an allocated hard register, place ONLY `rp`
// into an unused regno gap strictly between its surrounding RPO allocated
// pseudos (leaving every pre-existing pseudo from `pre_alter` and every
// unallocated spilled pseudo untouched so `VerifyReloadRightInverse` and
// `reload1.c:657-658, 2309` stack-slot ordering stay exact).
void CanonicalizeReattachedAllocatedPseudoRegnos(
    int opt_level, const absl::btree_set<int>& reattached_const_equiv,
    std::vector<std::vector<RtlPatternAndNotes>>* all_parsed_blocks, RtlControlFlowGraph* out,
    SpillReversalOutcome* spill_outcome, absl::flat_hash_set<int>* target_note_pseudos,
    absl::flat_hash_set<int>* combine_priority_dead_regs,
    absl::flat_hash_map<int, RtlMachineMode>* pseudo_widest_mode) {
  if (opt_level <= 0 || all_parsed_blocks == nullptr || out == nullptr ||
      spill_outcome == nullptr || target_note_pseudos == nullptr ||
      combine_priority_dead_regs == nullptr || pseudo_widest_mode == nullptr) {
    return;
  }
  auto is_alloc_hr = [&](int p) {
    const auto it = out->sideband.reg_renumber.find(p);
    return it != out->sideband.reg_renumber.end() && it->second >= 0 &&
           it->second < kFirstPseudoRegister;
  };
  absl::btree_set<int> reattached_set;
  for (int rp : spill_outcome->reconstructed_pseudos) {
    if (is_alloc_hr(rp)) reattached_set.insert(rp);
  }
  for (int rp : reattached_const_equiv) {
    if (is_alloc_hr(rp)) reattached_set.insert(rp);
  }
  if (reattached_set.empty()) return;
  absl::btree_set<int> all_used;
  auto mark_used = [&](int p) {
    if (p >= kFirstPseudoRegister) all_used.insert(p);
  };
  for (const auto& [p, _] : out->sideband.reg_renumber) mark_used(p);
  for (const auto& [p, _] : *pseudo_widest_mode) mark_used(p);
  for (int p : spill_outcome->reconstructed_pseudos) mark_used(p);
  for (int p : spill_outcome->phantom_pseudos) mark_used(p);
  for (const Zone3SpillPseudo& z3 : spill_outcome->zone3_spill_pseudos) mark_used(z3.pseudo);
  for (const RtlSpillSlotInfo& slot : out->sideband.spill_slots) {
    mark_used(slot.recovered_pseudo_regno);
  }
  for (int p : *target_note_pseudos) mark_used(p);
  for (int p : *combine_priority_dead_regs) mark_used(p);
  std::vector<int> alloc_first_order;
  absl::btree_set<int> alloc_seen;
  absl::btree_map<int, RtlMachineMode> remapped_modes;
  auto visit_expr = [&](const RtlExpr& expr) {
    expr.Visit([&](const RtlExpr& n) {
      if (!n.IsPseudoReg()) return;
      const int p = n.RegNo();
      all_used.insert(p);
      if (is_alloc_hr(p) && alloc_seen.insert(p).second) alloc_first_order.push_back(p);
      if (reattached_set.contains(p)) {
        auto [it, ins] = remapped_modes.try_emplace(p, n.mode);
        if (!ins && MipsModeByteSize(n.mode) > MipsModeByteSize(it->second)) it->second = n.mode;
      }
    });
  };
  for (const auto& blk_insns : *all_parsed_blocks) {
    for (const RtlPatternAndNotes& insn : blk_insns) {
      visit_expr(insn.pattern);
      for (const RtlRegNote& note : insn.reg_notes) visit_expr(note.datum);
      for (const RtlExpr& fu : insn.call_fusage) visit_expr(fu);
    }
  }
  absl::btree_map<int, int> remap;
  for (size_t i = 0; i < alloc_first_order.size(); ++i) {
    const int rp = alloc_first_order[i];
    if (!reattached_set.contains(rp)) continue;
    int lo = kFirstPseudoRegister - 1;
    for (size_t j = i; j-- > 0;) {
      const int prev = alloc_first_order[j];
      if (!reattached_set.contains(prev)) {
        lo = prev;
        break;
      }
      if (const auto mit = remap.find(prev); mit != remap.end()) {
        lo = mit->second;
        break;
      }
    }
    int hi = rp;
    for (size_t j = i + 1; j < alloc_first_order.size(); ++j) {
      if (!reattached_set.contains(alloc_first_order[j])) {
        hi = std::min(hi, alloc_first_order[j]);
        break;
      }
    }
    for (int g = std::max(kFirstPseudoRegister + 4, lo + 1); g < hi; ++g) {
      if (all_used.insert(g).second) {
        remap[rp] = g;
        break;
      }
    }
  }
  // Mirrors `reload1.c:657-658, 2309, 3470-3508` (`alter_reg` /
  // `spill_hard_reg`): Pass 1 (`reload1.c:657-658`) assigns stack slots for
  // unallocated (`!is_alloc_hr`) pseudos strictly before Pass 2
  // (`spill_hard_reg`, `reload1.c:3470-3508`) re-spills allocated
  // (`is_alloc_hr`) pseudos, so ascending regno monotonicity only constrains
  // Pass-2 `is_alloc_hr` reconstructed pseudos.
  std::vector<int> sorted_reconstructed(spill_outcome->reconstructed_pseudos.begin(),
                                        spill_outcome->reconstructed_pseudos.end());
  std::sort(sorted_reconstructed.begin(), sorted_reconstructed.end());
  int prev_reconstructed_regno = -1;
  for (int rp : sorted_reconstructed) {
    if (!is_alloc_hr(rp)) continue;
    const auto it = remap.find(rp);
    int mapped = (it != remap.end()) ? it->second : rp;
    if (mapped <= prev_reconstructed_regno) {
      remap.erase(rp);
      mapped = rp;
    }
    prev_reconstructed_regno = mapped;
  }
  if (remap.empty()) return;
  auto map_regno = [&](int p) {
    const auto it = remap.find(p);
    return (it != remap.end()) ? it->second : p;
  };
  for (auto& blk_insns : *all_parsed_blocks) {
    for (RtlPatternAndNotes& insn : blk_insns) {
      insn.RewriteRegs([&](RtlExpr& reg) {
        if (reg.IsPseudoReg()) reg.SetRegNo(map_regno(reg.RegNo()));
      });
    }
  }
  auto move_key = [](auto* m, int old_k, int new_k) {
    const auto it = m->find(old_k);
    if (it == m->end()) return false;
    auto val = it->second;
    m->erase(it);
    m->emplace(new_k, std::move(val));
    return true;
  };
  for (const auto& [old_p, new_p] : remap) {
    move_key(&out->sideband.reg_renumber, old_p, new_p);
    if (!move_key(pseudo_widest_mode, old_p, new_p)) {
      if (const auto rmit = remapped_modes.find(old_p); rmit != remapped_modes.end()) {
        pseudo_widest_mode->emplace(new_p, rmit->second);
      }
    }
    for (auto* s :
         {target_note_pseudos, combine_priority_dead_regs, &spill_outcome->reconstructed_pseudos}) {
      if (s->erase(old_p) > 0) s->insert(new_p);
    }
  }
  for (RtlSpillSlotInfo& slot : out->sideband.spill_slots) {
    slot.recovered_pseudo_regno = map_regno(slot.recovered_pseudo_regno);
  }
  absl::btree_set<int> next_ptrs;
  for (int p : out->sideband.pointer_regnos) next_ptrs.insert(map_regno(p));
  out->sideband.pointer_regnos.assign(next_ptrs.begin(), next_ptrs.end());
}

// Mirrors `combine.c:55-58` + `reload1.c:3606` (`order_regs_for_reload`): after
// `FinalizePreReloadLivenessAndSideband` recomputes static `reg_n_refs`, lift
// an occupant pseudo on each tie-blocking non-spill hard register `hr` in
// `min_combine_hr_uses` so `hard_reg_n_uses[hr] >= min_uses`.
void ApplyCombineStaleRefMinHardRegUses(
    const absl::btree_map<int, int>& min_combine_hr_uses, const MipsReloadFrameLayout& layout,
    const absl::flat_hash_map<int, RtlMachineMode>& pseudo_widest_mode, RtlControlFlowGraph* out) {
  if (min_combine_hr_uses.empty() || out == nullptr) {
    return;
  }
  for (const auto& [target_hr, min_uses] : min_combine_hr_uses) {
    int cur_uses = 0;
    int best_p = -1;
    int best_nw = kFirstPseudoRegister;
    for (const auto& [p, hr] : out->sideband.reg_renumber) {
      if (p < kFirstPseudoRegister || hr < 0 || hr >= kFirstPseudoRegister) {
        continue;
      }
      const auto rit = out->sideband.reg_n_refs.find(p);
      if (rit == out->sideband.reg_n_refs.end() || rit->second <= 0) {
        continue;
      }
      const auto mit = pseudo_widest_mode.find(p);
      const RtlMachineMode pm =
          (mit != pseudo_widest_mode.end()) ? mit->second : RtlMachineMode::kSI;
      const int nw = std::max(1, MipsHardRegNregs(hr, pm, layout.gp64, layout.fp64));
      if (target_hr < hr || target_hr >= hr + nw) {
        continue;
      }
      cur_uses += rit->second;
      if (best_p < 0 || nw < best_nw || (nw == best_nw && p < best_p)) {
        best_p = p;
        best_nw = nw;
      }
    }
    if (best_p >= 0 && cur_uses < min_uses) {
      out->sideband.reg_n_refs[best_p] += (min_uses - cur_uses);
    }
  }
}

void SerializeParsedBlocksAndPruneScratchPseudos(
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks,
    const absl::flat_hash_set<int>& folded_scratch_pseudos, RtlControlFlowGraph* out) {
  absl::btree_set<int> remaining_pseudos;
  for (size_t b = 0; b < out->rpo_blocks.size(); ++b) {
    RtlBasicBlock& blk = out->rpo_blocks[b];
    const std::vector<RtlPatternAndNotes>& parsed_insns = all_parsed_blocks[b];

    blk.instructions.clear();
    blk.instructions.reserve(parsed_insns.size());
    for (const RtlPatternAndNotes& insn : parsed_insns) {
      auto collect_remaining = [&](const RtlExpr& node) {
        if (node.IsPseudoReg()) {
          remaining_pseudos.insert(node.RegNo());
        }
      };
      insn.pattern.Visit(collect_remaining);
      for (const RtlRegNote& note : insn.reg_notes) {
        note.datum.Visit(collect_remaining);
      }
      const bool is_top_call = insn.pattern.op != RtlOp::kSequence && IsCallPattern(insn.pattern);
      blk.instructions.push_back(FormatGccPrintRtlPatternAndNotes(
          insn.pattern, is_top_call ? absl::Span<const RtlRegNote>{} : insn.reg_notes,
          insn.bracketed_notes, /*call_fusage=*/{}));
    }
    blk.SyncRtlInsnsFromInstructions();
    for (size_t i = 0; i < blk.rtl_insns.size() && i < parsed_insns.size(); ++i) {
      if (parsed_insns[i].has_explicit_call_fusage && !blk.rtl_insns[i].has_explicit_call_fusage) {
        blk.rtl_insns[i].has_explicit_call_fusage = true;
        blk.rtl_insns[i].call_fusage = parsed_insns[i].call_fusage;
      }
    }
  }

  // Prune any folded reload scratch pseudos that have zero remaining references.
  for (int scratch_p : folded_scratch_pseudos) {
    if (!remaining_pseudos.contains(scratch_p)) {
      out->sideband.reg_renumber.erase(scratch_p);
    }
  }
}

void RecordReconstructedSpillSlotsInSideband(
    const absl::flat_hash_set<int>& reconstructed_pseudos,
    const absl::flat_hash_map<int, RtlMachineMode>& pseudo_widest_mode, RtlControlFlowGraph* out) {
  if (reconstructed_pseudos.empty()) {
    return;
  }
  absl::btree_set<int> existing_slot_pseudos;
  for (const RtlSpillSlotInfo& slot : out->sideband.spill_slots) {
    existing_slot_pseudos.insert(slot.recovered_pseudo_regno);
  }
  absl::btree_set<int> sorted_reconstructed(reconstructed_pseudos.begin(),
                                            reconstructed_pseudos.end());
  for (int p : sorted_reconstructed) {
    if (existing_slot_pseudos.insert(p).second) {
      const auto mit = pseudo_widest_mode.find(p);
      const RtlMachineMode pm =
          (mit != pseudo_widest_mode.end()) ? mit->second : RtlMachineMode::kSI;
      out->sideband.spill_slots.push_back(RtlSpillSlotInfo{
          .frame_offset = 0,
          .byte_size = MipsModeByteSize(pm),
          .recovered_pseudo_regno = p,
          .mode = pm,
      });
    }
  }
}

}  // namespace

absl::StatusOr<RtlControlFlowGraph> InvertReload(const RtlControlFlowGraph& reload_cfg) {
  CompilationProfile default_profile;
  default_profile.optimize_level = 2;
  default_profile.c_flags = {"-O2"};
  return InvertReload(reload_cfg, default_profile);
}

absl::StatusOr<RtlControlFlowGraph> InvertReload(
    const RtlControlFlowGraph& reload_cfg, const CompilationProfile& profile,
    absl::btree_map<int, int>* restored_md_post_reload_gprs) {
  if (restored_md_post_reload_gprs != nullptr) {
    restored_md_post_reload_gprs->clear();
  }
  if (reload_cfg.rpo_blocks.empty()) {
    return absl::InvalidArgumentError("InvertReload: input CFG has no basic blocks");
  }

  const size_t num_blocks = reload_cfg.rpo_blocks.size();
  for (size_t b = 0; b < num_blocks; ++b) {
    const RtlBasicBlock& blk = reload_cfg.rpo_blocks[b];
    for (size_t succ : blk.successors) {
      if (succ >= num_blocks) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "InvertReload: block %zu has out-of-bounds successor %zu (num_blocks=%zu)", b, succ,
            num_blocks));
      }
    }
    for (size_t target : blk.addr_vec_targets) {
      if (target >= num_blocks) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "InvertReload: block %zu has out-of-bounds addr_vec target %zu (num_blocks=%zu)", b,
            target, num_blocks));
      }
    }
  }

  for (const auto& [regno, hard_reg] : reload_cfg.sideband.reg_renumber) {
    if (regno < kFirstPseudoRegister || hard_reg < -1 || hard_reg >= kFirstPseudoRegister) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "InvertReload: invalid sideband reg_renumber entry (%d -> %d)", regno, hard_reg));
    }
  }
  for (const auto& [regno, _] : reload_cfg.sideband.reg_n_refs) {
    if (regno < 0) {
      return absl::InvalidArgumentError(
          absl::StrFormat("InvertReload: negative regno %d in sideband reg_n_refs", regno));
    }
  }
  for (const auto& [regno, _] : reload_cfg.sideband.reg_n_sets) {
    if (regno < 0) {
      return absl::InvalidArgumentError(
          absl::StrFormat("InvertReload: negative regno %d in sideband reg_n_sets", regno));
    }
  }
  for (const auto& [regno, _] : reload_cfg.sideband.reg_n_deaths) {
    if (regno < 0) {
      return absl::InvalidArgumentError(
          absl::StrFormat("InvertReload: negative regno %d in sideband reg_n_deaths", regno));
    }
  }
  for (const auto& [regno, _] : reload_cfg.sideband.reg_live_length) {
    if (regno < 0) {
      return absl::InvalidArgumentError(
          absl::StrFormat("InvertReload: negative regno %d in sideband reg_live_length", regno));
    }
  }
  for (const auto& [regno, _] : reload_cfg.sideband.reg_n_calls_crossed) {
    if (regno < 0) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "InvertReload: negative regno %d in sideband reg_n_calls_crossed", regno));
    }
  }
  if (reload_cfg.sideband.frame_size_bytes < 0) {
    return absl::InvalidArgumentError(absl::StrFormat("InvertReload: negative frame_size_bytes %d",
                                                      reload_cfg.sideband.frame_size_bytes));
  }

  RtlControlFlowGraph out = reload_cfg;
  out.pass = RtlPassKind::kLreg;

  std::vector<std::vector<RtlPatternAndNotes>> all_parsed_blocks(out.rpo_blocks.size());
  absl::flat_hash_set<int> referenced_pseudos;
  absl::flat_hash_map<int, RtlMachineMode> pseudo_widest_mode;
  int max_existing_regno = std::max(kFirstPseudoRegister - 1, out.sideband.max_regno - 1);
  for (const auto& [r, _] : out.sideband.reg_renumber) {
    max_existing_regno = std::max(max_existing_regno, r);
  }

  for (size_t b = 0; b < out.rpo_blocks.size(); ++b) {
    const RtlBasicBlock& blk = out.rpo_blocks[b];
    std::vector<RtlPatternAndNotes>& parsed_insns = all_parsed_blocks[b];
    parsed_insns.reserve(blk.instructions.size());

    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      absl::StatusOr<RtlPatternAndNotes> parsed = ParsePatternAndNotes(blk.instructions[i]);
      if (!parsed.ok()) {
        return absl::InvalidArgumentError(
            absl::StrFormat("InvertReload: failed to parse instruction %zu in block %zu: %s", i, b,
                            parsed.status().message()));
      }
      if (parsed->pattern.op == RtlOp::kNil || parsed->pattern.op == RtlOp::kUnknown) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "InvertReload: invalid pattern opcode at instruction %zu in block %zu", i, b));
      }
      if (i < blk.rtl_insns.size() && blk.rtl_insns[i].has_explicit_call_fusage &&
          !parsed->has_explicit_call_fusage) {
        parsed->has_explicit_call_fusage = true;
        parsed->call_fusage = blk.rtl_insns[i].call_fusage;
      }
      if (absl::Status st = ValidateRtlExprRegisters(parsed->pattern); !st.ok()) {
        return st;
      }
      for (const RtlRegNote& note : parsed->reg_notes) {
        if (absl::Status st = ValidateRtlExprRegisters(note.datum); !st.ok()) {
          return st;
        }
      }
      for (const RtlExpr& fu : parsed->call_fusage) {
        if (absl::Status st = ValidateRtlExprRegisters(fu); !st.ok()) {
          return st;
        }
      }

      auto record_reg = [&](const RtlExpr& node) {
        if (node.IsPseudoReg()) {
          const int p = node.RegNo();
          referenced_pseudos.insert(p);
          max_existing_regno = std::max(max_existing_regno, p);
          auto it = pseudo_widest_mode.find(p);
          if (it == pseudo_widest_mode.end() ||
              MipsModeByteSize(node.mode) > MipsModeByteSize(it->second)) {
            pseudo_widest_mode[p] = node.mode;
          }
        }
      };
      parsed->pattern.Visit(record_reg);
      for (const RtlRegNote& note : parsed->reg_notes) {
        note.datum.Visit(record_reg);
      }
      parsed_insns.push_back(*std::move(parsed));
    }
  }

  const ParsedCompilerFlags parsed_flags = ParseCompilationProfileFlags(profile);
  MipsReloadFrameLayout layout = ComputeMipsReloadFrameLayout(
      reload_cfg, profile, parsed_flags, all_parsed_blocks, pseudo_widest_mode);

  absl::flat_hash_set<int> reversed_reload_regs;
  absl::flat_hash_set<int> proven_spill_regs;
  absl::flat_hash_set<int> folded_scratch_pseudos;
  absl::flat_hash_set<int> target_note_pseudos;

  // Step 1: Reverse large-frame (`|offset| >= 32768`) stack-offset address and
  // `addsi3` constant reloads so all stack offsets are directly visible as
  // `(plus:SI (reg:SI to_reg) (const_int off))`.
  {
    const absl::flat_hash_map<int, PseudoUseSummary> pre_summaries =
        BuildPseudoUseSummaries(all_parsed_blocks);
    for (size_t b = 0; b < all_parsed_blocks.size(); ++b) {
      ReverseLargeStackOffsetReloadsInBlock(b, layout.elim_to_reg, layout.gp64, layout.fp64,
                                            out.sideband.reg_renumber, pre_summaries,
                                            &all_parsed_blocks[b], &reversed_reload_regs,
                                            &proven_spill_regs, &folded_scratch_pseudos);
    }
  }

  // Record whether any `MEM` in the CFG accesses incoming stack arguments
  // (`offset >= post_reload_tsize`) after folding large-offset reloads.
  for (const auto& blk_insns : all_parsed_blocks) {
    for (const RtlPatternAndNotes& insn : blk_insns) {
      insn.pattern.Visit([&](const RtlExpr& node) {
        if (node.op == RtlOp::kMem && node.children.size() == 1) {
          std::optional<int64_t> off = ExtractElimToRegOffset(node.children[0], layout.elim_to_reg);
          if (off.has_value() && *off >= layout.post_reload_tsize) {
            layout.has_incoming_arg_mem_access = true;
          }
        }
      });
    }
  }

  // Step 2: Reverse `caller-save` save/restore pairs and unify call-split
  // `InvertAlterReg` pseudos across calls, using pure RTL cross-call liveness
  // of existing allocated pseudos.
  absl::flat_hash_set<int> rtl_cross_call_hrs;
  if (!referenced_pseudos.empty() && parsed_flags.opt_level > 0 && parsed_flags.flag_caller_saves) {
    RtlControlFlowGraph pre_cs_probe = out;
    ReconstructRtlLiveness(&pre_cs_probe, profile,
                           RtlLivenessOptions{
                               .reload_completed = true,
                               .update_reg_notes = false,
                           });
    for (const auto& [regno, hard_reg] : out.sideband.reg_renumber) {
      if (regno >= kFirstPseudoRegister && hard_reg >= 0 && hard_reg < kFirstPseudoRegister) {
        auto calls_it = pre_cs_probe.sideband.reg_n_calls_crossed.find(regno);
        if (calls_it != pre_cs_probe.sideband.reg_n_calls_crossed.end() && calls_it->second > 0) {
          auto mode_it = pseudo_widest_mode.find(regno);
          const RtlMachineMode mode =
              (mode_it != pseudo_widest_mode.end()) ? mode_it->second : RtlMachineMode::kSI;
          const int nregs = std::max(1, MipsHardRegNregs(hard_reg, mode, layout.gp64, layout.fp64));
          for (int k = 0; k < nregs; ++k) {
            if (IsMipsCallerSavableHardReg(hard_reg + k)) {
              rtl_cross_call_hrs.insert(hard_reg + k);
            }
          }
        }
      }
    }
  }

  const CallerSaveReversalOutcome cs_outcome = ReverseCallerSaveAcrossCfg(
      parsed_flags, layout, out.sideband.frame_pointer_needed, out.sideband.frame_size_bytes,
      rtl_cross_call_hrs, &max_existing_regno, &pseudo_widest_mode, &all_parsed_blocks,
      &out.sideband.reg_renumber);
  target_note_pseudos.insert(cs_outcome.unified_pseudos.begin(), cs_outcome.unified_pseudos.end());
  for (int u_p : cs_outcome.unified_pseudos) {
    max_existing_regno = std::max(max_existing_regno, u_p);
  }

  // Step 3: Reverse `global=1` `alter_reg` spilled-pseudo stack slots and
  // fold input/output/inherited reloads.
  SpillReversalOutcome spill_outcome = ReconstructSpilledPseudosAcrossCfg(
      out.rpo_blocks, parsed_flags, layout, out.sideband.frame_pointer_needed,
      cs_outcome.pre_caller_save_top, cs_outcome.cs_slot_lo, cs_outcome.cs_slot_hi,
      &out.sideband.reg_renumber, &max_existing_regno, &all_parsed_blocks, &reversed_reload_regs,
      &proven_spill_regs, &folded_scratch_pseudos, &target_note_pseudos);
  out.sideband.max_regno = std::max(out.sideband.max_regno, max_existing_regno + 1);
  target_note_pseudos.insert(spill_outcome.reconstructed_pseudos.begin(),
                             spill_outcome.reconstructed_pseudos.end());

  if (cs_outcome.stripped_any || !spill_outcome.reconstructed_pseudos.empty() ||
      !spill_outcome.phantom_pseudos.empty()) {
    out.sideband.frame_size_bytes = static_cast<int>(
        std::max<int64_t>(0, spill_outcome.pre_reload_frame_top - layout.starting_frame_offset));
  }

  if (parsed_flags.opt_level == 0) {
    if (!layout.gp64) {
      FoldO0DiZeroMemStoreReloads(layout, &all_parsed_blocks, &out, &reversed_reload_regs,
                                  &folded_scratch_pseudos);
    }
    FoldO0UnallocatedPseudoReloads(layout, &max_existing_regno, &all_parsed_blocks, &out,
                                   &reversed_reload_regs, &proven_spill_regs,
                                   &folded_scratch_pseudos, &spill_outcome.reconstructed_pseudos);
  }

  // Step 3b: Reverse register-class constraint reloads (`=x` `HI:LO` output
  // reloads on `mulsidi3`/`umulsidi3` and `"f"` FPR reloads for GPR/spilled
  // `SFmode`/`DFmode` operands).
  absl::flat_hash_set<int> combine_priority_dead_regs;
  ReverseRegisterConstraintReloadsAcrossCfg(
      out.rpo_blocks, parsed_flags.opt_level, layout.gp64, layout.fp64,
      out.sideband.frame_pointer_needed, &out.sideband.reg_renumber, &all_parsed_blocks,
      &reversed_reload_regs, &proven_spill_regs, &folded_scratch_pseudos, &target_note_pseudos,
      &combine_priority_dead_regs);

  // Step 4: Reverse `PARALLEL` earlyclobber `CLOBBER` output reloads.
  {
    const absl::flat_hash_map<int, PseudoUseSummary> par_summaries =
        BuildPseudoUseSummaries(all_parsed_blocks);
    absl::flat_hash_map<int, int> par_unify_map;
    for (size_t b = 0; b < all_parsed_blocks.size(); ++b) {
      ReverseParallelClobberOutputReloads(
          all_parsed_blocks, out.rpo_blocks, b, &all_parsed_blocks[b], parsed_flags.opt_level,
          layout.gp64, layout.fp64, &out.sideband.reg_renumber, &max_existing_regno, par_summaries,
          &reversed_reload_regs, &proven_spill_regs, &folded_scratch_pseudos, &par_unify_map,
          &target_note_pseudos);
    }
    out.sideband.max_regno = std::max(out.sideband.max_regno, max_existing_regno + 1);
    if (!par_unify_map.empty()) {
      auto resolve_par = [&](int p) {
        int cur = p;
        while (par_unify_map.contains(cur) && par_unify_map[cur] != cur) {
          cur = par_unify_map[cur];
        }
        return cur;
      };
      for (auto& blk_insns : all_parsed_blocks) {
        for (RtlPatternAndNotes& insn : blk_insns) {
          insn.RewriteRegs([&](RtlExpr& reg) {
            if (reg.IsPseudoReg() && par_unify_map.contains(reg.RegNo())) {
              reg.SetRegNo(resolve_par(reg.RegNo()));
            }
          });
        }
      }
      for (const auto& [dead_p, _] : par_unify_map) {
        out.sideband.reg_renumber.erase(dead_p);
      }
    }
  }

  if (parsed_flags.opt_level == 0) {
    FoldO0UnallocatedPseudoReloads(layout, &max_existing_regno, &all_parsed_blocks, &out,
                                   &reversed_reload_regs, &proven_spill_regs,
                                   &folded_scratch_pseudos, &spill_outcome.reconstructed_pseudos);
    // Fold `-O0` 32-bit `DImode` zero-to-`MEM` input reloads before
    // `FoldSpilledRegEquivReloads` so hard-reg zero reload pairs are not
    // misclassified as spilled `REG_EQUIV (const_int 0)` pseudos
    // (`toplev.c:2969-2977, 3079-3083`).
    if (!layout.gp64) {
      FoldO0DiZeroMemStoreReloads(layout, &all_parsed_blocks, &out, &reversed_reload_regs,
                                  &folded_scratch_pseudos);
    }
  }

  FoldSpilledConstDoubleReloads(parsed_flags.opt_level, layout, proven_spill_regs,
                                &max_existing_regno, &out, &all_parsed_blocks,
                                &folded_scratch_pseudos, &target_note_pseudos);

  absl::btree_map<size_t, absl::btree_set<int>> reconstructed_equiv_by_block;
  absl::btree_set<size_t> delete_output_blocks;
  absl::btree_set<int> reclaimed_delete_output_hrs;
  absl::btree_set<int> actually_reclaimed_delete_output_hrs;
  absl::btree_map<int, int> unreclaimed_will_spill_hr_max_bytes;
  absl::btree_map<std::string, std::pair<RtlExpr, RtlExpr>> reconstructed_incoming_arg_mems;
  FoldSpilledRegEquivReloads(
      reload_cfg, parsed_flags.opt_level, layout, out.sideband.frame_pointer_needed,
      &proven_spill_regs, &max_existing_regno, &out, &all_parsed_blocks, &reversed_reload_regs,
      &folded_scratch_pseudos, &target_note_pseudos, &spill_outcome, &reconstructed_equiv_by_block,
      &delete_output_blocks, &reconstructed_incoming_arg_mems);

  absl::btree_set<int> proven_di_spill_pairs = CollectProvenDiSpillPairs(
      reload_cfg, layout, proven_spill_regs, folded_scratch_pseudos, all_parsed_blocks);
  RestoreFindEquivRegInheritedMemEquivReloads(parsed_flags.opt_level, layout, proven_spill_regs,
                                              proven_di_spill_pairs, &all_parsed_blocks, &out,
                                              &target_note_pseudos);
  if (!reconstructed_incoming_arg_mems.empty()) {
    const absl::flat_hash_map<int, PseudoUseSummary> entry_arg_summaries =
        BuildPseudoUseSummaries(all_parsed_blocks);
    FoldEntryEquivMemOutputAndDirectReloads(parsed_flags.opt_level, layout, entry_arg_summaries,
                                            reconstructed_incoming_arg_mems, &all_parsed_blocks,
                                            &out, &proven_spill_regs, &reversed_reload_regs,
                                            &folded_scratch_pseudos, &target_note_pseudos);
  }

  ReclaimDeleteOutputReloadTrailingPhantoms(
      parsed_flags.opt_level, layout, proven_spill_regs, delete_output_blocks, all_parsed_blocks,
      &out.sideband.reg_renumber, &out.sideband.frame_size_bytes, &spill_outcome,
      &reclaimed_delete_output_hrs, &unreclaimed_will_spill_hr_max_bytes,
      &actually_reclaimed_delete_output_hrs);

  absl::btree_set<size_t> reclaimed_orphan_blocks;
  absl::btree_set<int> reclaimed_orphan_pseudos;
  CleanupReversedReloadRegsExplicitUses(
      layout, proven_spill_regs, &max_existing_regno, &out, &all_parsed_blocks, &pseudo_widest_mode,
      &target_note_pseudos, &reclaimed_orphan_blocks, &reclaimed_orphan_pseudos);
  proven_di_spill_pairs = CollectProvenDiSpillPairs(reload_cfg, layout, proven_spill_regs,
                                                    folded_scratch_pseudos, all_parsed_blocks);
  if (!reclaimed_orphan_pseudos.empty() || !spill_outcome.self_reused_output_orphans.empty()) {
    absl::btree_set<int> all_reclaimed_orphans = reclaimed_orphan_pseudos;
    all_reclaimed_orphans.insert(spill_outcome.self_reused_output_orphans.begin(),
                                 spill_outcome.self_reused_output_orphans.end());
    UnallocateOrphanDeleteOutputReloadPseudos(
        parsed_flags.opt_level, layout, proven_spill_regs, proven_di_spill_pairs,
        all_reclaimed_orphans, &all_parsed_blocks, &out, &spill_outcome, &target_note_pseudos,
        /*reg_equiv_only=*/true);
  }
  if (!reclaimed_orphan_blocks.empty()) {
    delete_output_blocks.insert(reclaimed_orphan_blocks.begin(), reclaimed_orphan_blocks.end());
  }

  AssignZone3SpillLoopPseudoHardRegs(
      layout, spill_outcome.zone3_spill_pseudos, proven_spill_regs, folded_scratch_pseudos,
      &max_existing_regno, &all_parsed_blocks, &out, &pseudo_widest_mode, &target_note_pseudos);

  absl::btree_map<int, PriorClobberEvacBudget> prior_clobber_evac_budget;
  AttachDisjointTailSpillToDeleteOutputSpillReg(
      parsed_flags.opt_level, layout, proven_spill_regs, proven_di_spill_pairs,
      actually_reclaimed_delete_output_hrs, &max_existing_regno, &spill_outcome, &all_parsed_blocks,
      &folded_scratch_pseudos, &target_note_pseudos, &combine_priority_dead_regs,
      &pseudo_widest_mode, &reconstructed_equiv_by_block, &prior_clobber_evac_budget, &out);

  // At `-O0` (`local-alloc` skipped, `toplev.c:3048-3053, 3079-3083`), and at `-O1+` for
  // spilled `match_scratch` clobbers (`reload1.c:3509-3531, 6257`),
  // `movstrsi_internal*`, `fix_trunc*`, `ffs*`, and `mul*`/`div*`/`mod*`
  // `PARALLEL` patterns in `mips.md` enter `reload` with `(clobber (scratch:...))`
  // operands that `subst_reloads` replaces in-place with allocated hard
  // registers.
  const size_t spill_regs_before_scratch = proven_spill_regs.size();
  RestoreParallelScratchClobbers(parsed_flags.opt_level, &proven_spill_regs, layout,
                                 &max_existing_regno, &spill_outcome, &all_parsed_blocks, &out,
                                 &reversed_reload_regs, &folded_scratch_pseudos,
                                 &target_note_pseudos);
  if ((proven_spill_regs.size() > spill_regs_before_scratch &&
       spill_outcome.unaccessed_top_slots > 0) ||
      (!reclaimed_orphan_blocks.empty() &&
       (spill_outcome.trailing_phantom_count > 0 || spill_outcome.unaccessed_top_slots > 0))) {
    ReclaimDeleteOutputReloadTrailingPhantoms(
        parsed_flags.opt_level, layout, proven_spill_regs, delete_output_blocks, all_parsed_blocks,
        &out.sideband.reg_renumber, &out.sideband.frame_size_bytes, &spill_outcome,
        &reclaimed_delete_output_hrs);
  }

  // Restore stack-spilled single-MD pseudos (`spill_hard_reg(64/65)` ->
  // `retry_global_alloc` stack spill) before `RestoreTailSpilledHardRegOccupants`
  // so tail GPR spill re-attachment targets the true GPR spill occupant rather
  // than stealing the higher-regno `MD` spill pseudo.
  RestoreSpilledSingleMdRegRenumber(parsed_flags.opt_level, layout.gp64, layout.fp64,
                                    proven_spill_regs, spill_outcome.reconstructed_pseudos,
                                    spill_outcome.phantom_pseudos, all_parsed_blocks,
                                    &out.sideband.reg_renumber, /*spilled_only=*/true);

  absl::btree_map<int, int> min_combine_hr_uses;
  RestoreTailSpilledHardRegOccupants(
      parsed_flags.opt_level, layout, proven_di_spill_pairs, &max_existing_regno, &spill_outcome,
      &proven_spill_regs, &reversed_reload_regs, &all_parsed_blocks, &out, &min_combine_hr_uses);
  ReclaimInteriorSpillSlotPhantomsAfterTailRestore(
      parsed_flags.opt_level, unreclaimed_will_spill_hr_max_bytes, all_parsed_blocks,
      out.sideband.reg_renumber, &spill_outcome);

  absl::btree_set<int> reattached_const_equiv;
  RestoreSpilledRegEquivSpillRegOccupants(parsed_flags.opt_level, layout, proven_spill_regs,
                                          spill_outcome, &all_parsed_blocks,
                                          &reattached_const_equiv, &out);

  CanonicalizeReattachedAllocatedPseudoRegnos(
      parsed_flags.opt_level, reattached_const_equiv, &all_parsed_blocks, &out, &spill_outcome,
      &target_note_pseudos, &combine_priority_dead_regs, &pseudo_widest_mode);

  // Step 5: Reverse 3-region stack address elimination (`$sp` outgoing args,
  // `$fp` local frame, and `(reg:SI 0 argp)` incoming/homed caller args).
  bool restored_any_fp = false;

  for (size_t b = 0; b < out.rpo_blocks.size(); ++b) {
    std::vector<RtlPatternAndNotes>& parsed_insns = all_parsed_blocks[b];

    for (RtlPatternAndNotes& insn : parsed_insns) {
      if (!ShouldSkipStackAddressUneliminationForInsn(insn.pattern,
                                                      out.sideband.frame_pointer_needed)) {
        if (ReverseEliminateRegsInExpr(&insn.pattern, /*inside_mem=*/false,
                                       out.sideband.frame_pointer_needed, out.sideband.is_variadic,
                                       layout, &restored_any_fp)) {
          // In `reload1.c:reload_as_needed` (lines 3836-3847), `(use (mem ...))`
          // and `(clobber (mem ...))` have `XEXP(MEM, 0)` eliminated in-place
          // before `eliminate_regs_in_insn(insn, 1)` is called, so `val == 0`
          // and `REG_NOTES(insn)` are not rewritten by `eliminate_regs_in_insn`.
          if (insn.pattern.op != RtlOp::kUse && insn.pattern.op != RtlOp::kClobber) {
            for (RtlRegNote& note : insn.reg_notes) {
              ReverseEliminateRegsInExpr(&note.datum, /*inside_mem=*/false,
                                         out.sideband.frame_pointer_needed,
                                         out.sideband.is_variadic, layout, &restored_any_fp);
            }
          }
        }
      }
    }
  }

  if (parsed_flags.opt_level == 0) {
    FoldO0Mulsidi3TopStackSpills(layout, &max_existing_regno, &all_parsed_blocks, &out,
                                 &reversed_reload_regs, &folded_scratch_pseudos);
  }

  RestoreSpilledSingleMdRegRenumber(
      parsed_flags.opt_level, layout.gp64, layout.fp64, proven_spill_regs,
      spill_outcome.reconstructed_pseudos, spill_outcome.phantom_pseudos, all_parsed_blocks,
      &out.sideband.reg_renumber, /*spilled_only=*/false, restored_md_post_reload_gprs);

  SerializeParsedBlocksAndPruneScratchPseudos(all_parsed_blocks, folded_scratch_pseudos, &out);

  // Step 6: Recompute pre-reload RTL liveness, refresh managed `REG_NOTES`,
  // finalize sideband statistics, and prune all `reload()`-added
  // `regs_ever_live` entries (`mark_home_live`, `mark_scratch_live`, and
  // reload spill/scratch hard regs).
  const int min_final_max_regno =
      (parsed_flags.opt_level == 0) ? kFirstPseudoRegister : reload_cfg.sideband.max_regno;
  FinalizePreReloadLivenessAndSideband(profile, min_final_max_regno, restored_any_fp,
                                       target_note_pseudos, combine_priority_dead_regs,
                                       spill_outcome.phantom_pseudos, &all_parsed_blocks, &out,
                                       &reversed_reload_regs);
  RestoreSpilledParallelClobberPseudosToLocalAlloc(parsed_flags, layout, proven_spill_regs,
                                                   proven_di_spill_pairs, prior_clobber_evac_budget,
                                                   all_parsed_blocks, &out);
  ApplyCombineStaleRefMinHardRegUses(min_combine_hr_uses, layout, pseudo_widest_mode, &out);
  RestoreRetryRelocatedFprPseudosInGprs(parsed_flags, layout, proven_spill_regs, pseudo_widest_mode,
                                        all_parsed_blocks, &out);
  PruneReloadMarkedRegsEverLive(reload_cfg, all_parsed_blocks, reversed_reload_regs,
                                pseudo_widest_mode, layout, parsed_flags, &out);
  AlignReconstructedEquivDefsForSched1(profile, parsed_flags, reconstructed_equiv_by_block, &out);

  // Record recovered stack-spill pseudos in `sideband.spill_slots` so
  // downstream `InvertGlobalAlloc` distinguishes stack-spilled local-alloc
  // residents (`reg_allocno == -1`) from `retry_global_alloc`-relocated global
  // allocnos (`reg_allocno >= 0`, `reload1.c:3493-3499`).
  RecordReconstructedSpillSlotsInSideband(spill_outcome.reconstructed_pseudos, pseudo_widest_mode,
                                          &out);

  return out;
}

}  // namespace rom_nom_nom::lifter
