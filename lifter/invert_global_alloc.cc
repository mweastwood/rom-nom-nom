#include "lifter/invert_global_alloc.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"
#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "core/compiler_flags.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "lifter/global_alloc_model.h"
#include "lifter/local_alloc_model.h"
#include "lifter/mips_reg_alloc_common.h"
#include "lifter/rtl_liveness.h"

namespace rom_nom_nom::lifter {
namespace {

// Recursively validates all `(reg ...)` nodes in `expr` and updates `max_regno`.
absl::Status ValidateRtlExprRegisters(const RtlExpr& expr, int* max_regno) {
  if (expr.op == RtlOp::kReg) {
    if (expr.int_val < 0) {
      return absl::InvalidArgumentError(
          absl::StrFormat("InvertGlobalAlloc: invalid negative register number %d", expr.int_val));
    }
    if (max_regno != nullptr && !expr.IsArgPointerReg()) {
      *max_regno = std::max(*max_regno, expr.RegNo() + 1);
    }
  }
  for (const RtlExpr& child : expr.children) {
    if (absl::Status st = ValidateRtlExprRegisters(child, max_regno); !st.ok()) {
      return st;
    }
  }
  return absl::OkStatus();
}

int MinLiveLengthForDensityCap(int refs, double max_density) {
  if (max_density <= 0.0 || refs <= 0) {
    return 1;
  }
  int l_min = std::max(1, static_cast<int>(std::floor(static_cast<double>(refs) / max_density)));
  while (static_cast<double>(refs) / l_min > max_density) {
    ++l_min;
  }
  return l_min;
}

// Mirrors `global.c:1131-1136` (`find_reg` local-alloc eviction `tmp1 < tmp2`):
// returns the largest `live_length >= 1` such that `refs / live_length >
// min_density` (strict inequality), or `0` if impossible for `refs`.
int MaxLiveLengthForDensityFloor(int refs, double min_density) {
  if (min_density <= 0.0) {
    return std::numeric_limits<int>::max();
  }
  if (refs <= 0) {
    return 0;
  }
  int l_max = static_cast<int>(std::floor(static_cast<double>(refs) / min_density));
  while (l_max > 0 && static_cast<double>(refs) / l_max <= min_density) {
    --l_max;
  }
  return l_max;
}

// Computes the contiguous valid `[valid_lo, valid_hi]` range of `reg_n_refs`
// for fixed `live_length == orig_len` (`orig_len > 0`), preserving
// `CALLER_SAVE_PROFITABLE` parity (`global.c:1085`), local-eviction density
// cap/floor (`global.c:1115-1156`), and 32-bit signed `int` priority bounds
// (`global.c:589-608`, `allocno_compare`). Used under `flag_schedule_insns`
// (`sched.c:4911-4966`), where `sched1` unconditionally overwrites positive
// `reg_live_length[r]` while preserving `reg_n_refs[r]`.
bool ComputeValidLockedLengthRefBounds(int orig_refs, int orig_len, int size, int calls_crossed,
                                       bool preserve_cs_prof, double min_density,
                                       double max_density, bool lock_refs, int* valid_lo,
                                       int* valid_hi) {
  if (orig_len <= 0) {
    return false;
  }
  const int eff_size = std::max(1, size);
  const bool orig_cs_prof =
      preserve_cs_prof && calls_crossed > 0 && (4 * calls_crossed < orig_refs);
  int lo = lock_refs ? std::max(1, orig_refs) : 1;
  int hi =
      lock_refs ? std::max(1, orig_refs) : std::max({orig_refs * 64, 16384, 4 * calls_crossed + 8});
  if (preserve_cs_prof && calls_crossed > 0) {
    if (orig_cs_prof) {
      lo = std::max(lo, 4 * calls_crossed + 1);
    } else {
      hi = std::min(hi, 4 * calls_crossed);
    }
  }
  if (min_density > 0.0) {
    int dens_lo = std::max(1, static_cast<int>(std::floor(min_density * orig_len)) + 1);
    while (static_cast<double>(dens_lo) / orig_len <= min_density) {
      ++dens_lo;
    }
    lo = std::max(lo, dens_lo);
  }
  if (max_density > 0.0) {
    int dens_hi = static_cast<int>(std::floor(max_density * orig_len));
    while (dens_hi > 0 && static_cast<double>(dens_hi) / orig_len > max_density) {
      --dens_hi;
    }
    hi = std::min(hi, dens_hi);
  }
  // Cap `hi` so `(double)(FloorLog2(r) * r) / orig_len * 10000.0 * eff_size`
  // stays safely below `INT_MAX` (`global.c:594-601`, `allocno_compare`).
  auto fits_int_priority = [&](int r) {
    const double val = (static_cast<double>(FloorLog2(r)) * r / orig_len) * 10000.0 * eff_size;
    return val <= 2.0e9;
  };
  if (lo > hi || !fits_int_priority(lo)) {
    return false;
  }
  if (!fits_int_priority(hi)) {
    int b_lo = lo;
    int b_hi = hi;
    while (b_lo < b_hi) {
      const int mid = b_lo + (b_hi - b_lo + 1) / 2;
      if (fits_int_priority(mid)) {
        b_lo = mid;
      } else {
        b_hi = mid - 1;
      }
    }
    hi = b_lo;
  }
  if (lo > hi) {
    return false;
  }
  *valid_lo = lo;
  *valid_hi = hi;
  return true;
}

// Mirrors `local-alloc.c:1049-1064` (`update_equiv_regs`): any pseudo defined
// by a single-set insn carrying a `REG_EQUIV` note has its non-negative
// `reg_live_length[regno]` doubled (`reg_live_length[regno] *= 2`), so valid
// `.08.lreg` positive live lengths for these pseudos must be even integers >= 2.
absl::btree_set<int> CollectRegEquivDoubledPseudos(
    const RtlControlFlowGraph& cfg, const ParsedGlobalAllocCfg* parsed_cache = nullptr) {
  absl::btree_set<int> out;
  auto inspect_pn = [&](const RtlPatternAndNotes& pn) {
    if (pn.pattern.op != RtlOp::kSet || pn.pattern.children.size() != 2 ||
        !pn.pattern.children[0].IsPseudoReg()) {
      return;
    }
    const bool has_equiv =
        std::any_of(pn.reg_notes.begin(), pn.reg_notes.end(),
                    [](const RtlRegNote& n) { return n.kind == RtlMachineMode::kRegEquiv; });
    if (has_equiv) {
      out.insert(pn.pattern.children[0].RegNo());
    }
  };
  if (parsed_cache != nullptr) {
    for (const ParsedGlobalAllocCfg::BlockInsns& blk : parsed_cache->blocks) {
      for (size_t i = 0; i < blk.out_insns.size(); ++i) {
        if (blk.out_valid[i]) {
          inspect_pn(blk.out_insns[i]);
        }
      }
    }
    return out;
  }
  for (const RtlBasicBlock& blk : cfg.rpo_blocks) {
    for (const std::string& insn_str : blk.instructions) {
      auto pn = ParsePatternAndNotes(insn_str);
      if (pn.ok()) {
        inspect_pn(*pn);
      }
    }
  }
  return out;
}

bool FindBestRefsAndLengthInPriorityRange(int orig_refs, int orig_len, int size, int calls_crossed,
                                          bool caller_saves, double min_density, double max_density,
                                          int min_pri, int max_pri, int* out_refs, int* out_len,
                                          bool lock_refs = false, bool lock_len = false,
                                          bool require_even_len = false) {
  if (min_pri > max_pri) {
    return false;
  }
  const auto len_parity_ok = [&](int len) {
    return !require_even_len || (len >= 2 && (len % 2) == 0);
  };
  const bool orig_cs_prof = caller_saves && calls_crossed > 0 && (4 * calls_crossed < orig_refs);
  const int orig_min_len = MinLiveLengthForDensityCap(orig_refs, max_density);
  const int orig_max_len = MaxLiveLengthForDensityFloor(orig_refs, min_density);
  const int cur_pri = ComputeAllocnoPriority(orig_refs, orig_len, size);
  if (orig_len >= orig_min_len && orig_len <= orig_max_len && len_parity_ok(orig_len) &&
      cur_pri >= min_pri && cur_pri <= max_pri) {
    *out_refs = orig_refs;
    *out_len = orig_len;
    return true;
  }

  if (lock_len && orig_len > 0 && len_parity_ok(orig_len)) {
    int lo = 0;
    int hi = 0;
    if (!ComputeValidLockedLengthRefBounds(orig_refs, orig_len, size, calls_crossed, caller_saves,
                                           min_density, max_density, lock_refs, &lo, &hi)) {
      return false;
    }
    if (ComputeAllocnoPriority(hi, orig_len, size) < min_pri ||
        ComputeAllocnoPriority(lo, orig_len, size) > max_pri) {
      return false;
    }
    // Find smallest `r` in `[lo, hi]` with priority `>= min_pri`.
    int r_lo = lo;
    int r_hi = hi;
    while (r_lo < r_hi) {
      const int mid = r_lo + (r_hi - r_lo) / 2;
      if (ComputeAllocnoPriority(mid, orig_len, size) >= min_pri) {
        r_hi = mid;
      } else {
        r_lo = mid + 1;
      }
    }
    const int first_ok = r_lo;
    if (ComputeAllocnoPriority(first_ok, orig_len, size) > max_pri) {
      return false;
    }
    // Find largest `r` in `[first_ok, hi]` with priority `<= max_pri`.
    r_lo = first_ok;
    r_hi = hi;
    while (r_lo < r_hi) {
      const int mid = r_lo + (r_hi - r_lo + 1) / 2;
      if (ComputeAllocnoPriority(mid, orig_len, size) <= max_pri) {
        r_lo = mid;
      } else {
        r_hi = mid - 1;
      }
    }
    const int last_ok = r_lo;
    *out_refs = std::clamp(orig_refs, first_ok, last_ok);
    *out_len = orig_len;
    return true;
  }

  const int r_min = lock_refs ? std::max(1, orig_refs) : 1;
  const int max_refs_search =
      lock_refs ? std::max(1, orig_refs) : std::max({orig_refs * 4, 64, 4 * calls_crossed + 8});
  const int len_step = require_even_len ? 2 : 1;

  int best_cost = std::numeric_limits<int>::max();
  bool found = false;
  for (int r = r_min; r <= max_refs_search; ++r) {
    if (caller_saves && calls_crossed > 0 && ((4 * calls_crossed < r) != orig_cs_prof)) {
      continue;
    }
    const int r_cost = 8 * std::abs(r - orig_refs);
    if (r_cost >= best_cost) {
      continue;
    }
    int min_len_r = MinLiveLengthForDensityCap(r, max_density);
    int max_len_floor_r = MaxLiveLengthForDensityFloor(r, min_density);
    if (require_even_len) {
      min_len_r = std::max(2, min_len_r + (min_len_r % 2));
      if (max_len_floor_r < std::numeric_limits<int>::max() && (max_len_floor_r % 2) != 0) {
        --max_len_floor_r;
      }
    }
    if (min_len_r > max_len_floor_r) {
      continue;
    }
    int max_len_search = std::min(max_len_floor_r, std::max({orig_len * 16, 8192, min_len_r + 64}));
    if (require_even_len && (max_len_search % 2) != 0) {
      --max_len_search;
    }
    if (min_len_r > max_len_search) {
      continue;
    }
    const double num = static_cast<double>(FloorLog2(r) * r) * 10000.0 * std::max(1, size);
    if (num == 0.0) {
      // `r == 1` produces priority `0` for all `len >= 1`.
      if (0 >= min_pri && 0 <= max_pri) {
        int l = std::clamp(orig_len, std::max(1, min_len_r), max_len_search);
        if (require_even_len && (l % 2) != 0) {
          l = (l + 1 <= max_len_search) ? (l + 1) : (l - 1);
        }
        const int cost = r_cost + std::abs(l - orig_len);
        if (cost < best_cost) {
          best_cost = cost;
          *out_refs = r;
          *out_len = l;
          found = true;
        }
      }
      continue;
    }
    int l_lo = min_len_r;
    if (max_pri > 0) {
      l_lo = std::max(l_lo, static_cast<int>(std::floor(num / (max_pri + 1.0))));
    }
    if (require_even_len) {
      l_lo = std::max(2, l_lo + (l_lo % 2));
    }
    int l_hi = max_len_search;
    if (min_pri > 0) {
      l_hi = std::min(max_len_search, static_cast<int>(std::ceil(num / min_pri)) + 2);
    }
    for (int l = l_lo; l <= l_hi; l += len_step) {
      const int pri = ComputeAllocnoPriority(r, l, size);
      if (pri < min_pri) {
        break;
      }
      if (pri <= max_pri) {
        const int cost = r_cost + std::abs(l - orig_len);
        if (cost < best_cost) {
          best_cost = cost;
          *out_refs = r;
          *out_len = l;
          found = true;
        }
        if (l >= orig_len) {
          break;
        }
      }
    }
  }
  return found;
}

bool FindLowestPriorityAtLeast(int orig_refs, int orig_len, int size, int calls_crossed,
                               bool caller_saves, double min_density, double max_density,
                               int min_pri, int* out_refs, int* out_len, bool lock_refs = false,
                               bool lock_len = false, bool require_even_len = false) {
  const auto len_parity_ok = [&](int len) {
    return !require_even_len || (len >= 2 && (len % 2) == 0);
  };
  if (lock_len && orig_len > 0 && len_parity_ok(orig_len)) {
    int lo = 0;
    int hi = 0;
    if (!ComputeValidLockedLengthRefBounds(orig_refs, orig_len, size, calls_crossed, caller_saves,
                                           min_density, max_density, lock_refs, &lo, &hi)) {
      return false;
    }
    if (ComputeAllocnoPriority(hi, orig_len, size) < min_pri) {
      return false;
    }
    int r_lo = lo;
    int r_hi = hi;
    while (r_lo < r_hi) {
      const int mid = r_lo + (r_hi - r_lo) / 2;
      if (ComputeAllocnoPriority(mid, orig_len, size) >= min_pri) {
        r_hi = mid;
      } else {
        r_lo = mid + 1;
      }
    }
    const int first_ok = r_lo;
    const int target_pri = ComputeAllocnoPriority(first_ok, orig_len, size);
    r_lo = first_ok;
    r_hi = hi;
    while (r_lo < r_hi) {
      const int mid = r_lo + (r_hi - r_lo + 1) / 2;
      if (ComputeAllocnoPriority(mid, orig_len, size) == target_pri) {
        r_lo = mid;
      } else {
        r_hi = mid - 1;
      }
    }
    *out_refs = std::clamp(orig_refs, first_ok, r_lo);
    *out_len = orig_len;
    return true;
  }

  const bool orig_cs_prof = caller_saves && calls_crossed > 0 && (4 * calls_crossed < orig_refs);
  const int r_min = lock_refs ? std::max(1, orig_refs) : 1;
  const int max_refs_search =
      lock_refs ? std::max(1, orig_refs) : std::max({orig_refs * 4, 64, 4 * calls_crossed + 8});
  const int len_step = require_even_len ? 2 : 1;

  int best_pri = std::numeric_limits<int>::max();
  int best_cost = std::numeric_limits<int>::max();
  bool found = false;
  for (int r = r_min; r <= max_refs_search; ++r) {
    if (caller_saves && calls_crossed > 0 && ((4 * calls_crossed < r) != orig_cs_prof)) {
      continue;
    }
    int min_len_r = MinLiveLengthForDensityCap(r, max_density);
    int max_len_floor_r = MaxLiveLengthForDensityFloor(r, min_density);
    if (require_even_len) {
      min_len_r = std::max(2, min_len_r + (min_len_r % 2));
      if (max_len_floor_r < std::numeric_limits<int>::max() && (max_len_floor_r % 2) != 0) {
        --max_len_floor_r;
      }
    }
    if (min_len_r > max_len_floor_r) {
      continue;
    }
    int max_len_search = std::min(max_len_floor_r, std::max({orig_len * 16, 8192, min_len_r + 64}));
    if (require_even_len && (max_len_search % 2) != 0) {
      --max_len_search;
    }
    if (min_len_r > max_len_search) {
      continue;
    }
    const int r_cost = 8 * std::abs(r - orig_refs);
    const double num = static_cast<double>(FloorLog2(r) * r) * 10000.0 * std::max(1, size);
    if (num == 0.0) {
      if (0 >= min_pri) {
        int l = std::clamp(orig_len, std::max(1, min_len_r), max_len_search);
        if (require_even_len && (l % 2) != 0) {
          l = (l + 1 <= max_len_search) ? (l + 1) : (l - 1);
        }
        const int cost = r_cost + std::abs(l - orig_len);
        if (std::make_pair(0, cost) < std::make_pair(best_pri, best_cost)) {
          best_pri = 0;
          best_cost = cost;
          *out_refs = r;
          *out_len = l;
          found = true;
        }
      }
      continue;
    }
    if (ComputeAllocnoPriority(r, min_len_r, size) < min_pri) {
      continue;
    }
    int l_start = max_len_search;
    if (min_pri > 0) {
      l_start = std::min(max_len_search, static_cast<int>(std::ceil(num / min_pri)) + 2);
    }
    if (require_even_len && (l_start % 2) != 0) {
      --l_start;
    }
    l_start = std::max(l_start, min_len_r);
    while (l_start - len_step >= min_len_r && ComputeAllocnoPriority(r, l_start, size) < min_pri) {
      l_start -= len_step;
    }
    const int pri = ComputeAllocnoPriority(r, l_start, size);
    if (pri < min_pri || pri > best_pri) {
      continue;
    }
    int chosen_l = l_start;
    if (orig_len >= min_len_r && orig_len <= l_start && len_parity_ok(orig_len) &&
        ComputeAllocnoPriority(r, orig_len, size) == pri) {
      chosen_l = orig_len;
    }
    const int cost = r_cost + std::abs(chosen_l - orig_len);
    if (std::tie(pri, cost) < std::tie(best_pri, best_cost)) {
      best_pri = pri;
      best_cost = cost;
      *out_refs = r;
      *out_len = chosen_l;
      found = true;
    }
  }
  return found;
}

// Locks single-block local allocno refs (`local-alloc.c:472-474`), enforces
// `CALLER_SAVE_PROFITABLE` (`global.c:1085`), and computes/enforces per-allocno
// local-eviction density caps and floors (`global.c:1102-1157`,
// `sched.c:4946-4947`).
void ComputeGlobalAllocDensityCapsAndCallerSaveFloor(
    RtlControlFlowGraph* out, const MipsTargetConfig& mips_cfg,
    const absl::btree_set<int>& live_at_any_block_start,
    const absl::btree_map<int, PseudoLivenessSummary>& pseudo_summaries,
    const absl::btree_set<int>& equiv_doubled_pseudos, GlobalAllocModel* m,
    std::vector<bool>* lock_allocno_refs, std::vector<double>* min_density,
    std::vector<double>* max_density) {
  lock_allocno_refs->assign(m->max_allocno, false);
  for (int a = 0; a < m->max_allocno; ++a) {
    const int p = m->allocno_reg[a];
    if (live_at_any_block_start.contains(p)) {
      continue;
    }
    // Mirrors `local-alloc.c:472-474` (`CLASS_LIKELY_SPILLED_P`): single-register
    // preferred classes (`HI_REG`/`LO_REG`/`HILO_REG`/`ST_REGS`) with an alternate
    // class are skipped by `local_alloc` (`reg_qty[p] = -1`), so `reg_n_refs[p]`
    // has no effect on `local_alloc` quantity ordering.
    const bool single_reg_pref_with_alt =
        m->alt_class[a] != MipsRegClass::kNoRegs &&
        (m->pref_class[a] == MipsRegClass::kHiReg || m->pref_class[a] == MipsRegClass::kLoReg ||
         m->pref_class[a] == MipsRegClass::kHiloReg || m->pref_class[a] == MipsRegClass::kStRegs);
    if (single_reg_pref_with_alt) {
      continue;
    }
    const auto d_it = out->sideband.reg_n_deaths.find(p);
    const auto s_it = pseudo_summaries.find(p);
    if (d_it != out->sideband.reg_n_deaths.end() && d_it->second == 1 &&
        s_it != pseudo_summaries.end() && s_it->second.blocks_referenced.size() == 1 &&
        s_it->second.has_set_in_block && !s_it->second.used_before_set &&
        !s_it->second.alive_after_redef && s_it->second.note_deaths < 2) {
      (*lock_allocno_refs)[a] = true;
    }
  }

  // Mirror `global.c:1085` (`CALLER_SAVE_PROFITABLE(refs, calls)`): on MIPS,
  // `CALLER_SAVE_PROFITABLE` requires `n_refs > 4 * calls_crossed` before
  // `find_reg` considers call-clobbered registers (`call_used_regs`) for a
  // call-crossing allocno when `-fcaller-saves` is enabled.
  if (mips_cfg.caller_saves) {
    for (int a = 0; a < m->max_allocno; ++a) {
      if (m->allocno_calls_crossed[a] > 0 && m->target_hr[a] >= 0 &&
          m->target_hr[a] < kFirstPseudoRegister && m->call_used_regs.TestBit(m->target_hr[a])) {
        const int min_cs_refs = 4 * m->allocno_calls_crossed[a] + 1;
        if (m->allocno_n_refs[a] < min_cs_refs) {
          m->allocno_n_refs[a] = min_cs_refs;
          const int p = m->allocno_reg[a];
          out->sideband.reg_n_refs[p] = std::max(out->sideband.reg_n_refs[p], min_cs_refs);
        }
      }
    }
  }

  // Mirror `global.c:1115-1156` (`find_reg` local-alloc eviction): any hard
  // register `hr` with `base_local_reg_n_refs[hr] > 0` that is not targeted by
  // any global allocno survived `global_alloc` without eviction, so every
  // size-1 global allocno `a` whose target is outside `pref_class` (or
  // spilled) must satisfy `n_refs / live_length <= local_density(hr)` across
  // all eligible local registers it scans before giving up on a class.
  HardRegSet global_target_hrs;
  for (int a = 0; a < m->max_allocno; ++a) {
    if (m->target_hr[a] >= 0 && m->target_hr[a] < kFirstPseudoRegister) {
      const int nregs =
          HardRegnoNregs(m->target_hr[a], m->pseudo_modes[m->allocno_reg[a]], mips_cfg);
      for (int hr = m->target_hr[a]; hr < m->target_hr[a] + nregs && hr < kFirstPseudoRegister;
           ++hr) {
        global_target_hrs.SetBit(hr);
      }
    }
  }
  max_density->assign(m->max_allocno, 0.0);
  for (int a = 0; a < m->max_allocno; ++a) {
    if (m->allocno_size[a] != 1) {
      continue;
    }
    if (m->target_hr[a] >= 0 && RegClassContents(m->pref_class[a]).TestBit(m->target_hr[a])) {
      continue;
    }
    HardRegSet checked_classes = RegClassContents(m->pref_class[a]);
    if (m->target_hr[a] < 0 && m->alt_class[a] != MipsRegClass::kNoRegs) {
      checked_classes.Ior(RegClassContents(m->alt_class[a]));
    }
    const bool orig_cs_prof = mips_cfg.caller_saves && m->allocno_calls_crossed[a] > 0 &&
                              (4 * m->allocno_calls_crossed[a] < m->allocno_n_refs[a]);
    HardRegSet excl =
        (orig_cs_prof || m->allocno_calls_crossed[a] == 0) ? m->fixed_regs : m->call_used_regs;
    excl.Ior(m->no_global_alloc_regs);
    const RegModeInfo& pmode = m->pseudo_modes[m->allocno_reg[a]];
    for (int hr = 0; hr < kFirstPseudoRegister; ++hr) {
      if (m->base_local_reg_n_refs[hr] != 0 && m->base_local_reg_live_length[hr] > 0 &&
          !global_target_hrs.TestBit(hr) && checked_classes.TestBit(hr) && !excl.TestBit(hr) &&
          HardRegnoModeOk(hr, pmode, mips_cfg)) {
        const double d =
            static_cast<double>(m->base_local_reg_n_refs[hr]) / m->base_local_reg_live_length[hr];
        if ((*max_density)[a] == 0.0 || d < (*max_density)[a]) {
          (*max_density)[a] = d;
        }
      }
    }
    if ((*max_density)[a] > 0.0) {
      int min_len = MinLiveLengthForDensityCap(m->allocno_n_refs[a], (*max_density)[a]);
      if (equiv_doubled_pseudos.contains(m->allocno_reg[a])) {
        min_len = std::max(2, min_len + (min_len % 2));
      }
      if (m->allocno_live_length[a] < min_len) {
        bool adjusted_via_refs = false;
        // Under `flag_schedule_insns` (`sched.c:4946-4947`), `sched1` overwrites
        // positive `reg_live_length[r]` with `sched_reg_live_length[r]`, so
        // satisfy the local-eviction density cap (`global.c:1115-1156`) by
        // lowering `reg_n_refs` when possible.
        if (mips_cfg.runs_sched1 && !(*lock_allocno_refs)[a] && m->allocno_live_length[a] > 0) {
          const int cur_len = m->allocno_live_length[a];
          int cand_r = static_cast<int>(std::floor((*max_density)[a] * cur_len));
          while (cand_r > 0 && static_cast<double>(cand_r) / cur_len > (*max_density)[a]) {
            --cand_r;
          }
          const int min_valid_r = orig_cs_prof ? (4 * m->allocno_calls_crossed[a] + 1) : 1;
          if (cand_r >= min_valid_r) {
            m->allocno_n_refs[a] = cand_r;
            out->sideband.reg_n_refs[m->allocno_reg[a]] = cand_r;
            adjusted_via_refs = true;
          }
        }
        if (!adjusted_via_refs) {
          m->allocno_live_length[a] = min_len;
          out->sideband.reg_live_length[m->allocno_reg[a]] = min_len;
        }
      }
    }
  }

  // Mirror `global.c:1102-1157` (`find_reg` local-alloc eviction): when a
  // size-1 global allocno `a` targets a hard register `hr` currently occupied
  // by local-alloc (`base_local_reg_n_refs[hr] > 0`) and either conflicts with
  // `hr` or must evict a local occupant whose post-global target is `-1`, `a`
  // can only claim `hr` if `allocno_n_refs[a] / allocno_live_length[a] >
  // base_local_reg_n_refs[hr] / base_local_reg_live_length[hr]`.
  min_density->assign(m->max_allocno, 0.0);
  for (int a = 0; a < m->max_allocno; ++a) {
    if (m->allocno_size[a] != 1) {
      continue;
    }
    const int hr = m->target_hr[a];
    if (hr < 0 || hr >= kFirstPseudoRegister || m->base_local_reg_n_refs[hr] <= 0 ||
        m->base_local_reg_live_length[hr] <= 0) {
      continue;
    }
    bool local_occupant_evicted = false;
    if (m->has_target_greg) {
      for (int k = kFirstPseudoRegister; k < m->max_regno; ++k) {
        if (m->local_reg_renumber[k] >= 0 && m->target_reg_renumber[k] < 0) {
          const int r = m->local_reg_renumber[k];
          const int end_r = r + HardRegnoNregs(r, m->pseudo_modes[k], mips_cfg);
          if (hr >= r && hr < end_r) {
            local_occupant_evicted = true;
            break;
          }
        }
      }
    }
    if (!m->base_hard_reg_conflicts[a].TestBit(hr) && !local_occupant_evicted) {
      continue;
    }
    const double local_d =
        static_cast<double>(m->base_local_reg_n_refs[hr]) / m->base_local_reg_live_length[hr];
    (*min_density)[a] = local_d;
    const int cur_len = m->allocno_live_length[a];
    if (cur_len > 0 && static_cast<double>(m->allocno_n_refs[a]) / cur_len <= local_d) {
      int req_refs = std::max(1, static_cast<int>(std::floor(local_d * cur_len)) + 1);
      while (static_cast<double>(req_refs) / cur_len <= local_d) {
        ++req_refs;
      }
      if ((*max_density)[a] <= 0.0 ||
          static_cast<double>(req_refs) / cur_len <= (*max_density)[a]) {
        m->allocno_n_refs[a] = req_refs;
        out->sideband.reg_n_refs[m->allocno_reg[a]] = req_refs;
      }
    }
  }
}

std::pair<int, int> SimScore(const SimResult& sim) {
  return {sim.primary_mismatches, sim.secondary_mismatches};
}

bool HasAnyMismatch(const SimResult& sim) {
  return sim.primary_mismatches > 0 || sim.secondary_mismatches > 0;
}

struct GlobalAllocOrderSearchResult {
  std::vector<int> best_order;
  SimResult best_sim;
  bool single_element_move = false;
  int single_moved_pos = -1;
};

// Hill-climbs over allocno ordering via single-element reinsertion, pairwise
// swap fallback, and target-guided tiered seeds (`global.c:562-571, 962-1157`)
// to minimize `(primary_mismatches, secondary_mismatches, displacement)`.
GlobalAllocOrderSearchResult SearchBestGlobalAllocOrder(const GlobalAllocModel& m,
                                                        const std::vector<int>& initial_order,
                                                        const SimResult& init_sim) {
  GlobalAllocOrderSearchResult res{
      .best_order = initial_order,
      .best_sim = init_sim,
  };

  auto build_active_positions = [&](const std::vector<int>& order, const SimResult& sim,
                                    std::vector<int>* active_from, std::vector<int>* active_to) {
    active_from->clear();
    active_to->clear();
    if (m.max_allocno <= 24) {
      active_from->resize(m.max_allocno);
      active_to->resize(m.max_allocno);
      for (int i = 0; i < m.max_allocno; ++i) {
        (*active_from)[i] = i;
        (*active_to)[i] = i;
      }
      return;
    }
    std::vector<uint8_t> is_active(m.max_allocno, 0);
    HardRegSet mismatch_hrs;
    auto mark_hr = [&](int hr, int p) {
      if (hr < 0 || hr >= kFirstPseudoRegister) {
        return;
      }
      const int nw = HardRegnoNregs(hr, m.pseudo_modes[p], m.mips_cfg);
      for (int w = 0; w < nw && hr + w < kFirstPseudoRegister; ++w) {
        mismatch_hrs.SetBit(hr + w);
      }
    };
    auto classes_overlap = [&](int a, int b) {
      HardRegSet ca = RegClassContents(m.pref_class[a]);
      ca.Ior(RegClassContents(m.alt_class[a]));
      HardRegSet cb = RegClassContents(m.pref_class[b]);
      cb.Ior(RegClassContents(m.alt_class[b]));
      return ((ca.lo & cb.lo) | (ca.hi & cb.hi)) != 0;
    };
    for (int a = 0; a < m.max_allocno; ++a) {
      if (sim.allocno_hr[a] != m.target_hr[a]) {
        is_active[a] = 1;
        mark_hr(sim.allocno_hr[a], m.allocno_reg[a]);
        mark_hr(m.target_hr[a], m.allocno_reg[a]);
        for (int b = 0; b < m.max_allocno; ++b) {
          if ((m.ConflictP(a, b) || m.ConflictP(b, a)) && classes_overlap(a, b)) {
            is_active[b] = 1;
          }
        }
      }
    }
    for (int k = kFirstPseudoRegister; k < m.max_regno; ++k) {
      if (m.local_reg_renumber[k] >= 0) {
        const int exp_hr = m.has_target_greg ? m.target_reg_renumber[k] : m.local_reg_renumber[k];
        const int got_hr =
            (k < static_cast<int>(sim.reg_renumber.size())) ? sim.reg_renumber[k] : -1;
        if (got_hr != exp_hr) {
          mark_hr(got_hr, k);
          mark_hr(exp_hr, k);
        }
      }
    }
    for (int a = 0; a < m.max_allocno; ++a) {
      if (is_active[a] != 0) {
        continue;
      }
      const int p = m.allocno_reg[a];
      for (int hr : {sim.allocno_hr[a], m.target_hr[a]}) {
        if (hr < 0 || hr >= kFirstPseudoRegister) {
          continue;
        }
        const int nw = HardRegnoNregs(hr, m.pseudo_modes[p], m.mips_cfg);
        for (int w = 0; w < nw && hr + w < kFirstPseudoRegister; ++w) {
          if (mismatch_hrs.TestBit(hr + w)) {
            is_active[a] = 1;
            break;
          }
        }
        if (is_active[a] != 0) {
          break;
        }
      }
    }
    std::vector<uint8_t> to_mask(m.max_allocno, 0);
    to_mask[0] = 1;
    to_mask[m.max_allocno - 1] = 1;
    // Order mismatching allocnos before their non-mismatching neighbors so
    // early-improvement on large active sets moves culprits first.
    for (int pos = 0; pos < m.max_allocno; ++pos) {
      const int a = order[pos];
      if (sim.allocno_hr[a] != m.target_hr[a]) {
        active_from->push_back(pos);
        to_mask[pos] = 1;
        if (pos + 1 < m.max_allocno) {
          to_mask[pos + 1] = 1;
        }
      }
    }
    for (int pos = 0; pos < m.max_allocno; ++pos) {
      const int a = order[pos];
      if (is_active[a] != 0 && sim.allocno_hr[a] == m.target_hr[a]) {
        active_from->push_back(pos);
        to_mask[pos] = 1;
        if (pos + 1 < m.max_allocno) {
          to_mask[pos + 1] = 1;
        }
      }
    }
    for (int pos = 0; pos < m.max_allocno; ++pos) {
      if (to_mask[pos] != 0) {
        active_to->push_back(pos);
      }
    }
  };

  int sim_calls = 0;
  const int max_sim_calls = (m.max_allocno > 32) ? 3000 : 12000;
  auto budget_exhausted = [&]() { return sim_calls >= max_sim_calls; };
  GlobalAllocSimScratch sim_scratch;
  std::vector<int> cand(m.max_allocno);
  auto apply_move = [](const std::vector<int>& src, int from, int to, std::vector<int>* dst) {
    dst->assign(src.begin(), src.end());
    if (from < to) {
      std::rotate(dst->begin() + from, dst->begin() + from + 1, dst->begin() + to + 1);
    } else {
      std::rotate(dst->begin() + to, dst->begin() + from, dst->begin() + from + 1);
    }
  };
  auto build_tiered_seeds = [&]() {
    std::vector<int> initial_pos(m.max_allocno, 0);
    for (int idx = 0; idx < m.max_allocno; ++idx) {
      initial_pos[initial_order[idx]] = idx;
    }
    // Mirror `global.c:562-571, 962-1157` (`global_alloc` + `find_reg`):
    //   Tier 0: non-call-clobbered (callee-saved or non-call-crossing) `pref_class`
    //   Tier 1: call-crossing `call_used_regs` in `pref_class` (`global.c:1085`
    //           `CALLER_SAVE_PROFITABLE`, reached only after Tier 0 fills)
    //   Tier 2: `alt_class` fallback (`global.c:562-571`, `alt_regs_p = 1`)
    //   Tier 3: spilled (`target_hr < 0`)
    auto allocno_tier = [&](int a) {
      if (m.target_hr[a] < 0) {
        return 3;
      }
      if (!RegClassContents(m.pref_class[a]).TestBit(m.target_hr[a])) {
        return 2;
      }
      if (m.allocno_calls_crossed[a] > 0 && m.call_used_regs.TestBit(m.target_hr[a])) {
        return 1;
      }
      return 0;
    };

    std::vector<int> seed_tiered_initial = initial_order;
    std::stable_sort(seed_tiered_initial.begin(), seed_tiered_initial.end(),
                     [&](int a, int b) { return allocno_tier(a) < allocno_tier(b); });

    std::vector<int> seed_tiered_regno = initial_order;
    std::sort(seed_tiered_regno.begin(), seed_tiered_regno.end(), [&](int a, int b) {
      const int ta = allocno_tier(a);
      const int tb = allocno_tier(b);
      if (ta != tb) {
        return ta < tb;
      }
      const int hra = (m.target_hr[a] >= 0) ? m.target_hr[a] : std::numeric_limits<int>::max();
      const int hrb = (m.target_hr[b] >= 0) ? m.target_hr[b] : std::numeric_limits<int>::max();
      if (hra != hrb) {
        return hra < hrb;
      }
      return initial_pos[a] < initial_pos[b];
    });

    // Descending `target_hr` seed mirrors `global.c:1107` (downward scan from
    // `FIRST_PSEUDO_REGISTER - 1` down to `0`) when multiple allocnos evict
    // local-alloc registers in sequence.
    std::vector<int> seed_tiered_desc_hr = initial_order;
    std::sort(seed_tiered_desc_hr.begin(), seed_tiered_desc_hr.end(), [&](int a, int b) {
      const int ta = allocno_tier(a);
      const int tb = allocno_tier(b);
      if (ta != tb) {
        return ta < tb;
      }
      const int hra = (m.target_hr[a] >= 0) ? m.target_hr[a] : -1;
      const int hrb = (m.target_hr[b] >= 0) ? m.target_hr[b] : -1;
      if (hra != hrb) {
        return hra > hrb;
      }
      return initial_pos[a] < initial_pos[b];
    });
    return std::array<std::vector<int>, 3>{std::move(seed_tiered_initial),
                                           std::move(seed_tiered_regno),
                                           std::move(seed_tiered_desc_hr)};
  };

  // First try single-element reinsertions directly from `initial_order`,
  // picking the smallest displacement `|from - to|` that achieves minimum
  // mismatches. On large multi-mismatch graphs (`> 32` active allocnos and
  // `> 4` mismatches), probe the 3 O(1) deterministic tiered seeds first so
  // immediate 0-mismatch solutions avoid an O(N^2) scan.
  std::vector<int> init_from;
  std::vector<int> init_to;
  build_active_positions(initial_order, init_sim, &init_from, &init_to);
  const bool large_init = init_from.size() > 32;
  if (large_init && (init_sim.primary_mismatches + init_sim.secondary_mismatches) > 4) {
    for (const std::vector<int>& seed : build_tiered_seeds()) {
      ++sim_calls;
      const auto seed_score = SimulateGlobalAllocScoreOnly(m, seed, &sim_scratch);
      if (seed_score.first == 0 && seed_score.second == 0) {
        res.best_order = seed;
        res.best_sim = SimulateGlobalAlloc(m, seed, /*simulate_reload_spills=*/true, &sim_scratch);
        res.single_element_move = false;
        return res;
      }
    }
  }

  int best_single_disp = std::numeric_limits<int>::max();
  auto best_single_score = SimScore(res.best_sim);
  int best_single_from = -1;
  int best_single_to = -1;
  for (int from : init_from) {
    for (int to : init_to) {
      if (from == to || budget_exhausted()) {
        continue;
      }
      apply_move(initial_order, from, to, &cand);
      ++sim_calls;
      const auto score = SimulateGlobalAllocScoreOnly(m, cand, &sim_scratch);
      const int disp = std::abs(from - to);
      if (std::tie(score.first, score.second, disp) <
          std::tie(best_single_score.first, best_single_score.second, best_single_disp)) {
        best_single_score = score;
        best_single_disp = disp;
        best_single_from = from;
        best_single_to = to;
        if (large_init && score.first == 0 && score.second == 0) {
          break;
        }
      }
    }
    if ((large_init && best_single_score.first == 0 && best_single_score.second == 0) ||
        budget_exhausted()) {
      break;
    }
  }
  if (best_single_from >= 0) {
    apply_move(initial_order, best_single_from, best_single_to, &res.best_order);
    res.best_sim =
        SimulateGlobalAlloc(m, res.best_order, /*simulate_reload_spills=*/true, &sim_scratch);
    res.single_element_move = true;
    res.single_moved_pos = best_single_to;
  }

  auto climb_from_order = [&](std::vector<int> cur_order, SimResult cur_sim) {
    std::vector<int> active_from;
    std::vector<int> active_to;
    const int max_climb_iters = (m.max_allocno > 48) ? 12 : 32;
    for (int iter = 0; iter < max_climb_iters && HasAnyMismatch(cur_sim) && !budget_exhausted();
         ++iter) {
      build_active_positions(cur_order, cur_sim, &active_from, &active_to);
      const bool first_improvement_mode = active_from.size() > 24;
      bool improved = false;
      auto step_score = SimScore(cur_sim);
      int step_disp = std::numeric_limits<int>::max();
      int step_from = -1;
      int step_to = -1;
      bool step_is_swap = false;
      for (int from : active_from) {
        for (int to : active_to) {
          if (from == to || budget_exhausted()) {
            continue;
          }
          apply_move(cur_order, from, to, &cand);
          ++sim_calls;
          const auto score = SimulateGlobalAllocScoreOnly(m, cand, &sim_scratch);
          const int disp = std::abs(from - to);
          if (score < step_score || (score == step_score && improved && disp < step_disp)) {
            step_score = score;
            step_disp = disp;
            step_from = from;
            step_to = to;
            improved = true;
            if ((score.first == 0 && score.second == 0) || first_improvement_mode) {
              break;
            }
          }
        }
        if ((step_score.first == 0 && step_score.second == 0) ||
            (first_improvement_mode && improved) || budget_exhausted()) {
          break;
        }
      }
      if (!improved && !budget_exhausted()) {
        for (size_t ii = 0; ii < active_from.size(); ++ii) {
          const int a_ii = cur_order[active_from[ii]];
          if (first_improvement_mode && cur_sim.allocno_hr[a_ii] == m.target_hr[a_ii]) {
            continue;
          }
          for (size_t jj = ii + 1; jj < active_from.size(); ++jj) {
            if (budget_exhausted()) {
              break;
            }
            cand.assign(cur_order.begin(), cur_order.end());
            std::swap(cand[active_from[ii]], cand[active_from[jj]]);
            ++sim_calls;
            const auto score = SimulateGlobalAllocScoreOnly(m, cand, &sim_scratch);
            if (score < step_score) {
              step_score = score;
              step_from = active_from[ii];
              step_to = active_from[jj];
              step_is_swap = true;
              improved = true;
              if ((score.first == 0 && score.second == 0) || first_improvement_mode) {
                break;
              }
            }
          }
          if ((step_score.first == 0 && step_score.second == 0) ||
              (first_improvement_mode && improved) || budget_exhausted()) {
            break;
          }
        }
      }
      if (!improved) {
        break;
      }
      if (step_is_swap) {
        std::swap(cur_order[step_from], cur_order[step_to]);
      } else {
        apply_move(cur_order, step_from, step_to, &cand);
        cur_order.swap(cand);
      }
      cur_sim = SimulateGlobalAlloc(m, cur_order, /*simulate_reload_spills=*/true, &sim_scratch);
    }
    return std::make_pair(std::move(cur_order), std::move(cur_sim));
  };

  if (HasAnyMismatch(res.best_sim) && !budget_exhausted()) {
    auto [climbed_order, climbed_sim] = climb_from_order(res.best_order, res.best_sim);
    if (SimScore(climbed_sim) < SimScore(res.best_sim)) {
      res.best_order = std::move(climbed_order);
      res.best_sim = std::move(climbed_sim);
      res.single_element_move = false;
    }
  }

  if (HasAnyMismatch(res.best_sim)) {
    for (const std::vector<int>& seed : build_tiered_seeds()) {
      if (!HasAnyMismatch(res.best_sim)) {
        break;
      }
      ++sim_calls;
      const SimResult seed_sim =
          SimulateGlobalAlloc(m, seed, /*simulate_reload_spills=*/true, &sim_scratch);
      if (SimScore(seed_sim) < SimScore(res.best_sim)) {
        res.best_order = seed;
        res.best_sim = seed_sim;
        res.single_element_move = false;
      }
      if (!HasAnyMismatch(res.best_sim) || budget_exhausted()) {
        continue;
      }
      auto [climbed_order, climbed_sim] = climb_from_order(seed, seed_sim);
      if (SimScore(climbed_sim) < SimScore(res.best_sim)) {
        res.best_order = std::move(climbed_order);
        res.best_sim = std::move(climbed_sim);
        res.single_element_move = false;
      }
    }
  }

  return res;
}

// Realizes `search.best_order` in `out->sideband.reg_n_refs` / `reg_live_length`,
// preserving `sched_reg_live_length` under `flag_schedule_insns`
// (`sched.c:4915-4947`) whenever a `reg_n_refs`-only solution exists.
void RealizeGlobalAllocOrder(const GlobalAllocModel& m, const MipsTargetConfig& mips_cfg,
                             const absl::btree_set<int>& live_at_any_block_start,
                             const absl::btree_map<int, PseudoLivenessSummary>& pseudo_summaries,
                             const absl::btree_set<int>& equiv_doubled_pseudos,
                             const std::vector<bool>& lock_allocno_refs,
                             const std::vector<double>& min_density,
                             const std::vector<double>& max_density,
                             const GlobalAllocOrderSearchResult& search, RtlControlFlowGraph* out) {
  const std::vector<int>& best_order = search.best_order;
  const SimResult& best_sim = search.best_sim;
  auto require_even_len_for = [&](int a) {
    return equiv_doubled_pseudos.contains(m.allocno_reg[a]);
  };

  // Mirrors `global.c:1078-1095` (`find_reg`): `CALLER_SAVE_PROFITABLE` is only
  // evaluated when `best_reg < 0` on the non-call-clobbered pass. Any allocno
  // whose target is a callee-saved register in `pref_class` succeeds with
  // `best_reg >= 0` without ever reaching line 1085, so its `reg_n_refs` need
  // not stay on one side of `4 * calls_crossed`.
  auto needs_cs_prof_guard = [&](int a) {
    if (!mips_cfg.caller_saves || m.allocno_calls_crossed[a] == 0) {
      return false;
    }
    const int thr = m.target_hr[a];
    if (thr < 0 || thr >= kFirstPseudoRegister) {
      return true;
    }
    return m.call_used_regs.TestBit(thr) || !RegClassContents(m.pref_class[a]).TestBit(thr);
  };

  // Mirrors `sched.c:4915-4947`: `schedule_insns` only overwrites
  // `reg_live_length[regno]` when `sched_reg_live_length[regno] != 0`, which
  // holds only for pseudos that actually appear in the RTL CFG or are live at a
  // basic-block boundary. Zero-occurrence phantom pseudos keep their sideband
  // `reg_live_length[regno]` across `sched1`, so their length remains free to
  // satisfy local-eviction density caps (`global.c:1115-1156`) without forcing
  // real CFG allocnos to fall back to unlocked lengths.
  auto has_cfg_sched_live_length = [&](int a) {
    const int regno = m.allocno_reg[a];
    if (live_at_any_block_start.contains(regno)) {
      return true;
    }
    const auto s_it = pseudo_summaries.find(regno);
    return s_it != pseudo_summaries.end() && !s_it->second.blocks_referenced.empty();
  };

  auto lock_len_for = [&](int a, bool prefer_locked_len) {
    return prefer_locked_len && m.allocno_live_length[a] > 0 && !lock_allocno_refs[a] &&
           has_cfg_sched_live_length(a);
  };

  // Fast path: if `best_order` was obtained by moving a single allocno to
  // `single_moved_pos`, try adjusting only that one allocno's `(n_refs,
  // live_length)` within its neighbor priority interval `[min_pri, max_pri]`.
  if (search.single_element_move && search.single_moved_pos >= 0 &&
      search.single_moved_pos < m.max_allocno) {
    const int a = best_order[search.single_moved_pos];
    int max_pri = std::numeric_limits<int>::max();
    if (search.single_moved_pos > 0) {
      const int prev = best_order[search.single_moved_pos - 1];
      const int prev_pri = ComputeAllocnoPriority(
          m.allocno_n_refs[prev], m.allocno_live_length[prev], m.allocno_size[prev]);
      max_pri = prev_pri - (prev > a ? 1 : 0);
    }
    int min_pri = std::numeric_limits<int>::min();
    if (search.single_moved_pos + 1 < m.max_allocno) {
      const int next = best_order[search.single_moved_pos + 1];
      const int next_pri = ComputeAllocnoPriority(
          m.allocno_n_refs[next], m.allocno_live_length[next], m.allocno_size[next]);
      min_pri = next_pri + (a > next ? 1 : 0);
    }
    int new_refs = m.allocno_n_refs[a];
    int new_len = m.allocno_live_length[a];
    if (FindBestRefsAndLengthInPriorityRange(
            m.allocno_n_refs[a], m.allocno_live_length[a], m.allocno_size[a],
            m.allocno_calls_crossed[a], needs_cs_prof_guard(a), min_density[a], max_density[a],
            min_pri, max_pri, &new_refs, &new_len, lock_allocno_refs[a],
            lock_len_for(a, mips_cfg.runs_sched1), require_even_len_for(a))) {
      GlobalAllocModel test_m = m;
      test_m.allocno_n_refs[a] = new_refs;
      test_m.allocno_live_length[a] = new_len;
      const SimResult test_sim = SimulateGlobalAlloc(test_m, best_order);
      if (SortAllocnoOrder(test_m) == best_order && SimScore(test_sim) <= SimScore(best_sim)) {
        const int regno = m.allocno_reg[a];
        out->sideband.reg_n_refs[regno] = new_refs;
        out->sideband.reg_live_length[regno] = new_len;
        return;
      }
    }
  }

  // General path: realize `best_order` by minimally adjusting adjacent priority
  // inversions, with a right-to-left monotone fallback if discrete priority gaps
  // prevent local pairwise steps from converging.
  auto solve_general_with_policy = [&](bool prefer_locked_len) -> GlobalAllocModel {
    GlobalAllocModel cand_m = m;
    const int max_guard = m.max_allocno * m.max_allocno * 2 + 64;
    for (int guard = 0; guard < max_guard; ++guard) {
      if (SortAllocnoOrder(cand_m) == best_order) {
        break;
      }
      bool changed = false;
      for (int k = 0; k + 1 < m.max_allocno; ++k) {
        const int u = best_order[k];
        const int v = best_order[k + 1];
        const int pri_u = ComputeAllocnoPriority(
            cand_m.allocno_n_refs[u], cand_m.allocno_live_length[u], cand_m.allocno_size[u]);
        const int pri_v = ComputeAllocnoPriority(
            cand_m.allocno_n_refs[v], cand_m.allocno_live_length[v], cand_m.allocno_size[v]);
        const int needed_gap = (u > v) ? 1 : 0;
        if (pri_u >= pri_v + needed_gap) {
          continue;
        }

        // First try lowering `v` below `u` without crossing `best_order[k + 2]`.
        int v_min_pri = 0;
        if (k + 2 < m.max_allocno) {
          const int w = best_order[k + 2];
          const int pri_w = ComputeAllocnoPriority(
              cand_m.allocno_n_refs[w], cand_m.allocno_live_length[w], cand_m.allocno_size[w]);
          v_min_pri = pri_w + (v > w ? 1 : 0);
        }
        const int v_max_pri = pri_u - needed_gap;
        int cand_refs = cand_m.allocno_n_refs[v];
        int cand_len = cand_m.allocno_live_length[v];
        if (FindBestRefsAndLengthInPriorityRange(
                m.allocno_n_refs[v], m.allocno_live_length[v], cand_m.allocno_size[v],
                cand_m.allocno_calls_crossed[v], needs_cs_prof_guard(v), min_density[v],
                max_density[v], v_min_pri, v_max_pri, &cand_refs, &cand_len, lock_allocno_refs[v],
                lock_len_for(v, prefer_locked_len), require_even_len_for(v))) {
          cand_m.allocno_n_refs[v] = cand_refs;
          cand_m.allocno_live_length[v] = cand_len;
          changed = true;
          break;
        }

        // Otherwise raise `u` above `v` (cascading leftward on subsequent
        // iterations if needed, and widening to `INT_MAX` if discrete priority
        // gaps leave `[pri_v + needed_gap, u_max_pri]` empty).
        int u_max_pri = std::numeric_limits<int>::max();
        if (k > 0) {
          const int p = best_order[k - 1];
          const int pri_p = ComputeAllocnoPriority(
              cand_m.allocno_n_refs[p], cand_m.allocno_live_length[p], cand_m.allocno_size[p]);
          u_max_pri = std::max(pri_v + needed_gap + 5000, pri_p - (p > u ? 1 : 0));
        }
        const bool lock_u_len = lock_len_for(u, prefer_locked_len);
        const bool even_u = require_even_len_for(u);
        if (FindBestRefsAndLengthInPriorityRange(
                m.allocno_n_refs[u], m.allocno_live_length[u], cand_m.allocno_size[u],
                cand_m.allocno_calls_crossed[u], needs_cs_prof_guard(u), min_density[u],
                max_density[u], pri_v + needed_gap, u_max_pri, &cand_refs, &cand_len,
                lock_allocno_refs[u], lock_u_len, even_u) ||
            (u_max_pri < std::numeric_limits<int>::max() &&
             FindBestRefsAndLengthInPriorityRange(
                 m.allocno_n_refs[u], m.allocno_live_length[u], cand_m.allocno_size[u],
                 cand_m.allocno_calls_crossed[u], needs_cs_prof_guard(u), min_density[u],
                 max_density[u], pri_v + needed_gap, std::numeric_limits<int>::max(), &cand_refs,
                 &cand_len, lock_allocno_refs[u], lock_u_len, even_u))) {
          cand_m.allocno_n_refs[u] = cand_refs;
          cand_m.allocno_live_length[u] = cand_len;
          changed = true;
          break;
        }
      }
      if (!changed) {
        break;
      }
    }

    if (SortAllocnoOrder(cand_m) != best_order) {
      GlobalAllocModel mono_m = m;
      bool mono_ok = true;
      int min_req = 0;
      for (int k = m.max_allocno - 1; k >= 0; --k) {
        const int u = best_order[k];
        if (k + 1 < m.max_allocno) {
          const int v = best_order[k + 1];
          const int pri_v = ComputeAllocnoPriority(
              mono_m.allocno_n_refs[v], mono_m.allocno_live_length[v], mono_m.allocno_size[v]);
          min_req = pri_v + ((u > v) ? 1 : 0);
        }
        int cand_refs = m.allocno_n_refs[u];
        int cand_len = m.allocno_live_length[u];
        const bool lock_u_len = lock_len_for(u, prefer_locked_len);
        const bool even_u = require_even_len_for(u);
        if (!FindLowestPriorityAtLeast(m.allocno_n_refs[u], m.allocno_live_length[u],
                                       mono_m.allocno_size[u], mono_m.allocno_calls_crossed[u],
                                       needs_cs_prof_guard(u), min_density[u], max_density[u],
                                       min_req, &cand_refs, &cand_len, lock_allocno_refs[u],
                                       lock_u_len, even_u) &&
            (!lock_allocno_refs[u] ||
             !FindLowestPriorityAtLeast(
                 m.allocno_n_refs[u], m.allocno_live_length[u], mono_m.allocno_size[u],
                 mono_m.allocno_calls_crossed[u], needs_cs_prof_guard(u), min_density[u],
                 max_density[u], min_req, &cand_refs, &cand_len, /*lock_refs=*/false,
                 prefer_locked_len && m.allocno_live_length[u] > 0 && has_cfg_sched_live_length(u),
                 even_u))) {
          mono_ok = false;
          break;
        }
        mono_m.allocno_n_refs[u] = cand_refs;
        mono_m.allocno_live_length[u] = cand_len;
      }
      if (mono_ok && SortAllocnoOrder(mono_m) == best_order) {
        cand_m = std::move(mono_m);
      }
    }
    return cand_m;
  };

  GlobalAllocModel work_m = solve_general_with_policy(mips_cfg.runs_sched1);
  if (mips_cfg.runs_sched1 && SortAllocnoOrder(work_m) != best_order) {
    work_m = solve_general_with_policy(/*prefer_locked_len=*/false);
  }

  if (SortAllocnoOrder(work_m) == best_order) {
    const SimResult work_sim = SimulateGlobalAlloc(work_m, best_order);
    if (SimScore(work_sim) <= SimScore(best_sim)) {
      for (int a = 0; a < m.max_allocno; ++a) {
        const int regno = m.allocno_reg[a];
        if (work_m.allocno_n_refs[a] != m.allocno_n_refs[a]) {
          out->sideband.reg_n_refs[regno] = work_m.allocno_n_refs[a];
        }
        if (work_m.allocno_live_length[a] != m.allocno_live_length[a]) {
          out->sideband.reg_live_length[regno] = work_m.allocno_live_length[a];
        }
      }
    }
  }
}

// Reconciles `out->sideband.reg_n_refs` / `out->sideband.reg_live_length`
// against `greg_cfg.sideband.reg_renumber` whenever post-`combine` /
// fresh-pseudo priority ordering causes `global_alloc`'s `allocno_compare`
// sort order to diverge from the target hard-register assignment.
void ReconcileGlobalAllocPriorities(
    RtlControlFlowGraph* out, const RtlControlFlowGraph& liveness_cfg,
    const RtlControlFlowGraph& greg_cfg, const MipsTargetConfig& mips_cfg,
    const absl::btree_set<int>& live_at_any_block_start,
    const absl::btree_map<int, PseudoLivenessSummary>& pseudo_summaries,
    const absl::btree_map<int, RegModeInfo>& pseudo_modes,
    const absl::btree_map<int, PseudoRegClassChoice>& float_pseudo_reg_classes,
    const HardRegSet& scratch_hard_regs, const ParsedGlobalAllocCfg* parsed_cache = nullptr) {
  GlobalAllocModel m =
      BuildGlobalAllocModel(*out, liveness_cfg, greg_cfg, mips_cfg, pseudo_summaries, pseudo_modes,
                            float_pseudo_reg_classes, scratch_hard_regs, parsed_cache);
  if (m.max_allocno == 0) {
    return;
  }
  const absl::btree_set<int> equiv_doubled_pseudos =
      CollectRegEquivDoubledPseudos(*out, parsed_cache);
  std::vector<bool> lock_allocno_refs;
  std::vector<double> min_density;
  std::vector<double> max_density;
  ComputeGlobalAllocDensityCapsAndCallerSaveFloor(out, mips_cfg, live_at_any_block_start,
                                                  pseudo_summaries, equiv_doubled_pseudos, &m,
                                                  &lock_allocno_refs, &min_density, &max_density);

  const std::vector<int> initial_order = SortAllocnoOrder(m);
  const SimResult init_sim = SimulateGlobalAlloc(m, initial_order);
  if (!HasAnyMismatch(init_sim) || m.max_allocno <= 1) {
    return;
  }

  const GlobalAllocOrderSearchResult search =
      SearchBestGlobalAllocOrder(m, initial_order, init_sim);
  if (SimScore(search.best_sim) >= SimScore(init_sim)) {
    return;
  }
  RealizeGlobalAllocOrder(m, mips_cfg, live_at_any_block_start, pseudo_summaries,
                          equiv_doubled_pseudos, lock_allocno_refs, min_density, max_density,
                          search, out);
}

absl::Status ValidateInvertGlobalAllocInput(const RtlControlFlowGraph& greg_cfg,
                                            int* max_seen_regno_out) {
  if (greg_cfg.rpo_blocks.empty()) {
    return absl::InvalidArgumentError("InvertGlobalAlloc: input CFG has no basic blocks");
  }

  const size_t num_blocks = greg_cfg.rpo_blocks.size();
  for (size_t b = 0; b < num_blocks; ++b) {
    const RtlBasicBlock& blk = greg_cfg.rpo_blocks[b];
    for (size_t succ : blk.successors) {
      if (succ >= num_blocks) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "InvertGlobalAlloc: block %zu has out-of-bounds successor %zu (num_blocks=%zu)", b,
            succ, num_blocks));
      }
    }
    for (size_t target : blk.addr_vec_targets) {
      if (target >= num_blocks) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "InvertGlobalAlloc: block %zu has out-of-bounds addr_vec target %zu (num_blocks=%zu)",
            b, target, num_blocks));
      }
    }
  }

  int max_seen_regno = std::max(greg_cfg.sideband.max_regno, kFirstPseudoRegister);

  for (const auto& [regno, hard_reg] : greg_cfg.sideband.reg_renumber) {
    if (regno < kFirstPseudoRegister || hard_reg < -1 || hard_reg >= kFirstPseudoRegister) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "InvertGlobalAlloc: invalid sideband reg_renumber entry (%d -> %d)", regno, hard_reg));
    }
    max_seen_regno = std::max(max_seen_regno, regno + 1);
  }
  for (const auto& [regno, _] : greg_cfg.sideband.reg_n_refs) {
    if (regno < 0) {
      return absl::InvalidArgumentError(
          absl::StrFormat("InvertGlobalAlloc: negative regno %d in sideband reg_n_refs", regno));
    }
    max_seen_regno = std::max(max_seen_regno, regno + 1);
  }
  for (const auto& [regno, _] : greg_cfg.sideband.reg_n_sets) {
    if (regno < 0) {
      return absl::InvalidArgumentError(
          absl::StrFormat("InvertGlobalAlloc: negative regno %d in sideband reg_n_sets", regno));
    }
    max_seen_regno = std::max(max_seen_regno, regno + 1);
  }
  for (const auto& [regno, _] : greg_cfg.sideband.reg_n_deaths) {
    if (regno < 0) {
      return absl::InvalidArgumentError(
          absl::StrFormat("InvertGlobalAlloc: negative regno %d in sideband reg_n_deaths", regno));
    }
    max_seen_regno = std::max(max_seen_regno, regno + 1);
  }
  for (const auto& [regno, _] : greg_cfg.sideband.reg_live_length) {
    if (regno < 0) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "InvertGlobalAlloc: negative regno %d in sideband reg_live_length", regno));
    }
    max_seen_regno = std::max(max_seen_regno, regno + 1);
  }
  for (const auto& [regno, _] : greg_cfg.sideband.reg_n_calls_crossed) {
    if (regno < 0) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "InvertGlobalAlloc: negative regno %d in sideband reg_n_calls_crossed", regno));
    }
    max_seen_regno = std::max(max_seen_regno, regno + 1);
  }

  for (const auto& [bb_idx, live_set] : greg_cfg.sideband.basic_block_live_at_start) {
    if (bb_idx < 0) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "InvertGlobalAlloc: negative block index %d in sideband basic_block_live_at_start",
          bb_idx));
    }
    for (int regno : live_set) {
      if (regno < 0) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "InvertGlobalAlloc: negative regno %d in sideband basic_block_live_at_start", regno));
      }
      max_seen_regno = std::max(max_seen_regno, regno + 1);
    }
  }
  for (int gpr : greg_cfg.sideband.saved_gpr_regnos) {
    if (gpr < 0 || gpr >= kFirstFprRegnum) {
      return absl::InvalidArgumentError(
          absl::StrFormat("InvertGlobalAlloc: invalid GPR %d in sideband saved_gpr_regnos", gpr));
    }
  }
  for (int fpr : greg_cfg.sideband.saved_fpr_regnos) {
    if (fpr < kFirstFprRegnum || fpr > kLastFprRegnum) {
      return absl::InvalidArgumentError(
          absl::StrFormat("InvertGlobalAlloc: invalid FPR %d in sideband saved_fpr_regnos", fpr));
    }
  }

  for (size_t b = 0; b < num_blocks; ++b) {
    const RtlBasicBlock& blk = greg_cfg.rpo_blocks[b];
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      absl::StatusOr<RtlPatternAndNotes> parsed = ParsePatternAndNotes(blk.instructions[i]);
      if (!parsed.ok()) {
        return absl::InvalidArgumentError(
            absl::StrFormat("InvertGlobalAlloc: failed to parse instruction %zu in block %zu: %s",
                            i, b, parsed.status().message()));
      }
      if (parsed->pattern.op == RtlOp::kNil || parsed->pattern.op == RtlOp::kUnknown) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "InvertGlobalAlloc: invalid pattern opcode at instruction %zu in block %zu", i, b));
      }
      if (absl::Status st = ValidateRtlExprRegisters(parsed->pattern, &max_seen_regno); !st.ok()) {
        return st;
      }
      for (const RtlRegNote& note : parsed->reg_notes) {
        if (absl::Status st = ValidateRtlExprRegisters(note.datum, &max_seen_regno); !st.ok()) {
          return st;
        }
      }
      for (const RtlExpr& fu : parsed->call_fusage) {
        if (absl::Status st = ValidateRtlExprRegisters(fu, &max_seen_regno); !st.ok()) {
          return st;
        }
      }
    }
  }
  *max_seen_regno_out = max_seen_regno;
  return absl::OkStatus();
}

// Simulates GCC 2.7.2 `-O0` `stupid_life_analysis` (`stupid.c:142-277`,
// `stupid_reg_compare` `287-306`, `stupid_find_reg` `323-405`,
// `stupid_mark_refs` `412-558`) on `cfg` and returns the number of referenced
// pseudos whose simulated hard-register assignment differs from
// `cfg.sideband.reg_renumber` (`-1` when absent/spilled).
int CountStupidAllocMismatches(const RtlControlFlowGraph& cfg, const MipsTargetConfig& mips_cfg) {
  struct FlatStupidInsn {
    int suid = 0;
    RtlPatternAndNotes pn;
    bool is_call = false;
  };
  const size_t num_blocks = cfg.rpo_blocks.size();
  std::vector<std::vector<RtlPatternAndNotes>> parsed_blocks(num_blocks);
  std::vector<bool> block_needs_label(num_blocks, false);
  std::vector<bool> block_ends_uncond(num_blocks, false);
  std::vector<bool> block_has_jump(num_blocks, false);
  auto is_uncond_jump_or_ret = [](const RtlExpr& pat) {
    if (pat.op == RtlOp::kReturn) {
      return true;
    }
    if (pat.op == RtlOp::kSet && pat.children.size() == 2 && pat.children[0].op == RtlOp::kPc &&
        pat.children[1].op != RtlOp::kIfThenElse) {
      return true;
    }
    if (pat.op == RtlOp::kParallel) {
      for (const RtlExpr& ch : pat.children) {
        if (ch.op == RtlOp::kReturn ||
            (ch.op == RtlOp::kSet && ch.children.size() == 2 && ch.children[0].op == RtlOp::kPc &&
             ch.children[1].op != RtlOp::kIfThenElse)) {
          return true;
        }
      }
    }
    return false;
  };
  auto is_any_jump_or_ret = [&](const RtlExpr& pat) {
    if (is_uncond_jump_or_ret(pat)) {
      return true;
    }
    return pat.op == RtlOp::kSet && pat.children.size() == 2 && pat.children[0].op == RtlOp::kPc;
  };
  for (size_t b = 0; b < num_blocks; ++b) {
    const RtlBasicBlock& blk = cfg.rpo_blocks[b];
    if (blk.has_label || blk.has_unreachable_entry_label) {
      block_needs_label[b] = true;
    }
    parsed_blocks[b].reserve(blk.instructions.size());
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      auto pn = ParsePatternAndNotes(blk.instructions[i]);
      if (!pn.ok()) {
        return 0;
      }
      if (i < blk.rtl_insns.size() && blk.rtl_insns[i].has_explicit_call_fusage &&
          !pn->has_explicit_call_fusage) {
        pn->has_explicit_call_fusage = true;
        pn->call_fusage = blk.rtl_insns[i].call_fusage;
      }
      if (is_any_jump_or_ret(pn->pattern)) {
        block_has_jump[b] = true;
      }
      parsed_blocks[b].push_back(std::move(*pn));
    }
    if (!parsed_blocks[b].empty()) {
      block_ends_uncond[b] =
          is_uncond_jump_or_ret(parsed_blocks[b].back().pattern) || !blk.addr_vec_targets.empty();
    }
    for (size_t succ : blk.addr_vec_targets) {
      if (succ < num_blocks) {
        block_needs_label[succ] = true;
      }
    }
    for (size_t succ : blk.successors) {
      if (succ < num_blocks && (succ != b + 1 || block_ends_uncond[b])) {
        block_needs_label[succ] = true;
      }
    }
  }

  std::vector<FlatStupidInsn> insns;
  int cur_suid = 0;
  for (size_t b = 0; b < num_blocks; ++b) {
    const RtlBasicBlock& blk = cfg.rpo_blocks[b];
    if (block_needs_label[b]) {
      ++cur_suid;
    }
    for (size_t i = 0; i < parsed_blocks[b].size(); ++i) {
      ++cur_suid;
      RtlPatternAndNotes& pn = parsed_blocks[b][i];
      if (pn.pattern.op == RtlOp::kNote) {
        continue;
      }
      const bool is_call = pn.has_explicit_call_fusage || IsCallPattern(pn.pattern);
      insns.push_back(FlatStupidInsn{.suid = cur_suid, .pn = std::move(pn), .is_call = is_call});
    }
    bool emitted_uncond = block_ends_uncond[b];
    if (!emitted_uncond && !block_has_jump[b] && blk.successors.size() == 1 &&
        blk.successors[0] != b + 1 && blk.successors[0] < num_blocks &&
        block_needs_label[blk.successors[0]]) {
      ++cur_suid;
      emitted_uncond = true;
    }
    if (emitted_uncond || blk.has_trailing_barrier) {
      ++cur_suid;
    }
    if (!blk.addr_vec_targets.empty()) {
      cur_suid += 3;
    }
  }
  if (insns.empty()) {
    return 0;
  }

  struct StupidPseudoInfo {
    int born = 0;
    int dead = 0;
    int n_refs = 0;
    int n_calls = 0;
    bool live = false;
    bool changes_size = false;
    bool has_mode = false;
    RegModeInfo mode = {RtlMachineMode::kSi, ""};
  };
  absl::btree_map<int, StupidPseudoInfo> pseudos;
  auto record_mode = [&](int regno, const RtlExpr& reg_expr) {
    StupidPseudoInfo& info = pseudos[regno];
    const RegModeInfo cand{reg_expr.mode, reg_expr.raw_mode};
    if (!info.has_mode || ModeByteSize(cand) > ModeByteSize(info.mode) ||
        (ModeByteSize(cand) == ModeByteSize(info.mode) && IsFloatOrComplexFloatMode(cand) &&
         !IsFloatOrComplexFloatMode(info.mode))) {
      info.mode = cand;
      info.has_mode = true;
    }
  };

  std::vector<HardRegSet> after_insn_hard_regs(static_cast<size_t>(cur_suid + 3));
  HardRegSet regs_live;
  const HardRegSet fixed_regs = FixedRegSet(mips_cfg);
  const HardRegSet call_used_regs = CallUsedRegSet(mips_cfg);
  int last_call_suid = cur_suid + 1;

  auto stupid_mark_refs = [&](const auto& self, const RtlExpr& x, int suid) -> void {
    if (x.op == RtlOp::kSet || x.op == RtlOp::kClobber) {
      if (!x.children.empty()) {
        const RtlExpr& dst = x.children[0];
        const bool dst_is_reg = (dst.op == RtlOp::kReg && !dst.IsArgPointerReg());
        const bool dst_is_pseudo_subreg =
            (dst.op == RtlOp::kSubreg && !dst.children.empty() && dst.children[0].IsPseudoReg());
        if (dst_is_reg || dst_is_pseudo_subreg) {
          const RtlExpr& base_reg = dst_is_pseudo_subreg ? dst.children[0] : dst;
          const int regno = base_reg.RegNo();
          if (regno < kFirstPseudoRegister) {
            const int nw = HardRegnoNregs(regno, {dst.mode, dst.raw_mode}, mips_cfg);
            for (int j = 0; j < nw && regno + j < kFirstPseudoRegister; ++j) {
              regs_live.ClearBit(regno + j);
              after_insn_hard_regs[static_cast<size_t>(suid)].SetBit(regno + j);
              if (x.op == RtlOp::kClobber && suid > 0) {
                after_insn_hard_regs[static_cast<size_t>(suid - 1)].SetBit(regno + j);
              }
            }
          } else {
            record_mode(regno, base_reg);
            StupidPseudoInfo& info = pseudos[regno];
            const int wb = suid - (x.op == RtlOp::kClobber ? 1 : 0);
            info.born = wb;
            if (info.dead < wb + 2) {
              info.dead = wb + 2;
              info.live = true;
            }
            ++info.n_refs;
            if (last_call_suid < info.dead) {
              ++info.n_calls;
            }
          }
        }
      }
      if (x.op == RtlOp::kSet && x.children.size() >= 2) {
        self(self, x.children[1], suid);
        if (x.children[0].op != RtlOp::kReg) {
          self(self, x.children[0], suid);
        }
      }
      return;
    }
    if (x.op == RtlOp::kSubreg && !x.children.empty() && x.children[0].IsPseudoReg()) {
      const RtlExpr& inner = x.children[0];
      const RegModeInfo outer_m{x.mode, x.raw_mode};
      const RegModeInfo inner_m{inner.mode, inner.raw_mode};
      if (ModeByteSize(outer_m) != ModeByteSize(inner_m) &&
          (!IsFloatOrComplexFloatMode(outer_m) || !IsFloatOrComplexFloatMode(inner_m))) {
        pseudos[inner.RegNo()].changes_size = true;
      }
    }
    if (x.op == RtlOp::kReg) {
      if (!x.IsArgPointerReg()) {
        const int regno = x.RegNo();
        if (regno < kFirstPseudoRegister) {
          const int nw = HardRegnoNregs(regno, {x.mode, x.raw_mode}, mips_cfg);
          for (int j = 0; j < nw && regno + j < kFirstPseudoRegister; ++j) {
            regs_live.SetBit(regno + j);
          }
        } else {
          record_mode(regno, x);
          StupidPseudoInfo& info = pseudos[regno];
          info.born = suid;
          ++info.n_refs;
          if (!info.live) {
            info.live = true;
            info.dead = suid;
          }
        }
      }
      return;
    }
    for (size_t c = x.children.size(); c > 0; --c) {
      self(self, x.children[c - 1], suid);
    }
  };

  for (size_t idx = insns.size(); idx > 0; --idx) {
    const FlatStupidInsn& item = insns[idx - 1];
    after_insn_hard_regs[static_cast<size_t>(item.suid)].Ior(regs_live);
    stupid_mark_refs(stupid_mark_refs, item.pn.pattern, item.suid);
    if (item.is_call) {
      last_call_suid = item.suid;
      after_insn_hard_regs[static_cast<size_t>(item.suid)].Ior(call_used_regs);
      regs_live.AndCompl(call_used_regs);
      for (const RtlExpr& fu : item.pn.call_fusage) {
        stupid_mark_refs(stupid_mark_refs, fu, item.suid);
      }
    }
  }
  if (pseudos.size() < 2) {
    return 0;
  }

  absl::btree_map<int, RegModeInfo> pseudo_modes;
  std::vector<int> order;
  order.reserve(pseudos.size());
  for (const auto& [p, info] : pseudos) {
    pseudo_modes[p] = info.mode;
    order.push_back(p);
  }
  const absl::btree_map<int, PseudoRegClassChoice> reg_classes =
      ComputeMipsFloatPseudoRegClasses(cfg, mips_cfg, pseudo_modes);

  // Mirrors `stupid.c:287-306` (`stupid_reg_compare`).
  std::sort(order.begin(), order.end(), [&](int r1, int r2) {
    const StupidPseudoInfo& i1 = pseudos.at(r1);
    const StupidPseudoInfo& i2 = pseudos.at(r2);
    const int len1 = i1.dead - i1.born;
    const int len2 = i2.dead - i2.born;
    if (len1 != len2) {
      return len1 > len2;
    }
    if (i1.n_refs != i2.n_refs) {
      return i1.n_refs < i2.n_refs;
    }
    return r1 < r2;
  });

  auto stupid_find_reg = [&](MipsRegClass cls, const StupidPseudoInfo& info) -> int {
    if (cls == MipsRegClass::kNoRegs) {
      return -1;
    }
    HardRegSet used = fixed_regs;
    used.SetBit(kArgPointerRegnum);
    used.SetBit(kFramePointerRegnum);
    if (info.n_calls > 0) {
      used.Ior(call_used_regs);
    }
    const int lo_s = std::max(0, info.born);
    const int hi_s = std::min(info.dead, static_cast<int>(after_insn_hard_regs.size()));
    for (int s = lo_s; s < hi_s; ++s) {
      used.Ior(after_insn_hard_regs[static_cast<size_t>(s)]);
    }
    HardRegSet cls_regs = RegClassContents(cls);
    HardRegSet not_in_cls;
    for (int r = 0; r < kFirstPseudoRegister; ++r) {
      if (!cls_regs.TestBit(r)) {
        not_in_cls.SetBit(r);
      }
    }
    used.Ior(not_in_cls);
    if (info.changes_size && !mips_cfg.float_64bit) {
      used.Ior(RegClassContents(MipsRegClass::kFpRegs));
    }
    for (int r = 0; r < kFirstPseudoRegister; ++r) {
      if (used.TestBit(r) || !HardRegnoModeOk(r, info.mode, mips_cfg)) {
        continue;
      }
      const int nw = HardRegnoNregs(r, info.mode, mips_cfg);
      bool all_free = true;
      for (int j = 1; j < nw; ++j) {
        if (r + j >= kFirstPseudoRegister || used.TestBit(r + j)) {
          all_free = false;
          break;
        }
      }
      if (all_free) {
        for (int s = lo_s; s < hi_s; ++s) {
          for (int j = 0; j < nw; ++j) {
            after_insn_hard_regs[static_cast<size_t>(s)].SetBit(r + j);
          }
        }
        return r;
      }
    }
    return -1;
  };

  int mismatches = 0;
  for (int p : order) {
    const StupidPseudoInfo& info = pseudos.at(p);
    const auto ren_it = cfg.sideband.reg_renumber.find(p);
    const int target_hr = (ren_it != cfg.sideband.reg_renumber.end() && ren_it->second >= 0 &&
                           ren_it->second < kFirstPseudoRegister)
                              ? ren_it->second
                              : -1;
    MipsRegClass pref_cls = MipsRegClass::kGrRegs;
    MipsRegClass alt_cls = MipsRegClass::kNoRegs;
    if (const auto cls_it = reg_classes.find(p); cls_it != reg_classes.end()) {
      pref_cls = cls_it->second.pref_class;
      alt_cls = cls_it->second.alt_class;
    }
    int got = stupid_find_reg(pref_cls, info);
    if (got < 0 && alt_cls != MipsRegClass::kNoRegs) {
      got = stupid_find_reg(alt_cls, info);
    }
    if (got != target_hr) {
      ++mismatches;
    }
  }
  return mismatches;
}

// Mirrors `stupid.c:287-306` (`stupid_reg_compare`), `stupid.c:364-370`
// (`stupid_find_reg`), and `reload1.c:654-658` (`alter_reg(i, -1)`): at `-O0`,
// `stupid_life_analysis` breaks equal `(reg_where_dead - reg_where_born,
// reg_n_refs)` ties by ascending pseudo register number (`return r1 - r2`),
// scanning hard registers in ascending numerical order (`0..67`, since MIPS
// does not define `REG_ALLOC_ORDER` in `config/mips/mips.h`), while
// `alter_reg(i, -1)` assigns stack slots for spilled pseudos in ascending
// pseudo order. Alpha-rename allocated pseudos before spilled pseudos sorted by
// ascending target hard register (preserving relative order among spilled
// pseudos so `alter_reg` stack offsets stay invariant), updating all
// pseudo-keyed sidebands (`reg_renumber`, `reg_n_*`, `basic_block_live_at_start`,
// `pointer_regnos`, `spill_slots`, `loops`, `epilogue_delay_pattern`) and
// preserving `REG_NOTES` on all insns including top-level `CALL_INSN`s.
bool CanonicalizeO0StupidTieBreakOrder(RtlControlFlowGraph* cfg) {
  if (cfg == nullptr || cfg->rpo_blocks.empty()) {
    return false;
  }
  absl::btree_set<int> pseudos;
  auto collect = [&](const RtlExpr& e) {
    e.Visit([&](const RtlExpr& n) {
      if (n.IsPseudoReg()) {
        pseudos.insert(n.RegNo());
      }
    });
  };
  std::vector<std::vector<RtlPatternAndNotes>> parsed_blocks(cfg->rpo_blocks.size());
  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    const RtlBasicBlock& blk = cfg->rpo_blocks[b];
    parsed_blocks[b].reserve(blk.instructions.size());
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      auto pn = ParsePatternAndNotes(blk.instructions[i]);
      if (!pn.ok()) {
        return false;
      }
      if (i < blk.rtl_insns.size() && blk.rtl_insns[i].has_explicit_call_fusage &&
          !pn->has_explicit_call_fusage) {
        pn->has_explicit_call_fusage = true;
        pn->call_fusage = blk.rtl_insns[i].call_fusage;
      }
      collect(pn->pattern);
      for (const RtlRegNote& note : pn->reg_notes) {
        collect(note.datum);
      }
      for (const RtlExpr& fu : pn->call_fusage) {
        collect(fu);
      }
      parsed_blocks[b].push_back(std::move(*pn));
    }
  }
  std::optional<RtlPatternAndNotes> epilogue_delay_pn;
  if (cfg->sideband.epilogue_delay_pattern.has_value() &&
      !cfg->sideband.epilogue_delay_pattern->empty()) {
    if (auto ep = ParsePatternAndNotes(*cfg->sideband.epilogue_delay_pattern); ep.ok()) {
      collect(ep->pattern);
      for (const RtlRegNote& note : ep->reg_notes) {
        collect(note.datum);
      }
      epilogue_delay_pn = std::move(*ep);
    }
  }
  if (pseudos.size() < 2) {
    return false;
  }

  std::vector<int> sorted_ids(pseudos.begin(), pseudos.end());
  std::vector<int> ordered_members = sorted_ids;
  auto target_rank = [&](int p) {
    const auto it = cfg->sideband.reg_renumber.find(p);
    if (it == cfg->sideband.reg_renumber.end() || it->second < 0 ||
        it->second >= kFirstPseudoRegister) {
      return kFirstPseudoRegister + 1;
    }
    return it->second;
  };
  std::stable_sort(ordered_members.begin(), ordered_members.end(), [&](int a, int b) {
    const int ra = target_rank(a);
    const int rb = target_rank(b);
    if (ra != rb) {
      return ra < rb;
    }
    return a < b;
  });

  absl::btree_map<int, int> remap;
  bool any_change = false;
  for (size_t i = 0; i < sorted_ids.size(); ++i) {
    remap[ordered_members[i]] = sorted_ids[i];
    if (ordered_members[i] != sorted_ids[i]) {
      any_change = true;
    }
  }
  if (!any_change) {
    return false;
  }

  auto rewrite_reg = [&](RtlExpr& reg) {
    if (reg.IsPseudoReg()) {
      if (const auto it = remap.find(reg.RegNo()); it != remap.end()) {
        reg.SetRegNo(it->second);
      }
    }
  };
  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    RtlBasicBlock& blk = cfg->rpo_blocks[b];
    for (size_t i = 0; i < parsed_blocks[b].size(); ++i) {
      RtlPatternAndNotes& pn = parsed_blocks[b][i];
      pn.RewriteRegs(rewrite_reg);
      blk.instructions[i] = FormatGccPrintRtlPatternAndNotes(
          pn.pattern, pn.reg_notes, pn.bracketed_notes, /*call_fusage=*/{});
    }
    blk.SyncRtlInsnsFromInstructions();
    for (size_t i = 0; i < blk.rtl_insns.size() && i < parsed_blocks[b].size(); ++i) {
      if (parsed_blocks[b][i].has_explicit_call_fusage) {
        blk.rtl_insns[i].has_explicit_call_fusage = true;
        blk.rtl_insns[i].call_fusage = parsed_blocks[b][i].call_fusage;
      }
    }
  }
  if (epilogue_delay_pn.has_value()) {
    epilogue_delay_pn->RewriteRegs(rewrite_reg);
    cfg->sideband.epilogue_delay_pattern =
        FormatGccPrintRtlPatternAndNotes(epilogue_delay_pn->pattern, epilogue_delay_pn->reg_notes,
                                         epilogue_delay_pn->bracketed_notes, /*call_fusage=*/{});
  }

  auto remap_int_map = [&](auto* m) {
    std::decay_t<decltype(*m)> next;
    for (const auto& [k, v] : *m) {
      const auto it = remap.find(k);
      next[(it != remap.end()) ? it->second : k] = v;
    }
    *m = std::move(next);
  };
  remap_int_map(&cfg->sideband.reg_renumber);
  remap_int_map(&cfg->sideband.reg_n_refs);
  remap_int_map(&cfg->sideband.reg_n_sets);
  remap_int_map(&cfg->sideband.reg_n_deaths);
  remap_int_map(&cfg->sideband.reg_live_length);
  remap_int_map(&cfg->sideband.reg_n_calls_crossed);
  for (auto& [bb_id, live_set] : cfg->sideband.basic_block_live_at_start) {
    std::decay_t<decltype(live_set)> next_set;
    for (int r : live_set) {
      const auto it = remap.find(r);
      next_set.insert((it != remap.end()) ? it->second : r);
    }
    live_set = std::move(next_set);
  }
  if (!cfg->sideband.pointer_regnos.empty()) {
    for (int& ptr_reg : cfg->sideband.pointer_regnos) {
      if (const auto it = remap.find(ptr_reg); it != remap.end()) {
        ptr_reg = it->second;
      }
    }
    std::sort(cfg->sideband.pointer_regnos.begin(), cfg->sideband.pointer_regnos.end());
    cfg->sideband.pointer_regnos.erase(
        std::unique(cfg->sideband.pointer_regnos.begin(), cfg->sideband.pointer_regnos.end()),
        cfg->sideband.pointer_regnos.end());
  }
  for (RtlSpillSlotInfo& slot : cfg->sideband.spill_slots) {
    if (const auto it = remap.find(slot.recovered_pseudo_regno); it != remap.end()) {
      slot.recovered_pseudo_regno = it->second;
    }
  }
  for (RtlLoopInfo& loop : cfg->sideband.loops) {
    for (int& r : loop.hoisted_invariant_regnos) {
      if (const auto it = remap.find(r); it != remap.end()) {
        r = it->second;
      }
    }
  }
  return true;
}

RtlControlFlowGraph InvertStupidGlobalAlloc(const RtlControlFlowGraph& greg_cfg,
                                            const CompilationProfile& profile,
                                            const MipsTargetConfig& mips_cfg, int max_seen_regno) {
  RtlControlFlowGraph out = greg_cfg;
  out.pass = RtlPassKind::kLreg;
  out.sideband.max_regno = max_seen_regno;
  absl::erase_if(out.sideband.reg_renumber, [](const auto& kv) {
    return kv.first < kFirstPseudoRegister || kv.second < 0 || kv.second >= kFirstPseudoRegister;
  });
  const int before_mismatches = CountStupidAllocMismatches(out, mips_cfg);
  if (before_mismatches > 0) {
    RtlControlFlowGraph cand = out;
    if (CanonicalizeO0StupidTieBreakOrder(&cand) &&
        CountStupidAllocMismatches(cand, mips_cfg) < before_mismatches) {
      out = std::move(cand);
    }
  }
  ReconstructRtlLiveness(
      &out, profile,
      {.reload_completed = false, .update_reg_notes = false, .preserve_phantom_pseudos = true});
  return out;
}

void EnforceBlockAllocQuantityAtomicity(
    RtlControlFlowGraph* dst_out, const RtlControlFlowGraph& liveness_cfg,
    const MipsTargetConfig& mips_cfg, const absl::btree_set<int>& live_at_any_block_start,
    const absl::btree_map<int, PseudoLivenessSummary>& pseudo_summaries,
    const absl::btree_map<int, RegModeInfo>& pseudo_modes,
    const absl::btree_map<int, PseudoRegClassChoice>& float_pseudo_reg_classes,
    absl::btree_set<int>* atomicity_erased_pseudos) {
  for (size_t b = 0; b < dst_out->rpo_blocks.size(); ++b) {
    std::optional<LocalBlockAllocModel> model = BuildSingleBlockLocalAllocModel(
        b, dst_out, liveness_cfg, mips_cfg, live_at_any_block_start, pseudo_summaries, pseudo_modes,
        float_pseudo_reg_classes, /*bump_caller_saves_refs=*/false);
    if (!model.has_value()) {
      continue;
    }
    for (const LocalBlockQty& q : model->qtys) {
      if (q.first_reg < kFirstPseudoRegister || q.member_regs.empty()) {
        continue;
      }
      int base_hr = -2;
      bool invalid_local_qty = false;
      for (size_t mi = 0; mi < q.member_regs.size(); ++mi) {
        const int p = q.member_regs[mi];
        const int off = q.member_offsets[mi];
        const int thr = model->target_hr_by_pseudo.at(p);
        const int cand_base = (thr >= 0) ? (thr - off) : -1;
        if (mi == 0) {
          base_hr = cand_base;
        } else if (cand_base != base_hr) {
          invalid_local_qty = true;
          break;
        }
      }
      if (!invalid_local_qty && base_hr >= 0) {
        if (base_hr >= kFirstPseudoRegister || !HardRegnoModeOk(base_hr, q.mode, mips_cfg)) {
          invalid_local_qty = true;
        } else {
          HardRegSet allowed_cls = RegClassContents(q.min_class);
          allowed_cls.Ior(RegClassContents(q.alt_class));
          const int nregs = HardRegnoNregs(base_hr, q.mode, mips_cfg);
          for (int k = 0; k < nregs; ++k) {
            const int r = base_hr + k;
            if (r >= kFirstPseudoRegister || !allowed_cls.TestBit(r) ||
                model->fixed_regs.TestBit(r) || r == kArgPointerRegnum ||
                r == kFramePointerRegnum ||
                (q.calls_crossed > 0 && !mips_cfg.caller_saves &&
                 model->call_used_regs.TestBit(r))) {
              invalid_local_qty = true;
              break;
            }
          }
        }
      }
      if (invalid_local_qty) {
        for (int p : q.member_regs) {
          if (atomicity_erased_pseudos != nullptr) {
            if (auto ren_it = dst_out->sideband.reg_renumber.find(p);
                ren_it != dst_out->sideband.reg_renumber.end() && ren_it->second >= 0 &&
                ren_it->second < kFirstPseudoRegister) {
              atomicity_erased_pseudos->insert(p);
            }
          }
          dst_out->sideband.reg_renumber.erase(p);
        }
      }
    }
  }
}

bool RestoreLocalReloadHardRegUseOrder(const LocalBlockAllocModel& orig_m, int target_mismatches,
                                       const std::array<bool, 2>& class_exhausted,
                                       const std::array<bool, 2>& strict_reload_order,
                                       LocalBlockAllocModel* work_m);

void ReconcileSingleBlockLocalPriorities(
    size_t b, RtlControlFlowGraph* dst_out, const RtlControlFlowGraph& liveness_cfg,
    const MipsTargetConfig& mips_cfg, const absl::btree_set<int>& live_at_any_block_start,
    const absl::btree_map<int, PseudoLivenessSummary>& pseudo_summaries,
    const absl::btree_map<int, RegModeInfo>& pseudo_modes,
    const absl::btree_map<int, PseudoRegClassChoice>& float_pseudo_reg_classes,
    const std::array<bool, 2>& class_exhausted, const std::array<bool, 2>& strict_reload_order) {
  std::optional<LocalBlockAllocModel> model = BuildSingleBlockLocalAllocModel(
      b, dst_out, liveness_cfg, mips_cfg, live_at_any_block_start, pseudo_summaries, pseudo_modes,
      float_pseudo_reg_classes, /*bump_caller_saves_refs=*/true);
  if (!model.has_value() || model->eligible_pseudos.size() < 2) {
    return;
  }
  const LocalBlockAllocModel& m = *model;
  const auto& reg_offset = m.reg_offset;
  const HardRegSet& call_used = m.call_used_regs;

  const int init_mismatches = SimulateLocalBlockAlloc(m, nullptr);
  if (init_mismatches == 0 || m.qtys.size() <= 1) {
    return;
  }

  const int nq = static_cast<int>(m.qtys.size());
  auto qty_pri = [&](const LocalBlockAllocModel& mod, int q) {
    return ComputeLocalQtyPriority(mod.qtys[q].n_refs, mod.qtys[q].death - mod.qtys[q].birth,
                                   mod.qtys[q].size);
  };
  auto sort_pass2 = [&](const LocalBlockAllocModel& mod) {
    std::vector<int> ord(nq);
    for (int i = 0; i < nq; ++i) {
      ord[i] = i;
    }
    std::sort(ord.begin(), ord.end(), [&](int q1, int q2) {
      const int p1 = qty_pri(mod, q1);
      const int p2 = qty_pri(mod, q2);
      return (p1 != p2) ? (p1 > p2) : (q1 < q2);
    });
    return ord;
  };

  const std::vector<int> initial_order = sort_pass2(m);
  std::vector<int> initial_pos(nq, 0);
  for (int idx = 0; idx < nq; ++idx) {
    initial_pos[initial_order[idx]] = idx;
  }

  auto qty_target_hr = [&](int q) -> int {
    if (m.qtys[q].first_reg < kFirstPseudoRegister) {
      return -2;
    }
    const int p0 = m.qtys[q].first_reg;
    const int thr = m.target_hr_by_pseudo.at(p0);
    return (thr >= 0) ? (thr - reg_offset[p0]) : -1;
  };

  // Precompute per-quantity Pass-1 suggestion state (`local-alloc.c:1303-1325`)
  // and candidate hard-register classes so `realize_local_order` only enforces
  // priority inequalities between quantities that actually compete in the same
  // allocation phase and register class (avoiding spurious `reg_n_refs`
  // inflation that would perturb `reload1.c:3606` `order_regs_for_reload`).
  std::vector<HardRegSet> qty_cand_regs(nq);
  std::vector<int> qty_sugg_key(nq, 0);
  std::vector<bool> qty_pass1_settled(nq, false);
  for (int q = 0; q < nq; ++q) {
    HardRegSet cr = RegClassContents(m.qtys[q].min_class);
    if (m.qtys[q].alt_class != MipsRegClass::kNoRegs) {
      cr.Ior(RegClassContents(m.qtys[q].alt_class));
    }
    qty_cand_regs[q] = cr;
    qty_sugg_key[q] = (m.qtys[q].num_copy_sugg != 0) ? m.qtys[q].num_copy_sugg
                                                     : (m.qtys[q].num_sugg * kFirstPseudoRegister);
    const int thr = qty_target_hr(q);
    if (thr >= 0 && thr < kFirstPseudoRegister && qty_sugg_key[q] != 0) {
      const bool matches_sugg = (m.qtys[q].num_copy_sugg != 0)
                                    ? m.qtys[q].phys_copy_sugg.TestBit(thr)
                                    : m.qtys[q].phys_sugg.TestBit(thr);
      qty_pass1_settled[q] = matches_sugg;
    }
  }
  auto qtys_compete_in_priority = [&](int q, int other) {
    if (m.qtys[other].first_reg < kFirstPseudoRegister) {
      return false;
    }
    // `local-alloc.c:1491-1505` (`case 3:`): `qty_compare(0,1)`,
    // `qty_compare(1,2)`, `qty_compare(0,1)` directly couple all three
    // quantities' Pass-2 priorities regardless of Pass-1 settlement.
    if (nq == 3) {
      return true;
    }
    if ((qty_cand_regs[q].lo & qty_cand_regs[other].lo) == 0 &&
        (qty_cand_regs[q].hi & qty_cand_regs[other].hi) == 0) {
      return false;
    }
    if (qty_pass1_settled[q]) {
      return qty_sugg_key[other] == qty_sugg_key[q];
    }
    return !qty_pass1_settled[other];
  };

  // Realize an ordering `ord` via monotone right-to-left `qty_n_refs`
  // assignment on writeback-eligible pseudo quantities (`first_reg >=
  // kFirstPseudoRegister` with all members present in `reg_renumber`),
  // freezing non-local-renumbered quantities at `m.qtys[q].n_refs` so
  // `realize_local_order` matches the exact `reg_n_refs` written back below
  // (`global.c:388, 622`).
  LocalBlockAllocModel scratch_work_m = m;
  std::vector<int> orig_pri(nq, 0);
  std::vector<bool> qty_writable(nq, false);
  for (int q = 0; q < nq; ++q) {
    orig_pri[q] = qty_pri(m, q);
    if (m.qtys[q].first_reg >= kFirstPseudoRegister && !m.qtys[q].member_regs.empty()) {
      qty_writable[q] =
          std::all_of(m.qtys[q].member_regs.begin(), m.qtys[q].member_regs.end(),
                      [&](int p) { return dst_out->sideband.reg_renumber.contains(p); });
    }
  }
  std::vector<int> scratch_pri(nq, 0);
  int sim_calls = 0;
  int max_sim_calls = 12000;
  auto budget_exhausted = [&]() { return sim_calls >= max_sim_calls; };

  auto realize_local_order = [&](const std::vector<int>& ord, std::vector<int>* out_n_refs) -> int {
    for (int q = 0; q < nq; ++q) {
      scratch_work_m.qtys[q].n_refs = m.qtys[q].n_refs;
      scratch_pri[q] = orig_pri[q];
    }
    for (int k = nq - 1; k >= 0; --k) {
      const int q = ord[k];
      if (!qty_writable[q]) {
        continue;
      }
      int min_req_pri = 0;
      for (int r = k + 1; r < nq; ++r) {
        const int tail_q = ord[r];
        if (!qtys_compete_in_priority(q, tail_q)) {
          continue;
        }
        min_req_pri = std::max(min_req_pri, scratch_pri[tail_q] + ((q > tail_q) ? 1 : 0));
      }
      const int span = std::max(1, scratch_work_m.qtys[q].death - scratch_work_m.qtys[q].birth);
      const int min_refs = std::max(1, static_cast<int>(scratch_work_m.qtys[q].member_regs.size()));
      const int thr = qty_target_hr(q);
      int max_refs = 4096;
      if (thr == -1 && mips_cfg.caller_saves && scratch_work_m.qtys[q].calls_crossed > 0) {
        max_refs = std::max(min_refs, 4 * scratch_work_m.qtys[q].calls_crossed);
      }
      int lo_r = min_refs;
      if (thr >= 0 && mips_cfg.caller_saves && scratch_work_m.qtys[q].calls_crossed > 0 &&
          call_used.TestBit(thr)) {
        lo_r = std::max(lo_r, 4 * scratch_work_m.qtys[q].calls_crossed + 1);
      }
      const int hi_r = std::max(lo_r, max_refs);
      const int orig_r = m.qtys[q].n_refs;
      int prev_competing = -1;
      for (int p_idx = k - 1; p_idx >= 0; --p_idx) {
        if (qtys_compete_in_priority(q, ord[p_idx])) {
          prev_competing = ord[p_idx];
          break;
        }
      }
      if (orig_r >= lo_r && orig_r <= hi_r && orig_pri[q] >= min_req_pri &&
          (prev_competing < 0 ||
           orig_pri[q] <= orig_pri[prev_competing] - ((prev_competing > q) ? 1 : 0))) {
        scratch_work_m.qtys[q].n_refs = orig_r;
        scratch_pri[q] = orig_pri[q];
        continue;
      }
      int chosen_r = (thr == -1) ? lo_r : hi_r;
      if (ComputeLocalQtyPriority(hi_r, span, scratch_work_m.qtys[q].size) >= min_req_pri) {
        int l = lo_r;
        int h = hi_r;
        while (l < h) {
          const int mid = l + (h - l) / 2;
          if (ComputeLocalQtyPriority(mid, span, scratch_work_m.qtys[q].size) >= min_req_pri) {
            h = mid;
          } else {
            l = mid + 1;
          }
        }
        chosen_r = l;
      }
      scratch_work_m.qtys[q].n_refs = chosen_r;
      scratch_pri[q] = ComputeLocalQtyPriority(chosen_r, span, scratch_work_m.qtys[q].size);
    }
    ++sim_calls;
    const int realized_mis = SimulateLocalBlockAlloc(scratch_work_m, nullptr);
    if (out_n_refs != nullptr) {
      out_n_refs->resize(nq);
      for (int q = 0; q < nq; ++q) {
        (*out_n_refs)[q] = scratch_work_m.qtys[q].n_refs;
      }
    }
    return realized_mis;
  };

  std::vector<int> target_seed = initial_order;
  std::sort(target_seed.begin(), target_seed.end(), [&](int a, int b) {
    const int ta = qty_target_hr(a);
    const int tb = qty_target_hr(b);
    const int tier_a = (ta >= 0) ? 0 : (ta == -1 ? 1 : 2);
    const int tier_b = (tb >= 0) ? 0 : (tb == -1 ? 1 : 2);
    if (tier_a != tier_b) {
      return tier_a < tier_b;
    }
    if (ta >= 0 && tb >= 0) {
      const bool cs_a = (m.qtys[a].calls_crossed > 0 && call_used.TestBit(ta));
      const bool cs_b = (m.qtys[b].calls_crossed > 0 && call_used.TestBit(tb));
      if (cs_a != cs_b) {
        return !cs_a && cs_b;
      }
      if (ta != tb) {
        return ta < tb;
      }
    }
    return initial_pos[a] < initial_pos[b];
  });

  std::vector<int> best_n_refs(nq, 1);
  for (int q = 0; q < nq; ++q) {
    best_n_refs[q] = m.qtys[q].n_refs;
  }
  int best_mismatches = init_mismatches;

  auto build_conflict_qty_mask = [&](const std::vector<int>& n_refs_vec) {
    if (nq <= 3) {
      return std::vector<bool>(nq, true);
    }
    for (int q = 0; q < nq; ++q) {
      scratch_work_m.qtys[q].n_refs = n_refs_vec[q];
    }
    absl::btree_map<int, int> sim_hr;
    SimulateLocalBlockAlloc(scratch_work_m, nullptr, &sim_hr);
    std::vector<bool> mismatched_q(nq, false);
    HardRegSet conflict_hrs;
    for (int q = 0; q < nq; ++q) {
      if (scratch_work_m.qtys[q].first_reg < kFirstPseudoRegister) {
        continue;
      }
      for (int p : scratch_work_m.qtys[q].member_regs) {
        const int got = sim_hr[p];
        const int exp = scratch_work_m.target_hr_by_pseudo.at(p);
        if (got != exp) {
          mismatched_q[q] = true;
          const auto m_it = pseudo_modes.find(p);
          const RegModeInfo pm =
              (m_it != pseudo_modes.end()) ? m_it->second : RegModeInfo{RtlMachineMode::kSi, ""};
          if (got >= 0) {
            const int nregs = HardRegnoNregs(got, pm, mips_cfg);
            for (int r = got; r < got + nregs && r < kFirstPseudoRegister; ++r) {
              conflict_hrs.SetBit(r);
            }
          }
          if (exp >= 0) {
            const int nregs = HardRegnoNregs(exp, pm, mips_cfg);
            for (int r = exp; r < exp + nregs && r < kFirstPseudoRegister; ++r) {
              conflict_hrs.SetBit(r);
            }
          }
        }
      }
    }
    std::vector<bool> active_q = mismatched_q;
    for (int q = 0; q < nq; ++q) {
      if (active_q[q] || scratch_work_m.qtys[q].first_reg < kFirstPseudoRegister) {
        continue;
      }
      for (int p : scratch_work_m.qtys[q].member_regs) {
        const auto m_it = pseudo_modes.find(p);
        const RegModeInfo pm =
            (m_it != pseudo_modes.end()) ? m_it->second : RegModeInfo{RtlMachineMode::kSi, ""};
        for (int hr : {sim_hr[p], scratch_work_m.target_hr_by_pseudo.at(p)}) {
          if (hr >= 0) {
            const int nregs = HardRegnoNregs(hr, pm, mips_cfg);
            for (int r = hr; r < hr + nregs && r < kFirstPseudoRegister; ++r) {
              if (conflict_hrs.TestBit(r)) {
                active_q[q] = true;
                break;
              }
            }
          }
        }
        if (active_q[q]) {
          break;
        }
      }
    }
    bool changed = true;
    while (changed) {
      changed = false;
      for (int q = 0; q < nq; ++q) {
        if (active_q[q] || scratch_work_m.qtys[q].first_reg < kFirstPseudoRegister) {
          continue;
        }
        for (int a = 0; a < nq; ++a) {
          if (!active_q[a] || !ModesTieableForLocalAlloc(scratch_work_m.qtys[q].mode,
                                                         scratch_work_m.qtys[a].mode)) {
            continue;
          }
          if (std::max(scratch_work_m.qtys[q].birth, scratch_work_m.qtys[a].birth) <
              std::min(scratch_work_m.qtys[q].death, scratch_work_m.qtys[a].death)) {
            active_q[q] = true;
            changed = true;
            break;
          }
        }
      }
    }
    return active_q;
  };

  std::vector<int> cand(nq);
  auto climb_local = [&](std::vector<int> cur_order) {
    sim_calls = 0;
    max_sim_calls = (nq > 32) ? 12000 : 8000;
    std::vector<int> cur_n_refs;
    int cur_mis = realize_local_order(cur_order, &cur_n_refs);
    ++sim_calls;
    int cur_ideal_mis = SimulateLocalBlockAlloc(m, &cur_order);
    for (int iter = 0; iter < 64 && cur_mis > 0 && !budget_exhausted(); ++iter) {
      const std::vector<bool> active_q = build_conflict_qty_mask(cur_n_refs);
      std::vector<int> active_from;
      std::vector<int> active_to;
      for (int pos = 0; pos < nq; ++pos) {
        const int q = cur_order[pos];
        if (m.qtys[q].first_reg >= kFirstPseudoRegister && active_q[q]) {
          active_from.push_back(pos);
        }
        active_to.push_back(pos);
      }
      const bool first_improvement_mode = active_from.size() > 24;
      bool improved = false;
      std::vector<int> step_order = cur_order;
      std::vector<int> step_n_refs = cur_n_refs;
      int step_mis = cur_mis;
      int step_ideal_mis = cur_ideal_mis;
      for (int from : active_from) {
        for (int to : active_to) {
          if (from == to || budget_exhausted()) {
            continue;
          }
          cand.assign(cur_order.begin(), cur_order.end());
          if (from < to) {
            std::rotate(cand.begin() + from, cand.begin() + from + 1, cand.begin() + to + 1);
          } else {
            std::rotate(cand.begin() + to, cand.begin() + from, cand.begin() + from + 1);
          }
          ++sim_calls;
          const int ideal_mis = SimulateLocalBlockAlloc(m, &cand);
          if (ideal_mis > step_mis && ideal_mis >= step_ideal_mis) {
            continue;
          }
          const int real_mis = realize_local_order(cand, nullptr);
          if (real_mis < step_mis || (real_mis == step_mis && ideal_mis < step_ideal_mis)) {
            step_mis = real_mis;
            step_ideal_mis = ideal_mis;
            step_n_refs.resize(nq);
            for (int q = 0; q < nq; ++q) {
              step_n_refs[q] = scratch_work_m.qtys[q].n_refs;
            }
            step_order = cand;
            improved = true;
            if (step_mis == 0 || (first_improvement_mode && real_mis < cur_mis)) {
              break;
            }
          }
        }
        if (step_mis == 0 || (first_improvement_mode && improved) || budget_exhausted()) {
          break;
        }
      }
      if (!improved) {
        break;
      }
      cur_order = std::move(step_order);
      cur_n_refs = std::move(step_n_refs);
      cur_mis = step_mis;
      cur_ideal_mis = step_ideal_mis;
    }
    if (cur_mis < best_mismatches) {
      best_mismatches = cur_mis;
      best_n_refs = std::move(cur_n_refs);
    }
  };

  if (best_mismatches > 0) {
    climb_local(initial_order);
  }
  if (best_mismatches > 0) {
    climb_local(target_seed);
  }
  LocalBlockAllocModel best_work_m = m;
  for (int q = 0; q < nq; ++q) {
    best_work_m.qtys[q].n_refs = best_n_refs[q];
  }
  if (best_mismatches < init_mismatches) {
    if ((class_exhausted[0] || class_exhausted[1]) &&
        !RestoreLocalReloadHardRegUseOrder(m, best_mismatches, class_exhausted, strict_reload_order,
                                           &best_work_m)) {
      // Preserving `reload1.c:694, 1549-1875, 2216, 3606-3712`
      // (`order_regs_for_reload` / `new_spill_reg`) in an exhausted register
      // class with active reload spill demand takes strict precedence over
      // Pass 05 single-block `local-alloc` hint reconciliation.
      return;
    }
    for (int q = 0; q < nq; ++q) {
      if (qty_writable[q] && best_work_m.qtys[q].n_refs != m.qtys[q].n_refs) {
        const auto& members = best_work_m.qtys[q].member_regs;
        if (members.size() == 1) {
          dst_out->sideband.reg_n_refs[members[0]] = std::max(1, best_work_m.qtys[q].n_refs);
        } else {
          int tail_sum = 0;
          for (size_t mi = 1; mi < members.size(); ++mi) {
            dst_out->sideband.reg_n_refs[members[mi]] = 1;
            ++tail_sum;
          }
          dst_out->sideband.reg_n_refs[members[0]] =
              std::max(1, best_work_m.qtys[q].n_refs - tail_sum);
        }
      }
    }
  }
}

// Mirrors `reload1.c:694, 1549-1875, 2216, 3606-3712` (`order_regs_for_reload`,
// `hard_reg_use_compare`, `new_spill_reg`): when
// `ReconcileSingleBlockLocalPriorities` adjusts local `qty_n_refs` to match
// `block_alloc` order, preserve the natural `hard_reg_n_uses` relative order
// among hard registers in the same class (`FP_REGS` or `GR_REGS`) whenever an
// equivalent `block_alloc`-preserving `n_refs` assignment exists. Returns false
// iff an unresolvable `hard_reg_n_uses` inversion remains in a class where
// `strict_reload_order[cls]` is true (exhausted class with reload spill demand).
bool RestoreLocalReloadHardRegUseOrder(const LocalBlockAllocModel& orig_m, int target_mismatches,
                                       const std::array<bool, 2>& class_exhausted,
                                       const std::array<bool, 2>& strict_reload_order,
                                       LocalBlockAllocModel* work_m) {
  const int nq = static_cast<int>(work_m->qtys.size());
  auto qty_target = [&](const LocalBlockAllocModel& mod, int q) -> int {
    if (mod.qtys[q].first_reg < kFirstPseudoRegister) {
      return -1;
    }
    const int p0 = mod.qtys[q].first_reg;
    const auto it = mod.target_hr_by_pseudo.find(p0);
    if (it == mod.target_hr_by_pseudo.end() || it->second < 0) {
      return -1;
    }
    const int hr = it->second - mod.reg_offset[p0];
    return (hr >= 0 && hr < kFirstPseudoRegister) ? hr : -1;
  };
  auto same_reload_class = [](int r1, int r2) {
    const bool fp1 = (r1 >= kFirstFprRegnum && r1 <= kLastFprRegnum);
    const bool fp2 = (r2 >= kFirstFprRegnum && r2 <= kLastFprRegnum);
    if (fp1 != fp2) {
      return false;
    }
    return fp1 || (r1 >= 2 && r1 < kFirstFprRegnum && r2 >= 2 && r2 < kFirstFprRegnum);
  };
  auto compute_uses = [&](const LocalBlockAllocModel& mod) {
    std::array<int, kFirstPseudoRegister> uses{};
    for (int q = 0; q < nq; ++q) {
      const int hr = qty_target(mod, q);
      if (hr < 0) {
        continue;
      }
      const int nregs = HardRegnoNregs(hr, mod.qtys[q].mode, mod.mips_cfg);
      for (int k = hr; k < hr + nregs && k < kFirstPseudoRegister; ++k) {
        uses[k] += mod.qtys[q].n_refs;
      }
    }
    return uses;
  };

  std::array<std::vector<int>, kFirstPseudoRegister> qtys_by_hr;
  for (int q = 0; q < nq; ++q) {
    const int hr = qty_target(orig_m, q);
    if (hr >= 0 && !orig_m.fixed_regs.TestBit(hr)) {
      qtys_by_hr[hr].push_back(q);
    }
  }
  const std::array<int, kFirstPseudoRegister> orig_uses = compute_uses(orig_m);
  for (int iter = 0; iter < 16; ++iter) {
    const std::array<int, kFirstPseudoRegister> cur_uses = compute_uses(*work_m);
    bool fixed_any = false;
    for (int hr_lo = 0; hr_lo < kFirstPseudoRegister && !fixed_any; ++hr_lo) {
      if (orig_uses[hr_lo] <= 0 || qtys_by_hr[hr_lo].empty()) {
        continue;
      }
      const int cls_lo = (hr_lo >= kFirstFprRegnum && hr_lo <= kLastFprRegnum) ? 0 : 1;
      if (!class_exhausted[cls_lo]) {
        continue;
      }
      for (int hr_hi = 0; hr_hi < kFirstPseudoRegister && !fixed_any; ++hr_hi) {
        if (hr_hi == hr_lo || orig_uses[hr_hi] <= 0 || qtys_by_hr[hr_hi].empty() ||
            !same_reload_class(hr_lo, hr_hi) ||
            (cur_uses[hr_lo] == orig_uses[hr_lo] && cur_uses[hr_hi] == orig_uses[hr_hi])) {
          continue;
        }
        if (!(std::tie(orig_uses[hr_lo], hr_lo) < std::tie(orig_uses[hr_hi], hr_hi))) {
          continue;
        }
        if (std::tie(cur_uses[hr_lo], hr_lo) < std::tie(cur_uses[hr_hi], hr_hi)) {
          continue;
        }
        const int need_delta = cur_uses[hr_lo] - cur_uses[hr_hi] + (hr_lo > hr_hi ? 1 : 0);
        // Step A: raise a single quantity on `hr_hi` if `block_alloc` stays valid.
        for (int q_hi : qtys_by_hr[hr_hi]) {
          LocalBlockAllocModel cand = *work_m;
          cand.qtys[q_hi].n_refs += need_delta;
          if (SimulateLocalBlockAlloc(cand, nullptr) <= target_mismatches) {
            *work_m = std::move(cand);
            fixed_any = true;
            break;
          }
        }
        if (fixed_any) {
          break;
        }
        // Step B: pair a shorter-span `hr_lo` quantity with a longer-span `hr_hi`
        // quantity so `n_refs(hr_hi)` outpaces `n_refs(hr_lo)` at equal priority.
        for (int q_lo_bump : qtys_by_hr[hr_lo]) {
          const int span_lo =
              std::max(1, work_m->qtys[q_lo_bump].death - work_m->qtys[q_lo_bump].birth);
          for (int q_hi_bump : qtys_by_hr[hr_hi]) {
            const int span_hi =
                std::max(1, work_m->qtys[q_hi_bump].death - work_m->qtys[q_hi_bump].birth);
            if (span_hi <= span_lo) {
              continue;
            }
            LocalBlockAllocModel base = *work_m;
            for (int q_other : qtys_by_hr[hr_hi]) {
              if (q_other != q_hi_bump) {
                base.qtys[q_other].n_refs =
                    std::max(1, static_cast<int>(base.qtys[q_other].member_regs.size()));
              }
            }
            for (int q_other : qtys_by_hr[hr_lo]) {
              if (q_other != q_lo_bump) {
                base.qtys[q_other].n_refs =
                    std::max(static_cast<int>(base.qtys[q_other].member_regs.size()),
                             orig_m.qtys[q_other].n_refs);
              }
            }
            const int start_hi = std::max(1, orig_m.qtys[q_hi_bump].n_refs);
            for (int r_hi = start_hi; r_hi <= start_hi + 32; ++r_hi) {
              LocalBlockAllocModel cand = base;
              cand.qtys[q_hi_bump].n_refs = r_hi;
              const int pri_hi = ComputeLocalQtyPriority(r_hi, span_hi, cand.qtys[q_hi_bump].size) +
                                 (q_lo_bump > q_hi_bump ? 1 : 0);
              int r_lo = std::max(1, orig_m.qtys[q_lo_bump].n_refs);
              while (r_lo <= r_hi + 32 &&
                     ComputeLocalQtyPriority(r_lo, span_lo, cand.qtys[q_lo_bump].size) < pri_hi) {
                ++r_lo;
              }
              cand.qtys[q_lo_bump].n_refs = r_lo;
              const int new_lo_pri =
                  ComputeLocalQtyPriority(r_lo, span_lo, cand.qtys[q_lo_bump].size);
              const int old_lo_pri = ComputeLocalQtyPriority(work_m->qtys[q_lo_bump].n_refs,
                                                             span_lo, work_m->qtys[q_lo_bump].size);
              const int scale_above = (new_lo_pri / std::max(1, old_lo_pri)) + 1;
              for (int qa = 0; qa < nq; ++qa) {
                if (qa == q_lo_bump || qa == q_hi_bump ||
                    cand.qtys[qa].first_reg < kFirstPseudoRegister) {
                  continue;
                }
                const int hqa = qty_target(cand, qa);
                if (hqa < 0 || hqa == hr_lo || hqa == hr_hi || !same_reload_class(hqa, hr_lo)) {
                  continue;
                }
                const int span_a = std::max(1, cand.qtys[qa].death - cand.qtys[qa].birth);
                const int old_a_pri =
                    ComputeLocalQtyPriority(work_m->qtys[qa].n_refs, span_a, cand.qtys[qa].size);
                if (old_a_pri >= old_lo_pri) {
                  cand.qtys[qa].n_refs = std::min(4096, cand.qtys[qa].n_refs * scale_above);
                }
              }
              const auto cand_uses = compute_uses(cand);
              if (std::tie(cand_uses[hr_lo], hr_lo) < std::tie(cand_uses[hr_hi], hr_hi) &&
                  SimulateLocalBlockAlloc(cand, nullptr) <= target_mismatches) {
                *work_m = std::move(cand);
                fixed_any = true;
                break;
              }
            }
            if (fixed_any) {
              break;
            }
          }
          if (fixed_any) {
            break;
          }
        }
      }
    }
    if (!fixed_any) {
      break;
    }
  }
  const std::array<int, kFirstPseudoRegister> final_uses = compute_uses(*work_m);
  for (int hr_lo = 0; hr_lo < kFirstPseudoRegister; ++hr_lo) {
    if (orig_uses[hr_lo] <= 0 || qtys_by_hr[hr_lo].empty()) {
      continue;
    }
    const int cls_lo = (hr_lo >= kFirstFprRegnum && hr_lo <= kLastFprRegnum) ? 0 : 1;
    if (!strict_reload_order[cls_lo]) {
      continue;
    }
    for (int hr_hi = 0; hr_hi < kFirstPseudoRegister; ++hr_hi) {
      if (hr_hi == hr_lo || orig_uses[hr_hi] <= 0 || qtys_by_hr[hr_hi].empty() ||
          !same_reload_class(hr_lo, hr_hi)) {
        continue;
      }
      if (std::tie(orig_uses[hr_lo], hr_lo) < std::tie(orig_uses[hr_hi], hr_hi) &&
          !(std::tie(final_uses[hr_lo], hr_lo) < std::tie(final_uses[hr_hi], hr_hi))) {
        return false;
      }
    }
  }
  return true;
}

// Mirrors `reload1.c:694, 1549-1875, 2216`: `potential_reload_regs` ordering
// among occupied hard registers (`hard_reg_n_uses[r].uses > 0`) only affects
// `new_spill_reg()` when `reload()` actually needs spill registers in that
// class (spilled pseudos, unallocated `(scratch)` operands, or >=32KB frame
// elimination offsets in `GR_REGS`).
std::array<bool, 2> ComputeReloadSpillDemand(
    const ParsedGlobalAllocCfg& parsed_cfg, const RtlControlFlowGraph& base_greg_cfg,
    const absl::btree_map<int, PseudoLivenessSummary>& pseudo_summaries,
    const absl::btree_map<int, RegModeInfo>& pseudo_modes) {
  // MIPS 16-bit signed `SMALL_INT` / `GO_IF_LEGITIMATE_ADDRESS` upper bound
  // (`config/mips/mips.h:1507, 2319-2320`: `0x7fff == 32767`) minus conservative
  // saved-register, outgoing-arg, and access-width headroom (`67` bytes) above
  // which frame-pointer elimination offsets can exceed `SMALL_INT` and require
  // a `GR_REGS` reload spill register.
  constexpr int kMipsMaxSmallIntOffset = 32767;
  constexpr int kMipsFrameEliminationHeadroomBytes = 67;
  constexpr int kLargeFrameGrSpillDemandThresholdBytes =
      kMipsMaxSmallIntOffset - kMipsFrameEliminationHeadroomBytes;
  std::array<bool, 2> demand = {
      false, base_greg_cfg.sideband.frame_size_bytes >= kLargeFrameGrSpillDemandThresholdBytes};
  for (const auto& [p, _] : pseudo_summaries) {
    if (p < kFirstPseudoRegister || base_greg_cfg.sideband.reg_renumber.contains(p)) {
      continue;
    }
    const auto mit = pseudo_modes.find(p);
    const bool is_fp = (mit != pseudo_modes.end() && (mit->second.mode == RtlMachineMode::kSf ||
                                                      mit->second.mode == RtlMachineMode::kDf));
    demand[is_fp ? 0 : 1] = true;
  }
  if (!demand[0] || !demand[1]) {
    for (const ParsedGlobalAllocCfg::BlockInsns& blk : parsed_cfg.blocks) {
      for (size_t i = 0; i < blk.out_insns.size(); ++i) {
        if (!blk.out_valid[i]) {
          continue;
        }
        blk.out_insns[i].pattern.Visit([&](const RtlExpr& n) {
          if (n.op == RtlOp::kScratch) {
            const bool is_fp = (n.mode == RtlMachineMode::kSf || n.mode == RtlMachineMode::kDf);
            demand[is_fp ? 0 : 1] = true;
          }
        });
      }
    }
  }
  return demand;
}

std::array<bool, 2> ComputeReloadClassExhaustion(
    const RtlControlFlowGraph& cfg, const absl::flat_hash_map<int, int>& orig_reg_n_refs,
    const RtlControlFlowGraph& base_greg_cfg, const MipsTargetConfig& mips_cfg,
    const absl::btree_map<int, RegModeInfo>& pseudo_modes, const HardRegSet& scratch_hard_regs) {
  std::array<int, kFirstPseudoRegister> orig_uses{};
  for (const auto& [p, hr] : base_greg_cfg.sideband.reg_renumber) {
    if (p < kFirstPseudoRegister || hr < 0 || hr >= kFirstPseudoRegister) {
      continue;
    }
    const auto rit = orig_reg_n_refs.find(p);
    if (rit == orig_reg_n_refs.end() || rit->second <= 0) {
      continue;
    }
    const auto mit = pseudo_modes.find(p);
    const RegModeInfo pm =
        (mit != pseudo_modes.end()) ? mit->second : RegModeInfo{RtlMachineMode::kSi, ""};
    const int nregs = HardRegnoNregs(hr, pm, mips_cfg);
    for (int k = hr; k < hr + nregs && k < kFirstPseudoRegister; ++k) {
      orig_uses[k] += rit->second;
    }
  }
  // Mirrors `reload1.c:486, 3651-3662` (`regs_explicitly_used`): hard registers
  // appearing explicitly in the RTL receive `hard_reg_n_uses[i].uses += large + 1`
  // and `SET_HARD_REG_BIT (bad_spill_regs, i)`, so they are never zero-use
  // reload spill registers.
  HardRegSet explicitly_used;
  for (const RtlBasicBlock& blk : cfg.rpo_blocks) {
    for (const std::string& insn_str : blk.instructions) {
      auto pn = ParsePatternAndNotes(insn_str);
      if (!pn.ok()) {
        continue;
      }
      pn->pattern.Visit([&](const RtlExpr& n) {
        if (n.IsHardReg()) {
          const int hr = n.RegNo();
          const int nw = HardRegnoNregs(hr, {n.mode, ""}, mips_cfg);
          for (int k = hr; k < hr + nw && k < kFirstPseudoRegister; ++k) {
            explicitly_used.SetBit(k);
          }
        }
      });
    }
  }
  const HardRegSet fixed = FixedRegSet(mips_cfg);
  int free_fp = 0;
  for (int r = kFirstFprRegnum; r <= kLastFprRegnum; r += 2) {
    if (!fixed.TestBit(r) && !scratch_hard_regs.TestBit(r) && !explicitly_used.TestBit(r) &&
        orig_uses[r] == 0) {
      ++free_fp;
    }
  }
  int free_gr = 0;
  for (int r = 2; r <= 25; ++r) {
    if (!fixed.TestBit(r) && !scratch_hard_regs.TestBit(r) && !explicitly_used.TestBit(r) &&
        orig_uses[r] == 0) {
      ++free_gr;
    }
  }
  // `reload1.c:3681-3712` (`order_regs_for_reload`): registers with
  // `hard_reg_n_uses == 0` precede occupied registers in `potential_reload_regs`,
  // while multi-operand/scratch MIPS patterns (`adddi3`, `ffssi2`,
  // `movstrsi_internal`) can need up to 3-4 GR spill regs or 3 FP spill regs,
  // so `hard_reg_use_compare` influences spill choice whenever fewer than 4
  // zero-use GRs or 3 zero-use FPRs remain.
  return {free_fp < 3, free_gr < 4};
}

void PreserveReloadHardRegUseOrderAcrossPhases(
    RtlControlFlowGraph* dst_out, const RtlControlFlowGraph& liveness_cfg,
    const absl::flat_hash_map<int, int>& orig_reg_n_refs, const RtlControlFlowGraph& base_greg_cfg,
    const MipsTargetConfig& mips_cfg, const absl::btree_set<int>& live_at_any_block_start,
    const absl::btree_map<int, PseudoLivenessSummary>& pseudo_summaries,
    const absl::btree_map<int, RegModeInfo>& pseudo_modes,
    const absl::btree_map<int, PseudoRegClassChoice>& float_pseudo_reg_classes,
    const HardRegSet& scratch_hard_regs, const std::array<bool, 2>& class_exhausted,
    const ParsedGlobalAllocCfg* parsed_cache = nullptr) {
  if (!class_exhausted[0] && !class_exhausted[1]) {
    return;
  }
  auto compute_all_uses = [&](const absl::flat_hash_map<int, int>& refs_map) {
    std::array<int, kFirstPseudoRegister> uses{};
    for (const auto& [p, hr] : base_greg_cfg.sideband.reg_renumber) {
      if (p < kFirstPseudoRegister || hr < 0 || hr >= kFirstPseudoRegister) {
        continue;
      }
      const auto rit = refs_map.find(p);
      if (rit == refs_map.end() || rit->second <= 0) {
        continue;
      }
      const auto mit = pseudo_modes.find(p);
      const RegModeInfo pm =
          (mit != pseudo_modes.end()) ? mit->second : RegModeInfo{RtlMachineMode::kSi, ""};
      const int nregs = HardRegnoNregs(hr, pm, mips_cfg);
      for (int k = hr; k < hr + nregs && k < kFirstPseudoRegister; ++k) {
        uses[k] += rit->second;
      }
    }
    return uses;
  };
  const std::array<int, kFirstPseudoRegister> orig_uses = compute_all_uses(orig_reg_n_refs);
  std::array<int, kFirstPseudoRegister> cur_uses = compute_all_uses(dst_out->sideband.reg_n_refs);

  // Compute the smallest uniform integer scale factor `scale >= 2` for global
  // allocnos in each exhausted register class (`FP_REGS` / `GR_REGS`) whenever a
  // local `n_refs` bump inverted `reload1.c:3606` (`order_regs_for_reload`)
  // against a global hard register. Because `global.c:594-601`
  // (`allocno_compare`) scales as `FloorLog2(n_refs) * n_refs * size / len`,
  // multiplying `n_refs` by `scale` can shift relative priorities across
  // differing `(n_refs, size)` pairs (e.g., `SF` size 1 vs `DF` size 2), so
  // verify against `SimulateGlobalAlloc`, re-reconcile if needed, and roll back
  // any scaling that regresses global allocation fidelity.
  const GlobalAllocModel before_m = BuildGlobalAllocModel(
      *dst_out, liveness_cfg, base_greg_cfg, mips_cfg, pseudo_summaries, pseudo_modes,
      float_pseudo_reg_classes, scratch_hard_regs, parsed_cache);
  const SimResult before_sim = before_m.max_allocno > 0
                                   ? SimulateGlobalAlloc(before_m, SortAllocnoOrder(before_m))
                                   : SimResult{};
  const HardRegSet call_used = CallUsedRegSet(mips_cfg);
  std::array<int, 2> global_scales = {1, 1};
  std::array<int, 2> local_scales = {1, 1};
  std::array<std::pair<int, int>, 2> min_local_orig_ranks = {
      std::make_pair(std::numeric_limits<int>::max(), kFirstPseudoRegister),
      std::make_pair(std::numeric_limits<int>::max(), kFirstPseudoRegister),
  };

  auto classify_hr_owners = [&](int target_hr, bool* has_global_out, bool* has_local_out,
                                int* global_uses_out, int* local_uses_out) {
    *has_global_out = false;
    *has_local_out = false;
    *global_uses_out = 0;
    *local_uses_out = 0;
    for (const auto& [p, hr] : base_greg_cfg.sideband.reg_renumber) {
      if (p < kFirstPseudoRegister || hr < 0) {
        continue;
      }
      const auto mit = pseudo_modes.find(p);
      const RegModeInfo pm =
          (mit != pseudo_modes.end()) ? mit->second : RegModeInfo{RtlMachineMode::kSi, ""};
      const int nregs = HardRegnoNregs(hr, pm, mips_cfg);
      if (target_hr >= hr && target_hr < hr + nregs) {
        const auto rit = dst_out->sideband.reg_n_refs.find(p);
        const int refs =
            (rit != dst_out->sideband.reg_n_refs.end() && rit->second > 0) ? rit->second : 0;
        if (!dst_out->sideband.reg_renumber.contains(p)) {
          *has_global_out = true;
          *global_uses_out += refs;
        } else {
          *has_local_out = true;
          *local_uses_out += refs;
        }
      }
    }
  };

  for (int cls = 0; cls < 2; ++cls) {
    if (!class_exhausted[cls]) {
      continue;
    }
    auto in_cls = [cls](int r) {
      return cls == 0 ? (r >= kFirstFprRegnum && r <= kLastFprRegnum)
                      : (r >= 2 && r < kFirstFprRegnum);
    };
    for (int hr_lo = 0; hr_lo < kFirstPseudoRegister; ++hr_lo) {
      if (!in_cls(hr_lo) || orig_uses[hr_lo] <= 0 || cur_uses[hr_lo] <= orig_uses[hr_lo]) {
        continue;
      }
      bool lo_has_global = false;
      bool lo_has_local = false;
      int lo_global_uses = 0;
      int lo_local_uses = 0;
      classify_hr_owners(hr_lo, &lo_has_global, &lo_has_local, &lo_global_uses, &lo_local_uses);
      for (int hr_hi = 0; hr_hi < kFirstPseudoRegister; ++hr_hi) {
        if (hr_hi == hr_lo || !in_cls(hr_hi) || orig_uses[hr_hi] <= 0 || cur_uses[hr_hi] <= 0) {
          continue;
        }
        if (!(std::tie(orig_uses[hr_lo], hr_lo) < std::tie(orig_uses[hr_hi], hr_hi))) {
          continue;
        }
        if (std::tie(cur_uses[hr_lo], hr_lo) < std::tie(cur_uses[hr_hi], hr_hi)) {
          continue;
        }
        bool hi_has_global = false;
        bool hi_has_local = false;
        int hi_global_uses = 0;
        int hi_local_uses = 0;
        classify_hr_owners(hr_hi, &hi_has_global, &hi_has_local, &hi_global_uses, &hi_local_uses);
        const int target_hi = cur_uses[hr_lo] + (hr_lo > hr_hi ? 1 : 0);
        if (!lo_has_global && hi_has_global && hi_global_uses > 0) {
          const int need_global = std::max(1, target_hi - hi_local_uses);
          const int need_scale = (need_global + hi_global_uses - 1) / hi_global_uses;
          global_scales[cls] = std::max(global_scales[cls], need_scale);
        } else if (lo_has_global && !lo_has_local && !hi_has_global && hi_has_local &&
                   hi_local_uses > 0) {
          const int need_scale = (target_hi + hi_local_uses - 1) / hi_local_uses;
          local_scales[cls] = std::max(local_scales[cls], need_scale);
          min_local_orig_ranks[cls] =
              std::min(min_local_orig_ranks[cls], std::make_pair(orig_uses[hr_hi], hr_hi));
        }
      }
    }
  }

  auto verify_or_rollback = [&](const absl::flat_hash_map<int, int>& saved_refs,
                                const absl::flat_hash_map<int, int>& saved_lens) {
    if (before_m.max_allocno == 0) {
      return;
    }
    GlobalAllocModel after_m = BuildGlobalAllocModel(
        *dst_out, liveness_cfg, base_greg_cfg, mips_cfg, pseudo_summaries, pseudo_modes,
        float_pseudo_reg_classes, scratch_hard_regs, parsed_cache);
    SimResult after_sim = SimulateGlobalAlloc(after_m, SortAllocnoOrder(after_m));
    if (SimScore(after_sim) > SimScore(before_sim)) {
      ReconcileGlobalAllocPriorities(dst_out, liveness_cfg, base_greg_cfg, mips_cfg,
                                     live_at_any_block_start, pseudo_summaries, pseudo_modes,
                                     float_pseudo_reg_classes, scratch_hard_regs, parsed_cache);
      after_m = BuildGlobalAllocModel(*dst_out, liveness_cfg, base_greg_cfg, mips_cfg,
                                      pseudo_summaries, pseudo_modes, float_pseudo_reg_classes,
                                      scratch_hard_regs, parsed_cache);
      after_sim = SimulateGlobalAlloc(after_m, SortAllocnoOrder(after_m));
      if (SimScore(after_sim) > SimScore(before_sim)) {
        dst_out->sideband.reg_n_refs = saved_refs;
        dst_out->sideband.reg_live_length = saved_lens;
      }
    }
  };

  {
    const auto saved_refs = dst_out->sideband.reg_n_refs;
    const auto saved_lens = dst_out->sideband.reg_live_length;
    bool scaled_global = false;
    for (int cls = 0; cls < 2; ++cls) {
      if (global_scales[cls] <= 1) {
        continue;
      }
      auto in_cls = [cls](int r) {
        return cls == 0 ? (r >= kFirstFprRegnum && r <= kLastFprRegnum)
                        : (r >= 2 && r < kFirstFprRegnum);
      };
      for (const auto& [p, hr] : base_greg_cfg.sideband.reg_renumber) {
        if (p < kFirstPseudoRegister || hr < 0 || !in_cls(hr) ||
            dst_out->sideband.reg_renumber.contains(p)) {
          continue;
        }
        auto rit = dst_out->sideband.reg_n_refs.find(p);
        if (rit == dst_out->sideband.reg_n_refs.end() || rit->second <= 0) {
          continue;
        }
        const auto cc_it = dst_out->sideband.reg_n_calls_crossed.find(p);
        const int cc = (cc_it != dst_out->sideband.reg_n_calls_crossed.end()) ? cc_it->second : 0;
        if (mips_cfg.caller_saves && cc > 0 && call_used.TestBit(hr) && rit->second <= 4 * cc) {
          continue;
        }
        const int scaled_val = std::min(4096, rit->second * global_scales[cls]);
        if (scaled_val != rit->second) {
          rit->second = scaled_val;
          scaled_global = true;
        }
      }
    }
    if (scaled_global) {
      verify_or_rollback(saved_refs, saved_lens);
    }
  }

  if (local_scales[0] > 1 || local_scales[1] > 1) {
    auto count_local_mismatches = [&]() {
      int total = 0;
      for (size_t b = 0; b < dst_out->rpo_blocks.size(); ++b) {
        std::optional<LocalBlockAllocModel> lm = BuildSingleBlockLocalAllocModel(
            b, dst_out, liveness_cfg, mips_cfg, live_at_any_block_start, pseudo_summaries,
            pseudo_modes, float_pseudo_reg_classes, /*bump_caller_saves_refs=*/true);
        if (lm.has_value()) {
          total += SimulateLocalBlockAlloc(*lm, nullptr);
        }
      }
      return total;
    };
    const int before_local_mis = count_local_mismatches();
    const auto saved_refs = dst_out->sideband.reg_n_refs;
    const auto saved_lens = dst_out->sideband.reg_live_length;
    bool scaled_local = false;
    for (int cls = 0; cls < 2; ++cls) {
      if (local_scales[cls] <= 1) {
        continue;
      }
      auto in_cls = [cls](int r) {
        return cls == 0 ? (r >= kFirstFprRegnum && r <= kLastFprRegnum)
                        : (r >= 2 && r < kFirstFprRegnum);
      };
      for (const auto& [p, hr] : dst_out->sideband.reg_renumber) {
        if (p < kFirstPseudoRegister || hr < 0 || !in_cls(hr)) {
          continue;
        }
        const auto mit = pseudo_modes.find(p);
        const RegModeInfo pm =
            (mit != pseudo_modes.end()) ? mit->second : RegModeInfo{RtlMachineMode::kSi, ""};
        const int nregs = HardRegnoNregs(hr, pm, mips_cfg);
        bool qualifies = false;
        for (int k = hr; k < hr + nregs && k < kFirstPseudoRegister; ++k) {
          if (orig_uses[k] > 0 && std::make_pair(orig_uses[k], k) >= min_local_orig_ranks[cls]) {
            qualifies = true;
            break;
          }
        }
        if (!qualifies) {
          continue;
        }
        auto rit = dst_out->sideband.reg_n_refs.find(p);
        if (rit == dst_out->sideband.reg_n_refs.end() || rit->second <= 0) {
          continue;
        }
        const int scaled_val = std::min(4096, rit->second * local_scales[cls]);
        if (scaled_val != rit->second) {
          rit->second = scaled_val;
          if (auto lit = dst_out->sideband.reg_live_length.find(p);
              lit != dst_out->sideband.reg_live_length.end() && lit->second > 0) {
            lit->second = std::min(1000000, lit->second * local_scales[cls]);
          }
          scaled_local = true;
        }
      }
    }
    if (scaled_local) {
      if (count_local_mismatches() > before_local_mis) {
        dst_out->sideband.reg_n_refs = saved_refs;
        dst_out->sideband.reg_live_length = saved_lens;
      } else {
        verify_or_rollback(saved_refs, saved_lens);
      }
    }
  }

  // Mirrors `reload1.c:3628-3638, 3700-3712` (`order_regs_for_reload` /
  // `hard_reg_use_compare`): when `ReconcileGlobalAllocPriorities` inflated a
  // global allocno's `reg_n_refs` on `hr_lo` above a global hard register
  // `hr_hi` that originally had strictly higher `(uses, regno)`, raise a global
  // pseudo on `hr_hi` (proportionally scaling `reg_live_length` to preserve
  // `global.c:594-601` `allocno_compare` priority) and roll back on any
  // simulation regression.
  {
    const auto saved_refs = dst_out->sideband.reg_n_refs;
    const auto saved_lens = dst_out->sideband.reg_live_length;
    const HardRegSet fixed_regs = FixedRegSet(mips_cfg);
    cur_uses = compute_all_uses(dst_out->sideband.reg_n_refs);
    bool bumped_global_pair = false;
    for (int cls = 0; cls < 2; ++cls) {
      if (!class_exhausted[cls]) {
        continue;
      }
      auto in_cls = [cls](int r) {
        return cls == 0 ? (r >= kFirstFprRegnum && r <= kLastFprRegnum)
                        : (r >= 2 && r < kFirstFprRegnum);
      };
      std::vector<int> ordered_hrs;
      for (int hr = 0; hr < kFirstPseudoRegister; ++hr) {
        if (in_cls(hr) && !fixed_regs.TestBit(hr) && hr != kFramePointerRegnum &&
            orig_uses[hr] > 0 && cur_uses[hr] > 0) {
          ordered_hrs.push_back(hr);
        }
      }
      std::sort(ordered_hrs.begin(), ordered_hrs.end(), [&](int a, int b) {
        return std::tie(orig_uses[a], a) < std::tie(orig_uses[b], b);
      });
      for (int iter = 0; iter < 16; ++iter) {
        bool iter_changed = false;
        for (size_t hi_idx = 1; hi_idx < ordered_hrs.size(); ++hi_idx) {
          const int hr_hi = ordered_hrs[hi_idx];
          bool hi_has_global = false;
          bool hi_has_local = false;
          int hi_global_uses = 0;
          int hi_local_uses = 0;
          classify_hr_owners(hr_hi, &hi_has_global, &hi_has_local, &hi_global_uses, &hi_local_uses);
          if (!hi_has_global || hi_global_uses <= 0) {
            continue;
          }
          int need_target = cur_uses[hr_hi];
          for (size_t lo_idx = 0; lo_idx < hi_idx; ++lo_idx) {
            const int hr_lo = ordered_hrs[lo_idx];
            if (cur_uses[hr_lo] <= orig_uses[hr_lo]) {
              continue;
            }
            if (std::tie(cur_uses[hr_lo], hr_lo) < std::tie(need_target, hr_hi)) {
              continue;
            }
            bool lo_has_global = false;
            bool lo_has_local = false;
            int lo_global_uses = 0;
            int lo_local_uses = 0;
            classify_hr_owners(hr_lo, &lo_has_global, &lo_has_local, &lo_global_uses,
                               &lo_local_uses);
            if (!lo_has_global) {
              continue;
            }
            need_target = std::max(need_target, cur_uses[hr_lo] + (hr_lo > hr_hi ? 1 : 0));
          }
          const int need_delta = need_target - cur_uses[hr_hi];
          if (need_delta <= 0) {
            continue;
          }
          int best_p = -1;
          int best_p_hr = -1;
          int best_p_nregs = kFirstPseudoRegister;
          int best_p_refs = -1;
          for (const auto& [p, p_hr] : base_greg_cfg.sideband.reg_renumber) {
            if (p < kFirstPseudoRegister || p_hr < 0 ||
                dst_out->sideband.reg_renumber.contains(p)) {
              continue;
            }
            const auto mit = pseudo_modes.find(p);
            const RegModeInfo pm =
                (mit != pseudo_modes.end()) ? mit->second : RegModeInfo{RtlMachineMode::kSi, ""};
            const int p_nregs = HardRegnoNregs(p_hr, pm, mips_cfg);
            if (hr_hi < p_hr || hr_hi >= p_hr + p_nregs) {
              continue;
            }
            const auto rit = dst_out->sideband.reg_n_refs.find(p);
            if (rit == dst_out->sideband.reg_n_refs.end() || rit->second <= 0) {
              continue;
            }
            const auto cc_it = dst_out->sideband.reg_n_calls_crossed.find(p);
            const int cc =
                (cc_it != dst_out->sideband.reg_n_calls_crossed.end()) ? cc_it->second : 0;
            if (mips_cfg.caller_saves && cc > 0 && call_used.TestBit(p_hr) &&
                rit->second <= 4 * cc) {
              continue;
            }
            if (best_p < 0 || std::make_tuple(p_nregs, -rit->second, p) <
                                  std::make_tuple(best_p_nregs, -best_p_refs, best_p)) {
              best_p = p;
              best_p_hr = p_hr;
              best_p_nregs = p_nregs;
              best_p_refs = rit->second;
            }
          }
          if (best_p < 0) {
            continue;
          }
          const int old_refs = best_p_refs;
          const int new_refs = std::min(4096, old_refs + need_delta);
          if (new_refs <= old_refs) {
            continue;
          }
          dst_out->sideband.reg_n_refs[best_p] = new_refs;
          const auto lit = dst_out->sideband.reg_live_length.find(best_p);
          if (lit != dst_out->sideband.reg_live_length.end() && lit->second > 0) {
            const int old_len = lit->second;
            const auto mit = pseudo_modes.find(best_p);
            const RegModeInfo pm =
                (mit != pseudo_modes.end()) ? mit->second : RegModeInfo{RtlMachineMode::kSi, ""};
            const int sz = std::max(1, PseudoRegnoSize(pm, mips_cfg));
            const int old_pri = ComputeAllocnoPriority(old_refs, old_len, sz);
            const int old_lg = FloorLog2(old_refs);
            const int new_lg = FloorLog2(new_refs);
            if (old_lg > 0 && new_lg > 0) {
              const double ratio = (static_cast<double>(new_lg) * new_refs) /
                                   (static_cast<double>(old_lg) * old_refs);
              const int approx_len =
                  std::clamp(static_cast<int>(std::llround(old_len * ratio)), 1, 1000000);
              int best_len = approx_len;
              int best_diff = std::numeric_limits<int>::max();
              for (int l = std::max(1, approx_len - 2); l <= std::min(1000000, approx_len + 2);
                   ++l) {
                const int diff = std::abs(ComputeAllocnoPriority(new_refs, l, sz) - old_pri);
                if (diff < best_diff) {
                  best_diff = diff;
                  best_len = l;
                }
              }
              lit->second = best_len;
            }
          }
          for (int k = best_p_hr; k < best_p_hr + best_p_nregs && k < kFirstPseudoRegister; ++k) {
            cur_uses[k] += (new_refs - old_refs);
          }
          bumped_global_pair = true;
          iter_changed = true;
        }
        if (!iter_changed) {
          break;
        }
      }
    }
    if (bumped_global_pair) {
      verify_or_rollback(saved_refs, saved_lens);
    }
  }
}

void ReconcileLocalBlockAllocPriorities(
    RtlControlFlowGraph* dst_out, const RtlControlFlowGraph& liveness_cfg,
    const MipsTargetConfig& mips_cfg, const absl::btree_set<int>& live_at_any_block_start,
    const absl::btree_map<int, PseudoLivenessSummary>& pseudo_summaries,
    const absl::btree_map<int, RegModeInfo>& pseudo_modes,
    const absl::btree_map<int, PseudoRegClassChoice>& float_pseudo_reg_classes,
    const std::array<bool, 2>& class_exhausted, const std::array<bool, 2>& strict_reload_order) {
  for (size_t b = 0; b < dst_out->rpo_blocks.size(); ++b) {
    ReconcileSingleBlockLocalPriorities(b, dst_out, liveness_cfg, mips_cfg, live_at_any_block_start,
                                        pseudo_summaries, pseudo_modes, float_pseudo_reg_classes,
                                        class_exhausted, strict_reload_order);
  }
}

// Mirrors `global.c:1535-1605` (`set_preference`): when a local-allocated
// pseudo (`reg_renumber[p_loc] >= 0`) appears in `(set dst src)` paired with a
// global allocno `p_glob` (`dst` vs `src` or `XEXP(src, 0)`), `global_alloc`
// converts `p_loc` to its pre-assigned hard reg `hr_loc` and sets
// `hard_reg_preferences[allocno(p_glob)] |= hr_loc`. If that local-to-global
// preference forces `p_glob` onto `hr_loc` instead of its target hard reg,
// hand `p_loc` to `global_alloc` (erasing it from pre-`global_alloc`
// `reg_renumber`) iff `SimulateGlobalAlloc` strictly reduces
// `(primary_mismatches, secondary_mismatches)`.
bool ErasePreferencePoisoningLocalPseudos(
    RtlControlFlowGraph* dst_out, const RtlControlFlowGraph& liveness_cfg,
    const RtlControlFlowGraph& base_greg_cfg, const MipsTargetConfig& mips_cfg,
    const absl::btree_map<int, PseudoLivenessSummary>& pseudo_summaries,
    const absl::btree_map<int, RegModeInfo>& pseudo_modes,
    const absl::btree_map<int, PseudoRegClassChoice>& float_pseudo_reg_classes,
    const HardRegSet& scratch_hard_regs, const ParsedGlobalAllocCfg* parsed_cache = nullptr) {
  if (dst_out->sideband.reg_renumber.empty()) {
    return false;
  }
  GlobalAllocModel cur_m = BuildGlobalAllocModel(
      *dst_out, liveness_cfg, base_greg_cfg, mips_cfg, pseudo_summaries, pseudo_modes,
      float_pseudo_reg_classes, scratch_hard_regs, parsed_cache);
  if (cur_m.max_allocno == 0) {
    return false;
  }
  SimResult cur_sim = SimulateGlobalAlloc(cur_m, SortAllocnoOrder(cur_m));
  if (!HasAnyMismatch(cur_sim)) {
    return false;
  }

  auto extract_pseudo = [](const RtlExpr& e) -> int {
    if (e.op == RtlOp::kReg && !e.IsArgPointerReg() && e.RegNo() >= kFirstPseudoRegister) {
      return e.RegNo();
    }
    if (e.op == RtlOp::kSubreg && !e.children.empty() && e.children[0].op == RtlOp::kReg &&
        !e.children[0].IsArgPointerReg() && e.children[0].RegNo() >= kFirstPseudoRegister) {
      return e.children[0].RegNo();
    }
    return -1;
  };

  bool any_erased = false;
  for (int iter = 0; iter < 8 && HasAnyMismatch(cur_sim); ++iter) {
    absl::btree_set<int> candidates;
    for (const RtlBasicBlock& blk : liveness_cfg.rpo_blocks) {
      for (const std::string& insn_s : blk.instructions) {
        auto pn = ParsePatternAndNotes(insn_s);
        if (!pn.ok()) {
          continue;
        }
        auto check_set = [&](const RtlExpr& s_expr) {
          if (s_expr.op != RtlOp::kSet || s_expr.children.size() != 2) {
            return;
          }
          const int d_p = extract_pseudo(s_expr.children[0]);
          const RtlExpr* src = &s_expr.children[1];
          int s_p = extract_pseudo(*src);
          if (s_p < 0 && !src->children.empty() && src->op != RtlOp::kMem &&
              src->op != RtlOp::kCall) {
            s_p = extract_pseudo(src->children[0]);
          }
          if (d_p < 0 || s_p < 0 || d_p == s_p) {
            return;
          }
          auto maybe_add = [&](int p_loc, int p_glob) {
            const auto lit = dst_out->sideband.reg_renumber.find(p_loc);
            if (lit == dst_out->sideband.reg_renumber.end() || lit->second < 0) {
              return;
            }
            if (p_glob >= static_cast<int>(cur_m.reg_allocno.size())) {
              return;
            }
            const int a = cur_m.reg_allocno[p_glob];
            if (a < 0 || cur_m.target_hr[a] < 0 || cur_m.target_hr[a] == lit->second) {
              return;
            }
            if (cur_sim.allocno_hr[a] != cur_m.target_hr[a]) {
              candidates.insert(p_loc);
            }
          };
          maybe_add(s_p, d_p);
          maybe_add(d_p, s_p);
        };
        if (pn->pattern.op == RtlOp::kSet) {
          check_set(pn->pattern);
        } else if (pn->pattern.op == RtlOp::kParallel) {
          for (const RtlExpr& ch : pn->pattern.children) {
            check_set(ch);
          }
        }
      }
    }
    bool improved = false;
    for (int p_loc : candidates) {
      const auto lit = dst_out->sideband.reg_renumber.find(p_loc);
      if (lit == dst_out->sideband.reg_renumber.end()) {
        continue;
      }
      const int saved_hr = lit->second;
      dst_out->sideband.reg_renumber.erase(p_loc);
      GlobalAllocModel cand_m = BuildGlobalAllocModel(
          *dst_out, liveness_cfg, base_greg_cfg, mips_cfg, pseudo_summaries, pseudo_modes,
          float_pseudo_reg_classes, scratch_hard_regs, parsed_cache);
      const SimResult cand_sim = SimulateGlobalAlloc(cand_m, SortAllocnoOrder(cand_m));
      if (SimScore(cand_sim) < SimScore(cur_sim)) {
        cur_m = std::move(cand_m);
        cur_sim = cand_sim;
        improved = true;
        any_erased = true;
        break;
      }
      dst_out->sideband.reg_renumber[p_loc] = saved_hr;
    }
    if (!improved) {
      break;
    }
  }
  return any_erased;
}

// Protects surviving local residents occupying `hr_hi` so `global.c:1107`'s
// downward scan skips `hr_hi` (`local_reg_n_refs[hr_hi] /
// local_reg_live_length[hr_hi] >= target_density`, `global.c:438-442,
// 1131-1136`). Shrinks `reg_live_length` of `hr_hi`'s non-excluded local
// residents down toward `1` before touching `reg_n_refs`, because
// `reload1.c:3628-3638` (`order_regs_for_reload`) ranks spill registers solely
// by `reg_n_refs` and ignores `reg_live_length`.
void ProtectSurvivingLocalHardRegDensity(int hr_hi, double target_density,
                                         const absl::btree_set<int>& excluded_hrs,
                                         const RtlControlFlowGraph& base_greg_cfg,
                                         const absl::btree_map<int, RegModeInfo>& pseudo_modes,
                                         const MipsTargetConfig& mips_cfg,
                                         RtlControlFlowGraph* cand_cfg) {
  int hi_refs = 0;
  int hi_len = 0;
  int bump_p = -1;
  std::vector<int> shrinkable_ps;
  for (const auto& [p, r] : cand_cfg->sideband.reg_renumber) {
    if (p < kFirstPseudoRegister || r < 0) {
      continue;
    }
    const auto mit = pseudo_modes.find(p);
    const RegModeInfo pm =
        (mit != pseudo_modes.end()) ? mit->second : RegModeInfo{RtlMachineMode::kSi, ""};
    const int end_r = r + HardRegnoNregs(r, pm, mips_cfg);
    if (hr_hi >= r && hr_hi < end_r) {
      const auto r_it = cand_cfg->sideband.reg_n_refs.find(p);
      const auto l_it = cand_cfg->sideband.reg_live_length.find(p);
      if (r_it != cand_cfg->sideband.reg_n_refs.end() && r_it->second > 0 &&
          l_it != cand_cfg->sideband.reg_live_length.end() && l_it->second > 0) {
        hi_refs += r_it->second;
        hi_len += l_it->second;
        bool overlaps_excluded = false;
        for (int w = r; w < end_r; ++w) {
          if (excluded_hrs.contains(w)) {
            overlaps_excluded = true;
            break;
          }
        }
        if (!overlaps_excluded && base_greg_cfg.sideband.reg_renumber.contains(p)) {
          if (bump_p < 0) {
            bump_p = p;
          }
          shrinkable_ps.push_back(p);
        }
      }
    }
  }
  if (bump_p < 0 || hi_len <= 0 || target_density <= 0.0 ||
      static_cast<double>(hi_refs) / hi_len >= target_density) {
    return;
  }
  int max_len = std::max(1, static_cast<int>(std::floor(hi_refs / target_density)));
  while (max_len > 1 && static_cast<double>(hi_refs) / max_len < target_density) {
    --max_len;
  }
  int need_shrink = std::max(0, hi_len - max_len);
  for (int p : shrinkable_ps) {
    if (need_shrink <= 0) {
      break;
    }
    int& cur_len = cand_cfg->sideband.reg_live_length[p];
    const int can_drop = std::max(0, cur_len - 1);
    const int drop = std::min(can_drop, need_shrink);
    cur_len -= drop;
    hi_len -= drop;
    need_shrink -= drop;
  }
  if (hi_len > 0 && static_cast<double>(hi_refs) / hi_len < target_density) {
    int need_total = static_cast<int>(std::ceil(target_density * hi_len));
    while (static_cast<double>(need_total) / hi_len < target_density) {
      ++need_total;
    }
    cand_cfg->sideband.reg_n_refs[bump_p] += std::max(0, need_total - hi_refs);
  }
}

struct JointEvictorEntry {
  int hr = -1;
  int g_reg = -1;
  int a_g = -1;
};

// Greedy two-pass disjoint local-resident cover for `TryJointMultiRegLocalEviction`
// (`global.c:614-775, 1102-1157`): Pass 1 covers every `g(hr')` across all
// `hr in H` first so earlier registers never hoard disjoint locals needed by
// later evictors; Pass 2 covers any remaining `must_block_spilled` allocnos.
bool AssignJointEvictionLocals(const GlobalAllocModel& joint_m,
                               const std::vector<JointEvictorEntry>& valid_entries,
                               const absl::btree_set<int>& h_valid_set,
                               const absl::btree_map<int, std::vector<int>>& spilled_by_hr,
                               const absl::btree_map<int, std::vector<int>>& displaced_by_hr,
                               const SimResult& cur_sim, const MipsTargetConfig& mips_cfg,
                               const absl::btree_set<int>& suppressed_equiv_pseudos,
                               absl::btree_map<int, std::vector<int>>* locals_by_hr) {
  auto joint_conflicts = [&](int a1, int a2) {
    return a1 >= 0 && a2 >= 0 && (joint_m.ConflictP(a1, a2) || joint_m.ConflictP(a2, a1));
  };

  absl::btree_set<int> must_block_spilled;
  for (const auto& [h, ps] : spilled_by_hr) {
    if (!h_valid_set.contains(h)) {
      continue;
    }
    for (int p : ps) {
      if (p < static_cast<int>(joint_m.reg_allocno.size()) && joint_m.reg_allocno[p] >= 0) {
        must_block_spilled.insert(joint_m.reg_allocno[p]);
      }
    }
  }
  for (const auto& [h, ps] : displaced_by_hr) {
    if (!h_valid_set.contains(h)) {
      continue;
    }
    for (int p : ps) {
      if (p < static_cast<int>(joint_m.reg_allocno.size()) && joint_m.reg_allocno[p] >= 0) {
        must_block_spilled.insert(joint_m.reg_allocno[p]);
      }
    }
  }
  for (int a = 0; a < joint_m.max_allocno; ++a) {
    if (joint_m.target_hr[a] < 0 && joint_m.allocno_size[a] == 1) {
      const int reg_a = joint_m.allocno_reg[a];
      if (suppressed_equiv_pseudos.contains(reg_a)) {
        continue;
      }
      const int cur_hr = (reg_a < static_cast<int>(cur_sim.reg_renumber.size()))
                             ? cur_sim.reg_renumber[reg_a]
                             : -1;
      if (cur_hr >= 0 && !h_valid_set.contains(cur_hr)) {
        continue;
      }
      const HardRegSet ps = RegClassContents(joint_m.pref_class[a]);
      for (int h : h_valid_set) {
        if (ps.TestBit(h) && !joint_m.base_hard_reg_conflicts[a].TestBit(h)) {
          must_block_spilled.insert(a);
          break;
        }
      }
    }
  }

  absl::btree_map<int, absl::btree_set<int>> uncovered_g_by_hr;
  absl::btree_map<int, absl::btree_set<int>> uncovered_s_by_hr;
  absl::btree_map<int, absl::btree_set<int>> disjoint_peers_by_hr;
  absl::btree_set<int> used_local_allocnos;

  for (auto rit = valid_entries.rbegin(); rit != valid_entries.rend(); ++rit) {
    const int hr = rit->hr;
    // Mirrors `global.c:1182`: once `rit->a_g` evicts `hr`, `local_reg_n_refs[hr]`
    // is zeroed, so any disjoint peer targeting `hr` cannot evict `hr` again and
    // must not conflict with any local resident placed on `hr`.
    absl::btree_set<int>& disjoint_peers = disjoint_peers_by_hr[hr];
    for (int b = 0; b < joint_m.max_allocno; ++b) {
      if (b == rit->a_g || joint_m.target_hr[b] < 0 || joint_conflicts(b, rit->a_g)) {
        continue;
      }
      const int b_hr = joint_m.target_hr[b];
      const int b_nw = HardRegnoNregs(b_hr, joint_m.pseudo_modes[joint_m.allocno_reg[b]], mips_cfg);
      if (hr >= b_hr && hr < b_hr + b_nw) {
        disjoint_peers.insert(b);
      }
    }
    auto blocked_by_disjoint_peer = [&](int a) {
      for (int bp : disjoint_peers) {
        if (joint_conflicts(a, bp)) {
          return true;
        }
      }
      return false;
    };
    absl::btree_set<int>& uncovered_g = uncovered_g_by_hr[hr];
    for (const JointEvictorEntry& oe : valid_entries) {
      if (RegClassContents(joint_m.pref_class[oe.a_g]).TestBit(hr) &&
          HardRegnoModeOk(hr, joint_m.pseudo_modes[oe.g_reg], mips_cfg) &&
          !joint_m.base_hard_reg_conflicts[oe.a_g].TestBit(hr) &&
          (oe.hr >= hr || !blocked_by_disjoint_peer(oe.a_g))) {
        uncovered_g.insert(oe.a_g);
      }
    }
    absl::btree_set<int>& uncovered_s = uncovered_s_by_hr[hr];
    for (int a_s : must_block_spilled) {
      const int s_reg = joint_m.allocno_reg[a_s];
      if (HardRegnoModeOk(hr, joint_m.pseudo_modes[s_reg], mips_cfg) &&
          !joint_m.base_hard_reg_conflicts[a_s].TestBit(hr) && !blocked_by_disjoint_peer(a_s)) {
        uncovered_s.insert(a_s);
      }
    }
  }

  auto pick_next_local = [&](int hr, bool require_g_hit, std::vector<int>* chosen_locals,
                             absl::btree_set<int>* uncovered_g,
                             absl::btree_set<int>* uncovered_s) -> bool {
    const absl::btree_set<int>& disjoint_peers = disjoint_peers_by_hr[hr];
    int best_c = -1;
    int best_g_hits = 0;
    int best_s_hits = 0;
    int best_len = -1;
    for (int a_c = 0; a_c < joint_m.max_allocno; ++a_c) {
      if (joint_m.target_hr[a_c] >= 0 || joint_m.allocno_size[a_c] != 1 ||
          used_local_allocnos.contains(a_c) || joint_m.allocno_live_length[a_c] <= 0) {
        continue;
      }
      const int c_reg = joint_m.allocno_reg[a_c];
      if (!HardRegnoModeOk(hr, joint_m.pseudo_modes[c_reg], mips_cfg) ||
          joint_m.base_hard_reg_conflicts[a_c].TestBit(hr)) {
        continue;
      }
      bool compat = true;
      for (int q : *chosen_locals) {
        if (joint_conflicts(a_c, q)) {
          compat = false;
          break;
        }
      }
      for (int bp : disjoint_peers) {
        if (!compat) {
          break;
        }
        if (joint_conflicts(a_c, bp)) {
          compat = false;
        }
      }
      if (!compat) {
        continue;
      }
      int g_hits = 0;
      for (int ag : *uncovered_g) {
        if (joint_conflicts(a_c, ag)) {
          ++g_hits;
        }
      }
      if (require_g_hit && g_hits == 0) {
        continue;
      }
      int s_hits = 0;
      for (int as : *uncovered_s) {
        if (a_c == as || joint_conflicts(a_c, as)) {
          ++s_hits;
        }
      }
      if (g_hits == 0 && s_hits == 0) {
        continue;
      }
      const int clen = joint_m.allocno_live_length[a_c];
      const bool better = (best_c < 0) || (g_hits > best_g_hits) ||
                          (g_hits == best_g_hits && s_hits > best_s_hits) ||
                          (g_hits == best_g_hits && s_hits == best_s_hits && clen > best_len);
      if (better) {
        best_c = a_c;
        best_g_hits = g_hits;
        best_s_hits = s_hits;
        best_len = clen;
      }
    }
    if (best_c < 0) {
      return false;
    }
    chosen_locals->push_back(best_c);
    used_local_allocnos.insert(best_c);
    for (auto it = uncovered_g->begin(); it != uncovered_g->end();) {
      if (joint_conflicts(best_c, *it)) {
        it = uncovered_g->erase(it);
      } else {
        ++it;
      }
    }
    for (auto it = uncovered_s->begin(); it != uncovered_s->end();) {
      if (best_c == *it || joint_conflicts(best_c, *it)) {
        it = uncovered_s->erase(it);
      } else {
        ++it;
      }
    }
    return true;
  };

  for (auto rit = valid_entries.rbegin(); rit != valid_entries.rend(); ++rit) {
    const int hr = rit->hr;
    std::vector<int>& chosen_locals = (*locals_by_hr)[hr];
    absl::btree_set<int>& uncovered_g = uncovered_g_by_hr[hr];
    absl::btree_set<int>& uncovered_s = uncovered_s_by_hr[hr];
    while (!uncovered_g.empty()) {
      if (!pick_next_local(hr, /*require_g_hit=*/true, &chosen_locals, &uncovered_g,
                           &uncovered_s)) {
        break;
      }
    }
    if (chosen_locals.empty() || uncovered_g.contains(rit->a_g)) {
      return false;
    }
  }

  for (auto rit = valid_entries.rbegin(); rit != valid_entries.rend(); ++rit) {
    const int hr = rit->hr;
    std::vector<int>& chosen_locals = (*locals_by_hr)[hr];
    absl::btree_set<int>& uncovered_g = uncovered_g_by_hr[hr];
    absl::btree_set<int>& uncovered_s = uncovered_s_by_hr[hr];
    while (!uncovered_s.empty()) {
      if (!pick_next_local(hr, /*require_g_hit=*/false, &chosen_locals, &uncovered_g,
                           &uncovered_s)) {
        break;
      }
    }
  }
  return true;
}

// Mirrors `global.c:1182`: assigning hard reg `hr` to ANY global allocno sets
// `local_reg_n_refs[hr] = 0`, disabling subsequent local-alloc eviction on `hr`.
// Delay any non-conflicting global allocno `b` targeting `hr` strictly behind
// `evictor_pri` (by lengthening `reg_live_length[b]`, leaving `reg_n_refs`
// untouched for `order_regs_for_reload`) so `evictor` evicts `hr` first.
void DelayDisjointTargetPeersBehindEvictor(const GlobalAllocModel& m, int evictor_a, int hr,
                                           int evictor_pri, const MipsTargetConfig& mips_cfg,
                                           RtlControlFlowGraph* cand_cfg) {
  if (evictor_pri <= 0) {
    return;
  }
  for (int b = 0; b < m.max_allocno; ++b) {
    if (b == evictor_a || m.target_hr[b] < 0) {
      continue;
    }
    const int b_reg = m.allocno_reg[b];
    if (cand_cfg->sideband.reg_renumber.contains(b_reg)) {
      continue;
    }
    if (m.ConflictP(b, evictor_a) || m.ConflictP(evictor_a, b)) {
      continue;
    }
    const int b_hr = m.target_hr[b];
    const int b_nw = HardRegnoNregs(b_hr, m.pseudo_modes[b_reg], mips_cfg);
    if (hr < b_hr || hr >= b_hr + b_nw) {
      continue;
    }
    const int b_size = std::max(1, m.allocno_size[b]);
    const int b_refs = cand_cfg->sideband.reg_n_refs.contains(b_reg)
                           ? cand_cfg->sideband.reg_n_refs.at(b_reg)
                           : m.allocno_n_refs[b];
    int b_len = cand_cfg->sideband.reg_live_length.contains(b_reg)
                    ? cand_cfg->sideband.reg_live_length.at(b_reg)
                    : m.allocno_live_length[b];
    if (b_refs <= 0 || b_len <= 0) {
      continue;
    }
    int b_pri = ComputeAllocnoPriority(b_refs, b_len, b_size);
    if (b_pri > evictor_pri || (b_pri == evictor_pri && b < evictor_a)) {
      while (b_len < 1000000 && (b_pri > evictor_pri || (b_pri == evictor_pri && b < evictor_a))) {
        b_len = std::min(1000000, std::max(b_len + 1, b_len * 2));
        b_pri = ComputeAllocnoPriority(b_refs, b_len, b_size);
      }
      cand_cfg->sideband.reg_live_length[b_reg] = b_len;
    }
  }
}

// Mirrors `global.c:781-824, 1005-1097, 1182, 1535-1619`: placing an evicted
// local resident on `hr in h_valid_set` can inject `hr` into a non-conflicting
// global allocno `g`'s `hard_reg_preferences` via `set_preference`, causing
// `g` to steal `hr` (and zero `local_reg_n_refs[hr]`) when `g` has no local
// preference for its lower-numbered `target_hr < hr`. Restore non-conflicting
// single-block `deaths == 1` local anchors targeting `target_hr` directly
// connected via `set_preference` so `find_reg`'s ascending scan selects
// `target_hr` before `hr`.
bool RestoreEvictedLocalPreferenceAnchors(
    const GlobalAllocModel& fast_m, const SimResult& fast_sim,
    const absl::btree_set<int>& h_valid_set, const RtlControlFlowGraph& liveness_cfg,
    const RtlControlFlowGraph& base_greg_cfg, const MipsTargetConfig& mips_cfg,
    const absl::btree_set<int>& live_at_any_block_start,
    const absl::btree_map<int, PseudoLivenessSummary>& pseudo_summaries,
    RtlControlFlowGraph* cand_cfg) {
  if (fast_sim.primary_mismatches == 0) {
    return false;
  }
  absl::btree_map<int, int> poisoned_want_hr;
  for (int a = 0; a < fast_m.max_allocno; ++a) {
    const int got_hr = fast_sim.allocno_hr[a];
    const int want_hr = fast_m.target_hr[a];
    if (want_hr >= 0 && got_hr >= 0 && want_hr < got_hr && h_valid_set.contains(got_hr)) {
      poisoned_want_hr[fast_m.allocno_reg[a]] = want_hr;
    }
  }
  if (poisoned_want_hr.empty()) {
    return false;
  }
  auto extract_pseudo = [](const RtlExpr& e) -> int {
    if (e.IsPseudoReg()) {
      return e.RegNo();
    }
    if (e.op == RtlOp::kSubreg && !e.children.empty() && e.children[0].IsPseudoReg()) {
      return e.children[0].RegNo();
    }
    return -1;
  };
  absl::btree_map<int, std::vector<int>> anchor_cands_by_hr;
  for (const RtlBasicBlock& blk : liveness_cfg.rpo_blocks) {
    for (const std::string& insn_s : blk.instructions) {
      auto pn = ParsePatternAndNotes(insn_s);
      if (!pn.ok()) {
        continue;
      }
      auto check_set = [&](const RtlExpr& s_expr) {
        if (s_expr.op != RtlOp::kSet || s_expr.children.size() != 2) {
          return;
        }
        const int d_p = extract_pseudo(s_expr.children[0]);
        const RtlExpr* src = &s_expr.children[1];
        int s_p = extract_pseudo(*src);
        if (s_p < 0 && !src->children.empty() && src->op != RtlOp::kMem &&
            src->op != RtlOp::kCall) {
          s_p = extract_pseudo(src->children[0]);
        }
        if (d_p < kFirstPseudoRegister || s_p < kFirstPseudoRegister || d_p == s_p) {
          return;
        }
        auto maybe_anchor = [&](int g_p, int a_p) {
          const auto pit = poisoned_want_hr.find(g_p);
          if (pit == poisoned_want_hr.end()) {
            return;
          }
          const int want_hr = pit->second;
          if (cand_cfg->sideband.reg_renumber.contains(a_p) ||
              live_at_any_block_start.contains(a_p)) {
            return;
          }
          const auto bit = base_greg_cfg.sideband.reg_renumber.find(a_p);
          if (bit == base_greg_cfg.sideband.reg_renumber.end() || bit->second != want_hr) {
            return;
          }
          const auto dit = cand_cfg->sideband.reg_n_deaths.find(a_p);
          if (dit == cand_cfg->sideband.reg_n_deaths.end() || dit->second != 1) {
            return;
          }
          const auto sit = pseudo_summaries.find(a_p);
          if (sit == pseudo_summaries.end() || sit->second.blocks_referenced.size() != 1 ||
              !sit->second.has_set_in_block || sit->second.used_before_set ||
              sit->second.alive_after_redef || sit->second.note_deaths >= 2) {
            return;
          }
          if (a_p >= static_cast<int>(fast_m.reg_allocno.size())) {
            return;
          }
          const int aa = fast_m.reg_allocno[a_p];
          if (aa < 0 || fast_m.allocno_size[aa] != 1 ||
              !HardRegnoModeOk(want_hr, fast_m.pseudo_modes[a_p], mips_cfg) ||
              fast_m.base_hard_reg_conflicts[aa].TestBit(want_hr)) {
            return;
          }
          anchor_cands_by_hr[want_hr].push_back(a_p);
        };
        maybe_anchor(d_p, s_p);
        maybe_anchor(s_p, d_p);
      };
      if (pn->pattern.op == RtlOp::kSet) {
        check_set(pn->pattern);
      } else if (pn->pattern.op == RtlOp::kParallel) {
        for (const RtlExpr& ch : pn->pattern.children) {
          check_set(ch);
        }
      }
    }
  }
  bool restored_any_anchor = false;
  for (auto& [want_hr, cands] : anchor_cands_by_hr) {
    std::sort(cands.begin(), cands.end());
    cands.erase(std::unique(cands.begin(), cands.end()), cands.end());
    std::vector<int> placed_aa;
    for (int a_p : cands) {
      const int aa = fast_m.reg_allocno[a_p];
      bool conflicts_placed = false;
      for (int prev_aa : placed_aa) {
        if (fast_m.ConflictP(aa, prev_aa) || fast_m.ConflictP(prev_aa, aa)) {
          conflicts_placed = true;
          break;
        }
      }
      if (conflicts_placed) {
        continue;
      }
      cand_cfg->sideband.reg_renumber[a_p] = want_hr;
      placed_aa.push_back(aa);
      restored_any_anchor = true;
    }
  }
  return restored_any_anchor;
}

bool ScheduleJointEvictionPriorities(
    const GlobalAllocModel& joint_m, const std::vector<JointEvictorEntry>& valid_entries,
    const absl::btree_set<int>& h_valid_set, const absl::btree_map<int, double>& evict_d_by_hr,
    const RtlControlFlowGraph& base_greg_cfg, const absl::btree_map<int, RegModeInfo>& pseudo_modes,
    const MipsTargetConfig& mips_cfg, RtlControlFlowGraph* cand_cfg) {
  const HardRegSet call_used = CallUsedRegSet(mips_cfg);
  auto joint_conflicts = [&](int a1, int a2) {
    return a1 >= 0 && a2 >= 0 && (joint_m.ConflictP(a1, a2) || joint_m.ConflictP(a2, a1));
  };

  int prev_pri = 0;
  double max_g_d = 0.0;
  absl::btree_map<int, int> evictor_pri_by_hr;
  for (size_t idx = 0; idx < valid_entries.size(); ++idx) {
    const JointEvictorEntry& e = valid_entries[idx];
    const int orig_g_len = std::max(1, joint_m.allocno_live_length[e.a_g]);
    const int g_calls = joint_m.allocno_calls_crossed[e.a_g];
    const bool need_no_caller_save =
        mips_cfg.caller_saves && g_calls > 0 && !call_used.TestBit(e.hr);
    const int max_g_refs = need_no_caller_save ? (4 * g_calls) : 1000000;
    const double evict_d = evict_d_by_hr.at(e.hr);
    const int min_target_pri = (idx == 0) ? 1 : (prev_pri + 64);
    int g_len = std::max(orig_g_len, 2) + static_cast<int>(valid_entries.size() - 1 - idx) * 4;
    int g_refs = std::max(2, static_cast<int>(std::floor(evict_d * g_len)) + 1);
    while (g_refs <= max_g_refs && (static_cast<double>(g_refs) / g_len <= evict_d ||
                                    ComputeAllocnoPriority(g_refs, g_len, 1) < min_target_pri)) {
      ++g_refs;
    }
    if (g_refs > max_g_refs) {
      g_refs = std::min(max_g_refs, std::max(2, static_cast<int>(std::floor(evict_d * g_len)) + 1));
      while (g_len > 1 && (static_cast<double>(g_refs) / g_len <= evict_d ||
                           ComputeAllocnoPriority(g_refs, g_len, 1) < min_target_pri)) {
        --g_len;
      }
      if (ComputeAllocnoPriority(g_refs, g_len, 1) <= prev_pri) {
        while (g_len > 1 && (static_cast<double>(g_refs) / g_len <= evict_d ||
                             ComputeAllocnoPriority(g_refs, g_len, 1) <= prev_pri)) {
          --g_len;
        }
      }
      if (static_cast<double>(g_refs) / g_len <= evict_d) {
        return false;
      }
    }
    cand_cfg->sideband.reg_n_refs[e.g_reg] = g_refs;
    cand_cfg->sideband.reg_live_length[e.g_reg] = g_len;
    const int e_pri = ComputeAllocnoPriority(g_refs, g_len, 1);
    evictor_pri_by_hr[e.hr] = e_pri;
    DelayDisjointTargetPeersBehindEvictor(joint_m, e.a_g, e.hr, e_pri, mips_cfg, cand_cfg);
    prev_pri = std::max(prev_pri, e_pri);
    max_g_d = std::max(max_g_d, static_cast<double>(g_refs) / g_len);
  }
  // Ensure any disjoint peer `b` targeting `e.hr` that blocks a lower-`hr`
  // evictor `oe` (`oe.hr < e.hr`) runs strictly after `e` (`< e_pri`) and
  // strictly before `oe` (`> oe_pri`) so `b` occupies `e.hr` before `oe` runs.
  for (const JointEvictorEntry& e : valid_entries) {
    const int e_pri = evictor_pri_by_hr[e.hr];
    for (int b = 0; b < joint_m.max_allocno; ++b) {
      if (b == e.a_g || joint_m.target_hr[b] < 0 || joint_conflicts(b, e.a_g)) {
        continue;
      }
      const int b_reg = joint_m.allocno_reg[b];
      if (cand_cfg->sideband.reg_renumber.contains(b_reg)) {
        continue;
      }
      const int b_hr = joint_m.target_hr[b];
      const int b_nw = HardRegnoNregs(b_hr, joint_m.pseudo_modes[b_reg], mips_cfg);
      if (e.hr < b_hr || e.hr >= b_hr + b_nw) {
        continue;
      }
      int min_lower_pri = 0;
      for (const JointEvictorEntry& oe : valid_entries) {
        if (oe.hr < e.hr && joint_conflicts(b, oe.a_g)) {
          min_lower_pri = std::max(min_lower_pri, evictor_pri_by_hr[oe.hr]);
        }
      }
      if (min_lower_pri <= 0 || min_lower_pri + 1 >= e_pri) {
        continue;
      }
      const int b_size = std::max(1, joint_m.allocno_size[b]);
      const int b_calls = joint_m.allocno_calls_crossed[b];
      const bool b_no_cs = mips_cfg.caller_saves && b_calls > 0 && !call_used.TestBit(b_hr);
      const int max_b_refs = b_no_cs ? (4 * b_calls) : 1000000;
      const int orig_b_refs = std::max(1, joint_m.allocno_n_refs[b]);
      const int cur_b_len = cand_cfg->sideband.reg_live_length.contains(b_reg)
                                ? cand_cfg->sideband.reg_live_length.at(b_reg)
                                : std::max(1, joint_m.allocno_live_length[b]);
      const int cur_b_pri = ComputeAllocnoPriority(orig_b_refs, cur_b_len, b_size);
      if (cur_b_pri > min_lower_pri && cur_b_pri < e_pri) {
        continue;
      }
      const int want_mid = min_lower_pri + (e_pri - min_lower_pri) / 2;
      bool placed = false;
      for (int try_refs = orig_b_refs; try_refs <= std::min(max_b_refs, orig_b_refs + 32);
           ++try_refs) {
        int lo = 1;
        int hi = 1000000;
        while (lo < hi) {
          const int mid = lo + (hi - lo) / 2;
          if (ComputeAllocnoPriority(try_refs, mid, b_size) > want_mid) {
            lo = mid + 1;
          } else {
            hi = mid;
          }
        }
        for (int cand_len : {std::max(1, lo - 1), lo, std::min(1000000, lo + 1)}) {
          const int p_val = ComputeAllocnoPriority(try_refs, cand_len, b_size);
          if (p_val > min_lower_pri && p_val < e_pri) {
            cand_cfg->sideband.reg_n_refs[b_reg] = try_refs;
            cand_cfg->sideband.reg_live_length[b_reg] = cand_len;
            placed = true;
            break;
          }
        }
        if (placed) {
          break;
        }
      }
    }
  }

  for (int b = 0; b < joint_m.max_allocno; ++b) {
    const int b_hr = joint_m.target_hr[b];
    if (b_hr < 0 || h_valid_set.contains(b_hr)) {
      continue;
    }
    const int b_reg = joint_m.allocno_reg[b];
    if (cand_cfg->sideband.reg_renumber.contains(b_reg)) {
      continue;
    }
    bool conflicts_any_g = false;
    for (const JointEvictorEntry& e : valid_entries) {
      if (b != e.a_g && joint_conflicts(b, e.a_g)) {
        conflicts_any_g = true;
        break;
      }
    }
    if (!conflicts_any_g) {
      continue;
    }
    const int b_size = std::max(1, joint_m.allocno_size[b]);
    const int b_calls = joint_m.allocno_calls_crossed[b];
    const bool b_no_cs = mips_cfg.caller_saves && b_calls > 0 && !call_used.TestBit(b_hr);
    const int max_b_refs = b_no_cs ? (4 * b_calls) : 1000000;
    int b_refs = std::max(1, joint_m.allocno_n_refs[b]);
    int b_len = std::max(1, joint_m.allocno_live_length[b]);
    if (ComputeAllocnoPriority(b_refs, b_len, b_size) <= prev_pri) {
      while (b_refs < max_b_refs && ComputeAllocnoPriority(b_refs, b_len, b_size) <= prev_pri) {
        ++b_refs;
      }
      while (b_len > 1 && ComputeAllocnoPriority(b_refs, b_len, b_size) <= prev_pri) {
        --b_len;
      }
      cand_cfg->sideband.reg_n_refs[b_reg] = b_refs;
      cand_cfg->sideband.reg_live_length[b_reg] = b_len;
    }
  }

  const int min_h = valid_entries.front().hr;
  for (int hr_hi = min_h + 1; hr_hi < kFirstPseudoRegister; ++hr_hi) {
    if (h_valid_set.contains(hr_hi)) {
      continue;
    }
    ProtectSurvivingLocalHardRegDensity(hr_hi, max_g_d, h_valid_set, base_greg_cfg, pseudo_modes,
                                        mips_cfg, cand_cfg);
  }
  return true;
}

// Mirrors `global.c:935-937, 1102-1183` (`find_reg` multi-register local-alloc
// eviction): when multiple hard registers `H = {h_0 < ... < h_{k-1}}` were all
// held by local pseudos evicted simultaneously by global allocnos `g(h_i)`
// (e.g., across disjoint webs where evicting any single `h_i` alone leaves
// `h_j != h_i` free in `used1`), reconstruct a disjoint local-resident set
// `L(h_i)` across all `h_i in H` in one pass and order `g(h_i)` priorities in
// ascending `h_i` order so `global.c:1107`'s downward scan evicts `h_{k-1}`,
// ..., `h_0` in sequence.
bool TryJointMultiRegLocalEviction(
    const absl::btree_set<int>& cand_hrs,
    const absl::btree_map<int, std::vector<int>>& spilled_by_hr,
    const absl::btree_map<int, std::vector<int>>& displaced_by_hr,
    const RtlControlFlowGraph& liveness_cfg, const RtlControlFlowGraph& base_greg_cfg,
    const MipsTargetConfig& mips_cfg, const absl::btree_set<int>& live_at_any_block_start,
    const absl::btree_map<int, PseudoLivenessSummary>& pseudo_summaries,
    const absl::btree_map<int, RegModeInfo>& pseudo_modes,
    const absl::btree_map<int, PseudoRegClassChoice>& float_pseudo_reg_classes,
    const HardRegSet& scratch_hard_regs, RtlControlFlowGraph* dst_out, GlobalAllocModel* cur_m,
    SimResult* cur_sim, RtlControlFlowGraph* best_cfg, SimResult* best_sim,
    const ParsedGlobalAllocCfg* parsed_cache = nullptr) {
  if (cand_hrs.size() < 2) {
    return false;
  }

  const HardRegSet fixed_regs = FixedRegSet(mips_cfg);
  const HardRegSet call_used = CallUsedRegSet(mips_cfg);
  // Mirrors `global.c:513-519` (`AND_COMPL_HARD_REG_SET (hard_reg_conflicts[i],
  // eliminable_regset)`): conflicts with eliminable hard registers (`$fp = 30`,
  // `$argp = 0`) are stripped from every allocno, so placing a local resident
  // on an eliminable register can never block conflicting globals via
  // `hard_reg_conflicts` or trigger `find_reg` local-alloc eviction.
  const HardRegSet eliminable_regs = EliminableRegSet();

  auto pick_evictor_for_hr = [&](int hr) -> int {
    const bool is_callee_saved_hr = !call_used.TestBit(hr);
    int chosen_g = -1;
    bool chosen_unalloc = false;
    bool chosen_call_cross = false;
    bool chosen_cross_blk = false;
    int chosen_len = -1;
    for (const auto& [p, target_hr] : base_greg_cfg.sideband.reg_renumber) {
      if (p < kFirstPseudoRegister || target_hr != hr) {
        continue;
      }
      const auto m_it = pseudo_modes.find(p);
      const RegModeInfo pmode =
          (m_it != pseudo_modes.end()) ? m_it->second : RegModeInfo{RtlMachineMode::kSi, ""};
      if (PseudoRegnoSize(pmode, mips_cfg) != 1 || !HardRegnoModeOk(hr, pmode, mips_cfg)) {
        continue;
      }
      const bool is_unalloc = !dst_out->sideband.reg_renumber.contains(p);
      const auto cc_it = dst_out->sideband.reg_n_calls_crossed.find(p);
      const bool is_call_cross = is_callee_saved_hr &&
                                 cc_it != dst_out->sideband.reg_n_calls_crossed.end() &&
                                 cc_it->second > 0;
      const bool is_cross_blk = live_at_any_block_start.contains(p);
      const auto lit = dst_out->sideband.reg_live_length.find(p);
      const int plen = (lit != dst_out->sideband.reg_live_length.end()) ? lit->second : 0;
      const auto key = std::make_tuple(is_unalloc ? 1 : 0, is_call_cross ? 1 : 0,
                                       is_cross_blk ? 1 : 0, plen, -p);
      const auto best_key = std::make_tuple(chosen_unalloc ? 1 : 0, chosen_call_cross ? 1 : 0,
                                            chosen_cross_blk ? 1 : 0, chosen_len, -chosen_g);
      if (chosen_g < 0 || key > best_key) {
        chosen_g = p;
        chosen_unalloc = is_unalloc;
        chosen_call_cross = is_call_cross;
        chosen_cross_blk = is_cross_blk;
        chosen_len = plen;
      }
    }
    return chosen_g;
  };
  auto all_local_residents_single_reg = [&](int hr) -> bool {
    int count = 0;
    for (const auto& [p, r] : dst_out->sideband.reg_renumber) {
      if (p < kFirstPseudoRegister || r < 0) {
        continue;
      }
      const auto mit = pseudo_modes.find(p);
      const RegModeInfo pm =
          (mit != pseudo_modes.end()) ? mit->second : RegModeInfo{RtlMachineMode::kSi, ""};
      const int nw = HardRegnoNregs(r, pm, mips_cfg);
      if (hr >= r && hr < r + nw) {
        if (nw != 1) {
          return false;
        }
        ++count;
      }
    }
    return count >= 1;
  };
  auto erase_residents_of_hrs = [&](const absl::btree_set<int>& hrs, RtlControlFlowGraph* cfg) {
    std::vector<int> to_erase;
    for (const auto& [p, r] : cfg->sideband.reg_renumber) {
      if (p < kFirstPseudoRegister || r < 0) {
        continue;
      }
      const auto mit = pseudo_modes.find(p);
      const RegModeInfo pm =
          (mit != pseudo_modes.end()) ? mit->second : RegModeInfo{RtlMachineMode::kSi, ""};
      const int nw = HardRegnoNregs(r, pm, mips_cfg);
      for (int w = 0; w < nw; ++w) {
        if (hrs.contains(r + w)) {
          to_erase.push_back(p);
          break;
        }
      }
    }
    for (int p : to_erase) {
      cfg->sideband.reg_renumber.erase(p);
    }
  };

  std::vector<JointEvictorEntry> entries;
  absl::btree_set<int> h_set;
  for (int hr : cand_hrs) {
    if (eliminable_regs.TestBit(hr)) {
      continue;
    }
    const int chosen_g = pick_evictor_for_hr(hr);
    if (chosen_g >= 0) {
      entries.push_back({hr, chosen_g, -1});
      h_set.insert(hr);
    }
  }
  if (entries.empty() || (entries.size() < 2 && spilled_by_hr.empty())) {
    return false;
  }

  // Mirrors `global.c:386, 432-449, 614-775, 1141-1150`: a single-set
  // `REG_EQUIV (MEM)` pseudo whose `reg_live_length == -1` is skipped for
  // global allocno creation when unallocated, yet still participates in
  // `local_reg_n_refs`/`global_conflicts` if pre-assigned by `local-alloc`
  // (`reg_renumber >= 0`, `reg_live_length >= 64`) and subsequently evicted.
  // Temporarily expose such suppressed pseudos in `joint_probe_cfg` ONLY so
  // `AssignJointEvictionLocals` can place them as evicted local residents
  // while unselected pseudos keep `reg_live_length == -1` in `cand_cfg`.
  absl::btree_set<int> suppressed_equiv_pseudos;
  for (const auto& [p, len] : dst_out->sideband.reg_live_length) {
    if (p < kFirstPseudoRegister || len >= 0 || base_greg_cfg.sideband.reg_renumber.contains(p) ||
        dst_out->sideband.reg_renumber.contains(p)) {
      continue;
    }
    const auto rit = dst_out->sideband.reg_n_refs.find(p);
    if (rit == dst_out->sideband.reg_n_refs.end() || rit->second <= 0) {
      continue;
    }
    const auto sit = pseudo_summaries.find(p);
    if (sit != pseudo_summaries.end() && sit->second.blocks_referenced.size() == 1 &&
        sit->second.has_set_in_block && sit->second.death_insn_idx > sit->second.def_insn_idx) {
      suppressed_equiv_pseudos.insert(p);
    }
  }

  GlobalAllocModel joint_m;
  std::vector<JointEvictorEntry> valid_entries;

  for (int expand_iter = 0; expand_iter < 8; ++expand_iter) {
    std::sort(entries.begin(), entries.end(),
              [](const JointEvictorEntry& a, const JointEvictorEntry& b) { return a.hr < b.hr; });
    RtlControlFlowGraph joint_probe_cfg = *dst_out;
    erase_residents_of_hrs(h_set, &joint_probe_cfg);
    for (const JointEvictorEntry& e : entries) {
      joint_probe_cfg.sideband.reg_renumber.erase(e.g_reg);
    }
    for (int sp : suppressed_equiv_pseudos) {
      const PseudoLivenessSummary& s = pseudo_summaries.at(sp);
      joint_probe_cfg.sideband.reg_live_length[sp] =
          std::max(1, static_cast<int>(s.death_insn_idx - s.def_insn_idx + 1));
    }
    joint_m = BuildGlobalAllocModel(joint_probe_cfg, liveness_cfg, base_greg_cfg, mips_cfg,
                                    pseudo_summaries, pseudo_modes, float_pseudo_reg_classes,
                                    scratch_hard_regs, parsed_cache);
    if (joint_m.max_allocno == 0) {
      return false;
    }
    auto joint_conflicts = [&](int a1, int a2) {
      return a1 >= 0 && a2 >= 0 && (joint_m.ConflictP(a1, a2) || joint_m.ConflictP(a2, a1));
    };

    absl::btree_map<int, int> newly_expanded;
    valid_entries.clear();
    for (JointEvictorEntry e : entries) {
      if (e.g_reg >= static_cast<int>(joint_m.reg_allocno.size())) {
        continue;
      }
      e.a_g = joint_m.reg_allocno[e.g_reg];
      if (e.a_g < 0 || joint_m.allocno_size[e.a_g] != 1 ||
          joint_m.allocno_live_length[e.a_g] <= 0) {
        continue;
      }
      HardRegSet potentially_used = joint_m.base_hard_reg_conflicts[e.a_g];
      potentially_used.Ior(fixed_regs);
      potentially_used.Ior(joint_m.no_global_alloc_regs);
      if (joint_m.allocno_calls_crossed[e.a_g] > 0 &&
          (!mips_cfg.caller_saves || !call_used.TestBit(e.hr) ||
           joint_m.allocno_n_refs[e.a_g] <= 4 * joint_m.allocno_calls_crossed[e.a_g])) {
        potentially_used.Ior(call_used);
      }
      for (int h : h_set) {
        potentially_used.SetBit(h);
      }
      for (int b = 0; b < joint_m.max_allocno; ++b) {
        if (b != e.a_g && joint_conflicts(e.a_g, b) && joint_m.target_hr[b] >= 0) {
          const int b_hr = joint_m.target_hr[b];
          const int b_nw =
              HardRegnoNregs(b_hr, joint_m.pseudo_modes[joint_m.allocno_reg[b]], mips_cfg);
          for (int w = 0; w < b_nw && b_hr + w < kFirstPseudoRegister; ++w) {
            potentially_used.SetBit(b_hr + w);
          }
        }
      }
      const HardRegSet pref_set = RegClassContents(joint_m.pref_class[e.a_g]);
      const RegModeInfo& g_mode = joint_m.pseudo_modes[e.g_reg];
      bool has_unblockable_free = false;
      std::vector<std::pair<int, int>> expandable_regs;
      for (int r = 0; r < kFirstPseudoRegister; ++r) {
        if (pref_set.TestBit(r) && !potentially_used.TestBit(r) &&
            HardRegnoModeOk(r, g_mode, mips_cfg)) {
          const int exp_g = (!eliminable_regs.TestBit(r) && joint_m.base_local_reg_n_refs[r] != 0)
                                ? pick_evictor_for_hr(r)
                                : -1;
          if (exp_g >= 0 && all_local_residents_single_reg(r)) {
            expandable_regs.emplace_back(r, exp_g);
          } else {
            has_unblockable_free = true;
            break;
          }
        }
      }
      if (!has_unblockable_free) {
        if (expandable_regs.empty()) {
          valid_entries.push_back(e);
        } else {
          for (const auto& [r, exp_g] : expandable_regs) {
            newly_expanded.emplace(r, exp_g);
          }
        }
      }
    }
    // Also expand across any other single-reg local-occupied hard register `r`
    // that an unallocated (`target_hr == -1`) spilled pseudo would otherwise
    // jump into once `h_set` is blocked (`global.c:614-775, 1141-1150`).
    for (const auto& [s_hr, s_list] : spilled_by_hr) {
      if (!h_set.contains(s_hr)) {
        continue;
      }
      for (int s_reg : s_list) {
        if (s_reg < 0 || s_reg >= static_cast<int>(joint_m.reg_allocno.size())) {
          continue;
        }
        const int a_s = joint_m.reg_allocno[s_reg];
        if (a_s < 0 || joint_m.allocno_size[a_s] != 1) {
          continue;
        }
        HardRegSet s_used = joint_m.base_hard_reg_conflicts[a_s];
        s_used.Ior(fixed_regs);
        s_used.Ior(joint_m.no_global_alloc_regs);
        if (joint_m.allocno_calls_crossed[a_s] > 0 &&
            (!mips_cfg.caller_saves ||
             joint_m.allocno_n_refs[a_s] <= 4 * joint_m.allocno_calls_crossed[a_s])) {
          s_used.Ior(call_used);
        }
        for (int h : h_set) {
          s_used.SetBit(h);
        }
        for (int b = 0; b < joint_m.max_allocno; ++b) {
          if (b != a_s && joint_conflicts(a_s, b) && joint_m.target_hr[b] >= 0) {
            const int b_hr = joint_m.target_hr[b];
            const int b_nw =
                HardRegnoNregs(b_hr, joint_m.pseudo_modes[joint_m.allocno_reg[b]], mips_cfg);
            for (int w = 0; w < b_nw && b_hr + w < kFirstPseudoRegister; ++w) {
              s_used.SetBit(b_hr + w);
            }
          }
        }
        const HardRegSet s_pref = RegClassContents(joint_m.pref_class[a_s]);
        const RegModeInfo& s_mode = joint_m.pseudo_modes[s_reg];
        for (int r = 0; r < kFirstPseudoRegister; ++r) {
          if (!eliminable_regs.TestBit(r) && s_pref.TestBit(r) && !s_used.TestBit(r) &&
              HardRegnoModeOk(r, s_mode, mips_cfg) && joint_m.base_local_reg_n_refs[r] != 0 &&
              all_local_residents_single_reg(r)) {
            const int exp_g = pick_evictor_for_hr(r);
            if (exp_g >= 0) {
              newly_expanded.emplace(r, exp_g);
            }
          }
        }
      }
    }
    if (newly_expanded.empty()) {
      break;
    }
    for (const auto& [r, exp_g] : newly_expanded) {
      if (h_set.insert(r).second) {
        entries.push_back({r, exp_g, -1});
      }
    }
  }
  if (valid_entries.size() < 2) {
    return false;
  }

  absl::btree_set<int> h_valid_set;
  for (const JointEvictorEntry& e : valid_entries) {
    h_valid_set.insert(e.hr);
  }
  absl::btree_map<int, std::vector<int>> locals_by_hr;
  if (!AssignJointEvictionLocals(joint_m, valid_entries, h_valid_set, spilled_by_hr,
                                 displaced_by_hr, *cur_sim, mips_cfg, suppressed_equiv_pseudos,
                                 &locals_by_hr)) {
    return false;
  }

  RtlControlFlowGraph cand_cfg = *dst_out;
  erase_residents_of_hrs(h_valid_set, &cand_cfg);
  for (const JointEvictorEntry& e : valid_entries) {
    cand_cfg.sideband.reg_renumber.erase(e.g_reg);
  }
  absl::btree_map<int, double> evict_d_by_hr;
  for (const JointEvictorEntry& e : valid_entries) {
    int sum_refs = 0;
    int sum_len = 0;
    for (int a_loc : locals_by_hr[e.hr]) {
      const int loc_p = joint_m.allocno_reg[a_loc];
      const int loc_len = std::max(joint_m.allocno_live_length[a_loc], 64);
      cand_cfg.sideband.reg_renumber[loc_p] = e.hr;
      cand_cfg.sideband.reg_n_refs[loc_p] = 1;
      cand_cfg.sideband.reg_live_length[loc_p] = loc_len;
      sum_refs += 1;
      sum_len += loc_len;
    }
    if (sum_refs <= 0 || sum_len <= 0) {
      return false;
    }
    evict_d_by_hr[e.hr] = static_cast<double>(sum_refs) / sum_len;
  }

  if (!ScheduleJointEvictionPriorities(joint_m, valid_entries, h_valid_set, evict_d_by_hr,
                                       base_greg_cfg, pseudo_modes, mips_cfg, &cand_cfg)) {
    return false;
  }

  auto try_eval = [&](const RtlControlFlowGraph& cfg) {
    GlobalAllocModel m = BuildGlobalAllocModel(
        cfg, liveness_cfg, base_greg_cfg, mips_cfg, pseudo_summaries, pseudo_modes,
        float_pseudo_reg_classes, scratch_hard_regs, parsed_cache);
    SimResult sim = m.max_allocno > 0 ? SimulateGlobalAlloc(m, SortAllocnoOrder(m)) : SimResult{};
    return std::make_pair(std::move(m), std::move(sim));
  };
  auto all_placed_locals_evicted = [&](const SimResult& sim) {
    for (const JointEvictorEntry& e : valid_entries) {
      for (int a_loc : locals_by_hr[e.hr]) {
        const int loc_p = joint_m.allocno_reg[a_loc];
        if (!base_greg_cfg.sideband.reg_renumber.contains(loc_p) &&
            loc_p < static_cast<int>(sim.reg_renumber.size()) && sim.reg_renumber[loc_p] >= 0) {
          return false;
        }
      }
    }
    return true;
  };

  auto [fast_m, fast_sim] = try_eval(cand_cfg);
  if (RestoreEvictedLocalPreferenceAnchors(fast_m, fast_sim, h_valid_set, liveness_cfg,
                                           base_greg_cfg, mips_cfg, live_at_any_block_start,
                                           pseudo_summaries, &cand_cfg)) {
    std::tie(fast_m, fast_sim) = try_eval(cand_cfg);
  }
  if (all_placed_locals_evicted(fast_sim) && SimScore(fast_sim) < SimScore(*cur_sim)) {
    *dst_out = std::move(cand_cfg);
    *cur_m = std::move(fast_m);
    *cur_sim = std::move(fast_sim);
    if (SimScore(*cur_sim) < SimScore(*best_sim)) {
      *best_cfg = *dst_out;
      *best_sim = *cur_sim;
    }
    return true;
  }
  ReconcileGlobalAllocPriorities(&cand_cfg, liveness_cfg, base_greg_cfg, mips_cfg,
                                 live_at_any_block_start, pseudo_summaries, pseudo_modes,
                                 float_pseudo_reg_classes, scratch_hard_regs, parsed_cache);
  auto [rec_m, rec_sim] = try_eval(cand_cfg);
  if (all_placed_locals_evicted(rec_sim) && SimScore(rec_sim) < SimScore(*cur_sim)) {
    *dst_out = std::move(cand_cfg);
    *cur_m = std::move(rec_m);
    *cur_sim = std::move(rec_sim);
    if (SimScore(*cur_sim) < SimScore(*best_sim)) {
      *best_cfg = *dst_out;
      *best_sim = *cur_sim;
    }
    return true;
  }
  return false;
}

// Mirrors `global.c:388, 1102-1157` (`global_alloc` + `find_reg` local-alloc
// eviction): when a size-1 global allocno `G` evicts a poorly utilized local
// hard register `hr` (`tmp1 < tmp2`), GCC sets `reg_renumber[k] = -1` for every
// pre-assigned local pseudo `k` occupying `hr` (`global.c:1141-1150`) without
// creating allocnos for evicted locals (`global.c:388`) or clearing `hr` from
// other allocnos' precomputed `hard_reg_conflicts` (`global.c:614-775`).
// Reconstruct that pre-eviction local assignment whenever `SimulateGlobalAlloc`
// assigns an unallocated pseudo `S` (`target_hr == -1`) onto a hard register
// `hr` held by a size-1 pseudo `G` in `base_greg_cfg`.
bool TrySingleRegLocalEvictionForEvictor(
    int hr, int g_reg, const std::vector<int>& spilled_pseudos,
    const std::vector<int>& displaced_pseudos, const RtlControlFlowGraph& liveness_cfg,
    const RtlControlFlowGraph& base_greg_cfg, const MipsTargetConfig& mips_cfg,
    const absl::btree_set<int>& live_at_any_block_start,
    const absl::btree_map<int, PseudoLivenessSummary>& pseudo_summaries,
    const absl::btree_map<int, RegModeInfo>& pseudo_modes,
    const absl::btree_map<int, PseudoRegClassChoice>& float_pseudo_reg_classes,
    const HardRegSet& scratch_hard_regs, const ParsedGlobalAllocCfg* parsed_cache,
    int* reconcile_budget, RtlControlFlowGraph* dst_out, GlobalAllocModel* cur_m,
    SimResult* cur_sim, RtlControlFlowGraph* best_cfg, SimResult* best_sim) {
  auto eval_cfg = [&](const RtlControlFlowGraph& cfg) {
    GlobalAllocModel m = BuildGlobalAllocModel(
        cfg, liveness_cfg, base_greg_cfg, mips_cfg, pseudo_summaries, pseudo_modes,
        float_pseudo_reg_classes, scratch_hard_regs, parsed_cache);
    SimResult sim = m.max_allocno > 0 ? SimulateGlobalAlloc(m, SortAllocnoOrder(m)) : SimResult{};
    return std::make_pair(std::move(m), std::move(sim));
  };

  RtlControlFlowGraph probe_cfg = *dst_out;
  probe_cfg.sideband.reg_renumber.erase(g_reg);
  // Mirrors `global.c:1141-1150`: evicting `hr` clears `reg_renumber[k]
  // = -1` for every pseudo `k` whose hard-reg range covers `hr`. Promote
  // any surviving target-bearing local resident covering `hr` to global
  // so it enters `probe_m` as a disjoint peer (delayed behind `g_reg`
  // and re-allocated to `hr` after eviction) rather than being
  // permanently killed as collateral damage.
  std::vector<int> surviving_hr_locals;
  for (const auto& [p, r] : probe_cfg.sideband.reg_renumber) {
    if (p < kFirstPseudoRegister || r < 0 || !base_greg_cfg.sideband.reg_renumber.contains(p)) {
      continue;
    }
    const auto m_it = pseudo_modes.find(p);
    const RegModeInfo pm =
        (m_it != pseudo_modes.end()) ? m_it->second : RegModeInfo{RtlMachineMode::kSi, ""};
    const int end_r = r + HardRegnoNregs(r, pm, mips_cfg);
    if (hr >= r && hr < end_r) {
      surviving_hr_locals.push_back(p);
    }
  }
  for (int p : surviving_hr_locals) {
    probe_cfg.sideband.reg_renumber.erase(p);
  }
  const GlobalAllocModel probe_m = BuildGlobalAllocModel(
      probe_cfg, liveness_cfg, base_greg_cfg, mips_cfg, pseudo_summaries, pseudo_modes,
      float_pseudo_reg_classes, scratch_hard_regs, parsed_cache);
  if (g_reg >= static_cast<int>(probe_m.reg_allocno.size())) {
    return false;
  }
  const int a_g = probe_m.reg_allocno[g_reg];
  if (a_g < 0 || probe_m.allocno_size[a_g] != 1) {
    return false;
  }

  auto conflicts = [&](int a1, int a2) {
    return a1 >= 0 && a2 >= 0 && (probe_m.ConflictP(a1, a2) || probe_m.ConflictP(a2, a1));
  };

  // `global.c:1102` local-alloc eviction only fires when `find_reg`
  // reaches `best_reg < 0` across `G`'s preferred class (`global.c:1005-
  // 1097`). Skip `g_reg` immediately if a legal preferred-class register
  // `r != hr` is neither blocked by `G`'s conflicts/local residents nor
  // targeted by any conflicting allocno.
  {
    HardRegSet potentially_used = probe_m.base_hard_reg_conflicts[a_g];
    potentially_used.Ior(FixedRegSet(mips_cfg));
    potentially_used.Ior(probe_m.no_global_alloc_regs);
    const HardRegSet call_used = CallUsedRegSet(mips_cfg);
    if (probe_m.allocno_calls_crossed[a_g] > 0 &&
        (!mips_cfg.caller_saves || !call_used.TestBit(hr) ||
         probe_m.allocno_n_refs[a_g] <= 4 * probe_m.allocno_calls_crossed[a_g])) {
      potentially_used.Ior(call_used);
    }
    for (int r = 0; r < kFirstPseudoRegister; ++r) {
      if (probe_m.base_local_reg_n_refs[r] != 0) {
        potentially_used.SetBit(r);
      }
    }
    for (int b = 0; b < probe_m.max_allocno; ++b) {
      if (b != a_g && conflicts(a_g, b) && probe_m.target_hr[b] >= 0) {
        const int b_hr = probe_m.target_hr[b];
        const int b_nw =
            HardRegnoNregs(b_hr, probe_m.pseudo_modes[probe_m.allocno_reg[b]], mips_cfg);
        for (int w = 0; w < b_nw && b_hr + w < kFirstPseudoRegister; ++w) {
          potentially_used.SetBit(b_hr + w);
        }
      }
    }
    const HardRegSet pref_set = RegClassContents(probe_m.pref_class[a_g]);
    const RegModeInfo& g_mode = probe_m.pseudo_modes[g_reg];
    for (int r = 0; r < kFirstPseudoRegister; ++r) {
      if (r != hr && pref_set.TestBit(r) && !potentially_used.TestBit(r) &&
          HardRegnoModeOk(r, g_mode, mips_cfg)) {
        return false;
      }
    }
  }

  auto accept_candidate = [&](const GlobalAllocModel& cand_m, const SimResult& cand_sim) {
    if (SimScore(cand_sim) < SimScore(*cur_sim)) {
      return true;
    }
    if (SimScore(cand_sim) == SimScore(*cur_sim) && !displaced_pseudos.empty()) {
      for (int d_reg : displaced_pseudos) {
        if (d_reg < static_cast<int>(cand_m.reg_allocno.size())) {
          const int ca = cand_m.reg_allocno[d_reg];
          if (ca >= 0 && cand_sim.allocno_hr[ca] > hr &&
              cand_sim.allocno_hr[ca] <= cand_m.target_hr[ca]) {
            return true;
          }
        }
      }
    }
    return false;
  };

  auto try_local_eviction_set = [&](const std::vector<int>& evicted_locals) -> bool {
    if (evicted_locals.empty()) {
      return false;
    }
    RtlControlFlowGraph cand_cfg = probe_cfg;
    for (int loc_p : evicted_locals) {
      cand_cfg.sideband.reg_renumber[loc_p] = hr;
      cand_cfg.sideband.reg_n_refs[loc_p] = 1;
    }

    // Compute post-insertion `local_density(hr)` and ensure `G` exceeds
    // it (`global.c:1131-1136`), while protecting surviving local hard
    // registers `hr' > hr` scanned earlier by `global.c:1107`.
    int sum_hr_refs = 0;
    int sum_hr_len = 0;
    for (const auto& [p, r] : cand_cfg.sideband.reg_renumber) {
      if (p < kFirstPseudoRegister || r < 0) {
        continue;
      }
      const auto mit = pseudo_modes.find(p);
      const RegModeInfo pm =
          (mit != pseudo_modes.end()) ? mit->second : RegModeInfo{RtlMachineMode::kSi, ""};
      const int end_r = r + HardRegnoNregs(r, pm, mips_cfg);
      if (hr >= r && hr < end_r) {
        const auto r_it = cand_cfg.sideband.reg_n_refs.find(p);
        const auto l_it = cand_cfg.sideband.reg_live_length.find(p);
        if (r_it != cand_cfg.sideband.reg_n_refs.end() && r_it->second > 0 &&
            l_it != cand_cfg.sideband.reg_live_length.end() && l_it->second > 0) {
          sum_hr_refs += r_it->second;
          sum_hr_len += l_it->second;
        }
      }
    }
    if (sum_hr_refs <= 0 || sum_hr_len <= 0) {
      return false;
    }
    const double evict_d = static_cast<double>(sum_hr_refs) / sum_hr_len;
    const int g_len = probe_m.allocno_live_length[a_g];
    if (g_len <= 0) {
      return false;
    }
    int g_refs = std::max(1, cand_cfg.sideband.reg_n_refs[g_reg]);
    // `global.c:1078-1102`: when `-fcaller-saves` is active, `find_reg`
    // attempts `accept_call_clobbered = 1` BEFORE reaching local-alloc
    // eviction if `4 * calls_crossed < allocno_n_refs`. Keep `g_refs`
    // below the caller-save profitability threshold when evicting a
    // callee-saved hard register so `find_reg` reaches `global.c:1102`.
    const int g_calls = probe_m.allocno_calls_crossed[a_g];
    const bool need_no_caller_save =
        mips_cfg.caller_saves && g_calls > 0 && !CallUsedRegSet(mips_cfg).TestBit(hr);
    const int max_g_refs = need_no_caller_save ? (4 * g_calls) : 1000000;
    if (g_refs > max_g_refs) {
      g_refs = max_g_refs;
      cand_cfg.sideband.reg_n_refs[g_reg] = g_refs;
    }
    if (static_cast<double>(g_refs) / g_len <= evict_d) {
      int needed = std::max(1, static_cast<int>(std::floor(evict_d * g_len)) + 1);
      while (static_cast<double>(needed) / g_len <= evict_d) {
        ++needed;
      }
      if (needed > max_g_refs) {
        return false;
      }
      g_refs = needed;
      cand_cfg.sideband.reg_n_refs[g_reg] = g_refs;
    }
    const double g_d = static_cast<double>(g_refs) / g_len;
    DelayDisjointTargetPeersBehindEvictor(
        probe_m, a_g, hr, ComputeAllocnoPriority(g_refs, g_len, 1), mips_cfg, &cand_cfg);

    // Ensure surviving local residents on any higher register `hr' > hr`
    // legal for `G` have density `>= g_d` so `global.c:1107`'s downward
    // scan skips them cleanly and selects `hr`.
    HardRegSet g_classes = RegClassContents(probe_m.pref_class[a_g]);
    if (probe_m.alt_class[a_g] != MipsRegClass::kNoRegs) {
      g_classes.Ior(RegClassContents(probe_m.alt_class[a_g]));
    }
    const RegModeInfo& g_mode = probe_m.pseudo_modes[g_reg];
    const absl::btree_set<int> single_excluded = {hr};
    for (int hr_hi = hr + 1; hr_hi < kFirstPseudoRegister; ++hr_hi) {
      if (!g_classes.TestBit(hr_hi) || !HardRegnoModeOk(hr_hi, g_mode, mips_cfg)) {
        continue;
      }
      ProtectSurvivingLocalHardRegDensity(hr_hi, g_d, single_excluded, base_greg_cfg, pseudo_modes,
                                          mips_cfg, &cand_cfg);
    }

    auto all_evicted_locals_actually_evicted = [&](const SimResult& sim) {
      for (int loc_p : evicted_locals) {
        if (!base_greg_cfg.sideband.reg_renumber.contains(loc_p) &&
            loc_p < static_cast<int>(sim.reg_renumber.size()) && sim.reg_renumber[loc_p] >= 0) {
          return false;
        }
      }
      return true;
    };

    auto [fast_m, fast_sim] = eval_cfg(cand_cfg);
    if (all_evicted_locals_actually_evicted(fast_sim) && accept_candidate(fast_m, fast_sim)) {
      *dst_out = std::move(cand_cfg);
      *cur_m = std::move(fast_m);
      *cur_sim = std::move(fast_sim);
      if (SimScore(*cur_sim) < SimScore(*best_sim)) {
        *best_cfg = *dst_out;
        *best_sim = *cur_sim;
      }
      return true;
    }
    if (*reconcile_budget <= 0) {
      return false;
    }
    --(*reconcile_budget);
    ReconcileGlobalAllocPriorities(&cand_cfg, liveness_cfg, base_greg_cfg, mips_cfg,
                                   live_at_any_block_start, pseudo_summaries, pseudo_modes,
                                   float_pseudo_reg_classes, scratch_hard_regs, parsed_cache);
    auto [cand_m, cand_sim] = eval_cfg(cand_cfg);
    if (all_evicted_locals_actually_evicted(cand_sim) && accept_candidate(cand_m, cand_sim)) {
      *dst_out = std::move(cand_cfg);
      *cur_m = std::move(cand_m);
      *cur_sim = std::move(cand_sim);
      if (SimScore(*cur_sim) < SimScore(*best_sim)) {
        *best_cfg = *dst_out;
        *best_sim = *cur_sim;
      }
      return true;
    }
    return false;
  };

  // Mirrors `global.c:1182`: once `g_reg` evicts `hr`, `local_reg_n_refs[hr]`
  // is zeroed, so any disjoint peer `b` targeting `hr` cannot evict `hr`
  // again and must not conflict with any local resident placed on `hr`.
  std::vector<int> disjoint_peers;
  for (int b = 0; b < probe_m.max_allocno; ++b) {
    if (b == a_g || probe_m.target_hr[b] < 0 || conflicts(a_g, b)) {
      continue;
    }
    const int b_hr = probe_m.target_hr[b];
    const int b_nw = HardRegnoNregs(b_hr, probe_m.pseudo_modes[probe_m.allocno_reg[b]], mips_cfg);
    if (hr >= b_hr && hr < b_hr + b_nw) {
      disjoint_peers.push_back(b);
    }
  }
  auto conflicts_disjoint_peer = [&](int a) {
    for (int bp : disjoint_peers) {
      if (conflicts(a, bp)) {
        return true;
      }
    }
    return false;
  };

  // Case 1: an unallocated pseudo `L` conflicts with BOTH `G` and a
  // spilled or displaced pseudo on `hr` (`global.c:614-775` leaves `hr`
  // in `hard_reg_conflicts` even after `G` evicts `L`). Rank candidates
  // by target coverage and live length to avoid redundant rebuilds.
  struct RankedLocalCand {
    int hits = 0;
    int live_len = 0;
    int regno = -1;
  };
  std::vector<RankedLocalCand> case1_cands;
  for (int a_l = 0; a_l < probe_m.max_allocno; ++a_l) {
    if (probe_m.target_hr[a_l] >= 0 || probe_m.allocno_size[a_l] != 1) {
      continue;
    }
    const int l_reg = probe_m.allocno_reg[a_l];
    if (!HardRegnoModeOk(hr, probe_m.pseudo_modes[l_reg], mips_cfg) || !conflicts(a_g, a_l) ||
        conflicts_disjoint_peer(a_l)) {
      continue;
    }
    int hits = 0;
    for (int s_reg : spilled_pseudos) {
      const int a_s =
          (s_reg < static_cast<int>(probe_m.reg_allocno.size())) ? probe_m.reg_allocno[s_reg] : -1;
      if (conflicts(a_s, a_l)) {
        ++hits;
      }
    }
    for (int d_reg : displaced_pseudos) {
      const int a_d =
          (d_reg < static_cast<int>(probe_m.reg_allocno.size())) ? probe_m.reg_allocno[d_reg] : -1;
      if (conflicts(a_d, a_l)) {
        ++hits;
      }
    }
    if (hits > 0) {
      case1_cands.push_back({hits, probe_m.allocno_live_length[a_l], l_reg});
    }
  }
  std::sort(case1_cands.begin(), case1_cands.end(),
            [](const RankedLocalCand& a, const RankedLocalCand& b) {
              return std::tie(a.hits, a.live_len, b.regno) > std::tie(b.hits, b.live_len, a.regno);
            });
  const size_t case1_limit = std::min<size_t>(case1_cands.size(), 8);
  for (size_t ci = 0; ci < case1_limit; ++ci) {
    if (try_local_eviction_set({case1_cands[ci].regno})) {
      return true;
    }
  }

  // Case 2: disjoint spilled pseudo(s) `S` (including multi-word pseudos
  // whose hard-reg range covers `hr`, per `global.c:1141-1150`) + an
  // unallocated peer `L_g` conflicting with `G` (or existing local
  // resident(s) already on `hr`) all held `hr` locally until `G` evicted
  // `hr`.
  std::vector<int> eligible_s;
  for (int s_reg : spilled_pseudos) {
    const int a_s =
        (s_reg < static_cast<int>(probe_m.reg_allocno.size())) ? probe_m.reg_allocno[s_reg] : -1;
    if (a_s < 0 || !HardRegnoModeOk(hr, probe_m.pseudo_modes[s_reg], mips_cfg) ||
        conflicts(a_g, a_s) || conflicts_disjoint_peer(a_s)) {
      continue;
    }
    const int s_nw = HardRegnoNregs(hr, probe_m.pseudo_modes[s_reg], mips_cfg);
    bool extra_words_ok = true;
    for (int w = hr; w < hr + s_nw && w < kFirstPseudoRegister; ++w) {
      if (probe_m.base_hard_reg_conflicts[a_s].TestBit(w)) {
        extra_words_ok = false;
        break;
      }
    }
    if (extra_words_ok) {
      eligible_s.push_back(s_reg);
    }
  }
  if (!displaced_pseudos.empty()) {
    for (int a_b = 0; a_b < probe_m.max_allocno; ++a_b) {
      if (probe_m.target_hr[a_b] >= 0 || probe_m.allocno_size[a_b] != 1) {
        continue;
      }
      const int b_reg = probe_m.allocno_reg[a_b];
      if (!HardRegnoModeOk(hr, probe_m.pseudo_modes[b_reg], mips_cfg) || conflicts(a_g, a_b) ||
          conflicts_disjoint_peer(a_b)) {
        continue;
      }
      bool blocks_disp = false;
      for (int d_reg : displaced_pseudos) {
        const int a_d = (d_reg < static_cast<int>(probe_m.reg_allocno.size()))
                            ? probe_m.reg_allocno[d_reg]
                            : -1;
        if (conflicts(a_d, a_b)) {
          blocks_disp = true;
          break;
        }
      }
      if (blocks_disp &&
          std::find(eligible_s.begin(), eligible_s.end(), b_reg) == eligible_s.end()) {
        eligible_s.push_back(b_reg);
      }
    }
  }
  if (eligible_s.empty()) {
    return false;
  }
  if (probe_m.base_local_reg_n_refs[hr] != 0 && probe_m.base_hard_reg_conflicts[a_g].TestBit(hr) &&
      try_local_eviction_set(eligible_s)) {
    return true;
  }
  std::vector<RankedLocalCand> case2_lg_cands;
  for (int a_lg = 0; a_lg < probe_m.max_allocno; ++a_lg) {
    if (probe_m.target_hr[a_lg] >= 0 || probe_m.allocno_size[a_lg] != 1) {
      continue;
    }
    const int lg_reg = probe_m.allocno_reg[a_lg];
    if (!HardRegnoModeOk(hr, probe_m.pseudo_modes[lg_reg], mips_cfg) || !conflicts(a_g, a_lg) ||
        conflicts_disjoint_peer(a_lg)) {
      continue;
    }
    if (std::find(eligible_s.begin(), eligible_s.end(), lg_reg) != eligible_s.end()) {
      continue;
    }
    case2_lg_cands.push_back({1, probe_m.allocno_live_length[a_lg], lg_reg});
  }
  std::sort(case2_lg_cands.begin(), case2_lg_cands.end(),
            [](const RankedLocalCand& a, const RankedLocalCand& b) {
              return std::tie(a.live_len, b.regno) > std::tie(b.live_len, a.regno);
            });
  const size_t case2_limit = std::min<size_t>(case2_lg_cands.size(), 4);
  const size_t single_b_limit = std::min<size_t>(eligible_s.size(), 6);
  for (size_t ci = 0; ci < case2_limit; ++ci) {
    const int lg_reg = case2_lg_cands[ci].regno;
    if (spilled_pseudos.empty() && eligible_s.size() > 1) {
      for (size_t bi = 0; bi < single_b_limit; ++bi) {
        if (try_local_eviction_set({eligible_s[bi], lg_reg})) {
          return true;
        }
      }
    }
    std::vector<int> evict_set = eligible_s;
    evict_set.push_back(lg_reg);
    if (try_local_eviction_set(evict_set)) {
      return true;
    }
  }
  return false;
}

void ReconstructLocalAllocEvictions(
    RtlControlFlowGraph* dst_out, const RtlControlFlowGraph& liveness_cfg,
    const RtlControlFlowGraph& base_greg_cfg, const MipsTargetConfig& mips_cfg,
    const absl::btree_set<int>& live_at_any_block_start,
    const absl::btree_map<int, PseudoLivenessSummary>& pseudo_summaries,
    const absl::btree_map<int, RegModeInfo>& pseudo_modes,
    const absl::btree_map<int, PseudoRegClassChoice>& float_pseudo_reg_classes,
    const HardRegSet& scratch_hard_regs, const ParsedGlobalAllocCfg* parsed_cache = nullptr) {
  GlobalAllocModel cur_m = BuildGlobalAllocModel(
      *dst_out, liveness_cfg, base_greg_cfg, mips_cfg, pseudo_summaries, pseudo_modes,
      float_pseudo_reg_classes, scratch_hard_regs, parsed_cache);
  SimResult cur_sim =
      cur_m.max_allocno > 0 ? SimulateGlobalAlloc(cur_m, SortAllocnoOrder(cur_m)) : SimResult{};
  if (cur_m.max_allocno == 0 || !HasAnyMismatch(cur_sim)) {
    return;
  }
  RtlControlFlowGraph best_cfg = *dst_out;
  SimResult best_sim = cur_sim;

  int reconcile_budget = 6;
  const HardRegSet eliminable_regs = EliminableRegSet();
  for (int iter = 0; iter < 16 && HasAnyMismatch(cur_sim); ++iter) {
    absl::btree_map<int, std::vector<int>> spilled_by_hr;
    absl::btree_map<int, std::vector<int>> displaced_by_hr;
    for (int a = 0; a < cur_m.max_allocno; ++a) {
      const int sim_hr = cur_sim.allocno_hr[a];
      if (sim_hr < 0 || sim_hr >= kFirstPseudoRegister) {
        continue;
      }
      if (cur_m.target_hr[a] < 0) {
        spilled_by_hr[sim_hr].push_back(cur_m.allocno_reg[a]);
      } else if (cur_m.target_hr[a] != sim_hr) {
        displaced_by_hr[sim_hr].push_back(cur_m.allocno_reg[a]);
      }
    }
    absl::btree_set<int> cand_hrs;
    for (const auto& [h, _] : spilled_by_hr) {
      cand_hrs.insert(h);
    }
    for (const auto& [h, _] : displaced_by_hr) {
      cand_hrs.insert(h);
    }
    if (cand_hrs.empty()) {
      break;
    }

    if ((cand_hrs.size() >= 2 || !spilled_by_hr.empty()) &&
        TryJointMultiRegLocalEviction(
            cand_hrs, spilled_by_hr, displaced_by_hr, liveness_cfg, base_greg_cfg, mips_cfg,
            live_at_any_block_start, pseudo_summaries, pseudo_modes, float_pseudo_reg_classes,
            scratch_hard_regs, dst_out, &cur_m, &cur_sim, &best_cfg, &best_sim, parsed_cache)) {
      continue;
    }

    bool improved = false;
    // Scan candidate hard registers in descending order (`global.c:1107`).
    for (auto rit = cand_hrs.rbegin(); rit != cand_hrs.rend() && !improved; ++rit) {
      const int hr = *rit;
      // Mirrors `global.c:513-519` (`AND_COMPL_HARD_REG_SET (hard_reg_conflicts[i],
      // eliminable_regset)`): never place a local eviction resident on an
      // eliminable register (`$fp = 30`, `$argp = 0`).
      if (eliminable_regs.TestBit(hr)) {
        continue;
      }
      const std::vector<int> empty_vec;
      const std::vector<int>& spilled_pseudos =
          spilled_by_hr.contains(hr) ? spilled_by_hr.at(hr) : empty_vec;
      const std::vector<int>& displaced_pseudos =
          displaced_by_hr.contains(hr) ? displaced_by_hr.at(hr) : empty_vec;

      std::vector<int> evictor_candidates;
      for (const auto& [p, target_hr] : base_greg_cfg.sideband.reg_renumber) {
        if (p < kFirstPseudoRegister || target_hr != hr) {
          continue;
        }
        const auto m_it = pseudo_modes.find(p);
        const RegModeInfo pmode =
            (m_it != pseudo_modes.end()) ? m_it->second : RegModeInfo{RtlMachineMode::kSi, ""};
        if (PseudoRegnoSize(pmode, mips_cfg) != 1 || !HardRegnoModeOk(hr, pmode, mips_cfg)) {
          continue;
        }
        evictor_candidates.push_back(p);
      }
      std::sort(evictor_candidates.begin(), evictor_candidates.end());

      for (int g_reg : evictor_candidates) {
        if (TrySingleRegLocalEvictionForEvictor(
                hr, g_reg, spilled_pseudos, displaced_pseudos, liveness_cfg, base_greg_cfg,
                mips_cfg, live_at_any_block_start, pseudo_summaries, pseudo_modes,
                float_pseudo_reg_classes, scratch_hard_regs, parsed_cache, &reconcile_budget,
                dst_out, &cur_m, &cur_sim, &best_cfg, &best_sim)) {
          improved = true;
          break;
        }
      }
    }
    if (!improved) {
      break;
    }
  }
  if (SimScore(best_sim) < SimScore(cur_sim)) {
    *dst_out = std::move(best_cfg);
  }
}

// Mirrors `global.c:385-388`: `reg_live_length[i] == -1` marks a constant /
// `REG_EQUIV` pseudo that `global_alloc` must refrain from placing in a hard
// register (`reg_renumber[i]` stays `-1` so `reload1.c:550-575, 1917-1929`
// rematerializes its `REG_EQUIV` constant or memory equivalence).
void SuppressSpuriousSingleSetRegEquivAllocnos(
    RtlControlFlowGraph* dst_out, const RtlControlFlowGraph& liveness_cfg,
    const RtlControlFlowGraph& base_greg_cfg, const MipsTargetConfig& mips_cfg,
    const absl::btree_set<int>& live_at_any_block_start,
    const absl::btree_map<int, PseudoLivenessSummary>& pseudo_summaries,
    const absl::btree_map<int, RegModeInfo>& pseudo_modes,
    const absl::btree_map<int, PseudoRegClassChoice>& float_pseudo_reg_classes,
    const HardRegSet& scratch_hard_regs, const ParsedGlobalAllocCfg* parsed_cache = nullptr) {
  const GlobalAllocModel post_evict_m = BuildGlobalAllocModel(
      *dst_out, liveness_cfg, base_greg_cfg, mips_cfg, pseudo_summaries, pseudo_modes,
      float_pseudo_reg_classes, scratch_hard_regs, parsed_cache);
  if (post_evict_m.max_allocno == 0) {
    return;
  }
  const SimResult post_evict_sim =
      SimulateGlobalAlloc(post_evict_m, SortAllocnoOrder(post_evict_m));
  if (post_evict_sim.secondary_mismatches == 0) {
    return;
  }
  absl::btree_set<int> single_set_reg_equiv_pseudos;
  for (const RtlBasicBlock& blk : dst_out->rpo_blocks) {
    for (const std::string& insn_str : blk.instructions) {
      auto pn = ParsePatternAndNotes(insn_str);
      if (!pn.ok() || pn->pattern.op != RtlOp::kSet || pn->pattern.children.size() != 2 ||
          !pn->pattern.children[0].IsPseudoReg()) {
        continue;
      }
      const int p = pn->pattern.children[0].RegNo();
      if (base_greg_cfg.sideband.reg_renumber.contains(p) ||
          dst_out->sideband.reg_renumber.contains(p)) {
        continue;
      }
      const auto sets_it = dst_out->sideband.reg_n_sets.find(p);
      if (sets_it == dst_out->sideband.reg_n_sets.end() || sets_it->second != 1) {
        continue;
      }
      const bool has_reg_equiv =
          std::any_of(pn->reg_notes.begin(), pn->reg_notes.end(),
                      [](const RtlRegNote& n) { return n.kind == RtlMachineMode::kRegEquiv; });
      if (has_reg_equiv) {
        single_set_reg_equiv_pseudos.insert(p);
      }
    }
  }
  bool any_marked_equiv_const = false;
  for (int a = 0; a < post_evict_m.max_allocno; ++a) {
    if (post_evict_m.target_hr[a] < 0 && post_evict_sim.allocno_hr[a] >= 0) {
      const int p = post_evict_m.allocno_reg[a];
      if (single_set_reg_equiv_pseudos.contains(p)) {
        dst_out->sideband.reg_live_length[p] = -1;
        any_marked_equiv_const = true;
      }
    }
  }
  if (any_marked_equiv_const) {
    ReconcileGlobalAllocPriorities(dst_out, liveness_cfg, base_greg_cfg, mips_cfg,
                                   live_at_any_block_start, pseudo_summaries, pseudo_modes,
                                   float_pseudo_reg_classes, scratch_hard_regs, parsed_cache);
    ReconstructLocalAllocEvictions(dst_out, liveness_cfg, base_greg_cfg, mips_cfg,
                                   live_at_any_block_start, pseudo_summaries, pseudo_modes,
                                   float_pseudo_reg_classes, scratch_hard_regs, parsed_cache);
  }
}

// Mirrors `global.c:388, 781-824, 834-886, 1102-1157, 1535-1619`: single-block
// `deaths == 1` pseudos present in `.09.greg`'s `reg_renumber` may have been
// allocated by `global_alloc` rather than `local-alloc`. Keeping such pseudos
// pre-assigned in `.08.lreg` can: (1) poison `set_preference` /
// `expand_preferences` / `regs_someone_prefers` across multi-hop or size-2
// peer chains, (2) break `expand_preferences` chains (`reg_allocno == -1`),
// (3) pollute `regs_used_so_far`, or (4) block `global.c:1141-1150` eviction
// on shared hard registers. When residual mismatches remain, progressively
// hand implicated local-classified pseudos back to `global_alloc` from the
// pristine pre-reconcile snapshot and keep the smallest partition that reduces
// `SimScore`.
void RefineLocalVsGlobalPartition(
    const RtlControlFlowGraph& clean_pre_reconcile_cfg, const RtlControlFlowGraph& liveness_cfg,
    const RtlControlFlowGraph& base_greg_cfg, const MipsTargetConfig& mips_cfg,
    const absl::btree_set<int>& live_at_any_block_start,
    const absl::btree_map<int, PseudoLivenessSummary>& pseudo_summaries,
    const absl::btree_map<int, RegModeInfo>& pseudo_modes,
    const absl::btree_map<int, PseudoRegClassChoice>& float_pseudo_reg_classes,
    const HardRegSet& scratch_hard_regs, const std::array<bool, 2>& class_exhausted,
    const std::array<bool, 2>& strict_reload_order, RtlControlFlowGraph* dst_out,
    const ParsedGlobalAllocCfg* parsed_cache = nullptr) {
  auto eval_cfg = [&](const RtlControlFlowGraph& cfg) {
    GlobalAllocModel m = BuildGlobalAllocModel(
        cfg, liveness_cfg, base_greg_cfg, mips_cfg, pseudo_summaries, pseudo_modes,
        float_pseudo_reg_classes, scratch_hard_regs, parsed_cache);
    SimResult sim = m.max_allocno > 0 ? SimulateGlobalAlloc(m, SortAllocnoOrder(m)) : SimResult{};
    return std::make_pair(std::move(m), std::move(sim));
  };

  auto [cur_m, cur_sim] = eval_cfg(*dst_out);
  if (cur_m.max_allocno == 0 || !HasAnyMismatch(cur_sim) ||
      clean_pre_reconcile_cfg.sideband.reg_renumber.empty()) {
    return;
  }

  bool mismatch_gpr = false;
  bool mismatch_fpr = false;
  absl::btree_set<int> mismatch_hrs;
  absl::btree_set<int> seed_pseudos;
  auto record_hr_slots = [&](int hr, const RegModeInfo& pm) {
    if (hr < 0 || hr >= kFirstPseudoRegister) {
      return;
    }
    const int nw = HardRegnoNregs(hr, pm, mips_cfg);
    for (int w = 0; w < nw && hr + w < kFirstPseudoRegister; ++w) {
      const int r = hr + w;
      mismatch_hrs.insert(r);
      if (r >= kFirstFprRegnum && r <= kLastFprRegnum) {
        mismatch_fpr = true;
      } else if (r >= 2 && r < kFirstFprRegnum) {
        mismatch_gpr = true;
      }
    }
  };
  for (int a = 0; a < cur_m.max_allocno; ++a) {
    if (cur_sim.allocno_hr[a] == cur_m.target_hr[a]) {
      continue;
    }
    const int p = cur_m.allocno_reg[a];
    seed_pseudos.insert(p);
    const RegModeInfo& pm = cur_m.pseudo_modes[p];
    if (pm.mode == RtlMachineMode::kSf || pm.mode == RtlMachineMode::kDf) {
      mismatch_fpr = true;
    } else {
      mismatch_gpr = true;
    }
    record_hr_slots(cur_sim.allocno_hr[a], pm);
    record_hr_slots(cur_m.target_hr[a], pm);
    for (int b = 0; b < cur_m.max_allocno; ++b) {
      if (b != a && (cur_m.ConflictP(a, b) || cur_m.ConflictP(b, a))) {
        seed_pseudos.insert(cur_m.allocno_reg[b]);
      }
    }
  }
  for (int k = kFirstPseudoRegister; k < cur_m.max_regno; ++k) {
    if (cur_m.local_reg_renumber[k] < 0) {
      continue;
    }
    const int expected_hr =
        cur_m.has_target_greg ? cur_m.target_reg_renumber[k] : cur_m.local_reg_renumber[k];
    const int got_hr =
        (k < static_cast<int>(cur_sim.reg_renumber.size())) ? cur_sim.reg_renumber[k] : -1;
    if (got_hr != expected_hr) {
      seed_pseudos.insert(k);
      record_hr_slots(got_hr, cur_m.pseudo_modes[k]);
      record_hr_slots(expected_hr, cur_m.pseudo_modes[k]);
    }
  }

  auto extract_pseudo = [](const RtlExpr& e) -> int {
    if (e.op == RtlOp::kReg && !e.IsArgPointerReg() && e.RegNo() >= kFirstPseudoRegister) {
      return e.RegNo();
    }
    if (e.op == RtlOp::kSubreg && !e.children.empty() && e.children[0].op == RtlOp::kReg &&
        !e.children[0].IsArgPointerReg() && e.children[0].RegNo() >= kFirstPseudoRegister) {
      return e.children[0].RegNo();
    }
    return -1;
  };
  absl::btree_map<int, absl::btree_set<int>> pref_adj;
  absl::btree_set<int> direct_pref_source_locals;
  auto add_edge = [&](int u, int v) {
    if (u >= kFirstPseudoRegister && v >= kFirstPseudoRegister && u != v) {
      pref_adj[u].insert(v);
      pref_adj[v].insert(u);
    }
  };
  for (const RtlBasicBlock& blk : liveness_cfg.rpo_blocks) {
    for (const std::string& insn_s : blk.instructions) {
      auto pn = ParsePatternAndNotes(insn_s);
      if (!pn.ok()) {
        continue;
      }
      auto handle_set = [&](const RtlExpr& s_expr) {
        if (s_expr.op != RtlOp::kSet || s_expr.children.size() != 2) {
          return;
        }
        const int d_p = extract_pseudo(s_expr.children[0]);
        const RtlExpr& src = s_expr.children[1];
        int s_p = extract_pseudo(src);
        if (s_p < 0 && !src.children.empty() && src.op != RtlOp::kMem && src.op != RtlOp::kCall) {
          s_p = extract_pseudo(src.children[0]);
        }
        add_edge(d_p, s_p);
        // Mirrors `global.c:834-872, 1535-1605` (`prune_preferences` +
        // `set_preference`): a local pseudo paired in `(set dst src)` (`dst` vs
        // `src` or `XEXP(src, 0)`) with a global pseudo supplies a hard-reg
        // preference to that global allocno and seeds `regs_used_so_far`
        // (`global.c:527, 952`).
        if (d_p >= kFirstPseudoRegister && s_p >= kFirstPseudoRegister && d_p != s_p) {
          const bool d_local = clean_pre_reconcile_cfg.sideband.reg_renumber.contains(d_p);
          const bool s_local = clean_pre_reconcile_cfg.sideband.reg_renumber.contains(s_p);
          if (d_local && !s_local) {
            direct_pref_source_locals.insert(d_p);
          } else if (s_local && !d_local) {
            direct_pref_source_locals.insert(s_p);
          }
        }
        for (const RtlRegNote& note : pn->reg_notes) {
          if (note.kind == RtlMachineMode::kRegDead) {
            add_edge(d_p, extract_pseudo(note.datum));
          } else if (note.kind == RtlMachineMode::kRegEqual) {
            int eq_p = extract_pseudo(note.datum);
            if (eq_p < 0 && !note.datum.children.empty()) {
              eq_p = extract_pseudo(note.datum.children[0]);
            }
            add_edge(d_p, eq_p);
          }
        }
      };
      if (pn->pattern.op == RtlOp::kSet) {
        handle_set(pn->pattern);
      } else if (pn->pattern.op == RtlOp::kParallel) {
        for (const RtlExpr& ch : pn->pattern.children) {
          handle_set(ch);
        }
      }
    }
  }

  // Traverse only through global allocnos to find the 1-hop local boundary
  // (`global.c:781-824, 1535-1619`): erasing a boundary local restores
  // preference propagation across `expand_preferences` without destroying
  // 2-hop local preference sources (e.g. `r80->2 -> r74 -> r114` or
  // `r101->40 -> r93 -> r109 -> r107 -> r134`).
  auto in_mismatch_bank = [&](int hr) {
    return (mismatch_gpr && hr >= 2 && hr < kFirstFprRegnum) ||
           (mismatch_fpr && hr >= kFirstFprRegnum && hr <= kLastFprRegnum);
  };
  absl::btree_set<int> global_visited;
  std::vector<int> global_queue;
  absl::btree_set<int> tier0_boundary;
  for (int p : seed_pseudos) {
    if (clean_pre_reconcile_cfg.sideband.reg_renumber.contains(p)) {
      const int hr = clean_pre_reconcile_cfg.sideband.reg_renumber.at(p);
      if (in_mismatch_bank(hr)) {
        tier0_boundary.insert(p);
      }
    } else if (global_visited.insert(p).second) {
      global_queue.push_back(p);
    }
  }
  for (size_t qi = 0; qi < global_queue.size(); ++qi) {
    const auto it = pref_adj.find(global_queue[qi]);
    if (it == pref_adj.end()) {
      continue;
    }
    for (int nxt : it->second) {
      if (auto lit = clean_pre_reconcile_cfg.sideband.reg_renumber.find(nxt);
          lit != clean_pre_reconcile_cfg.sideband.reg_renumber.end() && lit->second >= 0 &&
          lit->second < kFirstPseudoRegister) {
        if (in_mismatch_bank(lit->second)) {
          tier0_boundary.insert(nxt);
        }
      } else if (global_visited.insert(nxt).second) {
        global_queue.push_back(nxt);
      }
    }
  }

  absl::btree_set<int> pref_component = seed_pseudos;
  std::vector<int> bfs_queue(seed_pseudos.begin(), seed_pseudos.end());
  for (size_t qi = 0; qi < bfs_queue.size(); ++qi) {
    const auto it = pref_adj.find(bfs_queue[qi]);
    if (it == pref_adj.end()) {
      continue;
    }
    for (int nxt : it->second) {
      if (pref_component.insert(nxt).second) {
        bfs_queue.push_back(nxt);
      }
    }
  }

  absl::btree_set<int> tier1_pref;
  absl::btree_set<int> tier2_hrs;
  absl::btree_set<int> tier2_hrs_keep_pref_sources;
  absl::btree_set<int> tier4_bank;
  absl::btree_set<int> tier4_bank_keep_pref_sources;
  absl::btree_set<int> tier5_all;
  const bool mismatch_touches_md =
      mismatch_hrs.contains(kHiRegnum) || mismatch_hrs.contains(kLoRegnum);
  for (const auto& [p, hr] : clean_pre_reconcile_cfg.sideband.reg_renumber) {
    if (p < kFirstPseudoRegister || hr < 0 || hr >= kFirstPseudoRegister) {
      continue;
    }
    const auto mit = pseudo_modes.find(p);
    const RegModeInfo pm =
        (mit != pseudo_modes.end()) ? mit->second : RegModeInfo{RtlMachineMode::kSi, ""};
    const bool is_local_eligible_32bit_di_md =
        !mips_cfg.gp_64bit && hr == kHiRegnum && pm.mode == RtlMachineMode::kDi;
    if (!is_local_eligible_32bit_di_md || mismatch_touches_md) {
      tier5_all.insert(p);
    }
    if (in_mismatch_bank(hr)) {
      tier4_bank.insert(p);
      if (!direct_pref_source_locals.contains(p)) {
        tier4_bank_keep_pref_sources.insert(p);
      }
      if (pref_component.contains(p)) {
        tier1_pref.insert(p);
      }
    }
    const int nw = HardRegnoNregs(hr, pm, mips_cfg);
    for (int w = 0; w < nw && hr + w < kFirstPseudoRegister; ++w) {
      if (mismatch_hrs.contains(hr + w)) {
        tier2_hrs.insert(p);
        if (!direct_pref_source_locals.contains(p)) {
          tier2_hrs_keep_pref_sources.insert(p);
        }
        break;
      }
    }
  }
  absl::btree_set<int> tier3_union = tier1_pref;
  tier3_union.insert(tier2_hrs.begin(), tier2_hrs.end());

  struct PartitionCand {
    absl::btree_set<int> erase_set;
    bool allow_eviction_recovery = true;
  };
  std::vector<PartitionCand> candidates;
  auto push_unique = [&](const absl::btree_set<int>& s, bool allow_evict) {
    if (s.empty()) {
      return;
    }
    for (PartitionCand& prev : candidates) {
      if (prev.erase_set == s) {
        prev.allow_eviction_recovery = prev.allow_eviction_recovery || allow_evict;
        return;
      }
    }
    candidates.push_back({s, allow_evict});
  };
  // Try erasing non-preference-source locals on `mismatch_hrs` before wider
  // tiers so `global.c:834-872` (`prune_preferences`) keeps global hard-reg
  // preferences seeded by surviving `set_preference` locals (`global.c:1535`).
  push_unique(tier2_hrs_keep_pref_sources, /*allow_evict=*/true);
  // Try individual boundary locals first (fast path without eviction search)
  // when multiple boundary locals exist, then the full 1-hop boundary, then
  // progressively wider tiers.
  if (tier0_boundary.size() > 1) {
    int singleton_probes = 0;
    for (int p : tier0_boundary) {
      if (++singleton_probes > 12) {
        break;
      }
      push_unique({p}, /*allow_evict=*/false);
    }
  }
  push_unique(tier0_boundary, /*allow_evict=*/true);
  push_unique(tier1_pref, /*allow_evict=*/true);
  push_unique(tier2_hrs, /*allow_evict=*/true);
  push_unique(tier3_union, /*allow_evict=*/true);
  push_unique(tier4_bank_keep_pref_sources, /*allow_evict=*/true);
  push_unique(tier4_bank, /*allow_evict=*/true);
  push_unique(tier5_all, /*allow_evict=*/true);

  const auto orig_score = SimScore(cur_sim);
  auto best_score = orig_score;
  RtlControlFlowGraph best_cfg = *dst_out;

  for (const PartitionCand& pc : candidates) {
    RtlControlFlowGraph cand = clean_pre_reconcile_cfg;
    for (int p : pc.erase_set) {
      cand.sideband.reg_renumber.erase(p);
    }
    EnforceBlockAllocQuantityAtomicity(&cand, liveness_cfg, mips_cfg, live_at_any_block_start,
                                       pseudo_summaries, pseudo_modes, float_pseudo_reg_classes,
                                       /*atomicity_erased_pseudos=*/nullptr);
    auto [cand_m, cand_sim] = eval_cfg(cand);
    if (HasAnyMismatch(cand_sim)) {
      ReconcileGlobalAllocPriorities(&cand, liveness_cfg, base_greg_cfg, mips_cfg,
                                     live_at_any_block_start, pseudo_summaries, pseudo_modes,
                                     float_pseudo_reg_classes, scratch_hard_regs, parsed_cache);
      std::tie(cand_m, cand_sim) = eval_cfg(cand);
    }
    if (HasAnyMismatch(cand_sim) && pc.allow_eviction_recovery) {
      ReconstructLocalAllocEvictions(&cand, liveness_cfg, base_greg_cfg, mips_cfg,
                                     live_at_any_block_start, pseudo_summaries, pseudo_modes,
                                     float_pseudo_reg_classes, scratch_hard_regs, parsed_cache);
      SuppressSpuriousSingleSetRegEquivAllocnos(
          &cand, liveness_cfg, base_greg_cfg, mips_cfg, live_at_any_block_start, pseudo_summaries,
          pseudo_modes, float_pseudo_reg_classes, scratch_hard_regs, parsed_cache);
      std::tie(cand_m, cand_sim) = eval_cfg(cand);
    }
    if (SimScore(cand_sim) < best_score) {
      best_score = SimScore(cand_sim);
      best_cfg = std::move(cand);
      if (!HasAnyMismatch(cand_sim)) {
        break;
      }
    }
  }

  if (best_score < orig_score) {
    *dst_out = std::move(best_cfg);
    // Preserve `local-alloc` block priority compatibility on surviving local
    // pseudos when doing so does not regress `global_alloc` simulation.
    RtlControlFlowGraph with_local_pri = *dst_out;
    ReconcileLocalBlockAllocPriorities(
        &with_local_pri, liveness_cfg, mips_cfg, live_at_any_block_start, pseudo_summaries,
        pseudo_modes, float_pseudo_reg_classes, class_exhausted, strict_reload_order);
    auto [lp_m, lp_sim] = eval_cfg(with_local_pri);
    if (SimScore(lp_sim) <= best_score) {
      *dst_out = std::move(with_local_pri);
    }
  }
}

// Mirrors `global.c:383, 1203` (`global_alloc` + `retry_global_alloc`): if a
// 32-bit `DI` `mulsidi3` pseudo originally allocated to `HI` (`64..65`) was
// reallocated to a GPR by `retry_global_alloc`, overlapping single-MD (`HI`/`LO`)
// pseudos whose targets are in `GR_REGS` would now grab the vacated `HI`/`LO`.
// Iteratively pin those single-MD pseudos onto their target GPRs and commit iff
// `SimScore` strictly improves.
void PinSingleMdPseudosOverlappingGprDiMult(
    const RtlControlFlowGraph& liveness_cfg, const RtlControlFlowGraph& base_greg_cfg,
    const MipsTargetConfig& mips_cfg, const absl::btree_set<int>& all_di_mult_pseudos,
    const absl::btree_map<int, PseudoLivenessSummary>& pseudo_summaries,
    const absl::btree_map<int, RegModeInfo>& pseudo_modes,
    const absl::btree_map<int, PseudoRegClassChoice>& float_pseudo_reg_classes,
    const HardRegSet& scratch_hard_regs, RtlControlFlowGraph* dst_out,
    const ParsedGlobalAllocCfg* parsed_cache = nullptr) {
  if (mips_cfg.gp_64bit || all_di_mult_pseudos.empty()) {
    return;
  }
  const GlobalAllocModel base_m = BuildGlobalAllocModel(
      *dst_out, liveness_cfg, base_greg_cfg, mips_cfg, pseudo_summaries, pseudo_modes,
      float_pseudo_reg_classes, scratch_hard_regs, parsed_cache);
  if (base_m.max_allocno == 0) {
    return;
  }
  const SimResult base_sim =
      SimulateGlobalAlloc(base_m, SortAllocnoOrder(base_m), /*simulate_reload_spills=*/false);
  if (!HasAnyMismatch(base_sim)) {
    return;
  }
  const SimResult base_reload_sim =
      SimulateGlobalAlloc(base_m, SortAllocnoOrder(base_m), /*simulate_reload_spills=*/true);

  RtlControlFlowGraph cand = *dst_out;
  GlobalAllocModel cur_m = base_m;
  SimResult cur_sim = base_sim;
  bool any_pinned = false;
  for (int iter = 0; iter < 4 && HasAnyMismatch(cur_sim); ++iter) {
    bool iter_pinned = false;
    for (int a = 0; a < cur_m.max_allocno; ++a) {
      const int sim_hr = cur_sim.allocno_hr[a];
      const int thr = cur_m.target_hr[a];
      if ((sim_hr != kHiRegnum && sim_hr != kLoRegnum) || thr < 2 || thr >= kFirstFprRegnum) {
        continue;
      }
      const int p = cur_m.allocno_reg[a];
      const auto sit = pseudo_summaries.find(p);
      if (sit == pseudo_summaries.end() ||
          sit->second.single_reg_md_class == MipsRegClass::kNoRegs ||
          sit->second.blocks_referenced.size() != 1) {
        continue;
      }
      const size_t pb = *sit->second.blocks_referenced.begin();
      bool overlaps_gpr_di_mult = false;
      for (int dp : all_di_mult_pseudos) {
        const auto d_ren = base_greg_cfg.sideband.reg_renumber.find(dp);
        if (d_ren == base_greg_cfg.sideband.reg_renumber.end() || d_ren->second < 2 ||
            d_ren->second >= kFirstFprRegnum) {
          continue;
        }
        const auto dsit = pseudo_summaries.find(dp);
        if (dsit == pseudo_summaries.end() || !dsit->second.blocks_referenced.contains(pb)) {
          continue;
        }
        if (dsit->second.blocks_referenced.size() > 1 ||
            (sit->second.def_insn_idx <= dsit->second.death_insn_idx &&
             dsit->second.def_insn_idx <= sit->second.death_insn_idx)) {
          overlaps_gpr_di_mult = true;
          break;
        }
      }
      if (overlaps_gpr_di_mult) {
        cand.sideband.reg_renumber[p] = thr;
        iter_pinned = true;
        any_pinned = true;
      }
    }
    if (!iter_pinned) {
      break;
    }
    cur_m = BuildGlobalAllocModel(cand, liveness_cfg, base_greg_cfg, mips_cfg, pseudo_summaries,
                                  pseudo_modes, float_pseudo_reg_classes, scratch_hard_regs,
                                  parsed_cache);
    cur_sim = cur_m.max_allocno > 0 ? SimulateGlobalAlloc(cur_m, SortAllocnoOrder(cur_m),
                                                          /*simulate_reload_spills=*/false)
                                    : SimResult{};
  }
  if (any_pinned && SimScore(cur_sim) < SimScore(base_sim)) {
    const SimResult cur_reload_sim = cur_m.max_allocno > 0
                                         ? SimulateGlobalAlloc(cur_m, SortAllocnoOrder(cur_m),
                                                               /*simulate_reload_spills=*/true)
                                         : SimResult{};
    if (SimScore(cur_reload_sim) <= SimScore(base_reload_sim)) {
      *dst_out = std::move(cand);
    }
  }
}

// Mirrors `reload1.c:1577-1584, 3497, 3628-3711` and `global.c:383, 1203`: in
// an exhausted register bank containing an unallocated `(clobber (scratch:M))`,
// `reload` will spill the lowest-use registers and call `retry_global_alloc` on
// their occupants. If a single-block pseudo occupying a minimum-use register
// has zero free non-minimum-use registers across its live range, promote it to
// `global_alloc` (`reg_allocno >= 0`) when doing so preserves `SimScore`, so
// `retry_global_alloc` can rotate it without allocating an extra stack slot.
void PromoteMinUseScratchBankLocalsForRetryGlobalAlloc(
    const RtlControlFlowGraph& liveness_cfg, const RtlControlFlowGraph& base_greg_cfg,
    const MipsTargetConfig& mips_cfg,
    const absl::btree_map<int, PseudoLivenessSummary>& pseudo_summaries,
    const absl::btree_map<int, RegModeInfo>& pseudo_modes,
    const absl::btree_map<int, PseudoRegClassChoice>& float_pseudo_reg_classes,
    const HardRegSet& scratch_hard_regs, const std::array<bool, 2>& class_exhausted,
    RtlControlFlowGraph* dst_out, const ParsedGlobalAllocCfg* parsed_cache = nullptr) {
  std::array<bool, 2> has_scratch_clobber = {false, false};
  for (const RtlBasicBlock& blk : dst_out->rpo_blocks) {
    for (const std::string& insn_str : blk.instructions) {
      auto pn = ParsePatternAndNotes(insn_str);
      if (!pn.ok()) {
        continue;
      }
      pn->pattern.Visit([&](const RtlExpr& expr) {
        if (expr.op == RtlOp::kClobber && expr.children.size() == 1 &&
            expr.children[0].op == RtlOp::kScratch) {
          const bool is_fp =
              IsFloatOrComplexFloatMode({expr.children[0].mode, expr.children[0].raw_mode});
          has_scratch_clobber[is_fp ? 0 : 1] = true;
        }
      });
    }
  }
  if (!(class_exhausted[0] && has_scratch_clobber[0]) &&
      !(class_exhausted[1] && has_scratch_clobber[1])) {
    return;
  }

  std::array<int, kFirstPseudoRegister> hr_uses{};
  for (const auto& [p, hr] : base_greg_cfg.sideband.reg_renumber) {
    if (p < kFirstPseudoRegister || hr < 0 || hr >= kFirstPseudoRegister) {
      continue;
    }
    const auto rit = dst_out->sideband.reg_n_refs.find(p);
    const int refs =
        (rit != dst_out->sideband.reg_n_refs.end() && rit->second > 0) ? rit->second : 0;
    const auto mit = pseudo_modes.find(p);
    const RegModeInfo pm =
        (mit != pseudo_modes.end()) ? mit->second : RegModeInfo{RtlMachineMode::kSi, ""};
    const int nregs = HardRegnoNregs(hr, pm, mips_cfg);
    for (int k = hr; k < hr + nregs && k < kFirstPseudoRegister; ++k) {
      hr_uses[k] += refs;
    }
  }

  auto eval_score = [&](const RtlControlFlowGraph& cfg) {
    const GlobalAllocModel m = BuildGlobalAllocModel(
        cfg, liveness_cfg, base_greg_cfg, mips_cfg, pseudo_summaries, pseudo_modes,
        float_pseudo_reg_classes, scratch_hard_regs, parsed_cache);
    const SimResult sim =
        m.max_allocno > 0 ? SimulateGlobalAlloc(m, SortAllocnoOrder(m)) : SimResult{};
    return SimScore(sim);
  };
  const HardRegSet call_used = CallUsedRegSet(mips_cfg);
  auto cur_score = eval_score(*dst_out);

  for (int cls = 0; cls < 2; ++cls) {
    if (!class_exhausted[cls] || !has_scratch_clobber[cls]) {
      continue;
    }
    const int bank_lo = (cls == 0) ? kFirstFprRegnum : 2;
    const int bank_hi = (cls == 0) ? kLastFprRegnum : 25;
    const int bank_step = (cls == 0 && !mips_cfg.float_64bit) ? 2 : 1;
    int min_uses = std::numeric_limits<int>::max();
    for (int r = bank_lo; r <= bank_hi; r += bank_step) {
      if (hr_uses[r] > 0) {
        min_uses = std::min(min_uses, hr_uses[r]);
      }
    }
    if (min_uses == std::numeric_limits<int>::max()) {
      continue;
    }

    std::vector<std::pair<int, int>> cands;  // (hr, pseudo)
    for (const auto& [p, hr] : dst_out->sideband.reg_renumber) {
      if (p < kFirstPseudoRegister || hr < bank_lo || hr > bank_hi ||
          ((hr - bank_lo) % bank_step) != 0 || hr_uses[hr] != min_uses) {
        continue;
      }
      const auto mit = pseudo_modes.find(p);
      const RegModeInfo pm =
          (mit != pseudo_modes.end()) ? mit->second : RegModeInfo{RtlMachineMode::kSi, ""};
      if (HardRegnoNregs(hr, pm, mips_cfg) != bank_step) {
        continue;
      }
      const auto sit = pseudo_summaries.find(p);
      if (sit == pseudo_summaries.end() || sit->second.blocks_referenced.size() != 1) {
        continue;
      }
      const size_t pb = *sit->second.blocks_referenced.begin();
      const auto cc_it = dst_out->sideband.reg_n_calls_crossed.find(p);
      const bool crosses_call =
          (cc_it != dst_out->sideband.reg_n_calls_crossed.end() && cc_it->second > 0);
      bool has_free_non_min_reg = false;
      for (int r = bank_lo; r <= bank_hi; r += bank_step) {
        if (hr_uses[r] <= min_uses || (crosses_call && call_used.TestBit(r))) {
          continue;
        }
        bool covered = false;
        for (const auto& [q, q_hr] : base_greg_cfg.sideband.reg_renumber) {
          if (q == p || q < kFirstPseudoRegister || q_hr < 0) {
            continue;
          }
          const auto qmit = pseudo_modes.find(q);
          const RegModeInfo qm =
              (qmit != pseudo_modes.end()) ? qmit->second : RegModeInfo{RtlMachineMode::kSi, ""};
          const int qnw = HardRegnoNregs(q_hr, qm, mips_cfg);
          if (r < q_hr || r >= q_hr + qnw) {
            continue;
          }
          const auto qsit = pseudo_summaries.find(q);
          if (qsit == pseudo_summaries.end() || !qsit->second.blocks_referenced.contains(pb)) {
            continue;
          }
          if (qsit->second.blocks_referenced.size() > 1 ||
              (std::max(sit->second.def_insn_idx, qsit->second.def_insn_idx) <
               std::min(sit->second.death_insn_idx, qsit->second.death_insn_idx))) {
            covered = true;
            break;
          }
        }
        if (!covered) {
          has_free_non_min_reg = true;
          break;
        }
      }
      if (!has_free_non_min_reg) {
        cands.emplace_back(hr, p);
      }
    }
    std::sort(cands.begin(), cands.end(), std::greater<std::pair<int, int>>());
    for (const auto& [hr, p] : cands) {
      RtlControlFlowGraph cand = *dst_out;
      cand.sideband.reg_renumber.erase(p);
      auto cand_score = eval_score(cand);
      if (cand_score <= cur_score) {
        *dst_out = std::move(cand);
        cur_score = cand_score;
        continue;
      }
      // Break `allocno_compare` ties among the bank's min-use / `$fp` global
      // allocnos strictly in ascending `target_hr` order via `reg_live_length`
      // only, keeping `reg_n_refs` (and therefore `reload1.c:3628-3638`
      // `hard_reg_n_uses`) invariant.
      const GlobalAllocModel cm = BuildGlobalAllocModel(
          cand, liveness_cfg, base_greg_cfg, mips_cfg, pseudo_summaries, pseudo_modes,
          float_pseudo_reg_classes, scratch_hard_regs, parsed_cache);
      std::vector<int> tied_group;
      for (int a = 0; a < cm.max_allocno; ++a) {
        const int thr = cm.target_hr[a];
        const bool in_min_group = (thr >= bank_lo && thr <= bank_hi && hr_uses[thr] == min_uses) ||
                                  (cls == 1 && thr == kFramePointerRegnum);
        if (in_min_group && cm.allocno_n_refs[a] > 0 && cm.allocno_live_length[a] > 0) {
          tied_group.push_back(a);
        }
      }
      if (tied_group.size() >= 2) {
        std::sort(tied_group.begin(), tied_group.end(), [&](int a, int b) {
          return std::tie(cm.target_hr[a], a) < std::tie(cm.target_hr[b], b);
        });
        const absl::btree_set<int> equiv_doubled_pseudos =
            CollectRegEquivDoubledPseudos(cand, parsed_cache);
        int prev_pri = std::numeric_limits<int>::max();
        int prev_a = -1;
        for (int a : tied_group) {
          const int reg_a = cm.allocno_reg[a];
          const int refs = cm.allocno_n_refs[a];
          const int sz = std::max(1, cm.allocno_size[a]);
          const bool need_even = equiv_doubled_pseudos.contains(reg_a);
          int len = cm.allocno_live_length[a];
          if (need_even && (len % 2 != 0)) {
            ++len;
          }
          int pri = ComputeAllocnoPriority(refs, len, sz);
          while (len < 100000 && (pri > prev_pri || (pri == prev_pri && a < prev_a))) {
            len += need_even ? 2 : 1;
            pri = ComputeAllocnoPriority(refs, len, sz);
          }
          cand.sideband.reg_live_length[reg_a] = len;
          prev_pri = pri;
          prev_a = a;
        }
        cand_score = eval_score(cand);
        if (cand_score <= cur_score) {
          *dst_out = std::move(cand);
          cur_score = cand_score;
        }
      }
    }
  }
}

void RunOptimizingGlobalAllocInverseOnce(const RtlControlFlowGraph& base_greg_cfg,
                                         const CompilationProfile& profile,
                                         const MipsTargetConfig& mips_cfg, int base_max_regno,
                                         RtlControlFlowGraph* dst_out) {
  *dst_out = base_greg_cfg;
  dst_out->pass = RtlPassKind::kLreg;
  dst_out->sideband.max_regno = base_max_regno;

  // Deterministically recompute `flow.c` liveness sidebands and death notes on
  // a temporary copy (preserving `dst_out->rpo_blocks` verbatim and preserving
  // zero-occurrence phantom pseudos in `sideband`).
  RtlControlFlowGraph liveness_cfg = *dst_out;
  ReconstructRtlLiveness(&liveness_cfg, profile,
                         {.reload_completed = false,
                          .update_reg_notes = true,
                          .preserve_phantom_pseudos = true,
                          .apply_post_sched_and_equiv_live_length = true,
                          .include_call_reg_notes = true});
  dst_out->sideband.basic_block_live_at_start =
      std::move(liveness_cfg.sideband.basic_block_live_at_start);
  const absl::flat_hash_map<int, int> orig_reg_n_refs = liveness_cfg.sideband.reg_n_refs;
  dst_out->sideband.reg_n_refs = std::move(liveness_cfg.sideband.reg_n_refs);
  dst_out->sideband.reg_n_sets = std::move(liveness_cfg.sideband.reg_n_sets);
  dst_out->sideband.reg_n_deaths = std::move(liveness_cfg.sideband.reg_n_deaths);
  dst_out->sideband.reg_live_length = std::move(liveness_cfg.sideband.reg_live_length);
  dst_out->sideband.reg_n_calls_crossed = std::move(liveness_cfg.sideband.reg_n_calls_crossed);
  dst_out->sideband.max_regno =
      std::max(dst_out->sideband.max_regno, liveness_cfg.sideband.max_regno);
  {
    bool any_pseudo_live_len = false;
    for (const auto& [r, len] : dst_out->sideband.reg_live_length) {
      if (r >= kFirstPseudoRegister && len != 0) {
        any_pseudo_live_len = true;
        break;
      }
    }
    if (!any_pseudo_live_len) {
      dst_out->sideband.reg_live_length.try_emplace(kFirstPseudoRegister, -1);
      dst_out->sideband.basic_block_live_at_start.try_emplace(0);
    }
  }

  // `combine.c:10839` (`distribute_notes`) can emit a standalone `(use (reg:M p))`
  // anchor before `combine.c:2336` eliminates the last setter of `p` and
  // clears `reg_n_refs[p] = 0` (`reg_n_sets[p] == 0`, `p` not live at entry).
  // Clear `reg_n_refs` and block-start liveness for such orphaned `USE`-only
  // pseudos so neither `GlobalAllocModel` nor `global_alloc` allocates them.
  {
    absl::btree_set<int> use_insn_pseudos;
    absl::btree_set<int> non_use_insn_pseudos;
    for (const RtlBasicBlock& blk : dst_out->rpo_blocks) {
      for (const std::string& insn_str : blk.instructions) {
        auto pn = ParsePatternAndNotes(insn_str);
        if (!pn.ok()) {
          continue;
        }
        absl::btree_set<int>* bucket =
            (pn->pattern.op == RtlOp::kUse) ? &use_insn_pseudos : &non_use_insn_pseudos;
        pn->pattern.Visit([&](const RtlExpr& expr) {
          if (expr.IsPseudoReg()) {
            bucket->insert(expr.RegNo());
          }
        });
        for (const RtlExpr& fu : pn->call_fusage) {
          fu.Visit([&](const RtlExpr& expr) {
            if (expr.IsPseudoReg()) {
              non_use_insn_pseudos.insert(expr.RegNo());
            }
          });
        }
      }
    }
    for (int p : use_insn_pseudos) {
      if (non_use_insn_pseudos.contains(p) || base_greg_cfg.sideband.reg_renumber.contains(p)) {
        continue;
      }
      if (auto s_it = dst_out->sideband.reg_n_sets.find(p);
          s_it != dst_out->sideband.reg_n_sets.end() && s_it->second != 0) {
        continue;
      }
      dst_out->sideband.reg_n_refs.erase(p);
      dst_out->sideband.reg_live_length.erase(p);
      dst_out->sideband.reg_n_calls_crossed.erase(p);
      std::vector<int> empty_bbs;
      for (auto& [bb_id, live_set] : dst_out->sideband.basic_block_live_at_start) {
        live_set.erase(p);
        if (live_set.empty()) {
          empty_bbs.push_back(bb_id);
        }
      }
      for (int bb_id : empty_bbs) {
        dst_out->sideband.basic_block_live_at_start.erase(bb_id);
      }
    }
  }

  const MipsCfgRegAllocSummary alloc_summary =
      AnalyzeCfgForMipsRegAlloc(*dst_out, liveness_cfg, mips_cfg);
  const absl::btree_set<int>& live_at_any_block_start = alloc_summary.live_at_any_block_start;
  const absl::btree_map<int, PseudoLivenessSummary>& pseudo_summaries =
      alloc_summary.pseudo_summaries;
  const absl::btree_map<int, RegModeInfo>& pseudo_modes = alloc_summary.pseudo_modes;
  const absl::btree_map<int, PseudoRegClassChoice>& float_pseudo_reg_classes =
      alloc_summary.float_pseudo_reg_classes;
  const HardRegSet& scratch_hard_regs = alloc_summary.scratch_hard_regs;
  const absl::btree_set<int>& all_di_mult_pseudos = alloc_summary.all_di_mult_pseudos;
  const int num_hard_non_hi_di_mults = alloc_summary.num_hard_non_hi_di_mults;
  const std::vector<std::vector<bool>>& block_insn_clobbers_md =
      alloc_summary.block_insn_clobbers_md;

  // Determine which pseudos in `sideband.reg_renumber` were allocated by
  // `global.c:global_alloc` rather than `local-alloc.c:block_alloc`.
  absl::btree_set<int> reload_spilled_pseudos;
  for (const RtlSpillSlotInfo& slot : base_greg_cfg.sideband.spill_slots) {
    if (slot.recovered_pseudo_regno >= kFirstPseudoRegister) {
      reload_spilled_pseudos.insert(slot.recovered_pseudo_regno);
    }
  }
  bool has_competing_md_reload_demand = (num_hard_non_hi_di_mults > 0);
  if (!has_competing_md_reload_demand && !mips_cfg.gp_64bit) {
    for (int q : all_di_mult_pseudos) {
      const auto q_it = base_greg_cfg.sideband.reg_renumber.find(q);
      if (q_it == base_greg_cfg.sideband.reg_renumber.end() || q_it->second != kHiRegnum) {
        has_competing_md_reload_demand = true;
        break;
      }
    }
    if (!has_competing_md_reload_demand) {
      for (const auto& [q, sum] : pseudo_summaries) {
        if (sum.single_reg_md_class != MipsRegClass::kNoRegs) {
          const auto q_it = base_greg_cfg.sideband.reg_renumber.find(q);
          if (q_it == base_greg_cfg.sideband.reg_renumber.end() || q_it->second < kHiRegnum) {
            has_competing_md_reload_demand = true;
            break;
          }
        }
      }
    }
  }

  std::vector<int> global_pseudos_to_erase;
  for (const auto& [regno, hard_reg] : dst_out->sideband.reg_renumber) {
    bool is_global_alloc_pseudo = false;
    const auto mode_it = pseudo_modes.find(regno);
    // Mirrors `local-alloc.c:470-478` (`local_alloc`), `reload1.c:3493-3499`
    // (`spill_hard_reg`), and `global.c:1203-1227` (`retry_global_alloc`): on
    // 32-bit MIPS, a `DI` `mulsidi3` pseudo on `HI` (`64`) with competing `MD`
    // reload demand stays local-pinned (`reg_allocno == -1`) only when
    // `InvertReload` folded an actual stack spill for it (`spill_slots`);
    // otherwise `reload` relocated it to a GPR via `retry_global_alloc`, so it
    // must enter `global_alloc` as a true global allocno (`reg_allocno >= 0`)
    // before `ReconcileGlobalAllocPriorities`.
    const bool is_retry_relocated_32bit_di_md =
        !mips_cfg.gp_64bit && hard_reg == kHiRegnum && mode_it != pseudo_modes.end() &&
        mode_it->second.mode == RtlMachineMode::kDi && all_di_mult_pseudos.contains(regno) &&
        has_competing_md_reload_demand && base_greg_cfg.sideband.frame_size_bytes == 0 &&
        !reload_spilled_pseudos.contains(regno);
    const bool is_local_eligible_32bit_di_md =
        !mips_cfg.gp_64bit && hard_reg == kHiRegnum && mode_it != pseudo_modes.end() &&
        mode_it->second.mode == RtlMachineMode::kDi && !is_retry_relocated_32bit_di_md;
    if (regno < kFirstPseudoRegister || hard_reg < 0 || hard_reg == kFramePointerRegnum ||
        (hard_reg >= kHiRegnum && !is_local_eligible_32bit_di_md)) {
      is_global_alloc_pseudo = true;
    } else if (live_at_any_block_start.contains(regno)) {
      is_global_alloc_pseudo = true;
    } else if (auto death_it = dst_out->sideband.reg_n_deaths.find(regno);
               death_it == dst_out->sideband.reg_n_deaths.end() || death_it->second != 1) {
      is_global_alloc_pseudo = true;
    } else {
      auto sum_it = pseudo_summaries.find(regno);
      if (sum_it == pseudo_summaries.end() || sum_it->second.blocks_referenced.size() != 1 ||
          !sum_it->second.has_set_in_block || sum_it->second.used_before_set ||
          sum_it->second.alive_after_redef || sum_it->second.note_deaths >= 2) {
        is_global_alloc_pseudo = true;
      } else if (!is_local_eligible_32bit_di_md && sum_it->second.def_count_in_block == 1 &&
                 sum_it->second.single_reg_md_class != MipsRegClass::kNoRegs &&
                 !sum_it->second.used_in_mem_address && sum_it->second.total_read_count <= 1) {
        is_global_alloc_pseudo = true;
      }
    }

    if (is_global_alloc_pseudo) {
      global_pseudos_to_erase.push_back(regno);
    }
  }

  for (int regno : global_pseudos_to_erase) {
    dst_out->sideband.reg_renumber.erase(regno);
  }

  // Mirrors `local-alloc.c:478` and `global.c:385-388`: an unallocated
  // single-block, non-call-crossing, single-set output-reloaded `REG_EQUIV
  // (MEM)` pseudo (`SET_SRC != MEM`) must carry `reg_live_length[p] = -1`
  // before `EnforceBlockAllocQuantityAtomicity` so `local-alloc` does not
  // combine `p` (`-1`) into an allocated consumer's quantity and `global_alloc`
  // leaves it unallocated for `reload1.c:550-595`.
  for (const RtlBasicBlock& blk : dst_out->rpo_blocks) {
    for (const std::string& insn_str : blk.instructions) {
      auto pn = ParsePatternAndNotes(insn_str);
      if (!pn.ok() || pn->pattern.op != RtlOp::kSet || pn->pattern.children.size() != 2 ||
          !pn->pattern.children[0].IsPseudoReg() || pn->pattern.children[1].op == RtlOp::kMem) {
        continue;
      }
      const int p = pn->pattern.children[0].RegNo();
      if (base_greg_cfg.sideband.reg_renumber.contains(p) ||
          dst_out->sideband.reg_renumber.contains(p) || live_at_any_block_start.contains(p)) {
        continue;
      }
      const auto sets_it = dst_out->sideband.reg_n_sets.find(p);
      const auto deaths_it = dst_out->sideband.reg_n_deaths.find(p);
      const auto calls_it = dst_out->sideband.reg_n_calls_crossed.find(p);
      if (sets_it == dst_out->sideband.reg_n_sets.end() || sets_it->second != 1 ||
          deaths_it == dst_out->sideband.reg_n_deaths.end() || deaths_it->second != 1 ||
          (calls_it != dst_out->sideband.reg_n_calls_crossed.end() && calls_it->second != 0)) {
        continue;
      }
      const auto sum_it = pseudo_summaries.find(p);
      if (sum_it == pseudo_summaries.end() || sum_it->second.blocks_referenced.size() != 1) {
        continue;
      }
      const bool has_reg_equiv_mem =
          std::any_of(pn->reg_notes.begin(), pn->reg_notes.end(), [](const RtlRegNote& n) {
            return n.kind == RtlMachineMode::kRegEquiv && n.datum.op == RtlOp::kMem;
          });
      if (has_reg_equiv_mem) {
        dst_out->sideband.reg_live_length[p] = -1;
      }
    }
  }

  const ParsedGlobalAllocCfg parsed_cfg =
      ParseCfgForGlobalAllocModel(*dst_out, liveness_cfg, mips_cfg, scratch_hard_regs);

  EnforceBlockAllocQuantityAtomicity(dst_out, liveness_cfg, mips_cfg, live_at_any_block_start,
                                     pseudo_summaries, pseudo_modes, float_pseudo_reg_classes,
                                     /*atomicity_erased_pseudos=*/nullptr);
  if (ErasePreferencePoisoningLocalPseudos(dst_out, liveness_cfg, base_greg_cfg, mips_cfg,
                                           pseudo_summaries, pseudo_modes, float_pseudo_reg_classes,
                                           scratch_hard_regs, &parsed_cfg)) {
    EnforceBlockAllocQuantityAtomicity(dst_out, liveness_cfg, mips_cfg, live_at_any_block_start,
                                       pseudo_summaries, pseudo_modes, float_pseudo_reg_classes,
                                       /*atomicity_erased_pseudos=*/nullptr);
  }

  // `global_alloc()` prior to calling `reload()` (`global.c:353-360, 580`)
  // only reads `regs_ever_live` and never invokes `mark_home_live()`
  // (`reload1.c:483-506, 2426-2436`; `global.c:1224` `retry_global_alloc` runs
  // only from `reload()`). All post-reload `saved_gpr_regnos` /
  // `saved_fpr_regnos` pruning lives atomically in `InvertReload`.

  if (!mips_cfg.gp_64bit &&
      static_cast<int>(all_di_mult_pseudos.size()) + num_hard_non_hi_di_mults >= 2) {
    for (int p : all_di_mult_pseudos) {
      if (base_greg_cfg.sideband.reg_renumber.contains(p) || live_at_any_block_start.contains(p)) {
        continue;
      }
      if (auto d_it = dst_out->sideband.reg_n_deaths.find(p);
          d_it == dst_out->sideband.reg_n_deaths.end() || d_it->second != 1) {
        continue;
      }
      if (auto s_it = dst_out->sideband.reg_n_sets.find(p);
          s_it == dst_out->sideband.reg_n_sets.end() || s_it->second != 1) {
        continue;
      }
      if (auto c_it = dst_out->sideband.reg_n_calls_crossed.find(p);
          c_it != dst_out->sideband.reg_n_calls_crossed.end() && c_it->second != 0) {
        continue;
      }
      auto sum_it = pseudo_summaries.find(p);
      if (sum_it == pseudo_summaries.end()) {
        continue;
      }
      const PseudoLivenessSummary& sum = sum_it->second;
      if (sum.blocks_referenced.size() != 1 || !sum.has_set_in_block ||
          sum.def_count_in_block != 1 || !sum.defined_by_di_mult || sum.used_before_set ||
          sum.alive_after_redef || sum.note_deaths != 1 || sum.death_insn_idx <= sum.def_insn_idx) {
        continue;
      }
      const size_t bb_idx = *sum.blocks_referenced.begin();
      bool md_conflict_in_range = false;
      for (size_t k = sum.def_insn_idx + 1; k < sum.death_insn_idx; ++k) {
        if (block_insn_clobbers_md[bb_idx][k]) {
          md_conflict_in_range = true;
          break;
        }
      }
      if (md_conflict_in_range) {
        continue;
      }
      bool other_mult_needs_md_reload = (num_hard_non_hi_di_mults > 0);
      for (int q : all_di_mult_pseudos) {
        if (q == p) {
          continue;
        }
        auto q_it = base_greg_cfg.sideband.reg_renumber.find(q);
        if (q_it == base_greg_cfg.sideband.reg_renumber.end() || q_it->second != kHiRegnum) {
          other_mult_needs_md_reload = true;
          break;
        }
      }
      if (other_mult_needs_md_reload) {
        dst_out->sideband.reg_renumber[p] = kHiRegnum;
      }
    }
  }

  const RtlControlFlowGraph clean_pre_reconcile_cfg = *dst_out;

  const std::array<bool, 2> class_exhausted = ComputeReloadClassExhaustion(
      *dst_out, orig_reg_n_refs, base_greg_cfg, mips_cfg, pseudo_modes, scratch_hard_regs);
  const std::array<bool, 2> reload_spill_demand =
      ComputeReloadSpillDemand(parsed_cfg, base_greg_cfg, pseudo_summaries, pseudo_modes);
  const std::array<bool, 2> strict_reload_order = {
      class_exhausted[0] && reload_spill_demand[0],
      class_exhausted[1] && reload_spill_demand[1],
  };
  ReconcileLocalBlockAllocPriorities(dst_out, liveness_cfg, mips_cfg, live_at_any_block_start,
                                     pseudo_summaries, pseudo_modes, float_pseudo_reg_classes,
                                     class_exhausted, strict_reload_order);
  ReconcileGlobalAllocPriorities(dst_out, liveness_cfg, base_greg_cfg, mips_cfg,
                                 live_at_any_block_start, pseudo_summaries, pseudo_modes,
                                 float_pseudo_reg_classes, scratch_hard_regs, &parsed_cfg);
  ReconstructLocalAllocEvictions(dst_out, liveness_cfg, base_greg_cfg, mips_cfg,
                                 live_at_any_block_start, pseudo_summaries, pseudo_modes,
                                 float_pseudo_reg_classes, scratch_hard_regs, &parsed_cfg);
  ReconcileGlobalAllocPriorities(dst_out, liveness_cfg, base_greg_cfg, mips_cfg,
                                 live_at_any_block_start, pseudo_summaries, pseudo_modes,
                                 float_pseudo_reg_classes, scratch_hard_regs, &parsed_cfg);
  SuppressSpuriousSingleSetRegEquivAllocnos(
      dst_out, liveness_cfg, base_greg_cfg, mips_cfg, live_at_any_block_start, pseudo_summaries,
      pseudo_modes, float_pseudo_reg_classes, scratch_hard_regs, &parsed_cfg);
  RefineLocalVsGlobalPartition(clean_pre_reconcile_cfg, liveness_cfg, base_greg_cfg, mips_cfg,
                               live_at_any_block_start, pseudo_summaries, pseudo_modes,
                               float_pseudo_reg_classes, scratch_hard_regs, class_exhausted,
                               strict_reload_order, dst_out, &parsed_cfg);

  PinSingleMdPseudosOverlappingGprDiMult(liveness_cfg, base_greg_cfg, mips_cfg, all_di_mult_pseudos,
                                         pseudo_summaries, pseudo_modes, float_pseudo_reg_classes,
                                         scratch_hard_regs, dst_out, &parsed_cfg);
  PromoteMinUseScratchBankLocalsForRetryGlobalAlloc(
      liveness_cfg, base_greg_cfg, mips_cfg, pseudo_summaries, pseudo_modes,
      float_pseudo_reg_classes, scratch_hard_regs, class_exhausted, dst_out, &parsed_cfg);

  PreserveReloadHardRegUseOrderAcrossPhases(dst_out, liveness_cfg, orig_reg_n_refs, base_greg_cfg,
                                            mips_cfg, live_at_any_block_start, pseudo_summaries,
                                            pseudo_modes, float_pseudo_reg_classes,
                                            scratch_hard_regs, class_exhausted, &parsed_cfg);
}

}  // namespace

absl::StatusOr<RtlControlFlowGraph> InvertGlobalAlloc(const RtlControlFlowGraph& greg_cfg,
                                                      const CompilationProfile& profile) {
  int max_seen_regno = kFirstPseudoRegister;
  if (absl::Status st = ValidateInvertGlobalAllocInput(greg_cfg, &max_seen_regno); !st.ok()) {
    return st;
  }

  const ParsedCompilerFlags flags = ParseProfileFlags(profile);
  const MipsTargetConfig mips_cfg = ExtractMipsTargetConfig(flags);

  if (flags.opt_level == 0) {
    return InvertStupidGlobalAlloc(greg_cfg, profile, mips_cfg, max_seen_regno);
  }

  RtlControlFlowGraph out;
  RunOptimizingGlobalAllocInverseOnce(greg_cfg, profile, mips_cfg, max_seen_regno, &out);
  return out;
}

absl::StatusOr<RtlControlFlowGraph> InvertGlobalAlloc(const RtlControlFlowGraph& greg_cfg) {
  return InvertGlobalAlloc(greg_cfg, {.optimize_level = 2, .c_flags = {"-O2"}});
}

}  // namespace rom_nom_nom::lifter
