#include "lifter/invert_global_alloc.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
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
                                       int* valid_hi, bool upward_only_refs = false) {
  if (orig_len <= 0) {
    return false;
  }
  const int eff_size = std::max(1, size);
  const bool orig_cs_prof =
      preserve_cs_prof && calls_crossed > 0 && (4 * calls_crossed < orig_refs);
  int lo = (lock_refs || upward_only_refs) ? std::max(1, orig_refs) : 1;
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

// Mirrors `local-alloc.c:1019-1022, 1049-1064` (`update_equiv_regs`): only
// single-set pseudos (`reg_n_sets[regno] == 1`) with a `REG_EQUIV` note have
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
    const int regno = pn.pattern.children[0].RegNo();
    const auto sit = cfg.sideband.reg_n_sets.find(regno);
    if (sit == cfg.sideband.reg_n_sets.end() || sit->second != 1) {
      return;
    }
    const bool has_equiv =
        std::any_of(pn.reg_notes.begin(), pn.reg_notes.end(),
                    [](const RtlRegNote& n) { return n.kind == RtlMachineMode::kRegEquiv; });
    if (has_equiv) {
      out.insert(regno);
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

const std::vector<RtlPatternAndNotes>* PreParsedOutBlock(const ParsedGlobalAllocCfg* parsed_cache,
                                                         size_t b) {
  if (parsed_cache == nullptr || b >= parsed_cache->blocks.size()) {
    return nullptr;
  }
  const ParsedGlobalAllocCfg::BlockInsns& blk = parsed_cache->blocks[b];
  if (blk.out_insns.size() != blk.out_valid.size() ||
      std::any_of(blk.out_valid.begin(), blk.out_valid.end(), [](bool v) { return !v; })) {
    return nullptr;
  }
  return &blk.out_insns;
}

template <typename Fn>
void ForEachParsedInsn(const RtlControlFlowGraph& cfg, const ParsedGlobalAllocCfg* parsed_cache,
                       bool use_live_insns, Fn&& fn) {
  if (parsed_cache != nullptr) {
    for (const ParsedGlobalAllocCfg::BlockInsns& blk : parsed_cache->blocks) {
      const auto& insns = use_live_insns ? blk.live_insns : blk.out_insns;
      const auto& valid = use_live_insns ? blk.live_valid : blk.out_valid;
      for (size_t i = 0; i < insns.size(); ++i) {
        if (valid[i]) {
          fn(insns[i]);
        }
      }
    }
    return;
  }
  for (const RtlBasicBlock& blk : cfg.rpo_blocks) {
    for (const std::string& insn_str : blk.instructions) {
      auto pn = ParsePatternAndNotes(insn_str);
      if (pn.ok()) {
        fn(*pn);
      }
    }
  }
}

bool FindBestRefsAndLengthInPriorityRange(int orig_refs, int orig_len, int size, int calls_crossed,
                                          bool caller_saves, double min_density, double max_density,
                                          int min_pri, int max_pri, int* out_refs, int* out_len,
                                          bool lock_refs = false, bool lock_len = false,
                                          bool require_even_len = false,
                                          bool upward_only_refs = false) {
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
                                           min_density, max_density, lock_refs, &lo, &hi,
                                           upward_only_refs)) {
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

  const int r_min = (lock_refs || upward_only_refs) ? std::max(1, orig_refs) : 1;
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
                               bool lock_len = false, bool require_even_len = false,
                               bool upward_only_refs = false) {
  const auto len_parity_ok = [&](int len) {
    return !require_even_len || (len >= 2 && (len % 2) == 0);
  };
  if (lock_len && orig_len > 0 && len_parity_ok(orig_len)) {
    int lo = 0;
    int hi = 0;
    if (!ComputeValidLockedLengthRefBounds(orig_refs, orig_len, size, calls_crossed, caller_saves,
                                           min_density, max_density, lock_refs, &lo, &hi,
                                           upward_only_refs)) {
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
  const int r_min = (lock_refs || upward_only_refs) ? std::max(1, orig_refs) : 1;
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

// Mirrors `local-alloc.c:470-478`: a pseudo may hold a pre-`global_alloc`
// local hard-register assignment (and participate as an evicted local resident
// in `global.c:1141-1150`) only when live solely within one basic block
// (`reg_basic_block[i] >= 0`), dying once (`reg_n_deaths[i] == 1`), and not a
// likely-spilled single-register preferred class with an alternate class.
bool IsEligibleLocalAllocResident(
    int regno, const absl::flat_hash_map<int, int>& reg_n_deaths,
    const absl::btree_set<int>& live_at_any_block_start,
    const absl::btree_map<int, PseudoLivenessSummary>& pseudo_summaries,
    const GlobalAllocModel* model = nullptr, int allocno = -1) {
  if (regno < kFirstPseudoRegister || live_at_any_block_start.contains(regno)) {
    return false;
  }
  if (model != nullptr && allocno >= 0 && model->alt_class[allocno] != MipsRegClass::kNoRegs &&
      IsMipsRegClassLikelySpilled(model->pref_class[allocno])) {
    return false;
  }
  const auto dit = reg_n_deaths.find(regno);
  if (dit == reg_n_deaths.end() || dit->second != 1) {
    return false;
  }
  const auto sit = pseudo_summaries.find(regno);
  return sit != pseudo_summaries.end() && sit->second.blocks_referenced.size() == 1 &&
         sit->second.has_set_in_block && !sit->second.used_before_set &&
         !sit->second.alive_after_redef && sit->second.note_deaths < 2;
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
    if (IsEligibleLocalAllocResident(m->allocno_reg[a], out->sideband.reg_n_deaths,
                                     live_at_any_block_start, pseudo_summaries, m, a)) {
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
    HardRegSet excl = orig_cs_prof
                          ? m->call_fixed_regs
                          : (m->allocno_calls_crossed[a] == 0 ? m->fixed_regs : m->call_used_regs);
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

// Computes an exact order-invariant lower bound `(min_primary, min_secondary)`
// on `SimulateGlobalAlloc(m, order, ...)` across ALL allocno orderings
// (`global.c:385-388, 904-1195`).
// - `allow_ref_changes`: when true, conservatively ignores `allocno_n_refs`
//   density / `CALLER_SAVE_PROFITABLE` thresholds (`ReconcileGlobalAllocPriorities`
//   can still bump `reg_n_refs`).
// - `allow_partition_changes`: when true, also ignores local-resident-occupied
//   hard regs and Pass-0 pigeonhole slot bounds so the lower bound remains
//   invariant under pseudo-ID alpha-renaming and local/global re-partitioning.
// Partition-invariant over-approximation of `global.c:1535` (`set_preference`)
// + `global.c:781-824` (`expand_preferences`) connected components derived from
// `CompiledGlobalAllocTape`. Used when `allow_partition_changes == true` so
// lower-register dominance and Pass-0 pigeonhole pruning remain sound across
// every local/global re-partitioning and `ReconstructLocalAllocEvictions`
// placement while still fast-rejecting genuinely impossible multi-block targets.
struct PartitionInvariantPrefSummary {
  struct ExtraEvictedBlocker {
    int words = 0;
    HardRegSet legal_span;
  };
  bool valid = false;
  std::vector<int> dsu_parent;
  std::vector<HardRegSet> comp_explicit_hard_prefs;
  std::vector<HardRegSet> comp_single_block_alloc_prefs;
  std::vector<std::vector<int>> comp_spilled_single_blocks;
  std::vector<uint8_t> comp_has_nonzero_offset;
  std::vector<uint8_t> comp_has_evicted_local;
  HardRegSet inv_regs_used_so_far;
  std::vector<ExtraEvictedBlocker> extra_evicted_blockers;
  HardRegSet extra_evicted_warm_hrs;
  bool has_mismatched_local = false;

  int Find(int x) const {
    while (x >= 0 && x < static_cast<int>(dsu_parent.size()) && dsu_parent[x] != x) {
      x = dsu_parent[x];
    }
    return x;
  }
};

PartitionInvariantPrefSummary BuildPartitionInvariantPrefSummary(
    const GlobalAllocModel& m, const ParsedGlobalAllocCfg* parsed_cfg) {
  PartitionInvariantPrefSummary sum;
  if (parsed_cfg == nullptr || !parsed_cfg->compiled_tape.valid || m.max_regno <= 0) {
    return sum;
  }
  const CompiledGlobalAllocTape& tape = parsed_cfg->compiled_tape;
  const int n = m.max_regno;
  sum.dsu_parent.resize(n);
  for (int i = 0; i < n; ++i) {
    sum.dsu_parent[i] = i;
  }
  auto find_mut = [&](int x) {
    int r = x;
    while (sum.dsu_parent[r] != r) {
      r = sum.dsu_parent[r];
    }
    while (sum.dsu_parent[x] != r) {
      int nxt = sum.dsu_parent[x];
      sum.dsu_parent[x] = r;
      x = nxt;
    }
    return r;
  };
  auto unite = [&](int a, int b) {
    if (a < kFirstPseudoRegister || b < kFirstPseudoRegister || a >= n || b >= n) {
      return;
    }
    const int ra = find_mut(a);
    const int rb = find_mut(b);
    if (ra != rb) {
      sum.dsu_parent[std::max(ra, rb)] = std::min(ra, rb);
    }
  };

  for (const CompiledGlobalAllocTape::BlockTape& bt : tape.blocks) {
    for (const CompiledGlobalAllocTape::StoreEvent& ev : bt.stores) {
      if (ev.regno >= kFirstPseudoRegister && ev.pref_src_regno >= kFirstPseudoRegister) {
        unite(ev.regno, ev.pref_src_regno);
      }
    }
    for (const CompiledGlobalAllocTape::ExpandPrefPair& ep : bt.expand_pref_pairs) {
      unite(ep.dst_regno, ep.dead_regno);
    }
  }
  for (int i = 0; i < n; ++i) {
    sum.dsu_parent[i] = find_mut(i);
  }

  sum.comp_explicit_hard_prefs.resize(n);
  sum.comp_single_block_alloc_prefs.resize(n);
  sum.comp_spilled_single_blocks.resize(n);
  sum.comp_has_nonzero_offset.assign(n, 0);
  sum.comp_has_evicted_local.assign(n, 0);

  auto set_span = [&](HardRegSet* dst, int base_hr, uint16_t mode_idx) {
    if (base_hr < 0 || base_hr >= kFirstPseudoRegister || mode_idx >= tape.mode_table.size()) {
      return;
    }
    const int nw = std::max<int>(1, tape.mode_table[mode_idx].nregs_by_hr[base_hr]);
    for (int r = base_hr; r < base_hr + nw && r < kFirstPseudoRegister; ++r) {
      dst->SetBit(r);
    }
  };
  for (const CompiledGlobalAllocTape::BlockTape& bt : tape.blocks) {
    for (const CompiledGlobalAllocTape::StoreEvent& ev : bt.stores) {
      if (ev.pref_src_regno < 0) {
        continue;
      }
      if (ev.regno >= kFirstPseudoRegister && ev.regno < n &&
          ev.pref_src_regno >= kFirstPseudoRegister && ev.pref_src_regno < n) {
        if (ev.pref_offset != 0) {
          sum.comp_has_nonzero_offset[sum.dsu_parent[ev.regno]] = 1;
        }
      } else if (ev.regno >= 0 && ev.regno < kFirstPseudoRegister &&
                 ev.pref_src_regno >= kFirstPseudoRegister && ev.pref_src_regno < n) {
        set_span(&sum.comp_explicit_hard_prefs[sum.dsu_parent[ev.pref_src_regno]],
                 ev.regno - ev.pref_offset, ev.mode_idx);
      } else if (ev.pref_src_regno >= 0 && ev.pref_src_regno < kFirstPseudoRegister &&
                 ev.regno >= kFirstPseudoRegister && ev.regno < n) {
        set_span(&sum.comp_explicit_hard_prefs[sum.dsu_parent[ev.regno]],
                 ev.pref_src_regno + ev.pref_offset, ev.pref_src_mode_idx);
      }
    }
  }

  auto add_extra_evicted_blocker = [&](int regno) {
    const RegModeInfo& pmode = m.pseudo_modes[regno];
    const int words = std::max(1, (ModeByteSize(pmode) + 3) / 4);
    HardRegSet cls = RegClassContents(MipsRegClass::kGrRegs);
    if (IsFloatOrComplexFloatMode(pmode)) {
      cls.Ior(RegClassContents(MipsRegClass::kFpRegs));
    }
    HardRegSet forbid = m.fixed_regs;
    forbid.Ior(m.no_global_alloc_regs);
    HardRegSet avail;
    avail.lo = cls.lo & (~forbid.lo);
    avail.hi = cls.hi & (~forbid.hi);
    HardRegSet span;
    for (int r = 0; r < kFirstPseudoRegister; ++r) {
      if (!avail.TestBit(r) || !HardRegnoModeOk(r, pmode, m.mips_cfg)) {
        continue;
      }
      const int rw = HardRegnoNregs(r, pmode, m.mips_cfg);
      if (r + rw > kFirstPseudoRegister) {
        continue;
      }
      bool ok = true;
      for (int j = 1; j < rw; ++j) {
        if (!avail.TestBit(r + j)) {
          ok = false;
          break;
        }
      }
      if (ok) {
        for (int j = 0; j < rw; ++j) {
          span.SetBit(r + j);
        }
      }
    }
    sum.extra_evicted_warm_hrs.Ior(span);
    sum.extra_evicted_blockers.push_back({.words = words, .legal_span = span});
  };

  for (int a = 0; a < m.max_allocno; ++a) {
    if (static_cast<size_t>(a) >= m.allocno_single_block.size() || m.allocno_single_block[a] < 0) {
      continue;
    }
    const int p = m.allocno_reg[a];
    if (p < kFirstPseudoRegister || p >= n) {
      continue;
    }
    const int root = sum.dsu_parent[p];
    if (m.target_hr[a] >= 0 && m.target_hr[a] < kFirstPseudoRegister) {
      const int hr = m.target_hr[a];
      const int nw = HardRegnoNregs(hr, m.pseudo_modes[p], m.mips_cfg);
      for (int r = hr; r < hr + nw && r < kFirstPseudoRegister; ++r) {
        sum.comp_single_block_alloc_prefs[root].SetBit(r);
      }
    } else if (m.allocno_live_length[a] >= 0) {
      sum.comp_spilled_single_blocks[root].push_back(a);
    } else {
      sum.comp_has_evicted_local[root] = 1;
      add_extra_evicted_blocker(p);
    }
  }
  for (int sp : m.suppressed_negative_live_pseudos) {
    if (sp < kFirstPseudoRegister || sp >= n) {
      continue;
    }
    // Only `TryJointMultiRegLocalEviction` -> `AssignJointEvictionLocals`
    // resurrects `reg_live_length == -1` unallocated pseudos, and only when
    // `PseudoRegnoSize == 1` and `target_reg_renumber[sp] < 0`.
    if ((m.has_target_greg && m.target_reg_renumber[sp] >= 0) ||
        PseudoRegnoSize(m.pseudo_modes[sp], m.mips_cfg) != 1) {
      continue;
    }
    const int root = sum.dsu_parent[sp];
    sum.comp_has_evicted_local[root] = 1;
    add_extra_evicted_blocker(sp);
  }
  for (int k : m.local_renumbered_pseudos) {
    if (k < kFirstPseudoRegister || k >= n) {
      continue;
    }
    const int root = sum.dsu_parent[k];
    const int loc_hr = m.local_reg_renumber[k];
    if (loc_hr >= 0 && loc_hr < kFirstPseudoRegister) {
      const int nw = HardRegnoNregs(loc_hr, m.pseudo_modes[k], m.mips_cfg);
      for (int r = loc_hr; r < loc_hr + nw && r < kFirstPseudoRegister; ++r) {
        sum.comp_single_block_alloc_prefs[root].SetBit(r);
      }
    }
    if (m.has_target_greg) {
      const int exp_hr = m.target_reg_renumber[k];
      if (exp_hr >= 0 && exp_hr != loc_hr) {
        sum.has_mismatched_local = true;
      }
      if (exp_hr >= 0 && exp_hr < kFirstPseudoRegister) {
        const int nw = HardRegnoNregs(exp_hr, m.pseudo_modes[k], m.mips_cfg);
        for (int r = exp_hr; r < exp_hr + nw && r < kFirstPseudoRegister; ++r) {
          sum.comp_single_block_alloc_prefs[root].SetBit(r);
        }
      } else if (exp_hr < 0) {
        sum.comp_has_evicted_local[root] = 1;
        add_extra_evicted_blocker(k);
      }
    }
  }

  // `bad_spill_regs = fixed_regs | {$argp, $fp} | regs_ever_live`
  // (`global_alloc_model.cc:498-501`). Clear `$fp` when `$fp` is allocatable
  // (`!no_global_alloc_regs.TestBit($fp)`) so every allocatable bit in `inv_regs_used_so_far` is
  // guaranteed in `call_used_regs | regs_ever_live` regardless of which local pseudos are promoted
  // or demoted.
  sum.inv_regs_used_so_far = m.call_used_regs;
  HardRegSet explicit_live = m.bad_spill_regs;
  if (!m.no_global_alloc_regs.TestBit(kFramePointerRegnum)) {
    explicit_live.ClearBit(kFramePointerRegnum);
  }
  sum.inv_regs_used_so_far.Ior(explicit_live);
  sum.valid = true;
  return sum;
}

// Exact zero-mismatch lower-register dominance check (`global.c:951-1071`,
// `find_reg` ascending scan `0 .. FIRST_PSEUDO_REGISTER - 1`): checks whether
// any allocno `a` with `target_hr[a] >= 0` is provably blocked from receiving
// `target_hr[a]` in every `primary_mismatches == 0` run because an eligible
// register `r` (either any `pref_class` register when `target_hr[a]` requires
// `alt_class` or `accept_call_clobbered`, or a strictly lower register
// `r < target_hr[a]`) is guaranteed free when `find_reg(a)` executes, even if
// conflicting/non-conflicting spilled allocnos (`target_hr[b] < 0`) absorb
// legal hard registers (causing `secondary_mismatches`) or warm
// `regs_used_so_far` before `a`. When `allow_partition_changes == true`,
// restricts to multi-block allocnos (`allocno_single_block[a] < 0`) and uses
// `pref_sum` to over-approximate every `set_preference` / `expand_preferences` /
// `regs_used_so_far` change achievable via local/global re-partitioning or
// `ReconstructLocalAllocEvictions`.
bool HasZeroMismatchLowerRegDominance(
    const GlobalAllocModel& m, const std::vector<HardRegSet>& target_spans,
    bool will_run_reload_spills, int max_possible_gr_spill_need, bool allow_ref_changes,
    bool allow_partition_changes, const PartitionInvariantPrefSummary* pref_sum,
    absl::btree_set<int>* blamed_pseudos_out,
    const absl::btree_set<int>* sched1_stale_call_allocnos = nullptr,
    GlobalAllocMismatchSite* dominated_site_out = nullptr) {
  if (m.max_allocno == 0 || !m.pruned_prefs_ready ||
      static_cast<int>(m.allocno_pref_base_used.size()) < m.max_allocno ||
      static_cast<int>(m.sym_conflict_neighbors.size()) < m.max_allocno) {
    return false;
  }
  if (allow_partition_changes && (pref_sum == nullptr || !pref_sum->valid)) {
    return false;
  }

  std::array<int, kFirstPseudoRegister> target_owner_count{};
  std::vector<HardRegSet> spilled_legal_spans(m.max_allocno);
  std::vector<int> spilled_max_words(m.max_allocno, 0);
  HardRegSet any_spilled_warm_hrs;
  for (int a = 0; a < m.max_allocno; ++a) {
    if (m.target_hr[a] >= 0) {
      const int hr = m.target_hr[a];
      const int nw = HardRegnoNregs(hr, m.pseudo_modes[m.allocno_reg[a]], m.mips_cfg);
      for (int j = hr; j < hr + nw && j < kFirstPseudoRegister; ++j) {
        ++target_owner_count[j];
      }
      continue;
    }
    if (m.allocno_live_length[a] < 0) {
      continue;
    }
    // Conservatively compute every hard-reg word a spilled allocno `a`
    // (`target_hr[a] < 0`) could legally acquire in `find_reg(a)`
    // (`global.c:904-1120`), which increments `secondary_mismatches` rather
    // than `primary_mismatches` and may block lower registers for conflicting
    // allocnos or warm `regs_used_so_far` in Pass 0.
    HardRegSet cls_b = RegClassContents(m.pref_class[a]);
    if (m.alt_class[a] != MipsRegClass::kNoRegs) {
      cls_b.Ior(RegClassContents(m.alt_class[a]));
    }
    // Mirrors `global.c:1078-1095` (`find_reg` `CALLER_SAVE_PROFITABLE`) and
    // `needs_cs_prof_guard` in `ReconcileGlobalAllocPriorities`: ref
    // reconciliation preserves `CALLER_SAVE_PROFITABLE` parity on spilled
    // allocnos (`target_hr[a] < 0`), so a non-profitable spilled call-crossing
    // allocno cannot become caller-saved to absorb a lower register.
    const bool b_caller_save_ok = m.mips_cfg.caller_saves && m.allocno_calls_crossed[a] != 0 &&
                                  (4 * m.allocno_calls_crossed[a] < m.allocno_n_refs[a]);
    HardRegSet forbid_b = (m.allocno_calls_crossed[a] == 0)
                              ? m.fixed_regs
                              : (b_caller_save_ok ? m.call_fixed_regs : m.call_used_regs);
    forbid_b.Ior(m.no_global_alloc_regs);
    HardRegSet avail_b;
    avail_b.lo = cls_b.lo & (~forbid_b.lo);
    avail_b.hi = cls_b.hi & (~forbid_b.hi);
    const bool b_u1 = m.allocno_uniform_nregs_1[a] != 0;
    const RegModeInfo& b_mode = m.pseudo_modes[m.allocno_reg[a]];
    const HardRegSet& b_mok = m.allocno_mode_ok[a];
    int max_rw = 0;
    for (int r = 0; r < kFirstPseudoRegister; ++r) {
      if (!avail_b.TestBit(r) || !b_mok.TestBit(r)) {
        continue;
      }
      const int rw = b_u1 ? 1 : HardRegnoNregs(r, b_mode, m.mips_cfg);
      if (r + rw > kFirstPseudoRegister) {
        continue;
      }
      bool ok = true;
      for (int j = 1; j < rw; ++j) {
        if (!avail_b.TestBit(r + j)) {
          ok = false;
          break;
        }
      }
      if (ok) {
        max_rw = std::max(max_rw, rw);
        for (int j = 0; j < rw; ++j) {
          spilled_legal_spans[a].SetBit(r + j);
        }
      }
    }
    spilled_max_words[a] = max_rw;
    any_spilled_warm_hrs.Ior(spilled_legal_spans[a]);
  }

  // Counts disjoint eligible spans in `avail` (within `[0, upper_lim)`) and
  // proves by pigeonhole that at least one span stays free even if every
  // conflicting spilled allocno `b` (`target_hr[b] < 0`) (plus any extra
  // partition-change evicted-local or spilled-preference blockers) occupies a
  // worst-case legal span overlapping `slot_union`.
  auto exceeds_spilled_blockers =
      [&](int a, int num_disjoint_slots, const HardRegSet& slot_union,
          const absl::btree_set<int>* extra_spilled_pref_allocnos) -> bool {
    if (num_disjoint_slots <= 0) {
      return false;
    }
    int max_spilled_hits = 0;
    if (allow_partition_changes) {
      for (const PartitionInvariantPrefSummary::ExtraEvictedBlocker& eb :
           pref_sum->extra_evicted_blockers) {
        if (((eb.legal_span.lo & slot_union.lo) | (eb.legal_span.hi & slot_union.hi)) != 0) {
          max_spilled_hits += eb.words;
          if (max_spilled_hits >= num_disjoint_slots) {
            return false;
          }
        }
      }
    }
    for (int b : m.sym_conflict_neighbors[a]) {
      if (m.target_hr[b] >= 0 || spilled_max_words[b] <= 0) {
        continue;
      }
      if (((spilled_legal_spans[b].lo & slot_union.lo) |
           (spilled_legal_spans[b].hi & slot_union.hi)) != 0) {
        max_spilled_hits += spilled_max_words[b];
        if (max_spilled_hits >= num_disjoint_slots) {
          return false;
        }
      }
    }
    if (extra_spilled_pref_allocnos != nullptr) {
      for (int s : *extra_spilled_pref_allocnos) {
        if (s < 0 || s >= m.max_allocno || spilled_max_words[s] <= 0 || m.ConflictP(a, s) ||
            m.ConflictP(s, a)) {
          continue;
        }
        if (((spilled_legal_spans[s].lo & slot_union.lo) |
             (spilled_legal_spans[s].hi & slot_union.hi)) != 0) {
          max_spilled_hits += spilled_max_words[s];
          if (max_spilled_hits >= num_disjoint_slots) {
            return false;
          }
        }
      }
    }
    return num_disjoint_slots > max_spilled_hits;
  };

  auto has_unblockable_fit = [&](int a, const HardRegSet& avail, const HardRegSet& mok,
                                 const RegModeInfo& mode, bool uniform_1, int upper_lim,
                                 const absl::btree_set<int>* extra_spilled_pref_allocnos,
                                 HardRegSet* block_span_out) -> bool {
    int num_slots = 0;
    HardRegSet slot_union;
    for (int r = 0; r < upper_lim;) {
      if (avail.TestBit(r) && mok.TestBit(r)) {
        const int rw = uniform_1 ? 1 : HardRegnoNregs(r, mode, m.mips_cfg);
        bool ok = (r + rw <= kFirstPseudoRegister);
        for (int j = 1; j < rw && ok; ++j) {
          if (!avail.TestBit(r + j)) {
            ok = false;
          }
        }
        if (ok) {
          ++num_slots;
          for (int j = 0; j < rw; ++j) {
            slot_union.SetBit(r + j);
          }
          r += rw;
          continue;
        }
      }
      ++r;
    }
    if (exceeds_spilled_blockers(a, num_slots, slot_union, extra_spilled_pref_allocnos)) {
      *block_span_out = slot_union;
      return true;
    }
    return false;
  };

  auto span_fits = [](int hr, int nw, const HardRegSet& cls_regs) {
    for (int j = hr; j < hr + nw; ++j) {
      if (j >= kFirstPseudoRegister || !cls_regs.TestBit(j)) {
        return false;
      }
    }
    return true;
  };

  for (int a = 0; a < m.max_allocno; ++a) {
    const int hr = m.target_hr[a];
    if (hr < 0 || hr >= kFirstPseudoRegister || m.allocno_live_length[a] < 0) {
      continue;
    }
    if (allow_partition_changes && (static_cast<size_t>(a) >= m.allocno_single_block.size() ||
                                    m.allocno_single_block[a] >= 0)) {
      continue;
    }
    const bool md_reload_may_spill_target =
        will_run_reload_spills && ((hr >= kHiRegnum && hr <= kHiloRegnum) ||
                                   (hr < kFirstFprRegnum && max_possible_gr_spill_need > 0));
    if (md_reload_may_spill_target || (m.has_any_md_activity && hr >= kHiRegnum)) {
      continue;
    }
    const int p = m.allocno_reg[a];
    const bool pref_has_hr = m.pruned_hard_reg_preferences[a].TestBit(hr) ||
                             m.pruned_hard_reg_copy_preferences[a].TestBit(hr);
    bool may_prefer_hr = pref_has_hr;
    if (allow_partition_changes && !may_prefer_hr) {
      const int root = pref_sum->Find(p);
      if (pref_sum->comp_has_nonzero_offset[root] != 0 ||
          pref_sum->comp_has_evicted_local[root] != 0 ||
          pref_sum->comp_explicit_hard_prefs[root].TestBit(hr) ||
          pref_sum->comp_single_block_alloc_prefs[root].TestBit(hr)) {
        may_prefer_hr = true;
      } else {
        for (int s : pref_sum->comp_spilled_single_blocks[root]) {
          if (s >= 0 && s < m.max_allocno && spilled_legal_spans[s].TestBit(hr)) {
            may_prefer_hr = true;
            break;
          }
        }
      }
    }

    const RegModeInfo& mode = m.pseudo_modes[p];
    const int nw = HardRegnoNregs(hr, mode, m.mips_cfg);
    HardRegSet conflicting_target_hrs = m.base_hard_reg_conflicts[a];
    for (int b : m.sym_conflict_neighbors[a]) {
      if (m.target_hr[b] >= 0) {
        conflicting_target_hrs.Ior(target_spans[b]);
      }
    }
    if (allow_partition_changes && m.has_target_greg) {
      for (int k : m.local_renumbered_pseudos) {
        const int loc_hr = m.local_reg_renumber[k];
        const int exp_hr = m.target_reg_renumber[k];
        if (loc_hr >= 0 && loc_hr < kFirstPseudoRegister && exp_hr >= 0 &&
            exp_hr < kFirstPseudoRegister && exp_hr != loc_hr) {
          const int lnw = HardRegnoNregs(loc_hr, m.pseudo_modes[k], m.mips_cfg);
          bool overlaps_base = false;
          for (int j = loc_hr; j < loc_hr + lnw && j < kFirstPseudoRegister; ++j) {
            if (m.base_hard_reg_conflicts[a].TestBit(j) ||
                (j == kFramePointerRegnum &&
                 !m.no_global_alloc_regs.TestBit(kFramePointerRegnum))) {
              overlaps_base = true;
              break;
            }
          }
          if (overlaps_base) {
            const int enw = HardRegnoNregs(exp_hr, m.pseudo_modes[k], m.mips_cfg);
            for (int j = exp_hr; j < exp_hr + enw && j < kFirstPseudoRegister; ++j) {
              conflicting_target_hrs.SetBit(j);
            }
          }
        }
      }
    }

    HardRegSet avail_pass1;
    avail_pass1.lo = (~m.allocno_pref_base_used[a].lo) & (~conflicting_target_hrs.lo);
    avail_pass1.hi = (~m.allocno_pref_base_used[a].hi) & (~conflicting_target_hrs.hi);
    // Mirrors `sched.c:4949-4964`: a multi-block global allocno referencing a
    // block that contains a `CALL_INSN` may carry a stale positive
    // `reg_n_calls_crossed` from pre-`sched1`, forbidding `call_used_regs` in
    // `global.c:927` (`find_reg`) when targeting a callee-saved hard register.
    if (allow_ref_changes && sched1_stale_call_allocnos != nullptr &&
        sched1_stale_call_allocnos->contains(a) && !m.call_used_regs.TestBit(hr)) {
      avail_pass1.AndCompl(m.call_used_regs);
    }

    const bool uniform_1 = m.allocno_uniform_nregs_1[a] != 0;
    const HardRegSet& mok = m.allocno_mode_ok[a];
    const bool fits_pref = span_fits(hr, nw, RegClassContents(m.pref_class[a]));
    const bool needs_alt_or_caller_save =
        !fits_pref || (((m.allocno_pref_base_used[a].lo & target_spans[a].lo) |
                        (m.allocno_pref_base_used[a].hi & target_spans[a].hi)) != 0);

    bool dominated = false;
    HardRegSet block_span;
    if (needs_alt_or_caller_save) {
      dominated = has_unblockable_fit(a, avail_pass1, mok, mode, uniform_1, kFirstPseudoRegister,
                                      /*extra_spilled_pref_allocnos=*/nullptr, &block_span);
    } else {
      auto spilled_can_warm = [&](int j) -> bool {
        if (!any_spilled_warm_hrs.TestBit(j)) {
          return false;
        }
        // Only a size-1 allocno (`global.c:1107`) can evict a conflicting
        // single-block spilled local resident (or share `$fp` cleared by
        // `EliminableRegSet()`); multi-word allocnos (`allocno_size > 1`) can
        // never acquire a register held by a conflicting local resident.
        const bool can_evict_conflicting_local =
            allow_partition_changes &&
            ((m.allocno_size[a] == 1 && nw == 1) ||
             (j == kFramePointerRegnum && !m.no_global_alloc_regs.TestBit(kFramePointerRegnum)));
        for (int b = 0; b < m.max_allocno; ++b) {
          if (m.target_hr[b] < 0 && spilled_max_words[b] > 0 && spilled_legal_spans[b].TestBit(j) &&
              ((can_evict_conflicting_local &&
                static_cast<size_t>(b) < m.allocno_single_block.size() &&
                m.allocno_single_block[b] >= 0) ||
               (!m.ConflictP(a, b) && !m.ConflictP(b, a)))) {
            return true;
          }
        }
        return false;
      };
      bool target_never_in_pass0 = false;
      if (!allow_partition_changes || !pref_sum->has_mismatched_local) {
        for (int j = hr; j < hr + nw && j < kFirstPseudoRegister; ++j) {
          if (!m.base_regs_used_so_far.TestBit(j) && target_owner_count[j] == 1 &&
              !(allow_partition_changes && pref_sum->extra_evicted_warm_hrs.TestBit(j)) &&
              !spilled_can_warm(j)) {
            target_never_in_pass0 = true;
            break;
          }
        }
      }
      HardRegSet all_someone_prefers;
      if (m.any_pruned_full_pref) {
        const int a_sz = m.allocno_size[a];
        const HardRegSet& a_full = m.pruned_hard_reg_full_preferences[a];
        for (int b : m.sym_conflict_neighbors[a]) {
          if (m.allocno_has_pruned_full_pref[b] != 0) {
            HardRegSet other_pref = m.pruned_hard_reg_full_preferences[b];
            if (!allow_partition_changes && m.allocno_size[b] <= a_sz) {
              other_pref.AndCompl(a_full);
            }
            all_someone_prefers.Ior(other_pref);
          }
        }
      }
      bool pass0_uncertain = false;
      absl::btree_set<int> extra_spilled_pref_allocnos;
      if (allow_partition_changes) {
        auto add_conflict_pref_comp = [&](int regno) {
          const int r = pref_sum->Find(regno);
          if (pref_sum->comp_has_nonzero_offset[r] != 0 ||
              pref_sum->comp_has_evicted_local[r] != 0) {
            pass0_uncertain = true;
            return;
          }
          all_someone_prefers.Ior(pref_sum->comp_explicit_hard_prefs[r]);
          all_someone_prefers.Ior(pref_sum->comp_single_block_alloc_prefs[r]);
          for (int s : pref_sum->comp_spilled_single_blocks[r]) {
            extra_spilled_pref_allocnos.insert(s);
          }
        };
        for (int b : m.sym_conflict_neighbors[a]) {
          add_conflict_pref_comp(m.allocno_reg[b]);
          if (pass0_uncertain) break;
        }
        if (!pass0_uncertain) {
          for (int k : m.local_renumbered_pseudos) {
            const int loc_hr = m.local_reg_renumber[k];
            if (loc_hr < 0 || loc_hr >= kFirstPseudoRegister) continue;
            const int lnw = HardRegnoNregs(loc_hr, m.pseudo_modes[k], m.mips_cfg);
            bool overlaps_base = false;
            for (int j = loc_hr; j < loc_hr + lnw && j < kFirstPseudoRegister; ++j) {
              if (m.base_hard_reg_conflicts[a].TestBit(j) ||
                  (j == kFramePointerRegnum &&
                   !m.no_global_alloc_regs.TestBit(kFramePointerRegnum))) {
                overlaps_base = true;
                break;
              }
            }
            if (overlaps_base) {
              add_conflict_pref_comp(k);
              if (pass0_uncertain) break;
            }
          }
        }
      }
      const HardRegSet& pass0_used =
          allow_partition_changes ? pref_sum->inv_regs_used_so_far : m.base_regs_used_so_far;
      const absl::btree_set<int>* extra_pref_ptr =
          allow_partition_changes ? &extra_spilled_pref_allocnos : nullptr;
      HardRegSet avail_pass0;
      avail_pass0.lo = avail_pass1.lo & pass0_used.lo & (~all_someone_prefers.lo);
      avail_pass0.hi = avail_pass1.hi & pass0_used.hi & (~all_someone_prefers.hi);
      if (!may_prefer_hr) {
        if (target_never_in_pass0) {
          dominated = has_unblockable_fit(a, avail_pass1, mok, mode, uniform_1, hr,
                                          /*extra_spilled_pref_allocnos=*/nullptr, &block_span) ||
                      (!pass0_uncertain &&
                       has_unblockable_fit(a, avail_pass0, mok, mode, uniform_1,
                                           kFirstPseudoRegister, extra_pref_ptr, &block_span));
        } else if (!pass0_uncertain) {
          dominated = has_unblockable_fit(a, avail_pass0, mok, mode, uniform_1, hr, extra_pref_ptr,
                                          &block_span);
        }
      } else {
        // Mirrors `global.c:960-1071` (`find_reg`): preference selection masks
        // `hard_reg_{copy_,}preferences[a]` by the winning pass's `used` set.
        if (target_never_in_pass0 && !pass0_uncertain) {
          dominated = has_unblockable_fit(a, avail_pass0, mok, mode, uniform_1,
                                          kFirstPseudoRegister, extra_pref_ptr, &block_span);
        }
        if (!dominated && !allow_partition_changes) {
          const HardRegSet& cp = m.pruned_hard_reg_copy_preferences[a];
          const HardRegSet& pp = m.pruned_hard_reg_preferences[a];
          const bool hr_in_cp = cp.TestBit(hr);
          const HardRegSet& pref_avail = target_never_in_pass0 ? avail_pass1 : avail_pass0;
          auto pref_beats_hr = [&](int r) -> bool {
            if (r == hr) return false;
            if (hr_in_cp) return r < hr && cp.TestBit(r);
            return cp.TestBit(r) || (r < hr && pp.TestBit(r));
          };
          int num_pref_slots = 0;
          HardRegSet pref_slot_union;
          for (int r = 0; r < kFirstPseudoRegister;) {
            if (pref_beats_hr(r) && pref_avail.TestBit(r) && mok.TestBit(r)) {
              const int rw = uniform_1 ? 1 : HardRegnoNregs(r, mode, m.mips_cfg);
              bool ok = (rw == nw && r + rw <= kFirstPseudoRegister);
              for (int off = 0; off < rw && ok; ++off) {
                if (!pref_avail.TestBit(r + off) ||
                    RegNoRegClass(r + off) != RegNoRegClass(hr + off)) {
                  ok = false;
                }
              }
              if (ok) {
                ++num_pref_slots;
                for (int off = 0; off < rw; ++off) {
                  pref_slot_union.SetBit(r + off);
                }
                r += rw;
                continue;
              }
            }
            ++r;
          }
          if (exceeds_spilled_blockers(a, num_pref_slots, pref_slot_union,
                                       /*extra_spilled_pref_allocnos=*/nullptr)) {
            dominated = true;
            block_span = pref_slot_union;
          }
        }
      }
    }

    if (dominated) {
      if (dominated_site_out != nullptr) {
        int dom_hr = -1;
        for (int r = 0; r < kFirstPseudoRegister; ++r) {
          if (block_span.TestBit(r)) {
            dom_hr = r;
            break;
          }
        }
        if (dom_hr >= 0) {
          *dominated_site_out = GlobalAllocMismatchSite{
              .regno = p,
              .target_hr = hr,
              .sim_hr = dom_hr,
              .nregs = std::max(1, m.allocno_size[a]),
          };
        }
      }
      if (blamed_pseudos_out != nullptr) {
        blamed_pseudos_out->insert(p);
        for (int b : m.sym_conflict_neighbors[a]) {
          HardRegSet cb = RegClassContents(m.pref_class[b]);
          if (m.alt_class[b] != MipsRegClass::kNoRegs) {
            cb.Ior(RegClassContents(m.alt_class[b]));
          }
          if (((cb.lo & block_span.lo) | (cb.hi & block_span.hi)) != 0) {
            blamed_pseudos_out->insert(m.allocno_reg[b]);
          }
        }
      }
      return true;
    }
  }
  return false;
}

// Mirrors `sched.c:2251-2257` and `sched.c:4949-4964`: returns true iff `pat`
// is a control-flow, volatile, or annotation barrier that `sched1` cannot
// reorder across ANY `CALL_INSN` (including `CONST_CALL_P`).
bool InsnHasSched1NonMemCallBarrier(const RtlExpr& pat) {
  if (pat.op == RtlOp::kNote || pat.op == RtlOp::kUse || pat.op == RtlOp::kClobber ||
      pat.op == RtlOp::kAsmOperands || pat.op == RtlOp::kUnspecVolatile || IsCallPattern(pat)) {
    return true;
  }
  bool blocked = false;
  pat.Visit([&](const RtlExpr& n) {
    if (blocked) {
      return;
    }
    if (n.op == RtlOp::kPc || n.op == RtlOp::kReturn || n.op == RtlOp::kAsmOperands ||
        n.op == RtlOp::kUnspecVolatile) {
      blocked = true;
    } else if (n.op == RtlOp::kMem && n.flags.volatil) {
      blocked = true;
    }
  });
  return blocked;
}

// Mirrors `sched.c:2251-2257`: returns true iff `pat` accesses non-readonly
// memory (or stores to memory) that `sched1` cannot move across a non-const
// `CALL_INSN`.
bool InsnTouchesNonReadonlyMem(const RtlExpr& pat) {
  bool touches_mem = false;
  pat.Visit([&](const RtlExpr& n) {
    if (touches_mem) {
      return;
    }
    if (n.op == RtlOp::kMem && !n.flags.unchanging) {
      touches_mem = true;
    } else if (n.op == RtlOp::kSet && n.children.size() == 2 && n.children[0].op == RtlOp::kMem) {
      touches_mem = true;
    }
  });
  return touches_mem;
}

// Mirrors `sched.c:2251-2257, 4949-4964`: collects pseudos whose definition
// appears after a same-block `CALL_INSN` (def sunk past call) or whose
// `REG_DEAD` death appears before a same-block `CALL_INSN` (death hoisted
// above call) on an instruction `sched1` could legally reorder across that call.
absl::btree_set<int> CollectSched1StaleCallEligiblePseudos(const ParsedGlobalAllocCfg& parsed_cfg) {
  absl::btree_set<int> eligible;
  auto collect_set_dest_pseudo = [&](const RtlExpr& set_expr) {
    if (!set_expr.IsSet() || set_expr.children.size() != 2) {
      return;
    }
    const RtlExpr* dst = &set_expr.SetDest();
    while (dst->op == RtlOp::kSubreg && !dst->children.empty()) {
      dst = &dst->children[0];
    }
    if (dst->IsPseudoReg()) {
      eligible.insert(dst->RegNo());
    }
  };
  for (const ParsedGlobalAllocCfg::BlockInsns& blk : parsed_cfg.blocks) {
    const size_t n = blk.live_insns.size();
    size_t first_call = n;
    size_t last_call = 0;
    size_t first_const_call = n;
    size_t last_const_call = 0;
    bool has_call = false;
    bool has_const_call = false;
    for (size_t i = 0; i < n; ++i) {
      if (!blk.live_valid[i]) {
        continue;
      }
      const RtlPatternAndNotes& pn = blk.live_insns[i];
      if (pn.has_explicit_call_fusage || IsCallPattern(pn.pattern)) {
        if (!has_call) {
          first_call = i;
          has_call = true;
        }
        last_call = i;
        if (pn.pattern.flags.unchanging) {
          if (!has_const_call) {
            first_const_call = i;
            has_const_call = true;
          }
          last_const_call = i;
        }
      }
    }
    if (!has_call) {
      continue;
    }
    for (size_t i = 0; i < n; ++i) {
      if (!blk.live_valid[i]) {
        continue;
      }
      const RtlPatternAndNotes& pn = blk.live_insns[i];
      if (pn.has_explicit_call_fusage || InsnHasSched1NonMemCallBarrier(pn.pattern)) {
        continue;
      }
      const bool mem_blocked = InsnTouchesNonReadonlyMem(pn.pattern);
      const bool can_cross_earlier_call =
          (i > first_call && !mem_blocked) || (has_const_call && i > first_const_call);
      const bool can_cross_later_call =
          (i < last_call && !mem_blocked) || (has_const_call && i < last_const_call);
      if (can_cross_earlier_call) {
        if (pn.pattern.IsSet()) {
          collect_set_dest_pseudo(pn.pattern);
        } else if (pn.pattern.op == RtlOp::kParallel) {
          for (const RtlExpr& elem : pn.pattern.children) {
            collect_set_dest_pseudo(elem);
          }
        }
      }
      if (can_cross_later_call) {
        for (const RtlRegNote& note : pn.reg_notes) {
          if (note.kind == RtlMachineMode::kRegDead && note.datum.IsPseudoReg()) {
            eligible.insert(note.datum.RegNo());
          }
        }
      }
    }
  }
  return eligible;
}

// Upper bound on `GR_REGS` spill registers demanded in `reload1.c:1169-1225`
// before `spill_hard_reg(64/65/66)` runs, counting `MD_REGS`-eligible
// operands across all non-move read groups.
int ComputeMaxPossibleGrSpillNeed(const GlobalAllocModel& m) {
  int max_possible_gr_spill_need = 0;
  auto cls_has_md = [](MipsRegClass cls) {
    const HardRegSet c = RegClassContents(cls);
    return c.TestBit(kHiRegnum) || c.TestBit(kLoRegnum) || c.TestBit(kHiloRegnum);
  };
  for (const std::vector<int>& grp : m.non_move_read_pseudo_groups) {
    int grp_cands = 0;
    for (int p : grp) {
      if (p < kFirstPseudoRegister || p >= m.max_regno) {
        continue;
      }
      const int loc_hr = m.local_reg_renumber[p];
      if (loc_hr >= kHiRegnum && loc_hr <= kHiloRegnum) {
        ++grp_cands;
        continue;
      }
      const int a = (p < static_cast<int>(m.reg_allocno.size())) ? m.reg_allocno[p] : -1;
      if (a >= 0 && m.allocno_live_length[a] >= 0 &&
          (cls_has_md(m.pref_class[a]) ||
           (m.alt_class[a] != MipsRegClass::kNoRegs && cls_has_md(m.alt_class[a])))) {
        ++grp_cands;
        continue;
      }
    }
    max_possible_gr_spill_need = std::max(max_possible_gr_spill_need, grp_cands);
  }
  return max_possible_gr_spill_need;
}

std::pair<int, int> ComputeUnavoidableGlobalMismatches(
    const GlobalAllocModel& m, bool allow_ref_changes = false, bool allow_partition_changes = false,
    absl::btree_set<int>* blamed_pseudos_out = nullptr,
    const ParsedGlobalAllocCfg* parsed_cfg = nullptr,
    GlobalAllocMismatchSite* dominated_site_out = nullptr) {
  if (m.max_allocno == 0) {
    return {0, 0};
  }
  const std::optional<PartitionInvariantPrefSummary> part_pref_sum =
      (allow_partition_changes && parsed_cfg != nullptr && parsed_cfg->compiled_tape.valid)
          ? std::optional<PartitionInvariantPrefSummary>(
                BuildPartitionInvariantPrefSummary(m, parsed_cfg))
          : std::nullopt;
  const bool will_run_reload_spills =
      m.has_any_md_activity && m.num_blocks > 0 &&
      !std::any_of(m.target_reg_renumber.begin(), m.target_reg_renumber.end(),
                   [](int hr) { return hr >= kHiRegnum && hr <= kHiloRegnum; });
  const int max_possible_gr_spill_need =
      will_run_reload_spills ? ComputeMaxPossibleGrSpillNeed(m) : 0;
  HardRegSet local_occupied_hrs;
  if (allow_partition_changes) {
    for (int k = kFirstPseudoRegister; k < m.max_regno; ++k) {
      const int hr = m.local_reg_renumber[k];
      if (hr >= 0 && hr < kFirstPseudoRegister) {
        const int nw = HardRegnoNregs(hr, m.pseudo_modes[k], m.mips_cfg);
        for (int j = hr; j < hr + nw && j < kFirstPseudoRegister; ++j) {
          local_occupied_hrs.SetBit(j);
        }
      }
    }
  }

  auto span_fits_class = [](int hr, int nw, const HardRegSet& cls_regs) {
    for (int j = hr; j < hr + nw; ++j) {
      if (j >= kFirstPseudoRegister || !cls_regs.TestBit(j)) {
        return false;
      }
    }
    return true;
  };

  int min_primary = 0;
  int min_secondary = 0;
  std::vector<uint8_t> individually_unavoidable(m.max_allocno, 0);
  std::vector<HardRegSet> target_spans(m.max_allocno);
  for (int a = 0; a < m.max_allocno; ++a) {
    const int hr = m.target_hr[a];
    if (hr < 0) {
      continue;
    }
    const int p = m.allocno_reg[a];
    const RegModeInfo& mode = m.pseudo_modes[p];
    const bool mode_ok_hr =
        (hr < kFirstPseudoRegister) &&
        (static_cast<size_t>(a) < m.allocno_mode_ok.size() ? m.allocno_mode_ok[a].TestBit(hr)
                                                           : HardRegnoModeOk(hr, mode, m.mips_cfg));
    if (m.allocno_live_length[a] < 0 || !mode_ok_hr) {
      individually_unavoidable[a] = 1;
      ++min_primary;
      continue;
    }
    const int nw = HardRegnoNregs(hr, mode, m.mips_cfg);
    for (int j = hr; j < hr + nw && j < kFirstPseudoRegister; ++j) {
      target_spans[a].SetBit(j);
    }
    const bool fits_pref = span_fits_class(hr, nw, RegClassContents(m.pref_class[a]));
    const bool fits_alt = (m.alt_class[a] != MipsRegClass::kNoRegs) &&
                          span_fits_class(hr, nw, RegClassContents(m.alt_class[a]));
    if (!fits_pref && !fits_alt) {
      individually_unavoidable[a] = 1;
      ++min_primary;
      continue;
    }
    const bool caller_save_ok =
        m.mips_cfg.caller_saves && m.allocno_calls_crossed[a] != 0 &&
        (allow_ref_changes || (4 * m.allocno_calls_crossed[a] < m.allocno_n_refs[a]));
    HardRegSet base_forbid = (m.allocno_calls_crossed[a] == 0)
                                 ? m.fixed_regs
                                 : (caller_save_ok ? m.call_fixed_regs : m.call_used_regs);
    base_forbid.Ior(m.no_global_alloc_regs);
    if (((base_forbid.lo & target_spans[a].lo) | (base_forbid.hi & target_spans[a].hi)) != 0) {
      individually_unavoidable[a] = 1;
      ++min_primary;
      continue;
    }
    const bool conflicts_base = ((m.base_hard_reg_conflicts[a].lo & target_spans[a].lo) |
                                 (m.base_hard_reg_conflicts[a].hi & target_spans[a].hi)) != 0;
    if (conflicts_base) {
      bool can_evict = false;
      if (allow_partition_changes) {
        can_evict = ((local_occupied_hrs.lo & target_spans[a].lo) |
                     (local_occupied_hrs.hi & target_spans[a].hi)) != 0;
      } else if (m.has_any_local_reg && m.allocno_size[a] == 1 && nw == 1 &&
                 m.base_local_reg_n_refs[hr] != 0) {
        if (allow_ref_changes || m.allocno_live_length[a] <= 0 ||
            m.base_local_reg_live_length[hr] <= 0) {
          can_evict = true;
        } else {
          const double local_d =
              static_cast<double>(m.base_local_reg_n_refs[hr]) / m.base_local_reg_live_length[hr];
          const double alloc_d =
              static_cast<double>(m.allocno_n_refs[a]) / m.allocno_live_length[a];
          can_evict = local_d < alloc_d;
        }
      }
      if (!can_evict) {
        individually_unavoidable[a] = 1;
        ++min_primary;
        continue;
      }
    }

    // Exact Pass-0 pigeonhole bound (`global.c:951-1071`, `find_reg` ascending
    // scan `0 .. 67`): if `hr` is not in `pruned_hard_reg_preferences[a]` and
    // more disjoint `pref_class` slots `[r, r + nw_r)` with `r < hr` are
    // already live in `base_regs_used_so_far` (unblocked by base conflicts or
    // any conflicting allocno's `pruned_hard_reg_full_preferences`) than all
    // conflicting allocnos (plus any MD-triggered GR reload spills in
    // `SimulateGlobalReloadMdAndGrSpills`) can possibly occupy, then
    // `find_reg(a)` MUST choose some `r < hr` in Pass 0 under EVERY ordering.
    const bool md_reload_may_spill_target =
        will_run_reload_spills && ((hr >= kHiRegnum && hr <= kHiloRegnum) ||
                                   (hr < kFirstFprRegnum && max_possible_gr_spill_need > 0));
    if (!allow_partition_changes && !md_reload_may_spill_target && m.pruned_prefs_ready &&
        static_cast<size_t>(a) < m.allocno_pref_base_used.size() &&
        static_cast<size_t>(a) < m.sym_conflict_neighbors.size() &&
        !m.pruned_hard_reg_preferences[a].TestBit(hr)) {
      HardRegSet all_someone_prefers;
      if (m.any_pruned_full_pref) {
        for (int b : m.sym_conflict_neighbors[a]) {
          if (m.allocno_has_pruned_full_pref[b] != 0) {
            all_someone_prefers.Ior(m.pruned_hard_reg_full_preferences[b]);
          }
        }
      }
      HardRegSet avail_pass0;
      avail_pass0.lo = (~m.allocno_pref_base_used[a].lo) & (~m.base_hard_reg_conflicts[a].lo) &
                       m.base_regs_used_so_far.lo & (~all_someone_prefers.lo);
      avail_pass0.hi = (~m.allocno_pref_base_used[a].hi) & (~m.base_hard_reg_conflicts[a].hi) &
                       m.base_regs_used_so_far.hi & (~all_someone_prefers.hi);
      int num_disjoint_slots = 0;
      HardRegSet slot_bits;
      const bool uniform_1 = m.allocno_uniform_nregs_1[a] != 0;
      const HardRegSet& mok = m.allocno_mode_ok[a];
      for (int r = 0; r < hr;) {
        if (avail_pass0.TestBit(r) && mok.TestBit(r)) {
          const int rw = uniform_1 ? 1 : HardRegnoNregs(r, mode, m.mips_cfg);
          bool ok_slot = (r + rw <= kFirstPseudoRegister);
          for (int j = 1; j < rw && ok_slot; ++j) {
            if (!avail_pass0.TestBit(r + j)) {
              ok_slot = false;
            }
          }
          if (ok_slot) {
            ++num_disjoint_slots;
            for (int j = 0; j < rw; ++j) {
              slot_bits.SetBit(r + j);
            }
            r += rw;
            continue;
          }
        }
        ++r;
      }
      if (num_disjoint_slots > 0) {
        int max_blockers = (hr < kFirstFprRegnum) ? max_possible_gr_spill_need : 0;
        for (int b : m.sym_conflict_neighbors[a]) {
          if (m.allocno_live_length[b] < 0) {
            continue;
          }
          HardRegSet cb = RegClassContents(m.pref_class[b]);
          if (m.alt_class[b] != MipsRegClass::kNoRegs) {
            cb.Ior(RegClassContents(m.alt_class[b]));
          }
          if (((cb.lo & slot_bits.lo) | (cb.hi & slot_bits.hi)) != 0) {
            const int b_words = std::max(m.allocno_size[b],
                                         (ModeByteSize(m.pseudo_modes[m.allocno_reg[b]]) + 3) / 4);
            max_blockers += std::max(1, b_words);
            if (max_blockers >= num_disjoint_slots) {
              break;
            }
          }
        }
        if (num_disjoint_slots > max_blockers) {
          individually_unavoidable[a] = 1;
          ++min_primary;
        }
      }
    }
  }

  // Disjoint pairwise matching of conflicting allocnos whose target hard-reg
  // spans overlap (`global.c:1158-1175`): at least one in each matched pair
  // must mismatch in every ordering.
  std::vector<uint8_t> paired(m.max_allocno, 0);
  for (int a = 0; a < m.max_allocno; ++a) {
    if (individually_unavoidable[a] != 0 || paired[a] != 0 || m.target_hr[a] < 0) {
      continue;
    }
    const auto check_nbr = [&](int b) {
      if (b <= a || individually_unavoidable[b] != 0 || paired[b] != 0 || m.target_hr[b] < 0) {
        return false;
      }
      if (((target_spans[a].lo & target_spans[b].lo) | (target_spans[a].hi & target_spans[b].hi)) !=
          0) {
        paired[a] = 1;
        paired[b] = 1;
        ++min_primary;
        if (blamed_pseudos_out != nullptr) {
          blamed_pseudos_out->insert(m.allocno_reg[a]);
          blamed_pseudos_out->insert(m.allocno_reg[b]);
        }
        return true;
      }
      return false;
    };
    if (static_cast<size_t>(a) < m.sym_conflict_neighbors.size()) {
      for (int b : m.sym_conflict_neighbors[a]) {
        if (check_nbr(b)) {
          break;
        }
      }
    } else {
      for (int b = a + 1; b < m.max_allocno; ++b) {
        if ((m.ConflictP(a, b) || m.ConflictP(b, a)) && check_nbr(b)) {
          break;
        }
      }
    }
  }

  if (blamed_pseudos_out != nullptr) {
    for (int a = 0; a < m.max_allocno; ++a) {
      if (individually_unavoidable[a] != 0) {
        blamed_pseudos_out->insert(m.allocno_reg[a]);
      }
    }
  }

  absl::btree_set<int> sched1_stale_call_allocnos;
  if (min_primary == 0 && allow_ref_changes && parsed_cfg != nullptr) {
    const absl::btree_set<int> eligible_pseudos =
        CollectSched1StaleCallEligiblePseudos(*parsed_cfg);
    for (int a = 0; a < m.max_allocno; ++a) {
      if (m.allocno_calls_crossed[a] == 0 &&
          static_cast<size_t>(a) < m.allocno_single_block.size() && m.allocno_single_block[a] < 0 &&
          eligible_pseudos.contains(m.allocno_reg[a])) {
        sched1_stale_call_allocnos.insert(a);
      }
    }
  }

  if (min_primary == 0 &&
      HasZeroMismatchLowerRegDominance(
          m, target_spans, will_run_reload_spills, max_possible_gr_spill_need, allow_ref_changes,
          allow_partition_changes, part_pref_sum.has_value() ? &*part_pref_sum : nullptr,
          blamed_pseudos_out,
          sched1_stale_call_allocnos.empty() ? nullptr : &sched1_stale_call_allocnos,
          dominated_site_out)) {
    min_primary = 1;
  }

  if (!allow_partition_changes && m.has_target_greg) {
    auto check_local = [&](int k) {
      const int loc_hr = m.local_reg_renumber[k];
      const int exp_hr = m.target_reg_renumber[k];
      if (exp_hr >= 0) {
        if (loc_hr != exp_hr) {
          ++min_primary;
          if (blamed_pseudos_out != nullptr) {
            blamed_pseudos_out->insert(k);
          }
        }
      } else if (!will_run_reload_spills) {
        bool any_evictable_word = false;
        if (m.has_any_local_reg && loc_hr >= 0 && loc_hr < kFirstPseudoRegister) {
          const int nw = HardRegnoNregs(loc_hr, m.pseudo_modes[k], m.mips_cfg);
          for (int j = loc_hr; j < loc_hr + nw && j < kFirstPseudoRegister; ++j) {
            if (m.base_local_reg_n_refs[j] != 0) {
              any_evictable_word = true;
              break;
            }
          }
        }
        if (!any_evictable_word) {
          ++min_secondary;
        }
      }
    };
    if (m.pruned_prefs_ready) {
      for (int k : m.local_renumbered_pseudos) {
        check_local(k);
      }
    } else {
      for (int k = kFirstPseudoRegister; k < m.max_regno; ++k) {
        if (m.local_reg_renumber[k] >= 0) {
          check_local(k);
        }
      }
    }
  }

  return {min_primary, min_secondary};
}

void BuildActiveGlobalAllocPositions(const GlobalAllocModel& m, const std::vector<int>& order,
                                     const SimResult& sim, std::vector<int>* active_from,
                                     std::vector<int>* active_to) {
  active_from->clear();
  active_to->clear();
  if (m.max_allocno <= 24) {
    // Exact register-bank isolation: an allocno whose candidate hard-reg
    // classes (`pref_class | alt_class`) are disjoint from the candidate
    // hard-reg classes of all mismatching allocnos and mismatched local hard
    // regs cannot affect their `global.c:904-1195` (`find_reg`) choices.
    HardRegSet active_bank_hrs;
    auto allocno_cand_hrs = [&](int a) {
      HardRegSet c = RegClassContents(m.pref_class[a]);
      if (m.alt_class[a] != MipsRegClass::kNoRegs) {
        c.Ior(RegClassContents(m.alt_class[a]));
      }
      return c;
    };
    for (int a = 0; a < m.max_allocno; ++a) {
      if (sim.allocno_hr[a] != m.target_hr[a]) {
        active_bank_hrs.Ior(allocno_cand_hrs(a));
      }
    }
    for (int k = kFirstPseudoRegister; k < m.max_regno; ++k) {
      if (m.local_reg_renumber[k] >= 0) {
        const int exp_hr = m.has_target_greg ? m.target_reg_renumber[k] : m.local_reg_renumber[k];
        const int got_hr =
            (k < static_cast<int>(sim.reg_renumber.size())) ? sim.reg_renumber[k] : -1;
        if (got_hr != exp_hr) {
          for (int hr : {got_hr, exp_hr}) {
            if (hr >= 0 && hr < kFirstPseudoRegister) {
              const int nw = HardRegnoNregs(hr, m.pseudo_modes[k], m.mips_cfg);
              for (int w = 0; w < nw && hr + w < kFirstPseudoRegister; ++w) {
                active_bank_hrs.SetBit(hr + w);
              }
            }
          }
        }
      }
    }
    bool expanded = true;
    while (expanded) {
      expanded = false;
      for (int a = 0; a < m.max_allocno; ++a) {
        const HardRegSet ca = allocno_cand_hrs(a);
        if (((ca.lo & active_bank_hrs.lo) | (ca.hi & active_bank_hrs.hi)) != 0) {
          const uint64_t new_lo = active_bank_hrs.lo | ca.lo;
          const uint64_t new_hi = active_bank_hrs.hi | ca.hi;
          if (new_lo != active_bank_hrs.lo || new_hi != active_bank_hrs.hi) {
            active_bank_hrs.lo = new_lo;
            active_bank_hrs.hi = new_hi;
            expanded = true;
          }
        }
      }
    }
    std::vector<uint8_t> to_mask(m.max_allocno, 0);
    to_mask[0] = 1;
    to_mask[m.max_allocno - 1] = 1;
    for (int pos = 0; pos < m.max_allocno; ++pos) {
      const HardRegSet ca = allocno_cand_hrs(order[pos]);
      if (((ca.lo & active_bank_hrs.lo) | (ca.hi & active_bank_hrs.hi)) != 0) {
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
      for (int b : m.sym_conflict_neighbors[a]) {
        if (classes_overlap(a, b)) {
          is_active[b] = 1;
        }
      }
    }
  }
  for (int k = kFirstPseudoRegister; k < m.max_regno; ++k) {
    if (m.local_reg_renumber[k] >= 0) {
      const int exp_hr = m.has_target_greg ? m.target_reg_renumber[k] : m.local_reg_renumber[k];
      const int got_hr = (k < static_cast<int>(sim.reg_renumber.size())) ? sim.reg_renumber[k] : -1;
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
}

// Hill-climbs over allocno ordering via single-element reinsertion, pairwise
// swap fallback, and target-guided tiered seeds (`global.c:562-571, 962-1157`)
// to minimize `(primary_mismatches, secondary_mismatches, displacement)`.
GlobalAllocOrderSearchResult SearchBestGlobalAllocOrder(const GlobalAllocModel& m,
                                                        const std::vector<int>& initial_order,
                                                        const SimResult& init_sim,
                                                        bool require_exact_zero = false) {
  GlobalAllocOrderSearchResult res{
      .best_order = initial_order,
      .best_sim = init_sim,
  };
  const std::pair<int, int> min_score = ComputeUnavoidableGlobalMismatches(
      m, /*allow_ref_changes=*/false, /*allow_partition_changes=*/false);
  auto is_optimal_score = [&](const std::pair<int, int>& sc) { return sc <= min_score; };
  if (is_optimal_score(SimScore(init_sim)) || (require_exact_zero && min_score.first > 0)) {
    return res;
  }

  auto build_active_positions = [&](const std::vector<int>& order, const SimResult& sim,
                                    std::vector<int>* active_from, std::vector<int>* active_to) {
    BuildActiveGlobalAllocPositions(m, order, sim, active_from, active_to);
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
    // Pass-0-first ascending `target_hr` seed mirrors `global.c:353-355,
    // 951-962` (`regs_used_so_far` initialized with `call_used_regs` /
    // `regs_ever_live` / local regs): schedule non-call-crossing targets inside
    // `base_regs_used_so_far` (e.g. `$t8/$t9 = 24, 25`) ahead of fresh
    // callee-saved targets (`16..23, 30`) so Pass 0 claims `{24, 25}` before
    // Pass 1 opens `{16..23}` and adds them to `regs_used_so_far`.
    std::vector<int> seed_tiered_pass0_regno = initial_order;
    std::sort(seed_tiered_pass0_regno.begin(), seed_tiered_pass0_regno.end(), [&](int a, int b) {
      const int ta = allocno_tier(a);
      const int tb = allocno_tier(b);
      if (ta != tb) {
        return ta < tb;
      }
      if (ta == 0) {
        const int pa =
            (m.allocno_calls_crossed[a] == 0 && m.base_regs_used_so_far.TestBit(m.target_hr[a]))
                ? 0
                : 1;
        const int pb =
            (m.allocno_calls_crossed[b] == 0 && m.base_regs_used_so_far.TestBit(m.target_hr[b]))
                ? 0
                : 1;
        if (pa != pb) {
          return pa < pb;
        }
      }
      const int hra = (m.target_hr[a] >= 0) ? m.target_hr[a] : std::numeric_limits<int>::max();
      const int hrb = (m.target_hr[b] >= 0) ? m.target_hr[b] : std::numeric_limits<int>::max();
      if (hra != hrb) {
        return hra < hrb;
      }
      return initial_pos[a] < initial_pos[b];
    });

    return std::array<std::vector<int>, 4>{
        std::move(seed_tiered_initial), std::move(seed_tiered_regno),
        std::move(seed_tiered_pass0_regno), std::move(seed_tiered_desc_hr)};
  };

  // First try single-element reinsertions directly from `initial_order`,
  // picking the smallest displacement `|from - to|` that achieves minimum
  // mismatches. On large multi-mismatch graphs (`> 32` active allocnos and
  // `> 4` mismatches), probe the 4 O(1) deterministic tiered seeds first and
  // skip the exhaustive O(N^2) single-move scan so `climb_from_order` and the
  // tiered seeds retain simulation budget (`global.c:546, 562-571, 586-608`).
  std::vector<int> init_from;
  std::vector<int> init_to;
  build_active_positions(initial_order, init_sim, &init_from, &init_to);
  const bool large_init = init_from.size() > 32;
  const bool large_multi_mismatch =
      large_init && (init_sim.primary_mismatches + init_sim.secondary_mismatches) > 4;
  std::array<std::vector<int>, 4> cached_tiered_seeds;
  std::array<std::pair<int, int>, 4> cached_tiered_scores;
  bool have_cached_tiered_seeds = false;
  if (large_multi_mismatch) {
    cached_tiered_seeds = build_tiered_seeds();
    have_cached_tiered_seeds = true;
    for (size_t si = 0; si < cached_tiered_seeds.size(); ++si) {
      if (cached_tiered_seeds[si] == initial_order) {
        cached_tiered_scores[si] = SimScore(init_sim);
        continue;
      }
      bool dup = false;
      for (size_t prev = 0; prev < si; ++prev) {
        if (cached_tiered_seeds[si] == cached_tiered_seeds[prev]) {
          cached_tiered_scores[si] = cached_tiered_scores[prev];
          dup = true;
          break;
        }
      }
      if (dup) {
        continue;
      }
      ++sim_calls;
      const auto seed_score =
          SimulateGlobalAllocScoreOnly(m, cached_tiered_seeds[si], &sim_scratch);
      cached_tiered_scores[si] = seed_score;
      if (is_optimal_score(seed_score)) {
        res.best_order = cached_tiered_seeds[si];
        res.best_sim = SimulateGlobalAlloc(m, cached_tiered_seeds[si],
                                           /*simulate_reload_spills=*/true, &sim_scratch);
        res.single_element_move = false;
        return res;
      }
    }
  }

  bool single_move_exhausted_no_improve = false;
  if (!large_multi_mismatch) {
    const int single_move_limit = large_init ? (max_sim_calls / 2) : max_sim_calls;
    int best_single_disp = std::numeric_limits<int>::max();
    auto best_single_score = SimScore(res.best_sim);
    int best_single_from = -1;
    int best_single_to = -1;
    bool hit_limit = false;
    for (int from : init_from) {
      for (int to : init_to) {
        if (from == to) {
          continue;
        }
        if (sim_calls >= single_move_limit) {
          hit_limit = true;
          break;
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
          if (large_init && is_optimal_score(score)) {
            break;
          }
        }
      }
      if ((large_init && is_optimal_score(best_single_score)) || hit_limit) {
        break;
      }
    }
    if (best_single_from >= 0) {
      apply_move(initial_order, best_single_from, best_single_to, &res.best_order);
      res.best_sim =
          SimulateGlobalAlloc(m, res.best_order, /*simulate_reload_spills=*/true, &sim_scratch);
      res.single_element_move = true;
      res.single_moved_pos = best_single_to;
      if (is_optimal_score(SimScore(res.best_sim))) {
        return res;
      }
    } else if (!hit_limit) {
      single_move_exhausted_no_improve = true;
    }
  }

  auto climb_from_order = [&](std::vector<int> cur_order, SimResult cur_sim, int call_limit,
                              bool skip_first_reinsert) {
    std::vector<int> active_from;
    std::vector<int> active_to;
    const int max_climb_iters = (m.max_allocno > 48) ? 12 : 32;
    auto limit_hit = [&]() { return sim_calls >= call_limit; };
    for (int iter = 0;
         iter < max_climb_iters && !is_optimal_score(SimScore(cur_sim)) && !limit_hit(); ++iter) {
      build_active_positions(cur_order, cur_sim, &active_from, &active_to);
      const bool first_improvement_mode = active_from.size() > 24;
      bool improved = false;
      auto step_score = SimScore(cur_sim);
      int step_disp = std::numeric_limits<int>::max();
      int step_from = -1;
      int step_to = -1;
      bool step_is_swap = false;
      if (!(iter == 0 && skip_first_reinsert)) {
        for (int from : active_from) {
          for (int to : active_to) {
            if (from == to || limit_hit()) {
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
              if (is_optimal_score(score) || first_improvement_mode) {
                break;
              }
            }
          }
          if (is_optimal_score(step_score) || (first_improvement_mode && improved) || limit_hit()) {
            break;
          }
        }
      }
      if (!improved && !limit_hit()) {
        for (size_t ii = 0; ii < active_from.size(); ++ii) {
          const int a_ii = cur_order[active_from[ii]];
          if (first_improvement_mode && cur_sim.allocno_hr[a_ii] == m.target_hr[a_ii]) {
            continue;
          }
          for (size_t jj = ii + 1; jj < active_from.size(); ++jj) {
            if (limit_hit()) {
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
              if (is_optimal_score(score) || first_improvement_mode) {
                break;
              }
            }
          }
          if (is_optimal_score(step_score) || (first_improvement_mode && improved) || limit_hit()) {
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

  if (!is_optimal_score(SimScore(res.best_sim)) && !budget_exhausted()) {
    const int init_climb_limit = large_init ? (max_sim_calls / 2) : max_sim_calls;
    auto [climbed_order, climbed_sim] = climb_from_order(
        res.best_order, res.best_sim, init_climb_limit, single_move_exhausted_no_improve);
    if (SimScore(climbed_sim) < SimScore(res.best_sim)) {
      res.best_order = std::move(climbed_order);
      res.best_sim = std::move(climbed_sim);
      res.single_element_move = false;
    }
  }

  if (!is_optimal_score(SimScore(res.best_sim))) {
    if (!have_cached_tiered_seeds) {
      cached_tiered_seeds = build_tiered_seeds();
      for (size_t si = 0; si < cached_tiered_seeds.size(); ++si) {
        if (cached_tiered_seeds[si] == initial_order) {
          cached_tiered_scores[si] = SimScore(init_sim);
          continue;
        }
        bool dup = false;
        for (size_t prev = 0; prev < si; ++prev) {
          if (cached_tiered_seeds[si] == cached_tiered_seeds[prev]) {
            cached_tiered_scores[si] = cached_tiered_scores[prev];
            dup = true;
            break;
          }
        }
        if (dup) {
          continue;
        }
        ++sim_calls;
        cached_tiered_scores[si] =
            SimulateGlobalAllocScoreOnly(m, cached_tiered_seeds[si], &sim_scratch);
      }
    }
    std::array<size_t, 4> seed_order = {0, 1, 2, 3};
    std::stable_sort(seed_order.begin(), seed_order.end(), [&](size_t a, size_t b) {
      return cached_tiered_scores[a] < cached_tiered_scores[b];
    });
    std::vector<const std::vector<int>*> tried_seeds;
    tried_seeds.push_back(&initial_order);
    for (size_t si : seed_order) {
      if (is_optimal_score(SimScore(res.best_sim))) {
        break;
      }
      const std::vector<int>& seed = cached_tiered_seeds[si];
      bool already_tried = false;
      for (const std::vector<int>* prev : tried_seeds) {
        if (*prev == seed) {
          already_tried = true;
          break;
        }
      }
      if (already_tried) {
        continue;
      }
      tried_seeds.push_back(&seed);
      const SimResult seed_sim =
          SimulateGlobalAlloc(m, seed, /*simulate_reload_spills=*/true, &sim_scratch);
      if (SimScore(seed_sim) < SimScore(res.best_sim)) {
        res.best_order = seed;
        res.best_sim = seed_sim;
        res.single_element_move = false;
      }
      if (is_optimal_score(SimScore(res.best_sim)) || budget_exhausted()) {
        continue;
      }
      auto [climbed_order, climbed_sim] =
          climb_from_order(seed, seed_sim, max_sim_calls, /*skip_first_reinsert=*/false);
      if (SimScore(climbed_sim) < SimScore(res.best_sim)) {
        res.best_order = std::move(climbed_order);
        res.best_sim = std::move(climbed_sim);
        res.single_element_move = false;
      }
    }
  }

  return res;
}

// Mirrors `local-alloc.c:1435-1565` (`block_alloc`): returns true iff
// replacing `base_cfg.sideband.reg_n_refs` with `modified_locked_refs`
// preserves the exact per-pseudo and per-scratch `local_alloc` hard-register
// assignments on every single-block basic block touched by a modified
// `lock_allocno_refs` pseudo.
bool PreservesLocalBlockAllocForModifiedRefs(
    const RtlControlFlowGraph& base_cfg, const RtlControlFlowGraph& liveness_cfg,
    const MipsTargetConfig& mips_cfg, const absl::btree_set<int>& live_at_any_block_start,
    const absl::btree_map<int, PseudoLivenessSummary>& pseudo_summaries,
    const absl::btree_map<int, RegModeInfo>& pseudo_modes,
    const absl::btree_map<int, PseudoRegClassChoice>& float_pseudo_reg_classes,
    const ParsedGlobalAllocCfg* parsed_cache,
    const absl::btree_map<int, int>& modified_locked_refs) {
  if (modified_locked_refs.empty()) {
    return true;
  }
  absl::btree_set<size_t> blocks_to_check;
  for (const auto& [regno, _] : modified_locked_refs) {
    const auto s_it = pseudo_summaries.find(regno);
    if (s_it == pseudo_summaries.end() || s_it->second.blocks_referenced.size() != 1) {
      continue;
    }
    blocks_to_check.insert(*s_it->second.blocks_referenced.begin());
  }
  if (blocks_to_check.empty()) {
    return true;
  }
  RtlControlFlowGraph base_copy = base_cfg;
  RtlControlFlowGraph cand_copy = base_cfg;
  for (const auto& [regno, new_refs] : modified_locked_refs) {
    cand_copy.sideband.reg_n_refs[regno] = new_refs;
  }
  for (size_t b : blocks_to_check) {
    const std::vector<RtlPatternAndNotes>* pre_parsed = PreParsedOutBlock(parsed_cache, b);
    if (pre_parsed != nullptr &&
        pre_parsed->size() != base_copy.rpo_blocks[b].instructions.size()) {
      pre_parsed = nullptr;
    }
    const std::optional<LocalBlockAllocModel> base_lm = BuildSingleBlockLocalAllocModel(
        b, &base_copy, liveness_cfg, mips_cfg, live_at_any_block_start, pseudo_summaries,
        pseudo_modes, float_pseudo_reg_classes, /*bump_caller_saves_refs=*/false,
        /*include_scratch_only_blocks=*/true, nullptr, pre_parsed);
    const std::optional<LocalBlockAllocModel> cand_lm = BuildSingleBlockLocalAllocModel(
        b, &cand_copy, liveness_cfg, mips_cfg, live_at_any_block_start, pseudo_summaries,
        pseudo_modes, float_pseudo_reg_classes, /*bump_caller_saves_refs=*/false,
        /*include_scratch_only_blocks=*/true, nullptr, pre_parsed);
    if (base_lm.has_value() != cand_lm.has_value()) {
      return false;
    }
    if (!base_lm.has_value()) {
      continue;
    }
    absl::btree_map<int, int> base_hr;
    absl::btree_map<int, int> cand_hr;
    absl::btree_map<std::pair<size_t, size_t>, int> base_scr;
    absl::btree_map<std::pair<size_t, size_t>, int> cand_scr;
    SimulateLocalBlockAlloc(*base_lm, nullptr, &base_hr, &base_scr);
    SimulateLocalBlockAlloc(*cand_lm, nullptr, &cand_hr, &cand_scr);
    if (base_hr != cand_hr || base_scr != cand_scr) {
      return false;
    }
  }
  return true;
}

// Reverts incidental leftward-cascade ref bumps on allocnos whose original
// `(n_refs, live_length)` still achieves `<= SimScore(work_sim)` (trying
// single-block `lock_allocno_refs` allocnos first to avoid unnecessary
// `reload1.c:3628-3638` hard-reg use inflation) and commits modified
// `(reg_n_refs, reg_live_length)` entries into `out->sideband`.
void RevertIncidentalGlobalAllocRefBumpsAndCommit(
    const GlobalAllocModel& m, const RtlControlFlowGraph& liveness_cfg,
    const MipsTargetConfig& mips_cfg, const absl::btree_set<int>& live_at_any_block_start,
    const absl::btree_map<int, PseudoLivenessSummary>& pseudo_summaries,
    const absl::btree_map<int, RegModeInfo>& pseudo_modes,
    const absl::btree_map<int, PseudoRegClassChoice>& float_pseudo_reg_classes,
    const ParsedGlobalAllocCfg* parsed_cache, const std::vector<bool>& lock_allocno_refs,
    const SimResult& work_sim, GlobalAllocModel* work_m, RtlControlFlowGraph* out) {
  const auto target_score = SimScore(work_sim);
  std::vector<int> bumped_locked;
  for (int a = 0; a < m.max_allocno; ++a) {
    if (lock_allocno_refs[a] && work_m->allocno_n_refs[a] > m.allocno_n_refs[a]) {
      bumped_locked.push_back(a);
    }
  }
  if (!bumped_locked.empty()) {
    GlobalAllocModel all_rev = *work_m;
    for (int a : bumped_locked) {
      all_rev.allocno_n_refs[a] = m.allocno_n_refs[a];
      all_rev.allocno_live_length[a] = m.allocno_live_length[a];
    }
    if (SimulateGlobalAlloc(all_rev, SortAllocnoOrder(all_rev)).allocno_hr == work_sim.allocno_hr) {
      *work_m = std::move(all_rev);
      bumped_locked.clear();
    }
  }
  if (!bumped_locked.empty()) {
    using BlockAllocSnap =
        std::pair<absl::btree_map<int, int>, absl::btree_map<std::pair<size_t, size_t>, int>>;
    absl::btree_map<size_t, std::optional<BlockAllocSnap>> base_block_allocs;
    for (int a : bumped_locked) {
      const auto s_it = pseudo_summaries.find(m.allocno_reg[a]);
      if (s_it == pseudo_summaries.end() || s_it->second.blocks_referenced.size() != 1) continue;
      const size_t b = *s_it->second.blocks_referenced.begin();
      if (base_block_allocs.contains(b)) continue;
      const std::vector<RtlPatternAndNotes>* pre_parsed = PreParsedOutBlock(parsed_cache, b);
      if (pre_parsed != nullptr && pre_parsed->size() != out->rpo_blocks[b].instructions.size()) {
        pre_parsed = nullptr;
      }
      const auto base_lm = BuildSingleBlockLocalAllocModel(
          b, out, liveness_cfg, mips_cfg, live_at_any_block_start, pseudo_summaries, pseudo_modes,
          float_pseudo_reg_classes, /*bump_caller_saves_refs=*/false,
          /*include_scratch_only_blocks=*/true, nullptr, pre_parsed);
      if (!base_lm.has_value()) {
        base_block_allocs.emplace(b, std::nullopt);
      } else {
        BlockAllocSnap snap;
        SimulateLocalBlockAlloc(*base_lm, nullptr, &snap.first, &snap.second);
        base_block_allocs.emplace(b, std::move(snap));
      }
    }
    const auto orig_out_refs = out->sideband.reg_n_refs;
    for (int a : bumped_locked) {
      const int saved_r = work_m->allocno_n_refs[a];
      const int saved_l = work_m->allocno_live_length[a];
      work_m->allocno_n_refs[a] = m.allocno_n_refs[a];
      work_m->allocno_live_length[a] = m.allocno_live_length[a];
      bool ok = (SimulateGlobalAlloc(*work_m, SortAllocnoOrder(*work_m)).allocno_hr ==
                 work_sim.allocno_hr);
      if (ok) {
        absl::btree_set<size_t> blocks_to_check;
        for (int k : bumped_locked) {
          if (work_m->allocno_n_refs[k] == m.allocno_n_refs[k]) continue;
          const int reg_k = m.allocno_reg[k];
          out->sideband.reg_n_refs[reg_k] = work_m->allocno_n_refs[k];
          const auto s_it = pseudo_summaries.find(reg_k);
          if (s_it != pseudo_summaries.end() && s_it->second.blocks_referenced.size() == 1) {
            blocks_to_check.insert(*s_it->second.blocks_referenced.begin());
          }
        }
        for (size_t b : blocks_to_check) {
          const std::vector<RtlPatternAndNotes>* pre_parsed = PreParsedOutBlock(parsed_cache, b);
          if (pre_parsed != nullptr &&
              pre_parsed->size() != out->rpo_blocks[b].instructions.size()) {
            pre_parsed = nullptr;
          }
          const auto cand_lm = BuildSingleBlockLocalAllocModel(
              b, out, liveness_cfg, mips_cfg, live_at_any_block_start, pseudo_summaries,
              pseudo_modes, float_pseudo_reg_classes, /*bump_caller_saves_refs=*/false,
              /*include_scratch_only_blocks=*/true, nullptr, pre_parsed);
          const auto& base_snap = base_block_allocs[b];
          if (cand_lm.has_value() != base_snap.has_value()) {
            ok = false;
            break;
          }
          if (cand_lm.has_value()) {
            BlockAllocSnap cand_snap;
            SimulateLocalBlockAlloc(*cand_lm, nullptr, &cand_snap.first, &cand_snap.second);
            if (cand_snap != *base_snap) {
              ok = false;
              break;
            }
          }
        }
        out->sideband.reg_n_refs = orig_out_refs;
      }
      if (!ok) {
        work_m->allocno_n_refs[a] = saved_r;
        work_m->allocno_live_length[a] = saved_l;
      }
    }
  }
  for (int a = 0; a < m.max_allocno; ++a) {
    if (lock_allocno_refs[a] || work_m->allocno_n_refs[a] <= m.allocno_n_refs[a]) continue;
    const int saved_r = work_m->allocno_n_refs[a];
    const int saved_l = work_m->allocno_live_length[a];
    work_m->allocno_n_refs[a] = m.allocno_n_refs[a];
    work_m->allocno_live_length[a] = m.allocno_live_length[a];
    if (SimScore(SimulateGlobalAlloc(*work_m, SortAllocnoOrder(*work_m))) > target_score) {
      work_m->allocno_n_refs[a] = saved_r;
      work_m->allocno_live_length[a] = saved_l;
    }
  }
  for (int a = 0; a < m.max_allocno; ++a) {
    const int regno = m.allocno_reg[a];
    if (work_m->allocno_n_refs[a] != m.allocno_n_refs[a]) {
      out->sideband.reg_n_refs[regno] = work_m->allocno_n_refs[a];
    }
    if (work_m->allocno_live_length[a] != m.allocno_live_length[a]) {
      out->sideband.reg_live_length[regno] = work_m->allocno_live_length[a];
    }
  }
}

// Realizes `search.best_order` in `out->sideband.reg_n_refs` / `reg_live_length`,
// preserving `sched_reg_live_length` under `flag_schedule_insns`
// (`sched.c:4915-4947`) whenever a `reg_n_refs`-only solution exists.
void RealizeGlobalAllocOrder(
    const GlobalAllocModel& m, const RtlControlFlowGraph& liveness_cfg,
    const MipsTargetConfig& mips_cfg, const absl::btree_set<int>& live_at_any_block_start,
    const absl::btree_map<int, PseudoLivenessSummary>& pseudo_summaries,
    const absl::btree_map<int, RegModeInfo>& pseudo_modes,
    const absl::btree_map<int, PseudoRegClassChoice>& float_pseudo_reg_classes,
    const ParsedGlobalAllocCfg* parsed_cache, const absl::btree_set<int>& equiv_doubled_pseudos,
    const std::vector<bool>& lock_allocno_refs, const std::vector<double>& min_density,
    const std::vector<double>& max_density, const GlobalAllocOrderSearchResult& search,
    RtlControlFlowGraph* out) {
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

  auto lock_len_for = [&](int a, bool prefer_locked_len, bool relax_locked_refs) {
    return prefer_locked_len && m.allocno_live_length[a] > 0 &&
           (relax_locked_refs || !lock_allocno_refs[a]) && has_cfg_sched_live_length(a);
  };
  auto lock_refs_for = [&](int a, bool relax_locked_refs) {
    return !relax_locked_refs && lock_allocno_refs[a];
  };
  auto crosses_equiv_two_refs = [&](int regno, int orig_refs, int new_refs) {
    return equiv_doubled_pseudos.contains(regno) && ((orig_refs == 2) != (new_refs == 2));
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
    const int regno = m.allocno_reg[a];
    // Mirrors `sched.c:4915-4947`: when `sched1` runs, positive CFG
    // `reg_live_length[regno]` is unconditionally overwritten by
    // `sched_reg_live_length[regno]`. Prefer keeping `reg_live_length` locked
    // via a `reg_n_refs`-only solution whenever `local-alloc` (`block_alloc`)
    // remains bit-for-bit invariant.
    if (mips_cfg.runs_sched1 && lock_allocno_refs[a] && m.allocno_live_length[a] > 0 &&
        has_cfg_sched_live_length(a)) {
      int sched_refs = m.allocno_n_refs[a];
      int sched_len = m.allocno_live_length[a];
      if (FindBestRefsAndLengthInPriorityRange(
              m.allocno_n_refs[a], m.allocno_live_length[a], m.allocno_size[a],
              m.allocno_calls_crossed[a], needs_cs_prof_guard(a), min_density[a], max_density[a],
              min_pri, max_pri, &sched_refs, &sched_len, /*lock_refs=*/false, /*lock_len=*/true,
              require_even_len_for(a), /*upward_only_refs=*/true) &&
          sched_len == m.allocno_live_length[a] &&
          !crosses_equiv_two_refs(regno, m.allocno_n_refs[a], sched_refs)) {
        GlobalAllocModel test_m = m;
        test_m.allocno_n_refs[a] = sched_refs;
        const SimResult test_sim = SimulateGlobalAlloc(test_m, best_order);
        if (SortAllocnoOrder(test_m) == best_order && SimScore(test_sim) <= SimScore(best_sim) &&
            PreservesLocalBlockAllocForModifiedRefs(
                *out, liveness_cfg, mips_cfg, live_at_any_block_start, pseudo_summaries,
                pseudo_modes, float_pseudo_reg_classes, parsed_cache, {{regno, sched_refs}})) {
          out->sideband.reg_n_refs[regno] = sched_refs;
          return;
        }
      }
    }
    int new_refs = m.allocno_n_refs[a];
    int new_len = m.allocno_live_length[a];
    if (FindBestRefsAndLengthInPriorityRange(
            m.allocno_n_refs[a], m.allocno_live_length[a], m.allocno_size[a],
            m.allocno_calls_crossed[a], needs_cs_prof_guard(a), min_density[a], max_density[a],
            min_pri, max_pri, &new_refs, &new_len, lock_allocno_refs[a],
            lock_len_for(a, mips_cfg.runs_sched1, /*relax_locked_refs=*/false),
            require_even_len_for(a), /*upward_only_refs=*/true)) {
      const bool mutates_sched1_len = mips_cfg.runs_sched1 && m.allocno_live_length[a] > 0 &&
                                      has_cfg_sched_live_length(a) &&
                                      new_len != m.allocno_live_length[a];
      if (!mutates_sched1_len) {
        GlobalAllocModel test_m = m;
        test_m.allocno_n_refs[a] = new_refs;
        test_m.allocno_live_length[a] = new_len;
        const SimResult test_sim = SimulateGlobalAlloc(test_m, best_order);
        if (SortAllocnoOrder(test_m) == best_order && SimScore(test_sim) <= SimScore(best_sim)) {
          out->sideband.reg_n_refs[regno] = new_refs;
          out->sideband.reg_live_length[regno] = new_len;
          return;
        }
      }
    }
  }

  // General path: realize `best_order` by minimally adjusting adjacent priority
  // inversions, with a right-to-left monotone fallback if discrete priority gaps
  // prevent local pairwise steps from converging.
  auto solve_general_with_policy = [&](bool prefer_locked_len, bool relax_locked_refs,
                                       bool upward_only_refs) -> GlobalAllocModel {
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

        // Unless `upward_only_refs`, first try lowering `v` below `u` without
        // crossing `best_order[k + 2]`.
        int cand_refs = cand_m.allocno_n_refs[v];
        int cand_len = cand_m.allocno_live_length[v];
        if (!upward_only_refs) {
          int v_min_pri = 0;
          if (k + 2 < m.max_allocno) {
            const int w = best_order[k + 2];
            const int pri_w = ComputeAllocnoPriority(
                cand_m.allocno_n_refs[w], cand_m.allocno_live_length[w], cand_m.allocno_size[w]);
            v_min_pri = pri_w + (v > w ? 1 : 0);
          }
          const int v_max_pri = pri_u - needed_gap;
          if (FindBestRefsAndLengthInPriorityRange(
                  m.allocno_n_refs[v], m.allocno_live_length[v], cand_m.allocno_size[v],
                  cand_m.allocno_calls_crossed[v], needs_cs_prof_guard(v), min_density[v],
                  max_density[v], v_min_pri, v_max_pri, &cand_refs, &cand_len,
                  lock_refs_for(v, relax_locked_refs),
                  lock_len_for(v, prefer_locked_len, relax_locked_refs), require_even_len_for(v))) {
            cand_m.allocno_n_refs[v] = cand_refs;
            cand_m.allocno_live_length[v] = cand_len;
            changed = true;
            break;
          }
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
        const bool lock_u_refs = lock_refs_for(u, relax_locked_refs);
        const bool lock_u_len = lock_len_for(u, prefer_locked_len, relax_locked_refs);
        const bool even_u = require_even_len_for(u);
        if (FindBestRefsAndLengthInPriorityRange(
                m.allocno_n_refs[u], m.allocno_live_length[u], cand_m.allocno_size[u],
                cand_m.allocno_calls_crossed[u], needs_cs_prof_guard(u), min_density[u],
                max_density[u], pri_v + needed_gap, u_max_pri, &cand_refs, &cand_len, lock_u_refs,
                lock_u_len, even_u, upward_only_refs) ||
            (u_max_pri < std::numeric_limits<int>::max() &&
             FindBestRefsAndLengthInPriorityRange(
                 m.allocno_n_refs[u], m.allocno_live_length[u], cand_m.allocno_size[u],
                 cand_m.allocno_calls_crossed[u], needs_cs_prof_guard(u), min_density[u],
                 max_density[u], pri_v + needed_gap, std::numeric_limits<int>::max(), &cand_refs,
                 &cand_len, lock_u_refs, lock_u_len, even_u, upward_only_refs))) {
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
        const bool lock_u_refs = lock_refs_for(u, relax_locked_refs);
        const bool lock_u_len = lock_len_for(u, prefer_locked_len, relax_locked_refs);
        const bool even_u = require_even_len_for(u);
        if (!FindLowestPriorityAtLeast(m.allocno_n_refs[u], m.allocno_live_length[u],
                                       mono_m.allocno_size[u], mono_m.allocno_calls_crossed[u],
                                       needs_cs_prof_guard(u), min_density[u], max_density[u],
                                       min_req, &cand_refs, &cand_len, lock_u_refs, lock_u_len,
                                       even_u, upward_only_refs) &&
            (!lock_u_refs ||
             !FindLowestPriorityAtLeast(
                 m.allocno_n_refs[u], m.allocno_live_length[u], mono_m.allocno_size[u],
                 mono_m.allocno_calls_crossed[u], needs_cs_prof_guard(u), min_density[u],
                 max_density[u], min_req, &cand_refs, &cand_len, /*lock_refs=*/false,
                 prefer_locked_len && m.allocno_live_length[u] > 0 && has_cfg_sched_live_length(u),
                 even_u, upward_only_refs))) {
          mono_ok = false;
          break;
        }
        mono_m.allocno_n_refs[u] = cand_refs;
        mono_m.allocno_live_length[u] = cand_len;
      }
      if (mono_ok && SortAllocnoOrder(mono_m) == best_order) {
        cand_m = std::move(mono_m);
      } else if (prefer_locked_len && SimScore(SimulateGlobalAlloc(
                                          cand_m, SortAllocnoOrder(cand_m))) > SimScore(best_sim)) {
        // Non-adjacent pairwise pass under locked `sched_reg_live_length`
        // (`sched.c:4915-4947`, `global.c:586-608`).
        for (int pass = 0; pass < m.max_allocno; ++pass) {
          bool pair_changed = false;
          for (int i = 0; i < m.max_allocno; ++i) {
            const int u = best_order[i];
            int pri_u = ComputeAllocnoPriority(
                cand_m.allocno_n_refs[u], cand_m.allocno_live_length[u], cand_m.allocno_size[u]);
            for (int j = i + 1; j < m.max_allocno; ++j) {
              const int v = best_order[j];
              const int pri_v = ComputeAllocnoPriority(
                  cand_m.allocno_n_refs[v], cand_m.allocno_live_length[v], cand_m.allocno_size[v]);
              const int needed_gap = (u > v) ? 1 : 0;
              if (pri_u >= pri_v + needed_gap) continue;
              int cand_refs = cand_m.allocno_n_refs[v];
              int cand_len = cand_m.allocno_live_length[v];
              if (!upward_only_refs &&
                  FindBestRefsAndLengthInPriorityRange(
                      m.allocno_n_refs[v], m.allocno_live_length[v], cand_m.allocno_size[v],
                      cand_m.allocno_calls_crossed[v], needs_cs_prof_guard(v), min_density[v],
                      max_density[v], /*min_pri=*/0, pri_u - needed_gap, &cand_refs, &cand_len,
                      lock_refs_for(v, relax_locked_refs),
                      lock_len_for(v, prefer_locked_len, relax_locked_refs),
                      require_even_len_for(v))) {
                cand_m.allocno_n_refs[v] = cand_refs;
                cand_m.allocno_live_length[v] = cand_len;
                pair_changed = true;
                continue;
              }
              cand_refs = cand_m.allocno_n_refs[u];
              cand_len = cand_m.allocno_live_length[u];
              if (FindBestRefsAndLengthInPriorityRange(
                      m.allocno_n_refs[u], m.allocno_live_length[u], cand_m.allocno_size[u],
                      cand_m.allocno_calls_crossed[u], needs_cs_prof_guard(u), min_density[u],
                      max_density[u], pri_v + needed_gap, std::numeric_limits<int>::max(),
                      &cand_refs, &cand_len, lock_refs_for(u, relax_locked_refs),
                      lock_len_for(u, prefer_locked_len, relax_locked_refs),
                      require_even_len_for(u), upward_only_refs)) {
                cand_m.allocno_n_refs[u] = cand_refs;
                cand_m.allocno_live_length[u] = cand_len;
                pri_u =
                    ComputeAllocnoPriority(cand_m.allocno_n_refs[u], cand_m.allocno_live_length[u],
                                           cand_m.allocno_size[u]);
                pair_changed = true;
              }
            }
          }
          if (!pair_changed || SimScore(SimulateGlobalAlloc(cand_m, SortAllocnoOrder(cand_m))) <=
                                   SimScore(best_sim)) {
            break;
          }
        }
      }
    }
    return cand_m;
  };

  auto mutates_cfg_sched_len = [&](const GlobalAllocModel& cand_m) {
    for (int a = 0; a < m.max_allocno; ++a) {
      if (m.allocno_live_length[a] > 0 && has_cfg_sched_live_length(a) &&
          cand_m.allocno_live_length[a] != m.allocno_live_length[a]) {
        return true;
      }
    }
    return false;
  };
  auto achieves_best_sim = [&](const GlobalAllocModel& cand_m) {
    return SimScore(SimulateGlobalAlloc(cand_m, SortAllocnoOrder(cand_m))) <= SimScore(best_sim);
  };
  auto preserves_local_and_equiv = [&](const GlobalAllocModel& cand_m) {
    absl::btree_map<int, int> modified_locked_refs;
    for (int a = 0; a < m.max_allocno; ++a) {
      if (cand_m.allocno_n_refs[a] != m.allocno_n_refs[a]) {
        const int regno = m.allocno_reg[a];
        if (crosses_equiv_two_refs(regno, m.allocno_n_refs[a], cand_m.allocno_n_refs[a])) {
          return false;
        }
        if (lock_allocno_refs[a]) {
          modified_locked_refs[regno] = cand_m.allocno_n_refs[a];
        }
      }
    }
    return PreservesLocalBlockAllocForModifiedRefs(
        *out, liveness_cfg, mips_cfg, live_at_any_block_start, pseudo_summaries, pseudo_modes,
        float_pseudo_reg_classes, parsed_cache, modified_locked_refs);
  };

  // Prefer strictly non-decreasing `reg_n_refs` (`new_refs >= orig_refs`),
  // matching `flow.c` + `combine.c` (`combine` never decrements live
  // `reg_n_refs[r]`), falling back to unrestricted adjustments only when an
  // upper cap (`max_density` / `CALLER_SAVE_PROFITABLE`) prevents raising `u`.
  GlobalAllocModel work_m = solve_general_with_policy(
      mips_cfg.runs_sched1, /*relax_locked_refs=*/false, /*upward_only_refs=*/true);
  if (mips_cfg.runs_sched1 && (!achieves_best_sim(work_m) || mutates_cfg_sched_len(work_m))) {
    GlobalAllocModel up_relaxed = solve_general_with_policy(
        /*prefer_locked_len=*/true, /*relax_locked_refs=*/true, /*upward_only_refs=*/true);
    if (!mutates_cfg_sched_len(up_relaxed) && achieves_best_sim(up_relaxed) &&
        preserves_local_and_equiv(up_relaxed)) {
      work_m = std::move(up_relaxed);
    }
  }
  if (!achieves_best_sim(work_m) || (mips_cfg.runs_sched1 && mutates_cfg_sched_len(work_m))) {
    work_m = solve_general_with_policy(mips_cfg.runs_sched1, /*relax_locked_refs=*/false,
                                       /*upward_only_refs=*/false);
  }
  if (mips_cfg.runs_sched1 && (!achieves_best_sim(work_m) || mutates_cfg_sched_len(work_m))) {
    GlobalAllocModel sched1_safe_m = solve_general_with_policy(
        /*prefer_locked_len=*/true, /*relax_locked_refs=*/true, /*upward_only_refs=*/false);
    if (!mutates_cfg_sched_len(sched1_safe_m) && achieves_best_sim(sched1_safe_m) &&
        preserves_local_and_equiv(sched1_safe_m)) {
      work_m = std::move(sched1_safe_m);
    }
    if (!achieves_best_sim(work_m) || mutates_cfg_sched_len(work_m)) {
      GlobalAllocModel lower_m = m;
      bool any_lowered = false;
      for (int i = 0; i < m.max_allocno; ++i) {
        const int u = best_order[i];
        const int pri_u = ComputeAllocnoPriority(
            lower_m.allocno_n_refs[u], lower_m.allocno_live_length[u], lower_m.allocno_size[u]);
        for (int j = i + 1; j < m.max_allocno; ++j) {
          const int v = best_order[j];
          const int pri_v = ComputeAllocnoPriority(
              lower_m.allocno_n_refs[v], lower_m.allocno_live_length[v], lower_m.allocno_size[v]);
          const int needed_gap = (u > v) ? 1 : 0;
          if (pri_u >= pri_v + needed_gap) continue;
          if (lower_m.allocno_live_length[v] <= 0 || !has_cfg_sched_live_length(v)) continue;
          const int regno_v = m.allocno_reg[v];
          int cand_refs = lower_m.allocno_n_refs[v];
          int cand_len = lower_m.allocno_live_length[v];
          bool found_lower =
              FindBestRefsAndLengthInPriorityRange(
                  m.allocno_n_refs[v], m.allocno_live_length[v], lower_m.allocno_size[v],
                  lower_m.allocno_calls_crossed[v], needs_cs_prof_guard(v), min_density[v],
                  max_density[v], /*min_pri=*/0, pri_u - needed_gap, &cand_refs, &cand_len,
                  /*lock_refs=*/false, /*lock_len=*/true, require_even_len_for(v)) &&
              cand_len == lower_m.allocno_live_length[v] && cand_refs < lower_m.allocno_n_refs[v];
          if (found_lower && crosses_equiv_two_refs(regno_v, m.allocno_n_refs[v], cand_refs)) {
            found_lower = false;
            if (cand_refs == 2 && m.allocno_n_refs[v] > 2) {
              int alt_refs = lower_m.allocno_n_refs[v];
              int alt_len = lower_m.allocno_live_length[v];
              if (FindBestRefsAndLengthInPriorityRange(
                      m.allocno_n_refs[v], m.allocno_live_length[v], lower_m.allocno_size[v],
                      lower_m.allocno_calls_crossed[v], needs_cs_prof_guard(v), min_density[v],
                      max_density[v], /*min_pri=*/0, /*max_pri=*/0, &alt_refs, &alt_len,
                      /*lock_refs=*/false, /*lock_len=*/true, require_even_len_for(v)) &&
                  alt_len == lower_m.allocno_live_length[v] &&
                  alt_refs < lower_m.allocno_n_refs[v] &&
                  !crosses_equiv_two_refs(regno_v, m.allocno_n_refs[v], alt_refs)) {
                cand_refs = alt_refs;
                cand_len = alt_len;
                found_lower = true;
              }
            }
          }
          if (found_lower) {
            lower_m.allocno_n_refs[v] = cand_refs;
            any_lowered = true;
          }
        }
      }
      if (any_lowered && !mutates_cfg_sched_len(lower_m) &&
          SimScore(SimulateGlobalAlloc(lower_m, SortAllocnoOrder(lower_m))) <= SimScore(best_sim) &&
          preserves_local_and_equiv(lower_m)) {
        for (int a = 0; a < m.max_allocno; ++a) {
          if (lower_m.allocno_n_refs[a] != m.allocno_n_refs[a]) {
            out->sideband.reg_n_refs[m.allocno_reg[a]] = lower_m.allocno_n_refs[a];
          }
        }
        return;
      }
    }
  }
  if (mips_cfg.runs_sched1 && !achieves_best_sim(work_m)) {
    work_m = solve_general_with_policy(/*prefer_locked_len=*/false, /*relax_locked_refs=*/false,
                                       /*upward_only_refs=*/false);
  }

  const std::vector<int> work_order = SortAllocnoOrder(work_m);
  if (work_order == best_order || (mips_cfg.runs_sched1 && !mutates_cfg_sched_len(work_m))) {
    const SimResult work_sim = SimulateGlobalAlloc(work_m, work_order);
    if (SimScore(work_sim) <= SimScore(best_sim)) {
      RevertIncidentalGlobalAllocRefBumpsAndCommit(
          m, liveness_cfg, mips_cfg, live_at_any_block_start, pseudo_summaries, pseudo_modes,
          float_pseudo_reg_classes, parsed_cache, lock_allocno_refs, work_sim, &work_m, out);
    }
  }
}

// Reconciles `out->sideband.reg_n_refs` / `out->sideband.reg_live_length`
// against `greg_cfg.sideband.reg_renumber` whenever post-`combine` /
// fresh-pseudo priority ordering causes `global_alloc`'s `allocno_compare`
// sort order to diverge from the target hard-register assignment. Returns true
// iff `out` was modified.
bool ReconcileGlobalAllocPriorities(
    RtlControlFlowGraph* out, const RtlControlFlowGraph& liveness_cfg,
    const RtlControlFlowGraph& greg_cfg, const MipsTargetConfig& mips_cfg,
    const absl::btree_set<int>& live_at_any_block_start,
    const absl::btree_map<int, PseudoLivenessSummary>& pseudo_summaries,
    const absl::btree_map<int, RegModeInfo>& pseudo_modes,
    const absl::btree_map<int, PseudoRegClassChoice>& float_pseudo_reg_classes,
    const HardRegSet& scratch_hard_regs, const ParsedGlobalAllocCfg* parsed_cache = nullptr,
    const GlobalAllocModel* prebuilt_m = nullptr, const SimResult* prebuilt_sim = nullptr,
    bool require_exact_zero = false) {
  GlobalAllocModel m =
      (prebuilt_m != nullptr)
          ? *prebuilt_m
          : BuildGlobalAllocModel(*out, liveness_cfg, greg_cfg, mips_cfg, pseudo_summaries,
                                  pseudo_modes, float_pseudo_reg_classes, scratch_hard_regs,
                                  parsed_cache);
  if (m.max_allocno == 0) {
    return false;
  }
  const std::vector<int> orig_allocno_n_refs = m.allocno_n_refs;
  const std::vector<int> orig_allocno_live_length = m.allocno_live_length;
  const absl::btree_set<int> equiv_doubled_pseudos =
      CollectRegEquivDoubledPseudos(*out, parsed_cache);
  std::vector<bool> lock_allocno_refs;
  std::vector<double> min_density;
  std::vector<double> max_density;
  ComputeGlobalAllocDensityCapsAndCallerSaveFloor(out, mips_cfg, live_at_any_block_start,
                                                  pseudo_summaries, equiv_doubled_pseudos, &m,
                                                  &lock_allocno_refs, &min_density, &max_density);
  const bool caps_changed_model = (m.allocno_n_refs != orig_allocno_n_refs ||
                                   m.allocno_live_length != orig_allocno_live_length);

  const std::vector<int> initial_order = SortAllocnoOrder(m);
  const SimResult init_sim = (!caps_changed_model && prebuilt_sim != nullptr)
                                 ? *prebuilt_sim
                                 : SimulateGlobalAlloc(m, initial_order);
  if (!HasAnyMismatch(init_sim) || m.max_allocno <= 1) {
    return caps_changed_model;
  }

  const GlobalAllocOrderSearchResult search =
      SearchBestGlobalAllocOrder(m, initial_order, init_sim, require_exact_zero);
  if (SimScore(search.best_sim) >= SimScore(init_sim)) {
    return caps_changed_model;
  }
  RealizeGlobalAllocOrder(m, liveness_cfg, mips_cfg, live_at_any_block_start, pseudo_summaries,
                          pseudo_modes, float_pseudo_reg_classes, parsed_cache,
                          equiv_doubled_pseudos, lock_allocno_refs, min_density, max_density,
                          search, out);
  return true;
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
int CountStupidAllocMismatches(const RtlControlFlowGraph& cfg, const MipsTargetConfig& mips_cfg,
                               absl::btree_map<int, int>* sim_hr_out = nullptr) {
  if (sim_hr_out != nullptr) {
    sim_hr_out->clear();
  }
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
  if (pseudos.empty()) {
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
    if (sim_hr_out != nullptr) {
      (*sim_hr_out)[p] = got;
    }
    if (got != target_hr) {
      ++mismatches;
    }
  }
  return mismatches;
}

void ApplyPseudoRegnoRemap(const absl::btree_map<int, int>& remap,
                           std::vector<std::vector<RtlPatternAndNotes>>* parsed_blocks,
                           std::optional<RtlPatternAndNotes>* epilogue_delay_pn,
                           RtlControlFlowGraph* cfg) {
  auto rewrite_reg = [&](RtlExpr& reg) {
    if (reg.IsPseudoReg()) {
      if (const auto it = remap.find(reg.RegNo()); it != remap.end()) {
        reg.SetRegNo(it->second);
      }
    }
  };
  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    RtlBasicBlock& blk = cfg->rpo_blocks[b];
    for (size_t i = 0; i < (*parsed_blocks)[b].size(); ++i) {
      RtlPatternAndNotes& pn = (*parsed_blocks)[b][i];
      if (pn.pattern.op == RtlOp::kNote) {
        continue;
      }
      pn.RewriteRegs(rewrite_reg);
      blk.instructions[i] = FormatGccPrintRtlPatternAndNotes(
          pn.pattern, pn.reg_notes, pn.bracketed_notes, /*call_fusage=*/{});
    }
    blk.SyncRtlInsnsFromInstructions();
    for (size_t i = 0; i < blk.rtl_insns.size() && i < (*parsed_blocks)[b].size(); ++i) {
      if ((*parsed_blocks)[b][i].has_explicit_call_fusage) {
        blk.rtl_insns[i].has_explicit_call_fusage = true;
        blk.rtl_insns[i].call_fusage = (*parsed_blocks)[b][i].call_fusage;
      }
    }
  }
  if (epilogue_delay_pn != nullptr && epilogue_delay_pn->has_value()) {
    (*epilogue_delay_pn)->RewriteRegs(rewrite_reg);
    cfg->sideband.epilogue_delay_pattern = FormatGccPrintRtlPatternAndNotes(
        (*epilogue_delay_pn)->pattern, (*epilogue_delay_pn)->reg_notes,
        (*epilogue_delay_pn)->bracketed_notes,
        /*call_fusage=*/{});
  }

  auto remap_int_map = [&](auto* m) {
    std::vector<int> keys;
    keys.reserve(m->size());
    for (const auto& [k, _] : *m) {
      keys.push_back(k);
    }
    std::sort(keys.begin(), keys.end());
    std::decay_t<decltype(*m)> next;
    next.reserve(keys.size());
    // Preserve unremapped / self-mapped target entries (e.g. `keep` in a
    // many-to-one `drop -> keep` merge) before remapped sources so hash
    // iteration order never clobbers `keep`'s own sideband entry.
    for (int k : keys) {
      const auto it = remap.find(k);
      if (it == remap.end() || it->second == k) {
        next.emplace(k, m->at(k));
      }
    }
    for (int k : keys) {
      const auto it = remap.find(k);
      if (it != remap.end() && it->second != k) {
        next.try_emplace(it->second, m->at(k));
      }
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
}

bool ParseBlocksForPseudoRemap(const RtlControlFlowGraph& cfg,
                               std::vector<std::vector<RtlPatternAndNotes>>* parsed_blocks,
                               std::optional<RtlPatternAndNotes>* epilogue_delay_pn) {
  parsed_blocks->assign(cfg.rpo_blocks.size(), {});
  for (size_t b = 0; b < cfg.rpo_blocks.size(); ++b) {
    const RtlBasicBlock& blk = cfg.rpo_blocks[b];
    (*parsed_blocks)[b].reserve(blk.instructions.size());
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
      (*parsed_blocks)[b].push_back(std::move(*pn));
    }
  }
  epilogue_delay_pn->reset();
  if (cfg.sideband.epilogue_delay_pattern.has_value() &&
      !cfg.sideband.epilogue_delay_pattern->empty()) {
    if (auto ep = ParsePatternAndNotes(*cfg.sideband.epilogue_delay_pattern); ep.ok()) {
      *epilogue_delay_pn = std::move(*ep);
    }
  }
  return true;
}

bool IsAllocatedPseudoReg(const RtlControlFlowGraph& cfg, int p) {
  const auto it = cfg.sideband.reg_renumber.find(p);
  return p >= kFirstPseudoRegister && it != cfg.sideband.reg_renumber.end() && it->second >= 0 &&
         it->second < kFirstPseudoRegister;
}

bool HasNonIdentityRemap(const absl::btree_map<int, int>& remap) {
  return std::any_of(remap.begin(), remap.end(),
                     [](const auto& kv) { return kv.first != kv.second; });
}

void CollectAllocatedPseudoModesAndBirth(
    const RtlControlFlowGraph& cfg,
    const std::vector<std::vector<RtlPatternAndNotes>>& parsed_blocks,
    const std::optional<RtlPatternAndNotes>& epilogue_delay_pn,
    absl::btree_map<int, RegModeInfo>* pseudo_modes, std::vector<int>* alloc_birth_order,
    absl::btree_set<int>* alloc_seen) {
  auto collect = [&](const RtlExpr& e) {
    e.Visit([&](const RtlExpr& n) {
      if (!n.IsPseudoReg() || !IsAllocatedPseudoReg(cfg, n.RegNo())) return;
      const int p = n.RegNo();
      if (alloc_seen != nullptr && alloc_seen->insert(p).second && alloc_birth_order != nullptr) {
        alloc_birth_order->push_back(p);
      }
      const RegModeInfo info{n.mode, n.raw_mode};
      auto [it, inserted] = pseudo_modes->emplace(p, info);
      if (!inserted && ModeByteSize(info) > ModeByteSize(it->second)) {
        it->second = info;
      }
    });
  };
  for (const auto& blk_pns : parsed_blocks) {
    for (const RtlPatternAndNotes& pn : blk_pns) {
      collect(pn.pattern);
      for (const RtlRegNote& note : pn.reg_notes) collect(note.datum);
      for (const RtlExpr& fu : pn.call_fusage) collect(fu);
    }
  }
  if (epilogue_delay_pn.has_value()) {
    collect(epilogue_delay_pn->pattern);
    for (const RtlRegNote& note : epilogue_delay_pn->reg_notes) collect(note.datum);
  }
}

// Collects all pseudos in `candidate_pseudos` whose hard-register span overlaps
// any Pass-2 `spill_hard_reg` target (`reload1.c:3463-3508`), sorted ascending.
std::vector<int> CollectPass2SpillOverlappingPseudos(
    const RtlControlFlowGraph& cfg, const MipsTargetConfig& mips_cfg,
    const absl::btree_map<int, RegModeInfo>& pseudo_modes,
    const absl::btree_set<int>& candidate_pseudos) {
  auto hard_reg_span = [&](int p) {
    HardRegSet span;
    if (!IsAllocatedPseudoReg(cfg, p)) return span;
    const int hr = cfg.sideband.reg_renumber.at(p);
    const auto mit = pseudo_modes.find(p);
    const RegModeInfo mode = mit != pseudo_modes.end() ? mit->second : RegModeInfo{};
    const int nw = std::max(1, HardRegnoNregs(hr, mode, mips_cfg));
    for (int w = 0; w < nw && hr + w < kFirstPseudoRegister; ++w) {
      span.SetBit(hr + w);
    }
    return span;
  };
  HardRegSet spilled_hard_regs;
  std::vector<int> alloc_spill_pseudos;
  for (const RtlSpillSlotInfo& slot : cfg.sideband.spill_slots) {
    const int p = slot.recovered_pseudo_regno;
    if (IsAllocatedPseudoReg(cfg, p)) {
      spilled_hard_regs.Ior(hard_reg_span(p));
      if (candidate_pseudos.contains(p)) alloc_spill_pseudos.push_back(p);
    }
  }
  if (!spilled_hard_regs.IsEmpty()) {
    for (int p : candidate_pseudos) {
      const HardRegSet span = hard_reg_span(p);
      if ((span.lo & spilled_hard_regs.lo) != 0 ||
          ((span.hi & spilled_hard_regs.hi) & 0xfULL) != 0) {
        alloc_spill_pseudos.push_back(p);
      }
    }
  }
  std::sort(alloc_spill_pseudos.begin(), alloc_spill_pseudos.end());
  alloc_spill_pseudos.erase(std::unique(alloc_spill_pseudos.begin(), alloc_spill_pseudos.end()),
                            alloc_spill_pseudos.end());
  return alloc_spill_pseudos;
}

// Mirrors `global.c:384-402, 586-608` (`allocno_compare` regno tie-breaker
// `return *v1 - *v2`), `local-alloc.c:1598-1696` (`qty_compare_1` /
// `qty_sugg_compare_1`, invariant under pseudo regno bijections), and
// `reload1.c:654-658, 3463-3508`: permutes user pseudo register numbers
// (`>= kMipsFirstUserPseudoRegister`) of allocated global allocnos so
// ascending `regno` order matches `preferred_regno_order`, leaving virtual
// registers `< 72`, Pass-1 unallocated spilled pseudos, local-only pseudos,
// and Pass-2 `spill_hard_reg` ascending order intact.
bool PermuteGlobalAllocnoRegnosToOrder(const MipsTargetConfig& mips_cfg,
                                       const std::vector<int>& preferred_regno_order,
                                       RtlControlFlowGraph* cfg,
                                       absl::btree_map<int, int>* remap_out) {
  if (cfg == nullptr || cfg->rpo_blocks.empty() || preferred_regno_order.size() < 2) {
    return false;
  }
  absl::btree_set<int> pointer_set(cfg->sideband.pointer_regnos.begin(),
                                   cfg->sideband.pointer_regnos.end());
  std::vector<int> movable_order;
  absl::btree_set<int> movable_set;
  for (int p : preferred_regno_order) {
    if (p >= kMipsFirstUserPseudoRegister && IsAllocatedPseudoReg(*cfg, p) &&
        !pointer_set.contains(p) && movable_set.insert(p).second) {
      movable_order.push_back(p);
    }
  }
  if (movable_order.size() < 2) return false;
  std::vector<std::vector<RtlPatternAndNotes>> parsed_blocks;
  std::optional<RtlPatternAndNotes> epilogue_delay_pn;
  if (!ParseBlocksForPseudoRemap(*cfg, &parsed_blocks, &epilogue_delay_pn)) return false;
  absl::btree_map<int, RegModeInfo> pseudo_modes;
  CollectAllocatedPseudoModesAndBirth(*cfg, parsed_blocks, epilogue_delay_pn, &pseudo_modes,
                                      nullptr, nullptr);
  auto build_remap = [](const std::vector<int>& order, const absl::btree_set<int>& id_set) {
    absl::btree_map<int, int> out;
    std::vector<int> sorted_ids(id_set.begin(), id_set.end());
    for (size_t i = 0; i < order.size(); ++i) out[order[i]] = sorted_ids[i];
    return out;
  };
  absl::btree_map<int, int> remap = build_remap(movable_order, movable_set);
  const std::vector<int> alloc_spill_pseudos =
      CollectPass2SpillOverlappingPseudos(*cfg, mips_cfg, pseudo_modes, movable_set);
  bool spill_order_inverted = false;
  for (size_t i = 1; i < alloc_spill_pseudos.size(); ++i) {
    if (remap[alloc_spill_pseudos[i]] <= remap[alloc_spill_pseudos[i - 1]]) {
      spill_order_inverted = true;
      break;
    }
  }
  if (spill_order_inverted) {
    absl::btree_set<int> pinned(alloc_spill_pseudos.begin(), alloc_spill_pseudos.end());
    movable_order.erase(std::remove_if(movable_order.begin(), movable_order.end(),
                                       [&](int p) { return pinned.contains(p); }),
                        movable_order.end());
    for (int p : pinned) movable_set.erase(p);
    if (movable_order.size() < 2) return false;
    remap = build_remap(movable_order, movable_set);
  }
  if (!HasNonIdentityRemap(remap)) return false;
  ApplyPseudoRegnoRemap(remap, &parsed_blocks, &epilogue_delay_pn, cfg);
  if (remap_out != nullptr) *remap_out = std::move(remap);
  return true;
}

// Mirrors `emit-rtl.c:515-518` (`gen_reg_rtx`), `global.c:586-608`
// (`allocno_compare` regno tie-breaker), and `reload1.c:657-658, 3463-3508`:
// alpha-renames ONLY hard-register-allocated pseudos into strict RPO birth
// order (leaving all Pass-1 unallocated spilled pseudos untouched and
// preserving ascending order among all allocated pseudos whose hard-reg spans
// overlap any Pass-2 spilled hard register).
bool CanonicalizeAllocatedPseudoBirthOrder(const MipsTargetConfig& mips_cfg,
                                           RtlControlFlowGraph* cfg,
                                           absl::btree_map<int, int>* remap_out = nullptr) {
  if (cfg == nullptr || cfg->rpo_blocks.empty()) return false;
  std::vector<std::vector<RtlPatternAndNotes>> parsed_blocks;
  std::optional<RtlPatternAndNotes> epilogue_delay_pn;
  if (!ParseBlocksForPseudoRemap(*cfg, &parsed_blocks, &epilogue_delay_pn)) return false;
  std::vector<int> alloc_birth_order;
  absl::btree_set<int> alloc_seen;
  absl::btree_map<int, RegModeInfo> pseudo_modes;
  CollectAllocatedPseudoModesAndBirth(*cfg, parsed_blocks, epilogue_delay_pn, &pseudo_modes,
                                      &alloc_birth_order, &alloc_seen);
  if (alloc_birth_order.size() < 2) return false;
  std::vector<int> sorted_alloc_ids(alloc_seen.begin(), alloc_seen.end());
  absl::btree_map<int, int> remap;
  for (size_t i = 0; i < sorted_alloc_ids.size(); ++i) {
    remap[alloc_birth_order[i]] = sorted_alloc_ids[i];
  }
  if (!HasNonIdentityRemap(remap)) return false;
  const std::vector<int> alloc_spill_pseudos =
      CollectPass2SpillOverlappingPseudos(*cfg, mips_cfg, pseudo_modes, alloc_seen);
  for (size_t i = 1; i < alloc_spill_pseudos.size(); ++i) {
    if (remap[alloc_spill_pseudos[i]] <= remap[alloc_spill_pseudos[i - 1]]) return false;
  }
  ApplyPseudoRegnoRemap(remap, &parsed_blocks, &epilogue_delay_pn, cfg);
  if (remap_out != nullptr) *remap_out = std::move(remap);
  return true;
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
  std::vector<std::vector<RtlPatternAndNotes>> parsed_blocks;
  std::optional<RtlPatternAndNotes> epilogue_delay_pn;
  if (!ParseBlocksForPseudoRemap(*cfg, &parsed_blocks, &epilogue_delay_pn)) {
    return false;
  }
  absl::btree_set<int> pseudos;
  auto collect = [&](const RtlExpr& e) {
    e.Visit([&](const RtlExpr& n) {
      if (n.IsPseudoReg()) pseudos.insert(n.RegNo());
    });
  };
  for (const auto& blk_pns : parsed_blocks) {
    for (const RtlPatternAndNotes& pn : blk_pns) {
      collect(pn.pattern);
      for (const RtlRegNote& note : pn.reg_notes) collect(note.datum);
      for (const RtlExpr& fu : pn.call_fusage) collect(fu);
    }
  }
  if (epilogue_delay_pn.has_value()) {
    collect(epilogue_delay_pn->pattern);
    for (const RtlRegNote& note : epilogue_delay_pn->reg_notes) collect(note.datum);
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
  ApplyPseudoRegnoRemap(remap, &parsed_blocks, &epilogue_delay_pn, cfg);
  return true;
}

// Mirrors `stupid.c:114-239, 287-306, 353-396` (`stupid_life_analysis` /
// `stupid_reg_compare` / `stupid_find_reg`): when a multi-def `-O0` pseudo
// (such as a `reg/v` user variable) is split by `InvertAlterReg` into disjoint
// webs allocated to the same hard register `hr`, shrinking its linear SUID
// span `[reg_where_born, reg_where_dead)` lowers its `stupid_reg_compare`
// priority and allows a medium-span pseudo to steal `hr`. Greedily coalesce
// disjoint same-`hr`, same-mode, same-flag non-`REG_EQUIV` pseudos across
// `hr`-free gaps whenever coalescing strictly reduces
// `CountStupidAllocMismatches`.
bool CoalesceO0DisjointSameHardRegPseudos(const MipsTargetConfig& mips_cfg,
                                          RtlControlFlowGraph* cfg) {
  if (cfg == nullptr || cfg->rpo_blocks.empty()) {
    return false;
  }
  absl::btree_map<int, int> cur_sim_hr;
  int cur_mismatches = CountStupidAllocMismatches(*cfg, mips_cfg, &cur_sim_hr);
  if (cur_mismatches <= 0) {
    return false;
  }
  const HardRegSet call_used_regs = CallUsedRegSet(mips_cfg);
  bool changed_any = false;

  for (int iter = 0; iter < 16 && cur_mismatches > 0; ++iter) {
    std::vector<std::vector<RtlPatternAndNotes>> parsed_blocks(cfg->rpo_blocks.size());
    for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
      const RtlBasicBlock& blk = cfg->rpo_blocks[b];
      parsed_blocks[b].reserve(blk.instructions.size());
      for (size_t i = 0; i < blk.instructions.size(); ++i) {
        auto pn = ParsePatternAndNotes(blk.instructions[i]);
        if (!pn.ok()) {
          return changed_any;
        }
        if (i < blk.rtl_insns.size() && blk.rtl_insns[i].has_explicit_call_fusage &&
            !pn->has_explicit_call_fusage) {
          pn->has_explicit_call_fusage = true;
          pn->call_fusage = blk.rtl_insns[i].call_fusage;
        }
        parsed_blocks[b].push_back(std::move(*pn));
      }
    }
    std::optional<RtlPatternAndNotes> epilogue_delay_pn;
    if (cfg->sideband.epilogue_delay_pattern.has_value() &&
        !cfg->sideband.epilogue_delay_pattern->empty()) {
      if (auto ep = ParsePatternAndNotes(*cfg->sideband.epilogue_delay_pattern); ep.ok()) {
        epilogue_delay_pn = std::move(*ep);
      }
    }

    absl::btree_set<int> spill_slot_pseudos;
    for (const RtlSpillSlotInfo& slot : cfg->sideband.spill_slots) {
      spill_slot_pseudos.insert(slot.recovered_pseudo_regno);
    }
    struct O0PseudoSpan {
      int hr = -1;
      int nw = 1;
      int min_suid = std::numeric_limits<int>::max();
      int max_suid = -1;
      RegModeInfo mode;
      bool has_shape = false;
      bool uniform_shape = true;
      RtlFlags flags;
      bool has_reg_equiv = false;
      bool has_non_clobber = false;
    };
    absl::btree_map<int, O0PseudoSpan> pseudo_spans;
    std::vector<int> call_suids;
    std::array<std::vector<int>, kFirstPseudoRegister> explicit_hr_suids{};
    int linear_suid = 0;

    for (size_t b = 0; b < parsed_blocks.size(); ++b) {
      for (const RtlPatternAndNotes& pn : parsed_blocks[b]) {
        if (pn.pattern.op == RtlOp::kNote) {
          continue;
        }
        ++linear_suid;
        if (pn.has_explicit_call_fusage || IsCallPattern(pn.pattern)) {
          call_suids.push_back(linear_suid);
        }
        bool has_equiv_note = false;
        for (const RtlRegNote& note : pn.reg_notes) {
          if (note.kind == RtlMachineMode::kRegEquiv) {
            has_equiv_note = true;
            break;
          }
        }
        auto visit = [&](const auto& self, const RtlExpr& e, bool in_clobber) -> void {
          if (e.op == RtlOp::kClobber && !e.children.empty()) {
            self(self, e.children[0], /*in_clobber=*/true);
            return;
          }
          if (e.op == RtlOp::kReg && !e.IsArgPointerReg()) {
            const int r = e.RegNo();
            if (r >= 0 && r < kFirstPseudoRegister) {
              const int nw = std::max(1, HardRegnoNregs(r, {e.mode, e.raw_mode}, mips_cfg));
              for (int w = 0; w < nw && r + w < kFirstPseudoRegister; ++w) {
                explicit_hr_suids[r + w].push_back(linear_suid);
              }
              return;
            }
            if (r >= kFirstPseudoRegister) {
              O0PseudoSpan& sp = pseudo_spans[r];
              sp.min_suid = std::min(sp.min_suid, linear_suid);
              sp.max_suid = std::max(sp.max_suid, linear_suid);
              sp.has_non_clobber |= !in_clobber;
              if (!sp.has_shape) {
                sp.has_shape = true;
                sp.mode = RegModeInfo{e.mode, e.raw_mode};
                sp.flags = e.flags;
              } else if (sp.mode.mode != e.mode || sp.mode.raw_mode != e.raw_mode ||
                         sp.flags != e.flags) {
                sp.uniform_shape = false;
              }
            }
            return;
          }
          for (const RtlExpr& ch : e.children) {
            self(self, ch, in_clobber);
          }
        };
        visit(visit, pn.pattern, /*in_clobber=*/false);
        for (const RtlExpr& fu : pn.call_fusage) {
          visit(visit, fu, /*in_clobber=*/false);
        }
        if (has_equiv_note && pn.pattern.op == RtlOp::kSet && pn.pattern.children.size() == 2 &&
            pn.pattern.children[0].IsPseudoReg()) {
          pseudo_spans[pn.pattern.children[0].RegNo()].has_reg_equiv = true;
        }
      }
    }

    using GroupKey = std::tuple<int, RtlMachineMode, std::string, bool, bool, bool, bool, bool>;
    absl::btree_map<GroupKey, std::vector<int>> groups;
    std::array<std::vector<std::tuple<int, int, int>>, kFirstPseudoRegister> pseudo_word_spans{};
    for (auto& [p, sp] : pseudo_spans) {
      const auto rit = cfg->sideband.reg_renumber.find(p);
      if (rit == cfg->sideband.reg_renumber.end() || rit->second < 0 ||
          rit->second >= kFirstPseudoRegister) {
        continue;
      }
      sp.hr = rit->second;
      sp.nw = std::max(1, HardRegnoNregs(sp.hr, sp.mode, mips_cfg));
      for (int w = 0; w < sp.nw && sp.hr + w < kFirstPseudoRegister; ++w) {
        pseudo_word_spans[sp.hr + w].emplace_back(p, sp.min_suid, sp.max_suid);
      }
      if (!sp.has_shape || !sp.uniform_shape || sp.has_reg_equiv || !sp.has_non_clobber ||
          spill_slot_pseudos.contains(p)) {
        continue;
      }
      groups[GroupKey{sp.hr, sp.mode.mode, sp.mode.raw_mode, sp.flags.in_struct, sp.flags.volatil,
                      sp.flags.unchanging, sp.flags.integrated, sp.flags.frame_related}]
          .push_back(p);
    }

    bool improved_this_iter = false;
    for (auto& [key, members] : groups) {
      if (members.size() < 2) {
        continue;
      }
      std::sort(members.begin(), members.end(), [&](int a, int b) {
        const auto& sa = pseudo_spans.at(a);
        const auto& sb = pseudo_spans.at(b);
        if (sa.min_suid != sb.min_suid) {
          return sa.min_suid < sb.min_suid;
        }
        return a < b;
      });
      for (size_t i = 0; i < members.size() && !improved_this_iter; ++i) {
        const int p1 = members[i];
        const O0PseudoSpan& s1 = pseudo_spans.at(p1);
        for (size_t j = i + 1; j < members.size() && !improved_this_iter; ++j) {
          const int p2 = members[j];
          const O0PseudoSpan& s2 = pseudo_spans.at(p2);
          if (s1.max_suid > s2.min_suid) {
            continue;
          }
          bool gap_clear = true;
          for (int w = 0; w < s1.nw && s1.hr + w < kFirstPseudoRegister && gap_clear; ++w) {
            const int hw = s1.hr + w;
            if (call_used_regs.TestBit(hw)) {
              const auto cit = std::lower_bound(call_suids.begin(), call_suids.end(), s1.min_suid);
              if (cit != call_suids.end() && *cit < s2.max_suid) {
                gap_clear = false;
                break;
              }
            }
            const auto& exp_s = explicit_hr_suids[hw];
            const auto eit = std::upper_bound(exp_s.begin(), exp_s.end(), s1.max_suid);
            if (eit != exp_s.end() && *eit < s2.min_suid) {
              gap_clear = false;
              break;
            }
            for (const auto& [q, q_min, q_max] : pseudo_word_spans[hw]) {
              if (q == p1 || q == p2) {
                continue;
              }
              if (q_min < s2.min_suid && s1.max_suid < q_max) {
                gap_clear = false;
                break;
              }
            }
          }
          if (!gap_clear) {
            continue;
          }
          RtlControlFlowGraph cand = *cfg;
          std::vector<std::vector<RtlPatternAndNotes>> cand_parsed = parsed_blocks;
          std::optional<RtlPatternAndNotes> cand_ep = epilogue_delay_pn;
          const int keep = std::min(p1, p2);
          const int drop = std::max(p1, p2);
          absl::btree_map<int, int> remap{{drop, keep}};
          ApplyPseudoRegnoRemap(remap, &cand_parsed, &cand_ep, &cand);
          absl::btree_map<int, int> cand_sim_hr;
          const int cand_mismatches = CountStupidAllocMismatches(cand, mips_cfg, &cand_sim_hr);
          const auto p1_it = cur_sim_hr.find(p1);
          const auto p2_it = cur_sim_hr.find(p2);
          const auto keep_it = cand_sim_hr.find(keep);
          const bool p1_mismatched = (p1_it == cur_sim_hr.end() || p1_it->second != s1.hr);
          const bool p2_mismatched = (p2_it == cur_sim_hr.end() || p2_it->second != s2.hr);
          const bool keep_mismatched = (keep_it == cand_sim_hr.end() || keep_it->second != s1.hr);
          // Reject cardinality-only mismatch drops where collapsing two
          // mismatching pseudos into one still-mismatching `keep` lowers the
          // count by 1 without fixing `keep` or strictly reducing non-collapsed
          // mismatches.
          const bool genuine_drop = cand_mismatches < cur_mismatches &&
                                    (!p1_mismatched || !p2_mismatched || !keep_mismatched ||
                                     cand_mismatches < cur_mismatches - 1);
          if (genuine_drop) {
            *cfg = std::move(cand);
            cur_mismatches = cand_mismatches;
            cur_sim_hr = std::move(cand_sim_hr);
            changed_any = true;
            improved_this_iter = true;
          }
        }
      }
      if (improved_this_iter) {
        break;
      }
    }
    if (!improved_this_iter) {
      break;
    }
  }
  return changed_any;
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
  int cur_mismatches = CountStupidAllocMismatches(out, mips_cfg);
  if (cur_mismatches > 0) {
    RtlControlFlowGraph cand = out;
    if (CanonicalizeO0StupidTieBreakOrder(&cand)) {
      const int cand_mismatches = CountStupidAllocMismatches(cand, mips_cfg);
      if (cand_mismatches < cur_mismatches) {
        out = std::move(cand);
        cur_mismatches = cand_mismatches;
      }
    }
  }
  if (cur_mismatches > 0 && CoalesceO0DisjointSameHardRegPseudos(mips_cfg, &out)) {
    cur_mismatches = CountStupidAllocMismatches(out, mips_cfg);
    if (cur_mismatches > 0) {
      RtlControlFlowGraph cand = out;
      if (CanonicalizeO0StupidTieBreakOrder(&cand) &&
          CountStupidAllocMismatches(cand, mips_cfg) < cur_mismatches) {
        out = std::move(cand);
      }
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
    absl::btree_set<int>* atomicity_erased_pseudos,
    const ParsedGlobalAllocCfg* parsed_cache = nullptr) {
  for (size_t b = 0; b < dst_out->rpo_blocks.size(); ++b) {
    const std::vector<RtlPatternAndNotes>* pre_parsed = PreParsedOutBlock(parsed_cache, b);
    if (pre_parsed != nullptr && pre_parsed->size() != dst_out->rpo_blocks[b].instructions.size()) {
      pre_parsed = nullptr;
    }
    std::optional<LocalBlockAllocModel> model = BuildSingleBlockLocalAllocModel(
        b, dst_out, liveness_cfg, mips_cfg, live_at_any_block_start, pseudo_summaries, pseudo_modes,
        float_pseudo_reg_classes, /*bump_caller_saves_refs=*/false,
        /*include_scratch_only_blocks=*/false, /*unclosed_qty_pseudos_out=*/nullptr, pre_parsed);
    if (!model.has_value()) {
      continue;
    }
    auto erase_qty_pseudos = [&](const LocalBlockQty& qty) {
      for (int p : qty.member_regs) {
        if (atomicity_erased_pseudos != nullptr) {
          if (auto ren_it = dst_out->sideband.reg_renumber.find(p);
              ren_it != dst_out->sideband.reg_renumber.end() && ren_it->second >= 0 &&
              ren_it->second < kFirstPseudoRegister) {
            atomicity_erased_pseudos->insert(p);
          }
        }
        dst_out->sideband.reg_renumber.erase(p);
      }
    };
    struct ValidLocalQtySpan {
      size_t qty_idx = 0;
      int base_hr = -1, nregs = 0, birth = -1, death = -1;
      bool is_widened_multiword = false;
    };
    std::vector<ValidLocalQtySpan> valid_spans;
    for (size_t qi = 0; qi < model->qtys.size(); ++qi) {
      const LocalBlockQty& q = model->qtys[qi];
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
      int nregs = 0;
      if (!invalid_local_qty && base_hr >= 0) {
        if (base_hr >= kFirstPseudoRegister || !HardRegnoModeOk(base_hr, q.mode, mips_cfg)) {
          invalid_local_qty = true;
        } else {
          HardRegSet allowed_cls = RegClassContents(q.min_class);
          allowed_cls.Ior(RegClassContents(q.alt_class));
          nregs = HardRegnoNregs(base_hr, q.mode, mips_cfg);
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
        erase_qty_pseudos(q);
      } else if (base_hr >= 0 && nregs > 0 && q.birth >= 0 && q.death > q.birth) {
        valid_spans.push_back(ValidLocalQtySpan{
            .qty_idx = qi,
            .base_hr = base_hr,
            .nregs = nregs,
            .birth = q.birth,
            .death = q.death,
            .is_widened_multiword = (q.member_regs.size() >= 2 && nregs > 1),
        });
      }
    }
    // Mirrors `local-alloc.c:1317-1352, 2073-2217` + `global.c:917-988`: a
    // `REG_NO_CONFLICT`-combined multi-word local qty occupies all of its hard
    // reg words across `[birth, death)`, so any overlapping single-word pseudo
    // in that span was left unallocated by `block_alloc` for `global_alloc`.
    for (const ValidLocalQtySpan& other : valid_spans) {
      if (other.is_widened_multiword || other.nregs != 1) continue;
      const bool overlaps_widened =
          std::any_of(valid_spans.begin(), valid_spans.end(), [&](const ValidLocalQtySpan& w) {
            return w.is_widened_multiword && other.birth < w.death && w.birth < other.death &&
                   other.base_hr >= w.base_hr && other.base_hr < w.base_hr + w.nregs;
          });
      if (overlaps_widened) erase_qty_pseudos(model->qtys[other.qty_idx]);
    }
  }
}

bool RestoreLocalReloadHardRegUseOrder(const LocalBlockAllocModel& orig_m, int target_mismatches,
                                       const std::array<bool, 2>& class_exhausted,
                                       const std::array<bool, 2>& strict_reload_order,
                                       const std::array<int, kFirstPseudoRegister>& other_uses,
                                       LocalBlockAllocModel* work_m);

// Computes an exact order-invariant lower bound on `SimulateLocalBlockAlloc`
// mismatches across all priority orderings and `qty_n_refs` choices
// (`local-alloc.c:2073-2217` `find_free_reg`).
int ComputeUnavoidableLocalBlockMismatches(const LocalBlockAllocModel& m) {
  int unavoidable = 0;
  for (size_t q = 0; q < m.qtys.size(); ++q) {
    const auto& qi = m.qtys[q];
    if (qi.first_reg < kFirstPseudoRegister || qi.member_regs.empty()) {
      continue;
    }
    int mis_if_unalloc = 0;
    for (int mr : qi.member_regs) {
      if (m.target_hr_by_pseudo.at(mr) != -1) {
        ++mis_if_unalloc;
      }
    }
    int min_q_mis = mis_if_unalloc;
    if (qi.birth < 0 || qi.birth > qi.death) {
      unavoidable += min_q_mis;
      continue;
    }
    HardRegSet base_used = (qi.calls_crossed == 0)
                               ? m.fixed_regs
                               : (m.mips_cfg.caller_saves ? m.call_fixed_regs : m.call_used_regs);
    const int hi_idx = std::min(qi.death, static_cast<int>(m.base_regs_live_at.size()));
    for (int ins = qi.birth; ins < hi_idx; ++ins) {
      base_used.Ior(m.base_regs_live_at[ins]);
    }
    base_used.SetBit(kArgPointerRegnum);
    base_used.SetBit(kFramePointerRegnum);
    const HardRegSet min_cls_regs = RegClassContents(qi.min_class);
    const HardRegSet alt_cls_regs =
        (qi.alt_class != MipsRegClass::kNoRegs) ? RegClassContents(qi.alt_class) : HardRegSet{};
    auto can_pick_base = [&](int r) {
      if (r < 0 || r >= kFirstPseudoRegister || !HardRegnoModeOk(r, qi.mode, m.mips_cfg)) {
        return false;
      }
      const int size1 = HardRegnoNregs(r, qi.mode, m.mips_cfg);
      bool fits_min = true;
      bool fits_alt = (qi.alt_class != MipsRegClass::kNoRegs);
      for (int j = 0; j < size1; ++j) {
        if (r + j >= kFirstPseudoRegister || base_used.TestBit(r + j)) {
          return false;
        }
        if (!min_cls_regs.TestBit(r + j)) {
          fits_min = false;
        }
        if (fits_alt && !alt_cls_regs.TestBit(r + j)) {
          fits_alt = false;
        }
      }
      return fits_min || fits_alt;
    };
    for (size_t k = 0; k < qi.member_regs.size(); ++k) {
      const int thr = m.target_hr_by_pseudo.at(qi.member_regs[k]);
      if (thr < 0) {
        continue;
      }
      const int cand_r = thr - qi.member_offsets[k];
      if (!can_pick_base(cand_r)) {
        continue;
      }
      int mis = 0;
      for (size_t j = 0; j < qi.member_regs.size(); ++j) {
        if (m.target_hr_by_pseudo.at(qi.member_regs[j]) != cand_r + qi.member_offsets[j]) {
          ++mis;
        }
      }
      min_q_mis = std::min(min_q_mis, mis);
      if (min_q_mis == 0) {
        break;
      }
    }
    unavoidable += min_q_mis;
  }
  return unavoidable;
}

void ReconcileSingleBlockLocalPriorities(
    size_t b, RtlControlFlowGraph* dst_out, const RtlControlFlowGraph& liveness_cfg,
    const RtlControlFlowGraph& base_greg_cfg, const MipsTargetConfig& mips_cfg,
    const absl::btree_set<int>& live_at_any_block_start,
    const absl::btree_map<int, PseudoLivenessSummary>& pseudo_summaries,
    const absl::btree_map<int, RegModeInfo>& pseudo_modes,
    const absl::btree_map<int, PseudoRegClassChoice>& float_pseudo_reg_classes,
    const std::array<bool, 2>& class_exhausted, const std::array<bool, 2>& strict_reload_order,
    const ParsedGlobalAllocCfg* parsed_cache = nullptr) {
  const std::vector<RtlPatternAndNotes>* pre_parsed = PreParsedOutBlock(parsed_cache, b);
  if (pre_parsed != nullptr && pre_parsed->size() != dst_out->rpo_blocks[b].instructions.size()) {
    pre_parsed = nullptr;
  }
  std::optional<LocalBlockAllocModel> model = BuildSingleBlockLocalAllocModel(
      b, dst_out, liveness_cfg, mips_cfg, live_at_any_block_start, pseudo_summaries, pseudo_modes,
      float_pseudo_reg_classes, /*bump_caller_saves_refs=*/true,
      /*include_scratch_only_blocks=*/false, /*unclosed_qty_pseudos_out=*/nullptr, pre_parsed);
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
  const int unavoidable_mis = ComputeUnavoidableLocalBlockMismatches(m);
  if (init_mismatches <= unavoidable_mis) {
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
  LocalBlockAllocScratch m_sim_scratch;
  LocalBlockAllocScratch work_sim_scratch;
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

  auto realize_local_order = [&](const std::vector<int>& ord, std::vector<int>* out_n_refs,
                                 bool upward_only) -> int {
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
      const int orig_r = m.qtys[q].n_refs;
      if (upward_only && orig_r <= max_refs) {
        lo_r = std::max(lo_r, orig_r);
      }
      const int hi_r = std::max(lo_r, max_refs);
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
    const int realized_mis =
        SimulateLocalBlockAlloc(scratch_work_m, nullptr, nullptr, nullptr, &work_sim_scratch);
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
    SimulateLocalBlockAlloc(scratch_work_m, nullptr, &sim_hr, nullptr, &work_sim_scratch);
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
  auto climb_local = [&](std::vector<int> cur_order, bool upward_only) {
    sim_calls = 0;
    max_sim_calls = upward_only ? ((nq > 32) ? 3000 : 2000) : ((nq > 32) ? 12000 : 8000);
    std::vector<int> cur_n_refs;
    int cur_mis = realize_local_order(cur_order, &cur_n_refs, upward_only);
    ++sim_calls;
    int cur_ideal_mis = SimulateLocalBlockAlloc(m, &cur_order, nullptr, nullptr, &m_sim_scratch);
    for (int iter = 0; iter < 64 && cur_mis > unavoidable_mis && !budget_exhausted(); ++iter) {
      const std::vector<bool> active_q = build_conflict_qty_mask(cur_n_refs);
      std::vector<int> active_from;
      std::vector<int> active_to;
      std::vector<uint8_t> to_mask(nq, 0);
      to_mask[0] = 1;
      to_mask[nq - 1] = 1;
      for (int pos = 0; pos < nq; ++pos) {
        const int q = cur_order[pos];
        if (m.qtys[q].first_reg >= kFirstPseudoRegister && active_q[q]) {
          active_from.push_back(pos);
          to_mask[pos] = 1;
          if (pos + 1 < nq) {
            to_mask[pos + 1] = 1;
          }
        }
      }
      for (int pos = 0; pos < nq; ++pos) {
        if (to_mask[pos] != 0) {
          active_to.push_back(pos);
        }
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
          const int ideal_mis = SimulateLocalBlockAlloc(m, &cand, nullptr, nullptr, &m_sim_scratch);
          if (ideal_mis > step_mis && ideal_mis >= step_ideal_mis) {
            continue;
          }
          const int real_mis = realize_local_order(cand, nullptr, upward_only);
          if (real_mis < step_mis || (real_mis == step_mis && ideal_mis < step_ideal_mis)) {
            step_mis = real_mis;
            step_ideal_mis = ideal_mis;
            step_n_refs.resize(nq);
            for (int q = 0; q < nq; ++q) {
              step_n_refs[q] = scratch_work_m.qtys[q].n_refs;
            }
            step_order = cand;
            improved = true;
            if (step_mis <= unavoidable_mis || (first_improvement_mode && real_mis < cur_mis)) {
              break;
            }
          }
        }
        if (step_mis <= unavoidable_mis || (first_improvement_mode && improved) ||
            budget_exhausted()) {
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

  const bool skip_upward_local = class_exhausted[0] || class_exhausted[1];
  for (bool upward_only : {true, false}) {
    if (upward_only && skip_upward_local) {
      continue;
    }
    if (best_mismatches > unavoidable_mis) {
      climb_local(initial_order, upward_only);
    }
    if (best_mismatches > unavoidable_mis && target_seed != initial_order) {
      climb_local(target_seed, upward_only);
    }
  }
  LocalBlockAllocModel best_work_m = m;
  for (int q = 0; q < nq; ++q) {
    best_work_m.qtys[q].n_refs = best_n_refs[q];
  }
  if (best_mismatches < init_mismatches) {
    if (class_exhausted[0] || class_exhausted[1]) {
      // Mirrors `reload1.c:3628-3638` (`order_regs_for_reload`): `hard_reg_n_uses`
      // sums `reg_n_refs[i]` across the entire function, so include baseline uses
      // from all pseudos outside block `b`'s local quantities.
      absl::btree_set<int> block_qty_pseudos;
      for (int q = 0; q < nq; ++q) {
        if (qty_target_hr(q) >= 0) {
          for (int p : m.qtys[q].member_regs) {
            block_qty_pseudos.insert(p);
          }
        }
      }
      std::array<int, kFirstPseudoRegister> other_uses{};
      for (const auto& [p, hr] : base_greg_cfg.sideband.reg_renumber) {
        if (p < kFirstPseudoRegister || hr < 0 || hr >= kFirstPseudoRegister ||
            block_qty_pseudos.contains(p)) {
          continue;
        }
        const auto rit = dst_out->sideband.reg_n_refs.find(p);
        if (rit == dst_out->sideband.reg_n_refs.end() || rit->second <= 0) {
          continue;
        }
        const auto mit = pseudo_modes.find(p);
        const RegModeInfo pm =
            (mit != pseudo_modes.end()) ? mit->second : RegModeInfo{RtlMachineMode::kSi, ""};
        const int nregs = HardRegnoNregs(hr, pm, mips_cfg);
        for (int k = hr; k < hr + nregs && k < kFirstPseudoRegister; ++k) {
          other_uses[k] += rit->second;
        }
      }
      if (!RestoreLocalReloadHardRegUseOrder(m, best_mismatches, class_exhausted,
                                             strict_reload_order, other_uses, &best_work_m)) {
        // Preserving `reload1.c:694, 1549-1875, 2216, 3606-3712`
        // (`order_regs_for_reload` / `new_spill_reg`) in an exhausted register
        // class with active reload spill demand takes strict precedence over
        // Pass 05 single-block `local-alloc` hint reconciliation.
        return;
      }
    }
    for (int q = 0; q < nq; ++q) {
      if (qty_writable[q] && best_work_m.qtys[q].n_refs != m.qtys[q].n_refs) {
        const auto& members = best_work_m.qtys[q].member_regs;
        const int delta = best_work_m.qtys[q].n_refs - m.qtys[q].n_refs;
        if (members.size() == 1) {
          dst_out->sideband.reg_n_refs[members[0]] = std::max(1, best_work_m.qtys[q].n_refs);
        } else if (delta > 0) {
          dst_out->sideband.reg_n_refs[members[0]] =
              std::max(1, dst_out->sideband.reg_n_refs[members[0]] + delta);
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
                                       const std::array<int, kFirstPseudoRegister>& other_uses,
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
    std::array<int, kFirstPseudoRegister> uses = other_uses;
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
    if (p < kFirstPseudoRegister) {
      continue;
    }
    const auto rit = base_greg_cfg.sideband.reg_renumber.find(p);
    if (rit != base_greg_cfg.sideband.reg_renumber.end() && rit->second >= 0) {
      continue;
    }
    const auto mit = pseudo_modes.find(p);
    const bool is_fp = (mit != pseudo_modes.end() && (mit->second.mode == RtlMachineMode::kSf ||
                                                      mit->second.mode == RtlMachineMode::kDf));
    demand[is_fp ? 0 : 1] = true;
  }
  // Mirrors `reload1.c:3445-3508` (`spill_hard_reg`) & `global.c:1203`: a
  // stack-spilled pseudo whose pre-reload hard register was restored by
  // `InvertReload` (e.g., an `MD_REGS` occupant spilled via `spill_hard_reg`
  // or a tail-spilled GPR occupant) still creates reload spill demand in its
  // register bank even though `base_greg_cfg.sideband.reg_renumber[p] >= 0`.
  for (const RtlSpillSlotInfo& slot : base_greg_cfg.sideband.spill_slots) {
    if (slot.recovered_pseudo_regno < kFirstPseudoRegister) {
      continue;
    }
    const bool is_fp = (slot.mode == RtlMachineMode::kSf || slot.mode == RtlMachineMode::kDf);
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

std::array<int, kFirstPseudoRegister> ComputeHardRegUsesFromRefs(
    const RtlControlFlowGraph& base_greg_cfg, const absl::flat_hash_map<int, int>& refs_map,
    const absl::btree_map<int, RegModeInfo>& pseudo_modes, const MipsTargetConfig& mips_cfg) {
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
}

std::array<bool, 2> ComputeReloadClassExhaustion(
    const RtlControlFlowGraph& cfg, const absl::flat_hash_map<int, int>& orig_reg_n_refs,
    const RtlControlFlowGraph& base_greg_cfg, const MipsTargetConfig& mips_cfg,
    const absl::btree_map<int, RegModeInfo>& pseudo_modes, const HardRegSet& scratch_hard_regs) {
  const std::array<int, kFirstPseudoRegister> orig_uses =
      ComputeHardRegUsesFromRefs(base_greg_cfg, orig_reg_n_refs, pseudo_modes, mips_cfg);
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

std::array<bool, 2> ComputeZeroFreeReloadClasses(
    const RtlControlFlowGraph& cfg, const std::array<int, kFirstPseudoRegister>& orig_uses,
    const MipsTargetConfig& mips_cfg, HardRegSet* explicitly_used_out = nullptr) {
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
  if (explicitly_used_out != nullptr) {
    *explicitly_used_out = explicitly_used;
  }
  const HardRegSet fixed = FixedRegSet(mips_cfg);
  // Mirrors `reload1.c:3628-3688`: a hard register enters the zero-use prefix
  // of `potential_reload_regs` iff `!fixed && !explicitly_used && uses == 0`
  // (a register in `scratch_hard_regs` with `orig_uses == 0` was selected from
  // that zero-use prefix, so occupied-reg `hard_reg_use_compare` order is not
  // reached for a single-register spill).
  int free_fp = 0;
  for (int r = kFirstFprRegnum; r <= kLastFprRegnum; r += 2) {
    if (!fixed.TestBit(r) && !explicitly_used.TestBit(r) && orig_uses[r] == 0) {
      ++free_fp;
    }
  }
  int free_gr = 0;
  for (int r = 2; r <= 25; ++r) {
    if (!fixed.TestBit(r) && !explicitly_used.TestBit(r) && orig_uses[r] == 0) {
      ++free_gr;
    }
  }
  return {free_fp == 0, free_gr == 0};
}

// Mirrors `reload1.c:1270-1410, 1549-1875, 2206-2260, 3681-3712` (`max_needs` /
// `new_spill_reg`): computes per-class (`[0]=FP_REGS`, `[1]=GR_REGS`) maximum
// simultaneous hard-register reload spill width required by any single insn
// across spilled pseudos, `(scratch)` operands, and large-frame offset reloads.
std::array<int, 2> ComputeMaxReloadSpillHardRegs(
    const ParsedGlobalAllocCfg& parsed_cfg, const RtlControlFlowGraph& base_greg_cfg,
    const MipsTargetConfig& mips_cfg, const absl::btree_map<int, RegModeInfo>& pseudo_modes) {
  constexpr int kMipsMaxSmallIntOffset = 32767;
  constexpr int kMipsFrameEliminationHeadroomBytes = 67;
  constexpr int kLargeFrameGrSpillDemandThresholdBytes =
      kMipsMaxSmallIntOffset - kMipsFrameEliminationHeadroomBytes;
  const bool large_frame =
      base_greg_cfg.sideband.frame_size_bytes >= kLargeFrameGrSpillDemandThresholdBytes;
  std::array<int, 2> max_spill_hard_regs = {0, large_frame ? 1 : 0};
  for (const ParsedGlobalAllocCfg::BlockInsns& blk : parsed_cfg.blocks) {
    for (size_t i = 0; i < blk.out_insns.size(); ++i) {
      if (!blk.out_valid[i]) {
        continue;
      }
      absl::btree_set<int> spilled_pseudos;
      std::array<int, 2> insn_need = {0, 0};
      bool has_stack_or_frame_mem = false;
      // Mirrors `config/mips/mips.md:834-1482` (including highpart/mad
      // patterns at `986-1148`): `(match_scratch ...)` clobbers on integer
      // `mult`/`div`/`udiv`/`mod`/`umod` patterns bind strictly to `MD_REGS`
      // (`"=h"`, `"=l"`, `"=a"`), never consuming `GR_REGS` spill registers.
      bool is_md_only_scratch_parallel = false;
      if (blk.out_insns[i].pattern.op == RtlOp::kParallel) {
        for (const RtlExpr& sub : blk.out_insns[i].pattern.children) {
          if (sub.op == RtlOp::kSet && sub.children.size() == 2 &&
              sub.children[0].mode != RtlMachineMode::kSf &&
              sub.children[0].mode != RtlMachineMode::kDf) {
            sub.children[1].Visit([&](const RtlExpr& e) {
              if (e.op == RtlOp::kMult || e.op == RtlOp::kDiv || e.op == RtlOp::kUdiv ||
                  e.op == RtlOp::kMod || e.op == RtlOp::kUmod) {
                is_md_only_scratch_parallel = true;
              }
            });
            if (is_md_only_scratch_parallel) {
              break;
            }
          }
        }
      }
      blk.out_insns[i].pattern.Visit([&](const RtlExpr& n) {
        if (n.IsPseudoReg() && !base_greg_cfg.sideband.reg_renumber.contains(n.RegNo())) {
          if (spilled_pseudos.insert(n.RegNo()).second) {
            const auto mit = pseudo_modes.find(n.RegNo());
            const RegModeInfo pm =
                (mit != pseudo_modes.end()) ? mit->second : RegModeInfo{n.mode, ""};
            const bool is_fp = (pm.mode == RtlMachineMode::kSf || pm.mode == RtlMachineMode::kDf);
            const int sample_hr = is_fp ? kFirstFprRegnum : 2;
            insn_need[is_fp ? 0 : 1] += HardRegnoNregs(sample_hr, pm, mips_cfg);
          }
        } else if (n.op == RtlOp::kScratch) {
          const bool is_fp = (n.mode == RtlMachineMode::kSf || n.mode == RtlMachineMode::kDf);
          if (!is_fp && is_md_only_scratch_parallel) {
            return;
          }
          const int sample_hr = is_fp ? kFirstFprRegnum : 2;
          insn_need[is_fp ? 0 : 1] += HardRegnoNregs(sample_hr, {n.mode, ""}, mips_cfg);
        } else if (large_frame && n.op == RtlOp::kMem && !n.children.empty()) {
          n.children[0].Visit([&](const RtlExpr& a) {
            if (a.IsHardReg() &&
                (a.RegNo() == kFramePointerRegnum || a.RegNo() == 29 || a.IsArgPointerReg())) {
              has_stack_or_frame_mem = true;
            }
          });
        }
      });
      if (large_frame && (has_stack_or_frame_mem || !spilled_pseudos.empty())) {
        insn_need[1] += 1;
      }
      max_spill_hard_regs[0] = std::max(max_spill_hard_regs[0], insn_need[0]);
      max_spill_hard_regs[1] = std::max(max_spill_hard_regs[1], insn_need[1]);
    }
  }
  return max_spill_hard_regs;
}

struct HardRegOwnerBreakdown {
  bool has_global = false;
  bool has_local = false;
  int global_uses = 0;
  int local_uses = 0;
};

struct ReloadOrderContext {
  const RtlControlFlowGraph& liveness_cfg;
  const RtlControlFlowGraph& base_greg_cfg;
  const MipsTargetConfig& mips_cfg;
  const absl::btree_set<int>& live_at_any_block_start;
  const absl::btree_map<int, PseudoLivenessSummary>& pseudo_summaries;
  const absl::btree_map<int, RegModeInfo>& pseudo_modes;
  const absl::btree_map<int, PseudoRegClassChoice>& float_pseudo_reg_classes;
  const HardRegSet& scratch_hard_regs;
  const std::array<int, kFirstPseudoRegister>& orig_uses;
  const GlobalAllocModel& before_m;
  const SimResult& before_sim;
  const ParsedGlobalAllocCfg* parsed_cache = nullptr;

  RegModeInfo PseudoMode(int p) const {
    const auto it = pseudo_modes.find(p);
    return (it != pseudo_modes.end()) ? it->second : RegModeInfo{RtlMachineMode::kSi, ""};
  }
  bool HasCfgSchedLiveLength(int p) const {
    if (live_at_any_block_start.contains(p)) return true;
    const auto it = pseudo_summaries.find(p);
    return it != pseudo_summaries.end() && !it->second.blocks_referenced.empty();
  }
  SimResult SimGlobal(const RtlControlFlowGraph& cfg) const {
    const GlobalAllocModel m = BuildGlobalAllocModel(
        cfg, liveness_cfg, base_greg_cfg, mips_cfg, pseudo_summaries, pseudo_modes,
        float_pseudo_reg_classes, scratch_hard_regs, parsed_cache);
    return SimulateGlobalAlloc(m, SortAllocnoOrder(m));
  }
  std::optional<LocalBlockAllocModel> BuildLocalModel(size_t b, RtlControlFlowGraph* cfg) const {
    const std::vector<RtlPatternAndNotes>* pre_parsed = PreParsedOutBlock(parsed_cache, b);
    if (pre_parsed != nullptr && pre_parsed->size() != cfg->rpo_blocks[b].instructions.size()) {
      pre_parsed = nullptr;
    }
    return BuildSingleBlockLocalAllocModel(b, cfg, liveness_cfg, mips_cfg, live_at_any_block_start,
                                           pseudo_summaries, pseudo_modes, float_pseudo_reg_classes,
                                           /*bump_caller_saves_refs=*/true,
                                           /*include_scratch_only_blocks=*/false,
                                           /*unclosed_qty_pseudos_out=*/nullptr, pre_parsed);
  }
};

HardRegOwnerBreakdown ClassifyHardRegOwners(const ReloadOrderContext& rctx,
                                            const RtlControlFlowGraph& dst_out, int target_hr) {
  HardRegOwnerBreakdown out;
  for (const auto& [p, hr] : rctx.base_greg_cfg.sideband.reg_renumber) {
    if (p < kFirstPseudoRegister || hr < 0) continue;
    const int nregs = HardRegnoNregs(hr, rctx.PseudoMode(p), rctx.mips_cfg);
    if (target_hr >= hr && target_hr < hr + nregs) {
      const auto rit = dst_out.sideband.reg_n_refs.find(p);
      const int refs =
          (rit != dst_out.sideband.reg_n_refs.end() && rit->second > 0) ? rit->second : 0;
      if (!dst_out.sideband.reg_renumber.contains(p)) {
        out.has_global = true;
        out.global_uses += refs;
      } else {
        out.has_local = true;
        out.local_uses += refs;
      }
    }
  }
  return out;
}

bool VerifyOrRollbackGlobalAllocRefs(const ReloadOrderContext& rctx, RtlControlFlowGraph* dst_out,
                                     const absl::flat_hash_map<int, int>& saved_refs,
                                     const absl::flat_hash_map<int, int>& saved_lens,
                                     bool retry_reconcile = true) {
  if (rctx.before_m.max_allocno == 0) return true;
  if (SimScore(rctx.SimGlobal(*dst_out)) > SimScore(rctx.before_sim)) {
    if (retry_reconcile) {
      ReconcileGlobalAllocPriorities(dst_out, rctx.liveness_cfg, rctx.base_greg_cfg, rctx.mips_cfg,
                                     rctx.live_at_any_block_start, rctx.pseudo_summaries,
                                     rctx.pseudo_modes, rctx.float_pseudo_reg_classes,
                                     rctx.scratch_hard_regs, rctx.parsed_cache);
    }
    if (!retry_reconcile || SimScore(rctx.SimGlobal(*dst_out)) > SimScore(rctx.before_sim)) {
      dst_out->sideband.reg_n_refs = saved_refs;
      dst_out->sideband.reg_live_length = saved_lens;
      return false;
    }
  }
  return true;
}

void ScaleLiveLengthToPreservePriority(int old_refs, int new_refs, int sz, int* live_len) {
  if (*live_len <= 0 || old_refs <= 0 || new_refs <= 0 || new_refs == old_refs) {
    return;
  }
  const int old_len = *live_len;
  const int old_pri = ComputeAllocnoPriority(old_refs, old_len, sz);
  const int old_lg = FloorLog2(old_refs);
  const int new_lg = FloorLog2(new_refs);
  if (old_lg <= 0 || new_lg <= 0) {
    return;
  }
  const double ratio =
      (static_cast<double>(new_lg) * new_refs) / (static_cast<double>(old_lg) * old_refs);
  const int approx_len = std::clamp(static_cast<int>(std::llround(old_len * ratio)), 1, 1000000);
  int best_len = approx_len;
  int best_diff = std::numeric_limits<int>::max();
  for (int l = std::max(1, approx_len - 2); l <= std::min(1000000, approx_len + 2); ++l) {
    const int diff = std::abs(ComputeAllocnoPriority(new_refs, l, sz) - old_pri);
    if (diff < best_diff) {
      best_diff = diff;
      best_len = l;
    }
  }
  *live_len = best_len;
}

// Mirrors `sched.c:4946-4947` + `global.c:586-608` (`allocno_compare`): after
// bumping `hr_hi` global pseudos' `reg_n_refs` to satisfy `reload1.c:3628-3638`
// without mutating `reg_live_length`, restore the pre-bump allocno priority
// order right-to-left solely by raising `reg_n_refs` on higher-ranked allocnos
// (keeping every positive CFG `reg_live_length` strictly locked and never
// lowering already-bumped `hr_hi` refs back below their reload-order floor).
void RestoreMonotoneAllocnoOrderWithLockedLength(const ReloadOrderContext& rctx,
                                                 RtlControlFlowGraph* dst_out,
                                                 HardRegSet locked_hrs = {}) {
  if (rctx.before_m.max_allocno <= 1) return;
  const std::vector<int> before_order = SortAllocnoOrder(rctx.before_m);
  GlobalAllocModel cand_m = BuildGlobalAllocModel(
      *dst_out, rctx.liveness_cfg, rctx.base_greg_cfg, rctx.mips_cfg, rctx.pseudo_summaries,
      rctx.pseudo_modes, rctx.float_pseudo_reg_classes, rctx.scratch_hard_regs, rctx.parsed_cache);
  if (cand_m.max_allocno != rctx.before_m.max_allocno || SortAllocnoOrder(cand_m) == before_order) {
    return;
  }
  const absl::btree_set<int> equiv_doubled =
      CollectRegEquivDoubledPseudos(*dst_out, rctx.parsed_cache);
  auto needs_cs_prof_guard = [&](int a) {
    if (!rctx.mips_cfg.caller_saves || cand_m.allocno_calls_crossed[a] == 0) {
      return false;
    }
    const int thr = cand_m.target_hr[a];
    if (thr < 0 || thr >= kFirstPseudoRegister) return true;
    return cand_m.call_used_regs.TestBit(thr) ||
           !RegClassContents(cand_m.pref_class[a]).TestBit(thr);
  };
  bool any_raised = false;
  absl::btree_map<int, int> modified_single_block_refs;
  int max_below_allocno = before_order[cand_m.max_allocno - 1];
  int max_below_pri = ComputeAllocnoPriority(cand_m.allocno_n_refs[max_below_allocno],
                                             cand_m.allocno_live_length[max_below_allocno],
                                             cand_m.allocno_size[max_below_allocno]);
  for (int k = cand_m.max_allocno - 2; k >= 0; --k) {
    const int u = before_order[k];
    int pri_u = ComputeAllocnoPriority(cand_m.allocno_n_refs[u], cand_m.allocno_live_length[u],
                                       cand_m.allocno_size[u]);
    const int min_req = max_below_pri + ((u > max_below_allocno) ? 1 : 0);
    if (pri_u < min_req && cand_m.allocno_live_length[u] > 0) {
      bool u_touches_locked_hr = false;
      const int thr = cand_m.target_hr[u];
      if (thr >= 0 && thr < kFirstPseudoRegister) {
        const int nregs = std::max(1, cand_m.allocno_size[u]);
        for (int h = thr; h < thr + nregs && h < kFirstPseudoRegister; ++h) {
          if (locked_hrs.TestBit(h)) {
            u_touches_locked_hr = true;
            break;
          }
        }
      }
      const int regno_u = cand_m.allocno_reg[u];
      const int cur_refs = cand_m.allocno_n_refs[u];
      int new_refs = cur_refs;
      int new_len = cand_m.allocno_live_length[u];
      if (!u_touches_locked_hr &&
          FindLowestPriorityAtLeast(cur_refs, cand_m.allocno_live_length[u], cand_m.allocno_size[u],
                                    cand_m.allocno_calls_crossed[u], needs_cs_prof_guard(u),
                                    /*min_density=*/0.0, /*max_density=*/0.0, min_req, &new_refs,
                                    &new_len, /*lock_refs=*/false, /*lock_len=*/true,
                                    /*require_even_len=*/false) &&
          new_len == cand_m.allocno_live_length[u] && new_refs >= cur_refs && new_refs <= 4096 &&
          !(equiv_doubled.contains(regno_u) && ((cur_refs == 2) != (new_refs == 2)))) {
        if (new_refs > cur_refs) {
          bool local_ok = true;
          const auto sit = rctx.pseudo_summaries.find(regno_u);
          const bool is_single_blk =
              (sit != rctx.pseudo_summaries.end() && sit->second.blocks_referenced.size() == 1);
          if (is_single_blk) {
            const size_t b_u = *sit->second.blocks_referenced.begin();
            absl::btree_map<int, int> blk_refs = {{regno_u, new_refs}};
            for (const auto& [prev_reg, prev_refs] : modified_single_block_refs) {
              const auto ps_it = rctx.pseudo_summaries.find(prev_reg);
              if (ps_it != rctx.pseudo_summaries.end() &&
                  ps_it->second.blocks_referenced.contains(b_u)) {
                blk_refs[prev_reg] = prev_refs;
              }
            }
            local_ok = PreservesLocalBlockAllocForModifiedRefs(
                *dst_out, rctx.liveness_cfg, rctx.mips_cfg, rctx.live_at_any_block_start,
                rctx.pseudo_summaries, rctx.pseudo_modes, rctx.float_pseudo_reg_classes,
                rctx.parsed_cache, blk_refs);
          }
          if (local_ok) {
            cand_m.allocno_n_refs[u] = new_refs;
            pri_u = ComputeAllocnoPriority(cand_m.allocno_n_refs[u], cand_m.allocno_live_length[u],
                                           cand_m.allocno_size[u]);
            any_raised = true;
            if (is_single_blk) {
              modified_single_block_refs[regno_u] = new_refs;
            }
          }
        }
      }
    }
    if (std::make_pair(pri_u, -u) > std::make_pair(max_below_pri, -max_below_allocno)) {
      max_below_pri = pri_u;
      max_below_allocno = u;
    }
  }
  if (!any_raised || SortAllocnoOrder(cand_m) != before_order ||
      SimScore(SimulateGlobalAlloc(cand_m, before_order)) > SimScore(rctx.before_sim)) {
    return;
  }
  for (int a = 0; a < cand_m.max_allocno; ++a) {
    const int regno = cand_m.allocno_reg[a];
    const auto it = dst_out->sideband.reg_n_refs.find(regno);
    if (it == dst_out->sideband.reg_n_refs.end() || it->second != cand_m.allocno_n_refs[a]) {
      dst_out->sideband.reg_n_refs[regno] = cand_m.allocno_n_refs[a];
    }
  }
}

// Mirrors `reload1.c:3628-3638, 3700-3712` (`order_regs_for_reload`): restore
// global-vs-global reload order inverted by `ReconcileGlobalAllocPriorities`.
void BumpInvertedGlobalReloadPairs(const ReloadOrderContext& rctx,
                                   const std::array<bool, 2>& class_exhausted,
                                   const std::array<bool, 2>& strict_reload_order,
                                   RtlControlFlowGraph* dst_out) {
  const auto in_cls = [](int cls, int r) {
    return cls == 0 ? (r >= kFirstFprRegnum && r <= kLastFprRegnum)
                    : (r >= 2 && r < kFirstFprRegnum);
  };
  HardRegSet explicitly_used;
  const std::array<bool, 2> zf =
      ComputeZeroFreeReloadClasses(*dst_out, rctx.orig_uses, rctx.mips_cfg, &explicitly_used);
  const std::array<bool, 2> zero_free_strict_classes = {
      strict_reload_order[0] && zf[0],
      strict_reload_order[1] && zf[1],
  };
  const std::array<int, 2> max_spill_hard_regs = [&]() -> std::array<int, 2> {
    if (rctx.parsed_cache != nullptr) {
      return ComputeMaxReloadSpillHardRegs(*rctx.parsed_cache, rctx.base_greg_cfg, rctx.mips_cfg,
                                           rctx.pseudo_modes);
    }
    const ParsedGlobalAllocCfg local_parsed = ParseCfgForGlobalAllocModel(
        *dst_out, rctx.liveness_cfg, rctx.mips_cfg, rctx.scratch_hard_regs);
    return ComputeMaxReloadSpillHardRegs(local_parsed, rctx.base_greg_cfg, rctx.mips_cfg,
                                         rctx.pseudo_modes);
  }();

  const auto saved_refs = dst_out->sideband.reg_n_refs;
  const auto saved_lens = dst_out->sideband.reg_live_length;
  auto preserves_all_local_block_allocs = [&]() {
    absl::btree_set<size_t> checked_blocks;
    for (const auto& [p, new_r] : dst_out->sideband.reg_n_refs) {
      const auto oit = saved_refs.find(p);
      const int old_r = (oit != saved_refs.end()) ? oit->second : 0;
      const auto nlit = dst_out->sideband.reg_live_length.find(p);
      const auto olit = saved_lens.find(p);
      const int new_l = (nlit != dst_out->sideband.reg_live_length.end()) ? nlit->second : 0;
      const int old_l = (olit != saved_lens.end()) ? olit->second : 0;
      if (new_r == old_r && new_l == old_l) continue;
      const auto sit = rctx.pseudo_summaries.find(p);
      if (sit != rctx.pseudo_summaries.end() && sit->second.blocks_referenced.size() == 1) {
        checked_blocks.insert(*sit->second.blocks_referenced.begin());
      }
    }
    if (checked_blocks.empty()) return true;
    auto tmp_refs = saved_refs;
    auto tmp_lens = saved_lens;
    for (size_t b : checked_blocks) {
      auto cand_lm = rctx.BuildLocalModel(b, dst_out);
      std::swap(dst_out->sideband.reg_n_refs, tmp_refs);
      std::swap(dst_out->sideband.reg_live_length, tmp_lens);
      auto base_lm = rctx.BuildLocalModel(b, dst_out);
      std::swap(dst_out->sideband.reg_n_refs, tmp_refs);
      std::swap(dst_out->sideband.reg_live_length, tmp_lens);
      if (base_lm.has_value() != cand_lm.has_value()) return false;
      if (!base_lm.has_value()) continue;
      absl::btree_map<int, int> base_hr, cand_hr;
      absl::btree_map<std::pair<size_t, size_t>, int> base_scr, cand_scr;
      SimulateLocalBlockAlloc(*base_lm, nullptr, &base_hr, &base_scr);
      SimulateLocalBlockAlloc(*cand_lm, nullptr, &cand_hr, &cand_scr);
      if (base_hr != cand_hr || base_scr != cand_scr) return false;
    }
    return true;
  };
  const absl::btree_set<int> equiv_doubled =
      CollectRegEquivDoubledPseudos(*dst_out, rctx.parsed_cache);
  const HardRegSet fixed_regs = FixedRegSet(rctx.mips_cfg);
  const HardRegSet call_used = CallUsedRegSet(rctx.mips_cfg);
  auto try_bump_global_pairs = [&](bool allow_cfg_live_len_scale, bool only_zero_free_strict,
                                   bool retry_reconcile_locked_len) -> bool {
    dst_out->sideband.reg_n_refs = saved_refs;
    dst_out->sideband.reg_live_length = saved_lens;
    std::array<int, kFirstPseudoRegister> cur_uses = ComputeHardRegUsesFromRefs(
        rctx.base_greg_cfg, dst_out->sideband.reg_n_refs, rctx.pseudo_modes, rctx.mips_cfg);
    std::array<std::vector<int>, 2> ordered_hrs_by_cls;
    bool bumped_global_pair = false;
    for (int cls = 0; cls < 2; ++cls) {
      if (!class_exhausted[cls] || (only_zero_free_strict && !zero_free_strict_classes[cls])) {
        continue;
      }
      std::vector<int>& ordered_hrs = ordered_hrs_by_cls[cls];
      for (int hr = 0; hr < kFirstPseudoRegister; ++hr) {
        // Mirrors `reload1.c:3646-3675`: fixed, eliminable (`$fp`), and
        // `regs_explicitly_used` hard registers are marked `bad_spill_regs`
        // and padded by `>= large + 1`, so they never occupy the prefix of
        // `potential_reload_regs` ahead of non-explicit spill candidates.
        if (in_cls(cls, hr) && !fixed_regs.TestBit(hr) && !explicitly_used.TestBit(hr) &&
            hr != kFramePointerRegnum && rctx.orig_uses[hr] > 0 && cur_uses[hr] > 0) {
          ordered_hrs.push_back(hr);
        }
      }
      std::sort(ordered_hrs.begin(), ordered_hrs.end(), [&](int a, int b) {
        return std::tie(rctx.orig_uses[a], a) < std::tie(rctx.orig_uses[b], b);
      });
      for (int iter = 0; iter < 16; ++iter) {
        bool iter_changed = false;
        for (size_t hi_idx = 1; hi_idx < ordered_hrs.size(); ++hi_idx) {
          const int hr_hi = ordered_hrs[hi_idx];
          const HardRegOwnerBreakdown hi_owners = ClassifyHardRegOwners(rctx, *dst_out, hr_hi);
          if (!hi_owners.has_global || hi_owners.global_uses <= 0) {
            continue;
          }
          int need_target = cur_uses[hr_hi];
          for (size_t lo_idx = 0; lo_idx < hi_idx; ++lo_idx) {
            const int hr_lo = ordered_hrs[lo_idx];
            if (only_zero_free_strict &&
                lo_idx >= static_cast<size_t>(std::max(0, max_spill_hard_regs[cls]))) {
              continue;
            }
            if (cur_uses[hr_lo] <= rctx.orig_uses[hr_lo] ||
                std::tie(cur_uses[hr_lo], hr_lo) < std::tie(need_target, hr_hi) ||
                !ClassifyHardRegOwners(rctx, *dst_out, hr_lo).has_global) {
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
          int best_single_blk = 2;
          int best_p_nregs = kFirstPseudoRegister;
          int best_p_refs = -1;
          for (const auto& [p, p_hr] : rctx.base_greg_cfg.sideband.reg_renumber) {
            if (p < kFirstPseudoRegister || p_hr < 0 ||
                dst_out->sideband.reg_renumber.contains(p)) {
              continue;
            }
            const int p_nregs = HardRegnoNregs(p_hr, rctx.PseudoMode(p), rctx.mips_cfg);
            if (hr_hi < p_hr || hr_hi >= p_hr + p_nregs) continue;
            const auto rit = dst_out->sideband.reg_n_refs.find(p);
            if (rit == dst_out->sideband.reg_n_refs.end() || rit->second <= 0) continue;
            // Mirrors `local-alloc.c:1079-1082` (`update_equiv_regs`): raising
            // a `REG_EQUIV`-doubled pseudo out of `reg_n_refs == 2` would toggle
            // its `reg_equiv_replacement` eligibility.
            if (equiv_doubled.contains(p) && rit->second == 2) continue;
            const auto cc_it = dst_out->sideband.reg_n_calls_crossed.find(p);
            const int cc =
                (cc_it != dst_out->sideband.reg_n_calls_crossed.end()) ? cc_it->second : 0;
            if (rctx.mips_cfg.caller_saves && cc > 0 && call_used.TestBit(p_hr) &&
                rit->second <= 4 * cc) {
              continue;
            }
            const auto sit = rctx.pseudo_summaries.find(p);
            const int is_single_blk =
                (sit != rctx.pseudo_summaries.end() && sit->second.blocks_referenced.size() == 1)
                    ? 1
                    : 0;
            if (best_p < 0 ||
                std::make_tuple(p_nregs, is_single_blk, -rit->second, p) <
                    std::make_tuple(best_p_nregs, best_single_blk, -best_p_refs, best_p)) {
              best_p = p;
              best_p_hr = p_hr;
              best_single_blk = is_single_blk;
              best_p_nregs = p_nregs;
              best_p_refs = rit->second;
            }
          }
          if (best_p < 0) continue;
          const int old_refs = best_p_refs;
          const int new_refs = std::min(4096, old_refs + need_delta);
          if (new_refs <= old_refs) continue;
          dst_out->sideband.reg_n_refs[best_p] = new_refs;
          if (allow_cfg_live_len_scale || !rctx.HasCfgSchedLiveLength(best_p)) {
            const auto lit = dst_out->sideband.reg_live_length.find(best_p);
            if (lit != dst_out->sideband.reg_live_length.end() && lit->second > 0) {
              const int sz = std::max(1, PseudoRegnoSize(rctx.PseudoMode(best_p), rctx.mips_cfg));
              ScaleLiveLengthToPreservePriority(old_refs, new_refs, sz, &lit->second);
            }
          }
          for (int k = best_p_hr; k < best_p_hr + best_p_nregs && k < kFirstPseudoRegister; ++k) {
            cur_uses[k] += (new_refs - old_refs);
          }
          bumped_global_pair = true;
          iter_changed = true;
        }
        if (!iter_changed) break;
      }
    }
    if (!bumped_global_pair) return true;
    if (!allow_cfg_live_len_scale) {
      if (retry_reconcile_locked_len) {
        HardRegSet locked_prefix_hrs;
        for (int cls = 0; cls < 2; ++cls) {
          const auto& ordered_hrs = ordered_hrs_by_cls[cls];
          const size_t prefix_lim = std::min(
              ordered_hrs.size(), static_cast<size_t>(std::max(0, max_spill_hard_regs[cls])));
          for (size_t lo_idx = 0; lo_idx < prefix_lim; ++lo_idx) {
            locked_prefix_hrs.SetBit(ordered_hrs[lo_idx]);
          }
        }
        RestoreMonotoneAllocnoOrderWithLockedLength(rctx, dst_out, locked_prefix_hrs);
      }
      if (!VerifyOrRollbackGlobalAllocRefs(rctx, dst_out, saved_refs, saved_lens,
                                           /*retry_reconcile=*/retry_reconcile_locked_len)) {
        return false;
      }
      if (!preserves_all_local_block_allocs()) {
        dst_out->sideband.reg_n_refs = saved_refs;
        dst_out->sideband.reg_live_length = saved_lens;
        return false;
      }
      if (retry_reconcile_locked_len) {
        // Under `flag_schedule_insns` (`sched.c:4946-4947`), require that
        // `retry_reconcile` preserved every positive CFG `reg_live_length` AND
        // left the strict spill prefix (`lo_idx < max_spill_hard_regs[cls]`)
        // un-inverted against all higher-ranked registers.
        for (const auto& [regno, prev_len] : saved_lens) {
          if (prev_len > 0 && rctx.HasCfgSchedLiveLength(regno)) {
            const auto lit = dst_out->sideband.reg_live_length.find(regno);
            if (lit == dst_out->sideband.reg_live_length.end() || lit->second != prev_len) {
              dst_out->sideband.reg_n_refs = saved_refs;
              dst_out->sideband.reg_live_length = saved_lens;
              return false;
            }
          }
        }
        const std::array<int, kFirstPseudoRegister> post_uses = ComputeHardRegUsesFromRefs(
            rctx.base_greg_cfg, dst_out->sideband.reg_n_refs, rctx.pseudo_modes, rctx.mips_cfg);
        for (int cls = 0; cls < 2; ++cls) {
          const auto& ordered_hrs = ordered_hrs_by_cls[cls];
          const size_t prefix_lim = std::min(
              ordered_hrs.size(), static_cast<size_t>(std::max(0, max_spill_hard_regs[cls])));
          for (size_t lo_idx = 0; lo_idx < prefix_lim; ++lo_idx) {
            const int hr_lo = ordered_hrs[lo_idx];
            for (size_t hi_idx = lo_idx + 1; hi_idx < ordered_hrs.size(); ++hi_idx) {
              const int hr_hi = ordered_hrs[hi_idx];
              if (std::tie(post_uses[hr_lo], hr_lo) > std::tie(post_uses[hr_hi], hr_hi)) {
                dst_out->sideband.reg_n_refs = saved_refs;
                dst_out->sideband.reg_live_length = saved_lens;
                return false;
              }
            }
          }
        }
      }
      return true;
    }
    VerifyOrRollbackGlobalAllocRefs(rctx, dst_out, saved_refs, saved_lens);
    if (!preserves_all_local_block_allocs()) {
      dst_out->sideband.reg_n_refs = saved_refs;
      dst_out->sideband.reg_live_length = saved_lens;
      return false;
    }
    return dst_out->sideband.reg_n_refs != saved_refs;
  };
  // Under `flag_schedule_insns` (`sched.c:4915-4947`), `sched1` unconditionally
  // overwrites positive CFG `reg_live_length` entries with `sched_reg_live_length`,
  // so keep all positive CFG `reg_live_length` entries strictly locked instead of
  // scaling `reg_live_length`.
  if (!try_bump_global_pairs(/*allow_cfg_live_len_scale=*/!rctx.mips_cfg.runs_sched1,
                             /*only_zero_free_strict=*/false,
                             /*retry_reconcile_locked_len=*/false) &&
      rctx.mips_cfg.runs_sched1 && (zero_free_strict_classes[0] || zero_free_strict_classes[1])) {
    try_bump_global_pairs(/*allow_cfg_live_len_scale=*/false, /*only_zero_free_strict=*/true,
                          /*retry_reconcile_locked_len=*/true);
  }
}

// Mirrors `reload1.c:3606-3712` + `local-alloc.c:1579-1617`: raise a local
// pseudo on each inverted `hr_hi` while preserving `block_alloc` priority
// right-to-left and leaving `reg_live_length` untouched (`global.c:1131`).
bool BumpInvertedLocalReloadRegs(const ReloadOrderContext& rctx,
                                 const std::array<bool, 2>& class_exhausted,
                                 const std::array<int, kFirstPseudoRegister>& inverted_local_deltas,
                                 RtlControlFlowGraph* dst_out) {
  std::vector<int> hrs;
  for (int hr = 0; hr < kFirstPseudoRegister; ++hr) {
    if (inverted_local_deltas[hr] > 0) hrs.push_back(hr);
  }
  if (hrs.empty()) return false;
  std::sort(hrs.begin(), hrs.end(), [&](int a, int b) {
    return std::tie(rctx.orig_uses[a], a) < std::tie(rctx.orig_uses[b], b);
  });
  const auto orig_refs = dst_out->sideband.reg_n_refs;
  const auto orig_lens = dst_out->sideband.reg_live_length;
  auto reg_cls = [](int r) {
    return (r >= kFirstFprRegnum && r <= kLastFprRegnum) ? 0
           : (r >= 2 && r < kFirstFprRegnum)             ? 1
                                                         : -1;
  };
  auto safe_span_nregs = [&](int regno, int base_hr, int hr_hi) -> int {
    const int nregs = HardRegnoNregs(base_hr, rctx.PseudoMode(regno), rctx.mips_cfg);
    const int hi_cls = reg_cls(hr_hi);
    for (int w = base_hr; w < base_hr + nregs && w < kFirstPseudoRegister; ++w) {
      if (w == hr_hi || rctx.orig_uses[w] <= 0) continue;
      const int w_cls = reg_cls(w);
      if (w_cls == hi_cls) {
        if (std::make_pair(rctx.orig_uses[w], w) < std::make_pair(rctx.orig_uses[hr_hi], hr_hi)) {
          return 0;
        }
      } else if (w_cls >= 0 && class_exhausted[w_cls]) {
        return 0;
      }
    }
    return nregs;
  };

  bool all_resolved = true;
  for (int hr_hi : hrs) {
    const int need_delta = inverted_local_deltas[hr_hi];
    std::vector<std::tuple<int, int, int, int>> cands;  // (nregs, live_len, -refs, pseudo)
    for (const auto& [p, p_hr] : dst_out->sideband.reg_renumber) {
      if (p < kFirstPseudoRegister || p_hr < 0 || p_hr >= kFirstPseudoRegister) continue;
      const int nregs = safe_span_nregs(p, p_hr, hr_hi);
      if (nregs <= 0 || hr_hi < p_hr || hr_hi >= p_hr + nregs) continue;
      const auto rit = dst_out->sideband.reg_n_refs.find(p);
      if (rit == dst_out->sideband.reg_n_refs.end() || rit->second <= 0 ||
          rit->second + need_delta > 4096) {
        continue;
      }
      const auto lit = dst_out->sideband.reg_live_length.find(p);
      const int live_len =
          (lit != dst_out->sideband.reg_live_length.end() && lit->second > 0) ? lit->second : 0;
      cands.emplace_back(nregs, live_len, -rit->second, p);
    }
    std::sort(cands.begin(), cands.end());

    bool resolved_hr = false;
    for (int mode = 0; mode < 2 && !resolved_hr; ++mode) {
      for (const auto& [cn, cl, cnr, p] : cands) {
        const auto sit = rctx.pseudo_summaries.find(p);
        if (sit == rctx.pseudo_summaries.end() || sit->second.blocks_referenced.size() != 1) {
          continue;
        }
        const auto saved_refs = dst_out->sideband.reg_n_refs;
        const auto saved_lens = dst_out->sideband.reg_live_length;
        std::optional<LocalBlockAllocModel> lm =
            rctx.BuildLocalModel(*sit->second.blocks_referenced.begin(), dst_out);
        if (!lm.has_value()) {
          dst_out->sideband.reg_n_refs[p] += need_delta;
          if (VerifyOrRollbackGlobalAllocRefs(rctx, dst_out, saved_refs, saved_lens)) {
            resolved_hr = true;
            break;
          }
          continue;
        }
        const int before_mis = SimulateLocalBlockAlloc(*lm, nullptr);
        int q_p = -1;
        for (int q = 0; q < static_cast<int>(lm->qtys.size()); ++q) {
          const auto& mr = lm->qtys[q].member_regs;
          if (std::find(mr.begin(), mr.end(), p) != mr.end()) {
            q_p = q;
            break;
          }
        }
        if (q_p < 0 || lm->qtys[q_p].n_refs + need_delta > 4096) continue;
        LocalBlockAllocModel cand = *lm;
        cand.qtys[q_p].n_refs += need_delta;
        if (mode == 1) {
          const int nq = static_cast<int>(cand.qtys.size());
          std::vector<int> pri(nq, 0), ord(nq);
          for (int q = 0; q < nq; ++q) {
            pri[q] = ComputeLocalQtyPriority(lm->qtys[q].n_refs,
                                             std::max(1, lm->qtys[q].death - lm->qtys[q].birth),
                                             lm->qtys[q].size);
            ord[q] = q;
          }
          std::sort(ord.begin(), ord.end(),
                    [&](int a, int b) { return pri[a] != pri[b] ? pri[a] > pri[b] : a < b; });
          pri[q_p] = ComputeLocalQtyPriority(
              cand.qtys[q_p].n_refs, std::max(1, cand.qtys[q_p].death - cand.qtys[q_p].birth),
              cand.qtys[q_p].size);
          const int pos_p = static_cast<int>(std::find(ord.begin(), ord.end(), q_p) - ord.begin());
          bool cascade_ok = (pos_p < nq);
          for (int i = pos_p - 1; i >= 0 && cascade_ok; --i) {
            const int q = ord[i];
            int min_req = 0;
            for (int r = i + 1; r < nq; ++r) {
              min_req = std::max(min_req, pri[ord[r]] + (q > ord[r] ? 1 : 0));
            }
            if (pri[q] >= min_req) continue;
            const int f_reg = cand.qtys[q].first_reg;
            if (f_reg < kFirstPseudoRegister || !dst_out->sideband.reg_renumber.contains(f_reg)) {
              cascade_ok = false;
              break;
            }
            const int hr_q = dst_out->sideband.reg_renumber.at(f_reg);
            if (hr_q >= 0 && hr_q < kFirstPseudoRegister &&
                safe_span_nregs(f_reg, hr_q, hr_hi) <= 0) {
              cascade_ok = false;
              break;
            }
            const int span_q = std::max(1, cand.qtys[q].death - cand.qtys[q].birth);
            if (ComputeLocalQtyPriority(4096, span_q, cand.qtys[q].size) < min_req) {
              cascade_ok = false;
              break;
            }
            int lo = cand.qtys[q].n_refs, hi = 4096;
            while (lo < hi) {
              const int mid = lo + (hi - lo) / 2;
              if (ComputeLocalQtyPriority(mid, span_q, cand.qtys[q].size) >= min_req) {
                hi = mid;
              } else {
                lo = mid + 1;
              }
            }
            cand.qtys[q].n_refs = lo;
            pri[q] = ComputeLocalQtyPriority(lo, span_q, cand.qtys[q].size);
          }
          if (!cascade_ok) continue;
        }
        if (SimulateLocalBlockAlloc(cand, nullptr) > before_mis) continue;
        bool overflow = false;
        for (size_t q = 0; q < cand.qtys.size(); ++q) {
          const int delta = cand.qtys[q].n_refs - lm->qtys[q].n_refs;
          if (delta > 0) {
            const int target_p = (static_cast<int>(q) == q_p) ? p : cand.qtys[q].first_reg;
            if (dst_out->sideband.reg_n_refs[target_p] + delta > 4096) {
              overflow = true;
              break;
            }
            dst_out->sideband.reg_n_refs[target_p] += delta;
          }
        }
        if (overflow) {
          dst_out->sideband.reg_n_refs = saved_refs;
          dst_out->sideband.reg_live_length = saved_lens;
          continue;
        }
        if (VerifyOrRollbackGlobalAllocRefs(rctx, dst_out, saved_refs, saved_lens)) {
          resolved_hr = true;
          break;
        }
      }
    }
    if (!resolved_hr) {
      all_resolved = false;
      break;
    }
  }
  if (!all_resolved) {
    dst_out->sideband.reg_n_refs = orig_refs;
    dst_out->sideband.reg_live_length = orig_lens;
  }
  return all_resolved;
}

// Mirrors `reload1.c:1629-1742, 1809-1875, 3445-3508, 3606-3712`
// (`order_regs_for_reload`, `spill_hard_reg`, `max_groups`, `max_needs`):
// `base_greg_cfg.sideband.spill_slots` records the exact pseudos evicted from
// their pre-reload hard registers by `reload`. A hard register `hr` covered
// exclusively by `spill_slots` pseudos in `base_greg_cfg.sideband.reg_renumber`
// must precede every competing non-spilled eligible hard register `hr_keep` in
// `potential_reload_regs` (`(uses[hr], hr) < (uses[hr_keep], hr_keep)`), either
// as an even-aligned 2-reg group start `(hr, hr + 1)` (`reload1.c:1708-1726`)
// or as a single-register spill (`reload1.c:1809-1875`).
// Mirrors `reload1.c:3594-3638` (`hard_reg_use_compare` /
// `order_regs_for_reload`), `global.c:594-608` (`allocno_compare`), and
// `global.c:1115-1156` (`find_reg` local-alloc eviction): when a global
// allocno assigned to a proven spill hard register (`spilled_hrs`) was bumped
// above its natural `orig_reg_n_refs` during priority reconciliation and
// inverted `order_regs_for_reload` against kept hard registers, lower it back
// to `orig_reg_n_refs` — first scaling `reg_live_length` to preserve
// `allocno_compare` priority, and if that raises `n_refs / live_length` above
// a local-eviction density cap (`global.c:1115-1156`), scaling
// `reg_live_length` to preserve `orig_refs / new_len <= cur_refs / cur_len` —
// committing iff `SimulateGlobalAlloc` does not regress and
// `has_spill_inversion` clears.
template <typename HasSpillInversionFn, typename PreservesLocalBlockAllocsFn>
bool TryLowerBumpedSpilledHardRegOwners(
    const ReloadOrderContext& rctx, const absl::flat_hash_map<int, int>& orig_reg_n_refs,
    const HardRegSet& spilled_hrs, const HardRegSet& call_used,
    const absl::btree_set<int>& equiv_doubled, bool allow_cfg_live_len_scale,
    const HasSpillInversionFn& has_spill_inversion,
    const PreservesLocalBlockAllocsFn& preserves_all_local_block_allocs,
    RtlControlFlowGraph* dst_out) {
  const auto saved_refs = dst_out->sideband.reg_n_refs;
  const auto saved_lens = dst_out->sideband.reg_live_length;
  std::vector<std::pair<int, int>> sorted_renumber(rctx.base_greg_cfg.sideband.reg_renumber.begin(),
                                                   rctx.base_greg_cfg.sideband.reg_renumber.end());
  std::sort(sorted_renumber.begin(), sorted_renumber.end());
  for (const bool preserve_density : {false, true}) {
    dst_out->sideband.reg_n_refs = saved_refs;
    dst_out->sideband.reg_live_length = saved_lens;
    bool lowered_any = false;
    bool scaled_any_len = false;
    for (const auto& [p, p_hr] : sorted_renumber) {
      if (p < kFirstPseudoRegister || p_hr < 0 || dst_out->sideband.reg_renumber.contains(p)) {
        continue;
      }
      const int p_nregs = HardRegnoNregs(p_hr, rctx.PseudoMode(p), rctx.mips_cfg);
      bool all_spilled = true;
      for (int k = p_hr; k < p_hr + p_nregs && k < kFirstPseudoRegister; ++k) {
        if (!spilled_hrs.TestBit(k)) {
          all_spilled = false;
          break;
        }
      }
      if (!all_spilled) {
        continue;
      }
      const auto rit = dst_out->sideband.reg_n_refs.find(p);
      const auto oit = orig_reg_n_refs.find(p);
      if (rit == dst_out->sideband.reg_n_refs.end() || oit == orig_reg_n_refs.end() ||
          oit->second <= 0 || rit->second <= oit->second) {
        continue;
      }
      const int cur_refs = rit->second;
      const int orig_refs = oit->second;
      if (equiv_doubled.contains(p) && ((cur_refs == 2) != (orig_refs == 2))) {
        continue;
      }
      const auto cc_it = dst_out->sideband.reg_n_calls_crossed.find(p);
      const int cc = (cc_it != dst_out->sideband.reg_n_calls_crossed.end()) ? cc_it->second : 0;
      if (rctx.mips_cfg.caller_saves && cc > 0 && call_used.TestBit(p_hr) && orig_refs <= 4 * cc) {
        continue;
      }
      rit->second = orig_refs;
      if (allow_cfg_live_len_scale || !rctx.HasCfgSchedLiveLength(p)) {
        const auto lit = dst_out->sideband.reg_live_length.find(p);
        if (lit != dst_out->sideband.reg_live_length.end() && lit->second > 0) {
          scaled_any_len = true;
          if (!preserve_density) {
            const int sz = std::max(1, PseudoRegnoSize(rctx.PseudoMode(p), rctx.mips_cfg));
            ScaleLiveLengthToPreservePriority(cur_refs, orig_refs, sz, &lit->second);
          } else {
            const int64_t cur_len = lit->second;
            int new_len = static_cast<int>(std::clamp<int64_t>(
                (static_cast<int64_t>(orig_refs) * cur_len + cur_refs - 1) / cur_refs, 1, 1000000));
            if (equiv_doubled.contains(p) && (new_len % 2) != 0) {
              new_len = std::min(1000000, new_len + 1);
            }
            lit->second = new_len;
          }
        }
      }
      lowered_any = true;
    }
    if (!lowered_any || (preserve_density && !scaled_any_len)) {
      dst_out->sideband.reg_n_refs = saved_refs;
      dst_out->sideband.reg_live_length = saved_lens;
      return false;
    }
    if (!VerifyOrRollbackGlobalAllocRefs(rctx, dst_out, saved_refs, saved_lens,
                                         /*retry_reconcile=*/false)) {
      continue;
    }
    if (!preserves_all_local_block_allocs()) {
      continue;
    }
    const std::array<int, kFirstPseudoRegister> post_uses = ComputeHardRegUsesFromRefs(
        rctx.base_greg_cfg, dst_out->sideband.reg_n_refs, rctx.pseudo_modes, rctx.mips_cfg);
    if (!has_spill_inversion(post_uses)) {
      return true;
    }
  }
  dst_out->sideband.reg_n_refs = saved_refs;
  dst_out->sideband.reg_live_length = saved_lens;
  return false;
}

void EnforceSpillSlotReloadHardRegOrder(const ReloadOrderContext& rctx,
                                        const absl::flat_hash_map<int, int>& orig_reg_n_refs,
                                        RtlControlFlowGraph* dst_out) {
  if (rctx.base_greg_cfg.sideband.spill_slots.empty()) {
    return;
  }
  absl::btree_set<int> spilled_pseudos;
  for (const RtlSpillSlotInfo& slot : rctx.base_greg_cfg.sideband.spill_slots) {
    if (slot.recovered_pseudo_regno >= kFirstPseudoRegister) {
      spilled_pseudos.insert(slot.recovered_pseudo_regno);
    }
  }
  if (spilled_pseudos.empty()) {
    return;
  }
  HardRegSet spilled_cover;
  HardRegSet kept_cover;
  for (const auto& [p, hr] : rctx.base_greg_cfg.sideband.reg_renumber) {
    if (p < kFirstPseudoRegister || hr < 0 || hr >= kFirstPseudoRegister) {
      continue;
    }
    const int nregs = HardRegnoNregs(hr, rctx.PseudoMode(p), rctx.mips_cfg);
    HardRegSet* target = spilled_pseudos.contains(p) ? &spilled_cover : &kept_cover;
    for (int k = hr; k < hr + nregs && k < kFirstPseudoRegister; ++k) {
      target->SetBit(k);
    }
  }
  HardRegSet spilled_hrs;
  spilled_hrs.lo = spilled_cover.lo & ~kept_cover.lo;
  spilled_hrs.hi = spilled_cover.hi & ~kept_cover.hi;
  if ((spilled_hrs.lo | spilled_hrs.hi) == 0) {
    return;
  }
  const auto in_cls = [](int cls, int r) {
    return cls == 0 ? (r >= kFirstFprRegnum && r <= kLastFprRegnum)
                    : (r >= 2 && r < kFirstFprRegnum);
  };
  HardRegSet explicitly_used;
  ComputeZeroFreeReloadClasses(*dst_out, rctx.orig_uses, rctx.mips_cfg, &explicitly_used);
  HardRegSet bad_spill = FixedRegSet(rctx.mips_cfg);
  bad_spill.Ior(explicitly_used);
  bad_spill.SetBit(kFramePointerRegnum);
  const HardRegSet call_used = CallUsedRegSet(rctx.mips_cfg);

  const std::array<int, kFirstPseudoRegister> init_uses = ComputeHardRegUsesFromRefs(
      rctx.base_greg_cfg, dst_out->sideband.reg_n_refs, rctx.pseudo_modes, rctx.mips_cfg);
  std::array<std::vector<int>, 2> spilled_group_starts;
  std::array<std::vector<int>, 2> spilled_singles;
  std::array<bool, 2> class_has_two_reg_groups = {false, false};
  std::array<RegModeInfo, 2> class_group_modes = {
      RegModeInfo{RtlMachineMode::kDf, ""},
      RegModeInfo{RtlMachineMode::kDi, ""},
  };
  for (int cls = 0; cls < 2; ++cls) {
    const int sample_r = (cls == 0) ? kFirstFprRegnum : 2;
    bool has_groups = (HardRegnoNregs(sample_r, class_group_modes[cls], rctx.mips_cfg) == 2);
    if (has_groups && cls == 1) {
      bool any_multi_word_gpr_pseudo = false;
      for (const auto& [p, pmode] : rctx.pseudo_modes) {
        if (p < kFirstPseudoRegister || HardRegnoNregs(2, pmode, rctx.mips_cfg) < 2) {
          continue;
        }
        const auto rit = rctx.base_greg_cfg.sideband.reg_renumber.find(p);
        if (rit == rctx.base_greg_cfg.sideband.reg_renumber.end() ||
            !in_cls(/*cls=*/0, rit->second)) {
          any_multi_word_gpr_pseudo = true;
          break;
        }
      }
      if (!any_multi_word_gpr_pseudo) {
        has_groups = false;
      }
    }
    class_has_two_reg_groups[cls] = has_groups;
    HardRegSet grouped_spills;
    for (int hr = 0; hr < kFirstPseudoRegister; ++hr) {
      if (!in_cls(cls, hr) || bad_spill.TestBit(hr) || !spilled_hrs.TestBit(hr) ||
          init_uses[hr] <= 0 || grouped_spills.TestBit(hr)) {
        continue;
      }
      if (has_groups && (hr % 2 == 0) && hr + 1 < kFirstPseudoRegister && in_cls(cls, hr + 1) &&
          spilled_hrs.TestBit(hr + 1) && !bad_spill.TestBit(hr + 1) &&
          HardRegnoModeOk(hr, class_group_modes[cls], rctx.mips_cfg)) {
        spilled_group_starts[cls].push_back(hr);
        grouped_spills.SetBit(hr);
        grouped_spills.SetBit(hr + 1);
      } else {
        spilled_singles[cls].push_back(hr);
      }
    }
  }
  auto min_required_uses_for_kept = [&](int cls, int hr_keep,
                                        const std::array<int, kFirstPseudoRegister>& uses) -> int {
    int req = uses[hr_keep];
    for (int hr_sp : spilled_singles[cls]) {
      if (uses[hr_sp] > 0 && std::tie(uses[hr_keep], hr_keep) < std::tie(uses[hr_sp], hr_sp)) {
        req = std::max(req, uses[hr_sp] + (hr_sp > hr_keep ? 1 : 0));
      }
    }
    const bool eligible_group_start =
        class_has_two_reg_groups[cls] && (hr_keep % 2 == 0) && hr_keep + 1 < kFirstPseudoRegister &&
        in_cls(cls, hr_keep + 1) && !bad_spill.TestBit(hr_keep + 1) &&
        !spilled_hrs.TestBit(hr_keep + 1) &&
        HardRegnoModeOk(hr_keep, class_group_modes[cls], rctx.mips_cfg);
    if (eligible_group_start) {
      for (int hr_sp : spilled_group_starts[cls]) {
        if (uses[hr_sp] > 0 && std::tie(uses[hr_keep], hr_keep) < std::tie(uses[hr_sp], hr_sp)) {
          req = std::max(req, uses[hr_sp] + (hr_sp > hr_keep ? 1 : 0));
        }
      }
    }
    return req;
  };
  auto has_spill_inversion = [&](const std::array<int, kFirstPseudoRegister>& uses) -> bool {
    for (int cls = 0; cls < 2; ++cls) {
      if (spilled_group_starts[cls].empty() && spilled_singles[cls].empty()) continue;
      for (int hr = 0; hr < kFirstPseudoRegister; ++hr) {
        if (!in_cls(cls, hr) || bad_spill.TestBit(hr) || spilled_hrs.TestBit(hr) || uses[hr] <= 0) {
          continue;
        }
        if (min_required_uses_for_kept(cls, hr, uses) > uses[hr]) {
          return true;
        }
      }
    }
    return false;
  };
  if (!has_spill_inversion(init_uses)) {
    return;
  }

  const auto saved_refs = dst_out->sideband.reg_n_refs;
  const auto saved_lens = dst_out->sideband.reg_live_length;
  auto preserves_all_local_block_allocs = [&]() {
    absl::btree_set<size_t> checked_blocks;
    for (const auto& [p, new_r] : dst_out->sideband.reg_n_refs) {
      const auto oit = saved_refs.find(p);
      const int old_r = (oit != saved_refs.end()) ? oit->second : 0;
      const auto nlit = dst_out->sideband.reg_live_length.find(p);
      const auto olit = saved_lens.find(p);
      const int new_l = (nlit != dst_out->sideband.reg_live_length.end()) ? nlit->second : 0;
      const int old_l = (olit != saved_lens.end()) ? olit->second : 0;
      if (new_r == old_r && new_l == old_l) continue;
      const auto sit = rctx.pseudo_summaries.find(p);
      if (sit != rctx.pseudo_summaries.end() && sit->second.blocks_referenced.size() == 1) {
        checked_blocks.insert(*sit->second.blocks_referenced.begin());
      }
    }
    if (checked_blocks.empty()) return true;
    auto tmp_refs = saved_refs;
    auto tmp_lens = saved_lens;
    for (size_t b : checked_blocks) {
      auto cand_lm = rctx.BuildLocalModel(b, dst_out);
      std::swap(dst_out->sideband.reg_n_refs, tmp_refs);
      std::swap(dst_out->sideband.reg_live_length, tmp_lens);
      auto base_lm = rctx.BuildLocalModel(b, dst_out);
      std::swap(dst_out->sideband.reg_n_refs, tmp_refs);
      std::swap(dst_out->sideband.reg_live_length, tmp_lens);
      if (base_lm.has_value() != cand_lm.has_value()) return false;
      if (!base_lm.has_value()) continue;
      absl::btree_map<int, int> base_hr, cand_hr;
      absl::btree_map<std::pair<size_t, size_t>, int> base_scr, cand_scr;
      SimulateLocalBlockAlloc(*base_lm, nullptr, &base_hr, &base_scr);
      SimulateLocalBlockAlloc(*cand_lm, nullptr, &cand_hr, &cand_scr);
      if (base_hr != cand_hr || base_scr != cand_scr) return false;
    }
    return true;
  };
  const absl::btree_set<int> equiv_doubled =
      CollectRegEquivDoubledPseudos(*dst_out, rctx.parsed_cache);
  auto try_enforce = [&](bool allow_cfg_live_len_scale, bool retry_reconcile,
                         int ref_scale = 1) -> bool {
    dst_out->sideband.reg_n_refs = saved_refs;
    dst_out->sideband.reg_live_length = saved_lens;
    if (ref_scale > 1) {
      for (auto& [p, refs] : dst_out->sideband.reg_n_refs) {
        if (p < kFirstPseudoRegister || refs <= 0) continue;
        if (equiv_doubled.contains(p) && refs == 2) continue;
        const auto cc_it = dst_out->sideband.reg_n_calls_crossed.find(p);
        const int cc = (cc_it != dst_out->sideband.reg_n_calls_crossed.end()) ? cc_it->second : 0;
        if (rctx.mips_cfg.caller_saves && cc > 0 && refs <= 4 * cc) {
          const auto hr_it = rctx.base_greg_cfg.sideband.reg_renumber.find(p);
          if (hr_it != rctx.base_greg_cfg.sideband.reg_renumber.end() && hr_it->second >= 0 &&
              hr_it->second < kFirstPseudoRegister && call_used.TestBit(hr_it->second)) {
            continue;
          }
        }
        if (refs > 4096 / ref_scale) {
          dst_out->sideband.reg_n_refs = saved_refs;
          dst_out->sideband.reg_live_length = saved_lens;
          return false;
        }
        refs *= ref_scale;
      }
    }
    std::array<int, kFirstPseudoRegister> cur_uses =
        (ref_scale > 1)
            ? ComputeHardRegUsesFromRefs(rctx.base_greg_cfg, dst_out->sideband.reg_n_refs,
                                         rctx.pseudo_modes, rctx.mips_cfg)
            : init_uses;
    bool bumped_any = false;
    for (int iter = 0; iter < 8; ++iter) {
      bool iter_changed = false;
      for (int cls = 0; cls < 2; ++cls) {
        if (spilled_group_starts[cls].empty() && spilled_singles[cls].empty()) continue;
        for (int hr_keep = 0; hr_keep < kFirstPseudoRegister; ++hr_keep) {
          if (!in_cls(cls, hr_keep) || bad_spill.TestBit(hr_keep) || spilled_hrs.TestBit(hr_keep) ||
              cur_uses[hr_keep] <= 0) {
            continue;
          }
          const int need_target = min_required_uses_for_kept(cls, hr_keep, cur_uses);
          const int need_delta = need_target - cur_uses[hr_keep];
          if (need_delta <= 0) continue;
          auto find_owner = [&](bool want_global) {
            int best_p = -1;
            int best_hr = -1;
            int best_single_blk = 2;
            int best_nregs = kFirstPseudoRegister;
            int best_refs = -1;
            for (const auto& [p, p_hr] : rctx.base_greg_cfg.sideband.reg_renumber) {
              if (p < kFirstPseudoRegister || p_hr < 0 || spilled_pseudos.contains(p)) continue;
              const bool is_global = !dst_out->sideband.reg_renumber.contains(p);
              if (is_global != want_global) continue;
              const int p_nregs = HardRegnoNregs(p_hr, rctx.PseudoMode(p), rctx.mips_cfg);
              if (hr_keep < p_hr || hr_keep >= p_hr + p_nregs) continue;
              bool overlaps_spilled = false;
              for (int k = p_hr; k < p_hr + p_nregs && k < kFirstPseudoRegister; ++k) {
                if (spilled_hrs.TestBit(k)) overlaps_spilled = true;
              }
              if (overlaps_spilled) continue;
              const auto rit = dst_out->sideband.reg_n_refs.find(p);
              if (rit == dst_out->sideband.reg_n_refs.end() || rit->second <= 0) continue;
              if (equiv_doubled.contains(p) && rit->second == 2) continue;
              const auto cc_it = dst_out->sideband.reg_n_calls_crossed.find(p);
              const int cc =
                  (cc_it != dst_out->sideband.reg_n_calls_crossed.end()) ? cc_it->second : 0;
              if (rctx.mips_cfg.caller_saves && cc > 0 && call_used.TestBit(p_hr) &&
                  rit->second <= 4 * cc) {
                continue;
              }
              const auto sit = rctx.pseudo_summaries.find(p);
              const int is_single_blk =
                  (sit != rctx.pseudo_summaries.end() && sit->second.blocks_referenced.size() == 1)
                      ? 1
                      : 0;
              if (best_p < 0 ||
                  std::make_tuple(p_nregs, is_single_blk, -rit->second, p) <
                      std::make_tuple(best_nregs, best_single_blk, -best_refs, best_p)) {
                best_p = p;
                best_hr = p_hr;
                best_single_blk = is_single_blk;
                best_nregs = p_nregs;
                best_refs = rit->second;
              }
            }
            return std::make_tuple(best_p, best_hr, best_nregs, best_refs);
          };
          auto [best_p, best_hr, best_nregs, best_refs] = find_owner(/*want_global=*/true);
          if (best_p < 0) {
            std::tie(best_p, best_hr, best_nregs, best_refs) = find_owner(/*want_global=*/false);
          }
          if (best_p < 0) continue;
          const int new_refs = std::min(4096, best_refs + need_delta);
          if (new_refs <= best_refs) continue;
          dst_out->sideband.reg_n_refs[best_p] = new_refs;
          if (allow_cfg_live_len_scale || !rctx.HasCfgSchedLiveLength(best_p)) {
            const auto lit = dst_out->sideband.reg_live_length.find(best_p);
            if (lit != dst_out->sideband.reg_live_length.end() && lit->second > 0) {
              const int sz = std::max(1, PseudoRegnoSize(rctx.PseudoMode(best_p), rctx.mips_cfg));
              ScaleLiveLengthToPreservePriority(best_refs, new_refs, sz, &lit->second);
            }
          }
          for (int k = best_hr; k < best_hr + best_nregs && k < kFirstPseudoRegister; ++k) {
            cur_uses[k] += (new_refs - best_refs);
          }
          bumped_any = true;
          iter_changed = true;
        }
      }
      if (!iter_changed) break;
    }
    if (!bumped_any) return false;
    if (!allow_cfg_live_len_scale && retry_reconcile) {
      RestoreMonotoneAllocnoOrderWithLockedLength(rctx, dst_out, spilled_hrs);
    }
    if (!VerifyOrRollbackGlobalAllocRefs(rctx, dst_out, saved_refs, saved_lens, retry_reconcile)) {
      return false;
    }
    if (!preserves_all_local_block_allocs()) {
      dst_out->sideband.reg_n_refs = saved_refs;
      dst_out->sideband.reg_live_length = saved_lens;
      return false;
    }
    if (!allow_cfg_live_len_scale && retry_reconcile) {
      for (const auto& [regno, prev_len] : saved_lens) {
        if (prev_len > 0 && rctx.HasCfgSchedLiveLength(regno)) {
          const auto lit = dst_out->sideband.reg_live_length.find(regno);
          if (lit == dst_out->sideband.reg_live_length.end() || lit->second != prev_len) {
            dst_out->sideband.reg_n_refs = saved_refs;
            dst_out->sideband.reg_live_length = saved_lens;
            return false;
          }
        }
      }
    }
    const std::array<int, kFirstPseudoRegister> post_uses = ComputeHardRegUsesFromRefs(
        rctx.base_greg_cfg, dst_out->sideband.reg_n_refs, rctx.pseudo_modes, rctx.mips_cfg);
    if (has_spill_inversion(post_uses)) {
      dst_out->sideband.reg_n_refs = saved_refs;
      dst_out->sideband.reg_live_length = saved_lens;
      return false;
    }
    return true;
  };
  // Under `flag_schedule_insns` (`sched.c:4915-4947`), `sched1` unconditionally
  // overwrites every positive CFG `reg_live_length` entry with
  // `sched_reg_live_length`. Before falling back to live-length scaling, try
  // uniform power-of-2 `reg_n_refs` scaling (`ref_scale in {2, 4, 8, 16}`),
  // which shifts `FloorLog2(n_refs)` (`global.c:594-601`) uniformly (`+k`) to
  // smooth low-`n_refs` priority cliffs while preserving `reload1.c:3606-3712`
  // order and leaving all positive CFG `reg_live_length` entries untouched.
  bool enforced = try_enforce(/*allow_cfg_live_len_scale=*/!rctx.mips_cfg.runs_sched1,
                              /*retry_reconcile=*/false);
  if (!enforced) {
    enforced = try_enforce(/*allow_cfg_live_len_scale=*/false, /*retry_reconcile=*/true);
  }
  if (!enforced && rctx.mips_cfg.runs_sched1) {
    for (int ref_scale : {2, 4, 8, 16}) {
      if (try_enforce(/*allow_cfg_live_len_scale=*/false, /*retry_reconcile=*/true, ref_scale)) {
        enforced = true;
        break;
      }
    }
  }
  if (!enforced) {
    enforced = try_enforce(/*allow_cfg_live_len_scale=*/true, /*retry_reconcile=*/true);
  }
  if (!enforced && !TryLowerBumpedSpilledHardRegOwners(
                       rctx, orig_reg_n_refs, spilled_hrs, call_used, equiv_doubled,
                       /*allow_cfg_live_len_scale=*/!rctx.mips_cfg.runs_sched1, has_spill_inversion,
                       preserves_all_local_block_allocs, dst_out)) {
    TryLowerBumpedSpilledHardRegOwners(rctx, orig_reg_n_refs, spilled_hrs, call_used, equiv_doubled,
                                       /*allow_cfg_live_len_scale=*/true, has_spill_inversion,
                                       preserves_all_local_block_allocs, dst_out);
  }
}

void PreserveReloadHardRegUseOrderAcrossPhases(
    RtlControlFlowGraph* dst_out, const RtlControlFlowGraph& liveness_cfg,
    const absl::flat_hash_map<int, int>& orig_reg_n_refs, const RtlControlFlowGraph& base_greg_cfg,
    const MipsTargetConfig& mips_cfg, const absl::btree_set<int>& live_at_any_block_start,
    const absl::btree_map<int, PseudoLivenessSummary>& pseudo_summaries,
    const absl::btree_map<int, RegModeInfo>& pseudo_modes,
    const absl::btree_map<int, PseudoRegClassChoice>& float_pseudo_reg_classes,
    const HardRegSet& scratch_hard_regs, const std::array<bool, 2>& class_exhausted,
    const std::array<bool, 2>& strict_reload_order,
    const ParsedGlobalAllocCfg* parsed_cache = nullptr) {
  if (!class_exhausted[0] && !class_exhausted[1] && base_greg_cfg.sideband.spill_slots.empty()) {
    return;
  }
  const std::array<int, kFirstPseudoRegister> orig_uses =
      ComputeHardRegUsesFromRefs(base_greg_cfg, orig_reg_n_refs, pseudo_modes, mips_cfg);
  std::array<int, kFirstPseudoRegister> cur_uses = ComputeHardRegUsesFromRefs(
      base_greg_cfg, dst_out->sideband.reg_n_refs, pseudo_modes, mips_cfg);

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
  const ReloadOrderContext rctx{
      liveness_cfg,
      base_greg_cfg,
      mips_cfg,
      live_at_any_block_start,
      pseudo_summaries,
      pseudo_modes,
      float_pseudo_reg_classes,
      scratch_hard_regs,
      orig_uses,
      before_m,
      before_sim,
      parsed_cache,
  };
  const HardRegSet call_used = CallUsedRegSet(mips_cfg);
  const auto in_cls = [](int cls, int r) {
    return cls == 0 ? (r >= kFirstFprRegnum && r <= kLastFprRegnum)
                    : (r >= 2 && r < kFirstPseudoRegister && r < kFirstFprRegnum);
  };

  std::array<int, 2> global_scales = {1, 1};
  for (int cls = 0; cls < 2; ++cls) {
    if (!class_exhausted[cls]) {
      continue;
    }
    for (int hr_lo = 0; hr_lo < kFirstPseudoRegister; ++hr_lo) {
      if (!in_cls(cls, hr_lo) || orig_uses[hr_lo] <= 0 || cur_uses[hr_lo] <= orig_uses[hr_lo] ||
          ClassifyHardRegOwners(rctx, *dst_out, hr_lo).has_global) {
        continue;
      }
      for (int hr_hi = 0; hr_hi < kFirstPseudoRegister; ++hr_hi) {
        if (hr_hi == hr_lo || !in_cls(cls, hr_hi) || orig_uses[hr_hi] <= 0 ||
            cur_uses[hr_hi] <= 0 ||
            !(std::tie(orig_uses[hr_lo], hr_lo) < std::tie(orig_uses[hr_hi], hr_hi)) ||
            std::tie(cur_uses[hr_lo], hr_lo) < std::tie(cur_uses[hr_hi], hr_hi)) {
          continue;
        }
        const HardRegOwnerBreakdown hi_owners = ClassifyHardRegOwners(rctx, *dst_out, hr_hi);
        if (hi_owners.has_global && hi_owners.global_uses > 0) {
          const int target_hi = cur_uses[hr_lo] + (hr_lo > hr_hi ? 1 : 0);
          const int need_global = std::max(1, target_hi - hi_owners.local_uses);
          const int need_scale = (need_global + hi_owners.global_uses - 1) / hi_owners.global_uses;
          global_scales[cls] = std::max(global_scales[cls], need_scale);
        }
      }
    }
  }

  {
    const auto saved_refs = dst_out->sideband.reg_n_refs;
    const auto saved_lens = dst_out->sideband.reg_live_length;
    bool scaled_global = false;
    for (int cls = 0; cls < 2; ++cls) {
      if (global_scales[cls] <= 1) {
        continue;
      }
      for (const auto& [p, hr] : base_greg_cfg.sideband.reg_renumber) {
        if (p < kFirstPseudoRegister || hr < 0 || !in_cls(cls, hr) ||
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
      VerifyOrRollbackGlobalAllocRefs(rctx, dst_out, saved_refs, saved_lens);
    }
  }

  // Recompute `cur_uses` after uniform global scaling so any global-vs-local
  // inversion introduced by `global_scales` (as well as prior global priority
  // bumps) is restored before `reload1.c:3606` (`order_regs_for_reload`).
  cur_uses = ComputeHardRegUsesFromRefs(base_greg_cfg, dst_out->sideband.reg_n_refs, pseudo_modes,
                                        mips_cfg);
  std::array<int, 2> local_scales = {1, 1};
  std::array<int, kFirstPseudoRegister> inverted_local_deltas{};
  std::array<std::pair<int, int>, 2> min_local_orig_ranks = {
      std::make_pair(std::numeric_limits<int>::max(), kFirstPseudoRegister),
      std::make_pair(std::numeric_limits<int>::max(), kFirstPseudoRegister),
  };
  for (int cls = 0; cls < 2; ++cls) {
    if (!class_exhausted[cls]) {
      continue;
    }
    for (int hr_lo = 0; hr_lo < kFirstPseudoRegister; ++hr_lo) {
      if (!in_cls(cls, hr_lo) || orig_uses[hr_lo] <= 0 || cur_uses[hr_lo] <= orig_uses[hr_lo]) {
        continue;
      }
      const HardRegOwnerBreakdown lo_owners = ClassifyHardRegOwners(rctx, *dst_out, hr_lo);
      if (!lo_owners.has_global) {
        continue;
      }
      for (int hr_hi = 0; hr_hi < kFirstPseudoRegister; ++hr_hi) {
        if (hr_hi == hr_lo || !in_cls(cls, hr_hi) || orig_uses[hr_hi] <= 0 ||
            cur_uses[hr_hi] <= 0 ||
            !(std::tie(orig_uses[hr_lo], hr_lo) < std::tie(orig_uses[hr_hi], hr_hi)) ||
            std::tie(cur_uses[hr_lo], hr_lo) < std::tie(cur_uses[hr_hi], hr_hi)) {
          continue;
        }
        const HardRegOwnerBreakdown hi_owners = ClassifyHardRegOwners(rctx, *dst_out, hr_hi);
        if (hi_owners.has_local && hi_owners.local_uses > 0) {
          const int target_hi = cur_uses[hr_lo] + (hr_lo > hr_hi ? 1 : 0);
          inverted_local_deltas[hr_hi] =
              std::max(inverted_local_deltas[hr_hi], std::max(0, target_hi - cur_uses[hr_hi]));
          // When `hr_lo` is owned by both a local pseudo and a bumped global
          // pseudo (`lo_owners.has_local`) and `hr_hi` has strictly more local
          // uses, uniform scaling from `rank(hr_lo)` preserves relative local
          // `block_alloc` priority while still letting `hr_hi` overtake `hr_lo`.
          const bool scale_mixed_lo =
              lo_owners.has_local && hi_owners.local_uses > lo_owners.local_uses;
          const int net_local =
              scale_mixed_lo ? (hi_owners.local_uses - lo_owners.local_uses) : hi_owners.local_uses;
          const int need_local = scale_mixed_lo
                                     ? std::max(1, (lo_owners.global_uses - hi_owners.global_uses) +
                                                       (hr_lo > hr_hi ? 1 : 0))
                                     : std::max(1, target_hi - hi_owners.global_uses);
          const int need_scale = (need_local + net_local - 1) / net_local;
          local_scales[cls] = std::max(local_scales[cls], need_scale);
          const std::pair<int, int> floor_rank = scale_mixed_lo
                                                     ? std::make_pair(orig_uses[hr_lo], hr_lo)
                                                     : std::make_pair(orig_uses[hr_hi], hr_hi);
          min_local_orig_ranks[cls] = std::min(min_local_orig_ranks[cls], floor_rank);
        }
      }
    }
  }

  if ((local_scales[0] > 1 || local_scales[1] > 1) &&
      !BumpInvertedLocalReloadRegs(rctx, class_exhausted, inverted_local_deltas, dst_out)) {
    auto count_local_mismatches = [&]() {
      int total = 0;
      for (size_t b = 0; b < dst_out->rpo_blocks.size(); ++b) {
        if (auto lm = rctx.BuildLocalModel(b, dst_out); lm.has_value()) {
          total += SimulateLocalBlockAlloc(*lm, nullptr);
        }
      }
      return total;
    };
    const int before_local_mis = count_local_mismatches();
    const auto saved_refs = dst_out->sideband.reg_n_refs;
    const auto saved_lens = dst_out->sideband.reg_live_length;
    auto try_local_scale = [&](bool allow_cfg_live_len_scale) -> bool {
      dst_out->sideband.reg_n_refs = saved_refs;
      dst_out->sideband.reg_live_length = saved_lens;
      bool scaled_local = false;
      for (int cls = 0; cls < 2; ++cls) {
        if (local_scales[cls] <= 1) continue;
        for (const auto& [p, hr] : dst_out->sideband.reg_renumber) {
          if (p < kFirstPseudoRegister || hr < 0 || !in_cls(cls, hr)) continue;
          const int nregs = HardRegnoNregs(hr, rctx.PseudoMode(p), mips_cfg);
          bool qualifies = false;
          for (int k = hr; k < hr + nregs && k < kFirstPseudoRegister; ++k) {
            if (orig_uses[k] > 0 && std::make_pair(orig_uses[k], k) >= min_local_orig_ranks[cls]) {
              qualifies = true;
              break;
            }
          }
          if (!qualifies) continue;
          auto rit = dst_out->sideband.reg_n_refs.find(p);
          if (rit == dst_out->sideband.reg_n_refs.end() || rit->second <= 0) continue;
          const int scaled_val = std::min(4096, rit->second * local_scales[cls]);
          if (scaled_val != rit->second) {
            rit->second = scaled_val;
            if (allow_cfg_live_len_scale || !rctx.HasCfgSchedLiveLength(p)) {
              if (auto lit = dst_out->sideband.reg_live_length.find(p);
                  lit != dst_out->sideband.reg_live_length.end() && lit->second > 0) {
                lit->second = std::min(1000000, lit->second * local_scales[cls]);
              }
            }
            scaled_local = true;
          }
        }
      }
      if (!scaled_local) return true;
      if (count_local_mismatches() > before_local_mis) {
        dst_out->sideband.reg_n_refs = saved_refs;
        dst_out->sideband.reg_live_length = saved_lens;
        return false;
      }
      VerifyOrRollbackGlobalAllocRefs(rctx, dst_out, saved_refs, saved_lens);
      return dst_out->sideband.reg_n_refs != saved_refs;
    };
    try_local_scale(/*allow_cfg_live_len_scale=*/!mips_cfg.runs_sched1);
  }

  BumpInvertedGlobalReloadPairs(rctx, class_exhausted, strict_reload_order, dst_out);
  EnforceSpillSlotReloadHardRegOrder(rctx, orig_reg_n_refs, dst_out);
}

void ReconcileLocalBlockAllocPriorities(
    RtlControlFlowGraph* dst_out, const RtlControlFlowGraph& liveness_cfg,
    const RtlControlFlowGraph& base_greg_cfg, const MipsTargetConfig& mips_cfg,
    const absl::btree_set<int>& live_at_any_block_start,
    const absl::btree_map<int, PseudoLivenessSummary>& pseudo_summaries,
    const absl::btree_map<int, RegModeInfo>& pseudo_modes,
    const absl::btree_map<int, PseudoRegClassChoice>& float_pseudo_reg_classes,
    const std::array<bool, 2>& class_exhausted, const std::array<bool, 2>& strict_reload_order,
    const ParsedGlobalAllocCfg* parsed_cache = nullptr) {
  for (size_t b = 0; b < dst_out->rpo_blocks.size(); ++b) {
    ReconcileSingleBlockLocalPriorities(b, dst_out, liveness_cfg, base_greg_cfg, mips_cfg,
                                        live_at_any_block_start, pseudo_summaries, pseudo_modes,
                                        float_pseudo_reg_classes, class_exhausted,
                                        strict_reload_order, parsed_cache);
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

  bool any_erased = false;
  for (int iter = 0; iter < 8 && HasAnyMismatch(cur_sim); ++iter) {
    absl::btree_set<int> candidates;
    absl::btree_map<std::pair<int, int>, absl::btree_set<int>> candidates_by_group;
    absl::btree_map<int, absl::btree_set<int>> all_feeders_by_allocno;
    absl::btree_set<int> allocnos_with_poisoning_feeder;
    absl::btree_set<int> allocnos_with_same_target_feeder;
    ForEachParsedInsn(
        liveness_cfg, parsed_cache, /*use_live_insns=*/true, [&](const RtlPatternAndNotes& pn) {
          VisitSetPreferenceEdges(pn.pattern, [&](int d_p, int s_p) {
            auto maybe_add = [&](int p_loc, int p_glob) {
              const auto lit = dst_out->sideband.reg_renumber.find(p_loc);
              if (lit == dst_out->sideband.reg_renumber.end() || lit->second < 0) {
                return;
              }
              if (p_glob >= static_cast<int>(cur_m.reg_allocno.size())) {
                return;
              }
              const int a = cur_m.reg_allocno[p_glob];
              if (a < 0 || cur_m.target_hr[a] < 0 || cur_sim.allocno_hr[a] == cur_m.target_hr[a]) {
                return;
              }
              if (cur_m.target_hr[a] != lit->second) {
                if (!HasSurvivingLocalPreference(cur_m, a, p_loc, lit->second)) {
                  return;
                }
                all_feeders_by_allocno[a].insert(p_loc);
                candidates.insert(p_loc);
                candidates_by_group[{a, lit->second}].insert(p_loc);
                allocnos_with_poisoning_feeder.insert(a);
              } else {
                all_feeders_by_allocno[a].insert(p_loc);
                allocnos_with_same_target_feeder.insert(a);
              }
            };
            maybe_add(s_p, d_p);
            maybe_add(d_p, s_p);
          });
        });
    bool improved = false;
    auto try_erase_set = [&](const absl::btree_set<int>& group_pseudos) -> bool {
      std::vector<std::pair<int, int>> saved_group;
      saved_group.reserve(group_pseudos.size());
      for (int p_loc : group_pseudos) {
        if (const auto lit = dst_out->sideband.reg_renumber.find(p_loc);
            lit != dst_out->sideband.reg_renumber.end()) {
          saved_group.emplace_back(p_loc, lit->second);
          dst_out->sideband.reg_renumber.erase(lit);
        }
      }
      if (saved_group.empty()) {
        return false;
      }
      GlobalAllocModel cand_m = BuildGlobalAllocModel(
          *dst_out, liveness_cfg, base_greg_cfg, mips_cfg, pseudo_summaries, pseudo_modes,
          float_pseudo_reg_classes, scratch_hard_regs, parsed_cache);
      const SimResult cand_sim = SimulateGlobalAlloc(cand_m, SortAllocnoOrder(cand_m));
      if (SimScore(cand_sim) < SimScore(cur_sim)) {
        cur_m = std::move(cand_m);
        cur_sim = cand_sim;
        improved = true;
        any_erased = true;
        return true;
      }
      for (const auto& [p_loc, hr] : saved_group) {
        dst_out->sideband.reg_renumber[p_loc] = hr;
      }
      return false;
    };
    // Mirrors `global.c:1573-1618` (`set_preference`): only evict local
    // preference feeders (singleton or multi-pseudo groups) when no
    // `allocno_compare` priority ordering alone can resolve the poisoned global
    // allocno `a` (`SearchBestGlobalAllocOrder` still leaves `a` mismatching),
    // so clean `local_alloc` quantities are never evicted unnecessarily before
    // `ReconcileGlobalAllocPriorities`.
    if (candidates.empty()) {
      break;
    }
    const SimResult best_order_sim =
        SearchBestGlobalAllocOrder(cur_m, SortAllocnoOrder(cur_m), cur_sim).best_sim;
    if (best_order_sim.primary_mismatches == 0) {
      break;
    }
    absl::btree_set<int> unresolved_candidates;
    for (const auto& [group_key, group_pseudos] : candidates_by_group) {
      const int a = group_key.first;
      if (best_order_sim.allocno_hr[a] != cur_m.target_hr[a]) {
        unresolved_candidates.insert(group_pseudos.begin(), group_pseudos.end());
      }
    }
    for (int p_loc : unresolved_candidates) {
      if (try_erase_set({p_loc})) {
        break;
      }
    }
    if (!improved && !candidates_by_group.empty()) {
      for (const auto& [group_key, group_pseudos] : candidates_by_group) {
        const int a = group_key.first;
        if (best_order_sim.allocno_hr[a] == cur_m.target_hr[a]) {
          continue;
        }
        if (group_pseudos.size() >= 2 && try_erase_set(group_pseudos)) {
          break;
        }
      }
      // Mirrors `global.c:781-824, 1573-1618` (`expand_preferences` /
      // `set_preference`): when a mismatching global allocno `a` has both
      // poisoning local feeders (`hr_loc != target_hr[a]`) and same-target
      // local feeders (`hr_loc == target_hr[a]`), erasing only the poisoning
      // locals leaves `set_preference` pre-seeding `hard_reg_preferences[a] |=
      // {target_hr[a]}` before `expand_preferences`, which then propagates
      // `{target_hr[a]}` backward onto the newly globalized poisoning feeders.
      // Try erasing all direct local feeders of `a` atomically.
      if (!improved) {
        for (int a : allocnos_with_poisoning_feeder) {
          if (!allocnos_with_same_target_feeder.contains(a) ||
              best_order_sim.allocno_hr[a] == cur_m.target_hr[a]) {
            continue;
          }
          const auto& all_feeders = all_feeders_by_allocno[a];
          if (all_feeders.size() >= 2 && try_erase_set(all_feeders)) {
            break;
          }
        }
      }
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

// Mirrors `global.c:1535-1605` (`set_preference`): collects undirected pseudo
// pairs `(p, q)` coupled in `(set dest src)` (`dest` vs `src` or `XEXP(src, 0)`
// when `GET_RTX_FORMAT(GET_CODE(src))[0] == 'e'`). Pre-assigning a spilled
// pseudo `p` as an evicted local resident on `hr` injects `hr` into
// `hard_reg_preferences[allocno(q)]` during `global_conflicts` before
// `find_reg` evicts `hr`.
absl::btree_map<int, absl::btree_set<int>> BuildSetPreferencePartners(
    const RtlControlFlowGraph& liveness_cfg, const ParsedGlobalAllocCfg* parsed_cache) {
  absl::btree_map<int, absl::btree_set<int>> partners;
  ForEachParsedInsn(liveness_cfg, parsed_cache, /*use_live_insns=*/true,
                    [&](const RtlPatternAndNotes& pn) {
                      VisitSetPreferenceEdges(pn.pattern, [&](int d_p, int s_p) {
                        partners[s_p].insert(d_p);
                        partners[d_p].insert(s_p);
                      });
                    });
  return partners;
}

int CountPreferencePoisoning(int c_reg, int hr, const GlobalAllocModel& m,
                             const MipsTargetConfig& mips_cfg,
                             const absl::btree_map<int, absl::btree_set<int>>& pref_partners) {
  const auto it = pref_partners.find(c_reg);
  if (it == pref_partners.end()) {
    return 0;
  }
  int poison = 0;
  for (int partner : it->second) {
    if (partner < 0 || partner >= static_cast<int>(m.reg_allocno.size())) {
      continue;
    }
    const int a = m.reg_allocno[partner];
    if (a < 0 || m.target_hr[a] < 0 || m.target_hr[a] == hr) {
      continue;
    }
    if (!HardRegnoModeOk(hr, m.pseudo_modes[partner], mips_cfg) ||
        m.base_hard_reg_conflicts[a].TestBit(hr)) {
      continue;
    }
    const bool in_pref = RegClassContents(m.pref_class[a]).TestBit(hr);
    const bool in_alt =
        m.alt_class[a] != MipsRegClass::kNoRegs && RegClassContents(m.alt_class[a]).TestBit(hr);
    if (in_pref || in_alt) {
      ++poison;
    }
  }
  return poison;
}

// Greedy two-pass disjoint local-resident cover for `TryJointMultiRegLocalEviction`
// (`global.c:614-775, 1102-1157, 1535-1605`): Pass 1 covers every `g(hr')`
// across all `hr in H` first while avoiding `set_preference` poisoning of
// allocated globals; Pass 2 covers any remaining `must_block_spilled` allocnos.
bool AssignJointEvictionLocals(const GlobalAllocModel& joint_m,
                               const std::vector<JointEvictorEntry>& valid_entries,
                               const absl::btree_set<int>& h_valid_set,
                               const absl::btree_map<int, std::vector<int>>& spilled_by_hr,
                               const absl::btree_map<int, std::vector<int>>& displaced_by_hr,
                               const SimResult& cur_sim, const MipsTargetConfig& mips_cfg,
                               const absl::flat_hash_map<int, int>& reg_n_deaths,
                               const absl::btree_set<int>& live_at_any_block_start,
                               const absl::btree_map<int, PseudoLivenessSummary>& pseudo_summaries,
                               const absl::btree_set<int>& suppressed_equiv_pseudos,
                               const absl::btree_map<int, absl::btree_set<int>>& pref_partners,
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
    int best_poison = INT_MAX;
    int best_g_hits = 0;
    int best_s_hits = 0;
    int best_len = -1;
    for (int a_c = 0; a_c < joint_m.max_allocno; ++a_c) {
      if (joint_m.target_hr[a_c] >= 0 || joint_m.allocno_size[a_c] != 1 ||
          used_local_allocnos.contains(a_c) || joint_m.allocno_live_length[a_c] <= 0) {
        continue;
      }
      const int c_reg = joint_m.allocno_reg[a_c];
      if (!IsEligibleLocalAllocResident(c_reg, reg_n_deaths, live_at_any_block_start,
                                        pseudo_summaries, &joint_m, a_c) ||
          !HardRegnoModeOk(hr, joint_m.pseudo_modes[c_reg], mips_cfg) ||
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
      const int poison = CountPreferencePoisoning(c_reg, hr, joint_m, mips_cfg, pref_partners);
      const int clen = joint_m.allocno_live_length[a_c];
      const bool better =
          (best_c < 0) || (poison < best_poison) ||
          (poison == best_poison && g_hits > best_g_hits) ||
          (poison == best_poison && g_hits == best_g_hits && s_hits > best_s_hits) ||
          (poison == best_poison && g_hits == best_g_hits && s_hits == best_s_hits &&
           clen > best_len);
      if (better) {
        best_c = a_c;
        best_poison = poison;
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
    const ParsedGlobalAllocCfg* parsed_cache, RtlControlFlowGraph* cand_cfg) {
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
  ForEachParsedInsn(
      liveness_cfg, parsed_cache, /*use_live_insns=*/true, [&](const RtlPatternAndNotes& pn) {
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
            // Mirrors `global.c:1141-1150`: evicting `want_hr in h_valid_set`
            // clears `reg_renumber[k] = -1` for every local resident `k` on
            // `want_hr`, so a surviving `base_greg_cfg` local cannot be restored
            // onto an evicted hard register.
            if (h_valid_set.contains(want_hr) || cand_cfg->sideband.reg_renumber.contains(a_p) ||
                a_p >= static_cast<int>(fast_m.reg_allocno.size())) {
              return;
            }
            const int aa = fast_m.reg_allocno[a_p];
            if (aa < 0 || !IsEligibleLocalAllocResident(a_p, cand_cfg->sideband.reg_n_deaths,
                                                        live_at_any_block_start, pseudo_summaries,
                                                        &fast_m, aa)) {
              return;
            }
            const auto bit = base_greg_cfg.sideband.reg_renumber.find(a_p);
            if (bit == base_greg_cfg.sideband.reg_renumber.end() || bit->second != want_hr ||
                fast_m.allocno_size[aa] != 1 ||
                !HardRegnoModeOk(want_hr, fast_m.pseudo_modes[a_p], mips_cfg) ||
                fast_m.base_hard_reg_conflicts[aa].TestBit(want_hr)) {
              return;
            }
            anchor_cands_by_hr[want_hr].push_back(a_p);
          };
          maybe_anchor(d_p, s_p);
          maybe_anchor(s_p, d_p);
        };
        if (pn.pattern.op == RtlOp::kSet) {
          check_set(pn.pattern);
        } else if (pn.pattern.op == RtlOp::kParallel) {
          for (const RtlExpr& ch : pn.pattern.children) {
            check_set(ch);
          }
        }
      });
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

  int max_spilled_pri = 0;
  for (int a = 0; a < joint_m.max_allocno; ++a) {
    if (joint_m.target_hr[a] >= 0 || joint_m.allocno_size[a] != 1) {
      continue;
    }
    const HardRegSet ps = RegClassContents(joint_m.pref_class[a]);
    bool hits_h = false;
    for (int h : h_valid_set) {
      if (ps.TestBit(h)) {
        hits_h = true;
        break;
      }
    }
    if (hits_h) {
      max_spilled_pri = std::max(
          max_spilled_pri, ComputeAllocnoPriority(joint_m.allocno_n_refs[a],
                                                  std::max(1, joint_m.allocno_live_length[a]), 1));
    }
  }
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
    const int min_target_pri = (idx == 0) ? std::max(1, max_spilled_pri + 1) : (prev_pri + 64);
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
    const HardRegSet& scratch_hard_regs,
    const absl::btree_map<int, absl::btree_set<int>>& pref_partners, RtlControlFlowGraph* dst_out,
    GlobalAllocModel* cur_m, SimResult* cur_sim, RtlControlFlowGraph* best_cfg, SimResult* best_sim,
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
    if (IsEligibleLocalAllocResident(p, dst_out->sideband.reg_n_deaths, live_at_any_block_start,
                                     pseudo_summaries)) {
      const auto sit = pseudo_summaries.find(p);
      if (sit != pseudo_summaries.end() && sit->second.death_insn_idx > sit->second.def_insn_idx) {
        suppressed_equiv_pseudos.insert(p);
      }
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
      for (int b : joint_m.sym_conflict_neighbors[e.a_g]) {
        if (b != e.a_g && joint_m.target_hr[b] >= 0) {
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
        for (int b : joint_m.sym_conflict_neighbors[a_s]) {
          if (b != a_s && joint_m.target_hr[b] >= 0) {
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
  if (!AssignJointEvictionLocals(
          joint_m, valid_entries, h_valid_set, spilled_by_hr, displaced_by_hr, *cur_sim, mips_cfg,
          dst_out->sideband.reg_n_deaths, live_at_any_block_start, pseudo_summaries,
          suppressed_equiv_pseudos, pref_partners, &locals_by_hr)) {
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
                                           pseudo_summaries, parsed_cache, &cand_cfg)) {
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
    const HardRegSet& scratch_hard_regs,
    const absl::btree_map<int, absl::btree_set<int>>& pref_partners,
    const ParsedGlobalAllocCfg* parsed_cache, const RtlControlFlowGraph* shared_probe_cfg,
    const GlobalAllocModel* shared_probe_m, int* reconcile_budget, RtlControlFlowGraph* dst_out,
    GlobalAllocModel* cur_m, SimResult* cur_sim, RtlControlFlowGraph* best_cfg,
    SimResult* best_sim) {
  auto eval_cfg = [&](const RtlControlFlowGraph& cfg) {
    GlobalAllocModel m = BuildGlobalAllocModel(
        cfg, liveness_cfg, base_greg_cfg, mips_cfg, pseudo_summaries, pseudo_modes,
        float_pseudo_reg_classes, scratch_hard_regs, parsed_cache);
    SimResult sim = m.max_allocno > 0 ? SimulateGlobalAlloc(m, SortAllocnoOrder(m)) : SimResult{};
    return std::make_pair(std::move(m), std::move(sim));
  };

  std::optional<RtlControlFlowGraph> owned_probe_cfg;
  std::optional<GlobalAllocModel> owned_probe_m;
  const RtlControlFlowGraph* probe_cfg_ptr = shared_probe_cfg;
  const GlobalAllocModel* probe_m_ptr = shared_probe_m;
  if (probe_cfg_ptr == nullptr || probe_m_ptr == nullptr ||
      probe_cfg_ptr->sideband.reg_renumber.contains(g_reg)) {
    owned_probe_cfg = (probe_cfg_ptr != nullptr) ? *probe_cfg_ptr : *dst_out;
    owned_probe_cfg->sideband.reg_renumber.erase(g_reg);
    if (probe_cfg_ptr == nullptr) {
      // Mirrors `global.c:1141-1150`: evicting `hr` clears `reg_renumber[k]
      // = -1` for every pseudo `k` whose hard-reg range covers `hr`. Promote
      // any surviving target-bearing local resident covering `hr` to global
      // so it enters `probe_m` as a disjoint peer (delayed behind `g_reg`
      // and re-allocated to `hr` after eviction) rather than being
      // permanently killed as collateral damage.
      std::vector<int> surviving_hr_locals;
      for (const auto& [p, r] : owned_probe_cfg->sideband.reg_renumber) {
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
        owned_probe_cfg->sideband.reg_renumber.erase(p);
      }
    }
    owned_probe_m = BuildGlobalAllocModel(*owned_probe_cfg, liveness_cfg, base_greg_cfg, mips_cfg,
                                          pseudo_summaries, pseudo_modes, float_pseudo_reg_classes,
                                          scratch_hard_regs, parsed_cache);
    probe_cfg_ptr = &(*owned_probe_cfg);
    probe_m_ptr = &(*owned_probe_m);
  }
  const RtlControlFlowGraph& probe_cfg = *probe_cfg_ptr;
  const GlobalAllocModel& probe_m = *probe_m_ptr;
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
    potentially_used.Ior(probe_m.fixed_regs);
    potentially_used.Ior(probe_m.no_global_alloc_regs);
    if (probe_m.allocno_calls_crossed[a_g] > 0 &&
        (!mips_cfg.caller_saves || !probe_m.call_used_regs.TestBit(hr) ||
         probe_m.allocno_n_refs[a_g] <= 4 * probe_m.allocno_calls_crossed[a_g])) {
      potentially_used.Ior(probe_m.call_used_regs);
    }
    for (int r = 0; r < kFirstPseudoRegister; ++r) {
      if (probe_m.base_local_reg_n_refs[r] != 0) {
        potentially_used.SetBit(r);
      }
    }
    for (int b : probe_m.sym_conflict_neighbors[a_g]) {
      if (b != a_g && probe_m.target_hr[b] >= 0) {
        const int b_hr = probe_m.target_hr[b];
        const int b_nw =
            HardRegnoNregs(b_hr, probe_m.pseudo_modes[probe_m.allocno_reg[b]], mips_cfg);
        for (int w = 0; w < b_nw && b_hr + w < kFirstPseudoRegister; ++w) {
          potentially_used.SetBit(b_hr + w);
        }
      }
    }
    const HardRegSet pref_set = RegClassContents(probe_m.pref_class[a_g]);
    const HardRegSet& g_mode_ok = probe_m.allocno_mode_ok[a_g];
    for (int r = 0; r < kFirstPseudoRegister; ++r) {
      if (r != hr && pref_set.TestBit(r) && !potentially_used.TestBit(r) && g_mode_ok.TestBit(r)) {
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
    int poison = 0;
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
    if (!IsEligibleLocalAllocResident(l_reg, dst_out->sideband.reg_n_deaths,
                                      live_at_any_block_start, pseudo_summaries, &probe_m, a_l) ||
        !HardRegnoModeOk(hr, probe_m.pseudo_modes[l_reg], mips_cfg) || !conflicts(a_g, a_l) ||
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
      const int poison = CountPreferencePoisoning(l_reg, hr, probe_m, mips_cfg, pref_partners);
      case1_cands.push_back({poison, hits, probe_m.allocno_live_length[a_l], l_reg});
    }
  }
  std::sort(case1_cands.begin(), case1_cands.end(),
            [](const RankedLocalCand& a, const RankedLocalCand& b) {
              return std::make_tuple(-a.poison, a.hits, a.live_len, -a.regno) >
                     std::make_tuple(-b.poison, b.hits, b.live_len, -b.regno);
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
    if (a_s < 0 ||
        !IsEligibleLocalAllocResident(s_reg, dst_out->sideband.reg_n_deaths,
                                      live_at_any_block_start, pseudo_summaries, &probe_m, a_s) ||
        !HardRegnoModeOk(hr, probe_m.pseudo_modes[s_reg], mips_cfg) || conflicts(a_g, a_s) ||
        conflicts_disjoint_peer(a_s)) {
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
      if (!IsEligibleLocalAllocResident(b_reg, dst_out->sideband.reg_n_deaths,
                                        live_at_any_block_start, pseudo_summaries, &probe_m, a_b) ||
          !HardRegnoModeOk(hr, probe_m.pseudo_modes[b_reg], mips_cfg) || conflicts(a_g, a_b) ||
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
    if (!IsEligibleLocalAllocResident(lg_reg, dst_out->sideband.reg_n_deaths,
                                      live_at_any_block_start, pseudo_summaries, &probe_m, a_lg) ||
        !HardRegnoModeOk(hr, probe_m.pseudo_modes[lg_reg], mips_cfg) || !conflicts(a_g, a_lg) ||
        conflicts_disjoint_peer(a_lg)) {
      continue;
    }
    if (std::find(eligible_s.begin(), eligible_s.end(), lg_reg) != eligible_s.end()) {
      continue;
    }
    const int poison = CountPreferencePoisoning(lg_reg, hr, probe_m, mips_cfg, pref_partners);
    case2_lg_cands.push_back({poison, 1, probe_m.allocno_live_length[a_lg], lg_reg});
  }
  std::sort(case2_lg_cands.begin(), case2_lg_cands.end(),
            [](const RankedLocalCand& a, const RankedLocalCand& b) {
              return std::make_tuple(-a.poison, a.live_len, -a.regno) >
                     std::make_tuple(-b.poison, b.live_len, -b.regno);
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

// Mirrors `global.c:388, 1141-1150`: when a spilled (`target_hr == -1`)
// single-reg pseudo `s_reg` escaped onto a free hard register because it was
// left unallocated before `global_alloc`, piggyback `s_reg` onto an already-
// evicted hard register `hr` (disjoint from all existing residents of `hr` via
// `!base_hard_reg_conflicts[a].TestBit(hr)` and free of `set_preference`
// poisoning) so `global_alloc` skips creating an allocno for `s_reg` and
// evicts it to `-1` alongside `hr`'s existing residents.
bool TryPiggybackSpilledOnEvictedRegs(
    const RtlControlFlowGraph& liveness_cfg, const RtlControlFlowGraph& base_greg_cfg,
    const MipsTargetConfig& mips_cfg, const absl::btree_set<int>& live_at_any_block_start,
    const absl::btree_map<int, PseudoLivenessSummary>& pseudo_summaries,
    const absl::btree_map<int, RegModeInfo>& pseudo_modes,
    const absl::btree_map<int, PseudoRegClassChoice>& float_pseudo_reg_classes,
    const HardRegSet& scratch_hard_regs,
    const absl::btree_map<int, absl::btree_set<int>>& pref_partners,
    const ParsedGlobalAllocCfg* parsed_cache, RtlControlFlowGraph* dst_out, GlobalAllocModel* cur_m,
    SimResult* cur_sim, RtlControlFlowGraph* best_cfg, SimResult* best_sim) {
  absl::btree_set<int> evicted_hrs;
  for (const auto& [p, r] : dst_out->sideband.reg_renumber) {
    if (p < kFirstPseudoRegister || r < 0 || r >= kFirstPseudoRegister ||
        base_greg_cfg.sideband.reg_renumber.contains(p)) {
      continue;
    }
    if (p < static_cast<int>(cur_sim->reg_renumber.size()) && cur_sim->reg_renumber[p] < 0) {
      evicted_hrs.insert(r);
    }
  }
  if (evicted_hrs.empty()) {
    return false;
  }

  for (int a = 0; a < cur_m->max_allocno; ++a) {
    const int cur_hr = cur_sim->allocno_hr[a];
    if (cur_m->target_hr[a] >= 0 || cur_m->allocno_size[a] != 1 || cur_hr < 0 ||
        cur_hr >= kFirstPseudoRegister) {
      continue;
    }
    const int s_reg = cur_m->allocno_reg[a];
    if (!IsEligibleLocalAllocResident(s_reg, dst_out->sideband.reg_n_deaths,
                                      live_at_any_block_start, pseudo_summaries, cur_m, a)) {
      continue;
    }
    for (auto rit = evicted_hrs.rbegin(); rit != evicted_hrs.rend(); ++rit) {
      const int hr = *rit;
      if (!HardRegnoModeOk(hr, cur_m->pseudo_modes[s_reg], mips_cfg) ||
          cur_m->base_hard_reg_conflicts[a].TestBit(hr) ||
          CountPreferencePoisoning(s_reg, hr, *cur_m, mips_cfg, pref_partners) > 0) {
        continue;
      }
      int loc_len = std::max(cur_m->allocno_live_length[a], 64);
      if (cur_m->base_local_reg_n_refs[hr] > 0 && cur_m->base_local_reg_live_length[hr] > 0) {
        const int density_preserve_len =
            (cur_m->base_local_reg_live_length[hr] + cur_m->base_local_reg_n_refs[hr] - 1) /
            cur_m->base_local_reg_n_refs[hr];
        loc_len = std::max(loc_len, density_preserve_len);
      }
      RtlControlFlowGraph cand_cfg = *dst_out;
      cand_cfg.sideband.reg_renumber[s_reg] = hr;
      cand_cfg.sideband.reg_n_refs[s_reg] = 1;
      cand_cfg.sideband.reg_live_length[s_reg] = loc_len;
      GlobalAllocModel cand_m = BuildGlobalAllocModel(
          cand_cfg, liveness_cfg, base_greg_cfg, mips_cfg, pseudo_summaries, pseudo_modes,
          float_pseudo_reg_classes, scratch_hard_regs, parsed_cache);
      SimResult cand_sim = cand_m.max_allocno > 0
                               ? SimulateGlobalAlloc(cand_m, SortAllocnoOrder(cand_m))
                               : SimResult{};
      if (s_reg < static_cast<int>(cand_sim.reg_renumber.size()) &&
          cand_sim.reg_renumber[s_reg] < 0 && SimScore(cand_sim) < SimScore(*cur_sim)) {
        *dst_out = std::move(cand_cfg);
        *cur_m = std::move(cand_m);
        *cur_sim = std::move(cand_sim);
        if (SimScore(*cur_sim) < SimScore(*best_sim)) {
          *best_cfg = *dst_out;
          *best_sim = *cur_sim;
        }
        return true;
      }
    }
  }
  return false;
}

// Mirrors `global.c:388, 1141-1150` (`find_reg` local-alloc eviction): when a
// spilled pseudo `s_reg` (`target_hr == -1`, `sim_hr >= 0`) did not trigger
// eviction on its own `sim_hr` (e.g., it was a non-conflicting local resident
// evicted as collateral alongside a conflicting spilled pseudo `s_blocker` when
// `g_reg` evicted `hr`), seed `{s_blocker, s_reg}` on a non-eliminable target
// hard register `hr` held by `g_reg` so `g_reg` evicts both back to `-1`.
bool TrySeedCollateralLocalEviction(
    const RtlControlFlowGraph& liveness_cfg, const RtlControlFlowGraph& base_greg_cfg,
    const MipsTargetConfig& mips_cfg, const absl::btree_set<int>& live_at_any_block_start,
    const absl::btree_map<int, PseudoLivenessSummary>& pseudo_summaries,
    const absl::btree_map<int, RegModeInfo>& pseudo_modes,
    const absl::btree_map<int, PseudoRegClassChoice>& float_pseudo_reg_classes,
    const HardRegSet& scratch_hard_regs,
    const absl::btree_map<int, absl::btree_set<int>>& pref_partners,
    const ParsedGlobalAllocCfg* parsed_cache, RtlControlFlowGraph* dst_out, GlobalAllocModel* cur_m,
    SimResult* cur_sim, RtlControlFlowGraph* best_cfg, SimResult* best_sim) {
  const HardRegSet eliminable_regs = EliminableRegSet();
  const HardRegSet& call_used = cur_m->call_used_regs;
  std::vector<int> spilled_allocnos;
  std::vector<int> mismatch_spilled;
  for (int a = 0; a < cur_m->max_allocno; ++a) {
    if (cur_m->target_hr[a] < 0 && cur_m->allocno_size[a] == 1 &&
        IsEligibleLocalAllocResident(cur_m->allocno_reg[a], dst_out->sideband.reg_n_deaths,
                                     live_at_any_block_start, pseudo_summaries, cur_m, a)) {
      spilled_allocnos.push_back(a);
      if (cur_sim->allocno_hr[a] >= 0) {
        mismatch_spilled.push_back(a);
      }
    }
  }
  if (mismatch_spilled.empty() || spilled_allocnos.size() < 2) {
    return false;
  }

  // Precompute per-`hr` hard-reg masks covered by local residents on `hr` that
  // would be erased when seeding `hr`.
  std::array<HardRegSet, kFirstPseudoRegister> erased_mask_by_hr;
  HardRegSet cur_local_hrs;
  for (int r = 0; r < kFirstPseudoRegister; ++r) {
    if (cur_m->base_local_reg_n_refs[r] != 0) {
      cur_local_hrs.SetBit(r);
    }
  }
  for (const auto& [p, r] : dst_out->sideband.reg_renumber) {
    if (p < kFirstPseudoRegister || r < 0 || r >= kFirstPseudoRegister) {
      continue;
    }
    const auto mit = pseudo_modes.find(p);
    const RegModeInfo rm =
        (mit != pseudo_modes.end()) ? mit->second : RegModeInfo{RtlMachineMode::kSi, ""};
    const int nw = HardRegnoNregs(r, rm, mips_cfg);
    HardRegSet span;
    for (int w = 0; w < nw && r + w < kFirstPseudoRegister; ++w) {
      span.SetBit(r + w);
    }
    for (int w = 0; w < nw && r + w < kFirstPseudoRegister; ++w) {
      erased_mask_by_hr[r + w].Ior(span);
    }
  }

  // Mirrors `global.c:445-451, 922-1157` (`global_alloc` + `find_reg`
  // local-alloc eviction): skip registers whose `local_reg_n_refs[hr]` is
  // unconditionally zeroed (`regs_ever_live` / `fixed_regs` / `scratch_hard_regs`)
  // or whose global evictor `g_reg` cannot reach `best_reg < 0` on `hr`.
  struct ValidEvictor {
    int hr = -1;
    int g_reg = -1;
    int a_g = -1;
  };
  std::vector<ValidEvictor> hr_evictors;
  for (const auto& [g_reg, hr] : base_greg_cfg.sideband.reg_renumber) {
    if (g_reg < kFirstPseudoRegister || hr < 0 || hr >= kFirstPseudoRegister ||
        eliminable_regs.TestBit(hr) || cur_m->bad_spill_regs.TestBit(hr) ||
        cur_m->no_global_alloc_regs.TestBit(hr) ||
        (!cur_m->has_any_md_activity && scratch_hard_regs.TestBit(hr))) {
      continue;
    }
    const auto g_mit = pseudo_modes.find(g_reg);
    const RegModeInfo g_mode =
        (g_mit != pseudo_modes.end()) ? g_mit->second : RegModeInfo{RtlMachineMode::kSi, ""};
    if (PseudoRegnoSize(g_mode, mips_cfg) != 1 || !HardRegnoModeOk(hr, g_mode, mips_cfg)) {
      continue;
    }
    const int a_g =
        (g_reg < static_cast<int>(cur_m->reg_allocno.size())) ? cur_m->reg_allocno[g_reg] : -1;
    if (a_g >= 0) {
      // With `g_refs = clamp(2, 1, max_g_refs)`, any call-crossing `a_g` has
      // `4 * calls >= 4 > g_refs`, so `call_used_regs` is always excluded.
      if (cur_m->allocno_calls_crossed[a_g] > 0 && call_used.TestBit(hr)) {
        continue;
      }
      HardRegSet potentially_used = cur_m->base_hard_reg_conflicts[a_g];
      potentially_used.Ior(cur_m->fixed_regs);
      potentially_used.Ior(cur_m->no_global_alloc_regs);
      if (cur_m->allocno_calls_crossed[a_g] > 0) {
        potentially_used.Ior(call_used);
      }
      potentially_used.Ior(cur_local_hrs);
      potentially_used.Ior(erased_mask_by_hr[hr]);
      const HardRegSet pref_set = RegClassContents(cur_m->pref_class[a_g]);
      int spilled_nbr_words = 0;
      for (int b : cur_m->sym_conflict_neighbors[a_g]) {
        if (b == a_g) continue;
        if (cur_m->target_hr[b] >= 0) {
          const int b_hr = cur_m->target_hr[b];
          const int b_nw =
              HardRegnoNregs(b_hr, cur_m->pseudo_modes[cur_m->allocno_reg[b]], mips_cfg);
          for (int w = 0; w < b_nw && b_hr + w < kFirstPseudoRegister; ++w) {
            potentially_used.SetBit(b_hr + w);
          }
        } else {
          HardRegSet b_cls = RegClassContents(cur_m->pref_class[b]);
          if (cur_m->alt_class[b] != MipsRegClass::kNoRegs) {
            b_cls.Ior(RegClassContents(cur_m->alt_class[b]));
          }
          if (((b_cls.lo & pref_set.lo) | (b_cls.hi & pref_set.hi)) != 0) {
            spilled_nbr_words += std::max(1, cur_m->allocno_size[b]);
          }
        }
      }
      const HardRegSet& g_mode_ok = cur_m->allocno_mode_ok[a_g];
      int free_other_pref = 0;
      for (int r = 0; r < kFirstPseudoRegister; ++r) {
        if (r != hr && pref_set.TestBit(r) && !potentially_used.TestBit(r) &&
            g_mode_ok.TestBit(r)) {
          ++free_other_pref;
        }
      }
      if (free_other_pref > spilled_nbr_words) {
        continue;
      }
    }
    hr_evictors.push_back({hr, g_reg, a_g});
  }
  if (hr_evictors.empty()) {
    return false;
  }
  std::sort(hr_evictors.begin(), hr_evictors.end(),
            [](const ValidEvictor& a, const ValidEvictor& b) {
              return std::tie(a.hr, a.g_reg) < std::tie(b.hr, b.g_reg);
            });

  // Cache `CountPreferencePoisoning(reg, hr) == 0` per `(allocno, hr)` so the
  // inner pair loop avoids repeated `set_preference` scans.
  absl::btree_map<std::pair<int, int>, bool> poison_clean_cache;
  auto is_poison_clean = [&](int a_idx, int hr) {
    auto [it, inserted] = poison_clean_cache.emplace(std::make_pair(a_idx, hr), false);
    if (inserted) {
      it->second = (CountPreferencePoisoning(cur_m->allocno_reg[a_idx], hr, *cur_m, mips_cfg,
                                             pref_partners) == 0);
    }
    return it->second;
  };
  auto conflicts = [&](int a1, int a2) {
    return cur_m->ConflictP(a1, a2) || cur_m->ConflictP(a2, a1);
  };

  for (int a_s : mismatch_spilled) {
    const int s_reg = cur_m->allocno_reg[a_s];
    for (const ValidEvictor& evictor : hr_evictors) {
      const int hr = evictor.hr;
      const int g_reg = evictor.g_reg;
      const int a_g = evictor.a_g;
      if (!cur_m->allocno_mode_ok[a_s].TestBit(hr) || !is_poison_clean(a_s, hr)) {
        continue;
      }
      const bool g_conflicts_s = (a_g >= 0) && conflicts(a_g, a_s);
      for (int a_b : spilled_allocnos) {
        if (a_b == a_s || (cur_sim->allocno_hr[a_b] >= 0 && a_b < a_s) || conflicts(a_s, a_b)) {
          continue;
        }
        if (a_g >= 0 && !g_conflicts_s && !conflicts(a_g, a_b)) {
          continue;
        }
        if (!cur_m->allocno_mode_ok[a_b].TestBit(hr) || !is_poison_clean(a_b, hr)) {
          continue;
        }
        const int b_reg = cur_m->allocno_reg[a_b];
        RtlControlFlowGraph cand_cfg = *dst_out;
        absl::erase_if(cand_cfg.sideband.reg_renumber, [&](const auto& kv) {
          if (kv.first < kFirstPseudoRegister || kv.second < 0) return false;
          const auto mit = pseudo_modes.find(kv.first);
          const RegModeInfo rm =
              (mit != pseudo_modes.end()) ? mit->second : RegModeInfo{RtlMachineMode::kSi, ""};
          return kv.second <= hr && hr < kv.second + HardRegnoNregs(kv.second, rm, mips_cfg);
        });
        cand_cfg.sideband.reg_renumber.erase(g_reg);
        for (const auto& [reg, a_idx] :
             std::array<std::pair<int, int>, 2>{{{b_reg, a_b}, {s_reg, a_s}}}) {
          cand_cfg.sideband.reg_renumber[reg] = hr;
          cand_cfg.sideband.reg_n_refs[reg] = 1;
          cand_cfg.sideband.reg_live_length[reg] = std::max(cur_m->allocno_live_length[a_idx], 64);
        }
        const auto cc_it = cand_cfg.sideband.reg_n_calls_crossed.find(g_reg);
        const int g_calls =
            (cc_it != cand_cfg.sideband.reg_n_calls_crossed.end()) ? cc_it->second : 0;
        const int g_len = std::max(1, cand_cfg.sideband.reg_live_length.contains(g_reg)
                                          ? cand_cfg.sideband.reg_live_length.at(g_reg)
                                          : 1);
        const int max_g_refs = (mips_cfg.caller_saves && g_calls > 0 && !call_used.TestBit(hr))
                                   ? (4 * g_calls)
                                   : 1000000;
        const int g_refs = std::clamp(2, 1, max_g_refs);
        cand_cfg.sideband.reg_n_refs[g_reg] = g_refs;
        if (cur_m->has_any_local_reg) {
          const absl::btree_set<int> evict_set = {hr};
          for (int hr_hi = hr + 1; hr_hi < kFirstPseudoRegister; ++hr_hi) {
            ProtectSurvivingLocalHardRegDensity(hr_hi, static_cast<double>(g_refs) / g_len,
                                                evict_set, base_greg_cfg, pseudo_modes, mips_cfg,
                                                &cand_cfg);
          }
        }
        GlobalAllocModel cand_m = BuildGlobalAllocModel(
            cand_cfg, liveness_cfg, base_greg_cfg, mips_cfg, pseudo_summaries, pseudo_modes,
            float_pseudo_reg_classes, scratch_hard_regs, parsed_cache);
        SimResult cand_sim = cand_m.max_allocno > 0
                                 ? SimulateGlobalAlloc(cand_m, SortAllocnoOrder(cand_m))
                                 : SimResult{};
        if (s_reg < static_cast<int>(cand_sim.reg_renumber.size()) &&
            cand_sim.reg_renumber[s_reg] < 0 &&
            b_reg < static_cast<int>(cand_sim.reg_renumber.size()) &&
            cand_sim.reg_renumber[b_reg] < 0 && SimScore(cand_sim) < SimScore(*cur_sim)) {
          *dst_out = std::move(cand_cfg);
          *cur_m = std::move(cand_m);
          *cur_sim = std::move(cand_sim);
          if (SimScore(*cur_sim) < SimScore(*best_sim)) {
            *best_cfg = *dst_out;
            *best_sim = *cur_sim;
          }
          return true;
        }
      }
    }
  }
  return false;
}

// Mirrors `global.c:388, 614-775, 1102-1183, 1535-1605` (`global_conflicts`,
// `find_reg` local-alloc eviction, `set_preference`): once greedy per-register
// eviction has established a set of evicted hard registers `E`, rebalance the
// evicted local residents across `E` whenever a residual mismatch occurs on
// `hr in E`:
//   1. Re-home / swap an evicted resident `p_cover` from `hr_src in E` onto
//      `got_hr in E` when `p_cover` conflicts with a mismatching global allocno
//      currently assigned to `got_hr` (`global.c:614-775`).
//   2. De-poison an evicted hard register `got_hr in E` whose resident `p_bad`
//      injects a `set_preference` bit into a mismatching allocated global
//      allocno (`global.c:1535-1605`), replacing `p_bad` with an unallocated
//      spilled pseudo or a redundant non-poisoning resident from `hr_src in E`.
bool TryRebalanceEvictedLocalResidents(
    const RtlControlFlowGraph& liveness_cfg, const RtlControlFlowGraph& base_greg_cfg,
    const MipsTargetConfig& mips_cfg, const absl::btree_set<int>& live_at_any_block_start,
    const absl::btree_map<int, PseudoLivenessSummary>& pseudo_summaries,
    const absl::btree_map<int, RegModeInfo>& pseudo_modes,
    const absl::btree_map<int, PseudoRegClassChoice>& float_pseudo_reg_classes,
    const HardRegSet& scratch_hard_regs,
    const absl::btree_map<int, absl::btree_set<int>>& pref_partners,
    const ParsedGlobalAllocCfg* parsed_cache, RtlControlFlowGraph* dst_out, GlobalAllocModel* cur_m,
    SimResult* cur_sim, RtlControlFlowGraph* best_cfg, SimResult* best_sim) {
  auto pseudo_mode_of = [&](int p) -> RegModeInfo {
    const auto it = pseudo_modes.find(p);
    return (it != pseudo_modes.end()) ? it->second : RegModeInfo{RtlMachineMode::kSi, ""};
  };
  auto pseudo_len_of = [&](int p) -> int {
    const auto it = dst_out->sideband.reg_live_length.find(p);
    return (it != dst_out->sideband.reg_live_length.end()) ? it->second : 0;
  };
  auto all_placed_locals_evicted = [&](const RtlControlFlowGraph& cfg, const SimResult& sim) {
    for (const auto& [p, hr] : cfg.sideband.reg_renumber) {
      if (p < kFirstPseudoRegister || hr < 0 || hr >= kFirstPseudoRegister ||
          base_greg_cfg.sideband.reg_renumber.contains(p)) {
        continue;
      }
      if (p >= static_cast<int>(sim.reg_renumber.size()) || sim.reg_renumber[p] >= 0) {
        return false;
      }
    }
    return true;
  };

  int evals = 0;
  int reconcile_calls = 0;
  constexpr int kMaxRebalanceEvals = 64;
  constexpr int kMaxRebalanceReconciles = 6;
  auto try_candidate = [&](RtlControlFlowGraph cand_cfg, int focus_reg) -> bool {
    if (evals >= kMaxRebalanceEvals) {
      return false;
    }
    ++evals;
    auto eval_once = [&](const RtlControlFlowGraph& cfg) {
      GlobalAllocModel m = BuildGlobalAllocModel(
          cfg, liveness_cfg, base_greg_cfg, mips_cfg, pseudo_summaries, pseudo_modes,
          float_pseudo_reg_classes, scratch_hard_regs, parsed_cache);
      SimResult sim = m.max_allocno > 0 ? SimulateGlobalAlloc(m, SortAllocnoOrder(m)) : SimResult{};
      return std::make_pair(std::move(m), std::move(sim));
    };
    auto commit = [&](RtlControlFlowGraph&& cfg, GlobalAllocModel&& m, SimResult&& sim) {
      *dst_out = std::move(cfg);
      *cur_m = std::move(m);
      *cur_sim = std::move(sim);
      if (SimScore(*cur_sim) < SimScore(*best_sim)) {
        *best_cfg = *dst_out;
        *best_sim = *cur_sim;
      }
    };

    auto [cand_m, cand_sim] = eval_once(cand_cfg);
    if (!all_placed_locals_evicted(cand_cfg, cand_sim)) {
      return false;
    }
    if (SimScore(cand_sim) < SimScore(*cur_sim)) {
      commit(std::move(cand_cfg), std::move(cand_m), std::move(cand_sim));
      return true;
    }
    const bool focus_moved = focus_reg >= kFirstPseudoRegister &&
                             focus_reg < static_cast<int>(cur_sim->reg_renumber.size()) &&
                             focus_reg < static_cast<int>(cand_sim.reg_renumber.size()) &&
                             cand_sim.reg_renumber[focus_reg] != cur_sim->reg_renumber[focus_reg];
    if (focus_moved && cand_sim.secondary_mismatches <= cur_sim->secondary_mismatches &&
        reconcile_calls < kMaxRebalanceReconciles) {
      ++reconcile_calls;
      ReconcileGlobalAllocPriorities(&cand_cfg, liveness_cfg, base_greg_cfg, mips_cfg,
                                     live_at_any_block_start, pseudo_summaries, pseudo_modes,
                                     float_pseudo_reg_classes, scratch_hard_regs, parsed_cache);
      auto [rec_m, rec_sim] = eval_once(cand_cfg);
      if (all_placed_locals_evicted(cand_cfg, rec_sim) && SimScore(rec_sim) < SimScore(*cur_sim)) {
        commit(std::move(cand_cfg), std::move(rec_m), std::move(rec_sim));
        return true;
      }
    }
    return false;
  };

  bool any_improved = false;
  for (int riter = 0; riter < 8 && HasAnyMismatch(*cur_sim) && evals < kMaxRebalanceEvals;
       ++riter) {
    absl::btree_map<int, std::vector<int>> evicted_by_hr;
    for (const auto& [p, hr] : dst_out->sideband.reg_renumber) {
      if (p < kFirstPseudoRegister || hr < 0 || hr >= kFirstPseudoRegister ||
          base_greg_cfg.sideband.reg_renumber.contains(p)) {
        continue;
      }
      if (p < static_cast<int>(cur_sim->reg_renumber.size()) && cur_sim->reg_renumber[p] < 0) {
        evicted_by_hr[hr].push_back(p);
      }
    }
    if (evicted_by_hr.empty()) {
      break;
    }
    for (auto& [hr, ps] : evicted_by_hr) {
      std::sort(ps.begin(), ps.end(), [&](int a, int b) {
        return std::make_tuple(pseudo_len_of(a), -a) > std::make_tuple(pseudo_len_of(b), -b);
      });
    }

    bool step_improved = false;

    // Pass 1: move or swap an evicted local resident onto `got_hr in E` to
    // block a mismatching global allocno currently taking `got_hr`
    // (`global.c:614-775`).
    for (int a = 0; a < cur_m->max_allocno && !step_improved && evals < kMaxRebalanceEvals; ++a) {
      const int got_hr = cur_sim->allocno_hr[a];
      if (got_hr < 0 || got_hr == cur_m->target_hr[a] || !evicted_by_hr.contains(got_hr)) {
        continue;
      }
      const int a_reg = cur_m->allocno_reg[a];
      for (const auto& [hr_src, src_ps] : evicted_by_hr) {
        if (hr_src == got_hr || !cur_m->base_hard_reg_conflicts[a].TestBit(hr_src) ||
            step_improved || evals >= kMaxRebalanceEvals) {
          continue;
        }
        for (int p_cover : src_ps) {
          if (!HardRegnoModeOk(got_hr, pseudo_mode_of(p_cover), mips_cfg) ||
              CountPreferencePoisoning(p_cover, got_hr, *cur_m, mips_cfg, pref_partners) > 0) {
            continue;
          }
          if (src_ps.size() >= 2) {
            RtlControlFlowGraph cand_cfg = *dst_out;
            cand_cfg.sideband.reg_renumber[p_cover] = got_hr;
            if (try_candidate(std::move(cand_cfg), a_reg)) {
              step_improved = true;
              break;
            }
          }
          for (int p_other : evicted_by_hr.at(got_hr)) {
            if (!HardRegnoModeOk(hr_src, pseudo_mode_of(p_other), mips_cfg) ||
                CountPreferencePoisoning(p_other, hr_src, *cur_m, mips_cfg, pref_partners) > 0) {
              continue;
            }
            RtlControlFlowGraph cand_cfg = *dst_out;
            cand_cfg.sideband.reg_renumber[p_cover] = got_hr;
            cand_cfg.sideband.reg_renumber[p_other] = hr_src;
            if (try_candidate(std::move(cand_cfg), a_reg)) {
              step_improved = true;
              break;
            }
          }
          if (step_improved || evals >= kMaxRebalanceEvals) {
            break;
          }
        }
      }
    }

    // Pass 2: de-poison an evicted hard register `got_hr in E` whose placed
    // resident `p_bad` injects `got_hr` into a mismatching global allocno's
    // `hard_reg_preferences` (`global.c:1535-1605`).
    for (int a = 0; a < cur_m->max_allocno && !step_improved && evals < kMaxRebalanceEvals; ++a) {
      const int got_hr = cur_sim->allocno_hr[a];
      if (cur_m->target_hr[a] < 0 || got_hr < 0 || got_hr == cur_m->target_hr[a] ||
          !evicted_by_hr.contains(got_hr) || !cur_m->base_hard_reg_preferences[a].TestBit(got_hr)) {
        continue;
      }
      const int a_reg = cur_m->allocno_reg[a];
      const auto pit = pref_partners.find(a_reg);
      if (pit == pref_partners.end()) {
        continue;
      }
      const std::vector<int>& dst_ps = evicted_by_hr.at(got_hr);
      for (int p_bad : dst_ps) {
        if (!pit->second.contains(p_bad) || step_improved || evals >= kMaxRebalanceEvals) {
          continue;
        }
        if (dst_ps.size() >= 2) {
          RtlControlFlowGraph cand_cfg = *dst_out;
          cand_cfg.sideband.reg_renumber.erase(p_bad);
          if (try_candidate(std::move(cand_cfg), a_reg)) {
            step_improved = true;
            break;
          }
        }
        for (const auto& [hr_src, src_ps] : evicted_by_hr) {
          if (hr_src == got_hr || step_improved || evals >= kMaxRebalanceEvals) {
            continue;
          }
          for (int p_donor : src_ps) {
            if (!HardRegnoModeOk(got_hr, pseudo_mode_of(p_donor), mips_cfg) ||
                CountPreferencePoisoning(p_donor, got_hr, *cur_m, mips_cfg, pref_partners) > 0) {
              continue;
            }
            if (src_ps.size() >= 2) {
              RtlControlFlowGraph cand_cfg = *dst_out;
              cand_cfg.sideband.reg_renumber.erase(p_bad);
              cand_cfg.sideband.reg_renumber[p_donor] = got_hr;
              if (try_candidate(std::move(cand_cfg), a_reg)) {
                step_improved = true;
                break;
              }
            }
            if (HardRegnoModeOk(hr_src, pseudo_mode_of(p_bad), mips_cfg) &&
                CountPreferencePoisoning(p_bad, hr_src, *cur_m, mips_cfg, pref_partners) == 0) {
              RtlControlFlowGraph cand_cfg = *dst_out;
              cand_cfg.sideband.reg_renumber[p_bad] = hr_src;
              cand_cfg.sideband.reg_renumber[p_donor] = got_hr;
              if (try_candidate(std::move(cand_cfg), a_reg)) {
                step_improved = true;
                break;
              }
            }
          }
        }
        for (int a_rep = 0;
             a_rep < cur_m->max_allocno && !step_improved && evals < kMaxRebalanceEvals; ++a_rep) {
          if (cur_m->target_hr[a_rep] >= 0 || cur_m->allocno_size[a_rep] != 1) {
            continue;
          }
          const int p_rep = cur_m->allocno_reg[a_rep];
          if (!IsEligibleLocalAllocResident(p_rep, dst_out->sideband.reg_n_deaths,
                                            live_at_any_block_start, pseudo_summaries, cur_m,
                                            a_rep) ||
              !HardRegnoModeOk(got_hr, pseudo_mode_of(p_rep), mips_cfg) ||
              CountPreferencePoisoning(p_rep, got_hr, *cur_m, mips_cfg, pref_partners) > 0) {
            continue;
          }
          RtlControlFlowGraph cand_cfg = *dst_out;
          cand_cfg.sideband.reg_renumber.erase(p_bad);
          cand_cfg.sideband.reg_renumber[p_rep] = got_hr;
          cand_cfg.sideband.reg_n_refs[p_rep] = 1;
          cand_cfg.sideband.reg_live_length[p_rep] =
              std::max(cur_m->allocno_live_length[a_rep], 64);
          if (try_candidate(std::move(cand_cfg), a_reg)) {
            step_improved = true;
            break;
          }
        }
      }
    }

    if (!step_improved) {
      break;
    }
    any_improved = true;
  }
  return any_improved;
}

// Mirrors `local-alloc.c:1520-1565` (`block_alloc`) + `global.c:1102-1157`
// (`find_reg` local-alloc eviction): when a single-block spilled pseudo `p`
// (`!base_greg_cfg.sideband.reg_renumber.contains(p)`) is unconditionally
// assigned by `SimulateLocalBlockAlloc` to a non-eliminable hard register span
// overlapping a hard register owned by a size-1 global allocno in
// `base_greg_cfg`, real `local_alloc` on `.flow` replay will place `p` there
// and `global_alloc` will subsequently evict `p` back to `-1` (`global.c:1109,
// 1141-1150` restricts the evictor to `allocno_size == 1` while evicting any
// overlapping local pseudo regardless of the local pseudo's width). Seed
// `p -> hr` before `ReconcileGlobalAllocPriorities` whenever doing so strictly
// reduces `SimulateLocalBlockAlloc` mismatches, evicts every seeded pseudo back
// to `-1`, and reaches zero `SimulateGlobalAlloc` mismatches.
bool SeedUnavoidableLocalAllocEvictions(
    RtlControlFlowGraph* dst_out, const RtlControlFlowGraph& liveness_cfg,
    const RtlControlFlowGraph& base_greg_cfg, const MipsTargetConfig& mips_cfg,
    const absl::btree_set<int>& live_at_any_block_start,
    const absl::btree_map<int, PseudoLivenessSummary>& pseudo_summaries,
    const absl::btree_map<int, RegModeInfo>& pseudo_modes,
    const absl::btree_map<int, PseudoRegClassChoice>& float_pseudo_reg_classes,
    const HardRegSet& scratch_hard_regs, const ParsedGlobalAllocCfg* parsed_cache,
    bool require_exact_zero) {
  const GlobalAllocModel cur_m = BuildGlobalAllocModel(
      *dst_out, liveness_cfg, base_greg_cfg, mips_cfg, pseudo_summaries, pseudo_modes,
      float_pseudo_reg_classes, scratch_hard_regs, parsed_cache);
  if (cur_m.max_allocno == 0) {
    return false;
  }
  const HardRegSet eliminable_regs = EliminableRegSet();

  // Collect hard regs targeted by a size-1 global allocno in `base_greg_cfg`
  // and hard regs currently occupied by surviving `base_greg_cfg` local pseudos.
  HardRegSet global_size1_target_hrs;
  HardRegSet surviving_local_hrs;
  auto pseudo_mode_of = [&](int p) -> RegModeInfo {
    const auto it = pseudo_modes.find(p);
    return (it != pseudo_modes.end()) ? it->second : RegModeInfo{RtlMachineMode::kSi, ""};
  };
  for (const auto& [p, hr] : base_greg_cfg.sideband.reg_renumber) {
    if (p < kFirstPseudoRegister || hr < 0 || hr >= kFirstPseudoRegister) {
      continue;
    }
    const RegModeInfo pm = pseudo_mode_of(p);
    if (dst_out->sideband.reg_renumber.contains(p)) {
      const int nregs = HardRegnoNregs(hr, pm, mips_cfg);
      for (int k = 0; k < nregs && hr + k < kFirstPseudoRegister; ++k) {
        surviving_local_hrs.SetBit(hr + k);
      }
    } else if (PseudoRegnoSize(pm, mips_cfg) == 1 && HardRegnoModeOk(hr, pm, mips_cfg)) {
      global_size1_target_hrs.SetBit(hr);
    }
  }
  if (global_size1_target_hrs.IsEmpty()) {
    return false;
  }

  std::vector<std::pair<int, int>> seed_candidates;
  absl::btree_set<size_t> affected_blocks;
  int cur_local_mis = 0;
  for (size_t b = 0; b < dst_out->rpo_blocks.size(); ++b) {
    const std::vector<RtlPatternAndNotes>* pre_parsed = PreParsedOutBlock(parsed_cache, b);
    if (pre_parsed != nullptr && pre_parsed->size() != dst_out->rpo_blocks[b].instructions.size()) {
      pre_parsed = nullptr;
    }
    const std::optional<LocalBlockAllocModel> lm = BuildSingleBlockLocalAllocModel(
        b, dst_out, liveness_cfg, mips_cfg, live_at_any_block_start, pseudo_summaries, pseudo_modes,
        float_pseudo_reg_classes, /*bump_caller_saves_refs=*/false,
        /*include_scratch_only_blocks=*/true, nullptr, pre_parsed);
    if (!lm.has_value()) {
      continue;
    }
    absl::btree_map<int, int> sim_hr;
    const int blk_mis = SimulateLocalBlockAlloc(*lm, nullptr, &sim_hr);
    if (blk_mis <= 0) {
      continue;
    }
    bool blk_has_cand = false;
    for (const auto& [p, hr] : sim_hr) {
      if (p < kFirstPseudoRegister || hr < 0 || hr >= kFirstPseudoRegister ||
          dst_out->sideband.reg_renumber.contains(p)) {
        continue;
      }
      if (const auto bit = base_greg_cfg.sideband.reg_renumber.find(p);
          bit != base_greg_cfg.sideband.reg_renumber.end() && bit->second >= 0) {
        continue;
      }
      const RegModeInfo pm = pseudo_mode_of(p);
      if (!HardRegnoModeOk(hr, pm, mips_cfg)) {
        continue;
      }
      const int loc_nregs = HardRegnoNregs(hr, pm, mips_cfg);
      if (loc_nregs <= 0 || hr + loc_nregs > kFirstPseudoRegister) {
        continue;
      }
      bool hits_global_size1_target = false;
      bool span_ok = true;
      for (int k = 0; k < loc_nregs; ++k) {
        const int w = hr + k;
        if (surviving_local_hrs.TestBit(w) || eliminable_regs.TestBit(w) ||
            cur_m.bad_spill_regs.TestBit(w) || cur_m.no_global_alloc_regs.TestBit(w) ||
            (!cur_m.has_any_md_activity && scratch_hard_regs.TestBit(w))) {
          span_ok = false;
          break;
        }
        if (global_size1_target_hrs.TestBit(w)) {
          hits_global_size1_target = true;
        }
      }
      if (!span_ok || !hits_global_size1_target) {
        continue;
      }
      seed_candidates.emplace_back(p, hr);
      blk_has_cand = true;
    }
    if (blk_has_cand) {
      affected_blocks.insert(b);
      cur_local_mis += blk_mis;
    }
  }
  if (seed_candidates.empty()) {
    return false;
  }

  auto count_affected_local_mis = [&](RtlControlFlowGraph* cfg) -> int {
    int total = 0;
    for (size_t b : affected_blocks) {
      const std::vector<RtlPatternAndNotes>* pre_parsed = PreParsedOutBlock(parsed_cache, b);
      if (pre_parsed != nullptr && pre_parsed->size() != cfg->rpo_blocks[b].instructions.size()) {
        pre_parsed = nullptr;
      }
      const std::optional<LocalBlockAllocModel> lm = BuildSingleBlockLocalAllocModel(
          b, cfg, liveness_cfg, mips_cfg, live_at_any_block_start, pseudo_summaries, pseudo_modes,
          float_pseudo_reg_classes, /*bump_caller_saves_refs=*/false,
          /*include_scratch_only_blocks=*/true, nullptr, pre_parsed);
      if (lm.has_value()) {
        total += SimulateLocalBlockAlloc(*lm, nullptr);
      }
    }
    return total;
  };

  auto try_seed_subset = [&](const std::vector<std::pair<int, int>>& subset) -> bool {
    RtlControlFlowGraph cand_cfg = *dst_out;
    for (const auto& [p, hr] : subset) {
      cand_cfg.sideband.reg_renumber[p] = hr;
    }
    const int cand_local_mis = count_affected_local_mis(&cand_cfg);
    if (cand_local_mis >= cur_local_mis) {
      return false;
    }
    GlobalAllocModel cand_m = BuildGlobalAllocModel(
        cand_cfg, liveness_cfg, base_greg_cfg, mips_cfg, pseudo_summaries, pseudo_modes,
        float_pseudo_reg_classes, scratch_hard_regs, parsed_cache);
    SimResult cand_sim = cand_m.max_allocno > 0
                             ? SimulateGlobalAlloc(cand_m, SortAllocnoOrder(cand_m))
                             : SimResult{};
    if (HasAnyMismatch(cand_sim) &&
        ReconcileGlobalAllocPriorities(&cand_cfg, liveness_cfg, base_greg_cfg, mips_cfg,
                                       live_at_any_block_start, pseudo_summaries, pseudo_modes,
                                       float_pseudo_reg_classes, scratch_hard_regs, parsed_cache,
                                       &cand_m, &cand_sim, require_exact_zero)) {
      cand_m = BuildGlobalAllocModel(cand_cfg, liveness_cfg, base_greg_cfg, mips_cfg,
                                     pseudo_summaries, pseudo_modes, float_pseudo_reg_classes,
                                     scratch_hard_regs, parsed_cache);
      cand_sim = cand_m.max_allocno > 0 ? SimulateGlobalAlloc(cand_m, SortAllocnoOrder(cand_m))
                                        : SimResult{};
    }
    if (HasAnyMismatch(cand_sim)) {
      return false;
    }
    for (const auto& [p, hr] : subset) {
      if (p < 0 || p >= static_cast<int>(cand_sim.reg_renumber.size()) ||
          cand_sim.reg_renumber[p] >= 0) {
        return false;
      }
    }
    if (count_affected_local_mis(&cand_cfg) >= cur_local_mis) {
      return false;
    }
    *dst_out = std::move(cand_cfg);
    return true;
  };

  if (try_seed_subset(seed_candidates)) {
    return true;
  }
  if (seed_candidates.size() > 1) {
    for (const auto& cand_pair : seed_candidates) {
      if (try_seed_subset({cand_pair})) {
        return true;
      }
    }
  }
  return false;
}

bool ReconstructLocalAllocEvictions(
    RtlControlFlowGraph* dst_out, const RtlControlFlowGraph& liveness_cfg,
    const RtlControlFlowGraph& base_greg_cfg, const MipsTargetConfig& mips_cfg,
    const absl::btree_set<int>& live_at_any_block_start,
    const absl::btree_map<int, PseudoLivenessSummary>& pseudo_summaries,
    const absl::btree_map<int, RegModeInfo>& pseudo_modes,
    const absl::btree_map<int, PseudoRegClassChoice>& float_pseudo_reg_classes,
    const HardRegSet& scratch_hard_regs, const ParsedGlobalAllocCfg* parsed_cache = nullptr,
    const GlobalAllocModel* prebuilt_m = nullptr, const SimResult* prebuilt_sim = nullptr,
    const absl::btree_map<int, absl::btree_set<int>>* prebuilt_pref_partners = nullptr) {
  GlobalAllocModel cur_m =
      (prebuilt_m != nullptr)
          ? *prebuilt_m
          : BuildGlobalAllocModel(*dst_out, liveness_cfg, base_greg_cfg, mips_cfg, pseudo_summaries,
                                  pseudo_modes, float_pseudo_reg_classes, scratch_hard_regs,
                                  parsed_cache);
  SimResult cur_sim =
      (prebuilt_sim != nullptr)
          ? *prebuilt_sim
          : (cur_m.max_allocno > 0 ? SimulateGlobalAlloc(cur_m, SortAllocnoOrder(cur_m))
                                   : SimResult{});
  if (cur_m.max_allocno == 0 || !HasAnyMismatch(cur_sim)) {
    return false;
  }
  std::optional<absl::btree_map<int, absl::btree_set<int>>> owned_pref_partners;
  if (prebuilt_pref_partners == nullptr) {
    owned_pref_partners = BuildSetPreferencePartners(liveness_cfg, parsed_cache);
  }
  const absl::btree_map<int, absl::btree_set<int>>& pref_partners =
      (prebuilt_pref_partners != nullptr) ? *prebuilt_pref_partners : *owned_pref_partners;
  RtlControlFlowGraph best_cfg = *dst_out;
  SimResult best_sim = cur_sim;
  bool any_changed = false;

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
        TryJointMultiRegLocalEviction(cand_hrs, spilled_by_hr, displaced_by_hr, liveness_cfg,
                                      base_greg_cfg, mips_cfg, live_at_any_block_start,
                                      pseudo_summaries, pseudo_modes, float_pseudo_reg_classes,
                                      scratch_hard_regs, pref_partners, dst_out, &cur_m, &cur_sim,
                                      &best_cfg, &best_sim, parsed_cache)) {
      any_changed = true;
      continue;
    }

    bool improved = false;
    // Scan candidate hard registers in descending order (`global.c:1107`).
    for (auto rit = cand_hrs.rbegin(); rit != cand_hrs.rend() && !improved; ++rit) {
      const int hr = *rit;
      // Mirrors `global.c:445-451, 513-519` (`local_reg_n_refs[i] = 0` for
      // `regs_ever_live` and `AND_COMPL_HARD_REG_SET (..., eliminable_regset)`):
      // never place a local eviction resident on an eliminable, fixed,
      // `regs_ever_live`, or non-evictable scratch register.
      if (eliminable_regs.TestBit(hr) || cur_m.bad_spill_regs.TestBit(hr) ||
          cur_m.no_global_alloc_regs.TestBit(hr) ||
          (!cur_m.has_any_md_activity && scratch_hard_regs.TestBit(hr))) {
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
      if (evictor_candidates.empty()) {
        continue;
      }
      std::sort(evictor_candidates.begin(), evictor_candidates.end());

      // Share the base `(probe_cfg, probe_m)` (with surviving target-bearing
      // local residents on `hr` promoted to global per `global.c:1141-1150`)
      // across all already-global `evictor_candidates` for `hr`.
      std::vector<int> surviving_hr_locals;
      for (const auto& [p, r] : dst_out->sideband.reg_renumber) {
        if (p < kFirstPseudoRegister || r < 0 || !base_greg_cfg.sideband.reg_renumber.contains(p)) {
          continue;
        }
        const auto m_it = pseudo_modes.find(p);
        const RegModeInfo pm =
            (m_it != pseudo_modes.end()) ? m_it->second : RegModeInfo{RtlMachineMode::kSi, ""};
        if (hr >= r && hr < r + HardRegnoNregs(r, pm, mips_cfg)) {
          surviving_hr_locals.push_back(p);
        }
      }
      std::optional<RtlControlFlowGraph> shared_probe_cfg;
      std::optional<GlobalAllocModel> shared_probe_m;
      const RtlControlFlowGraph* shared_cfg_ptr = dst_out;
      const GlobalAllocModel* shared_m_ptr = &cur_m;
      if (!surviving_hr_locals.empty()) {
        shared_probe_cfg = *dst_out;
        for (int p : surviving_hr_locals) {
          shared_probe_cfg->sideband.reg_renumber.erase(p);
        }
        shared_probe_m = BuildGlobalAllocModel(
            *shared_probe_cfg, liveness_cfg, base_greg_cfg, mips_cfg, pseudo_summaries,
            pseudo_modes, float_pseudo_reg_classes, scratch_hard_regs, parsed_cache);
        shared_cfg_ptr = &(*shared_probe_cfg);
        shared_m_ptr = &(*shared_probe_m);
      }

      for (int g_reg : evictor_candidates) {
        if (TrySingleRegLocalEvictionForEvictor(
                hr, g_reg, spilled_pseudos, displaced_pseudos, liveness_cfg, base_greg_cfg,
                mips_cfg, live_at_any_block_start, pseudo_summaries, pseudo_modes,
                float_pseudo_reg_classes, scratch_hard_regs, pref_partners, parsed_cache,
                shared_cfg_ptr, shared_m_ptr, &reconcile_budget, dst_out, &cur_m, &cur_sim,
                &best_cfg, &best_sim)) {
          improved = true;
          break;
        }
      }
    }
    if (!improved &&
        TryPiggybackSpilledOnEvictedRegs(
            liveness_cfg, base_greg_cfg, mips_cfg, live_at_any_block_start, pseudo_summaries,
            pseudo_modes, float_pseudo_reg_classes, scratch_hard_regs, pref_partners, parsed_cache,
            dst_out, &cur_m, &cur_sim, &best_cfg, &best_sim)) {
      improved = true;
    }
    if (!improved &&
        TrySeedCollateralLocalEviction(
            liveness_cfg, base_greg_cfg, mips_cfg, live_at_any_block_start, pseudo_summaries,
            pseudo_modes, float_pseudo_reg_classes, scratch_hard_regs, pref_partners, parsed_cache,
            dst_out, &cur_m, &cur_sim, &best_cfg, &best_sim)) {
      improved = true;
    }
    if (!improved &&
        TryRebalanceEvictedLocalResidents(
            liveness_cfg, base_greg_cfg, mips_cfg, live_at_any_block_start, pseudo_summaries,
            pseudo_modes, float_pseudo_reg_classes, scratch_hard_regs, pref_partners, parsed_cache,
            dst_out, &cur_m, &cur_sim, &best_cfg, &best_sim)) {
      improved = true;
    }
    if (!improved) {
      break;
    }
    any_changed = true;
  }
  if (SimScore(best_sim) < SimScore(cur_sim)) {
    *dst_out = std::move(best_cfg);
    any_changed = true;
  }
  return any_changed;
}

// Mirrors `global.c:385-388`: `reg_live_length[i] == -1` marks a constant /
// `REG_EQUIV` pseudo that `global_alloc` must refrain from placing in a hard
// register (`reg_renumber[i]` stays `-1` so `reload1.c:550-575, 1917-1929`
// rematerializes its `REG_EQUIV` constant or memory equivalence). Returns true
// iff `dst_out` was modified.
bool SuppressSpuriousSingleSetRegEquivAllocnos(
    RtlControlFlowGraph* dst_out, const RtlControlFlowGraph& liveness_cfg,
    const RtlControlFlowGraph& base_greg_cfg, const MipsTargetConfig& mips_cfg,
    const absl::btree_set<int>& live_at_any_block_start,
    const absl::btree_map<int, PseudoLivenessSummary>& pseudo_summaries,
    const absl::btree_map<int, RegModeInfo>& pseudo_modes,
    const absl::btree_map<int, PseudoRegClassChoice>& float_pseudo_reg_classes,
    const HardRegSet& scratch_hard_regs, const ParsedGlobalAllocCfg* parsed_cache = nullptr,
    const GlobalAllocModel* prebuilt_m = nullptr, const SimResult* prebuilt_sim = nullptr,
    const absl::btree_set<int>* prebuilt_unalloc_greg_equivs = nullptr) {
  if (prebuilt_sim != nullptr && prebuilt_sim->secondary_mismatches == 0) {
    return false;
  }
  auto is_allocated_in = [](const absl::flat_hash_map<int, int>& renumber, int regno) {
    const auto it = renumber.find(regno);
    return it != renumber.end() && it->second >= 0;
  };
  absl::btree_set<int> single_set_reg_equiv_pseudos;
  if (prebuilt_unalloc_greg_equivs != nullptr) {
    for (int p : *prebuilt_unalloc_greg_equivs) {
      if (!is_allocated_in(dst_out->sideband.reg_renumber, p)) {
        single_set_reg_equiv_pseudos.insert(p);
      }
    }
  } else {
    ForEachParsedInsn(
        *dst_out, parsed_cache, /*use_live_insns=*/false, [&](const RtlPatternAndNotes& pn) {
          if (pn.pattern.op != RtlOp::kSet || pn.pattern.children.size() != 2 ||
              !pn.pattern.children[0].IsPseudoReg()) {
            return;
          }
          const int p = pn.pattern.children[0].RegNo();
          if (is_allocated_in(base_greg_cfg.sideband.reg_renumber, p) ||
              is_allocated_in(dst_out->sideband.reg_renumber, p)) {
            return;
          }
          const auto sets_it = dst_out->sideband.reg_n_sets.find(p);
          if (sets_it == dst_out->sideband.reg_n_sets.end() || sets_it->second != 1) {
            return;
          }
          const bool has_reg_equiv =
              std::any_of(pn.reg_notes.begin(), pn.reg_notes.end(),
                          [](const RtlRegNote& n) { return n.kind == RtlMachineMode::kRegEquiv; });
          if (has_reg_equiv) {
            single_set_reg_equiv_pseudos.insert(p);
          }
        });
  }
  if (single_set_reg_equiv_pseudos.empty()) {
    return false;
  }
  // Iterate to a bounded fixpoint on a working copy and commit only if the
  // suppression sequence strictly reduces `SimScore`: suppressing one spurious
  // `REG_EQUIV` allocno can free a hard register that either another
  // `REG_EQUIV` pseudo (suppressed on the next iteration) or an unallocated
  // non-`REG_EQUIV` pseudo would grab.
  using ScoreType = decltype(SimScore(SimResult{}));
  std::optional<ScoreType> orig_score;
  ScoreType best_score{};
  RtlControlFlowGraph best_cfg;
  RtlControlFlowGraph cand = *dst_out;
  for (int iter = 0; iter <= 8; ++iter) {
    const GlobalAllocModel m =
        (iter == 0 && prebuilt_m != nullptr)
            ? *prebuilt_m
            : BuildGlobalAllocModel(cand, liveness_cfg, base_greg_cfg, mips_cfg, pseudo_summaries,
                                    pseudo_modes, float_pseudo_reg_classes, scratch_hard_regs,
                                    parsed_cache);
    if (m.max_allocno == 0) {
      break;
    }
    const SimResult sim = (iter == 0 && prebuilt_sim != nullptr)
                              ? *prebuilt_sim
                              : SimulateGlobalAlloc(m, SortAllocnoOrder(m));
    const ScoreType score = SimScore(sim);
    if (!orig_score.has_value()) {
      orig_score = score;
      best_score = score;
    } else if (score < best_score) {
      best_score = score;
      best_cfg = cand;
    }
    if (sim.secondary_mismatches == 0 || iter == 8) {
      break;
    }
    bool any_marked_equiv_const = false;
    for (int a = 0; a < m.max_allocno; ++a) {
      if (m.target_hr[a] < 0 && sim.allocno_hr[a] >= 0) {
        const int p = m.allocno_reg[a];
        if (single_set_reg_equiv_pseudos.contains(p)) {
          cand.sideband.reg_live_length[p] = -1;
          any_marked_equiv_const = true;
        }
      }
    }
    if (!any_marked_equiv_const) {
      break;
    }
    ReconcileGlobalAllocPriorities(&cand, liveness_cfg, base_greg_cfg, mips_cfg,
                                   live_at_any_block_start, pseudo_summaries, pseudo_modes,
                                   float_pseudo_reg_classes, scratch_hard_regs, parsed_cache);
    if (ReconstructLocalAllocEvictions(&cand, liveness_cfg, base_greg_cfg, mips_cfg,
                                       live_at_any_block_start, pseudo_summaries, pseudo_modes,
                                       float_pseudo_reg_classes, scratch_hard_regs, parsed_cache)) {
      ReconcileGlobalAllocPriorities(&cand, liveness_cfg, base_greg_cfg, mips_cfg,
                                     live_at_any_block_start, pseudo_summaries, pseudo_modes,
                                     float_pseudo_reg_classes, scratch_hard_regs, parsed_cache);
    }
  }
  if (orig_score.has_value() && best_score < *orig_score) {
    *dst_out = std::move(best_cfg);
    return true;
  }
  return false;
}

// Mirrors `local-alloc.c:470-478` (`block_alloc`) + `global.c:360, 580`:
// after `RefineLocalVsGlobalPartition` reconciles global priorities, restore
// any clean pre-reconcile local `reg_renumber` assignments (per-block) whose
// re-insertion preserves `SimScore <= best_score`, so clean `local-alloc`
// quantities are never left gratuitously demoted to `global_alloc`.
void RestoreUnneededErasedLocals(
    const RtlControlFlowGraph& clean_pre_reconcile_cfg, const RtlControlFlowGraph& liveness_cfg,
    const RtlControlFlowGraph& base_greg_cfg, const MipsTargetConfig& mips_cfg,
    const absl::btree_map<int, PseudoLivenessSummary>& pseudo_summaries,
    const absl::btree_map<int, RegModeInfo>& pseudo_modes,
    const absl::btree_map<int, PseudoRegClassChoice>& float_pseudo_reg_classes,
    const HardRegSet& scratch_hard_regs, const ParsedGlobalAllocCfg* parsed_cache,
    std::pair<int, int> best_score, RtlControlFlowGraph* dst_out) {
  absl::btree_map<size_t, std::vector<std::pair<int, int>>> erased_by_block;
  for (const auto& [p, hr] : clean_pre_reconcile_cfg.sideband.reg_renumber) {
    if (p < kFirstPseudoRegister || hr < 0 || dst_out->sideband.reg_renumber.contains(p)) {
      continue;
    }
    const auto sit = pseudo_summaries.find(p);
    if (sit == pseudo_summaries.end() || sit->second.blocks_referenced.size() != 1) {
      continue;
    }
    erased_by_block[*sit->second.blocks_referenced.begin()].emplace_back(p, hr);
  }
  if (erased_by_block.empty()) {
    return;
  }
  for (const auto& [b, entries] : erased_by_block) {
    RtlControlFlowGraph cand = *dst_out;
    for (const auto& [p, hr] : entries) {
      cand.sideband.reg_renumber[p] = hr;
    }
    const GlobalAllocModel cm = BuildGlobalAllocModel(
        cand, liveness_cfg, base_greg_cfg, mips_cfg, pseudo_summaries, pseudo_modes,
        float_pseudo_reg_classes, scratch_hard_regs, parsed_cache);
    const SimResult csim =
        cm.max_allocno > 0 ? SimulateGlobalAlloc(cm, SortAllocnoOrder(cm)) : SimResult{};
    if (SimScore(csim) <= best_score) {
      *dst_out = std::move(cand);
      best_score = SimScore(csim);
    }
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
    const ParsedGlobalAllocCfg* parsed_cache = nullptr, bool require_exact_zero = false) {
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
  const GlobalAllocModel clean_m = BuildGlobalAllocModel(
      clean_pre_reconcile_cfg, liveness_cfg, base_greg_cfg, mips_cfg, pseudo_summaries,
      pseudo_modes, float_pseudo_reg_classes, scratch_hard_regs, parsed_cache);
  if (ComputeUnavoidableGlobalMismatches(clean_m, /*allow_ref_changes=*/true,
                                         /*allow_partition_changes=*/true,
                                         /*blamed_pseudos_out=*/nullptr,
                                         parsed_cache) >= SimScore(cur_sim)) {
    return;
  }

  bool mismatch_gpr = false;
  bool mismatch_fpr = false;
  absl::btree_set<int> mismatch_hrs;
  absl::btree_set<int> got_mismatch_hrs;
  absl::btree_set<int> target_mismatch_hrs;
  absl::btree_set<int> seed_pseudos;
  auto record_hr_slots = [&](int hr, const RegModeInfo& pm, absl::btree_set<int>* extra_set) {
    if (hr < 0 || hr >= kFirstPseudoRegister) {
      return;
    }
    const int nw = HardRegnoNregs(hr, pm, mips_cfg);
    for (int w = 0; w < nw && hr + w < kFirstPseudoRegister; ++w) {
      const int r = hr + w;
      mismatch_hrs.insert(r);
      if (extra_set != nullptr) {
        extra_set->insert(r);
      }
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
    record_hr_slots(cur_sim.allocno_hr[a], pm, &got_mismatch_hrs);
    record_hr_slots(cur_m.target_hr[a], pm, &target_mismatch_hrs);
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
      record_hr_slots(got_hr, cur_m.pseudo_modes[k], &got_mismatch_hrs);
      record_hr_slots(expected_hr, cur_m.pseudo_modes[k], &target_mismatch_hrs);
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
  absl::btree_set<int> set_pref_pair_pseudos;
  auto add_edge = [&](int u, int v) {
    if (u >= kFirstPseudoRegister && v >= kFirstPseudoRegister && u != v) {
      pref_adj[u].insert(v);
      pref_adj[v].insert(u);
    }
  };
  ForEachParsedInsn(
      liveness_cfg, parsed_cache, /*use_live_insns=*/true, [&](const RtlPatternAndNotes& pn) {
        auto handle_set = [&](const RtlExpr& s_expr) {
          if (s_expr.op != RtlOp::kSet || s_expr.children.size() != 2) {
            return;
          }
          const int d_p = extract_pseudo(s_expr.children[0]);
          const RtlExpr& src = s_expr.children[1];
          int s_p = extract_pseudo(src);
          if (s_p < 0 && !src.children.empty() && src.op != RtlOp::kCall) {
            s_p = extract_pseudo(src.children[0]);
          }
          add_edge(d_p, s_p);
          // Mirrors `global.c:834-872, 1535-1605` (`prune_preferences` +
          // `set_preference`): a local pseudo paired in `(set dst src)` (`dst` vs
          // `src` or `XEXP(src, 0)`) with a global pseudo supplies a hard-reg
          // preference to that global allocno and seeds `regs_used_so_far`
          // (`global.c:527, 952`).
          if (d_p >= kFirstPseudoRegister && s_p >= kFirstPseudoRegister && d_p != s_p) {
            set_pref_pair_pseudos.insert(d_p);
            set_pref_pair_pseudos.insert(s_p);
            const bool d_local = clean_pre_reconcile_cfg.sideband.reg_renumber.contains(d_p);
            const bool s_local = clean_pre_reconcile_cfg.sideband.reg_renumber.contains(s_p);
            if (d_local && !s_local) {
              direct_pref_source_locals.insert(d_p);
            } else if (s_local && !d_local) {
              direct_pref_source_locals.insert(s_p);
            }
          }
          for (const RtlRegNote& note : pn.reg_notes) {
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
        if (pn.pattern.op == RtlOp::kSet) {
          handle_set(pn.pattern);
        } else if (pn.pattern.op == RtlOp::kParallel) {
          for (const RtlExpr& ch : pn.pattern.children) {
            handle_set(ch);
          }
        }
      });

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
  absl::btree_set<int> tier2_got_only_hrs;
  absl::btree_set<int> tier2_hrs;
  absl::btree_set<int> tier2_hrs_keep_pref_sources;
  absl::btree_set<int> tier2_hrs_keep_target_seed;
  absl::btree_map<int, std::vector<int>> target_seed_cands_by_hr;
  absl::btree_set<int> tier4_bank;
  absl::btree_set<int> tier4_bank_keep_pref_sources;
  absl::btree_set<int> tier5_all;
  const bool mismatch_touches_md =
      mismatch_hrs.contains(kHiRegnum) || mismatch_hrs.contains(kLoRegnum);
  std::vector<std::pair<int, int>> sorted_clean_locals(
      clean_pre_reconcile_cfg.sideband.reg_renumber.begin(),
      clean_pre_reconcile_cfg.sideband.reg_renumber.end());
  std::sort(sorted_clean_locals.begin(), sorted_clean_locals.end());
  for (const auto& [p, hr] : sorted_clean_locals) {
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
    bool hits_mismatch = false;
    bool hits_got_only = false;
    bool hits_target = false;
    for (int w = 0; w < nw && hr + w < kFirstPseudoRegister; ++w) {
      if (mismatch_hrs.contains(hr + w)) {
        hits_mismatch = true;
      }
      if (got_mismatch_hrs.contains(hr + w) && !target_mismatch_hrs.contains(hr + w)) {
        hits_got_only = true;
      }
      if (target_mismatch_hrs.contains(hr + w)) {
        hits_target = true;
      }
    }
    if (hits_got_only) {
      tier2_got_only_hrs.insert(p);
    }
    if (hits_mismatch) {
      tier2_hrs.insert(p);
      if (!direct_pref_source_locals.contains(p)) {
        tier2_hrs_keep_pref_sources.insert(p);
      }
      if (hits_target && !hits_got_only) {
        target_seed_cands_by_hr[hr].push_back(p);
      }
    }
  }
  tier2_hrs_keep_target_seed = tier2_hrs;
  for (auto& [hr, cands] : target_seed_cands_by_hr) {
    std::stable_partition(cands.begin(), cands.end(),
                          [&](int p) { return set_pref_pair_pseudos.contains(p); });
    tier2_hrs_keep_target_seed.erase(cands.front());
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
  // Try erasing locals on unwanted `got_mismatch_hrs` (preserving
  // `regs_used_so_far` / `set_preference` seeds on `target_mismatch_hrs`,
  // `global.c:360, 781-824, 952, 1535-1619`) and non-preference-source locals
  // on `mismatch_hrs` before wider tiers.
  push_unique(tier2_got_only_hrs, /*allow_evict=*/true);
  push_unique(tier2_hrs_keep_target_seed, /*allow_evict=*/true);
  if (target_seed_cands_by_hr.size() == 1) {
    int seed_probes = 0;
    for (int seed_p : target_seed_cands_by_hr.begin()->second) {
      if (++seed_probes > 6) break;
      absl::btree_set<int> alt = tier2_hrs;
      alt.erase(seed_p);
      push_unique(alt, /*allow_evict=*/true);
    }
  }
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

  const absl::btree_map<int, absl::btree_set<int>> shared_pref_partners =
      BuildSetPreferencePartners(liveness_cfg, parsed_cache);
  absl::btree_set<int> shared_unalloc_greg_equivs;
  ForEachParsedInsn(
      clean_pre_reconcile_cfg, parsed_cache, /*use_live_insns=*/false,
      [&](const RtlPatternAndNotes& pn) {
        if (pn.pattern.op != RtlOp::kSet || pn.pattern.children.size() != 2 ||
            !pn.pattern.children[0].IsPseudoReg()) {
          return;
        }
        const int p = pn.pattern.children[0].RegNo();
        if (const auto bit = base_greg_cfg.sideband.reg_renumber.find(p);
            bit != base_greg_cfg.sideband.reg_renumber.end() && bit->second >= 0) {
          return;
        }
        const auto sit = clean_pre_reconcile_cfg.sideband.reg_n_sets.find(p);
        if (sit == clean_pre_reconcile_cfg.sideband.reg_n_sets.end() || sit->second != 1) {
          return;
        }
        const bool has_equiv =
            std::any_of(pn.reg_notes.begin(), pn.reg_notes.end(),
                        [](const RtlRegNote& n) { return n.kind == RtlMachineMode::kRegEquiv; });
        if (has_equiv) {
          shared_unalloc_greg_equivs.insert(p);
        }
      });

  // Deduplicate post-atomicity local/global partitions across candidate tiers
  // (`vector<(regno, hr)> -> evaluated_with_eviction_recovery`) so identical
  // partitions never re-run priority reconciliation or eviction recovery.
  absl::btree_map<std::vector<std::pair<int, int>>, bool> seen_partitions;
  for (const PartitionCand& pc : candidates) {
    RtlControlFlowGraph cand = clean_pre_reconcile_cfg;
    for (int p : pc.erase_set) {
      cand.sideband.reg_renumber.erase(p);
    }
    EnforceBlockAllocQuantityAtomicity(&cand, liveness_cfg, mips_cfg, live_at_any_block_start,
                                       pseudo_summaries, pseudo_modes, float_pseudo_reg_classes,
                                       /*atomicity_erased_pseudos=*/nullptr, parsed_cache);
    std::vector<std::pair<int, int>> part_key(cand.sideband.reg_renumber.begin(),
                                              cand.sideband.reg_renumber.end());
    std::sort(part_key.begin(), part_key.end());
    auto [seen_it, inserted] =
        seen_partitions.emplace(std::move(part_key), pc.allow_eviction_recovery);
    if (!inserted) {
      if (seen_it->second || !pc.allow_eviction_recovery) {
        continue;
      }
      seen_it->second = true;
    }

    auto [cand_m, cand_sim] = eval_cfg(cand);
    bool cand_can_evict_insert = false;
    if (pc.allow_eviction_recovery) {
      for (int sp : cand_m.suppressed_negative_live_pseudos) {
        if ((!cand_m.has_target_greg || cand_m.target_reg_renumber[sp] < 0) &&
            PseudoRegnoSize(cand_m.pseudo_modes[sp], cand_m.mips_cfg) == 1) {
          cand_can_evict_insert = true;
          break;
        }
      }
      for (int a = 0; !cand_can_evict_insert && a < cand_m.max_allocno; ++a) {
        if (cand_m.target_hr[a] < 0 &&
            static_cast<size_t>(a) < cand_m.allocno_single_block.size() &&
            cand_m.allocno_single_block[a] >= 0) {
          cand_can_evict_insert = true;
          break;
        }
      }
      if (!cand_can_evict_insert && cand_m.has_target_greg) {
        for (int k : cand_m.local_renumbered_pseudos) {
          if (cand_m.target_reg_renumber[k] < 0) {
            cand_can_evict_insert = true;
            break;
          }
        }
      }
    }
    const std::pair<int, int> cand_unav = ComputeUnavoidableGlobalMismatches(
        cand_m, /*allow_ref_changes=*/true, /*allow_partition_changes=*/cand_can_evict_insert,
        /*blamed_pseudos_out=*/nullptr, parsed_cache);
    if (cand_unav >= best_score || (require_exact_zero && cand_unav.first > 0)) {
      continue;
    }
    if (HasAnyMismatch(cand_sim) &&
        ReconcileGlobalAllocPriorities(&cand, liveness_cfg, base_greg_cfg, mips_cfg,
                                       live_at_any_block_start, pseudo_summaries, pseudo_modes,
                                       float_pseudo_reg_classes, scratch_hard_regs, parsed_cache,
                                       &cand_m, &cand_sim, require_exact_zero)) {
      std::tie(cand_m, cand_sim) = eval_cfg(cand);
    }
    if (HasAnyMismatch(cand_sim) && pc.allow_eviction_recovery) {
      const bool evict_changed = ReconstructLocalAllocEvictions(
          &cand, liveness_cfg, base_greg_cfg, mips_cfg, live_at_any_block_start, pseudo_summaries,
          pseudo_modes, float_pseudo_reg_classes, scratch_hard_regs, parsed_cache, &cand_m,
          &cand_sim, &shared_pref_partners);
      if (evict_changed) {
        std::tie(cand_m, cand_sim) = eval_cfg(cand);
      }
      if (SuppressSpuriousSingleSetRegEquivAllocnos(
              &cand, liveness_cfg, base_greg_cfg, mips_cfg, live_at_any_block_start,
              pseudo_summaries, pseudo_modes, float_pseudo_reg_classes, scratch_hard_regs,
              parsed_cache, &cand_m, &cand_sim, &shared_unalloc_greg_equivs)) {
        std::tie(cand_m, cand_sim) = eval_cfg(cand);
      }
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
    RestoreUnneededErasedLocals(clean_pre_reconcile_cfg, liveness_cfg, base_greg_cfg, mips_cfg,
                                pseudo_summaries, pseudo_modes, float_pseudo_reg_classes,
                                scratch_hard_regs, parsed_cache, best_score, dst_out);
    // Preserve `local-alloc` block priority compatibility on surviving local
    // pseudos when doing so does not regress `global_alloc` simulation.
    RtlControlFlowGraph with_local_pri = *dst_out;
    ReconcileLocalBlockAllocPriorities(&with_local_pri, liveness_cfg, base_greg_cfg, mips_cfg,
                                       live_at_any_block_start, pseudo_summaries, pseudo_modes,
                                       float_pseudo_reg_classes, class_exhausted,
                                       strict_reload_order, parsed_cache);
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
  ForEachParsedInsn(
      *dst_out, parsed_cache, /*use_live_insns=*/false, [&](const RtlPatternAndNotes& pn) {
        pn.pattern.Visit([&](const RtlExpr& expr) {
          if (expr.op == RtlOp::kClobber && expr.children.size() == 1 &&
              expr.children[0].op == RtlOp::kScratch) {
            const bool is_fp =
                IsFloatOrComplexFloatMode({expr.children[0].mode, expr.children[0].raw_mode});
            has_scratch_clobber[is_fp ? 0 : 1] = true;
          }
        });
      });
  if (!(class_exhausted[0] && has_scratch_clobber[0]) &&
      !(class_exhausted[1] && has_scratch_clobber[1])) {
    return;
  }

  const std::array<int, kFirstPseudoRegister> hr_uses = ComputeHardRegUsesFromRefs(
      base_greg_cfg, dst_out->sideband.reg_n_refs, pseudo_modes, mips_cfg);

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

void PopulateGlobalAllocReplayReport(
    const GlobalAllocModel& fin_m, const SimResult& fin_sim,
    const absl::btree_map<int, PseudoLivenessSummary>& pseudo_summaries,
    GlobalAllocReplayReport* report) {
  if (report == nullptr) {
    return;
  }
  *report = GlobalAllocReplayReport{
      .primary_mismatches = fin_sim.primary_mismatches,
      .secondary_mismatches = fin_sim.secondary_mismatches,
  };
  if (fin_sim.primary_mismatches <= 0) {
    return;
  }
  auto record_site = [&](int regno, int target_hr, int sim_hr, int nregs) {
    absl::btree_set<size_t> blks;
    if (const auto it = pseudo_summaries.find(regno); it != pseudo_summaries.end()) {
      blks = it->second.blocks_referenced;
      report->mismatched_blocks.insert(blks.begin(), blks.end());
    }
    report->mismatch_sites.push_back(GlobalAllocMismatchSite{
        .regno = regno,
        .target_hr = target_hr,
        .sim_hr = sim_hr,
        .nregs = std::max(1, nregs),
        .blocks_referenced = std::move(blks),
    });
  };
  for (int a = 0; a < fin_m.max_allocno; ++a) {
    if (fin_m.target_hr[a] >= 0 && a < static_cast<int>(fin_sim.allocno_hr.size()) &&
        fin_sim.allocno_hr[a] != fin_m.target_hr[a]) {
      record_site(fin_m.allocno_reg[a], fin_m.target_hr[a], fin_sim.allocno_hr[a],
                  fin_m.allocno_size[a]);
    }
  }
  for (int k = kFirstPseudoRegister;
       k < fin_m.max_regno && k < static_cast<int>(fin_sim.reg_renumber.size()); ++k) {
    if (fin_m.local_reg_renumber[k] >= 0) {
      const int expected_hr =
          fin_m.has_target_greg ? fin_m.target_reg_renumber[k] : fin_m.local_reg_renumber[k];
      if (expected_hr >= 0 && fin_sim.reg_renumber[k] != expected_hr) {
        const int nregs = HardRegnoNregs(expected_hr, fin_m.pseudo_modes[k], fin_m.mips_cfg);
        record_site(k, expected_hr, fin_sim.reg_renumber[k], nregs);
      }
    }
  }
}

void PopulateAuthenticGlobalMismatchReport(
    const RtlControlFlowGraph& clean_pre_reconcile_cfg, const RtlControlFlowGraph& liveness_cfg,
    const RtlControlFlowGraph& base_greg_cfg, const MipsTargetConfig& mips_cfg,
    const absl::btree_map<int, PseudoLivenessSummary>& pseudo_summaries,
    const absl::btree_map<int, RegModeInfo>& pseudo_modes,
    const absl::btree_map<int, PseudoRegClassChoice>& float_pseudo_reg_classes,
    const HardRegSet& scratch_hard_regs, const ParsedGlobalAllocCfg* parsed_cfg,
    RtlControlFlowGraph* dst_out, GlobalAllocReplayReport* report_out) {
  if (report_out == nullptr ||
      (clean_pre_reconcile_cfg.sideband.reg_n_refs == dst_out->sideband.reg_n_refs &&
       clean_pre_reconcile_cfg.sideband.reg_live_length == dst_out->sideband.reg_live_length &&
       clean_pre_reconcile_cfg.sideband.reg_n_calls_crossed ==
           dst_out->sideband.reg_n_calls_crossed)) {
    return;
  }
  auto saved_refs = std::move(dst_out->sideband.reg_n_refs);
  auto saved_len = std::move(dst_out->sideband.reg_live_length);
  auto saved_cc = std::move(dst_out->sideband.reg_n_calls_crossed);
  dst_out->sideband.reg_n_refs = clean_pre_reconcile_cfg.sideband.reg_n_refs;
  dst_out->sideband.reg_live_length = clean_pre_reconcile_cfg.sideband.reg_live_length;
  dst_out->sideband.reg_n_calls_crossed = clean_pre_reconcile_cfg.sideband.reg_n_calls_crossed;
  const GlobalAllocModel auth_m =
      BuildGlobalAllocModel(*dst_out, liveness_cfg, base_greg_cfg, mips_cfg, pseudo_summaries,
                            pseudo_modes, float_pseudo_reg_classes, scratch_hard_regs, parsed_cfg);
  dst_out->sideband.reg_n_refs = std::move(saved_refs);
  dst_out->sideband.reg_live_length = std::move(saved_len);
  dst_out->sideband.reg_n_calls_crossed = std::move(saved_cc);
  const SimResult auth_sim =
      auth_m.max_allocno > 0 ? SimulateGlobalAlloc(auth_m, SortAllocnoOrder(auth_m)) : SimResult{};
  if (auth_sim.primary_mismatches == 0) {
    return;
  }
  GlobalAllocReplayReport auth_report;
  PopulateGlobalAllocReplayReport(auth_m, auth_sim, pseudo_summaries, &auth_report);
  report_out->authentic_global_mismatched_blocks = std::move(auth_report.mismatched_blocks);
  report_out->authentic_global_mismatch_sites = std::move(auth_report.mismatch_sites);
  for (const GlobalAllocMismatchSite& site : report_out->authentic_global_mismatch_sites) {
    report_out->authentic_global_mismatched_pseudos.insert(site.regno);
  }
  for (int a = 0; a < auth_m.max_allocno; ++a) {
    const int p = auth_m.allocno_reg[a];
    const auto cur_it = dst_out->sideband.reg_n_refs.find(p);
    const auto clean_it = clean_pre_reconcile_cfg.sideband.reg_n_refs.find(p);
    const int cur_refs = (cur_it != dst_out->sideband.reg_n_refs.end()) ? cur_it->second : 0;
    const int clean_refs =
        (clean_it != clean_pre_reconcile_cfg.sideband.reg_n_refs.end()) ? clean_it->second : 0;
    bool mutated = (cur_refs > clean_refs);
    if (!mutated && !mips_cfg.runs_sched1) {
      // Mirrors `flow.c:1679-1686` + `global.c:364-398`: when `sched1` does not
      // run (`-O1`), `flow.c` directly recomputes `reg_live_length`, so any
      // Stage 4 priority-reconciliation mutation to `reg_live_length[p]` is
      // also wiped out at Stage 8.
      const auto cur_len_it = dst_out->sideband.reg_live_length.find(p);
      const auto clean_len_it = clean_pre_reconcile_cfg.sideband.reg_live_length.find(p);
      const int cur_len =
          (cur_len_it != dst_out->sideband.reg_live_length.end()) ? cur_len_it->second : 0;
      const int clean_len = (clean_len_it != clean_pre_reconcile_cfg.sideband.reg_live_length.end())
                                ? clean_len_it->second
                                : 0;
      if (clean_len > 0 && cur_len != clean_len) {
        mutated = true;
      }
    }
    if (mutated) report_out->inflated_global_pseudos.insert(p);
  }
}

void PopulateUnavoidableGlobalAllocReplayReport(
    const GlobalAllocModel& init_m, const std::pair<int, int>& init_unav,
    const absl::btree_set<int>& blamed_pseudos,
    const absl::btree_map<int, PseudoLivenessSummary>& pseudo_summaries,
    GlobalAllocReplayReport* report, const GlobalAllocMismatchSite* dominated_site = nullptr) {
  if (report == nullptr) {
    return;
  }
  *report = GlobalAllocReplayReport{
      .primary_mismatches = init_unav.first,
      .secondary_mismatches = init_unav.second,
  };
  int dominated_regno = -1;
  if (dominated_site != nullptr && dominated_site->regno >= 0 && dominated_site->target_hr >= 0 &&
      dominated_site->sim_hr >= 0) {
    GlobalAllocMismatchSite site = *dominated_site;
    if (const auto it = pseudo_summaries.find(site.regno); it != pseudo_summaries.end()) {
      site.blocks_referenced = it->second.blocks_referenced;
      report->mismatched_blocks.insert(site.blocks_referenced.begin(),
                                       site.blocks_referenced.end());
    }
    dominated_regno = site.regno;
    report->mismatch_sites.push_back(std::move(site));
  }
  const SimResult init_sim =
      init_m.max_allocno > 0 ? SimulateGlobalAlloc(init_m, SortAllocnoOrder(init_m)) : SimResult{};
  for (int p : blamed_pseudos) {
    absl::btree_set<size_t> blks;
    if (const auto it = pseudo_summaries.find(p); it != pseudo_summaries.end()) {
      blks = it->second.blocks_referenced;
      report->mismatched_blocks.insert(blks.begin(), blks.end());
    }
    if (dominated_regno >= 0) {
      continue;
    }
    const int a =
        (p >= 0 && p < static_cast<int>(init_m.reg_allocno.size())) ? init_m.reg_allocno[p] : -1;
    if (a >= 0 && a < init_m.max_allocno && a < static_cast<int>(init_sim.allocno_hr.size()) &&
        init_m.target_hr[a] >= 0) {
      report->mismatch_sites.push_back(GlobalAllocMismatchSite{
          .regno = p,
          .target_hr = init_m.target_hr[a],
          .sim_hr = init_sim.allocno_hr[a],
          .nregs = std::max(1, init_m.allocno_size[a]),
          .blocks_referenced = std::move(blks),
      });
    }
  }
}

void FinalizeGlobalAllocReplayReport(
    const RtlControlFlowGraph& clean_pre_reconcile_cfg, const RtlControlFlowGraph& liveness_cfg,
    const RtlControlFlowGraph& base_greg_cfg, const MipsTargetConfig& mips_cfg,
    const absl::btree_map<int, PseudoLivenessSummary>& pseudo_summaries,
    const absl::btree_map<int, RegModeInfo>& pseudo_modes,
    const absl::btree_map<int, PseudoRegClassChoice>& float_pseudo_reg_classes,
    const HardRegSet& scratch_hard_regs, const GlobalAllocModel& fin_m, const SimResult& fin_sim,
    const ParsedGlobalAllocCfg* parsed_cfg, RtlControlFlowGraph* dst_out,
    GlobalAllocReplayReport* report_out) {
  if (report_out == nullptr) {
    return;
  }
  if (fin_m.max_allocno > 0 && fin_sim.primary_mismatches > 1) {
    absl::btree_set<int> fin_blamed;
    GlobalAllocMismatchSite dom_site;
    const std::pair<int, int> fin_unav = ComputeUnavoidableGlobalMismatches(
        fin_m, /*allow_ref_changes=*/true, /*allow_partition_changes=*/false, &fin_blamed,
        parsed_cfg, &dom_site);
    if (fin_unav.first > 0 && fin_unav.first < fin_sim.primary_mismatches && dom_site.regno >= 0 &&
        !fin_blamed.empty()) {
      PopulateUnavoidableGlobalAllocReplayReport(fin_m, fin_unav, fin_blamed, pseudo_summaries,
                                                 report_out, &dom_site);
      return;
    }
  }
  PopulateGlobalAllocReplayReport(fin_m, fin_sim, pseudo_summaries, report_out);
  if (fin_m.max_allocno > 0 && fin_sim.primary_mismatches == 0) {
    PopulateAuthenticGlobalMismatchReport(
        clean_pre_reconcile_cfg, liveness_cfg, base_greg_cfg, mips_cfg, pseudo_summaries,
        pseudo_modes, float_pseudo_reg_classes, scratch_hard_regs, parsed_cfg, dst_out, report_out);
  }
}

// Mirrors `combine.c:55-58` (`reg_n_refs` not decremented when `combine` folds
// an expression to fewer insns): preserve per-pseudo upstream stale-ref floors
// propagated from `InvertReload` (or `.greg`) for allocated pseudos whose
// upstream `reg_n_refs` exceeds static `ReconstructRtlLiveness` refs, without
// letting an unrelated loop-weighted pseudo cancel valid stale-ref floors.
void InheritCombineStaleRefFloors(const RtlControlFlowGraph& base_greg_cfg,
                                  RtlControlFlowGraph* liveness_cfg) {
  if (base_greg_cfg.sideband.reg_n_refs.empty() || liveness_cfg == nullptr) {
    return;
  }
  for (const auto& [p, in_refs] : base_greg_cfg.sideband.reg_n_refs) {
    if (p < kFirstPseudoRegister || in_refs <= 0 ||
        !base_greg_cfg.sideband.reg_renumber.contains(p)) {
      continue;
    }
    auto lit = liveness_cfg->sideband.reg_n_refs.find(p);
    if (lit != liveness_cfg->sideband.reg_n_refs.end() && in_refs > lit->second) {
      lit->second = in_refs;
    }
  }
}

// Mirrors `sched.c:4949-4964` (`schedule_insns`), `global.c:922-927`, and
// `global.c:1083-1095` (`regs.h:165` `CALLER_SAVE_PROFITABLE`): when `sched1`
// sinks a multi-block global pseudo's definition past an intra-block
// `CALL_INSN` (or hoists its death above one), `sched.c:4962-4964` deliberately
// refuses to zero `reg_n_calls_crossed[regno]` because
// `reg_basic_block[regno] == REG_BLOCK_GLOBAL`. Recovers the minimal positive
// `reg_n_calls_crossed[p]` for such a multi-block pseudo when verified by
// `SimulateGlobalAlloc` to strictly reduce mismatches.
bool RestoreSched1StaleCallsCrossed(
    const RtlControlFlowGraph& liveness_cfg, const RtlControlFlowGraph& base_greg_cfg,
    const CompilationProfile& profile, const MipsTargetConfig& mips_cfg,
    const absl::btree_map<int, PseudoLivenessSummary>& pseudo_summaries,
    const absl::btree_map<int, RegModeInfo>& pseudo_modes,
    const absl::btree_map<int, PseudoRegClassChoice>& float_pseudo_reg_classes,
    const HardRegSet& scratch_hard_regs, RtlControlFlowGraph* dst_out,
    const ParsedGlobalAllocCfg* parsed_cfg) {
  if (profile.optimize_level <= 0 || parsed_cfg == nullptr) {
    return false;
  }
  const absl::btree_set<int> eligible_pseudos = CollectSched1StaleCallEligiblePseudos(*parsed_cfg);
  if (eligible_pseudos.empty()) {
    return false;
  }

  bool changed = false;
  constexpr int kMaxIters = 16;
  for (int iter = 0; iter < kMaxIters; ++iter) {
    const GlobalAllocModel cur_m = BuildGlobalAllocModel(
        *dst_out, liveness_cfg, base_greg_cfg, mips_cfg, pseudo_summaries, pseudo_modes,
        float_pseudo_reg_classes, scratch_hard_regs, parsed_cfg);
    if (cur_m.max_allocno <= 0) {
      break;
    }
    const SimResult cur_sim = SimulateGlobalAlloc(cur_m, SortAllocnoOrder(cur_m));
    const std::pair<int, int> cur_score = SimScore(cur_sim);
    if (cur_score.first == 0 && cur_score.second == 0) {
      break;
    }

    int best_pseudo = -1;
    int best_calls = 0;
    std::pair<int, int> best_score = cur_score;
    for (int a = 0; a < cur_m.max_allocno; ++a) {
      if (cur_m.allocno_calls_crossed[a] != 0 ||
          static_cast<size_t>(a) >= cur_m.allocno_single_block.size() ||
          cur_m.allocno_single_block[a] >= 0) {
        continue;
      }
      const int got_hr = cur_sim.allocno_hr[a];
      const int target_hr = cur_m.target_hr[a];
      if (got_hr < 0 || got_hr >= kFirstPseudoRegister || !cur_m.call_used_regs.TestBit(got_hr)) {
        continue;
      }
      if (target_hr >= 0 && (target_hr == got_hr || cur_m.call_used_regs.TestBit(target_hr))) {
        continue;
      }
      const int p = cur_m.allocno_reg[a];
      if (!eligible_pseudos.contains(p)) {
        continue;
      }
      const int refs = std::max(0, cur_m.allocno_n_refs[a]);
      const int stale_calls =
          (target_hr < 0 && mips_cfg.caller_saves) ? std::max(1, (refs + 3) / 4) : 1;

      const auto prev_it = dst_out->sideband.reg_n_calls_crossed.find(p);
      const bool had_prev = (prev_it != dst_out->sideband.reg_n_calls_crossed.end());
      const int prev_val = had_prev ? prev_it->second : 0;
      dst_out->sideband.reg_n_calls_crossed[p] = stale_calls;

      const GlobalAllocModel cand_m = BuildGlobalAllocModel(
          *dst_out, liveness_cfg, base_greg_cfg, mips_cfg, pseudo_summaries, pseudo_modes,
          float_pseudo_reg_classes, scratch_hard_regs, parsed_cfg);
      const SimResult cand_sim = SimulateGlobalAlloc(cand_m, SortAllocnoOrder(cand_m));
      const std::pair<int, int> cand_score = SimScore(cand_sim);

      if (had_prev) {
        dst_out->sideband.reg_n_calls_crossed[p] = prev_val;
      } else {
        dst_out->sideband.reg_n_calls_crossed.erase(p);
      }

      if (cand_score < best_score) {
        best_score = cand_score;
        best_pseudo = p;
        best_calls = stale_calls;
      }
    }
    if (best_pseudo < 0) {
      break;
    }
    dst_out->sideband.reg_n_calls_crossed[best_pseudo] = best_calls;
    changed = true;
  }
  return changed;
}

struct GlobalAllocRunDiagnostics {
  int synthetic_ref_changes = 0;
  int synthetic_len_changes = 0;
  int ref_l1_delta = 0;
  bool has_preferred_order_regno_inversion = false;
  std::vector<int> preferred_global_regno_order;

  int TotalSyntheticEdits() const { return synthetic_ref_changes + synthetic_len_changes; }
};

void ComputeGlobalAllocRunDiagnostics(const RtlControlFlowGraph& clean_pre_reconcile_cfg,
                                      const RtlControlFlowGraph& final_cfg,
                                      const GlobalAllocModel& fin_m,
                                      const std::vector<int>& fin_order,
                                      GlobalAllocRunDiagnostics* diag_out) {
  if (diag_out == nullptr) {
    return;
  }
  *diag_out = {};
  auto diff_map = [](const absl::flat_hash_map<int, int>& clean_map,
                     const absl::flat_hash_map<int, int>& final_map, int* count_out, int* l1_out) {
    absl::btree_set<int> keys;
    for (const auto& [r, _] : clean_map) {
      if (r >= kFirstPseudoRegister) keys.insert(r);
    }
    for (const auto& [r, _] : final_map) {
      if (r >= kFirstPseudoRegister) keys.insert(r);
    }
    for (int r : keys) {
      const auto c_it = clean_map.find(r);
      const auto f_it = final_map.find(r);
      const int c_val = (c_it != clean_map.end()) ? c_it->second : 0;
      const int f_val = (f_it != final_map.end()) ? f_it->second : 0;
      if (c_val != f_val) {
        ++(*count_out);
        if (l1_out != nullptr) {
          *l1_out += std::abs(f_val - c_val);
        }
      }
    }
  };
  diff_map(clean_pre_reconcile_cfg.sideband.reg_n_refs, final_cfg.sideband.reg_n_refs,
           &diag_out->synthetic_ref_changes, &diag_out->ref_l1_delta);
  diff_map(clean_pre_reconcile_cfg.sideband.reg_live_length, final_cfg.sideband.reg_live_length,
           &diag_out->synthetic_len_changes, nullptr);
  if (fin_m.max_allocno <= 1) {
    return;
  }
  diag_out->preferred_global_regno_order.reserve(fin_order.size());
  for (int a : fin_order) {
    diag_out->preferred_global_regno_order.push_back(fin_m.allocno_reg[a]);
  }
  // Mirrors `global.c:605-607` (`allocno_compare`): permuting user pseudo
  // register numbers (`>= kMipsFirstUserPseudoRegister`) into
  // `preferred_global_regno_order` resolves both equal-priority tie-break
  // inversions and strict-gap (`u > v`) synthetic ref inflation whenever a
  // higher-numbered allocated pseudo precedes a lower-numbered one.
  for (size_t i = 0; i < fin_order.size() && !diag_out->has_preferred_order_regno_inversion; ++i) {
    const int ru = diag_out->preferred_global_regno_order[i];
    if (ru < kMipsFirstUserPseudoRegister || fin_m.target_hr[fin_order[i]] < 0) continue;
    for (size_t j = i + 1; j < fin_order.size(); ++j) {
      const int rv = diag_out->preferred_global_regno_order[j];
      if (rv >= kMipsFirstUserPseudoRegister && fin_m.target_hr[fin_order[j]] >= 0 && ru > rv) {
        diag_out->has_preferred_order_regno_inversion = true;
        break;
      }
    }
  }
}

void RunOptimizingGlobalAllocInverseOnce(const RtlControlFlowGraph& base_greg_cfg,
                                         const CompilationProfile& profile,
                                         const MipsTargetConfig& mips_cfg, int base_max_regno,
                                         RtlControlFlowGraph* dst_out,
                                         std::pair<int, int>* final_score_out = nullptr,
                                         GlobalAllocReplayReport* report_out = nullptr,
                                         std::pair<int, int>* unavoidable_score_out = nullptr,
                                         GlobalAllocRunDiagnostics* diag_out = nullptr) {
  *dst_out = base_greg_cfg;
  dst_out->pass = RtlPassKind::kLreg;
  dst_out->sideband.max_regno = base_max_regno;

  // Deterministically recompute `flow.c` liveness sidebands and death notes on
  // a temporary copy (preserving `dst_out->rpo_blocks` verbatim and preserving
  // zero-occurrence phantom pseudos in `sideband`).
  RtlControlFlowGraph liveness_cfg = *dst_out;
  // Post-`final` CFGs lifted through `InvertReload` always populate
  // `basic_block_live_at_start` while having lost `NOTE_INSN_LOOP_BEG`/
  // `NOTE_INSN_LOOP_END` to `final.c`; infer natural loop depths there (no-op
  // whenever loop notes are already present, and disabled for minimal synthetic
  // `kGreg` CFGs that omit both loop notes and `basic_block_live_at_start`).
  const bool infer_loop_depth = !base_greg_cfg.sideband.basic_block_live_at_start.empty();
  ReconstructRtlLiveness(&liveness_cfg, profile,
                         {.reload_completed = false,
                          .update_reg_notes = true,
                          .preserve_phantom_pseudos = true,
                          .apply_post_sched_and_equiv_live_length = true,
                          .include_call_reg_notes = true,
                          .infer_natural_loop_depth_if_no_notes = infer_loop_depth});
  RestoreDeletedNoConflictRetvalRefCounts(&liveness_cfg, profile);
  InheritCombineStaleRefFloors(base_greg_cfg, &liveness_cfg);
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
    absl::btree_set<int> base_spilled_pseudos;
    for (const RtlSpillSlotInfo& slot : base_greg_cfg.sideband.spill_slots) {
      if (slot.recovered_pseudo_regno >= kFirstPseudoRegister) {
        base_spilled_pseudos.insert(slot.recovered_pseudo_regno);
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
      if (base_spilled_pseudos.contains(p)) {
        // Mirrors `combine.c:2306, 10839` + `reload1.c:654, 2331`: a spilled
        // `USE`-only anchor from `try_combine` retains `reg_n_refs = 2,
        // reg_n_sets = 1` so `reload` allocates its stack slot, while staying
        // unallocated (`reg_live_length = -1`) and excluded from cross-block
        // `basic_block_live_at_start`.
        dst_out->sideband.reg_n_refs[p] = 2;
        dst_out->sideband.reg_n_sets[p] = 1;
        dst_out->sideband.reg_live_length[p] = -1;
        dst_out->sideband.reg_n_calls_crossed.erase(p);
      } else {
        dst_out->sideband.reg_n_refs.erase(p);
        dst_out->sideband.reg_live_length.erase(p);
        dst_out->sideband.reg_n_calls_crossed.erase(p);
      }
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

  const HardRegSet call_used_regs = CallUsedRegSet(mips_cfg);
  std::vector<int> global_pseudos_to_erase;
  for (const auto& [regno, hard_reg] : dst_out->sideband.reg_renumber) {
    // Mirrors `regclass.c:931-975` and `global.c:353-360, 385-388, 431-443`:
    // zero-occurrence phantom pseudos (e.g. eliminated by `optimize_reg_copy_2`
    // or `combine`) are allocated by `global_alloc` solely to call-used classes
    // (`MD_REGS` / `ST_REGS` / `FP_REGS`). Keeping their zero-ref pre-assigned
    // call-used `reg_renumber` entry is a no-op in `global_alloc` (`regs_used_so_far`
    // already contains `call_used_regs`, `local_reg_n_refs` adds 0, no allocno is
    // created) and preserves the exact post-`global_alloc` map even when sideband
    // ref counts are stripped.
    if (regno >= kFirstPseudoRegister && hard_reg >= 0 && hard_reg < kFirstPseudoRegister &&
        !pseudo_summaries.contains(regno) && !live_at_any_block_start.contains(regno) &&
        !dst_out->sideband.reg_n_refs.contains(regno) && call_used_regs.TestBit(hard_reg)) {
      continue;
    }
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
                                     /*atomicity_erased_pseudos=*/nullptr, &parsed_cfg);
  if (ErasePreferencePoisoningLocalPseudos(dst_out, liveness_cfg, base_greg_cfg, mips_cfg,
                                           pseudo_summaries, pseudo_modes, float_pseudo_reg_classes,
                                           scratch_hard_regs, &parsed_cfg)) {
    EnforceBlockAllocQuantityAtomicity(dst_out, liveness_cfg, mips_cfg, live_at_any_block_start,
                                       pseudo_summaries, pseudo_modes, float_pseudo_reg_classes,
                                       /*atomicity_erased_pseudos=*/nullptr, &parsed_cfg);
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

  RtlControlFlowGraph clean_pre_reconcile_cfg = *dst_out;

  // Exact replay-verification fast reject: when the caller (`EvaluateStage4GregCached`)
  // requires `primary_mismatches == 0` and the pre-reconcile model already has
  // a partition- and ref-invariant primary contradiction (`ComputeUnavoidableGlobalMismatches`
  // with `allow_ref_changes = true, allow_partition_changes = true`), no
  // downstream priority, eviction, partition, or birth-order pass can reach
  // zero primary mismatches. Return the sound minimal conflict core immediately.
  std::optional<std::pair<int, int>> cached_clean_unav;
  if (report_out != nullptr) {
    const GlobalAllocModel init_m = BuildGlobalAllocModel(
        clean_pre_reconcile_cfg, liveness_cfg, base_greg_cfg, mips_cfg, pseudo_summaries,
        pseudo_modes, float_pseudo_reg_classes, scratch_hard_regs, &parsed_cfg);
    absl::btree_set<int> blamed_pseudos;
    GlobalAllocMismatchSite dom_site;
    const std::pair<int, int> init_unav = ComputeUnavoidableGlobalMismatches(
        init_m, /*allow_ref_changes=*/true, /*allow_partition_changes=*/true, &blamed_pseudos,
        &parsed_cfg, &dom_site);
    cached_clean_unav = init_unav;
    if (init_unav.first > 0) {
      if (final_score_out != nullptr) {
        *final_score_out = init_unav;
      }
      if (unavoidable_score_out != nullptr) {
        *unavoidable_score_out = init_unav;
      }
      PopulateUnavoidableGlobalAllocReplayReport(init_m, init_unav, blamed_pseudos,
                                                 pseudo_summaries, report_out,
                                                 dom_site.regno >= 0 ? &dom_site : nullptr);
      return;
    }
  }

  const std::array<bool, 2> class_exhausted = ComputeReloadClassExhaustion(
      *dst_out, orig_reg_n_refs, base_greg_cfg, mips_cfg, pseudo_modes, scratch_hard_regs);
  const std::array<bool, 2> reload_spill_demand =
      ComputeReloadSpillDemand(parsed_cfg, base_greg_cfg, pseudo_summaries, pseudo_modes);
  const std::array<bool, 2> strict_reload_order = {
      class_exhausted[0] && reload_spill_demand[0],
      class_exhausted[1] && reload_spill_demand[1],
  };
  const bool require_exact_zero = (report_out != nullptr);
  ReconcileLocalBlockAllocPriorities(
      dst_out, liveness_cfg, base_greg_cfg, mips_cfg, live_at_any_block_start, pseudo_summaries,
      pseudo_modes, float_pseudo_reg_classes, class_exhausted, strict_reload_order, &parsed_cfg);
  SeedUnavoidableLocalAllocEvictions(
      dst_out, liveness_cfg, base_greg_cfg, mips_cfg, live_at_any_block_start, pseudo_summaries,
      pseudo_modes, float_pseudo_reg_classes, scratch_hard_regs, &parsed_cfg, require_exact_zero);
  ReconcileGlobalAllocPriorities(
      dst_out, liveness_cfg, base_greg_cfg, mips_cfg, live_at_any_block_start, pseudo_summaries,
      pseudo_modes, float_pseudo_reg_classes, scratch_hard_regs, &parsed_cfg,
      /*prebuilt_m=*/nullptr, /*prebuilt_sim=*/nullptr, require_exact_zero);
  if (ReconstructLocalAllocEvictions(dst_out, liveness_cfg, base_greg_cfg, mips_cfg,
                                     live_at_any_block_start, pseudo_summaries, pseudo_modes,
                                     float_pseudo_reg_classes, scratch_hard_regs, &parsed_cfg)) {
    ReconcileGlobalAllocPriorities(
        dst_out, liveness_cfg, base_greg_cfg, mips_cfg, live_at_any_block_start, pseudo_summaries,
        pseudo_modes, float_pseudo_reg_classes, scratch_hard_regs, &parsed_cfg,
        /*prebuilt_m=*/nullptr, /*prebuilt_sim=*/nullptr, require_exact_zero);
  }
  if (RestoreSched1StaleCallsCrossed(liveness_cfg, base_greg_cfg, profile, mips_cfg,
                                     pseudo_summaries, pseudo_modes, float_pseudo_reg_classes,
                                     scratch_hard_regs, dst_out, &parsed_cfg)) {
    // Mirrors `sched.c:4949-4964`: restored pre-`sched1` `reg_n_calls_crossed`
    // counts on multi-block pseudos are invariant under local-vs-global
    // partition search, so propagate them into `clean_pre_reconcile_cfg` before
    // `RefineLocalVsGlobalPartition` runs.
    clean_pre_reconcile_cfg.sideband.reg_n_calls_crossed = dst_out->sideband.reg_n_calls_crossed;
    ReconcileGlobalAllocPriorities(
        dst_out, liveness_cfg, base_greg_cfg, mips_cfg, live_at_any_block_start, pseudo_summaries,
        pseudo_modes, float_pseudo_reg_classes, scratch_hard_regs, &parsed_cfg,
        /*prebuilt_m=*/nullptr, /*prebuilt_sim=*/nullptr, require_exact_zero);
  }
  SuppressSpuriousSingleSetRegEquivAllocnos(
      dst_out, liveness_cfg, base_greg_cfg, mips_cfg, live_at_any_block_start, pseudo_summaries,
      pseudo_modes, float_pseudo_reg_classes, scratch_hard_regs, &parsed_cfg);
  RefineLocalVsGlobalPartition(clean_pre_reconcile_cfg, liveness_cfg, base_greg_cfg, mips_cfg,
                               live_at_any_block_start, pseudo_summaries, pseudo_modes,
                               float_pseudo_reg_classes, scratch_hard_regs, class_exhausted,
                               strict_reload_order, dst_out, &parsed_cfg, require_exact_zero);
  SuppressSpuriousSingleSetRegEquivAllocnos(
      dst_out, liveness_cfg, base_greg_cfg, mips_cfg, live_at_any_block_start, pseudo_summaries,
      pseudo_modes, float_pseudo_reg_classes, scratch_hard_regs, &parsed_cfg);
  RestoreSched1StaleCallsCrossed(liveness_cfg, base_greg_cfg, profile, mips_cfg, pseudo_summaries,
                                 pseudo_modes, float_pseudo_reg_classes, scratch_hard_regs, dst_out,
                                 &parsed_cfg);

  PinSingleMdPseudosOverlappingGprDiMult(liveness_cfg, base_greg_cfg, mips_cfg, all_di_mult_pseudos,
                                         pseudo_summaries, pseudo_modes, float_pseudo_reg_classes,
                                         scratch_hard_regs, dst_out, &parsed_cfg);
  PromoteMinUseScratchBankLocalsForRetryGlobalAlloc(
      liveness_cfg, base_greg_cfg, mips_cfg, pseudo_summaries, pseudo_modes,
      float_pseudo_reg_classes, scratch_hard_regs, class_exhausted, dst_out, &parsed_cfg);

  PreserveReloadHardRegUseOrderAcrossPhases(
      dst_out, liveness_cfg, orig_reg_n_refs, base_greg_cfg, mips_cfg, live_at_any_block_start,
      pseudo_summaries, pseudo_modes, float_pseudo_reg_classes, scratch_hard_regs, class_exhausted,
      strict_reload_order, &parsed_cfg);
  if (final_score_out != nullptr || report_out != nullptr || unavoidable_score_out != nullptr ||
      diag_out != nullptr) {
    const GlobalAllocModel fin_m = BuildGlobalAllocModel(
        *dst_out, liveness_cfg, base_greg_cfg, mips_cfg, pseudo_summaries, pseudo_modes,
        float_pseudo_reg_classes, scratch_hard_regs, &parsed_cfg);
    const std::vector<int> fin_order =
        fin_m.max_allocno > 0 ? SortAllocnoOrder(fin_m) : std::vector<int>{};
    const SimResult fin_sim =
        fin_m.max_allocno > 0 ? SimulateGlobalAlloc(fin_m, fin_order) : SimResult{};
    if (final_score_out != nullptr) {
      *final_score_out = SimScore(fin_sim);
    }
    if (unavoidable_score_out != nullptr) {
      if (cached_clean_unav.has_value()) {
        *unavoidable_score_out = *cached_clean_unav;
      } else {
        const GlobalAllocModel clean_m = BuildGlobalAllocModel(
            clean_pre_reconcile_cfg, liveness_cfg, base_greg_cfg, mips_cfg, pseudo_summaries,
            pseudo_modes, float_pseudo_reg_classes, scratch_hard_regs, &parsed_cfg);
        *unavoidable_score_out = ComputeUnavoidableGlobalMismatches(
            clean_m, /*allow_ref_changes=*/true, /*allow_partition_changes=*/true,
            /*blamed_pseudos_out=*/nullptr, &parsed_cfg);
      }
    }
    ComputeGlobalAllocRunDiagnostics(clean_pre_reconcile_cfg, *dst_out, fin_m, fin_order, diag_out);
    FinalizeGlobalAllocReplayReport(clean_pre_reconcile_cfg, liveness_cfg, base_greg_cfg, mips_cfg,
                                    pseudo_summaries, pseudo_modes, float_pseudo_reg_classes,
                                    scratch_hard_regs, fin_m, fin_sim, &parsed_cfg, dst_out,
                                    report_out);
  }
}

}  // namespace

bool RemapPseudoRegistersInCfg(const absl::btree_map<int, int>& remap, RtlControlFlowGraph* cfg) {
  if (cfg == nullptr || cfg->rpo_blocks.empty() || !HasNonIdentityRemap(remap)) {
    return false;
  }
  std::vector<std::vector<RtlPatternAndNotes>> parsed_blocks;
  std::optional<RtlPatternAndNotes> epilogue_delay_pn;
  if (!ParseBlocksForPseudoRemap(*cfg, &parsed_blocks, &epilogue_delay_pn)) {
    return false;
  }
  ApplyPseudoRegnoRemap(remap, &parsed_blocks, &epilogue_delay_pn, cfg);
  return true;
}

absl::StatusOr<RtlControlFlowGraph> InvertGlobalAlloc(const RtlControlFlowGraph& greg_cfg,
                                                      const CompilationProfile& profile,
                                                      GlobalAllocReplayReport* replay_report,
                                                      bool allow_pseudo_renumbering,
                                                      absl::btree_map<int, int>* pseudo_remap_out) {
  if (replay_report != nullptr) {
    *replay_report = {};
  }
  if (pseudo_remap_out != nullptr) {
    pseudo_remap_out->clear();
  }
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
  std::pair<int, int> score = {0, 0};
  std::pair<int, int> unavoidable_score = {0, 0};
  GlobalAllocReplayReport report;
  GlobalAllocRunDiagnostics diag;
  RunOptimizingGlobalAllocInverseOnce(greg_cfg, profile, mips_cfg, max_seen_regno, &out, &score,
                                      replay_report != nullptr ? &report : nullptr,
                                      &unavoidable_score,
                                      allow_pseudo_renumbering ? &diag : nullptr);
  const bool skip_canon_for_exact_reject =
      (replay_report != nullptr && unavoidable_score.first > 0);
  absl::btree_map<int, int> active_remap;
  if (allow_pseudo_renumbering && !skip_canon_for_exact_reject &&
      diag.has_preferred_order_regno_inversion &&
      (diag.TotalSyntheticEdits() > 0 || score > unavoidable_score)) {
    RtlControlFlowGraph cand_greg = greg_cfg;
    absl::btree_map<int, int> step_remap;
    if (PermuteGlobalAllocnoRegnosToOrder(mips_cfg, diag.preferred_global_regno_order, &cand_greg,
                                          &step_remap)) {
      RtlControlFlowGraph cand_out;
      std::pair<int, int> cand_score = {0, 0};
      GlobalAllocReplayReport cand_report;
      GlobalAllocRunDiagnostics cand_diag;
      RunOptimizingGlobalAllocInverseOnce(cand_greg, profile, mips_cfg, max_seen_regno, &cand_out,
                                          &cand_score,
                                          replay_report != nullptr ? &cand_report : nullptr,
                                          /*unavoidable_score_out=*/nullptr, &cand_diag);
      const auto cand_rank =
          std::make_tuple(cand_score.first, cand_score.second, cand_diag.TotalSyntheticEdits(),
                          cand_diag.synthetic_len_changes, cand_diag.ref_l1_delta);
      const auto cur_rank = std::make_tuple(score.first, score.second, diag.TotalSyntheticEdits(),
                                            diag.synthetic_len_changes, diag.ref_l1_delta);
      if (cand_rank < cur_rank) {
        out = std::move(cand_out);
        score = cand_score;
        report = std::move(cand_report);
        active_remap = std::move(step_remap);
      }
    }
  }
  if ((score.first > 0 || score.second > 0) && score > unavoidable_score &&
      !skip_canon_for_exact_reject) {
    RtlControlFlowGraph canon_greg = greg_cfg;
    absl::btree_map<int, int> canon_remap;
    if (CanonicalizeAllocatedPseudoBirthOrder(mips_cfg, &canon_greg, &canon_remap)) {
      RtlControlFlowGraph cand_out;
      std::pair<int, int> cand_score = {0, 0};
      GlobalAllocReplayReport cand_report;
      RunOptimizingGlobalAllocInverseOnce(canon_greg, profile, mips_cfg, max_seen_regno, &cand_out,
                                          &cand_score,
                                          replay_report != nullptr ? &cand_report : nullptr);
      if (cand_score < score) {
        out = std::move(cand_out);
        report = std::move(cand_report);
        active_remap = std::move(canon_remap);
      }
    }
  }
  if (replay_report != nullptr) {
    *replay_report = std::move(report);
  }
  if (pseudo_remap_out != nullptr) {
    *pseudo_remap_out = std::move(active_remap);
  }
  return out;
}

absl::StatusOr<RtlControlFlowGraph> InvertGlobalAlloc(const RtlControlFlowGraph& greg_cfg) {
  return InvertGlobalAlloc(greg_cfg, {.optimize_level = 2, .c_flags = {"-O2"}});
}

void VerifyGlobalAllocPostReloadReplay(const RtlControlFlowGraph& lreg_cfg,
                                       const RtlControlFlowGraph& post_reload_greg_cfg,
                                       const CompilationProfile& profile,
                                       GlobalAllocReplayReport* replay_report,
                                       const absl::btree_set<int>* checked_pseudos) {
  if (replay_report == nullptr || lreg_cfg.rpo_blocks.empty()) {
    return;
  }
  const ParsedCompilerFlags flags = ParseProfileFlags(profile);
  if (flags.opt_level <= 0) {
    return;
  }
  const MipsTargetConfig mips_cfg = ExtractMipsTargetConfig(flags);
  RtlControlFlowGraph liveness_cfg = lreg_cfg;
  const bool infer_loop_depth = !post_reload_greg_cfg.sideband.basic_block_live_at_start.empty();
  ReconstructRtlLiveness(&liveness_cfg, profile,
                         {.reload_completed = false,
                          .update_reg_notes = true,
                          .preserve_phantom_pseudos = true,
                          .apply_post_sched_and_equiv_live_length = true,
                          .include_call_reg_notes = true,
                          .infer_natural_loop_depth_if_no_notes = infer_loop_depth});
  RestoreDeletedNoConflictRetvalRefCounts(&liveness_cfg, profile);
  InheritCombineStaleRefFloors(post_reload_greg_cfg, &liveness_cfg);
  const MipsCfgRegAllocSummary alloc_summary =
      AnalyzeCfgForMipsRegAlloc(lreg_cfg, liveness_cfg, mips_cfg);
  GlobalAllocModel m = BuildGlobalAllocModel(
      lreg_cfg, liveness_cfg, post_reload_greg_cfg, mips_cfg, alloc_summary.pseudo_summaries,
      alloc_summary.pseudo_modes, alloc_summary.float_pseudo_reg_classes,
      alloc_summary.scratch_hard_regs);
  m.count_unallocated_gpr_needs = true;
  const SimResult sim =
      m.max_allocno > 0 ? SimulateGlobalAlloc(m, SortAllocnoOrder(m)) : SimResult{};
  PopulateGlobalAllocReplayReport(m, sim, alloc_summary.pseudo_summaries, replay_report);
  if (checked_pseudos != nullptr) {
    GlobalAllocReplayReport filtered;
    for (const GlobalAllocMismatchSite& site : replay_report->mismatch_sites) {
      if (!checked_pseudos->contains(site.regno)) {
        continue;
      }
      ++filtered.primary_mismatches;
      filtered.mismatched_blocks.insert(site.blocks_referenced.begin(),
                                        site.blocks_referenced.end());
      filtered.mismatch_sites.push_back(site);
    }
    *replay_report = std::move(filtered);
  }
  replay_report->from_post_reload_replay = (replay_report->primary_mismatches > 0);
}

namespace detail {
bool CanonicalizeAllocatedPseudoBirthOrder(const CompilationProfile& profile,
                                           RtlControlFlowGraph* cfg) {
  const MipsTargetConfig mips_cfg = ExtractMipsTargetConfig(ParseProfileFlags(profile));
  return ::rom_nom_nom::lifter::CanonicalizeAllocatedPseudoBirthOrder(mips_cfg, cfg);
}
}  // namespace detail

}  // namespace rom_nom_nom::lifter
