#include "lifter/stages_0_6_pipeline.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"
#include "absl/strings/str_cat.h"
#include "core/compiler_flags.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "lifter/invert_schedule_block.h"
#include "lifter/local_alloc_model.h"
#include "lifter/mips_idiom_utils.h"
#include "lifter/mips_reg_alloc_common.h"
#include "lifter/pass00_final_and_gas.h"
#include "lifter/pass01_dbr_schedule.h"
#include "lifter/pass02_jump2_cross_jump.h"
#include "lifter/pass03_sched2_post_reload.h"
#include "lifter/pass04_greg_reload.h"
#include "lifter/pass05_lreg_local_alloc.h"
#include "lifter/pass06_sched1_pre_alloc.h"
#include "lifter/pipeline_search.h"
#include "lifter/reconstruct_hard_reg_liveness.h"
#include "lifter/rtl_cfg_utils.h"
#include "lifter/rtl_liveness.h"
#include "lifter/sched_model.h"
#include "lifter/sched_post_reload_bounds.h"
#include "lifter/sched_stage0_attribution.h"

namespace rom_nom_nom::lifter {
namespace {

int StagePassRank(RtlPassKind pass) {
  switch (pass) {
    case RtlPassKind::kRtl:
      return 0;
    case RtlPassKind::kJump:
      return 1;
    case RtlPassKind::kCse:
      return 2;
    case RtlPassKind::kLoop:
      return 3;
    case RtlPassKind::kCse2:
      return 4;
    case RtlPassKind::kFlow:
      return 5;
    case RtlPassKind::kCombine:
      return 6;
    case RtlPassKind::kSched:
      return 7;
    case RtlPassKind::kLreg:
      return 8;
    case RtlPassKind::kGreg:
      return 9;
    case RtlPassKind::kSched2:
      return 10;
    case RtlPassKind::kJump2:
      return 11;
    case RtlPassKind::kDbr:
      return 12;
  }
  return 12;
}

bool IsPreReloadPass(RtlPassKind pass) {
  return StagePassRank(pass) <= StagePassRank(RtlPassKind::kLreg);
}

bool IsEliminableFrameReg(const RtlExpr& e, bool reg30_is_fp,
                          const absl::btree_set<int>* large_frame_regs = nullptr) {
  if (e.op != RtlOp::kReg) return false;
  if (e.RegNo() == 29 || (reg30_is_fp && e.RegNo() == 30) || e.IsArgPointerReg()) return true;
  return large_frame_regs != nullptr && large_frame_regs->contains(e.RegNo());
}

bool IsFrameBaseAddr(const RtlExpr& addr, bool reg30_is_fp,
                     const absl::btree_set<int>* large_frame_regs = nullptr) {
  if (IsEliminableFrameReg(addr, reg30_is_fp, large_frame_regs)) return true;
  return addr.op == RtlOp::kPlus && addr.children.size() == 2 &&
         ((IsEliminableFrameReg(addr.children[0], reg30_is_fp, large_frame_regs) &&
           addr.children[1].op == RtlOp::kConstInt) ||
          (IsEliminableFrameReg(addr.children[1], reg30_is_fp, large_frame_regs) &&
           addr.children[0].op == RtlOp::kConstInt));
}

void AppendAstSkeleton(const RtlExpr& e, const RtlControlFlowGraph* renumber_cfg,
                       bool keep_hard_regs, bool reg30_is_fp,
                       const absl::btree_set<int>* large_frame_regs, std::string* out) {
  if (e.op == RtlOp::kSubreg && e.children.size() == 1 && e.children[0].op == RtlOp::kReg) {
    int r = e.children[0].RegNo();
    if (renumber_cfg != nullptr && r >= kMipsFirstPseudoRegister) {
      if (const auto it = renumber_cfg->sideband.reg_renumber.find(r);
          it != renumber_cfg->sideband.reg_renumber.end() && it->second >= 0) {
        r = it->second + static_cast<int>(e.int_val);
      } else {
        r = -1;
      }
    } else if (r >= 0 && r < kMipsFirstPseudoRegister) {
      r += static_cast<int>(e.int_val);
    }
    const bool keep_literal = keep_hard_regs && r >= 0 && r < kMipsFirstPseudoRegister;
    if (keep_literal) {
      absl::StrAppend(out, "(r:", static_cast<int>(e.mode), ":", r, ")");
    } else {
      absl::StrAppend(out, "(r:", static_cast<int>(e.mode), ":_)");
    }
    return;
  }
  if (e.op == RtlOp::kScratch) {
    absl::StrAppend(out, "(r:", static_cast<int>(e.mode), ":_)");
    return;
  }
  if (e.op == RtlOp::kReg) {
    if (IsEliminableFrameReg(e, reg30_is_fp, large_frame_regs)) {
      absl::StrAppend(out, "(r:", static_cast<int>(e.mode), ":FP)");
      return;
    }
    int r = e.RegNo();
    if (renumber_cfg != nullptr && r >= kMipsFirstPseudoRegister) {
      if (const auto it = renumber_cfg->sideband.reg_renumber.find(r);
          it != renumber_cfg->sideband.reg_renumber.end()) {
        r = it->second;
      } else {
        r = -1;
      }
    }
    const bool keep_literal =
        e.RegNo() == 0 || (keep_hard_regs && r >= 0 && r < kMipsFirstPseudoRegister);
    if (keep_literal) {
      absl::StrAppend(out, "(r:", static_cast<int>(e.mode), ":", r, ")");
    } else {
      absl::StrAppend(out, "(r:", static_cast<int>(e.mode), ":_)");
    }
    return;
  }
  if (e.op == RtlOp::kLoSum && e.children.size() == 2) {
    AppendAstSkeleton(e.children[1], renumber_cfg, keep_hard_regs, reg30_is_fp, large_frame_regs,
                      out);
    return;
  }
  if (e.op == RtlOp::kMem && e.children.size() == 1) {
    const RtlExpr& addr = e.children[0];
    if (IsFrameBaseAddr(addr, reg30_is_fp, large_frame_regs)) {
      // Keep exact `$sp + const_int` offsets on outgoing stack-argument stores
      // distinct from frame spill slots; only wildcard `$argp`/`$fp` or frame
      // loads that may shift across frame-pointer elimination.
      if (keep_hard_regs && addr.op == RtlOp::kPlus && addr.children.size() == 2 &&
          addr.children[0].op == RtlOp::kReg && addr.children[0].RegNo() == 29 &&
          addr.children[1].op == RtlOp::kConstInt) {
        absl::StrAppend(out, "(m:", static_cast<int>(e.mode), ":SP+", addr.children[1].int_val,
                        ")");
        return;
      }
      absl::StrAppend(out, "(m:", static_cast<int>(e.mode), ":STK)");
      return;
    }
    if (e.flags.unchanging && (e.mode == RtlMachineMode::kSf || e.mode == RtlMachineMode::kDf) &&
        (addr.op == RtlOp::kSymbolRef || addr.op == RtlOp::kLoSum)) {
      absl::StrAppend(out, "(cd:", static_cast<int>(e.mode), ")");
      return;
    }
    if (addr.op == RtlOp::kPlus && addr.children.size() == 2 &&
        addr.children[0].op == RtlOp::kReg && addr.children[1].op == RtlOp::kConstInt) {
      // Match large struct/array offsets split across `lui; addu; lw lo16(base)`
      // by comparing low-16-bit displacement (`static_cast<uint16_t>(off)`).
      const uint16_t lo16 = static_cast<uint16_t>(addr.children[1].int_val);
      absl::StrAppend(out, "(m:", static_cast<int>(e.mode), ":O:", lo16, ")");
      return;
    }
  }
  if (e.op == RtlOp::kConstInt) {
    absl::StrAppend(out, "(ci:", e.int_val, ")");
    return;
  }
  if (e.op == RtlOp::kConstDouble) {
    if (keep_hard_regs) {
      absl::StrAppend(out, "(cd:", static_cast<int>(e.mode), ":", e.ToSexprString(), ")");
    } else {
      absl::StrAppend(out, "(cd:", static_cast<int>(e.mode), ")");
    }
    return;
  }
  if (e.op == RtlOp::kSymbolRef || e.op == RtlOp::kLabelRef) {
    absl::StrAppend(out, "(s:", e.SymbolName(), ":", e.int_val, ")");
    return;
  }
  absl::StrAppend(out, "(", static_cast<int>(e.op), ":", static_cast<int>(e.mode));
  for (const RtlExpr& ch : e.children) {
    out->push_back(' ');
    AppendAstSkeleton(ch, renumber_cfg, keep_hard_regs, reg30_is_fp, large_frame_regs, out);
  }
  out->push_back(')');
}

// Rewrites post-reload constant-pool loads `(set dst (mem ...))` carrying a
// `(REG_EQUIV|REG_EQUAL (const_double ...))` note into `(set dst (const_double ...))`,
// and plain pre-reload moves `(set reg spilled_pseudo)` / `(set spilled_pseudo reg)`
// into stack-slot `MEM` moves so `BuildMonotonicInsnProvenance` matches them across
// Stage 4 without misclassifying reloaded spilled operands inside ALU/address insns.
RtlExpr NormalizePatternForSkeleton(const RtlPatternAndNotes& pn,
                                    const absl::btree_set<int>* spilled_pseudos) {
  if (pn.pattern.IsSet() && pn.pattern.children.size() == 2) {
    if (pn.pattern.SetSrc().op == RtlOp::kMem) {
      for (const RtlRegNote& note : pn.reg_notes) {
        if ((note.kind == RtlMachineMode::kRegEquiv || note.kind == RtlMachineMode::kRegEqual) &&
            note.datum.op == RtlOp::kConstDouble && note.datum.mode == pn.pattern.SetSrc().mode) {
          return RtlExpr::MakeSet(pn.pattern.SetDest(), note.datum);
        }
      }
    }
    if (spilled_pseudos != nullptr && pn.pattern.SetSrc().op == RtlOp::kReg &&
        (pn.pattern.SetDest().op == RtlOp::kReg ||
         (pn.pattern.SetDest().op == RtlOp::kSubreg && !pn.pattern.SetDest().children.empty() &&
          pn.pattern.SetDest().children[0].op == RtlOp::kReg))) {
      const bool dst_spilled = pn.pattern.SetDest().op == RtlOp::kReg &&
                               spilled_pseudos->contains(pn.pattern.SetDest().RegNo());
      const bool src_spilled = spilled_pseudos->contains(pn.pattern.SetSrc().RegNo());
      if (dst_spilled != src_spilled) {
        const RtlExpr fp_mem =
            RtlExpr::MakeMem(dst_spilled ? pn.pattern.SetDest().mode : pn.pattern.SetSrc().mode,
                             RtlExpr::MakeReg(RtlMachineMode::kSi, 30));
        return dst_spilled ? RtlExpr::MakeSet(fp_mem, pn.pattern.SetSrc())
                           : RtlExpr::MakeSet(pn.pattern.SetDest(), fp_mem);
      }
    }
  }
  return pn.pattern;
}

void UpdateLargeFrameBaseTrackers(const RtlExpr& pat, bool reg30_is_fp,
                                  absl::btree_set<int>* large_const_regs,
                                  absl::btree_set<int>* large_frame_regs) {
  if (pat.op == RtlOp::kCall ||
      (pat.op == RtlOp::kParallel && !pat.children.empty() && pat.children[0].op == RtlOp::kCall)) {
    large_const_regs->clear();
    large_frame_regs->clear();
    return;
  }
  if (!pat.IsSet() || pat.children.size() != 2 || !pat.SetDest().IsHardReg()) {
    return;
  }
  const int dst = pat.SetDest().RegNo();
  const RtlExpr& src = pat.SetSrc();
  if (src.op == RtlOp::kConstInt && (src.int_val <= -32768 || src.int_val >= 32768)) {
    large_const_regs->insert(dst);
    large_frame_regs->erase(dst);
    return;
  }
  if (src.op == RtlOp::kPlus && src.children.size() == 2 && src.children[0].IsHardReg() &&
      src.children[1].IsHardReg()) {
    const bool lhs_fp = IsEliminableFrameReg(src.children[0], reg30_is_fp);
    const bool rhs_fp = IsEliminableFrameReg(src.children[1], reg30_is_fp);
    const bool lhs_hi = large_const_regs->contains(src.children[0].RegNo());
    const bool rhs_hi = large_const_regs->contains(src.children[1].RegNo());
    if ((lhs_fp && rhs_hi) || (rhs_fp && lhs_hi)) {
      large_frame_regs->insert(dst);
      large_const_regs->erase(dst);
      return;
    }
  }
  large_const_regs->erase(dst);
  large_frame_regs->erase(dst);
}

bool SkeletonRegTokensMatch(std::string_view in_hr, std::string_view out_hr) {
  size_t pi = 0;
  size_t po = 0;
  while (pi < in_hr.size() && po < out_hr.size()) {
    if (in_hr[pi] == out_hr[po]) {
      ++pi;
      ++po;
      continue;
    }
    if (out_hr[po] == '_') {
      while (pi < in_hr.size() && in_hr[pi] != ')') ++pi;
      ++po;
      continue;
    }
    return false;
  }
  return pi == in_hr.size() && po == out_hr.size();
}

// Monotonically maps each instruction in `out_cfg.rpo_blocks[b]` back to its
// originating instruction index in `in_cfg.rpo_blocks[b]` via exact DP LCS
// over register-wildcarded AST skeletons with `reg_renumber` tie-breaking.
std::vector<std::vector<std::optional<size_t>>> BuildMonotonicInsnProvenance(
    const RtlControlFlowGraph& in_cfg, const RtlControlFlowGraph& out_cfg, bool use_reg_renumber) {
  std::vector<std::vector<std::optional<size_t>>> prov(out_cfg.rpo_blocks.size());
  if (in_cfg.rpo_blocks.size() != out_cfg.rpo_blocks.size()) {
    return prov;
  }
  const RtlControlFlowGraph* sb = use_reg_renumber ? &out_cfg : nullptr;
  absl::btree_set<int> spilled_pseudos;
  if (use_reg_renumber) {
    for (const RtlSpillSlotInfo& slot : out_cfg.sideband.spill_slots) {
      if (slot.recovered_pseudo_regno >= kMipsFirstPseudoRegister) {
        spilled_pseudos.insert(slot.recovered_pseudo_regno);
      }
    }
  }
  const absl::btree_set<int>* spilled_ptr = spilled_pseudos.empty() ? nullptr : &spilled_pseudos;
  const bool in_reg30_is_fp = in_cfg.sideband.frame_pointer_needed || IsPreReloadPass(in_cfg.pass);
  const bool out_reg30_is_fp =
      out_cfg.sideband.frame_pointer_needed || IsPreReloadPass(out_cfg.pass);
  for (size_t b = 0; b < out_cfg.rpo_blocks.size(); ++b) {
    const auto& in_insns = in_cfg.rpo_blocks[b].instructions;
    const auto& out_insns = out_cfg.rpo_blocks[b].instructions;
    const size_t ni = in_insns.size();
    const size_t no = out_insns.size();
    prov[b].assign(no, std::nullopt);
    if (no == 0 || ni == 0) continue;

    std::vector<std::string> in_wild(ni), in_hr(ni);
    std::vector<std::string> out_wild(no), out_hr(no);
    absl::btree_set<int> large_const_regs;
    absl::btree_set<int> large_frame_regs;
    for (size_t i = 0; i < ni; ++i) {
      if (auto p = ParsePatternAndNotes(in_insns[i]); p.ok()) {
        const RtlExpr norm_pat = NormalizePatternForSkeleton(*p, /*spilled_pseudos=*/nullptr);
        AppendAstSkeleton(norm_pat, nullptr, /*keep_hard_regs=*/false, in_reg30_is_fp,
                          &large_frame_regs, &in_wild[i]);
        AppendAstSkeleton(norm_pat, nullptr, /*keep_hard_regs=*/true, in_reg30_is_fp,
                          &large_frame_regs, &in_hr[i]);
        UpdateLargeFrameBaseTrackers(p->pattern, in_reg30_is_fp, &large_const_regs,
                                     &large_frame_regs);
      } else {
        in_wild[i] = in_insns[i];
        in_hr[i] = in_insns[i];
      }
    }
    for (size_t o = 0; o < no; ++o) {
      if (auto p = ParsePatternAndNotes(out_insns[o]); p.ok()) {
        const RtlExpr norm_pat = NormalizePatternForSkeleton(*p, spilled_ptr);
        AppendAstSkeleton(norm_pat, sb, /*keep_hard_regs=*/false, out_reg30_is_fp,
                          /*large_frame_regs=*/nullptr, &out_wild[o]);
        AppendAstSkeleton(norm_pat, sb, /*keep_hard_regs=*/true, out_reg30_is_fp,
                          /*large_frame_regs=*/nullptr, &out_hr[o]);
      } else {
        out_wild[o] = out_insns[o];
        out_hr[o] = out_insns[o];
      }
    }

    if (ni == no) {
      bool all_match = true;
      for (size_t k = 0; k < no; ++k) {
        if (in_wild[k] != out_wild[k]) {
          all_match = false;
          break;
        }
      }
      if (all_match) {
        for (size_t k = 0; k < no; ++k) prov[b][k] = k;
        continue;
      }
    }

    // Bounded DP LCS maximizing `(matched_count * 1000 + exact_hard_reg_bonus)`.
    if (no > 512 || ni > 512) {
      size_t j = 0;
      for (size_t o = 0; o < no; ++o) {
        for (size_t k = j; k < ni; ++k) {
          if (in_wild[k] == out_wild[o]) {
            prov[b][o] = k;
            j = k + 1;
            break;
          }
        }
      }
      continue;
    }
    const size_t cols = ni + 1;
    std::vector<int> dp((no + 1) * cols, 0);
    for (size_t o = no; o > 0; --o) {
      for (size_t i = ni; i > 0; --i) {
        int best = std::max(dp[o * cols + (i - 1)], dp[(o - 1) * cols + i]);
        if (out_wild[o - 1] == in_wild[i - 1]) {
          const int bonus = SkeletonRegTokensMatch(in_hr[i - 1], out_hr[o - 1]) ? 10 : 0;
          best = std::max(best, dp[o * cols + i] + 1000 + bonus);
        }
        dp[(o - 1) * cols + (i - 1)] = best;
      }
    }
    size_t o = 0;
    size_t i = 0;
    while (o < no && i < ni) {
      if (out_wild[o] == in_wild[i]) {
        const int bonus = SkeletonRegTokensMatch(in_hr[i], out_hr[o]) ? 10 : 0;
        if (dp[o * cols + i] == dp[(o + 1) * cols + (i + 1)] + 1000 + bonus) {
          prov[b][o] = i;
          ++o;
          ++i;
          continue;
        }
      }
      if (dp[(o + 1) * cols + i] >= dp[o * cols + (i + 1)]) {
        ++o;
      } else {
        ++i;
      }
    }
  }
  return prov;
}

// Maps each instruction in `replayed_blk` back to its unique originating index
// in `in_blk` (preferring exact string match, then stripped pattern S-expr).
std::vector<size_t> BuildReplayedInsnOrderPermutation(const RtlBasicBlock& in_blk,
                                                      const RtlBasicBlock& replayed_blk) {
  const auto& in_insns = in_blk.instructions;
  const auto& rep_insns = replayed_blk.instructions;
  absl::btree_map<std::string, std::vector<size_t>> exact_buckets;
  absl::btree_map<std::string, std::vector<size_t>> pat_buckets;
  for (size_t i = 0; i < in_insns.size(); ++i) {
    exact_buckets[in_insns[i]].push_back(i);
    auto p = ParsePatternAndNotes(in_insns[i]);
    const std::string pat = p.ok() ? p->pattern.ToSexprString() : in_insns[i];
    pat_buckets[pat].push_back(i);
  }
  std::vector<bool> used(in_insns.size(), false);
  absl::btree_map<std::string, size_t> exact_cur;
  absl::btree_map<std::string, size_t> pat_cur;
  std::vector<size_t> perm;
  perm.reserve(rep_insns.size());
  for (const std::string& rep : rep_insns) {
    std::optional<size_t> matched;
    if (const auto it = exact_buckets.find(rep); it != exact_buckets.end()) {
      size_t& cur = exact_cur[rep];
      while (cur < it->second.size() && used[it->second[cur]]) ++cur;
      if (cur < it->second.size()) matched = it->second[cur++];
    }
    if (!matched.has_value()) {
      auto p = ParsePatternAndNotes(rep);
      const std::string pat = p.ok() ? p->pattern.ToSexprString() : rep;
      if (const auto it = pat_buckets.find(pat); it != pat_buckets.end()) {
        size_t& cur = pat_cur[pat];
        while (cur < it->second.size() && used[it->second[cur]]) ++cur;
        if (cur < it->second.size()) matched = it->second[cur++];
      }
    }
    if (matched.has_value()) {
      used[*matched] = true;
      perm.push_back(*matched);
    }
  }
  return perm;
}

size_t CountOrderMustPrecedeViolations(const std::vector<size_t>& perm,
                                       const std::vector<std::pair<size_t, size_t>>& must_precede) {
  if (must_precede.empty() || perm.empty()) return 0;
  absl::btree_map<size_t, size_t> pos;
  for (size_t i = 0; i < perm.size(); ++i) {
    pos[perm[i]] = i;
  }
  size_t viol = 0;
  for (const auto& [u, v] : must_precede) {
    const auto iu = pos.find(u);
    const auto iv = pos.find(v);
    if (iu != pos.end() && iv != pos.end() && iu->second > iv->second) {
      ++viol;
    }
  }
  return viol;
}

bool IsStrictlyIncreasingOrder(const std::vector<size_t>& perm) {
  for (size_t i = 1; i < perm.size(); ++i) {
    if (perm[i - 1] >= perm[i]) return false;
  }
  return true;
}

// Computes ranked achievable `Phase::kSched1` instruction permutations for
// `in_cfg.rpo_blocks[block_idx]` via `sched_model::detail::CollectSched1GuidanceOrders`,
// prioritizing the 1-step forward-replayed `replayed_cfg` order when it satisfies
// `must_precede` (or beats all conflict-driven orders) and keeping it as fallback otherwise.
std::vector<std::vector<size_t>> BuildSched1GuidancePermutations(
    const RtlControlFlowGraph& in_cfg, const RtlControlFlowGraph& replayed_cfg, size_t block_idx,
    const CompilationProfile& profile, const StageGuidance& guidance) {
  std::vector<std::vector<size_t>> order_perms;
  if (guidance.skip_order_guidance_blocks.contains(block_idx)) {
    return order_perms;
  }
  const RtlBasicBlock& in_blk = in_cfg.rpo_blocks[block_idx];
  const auto mit = guidance.input_insn_must_precede.find(block_idx);
  const std::vector<std::pair<size_t, size_t>>* orig_must_precede =
      (mit != guidance.input_insn_must_precede.end() && !mit->second.empty()) ? &mit->second
                                                                              : nullptr;
  const sched_model::ParsedSchedRegion reg =
      sched_model::ParseBlockForSchedModel(in_blk, block_idx, sched_model::Phase::kSched1);
  if (reg.valid && reg.sched_block.size() > 1 && !reg.has_mid_block_loop_barrier) {
    const sched_model::MachineModel mm = sched_model::MachineModel::FromProfile(profile);
    const sched_model::RegFacts facts =
        sched_model::RegFacts::FromCfg(in_cfg, profile, sched_model::Phase::kSched1);
    absl::btree_set<int> live_at_end;
    for (int succ : in_blk.successors) {
      if (const auto it = in_cfg.sideband.basic_block_live_at_start.find(succ);
          it != in_cfg.sideband.basic_block_live_at_start.end()) {
        live_at_end.insert(it->second.begin(), it->second.end());
      }
    }
    std::vector<std::pair<int, int>> must_precede;
    if (orig_must_precede != nullptr) {
      absl::btree_map<size_t, int> orig_to_sched;
      for (size_t s = 0; s < reg.sched_orig_indices.size(); ++s) {
        orig_to_sched[reg.sched_orig_indices[s]] = static_cast<int>(s);
      }
      must_precede.reserve(orig_must_precede->size());
      for (const auto& [orig_u, orig_v] : *orig_must_precede) {
        const auto iu = orig_to_sched.find(orig_u);
        const auto iv = orig_to_sched.find(orig_v);
        if (iu != orig_to_sched.end() && iv != orig_to_sched.end() && iu->second != iv->second) {
          must_precede.emplace_back(iu->second, iv->second);
        }
      }
    }
    const std::vector<std::vector<int>> orders = sched_model::detail::CollectSched1GuidanceOrders(
        reg.sched_block, facts, mm, live_at_end, /*max_orders=*/16, must_precede);
    order_perms.reserve(orders.size());
    for (const std::vector<int>& ord : orders) {
      if (ord.size() != reg.sched_block.size()) continue;
      std::vector<size_t> perm;
      perm.reserve(ord.size());
      for (int idx : ord) {
        perm.push_back(reg.sched_orig_indices[static_cast<size_t>(idx)]);
      }
      order_perms.push_back(std::move(perm));
    }
  }
  std::vector<size_t> rep_perm =
      BuildReplayedInsnOrderPermutation(in_blk, replayed_cfg.rpo_blocks[block_idx]);
  bool promote_rep = false;
  if (!rep_perm.empty() && !IsStrictlyIncreasingOrder(rep_perm)) {
    const size_t rep_viol = orig_must_precede != nullptr
                                ? CountOrderMustPrecedeViolations(rep_perm, *orig_must_precede)
                                : 0;
    const size_t top_viol =
        (!order_perms.empty() && orig_must_precede != nullptr)
            ? CountOrderMustPrecedeViolations(order_perms.front(), *orig_must_precede)
            : 0;
    promote_rep = (rep_viol == 0 || order_perms.empty() || rep_viol < top_viol);
  }
  std::vector<std::vector<size_t>> perms;
  absl::btree_set<std::vector<size_t>> seen;
  if (promote_rep && seen.insert(rep_perm).second) {
    perms.push_back(rep_perm);
  }
  for (std::vector<size_t>& perm : order_perms) {
    if (seen.insert(perm).second) {
      perms.push_back(std::move(perm));
    }
  }
  if (!promote_rep && !rep_perm.empty() && seen.insert(rep_perm).second) {
    perms.push_back(std::move(rep_perm));
  }
  return perms;
}

// Checks `local-alloc.c:block_alloc` forward replay on every block of `.lreg`
// input `lreg_cfg` against its `sideband.reg_renumber`; returns `(block, mis)`
// for the first block with mismatched local pseudo allocations, or `nullopt`.
std::optional<std::pair<size_t, int>> FindFirstLocalAllocReplayMismatchBlock(
    const RtlControlFlowGraph& lreg_cfg, const CompilationProfile& profile) {
  if (lreg_cfg.sideband.reg_renumber.empty()) {
    return std::nullopt;
  }
  RtlControlFlowGraph probe = lreg_cfg;
  RtlControlFlowGraph liveness_cfg = lreg_cfg;
  liveness_cfg.sideband.reg_renumber.clear();
  ReconstructRtlLiveness(&liveness_cfg, profile,
                         {.reload_completed = false,
                          .update_reg_notes = true,
                          .preserve_phantom_pseudos = true,
                          .include_call_reg_notes = true});
  const MipsTargetConfig mips_cfg = ExtractMipsTargetConfig(ParseProfileFlags(profile));
  const MipsCfgRegAllocSummary summary = AnalyzeCfgForMipsRegAlloc(probe, liveness_cfg, mips_cfg);
  for (size_t b = 0; b < probe.rpo_blocks.size(); ++b) {
    std::optional<LocalBlockAllocModel> model = BuildSingleBlockLocalAllocModel(
        b, &probe, liveness_cfg, mips_cfg, summary.live_at_any_block_start,
        summary.pseudo_summaries, summary.pseudo_modes, summary.float_pseudo_reg_classes,
        /*bump_caller_saves_refs=*/false, /*include_scratch_only_blocks=*/true);
    if (!model.has_value()) {
      continue;
    }
    absl::btree_map<std::pair<size_t, size_t>, int> sim_scratch_hr;
    int mis = SimulateLocalBlockAlloc(*model, /*custom_pass2_order=*/nullptr,
                                      /*sim_hr_out=*/nullptr, &sim_scratch_hr);
    for (const auto& [loc, got_hr] : sim_scratch_hr) {
      const auto [insn_idx, child_idx] = loc;
      if (insn_idx >= probe.rpo_blocks[b].instructions.size()) continue;
      auto pn = ParsePatternAndNotes(probe.rpo_blocks[b].instructions[insn_idx]);
      if (!pn.ok() || pn->pattern.op != RtlOp::kParallel ||
          child_idx >= pn->pattern.children.size()) {
        continue;
      }
      const RtlExpr& clob = pn->pattern.children[child_idx];
      if (clob.op == RtlOp::kClobber && clob.children.size() == 1 && clob.children[0].IsHardReg()) {
        const int exp_hr = clob.children[0].RegNo();
        if (exp_hr >= 0 && exp_hr < 64 && got_hr != exp_hr) {
          ++mis;
        }
      }
    }
    if (mis > 0) {
      return std::make_pair(b, mis);
    }
  }
  return std::nullopt;
}

uint64_t FingerprintStage6Input(const RtlControlFlowGraph& cfg, const CompilationProfile& profile,
                                bool sched1_enabled, bool verify_sched_replay,
                                const StageGuidance& guidance) {
  uint64_t h = FingerprintRtlCfg(
      cfg, profile,
      static_cast<uint64_t>(sched1_enabled) | (static_cast<uint64_t>(verify_sched_replay) << 1));
  auto mix = [&](uint64_t v) {
    h ^= v;
    h *= 1099511628211ULL;
  };
  for (const auto& [b, edges] : guidance.input_insn_must_precede) {
    mix(static_cast<uint64_t>(b));
    mix(edges.size());
    for (const auto& [u, v] : edges) {
      mix(static_cast<uint64_t>(u));
      mix(static_cast<uint64_t>(v));
    }
  }
  for (size_t sb : guidance.skip_order_guidance_blocks) {
    mix(static_cast<uint64_t>(sb));
  }
  return h;
}

StageStepOutput EvaluateStage6Sched1Cached(const RtlControlFlowGraph& in,
                                           const CompilationProfile& profile, bool sched1_enabled,
                                           bool verify_sched_replay,
                                           const StageGuidance& guidance) {
  struct Stage6MemoEntry {
    bool valid = false;
    uint64_t fingerprint = 0;
    bool sched1_enabled = false;
    bool verify_sched_replay = false;
    CompilationProfile profile;
    RtlControlFlowGraph in_cfg;
    absl::btree_map<size_t, std::vector<std::pair<size_t, size_t>>> must_precede;
    absl::btree_set<size_t> skip_guidance;
    StageStepOutput out_step;
  };
  constexpr size_t kStage6MemoRingSize = 256;
  struct Stage6MemoRing {
    std::array<Stage6MemoEntry, kStage6MemoRingSize> slots;
    size_t next_slot = 0;
  };
  thread_local Stage6MemoRing cache_ring;
  const uint64_t fp =
      FingerprintStage6Input(in, profile, sched1_enabled, verify_sched_replay, guidance);
  for (size_t s = 0; s < kStage6MemoRingSize; ++s) {
    const Stage6MemoEntry& entry = cache_ring.slots[s];
    if (entry.valid && entry.fingerprint == fp && entry.sched1_enabled == sched1_enabled &&
        entry.verify_sched_replay == verify_sched_replay && entry.profile == profile &&
        entry.must_precede == guidance.input_insn_must_precede &&
        entry.skip_guidance == guidance.skip_order_guidance_blocks &&
        RtlCfgsStructurallyEqual(entry.in_cfg, in)) {
      return entry.out_step;
    }
  }

  StageStepOutput step;
  RtlControlFlowGraph y = sched1_enabled ? InvertPass06Sched1PreAlloc(in, profile) : in;
  if (y.rpo_blocks.empty()) {
    step.ok = false;
    step.conflict.failing_stage = PipelineStage::kStage6Sched1PreAlloc;
    step.conflict.is_global_conflict = true;
    step.conflict.reason = "Pass06 (kCombine) failed";
  } else if (sched1_enabled && verify_sched_replay) {
    const RtlControlFlowGraph replayed =
        sched_model::RunScheduleInsns(y, profile, sched_model::Phase::kSched1);
    const absl::btree_set<size_t> mismatched = sched_model::CollectSchedReplayMismatchedBlocks(
        replayed, in, /*check_reg_dead_on_non_jump=*/true);
    if (!mismatched.empty()) {
      step.ok = false;
      step.conflict.failing_stage = PipelineStage::kStage6Sched1PreAlloc;
      // Minimal 1-block witness keeps disjoint blocks uncoupled in CBJ
      // `conf_keys` so `K` independent failing blocks solve in `O(K)`.
      const size_t first_bad = *mismatched.begin();
      step.conflict.blamed_blocks = {first_bad};
      if (first_bad < in.rpo_blocks.size() && first_bad < replayed.rpo_blocks.size()) {
        std::vector<std::vector<size_t>> perms =
            BuildSched1GuidancePermutations(in, replayed, first_bad, profile, guidance);
        if (!perms.empty()) {
          step.conflict.preferred_block_insn_orders[first_bad] = std::move(perms);
        }
      }
      step.conflict.reason =
          absl::StrCat("Pass06 (kSched1) forward replay mismatch (block ", first_bad, ", ",
                       mismatched.size(), " total mismatched blocks)");
    } else {
      y.pass = RtlPassKind::kCombine;
      step.ok = true;
      step.cfg = std::move(y);
    }
  } else {
    y.pass = RtlPassKind::kCombine;
    step.ok = true;
    step.cfg = std::move(y);
  }

  Stage6MemoEntry& slot = cache_ring.slots[cache_ring.next_slot];
  cache_ring.next_slot = (cache_ring.next_slot + 1) % kStage6MemoRingSize;
  slot.valid = true;
  slot.fingerprint = fp;
  slot.sched1_enabled = sched1_enabled;
  slot.verify_sched_replay = verify_sched_replay;
  slot.profile = profile;
  slot.in_cfg = in;
  slot.must_precede = guidance.input_insn_must_precede;
  slot.skip_guidance = guidance.skip_order_guidance_blocks;
  slot.out_step = step;
  return step;
}

uint64_t FingerprintStage2Input(const RtlControlFlowGraph& cfg, const CompilationProfile& profile,
                                const StageAssignments& assignments, bool opt_enabled,
                                bool sched1_enabled, bool sched2_enabled,
                                bool emit_stage2_attr_choices,
                                bool emit_stage3_and_birthing_choices) {
  const uint64_t flags_salt = static_cast<uint64_t>(opt_enabled) |
                              (static_cast<uint64_t>(sched1_enabled) << 1) |
                              (static_cast<uint64_t>(sched2_enabled) << 2) |
                              (static_cast<uint64_t>(emit_stage2_attr_choices) << 3) |
                              (static_cast<uint64_t>(emit_stage3_and_birthing_choices) << 4);
  uint64_t h = FingerprintRtlCfg(cfg, profile, flags_salt);
  auto mix = [&](uint64_t v) {
    h ^= v;
    h *= 1099511628211ULL;
  };
  for (const auto& [cid, alt] : assignments) {
    mix(cid);
    mix(static_cast<uint64_t>(alt));
  }
  return h;
}

StageStepOutput EvaluateStage2Jump2Cached(const RtlControlFlowGraph& in,
                                          const CompilationProfile& profile,
                                          const StageAssignments& assignments, bool opt_enabled,
                                          bool sched1_enabled, bool sched2_enabled,
                                          bool emit_stage2_attr_choices,
                                          bool emit_stage3_and_birthing_choices) {
  struct Stage2MemoEntry {
    bool valid = false;
    uint64_t fingerprint = 0;
    bool opt_enabled = false;
    bool sched1_enabled = false;
    bool sched2_enabled = false;
    bool emit_stage2_attr_choices = false;
    bool emit_stage3_and_birthing_choices = false;
    CompilationProfile profile;
    StageAssignments assignments;
    RtlControlFlowGraph in_cfg;
    StageStepOutput out_step;
  };
  constexpr size_t kStage2MemoRingSize = 256;
  struct Stage2MemoRing {
    std::array<Stage2MemoEntry, kStage2MemoRingSize> slots;
    size_t next_slot = 0;
  };
  thread_local Stage2MemoRing cache_ring;
  const uint64_t fp =
      FingerprintStage2Input(in, profile, assignments, opt_enabled, sched1_enabled, sched2_enabled,
                             emit_stage2_attr_choices, emit_stage3_and_birthing_choices);
  for (size_t s = 0; s < kStage2MemoRingSize; ++s) {
    const Stage2MemoEntry& entry = cache_ring.slots[s];
    if (entry.valid && entry.fingerprint == fp && entry.opt_enabled == opt_enabled &&
        entry.sched1_enabled == sched1_enabled && entry.sched2_enabled == sched2_enabled &&
        entry.emit_stage2_attr_choices == emit_stage2_attr_choices &&
        entry.emit_stage3_and_birthing_choices == emit_stage3_and_birthing_choices &&
        entry.assignments == assignments && entry.profile == profile &&
        RtlCfgsStructurallyEqual(entry.in_cfg, in)) {
      return entry.out_step;
    }
  }

  StageStepOutput step;
  BlockProvenance prov;
  RtlControlFlowGraph y = opt_enabled ? InvertPass02Jump2CrossJump(in, profile, &prov) : in;
  if (y.rpo_blocks.empty()) {
    step.ok = false;
    step.conflict.failing_stage = PipelineStage::kStage2Jump2CrossJump;
    step.conflict.is_global_conflict = true;
    step.conflict.reason = "Pass02 (kSched2) failed";
  } else {
    y.pass = RtlPassKind::kSched2;
    if (sched1_enabled && sched2_enabled) {
      bool gp64 = false;
      bool fp64 = false;
      DetectMipsRegisterWidthFlags(y, &profile, &gp64, &fp64);
      auto on_alias_update = [gp64, fp64, &profile](RtlControlFlowGraph* target) {
        if (!gp64) {
          RealignNoConflictClobbersForSched2(target, gp64, fp64, &profile);
        }
        SynthesizePostReloadMemRegEquivNotes(target, profile);
      };
      sched_model::ApplyStage2Sched2AttributionChoices(
          &y, profile, assignments, on_alias_update,
          emit_stage2_attr_choices ? &step.choice_points : nullptr);
      CanonicalizeCfgLivenessNoteOrder(&y, profile, /*sched_note_order=*/true,
                                       /*reload_completed=*/true);
    }
    if (sched1_enabled) {
      sched_model::ApplyStage2BirthingSplitChoices(
          &y, profile, assignments,
          emit_stage3_and_birthing_choices ? &step.choice_points : nullptr);
    }
    step.ok = true;
    step.cfg = std::move(y);
    step.output_block_to_input_blocks = std::move(prov);
  }

  Stage2MemoEntry& slot = cache_ring.slots[cache_ring.next_slot];
  cache_ring.next_slot = (cache_ring.next_slot + 1) % kStage2MemoRingSize;
  slot.valid = true;
  slot.fingerprint = fp;
  slot.opt_enabled = opt_enabled;
  slot.sched1_enabled = sched1_enabled;
  slot.sched2_enabled = sched2_enabled;
  slot.emit_stage2_attr_choices = emit_stage2_attr_choices;
  slot.emit_stage3_and_birthing_choices = emit_stage3_and_birthing_choices;
  slot.profile = profile;
  slot.assignments = assignments;
  slot.in_cfg = in;
  slot.out_step = step;
  return step;
}

StageStepOutput MakeStage3Failure(std::string reason) {
  StageStepOutput step;
  step.ok = false;
  step.conflict.failing_stage = PipelineStage::kStage3Sched2PostReload;
  step.conflict.is_global_conflict = true;
  step.conflict.reason = std::move(reason);
  return step;
}

struct Stage3StepMemoEntry {
  bool valid = false;
  CompilationProfile profile;
  bool verify = false;
  bool emit = false;
  bool has_synth_guidance = false;
  StageAssignments assignments;
  absl::btree_map<size_t, std::vector<size_t>> synth_guidance_orders;
  absl::btree_set<size_t> suppress_choice_blocks;
  RtlControlFlowGraph sched2_in;
  RtlControlFlowGraph after_unsched;
  StageStepOutput out;
};

bool GuidanceHasSynthRetvalTokens(const StageGuidance& guidance) {
  for (const auto& [_, order] : guidance.preferred_input_insn_order) {
    for (size_t tok : order) {
      if (IsStage3SynthRetvalToken(tok)) return true;
    }
  }
  return false;
}

uint64_t FingerprintStage3OuterInput(const RtlControlFlowGraph& cfg,
                                     const CompilationProfile& profile,
                                     const StageAssignments& assignments, bool verify_sched_replay,
                                     bool emit_stage3_choices, const StageGuidance& guidance) {
  uint64_t h = FingerprintRtlCfg(cfg, profile,
                                 static_cast<uint64_t>(verify_sched_replay) |
                                     (static_cast<uint64_t>(emit_stage3_choices) << 1));
  auto mix = [&](uint64_t v) {
    h ^= v;
    h *= 1099511628211ULL;
  };
  for (const auto& [cid, alt] : assignments) {
    mix(cid);
    mix(static_cast<uint64_t>(alt));
  }
  for (const auto& [b, order] : guidance.preferred_input_insn_order) {
    mix(static_cast<uint64_t>(b));
    mix(order.size());
    for (size_t idx : order) mix(static_cast<uint64_t>(idx));
  }
  for (size_t sb : guidance.suppress_choice_blocks) {
    mix(static_cast<uint64_t>(sb));
  }
  return h;
}

struct Stage3OuterMemoEntry {
  bool valid = false;
  uint64_t fingerprint = 0;
  CompilationProfile profile;
  bool verify = false;
  bool emit = false;
  StageAssignments assignments;
  absl::btree_map<size_t, std::vector<size_t>> preferred_orders;
  absl::btree_set<size_t> suppress_choice_blocks;
  RtlControlFlowGraph sched2_in;
  StageStepOutput out;
};

struct Stage3OuterMemoRing {
  static constexpr size_t kOuterRingSize = 512;
  std::array<Stage3OuterMemoEntry, kOuterRingSize> slots;
  size_t next_slot = 0;
};

struct Stage3PostSchedMemo {
  static constexpr size_t kStepRingSize = 64;
  bool has_live = false;
  CompilationProfile live_profile;
  RtlControlFlowGraph live_input;
  RtlControlFlowGraph live_cfg;

  Stage3StepMemoEntry step_ring[kStepRingSize];
  size_t next_slot = 0;
};

StageStepOutput EvaluateStage4GregCached(const RtlControlFlowGraph& in,
                                         const CompilationProfile& profile, bool opt_enabled,
                                         bool verify_alloc_replay, bool track_insn_provenance) {
  struct Stage4MemoEntry {
    bool valid = false;
    uint64_t fingerprint = 0;
    bool opt_enabled = false;
    bool verify_alloc_replay = false;
    bool track_insn_provenance = false;
    CompilationProfile profile;
    RtlControlFlowGraph in_cfg;
    StageStepOutput out_step;
  };
  constexpr size_t kStage4MemoRingSize = 512;
  struct Stage4MemoRing {
    std::array<Stage4MemoEntry, kStage4MemoRingSize> slots;
    size_t next_slot = 0;
  };
  thread_local Stage4MemoRing cache_ring;
  static const StageAssignments empty_assign;
  const uint64_t fp =
      FingerprintStage2Input(in, profile, empty_assign, opt_enabled, verify_alloc_replay,
                             track_insn_provenance, /*emit_stage2_attr_choices=*/false,
                             /*emit_stage3_and_birthing_choices=*/false);
  for (size_t s = 0; s < kStage4MemoRingSize; ++s) {
    const Stage4MemoEntry& entry = cache_ring.slots[s];
    if (entry.valid && entry.fingerprint == fp && entry.opt_enabled == opt_enabled &&
        entry.verify_alloc_replay == verify_alloc_replay &&
        entry.track_insn_provenance == track_insn_provenance && entry.profile == profile &&
        RtlCfgsStructurallyEqual(entry.in_cfg, in)) {
      return entry.out_step;
    }
  }

  StageStepOutput step;
  GlobalAllocReplayReport global_report;
  RtlControlFlowGraph y = InvertPass04GregReload(
      in, profile, (opt_enabled && verify_alloc_replay) ? &global_report : nullptr);
  if (y.rpo_blocks.empty()) {
    step.ok = false;
    step.conflict.failing_stage = PipelineStage::kStage4GregReload;
    step.conflict.is_global_conflict = true;
    step.conflict.reason = "Pass04 (kLreg) failed";
  } else if (opt_enabled && verify_alloc_replay && global_report.primary_mismatches > 0) {
    step.ok = false;
    step.conflict.failing_stage = PipelineStage::kStage4GregReload;
    if (!global_report.mismatched_blocks.empty()) {
      step.conflict.blamed_blocks = std::move(global_report.mismatched_blocks);
    } else {
      step.conflict.is_global_conflict = true;
    }
    step.conflict.reason = absl::StrCat("Pass04 (kGreg) global_alloc replay mismatch (",
                                        global_report.primary_mismatches, " mismatched pseudos)");
  } else {
    y.pass = RtlPassKind::kLreg;
    if (track_insn_provenance) {
      step.output_insn_to_input_insn =
          BuildMonotonicInsnProvenance(in, y, /*use_reg_renumber=*/true);
    }
    step.ok = true;
    step.cfg = std::move(y);
  }

  Stage4MemoEntry& slot = cache_ring.slots[cache_ring.next_slot];
  cache_ring.next_slot = (cache_ring.next_slot + 1) % kStage4MemoRingSize;
  slot.valid = true;
  slot.fingerprint = fp;
  slot.opt_enabled = opt_enabled;
  slot.verify_alloc_replay = verify_alloc_replay;
  slot.track_insn_provenance = track_insn_provenance;
  slot.profile = profile;
  slot.in_cfg = in;
  slot.out_step = step;
  return step;
}

StageStepOutput EvaluateStage5LregCached(const RtlControlFlowGraph& in,
                                         const CompilationProfile& profile, bool opt_enabled,
                                         bool verify_alloc_replay, bool track_insn_provenance) {
  struct Stage5MemoEntry {
    bool valid = false;
    uint64_t fingerprint = 0;
    bool opt_enabled = false;
    bool verify_alloc_replay = false;
    bool track_insn_provenance = false;
    CompilationProfile profile;
    RtlControlFlowGraph in_cfg;
    StageStepOutput out_step;
  };
  constexpr size_t kStage5MemoRingSize = 256;
  struct Stage5MemoRing {
    std::array<Stage5MemoEntry, kStage5MemoRingSize> slots;
    size_t next_slot = 0;
  };
  thread_local Stage5MemoRing cache_ring;
  static const StageAssignments empty_assign;
  const uint64_t fp =
      FingerprintStage2Input(in, profile, empty_assign, opt_enabled, verify_alloc_replay,
                             track_insn_provenance, /*emit_stage2_attr_choices=*/false,
                             /*emit_stage3_and_birthing_choices=*/false);
  for (size_t s = 0; s < kStage5MemoRingSize; ++s) {
    const Stage5MemoEntry& entry = cache_ring.slots[s];
    if (entry.valid && entry.fingerprint == fp && entry.opt_enabled == opt_enabled &&
        entry.verify_alloc_replay == verify_alloc_replay &&
        entry.track_insn_provenance == track_insn_provenance && entry.profile == profile &&
        RtlCfgsStructurallyEqual(entry.in_cfg, in)) {
      return entry.out_step;
    }
  }

  StageStepOutput step;
  RtlControlFlowGraph y = opt_enabled ? InvertPass05LregLocalAlloc(in, profile) : in;
  if (y.rpo_blocks.empty()) {
    step.ok = false;
    step.conflict.failing_stage = PipelineStage::kStage5LregLocalAlloc;
    step.conflict.is_global_conflict = true;
    step.conflict.reason = "Pass05 (kSched) failed";
  } else if (opt_enabled && verify_alloc_replay) {
    if (const auto bad = FindFirstLocalAllocReplayMismatchBlock(in, profile); bad.has_value()) {
      step.ok = false;
      step.conflict.failing_stage = PipelineStage::kStage5LregLocalAlloc;
      step.conflict.blamed_blocks = {bad->first};
      step.conflict.reason = absl::StrCat("Pass05 (kLreg) block_alloc replay mismatch (block ",
                                          bad->first, ", ", bad->second, " mismatched pseudos)");
    } else {
      y.pass = RtlPassKind::kSched;
      if (track_insn_provenance) {
        step.output_insn_to_input_insn =
            BuildMonotonicInsnProvenance(in, y, /*use_reg_renumber=*/false);
      }
      step.ok = true;
      step.cfg = std::move(y);
    }
  } else {
    y.pass = RtlPassKind::kSched;
    if (track_insn_provenance) {
      step.output_insn_to_input_insn =
          BuildMonotonicInsnProvenance(in, y, /*use_reg_renumber=*/false);
    }
    step.ok = true;
    step.cfg = std::move(y);
  }

  Stage5MemoEntry& slot = cache_ring.slots[cache_ring.next_slot];
  cache_ring.next_slot = (cache_ring.next_slot + 1) % kStage5MemoRingSize;
  slot.valid = true;
  slot.fingerprint = fp;
  slot.opt_enabled = opt_enabled;
  slot.verify_alloc_replay = verify_alloc_replay;
  slot.track_insn_provenance = track_insn_provenance;
  slot.profile = profile;
  slot.in_cfg = in;
  slot.out_step = step;
  return step;
}

}  // namespace

StageStepOutput EvaluateStages0To6Stage3Step(const RtlControlFlowGraph& sched2_cfg_x,
                                             const CompilationProfile& profile,
                                             const StageAssignments& assignments,
                                             bool verify_sched_replay, bool emit_stage3_choices,
                                             const StageGuidance& guidance) {
  if (sched2_cfg_x.rpo_blocks.empty()) {
    return MakeStage3Failure("Pass03 (kGreg) received empty CFG");
  }
  thread_local Stage3OuterMemoRing outer_ring;
  const uint64_t outer_fp = FingerprintStage3OuterInput(
      sched2_cfg_x, profile, assignments, verify_sched_replay, emit_stage3_choices, guidance);
  for (size_t s = 0; s < Stage3OuterMemoRing::kOuterRingSize; ++s) {
    const Stage3OuterMemoEntry& e = outer_ring.slots[s];
    if (e.valid && e.fingerprint == outer_fp && e.verify == verify_sched_replay &&
        e.emit == emit_stage3_choices && e.assignments == assignments && e.profile == profile &&
        e.preferred_orders == guidance.preferred_input_insn_order &&
        e.suppress_choice_blocks == guidance.suppress_choice_blocks &&
        RtlCfgsStructurallyEqual(e.sched2_in, sched2_cfg_x)) {
      return e.out;
    }
  }
  auto store_outer = [&](StageStepOutput out_step) -> StageStepOutput {
    Stage3OuterMemoEntry& slot = outer_ring.slots[outer_ring.next_slot];
    outer_ring.next_slot = (outer_ring.next_slot + 1) % Stage3OuterMemoRing::kOuterRingSize;
    slot.valid = true;
    slot.fingerprint = outer_fp;
    slot.profile = profile;
    slot.verify = verify_sched_replay;
    slot.emit = emit_stage3_choices;
    slot.assignments = assignments;
    slot.preferred_orders = guidance.preferred_input_insn_order;
    slot.suppress_choice_blocks = guidance.suppress_choice_blocks;
    slot.sched2_in = sched2_cfg_x;
    slot.out = out_step;
    return out_step;
  };
  const ParsedCompilerFlags flags = ParseProfileFlags(profile);
  const bool runs_sched2 = flags.RunsSched2();

  thread_local Stage3PostSchedMemo memo;
  StageStepOutput step;
  std::vector<ChoicePoint>* choices_out = emit_stage3_choices ? &step.choice_points : nullptr;
  RtlControlFlowGraph cfg;
  if (memo.has_live && memo.live_profile == profile &&
      RtlCfgsStructurallyEqual(memo.live_input, sched2_cfg_x)) {
    cfg = memo.live_cfg;
  } else {
    cfg = sched2_cfg_x;
    ReconstructRtlLiveness(&cfg, profile, {.reload_completed = true, .update_reg_notes = false});
    memo.has_live = true;
    memo.live_profile = profile;
    memo.live_input = sched2_cfg_x;
    memo.live_cfg = cfg;
  }
  const bool has_synth_guidance = GuidanceHasSynthRetvalTokens(guidance);
  if (runs_sched2) {
    cfg = InvertScheduleBlockWithChoices(cfg, profile, assignments, choices_out, guidance);
    if (cfg.rpo_blocks.empty()) {
      return store_outer(MakeStage3Failure("Pass03 InvertScheduleBlock failed"));
    }
    for (const Stage3StepMemoEntry& e : memo.step_ring) {
      if (e.valid && e.verify == verify_sched_replay && e.emit == emit_stage3_choices &&
          e.has_synth_guidance == has_synth_guidance && e.assignments == assignments &&
          e.profile == profile && e.suppress_choice_blocks == guidance.suppress_choice_blocks &&
          (!has_synth_guidance || e.synth_guidance_orders == guidance.preferred_input_insn_order) &&
          RtlCfgsStructurallyEqual(e.sched2_in, sched2_cfg_x) &&
          RtlCfgsStructurallyEqual(e.after_unsched, cfg)) {
        return store_outer(e.out);
      }
    }
  }
  const RtlControlFlowGraph after_unsched_snapshot = runs_sched2 ? cfg : RtlControlFlowGraph{};
  if (runs_sched2 && verify_sched_replay) {
    // Mirrors `mips_expand_prologue` + `schedule_insns(kSched2)`: if block 0
    // still contains interleaved prologue saves, verify forward `kSched2`
    // replay from `mips_expand_prologue`'s canonical hoisted prologue order so
    // an un-hoistable prologue mismatch is caught and backtracked to Stage 0/2.
    const RtlControlFlowGraph replay_check_cfg =
        CanonicalizeBlock0PrologueForSched2Replay(cfg, profile);
    const RtlControlFlowGraph replayed =
        sched_model::RunScheduleInsns(replay_check_cfg, profile, sched_model::Phase::kSched2);
    const absl::btree_set<size_t> mismatched =
        sched_model::CollectSchedReplayMismatchedBlocks(replayed, sched2_cfg_x);
    if (!mismatched.empty()) {
      StageStepOutput fail_step;
      fail_step.ok = false;
      fail_step.conflict.failing_stage = PipelineStage::kStage3Sched2PostReload;
      // Minimal 1-block witness keeps disjoint blocks uncoupled in CBJ `conf_keys`
      // so `K` independent failing blocks converge in `O(K)` backtracks.
      const size_t first_bad = *mismatched.begin();
      fail_step.conflict.blamed_blocks = {first_bad};
      fail_step.conflict.reason =
          absl::StrCat("Pass03 (kSched2) forward replay mismatch (block ", first_bad, ", ",
                       mismatched.size(), " total mismatched blocks)");
      return store_outer(std::move(fail_step));
    }
  }
  cfg = InvertThreadPrologueAndEpilogueInsnsWithChoices(cfg, profile, assignments, choices_out);
  if (cfg.rpo_blocks.empty()) {
    return store_outer(MakeStage3Failure("Pass03 InvertThreadPrologueAndEpilogueInsns failed"));
  }
  if (runs_sched2 && has_synth_guidance) {
    const auto pre_align_prov = BuildStage3OutputInsnProvenance(sched2_cfg_x, cfg);
    ApplyGuidedStage3SynthRetvalAlignment(&cfg, pre_align_prov, profile, assignments, guidance);
  }
  cfg.pass = RtlPassKind::kGreg;
  ReconstructRtlLiveness(&cfg, profile, {.reload_completed = true, .update_reg_notes = false});

  step.ok = true;
  if (emit_stage3_choices) {
    step.output_insn_to_input_insn = BuildStage3OutputInsnProvenance(sched2_cfg_x, cfg);
    if (runs_sched2) {
      step.output_insn_must_precede =
          BuildStage3OutputMustPrecede(sched2_cfg_x, cfg, step.output_insn_to_input_insn, profile);
    }
  }
  step.cfg = std::move(cfg);
  if (runs_sched2) {
    Stage3StepMemoEntry& slot = memo.step_ring[memo.next_slot];
    memo.next_slot = (memo.next_slot + 1) % Stage3PostSchedMemo::kStepRingSize;
    slot.valid = true;
    slot.profile = profile;
    slot.verify = verify_sched_replay;
    slot.emit = emit_stage3_choices;
    slot.has_synth_guidance = has_synth_guidance;
    slot.assignments = assignments;
    if (has_synth_guidance) {
      slot.synth_guidance_orders = guidance.preferred_input_insn_order;
    } else {
      slot.synth_guidance_orders.clear();
    }
    slot.suppress_choice_blocks = guidance.suppress_choice_blocks;
    slot.sched2_in = sched2_cfg_x;
    slot.after_unsched = after_unsched_snapshot;
    slot.out = step;
  }
  return store_outer(std::move(step));
}

PipelineSolver MakeStages0To6PipelineSolver(const CompilationProfile& profile,
                                            RtlPassKind target_pass,
                                            Stages0To6PipelineOptions options) {
  const ParsedCompilerFlags flags = ParseProfileFlags(profile);
  const bool opt_enabled = flags.RunsOptimizerPasses();
  const bool dbr_enabled = flags.RunsDbrSchedule();
  const bool sched1_enabled = flags.RunsSched1();
  const bool sched2_enabled = flags.RunsSched2();
  const bool verify_sched_replay = options.verify_sched_replay;
  const bool verify_sched2_replay = verify_sched_replay && options.verify_sched2_replay;
  const bool verify_alloc_replay = verify_sched_replay && options.verify_alloc_replay;
  const int start_rank = StagePassRank(options.start_pass);
  const int target_rank = StagePassRank(target_pass);

  auto stage0 = MakeStage0Adapter([profile, sched1_enabled, sched2_enabled](
                                      const Stage0FunctionInput& input,
                                      const StageAssignments& assignments) -> StageStepOutput {
    StageStepOutput step;
    if (input.machine_words.empty()) {
      step.ok = false;
      step.conflict.failing_stage = PipelineStage::kStage0FinalAndGas;
      step.conflict.is_global_conflict = true;
      step.conflict.reason = "Pass00 (kDbr) failed";
      return step;
    }
    RtlControlFlowGraph y = InvertFinalAndGasFunction(input);
    if (y.rpo_blocks.empty()) {
      step.ok = false;
      step.conflict.failing_stage = PipelineStage::kStage0FinalAndGas;
      step.conflict.is_global_conflict = true;
      step.conflict.reason = "Pass00 (kDbr) failed";
      return step;
    }
    y.pass = RtlPassKind::kDbr;
    if (sched1_enabled || sched2_enabled) {
      sched_model::ApplyStage0VolatileBaseChoices(&y, profile, assignments, &step.choice_points);
    }
    step.ok = true;
    step.cfg = std::move(y);
    return step;
  });

  std::vector<std::unique_ptr<PipelineStageAdapter>> stages;
  stages.reserve(6);

  if (start_rank >= StagePassRank(RtlPassKind::kDbr) &&
      target_rank <= StagePassRank(RtlPassKind::kJump2)) {
    stages.push_back(MakePipelineStageAdapter(
        PipelineStage::kStage1DbrSchedule,
        [profile, dbr_enabled](const RtlControlFlowGraph& in,
                               const StageAssignments& assignments) -> StageStepOutput {
          if (!dbr_enabled) {
            StageStepOutput step;
            step.cfg = in;
            if (step.cfg.rpo_blocks.empty()) {
              step.ok = false;
              step.conflict.failing_stage = PipelineStage::kStage1DbrSchedule;
              step.conflict.is_global_conflict = true;
              step.conflict.reason = "Pass01 (kJump2) failed";
              return step;
            }
            step.cfg.pass = RtlPassKind::kJump2;
            step.ok = true;
            return step;
          }
          StageStepOutput step = InvertPass01DbrScheduleWithChoices(in, profile, assignments);
          if (step.ok && !step.cfg.rpo_blocks.empty()) {
            step.cfg.pass = RtlPassKind::kJump2;
          } else {
            step.ok = false;
            step.conflict.failing_stage = PipelineStage::kStage1DbrSchedule;
            if (step.conflict.reason.empty()) {
              step.conflict.reason = "Pass01 (kJump2) failed";
            }
          }
          return step;
        }));
  }

  const bool emit_stage2_attr_choices = (target_rank <= StagePassRank(RtlPassKind::kGreg));
  const bool emit_stage3_and_birthing_choices = (target_rank <= StagePassRank(RtlPassKind::kLreg));
  const bool track_insn_provenance = (target_rank <= StagePassRank(RtlPassKind::kCombine));

  if (start_rank >= StagePassRank(RtlPassKind::kJump2) &&
      target_rank <= StagePassRank(RtlPassKind::kSched2)) {
    stages.push_back(MakePipelineStageAdapter(
        PipelineStage::kStage2Jump2CrossJump,
        [profile, opt_enabled, sched1_enabled, sched2_enabled, emit_stage2_attr_choices,
         emit_stage3_and_birthing_choices](const RtlControlFlowGraph& in,
                                           const StageAssignments& assignments) -> StageStepOutput {
          return EvaluateStage2Jump2Cached(in, profile, assignments, opt_enabled, sched1_enabled,
                                           sched2_enabled, emit_stage2_attr_choices,
                                           emit_stage3_and_birthing_choices);
        }));
  }

  if (start_rank >= StagePassRank(RtlPassKind::kSched2) &&
      target_rank <= StagePassRank(RtlPassKind::kGreg)) {
    stages.push_back(MakeGuidedPipelineStageAdapter(
        PipelineStage::kStage3Sched2PostReload,
        [profile, verify_sched2_replay, emit_stage3_and_birthing_choices](
            const RtlControlFlowGraph& in, const StageAssignments& assignments,
            const StageGuidance& guidance) -> StageStepOutput {
          return EvaluateStages0To6Stage3Step(in, profile, assignments, verify_sched2_replay,
                                              emit_stage3_and_birthing_choices, guidance);
        }));
  }

  if (start_rank >= StagePassRank(RtlPassKind::kGreg) &&
      target_rank <= StagePassRank(RtlPassKind::kLreg)) {
    stages.push_back(MakePipelineStageAdapter(
        PipelineStage::kStage4GregReload,
        [profile, opt_enabled, verify_alloc_replay, track_insn_provenance](
            const RtlControlFlowGraph& in,
            const StageAssignments& /*assignments*/) -> StageStepOutput {
          return EvaluateStage4GregCached(in, profile, opt_enabled, verify_alloc_replay,
                                          track_insn_provenance);
        }));
  }

  if (start_rank >= StagePassRank(RtlPassKind::kLreg) &&
      target_rank <= StagePassRank(RtlPassKind::kSched)) {
    stages.push_back(MakePipelineStageAdapter(
        PipelineStage::kStage5LregLocalAlloc,
        [profile, opt_enabled, verify_alloc_replay, track_insn_provenance](
            const RtlControlFlowGraph& in,
            const StageAssignments& /*assignments*/) -> StageStepOutput {
          return EvaluateStage5LregCached(in, profile, opt_enabled, verify_alloc_replay,
                                          track_insn_provenance);
        }));
  }

  if (start_rank >= StagePassRank(RtlPassKind::kSched) &&
      target_rank <= StagePassRank(RtlPassKind::kCombine)) {
    stages.push_back(MakeGuidedPipelineStageAdapter(
        PipelineStage::kStage6Sched1PreAlloc,
        [profile, sched1_enabled, verify_sched_replay](
            const RtlControlFlowGraph& in, const StageAssignments& /*assignments*/,
            const StageGuidance& guidance) -> StageStepOutput {
          return EvaluateStage6Sched1Cached(in, profile, sched1_enabled, verify_sched_replay,
                                            guidance);
        },
        /*accepts_order_refinement=*/false));
  }

  return PipelineSolver(std::move(stage0), std::move(stages));
}

}  // namespace rom_nom_nom::lifter
