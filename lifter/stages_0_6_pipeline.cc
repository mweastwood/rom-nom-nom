#include "lifter/stages_0_6_pipeline.h"

#include <algorithm>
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
#include "lifter/combine_model.h"
#include "lifter/flow_model.h"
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
#include "lifter/pass07_combine.h"
#include "lifter/pass08_flow_analysis.h"
#include "lifter/pipeline_search.h"
#include "lifter/reconstruct_hard_reg_liveness.h"
#include "lifter/reorg_model.h"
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
    // Preserve leading `prefix_orig_indices` (block-0 param copies and any
    // leading `NOTE_INSN_LOOP_*` notes) ahead of `reg.sched_block`, and
    // trailing `suffix_orig_indices` after `reg.sched_block`, so `perm` is a
    // full-length permutation of `in_blk.instructions`.
    order_perms.reserve(orders.size());
    for (const std::vector<int>& ord : orders) {
      if (ord.size() != reg.sched_block.size()) continue;
      std::vector<size_t> perm;
      perm.reserve(reg.prefix_orig_indices.size() + ord.size() + reg.suffix_orig_indices.size());
      for (size_t pre : reg.prefix_orig_indices) {
        perm.push_back(pre);
      }
      for (int idx : ord) {
        perm.push_back(reg.sched_orig_indices[static_cast<size_t>(idx)]);
      }
      for (size_t suf : reg.suffix_orig_indices) {
        perm.push_back(suf);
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

int CountLocalAllocBlockMismatches(
    const RtlBasicBlock& blk, const LocalBlockAllocModel& model,
    absl::btree_map<int, int>* sim_hr_out,
    absl::btree_map<std::pair<size_t, size_t>, int>* sim_scratch_hr_out) {
  absl::btree_map<std::pair<size_t, size_t>, int> local_scratch;
  auto* scratch_ptr = (sim_scratch_hr_out != nullptr) ? sim_scratch_hr_out : &local_scratch;
  int mis = SimulateLocalBlockAlloc(model, /*custom_pass2_order=*/nullptr, sim_hr_out, scratch_ptr);
  for (const auto& [loc, got_hr] : *scratch_ptr) {
    const auto [insn_idx, child_idx] = loc;
    if (insn_idx >= blk.instructions.size()) continue;
    auto pn = ParsePatternAndNotes(blk.instructions[insn_idx]);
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
  return mis;
}

struct BlockLocalAllocTrialResult {
  int mis = 0;
  std::optional<LocalBlockAllocModel> model;
  absl::btree_map<int, int> sim_hr;
  absl::btree_map<std::pair<size_t, size_t>, int> sim_scratch_hr;
  RtlBasicBlock updated_blk;
};

// Evaluates block-`b` `local_alloc` replay for candidate intra-block
// instruction permutations without copying or re-analyzing other blocks in the
// CFG. Reuses the invariant CFG-wide `MipsCfgRegAllocSummary` and updates
// block-`b` `REG_DEAD` notes and block-local `reg_live_length` via a minimal
// 1-or-2-block liveness pass anchored to block `b`'s exact live-out set.
class LocalAllocBlockTrialEvaluator {
 public:
  LocalAllocBlockTrialEvaluator(const RtlControlFlowGraph& lreg_cfg,
                                const RtlControlFlowGraph& base_liveness_cfg, size_t b,
                                const MipsTargetConfig& mips_cfg,
                                const MipsCfgRegAllocSummary& summary,
                                const std::vector<int>& eligible_pseudos,
                                const CompilationProfile& profile)
      : b_(b),
        mips_cfg_(mips_cfg),
        summary_(summary),
        eligible_pseudos_(eligible_pseudos),
        profile_(profile) {
    probe_.pass = lreg_cfg.pass;
    probe_.sideband = lreg_cfg.sideband;
    probe_.rpo_blocks.resize(b + 1);
    liveness_view_.pass = base_liveness_cfg.pass;
    liveness_view_.sideband = base_liveness_cfg.sideband;
    liveness_view_.rpo_blocks.resize(b + 1);

    absl::btree_set<int> live_out_regs;
    const RtlBasicBlock& orig_blk = base_liveness_cfg.rpo_blocks[b];
    auto add_succ_live_in = [&](size_t succ) {
      if (const auto it = base_liveness_cfg.sideband.basic_block_live_at_start.find(succ);
          it != base_liveness_cfg.sideband.basic_block_live_at_start.end()) {
        live_out_regs.insert(it->second.begin(), it->second.end());
      }
    };
    for (size_t succ : orig_blk.successors) add_succ_live_in(succ);
    for (size_t succ : orig_blk.addr_vec_targets) add_succ_live_in(succ);
    // When block `b` has no explicit CFG successors (e.g., an exit block or an
    // isolated block probe), preserve registers that remain live at the end of
    // `lreg_cfg.rpo_blocks[b]` (not killed by `REG_DEAD`/`REG_UNUSED` or a call
    // clobber and not block-local `eligible_pseudos`) so `ReconstructRtlLiveness`
    // on `mini_live` does not invent spurious `REG_DEAD` notes on live-out regs.
    if (orig_blk.successors.empty() && orig_blk.addr_vec_targets.empty()) {
      const absl::btree_set<int> local_pseudos(eligible_pseudos.begin(), eligible_pseudos.end());
      absl::btree_set<int> live_end;
      if (const auto it = lreg_cfg.sideband.basic_block_live_at_start.find(b);
          it != lreg_cfg.sideband.basic_block_live_at_start.end()) {
        for (int r : it->second) {
          if (!local_pseudos.contains(r)) live_end.insert(r);
        }
      }
      const HardRegSet call_used = CallUsedRegSet(mips_cfg);
      auto mutate_span = [&](int r, RtlMachineMode mode, bool insert) {
        if (r < 0 || local_pseudos.contains(r)) return;
        const int nw =
            (r < kFirstPseudoRegister)
                ? std::max(1, MipsHardRegNregs(r, mode, mips_cfg.gp_64bit, mips_cfg.float_64bit))
                : 1;
        for (int w = 0; w < nw; ++w) {
          if (insert) {
            live_end.insert(r + w);
          } else {
            live_end.erase(r + w);
          }
        }
      };
      for (const std::string& insn_str : lreg_cfg.rpo_blocks[b].instructions) {
        auto pn = ParsePatternAndNotes(insn_str);
        if (!pn.ok()) continue;
        if (ContainsCallInExpr(pn->pattern)) {
          for (int hr = 0; hr < kFirstPseudoRegister; ++hr) {
            if (call_used.TestBit(hr)) live_end.erase(hr);
          }
        }
        for (const RtlRegNote& note : pn->reg_notes) {
          if (note.kind == RtlMachineMode::kRegDead && note.datum.IsReg() &&
              !note.datum.IsArgPointerReg()) {
            mutate_span(note.datum.RegNo(), note.datum.mode, /*insert=*/false);
          }
        }
        auto mark_defs = [&](const auto& self, const RtlExpr& e) -> void {
          if (e.op == RtlOp::kSet && e.children.size() == 2) {
            const RtlExpr* d = &e.SetDest();
            while (!d->children.empty() &&
                   (d->op == RtlOp::kSubreg || d->op == RtlOp::kStrictLowPart ||
                    d->op == RtlOp::kZeroExtract || d->op == RtlOp::kSignExtract)) {
              d = &d->children[0];
            }
            if (d->IsReg() && !d->IsArgPointerReg()) {
              mutate_span(d->RegNo(), d->mode, /*insert=*/true);
            }
            return;
          }
          if (e.op == RtlOp::kParallel) {
            for (const RtlExpr& ch : e.children) self(self, ch);
          }
        };
        mark_defs(mark_defs, pn->pattern);
        for (const RtlRegNote& note : pn->reg_notes) {
          if (note.kind == RtlMachineMode::kRegUnused && note.datum.IsReg() &&
              !note.datum.IsArgPointerReg()) {
            mutate_span(note.datum.RegNo(), note.datum.mode, /*insert=*/false);
          }
        }
      }
      live_out_regs.insert(live_end.begin(), live_end.end());
    }

    sink_blk_.id = 1;
    sink_blk_.has_label = true;
    sink_blk_.predecessors = {0};
    for (int r : live_out_regs) {
      RtlMachineMode mode = RtlMachineMode::kSi;
      if (r < 32) {
        mode = mips_cfg.gp_64bit ? RtlMachineMode::kDi : RtlMachineMode::kSi;
      } else if (r < 64) {
        mode = mips_cfg.float_64bit ? RtlMachineMode::kDf : RtlMachineMode::kSf;
      } else if (r >= kFirstPseudoRegister) {
        if (const auto mit = summary.pseudo_modes.find(r); mit != summary.pseudo_modes.end()) {
          mode = mit->second.mode;
        }
      }
      sink_blk_.instructions.push_back(RtlExpr::MakeUse(RtlExpr::MakeReg(mode, r)).ToSexprString());
    }
    sink_blk_.SyncRtlInsnsFromInstructions();
    has_sink_ = !sink_blk_.instructions.empty();
  }

  BlockLocalAllocTrialResult Evaluate(const RtlBasicBlock& trial_blk) {
    BlockLocalAllocTrialResult res;
    if (probe_.sideband.reg_renumber.empty()) return res;

    RtlControlFlowGraph mini_live;
    mini_live.pass = probe_.pass;
    mini_live.sideband.max_regno = probe_.sideband.max_regno;
    mini_live.sideband.frame_pointer_needed = probe_.sideband.frame_pointer_needed;
    mini_live.sideband.is_leaf_function = probe_.sideband.is_leaf_function;
    mini_live.rpo_blocks.reserve(has_sink_ ? 2 : 1);
    mini_live.rpo_blocks.push_back(trial_blk);
    mini_live.rpo_blocks[0].id = 0;
    mini_live.rpo_blocks[0].predecessors.clear();
    mini_live.rpo_blocks[0].addr_vec_targets.clear();
    if (has_sink_) {
      mini_live.rpo_blocks[0].successors = {1};
      mini_live.rpo_blocks.push_back(sink_blk_);
    } else {
      mini_live.rpo_blocks[0].successors.clear();
    }
    ReconstructRtlLiveness(&mini_live, profile_,
                           {.reload_completed = false,
                            .update_reg_notes = true,
                            .preserve_phantom_pseudos = true,
                            .include_call_reg_notes = true});

    RtlBasicBlock updated = trial_blk;
    updated.instructions = std::move(mini_live.rpo_blocks[0].instructions);
    updated.rtl_insns = std::move(mini_live.rpo_blocks[0].rtl_insns);
    // `ParseBlockInsnsForLocalAlloc` reads non-call `REG_DEAD` notes from
    // `probe_.rpo_blocks[b_]` and call notes from `liveness_view_.rpo_blocks[b_]`.
    // Keep both synced to `updated` so reordered readers see fresh `REG_DEAD`
    // notes in single- and multi-step guidance trials.
    liveness_view_.rpo_blocks[b_] = updated;
    probe_.rpo_blocks[b_] = updated;
    for (int p : eligible_pseudos_) {
      if (const auto lit = mini_live.sideband.reg_live_length.find(p);
          lit != mini_live.sideband.reg_live_length.end()) {
        probe_.sideband.reg_live_length[p] = lit->second;
      }
    }
    res.model = BuildSingleBlockLocalAllocModel(
        b_, &probe_, liveness_view_, mips_cfg_, summary_.live_at_any_block_start,
        summary_.pseudo_summaries, summary_.pseudo_modes, summary_.float_pseudo_reg_classes,
        /*bump_caller_saves_refs=*/false, /*include_scratch_only_blocks=*/true);
    res.updated_blk = std::move(updated);
    if (!res.model.has_value()) return res;
    res.mis = CountLocalAllocBlockMismatches(probe_.rpo_blocks[b_], *res.model, &res.sim_hr,
                                             &res.sim_scratch_hr);
    return res;
  }

  const RtlSidebandState& Sideband() const { return probe_.sideband; }

 private:
  size_t b_ = 0;
  const MipsTargetConfig& mips_cfg_;
  const MipsCfgRegAllocSummary& summary_;
  const std::vector<int>& eligible_pseudos_;
  const CompilationProfile& profile_;
  RtlControlFlowGraph probe_;
  RtlControlFlowGraph liveness_view_;
  RtlBasicBlock sink_blk_;
  bool has_sink_ = false;
};

struct RankedLocalAllocPerm {
  int mis = 0;
  int priority = 0;
  size_t pos = 0;
  std::vector<size_t> perm;
};

struct BlockGuidanceDepModel {
  std::vector<RtlPatternAndNotes> pns;
  std::vector<absl::btree_set<int>> reads;
  std::vector<absl::btree_set<int>> writes;
  std::vector<absl::btree_set<int>> dead_hregs;
  std::vector<bool> is_call_or_ctrl;
  std::vector<bool> has_mem_read;
  std::vector<bool> has_mem_write;
  std::vector<bool> has_volatile_mem;

  bool InsnsConflict(size_t u, size_t v) const {
    auto sets_overlap = [](const absl::btree_set<int>& a, const absl::btree_set<int>& b_set) {
      for (int x : a) {
        if (b_set.contains(x)) return true;
      }
      return false;
    };
    if (sets_overlap(writes[u], reads[v]) || sets_overlap(writes[u], writes[v]) ||
        sets_overlap(reads[u], writes[v])) {
      return true;
    }
    if (has_mem_write[u] && (has_mem_read[v] || has_mem_write[v])) return true;
    if (has_mem_read[u] && has_mem_write[v]) return true;
    if (has_volatile_mem[u] && (has_mem_read[v] || has_mem_write[v])) return true;
    if (has_volatile_mem[v] && (has_mem_read[u] || has_mem_write[u])) return true;
    return false;
  }
};

std::optional<BlockGuidanceDepModel> ExtractBlockGuidanceDepModel(
    const RtlBasicBlock& blk, const RtlSidebandState& sideband, const MipsTargetConfig& mips_cfg) {
  const auto& reg_renumber = sideband.reg_renumber;
  const size_t n = blk.instructions.size();
  BlockGuidanceDepModel dm;
  dm.pns.reserve(n);
  for (const std::string& insn_str : blk.instructions) {
    auto parsed = ParsePatternAndNotes(insn_str);
    if (!parsed.ok()) return std::nullopt;
    dm.pns.push_back(std::move(*parsed));
  }
  const bool gp64 = mips_cfg.gp_64bit;
  const bool fp64 = mips_cfg.float_64bit;
  auto add_reg_with_optional_subreg = [&](int r, RtlMachineMode inner_mode,
                                          const RtlExpr* outer_subreg, absl::btree_set<int>* dst) {
    if (r < 0) return;
    if (r < kFirstPseudoRegister) {
      const int nw = std::max(1, MipsHardRegNregs(r, inner_mode, gp64, fp64));
      for (int w = 0; w < nw; ++w) dst->insert(r + w);
      if (outer_subreg != nullptr) {
        const int sub_r = r + static_cast<int>(outer_subreg->int_val);
        if (sub_r >= 0 && sub_r < kFirstPseudoRegister) {
          const int sub_nw = std::max(1, MipsHardRegNregs(sub_r, outer_subreg->mode, gp64, fp64));
          for (int w = 0; w < sub_nw; ++w) dst->insert(sub_r + w);
        }
      }
      return;
    }
    dst->insert(r);
    if (const auto it = reg_renumber.find(r);
        it != reg_renumber.end() && it->second >= 0 && it->second < kFirstPseudoRegister) {
      const int hr = it->second;
      int nw = std::max(1, MipsHardRegNregs(hr, inner_mode, gp64, fp64));
      if (outer_subreg != nullptr) {
        nw = std::max(nw, MipsHardRegNregs(hr, outer_subreg->mode, gp64, fp64));
      }
      for (int w = 0; w < nw; ++w) dst->insert(hr + w);
    }
  };
  auto add_hard_reg_span = [&](int r, RtlMachineMode mode, absl::btree_set<int>* dst) {
    if (r < 0) return;
    int hr = r;
    if (hr >= kFirstPseudoRegister) {
      const auto it = reg_renumber.find(hr);
      if (it == reg_renumber.end() || it->second < 0 || it->second >= kFirstPseudoRegister) {
        return;
      }
      hr = it->second;
    }
    const int nw = std::max(1, MipsHardRegNregs(hr, mode, gp64, fp64));
    for (int w = 0; w < nw; ++w) dst->insert(hr + w);
  };
  auto is_trap_if = [](const RtlExpr& e) {
    return e.op == RtlOp::kUnknown && e.raw_op == "trap_if";
  };

  dm.reads.resize(n);
  dm.writes.resize(n);
  dm.dead_hregs.resize(n);
  dm.is_call_or_ctrl.assign(n, false);
  dm.has_mem_read.assign(n, false);
  dm.has_mem_write.assign(n, false);
  dm.has_volatile_mem.assign(n, false);
  for (size_t i = 0; i < n; ++i) {
    const RtlExpr& pat = dm.pns[i].pattern;
    if (pat.op == RtlOp::kNote || pat.op == RtlOp::kCodeLabel || pat.op == RtlOp::kBarrier ||
        pat.op == RtlOp::kAddrVec || pat.op == RtlOp::kAddrDiffVec || ContainsCallInExpr(pat) ||
        IsAnyJumpOrReturnTopExpr(pat)) {
      dm.is_call_or_ctrl[i] = true;
    }
    auto walk = [&](const auto& self, const RtlExpr& e, bool in_dst) -> void {
      // Mirrors `sched.c:1943-1985` (`sched_analyze_2`): volatile/traditional
      // asms, `UNSPEC_VOLATILE`, and `TRAP_IF` act as full scheduling barriers;
      // non-volatile `ASM_OPERANDS` walk only non-`ASM_INPUT` input operands.
      if (e.op == RtlOp::kUnspecVolatile || e.op == RtlOp::kAsmInput || is_trap_if(e)) {
        dm.is_call_or_ctrl[i] = true;
        return;
      }
      if (e.op == RtlOp::kAsmOperands) {
        if (e.flags.volatil) dm.is_call_or_ctrl[i] = true;
        for (const RtlExpr& ch : e.children) {
          if (ch.op != RtlOp::kAsmInput) self(self, ch, /*in_dst=*/false);
        }
        return;
      }
      // Mirrors `sched.c:1669-1679` (`sched_analyze_1`): unwrap `STRICT_LOW_PART`,
      // `SUBREG`, `ZERO_EXTRACT`, and `SIGN_EXTRACT` destinations to the underlying
      // `MEM` or `REG`, reading extract bit-pos/width operands and treating partial
      // destination writes as read-modify-write.
      auto analyze_dest = [&](const RtlExpr& raw_dest) {
        const RtlExpr* dest = &raw_dest;
        const RtlExpr* outer_subreg = nullptr;
        bool saw_partial_wrap = false;
        while (!dest->children.empty() &&
               (dest->op == RtlOp::kStrictLowPart || dest->op == RtlOp::kSubreg ||
                dest->op == RtlOp::kZeroExtract || dest->op == RtlOp::kSignExtract)) {
          if (dest->op == RtlOp::kZeroExtract || dest->op == RtlOp::kSignExtract) {
            if (dest->children.size() > 1) self(self, dest->children[1], /*in_dst=*/false);
            if (dest->children.size() > 2) self(self, dest->children[2], /*in_dst=*/false);
            saw_partial_wrap = true;
          } else if (dest->op == RtlOp::kStrictLowPart) {
            saw_partial_wrap = true;
          } else {
            if (outer_subreg == nullptr ||
                MipsModeByteSize(dest->mode) > MipsModeByteSize(outer_subreg->mode)) {
              outer_subreg = dest;
            }
            if (dest->children[0].IsReg() &&
                MipsModeByteSize(dest->mode) < MipsModeByteSize(dest->children[0].mode)) {
              saw_partial_wrap = true;
            }
          }
          dest = &dest->children[0];
        }
        if (dest->op == RtlOp::kMem) {
          dm.has_mem_write[i] = true;
          if (saw_partial_wrap) dm.has_mem_read[i] = true;
          if (dest->flags.volatil) dm.has_volatile_mem[i] = true;
          for (const RtlExpr& ch : dest->children) self(self, ch, /*in_dst=*/false);
        } else if (dest->op == RtlOp::kReg && !dest->IsArgPointerReg()) {
          add_reg_with_optional_subreg(dest->RegNo(), dest->mode, outer_subreg, &dm.writes[i]);
          if (saw_partial_wrap) {
            add_reg_with_optional_subreg(dest->RegNo(), dest->mode, outer_subreg, &dm.reads[i]);
          }
        } else if (dest->op != RtlOp::kPc) {
          self(self, *dest, /*in_dst=*/true);
        }
      };
      if (e.op == RtlOp::kSet && e.children.size() == 2) {
        analyze_dest(e.SetDest());
        self(self, e.SetSrc(), /*in_dst=*/false);
        return;
      }
      if (e.op == RtlOp::kClobber && !e.children.empty()) {
        analyze_dest(e.children[0]);
        return;
      }
      if (e.op == RtlOp::kMem) {
        dm.has_mem_read[i] = true;
        if (e.flags.volatil) dm.has_volatile_mem[i] = true;
        for (const RtlExpr& ch : e.children) self(self, ch, /*in_dst=*/false);
        return;
      }
      if (e.op == RtlOp::kSubreg && !e.children.empty() && e.children[0].op == RtlOp::kReg &&
          !e.children[0].IsArgPointerReg()) {
        add_reg_with_optional_subreg(e.children[0].RegNo(), e.children[0].mode, &e,
                                     in_dst ? &dm.writes[i] : &dm.reads[i]);
        return;
      }
      if (e.op == RtlOp::kReg && !e.IsArgPointerReg()) {
        add_reg_with_optional_subreg(e.RegNo(), e.mode, /*outer_subreg=*/nullptr,
                                     in_dst ? &dm.writes[i] : &dm.reads[i]);
        return;
      }
      for (const RtlExpr& ch : e.children) self(self, ch, in_dst);
    };
    walk(walk, pat, /*in_dst=*/false);
    if (i < blk.rtl_insns.size()) {
      for (const RtlExpr& fu : blk.rtl_insns[i].call_fusage) {
        if (fu.op == RtlOp::kUse) walk(walk, fu, /*in_dst=*/false);
      }
    }
    for (const RtlRegNote& note : dm.pns[i].reg_notes) {
      if (note.kind == RtlMachineMode::kRegDead && note.datum.IsReg() &&
          !note.datum.IsArgPointerReg()) {
        add_hard_reg_span(note.datum.RegNo(), note.datum.mode, &dm.dead_hregs[i]);
      }
    }
  }
  return dm;
}

struct LocalAllocGuidanceFrontier {
  int mis = 0;
  int non_regressing = 0;
  int site_fixed = 0;
  int advanced_up = 0;
  int new_got_hr = -1;
  int priority = 0;
  size_t pos = 0;
  std::vector<size_t> composed_perm;
  RtlBasicBlock blk;
  LocalBlockAllocModel model;
  absl::btree_map<int, int> sim_hr;
  absl::btree_map<std::pair<size_t, size_t>, int> sim_scratch_hr;
};

struct LocalAllocMismatchSite {
  size_t site_idx = 0;
  size_t death_idx = 0;
  int blocked_hr = -1;
  int exp_hr = -1;
  int blocked_nw = 1;
  int scratch_child = -1;
  int pseudo = -1;

  bool operator<(const LocalAllocMismatchSite& o) const {
    return std::tie(site_idx, death_idx, blocked_hr, exp_hr, blocked_nw, scratch_child, pseudo) <
           std::tie(o.site_idx, o.death_idx, o.blocked_hr, o.exp_hr, o.blocked_nw, o.scratch_child,
                    o.pseudo);
  }
};

void CollectLocalAllocMismatchSites(
    const BlockGuidanceDepModel& dm, const LocalBlockAllocModel& model,
    const absl::btree_map<int, int>& sim_hr,
    const absl::btree_map<std::pair<size_t, size_t>, int>& sim_scratch_hr,
    absl::btree_set<LocalAllocMismatchSite>* mismatch_sites,
    absl::btree_map<int, std::pair<size_t, size_t>>* pseudo_span) {
  const size_t n = dm.pns.size();
  const bool gp64 = model.mips_cfg.gp_64bit;
  const bool fp64 = model.mips_cfg.float_64bit;
  absl::btree_map<int, RegModeInfo> pseudo_mode;
  absl::btree_map<std::pair<size_t, size_t>, RegModeInfo> scratch_mode;
  for (const LocalBlockQty& q : model.qtys) {
    if (q.first_reg < kFirstPseudoRegister) {
      if (q.scratch_insn_idx >= 0) {
        scratch_mode[{static_cast<size_t>(q.scratch_insn_idx), q.scratch_child_idx}] = q.mode;
      }
    } else {
      for (int m : q.member_regs) pseudo_mode[m] = q.mode;
    }
  }
  for (const auto& [loc, got_hr] : sim_scratch_hr) {
    const auto [insn_idx, child_idx] = loc;
    if (insn_idx >= n || got_hr < 0 || got_hr >= 64) continue;
    const RtlExpr& pat = dm.pns[insn_idx].pattern;
    if (pat.op != RtlOp::kParallel || child_idx >= pat.children.size()) continue;
    const RtlExpr& clob = pat.children[child_idx];
    if (clob.op == RtlOp::kClobber && clob.children.size() == 1 && clob.children[0].IsHardReg()) {
      const int exp_hr = clob.children[0].RegNo();
      if (exp_hr >= 0 && exp_hr < 64 && got_hr != exp_hr) {
        int blocked_nw = std::max(1, MipsHardRegNregs(got_hr, clob.children[0].mode, gp64, fp64));
        if (const auto mit = scratch_mode.find(loc); mit != scratch_mode.end()) {
          blocked_nw = std::max(1, HardRegnoNregs(got_hr, mit->second, model.mips_cfg));
        }
        mismatch_sites->insert(LocalAllocMismatchSite{
            .site_idx = insn_idx,
            .death_idx = insn_idx,
            .blocked_hr = got_hr,
            .exp_hr = exp_hr,
            .blocked_nw = blocked_nw,
            .scratch_child = static_cast<int>(child_idx),
            .pseudo = -1,
        });
      }
    }
  }
  for (int p : model.eligible_pseudos) {
    size_t first_i = n;
    size_t last_i = 0;
    for (size_t i = 0; i < n; ++i) {
      if (dm.writes[i].contains(p) || dm.reads[i].contains(p)) {
        if (first_i == n) first_i = i;
        last_i = i;
      }
    }
    if (first_i < n) (*pseudo_span)[p] = {first_i, last_i};
  }
  for (int p : model.eligible_pseudos) {
    const auto sit = sim_hr.find(p);
    const auto tit = model.target_hr_by_pseudo.find(p);
    const auto sp_it = pseudo_span->find(p);
    if (sit == sim_hr.end() || tit == model.target_hr_by_pseudo.end() ||
        sp_it == pseudo_span->end()) {
      continue;
    }
    if (sit->second >= 0 && sit->second < 64 && tit->second >= 0 && sit->second != tit->second) {
      int blocked_nw = 1;
      if (const auto mit = pseudo_mode.find(p); mit != pseudo_mode.end()) {
        blocked_nw = std::max(1, HardRegnoNregs(sit->second, mit->second, model.mips_cfg));
      }
      mismatch_sites->insert(LocalAllocMismatchSite{
          .site_idx = sp_it->second.first,
          .death_idx = sp_it->second.second,
          .blocked_hr = sit->second,
          .exp_hr = tit->second,
          .blocked_nw = blocked_nw,
          .scratch_child = -1,
          .pseudo = p,
      });
    }
  }
}

template <typename EvalStepFn>
void TryLocalAllocGuidanceDirectionA(const LocalAllocMismatchSite& site,
                                     const BlockGuidanceDepModel& dm,
                                     const RtlSidebandState& sideband,
                                     const MipsTargetConfig& mips_cfg, int depth,
                                     bool allow_extended, bool needs_block_lower,
                                     const bool& found_zero_mis, const int& eval_budget,
                                     EvalStepFn&& evaluate_step) {
  const auto& reg_renumber = sideband.reg_renumber;
  const size_t n = dm.pns.size();
  const size_t site_idx = site.site_idx;
  const int blocked_hr = site.blocked_hr;
  const int blocked_nw = site.blocked_nw;
  const bool gp64 = mips_cfg.gp_64bit;
  const bool fp64 = mips_cfg.float_64bit;
  const int max_gpr_arg = gp64 ? 11 : 7;
  const int max_fpr_arg = gp64 ? 51 : 47;

  // Direction A: hoist a `sched2`-delayed setup (`k > site_idx`) whose
  // destination hard-reg (or, in extended mode, renumbered pseudo) span
  // overlaps an unblocked word of `[blocked_hr, blocked_hr + blocked_nw)`.
  // Track per-word blockers so a non-hoistable setup or read/write on one word
  // of a multi-word (`DImode`/`DFmode`) span does not prevent hoisting a
  // delayed setup on the sibling word.
  const uint32_t all_words_mask =
      (blocked_nw >= 32) ? ~uint32_t{0} : ((uint32_t{1} << blocked_nw) - uint32_t{1});
  uint32_t stopped_words = 0;
  for (size_t k = site_idx + 1;
       k < n && !found_zero_mis && eval_budget > 0 && stopped_words != all_words_mask; ++k) {
    if (dm.is_call_or_ctrl[k]) break;
    const RtlExpr& kpat = dm.pns[k].pattern;
    bool is_hr_setup = false;
    bool is_bare_hr_setup = false;
    uint32_t setup_word_mask = 0;
    if (kpat.IsSet() && kpat.children.size() == 2 && kpat.SetDest().IsReg() &&
        !kpat.SetDest().IsArgPointerReg() && !dm.has_mem_write[k] && !dm.has_volatile_mem[k]) {
      int dr = kpat.SetDest().RegNo();
      if (dr < kFirstPseudoRegister) {
        is_bare_hr_setup = true;
      } else if (allow_extended && needs_block_lower) {
        const auto rit = reg_renumber.find(dr);
        dr = (rit != reg_renumber.end() && rit->second >= 0 && rit->second < kFirstPseudoRegister)
                 ? rit->second
                 : -1;
      } else {
        dr = -1;
      }
      if (dr >= 0 && dr < kFirstPseudoRegister) {
        const int dnw = std::max(1, MipsHardRegNregs(dr, kpat.SetDest().mode, gp64, fp64));
        for (int w = 0; w < blocked_nw; ++w) {
          const int hr_w = blocked_hr + w;
          if (hr_w >= dr && hr_w < dr + dnw) {
            setup_word_mask |= (uint32_t{1} << w);
          }
        }
        is_hr_setup = ((setup_word_mask & ~stopped_words) != 0);
      }
    }
    if (is_hr_setup) {
      bool can_hoist_to_site = true;
      for (size_t j = site_idx; j < k; ++j) {
        if (dm.is_call_or_ctrl[j] || dm.InsnsConflict(j, k)) {
          can_hoist_to_site = false;
          break;
        }
      }
      if (can_hoist_to_site) {
        size_t earliest_pos = site_idx;
        while (earliest_pos > 0) {
          const size_t prev = earliest_pos - 1;
          if (dm.is_call_or_ctrl[prev] || dm.InsnsConflict(prev, k)) break;
          --earliest_pos;
        }
        std::vector<std::pair<size_t, int>> cand_positions;
        cand_positions.emplace_back(site_idx, 0);
        for (size_t j = earliest_pos; j < site_idx; ++j) {
          const RtlExpr& jpat = dm.pns[j].pattern;
          if (jpat.IsSet() && jpat.children.size() == 2 && jpat.SetDest().IsHardReg() &&
              !jpat.SetDest().IsArgPointerReg()) {
            const int jr = jpat.SetDest().RegNo();
            if ((jr >= 4 && jr <= max_gpr_arg) || (jr >= 44 && jr <= max_fpr_arg)) {
              cand_positions.emplace_back(j, 1);
              cand_positions.emplace_back(j + 1, 1);
            }
          }
        }
        if (earliest_pos < site_idx) {
          cand_positions.emplace_back(earliest_pos, 2);
        }
        absl::btree_set<size_t> tried_pos;
        for (const auto& [pos, prio] : cand_positions) {
          if (!tried_pos.insert(pos).second) continue;
          std::vector<size_t> step_perm;
          step_perm.reserve(n);
          for (size_t i = 0; i < pos; ++i) step_perm.push_back(i);
          step_perm.push_back(k);
          for (size_t i = pos; i < n; ++i) {
            if (i != k) step_perm.push_back(i);
          }
          evaluate_step(site, step_perm, prio, pos,
                        /*allow_partial_rank=*/(depth == 0 && is_bare_hr_setup));
        }
      }
      stopped_words |= setup_word_mask;
    }
    for (int w = 0; w < blocked_nw; ++w) {
      if (dm.reads[k].contains(blocked_hr + w) || dm.writes[k].contains(blocked_hr + w)) {
        stopped_words |= (uint32_t{1} << w);
      }
    }
  }
}

template <typename EvalStepFn>
void TryLocalAllocGuidanceDirectionB(const LocalAllocMismatchSite& site,
                                     const BlockGuidanceDepModel& dm, const bool& found_zero_mis,
                                     const int& eval_budget, EvalStepFn&& evaluate_step) {
  const size_t n = dm.pns.size();
  const size_t site_idx = site.site_idx;
  const int blocked_hr = site.blocked_hr;
  const int blocked_nw = site.blocked_nw;
  auto overlaps_blocked = [&](const absl::btree_set<int>& reg_set) {
    for (int w = 0; w < blocked_nw; ++w) {
      if (reg_set.contains(blocked_hr + w)) return true;
    }
    return false;
  };
  // Direction B: sink a `sched2`-hoisted `REG_DEAD` (`k < site_idx`) killing
  // a hard register (or renumbered pseudo) overlapping
  // `[blocked_hr, blocked_hr + blocked_nw)` — along with its minimal forward
  // dependency closure within `[k, site_idx)` — past `site_idx` so pre-`sched2`
  // interference is restored.
  for (size_t rev = site_idx; rev > 0 && !found_zero_mis && eval_budget > 0; --rev) {
    const size_t k = rev - 1;
    if (dm.is_call_or_ctrl[k]) break;
    if (overlaps_blocked(dm.dead_hregs[k])) {
      std::vector<bool> in_closure(site_idx - k, false);
      in_closure[0] = true;
      bool can_sink = true;
      for (size_t j = k + 1; j <= site_idx && can_sink; ++j) {
        bool dep = false;
        for (size_t u = k; u < j; ++u) {
          if (in_closure[u - k] && dm.InsnsConflict(u, j)) {
            dep = true;
            break;
          }
        }
        if (!dep) continue;
        if (j == site_idx || dm.is_call_or_ctrl[j]) {
          can_sink = false;
          break;
        }
        in_closure[j - k] = true;
      }
      if (can_sink) {
        std::vector<size_t> closure;
        for (size_t u = k; u < site_idx; ++u) {
          if (in_closure[u - k]) closure.push_back(u);
        }
        size_t latest_pos = site_idx + 1;
        while (latest_pos < n && !dm.is_call_or_ctrl[latest_pos]) {
          bool blocked_here = false;
          for (size_t u : closure) {
            if (dm.InsnsConflict(u, latest_pos)) {
              blocked_here = true;
              break;
            }
          }
          if (blocked_here) break;
          ++latest_pos;
        }
        auto emit_sink = [&](size_t insert_before, int prio) {
          std::vector<size_t> step_perm;
          step_perm.reserve(n);
          for (size_t i = 0; i < insert_before; ++i) {
            if (i >= k && i < site_idx && in_closure[i - k]) continue;
            step_perm.push_back(i);
          }
          for (size_t u : closure) step_perm.push_back(u);
          for (size_t i = insert_before; i < n; ++i) step_perm.push_back(i);
          evaluate_step(site, step_perm, prio, insert_before, /*allow_partial_rank=*/false);
        };
        emit_sink(site_idx + 1, /*prio=*/0);
        if (latest_pos > site_idx + 1) {
          emit_sink(latest_pos, /*prio=*/2);
        }
      }
      break;
    }
    if (overlaps_blocked(dm.writes[k])) break;
  }
}

template <typename EvalStepFn>
void TryLocalAllocGuidanceDirectionC(
    const LocalAllocMismatchSite& site, const BlockGuidanceDepModel& dm,
    const LocalBlockAllocModel& model, const absl::btree_map<int, int>& sim_hr,
    const absl::btree_map<int, std::pair<size_t, size_t>>& pseudo_span,
    EvalStepFn&& evaluate_step) {
  const size_t n = dm.pns.size();
  // Direction C (`local-alloc.c:1598-1623` `qty_compare_1`): when an
  // overlapping mismatched local pseudo `other_p` took `site.exp_hr` ahead of
  // `site.pseudo` because `sched2` altered their relative `[birth, death]`
  // spans, try minimal 1-step span adjustments (widening `other_p` by sinking
  // `other_death` / hoisting `other_birth`, or narrowing `site.pseudo` by
  // hoisting `site_death` / sinking `site_birth`).
  auto try_shift_single = [&](size_t idx, size_t insert_before, int prio) {
    if (idx >= n || insert_before > n || insert_before == idx || insert_before == idx + 1) {
      return;
    }
    if (dm.is_call_or_ctrl[idx]) return;
    if (insert_before < idx) {
      for (size_t j = insert_before; j < idx; ++j) {
        if (dm.is_call_or_ctrl[j] || dm.InsnsConflict(j, idx)) return;
      }
      std::vector<size_t> step_perm;
      step_perm.reserve(n);
      for (size_t i = 0; i < insert_before; ++i) step_perm.push_back(i);
      step_perm.push_back(idx);
      for (size_t i = insert_before; i < n; ++i) {
        if (i != idx) step_perm.push_back(i);
      }
      evaluate_step(site, step_perm, prio, insert_before, /*allow_partial_rank=*/false);
    } else {
      for (size_t j = idx + 1; j < insert_before; ++j) {
        if (dm.is_call_or_ctrl[j] || dm.InsnsConflict(idx, j)) return;
      }
      std::vector<size_t> step_perm;
      step_perm.reserve(n);
      for (size_t i = 0; i < insert_before; ++i) {
        if (i != idx) step_perm.push_back(i);
      }
      step_perm.push_back(idx);
      for (size_t i = insert_before; i < n; ++i) step_perm.push_back(i);
      evaluate_step(site, step_perm, prio, insert_before, /*allow_partial_rank=*/false);
    }
  };
  // Mirrors `local-alloc.c:1598-1623` (`qty_compare_1`): priorities and
  // overlaps are computed over combined quantities (`LocalBlockQty`), not
  // individual member pseudos.
  absl::btree_map<int, std::pair<size_t, size_t>> qty_span;
  for (const LocalBlockQty& q : model.qtys) {
    size_t q_first = n;
    size_t q_last = 0;
    for (int m : q.member_regs) {
      if (const auto sit = pseudo_span.find(m); sit != pseudo_span.end()) {
        q_first = std::min(q_first, sit->second.first);
        q_last = std::max(q_last, sit->second.second);
      }
    }
    if (q_first < n) {
      for (int m : q.member_regs) {
        qty_span[m] = {q_first, q_last};
      }
    }
  }
  const auto site_qsp_it = qty_span.find(site.pseudo);
  const size_t sb = (site_qsp_it != qty_span.end()) ? site_qsp_it->second.first : site.site_idx;
  const size_t sd = (site_qsp_it != qty_span.end()) ? site_qsp_it->second.second : site.death_idx;
  auto is_reg_libcall_clobber = [&](size_t idx) -> bool {
    const RtlPatternAndNotes& pn = dm.pns[idx];
    return pn.pattern.op == RtlOp::kClobber && pn.pattern.children.size() == 1 &&
           pn.pattern.children[0].IsReg() &&
           std::any_of(pn.reg_notes.begin(), pn.reg_notes.end(),
                       [](const RtlRegNote& rn) { return rn.kind == RtlMachineMode::kRegLibcall; });
  };
  for (int other_p : model.eligible_pseudos) {
    if (other_p == site.pseudo) continue;
    const auto oit = sim_hr.find(other_p);
    const auto osp = qty_span.find(other_p);
    if (oit == sim_hr.end() || osp == qty_span.end() || oit->second != site.exp_hr) {
      continue;
    }
    const auto otit = model.target_hr_by_pseudo.find(other_p);
    if (otit != model.target_hr_by_pseudo.end() && otit->second == site.exp_hr) {
      continue;
    }
    const auto [ob, od] = osp->second;
    if (od < sb || ob > sd) continue;
    if (od + 2 <= n) try_shift_single(od, od + 2, /*prio=*/1);
    if (ob > 0) try_shift_single(ob, ob - 1, /*prio=*/1);
    if (sd > 0) try_shift_single(sd, sd - 1, /*prio=*/1);
    if (sb + 2 <= n) try_shift_single(sb, sb + 2, /*prio=*/1);
    // Also test a 2-slot span widening across an adjacent `REG_RETVAL`
    // self-move + defining insn (`optabs.c:2485-2526`, `local-alloc.c:1277`).
    if (ob >= 2) try_shift_single(ob, ob - 2, dm.has_mem_read[ob] ? /*prio=*/1 : /*prio=*/2);
    if (od + 3 <= n) try_shift_single(od, od + 3, /*prio=*/2);
    // Exact `local-alloc.c:1277-1305` (`qty_compare_1`) span crossover moves:
    // when `other_p` starts strictly after `site.pseudo` (`ob > sb`), hoisting
    // `ob` ahead of `sb` (e.g. a dependency-free `REG_LIBCALL` `(clobber ...)`
    // that `sched2` interleaved after `sb`) widens `other_p`'s span past
    // `site.pseudo`'s in a single step; symmetrically test sinking `sb` past
    // `ob` (or toward its first consumer when `sb` is a `sched2`-hoisted load),
    // sinking `od` past `sd`, and hoisting `sd` before `od`.
    if (ob > sb) {
      // Mirrors `sched.c:2385-2429` (`rank_for_schedule` LUID tie-breaker):
      // when `ob` is a `REG_LIBCALL` `(clobber ...)` preceded in `(sb, ob)` by
      // sibling `REG_LIBCALL` clobbers not immediately pinned to a load of
      // their reg, hoist the entire sibling group together ahead of `sb` to
      // preserve their relative `sched2` LUID order.
      if (is_reg_libcall_clobber(ob)) {
        std::vector<size_t> clob_group;
        absl::btree_set<size_t> clob_set;
        for (size_t k = sb + 1; k <= ob; ++k) {
          if (!is_reg_libcall_clobber(k) || dm.is_call_or_ctrl[k]) continue;
          bool pinned_to_early_load = false;
          if (k < ob) {
            for (size_t m = k + 1; m < ob; ++m) {
              if (dm.InsnsConflict(k, m)) {
                pinned_to_early_load = dm.has_mem_read[m];
                break;
              }
            }
          }
          if (pinned_to_early_load) continue;
          bool can_hoist = true;
          for (size_t j = sb; j < k; ++j) {
            if (clob_set.contains(j)) continue;
            if (dm.is_call_or_ctrl[j] || dm.InsnsConflict(j, k)) {
              can_hoist = false;
              break;
            }
          }
          if (can_hoist) {
            clob_group.push_back(k);
            clob_set.insert(k);
          }
        }
        if (clob_group.size() > 1 && clob_set.contains(ob)) {
          std::vector<size_t> step_perm;
          step_perm.reserve(n);
          for (size_t i = 0; i < sb; ++i) step_perm.push_back(i);
          for (size_t k : clob_group) step_perm.push_back(k);
          for (size_t i = sb; i < n; ++i) {
            if (!clob_set.contains(i)) step_perm.push_back(i);
          }
          evaluate_step(site, step_perm, /*prio=*/1, sb, /*allow_partial_rank=*/false);
        }
      }
      try_shift_single(ob, sb, /*prio=*/2);
      size_t earliest_ob = ob;
      while (earliest_ob > 0 && !dm.is_call_or_ctrl[earliest_ob - 1] &&
             !dm.InsnsConflict(earliest_ob - 1, ob)) {
        --earliest_ob;
      }
      if (earliest_ob < sb) {
        try_shift_single(ob, earliest_ob, /*prio=*/3);
      }
      if (ob + 1 <= n) {
        try_shift_single(sb, ob + 1, /*prio=*/2);
      }
    }
    // Mirrors `local-alloc.c:1277-1305` (`qty_compare_1`) + `sched.c:2385-2429`:
    // `sched2` hoists independent non-volatile loads ahead of their consumers
    // to hide load latency, stretching `site`'s live span `[sb, sd]` regardless
    // of whether `sb < ob` or `sb > ob`. Sink `sb` toward `target_sb` (or
    // `latest_sb`) to restore its pre-`sched2` density.
    if (dm.has_mem_read[sb] && !dm.has_mem_write[sb] && !dm.has_volatile_mem[sb]) {
      size_t latest_sb = sb + 1;
      while (latest_sb < n && !dm.is_call_or_ctrl[latest_sb] && !dm.InsnsConflict(sb, latest_sb)) {
        ++latest_sb;
      }
      if (latest_sb > sb + 2) {
        const size_t other_q_span = (od > ob) ? (od - ob) : 1;
        if (sd > other_q_span) {
          const size_t target_sb = std::min(latest_sb, sd - other_q_span);
          if (target_sb > sb + 1) {
            try_shift_single(sb, target_sb, /*prio=*/1);
          }
          if (target_sb + 1 <= latest_sb && target_sb + 1 > sb + 1) {
            try_shift_single(sb, target_sb + 1, /*prio=*/1);
          }
          if (target_sb > sb + 2) {
            try_shift_single(sb, target_sb - 1, /*prio=*/1);
          }
        }
        try_shift_single(sb, latest_sb, /*prio=*/2);
        if (latest_sb >= sb + 4) {
          try_shift_single(sb, latest_sb - 2, /*prio=*/2);
        }
      }
    }
    if (sb > ob) {
      try_shift_single(sb, ob, /*prio=*/2);
      if (sb + 1 <= n) {
        try_shift_single(ob, sb + 1, /*prio=*/2);
      }
      // Mirrors `local-alloc.c:1598-1623` (`qty_compare_1`) + `sched.c`: when
      // `site` and `other` have equal span lengths and `sched2` moved both
      // `site`'s birth (`sb`) past `other`'s birth (`ob`) and `site`'s death
      // (`sd`) past `other`'s death (`od`), a single-insn shift either widens
      // `site` or alters span lengths asymmetrically; simultaneously hoisting
      // `sb` before `ob` and `sd` before `od` restores `site`'s earlier birth
      // tie-break while preserving both span lengths.
      if (sd > od && sb != od && sd != ob) {
        std::vector<size_t> step_perm;
        step_perm.reserve(n);
        for (size_t i = 0; i < n; ++i) {
          if (i == sb || i == sd) continue;
          if (i == ob) step_perm.push_back(sb);
          if (i == od) step_perm.push_back(sd);
          step_perm.push_back(i);
        }
        bool legal = (step_perm.size() == n);
        for (size_t i = 0; i < n && legal; ++i) {
          for (size_t j = i + 1; j < n; ++j) {
            if (step_perm[i] > step_perm[j] &&
                (dm.is_call_or_ctrl[step_perm[j]] || dm.is_call_or_ctrl[step_perm[i]] ||
                 dm.InsnsConflict(step_perm[j], step_perm[i]))) {
              legal = false;
              break;
            }
          }
        }
        if (legal) {
          evaluate_step(site, step_perm, /*prio=*/3, ob, /*allow_partial_rank=*/false);
        }
      }
    }
    if (od < sd) {
      if (sd + 1 <= n) {
        try_shift_single(od, sd + 1, /*prio=*/2);
      }
      try_shift_single(sd, od, /*prio=*/2);
    }
    if (sd < od) {
      try_shift_single(od, sd, /*prio=*/2);
      if (od + 1 <= n) {
        try_shift_single(sd, od + 1, /*prio=*/2);
      }
    }
  }
}

void ExpandSingleStepLocalAllocGuidance(
    const RtlBasicBlock& blk, int base_mis, int cur_mis, int depth,
    const std::vector<size_t>& cur_perm, const LocalBlockAllocModel& model,
    const absl::btree_map<int, int>& sim_hr,
    const absl::btree_map<std::pair<size_t, size_t>, int>& sim_scratch_hr,
    LocalAllocBlockTrialEvaluator* evaluator, int* eval_budget,
    absl::btree_set<std::vector<size_t>>* seen_perms, std::vector<RankedLocalAllocPerm>* ranked,
    std::optional<LocalAllocGuidanceFrontier>* best_frontier, bool require_zero_mis = false) {
  const size_t n = blk.instructions.size();
  if (n < 2 || *eval_budget <= 0) return;
  const RtlSidebandState& sideband = evaluator->Sideband();
  const std::optional<BlockGuidanceDepModel> dm_opt =
      ExtractBlockGuidanceDepModel(blk, sideband, model.mips_cfg);
  if (!dm_opt.has_value()) return;
  const BlockGuidanceDepModel& dm = *dm_opt;

  absl::btree_set<LocalAllocMismatchSite> mismatch_sites;
  absl::btree_map<int, std::pair<size_t, size_t>> pseudo_span;
  CollectLocalAllocMismatchSites(dm, model, sim_hr, sim_scratch_hr, &mismatch_sites, &pseudo_span);

  const size_t max_zero_mis_perms = require_zero_mis ? 1u : 2u;
  constexpr size_t kMaxMultiZeroBlockInsns = 48;
  size_t zero_mis_count = 0;
  bool found_zero_mis = false;
  auto evaluate_step = [&](const LocalAllocMismatchSite& site, const std::vector<size_t>& step_perm,
                           int prio, size_t pos, bool allow_partial_rank) {
    if (zero_mis_count >= max_zero_mis_perms || *eval_budget <= 0) return;
    if (require_zero_mis) allow_partial_rank = false;
    std::vector<size_t> composed(n);
    for (size_t i = 0; i < n; ++i) composed[i] = cur_perm[step_perm[i]];
    if (!seen_perms->insert(composed).second) return;
    --(*eval_budget);
    RtlBasicBlock tblk = blk;
    const bool synced = (tblk.rtl_insns.size() == n);
    std::vector<std::string> new_insns;
    std::vector<RtlInsn> new_rtl;
    new_insns.reserve(n);
    if (synced) new_rtl.reserve(n);
    for (size_t idx : step_perm) {
      new_insns.push_back(blk.instructions[idx]);
      if (synced) new_rtl.push_back(blk.rtl_insns[idx]);
    }
    tblk.instructions = std::move(new_insns);
    if (synced) tblk.rtl_insns = std::move(new_rtl);
    BlockLocalAllocTrialResult trial = evaluator->Evaluate(tblk);
    if (trial.model.has_value() &&
        (trial.mis == 0 || (allow_partial_rank && trial.mis < base_mis))) {
      ranked->push_back(RankedLocalAllocPerm{
          .mis = trial.mis,
          .priority = prio,
          .pos = pos,
          .perm = composed,
      });
      if (trial.mis == 0) {
        ++zero_mis_count;
        found_zero_mis = true;
        return;
      }
    }
    if (best_frontier != nullptr && trial.model.has_value() && trial.mis > 0) {
      int new_got_hr = -1;
      if (site.scratch_child >= 0) {
        size_t new_site_idx = n;
        for (size_t i = 0; i < n; ++i) {
          if (step_perm[i] == site.site_idx) {
            new_site_idx = i;
            break;
          }
        }
        if (const auto it =
                trial.sim_scratch_hr.find({new_site_idx, static_cast<size_t>(site.scratch_child)});
            it != trial.sim_scratch_hr.end()) {
          new_got_hr = it->second;
        }
      } else if (site.pseudo >= 0) {
        if (const auto it = trial.sim_hr.find(site.pseudo); it != trial.sim_hr.end()) {
          new_got_hr = it->second;
        }
      }
      const bool non_reg = (trial.mis <= cur_mis);
      const bool fixed_site = (new_got_hr >= 0 && new_got_hr == site.exp_hr);
      // Admit either a non-regressing step that shifts the blocked reg or a
      // step that completely resolves the target site while causing at most a
      // 2-pseudo `qty_compare_1` collateral tie-break flip (`local-alloc.c:1277`).
      if (new_got_hr >= 0 && new_got_hr != site.blocked_hr &&
          (non_reg || (fixed_site && trial.mis <= base_mis + 2))) {
        const int adv_up = (new_got_hr > site.blocked_hr) ? 1 : 0;
        const int nr_i = non_reg ? 1 : 0;
        const int sf_i = fixed_site ? 1 : 0;
        const bool better =
            !best_frontier->has_value() ||
            std::make_tuple(nr_i, sf_i, -trial.mis, adv_up, new_got_hr, -prio) >
                std::make_tuple((*best_frontier)->non_regressing, (*best_frontier)->site_fixed,
                                -(*best_frontier)->mis, (*best_frontier)->advanced_up,
                                (*best_frontier)->new_got_hr, -(*best_frontier)->priority);
        if (better) {
          *best_frontier = LocalAllocGuidanceFrontier{
              .mis = trial.mis,
              .non_regressing = nr_i,
              .site_fixed = sf_i,
              .advanced_up = adv_up,
              .new_got_hr = new_got_hr,
              .priority = prio,
              .pos = pos,
              .composed_perm = std::move(composed),
              .blk = std::move(trial.updated_blk),
              .model = std::move(*trial.model),
              .sim_hr = std::move(trial.sim_hr),
              .sim_scratch_hr = std::move(trial.sim_scratch_hr),
          };
        }
      }
    }
  };

  // Extended `sched2`-inversion moves (pseudo-renumbered Direction A, Direction
  // B backward sinking, Direction C `qty_compare_1` span tie-breaking, and
  // multi-step frontier refinement) target focused intra-block schedule shifts
  // (`base_mis <= 4`) and only emit into `ranked` when they reach `mis == 0` so
  // large blocks with upstream Stage 2/3 conflicts never burn solver guidance
  // rounds on partial-reduction permutations.
  const bool allow_extended = (base_mis <= 4);
  // A single `local-alloc.c:1277-1305` (`qty_compare_1`) priority steal can
  // cascade across all overlapping block-local quantities (`base_mis <= 16`).
  // Direction C still requires `trial.mis == 0` (`allow_partial_rank == false`)
  // so it never emits partial permutations or wastes solver rounds.
  const bool allow_direction_c = allow_extended || (base_mis <= 16);
  auto same_reg_bank = [](int a, int b_reg) {
    return (a >= 0 && a < 32 && b_reg >= 0 && b_reg < 32) ||
           (a >= 32 && a < 64 && b_reg >= 32 && b_reg < 64);
  };

  const bool allow_multi_zero_dir_c =
      !require_zero_mis && allow_extended && (n <= kMaxMultiZeroBlockInsns);
  for (const LocalAllocMismatchSite& site : mismatch_sites) {
    if ((allow_multi_zero_dir_c ? (zero_mis_count >= max_zero_mis_perms) : found_zero_mis) ||
        *eval_budget <= 0) {
      break;
    }
    // When refining a cascaded `qty_compare_1` mismatch (`base_mis > 4`),
    // descend immediately once a strictly-improving site-fixing frontier is
    // found so remaining eval budget is reserved for the next independent
    // inversion rather than spent on downstream cascaded sites.
    if (!allow_extended && best_frontier != nullptr && best_frontier->has_value() &&
        (*best_frontier)->site_fixed != 0 && (*best_frontier)->mis < cur_mis) {
      break;
    }
    // Mirrors `local-alloc.c:2158-2182` (`find_free_reg` natural ascending scan
    // on MIPS where `REG_ALLOC_ORDER` is undefined): blocking `blocked_hr` can
    // push allocation toward `site.exp_hr` only when `blocked_hr < site.exp_hr`
    // in the same register bank.
    const bool needs_block_lower =
        same_reg_bank(site.blocked_hr, site.exp_hr) && site.blocked_hr < site.exp_hr;
    auto evaluate_step_single_zero = [&](const LocalAllocMismatchSite& s,
                                         const std::vector<size_t>& step_perm, int prio, size_t pos,
                                         bool allow_partial_rank) {
      if (found_zero_mis) return;
      evaluate_step(s, step_perm, prio, pos, allow_partial_rank);
    };
    if ((depth == 0 || needs_block_lower) && !found_zero_mis) {
      TryLocalAllocGuidanceDirectionA(site, dm, sideband, model.mips_cfg, depth, allow_extended,
                                      needs_block_lower, found_zero_mis, *eval_budget,
                                      evaluate_step_single_zero);
    }
    if (allow_extended && needs_block_lower && !found_zero_mis) {
      TryLocalAllocGuidanceDirectionB(site, dm, found_zero_mis, *eval_budget,
                                      evaluate_step_single_zero);
    }
    if (allow_direction_c && site.pseudo >= 0 && site.exp_hr >= 0 &&
        (allow_multi_zero_dir_c ? (zero_mis_count < max_zero_mis_perms) : !found_zero_mis)) {
      if (allow_multi_zero_dir_c) {
        TryLocalAllocGuidanceDirectionC(site, dm, model, sim_hr, pseudo_span, evaluate_step);
      } else {
        TryLocalAllocGuidanceDirectionC(site, dm, model, sim_hr, pseudo_span,
                                        evaluate_step_single_zero);
      }
    }
  }
}

// Mirrors `local-alloc.c:1435-1565, 2073-2217` (`block_alloc` / `find_free_reg`)
// and `sched.c:2385-2429`: when a `match_scratch` or block-local pseudo
// allocates an erroneously free hard register span `[got_hr, got_hr + nregs)`
// at `site_idx` because `sched2` either (a) delayed an independent setup
// overlapping that span past `site_idx` or (b) hoisted one or more instructions
// carrying `(REG_DEAD r)` overlapping lower hard registers before `site_idx`,
// synthesizes and locally verifies single- and multi-step hoisting/sinking
// permutations for Stage 3 guidance.
std::vector<std::vector<size_t>> BuildLocalAllocGuidancePermutations(
    const RtlControlFlowGraph& lreg_cfg, const RtlControlFlowGraph& base_liveness_cfg, size_t b,
    int base_mis, const MipsTargetConfig& mips_cfg, const MipsCfgRegAllocSummary& summary,
    const LocalBlockAllocModel& model, const absl::btree_map<int, int>& sim_hr,
    const absl::btree_map<std::pair<size_t, size_t>, int>& sim_scratch_hr,
    const CompilationProfile& profile, bool require_zero_mis = false) {
  std::vector<std::vector<size_t>> out;
  if (b >= lreg_cfg.rpo_blocks.size() || base_mis <= 0) return out;
  if (require_zero_mis && base_mis > 16) return out;
  const size_t n = lreg_cfg.rpo_blocks[b].instructions.size();
  if (n < 2) return out;

  LocalAllocBlockTrialEvaluator evaluator(lreg_cfg, base_liveness_cfg, b, mips_cfg, summary,
                                          model.eligible_pseudos, profile);
  std::vector<RankedLocalAllocPerm> ranked;
  absl::btree_set<std::vector<size_t>> seen_perms;
  std::vector<size_t> cur_perm(n);
  for (size_t i = 0; i < n; ++i) cur_perm[i] = i;
  seen_perms.insert(cur_perm);

  constexpr int kMaxGuidanceEvals = 32;
  int eval_budget = (base_mis > 4 && base_mis <= 16) ? 48 : kMaxGuidanceEvals;
  const int max_depth = (base_mis <= 4) ? 4 : (base_mis <= 16 ? 3 : 1);
  std::optional<LocalAllocGuidanceFrontier> frontier;
  ExpandSingleStepLocalAllocGuidance(lreg_cfg.rpo_blocks[b], base_mis, base_mis, /*depth=*/0,
                                     cur_perm, model, sim_hr, sim_scratch_hr, &evaluator,
                                     &eval_budget, &seen_perms, &ranked,
                                     (max_depth > 1) ? &frontier : nullptr, require_zero_mis);
  auto has_zero_mis = [&]() {
    return std::any_of(ranked.begin(), ranked.end(),
                       [](const RankedLocalAllocPerm& rp) { return rp.mis == 0; });
  };
  for (int depth = 1;
       depth < max_depth && eval_budget > 0 && frontier.has_value() && !has_zero_mis(); ++depth) {
    LocalAllocGuidanceFrontier cur = std::move(*frontier);
    frontier.reset();
    ExpandSingleStepLocalAllocGuidance(cur.blk, base_mis, cur.mis, depth, cur.composed_perm,
                                       cur.model, cur.sim_hr, cur.sim_scratch_hr, &evaluator,
                                       &eval_budget, &seen_perms, &ranked, &frontier,
                                       require_zero_mis);
  }

  std::stable_sort(ranked.begin(), ranked.end(),
                   [](const RankedLocalAllocPerm& a, const RankedLocalAllocPerm& b_item) {
                     if (a.mis != b_item.mis) return a.mis < b_item.mis;
                     if (a.priority != b_item.priority) return a.priority < b_item.priority;
                     return a.pos < b_item.pos;
                   });
  if (require_zero_mis && (ranked.empty() || ranked.front().mis != 0)) {
    return out;
  }
  const bool restrict_to_zero = !ranked.empty() && ranked.front().mis == 0;
  constexpr size_t kMaxLocalAllocGuidanceOrders = 8;
  for (size_t i = 0; i < ranked.size() && out.size() < kMaxLocalAllocGuidanceOrders; ++i) {
    if (restrict_to_zero && ranked[i].mis != 0) break;
    out.push_back(std::move(ranked[i].perm));
  }
  return out;
}

// Derives per-block `local-alloc.c:2073-2217` (`find_free_reg`) must-precede
// overlap constraints on a `.lreg` block: when a Pass-2 local quantity `q` (no
// `phys_copy_sugg`/`phys_sugg`) receives hard register `hr` strictly after an
// otherwise legal lower-numbered hard register `h < hr` (`REG_ALLOC_ORDER` is
// undefined on MIPS -> natural ascending scan `0 .. kFirstPseudoRegister - 1`)
// that is free in `base_regs_live_at` across `[q.birth, q.death)` and blocked
// solely by a single overlapping local quantity `q2`, any pre-`local_alloc`
// schedule must preserve the overlap between `q` and `q2` (`b_2 < d_q` when
// `b_q < b_2 < d_q`, and `b_q < d_2` when `b_q < d_2 < d_q`).
std::vector<std::pair<size_t, size_t>> BuildLocalAllocOverlapMustPrecedeForBlock(
    const RtlBasicBlock& blk, const LocalBlockAllocModel& model,
    const absl::btree_map<int, int>& sim_hr,
    const absl::btree_map<std::pair<size_t, size_t>, int>& sim_scratch_hr) {
  std::vector<size_t> insn_num_to_blk_idx;
  insn_num_to_blk_idx.push_back(0);
  if (blk.has_label) {
    insn_num_to_blk_idx.push_back(0);
  }
  for (size_t i = 0; i < blk.instructions.size(); ++i) {
    auto pn = ParsePatternAndNotes(blk.instructions[i]);
    if (pn.ok() && pn->pattern.op == RtlOp::kNote) {
      continue;
    }
    insn_num_to_blk_idx.push_back(i);
  }
  auto tick_to_blk_idx = [&](int tick) -> std::optional<size_t> {
    if (tick < 2) {
      return std::nullopt;
    }
    const size_t num = static_cast<size_t>(tick / 2);
    if (num >= insn_num_to_blk_idx.size() || (blk.has_label && num == 1)) {
      return std::nullopt;
    }
    return insn_num_to_blk_idx[num];
  };

  struct AllocQtySpan {
    int qty_idx = -1;
    bool is_scratch = false;
    int hr = -1;
    int nregs = 1;
    int birth_tick = -1;
    int death_tick = -1;
    std::optional<size_t> birth_idx;
    std::optional<size_t> death_idx;
  };
  std::vector<AllocQtySpan> spans;
  spans.reserve(model.qtys.size());
  for (size_t qi = 0; qi < model.qtys.size(); ++qi) {
    const LocalBlockQty& q = model.qtys[qi];
    AllocQtySpan sp;
    sp.qty_idx = static_cast<int>(qi);
    sp.is_scratch = (q.first_reg < kFirstPseudoRegister);
    sp.birth_tick = q.birth;
    sp.death_tick = q.death;
    sp.birth_idx = tick_to_blk_idx(q.birth);
    sp.death_idx = tick_to_blk_idx(q.death);
    if (!sp.is_scratch) {
      if (const auto it = sim_hr.find(q.first_reg); it != sim_hr.end() && it->second >= 0) {
        sp.hr = it->second;
        sp.nregs = std::max(1, HardRegnoNregs(sp.hr, q.mode, model.mips_cfg));
      }
    } else if (q.scratch_insn_idx >= 0) {
      const auto it =
          sim_scratch_hr.find({static_cast<size_t>(q.scratch_insn_idx), q.scratch_child_idx});
      if (it != sim_scratch_hr.end() && it->second >= 0) {
        sp.hr = it->second;
        sp.nregs = std::max(1, HardRegnoNregs(sp.hr, q.mode, model.mips_cfg));
      }
    }
    spans.push_back(sp);
  }

  absl::btree_set<std::pair<size_t, size_t>> edges;
  for (const AllocQtySpan& sp : spans) {
    if (sp.is_scratch || sp.hr <= 0 || !sp.birth_idx.has_value() || !sp.death_idx.has_value() ||
        *sp.birth_idx >= *sp.death_idx) {
      continue;
    }
    const LocalBlockQty& q = model.qtys[static_cast<size_t>(sp.qty_idx)];
    if (q.num_copy_sugg > 0 || q.num_sugg > 0) {
      continue;
    }
    const HardRegSet min_cls_regs = RegClassContents(q.min_class);
    const HardRegSet cls_regs =
        min_cls_regs.TestBit(sp.hr)
            ? min_cls_regs
            : (q.alt_class != MipsRegClass::kNoRegs ? RegClassContents(q.alt_class) : min_cls_regs);
    const bool used_call_clob = (q.calls_crossed != 0 && model.call_used_regs.TestBit(sp.hr));
    HardRegSet base_used = used_call_clob
                               ? model.call_fixed_regs
                               : (q.calls_crossed == 0 ? model.fixed_regs : model.call_used_regs);
    base_used.IorCompl(cls_regs);
    base_used.SetBit(kArgPointerRegnum);
    base_used.SetBit(kFramePointerRegnum);
    const int hi_tick = std::min(sp.death_tick, static_cast<int>(model.base_regs_live_at.size()));
    for (int t = std::max(0, sp.birth_tick); t < hi_tick; ++t) {
      base_used.Ior(model.base_regs_live_at[static_cast<size_t>(t)]);
    }

    for (int h = 0; h < sp.hr; ++h) {
      if (!HardRegnoModeOk(h, q.mode, model.mips_cfg)) {
        continue;
      }
      const int hn = std::max(1, HardRegnoNregs(h, q.mode, model.mips_cfg));
      if (h + hn > kFirstPseudoRegister) {
        continue;
      }
      bool h_free_in_base = true;
      for (int k = 0; k < hn; ++k) {
        if (base_used.TestBit(h + k)) {
          h_free_in_base = false;
          break;
        }
      }
      if (!h_free_in_base) {
        continue;
      }
      const AllocQtySpan* unique_blocker = nullptr;
      bool multiple_or_scratch = false;
      for (const AllocQtySpan& other : spans) {
        if (other.qty_idx == sp.qty_idx || other.hr < 0 || other.birth_tick < 0 ||
            other.death_tick <= other.birth_tick) {
          continue;
        }
        if (!(other.birth_tick < sp.death_tick && sp.birth_tick < other.death_tick)) {
          continue;
        }
        if (!(other.hr < h + hn && h < other.hr + other.nregs)) {
          continue;
        }
        if (other.is_scratch || unique_blocker != nullptr) {
          multiple_or_scratch = true;
          break;
        }
        unique_blocker = &other;
      }
      if (multiple_or_scratch || unique_blocker == nullptr ||
          !unique_blocker->birth_idx.has_value() || !unique_blocker->death_idx.has_value()) {
        continue;
      }
      const size_t b_q = *sp.birth_idx;
      const size_t d_q = *sp.death_idx;
      const size_t b_2 = *unique_blocker->birth_idx;
      const size_t d_2 = *unique_blocker->death_idx;
      if (b_q < b_2 && b_2 < d_q) {
        edges.insert({b_2, d_q});
      }
      if (b_q < d_2 && d_2 < d_q) {
        edges.insert({b_q, d_2});
      }
    }
  }
  return std::vector<std::pair<size_t, size_t>>(edges.begin(), edges.end());
}

stages_0_6_internal::LocalAllocReplayCheckResult CheckLocalAllocReplayAndExtractMustPrecedeImpl(
    const RtlControlFlowGraph& lreg_cfg, const CompilationProfile& profile) {
  stages_0_6_internal::LocalAllocReplayCheckResult out;
  if (lreg_cfg.sideband.reg_renumber.empty()) {
    return out;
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
  out.must_precede.resize(probe.rpo_blocks.size());
  for (size_t b = 0; b < probe.rpo_blocks.size(); ++b) {
    std::optional<LocalBlockAllocModel> model = BuildSingleBlockLocalAllocModel(
        b, &probe, liveness_cfg, mips_cfg, summary.live_at_any_block_start,
        summary.pseudo_summaries, summary.pseudo_modes, summary.float_pseudo_reg_classes,
        /*bump_caller_saves_refs=*/false, /*include_scratch_only_blocks=*/true);
    if (!model.has_value()) {
      continue;
    }
    absl::btree_map<int, int> sim_hr;
    absl::btree_map<std::pair<size_t, size_t>, int> sim_scratch_hr;
    const int mis =
        CountLocalAllocBlockMismatches(probe.rpo_blocks[b], *model, &sim_hr, &sim_scratch_hr);
    if (mis > 0) {
      stages_0_6_internal::LocalAllocReplayMismatch result;
      result.block = b;
      result.mismatches = static_cast<size_t>(mis);
      result.guidance_perms =
          BuildLocalAllocGuidancePermutations(lreg_cfg, liveness_cfg, b, mis, mips_cfg, summary,
                                              *model, sim_hr, sim_scratch_hr, profile);
      out.mismatch = std::move(result);
      out.must_precede.clear();
      return out;
    }
    out.must_precede[b] = BuildLocalAllocOverlapMustPrecedeForBlock(probe.rpo_blocks[b], *model,
                                                                    sim_hr, sim_scratch_hr);
  }
  return out;
}

// Maps each instruction `o` in `out_cfg.rpo_blocks[b]` back to its unique
// originating index in `in_cfg.rpo_blocks[b]` (exact string match first, then
// stripped pattern S-expression ignoring `REG_NOTES`), preserving exact length
// `out_cfg.rpo_blocks[b].instructions.size()` with `std::nullopt` for unmatched
// or re-merged instructions.
std::vector<std::vector<std::optional<size_t>>> BuildExactLengthInsnProvenance(
    const RtlControlFlowGraph& in_cfg, const RtlControlFlowGraph& out_cfg) {
  const size_t num_blocks = out_cfg.rpo_blocks.size();
  std::vector<std::vector<std::optional<size_t>>> prov(num_blocks);
  for (size_t b = 0; b < num_blocks; ++b) {
    const auto& out_insns = out_cfg.rpo_blocks[b].instructions;
    prov[b].assign(out_insns.size(), std::nullopt);
    if (b >= in_cfg.rpo_blocks.size()) {
      continue;
    }
    const auto& in_insns = in_cfg.rpo_blocks[b].instructions;
    if (in_insns == out_insns) {
      for (size_t k = 0; k < out_insns.size(); ++k) {
        prov[b][k] = k;
      }
      continue;
    }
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
    for (size_t o = 0; o < out_insns.size(); ++o) {
      const auto it = exact_buckets.find(out_insns[o]);
      if (it == exact_buckets.end()) continue;
      size_t& cur = exact_cur[out_insns[o]];
      while (cur < it->second.size() && used[it->second[cur]]) ++cur;
      if (cur < it->second.size()) {
        const size_t idx = it->second[cur++];
        used[idx] = true;
        prov[b][o] = idx;
      }
    }
    for (size_t o = 0; o < out_insns.size(); ++o) {
      if (prov[b][o].has_value()) continue;
      auto p = ParsePatternAndNotes(out_insns[o]);
      const std::string pat = p.ok() ? p->pattern.ToSexprString() : out_insns[o];
      const auto it = pat_buckets.find(pat);
      if (it == pat_buckets.end()) continue;
      size_t& cur = pat_cur[pat];
      while (cur < it->second.size() && used[it->second[cur]]) ++cur;
      if (cur < it->second.size()) {
        const size_t idx = it->second[cur++];
        used[idx] = true;
        prov[b][o] = idx;
      }
    }
    // Map re-merged 32-bit `large_int` constants `(set (reg R) (const_int C))`
    // (`sched.c:4825-4854`, `config/mips/mips.md:3208-3221` `try_split` inverse)
    // back to their originating `lui` instruction `(set (reg R) (const_int hi))`
    // in `in_insns`.
    for (size_t o = 0; o < out_insns.size(); ++o) {
      if (prov[b][o].has_value()) continue;
      auto p = ParsePatternAndNotes(out_insns[o]);
      if (!p.ok() || !p->pattern.IsSet() || !p->pattern.SetDest().IsReg() ||
          !p->pattern.SetSrc().IsConstInt()) {
        continue;
      }
      const int64_t val = p->pattern.SetSrc().int_val;
      if ((val >= -32768 && val <= 65535) || (val & 0xffff) == 0 ||
          val != static_cast<int32_t>(val)) {
        continue;
      }
      const int64_t hi_val =
          static_cast<int64_t>(static_cast<int32_t>(static_cast<uint32_t>(val) & 0xffff0000U));
      const RtlExpr hi_pat = RtlExpr::MakeSet(p->pattern.SetDest(), RtlExpr::MakeConstInt(hi_val));
      const std::string hi_key = hi_pat.ToSexprString();
      const auto it = pat_buckets.find(hi_key);
      if (it == pat_buckets.end()) continue;
      size_t& cur = pat_cur[hi_key];
      while (cur < it->second.size() && used[it->second[cur]]) ++cur;
      if (cur < it->second.size()) {
        const size_t idx = it->second[cur++];
        used[idx] = true;
        prov[b][o] = idx;
      }
    }
  }
  return prov;
}

uint64_t FingerprintStage6Input(const RtlControlFlowGraph& cfg, const CompilationProfile& profile,
                                const StageAssignments& assignments, bool sched1_enabled,
                                bool verify_sched_replay, bool track_insn_provenance,
                                bool emit_stage6_choices, const StageGuidance& guidance) {
  uint64_t h = FingerprintRtlCfg(cfg, profile,
                                 static_cast<uint64_t>(sched1_enabled) |
                                     (static_cast<uint64_t>(verify_sched_replay) << 1) |
                                     (static_cast<uint64_t>(track_insn_provenance) << 2) |
                                     (static_cast<uint64_t>(emit_stage6_choices) << 3));
  auto mix = [&](uint64_t v) {
    h ^= v;
    h *= 1099511628211ULL;
  };
  for (const auto& [cid, alt] : assignments) {
    mix(cid);
    mix(static_cast<uint64_t>(alt));
  }
  mix(0xa24baed4963ee407ULL);
  for (const auto& [b, order] : guidance.preferred_input_insn_order) {
    mix(static_cast<uint64_t>(b));
    mix(order.size());
    for (size_t idx : order) {
      mix(static_cast<uint64_t>(idx));
    }
  }
  mix(0x9e3779b97f4a7c15ULL);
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
  mix(0xd6e8feb86659fd93ULL);
  for (const auto& [b, insn_map] : guidance.preferred_output_dead_note_orders) {
    mix(static_cast<uint64_t>(b));
    mix(insn_map.size());
    for (const auto& [idx, regs] : insn_map) {
      mix(static_cast<uint64_t>(idx));
      mix(regs.size());
      for (int r : regs) {
        mix(static_cast<uint64_t>(static_cast<uint32_t>(r)));
      }
    }
  }
  return h;
}

// Reorders only the existing `REG_DEAD` multiset on instructed outputs of a
// stage (never adding, removing, or editing any note) when a downstream stage
// reports a pure `REG_DEAD` note-order discrepancy. Returns true iff at least
// one instruction's `REG_DEAD` order actually changed.
bool ApplyPreferredOutputDeadNoteOrdersImpl(RtlControlFlowGraph* cfg,
                                            const StageGuidance& guidance) {
  if (cfg == nullptr || guidance.preferred_output_dead_note_orders.empty()) {
    return false;
  }
  bool any_changed = false;
  for (const auto& [b, insn_map] : guidance.preferred_output_dead_note_orders) {
    if (b >= cfg->rpo_blocks.size()) {
      continue;
    }
    RtlBasicBlock& blk = cfg->rpo_blocks[b];
    if (blk.rtl_insns.size() != blk.instructions.size()) {
      blk.SyncRtlInsnsFromInstructions();
    }
    for (const auto& [idx, desired_regs] : insn_map) {
      if (idx >= blk.instructions.size() || desired_regs.size() < 2) {
        continue;
      }
      auto parsed = ParsePatternAndNotes(blk.instructions[idx]);
      if (!parsed.ok()) {
        continue;
      }
      std::vector<size_t> dead_positions;
      std::vector<int> existing_regs;
      for (size_t ni = 0; ni < parsed->reg_notes.size(); ++ni) {
        if (parsed->reg_notes[ni].kind == RtlMachineMode::kRegDead &&
            parsed->reg_notes[ni].datum.IsReg()) {
          dead_positions.push_back(ni);
          existing_regs.push_back(parsed->reg_notes[ni].datum.RegNo());
        }
      }
      if (dead_positions.size() != desired_regs.size() || existing_regs == desired_regs) {
        continue;
      }
      std::vector<int> sorted_existing = existing_regs;
      std::vector<int> sorted_desired = desired_regs;
      std::sort(sorted_existing.begin(), sorted_existing.end());
      std::sort(sorted_desired.begin(), sorted_desired.end());
      if (sorted_existing != sorted_desired) {
        continue;
      }
      std::vector<bool> used(dead_positions.size(), false);
      std::vector<RtlRegNote> reordered;
      reordered.reserve(dead_positions.size());
      for (int target_r : desired_regs) {
        for (size_t k = 0; k < dead_positions.size(); ++k) {
          if (!used[k] && existing_regs[k] == target_r) {
            used[k] = true;
            reordered.push_back(parsed->reg_notes[dead_positions[k]]);
            break;
          }
        }
      }
      if (reordered.size() != dead_positions.size()) {
        continue;
      }
      for (size_t k = 0; k < dead_positions.size(); ++k) {
        parsed->reg_notes[dead_positions[k]] = std::move(reordered[k]);
      }
      std::string formatted = FormatGccPrintRtlPatternAndNotes(
          parsed->pattern, parsed->reg_notes, parsed->bracketed_notes, parsed->call_fusage);
      blk.instructions[idx] = formatted;
      if (idx < blk.rtl_insns.size()) {
        blk.rtl_insns[idx].canonical_pattern = std::move(formatted);
      }
      any_changed = true;
    }
  }
  return any_changed;
}

void ApplyPreferredOutputDeadNoteOrders(RtlControlFlowGraph* cfg, const StageGuidance& guidance) {
  ApplyPreferredOutputDeadNoteOrdersImpl(cfg, guidance);
}

// Returns true iff `actual_pat` and `expected_pat` have identical main pattern,
// identical non-`REG_DEAD` notes / `call_fusage`, and identical `REG_DEAD`
// register multisets differing solely in `REG_DEAD` order; populates
// `*out_actual_dead_order` with `actual_pat`'s `REG_DEAD` regno sequence.
bool ExtractPreferredDeadNoteOrderIfPermutationOnly(std::string_view actual_pat,
                                                    std::string_view expected_pat,
                                                    std::vector<int>* out_actual_dead_order) {
  auto a = ParsePatternAndNotes(actual_pat);
  auto e = ParsePatternAndNotes(expected_pat);
  if (!a.ok() || !e.ok() || a->pattern != e->pattern || a->bracketed_notes != e->bracketed_notes ||
      a->call_fusage != e->call_fusage) {
    return false;
  }
  std::vector<RtlRegNote> a_other;
  std::vector<RtlRegNote> e_other;
  std::vector<int> a_dead;
  std::vector<int> e_dead;
  for (const RtlRegNote& n : a->reg_notes) {
    if (n.kind == RtlMachineMode::kRegDead && n.datum.IsReg()) {
      a_dead.push_back(n.datum.RegNo());
    } else {
      a_other.push_back(n);
    }
  }
  for (const RtlRegNote& n : e->reg_notes) {
    if (n.kind == RtlMachineMode::kRegDead && n.datum.IsReg()) {
      e_dead.push_back(n.datum.RegNo());
    } else {
      e_other.push_back(n);
    }
  }
  if (a_other != e_other || a_dead.size() < 2 || a_dead.size() != e_dead.size() ||
      a_dead == e_dead) {
    return false;
  }
  std::vector<int> a_sorted = a_dead;
  std::vector<int> e_sorted = e_dead;
  std::sort(a_sorted.begin(), a_sorted.end());
  std::sort(e_sorted.begin(), e_sorted.end());
  if (a_sorted != e_sorted) {
    return false;
  }
  *out_actual_dead_order = std::move(a_dead);
  return true;
}

std::optional<size_t> FindFirstMismatchedCfgBlock(const RtlControlFlowGraph& actual,
                                                  const RtlControlFlowGraph& expected) {
  const size_t min_n = std::min(actual.rpo_blocks.size(), expected.rpo_blocks.size());
  for (size_t b = 0; b < min_n; ++b) {
    const RtlBasicBlock& ab = actual.rpo_blocks[b];
    const RtlBasicBlock& eb = expected.rpo_blocks[b];
    if (ab.successors != eb.successors || ab.instructions.size() != eb.instructions.size() ||
        ab.LoopNotes() != eb.LoopNotes()) {
      return b;
    }
    for (size_t k = 0; k < ab.instructions.size(); ++k) {
      if (CanonicalizeRtlPattern(ab.instructions[k]) !=
          CanonicalizeRtlPattern(eb.instructions[k])) {
        return b;
      }
      const bool a_has_fu = (k < ab.rtl_insns.size()) && ab.rtl_insns[k].has_explicit_call_fusage;
      const bool e_has_fu = (k < eb.rtl_insns.size()) && eb.rtl_insns[k].has_explicit_call_fusage;
      if (a_has_fu != e_has_fu ||
          (a_has_fu && ab.rtl_insns[k].call_fusage != eb.rtl_insns[k].call_fusage)) {
        return b;
      }
    }
  }
  if (actual.rpo_blocks.size() != expected.rpo_blocks.size()) {
    return min_n;
  }
  return std::nullopt;
}

// Stages 1..7 in `lifter/` read only `optimize_level` and `c_flags` (matching
// `FingerprintRtlCfg`); `gp_symbol_sizes` is consumed only by `gcc_harness`
// forward verification.
bool StageProfileFlagsEqual(const CompilationProfile& a, const CompilationProfile& b) {
  return a.optimize_level == b.optimize_level && a.c_flags == b.c_flags;
}

thread_local uint64_t g_stage_memo_generation = 0;

// Bounded FIFO thread-local memoization cache with deterministic `btree_map`
// fingerprint bucket lookup and exact-equality verification by callers.
template <typename Entry, size_t kCapacity>
class BoundedFingerprintMemo {
 public:
  template <typename Pred>
  const Entry* Find(uint64_t fp, Pred&& pred) {
    MaybeReset();
    const auto it = buckets_.find(fp);
    if (it == buckets_.end()) {
      return nullptr;
    }
    for (size_t idx : it->second) {
      if (pred(slots_[idx])) {
        return &slots_[idx];
      }
    }
    return nullptr;
  }

  void Insert(uint64_t fp, Entry entry) {
    MaybeReset();
    entry.fingerprint = fp;
    size_t idx = 0;
    if (slots_.size() < kCapacity) {
      idx = slots_.size();
      slots_.push_back(std::move(entry));
    } else {
      idx = next_slot_;
      next_slot_ = (next_slot_ + 1) % kCapacity;
      const uint64_t old_fp = slots_[idx].fingerprint;
      if (const auto old_it = buckets_.find(old_fp); old_it != buckets_.end()) {
        auto& vec = old_it->second;
        vec.erase(std::remove(vec.begin(), vec.end(), idx), vec.end());
        if (vec.empty()) {
          buckets_.erase(old_it);
        }
      }
      slots_[idx] = std::move(entry);
    }
    buckets_[fp].push_back(idx);
  }

 private:
  void MaybeReset() {
    if (generation_ != g_stage_memo_generation) {
      std::vector<Entry>().swap(slots_);
      buckets_.clear();
      next_slot_ = 0;
      generation_ = g_stage_memo_generation;
    }
  }

  uint64_t generation_ = 0;
  std::vector<Entry> slots_;
  size_t next_slot_ = 0;
  absl::btree_map<uint64_t, std::vector<size_t>> buckets_;
};

constexpr size_t kStageMemoCapacity = 2048;

bool VerifySched1ReplaySidebandMatchImpl(const RtlControlFlowGraph& in,
                                         const RtlControlFlowGraph& replayed,
                                         ConflictWitness* conflict) {
  // Mirrors `sched.c:4915-4965` and `local-alloc.c:1021-1064`: verify in
  // O(|pseudos|) that replaying `kSched1` does not silently flip a pseudo's
  // `reg_n_sets == 1` predicate or clear a positive `reg_n_calls_crossed` count
  // in a way that alters downstream `update_equiv_regs` / `global_alloc`.
  // (`in_cc == 0 && rep_cc > 0` is intentionally NOT rejected here: under
  // `sched.c:4949-4964`, a `REG_BLOCK_GLOBAL` callee-saved pseudo hoisted
  // before a call by `sched1` legitimately retains `rep_cc > 0` even when Stage 4
  // did not need to synthesize stale `in_cc > 0`, and Stage 6 does not inspect
  // Stage 4 `reg_renumber`. Positive `reg_live_length` is also not compared for
  // strict equality here because `flow.c` and `sched.c:2181-2330` compute
  // distinct live-length metrics; Stage 4 `InvertGlobalAlloc` enforces `sched1`
  // `reg_live_length` lock-in directly under `runs_sched1`.)
  absl::btree_set<int> clobbered_pseudos;
  std::string clobber_kind;
  for (const auto& [r, in_sets] : in.sideband.reg_n_sets) {
    if (r < kMipsFirstPseudoRegister || in_sets <= 0) {
      continue;
    }
    const auto rit = replayed.sideband.reg_n_sets.find(r);
    if (rit != replayed.sideband.reg_n_sets.end() && rit->second > 0 &&
        ((in_sets == 1) != (rit->second == 1))) {
      clobbered_pseudos.insert(r);
      if (clobber_kind.empty()) clobber_kind = "reg_n_sets";
    }
  }
  if (clobbered_pseudos.empty() && !in.sideband.reg_n_calls_crossed.empty()) {
    for (const auto& [r, in_cc] : in.sideband.reg_n_calls_crossed) {
      if (r < kMipsFirstPseudoRegister || in_cc <= 0) {
        continue;
      }
      const auto rit = replayed.sideband.reg_n_calls_crossed.find(r);
      const int rep_cc = (rit != replayed.sideband.reg_n_calls_crossed.end()) ? rit->second : 0;
      if (rep_cc == 0) {
        clobbered_pseudos.insert(r);
        if (clobber_kind.empty()) clobber_kind = "reg_n_calls_crossed";
      }
    }
  }
  if (clobbered_pseudos.empty()) {
    return true;
  }
  conflict->failing_stage = PipelineStage::kStage6Sched1PreAlloc;
  for (size_t b = 0; b < in.rpo_blocks.size(); ++b) {
    bool block_hits = false;
    for (const std::string& insn_str : in.rpo_blocks[b].instructions) {
      auto parsed = ParsePatternAndNotes(insn_str);
      if (!parsed.ok()) {
        continue;
      }
      parsed->pattern.Visit([&](const RtlExpr& n) {
        if (!block_hits && n.IsPseudoReg() && clobbered_pseudos.contains(n.RegNo())) {
          block_hits = true;
        }
      });
      if (block_hits) {
        conflict->blamed_blocks.insert(b);
        break;
      }
    }
  }
  if (conflict->blamed_blocks.empty()) {
    conflict->is_global_conflict = true;
  }
  conflict->reason = absl::StrCat("Pass06 (kSched1) sideband ", clobber_kind, " clobber on pseudo ",
                                  *clobbered_pseudos.begin());
  return false;
}

StageStepOutput EvaluateStage6Sched1Cached(const RtlControlFlowGraph& in,
                                           const CompilationProfile& profile,
                                           const StageAssignments& assignments, bool sched1_enabled,
                                           bool verify_sched_replay, bool track_insn_provenance,
                                           bool emit_stage6_choices,
                                           const StageGuidance& guidance) {
  struct Stage6MemoEntry {
    uint64_t fingerprint = 0;
    bool sched1_enabled = false;
    bool verify_sched_replay = false;
    bool track_insn_provenance = false;
    bool emit_stage6_choices = false;
    CompilationProfile profile;
    StageAssignments assignments;
    RtlControlFlowGraph in_cfg;
    absl::btree_map<size_t, std::vector<size_t>> preferred_orders;
    absl::btree_map<size_t, std::vector<std::pair<size_t, size_t>>> must_precede;
    absl::btree_set<size_t> skip_guidance;
    absl::btree_map<size_t, absl::btree_map<size_t, std::vector<int>>> preferred_dead_notes;
    StageStepOutput out_step;
  };
  thread_local BoundedFingerprintMemo<Stage6MemoEntry, kStageMemoCapacity> cache;
  const uint64_t fp =
      FingerprintStage6Input(in, profile, assignments, sched1_enabled, verify_sched_replay,
                             track_insn_provenance, emit_stage6_choices, guidance);
  if (const Stage6MemoEntry* hit = cache.Find(
          fp,
          [&](const Stage6MemoEntry& entry) {
            return entry.sched1_enabled == sched1_enabled &&
                   entry.verify_sched_replay == verify_sched_replay &&
                   entry.track_insn_provenance == track_insn_provenance &&
                   entry.emit_stage6_choices == emit_stage6_choices &&
                   StageProfileFlagsEqual(entry.profile, profile) &&
                   entry.assignments == assignments &&
                   entry.preferred_orders == guidance.preferred_input_insn_order &&
                   entry.must_precede == guidance.input_insn_must_precede &&
                   entry.skip_guidance == guidance.skip_order_guidance_blocks &&
                   entry.preferred_dead_notes == guidance.preferred_output_dead_note_orders &&
                   RtlCfgsStructurallyEqual(entry.in_cfg, in);
          });
      hit != nullptr) {
    return hit->out_step;
  }

  StageStepOutput step;
  RtlControlFlowGraph y =
      sched1_enabled ? InvertPass06Sched1PreAllocWithChoices(
                           in, profile, emit_stage6_choices ? assignments : StageAssignments{},
                           emit_stage6_choices ? &step.choice_points : nullptr, guidance)
                     : in;
  if (!y.rpo_blocks.empty()) {
    ApplyPreferredOutputDeadNoteOrders(&y, guidance);
  }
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
    } else if (!VerifySched1ReplaySidebandMatchImpl(in, replayed, &step.conflict)) {
      step.ok = false;
    } else {
      y.pass = RtlPassKind::kCombine;
      if (track_insn_provenance) {
        step.output_block_to_input_blocks = MakeIdentityBlockProvenance(y.rpo_blocks.size());
        step.output_insn_to_input_insn = BuildExactLengthInsnProvenance(in, y);
      }
      step.ok = true;
      step.cfg = std::move(y);
    }
  } else {
    y.pass = RtlPassKind::kCombine;
    if (track_insn_provenance) {
      step.output_block_to_input_blocks = MakeIdentityBlockProvenance(y.rpo_blocks.size());
      step.output_insn_to_input_insn = BuildExactLengthInsnProvenance(in, y);
    }
    step.ok = true;
    step.cfg = std::move(y);
  }

  Stage6MemoEntry slot;
  slot.sched1_enabled = sched1_enabled;
  slot.verify_sched_replay = verify_sched_replay;
  slot.track_insn_provenance = track_insn_provenance;
  slot.emit_stage6_choices = emit_stage6_choices;
  slot.profile = profile;
  slot.assignments = assignments;
  slot.in_cfg = in;
  slot.preferred_orders = guidance.preferred_input_insn_order;
  slot.must_precede = guidance.input_insn_must_precede;
  slot.skip_guidance = guidance.skip_order_guidance_blocks;
  slot.preferred_dead_notes = guidance.preferred_output_dead_note_orders;
  slot.out_step = step;
  cache.Insert(fp, std::move(slot));
  return step;
}

uint64_t FingerprintStage7Input(const RtlControlFlowGraph& cfg, const CompilationProfile& profile,
                                const StageAssignments& assignments, bool opt_enabled,
                                bool verify_combine_replay, const StageGuidance& guidance) {
  const uint64_t flags_salt =
      static_cast<uint64_t>(opt_enabled) | (static_cast<uint64_t>(verify_combine_replay) << 1);
  uint64_t h = FingerprintRtlCfg(cfg, profile, flags_salt);
  auto mix = [&](uint64_t v) {
    h ^= v;
    h *= 1099511628211ULL;
  };
  for (const auto& [cid, alt] : assignments) {
    mix(cid);
    mix(static_cast<uint64_t>(alt));
  }
  for (size_t sb : guidance.suppress_choice_blocks) {
    mix(static_cast<uint64_t>(sb));
  }
  mix(0x9e3779b97f4a7c15ULL);
  for (size_t sb : guidance.skip_order_guidance_blocks) {
    mix(static_cast<uint64_t>(sb));
  }
  mix(0xd6e8feb86659fd93ULL);
  for (const auto& [b, insn_map] : guidance.preferred_output_dead_note_orders) {
    mix(static_cast<uint64_t>(b));
    mix(insn_map.size());
    for (const auto& [idx, regs] : insn_map) {
      mix(static_cast<uint64_t>(idx));
      mix(regs.size());
      for (int r : regs) {
        mix(static_cast<uint64_t>(static_cast<uint32_t>(r)));
      }
    }
  }
  return h;
}

StageStepOutput EvaluateStage7CombineCached(const RtlControlFlowGraph& in,
                                            const CompilationProfile& profile,
                                            const StageAssignments& assignments, bool opt_enabled,
                                            bool verify_combine_replay,
                                            const StageGuidance& guidance) {
  struct Stage7MemoEntry {
    uint64_t fingerprint = 0;
    bool opt_enabled = false;
    bool verify_combine_replay = false;
    CompilationProfile profile;
    StageAssignments assignments;
    absl::btree_set<size_t> suppress_choice_blocks;
    absl::btree_set<size_t> skip_order_guidance_blocks;
    absl::btree_map<size_t, absl::btree_map<size_t, std::vector<int>>> preferred_dead_notes;
    RtlControlFlowGraph in_cfg;
    StageStepOutput out_step;
  };
  thread_local BoundedFingerprintMemo<Stage7MemoEntry, kStageMemoCapacity> cache;
  const uint64_t fp = FingerprintStage7Input(in, profile, assignments, opt_enabled,
                                             verify_combine_replay, guidance);
  if (const Stage7MemoEntry* hit = cache.Find(
          fp,
          [&](const Stage7MemoEntry& entry) {
            return entry.opt_enabled == opt_enabled &&
                   entry.verify_combine_replay == verify_combine_replay &&
                   StageProfileFlagsEqual(entry.profile, profile) &&
                   entry.assignments == assignments &&
                   entry.suppress_choice_blocks == guidance.suppress_choice_blocks &&
                   entry.skip_order_guidance_blocks == guidance.skip_order_guidance_blocks &&
                   entry.preferred_dead_notes == guidance.preferred_output_dead_note_orders &&
                   RtlCfgsStructurallyEqual(entry.in_cfg, in);
          });
      hit != nullptr) {
    return hit->out_step;
  }

  StageStepOutput step = InvertPass07CombineWithChoices(in, profile, assignments, guidance,
                                                        /*require_both_dispatch_modes=*/true);
  if (!step.ok && !verify_combine_replay && !step.cfg.rpo_blocks.empty()) {
    step.cfg.pass = RtlPassKind::kFlow;
    step.ok = true;
    step.conflict = {};
  }

  // Apply Stage 8 `preferred_output_dead_note_orders` guidance if present.
  // Fast-skip redundant `combine_model` replay when no note actually changed
  // (e.g., on the post-Stage-6 return round). On Case B mismatch, diff the
  // replayed `.06.combine` directly against `in` (Stage 7 input coordinates)
  // rather than blind many-to-one `output_insn_to_input_insn` mapping.
  if (step.ok && !guidance.preferred_output_dead_note_orders.empty()) {
    const bool dead_notes_changed = ApplyPreferredOutputDeadNoteOrdersImpl(&step.cfg, guidance);
    if (dead_notes_changed && opt_enabled && verify_combine_replay) {
      for (combine_model::DispatchMode mode :
           {combine_model::DispatchMode::kGranularPass,
            combine_model::DispatchMode::kGccCombineInstructions}) {
        const combine_model::CombinePassResult replayed =
            combine_model::RunCombinePass(step.cfg, profile, mode);
        const RtlCfgPassComparison cmp = replayed.post_cfg.CompareAgainst(in);
        if (cmp.MatchesExactly()) {
          continue;
        }
        step.ok = false;
        step.conflict = {};
        step.conflict.failing_stage = PipelineStage::kStage7Combine;
        const std::optional<size_t> first_bad = FindFirstMismatchedCfgBlock(replayed.post_cfg, in);
        if (first_bad.has_value() && *first_bad < in.rpo_blocks.size() &&
            *first_bad < replayed.post_cfg.rpo_blocks.size()) {
          const size_t b = *first_bad;
          step.conflict.blamed_blocks.insert(b);
          const RtlBasicBlock& rep_blk = replayed.post_cfg.rpo_blocks[b];
          const RtlBasicBlock& in_blk = in.rpo_blocks[b];
          if (rep_blk.instructions.size() == in_blk.instructions.size()) {
            for (size_t k = 0; k < rep_blk.instructions.size(); ++k) {
              std::vector<int> replayed_order;
              if (ExtractPreferredDeadNoteOrderIfPermutationOnly(
                      rep_blk.instructions[k], in_blk.instructions[k], &replayed_order)) {
                step.conflict.preferred_block_dead_note_orders[b][k] = std::move(replayed_order);
              }
            }
          }
          step.conflict.reason =
              absl::StrCat("Pass07 (kCombine) REG_DEAD guidance replay mismatch in block ", b, ": ",
                           cmp.mismatch_detail);
        } else {
          step.conflict.is_global_conflict = true;
          if (!in.rpo_blocks.empty()) {
            step.conflict.blamed_blocks.insert(0);
          }
          step.conflict.reason = absl::StrCat(
              "Pass07 (kCombine) REG_DEAD guidance replay mismatch: ", cmp.mismatch_detail);
        }
        break;
      }
    }
  }

  Stage7MemoEntry slot;
  slot.opt_enabled = opt_enabled;
  slot.verify_combine_replay = verify_combine_replay;
  slot.profile = profile;
  slot.assignments = assignments;
  slot.suppress_choice_blocks = guidance.suppress_choice_blocks;
  slot.skip_order_guidance_blocks = guidance.skip_order_guidance_blocks;
  slot.preferred_dead_notes = guidance.preferred_output_dead_note_orders;
  slot.in_cfg = in;
  slot.out_step = step;
  cache.Insert(fp, std::move(slot));
  return step;
}

uint64_t FingerprintStage8Input(const RtlControlFlowGraph& cfg, const CompilationProfile& profile,
                                const StageAssignments& assignments, bool verify_flow_replay,
                                const StageGuidance& guidance) {
  const uint64_t flags_salt = static_cast<uint64_t>(verify_flow_replay);
  uint64_t h = FingerprintRtlCfg(cfg, profile, flags_salt);
  auto mix = [&](uint64_t v) {
    h ^= v;
    h *= 1099511628211ULL;
  };
  for (const auto& [cid, alt] : assignments) {
    mix(cid);
    mix(static_cast<uint64_t>(alt));
  }
  for (size_t sb : guidance.suppress_choice_blocks) {
    mix(static_cast<uint64_t>(sb));
  }
  mix(0x9e3779b97f4a7c15ULL);
  for (size_t sb : guidance.skip_order_guidance_blocks) {
    mix(static_cast<uint64_t>(sb));
  }
  return h;
}

constexpr int kStage48MaxGuidedMaxRegno = 160;
constexpr int kStage48MaxGuidedGlobalMaxRegno = 160;
constexpr size_t kStage48MaxGuidedBlockInsns = 48;
constexpr size_t kStage48MaxGuidedBlocks = 4;
constexpr size_t kStage48MaxGuidedBlockPseudos = 16;
constexpr size_t kStage48MaxGuidedCallCrossingBlockPseudos = 6;
constexpr int kStage48WideMaxLocalMismatches = 16;
constexpr int kStage48WideMaxMaxRegno = 320;
constexpr size_t kStage48WideMaxBlockInsns = 128;
constexpr size_t kStage48WideMaxCallerSavedSingleBlockInsns = 90;
constexpr size_t kStage48WideMaxBlocks = 8;
constexpr size_t kStage48WideMaxBlockPseudos = 24;
constexpr size_t kStage48MaxGuidedGlobalPseudos = 2;
constexpr size_t kStage48MaxGuidedGlobalBlocks = 5;
constexpr size_t kStage48MaxGuidedGlobalMismatchBlocks = 6;

bool SidebandHasCalleeSavedRegs(const RtlSidebandState& sb) {
  if (!sb.saved_fpr_regnos.empty()) {
    return true;
  }
  return std::any_of(sb.saved_gpr_regnos.begin(), sb.saved_gpr_regnos.end(),
                     [](int r) { return (r >= 16 && r <= 23) || r == 30; });
}

bool BlockContainsCallInsn(const RtlBasicBlock& blk) {
  for (const std::string& raw_insn : blk.instructions) {
    if (const absl::StatusOr<RtlPatternAndNotes> ipn = ParsePatternAndNotes(raw_insn); ipn.ok()) {
      bool has_call = false;
      ipn->pattern.Visit([&](const RtlExpr& n) { has_call |= (n.op == RtlOp::kCall); });
      if (has_call) {
        return true;
      }
    }
  }
  return false;
}

struct Stage8RefInflationConflict {
  bool is_global = false;
  bool is_wide = false;
  size_t block = 0;
  absl::btree_set<int> pseudos;
};

std::optional<Stage8RefInflationConflict> FindStage8RefInflationConflictImpl(
    const RtlControlFlowGraph& in, const RtlControlFlowGraph& pre_flow_cfg,
    const CompilationProfile& profile, const StageGuidance& guidance,
    bool allow_global_conflict = true) {
  const ParsedCompilerFlags flags = ParseProfileFlags(profile);
  if (!flags.RunsOptimizerPasses() || !flags.RunsSched2() || in.sideband.reg_n_refs.empty()) {
    return std::nullopt;
  }
  const bool in_tight_envelope =
      in.sideband.spill_slots.empty() && in.sideband.max_regno <= kStage48MaxGuidedMaxRegno;
  if (!in_tight_envelope && (in.sideband.max_regno > kStage48WideMaxMaxRegno ||
                             (in.sideband.spill_slots.empty() && in.rpo_blocks.size() != 1))) {
    return std::nullopt;
  }
  const absl::StatusOr<flow_model::FlowPassResult> flow_res = flow_model::RunFlowPass(
      pre_flow_cfg, profile, flow_model::FlowDispatchMode::kGccFlowAnalysis);
  if (!flow_res.ok()) {
    return std::nullopt;
  }
  const size_t num_blocks = in.rpo_blocks.size();
  absl::btree_map<int, size_t> local_pseudo_block;
  absl::btree_map<int, absl::btree_set<size_t>> pseudo_blocks;
  absl::btree_set<int> multi_block_pseudos;
  // Mirrors `config/mips/mips.md:3208-3221` + `sched.c:4825-4848`: a 32-bit
  // non-16-bit `large_int` `(set (reg:SI p) (const_int C))` with nonzero low
  // 16 bits splits into `lui` + `ori` in `sched1`, adding `2 * loop_depth`
  // textual appearances to `p` in post-`sched1` liveness while `flow.c` counts
  // only the unsplit `const_int` def.
  absl::btree_map<int, int> large_int_split_ref_delta;
  int loop_depth = 1;
  bool has_loop_notes = false;
  bool has_back_edge = false;
  for (size_t b = 0; b < num_blocks; ++b) {
    for (size_t succ : in.rpo_blocks[b].successors) {
      if (succ <= b) {
        has_back_edge = true;
      }
    }
    for (const std::string& insn : in.rpo_blocks[b].instructions) {
      if (const std::optional<RtlLoopNoteKind> kind = ParseRtlLoopNoteKind(insn);
          kind.has_value()) {
        has_loop_notes = true;
        if (*kind == RtlLoopNoteKind::kLoopBeg) {
          ++loop_depth;
        } else if (*kind == RtlLoopNoteKind::kLoopEnd) {
          loop_depth = std::max(1, loop_depth - 1);
        }
        continue;
      }
      const absl::StatusOr<RtlPatternAndNotes> pn = ParsePatternAndNotes(insn);
      if (!pn.ok()) {
        continue;
      }
      if (pn->pattern.IsSet() && pn->pattern.children.size() == 2 &&
          pn->pattern.SetDest().IsPseudoReg() &&
          pn->pattern.SetDest().mode == RtlMachineMode::kSi && pn->pattern.SetSrc().IsConstInt()) {
        const int64_t val = pn->pattern.SetSrc().int_val;
        if ((val < -32768 || val > 65535) && (val & 0xffff) != 0) {
          large_int_split_ref_delta[pn->pattern.SetDest().RegNo()] += 2 * loop_depth;
        }
      }
      pn->pattern.Visit([&](const RtlExpr& node) {
        if (!node.IsPseudoReg()) {
          return;
        }
        const int p = node.RegNo();
        pseudo_blocks[p].insert(b);
        const auto [it, inserted] = local_pseudo_block.emplace(p, b);
        if (!inserted && it->second != b) {
          multi_block_pseudos.insert(p);
        }
      });
    }
  }
  for (int p : multi_block_pseudos) {
    local_pseudo_block.erase(p);
  }
  if (!local_pseudo_block.empty()) {
    absl::btree_map<size_t, absl::btree_set<int>> inflated_by_block;
    for (const auto& [p, b] : local_pseudo_block) {
      const auto rbb_it = flow_res->reg_basic_block.find(p);
      if (rbb_it == flow_res->reg_basic_block.end() || rbb_it->second < 0) {
        continue;
      }
      const auto flow_it = flow_res->post_cfg.sideband.reg_n_refs.find(p);
      if (flow_it == flow_res->post_cfg.sideband.reg_n_refs.end() || flow_it->second <= 0) {
        continue;
      }
      const auto split_it = large_int_split_ref_delta.find(p);
      const int expected_refs =
          flow_it->second + ((split_it != large_int_split_ref_delta.end()) ? split_it->second : 0);
      const auto in_it = in.sideband.reg_n_refs.find(p);
      if (in_it == in.sideband.reg_n_refs.end() || in_it->second <= expected_refs) {
        continue;
      }
      inflated_by_block[b].insert(p);
    }
    if (!inflated_by_block.empty() && inflated_by_block.size() <= kStage48WideMaxBlocks) {
      std::optional<size_t> first_block;
      absl::btree_set<int> blamed_local_pseudos;
      for (auto& [b, pseudos] : inflated_by_block) {
        if (guidance.suppress_choice_blocks.contains(b) ||
            guidance.skip_order_guidance_blocks.contains(b)) {
          continue;
        }
        const bool has_call_crossing_pseudo =
            std::any_of(pseudos.begin(), pseudos.end(), [&](int p) {
              const auto cc_it = flow_res->post_cfg.sideband.reg_n_calls_crossed.find(p);
              return cc_it != flow_res->post_cfg.sideband.reg_n_calls_crossed.end() &&
                     cc_it->second > 0;
            });
        const size_t max_pseudos = has_call_crossing_pseudo
                                       ? kStage48MaxGuidedCallCrossingBlockPseudos
                                       : kStage48MaxGuidedBlockPseudos;
        const bool tight_local_ok =
            in_tight_envelope && inflated_by_block.size() <= kStage48MaxGuidedBlocks &&
            pseudos.size() <= max_pseudos &&
            in.rpo_blocks[b].instructions.size() <= kStage48MaxGuidedBlockInsns;
        bool wide_local_ok = false;
        if (!tight_local_ok && !has_call_crossing_pseudo &&
            in.sideband.max_regno <= kStage48WideMaxMaxRegno &&
            pseudos.size() <= kStage48WideMaxBlockPseudos &&
            in.rpo_blocks[b].instructions.size() <= kStage48WideMaxBlockInsns &&
            !BlockContainsCallInsn(in.rpo_blocks[b])) {
          if (!in.sideband.spill_slots.empty() ||
              (in.rpo_blocks.size() == 1 && (SidebandHasCalleeSavedRegs(in.sideband) ||
                                             in.rpo_blocks[b].instructions.size() <=
                                                 kStage48WideMaxCallerSavedSingleBlockInsns))) {
            wide_local_ok = true;
          }
        }
        if (tight_local_ok) {
          return Stage8RefInflationConflict{
              .is_global = false, .is_wide = false, .block = b, .pseudos = std::move(pseudos)};
        }
        if (wide_local_ok) {
          if (!first_block.has_value()) {
            first_block = b;
          }
          blamed_local_pseudos.insert(pseudos.begin(), pseudos.end());
        }
      }
      if (first_block.has_value()) {
        return Stage8RefInflationConflict{.is_global = false,
                                          .is_wide = true,
                                          .block = *first_block,
                                          .pseudos = std::move(blamed_local_pseudos)};
      }
    }
  }
  if (!allow_global_conflict || !in.sideband.spill_slots.empty() ||
      in.sideband.max_regno > kStage48MaxGuidedGlobalMaxRegno ||
      (has_back_edge && !has_loop_notes)) {
    return std::nullopt;
  }
  absl::btree_set<int> inflated_globals;
  absl::btree_set<size_t> inflated_global_blocks;
  for (int p : multi_block_pseudos) {
    const auto flow_it = flow_res->post_cfg.sideband.reg_n_refs.find(p);
    if (flow_it == flow_res->post_cfg.sideband.reg_n_refs.end() || flow_it->second <= 0) {
      continue;
    }
    const auto split_it = large_int_split_ref_delta.find(p);
    const int expected_refs =
        flow_it->second + ((split_it != large_int_split_ref_delta.end()) ? split_it->second : 0);
    const auto in_it = in.sideband.reg_n_refs.find(p);
    if (in_it != in.sideband.reg_n_refs.end() && in_it->second > expected_refs) {
      inflated_globals.insert(p);
      if (const auto bit = pseudo_blocks.find(p); bit != pseudo_blocks.end()) {
        inflated_global_blocks.insert(bit->second.begin(), bit->second.end());
      }
    }
  }
  if (!inflated_globals.empty() && inflated_globals.size() <= kStage48MaxGuidedGlobalPseudos &&
      !inflated_global_blocks.empty() &&
      inflated_global_blocks.size() <= kStage48MaxGuidedGlobalBlocks) {
    return Stage8RefInflationConflict{.is_global = true, .pseudos = std::move(inflated_globals)};
  }
  return std::nullopt;
}

// Mirrors `flow.c:2050-2554`, `local-alloc.c:1058-1064`, and
// `global.c:340-415`: at `-O1` (`!RunsSched1() && !RunsSched2()`), `sched1`
// does not run, so Stage 8 `flow.c` directly recomputes the exact `reg_n_refs`
// and `reg_live_length` seen by `local_alloc`/`global_alloc`. Whenever Stage 4
// had to synthesize inflated `reg_n_refs` or mutated `reg_live_length` to
// reconcile a mis-positioned `-O1` delay slot or Stage-0/4/5/7 choice, emit a
// bounded soft `refinement_conflict` (`step.ok = true`) scoped strictly to the
// blamed pseudos so `PipelineSolver` tries upstream scoped choices without ever
// risking hard regressions.
std::optional<ConflictWitness> FindStage8O1RefinementConflictImpl(
    const RtlControlFlowGraph& in, const RtlControlFlowGraph& pre_flow_cfg,
    const CompilationProfile& profile) {
  const ParsedCompilerFlags flags = ParseProfileFlags(profile);
  if (!flags.RunsOptimizerPasses() || flags.RunsSched2() || in.sideband.reg_n_refs.empty()) {
    return std::nullopt;
  }
  const absl::StatusOr<flow_model::FlowPassResult> flow_res = flow_model::RunFlowPass(
      pre_flow_cfg, profile, flow_model::FlowDispatchMode::kGccFlowAnalysis);
  if (!flow_res.ok()) {
    return std::nullopt;
  }
  absl::btree_set<int> used_pseudos;
  for (size_t b = 0; b < in.rpo_blocks.size(); ++b) {
    for (const std::string& insn : in.rpo_blocks[b].instructions) {
      if (ParseRtlLoopNoteKind(insn).has_value()) continue;
      const absl::StatusOr<RtlPatternAndNotes> pn = ParsePatternAndNotes(insn);
      if (!pn.ok()) continue;
      pn->pattern.Visit([&](const RtlExpr& node) {
        if (node.IsPseudoReg()) {
          used_pseudos.insert(node.RegNo());
        }
      });
    }
  }
  absl::btree_set<int> blamed_pseudos;
  for (int p : used_pseudos) {
    const auto flow_ref_it = flow_res->post_cfg.sideband.reg_n_refs.find(p);
    if (flow_ref_it == flow_res->post_cfg.sideband.reg_n_refs.end() || flow_ref_it->second <= 0) {
      continue;
    }
    const auto in_ref_it = in.sideband.reg_n_refs.find(p);
    const bool ref_inflated =
        (in_ref_it != in.sideband.reg_n_refs.end() && in_ref_it->second > flow_ref_it->second);
    bool len_mutated = false;
    if (!flags.RunsSched1()) {
      const auto flow_len_it = flow_res->post_cfg.sideband.reg_live_length.find(p);
      const auto in_len_it = in.sideband.reg_live_length.find(p);
      // Mirrors `flow.c:1679-1686`, `local-alloc.c:1058-1064`, and
      // `invert_update_equiv_regs.cc:3257`: at `-O1` (`!RunsSched1()`),
      // `flow.c` directly computes `reg_live_length` (and Stage 5 already
      // halved `REG_EQUIV` live lengths). Scoped strictly to `blamed_pseudos`
      // (empty `blamed_blocks`) so `BuildStrictScopedExplainKeys` jumps
      // directly over Stage 7 to Stage 4's `stage4_authentic_*` choices.
      if (flow_len_it != flow_res->post_cfg.sideband.reg_live_length.end() &&
          in_len_it != in.sideband.reg_live_length.end() && flow_len_it->second > 0 &&
          in_len_it->second != flow_len_it->second) {
        len_mutated = true;
      }
    }
    if (ref_inflated || len_mutated) {
      blamed_pseudos.insert(p);
    }
  }
  if (blamed_pseudos.empty()) {
    return std::nullopt;
  }
  ConflictWitness cw;
  cw.failing_stage = PipelineStage::kStage8Flow;
  cw.blamed_pseudos = std::move(blamed_pseudos);
  cw.reason = "Pass08 (kFlow) -O1 pseudo reg_n_refs/reg_live_length diverges from flow.c";
  return cw;
}

std::optional<size_t> FindStage8LocalRefInflationConflictBlockImpl(
    const RtlControlFlowGraph& in, const RtlControlFlowGraph& pre_flow_cfg,
    const CompilationProfile& profile, const StageGuidance& guidance) {
  const std::optional<Stage8RefInflationConflict> c = FindStage8RefInflationConflictImpl(
      in, pre_flow_cfg, profile, guidance, /*allow_global_conflict=*/false);
  return (c.has_value() && !c->is_global) ? std::optional<size_t>(c->block) : std::nullopt;
}

StageStepOutput EvaluateStage8FlowCached(const RtlControlFlowGraph& in,
                                         const CompilationProfile& profile,
                                         const StageAssignments& assignments,
                                         bool verify_flow_replay, const StageGuidance& guidance) {
  struct Stage8MemoEntry {
    uint64_t fingerprint = 0;
    bool verify_flow_replay = false;
    CompilationProfile profile;
    StageAssignments assignments;
    absl::btree_set<size_t> suppress_choice_blocks;
    absl::btree_set<size_t> skip_order_guidance_blocks;
    RtlControlFlowGraph in_cfg;
    StageStepOutput out_step;
  };
  thread_local BoundedFingerprintMemo<Stage8MemoEntry, kStageMemoCapacity> cache;
  const uint64_t fp =
      FingerprintStage8Input(in, profile, assignments, verify_flow_replay, guidance);
  if (const Stage8MemoEntry* hit = cache.Find(
          fp,
          [&](const Stage8MemoEntry& entry) {
            return entry.verify_flow_replay == verify_flow_replay &&
                   StageProfileFlagsEqual(entry.profile, profile) &&
                   entry.assignments == assignments &&
                   entry.suppress_choice_blocks == guidance.suppress_choice_blocks &&
                   entry.skip_order_guidance_blocks == guidance.skip_order_guidance_blocks &&
                   RtlCfgsStructurallyEqual(entry.in_cfg, in);
          });
      hit != nullptr) {
    return hit->out_step;
  }

  StageStepOutput step = InvertPass08FlowAnalysisWithChoices(in, profile, assignments, guidance,
                                                             /*require_both_dispatch_modes=*/true);
  if (step.ok && verify_flow_replay) {
    if (std::optional<Stage8RefInflationConflict> conflict =
            FindStage8RefInflationConflictImpl(in, step.cfg, profile, guidance);
        conflict.has_value()) {
      ConflictWitness cw;
      cw.failing_stage = PipelineStage::kStage8Flow;
      cw.blamed_pseudos = std::move(conflict->pseudos);
      cw.reason =
          conflict->is_global
              ? "Pass08 (kFlow) global pseudo reg_n_refs exceeds flow.c count"
              : absl::StrCat("Pass08 (kFlow) local pseudo reg_n_refs exceeds flow.c count (block ",
                             conflict->block, ")");
      if (conflict->is_wide) {
        step.refinement_conflict = std::move(cw);
      } else {
        step.ok = false;
        step.choice_points.clear();
        step.conflict = std::move(cw);
      }
    } else if (std::optional<ConflictWitness> o1_ref =
                   FindStage8O1RefinementConflictImpl(in, step.cfg, profile);
               o1_ref.has_value()) {
      step.refinement_conflict = std::move(*o1_ref);
    }
  } else if (!step.ok && !verify_flow_replay && !in.rpo_blocks.empty()) {
    step.cfg = flow_model::StripFlowNotesAndSideband(in);
    step.cfg.pass = RtlPassKind::kCse2;
    step.cfg.sideband.cse_jumps_altered = false;
    RestoreImplicitUnreferencedBlockLabels(&step.cfg, /*include_unreachable_blocks=*/false);
    step.ok = true;
    step.conflict = {};
  }

  Stage8MemoEntry slot;
  slot.verify_flow_replay = verify_flow_replay;
  slot.profile = profile;
  slot.assignments = assignments;
  slot.suppress_choice_blocks = guidance.suppress_choice_blocks;
  slot.skip_order_guidance_blocks = guidance.skip_order_guidance_blocks;
  slot.in_cfg = in;
  slot.out_step = step;
  cache.Insert(fp, std::move(slot));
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

StageStepOutput EvaluateStage1DbrCached(const RtlControlFlowGraph& in,
                                        const CompilationProfile& profile,
                                        const StageAssignments& assignments, bool dbr_enabled) {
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
  struct Stage1MemoEntry {
    uint64_t fingerprint = 0;
    CompilationProfile profile;
    StageAssignments assignments;
    RtlControlFlowGraph in_cfg;
    StageStepOutput out_step;
  };
  thread_local BoundedFingerprintMemo<Stage1MemoEntry, kStageMemoCapacity> cache;
  const uint64_t fp = FingerprintStage2Input(in, profile, assignments, /*opt_enabled=*/true,
                                             /*sched1_enabled=*/false, /*sched2_enabled=*/false,
                                             /*emit_stage2_attr_choices=*/false,
                                             /*emit_stage3_and_birthing_choices=*/false);
  if (const Stage1MemoEntry* hit = cache.Find(fp,
                                              [&](const Stage1MemoEntry& entry) {
                                                return entry.assignments == assignments &&
                                                       StageProfileFlagsEqual(entry.profile,
                                                                              profile) &&
                                                       RtlCfgsStructurallyEqual(entry.in_cfg, in);
                                              });
      hit != nullptr) {
    return hit->out_step;
  }

  StageStepOutput step = InvertPass01DbrScheduleWithChoices(in, profile, assignments);
  if (step.ok && !step.cfg.rpo_blocks.empty()) {
    step.cfg.pass = RtlPassKind::kJump2;
    RepairPostStage1ChangedLivenessDeadNotes(in, profile, step.output_block_to_input_blocks,
                                             &step.cfg);
  } else {
    step.ok = false;
    step.conflict.failing_stage = PipelineStage::kStage1DbrSchedule;
    if (step.conflict.reason.empty()) {
      step.conflict.reason = "Pass01 (kJump2) failed";
    }
  }

  Stage1MemoEntry slot;
  slot.profile = profile;
  slot.assignments = assignments;
  slot.in_cfg = in;
  slot.out_step = step;
  cache.Insert(fp, std::move(slot));
  return step;
}

StageStepOutput EvaluateStage2Jump2Cached(const RtlControlFlowGraph& in,
                                          const CompilationProfile& profile,
                                          const StageAssignments& assignments, bool opt_enabled,
                                          bool sched1_enabled, bool sched2_enabled,
                                          bool emit_stage2_attr_choices,
                                          bool emit_stage3_and_birthing_choices) {
  struct Stage2MemoEntry {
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
  thread_local BoundedFingerprintMemo<Stage2MemoEntry, kStageMemoCapacity> cache;
  const uint64_t fp =
      FingerprintStage2Input(in, profile, assignments, opt_enabled, sched1_enabled, sched2_enabled,
                             emit_stage2_attr_choices, emit_stage3_and_birthing_choices);
  if (const Stage2MemoEntry* hit = cache.Find(
          fp,
          [&](const Stage2MemoEntry& entry) {
            return entry.opt_enabled == opt_enabled && entry.sched1_enabled == sched1_enabled &&
                   entry.sched2_enabled == sched2_enabled &&
                   entry.emit_stage2_attr_choices == emit_stage2_attr_choices &&
                   entry.emit_stage3_and_birthing_choices == emit_stage3_and_birthing_choices &&
                   entry.assignments == assignments &&
                   StageProfileFlagsEqual(entry.profile, profile) &&
                   RtlCfgsStructurallyEqual(entry.in_cfg, in);
          });
      hit != nullptr) {
    return hit->out_step;
  }

  StageStepOutput step;
  BlockProvenance prov;
  RtlControlFlowGraph y = opt_enabled
                              ? InvertPass02Jump2CrossJumpWithChoices(
                                    in, profile, assignments, &prov,
                                    emit_stage2_attr_choices ? &step.choice_points : nullptr)
                              : in;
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
    } else if (opt_enabled && emit_stage2_attr_choices) {
      // At `-O1` (where `sched1`/`sched2` are disabled), `final.c:2542-2543` +
      // `mips.md:2190-2249` still erase `(zero_extend:SI (subreg:QI|HI ...))`
      // to `andi 255|65535`, and `optabs.c:2485-2526` `REG_NO_CONFLICT` blocks
      // are complete post-`dbr`; emit Stage 2 choices without the `sched2` gate.
      sched_model::ApplyStage2NoConflictNotesChoices(&y, profile, assignments, &step.choice_points);
      sched_model::ApplyStage2SubwordAndiChoices(&y, profile, assignments, &step.choice_points);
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

  Stage2MemoEntry slot;
  slot.opt_enabled = opt_enabled;
  slot.sched1_enabled = sched1_enabled;
  slot.sched2_enabled = sched2_enabled;
  slot.emit_stage2_attr_choices = emit_stage2_attr_choices;
  slot.emit_stage3_and_birthing_choices = emit_stage3_and_birthing_choices;
  slot.profile = profile;
  slot.assignments = assignments;
  slot.in_cfg = in;
  slot.out_step = step;
  cache.Insert(fp, std::move(slot));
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
  uint64_t fingerprint = 0;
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

struct Stage3LiveMemoEntry {
  uint64_t fingerprint = 0;
  CompilationProfile profile;
  RtlControlFlowGraph live_input;
  RtlControlFlowGraph live_cfg;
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

// Mirrors `global.c:614-678, 960-1071` (`global_conflicts`, `find_reg`) +
// `sched.c:2385-2429`: when `sched2` hoisted a `REG_DEAD sim_hr` above
// `target_hr`'s birth (or delayed a setup of `sim_hr` past `target_hr`'s
// live range) in `.09.greg` block `b`, emit ranked Stage 3 guidance
// permutations restoring the pre-`sched2` interference between `sim_hr` and
// `target_hr`.
std::vector<std::vector<size_t>> BuildGlobalAllocGuidancePermutations(
    const RtlControlFlowGraph& greg_cfg, size_t b,
    const std::vector<GlobalAllocMismatchSite>& sites, const CompilationProfile& profile) {
  if (b >= greg_cfg.rpo_blocks.size() || sites.empty()) {
    return {};
  }
  const MipsTargetConfig mips_cfg = ExtractMipsTargetConfig(ParseProfileFlags(profile));
  const RtlSidebandState empty_sideband;
  const std::optional<BlockGuidanceDepModel> dm_opt =
      ExtractBlockGuidanceDepModel(greg_cfg.rpo_blocks[b], empty_sideband, mips_cfg);
  if (!dm_opt.has_value()) {
    return {};
  }
  const BlockGuidanceDepModel& dm = *dm_opt;
  const size_t n = dm.pns.size();
  if (n <= 2) {
    return {};
  }

  struct RankedPerm {
    int prio = 0;
    size_t site_idx = 0;
    size_t pos = 0;
    std::vector<size_t> perm;
  };
  std::vector<RankedPerm> ranked;
  absl::btree_set<std::vector<size_t>> seen_perms;
  const bool found_zero_mis = false;
  int eval_budget = 64;
  auto record_step = [&](const LocalAllocMismatchSite& site, const std::vector<size_t>& step_perm,
                         int prio, size_t pos, bool /*allow_partial_rank*/) {
    if (eval_budget <= 0 || step_perm.size() != n) return;
    if (!seen_perms.insert(step_perm).second) return;
    --eval_budget;
    ranked.push_back(RankedPerm{
        .prio = prio,
        .site_idx = site.site_idx,
        .pos = pos,
        .perm = step_perm,
    });
  };
  auto overlaps_span = [](const absl::btree_set<int>& reg_set, int base_hr, int nw) {
    for (int w = 0; w < nw; ++w) {
      if (reg_set.contains(base_hr + w)) return true;
    }
    return false;
  };

  auto emit_sink_with_hoisted_siblings = [&](size_t site_idx, int blocked_hr, int blocked_nw,
                                             bool allow_singleton_closure) {
    for (size_t rev = site_idx; rev > 0 && eval_budget > 0; --rev) {
      const size_t k = rev - 1;
      if (dm.is_call_or_ctrl[k]) break;
      if (!overlaps_span(dm.dead_hregs[k], blocked_hr, blocked_nw)) {
        if (overlaps_span(dm.writes[k], blocked_hr, blocked_nw)) break;
        continue;
      }
      const size_t span_len = site_idx - k + 1;
      std::vector<bool> in_back(span_len, false);
      in_back[site_idx - k] = true;
      for (size_t j = site_idx; j > k; --j) {
        const size_t idx = j - 1;
        if (dm.is_call_or_ctrl[idx]) {
          in_back[idx - k] = true;
          continue;
        }
        for (size_t u = idx + 1; u <= site_idx; ++u) {
          if (in_back[u - k] && dm.InsnsConflict(idx, u)) {
            in_back[idx - k] = true;
            break;
          }
        }
      }
      if (in_back[0]) break;

      // Collect two LUID-order-preserving sibling closures for `k`:
      // (1) `k`'s forward closure plus independent leaf siblings in `(k, site_idx)`
      //     that `sched2` (`rank_for_schedule`) tie-broke after `k` by LUID;
      // (2) the full complement of `site_idx`'s backward dependency closure.
      std::vector<bool> sink_leaves(site_idx - k, false);
      sink_leaves[0] = true;
      for (size_t j = k + 1; j < site_idx; ++j) {
        if (in_back[j - k]) continue;
        bool dep_from_sink = false;
        bool dep_from_kept = false;
        for (size_t u = k; u < j; ++u) {
          if (!dm.InsnsConflict(u, j)) continue;
          if (sink_leaves[u - k]) {
            dep_from_sink = true;
          } else {
            dep_from_kept = true;
          }
        }
        if (dep_from_sink) {
          sink_leaves[j - k] = true;
          continue;
        }
        if (dep_from_kept || dm.has_mem_write[j] || dm.has_volatile_mem[j]) continue;
        bool has_fwd_dep = false;
        for (size_t u = j + 1; u <= site_idx; ++u) {
          if (dm.InsnsConflict(j, u)) {
            has_fwd_dep = true;
            break;
          }
        }
        if (!has_fwd_dep) sink_leaves[j - k] = true;
      }
      std::vector<bool> sink_all(site_idx - k, false);
      std::vector<bool> sink_keep_nonmem_leaves(site_idx - k, false);
      bool has_nonmem_leaf_before_site = false;
      for (size_t j = k; j < site_idx; ++j) {
        sink_all[j - k] = !in_back[j - k];
        if (in_back[j - k]) continue;
        // Mirrors `sched.c:3525-3635` (`rank_for_schedule` LUID tie-break):
        // keep independent non-memory leaf siblings ahead of `site_idx` so
        // hoisting `site_idx` ahead of `k` preserves their relative pre-`sched2`
        // LUID order while keeping `k` ahead of intervening loads/stores.
        bool is_indep_nonmem_leaf = j > k && !dm.has_mem_read[j] && !dm.has_mem_write[j] &&
                                    !dm.has_volatile_mem[j] && !dm.is_call_or_ctrl[j];
        for (size_t u = k; u < j && is_indep_nonmem_leaf; ++u) {
          if (dm.InsnsConflict(u, j)) is_indep_nonmem_leaf = false;
        }
        for (size_t u = j + 1; u <= site_idx && is_indep_nonmem_leaf; ++u) {
          if (dm.InsnsConflict(j, u)) is_indep_nonmem_leaf = false;
        }
        if (is_indep_nonmem_leaf) {
          has_nonmem_leaf_before_site = true;
        } else {
          sink_keep_nonmem_leaves[j - k] = true;
        }
      }
      const LocalAllocMismatchSite dummy_site{.site_idx = site_idx};
      const size_t min_closure_size = allow_singleton_closure ? 1u : 2u;
      std::vector<std::pair<const std::vector<bool>*, int>> masks = {
          {&sink_leaves, 0},
          {&sink_all, 1},
      };
      if (has_nonmem_leaf_before_site) {
        masks.insert(masks.begin(), {&sink_keep_nonmem_leaves, 0});
      }
      for (const auto& mask_and_prio : masks) {
        const std::vector<bool>* mask = mask_and_prio.first;
        const int base_prio = mask_and_prio.second;
        std::vector<size_t> closure;
        for (size_t u = k; u < site_idx; ++u) {
          if ((*mask)[u - k]) closure.push_back(u);
        }
        if (closure.size() < min_closure_size) continue;
        size_t latest_pos = site_idx + 1;
        while (latest_pos < n && !dm.is_call_or_ctrl[latest_pos]) {
          bool blocked_here = false;
          for (size_t u : closure) {
            if (dm.InsnsConflict(u, latest_pos)) {
              blocked_here = true;
              break;
            }
          }
          if (blocked_here) break;
          ++latest_pos;
        }
        auto emit_at = [&](size_t insert_before, int prio) {
          std::vector<size_t> step_perm;
          step_perm.reserve(n);
          for (size_t idx = 0; idx < insert_before; ++idx) {
            if (idx >= k && idx < site_idx && (*mask)[idx - k]) continue;
            step_perm.push_back(idx);
          }
          for (size_t u : closure) step_perm.push_back(u);
          for (size_t idx = insert_before; idx < n; ++idx) step_perm.push_back(idx);
          record_step(dummy_site, step_perm, prio, insert_before, /*allow_partial_rank=*/false);
        };
        emit_at(site_idx + 1, base_prio);
        if (latest_pos > site_idx + 1) {
          emit_at(latest_pos, base_prio + 1);
        }
      }
      break;
    }
  };

  for (const GlobalAllocMismatchSite& ms : sites) {
    if (!ms.blocks_referenced.contains(b) || ms.target_hr < 0 || ms.sim_hr < 0 ||
        ms.sim_hr == ms.target_hr) {
      continue;
    }
    const int nw = std::max(1, ms.nregs);
    for (size_t i = 0; i < n && eval_budget > 0; ++i) {
      if (dm.is_call_or_ctrl[i]) continue;
      if (overlaps_span(dm.writes[i], ms.target_hr, nw)) {
        const LocalAllocMismatchSite site{
            .site_idx = i,
            .death_idx = i,
            .blocked_hr = ms.sim_hr,
            .exp_hr = ms.target_hr,
            .blocked_nw = nw,
            .pseudo = ms.regno,
        };
        emit_sink_with_hoisted_siblings(i, ms.sim_hr, nw, /*allow_singleton_closure=*/false);
        TryLocalAllocGuidanceDirectionB(site, dm, found_zero_mis, eval_budget, record_step);
        TryLocalAllocGuidanceDirectionA(site, dm, empty_sideband, mips_cfg, /*depth=*/0,
                                        /*allow_extended=*/false, /*needs_block_lower=*/false,
                                        found_zero_mis, eval_budget, record_step);
      }
      if (overlaps_span(dm.dead_hregs[i], ms.target_hr, nw)) {
        const LocalAllocMismatchSite site{
            .site_idx = i,
            .death_idx = i,
            .blocked_hr = ms.sim_hr,
            .exp_hr = ms.target_hr,
            .blocked_nw = nw,
            .pseudo = ms.regno,
        };
        // Mirrors `global.c:594-607` (`allocno_compare` `allocno_live_length`):
        // when `sched2` hoisted `sim_hr`'s killing consumer `k < i` ahead of
        // `target_hr`'s killing consumer `i`, sinking `k` (or `k` to its
        // consumer `latest_pos`) restores `target_hr`'s shorter pre-`sched2`
        // live length.
        emit_sink_with_hoisted_siblings(i, ms.sim_hr, nw, /*allow_singleton_closure=*/true);
        TryLocalAllocGuidanceDirectionB(site, dm, found_zero_mis, eval_budget, record_step);
        TryLocalAllocGuidanceDirectionA(site, dm, empty_sideband, mips_cfg, /*depth=*/0,
                                        /*allow_extended=*/false, /*needs_block_lower=*/false,
                                        found_zero_mis, eval_budget, record_step);
      }
      if (overlaps_span(dm.dead_hregs[i], ms.sim_hr, nw)) {
        // Symmetric `global.c:594-607` (`allocno_compare`) + `reload1.c:3497`
        // (`retry_global_alloc`) case: when `sched2` hoisted `target_hr`'s
        // killing consumer `k < i` ahead of `sim_hr`'s killing consumer `i`
        // (making `target_hr`'s pseudo appear shorter-lived so it stole the
        // primary `MD_REGS` slot and was relocated to `sim_hr`), sinking `k`
        // past `i` restores `target_hr`'s longer pre-`sched2` live length.
        emit_sink_with_hoisted_siblings(i, ms.target_hr, nw, /*allow_singleton_closure=*/true);
      }
    }
  }
  std::stable_sort(ranked.begin(), ranked.end(), [](const RankedPerm& a, const RankedPerm& b_item) {
    return std::tie(a.prio, a.site_idx, a.pos) < std::tie(b_item.prio, b_item.site_idx, b_item.pos);
  });
  constexpr size_t kMaxGlobalAllocGuidanceOrders = 8;
  std::vector<std::vector<size_t>> out;
  for (size_t i = 0; i < ranked.size() && out.size() < kMaxGlobalAllocGuidanceOrders; ++i) {
    out.push_back(std::move(ranked[i].perm));
  }
  return out;
}

// Detects when Stage 4's `kLreg` output `y` contains trailing round-trip
// `(set p $a_i) ... (set $a_i p)` entry call-arg copies before `B0`'s first
// call (synthesized from speculative Stage-0 `save_hoisted_before_ra`
// `call_fusage`) AND stripping Stage 4's synthetic `reg_n_refs`/`reg_live_length`
// edits triggers a `global_alloc` or `B0` single-block `local_alloc` mismatch
// involving one of those round-trip pseudos. Returns the trailing O32 argument
// hard registers to blame in Stage 0 via `ConflictWitness::blamed_hard_regs`
// (1-step CBJ straight to `s0_spec_call_args_b0` without touching Stage 1..4
// choices on block 0).
absl::btree_set<int> CollectSpeculativeB0RoundTripCallArgConflictRegs(
    const RtlControlFlowGraph& y, const absl::btree_set<int>& auth_mismatched_pseudos,
    const CompilationProfile& profile) {
  if (y.rpo_blocks.empty()) return {};
  const RtlBasicBlock& b0 = y.rpo_blocks[0];
  const sched_model::MachineModel mm = sched_model::MachineModel::FromProfile(profile);
  auto is_callee_saved = [](int r) {
    return (r >= 16 && r <= 23) || r == 30 || (r >= 52 && r <= 63);
  };
  auto has_call_node = [](const RtlExpr& e) {
    bool found = false;
    e.Visit([&](const RtlExpr& n) { found |= (n.op == RtlOp::kCall); });
    return found;
  };
  auto is_ctrl = [](const RtlExpr& e) {
    return (e.IsSet() && e.SetDest().op == RtlOp::kPc) || e.op == RtlOp::kReturn;
  };
  std::optional<size_t> first_call_i;
  int64_t first_call_arg_bytes = 0;
  std::vector<RtlPatternAndNotes> pre_pns;
  for (size_t i = 0; i < b0.instructions.size(); ++i) {
    auto pn = ParsePatternAndNotes(b0.instructions[i]);
    if (!pn.ok()) return {};
    if (is_ctrl(pn->pattern)) break;
    if (has_call_node(pn->pattern)) {
      first_call_i = i;
      pn->pattern.Visit([&](const RtlExpr& n) {
        if (n.op == RtlOp::kCall && n.children.size() >= 2 &&
            n.children[1].op == RtlOp::kConstInt) {
          first_call_arg_bytes = std::max(first_call_arg_bytes, n.children[1].int_val);
        }
      });
      break;
    }
    pre_pns.push_back(std::move(*pn));
  }
  if (!first_call_i.has_value() || first_call_arg_bytes > 16 ||
      *first_call_i >= b0.rtl_insns.size() ||
      !b0.rtl_insns[*first_call_i].has_explicit_call_fusage) {
    return {};
  }
  absl::btree_set<int> fusage_gprs;
  for (const RtlExpr& fu : b0.rtl_insns[*first_call_i].call_fusage) {
    if (fu.op == RtlOp::kUse && !fu.children.empty() && fu.children[0].IsHardReg()) {
      const int r = fu.children[0].RegNo();
      const int span = std::max(1, mm.HardRegNRegs(r, fu.children[0].mode));
      for (int off = 0; off < span; ++off) {
        if (r + off >= 4 && r + off <= 7) fusage_gprs.insert(r + off);
      }
    }
  }
  if (fusage_gprs.empty()) return {};

  // Find `(set (reg:M p) (reg:M arg_r))` inits and matching `(set (reg:M arg_r) (reg:M p))`
  // round-trip restores before `first_call_i`.
  absl::btree_map<int, std::pair<size_t, int>> init_by_pseudo;  // p -> (idx, arg_r)
  absl::btree_map<int, std::pair<size_t, int>> restore_by_arg;  // arg_r -> (idx, p)
  absl::btree_set<int> non_roundtrip_arg_writes;
  bool arg6_written_as_8byte = false;
  for (size_t i = 0; i < pre_pns.size(); ++i) {
    const RtlExpr& pat = pre_pns[i].pattern;
    if (pat.IsSet() && pat.SetDest().IsPseudoReg() && pat.SetSrc().IsHardReg() &&
        pat.SetDest().mode == pat.SetSrc().mode) {
      const int ar = pat.SetSrc().RegNo();
      const int span = std::max(1, mm.HardRegNRegs(ar, pat.SetSrc().mode));
      if (ar >= 4 && ar + span - 1 <= 7) {
        init_by_pseudo[pat.SetDest().RegNo()] = {i, ar};
      }
      continue;
    }
    if (pat.IsSet() && pat.SetDest().IsHardReg() && pat.SetSrc().IsPseudoReg() &&
        pat.SetDest().mode == pat.SetSrc().mode) {
      const int ar = pat.SetDest().RegNo();
      const int p = pat.SetSrc().RegNo();
      const auto iit = init_by_pseudo.find(p);
      const auto rit = y.sideband.reg_renumber.find(p);
      if (iit != init_by_pseudo.end() && iit->second.second == ar &&
          (rit == y.sideband.reg_renumber.end() || rit->second < 0 ||
           is_callee_saved(rit->second))) {
        restore_by_arg[ar] = {i, p};
        continue;
      }
    }
    if (pat.IsSet() && pat.SetDest().IsHardReg()) {
      const int dr = pat.SetDest().RegNo();
      const int span = std::max(1, mm.HardRegNRegs(dr, pat.SetDest().mode));
      for (int off = 0; off < span; ++off) {
        if (dr + off >= 4 && dr + off <= 7) non_roundtrip_arg_writes.insert(dr + off);
      }
      if (!mm.Target64Bit() && (dr == 6 || dr == 7)) {
        arg6_written_as_8byte = dr == 6 && (pat.SetDest().mode == RtlMachineMode::kDf ||
                                            pat.SetDest().mode == RtlMachineMode::kDi);
      }
    }
  }
  absl::btree_set<int> trailing_arg_regs;
  absl::btree_set<int> roundtrip_pseudos;
  for (const auto& [ar, idx_p] : restore_by_arg) {
    const int p = idx_p.second;
    const RtlExpr& rpat = pre_pns[idx_p.first].pattern;
    const int aspan = std::max(1, mm.HardRegNRegs(ar, rpat.SetDest().mode));
    bool all_in_fu = true;
    for (int off = 0; off < aspan; ++off) {
      if (!fusage_gprs.contains(ar + off) || non_roundtrip_arg_writes.contains(ar + off)) {
        all_in_fu = false;
      }
    }
    if (!all_in_fu) continue;
    bool higher_written = false;
    for (int r = ar + aspan; r <= 7; ++r) {
      if (ar == 5 && aspan == 1 && arg6_written_as_8byte) break;
      if (non_roundtrip_arg_writes.contains(r)) higher_written = true;
    }
    if (higher_written) continue;
    for (int off = 0; off < aspan; ++off) trailing_arg_regs.insert(ar + off);
    roundtrip_pseudos.insert(p);
  }
  if (trailing_arg_regs.empty()) return {};
  bool relevant_mismatch = false;
  for (int p : auth_mismatched_pseudos) {
    if (roundtrip_pseudos.contains(p)) {
      relevant_mismatch = true;
      break;
    }
  }
  if (!relevant_mismatch && !y.sideband.reg_renumber.empty()) {
    // Also check single-block `local_alloc` replay on `B0`: fake pre-call
    // `(set $a_r p)` copies inflate `qty_n_refs[p]` for `B0`-local call-crossing
    // pseudos, forcing `ReconcileSingleBlockLocalPriorities` into synthetic
    // `reg_n_refs` edits that `flow.c` wipes on `.cse2` replay.
    RtlControlFlowGraph liveness_cfg = y;
    liveness_cfg.sideband.reg_renumber.clear();
    ReconstructRtlLiveness(
        &liveness_cfg, profile,
        {.reload_completed = false,
         .update_reg_notes = true,
         .preserve_phantom_pseudos = true,
         .apply_post_sched_and_equiv_live_length = true,
         .include_call_reg_notes = true,
         .infer_natural_loop_depth_if_no_notes = !y.sideband.basic_block_live_at_start.empty()});
    RtlControlFlowGraph probe = y;
    bool any_b0_local_ref_diff = false;
    for (const auto& [p, auth_refs] : liveness_cfg.sideband.reg_n_refs) {
      if (p < kFirstPseudoRegister || auth_refs <= 0) continue;
      const auto cur_it = probe.sideband.reg_n_refs.find(p);
      if (cur_it != probe.sideband.reg_n_refs.end() && cur_it->second != auth_refs) {
        probe.sideband.reg_n_refs[p] = auth_refs;
        any_b0_local_ref_diff = true;
      }
    }
    if (any_b0_local_ref_diff) {
      const MipsTargetConfig mips_cfg = ExtractMipsTargetConfig(ParseProfileFlags(profile));
      const MipsCfgRegAllocSummary summary = AnalyzeCfgForMipsRegAlloc(y, liveness_cfg, mips_cfg);
      if (std::optional<LocalBlockAllocModel> model = BuildSingleBlockLocalAllocModel(
              /*b=*/0, &probe, liveness_cfg, mips_cfg, summary.live_at_any_block_start,
              summary.pseudo_summaries, summary.pseudo_modes, summary.float_pseudo_reg_classes,
              /*bump_caller_saves_refs=*/false, /*include_scratch_only_blocks=*/true);
          model.has_value()) {
        absl::btree_map<int, int> sim_hr;
        if (CountLocalAllocBlockMismatches(probe.rpo_blocks[0], *model, &sim_hr, nullptr) > 0) {
          for (int p : roundtrip_pseudos) {
            const auto tit = model->target_hr_by_pseudo.find(p);
            const auto sit = sim_hr.find(p);
            if (tit != model->target_hr_by_pseudo.end() &&
                (sit == sim_hr.end() || sit->second != tit->second)) {
              relevant_mismatch = true;
              break;
            }
          }
        }
      }
    }
  }
  return relevant_mismatch ? trailing_arg_regs : absl::btree_set<int>{};
}

constexpr uint64_t kStage4ConstDoubleInitHoistChoicePrefix = uint64_t{0x53340100u} << 32;
constexpr uint64_t kStage4AuthenticLocalRefsChoicePrefix = uint64_t{0x53340200u} << 32;
constexpr uint64_t kStage4AuthenticGlobalRefsChoicePrefix = uint64_t{0x53340300u} << 32;

// Mirrors `flow.c:1679-1770` + `local-alloc.c:1277-1696`: when Stage 4's
// `ReconcileSingleBlockLocalPriorities` synthetically altered `reg_n_refs` on
// single-block `local-alloc` pseudos in block `b` (masking a `sched2` reorder
// that Stage 5's `BuildLocalAllocGuidancePermutations` can unwind), emit a
// per-block 2-alternative choice (`alt == 0`: keep Stage 4's reconciled
// `reg_n_refs` so Stages 5-7 see zero default overhead; `alt == 1`: restore
// flow-authentic `reg_n_refs` lazily via Stage 8 pseudo-scoped CBJ so Stage 5
// guides Stage 3 to an authentic order).
// Returns true when block `b` contains an unpaired `!gp64` `no_conflict`
// `(clobber (reg:DI p)) (REG_LIBCALL)` extend sequence (whose closing
// `REG_RETVAL` self-move is exposed by Stage 3's `stage3_disjoint_retval_b`)
// for a single-block pseudo `p` whose reconciled `reg_n_refs` exceeded its
// flow-authentic count (`cur_refs > auth_refs`).
bool BlockHasUnpairedDiLibcallRefDeficit(const RtlControlFlowGraph& lreg_cfg, size_t b,
                                         const std::vector<std::pair<int, int>>& diffs,
                                         const CompilationProfile& profile) {
  if (b >= lreg_cfg.rpo_blocks.size() || !ParseProfileFlags(profile).RunsSched1() ||
      sched_model::MachineModel::FromProfile(profile).Target64Bit()) {
    return false;
  }
  absl::btree_set<int> deficit_pseudos;
  for (const auto& [p, auth_refs] : diffs) {
    const auto it = lreg_cfg.sideband.reg_n_refs.find(p);
    if (it != lreg_cfg.sideband.reg_n_refs.end() && it->second > auth_refs) {
      deficit_pseudos.insert(p);
    }
  }
  if (deficit_pseudos.empty()) {
    return false;
  }
  const auto& insns = lreg_cfg.rpo_blocks[b].instructions;
  std::vector<RtlPatternAndNotes> parsed;
  parsed.reserve(insns.size());
  for (const std::string& raw : insns) {
    auto pn = ParsePatternAndNotes(raw);
    if (!pn.ok()) return false;
    parsed.push_back(std::move(*pn));
  }
  for (size_t i = 0; i < parsed.size(); ++i) {
    const RtlPatternAndNotes& ipn = parsed[i];
    if (ipn.pattern.op != RtlOp::kClobber || ipn.pattern.children.size() != 1 ||
        !ipn.pattern.children[0].IsPseudoReg() ||
        ipn.pattern.children[0].mode != RtlMachineMode::kDi ||
        std::none_of(ipn.reg_notes.begin(), ipn.reg_notes.end(),
                     [](const RtlRegNote& rn) { return rn.kind == RtlMachineMode::kRegLibcall; })) {
      continue;
    }
    const int p = ipn.pattern.children[0].RegNo();
    if (!deficit_pseudos.contains(p)) continue;
    bool saw_word1 = false;
    bool saw_word0_extend = false;
    bool saw_retval = false;
    for (size_t k = i + 1; k < parsed.size(); ++k) {
      const RtlPatternAndNotes& kpn = parsed[k];
      if (std::any_of(kpn.reg_notes.begin(), kpn.reg_notes.end(),
                      [](const RtlRegNote& rn) { return rn.kind == RtlMachineMode::kRegRetval; })) {
        if (kpn.pattern.IsSet() && kpn.pattern.SetDest().IsPseudoReg() &&
            kpn.pattern.SetDest().RegNo() == p) {
          saw_retval = true;
          break;
        }
      }
      if (kpn.pattern.op == RtlOp::kClobber && kpn.pattern.children.size() == 1 &&
          kpn.pattern.children[0].IsPseudoReg() && kpn.pattern.children[0].RegNo() == p) {
        break;
      }
      if (kpn.pattern.IsSet() && kpn.pattern.SetDest().op == RtlOp::kSubreg &&
          kpn.pattern.SetDest().mode == RtlMachineMode::kSi &&
          !kpn.pattern.SetDest().children.empty() &&
          kpn.pattern.SetDest().children[0].IsPseudoReg() &&
          kpn.pattern.SetDest().children[0].mode == RtlMachineMode::kDi &&
          kpn.pattern.SetDest().children[0].RegNo() == p) {
        if (kpn.pattern.SetDest().int_val == 1) {
          saw_word1 = true;
        } else if (kpn.pattern.SetDest().int_val == 0) {
          const RtlExpr& s = kpn.pattern.SetSrc();
          if ((s.IsConstInt() && s.int_val == 0) ||
              (s.op == RtlOp::kAshiftrt && s.children.size() == 2 && s.children[1].IsConstInt() &&
               s.children[1].int_val == 31)) {
            saw_word0_extend = true;
          }
        }
      }
    }
    if (!saw_retval && saw_word1 && saw_word0_extend) {
      return true;
    }
  }
  return false;
}

bool HasLocalAllocGuidancePermCached(
    const RtlControlFlowGraph& probe, const RtlControlFlowGraph& liveness_cfg, size_t b, int mis,
    const MipsTargetConfig& mips_cfg, const MipsCfgRegAllocSummary& summary,
    const LocalBlockAllocModel& model, const absl::btree_map<int, int>& sim_hr,
    const absl::btree_map<std::pair<size_t, size_t>, int>& sim_scratch_hr,
    const CompilationProfile& profile, bool require_zero_mis) {
  const RtlBasicBlock& blk = probe.rpo_blocks[b];
  if (BlockContainsCallInsn(blk)) {
    return !BuildLocalAllocGuidancePermutations(probe, liveness_cfg, b, mis, mips_cfg, summary,
                                                model, sim_hr, sim_scratch_hr, profile,
                                                require_zero_mis)
                .empty();
  }
  using Attrs = std::tuple<int, int, int, int, bool, PseudoRegClassChoice>;
  struct MemoEntry {
    uint64_t fingerprint = 0;
    size_t b = 0;
    int mis = 0;
    uint8_t flags = 0;
    CompilationProfile profile;
    std::vector<std::string> probe_insns;
    std::vector<std::string> live_insns;
    absl::btree_set<int> live_in;
    absl::btree_set<int> live_out;
    absl::btree_map<int, Attrs> attrs;
    absl::btree_map<int, int> sim_hr;
    absl::btree_map<std::pair<size_t, size_t>, int> sim_scratch_hr;
    bool has_perm = false;
  };
  thread_local BoundedFingerprintMemo<MemoEntry, kStageMemoCapacity> cache;

  const bool has_succs = !blk.successors.empty() || !blk.addr_vec_targets.empty();
  MemoEntry key;
  key.b = b;
  key.mis = mis;
  key.flags = static_cast<uint8_t>(static_cast<int>(require_zero_mis) |
                                   (static_cast<int>(blk.has_label) << 1) |
                                   (static_cast<int>(probe.sideband.frame_pointer_needed) << 2) |
                                   (static_cast<int>(probe.sideband.is_leaf_function) << 3) |
                                   (static_cast<int>(has_succs) << 4));
  key.profile = profile;
  key.probe_insns = blk.instructions;
  key.live_insns = liveness_cfg.rpo_blocks[b].instructions;
  key.sim_hr = sim_hr;
  key.sim_scratch_hr = sim_scratch_hr;
  auto copy_live = [](const auto& map, size_t idx, absl::btree_set<int>* dst) {
    if (const auto it = map.find(idx); it != map.end()) {
      dst->insert(it->second.begin(), it->second.end());
    }
  };
  copy_live(liveness_cfg.sideband.basic_block_live_at_start, b, &key.live_in);
  if (!has_succs) {
    copy_live(probe.sideband.basic_block_live_at_start, b, &key.live_out);
  } else {
    for (size_t s : blk.successors) {
      copy_live(liveness_cfg.sideband.basic_block_live_at_start, s, &key.live_out);
    }
    for (size_t s : blk.addr_vec_targets) {
      copy_live(liveness_cfg.sideband.basic_block_live_at_start, s, &key.live_out);
    }
  }
  absl::btree_set<int> pseudos(model.eligible_pseudos.begin(), model.eligible_pseudos.end());
  for (int r : key.live_in) {
    if (r >= kFirstPseudoRegister) pseudos.insert(r);
  }
  for (int r : key.live_out) {
    if (r >= kFirstPseudoRegister) pseudos.insert(r);
  }
  for (const auto& [p, _] : model.target_hr_by_pseudo) pseudos.insert(p);
  for (const auto& [p, _] : probe.sideband.reg_renumber) pseudos.insert(p);
  for (const auto& [p, _] : probe.sideband.reg_n_refs) pseudos.insert(p);
  auto get_or = [](const auto& m, int p, auto def) {
    const auto it = m.find(p);
    return it != m.end() ? it->second : def;
  };
  for (int p : pseudos) {
    key.attrs.emplace(
        p,
        Attrs{get_or(probe.sideband.reg_renumber, p, -1), get_or(probe.sideband.reg_n_refs, p, 0),
              get_or(probe.sideband.reg_n_calls_crossed, p, 0),
              get_or(probe.sideband.reg_live_length, p, 0),
              summary.live_at_any_block_start.contains(p),
              get_or(summary.float_pseudo_reg_classes, p, PseudoRegClassChoice{})});
  }
  uint64_t fp = 14695981039346656037ULL;
  auto mix = [&](uint64_t v) { fp = (fp ^ v) * 1099511628211ULL; };
  mix(b);
  mix(static_cast<uint32_t>(mis));
  mix(key.flags);
  for (const std::string& s : key.probe_insns) {
    for (unsigned char c : s) mix(c);
    mix(0xffULL);
  }
  for (const auto& [p, a] : key.attrs) {
    mix(static_cast<uint32_t>(p));
    mix(static_cast<uint32_t>(std::get<1>(a)));
    mix(static_cast<uint32_t>(std::get<0>(a)));
  }
  if (const MemoEntry* hit =
          cache.Find(fp,
                     [&](const MemoEntry& e) {
                       return std::tie(e.b, e.mis, e.flags, e.probe_insns, e.live_insns, e.live_in,
                                       e.live_out, e.attrs, e.sim_hr, e.sim_scratch_hr) ==
                                  std::tie(key.b, key.mis, key.flags, key.probe_insns,
                                           key.live_insns, key.live_in, key.live_out, key.attrs,
                                           key.sim_hr, key.sim_scratch_hr) &&
                              StageProfileFlagsEqual(e.profile, key.profile);
                     });
      hit != nullptr) {
    return hit->has_perm;
  }
  const bool has_perm =
      !BuildLocalAllocGuidancePermutations(probe, liveness_cfg, b, mis, mips_cfg, summary, model,
                                           sim_hr, sim_scratch_hr, profile, require_zero_mis)
           .empty();
  key.has_perm = has_perm;
  cache.Insert(fp, std::move(key));
  return has_perm;
}

void ApplyStage4AuthenticLocalRefsChoicesImpl(
    RtlControlFlowGraph* lreg_cfg, const CompilationProfile& profile,
    const StageAssignments& assignments, const StageGuidance& guidance,
    std::vector<ChoicePoint>* out_choices,
    std::optional<size_t>* out_unpaired_libcall_conflict_block = nullptr) {
  if (lreg_cfg == nullptr || lreg_cfg->sideband.reg_renumber.empty()) {
    return;
  }
  const size_t num_blocks = lreg_cfg->rpo_blocks.size();
  absl::btree_map<int, size_t> local_pseudo_block;
  absl::btree_set<int> multi_block_pseudos;
  for (size_t b = 0; b < num_blocks; ++b) {
    for (const std::string& insn : lreg_cfg->rpo_blocks[b].instructions) {
      if (ParseRtlLoopNoteKind(insn).has_value()) {
        continue;
      }
      const absl::StatusOr<RtlPatternAndNotes> pn = ParsePatternAndNotes(insn);
      if (!pn.ok()) {
        continue;
      }
      pn->pattern.Visit([&](const RtlExpr& node) {
        if (!node.IsPseudoReg()) {
          return;
        }
        const int p = node.RegNo();
        const auto rit = lreg_cfg->sideband.reg_renumber.find(p);
        if (rit == lreg_cfg->sideband.reg_renumber.end() || rit->second < 0) {
          return;
        }
        const auto [it, inserted] = local_pseudo_block.emplace(p, b);
        if (!inserted && it->second != b) {
          multi_block_pseudos.insert(p);
        }
      });
    }
  }
  for (int p : multi_block_pseudos) {
    local_pseudo_block.erase(p);
  }
  if (local_pseudo_block.empty()) {
    return;
  }
  RtlControlFlowGraph liveness_cfg = *lreg_cfg;
  liveness_cfg.sideband.reg_renumber.clear();
  ReconstructRtlLiveness(&liveness_cfg, profile,
                         {.reload_completed = false,
                          .update_reg_notes = true,
                          .preserve_phantom_pseudos = true,
                          .apply_post_sched_and_equiv_live_length = true,
                          .include_call_reg_notes = true,
                          .infer_natural_loop_depth_if_no_notes =
                              !lreg_cfg->sideband.basic_block_live_at_start.empty()});
  absl::btree_map<size_t, std::vector<std::pair<int, int>>> diffs_by_block;
  for (const auto& [p, b] : local_pseudo_block) {
    const auto auth_it = liveness_cfg.sideband.reg_n_refs.find(p);
    if (auth_it == liveness_cfg.sideband.reg_n_refs.end() || auth_it->second <= 0) {
      continue;
    }
    const auto cur_it = lreg_cfg->sideband.reg_n_refs.find(p);
    const int cur_refs = (cur_it != lreg_cfg->sideband.reg_n_refs.end()) ? cur_it->second : 0;
    if (cur_refs != auth_it->second) {
      diffs_by_block[b].emplace_back(p, auth_it->second);
    }
  }
  if (diffs_by_block.empty()) {
    return;
  }
  const MipsTargetConfig mips_cfg = ExtractMipsTargetConfig(ParseProfileFlags(profile));
  const MipsCfgRegAllocSummary summary =
      AnalyzeCfgForMipsRegAlloc(*lreg_cfg, liveness_cfg, mips_cfg);
  // Pre-screen each candidate block with single-block `local_alloc` replay:
  //   1. If authentic refs already pass `block_alloc` (`mis == 0`), restore
  //      them directly with zero ChoicePoints and zero solver backtracking.
  //   2. If authentic refs trigger a `block_alloc` mismatch (`mis > 0`), only
  //      emit a Stage-4 ChoicePoint when Stage 3 guidance actually produces a
  //      valid reorder permutation AND Stage-4 re-evaluation cost is bounded
  //      (no spill slots, moderate pseudo/block/choice counts).
  const bool allow_guided_choice = lreg_cfg->sideband.spill_slots.empty() &&
                                   lreg_cfg->sideband.max_regno <= kStage48MaxGuidedMaxRegno &&
                                   diffs_by_block.size() <= kStage48MaxGuidedBlocks;
  RtlControlFlowGraph probe = *lreg_cfg;
  for (const auto& [b, diffs] : diffs_by_block) {
    std::vector<std::pair<int, std::optional<int>>> saved_refs;
    saved_refs.reserve(diffs.size());
    for (const auto& [p, auth_refs] : diffs) {
      const auto it = probe.sideband.reg_n_refs.find(p);
      saved_refs.emplace_back(
          p, it != probe.sideband.reg_n_refs.end() ? std::optional<int>(it->second) : std::nullopt);
      probe.sideband.reg_n_refs[p] = auth_refs;
    }
    std::optional<LocalBlockAllocModel> model = BuildSingleBlockLocalAllocModel(
        b, &probe, liveness_cfg, mips_cfg, summary.live_at_any_block_start,
        summary.pseudo_summaries, summary.pseudo_modes, summary.float_pseudo_reg_classes,
        /*bump_caller_saves_refs=*/false, /*include_scratch_only_blocks=*/true);
    int mis = 0;
    absl::btree_map<int, int> sim_hr;
    absl::btree_map<std::pair<size_t, size_t>, int> sim_scratch_hr;
    if (model.has_value()) {
      mis = CountLocalAllocBlockMismatches(probe.rpo_blocks[b], *model, &sim_hr, &sim_scratch_hr);
    }
    bool emit_choice = false;
    if (mis == 0) {
      for (const auto& [p, auth_refs] : diffs) {
        lreg_cfg->sideband.reg_n_refs[p] = auth_refs;
      }
    } else if (!guidance.suppress_choice_blocks.contains(b) &&
               !guidance.skip_order_guidance_blocks.contains(b)) {
      const bool in_stage8_block_gate =
          allow_guided_choice &&
          lreg_cfg->rpo_blocks[b].instructions.size() <= kStage48MaxGuidedBlockInsns;
      if (in_stage8_block_gate && lreg_cfg->sideband.spill_slots.empty() &&
          out_unpaired_libcall_conflict_block != nullptr &&
          !out_unpaired_libcall_conflict_block->has_value() &&
          BlockHasUnpairedDiLibcallRefDeficit(*lreg_cfg, b, diffs, profile)) {
        *out_unpaired_libcall_conflict_block = b;
        return;
      }
      const bool has_call_crossing_pseudo =
          std::any_of(diffs.begin(), diffs.end(), [&](const std::pair<int, int>& d) {
            const auto cc_it = liveness_cfg.sideband.reg_n_calls_crossed.find(d.first);
            return cc_it != liveness_cfg.sideband.reg_n_calls_crossed.end() && cc_it->second > 0;
          });
      const size_t tight_max_pseudos = has_call_crossing_pseudo
                                           ? kStage48MaxGuidedCallCrossingBlockPseudos
                                           : kStage48MaxGuidedBlockPseudos;
      if (in_stage8_block_gate && diffs.size() <= tight_max_pseudos) {
        if (!ParseProfileFlags(profile).RunsSched2()) {
          // At `-O1` (`!RunsSched2()`), Stage 3 does not run, so expose the
          // lazy Stage-4 authentic-local-refs choice directly; when Stage 8
          // soft-refinement flips it to `alt == 1`, Stage 5 fails `block_alloc`
          // on block `b` and jumps straight to Stage 1 delay-slot choices.
          emit_choice = true;
        } else {
          emit_choice = HasLocalAllocGuidancePermCached(probe, liveness_cfg, b, mis, mips_cfg,
                                                        summary, *model, sim_hr, sim_scratch_hr,
                                                        profile, /*require_zero_mis=*/false);
        }
      } else if (ParseProfileFlags(profile).RunsSched2() && !has_call_crossing_pseudo &&
                 mis <= kStage48WideMaxLocalMismatches &&
                 lreg_cfg->sideband.max_regno <= kStage48WideMaxMaxRegno &&
                 diffs.size() <= kStage48WideMaxBlockPseudos &&
                 lreg_cfg->rpo_blocks[b].instructions.size() <= kStage48WideMaxBlockInsns &&
                 diffs_by_block.size() <= kStage48WideMaxBlocks &&
                 !BlockContainsCallInsn(lreg_cfg->rpo_blocks[b])) {
        // Mirrors `local-alloc.c:1277-1305` (`qty_compare_1`) +
        // `local-alloc.c:2073-2217` (`find_free_reg`) + `sched.c:2385-2429`:
        // for call-free blocks under high register pressure (spill-bearing
        // functions or single-block leaves), expose the same lazy Stage-4
        // authentic-refs choice (`alt == 0` reconciled, `alt == 1` authentic)
        // whenever single-block `block_alloc` replay proves a `mis == 0`
        // intra-block `sched2` un-reordering exists.
        if (!lreg_cfg->sideband.spill_slots.empty() ||
            (lreg_cfg->rpo_blocks.size() == 1 &&
             (SidebandHasCalleeSavedRegs(lreg_cfg->sideband) ||
              lreg_cfg->rpo_blocks[b].instructions.size() <=
                  kStage48WideMaxCallerSavedSingleBlockInsns))) {
          emit_choice = HasLocalAllocGuidancePermCached(probe, liveness_cfg, b, mis, mips_cfg,
                                                        summary, *model, sim_hr, sim_scratch_hr,
                                                        profile, /*require_zero_mis=*/true);
        }
      }
    }
    for (const auto& [p, orig] : saved_refs) {
      if (orig.has_value()) {
        probe.sideband.reg_n_refs[p] = *orig;
      } else {
        probe.sideband.reg_n_refs.erase(p);
      }
    }
    if (!emit_choice) {
      continue;
    }
    // Bind `choice_id` to block `b`'s current instruction sequence so a nogood
    // rejecting `alt == 0` on one block order never poisons `alt == 0` on
    // distinct guided or hoisted block orders before Stage 6 (`kSched1`)
    // converges on them.
    uint64_t blk_hash = 14695981039346656037ULL;
    for (const std::string& insn_str : lreg_cfg->rpo_blocks[b].instructions) {
      for (unsigned char c : insn_str) {
        blk_hash ^= static_cast<uint64_t>(c);
        blk_hash *= 1099511628211ULL;
      }
      blk_hash ^= 0xffULL;
      blk_hash *= 1099511628211ULL;
    }
    const uint64_t choice_id = kStage4AuthenticLocalRefsChoicePrefix |
                               ((static_cast<uint64_t>(b) & 0xffULL) << 24) |
                               (blk_hash & 0xffffffULL);
    if (out_choices != nullptr) {
      ChoiceScope scope;
      for (const auto& [p, _] : diffs) {
        scope.pseudo_regs.insert(p);
      }
      out_choices->push_back(ChoicePoint{
          .stage = PipelineStage::kStage4GregReload,
          .choice_id = choice_id,
          .scope = std::move(scope),
          .num_alternatives = 2,
          .debug_label = absl::StrCat("stage4_authentic_local_refs_b", b),
      });
    }
    if (LookupChoiceAssignment(assignments, choice_id) == 1) {
      for (const auto& [p, auth_refs] : diffs) {
        lreg_cfg->sideband.reg_n_refs[p] = auth_refs;
      }
    }
  }
}

bool IsUnallocatedRegEquivConstDoubleInit(const RtlPatternAndNotes& pn,
                                          const RtlSidebandState& sideband, int* out_pseudo) {
  const RtlExpr& pat = pn.pattern;
  if (!pat.IsSet() || !pat.SetDest().IsPseudoReg() || pat.SetSrc().op != RtlOp::kConstDouble) {
    return false;
  }
  const RtlMachineMode dmode = pat.SetDest().mode;
  if (dmode != RtlMachineMode::kSf && dmode != RtlMachineMode::kDf) {
    return false;
  }
  const int p = pat.SetDest().RegNo();
  const auto rit = sideband.reg_renumber.find(p);
  if (rit != sideband.reg_renumber.end() && rit->second >= 0) {
    return false;
  }
  bool has_const_double_equiv = false;
  for (const RtlRegNote& note : pn.reg_notes) {
    if (note.kind == RtlMachineMode::kRegEquiv && note.datum.op == RtlOp::kConstDouble) {
      has_const_double_equiv = true;
      break;
    }
  }
  if (!has_const_double_equiv) {
    return false;
  }
  if (out_pseudo != nullptr) {
    *out_pseudo = p;
  }
  return true;
}

bool PatternOrNotesMentionReg(const RtlPatternAndNotes& pn, int regno) {
  if (pn.pattern.ContainsReg(regno)) {
    return true;
  }
  for (const RtlRegNote& note : pn.reg_notes) {
    if (note.datum.ContainsReg(regno)) {
      return true;
    }
  }
  return false;
}

bool IsConstDoubleInitHoistBarrier(const RtlPatternAndNotes& pn, int pseudo,
                                   const RtlSidebandState& sideband) {
  const RtlExpr& pat = pn.pattern;
  if (pat.op == RtlOp::kCodeLabel || pat.op == RtlOp::kBarrier || pat.op == RtlOp::kSequence ||
      pat.op == RtlOp::kAsmOperands || pat.op == RtlOp::kUse || pat.op == RtlOp::kClobber ||
      ContainsCallInExpr(pat) || (pat.IsSet() && pat.SetDest().op == RtlOp::kPc)) {
    return true;
  }
  if (PatternOrNotesMentionReg(pn, pseudo)) {
    return true;
  }
  return IsUnallocatedRegEquivConstDoubleInit(pn, sideband, /*out_pseudo=*/nullptr);
}

bool IsBareDeadNoopOrUnusedHardRegMoveForFlow(const RtlPatternAndNotes& pn) {
  const RtlExpr& pat = pn.pattern;
  if (!pat.IsSet() || pat.children.size() != 2 || pat.SetDest().op != RtlOp::kReg ||
      pat.SetSrc().op != RtlOp::kReg || pat.SetDest().IsArgPointerReg() ||
      pat.SetSrc().IsArgPointerReg() || pat.SetDest().flags.volatil ||
      pat.SetDest().flags.integrated) {
    return false;
  }
  for (const RtlRegNote& n : pn.reg_notes) {
    if (n.kind == RtlMachineMode::kRegRetval || n.kind == RtlMachineMode::kRegLibcall ||
        n.kind == RtlMachineMode::kRegEqual || n.kind == RtlMachineMode::kRegEquiv ||
        n.kind == RtlMachineMode::kRegNoConflict) {
      return false;
    }
  }
  // Mirrors `flow.c:1705-1739` (`insn_dead_p`): bare `(set X X)` or a pure
  // move setting a non-fixed hard reg marked `REG_UNUSED` is dead in `flow`.
  if (pat.SetDest().RegNo() == pat.SetSrc().RegNo() && pat.SetDest().mode == pat.SetSrc().mode) {
    return true;
  }
  const int dr = pat.SetDest().RegNo();
  if (!pat.SetDest().IsHardReg() || dr < 2 || dr == 26 || dr == 27 || dr == 28 || dr == 29 ||
      dr == 30 || dr == 31 || dr >= 66) {
    return false;
  }
  return std::any_of(pn.reg_notes.begin(), pn.reg_notes.end(), [&](const RtlRegNote& n) {
    return n.kind == RtlMachineMode::kRegUnused && n.datum.IsHardReg() && n.datum.RegNo() == dr &&
           n.datum.mode == pat.SetDest().mode;
  });
}

void CanonicalizeStage5O1HardRegFlowNotesImpl(RtlControlFlowGraph* sched_cfg,
                                              const CompilationProfile& profile) {
  if (sched_cfg == nullptr || sched_cfg->rpo_blocks.empty() ||
      ParseProfileFlags(profile).RunsSched1()) {
    return;
  }
  const size_t num_blocks = sched_cfg->rpo_blocks.size();
  std::vector<std::vector<std::optional<RtlPatternAndNotes>>> parsed(num_blocks);
  for (size_t b = 0; b < num_blocks; ++b) {
    RtlBasicBlock& blk = sched_cfg->rpo_blocks[b];
    const bool synced = (blk.rtl_insns.size() == blk.instructions.size());
    size_t write_i = 0;
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      auto pn = ParsePatternAndNotes(blk.instructions[i]);
      if (pn.ok() && IsBareDeadNoopOrUnusedHardRegMoveForFlow(*pn)) continue;
      if (write_i != i) {
        blk.instructions[write_i] = std::move(blk.instructions[i]);
        if (synced) blk.rtl_insns[write_i] = std::move(blk.rtl_insns[i]);
      }
      if (pn.ok()) {
        // Mirrors `flow.c:2513`: keep `REG_DEAD`/`REG_UNUSED` before `REG_EQUIV`
        // on hard-register `SET`s not stripped by `InvertUpdateEquivRegs`.
        const RtlExpr* ss = pn->pattern.IsSet() ? &pn->pattern : nullptr;
        if (ss == nullptr && pn->pattern.IsParallel()) {
          for (const RtlExpr& ch : pn->pattern.children) {
            if (ch.IsSet()) {
              ss = (ss == nullptr) ? &ch : nullptr;
              if (ss == nullptr) break;
            }
          }
        }
        if (ss != nullptr && ss->SetDest().IsHardReg() && pn->reg_notes.size() >= 2) {
          const auto before = pn->reg_notes;
          auto has_equiv = std::any_of(before.begin(), before.end(), [](const RtlRegNote& n) {
            return n.kind == RtlMachineMode::kRegEquiv;
          });
          if (has_equiv) {
            std::stable_partition(
                pn->reg_notes.begin(), pn->reg_notes.end(), [](const RtlRegNote& n) {
                  return n.kind == RtlMachineMode::kRegDead || n.kind == RtlMachineMode::kRegUnused;
                });
            if (pn->reg_notes != before) {
              blk.instructions[write_i] = pn->ToGccPrintRtlString();
              if (synced) blk.rtl_insns[write_i].canonical_pattern = blk.instructions[write_i];
            }
          }
        }
        parsed[b].push_back(std::move(*pn));
      } else {
        parsed[b].push_back(std::nullopt);
      }
      ++write_i;
    }
    blk.instructions.resize(write_i);
    if (synced) blk.rtl_insns.resize(write_i);
  }
  RtlControlFlowGraph live_cfg = *sched_cfg;
  live_cfg.sideband.reg_renumber.clear();
  ReconstructRtlLiveness(&live_cfg, profile,
                         {.reload_completed = false,
                          .update_reg_notes = true,
                          .preserve_phantom_pseudos = true,
                          .apply_post_sched_and_equiv_live_length = true,
                          .include_call_reg_notes = true,
                          .infer_natural_loop_depth_if_no_notes =
                              !sched_cfg->sideband.basic_block_live_at_start.empty()});
  auto is_non_fixed_hr_du = [](const RtlRegNote& n) {
    if ((n.kind != RtlMachineMode::kRegDead && n.kind != RtlMachineMode::kRegUnused) ||
        !n.datum.IsHardReg() || n.datum.IsArgPointerReg()) {
      return false;
    }
    const int r = n.datum.RegNo();
    return r >= 2 && r != 26 && r != 27 && r != 28 && r != 29 && r != 30 && r != 31 && r < 66;
  };
  for (size_t b = 0; b < num_blocks && b < live_cfg.rpo_blocks.size(); ++b) {
    RtlBasicBlock& blk = sched_cfg->rpo_blocks[b];
    const RtlBasicBlock& live_blk = live_cfg.rpo_blocks[b];
    const bool synced = (blk.rtl_insns.size() == blk.instructions.size());
    for (size_t i = 0; i < blk.instructions.size() && i < live_blk.instructions.size(); ++i) {
      if (!parsed[b][i].has_value()) continue;
      auto live_pn = ParsePatternAndNotes(live_blk.instructions[i]);
      if (!live_pn.ok()) continue;
      RtlPatternAndNotes& pn = *parsed[b][i];
      if (ContainsCallInExpr(pn.pattern) || pn.pattern.op == RtlOp::kUse) continue;
      std::vector<RtlRegNote> cur_du, live_du;
      for (const RtlRegNote& n : pn.reg_notes) {
        if (is_non_fixed_hr_du(n)) cur_du.push_back(n);
      }
      for (const RtlRegNote& ln : live_pn->reg_notes) {
        if (is_non_fixed_hr_du(ln)) live_du.push_back(ln);
      }
      if (cur_du == live_du) continue;
      std::vector<RtlRegNote> rebuilt;
      rebuilt.reserve(pn.reg_notes.size() + live_du.size());
      for (const RtlRegNote& ln : live_du) {
        if (ln.kind == RtlMachineMode::kRegDead) rebuilt.push_back(ln);
      }
      for (const RtlRegNote& n : pn.reg_notes) {
        if (!is_non_fixed_hr_du(n) && n.kind == RtlMachineMode::kRegDead) rebuilt.push_back(n);
      }
      for (const RtlRegNote& ln : live_du) {
        if (ln.kind == RtlMachineMode::kRegUnused) rebuilt.push_back(ln);
      }
      for (const RtlRegNote& n : pn.reg_notes) {
        if (!is_non_fixed_hr_du(n) && n.kind != RtlMachineMode::kRegDead) rebuilt.push_back(n);
      }
      pn.reg_notes = std::move(rebuilt);
      blk.instructions[i] = pn.ToGccPrintRtlString();
      if (synced) blk.rtl_insns[i].canonical_pattern = blk.instructions[i];
    }
  }
}

void CanonicalizeStage4FlowNotesForCse2Impl(RtlControlFlowGraph* lreg_cfg,
                                            const CompilationProfile& profile) {
  if (lreg_cfg == nullptr || lreg_cfg->rpo_blocks.empty()) {
    return;
  }
  const size_t num_blocks = lreg_cfg->rpo_blocks.size();
  std::vector<std::vector<std::optional<RtlPatternAndNotes>>> parsed(num_blocks);
  absl::btree_set<int> unalloc_cd_pseudos;
  absl::btree_map<int, absl::btree_set<size_t>> pseudo_blocks;
  for (size_t b = 0; b < num_blocks; ++b) {
    RtlBasicBlock& blk = lreg_cfg->rpo_blocks[b];
    const bool synced_pass1 = (blk.rtl_insns.size() == blk.instructions.size());
    parsed[b].resize(blk.instructions.size());
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      auto pn = ParsePatternAndNotes(blk.instructions[i]);
      if (!pn.ok()) {
        continue;
      }
      int cd_p = -1;
      if (IsUnallocatedRegEquivConstDoubleInit(*pn, lreg_cfg->sideband, &cd_p)) {
        unalloc_cd_pseudos.insert(cd_p);
      }
      pn->pattern.Visit([&](const RtlExpr& node) {
        if (node.IsPseudoReg()) {
          pseudo_blocks[node.RegNo()].insert(b);
        }
      });
      // Mirrors `flow.c:1907-1928, 2131-2136` (`mark_set_regs` / `mark_set_1`):
      // `flow` visits `PARALLEL` elements from last to first and prepends each
      // `REG_UNUSED (scratch:M)`, so `REG_UNUSED (scratch:...)` notes always
      // appear in ascending `PARALLEL` clobber order.
      if (pn->pattern.IsParallel() && pn->reg_notes.size() >= 2) {
        std::vector<RtlExpr> clobber_scratches;
        for (const RtlExpr& ch : pn->pattern.children) {
          if (ch.op == RtlOp::kClobber && ch.children.size() == 1 &&
              ch.children[0].op == RtlOp::kScratch) {
            clobber_scratches.push_back(ch.children[0]);
          }
        }
        if (clobber_scratches.size() >= 2) {
          std::vector<size_t> scratch_note_slots;
          std::vector<RtlExpr> note_scratches;
          for (size_t ni = 0; ni < pn->reg_notes.size(); ++ni) {
            if (pn->reg_notes[ni].kind == RtlMachineMode::kRegUnused &&
                pn->reg_notes[ni].datum.op == RtlOp::kScratch) {
              scratch_note_slots.push_back(ni);
              note_scratches.push_back(pn->reg_notes[ni].datum);
            }
          }
          if (scratch_note_slots.size() == clobber_scratches.size() &&
              note_scratches != clobber_scratches) {
            auto sorted_a = note_scratches;
            auto sorted_b = clobber_scratches;
            auto cmp = [](const RtlExpr& a, const RtlExpr& b) {
              return std::tie(a.mode, a.raw_mode) < std::tie(b.mode, b.raw_mode);
            };
            std::sort(sorted_a.begin(), sorted_a.end(), cmp);
            std::sort(sorted_b.begin(), sorted_b.end(), cmp);
            if (sorted_a == sorted_b) {
              for (size_t k = 0; k < scratch_note_slots.size(); ++k) {
                pn->reg_notes[scratch_note_slots[k]].datum = clobber_scratches[k];
              }
              blk.instructions[i] = pn->ToGccPrintRtlString();
              if (synced_pass1) {
                blk.rtl_insns[i].canonical_pattern = blk.instructions[i];
              }
            }
          }
        }
      }
      parsed[b][i] = std::move(*pn);
    }
  }

  // Mirrors `flow.c:2504-2520` + `reload1.c:569, 3948`: cross-block unallocated
  // `REG_EQUIV (const_double)` pseudos carry `REG_DEAD` on their final
  // consumers in `.07.combine` / `.08.sched` / `.09.lreg` (Stage 4's
  // `FoldSpilledConstDoubleReloads` omits them when `.09.greg` lacks orphan
  // pseudo notes). Restore their flow-authentic `REG_DEAD` notes for Stage 8.
  absl::btree_set<int> cross_block_cd_pseudos;
  for (int p : unalloc_cd_pseudos) {
    if (const auto it = pseudo_blocks.find(p); it != pseudo_blocks.end() && it->second.size() > 1) {
      cross_block_cd_pseudos.insert(p);
    }
  }
  if (cross_block_cd_pseudos.empty()) {
    return;
  }
  RtlControlFlowGraph live_cfg = *lreg_cfg;
  live_cfg.sideband.reg_renumber.clear();
  ReconstructRtlLiveness(&live_cfg, profile,
                         {.reload_completed = false,
                          .update_reg_notes = true,
                          .preserve_phantom_pseudos = true,
                          .apply_post_sched_and_equiv_live_length = true,
                          .include_call_reg_notes = true,
                          .infer_natural_loop_depth_if_no_notes =
                              !lreg_cfg->sideband.basic_block_live_at_start.empty()});
  for (size_t b = 0; b < num_blocks && b < live_cfg.rpo_blocks.size(); ++b) {
    RtlBasicBlock& blk = lreg_cfg->rpo_blocks[b];
    const RtlBasicBlock& live_blk = live_cfg.rpo_blocks[b];
    const bool synced_pass2 = (blk.rtl_insns.size() == blk.instructions.size());
    for (size_t i = 0; i < blk.instructions.size() && i < live_blk.instructions.size(); ++i) {
      if (!parsed[b][i].has_value()) {
        continue;
      }
      auto live_pn = ParsePatternAndNotes(live_blk.instructions[i]);
      if (!live_pn.ok()) {
        continue;
      }
      RtlPatternAndNotes& pn = *parsed[b][i];
      bool insn_changed = false;
      for (const RtlRegNote& ln : live_pn->reg_notes) {
        if (ln.kind != RtlMachineMode::kRegDead || !ln.datum.IsPseudoReg() ||
            !cross_block_cd_pseudos.contains(ln.datum.RegNo())) {
          continue;
        }
        const int p = ln.datum.RegNo();
        const bool already_has =
            std::any_of(pn.reg_notes.begin(), pn.reg_notes.end(), [&](const RtlRegNote& existing) {
              return existing.kind == RtlMachineMode::kRegDead && existing.datum.IsPseudoReg() &&
                     existing.datum.RegNo() == p;
            });
        if (already_has) {
          continue;
        }
        auto ins_it = pn.reg_notes.begin();
        while (ins_it != pn.reg_notes.end() && ins_it->kind == RtlMachineMode::kRegDead) {
          ++ins_it;
        }
        pn.reg_notes.insert(ins_it, ln);
        insn_changed = true;
      }
      if (insn_changed) {
        blk.instructions[i] = pn.ToGccPrintRtlString();
        if (synced_pass2) {
          blk.rtl_insns[i].canonical_pattern = blk.instructions[i];
        }
      }
    }
  }
}

void ApplyStage4ConstDoubleInitHoistChoicesImpl(RtlControlFlowGraph* lreg_cfg,
                                                const StageAssignments& assignments,
                                                std::vector<ChoicePoint>* out_choices) {
  if (lreg_cfg == nullptr) {
    return;
  }
  constexpr size_t kMaxHoistSteps = 4;
  constexpr size_t kMaxChoicesPerBlock = 8;
  for (size_t b = 0; b < lreg_cfg->rpo_blocks.size(); ++b) {
    RtlBasicBlock& blk = lreg_cfg->rpo_blocks[b];
    if (blk.instructions.size() < 2) {
      continue;
    }
    std::vector<std::optional<RtlPatternAndNotes>> parsed(blk.instructions.size());
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      if (auto p = ParsePatternAndNotes(blk.instructions[i]); p.ok()) {
        parsed[i] = std::move(*p);
      }
    }
    struct HoistSite {
      size_t orig_idx = 0;
      int pseudo = -1;
      size_t max_steps = 0;
      uint64_t choice_id = 0;
    };
    std::vector<HoistSite> sites;
    for (size_t i = 0; i < blk.instructions.size() && sites.size() < kMaxChoicesPerBlock; ++i) {
      if (!parsed[i].has_value()) {
        continue;
      }
      int pseudo = -1;
      if (!IsUnallocatedRegEquivConstDoubleInit(*parsed[i], lreg_cfg->sideband, &pseudo)) {
        continue;
      }
      size_t max_steps = 0;
      for (size_t rev = i; rev > 0 && max_steps < kMaxHoistSteps; --rev) {
        const size_t k = rev - 1;
        if (!parsed[k].has_value()) {
          break;
        }
        if (parsed[k]->pattern.op == RtlOp::kNote) {
          continue;
        }
        if (IsConstDoubleInitHoistBarrier(*parsed[k], pseudo, lreg_cfg->sideband)) {
          break;
        }
        ++max_steps;
      }
      if (max_steps == 0) {
        continue;
      }
      const size_t occ_idx = sites.size();
      const uint64_t choice_id = kStage4ConstDoubleInitHoistChoicePrefix |
                                 (static_cast<uint64_t>(b) << 16) | static_cast<uint64_t>(occ_idx);
      sites.push_back(HoistSite{
          .orig_idx = i,
          .pseudo = pseudo,
          .max_steps = max_steps,
          .choice_id = choice_id,
      });
      if (out_choices != nullptr) {
        out_choices->push_back(ChoicePoint{
            .stage = PipelineStage::kStage4GregReload,
            .choice_id = choice_id,
            .scope = ChoiceScope{.block_indices = {b}},
            .num_alternatives = 1 + max_steps,
            .debug_label = absl::StrCat("stage4_const_double_init_hoist_b", b, "_", occ_idx),
        });
      }
    }
    for (const HoistSite& site : sites) {
      const auto ait = assignments.find(site.choice_id);
      if (ait == assignments.end() || ait->second == 0 || ait->second > site.max_steps) {
        continue;
      }
      const size_t steps = ait->second;
      // Earlier rotations only move indices `< site.orig_idx` earlier within
      // `[0, site.orig_idx)`, leaving `site.orig_idx` fixed.
      size_t target_idx = site.orig_idx;
      size_t crossed = 0;
      for (size_t rev = site.orig_idx; rev > 0 && crossed < steps; --rev) {
        const size_t k = rev - 1;
        if (!parsed[k].has_value()) {
          break;
        }
        if (parsed[k]->pattern.op == RtlOp::kNote) {
          continue;
        }
        if (IsConstDoubleInitHoistBarrier(*parsed[k], site.pseudo, lreg_cfg->sideband)) {
          break;
        }
        target_idx = k;
        ++crossed;
      }
      if (crossed == steps && target_idx < site.orig_idx) {
        const bool synced = (blk.rtl_insns.size() == blk.instructions.size());
        std::rotate(blk.instructions.begin() + static_cast<ptrdiff_t>(target_idx),
                    blk.instructions.begin() + static_cast<ptrdiff_t>(site.orig_idx),
                    blk.instructions.begin() + static_cast<ptrdiff_t>(site.orig_idx + 1));
        if (synced) {
          std::rotate(blk.rtl_insns.begin() + static_cast<ptrdiff_t>(target_idx),
                      blk.rtl_insns.begin() + static_cast<ptrdiff_t>(site.orig_idx),
                      blk.rtl_insns.begin() + static_cast<ptrdiff_t>(site.orig_idx + 1));
        }
        std::rotate(parsed.begin() + static_cast<ptrdiff_t>(target_idx),
                    parsed.begin() + static_cast<ptrdiff_t>(site.orig_idx),
                    parsed.begin() + static_cast<ptrdiff_t>(site.orig_idx + 1));
      }
    }
  }
}

void PopulateStage4GlobalAllocConflict(const RtlControlFlowGraph& in,
                                       const CompilationProfile& profile,
                                       const std::vector<GlobalAllocMismatchSite>& mismatch_sites,
                                       const absl::btree_set<size_t>& mismatched_blocks,
                                       int primary_mismatches, absl::string_view reason_prefix,
                                       ConflictWitness* out_conflict) {
  out_conflict->failing_stage = PipelineStage::kStage4GregReload;
  if (!mismatched_blocks.empty()) {
    out_conflict->blamed_blocks = mismatched_blocks;
    // Mirrors `flow.c:1679-1686` and `global.c:364-398, 587-608` (`global_alloc`
    // live-length computation and `allocno_compare` priority ordering): widen
    // single-block Stage 3 live-length guidance (`kMaxGuidedGlobalBlocks = 1`)
    // to `primary_mismatches == 2` when both pseudos received hard registers
    // (`sim_hr >= 0`) in a direct cross-eviction pair (`s0.target_hr`
    // overlaps `s1.sim_hr` or `s0.sim_hr` overlaps `s1.target_hr`) and both
    // pseudos are referenced in the guided block `b`.
    auto spans_overlap = [](int a_hr, int a_n, int b_hr, int b_n) {
      return a_hr >= 0 && b_hr >= 0 && a_hr < b_hr + b_n && b_hr < a_hr + a_n;
    };
    // Mirrors `global.c:960-1071` (`find_reg`): one missing interference can
    // displace a chain of 2..3 pseudos (`target_0 -> free_hr`, `target_1 ->
    // target_0`, `target_2 -> target_1`) where at most one root site moves into
    // a hard register outside the displaced sites' `target_hr` set.
    const bool coupled_mismatch_chain =
        mismatch_sites.size() >= 2 && mismatch_sites.size() <= 3 && ([&]() {
          int root_count = 0;
          for (size_t i = 0; i < mismatch_sites.size(); ++i) {
            const GlobalAllocMismatchSite& si = mismatch_sites[i];
            if (si.sim_hr < 0) return false;
            bool displaced_from_peer = false;
            for (size_t j = 0; j < mismatch_sites.size(); ++j) {
              if (i == j) continue;
              if (spans_overlap(si.sim_hr, si.nregs, mismatch_sites[j].target_hr,
                                mismatch_sites[j].nregs)) {
                displaced_from_peer = true;
                break;
              }
            }
            if (!displaced_from_peer) ++root_count;
          }
          return root_count <= 1;
        })();
    const int max_guided_global_mismatches =
        coupled_mismatch_chain ? static_cast<int>(mismatch_sites.size()) : 1;
    constexpr size_t kMaxGuidedGlobalBlocks = 1;
    if (ParseProfileFlags(profile).RunsSched2() &&
        primary_mismatches <= max_guided_global_mismatches) {
      for (size_t b : out_conflict->blamed_blocks) {
        if (out_conflict->preferred_block_insn_orders.size() >= kMaxGuidedGlobalBlocks) {
          break;
        }
        if (primary_mismatches >= 2 && std::any_of(mismatch_sites.begin(), mismatch_sites.end(),
                                                   [b](const GlobalAllocMismatchSite& ms) {
                                                     return !ms.blocks_referenced.contains(b);
                                                   })) {
          continue;
        }
        std::vector<std::vector<size_t>> perms =
            BuildGlobalAllocGuidancePermutations(in, b, mismatch_sites, profile);
        if (!perms.empty()) {
          out_conflict->preferred_block_insn_orders[b] = std::move(perms);
        }
      }
    }
  } else {
    out_conflict->is_global_conflict = true;
  }
  out_conflict->reason =
      absl::StrCat(reason_prefix, " (", primary_mismatches, " mismatched pseudos)");
}

uint64_t ComputeStage4GlobalMismatchChoiceId(const RtlControlFlowGraph& in,
                                             const absl::btree_set<size_t>& blocks) {
  uint64_t h = 14695981039346656037ULL;
  auto mix = [&](uint64_t v) {
    h ^= v;
    h *= 1099511628211ULL;
  };
  mix(static_cast<uint64_t>(in.rpo_blocks.size()));
  for (size_t b : blocks) {
    mix(static_cast<uint64_t>(b));
    if (b >= in.rpo_blocks.size()) {
      continue;
    }
    for (size_t succ : in.rpo_blocks[b].successors) {
      mix(static_cast<uint64_t>(succ));
    }
    mix(0xfeULL);
    for (const std::string& insn : in.rpo_blocks[b].instructions) {
      for (unsigned char c : insn) {
        mix(static_cast<uint64_t>(c));
      }
      mix(0xffULL);
    }
  }
  return kStage4AuthenticGlobalRefsChoicePrefix | (h & 0xffffffffULL);
}

uint64_t FingerprintStage4Input(const RtlControlFlowGraph& cfg, const CompilationProfile& profile,
                                const StageAssignments& assignments, bool opt_enabled,
                                bool verify_alloc_replay, bool track_insn_provenance,
                                bool emit_stage4_choices, bool canonicalize_stage4_flow_notes,
                                bool emit_stage4_authentic_local_refs,
                                const StageGuidance& guidance) {
  uint64_t h = FingerprintStage2Input(cfg, profile, assignments, opt_enabled, verify_alloc_replay,
                                      track_insn_provenance, emit_stage4_choices,
                                      emit_stage4_authentic_local_refs);
  auto mix = [&](uint64_t v) {
    h ^= v;
    h *= 1099511628211ULL;
  };
  mix(static_cast<uint64_t>(canonicalize_stage4_flow_notes));
  for (size_t sb : guidance.suppress_choice_blocks) {
    mix(static_cast<uint64_t>(sb));
  }
  mix(0x9e3779b97f4a7c15ULL);
  for (size_t sb : guidance.skip_order_guidance_blocks) {
    mix(static_cast<uint64_t>(sb));
  }
  return h;
}

StageStepOutput EvaluateStage4GregCached(
    const RtlControlFlowGraph& in, const CompilationProfile& profile,
    const StageAssignments& assignments, bool opt_enabled, bool verify_alloc_replay,
    bool track_insn_provenance, bool emit_stage4_choices, bool canonicalize_stage4_flow_notes,
    bool emit_stage4_authentic_local_refs, const StageGuidance& guidance) {
  struct Stage4MemoEntry {
    uint64_t fingerprint = 0;
    bool opt_enabled = false;
    bool verify_alloc_replay = false;
    bool track_insn_provenance = false;
    bool emit_stage4_choices = false;
    bool canonicalize_stage4_flow_notes = false;
    bool emit_stage4_authentic_local_refs = false;
    CompilationProfile profile;
    StageAssignments assignments;
    absl::btree_set<size_t> suppress_choice_blocks;
    absl::btree_set<size_t> skip_order_guidance_blocks;
    RtlControlFlowGraph in_cfg;
    StageStepOutput out_step;
  };
  thread_local BoundedFingerprintMemo<Stage4MemoEntry, kStageMemoCapacity> cache;
  const uint64_t fp = FingerprintStage4Input(in, profile, assignments, opt_enabled,
                                             verify_alloc_replay, track_insn_provenance,
                                             emit_stage4_choices, canonicalize_stage4_flow_notes,
                                             emit_stage4_authentic_local_refs, guidance);
  if (const Stage4MemoEntry* hit = cache.Find(
          fp,
          [&](const Stage4MemoEntry& entry) {
            return entry.opt_enabled == opt_enabled &&
                   entry.verify_alloc_replay == verify_alloc_replay &&
                   entry.track_insn_provenance == track_insn_provenance &&
                   entry.emit_stage4_choices == emit_stage4_choices &&
                   entry.canonicalize_stage4_flow_notes == canonicalize_stage4_flow_notes &&
                   entry.emit_stage4_authentic_local_refs == emit_stage4_authentic_local_refs &&
                   entry.assignments == assignments &&
                   entry.suppress_choice_blocks == guidance.suppress_choice_blocks &&
                   entry.skip_order_guidance_blocks == guidance.skip_order_guidance_blocks &&
                   StageProfileFlagsEqual(entry.profile, profile) &&
                   RtlCfgsStructurallyEqual(entry.in_cfg, in);
          });
      hit != nullptr) {
    return hit->out_step;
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
    PopulateStage4GlobalAllocConflict(
        in, profile, global_report.mismatch_sites, global_report.mismatched_blocks,
        global_report.primary_mismatches, "Pass04 (kGreg) global_alloc replay mismatch",
        &step.conflict);
  } else if (const absl::btree_set<int> spec_b0_arg_regs =
                 emit_stage4_authentic_local_refs
                     ? CollectSpeculativeB0RoundTripCallArgConflictRegs(
                           y, global_report.authentic_global_mismatched_pseudos, profile)
                     : absl::btree_set<int>{};
             !spec_b0_arg_regs.empty()) {
    step.ok = false;
    step.conflict.failing_stage = PipelineStage::kStage4GregReload;
    step.conflict.blamed_hard_regs = spec_b0_arg_regs;
    step.conflict.reason =
        "Pass04 (kGreg) authentic global_alloc mismatch with speculative B0 call-arg copy";
  } else {
    bool reject_authentic_global = false;
    const bool o1_no_sched2 = !ParseProfileFlags(profile).RunsSched2();
    const size_t max_global_mismatch_blocks =
        o1_no_sched2 ? 8 : kStage48MaxGuidedGlobalMismatchBlocks;
    const size_t max_inflated_global_pseudos = o1_no_sched2 ? 6 : kStage48MaxGuidedGlobalPseudos;
    if (emit_stage4_authentic_local_refs && opt_enabled && verify_alloc_replay &&
        y.sideband.spill_slots.empty() && y.sideband.max_regno <= kStage48MaxGuidedGlobalMaxRegno &&
        !global_report.authentic_global_mismatch_sites.empty() &&
        !global_report.authentic_global_mismatched_blocks.empty() &&
        global_report.authentic_global_mismatched_blocks.size() <= max_global_mismatch_blocks &&
        !global_report.inflated_global_pseudos.empty() &&
        global_report.inflated_global_pseudos.size() <= max_inflated_global_pseudos) {
      const uint64_t choice_id =
          ComputeStage4GlobalMismatchChoiceId(in, global_report.authentic_global_mismatched_blocks);
      if (LookupChoiceAssignment(assignments, choice_id) == 1) {
        reject_authentic_global = true;
        step.ok = false;
        step.choice_points.clear();
        PopulateStage4GlobalAllocConflict(
            in, profile, global_report.authentic_global_mismatch_sites,
            global_report.authentic_global_mismatched_blocks,
            static_cast<int>(global_report.authentic_global_mismatch_sites.size()),
            "Pass04 (kGreg) authentic global_alloc replay mismatch", &step.conflict);
      } else {
        ChoiceScope scope;
        scope.pseudo_regs = global_report.authentic_global_mismatched_pseudos;
        scope.pseudo_regs.insert(global_report.inflated_global_pseudos.begin(),
                                 global_report.inflated_global_pseudos.end());
        step.choice_points.push_back(ChoicePoint{
            .stage = PipelineStage::kStage4GregReload,
            .choice_id = choice_id,
            .scope = std::move(scope),
            .num_alternatives = 2,
            .debug_label = "stage4_authentic_global_refs",
        });
      }
    }
    if (!reject_authentic_global) {
      y.pass = RtlPassKind::kLreg;
      if (emit_stage4_choices) {
        ApplyStage4ConstDoubleInitHoistChoicesImpl(&y, assignments, &step.choice_points);
      }
      std::optional<size_t> unpaired_libcall_conflict_block;
      if (canonicalize_stage4_flow_notes) {
        CanonicalizeStage4FlowNotesForCse2Impl(&y, profile);
      }
      if (emit_stage4_authentic_local_refs) {
        ApplyStage4AuthenticLocalRefsChoicesImpl(&y, profile, assignments, guidance,
                                                 &step.choice_points,
                                                 &unpaired_libcall_conflict_block);
      }
      if (unpaired_libcall_conflict_block.has_value()) {
        step.ok = false;
        step.choice_points.clear();
        step.conflict.failing_stage = PipelineStage::kStage4GregReload;
        step.conflict.blamed_blocks = {*unpaired_libcall_conflict_block};
        step.conflict.reason = absl::StrCat(
            "Pass04 (kGreg) unpaired REG_LIBCALL authentic local_alloc mismatch (block ",
            *unpaired_libcall_conflict_block, ")");
      } else {
        if (track_insn_provenance) {
          step.output_insn_to_input_insn =
              BuildMonotonicInsnProvenance(in, y, /*use_reg_renumber=*/true);
        }
        step.ok = true;
        step.cfg = std::move(y);
      }
    }
  }

  Stage4MemoEntry slot;
  slot.opt_enabled = opt_enabled;
  slot.verify_alloc_replay = verify_alloc_replay;
  slot.track_insn_provenance = track_insn_provenance;
  slot.emit_stage4_choices = emit_stage4_choices;
  slot.canonicalize_stage4_flow_notes = canonicalize_stage4_flow_notes;
  slot.emit_stage4_authentic_local_refs = emit_stage4_authentic_local_refs;
  slot.profile = profile;
  slot.assignments = assignments;
  slot.suppress_choice_blocks = guidance.suppress_choice_blocks;
  slot.skip_order_guidance_blocks = guidance.skip_order_guidance_blocks;
  slot.in_cfg = in;
  slot.out_step = step;
  cache.Insert(fp, std::move(slot));
  return step;
}

StageStepOutput EvaluateStage5LregCached(const RtlControlFlowGraph& in,
                                         const CompilationProfile& profile,
                                         const StageAssignments& assignments, bool opt_enabled,
                                         bool verify_alloc_replay, bool track_insn_provenance,
                                         bool emit_stage5_choices,
                                         bool canonicalize_o1_flow_notes) {
  struct Stage5MemoEntry {
    uint64_t fingerprint = 0;
    bool opt_enabled = false;
    bool verify_alloc_replay = false;
    bool track_insn_provenance = false;
    bool emit_stage5_choices = false;
    bool canonicalize_o1_flow_notes = false;
    CompilationProfile profile;
    StageAssignments assignments;
    RtlControlFlowGraph in_cfg;
    StageStepOutput out_step;
  };
  thread_local BoundedFingerprintMemo<Stage5MemoEntry, kStageMemoCapacity> cache;
  const uint64_t fp = FingerprintStage2Input(in, profile, assignments, opt_enabled,
                                             verify_alloc_replay, track_insn_provenance,
                                             emit_stage5_choices, canonicalize_o1_flow_notes);
  if (const Stage5MemoEntry* hit =
          cache.Find(fp,
                     [&](const Stage5MemoEntry& entry) {
                       return entry.opt_enabled == opt_enabled &&
                              entry.verify_alloc_replay == verify_alloc_replay &&
                              entry.track_insn_provenance == track_insn_provenance &&
                              entry.emit_stage5_choices == emit_stage5_choices &&
                              entry.canonicalize_o1_flow_notes == canonicalize_o1_flow_notes &&
                              entry.assignments == assignments &&
                              StageProfileFlagsEqual(entry.profile, profile) &&
                              RtlCfgsStructurallyEqual(entry.in_cfg, in);
                     });
      hit != nullptr) {
    return hit->out_step;
  }

  StageStepOutput step;
  stages_0_6_internal::LocalAllocReplayCheckResult alloc_check;
  if (opt_enabled && verify_alloc_replay) {
    struct BlockAllocReplayMemoEntry {
      uint64_t fingerprint = 0;
      CompilationProfile profile;
      RtlControlFlowGraph in_cfg;
      stages_0_6_internal::LocalAllocReplayCheckResult check;
    };
    thread_local BoundedFingerprintMemo<BlockAllocReplayMemoEntry, kStageMemoCapacity> replay_cache;
    const uint64_t rfp =
        FingerprintStage2Input(in, profile, /*assignments=*/{}, /*opt_enabled=*/true,
                               /*verify_alloc_replay=*/true, /*track_insn_provenance=*/false,
                               /*emit_stage5_choices=*/false,
                               /*emit_stage3_and_birthing_choices=*/false);
    if (const BlockAllocReplayMemoEntry* rhit =
            replay_cache.Find(rfp,
                              [&](const BlockAllocReplayMemoEntry& e) {
                                return StageProfileFlagsEqual(e.profile, profile) &&
                                       RtlCfgsStructurallyEqual(e.in_cfg, in);
                              });
        rhit != nullptr) {
      alloc_check = rhit->check;
    } else {
      alloc_check = CheckLocalAllocReplayAndExtractMustPrecedeImpl(in, profile);
      BlockAllocReplayMemoEntry rslot;
      rslot.profile = profile;
      rslot.in_cfg = in;
      rslot.check = alloc_check;
      replay_cache.Insert(rfp, std::move(rslot));
    }
    if (alloc_check.mismatch.has_value()) {
      const stages_0_6_internal::LocalAllocReplayMismatch& bad = *alloc_check.mismatch;
      step.ok = false;
      step.conflict.failing_stage = PipelineStage::kStage5LregLocalAlloc;
      step.conflict.blamed_blocks = {bad.block};
      if (!bad.guidance_perms.empty()) {
        step.conflict.preferred_block_insn_orders[bad.block] = bad.guidance_perms;
      }
      step.conflict.reason = absl::StrCat("Pass05 (kLreg) block_alloc replay mismatch (block ",
                                          bad.block, ", ", bad.mismatches, " mismatched pseudos)");
      Stage5MemoEntry slot;
      slot.opt_enabled = opt_enabled;
      slot.verify_alloc_replay = verify_alloc_replay;
      slot.track_insn_provenance = track_insn_provenance;
      slot.emit_stage5_choices = emit_stage5_choices;
      slot.canonicalize_o1_flow_notes = canonicalize_o1_flow_notes;
      slot.profile = profile;
      slot.assignments = assignments;
      slot.in_cfg = in;
      slot.out_step = step;
      cache.Insert(fp, std::move(slot));
      return step;
    }
  }
  std::vector<ChoicePoint>* choices_out = emit_stage5_choices ? &step.choice_points : nullptr;
  RtlControlFlowGraph y =
      opt_enabled ? InvertPass05LregLocalAllocWithChoices(in, profile, assignments, choices_out)
                  : in;
  if (y.rpo_blocks.empty()) {
    step.ok = false;
    step.conflict.failing_stage = PipelineStage::kStage5LregLocalAlloc;
    step.conflict.is_global_conflict = true;
    step.conflict.reason = "Pass05 (kSched) failed";
  } else {
    y.pass = RtlPassKind::kSched;
    if (canonicalize_o1_flow_notes) {
      CanonicalizeStage5O1HardRegFlowNotesImpl(&y, profile);
    }
    if (track_insn_provenance) {
      step.output_insn_to_input_insn =
          BuildMonotonicInsnProvenance(in, y, /*use_reg_renumber=*/false);
      if (!alloc_check.must_precede.empty() &&
          alloc_check.must_precede.size() == y.rpo_blocks.size()) {
        step.output_insn_must_precede.resize(y.rpo_blocks.size());
        for (size_t b = 0; b < y.rpo_blocks.size(); ++b) {
          if (alloc_check.must_precede[b].empty() || b >= step.output_insn_to_input_insn.size()) {
            continue;
          }
          absl::btree_map<size_t, size_t> in_to_out;
          for (size_t out_i = 0; out_i < step.output_insn_to_input_insn[b].size(); ++out_i) {
            if (step.output_insn_to_input_insn[b][out_i].has_value()) {
              in_to_out.try_emplace(*step.output_insn_to_input_insn[b][out_i], out_i);
            }
          }
          for (const auto& [in_u, in_v] : alloc_check.must_precede[b]) {
            const auto iu = in_to_out.find(in_u);
            const auto iv = in_to_out.find(in_v);
            if (iu != in_to_out.end() && iv != in_to_out.end() && iu->second != iv->second) {
              step.output_insn_must_precede[b].emplace_back(iu->second, iv->second);
            }
          }
        }
      }
    }
    step.ok = true;
    step.cfg = std::move(y);
  }

  Stage5MemoEntry slot;
  slot.opt_enabled = opt_enabled;
  slot.verify_alloc_replay = verify_alloc_replay;
  slot.track_insn_provenance = track_insn_provenance;
  slot.emit_stage5_choices = emit_stage5_choices;
  slot.canonicalize_o1_flow_notes = canonicalize_o1_flow_notes;
  slot.profile = profile;
  slot.assignments = assignments;
  slot.in_cfg = in;
  slot.out_step = step;
  cache.Insert(fp, std::move(slot));
  return step;
}

}  // namespace

void ClearStages0To6MemoCaches() {
  ++g_stage_memo_generation;
  ClearStage3PerBlockMemoCaches();
  sched_model::ClearIsAchievableCache();
}

StageStepOutput EvaluateStages0To6Stage3Step(const RtlControlFlowGraph& sched2_cfg_x,
                                             const CompilationProfile& profile,
                                             const StageAssignments& assignments,
                                             bool verify_sched_replay, bool emit_stage3_choices,
                                             const StageGuidance& guidance) {
  if (sched2_cfg_x.rpo_blocks.empty()) {
    return MakeStage3Failure("Pass03 (kGreg) received empty CFG");
  }
  thread_local BoundedFingerprintMemo<Stage3OuterMemoEntry, kStageMemoCapacity> outer_cache;
  const uint64_t outer_fp = FingerprintStage3OuterInput(
      sched2_cfg_x, profile, assignments, verify_sched_replay, emit_stage3_choices, guidance);
  if (const Stage3OuterMemoEntry* hit = outer_cache.Find(
          outer_fp,
          [&](const Stage3OuterMemoEntry& e) {
            return e.verify == verify_sched_replay && e.emit == emit_stage3_choices &&
                   e.assignments == assignments && StageProfileFlagsEqual(e.profile, profile) &&
                   e.preferred_orders == guidance.preferred_input_insn_order &&
                   e.suppress_choice_blocks == guidance.suppress_choice_blocks &&
                   RtlCfgsStructurallyEqual(e.sched2_in, sched2_cfg_x);
          });
      hit != nullptr) {
    return hit->out;
  }
  auto store_outer = [&](StageStepOutput out_step) -> StageStepOutput {
    Stage3OuterMemoEntry slot;
    slot.profile = profile;
    slot.verify = verify_sched_replay;
    slot.emit = emit_stage3_choices;
    slot.assignments = assignments;
    slot.preferred_orders = guidance.preferred_input_insn_order;
    slot.suppress_choice_blocks = guidance.suppress_choice_blocks;
    slot.sched2_in = sched2_cfg_x;
    slot.out = out_step;
    outer_cache.Insert(outer_fp, std::move(slot));
    return out_step;
  };
  const ParsedCompilerFlags flags = ParseProfileFlags(profile);
  const bool runs_sched2 = flags.RunsSched2();

  constexpr size_t kStage3AuxMemoCapacity = 256;
  thread_local BoundedFingerprintMemo<Stage3LiveMemoEntry, kStage3AuxMemoCapacity> live_cache;
  thread_local BoundedFingerprintMemo<Stage3StepMemoEntry, kStage3AuxMemoCapacity> step_cache;
  StageStepOutput step;
  std::vector<ChoicePoint>* choices_out = emit_stage3_choices ? &step.choice_points : nullptr;
  RtlControlFlowGraph cfg;
  const uint64_t live_fp = FingerprintRtlCfg(sched2_cfg_x, profile, /*salt=*/0);
  if (const Stage3LiveMemoEntry* lhit =
          live_cache.Find(live_fp,
                          [&](const Stage3LiveMemoEntry& e) {
                            return StageProfileFlagsEqual(e.profile, profile) &&
                                   RtlCfgsStructurallyEqual(e.live_input, sched2_cfg_x);
                          });
      lhit != nullptr) {
    cfg = lhit->live_cfg;
  } else {
    cfg = sched2_cfg_x;
    ReconstructRtlLiveness(&cfg, profile, {.reload_completed = true, .update_reg_notes = false});
    Stage3LiveMemoEntry lslot;
    lslot.profile = profile;
    lslot.live_input = sched2_cfg_x;
    lslot.live_cfg = cfg;
    live_cache.Insert(live_fp, std::move(lslot));
  }
  const bool has_synth_guidance = GuidanceHasSynthRetvalTokens(guidance);
  uint64_t step_fp = 0;
  if (runs_sched2) {
    cfg = InvertScheduleBlockWithChoices(cfg, profile, assignments, choices_out, guidance);
    if (cfg.rpo_blocks.empty()) {
      return store_outer(MakeStage3Failure("Pass03 InvertScheduleBlock failed"));
    }
    step_fp = FingerprintRtlCfg(cfg, profile,
                                outer_fp ^ (static_cast<uint64_t>(has_synth_guidance) << 2));
    if (const Stage3StepMemoEntry* shit = step_cache.Find(
            step_fp,
            [&](const Stage3StepMemoEntry& e) {
              return e.verify == verify_sched_replay && e.emit == emit_stage3_choices &&
                     e.has_synth_guidance == has_synth_guidance && e.assignments == assignments &&
                     StageProfileFlagsEqual(e.profile, profile) &&
                     e.suppress_choice_blocks == guidance.suppress_choice_blocks &&
                     (!has_synth_guidance ||
                      e.synth_guidance_orders == guidance.preferred_input_insn_order) &&
                     RtlCfgsStructurallyEqual(e.sched2_in, sched2_cfg_x) &&
                     RtlCfgsStructurallyEqual(e.after_unsched, cfg);
            });
        shit != nullptr) {
      return store_outer(shit->out);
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
    Stage3StepMemoEntry slot;
    slot.profile = profile;
    slot.verify = verify_sched_replay;
    slot.emit = emit_stage3_choices;
    slot.has_synth_guidance = has_synth_guidance;
    slot.assignments = assignments;
    if (has_synth_guidance) {
      slot.synth_guidance_orders = guidance.preferred_input_insn_order;
    }
    slot.suppress_choice_blocks = guidance.suppress_choice_blocks;
    slot.sched2_in = sched2_cfg_x;
    slot.after_unsched = after_unsched_snapshot;
    slot.out = step;
    step_cache.Insert(step_fp, std::move(slot));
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
  const bool verify_combine_replay = verify_sched_replay && options.verify_combine_replay;
  const bool verify_flow_replay = verify_sched_replay && options.verify_flow_replay;
  const int start_rank = StagePassRank(options.start_pass);
  const int target_rank = StagePassRank(target_pass);

  const bool emit_stage0_final_note_choices = (target_rank <= StagePassRank(RtlPassKind::kFlow));
  const bool emit_stage0_combine_use_anchors = (target_rank <= StagePassRank(RtlPassKind::kCse2));

  auto stage0 = MakeStage0Adapter([profile, opt_enabled, sched1_enabled, sched2_enabled,
                                   emit_stage0_final_note_choices, emit_stage0_combine_use_anchors](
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
    if (opt_enabled && emit_stage0_final_note_choices) {
      sched_model::ApplyStage0FinalNoteChoices(&y, profile, assignments, &step.choice_points,
                                               emit_stage0_combine_use_anchors);
    }
    step.ok = true;
    step.cfg = std::move(y);
    return step;
  });

  std::vector<std::unique_ptr<PipelineStageAdapter>> stages;
  stages.reserve(8);

  if (start_rank >= StagePassRank(RtlPassKind::kDbr) &&
      target_rank <= StagePassRank(RtlPassKind::kJump2)) {
    stages.push_back(MakePipelineStageAdapter(
        PipelineStage::kStage1DbrSchedule,
        [profile, dbr_enabled](const RtlControlFlowGraph& in,
                               const StageAssignments& assignments) -> StageStepOutput {
          return EvaluateStage1DbrCached(in, profile, assignments, dbr_enabled);
        }));
  }

  const bool emit_stage2_attr_choices = (target_rank <= StagePassRank(RtlPassKind::kGreg));
  const bool emit_stage3_and_birthing_choices = (target_rank <= StagePassRank(RtlPassKind::kLreg));
  const bool emit_stage4_choices =
      opt_enabled && sched1_enabled && (target_rank <= StagePassRank(RtlPassKind::kCombine));
  const bool canonicalize_stage4_flow_notes =
      opt_enabled && (target_rank <= StagePassRank(RtlPassKind::kCse2));
  const bool emit_stage4_authentic_local_refs =
      opt_enabled && verify_alloc_replay && (target_rank <= StagePassRank(RtlPassKind::kCse2));
  const bool emit_stage5_choices = (target_rank <= StagePassRank(RtlPassKind::kFlow));
  const bool emit_stage6_choices = (target_rank <= StagePassRank(RtlPassKind::kFlow));
  const bool track_insn_provenance = (target_rank <= StagePassRank(RtlPassKind::kSched));
  const bool track_stage6_insn_provenance = (target_rank <= StagePassRank(RtlPassKind::kFlow));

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
    stages.push_back(MakeGuidedPipelineStageAdapter(
        PipelineStage::kStage4GregReload,
        [profile, opt_enabled, verify_alloc_replay, track_insn_provenance, emit_stage4_choices,
         canonicalize_stage4_flow_notes, emit_stage4_authentic_local_refs](
            const RtlControlFlowGraph& in, const StageAssignments& assignments,
            const StageGuidance& guidance) -> StageStepOutput {
          return EvaluateStage4GregCached(in, profile, assignments, opt_enabled,
                                          verify_alloc_replay, track_insn_provenance,
                                          emit_stage4_choices, canonicalize_stage4_flow_notes,
                                          emit_stage4_authentic_local_refs, guidance);
        },
        /*accepts_order_refinement=*/false));
  }

  if (start_rank >= StagePassRank(RtlPassKind::kLreg) &&
      target_rank <= StagePassRank(RtlPassKind::kSched)) {
    const bool canonicalize_o1_flow_notes =
        opt_enabled && !sched1_enabled && (target_rank <= StagePassRank(RtlPassKind::kCse2));
    stages.push_back(MakePipelineStageAdapter(
        PipelineStage::kStage5LregLocalAlloc,
        [profile, opt_enabled, verify_alloc_replay, track_insn_provenance, emit_stage5_choices,
         canonicalize_o1_flow_notes](const RtlControlFlowGraph& in,
                                     const StageAssignments& assignments) -> StageStepOutput {
          return EvaluateStage5LregCached(in, profile, assignments, opt_enabled,
                                          verify_alloc_replay, track_insn_provenance,
                                          emit_stage5_choices, canonicalize_o1_flow_notes);
        }));
  }

  if (start_rank >= StagePassRank(RtlPassKind::kSched) &&
      target_rank <= StagePassRank(RtlPassKind::kCombine)) {
    const bool stage6_accepts_order_refinement =
        sched1_enabled && target_rank < StagePassRank(RtlPassKind::kCombine);
    stages.push_back(MakeGuidedPipelineStageAdapter(
        PipelineStage::kStage6Sched1PreAlloc,
        [profile, sched1_enabled, verify_sched_replay, track_stage6_insn_provenance,
         emit_stage6_choices](const RtlControlFlowGraph& in, const StageAssignments& assignments,
                              const StageGuidance& guidance) -> StageStepOutput {
          return EvaluateStage6Sched1Cached(in, profile, assignments, sched1_enabled,
                                            verify_sched_replay, track_stage6_insn_provenance,
                                            emit_stage6_choices, guidance);
        },
        /*accepts_order_refinement=*/stage6_accepts_order_refinement));
  }

  if (start_rank >= StagePassRank(RtlPassKind::kCombine) &&
      target_rank <= StagePassRank(RtlPassKind::kFlow)) {
    stages.push_back(MakeGuidedPipelineStageAdapter(
        PipelineStage::kStage7Combine,
        [profile, opt_enabled, verify_combine_replay](
            const RtlControlFlowGraph& in, const StageAssignments& assignments,
            const StageGuidance& guidance) -> StageStepOutput {
          return EvaluateStage7CombineCached(in, profile, assignments, opt_enabled,
                                             verify_combine_replay, guidance);
        },
        /*accepts_order_refinement=*/false));
  }

  if (start_rank >= StagePassRank(RtlPassKind::kFlow) &&
      target_rank <= StagePassRank(RtlPassKind::kCse2)) {
    stages.push_back(MakeGuidedPipelineStageAdapter(
        PipelineStage::kStage8Flow,
        [profile, verify_flow_replay](const RtlControlFlowGraph& in,
                                      const StageAssignments& assignments,
                                      const StageGuidance& guidance) -> StageStepOutput {
          return EvaluateStage8FlowCached(in, profile, assignments, verify_flow_replay, guidance);
        },
        /*accepts_order_refinement=*/false));
  }

  return PipelineSolver(std::move(stage0), std::move(stages));
}

namespace stages_0_6_internal {

std::vector<std::pair<size_t, size_t>> BuildLocalAllocOverlapMustPrecedeForBlock(
    const RtlBasicBlock& blk, const LocalBlockAllocModel& model,
    const absl::btree_map<int, int>& sim_hr,
    const absl::btree_map<std::pair<size_t, size_t>, int>& sim_scratch_hr) {
  return ::rom_nom_nom::lifter::BuildLocalAllocOverlapMustPrecedeForBlock(blk, model, sim_hr,
                                                                          sim_scratch_hr);
}

LocalAllocReplayCheckResult CheckLocalAllocReplayAndExtractMustPrecede(
    const RtlControlFlowGraph& lreg_cfg, const CompilationProfile& profile) {
  return ::rom_nom_nom::lifter::CheckLocalAllocReplayAndExtractMustPrecedeImpl(lreg_cfg, profile);
}

void ApplyPreferredOutputDeadNoteOrders(RtlControlFlowGraph* cfg, const StageGuidance& guidance) {
  ::rom_nom_nom::lifter::ApplyPreferredOutputDeadNoteOrders(cfg, guidance);
}

std::vector<std::vector<size_t>> BuildGlobalAllocGuidanceForSingleMismatchSite(
    const RtlControlFlowGraph& greg_cfg, size_t b, int regno, int target_hr, int sim_hr, int nregs,
    const CompilationProfile& profile) {
  GlobalAllocMismatchSite site;
  site.regno = regno;
  site.target_hr = target_hr;
  site.sim_hr = sim_hr;
  site.nregs = nregs;
  site.blocks_referenced.insert(b);
  return ::rom_nom_nom::lifter::BuildGlobalAllocGuidancePermutations(greg_cfg, b, {site}, profile);
}

void ApplyStage4ConstDoubleInitHoistChoices(RtlControlFlowGraph* lreg_cfg,
                                            const StageAssignments& assignments,
                                            std::vector<ChoicePoint>* out_choices) {
  ::rom_nom_nom::lifter::ApplyStage4ConstDoubleInitHoistChoicesImpl(lreg_cfg, assignments,
                                                                    out_choices);
}

void ApplyStage4AuthenticLocalRefsChoices(
    RtlControlFlowGraph* lreg_cfg, const CompilationProfile& profile,
    const StageAssignments& assignments, const StageGuidance& guidance,
    std::vector<ChoicePoint>* out_choices,
    std::optional<size_t>* out_unpaired_libcall_conflict_block) {
  ::rom_nom_nom::lifter::ApplyStage4AuthenticLocalRefsChoicesImpl(
      lreg_cfg, profile, assignments, guidance, out_choices, out_unpaired_libcall_conflict_block);
}

void CanonicalizeStage4FlowNotesForCse2(RtlControlFlowGraph* lreg_cfg,
                                        const CompilationProfile& profile) {
  ::rom_nom_nom::lifter::CanonicalizeStage4FlowNotesForCse2Impl(lreg_cfg, profile);
}

std::optional<size_t> FindStage8LocalRefInflationConflictBlock(
    const RtlControlFlowGraph& in, const RtlControlFlowGraph& pre_flow_cfg,
    const CompilationProfile& profile, const StageGuidance& guidance) {
  return ::rom_nom_nom::lifter::FindStage8LocalRefInflationConflictBlockImpl(in, pre_flow_cfg,
                                                                             profile, guidance);
}

absl::btree_set<int> CollectSpeculativeB0RoundTripCallArgConflictRegs(
    const RtlControlFlowGraph& lreg_cfg, const absl::btree_set<int>& auth_mismatched_pseudos,
    const CompilationProfile& profile) {
  return ::rom_nom_nom::lifter::CollectSpeculativeB0RoundTripCallArgConflictRegs(
      lreg_cfg, auth_mismatched_pseudos, profile);
}

bool VerifySched1ReplaySidebandMatch(const RtlControlFlowGraph& in,
                                     const RtlControlFlowGraph& replayed,
                                     ConflictWitness* conflict) {
  return ::rom_nom_nom::lifter::VerifySched1ReplaySidebandMatchImpl(in, replayed, conflict);
}

std::vector<std::vector<size_t>> BuildSched1GuidancePermutations(
    const RtlControlFlowGraph& in_cfg, const RtlControlFlowGraph& replayed_cfg, size_t block_idx,
    const CompilationProfile& profile, const StageGuidance& guidance) {
  return ::rom_nom_nom::lifter::BuildSched1GuidancePermutations(in_cfg, replayed_cfg, block_idx,
                                                                profile, guidance);
}

}  // namespace stages_0_6_internal

}  // namespace rom_nom_nom::lifter
