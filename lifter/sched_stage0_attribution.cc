#include "lifter/sched_stage0_attribution.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "core/compiler_flags.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "lifter/post_reload_noop_move_model.h"
#include "lifter/rtl_liveness.h"
#include "lifter/sched_model.h"
#include "lifter/sched_post_reload_projection.h"
#include "lifter/sched_stage0_post_reload_internal.h"

namespace rom_nom_nom::lifter::sched_model {

using detail::BuildPreferredSched1OrderInBase;
using detail::ClassifyInsnKind;
using detail::CollectFullRegDefs;
using detail::CollectInsnRegReadDefDeaths;
using detail::CollectRegReads;
using detail::CollectSched2ObstructedMemRegEquivAdditions;
using detail::FindStage0Sched2PreimageCandidates;
using detail::FindUniqueInitPosForStoreInSeq;
using detail::HasLoadEquivInvalidatorMovedIntoWindow;
using detail::HasMatchingMemRegEquivNote;
using detail::HasRegDeadNoteCovering;
using detail::HasStoreEquivInvalidatorMovedIntoWindow;
using detail::InsnRegReadDefDeaths;
using detail::IsAbiCallInterfaceHardReg;
using detail::IsCrossClassFprToGprCopyReloadInheritedRead;
using detail::IsSpillStoreCopyReloadInheritedRead;
using detail::kMipsArgRegFirst;
using detail::kMipsArgRegLast;
using detail::kMipsFpArgRegFirst;
using detail::kMipsFpArgRegLast;
using detail::kMipsFpRegFirst;
using detail::kMipsFpRegLast;
using detail::kMipsFramePointerRegno;
using detail::kMipsReturnAddrRegno;
using detail::kMipsStackPointerRegno;
using detail::MemrefUsedBetweenForPostReloadGate;
using detail::ModeByteSize;
using detail::NormalizeMemForRegEquivMatch;
using detail::PatternDefinesHardRegSpan;
using detail::PatternReadsHardRegSpan;
using detail::SameAddrIgnoringRegNames;
using detail::SameMemSlotIgnoringRegNames;
using detail::SingleSetOf;
using detail::StackSlotAccess;
using detail::StackSlotKey;
using detail::Stage0MemEquivAddition;
using detail::TryExtractPlainStackSlotOffset;
using detail::TryMatchEarlyclobberDiOutputReload;
using detail::TryParsePlainStackSlotMove;
using detail::ValidateEquivMemForPostReloadGate;

namespace {

bool BlockHasSequenceInsn(const RtlBasicBlock& blk) {
  for (const std::string& raw : blk.instructions) {
    if (auto p = ParsePatternAndNotes(raw); p.ok() && p->pattern.op == RtlOp::kSequence) {
      return true;
    }
  }
  return false;
}

void SyncBlockPreservingCallFusage(RtlBasicBlock* blk) {
  const size_t n = blk->instructions.size();
  std::vector<std::optional<std::vector<RtlExpr>>> saved(n);
  for (size_t i = 0; i < n && i < blk->rtl_insns.size(); ++i) {
    if (blk->rtl_insns[i].has_explicit_call_fusage) saved[i] = blk->rtl_insns[i].call_fusage;
  }
  blk->SyncRtlInsnsFromInstructions();
  for (size_t i = 0; i < n && i < blk->rtl_insns.size(); ++i) {
    if (saved[i].has_value() && !blk->rtl_insns[i].has_explicit_call_fusage) {
      blk->rtl_insns[i].has_explicit_call_fusage = true;
      blk->rtl_insns[i].call_fusage = std::move(*saved[i]);
    }
  }
}

void CommitAttributedNotesToBlock(const ParsedSchedRegion& base_region,
                                  const std::vector<Insn>& updated_base,
                                  const absl::btree_set<int>& touched_sched_idxs,
                                  RtlBasicBlock* orig_blk) {
  for (int si : touched_sched_idxs) {
    const size_t orig_idx = base_region.sched_orig_indices[static_cast<size_t>(si)];
    const RtlPatternAndNotes& upd = updated_base[static_cast<size_t>(si)].pn;
    orig_blk->instructions[orig_idx] = FormatGccPrintRtlPatternAndNotes(
        upd.pattern, upd.reg_notes, upd.bracketed_notes, /*call_fusage=*/{});
  }
  SyncBlockPreservingCallFusage(orig_blk);
}

// Returns the subset of general `local-alloc.c:1266-1300, 1851-1886`
// (`combine_regs`) RMW split candidates in `body` whose destination is a
// call-used hard register (`mm.CallUsed(r)`). Call-used hard registers never
// hold call-crossing user accumulators (`local-alloc.c:2106`, `global.c:927`),
// so separating them from callee-saved multi-set accumulators prevents spurious
// splits from distorting `sched.c:2490` (`birthing_insn_p`) priorities.
absl::btree_set<int> CollectCallUsedGeneralCombineRegsRmwSplits(
    absl::Span<const Insn> body, const Sched1ProjectionContext& base_ctx,
    const absl::btree_set<int>& live_at_end_s2, const MachineModel& mm) {
  Sched1ProjectionContext all_ctx = base_ctx;
  all_ctx.allow_post_call_combine_regs_split = true;
  all_ctx.allow_general_combine_regs_split = true;
  all_ctx.forced_combine_regs_split_body_indices.clear();
  const Sched1ProjectionView all_view =
      ProjectPostReloadBlockToSched1View(body, mm, live_at_end_s2, all_ctx);
  absl::btree_set<int> call_used_splits;
  for (int body_idx : all_view.implicit_combine_regs_split_orig_indices) {
    if (body_idx < 0 || body_idx >= static_cast<int>(body.size())) {
      continue;
    }
    const RtlExpr* s = SingleSetOf(body[static_cast<size_t>(body_idx)].pn.pattern);
    if (s != nullptr && s->SetDest().op == RtlOp::kReg && s->SetDest().RegNo() >= 0 &&
        s->SetDest().RegNo() < kMipsFirstPseudoRegister && mm.CallUsed(s->SetDest().RegNo())) {
      call_used_splits.insert(body_idx);
    }
  }
  return call_used_splits;
}

// Finds a minimal subset of block-local `local-alloc.c:1266-1300, 1851-1886`
// (`combine_regs`) RMW body indices whose implicit `(REG_DEAD r)` splits
// restore `Phase::kSched1` achievability (`sched.c:1732`, `sched.c:2490`) on a
// body that is otherwise non-achievable without those splits. Returns empty if
// `body` is already achievable without splitting or cannot be made achievable.
absl::btree_set<int> SelectMinimalCombineRegsRmwSplits(absl::Span<const Insn> body,
                                                       const Sched1ProjectionContext& base_ctx,
                                                       const absl::btree_set<int>& live_at_end_s2,
                                                       const MachineModel& mm,
                                                       bool allow_general = true) {
  Sched1ProjectionContext unsplit_ctx = base_ctx;
  unsplit_ctx.allow_post_call_combine_regs_split = false;
  unsplit_ctx.allow_call_used_general_combine_regs_split = false;
  unsplit_ctx.allow_general_combine_regs_split = false;
  unsplit_ctx.forced_combine_regs_split_body_indices.clear();
  const Sched1ProjectionView unsplit_view =
      ProjectPostReloadBlockToSched1View(body, mm, live_at_end_s2, unsplit_ctx);
  if (unsplit_view.core_insns.size() <= 1 ||
      IsAchievable(unsplit_view.core_insns, unsplit_view.facts_s1, mm, Phase::kSched1,
                   unsplit_view.live_at_end_s1)) {
    return {};
  }

  auto shrink_minimal = [&](absl::btree_set<int> kept) -> absl::btree_set<int> {
    const std::vector<int> cands(kept.rbegin(), kept.rend());
    for (int idx : cands) {
      if (kept.size() <= 1) {
        break;
      }
      Sched1ProjectionContext trial_ctx = unsplit_ctx;
      trial_ctx.forced_combine_regs_split_body_indices = kept;
      trial_ctx.forced_combine_regs_split_body_indices.erase(idx);
      const Sched1ProjectionView trial_view =
          ProjectPostReloadBlockToSched1View(body, mm, live_at_end_s2, trial_ctx);
      if (trial_view.core_insns.size() > 1 &&
          IsAchievable(trial_view.core_insns, trial_view.facts_s1, mm, Phase::kSched1,
                       trial_view.live_at_end_s1)) {
        kept.erase(idx);
      }
    }
    return kept;
  };

  // Prefer the narrower post-call `combine_regs` split set first
  // (`sched.c:1732`, `local-alloc.c:1266-1300`), then call-used general RMWs
  // (excluding callee-saved accumulators), then all general RMWs, before
  // falling back to bounded forward greedy addition when splitting an unrelated
  // callee-saved accumulator breaks `IsAchievable` (`sched.c:2490`).
  absl::btree_set<int> all_general_cands;
  for (bool try_general : {false, true}) {
    if (try_general && !allow_general) {
      break;
    }
    Sched1ProjectionContext all_ctx = base_ctx;
    all_ctx.allow_post_call_combine_regs_split = true;
    all_ctx.allow_call_used_general_combine_regs_split = false;
    all_ctx.allow_general_combine_regs_split = try_general;
    all_ctx.forced_combine_regs_split_body_indices.clear();
    const Sched1ProjectionView candidate_view =
        ProjectPostReloadBlockToSched1View(body, mm, live_at_end_s2, all_ctx);
    if (try_general) {
      all_general_cands.insert(candidate_view.implicit_combine_regs_split_orig_indices.begin(),
                               candidate_view.implicit_combine_regs_split_orig_indices.end());
    }
    if (candidate_view.core_insns.size() > 1 &&
        !candidate_view.implicit_combine_regs_split_orig_indices.empty() &&
        IsAchievable(candidate_view.core_insns, candidate_view.facts_s1, mm, Phase::kSched1,
                     candidate_view.live_at_end_s1)) {
      return shrink_minimal(
          absl::btree_set<int>(candidate_view.implicit_combine_regs_split_orig_indices.begin(),
                               candidate_view.implicit_combine_regs_split_orig_indices.end()));
    }
  }
  if (!allow_general || all_general_cands.empty()) {
    return {};
  }

  const absl::btree_set<int> call_used_cands =
      CollectCallUsedGeneralCombineRegsRmwSplits(body, base_ctx, live_at_end_s2, mm);
  if (!call_used_cands.empty() && call_used_cands.size() < all_general_cands.size()) {
    Sched1ProjectionContext cu_ctx = unsplit_ctx;
    cu_ctx.forced_combine_regs_split_body_indices = call_used_cands;
    const Sched1ProjectionView cu_view =
        ProjectPostReloadBlockToSched1View(body, mm, live_at_end_s2, cu_ctx);
    if (cu_view.core_insns.size() > 1 && IsAchievable(cu_view.core_insns, cu_view.facts_s1, mm,
                                                      Phase::kSched1, cu_view.live_at_end_s1)) {
      return shrink_minimal(call_used_cands);
    }
  }

  if (all_general_cands.size() > 1 && all_general_cands.size() <= 16) {
    auto count_view_diffs = [&](const Sched1ProjectionView& v) -> int {
      const std::vector<int> ord = ScheduleSched1ViewCoreOrder(v, mm);
      if (ord.size() != v.core_insns.size()) {
        return static_cast<int>(v.core_insns.size());
      }
      int d = 0;
      for (int i = 0; i < static_cast<int>(ord.size()); ++i) {
        if (ord[static_cast<size_t>(i)] != i) {
          ++d;
        }
      }
      return d;
    };
    absl::btree_set<int> chosen;
    int cur_diffs = count_view_diffs(unsplit_view);
    constexpr int kMaxGreedySteps = 4;
    for (int step = 0; step < kMaxGreedySteps; ++step) {
      int best_idx = -1;
      int best_diffs = cur_diffs;
      for (int idx : all_general_cands) {
        if (chosen.contains(idx)) {
          continue;
        }
        Sched1ProjectionContext trial_ctx = unsplit_ctx;
        trial_ctx.forced_combine_regs_split_body_indices = chosen;
        trial_ctx.forced_combine_regs_split_body_indices.insert(idx);
        const Sched1ProjectionView trial_view =
            ProjectPostReloadBlockToSched1View(body, mm, live_at_end_s2, trial_ctx);
        if (trial_view.core_insns.size() <= 1) {
          continue;
        }
        if (IsAchievable(trial_view.core_insns, trial_view.facts_s1, mm, Phase::kSched1,
                         trial_view.live_at_end_s1)) {
          chosen.insert(idx);
          return shrink_minimal(std::move(chosen));
        }
        const int nd = count_view_diffs(trial_view);
        if (nd < best_diffs) {
          best_diffs = nd;
          best_idx = idx;
        }
      }
      if (best_idx < 0) {
        break;
      }
      chosen.insert(best_idx);
      cur_diffs = best_diffs;
    }
  }
  return {};
}

struct ConstDoubleLoadSpan {
  size_t orig_start = 0;
  size_t orig_len = 0;
  std::string replacement_rtl;
};

RtlExpr MakeVoidConstDoubleExpr(int64_t lo_word, int64_t hi_word) {
  RtlExpr cd;
  cd.op = RtlOp::kConstDouble;
  cd.mode = RtlMachineMode::kNone;
  cd.children = {RtlExpr::MakeCc0()};
  cd.int_val = lo_word;
  cd.int_val_high = hi_word;
  return cd;
}

bool HasRegUnusedNote(const std::vector<RtlRegNote>& notes) {
  for (const RtlRegNote& note : notes) {
    if (note.kind == RtlMachineMode::kRegUnused) {
      return true;
    }
  }
  return false;
}

bool IsPlainNonSpecialSiGprDest(const RtlExpr& expr, int* out_reg) {
  if (expr.op != RtlOp::kReg || expr.IsArgPointerReg() || expr.mode != RtlMachineMode::kSi ||
      expr.flags.volatil || expr.flags.integrated) {
    return false;
  }
  const int r = expr.RegNo();
  if (r < 2 || r > 25) {
    return false;
  }
  *out_reg = r;
  return true;
}

std::vector<ConstDoubleLoadSpan> CollectConstDoubleLoadSpans(const RtlBasicBlock& orig_blk) {
  const size_t n = orig_blk.instructions.size();
  std::vector<RtlPatternAndNotes> parsed(n);
  std::vector<bool> ok(n, false);
  for (size_t i = 0; i < n; ++i) {
    auto pn = ParsePatternAndNotes(orig_blk.instructions[i]);
    if (pn.ok() && pn->pattern.op != RtlOp::kSequence) {
      parsed[i] = std::move(*pn);
      ok[i] = true;
    }
  }

  // `varasm.c:1857-1895` (`immed_double_const`), `config/mips/mips.md:3208-3221`
  // (`large_int`), `config/mips/mips.c:1047-1057` (`mips_move_1word`): unsigned
  // 32-bit immediates with bit 31 set (`v < 0`) are represented as
  // `(const_double:VOID (cc0) v 0)`, never split by `large_int`, and emitted as
  // `li $r, v` -> GAS `lui $r, HI>>16; ori $r, $r, LO`.
  std::vector<ConstDoubleLoadSpan> spans;
  for (size_t i = 0; i + 1 < n; ++i) {
    if (!ok[i] || !ok[i + 1]) {
      continue;
    }
    const RtlExpr& p0 = parsed[i].pattern;
    const RtlExpr& p1 = parsed[i + 1].pattern;
    int r0 = -1;
    int r1 = -1;
    if (!p0.IsSet() || !p1.IsSet() || !IsPlainNonSpecialSiGprDest(p0.SetDest(), &r0) ||
        !IsPlainNonSpecialSiGprDest(p1.SetDest(), &r1) || r1 != r0 ||
        p0.SetSrc().op != RtlOp::kConstInt || p1.SetSrc().op != RtlOp::kIor ||
        p1.SetSrc().mode != RtlMachineMode::kSi || p1.SetSrc().children.size() != 2 ||
        p1.SetSrc().children[0].op != RtlOp::kReg ||
        p1.SetSrc().children[0].mode != RtlMachineMode::kSi ||
        p1.SetSrc().children[0].RegNo() != r0 || p1.SetSrc().children[1].op != RtlOp::kConstInt ||
        HasRegUnusedNote(parsed[i + 1].reg_notes)) {
      continue;
    }
    const int64_t hi = p0.SetSrc().int_val;
    const int64_t lo = p1.SetSrc().children[1].int_val;
    if (hi >= 0 || (hi & 0xffff) != 0 || lo <= 0 || lo > 0xffff) {
      continue;
    }
    const int32_t combined =
        static_cast<int32_t>(static_cast<uint32_t>(hi) | static_cast<uint32_t>(lo));
    if (combined >= 0) {
      continue;
    }
    RtlExpr set_expr = RtlExpr::MakeSet(RtlExpr::MakeReg(RtlMachineMode::kSi, r0),
                                        MakeVoidConstDoubleExpr(combined, 0));
    spans.push_back(ConstDoubleLoadSpan{
        .orig_start = i,
        .orig_len = 2,
        .replacement_rtl = FormatGccPrintRtlPatternAndNotes(set_expr, {}, {}, {}),
    });
    ++i;
  }
  return spans;
}

RtlBasicBlock ApplyConstDoubleSpansToBlock(const RtlBasicBlock& src_blk,
                                           absl::Span<const ConstDoubleLoadSpan> spans,
                                           const std::vector<bool>& mask) {
  absl::btree_map<size_t, size_t> start_to_span;
  for (size_t k = 0; k < spans.size(); ++k) {
    if (mask[k]) {
      start_to_span[spans[k].orig_start] = k;
    }
  }
  RtlBasicBlock out = src_blk;
  out.instructions.clear();
  out.instructions.reserve(src_blk.instructions.size());
  std::vector<std::optional<std::vector<RtlExpr>>> saved_fusage;
  saved_fusage.reserve(src_blk.instructions.size());

  size_t pos = 0;
  while (pos < src_blk.instructions.size()) {
    if (const auto it = start_to_span.find(pos); it != start_to_span.end()) {
      const ConstDoubleLoadSpan& sp = spans[it->second];
      out.instructions.push_back(sp.replacement_rtl);
      saved_fusage.push_back(std::nullopt);
      pos += sp.orig_len;
      continue;
    }
    out.instructions.push_back(src_blk.instructions[pos]);
    if (pos < src_blk.rtl_insns.size() && src_blk.rtl_insns[pos].has_explicit_call_fusage) {
      saved_fusage.push_back(src_blk.rtl_insns[pos].call_fusage);
    } else {
      saved_fusage.push_back(std::nullopt);
    }
    ++pos;
  }
  out.SyncRtlInsnsFromInstructions();
  for (size_t i = 0; i < out.rtl_insns.size() && i < saved_fusage.size(); ++i) {
    if (saved_fusage[i].has_value() && !out.rtl_insns[i].has_explicit_call_fusage) {
      out.rtl_insns[i].has_explicit_call_fusage = true;
      out.rtl_insns[i].call_fusage = std::move(*saved_fusage[i]);
    }
  }
  return out;
}

// Mirrors `function.c:3680` (`assign_parms`) + `sched.c:2469-2493, 4803-4821`
// (`birthing_insn_p`, post-reload noop self-move deletion): predicts deleted
// block-0 entry-argument self-moves whenever a downstream block or block-0
// self-loop can observe block-0 defs in `ComputeCfgSched1Context`, keeping
// `kSched1` `reg_n_sets` accounting aligned with Stages 1 and 3.
std::vector<int> PredictStage0RestoredB0ArgDefs(const RtlControlFlowGraph& cfg,
                                                const CompilationProfile& profile) {
  if (cfg.rpo_blocks.size() <= 1 &&
      (cfg.rpo_blocks.empty() || cfg.rpo_blocks[0].predecessors.empty())) {
    return {};
  }
  return post_reload_noop_model::PredictRestoredEntryArgSelfMoveRegs(cfg, profile);
}

}  // namespace

void CollapseSched1UnsplitConstDoubleLoads(RtlControlFlowGraph* cfg,
                                           const CompilationProfile& profile) {
  if (cfg == nullptr || cfg->rpo_blocks.empty()) {
    return;
  }
  std::vector<std::string> effective_flags;
  effective_flags.reserve(profile.c_flags.size() + 1);
  effective_flags.push_back(absl::StrCat("-O", profile.optimize_level));
  effective_flags.insert(effective_flags.end(), profile.c_flags.begin(), profile.c_flags.end());
  const ParsedCompilerFlags flags = ParsedCompilerFlags::Parse(effective_flags);
  const MachineModel mm = MachineModel::FromProfile(profile);
  if (flags.opt_level <= 0 || !flags.RunsSched1() || !flags.RunsSched2() || mm.Target64Bit()) {
    return;
  }

  RtlControlFlowGraph live_cfg = *cfg;
  ReconstructRtlLiveness(
      &live_cfg, profile,
      {.reload_completed = true, .update_reg_notes = false, .preserve_phantom_pseudos = false});
  const RegFacts facts_s2 = RegFacts::FromCfg(*cfg, profile, Phase::kSched2);
  const std::vector<int> restored_b0_args = PredictStage0RestoredB0ArgDefs(*cfg, profile);
  const CfgSched1Context cfg_ctx = ComputeCfgSched1Context(*cfg, live_cfg, mm, restored_b0_args);

  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    const RtlBasicBlock& orig_blk = cfg->rpo_blocks[b];
    if (BlockHasSequenceInsn(orig_blk)) {
      continue;
    }
    const ParsedSchedRegion base_region = ParseBlockForSchedModel(orig_blk, b, Phase::kSched2);
    if (!base_region.valid || base_region.has_mid_block_loop_barrier ||
        base_region.sched_block.size() <= 2) {
      continue;
    }
    const std::vector<ConstDoubleLoadSpan> spans = CollectConstDoubleLoadSpans(orig_blk);
    if (spans.empty()) {
      continue;
    }

    absl::btree_set<int> live_at_end_s2;
    for (int succ : orig_blk.successors) {
      if (const auto it = live_cfg.sideband.basic_block_live_at_start.find(succ);
          it != live_cfg.sideband.basic_block_live_at_start.end()) {
        live_at_end_s2.insert(it->second.begin(), it->second.end());
      }
    }
    const Sched1ProjectionContext base_proj_ctx = BuildSched1ProjectionContextForBlock(b, cfg_ctx);

    auto check_mask = [&](const std::vector<bool>& m, bool require_sched2_invert) -> bool {
      const RtlBasicBlock trial_blk = ApplyConstDoubleSpansToBlock(orig_blk, spans, m);
      const ParsedSchedRegion region = ParseBlockForSchedModel(trial_blk, b, Phase::kSched2);
      if (!region.valid || region.has_mid_block_loop_barrier || region.sched_block.size() <= 1) {
        return false;
      }
      if (require_sched2_invert &&
          !InvertBlockOrder(region.sched_block, facts_s2, mm, Phase::kSched2, live_at_end_s2)
               .has_value()) {
        return false;
      }
      const PostReloadBodyBounds bounds = FindPostReloadBodyBounds(region.sched_block, b);
      const int body_len = bounds.epilogue_begin - bounds.prologue_end;
      if (body_len <= 1) {
        return true;
      }
      std::vector<Insn> body;
      body.reserve(static_cast<size_t>(body_len));
      for (int i = bounds.prologue_end; i < bounds.epilogue_begin; ++i) {
        Insn insn = region.sched_block[static_cast<size_t>(i)];
        insn.luid = i - bounds.prologue_end;
        body.push_back(std::move(insn));
      }
      Sched1ProjectionContext proj_ctx = base_proj_ctx;
      proj_ctx.excluded_prologue_body_indices =
          FindInterleavedPrologueSaveBodyIndices(region.sched_block, bounds, b, mm);
      Sched1ProjectionContext unsplit_ctx = proj_ctx;
      unsplit_ctx.allow_post_call_combine_regs_split = false;
      unsplit_ctx.allow_general_combine_regs_split = false;
      const Sched1ProjectionView unsplit_view =
          ProjectPostReloadBlockToSched1View(body, mm, live_at_end_s2, unsplit_ctx);
      if (unsplit_view.core_insns.size() <= 1 ||
          IsAchievable(unsplit_view.core_insns, unsplit_view.facts_s1, mm, Phase::kSched1,
                       unsplit_view.live_at_end_s1)) {
        return true;
      }
      if (HasSched1AchievablePreimageForSched2Block(region.sched_block, b, bounds, unsplit_view,
                                                    unsplit_ctx, cfg_ctx, facts_s2, mm,
                                                    live_at_end_s2,
                                                    /*allow_pure_reader_reg_dead_transfer=*/true)) {
        return true;
      }
      if (!SelectMinimalCombineRegsRmwSplits(body, proj_ctx, live_at_end_s2, mm,
                                             /*allow_general=*/true)
               .empty()) {
        return true;
      }
      return false;
    };

    const std::vector<bool> empty_mask(spans.size(), false);
    if (check_mask(empty_mask, /*require_sched2_invert=*/false)) {
      continue;
    }

    std::vector<bool> mask(spans.size(), true);
    if (!check_mask(mask, /*require_sched2_invert=*/true)) {
      continue;
    }

    // Greedily drop any span not needed for `kSched1` achievability.
    for (size_t k = 0; k < spans.size(); ++k) {
      mask[k] = false;
      if (!check_mask(mask, /*require_sched2_invert=*/true)) {
        mask[k] = true;
      }
    }
    bool any_selected = false;
    for (bool bit : mask) {
      if (bit) {
        any_selected = true;
        break;
      }
    }
    if (!any_selected) {
      continue;
    }
    cfg->rpo_blocks[b] = ApplyConstDoubleSpansToBlock(cfg->rpo_blocks[b], spans, mask);
  }
}

namespace {

// If a later pure-reader store `j > i` of a resolved dead register `r`
// `(set (mem M) (reg r))` moves before `i` in the pre-`sched2` order, `r` no
// longer dies at `j`, so `local-alloc.c:540-603, 990-1000` (`validate_equiv_mem`)
// rejects any store-`REG_EQUIV (mem M)` note that Stage 0 speculatively attached
// to the initializer of `r`. Strips that spurious `REG_EQUIV (mem M)` note from
// `seq` and records every modified initializer index in `*touched_sched_idxs`.
void StripSpuriousStoreMemRegEquivForMovedReaders(
    absl::Span<const std::pair<int, int>> resolved_insn_regs, int prologue_end, int epilogue_begin,
    absl::Span<const InsnRegReadDefDeaths> insn_info, const PostReloadStackLayout& stack_layout,
    const MachineModel& mm, absl::Span<const int> pos_in_cand, std::vector<Insn>* seq,
    absl::btree_set<int>* touched_sched_idxs) {
  for (const auto& [i, r] : resolved_insn_regs) {
    for (int j = i + 1; j < epilogue_begin; ++j) {
      if (insn_info[static_cast<size_t>(j)].defs.contains(r)) {
        break;
      }
      if (!pos_in_cand.empty() &&
          pos_in_cand[static_cast<size_t>(j)] >= pos_in_cand[static_cast<size_t>(i)]) {
        continue;
      }
      const RtlExpr& jpat = (*seq)[static_cast<size_t>(j)].pn.pattern;
      if (jpat.op == RtlOp::kSet && jpat.children.size() == 2 && jpat.SetDest().op == RtlOp::kMem &&
          !jpat.SetDest().children.empty() && jpat.SetSrc().op == RtlOp::kReg &&
          !jpat.SetSrc().IsArgPointerReg() && jpat.SetSrc().RegNo() == r) {
        const int init_idx = FindUniqueInitPosForStoreInSeq(*seq, j, r, mm);
        if (init_idx >= prologue_end &&
            HasMatchingMemRegEquivNote((*seq)[static_cast<size_t>(init_idx)], jpat.SetDest(),
                                       stack_layout)) {
          auto& inotes = (*seq)[static_cast<size_t>(init_idx)].pn.reg_notes;
          inotes.erase(std::remove_if(inotes.begin(), inotes.end(),
                                      [&](const RtlRegNote& note) {
                                        return note.kind == RtlMachineMode::kRegEquiv &&
                                               SameMemSlotIgnoringRegNames(
                                                   note.datum, jpat.SetDest(), stack_layout);
                                      }),
                       inotes.end());
          touched_sched_idxs->insert(init_idx);
        }
      }
    }
  }
}

// `local-alloc.c:575-600, 1049-1055` (`validate_equiv_mem`): transferring
// `(REG_DEAD r)` onto `to_idx` invalidates any speculative Stage-0
// `(REG_EQUIV (mem M))` on `to_idx` itself (or on an earlier load `p` whose
// dest is still live at `to_idx` in `cand_in_base`) whenever `M` references a
// hard register covered by `r`.
void StripInvalidatedMemRegEquivAfterDeadTransfers(
    absl::Span<const std::pair<int, RtlRegNote>> dead_targets, int prologue_end,
    absl::Span<const int> cand_in_base, absl::Span<const int> pos_in_cand,
    absl::Span<const InsnRegReadDefDeaths> insn_info, const MachineModel& mm,
    std::vector<Insn>* seq, absl::btree_set<int>* touched_sched_idxs) {
  for (const auto& [to_idx, note] : dead_targets) {
    if (note.kind != RtlMachineMode::kRegDead || note.datum.op != RtlOp::kReg) {
      continue;
    }
    const int dead_r = note.datum.RegNo();
    if (dead_r < 0 || dead_r >= kMipsFirstPseudoRegister) {
      continue;
    }
    const int dead_nr = mm.HardRegNRegs(dead_r, note.datum.mode);
    auto mem_mentions_dead = [&](const RtlExpr& mem_expr) {
      for (int k = 0; k < dead_nr; ++k) {
        if (mem_expr.ContainsReg(dead_r + k)) {
          return true;
        }
      }
      return false;
    };
    const int to_pos = pos_in_cand[static_cast<size_t>(to_idx)];
    for (int p = to_pos; p >= prologue_end; --p) {
      const int si = cand_in_base[static_cast<size_t>(p)];
      auto& notes = (*seq)[static_cast<size_t>(si)].pn.reg_notes;
      const RtlExpr* s = SingleSetOf((*seq)[static_cast<size_t>(si)].pn.pattern);
      if (s == nullptr || s->SetDest().op != RtlOp::kReg ||
          s->SetDest().RegNo() >= kMipsFirstPseudoRegister) {
        continue;
      }
      const int dst_r = s->SetDest().RegNo();
      const int dst_nr = mm.HardRegNRegs(dst_r, s->SetDest().mode);
      bool dst_live_at_to = (p == to_pos);
      if (!dst_live_at_to) {
        dst_live_at_to = true;
        for (int q = p + 1; q <= to_pos; ++q) {
          const int qi = cand_in_base[static_cast<size_t>(q)];
          if (HasRegDeadNoteCovering((*seq)[static_cast<size_t>(qi)].pn.reg_notes, dst_r, mm)) {
            dst_live_at_to = false;
            break;
          }
          for (int k = 0; k < dst_nr; ++k) {
            if (insn_info[static_cast<size_t>(qi)].defs.contains(dst_r + k)) {
              dst_live_at_to = false;
              break;
            }
          }
          if (!dst_live_at_to) {
            break;
          }
        }
      }
      if (!dst_live_at_to) {
        continue;
      }
      std::vector<RtlRegNote> kept;
      kept.reserve(notes.size());
      bool removed = false;
      for (const RtlRegNote& n : notes) {
        if (n.kind == RtlMachineMode::kRegEquiv && n.datum.op == RtlOp::kMem &&
            mem_mentions_dead(n.datum)) {
          removed = true;
          continue;
        }
        kept.push_back(n);
      }
      if (removed) {
        notes = std::move(kept);
        touched_sched_idxs->insert(si);
      }
    }
  }
}

// Companion to `CollectSched2ObstructedMemRegEquivAdditions` (`local-alloc.c:575,
// 580, 589-599, 1049-1055`): strips speculative Stage-0 `REG_EQUIV (mem ...)`
// notes on non-incoming-arg `MEM` loads when `sched2` reordered `REG_DEAD base_r`
// or `REG_DEAD dst_r` so `validate_equiv_mem` spuriously passed in post-`sched2`
// order (`transferred_base`) while failing in the pre-`sched2` `kSched1`
// preimage (`cand_in_base`).
void StripSched2SpuriousLoadMemRegEquivNotes(
    int prologue_end, int epilogue_begin, absl::Span<const int> cand_in_base,
    absl::Span<const int> pos_in_cand, const RegFacts& facts_s2, const MachineModel& mm,
    const PostReloadStackLayout& stack_layout,
    const absl::btree_set<int>& excluded_prologue_body_indices, std::vector<Insn>* transferred_base,
    absl::btree_set<int>* stripped_equiv_targets) {
  const int n = static_cast<int>(transferred_base->size());
  if (static_cast<int>(cand_in_base.size()) != n || static_cast<int>(pos_in_cand.size()) != n) {
    return;
  }
  std::vector<InsnRegReadDefDeaths> info(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) {
    info[static_cast<size_t>(i)] =
        CollectInsnRegReadDefDeaths((*transferred_base)[static_cast<size_t>(i)], mm);
  }
  std::vector<Insn> cand_seq;
  cand_seq.reserve(static_cast<size_t>(n));
  for (int pos = 0; pos < n; ++pos) {
    cand_seq.push_back(
        (*transferred_base)[static_cast<size_t>(cand_in_base[static_cast<size_t>(pos)])]);
  }
  absl::btree_set<int> excluded_orig_ids;
  for (int i = 0; i < prologue_end; ++i) {
    excluded_orig_ids.insert(i);
  }
  for (int rel : excluded_prologue_body_indices) {
    excluded_orig_ids.insert(prologue_end + rel);
  }
  for (int oid = prologue_end; oid < epilogue_begin; ++oid) {
    if (excluded_orig_ids.contains(oid)) {
      continue;
    }
    const RtlExpr& pat = (*transferred_base)[static_cast<size_t>(oid)].pn.pattern;
    if (pat.op != RtlOp::kSet || pat.children.size() != 2 || pat.SetDest().op != RtlOp::kReg ||
        pat.SetSrc().op != RtlOp::kMem || pat.SetSrc().children.empty()) {
      continue;
    }
    const int dst_r = pat.SetDest().RegNo();
    if (dst_r < 0 || dst_r >= kMipsFirstPseudoRegister) {
      continue;
    }
    int64_t arg_off = 0;
    if (stack_layout.valid && TryExtractPlainStackSlotOffset(pat.SetSrc().children[0], &arg_off) &&
        arg_off >= stack_layout.frame_size) {
      continue;
    }
    if (!HasMatchingMemRegEquivNote((*transferred_base)[static_cast<size_t>(oid)], pat.SetSrc(),
                                    stack_layout)) {
      continue;
    }
    if (!HasLoadEquivInvalidatorMovedIntoWindow(
            oid, pat.SetSrc(), dst_r, prologue_end, epilogue_begin, *transferred_base, cand_in_base,
            pos_in_cand, info, facts_s2, mm, stack_layout, excluded_orig_ids,
            /*allow_moved_store_invalidator=*/true)) {
      continue;
    }
    const int cpos = pos_in_cand[static_cast<size_t>(oid)];
    if (ValidateEquivMemForPostReloadGate(cand_seq, cand_in_base, cpos, dst_r, pat.SetSrc(),
                                          facts_s2, mm, stack_layout, excluded_orig_ids)) {
      continue;
    }
    auto& notes = (*transferred_base)[static_cast<size_t>(oid)].pn.reg_notes;
    const RtlExpr norm_mem = NormalizeMemForRegEquivMatch(pat.SetSrc(), stack_layout);
    std::vector<RtlRegNote> kept;
    kept.reserve(notes.size());
    bool removed = false;
    for (const RtlRegNote& note : notes) {
      if (note.kind == RtlMachineMode::kRegEquiv &&
          (note.datum == pat.SetSrc() ||
           NormalizeMemForRegEquivMatch(note.datum, stack_layout) == norm_mem)) {
        removed = true;
        continue;
      }
      kept.push_back(note);
    }
    if (removed) {
      notes = std::move(kept);
      stripped_equiv_targets->insert(oid);
    }
  }
}

// Companion to `StripSched2SpuriousLoadMemRegEquivNotes` (`local-alloc.c:540-603,
// 990-1000` `validate_equiv_mem`, `memref_used_between_p`, `update_equiv_regs`):
// strips speculative Stage-0 `REG_EQUIV (mem ...)` notes placed on the unique
// initializer of a dying `MEM` store when `sched2` moved an address-base
// write/death, call, or overlapping `MEM` access out of `[init, store)` so
// `validate_equiv_mem` spuriously passed in post-`sched2` order while failing
// in the pre-`sched2` `kSched1` preimage (`cand_in_base`).
void StripSched2SpuriousStoreMemRegEquivNotes(
    int prologue_end, int epilogue_begin, absl::Span<const int> cand_in_base,
    absl::Span<const int> pos_in_cand, const RegFacts& facts_s2, const MachineModel& mm,
    const PostReloadStackLayout& stack_layout,
    const absl::btree_set<int>& excluded_prologue_body_indices, std::vector<Insn>* transferred_base,
    absl::btree_set<int>* stripped_equiv_targets) {
  const int n = static_cast<int>(transferred_base->size());
  if (static_cast<int>(cand_in_base.size()) != n || static_cast<int>(pos_in_cand.size()) != n) {
    return;
  }
  std::vector<InsnRegReadDefDeaths> info(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) {
    info[static_cast<size_t>(i)] =
        CollectInsnRegReadDefDeaths((*transferred_base)[static_cast<size_t>(i)], mm);
  }
  std::vector<Insn> cand_seq;
  cand_seq.reserve(static_cast<size_t>(n));
  for (int pos = 0; pos < n; ++pos) {
    cand_seq.push_back(
        (*transferred_base)[static_cast<size_t>(cand_in_base[static_cast<size_t>(pos)])]);
  }
  absl::btree_set<int> excluded_orig_ids;
  for (int i = 0; i < prologue_end; ++i) {
    excluded_orig_ids.insert(i);
  }
  for (int rel : excluded_prologue_body_indices) {
    excluded_orig_ids.insert(prologue_end + rel);
  }
  for (int oid = prologue_end; oid < epilogue_begin; ++oid) {
    if (excluded_orig_ids.contains(oid)) {
      continue;
    }
    const Insn& store_insn = (*transferred_base)[static_cast<size_t>(oid)];
    const RtlExpr& pat = store_insn.pn.pattern;
    if (pat.op != RtlOp::kSet || pat.children.size() != 2 || pat.SetDest().op != RtlOp::kMem ||
        pat.SetDest().children.empty() || pat.SetSrc().op != RtlOp::kReg ||
        pat.SetSrc().IsArgPointerReg()) {
      continue;
    }
    const int src_r = pat.SetSrc().RegNo();
    if (src_r < 0 || src_r >= kMipsFirstPseudoRegister ||
        !HasRegDeadNoteCovering(store_insn.pn.reg_notes, src_r, mm)) {
      continue;
    }
    const int store_pos = pos_in_cand[static_cast<size_t>(oid)];
    const int init_pos = FindUniqueInitPosForStoreInSeq(cand_seq, store_pos, src_r, mm);
    if (init_pos < 0) {
      continue;
    }
    const int init_oid = cand_in_base[static_cast<size_t>(init_pos)];
    if (!HasMatchingMemRegEquivNote((*transferred_base)[static_cast<size_t>(init_oid)],
                                    pat.SetDest(), stack_layout)) {
      continue;
    }
    if (!HasStoreEquivInvalidatorMovedIntoWindow(
            oid, init_pos, pat.SetDest(), prologue_end, epilogue_begin, *transferred_base,
            cand_in_base, pos_in_cand, info, facts_s2, mm, stack_layout, excluded_orig_ids)) {
      continue;
    }
    const bool valid_in_cand =
        ValidateEquivMemForPostReloadGate(cand_seq, cand_in_base, init_pos, src_r, pat.SetDest(),
                                          facts_s2, mm, stack_layout, excluded_orig_ids) &&
        !MemrefUsedBetweenForPostReloadGate(cand_seq, cand_in_base, init_pos, store_pos,
                                            pat.SetDest(), facts_s2, stack_layout,
                                            excluded_orig_ids);
    if (valid_in_cand) {
      continue;
    }
    auto& notes = (*transferred_base)[static_cast<size_t>(init_oid)].pn.reg_notes;
    const RtlExpr norm_mem = NormalizeMemForRegEquivMatch(pat.SetDest(), stack_layout);
    std::vector<RtlRegNote> kept;
    kept.reserve(notes.size());
    bool removed = false;
    for (const RtlRegNote& note : notes) {
      if (note.kind == RtlMachineMode::kRegEquiv &&
          (note.datum == pat.SetDest() ||
           NormalizeMemForRegEquivMatch(note.datum, stack_layout) == norm_mem)) {
        removed = true;
        continue;
      }
      kept.push_back(note);
    }
    if (removed) {
      notes = std::move(kept);
      stripped_equiv_targets->insert(init_oid);
    }
  }
}

// Symmetric inverse of `SelectMinimalCombineRegsRmwSplits`:
// In GCC 2.7.2, `flow.c:2506-2515` (`mark_used_regs`) never attaches `REG_DEAD`
// to a self-modifying RMW `(set r (op r ...))` on a single multi-set pseudo,
// whereas `local-alloc.c:1266-1300` (`combine_regs`) merges distinct single-set
// pseudos onto the same hard register `r`, leaving an erased `REG_DEAD` that
// Stage 0's local RMW heuristics may speculatively restore. When all preimage
// and split passes fail to make the block `Phase::kSched1`-achievable
// (`toplev.c:3028-3053`, `sched.c:2490` `birthing_insn_p`), retracts a minimal
// subset of speculative same-mode self-set `(REG_DEAD r)` notes ONLY when both
// `Phase::kSched2` replay and `Phase::kSched1` achievability succeed.
bool MatchSpeculativeSelfSetRmwDead(const Insn& insn, bool is_entry_block, bool defined_before,
                                    int* regno_out, RtlMachineMode* mode_out) {
  const RtlExpr* s = SingleSetOf(insn.pn.pattern);
  if (insn.kind != Insn::Kind::kInsn || s == nullptr || s->SetDest().op != RtlOp::kReg ||
      s->SetDest().flags.integrated || s->SetDest().flags.frame_related ||
      s->SetSrc().op == RtlOp::kReg || s->SetSrc().op == RtlOp::kMem ||
      s->SetSrc().children.empty()) {
    return false;
  }
  const int r = s->SetDest().RegNo();
  const RtlMachineMode mode = s->SetDest().mode;
  if (r < 2 || r >= detail::kMipsMdRegFirst || r == 28 || r == kMipsStackPointerRegno ||
      r == kMipsFramePointerRegno ||
      (is_entry_block && IsAbiCallInterfaceHardReg(r) && !defined_before)) {
    return false;
  }
  const bool blocked =
      std::any_of(insn.pn.reg_notes.begin(), insn.pn.reg_notes.end(), [](const RtlRegNote& n) {
        return n.kind == RtlMachineMode::kRegEquiv || n.kind == RtlMachineMode::kRegEqual ||
               n.kind == RtlMachineMode::kRegLibcall || n.kind == RtlMachineMode::kRegRetval ||
               n.kind == RtlMachineMode::kRegNoConflict;
      });
  if (blocked ||
      std::none_of(insn.pn.reg_notes.begin(), insn.pn.reg_notes.end(), [&](const RtlRegNote& n) {
        return n.kind == RtlMachineMode::kRegDead && n.datum.op == RtlOp::kReg &&
               n.datum.RegNo() == r && n.datum.mode == mode;
      })) {
    return false;
  }
  bool reads_r = false;
  auto scan_non_mem = [&](auto&& self, const RtlExpr& e) -> void {
    if (reads_r || e.op == RtlOp::kMem) return;
    if (e.op == RtlOp::kReg && e.RegNo() == r && e.mode == mode) {
      reads_r = true;
      return;
    }
    for (const RtlExpr& ch : e.children) self(self, ch);
  };
  scan_non_mem(scan_non_mem, s->SetSrc());
  if (!reads_r) return false;
  *regno_out = r;
  *mode_out = mode;
  return true;
}

bool TryRetractSpeculativeSelfSetRmwRegDeadNotes(
    const ParsedSchedRegion& base_region, size_t block_idx, const PostReloadBodyBounds& bounds,
    const Sched1ProjectionContext& unsplit_base_ctx, const CfgSched1Context& cfg_ctx,
    const RegFacts& facts_s2, const MachineModel& mm, const absl::btree_set<int>& live_at_end_s2,
    RtlBasicBlock* orig_blk) {
  const int prologue_end = bounds.prologue_end;
  const int epilogue_begin = bounds.epilogue_begin;
  const int body_len = epilogue_begin - prologue_end;
  if (body_len <= 1) {
    return false;
  }
  struct SelfDeadCand {
    int sched_idx = -1;
    int regno = -1;
    RtlMachineMode mode = RtlMachineMode::kVoid;
  };
  std::vector<SelfDeadCand> cands;
  absl::btree_set<int> defined_so_far;
  for (int i = prologue_end; i < epilogue_begin; ++i) {
    const Insn& insn = base_region.sched_block[static_cast<size_t>(i)];
    absl::btree_set<int> fdefs;
    absl::btree_set<int> pdefs;
    CollectFullRegDefs(insn.pn.pattern, &fdefs, &pdefs);
    const RtlExpr* s = SingleSetOf(insn.pn.pattern);
    int r = -1;
    RtlMachineMode mode = RtlMachineMode::kVoid;
    if (s != nullptr && s->SetDest().op == RtlOp::kReg &&
        MatchSpeculativeSelfSetRmwDead(insn, unsplit_base_ctx.is_entry_block,
                                       defined_so_far.contains(s->SetDest().RegNo()), &r, &mode)) {
      cands.push_back(SelfDeadCand{.sched_idx = i, .regno = r, .mode = mode});
    }
    defined_so_far.insert(fdefs.begin(), fdefs.end());
    defined_so_far.insert(pdefs.begin(), pdefs.end());
  }
  if (cands.empty()) {
    return false;
  }

  auto try_retract_subset = [&](absl::Span<const SelfDeadCand> subset, bool allow_sched2_preimage,
                                bool allow_tie_flips) -> bool {
    std::vector<Insn> updated_base = base_region.sched_block;
    absl::btree_set<int> touched;
    for (const SelfDeadCand& c : subset) {
      auto& notes = updated_base[static_cast<size_t>(c.sched_idx)].pn.reg_notes;
      const size_t before = notes.size();
      notes.erase(std::remove_if(notes.begin(), notes.end(),
                                 [&](const RtlRegNote& n) {
                                   return n.kind == RtlMachineMode::kRegDead &&
                                          n.datum.op == RtlOp::kReg && n.datum.RegNo() == c.regno &&
                                          n.datum.mode == c.mode;
                                 }),
                  notes.end());
      if (notes.size() < before) {
        touched.insert(c.sched_idx);
      }
    }
    if (touched.empty() ||
        !InvertBlockOrder(updated_base, facts_s2, mm, Phase::kSched2, live_at_end_s2).has_value()) {
      return false;
    }
    std::vector<Insn> updated_body;
    updated_body.reserve(static_cast<size_t>(body_len));
    for (int i = prologue_end; i < epilogue_begin; ++i) {
      Insn insn = updated_base[static_cast<size_t>(i)];
      insn.luid = i - prologue_end;
      updated_body.push_back(std::move(insn));
    }
    const Sched1ProjectionView verify_view =
        ProjectPostReloadBlockToSched1View(updated_body, mm, live_at_end_s2, unsplit_base_ctx);
    if (verify_view.core_insns.size() <= 1) {
      return false;
    }
    const bool ok = allow_sched2_preimage
                        ? HasSched1AchievablePreimageForSched2Block(
                              updated_base, block_idx, bounds, verify_view, unsplit_base_ctx,
                              cfg_ctx, facts_s2, mm, live_at_end_s2,
                              /*allow_pure_reader_reg_dead_transfer=*/false, allow_tie_flips)
                        : IsAchievable(verify_view.core_insns, verify_view.facts_s1, mm,
                                       Phase::kSched1, verify_view.live_at_end_s1);
    if (!ok) {
      return false;
    }
    CommitAttributedNotesToBlock(base_region, updated_base, touched, orig_blk);
    return true;
  };

  // Prefer single-note retraction first (minimal change), checking direct
  // `kSched1` achievability before falling back to a primary `kSched2` preimage
  // and (on bounded-size blocks) a tie-flip `kSched2` preimage.
  const std::vector<std::pair<bool, bool>> modes =
      (body_len <= 48 && cands.size() <= 10)
          ? std::vector<std::pair<bool, bool>>{{false, false}, {true, false}, {true, true}}
          : std::vector<std::pair<bool, bool>>{{false, false}, {true, false}};
  for (const auto& [allow_sched2_preimage, allow_tie_flips] : modes) {
    for (const SelfDeadCand& c : cands) {
      if (try_retract_subset(absl::MakeConstSpan(&c, 1), allow_sched2_preimage, allow_tie_flips)) {
        return true;
      }
    }
    if (cands.size() > 1 && cands.size() <= 6) {
      if (try_retract_subset(cands, allow_sched2_preimage, allow_tie_flips)) {
        return true;
      }
    }
  }
  return false;
}

// Mirrors `local-alloc.c:1266-1300, 1722-1886` (`block_alloc` -> `combine_regs`)
// and `config/mips/mips.h:1280-1284` (`MODES_TIEABLE_P`): if a block-local
// single-set instruction `i` (`dst = H_dst`, not reading `H_dst`) carries a
// pure-reader `(REG_DEAD H_u)` on its first dying same-bank tieable operand
// `H_u != H_dst` (where `H_u` was defined earlier in the same block), `local-alloc`
// would unconditionally merge `dst` into `H_u`'s quantity (`local-alloc.c:1855-1860`),
// contradicting `H_dst != H_u`. When `sched2` (`sched.c:3764`) hoisted an earlier
// conflict-free pure reader `j < i` of `H_u` ahead of `i` and `final.c` erased
// `REG_DEAD`, transferring `(REG_DEAD H_u)` from `i` back to `j` (`pos(i) < pos(j)`)
// restores the true pre-`sched2` death site while strictly verifying `kSched2`
// replay, `PreservesPostReloadOrderSafety(..., allow_transfer=false)`, and
// `IsAchievable(kSched1)`.
struct CombineRegsConflictSite {
  int insn_idx = -1;
  int regno = -1;
  size_t note_idx = 0;
};

struct PureReaderRepairMove {
  int from_idx = -1;
  int to_idx = -1;
  int regno = -1;
  size_t note_idx = 0;
};

// Detects the first `local-alloc.c:1266-1300, 1851-1860` (`combine_regs`) or
// `local-alloc.c:2106, 2158-2177` (`find_free_reg` ascending MIPS regno scan,
// `#ifndef REG_ALLOC_ORDER`) pure-reader `(REG_DEAD r)` conflict at `idx`.
std::optional<CombineRegsConflictSite> FindFirstLowerOrderCombineRegsConflict(
    const std::vector<Insn>& seq, const std::vector<InsnRegReadDefDeaths>& info, int idx,
    int prologue_end, int epilogue_begin, const absl::btree_set<int>& live_at_end_s2,
    const MachineModel& mm, bool fp_needed, int extra_dead_reg) {
  if (idx < prologue_end || idx >= epilogue_begin ||
      info[static_cast<size_t>(idx)].is_call_or_use) {
    return std::nullopt;
  }
  auto is_allocatable_bank_reg = [&](int r) {
    return (r >= 2 && r <= 25) || (r == kMipsFramePointerRegno && !fp_needed) ||
           (r >= 32 && r <= 63);
  };
  auto is_float_mode = [](RtlMachineMode m) {
    return m == RtlMachineMode::kSf || m == RtlMachineMode::kDf;
  };
  auto modes_tieable = [&](RtlMachineMode m1, RtlMachineMode m2) {
    return is_float_mode(m1) == is_float_mode(m2);
  };
  auto collect_direct_nonmem_hard_regs = [](const RtlExpr& expr,
                                            std::vector<std::pair<int, RtlMachineMode>>* out_regs) {
    auto walk = [&](const auto& self, const RtlExpr& e) -> void {
      if (e.op == RtlOp::kMem) {
        return;
      }
      if (e.op == RtlOp::kReg && !e.IsArgPointerReg() && e.RegNo() >= 0 &&
          e.RegNo() < kMipsFirstPseudoRegister) {
        out_regs->emplace_back(e.RegNo(), e.mode);
        return;
      }
      if (e.op == RtlOp::kSubreg && !e.children.empty() && e.children[0].op == RtlOp::kReg &&
          !e.children[0].IsArgPointerReg() && e.children[0].RegNo() >= 0 &&
          e.children[0].RegNo() < kMipsFirstPseudoRegister) {
        out_regs->emplace_back(e.children[0].RegNo(), e.children[0].mode);
        return;
      }
      for (const RtlExpr& ch : e.children) {
        self(self, ch);
      }
    };
    walk(walk, expr);
  };

  const RtlExpr* st = SingleSetOf(seq[static_cast<size_t>(idx)].pn.pattern);
  if (st == nullptr || st->SetDest().op != RtlOp::kReg || st->SetDest().IsArgPointerReg() ||
      st->SetDest().flags.integrated) {
    return std::nullopt;
  }
  const int dst_r = st->SetDest().RegNo();
  const RtlMachineMode dst_mode = st->SetDest().mode;
  if (!is_allocatable_bank_reg(dst_r)) {
    return std::nullopt;
  }
  const int dst_nr = mm.HardRegNRegs(dst_r, dst_mode);
  // `flow.c:2506-2515` + `local-alloc.c:1021, 1266-1300, 1851`: an RMW reading
  // `dst_r` WITHOUT `(REG_DEAD dst_r)` keeps the same multi-set pseudo
  // (`reg_qty != -1`, skipping `combine_regs`), EXCEPT when `idx` carries
  // `REG_EQUIV` (`reg_n_sets == 1` proves `SET_DEST` is a fresh single-set
  // pseudo whose input `dst_r` was a distinct dying pseudo whose `REG_DEAD`
  // was erased after `alter_reg` gave both `dst_r`). In both fresh-dest
  // cases, `combine_regs` tries operands in order, so an earlier dying
  // `ur != dst_r` causes a Conflict Kind 1 false merge.
  const bool has_reg_equiv =
      std::any_of(seq[static_cast<size_t>(idx)].pn.reg_notes.begin(),
                  seq[static_cast<size_t>(idx)].pn.reg_notes.end(),
                  [](const RtlRegNote& n) { return n.kind == RtlMachineMode::kRegEquiv; });
  bool reads_dst = false;
  bool self_rmw_without_death = false;
  for (int k = 0; k < dst_nr; ++k) {
    if (info[static_cast<size_t>(idx)].reads.contains(dst_r + k)) {
      reads_dst = true;
      if (!info[static_cast<size_t>(idx)].deaths.contains(dst_r + k) && !has_reg_equiv) {
        self_rmw_without_death = true;
        break;
      }
    }
  }
  if (self_rmw_without_death) {
    return std::nullopt;
  }
  // Check that `dst_r` is block-local (not live at block exit without a later
  // redefinition inside `[idx + 1, epilogue_begin)`).
  bool dst_redefined = false;
  for (int k = idx + 1; k < epilogue_begin; ++k) {
    if (info[static_cast<size_t>(k)].defs.contains(dst_r)) {
      dst_redefined = true;
      break;
    }
  }
  if (!dst_redefined && live_at_end_s2.contains(dst_r)) {
    return std::nullopt;
  }

  const auto& notes = seq[static_cast<size_t>(idx)].pn.reg_notes;
  std::vector<std::pair<int, RtlMachineMode>> rhs_regs;
  collect_direct_nonmem_hard_regs(st->SetSrc(), &rhs_regs);
  for (const auto& [ur, um] : rhs_regs) {
    if (!is_allocatable_bank_reg(ur) || (ur < 32) != (dst_r < 32) || !modes_tieable(um, dst_mode)) {
      continue;
    }
    size_t found_ni = notes.size();
    bool dies_here = (ur == extra_dead_reg) || (ur == dst_r && has_reg_equiv);
    if (!dies_here) {
      for (size_t ni = 0; ni < notes.size(); ++ni) {
        if (notes[ni].kind == RtlMachineMode::kRegDead && notes[ni].datum.op == RtlOp::kReg &&
            !notes[ni].datum.IsArgPointerReg() && notes[ni].datum.RegNo() == ur) {
          dies_here = true;
          found_ni = ni;
          break;
        }
      }
    }
    if (!dies_here) {
      continue;
    }
    if (ur == dst_r) {
      return std::nullopt;
    }
    const int u_nr = mm.HardRegNRegs(ur, um);
    bool u_def_at_idx = false;
    for (int k = 0; k < u_nr; ++k) {
      if (info[static_cast<size_t>(idx)].defs.contains(ur + k)) {
        u_def_at_idx = true;
        break;
      }
    }
    if (u_def_at_idx) {
      continue;
    }
    // Verify `ur` was defined earlier in the same block (block-local quantity).
    bool u_defined_locally = false;
    for (int rev = idx - 1; rev >= prologue_end; --rev) {
      if (info[static_cast<size_t>(rev)].defs.contains(ur)) {
        u_defined_locally = !info[static_cast<size_t>(rev)].is_call_or_use;
        break;
      }
    }
    if (!u_defined_locally) {
      continue;
    }
    return CombineRegsConflictSite{.insn_idx = idx, .regno = ur, .note_idx = found_ni};
  }

  // Conflict Kind 2 (`local-alloc.c:2106, 2158-2177` `find_free_reg`,
  // `#ifndef REG_ALLOC_ORDER` at `local-alloc.c:2163`, `global.c:962-985`
  // `find_reg`, `config/mips/mips.h:1192, 1203`):
  // if a pure-reader `(REG_DEAD r)` at `idx` kills a same-bank register `r`
  // strictly earlier in MIPS's default allocation order than `dst_r`, and `r`
  // is valid for `dst_r`'s mode and completely free across `dst_r`'s live
  // interval `[idx, dst_death]` (with no call crossed when `r` is call-used),
  // then neither `local-alloc` nor `global-alloc` could assign `dst_r`
  // instead of `r`. Skip when `reads_dst` because `dst_r` inherits its dying
  // input's quantity via `combine_regs` rather than allocating independently.
  if (reads_dst) {
    return std::nullopt;
  }
  int dst_death = -1;
  bool saw_call = false;
  bool dst_crosses_call = false;
  for (int k = idx + 1; k < epilogue_begin; ++k) {
    if (seq[static_cast<size_t>(k)].kind == Insn::Kind::kCall) {
      saw_call = true;
      bool call_clobbers_dst = false;
      for (int w = 0; w < dst_nr; ++w) {
        if (mm.CallUsed(dst_r + w)) {
          call_clobbers_dst = true;
          break;
        }
      }
      if (call_clobbers_dst) {
        break;
      }
    }
    bool k_reads_dst = false;
    bool k_defs_dst = false;
    bool k_deaths_dst = false;
    for (int w = 0; w < dst_nr; ++w) {
      if (info[static_cast<size_t>(k)].reads.contains(dst_r + w)) {
        k_reads_dst = true;
      }
      if (info[static_cast<size_t>(k)].defs.contains(dst_r + w)) {
        k_defs_dst = true;
      }
      if (info[static_cast<size_t>(k)].deaths.contains(dst_r + w)) {
        k_deaths_dst = true;
      }
    }
    if (k_reads_dst) {
      dst_death = k;
      if (saw_call) {
        dst_crosses_call = true;
      }
      if (k_deaths_dst && !k_defs_dst) {
        break;
      }
    }
    if (k_defs_dst && !k_reads_dst) {
      break;
    }
  }
  if (dst_death <= idx) {
    return std::nullopt;
  }
  auto check_lower_order_dead_reg = [&](int r) -> bool {
    if (!is_allocatable_bank_reg(r) || (r < 32) != (dst_r < 32) || r >= dst_r) {
      return false;
    }
    if (dst_crosses_call && mm.CallUsed(r)) {
      return false;
    }
    const int r_nr = mm.HardRegNRegs(r, dst_mode);
    if (r_nr > 1 && (r % 2) != 0) {
      return false;
    }
    if (r >= 32 && mm.HardRegNRegs(32, RtlMachineMode::kDf) > 1 && (r % 2) != 0) {
      return false;
    }
    if (r < 32 && r != kMipsFramePointerRegno && r + r_nr > 26) {
      return false;
    }
    if (r >= 32 && r + r_nr > 64) {
      return false;
    }
    for (int w = 0; w < r_nr; ++w) {
      if (info[static_cast<size_t>(idx)].defs.contains(r + w)) {
        return false;
      }
      if (dst_crosses_call && mm.CallUsed(r + w)) {
        return false;
      }
    }
    // Check `r` is completely unused over `(idx, dst_death]` (free for `dst_r`).
    // When `r == extra_dead_reg`, we are evaluating the hypothesis that `r`
    // dies at `idx` (so all remaining pure reads of `r` in the same live
    // range are placed before `idx`); only a redefinition of `r` in
    // `(idx, dst_death]` makes `r` busy.
    for (int k = idx + 1; k <= dst_death; ++k) {
      for (int w = 0; w < r_nr; ++w) {
        if (info[static_cast<size_t>(k)].defs.contains(r + w)) {
          return false;
        }
        if (r != extra_dead_reg && info[static_cast<size_t>(k)].reads.contains(r + w)) {
          return false;
        }
      }
    }
    // Verify `r` was defined earlier in `[prologue_end, idx)` (not an ABI arg).
    bool r_defined_locally = false;
    for (int rev = idx - 1; rev >= prologue_end; --rev) {
      if (info[static_cast<size_t>(rev)].defs.contains(r)) {
        r_defined_locally = !info[static_cast<size_t>(rev)].is_call_or_use;
        break;
      }
    }
    return r_defined_locally;
  };
  if (extra_dead_reg >= 0 && check_lower_order_dead_reg(extra_dead_reg)) {
    return CombineRegsConflictSite{
        .insn_idx = idx, .regno = extra_dead_reg, .note_idx = notes.size()};
  }
  for (size_t ni = 0; ni < notes.size(); ++ni) {
    if (notes[ni].kind == RtlMachineMode::kRegDead && notes[ni].datum.op == RtlOp::kReg &&
        !notes[ni].datum.IsArgPointerReg() && check_lower_order_dead_reg(notes[ni].datum.RegNo())) {
      return CombineRegsConflictSite{
          .insn_idx = idx, .regno = notes[ni].datum.RegNo(), .note_idx = ni};
    }
  }
  return std::nullopt;
}

// Verifies a proposed pure-reader `(REG_DEAD r)` transfer `rm` under candidate
// pre-`sched2` permutation `cand_perm` across Gates (a) `kSched2` replay, (b)
// `PreservesPostReloadOrderSafety`, (c) `IsAchievable(kSched1)`, and Stage 0 ->
// Stage 3 inverted-`REG_DEAD` soundness (`flow.c:2506`, `sched.c:3415-3611`,
// `local-alloc.c:540-665, 990-1055`), committing upon full verification.
bool VerifyAndCommitPureReaderTransfer(
    size_t block_idx, const PostReloadBodyBounds& bounds, const Sched1ProjectionContext& proj_ctx,
    const CfgSched1Context& cfg_ctx, const RegFacts& facts_s2, const MachineModel& mm,
    const absl::btree_set<int>& live_at_end_s2, absl::Span<const AdjacentPair> reload_adjacent,
    const std::vector<InsnRegReadDefDeaths>& info, const std::vector<Insn>& trial_base,
    const PureReaderRepairMove& rm, const RtlRegNote& moved_note,
    bool allow_moved_store_load_equiv_invalidation, const std::vector<int>& cand_perm,
    std::vector<Insn>* base_block, std::vector<int>* cur_cand,
    absl::btree_set<int>* touched_sched_idxs) {
  const int n = static_cast<int>(trial_base.size());
  const int prologue_end = bounds.prologue_end;
  const int epilogue_begin = bounds.epilogue_begin;
  const int body_len = epilogue_begin - prologue_end;
  if (static_cast<int>(cand_perm.size()) != n) {
    return false;
  }
  std::vector<int> pos_in_cand(static_cast<size_t>(n), -1);
  for (int p = 0; p < n; ++p) {
    pos_in_cand[static_cast<size_t>(cand_perm[static_cast<size_t>(p)])] = p;
  }
  if (pos_in_cand[static_cast<size_t>(rm.from_idx)] >=
      pos_in_cand[static_cast<size_t>(rm.to_idx)]) {
    return false;
  }
  std::vector<Insn> cand_trial_base = trial_base;
  absl::btree_set<int> stripped_equiv_targets;
  const std::vector<std::pair<int, RtlRegNote>> dead_targets = {{rm.to_idx, moved_note}};
  StripInvalidatedMemRegEquivAfterDeadTransfers(dead_targets, prologue_end, cand_perm, pos_in_cand,
                                                info, mm, &cand_trial_base,
                                                &stripped_equiv_targets);
  StripSched2SpuriousLoadMemRegEquivNotes(
      prologue_end, epilogue_begin, cand_perm, pos_in_cand, facts_s2, mm, cfg_ctx.stack_layout,
      proj_ctx.excluded_prologue_body_indices, &cand_trial_base, &stripped_equiv_targets);
  const bool cand_allow_store_load_inval =
      allow_moved_store_load_equiv_invalidation || !stripped_equiv_targets.empty();
  std::vector<Insn> trial_cand;
  trial_cand.reserve(static_cast<size_t>(n));
  for (int p = 0; p < n; ++p) {
    Insn insn = cand_trial_base[static_cast<size_t>(cand_perm[static_cast<size_t>(p)])];
    insn.luid = p;
    trial_cand.push_back(std::move(insn));
  }
  // Discover `REG_EQUIV (mem ...)` notes valid in `trial_cand` (`cv == 1`) that
  // became obstructed in `cand_trial_base` (`bv == 0`) once `REG_DEAD` moved to
  // the hoisted `rm.to_idx` (`local-alloc.c:540-665, 990-1000, 1049-1055`).
  const std::vector<Stage0MemEquivAddition> equiv_additions =
      CollectSched2ObstructedMemRegEquivAdditions(
          cand_trial_base, trial_cand, cand_perm, prologue_end, epilogue_begin, live_at_end_s2,
          facts_s2, mm, cfg_ctx.stack_layout, proj_ctx.excluded_prologue_body_indices);
  absl::btree_set<int> added_equiv_targets;
  for (const Stage0MemEquivAddition& add : equiv_additions) {
    added_equiv_targets.insert(add.target_sched_idx);
    auto& bnotes = cand_trial_base[static_cast<size_t>(add.target_sched_idx)].pn.reg_notes;
    bnotes.insert(bnotes.begin(), add.note);
    auto& cnotes =
        trial_cand[static_cast<size_t>(pos_in_cand[static_cast<size_t>(add.target_sched_idx)])]
            .pn.reg_notes;
    cnotes.insert(cnotes.begin(), add.note);
  }
  // Gate (a): exact forward `kSched2` replay reproduces `cand_trial_base`.
  const DepGraph g_s2 = Analyze(trial_cand, facts_s2, mm, Phase::kSched2);
  const ScheduleResult s2_res =
      Schedule(trial_cand, g_s2, facts_s2, mm, Phase::kSched2, live_at_end_s2);
  if (static_cast<int>(s2_res.order.size()) != n) {
    return false;
  }
  for (int p = 0; p < n; ++p) {
    if (cand_perm[static_cast<size_t>(s2_res.order[static_cast<size_t>(p)])] != p) {
      return false;
    }
  }
  // Gate (b): strict post-reload safety (`allow_transfer=false`).
  if (!PreservesPostReloadOrderSafety(cand_trial_base, cand_perm, prologue_end, epilogue_begin,
                                      live_at_end_s2, cfg_ctx.cfg_copy_pairs, facts_s2, mm,
                                      /*allow_pure_reader_reg_dead_transfer=*/false,
                                      cfg_ctx.stack_layout, proj_ctx.excluded_prologue_body_indices,
                                      cand_allow_store_load_inval)) {
    return false;
  }
  // Gate (c): `IsAchievable(kSched1)` on `trial_cand`'s body.
  std::vector<Insn> trial_body;
  trial_body.reserve(static_cast<size_t>(body_len));
  for (int p = prologue_end; p < epilogue_begin; ++p) {
    Insn insn = trial_cand[static_cast<size_t>(p)];
    insn.luid = p - prologue_end;
    trial_body.push_back(std::move(insn));
  }
  Sched1ProjectionContext verify_ctx = proj_ctx;
  verify_ctx.allow_post_call_combine_regs_split = false;
  verify_ctx.allow_general_combine_regs_split = false;
  verify_ctx.excluded_prologue_body_indices =
      FindInterleavedPrologueSaveBodyIndices(trial_cand, bounds, block_idx, mm);
  const Sched1ProjectionView verify_view =
      ProjectPostReloadBlockToSched1View(trial_body, mm, live_at_end_s2, verify_ctx);
  if (verify_view.core_insns.size() <= 1 ||
      !IsAchievable(verify_view.core_insns, verify_view.facts_s1, mm, Phase::kSched1,
                    verify_view.live_at_end_s1)) {
    return false;
  }
  // Stage 0 -> Stage 3 soundness gate: when moving `(REG_DEAD r)` to an
  // earlier post-`sched2` instruction (`rm.to_idx < rm.from_idx`), Stage 0
  // leaves `cand_trial_base` in post-`sched2` order and Stage 3 must be
  // able to invert the resulting premature `(REG_DEAD r)` without leaving
  // it inverted for Stage 4/5 (`flow.c:2506`, `sched.c:3415-3611`).
  if (rm.to_idx < rm.from_idx) {
    bool stage3_seed_safe = false;
    for (const InvertedRegDeadSeedMode seed_mode :
         {InvertedRegDeadSeedMode::kHoistEarliest, InvertedRegDeadSeedMode::kPullBeforeDead,
          InvertedRegDeadSeedMode::kDeferAfterReaders}) {
      const std::optional<std::vector<int>> seed_pref = BuildInvertedRegDeadSeedOrderInBase(
          cand_trial_base, prologue_end, epilogue_begin, facts_s2, mm, seed_mode);
      if (!seed_pref.has_value()) {
        continue;
      }
      const std::optional<std::vector<int>> seed_cand =
          InvertBlockOrder(cand_trial_base, facts_s2, mm, Phase::kSched2, live_at_end_s2,
                           *seed_pref, reload_adjacent);
      if (!seed_cand.has_value()) {
        continue;
      }
      std::vector<Insn> seed_seq;
      seed_seq.reserve(static_cast<size_t>(n));
      for (int p = 0; p < n; ++p) {
        Insn insn = cand_trial_base[static_cast<size_t>((*seed_cand)[static_cast<size_t>(p)])];
        insn.luid = p;
        seed_seq.push_back(std::move(insn));
      }
      if (!BuildInvertedRegDeadSeedOrderInBase(seed_seq, prologue_end, epilogue_begin, facts_s2, mm)
               .has_value() &&
          PreservesPostReloadOrderSafety(
              cand_trial_base, *seed_cand, prologue_end, epilogue_begin, live_at_end_s2,
              cfg_ctx.cfg_copy_pairs, facts_s2, mm, /*allow_pure_reader_reg_dead_transfer=*/false,
              cfg_ctx.stack_layout, proj_ctx.excluded_prologue_body_indices,
              cand_allow_store_load_inval)) {
        stage3_seed_safe = true;
        break;
      }
    }
    if (!stage3_seed_safe) {
      return false;
    }
  }
  *base_block = std::move(cand_trial_base);
  *cur_cand = cand_perm;
  touched_sched_idxs->insert(rm.from_idx);
  touched_sched_idxs->insert(rm.to_idx);
  for (int si : stripped_equiv_targets) {
    touched_sched_idxs->insert(si);
  }
  for (int si : added_equiv_targets) {
    touched_sched_idxs->insert(si);
  }
  return true;
}

bool TryRepairCombineRegsPureReaderRegDeadConflicts(
    size_t block_idx, const PostReloadBodyBounds& bounds, const Sched1ProjectionContext& proj_ctx,
    const CfgSched1Context& cfg_ctx, const RegFacts& facts_s2, const MachineModel& mm,
    const absl::btree_set<int>& live_at_end_s2, absl::Span<const AdjacentPair> reload_adjacent,
    const std::vector<int>& init_cand_in_base, bool allow_moved_store_load_equiv_invalidation,
    std::vector<Insn>* base_block, absl::btree_set<int>* touched_sched_idxs) {
  const int n = static_cast<int>(base_block->size());
  const int prologue_end = bounds.prologue_end;
  const int epilogue_begin = bounds.epilogue_begin;
  const int body_len = epilogue_begin - prologue_end;
  if (body_len <= 1 || static_cast<int>(init_cand_in_base.size()) != n) {
    return false;
  }

  const bool fp_needed = cfg_ctx.stack_layout.frame_pointer_needed;
  bool any_committed = false;
  std::vector<int> cur_cand = init_cand_in_base;
  constexpr int kMaxRepairs = 4;

  for (int rep = 0; rep < kMaxRepairs; ++rep) {
    std::vector<InsnRegReadDefDeaths> info(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
      info[static_cast<size_t>(i)] =
          CollectInsnRegReadDefDeaths((*base_block)[static_cast<size_t>(i)], mm);
    }

    std::vector<PureReaderRepairMove> repairs;
    for (int i = prologue_end; i < epilogue_begin; ++i) {
      const std::optional<CombineRegsConflictSite> conf = FindFirstLowerOrderCombineRegsConflict(
          *base_block, info, i, prologue_end, epilogue_begin, live_at_end_s2, mm, fp_needed,
          /*extra_dead_reg=*/-1);
      if (!conf.has_value() ||
          conf->note_idx >= (*base_block)[static_cast<size_t>(i)].pn.reg_notes.size()) {
        continue;
      }
      const RtlRegNote& dead_note =
          (*base_block)[static_cast<size_t>(i)].pn.reg_notes[conf->note_idx];
      const int r = conf->regno;
      const int nr = mm.HardRegNRegs(r, dead_note.datum.mode);
      for (int j = i - 1; j >= prologue_end; --j) {
        bool j_defs_r = false;
        for (int k = 0; k < nr; ++k) {
          if (info[static_cast<size_t>(j)].defs.contains(r + k)) {
            j_defs_r = true;
            break;
          }
        }
        if (j_defs_r) {
          break;
        }
        if (info[static_cast<size_t>(j)].is_call_or_use) {
          continue;
        }
        bool j_reads_all = true;
        bool j_already_dead = false;
        for (int k = 0; k < nr; ++k) {
          if (!info[static_cast<size_t>(j)].reads.contains(r + k)) {
            j_reads_all = false;
          }
          if (info[static_cast<size_t>(j)].deaths.contains(r + k)) {
            j_already_dead = true;
          }
        }
        if (!j_reads_all || j_already_dead) {
          continue;
        }
        if (!FindFirstLowerOrderCombineRegsConflict(*base_block, info, j, prologue_end,
                                                    epilogue_begin, live_at_end_s2, mm, fp_needed,
                                                    /*extra_dead_reg=*/r)
                 .has_value()) {
          repairs.push_back(PureReaderRepairMove{
              .from_idx = i,
              .to_idx = j,
              .regno = r,
              .note_idx = conf->note_idx,
          });
        }
      }
    }
    if (repairs.empty()) {
      break;
    }

    bool repaired_one = false;
    for (const PureReaderRepairMove& rm : repairs) {
      std::vector<Insn> trial_base = *base_block;
      auto& from_notes = trial_base[static_cast<size_t>(rm.from_idx)].pn.reg_notes;
      const RtlRegNote moved_note = from_notes[rm.note_idx];
      from_notes.erase(from_notes.begin() + static_cast<std::ptrdiff_t>(rm.note_idx));
      trial_base[static_cast<size_t>(rm.to_idx)].pn.reg_notes.push_back(moved_note);

      // Build candidate preference orders placing `rm.to_idx` after `rm.from_idx`
      // and all other same-live-range pure readers of `rm.regno`:
      //   1. `defer_pref`: defer `rm.to_idx` immediately after the last trailing
      //      pure reader (inverts `sched2` hoisting `rm.to_idx` early).
      //   2. `pull_pref`: pull trailing pure readers immediately before `rm.to_idx`
      //      (when `rm.to_idx` has a consumer between `rm.to_idx` and `rm.from_idx`).
      const int moved_nr = mm.HardRegNRegs(rm.regno, moved_note.datum.mode);
      absl::btree_set<int> readers_to_pull;
      readers_to_pull.insert(rm.from_idx);
      for (int m = rm.to_idx + 1; m < epilogue_begin; ++m) {
        bool m_defs_r = false;
        bool m_reads_r = false;
        for (int w = 0; w < moved_nr; ++w) {
          if (info[static_cast<size_t>(m)].defs.contains(rm.regno + w)) {
            m_defs_r = true;
          }
          if (info[static_cast<size_t>(m)].reads.contains(rm.regno + w)) {
            m_reads_r = true;
          }
        }
        if (m_defs_r) {
          break;
        }
        if (m_reads_r && !info[static_cast<size_t>(m)].is_call_or_use) {
          readers_to_pull.insert(m);
        }
      }
      std::vector<int> pos_in_cur(static_cast<size_t>(n), -1);
      for (int p = 0; p < n; ++p) {
        pos_in_cur[static_cast<size_t>(cur_cand[static_cast<size_t>(p)])] = p;
      }
      std::vector<int> trailing_readers;
      for (int p = pos_in_cur[static_cast<size_t>(rm.to_idx)] + 1; p < n; ++p) {
        const int id = cur_cand[static_cast<size_t>(p)];
        if (readers_to_pull.contains(id)) {
          trailing_readers.push_back(id);
        }
      }
      std::vector<std::vector<int>> pref_orders;
      if (!trailing_readers.empty()) {
        const int last_tr_id = trailing_readers.back();
        std::vector<int> defer_pref;
        defer_pref.reserve(static_cast<size_t>(n));
        for (int p = 0; p < n; ++p) {
          const int id = cur_cand[static_cast<size_t>(p)];
          if (id == rm.to_idx) {
            continue;
          }
          defer_pref.push_back(id);
          if (id == last_tr_id) {
            defer_pref.push_back(rm.to_idx);
          }
        }
        pref_orders.push_back(std::move(defer_pref));

        const absl::btree_set<int> trailing_set(trailing_readers.begin(), trailing_readers.end());
        std::vector<int> pull_pref;
        pull_pref.reserve(static_cast<size_t>(n));
        for (int p = 0; p < n; ++p) {
          const int id = cur_cand[static_cast<size_t>(p)];
          if (trailing_set.contains(id)) {
            continue;
          }
          if (id == rm.to_idx) {
            for (int tr_id : trailing_readers) {
              pull_pref.push_back(tr_id);
            }
          }
          pull_pref.push_back(id);
        }
        pref_orders.push_back(std::move(pull_pref));
      } else {
        pref_orders.push_back(cur_cand);
      }

      Sched1ProjectionContext t_ctx = proj_ctx;
      t_ctx.allow_post_call_combine_regs_split = false;
      t_ctx.allow_general_combine_regs_split = false;
      std::optional<Sched1ProjectionView> t_view;
      auto ensure_t_view = [&]() -> const Sched1ProjectionView& {
        if (!t_view.has_value()) {
          std::vector<Insn> t_body;
          t_body.reserve(static_cast<size_t>(body_len));
          for (int p = prologue_end; p < epilogue_begin; ++p) {
            Insn insn = trial_base[static_cast<size_t>(p)];
            insn.luid = p - prologue_end;
            t_body.push_back(std::move(insn));
          }
          t_view = ProjectPostReloadBlockToSched1View(t_body, mm, live_at_end_s2, t_ctx);
        }
        return *t_view;
      };
      std::vector<std::vector<int>> direct_cands;
      for (const std::vector<int>& pref_in_base : pref_orders) {
        const std::optional<std::vector<int>> direct_cand =
            InvertBlockOrder(trial_base, facts_s2, mm, Phase::kSched2, live_at_end_s2, pref_in_base,
                             reload_adjacent);
        if (!direct_cand.has_value()) {
          continue;
        }
        if (VerifyAndCommitPureReaderTransfer(
                block_idx, bounds, proj_ctx, cfg_ctx, facts_s2, mm, live_at_end_s2, reload_adjacent,
                info, trial_base, rm, moved_note, allow_moved_store_load_equiv_invalidation,
                *direct_cand, base_block, &cur_cand, touched_sched_idxs)) {
          any_committed = true;
          repaired_one = true;
          break;
        }
        direct_cands.push_back(*direct_cand);
      }
      if (repaired_one) {
        break;
      }

      // If no direct candidate succeeded, fall back to bounded fixed-point
      // refinement on `trial_base`, seeded first from each `direct_cand` (which
      // already places `rm.from_idx < rm.to_idx`) and then unseeded.
      if (!direct_cands.empty()) {
        std::vector<std::vector<int>> refine_seeds = direct_cands;
        refine_seeds.emplace_back();
        for (const std::vector<int>& seed : refine_seeds) {
          const std::vector<std::vector<int>> refined = FindStage0Sched2PreimageCandidates(
              trial_base, block_idx, bounds, ensure_t_view(), t_ctx, cfg_ctx, facts_s2, mm,
              live_at_end_s2, reload_adjacent, /*allow_pure_reader_reg_dead_transfer=*/false,
              /*allow_tie_flips=*/true, seed, allow_moved_store_load_equiv_invalidation);
          for (auto it = refined.rbegin(); it != refined.rend(); ++it) {
            if (VerifyAndCommitPureReaderTransfer(block_idx, bounds, proj_ctx, cfg_ctx, facts_s2,
                                                  mm, live_at_end_s2, reload_adjacent, info,
                                                  trial_base, rm, moved_note,
                                                  allow_moved_store_load_equiv_invalidation, *it,
                                                  base_block, &cur_cand, touched_sched_idxs)) {
              any_committed = true;
              repaired_one = true;
              break;
            }
          }
          if (repaired_one) {
            break;
          }
        }
        if (repaired_one) {
          break;
        }
      }
    }
    if (!repaired_one) {
      break;
    }
  }
  return any_committed;
}

struct Stage0PureReaderNoteTransfer {
  int from_idx = -1;
  size_t note_idx = 0;
  int to_idx = -1;
  RtlRegNote note;
};

struct Stage0PureReaderBlockState {
  size_t block_idx = 0;
  const ParsedSchedRegion& base_region;
  const PostReloadBodyBounds& bounds;
  absl::Span<const Insn> base_body;
  const Sched1ProjectionContext& proj_ctx;
  const Sched1ProjectionContext& unsplit_base_ctx;
  const CfgSched1Context& cfg_ctx;
  const RegFacts& facts_s2;
  const MachineModel& mm;
  const absl::btree_set<int>& live_at_end_s2;
  absl::Span<const AdjacentPair> reload_adjacent;
  absl::Span<const InsnRegReadDefDeaths> insn_info;
  absl::Span<const absl::btree_set<int>> live_after_base;
  const absl::btree_set<int>& pre_touched_sched_idxs;
};

// Collects pure-reader `(REG_DEAD r)` transfers for a candidate pre-`sched2`
// permutation `cand_in_base` (`flow.c:2504-2515`, `sched.c:3415-3611`).
std::vector<Stage0PureReaderNoteTransfer> CollectPureReaderDeadTransfersForCandidate(
    const Stage0PureReaderBlockState& st, absl::Span<const int> cand_in_base,
    absl::Span<const int> pos_in_cand) {
  const int prologue_end = st.bounds.prologue_end;
  const int epilogue_begin = st.bounds.epilogue_begin;
  std::vector<Stage0PureReaderNoteTransfer> transfers;

  auto find_cand_last_reader = [&](int i, int r, int nr) -> int {
    int last_reader = -1;
    for (int p = pos_in_cand[static_cast<size_t>(i)] + 1; p < epilogue_begin; ++p) {
      const int m = cand_in_base[static_cast<size_t>(p)];
      bool m_defs_r = false;
      for (int k = 0; k < nr; ++k) {
        if (st.insn_info[static_cast<size_t>(m)].defs.contains(r + k)) {
          m_defs_r = true;
          break;
        }
      }
      if (m_defs_r) {
        break;
      }
      bool m_reads_all = true;
      for (int k = 0; k < nr; ++k) {
        if (!st.insn_info[static_cast<size_t>(m)].reads.contains(r + k)) {
          m_reads_all = false;
          break;
        }
      }
      if (m_reads_all) {
        last_reader = m;
      }
    }
    // A `sched2` pure-reader `REG_DEAD` inversion (`flow.c:2504-2515`,
    // `sched.c:3415-3611`) only occurs when `sched2` hoisted the
    // pre-`sched2` last reader `last_reader` ahead of `i` (`last_reader <
    // i` in post-`sched2` `base_region` order while `pos_in_cand[i] <
    // pos_in_cand[last_reader]`). Reject `last_reader >= i` so a
    // candidate that keeps `i` ahead of `last_reader` never undoes an
    // already-inverted prologue-hoisted `REG_DEAD` (`function.c:5516`).
    if (last_reader < 0 || last_reader >= i ||
        st.insn_info[static_cast<size_t>(last_reader)].is_call_or_use) {
      return -1;
    }
    for (int k = 0; k < nr; ++k) {
      if (st.insn_info[static_cast<size_t>(last_reader)].deaths.contains(r + k)) {
        return -1;
      }
    }
    const int lo = std::min(i, last_reader);
    const int hi = std::max(i, last_reader);
    for (int k = lo + 1; k < hi; ++k) {
      for (int w = 0; w < nr; ++w) {
        if (st.insn_info[static_cast<size_t>(k)].defs.contains(r + w)) {
          return -1;
        }
      }
    }
    return last_reader;
  };

  for (int i = prologue_end; i < epilogue_begin; ++i) {
    if (st.insn_info[static_cast<size_t>(i)].is_call_or_use) {
      continue;
    }
    const auto& notes = st.base_region.sched_block[static_cast<size_t>(i)].pn.reg_notes;
    for (size_t ni = 0; ni < notes.size(); ++ni) {
      const RtlRegNote& note = notes[ni];
      if (note.kind != RtlMachineMode::kRegDead || note.datum.op != RtlOp::kReg) {
        continue;
      }
      const int r = note.datum.RegNo();
      if (r < 0 || r >= kMipsFirstPseudoRegister) {
        continue;
      }
      const int nr = st.mm.HardRegNRegs(r, note.datum.mode);
      bool i_defs_r = false;
      for (int k = 0; k < nr; ++k) {
        if (st.insn_info[static_cast<size_t>(i)].defs.contains(r + k)) {
          i_defs_r = true;
          break;
        }
      }
      if (i_defs_r) {
        continue;
      }
      const int last_reader = find_cand_last_reader(i, r, nr);
      if (last_reader >= 0 &&
          !IsCrossClassFprToGprCopyReloadInheritedRead(
              st.base_region.sched_block, cand_in_base, pos_in_cand[static_cast<size_t>(i)],
              pos_in_cand[static_cast<size_t>(last_reader)], r, st.mm) &&
          !IsSpillStoreCopyReloadInheritedRead(
              st.base_region.sched_block, cand_in_base, pos_in_cand[static_cast<size_t>(i)],
              pos_in_cand[static_cast<size_t>(last_reader)], r, st.mm)) {
        transfers.push_back(Stage0PureReaderNoteTransfer{
            .from_idx = i,
            .note_idx = ni,
            .to_idx = last_reader,
            .note = note,
        });
      }
    }
  }
  return transfers;
}

enum class PreimagePassResult { kNotSolved, kSolvedWithoutMutation, kCommitted };

// Returns the exact `REG_DEAD` operand datum for a `combine_regs` RMW `SET`:
// for `(set (reg:SI r) (zero_extend:SI (reg:QI/HI r)))`, `flow.c:2537-2550`
// attaches the narrow input register mode `(reg:QI/HI r)` rather than `SI`.
RtlExpr CombineRegsRmwDeadDatum(const RtlExpr& set_pat) {
  const RtlExpr& src = set_pat.SetSrc();
  if (src.op == RtlOp::kZeroExtend && src.children.size() == 1 && src.children[0].IsHardReg() &&
      src.children[0].RegNo() == set_pat.SetDest().RegNo()) {
    return src.children[0];
  }
  return set_pat.SetDest();
}

// Evaluates candidate `kSched2` preimages in reverse priority order, applying
// pure-reader `REG_DEAD` transfers, `local-alloc.c:540-665, 990-1055`
// `REG_EQUIV` recovery, optional `local-alloc.c:1266-1300, 1851-1886`
// (`combine_regs`) RMW splits, and strict `kSched2`/`kSched1` verification.
PreimagePassResult TryAttributeBlockViaPreimageCandidates(const Stage0PureReaderBlockState& st,
                                                          absl::Span<const std::vector<int>> cands,
                                                          bool allow_post_call_rmw_splits,
                                                          bool allow_general_rmw_splits,
                                                          RtlBasicBlock* out_block) {
  const int n = static_cast<int>(st.base_region.sched_block.size());
  const int prologue_end = st.bounds.prologue_end;
  const int epilogue_begin = st.bounds.epilogue_begin;
  const int body_len = epilogue_begin - prologue_end;
  bool saw_zero_mutation_solution = false;
  absl::btree_set<std::vector<int>> tried_cands;

  for (auto cand_it = cands.rbegin(); cand_it != cands.rend(); ++cand_it) {
    const std::vector<int>& cand_in_base = *cand_it;
    if (!tried_cands.insert(cand_in_base).second) {
      continue;
    }
    std::vector<int> pos_in_cand(static_cast<size_t>(n), -1);
    for (int pos = 0; pos < n; ++pos) {
      pos_in_cand[static_cast<size_t>(cand_in_base[static_cast<size_t>(pos)])] = pos;
    }

    const std::vector<Stage0PureReaderNoteTransfer> transfers =
        CollectPureReaderDeadTransfersForCandidate(st, cand_in_base, pos_in_cand);

    // Apply pure-reader `REG_DEAD` transfers, then discover any `sched2`-obstructed
    // `REG_EQUIV (mem ...)` notes (`local-alloc.c:540-665, 990-1000, 1049-1055`).
    std::vector<Insn> transferred_base = st.base_region.sched_block;
    absl::btree_map<int, absl::btree_set<size_t>> erase_indices;
    for (const Stage0PureReaderNoteTransfer& tr : transfers) {
      erase_indices[tr.from_idx].insert(tr.note_idx);
    }
    for (const auto& [from_idx, idxs] : erase_indices) {
      auto& notes = transferred_base[static_cast<size_t>(from_idx)].pn.reg_notes;
      std::vector<RtlRegNote> kept;
      kept.reserve(notes.size());
      for (size_t ni = 0; ni < notes.size(); ++ni) {
        if (!idxs.contains(ni)) {
          kept.push_back(std::move(notes[ni]));
        }
      }
      notes = std::move(kept);
    }
    for (const Stage0PureReaderNoteTransfer& tr : transfers) {
      transferred_base[static_cast<size_t>(tr.to_idx)].pn.reg_notes.push_back(tr.note);
    }
    std::vector<std::pair<int, int>> resolved_dead_regs;
    absl::btree_set<std::pair<int, int>> seen_resolved_dead_regs;
    for (const Stage0PureReaderNoteTransfer& tr : transfers) {
      if (tr.note.datum.op == RtlOp::kReg &&
          seen_resolved_dead_regs.insert({tr.to_idx, tr.note.datum.RegNo()}).second) {
        resolved_dead_regs.push_back({tr.to_idx, tr.note.datum.RegNo()});
      }
    }
    // Include pre-existing post-`jump2` `REG_DEAD` notes (e.g., restored by
    // Stage 2 `RestoreNoopMovesConsumedDeaths`) whose later store moved before
    // `i` in `cand_in_base`, so `StripSpuriousStoreMemRegEquivForMovedReaders`
    // strips stale Stage-0 store `REG_EQUIV (mem ...)` notes
    // (`local-alloc.c:540-603, 990-1000`).
    for (int i = prologue_end; i < epilogue_begin; ++i) {
      for (const RtlRegNote& note : transferred_base[static_cast<size_t>(i)].pn.reg_notes) {
        if (note.kind == RtlMachineMode::kRegDead && note.datum.op == RtlOp::kReg &&
            !note.datum.IsArgPointerReg() &&
            seen_resolved_dead_regs.insert({i, note.datum.RegNo()}).second) {
          resolved_dead_regs.push_back({i, note.datum.RegNo()});
        }
      }
    }
    absl::btree_set<int> stripped_equiv_targets;
    if (!resolved_dead_regs.empty()) {
      StripSpuriousStoreMemRegEquivForMovedReaders(
          resolved_dead_regs, prologue_end, epilogue_begin, st.insn_info, st.cfg_ctx.stack_layout,
          st.mm, pos_in_cand, &transferred_base, &stripped_equiv_targets);
    }
    std::vector<std::pair<int, RtlRegNote>> dead_targets;
    dead_targets.reserve(transfers.size());
    for (const Stage0PureReaderNoteTransfer& tr : transfers) {
      dead_targets.emplace_back(tr.to_idx, tr.note);
    }
    StripInvalidatedMemRegEquivAfterDeadTransfers(dead_targets, prologue_end, cand_in_base,
                                                  pos_in_cand, st.insn_info, st.mm,
                                                  &transferred_base, &stripped_equiv_targets);
    StripSched2SpuriousLoadMemRegEquivNotes(prologue_end, epilogue_begin, cand_in_base, pos_in_cand,
                                            st.facts_s2, st.mm, st.cfg_ctx.stack_layout,
                                            st.proj_ctx.excluded_prologue_body_indices,
                                            &transferred_base, &stripped_equiv_targets);
    StripSched2SpuriousStoreMemRegEquivNotes(
        prologue_end, epilogue_begin, cand_in_base, pos_in_cand, st.facts_s2, st.mm,
        st.cfg_ctx.stack_layout, st.proj_ctx.excluded_prologue_body_indices, &transferred_base,
        &stripped_equiv_targets);

    std::vector<Insn> transferred_cand;
    transferred_cand.reserve(static_cast<size_t>(n));
    for (int pos = 0; pos < n; ++pos) {
      Insn insn = transferred_base[static_cast<size_t>(cand_in_base[static_cast<size_t>(pos)])];
      insn.luid = pos;
      transferred_cand.push_back(std::move(insn));
    }

    const std::vector<Stage0MemEquivAddition> equiv_additions =
        CollectSched2ObstructedMemRegEquivAdditions(
            st.base_region.sched_block, transferred_cand, cand_in_base, prologue_end,
            epilogue_begin, st.live_at_end_s2, st.facts_s2, st.mm, st.cfg_ctx.stack_layout,
            st.proj_ctx.excluded_prologue_body_indices);
    absl::btree_set<int> added_equiv_targets;
    for (const Stage0MemEquivAddition& add : equiv_additions) {
      added_equiv_targets.insert(add.target_sched_idx);
      auto& bnotes = transferred_base[static_cast<size_t>(add.target_sched_idx)].pn.reg_notes;
      bnotes.insert(bnotes.begin(), add.note);
      auto& cnotes = transferred_cand[static_cast<size_t>(
                                          pos_in_cand[static_cast<size_t>(add.target_sched_idx)])]
                         .pn.reg_notes;
      cnotes.insert(cnotes.begin(), add.note);
    }

    std::vector<Insn> cand_body;
    cand_body.reserve(static_cast<size_t>(body_len));
    for (int pos = prologue_end; pos < epilogue_begin; ++pos) {
      Insn insn = transferred_cand[static_cast<size_t>(pos)];
      insn.luid = pos - prologue_end;
      cand_body.push_back(std::move(insn));
    }
    Sched1ProjectionContext cand_proj_ctx = st.proj_ctx;
    cand_proj_ctx.excluded_prologue_body_indices =
        FindInterleavedPrologueSaveBodyIndices(transferred_cand, st.bounds, st.block_idx, st.mm);
    Sched1ProjectionContext unsplit_cand_ctx = cand_proj_ctx;
    unsplit_cand_ctx.allow_post_call_combine_regs_split = false;
    unsplit_cand_ctx.allow_general_combine_regs_split = false;
    const Sched1ProjectionView unsplit_cand_view =
        ProjectPostReloadBlockToSched1View(cand_body, st.mm, st.live_at_end_s2, unsplit_cand_ctx);
    absl::btree_set<int> rmw_dead_sched_idxs;
    if (unsplit_cand_view.core_insns.size() <= 1) {
      continue;
    }
    const bool unsplit_ach = IsAchievable(unsplit_cand_view.core_insns, unsplit_cand_view.facts_s1,
                                          st.mm, Phase::kSched1, unsplit_cand_view.live_at_end_s1);
    if (!unsplit_ach) {
      if (!allow_post_call_rmw_splits && !allow_general_rmw_splits) {
        continue;
      }
      // Restore minimal erased `(REG_DEAD r)` + store-equiv `(REG_EQUIV (mem ...))`
      // notes on block-local `combine_regs` RMWs whenever the preimage only
      // achieves `kSched1` with those splits (`local-alloc.c:1266-1300, 1851-1886,
      // 990-1000`, `sched.c:1732, 2490`).
      const absl::btree_set<int> cand_rmw_splits = SelectMinimalCombineRegsRmwSplits(
          cand_body, cand_proj_ctx, st.live_at_end_s2, st.mm, allow_general_rmw_splits);
      if (cand_rmw_splits.empty()) {
        continue;
      }
      for (int body_idx : cand_rmw_splits) {
        const int cand_pos = prologue_end + body_idx;
        const int orig_si = cand_in_base[static_cast<size_t>(cand_pos)];
        const RtlExpr* s = SingleSetOf(transferred_cand[static_cast<size_t>(cand_pos)].pn.pattern);
        if (s != nullptr && s->SetDest().op == RtlOp::kReg &&
            !HasRegDeadNoteCovering(transferred_cand[static_cast<size_t>(cand_pos)].pn.reg_notes,
                                    s->SetDest().RegNo(), st.mm)) {
          const RtlRegNote dead_note{
              .kind = RtlMachineMode::kRegDead,
              .list_op = RtlOp::kExprList,
              .datum = CombineRegsRmwDeadDatum(*s),
          };
          auto& bnotes = transferred_base[static_cast<size_t>(orig_si)].pn.reg_notes;
          bnotes.insert(bnotes.begin(), dead_note);
          auto& cnotes = transferred_cand[static_cast<size_t>(cand_pos)].pn.reg_notes;
          cnotes.insert(cnotes.begin(), dead_note);
          auto& body_notes = cand_body[static_cast<size_t>(body_idx)].pn.reg_notes;
          body_notes.insert(body_notes.begin(), dead_note);
          rmw_dead_sched_idxs.insert(orig_si);
        }
      }
      if (rmw_dead_sched_idxs.empty()) {
        continue;
      }
      const std::vector<Stage0MemEquivAddition> split_equivs =
          CollectSched2ObstructedMemRegEquivAdditions(
              st.base_region.sched_block, transferred_cand, cand_in_base, prologue_end,
              epilogue_begin, st.live_at_end_s2, st.facts_s2, st.mm, st.cfg_ctx.stack_layout,
              st.proj_ctx.excluded_prologue_body_indices, rmw_dead_sched_idxs);
      for (const Stage0MemEquivAddition& add : split_equivs) {
        if (!added_equiv_targets.insert(add.target_sched_idx).second) {
          continue;
        }
        auto& bnotes = transferred_base[static_cast<size_t>(add.target_sched_idx)].pn.reg_notes;
        bnotes.insert(bnotes.begin(), add.note);
        const int cpos = pos_in_cand[static_cast<size_t>(add.target_sched_idx)];
        auto& cnotes = transferred_cand[static_cast<size_t>(cpos)].pn.reg_notes;
        cnotes.insert(cnotes.begin(), add.note);
        if (cpos >= prologue_end && cpos < epilogue_begin) {
          auto& body_notes = cand_body[static_cast<size_t>(cpos - prologue_end)].pn.reg_notes;
          body_notes.insert(body_notes.begin(), add.note);
        }
        rmw_dead_sched_idxs.insert(add.target_sched_idx);
      }
      const Sched1ProjectionView verify_cand_view =
          ProjectPostReloadBlockToSched1View(cand_body, st.mm, st.live_at_end_s2, unsplit_cand_ctx);
      if (verify_cand_view.core_insns.size() <= 1 ||
          !IsAchievable(verify_cand_view.core_insns, verify_cand_view.facts_s1, st.mm,
                        Phase::kSched1, verify_cand_view.live_at_end_s1)) {
        continue;
      }
    }

    // Strictly verify remaining gates:
    //   (a) forward `kSched2` replay on `transferred_cand` reproduces `transferred_base`,
    //   (b) `PreservesPostReloadOrderSafety(..., allow_transfer=false)` passes.
    const DepGraph g_cand_s2 = Analyze(transferred_cand, st.facts_s2, st.mm, Phase::kSched2);
    const ScheduleResult s2_replay = Schedule(transferred_cand, g_cand_s2, st.facts_s2, st.mm,
                                              Phase::kSched2, st.live_at_end_s2);
    if (static_cast<int>(s2_replay.order.size()) != n) {
      continue;
    }
    bool replay_matches = true;
    for (int pos = 0; pos < n; ++pos) {
      if (cand_in_base[static_cast<size_t>(s2_replay.order[static_cast<size_t>(pos)])] != pos) {
        replay_matches = false;
        break;
      }
    }
    const bool safe_ok =
        replay_matches && PreservesPostReloadOrderSafety(
                              transferred_base, cand_in_base, prologue_end, epilogue_begin,
                              st.live_at_end_s2, st.cfg_ctx.cfg_copy_pairs, st.facts_s2, st.mm,
                              /*allow_pure_reader_reg_dead_transfer=*/false,
                              st.cfg_ctx.stack_layout, st.proj_ctx.excluded_prologue_body_indices,
                              /*allow_moved_store_load_equiv_invalidation=*/
                              !stripped_equiv_targets.empty());
    if (!safe_ok) {
      continue;
    }

    absl::btree_set<int> combine_repair_touched;
    TryRepairCombineRegsPureReaderRegDeadConflicts(
        st.block_idx, st.bounds, st.proj_ctx, st.cfg_ctx, st.facts_s2, st.mm, st.live_at_end_s2,
        st.reload_adjacent, cand_in_base,
        /*allow_moved_store_load_equiv_invalidation=*/!stripped_equiv_targets.empty(),
        &transferred_base, &combine_repair_touched);
    if (transfers.empty() && added_equiv_targets.empty() && stripped_equiv_targets.empty() &&
        rmw_dead_sched_idxs.empty() && st.pre_touched_sched_idxs.empty() &&
        combine_repair_touched.empty()) {
      saw_zero_mutation_solution = true;
      continue;
    }

    // Commit the verified `REG_DEAD` transfers, `REG_EQUIV` recoveries, and
    // `combine_regs` RMW `REG_DEAD` attributions back to `out_block`.
    absl::btree_set<int> touched_sched_idxs = st.pre_touched_sched_idxs;
    for (const Stage0PureReaderNoteTransfer& tr : transfers) {
      touched_sched_idxs.insert(tr.from_idx);
      touched_sched_idxs.insert(tr.to_idx);
    }
    for (int si : added_equiv_targets) {
      touched_sched_idxs.insert(si);
    }
    for (int si : stripped_equiv_targets) {
      touched_sched_idxs.insert(si);
    }
    for (int si : rmw_dead_sched_idxs) {
      touched_sched_idxs.insert(si);
    }
    for (int si : combine_repair_touched) {
      touched_sched_idxs.insert(si);
    }
    CommitAttributedNotesToBlock(st.base_region, transferred_base, touched_sched_idxs, out_block);
    return PreimagePassResult::kCommitted;
  }
  return saw_zero_mutation_solution ? PreimagePassResult::kSolvedWithoutMutation
                                    : PreimagePassResult::kNotSolved;
}

// Restores minimal erased `(REG_DEAD r)` and obstructed `REG_EQUIV (mem ...)`
// notes for identity-order `local-alloc.c:1266-1300, 1851-1886` (`combine_regs`)
// RMW splits (`sched.c:1732, 2490`).
bool TryAttributeIdentityCombineRegsRmwSplits(const Stage0PureReaderBlockState& st,
                                              bool allow_general, RtlBasicBlock* out_block) {
  const int n = static_cast<int>(st.base_region.sched_block.size());
  const int prologue_end = st.bounds.prologue_end;
  const int epilogue_begin = st.bounds.epilogue_begin;
  const int body_len = epilogue_begin - prologue_end;
  const absl::btree_set<int> id_rmw_splits = SelectMinimalCombineRegsRmwSplits(
      st.base_body, st.proj_ctx, st.live_at_end_s2, st.mm, allow_general);
  if (id_rmw_splits.empty()) {
    return false;
  }
  std::vector<Insn> updated_base = st.base_region.sched_block;
  absl::btree_set<int> touched;
  for (int body_idx : id_rmw_splits) {
    const int si = prologue_end + body_idx;
    const RtlExpr* s = SingleSetOf(updated_base[static_cast<size_t>(si)].pn.pattern);
    if (s != nullptr && s->SetDest().op == RtlOp::kReg &&
        !HasRegDeadNoteCovering(updated_base[static_cast<size_t>(si)].pn.reg_notes,
                                s->SetDest().RegNo(), st.mm)) {
      auto& notes = updated_base[static_cast<size_t>(si)].pn.reg_notes;
      notes.insert(notes.begin(), RtlRegNote{
                                      .kind = RtlMachineMode::kRegDead,
                                      .list_op = RtlOp::kExprList,
                                      .datum = CombineRegsRmwDeadDatum(*s),
                                  });
      touched.insert(si);
    }
  }
  if (touched.empty() ||
      !InvertBlockOrder(updated_base, st.facts_s2, st.mm, Phase::kSched2, st.live_at_end_s2)
           .has_value()) {
    return false;
  }
  std::vector<int> id_perm(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) {
    id_perm[static_cast<size_t>(i)] = i;
  }
  const std::vector<Stage0MemEquivAddition> split_equivs =
      CollectSched2ObstructedMemRegEquivAdditions(
          st.base_region.sched_block, updated_base, id_perm, prologue_end, epilogue_begin,
          st.live_at_end_s2, st.facts_s2, st.mm, st.cfg_ctx.stack_layout,
          st.proj_ctx.excluded_prologue_body_indices, touched);
  for (const Stage0MemEquivAddition& add : split_equivs) {
    auto& bnotes = updated_base[static_cast<size_t>(add.target_sched_idx)].pn.reg_notes;
    bnotes.insert(bnotes.begin(), add.note);
    touched.insert(add.target_sched_idx);
  }
  std::vector<Insn> updated_body;
  updated_body.reserve(static_cast<size_t>(body_len));
  for (int i = prologue_end; i < epilogue_begin; ++i) {
    Insn insn = updated_base[static_cast<size_t>(i)];
    insn.luid = i - prologue_end;
    updated_body.push_back(std::move(insn));
  }
  const Sched1ProjectionView verify_view = ProjectPostReloadBlockToSched1View(
      updated_body, st.mm, st.live_at_end_s2, st.unsplit_base_ctx);
  if (verify_view.core_insns.size() <= 1 ||
      !IsAchievable(verify_view.core_insns, verify_view.facts_s1, st.mm, Phase::kSched1,
                    verify_view.live_at_end_s1)) {
    return false;
  }
  TryRepairCombineRegsPureReaderRegDeadConflicts(
      st.block_idx, st.bounds, st.proj_ctx, st.cfg_ctx, st.facts_s2, st.mm, st.live_at_end_s2,
      st.reload_adjacent, id_perm, /*allow_moved_store_load_equiv_invalidation=*/false,
      &updated_base, &touched);
  touched.insert(st.pre_touched_sched_idxs.begin(), st.pre_touched_sched_idxs.end());
  CommitAttributedNotesToBlock(st.base_region, updated_base, touched, out_block);
  return true;
}

// Mirrors `config/mips/mips.md:1846-1856, 2190-2248` (`andsi3` vs
// `zero_extendqisi2`/`zero_extendhisi2`), `final.c:1933, 2095` (`alter_subreg`),
// and `sched.c:2469-2501` (`birthing_insn_p`): `andi $d, $r, 0x00ff|0xffff` is
// assembly-identical between an `SImode` mask (`(set (reg:SI r) (op:SI ...))`,
// `birthing_insn_p == 1`) and a zero-extended `QI`/`HI` pseudo
// (`(set (subreg:SI (reg:QI/HI r) 0) (op:SI ...))`, `birthing_insn_p == 0` at
// `sched.c:2478`). When Passes 1-3 fail to make `st` `kSched1`-achievable,
// disambiguates a minimal subset of `(alu_def r, andi d r 255|65535)` pairs
// whose narrowing restores verified `kSched2` replay and `kSched1` achievability.
bool TryAttributeSubwordZeroExtendAndiPairs(const Stage0PureReaderBlockState& st,
                                            bool allow_general_rmw_splits,
                                            RtlBasicBlock* out_block) {
  const int prologue_end = st.bounds.prologue_end;
  const int epilogue_begin = st.bounds.epilogue_begin;
  const int body_len = epilogue_begin - prologue_end;
  if (body_len <= 1) {
    return false;
  }
  const bool fp_needed = st.facts_s2.frame_pointer_needed;
  auto is_alloc_gpr = [fp_needed](int r) { return (r >= 2 && r <= 25) || (r == 30 && !fp_needed); };
  auto has_equiv_or_equal = [](const RtlPatternAndNotes& pn) {
    return std::any_of(pn.reg_notes.begin(), pn.reg_notes.end(), [](const RtlRegNote& n) {
      return n.kind == RtlMachineMode::kRegEquiv || n.kind == RtlMachineMode::kRegEqual;
    });
  };
  struct SubwordAndiPair {
    int prod_idx = -1;
    int andi_idx = -1;
    int reg = -1;
    RtlMachineMode narrow_mode = RtlMachineMode::kNone;
    std::vector<int> narrow_store_idxs;
  };
  std::vector<SubwordAndiPair> cands;
  absl::btree_set<int> used_insns;
  for (int i = prologue_end; i < epilogue_begin; ++i) {
    const Insn& ins = st.base_region.sched_block[static_cast<size_t>(i)];
    if (ins.kind != Insn::Kind::kInsn || !ins.pn.pattern.IsSet() || has_equiv_or_equal(ins.pn)) {
      continue;
    }
    const RtlExpr& dst = ins.pn.pattern.SetDest();
    const RtlExpr& src = ins.pn.pattern.SetSrc();
    if (!dst.IsHardReg() || dst.mode != RtlMachineMode::kSi || dst.flags.volatil ||
        dst.flags.integrated || !is_alloc_gpr(dst.RegNo()) || src.op != RtlOp::kAnd ||
        src.mode != RtlMachineMode::kSi || src.children.size() != 2 ||
        !src.children[0].IsHardReg() || src.children[0].mode != RtlMachineMode::kSi ||
        src.children[0].flags.volatil || src.children[0].flags.integrated ||
        !is_alloc_gpr(src.children[0].RegNo()) || !src.children[1].IsConstInt()) {
      continue;
    }
    const int64_t mask = src.children[1].int_val;
    if (mask != 255 && mask != 65535) {
      continue;
    }
    const RtlMachineMode narrow_mode = (mask == 255) ? RtlMachineMode::kQi : RtlMachineMode::kHi;
    const int r = src.children[0].RegNo();
    if (dst.RegNo() != r && st.live_after_base[static_cast<size_t>(i)].contains(r)) {
      continue;
    }
    std::vector<int> narrow_store_idxs;
    for (int k = i - 1; k >= prologue_end; --k) {
      const Insn& pk = st.base_region.sched_block[static_cast<size_t>(k)];
      if (pk.kind == Insn::Kind::kCall || pk.kind == Insn::Kind::kJump) {
        break;
      }
      if (st.insn_info[static_cast<size_t>(k)].defs.contains(r)) {
        if (pk.kind == Insn::Kind::kInsn && pk.pn.pattern.IsSet() && !has_equiv_or_equal(pk.pn) &&
            !used_insns.contains(k)) {
          const RtlExpr& pdst = pk.pn.pattern.SetDest();
          const RtlExpr& psrc = pk.pn.pattern.SetSrc();
          const bool is_alu_rhs = psrc.op != RtlOp::kReg && psrc.op != RtlOp::kMem &&
                                  psrc.op != RtlOp::kConstInt && psrc.op != RtlOp::kConstDouble &&
                                  psrc.op != RtlOp::kZeroExtend && psrc.op != RtlOp::kSignExtend &&
                                  psrc.op != RtlOp::kSubreg;
          if (pdst.IsHardReg() && pdst.RegNo() == r && pdst.mode == RtlMachineMode::kSi &&
              !pdst.flags.volatil && !pdst.flags.integrated && is_alu_rhs) {
            cands.push_back(SubwordAndiPair{.prod_idx = k,
                                            .andi_idx = i,
                                            .reg = r,
                                            .narrow_mode = narrow_mode,
                                            .narrow_store_idxs = std::move(narrow_store_idxs)});
            used_insns.insert(k);
            used_insns.insert(i);
          }
        }
        break;
      }
      if (st.insn_info[static_cast<size_t>(k)].reads.contains(r)) {
        // Mirrors `config/mips/mips.md` (`movqi_internal2`/`movhi_internal2`):
        // a subword `sb`/`sh` store between the paradoxical-subreg ALU def and
        // `zero_extend:SI` `andi` only reads the narrow `QI`/`HI` value of `r`.
        const bool narrow_store_dst = pk.kind == Insn::Kind::kInsn && pk.pn.pattern.IsSet() &&
                                      pk.pn.pattern.SetDest().op == RtlOp::kMem &&
                                      pk.pn.pattern.SetDest().mode == narrow_mode &&
                                      !pk.pn.pattern.SetDest().ContainsReg(r);
        const RtlExpr* ssrc = narrow_store_dst ? &pk.pn.pattern.SetSrc() : nullptr;
        const RtlExpr* sreg =
            (ssrc != nullptr && ssrc->op == RtlOp::kSubreg && ssrc->mode == narrow_mode &&
             ssrc->int_val == 0 && ssrc->children.size() == 1 &&
             ssrc->children[0].mode == RtlMachineMode::kSi)
                ? &ssrc->children[0]
                : ((ssrc != nullptr && ssrc->mode == narrow_mode) ? ssrc : nullptr);
        if (sreg == nullptr || !sreg->IsHardReg() || sreg->RegNo() != r || sreg->flags.volatil ||
            sreg->flags.integrated) {
          break;
        }
        narrow_store_idxs.push_back(k);
      }
    }
  }
  if (cands.empty() || cands.size() > 8) {
    return false;
  }

  struct SubwordTrialOutcome {
    bool ok = false;
    bool used_tie_flips = false;
    int winning_tier = -1;
    std::vector<std::vector<int>> winning_preimages;
    RtlBasicBlock blk;
  };

  auto try_active =
      [&](const std::vector<bool>& active, bool allow_tie_flips, int forced_tier,
          const std::vector<std::vector<int>>* reuse_preimages) -> SubwordTrialOutcome {
    SubwordTrialOutcome out;
    ParsedSchedRegion trial_region = st.base_region;
    absl::btree_set<int> trial_touched = st.pre_touched_sched_idxs;
    int active_count = 0;
    for (size_t pi = 0; pi < cands.size(); ++pi) {
      if (!active[pi]) {
        continue;
      }
      ++active_count;
      const SubwordAndiPair& p = cands[pi];
      Insn& prod = trial_region.sched_block[static_cast<size_t>(p.prod_idx)];
      prod.pn.pattern.MutableSetDest() =
          RtlExpr::MakeSubreg(RtlMachineMode::kSi, RtlExpr::MakeReg(p.narrow_mode, p.reg), 0);
      // Mirrors `emit-rtl.c:515-516` (`regno_reg_rtx` unique mode per pseudo)
      // and `flow.c:2504-2534` (`mark_used_regs`): when `prod` reads
      // `(reg:SI p.reg)` and writes `(subreg:SI (reg:QI/HI p.reg) 0)`, the
      // `SImode` input pseudo and narrow output pseudo have distinct modes and
      // cannot be the same pseudo, so `flow` attaches `(REG_DEAD (reg:SI r))`
      // on `prod` when not already present.
      bool prod_reads_si_r = false;
      prod.pn.pattern.SetSrc().Visit([&](const RtlExpr& e) {
        if (e.IsHardReg() && !e.IsArgPointerReg() && e.RegNo() == p.reg &&
            e.mode == RtlMachineMode::kSi) {
          prod_reads_si_r = true;
        }
      });
      const bool prod_has_reg_dead_r = std::any_of(
          prod.pn.reg_notes.begin(), prod.pn.reg_notes.end(), [&](const RtlRegNote& rn) {
            return rn.kind == RtlMachineMode::kRegDead && rn.datum.IsHardReg() &&
                   rn.datum.RegNo() == p.reg;
          });
      if (prod_reads_si_r && !prod_has_reg_dead_r) {
        prod.pn.reg_notes.push_back(
            RtlRegNote{.kind = RtlMachineMode::kRegDead,
                       .list_op = RtlOp::kExprList,
                       .datum = RtlExpr::MakeReg(RtlMachineMode::kSi, p.reg)});
      }
      Insn& andi = trial_region.sched_block[static_cast<size_t>(p.andi_idx)];
      andi.pn.pattern.MutableSetSrc() = RtlExpr::MakeUnary(RtlOp::kZeroExtend, RtlMachineMode::kSi,
                                                           RtlExpr::MakeReg(p.narrow_mode, p.reg));
      bool has_reg_dead_r = false;
      for (RtlRegNote& rn : andi.pn.reg_notes) {
        if (rn.kind == RtlMachineMode::kRegDead && rn.datum.IsHardReg() &&
            rn.datum.RegNo() == p.reg) {
          if (rn.datum.mode == RtlMachineMode::kSi) {
            rn.datum.mode = p.narrow_mode;
          }
          has_reg_dead_r = true;
        }
      }
      // Mirrors `flow.c:2504-2529` (`mark_used_regs`): when an in-place `andi`
      // becomes `(set (reg:SI r) (zero_extend:SI (reg:QI/HI r)))`, the narrow
      // input pseudo and `SImode` output pseudo have distinct modes and cannot
      // be the same pseudo, so `flow` attaches `(REG_DEAD (reg:QI/HI r))`.
      if (!has_reg_dead_r && andi.pn.pattern.SetDest().RegNo() == p.reg) {
        andi.pn.reg_notes.push_back(RtlRegNote{.kind = RtlMachineMode::kRegDead,
                                               .list_op = RtlOp::kExprList,
                                               .datum = RtlExpr::MakeReg(p.narrow_mode, p.reg)});
      }
      trial_touched.insert(p.prod_idx);
      trial_touched.insert(p.andi_idx);
      for (int sk : p.narrow_store_idxs) {
        Insn& st_insn = trial_region.sched_block[static_cast<size_t>(sk)];
        st_insn.pn.pattern.MutableSetSrc() = RtlExpr::MakeReg(p.narrow_mode, p.reg);
        trial_touched.insert(sk);
      }
    }
    if (active_count == 0) {
      return out;
    }
    std::vector<Insn> trial_body;
    trial_body.reserve(static_cast<size_t>(body_len));
    for (int i = prologue_end; i < epilogue_begin; ++i) {
      Insn insn = trial_region.sched_block[static_cast<size_t>(i)];
      insn.luid = i - prologue_end;
      trial_body.push_back(std::move(insn));
    }

    auto reset_scratch = [&]() { out.blk = *out_block; };

    const Sched1ProjectionView unsplit_view = ProjectPostReloadBlockToSched1View(
        trial_body, st.mm, st.live_at_end_s2, st.unsplit_base_ctx);
    if (unsplit_view.core_insns.size() > 1 &&
        IsAchievable(unsplit_view.core_insns, unsplit_view.facts_s1, st.mm, Phase::kSched1,
                     unsplit_view.live_at_end_s1) &&
        IsAchievable(trial_region.sched_block, st.facts_s2, st.mm, Phase::kSched2,
                     st.live_at_end_s2)) {
      reset_scratch();
      CommitAttributedNotesToBlock(trial_region, trial_region.sched_block, trial_touched, &out.blk);
      out.ok = true;
      return out;
    }

    const Stage0PureReaderBlockState trial_state{
        .block_idx = st.block_idx,
        .base_region = trial_region,
        .bounds = st.bounds,
        .base_body = trial_body,
        .proj_ctx = st.proj_ctx,
        .unsplit_base_ctx = st.unsplit_base_ctx,
        .cfg_ctx = st.cfg_ctx,
        .facts_s2 = st.facts_s2,
        .mm = st.mm,
        .live_at_end_s2 = st.live_at_end_s2,
        .reload_adjacent = st.reload_adjacent,
        .insn_info = st.insn_info,
        .live_after_base = st.live_after_base,
        .pre_touched_sched_idxs = trial_touched,
    };

    for (bool allow_gen : {false, true}) {
      if (allow_gen && !allow_general_rmw_splits) {
        break;
      }
      reset_scratch();
      if (TryAttributeIdentityCombineRegsRmwSplits(trial_state, allow_gen, &out.blk)) {
        out.ok = true;
        return out;
      }
    }

    if (reuse_preimages != nullptr && !reuse_preimages->empty()) {
      reset_scratch();
      const bool allow_gen = allow_general_rmw_splits && (forced_tier > 0);
      if (TryAttributeBlockViaPreimageCandidates(trial_state, *reuse_preimages,
                                                 /*allow_post_call_rmw_splits=*/true, allow_gen,
                                                 &out.blk) != PreimagePassResult::kNotSolved) {
        out.ok = true;
        out.winning_tier = forced_tier;
        out.winning_preimages = *reuse_preimages;
        return out;
      }
    }

    // Search preimages progressively (fast no-tie-flip pass across tiers first,
    // then optional bounded tie-flip fallback), stopping at the first verified
    // solution.
    const int max_tier = allow_general_rmw_splits ? 2 : 0;
    const int tier_lo = (forced_tier >= 0) ? forced_tier : 0;
    const int tier_hi = (forced_tier >= 0) ? std::min(forced_tier, max_tier) : max_tier;
    for (bool tf : {false, true}) {
      if (tf && !allow_tie_flips) {
        break;
      }
      for (int tier = tier_lo; tier <= tier_hi; ++tier) {
        Sched1ProjectionContext tctx = st.proj_ctx;
        if (tier == 1) {
          tctx.allow_call_used_general_combine_regs_split = true;
        } else if (tier == 2) {
          tctx.allow_general_combine_regs_split = true;
        }
        const Sched1ProjectionView tview =
            ProjectPostReloadBlockToSched1View(trial_body, st.mm, st.live_at_end_s2, tctx);
        if (tier > 0 && tview.implicit_combine_regs_split_orig_indices.empty()) {
          continue;
        }
        const std::vector<std::vector<int>> tcands = FindStage0Sched2PreimageCandidates(
            trial_region.sched_block, st.block_idx, st.bounds, tview, tctx, st.cfg_ctx, st.facts_s2,
            st.mm, st.live_at_end_s2, st.reload_adjacent,
            /*allow_pure_reader_reg_dead_transfer=*/true, /*allow_tie_flips=*/tf);
        if (tcands.empty()) {
          continue;
        }
        reset_scratch();
        if (TryAttributeBlockViaPreimageCandidates(trial_state, tcands,
                                                   /*allow_post_call_rmw_splits=*/true,
                                                   /*allow_general_rmw_splits=*/(tier > 0),
                                                   &out.blk) != PreimagePassResult::kNotSolved) {
          out.ok = true;
          out.used_tie_flips = tf;
          out.winning_tier = tier;
          out.winning_preimages = tcands;
          return out;
        }
      }
    }
    return out;
  };

  auto commit_outcome = [&](SubwordTrialOutcome&& outcome) { *out_block = std::move(outcome.blk); };

  std::vector<bool> chosen(cands.size(), true);
  SubwordTrialOutcome best =
      try_active(chosen, /*allow_tie_flips=*/true, /*forced_tier=*/-1, /*reuse_preimages=*/nullptr);
  if (best.ok) {
    if (cands.size() > 1) {
      const bool allow_min_search = !best.used_tie_flips;
      for (size_t rev = cands.size(); rev > 0; --rev) {
        const size_t idx = rev - 1;
        chosen[idx] = false;
        SubwordTrialOutcome reduced =
            try_active(chosen, /*allow_tie_flips=*/false, allow_min_search ? -1 : best.winning_tier,
                       best.winning_preimages.empty() ? nullptr : &best.winning_preimages);
        if (reduced.ok) {
          best = std::move(reduced);
        } else {
          chosen[idx] = true;
        }
      }
    }
    commit_outcome(std::move(best));
    return true;
  }
  if (cands.size() > 1 && cands.size() <= 4) {
    for (size_t idx = 0; idx < cands.size(); ++idx) {
      std::vector<bool> single(cands.size(), false);
      single[idx] = true;
      SubwordTrialOutcome sub = try_active(single, /*allow_tie_flips=*/false, /*forced_tier=*/-1,
                                           /*reuse_preimages=*/nullptr);
      if (sub.ok) {
        commit_outcome(std::move(sub));
        return true;
      }
    }
  }
  return false;
}

std::vector<Insn> SliceStage0BodyInsns(absl::Span<const Insn> seq, const PostReloadBodyBounds& b) {
  std::vector<Insn> body;
  body.reserve(static_cast<size_t>(std::max(0, b.epilogue_begin - b.prologue_end)));
  for (int i = b.prologue_end; i < b.epilogue_begin; ++i) {
    Insn insn = seq[static_cast<size_t>(i)];
    insn.luid = i - b.prologue_end;
    body.push_back(std::move(insn));
  }
  return body;
}

// Mirrors `sched.c:2469-2549` (`birthing_insn_p`, `reg_n_sets[i] == 1`) +
// `flow.c:2506-2515` (`mark_used_regs`): when Passes 1-4 fail to find a
// `kSched1`-achievable preimage, Stage 0 RMW attribution may have attached
// speculative `(REG_DEAD hr)` notes across a multi-step intra-block user
// accumulator (`reg_n_sets > 1`), flipping `birthing_insn_p` from 0 to 1.
// Retracts per-register RMW chains that strictly reduce
// `ScheduleClosestSched1CoreOrder` displacement (`m` or `m - 1` steps),
// preferring verified `kSched1`+`kSched2` solutions and requesting an alias
// retry if only a `kSched2`-achievable retraction succeeds.
bool TryRetractSpeculativeRmwChainDeadNotes(const Stage0PureReaderBlockState& st,
                                            bool allow_unverified_fallback,
                                            RtlBasicBlock* out_block,
                                            bool* out_used_unverified_fallback) {
  const int prologue_end = st.bounds.prologue_end;
  const int epilogue_begin = st.bounds.epilogue_begin;
  if (epilogue_begin - prologue_end <= 2) return false;
  struct RmwChain {
    int regno = -1;
    int init_def_idx = -1;
    std::vector<std::pair<int, RtlMachineMode>> steps;
  };
  absl::btree_map<int, RmwChain> active;
  absl::btree_map<int, int> last_def;
  std::vector<RmwChain> chains;
  auto flush_overlapping = [&](int lo, int hi, int skip_r) {
    for (auto it = active.begin(); it != active.end();) {
      const int cr = it->first;
      const int cnr = it->second.steps.empty()
                          ? 1
                          : std::max(1, st.mm.HardRegNRegs(cr, it->second.steps.back().second));
      if (cr != skip_r && cr < hi && lo < cr + cnr) {
        if (it->second.steps.size() >= 2) chains.push_back(std::move(it->second));
        it = active.erase(it);
      } else {
        ++it;
      }
    }
  };
  auto visit_def_spans = [&](auto&& self, const RtlExpr& pat, int rmw_r, int idx) -> void {
    if (pat.op == RtlOp::kParallel) {
      for (const RtlExpr& ch : pat.children) self(self, ch, rmw_r, idx);
      return;
    }
    if ((pat.op != RtlOp::kSet && pat.op != RtlOp::kClobber) || pat.children.empty()) return;
    const RtlExpr& dst = pat.children[0];
    const RtlExpr* inner = &dst;
    while ((inner->op == RtlOp::kSubreg || inner->op == RtlOp::kStrictLowPart ||
            inner->op == RtlOp::kZeroExtract || inner->op == RtlOp::kSignExtract) &&
           !inner->children.empty()) {
      inner = &inner->children[0];
    }
    if (inner->op != RtlOp::kReg) return;
    const int base = inner->RegNo();
    int nr = std::max(1, st.mm.HardRegNRegs(base, inner->mode));
    if (dst.op == RtlOp::kSubreg && dst.int_val == 0 && dst.children.size() == 1 &&
        &dst.children[0] == inner) {
      nr = std::max(nr, st.mm.HardRegNRegs(base, dst.mode));
    }
    flush_overlapping(base, base + nr, rmw_r);
    for (int w = 0; w < nr; ++w) last_def[base + w] = idx;
  };
  for (int i = prologue_end; i < epilogue_begin; ++i) {
    const Insn& insn = st.base_region.sched_block[static_cast<size_t>(i)];
    if (insn.kind == Insn::Kind::kCall || insn.kind == Insn::Kind::kJump) {
      flush_overlapping(0, kMipsFirstPseudoRegister, -1);
      last_def.clear();
      continue;
    }
    int rmw_r = -1, r = -1;
    RtlMachineMode m = RtlMachineMode::kVoid;
    const RtlExpr* s = SingleSetOf(insn.pn.pattern);
    const auto pit = (s != nullptr && s->SetDest().op == RtlOp::kReg)
                         ? last_def.find(s->SetDest().RegNo())
                         : last_def.end();
    if (s != nullptr && s->SetDest().op == RtlOp::kReg &&
        MatchSpeculativeSelfSetRmwDead(insn, st.unsplit_base_ctx.is_entry_block,
                                       pit != last_def.end(), &r, &m)) {
      if (auto ait = active.find(r); ait != active.end() && !ait->second.steps.empty() &&
                                     ait->second.steps.back().second != m) {
        flush_overlapping(r, r + 1, -1);
      }
      rmw_r = r;
      RmwChain& ch = active[r];
      if (ch.regno < 0) {
        ch.regno = r;
        ch.init_def_idx = (pit != last_def.end()) ? pit->second : -1;
      }
      ch.steps.emplace_back(i, m);
    }
    visit_def_spans(visit_def_spans, insn.pn.pattern, rmw_r, i);
  }
  flush_overlapping(0, kMipsFirstPseudoRegister, -1);
  if (chains.empty()) return false;

  auto strip_notes = [&](std::vector<Insn>* insns, int offset, const RmwChain& ch, size_t count,
                         absl::btree_set<int>* touched = nullptr) {
    for (size_t k = 0; k < count; ++k) {
      const int si = ch.steps[k].first;
      const RtlMachineMode m = ch.steps[k].second;
      auto& notes = (*insns)[static_cast<size_t>(si - offset)].pn.reg_notes;
      notes.erase(std::remove_if(notes.begin(), notes.end(),
                                 [&](const RtlRegNote& n) {
                                   return n.kind == RtlMachineMode::kRegDead &&
                                          n.datum.op == RtlOp::kReg &&
                                          n.datum.RegNo() == ch.regno && n.datum.mode == m;
                                 }),
                  notes.end());
      if (touched != nullptr) touched->insert(si);
    }
  };
  auto build_tracked = [&](const RmwChain& ch) {
    absl::btree_set<int> tracked;
    if (ch.init_def_idx >= prologue_end && ch.init_def_idx < epilogue_begin) {
      tracked.insert(ch.init_def_idx - prologue_end);
    }
    for (const auto& [si, _] : ch.steps) tracked.insert(si - prologue_end);
    return tracked;
  };
  auto eval_disp = [&](absl::Span<const Insn> eval_b,
                       const absl::btree_set<int>& tracked) -> std::pair<int, int> {
    const Sched1ProjectionView view =
        ProjectPostReloadBlockToSched1View(eval_b, st.mm, st.live_at_end_s2, st.unsplit_base_ctx);
    const size_t cn = view.core_insns.size();
    if (cn <= 1) return {0, 0};
    const std::vector<int> ord = ScheduleClosestSched1CoreOrder(view, st.mm);
    if (ord.size() != cn) return {static_cast<int>(tracked.size()), static_cast<int>(cn)};
    int cdisp = 0, tdisp = 0;
    for (size_t ci = 0; ci < cn; ++ci) {
      if (ord[ci] == static_cast<int>(ci)) continue;
      ++tdisp;
      if (ci < view.core_to_orig_index.size() && tracked.contains(view.core_to_orig_index[ci])) {
        ++cdisp;
      }
    }
    return {cdisp, tdisp};
  };

  struct Ranked {
    size_t idx = 0, strip = 0;
    int tdrop = 0, cdrop = 0;
  };
  std::vector<Ranked> ranked;
  for (size_t ci = 0; ci < chains.size(); ++ci) {
    const RmwChain& ch = chains[ci];
    const absl::btree_set<int> tracked = build_tracked(ch);
    const auto [bc, bt] = eval_disp(st.base_body, tracked);
    if (bt == 0 || bc < 2) continue;
    const size_t m = ch.steps.size();
    std::optional<Ranked> best;
    for (size_t sc : {m, m - 1}) {
      if (sc == 0) continue;
      std::vector<Insn> cand(st.base_body.begin(), st.base_body.end());
      strip_notes(&cand, prologue_end, ch, sc);
      const auto [cc, ct] = eval_disp(cand, tracked);
      if (cc < bc && ct < bt) {
        const Ranked r{.idx = ci, .strip = sc, .tdrop = bt - ct, .cdrop = bc - cc};
        if (!best || r.cdrop > best->cdrop || (r.cdrop == best->cdrop && r.tdrop > best->tdrop)) {
          best = r;
        }
      }
    }
    if (best) ranked.push_back(*best);
  }
  if (ranked.empty()) return false;
  std::sort(ranked.begin(), ranked.end(), [](const Ranked& a, const Ranked& b) {
    return a.tdrop != b.tdrop ? a.tdrop > b.tdrop
                              : (a.cdrop != b.cdrop ? a.cdrop > b.cdrop : a.idx < b.idx);
  });

  std::vector<std::vector<Ranked>> trials;
  for (const Ranked& rc : ranked) trials.push_back({rc});
  if (ranked.size() >= 2) trials.push_back(ranked);
  for (const std::vector<Ranked>& tset : trials) {
    ParsedSchedRegion trial_region = st.base_region;
    std::vector<InsnRegReadDefDeaths> trial_info(st.insn_info.begin(), st.insn_info.end());
    absl::btree_set<int> touched = st.pre_touched_sched_idxs;
    for (const Ranked& rc : tset) {
      strip_notes(&trial_region.sched_block, 0, chains[rc.idx], rc.strip, &touched);
      for (size_t k = 0; k < rc.strip; ++k) {
        const int si = chains[rc.idx].steps[k].first;
        trial_info[static_cast<size_t>(si)] =
            CollectInsnRegReadDefDeaths(trial_region.sched_block[static_cast<size_t>(si)], st.mm);
      }
    }
    const std::vector<Insn> trial_body = SliceStage0BodyInsns(trial_region.sched_block, st.bounds);
    const Sched1ProjectionView uview = ProjectPostReloadBlockToSched1View(
        trial_body, st.mm, st.live_at_end_s2, st.unsplit_base_ctx);
    if (uview.core_insns.size() > 1 &&
        IsAchievable(uview.core_insns, uview.facts_s1, st.mm, Phase::kSched1,
                     uview.live_at_end_s1) &&
        IsAchievable(trial_region.sched_block, st.facts_s2, st.mm, Phase::kSched2,
                     st.live_at_end_s2)) {
      CommitAttributedNotesToBlock(trial_region, trial_region.sched_block, touched, out_block);
      return true;
    }
    const Stage0PureReaderBlockState tstate{
        st.block_idx,        trial_region, st.bounds,          trial_body, st.proj_ctx,
        st.unsplit_base_ctx, st.cfg_ctx,   st.facts_s2,        st.mm,      st.live_at_end_s2,
        st.reload_adjacent,  trial_info,   st.live_after_base, touched};
    if (TryAttributeIdentityCombineRegsRmwSplits(tstate, /*allow_general=*/false, out_block)) {
      return true;
    }
    const Sched1ProjectionView tview =
        ProjectPostReloadBlockToSched1View(trial_body, st.mm, st.live_at_end_s2, st.proj_ctx);
    for (bool tf : {false, true}) {
      const std::vector<std::vector<int>> tcands = FindStage0Sched2PreimageCandidates(
          trial_region.sched_block, st.block_idx, st.bounds, tview, st.proj_ctx, st.cfg_ctx,
          st.facts_s2, st.mm, st.live_at_end_s2, st.reload_adjacent,
          /*allow_pure_reader_reg_dead_transfer=*/true, /*allow_tie_flips=*/tf);
      if (!tcands.empty() &&
          TryAttributeBlockViaPreimageCandidates(
              tstate, tcands, /*allow_post_call_rmw_splits=*/true,
              /*allow_general_rmw_splits=*/false, out_block) != PreimagePassResult::kNotSolved) {
        return true;
      }
    }
  }
  if (!allow_unverified_fallback) return false;
  ParsedSchedRegion best_region = st.base_region;
  absl::btree_set<int> best_touched = st.pre_touched_sched_idxs;
  bool any_committed = false;
  for (const Ranked& rc : ranked) {
    if (rc.cdrop < 2 || rc.tdrop < 4) continue;
    const RmwChain& ch = chains[rc.idx];
    const absl::btree_set<int> tracked = build_tracked(ch);
    const auto [cc, ct] =
        eval_disp(SliceStage0BodyInsns(best_region.sched_block, st.bounds), tracked);
    ParsedSchedRegion cand_region = best_region;
    absl::btree_set<int> cand_touched = best_touched;
    strip_notes(&cand_region.sched_block, 0, ch, rc.strip, &cand_touched);
    const auto [nc, nt] =
        eval_disp(SliceStage0BodyInsns(cand_region.sched_block, st.bounds), tracked);
    if (cc - nc >= 2 && ct - nt >= 4 &&
        IsAchievable(cand_region.sched_block, st.facts_s2, st.mm, Phase::kSched2,
                     st.live_at_end_s2)) {
      best_region = std::move(cand_region);
      best_touched = std::move(cand_touched);
      any_committed = true;
    }
  }
  if (!any_committed) return false;
  CommitAttributedNotesToBlock(best_region, best_region.sched_block, best_touched, out_block);
  if (out_used_unverified_fallback != nullptr) *out_used_unverified_fallback = true;
  return true;
}

std::vector<AdjacentPair> CollectStage0ReloadAdjacent(absl::Span<const Insn> seq,
                                                      const MachineModel& mm,
                                                      const PostReloadStackLayout& layout) {
  std::vector<AdjacentPair> out;
  for (int i = 0; i + 1 < static_cast<int>(seq.size()); ++i) {
    if (IsAdjacentMdOutputReloadPair(seq[static_cast<size_t>(i)],
                                     seq[static_cast<size_t>(i + 1)]) ||
        IsAdjacentReloadContiguityPair(seq[static_cast<size_t>(i)], seq[static_cast<size_t>(i + 1)],
                                       mm, layout)) {
      out.push_back(AdjacentPair{.first = i, .second = i + 1});
    }
  }
  return out;
}

void ComputeStage0InsnInfoAndLiveAfter(absl::Span<const Insn> seq, const MachineModel& mm,
                                       const absl::btree_set<int>& live_at_end,
                                       std::vector<InsnRegReadDefDeaths>* info_out,
                                       std::vector<absl::btree_set<int>>* live_after_out) {
  const int n = static_cast<int>(seq.size());
  info_out->resize(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) {
    (*info_out)[static_cast<size_t>(i)] =
        CollectInsnRegReadDefDeaths(seq[static_cast<size_t>(i)], mm);
  }
  live_after_out->resize(static_cast<size_t>(n));
  absl::btree_set<int> cur = live_at_end;
  for (int i = n - 1; i >= 0; --i) {
    (*live_after_out)[static_cast<size_t>(i)] = cur;
    for (int d : (*info_out)[static_cast<size_t>(i)].defs) cur.erase(d);
    for (int r : (*info_out)[static_cast<size_t>(i)].reads) cur.insert(r);
  }
}

struct Stage0SpeculativeRmwRollback {
  size_t block_idx = 0;
  RtlBasicBlock orig_block;
};

bool AttributeSched2PureReaderRegDeadNotesImpl(
    RtlControlFlowGraph* cfg, const CompilationProfile& profile,
    bool allow_unverified_rmw_chain_fallback,
    std::vector<Stage0SpeculativeRmwRollback>* out_speculative_rollbacks) {
  if (cfg == nullptr || cfg->rpo_blocks.empty()) {
    return false;
  }
  std::vector<std::string> effective_flags;
  effective_flags.reserve(profile.c_flags.size() + 1);
  effective_flags.push_back(absl::StrCat("-O", profile.optimize_level));
  effective_flags.insert(effective_flags.end(), profile.c_flags.begin(), profile.c_flags.end());
  const ParsedCompilerFlags flags = ParsedCompilerFlags::Parse(effective_flags);
  if (flags.opt_level <= 0 || !flags.RunsSched1() || !flags.RunsSched2()) {
    return false;
  }
  const MachineModel mm = MachineModel::FromProfile(profile);
  const size_t num_blocks = cfg->rpo_blocks.size();
  bool any_needs_alias_retry = false;

  RtlControlFlowGraph live_cfg = *cfg;
  ReconstructRtlLiveness(
      &live_cfg, profile,
      {.reload_completed = true, .update_reg_notes = false, .preserve_phantom_pseudos = false});
  const RegFacts facts_s2 = RegFacts::FromCfg(*cfg, profile, Phase::kSched2);
  const std::vector<int> restored_b0_args = PredictStage0RestoredB0ArgDefs(*cfg, profile);
  const CfgSched1Context cfg_ctx = ComputeCfgSched1Context(*cfg, live_cfg, mm, restored_b0_args);
  const absl::btree_set<int> empty_pre_touched;

  for (size_t b = 0; b < num_blocks; ++b) {
    const RtlBasicBlock& orig_blk = cfg->rpo_blocks[b];
    if (BlockHasSequenceInsn(orig_blk)) {
      continue;
    }
    const ParsedSchedRegion base_region = ParseBlockForSchedModel(orig_blk, b, Phase::kSched2);
    if (!base_region.valid || base_region.has_mid_block_loop_barrier) {
      continue;
    }
    const int n = static_cast<int>(base_region.sched_block.size());
    if (n <= 2) {
      continue;
    }
    absl::btree_set<int> live_at_end_s2;
    for (int succ : orig_blk.successors) {
      if (const auto it = live_cfg.sideband.basic_block_live_at_start.find(succ);
          it != live_cfg.sideband.basic_block_live_at_start.end()) {
        live_at_end_s2.insert(it->second.begin(), it->second.end());
      }
    }
    const PostReloadBodyBounds bounds = FindPostReloadBodyBounds(base_region.sched_block, b);
    const int prologue_end = bounds.prologue_end;
    const int epilogue_begin = bounds.epilogue_begin;
    const int body_len = epilogue_begin - prologue_end;
    if (body_len <= 1) {
      continue;
    }
    std::vector<Insn> base_body;
    base_body.reserve(static_cast<size_t>(body_len));
    for (int i = prologue_end; i < epilogue_begin; ++i) {
      Insn insn = base_region.sched_block[static_cast<size_t>(i)];
      insn.luid = i - prologue_end;
      base_body.push_back(std::move(insn));
    }
    Sched1ProjectionContext proj_ctx = BuildSched1ProjectionContextForBlock(b, cfg_ctx);
    proj_ctx.excluded_prologue_body_indices =
        FindInterleavedPrologueSaveBodyIndices(base_region.sched_block, bounds, b, mm);

    Sched1ProjectionContext unsplit_base_ctx = proj_ctx;
    unsplit_base_ctx.allow_post_call_combine_regs_split = false;
    unsplit_base_ctx.allow_general_combine_regs_split = false;
    const Sched1ProjectionView unsplit_base_view =
        ProjectPostReloadBlockToSched1View(base_body, mm, live_at_end_s2, unsplit_base_ctx);
    const bool direct_s1_ok = unsplit_base_view.core_insns.size() <= 1 ||
                              IsAchievable(unsplit_base_view.core_insns, unsplit_base_view.facts_s1,
                                           mm, Phase::kSched1, unsplit_base_view.live_at_end_s1);
    if (direct_s1_ok) {
      std::vector<Insn> repaired_base = base_region.sched_block;
      absl::btree_set<int> early_touched;
      if (unsplit_base_view.core_insns.size() > 1) {
        std::vector<int> id_cand(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
          id_cand[static_cast<size_t>(i)] = i;
        }
        std::vector<AdjacentPair> early_reload_adj;
        for (int i = 0; i + 1 < n; ++i) {
          if (IsAdjacentMdOutputReloadPair(base_region.sched_block[static_cast<size_t>(i)],
                                           base_region.sched_block[static_cast<size_t>(i + 1)]) ||
              IsAdjacentReloadContiguityPair(base_region.sched_block[static_cast<size_t>(i)],
                                             base_region.sched_block[static_cast<size_t>(i + 1)],
                                             mm, cfg_ctx.stack_layout)) {
            early_reload_adj.push_back(AdjacentPair{.first = i, .second = i + 1});
          }
        }
        TryRepairCombineRegsPureReaderRegDeadConflicts(
            b, bounds, proj_ctx, cfg_ctx, facts_s2, mm, live_at_end_s2, early_reload_adj, id_cand,
            /*allow_moved_store_load_equiv_invalidation=*/false, &repaired_base, &early_touched);
      }
      if (!early_touched.empty() && unsplit_base_view.core_insns.size() > 1) {
        CommitAttributedNotesToBlock(base_region, repaired_base, early_touched,
                                     &cfg->rpo_blocks[b]);
      }
      continue;
    }

    const Sched1ProjectionView base_view =
        ProjectPostReloadBlockToSched1View(base_body, mm, live_at_end_s2, proj_ctx);
    const std::vector<AdjacentPair> reload_adjacent =
        CollectStage0ReloadAdjacent(base_region.sched_block, mm, cfg_ctx.stack_layout);
    const std::vector<std::vector<int>> base_preimages =
        FindStage0Sched2PreimageCandidates(base_region.sched_block, b, bounds, base_view, proj_ctx,
                                           cfg_ctx, facts_s2, mm, live_at_end_s2, reload_adjacent);
    std::vector<InsnRegReadDefDeaths> insn_info;
    std::vector<absl::btree_set<int>> live_after_base;
    ComputeStage0InsnInfoAndLiveAfter(base_region.sched_block, mm, live_at_end_s2, &insn_info,
                                      &live_after_base);

    const Stage0PureReaderBlockState block_state{
        .block_idx = b,
        .base_region = base_region,
        .bounds = bounds,
        .base_body = base_body,
        .proj_ctx = proj_ctx,
        .unsplit_base_ctx = unsplit_base_ctx,
        .cfg_ctx = cfg_ctx,
        .facts_s2 = facts_s2,
        .mm = mm,
        .live_at_end_s2 = live_at_end_s2,
        .reload_adjacent = reload_adjacent,
        .insn_info = insn_info,
        .live_after_base = live_after_base,
        .pre_touched_sched_idxs = empty_pre_touched,
    };

    // Pass 1a: post-call `combine_regs` identity splits (`sched.c:1732`,
    // `local-alloc.c:1266-1300`) match Stage 3's default projection and run
    // before pure-reorder exit so Stage 2 and Stage 3 never disagree.
    if (TryAttributeIdentityCombineRegsRmwSplits(block_state, /*allow_general=*/false,
                                                 &cfg->rpo_blocks[b])) {
      continue;
    }

    // Pass 1b: try `kSched2` preimages with post-call `combine_regs` RMW splits
    // (without general intra-block RMW splits).
    if (TryAttributeBlockViaPreimageCandidates(block_state, base_preimages,
                                               /*allow_post_call_rmw_splits=*/true,
                                               /*allow_general_rmw_splits=*/false,
                                               &cfg->rpo_blocks[b]) !=
        PreimagePassResult::kNotSolved) {
      continue;
    }

    // Pass 1c: disambiguate `andi $d, $r, 0x00ff|0xffff` (`mips.md:1846-1856,
    // 2190-2248`, `final.c:1933, 2095`, `sched.c:2469-2501`) into subword
    // `(set (subreg:SI (reg:QI/HI r) 0) ...)` + `(zero_extend:SI (reg:QI/HI r))`
    // pairs WITHOUT speculative general `combine_regs` RMW splits before Pass 2/3
    // can invent self-set `(REG_DEAD r)` splits on unrelated hard registers.
    if (TryAttributeSubwordZeroExtendAndiPairs(block_state, /*allow_general_rmw_splits=*/false,
                                               &cfg->rpo_blocks[b])) {
      continue;
    }

    // Pass 2: general intra-block `combine_regs` identity RMW splits when no
    // zero-split or post-call `kSched2` preimage exists.
    if (TryAttributeIdentityCombineRegsRmwSplits(block_state, /*allow_general=*/true,
                                                 &cfg->rpo_blocks[b])) {
      continue;
    }

    // Pass 3: discover `kSched2` preimages with general `combine_regs` RMW splits
    // enabled so blocks needing BOTH a `sched2` reorder and an RMW `(REG_DEAD r)`
    // attribution are found cleanly (trying call-used-only RMW splits first so
    // callee-saved multi-set accumulators do not distort `birthing_insn_p`).
    std::vector<std::vector<int>> split_preimages = base_preimages;
    Sched1ProjectionContext cu_proj_ctx = proj_ctx;
    cu_proj_ctx.allow_call_used_general_combine_regs_split = true;
    const Sched1ProjectionView cu_base_view =
        ProjectPostReloadBlockToSched1View(base_body, mm, live_at_end_s2, cu_proj_ctx);
    if (!cu_base_view.implicit_combine_regs_split_orig_indices.empty()) {
      for (std::vector<int>& gc : FindStage0Sched2PreimageCandidates(
               base_region.sched_block, b, bounds, cu_base_view, cu_proj_ctx, cfg_ctx, facts_s2, mm,
               live_at_end_s2, reload_adjacent)) {
        split_preimages.push_back(std::move(gc));
      }
    }
    Sched1ProjectionContext gen_proj_ctx = proj_ctx;
    gen_proj_ctx.allow_general_combine_regs_split = true;
    const Sched1ProjectionView gen_base_view =
        ProjectPostReloadBlockToSched1View(base_body, mm, live_at_end_s2, gen_proj_ctx);
    if (!gen_base_view.implicit_combine_regs_split_orig_indices.empty()) {
      std::vector<std::vector<int>> gen_cands = FindStage0Sched2PreimageCandidates(
          base_region.sched_block, b, bounds, gen_base_view, gen_proj_ctx, cfg_ctx, facts_s2, mm,
          live_at_end_s2, reload_adjacent);
      for (std::vector<int>& gc : gen_cands) {
        split_preimages.push_back(std::move(gc));
      }
    }
    if (!split_preimages.empty()) {
      if (TryAttributeBlockViaPreimageCandidates(block_state, split_preimages,
                                                 /*allow_post_call_rmw_splits=*/true,
                                                 /*allow_general_rmw_splits=*/true,
                                                 &cfg->rpo_blocks[b]) !=
          PreimagePassResult::kNotSolved) {
        continue;
      }
    }

    // Pass 3b: disambiguate `andi $d, $r, 0x00ff|0xffff` (`mips.md:1846-1856,
    // 2190-2248`, `final.c:1933, 2095`, `sched.c:2469-2501`) into subword
    // `(set (subreg:SI (reg:QI/HI r) 0) ...)` + `(zero_extend:SI (reg:QI/HI r))`
    // pairs with general RMW splits enabled when both narrowing and splits are
    // required for `kSched1` achievability.
    if (TryAttributeSubwordZeroExtendAndiPairs(block_state, /*allow_general_rmw_splits=*/true,
                                               &cfg->rpo_blocks[b])) {
      continue;
    }

    // Pass 4: symmetric inverse of Pass 2 (`flow.c:2506-2515`, `sched.c:2490`)
    // — when all preimage and split passes fail to make the block
    // `kSched1`-achievable, retract a minimal speculative self-set `REG_DEAD`
    // (or per-register multi-step RMW chain) if doing so restores both `kSched2`
    // and `kSched1` achievability.
    if (!TryRetractSpeculativeSelfSetRmwRegDeadNotes(base_region, b, bounds, unsplit_base_ctx,
                                                     cfg_ctx, facts_s2, mm, live_at_end_s2,
                                                     &cfg->rpo_blocks[b])) {
      RtlBasicBlock pre_fallback_blk;
      if (allow_unverified_rmw_chain_fallback && out_speculative_rollbacks != nullptr) {
        pre_fallback_blk = cfg->rpo_blocks[b];
      }
      bool used_unverified_fallback = false;
      (void)TryRetractSpeculativeRmwChainDeadNotes(block_state, allow_unverified_rmw_chain_fallback,
                                                   &cfg->rpo_blocks[b], &used_unverified_fallback);
      if (used_unverified_fallback) {
        any_needs_alias_retry = true;
        if (out_speculative_rollbacks != nullptr) {
          out_speculative_rollbacks->push_back(Stage0SpeculativeRmwRollback{
              .block_idx = b, .orig_block = std::move(pre_fallback_blk)});
        }
      }
    }
  }
  return any_needs_alias_retry;
}

}  // namespace

void AttributeSched2PureReaderRegDeadNotes(RtlControlFlowGraph* cfg,
                                           const CompilationProfile& profile) {
  (void)AttributeSched2PureReaderRegDeadNotesImpl(cfg, profile, false, nullptr);
}

namespace {

template <typename Fn>
void ForEachStmtInPattern(const RtlExpr& pat, Fn&& fn) {
  if (pat.op == RtlOp::kParallel) {
    for (const RtlExpr& ch : pat.children) {
      fn(ch);
    }
  } else {
    fn(pat);
  }
}

template <typename Fn>
void ForEachMemInExpr(const RtlExpr& node, Fn&& fn) {
  if (node.op == RtlOp::kMem) {
    fn(node);
    return;
  }
  for (const RtlExpr& ch : node.children) {
    ForEachMemInExpr(ch, fn);
  }
}

template <typename Fn>
void ForEachMemInExprMut(RtlExpr* node, Fn&& fn) {
  if (node->op == RtlOp::kMem) {
    fn(node);
    return;
  }
  for (RtlExpr& ch : node->children) {
    ForEachMemInExprMut(&ch, fn);
  }
}

bool ExtractBasePlusConst(const RtlExpr& addr, int* reg_out, int64_t* off_out) {
  if (addr.op == RtlOp::kReg) {
    *reg_out = addr.RegNo();
    *off_out = 0;
    return true;
  }
  if (addr.op == RtlOp::kPlus && addr.children.size() == 2 && addr.children[0].op == RtlOp::kReg &&
      addr.children[1].op == RtlOp::kConstInt) {
    *reg_out = addr.children[0].RegNo();
    *off_out = addr.children[1].int_val;
    return true;
  }
  return false;
}

// Extracts the base symbol name and whether an explicit non-zero offset is
// present from a static address expression (`varasm.c:588-604`, `mips.md`).
bool ExtractStaticSymbolFromAddr(const RtlExpr& addr, std::string* sym_out, bool* has_offset_out) {
  if (addr.op == RtlOp::kSymbolRef && !addr.str_val.empty()) {
    *sym_out = addr.str_val;
    *has_offset_out = false;
    return true;
  }
  if (addr.op == RtlOp::kConst && addr.children.size() == 1) {
    return ExtractStaticSymbolFromAddr(addr.children[0], sym_out, has_offset_out);
  }
  if (addr.op == RtlOp::kLoSum && addr.children.size() == 2) {
    return ExtractStaticSymbolFromAddr(addr.children[1], sym_out, has_offset_out);
  }
  if (addr.op == RtlOp::kPlus && addr.children.size() == 2) {
    for (int i = 0; i < 2; ++i) {
      const RtlExpr& a = addr.children[static_cast<size_t>(i)];
      const RtlExpr& b = addr.children[static_cast<size_t>(1 - i)];
      if (a.op == RtlOp::kSymbolRef && !a.str_val.empty() && b.op == RtlOp::kConstInt) {
        *sym_out = a.str_val;
        *has_offset_out = (b.int_val != 0);
        return true;
      }
    }
  }
  return false;
}

struct SymRegOrigin {
  std::string symbol;
  bool aggregate_access = false;
  bool operator<(const SymRegOrigin& o) const {
    if (symbol != o.symbol) return symbol < o.symbol;
    return aggregate_access < o.aggregate_access;
  }
  bool operator==(const SymRegOrigin& o) const {
    return symbol == o.symbol && aggregate_access == o.aggregate_access;
  }
};

using SymOriginMap = absl::btree_map<int, absl::btree_set<SymRegOrigin>>;

void ResolveStaticSymbolsFromAddr(const RtlExpr& addr, const SymOriginMap& origins,
                                  absl::btree_set<SymRegOrigin>* out) {
  std::string sym;
  bool has_off = false;
  if (ExtractStaticSymbolFromAddr(addr, &sym, &has_off)) {
    out->insert(SymRegOrigin{.symbol = std::move(sym), .aggregate_access = has_off});
    return;
  }
  int base = -1;
  int64_t off = 0;
  if (ExtractBasePlusConst(addr, &base, &off)) {
    if (const auto it = origins.find(base); it != origins.end()) {
      for (const SymRegOrigin& orig : it->second) {
        out->insert(SymRegOrigin{.symbol = orig.symbol,
                                 .aggregate_access = orig.aggregate_access || (off != 0)});
      }
    }
  }
}

bool ResolveUniqueStaticSymbolFromAddr(const RtlExpr& addr, const SymOriginMap& origins,
                                       std::string* sym_out, bool* agg_out) {
  absl::btree_set<SymRegOrigin> resolved;
  ResolveStaticSymbolsFromAddr(addr, origins, &resolved);
  if (resolved.empty()) return false;
  const std::string& first_sym = resolved.begin()->symbol;
  bool agg = false;
  for (const SymRegOrigin& o : resolved) {
    if (o.symbol != first_sym) return false;
    agg = agg || o.aggregate_access;
  }
  *sym_out = first_sym;
  *agg_out = agg;
  return true;
}

// Propagates static-symbol address provenance sets through a single
// instruction's `SET` destination (`varasm.c:588-604`).
void UpdateSymRegOriginsForInsn(const Insn& insn, const MachineModel& mm, SymOriginMap* origins) {
  if (insn.kind == Insn::Kind::kCall) {
    for (auto it = origins->begin(); it != origins->end();) {
      it = mm.CallUsed(it->first) ? origins->erase(it) : std::next(it);
    }
    return;
  }
  const RtlExpr& pat = insn.pn.pattern;
  if (pat.op == RtlOp::kSet && pat.children.size() == 2 && pat.SetDest().op == RtlOp::kReg) {
    const int dst = pat.SetDest().RegNo();
    const RtlExpr& src = pat.SetSrc();
    std::string sym;
    bool has_off = false;
    if (ExtractStaticSymbolFromAddr(src, &sym, &has_off) ||
        (src.op == RtlOp::kHigh && src.children.size() == 1 &&
         ExtractStaticSymbolFromAddr(src.children[0], &sym, &has_off))) {
      (*origins)[dst] = {SymRegOrigin{.symbol = std::move(sym), .aggregate_access = has_off}};
      return;
    }
    int base = -1;
    int64_t off = 0;
    if (ExtractBasePlusConst(src, &base, &off)) {
      if (const auto it = origins->find(base); it != origins->end() && !it->second.empty()) {
        absl::btree_set<SymRegOrigin> next;
        for (const SymRegOrigin& o : it->second) {
          next.insert(SymRegOrigin{.symbol = o.symbol,
                                   .aggregate_access = o.aggregate_access || (off != 0)});
        }
        (*origins)[dst] = std::move(next);
        return;
      }
    } else if (src.op == RtlOp::kPlus && src.children.size() == 2 &&
               src.children[0].op == RtlOp::kReg && src.children[1].op == RtlOp::kReg) {
      absl::btree_set<SymRegOrigin> next;
      for (int r : {src.children[0].RegNo(), src.children[1].RegNo()}) {
        if (const auto it = origins->find(r); it != origins->end()) {
          for (const SymRegOrigin& o : it->second) {
            next.insert(SymRegOrigin{.symbol = o.symbol, .aggregate_access = true});
          }
        }
      }
      if (!next.empty()) {
        (*origins)[dst] = std::move(next);
        return;
      }
    } else if (src.op == RtlOp::kMinus && src.children.size() == 2 &&
               src.children[0].op == RtlOp::kReg) {
      if (const auto it = origins->find(src.children[0].RegNo());
          it != origins->end() && !it->second.empty()) {
        absl::btree_set<SymRegOrigin> next;
        for (const SymRegOrigin& o : it->second) {
          next.insert(SymRegOrigin{.symbol = o.symbol, .aggregate_access = true});
        }
        (*origins)[dst] = std::move(next);
        return;
      }
    }
    origins->erase(dst);
    return;
  }
  absl::btree_set<int> fdefs, pdefs;
  CollectFullRegDefs(pat, &fdefs, &pdefs);
  for (int r : fdefs) origins->erase(r);
  for (int r : pdefs) origins->erase(r);
}

struct CfgReadOnlySymbolInfo {
  absl::btree_set<std::string> read_only_symbols;
  absl::btree_set<std::string> aggregate_symbols;
  std::vector<SymOriginMap> entry_sym_origins;
};

// Identifies non-volatile static symbols that are read without ever being
// written or having their address escaped across `view_cfg` (`varasm.c:601-604`),
// propagating static-symbol register provenance across CFG edges via RPO fixpoint.
CfgReadOnlySymbolInfo CollectCfgReadOnlyStaticSymbols(const RtlControlFlowGraph& view_cfg,
                                                      const MachineModel& mm) {
  const size_t nb = view_cfg.rpo_blocks.size();
  std::vector<ParsedSchedRegion> regions(nb);
  for (size_t b = 0; b < nb; ++b) {
    regions[b] = ParseBlockForSchedModel(view_cfg.rpo_blocks[b], b, Phase::kSched2);
  }
  std::vector<SymOriginMap> in_origins(nb);
  bool changed = true;
  while (changed) {
    changed = false;
    for (size_t b = 0; b < nb; ++b) {
      SymOriginMap cur = in_origins[b];
      if (regions[b].valid) {
        for (const Insn& insn : regions[b].sched_block) {
          UpdateSymRegOriginsForInsn(insn, mm, &cur);
        }
      }
      for (int succ : view_cfg.rpo_blocks[b].successors) {
        if (succ < 0 || static_cast<size_t>(succ) >= nb) continue;
        SymOriginMap& dst_map = in_origins[static_cast<size_t>(succ)];
        for (const auto& [reg, syms] : cur) {
          auto& dst_set = dst_map[reg];
          const size_t before = dst_set.size();
          dst_set.insert(syms.begin(), syms.end());
          if (dst_set.size() != before) changed = true;
        }
      }
    }
  }

  absl::btree_set<std::string> read_syms, written_or_escaped, aggregate_syms;
  for (size_t b = 0; b < nb; ++b) {
    if (!regions[b].valid) continue;
    SymOriginMap origins = in_origins[b];
    for (const Insn& insn : regions[b].sched_block) {
      if (insn.kind == Insn::Kind::kCall) {
        absl::btree_set<int> used_regs;
        for (const RtlExpr& fu : insn.pn.call_fusage) CollectRegReads(fu, &used_regs);
        for (int r : used_regs) {
          if (const auto it = origins.find(r); it != origins.end()) {
            for (const SymRegOrigin& o : it->second) written_or_escaped.insert(o.symbol);
          }
        }
        UpdateSymRegOriginsForInsn(insn, mm, &origins);
        continue;
      }
      auto handle_read_mem = [&](const RtlExpr& mem) {
        if (mem.children.empty()) return;
        absl::btree_set<SymRegOrigin> resolved;
        ResolveStaticSymbolsFromAddr(mem.children[0], origins, &resolved);
        for (const SymRegOrigin& o : resolved) {
          if (mem.flags.volatil) {
            written_or_escaped.insert(o.symbol);
          } else {
            read_syms.insert(o.symbol);
            if (o.aggregate_access) aggregate_syms.insert(o.symbol);
          }
        }
      };
      ForEachStmtInPattern(insn.pn.pattern, [&](const RtlExpr& stmt) {
        if (stmt.op == RtlOp::kUse && !stmt.children.empty() &&
            stmt.children[0].op == RtlOp::kReg) {
          if (const auto it = origins.find(stmt.children[0].RegNo()); it != origins.end()) {
            for (const SymRegOrigin& o : it->second) written_or_escaped.insert(o.symbol);
          }
          return;
        }
        if (stmt.op == RtlOp::kSet && stmt.children.size() == 2) {
          if (stmt.SetDest().op == RtlOp::kMem && !stmt.SetDest().children.empty()) {
            absl::btree_set<SymRegOrigin> dst_syms;
            ResolveStaticSymbolsFromAddr(stmt.SetDest().children[0], origins, &dst_syms);
            for (const SymRegOrigin& o : dst_syms) written_or_escaped.insert(o.symbol);
            if (stmt.SetSrc().op == RtlOp::kReg) {
              if (const auto it = origins.find(stmt.SetSrc().RegNo()); it != origins.end()) {
                for (const SymRegOrigin& o : it->second) written_or_escaped.insert(o.symbol);
              }
            }
            std::string sym;
            bool agg = false;
            if (ExtractStaticSymbolFromAddr(stmt.SetSrc(), &sym, &agg)) {
              written_or_escaped.insert(sym);
            }
          }
          ForEachMemInExpr(stmt.SetSrc(), handle_read_mem);
        } else {
          ForEachMemInExpr(stmt, handle_read_mem);
        }
      });
      UpdateSymRegOriginsForInsn(insn, mm, &origins);
    }
  }
  CfgReadOnlySymbolInfo info;
  for (const std::string& s : read_syms) {
    if (!written_or_escaped.contains(s)) info.read_only_symbols.insert(s);
  }
  info.aggregate_symbols = std::move(aggregate_syms);
  info.entry_sym_origins = std::move(in_origins);
  return info;
}

struct MemAliasFlagEdit {
  int sched_idx = -1;
  bool is_write = false;
  bool set_in_struct = false;
  bool set_unchanging = false;
};

struct MemAliasGroup {
  enum class Kind {
    kReadOnlySymbol,
    kReadOnlyPtr,
    kAggregatePtrOffset,
    kLocalStackArray,
  };
  Kind kind = Kind::kReadOnlySymbol;
  std::vector<MemAliasFlagEdit> edits;
};

bool MarkVolatileMemsOnBasesInExpr(RtlExpr* expr, const absl::btree_set<int>& bases) {
  bool changed = false;
  if (expr->op == RtlOp::kMem && !expr->children.empty() && !expr->flags.volatil) {
    int base = -1;
    int64_t off = 0;
    if (ExtractBasePlusConst(expr->children[0], &base, &off) && bases.contains(base)) {
      expr->flags.volatil = true;
      expr->flags.unchanging = false;
      changed = true;
    }
  }
  for (RtlExpr& child : expr->children) {
    changed = MarkVolatileMemsOnBasesInExpr(&child, bases) || changed;
  }
  return changed;
}

bool StripRegEquivOnVolatileBases(std::vector<RtlRegNote>* reg_notes,
                                  const absl::btree_set<int>& bases) {
  const size_t before = reg_notes->size();
  reg_notes->erase(
      std::remove_if(reg_notes->begin(), reg_notes->end(),
                     [&](const RtlRegNote& note) {
                       if (note.kind != RtlMachineMode::kRegEquiv || note.datum.op != RtlOp::kMem ||
                           note.datum.children.empty()) {
                         return false;
                       }
                       int base = -1;
                       int64_t off = 0;
                       return ExtractBasePlusConst(note.datum.children[0], &base, &off) &&
                              bases.contains(base);
                     }),
      reg_notes->end());
  return reg_notes->size() != before;
}

bool StripSequenceSubInsnVolatileEquivNotes(RtlExpr* expr, const absl::btree_set<int>& bases) {
  if (expr->op != RtlOp::kSequence) return false;
  bool changed = false;
  for (RtlExpr& sub : expr->children) {
    auto spn = RtlPatternAndNotes::FromSequenceSubInsn(sub);
    if (spn.ok() && StripRegEquivOnVolatileBases(&spn->reg_notes, bases)) {
      sub = RtlExpr::MakeInsnWrapper(sub.op, sub.flags, *spn);
      changed = true;
    }
  }
  return changed;
}

void PropagateVolatileMemBasesAcrossCfg(RtlControlFlowGraph* cfg,
                                        const absl::btree_set<int>& volatile_bases) {
  if (cfg == nullptr || volatile_bases.empty()) return;
  for (RtlBasicBlock& blk : cfg->rpo_blocks) {
    bool blk_changed = false;
    for (std::string& raw : blk.instructions) {
      auto p = ParsePatternAndNotes(raw);
      if (!p.ok()) continue;
      bool insn_changed = MarkVolatileMemsOnBasesInExpr(&p->pattern, volatile_bases);
      insn_changed = StripRegEquivOnVolatileBases(&p->reg_notes, volatile_bases) || insn_changed;
      insn_changed =
          StripSequenceSubInsnVolatileEquivNotes(&p->pattern, volatile_bases) || insn_changed;
      if (insn_changed) {
        raw = p->ToGccPrintRtlString();
        blk_changed = true;
      }
    }
    if (blk_changed) SyncBlockPreservingCallFusage(&blk);
  }
  if (cfg->sideband.epilogue_delay_pattern.has_value() &&
      !cfg->sideband.epilogue_delay_pattern->empty()) {
    auto ep = ParsePatternAndNotes(*cfg->sideband.epilogue_delay_pattern);
    if (ep.ok()) {
      bool ep_changed = MarkVolatileMemsOnBasesInExpr(&ep->pattern, volatile_bases);
      ep_changed = StripRegEquivOnVolatileBases(&ep->reg_notes, volatile_bases) || ep_changed;
      if (ep_changed) {
        cfg->sideband.epilogue_delay_pattern = ep->ToGccPrintRtlString();
      }
    }
  }
}

// Collects candidate erased non-volatile `MEM_UNCHANGING_P` (`/u`) and
// `MEM_IN_STRUCT_P` (`/s`) semantic groups in `sched_block`
// (`varasm.c:601-604`, `expr.c:4534, 4571-4586, 4889`, `sched.c:817-882`).
std::vector<MemAliasGroup> CollectErasedMemAliasGroupsForBlock(
    absl::Span<const Insn> sched_block, const PostReloadBodyBounds& bounds,
    const absl::btree_set<int>& excluded_prologue_body_indices,
    const PostReloadStackLayout& stack_layout, const CfgReadOnlySymbolInfo& ro_syms,
    const SymOriginMap& entry_sym_origins, const MachineModel& mm) {
  const int n = static_cast<int>(sched_block.size());
  const bool fp_needed = stack_layout.valid && stack_layout.frame_pointer_needed;
  auto is_general_ptr_reg = [&](int r) {
    return (r >= 2 && r <= 25) || (r == kMipsFramePointerRegno && !fp_needed);
  };

  absl::btree_map<std::string, std::vector<MemAliasFlagEdit>> sym_edits;
  absl::btree_map<int, int> reg_ver;
  // Tracks transitive `(reg, version)` pointer origins so writing through a
  // derived address (`a2 = a1 + (idx << 2)`) marks `a1` as written and reading
  // through a pointer derived from a written base (`q = out + idx`) suppresses
  // `/u` on `q`.
  absl::btree_map<int, absl::btree_set<std::pair<int, int>>> ptr_bases;
  absl::btree_map<std::pair<int, int>, std::vector<MemAliasFlagEdit>> ptr_ro_reads;
  absl::btree_map<std::pair<int, int>, absl::btree_set<std::pair<int, int>>> ptr_key_origins;
  absl::btree_set<std::pair<int, int>> ptr_written_vers;
  absl::btree_map<std::pair<int, int>, std::vector<MemAliasFlagEdit>> ptr_agg_edits;

  struct StackAccessInfo {
    int sched_idx = -1;
    bool is_write = false;
    bool already_in_struct = false;
  };
  absl::btree_map<std::pair<RtlMachineMode, int64_t>, std::vector<StackAccessInfo>> stack_accesses;
  SymOriginMap origins = entry_sym_origins;

  auto get_ptr_bases = [&](int r) -> absl::btree_set<std::pair<int, int>> {
    if (const auto it = ptr_bases.find(r); it != ptr_bases.end()) return it->second;
    if (is_general_ptr_reg(r)) return {{r, reg_ver[r]}};
    return {};
  };

  auto record_mem = [&](int si, const RtlExpr& mem, bool is_write) {
    if (mem.op != RtlOp::kMem || mem.children.empty() || mem.flags.volatil) return;
    const RtlExpr& addr = mem.children[0];
    std::string sym;
    bool sym_agg = false;
    if (!is_write && ResolveUniqueStaticSymbolFromAddr(addr, origins, &sym, &sym_agg) &&
        ro_syms.read_only_symbols.contains(sym)) {
      const bool want_s =
          (sym_agg || ro_syms.aggregate_symbols.contains(sym)) && mem.mode != RtlMachineMode::kQi;
      if (!mem.flags.unchanging || (want_s && !mem.flags.in_struct)) {
        sym_edits[sym].push_back({si, false, want_s, true});
      }
      return;
    }

    int base = -1;
    int64_t off = 0;
    if (!ExtractBasePlusConst(addr, &base, &off)) return;

    const bool is_frame_base =
        (base == kMipsStackPointerRegno) || (fp_needed && base == kMipsFramePointerRegno);
    if (is_frame_base && stack_layout.valid && mem.mode != RtlMachineMode::kQi) {
      const bool in_local_area = off >= stack_layout.starting_frame_offset &&
                                 (stack_layout.frame_size <= 0 || off < stack_layout.frame_size) &&
                                 (stack_layout.callee_saved_area_offset < 0 ||
                                  off < stack_layout.callee_saved_area_offset) &&
                                 !stack_layout.caller_save_slot_offsets.contains(off);
      const bool is_body = si >= bounds.prologue_end && si < bounds.epilogue_begin &&
                           !excluded_prologue_body_indices.contains(si - bounds.prologue_end);
      if (in_local_area && is_body) {
        stack_accesses[{mem.mode, off}].push_back({si, is_write, mem.flags.in_struct});
      }
      return;
    }

    if (!is_general_ptr_reg(base) || origins.contains(base)) return;
    const std::pair<int, int> key{base, reg_ver[base]};
    if (is_write) {
      ptr_written_vers.insert(key);
      for (const auto& origin_key : get_ptr_bases(base)) ptr_written_vers.insert(origin_key);
    } else {
      const bool want_s = (off != 0 && mem.mode != RtlMachineMode::kQi);
      if (!mem.flags.unchanging || (want_s && !mem.flags.in_struct)) {
        ptr_ro_reads[key].push_back({si, false, want_s, true});
        const auto base_origins = get_ptr_bases(base);
        ptr_key_origins[key].insert(base_origins.begin(), base_origins.end());
      }
    }
    if (off != 0 && mem.mode != RtlMachineMode::kQi && !mem.flags.in_struct) {
      ptr_agg_edits[key].push_back({si, is_write, true, false});
    }
  };

  for (int si = 0; si < n; ++si) {
    const Insn& insn = sched_block[static_cast<size_t>(si)];
    ForEachStmtInPattern(insn.pn.pattern, [&](const RtlExpr& stmt) {
      if (stmt.op == RtlOp::kSet && stmt.children.size() == 2) {
        if (stmt.SetDest().op == RtlOp::kMem) record_mem(si, stmt.SetDest(), /*is_write=*/true);
        ForEachMemInExpr(stmt.SetSrc(), [&](const RtlExpr& m) { record_mem(si, m, false); });
      } else {
        ForEachMemInExpr(stmt, [&](const RtlExpr& m) { record_mem(si, m, false); });
      }
    });
    // Propagate pointer-base provenance and advance register versions.
    if (insn.kind == Insn::Kind::kCall) {
      for (int r = 2; r <= 25; ++r) {
        if (mm.CallUsed(r)) {
          ++reg_ver[r];
          ptr_bases.erase(r);
        }
      }
    } else {
      absl::btree_set<std::pair<int, int>> derived;
      int single_dst = -1;
      const RtlExpr& pat = insn.pn.pattern;
      if (pat.op == RtlOp::kSet && pat.children.size() == 2 && pat.SetDest().op == RtlOp::kReg) {
        single_dst = pat.SetDest().RegNo();
        const RtlExpr& src = pat.SetSrc();
        int b = -1;
        int64_t o = 0;
        if (ExtractBasePlusConst(src, &b, &o)) {
          derived = get_ptr_bases(b);
        } else if (src.op == RtlOp::kPlus && src.children.size() == 2 &&
                   src.children[0].op == RtlOp::kReg && src.children[1].op == RtlOp::kReg) {
          derived = get_ptr_bases(src.children[0].RegNo());
          for (const auto& k : get_ptr_bases(src.children[1].RegNo())) derived.insert(k);
        } else if (src.op == RtlOp::kMinus && src.children.size() == 2 &&
                   src.children[0].op == RtlOp::kReg) {
          derived = get_ptr_bases(src.children[0].RegNo());
        }
      }
      absl::btree_set<int> fdefs, pdefs;
      CollectFullRegDefs(pat, &fdefs, &pdefs);
      for (int r : fdefs) {
        ++reg_ver[r];
        ptr_bases.erase(r);
      }
      for (int r : pdefs) {
        ++reg_ver[r];
        ptr_bases.erase(r);
      }
      if (single_dst >= 0 && !derived.empty() && is_general_ptr_reg(single_dst)) {
        derived.insert({single_dst, reg_ver[single_dst]});
        ptr_bases[single_dst] = std::move(derived);
      }
    }
    UpdateSymRegOriginsForInsn(insn, mm, &origins);
  }

  std::vector<MemAliasGroup> groups;
  for (auto& [sym, edits] : sym_edits) {
    if (!edits.empty()) {
      groups.push_back({.kind = MemAliasGroup::Kind::kReadOnlySymbol, .edits = std::move(edits)});
    }
  }
  for (auto& [key, edits] : ptr_ro_reads) {
    bool tainted = ptr_written_vers.contains(key);
    if (!tainted) {
      if (const auto it = ptr_key_origins.find(key); it != ptr_key_origins.end()) {
        for (const auto& orig : it->second) {
          if (ptr_written_vers.contains(orig)) {
            tainted = true;
            break;
          }
        }
      }
    }
    if (!tainted && !edits.empty()) {
      groups.push_back({.kind = MemAliasGroup::Kind::kReadOnlyPtr, .edits = std::move(edits)});
    }
  }
  for (auto& [key, edits] : ptr_agg_edits) {
    if (!edits.empty()) {
      groups.push_back(
          {.kind = MemAliasGroup::Kind::kAggregatePtrOffset, .edits = std::move(edits)});
    }
  }
  // Contiguous local stack-array runs per element mode (`expr.c:4534, 4889`).
  absl::btree_map<RtlMachineMode, std::vector<int64_t>> offsets_by_mode;
  for (const auto& [mo, _] : stack_accesses) offsets_by_mode[mo.first].push_back(mo.second);
  for (const auto& [mode, offs] : offsets_by_mode) {
    const int64_t sz = ModeByteSize(mode);
    if (sz <= 0 || offs.size() < 2) continue;
    for (size_t i = 0; i < offs.size();) {
      size_t j = i + 1;
      while (j < offs.size() && offs[j] == offs[j - 1] + sz) ++j;
      if (j - i >= 2) {
        bool has_write = false, has_read = false;
        std::vector<MemAliasFlagEdit> edits;
        for (size_t k = i; k < j; ++k) {
          for (const StackAccessInfo& acc : stack_accesses[{mode, offs[k]}]) {
            has_write = has_write || acc.is_write;
            has_read = has_read || !acc.is_write;
            if (!acc.already_in_struct) edits.push_back({acc.sched_idx, acc.is_write, true, false});
          }
        }
        if (has_write && has_read && !edits.empty()) {
          groups.push_back(
              {.kind = MemAliasGroup::Kind::kLocalStackArray, .edits = std::move(edits)});
        }
      }
      i = j;
    }
  }
  return groups;
}

void ApplyMemAliasEditToBlock(const MemAliasFlagEdit& edit,
                              const PostReloadStackLayout& stack_layout, std::vector<Insn>* block,
                              absl::btree_set<int>* touched_out) {
  Insn* insn = &(*block)[static_cast<size_t>(edit.sched_idx)];
  auto mark_mem = [&](RtlExpr* mem) {
    if (mem->op != RtlOp::kMem || mem->flags.volatil) return;
    if (edit.set_in_struct) mem->flags.in_struct = true;
    if (edit.set_unchanging) mem->flags.unchanging = true;
  };
  auto handle_stmt = [&](RtlExpr* stmt) {
    if (stmt->op == RtlOp::kSet && stmt->children.size() == 2) {
      if (edit.is_write) {
        if (stmt->children[0].op == RtlOp::kMem) mark_mem(&stmt->children[0]);
      } else {
        ForEachMemInExprMut(&stmt->children[1], mark_mem);
      }
    } else if (!edit.is_write) {
      ForEachMemInExprMut(stmt, mark_mem);
    }
  };
  if (insn->pn.pattern.op == RtlOp::kParallel) {
    for (RtlExpr& ch : insn->pn.pattern.children) handle_stmt(&ch);
  } else {
    handle_stmt(&insn->pn.pattern);
  }
  if (touched_out != nullptr) touched_out->insert(edit.sched_idx);

  // Keep matching `REG_EQUIV (mem ...)` notes consistent with `SET_SRC`
  // (`local-alloc.c:1049-1055`, Rule B) or a subsequent store `SET_DEST`
  // (`local-alloc.c:990-1000`, Rule A, where `reload1.c:3375-3385`
  // `eliminate_regs_in_insn` leaves `$fp` in `REG_NOTES`).
  if (insn->pn.pattern.op != RtlOp::kSet || insn->pn.pattern.children.size() != 2) return;
  const RtlExpr& ref_mem = edit.is_write ? insn->pn.pattern.SetDest() : insn->pn.pattern.SetSrc();
  if (ref_mem.op != RtlOp::kMem || ref_mem.children.empty()) return;
  const int lo = edit.is_write ? 0 : edit.sched_idx;
  const int hi = edit.is_write ? edit.sched_idx : edit.sched_idx + 1;
  for (int k = lo; k < hi; ++k) {
    bool synced = false;
    for (RtlRegNote& note : (*block)[static_cast<size_t>(k)].pn.reg_notes) {
      if (note.kind == RtlMachineMode::kRegEquiv &&
          SameMemSlotIgnoringRegNames(note.datum, ref_mem, stack_layout) &&
          (note.datum.flags.in_struct != ref_mem.flags.in_struct ||
           note.datum.flags.unchanging != ref_mem.flags.unchanging)) {
        note.datum.flags.in_struct = ref_mem.flags.in_struct;
        note.datum.flags.unchanging = ref_mem.flags.unchanging;
        synced = true;
      }
    }
    if (synced && touched_out != nullptr) touched_out->insert(k);
  }
}

void SyncRegEquivMemFlagsFromUpdated(const std::vector<RtlRegNote>& upd_notes,
                                     std::vector<RtlRegNote>* target_notes) {
  for (RtlRegNote& tn : *target_notes) {
    if (tn.kind != RtlMachineMode::kRegEquiv || tn.datum.op != RtlOp::kMem ||
        tn.datum.children.empty()) {
      continue;
    }
    for (const RtlRegNote& un : upd_notes) {
      if (un.kind == RtlMachineMode::kRegEquiv && un.datum.op == RtlOp::kMem &&
          !un.datum.children.empty() && un.datum.mode == tn.datum.mode &&
          SameAddrIgnoringRegNames(un.datum.children[0], tn.datum.children[0])) {
        tn.datum.flags.in_struct = un.datum.flags.in_struct;
        tn.datum.flags.unchanging = un.datum.flags.unchanging;
        break;
      }
    }
  }
}

void CommitAttributedMemAliasFlagsToBlock(const ParsedSchedRegion& base_region,
                                          const std::vector<Insn>& updated_base,
                                          const absl::btree_set<int>& touched_sched_idxs,
                                          RtlBasicBlock* orig_blk) {
  for (int si : touched_sched_idxs) {
    const size_t orig_idx = base_region.sched_orig_indices[static_cast<size_t>(si)];
    const RtlPatternAndNotes& upd = updated_base[static_cast<size_t>(si)].pn;
    if (auto parsed = ParsePatternAndNotes(orig_blk->instructions[orig_idx]);
        parsed.ok() && parsed->pattern.op != RtlOp::kSequence) {
      parsed->pattern = upd.pattern;
      SyncRegEquivMemFlagsFromUpdated(upd.reg_notes, &parsed->reg_notes);
      orig_blk->instructions[orig_idx] = parsed->ToGccPrintRtlString();
    }
  }
  SyncBlockPreservingCallFusage(orig_blk);
}

bool AttributeSched2ErasedMemAliasFlagsImpl(RtlControlFlowGraph* cfg,
                                            const CompilationProfile& profile,
                                            absl::btree_set<size_t>* solved_blocks_out = nullptr) {
  if (cfg == nullptr || cfg->rpo_blocks.empty()) return false;
  std::vector<std::string> effective_flags;
  effective_flags.reserve(profile.c_flags.size() + 1);
  effective_flags.push_back(absl::StrCat("-O", profile.optimize_level));
  effective_flags.insert(effective_flags.end(), profile.c_flags.begin(), profile.c_flags.end());
  const ParsedCompilerFlags flags = ParsedCompilerFlags::Parse(effective_flags);
  if (flags.opt_level <= 0 || !flags.RunsSched1() || !flags.RunsSched2()) return false;
  const MachineModel mm = MachineModel::FromProfile(profile);

  RtlControlFlowGraph live_cfg = *cfg;
  ReconstructRtlLiveness(
      &live_cfg, profile,
      {.reload_completed = true, .update_reg_notes = false, .preserve_phantom_pseudos = false});
  const RegFacts facts_s2 = RegFacts::FromCfg(*cfg, profile, Phase::kSched2);
  const std::vector<int> restored_b0_args = PredictStage0RestoredB0ArgDefs(*cfg, profile);
  const CfgSched1Context cfg_ctx = ComputeCfgSched1Context(*cfg, live_cfg, mm, restored_b0_args);
  const CfgReadOnlySymbolInfo ro_syms = CollectCfgReadOnlyStaticSymbols(*cfg, mm);
  bool any_changed = false;

  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    const RtlBasicBlock& vblk = cfg->rpo_blocks[b];
    if (BlockHasSequenceInsn(vblk)) continue;
    const ParsedSchedRegion base_region = ParseBlockForSchedModel(vblk, b, Phase::kSched2);
    if (!base_region.valid || base_region.has_mid_block_loop_barrier ||
        base_region.sched_block.size() <= 2) {
      continue;
    }
    absl::btree_set<int> live_at_end_s2;
    for (int succ : vblk.successors) {
      if (const auto it = live_cfg.sideband.basic_block_live_at_start.find(succ);
          it != live_cfg.sideband.basic_block_live_at_start.end()) {
        live_at_end_s2.insert(it->second.begin(), it->second.end());
      }
    }
    const PostReloadBodyBounds bounds = FindPostReloadBodyBounds(base_region.sched_block, b);
    const int body_len = bounds.epilogue_begin - bounds.prologue_end;
    if (body_len <= 1) continue;
    Sched1ProjectionContext proj_ctx = BuildSched1ProjectionContextForBlock(b, cfg_ctx);
    proj_ctx.excluded_prologue_body_indices =
        FindInterleavedPrologueSaveBodyIndices(base_region.sched_block, bounds, b, mm);

    const SymOriginMap empty_origins;
    const SymOriginMap& block_origins =
        (b < ro_syms.entry_sym_origins.size()) ? ro_syms.entry_sym_origins[b] : empty_origins;
    const std::vector<MemAliasGroup> raw_groups = CollectErasedMemAliasGroupsForBlock(
        base_region.sched_block, bounds, proj_ctx.excluded_prologue_body_indices,
        cfg_ctx.stack_layout, ro_syms, block_origins, mm);
    if (raw_groups.empty()) continue;

    auto compute_dep_sig = [&](const std::vector<Insn>& cand_block) -> std::vector<int> {
      std::vector<int> sig;
      const DepGraph s2 = Analyze(cand_block, facts_s2, mm, Phase::kSched2);
      for (const auto& links : s2.log_links) {
        for (const Link& l : links) {
          sig.push_back(l.target);
          sig.push_back(static_cast<int>(l.kind));
        }
        sig.push_back(-1);
      }
      std::vector<Insn> cand_body;
      cand_body.reserve(static_cast<size_t>(body_len));
      for (int i = bounds.prologue_end; i < bounds.epilogue_begin; ++i) {
        Insn insn = cand_block[static_cast<size_t>(i)];
        insn.luid = i - bounds.prologue_end;
        cand_body.push_back(std::move(insn));
      }
      const Sched1ProjectionView cand_view =
          ProjectPostReloadBlockToSched1View(cand_body, mm, live_at_end_s2, proj_ctx);
      const DepGraph s1 = Analyze(cand_view.core_insns, cand_view.facts_s1, mm, Phase::kSched1);
      sig.push_back(-2);
      for (const auto& links : s1.log_links) {
        for (const Link& l : links) {
          sig.push_back(l.target);
          sig.push_back(static_cast<int>(l.kind));
        }
        sig.push_back(-1);
      }
      sig.push_back(-3);
      for (size_t i = 0; i < cand_block.size(); ++i) {
        for (const RtlRegNote& note : cand_block[i].pn.reg_notes) {
          if (note.kind == RtlMachineMode::kRegEquiv && note.datum.op == RtlOp::kMem) {
            sig.push_back(static_cast<int>(i));
            sig.push_back((note.datum.flags.in_struct ? 1 : 0) |
                          (note.datum.flags.unchanging ? 2 : 0));
          }
        }
      }
      return sig;
    };

    auto apply_group_subset = [&](const std::vector<MemAliasGroup>& src_groups,
                                  const std::vector<bool>& active,
                                  absl::btree_set<int>* touched_out) -> std::vector<Insn> {
      std::vector<Insn> cand = base_region.sched_block;
      for (size_t g = 0; g < src_groups.size(); ++g) {
        if (!active[g]) continue;
        for (const MemAliasFlagEdit& edit : src_groups[g].edits) {
          ApplyMemAliasEditToBlock(edit, cfg_ctx.stack_layout, &cand, touched_out);
        }
      }
      return cand;
    };

    // Prune groups whose `/s`/`/u` flags do not change any `kSched2`/`kSched1`
    // dependence edge or `REG_EQUIV` note flag.
    const std::vector<int> base_sig = compute_dep_sig(base_region.sched_block);
    const std::vector<int> all_raw_sig =
        compute_dep_sig(apply_group_subset(raw_groups, std::vector<bool>(raw_groups.size(), true),
                                           /*touched_out=*/nullptr));
    std::vector<MemAliasGroup> groups;
    for (size_t g = 0; g < raw_groups.size(); ++g) {
      std::vector<bool> single(raw_groups.size(), false);
      single[g] = true;
      bool active = (compute_dep_sig(apply_group_subset(raw_groups, single, nullptr)) != base_sig);
      if (!active && raw_groups.size() > 1) {
        std::vector<bool> drop(raw_groups.size(), true);
        drop[g] = false;
        active = (compute_dep_sig(apply_group_subset(raw_groups, drop, nullptr)) != all_raw_sig);
      }
      if (active) groups.push_back(raw_groups[g]);
    }
    if (groups.empty()) continue;

    // Mirrors `reload1.c:6389-6400, 6490` + `sched.c:817-840`: only require
    // preimages to reunite displaced `$sp` output-reload spill stores when at
    // least one candidate alias-flag group actually removes a `kSched2`
    // dependence edge blocking such a spill store from its owning core insn.
    bool require_united_output_spill_stores = false;
    if (!cfg_ctx.stack_layout.frame_pointer_needed) {
      std::vector<Insn> base_body;
      base_body.reserve(static_cast<size_t>(body_len));
      for (int i = bounds.prologue_end; i < bounds.epilogue_begin; ++i) {
        Insn insn = base_region.sched_block[static_cast<size_t>(i)];
        insn.luid = i - bounds.prologue_end;
        base_body.push_back(std::move(insn));
      }
      const Sched1ProjectionView base_view =
          ProjectPostReloadBlockToSched1View(base_body, mm, live_at_end_s2, proj_ctx);
      std::vector<bool> is_core(static_cast<size_t>(body_len), false);
      for (int orig : base_view.core_to_orig_index) {
        if (orig >= 0 && orig < body_len) is_core[static_cast<size_t>(orig)] = true;
      }
      std::vector<int> displaced_spill_sched_idxs;
      for (const auto& [s_body, owner_ci] : base_view.output_reload_after_core) {
        if (s_body < 0 || s_body >= body_len || owner_ci < 0 ||
            owner_ci >= static_cast<int>(base_view.core_to_orig_index.size())) {
          continue;
        }
        const RtlExpr& spat = base_body[static_cast<size_t>(s_body)].pn.pattern;
        if (!spat.IsSet() || spat.SetDest().op != RtlOp::kMem) continue;
        const int owner_body = base_view.core_to_orig_index[static_cast<size_t>(owner_ci)];
        for (int k = owner_body + 1; k < s_body; ++k) {
          if (is_core[static_cast<size_t>(k)]) {
            displaced_spill_sched_idxs.push_back(bounds.prologue_end + s_body);
            break;
          }
        }
      }
      if (!displaced_spill_sched_idxs.empty()) {
        const DepGraph base_s2 = Analyze(base_region.sched_block, facts_s2, mm, Phase::kSched2);
        const std::vector<Insn> all_cand =
            apply_group_subset(groups, std::vector<bool>(groups.size(), true), nullptr);
        const DepGraph all_s2 = Analyze(all_cand, facts_s2, mm, Phase::kSched2);
        bool reduces_spill_deps = false;
        for (int si : displaced_spill_sched_idxs) {
          if (si >= 0 && static_cast<size_t>(si) < base_s2.log_links.size() &&
              static_cast<size_t>(si) < all_s2.log_links.size() &&
              all_s2.log_links[static_cast<size_t>(si)].size() <
                  base_s2.log_links[static_cast<size_t>(si)].size()) {
            reduces_spill_deps = true;
            break;
          }
        }
        if (reduces_spill_deps &&
            IsSched2AchievableWithCanonicalPrologue(all_cand, b, facts_s2, mm, live_at_end_s2,
                                                    /*require_canonical_save_order=*/false)) {
          std::vector<Insn> all_body;
          all_body.reserve(static_cast<size_t>(body_len));
          for (int i = bounds.prologue_end; i < bounds.epilogue_begin; ++i) {
            Insn insn = all_cand[static_cast<size_t>(i)];
            insn.luid = i - bounds.prologue_end;
            all_body.push_back(std::move(insn));
          }
          const Sched1ProjectionView all_view =
              ProjectPostReloadBlockToSched1View(all_body, mm, live_at_end_s2, proj_ctx);
          require_united_output_spill_stores = HasSched1AchievablePreimageForSched2Block(
              all_cand, b, bounds, all_view, proj_ctx, cfg_ctx, facts_s2, mm, live_at_end_s2,
              /*allow_pure_reader_reg_dead_transfer=*/true, /*allow_tie_flips=*/false,
              /*require_united_output_spill_stores=*/true);
        }
      }
    }

    absl::btree_map<std::vector<int>, bool> verify_cache_fast;
    absl::btree_map<std::vector<int>, bool> verify_cache_tie;
    auto verify_candidate = [&](const std::vector<Insn>& cand_block, bool allow_tie_flips) -> bool {
      const std::vector<int> sig = compute_dep_sig(cand_block);
      auto& cache = allow_tie_flips ? verify_cache_tie : verify_cache_fast;
      if (const auto it = cache.find(sig); it != cache.end()) return it->second;
      if (allow_tie_flips) {
        if (const auto it = verify_cache_fast.find(sig);
            it != verify_cache_fast.end() && it->second) {
          return cache[sig] = true;
        }
      }
      if (!IsSched2AchievableWithCanonicalPrologue(cand_block, b, facts_s2, mm, live_at_end_s2,
                                                   /*require_canonical_save_order=*/false)) {
        verify_cache_fast[sig] = false;
        verify_cache_tie[sig] = false;
        return false;
      }
      std::vector<Insn> cand_body;
      cand_body.reserve(static_cast<size_t>(body_len));
      for (int i = bounds.prologue_end; i < bounds.epilogue_begin; ++i) {
        Insn insn = cand_block[static_cast<size_t>(i)];
        insn.luid = i - bounds.prologue_end;
        cand_body.push_back(std::move(insn));
      }
      const Sched1ProjectionView cand_view =
          ProjectPostReloadBlockToSched1View(cand_body, mm, live_at_end_s2, proj_ctx);
      const bool ok = HasSched1AchievablePreimageForSched2Block(
          cand_block, b, bounds, cand_view, proj_ctx, cfg_ctx, facts_s2, mm, live_at_end_s2,
          /*allow_pure_reader_reg_dead_transfer=*/true, allow_tie_flips,
          require_united_output_spill_stores);
      cache[sig] = ok;
      if (ok && !allow_tie_flips) verify_cache_tie[sig] = true;
      return ok;
    };

    const bool base_s2_ok = IsSched2AchievableWithCanonicalPrologue(
        base_region.sched_block, b, facts_s2, mm, live_at_end_s2,
        /*require_canonical_save_order=*/false);
    if (base_s2_ok && verify_candidate(base_region.sched_block, /*allow_tie_flips=*/false)) {
      continue;
    }
    // Blocks exceeding `sched.c:1740` (`pending_lists_length > 32`) can exceed
    // 48 body insns while still needing tie-flips (`sched.c:2428`) to verify
    // erased `/s`/`/u` alias flags once fast verification on the base block fails.
    const bool allow_tie_tier = !base_s2_ok || body_len <= 128;
    if (base_s2_ok && allow_tie_tier &&
        verify_candidate(base_region.sched_block, /*allow_tie_flips=*/true)) {
      continue;
    }

    auto build_with_mask = [&](const std::vector<bool>& active,
                               absl::btree_set<int>* touched_out) -> std::vector<Insn> {
      return apply_group_subset(groups, active, touched_out);
    };

    std::vector<bool> all_groups(groups.size(), true);
    std::vector<bool> chosen_mask;
    bool chosen_tie_flips = false;
    const std::vector<bool> tie_tiers =
        allow_tie_tier ? std::vector<bool>{false, true} : std::vector<bool>{false};
    auto try_masks = [&](const std::vector<std::vector<bool>>& masks) {
      for (bool tier : tie_tiers) {
        for (const std::vector<bool>& mask : masks) {
          if (verify_candidate(build_with_mask(mask, /*touched_out=*/nullptr), tier)) {
            chosen_mask = mask;
            chosen_tie_flips = tier;
            return;
          }
        }
      }
    };
    std::vector<std::vector<bool>> nv_masks;
    nv_masks.push_back(all_groups);
    std::vector<bool> no_ptr_ro = all_groups, s_only(groups.size(), false),
                      u_only(groups.size(), false);
    for (size_t g = 0; g < groups.size(); ++g) {
      const bool is_s = groups[g].kind == MemAliasGroup::Kind::kAggregatePtrOffset ||
                        groups[g].kind == MemAliasGroup::Kind::kLocalStackArray;
      s_only[g] = is_s;
      u_only[g] = !is_s;
      if (groups[g].kind == MemAliasGroup::Kind::kReadOnlyPtr) no_ptr_ro[g] = false;
    }
    nv_masks.push_back(no_ptr_ro);
    nv_masks.push_back(std::move(s_only));
    nv_masks.push_back(std::move(u_only));
    for (size_t g = 0; g < groups.size(); ++g) {
      if (groups[g].kind == MemAliasGroup::Kind::kReadOnlyPtr) {
        std::vector<bool> drop_one = all_groups, add_one = no_ptr_ro;
        drop_one[g] = false;
        add_one[g] = true;
        nv_masks.push_back(std::move(drop_one));
        nv_masks.push_back(std::move(add_one));
      }
    }
    for (size_t g = 0; g < groups.size(); ++g) {
      std::vector<bool> single(groups.size(), false);
      single[g] = true;
      nv_masks.push_back(std::move(single));
    }
    try_masks(nv_masks);
    if (chosen_mask.empty()) continue;

    // Greedily minimize to the minimal subset of semantic alias groups needed.
    for (size_t g = 0; g < groups.size(); ++g) {
      if (!chosen_mask[g]) continue;
      chosen_mask[g] = false;
      const bool still_ok =
          verify_candidate(build_with_mask(chosen_mask, /*touched_out=*/nullptr), chosen_tie_flips);
      if (!still_ok) chosen_mask[g] = true;
    }
    absl::btree_set<int> touched_sched_idxs;
    const std::vector<Insn> final_block = build_with_mask(chosen_mask, &touched_sched_idxs);
    if (!touched_sched_idxs.empty()) {
      CommitAttributedMemAliasFlagsToBlock(base_region, final_block, touched_sched_idxs,
                                           &cfg->rpo_blocks[b]);
      if (solved_blocks_out != nullptr) solved_blocks_out->insert(b);
      any_changed = true;
    }
  }
  return any_changed;
}

}  // namespace

void ApplyStage0VolatileBaseChoices(RtlControlFlowGraph* cfg, const CompilationProfile& profile,
                                    const StageAssignments& assignments,
                                    std::vector<ChoicePoint>* out_choices) {
  if (cfg == nullptr || cfg->rpo_blocks.empty()) return;
  std::vector<std::string> effective_flags;
  effective_flags.reserve(profile.c_flags.size() + 1);
  effective_flags.push_back(absl::StrCat("-O", profile.optimize_level));
  effective_flags.insert(effective_flags.end(), profile.c_flags.begin(), profile.c_flags.end());
  const ParsedCompilerFlags flags = ParsedCompilerFlags::Parse(effective_flags);
  if (flags.opt_level <= 0 || (!flags.RunsSched1() && !flags.RunsSched2())) return;
  const MachineModel mm = MachineModel::FromProfile(profile);

  bool fp_needed = cfg->sideband.frame_pointer_needed;
  if (!fp_needed && !cfg->rpo_blocks.empty()) {
    for (const std::string& raw : cfg->rpo_blocks[0].instructions) {
      auto p = ParsePatternAndNotes(raw);
      if (!p.ok()) continue;
      auto check_fp_init = [&](const RtlExpr& pat) {
        if (pat.IsSet() && pat.SetDest().IsHardReg() &&
            pat.SetDest().RegNo() == kMipsFramePointerRegno && pat.SetSrc().IsHardReg() &&
            pat.SetSrc().RegNo() == kMipsStackPointerRegno) {
          fp_needed = true;
        }
      };
      if (p->pattern.op == RtlOp::kSequence) {
        for (const RtlExpr& sub : p->pattern.children) {
          if (auto sp = RtlPatternAndNotes::FromSequenceSubInsn(sub); sp.ok()) {
            check_fp_init(sp->pattern);
          }
        }
      } else {
        check_fp_init(p->pattern);
      }
    }
  }

  auto is_ptr = [&](int r) {
    return (r >= 2 && r <= 25) || (r == kMipsFramePointerRegno && !fp_needed);
  };
  absl::btree_map<int, int> writes;
  absl::btree_set<int> b0_copies;
  absl::btree_set<int> frame_regs = {kMipsStackPointerRegno};
  if (fp_needed) frame_regs.insert(kMipsFramePointerRegno);

  auto scan_flat_insn = [&](size_t b, const RtlExpr& pat, bool is_call) {
    if (is_call) {
      for (int r = 2; r <= 25; ++r) {
        if (mm.CallUsed(r)) writes[r] += 2;
      }
      return;
    }
    int entry_dst = -1;
    if (b == 0 && pat.IsSet() && pat.SetDest().IsHardReg() && is_ptr(pat.SetDest().RegNo())) {
      const int dst_r = pat.SetDest().RegNo();
      const RtlExpr& src = pat.SetSrc();
      int sb = -1;
      int64_t so = 0;
      if (ExtractBasePlusConst(src, &sb, &so) && frame_regs.contains(sb)) {
        frame_regs.insert(dst_r);
      } else if ((src.IsHardReg() && !frame_regs.contains(src.RegNo())) || src.op == RtlOp::kMem) {
        entry_dst = dst_r;
      }
    }
    absl::btree_set<int> fdefs, pdefs;
    CollectFullRegDefs(pat, &fdefs, &pdefs);
    for (int r : fdefs) {
      if (!is_ptr(r)) continue;
      writes[r] += (r == entry_dst) ? 1 : 2;
      if (r == entry_dst) b0_copies.insert(r);
    }
    for (int r : pdefs) {
      if (is_ptr(r)) writes[r] += 2;
    }
  };

  auto has_call = [](const RtlExpr& expr) {
    bool found = false;
    expr.Visit([&](const RtlExpr& e) {
      if (e.op == RtlOp::kCall || e.op == RtlOp::kCallInsn) found = true;
    });
    return found;
  };

  auto for_each_flat = [&](size_t b, const auto& fn) {
    for (const std::string& raw : cfg->rpo_blocks[b].instructions) {
      auto p = ParsePatternAndNotes(raw);
      if (!p.ok()) continue;
      if (p->pattern.op == RtlOp::kSequence) {
        for (const RtlExpr& sub : p->pattern.children) {
          auto sp = RtlPatternAndNotes::FromSequenceSubInsn(sub);
          if (!sp.ok()) continue;
          const bool is_call = (sub.op == RtlOp::kCallInsn) || has_call(sp->pattern);
          fn(sp->pattern, is_call);
        }
      } else {
        fn(p->pattern, has_call(p->pattern));
      }
    }
  };

  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    for_each_flat(b, [&](const RtlExpr& pat, bool is_call) { scan_flat_insn(b, pat, is_call); });
  }
  if (cfg->sideband.epilogue_delay_pattern.has_value() &&
      !cfg->sideband.epilogue_delay_pattern->empty()) {
    if (auto ep = ParsePatternAndNotes(*cfg->sideband.epilogue_delay_pattern); ep.ok()) {
      scan_flat_insn(cfg->rpo_blocks.size() - 1, ep->pattern, has_call(ep->pattern));
    }
  }

  // `reorg.c:320, 625, 712-718, 1143-1213, 2961-2969`: non-stack bases
  // dereferenced inside non-annulled, non-return `SEQUENCE` delay slots cannot
  // be `MEM_VOLATILE_P` unless GAS reorders instructions (`-Wa,-O1/-O2`).
  const absl::btree_set<int> delay_slot_mem_bases =
      stage0_internal::CollectNonAnnulledDelaySlotMemBaseRegs(*cfg,
                                                              flags.GasOptimizesAndReordersInsns());
  absl::btree_set<int> unmodified_bases;
  for (int r = 2; r <= 30; ++r) {
    if (!is_ptr(r) || frame_regs.contains(r) || delay_slot_mem_bases.contains(r)) continue;
    const auto it = writes.find(r);
    if (it == writes.end() || (it->second == 1 && b0_copies.contains(r))) {
      unmodified_bases.insert(r);
    }
  }
  if (unmodified_bases.empty()) return;

  struct BaseAccess {
    int64_t off = 0;
    int64_t sz = 0;
    bool is_write = false;
  };
  absl::btree_map<int, absl::btree_set<size_t>> deref_blocks;
  absl::btree_map<int, bool> has_multi_mem_block;
  absl::btree_map<int, bool> has_same_base_multi;
  absl::btree_map<int, bool> has_disjoint_store_pair;

  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    int non_stack_mem_or_call_insns = 0;
    bool block_has_existing_volatile = false;
    absl::btree_map<int, std::vector<BaseAccess>> blk_base_accs;
    for_each_flat(b, [&](const RtlExpr& pat, bool is_call) {
      bool insn_has_non_stack_mem_or_barrier = is_call;
      auto visit_mem = [&](const RtlExpr& mem, bool is_write) {
        if (mem.op != RtlOp::kMem || mem.children.empty()) return;
        if (mem.flags.volatil) block_has_existing_volatile = true;
        int base = -1;
        int64_t off = 0;
        const bool has_base = ExtractBasePlusConst(mem.children[0], &base, &off);
        if (!has_base || !frame_regs.contains(base)) {
          insn_has_non_stack_mem_or_barrier = true;
        }
        if (has_base && !mem.flags.volatil && unmodified_bases.contains(base)) {
          deref_blocks[base].insert(b);
          const int64_t sz = ModeByteSize(mem.mode);
          if (sz > 0) blk_base_accs[base].push_back({off, sz, is_write});
        }
      };
      pat.Visit([&](const RtlExpr& n) {
        if (n.op == RtlOp::kUnspecVolatile || n.op == RtlOp::kAsmInput ||
            (n.op == RtlOp::kAsmOperands && n.flags.volatil)) {
          insn_has_non_stack_mem_or_barrier = true;
          block_has_existing_volatile = true;
        }
      });
      ForEachStmtInPattern(pat, [&](const RtlExpr& stmt) {
        if (stmt.IsSet()) {
          if (stmt.SetDest().op == RtlOp::kMem) visit_mem(stmt.SetDest(), true);
          ForEachMemInExpr(stmt.SetSrc(), [&](const RtlExpr& m) { visit_mem(m, false); });
        } else {
          ForEachMemInExpr(stmt, [&](const RtlExpr& m) { visit_mem(m, false); });
        }
      });
      if (insn_has_non_stack_mem_or_barrier) ++non_stack_mem_or_call_insns;
    });
    for (const auto& [base, accs] : blk_base_accs) {
      if (non_stack_mem_or_call_insns >= 2 || block_has_existing_volatile) {
        has_multi_mem_block[base] = true;
      }
      if (accs.size() >= 2) {
        has_same_base_multi[base] = true;
        for (size_t i = 0; i < accs.size(); ++i) {
          for (size_t j = i + 1; j < accs.size(); ++j) {
            if ((accs[i].is_write || accs[j].is_write) &&
                (accs[i].off + accs[i].sz <= accs[j].off ||
                 accs[j].off + accs[j].sz <= accs[i].off)) {
              has_disjoint_store_pair[base] = true;
            }
          }
        }
      }
    }
  }
  if (cfg->sideband.epilogue_delay_pattern.has_value() &&
      !cfg->sideband.epilogue_delay_pattern->empty()) {
    if (auto ep = ParsePatternAndNotes(*cfg->sideband.epilogue_delay_pattern); ep.ok()) {
      ForEachMemInExpr(ep->pattern, [&](const RtlExpr& m) {
        if (m.flags.volatil || m.children.empty()) return;
        int base = -1;
        int64_t off = 0;
        if (ExtractBasePlusConst(m.children[0], &base, &off) && unmodified_bases.contains(base)) {
          for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
            if (cfg->rpo_blocks[b].successors.empty()) deref_blocks[base].insert(b);
          }
        }
      });
    }
  }

  struct VolChoiceCand {
    int base = -1;
    int priority = 0;  // Higher priority placed last so CBJ flips it first.
  };
  std::vector<VolChoiceCand> cands;
  for (int r : unmodified_bases) {
    if (!has_multi_mem_block[r] || deref_blocks[r].empty()) continue;
    const int prio = has_disjoint_store_pair[r] ? 2 : (has_same_base_multi[r] ? 1 : 0);
    cands.push_back({r, prio});
  }
  std::sort(cands.begin(), cands.end(), [](const VolChoiceCand& a, const VolChoiceCand& b) {
    return (a.priority != b.priority) ? (a.priority < b.priority) : (a.base < b.base);
  });

  constexpr uint64_t kStage0VolatileBaseChoicePrefix = uint64_t{0x5330564Fu} << 32;
  absl::btree_set<int> chosen_volatile_bases;
  for (const VolChoiceCand& cand : cands) {
    // Encode `cand.priority` in bits 8..15 above `cand.base` (0..30) so
    // `PipelineSolver`'s ascending `choice_id` canonicalization orders
    // highest-signal volatile bases last and CBJ (`rbegin()`) flips them first.
    const uint64_t cid = kStage0VolatileBaseChoicePrefix |
                         (static_cast<uint64_t>(cand.priority) << 8) |
                         static_cast<uint64_t>(cand.base);
    if (out_choices != nullptr) {
      ChoicePoint cp;
      cp.stage = PipelineStage::kStage0FinalAndGas;
      cp.choice_id = cid;
      cp.scope.block_indices = deref_blocks[cand.base];
      cp.num_alternatives = 2;
      cp.debug_label = absl::StrCat("s0_vol_base_r", cand.base);
      out_choices->push_back(std::move(cp));
    }
    if (LookupChoiceAssignment(assignments, cid) == 1) {
      chosen_volatile_bases.insert(cand.base);
    }
  }
  if (!chosen_volatile_bases.empty()) {
    PropagateVolatileMemBasesAcrossCfg(cfg, chosen_volatile_bases);
  }
}

bool AttributeSched2ErasedMemAliasFlags(RtlControlFlowGraph* cfg,
                                        const CompilationProfile& profile) {
  return AttributeSched2ErasedMemAliasFlagsImpl(cfg, profile);
}

void AttributeSched2PureReaderWithAliasRetry(RtlControlFlowGraph* cfg,
                                             const CompilationProfile& profile,
                                             const std::function<void()>& on_alias_update) {
  std::vector<Stage0SpeculativeRmwRollback> rollbacks;
  if (!AttributeSched2PureReaderRegDeadNotesImpl(cfg, profile,
                                                 /*allow_unverified_rmw_chain_fallback=*/true,
                                                 &rollbacks) ||
      rollbacks.empty()) {
    return;
  }
  absl::btree_set<size_t> solved_blocks;
  const bool alias_changed = AttributeSched2ErasedMemAliasFlagsImpl(cfg, profile, &solved_blocks);
  bool any_fallback_solved = false;
  for (Stage0SpeculativeRmwRollback& rb : rollbacks) {
    if (solved_blocks.contains(rb.block_idx)) {
      any_fallback_solved = true;
    } else {
      cfg->rpo_blocks[rb.block_idx] = std::move(rb.orig_block);
    }
  }
  if (alias_changed && on_alias_update) on_alias_update();
  if (any_fallback_solved) {
    (void)AttributeSched2PureReaderRegDeadNotesImpl(cfg, profile, false, nullptr);
  }
}

namespace stage0_internal {

absl::btree_set<int> CollectNonAnnulledDelaySlotMemBaseRegs(const RtlControlFlowGraph& cfg,
                                                            bool gas_reorders_insns) {
  absl::btree_set<int> bases;
  if (gas_reorders_insns) return bases;
  for (const RtlBasicBlock& blk : cfg.rpo_blocks) {
    for (const std::string& raw : blk.instructions) {
      auto p = ParsePatternAndNotes(raw);
      if (!p.ok() || p->pattern.op != RtlOp::kSequence || p->pattern.children.size() != 2 ||
          p->pattern.children[0].flags.unchanging) {
        continue;
      }
      bool is_return = false;
      p->pattern.children[0].Visit(
          [&](const RtlExpr& n) { is_return |= (n.op == RtlOp::kReturn); });
      if (is_return) continue;
      auto slot_pn = RtlPatternAndNotes::FromSequenceSubInsn(p->pattern.children[1]);
      if (!slot_pn.ok()) continue;
      slot_pn->pattern.Visit([&](const RtlExpr& n) {
        if (n.op != RtlOp::kMem || n.children.empty()) return;
        const RtlExpr& addr = n.children[0];
        const RtlExpr* base_reg =
            (addr.op == RtlOp::kReg) ? &addr
            : (addr.op == RtlOp::kPlus && addr.children.size() == 2 &&
               addr.children[0].op == RtlOp::kReg && addr.children[1].op == RtlOp::kConstInt)
                ? &addr.children[0]
                : nullptr;
        if (base_reg != nullptr && !base_reg->IsArgPointerReg()) {
          const int b = base_reg->RegNo();
          if (b >= 1 && b < 32 && b != 28 && b != kMipsStackPointerRegno) bases.insert(b);
        }
      });
    }
  }
  return bases;
}

}  // namespace stage0_internal

}  // namespace rom_nom_nom::lifter::sched_model
