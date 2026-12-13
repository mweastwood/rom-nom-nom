#include "lifter/sched_stage0_attribution.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <numeric>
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
#include "lifter/pipeline_search.h"
#include "lifter/rtl_cfg_utils.h"
#include "lifter/rtl_liveness.h"
#include "lifter/sched_model.h"
#include "lifter/sched_post_reload_bounds.h"
#include "lifter/sched_stage0_post_reload_internal.h"

namespace rom_nom_nom::lifter::sched_model {

using detail::CollectFullRegDefs;
using detail::CollectInsnRegReadDefDeaths;
using detail::CollectRegReads;
using detail::CollectSched2ObstructedMemRegEquivAdditions;
using detail::FindUniqueInitPosForStoreInSeq;
using detail::HasLoadEquivInvalidatorMovedIntoWindow;
using detail::HasMatchingMemRegEquivNote;
using detail::HasRegDeadNoteCovering;
using detail::HasStoreEquivInvalidatorMovedIntoWindow;
using detail::InsnRegReadDefDeaths;
using detail::IsAbiCallInterfaceHardReg;
using detail::IsCrossClassFprToGprCopyReloadInheritedRead;
using detail::IsPureSched1704CallArtifactEdge;
using detail::IsSpillStoreCopyReloadInheritedRead;
using detail::kMipsFramePointerRegno;
using detail::kMipsStackPointerRegno;
using detail::MemrefUsedBetweenForPostReloadGate;
using detail::ModeByteSize;
using detail::NormalizeMemForRegEquivMatchBounds;
using detail::SameAddrIgnoringRegNames;
using detail::SameMemSlotIgnoringRegNamesBounds;
using detail::SingleSetOf;
using detail::StackSlotAccess;
using detail::Stage0MemEquivAddition;
using detail::TryExtractPlainStackSlotOffset;
using detail::TryParsePlainStackSlotMove;
using detail::ValidateEquivMemForPostReloadGate;

namespace {

// Stage 2 `choice_id` prefixes: `kStage2UnifiedAttrChoicePrefix` keys the
// unified memoized per-block `ChoicePoint` emitted by
// `ApplyStage2Sched2AttributionChoices`; `0x53320100..0x53320600` key the
// standalone per-family APIs in monotonic execution order.
constexpr uint64_t kStage2ConstDoubleChoicePrefix = uint64_t{0x53320100u} << 32;
constexpr uint64_t kStage2RmwRetractChoicePrefix = uint64_t{0x53320200u} << 32;
constexpr uint64_t kStage2SubwordAndiChoicePrefix = uint64_t{0x53320300u} << 32;
constexpr uint64_t kStage2CombineRmwChoicePrefix = uint64_t{0x53320400u} << 32;
constexpr uint64_t kStage2MemAliasChoicePrefix = uint64_t{0x53320500u} << 32;
constexpr uint64_t kStage2PureReaderChoicePrefix = uint64_t{0x53320600u} << 32;
constexpr uint64_t kStage2UnifiedAttrChoicePrefix = uint64_t{0x53320700u} << 32;

constexpr size_t kMaxStage2UnifiedAltsPerBlock = 48;
constexpr size_t kMaxStage2ConstDoubleAlts = 16;
constexpr size_t kMaxStage2RmwRetractAlts = 16;
constexpr size_t kMaxStage2SubwordAndiAlts = 16;
constexpr size_t kMaxStage2CombineRmwAlts = 16;
constexpr size_t kMaxStage2MemAliasAlts = 16;
constexpr size_t kMaxStage2PureReaderAlts = 16;

bool ReplaysSched2TargetFromPerm(absl::Span<const Insn> updated, const std::vector<int>& perm,
                                 const RegFacts& facts_s2, const MachineModel& mm,
                                 const absl::btree_set<int>& live_at_end_s2) {
  const int n = static_cast<int>(updated.size());
  if (static_cast<int>(perm.size()) != n) return false;
  std::vector<Insn> trial;
  trial.reserve(static_cast<size_t>(n));
  for (int p = 0; p < n; ++p) {
    Insn insn = updated[static_cast<size_t>(perm[static_cast<size_t>(p)])];
    insn.luid = p;
    trial.push_back(std::move(insn));
  }
  const DepGraph g = Analyze(trial, facts_s2, mm, Phase::kSched2);
  const ScheduleResult res = Schedule(trial, g, facts_s2, mm, Phase::kSched2, live_at_end_s2);
  if (static_cast<int>(res.order.size()) != n) return false;
  for (int p = 0; p < n; ++p) {
    if (perm[static_cast<size_t>(res.order[static_cast<size_t>(p)])] != p) return false;
  }
  return true;
}

bool IsSched2AchievableFast(absl::Span<const Insn> updated, const std::vector<int>* orig_inv,
                            size_t b, const RegFacts& facts_s2, const MachineModel& mm,
                            const absl::btree_set<int>& live_at_end_s2) {
  const int n = static_cast<int>(updated.size());
  if (n <= 1) return true;
  if (orig_inv != nullptr && static_cast<int>(orig_inv->size()) == n &&
      ReplaysSched2TargetFromPerm(updated, *orig_inv, facts_s2, mm, live_at_end_s2)) {
    return true;
  }
  std::vector<int> id_perm(static_cast<size_t>(n));
  std::iota(id_perm.begin(), id_perm.end(), 0);
  if (ReplaysSched2TargetFromPerm(updated, id_perm, facts_s2, mm, live_at_end_s2)) {
    return true;
  }
  return IsSched2AchievableWithCanonicalPrologue(updated, b, facts_s2, mm, live_at_end_s2,
                                                 /*require_canonical_save_order=*/false);
}

ParsedCompilerFlags ParseStage2EffectiveFlags(const CompilationProfile& profile) {
  std::vector<std::string> eff;
  eff.reserve(profile.c_flags.size() + 1);
  eff.push_back(absl::StrCat("-O", profile.optimize_level));
  eff.insert(eff.end(), profile.c_flags.begin(), profile.c_flags.end());
  return ParsedCompilerFlags::Parse(eff);
}

size_t LookupStage2ChoiceAlt(const StageAssignments& assignments, uint64_t choice_id) {
  const auto it = assignments.find(choice_id);
  return (it != assignments.end()) ? it->second : 0;
}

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

absl::btree_set<int> CollectLiveAtEndForBlock(const RtlControlFlowGraph& live_cfg, size_t b) {
  absl::btree_set<int> live_at_end;
  if (b >= live_cfg.rpo_blocks.size()) return live_at_end;
  for (int succ : live_cfg.rpo_blocks[b].successors) {
    if (const auto it = live_cfg.sideband.basic_block_live_at_start.find(succ);
        it != live_cfg.sideband.basic_block_live_at_start.end()) {
      live_at_end.insert(it->second.begin(), it->second.end());
    }
  }
  return live_at_end;
}

RtlControlFlowGraph BuildPostReloadLiveCfg(const RtlControlFlowGraph& cfg,
                                           const CompilationProfile& profile) {
  RtlControlFlowGraph live_cfg = cfg;
  ReconstructRtlLiveness(&live_cfg, profile, {.reload_completed = true, .update_reg_notes = false});
  return live_cfg;
}

std::vector<AdjacentPair> CollectStage2ReloadAdjacent(absl::Span<const Insn> seq,
                                                      const MachineModel& mm,
                                                      const PostReloadStackBounds& bounds) {
  std::vector<AdjacentPair> out;
  for (int i = 0; i + 1 < static_cast<int>(seq.size()); ++i) {
    if (IsAdjacentMdOutputReloadPair(seq[static_cast<size_t>(i)],
                                     seq[static_cast<size_t>(i + 1)]) ||
        IsAdjacentReloadContiguityPair(seq[static_cast<size_t>(i)], seq[static_cast<size_t>(i + 1)],
                                       mm, bounds)) {
      out.push_back(AdjacentPair{.first = i, .second = i + 1});
    }
  }
  return out;
}

void ComputeStage2InsnInfoAndLiveAfter(absl::Span<const Insn> seq, const MachineModel& mm,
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

void CollectHardRegDefSpans(const RtlExpr& x, const MachineModel& mm,
                            absl::btree_set<int>* full_defs, absl::btree_set<int>* partial_defs) {
  auto add_span = [&](const RtlExpr& reg_expr, absl::btree_set<int>* dst) {
    if (reg_expr.op != RtlOp::kReg) return;
    const int r = reg_expr.RegNo();
    if (r < 0 || r >= kMipsFirstPseudoRegister) return;
    const int nregs = std::max(1, mm.HardRegNRegs(r, reg_expr.mode));
    for (int k = 0; k < nregs; ++k) dst->insert(r + k);
  };
  auto visit = [&](auto&& self, const RtlExpr& e) -> void {
    if (e.op == RtlOp::kParallel) {
      for (const RtlExpr& ch : e.children) self(self, ch);
      return;
    }
    if ((e.op != RtlOp::kSet && e.op != RtlOp::kClobber) || e.children.empty()) return;
    const RtlExpr& lhs = e.children[0];
    if (lhs.op == RtlOp::kReg) {
      add_span(lhs, full_defs);
    } else if (lhs.op == RtlOp::kSubreg && !lhs.children.empty() &&
               lhs.children[0].op == RtlOp::kReg) {
      const int r = lhs.children[0].RegNo();
      if (r >= 0 && r < kMipsFirstPseudoRegister) {
        const int inner_nr = std::max(1, mm.HardRegNRegs(r, lhs.children[0].mode));
        const int outer_nr = std::max(1, mm.HardRegNRegs(r, lhs.mode));
        if (inner_nr <= outer_nr) {
          add_span(lhs.children[0], full_defs);
        } else {
          add_span(lhs.children[0], partial_defs);
        }
      }
    } else if ((lhs.op == RtlOp::kStrictLowPart || lhs.op == RtlOp::kZeroExtract ||
                lhs.op == RtlOp::kSignExtract) &&
               !lhs.children.empty() && lhs.children[0].op == RtlOp::kReg) {
      add_span(lhs.children[0], partial_defs);
    }
  };
  visit(visit, x);
}

// ============================================================================
// 1. S2CD: `(const_double:VOID ...)` unsplit constant-load collapse choices.
// ============================================================================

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
    if (note.kind == RtlMachineMode::kRegUnused) return true;
  }
  return false;
}

bool IsPlainNonSpecialSiGprDest(const RtlExpr& expr, int* out_reg) {
  if (expr.op != RtlOp::kReg || expr.IsArgPointerReg() || expr.mode != RtlMachineMode::kSi ||
      expr.flags.volatil || expr.flags.integrated) {
    return false;
  }
  const int r = expr.RegNo();
  if (r < 2 || r > 25) return false;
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
  std::vector<ConstDoubleLoadSpan> spans;
  for (size_t i = 0; i + 1 < n; ++i) {
    if (!ok[i] || !ok[i + 1]) continue;
    const RtlExpr& p0 = parsed[i].pattern;
    const RtlExpr& p1 = parsed[i + 1].pattern;
    int r0 = -1, r1 = -1;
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
    if (hi >= 0 || (hi & 0xffff) != 0 || lo <= 0 || lo > 0xffff) continue;
    const int32_t combined =
        static_cast<int32_t>(static_cast<uint32_t>(hi) | static_cast<uint32_t>(lo));
    if (combined >= 0) continue;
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
    if (mask[k]) start_to_span[spans[k].orig_start] = k;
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

std::vector<RtlBasicBlock> EnumerateStage2ConstDoubleCandidatesForBlock(
    const RtlBasicBlock& orig_blk, size_t b, const RegFacts& facts_s2, const MachineModel& mm,
    const absl::btree_set<int>& live_at_end_s2, size_t max_alts = kMaxStage2ConstDoubleAlts) {
  std::vector<RtlBasicBlock> cands = {orig_blk};
  if (BlockHasSequenceInsn(orig_blk)) return cands;
  const std::vector<ConstDoubleLoadSpan> spans = CollectConstDoubleLoadSpans(orig_blk);
  if (spans.empty() || spans.size() > 8) return cands;

  std::vector<std::vector<bool>> masks;
  const size_t k = spans.size();
  if (k > 1) {
    masks.emplace_back(k, true);
  }
  for (size_t i = 0; i < k; ++i) {
    std::vector<bool> m(k, false);
    m[i] = true;
    masks.push_back(std::move(m));
  }
  if (k > 2) {
    for (size_t i = 0; i < k && masks.size() < max_alts * 2; ++i) {
      for (size_t j = i + 1; j < k && masks.size() < max_alts * 2; ++j) {
        std::vector<bool> m(k, false);
        m[i] = true;
        m[j] = true;
        masks.push_back(std::move(m));
      }
    }
  }

  absl::btree_set<std::vector<std::string>> seen;
  seen.insert(orig_blk.instructions);
  for (const std::vector<bool>& mask : masks) {
    if (cands.size() >= max_alts) break;
    RtlBasicBlock cand_blk = ApplyConstDoubleSpansToBlock(orig_blk, spans, mask);
    if (seen.contains(cand_blk.instructions)) continue;
    const ParsedSchedRegion cand_reg = ParseBlockForSchedModel(cand_blk, b, Phase::kSched2);
    if (!cand_reg.valid || cand_reg.has_mid_block_loop_barrier) continue;
    if (!IsSched2AchievableFast(cand_reg.sched_block, nullptr, b, facts_s2, mm, live_at_end_s2)) {
      continue;
    }
    seen.insert(cand_blk.instructions);
    cands.push_back(std::move(cand_blk));
  }
  return cands;
}

// ============================================================================
// 2. S2RR: Speculative self-set RMW `(REG_DEAD r)` retraction choices.
// ============================================================================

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

struct RmwRetractStep {
  int sched_idx = -1;
  int regno = -1;
  RtlMachineMode mode = RtlMachineMode::kVoid;
};

struct RmwRetractChain {
  int regno = -1;
  std::vector<RmwRetractStep> steps;
};

void CollectSpeculativeRmwRetractCandidates(const ParsedSchedRegion& base_region, size_t b,
                                            const PostReloadBodyBounds& bounds,
                                            const MachineModel& mm,
                                            std::vector<RmwRetractStep>* single_cands,
                                            std::vector<RmwRetractChain>* chains) {
  absl::btree_map<int, RmwRetractChain> active;
  absl::btree_set<int> defined_so_far;
  auto flush_overlapping = [&](int lo, int hi, int skip_r) {
    for (auto it = active.begin(); it != active.end();) {
      const int cr = it->first;
      const int cnr = it->second.steps.empty()
                          ? 1
                          : std::max(1, mm.HardRegNRegs(cr, it->second.steps.back().mode));
      if (cr != skip_r && cr < hi && lo < cr + cnr) {
        if (it->second.steps.size() >= 2) chains->push_back(std::move(it->second));
        it = active.erase(it);
      } else {
        ++it;
      }
    }
  };
  for (int i = bounds.prologue_end; i < bounds.epilogue_begin; ++i) {
    const Insn& insn = base_region.sched_block[static_cast<size_t>(i)];
    if (insn.kind == Insn::Kind::kCall || insn.kind == Insn::Kind::kJump) {
      flush_overlapping(0, kMipsFirstPseudoRegister, -1);
      continue;
    }
    int rmw_r = -1;
    int r = -1;
    RtlMachineMode m = RtlMachineMode::kVoid;
    const RtlExpr* s = SingleSetOf(insn.pn.pattern);
    if (s != nullptr && s->SetDest().op == RtlOp::kReg &&
        MatchSpeculativeSelfSetRmwDead(insn, b == 0, defined_so_far.contains(s->SetDest().RegNo()),
                                       &r, &m)) {
      single_cands->push_back(RmwRetractStep{.sched_idx = i, .regno = r, .mode = m});
      if (auto ait = active.find(r);
          ait != active.end() && !ait->second.steps.empty() && ait->second.steps.back().mode != m) {
        flush_overlapping(r, r + 1, -1);
      }
      rmw_r = r;
      RmwRetractChain& ch = active[r];
      ch.regno = r;
      ch.steps.push_back(RmwRetractStep{.sched_idx = i, .regno = r, .mode = m});
    }
    absl::btree_set<int> fdefs, pdefs;
    CollectHardRegDefSpans(insn.pn.pattern, mm, &fdefs, &pdefs);
    for (int d : fdefs) {
      flush_overlapping(d, d + 1, rmw_r);
      defined_so_far.insert(d);
    }
    for (int d : pdefs) {
      flush_overlapping(d, d + 1, rmw_r);
      defined_so_far.insert(d);
    }
  }
  flush_overlapping(0, kMipsFirstPseudoRegister, -1);
}

struct RmwRetractCandidate {
  RtlBasicBlock blk;
  absl::btree_set<size_t> retracted_orig_idxs;
  bool is_non_chain_singleton = false;
};

std::vector<RmwRetractCandidate> EnumerateStage2RmwRetractCandidatesForBlock(
    const RtlBasicBlock& orig_blk, size_t b, const RegFacts& facts_s2, const MachineModel& mm,
    const absl::btree_set<int>& live_at_end_s2, const std::vector<int>* orig_inv = nullptr,
    size_t max_alts = kMaxStage2RmwRetractAlts) {
  std::vector<RmwRetractCandidate> out;
  out.push_back(RmwRetractCandidate{.blk = orig_blk});
  if (BlockHasSequenceInsn(orig_blk)) return out;
  const ParsedSchedRegion base_region = ParseBlockForSchedModel(orig_blk, b, Phase::kSched2);
  if (!base_region.valid || base_region.has_mid_block_loop_barrier ||
      base_region.sched_block.size() <= 1) {
    return out;
  }
  const PostReloadBodyBounds bounds = FindPostReloadBodyBounds(base_region.sched_block, b);
  if (bounds.epilogue_begin - bounds.prologue_end <= 1) return out;

  std::vector<RmwRetractStep> single_cands;
  std::vector<RmwRetractChain> chains;
  CollectSpeculativeRmwRetractCandidates(base_region, b, bounds, mm, &single_cands, &chains);
  if (single_cands.empty()) return out;

  // Prioritize longer multi-step accumulator chains first (e.g., 7-step
  // checksum accumulator ahead of short 2-step temporary chains).
  std::stable_sort(chains.begin(), chains.end(),
                   [](const RmwRetractChain& a, const RmwRetractChain& b) {
                     return a.steps.size() > b.steps.size();
                   });

  absl::btree_set<int> chain_sched_idxs;
  for (const RmwRetractChain& ch : chains) {
    for (const RmwRetractStep& step : ch.steps) {
      chain_sched_idxs.insert(step.sched_idx);
    }
  }

  std::vector<std::vector<RmwRetractStep>> subsets;
  // 1. Multi-step accumulator chains first (full chain, then m-1 prefix).
  for (const RmwRetractChain& ch : chains) {
    subsets.push_back(ch.steps);
    if (ch.steps.size() >= 2) {
      subsets.emplace_back(ch.steps.begin(), ch.steps.end() - 1);
    }
  }
  // 2. Non-chain singletons next (independent hard-reg RMWs not covered by any
  //    multi-step chain) so multi-chain blocks never starve disjoint singletons.
  for (const RmwRetractStep& step : single_cands) {
    if (!chain_sched_idxs.contains(step.sched_idx)) {
      subsets.push_back({step});
    }
  }
  // 3. All chains combined, then chain-member singletons.
  if (chains.size() >= 2) {
    std::vector<RmwRetractStep> all_chain_steps;
    for (const RmwRetractChain& ch : chains) {
      all_chain_steps.insert(all_chain_steps.end(), ch.steps.begin(), ch.steps.end());
    }
    subsets.push_back(std::move(all_chain_steps));
  }
  for (const RmwRetractStep& step : single_cands) {
    if (chain_sched_idxs.contains(step.sched_idx)) {
      subsets.push_back({step});
    }
  }
  // 4. All speculative self-set retractions combined, plus pairs for small counts.
  if (single_cands.size() >= 2) {
    subsets.push_back(single_cands);
  }
  if (single_cands.size() >= 2 && single_cands.size() <= 8) {
    for (size_t i = 0; i < single_cands.size(); ++i) {
      for (size_t j = i + 1; j < single_cands.size(); ++j) {
        subsets.push_back({single_cands[i], single_cands[j]});
      }
    }
  }

  absl::btree_set<std::vector<std::string>> seen;
  seen.insert(orig_blk.instructions);
  for (const std::vector<RmwRetractStep>& subset : subsets) {
    if (out.size() >= max_alts) break;
    std::vector<Insn> updated_base = base_region.sched_block;
    absl::btree_set<int> touched;
    absl::btree_set<size_t> retracted_orig;
    for (const RmwRetractStep& step : subset) {
      auto& notes = updated_base[static_cast<size_t>(step.sched_idx)].pn.reg_notes;
      const size_t before = notes.size();
      notes.erase(std::remove_if(notes.begin(), notes.end(),
                                 [&](const RtlRegNote& n) {
                                   return n.kind == RtlMachineMode::kRegDead &&
                                          n.datum.op == RtlOp::kReg &&
                                          n.datum.RegNo() == step.regno &&
                                          n.datum.mode == step.mode;
                                 }),
                  notes.end());
      if (notes.size() < before) {
        touched.insert(step.sched_idx);
        retracted_orig.insert(base_region.sched_orig_indices[static_cast<size_t>(step.sched_idx)]);
      }
    }
    if (touched.empty()) continue;
    RtlBasicBlock cand_blk = orig_blk;
    CommitAttributedNotesToBlock(base_region, updated_base, touched, &cand_blk);
    if (seen.contains(cand_blk.instructions)) continue;
    if (!IsSched2AchievableFast(updated_base, orig_inv, b, facts_s2, mm, live_at_end_s2)) {
      continue;
    }
    seen.insert(cand_blk.instructions);
    const bool is_non_chain_singleton =
        (touched.size() == 1 && !chain_sched_idxs.contains(*touched.begin()));
    out.push_back(RmwRetractCandidate{
        .blk = std::move(cand_blk),
        .retracted_orig_idxs = std::move(retracted_orig),
        .is_non_chain_singleton = is_non_chain_singleton,
    });
  }
  return out;
}

// ============================================================================
// 3. S2SW: Subword `zero_extend:SI` `andi 255|65535` narrowing choices.
// ============================================================================

struct SubwordAndiPair {
  int prod_idx = -1;
  int andi_idx = -1;
  int reg = -1;
  RtlMachineMode narrow_mode = RtlMachineMode::kNone;
  std::vector<int> narrow_store_idxs;
};

std::vector<SubwordAndiPair> CollectSubwordAndiPairs(
    const ParsedSchedRegion& base_region, const PostReloadBodyBounds& bounds,
    absl::Span<const InsnRegReadDefDeaths> insn_info,
    absl::Span<const absl::btree_set<int>> live_after_base, bool fp_needed) {
  auto is_alloc_gpr = [fp_needed](int r) { return (r >= 2 && r <= 25) || (r == 30 && !fp_needed); };
  auto has_equiv_or_equal = [](const RtlPatternAndNotes& pn) {
    return std::any_of(pn.reg_notes.begin(), pn.reg_notes.end(), [](const RtlRegNote& n) {
      return n.kind == RtlMachineMode::kRegEquiv || n.kind == RtlMachineMode::kRegEqual;
    });
  };
  std::vector<SubwordAndiPair> cands;
  absl::btree_set<int> used_insns;
  for (int i = bounds.prologue_end; i < bounds.epilogue_begin; ++i) {
    const Insn& ins = base_region.sched_block[static_cast<size_t>(i)];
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
    if (mask != 255 && mask != 65535) continue;
    const RtlMachineMode narrow_mode = (mask == 255) ? RtlMachineMode::kQi : RtlMachineMode::kHi;
    const int r = src.children[0].RegNo();
    if (dst.RegNo() != r && live_after_base[static_cast<size_t>(i)].contains(r)) continue;
    std::vector<int> narrow_store_idxs;
    for (int k = i - 1; k >= bounds.prologue_end; --k) {
      const Insn& pk = base_region.sched_block[static_cast<size_t>(k)];
      if (pk.kind == Insn::Kind::kCall || pk.kind == Insn::Kind::kJump) break;
      if (insn_info[static_cast<size_t>(k)].defs.contains(r)) {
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
            cands.push_back(SubwordAndiPair{
                .prod_idx = k,
                .andi_idx = i,
                .reg = r,
                .narrow_mode = narrow_mode,
                .narrow_store_idxs = std::move(narrow_store_idxs),
            });
            used_insns.insert(k);
            used_insns.insert(i);
          }
        }
        break;
      }
      if (insn_info[static_cast<size_t>(k)].reads.contains(r)) {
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
  return cands;
}

std::vector<RtlBasicBlock> EnumerateStage2SubwordAndiCandidatesForBlock(
    const RtlBasicBlock& orig_blk, size_t b, const RegFacts& facts_s2, const MachineModel& mm,
    const absl::btree_set<int>& live_at_end_s2, const std::vector<int>* orig_inv = nullptr,
    size_t max_alts = kMaxStage2SubwordAndiAlts) {
  std::vector<RtlBasicBlock> out = {orig_blk};
  if (BlockHasSequenceInsn(orig_blk)) return out;
  const ParsedSchedRegion base_region = ParseBlockForSchedModel(orig_blk, b, Phase::kSched2);
  if (!base_region.valid || base_region.has_mid_block_loop_barrier ||
      base_region.sched_block.size() <= 1) {
    return out;
  }
  const PostReloadBodyBounds bounds = FindPostReloadBodyBounds(base_region.sched_block, b);
  if (bounds.epilogue_begin - bounds.prologue_end <= 1) return out;
  std::vector<InsnRegReadDefDeaths> insn_info;
  std::vector<absl::btree_set<int>> live_after_base;
  ComputeStage2InsnInfoAndLiveAfter(base_region.sched_block, mm, live_at_end_s2, &insn_info,
                                    &live_after_base);
  const std::vector<SubwordAndiPair> pairs = CollectSubwordAndiPairs(
      base_region, bounds, insn_info, live_after_base, facts_s2.frame_pointer_needed);
  if (pairs.empty() || pairs.size() > 8) return out;

  const size_t k = pairs.size();
  std::vector<std::vector<bool>> masks;
  if (k > 1) masks.emplace_back(k, true);
  for (size_t i = 0; i < k; ++i) {
    std::vector<bool> m(k, false);
    m[i] = true;
    masks.push_back(std::move(m));
  }
  if (k > 2) {
    for (size_t i = 0; i < k && masks.size() < max_alts * 2; ++i) {
      for (size_t j = i + 1; j < k && masks.size() < max_alts * 2; ++j) {
        std::vector<bool> m(k, false);
        m[i] = true;
        m[j] = true;
        masks.push_back(std::move(m));
      }
    }
  }

  absl::btree_set<std::vector<std::string>> seen;
  seen.insert(orig_blk.instructions);
  for (const std::vector<bool>& mask : masks) {
    if (out.size() >= max_alts) break;
    std::vector<Insn> updated = base_region.sched_block;
    absl::btree_set<int> touched;
    for (size_t pi = 0; pi < k; ++pi) {
      if (!mask[pi]) continue;
      const SubwordAndiPair& p = pairs[pi];
      Insn& prod = updated[static_cast<size_t>(p.prod_idx)];
      prod.pn.pattern.MutableSetDest() =
          RtlExpr::MakeSubreg(RtlMachineMode::kSi, RtlExpr::MakeReg(p.narrow_mode, p.reg), 0);
      bool prod_reads_si_r = false;
      prod.pn.pattern.SetSrc().Visit([&](const RtlExpr& e) {
        if (e.IsHardReg() && !e.IsArgPointerReg() && e.RegNo() == p.reg &&
            e.mode == RtlMachineMode::kSi) {
          prod_reads_si_r = true;
        }
      });
      const bool prod_has_dead = std::any_of(
          prod.pn.reg_notes.begin(), prod.pn.reg_notes.end(), [&](const RtlRegNote& rn) {
            return rn.kind == RtlMachineMode::kRegDead && rn.datum.IsHardReg() &&
                   rn.datum.RegNo() == p.reg;
          });
      if (prod_reads_si_r && !prod_has_dead) {
        prod.pn.reg_notes.push_back(
            RtlRegNote{.kind = RtlMachineMode::kRegDead,
                       .list_op = RtlOp::kExprList,
                       .datum = RtlExpr::MakeReg(RtlMachineMode::kSi, p.reg)});
      }
      Insn& andi = updated[static_cast<size_t>(p.andi_idx)];
      andi.pn.pattern.MutableSetSrc() = RtlExpr::MakeUnary(RtlOp::kZeroExtend, RtlMachineMode::kSi,
                                                           RtlExpr::MakeReg(p.narrow_mode, p.reg));
      bool has_dead_r = false;
      for (RtlRegNote& rn : andi.pn.reg_notes) {
        if (rn.kind == RtlMachineMode::kRegDead && rn.datum.IsHardReg() &&
            rn.datum.RegNo() == p.reg) {
          if (rn.datum.mode == RtlMachineMode::kSi) rn.datum.mode = p.narrow_mode;
          has_dead_r = true;
        }
      }
      if (!has_dead_r && andi.pn.pattern.SetDest().RegNo() == p.reg) {
        andi.pn.reg_notes.push_back(RtlRegNote{.kind = RtlMachineMode::kRegDead,
                                               .list_op = RtlOp::kExprList,
                                               .datum = RtlExpr::MakeReg(p.narrow_mode, p.reg)});
      }
      touched.insert(p.prod_idx);
      touched.insert(p.andi_idx);
      for (int sk : p.narrow_store_idxs) {
        updated[static_cast<size_t>(sk)].pn.pattern.MutableSetSrc() =
            RtlExpr::MakeReg(p.narrow_mode, p.reg);
        touched.insert(sk);
      }
    }
    if (touched.empty()) continue;
    RtlBasicBlock cand_blk = orig_blk;
    CommitAttributedNotesToBlock(base_region, updated, touched, &cand_blk);
    if (seen.contains(cand_blk.instructions)) continue;
    if (!IsSched2AchievableFast(updated, orig_inv, b, facts_s2, mm, live_at_end_s2)) {
      continue;
    }
    seen.insert(cand_blk.instructions);
    out.push_back(std::move(cand_blk));
  }
  return out;
}

// ============================================================================
// 4. S2RM: `combine_regs` RMW `(REG_DEAD r)` split choices (pure post-reload).
// ============================================================================

RtlExpr CombineRegsRmwDeadDatum(const RtlExpr& set_pat) {
  const RtlExpr& src = set_pat.SetSrc();
  if (src.op == RtlOp::kZeroExtend && src.children.size() == 1 && src.children[0].IsHardReg() &&
      src.children[0].RegNo() == set_pat.SetDest().RegNo()) {
    return src.children[0];
  }
  return set_pat.SetDest();
}

bool IsPostCallCombineRegsSplitCandidate(absl::Span<const Insn> post_reload_block,
                                         absl::Span<const int> core_to_orig_index, int ci, int r,
                                         int birth_ci, int last_call_ci,
                                         const absl::btree_set<int>& live_at_end_s2,
                                         const absl::btree_set<int>& spill_reloaded_regs,
                                         const MachineModel& mm) {
  if (r < 2 || r >= kMipsFirstPseudoRegister || r == 28 || r == kMipsStackPointerRegno ||
      r == kMipsFramePointerRegno || mm.CallUsed(r) || birth_ci < 0 || last_call_ci <= birth_ci ||
      ci <= last_call_ci) {
    return false;
  }
  const Insn& insn = post_reload_block[static_cast<size_t>(core_to_orig_index[ci])];
  const RtlExpr* s = SingleSetOf(insn.pn.pattern);
  if (s == nullptr || s->SetDest().op != RtlOp::kReg || s->SetDest().RegNo() != r ||
      s->SetDest().flags.integrated) {
    return false;
  }
  for (const RtlRegNote& n : insn.pn.reg_notes) {
    if ((n.kind == RtlMachineMode::kRegEquiv && n.datum.op != RtlOp::kMem) ||
        n.kind == RtlMachineMode::kRegEqual || n.kind == RtlMachineMode::kRegNoConflict) {
      return false;
    }
  }
  const RtlExpr& rhs = s->SetSrc();
  if (rhs.op == RtlOp::kReg || rhs.op == RtlOp::kMem || rhs.children.empty()) return false;
  absl::btree_set<int> rhs_reads;
  CollectRegReads(rhs, &rhs_reads);
  for (int rr : rhs_reads) {
    if (rr >= 0 && rr < kMipsFirstPseudoRegister && mm.CallUsed(rr)) return false;
  }
  const RtlMachineMode dst_mode = s->SetDest().mode;
  bool direct_combinable = false;
  for (const RtlExpr& ch : rhs.children) {
    if (ch.op == RtlOp::kReg && ch.RegNo() == r && ch.mode == dst_mode) {
      direct_combinable = true;
      break;
    }
    if (ch.op == RtlOp::kReg && ch.mode == dst_mode && ch.RegNo() >= 0 &&
        ch.RegNo() < kMipsFirstPseudoRegister &&
        HasRegDeadNoteCovering(insn.pn.reg_notes, ch.RegNo(), mm)) {
      if (spill_reloaded_regs.contains(ch.RegNo())) continue;
      break;
    }
  }
  if (!direct_combinable) return false;
  const int m = static_cast<int>(core_to_orig_index.size());
  bool saw_call_after = false;
  for (int k = ci + 1; k < m; ++k) {
    const Insn& later = post_reload_block[static_cast<size_t>(core_to_orig_index[k])];
    if (later.kind == Insn::Kind::kCall) {
      saw_call_after = true;
      continue;
    }
    absl::btree_set<int> later_reads;
    CollectRegReads(later.pn.pattern, &later_reads);
    if (later_reads.contains(r) && saw_call_after) return false;
    absl::btree_set<int> later_fdefs, later_pdefs;
    CollectFullRegDefs(later.pn.pattern, &later_fdefs, &later_pdefs);
    if (later_fdefs.contains(r) && !later_reads.contains(r)) return true;
    bool later_is_full_def = later_fdefs.contains(r);
    if (!later_is_full_def && later_pdefs.contains(r)) {
      const RtlExpr* ls = SingleSetOf(later.pn.pattern);
      if (ls != nullptr && ls->SetDest().op == RtlOp::kSubreg && !ls->SetDest().children.empty() &&
          ls->SetDest().children[0].op == RtlOp::kReg && ls->SetDest().children[0].RegNo() == r &&
          mm.HardRegNRegs(r, ls->SetDest().children[0].mode) <=
              mm.HardRegNRegs(r, ls->SetDest().mode)) {
        later_is_full_def = true;
        absl::btree_set<int> lrhs;
        CollectRegReads(ls->SetSrc(), &lrhs);
        if (!lrhs.contains(r)) later_reads.erase(r);
      } else {
        return false;
      }
    }
    if (later_is_full_def) {
      if (!later_reads.contains(r) || HasRegDeadNoteCovering(later.pn.reg_notes, r, mm)) {
        return true;
      }
      continue;
    }
    if (later_reads.contains(r) && HasRegDeadNoteCovering(later.pn.reg_notes, r, mm)) {
      return true;
    }
  }
  return !live_at_end_s2.contains(r);
}

bool IsGeneralCombineRegsRmwSplitCandidate(
    absl::Span<const Insn> post_reload_block, absl::Span<const int> core_to_orig_index, int ci,
    int r, int birth_ci, int last_call_ci, bool is_unrenamed_hard_def,
    const PostReloadStackBounds& stack_bounds, const absl::btree_set<int>& live_at_end_s2,
    const absl::btree_set<int>& spill_reloaded_regs, const MachineModel& mm) {
  if (r < 2 || r >= kMipsFirstPseudoRegister || r == 28 || r == kMipsStackPointerRegno ||
      r == kMipsFramePointerRegno) {
    return false;
  }
  const Insn& insn = post_reload_block[static_cast<size_t>(core_to_orig_index[ci])];
  const RtlExpr* s = SingleSetOf(insn.pn.pattern);
  if (s == nullptr || s->SetDest().op != RtlOp::kReg || s->SetDest().RegNo() != r ||
      s->SetDest().flags.integrated || s->SetDest().flags.frame_related) {
    return false;
  }
  int effective_birth_ci = birth_ci;
  if (effective_birth_ci < 0 && is_unrenamed_hard_def && last_call_ci >= 0 && ci > last_call_ci &&
      mm.CallUsed(r)) {
    const Insn& call_insn =
        post_reload_block[static_cast<size_t>(core_to_orig_index[last_call_ci])];
    const RtlExpr* call_s = SingleSetOf(call_insn.pn.pattern);
    if (call_insn.kind == Insn::Kind::kCall && call_s != nullptr &&
        call_s->SetDest().op == RtlOp::kReg && call_s->SetDest().RegNo() == r) {
      const int r_span = std::max(std::max(1, mm.HardRegNRegs(r, call_s->SetDest().mode)),
                                  std::max(1, mm.HardRegNRegs(r, s->SetDest().mode)));
      bool redefined_between = false;
      for (int k = last_call_ci + 1; k < ci; ++k) {
        const Insn& mid = post_reload_block[static_cast<size_t>(core_to_orig_index[k])];
        if (mid.kind == Insn::Kind::kCall) {
          redefined_between = true;
          break;
        }
        absl::btree_set<int> fdefs, pdefs;
        CollectHardRegDefSpans(mid.pn.pattern, mm, &fdefs, &pdefs);
        for (int w = 0; w < r_span; ++w) {
          if (fdefs.contains(r + w) || pdefs.contains(r + w)) {
            redefined_between = true;
            break;
          }
        }
        if (redefined_between) break;
      }
      if (!redefined_between) effective_birth_ci = last_call_ci;
    }
  }
  if (effective_birth_ci < 0 || ci <= effective_birth_ci) return false;
  // If `r`'s current value was spilled to a stack spill slot before `ci` and
  // that slot is reloaded after `ci` without an intervening store, the spilled
  // pseudo is still live across `ci` and cannot carry `(REG_DEAD r)` at `ci`.
  {
    const int m_body = static_cast<int>(core_to_orig_index.size());
    for (int k = ci - 1; k > effective_birth_ci; --k) {
      const Insn& mid = post_reload_block[static_cast<size_t>(core_to_orig_index[k])];
      if (mid.kind == Insn::Kind::kCall) {
        if (mm.CallUsed(r)) break;
        continue;
      }
      const std::optional<StackSlotAccess> slot =
          TryParsePlainStackSlotMove(mid, stack_bounds.frame_pointer_needed);
      if (slot.has_value() && slot->is_store && slot->regno == r &&
          !stack_bounds.caller_save_slot_offsets.contains(slot->key.offset) &&
          slot->key.offset >= stack_bounds.min_valid_reload_spill_offset) {
        for (int j = ci + 1; j < m_body; ++j) {
          const std::optional<StackSlotAccess> later_slot = TryParsePlainStackSlotMove(
              post_reload_block[static_cast<size_t>(core_to_orig_index[j])],
              stack_bounds.frame_pointer_needed);
          if (!later_slot.has_value() || later_slot->key.base_regno != slot->key.base_regno ||
              later_slot->key.offset != slot->key.offset ||
              later_slot->key.mode != slot->key.mode) {
            continue;
          }
          if (!later_slot->is_store) return false;
          break;
        }
      }
      absl::btree_set<int> fdefs, pdefs;
      CollectHardRegDefSpans(mid.pn.pattern, mm, &fdefs, &pdefs);
      if (fdefs.contains(r) || pdefs.contains(r)) break;
    }
  }
  if (mm.CallUsed(r)) {
    for (int k = effective_birth_ci + 1; k < ci; ++k) {
      if (post_reload_block[static_cast<size_t>(core_to_orig_index[k])].kind == Insn::Kind::kCall) {
        return false;
      }
    }
  }
  for (const RtlRegNote& n : insn.pn.reg_notes) {
    if ((n.kind == RtlMachineMode::kRegEquiv && n.datum.op != RtlOp::kMem) ||
        n.kind == RtlMachineMode::kRegEqual || n.kind == RtlMachineMode::kRegNoConflict) {
      return false;
    }
  }
  const RtlExpr& rhs = s->SetSrc();
  if (rhs.op == RtlOp::kReg || rhs.op == RtlOp::kMem || rhs.children.empty()) return false;
  const Insn& birth_insn =
      post_reload_block[static_cast<size_t>(core_to_orig_index[effective_birth_ci])];
  const RtlExpr* birth_s = SingleSetOf(birth_insn.pn.pattern);
  if (birth_s != nullptr && birth_s->SetDest().op == RtlOp::kReg &&
      birth_s->SetDest().mode != s->SetDest().mode) {
    return false;
  }
  if (rhs.op == RtlOp::kIor && rhs.children.size() == 2 && rhs.children[1].op == RtlOp::kConstInt) {
    if (birth_s != nullptr &&
        ((birth_s->SetSrc().op == RtlOp::kConstInt && (birth_s->SetSrc().int_val & 0xffff) == 0) ||
         birth_s->SetSrc().op == RtlOp::kHigh)) {
      return false;
    }
  }
  if (birth_s != nullptr && birth_s->SetDest().op == RtlOp::kReg &&
      birth_s->SetSrc().op == RtlOp::kReg && birth_s->SetSrc().mode == birth_s->SetDest().mode &&
      !birth_s->SetSrc().IsArgPointerReg() &&
      !HasRegDeadNoteCovering(birth_insn.pn.reg_notes, birth_s->SetSrc().RegNo(), mm)) {
    const int copy_src = birth_s->SetSrc().RegNo();
    const int m_body = static_cast<int>(core_to_orig_index.size());
    bool src_live_after_birth = live_at_end_s2.contains(copy_src);
    for (int k = effective_birth_ci + 1; k < m_body; ++k) {
      const Insn& after = post_reload_block[static_cast<size_t>(core_to_orig_index[k])];
      if (after.kind == Insn::Kind::kCall) {
        if (mm.CallUsed(copy_src)) {
          src_live_after_birth = false;
          break;
        }
        continue;
      }
      absl::btree_set<int> after_reads;
      CollectRegReads(after.pn.pattern, &after_reads);
      if (after_reads.contains(copy_src)) {
        src_live_after_birth = true;
        break;
      }
      absl::btree_set<int> after_fdefs, after_pdefs;
      CollectFullRegDefs(after.pn.pattern, &after_fdefs, &after_pdefs);
      if (after_fdefs.contains(copy_src)) {
        src_live_after_birth = false;
        break;
      }
    }
    if (src_live_after_birth) return false;
  }
  const RtlMachineMode dst_mode = s->SetDest().mode;
  bool direct_combinable = false;
  for (const RtlExpr& ch : rhs.children) {
    if (ch.op == RtlOp::kReg && ch.RegNo() == r && ch.mode == dst_mode) {
      direct_combinable = true;
      break;
    }
    if (ch.op == RtlOp::kReg && ch.mode == dst_mode && ch.RegNo() >= 0 &&
        ch.RegNo() < kMipsFirstPseudoRegister &&
        HasRegDeadNoteCovering(insn.pn.reg_notes, ch.RegNo(), mm)) {
      if (spill_reloaded_regs.contains(ch.RegNo())) continue;
      break;
    }
  }
  if (!direct_combinable) return false;
  const bool is_bitwise_rmw = (rhs.op == RtlOp::kAnd || rhs.op == RtlOp::kIor);
  if (is_bitwise_rmw) {
    for (int k = effective_birth_ci + 1; k < ci; ++k) {
      const Insn& mid = post_reload_block[static_cast<size_t>(core_to_orig_index[k])];
      if (mid.kind == Insn::Kind::kCall) continue;
      const RtlExpr* ms = SingleSetOf(mid.pn.pattern);
      if (ms != nullptr && ms->SetDest().op == RtlOp::kReg && ms->SetDest().RegNo() == r &&
          (ms->SetSrc().op == RtlOp::kAnd || ms->SetSrc().op == RtlOp::kIor)) {
        return false;
      }
    }
  }
  const int m = static_cast<int>(core_to_orig_index.size());
  for (int k = ci + 1; k < m; ++k) {
    const Insn& later = post_reload_block[static_cast<size_t>(core_to_orig_index[k])];
    if (later.kind == Insn::Kind::kCall) {
      if (mm.CallUsed(r)) return true;
      continue;
    }
    absl::btree_set<int> later_reads;
    CollectRegReads(later.pn.pattern, &later_reads);
    absl::btree_set<int> later_fdefs, later_pdefs;
    CollectFullRegDefs(later.pn.pattern, &later_fdefs, &later_pdefs);
    bool later_is_full_def = later_fdefs.contains(r);
    if (!later_is_full_def && later_pdefs.contains(r)) {
      const RtlExpr* ls = SingleSetOf(later.pn.pattern);
      if (ls != nullptr && ls->SetDest().op == RtlOp::kSubreg && !ls->SetDest().children.empty() &&
          ls->SetDest().children[0].op == RtlOp::kReg && ls->SetDest().children[0].RegNo() == r &&
          mm.HardRegNRegs(r, ls->SetDest().children[0].mode) <=
              mm.HardRegNRegs(r, ls->SetDest().mode)) {
        later_is_full_def = true;
        absl::btree_set<int> lrhs;
        CollectRegReads(ls->SetSrc(), &lrhs);
        if (!lrhs.contains(r)) later_reads.erase(r);
      } else {
        return false;
      }
    }
    if (later_is_full_def) {
      if (!later_reads.contains(r)) return true;
      if (HasRegDeadNoteCovering(later.pn.reg_notes, r, mm)) return true;
      if (is_bitwise_rmw) {
        const RtlExpr* ls = SingleSetOf(later.pn.pattern);
        if (ls != nullptr && (ls->SetSrc().op == RtlOp::kAnd || ls->SetSrc().op == RtlOp::kIor)) {
          return false;
        }
      }
    }
  }
  return !live_at_end_s2.contains(r);
}

struct CombineRmwCandidate {
  RtlBasicBlock blk;
  absl::btree_set<size_t> split_orig_idxs;
};

std::vector<CombineRmwCandidate> EnumerateStage2CombineRmwCandidatesForBlock(
    const RtlBasicBlock& orig_blk, size_t b, const RegFacts& facts_s2, const MachineModel& mm,
    const PostReloadStackBounds& stack_bounds, const absl::btree_set<int>& live_at_end_s2,
    const absl::btree_set<size_t>& retracted_orig_idxs, const std::vector<int>* orig_inv = nullptr,
    size_t max_alts = kMaxStage2CombineRmwAlts) {
  std::vector<CombineRmwCandidate> out;
  out.push_back(CombineRmwCandidate{.blk = orig_blk});
  if (BlockHasSequenceInsn(orig_blk)) return out;
  const ParsedSchedRegion base_region = ParseBlockForSchedModel(orig_blk, b, Phase::kSched2);
  if (!base_region.valid || base_region.has_mid_block_loop_barrier ||
      base_region.sched_block.size() <= 1) {
    return out;
  }
  const PostReloadBodyBounds bounds = FindPostReloadBodyBounds(base_region.sched_block, b);
  if (bounds.epilogue_begin - bounds.prologue_end <= 1) return out;
  const absl::btree_set<int> excluded_prol =
      FindInterleavedPrologueSaveBodyIndices(base_region.sched_block, bounds, b, mm);

  std::vector<int> core_to_orig;
  for (int i = bounds.prologue_end; i < bounds.epilogue_begin; ++i) {
    if (!excluded_prol.contains(i - bounds.prologue_end)) {
      core_to_orig.push_back(i);
    }
  }
  if (core_to_orig.size() <= 1) return out;

  std::vector<int> post_call_sched_idxs;
  std::vector<int> call_used_sched_idxs;
  std::vector<int> callee_saved_sched_idxs;
  absl::btree_map<int, int> birth_ci;
  absl::btree_set<int> spill_reloaded_regs;
  int last_call_ci = -1;

  for (int ci = 0; ci < static_cast<int>(core_to_orig.size()); ++ci) {
    const int si = core_to_orig[static_cast<size_t>(ci)];
    const size_t orig_idx = base_region.sched_orig_indices[static_cast<size_t>(si)];
    const Insn& insn = base_region.sched_block[static_cast<size_t>(si)];
    if (insn.kind == Insn::Kind::kCall) {
      last_call_ci = ci;
      for (auto it = birth_ci.begin(); it != birth_ci.end();) {
        it = mm.CallUsed(it->first) ? birth_ci.erase(it) : std::next(it);
      }
      for (auto it = spill_reloaded_regs.begin(); it != spill_reloaded_regs.end();) {
        it = mm.CallUsed(*it) ? spill_reloaded_regs.erase(it) : std::next(it);
      }
      continue;
    }

    const RtlExpr* s = SingleSetOf(insn.pn.pattern);
    if (s != nullptr && s->SetDest().op == RtlOp::kReg &&
        s->SetDest().RegNo() < kMipsFirstPseudoRegister &&
        !retracted_orig_idxs.contains(orig_idx) &&
        !HasRegDeadNoteCovering(insn.pn.reg_notes, s->SetDest().RegNo(), mm)) {
      const int r = s->SetDest().RegNo();
      const auto bit = birth_ci.find(r);
      const int r_birth = (bit != birth_ci.end()) ? bit->second : -1;
      if (IsPostCallCombineRegsSplitCandidate(base_region.sched_block, core_to_orig, ci, r, r_birth,
                                              last_call_ci, live_at_end_s2, spill_reloaded_regs,
                                              mm)) {
        post_call_sched_idxs.push_back(si);
      } else if (IsGeneralCombineRegsRmwSplitCandidate(
                     base_region.sched_block, core_to_orig, ci, r, r_birth, last_call_ci,
                     /*is_unrenamed_hard_def=*/(r_birth < 0), stack_bounds, live_at_end_s2,
                     spill_reloaded_regs, mm)) {
        if (mm.CallUsed(r)) {
          call_used_sched_idxs.push_back(si);
        } else {
          callee_saved_sched_idxs.push_back(si);
        }
      }
    }

    // Track spill-reloaded input scratch regs so `combine_regs` operand scan skips them.
    const std::optional<StackSlotAccess> slot =
        TryParsePlainStackSlotMove(insn, stack_bounds.frame_pointer_needed);
    const bool is_spill_load = slot.has_value() && !slot->is_store && insn.pn.reg_notes.empty() &&
                               (stack_bounds.caller_save_slot_offsets.contains(slot->key.offset) ||
                                (stack_bounds.stack_slot_store_offsets.contains(slot->key.offset) &&
                                 slot->key.offset >= stack_bounds.min_valid_reload_spill_offset));

    absl::btree_set<int> reads, fdefs, pdefs;
    CollectRegReads(insn.pn.pattern, &reads);
    CollectHardRegDefSpans(insn.pn.pattern, mm, &fdefs, &pdefs);
    for (int d : fdefs) {
      if (is_spill_load && slot->regno == d) {
        spill_reloaded_regs.insert(d);
      } else {
        spill_reloaded_regs.erase(d);
      }
      if (!birth_ci.contains(d) || !reads.contains(d) ||
          HasRegDeadNoteCovering(insn.pn.reg_notes, d, mm)) {
        birth_ci[d] = ci;
      }
    }
    for (int d : pdefs) {
      spill_reloaded_regs.erase(d);
      if (!birth_ci.contains(d)) birth_ci[d] = ci;
    }
    for (const RtlRegNote& n : insn.pn.reg_notes) {
      if (n.kind == RtlMachineMode::kRegDead && n.datum.op == RtlOp::kReg && n.datum.RegNo() >= 0 &&
          n.datum.RegNo() < kMipsFirstPseudoRegister) {
        const int dr = n.datum.RegNo();
        const int nr = std::max(1, mm.HardRegNRegs(dr, n.datum.mode));
        for (int w = 0; w < nr; ++w) {
          if (!fdefs.contains(dr + w) && !pdefs.contains(dr + w)) {
            birth_ci.erase(dr + w);
            spill_reloaded_regs.erase(dr + w);
          }
        }
      }
    }
  }

  if (post_call_sched_idxs.empty() && call_used_sched_idxs.empty() &&
      callee_saved_sched_idxs.empty()) {
    return out;
  }

  std::vector<std::vector<int>> subsets;
  std::vector<int> ordered_all = post_call_sched_idxs;
  ordered_all.insert(ordered_all.end(), call_used_sched_idxs.begin(), call_used_sched_idxs.end());
  ordered_all.insert(ordered_all.end(), callee_saved_sched_idxs.begin(),
                     callee_saved_sched_idxs.end());
  auto push_combo = [&](const std::vector<int>& a, const std::vector<int>& b_vec) {
    std::vector<int> merged = a;
    merged.insert(merged.end(), b_vec.begin(), b_vec.end());
    subsets.push_back(std::move(merged));
  };
  if (ordered_all.size() > 1) subsets.push_back(ordered_all);
  if (!post_call_sched_idxs.empty()) subsets.push_back(post_call_sched_idxs);
  if (!call_used_sched_idxs.empty()) subsets.push_back(call_used_sched_idxs);
  if (!post_call_sched_idxs.empty() && !call_used_sched_idxs.empty() &&
      !callee_saved_sched_idxs.empty()) {
    push_combo(post_call_sched_idxs, callee_saved_sched_idxs);
    push_combo(call_used_sched_idxs, callee_saved_sched_idxs);
    push_combo(post_call_sched_idxs, call_used_sched_idxs);
  }
  if (!callee_saved_sched_idxs.empty() && callee_saved_sched_idxs.size() < ordered_all.size()) {
    subsets.push_back(callee_saved_sched_idxs);
  }
  for (int si : ordered_all) subsets.push_back({si});
  if (ordered_all.size() >= 2 && ordered_all.size() <= 8) {
    for (size_t i = 0; i < ordered_all.size() && subsets.size() < max_alts * 3; ++i) {
      for (size_t j = i + 1; j < ordered_all.size() && subsets.size() < max_alts * 3; ++j) {
        subsets.push_back({ordered_all[i], ordered_all[j]});
      }
    }
  }

  absl::btree_set<std::vector<std::string>> seen;
  seen.insert(orig_blk.instructions);
  for (const std::vector<int>& subset : subsets) {
    if (out.size() >= max_alts) break;
    std::vector<Insn> updated = base_region.sched_block;
    absl::btree_set<int> touched;
    absl::btree_set<size_t> split_orig;
    for (int si : subset) {
      const RtlExpr* s = SingleSetOf(updated[static_cast<size_t>(si)].pn.pattern);
      if (s == nullptr || s->SetDest().op != RtlOp::kReg) continue;
      if (HasRegDeadNoteCovering(updated[static_cast<size_t>(si)].pn.reg_notes,
                                 s->SetDest().RegNo(), mm)) {
        continue;
      }
      updated[static_cast<size_t>(si)].pn.reg_notes.push_back(RtlRegNote{
          .kind = RtlMachineMode::kRegDead,
          .list_op = RtlOp::kExprList,
          .datum = CombineRegsRmwDeadDatum(*s),
      });
      touched.insert(si);
      split_orig.insert(base_region.sched_orig_indices[static_cast<size_t>(si)]);
    }
    if (touched.empty()) continue;
    RtlBasicBlock cand_blk = orig_blk;
    CommitAttributedNotesToBlock(base_region, updated, touched, &cand_blk);
    if (seen.contains(cand_blk.instructions)) continue;
    if (!IsSched2AchievableFast(updated, orig_inv, b, facts_s2, mm, live_at_end_s2)) {
      continue;
    }
    seen.insert(cand_blk.instructions);
    out.push_back(CombineRmwCandidate{
        .blk = std::move(cand_blk),
        .split_orig_idxs = std::move(split_orig),
    });
  }
  return out;
}

// When a load `load_oid` was inverted past `(REG_DEAD base_r)` at `dead_oid`
// (`load_oid > dead_oid` in `base_block`, or `dead_oid` just received a
// back-transferred `(REG_DEAD base_r)`) and sits ahead of `dead_oid` in
// `*cand_perm`, its `REG_DEAD dst` consumer `cons_oid` may still sit after
// `dead_oid` in `*cand_seq` even though a valid `kSched2` preimage hoists both
// together before `dead_oid`. Hoists such consumers (and their `kSched2`
// ancestors) ahead of their blocking `dead_oid` when `dead_oid` is not an
// ancestor and `InvertBlockOrder` verifies exact `kSched2` replay without
// introducing an inverted `REG_DEAD`.
void HoistInvertedLoadConsumersBeforeAddrDeath(
    absl::Span<const Insn> base_block, const PostReloadBodyBounds& bounds,
    const absl::btree_set<int>& excluded_prol, const RegFacts& facts_s2, const MachineModel& mm,
    const absl::btree_set<int>& live_at_end, absl::Span<const AdjacentPair> reload_adj,
    const absl::btree_set<int>& back_transfer_targets,
    const absl::btree_set<int>& split_rmw_sched_ids, std::vector<int>* cand_perm,
    std::vector<Insn>* cand_seq) {
  if (cand_perm == nullptr || cand_seq == nullptr ||
      HasInvertedPureReaderRegDeadInBody(*cand_seq, bounds.prologue_end, bounds.epilogue_begin,
                                         mm)) {
    return;
  }
  const int n = static_cast<int>(base_block.size());
  if (static_cast<int>(cand_perm->size()) != n || static_cast<int>(cand_seq->size()) != n) {
    return;
  }
  std::vector<int> pos_in_cand(static_cast<size_t>(n), -1);
  for (int p = 0; p < n; ++p) {
    pos_in_cand[static_cast<size_t>((*cand_perm)[static_cast<size_t>(p)])] = p;
  }
  const DepGraph g_base = Analyze(base_block, facts_s2, mm, Phase::kSched2);
  // Exclude `pending_lists_length > 32` flush edges (`sched.c:1740`) and
  // interleaved prologue saves (`excluded_prol`) when computing true ancestor
  // cones so large blocks do not fabricate phantom blocking edges.
  DepGraph g_no_flush = sched_model::detail::AnalyzeWithoutPendingListFlushCap(base_block, facts_s2,
                                                                               mm, Phase::kSched2);
  if (!excluded_prol.empty()) {
    auto is_excl = [&](int idx) {
      return idx >= bounds.prologue_end && excluded_prol.contains(idx - bounds.prologue_end);
    };
    for (int v = 0; v < n; ++v) {
      if (is_excl(v)) {
        g_no_flush.log_links[static_cast<size_t>(v)].clear();
      } else {
        auto& links = g_no_flush.log_links[static_cast<size_t>(v)];
        links.erase(std::remove_if(links.begin(), links.end(),
                                   [&](const Link& l) { return is_excl(l.target); }),
                    links.end());
      }
    }
  }
  struct ConsumerHoist {
    int cons_oid = -1;
    int blocking_dead_oid = -1;
    absl::btree_set<int> anc;
  };
  std::vector<ConsumerHoist> entries;
  for (int cons_oid = bounds.prologue_end; cons_oid < bounds.epilogue_begin; ++cons_oid) {
    const int cons_pos = pos_in_cand[static_cast<size_t>(cons_oid)];
    if (cons_pos < bounds.prologue_end || cons_pos >= bounds.epilogue_begin) continue;
    const InsnRegReadDefDeaths sinfo =
        CollectInsnRegReadDefDeaths((*cand_seq)[static_cast<size_t>(cons_pos)], mm);
    for (int r : sinfo.deaths) {
      int load_pos = -1;
      for (int q = cons_pos - 1; q >= bounds.prologue_end; --q) {
        const Insn& qi = (*cand_seq)[static_cast<size_t>(q)];
        if (qi.kind == Insn::Kind::kCall || qi.kind == Insn::Kind::kJump) break;
        const InsnRegReadDefDeaths qinfo = CollectInsnRegReadDefDeaths(qi, mm);
        if (qinfo.defs.contains(r)) {
          load_pos = q;
          break;
        }
      }
      if (load_pos < 0) continue;
      const int load_oid = (*cand_perm)[static_cast<size_t>(load_pos)];
      const RtlExpr& lpat = base_block[static_cast<size_t>(load_oid)].pn.pattern;
      if (!lpat.IsSet() || lpat.children.size() != 2 || lpat.SetSrc().op != RtlOp::kMem ||
          lpat.SetSrc().children.empty() || lpat.SetSrc().flags.volatil) {
        continue;
      }
      absl::btree_set<int> addr_regs;
      CollectRegReads(lpat.SetSrc().children[0], &addr_regs);
      int blocking_dead_pos = -1;
      int blocking_dead_oid = -1;
      for (int q = load_pos + 1; q < cons_pos; ++q) {
        const int q_oid = (*cand_perm)[static_cast<size_t>(q)];
        const bool eligible_split_rmw = split_rmw_sched_ids.contains(cons_oid) && q_oid < cons_oid;
        if (q_oid >= load_oid && !back_transfer_targets.contains(q_oid) && !eligible_split_rmw) {
          continue;
        }
        const InsnRegReadDefDeaths qinfo =
            CollectInsnRegReadDefDeaths((*cand_seq)[static_cast<size_t>(q)], mm);
        for (int ar : addr_regs) {
          if (qinfo.deaths.contains(ar)) {
            blocking_dead_pos = q;
            blocking_dead_oid = q_oid;
            break;
          }
        }
        if (blocking_dead_pos >= 0) break;
      }
      if (blocking_dead_pos < 0) continue;
      absl::btree_set<int> anc;
      std::vector<int> work = {cons_oid};
      anc.insert(cons_oid);
      bool blocked = false;
      while (!work.empty()) {
        const int cur = work.back();
        work.pop_back();
        for (const Link& lk : g_no_flush.log_links[static_cast<size_t>(cur)]) {
          const int p = lk.target;
          if (p < bounds.prologue_end || p >= bounds.epilogue_begin) continue;
          if (p == blocking_dead_oid) {
            blocked = true;
            break;
          }
          if (anc.insert(p).second) work.push_back(p);
        }
        if (blocked) break;
      }
      if (!blocked) {
        entries.push_back(ConsumerHoist{
            .cons_oid = cons_oid,
            .blocking_dead_oid = blocking_dead_oid,
            .anc = std::move(anc),
        });
      }
    }
  }
  if (entries.empty()) return;

  // Compute exact `kSched2` instruction priorities (`sched.c:2166-2260`) once so
  // LUID-closure hoisting can preserve `LUID(u) < LUID(cons_oid)` for earlier
  // lower/equal-priority peers `u < cons_oid` without overtaking `blocking_dead_oid`.
  std::vector<int> insn_pri(static_cast<size_t>(n), -1);
  {
    const ScheduleResult sr =
        Schedule(base_block, g_base, facts_s2, mm, Phase::kSched2, live_at_end);
    for (const StepTrace& st : sr.trace) {
      for (size_t k = 0; k < st.ready_before_select.size() && k < st.priorities.size(); ++k) {
        const int idx = st.ready_before_select[k];
        if (idx >= 0 && idx < n && insn_pri[static_cast<size_t>(idx)] < 0) {
          insn_pri[static_cast<size_t>(idx)] = st.priorities[k];
        }
      }
    }
  }
  auto collect_unblocked_anc = [&](int start_oid, int forbid_oid,
                                   absl::btree_set<int>* out_anc) -> bool {
    out_anc->clear();
    std::vector<int> work = {start_oid};
    out_anc->insert(start_oid);
    while (!work.empty()) {
      const int cur = work.back();
      work.pop_back();
      const Insn& ci = base_block[static_cast<size_t>(cur)];
      if (ci.kind == Insn::Kind::kCall || ci.kind == Insn::Kind::kJump) return false;
      for (const Link& lk : g_no_flush.log_links[static_cast<size_t>(cur)]) {
        const int p = lk.target;
        if (p < bounds.prologue_end || p >= bounds.epilogue_begin) continue;
        if (p == forbid_oid) return false;
        if (out_anc->insert(p).second) work.push_back(p);
      }
    }
    return true;
  };

  struct HoistAttempt {
    size_t achieved = 0;
    std::vector<int> perm;
    std::vector<Insn> seq;
  };
  auto try_hoist_subset = [&](const std::vector<int>& cur_perm,
                              const std::vector<size_t>& subset) -> HoistAttempt {
    HoistAttempt best;
    std::vector<int> cur_pos(static_cast<size_t>(n), -1);
    for (int p = 0; p < n; ++p) cur_pos[static_cast<size_t>(cur_perm[static_cast<size_t>(p)])] = p;
    for (int luid_mode = 0; luid_mode < 3; ++luid_mode) {
      absl::btree_map<int, int> min_dead_pos_for_oid;
      for (size_t idx : subset) {
        const ConsumerHoist& e = entries[idx];
        const int d_pos = cur_pos[static_cast<size_t>(e.blocking_dead_oid)];
        const int c_pos = cur_pos[static_cast<size_t>(e.cons_oid)];
        if (c_pos < d_pos) continue;
        auto add_oid = [&](int a) {
          if (cur_pos[static_cast<size_t>(a)] > d_pos) {
            auto [it, inserted] = min_dead_pos_for_oid.emplace(a, d_pos);
            if (!inserted) it->second = std::min(it->second, d_pos);
          }
        };
        for (int a : e.anc) add_oid(a);
        if (luid_mode > 0) {
          const int d_pri = insn_pri[static_cast<size_t>(e.blocking_dead_oid)];
          const int c_pri = insn_pri[static_cast<size_t>(e.cons_oid)];
          for (int u = bounds.prologue_end; u < e.cons_oid; ++u) {
            const int u_pos = cur_pos[static_cast<size_t>(u)];
            if (u_pos <= d_pos || u_pos >= c_pos) continue;
            const int u_pri = insn_pri[static_cast<size_t>(u)];
            const bool pri_ok = (luid_mode == 1) ? (u_pri >= 0 && d_pri >= 0 && u_pri < d_pri)
                                                 : (u_pri >= 0 && c_pri >= 0 && u_pri <= c_pri);
            if (!pri_ok) continue;
            absl::btree_set<int> u_anc;
            if (collect_unblocked_anc(u, e.blocking_dead_oid, &u_anc)) {
              for (int a : u_anc) add_oid(a);
            }
          }
        }
      }
      if (min_dead_pos_for_oid.empty()) continue;
      absl::btree_map<int, std::vector<int>> buckets;
      for (int p = 0; p < n; ++p) {
        const int oid = cur_perm[static_cast<size_t>(p)];
        if (const auto it = min_dead_pos_for_oid.find(oid); it != min_dead_pos_for_oid.end()) {
          buckets[it->second].push_back(oid);
        }
      }
      std::vector<int> pref;
      pref.reserve(static_cast<size_t>(n));
      for (int p = 0; p < n; ++p) {
        if (const auto bit = buckets.find(p); bit != buckets.end()) {
          pref.insert(pref.end(), bit->second.begin(), bit->second.end());
        }
        const int oid = cur_perm[static_cast<size_t>(p)];
        if (!min_dead_pos_for_oid.contains(oid)) pref.push_back(oid);
      }
      if (static_cast<int>(pref.size()) != n) continue;
      for (bool use_adj : {true, false}) {
        const absl::Span<const AdjacentPair> adj =
            use_adj ? reload_adj : absl::Span<const AdjacentPair>{};
        const std::optional<std::vector<int>> hoisted =
            InvertBlockOrder(base_block, facts_s2, mm, Phase::kSched2, live_at_end, pref, adj);
        if (!hoisted.has_value() || static_cast<int>(hoisted->size()) != n) continue;
        std::vector<Insn> hoisted_seq;
        hoisted_seq.reserve(static_cast<size_t>(n));
        std::vector<int> hpos(static_cast<size_t>(n), -1);
        for (int p = 0; p < n; ++p) {
          const int oid = (*hoisted)[static_cast<size_t>(p)];
          hpos[static_cast<size_t>(oid)] = p;
          Insn insn = base_block[static_cast<size_t>(oid)];
          insn.luid = p;
          hoisted_seq.push_back(std::move(insn));
        }
        if (HasInvertedPureReaderRegDeadInBody(hoisted_seq, bounds.prologue_end,
                                               bounds.epilogue_begin, mm)) {
          continue;
        }
        size_t achieved = 0;
        for (size_t idx : subset) {
          if (hpos[static_cast<size_t>(entries[idx].cons_oid)] <
              hpos[static_cast<size_t>(entries[idx].blocking_dead_oid)]) {
            ++achieved;
          }
        }
        if (achieved > best.achieved) {
          best.achieved = achieved;
          best.perm = *hoisted;
          best.seq = std::move(hoisted_seq);
          if (achieved == subset.size()) return best;
        }
      }
    }
    return best;
  };

  std::vector<size_t> all_indices(entries.size());
  std::iota(all_indices.begin(), all_indices.end(), 0);
  HoistAttempt all_try = try_hoist_subset(*cand_perm, all_indices);
  if (all_try.achieved == entries.size()) {
    *cand_perm = std::move(all_try.perm);
    *cand_seq = std::move(all_try.seq);
    return;
  }
  std::vector<size_t> active;
  if (all_try.achieved > 0) {
    *cand_perm = std::move(all_try.perm);
    *cand_seq = std::move(all_try.seq);
    std::vector<int> hpos(static_cast<size_t>(n), -1);
    for (int p = 0; p < n; ++p) hpos[static_cast<size_t>((*cand_perm)[static_cast<size_t>(p)])] = p;
    for (size_t idx = 0; idx < entries.size(); ++idx) {
      if (hpos[static_cast<size_t>(entries[idx].cons_oid)] <
          hpos[static_cast<size_t>(entries[idx].blocking_dead_oid)]) {
        active.push_back(idx);
      }
    }
  }
  if (entries.size() > 1) {
    for (size_t idx = 0; idx < entries.size(); ++idx) {
      if (std::find(active.begin(), active.end(), idx) != active.end()) continue;
      std::vector<size_t> trial = active;
      trial.push_back(idx);
      HoistAttempt step = try_hoist_subset(*cand_perm, trial);
      if (step.achieved == trial.size()) {
        *cand_perm = std::move(step.perm);
        *cand_seq = std::move(step.seq);
        active.push_back(idx);
      }
    }
  }
}

void ApplyStage2SplitRmwObstructedMemEquivForCfg(
    RtlControlFlowGraph* cfg, const CompilationProfile& profile,
    const absl::btree_map<size_t, absl::btree_set<size_t>>& split_rmw_orig_idxs) {
  if (cfg == nullptr || split_rmw_orig_idxs.empty()) return;
  const MachineModel mm = MachineModel::FromProfile(profile);
  const RtlControlFlowGraph live_cfg = BuildPostReloadLiveCfg(*cfg, profile);
  const RegFacts facts_s2 = RegFacts::FromCfg(live_cfg, profile, Phase::kSched2);
  const PostReloadStackBounds stack_bounds = ComputePostReloadStackBounds(*cfg, mm, &live_cfg);

  for (const auto& [b, orig_set] : split_rmw_orig_idxs) {
    if (orig_set.empty() || b >= cfg->rpo_blocks.size() ||
        BlockHasSequenceInsn(cfg->rpo_blocks[b])) {
      continue;
    }
    const ParsedSchedRegion reg = ParseBlockForSchedModel(cfg->rpo_blocks[b], b, Phase::kSched2);
    if (!reg.valid || reg.has_mid_block_loop_barrier || reg.sched_block.size() <= 1) continue;
    const PostReloadBodyBounds bounds = FindPostReloadBodyBounds(reg.sched_block, b);
    if (bounds.epilogue_begin - bounds.prologue_end <= 1) continue;
    const absl::btree_set<int> excluded_prol =
        FindInterleavedPrologueSaveBodyIndices(reg.sched_block, bounds, b, mm);
    const absl::btree_set<int> live_at_end = CollectLiveAtEndForBlock(live_cfg, b);
    absl::btree_set<int> split_sched_ids;
    for (int si = 0; si < static_cast<int>(reg.sched_orig_indices.size()); ++si) {
      if (orig_set.contains(reg.sched_orig_indices[static_cast<size_t>(si)])) {
        split_sched_ids.insert(si);
      }
    }
    if (split_sched_ids.empty()) continue;
    const std::vector<AdjacentPair> reload_adj =
        CollectStage2ReloadAdjacent(reg.sched_block, mm, stack_bounds);
    std::vector<int> cand_perm(reg.sched_block.size());
    std::iota(cand_perm.begin(), cand_perm.end(), 0);
    if (auto inv = InvertBlockOrder(reg.sched_block, facts_s2, mm, Phase::kSched2, live_at_end, {},
                                    reload_adj);
        inv.has_value() && inv->size() == reg.sched_block.size()) {
      cand_perm = std::move(*inv);
    }
    auto build_seq = [&](absl::Span<const int> perm) {
      std::vector<Insn> seq;
      seq.reserve(perm.size());
      for (int p = 0; p < static_cast<int>(perm.size()); ++p) {
        Insn insn = reg.sched_block[static_cast<size_t>(perm[static_cast<size_t>(p)])];
        insn.luid = p;
        seq.push_back(std::move(insn));
      }
      return seq;
    };
    std::vector<Insn> cand_seq = build_seq(cand_perm);
    if (HasInvertedPureReaderRegDeadInBody(cand_seq, bounds.prologue_end, bounds.epilogue_begin,
                                           mm)) {
      bool resolved = false;
      for (const InvertedRegDeadSeedMode seed_mode :
           {InvertedRegDeadSeedMode::kHoistEarliest, InvertedRegDeadSeedMode::kPullBeforeDead,
            InvertedRegDeadSeedMode::kDeferAfterReaders}) {
        const std::optional<std::vector<int>> seed_pref = BuildInvertedRegDeadSeedOrderInBase(
            reg.sched_block, bounds.prologue_end, bounds.epilogue_begin, facts_s2, mm, seed_mode,
            excluded_prol);
        if (!seed_pref.has_value()) continue;
        for (bool use_adj : {true, false}) {
          const absl::Span<const AdjacentPair> adj =
              use_adj ? absl::MakeConstSpan(reload_adj) : absl::Span<const AdjacentPair>{};
          const std::optional<std::vector<int>> seed_cand = InvertBlockOrder(
              reg.sched_block, facts_s2, mm, Phase::kSched2, live_at_end, *seed_pref, adj);
          if (!seed_cand.has_value() || seed_cand->size() != reg.sched_block.size()) continue;
          std::vector<Insn> seed_seq = build_seq(*seed_cand);
          if (!HasInvertedPureReaderRegDeadInBody(seed_seq, bounds.prologue_end,
                                                  bounds.epilogue_begin, mm)) {
            cand_perm = *seed_cand;
            cand_seq = std::move(seed_seq);
            resolved = true;
            break;
          }
        }
        if (resolved) break;
      }
    }
    HoistInvertedLoadConsumersBeforeAddrDeath(
        reg.sched_block, bounds, excluded_prol, facts_s2, mm, live_at_end, reload_adj,
        /*back_transfer_targets=*/{}, split_sched_ids, &cand_perm, &cand_seq);
    const std::vector<Stage0MemEquivAddition> adds = CollectSched2ObstructedMemRegEquivAdditions(
        reg.sched_block, cand_seq, cand_perm, bounds.prologue_end, bounds.epilogue_begin,
        live_at_end, facts_s2, mm, stack_bounds, excluded_prol, split_sched_ids);
    if (adds.empty()) continue;
    std::vector<Insn> updated = reg.sched_block;
    absl::btree_set<int> touched;
    for (const Stage0MemEquivAddition& add : adds) {
      auto& notes = updated[static_cast<size_t>(add.target_sched_idx)].pn.reg_notes;
      notes.insert(notes.begin(), add.note);
      touched.insert(add.target_sched_idx);
    }
    if (!touched.empty()) {
      CommitAttributedNotesToBlock(reg, updated, touched, &cfg->rpo_blocks[b]);
    }
  }
}

// ============================================================================
// 5. S2AL & Stage 0 Volatile Base: Erased `/u`, `/s`, and `/v` memory flags.
// ============================================================================

template <typename Fn>
void ForEachStmtInPattern(const RtlExpr& pat, Fn&& fn) {
  if (pat.op == RtlOp::kParallel) {
    for (const RtlExpr& ch : pat.children) fn(ch);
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
  for (const RtlExpr& ch : node.children) ForEachMemInExpr(ch, fn);
}

template <typename Fn>
void ForEachMemInExprMut(RtlExpr* node, Fn&& fn) {
  if (node->op == RtlOp::kMem) {
    fn(node);
    return;
  }
  for (RtlExpr& ch : node->children) ForEachMemInExprMut(&ch, fn);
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
    kStructPtrZeroOffset,
  };
  Kind kind = Kind::kReadOnlySymbol;
  bool is_volatile = false;
  std::vector<MemAliasFlagEdit> edits;
};

bool MarkVolatileMemsOnBasesInExpr(RtlExpr* expr, const absl::btree_set<int>& bases) {
  bool changed = false;
  ForEachMemInExprMut(expr, [&](RtlExpr* mem) {
    if (mem->children.empty() || mem->flags.volatil) return;
    int base = -1;
    int64_t off = 0;
    if (ExtractBasePlusConst(mem->children[0], &base, &off) && bases.contains(base)) {
      mem->flags.volatil = true;
      mem->flags.unchanging = false;
      changed = true;
    }
  });
  return changed;
}

bool StripRegEquivOnVolatileBases(std::vector<RtlRegNote>* reg_notes,
                                  const absl::btree_set<int>& bases) {
  bool changed = false;
  reg_notes->erase(std::remove_if(reg_notes->begin(), reg_notes->end(),
                                  [&](const RtlRegNote& n) {
                                    if (n.kind != RtlMachineMode::kRegEquiv ||
                                        n.datum.op != RtlOp::kMem || n.datum.children.empty()) {
                                      return false;
                                    }
                                    int base = -1;
                                    int64_t off = 0;
                                    if (ExtractBasePlusConst(n.datum.children[0], &base, &off) &&
                                        bases.contains(base)) {
                                      changed = true;
                                      return true;
                                    }
                                    return false;
                                  }),
                   reg_notes->end());
  return changed;
}

bool StripSequenceSubInsnVolatileEquivNotes(RtlExpr* expr, const absl::btree_set<int>& bases) {
  bool changed = false;
  if (expr->op == RtlOp::kExprList && expr->mode == RtlMachineMode::kRegEquiv &&
      expr->children.size() == 2 && expr->children[0].op == RtlOp::kMem &&
      !expr->children[0].children.empty()) {
    int base = -1;
    int64_t off = 0;
    if (ExtractBasePlusConst(expr->children[0].children[0], &base, &off) && bases.contains(base)) {
      *expr = std::move(expr->children[1]);
      return true;
    }
  }
  for (RtlExpr& ch : expr->children) {
    if (StripSequenceSubInsnVolatileEquivNotes(&ch, bases)) changed = true;
  }
  return changed;
}

void PropagateVolatileMemBasesAcrossCfg(RtlControlFlowGraph* cfg,
                                        const absl::btree_set<int>& bases) {
  if (bases.empty()) return;
  for (RtlBasicBlock& blk : cfg->rpo_blocks) {
    bool blk_changed = false;
    for (std::string& raw : blk.instructions) {
      auto parsed = ParsePatternAndNotes(raw);
      if (!parsed.ok()) continue;
      bool ch = MarkVolatileMemsOnBasesInExpr(&parsed->pattern, bases);
      ch |= StripRegEquivOnVolatileBases(&parsed->reg_notes, bases);
      if (parsed->pattern.op == RtlOp::kSequence) {
        ch |= StripSequenceSubInsnVolatileEquivNotes(&parsed->pattern, bases);
      }
      if (ch) {
        raw = parsed->ToGccPrintRtlString();
        blk_changed = true;
      }
    }
    if (blk_changed) SyncBlockPreservingCallFusage(&blk);
  }
  if (cfg->sideband.epilogue_delay_pattern.has_value() &&
      !cfg->sideband.epilogue_delay_pattern->empty()) {
    if (auto ep = ParsePatternAndNotes(*cfg->sideband.epilogue_delay_pattern); ep.ok()) {
      bool ch = MarkVolatileMemsOnBasesInExpr(&ep->pattern, bases);
      ch |= StripRegEquivOnVolatileBases(&ep->reg_notes, bases);
      if (ch) cfg->sideband.epilogue_delay_pattern = ep->ToGccPrintRtlString();
    }
  }
}

std::vector<MemAliasGroup> CollectErasedMemAliasGroupsForBlock(
    absl::Span<const Insn> sched_block, const PostReloadBodyBounds& bounds,
    const absl::btree_set<int>& excluded_prologue_body_indices,
    const PostReloadStackBounds& stack_bounds, const CfgReadOnlySymbolInfo& ro_syms,
    const SymOriginMap& entry_sym_origins, const MachineModel& mm) {
  const int n = static_cast<int>(sched_block.size());
  const bool fp_needed = stack_bounds.valid && stack_bounds.frame_pointer_needed;
  auto is_general_ptr_reg = [&](int r) {
    return (r >= 2 && r <= 25) || (r == kMipsFramePointerRegno && !fp_needed);
  };

  absl::btree_map<std::string, std::vector<MemAliasFlagEdit>> sym_edits;
  absl::btree_map<int, int> reg_ver;
  absl::btree_map<int, absl::btree_set<std::pair<int, int>>> ptr_bases;
  absl::btree_map<std::pair<int, int>, std::vector<MemAliasFlagEdit>> ptr_ro_reads;
  absl::btree_map<std::pair<int, int>, absl::btree_set<std::pair<int, int>>> ptr_key_origins;
  absl::btree_set<std::pair<int, int>> ptr_written_vers;
  absl::btree_set<std::pair<int, int>> ptr_has_nonzero_off;
  absl::btree_map<std::pair<int, int>, std::vector<MemAliasFlagEdit>> ptr_agg_edits;
  absl::btree_map<std::pair<int, int>, std::vector<MemAliasFlagEdit>> ptr_zero_off_edits;
  absl::btree_set<std::pair<int, int>> ptr_zero_off_volatile;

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
    if (mem.op != RtlOp::kMem || mem.children.empty()) return;
    const bool is_vol = mem.flags.volatil;
    const RtlExpr& addr = mem.children[0];
    std::string sym;
    bool sym_agg = false;
    if (!is_vol && !is_write && ResolveUniqueStaticSymbolFromAddr(addr, origins, &sym, &sym_agg) &&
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
    if (is_frame_base && stack_bounds.valid && mem.mode != RtlMachineMode::kQi) {
      const bool in_local_area = off >= stack_bounds.starting_frame_offset &&
                                 (stack_bounds.frame_size <= 0 || off < stack_bounds.frame_size) &&
                                 (stack_bounds.callee_saved_area_offset < 0 ||
                                  off < stack_bounds.callee_saved_area_offset) &&
                                 !stack_bounds.caller_save_slot_offsets.contains(off);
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
    } else if (!is_vol) {
      const bool want_s = (off != 0 && mem.mode != RtlMachineMode::kQi);
      if (!mem.flags.unchanging || (want_s && !mem.flags.in_struct)) {
        ptr_ro_reads[key].push_back({si, false, want_s, true});
        const auto base_origins = get_ptr_bases(base);
        ptr_key_origins[key].insert(base_origins.begin(), base_origins.end());
      }
    }
    if (mem.mode != RtlMachineMode::kQi) {
      if (off != 0) {
        ptr_has_nonzero_off.insert(key);
        if (!mem.flags.in_struct) {
          ptr_agg_edits[key].push_back({si, is_write, true, false});
        }
      } else if (!mem.flags.in_struct) {
        ptr_zero_off_edits[key].push_back({si, is_write, true, false});
        if (is_vol) ptr_zero_off_volatile.insert(key);
      }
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
  for (bool want_vol : {false, true}) {
    for (auto& [key, edits] : ptr_zero_off_edits) {
      if (edits.empty() || !ptr_has_nonzero_off.contains(key)) continue;
      const bool is_vol = ptr_zero_off_volatile.contains(key);
      if (is_vol != want_vol) continue;
      groups.push_back({.kind = MemAliasGroup::Kind::kStructPtrZeroOffset,
                        .is_volatile = is_vol,
                        .edits = std::move(edits)});
    }
  }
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
                              const PostReloadStackBounds& stack_bounds, std::vector<Insn>* block,
                              absl::btree_set<int>* touched_out,
                              bool* reg_equiv_flags_changed_out = nullptr) {
  Insn* insn = &(*block)[static_cast<size_t>(edit.sched_idx)];
  auto mark_mem = [&](RtlExpr* mem) {
    if (mem->op != RtlOp::kMem) return;
    if (edit.set_in_struct) mem->flags.in_struct = true;
    if (edit.set_unchanging && !mem->flags.volatil) mem->flags.unchanging = true;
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

  if (insn->pn.pattern.op != RtlOp::kSet || insn->pn.pattern.children.size() != 2) return;
  const RtlExpr& ref_mem = edit.is_write ? insn->pn.pattern.SetDest() : insn->pn.pattern.SetSrc();
  if (ref_mem.op != RtlOp::kMem || ref_mem.children.empty()) return;
  const int lo = edit.is_write ? 0 : edit.sched_idx;
  const int hi = edit.is_write ? edit.sched_idx : edit.sched_idx + 1;
  for (int k = lo; k < hi; ++k) {
    bool synced = false;
    for (RtlRegNote& note : (*block)[static_cast<size_t>(k)].pn.reg_notes) {
      if (note.kind == RtlMachineMode::kRegEquiv &&
          SameMemSlotIgnoringRegNamesBounds(note.datum, ref_mem, stack_bounds) &&
          (note.datum.flags.in_struct != ref_mem.flags.in_struct ||
           note.datum.flags.unchanging != ref_mem.flags.unchanging)) {
        note.datum.flags.in_struct = ref_mem.flags.in_struct;
        note.datum.flags.unchanging = ref_mem.flags.unchanging;
        synced = true;
      }
    }
    if (synced) {
      if (touched_out != nullptr) touched_out->insert(k);
      if (reg_equiv_flags_changed_out != nullptr) *reg_equiv_flags_changed_out = true;
    }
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

// Pure syntactic `sched.c:762-882` pruning filter (zero `kSched1` projection):
// keeps a candidate `MemAliasGroup` iff its `/u` or `/s` flags can change at
// least one `true_dependence`/`anti_dependence`/`output_dependence` edge (i.e.
// a store or call is present for `/u`, or an opposing non-`/s` access with at
// least one store is present for `/s`) or changes a `REG_EQUIV (mem ...)` flag.
bool CanMemAliasGroupAffectSchedDeps(absl::Span<const Insn> block, const MemAliasGroup& group,
                                     const PostReloadStackBounds& stack_bounds) {
  bool has_call = false;
  bool has_non_unchanging_store = false;
  absl::btree_set<int> non_struct_stores;
  absl::btree_set<int> non_struct_unchanging_stores;
  absl::btree_set<int> non_struct_reads;
  for (int si = 0; si < static_cast<int>(block.size()); ++si) {
    const Insn& insn = block[static_cast<size_t>(si)];
    if (insn.kind == Insn::Kind::kCall) {
      has_call = true;
      continue;
    }
    ForEachStmtInPattern(insn.pn.pattern, [&](const RtlExpr& stmt) {
      if (stmt.op == RtlOp::kSet && stmt.children.size() == 2 && stmt.SetDest().op == RtlOp::kMem) {
        const RtlExpr& m = stmt.SetDest();
        if (!m.flags.unchanging) has_non_unchanging_store = true;
        if (!m.flags.in_struct) {
          non_struct_stores.insert(si);
          if (m.flags.unchanging) non_struct_unchanging_stores.insert(si);
        }
        ForEachMemInExpr(stmt.SetSrc(), [&](const RtlExpr& rm) {
          if (!rm.flags.in_struct) non_struct_reads.insert(si);
        });
      } else {
        ForEachMemInExpr(stmt, [&](const RtlExpr& rm) {
          if (!rm.flags.in_struct) non_struct_reads.insert(si);
        });
      }
    });
  }
  for (const MemAliasFlagEdit& ed : group.edits) {
    bool has_non_unchanging_mem = false;
    ForEachStmtInPattern(
        block[static_cast<size_t>(ed.sched_idx)].pn.pattern, [&](const RtlExpr& stmt) {
          const RtlExpr& target = (stmt.op == RtlOp::kSet && stmt.children.size() == 2)
                                      ? (ed.is_write ? stmt.SetDest() : stmt.SetSrc())
                                      : stmt;
          ForEachMemInExpr(target, [&](const RtlExpr& rm) {
            if (!rm.flags.unchanging) has_non_unchanging_mem = true;
          });
        });
    if (ed.set_unchanging && has_non_unchanging_mem && (has_call || has_non_unchanging_store)) {
      return true;
    }
    if (ed.set_in_struct) {
      if (ed.is_write) {
        for (int other : non_struct_reads) {
          if (other != ed.sched_idx) return true;
        }
        for (int other : non_struct_stores) {
          if (other != ed.sched_idx) return true;
        }
      } else {
        const auto& relevant_stores =
            has_non_unchanging_mem ? non_struct_stores : non_struct_unchanging_stores;
        for (int other : relevant_stores) {
          if (other != ed.sched_idx) return true;
        }
      }
    }
  }
  // Pure-load blocks with no aliasing stores/calls cannot change any `kSched1`
  // or `kSched2` dependence edge (`sched.c:762-882`).
  (void)stack_bounds;
  return false;
}

std::vector<RtlBasicBlock> EnumerateStage2MemAliasCandidatesForBlock(
    const RtlBasicBlock& orig_blk, size_t b, const RegFacts& facts_s2, const MachineModel& mm,
    const PostReloadStackBounds& stack_bounds, const CfgReadOnlySymbolInfo& ro_syms,
    const absl::btree_set<int>& live_at_end_s2, const std::vector<int>* orig_inv = nullptr,
    size_t max_alts = kMaxStage2MemAliasAlts) {
  std::vector<RtlBasicBlock> out = {orig_blk};
  if (BlockHasSequenceInsn(orig_blk)) return out;
  const ParsedSchedRegion base_region = ParseBlockForSchedModel(orig_blk, b, Phase::kSched2);
  if (!base_region.valid || base_region.has_mid_block_loop_barrier ||
      base_region.sched_block.size() <= 1) {
    return out;
  }
  const PostReloadBodyBounds bounds = FindPostReloadBodyBounds(base_region.sched_block, b);
  if (bounds.epilogue_begin - bounds.prologue_end <= 1) return out;
  const absl::btree_set<int> excluded_prol =
      FindInterleavedPrologueSaveBodyIndices(base_region.sched_block, bounds, b, mm);
  const SymOriginMap empty_origins;
  const SymOriginMap& entry_origins =
      (b < ro_syms.entry_sym_origins.size()) ? ro_syms.entry_sym_origins[b] : empty_origins;
  const std::vector<MemAliasGroup> raw_groups = CollectErasedMemAliasGroupsForBlock(
      base_region.sched_block, bounds, excluded_prol, stack_bounds, ro_syms, entry_origins, mm);
  std::vector<MemAliasGroup> groups;
  for (const MemAliasGroup& g : raw_groups) {
    if (CanMemAliasGroupAffectSchedDeps(base_region.sched_block, g, stack_bounds)) {
      groups.push_back(g);
    }
  }
  if (groups.empty()) return out;

  const size_t g_count = groups.size();
  std::vector<size_t> zero_off_indices;
  for (size_t i = 0; i < g_count; ++i) {
    if (groups[i].kind == MemAliasGroup::Kind::kStructPtrZeroOffset) {
      zero_off_indices.push_back(i);
    }
  }
  const size_t non_zero_count = g_count - zero_off_indices.size();

  std::vector<std::vector<bool>> masks;
  // 1. All non-zero-offset groups together (matches existing default mask when
  //    no `kStructPtrZeroOffset` groups are present).
  if (non_zero_count > 1) {
    std::vector<bool> m(g_count, false);
    for (size_t i = 0; i < g_count; ++i) {
      if (groups[i].kind != MemAliasGroup::Kind::kStructPtrZeroOffset) m[i] = true;
    }
    masks.push_back(std::move(m));
  }
  // 2. Proven `.rodata` symbols + local stack arrays (excluding speculative
  //    `kReadOnlyPtr` `/u` and pointer `/s` guesses).
  {
    std::vector<bool> proven_mask(g_count, false);
    size_t proven_cnt = 0;
    for (size_t i = 0; i < g_count; ++i) {
      if (groups[i].kind == MemAliasGroup::Kind::kReadOnlySymbol ||
          groups[i].kind == MemAliasGroup::Kind::kLocalStackArray) {
        proven_mask[i] = true;
        ++proven_cnt;
      }
    }
    if (proven_cnt > 0 && proven_cnt < g_count) masks.push_back(std::move(proven_mask));
  }
  // 3. All `/u`-setting groups together and all non-zero-offset `/s` groups
  //    together, plus `base_agg_mask` paired with individual `kStructPtrZeroOffset`
  //    groups (e.g., `struct S*` field at offset 0 alongside offset > 0 fields).
  {
    std::vector<bool> u_mask(g_count, false), nz_s_mask(g_count, false);
    std::vector<bool> base_agg_mask(g_count, false);
    size_t u_cnt = 0, nz_s_cnt = 0, base_agg_cnt = 0;
    for (size_t i = 0; i < g_count; ++i) {
      if (groups[i].kind == MemAliasGroup::Kind::kReadOnlySymbol ||
          groups[i].kind == MemAliasGroup::Kind::kReadOnlyPtr) {
        u_mask[i] = true;
        ++u_cnt;
      } else if (groups[i].kind == MemAliasGroup::Kind::kAggregatePtrOffset ||
                 groups[i].kind == MemAliasGroup::Kind::kLocalStackArray) {
        nz_s_mask[i] = true;
        ++nz_s_cnt;
      }
      if (groups[i].kind == MemAliasGroup::Kind::kReadOnlySymbol ||
          groups[i].kind == MemAliasGroup::Kind::kLocalStackArray ||
          groups[i].kind == MemAliasGroup::Kind::kAggregatePtrOffset) {
        base_agg_mask[i] = true;
        ++base_agg_cnt;
      }
    }
    if (u_cnt > 0 && u_cnt < g_count) masks.push_back(std::move(u_mask));
    if (nz_s_cnt > 0 && nz_s_cnt < g_count) masks.push_back(std::move(nz_s_mask));
    if (!zero_off_indices.empty()) {
      if (base_agg_cnt > 0 && base_agg_cnt < g_count) {
        masks.push_back(base_agg_mask);
      }
      for (size_t zi : zero_off_indices) {
        std::vector<bool> m = base_agg_mask;
        m[zi] = true;
        masks.push_back(std::move(m));
      }
      if (zero_off_indices.size() >= 2) {
        std::vector<bool> m = base_agg_mask;
        for (size_t zi : zero_off_indices) m[zi] = true;
        masks.push_back(std::move(m));
      }
      masks.emplace_back(g_count, true);
    }
  }
  // 4. Individual singletons.
  for (size_t i = 0; i < g_count; ++i) {
    std::vector<bool> m(g_count, false);
    m[i] = true;
    masks.push_back(std::move(m));
  }
  // 5. Pairs and leave-one-out subsets for moderate group counts.
  if (g_count >= 2 && g_count <= 8) {
    for (size_t i = 0; i < g_count; ++i) {
      for (size_t j = i + 1; j < g_count; ++j) {
        std::vector<bool> m(g_count, false);
        m[i] = true;
        m[j] = true;
        masks.push_back(std::move(m));
      }
    }
  }
  if (g_count >= 3 && g_count <= 8) {
    for (size_t i = 0; i < g_count; ++i) {
      std::vector<bool> m(g_count, true);
      m[i] = false;
      masks.push_back(std::move(m));
    }
  }

  absl::btree_set<std::vector<std::string>> seen;
  seen.insert(orig_blk.instructions);
  for (const std::vector<bool>& mask : masks) {
    if (out.size() >= max_alts) break;
    std::vector<Insn> updated = base_region.sched_block;
    absl::btree_set<int> touched;
    for (size_t gi = 0; gi < g_count; ++gi) {
      if (!mask[gi]) continue;
      for (const MemAliasFlagEdit& ed : groups[gi].edits) {
        ApplyMemAliasEditToBlock(ed, stack_bounds, &updated, &touched);
      }
    }
    if (touched.empty()) continue;
    RtlBasicBlock cand_blk = orig_blk;
    CommitAttributedMemAliasFlagsToBlock(base_region, updated, touched, &cand_blk);
    if (seen.contains(cand_blk.instructions)) continue;
    if (!IsSched2AchievableFast(updated, orig_inv, b, facts_s2, mm, live_at_end_s2)) {
      continue;
    }
    seen.insert(cand_blk.instructions);
    out.push_back(std::move(cand_blk));
  }
  return out;
}

// ============================================================================
// 6. S2PR: Pure-reader `(REG_DEAD r)` transfers & obstructed `REG_EQUIV`.
// ============================================================================

void StripSpuriousStoreMemRegEquivForMovedReaders(
    absl::Span<const std::pair<int, int>> resolved_insn_regs, int prologue_end, int epilogue_begin,
    absl::Span<const InsnRegReadDefDeaths> insn_info, const PostReloadStackBounds& stack_bounds,
    const MachineModel& mm, absl::Span<const int> pos_in_cand, std::vector<Insn>* seq,
    absl::btree_set<int>* touched_sched_idxs) {
  for (const auto& [i, r] : resolved_insn_regs) {
    for (int j = i + 1; j < epilogue_begin; ++j) {
      if (insn_info[static_cast<size_t>(j)].defs.contains(r)) break;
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
                                       stack_bounds)) {
          auto& inotes = (*seq)[static_cast<size_t>(init_idx)].pn.reg_notes;
          inotes.erase(std::remove_if(inotes.begin(), inotes.end(),
                                      [&](const RtlRegNote& note) {
                                        return note.kind == RtlMachineMode::kRegEquiv &&
                                               SameMemSlotIgnoringRegNamesBounds(
                                                   note.datum, jpat.SetDest(), stack_bounds);
                                      }),
                       inotes.end());
          touched_sched_idxs->insert(init_idx);
        }
      }
    }
  }
}

void StripInvalidatedMemRegEquivAfterDeadTransfers(
    absl::Span<const std::pair<int, RtlRegNote>> dead_targets, int prologue_end,
    absl::Span<const int> cand_in_base, absl::Span<const int> pos_in_cand,
    absl::Span<const InsnRegReadDefDeaths> insn_info, const MachineModel& mm,
    std::vector<Insn>* seq, absl::btree_set<int>* touched_sched_idxs) {
  for (const auto& [to_idx, note] : dead_targets) {
    if (note.kind != RtlMachineMode::kRegDead || note.datum.op != RtlOp::kReg) continue;
    const int dead_r = note.datum.RegNo();
    if (dead_r < 0 || dead_r >= kMipsFirstPseudoRegister) continue;
    const int dead_nr = mm.HardRegNRegs(dead_r, note.datum.mode);
    auto mem_mentions_dead = [&](const RtlExpr& mem_expr) {
      for (int k = 0; k < dead_nr; ++k) {
        if (mem_expr.ContainsReg(dead_r + k)) return true;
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
          if (!dst_live_at_to) break;
        }
      }
      if (!dst_live_at_to) continue;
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

// Returns true if `base_block` already has an in-window address-register death
// or non-fixed redefinition in `(oid, base_dst_death_pos)`, matching Stage 0's
// speculative `IsStage0Sched2HoistedIndependentLoadKillingAddr` relaxation
// (`sched_stage0_mem_equiv_attribution.cc`). When a preimage keeps that
// invalidator inside `[cpos, cand_dst_death_pos)`, the speculative `REG_EQUIV`
// is invalid and must be stripped.
bool HasInWindowSpeculativeAddrRegInvalidator(int oid, const RtlExpr& mem_src, int dst_r,
                                              int epilogue_begin,
                                              absl::Span<const InsnRegReadDefDeaths> info,
                                              const MachineModel& mm,
                                              const absl::btree_set<int>& excluded_orig_ids) {
  if (mem_src.op != RtlOp::kMem || mem_src.children.empty() || mem_src.flags.volatil) {
    return false;
  }
  int base_dst_death_pos = -1;
  for (int k = oid + 1; k < epilogue_begin; ++k) {
    if (info[static_cast<size_t>(k)].deaths.contains(dst_r) ||
        info[static_cast<size_t>(k)].defs.contains(dst_r)) {
      base_dst_death_pos = k;
      break;
    }
  }
  if (base_dst_death_pos <= oid) {
    return false;
  }
  absl::btree_set<int> addr_regs;
  mem_src.children[0].Visit([&](const RtlExpr& node) {
    if (node.op == RtlOp::kReg && node.RegNo() >= 0 && node.RegNo() < kMipsFirstPseudoRegister &&
        !node.IsArgPointerReg() && node.RegNo() != kMipsStackPointerRegno &&
        node.RegNo() != kMipsFramePointerRegno && node.RegNo() != 28) {
      const int nr = std::max(1, mm.HardRegNRegs(node.RegNo(), node.mode));
      for (int w = 0; w < nr; ++w) {
        addr_regs.insert(node.RegNo() + w);
      }
    }
  });
  if (addr_regs.empty()) {
    return false;
  }
  for (int d = oid + 1; d < base_dst_death_pos; ++d) {
    if (excluded_orig_ids.contains(d)) continue;
    for (int dead_r : info[static_cast<size_t>(d)].deaths) {
      if (addr_regs.contains(dead_r)) return true;
    }
    for (int def_r : info[static_cast<size_t>(d)].defs) {
      if (addr_regs.contains(def_r)) return true;
    }
  }
  return false;
}

void StripSched2SpuriousLoadMemRegEquivNotes(
    int prologue_end, int epilogue_begin, absl::Span<const int> cand_in_base,
    absl::Span<const int> pos_in_cand, const RegFacts& facts_s2, const MachineModel& mm,
    const PostReloadStackBounds& stack_bounds,
    const absl::btree_set<int>& excluded_prologue_body_indices,
    bool allow_in_window_speculative_addr_strip, std::vector<Insn>* transferred_base,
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
  for (int i = 0; i < prologue_end; ++i) excluded_orig_ids.insert(i);
  for (int rel : excluded_prologue_body_indices) excluded_orig_ids.insert(prologue_end + rel);
  for (int oid = prologue_end; oid < epilogue_begin; ++oid) {
    if (excluded_orig_ids.contains(oid)) continue;
    const RtlExpr& pat = (*transferred_base)[static_cast<size_t>(oid)].pn.pattern;
    if (pat.op != RtlOp::kSet || pat.children.size() != 2 || pat.SetDest().op != RtlOp::kReg ||
        pat.SetSrc().op != RtlOp::kMem || pat.SetSrc().children.empty()) {
      continue;
    }
    const int dst_r = pat.SetDest().RegNo();
    if (dst_r < 0 || dst_r >= kMipsFirstPseudoRegister) continue;
    int64_t arg_off = 0;
    if (stack_bounds.valid && TryExtractPlainStackSlotOffset(pat.SetSrc().children[0], &arg_off) &&
        arg_off >= stack_bounds.frame_size) {
      continue;
    }
    if (!HasMatchingMemRegEquivNote((*transferred_base)[static_cast<size_t>(oid)], pat.SetSrc(),
                                    stack_bounds)) {
      continue;
    }
    if (!HasLoadEquivInvalidatorMovedIntoWindow(
            oid, pat.SetSrc(), dst_r, prologue_end, epilogue_begin, *transferred_base, cand_in_base,
            pos_in_cand, info, facts_s2, mm, stack_bounds, excluded_orig_ids,
            /*allow_moved_store_invalidator=*/true) &&
        (!allow_in_window_speculative_addr_strip ||
         !HasInWindowSpeculativeAddrRegInvalidator(oid, pat.SetSrc(), dst_r, epilogue_begin, info,
                                                   mm, excluded_orig_ids))) {
      continue;
    }
    const int cpos = pos_in_cand[static_cast<size_t>(oid)];
    if (ValidateEquivMemForPostReloadGate(cand_seq, cand_in_base, cpos, dst_r, pat.SetSrc(),
                                          facts_s2, mm, stack_bounds, excluded_orig_ids)) {
      continue;
    }
    auto& notes = (*transferred_base)[static_cast<size_t>(oid)].pn.reg_notes;
    const RtlExpr norm_mem = NormalizeMemForRegEquivMatchBounds(pat.SetSrc(), stack_bounds);
    std::vector<RtlRegNote> kept;
    kept.reserve(notes.size());
    bool removed = false;
    for (const RtlRegNote& note : notes) {
      if (note.kind == RtlMachineMode::kRegEquiv &&
          (note.datum == pat.SetSrc() ||
           NormalizeMemForRegEquivMatchBounds(note.datum, stack_bounds) == norm_mem)) {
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

void StripSched2SpuriousStoreMemRegEquivNotes(
    int prologue_end, int epilogue_begin, absl::Span<const int> cand_in_base,
    absl::Span<const int> pos_in_cand, const RegFacts& facts_s2, const MachineModel& mm,
    const PostReloadStackBounds& stack_bounds,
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
  for (int i = 0; i < prologue_end; ++i) excluded_orig_ids.insert(i);
  for (int rel : excluded_prologue_body_indices) excluded_orig_ids.insert(prologue_end + rel);
  for (int oid = prologue_end; oid < epilogue_begin; ++oid) {
    if (excluded_orig_ids.contains(oid)) continue;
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
    if (init_pos < 0) continue;
    const int init_oid = cand_in_base[static_cast<size_t>(init_pos)];
    if (!HasMatchingMemRegEquivNote((*transferred_base)[static_cast<size_t>(init_oid)],
                                    pat.SetDest(), stack_bounds)) {
      continue;
    }
    if (!HasStoreEquivInvalidatorMovedIntoWindow(
            oid, init_pos, pat.SetDest(), prologue_end, epilogue_begin, *transferred_base,
            cand_in_base, pos_in_cand, info, facts_s2, mm, stack_bounds, excluded_orig_ids)) {
      continue;
    }
    const bool valid_in_cand =
        ValidateEquivMemForPostReloadGate(cand_seq, cand_in_base, init_pos, src_r, pat.SetDest(),
                                          facts_s2, mm, stack_bounds, excluded_orig_ids) &&
        !MemrefUsedBetweenForPostReloadGate(cand_seq, cand_in_base, init_pos, store_pos,
                                            pat.SetDest(), facts_s2, stack_bounds,
                                            excluded_orig_ids);
    if (valid_in_cand) continue;
    auto& notes = (*transferred_base)[static_cast<size_t>(init_oid)].pn.reg_notes;
    const RtlExpr norm_mem = NormalizeMemForRegEquivMatchBounds(pat.SetDest(), stack_bounds);
    std::vector<RtlRegNote> kept;
    kept.reserve(notes.size());
    bool removed = false;
    for (const RtlRegNote& note : notes) {
      if (note.kind == RtlMachineMode::kRegEquiv &&
          (note.datum == pat.SetDest() ||
           NormalizeMemForRegEquivMatchBounds(note.datum, stack_bounds) == norm_mem)) {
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

struct CombineRegsConflictSite {
  int insn_idx = -1;
  int regno = -1;
  size_t note_idx = 0;
};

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
  struct DirectRhsHardReg {
    int regno = -1;
    RtlMachineMode mode = RtlMachineMode::kVoid;
    int subreg_offset = 0;
  };
  auto collect_direct_nonmem_hard_regs = [](const RtlExpr& expr,
                                            std::vector<DirectRhsHardReg>* out_regs) {
    auto walk = [&](const auto& self, const RtlExpr& e) -> void {
      if (e.op == RtlOp::kMem) return;
      if (e.op == RtlOp::kReg && !e.IsArgPointerReg() && e.RegNo() >= 0 &&
          e.RegNo() < kMipsFirstPseudoRegister) {
        out_regs->push_back(DirectRhsHardReg{.regno = e.RegNo(), .mode = e.mode});
        return;
      }
      if (e.op == RtlOp::kSubreg && !e.children.empty() && e.children[0].op == RtlOp::kReg &&
          !e.children[0].IsArgPointerReg() && e.children[0].RegNo() >= 0 &&
          e.children[0].RegNo() < kMipsFirstPseudoRegister) {
        out_regs->push_back(DirectRhsHardReg{.regno = e.children[0].RegNo(),
                                             .mode = e.children[0].mode,
                                             .subreg_offset = static_cast<int>(e.int_val)});
        return;
      }
      for (const RtlExpr& ch : e.children) self(self, ch);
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
  if (!is_allocatable_bank_reg(dst_r)) return std::nullopt;
  const int dst_nr = mm.HardRegNRegs(dst_r, dst_mode);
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
  if (self_rmw_without_death) return std::nullopt;
  bool dst_redefined = false;
  for (int k = idx + 1; k < epilogue_begin; ++k) {
    if (info[static_cast<size_t>(k)].defs.contains(dst_r)) {
      dst_redefined = true;
      break;
    }
  }
  if (!dst_redefined && live_at_end_s2.contains(dst_r)) return std::nullopt;

  const auto& notes = seq[static_cast<size_t>(idx)].pn.reg_notes;
  std::vector<DirectRhsHardReg> rhs_regs;
  collect_direct_nonmem_hard_regs(st->SetSrc(), &rhs_regs);
  for (const DirectRhsHardReg& rhs : rhs_regs) {
    const int ur = rhs.regno;
    const RtlMachineMode um = rhs.mode;
    const int u_offset = rhs.subreg_offset;
    if (!is_allocatable_bank_reg(ur) || (ur < 32) != (dst_r < 32) || !modes_tieable(um, dst_mode)) {
      continue;
    }
    const int u_nr = mm.HardRegNRegs(ur, um);
    // Mirrors `local-alloc.c:1759-1763` (`combine_regs`): a `SUBREG` operand
    // with `offset > 0 && usize + offset > ssize` (e.g. `(subreg:SI (reg:DI r) 1)`
    // feeding an `SI` dest) is never coalesced into `dst`.
    if ((u_offset > 0 && u_nr + u_offset > dst_nr) || (u_offset < 0 && u_nr + u_offset < dst_nr)) {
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
    if (!dies_here) continue;
    if (ur == dst_r) return std::nullopt;
    bool u_def_at_idx = false;
    for (int k = 0; k < u_nr; ++k) {
      if (info[static_cast<size_t>(idx)].defs.contains(ur + k)) {
        u_def_at_idx = true;
        break;
      }
    }
    if (u_def_at_idx) continue;
    bool u_defined_locally = false;
    for (int rev = idx - 1; rev >= prologue_end; --rev) {
      if (info[static_cast<size_t>(rev)].defs.contains(ur)) {
        u_defined_locally = !info[static_cast<size_t>(rev)].is_call_or_use;
        break;
      }
    }
    if (!u_defined_locally) continue;
    return CombineRegsConflictSite{.insn_idx = idx, .regno = ur, .note_idx = found_ni};
  }

  if (reads_dst) return std::nullopt;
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
      if (call_clobbers_dst) break;
    }
    bool k_reads_dst = false, k_defs_dst = false, k_deaths_dst = false;
    for (int w = 0; w < dst_nr; ++w) {
      if (info[static_cast<size_t>(k)].reads.contains(dst_r + w)) k_reads_dst = true;
      if (info[static_cast<size_t>(k)].defs.contains(dst_r + w)) k_defs_dst = true;
      if (info[static_cast<size_t>(k)].deaths.contains(dst_r + w)) k_deaths_dst = true;
    }
    if (k_reads_dst) {
      dst_death = k;
      if (saw_call) dst_crosses_call = true;
      if (k_deaths_dst && !k_defs_dst) break;
    }
    if (k_defs_dst && !k_reads_dst) break;
  }
  if (dst_death <= idx) return std::nullopt;
  auto check_lower_order_dead_reg = [&](int r) -> bool {
    if (!is_allocatable_bank_reg(r) || (r < 32) != (dst_r < 32) || r >= dst_r) return false;
    if (dst_crosses_call && mm.CallUsed(r)) return false;
    const int r_nr = mm.HardRegNRegs(r, dst_mode);
    if (r_nr > 1 && (r % 2) != 0) return false;
    if (r >= 32 && mm.HardRegNRegs(32, RtlMachineMode::kDf) > 1 && (r % 2) != 0) return false;
    if (r < 32 && r != kMipsFramePointerRegno && r + r_nr > 26) return false;
    if (r >= 32 && r + r_nr > 64) return false;
    for (int w = 0; w < r_nr; ++w) {
      if (info[static_cast<size_t>(idx)].defs.contains(r + w)) return false;
      if (dst_crosses_call && mm.CallUsed(r + w)) return false;
    }
    for (int k = idx + 1; k <= dst_death; ++k) {
      for (int w = 0; w < r_nr; ++w) {
        if (info[static_cast<size_t>(k)].defs.contains(r + w)) return false;
        if (r != extra_dead_reg && info[static_cast<size_t>(k)].reads.contains(r + w)) {
          return false;
        }
      }
    }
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

struct PureReaderTransferSpec {
  int from_idx = -1;
  int to_idx = -1;
  int regno = -1;
  size_t note_idx = 0;
  RtlRegNote note;
};

struct PureSched2BlockCtx {
  size_t block_idx = 0;
  const PostReloadBodyBounds& bounds;
  const PostReloadStackBounds& stack_bounds;
  const absl::btree_set<int>& excluded_prol;
  const absl::btree_set<int>& split_rmw_sched_ids;
  const RegFacts& facts_s2;
  const MachineModel& mm;
  const absl::btree_set<int>& live_at_end_s2;
  absl::Span<const AdjacentPair> reload_adjacent;
};

bool PassesStage3InvertedRegDeadSoundness(const std::vector<Insn>& cand_trial_base,
                                          const PureSched2BlockCtx& ctx,
                                          bool allow_moved_store_load_inval) {
  const int n = static_cast<int>(cand_trial_base.size());
  for (const InvertedRegDeadSeedMode seed_mode :
       {InvertedRegDeadSeedMode::kHoistEarliest, InvertedRegDeadSeedMode::kPullBeforeDead,
        InvertedRegDeadSeedMode::kDeferAfterReaders,
        InvertedRegDeadSeedMode::kDeferAfterReadersPullEquiv}) {
    const std::optional<std::vector<int>> seed_pref = BuildInvertedRegDeadSeedOrderInBase(
        cand_trial_base, ctx.bounds.prologue_end, ctx.bounds.epilogue_begin, ctx.facts_s2, ctx.mm,
        seed_mode, ctx.excluded_prol);
    if (!seed_pref.has_value()) continue;
    for (bool use_adj : {true, false}) {
      const absl::Span<const AdjacentPair> adj =
          use_adj ? ctx.reload_adjacent : absl::Span<const AdjacentPair>{};
      const std::optional<std::vector<int>> seed_cand =
          InvertBlockOrder(cand_trial_base, ctx.facts_s2, ctx.mm, Phase::kSched2,
                           ctx.live_at_end_s2, *seed_pref, adj);
      if (!seed_cand.has_value()) continue;
      std::vector<Insn> seed_seq;
      seed_seq.reserve(static_cast<size_t>(n));
      for (int p = 0; p < n; ++p) {
        Insn insn = cand_trial_base[static_cast<size_t>((*seed_cand)[static_cast<size_t>(p)])];
        insn.luid = p;
        seed_seq.push_back(std::move(insn));
      }
      if (!HasInvertedPureReaderRegDeadInBody(seed_seq, ctx.bounds.prologue_end,
                                              ctx.bounds.epilogue_begin, ctx.mm) &&
          PreservesSched2OrderSafety(cand_trial_base, *seed_cand, ctx.bounds.prologue_end,
                                     ctx.bounds.epilogue_begin, ctx.live_at_end_s2, ctx.facts_s2,
                                     ctx.mm, /*allow_pure_reader_reg_dead_transfer=*/false,
                                     ctx.stack_bounds, ctx.excluded_prol,
                                     allow_moved_store_load_inval)) {
        return true;
      }
    }
  }
  return false;
}

bool VerifyPureReaderTransfersPureSched2(const std::vector<Insn>& base_block,
                                         absl::Span<const InsnRegReadDefDeaths> info,
                                         absl::Span<const PureReaderTransferSpec> transfers,
                                         const std::vector<int>& cand_perm,
                                         const PureSched2BlockCtx& ctx,
                                         std::vector<Insn>* out_trial_base,
                                         absl::btree_set<int>* out_touched) {
  const int n = static_cast<int>(base_block.size());
  if (static_cast<int>(cand_perm.size()) != n) return false;
  std::vector<int> pos_in_cand(static_cast<size_t>(n), -1);
  for (int p = 0; p < n; ++p) {
    pos_in_cand[static_cast<size_t>(cand_perm[static_cast<size_t>(p)])] = p;
  }

  std::vector<Insn> cand_trial_base = base_block;
  std::vector<std::pair<int, RtlRegNote>> dead_targets;
  std::vector<std::pair<int, int>> resolved_insn_regs;
  absl::btree_set<int> touched;
  bool any_back_transfer = false;

  for (const PureReaderTransferSpec& t : transfers) {
    if (pos_in_cand[static_cast<size_t>(t.from_idx)] >=
        pos_in_cand[static_cast<size_t>(t.to_idx)]) {
      return false;
    }
    const int nr = std::max(1, ctx.mm.HardRegNRegs(t.regno, t.note.datum.mode));
    // Verify `t.to_idx` is the actual last reader of `t.regno` in `cand_perm`.
    for (int p = pos_in_cand[static_cast<size_t>(t.to_idx)] + 1; p < ctx.bounds.epilogue_begin;
         ++p) {
      const int m = cand_perm[static_cast<size_t>(p)];
      bool m_defs = false, m_reads = false;
      for (int w = 0; w < nr; ++w) {
        if (info[static_cast<size_t>(m)].defs.contains(t.regno + w)) m_defs = true;
        if (info[static_cast<size_t>(m)].reads.contains(t.regno + w)) m_reads = true;
      }
      if (m_defs) break;
      if (m_reads) return false;
    }
    if (IsCrossClassFprToGprCopyReloadInheritedRead(
            base_block, cand_perm, pos_in_cand[static_cast<size_t>(t.from_idx)],
            pos_in_cand[static_cast<size_t>(t.to_idx)], t.regno, ctx.mm) ||
        IsSpillStoreCopyReloadInheritedRead(
            base_block, cand_perm, pos_in_cand[static_cast<size_t>(t.from_idx)],
            pos_in_cand[static_cast<size_t>(t.to_idx)], t.regno, ctx.mm)) {
      return false;
    }
    auto& fnotes = cand_trial_base[static_cast<size_t>(t.from_idx)].pn.reg_notes;
    auto fit = std::find_if(fnotes.begin(), fnotes.end(), [&](const RtlRegNote& n) {
      return n.kind == RtlMachineMode::kRegDead && n.datum.op == RtlOp::kReg &&
             n.datum.RegNo() == t.regno && n.datum.mode == t.note.datum.mode;
    });
    if (fit == fnotes.end()) return false;
    const RtlRegNote moved = *fit;
    fnotes.erase(fit);
    cand_trial_base[static_cast<size_t>(t.to_idx)].pn.reg_notes.push_back(moved);
    dead_targets.emplace_back(t.to_idx, moved);
    resolved_insn_regs.emplace_back(t.to_idx, t.regno);
    touched.insert(t.from_idx);
    touched.insert(t.to_idx);
    if (t.to_idx < t.from_idx) any_back_transfer = true;
  }

  std::vector<Insn> trial_cand;
  trial_cand.reserve(static_cast<size_t>(n));
  for (int p = 0; p < n; ++p) {
    Insn insn = cand_trial_base[static_cast<size_t>(cand_perm[static_cast<size_t>(p)])];
    insn.luid = p;
    trial_cand.push_back(std::move(insn));
  }
  std::vector<int> equiv_perm = cand_perm;
  std::vector<Insn> equiv_seq = trial_cand;
  if (any_back_transfer || !ctx.split_rmw_sched_ids.empty()) {
    absl::btree_set<int> back_transfer_targets;
    for (const PureReaderTransferSpec& t : transfers) {
      if (t.to_idx < t.from_idx) back_transfer_targets.insert(t.to_idx);
    }
    HoistInvertedLoadConsumersBeforeAddrDeath(cand_trial_base, ctx.bounds, ctx.excluded_prol,
                                              ctx.facts_s2, ctx.mm, ctx.live_at_end_s2,
                                              ctx.reload_adjacent, back_transfer_targets,
                                              ctx.split_rmw_sched_ids, &equiv_perm, &equiv_seq);
  }
  std::vector<int> pos_in_equiv(static_cast<size_t>(n), -1);
  for (int p = 0; p < n; ++p) {
    pos_in_equiv[static_cast<size_t>(equiv_perm[static_cast<size_t>(p)])] = p;
  }

  absl::btree_set<int> stripped_equiv;
  if (!dead_targets.empty()) {
    StripInvalidatedMemRegEquivAfterDeadTransfers(dead_targets, ctx.bounds.prologue_end, equiv_perm,
                                                  pos_in_equiv, info, ctx.mm, &cand_trial_base,
                                                  &stripped_equiv);
    StripSpuriousStoreMemRegEquivForMovedReaders(
        resolved_insn_regs, ctx.bounds.prologue_end, ctx.bounds.epilogue_begin, info,
        ctx.stack_bounds, ctx.mm, pos_in_equiv, &cand_trial_base, &stripped_equiv);
  }
  StripSched2SpuriousLoadMemRegEquivNotes(
      ctx.bounds.prologue_end, ctx.bounds.epilogue_begin, equiv_perm, pos_in_equiv, ctx.facts_s2,
      ctx.mm, ctx.stack_bounds, ctx.excluded_prol,
      /*allow_in_window_speculative_addr_strip=*/dead_targets.empty(), &cand_trial_base,
      &stripped_equiv);
  StripSched2SpuriousStoreMemRegEquivNotes(
      ctx.bounds.prologue_end, ctx.bounds.epilogue_begin, equiv_perm, pos_in_equiv, ctx.facts_s2,
      ctx.mm, ctx.stack_bounds, ctx.excluded_prol, &cand_trial_base, &stripped_equiv);
  const bool allow_store_load_inval = !stripped_equiv.empty();

  if (!stripped_equiv.empty()) {
    for (int p = 0; p < n; ++p) {
      Insn insn = cand_trial_base[static_cast<size_t>(cand_perm[static_cast<size_t>(p)])];
      insn.luid = p;
      trial_cand[static_cast<size_t>(p)] = std::move(insn);
      Insn einsn = cand_trial_base[static_cast<size_t>(equiv_perm[static_cast<size_t>(p)])];
      einsn.luid = p;
      equiv_seq[static_cast<size_t>(p)] = std::move(einsn);
    }
  }
  absl::btree_set<int> equiv_unlock_sched_ids = ctx.split_rmw_sched_ids;
  for (const auto& [to_idx, _] : dead_targets) {
    equiv_unlock_sched_ids.insert(to_idx);
  }
  const std::vector<Stage0MemEquivAddition> equiv_adds =
      CollectSched2ObstructedMemRegEquivAdditions(
          base_block, equiv_seq, equiv_perm, ctx.bounds.prologue_end, ctx.bounds.epilogue_begin,
          ctx.live_at_end_s2, ctx.facts_s2, ctx.mm, ctx.stack_bounds, ctx.excluded_prol,
          equiv_unlock_sched_ids);
  for (const Stage0MemEquivAddition& add : equiv_adds) {
    touched.insert(add.target_sched_idx);
    auto& bnotes = cand_trial_base[static_cast<size_t>(add.target_sched_idx)].pn.reg_notes;
    bnotes.insert(bnotes.begin(), add.note);
    auto& cnotes =
        trial_cand[static_cast<size_t>(pos_in_cand[static_cast<size_t>(add.target_sched_idx)])]
            .pn.reg_notes;
    cnotes.insert(cnotes.begin(), add.note);
    auto& enotes =
        equiv_seq[static_cast<size_t>(pos_in_equiv[static_cast<size_t>(add.target_sched_idx)])]
            .pn.reg_notes;
    enotes.insert(enotes.begin(), add.note);
  }
  for (int si : stripped_equiv) touched.insert(si);
  if (touched.empty()) return false;

  // Gate (a) + Gate (b): verify exact forward `kSched2` replay and strict
  // post-reload order safety (`allow_transfer = false`) on `equiv_perm` (which
  // incorporates any `HoistInvertedLoadConsumersBeforeAddrDeath` consumer hoists
  // that unlocked `equiv_adds`), falling back to `cand_perm` if distinct.
  auto verify_gates_ab = [&](const std::vector<int>& perm, const std::vector<Insn>& seq) -> bool {
    const DepGraph g_s2 = Analyze(seq, ctx.facts_s2, ctx.mm, Phase::kSched2);
    const ScheduleResult s2_res =
        Schedule(seq, g_s2, ctx.facts_s2, ctx.mm, Phase::kSched2, ctx.live_at_end_s2);
    if (static_cast<int>(s2_res.order.size()) != n) return false;
    for (int p = 0; p < n; ++p) {
      if (perm[static_cast<size_t>(s2_res.order[static_cast<size_t>(p)])] != p) return false;
    }
    return PreservesSched2OrderSafety(cand_trial_base, perm, ctx.bounds.prologue_end,
                                      ctx.bounds.epilogue_begin, ctx.live_at_end_s2, ctx.facts_s2,
                                      ctx.mm, /*allow_pure_reader_reg_dead_transfer=*/false,
                                      ctx.stack_bounds, ctx.excluded_prol, allow_store_load_inval);
  };
  if (!verify_gates_ab(equiv_perm, equiv_seq) &&
      (equiv_perm == cand_perm || !verify_gates_ab(cand_perm, trial_cand))) {
    return false;
  }
  // Gate (c): Stage 3 inverted-`REG_DEAD` seed soundness.
  if (any_back_transfer &&
      !PassesStage3InvertedRegDeadSoundness(cand_trial_base, ctx, allow_store_load_inval)) {
    return false;
  }
  *out_trial_base = std::move(cand_trial_base);
  *out_touched = std::move(touched);
  return true;
}

// Computes reachability matrix `reach[u][v]` on `g_s2` (excluding pure
// `sched.c:1704` post-call artifact edges and interleaved prologue saves in
// `excluded_prol`, which belong to the canonical pre-`sched2` prologue before
// the entire body) so impossible `(to_idx, from_idx)` transfers and immovable
// `REG_EQUIV` obstructors are pruned in O(1).
std::vector<std::vector<uint64_t>> ComputeSched2Reachability(
    absl::Span<const Insn> block, const DepGraph& g_s2, const MachineModel& mm, int prologue_end,
    const absl::btree_set<int>& excluded_prol) {
  const int n = static_cast<int>(block.size());
  const int words = (n + 63) / 64;
  std::vector<std::vector<uint64_t>> reach(static_cast<size_t>(n),
                                           std::vector<uint64_t>(static_cast<size_t>(words), 0));
  auto is_excluded_prol = [&](int idx) {
    return idx >= prologue_end && excluded_prol.contains(idx - prologue_end);
  };
  for (int v = n - 1; v >= 0; --v) {
    reach[static_cast<size_t>(v)][static_cast<size_t>(v / 64)] |= (uint64_t{1} << (v % 64));
  }
  for (int v = n - 1; v >= 0; --v) {
    if (is_excluded_prol(v)) continue;
    for (const Link& l : g_s2.log_links[static_cast<size_t>(v)]) {
      const int u = l.target;
      if (u < 0 || u >= v || is_excluded_prol(u)) continue;
      if (block[static_cast<size_t>(u)].kind == Insn::Kind::kCall &&
          IsPureSched1704CallArtifactEdge(block, g_s2, u, v, mm)) {
        continue;
      }
      for (int w = 0; w < words; ++w) {
        reach[static_cast<size_t>(u)][static_cast<size_t>(w)] |=
            reach[static_cast<size_t>(v)][static_cast<size_t>(w)];
      }
    }
  }
  return reach;
}

bool CanReach(const std::vector<std::vector<uint64_t>>& reach, int u, int v) {
  return (reach[static_cast<size_t>(u)][static_cast<size_t>(v / 64)] & (uint64_t{1} << (v % 64))) !=
         0;
}

std::vector<std::vector<int>> BuildPureReaderTransferPrefOrders(
    const std::vector<Insn>& trial_base, absl::Span<const InsnRegReadDefDeaths> info,
    const PureReaderTransferSpec& t, const std::vector<int>& cur_order,
    const std::vector<std::vector<uint64_t>>& reach, const PureSched2BlockCtx& ctx) {
  const int n = static_cast<int>(trial_base.size());
  const int nr = std::max(1, ctx.mm.HardRegNRegs(t.regno, t.note.datum.mode));
  absl::btree_set<int> readers_to_pull;
  readers_to_pull.insert(t.from_idx);
  for (int m = t.to_idx + 1; m < ctx.bounds.epilogue_begin; ++m) {
    bool m_defs = false, m_reads = false;
    for (int w = 0; w < nr; ++w) {
      if (info[static_cast<size_t>(m)].defs.contains(t.regno + w)) m_defs = true;
      if (info[static_cast<size_t>(m)].reads.contains(t.regno + w)) m_reads = true;
    }
    if (m_defs) break;
    if (m_reads && !info[static_cast<size_t>(m)].is_call_or_use) readers_to_pull.insert(m);
  }
  std::vector<int> pos_in_cur(static_cast<size_t>(n), -1);
  for (int p = 0; p < n; ++p) {
    pos_in_cur[static_cast<size_t>(cur_order[static_cast<size_t>(p)])] = p;
  }
  std::vector<int> trailing_readers;
  for (int p = pos_in_cur[static_cast<size_t>(t.to_idx)] + 1; p < n; ++p) {
    const int id = cur_order[static_cast<size_t>(p)];
    if (readers_to_pull.contains(id)) trailing_readers.push_back(id);
  }

  std::vector<std::vector<int>> prefs;
  absl::btree_set<std::vector<int>> seen_prefs;
  auto push_pref = [&](std::vector<int> p) {
    if (static_cast<int>(p.size()) == n && seen_prefs.insert(p).second) {
      prefs.push_back(std::move(p));
    }
  };
  if (!trailing_readers.empty()) {
    const int last_tr = trailing_readers.back();
    // 1. Defer `t.to_idx` AND its transitive `g_s2` dependent cone after `last_tr`.
    absl::btree_set<int> cone;
    for (int k = t.to_idx; k < ctx.bounds.epilogue_begin; ++k) {
      if (CanReach(reach, t.to_idx, k) && !readers_to_pull.contains(k)) cone.insert(k);
    }
    std::vector<int> defer_cone;
    defer_cone.reserve(static_cast<size_t>(n));
    for (int id : cur_order) {
      if (cone.contains(id)) continue;
      defer_cone.push_back(id);
      if (id == last_tr) {
        for (int cid : cur_order) {
          if (cone.contains(cid)) defer_cone.push_back(cid);
        }
      }
    }
    push_pref(std::move(defer_cone));

    // 2. Pull trailing readers (and their transitive predecessors after `t.to_idx`) before
    // `t.to_idx`.
    absl::btree_set<int> pull_set(trailing_readers.begin(), trailing_readers.end());
    for (int tr : trailing_readers) {
      for (int k = t.to_idx + 1; k < tr; ++k) {
        if (CanReach(reach, k, tr) && !CanReach(reach, t.to_idx, k)) pull_set.insert(k);
      }
    }
    std::vector<int> pull_pref;
    pull_pref.reserve(static_cast<size_t>(n));
    for (int id : cur_order) {
      if (pull_set.contains(id)) continue;
      if (id == t.to_idx) {
        for (int pid : cur_order) {
          if (pull_set.contains(pid)) pull_pref.push_back(pid);
        }
      }
      pull_pref.push_back(id);
    }
    push_pref(std::move(pull_pref));
  } else {
    for (const InvertedRegDeadSeedMode mode :
         {InvertedRegDeadSeedMode::kDeferAfterReaders, InvertedRegDeadSeedMode::kPullBeforeDead}) {
      if (auto seed = BuildInvertedRegDeadSeedOrderInBase(trial_base, ctx.bounds.prologue_end,
                                                          ctx.bounds.epilogue_begin, ctx.facts_s2,
                                                          ctx.mm, mode, ctx.excluded_prol);
          seed.has_value()) {
        push_pref(std::move(*seed));
      }
    }
  }
  return prefs;
}

bool TryRepairCombineRegsPureReaderRegDeadConflictsPureSched2(
    const PureSched2BlockCtx& ctx, const std::vector<int>* orig_inv, std::vector<Insn>* base_block,
    absl::btree_set<int>* touched_sched_idxs, std::vector<int>* out_cand = nullptr) {
  const int n = static_cast<int>(base_block->size());
  if (ctx.bounds.epilogue_begin - ctx.bounds.prologue_end <= 1) return false;
  const bool fp_needed = ctx.stack_bounds.frame_pointer_needed;
  std::vector<int> cur_cand(static_cast<size_t>(n));
  if (orig_inv != nullptr && static_cast<int>(orig_inv->size()) == n) {
    cur_cand = *orig_inv;
  } else {
    std::iota(cur_cand.begin(), cur_cand.end(), 0);
    if (auto init_inv =
            InvertBlockOrder(*base_block, ctx.facts_s2, ctx.mm, Phase::kSched2, ctx.live_at_end_s2,
                             /*preferred_order=*/{}, ctx.reload_adjacent);
        init_inv.has_value()) {
      cur_cand = std::move(*init_inv);
    }
  }

  bool any_committed = false;
  constexpr int kMaxRepairs = 4;
  for (int rep = 0; rep < kMaxRepairs; ++rep) {
    std::vector<InsnRegReadDefDeaths> info(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
      info[static_cast<size_t>(i)] =
          CollectInsnRegReadDefDeaths((*base_block)[static_cast<size_t>(i)], ctx.mm);
    }
    const DepGraph g_s2 = sched_model::detail::AnalyzeWithoutPendingListFlushCap(
        *base_block, ctx.facts_s2, ctx.mm, Phase::kSched2);
    const std::vector<std::vector<uint64_t>> reach = ComputeSched2Reachability(
        *base_block, g_s2, ctx.mm, ctx.bounds.prologue_end, ctx.excluded_prol);

    std::vector<PureReaderTransferSpec> repairs;
    for (int i = ctx.bounds.prologue_end; i < ctx.bounds.epilogue_begin; ++i) {
      const std::optional<CombineRegsConflictSite> conf = FindFirstLowerOrderCombineRegsConflict(
          *base_block, info, i, ctx.bounds.prologue_end, ctx.bounds.epilogue_begin,
          ctx.live_at_end_s2, ctx.mm, fp_needed, /*extra_dead_reg=*/-1);
      if (!conf.has_value() ||
          conf->note_idx >= (*base_block)[static_cast<size_t>(i)].pn.reg_notes.size()) {
        continue;
      }
      const RtlRegNote& dead_note =
          (*base_block)[static_cast<size_t>(i)].pn.reg_notes[conf->note_idx];
      const int r = conf->regno;
      const int nr = ctx.mm.HardRegNRegs(r, dead_note.datum.mode);
      for (int j = i - 1; j >= ctx.bounds.prologue_end; --j) {
        bool j_defs_r = false;
        for (int k = 0; k < nr; ++k) {
          if (info[static_cast<size_t>(j)].defs.contains(r + k)) j_defs_r = true;
        }
        if (j_defs_r) break;
        if (info[static_cast<size_t>(j)].is_call_or_use || CanReach(reach, j, i)) continue;
        bool j_reads_all = true, j_already_dead = false;
        for (int k = 0; k < nr; ++k) {
          if (!info[static_cast<size_t>(j)].reads.contains(r + k)) j_reads_all = false;
          if (info[static_cast<size_t>(j)].deaths.contains(r + k)) j_already_dead = true;
        }
        if (!j_reads_all || j_already_dead) continue;
        if (!FindFirstLowerOrderCombineRegsConflict(*base_block, info, j, ctx.bounds.prologue_end,
                                                    ctx.bounds.epilogue_begin, ctx.live_at_end_s2,
                                                    ctx.mm, fp_needed, /*extra_dead_reg=*/r)
                 .has_value()) {
          repairs.push_back(PureReaderTransferSpec{
              .from_idx = i,
              .to_idx = j,
              .regno = r,
              .note_idx = conf->note_idx,
              .note = dead_note,
          });
        }
      }
    }
    if (repairs.empty()) break;

    bool repaired_one = false;
    for (const PureReaderTransferSpec& rm : repairs) {
      std::vector<Insn> trial_base = *base_block;
      auto& fnotes = trial_base[static_cast<size_t>(rm.from_idx)].pn.reg_notes;
      fnotes.erase(fnotes.begin() + static_cast<std::ptrdiff_t>(rm.note_idx));
      trial_base[static_cast<size_t>(rm.to_idx)].pn.reg_notes.push_back(rm.note);
      const std::vector<std::vector<int>> prefs =
          BuildPureReaderTransferPrefOrders(trial_base, info, rm, cur_cand, reach, ctx);
      for (const std::vector<int>& pref : prefs) {
        const std::optional<std::vector<int>> cand_perm =
            InvertBlockOrder(trial_base, ctx.facts_s2, ctx.mm, Phase::kSched2, ctx.live_at_end_s2,
                             pref, ctx.reload_adjacent);
        if (!cand_perm.has_value()) continue;
        std::vector<Insn> verified_base;
        absl::btree_set<int> verified_touched;
        if (VerifyPureReaderTransfersPureSched2(*base_block, info, {rm}, *cand_perm, ctx,
                                                &verified_base, &verified_touched)) {
          *base_block = std::move(verified_base);
          cur_cand = *cand_perm;
          touched_sched_idxs->insert(verified_touched.begin(), verified_touched.end());
          any_committed = true;
          repaired_one = true;
          break;
        }
      }
      if (repaired_one) break;
    }
    if (!repaired_one) break;
  }
  if (any_committed && out_cand != nullptr) {
    *out_cand = std::move(cur_cand);
  }
  return any_committed;
}

// Finds `(init_oid, store_oid)` pairs in `cand_perm` whose store carries
// `(REG_DEAD r)` for a unique init `init_oid` lacking a `REG_EQUIV` note due
// to intervening memory or call instructions in `(init_pos, store_pos)`.
// `sched2` freely hoists pure-ALU store initializers ahead of unrelated stores,
// hiding Rule A `REG_EQUIV` (`local-alloc.c:990-1000`) until the initializer is
// sunk back beside its dying store.
std::vector<std::pair<int, int>> CollectObstructedStoreInitPairsInPerm(
    absl::Span<const Insn> current_base, absl::Span<const int> cand_perm,
    const PureSched2BlockCtx& ctx) {
  std::vector<std::pair<int, int>> pairs;
  const int n = static_cast<int>(current_base.size());
  if (static_cast<int>(cand_perm.size()) != n) return pairs;
  std::vector<Insn> cand_seq;
  cand_seq.reserve(static_cast<size_t>(n));
  for (int p = 0; p < n; ++p) {
    Insn insn = current_base[static_cast<size_t>(cand_perm[static_cast<size_t>(p)])];
    insn.luid = p;
    cand_seq.push_back(std::move(insn));
  }
  auto has_mem_or_call = [](const Insn& insn) {
    if (insn.kind == Insn::Kind::kCall) return true;
    bool has_mem = false;
    insn.pn.pattern.Visit([&](const RtlExpr& e) {
      if (e.op == RtlOp::kMem) has_mem = true;
    });
    return has_mem;
  };
  absl::btree_set<int> seen_inits;
  for (int p = ctx.bounds.prologue_end; p < ctx.bounds.epilogue_begin; ++p) {
    const int store_oid = cand_perm[static_cast<size_t>(p)];
    if (ctx.excluded_prol.contains(store_oid - ctx.bounds.prologue_end)) continue;
    const RtlExpr* s = SingleSetOf(cand_seq[static_cast<size_t>(p)].pn.pattern);
    if (s == nullptr || s->SetDest().op != RtlOp::kMem || s->SetDest().children.empty() ||
        s->SetDest().flags.volatil || s->SetSrc().op != RtlOp::kReg ||
        s->SetSrc().IsArgPointerReg() || s->SetSrc().flags.integrated) {
      continue;
    }
    const int r = s->SetSrc().RegNo();
    if (r < 2 || r >= kMipsFirstPseudoRegister ||
        !HasRegDeadNoteCovering(cand_seq[static_cast<size_t>(p)].pn.reg_notes, r, ctx.mm)) {
      continue;
    }
    const int init_pos = FindUniqueInitPosForStoreInSeq(cand_seq, p, r, ctx.mm);
    if (init_pos < ctx.bounds.prologue_end || init_pos >= p) continue;
    const int init_oid = cand_perm[static_cast<size_t>(init_pos)];
    if (ctx.excluded_prol.contains(init_oid - ctx.bounds.prologue_end) ||
        seen_inits.contains(init_oid)) {
      continue;
    }
    const Insn& init_insn = current_base[static_cast<size_t>(init_oid)];
    const RtlExpr* iset = SingleSetOf(init_insn.pn.pattern);
    if (iset == nullptr || iset->SetDest().op != RtlOp::kReg ||
        iset->SetDest().mode != s->SetSrc().mode || iset->SetDest().flags.integrated ||
        iset->SetDest().flags.frame_related) {
      continue;
    }
    bool has_existing_note = false;
    for (const RtlRegNote& note : init_insn.pn.reg_notes) {
      if (note.kind == RtlMachineMode::kRegEquiv || note.kind == RtlMachineMode::kRegEqual ||
          note.kind == RtlMachineMode::kRegLibcall || note.kind == RtlMachineMode::kRegRetval) {
        has_existing_note = true;
        break;
      }
    }
    if (has_existing_note) continue;
    bool obstructed = false;
    for (int q = init_pos + 1; q < p; ++q) {
      if (has_mem_or_call(cand_seq[static_cast<size_t>(q)])) {
        obstructed = true;
        break;
      }
    }
    if (obstructed) {
      seen_inits.insert(init_oid);
      pairs.emplace_back(init_oid, store_oid);
    }
  }
  return pairs;
}

std::vector<int> BuildSinkStoreInitsPref(absl::Span<const int> base_perm,
                                         absl::Span<const std::pair<int, int>> pairs) {
  absl::btree_set<int> sink_inits;
  absl::btree_map<int, std::vector<int>> before_store;
  for (const auto& [init_oid, store_oid] : pairs) {
    sink_inits.insert(init_oid);
    before_store[store_oid].push_back(init_oid);
  }
  std::vector<int> pref;
  pref.reserve(base_perm.size());
  for (int oid : base_perm) {
    if (sink_inits.contains(oid)) continue;
    if (const auto it = before_store.find(oid); it != before_store.end()) {
      for (int init_oid : it->second) pref.push_back(init_oid);
    }
    pref.push_back(oid);
  }
  return pref;
}

bool TryVerifyWithSunkObstructedStoreInits(
    const std::vector<Insn>& base_block, absl::Span<const InsnRegReadDefDeaths> info,
    absl::Span<const PureReaderTransferSpec> transfers, absl::Span<const int> cand_perm,
    absl::Span<const Insn> current_verified_base, const PureSched2BlockCtx& ctx,
    absl::Span<const AdjacentPair> adj, std::vector<Insn>* out_sunk_base,
    absl::btree_set<int>* out_sunk_touched) {
  const std::vector<std::pair<int, int>> pairs =
      CollectObstructedStoreInitPairsInPerm(current_verified_base, cand_perm, ctx);
  if (pairs.empty()) return false;
  std::vector<Insn> trial_base = base_block;
  for (const PureReaderTransferSpec& sp : transfers) {
    auto& fnotes = trial_base[static_cast<size_t>(sp.from_idx)].pn.reg_notes;
    auto fit = std::find_if(fnotes.begin(), fnotes.end(), [&](const RtlRegNote& rn) {
      return rn.kind == RtlMachineMode::kRegDead && rn.datum.op == RtlOp::kReg &&
             rn.datum.RegNo() == sp.regno && rn.datum.mode == sp.note.datum.mode;
    });
    if (fit == fnotes.end()) return false;
    RtlRegNote moved = *fit;
    fnotes.erase(fit);
    trial_base[static_cast<size_t>(sp.to_idx)].pn.reg_notes.push_back(std::move(moved));
  }
  const std::vector<int> sink_pref = BuildSinkStoreInitsPref(cand_perm, pairs);
  const std::optional<std::vector<int>> sunk_perm = InvertBlockOrder(
      trial_base, ctx.facts_s2, ctx.mm, Phase::kSched2, ctx.live_at_end_s2, sink_pref, adj);
  if (!sunk_perm.has_value()) return false;
  if (!VerifyPureReaderTransfersPureSched2(base_block, info, transfers, *sunk_perm, ctx,
                                           out_sunk_base, out_sunk_touched)) {
    return false;
  }
  for (const auto& [init_oid, _] : pairs) {
    if (out_sunk_touched->contains(init_oid)) return true;
  }
  return false;
}

void CollectPureEquivOnlyCandidatesForBlock(
    const RtlBasicBlock& alt0_blk, const ParsedSchedRegion& alt0_reg,
    absl::Span<const InsnRegReadDefDeaths> info, const std::vector<std::vector<uint64_t>>& reach,
    const PureSched2BlockCtx& ctx, const std::vector<int>* orig_inv, size_t max_alts,
    absl::btree_set<std::vector<std::string>>* seen, std::vector<RtlBasicBlock>* out) {
  const int n = static_cast<int>(alt0_reg.sched_block.size());
  std::vector<std::vector<int>> perms_to_try;
  absl::btree_set<std::vector<int>> seen_perms;
  auto add_inv_perm = [&](const std::vector<int>& pref) {
    const std::optional<std::vector<int>> inv =
        InvertBlockOrder(alt0_reg.sched_block, ctx.facts_s2, ctx.mm, Phase::kSched2,
                         ctx.live_at_end_s2, pref, ctx.reload_adjacent);
    if (inv.has_value() && seen_perms.insert(*inv).second) {
      perms_to_try.push_back(*inv);
    }
  };
  // 1. Default unseeded pre-`sched2` inverse (reusing `orig_inv` when available).
  if (orig_inv != nullptr && static_cast<int>(orig_inv->size()) == n &&
      seen_perms.insert(*orig_inv).second) {
    perms_to_try.push_back(*orig_inv);
  } else {
    add_inv_perm({});
  }

  // 2. Targeted preferences moving a single candidate obstructor out of (or
  //    into) a load/store `[def, death]` window (`local-alloc.c:540-603, 990-1055`).
  auto is_mem_store_or_call = [&](int k) {
    const Insn& insn = alt0_reg.sched_block[static_cast<size_t>(k)];
    if (insn.kind == Insn::Kind::kCall) return true;
    const RtlExpr* s = SingleSetOf(insn.pn.pattern);
    return s != nullptr && s->SetDest().op == RtlOp::kMem;
  };
  auto is_mem_load_or_store_or_call = [&](int k) {
    const Insn& insn = alt0_reg.sched_block[static_cast<size_t>(k)];
    if (insn.kind == Insn::Kind::kCall) return true;
    bool has_mem = false;
    insn.pn.pattern.Visit([&](const RtlExpr& e) {
      if (e.op == RtlOp::kMem) has_mem = true;
    });
    return has_mem;
  };
  auto probe_move_before = [&](int o, int anchor) {
    std::vector<int> pref;
    pref.reserve(static_cast<size_t>(n));
    for (int k = 0; k < anchor; ++k) pref.push_back(k);
    pref.push_back(o);
    for (int k = anchor; k < n; ++k) {
      if (k != o) pref.push_back(k);
    }
    add_inv_perm(pref);
  };
  auto probe_move_after = [&](int o, int anchor) {
    std::vector<int> pref;
    pref.reserve(static_cast<size_t>(n));
    for (int k = 0; k <= anchor; ++k) {
      if (k != o) pref.push_back(k);
    }
    pref.push_back(o);
    for (int k = anchor + 1; k < n; ++k) pref.push_back(k);
    add_inv_perm(pref);
  };

  absl::btree_set<int> excluded_orig_ids;
  for (int i = 0; i < ctx.bounds.prologue_end; ++i) excluded_orig_ids.insert(i);
  for (int rel : ctx.excluded_prol) excluded_orig_ids.insert(ctx.bounds.prologue_end + rel);
  bool added_ident_pref = false;
  constexpr size_t kMaxEquivProbes = 6;
  size_t probes = 0;
  for (int i = ctx.bounds.prologue_end; i < ctx.bounds.epilogue_begin && probes < kMaxEquivProbes;
       ++i) {
    if (ctx.excluded_prol.contains(i - ctx.bounds.prologue_end)) continue;
    const RtlExpr* s = SingleSetOf(alt0_reg.sched_block[static_cast<size_t>(i)].pn.pattern);
    if (s == nullptr) continue;
    // Load `REG_EQUIV` obstructor probing.
    if (s->SetDest().op == RtlOp::kReg && s->SetSrc().op == RtlOp::kMem &&
        !s->SetSrc().children.empty() && !s->SetSrc().flags.volatil) {
      const int dst_r = s->SetDest().RegNo();
      if (dst_r < 0 || dst_r >= kMipsFirstPseudoRegister) continue;
      const bool has_equiv = HasMatchingMemRegEquivNote(
          alt0_reg.sched_block[static_cast<size_t>(i)], s->SetSrc(), ctx.stack_bounds);
      int death_idx = -1;
      for (int k = i + 1; k < ctx.bounds.epilogue_begin; ++k) {
        if (info[static_cast<size_t>(k)].deaths.contains(dst_r) ||
            info[static_cast<size_t>(k)].defs.contains(dst_r)) {
          death_idx = k;
          break;
        }
      }
      if (death_idx <= i) continue;
      if (!has_equiv) {
        for (int o = i + 1; o < death_idx && probes < kMaxEquivProbes; ++o) {
          if (!is_mem_store_or_call(o)) continue;
          if (!CanReach(reach, i, o)) {
            probe_move_before(o, i);
            ++probes;
          }
          if (!CanReach(reach, o, death_idx) && probes < kMaxEquivProbes) {
            probe_move_after(o, death_idx);
            ++probes;
          }
        }
      } else {
        if (!added_ident_pref && HasInWindowSpeculativeAddrRegInvalidator(
                                     i, s->SetSrc(), dst_r, ctx.bounds.epilogue_begin, info, ctx.mm,
                                     excluded_orig_ids)) {
          std::vector<int> ident_pref(static_cast<size_t>(n));
          std::iota(ident_pref.begin(), ident_pref.end(), 0);
          add_inv_perm(ident_pref);
          added_ident_pref = true;
        }
        for (int o = death_idx + 1; o < ctx.bounds.epilogue_begin && probes < kMaxEquivProbes;
             ++o) {
          if (!is_mem_store_or_call(o) || CanReach(reach, death_idx, o)) continue;
          probe_move_after(o, i);
          ++probes;
        }
      }
    } else if (s->SetDest().op == RtlOp::kMem && !s->SetDest().children.empty() &&
               !s->SetDest().flags.volatil && s->SetSrc().op == RtlOp::kReg &&
               !s->SetSrc().IsArgPointerReg()) {
      // Store `REG_EQUIV` obstructor probing (`[init_idx, i]` window).
      const int src_r = s->SetSrc().RegNo();
      if (src_r < 0 || src_r >= kMipsFirstPseudoRegister) continue;
      const int init_idx = FindUniqueInitPosForStoreInSeq(alt0_reg.sched_block, i, src_r, ctx.mm);
      if (init_idx < ctx.bounds.prologue_end) continue;
      const bool has_equiv = HasMatchingMemRegEquivNote(
          alt0_reg.sched_block[static_cast<size_t>(init_idx)], s->SetDest(), ctx.stack_bounds);
      if (!has_equiv) {
        for (int o = init_idx + 1; o < i && probes < kMaxEquivProbes; ++o) {
          if (!is_mem_load_or_store_or_call(o)) continue;
          if (!CanReach(reach, init_idx, o)) {
            probe_move_before(o, init_idx);
            ++probes;
          }
          if (!CanReach(reach, o, i) && probes < kMaxEquivProbes) {
            probe_move_after(o, i);
            ++probes;
          }
        }
      } else {
        for (int o = i + 1; o < ctx.bounds.epilogue_begin && probes < kMaxEquivProbes; ++o) {
          if (!is_mem_load_or_store_or_call(o) || CanReach(reach, i, o)) continue;
          probe_move_after(o, init_idx);
          ++probes;
        }
      }
    }
  }

  // 2b. Sink obstructed store initializers directly before their dying stores
  //     to clear multi-obstructor `(init_idx, store_idx)` windows in one shot.
  {
    std::vector<int> ident(static_cast<size_t>(n));
    std::iota(ident.begin(), ident.end(), 0);
    const std::vector<std::pair<int, int>> store_pairs =
        CollectObstructedStoreInitPairsInPerm(alt0_reg.sched_block, ident, ctx);
    if (!store_pairs.empty()) {
      add_inv_perm(BuildSinkStoreInitsPref(ident, store_pairs));
      if (store_pairs.size() >= 2) {
        for (const auto& pair : store_pairs) {
          add_inv_perm(BuildSinkStoreInitsPref(ident, {pair}));
        }
      }
    }
  }

  for (const std::vector<int>& perm : perms_to_try) {
    if (out->size() >= max_alts) break;
    std::vector<Insn> verified_base;
    absl::btree_set<int> touched;
    if (!VerifyPureReaderTransfersPureSched2(alt0_reg.sched_block, info, {}, perm, ctx,
                                             &verified_base, &touched)) {
      continue;
    }
    RtlBasicBlock cand_blk = alt0_blk;
    CommitAttributedNotesToBlock(alt0_reg, verified_base, touched, &cand_blk);
    if (seen->insert(cand_blk.instructions).second) {
      out->push_back(std::move(cand_blk));
    }
  }
}

std::vector<PureReaderTransferSpec> CollectPureReaderDeadTransfersForCandidate(
    absl::Span<const Insn> base_block, absl::Span<const InsnRegReadDefDeaths> info,
    absl::Span<const int> cand_in_base, absl::Span<const int> pos_in_cand,
    const PostReloadBodyBounds& bounds, const MachineModel& mm) {
  std::vector<PureReaderTransferSpec> transfers;
  const int prologue_end = bounds.prologue_end;
  const int epilogue_begin = bounds.epilogue_begin;
  for (int i = prologue_end; i < epilogue_begin; ++i) {
    if (info[static_cast<size_t>(i)].is_call_or_use) continue;
    const auto& notes = base_block[static_cast<size_t>(i)].pn.reg_notes;
    for (size_t ni = 0; ni < notes.size(); ++ni) {
      const RtlRegNote& note = notes[ni];
      if (note.kind != RtlMachineMode::kRegDead || note.datum.op != RtlOp::kReg) continue;
      const int r = note.datum.RegNo();
      if (r < 2 || r >= kMipsFirstPseudoRegister || r == 28 || r == kMipsStackPointerRegno) {
        continue;
      }
      const int nr = std::max(1, mm.HardRegNRegs(r, note.datum.mode));
      bool i_defs_r = false;
      for (int w = 0; w < nr; ++w) {
        if (info[static_cast<size_t>(i)].defs.contains(r + w)) i_defs_r = true;
      }
      if (i_defs_r) continue;

      int last_reader = -1;
      for (int p = pos_in_cand[static_cast<size_t>(i)] + 1; p < epilogue_begin; ++p) {
        const int m = cand_in_base[static_cast<size_t>(p)];
        bool m_defs_r = false;
        for (int w = 0; w < nr; ++w) {
          if (info[static_cast<size_t>(m)].defs.contains(r + w)) m_defs_r = true;
        }
        if (m_defs_r) break;
        bool m_reads_all = true;
        for (int w = 0; w < nr; ++w) {
          if (!info[static_cast<size_t>(m)].reads.contains(r + w)) m_reads_all = false;
        }
        if (m_reads_all) last_reader = m;
      }
      if (last_reader < 0 || last_reader >= i ||
          info[static_cast<size_t>(last_reader)].is_call_or_use) {
        continue;
      }
      bool bad = false;
      for (int w = 0; w < nr; ++w) {
        if (info[static_cast<size_t>(last_reader)].deaths.contains(r + w)) bad = true;
      }
      for (int k = last_reader + 1; k < i && !bad; ++k) {
        for (int w = 0; w < nr; ++w) {
          if (info[static_cast<size_t>(k)].defs.contains(r + w)) bad = true;
        }
      }
      if (bad) continue;
      if (IsCrossClassFprToGprCopyReloadInheritedRead(
              base_block, cand_in_base, pos_in_cand[static_cast<size_t>(i)],
              pos_in_cand[static_cast<size_t>(last_reader)], r, mm) ||
          IsSpillStoreCopyReloadInheritedRead(
              base_block, cand_in_base, pos_in_cand[static_cast<size_t>(i)],
              pos_in_cand[static_cast<size_t>(last_reader)], r, mm)) {
        continue;
      }
      transfers.push_back(PureReaderTransferSpec{
          .from_idx = i,
          .to_idx = last_reader,
          .regno = r,
          .note_idx = ni,
          .note = note,
      });
    }
  }
  return transfers;
}

void CollectPreimageImpliedPureReaderCandidates(const RtlBasicBlock& alt0_blk,
                                                const ParsedSchedRegion& alt0_reg,
                                                absl::Span<const InsnRegReadDefDeaths> info,
                                                const PureSched2BlockCtx& ctx,
                                                const std::vector<int>* orig_inv, size_t max_alts,
                                                absl::btree_set<std::vector<std::string>>* seen,
                                                std::vector<RtlBasicBlock>* out) {
  const int n = static_cast<int>(alt0_reg.sched_block.size());
  std::vector<std::vector<int>> perms;
  absl::btree_set<std::vector<int>> seen_perms;
  auto add_perm = [&](const std::vector<int>& p) {
    if (static_cast<int>(p.size()) == n && seen_perms.insert(p).second) {
      perms.push_back(p);
    }
  };
  if (orig_inv != nullptr && static_cast<int>(orig_inv->size()) == n) {
    add_perm(*orig_inv);
  } else if (auto inv = InvertBlockOrder(alt0_reg.sched_block, ctx.facts_s2, ctx.mm, Phase::kSched2,
                                         ctx.live_at_end_s2, {}, ctx.reload_adjacent);
             inv.has_value()) {
    add_perm(*inv);
  }
  if (!ctx.reload_adjacent.empty()) {
    if (auto inv = InvertBlockOrder(alt0_reg.sched_block, ctx.facts_s2, ctx.mm, Phase::kSched2,
                                    ctx.live_at_end_s2, {}, {});
        inv.has_value()) {
      add_perm(*inv);
    }
  }
  // Reverse-body preference discovers `kSched2`-hoisted pure-reader inversions
  // (including arbitrary-arity simultaneous transfers across large blocks).
  {
    std::vector<int> rev_pref(static_cast<size_t>(n));
    std::iota(rev_pref.begin(), rev_pref.end(), 0);
    std::reverse(rev_pref.begin() + ctx.bounds.prologue_end,
                 rev_pref.begin() + ctx.bounds.epilogue_begin);
    if (auto inv = InvertBlockOrder(alt0_reg.sched_block, ctx.facts_s2, ctx.mm, Phase::kSched2,
                                    ctx.live_at_end_s2, rev_pref, ctx.reload_adjacent);
        inv.has_value()) {
      add_perm(*inv);
    }
  }
  for (const InvertedRegDeadSeedMode mode :
       {InvertedRegDeadSeedMode::kDeferAfterReaders, InvertedRegDeadSeedMode::kPullBeforeDead}) {
    if (auto seed = BuildInvertedRegDeadSeedOrderInBase(
            alt0_reg.sched_block, ctx.bounds.prologue_end, ctx.bounds.epilogue_begin, ctx.facts_s2,
            ctx.mm, mode, ctx.excluded_prol);
        seed.has_value()) {
      if (auto inv = InvertBlockOrder(alt0_reg.sched_block, ctx.facts_s2, ctx.mm, Phase::kSched2,
                                      ctx.live_at_end_s2, *seed, ctx.reload_adjacent);
          inv.has_value()) {
        add_perm(*inv);
      }
    }
  }

  // Sort preimage-implied transfer sets by descending transfer count so
  // simultaneous multi-register transfers rank ahead of single-register subsets.
  struct ImpliedPermTransfers {
    const std::vector<int>* perm = nullptr;
    std::vector<PureReaderTransferSpec> transfers;
  };
  std::vector<ImpliedPermTransfers> implied_all;
  for (const std::vector<int>& perm : perms) {
    std::vector<int> pos_in_cand(static_cast<size_t>(n), -1);
    for (int p = 0; p < n; ++p) pos_in_cand[static_cast<size_t>(perm[static_cast<size_t>(p)])] = p;
    std::vector<PureReaderTransferSpec> transfers = CollectPureReaderDeadTransfersForCandidate(
        alt0_reg.sched_block, info, perm, pos_in_cand, ctx.bounds, ctx.mm);
    if (!transfers.empty()) {
      implied_all.push_back(ImpliedPermTransfers{.perm = &perm, .transfers = std::move(transfers)});
    }
  }
  std::stable_sort(implied_all.begin(), implied_all.end(),
                   [](const ImpliedPermTransfers& a, const ImpliedPermTransfers& b) {
                     return a.transfers.size() > b.transfers.size();
                   });

  for (const ImpliedPermTransfers& entry : implied_all) {
    if (out->size() >= max_alts) break;
    const std::vector<int>& perm = *entry.perm;
    const std::vector<PureReaderTransferSpec>& transfers = entry.transfers;
    auto try_set = [&](absl::Span<const PureReaderTransferSpec> tset) {
      if (out->size() >= max_alts) return;
      std::vector<Insn> verified_base;
      absl::btree_set<int> touched;
      if (!VerifyPureReaderTransfersPureSched2(alt0_reg.sched_block, info, tset, perm, ctx,
                                               &verified_base, &touched)) {
        return;
      }
      RtlBasicBlock cand_blk = alt0_blk;
      CommitAttributedNotesToBlock(alt0_reg, verified_base, touched, &cand_blk);
      std::vector<Insn> sunk_base;
      absl::btree_set<int> sunk_touched;
      if (TryVerifyWithSunkObstructedStoreInits(alt0_reg.sched_block, info, tset, perm,
                                                verified_base, ctx, ctx.reload_adjacent, &sunk_base,
                                                &sunk_touched)) {
        RtlBasicBlock sunk_blk = alt0_blk;
        CommitAttributedNotesToBlock(alt0_reg, sunk_base, sunk_touched, &sunk_blk);
        if (seen->insert(sunk_blk.instructions).second) {
          out->push_back(std::move(sunk_blk));
        }
      }
      if (out->size() < max_alts && seen->insert(cand_blk.instructions).second) {
        out->push_back(std::move(cand_blk));
      }
    };
    try_set(transfers);
    if (transfers.size() >= 2) {
      // Prioritize single-transfer candidates that also repair or strip a
      // `REG_EQUIV` note (`touched.size() > 2`) ahead of pure-`REG_DEAD`-only
      // singletons, since `REG_EQUIV` changes directly govern `local-alloc`
      // equivalence substitution and `kSched1` register liveness.
      std::vector<RtlBasicBlock> equiv_singles;
      std::vector<RtlBasicBlock> dead_only_singles;
      for (const PureReaderTransferSpec& sp : transfers) {
        std::vector<Insn> verified_base;
        absl::btree_set<int> touched;
        if (!VerifyPureReaderTransfersPureSched2(alt0_reg.sched_block, info,
                                                 absl::MakeConstSpan(&sp, 1), perm, ctx,
                                                 &verified_base, &touched)) {
          continue;
        }
        RtlBasicBlock cand_blk = alt0_blk;
        CommitAttributedNotesToBlock(alt0_reg, verified_base, touched, &cand_blk);
        if (touched.size() > 2) {
          equiv_singles.push_back(std::move(cand_blk));
        } else {
          dead_only_singles.push_back(std::move(cand_blk));
        }
      }
      for (RtlBasicBlock& cand_blk : equiv_singles) {
        if (out->size() >= max_alts) break;
        if (seen->insert(cand_blk.instructions).second) {
          out->push_back(std::move(cand_blk));
        }
      }
      for (RtlBasicBlock& cand_blk : dead_only_singles) {
        if (out->size() >= max_alts) break;
        if (seen->insert(cand_blk.instructions).second) {
          out->push_back(std::move(cand_blk));
        }
      }
    }
  }
}

void AppendPureReaderMultiSiteCombos(
    const RtlBasicBlock& alt0_blk, const ParsedSchedRegion& alt0_reg,
    absl::Span<const InsnRegReadDefDeaths> info, const PureSched2BlockCtx& ctx,
    const std::vector<PureReaderTransferSpec>& verified_singles,
    const absl::btree_map<std::pair<int, int>, PureReaderTransferSpec>&
        first_verified_by_live_range,
    const absl::btree_set<std::pair<int, int>>& equiv_verified_live_ranges, bool alt0_repaired,
    size_t pre_step3_size, size_t max_alts, size_t max_distinct_live_range_combos,
    absl::btree_set<std::vector<std::string>>* seen, std::vector<RtlBasicBlock>* out) {
  const int n = static_cast<int>(alt0_reg.sched_block.size());
  std::vector<std::vector<PureReaderTransferSpec>> combos;
  size_t front_combo_count = 0;
  if (first_verified_by_live_range.size() <= max_distinct_live_range_combos) {
    std::vector<PureReaderTransferSpec> all_dist;
    std::vector<PureReaderTransferSpec> equiv_dist;
    for (const auto& [key, sp] : first_verified_by_live_range) {
      all_dist.push_back(sp);
      if (equiv_verified_live_ranges.contains(key)) {
        equiv_dist.push_back(sp);
      }
    }
    if (equiv_dist.size() >= 2 && equiv_dist.size() < all_dist.size()) {
      combos.push_back(std::move(equiv_dist));
      ++front_combo_count;
    }
    combos.push_back(all_dist);
    ++front_combo_count;
    // When 3+ live-range sites verified, also include leave-one-out subsets
    // ordered by descending `from_idx` so a spurious trailing transfer never
    // masks the exact multi-transfer subset.
    if (all_dist.size() >= 3) {
      std::vector<size_t> drop_order(all_dist.size());
      std::iota(drop_order.begin(), drop_order.end(), 0);
      std::sort(drop_order.begin(), drop_order.end(), [&](size_t a, size_t b_idx) {
        if (all_dist[a].from_idx != all_dist[b_idx].from_idx) {
          return all_dist[a].from_idx > all_dist[b_idx].from_idx;
        }
        return all_dist[a].regno > all_dist[b_idx].regno;
      });
      for (size_t drop_i : drop_order) {
        std::vector<PureReaderTransferSpec> sub;
        sub.reserve(all_dist.size() - 1);
        for (size_t k = 0; k < all_dist.size(); ++k) {
          if (k != drop_i) sub.push_back(all_dist[k]);
        }
        combos.push_back(std::move(sub));
      }
    }
  }
  auto live_ranges_disjoint = [](const PureReaderTransferSpec& x, const PureReaderTransferSpec& y) {
    if (x.regno != y.regno) return true;
    return std::max(x.from_idx, x.to_idx) < std::min(y.from_idx, y.to_idx) ||
           std::max(y.from_idx, y.to_idx) < std::min(x.from_idx, x.to_idx);
  };
  for (size_t a = 0; a < verified_singles.size() && combos.size() < 18; ++a) {
    for (size_t c = a + 1; c < verified_singles.size() && combos.size() < 18; ++c) {
      if (live_ranges_disjoint(verified_singles[a], verified_singles[c])) {
        combos.push_back({verified_singles[a], verified_singles[c]});
      }
    }
  }
  std::vector<RtlBasicBlock> front_combo_blks;
  std::vector<RtlBasicBlock> trailing_combo_blks;
  const size_t insert_pos =
      std::min(out->size(), std::min(pre_step3_size, alt0_repaired ? size_t{2} : size_t{1}));
  const bool try_without_adj = !ctx.reload_adjacent.empty();
  for (size_t ci = 0; ci < combos.size(); ++ci) {
    const std::vector<PureReaderTransferSpec>& combo = combos[ci];
    const bool is_front_combo = (ci < front_combo_count);
    if (out->size() + front_combo_blks.size() + trailing_combo_blks.size() >= max_alts) {
      break;
    }
    std::vector<Insn> trial_base = alt0_reg.sched_block;
    bool applied_all = true;
    for (const PureReaderTransferSpec& sp : combo) {
      auto& fnotes = trial_base[static_cast<size_t>(sp.from_idx)].pn.reg_notes;
      auto fit = std::find_if(fnotes.begin(), fnotes.end(), [&](const RtlRegNote& rn) {
        return rn.kind == RtlMachineMode::kRegDead && rn.datum.op == RtlOp::kReg &&
               rn.datum.RegNo() == sp.regno && rn.datum.mode == sp.note.datum.mode;
      });
      if (fit == fnotes.end()) {
        applied_all = false;
        break;
      }
      RtlRegNote moved = *fit;
      fnotes.erase(fit);
      trial_base[static_cast<size_t>(sp.to_idx)].pn.reg_notes.push_back(std::move(moved));
    }
    if (!applied_all) continue;
    bool committed_combo = false;
    for (const InvertedRegDeadSeedMode mode :
         {InvertedRegDeadSeedMode::kDeferAfterReaders,
          InvertedRegDeadSeedMode::kDeferAfterReadersPullEquiv,
          InvertedRegDeadSeedMode::kPullBeforeDead, InvertedRegDeadSeedMode::kHoistEarliest}) {
      const std::optional<std::vector<int>> seed = BuildInvertedRegDeadSeedOrderInBase(
          trial_base, ctx.bounds.prologue_end, ctx.bounds.epilogue_begin, ctx.facts_s2, ctx.mm,
          mode, ctx.excluded_prol);
      if (!seed.has_value()) continue;
      for (int adj_pass = 0; adj_pass < (try_without_adj ? 2 : 1); ++adj_pass) {
        const absl::Span<const AdjacentPair> adj = (adj_pass == 0)
                                                       ? absl::MakeConstSpan(ctx.reload_adjacent)
                                                       : absl::Span<const AdjacentPair>{};
        const std::optional<std::vector<int>> cand_perm = InvertBlockOrder(
            trial_base, ctx.facts_s2, ctx.mm, Phase::kSched2, ctx.live_at_end_s2, *seed, adj);
        if (!cand_perm.has_value()) continue;
        std::vector<Insn> verified_base;
        absl::btree_set<int> touched;
        std::vector<PureReaderTransferSpec> active_combo = combo;
        bool verified_ok = VerifyPureReaderTransfersPureSched2(
            alt0_reg.sched_block, info, active_combo, *cand_perm, ctx, &verified_base, &touched);
        if (!verified_ok && is_front_combo) {
          std::vector<int> pos_in_cand(static_cast<size_t>(n), -1);
          for (int p = 0; p < n; ++p) {
            pos_in_cand[static_cast<size_t>((*cand_perm)[static_cast<size_t>(p)])] = p;
          }
          const std::vector<PureReaderTransferSpec> implied =
              CollectPureReaderDeadTransfersForCandidate(alt0_reg.sched_block, info, *cand_perm,
                                                         pos_in_cand, ctx.bounds, ctx.mm);
          const bool covers_combo = std::all_of(combo.begin(), combo.end(), [&](const auto& sp) {
            return std::any_of(implied.begin(), implied.end(), [&](const auto& isp) {
              return isp.regno == sp.regno && isp.from_idx == sp.from_idx &&
                     isp.to_idx == sp.to_idx;
            });
          });
          if (covers_combo && implied.size() > combo.size()) {
            verified_ok = VerifyPureReaderTransfersPureSched2(
                alt0_reg.sched_block, info, implied, *cand_perm, ctx, &verified_base, &touched);
            if (verified_ok) active_combo = implied;
          }
        }
        if (!verified_ok) {
          continue;
        }
        auto commit_combo_blk = [&](RtlBasicBlock cand_blk) {
          if (seen->insert(cand_blk.instructions).second) {
            if (is_front_combo) {
              front_combo_blks.push_back(std::move(cand_blk));
            } else {
              trailing_combo_blks.push_back(std::move(cand_blk));
            }
          } else if (is_front_combo) {
            for (size_t oi = insert_pos; oi < out->size(); ++oi) {
              if ((*out)[oi].instructions == cand_blk.instructions) {
                front_combo_blks.push_back(std::move((*out)[oi]));
                out->erase(out->begin() + static_cast<std::ptrdiff_t>(oi));
                break;
              }
            }
          }
        };
        {
          std::vector<Insn> sunk_base;
          absl::btree_set<int> sunk_touched;
          if (TryVerifyWithSunkObstructedStoreInits(alt0_reg.sched_block, info, active_combo,
                                                    *cand_perm, verified_base, ctx, adj, &sunk_base,
                                                    &sunk_touched)) {
            RtlBasicBlock sunk_blk = alt0_blk;
            CommitAttributedNotesToBlock(alt0_reg, sunk_base, sunk_touched, &sunk_blk);
            commit_combo_blk(std::move(sunk_blk));
          }
        }
        RtlBasicBlock cand_blk = alt0_blk;
        CommitAttributedNotesToBlock(alt0_reg, verified_base, touched, &cand_blk);
        commit_combo_blk(std::move(cand_blk));
        committed_combo = true;
        break;
      }
      if (committed_combo) break;
    }
  }
  if (!front_combo_blks.empty()) {
    const size_t clamped_pos = std::min(insert_pos, out->size());
    out->insert(out->begin() + static_cast<std::ptrdiff_t>(clamped_pos),
                std::make_move_iterator(front_combo_blks.begin()),
                std::make_move_iterator(front_combo_blks.end()));
  }
  for (RtlBasicBlock& blk : trailing_combo_blks) {
    if (out->size() >= max_alts) break;
    out->push_back(std::move(blk));
  }
}

std::vector<RtlBasicBlock> EnumerateStage2PureReaderCandidatesForBlock(
    const RtlBasicBlock& orig_blk, size_t b, const RegFacts& facts_s2, const MachineModel& mm,
    const PostReloadStackBounds& stack_bounds, const absl::btree_set<int>& live_at_end_s2,
    const absl::btree_set<size_t>& split_rmw_orig_idxs, const std::vector<int>* orig_inv = nullptr,
    size_t max_alts = kMaxStage2PureReaderAlts, bool alt0_only = false,
    size_t* first_step3_idx_out = nullptr) {
  std::vector<RtlBasicBlock> out;
  if (BlockHasSequenceInsn(orig_blk)) {
    out.push_back(orig_blk);
    return out;
  }
  const ParsedSchedRegion orig_reg = ParseBlockForSchedModel(orig_blk, b, Phase::kSched2);
  if (!orig_reg.valid || orig_reg.has_mid_block_loop_barrier || orig_reg.sched_block.size() <= 1) {
    out.push_back(orig_blk);
    return out;
  }
  const PostReloadBodyBounds bounds = FindPostReloadBodyBounds(orig_reg.sched_block, b);
  if (bounds.epilogue_begin - bounds.prologue_end <= 1) {
    out.push_back(orig_blk);
    return out;
  }
  const absl::btree_set<int> excluded_prol =
      FindInterleavedPrologueSaveBodyIndices(orig_reg.sched_block, bounds, b, mm);
  const std::vector<AdjacentPair> reload_adjacent =
      CollectStage2ReloadAdjacent(orig_reg.sched_block, mm, stack_bounds);
  absl::btree_set<int> split_rmw_sched_ids;
  for (int si = 0; si < static_cast<int>(orig_reg.sched_orig_indices.size()); ++si) {
    if (split_rmw_orig_idxs.contains(orig_reg.sched_orig_indices[static_cast<size_t>(si)])) {
      split_rmw_sched_ids.insert(si);
    }
  }
  const PureSched2BlockCtx ctx{
      .block_idx = b,
      .bounds = bounds,
      .stack_bounds = stack_bounds,
      .excluded_prol = excluded_prol,
      .split_rmw_sched_ids = split_rmw_sched_ids,
      .facts_s2 = facts_s2,
      .mm = mm,
      .live_at_end_s2 = live_at_end_s2,
      .reload_adjacent = reload_adjacent,
  };

  // Step 1 (`alt = 0`): run pure post-reload `local-alloc` lower-order conflict repair.
  std::vector<Insn> alt0_insns = orig_reg.sched_block;
  absl::btree_set<int> alt0_touched;
  std::vector<int> alt0_cand;
  const bool alt0_repaired = TryRepairCombineRegsPureReaderRegDeadConflictsPureSched2(
      ctx, orig_inv, &alt0_insns, &alt0_touched, &alt0_cand);
  RtlBasicBlock alt0_blk = orig_blk;
  if (alt0_repaired && !alt0_touched.empty()) {
    CommitAttributedNotesToBlock(orig_reg, alt0_insns, alt0_touched, &alt0_blk);
  }
  absl::btree_set<std::vector<std::string>> seen;
  out.push_back(alt0_blk);
  seen.insert(alt0_blk.instructions);
  if (alt0_only) return out;
  // If `alt = 0` applied a repair, keep the un-repaired `orig_blk` as `alt = 1`
  // so CBJ can cleanly undo a repair if Stage 6 rejects it.
  if (alt0_repaired && seen.insert(orig_blk.instructions).second) {
    out.push_back(orig_blk);
  }

  const ParsedSchedRegion alt0_reg =
      alt0_repaired ? ParseBlockForSchedModel(alt0_blk, b, Phase::kSched2) : orig_reg;
  if (!alt0_reg.valid || alt0_reg.sched_block.size() != orig_reg.sched_block.size()) return out;
  const int n = static_cast<int>(alt0_reg.sched_block.size());
  std::vector<InsnRegReadDefDeaths> info(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) {
    info[static_cast<size_t>(i)] =
        CollectInsnRegReadDefDeaths(alt0_reg.sched_block[static_cast<size_t>(i)], mm);
  }
  const DepGraph g_s2 = sched_model::detail::AnalyzeWithoutPendingListFlushCap(
      alt0_reg.sched_block, facts_s2, mm, Phase::kSched2);
  const std::vector<std::vector<uint64_t>> reach =
      ComputeSched2Reachability(alt0_reg.sched_block, g_s2, mm, bounds.prologue_end, excluded_prol);

  // Step 2a: Preimage-implied (possibly multi-register) pure-reader transfers.
  CollectPreimageImpliedPureReaderCandidates(
      alt0_blk, alt0_reg, info, ctx, alt0_repaired ? nullptr : orig_inv, max_alts, &seen, &out);

  // Step 2b: Pure-`REG_EQUIV` obstructed/spurious edits without `REG_DEAD` transfer.
  CollectPureEquivOnlyCandidatesForBlock(alt0_blk, alt0_reg, info, reach, ctx,
                                         alt0_repaired ? nullptr : orig_inv, max_alts, &seen, &out);

  // Step 3: Enumerate single pure-reader `(REG_DEAD r)` transfers (`from_idx -> to_idx`),
  // scanning nearest non-dominated reader `j` per `(i, r)` across the whole block first
  // so large blocks never starve later-block transfers, while reserving 2 slots for Step 4
  // simultaneous multi-register combos.
  std::vector<int> base_order(static_cast<size_t>(n));
  if (alt0_repaired && static_cast<int>(alt0_cand.size()) == n) {
    base_order = alt0_cand;
  } else {
    std::iota(base_order.begin(), base_order.end(), 0);
  }
  std::vector<PureReaderTransferSpec> nearest_pairs;
  std::vector<PureReaderTransferSpec> farther_pairs;
  for (int i = bounds.prologue_end; i < bounds.epilogue_begin; ++i) {
    if (info[static_cast<size_t>(i)].is_call_or_use) continue;
    const auto& notes = alt0_reg.sched_block[static_cast<size_t>(i)].pn.reg_notes;
    for (size_t ni = 0; ni < notes.size(); ++ni) {
      const RtlRegNote& note = notes[ni];
      if (note.kind != RtlMachineMode::kRegDead || note.datum.op != RtlOp::kReg) continue;
      const int r = note.datum.RegNo();
      if (r < 2 || r >= kMipsFirstPseudoRegister || r == 28 || r == kMipsStackPointerRegno) {
        continue;
      }
      const int nr = std::max(1, mm.HardRegNRegs(r, note.datum.mode));
      bool i_defs_r = false;
      for (int w = 0; w < nr; ++w) {
        if (info[static_cast<size_t>(i)].defs.contains(r + w)) i_defs_r = true;
      }
      if (i_defs_r) continue;

      bool pushed_nearest = false;
      for (int j = i - 1; j >= bounds.prologue_end; --j) {
        bool j_defs_r = false;
        for (int w = 0; w < nr; ++w) {
          if (info[static_cast<size_t>(j)].defs.contains(r + w)) j_defs_r = true;
        }
        if (j_defs_r) break;
        if (info[static_cast<size_t>(j)].is_call_or_use || CanReach(reach, j, i)) continue;
        bool j_reads_all = true, j_already_dead = false;
        for (int w = 0; w < nr; ++w) {
          if (!info[static_cast<size_t>(j)].reads.contains(r + w)) j_reads_all = false;
          if (info[static_cast<size_t>(j)].deaths.contains(r + w)) j_already_dead = true;
        }
        if (!j_reads_all || j_already_dead) continue;
        // O(1) dominance pruning: if any later reader `m` of `r` is reachable from `j`,
        // `m` cannot precede `j` in `kSched2` so `r` cannot die at `j`.
        bool blocked_by_mid_reader = false;
        for (int m = j + 1; m < i; ++m) {
          bool m_reads_r = false;
          for (int w = 0; w < nr; ++w) {
            if (info[static_cast<size_t>(m)].reads.contains(r + w)) m_reads_r = true;
          }
          if (m_reads_r && CanReach(reach, j, m)) {
            blocked_by_mid_reader = true;
            break;
          }
        }
        if (blocked_by_mid_reader) continue;
        PureReaderTransferSpec spec{
            .from_idx = i, .to_idx = j, .regno = r, .note_idx = ni, .note = note};
        if (!pushed_nearest) {
          nearest_pairs.push_back(std::move(spec));
          pushed_nearest = true;
        } else {
          farther_pairs.push_back(std::move(spec));
        }
      }
    }
  }

  // Prioritize tightest pure-reader hoist spans (`from_idx - to_idx`) first so
  // genuine local `sched2` hoists rank ahead of speculative block-spanning swaps.
  std::stable_sort(nearest_pairs.begin(), nearest_pairs.end(),
                   [](const PureReaderTransferSpec& a, const PureReaderTransferSpec& b_spec) {
                     return (a.from_idx - a.to_idx) < (b_spec.from_idx - b_spec.to_idx);
                   });
  std::vector<PureReaderTransferSpec> all_pair_specs = std::move(nearest_pairs);
  all_pair_specs.insert(all_pair_specs.end(), std::make_move_iterator(farther_pairs.begin()),
                        std::make_move_iterator(farther_pairs.end()));

  const size_t pre_step3_size = out.size();
  const size_t step3_cap = (max_alts >= 6) ? (max_alts - 2) : max_alts;
  const size_t step3_budget = (step3_cap > pre_step3_size) ? (step3_cap - pre_step3_size) : 0;
  std::vector<RtlBasicBlock> step3_equiv_blks;
  std::vector<RtlBasicBlock> step3_plain_blks;
  absl::btree_set<std::vector<std::string>> step3_queued;
  std::vector<PureReaderTransferSpec> verified_singles;
  absl::btree_map<std::pair<int, int>, PureReaderTransferSpec> first_verified_by_live_range;
  absl::btree_set<std::pair<int, int>> equiv_verified_live_ranges;
  constexpr size_t kMaxPureReaderTransferProbes = 96;
  constexpr size_t kMaxDistinctLiveRangeCombos = 12;
  size_t transfer_probes = 0;

  for (const PureReaderTransferSpec& spec : all_pair_specs) {
    if (transfer_probes >= kMaxPureReaderTransferProbes) break;
    // Continue probing new `(regno, live-range death)` sites and `REG_EQUIV`-
    // modifying singletons even after plain singles fill `step3_budget`.
    if (step3_equiv_blks.size() >= step3_budget &&
        first_verified_by_live_range.contains({spec.regno, spec.from_idx})) {
      continue;
    }
    if (first_verified_by_live_range.size() >= kMaxDistinctLiveRangeCombos &&
        step3_equiv_blks.size() >= step3_budget) {
      break;
    }

    std::vector<Insn> trial_base = alt0_reg.sched_block;
    auto& fnotes = trial_base[static_cast<size_t>(spec.from_idx)].pn.reg_notes;
    fnotes.erase(fnotes.begin() + static_cast<std::ptrdiff_t>(spec.note_idx));
    trial_base[static_cast<size_t>(spec.to_idx)].pn.reg_notes.push_back(spec.note);

    const std::vector<std::vector<int>> prefs =
        BuildPureReaderTransferPrefOrders(trial_base, info, spec, base_order, reach, ctx);
    bool found_for_pair = false;
    const bool try_without_adj = !reload_adjacent.empty();
    for (const std::vector<int>& pref : prefs) {
      for (int adj_pass = 0; adj_pass < (try_without_adj ? 2 : 1); ++adj_pass) {
        ++transfer_probes;
        const absl::Span<const AdjacentPair> adj = (adj_pass == 0)
                                                       ? absl::MakeConstSpan(reload_adjacent)
                                                       : absl::Span<const AdjacentPair>{};
        const std::optional<std::vector<int>> cand_perm =
            InvertBlockOrder(trial_base, facts_s2, mm, Phase::kSched2, live_at_end_s2, pref, adj);
        if (!cand_perm.has_value()) continue;
        std::vector<Insn> verified_base;
        absl::btree_set<int> touched;
        std::vector<PureReaderTransferSpec> verified_specs;
        std::vector<int> verified_perm = *cand_perm;
        if (VerifyPureReaderTransfersPureSched2(alt0_reg.sched_block, info, {spec}, *cand_perm, ctx,
                                                &verified_base, &touched)) {
          verified_specs.push_back(spec);
        } else {
          // Moving `spec.to_idx` after `spec.from_idx` can simultaneously invert a
          // coupled pure-reader death on another register read by `spec.to_idx`;
          // verify the full set of transfers implied by `*cand_perm`.
          std::vector<int> pos_in_cand(static_cast<size_t>(n), -1);
          for (int p = 0; p < n; ++p) {
            pos_in_cand[static_cast<size_t>((*cand_perm)[static_cast<size_t>(p)])] = p;
          }
          const std::vector<PureReaderTransferSpec> implied =
              CollectPureReaderDeadTransfersForCandidate(alt0_reg.sched_block, info, *cand_perm,
                                                         pos_in_cand, bounds, mm);
          const bool has_spec = std::any_of(implied.begin(), implied.end(), [&](const auto& sp) {
            return sp.regno == spec.regno && sp.from_idx == spec.from_idx &&
                   sp.to_idx == spec.to_idx;
          });
          if (implied.size() >= 2 && has_spec) {
            if (VerifyPureReaderTransfersPureSched2(alt0_reg.sched_block, info, implied, *cand_perm,
                                                    ctx, &verified_base, &touched)) {
              verified_specs = implied;
            } else {
              std::vector<Insn> imp_base = alt0_reg.sched_block;
              bool applied_imp = true;
              for (const PureReaderTransferSpec& isp : implied) {
                auto& inotes = imp_base[static_cast<size_t>(isp.from_idx)].pn.reg_notes;
                auto iit = std::find_if(inotes.begin(), inotes.end(), [&](const RtlRegNote& rn) {
                  return rn.kind == RtlMachineMode::kRegDead && rn.datum.op == RtlOp::kReg &&
                         rn.datum.RegNo() == isp.regno && rn.datum.mode == isp.note.datum.mode;
                });
                if (iit == inotes.end()) {
                  applied_imp = false;
                  break;
                }
                RtlRegNote moved = *iit;
                inotes.erase(iit);
                imp_base[static_cast<size_t>(isp.to_idx)].pn.reg_notes.push_back(std::move(moved));
              }
              if (applied_imp) {
                if (auto imp_perm = InvertBlockOrder(imp_base, facts_s2, mm, Phase::kSched2,
                                                     live_at_end_s2, *cand_perm, adj);
                    imp_perm.has_value() &&
                    VerifyPureReaderTransfersPureSched2(alt0_reg.sched_block, info, implied,
                                                        *imp_perm, ctx, &verified_base, &touched)) {
                  verified_specs = implied;
                  verified_perm = std::move(*imp_perm);
                }
              }
            }
          }
        }
        if (verified_specs.empty()) continue;
        absl::btree_set<int> transfer_indices;
        for (const PureReaderTransferSpec& vsp : verified_specs) {
          transfer_indices.insert(vsp.from_idx);
          transfer_indices.insert(vsp.to_idx);
        }
        const bool modifies_equiv = touched.size() > transfer_indices.size();
        {
          std::vector<Insn> sunk_base;
          absl::btree_set<int> sunk_touched;
          if (TryVerifyWithSunkObstructedStoreInits(alt0_reg.sched_block, info, verified_specs,
                                                    verified_perm, verified_base, ctx, adj,
                                                    &sunk_base, &sunk_touched)) {
            RtlBasicBlock sunk_blk = alt0_blk;
            CommitAttributedNotesToBlock(alt0_reg, sunk_base, sunk_touched, &sunk_blk);
            if (!seen.contains(sunk_blk.instructions) &&
                step3_queued.insert(sunk_blk.instructions).second) {
              step3_equiv_blks.push_back(std::move(sunk_blk));
            }
          }
        }
        if (modifies_equiv || step3_plain_blks.size() < step3_budget) {
          RtlBasicBlock cand_blk = alt0_blk;
          CommitAttributedNotesToBlock(alt0_reg, verified_base, touched, &cand_blk);
          if (!seen.contains(cand_blk.instructions) &&
              step3_queued.insert(cand_blk.instructions).second) {
            if (modifies_equiv) {
              step3_equiv_blks.push_back(std::move(cand_blk));
            } else {
              step3_plain_blks.push_back(std::move(cand_blk));
            }
          }
        }
        for (const PureReaderTransferSpec& vsp : verified_specs) {
          verified_singles.push_back(vsp);
          first_verified_by_live_range.try_emplace({vsp.regno, vsp.from_idx}, vsp);
          if (verified_specs.size() == 1 && modifies_equiv) {
            equiv_verified_live_ranges.insert({vsp.regno, vsp.from_idx});
          }
        }
        found_for_pair = true;
        break;
      }
      if (found_for_pair || transfer_probes >= kMaxPureReaderTransferProbes) break;
    }
  }
  const size_t step3_out_begin = out.size();
  for (RtlBasicBlock& cand_blk : step3_equiv_blks) {
    if (out.size() >= step3_cap) break;
    if (seen.insert(cand_blk.instructions).second) {
      out.push_back(std::move(cand_blk));
    }
  }
  for (RtlBasicBlock& cand_blk : step3_plain_blks) {
    if (out.size() >= step3_cap) break;
    if (seen.insert(cand_blk.instructions).second) {
      out.push_back(std::move(cand_blk));
    }
  }
  if (first_step3_idx_out != nullptr && out.size() > step3_out_begin) {
    *first_step3_idx_out = step3_out_begin;
  }

  // Step 4: Combine simultaneous pure-reader transfers across distinct
  // `(regno, live-range death)` sites and prioritize simultaneous combos ahead
  // of singletons.
  if (first_verified_by_live_range.size() >= 2 && out.size() < max_alts) {
    AppendPureReaderMultiSiteCombos(alt0_blk, alt0_reg, info, ctx, verified_singles,
                                    first_verified_by_live_range, equiv_verified_live_ranges,
                                    alt0_repaired, pre_step3_size, max_alts,
                                    kMaxDistinctLiveRangeCombos, &seen, &out);
  }
  return out;
}

struct Stage2BlockCandidate {
  RtlBasicBlock blk;
  bool needs_alias_update = false;
  bool preserve_after_alias_update = false;
  absl::btree_set<size_t> split_rmw_orig_idxs;
};

struct Stage2AttrMemoEntry {
  bool valid = false;
  bool has_on_alias_update = false;
  CompilationProfile profile;
  RtlControlFlowGraph in_cfg;
  std::vector<std::vector<Stage2BlockCandidate>> per_block_cands;
};

std::vector<Stage2BlockCandidate> BuildUnifiedStage2CandidatesForBlock(
    const RtlControlFlowGraph& base_cfg, size_t b, const RegFacts& facts_s2, const MachineModel& mm,
    const PostReloadStackBounds& stack_bounds, const CfgReadOnlySymbolInfo& ro_syms,
    const absl::btree_set<int>& live_end,
    const std::function<void(RtlControlFlowGraph*)>& on_alias_update) {
  const RtlBasicBlock& orig_blk = base_cfg.rpo_blocks[b];
  std::vector<Stage2BlockCandidate> out;
  if (BlockHasSequenceInsn(orig_blk)) {
    out.push_back(Stage2BlockCandidate{.blk = orig_blk});
    return out;
  }

  // Compute the unseeded `kSched2` preimage once per block and share it across all 6 families.
  std::optional<std::vector<int>> orig_inv;
  const ParsedSchedRegion orig_reg = ParseBlockForSchedModel(orig_blk, b, Phase::kSched2);
  if (orig_reg.valid && !orig_reg.has_mid_block_loop_barrier && orig_reg.sched_block.size() > 1) {
    const std::vector<AdjacentPair> reload_adj =
        CollectStage2ReloadAdjacent(orig_reg.sched_block, mm, stack_bounds);
    orig_inv = InvertBlockOrder(orig_reg.sched_block, facts_s2, mm, Phase::kSched2, live_end, {},
                                reload_adj);
  }
  const std::vector<int>* orig_inv_ptr = orig_inv.has_value() ? &*orig_inv : nullptr;

  const absl::btree_set<size_t> empty_set;
  std::vector<RtlBasicBlock> pr_cands = EnumerateStage2PureReaderCandidatesForBlock(
      orig_blk, b, facts_s2, mm, stack_bounds, live_end, empty_set, orig_inv_ptr,
      /*max_alts=*/12, /*alt0_only=*/false);
  const RtlBasicBlock& alt0_blk = pr_cands.empty() ? orig_blk : pr_cands[0];
  const bool alt0_repaired = (alt0_blk.instructions != orig_blk.instructions);

  absl::btree_set<std::vector<std::string>> seen;
  auto push_cand = [&](RtlBasicBlock blk, bool needs_alias, bool preserve_after,
                       absl::btree_set<size_t> split_orig = {}) {
    if (out.size() >= kMaxStage2UnifiedAltsPerBlock) return;
    if (!seen.insert(blk.instructions).second) return;
    out.push_back(Stage2BlockCandidate{
        .blk = std::move(blk),
        .needs_alias_update = needs_alias,
        .preserve_after_alias_update = preserve_after,
        .split_rmw_orig_idxs = std::move(split_orig),
    });
  };

  // alt = 0: deterministic pure-`kSched2` lower-order repair (or `orig_blk`).
  push_cand(alt0_blk, /*needs_alias=*/false, /*preserve_after=*/alt0_repaired);
  if (alt0_repaired) {
    push_cand(orig_blk, /*needs_alias=*/false, /*preserve_after=*/true);
  }

  // Tier 1: rare, high-signal single-family edits (`S2CD`, `S2RR`, `S2SW`).
  std::vector<RtlBasicBlock> cd_cands;
  if (!mm.Target64Bit()) {
    cd_cands = EnumerateStage2ConstDoubleCandidatesForBlock(orig_blk, b, facts_s2, mm, live_end,
                                                            /*max_alts=*/4);
    for (size_t i = 1; i < cd_cands.size(); ++i) {
      push_cand(cd_cands[i], /*needs_alias=*/false, /*preserve_after=*/false);
    }
  }
  std::vector<RtlBasicBlock> sw_cands = EnumerateStage2SubwordAndiCandidatesForBlock(
      orig_blk, b, facts_s2, mm, live_end, orig_inv_ptr, /*max_alts=*/5);
  constexpr size_t kTier1SwFront = 3;
  if (alt0_repaired && sw_cands.size() > 1) {
    std::vector<RtlBasicBlock> alt0_sw = EnumerateStage2SubwordAndiCandidatesForBlock(
        alt0_blk, b, facts_s2, mm, live_end, orig_inv_ptr, /*max_alts=*/4);
    for (size_t i = 1; i < alt0_sw.size() && i <= kTier1SwFront; ++i) {
      push_cand(std::move(alt0_sw[i]), /*needs_alias=*/false, /*preserve_after=*/true);
    }
  }
  for (size_t i = 1; i < sw_cands.size() && i <= kTier1SwFront; ++i) {
    push_cand(sw_cands[i], /*needs_alias=*/false, /*preserve_after=*/false);
  }
  std::vector<RmwRetractCandidate> rr_cands = EnumerateStage2RmwRetractCandidatesForBlock(
      orig_blk, b, facts_s2, mm, live_end, orig_inv_ptr, /*max_alts=*/8);
  constexpr size_t kTier1RrFront = 2;
  for (size_t i = 1; i < rr_cands.size() && i <= kTier1RrFront; ++i) {
    push_cand(rr_cands[i].blk, /*needs_alias=*/true, /*preserve_after=*/false);
  }

  // Tier 2: interleave top candidates from pure-reader / `REG_EQUIV` (`S2PR`),
  // erased memory alias flags (`S2AL`), and `combine_regs` RMW splits (`S2RM`)
  // so no single large family starves the top alternatives of another.
  std::vector<RtlBasicBlock> al_cands = EnumerateStage2MemAliasCandidatesForBlock(
      orig_blk, b, facts_s2, mm, stack_bounds, ro_syms, live_end, orig_inv_ptr, /*max_alts=*/8);
  std::vector<CombineRmwCandidate> rm_cands = EnumerateStage2CombineRmwCandidatesForBlock(
      orig_blk, b, facts_s2, mm, stack_bounds, live_end, empty_set, orig_inv_ptr, /*max_alts=*/7);
  constexpr size_t kTier2FrontPerFamily = 2;
  for (size_t i = 1; i < pr_cands.size() && i <= kTier2FrontPerFamily; ++i) {
    push_cand(pr_cands[i], /*needs_alias=*/false, /*preserve_after=*/true);
  }
  for (size_t i = 1; i < al_cands.size() && i <= kTier2FrontPerFamily; ++i) {
    push_cand(al_cands[i], /*needs_alias=*/true, /*preserve_after=*/false);
  }
  for (size_t i = 1; i < rm_cands.size() && i <= kTier2FrontPerFamily; ++i) {
    push_cand(rm_cands[i].blk, /*needs_alias=*/true, /*preserve_after=*/false,
              rm_cands[i].split_orig_idxs);
  }
  // Interleave top `S2PR -> S2SW` (`pi <= 2, max_alts = 2`), `S2PR -> S2RM`
  // (`pi = 1, j <= 2`), and `S2PR + S2RR` (`pi = 1, ri <= 2`) cross-family
  // pairs right after the Tier 2 per-family front so high-pressure blocks
  // needing pure-reader transfer together with subword narrowing or RMW
  // attribution are not buried behind long single-family tails.
  if (sw_cands.size() > 1) {
    for (size_t ri = 1;
         ri < rm_cands.size() && ri <= 2 && out.size() < kMaxStage2UnifiedAltsPerBlock; ++ri) {
      std::vector<RtlBasicBlock> rm_sw = EnumerateStage2SubwordAndiCandidatesForBlock(
          rm_cands[ri].blk, b, facts_s2, mm, live_end, orig_inv_ptr, /*max_alts=*/2);
      if (rm_sw.size() > 1) {
        push_cand(std::move(rm_sw[1]), /*needs_alias=*/true, /*preserve_after=*/false,
                  rm_cands[ri].split_orig_idxs);
      }
    }
    for (size_t pi = 1;
         pi < pr_cands.size() && pi <= 2 && out.size() < kMaxStage2UnifiedAltsPerBlock; ++pi) {
      std::vector<RtlBasicBlock> pr_sw = EnumerateStage2SubwordAndiCandidatesForBlock(
          pr_cands[pi], b, facts_s2, mm, live_end, orig_inv_ptr, /*max_alts=*/2);
      if (pr_sw.size() > 1) {
        push_cand(std::move(pr_sw[1]), /*needs_alias=*/false, /*preserve_after=*/true);
      }
    }
  }
  std::vector<CombineRmwCandidate> pr_rm_all;
  std::vector<CombineRmwCandidate> pr_rm_tail;
  for (size_t pi = 1; pi < pr_cands.size() && pi <= 2 && out.size() < kMaxStage2UnifiedAltsPerBlock;
       ++pi) {
    std::vector<CombineRmwCandidate> pr_rm = EnumerateStage2CombineRmwCandidatesForBlock(
        pr_cands[pi], b, facts_s2, mm, stack_bounds, live_end, empty_set, orig_inv_ptr,
        /*max_alts=*/7);
    for (size_t j = 1; j < pr_rm.size(); ++j) {
      if (pi == 1 && j <= 2) {
        pr_rm_all.push_back(pr_rm[j]);
        push_cand(pr_rm[j].blk, /*needs_alias=*/false, /*preserve_after=*/true,
                  pr_rm[j].split_orig_idxs);
        if (sw_cands.size() > 1 && out.size() < kMaxStage2UnifiedAltsPerBlock) {
          std::vector<RtlBasicBlock> pr_rm_sw = EnumerateStage2SubwordAndiCandidatesForBlock(
              pr_rm[j].blk, b, facts_s2, mm, live_end, orig_inv_ptr, /*max_alts=*/2);
          if (pr_rm_sw.size() > 1) {
            push_cand(std::move(pr_rm_sw[1]), /*needs_alias=*/false, /*preserve_after=*/true,
                      pr_rm[j].split_orig_idxs);
          }
        }
      } else {
        pr_rm_tail.push_back(std::move(pr_rm[j]));
      }
    }
  }
  auto emit_pr_rr = [&](bool front_only) {
    if (rr_cands.size() <= 1 || out.size() >= kMaxStage2UnifiedAltsPerBlock) return;
    for (size_t pi = 1;
         pi < pr_cands.size() && pi <= 2 && out.size() < kMaxStage2UnifiedAltsPerBlock; ++pi) {
      for (size_t ri = 1; ri < rr_cands.size() && out.size() < kMaxStage2UnifiedAltsPerBlock;
           ++ri) {
        if (ri > 2 && !rr_cands[ri].is_non_chain_singleton) continue;
        const bool is_front = (pi == 1 && ri <= 2);
        if (front_only != is_front) continue;
        RtlBasicBlock combined = pr_cands[pi];
        bool any_applied = false;
        for (size_t oi : rr_cands[ri].retracted_orig_idxs) {
          if (oi < combined.instructions.size() && oi < orig_blk.instructions.size() &&
              oi < rr_cands[ri].blk.instructions.size() &&
              combined.instructions[oi] == orig_blk.instructions[oi] &&
              rr_cands[ri].blk.instructions[oi] != orig_blk.instructions[oi]) {
            combined.instructions[oi] = rr_cands[ri].blk.instructions[oi];
            any_applied = true;
          }
        }
        if (!any_applied) continue;
        SyncBlockPreservingCallFusage(&combined);
        push_cand(std::move(combined), /*needs_alias=*/false, /*preserve_after=*/true);
      }
    }
  };
  emit_pr_rr(/*front_only=*/true);

  for (size_t i = kTier1RrFront + 1; i < rr_cands.size(); ++i) {
    if (i <= kTier1RrFront + 2 || rr_cands[i].is_non_chain_singleton) {
      push_cand(rr_cands[i].blk, /*needs_alias=*/true, /*preserve_after=*/false);
    }
  }
  for (size_t i = kTier1SwFront + 1; i < sw_cands.size(); ++i) {
    push_cand(sw_cands[i], /*needs_alias=*/false, /*preserve_after=*/false);
  }
  for (size_t i = kTier2FrontPerFamily + 1; i < al_cands.size(); ++i) {
    push_cand(al_cands[i], /*needs_alias=*/true, /*preserve_after=*/false);
  }
  for (size_t i = kTier2FrontPerFamily + 1; i < rm_cands.size(); ++i) {
    push_cand(rm_cands[i].blk, /*needs_alias=*/true, /*preserve_after=*/false,
              rm_cands[i].split_orig_idxs);
  }
  for (size_t i = kTier2FrontPerFamily + 1; i < pr_cands.size(); ++i) {
    push_cand(pr_cands[i], /*needs_alias=*/false, /*preserve_after=*/true);
  }

  // Tier 3: remaining targeted cross-family pairs (`S2AL -> S2RR (+ S2SW)`,
  // `S2AL -> S2PR`, tail `S2PR + S2RR`, tail `S2PR -> S2RM (+ S2RR)`,
  // `S2RM -> S2PR`, `S2CD -> S2SW/S2AL`) without Cartesian blowup.
  if (al_cands.size() > 1 && rr_cands.size() > 1 && out.size() < kMaxStage2UnifiedAltsPerBlock) {
    for (size_t ai = 1;
         ai < al_cands.size() && ai <= 4 && out.size() < kMaxStage2UnifiedAltsPerBlock; ++ai) {
      RtlControlFlowGraph scratch = base_cfg;
      scratch.rpo_blocks[b] = al_cands[ai];
      if (on_alias_update) on_alias_update(&scratch);
      std::vector<RmwRetractCandidate> al_rr = EnumerateStage2RmwRetractCandidatesForBlock(
          scratch.rpo_blocks[b], b, facts_s2, mm, live_end, orig_inv_ptr, /*max_alts=*/4);
      for (size_t i = 1; i < al_rr.size() && out.size() < kMaxStage2UnifiedAltsPerBlock; ++i) {
        const RtlBasicBlock al_rr_blk = al_rr[i].blk;
        push_cand(std::move(al_rr[i].blk), /*needs_alias=*/true, /*preserve_after=*/false);
        if (sw_cands.size() > 1 && out.size() < kMaxStage2UnifiedAltsPerBlock) {
          std::vector<RtlBasicBlock> al_rr_sw = EnumerateStage2SubwordAndiCandidatesForBlock(
              al_rr_blk, b, facts_s2, mm, live_end, orig_inv_ptr, /*max_alts=*/2);
          if (al_rr_sw.size() > 1) {
            push_cand(std::move(al_rr_sw[1]), /*needs_alias=*/true, /*preserve_after=*/false);
          }
        }
      }
    }
  }
  for (size_t ai = 1; ai < al_cands.size() && ai <= 2 && out.size() < kMaxStage2UnifiedAltsPerBlock;
       ++ai) {
    RtlControlFlowGraph scratch = base_cfg;
    scratch.rpo_blocks[b] = al_cands[ai];
    if (on_alias_update) on_alias_update(&scratch);
    size_t first_step3_idx = std::string::npos;
    std::vector<RtlBasicBlock> al_pr = EnumerateStage2PureReaderCandidatesForBlock(
        scratch.rpo_blocks[b], b, facts_s2, mm, stack_bounds, live_end, empty_set,
        /*orig_inv=*/nullptr, /*max_alts=*/8, /*alt0_only=*/false, &first_step3_idx);
    std::vector<size_t> order;
    if (first_step3_idx < al_pr.size()) {
      order.push_back(first_step3_idx);
    }
    for (size_t i = 0; i < al_pr.size() && order.size() < 4; ++i) {
      if (i != first_step3_idx && al_pr[i].instructions != scratch.rpo_blocks[b].instructions) {
        order.push_back(i);
      }
    }
    for (size_t i : order) {
      if (out.size() >= kMaxStage2UnifiedAltsPerBlock) break;
      if (al_pr[i].instructions != scratch.rpo_blocks[b].instructions) {
        const RtlBasicBlock al_pr_blk = al_pr[i];
        push_cand(std::move(al_pr[i]), /*needs_alias=*/false, /*preserve_after=*/true);
        if (sw_cands.size() > 1 && out.size() < kMaxStage2UnifiedAltsPerBlock) {
          std::vector<RtlBasicBlock> al_pr_sw = EnumerateStage2SubwordAndiCandidatesForBlock(
              al_pr_blk, b, facts_s2, mm, live_end, orig_inv_ptr, /*max_alts=*/2);
          if (al_pr_sw.size() > 1) {
            push_cand(std::move(al_pr_sw[1]), /*needs_alias=*/false, /*preserve_after=*/true);
          }
        }
      }
    }
  }
  std::vector<const RmwRetractCandidate*> singleton_rr;
  for (size_t i = 1; i < rr_cands.size(); ++i) {
    if (rr_cands[i].retracted_orig_idxs.size() == 1) {
      singleton_rr.push_back(&rr_cands[i]);
    }
  }
  emit_pr_rr(/*front_only=*/false);
  for (CombineRmwCandidate& cand : pr_rm_tail) {
    if (out.size() >= kMaxStage2UnifiedAltsPerBlock) break;
    if (!singleton_rr.empty()) {
      pr_rm_all.push_back(cand);
    }
    push_cand(std::move(cand.blk), /*needs_alias=*/false, /*preserve_after=*/true,
              std::move(cand.split_orig_idxs));
  }
  // When a disjoint singleton speculative self-set RMW `(REG_DEAD r)` exists
  // alongside `S2PR -> S2RM` (e.g., an explicit pinned hard-reg RMW earlier in
  // the block), also offer retracting those disjoint singletons on `S2PR -> S2RM`.
  if (!singleton_rr.empty() && !pr_rm_all.empty() && out.size() < kMaxStage2UnifiedAltsPerBlock) {
    for (const CombineRmwCandidate& base_pr_rm : pr_rm_all) {
      if (out.size() >= kMaxStage2UnifiedAltsPerBlock) break;
      RtlBasicBlock combined = base_pr_rm.blk;
      bool any_applied = false;
      for (const RmwRetractCandidate* rr : singleton_rr) {
        const size_t oi = *rr->retracted_orig_idxs.begin();
        if (oi < combined.instructions.size() && oi < orig_blk.instructions.size() &&
            oi < rr->blk.instructions.size() && !base_pr_rm.split_orig_idxs.contains(oi) &&
            combined.instructions[oi] == orig_blk.instructions[oi] &&
            rr->blk.instructions[oi] != orig_blk.instructions[oi]) {
          combined.instructions[oi] = rr->blk.instructions[oi];
          any_applied = true;
        }
      }
      if (!any_applied) continue;
      SyncBlockPreservingCallFusage(&combined);
      push_cand(std::move(combined), /*needs_alias=*/false, /*preserve_after=*/true,
                base_pr_rm.split_orig_idxs);
    }
  }
  for (size_t ri = 1; ri < rm_cands.size() && ri <= 2 && out.size() < kMaxStage2UnifiedAltsPerBlock;
       ++ri) {
    RtlControlFlowGraph scratch = base_cfg;
    scratch.rpo_blocks[b] = rm_cands[ri].blk;
    if (on_alias_update) on_alias_update(&scratch);
    std::vector<RtlBasicBlock> rm_pr = EnumerateStage2PureReaderCandidatesForBlock(
        scratch.rpo_blocks[b], b, facts_s2, mm, stack_bounds, live_end,
        rm_cands[ri].split_orig_idxs, orig_inv_ptr, /*max_alts=*/3, /*alt0_only=*/false);
    for (size_t i = 0; i < rm_pr.size(); ++i) {
      if (rm_pr[i].instructions != rm_cands[ri].blk.instructions) {
        push_cand(std::move(rm_pr[i]), /*needs_alias=*/false, /*preserve_after=*/true,
                  rm_cands[ri].split_orig_idxs);
      }
    }
  }
  if (cd_cands.size() > 1 && out.size() < kMaxStage2UnifiedAltsPerBlock) {
    std::optional<std::vector<int>> cd_inv;
    const ParsedSchedRegion cd_reg = ParseBlockForSchedModel(cd_cands[1], b, Phase::kSched2);
    if (cd_reg.valid && !cd_reg.has_mid_block_loop_barrier && cd_reg.sched_block.size() > 1) {
      const std::vector<AdjacentPair> cd_reload_adj =
          CollectStage2ReloadAdjacent(cd_reg.sched_block, mm, stack_bounds);
      cd_inv = InvertBlockOrder(cd_reg.sched_block, facts_s2, mm, Phase::kSched2, live_end, {},
                                cd_reload_adj);
    }
    const std::vector<int>* cd_inv_ptr = cd_inv.has_value() ? &*cd_inv : nullptr;
    std::vector<RtlBasicBlock> cd_sw = EnumerateStage2SubwordAndiCandidatesForBlock(
        cd_cands[1], b, facts_s2, mm, live_end, cd_inv_ptr, /*max_alts=*/2);
    for (size_t i = 1; i < cd_sw.size(); ++i) {
      push_cand(std::move(cd_sw[i]), /*needs_alias=*/false, /*preserve_after=*/false);
    }
    std::vector<RtlBasicBlock> cd_al = EnumerateStage2MemAliasCandidatesForBlock(
        cd_cands[1], b, facts_s2, mm, stack_bounds, ro_syms, live_end, cd_inv_ptr,
        /*max_alts=*/2);
    for (size_t i = 1; i < cd_al.size(); ++i) {
      push_cand(std::move(cd_al[i]), /*needs_alias=*/true, /*preserve_after=*/false);
    }
    std::vector<RmwRetractCandidate> cd_rr = EnumerateStage2RmwRetractCandidatesForBlock(
        cd_cands[1], b, facts_s2, mm, live_end, cd_inv_ptr, /*max_alts=*/3);
    for (size_t i = 1; i < cd_rr.size(); ++i) {
      push_cand(std::move(cd_rr[i].blk), /*needs_alias=*/true, /*preserve_after=*/false);
    }
    std::vector<CombineRmwCandidate> cd_rm = EnumerateStage2CombineRmwCandidatesForBlock(
        cd_cands[1], b, facts_s2, mm, stack_bounds, live_end, empty_set, cd_inv_ptr,
        /*max_alts=*/4);
    for (size_t i = 1; i < cd_rm.size(); ++i) {
      push_cand(std::move(cd_rm[i].blk), /*needs_alias=*/true, /*preserve_after=*/false,
                std::move(cd_rm[i].split_orig_idxs));
    }
    std::vector<RtlBasicBlock> cd_pr = EnumerateStage2PureReaderCandidatesForBlock(
        cd_cands[1], b, facts_s2, mm, stack_bounds, live_end, empty_set, cd_inv_ptr,
        /*max_alts=*/4, /*alt0_only=*/false);
    for (size_t i = 0; i < cd_pr.size(); ++i) {
      if (cd_pr[i].instructions != cd_cands[1].instructions) {
        push_cand(std::move(cd_pr[i]), /*needs_alias=*/false, /*preserve_after=*/true);
      }
    }
  }
  return out;
}

}  // namespace

void ApplyStage0VolatileBaseChoices(RtlControlFlowGraph* cfg, const CompilationProfile& profile,
                                    const StageAssignments& assignments,
                                    std::vector<ChoicePoint>* out_choices) {
  if (cfg == nullptr || cfg->rpo_blocks.empty()) return;
  const ParsedCompilerFlags flags = ParseStage2EffectiveFlags(profile);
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
        if (!has_base || !frame_regs.contains(base)) insn_has_non_stack_mem_or_barrier = true;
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
    int priority = 0;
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
    if (LookupStage2ChoiceAlt(assignments, cid) == 1) {
      chosen_volatile_bases.insert(cand.base);
    }
  }
  if (!chosen_volatile_bases.empty()) {
    PropagateVolatileMemBasesAcrossCfg(cfg, chosen_volatile_bases);
  }
}

void ApplyStage2ConstDoubleChoices(RtlControlFlowGraph* cfg, const CompilationProfile& profile,
                                   const StageAssignments& assignments,
                                   std::vector<ChoicePoint>* out_choices) {
  if (cfg == nullptr || cfg->rpo_blocks.empty()) return;
  const ParsedCompilerFlags flags = ParseStage2EffectiveFlags(profile);
  const MachineModel mm = MachineModel::FromProfile(profile);
  if (flags.opt_level < 2 || !flags.RunsSched1() || !flags.RunsSched2() || mm.Target64Bit()) {
    return;
  }
  const RtlControlFlowGraph live_cfg = BuildPostReloadLiveCfg(*cfg, profile);
  const RegFacts facts_s2 = RegFacts::FromCfg(live_cfg, profile, Phase::kSched2);
  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    const absl::btree_set<int> live_end = CollectLiveAtEndForBlock(live_cfg, b);
    std::vector<RtlBasicBlock> cands =
        EnumerateStage2ConstDoubleCandidatesForBlock(cfg->rpo_blocks[b], b, facts_s2, mm, live_end);
    const uint64_t cid = kStage2ConstDoubleChoicePrefix | static_cast<uint64_t>(b);
    if (cands.size() > 1 && out_choices != nullptr) {
      out_choices->push_back(ChoicePoint{
          .stage = PipelineStage::kStage2Jump2CrossJump,
          .choice_id = cid,
          .scope = ChoiceScope{.block_indices = {b}},
          .num_alternatives = cands.size(),
          .debug_label = absl::StrCat("stage2_const_double_b", b),
      });
    }
    const size_t alt = LookupStage2ChoiceAlt(assignments, cid);
    if (alt > 0 && alt < cands.size()) {
      cfg->rpo_blocks[b] = std::move(cands[alt]);
    }
  }
}

void ApplyStage2RmwRetractChoices(
    RtlControlFlowGraph* cfg, const CompilationProfile& profile,
    const StageAssignments& assignments, std::vector<ChoicePoint>* out_choices,
    absl::btree_map<size_t, absl::btree_set<size_t>>* retracted_orig_idxs_out) {
  if (cfg == nullptr || cfg->rpo_blocks.empty()) return;
  const ParsedCompilerFlags flags = ParseStage2EffectiveFlags(profile);
  if (flags.opt_level < 2 || !flags.RunsSched1() || !flags.RunsSched2()) return;
  const MachineModel mm = MachineModel::FromProfile(profile);
  const RtlControlFlowGraph live_cfg = BuildPostReloadLiveCfg(*cfg, profile);
  const RegFacts facts_s2 = RegFacts::FromCfg(live_cfg, profile, Phase::kSched2);

  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    const absl::btree_set<int> live_end = CollectLiveAtEndForBlock(live_cfg, b);
    std::vector<RmwRetractCandidate> cands =
        EnumerateStage2RmwRetractCandidatesForBlock(cfg->rpo_blocks[b], b, facts_s2, mm, live_end);
    const uint64_t cid = kStage2RmwRetractChoicePrefix | static_cast<uint64_t>(b);
    if (cands.size() > 1 && out_choices != nullptr) {
      out_choices->push_back(ChoicePoint{
          .stage = PipelineStage::kStage2Jump2CrossJump,
          .choice_id = cid,
          .scope = ChoiceScope{.block_indices = {b}},
          .num_alternatives = cands.size(),
          .debug_label = absl::StrCat("stage2_rmw_retract_b", b),
      });
    }
    const size_t alt = LookupStage2ChoiceAlt(assignments, cid);
    if (alt > 0 && alt < cands.size()) {
      cfg->rpo_blocks[b] = std::move(cands[alt].blk);
      if (retracted_orig_idxs_out != nullptr && !cands[alt].retracted_orig_idxs.empty()) {
        (*retracted_orig_idxs_out)[b] = std::move(cands[alt].retracted_orig_idxs);
      }
    }
  }
}

void ApplyStage2SubwordAndiChoices(RtlControlFlowGraph* cfg, const CompilationProfile& profile,
                                   const StageAssignments& assignments,
                                   std::vector<ChoicePoint>* out_choices) {
  if (cfg == nullptr || cfg->rpo_blocks.empty()) return;
  const ParsedCompilerFlags flags = ParseStage2EffectiveFlags(profile);
  if (flags.opt_level < 2 || !flags.RunsSched1() || !flags.RunsSched2()) return;
  const MachineModel mm = MachineModel::FromProfile(profile);
  const RtlControlFlowGraph live_cfg = BuildPostReloadLiveCfg(*cfg, profile);
  const RegFacts facts_s2 = RegFacts::FromCfg(live_cfg, profile, Phase::kSched2);

  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    const absl::btree_set<int> live_end = CollectLiveAtEndForBlock(live_cfg, b);
    std::vector<RtlBasicBlock> cands =
        EnumerateStage2SubwordAndiCandidatesForBlock(cfg->rpo_blocks[b], b, facts_s2, mm, live_end);
    const uint64_t cid = kStage2SubwordAndiChoicePrefix | static_cast<uint64_t>(b);
    if (cands.size() > 1 && out_choices != nullptr) {
      out_choices->push_back(ChoicePoint{
          .stage = PipelineStage::kStage2Jump2CrossJump,
          .choice_id = cid,
          .scope = ChoiceScope{.block_indices = {b}},
          .num_alternatives = cands.size(),
          .debug_label = absl::StrCat("stage2_subword_andi_b", b),
      });
    }
    const size_t alt = LookupStage2ChoiceAlt(assignments, cid);
    if (alt > 0 && alt < cands.size()) {
      cfg->rpo_blocks[b] = std::move(cands[alt]);
    }
  }
}

void ApplyStage2CombineRmwChoices(
    RtlControlFlowGraph* cfg, const CompilationProfile& profile,
    const StageAssignments& assignments, std::vector<ChoicePoint>* out_choices,
    const absl::btree_map<size_t, absl::btree_set<size_t>>& retracted_orig_idxs,
    absl::btree_map<size_t, absl::btree_set<size_t>>* split_rmw_orig_idxs_out) {
  if (cfg == nullptr || cfg->rpo_blocks.empty()) return;
  const ParsedCompilerFlags flags = ParseStage2EffectiveFlags(profile);
  if (flags.opt_level < 2 || !flags.RunsSched1() || !flags.RunsSched2()) return;
  const MachineModel mm = MachineModel::FromProfile(profile);
  const RtlControlFlowGraph live_cfg = BuildPostReloadLiveCfg(*cfg, profile);
  const RegFacts facts_s2 = RegFacts::FromCfg(live_cfg, profile, Phase::kSched2);
  const PostReloadStackBounds stack_bounds = ComputePostReloadStackBounds(*cfg, mm, &live_cfg);
  const absl::btree_set<size_t> empty_retracted;

  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    const absl::btree_set<int> live_end = CollectLiveAtEndForBlock(live_cfg, b);
    const auto rit = retracted_orig_idxs.find(b);
    const absl::btree_set<size_t>& retracted =
        (rit != retracted_orig_idxs.end()) ? rit->second : empty_retracted;
    std::vector<CombineRmwCandidate> cands = EnumerateStage2CombineRmwCandidatesForBlock(
        cfg->rpo_blocks[b], b, facts_s2, mm, stack_bounds, live_end, retracted);
    const uint64_t cid = kStage2CombineRmwChoicePrefix | static_cast<uint64_t>(b);
    if (cands.size() > 1 && out_choices != nullptr) {
      out_choices->push_back(ChoicePoint{
          .stage = PipelineStage::kStage2Jump2CrossJump,
          .choice_id = cid,
          .scope = ChoiceScope{.block_indices = {b}},
          .num_alternatives = cands.size(),
          .debug_label = absl::StrCat("stage2_combine_rmw_b", b),
      });
    }
    const size_t alt = LookupStage2ChoiceAlt(assignments, cid);
    if (alt > 0 && alt < cands.size()) {
      cfg->rpo_blocks[b] = std::move(cands[alt].blk);
      if (split_rmw_orig_idxs_out != nullptr && !cands[alt].split_orig_idxs.empty()) {
        (*split_rmw_orig_idxs_out)[b] = std::move(cands[alt].split_orig_idxs);
      }
    }
  }
}

bool ApplyStage2MemAliasChoices(RtlControlFlowGraph* cfg, const CompilationProfile& profile,
                                const StageAssignments& assignments,
                                std::vector<ChoicePoint>* out_choices) {
  if (cfg == nullptr || cfg->rpo_blocks.empty()) return false;
  const ParsedCompilerFlags flags = ParseStage2EffectiveFlags(profile);
  if (flags.opt_level < 2 || !flags.RunsSched1() || !flags.RunsSched2()) return false;
  const MachineModel mm = MachineModel::FromProfile(profile);
  const RtlControlFlowGraph live_cfg = BuildPostReloadLiveCfg(*cfg, profile);
  const RegFacts facts_s2 = RegFacts::FromCfg(live_cfg, profile, Phase::kSched2);
  const PostReloadStackBounds stack_bounds = ComputePostReloadStackBounds(*cfg, mm, &live_cfg);
  const CfgReadOnlySymbolInfo ro_syms = CollectCfgReadOnlyStaticSymbols(*cfg, mm);

  bool any_updated = false;
  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    const absl::btree_set<int> live_end = CollectLiveAtEndForBlock(live_cfg, b);
    std::vector<RtlBasicBlock> cands = EnumerateStage2MemAliasCandidatesForBlock(
        cfg->rpo_blocks[b], b, facts_s2, mm, stack_bounds, ro_syms, live_end);
    const uint64_t cid = kStage2MemAliasChoicePrefix | static_cast<uint64_t>(b);
    if (cands.size() > 1 && out_choices != nullptr) {
      out_choices->push_back(ChoicePoint{
          .stage = PipelineStage::kStage2Jump2CrossJump,
          .choice_id = cid,
          .scope = ChoiceScope{.block_indices = {b}},
          .num_alternatives = cands.size(),
          .debug_label = absl::StrCat("stage2_mem_alias_b", b),
      });
    }
    const size_t alt = LookupStage2ChoiceAlt(assignments, cid);
    if (alt > 0 && alt < cands.size()) {
      cfg->rpo_blocks[b] = std::move(cands[alt]);
      any_updated = true;
    }
  }
  return any_updated;
}

void ApplyStage2PureReaderChoices(
    RtlControlFlowGraph* cfg, const CompilationProfile& profile,
    const StageAssignments& assignments, std::vector<ChoicePoint>* out_choices,
    const absl::btree_map<size_t, absl::btree_set<size_t>>& split_rmw_orig_idxs) {
  if (cfg == nullptr || cfg->rpo_blocks.empty()) return;
  const ParsedCompilerFlags flags = ParseStage2EffectiveFlags(profile);
  if (flags.opt_level < 2 || !flags.RunsSched1() || !flags.RunsSched2()) return;
  const MachineModel mm = MachineModel::FromProfile(profile);
  const RtlControlFlowGraph live_cfg = BuildPostReloadLiveCfg(*cfg, profile);
  const RegFacts facts_s2 = RegFacts::FromCfg(live_cfg, profile, Phase::kSched2);
  const PostReloadStackBounds stack_bounds = ComputePostReloadStackBounds(*cfg, mm, &live_cfg);
  const absl::btree_set<size_t> empty_splits;

  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    const absl::btree_set<int> live_end = CollectLiveAtEndForBlock(live_cfg, b);
    const auto sit = split_rmw_orig_idxs.find(b);
    const absl::btree_set<size_t>& splits =
        (sit != split_rmw_orig_idxs.end()) ? sit->second : empty_splits;
    std::vector<RtlBasicBlock> cands = EnumerateStage2PureReaderCandidatesForBlock(
        cfg->rpo_blocks[b], b, facts_s2, mm, stack_bounds, live_end, splits);
    const uint64_t cid = kStage2PureReaderChoicePrefix | static_cast<uint64_t>(b);
    if (cands.size() > 1 && out_choices != nullptr) {
      out_choices->push_back(ChoicePoint{
          .stage = PipelineStage::kStage2Jump2CrossJump,
          .choice_id = cid,
          .scope = ChoiceScope{.block_indices = {b}},
          .num_alternatives = cands.size(),
          .debug_label = absl::StrCat("stage2_pure_reader_b", b),
      });
    }
    const size_t alt = LookupStage2ChoiceAlt(assignments, cid);
    if (alt < cands.size()) {
      cfg->rpo_blocks[b] = std::move(cands[alt]);
    }
  }
}

void ApplyStage2Sched2AttributionChoices(
    RtlControlFlowGraph* cfg, const CompilationProfile& profile,
    const StageAssignments& assignments,
    const std::function<void(RtlControlFlowGraph*)>& on_alias_update,
    std::vector<ChoicePoint>* out_choices) {
  if (cfg == nullptr || cfg->rpo_blocks.empty()) return;
  const ParsedCompilerFlags flags = ParseStage2EffectiveFlags(profile);
  if (flags.opt_level < 2 || !flags.RunsSched1() || !flags.RunsSched2()) return;

  // Fast `alt = 0`-only mode when no backtracking choices are requested (e.g.,
  // standalone `kSched2`/`kGreg`/`kLreg` lifting).
  if (out_choices == nullptr && assignments.empty()) {
    const MachineModel mm = MachineModel::FromProfile(profile);
    const RtlControlFlowGraph live_cfg = BuildPostReloadLiveCfg(*cfg, profile);
    const RegFacts facts_s2 = RegFacts::FromCfg(live_cfg, profile, Phase::kSched2);
    const PostReloadStackBounds stack_bounds = ComputePostReloadStackBounds(*cfg, mm, &live_cfg);
    const absl::btree_set<size_t> empty_splits;
    for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
      const absl::btree_set<int> live_end = CollectLiveAtEndForBlock(live_cfg, b);
      std::vector<RtlBasicBlock> cands = EnumerateStage2PureReaderCandidatesForBlock(
          cfg->rpo_blocks[b], b, facts_s2, mm, stack_bounds, live_end, empty_splits,
          /*orig_inv=*/nullptr, /*max_alts=*/1, /*alt0_only=*/true);
      if (!cands.empty()) {
        cfg->rpo_blocks[b] = std::move(cands[0]);
      }
    }
    return;
  }

  // Unified memoized per-block attribution choices (`S2CD`, `S2RR`, `S2SW`,
  // `S2AL`, `S2RM`, `S2PR` + targeted cross-family pairs) behind a single
  // per-block `ChoicePoint` (`0x53320700 << 32 | b`), stored in a small
  // thread-local ring buffer so upstream Stage 0/1 flips and probe resets hit
  // cached candidates without recomputing `BuildUnifiedStage2CandidatesForBlock`.
  constexpr size_t kStage2AttrMemoRingSize = 8;
  struct Stage2AttrMemoRing {
    std::array<Stage2AttrMemoEntry, kStage2AttrMemoRingSize> slots;
    size_t next_slot = 0;
  };
  thread_local Stage2AttrMemoRing cache_ring;
  const bool has_on_alias_update = static_cast<bool>(on_alias_update);
  size_t cache_slot = kStage2AttrMemoRingSize;
  for (size_t s = 0; s < kStage2AttrMemoRingSize; ++s) {
    const Stage2AttrMemoEntry& entry = cache_ring.slots[s];
    if (entry.valid && entry.has_on_alias_update == has_on_alias_update &&
        entry.profile == profile && RtlCfgsStructurallyEqual(entry.in_cfg, *cfg)) {
      cache_slot = s;
      break;
    }
  }
  if (cache_slot == kStage2AttrMemoRingSize) {
    cache_slot = cache_ring.next_slot;
    cache_ring.next_slot = (cache_ring.next_slot + 1) % kStage2AttrMemoRingSize;

    Stage2AttrMemoEntry& cache = cache_ring.slots[cache_slot];
    cache.valid = true;
    cache.has_on_alias_update = has_on_alias_update;
    cache.profile = profile;
    cache.in_cfg = *cfg;
    cache.per_block_cands.clear();
    cache.per_block_cands.resize(cfg->rpo_blocks.size());

    const MachineModel mm = MachineModel::FromProfile(profile);
    const RtlControlFlowGraph live_cfg = BuildPostReloadLiveCfg(*cfg, profile);
    const RegFacts facts_s2 = RegFacts::FromCfg(live_cfg, profile, Phase::kSched2);
    const PostReloadStackBounds stack_bounds = ComputePostReloadStackBounds(*cfg, mm, &live_cfg);
    const CfgReadOnlySymbolInfo ro_syms = CollectCfgReadOnlyStaticSymbols(*cfg, mm);

    for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
      const absl::btree_set<int> live_end = CollectLiveAtEndForBlock(live_cfg, b);
      cache.per_block_cands[b] = BuildUnifiedStage2CandidatesForBlock(
          *cfg, b, facts_s2, mm, stack_bounds, ro_syms, live_end, on_alias_update);
    }
  }
  const Stage2AttrMemoEntry& cache = cache_ring.slots[cache_slot];

  bool any_needs_alias_update = false;
  absl::btree_map<size_t, absl::btree_set<size_t>> split_rmw_orig_idxs;
  absl::btree_map<size_t, RtlBasicBlock> preserved_blocks;

  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    const auto& cands = cache.per_block_cands[b];
    const uint64_t cid = kStage2UnifiedAttrChoicePrefix | static_cast<uint64_t>(b);
    if (cands.size() > 1 && out_choices != nullptr) {
      out_choices->push_back(ChoicePoint{
          .stage = PipelineStage::kStage2Jump2CrossJump,
          .choice_id = cid,
          .scope = ChoiceScope{.block_indices = {b}},
          .num_alternatives = cands.size(),
          .debug_label = absl::StrCat("stage2_attr_b", b),
      });
    }
    const size_t alt = LookupStage2ChoiceAlt(assignments, cid);
    const size_t chosen = (alt < cands.size()) ? alt : 0;
    if (chosen < cands.size()) {
      const Stage2BlockCandidate& c = cands[chosen];
      cfg->rpo_blocks[b] = c.blk;
      if (c.needs_alias_update) any_needs_alias_update = true;
      if (!c.split_rmw_orig_idxs.empty()) {
        split_rmw_orig_idxs[b] = c.split_rmw_orig_idxs;
      }
      if (c.preserve_after_alias_update) {
        preserved_blocks[b] = c.blk;
      }
    }
  }

  if (any_needs_alias_update && on_alias_update) {
    on_alias_update(cfg);
    for (auto& [b, blk] : preserved_blocks) {
      cfg->rpo_blocks[b] = std::move(blk);
    }
  }
  if (!split_rmw_orig_idxs.empty()) {
    ApplyStage2SplitRmwObstructedMemEquivForCfg(cfg, profile, split_rmw_orig_idxs);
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
