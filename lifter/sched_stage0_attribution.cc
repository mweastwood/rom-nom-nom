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
#include "lifter/mips_idiom_utils.h"
#include "lifter/pipeline_search.h"
#include "lifter/reorg_model.h"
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
constexpr uint64_t kStage2NoConflictNotesChoicePrefix = uint64_t{0x53320800u} << 32;

constexpr size_t kMaxStage2UnifiedAltsPerBlock = 60;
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

struct SubwordZextAndiSite {
  int andi_idx = -1;
  RtlMachineMode narrow_mode = RtlMachineMode::kNone;
};

// Collects all general `andi $d, $s, 255|65535` sites that may have originated
// from `(zero_extend:SI (subreg:QI|HI (reg:SI s) 0))` erased identically by
// `final.c:2542-2543` (`alter_subreg`) + `config/mips/mips.md:2190-2249`.
std::vector<SubwordZextAndiSite> CollectSubwordZextAndiSites(const ParsedSchedRegion& base_region,
                                                             const PostReloadBodyBounds& bounds,
                                                             bool fp_needed) {
  auto is_alloc_gpr = [fp_needed](int r) { return (r >= 2 && r <= 25) || (r == 30 && !fp_needed); };
  auto has_equiv_or_equal = [](const RtlPatternAndNotes& pn) {
    return std::any_of(pn.reg_notes.begin(), pn.reg_notes.end(), [](const RtlRegNote& n) {
      return n.kind == RtlMachineMode::kRegEquiv || n.kind == RtlMachineMode::kRegEqual;
    });
  };
  std::vector<SubwordZextAndiSite> sites;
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
    sites.push_back(SubwordZextAndiSite{
        .andi_idx = i,
        .narrow_mode = (mask == 255) ? RtlMachineMode::kQi : RtlMachineMode::kHi,
    });
  }
  return sites;
}

std::vector<RtlBasicBlock> EnumerateStage2SubwordAndiCandidatesForBlock(
    const RtlBasicBlock& orig_blk, size_t b, const RegFacts& facts_s2, const MachineModel& mm,
    const absl::btree_set<int>& live_at_end_s2, const std::vector<int>* orig_inv = nullptr,
    size_t max_alts = kMaxStage2SubwordAndiAlts, bool verify_sched2 = true) {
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
  const std::vector<SubwordZextAndiSite> zext_sites =
      CollectSubwordZextAndiSites(base_region, bounds, facts_s2.frame_pointer_needed);
  const bool have_pairs = !pairs.empty() && pairs.size() <= 8;
  const bool have_zext = !zext_sites.empty() && zext_sites.size() <= 8;
  if (!have_pairs && !have_zext) return out;

  auto build_masks = [max_alts](size_t count) {
    std::vector<std::vector<bool>> masks;
    if (count > 1) masks.emplace_back(count, true);
    for (size_t i = 0; i < count; ++i) {
      std::vector<bool> m(count, false);
      m[i] = true;
      masks.push_back(std::move(m));
    }
    if (count > 2) {
      for (size_t i = 0; i < count && masks.size() < max_alts * 2; ++i) {
        for (size_t j = i + 1; j < count && masks.size() < max_alts * 2; ++j) {
          std::vector<bool> m(count, false);
          m[i] = true;
          m[j] = true;
          masks.push_back(std::move(m));
        }
      }
    }
    return masks;
  };

  absl::btree_set<std::vector<std::string>> seen;
  seen.insert(orig_blk.instructions);
  if (have_pairs) {
    const size_t k = pairs.size();
    const std::vector<std::vector<bool>> masks = build_masks(k);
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
        andi.pn.pattern.MutableSetSrc() = RtlExpr::MakeUnary(
            RtlOp::kZeroExtend, RtlMachineMode::kSi, RtlExpr::MakeReg(p.narrow_mode, p.reg));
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
      if (verify_sched2 &&
          !IsSched2AchievableFast(updated, orig_inv, b, facts_s2, mm, live_at_end_s2)) {
        continue;
      }
      seen.insert(cand_blk.instructions);
      out.push_back(std::move(cand_blk));
    }
  }
  if (have_zext && out.size() < max_alts) {
    const size_t z = zext_sites.size();
    const std::vector<std::vector<bool>> zmasks = build_masks(z);
    for (const std::vector<bool>& mask : zmasks) {
      if (out.size() >= max_alts) break;
      std::vector<Insn> updated = base_region.sched_block;
      absl::btree_set<int> touched;
      for (size_t zi = 0; zi < z; ++zi) {
        if (!mask[zi]) continue;
        const SubwordZextAndiSite& site = zext_sites[zi];
        Insn& andi = updated[static_cast<size_t>(site.andi_idx)];
        RtlExpr src_reg = andi.pn.pattern.SetSrc().children[0];
        andi.pn.pattern.MutableSetSrc() =
            RtlExpr::MakeUnary(RtlOp::kZeroExtend, RtlMachineMode::kSi,
                               RtlExpr::MakeSubreg(site.narrow_mode, std::move(src_reg), 0));
        touched.insert(site.andi_idx);
      }
      if (touched.empty()) continue;
      RtlBasicBlock cand_blk = orig_blk;
      CommitAttributedNotesToBlock(base_region, updated, touched, &cand_blk);
      if (seen.contains(cand_blk.instructions)) continue;
      if (verify_sched2 &&
          !IsSched2AchievableFast(updated, orig_inv, b, facts_s2, mm, live_at_end_s2)) {
        continue;
      }
      seen.insert(cand_blk.instructions);
      out.push_back(std::move(cand_blk));
    }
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
  // Mirrors `reload1.c:5641, 6490` (`emit_reload_insns`): an input-reload load
  // from a stack spill slot (`r = [sp+off]`, no `REG_NOTES`) modified at `ci`
  // and written back to the exact same spill slot without `(REG_DEAD r)` is an
  // in-place reload RMW on a spilled pseudo, never a `local-alloc.c:1266`
  // `combine_regs` pseudo merge.
  if (spill_reloaded_regs.contains(r)) {
    const std::optional<StackSlotAccess> birth_slot =
        TryParsePlainStackSlotMove(birth_insn, stack_bounds.frame_pointer_needed);
    if (birth_slot.has_value() && !birth_slot->is_store && birth_slot->regno == r &&
        birth_insn.pn.reg_notes.empty()) {
      const int m_body = static_cast<int>(core_to_orig_index.size());
      for (int k = ci + 1; k < m_body; ++k) {
        const Insn& later = post_reload_block[static_cast<size_t>(core_to_orig_index[k])];
        if (later.kind == Insn::Kind::kCall) {
          if (mm.CallUsed(r)) break;
          continue;
        }
        const std::optional<StackSlotAccess> later_slot =
            TryParsePlainStackSlotMove(later, stack_bounds.frame_pointer_needed);
        if (later_slot.has_value() && later_slot->is_store && later_slot->regno == r &&
            later_slot->key.base_regno == birth_slot->key.base_regno &&
            later_slot->key.offset == birth_slot->key.offset &&
            later_slot->key.mode == birth_slot->key.mode &&
            !HasRegDeadNoteCovering(later.pn.reg_notes, r, mm)) {
          return false;
        }
        absl::btree_set<int> lfdefs, lpdefs;
        CollectHardRegDefSpans(later.pn.pattern, mm, &lfdefs, &lpdefs);
        if (lfdefs.contains(r) || lpdefs.contains(r)) break;
      }
    }
  }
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
  auto is_const_mask_and = [](const RtlExpr& expr) {
    return expr.op == RtlOp::kAnd && expr.children.size() == 2 && expr.children[1].IsConstInt() &&
           expr.children[1].int_val > 0 && expr.children[1].int_val <= 0xffff;
  };
  const bool is_bitwise_rmw = (rhs.op == RtlOp::kAnd || rhs.op == RtlOp::kIor);
  // Plain register-register bitwise accumulator chains (`and`/`ior` without a
  // 16-bit constant bitfield mask) normally stay on one pseudo, whereas a
  // constant-mask `andi` and its immediately following `ior`/`xor` on the same
  // hard reg frequently come from distinct `combine_regs`-merged pseudos
  // (`local-alloc.c:1266-1300`).
  bool allow_const_mask_bitwise_split = is_const_mask_and(rhs);
  if (!allow_const_mask_bitwise_split && (rhs.op == RtlOp::kIor || rhs.op == RtlOp::kXor)) {
    for (int k = ci - 1; k >= effective_birth_ci; --k) {
      const Insn& prev = post_reload_block[static_cast<size_t>(core_to_orig_index[k])];
      if (prev.kind == Insn::Kind::kCall) break;
      const RtlExpr* ps = SingleSetOf(prev.pn.pattern);
      if (ps != nullptr && ps->SetDest().op == RtlOp::kReg && ps->SetDest().RegNo() == r) {
        allow_const_mask_bitwise_split = is_const_mask_and(ps->SetSrc());
        break;
      }
    }
  }
  if (is_bitwise_rmw && !allow_const_mask_bitwise_split) {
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
      if (is_bitwise_rmw && !allow_const_mask_bitwise_split) {
        const RtlExpr* ls = SingleSetOf(later.pn.pattern);
        if (ls != nullptr && (ls->SetSrc().op == RtlOp::kAnd || ls->SetSrc().op == RtlOp::kIor)) {
          return false;
        }
      }
    }
  }
  if (!live_at_end_s2.contains(r)) {
    return true;
  }
  // Mirrors `global.c:718-750` (`global_conflicts`: deaths before births),
  // `global.c:904-1030` (`find_reg`), and `flow.c:2505-2555` (`REG_DEAD`):
  // when an in-block load or computed subexpression (`effective_birth_ci >= 0`,
  // not a reg copy or scalar constant init) dies in place at a call-used RMW
  // whose *output* pseudo is live out of the block, `global_alloc` can assign
  // the live-out pseudo the same hard register `r` freed by `(REG_DEAD r)` at
  // `ci`.
  return effective_birth_ci >= 0 && mm.CallUsed(r) && !is_bitwise_rmw && birth_s != nullptr &&
         (birth_s->SetSrc().op == RtlOp::kMem || !birth_s->SetSrc().children.empty());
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
  // Prioritize exact same-hard-reg `(and_const_mask -> ior|xor)` pairs (with no
  // intervening def/kill of that hard reg) right after `post_call` so large
  // blocks with many scratch-reg RMWs do not starve the paired split under
  // `max_alts` or `kTier2FrontPerFamily`.
  for (size_t i = 0; i < ordered_all.size(); ++i) {
    const int si_a = ordered_all[i];
    const RtlExpr* sa = SingleSetOf(base_region.sched_block[static_cast<size_t>(si_a)].pn.pattern);
    if (sa == nullptr || !sa->SetDest().IsHardReg() || sa->SetSrc().op != RtlOp::kAnd ||
        sa->SetSrc().children.size() != 2 || !sa->SetSrc().children[1].IsConstInt() ||
        sa->SetSrc().children[1].int_val <= 0 || sa->SetSrc().children[1].int_val > 0xffff) {
      continue;
    }
    const int r = sa->SetDest().RegNo();
    for (size_t j = i + 1; j < ordered_all.size(); ++j) {
      const int si_b = ordered_all[j];
      const RtlExpr* sb =
          SingleSetOf(base_region.sched_block[static_cast<size_t>(si_b)].pn.pattern);
      if (sb == nullptr || !sb->SetDest().IsHardReg() || sb->SetDest().RegNo() != r) continue;
      if (sb->SetSrc().op != RtlOp::kIor && sb->SetSrc().op != RtlOp::kXor) break;
      bool clobbered_between = false;
      for (int mid = si_a + 1; mid < si_b; ++mid) {
        const Insn& mi = base_region.sched_block[static_cast<size_t>(mid)];
        if (mi.kind == Insn::Kind::kCall && mm.CallUsed(r)) {
          clobbered_between = true;
          break;
        }
        absl::btree_set<int> mfdefs, mpdefs;
        CollectHardRegDefSpans(mi.pn.pattern, mm, &mfdefs, &mpdefs);
        if (mfdefs.contains(r) || mpdefs.contains(r) ||
            HasRegDeadNoteCovering(mi.pn.reg_notes, r, mm)) {
          clobbered_between = true;
          break;
        }
      }
      if (!clobbered_between) {
        subsets.push_back({si_a, si_b});
      }
      break;
    }
  }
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

bool MatchesVolatileTarget(int base, int64_t off, const absl::btree_set<int>& bases,
                           const absl::btree_set<std::pair<int, int64_t>>& fields) {
  return bases.contains(base) || fields.contains({base, off});
}

bool MarkVolatileMemsInExpr(RtlExpr* expr, const absl::btree_set<int>& bases,
                            const absl::btree_set<std::pair<int, int64_t>>& fields) {
  bool changed = false;
  ForEachMemInExprMut(expr, [&](RtlExpr* mem) {
    if (mem->children.empty() || mem->flags.volatil) return;
    int base = -1;
    int64_t off = 0;
    if (ExtractBasePlusConst(mem->children[0], &base, &off) &&
        MatchesVolatileTarget(base, off, bases, fields)) {
      mem->flags.volatil = true;
      mem->flags.unchanging = false;
      changed = true;
    }
  });
  return changed;
}

bool StripRegEquivOnVolatileTargets(std::vector<RtlRegNote>* reg_notes,
                                    const absl::btree_set<int>& bases,
                                    const absl::btree_set<std::pair<int, int64_t>>& fields) {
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
                                        MatchesVolatileTarget(base, off, bases, fields)) {
                                      changed = true;
                                      return true;
                                    }
                                    return false;
                                  }),
                   reg_notes->end());
  return changed;
}

bool StripSequenceSubInsnVolatileEquivNotes(
    RtlExpr* expr, const absl::btree_set<int>& bases,
    const absl::btree_set<std::pair<int, int64_t>>& fields) {
  bool changed = false;
  if (expr->op == RtlOp::kExprList && expr->mode == RtlMachineMode::kRegEquiv &&
      expr->children.size() == 2 && expr->children[0].op == RtlOp::kMem &&
      !expr->children[0].children.empty()) {
    int base = -1;
    int64_t off = 0;
    if (ExtractBasePlusConst(expr->children[0].children[0], &base, &off) &&
        MatchesVolatileTarget(base, off, bases, fields)) {
      *expr = std::move(expr->children[1]);
      return true;
    }
  }
  for (RtlExpr& ch : expr->children) {
    if (StripSequenceSubInsnVolatileEquivNotes(&ch, bases, fields)) changed = true;
  }
  return changed;
}

void PropagateVolatileMemTargetsAcrossCfg(RtlControlFlowGraph* cfg,
                                          const absl::btree_set<int>& bases,
                                          const absl::btree_set<std::pair<int, int64_t>>& fields) {
  if (bases.empty() && fields.empty()) return;
  for (RtlBasicBlock& blk : cfg->rpo_blocks) {
    bool blk_changed = false;
    for (std::string& raw : blk.instructions) {
      auto parsed = ParsePatternAndNotes(raw);
      if (!parsed.ok()) continue;
      bool ch = MarkVolatileMemsInExpr(&parsed->pattern, bases, fields);
      ch |= StripRegEquivOnVolatileTargets(&parsed->reg_notes, bases, fields);
      if (parsed->pattern.op == RtlOp::kSequence) {
        ch |= StripSequenceSubInsnVolatileEquivNotes(&parsed->pattern, bases, fields);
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
      bool ch = MarkVolatileMemsInExpr(&ep->pattern, bases, fields);
      ch |= StripRegEquivOnVolatileTargets(&ep->reg_notes, bases, fields);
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
  // Mirrors `sched.c:834-882` (`true_dependence`/`anti_dependence`/
  // `output_dependence`): setting `MEM_IN_STRUCT_P` simultaneously on every
  // non-`/s` read/store in a block preserves `MEM_IN_STRUCT_P(x) ==
  // MEM_IN_STRUCT_P(y)` between edited accesses and cannot alter any memory
  // dependence edge. Only opposing non-`/s` accesses left unedited by `group`
  // can gain an `in_struct` mismatch.
  absl::btree_set<int> group_struct_writes;
  absl::btree_set<int> group_struct_reads;
  for (const MemAliasFlagEdit& ed : group.edits) {
    if (!ed.set_in_struct) continue;
    if (ed.is_write) {
      group_struct_writes.insert(ed.sched_idx);
    } else {
      group_struct_reads.insert(ed.sched_idx);
    }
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
          if (other != ed.sched_idx && !group_struct_reads.contains(other)) return true;
        }
        for (int other : non_struct_stores) {
          if (other != ed.sched_idx && !group_struct_writes.contains(other)) return true;
        }
      } else {
        const auto& relevant_stores =
            has_non_unchanging_mem ? non_struct_stores : non_struct_unchanging_stores;
        for (int other : relevant_stores) {
          if (other != ed.sched_idx && !group_struct_writes.contains(other)) return true;
        }
      }
    }
  }
  // Pure-load blocks with no aliasing stores/calls cannot change any `kSched1`
  // or `kSched2` dependence edge (`sched.c:762-882`).
  (void)stack_bounds;
  return false;
}

// Mirrors `optabs.c:2485-2498` (`emit_no_conflict_block`), `reload1.c:2928-2934`
// (`eliminate_regs` `case SUBREG`), and `sched.c:834-882`: restoring erased
// `MEM_IN_STRUCT_P`/`RTX_UNCHANGING_P` alias flags alters `sched2`'s dependence
// graph, which can invalidate or shift a Stage-0-aligned invisible `NO_CONFLICT`
// `(clobber (reg:DI ...))` / `(clobber|use (mem ...))` slot. Re-anchors shifted
// `REG_LIBCALL` `(clobber (reg:DI dh))` markers to their canonical
// `optabs.c:2485` position (immediately before their first `SUBREG` write) and
// re-runs `AlignInvisibleNoConflictClobbersForSched2` against the alias-updated
// dependence graph.
bool TryRealignInvisibleClobbersForMemAliasCand(const ParsedSchedRegion& base_region,
                                                absl::Span<const Insn> updated, size_t b,
                                                const RegFacts& facts_s2, const MachineModel& mm,
                                                const absl::btree_set<int>& live_at_end_s2,
                                                bool reset_libcall_clobbers_first,
                                                RtlBasicBlock* cand_blk) {
  auto is_reg_libcall_clobber_pn = [](const RtlPatternAndNotes& pn) {
    return pn.pattern.op == RtlOp::kClobber && pn.pattern.children.size() == 1 &&
           pn.pattern.children[0].IsHardReg() &&
           pn.pattern.children[0].mode == RtlMachineMode::kDi &&
           std::any_of(pn.reg_notes.begin(), pn.reg_notes.end(),
                       [](const RtlRegNote& n) { return n.kind == RtlMachineMode::kRegLibcall; });
  };
  auto is_mem_invisible_pn = [](const RtlPatternAndNotes& pn) {
    if (pn.pattern.children.size() != 1 || !pn.pattern.children[0].IsMem()) return false;
    if (pn.pattern.op == RtlOp::kClobber) return true;
    if (pn.pattern.op != RtlOp::kUse) return false;
    return pn.reg_notes.empty() ||
           (pn.reg_notes.size() == 1 && pn.reg_notes[0].kind == RtlMachineMode::kRegDead &&
            pn.reg_notes[0].datum == pn.pattern.children[0]);
  };

  std::vector<size_t> cur_order(updated.size());
  for (size_t s = 0; s < updated.size(); ++s) {
    cur_order[s] = s;
  }
  bool any_invisible = false;
  bool any_reset_moved = false;
  for (size_t s = 0; s < updated.size(); ++s) {
    if (is_reg_libcall_clobber_pn(updated[s].pn) || is_mem_invisible_pn(updated[s].pn)) {
      any_invisible = true;
    }
  }
  if (!any_invisible) {
    return false;
  }

  if (reset_libcall_clobbers_first) {
    for (size_t pos = 0; pos < cur_order.size();) {
      const RtlPatternAndNotes& pn = updated[cur_order[pos]].pn;
      if (!is_reg_libcall_clobber_pn(pn)) {
        ++pos;
        continue;
      }
      const int dh = pn.pattern.children[0].RegNo();
      size_t first_subreg_pos = cur_order.size();
      for (size_t j = pos + 1; j < cur_order.size(); ++j) {
        const RtlExpr& jpat = updated[cur_order[j]].pn.pattern;
        if (is_reg_libcall_clobber_pn(updated[cur_order[j]].pn) && jpat.children[0].RegNo() == dh) {
          break;
        }
        if (jpat.IsSet() && jpat.children.size() == 2 && jpat.SetDest().IsSubreg() &&
            jpat.SetDest().mode == RtlMachineMode::kSi && jpat.SetDest().children.size() == 1 &&
            jpat.SetDest().children[0].IsHardReg() &&
            jpat.SetDest().children[0].mode == RtlMachineMode::kDi &&
            jpat.SetDest().children[0].RegNo() == dh) {
          first_subreg_pos = j;
          break;
        }
      }
      if (first_subreg_pos < cur_order.size() && first_subreg_pos > pos + 1) {
        const size_t moved_idx = cur_order[pos];
        cur_order.erase(cur_order.begin() + static_cast<ptrdiff_t>(pos));
        cur_order.insert(cur_order.begin() + static_cast<ptrdiff_t>(first_subreg_pos - 1),
                         moved_idx);
        any_reset_moved = true;
      } else {
        ++pos;
      }
    }
    if (!any_reset_moved) {
      return false;
    }
  }

  std::vector<Insn> work_block;
  work_block.reserve(cur_order.size());
  std::vector<uint8_t> is_invisible_clobber(cur_order.size(), 0);
  for (size_t s = 0; s < cur_order.size(); ++s) {
    work_block.push_back(updated[cur_order[s]]);
    const RtlPatternAndNotes& pn = work_block.back().pn;
    if (is_reg_libcall_clobber_pn(pn) || is_mem_invisible_pn(pn)) {
      is_invisible_clobber[s] = 1;
    }
  }

  std::vector<size_t> final_order = cur_order;
  if (reset_libcall_clobbers_first &&
      IsAchievable(work_block, facts_s2, mm, Phase::kSched2, live_at_end_s2)) {
    // Canonical `optabs.c:2485` position is directly `kSched2`-achievable.
  } else {
    const std::optional<std::vector<int>> perm = detail::AlignInvisibleNoConflictClobbersForSched2(
        work_block, is_invisible_clobber, facts_s2, mm, live_at_end_s2,
        /*is_entry_block=*/(b == 0));
    if (!perm.has_value() || perm->size() != base_region.sched_orig_indices.size()) {
      return false;
    }
    final_order.resize(perm->size());
    for (size_t s = 0; s < perm->size(); ++s) {
      final_order[s] = cur_order[static_cast<size_t>((*perm)[s])];
    }
  }

  bool changed = false;
  for (size_t s = 0; s < final_order.size(); ++s) {
    if (final_order[s] != s) {
      changed = true;
      break;
    }
  }
  if (!changed) {
    return false;
  }
  const std::vector<std::string> orig_insns = cand_blk->instructions;
  for (size_t s = 0; s < final_order.size(); ++s) {
    const size_t dst_idx = base_region.sched_orig_indices[s];
    const size_t src_idx = base_region.sched_orig_indices[final_order[s]];
    cand_blk->instructions[dst_idx] = orig_insns[src_idx];
  }
  SyncBlockPreservingCallFusage(cand_blk);
  return true;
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
    // First re-anchor any Stage-0-shifted `REG_LIBCALL` `(clobber (reg:DI ...))`
    // against the restored alias flags (`optabs.c:2485-2498`, `sched.c:834-882`);
    // if that yields a verified `kSched2`-achievable candidate, emit it first so
    // stale pre-`S2AL` clobber positions do not starve Stage 6.
    RtlBasicBlock realigned_blk = cand_blk;
    if (TryRealignInvisibleClobbersForMemAliasCand(
            base_region, updated, b, facts_s2, mm, live_at_end_s2,
            /*reset_libcall_clobbers_first=*/true, &realigned_blk) &&
        !seen.contains(realigned_blk.instructions)) {
      seen.insert(realigned_blk.instructions);
      out.push_back(std::move(realigned_blk));
      if (out.size() >= max_alts) break;
    }
    if (!IsSched2AchievableFast(updated, orig_inv, b, facts_s2, mm, live_at_end_s2) &&
        !TryRealignInvisibleClobbersForMemAliasCand(
            base_region, updated, b, facts_s2, mm, live_at_end_s2,
            /*reset_libcall_clobbers_first=*/false, &cand_blk)) {
      continue;
    }
    if (seen.contains(cand_blk.instructions)) continue;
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
  const absl::btree_set<int>& prior_used_fprs;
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

// Mirrors `flow.c:2506-2534` and `reload1.c:5641-6494`: when a pure-reader
// `(REG_DEAD gpr)` transfer targets a note-less reload-synthesized cross-bank
// GPR->FPR (`mtc1`) input reload `(set (reg:SF|DF fpr) (reg:SF|DF gpr))` into
// an FP spill register (`32..63`), return its sole dying non-move/non-store
// single-`SET` (or single-`SET` `PARALLEL`) FP consumer in `base_block`
// (verified to follow `mtc1_idx` in `cand_perm` with no intervening `gpr` or
// `fpr` def in either order) so `(REG_DEAD gpr)` attaches onto the reloaded FP
// consumer rather than `mtc1`.
int FindCrossBankMtc1SoleDyingFpConsumer(const std::vector<Insn>& base_block,
                                         absl::Span<const InsnRegReadDefDeaths> info, int mtc1_idx,
                                         int gpr, const RtlRegNote& dead_note,
                                         const std::vector<int>& cand_perm,
                                         const std::vector<int>& pos_in_cand,
                                         const PureSched2BlockCtx& ctx) {
  const Insn& mi = base_block[static_cast<size_t>(mtc1_idx)];
  if (mi.kind != Insn::Kind::kInsn || !mi.pn.reg_notes.empty()) return -1;
  const RtlExpr& pat = mi.pn.pattern;
  if (!pat.IsSet() || pat.children.size() != 2 || !pat.SetDest().IsHardReg() ||
      pat.SetDest().flags.integrated || !pat.SetSrc().IsHardReg() ||
      pat.SetSrc().IsArgPointerReg() || pat.SetDest().mode != pat.SetSrc().mode ||
      (pat.SetDest().mode != RtlMachineMode::kSf && pat.SetDest().mode != RtlMachineMode::kDf)) {
    return -1;
  }
  const int fpr = pat.SetDest().RegNo();
  if (fpr < 32 || fpr >= 64 || pat.SetSrc().RegNo() != gpr || gpr < 2 || gpr >= 32) {
    return -1;
  }
  const int fpr_nr = std::max(1, ctx.mm.HardRegNRegs(fpr, pat.SetDest().mode));
  const int gpr_nr = std::max(1, ctx.mm.HardRegNRegs(gpr, dead_note.datum.mode));
  auto intersects_span = [](const absl::btree_set<int>& regs, int base, int nr) {
    for (int w = 0; w < nr; ++w) {
      if (regs.contains(base + w)) return true;
    }
    return false;
  };
  for (int k = mtc1_idx + 1; k < ctx.bounds.epilogue_begin; ++k) {
    const Insn& ki = base_block[static_cast<size_t>(k)];
    if (ki.kind == Insn::Kind::kCall || ki.kind == Insn::Kind::kJump) break;
    if (intersects_span(info[static_cast<size_t>(k)].reads, fpr, fpr_nr)) {
      const RtlExpr* cset = SingleSetOf(ki.pn.pattern);
      if (ki.kind != Insn::Kind::kInsn || cset == nullptr || cset->children.size() != 2 ||
          cset->SetSrc().IsReg() || cset->SetSrc().IsMem() || cset->SetDest().IsMem()) {
        return -1;
      }
      if (intersects_span(info[static_cast<size_t>(k)].defs, gpr, gpr_nr) ||
          intersects_span(info[static_cast<size_t>(k)].deaths, gpr, gpr_nr) ||
          pos_in_cand[static_cast<size_t>(mtc1_idx)] >= pos_in_cand[static_cast<size_t>(k)]) {
        return -1;
      }
      for (int p = pos_in_cand[static_cast<size_t>(mtc1_idx)] + 1;
           p < pos_in_cand[static_cast<size_t>(k)]; ++p) {
        const int mid = cand_perm[static_cast<size_t>(p)];
        if (intersects_span(info[static_cast<size_t>(mid)].defs, gpr, gpr_nr) ||
            intersects_span(info[static_cast<size_t>(mid)].defs, fpr, fpr_nr)) {
          return -1;
        }
      }
      // Verify `fpr` dies at `k` (overwritten at `k` or never read again before
      // overwrite/call-clobber/exit).
      for (int w = 0; w < fpr_nr; ++w) {
        if (info[static_cast<size_t>(k)].defs.contains(fpr + w)) continue;
        bool killed = false;
        for (int m = k + 1; m < ctx.bounds.epilogue_begin; ++m) {
          if (info[static_cast<size_t>(m)].reads.contains(fpr + w)) return -1;
          if (info[static_cast<size_t>(m)].defs.contains(fpr + w) ||
              (base_block[static_cast<size_t>(m)].kind == Insn::Kind::kCall &&
               ctx.mm.CallUsed(fpr + w))) {
            killed = true;
            break;
          }
        }
        if (!killed && ctx.live_at_end_s2.contains(fpr + w)) return -1;
      }
      return k;
    }
    if (intersects_span(info[static_cast<size_t>(k)].defs, fpr, fpr_nr) ||
        intersects_span(info[static_cast<size_t>(k)].defs, gpr, gpr_nr)) {
      break;
    }
  }
  return -1;
}

bool VerifyPureReaderTransfersPureSched2(
    const std::vector<Insn>& base_block, absl::Span<const InsnRegReadDefDeaths> info,
    absl::Span<const PureReaderTransferSpec> transfers, const std::vector<int>& cand_perm,
    const PureSched2BlockCtx& ctx, std::vector<Insn>* out_trial_base,
    absl::btree_set<int>* out_touched, bool hoist_consumers_for_equiv = true) {
  const int n = static_cast<int>(base_block.size());
  if (static_cast<int>(cand_perm.size()) != n) return false;
  std::vector<int> pos_in_cand(static_cast<size_t>(n), -1);
  for (int p = 0; p < n; ++p) {
    pos_in_cand[static_cast<size_t>(cand_perm[static_cast<size_t>(p)])] = p;
  }

  std::vector<Insn> cand_trial_base = base_block;
  std::vector<std::pair<int, RtlRegNote>> dead_targets;
  std::vector<std::pair<int, int>> resolved_insn_regs;
  absl::btree_set<int> back_transfer_targets;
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
            pos_in_cand[static_cast<size_t>(t.to_idx)], t.regno, ctx.mm,
            /*allow_outgoing_call_arg_copy=*/true) ||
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
    const int fp_cons = FindCrossBankMtc1SoleDyingFpConsumer(
        cand_trial_base, info, t.to_idx, t.regno, moved, cand_perm, pos_in_cand, ctx);
    const int dead_target_idx = (fp_cons >= 0) ? fp_cons : t.to_idx;
    if (fp_cons >= 0) {
      const RtlExpr& mtc_dst = cand_trial_base[static_cast<size_t>(t.to_idx)].pn.pattern.SetDest();
      const int fpr = mtc_dst.RegNo();
      const int fpr_nr = std::max(1, ctx.mm.HardRegNRegs(fpr, mtc_dst.mode));
      auto& knotes = cand_trial_base[static_cast<size_t>(fp_cons)].pn.reg_notes;
      knotes.erase(std::remove_if(knotes.begin(), knotes.end(),
                                  [&](const RtlRegNote& n) {
                                    if (n.kind != RtlMachineMode::kRegDead ||
                                        !n.datum.IsHardReg() || n.datum.IsArgPointerReg()) {
                                      return false;
                                    }
                                    const int nr = n.datum.RegNo();
                                    const int nspan =
                                        std::max(1, ctx.mm.HardRegNRegs(nr, n.datum.mode));
                                    return nr < fpr + fpr_nr && fpr < nr + nspan;
                                  }),
                   knotes.end());
    }
    cand_trial_base[static_cast<size_t>(dead_target_idx)].pn.reg_notes.push_back(moved);
    dead_targets.emplace_back(dead_target_idx, moved);
    resolved_insn_regs.emplace_back(dead_target_idx, t.regno);
    touched.insert(t.from_idx);
    touched.insert(dead_target_idx);
    if (dead_target_idx < t.from_idx) {
      any_back_transfer = true;
      back_transfer_targets.insert(dead_target_idx);
    }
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
  if (hoist_consumers_for_equiv && (any_back_transfer || !ctx.split_rmw_sched_ids.empty())) {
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

void CollectBlockUsedFprs(const RtlBasicBlock& blk, const MachineModel& mm,
                          absl::btree_set<int>* out_fprs) {
  auto record_fprs = [&](const RtlExpr& expr) {
    expr.Visit([&](const RtlExpr& n) {
      if (!n.IsHardReg()) return;
      const int r = n.RegNo();
      if (r < 32 || r >= 64) return;
      const int nr = std::max(1, mm.HardRegNRegs(r, n.mode));
      for (int w = 0; w < nr && r + w < 64; ++w) {
        out_fprs->insert(r + w);
      }
    });
  };
  for (const std::string& raw : blk.instructions) {
    auto pn = ParsePatternAndNotes(raw);
    if (!pn.ok() || pn->pattern.op == RtlOp::kNote) continue;
    record_fprs(pn->pattern);
    for (const RtlExpr& fu : pn->call_fusage) {
      record_fprs(fu);
    }
  }
}

// Mirrors `reload1.c:702, 2229, 4758-4766` (`last_spill_reg = -1`, ascending
// call-used FP `spill_regs[]` first-use order), `config/mips/mips.h:1186-1193`
// (`FIXED_REGISTERS`), `sched.c:3764` (`sched2` with `reload_completed == 1`
// preserves `REG_DEAD` notes untouched), and `flow.c:2504-2529`: if two
// independent first-use FP output-reload producers `j < i` use spill FPRs
// `r1 > r2` (never touched in any earlier block `0 .. block_idx - 1` or earlier
// in this block, proving `sched2` hoisted `j` ahead of `i`), any pure-reader
// `(REG_DEAD r)` attached by Stage 0 to the later insn `i` whose allocatable
// register `r` is also read by `j` belongs on `j`.
void CollectEntryFpReloadRoundRobinDeadRepairs(const std::vector<Insn>& base_block,
                                               absl::Span<const InsnRegReadDefDeaths> info,
                                               const std::vector<std::vector<uint64_t>>& reach,
                                               const PureSched2BlockCtx& ctx,
                                               std::vector<PureReaderTransferSpec>* repairs) {
  if (repairs == nullptr) {
    return;
  }
  const int expected_base = ctx.stack_bounds.frame_pointer_needed ? 30 : 29;
  auto is_fp_reload_out_copy = [&](const Insn& insn, int fpr, RtlMachineMode mode) {
    if (insn.kind != Insn::Kind::kInsn) return false;
    const RtlExpr& pat = insn.pn.pattern;
    if (!pat.IsSet() || pat.children.size() != 2 || !pat.SetSrc().IsHardReg() ||
        pat.SetSrc().flags.integrated || pat.SetSrc().RegNo() != fpr || pat.SetSrc().mode != mode ||
        pat.SetDest().mode != mode || HasRegDeadNoteCovering(insn.pn.reg_notes, fpr, ctx.mm)) {
      return false;
    }
    const RtlExpr& dst = pat.SetDest();
    if (dst.IsHardReg() && !dst.flags.integrated && dst.RegNo() >= 2 && dst.RegNo() < 32) {
      return true;
    }
    int base = -1;
    int64_t off = 0, sz = 0;
    return ctx.stack_bounds.valid && ctx.stack_bounds.has_stack_slot_access_info &&
           ExtractStackBaseDispMem(dst, &base, &off, &sz) && base == expected_base &&
           ctx.stack_bounds.stack_slot_load_offsets.contains(off) &&
           !ctx.stack_bounds.caller_save_slot_offsets.contains(off) &&
           off >= ctx.stack_bounds.min_valid_reload_spill_offset &&
           (ctx.stack_bounds.callee_saved_area_offset < 0 ||
            off < ctx.stack_bounds.callee_saved_area_offset);
  };
  struct EntryFpReloadProd {
    int prod_idx = -1;
    int fpr = -1;
  };
  std::vector<EntryFpReloadProd> prods;
  absl::btree_set<int> touched_fprs = ctx.prior_used_fprs;
  for (int p = ctx.bounds.prologue_end; p < ctx.bounds.epilogue_begin; ++p) {
    const Insn& insn = base_block[static_cast<size_t>(p)];
    if (insn.kind == Insn::Kind::kInsn && insn.pn.pattern.IsSet() &&
        insn.pn.pattern.children.size() == 2 && insn.pn.pattern.SetDest().IsHardReg() &&
        !insn.pn.pattern.SetDest().flags.integrated) {
      const RtlExpr& dst = insn.pn.pattern.SetDest();
      const RtlExpr& src = insn.pn.pattern.SetSrc();
      const int fpr = dst.RegNo();
      if (fpr >= 32 && fpr < 52 &&
          (dst.mode == RtlMachineMode::kSf || dst.mode == RtlMachineMode::kDf) && !src.IsReg() &&
          src.op != RtlOp::kMem && src.op != RtlOp::kConstDouble) {
        const int nr = std::max(1, ctx.mm.HardRegNRegs(fpr, dst.mode));
        bool fresh = true;
        for (int w = 0; w < nr; ++w) {
          if (touched_fprs.contains(fpr + w) || ctx.live_at_end_s2.contains(fpr + w)) {
            fresh = false;
          }
        }
        if (fresh) {
          for (int k = p + 1; k < ctx.bounds.epilogue_begin; ++k) {
            if (base_block[static_cast<size_t>(k)].kind == Insn::Kind::kCall ||
                base_block[static_cast<size_t>(k)].kind == Insn::Kind::kJump) {
              break;
            }
            bool k_touches = false;
            for (int w = 0; w < nr; ++w) {
              if (info[static_cast<size_t>(k)].reads.contains(fpr + w) ||
                  info[static_cast<size_t>(k)].defs.contains(fpr + w)) {
                k_touches = true;
              }
            }
            if (!k_touches) continue;
            if (is_fp_reload_out_copy(base_block[static_cast<size_t>(k)], fpr, dst.mode)) {
              prods.push_back(EntryFpReloadProd{.prod_idx = p, .fpr = fpr});
            }
            break;
          }
        }
      }
    }
    for (int r : info[static_cast<size_t>(p)].reads) {
      if (r >= 32 && r < 64) touched_fprs.insert(r);
    }
    for (int r : info[static_cast<size_t>(p)].defs) {
      if (r >= 32 && r < 64) touched_fprs.insert(r);
    }
  }
  for (size_t a = 0; a < prods.size(); ++a) {
    for (size_t b = a + 1; b < prods.size(); ++b) {
      const int j = prods[a].prod_idx;
      const int i = prods[b].prod_idx;
      if (prods[b].fpr >= prods[a].fpr || CanReach(reach, j, i)) continue;
      const auto& inotes = base_block[static_cast<size_t>(i)].pn.reg_notes;
      for (size_t ni = 0; ni < inotes.size(); ++ni) {
        const RtlRegNote& note = inotes[ni];
        if (note.kind != RtlMachineMode::kRegDead || note.datum.op != RtlOp::kReg) continue;
        const int r = note.datum.RegNo();
        const bool is_alloc_gpr =
            (r >= 2 && r <= 25) || (r == 30 && !ctx.stack_bounds.frame_pointer_needed);
        const bool is_alloc_fpr = (r >= 32 && r <= 63);
        if (!is_alloc_gpr && !is_alloc_fpr) continue;
        const int nr = std::max(1, ctx.mm.HardRegNRegs(r, note.datum.mode));
        bool valid = true;
        bool j_reads = false;
        for (int w = 0; w < nr; ++w) {
          if (info[static_cast<size_t>(i)].defs.contains(r + w) ||
              info[static_cast<size_t>(j)].defs.contains(r + w) ||
              info[static_cast<size_t>(j)].deaths.contains(r + w)) {
            valid = false;
          }
          if (info[static_cast<size_t>(j)].reads.contains(r + w)) j_reads = true;
        }
        for (int k = j + 1; k < i && valid; ++k) {
          for (int w = 0; w < nr; ++w) {
            if (info[static_cast<size_t>(k)].defs.contains(r + w)) valid = false;
          }
        }
        if (valid && j_reads) {
          repairs->push_back(PureReaderTransferSpec{
              .from_idx = i,
              .to_idx = j,
              .regno = r,
              .note_idx = ni,
              .note = note,
          });
        }
      }
    }
  }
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
        // Per `flow.c:2387-2406, 2510-2534`, a `SUBREG` read of a multi-word
        // pseudo (`(subreg:SI (reg:DI p) 1)`) falls through to `case REG:` on
        // `SUBREG_REG(x)` and receives the full multi-word `REG_DEAD` note;
        // post-`alter_subreg` (`final.c`) the insn reads only the sub-word hard
        // register (`r + k`). Match any overlapping read word in `[r, r + nr)`.
        bool j_reads_any = false, j_already_dead = false;
        for (int k = 0; k < nr; ++k) {
          if (info[static_cast<size_t>(j)].reads.contains(r + k)) j_reads_any = true;
          if (info[static_cast<size_t>(j)].deaths.contains(r + k)) j_already_dead = true;
        }
        if (!j_reads_any || j_already_dead) continue;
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
    if (repairs.empty()) {
      CollectEntryFpReloadRoundRobinDeadRepairs(*base_block, info, reach, ctx, &repairs);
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
        // Match any word in `[r, r + nr)` per `flow.c:2387-2406, 2510-2534`
        // (`SUBREG` read of a dying multi-word pseudo after `alter_subreg`).
        bool m_reads_any = false;
        for (int w = 0; w < nr; ++w) {
          if (info[static_cast<size_t>(m)].reads.contains(r + w)) m_reads_any = true;
        }
        if (m_reads_any) last_reader = m;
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
              pos_in_cand[static_cast<size_t>(last_reader)], r, mm,
              /*allow_outgoing_call_arg_copy=*/true) ||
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
        if (touched.size() > active_combo.size() * 2) {
          std::vector<Insn> plain_base;
          absl::btree_set<int> plain_touched;
          if (VerifyPureReaderTransfersPureSched2(alt0_reg.sched_block, info, active_combo,
                                                  *cand_perm, ctx, &plain_base, &plain_touched,
                                                  /*hoist_consumers_for_equiv=*/false) &&
              plain_touched != touched) {
            RtlBasicBlock plain_blk = alt0_blk;
            CommitAttributedNotesToBlock(alt0_reg, plain_base, plain_touched, &plain_blk);
            if (seen->insert(plain_blk.instructions).second) {
              trailing_combo_blks.push_back(std::move(plain_blk));
            }
          }
        }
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

std::vector<PureReaderTransferSpec> CollectPureReaderTransferSpecsForBlock(
    const ParsedSchedRegion& alt0_reg, absl::Span<const InsnRegReadDefDeaths> info,
    const std::vector<std::vector<uint64_t>>& reach, const PostReloadBodyBounds& bounds,
    const MachineModel& mm) {
  auto first_consumer_in_body = [&](int j) -> int {
    const auto& defs_j = info[static_cast<size_t>(j)].defs;
    if (defs_j.empty()) return -1;
    for (int c = j + 1; c < bounds.epilogue_begin; ++c) {
      for (int d : defs_j) {
        if (info[static_cast<size_t>(c)].reads.contains(d)) return c;
      }
      for (int d : defs_j) {
        if (info[static_cast<size_t>(c)].defs.contains(d)) return -1;
      }
    }
    return -1;
  };
  struct RankedSpec {
    int effective_span = 0;
    PureReaderTransferSpec spec;
  };
  std::vector<RankedSpec> nearest_pairs;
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

      std::vector<int> cand_js;
      for (int j = i - 1; j >= bounds.prologue_end; --j) {
        bool j_defs_r = false;
        for (int w = 0; w < nr; ++w) {
          if (info[static_cast<size_t>(j)].defs.contains(r + w)) j_defs_r = true;
        }
        if (j_defs_r) break;
        if (info[static_cast<size_t>(j)].is_call_or_use || CanReach(reach, j, i)) continue;
        // Match any word in `[r, r + nr)` per `flow.c:2387-2406, 2510-2534`
        // (`SUBREG` read of a dying multi-word pseudo after `alter_subreg`).
        bool j_reads_any = false, j_already_dead = false;
        for (int w = 0; w < nr; ++w) {
          if (info[static_cast<size_t>(j)].reads.contains(r + w)) j_reads_any = true;
          if (info[static_cast<size_t>(j)].deaths.contains(r + w)) j_already_dead = true;
        }
        if (!j_reads_any || j_already_dead) continue;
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
        if (!blocked_by_mid_reader) cand_js.push_back(j);
      }
      if (cand_js.empty()) continue;
      const int near_j = cand_js[0];
      const int near_span = i - near_j;
      auto is_mem_load_insn = [&](int idx) {
        const RtlPatternAndNotes& pn = alt0_reg.sched_block[static_cast<size_t>(idx)].pn;
        return pn.pattern.IsSet() && pn.pattern.SetDest().IsHardReg() &&
               mm.TypeOf(pn, Phase::kSched2) == InsnType::kLoad;
      };
      int best_cons_j = -1;
      if (info[static_cast<size_t>(i)].defs.empty() && is_mem_load_insn(near_j)) {
        const int near_cons = first_consumer_in_body(near_j);
        int best_cons_pos = near_cons;
        if (near_cons >= 0) {
          for (size_t k = 1; k < cand_js.size(); ++k) {
            if (!is_mem_load_insn(cand_js[k])) continue;
            const int c_pos = first_consumer_in_body(cand_js[k]);
            if (c_pos > best_cons_pos && CanReach(reach, near_cons, c_pos)) {
              best_cons_pos = c_pos;
              best_cons_j = cand_js[k];
            }
          }
        }
      }
      // Mirrors `sched.c:2385-2429` (`priority`): among non-conflicting sibling
      // loads sharing base `r` before a pure-reader store `i`, the load feeding
      // the latest downstream consumer has shorter remaining critical path and
      // stood last pre-`sched2`.
      if (best_cons_j >= 0) {
        nearest_pairs.push_back(RankedSpec{
            .effective_span = near_span,
            .spec =
                {.from_idx = i, .to_idx = best_cons_j, .regno = r, .note_idx = ni, .note = note},
        });
      }
      nearest_pairs.push_back(RankedSpec{
          .effective_span = near_span,
          .spec = {.from_idx = i, .to_idx = near_j, .regno = r, .note_idx = ni, .note = note},
      });
      for (size_t k = 1; k < cand_js.size(); ++k) {
        if (cand_js[k] == best_cons_j) continue;
        farther_pairs.push_back(PureReaderTransferSpec{
            .from_idx = i, .to_idx = cand_js[k], .regno = r, .note_idx = ni, .note = note});
      }
    }
  }
  std::stable_sort(nearest_pairs.begin(), nearest_pairs.end(),
                   [](const RankedSpec& a, const RankedSpec& b_spec) {
                     return a.effective_span < b_spec.effective_span;
                   });
  std::vector<PureReaderTransferSpec> all_pair_specs;
  all_pair_specs.reserve(nearest_pairs.size() + farther_pairs.size());
  for (RankedSpec& rs : nearest_pairs) {
    all_pair_specs.push_back(std::move(rs.spec));
  }
  all_pair_specs.insert(all_pair_specs.end(), std::make_move_iterator(farther_pairs.begin()),
                        std::make_move_iterator(farther_pairs.end()));
  return all_pair_specs;
}

std::vector<RtlBasicBlock> EnumerateStage2PureReaderCandidatesForBlock(
    const RtlBasicBlock& orig_blk, size_t b, const RegFacts& facts_s2, const MachineModel& mm,
    const PostReloadStackBounds& stack_bounds, const absl::btree_set<int>& live_at_end_s2,
    const absl::btree_set<int>& prior_used_fprs, const absl::btree_set<size_t>& split_rmw_orig_idxs,
    const std::vector<int>* orig_inv = nullptr, size_t max_alts = kMaxStage2PureReaderAlts,
    bool alt0_only = false, size_t* first_step3_idx_out = nullptr,
    size_t* first_step3_plain_idx_out = nullptr) {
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
      .prior_used_fprs = prior_used_fprs,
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

  const size_t step3_cap = (max_alts >= 6) ? (max_alts - 2) : max_alts;
  const std::vector<PureReaderTransferSpec> all_pair_specs =
      CollectPureReaderTransferSpecsForBlock(alt0_reg, info, reach, bounds, mm);

  // Step 2a: Preimage-implied (possibly multi-register) pure-reader transfers.
  CollectPreimageImpliedPureReaderCandidates(
      alt0_blk, alt0_reg, info, ctx, alt0_repaired ? nullptr : orig_inv, max_alts, &seen, &out);

  // Step 2b: Pure-`REG_EQUIV` obstructed/spurious edits without `REG_DEAD` transfer.
  const size_t step2b_cap =
      (!all_pair_specs.empty() && step3_cap > 2) ? std::max(out.size(), step3_cap - 2) : max_alts;
  CollectPureEquivOnlyCandidatesForBlock(alt0_blk, alt0_reg, info, reach, ctx,
                                         alt0_repaired ? nullptr : orig_inv, step2b_cap, &seen,
                                         &out);

  // Step 3: Enumerate single pure-reader `(REG_DEAD r)` transfers (`from_idx -> to_idx`),
  // scanning nearest / consumer-latest non-dominated reader `j` per `(i, r)` across the
  // whole block first while reserving 2 slots for Step 4 simultaneous multi-register combos.
  std::vector<int> base_order(static_cast<size_t>(n));
  if (alt0_repaired && static_cast<int>(alt0_cand.size()) == n) {
    base_order = alt0_cand;
  } else {
    std::iota(base_order.begin(), base_order.end(), 0);
  }

  const size_t pre_step3_size = out.size();
  const size_t step3_budget = (step3_cap > pre_step3_size) ? (step3_cap - pre_step3_size) : 0;
  std::vector<RtlBasicBlock> step3_equiv_blks;
  std::vector<RtlBasicBlock> step3_plain_blks;
  std::vector<RtlBasicBlock> step3_fallback_plain_blks;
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
        // Under `-O2` (`toplev.c:3028-3054, 3396-3399`), `schedule_insns` (`kSched1`) can
        // already schedule a sibling load carrying `(REG_DEAD base)` ahead of an
        // earlier load's consumer before `update_equiv_regs` runs, causing
        // `validate_equiv_mem` (`local-alloc.c:575-600, 1039-1056`) to reject
        // `REG_EQUIV` on the earlier load. Also retain the plain `REG_DEAD`-only
        // transfer without speculative consumer-hoist `REG_EQUIV` additions.
        if (modifies_equiv && step3_fallback_plain_blks.size() < step3_budget) {
          std::vector<Insn> plain_base;
          absl::btree_set<int> plain_touched;
          if (VerifyPureReaderTransfersPureSched2(alt0_reg.sched_block, info, verified_specs,
                                                  verified_perm, ctx, &plain_base, &plain_touched,
                                                  /*hoist_consumers_for_equiv=*/false) &&
              plain_touched != touched) {
            RtlBasicBlock plain_blk = alt0_blk;
            CommitAttributedNotesToBlock(alt0_reg, plain_base, plain_touched, &plain_blk);
            if (!seen.contains(plain_blk.instructions) &&
                step3_queued.insert(plain_blk.instructions).second) {
              if (plain_touched.size() > transfer_indices.size()) {
                step3_equiv_blks.push_back(std::move(plain_blk));
              } else {
                step3_fallback_plain_blks.push_back(std::move(plain_blk));
              }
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
  std::optional<std::vector<std::string>> first_step3_insns;
  for (RtlBasicBlock& cand_blk : step3_equiv_blks) {
    if (out.size() >= step3_cap) break;
    if (seen.insert(cand_blk.instructions).second) {
      if (!first_step3_insns.has_value()) {
        first_step3_insns = cand_blk.instructions;
      }
      out.push_back(std::move(cand_blk));
    }
  }
  std::optional<std::vector<std::string>> first_plain_insns;
  for (RtlBasicBlock& cand_blk : step3_plain_blks) {
    if (out.size() >= step3_cap) break;
    if (seen.insert(cand_blk.instructions).second) {
      if (!first_step3_insns.has_value()) {
        first_step3_insns = cand_blk.instructions;
      }
      if (!first_plain_insns.has_value()) {
        first_plain_insns = cand_blk.instructions;
      }
      out.push_back(std::move(cand_blk));
    }
  }
  for (RtlBasicBlock& cand_blk : step3_fallback_plain_blks) {
    if (out.size() >= step3_cap) break;
    if (seen.insert(cand_blk.instructions).second) {
      if (!first_step3_insns.has_value()) {
        first_step3_insns = cand_blk.instructions;
      }
      if (!first_plain_insns.has_value()) {
        first_plain_insns = cand_blk.instructions;
      }
      out.push_back(std::move(cand_blk));
    }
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
  // Resolve post-Step-4 indices for the first Step-3 candidate (both overall
  // and plain `REG_DEAD`-only) since Step 4 inserts `front_combo_blks` ahead
  // of `step3_out_begin`.
  if (first_step3_idx_out != nullptr && first_step3_insns.has_value()) {
    for (size_t i = 0; i < out.size(); ++i) {
      if (out[i].instructions == *first_step3_insns) {
        *first_step3_idx_out = i;
        break;
      }
    }
  }
  if (first_step3_plain_idx_out != nullptr && first_plain_insns.has_value()) {
    for (size_t i = 0; i < out.size(); ++i) {
      if (out[i].instructions == *first_plain_insns) {
        *first_step3_plain_idx_out = i;
        break;
      }
    }
  }
  return out;
}

// Counts pre-existing top-level `REG_LIBCALL` / `REG_RETVAL` LIFO depth across
// blocks `0..b-1`, mirroring `gcc_context.cc:3427-3450` (`open_libcalls`).
int CountPreexistingOpenLibcallsBeforeBlock(const RtlControlFlowGraph& cfg, size_t b) {
  int open = 0;
  for (size_t i = 0; i < b && i < cfg.rpo_blocks.size(); ++i) {
    for (const std::string& raw : cfg.rpo_blocks[i].instructions) {
      auto p = ParsePatternAndNotes(raw);
      if (!p.ok() || p->pattern.op == RtlOp::kCodeLabel || p->pattern.op == RtlOp::kBarrier ||
          p->pattern.op == RtlOp::kNote) {
        continue;
      }
      for (const RtlRegNote& note : p->reg_notes) {
        if (note.list_op != RtlOp::kInsnList) continue;
        if (note.kind == RtlMachineMode::kRegLibcall) {
          ++open;
        } else if (note.kind == RtlMachineMode::kRegRetval && open > 0) {
          --open;
        }
      }
    }
  }
  return open;
}

// Builds a block with compiler `optabs.c` libcall `REG_LIBCALL` / `REG_RETVAL`
// notes attached (`optabs.c:2554-2618`, `jump.c:432-497, 3393-3456`,
// `reorg.c:553, 2948`, `gcc_context.cc:3427-3450`), preserving LIFO
// `open_libcalls` balance against pre-existing and peer libcall notes. Returns
// `std::nullopt` when no eligible libcall is annotated or `verify_sched2` fails.
std::optional<RtlBasicBlock> BuildLibcallNotesCandidateForBlock(
    const RtlBasicBlock& orig_blk, size_t b, const MachineModel& mm,
    int preexisting_open_libcalls_in, int* out_open_libcalls_after, const RegFacts* facts_s2,
    const absl::btree_set<int>* live_at_end_s2, const std::vector<int>* orig_inv,
    bool verify_sched2) {
  const size_t n = orig_blk.instructions.size();
  int preexisting_open_libcalls = preexisting_open_libcalls_in;
  if (n == 0) {
    if (out_open_libcalls_after != nullptr) *out_open_libcalls_after = preexisting_open_libcalls;
    return std::nullopt;
  }

  auto extract_libcall_ret = [](const RtlExpr& pat, int* out_ret_hr,
                                RtlMachineMode* out_ret_mode) -> bool {
    bool is_libcall = false;
    int ret_hr = -1;
    RtlMachineMode ret_mode = RtlMachineMode::kNone;
    pat.Visit([&](const RtlExpr& e) {
      if (e.op == RtlOp::kSet && e.children.size() == 2 && e.SetDest().IsHardReg() &&
          e.SetSrc().op == RtlOp::kCall && !e.SetSrc().children.empty() &&
          e.SetSrc().children[0].op == RtlOp::kMem && !e.SetSrc().children[0].children.empty() &&
          e.SetSrc().children[0].children[0].op == RtlOp::kSymbolRef) {
        const std::string& sym = e.SetSrc().children[0].children[0].str_val;
        if (IsGcc272OptabsLibcallSymbol(sym)) {
          is_libcall = true;
          ret_hr = e.SetDest().RegNo();
          ret_mode = e.SetDest().mode;
        }
      }
    });
    if (!is_libcall || (ret_hr != 2 && ret_hr != 32)) return false;
    *out_ret_hr = ret_hr;
    *out_ret_mode = ret_mode;
    return true;
  };
  auto has_note_kind = [](const std::vector<RtlRegNote>& notes, RtlMachineMode kind) {
    return std::any_of(notes.begin(), notes.end(),
                       [kind](const RtlRegNote& note) { return note.kind == kind; });
  };
  auto extract_reg_word_range = [&mm](const RtlExpr& raw, int* out_start, int* out_nregs) -> bool {
    if (raw.op == RtlOp::kSubreg && raw.children.size() == 1 && raw.children[0].IsHardReg() &&
        !raw.children[0].IsArgPointerReg()) {
      const int start = raw.children[0].RegNo() + static_cast<int>(raw.int_val);
      *out_start = start;
      *out_nregs = std::max(1, mm.HardRegNRegs(start, raw.mode));
      return true;
    }
    if (raw.IsHardReg() && !raw.IsArgPointerReg()) {
      const int start = raw.RegNo();
      *out_start = start;
      *out_nregs = std::max(1, mm.HardRegNRegs(start, raw.mode));
      return true;
    }
    return false;
  };
  auto is_abi_arg_word = [](int r) { return (r >= 4 && r <= 7) || (r >= 44 && r <= 47); };
  auto is_abi_arg_setup = [&](const RtlExpr& pat) {
    if (!pat.IsSet()) return false;
    int start = -1, nregs = 0;
    if (!extract_reg_word_range(pat.SetDest(), &start, &nregs)) return false;
    for (int w = start; w < start + nregs; ++w) {
      if (!is_abi_arg_word(w)) return false;
    }
    return true;
  };
  auto writes_any_abi_arg_reg = [&](const RtlExpr& pat) {
    bool writes = false;
    auto check_stmt = [&](const RtlExpr& st) {
      if ((st.op == RtlOp::kSet || st.op == RtlOp::kClobber) && !st.children.empty()) {
        int start = -1, nregs = 0;
        if (extract_reg_word_range(st.children[0], &start, &nregs)) {
          for (int w = start; w < start + nregs; ++w) {
            if (is_abi_arg_word(w)) writes = true;
          }
        }
      }
    };
    if (pat.IsParallel()) {
      for (const RtlExpr& ch : pat.children) check_stmt(ch);
    } else {
      check_stmt(pat);
    }
    return writes;
  };
  auto format_and_sync = [](RtlBasicBlock* blk, size_t idx, const RtlPatternAndNotes& pn) {
    std::string formatted = FormatGccPrintRtlPatternAndNotes(
        pn.pattern, pn.reg_notes, pn.bracketed_notes, /*call_fusage=*/{});
    blk->instructions[idx] = formatted;
    if (idx < blk->rtl_insns.size()) {
      blk->rtl_insns[idx].canonical_pattern = std::move(formatted);
    }
  };

  std::vector<std::optional<RtlPatternAndNotes>> parsed(n);
  std::vector<int> preexisting_open_libcalls_at(n, preexisting_open_libcalls);
  for (size_t i = 0; i < n; ++i) {
    preexisting_open_libcalls_at[i] = preexisting_open_libcalls;
    if (auto p = ParsePatternAndNotes(orig_blk.instructions[i]); p.ok()) {
      if (p->pattern.op != RtlOp::kCodeLabel && p->pattern.op != RtlOp::kBarrier &&
          p->pattern.op != RtlOp::kNote) {
        for (const RtlRegNote& note : p->reg_notes) {
          if (note.list_op != RtlOp::kInsnList) continue;
          if (note.kind == RtlMachineMode::kRegLibcall) {
            ++preexisting_open_libcalls;
          } else if (note.kind == RtlMachineMode::kRegRetval && preexisting_open_libcalls > 0) {
            --preexisting_open_libcalls;
          }
        }
      }
      parsed[i] = *std::move(p);
    }
  }
  if (out_open_libcalls_after != nullptr) {
    *out_open_libcalls_after = preexisting_open_libcalls;
  }

  struct LibcallSpan {
    std::optional<size_t> arg_start_idx;
    bool arg_in_delay_slot = false;
    size_t call_idx = 0;
    size_t retval_idx = 0;
  };
  std::vector<LibcallSpan> libcalls;
  for (size_t i = 0; i < n; ++i) {
    if (!parsed[i].has_value() ||
        has_note_kind(parsed[i]->reg_notes, RtlMachineMode::kRegLibcall) ||
        has_note_kind(parsed[i]->reg_notes, RtlMachineMode::kRegRetval)) {
      continue;
    }
    int ret_hr = -1;
    RtlMachineMode ret_mode = RtlMachineMode::kNone;
    bool matched_call = false;
    if (parsed[i]->pattern.op == RtlOp::kSequence && !parsed[i]->pattern.children.empty()) {
      if (auto sp0 = RtlPatternAndNotes::FromSequenceSubInsn(parsed[i]->pattern.children[0]);
          sp0.ok()) {
        matched_call = extract_libcall_ret(sp0->pattern, &ret_hr, &ret_mode);
      }
    } else {
      matched_call = extract_libcall_ret(parsed[i]->pattern, &ret_hr, &ret_mode);
    }
    if (!matched_call) continue;

    std::optional<size_t> retval_idx;
    const size_t scan_end = std::min(n, i + 4);
    for (size_t j = i + 1; j < scan_end; ++j) {
      if (!parsed[j].has_value() ||
          has_note_kind(parsed[j]->reg_notes, RtlMachineMode::kRegLibcall) ||
          has_note_kind(parsed[j]->reg_notes, RtlMachineMode::kRegRetval)) {
        break;
      }
      const RtlExpr& jp = parsed[j]->pattern;
      if (jp.op == RtlOp::kSequence || jp.op == RtlOp::kCodeLabel || jp.IsCallPattern() ||
          jp.op == RtlOp::kReturn || (jp.IsSet() && jp.SetDest().op == RtlOp::kPc)) {
        break;
      }
      if (jp.IsSet() && jp.SetDest().IsHardReg() && !jp.SetDest().IsArgPointerReg() &&
          jp.SetDest().RegNo() != kMipsStackPointerRegno &&
          jp.SetDest().RegNo() != kMipsFramePointerRegno && jp.SetSrc().IsHardReg() &&
          jp.SetSrc().RegNo() == ret_hr && jp.SetDest().mode == ret_mode &&
          jp.SetSrc().mode == ret_mode) {
        retval_idx = j;
        break;
      }
      if (jp.IsSet() && jp.SetDest().IsHardReg() && jp.SetDest().RegNo() == ret_hr) {
        break;
      }
    }
    if (!retval_idx.has_value()) continue;

    std::optional<size_t> arg_start;
    bool arg_in_delay_slot = false;
    absl::btree_set<int> seen_arg_words;
    if (parsed[i]->pattern.op == RtlOp::kSequence && parsed[i]->pattern.children.size() >= 2) {
      if (auto slot_pn = RtlPatternAndNotes::FromSequenceSubInsn(parsed[i]->pattern.children[1]);
          slot_pn.ok() && is_abi_arg_setup(slot_pn->pattern)) {
        int start = -1, nregs = 0;
        if (extract_reg_word_range(slot_pn->pattern.SetDest(), &start, &nregs)) {
          for (int w = start; w < start + nregs; ++w) seen_arg_words.insert(w);
        }
      }
    }
    size_t skipped_non_arg = 0;
    constexpr size_t kMaxLibcallPreArgNonArgGap = 3;
    for (size_t k = i; k > 0; --k) {
      const size_t prev = k - 1;
      if (!parsed[prev].has_value() ||
          has_note_kind(parsed[prev]->reg_notes, RtlMachineMode::kRegLibcall) ||
          has_note_kind(parsed[prev]->reg_notes, RtlMachineMode::kRegRetval)) {
        break;
      }
      const RtlExpr& pp = parsed[prev]->pattern;
      if (pp.op == RtlOp::kSequence || pp.op == RtlOp::kCodeLabel || pp.IsCallPattern() ||
          pp.op == RtlOp::kReturn || (pp.IsSet() && pp.SetDest().op == RtlOp::kPc)) {
        break;
      }
      if (is_abi_arg_setup(pp)) {
        int start = -1, nregs = 0;
        if (!extract_reg_word_range(pp.SetDest(), &start, &nregs)) break;
        bool overlaps_seen = false;
        for (int w = start; w < start + nregs; ++w) {
          if (seen_arg_words.contains(w)) {
            overlaps_seen = true;
            break;
          }
        }
        if (overlaps_seen) break;
        for (int w = start; w < start + nregs; ++w) seen_arg_words.insert(w);
        arg_start = prev;
        continue;
      }
      // Mirrors `sched.c` + `reorg.c:2932`: `sched2` or a `reorg` delay-slot
      // split can interleave independent non-arg instructions between a
      // libcall's argument-setup moves or before the `CALL_INSN`.
      if (skipped_non_arg < kMaxLibcallPreArgNonArgGap && !writes_any_abi_arg_reg(pp)) {
        for (const RtlRegNote& rn : parsed[prev]->reg_notes) {
          if (rn.kind == RtlMachineMode::kRegDead) {
            int dstart = -1, dnregs = 0;
            if (extract_reg_word_range(rn.datum, &dstart, &dnregs)) {
              for (int w = dstart; w < dstart + dnregs; ++w) {
                if (is_abi_arg_word(w)) seen_arg_words.insert(w);
              }
            }
          }
        }
        ++skipped_non_arg;
        continue;
      }
      break;
    }
    if (!arg_start.has_value() && parsed[i]->pattern.op == RtlOp::kSequence &&
        parsed[i]->pattern.children.size() >= 2) {
      if (auto slot_pn = RtlPatternAndNotes::FromSequenceSubInsn(parsed[i]->pattern.children[1]);
          slot_pn.ok() && is_abi_arg_setup(slot_pn->pattern) &&
          !has_note_kind(slot_pn->reg_notes, RtlMachineMode::kRegLibcall) &&
          !has_note_kind(slot_pn->reg_notes, RtlMachineMode::kRegRetval)) {
        arg_start = i;
        arg_in_delay_slot = true;
      }
    }
    if ((!arg_start.has_value() || arg_in_delay_slot) &&
        preexisting_open_libcalls_at[*retval_idx] > 0) {
      continue;
    }
    libcalls.push_back(LibcallSpan{.arg_start_idx = arg_start,
                                   .arg_in_delay_slot = arg_in_delay_slot,
                                   .call_idx = i,
                                   .retval_idx = *retval_idx});
  }
  if (libcalls.empty()) return std::nullopt;

  RtlBasicBlock cand_blk = orig_blk;
  if (cand_blk.rtl_insns.size() != n) {
    cand_blk.SyncRtlInsnsFromInstructions();
  }
  bool modified = false;
  for (size_t li = 0; li < libcalls.size(); ++li) {
    const LibcallSpan& lc = libcalls[li];
    if ((!lc.arg_start_idx.has_value() || lc.arg_in_delay_slot) &&
        preexisting_open_libcalls_at[lc.retval_idx] > 0) {
      continue;
    }
    bool retval_crossed = false;
    for (size_t lj = 0; lj < libcalls.size(); ++lj) {
      if (lj == li || !libcalls[lj].arg_start_idx.has_value()) continue;
      const size_t other_start = *libcalls[lj].arg_start_idx;
      if (other_start <= lc.retval_idx && lc.retval_idx < libcalls[lj].retval_idx) {
        retval_crossed = true;
        break;
      }
    }
    if (retval_crossed) continue;
    if (has_note_kind(parsed[lc.retval_idx]->reg_notes, RtlMachineMode::kRegRetval)) {
      continue;
    }
    if (lc.arg_start_idx.has_value()) {
      const size_t aidx = *lc.arg_start_idx;
      if (lc.arg_in_delay_slot) {
        RtlExpr& slot_expr = parsed[aidx]->pattern.children[1];
        auto slot_pn = RtlPatternAndNotes::FromSequenceSubInsn(slot_expr);
        if (!slot_pn.ok() || has_note_kind(slot_pn->reg_notes, RtlMachineMode::kRegLibcall)) {
          continue;
        }
        slot_pn->reg_notes.push_back(RtlRegNote{
            .kind = RtlMachineMode::kRegLibcall,
            .list_op = RtlOp::kInsnList,
            .datum = RtlExpr::MakeNil(),
        });
        slot_expr = RtlExpr::MakeInsnWrapper(slot_expr.op, slot_expr.flags, *slot_pn);
        format_and_sync(&cand_blk, aidx, *parsed[aidx]);
      } else {
        if (has_note_kind(parsed[aidx]->reg_notes, RtlMachineMode::kRegLibcall)) {
          continue;
        }
        parsed[aidx]->reg_notes.push_back(RtlRegNote{
            .kind = RtlMachineMode::kRegLibcall,
            .list_op = RtlOp::kInsnList,
            .datum = RtlExpr::MakeNil(),
        });
        format_and_sync(&cand_blk, aidx, *parsed[aidx]);
      }
    }
    parsed[lc.retval_idx]->reg_notes.push_back(RtlRegNote{
        .kind = RtlMachineMode::kRegRetval,
        .list_op = RtlOp::kInsnList,
        .datum = RtlExpr::MakeNil(),
    });
    format_and_sync(&cand_blk, lc.retval_idx, *parsed[lc.retval_idx]);
    modified = true;
  }
  if (!modified) return std::nullopt;
  if (verify_sched2 && facts_s2 != nullptr && live_at_end_s2 != nullptr &&
      !BlockHasSequenceInsn(cand_blk)) {
    const ParsedSchedRegion cand_reg = ParseBlockForSchedModel(cand_blk, b, Phase::kSched2);
    if (cand_reg.valid && !cand_reg.has_mid_block_loop_barrier && cand_reg.sched_block.size() > 1 &&
        !IsSched2AchievableFast(cand_reg.sched_block, orig_inv, b, *facts_s2, mm,
                                *live_at_end_s2)) {
      return std::nullopt;
    }
  }
  return cand_blk;
}

// Builds a block with `REG_NO_CONFLICT` notes attached to all
// `emit_no_conflict_block` `(clobber (reg:DI dh)) (REG_LIBCALL)` word-write
// pairs (`optabs.c:2485-2526`, `local-alloc.c:2282-2312`), permitting
// `src == dh` and excluding only self-move `src == dh + 1`. Returns
// `std::nullopt` when no eligible pairs exist or `verify_sched2` fails.
std::optional<RtlBasicBlock> BuildStage2NoConflictNotesCandidateForBlock(
    const RtlBasicBlock& orig_blk, size_t b, const RegFacts* facts_s2, const MachineModel* mm,
    const absl::btree_set<int>* live_at_end_s2, const std::vector<int>* orig_inv,
    bool verify_sched2) {
  const size_t n = orig_blk.instructions.size();
  if (n < 3) return std::nullopt;
  auto has_note_kind = [](const std::vector<RtlRegNote>& notes, RtlMachineMode kind) {
    return std::any_of(notes.begin(), notes.end(),
                       [kind](const RtlRegNote& note) { return note.kind == kind; });
  };
  std::vector<std::optional<RtlPatternAndNotes>> parsed(n);
  for (size_t i = 0; i < n; ++i) {
    auto p = ParsePatternAndNotes(orig_blk.instructions[i]);
    if (p.ok()) parsed[i] = *std::move(p);
  }
  struct NoConflictSite {
    size_t lo_idx = 0;
    size_t hi_idx = 0;
    bool lo_in_slot = false;
    bool hi_in_slot = false;
    RtlExpr src_reg;
  };
  std::vector<NoConflictSite> nc_sites;
  for (size_t c = 0; c < n; ++c) {
    if (!parsed[c].has_value()) continue;
    const RtlExpr& cp = parsed[c]->pattern;
    if (cp.op != RtlOp::kClobber || cp.children.size() != 1 || !cp.children[0].IsHardReg() ||
        cp.children[0].mode != RtlMachineMode::kDi ||
        !has_note_kind(parsed[c]->reg_notes, RtlMachineMode::kRegLibcall)) {
      continue;
    }
    const int dh = cp.children[0].RegNo();
    std::optional<size_t> lo_idx;
    std::optional<size_t> hi_idx;
    bool lo_in_slot = false;
    bool hi_in_slot = false;
    RtlExpr src_reg;
    auto try_match_subreg_write = [&](size_t k, const RtlPatternAndNotes& kpn, bool in_slot) {
      const RtlExpr& kp = kpn.pattern;
      if (kp.IsSet() && kp.SetDest().op == RtlOp::kSubreg &&
          kp.SetDest().mode == RtlMachineMode::kSi && kp.SetDest().children.size() == 1 &&
          kp.SetDest().children[0].IsHardReg() &&
          kp.SetDest().children[0].mode == RtlMachineMode::kDi &&
          kp.SetDest().children[0].RegNo() == dh) {
        if (kp.SetDest().int_val == 1 && !lo_idx.has_value() &&
            !has_note_kind(kpn.reg_notes, RtlMachineMode::kRegNoConflict) &&
            kp.SetSrc().IsHardReg() && kp.SetSrc().mode == RtlMachineMode::kSi &&
            kp.SetSrc().RegNo() != dh + 1) {
          lo_idx = k;
          lo_in_slot = in_slot;
          src_reg = kp.SetSrc();
        } else if (kp.SetDest().int_val == 0 && !hi_idx.has_value() &&
                   !has_note_kind(kpn.reg_notes, RtlMachineMode::kRegNoConflict)) {
          hi_idx = k;
          hi_in_slot = in_slot;
        }
      }
    };
    for (size_t k = c + 1; k < n; ++k) {
      if (!parsed[k].has_value()) break;
      const RtlExpr& kp = parsed[k]->pattern;
      // Mirrors `reorg.c:2948` (`fill_simple_delay_slots`): a word write of an
      // `emit_no_conflict_block` may sit in the delay slot of a following
      // `CALL_INSN` or non-annulled `JUMP_INSN` `SEQUENCE` (`children[1]`) and
      // unpacks back before the call/branch in Stage 1.
      if (kp.op == RtlOp::kSequence) {
        if (kp.children.size() == 2 &&
            (kp.children[0].op == RtlOp::kCallInsn ||
             (kp.children[0].op == RtlOp::kJumpInsn && !kp.children[0].flags.unchanging &&
              !kp.children[1].flags.in_struct))) {
          if (auto slot_pn = RtlPatternAndNotes::FromSequenceSubInsn(kp.children[1]);
              slot_pn.ok()) {
            try_match_subreg_write(k, *slot_pn, /*in_slot=*/true);
          }
        }
        break;
      }
      const bool closes_this_or_non_di_retval =
          has_note_kind(parsed[k]->reg_notes, RtlMachineMode::kRegRetval) &&
          (!kp.IsSet() || !kp.SetDest().IsHardReg() || kp.SetDest().mode != RtlMachineMode::kDi ||
           kp.SetDest().RegNo() == dh || (kp.SetSrc().IsHardReg() && kp.SetSrc().RegNo() == dh));
      if (kp.op == RtlOp::kCodeLabel || kp.IsCallPattern() || kp.op == RtlOp::kReturn ||
          (kp.IsSet() && kp.SetDest().op == RtlOp::kPc) || closes_this_or_non_di_retval) {
        break;
      }
      // Per `optabs.c:2485-2525` (`emit_no_conflict_block`), a later
      // `(clobber (reg:DI dh))` begins a distinct block for `dh`; stop so an
      // earlier clobber never steals a later block's subreg writes.
      if (kp.op == RtlOp::kClobber && kp.children.size() == 1 && kp.children[0].IsHardReg() &&
          kp.children[0].mode == RtlMachineMode::kDi && kp.children[0].RegNo() == dh) {
        break;
      }
      try_match_subreg_write(k, *parsed[k], /*in_slot=*/false);
      if (lo_idx.has_value() && hi_idx.has_value()) break;
    }
    if (lo_idx.has_value() && hi_idx.has_value()) {
      // Per `optabs.c:2485-2526`, `local-alloc.c:1369-1375, 1762-1779, 2276-2312`,
      // `global.c:703`, and `combine.c:920-923`, a `REG_NO_CONFLICT(src)` note
      // on `(clobber (reg:DI dh))` word writes is mandatory whenever `src == dh`
      // (register overlap in `local-alloc`/`global` is impossible without it),
      // and can otherwise affect downstream passes only when `src` dies at
      // `lo_idx`/`hi_idx` (`local-alloc.c:1374, 2276`) or an earlier instruction
      // in the same block defines `src` (`combine.c:922-923`).
      const int src_hr = src_reg.RegNo();
      bool src_observable = (src_hr == dh);
      auto has_dead_on_site = [&](size_t idx, bool in_slot) -> bool {
        if (!in_slot) return HasRegDeadNoteCovering(parsed[idx]->reg_notes, src_hr, *mm);
        auto sp = RtlPatternAndNotes::FromSequenceSubInsn(parsed[idx]->pattern.children[1]);
        return sp.ok() && HasRegDeadNoteCovering(sp->reg_notes, src_hr, *mm);
      };
      if (!src_observable && mm != nullptr) {
        if (has_dead_on_site(*lo_idx, lo_in_slot) || has_dead_on_site(*hi_idx, hi_in_slot)) {
          src_observable = true;
        }
      }
      if (!src_observable && mm != nullptr) {
        const size_t limit = std::max(*lo_idx, *hi_idx);
        for (size_t j = 0; j < limit; ++j) {
          if (j == c || !parsed[j].has_value()) continue;
          absl::btree_set<int> fdefs;
          absl::btree_set<int> pdefs;
          CollectHardRegDefSpans(parsed[j]->pattern, *mm, &fdefs, &pdefs);
          if (fdefs.contains(src_hr) || pdefs.contains(src_hr)) {
            src_observable = true;
            break;
          }
        }
      }
      if (src_observable) {
        nc_sites.push_back(NoConflictSite{.lo_idx = *lo_idx,
                                          .hi_idx = *hi_idx,
                                          .lo_in_slot = lo_in_slot,
                                          .hi_in_slot = hi_in_slot,
                                          .src_reg = std::move(src_reg)});
      }
    }
  }
  if (nc_sites.empty()) {
    return std::nullopt;
  }
  RtlBasicBlock cand_blk = orig_blk;
  if (cand_blk.rtl_insns.size() != n) {
    cand_blk.SyncRtlInsnsFromInstructions();
  }
  bool modified = false;
  for (const NoConflictSite& site : nc_sites) {
    const int src_hr = site.src_reg.RegNo();
    const RtlExpr hi_pat =
        site.hi_in_slot
            ? RtlPatternAndNotes::FromSequenceSubInsn(parsed[site.hi_idx]->pattern.children[1])
                  ->pattern
            : parsed[site.hi_idx]->pattern;
    // Mirrors `optabs.c:2485-2526` + `local-alloc.c:2306-2308` (`no_conflict_p`):
    // when `hi_idx` does not mention `src_reg` (e.g. `zero_extendsidi2`
    // `(const_int 0)`) and `src_reg` was redefined between `lo_idx` and
    // `hi_idx` after `sched1`/`sched2` interleaved unrelated instructions,
    // attaching `(REG_NO_CONFLICT src_reg)` onto `hi_idx` would bind to the
    // unrelated redefined pseudo rather than `lo_idx`'s source.
    bool skip_hi_nc = false;
    if (mm != nullptr && !hi_pat.ContainsReg(src_hr)) {
      const size_t lo_pos = std::min(site.lo_idx, site.hi_idx);
      const size_t hi_pos = std::max(site.lo_idx, site.hi_idx);
      for (size_t j = lo_pos + 1; j < hi_pos; ++j) {
        if (!parsed[j].has_value()) continue;
        absl::btree_set<int> fdefs;
        absl::btree_set<int> pdefs;
        CollectHardRegDefSpans(parsed[j]->pattern, *mm, &fdefs, &pdefs);
        if (fdefs.contains(src_hr) || pdefs.contains(src_hr)) {
          skip_hi_nc = true;
          break;
        }
      }
    }
    const std::pair<size_t, bool> targets[2] = {{site.lo_idx, site.lo_in_slot},
                                                {site.hi_idx, site.hi_in_slot}};
    for (size_t ti = 0; ti < 2; ++ti) {
      if (ti == 1 && skip_hi_nc) continue;
      const auto& [idx, in_slot] = targets[ti];
      if (in_slot) {
        RtlExpr& slot_expr = parsed[idx]->pattern.children[1];
        auto slot_pn = RtlPatternAndNotes::FromSequenceSubInsn(slot_expr);
        if (!slot_pn.ok() || has_note_kind(slot_pn->reg_notes, RtlMachineMode::kRegNoConflict)) {
          continue;
        }
        slot_pn->reg_notes.push_back(RtlRegNote{
            .kind = RtlMachineMode::kRegNoConflict,
            .list_op = RtlOp::kExprList,
            .datum = site.src_reg,
        });
        slot_expr = RtlExpr::MakeInsnWrapper(slot_expr.op, slot_expr.flags, *slot_pn);
      } else {
        if (has_note_kind(parsed[idx]->reg_notes, RtlMachineMode::kRegNoConflict)) {
          continue;
        }
        parsed[idx]->reg_notes.push_back(RtlRegNote{
            .kind = RtlMachineMode::kRegNoConflict,
            .list_op = RtlOp::kExprList,
            .datum = site.src_reg,
        });
      }
      std::string formatted = FormatGccPrintRtlPatternAndNotes(
          parsed[idx]->pattern, parsed[idx]->reg_notes, parsed[idx]->bracketed_notes,
          /*call_fusage=*/{});
      cand_blk.instructions[idx] = formatted;
      if (idx < cand_blk.rtl_insns.size()) {
        cand_blk.rtl_insns[idx].canonical_pattern = std::move(formatted);
      }
      modified = true;
    }
  }
  if (!modified) {
    return std::nullopt;
  }
  if (verify_sched2 && facts_s2 != nullptr && mm != nullptr && live_at_end_s2 != nullptr &&
      !BlockHasSequenceInsn(cand_blk)) {
    const ParsedSchedRegion cand_reg = ParseBlockForSchedModel(cand_blk, b, Phase::kSched2);
    if (cand_reg.valid && !cand_reg.has_mid_block_loop_barrier && cand_reg.sched_block.size() > 1 &&
        !IsSched2AchievableFast(cand_reg.sched_block, orig_inv, b, *facts_s2, *mm,
                                *live_at_end_s2)) {
      return std::nullopt;
    }
  }
  return cand_blk;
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

struct Stage2AlPrEntry {
  std::vector<RtlBasicBlock> cands;
  std::vector<size_t> order;
};

std::vector<Stage2AlPrEntry> BuildStage2AlPrEntries(
    const RtlControlFlowGraph& base_cfg, size_t b, absl::Span<const RtlBasicBlock> al_cands,
    const RegFacts& facts_s2, const MachineModel& mm, const PostReloadStackBounds& stack_bounds,
    const absl::btree_set<int>& live_end, const absl::btree_set<int>& prior_used_fprs,
    const std::function<void(RtlControlFlowGraph*)>& on_alias_update) {
  std::vector<Stage2AlPrEntry> entries;
  const absl::btree_set<size_t> empty_set;
  for (size_t ai = 1; ai < al_cands.size() && ai <= 2; ++ai) {
    RtlControlFlowGraph scratch = base_cfg;
    scratch.rpo_blocks[b] = al_cands[ai];
    if (on_alias_update) on_alias_update(&scratch);
    size_t al_step3_idx = std::string::npos;
    size_t al_step3_plain_idx = std::string::npos;
    std::vector<RtlBasicBlock> al_pr = EnumerateStage2PureReaderCandidatesForBlock(
        scratch.rpo_blocks[b], b, facts_s2, mm, stack_bounds, live_end, prior_used_fprs, empty_set,
        /*orig_inv=*/nullptr, /*max_alts=*/12, /*alt0_only=*/false, &al_step3_idx,
        &al_step3_plain_idx);
    std::vector<size_t> order;
    auto push_order = [&](size_t idx) {
      if (idx < al_pr.size() && al_pr[idx].instructions != scratch.rpo_blocks[b].instructions &&
          std::find(order.begin(), order.end(), idx) == order.end()) {
        order.push_back(idx);
      }
    };
    push_order(al_step3_idx);
    push_order(al_step3_plain_idx);
    for (size_t i = 0; i < al_pr.size() && order.size() < 4; ++i) {
      push_order(i);
    }
    if (!order.empty()) {
      entries.push_back({.cands = std::move(al_pr), .order = std::move(order)});
    }
  }
  return entries;
}

std::vector<Stage2BlockCandidate> BuildUnifiedStage2CandidatesForBlock(
    const RtlControlFlowGraph& base_cfg, size_t b, const RegFacts& facts_s2, const MachineModel& mm,
    const PostReloadStackBounds& stack_bounds, const CfgReadOnlySymbolInfo& ro_syms,
    const absl::btree_set<int>& live_end, const absl::btree_set<int>& prior_used_fprs,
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
  size_t first_step3_idx = std::string::npos;
  size_t first_step3_plain_idx = std::string::npos;
  std::vector<RtlBasicBlock> pr_cands = EnumerateStage2PureReaderCandidatesForBlock(
      orig_blk, b, facts_s2, mm, stack_bounds, live_end, prior_used_fprs, empty_set, orig_inv_ptr,
      /*max_alts=*/12, /*alt0_only=*/false, &first_step3_idx, &first_step3_plain_idx);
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

  // Tier 1/2 candidate enumeration across all families (`S2CD`, `S2LC`, `S2NC`,
  // `S2SW`, `S2RR`, `S2PR`, `S2AL`, `S2RM`) plus `S2AL -> S2PR`.
  std::vector<RtlBasicBlock> cd_cands;
  std::optional<RtlBasicBlock> alt0_lc;
  std::optional<RtlBasicBlock> orig_lc;
  std::optional<RtlBasicBlock> alt0_nc;
  std::optional<RtlBasicBlock> orig_nc;
  const int open_libcalls_before_b = CountPreexistingOpenLibcallsBeforeBlock(base_cfg, b);
  if (alt0_repaired) {
    alt0_lc = BuildLibcallNotesCandidateForBlock(alt0_blk, b, mm, open_libcalls_before_b,
                                                 /*out_open_libcalls_after=*/nullptr, &facts_s2,
                                                 &live_end, orig_inv_ptr, /*verify_sched2=*/true);
  }
  orig_lc = BuildLibcallNotesCandidateForBlock(orig_blk, b, mm, open_libcalls_before_b,
                                               /*out_open_libcalls_after=*/nullptr, &facts_s2,
                                               &live_end, orig_inv_ptr, /*verify_sched2=*/true);
  const bool has_lc = alt0_lc.has_value() || orig_lc.has_value();
  if (!mm.Target64Bit()) {
    cd_cands = EnumerateStage2ConstDoubleCandidatesForBlock(orig_blk, b, facts_s2, mm, live_end,
                                                            /*max_alts=*/4);
    if (alt0_repaired) {
      alt0_nc = BuildStage2NoConflictNotesCandidateForBlock(alt0_blk, b, &facts_s2, &mm, &live_end,
                                                            orig_inv_ptr, /*verify_sched2=*/true);
    }
    orig_nc = BuildStage2NoConflictNotesCandidateForBlock(orig_blk, b, &facts_s2, &mm, &live_end,
                                                          orig_inv_ptr, /*verify_sched2=*/true);
  }
  std::vector<RtlBasicBlock> sw_cands = EnumerateStage2SubwordAndiCandidatesForBlock(
      orig_blk, b, facts_s2, mm, live_end, orig_inv_ptr, /*max_alts=*/8);
  std::vector<RtlBasicBlock> alt0_sw;
  if (alt0_repaired && sw_cands.size() > 1) {
    alt0_sw = EnumerateStage2SubwordAndiCandidatesForBlock(alt0_blk, b, facts_s2, mm, live_end,
                                                           orig_inv_ptr, /*max_alts=*/4);
  }
  std::vector<RmwRetractCandidate> rr_cands = EnumerateStage2RmwRetractCandidatesForBlock(
      orig_blk, b, facts_s2, mm, live_end, orig_inv_ptr, /*max_alts=*/8);
  std::vector<RtlBasicBlock> al_cands = EnumerateStage2MemAliasCandidatesForBlock(
      orig_blk, b, facts_s2, mm, stack_bounds, ro_syms, live_end, orig_inv_ptr, /*max_alts=*/8);
  std::vector<CombineRmwCandidate> rm_cands = EnumerateStage2CombineRmwCandidatesForBlock(
      orig_blk, b, facts_s2, mm, stack_bounds, live_end, empty_set, orig_inv_ptr, /*max_alts=*/7);
  std::vector<Stage2AlPrEntry> al_pr_entries =
      BuildStage2AlPrEntries(base_cfg, b, al_cands, facts_s2, mm, stack_bounds, live_end,
                             prior_used_fprs, on_alias_update);

  // Round-robin front: emit each family's #1 candidate first (plus `S2PR`'s
  // tightest Step-3 transfer and `S2AL -> S2PR`'s #1) so no single family's
  // secondary alternatives crowd `S2AL` or `S2AL -> S2PR` past the bounded LDS
  // cap (`kLdsAltCap = 8` in `pipeline_search.cc`), then emit #2 per family.
  constexpr size_t kTier1SwFront = 2;
  constexpr size_t kTier1RrFront = 2;
  constexpr size_t kTier2FrontPerFamily = 2;
  if (cd_cands.size() > 1) {
    push_cand(cd_cands[1], /*needs_alias=*/false, /*preserve_after=*/false);
  }
  if (alt0_lc.has_value()) {
    push_cand(std::move(*alt0_lc), /*needs_alias=*/false, /*preserve_after=*/true);
  }
  if (orig_lc.has_value()) {
    push_cand(std::move(*orig_lc), /*needs_alias=*/false, /*preserve_after=*/false);
  }
  if (alt0_nc.has_value()) {
    push_cand(std::move(*alt0_nc), /*needs_alias=*/false, /*preserve_after=*/true);
  }
  if (orig_nc.has_value()) {
    push_cand(std::move(*orig_nc), /*needs_alias=*/false, /*preserve_after=*/false);
  }
  if (al_cands.size() > 1) {
    push_cand(al_cands[1], /*needs_alias=*/true, /*preserve_after=*/false);
  }
  if (!al_pr_entries.empty()) {
    const Stage2AlPrEntry& front = al_pr_entries[0];
    push_cand(front.cands[front.order[0]], /*needs_alias=*/false, /*preserve_after=*/true);
  }
  if (pr_cands.size() > 1) {
    push_cand(pr_cands[1], /*needs_alias=*/false, /*preserve_after=*/true);
  }
  if (first_step3_idx < pr_cands.size() && first_step3_idx > 1) {
    push_cand(pr_cands[first_step3_idx], /*needs_alias=*/false, /*preserve_after=*/true);
  }
  if (alt0_sw.size() > 1) {
    push_cand(alt0_sw[1], /*needs_alias=*/false, /*preserve_after=*/true);
  }
  if (sw_cands.size() > 1) {
    push_cand(sw_cands[1], /*needs_alias=*/false, /*preserve_after=*/false);
  }
  if (rr_cands.size() > 1) {
    push_cand(rr_cands[1].blk, /*needs_alias=*/true, /*preserve_after=*/false);
  }
  if (rm_cands.size() > 1) {
    push_cand(rm_cands[1].blk, /*needs_alias=*/true, /*preserve_after=*/false,
              rm_cands[1].split_orig_idxs);
  }
  // `REG_LIBCALL`/`REG_RETVAL` notes (`optabs.c:2554-2618`) are orthogonal to
  // memory-alias, subword-narrowing, RMW, `const_double`, and `REG_NO_CONFLICT`
  // Stage 2 attributions; compose `S2LC` onto the Tier-1 front candidates when
  // this block has an unannotated optabs libcall.
  auto compose_lc_over_range = [&](size_t begin_idx, size_t end_idx) {
    if (!has_lc) return;
    for (size_t ti = begin_idx; ti < end_idx && out.size() < kMaxStage2UnifiedAltsPerBlock; ++ti) {
      const bool needs_alias = out[ti].needs_alias_update;
      const bool preserve_after = out[ti].preserve_after_alias_update;
      const absl::btree_set<size_t> split_orig = out[ti].split_rmw_orig_idxs;
      if (auto composed = BuildLibcallNotesCandidateForBlock(
              out[ti].blk, b, mm, open_libcalls_before_b, /*out_open_libcalls_after=*/nullptr,
              &facts_s2, &live_end, orig_inv_ptr, /*verify_sched2=*/true);
          composed.has_value()) {
        push_cand(std::move(*composed), needs_alias, preserve_after, split_orig);
      }
    }
  };
  const size_t tier1_end = out.size();
  compose_lc_over_range(1, std::min<size_t>(tier1_end, 6));

  // Round 2: remaining Tier 1/2 front entries per family.
  const size_t round2_begin = out.size();
  for (size_t i = 2; i < cd_cands.size(); ++i) {
    push_cand(cd_cands[i], /*needs_alias=*/false, /*preserve_after=*/false);
  }
  for (size_t i = 2; i < alt0_sw.size() && i <= kTier1SwFront; ++i) {
    push_cand(alt0_sw[i], /*needs_alias=*/false, /*preserve_after=*/true);
  }
  for (size_t i = 2; i < sw_cands.size() && i <= kTier1SwFront; ++i) {
    push_cand(sw_cands[i], /*needs_alias=*/false, /*preserve_after=*/false);
  }
  for (size_t i = 2; i < rr_cands.size() && i <= kTier1RrFront; ++i) {
    push_cand(rr_cands[i].blk, /*needs_alias=*/true, /*preserve_after=*/false);
  }
  for (size_t i = 2; i < pr_cands.size() && i <= kTier2FrontPerFamily; ++i) {
    if (i != first_step3_idx) {
      push_cand(pr_cands[i], /*needs_alias=*/false, /*preserve_after=*/true);
    }
  }
  for (size_t i = 2; i < al_cands.size() && i <= kTier2FrontPerFamily; ++i) {
    push_cand(al_cands[i], /*needs_alias=*/true, /*preserve_after=*/false);
  }
  if (!al_pr_entries.empty() && al_pr_entries[0].order.size() > 1) {
    const Stage2AlPrEntry& front = al_pr_entries[0];
    push_cand(front.cands[front.order[1]], /*needs_alias=*/false, /*preserve_after=*/true);
  }
  for (size_t i = 2; i < rm_cands.size() && i <= kTier2FrontPerFamily; ++i) {
    push_cand(rm_cands[i].blk, /*needs_alias=*/true, /*preserve_after=*/false,
              rm_cands[i].split_orig_idxs);
  }
  compose_lc_over_range(round2_begin, std::min<size_t>(out.size(), round2_begin + 3));
  // Interleave top `S2PR -> S2SW` (`pi <= 2, max_alts = 2`), `S2PR -> S2RM`
  // (`pi = 1, j <= 2`), and `S2PR + S2RR` (`pi = 1, ri <= 2`) cross-family
  // pairs right after the Tier 2 per-family front so high-pressure blocks
  // needing pure-reader transfer together with subword narrowing or RMW
  // attribution are not buried behind long single-family tails.
  if (sw_cands.size() > 1) {
    for (size_t ri = 1;
         ri < rm_cands.size() && ri <= 3 && out.size() < kMaxStage2UnifiedAltsPerBlock; ++ri) {
      std::vector<RtlBasicBlock> rm_sw = EnumerateStage2SubwordAndiCandidatesForBlock(
          rm_cands[ri].blk, b, facts_s2, mm, live_end, orig_inv_ptr, /*max_alts=*/4);
      for (size_t si = 1; si < rm_sw.size() && out.size() < kMaxStage2UnifiedAltsPerBlock; ++si) {
        push_cand(std::move(rm_sw[si]), /*needs_alias=*/true, /*preserve_after=*/false,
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
  if (first_step3_plain_idx < pr_cands.size() && first_step3_plain_idx > 1 &&
      first_step3_plain_idx != first_step3_idx) {
    push_cand(pr_cands[first_step3_plain_idx], /*needs_alias=*/false, /*preserve_after=*/true);
  }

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
  // `S2AL -> S2PR`, tail `S2PR + S2RR`, `S2RM + S2RR`, tail `S2PR -> S2RM (+ S2RR)`,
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
  for (size_t ei = 0; ei < al_pr_entries.size() && out.size() < kMaxStage2UnifiedAltsPerBlock;
       ++ei) {
    Stage2AlPrEntry& entry = al_pr_entries[ei];
    for (size_t i : entry.order) {
      if (out.size() >= kMaxStage2UnifiedAltsPerBlock) break;
      const RtlBasicBlock al_pr_blk = entry.cands[i];
      push_cand(al_pr_blk, /*needs_alias=*/false, /*preserve_after=*/true);
      if (sw_cands.size() > 1 && out.size() < kMaxStage2UnifiedAltsPerBlock) {
        std::vector<RtlBasicBlock> al_pr_sw = EnumerateStage2SubwordAndiCandidatesForBlock(
            al_pr_blk, b, facts_s2, mm, live_end, orig_inv_ptr, /*max_alts=*/2);
        if (al_pr_sw.size() > 1) {
          push_cand(std::move(al_pr_sw[1]), /*needs_alias=*/false, /*preserve_after=*/true);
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
  // Pair top `S2RM` split candidates with disjoint non-chain singleton `S2RR`
  // retractions (e.g., an independent pinned hard-reg RMW alongside a
  // `combine_regs` split in the same block), verified by `kSched2`.
  if (rm_cands.size() > 1 && !singleton_rr.empty() && out.size() < kMaxStage2UnifiedAltsPerBlock) {
    for (const RmwRetractCandidate* rr : singleton_rr) {
      if (!rr->is_non_chain_singleton) continue;
      const size_t oi = *rr->retracted_orig_idxs.begin();
      for (size_t ri = 1;
           ri < rm_cands.size() && ri <= 2 && out.size() < kMaxStage2UnifiedAltsPerBlock; ++ri) {
        if (rm_cands[ri].split_orig_idxs.contains(oi) ||
            oi >= rm_cands[ri].blk.instructions.size() || oi >= orig_blk.instructions.size() ||
            oi >= rr->blk.instructions.size() ||
            rm_cands[ri].blk.instructions[oi] != orig_blk.instructions[oi] ||
            rr->blk.instructions[oi] == orig_blk.instructions[oi]) {
          continue;
        }
        RtlBasicBlock combined = rm_cands[ri].blk;
        combined.instructions[oi] = rr->blk.instructions[oi];
        SyncBlockPreservingCallFusage(&combined);
        if (seen.contains(combined.instructions)) continue;
        const ParsedSchedRegion comb_reg = ParseBlockForSchedModel(combined, b, Phase::kSched2);
        if (!comb_reg.valid || comb_reg.has_mid_block_loop_barrier ||
            comb_reg.sched_block.size() <= 1 ||
            !IsSched2AchievableFast(comb_reg.sched_block, orig_inv_ptr, b, facts_s2, mm,
                                    live_end)) {
          continue;
        }
        push_cand(std::move(combined), /*needs_alias=*/true, /*preserve_after=*/false,
                  rm_cands[ri].split_orig_idxs);
      }
    }
  }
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
        scratch.rpo_blocks[b], b, facts_s2, mm, stack_bounds, live_end, prior_used_fprs,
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
        cd_cands[1], b, facts_s2, mm, stack_bounds, live_end, prior_used_fprs, empty_set,
        cd_inv_ptr, /*max_alts=*/4, /*alt0_only=*/false);
    for (size_t i = 0; i < cd_pr.size(); ++i) {
      if (cd_pr[i].instructions != cd_cands[1].instructions) {
        push_cand(std::move(cd_pr[i]), /*needs_alias=*/false, /*preserve_after=*/true);
      }
    }
  }
  return out;
}

struct VolatileFieldCand {
  int base = -1;
  int64_t off = 0;
  int priority = 0;
};

// Mirrors `reorg.c:320, 625, 712-718, 2901-2955` + `sched.c:807-882`:
// identifies individual `(base, offset)` struct-field `MEM_VOLATILE_P`
// candidates when an eligible, non-conflicting `MEM` access immediately
// preceding a filled non-annulled `SEQUENCE` was skipped by `reorg` (which can
// only happen if that field is volatile), along with its disjoint-offset
// same-base partners in shared blocks (excluding offsets observed inside
// non-annulled delay slots).
std::vector<VolatileFieldCand> CollectStage0VolatileFieldCandidates(
    const RtlControlFlowGraph& cfg, const CompilationProfile& profile, const MachineModel& mm,
    const absl::btree_set<int>& unmodified_struct_bases,
    const absl::btree_set<std::pair<int, int64_t>>& delay_slot_mem_base_offsets,
    const std::vector<absl::btree_map<int, absl::btree_set<int64_t>>>& blk_base_offsets) {
  absl::btree_set<std::pair<int, int64_t>> reorg_skipped_fields;
  for (const RtlBasicBlock& blk : cfg.rpo_blocks) {
    for (size_t seq_idx = 0; seq_idx < blk.instructions.size(); ++seq_idx) {
      auto sp = ParsePatternAndNotes(blk.instructions[seq_idx]);
      if (!sp.ok() || sp->pattern.op != RtlOp::kSequence || sp->pattern.children.size() != 2 ||
          sp->pattern.children[0].flags.unchanging || sp->pattern.children[1].flags.in_struct) {
        continue;
      }
      const RtlExpr& head_sub = sp->pattern.children[0];
      if (head_sub.op != RtlOp::kJumpInsn && head_sub.op != RtlOp::kCallInsn) continue;
      auto head_pn = RtlPatternAndNotes::FromSequenceSubInsn(head_sub);
      if (!head_pn.ok()) continue;
      bool is_return = false;
      head_pn->pattern.Visit([&](const RtlExpr& n) { is_return |= (n.op == RtlOp::kReturn); });
      if (is_return) continue;
      const bool is_uncond_jump = head_pn->pattern.IsSet() &&
                                  head_pn->pattern.SetDest().op == RtlOp::kPc &&
                                  head_pn->pattern.SetSrc().op == RtlOp::kLabelRef;
      const MipsDelaySlotKind kind = (head_sub.op == RtlOp::kCallInsn) ? MipsDelaySlotKind::kCall
                                     : is_uncond_jump                  ? MipsDelaySlotKind::kJump
                                                                       : MipsDelaySlotKind::kBranch;
      const MipsDelaySlotOptions opts = MakeMipsDelaySlotOptions(
          profile, kind, MipsDelaySlotAnnulMode::kNormal, mm.Target64Bit(), mm.TargetFloat64());
      std::vector<RtlExpr> intervening;
      for (size_t rev = seq_idx; rev > 0; --rev) {
        auto kp = ParsePatternAndNotes(blk.instructions[rev - 1]);
        if (!kp.ok()) break;
        const RtlExpr& k_pat = kp->pattern;
        if (k_pat.op == RtlOp::kNote || k_pat.op == RtlOp::kUse || k_pat.op == RtlOp::kClobber) {
          continue;
        }
        if (IsReorgStopSearchPattern(k_pat)) break;
        bool has_call = false;
        k_pat.Visit([&](const RtlExpr& n) {
          if (n.op == RtlOp::kCall || n.op == RtlOp::kCallInsn) has_call = true;
        });
        if (has_call) break;
        bool conflicts = PatternsConflictWithDelayBearer(k_pat, head_pn->pattern);
        if (!conflicts) {
          for (const RtlExpr& later : intervening) {
            if (PatternsConflictForReorg(k_pat, later)) {
              conflicts = true;
              break;
            }
          }
        }
        if (!conflicts && IsEligibleForMipsDelaySlot(k_pat, opts)) {
          bool k_has_mem = false;
          ForEachMemInExpr(k_pat, [&](const RtlExpr& m) {
            k_has_mem = true;
            if (m.flags.volatil || m.children.empty()) return;
            int base = -1;
            int64_t off = 0;
            if (ExtractBasePlusConst(m.children[0], &base, &off) &&
                unmodified_struct_bases.contains(base) &&
                !delay_slot_mem_base_offsets.contains({base, off})) {
              reorg_skipped_fields.insert({base, off});
            }
          });
          // Per `reorg.c:2901-2955`, a non-`MEM` delay-slot-eligible insn with
          // no conflicts can never be skipped for volatility, so `slot_pn`
          // must have originated after it (stop scanning earlier insns).
          if (!k_has_mem) break;
        }
        intervening.push_back(k_pat);
      }
    }
  }
  if (reorg_skipped_fields.empty()) return {};

  absl::btree_map<std::pair<int, int64_t>, int> field_prio;
  for (const auto& field : reorg_skipped_fields) {
    field_prio[field] = 2;
  }
  for (size_t b = 0; b < blk_base_offsets.size(); ++b) {
    for (const auto& [base, offs] : blk_base_offsets[b]) {
      bool has_skipped_in_blk = false;
      for (int64_t off : offs) {
        if (reorg_skipped_fields.contains({base, off})) {
          has_skipped_in_blk = true;
          break;
        }
      }
      if (!has_skipped_in_blk) continue;
      for (int64_t off : offs) {
        if (delay_slot_mem_base_offsets.contains({base, off}) || field_prio.contains({base, off})) {
          continue;
        }
        field_prio[{base, off}] = 1;
      }
    }
  }

  std::vector<VolatileFieldCand> out;
  out.reserve(field_prio.size());
  for (const auto& [field, prio] : field_prio) {
    out.push_back({field.first, field.second, prio});
  }
  std::sort(out.begin(), out.end(), [](const VolatileFieldCand& a, const VolatileFieldCand& b) {
    if (a.priority != b.priority) return a.priority < b.priority;
    if (a.base != b.base) return a.base < b.base;
    return a.off < b.off;
  });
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

  const absl::btree_set<std::pair<int, int64_t>> delay_slot_mem_base_offsets =
      stage0_internal::CollectNonAnnulledDelaySlotMemBaseOffsets(
          *cfg, flags.GasOptimizesAndReordersInsns());
  absl::btree_set<int> delay_slot_mem_bases;
  for (const auto& [base, off] : delay_slot_mem_base_offsets) {
    delay_slot_mem_bases.insert(base);
  }
  absl::btree_set<int> unmodified_struct_bases;
  absl::btree_set<int> unmodified_bases;
  for (int r = 2; r <= 30; ++r) {
    if (!is_ptr(r) || frame_regs.contains(r)) continue;
    const auto it = writes.find(r);
    if (it == writes.end() || (it->second == 1 && b0_copies.contains(r))) {
      unmodified_struct_bases.insert(r);
      if (!delay_slot_mem_bases.contains(r)) {
        unmodified_bases.insert(r);
      }
    }
  }
  if (unmodified_struct_bases.empty()) return;

  struct BaseAccess {
    int64_t off = 0;
    int64_t sz = 0;
    bool is_write = false;
  };
  absl::btree_map<int, absl::btree_set<size_t>> deref_blocks;
  absl::btree_map<std::pair<int, int64_t>, absl::btree_set<size_t>> field_deref_blocks;
  std::vector<absl::btree_map<int, absl::btree_set<int64_t>>> blk_base_offsets(
      cfg->rpo_blocks.size());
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
        if (has_base && !mem.flags.volatil && unmodified_struct_bases.contains(base)) {
          field_deref_blocks[{base, off}].insert(b);
          blk_base_offsets[b][base].insert(off);
          if (unmodified_bases.contains(base)) {
            deref_blocks[base].insert(b);
            const int64_t sz = ModeByteSize(mem.mode);
            if (sz > 0) blk_base_accs[base].push_back({off, sz, is_write});
          }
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
        if (ExtractBasePlusConst(m.children[0], &base, &off) &&
            unmodified_struct_bases.contains(base)) {
          for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
            if (cfg->rpo_blocks[b].successors.empty()) {
              field_deref_blocks[{base, off}].insert(b);
              if (unmodified_bases.contains(base)) deref_blocks[base].insert(b);
            }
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
  constexpr uint64_t kStage0VolatileFieldChoicePrefix = uint64_t{0x53305650u} << 32;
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

  const std::vector<VolatileFieldCand> field_cands = CollectStage0VolatileFieldCandidates(
      *cfg, profile, mm, unmodified_struct_bases, delay_slot_mem_base_offsets, blk_base_offsets);
  absl::btree_set<std::pair<int, int64_t>> chosen_volatile_fields;
  for (const VolatileFieldCand& cand : field_cands) {
    const auto blk_it = field_deref_blocks.find({cand.base, cand.off});
    if (blk_it == field_deref_blocks.end() || blk_it->second.empty()) continue;
    const uint64_t cid = kStage0VolatileFieldChoicePrefix |
                         (static_cast<uint64_t>(cand.priority) << 28) |
                         (static_cast<uint64_t>(cand.base) << 20) |
                         (static_cast<uint64_t>(static_cast<uint32_t>(cand.off)) & 0xFFFFFu);
    if (out_choices != nullptr) {
      ChoicePoint cp;
      cp.stage = PipelineStage::kStage0FinalAndGas;
      cp.choice_id = cid;
      cp.scope.block_indices = blk_it->second;
      cp.num_alternatives = 2;
      cp.debug_label = absl::StrCat("s0_vol_field_r", cand.base, "_o", cand.off);
      out_choices->push_back(std::move(cp));
    }
    if (LookupStage2ChoiceAlt(assignments, cid) == 1) {
      chosen_volatile_fields.insert({cand.base, cand.off});
    }
  }

  if (!chosen_volatile_bases.empty() || !chosen_volatile_fields.empty()) {
    PropagateVolatileMemTargetsAcrossCfg(cfg, chosen_volatile_bases, chosen_volatile_fields);
  }
}

// Mirrors `jump.c:434-465` (`noop_moves`) + `sched.c` backward scheduling:
// `sched2` routinely schedules prologue `sw $s_i` ahead of `sw $ra` whenever
// `(set $s_i $a_i)` precedes `B0`'s first `CALL_INSN`, whether or not the
// callee actually consumed `$a_i` via a deleted noop `(set $a_i $s_i)`. Exposes
// the ambiguous trailing prefix length (`K .. 0`) of those speculative O32
// register args as a single Stage-0 `ChoicePoint` keyed by their `hard_regs`
// scope (`alt = 0` keeps all `K`, `alt = 1..K` strips the top `alt` trailing
// args from `call_fusage` and restores `REG_DEAD` onto their `B0` copy insns).
void ApplyStage0SpeculativeCallArgsChoice(RtlControlFlowGraph* cfg,
                                          const ParsedCompilerFlags& flags, const MachineModel& mm,
                                          const StageAssignments& assignments,
                                          std::vector<ChoicePoint>* out_choices) {
  if (!flags.RunsSched2() || cfg->rpo_blocks.empty()) return;
  RtlBasicBlock& b0 = cfg->rpo_blocks[0];
  if (b0.instructions.empty()) return;
  if (b0.rtl_insns.size() != b0.instructions.size()) {
    b0.SyncRtlInsnsFromInstructions();
  }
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
  struct PreElem {
    size_t insn_idx = 0;
    bool is_call_slot = false;
    RtlPatternAndNotes pn;
    absl::btree_set<int> reads;
    absl::btree_set<int> defs;
  };
  auto make_pre_elem = [&](size_t idx, bool is_slot, RtlPatternAndNotes pn) {
    Insn tmp;
    tmp.pn = pn;
    const InsnRegReadDefDeaths info = CollectInsnRegReadDefDeaths(tmp, mm);
    return PreElem{.insn_idx = idx,
                   .is_call_slot = is_slot,
                   .pn = std::move(pn),
                   .reads = info.reads,
                   .defs = info.defs};
  };
  std::vector<PreElem> pre_elems;
  std::optional<size_t> first_call_i;
  bool first_call_is_seq = false;
  RtlPatternAndNotes first_call_head_pn;
  RtlExpr seq_head_wrap;
  RtlExpr seq_slot_wrap;
  for (size_t i = 0; i < b0.instructions.size(); ++i) {
    auto pn = ParsePatternAndNotes(b0.instructions[i]);
    if (!pn.ok()) return;
    if (pn->pattern.op == RtlOp::kSequence) {
      if (pn->pattern.children.size() == 2 && pn->pattern.children[0].op == RtlOp::kCallInsn) {
        auto hpn = RtlPatternAndNotes::FromSequenceSubInsn(pn->pattern.children[0]);
        auto spn = RtlPatternAndNotes::FromSequenceSubInsn(pn->pattern.children[1]);
        if (!hpn.ok() || !spn.ok()) return;
        pre_elems.push_back(make_pre_elem(i, /*is_slot=*/true, std::move(*spn)));
        first_call_i = i;
        first_call_is_seq = true;
        first_call_head_pn = std::move(*hpn);
        seq_head_wrap = pn->pattern.children[0];
        seq_slot_wrap = pn->pattern.children[1];
      }
      break;
    }
    if (is_ctrl(pn->pattern)) break;
    if (has_call_node(pn->pattern)) {
      first_call_i = i;
      first_call_head_pn = std::move(*pn);
      break;
    }
    pre_elems.push_back(make_pre_elem(i, /*is_slot=*/false, std::move(*pn)));
  }
  if (!first_call_i.has_value() || !b0.rtl_insns[*first_call_i].has_explicit_call_fusage ||
      b0.rtl_insns[*first_call_i].call_fusage.empty()) {
    return;
  }
  // Under MIPS O32 ABI (`mips.c` `function_arg`), outgoing stack arguments
  // (`call_arg_bytes > 16`) only occur once all 16 bytes of register arg slots
  // are occupied; trailing `$a0-$a3` in `call_fusage` are not speculative.
  int64_t call_arg_bytes = 0;
  first_call_head_pn.pattern.Visit([&](const RtlExpr& n) {
    if (n.op == RtlOp::kCall && n.children.size() >= 2 && n.children[1].op == RtlOp::kConstInt) {
      call_arg_bytes = std::max(call_arg_bytes, n.children[1].int_val);
    }
  });
  if (call_arg_bytes > 16) {
    return;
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
  if (fusage_gprs.empty()) return;

  int ra_save_pos = -1;
  absl::btree_map<int, size_t> callee_save_pos;
  absl::btree_set<int> explicit_arg_writes;
  bool arg6_written_as_8byte = false;
  for (size_t idx = 0; idx < pre_elems.size(); ++idx) {
    const RtlExpr& pat = pre_elems[idx].pn.pattern;
    int64_t sp_off = 0;
    if (pat.IsSet() && pat.SetDest().op == RtlOp::kMem && !pat.SetDest().children.empty() &&
        TryExtractPlainStackSlotOffset(pat.SetDest().children[0], &sp_off) &&
        pat.SetSrc().IsHardReg()) {
      const int sr = pat.SetSrc().RegNo();
      if (sr == 31 && ra_save_pos < 0) {
        ra_save_pos = static_cast<int>(idx);
      } else if (is_callee_saved(sr)) {
        const int span = std::max(1, mm.HardRegNRegs(sr, pat.SetSrc().mode));
        for (int off = 0; off < span; ++off) {
          if (is_callee_saved(sr + off)) callee_save_pos.try_emplace(sr + off, idx);
        }
      }
    }
    for (int r = 4; r <= 7; ++r) {
      if (pre_elems[idx].defs.contains(r)) explicit_arg_writes.insert(r);
    }
    if (!mm.Target64Bit() && (pre_elems[idx].defs.contains(6) || pre_elems[idx].defs.contains(7))) {
      arg6_written_as_8byte =
          pat.IsSet() && pat.SetDest().IsHardReg() && pat.SetDest().RegNo() == 6 &&
          (pat.SetDest().mode == RtlMachineMode::kDf || pat.SetDest().mode == RtlMachineMode::kDi);
    }
  }
  if (ra_save_pos < 0) return;

  struct SpecCand {
    size_t elem_idx = 0;
    int arg_reg = -1;
    int arg_span = 1;
    RtlMachineMode src_mode = RtlMachineMode::kSi;
  };
  std::vector<SpecCand> spec_cands;
  for (size_t idx = 0; idx < pre_elems.size(); ++idx) {
    const RtlExpr& pat = pre_elems[idx].pn.pattern;
    if (!pat.IsSet() || !pat.SetDest().IsHardReg() || !pat.SetSrc().IsHardReg()) continue;
    const RtlMachineMode mode = pat.SetDest().mode;
    if (mode != pat.SetSrc().mode || (mode != RtlMachineMode::kSi && mode != RtlMachineMode::kSf &&
                                      mode != RtlMachineMode::kDi && mode != RtlMachineMode::kDf)) {
      continue;
    }
    const int sr = pat.SetDest().RegNo();
    const int ar = pat.SetSrc().RegNo();
    const int sspan = std::max(1, mm.HardRegNRegs(sr, mode));
    const int aspan = std::max(1, mm.HardRegNRegs(ar, mode));
    if (!is_callee_saved(sr) || (sspan == 2 && !is_callee_saved(sr + 1)) || ar < 4 ||
        ar + aspan - 1 > 7) {
      continue;
    }
    bool all_in_fusage = true;
    bool arg_clean = true;
    for (int off = 0; off < aspan; ++off) {
      const int r = ar + off;
      if (!fusage_gprs.contains(r) || explicit_arg_writes.contains(r)) all_in_fusage = false;
      for (size_t k = 0; k < pre_elems.size(); ++k) {
        if (k == idx) continue;
        if (pre_elems[k].defs.contains(r) || pre_elems[k].reads.contains(r)) arg_clean = false;
      }
    }
    if (!all_in_fusage || !arg_clean) continue;
    bool higher_written = false;
    for (int r = ar + aspan; r <= 7; ++r) {
      if (ar == 5 && aspan == 1 && arg6_written_as_8byte) break;
      if (explicit_arg_writes.contains(r)) higher_written = true;
    }
    if (higher_written) continue;
    bool sr_untouched_after = true;
    bool hoisted = false;
    for (int off = 0; off < sspan; ++off) {
      const int r = sr + off;
      if (auto it = callee_save_pos.find(r); it != callee_save_pos.end() &&
                                             it->second < static_cast<size_t>(ra_save_pos) &&
                                             it->second < idx) {
        hoisted = true;
      }
      for (size_t k = idx + 1; k < pre_elems.size(); ++k) {
        if (pre_elems[k].defs.contains(r) || pre_elems[k].reads.contains(r)) {
          sr_untouched_after = false;
        }
      }
    }
    if (!sr_untouched_after || !hoisted) continue;
    spec_cands.push_back(
        SpecCand{.elem_idx = idx, .arg_reg = ar, .arg_span = aspan, .src_mode = mode});
  }
  if (spec_cands.empty()) return;
  std::sort(spec_cands.begin(), spec_cands.end(),
            [](const SpecCand& a, const SpecCand& b) { return a.arg_reg < b.arg_reg; });

  constexpr uint64_t kStage0SpeculativeCallArgsChoicePrefix = uint64_t{0x53306200u} << 32;
  const uint64_t cid = kStage0SpeculativeCallArgsChoicePrefix;
  if (out_choices != nullptr) {
    ChoiceScope scope;
    scope.block_indices.insert(0);
    for (const SpecCand& c : spec_cands) {
      for (int off = 0; off < c.arg_span; ++off) scope.hard_regs.insert(c.arg_reg + off);
    }
    out_choices->push_back(ChoicePoint{
        .stage = PipelineStage::kStage0FinalAndGas,
        .choice_id = cid,
        .scope = std::move(scope),
        .num_alternatives = spec_cands.size() + 1,
        .debug_label = "s0_spec_call_args_b0",
    });
  }
  const size_t alt = LookupStage2ChoiceAlt(assignments, cid);
  if (alt == 0 || alt > spec_cands.size()) return;

  const size_t keep_count = spec_cands.size() - alt;
  absl::btree_set<int> strip_gprs;
  std::vector<SpecCand> stripped_cands(spec_cands.begin() + static_cast<ptrdiff_t>(keep_count),
                                       spec_cands.end());
  for (const SpecCand& c : stripped_cands) {
    for (int off = 0; off < c.arg_span; ++off) strip_gprs.insert(c.arg_reg + off);
  }
  auto overlaps_strip = [&](const RtlExpr& reg_expr) -> bool {
    if (!reg_expr.IsHardReg()) return false;
    const int r = reg_expr.RegNo();
    const int span = std::max(1, mm.HardRegNRegs(r, reg_expr.mode));
    for (int off = 0; off < span; ++off) {
      if (strip_gprs.contains(r + off)) return true;
    }
    return false;
  };
  auto& fusage = b0.rtl_insns[*first_call_i].call_fusage;
  fusage.erase(std::remove_if(fusage.begin(), fusage.end(),
                              [&](const RtlExpr& fu) {
                                return fu.op == RtlOp::kUse && !fu.children.empty() &&
                                       overlaps_strip(fu.children[0]);
                              }),
               fusage.end());
  auto strip_call_dead_notes = [&](RtlPatternAndNotes* call_pn) -> bool {
    const size_t before = call_pn->reg_notes.size();
    call_pn->reg_notes.erase(std::remove_if(call_pn->reg_notes.begin(), call_pn->reg_notes.end(),
                                            [&](const RtlRegNote& n) {
                                              return n.kind == RtlMachineMode::kRegDead &&
                                                     overlaps_strip(n.datum);
                                            }),
                             call_pn->reg_notes.end());
    return call_pn->reg_notes.size() < before;
  };
  bool call_seq_dirty = false;
  if (strip_call_dead_notes(&first_call_head_pn)) {
    if (first_call_is_seq) {
      call_seq_dirty = true;
    } else {
      first_call_head_pn.has_explicit_call_fusage = false;
      first_call_head_pn.call_fusage.clear();
      b0.instructions[*first_call_i] = first_call_head_pn.ToGccPrintRtlString();
      b0.rtl_insns[*first_call_i].canonical_pattern = b0.instructions[*first_call_i];
    }
  }
  // Mirrors `jump.c:452-463` (`remove_death` in `jump_optimize` with
  // `noop_moves = 1`): if a subsequent reg-to-reg move `(set dst_r src_r)` in
  // the same label-free run overwrites `c.arg_reg` (without an intervening
  // `REG_DEAD` for `c.arg_reg` on a post-call insn), `jump2` already consumed
  // `REG_DEAD(c.arg_reg)` from `elem` — do NOT re-attach it at Stage 0 or
  // Stage 2's `RestoreNoopMovesConsumedDeaths` will infer a spurious
  // `CODE_LABEL` barrier before that move.
  auto consumed_by_later_run_move = [&](int arg_reg, int arg_span) -> bool {
    const size_t nb = cfg->rpo_blocks.size();
    for (size_t b = 0; b < nb; ++b) {
      if (b > 0 &&
          (cfg->rpo_blocks[b].has_label || !cfg->rpo_blocks[b - 1].addr_vec_targets.empty())) {
        break;
      }
      const auto& insns = cfg->rpo_blocks[b].instructions;
      const size_t start_i = (b == 0) ? (*first_call_i + 1) : 0;
      for (size_t i = start_i; i < insns.size(); ++i) {
        auto pn = ParsePatternAndNotes(insns[i]);
        if (!pn.ok()) continue;
        auto check_one = [&](const RtlPatternAndNotes& item) -> int {
          for (int off = 0; off < arg_span; ++off) {
            if (HasRegDeadNoteCovering(item.reg_notes, arg_reg + off, mm)) return -1;
          }
          const RtlExpr& p = item.pattern;
          if (p.IsSet() && p.children.size() == 2 && p.SetDest().IsHardReg() &&
              p.SetSrc().IsHardReg() && p.SetDest().RegNo() != p.SetSrc().RegNo()) {
            const int dr = p.SetDest().RegNo();
            const int dspan = std::max(1, mm.HardRegNRegs(dr, p.SetDest().mode));
            if (dr < arg_reg + arg_span && arg_reg < dr + dspan) return 1;
          }
          return 0;
        };
        if (pn->pattern.op == RtlOp::kSequence && pn->pattern.children.size() == 2) {
          for (size_t ci = 0; ci < 2; ++ci) {
            if (auto sub = RtlPatternAndNotes::FromSequenceSubInsn(pn->pattern.children[ci]);
                sub.ok()) {
              const int r = check_one(*sub);
              if (r != 0) return r > 0;
            }
          }
        } else {
          const int r = check_one(*pn);
          if (r != 0) return r > 0;
        }
      }
    }
    return false;
  };
  for (const SpecCand& c : stripped_cands) {
    PreElem& elem = pre_elems[c.elem_idx];
    if (!HasRegDeadNoteCovering(elem.pn.reg_notes, c.arg_reg, mm) &&
        !consumed_by_later_run_move(c.arg_reg, c.arg_span)) {
      RtlRegNote dead;
      dead.kind = RtlMachineMode::kRegDead;
      dead.datum = RtlExpr::MakeReg(c.src_mode, c.arg_reg);
      elem.pn.reg_notes.insert(elem.pn.reg_notes.begin(), std::move(dead));
      if (elem.is_call_slot) {
        call_seq_dirty = true;
      } else {
        b0.instructions[elem.insn_idx] = elem.pn.ToGccPrintRtlString();
        b0.rtl_insns[elem.insn_idx].canonical_pattern = b0.instructions[elem.insn_idx];
      }
    }
  }
  if (first_call_is_seq && call_seq_dirty) {
    RtlPatternAndNotes h_fmt = first_call_head_pn;
    h_fmt.reg_notes.clear();
    h_fmt.has_explicit_call_fusage = false;
    h_fmt.call_fusage.clear();
    const PreElem& slot_elem = pre_elems.back();
    b0.instructions[*first_call_i] =
        RtlExpr::MakeSequence(
            {
                RtlExpr::MakeInsnWrapper(seq_head_wrap.op, seq_head_wrap.flags, h_fmt),
                RtlExpr::MakeInsnWrapper(seq_slot_wrap.op, seq_slot_wrap.flags, slot_elem.pn),
            })
            .ToGccPrintRtlString();
    b0.rtl_insns[*first_call_i].canonical_pattern = b0.instructions[*first_call_i];
  }
}

// Mirrors `combine.c:1898-1987, 10836-10846`: detects a 2-insn `SIGN_EXTEND`
// `PARALLEL` (`added_sets_1 == 1`) result `(set (reg:SI r_ext) (sign_extend:SI
// (mem:QI/HI ...)))` followed by `(set (reg:QI/HI r_sub) (subreg:QI/HI (reg:SI
// r_ext) 0))` (`r_sub != r_ext`) whose eliminated `SImode` shift temporary
// leaves a block-head `(use (mem:SI slot))` spill anchor in `b > 0`.
bool BlockHasSignExtendSubwordCopyCombineCandidate(
    const std::vector<std::pair<size_t, RtlPatternAndNotes>>& flat) {
  for (size_t i = 0; i + 1 < flat.size(); ++i) {
    const RtlExpr& p = flat[i].second.pattern;
    if (!p.IsSet() || p.children.size() != 2 || !p.SetDest().IsHardReg() ||
        p.SetDest().mode != RtlMachineMode::kSi || p.SetSrc().op != RtlOp::kSignExtend ||
        p.SetSrc().mode != RtlMachineMode::kSi || p.SetSrc().children.size() != 1 ||
        !p.SetSrc().children[0].IsMem() || p.SetSrc().children[0].flags.volatil) {
      continue;
    }
    const RtlMachineMode sub_mode = p.SetSrc().children[0].mode;
    if (sub_mode != RtlMachineMode::kQi && sub_mode != RtlMachineMode::kHi) {
      continue;
    }
    const int r_ext = p.SetDest().RegNo();
    for (size_t j = i + 1; j < flat.size(); ++j) {
      const RtlExpr& q = flat[j].second.pattern;
      bool is_call = false;
      q.Visit([&](const RtlExpr& n) { is_call |= (n.op == RtlOp::kCall); });
      if (is_call) break;
      if (q.IsSet() && q.children.size() == 2 && q.SetDest().IsHardReg() &&
          q.SetDest().mode == sub_mode && q.SetDest().RegNo() != r_ext &&
          q.SetSrc().op == RtlOp::kSubreg && q.SetSrc().mode == sub_mode &&
          q.SetSrc().int_val == 0 && q.SetSrc().children.size() == 1 &&
          q.SetSrc().children[0].IsHardReg() &&
          q.SetSrc().children[0].mode == RtlMachineMode::kSi &&
          q.SetSrc().children[0].RegNo() == r_ext) {
        return true;
      }
      if (q.IsSet() && q.SetDest().IsHardReg() && q.SetDest().RegNo() == r_ext) {
        break;
      }
    }
  }
  return false;
}

// Mirrors `combine.c:1994-2022, 2306, 10836-10846` + `reload1.c:654, 2331, 2352`
// + `final.c:1602-1607` (`case USE: case CLOBBER: break;`): reconstruct
// `final`-erased `b > 0` `(use (mem:M slot)) (REG_DEAD (mem:M slot))` anchors
// backed by unaccessed 8-byte spill slots.
void ApplyStage0CombineUseAnchorChoices(RtlControlFlowGraph* cfg, const CompilationProfile& profile,
                                        const ParsedCompilerFlags& flags, const MachineModel& mm,
                                        const StageAssignments& assignments,
                                        std::vector<ChoicePoint>* out_choices) {
  if (cfg == nullptr || flags.opt_level <= 0 || cfg->rpo_blocks.size() < 2 ||
      cfg->sideband.frame_size_bytes < 8) {
    return;
  }
  const int base_reg = cfg->sideband.frame_pointer_needed ? 30 : 29;
  const int64_t start_off = cfg->sideband.outgoing_args_size;
  const int64_t var_size = (cfg->sideband.frame_size_bytes + 7) & ~int64_t{7};
  const int num_slots = static_cast<int>(var_size / 8);
  if (num_slots <= 0) return;

  auto mode_bytes = [](RtlMachineMode m) -> int64_t {
    if (m == RtlMachineMode::kQi) return 1;
    if (m == RtlMachineMode::kHi) return 2;
    return (m == RtlMachineMode::kDi || m == RtlMachineMode::kDf) ? 8 : 4;
  };
  auto unpack_blk = [](const RtlBasicBlock& blk, bool drop_annulled_slot, size_t* seq_orig_idx) {
    std::vector<std::pair<size_t, RtlPatternAndNotes>> out;
    if (seq_orig_idx != nullptr) *seq_orig_idx = blk.instructions.size();
    for (size_t j = 0; j < blk.instructions.size(); ++j) {
      if (ParseRtlLoopNoteKind(blk.instructions[j]).has_value()) continue;
      auto pn = ParsePatternAndNotes(blk.instructions[j]);
      if (!pn.ok()) continue;
      if (pn->pattern.op == RtlOp::kSequence && pn->pattern.children.size() == 2) {
        if (seq_orig_idx != nullptr) *seq_orig_idx = j;
        auto h = RtlPatternAndNotes::FromSequenceSubInsn(pn->pattern.children[0]);
        auto s = RtlPatternAndNotes::FromSequenceSubInsn(pn->pattern.children[1]);
        if (!h.ok() || !s.ok()) continue;
        const bool annulled = drop_annulled_slot && pn->pattern.children[1].flags.in_struct;
        if (!annulled && h->pattern.IsSet() && h->pattern.SetDest().op == RtlOp::kPc) {
          out.emplace_back(j, std::move(*s));
          out.emplace_back(j, std::move(*h));
        } else {
          out.emplace_back(j, std::move(*h));
          if (!annulled) out.emplace_back(j, std::move(*s));
        }
      } else {
        out.emplace_back(j, std::move(*pn));
      }
    }
    return out;
  };

  std::vector<bool> accessed(num_slots, false);
  bool b0_has_cand = false;
  struct CombineUseAnchorCand {
    size_t block = 0;
    RtlMachineMode mode = RtlMachineMode::kSi;
    bool is_sext_subword_copy = false;
  };
  std::vector<CombineUseAnchorCand> nonzero_cands;
  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    const auto flat = unpack_blk(cfg->rpo_blocks[b], /*drop_annulled_slot=*/false, nullptr);
    absl::btree_map<int, int64_t> reg_const, reg_base_off;
    auto mark_mems = [&](const RtlExpr& root) {
      root.Visit([&](const RtlExpr& n) {
        if (n.op != RtlOp::kMem || n.children.size() != 1) return;
        const RtlExpr& a = n.children[0];
        std::optional<int64_t> off;
        const bool is_plus = a.op == RtlOp::kPlus && a.children.size() == 2 &&
                             a.children[0].IsHardReg() && a.children[1].IsConstInt();
        if (a.IsHardReg() || is_plus) {
          const int ar = is_plus ? a.children[0].RegNo() : a.RegNo();
          const int64_t disp = is_plus ? a.children[1].int_val : 0;
          if (ar == base_reg) {
            off = disp;
          } else if (auto it = reg_base_off.find(ar); it != reg_base_off.end()) {
            off = it->second + disp;
          }
        }
        if (!off.has_value() || *off < start_off || *off >= start_off + var_size) return;
        const int s_lo = static_cast<int>((*off - start_off) / 8);
        const int s_hi =
            static_cast<int>((std::max(*off, *off + mode_bytes(n.mode) - 1) - start_off) / 8);
        for (int s = std::max(0, s_lo); s <= std::min(num_slots - 1, s_hi); ++s) accessed[s] = true;
      });
    };
    for (const auto& [_, pn] : flat) {
      mark_mems(pn.pattern);
      for (const RtlRegNote& note : pn.reg_notes) mark_mems(note.datum);
      bool has_call = false;
      pn.pattern.Visit([&](const RtlExpr& n) { has_call |= (n.op == RtlOp::kCall); });
      if (has_call) {
        for (int r = 0; r < kMipsFirstPseudoRegister; ++r) {
          if (mm.CallUsed(r)) {
            if (auto it = reg_base_off.find(r); it != reg_base_off.end() &&
                                                it->second >= start_off &&
                                                it->second < start_off + var_size) {
              const int s = static_cast<int>((it->second - start_off) / 8);
              if (s >= 0 && s < num_slots) accessed[s] = true;
            }
            reg_const.erase(r);
            reg_base_off.erase(r);
          }
        }
        continue;
      }
      if (pn.pattern.IsSet() && pn.pattern.children.size() == 2 && pn.pattern.SetDest().IsMem() &&
          pn.pattern.SetSrc().IsHardReg()) {
        if (auto it = reg_base_off.find(pn.pattern.SetSrc().RegNo());
            it != reg_base_off.end() && it->second >= start_off &&
            it->second < start_off + var_size) {
          const int s = static_cast<int>((it->second - start_off) / 8);
          if (s >= 0 && s < num_slots) accessed[s] = true;
        }
      }
      if (!pn.pattern.IsSet() || pn.pattern.children.size() != 2 ||
          !pn.pattern.SetDest().IsHardReg()) {
        continue;
      }
      const int dr = pn.pattern.SetDest().RegNo();
      const RtlExpr& rhs = pn.pattern.SetSrc();
      std::optional<int64_t> nc, nb;
      if (rhs.IsConstInt()) {
        nc = rhs.int_val;
      } else if (rhs.IsHardReg()) {
        if (auto it = reg_const.find(rhs.RegNo()); it != reg_const.end()) nc = it->second;
        if (auto it = reg_base_off.find(rhs.RegNo()); it != reg_base_off.end()) nb = it->second;
      } else if (rhs.op == RtlOp::kIor && rhs.children.size() == 2 && rhs.children[0].IsHardReg() &&
                 rhs.children[1].IsConstInt() && reg_const.contains(rhs.children[0].RegNo())) {
        nc = reg_const[rhs.children[0].RegNo()] | rhs.children[1].int_val;
      } else if (rhs.op == RtlOp::kPlus && rhs.children.size() == 2 &&
                 rhs.children[0].IsHardReg()) {
        const int r0 = rhs.children[0].RegNo();
        if (rhs.children[1].IsConstInt()) {
          const int64_t c = rhs.children[1].int_val;
          if (r0 == base_reg) {
            nb = c;
          } else if (reg_base_off.contains(r0)) {
            nb = reg_base_off[r0] + c;
          }
        } else if (rhs.children[1].IsHardReg()) {
          const int r1 = rhs.children[1].RegNo();
          if (r0 == base_reg && reg_const.contains(r1)) {
            nb = reg_const[r1];
          } else if (r1 == base_reg && reg_const.contains(r0)) {
            nb = reg_const[r0];
          }
        }
      }
      reg_const.erase(dr);
      reg_base_off.erase(dr);
      if (nc.has_value()) reg_const[dr] = *nc;
      if (nb.has_value()) reg_base_off[dr] = *nb;
    }

    if (flat.size() < 2) continue;
    if (b > 0 && flat.front().second.pattern.op == RtlOp::kUse &&
        flat.front().second.pattern.children.size() == 1 &&
        flat.front().second.pattern.children[0].IsMem()) {
      continue;
    }
    if (BlockHasSignExtendSubwordCopyCombineCandidate(flat)) {
      if (b == 0) {
        b0_has_cand = true;
      } else {
        nonzero_cands.push_back(CombineUseAnchorCand{
            .block = b, .mode = RtlMachineMode::kSi, .is_sext_subword_copy = true});
      }
      continue;
    }
    const RtlExpr& br = flat.back().second.pattern;
    if (!br.IsSet() || br.SetDest().op != RtlOp::kPc || br.SetSrc().op != RtlOp::kIfThenElse ||
        br.SetSrc().children.size() != 3) {
      continue;
    }
    const RtlExpr& cond = br.SetSrc().children[0];
    const RtlOp op = cond.op;
    if (!(op == RtlOp::kLe || op == RtlOp::kGt || op == RtlOp::kLt || op == RtlOp::kGe ||
          op == RtlOp::kEq || op == RtlOp::kNe || op == RtlOp::kLeu || op == RtlOp::kGtu) ||
        cond.children.size() != 2 || !cond.children[0].IsHardReg() ||
        !cond.children[1].IsConstInt() || cond.children[1].int_val != 0) {
      continue;
    }
    const RtlMachineMode cm = cond.mode;
    if (cm != RtlMachineMode::kSi && !(cm == RtlMachineMode::kDi && mm.Target64Bit())) continue;
    const int cmp_r = cond.children[0].RegNo();
    bool found_zero_init = false, saw_cmp_reload = false;
    for (size_t rev = flat.size() - 1; rev > 0; --rev) {
      const size_t idx = rev - 1;
      const RtlExpr& pat = flat[idx].second.pattern;
      bool is_call = false;
      pat.Visit([&](const RtlExpr& n) { is_call |= (n.op == RtlOp::kCall); });
      if (is_call) break;
      if (pat.IsSet() && pat.children.size() == 2 && pat.SetDest().IsHardReg() &&
          pat.SetDest().mode == cm && pat.SetSrc().IsConstInt() && pat.SetSrc().int_val == 0) {
        const int rz = pat.SetDest().RegNo();
        bool ok_mid =
            ((rz >= 2 && rz <= 25) || (rz == 30 && !cfg->sideband.frame_pointer_needed)) &&
            rz != cmp_r;
        for (size_t mid = idx + 1; ok_mid && mid + 1 < flat.size(); ++mid) {
          const RtlExpr& mp = flat[mid].second.pattern;
          const bool is_cmp_reload = mp.IsSet() && mp.children.size() == 2 &&
                                     mp.SetDest().IsHardReg() && mp.SetDest().RegNo() == cmp_r &&
                                     mp.SetSrc().IsMem();
          if (mp.ContainsReg(rz) || (!is_cmp_reload && mp.IsSet() && mp.SetDest().IsHardReg() &&
                                     mp.SetDest().RegNo() == cmp_r)) {
            ok_mid = false;
          }
        }
        if (ok_mid) {
          found_zero_init = true;
          break;
        }
      }
      if (pat.IsSet() && pat.SetDest().IsHardReg() && pat.SetDest().RegNo() == cmp_r) {
        if (pat.SetSrc().IsMem() && !saw_cmp_reload) {
          saw_cmp_reload = true;
          continue;
        }
        break;
      }
    }
    if (!found_zero_init) continue;
    if (b == 0) {
      b0_has_cand = true;
    } else {
      nonzero_cands.push_back(
          CombineUseAnchorCand{.block = b, .mode = cm, .is_sext_subword_copy = false});
    }
  }
  if (nonzero_cands.empty()) return;
  // Prioritize deterministic `combine.c:1898-1987` `SIGN_EXTEND` `PARALLEL`
  // (`added_sets_1 == 1`) witnesses ahead of incidental `(set r_zero 0)` before
  // `branch_zero` when fewer unaccessed spill slots exist than candidates.
  std::stable_sort(nonzero_cands.begin(), nonzero_cands.end(),
                   [](const CombineUseAnchorCand& a, const CombineUseAnchorCand& b_cand) {
                     return a.is_sext_subword_copy && !b_cand.is_sext_subword_copy;
                   });

  constexpr int kMaxPlausibleGap = 16;
  int last_accessed = -1;
  for (int s = num_slots - 1; s >= 0 && last_accessed < 0; --s) {
    if (accessed[s]) last_accessed = s;
  }
  if (last_accessed < 0) {
    // When no stack slots are directly accessed in the function, only
    // deterministic `combine.c:1898-1987` `SIGN_EXTEND` `PARALLEL` witnesses
    // (not incidental `(set r_zero 0)` + `branch_zero` loops) may claim an
    // unaccessed 8-byte frame slot.
    nonzero_cands.erase(
        std::remove_if(nonzero_cands.begin(), nonzero_cands.end(),
                       [](const CombineUseAnchorCand& c) { return !c.is_sext_subword_copy; }),
        nonzero_cands.end());
    if (nonzero_cands.empty() || num_slots > 4) return;
  } else if ((num_slots - 1 - last_accessed) >= kMaxPlausibleGap) {
    return;
  }
  int first_spill_slot = 0;
  for (int s = 0, run = 0; s <= last_accessed; ++s) {
    if (!accessed[s]) {
      ++run;
    } else {
      if (run >= kMaxPlausibleGap) first_spill_slot = s;
      run = 0;
    }
  }
  std::vector<int> unaccessed_slots;
  for (int s = first_spill_slot; s < num_slots; ++s) {
    if (!accessed[s]) unaccessed_slots.push_back(s);
  }
  if (unaccessed_slots.empty() || unaccessed_slots.size() > 4) return;

  const size_t slot_start = (b0_has_cand && unaccessed_slots.size() > nonzero_cands.size()) ? 1 : 0;
  const size_t assign_count = std::min(unaccessed_slots.size() - slot_start, nonzero_cands.size());
  if (assign_count == 0) return;

  constexpr uint64_t kStage0CombineUseAnchorChoicePrefix = uint64_t{0x53306300u} << 32;
  const uint64_t cid = kStage0CombineUseAnchorChoicePrefix;
  if (out_choices != nullptr) {
    ChoiceScope scope;
    for (size_t i = 0; i < assign_count; ++i) scope.block_indices.insert(nonzero_cands[i].block);
    out_choices->push_back(ChoicePoint{.stage = PipelineStage::kStage0FinalAndGas,
                                       .choice_id = cid,
                                       .scope = std::move(scope),
                                       .num_alternatives = 2,
                                       .debug_label = "s0_combine_use_anchors"});
  }
  if (LookupStage2ChoiceAlt(assignments, cid) != 0) return;

  const std::optional<RegFacts> facts_s2 =
      flags.RunsSched2() ? std::optional<RegFacts>(RegFacts::FromCfg(*cfg, profile, Phase::kSched2))
                         : std::nullopt;
  for (size_t i = 0; i < assign_count; ++i) {
    const size_t b = nonzero_cands[i].block;
    const RtlMachineMode cm = nonzero_cands[i].mode;
    const int64_t mem_off =
        start_off + 8 * int64_t{unaccessed_slots[slot_start + i]} + (8 - mode_bytes(cm));
    const RtlExpr base_expr = RtlExpr::MakeReg(RtlMachineMode::kSi, base_reg);
    const RtlExpr mem_expr = RtlExpr::MakeMem(
        cm, mem_off == 0 ? base_expr
                         : RtlExpr::MakeBinary(RtlOp::kPlus, RtlMachineMode::kSi, base_expr,
                                               RtlExpr::MakeConstInt(mem_off)));
    RtlPatternAndNotes use_pn;
    use_pn.pattern = RtlExpr::MakeUnary(RtlOp::kUse, RtlMachineMode::kNone, mem_expr);
    use_pn.reg_notes.push_back(RtlRegNote{.kind = RtlMachineMode::kRegDead, .datum = mem_expr});
    const std::string use_str = use_pn.ToGccPrintRtlString();

    RtlBasicBlock& blk = cfg->rpo_blocks[b];
    size_t leading_notes = 0;
    while (leading_notes < blk.instructions.size() &&
           ParseRtlLoopNoteKind(blk.instructions[leading_notes]).has_value()) {
      ++leading_notes;
    }
    size_t insert_pos = leading_notes;
    if (facts_s2.has_value() && !blk.instructions.empty()) {
      constexpr size_t kNewUseSentinel = std::numeric_limits<size_t>::max();
      size_t seq_orig_idx = blk.instructions.size();
      const auto unpacked = unpack_blk(blk, /*drop_annulled_slot=*/true, &seq_orig_idx);
      std::vector<size_t> orig_ids = {kNewUseSentinel};
      RtlBasicBlock cand_blk = blk;
      cand_blk.instructions = {use_str};
      for (const auto& [oi, pn] : unpacked) {
        orig_ids.push_back(oi);
        cand_blk.instructions.push_back(pn.ToGccPrintRtlString());
      }
      cand_blk.SyncRtlInsnsFromInstructions();
      const ParsedSchedRegion reg = ParseBlockForSchedModel(cand_blk, b, Phase::kSched2);
      if (reg.valid && !reg.has_mid_block_loop_barrier &&
          reg.sched_orig_indices.size() == orig_ids.size()) {
        absl::btree_set<int> live_end;
        for (int succ : blk.successors) {
          if (auto it = cfg->sideband.basic_block_live_at_start.find(succ);
              it != cfg->sideband.basic_block_live_at_start.end()) {
            live_end.insert(it->second.begin(), it->second.end());
          }
        }
        if (blk.successors.empty()) live_end.insert({2, 3, 32, 33});
        std::vector<uint8_t> is_inv(reg.sched_block.size(), 0);
        for (size_t s = 0; s < reg.sched_block.size(); ++s) {
          is_inv[s] = (orig_ids[reg.sched_orig_indices[s]] == kNewUseSentinel) ? 1 : 0;
        }
        if (!IsAchievable(reg.sched_block, *facts_s2, mm, Phase::kSched2, live_end)) {
          if (const auto perm = detail::AlignInvisibleNoConflictClobbersForSched2(
                  reg.sched_block, is_inv, *facts_s2, mm, live_end, /*is_entry_block=*/false);
              perm.has_value() && perm->size() == reg.sched_block.size()) {
            bool seen_real = false;
            for (size_t pi = 0; pi < perm->size(); ++pi) {
              const size_t orig =
                  orig_ids[reg.sched_orig_indices[static_cast<size_t>((*perm)[pi])]];
              if (orig == kNewUseSentinel) {
                if (seen_real) {
                  insert_pos = seq_orig_idx;
                  for (size_t pj = pi + 1; pj < perm->size(); ++pj) {
                    const size_t no =
                        orig_ids[reg.sched_orig_indices[static_cast<size_t>((*perm)[pj])]];
                    if (no != kNewUseSentinel) {
                      insert_pos = std::min(no, seq_orig_idx);
                      break;
                    }
                  }
                }
                break;
              }
              seen_real = true;
            }
          }
        }
      }
    }
    const bool synced = (blk.rtl_insns.size() == blk.instructions.size());
    blk.instructions.insert(blk.instructions.begin() + static_cast<ptrdiff_t>(insert_pos), use_str);
    if (synced) {
      RtlInsn ri;
      ri.canonical_pattern = use_str;
      blk.rtl_insns.insert(blk.rtl_insns.begin() + static_cast<ptrdiff_t>(insert_pos),
                           std::move(ri));
    }
  }
}

void ApplyStage0FinalNoteChoices(RtlControlFlowGraph* cfg, const CompilationProfile& profile,
                                 const StageAssignments& assignments,
                                 std::vector<ChoicePoint>* out_choices,
                                 bool emit_combine_use_anchors) {
  if (cfg == nullptr || cfg->rpo_blocks.empty()) return;
  const ParsedCompilerFlags flags = ParseStage2EffectiveFlags(profile);
  if (flags.opt_level <= 0) return;
  const MachineModel mm = MachineModel::FromProfile(profile);

  ApplyStage0SpeculativeCallArgsChoice(cfg, flags, mm, assignments, out_choices);
  if (emit_combine_use_anchors) {
    ApplyStage0CombineUseAnchorChoices(cfg, profile, flags, mm, assignments, out_choices);
  }

  constexpr uint64_t kStage0LibcallNotesChoicePrefix = uint64_t{0x53306100u} << 32;
  int preexisting_open_libcalls = 0;
  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    std::optional<RtlBasicBlock> cand = BuildLibcallNotesCandidateForBlock(
        cfg->rpo_blocks[b], b, mm, preexisting_open_libcalls, &preexisting_open_libcalls,
        /*facts_s2=*/nullptr, /*live_at_end_s2=*/nullptr, /*orig_inv=*/nullptr,
        /*verify_sched2=*/false);
    if (!cand.has_value()) continue;
    const uint64_t cid = kStage0LibcallNotesChoicePrefix | static_cast<uint64_t>(b);
    if (out_choices != nullptr) {
      out_choices->push_back(ChoicePoint{
          .stage = PipelineStage::kStage0FinalAndGas,
          .choice_id = cid,
          .scope = ChoiceScope{.block_indices = {b}},
          .num_alternatives = 2,
          .debug_label = absl::StrCat("s0_libcall_notes_b", b),
      });
    }
    if (LookupStage2ChoiceAlt(assignments, cid) == 1) {
      cfg->rpo_blocks[b] = std::move(*cand);
    }
  }
}

void ApplyStage2NoConflictNotesChoices(RtlControlFlowGraph* cfg, const CompilationProfile& profile,
                                       const StageAssignments& assignments,
                                       std::vector<ChoicePoint>* out_choices) {
  if (cfg == nullptr || cfg->rpo_blocks.empty()) return;
  const ParsedCompilerFlags flags = ParseStage2EffectiveFlags(profile);
  if (flags.opt_level <= 0) return;
  const MachineModel mm = MachineModel::FromProfile(profile);
  if (mm.Target64Bit()) return;
  const bool verify_sched2 = flags.RunsSched1() && flags.RunsSched2();
  std::optional<RtlControlFlowGraph> live_cfg;
  std::optional<RegFacts> facts_s2;
  if (verify_sched2) {
    live_cfg = BuildPostReloadLiveCfg(*cfg, profile);
    facts_s2 = RegFacts::FromCfg(*live_cfg, profile, Phase::kSched2);
  }
  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    absl::btree_set<int> live_end;
    if (verify_sched2) {
      live_end = CollectLiveAtEndForBlock(*live_cfg, b);
    }
    std::optional<RtlBasicBlock> cand = BuildStage2NoConflictNotesCandidateForBlock(
        cfg->rpo_blocks[b], b, verify_sched2 ? &*facts_s2 : nullptr, &mm,
        verify_sched2 ? &live_end : nullptr, /*orig_inv=*/nullptr, verify_sched2);
    if (!cand.has_value()) continue;
    const uint64_t cid = kStage2NoConflictNotesChoicePrefix | static_cast<uint64_t>(b);
    if (out_choices != nullptr) {
      out_choices->push_back(ChoicePoint{
          .stage = PipelineStage::kStage2Jump2CrossJump,
          .choice_id = cid,
          .scope = ChoiceScope{.block_indices = {b}},
          .num_alternatives = 2,
          .debug_label = absl::StrCat("s2_noconflict_notes_b", b),
      });
    }
    if (LookupStage2ChoiceAlt(assignments, cid) == 1) {
      cfg->rpo_blocks[b] = std::move(*cand);
    }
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
  if (flags.opt_level <= 0) return;
  const bool verify_sched2 = flags.RunsSched1() && flags.RunsSched2();
  const MachineModel mm = MachineModel::FromProfile(profile);
  const RtlControlFlowGraph live_cfg = BuildPostReloadLiveCfg(*cfg, profile);
  const RegFacts facts_s2 = RegFacts::FromCfg(live_cfg, profile, Phase::kSched2);

  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    const absl::btree_set<int> live_end = CollectLiveAtEndForBlock(live_cfg, b);
    std::vector<RtlBasicBlock> cands = EnumerateStage2SubwordAndiCandidatesForBlock(
        cfg->rpo_blocks[b], b, facts_s2, mm, live_end, /*orig_inv=*/nullptr,
        kMaxStage2SubwordAndiAlts, verify_sched2);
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

  absl::btree_set<int> ever_used_fprs;
  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    const absl::btree_set<int> live_end = CollectLiveAtEndForBlock(live_cfg, b);
    const auto sit = split_rmw_orig_idxs.find(b);
    const absl::btree_set<size_t>& splits =
        (sit != split_rmw_orig_idxs.end()) ? sit->second : empty_splits;
    std::vector<RtlBasicBlock> cands = EnumerateStage2PureReaderCandidatesForBlock(
        cfg->rpo_blocks[b], b, facts_s2, mm, stack_bounds, live_end, ever_used_fprs, splits);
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
    CollectBlockUsedFprs(cfg->rpo_blocks[b], mm, &ever_used_fprs);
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
    absl::btree_set<int> ever_used_fprs;
    for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
      const absl::btree_set<int> live_end = CollectLiveAtEndForBlock(live_cfg, b);
      std::vector<RtlBasicBlock> cands = EnumerateStage2PureReaderCandidatesForBlock(
          cfg->rpo_blocks[b], b, facts_s2, mm, stack_bounds, live_end, ever_used_fprs, empty_splits,
          /*orig_inv=*/nullptr, /*max_alts=*/1, /*alt0_only=*/true);
      if (!cands.empty()) {
        cfg->rpo_blocks[b] = std::move(cands[0]);
      }
      CollectBlockUsedFprs(cfg->rpo_blocks[b], mm, &ever_used_fprs);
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

    absl::btree_set<int> ever_used_fprs;
    for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
      const absl::btree_set<int> live_end = CollectLiveAtEndForBlock(live_cfg, b);
      cache.per_block_cands[b] = BuildUnifiedStage2CandidatesForBlock(
          *cfg, b, facts_s2, mm, stack_bounds, ro_syms, live_end, ever_used_fprs, on_alias_update);
      CollectBlockUsedFprs(cfg->rpo_blocks[b], mm, &ever_used_fprs);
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

absl::btree_set<std::pair<int, int64_t>> CollectNonAnnulledDelaySlotMemBaseOffsets(
    const RtlControlFlowGraph& cfg, bool gas_reorders_insns) {
  absl::btree_set<std::pair<int, int64_t>> base_offsets;
  if (gas_reorders_insns) return base_offsets;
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
        const RtlExpr* base_reg = nullptr;
        int64_t off = 0;
        if (addr.op == RtlOp::kReg) {
          base_reg = &addr;
        } else if (addr.op == RtlOp::kPlus && addr.children.size() == 2 &&
                   addr.children[0].op == RtlOp::kReg && addr.children[1].op == RtlOp::kConstInt) {
          base_reg = &addr.children[0];
          off = addr.children[1].int_val;
        }
        if (base_reg != nullptr && !base_reg->IsArgPointerReg()) {
          const int b = base_reg->RegNo();
          if (b >= 1 && b < 32 && b != 28 && b != kMipsStackPointerRegno) {
            base_offsets.insert({b, off});
          }
        }
      });
    }
  }
  return base_offsets;
}

absl::btree_set<int> CollectNonAnnulledDelaySlotMemBaseRegs(const RtlControlFlowGraph& cfg,
                                                            bool gas_reorders_insns) {
  absl::btree_set<int> bases;
  for (const auto& [base, off] :
       CollectNonAnnulledDelaySlotMemBaseOffsets(cfg, gas_reorders_insns)) {
    bases.insert(base);
  }
  return bases;
}

}  // namespace stage0_internal

}  // namespace rom_nom_nom::lifter::sched_model
