#include "lifter/invert_find_basic_blocks.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "core/compiler_flags.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "lifter/flow_model.h"
#include "lifter/hard_reg_dataflow.h"
#include "lifter/pipeline_search.h"
#include "lifter/rtl_cfg_utils.h"

namespace rom_nom_nom::lifter {
namespace {

constexpr size_t kMaxLabelPlacementAlternatives = 8;
constexpr size_t kMaxCandidateSubsetTrials = 32;

enum class FindBasicBlocksChoiceKind : uint8_t {
  kPlaceUnreferencedBlockLabel = 1,
};

// Namespaces Step 41 choice IDs with top byte `0x8B` and `AnchorSlot` so
// Stage 8b choices are strictly disjoint from Step 40 choices on
// `PipelineStage::kStage8Flow`.
uint64_t MakeFindBasicBlocksChoiceId(size_t anchor_block, flow_model::AnchorSlot anchor_slot,
                                     FindBasicBlocksChoiceKind kind) {
  return (uint64_t{0x8B} << 56) | (static_cast<uint64_t>(anchor_block) << 16) |
         (static_cast<uint64_t>(anchor_slot) << 8) | static_cast<uint64_t>(kind);
}

bool IsValidRegNoteKind(RtlMachineMode kind) {
  switch (kind) {
    case RtlMachineMode::kRegDead:
    case RtlMachineMode::kRegUnused:
    case RtlMachineMode::kRegInc:
    case RtlMachineMode::kRegEquiv:
    case RtlMachineMode::kRegEqual:
    case RtlMachineMode::kRegNonneg:
    case RtlMachineMode::kRegNoConflict:
    case RtlMachineMode::kRegLibcall:
    case RtlMachineMode::kRegRetval:
    case RtlMachineMode::kRegWas0:
    case RtlMachineMode::kRegCcSetter:
    case RtlMachineMode::kRegCcUser:
    case RtlMachineMode::kRegLabel:
    case RtlMachineMode::kRegDepAnti:
    case RtlMachineMode::kRegDepOutput:
      return true;
    default:
      return false;
  }
}

bool IsCallPatternAst(const RtlExpr& pat) {
  if (pat.op == RtlOp::kCall) {
    return true;
  }
  if (pat.IsSet() && pat.SetSrc().op == RtlOp::kCall) {
    return true;
  }
  if (pat.IsParallel()) {
    for (const RtlExpr& elem : pat.children) {
      if (elem.op == RtlOp::kCall || (elem.IsSet() && elem.SetSrc().op == RtlOp::kCall)) {
        return true;
      }
    }
  }
  return false;
}

bool IsJumpPatternAst(const RtlExpr& pat) {
  if (IsAnyJumpOrReturnTopExpr(pat)) {
    return true;
  }
  if (pat.op == RtlOp::kAddrVec || pat.op == RtlOp::kAddrDiffVec) {
    return true;
  }
  if (pat.IsSet() && pat.SetDest().op == RtlOp::kPc) {
    return true;
  }
  if (pat.IsParallel() && !pat.children.empty() && pat.children[0].IsSet() &&
      pat.children[0].SetDest().op == RtlOp::kPc) {
    return true;
  }
  return false;
}

struct ParsedFindBasicBlocksCfg {
  std::vector<std::vector<RtlPatternAndNotes>> parsed_blocks;
  std::vector<std::vector<bool>> is_note_blocks;
  std::vector<std::vector<std::optional<RtlLoopNoteKind>>> loop_notes;
};

// Validates loop-note depth across `flow.c:438-444` forward scanning and
// `flow.c:1396-1404, 1446-1454` per-block backward scanning.
absl::Status ValidateLoopNoteDepth(
    const RtlControlFlowGraph& cfg,
    const std::vector<std::vector<std::optional<RtlLoopNoteKind>>>& loop_notes,
    const std::vector<std::vector<bool>>& is_note_blocks,
    const std::vector<std::vector<RtlPatternAndNotes>>& parsed_blocks) {
  enum class EvKind { kLabel, kNote, kInsn, kJump, kBarrier };
  struct Ev {
    EvKind kind = EvKind::kNote;
    std::optional<RtlLoopNoteKind> loop_note;
  };

  const size_t n_blocks = cfg.rpo_blocks.size();
  std::vector<bool> block_needs_label(n_blocks, false);
  for (size_t b = 0; b < n_blocks; ++b) {
    const RtlBasicBlock& blk = cfg.rpo_blocks[b];
    if (blk.has_label || blk.has_unreachable_entry_label) {
      block_needs_label[b] = true;
    }
    bool ends_uncond = false;
    if (!blk.instructions.empty() && !is_note_blocks[b].back()) {
      ends_uncond = IsUncondJumpOrReturnOrTableJumpTopExpr(parsed_blocks[b].back().pattern);
    }
    for (size_t s : blk.successors) {
      if (s != b + 1 || ends_uncond) {
        block_needs_label[s] = true;
      }
    }
    for (size_t t : blk.addr_vec_targets) {
      block_needs_label[t] = true;
    }
  }

  std::vector<Ev> events;
  for (size_t b = 0; b < n_blocks; ++b) {
    const RtlBasicBlock& blk = cfg.rpo_blocks[b];
    if (block_needs_label[b]) {
      events.push_back(Ev{.kind = EvKind::kLabel});
    }
    bool emitted_jump = false;
    bool emitted_uncond = false;
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      if (is_note_blocks[b][i]) {
        events.push_back(Ev{.kind = EvKind::kNote, .loop_note = loop_notes[b][i]});
        continue;
      }
      const RtlPatternAndNotes& pn = parsed_blocks[b][i];
      const bool is_call = pn.has_explicit_call_fusage || IsCallPatternAst(pn.pattern);
      const bool is_jump = !is_call && IsJumpPatternAst(pn.pattern);
      if (is_jump) {
        emitted_jump = true;
        if (IsUncondJumpOrReturnOrTableJumpTopExpr(pn.pattern)) {
          emitted_uncond = true;
        }
        events.push_back(Ev{.kind = EvKind::kJump});
      } else {
        events.push_back(Ev{.kind = EvKind::kInsn});
      }
    }
    if (!emitted_uncond && !emitted_jump && blk.successors.size() == 1 &&
        blk.successors[0] != b + 1 && block_needs_label[blk.successors[0]]) {
      events.push_back(Ev{.kind = EvKind::kJump});
      emitted_uncond = true;
    }
    if (emitted_uncond || blk.has_trailing_barrier) {
      events.push_back(Ev{.kind = EvKind::kBarrier});
    }
  }

  struct Span {
    int head = -1;
    int end = -1;
    int depth = 1;
  };
  std::vector<Span> spans;
  EvKind prev = EvKind::kJump;
  int cur_span = -1;
  int depth = 1;
  for (int idx = 0; idx < static_cast<int>(events.size()); ++idx) {
    const Ev& ev = events[idx];
    if (ev.kind == EvKind::kNote) {
      if (ev.loop_note.has_value()) {
        if (*ev.loop_note == RtlLoopNoteKind::kLoopBeg) {
          ++depth;
        } else if (*ev.loop_note == RtlLoopNoteKind::kLoopEnd) {
          --depth;
          if (depth < 1) {
            return absl::InvalidArgumentError(
                "Unbalanced NOTE_INSN_LOOP_END drops loop_depth below 1");
          }
        }
      }
      continue;
    }
    const bool is_real = (ev.kind == EvKind::kInsn || ev.kind == EvKind::kJump);
    if (ev.kind == EvKind::kLabel ||
        (is_real && (prev == EvKind::kJump || prev == EvKind::kBarrier))) {
      spans.push_back(Span{.head = idx, .end = idx, .depth = depth});
      cur_span = static_cast<int>(spans.size()) - 1;
    } else if (is_real && cur_span >= 0) {
      spans[cur_span].end = idx;
      spans[cur_span].depth = depth;
    }
    prev = ev.kind;
  }

  for (const Span& sp : spans) {
    int ld = sp.depth;
    int last = sp.end;
    while (last + 1 < static_cast<int>(events.size()) && events[last + 1].kind == EvKind::kNote) {
      ++last;
      if (events[last].loop_note.has_value()) {
        if (*events[last].loop_note == RtlLoopNoteKind::kLoopBeg) {
          ++ld;
        } else if (*events[last].loop_note == RtlLoopNoteKind::kLoopEnd) {
          --ld;
        }
      }
    }
    for (int idx = last; idx >= sp.head; --idx) {
      if (events[idx].kind == EvKind::kNote && events[idx].loop_note.has_value()) {
        if (*events[idx].loop_note == RtlLoopNoteKind::kLoopEnd) {
          ++ld;
        } else if (*events[idx].loop_note == RtlLoopNoteKind::kLoopBeg) {
          --ld;
        }
        if (ld <= 0) {
          return absl::InvalidArgumentError("Unbalanced loop notes drop loop_depth to <= 0");
        }
      }
    }
  }
  return absl::OkStatus();
}

absl::StatusOr<ParsedFindBasicBlocksCfg> ValidateFindBasicBlocksInputCfg(
    const RtlControlFlowGraph& cfg) {
  if (!IsValidCfg(cfg, CfgEmptyBlockPolicy::kAllowAnyEmptyBlock)) {
    return absl::InvalidArgumentError(
        "Invalid input CFG for InvertFindBasicBlocks (empty, 0-insn, out-of-range edge, or "
        "malformed RTL S-expression)");
  }

  const size_t n_blocks = cfg.rpo_blocks.size();
  ParsedFindBasicBlocksCfg out;
  out.parsed_blocks.resize(n_blocks);
  out.is_note_blocks.resize(n_blocks);
  out.loop_notes.resize(n_blocks);

  for (size_t b = 0; b < n_blocks; ++b) {
    const RtlBasicBlock& blk = cfg.rpo_blocks[b];
    out.parsed_blocks[b].resize(blk.instructions.size());
    out.is_note_blocks[b].assign(blk.instructions.size(), false);
    out.loop_notes[b].resize(blk.instructions.size());

    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      if (auto lk = ParseRtlLoopNoteKind(blk.instructions[i]); lk.has_value()) {
        out.is_note_blocks[b][i] = true;
        out.loop_notes[b][i] = lk;
        continue;
      }
      auto pn = ParsePatternAndNotes(blk.instructions[i]);
      if (!pn.ok()) {
        return absl::InvalidArgumentError(
            absl::StrCat("Malformed RTL in block ", b, " insn ", i, ": ", pn.status()));
      }
      if (pn->pattern.op == RtlOp::kNote) {
        out.is_note_blocks[b][i] = true;
        out.parsed_blocks[b][i] = std::move(*pn);
        continue;
      }
      for (const RtlRegNote& note : pn->reg_notes) {
        if (!IsValidRegNoteKind(note.kind)) {
          return absl::InvalidArgumentError(
              absl::StrFormat("Invalid REG_NOTE kind in block %zu insn %zu", b, i));
        }
      }
      if (i < blk.rtl_insns.size() && blk.rtl_insns[i].has_explicit_call_fusage &&
          !pn->has_explicit_call_fusage) {
        pn->has_explicit_call_fusage = true;
        pn->call_fusage = blk.rtl_insns[i].call_fusage;
      }
      const bool is_call = pn->has_explicit_call_fusage || IsCallPatternAst(pn->pattern);
      if (!is_call && IsJumpPatternAst(pn->pattern) && i + 1 < blk.instructions.size()) {
        return absl::InvalidArgumentError(
            absl::StrFormat("Non-final jump instruction at block %zu insn %zu", b, i));
      }
      out.parsed_blocks[b][i] = std::move(*pn);
    }
  }

  if (absl::Status loop_st =
          ValidateLoopNoteDepth(cfg, out.loop_notes, out.is_note_blocks, out.parsed_blocks);
      !loop_st.ok()) {
    return loop_st;
  }
  return out;
}

RtlControlFlowGraph PrepareCanonicalBasePreCfg(const RtlControlFlowGraph& flow_cfg_x,
                                               const CompilationProfile& profile,
                                               flow_model::LabelDeficitAnalysis* out_analysis) {
  const ParsedCompilerFlags flags = ParseCompilationProfileFlags(profile);
  RtlControlFlowGraph cand_pre = flow_cfg_x;
  cand_pre.pass = RtlPassKind::kCse2;
  cand_pre.sideband.cse_jumps_altered = false;
  if (flags.opt_level > 0) {
    cand_pre.sideband.basic_block_live_at_start.clear();
  }

  // Step A: restore structural empty/fallthrough-split unreferenced block labels
  // omitted by `BuildCanonicalCfgFromFlatRtlItems` (`core/rtl_sexpr_utils.cc:1075-1077`).
  RestoreImplicitUnreferencedBlockLabels(&cand_pre, /*include_unreachable_blocks=*/false);

  // Step B: detect and apply canonical `alt == 0` unreferenced `CODE_LABEL` placements
  // witnessed by sequential `L<k>` label-index deficits.
  flow_model::LabelDeficitAnalysis analysis =
      flow_model::AnalyzeLabelDeficitSegments(cand_pre, flags.opt_level);
  if (!analysis.has_conflicting_anchors) {
    for (const flow_model::LabelDeficitSegment& seg : analysis.segments) {
      for (size_t i = 0; i < seg.deficit && i < seg.eligible_ranked.size(); ++i) {
        cand_pre.rpo_blocks[seg.eligible_ranked[i]].has_label = true;
      }
    }
  }
  if (out_analysis != nullptr) {
    *out_analysis = std::move(analysis);
  }
  return cand_pre;
}

ConflictWitness BuildFindBasicBlocksConflictWitness(
    const RtlControlFlowGraph& flow_cfg_x, const flow_model::FindBasicBlocksReplayResult& replay) {
  ConflictWitness w;
  w.failing_stage = PipelineStage::kStage8Flow;
  if (!replay.mismatched_blocks.empty()) {
    const size_t first_bad = *replay.mismatched_blocks.begin();
    w.blamed_blocks.insert(first_bad);
    w.reason = absl::StrCat("find_basic_blocks replay mismatch in block ", first_bad, ": ",
                            replay.first_diff_detail);
  } else {
    w.is_global_conflict = true;
    if (!flow_cfg_x.rpo_blocks.empty()) {
      w.blamed_blocks.insert(0);
    }
    w.reason = absl::StrCat("find_basic_blocks replay mismatch: ", replay.first_diff_detail);
  }
  return w;
}

void PopulateIdentityInsnProvenance(const RtlControlFlowGraph& cfg, StageStepOutput* out) {
  const size_t n_blocks = cfg.rpo_blocks.size();
  out->output_block_to_input_blocks = MakeIdentityBlockProvenance(n_blocks);
  out->output_insn_to_input_insn.resize(n_blocks);
  out->output_insn_must_precede.resize(n_blocks);
  for (size_t b = 0; b < n_blocks; ++b) {
    const size_t n_insns = cfg.rpo_blocks[b].instructions.size();
    out->output_insn_to_input_insn[b].reserve(n_insns);
    for (size_t i = 0; i < n_insns; ++i) {
      out->output_insn_to_input_insn[b].push_back(i);
    }
  }
}

}  // namespace

absl::StatusOr<RtlControlFlowGraph> InvertFindBasicBlocksCfg(const RtlControlFlowGraph& flow_cfg_x,
                                                             const CompilationProfile& profile) {
  auto parsed_or = ValidateFindBasicBlocksInputCfg(flow_cfg_x);
  if (!parsed_or.ok()) {
    return parsed_or.status();
  }
  const RtlControlFlowGraph cand_pre = PrepareCanonicalBasePreCfg(flow_cfg_x, profile, nullptr);
  const flow_model::FindBasicBlocksReplayResult replay =
      flow_model::VerifyFindBasicBlocksReplay(cand_pre, flow_cfg_x, profile);
  if (!replay.exact_rtl_match) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Input CFG is not in the image of find_basic_blocks: ", replay.first_diff_detail));
  }
  return cand_pre;
}

RtlControlFlowGraph InvertFindBasicBlocks(const RtlControlFlowGraph& flow_cfg_x,
                                          const CompilationProfile& profile) {
  auto res = InvertFindBasicBlocksCfg(flow_cfg_x, profile);
  return res.ok() ? std::move(*res) : RtlControlFlowGraph{};
}

StageStepOutput InvertFindBasicBlocksWithChoices(
    const RtlControlFlowGraph& flow_cfg_x, const CompilationProfile& profile,
    const StageAssignments& assignments, const StageGuidance& guidance,
    std::function<bool(const RtlControlFlowGraph&)> candidate_accept_fn) {
  StageStepOutput out;
  auto parsed_or = ValidateFindBasicBlocksInputCfg(flow_cfg_x);
  if (!parsed_or.ok()) {
    out.ok = false;
    out.conflict.failing_stage = PipelineStage::kStage8Flow;
    out.conflict.is_global_conflict = true;
    if (!flow_cfg_x.rpo_blocks.empty()) {
      out.conflict.blamed_blocks.insert(0);
    }
    out.conflict.reason = std::string(parsed_or.status().message());
    return out;
  }

  flow_model::LabelDeficitAnalysis analysis;
  const RtlControlFlowGraph base_pre = PrepareCanonicalBasePreCfg(flow_cfg_x, profile, &analysis);
  const flow_model::FindBasicBlocksReplayResult base_replay =
      flow_model::VerifyFindBasicBlocksReplay(base_pre, flow_cfg_x, profile);
  if (!base_replay.exact_rtl_match) {
    out.ok = false;
    out.output_block_to_input_blocks = MakeIdentityBlockProvenance(flow_cfg_x.rpo_blocks.size());
    out.conflict = BuildFindBasicBlocksConflictWitness(flow_cfg_x, base_replay);
    return out;
  }

  // Enumerate bounded, segment-scoped `kPlaceUnreferencedBlockLabel` choices ONLY
  // for ambiguous deficit segments (`eligible.size() > deficit`), seeding each
  // per-segment trial from the accumulated `cand_pre` so any earlier segment's
  // promoted `active_subsets[0]` or active assignment stays intact.
  RtlControlFlowGraph cand_pre = base_pre;
  bool cand_modified_from_base = false;

  if (!analysis.has_conflicting_anchors) {
    for (const flow_model::LabelDeficitSegment& seg : analysis.segments) {
      if (seg.eligible_ranked.size() <= seg.deficit) {
        continue;
      }
      ChoiceScope scope;
      bool suppressed = false;
      for (size_t b = seg.scope_min_block; b <= seg.scope_max_block; ++b) {
        scope.block_indices.insert(b);
        if (guidance.suppress_choice_blocks.contains(b)) {
          suppressed = true;
        }
      }
      if (suppressed && !candidate_accept_fn) {
        continue;
      }

      const std::vector<std::vector<size_t>> raw_subsets =
          flow_model::EnumerateRankedLabelDeficitSubsets(seg.eligible_ranked, seg.deficit,
                                                         kMaxCandidateSubsetTrials);
      std::vector<std::vector<size_t>> fbb_verified;
      std::vector<std::vector<size_t>> flow_verified;
      for (const std::vector<size_t>& subset : raw_subsets) {
        RtlControlFlowGraph trial = cand_pre;
        for (size_t i = 0; i < seg.deficit; ++i) {
          trial.rpo_blocks[seg.eligible_ranked[i]].has_label = false;
        }
        for (size_t u : subset) {
          trial.rpo_blocks[u].has_label = true;
        }
        if (!flow_model::VerifyFindBasicBlocksReplay(trial, flow_cfg_x, profile).exact_rtl_match) {
          continue;
        }
        if (fbb_verified.size() < kMaxLabelPlacementAlternatives) {
          fbb_verified.push_back(subset);
        }
        if (candidate_accept_fn) {
          if (candidate_accept_fn(trial)) {
            flow_verified.push_back(subset);
            if (flow_verified.size() >= kMaxLabelPlacementAlternatives) {
              break;
            }
          }
        } else if (fbb_verified.size() >= kMaxLabelPlacementAlternatives) {
          break;
        }
      }

      const std::vector<std::vector<size_t>>& active_subsets =
          (candidate_accept_fn && !flow_verified.empty()) ? flow_verified : fbb_verified;
      if (active_subsets.empty()) {
        continue;
      }

      // Apply `active_subsets[0]` BEFORE checking `suppressed` or
      // `active_subsets.size() < 2`, so `suppress_choice_blocks` suppresses only
      // `ChoicePoint` emission (`alt >= 1`), not promoting a flow-valid `S1`
      // over a `last_mem_set`-breaking `S0` at `alt == 0`.
      const std::vector<size_t> canonical_s0(seg.eligible_ranked.begin(),
                                             seg.eligible_ranked.begin() + seg.deficit);
      if (active_subsets[0] != canonical_s0) {
        cand_modified_from_base = true;
        for (size_t u : canonical_s0) {
          cand_pre.rpo_blocks[u].has_label = false;
        }
        for (size_t u : active_subsets[0]) {
          cand_pre.rpo_blocks[u].has_label = true;
        }
      }

      if (suppressed || active_subsets.size() < 2) {
        continue;
      }

      const uint64_t choice_id =
          MakeFindBasicBlocksChoiceId(seg.anchor.block_idx, seg.anchor.slot,
                                      FindBasicBlocksChoiceKind::kPlaceUnreferencedBlockLabel);
      ChoicePoint cp;
      cp.stage = PipelineStage::kStage8Flow;
      cp.choice_id = choice_id;
      cp.scope = std::move(scope);
      cp.num_alternatives = active_subsets.size();
      cp.debug_label =
          absl::StrFormat("place_unreferenced_label_seg_b%zu_s%u_d%zu", seg.anchor.block_idx,
                          static_cast<unsigned>(seg.anchor.slot), seg.deficit);
      out.choice_points.push_back(std::move(cp));

      const size_t alt =
          std::min(LookupChoiceAssignment(assignments, choice_id), active_subsets.size() - 1);
      if (alt > 0) {
        cand_modified_from_base = true;
        for (size_t u : active_subsets[0]) {
          cand_pre.rpo_blocks[u].has_label = false;
        }
        for (size_t u : active_subsets[alt]) {
          cand_pre.rpo_blocks[u].has_label = true;
        }
      }
    }
  }

  PopulateIdentityInsnProvenance(cand_pre, &out);

  // Re-verify assembled `cand_pre` whenever `cand_pre` differs from `base_pre`
  // (guards against multi-segment interactions).
  if (cand_modified_from_base) {
    const flow_model::FindBasicBlocksReplayResult active_replay =
        flow_model::VerifyFindBasicBlocksReplay(cand_pre, flow_cfg_x, profile);
    if (!active_replay.exact_rtl_match) {
      out.ok = false;
      out.conflict = BuildFindBasicBlocksConflictWitness(flow_cfg_x, active_replay);
      return out;
    }
  }

  out.ok = true;
  out.cfg = std::move(cand_pre);
  return out;
}

}  // namespace rom_nom_nom::lifter
