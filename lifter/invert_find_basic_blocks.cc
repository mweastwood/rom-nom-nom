#include "lifter/invert_find_basic_blocks.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <queue>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/numbers.h"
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

enum class AnchorSlot : uint8_t {
  kBlockHead = 0,
  kTableJumpAfterBlock = 1,
};

struct AnchorKey {
  size_t block_idx = 0;
  AnchorSlot slot = AnchorSlot::kBlockHead;

  bool operator<(const AnchorKey& other) const {
    if (block_idx != other.block_idx) {
      return block_idx < other.block_idx;
    }
    return static_cast<uint8_t>(slot) < static_cast<uint8_t>(other.slot);
  }
  bool operator==(const AnchorKey& other) const {
    return block_idx == other.block_idx && slot == other.slot;
  }
};

enum class FindBasicBlocksChoiceKind : uint8_t {
  kPlaceUnreferencedBlockLabel = 1,
};

// Namespaces Step 41 choice IDs with top byte `0x8B` and `AnchorSlot` so
// Stage 8b choices are strictly disjoint from Step 40 choices on
// `PipelineStage::kStage8Flow`.
uint64_t MakeFindBasicBlocksChoiceId(size_t anchor_block, AnchorSlot anchor_slot,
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

void CollectLabelAndCodeLabelTokens(const RtlExpr& expr, std::vector<std::string>* out) {
  expr.Visit([&](const RtlExpr& node) {
    if (node.op == RtlOp::kLabelRef) {
      if (!node.str_val.empty()) {
        out->push_back(node.str_val);
      } else {
        out->push_back(absl::StrCat(node.int_val));
      }
    } else if (node.op == RtlOp::kCodeLabel && !node.generic_items.empty()) {
      const RtlExpr::GenericItem& first = node.generic_items[0];
      if (first.kind == RtlExpr::GenericItem::Kind::kBareAtom && !first.text.empty()) {
        out->push_back(first.text);
      } else if (first.kind == RtlExpr::GenericItem::Kind::kInt) {
        out->push_back(absl::StrCat(first.int_val));
      }
    }
  });
}

std::string ExtractTablejumpLabelTokenAst(const RtlExpr& pat) {
  if (!pat.IsParallel()) {
    return "";
  }
  for (const RtlExpr& ch : pat.children) {
    if (ch.op == RtlOp::kUse && !ch.children.empty() && ch.children[0].op == RtlOp::kLabelRef) {
      const RtlExpr& lr = ch.children[0];
      return !lr.str_val.empty() ? lr.str_val : absl::StrCat(lr.int_val);
    }
  }
  return "";
}

bool ParseCanonicalLabelToken(std::string_view tok, size_t* out_idx) {
  if (tok.size() < 2 || tok[0] != 'L') {
    return false;
  }
  tok.remove_prefix(1);
  return absl::SimpleAtoi(tok, out_idx);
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

struct LabelDeficitSegment {
  AnchorKey anchor;
  size_t deficit = 0;
  // Deterministically ranked eligible blocks for placing `deficit` unreferenced `CODE_LABEL`s.
  std::vector<size_t> eligible_ranked;
  size_t scope_min_block = 0;
  size_t scope_max_block = 0;
};

struct LabelDeficitAnalysis {
  std::vector<LabelDeficitSegment> segments;
  bool has_conflicting_anchors = false;
  bool has_unsolvable_deficit = false;
};

// Mirrors `MaterializeFromCfg:3069-3145, 3334-3346` and `DematerializeToCfg:3745-3778`
// to detect sequential `L<k>` label-index deficits caused by unreferenced `CODE_LABEL`s
// stripped by `BuildCanonicalCfgFromFlatRtlItems` (`core/rtl_sexpr_utils.cc:1075-1077`).
LabelDeficitAnalysis AnalyzeLabelDeficitSegments(const RtlControlFlowGraph& cfg,
                                                 const ParsedFindBasicBlocksCfg& parsed,
                                                 int opt_level) {
  LabelDeficitAnalysis result;
  const size_t n_blocks = cfg.rpo_blocks.size();
  std::vector<bool> block_needs_label(n_blocks, false);
  std::vector<bool> has_tablejump_label(n_blocks, false);
  std::vector<bool> emits_trailing_barrier(n_blocks, false);
  std::vector<bool> ends_with_cond_jump(n_blocks, false);
  std::vector<bool> is_note_only(n_blocks, false);
  absl::btree_set<std::string> tablejump_label_tokens;
  absl::btree_map<std::string, size_t> token_to_block;
  absl::btree_set<size_t> reg_label_target_blocks;
  absl::btree_set<size_t> protected_unlabeled_indices;
  absl::btree_map<AnchorKey, size_t> anchors;

  auto record_anchor = [&](AnchorKey key, size_t obs_idx) {
    auto [it, inserted] = anchors.try_emplace(key, obs_idx);
    if (!inserted && it->second != obs_idx) {
      result.has_conflicting_anchors = true;
    }
  };

  // Pass 1: jump targets, tablejump labels, and trailing-barrier emission.
  for (size_t b = 0; b < n_blocks; ++b) {
    const RtlBasicBlock& blk = cfg.rpo_blocks[b];
    if (blk.has_label) {
      block_needs_label[b] = true;
    }
    if (!blk.instructions.empty()) {
      is_note_only[b] = std::all_of(parsed.is_note_blocks[b].begin(),
                                    parsed.is_note_blocks[b].end(), [](bool v) { return v; });
    }
    bool emitted_any_jump = false;
    bool ends_with_uncond = false;
    if (!blk.instructions.empty() && !parsed.is_note_blocks[b].back()) {
      const RtlPatternAndNotes& last_pn = parsed.parsed_blocks[b].back();
      const bool last_is_call =
          last_pn.has_explicit_call_fusage || IsCallPatternAst(last_pn.pattern);
      if (!last_is_call && IsJumpPatternAst(last_pn.pattern)) {
        emitted_any_jump = true;
        ends_with_uncond = IsUncondJumpOrReturnOrTableJumpTopExpr(last_pn.pattern);
        ends_with_cond_jump[b] = !ends_with_uncond;
        if (IsTableJumpExpr(last_pn.pattern)) {
          const std::string tbl_tok = ExtractTablejumpLabelTokenAst(last_pn.pattern);
          if (!tbl_tok.empty()) {
            has_tablejump_label[b] = true;
            tablejump_label_tokens.insert(tbl_tok);
            size_t obs_k = 0;
            if (ParseCanonicalLabelToken(tbl_tok, &obs_k)) {
              record_anchor(AnchorKey{b, AnchorSlot::kTableJumpAfterBlock}, obs_k);
            }
          }
          for (size_t t : blk.addr_vec_targets) {
            block_needs_label[t] = true;
          }
        } else {
          std::vector<std::string> refs;
          CollectLabelAndCodeLabelTokens(last_pn.pattern, &refs);
          if (!refs.empty() && !blk.successors.empty()) {
            size_t target_b = blk.successors[0];
            if (blk.successors.size() >= 2 && blk.successors[0] == b + 1) {
              target_b = blk.successors[1];
            }
            block_needs_label[target_b] = true;
            token_to_block.try_emplace(refs[0], target_b);
            size_t obs_k = 0;
            if (ParseCanonicalLabelToken(refs[0], &obs_k)) {
              record_anchor(AnchorKey{target_b, AnchorSlot::kBlockHead}, obs_k);
            }
          }
        }
      }
    }
    for (size_t s : blk.successors) {
      if (s != b + 1 || ends_with_uncond) {
        block_needs_label[s] = true;
      }
    }
    const bool synthesized_uncond = !ends_with_uncond && !emitted_any_jump &&
                                    blk.successors.size() == 1 && blk.successors[0] != b + 1 &&
                                    block_needs_label[blk.successors[0]];
    emits_trailing_barrier[b] = ends_with_uncond || synthesized_uncond || blk.has_trailing_barrier;
  }

  // Pass 2: non-jump `(label_ref L<k>)` and `REG_LABEL (code_label L<k>)` anchors
  // (`gcc_context.cc:3118-3145`).
  for (size_t b = 0; b < n_blocks; ++b) {
    const RtlBasicBlock& blk = cfg.rpo_blocks[b];
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      if (parsed.is_note_blocks[b][i]) {
        continue;
      }
      const RtlPatternAndNotes& pn = parsed.parsed_blocks[b][i];
      if (i + 1 == blk.instructions.size() && blk.successors.empty() &&
          IsJumpPatternAst(pn.pattern)) {
        continue;
      }
      auto process_token = [&](const std::string& tok, bool is_reg_label) {
        if (tablejump_label_tokens.contains(tok)) {
          return;
        }
        if (auto it = token_to_block.find(tok); it != token_to_block.end()) {
          if (is_reg_label) {
            reg_label_target_blocks.insert(it->second);
          }
          size_t obs_k = 0;
          if (ParseCanonicalLabelToken(tok, &obs_k)) {
            record_anchor(AnchorKey{it->second, AnchorSlot::kBlockHead}, obs_k);
          }
          return;
        }
        std::string_view num_part = tok;
        if (!num_part.empty() && num_part[0] == 'L') {
          num_part.remove_prefix(1);
        }
        size_t idx = 0;
        if (absl::SimpleAtoi(num_part, &idx) && idx < n_blocks) {
          const bool shifted_unlabeled = (idx + 1 < n_blocks && !block_needs_label[idx]);
          const size_t target_b = shifted_unlabeled ? (idx + 1) : idx;
          if (shifted_unlabeled) {
            protected_unlabeled_indices.insert(idx);
          }
          block_needs_label[target_b] = true;
          token_to_block.try_emplace(tok, target_b);
          if (is_reg_label) {
            reg_label_target_blocks.insert(target_b);
          }
          size_t obs_k = 0;
          if (ParseCanonicalLabelToken(tok, &obs_k)) {
            record_anchor(AnchorKey{target_b, AnchorSlot::kBlockHead}, obs_k);
          }
        }
      };

      std::vector<std::string> pat_refs;
      CollectLabelAndCodeLabelTokens(pn.pattern, &pat_refs);
      for (const std::string& tok : pat_refs) {
        process_token(tok, /*is_reg_label=*/false);
      }
      for (const RtlRegNote& note : pn.reg_notes) {
        std::vector<std::string> note_refs;
        CollectLabelAndCodeLabelTokens(note.datum, &note_refs);
        const bool is_rl = (note.kind == RtlMachineMode::kRegLabel);
        for (const std::string& tok : note_refs) {
          process_token(tok, is_rl);
        }
      }
    }
  }

  if (result.has_conflicting_anchors || anchors.empty()) {
    return result;
  }

  std::vector<bool> emits_label(n_blocks, false);
  for (size_t b = 0; b < n_blocks; ++b) {
    emits_label[b] = block_needs_label[b] || cfg.rpo_blocks[b].has_unreachable_entry_label;
  }

  // Compute `-O1+` reachability seeded from `{0}` U `reg_label_target_blocks`
  // (`flow.c:426-427, 477-481, 499-501`).
  std::vector<bool> reachable(n_blocks, false);
  if (opt_level > 0 && n_blocks > 0) {
    std::queue<size_t> q;
    auto mark_live = [&](size_t b) {
      if (b < n_blocks && !reachable[b]) {
        reachable[b] = true;
        q.push(b);
      }
    };
    mark_live(0);
    for (size_t rl_b : reg_label_target_blocks) {
      mark_live(rl_b);
    }
    while (!q.empty()) {
      const size_t b = q.front();
      q.pop();
      for (size_t s : cfg.rpo_blocks[b].successors) {
        mark_live(s);
      }
      for (size_t t : cfg.rpo_blocks[b].addr_vec_targets) {
        mark_live(t);
      }
      if (!emits_trailing_barrier[b] && b + 1 < n_blocks) {
        mark_live(b + 1);
      }
    }
  }

  // Precompute cumulative emitted-label counts before each anchor slot.
  std::vector<size_t> cur_before_head(n_blocks, 0);
  std::vector<size_t> cur_before_tbl(n_blocks, 0);
  size_t running_lbl = 0;
  for (size_t b = 0; b < n_blocks; ++b) {
    cur_before_head[b] = running_lbl;
    if (emits_label[b]) {
      ++running_lbl;
    }
    cur_before_tbl[b] = running_lbl;
    if (has_tablejump_label[b]) {
      ++running_lbl;
    }
  }

  // Partition anchors starting from pre-block-0 sentinel so B0 is included in `[0, first_anchor)`.
  bool has_prev = false;
  size_t prev_b = 0;
  size_t prev_obs = 0;
  size_t prev_cur = 0;
  for (const auto& [key, cur_obs] : anchors) {
    const size_t cur_c = (key.slot == AnchorSlot::kBlockHead) ? cur_before_head[key.block_idx]
                                                              : cur_before_tbl[key.block_idx];
    const int64_t seg_deficit_signed =
        (static_cast<int64_t>(cur_obs) - static_cast<int64_t>(prev_obs)) -
        (static_cast<int64_t>(cur_c) - static_cast<int64_t>(prev_cur));

    const size_t lo = has_prev ? (prev_b + 1) : 0;
    const bool has_window = (key.slot == AnchorSlot::kTableJumpAfterBlock)
                                ? (lo <= key.block_idx)
                                : (key.block_idx > 0 && lo < key.block_idx);
    const size_t hi = (key.slot == AnchorSlot::kTableJumpAfterBlock)
                          ? key.block_idx
                          : (key.block_idx > 0 ? key.block_idx - 1 : 0);

    has_prev = true;
    prev_b = key.block_idx;
    prev_obs = cur_obs;
    prev_cur = cur_c;

    if (seg_deficit_signed == 0) {
      continue;
    }
    if (seg_deficit_signed < 0) {
      result.has_unsolvable_deficit = true;
      continue;
    }

    const size_t deficit = static_cast<size_t>(seg_deficit_signed);
    std::vector<size_t> eligible;
    if (has_window) {
      for (size_t u = lo; u <= hi; ++u) {
        if (emits_label[u] || protected_unlabeled_indices.contains(u)) {
          continue;
        }
        // Exclude `u > 0` preceded by an empty label-only block with no trailing barrier
        // (avoids consecutive-`CODE_LABEL` coalescing in `gcc_context.cc:3755-3777`).
        if (u > 0 && cfg.rpo_blocks[u - 1].instructions.empty() && emits_label[u - 1] &&
            !emits_trailing_barrier[u - 1]) {
          continue;
        }
        if (opt_level > 0) {
          if (!reachable[u]) {
            continue;
          }
          if (is_note_only[u] && u > 0 && emits_trailing_barrier[u - 1]) {
            continue;
          }
        }
        eligible.push_back(u);
      }
    }

    if (eligible.size() < deficit) {
      result.has_unsolvable_deficit = true;
      continue;
    }

    const size_t min_u = eligible.front();
    const size_t max_u = eligible.back();
    auto rank_tier = [&](size_t u) -> int {
      if (u > 0 && ends_with_cond_jump[u - 1]) return 0;
      if (u > 0 && emits_trailing_barrier[u - 1]) return 1;
      if (u == 0) return 2;
      return 3;
    };
    std::sort(eligible.begin(), eligible.end(), [&](size_t a, size_t b) {
      const int ta = rank_tier(a);
      const int tb = rank_tier(b);
      return (ta != tb) ? (ta < tb) : (a < b);
    });

    result.segments.push_back(LabelDeficitSegment{
        .anchor = key,
        .deficit = deficit,
        .eligible_ranked = std::move(eligible),
        .scope_min_block = (min_u > 0) ? (min_u - 1) : 0,
        .scope_max_block = max_u,
    });
  }
  return result;
}

void EnumerateRankedSubsetsDfs(const std::vector<size_t>& eligible, size_t k, size_t start_idx,
                               size_t max_subsets, std::vector<size_t>* current,
                               std::vector<std::vector<size_t>>* out) {
  if (out->size() >= max_subsets) {
    return;
  }
  if (current->size() == k) {
    out->push_back(*current);
    return;
  }
  const size_t need = k - current->size();
  for (size_t i = start_idx; i + need <= eligible.size() && out->size() < max_subsets; ++i) {
    current->push_back(eligible[i]);
    EnumerateRankedSubsetsDfs(eligible, k, i + 1, max_subsets, current, out);
    current->pop_back();
  }
}

RtlControlFlowGraph PrepareCanonicalBasePreCfg(const RtlControlFlowGraph& flow_cfg_x,
                                               const ParsedFindBasicBlocksCfg& parsed,
                                               const CompilationProfile& profile,
                                               LabelDeficitAnalysis* out_analysis) {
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
  LabelDeficitAnalysis analysis = AnalyzeLabelDeficitSegments(cand_pre, parsed, flags.opt_level);
  if (!analysis.has_conflicting_anchors) {
    for (const LabelDeficitSegment& seg : analysis.segments) {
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
  const RtlControlFlowGraph cand_pre =
      PrepareCanonicalBasePreCfg(flow_cfg_x, *parsed_or, profile, nullptr);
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

StageStepOutput InvertFindBasicBlocksWithChoices(const RtlControlFlowGraph& flow_cfg_x,
                                                 const CompilationProfile& profile,
                                                 const StageAssignments& assignments,
                                                 const StageGuidance& guidance) {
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

  LabelDeficitAnalysis analysis;
  const RtlControlFlowGraph base_pre =
      PrepareCanonicalBasePreCfg(flow_cfg_x, *parsed_or, profile, &analysis);
  const flow_model::FindBasicBlocksReplayResult base_replay =
      flow_model::VerifyFindBasicBlocksReplay(base_pre, flow_cfg_x, profile);
  if (!base_replay.exact_rtl_match) {
    out.ok = false;
    out.output_block_to_input_blocks = MakeIdentityBlockProvenance(flow_cfg_x.rpo_blocks.size());
    out.conflict = BuildFindBasicBlocksConflictWitness(flow_cfg_x, base_replay);
    return out;
  }

  // Enumerate bounded, segment-scoped `kPlaceUnreferencedBlockLabel` choices ONLY
  // for ambiguous deficit segments (`eligible.size() > deficit`), starting each
  // per-segment trial from `base_pre` with all other segments' canonical `alt == 0`
  // placements intact.
  RtlControlFlowGraph cand_pre = base_pre;
  bool any_nonzero_assignment = false;

  if (!analysis.has_conflicting_anchors) {
    for (const LabelDeficitSegment& seg : analysis.segments) {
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
      if (suppressed) {
        continue;
      }

      std::vector<std::vector<size_t>> raw_subsets;
      std::vector<size_t> cur_subset;
      EnumerateRankedSubsetsDfs(seg.eligible_ranked, seg.deficit, /*start_idx=*/0,
                                kMaxCandidateSubsetTrials, &cur_subset, &raw_subsets);
      std::vector<std::vector<size_t>> verified_subsets;
      for (const std::vector<size_t>& subset : raw_subsets) {
        if (verified_subsets.size() >= kMaxLabelPlacementAlternatives) {
          break;
        }
        RtlControlFlowGraph trial = base_pre;
        for (size_t i = 0; i < seg.deficit; ++i) {
          trial.rpo_blocks[seg.eligible_ranked[i]].has_label = false;
        }
        for (size_t u : subset) {
          trial.rpo_blocks[u].has_label = true;
        }
        if (flow_model::VerifyFindBasicBlocksReplay(trial, flow_cfg_x, profile).exact_rtl_match) {
          verified_subsets.push_back(subset);
        }
      }
      if (verified_subsets.size() < 2) {
        continue;
      }

      const uint64_t choice_id =
          MakeFindBasicBlocksChoiceId(seg.anchor.block_idx, seg.anchor.slot,
                                      FindBasicBlocksChoiceKind::kPlaceUnreferencedBlockLabel);
      ChoicePoint cp;
      cp.stage = PipelineStage::kStage8Flow;
      cp.choice_id = choice_id;
      cp.scope = std::move(scope);
      cp.num_alternatives = verified_subsets.size();
      cp.debug_label =
          absl::StrFormat("place_unreferenced_label_seg_b%zu_s%u_d%zu", seg.anchor.block_idx,
                          static_cast<unsigned>(seg.anchor.slot), seg.deficit);
      out.choice_points.push_back(std::move(cp));

      const size_t alt =
          std::min(LookupChoiceAssignment(assignments, choice_id), verified_subsets.size() - 1);
      if (alt > 0) {
        any_nonzero_assignment = true;
        for (size_t i = 0; i < seg.deficit; ++i) {
          cand_pre.rpo_blocks[seg.eligible_ranked[i]].has_label = false;
        }
        for (size_t u : verified_subsets[alt]) {
          cand_pre.rpo_blocks[u].has_label = true;
        }
      }
    }
  }

  PopulateIdentityInsnProvenance(cand_pre, &out);

  // Re-verify assembled `cand_pre` whenever any non-zero assignment is active
  // (guards against multi-segment interactions).
  if (any_nonzero_assignment) {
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
