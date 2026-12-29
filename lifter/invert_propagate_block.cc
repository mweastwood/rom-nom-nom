#include "lifter/invert_propagate_block.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "core/compiler_flags.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "lifter/flow_model.h"
#include "lifter/hard_reg_dataflow.h"
#include "lifter/mips_reg_alloc_common.h"
#include "lifter/pipeline_search.h"
#include "lifter/rtl_cfg_utils.h"

namespace rom_nom_nom::lifter {
namespace {

constexpr int kMipsArgPointerRegno = 0;
constexpr int kMipsStackPointerRegno = 29;
constexpr int kMipsFramePointerRegno = 30;

enum class PropagateChoiceKind : uint8_t {
  kRestoreWas0DeadInit = 1,
  kRestoreDeadNoConflictRetval = 2,
};

uint64_t MakePropagateChoiceId(size_t block_idx, size_t insn_idx, PropagateChoiceKind kind) {
  return (static_cast<uint64_t>(block_idx) << 32) | (static_cast<uint64_t>(insn_idx) << 8) |
         static_cast<uint64_t>(kind);
}

bool IsIntegralMachineMode(RtlMachineMode mode) {
  return mode == RtlMachineMode::kQi || mode == RtlMachineMode::kHi ||
         mode == RtlMachineMode::kSi || mode == RtlMachineMode::kDi;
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
  if (pat.op == RtlOp::kParallel) {
    for (const RtlExpr& elem : pat.children) {
      if (elem.op == RtlOp::kCall || (elem.IsSet() && elem.SetSrc().op == RtlOp::kCall)) {
        return true;
      }
    }
  }
  return false;
}

bool IsJumpPatternAst(const RtlExpr& pat) {
  if (pat.IsSet() && pat.SetDest().op == RtlOp::kPc) {
    return true;
  }
  if (pat.op == RtlOp::kReturn) {
    return true;
  }
  if (pat.op == RtlOp::kParallel) {
    for (const RtlExpr& elem : pat.children) {
      if ((elem.IsSet() && elem.SetDest().op == RtlOp::kPc) || elem.op == RtlOp::kReturn) {
        return true;
      }
    }
  }
  return false;
}

bool RegRangesOverlap(const RtlExpr& a, const RtlExpr& b, bool gp64, bool fp64) {
  if (!a.IsReg() || !b.IsReg()) {
    return false;
  }
  const int ra = a.RegNo();
  const int rb = b.RegNo();
  if (ra < 0 || rb < 0) {
    return false;
  }
  if (ra >= kMipsFirstPseudoRegister || rb >= kMipsFirstPseudoRegister) {
    return ra == rb;
  }
  const int na = MipsHardRegNregs(ra, a.mode, gp64, fp64);
  const int nb = MipsHardRegNregs(rb, b.mode, gp64, fp64);
  return ra < rb + nb && rb < ra + na;
}

bool ExprReadsReg(const RtlExpr& expr, const RtlExpr& target_reg, bool gp64, bool fp64) {
  bool found = false;
  expr.Visit([&](const RtlExpr& node) {
    if (!found && node.IsReg() && RegRangesOverlap(node, target_reg, gp64, fp64)) {
      found = true;
    }
  });
  return found;
}

// Validates the full `flow.c:438-443, 1396-1404, 1446-1454` loop-note depth
// invariant across both `find_basic_blocks` forward scanning and per-block
// `propagate_block` trailing-note forward + full backward scanning (catching
// unbalanced `NOTE_INSN_LOOP_END` / `NOTE_INSN_LOOP_BEG` at both `-O0` and `-O1+`).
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
          return absl::InvalidArgumentError(
              "Unbalanced loop notes drop propagate_block loop_depth to <= 0");
        }
      }
    }
  }
  return absl::OkStatus();
}

struct ParsedFlowCfg {
  std::vector<std::vector<RtlPatternAndNotes>> parsed_blocks;
  std::vector<std::vector<bool>> is_note_blocks;
  std::vector<std::vector<std::optional<RtlLoopNoteKind>>> loop_notes;
};

absl::StatusOr<ParsedFlowCfg> ValidatePropagateBlockInputCfg(const RtlControlFlowGraph& cfg) {
  if (!IsValidCfg(cfg, CfgEmptyBlockPolicy::kAllowAnyEmptyBlock)) {
    return absl::InvalidArgumentError(
        "Invalid input CFG for InvertPropagateBlock (empty, 0-insn, out-of-range edge, or "
        "malformed RTL S-expression)");
  }

  const size_t n_blocks = cfg.rpo_blocks.size();
  ParsedFlowCfg out;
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

flow_model::FlowDispatchMode PairedDispatchMode(flow_model::FlowDispatchMode mode) {
  return (mode == flow_model::FlowDispatchMode::kGranularPropagateBlock)
             ? flow_model::FlowDispatchMode::kGccLifeAnalysis
             : flow_model::FlowDispatchMode::kGranularPropagateBlock;
}

// Verifies `candidate_pre` against `expected_flow` under `mode` (and its paired
// mode when `require_both_dispatch_modes` is true). Returns the first failing
// replay result, or the primary replay result when all required modes match.
flow_model::FlowReplayResult VerifyRequiredDispatchModes(
    const RtlControlFlowGraph& candidate_pre, const RtlControlFlowGraph& expected_flow,
    const CompilationProfile& profile, flow_model::FlowDispatchMode mode,
    bool require_both_dispatch_modes, flow_model::FlowDispatchMode* failing_mode) {
  flow_model::FlowReplayResult primary =
      flow_model::VerifyFlowReplay(candidate_pre, expected_flow, profile, mode);
  if (!primary.exact_rtl_match || !require_both_dispatch_modes) {
    if (!primary.exact_rtl_match && failing_mode != nullptr) {
      *failing_mode = mode;
    }
    return primary;
  }
  const flow_model::FlowDispatchMode other = PairedDispatchMode(mode);
  flow_model::FlowReplayResult secondary =
      flow_model::VerifyFlowReplay(candidate_pre, expected_flow, profile, other);
  if (!secondary.exact_rtl_match && failing_mode != nullptr) {
    *failing_mode = other;
  }
  return secondary;
}

// Mirrors `gcc_context.cc:3426-3449` function-wide LIFO `open_libcalls` scan:
// returns all `(block_idx, insn_idx)` sites carrying `REG_LIBCALL` that have NO
// matching `REG_RETVAL` anywhere later in the entire function.
absl::btree_set<std::pair<size_t, size_t>> FindUnmatchedLibcallSites(const ParsedFlowCfg& parsed) {
  std::vector<std::pair<size_t, size_t>> open_libcalls;
  for (size_t b = 0; b < parsed.parsed_blocks.size(); ++b) {
    for (size_t k = 0; k < parsed.parsed_blocks[b].size(); ++k) {
      if (parsed.is_note_blocks[b][k]) {
        continue;
      }
      for (const RtlRegNote& note : parsed.parsed_blocks[b][k].reg_notes) {
        if (note.list_op != RtlOp::kInsnList) {
          continue;
        }
        if (note.kind == RtlMachineMode::kRegLibcall) {
          open_libcalls.emplace_back(b, k);
        } else if (note.kind == RtlMachineMode::kRegRetval) {
          if (!open_libcalls.empty()) {
            open_libcalls.pop_back();
          }
        }
      }
    }
  }
  absl::btree_set<std::pair<size_t, size_t>> unmatched;
  for (const auto& site : open_libcalls) {
    unmatched.insert(site);
  }
  return unmatched;
}

struct BlockInsertionOption {
  uint64_t choice_id = 0;
  size_t block_idx = 0;
  size_t witness_insn_idx = 0;
  PropagateChoiceKind kind = PropagateChoiceKind::kRestoreWas0DeadInit;
  std::string inserted_pattern;
  std::string debug_label;
};

// Enumerates genuine, structurally witnessed, locally verified 1-block choices
// (`kRestoreWas0DeadInit` and `kRestoreDeadNoConflictRetval`).
std::vector<BlockInsertionOption> EnumerateWitnessedChoices(
    const RtlControlFlowGraph& flow_cfg_x, const RtlControlFlowGraph& base_pre,
    const ParsedFlowCfg& parsed, const CompilationProfile& profile, const StageGuidance& guidance,
    flow_model::FlowDispatchMode mode, bool require_both_dispatch_modes) {
  std::vector<BlockInsertionOption> options;
  const ParsedCompilerFlags flags = ParseCompilationProfileFlags(profile);
  if (flags.opt_level <= 0) {
    return options;
  }

  bool gp64 = false;
  bool fp64 = false;
  DetectMipsRegisterWidthFlags(flow_cfg_x, &profile, &gp64, &fp64);
  const absl::btree_set<std::pair<size_t, size_t>> unmatched_libcalls =
      FindUnmatchedLibcallSites(parsed);

  auto insert_and_verify = [&](size_t b, size_t insert_pos, const std::string& pat) -> bool {
    RtlControlFlowGraph trial = base_pre;
    RtlBasicBlock& blk = trial.rpo_blocks[b];
    RtlInsn insn;
    insn.canonical_pattern = pat;
    blk.instructions.insert(blk.instructions.begin() + static_cast<ptrdiff_t>(insert_pos), pat);
    if (blk.rtl_insns.size() + 1 == blk.instructions.size()) {
      blk.rtl_insns.insert(blk.rtl_insns.begin() + static_cast<ptrdiff_t>(insert_pos),
                           std::move(insn));
    }
    const flow_model::FlowReplayResult replay = VerifyRequiredDispatchModes(
        trial, flow_cfg_x, profile, mode, require_both_dispatch_modes, nullptr);
    return replay.exact_rtl_match;
  };

  for (size_t b = 0; b < flow_cfg_x.rpo_blocks.size(); ++b) {
    if (guidance.suppress_choice_blocks.contains(b)) {
      continue;
    }
    const auto& pn_vec = parsed.parsed_blocks[b];
    for (size_t k = 0; k < pn_vec.size(); ++k) {
      if (parsed.is_note_blocks[b][k]) {
        continue;
      }
      const RtlPatternAndNotes& pn = pn_vec[k];
      if (pn.has_explicit_call_fusage || IsCallPatternAst(pn.pattern)) {
        continue;
      }

      // 1) `kRestoreWas0DeadInit`: `(set dst_reg src)` carrying `REG_WAS_0`.
      if (pn.pattern.IsSet()) {
        const RtlExpr& dst = pn.pattern.SetDest();
        const RtlExpr& src = pn.pattern.SetSrc();
        const bool has_was_0 =
            std::any_of(pn.reg_notes.begin(), pn.reg_notes.end(),
                        [](const RtlRegNote& n) { return n.kind == RtlMachineMode::kRegWas0; });
        if (has_was_0 && dst.IsReg() && IsIntegralMachineMode(dst.mode) &&
            dst.RegNo() != kMipsArgPointerRegno && dst.RegNo() != kMipsStackPointerRegno &&
            dst.RegNo() != kMipsFramePointerRegno && !ExprReadsReg(src, dst, gp64, fp64)) {
          bool prev_already_zero_init = false;
          for (size_t prev = k; prev > 0; --prev) {
            if (parsed.is_note_blocks[b][prev - 1]) {
              continue;
            }
            const RtlExpr& prev_pat = pn_vec[prev - 1].pattern;
            if (prev_pat.IsSet() && prev_pat.SetDest().IsReg() &&
                prev_pat.SetDest().RegNo() == dst.RegNo() && prev_pat.SetSrc().IsConstInt() &&
                prev_pat.SetSrc().int_val == 0) {
              prev_already_zero_init = true;
            }
            break;
          }
          if (!prev_already_zero_init) {
            RtlPatternAndNotes init_pn;
            init_pn.pattern = RtlExpr::MakeSet(dst, RtlExpr::MakeConstInt(0));
            const std::string init_pat =
                CanonicalizeRtlPattern(FormatInsnWithoutCallFusage(init_pn));
            if (insert_and_verify(b, k, init_pat)) {
              options.push_back(BlockInsertionOption{
                  .choice_id =
                      MakePropagateChoiceId(b, k, PropagateChoiceKind::kRestoreWas0DeadInit),
                  .block_idx = b,
                  .witness_insn_idx = k,
                  .kind = PropagateChoiceKind::kRestoreWas0DeadInit,
                  .inserted_pattern = init_pat,
                  .debug_label =
                      absl::StrFormat("restore_was0_dead_init_b%zu_i%zu_r%d", b, k, dst.RegNo()),
              });
            }
          }
        }
      }

      // 2) `kRestoreDeadNoConflictRetval`: standalone `(clobber (reg:M P))` with
      //    unmatched function-wide `REG_LIBCALL` + `(REG_UNUSED (reg:M P))`.
      if (unmatched_libcalls.contains({b, k}) && pn.pattern.op == RtlOp::kClobber &&
          pn.pattern.children.size() == 1 && pn.pattern.children[0].IsReg()) {
        const RtlExpr& clobber_reg = pn.pattern.children[0];
        if (clobber_reg.RegNo() >= kMipsFirstPseudoRegister) {
          const bool has_unused_for_reg =
              std::any_of(pn.reg_notes.begin(), pn.reg_notes.end(), [&](const RtlRegNote& n) {
                return n.kind == RtlMachineMode::kRegUnused && n.datum.IsReg() &&
                       n.datum.RegNo() == clobber_reg.RegNo();
              });
          if (has_unused_for_reg) {
            RtlPatternAndNotes retval_pn;
            retval_pn.pattern = RtlExpr::MakeSet(clobber_reg, clobber_reg);
            retval_pn.reg_notes.push_back(RtlRegNote{
                .kind = RtlMachineMode::kRegRetval,
                .list_op = RtlOp::kInsnList,
                .insn_id = -1,
            });
            const std::string retval_pat =
                CanonicalizeRtlPattern(FormatInsnWithoutCallFusage(retval_pn));
            if (insert_and_verify(b, k + 1, retval_pat)) {
              options.push_back(BlockInsertionOption{
                  .choice_id = MakePropagateChoiceId(
                      b, k, PropagateChoiceKind::kRestoreDeadNoConflictRetval),
                  .block_idx = b,
                  .witness_insn_idx = k,
                  .kind = PropagateChoiceKind::kRestoreDeadNoConflictRetval,
                  .inserted_pattern = retval_pat,
                  .debug_label = absl::StrFormat("restore_dead_no_conflict_retval_b%zu_i%zu_r%d", b,
                                                 k, clobber_reg.RegNo()),
              });
            }
          }
        }
      }
    }
  }
  return options;
}

void CollectPseudosInExpr(const RtlExpr& expr, absl::btree_set<int>* out) {
  expr.Visit([out](const RtlExpr& node) {
    if (node.IsReg() && node.RegNo() >= kMipsFirstPseudoRegister) {
      out->insert(node.RegNo());
    }
  });
}

void CollectLivenessNotePseudos(const RtlPatternAndNotes& pn, absl::btree_map<int, int>* counts) {
  for (const RtlRegNote& note : pn.reg_notes) {
    if ((note.kind == RtlMachineMode::kRegDead || note.kind == RtlMachineMode::kRegUnused) &&
        note.datum.IsReg() && note.datum.RegNo() >= kMipsFirstPseudoRegister) {
      (*counts)[note.datum.RegNo()] += 1;
    }
  }
}

// Populates `blamed_pseudos` strictly for cross-block mismatched pseudos in
// `first_bad` (never blaming purely block-local pseudos).
void CollectCrossBlockBlamedPseudos(const RtlControlFlowGraph& flow_cfg_x,
                                    const RtlControlFlowGraph& candidate_pre,
                                    const CompilationProfile& profile,
                                    flow_model::FlowDispatchMode failing_mode, size_t first_bad,
                                    const flow_model::FlowReplayResult& replay,
                                    const std::vector<std::optional<size_t>>* insn_to_input,
                                    absl::btree_set<int>* blamed_pseudos) {
  absl::btree_set<int> local_mismatched_pseudos;
  absl::btree_set<size_t> deleted_cand_indices;
  auto record_dead_reg_dest = [&](const RtlExpr& elem) {
    if (!elem.IsSet()) {
      return;
    }
    const RtlExpr* dst = &elem.SetDest();
    while ((dst->op == RtlOp::kSubreg || dst->op == RtlOp::kStrictLowPart ||
            dst->op == RtlOp::kZeroExtract || dst->op == RtlOp::kSignExtract) &&
           !dst->children.empty()) {
      dst = &dst->children[0];
    }
    if (dst->IsReg() && dst->RegNo() >= kMipsFirstPseudoRegister) {
      local_mismatched_pseudos.insert(dst->RegNo());
    }
  };
  for (const flow_model::DeletedInsnEvent& ev : replay.deleted_insns) {
    if (ev.block_idx != first_bad) {
      continue;
    }
    deleted_cand_indices.insert(ev.insn_idx);
    if (ev.reason == flow_model::DeletedInsnReason::kDeadRegStore &&
        ev.block_idx < candidate_pre.rpo_blocks.size() &&
        ev.insn_idx < candidate_pre.rpo_blocks[ev.block_idx].instructions.size()) {
      auto pn =
          ParsePatternAndNotes(candidate_pre.rpo_blocks[ev.block_idx].instructions[ev.insn_idx]);
      if (pn.ok()) {
        if (pn->pattern.IsParallel()) {
          for (const RtlExpr& elem : pn->pattern.children) {
            record_dead_reg_dest(elem);
          }
        } else {
          record_dead_reg_dest(pn->pattern);
        }
      }
    }
  }

  auto replayed_or = flow_model::RunFlowPass(candidate_pre, profile, failing_mode);
  if (replayed_or.ok() && first_bad < flow_cfg_x.rpo_blocks.size() &&
      first_bad < candidate_pre.rpo_blocks.size() &&
      first_bad < replayed_or->post_cfg.rpo_blocks.size()) {
    const auto& cand_insns = candidate_pre.rpo_blocks[first_bad].instructions;
    const auto& exp_insns = flow_cfg_x.rpo_blocks[first_bad].instructions;
    const auto& act_insns = replayed_or->post_cfg.rpo_blocks[first_bad].instructions;
    const bool has_map = (insn_to_input != nullptr && insn_to_input->size() == cand_insns.size());
    // Align surviving instructions in `candidate_pre` coordinate space, skipping
    // indices deleted during replay (and mapping back via `insn_to_input` when
    // `alt == 1` choice insertions are present) so neither dead-store deletions
    // nor choice insertions shift-misalign subsequent insns.
    size_t act_i = 0;
    for (size_t cand_i = 0; cand_i < cand_insns.size(); ++cand_i) {
      if (deleted_cand_indices.contains(cand_i)) {
        continue;
      }
      if (act_i >= act_insns.size()) {
        break;
      }
      const std::string& act_s = act_insns[act_i++];
      const std::optional<size_t> exp_i = has_map ? (*insn_to_input)[cand_i] : cand_i;
      if (!exp_i.has_value() || *exp_i >= exp_insns.size()) {
        continue;
      }
      const std::string& exp_s = exp_insns[*exp_i];
      if (exp_s == act_s) {
        continue;
      }
      auto exp_pn = ParsePatternAndNotes(exp_s);
      auto act_pn = ParsePatternAndNotes(act_s);
      if (!exp_pn.ok() || !act_pn.ok()) {
        continue;
      }
      absl::btree_map<int, int> exp_counts;
      absl::btree_map<int, int> act_counts;
      CollectLivenessNotePseudos(*exp_pn, &exp_counts);
      CollectLivenessNotePseudos(*act_pn, &act_counts);
      for (const auto& [r, cnt] : exp_counts) {
        if (act_counts[r] != cnt) {
          local_mismatched_pseudos.insert(r);
        }
      }
      for (const auto& [r, cnt] : act_counts) {
        if (exp_counts[r] != cnt) {
          local_mismatched_pseudos.insert(r);
        }
      }
    }
  }

  if (local_mismatched_pseudos.empty()) {
    return;
  }

  // Keep ONLY pseudos that are referenced in at least one other block `b != first_bad`.
  absl::btree_set<int> other_block_pseudos;
  for (size_t b = 0; b < flow_cfg_x.rpo_blocks.size(); ++b) {
    if (b == first_bad) {
      continue;
    }
    for (const std::string& pat : flow_cfg_x.rpo_blocks[b].instructions) {
      auto pn = ParsePatternAndNotes(pat);
      if (!pn.ok()) {
        continue;
      }
      CollectPseudosInExpr(pn->pattern, &other_block_pseudos);
      for (const RtlRegNote& note : pn->reg_notes) {
        CollectPseudosInExpr(note.datum, &other_block_pseudos);
      }
    }
  }
  for (int p : local_mismatched_pseudos) {
    if (other_block_pseudos.contains(p)) {
      blamed_pseudos->insert(p);
    }
  }
}

ConflictWitness BuildFlowConflictWitness(
    const RtlControlFlowGraph& flow_cfg_x, const RtlControlFlowGraph& candidate_pre,
    const CompilationProfile& profile, flow_model::FlowDispatchMode failing_mode,
    const flow_model::FlowReplayResult& replay,
    const std::vector<std::vector<std::optional<size_t>>>* output_insn_to_input_insn = nullptr) {
  ConflictWitness w;
  w.failing_stage = PipelineStage::kStage8Flow;
  if (!replay.mismatched_blocks.empty()) {
    const size_t first_bad = *replay.mismatched_blocks.begin();
    w.blamed_blocks.insert(first_bad);
    w.reason = absl::StrCat("flow_model replay mismatch in block ", first_bad, ": ",
                            replay.first_diff_detail);
    if (auto it = replay.preferred_block_dead_note_orders.find(first_bad);
        it != replay.preferred_block_dead_note_orders.end() && !it->second.empty()) {
      w.preferred_block_dead_note_orders[first_bad] = it->second;
    }
    const std::vector<std::optional<size_t>>* block_insn_map =
        (output_insn_to_input_insn != nullptr && first_bad < output_insn_to_input_insn->size())
            ? &(*output_insn_to_input_insn)[first_bad]
            : nullptr;
    CollectCrossBlockBlamedPseudos(flow_cfg_x, candidate_pre, profile, failing_mode, first_bad,
                                   replay, block_insn_map, &w.blamed_pseudos);
  } else {
    w.is_global_conflict = true;
    if (!flow_cfg_x.rpo_blocks.empty()) {
      w.blamed_blocks.insert(0);
    }
    w.reason = absl::StrCat("flow_model replay mismatch: ", replay.first_diff_detail);
  }
  return w;
}

constexpr size_t kMaxLabelDeficitFallbackTrials = 32;

// Strips `flow`-generated notes & sideband, restores implicit unreferenced
// `CODE_LABEL`s omitted by `BuildCanonicalCfgFromFlatRtlItems` on `pass == kFlow`
// (`core/rtl_sexpr_utils.cc:1076-1078`), and (when `restore_label_deficits` is
// true) restores sequential `L<k>` label-index deficits with ranked-subset
// fallback if canonical `S0` breaks `flow.c:1395` `last_mem_set` tracking.
RtlControlFlowGraph PrepareCanonicalPreFlowCfgAndVerify(
    const RtlControlFlowGraph& flow_cfg_x, const CompilationProfile& profile,
    flow_model::FlowDispatchMode mode, bool require_both_dispatch_modes,
    bool restore_label_deficits, flow_model::FlowReplayResult* out_replay,
    flow_model::FlowDispatchMode* out_failing_mode) {
  RtlControlFlowGraph cand_pre = flow_model::StripFlowNotesAndSideband(flow_cfg_x);
  RestoreImplicitUnreferencedBlockLabels(&cand_pre, /*include_unreachable_blocks=*/false);

  flow_model::LabelDeficitAnalysis deficit_analysis;
  if (restore_label_deficits) {
    const ParsedCompilerFlags flags = ParseCompilationProfileFlags(profile);
    deficit_analysis = flow_model::AnalyzeLabelDeficitSegments(cand_pre, flags.opt_level);
    if (!deficit_analysis.has_conflicting_anchors) {
      for (const flow_model::LabelDeficitSegment& seg : deficit_analysis.segments) {
        for (size_t i = 0; i < seg.deficit && i < seg.eligible_ranked.size(); ++i) {
          cand_pre.rpo_blocks[seg.eligible_ranked[i]].has_label = true;
        }
      }
    }
  }

  *out_failing_mode = mode;
  *out_replay = VerifyRequiredDispatchModes(cand_pre, flow_cfg_x, profile, mode,
                                            require_both_dispatch_modes, out_failing_mode);
  if (out_replay->exact_rtl_match || !restore_label_deficits ||
      deficit_analysis.has_conflicting_anchors || deficit_analysis.segments.empty()) {
    return cand_pre;
  }

  // Fallback when canonical `S0` splits a `last_mem_set` block (`flow.c:1395`):
  // try ranked subsets per ambiguous segment, promoting any subset that passes
  // exact replay or strictly eliminates mismatches inside that segment's scope.
  auto count_scope_mismatches = [](const absl::btree_set<size_t>& bad_blocks,
                                   const flow_model::LabelDeficitSegment& seg) -> size_t {
    size_t count = 0;
    for (size_t b : bad_blocks) {
      if (b >= seg.scope_min_block && b <= seg.scope_max_block) {
        ++count;
      }
    }
    return count;
  };

  for (const flow_model::LabelDeficitSegment& seg : deficit_analysis.segments) {
    if (seg.eligible_ranked.size() <= seg.deficit) {
      continue;
    }
    const std::vector<std::vector<size_t>> subsets = flow_model::EnumerateRankedLabelDeficitSubsets(
        seg.eligible_ranked, seg.deficit, kMaxLabelDeficitFallbackTrials);
    const size_t cur_scope_bad = count_scope_mismatches(out_replay->mismatched_blocks, seg);
    const size_t cur_total_bad = out_replay->mismatched_blocks.size();
    for (size_t s_idx = 1; s_idx < subsets.size(); ++s_idx) {
      RtlControlFlowGraph trial = cand_pre;
      for (size_t i = 0; i < seg.deficit; ++i) {
        trial.rpo_blocks[seg.eligible_ranked[i]].has_label = false;
      }
      for (size_t u : subsets[s_idx]) {
        trial.rpo_blocks[u].has_label = true;
      }
      flow_model::FlowDispatchMode trial_fail_mode = mode;
      flow_model::FlowReplayResult trial_replay = VerifyRequiredDispatchModes(
          trial, flow_cfg_x, profile, mode, require_both_dispatch_modes, &trial_fail_mode);
      if (trial_replay.exact_rtl_match) {
        *out_replay = std::move(trial_replay);
        *out_failing_mode = trial_fail_mode;
        return trial;
      }
      if (cur_scope_bad > 0 && count_scope_mismatches(trial_replay.mismatched_blocks, seg) == 0 &&
          trial_replay.mismatched_blocks.size() < cur_total_bad) {
        cand_pre = std::move(trial);
        *out_replay = std::move(trial_replay);
        *out_failing_mode = trial_fail_mode;
        break;
      }
    }
  }
  return cand_pre;
}

}  // namespace

absl::StatusOr<RtlControlFlowGraph> InvertPropagateBlockCfg(const RtlControlFlowGraph& flow_cfg_x,
                                                            const CompilationProfile& profile,
                                                            flow_model::FlowDispatchMode mode) {
  auto parsed_or = ValidatePropagateBlockInputCfg(flow_cfg_x);
  if (!parsed_or.ok()) {
    return parsed_or.status();
  }
  flow_model::FlowReplayResult replay;
  flow_model::FlowDispatchMode failing_mode = mode;
  RtlControlFlowGraph cand_pre = PrepareCanonicalPreFlowCfgAndVerify(
      flow_cfg_x, profile, mode, /*require_both_dispatch_modes=*/false,
      /*restore_label_deficits=*/true, &replay, &failing_mode);
  if (!replay.exact_rtl_match) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Input CFG is not in the image of propagate_block: ", replay.first_diff_detail));
  }
  return cand_pre;
}

RtlControlFlowGraph InvertPropagateBlock(const RtlControlFlowGraph& flow_cfg_x,
                                         const CompilationProfile& profile) {
  auto res = InvertPropagateBlockCfg(flow_cfg_x, profile,
                                     flow_model::FlowDispatchMode::kGranularPropagateBlock);
  if (res.ok()) {
    return std::move(*res);
  }
  auto life_res =
      InvertPropagateBlockCfg(flow_cfg_x, profile, flow_model::FlowDispatchMode::kGccLifeAnalysis);
  return life_res.ok() ? std::move(*life_res) : RtlControlFlowGraph{};
}

StageStepOutput InvertPropagateBlockWithChoices(const RtlControlFlowGraph& flow_cfg_x,
                                                const CompilationProfile& profile,
                                                const StageAssignments& assignments,
                                                const StageGuidance& guidance,
                                                flow_model::FlowDispatchMode mode,
                                                bool require_both_dispatch_modes,
                                                bool restore_label_deficits) {
  StageStepOutput out;
  auto parsed_or = ValidatePropagateBlockInputCfg(flow_cfg_x);
  if (!parsed_or.ok()) {
    out.ok = false;
    out.conflict.failing_stage = PipelineStage::kStage8Flow;
    out.conflict.is_global_conflict = true;
    out.conflict.reason = std::string(parsed_or.status().message());
    return out;
  }

  const size_t n_blocks = flow_cfg_x.rpo_blocks.size();

  // Verify the canonical `alt == 0` fast path first. If the input `.05.flow`
  // is already out-of-image, emit a minimal 1-block `ConflictWitness` right away.
  flow_model::FlowReplayResult base_replay;
  flow_model::FlowDispatchMode failing_mode = mode;
  const RtlControlFlowGraph base_pre =
      PrepareCanonicalPreFlowCfgAndVerify(flow_cfg_x, profile, mode, require_both_dispatch_modes,
                                          restore_label_deficits, &base_replay, &failing_mode);
  if (!base_replay.exact_rtl_match) {
    out.ok = false;
    out.output_block_to_input_blocks = MakeIdentityBlockProvenance(n_blocks);
    out.conflict =
        BuildFlowConflictWitness(flow_cfg_x, base_pre, profile, failing_mode, base_replay);
    return out;
  }

  // Enumerate genuine, locally verified 1-block choice points.
  const std::vector<BlockInsertionOption> options = EnumerateWitnessedChoices(
      flow_cfg_x, base_pre, *parsed_or, profile, guidance, mode, require_both_dispatch_modes);

  absl::btree_map<std::pair<size_t, size_t>, std::string> active_before;
  absl::btree_map<std::pair<size_t, size_t>, std::string> active_after;
  for (const BlockInsertionOption& opt : options) {
    ChoicePoint cp;
    cp.stage = PipelineStage::kStage8Flow;
    cp.choice_id = opt.choice_id;
    cp.scope.block_indices.insert(opt.block_idx);
    cp.num_alternatives = 2;
    cp.debug_label = opt.debug_label;
    out.choice_points.push_back(std::move(cp));

    const size_t alt = std::min(LookupChoiceAssignment(assignments, opt.choice_id), size_t{1});
    if (alt == 1) {
      if (opt.kind == PropagateChoiceKind::kRestoreWas0DeadInit) {
        active_before[{opt.block_idx, opt.witness_insn_idx}] = opt.inserted_pattern;
      } else {
        active_after[{opt.block_idx, opt.witness_insn_idx}] = opt.inserted_pattern;
      }
    }
  }

  // Assemble candidate pre-flow CFG + exact local provenance maps.
  RtlControlFlowGraph cand_pre = base_pre;
  out.output_block_to_input_blocks = MakeIdentityBlockProvenance(n_blocks);
  out.output_insn_to_input_insn.resize(n_blocks);
  out.output_insn_must_precede.resize(n_blocks);

  for (size_t b = 0; b < n_blocks; ++b) {
    const RtlBasicBlock& base_blk = base_pre.rpo_blocks[b];
    const size_t orig_n = base_blk.instructions.size();
    RtlBasicBlock& out_blk = cand_pre.rpo_blocks[b];
    out_blk.instructions.clear();
    out_blk.rtl_insns.clear();
    out.output_insn_to_input_insn[b].reserve(orig_n);

    for (size_t k = 0; k < orig_n; ++k) {
      std::optional<size_t> before_idx;
      if (auto it = active_before.find({b, k}); it != active_before.end()) {
        before_idx = out_blk.instructions.size();
        out_blk.AddPatternOnly(it->second);
        out.output_insn_to_input_insn[b].push_back(std::nullopt);
      }

      const size_t witness_idx = out_blk.instructions.size();
      if (k < base_blk.rtl_insns.size()) {
        out_blk.AddInsn(base_blk.rtl_insns[k]);
      } else {
        out_blk.AddPatternOnly(base_blk.instructions[k]);
      }
      out.output_insn_to_input_insn[b].push_back(k);

      if (before_idx.has_value()) {
        out.output_insn_must_precede[b].emplace_back(*before_idx, witness_idx);
      }

      if (auto it = active_after.find({b, k}); it != active_after.end()) {
        const size_t after_idx = out_blk.instructions.size();
        out_blk.AddPatternOnly(it->second);
        out.output_insn_to_input_insn[b].push_back(std::nullopt);
        out.output_insn_must_precede[b].emplace_back(witness_idx, after_idx);
      }
    }
  }

  // Re-verify if any non-zero alternative was activated (guards against
  // interactions when multiple choices in the same block are active together).
  if (!active_before.empty() || !active_after.empty()) {
    flow_model::FlowDispatchMode active_fail_mode = mode;
    const flow_model::FlowReplayResult active_replay = VerifyRequiredDispatchModes(
        cand_pre, flow_cfg_x, profile, mode, require_both_dispatch_modes, &active_fail_mode);
    if (!active_replay.exact_rtl_match) {
      out.ok = false;
      out.conflict = BuildFlowConflictWitness(flow_cfg_x, cand_pre, profile, active_fail_mode,
                                              active_replay, &out.output_insn_to_input_insn);
      return out;
    }
  }

  out.ok = true;
  out.cfg = std::move(cand_pre);
  return out;
}

}  // namespace rom_nom_nom::lifter
