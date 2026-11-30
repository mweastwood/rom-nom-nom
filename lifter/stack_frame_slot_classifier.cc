#include "lifter/stack_frame_slot_classifier.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "lifter/rtl_cfg_utils.h"

namespace rom_nom_nom::lifter {
namespace {

constexpr int kStackPointerRegno = 29;
constexpr int kFramePointerRegno = 30;
constexpr int kFirstPseudoRegno = kMipsFirstPseudoRegister;

struct SaveWord {
  size_t save_idx = 0;
  size_t call_idx = 0;
  int save_regno = -1;
  RtlMachineMode save_mode = RtlMachineMode::kSi;
  int total_words = 1;
  int word_bit = 0;
  int word_hr = -1;
  int64_t offset = 0;
  int word_bytes = 4;
};

int ResolveEffectiveHardReg(int regno, const absl::btree_map<int, int>* reg_renumber) {
  if (regno >= 0 && regno < kFirstPseudoRegno) {
    return regno;
  }
  if (reg_renumber != nullptr && regno >= kFirstPseudoRegno) {
    if (const auto it = reg_renumber->find(regno);
        it != reg_renumber->end() && it->second >= 0 && it->second < kFirstPseudoRegno) {
      return it->second;
    }
  }
  return -1;
}

bool IsControlFlowBoundaryForCallerSave(const RtlExpr& pat) {
  if (ContainsCallInExpr(pat) || pat.op == RtlOp::kCodeLabel || pat.op == RtlOp::kBarrier ||
      pat.op == RtlOp::kReturn || pat.op == RtlOp::kAddrVec || pat.op == RtlOp::kAddrDiffVec) {
    return true;
  }
  if (pat.op == RtlOp::kSet && !pat.children.empty() && pat.children[0].op == RtlOp::kPc) {
    return true;
  }
  if (pat.op == RtlOp::kParallel) {
    for (const RtlExpr& elem : pat.children) {
      if (IsControlFlowBoundaryForCallerSave(elem)) {
        return true;
      }
    }
  }
  return false;
}

bool InsnHasOnlyOptionalRegDeadOn(const RtlPatternAndNotes& insn, int allowed_dead_regno) {
  for (const RtlRegNote& note : insn.reg_notes) {
    if (note.kind == RtlMachineMode::kRegDead && note.datum.op == RtlOp::kReg &&
        !note.datum.IsArgPointerReg() && note.datum.RegNo() == allowed_dead_regno) {
      continue;
    }
    return false;
  }
  return true;
}

bool IsUnflaggedSiHardReg(const RtlExpr& expr, int regno) {
  return expr.IsHardReg() && expr.mode == RtlMachineMode::kSi && !expr.flags.Any() &&
         expr.RegNo() == regno;
}

std::optional<int64_t> ExtractIndexedElimRegOffset(const RtlExpr& addr, int elim_to_reg) {
  if (IsUnflaggedSiHardReg(addr, elim_to_reg)) {
    return 0;
  }
  if (addr.op == RtlOp::kPlus && addr.mode == RtlMachineMode::kSi && addr.children.size() == 2) {
    if (IsUnflaggedSiHardReg(addr.children[0], elim_to_reg) &&
        addr.children[1].op == RtlOp::kConstInt) {
      return addr.children[1].int_val;
    }
    if (addr.children[0].op == RtlOp::kPlus && addr.children[0].mode == RtlMachineMode::kSi &&
        addr.children[0].children.size() == 2 && addr.children[1].op == RtlOp::kConstInt) {
      if (IsUnflaggedSiHardReg(addr.children[0].children[0], elim_to_reg) ||
          IsUnflaggedSiHardReg(addr.children[0].children[1], elim_to_reg)) {
        return addr.children[1].int_val;
      }
    }
    if (IsUnflaggedSiHardReg(addr.children[0], elim_to_reg) ||
        IsUnflaggedSiHardReg(addr.children[1], elim_to_reg)) {
      return 0;
    }
  }
  return std::nullopt;
}

void CollectWrittenHardRegWords(const RtlExpr& pat, bool gp64, bool fp64,
                                const absl::btree_map<int, int>* reg_renumber,
                                std::array<bool, kFirstPseudoRegno>* written) {
  auto mark_dst = [&](const RtlExpr& dst) {
    const RtlExpr* d = &dst;
    while ((d->op == RtlOp::kSubreg || d->op == RtlOp::kStrictLowPart ||
            d->op == RtlOp::kZeroExtract || d->op == RtlOp::kSignExtract) &&
           !d->children.empty()) {
      d = &d->children[0];
    }
    if (d->op == RtlOp::kReg && !d->IsArgPointerReg()) {
      const int r = ResolveEffectiveHardReg(d->RegNo(), reg_renumber);
      if (r >= 0 && r < kFirstPseudoRegno) {
        const int span = std::max(1, StackSlotHardRegNregs(r, d->mode, gp64, fp64));
        for (int w = r; w < std::min(kFirstPseudoRegno, r + span); ++w) {
          (*written)[w] = true;
        }
      }
    }
  };
  if (pat.op == RtlOp::kSet && pat.children.size() == 2) {
    mark_dst(pat.children[0]);
  } else if (pat.op == RtlOp::kClobber && !pat.children.empty()) {
    mark_dst(pat.children[0]);
  } else if (pat.op == RtlOp::kParallel) {
    for (const RtlExpr& elem : pat.children) {
      if (elem.op == RtlOp::kSet && elem.children.size() == 2) {
        mark_dst(elem.children[0]);
      } else if (elem.op == RtlOp::kClobber && !elem.children.empty()) {
        mark_dst(elem.children[0]);
      }
    }
  }
}

bool InsnWritesHardRegRange(const RtlExpr& pat, int hr, int nregs, bool gp64, bool fp64) {
  std::array<bool, kFirstPseudoRegno> written{};
  CollectWrittenHardRegWords(pat, gp64, fp64, /*reg_renumber=*/nullptr, &written);
  for (int k = 0; k < nregs && hr + k < kFirstPseudoRegno; ++k) {
    if (hr + k >= 0 && written[hr + k]) {
      return true;
    }
  }
  return false;
}

bool CanLiftPreCallHardSave(size_t block_idx, const std::vector<RtlPatternAndNotes>& insns,
                            size_t save_idx, int hr, int nregs, RtlMachineMode mode, bool gp64,
                            bool fp64) {
  for (int idx = static_cast<int>(save_idx) - 1; idx >= 0; --idx) {
    const RtlPatternAndNotes& prev = insns[static_cast<size_t>(idx)];
    if (InsnWritesHardRegRange(prev.pattern, hr, nregs, gp64, fp64)) {
      if (ContainsCallInExpr(prev.pattern)) {
        return true;
      }
      return prev.pattern.IsSet() && prev.pattern.SetDest().IsHardReg() &&
             prev.pattern.SetDest().RegNo() == hr && prev.pattern.SetDest().mode == mode;
    }
    if (ContainsCallInExpr(prev.pattern) || IsControlFlowBoundaryForCallerSave(prev.pattern)) {
      return false;
    }
  }
  return block_idx == 0;
}

// When `caller-save.c:insert_save_restore` saves and restores a hard register
// carrying a flag-bearing pseudo (`reg/v`, `reg/s`, or `reg/u`), its emitted
// `regno_reg_rtx[hr]` operands carry empty `RtlFlags`, causing `InvertAlterReg`
// to pin both the pre-call and post-call webs on hard register `hr`. Verify
// that both sides can be cleanly lifted to a single cross-call pseudo.
bool CanLiftFlaggedHardSaveAndRestore(size_t block_idx,
                                      const std::vector<RtlPatternAndNotes>& insns, size_t save_idx,
                                      size_t restore_idx, int hr, int nregs, RtlMachineMode mode,
                                      bool gp64, bool fp64) {
  if (!CanLiftPreCallHardSave(block_idx, insns, save_idx, hr, nregs, mode, gp64, fp64)) {
    return false;
  }
  auto check_read_expr = [&](const RtlExpr& root, bool* saw_read, bool* saw_flagged) -> bool {
    bool ok = true;
    auto inspect_elem = [&](const RtlExpr& elem) {
      if (elem.op == RtlOp::kUse || elem.op == RtlOp::kClobber) {
        return;
      }
      auto visit_node = [&](const RtlExpr& node) {
        if (!ok || !node.IsHardReg()) {
          return;
        }
        const int r = node.RegNo();
        const int nw = std::max(1, StackSlotHardRegNregs(r, node.mode, gp64, fp64));
        if (r < hr + nregs && hr < r + nw) {
          if (r != hr || node.mode != mode) {
            ok = false;
            return;
          }
          *saw_read = true;
          if (node.flags.volatil || node.flags.in_struct || node.flags.unchanging) {
            *saw_flagged = true;
          }
        }
      };
      if (elem.op == RtlOp::kSet && !elem.children.empty()) {
        const RtlExpr& dst = elem.children[0];
        if (dst.op == RtlOp::kMem) {
          dst.Visit(visit_node);
        } else if ((dst.op == RtlOp::kZeroExtract || dst.op == RtlOp::kSignExtract) &&
                   dst.children.size() >= 3) {
          for (size_t k = 1; k < dst.children.size(); ++k) {
            dst.children[k].Visit(visit_node);
          }
        }
        for (size_t k = 1; k < elem.children.size(); ++k) {
          elem.children[k].Visit(visit_node);
        }
        return;
      }
      elem.Visit(visit_node);
    };
    if (root.op == RtlOp::kParallel) {
      for (const RtlExpr& elem : root.children) {
        inspect_elem(elem);
      }
    } else {
      inspect_elem(root);
    }
    return ok;
  };
  auto touches_hr_range = [&](const RtlExpr& root) -> bool {
    bool found = false;
    root.Visit([&](const RtlExpr& node) {
      if (node.IsHardReg()) {
        const int r = node.RegNo();
        const int nw = std::max(1, StackSlotHardRegNregs(r, node.mode, gp64, fp64));
        if (r < hr + nregs && hr < r + nw) {
          found = true;
        }
      }
    });
    return found;
  };

  bool saw_flagged = false;
  bool unused_pre_read = false;
  for (int idx = static_cast<int>(save_idx) - 1; idx >= 0; --idx) {
    const RtlPatternAndNotes& prev = insns[static_cast<size_t>(idx)];
    for (const RtlExpr& fu : prev.call_fusage) {
      if (touches_hr_range(fu)) {
        return false;
      }
    }
    if (InsnWritesHardRegRange(prev.pattern, hr, nregs, gp64, fp64)) {
      if (prev.pattern.IsSet() && prev.pattern.SetDest().IsHardReg() &&
          prev.pattern.SetDest().RegNo() == hr && prev.pattern.SetDest().mode == mode) {
        const RtlFlags& df = prev.pattern.SetDest().flags;
        if (df.volatil || df.in_struct || df.unchanging) {
          saw_flagged = true;
        }
      }
      break;
    }
    if (!check_read_expr(prev.pattern, &unused_pre_read, &saw_flagged)) {
      return false;
    }
  }

  bool saw_post_read = false;
  bool terminated = false;
  for (size_t m = restore_idx + 1; m < insns.size(); ++m) {
    const RtlPatternAndNotes& post = insns[m];
    if (post.pattern.op == RtlOp::kUse && touches_hr_range(post.pattern)) {
      return false;
    }
    for (const RtlExpr& fu : post.call_fusage) {
      if (touches_hr_range(fu)) {
        return false;
      }
    }
    if (!check_read_expr(post.pattern, &saw_post_read, &saw_flagged)) {
      return false;
    }
    std::array<bool, kFirstPseudoRegno> written{};
    CollectWrittenHardRegWords(post.pattern, gp64, fp64, /*reg_renumber=*/nullptr, &written);
    int writes_count = 0;
    for (int k = 0; k < nregs && hr + k < kFirstPseudoRegno; ++k) {
      if (hr + k >= 0 && written[hr + k]) {
        ++writes_count;
      }
    }
    if (writes_count == nregs) {
      terminated = true;
      break;
    }
    if (writes_count > 0) {
      return false;
    }
    for (const RtlRegNote& note : post.reg_notes) {
      if (note.kind == RtlMachineMode::kRegDead && note.datum.IsHardReg() &&
          note.datum.RegNo() == hr && note.datum.mode == mode) {
        terminated = true;
        break;
      }
    }
    if (terminated || IsControlFlowBoundaryForCallerSave(post.pattern)) {
      break;
    }
  }
  return saw_post_read && saw_flagged && terminated;
}

bool PlanCallerSavePairsForCfg(const std::vector<std::vector<RtlPatternAndNotes>>& parsed_blocks,
                               const CallerSaveMatchOptions& options, int elim_reg, int64_t min_off,
                               int64_t max_off, bool restrict_hrs,
                               const absl::btree_set<int>& allowed_hrs,
                               std::vector<std::vector<MatchedCallerSaveGroup>>* out_blocks,
                               absl::btree_map<int, StackSlotBound>* out_hr_bounds) {
  const size_t num_blocks = parsed_blocks.size();
  out_blocks->assign(num_blocks, {});
  out_hr_bounds->clear();

  const bool pre_alter_mode = (options.reg_renumber != nullptr);
  const auto hr_crosses_call = [&](int hr) -> bool {
    return options.rtl_cross_call_hrs != nullptr && options.rtl_cross_call_hrs->contains(hr);
  };

  auto match_cs_mem = [&](const RtlExpr& mem, int mode_bytes) -> std::optional<int64_t> {
    if (mem.op != RtlOp::kMem || mem.children.size() != 1 || mode_bytes <= 0) {
      return std::nullopt;
    }
    if (pre_alter_mode ? mem.flags.Any() : (mem.flags.volatil || mem.flags.in_struct)) {
      return std::nullopt;
    }
    const std::optional<int64_t> off =
        options.allow_uneliminated_fp_slots
            ? ExtractMipsStackSlotOffset(mem.children[0], options.frame_pointer_needed, min_off)
            : ExtractStackBaseOffset(mem.children[0], elim_reg);
    if (!off.has_value() || *off < min_off || *off + mode_bytes > max_off) {
      return std::nullopt;
    }
    return off;
  };

  for (size_t b = 0; b < num_blocks; ++b) {
    const auto& insns = parsed_blocks[b];
    std::vector<size_t> call_indices;
    for (size_t i = 0; i < insns.size(); ++i) {
      if (insns[i].pattern.op == RtlOp::kSequence) {
        call_indices.clear();
        break;
      }
      if (ContainsCallInExpr(insns[i].pattern)) {
        call_indices.push_back(i);
      }
    }
    if (call_indices.empty()) {
      continue;
    }

    absl::btree_map<int, SaveWord> saved_in_slot;
    absl::btree_map<int, SaveWord> needs_restore;
    absl::btree_map<size_t, uint32_t> restored_mask;
    absl::btree_map<size_t, int> expected_words;
    absl::btree_map<size_t, int> save_spans;
    absl::btree_map<size_t, size_t> call_idx_per_save;
    absl::btree_map<size_t, int> save_regno_per_save;
    absl::btree_map<size_t, RtlMachineMode> save_mode_per_save;
    absl::btree_map<size_t, std::vector<MatchedCallerSaveRestore>> restores_per_save;
    absl::btree_map<size_t, std::vector<std::pair<int, StackSlotBound>>> bounds_per_save;
    std::vector<std::pair<size_t, std::vector<SaveWord>>> pending_saves;

    for (size_t i = 0; i < insns.size(); ++i) {
      const RtlPatternAndNotes& pn = insns[i];
      if (ContainsCallInExpr(pn.pattern)) {
        for (auto& [_, words] : pending_saves) {
          for (SaveWord& w : words) {
            w.call_idx = i;
            saved_in_slot[w.word_hr] = w;
          }
        }
        pending_saves.clear();
        needs_restore = saved_in_slot;
        // `caller-save.c:436-467`: registers written by `CALL_INSN`'s own
        // return `SET` are not saved/restored across that call.
        std::array<bool, kFirstPseudoRegno> call_written{};
        CollectWrittenHardRegWords(pn.pattern, options.gp64, options.fp64, options.reg_renumber,
                                   &call_written);
        for (int w = 0; w < kFirstPseudoRegno; ++w) {
          if (call_written[w]) {
            saved_in_slot.erase(w);
            needs_restore.erase(w);
          }
        }
        continue;
      }

      if (pn.pattern.IsSet()) {
        const RtlExpr& dst = pn.pattern.SetDest();
        const RtlExpr& src = pn.pattern.SetSrc();

        // Candidate restore: `(set (reg:M r_rest) (mem:M [elim_reg + off]))`
        // (`caller-save.c:722-761`).
        const bool dst_reg_ok = pre_alter_mode ? (dst.op == RtlOp::kReg) : dst.IsHardReg();
        if (pn.reg_notes.empty() && dst_reg_ok && !dst.IsArgPointerReg() && !dst.flags.Any() &&
            dst.mode == src.mode) {
          const int r_rest = dst.RegNo();
          const int hr = ResolveEffectiveHardReg(r_rest, options.reg_renumber);
          const int nregs =
              (hr >= 0)
                  ? std::max(1, StackSlotHardRegNregs(hr, dst.mode, options.gp64, options.fp64))
                  : 0;
          const int mode_bytes = StackSlotModeByteSize(dst.mode);
          const int word_bytes = (nregs > 0) ? std::max(1, mode_bytes / nregs) : 4;
          const std::optional<int64_t> off = match_cs_mem(src, mode_bytes);
          if (hr >= 0 && off.has_value() && needs_restore.contains(hr)) {
            const SaveWord& head = needs_restore[hr];
            const size_t s_idx = head.save_idx;
            bool ok = true;
            bool lift_both_hard_webs = false;
            if (pre_alter_mode) {
              const bool save_is_pseudo = head.save_regno >= kFirstPseudoRegno;
              const bool rest_is_pseudo = r_rest >= kFirstPseudoRegno;
              const bool hr_already_crosses_call = hr_crosses_call(hr);
              if (!save_is_pseudo && !rest_is_pseudo) {
                if (!hr_already_crosses_call) {
                  if (nregs == head.total_words &&
                      CanLiftFlaggedHardSaveAndRestore(b, insns, s_idx, i, hr, nregs, dst.mode,
                                                       options.gp64, options.fp64)) {
                    lift_both_hard_webs = true;
                  } else {
                    ok = false;
                  }
                }
              } else if (save_is_pseudo != rest_is_pseudo) {
                if (hr_already_crosses_call || nregs != head.total_words) {
                  ok = false;
                } else if (!save_is_pseudo && rest_is_pseudo &&
                           !CanLiftPreCallHardSave(b, insns, s_idx, hr, nregs, dst.mode,
                                                   options.gp64, options.fp64)) {
                  ok = false;
                }
              } else if (hr_already_crosses_call) {
                ok = false;
              }
            }
            for (int k = 0; k < nregs && ok; ++k) {
              const auto it = needs_restore.find(hr + k);
              if (it == needs_restore.end() || it->second.save_idx != s_idx ||
                  it->second.offset != *off + int64_t{word_bytes} * k) {
                ok = false;
              }
            }
            if (ok) {
              expected_words[s_idx] = head.total_words;
              call_idx_per_save[s_idx] = head.call_idx;
              save_regno_per_save[s_idx] = head.save_regno;
              save_mode_per_save[s_idx] = head.save_mode;
              for (int k = 0; k < nregs; ++k) {
                restored_mask[s_idx] |= (uint32_t{1} << needs_restore[hr + k].word_bit);
                needs_restore.erase(hr + k);
              }
              restores_per_save[s_idx].push_back(MatchedCallerSaveRestore{
                  .restore_idx = i,
                  .restore_span = nregs,
                  .restore_regno = r_rest,
                  .mode = dst.mode,
                  .lift_both_hard_webs = lift_both_hard_webs,
              });
              continue;
            }
          }
        }

        // Candidate save before an upcoming call:
        // `(set (mem:M [elim_reg + off]) (reg:M r_save))` (`caller-save.c:680-720`).
        const bool src_reg_ok = pre_alter_mode ? (src.op == RtlOp::kReg) : src.IsHardReg();
        const bool notes_ok = pre_alter_mode
                                  ? InsnHasOnlyOptionalRegDeadOn(pn, src.IsReg() ? src.RegNo() : -1)
                                  : pn.reg_notes.empty();
        if (notes_ok && src_reg_ok && !src.IsArgPointerReg() && !src.flags.Any() &&
            dst.mode == src.mode && i < call_indices.back()) {
          const int r_save = src.RegNo();
          const bool is_pseudo = r_save >= kFirstPseudoRegno;
          const int hr = ResolveEffectiveHardReg(r_save, options.reg_renumber);
          if (hr >= 0 && (!is_pseudo || !hr_crosses_call(hr))) {
            const int nregs =
                std::max(1, StackSlotHardRegNregs(hr, src.mode, options.gp64, options.fp64));
            const int mode_bytes = StackSlotModeByteSize(src.mode);
            const int word_bytes = std::max(1, mode_bytes / nregs);
            const std::optional<int64_t> off = match_cs_mem(dst, mode_bytes);
            if (off.has_value()) {
              bool all_cand = true;
              std::vector<SaveWord> words;
              std::vector<std::pair<int, StackSlotBound>> bounds;
              for (int k = 0; k < nregs; ++k) {
                if (!IsMipsCallerSavableHardReg(hr + k) ||
                    (restrict_hrs && !allowed_hrs.contains(hr + k)) ||
                    (pre_alter_mode && !is_pseudo && !hr_crosses_call(hr + k) && nregs > 1)) {
                  all_cand = false;
                  break;
                }
                const int64_t w_off = *off + int64_t{word_bytes} * k;
                words.push_back(SaveWord{
                    .save_idx = i,
                    .save_regno = r_save,
                    .save_mode = src.mode,
                    .total_words = nregs,
                    .word_bit = k,
                    .word_hr = hr + k,
                    .offset = w_off,
                    .word_bytes = word_bytes,
                });
                bounds.emplace_back(hr + k,
                                    StackSlotBound{.offset = w_off, .byte_size = word_bytes});
              }
              if (all_cand) {
                save_spans[i] = nregs;
                bounds_per_save[i] = std::move(bounds);
                pending_saves.emplace_back(i, std::move(words));
                continue;
              }
            }
          }
        }
      }

      // `caller-save.c:517-542` (`set_reg_live`): any non-save/non-restore
      // write invalidates saved/pending caller-save state for that hard reg.
      std::array<bool, kFirstPseudoRegno> written{};
      CollectWrittenHardRegWords(pn.pattern, options.gp64, options.fp64, options.reg_renumber,
                                 &written);
      for (int w = 0; w < kFirstPseudoRegno; ++w) {
        if (written[w]) {
          saved_in_slot.erase(w);
          needs_restore.erase(w);
          pending_saves.erase(
              std::remove_if(pending_saves.begin(), pending_saves.end(),
                             [w](const auto& entry) {
                               return std::any_of(
                                   entry.second.begin(), entry.second.end(),
                                   [w](const SaveWord& sw) { return sw.word_hr == w; });
                             }),
              pending_saves.end());
        }
      }
    }

    // Deterministic ascending `save_idx` iteration via `absl::btree_map`.
    for (const auto& [s_idx, mask] : restored_mask) {
      const int exp_w = expected_words[s_idx];
      const uint32_t full = (exp_w >= 32) ? ~uint32_t{0} : ((uint32_t{1} << exp_w) - 1);
      if (mask != full) {
        continue;
      }
      for (const auto& [hr, bound] : bounds_per_save[s_idx]) {
        auto [it, inserted] = out_hr_bounds->try_emplace(hr, bound);
        if (!inserted && it->second != bound) {
          return false;
        }
      }
      (*out_blocks)[b].push_back(MatchedCallerSaveGroup{
          .save_idx = s_idx,
          .call_idx = call_idx_per_save[s_idx],
          .save_span = save_spans[s_idx],
          .save_regno = save_regno_per_save[s_idx],
          .mode = save_mode_per_save[s_idx],
          .restores = std::move(restores_per_save[s_idx]),
          .word_bounds = std::move(bounds_per_save[s_idx]),
      });
    }
  }
  return true;
}

std::vector<std::vector<bool>> BuildCallerSaveInsnMask(
    const std::vector<std::vector<RtlPatternAndNotes>>& parsed_blocks,
    const std::vector<std::vector<MatchedCallerSaveGroup>>& matches) {
  const size_t num_blocks = parsed_blocks.size();
  std::vector<std::vector<bool>> is_cs(num_blocks);
  for (size_t b = 0; b < num_blocks; ++b) {
    is_cs[b].assign(parsed_blocks[b].size(), false);
    for (const MatchedCallerSaveGroup& ms : matches[b]) {
      is_cs[b][ms.save_idx] = true;
      for (const MatchedCallerSaveRestore& r : ms.restores) {
        is_cs[b][r.restore_idx] = true;
      }
    }
  }
  return is_cs;
}

}  // namespace

int StackSlotModeByteSize(RtlMachineMode mode) {
  switch (mode) {
    case RtlMachineMode::kQi:
      return 1;
    case RtlMachineMode::kHi:
      return 2;
    case RtlMachineMode::kSi:
    case RtlMachineMode::kSf:
    case RtlMachineMode::kCc:
      return 4;
    case RtlMachineMode::kDi:
    case RtlMachineMode::kDf:
      return 8;
    case RtlMachineMode::kTi:
    case RtlMachineMode::kTf:
      return 16;
    default:
      return 4;
  }
}

int StackSlotHardRegNregs(int regno, RtlMachineMode mode, bool gp64, bool fp64) {
  const int bytes = StackSlotModeByteSize(mode);
  const bool is_fpr = (regno >= 32 && regno <= 63);
  const int unit = is_fpr ? (fp64 ? 8 : 4) : (gp64 ? 8 : 4);
  return (bytes + unit - 1) / unit;
}

bool IsMipsCallerSavableHardReg(int hr) {
  return (hr >= 2 && hr <= 15) || hr == 24 || hr == 25 || (hr >= 32 && hr <= 51);
}

std::optional<int64_t> ExtractStackBaseOffset(const RtlExpr& addr, int base_regno) {
  if (addr.op == RtlOp::kReg && !addr.IsArgPointerReg() && addr.RegNo() == base_regno) {
    return 0;
  }
  if (addr.op == RtlOp::kPlus && addr.children.size() == 2 && addr.children[0].op == RtlOp::kReg &&
      !addr.children[0].IsArgPointerReg() && addr.children[0].RegNo() == base_regno &&
      addr.children[1].op == RtlOp::kConstInt) {
    return addr.children[1].int_val;
  }
  return std::nullopt;
}

std::optional<int64_t> ExtractMipsStackSlotOffset(const RtlExpr& addr, bool frame_pointer_needed,
                                                  int64_t min_offset) {
  auto is_valid_base = [&](const RtlExpr& base) -> bool {
    if (!base.IsHardReg() || base.mode != RtlMachineMode::kSi || base.flags.Any()) {
      return false;
    }
    if (frame_pointer_needed) {
      return base.RegNo() == kFramePointerRegno;
    }
    return base.RegNo() == kStackPointerRegno || base.RegNo() == kFramePointerRegno;
  };

  int64_t offset = -1;
  if (is_valid_base(addr)) {
    offset = 0;
  } else if (addr.op == RtlOp::kPlus && addr.mode == RtlMachineMode::kSi &&
             addr.children.size() == 2 && is_valid_base(addr.children[0]) &&
             addr.children[1].op == RtlOp::kConstInt) {
    offset = addr.children[1].int_val;
  } else {
    return std::nullopt;
  }
  if (offset < min_offset) {
    return std::nullopt;
  }
  return offset;
}

int64_t AlignDownToSpillBucket(int64_t offset, int64_t frame_base) {
  if (offset <= frame_base) {
    return frame_base;
  }
  return frame_base + ((offset - frame_base) & ~(kMipsSpillSlotBucketBytes - 1));
}

int AlignMipsStackBytes(int bytes) {
  return (bytes + 7) & ~7;
}

int ComputeMipsOutgoingArgsBytes(int observed_arg_end, bool gp64, int non_reg_size) {
  const int min_reg_parm_bytes = gp64 ? 32 : 16;
  int call_bytes = std::max(min_reg_parm_bytes, AlignMipsStackBytes(observed_arg_end));
  if (non_reg_size >= min_reg_parm_bytes) {
    call_bytes = std::min(call_bytes, non_reg_size);
  }
  return call_bytes;
}

void SplitMipsNonRegFrameSize(int non_reg_size, int observed_arg_end, bool gp64,
                              int* out_outgoing_args_size, int* out_frame_size_bytes) {
  const int min_reg_parm_bytes = gp64 ? 32 : 16;
  const int aligned_args = std::max(min_reg_parm_bytes, AlignMipsStackBytes(observed_arg_end));
  const int outgoing = std::max(0, std::min(non_reg_size, aligned_args));
  if (out_outgoing_args_size != nullptr) {
    *out_outgoing_args_size = outgoing;
  }
  if (out_frame_size_bytes != nullptr) {
    *out_frame_size_bytes = non_reg_size - outgoing;
  }
}

bool ExprOverlapsStackInterval(const RtlExpr& root, int base_regno, int64_t interval_lo,
                               int64_t interval_hi) {
  bool overlaps = false;
  auto walk = [&](const auto& self, const RtlExpr& expr, bool in_mem_addr) -> void {
    if (overlaps) {
      return;
    }
    if (expr.op == RtlOp::kMem && expr.children.size() == 1) {
      const std::optional<int64_t> off = ExtractStackBaseOffset(expr.children[0], base_regno);
      if (off.has_value()) {
        const int sz = std::max(1, StackSlotModeByteSize(expr.mode));
        if (*off < interval_hi && *off + sz > interval_lo) {
          overlaps = true;
        }
        return;
      }
      self(self, expr.children[0], /*in_mem_addr=*/true);
      return;
    }
    if (!in_mem_addr) {
      const std::optional<int64_t> off = ExtractStackBaseOffset(expr, base_regno);
      if (off.has_value() && *off >= interval_lo && *off < interval_hi) {
        overlaps = true;
        return;
      }
    }
    for (const RtlExpr& ch : expr.children) {
      self(self, ch, in_mem_addr);
    }
  };
  walk(walk, root, /*in_mem_addr=*/false);
  return overlaps;
}

bool ExprOverlapsMipsStackInterval(const RtlExpr& root, bool frame_pointer_needed, int elim_to_reg,
                                   int64_t interval_lo, int64_t interval_hi) {
  bool overlaps = false;
  auto walk = [&](const auto& self, const RtlExpr& expr, bool in_mem_addr) -> void {
    if (overlaps) {
      return;
    }
    if (expr.op == RtlOp::kMem && expr.children.size() == 1) {
      const std::optional<int64_t> off =
          ExtractMipsStackSlotOffset(expr.children[0], frame_pointer_needed, /*min_offset=*/0);
      if (off.has_value()) {
        const int sz = std::max(1, StackSlotModeByteSize(expr.mode));
        if (*off < interval_hi && *off + sz > interval_lo) {
          overlaps = true;
        }
        return;
      }
      self(self, expr.children[0], /*in_mem_addr=*/true);
      return;
    }
    if (!in_mem_addr) {
      const std::optional<int64_t> addr_off = ExtractIndexedElimRegOffset(expr, elim_to_reg);
      if (addr_off.has_value() && *addr_off >= interval_lo && *addr_off < interval_hi) {
        overlaps = true;
        return;
      }
    }
    for (const RtlExpr& ch : expr.children) {
      self(self, ch, in_mem_addr);
    }
  };
  walk(walk, root, /*in_mem_addr=*/false);
  return overlaps;
}

bool VerifyMonotonicCallerSaveLayout(const absl::btree_map<int, StackSlotBound>& hr_bounds) {
  if (hr_bounds.empty()) {
    return true;
  }
  auto prev = hr_bounds.begin();
  for (auto it = std::next(prev); it != hr_bounds.end(); ++it) {
    if (it->second.offset < prev->second.offset + prev->second.byte_size) {
      return false;
    }
    prev = it;
  }
  return true;
}

StackFrameSlotKind ClassifyStackFrameOffset(
    int64_t offset, int outgoing_args_size, int frame_size_bytes,
    const absl::btree_map<int, StackSlotBound>& caller_save_bounds) {
  if (offset < 0 || outgoing_args_size < 0 || frame_size_bytes < 0) {
    return StackFrameSlotKind::kUnknown;
  }
  if (offset < outgoing_args_size) {
    return StackFrameSlotKind::kOutgoingArg;
  }
  const int64_t frame_top = int64_t{outgoing_args_size} + frame_size_bytes;
  if (offset >= frame_top) {
    return StackFrameSlotKind::kUnknown;
  }
  for (const auto& [_, bound] : caller_save_bounds) {
    if (offset >= bound.offset && offset < bound.offset + bound.byte_size) {
      return StackFrameSlotKind::kCallerSave;
    }
  }
  return StackFrameSlotKind::kSpillOrLocal;
}

CallerSaveCfgClassification ClassifyCallerSavePairsAcrossCfg(
    const std::vector<std::vector<RtlPatternAndNotes>>& parsed_blocks,
    const CallerSaveMatchOptions& options) {
  CallerSaveCfgClassification result;
  const size_t num_blocks = parsed_blocks.size();
  result.block_matches.assign(num_blocks, {});
  result.save_span.assign(num_blocks, {});
  result.restore_span.assign(num_blocks, {});
  for (size_t b = 0; b < num_blocks; ++b) {
    result.save_span[b].assign(parsed_blocks[b].size(), 0);
    result.restore_span[b].assign(parsed_blocks[b].size(), 0);
  }

  if (!options.opt_caller_saves_enabled || options.frame_size_bytes <= 0 ||
      options.outgoing_args_size < 0) {
    return result;
  }

  const int elim_reg = options.frame_pointer_needed ? kFramePointerRegno : kStackPointerRegno;
  const int64_t min_off = options.outgoing_args_size;
  const int64_t max_off = min_off + options.frame_size_bytes;

  const auto expr_overlaps = [&](const RtlExpr& expr, int64_t lo, int64_t hi) -> bool {
    return options.allow_uneliminated_fp_slots
               ? ExprOverlapsMipsStackInterval(expr, options.frame_pointer_needed, elim_reg, lo, hi)
               : ExprOverlapsStackInterval(expr, elim_reg, lo, hi);
  };

  std::vector<std::vector<MatchedCallerSaveGroup>> block_matches;
  absl::btree_map<int, StackSlotBound> hr_bounds;
  if (!PlanCallerSavePairsForCfg(parsed_blocks, options, elim_reg, min_off, max_off,
                                 /*restrict_hrs=*/false, {}, &block_matches, &hr_bounds)) {
    result.had_bound_conflict = true;
    return result;
  }
  if (hr_bounds.empty()) {
    return result;
  }

  std::vector<std::vector<bool>> is_cs = BuildCallerSaveInsnMask(parsed_blocks, block_matches);
  absl::btree_set<int> invalid_hrs;
  for (const auto& [hr, bound] : hr_bounds) {
    const int64_t lo = bound.offset;
    const int64_t hi = bound.offset + bound.byte_size;
    for (size_t b = 0; b < num_blocks && !invalid_hrs.contains(hr); ++b) {
      for (size_t i = 0; i < parsed_blocks[b].size(); ++i) {
        for (const RtlRegNote& note : parsed_blocks[b][i].reg_notes) {
          if ((options.reg_renumber != nullptr || note.list_op == RtlOp::kExprList) &&
              expr_overlaps(note.datum, lo, hi)) {
            invalid_hrs.insert(hr);
            break;
          }
        }
        if (invalid_hrs.contains(hr) || is_cs[b][i]) {
          continue;
        }
        if (expr_overlaps(parsed_blocks[b][i].pattern, lo, hi)) {
          invalid_hrs.insert(hr);
          break;
        }
      }
    }
  }

  if (!invalid_hrs.empty()) {
    if (invalid_hrs.size() == hr_bounds.size()) {
      return result;
    }
    absl::btree_set<int> allowed_hrs;
    for (const auto& [hr, _] : hr_bounds) {
      if (!invalid_hrs.contains(hr)) {
        allowed_hrs.insert(hr);
      }
    }
    if (!PlanCallerSavePairsForCfg(parsed_blocks, options, elim_reg, min_off, max_off,
                                   /*restrict_hrs=*/true, allowed_hrs, &block_matches,
                                   &hr_bounds) ||
        hr_bounds.empty()) {
      return result;
    }
    is_cs = BuildCallerSaveInsnMask(parsed_blocks, block_matches);
  }

  if (!VerifyMonotonicCallerSaveLayout(hr_bounds)) {
    return result;
  }

  const int64_t min_cs_off = hr_bounds.begin()->second.offset;
  const int64_t aligned_cs_base = AlignDownToSpillBucket(min_cs_off, min_off);
  if (aligned_cs_base < min_cs_off) {
    for (size_t b = 0; b < num_blocks; ++b) {
      for (size_t i = 0; i < parsed_blocks[b].size(); ++i) {
        for (const RtlRegNote& note : parsed_blocks[b][i].reg_notes) {
          if ((options.reg_renumber != nullptr || note.list_op == RtlOp::kExprList) &&
              expr_overlaps(note.datum, aligned_cs_base, min_cs_off)) {
            return result;
          }
        }
        if (is_cs[b][i]) {
          continue;
        }
        if (expr_overlaps(parsed_blocks[b][i].pattern, aligned_cs_base, min_cs_off)) {
          return result;
        }
      }
    }
  }

  for (size_t b = 0; b < num_blocks; ++b) {
    for (const MatchedCallerSaveGroup& ms : block_matches[b]) {
      result.save_span[b][ms.save_idx] = ms.save_span;
      for (const MatchedCallerSaveRestore& r : ms.restores) {
        result.restore_span[b][r.restore_idx] = r.restore_span;
      }
    }
  }
  result.block_matches = std::move(block_matches);
  result.hr_slot_bounds = std::move(hr_bounds);
  result.aligned_caller_save_base = aligned_cs_base;
  return result;
}

namespace {

bool IsSpPrologueDecrement(const RtlExpr& pat, int* out_tsize) {
  if (!pat.IsSet() || !pat.SetDest().IsHardReg() || pat.SetDest().RegNo() != kStackPointerRegno) {
    return false;
  }
  const RtlExpr& rhs = pat.SetSrc();
  if ((rhs.op == RtlOp::kMinus || rhs.op == RtlOp::kPlus) && rhs.children.size() == 2 &&
      rhs.children[0].IsHardReg() && rhs.children[0].RegNo() == kStackPointerRegno &&
      rhs.children[1].IsConstInt()) {
    const int64_t val =
        (rhs.op == RtlOp::kMinus) ? rhs.children[1].int_val : -rhs.children[1].int_val;
    if (val > 0) {
      *out_tsize = static_cast<int>(val);
      return true;
    }
  }
  return false;
}

bool ExtractNonVolatileSpMem(const RtlExpr& mem, int64_t* out_off, int64_t* out_sz) {
  if (mem.op != RtlOp::kMem || mem.flags.volatil || mem.children.size() != 1) {
    return false;
  }
  int64_t sz = 0;
  switch (mem.mode) {
    case RtlMachineMode::kQi:
      sz = 1;
      break;
    case RtlMachineMode::kHi:
      sz = 2;
      break;
    case RtlMachineMode::kSi:
    case RtlMachineMode::kSf:
      sz = 4;
      break;
    case RtlMachineMode::kDi:
    case RtlMachineMode::kDf:
      sz = 8;
      break;
    default:
      return false;
  }
  const std::optional<int64_t> off = ExtractStackBaseOffset(mem.children[0], kStackPointerRegno);
  if (!off.has_value() || *off < 0) {
    return false;
  }
  *out_off = *off;
  *out_sz = sz;
  return true;
}

bool ExprReadsHardRegWord(const RtlExpr& expr, int target_hr, bool gp64, bool fp64) {
  bool found = false;
  auto walk = [&](const auto& self, const RtlExpr& e, bool in_dst) -> void {
    if (found || e.op == RtlOp::kClobber) {
      return;
    }
    if (e.IsSet() && e.children.size() == 2) {
      if (e.SetDest().op == RtlOp::kMem) {
        self(self, e.SetDest(), /*in_dst=*/false);
      } else {
        self(self, e.SetDest(), /*in_dst=*/true);
      }
      self(self, e.SetSrc(), /*in_dst=*/false);
      return;
    }
    if (!in_dst && e.IsHardReg()) {
      const int r = e.RegNo();
      const int nw = std::max(1, StackSlotHardRegNregs(r, e.mode, gp64, fp64));
      if (target_hr >= r && target_hr < r + nw) {
        found = true;
      }
      return;
    }
    for (const RtlExpr& ch : e.children) {
      self(self, ch, in_dst);
    }
  };
  walk(walk, expr, /*in_dst=*/false);
  return found;
}

bool CallInsnFusageReadsReg(const RtlPatternAndNotes& pn, int target_hr, bool gp64, bool fp64) {
  for (const RtlExpr& fu : pn.call_fusage) {
    if (fu.op == RtlOp::kUse && ExprReadsHardRegWord(fu, target_hr, gp64, fp64)) {
      return true;
    }
  }
  return false;
}

struct PostReloadPrologueScan {
  bool found_sp_dec = false;
  size_t sp_dec_idx = 0;
  int min_prologue_save_off = 0;
  absl::btree_set<size_t> prologue_save_indices;
  absl::btree_set<int64_t> prologue_save_offsets;
  bool all_saved_gprs_16_23 = false;
  bool all_saved_gprs_used = false;
  bool all_saved_fprs_used = false;
};

struct PostReloadSpOffSummary {
  int n_stores = 0;
  int n_loads = 0;
  int64_t sz = 0;
  RtlMachineMode mode = RtlMachineMode::kNone;
  bool all_reg_moves = true;
  int uniform_reg = -2;
  std::vector<std::pair<size_t, size_t>> store_locs;
  std::vector<std::pair<size_t, size_t>> load_locs;
};

struct PostReloadSpScan {
  absl::btree_map<int64_t, PostReloadSpOffSummary> off_map;
  absl::btree_set<int64_t> invalidated_buckets;
  absl::btree_set<int64_t> read_back_sp_offsets;
  int max_call_arg_bytes = 0;
  bool has_any_call = false;
};

// Phase 1 of `ClassifyPostReloadFrameSlots`: identifies block-0 `$sp`
// decrement and callee-saved register save area (`config/mips/mips.c:4587, 4891`).
PostReloadPrologueScan ScanPostReloadPrologueFrame(
    const RtlControlFlowGraph& cfg,
    const std::vector<std::vector<RtlPatternAndNotes>>& parsed_blocks, bool gp64, bool fp64,
    const PostReloadFrameSlotOptions& options) {
  PostReloadPrologueScan pscan;
  int tsize = 0;
  for (size_t i = 0; i < parsed_blocks[0].size(); ++i) {
    if (IsSpPrologueDecrement(parsed_blocks[0][i].pattern, &tsize) && tsize > 0) {
      pscan.found_sp_dec = true;
      pscan.sp_dec_idx = i;
      break;
    }
  }

  pscan.min_prologue_save_off = tsize;
  absl::btree_set<int> saved_gprs(cfg.sideband.saved_gpr_regnos.begin(),
                                  cfg.sideband.saved_gpr_regnos.end());
  absl::btree_set<int> saved_fprs(cfg.sideband.saved_fpr_regnos.begin(),
                                  cfg.sideband.saved_fpr_regnos.end());
  const bool has_slot_meta = options.b0_step_in_slot != nullptr &&
                             options.b0_step_is_annulled_head != nullptr &&
                             options.b0_step_in_slot->size() == parsed_blocks[0].size() &&
                             options.b0_step_is_annulled_head->size() == parsed_blocks[0].size();
  if (pscan.found_sp_dec) {
    absl::btree_set<int> written_or_saved_regs;
    bool stop_after_delay_slot = false;
    for (size_t i = pscan.sp_dec_idx + 1; i < parsed_blocks[0].size(); ++i) {
      const bool in_slot = has_slot_meta && (*options.b0_step_in_slot)[i];
      if (stop_after_delay_slot && !in_slot) {
        break;
      }
      const RtlExpr& pat = parsed_blocks[0][i].pattern;
      if (IsControlFlowBoundaryForCallerSave(pat)) {
        if (has_slot_meta && i + 1 < parsed_blocks[0].size() && (*options.b0_step_in_slot)[i + 1] &&
            !(*options.b0_step_is_annulled_head)[i]) {
          stop_after_delay_slot = true;
          continue;
        }
        break;
      }
      int64_t save_off = 0;
      int64_t save_sz = 0;
      if (pat.IsSet() && pat.SetSrc().IsHardReg() &&
          ExtractNonVolatileSpMem(pat.SetDest(), &save_off, &save_sz) && save_off >= 0 &&
          save_off < tsize) {
        const int saved_reg = pat.SetSrc().RegNo();
        const int nw = std::max(1, StackSlotHardRegNregs(saved_reg, pat.SetSrc().mode, gp64, fp64));
        bool already_touched = false;
        for (int w = 0; w < nw; ++w) {
          if (written_or_saved_regs.contains(saved_reg + w)) {
            already_touched = true;
            break;
          }
        }
        if (!already_touched && ((saved_reg >= 16 && saved_reg <= 23) || saved_reg == 30 ||
                                 saved_reg == 31 || (saved_reg >= 52 && saved_reg <= 63))) {
          pscan.prologue_save_indices.insert(i);
          pscan.prologue_save_offsets.insert(save_off);
          pscan.min_prologue_save_off =
              std::min(pscan.min_prologue_save_off, static_cast<int>(save_off));
          for (int w = 0; w < nw; ++w) {
            written_or_saved_regs.insert(saved_reg + w);
            if (saved_reg + w < 32) {
              saved_gprs.insert(saved_reg + w);
            } else if (saved_reg + w < 64) {
              saved_fprs.insert(saved_reg + w);
            }
          }
        }
      }
      std::array<bool, kFirstPseudoRegno> written{};
      CollectWrittenHardRegWords(pat, gp64, fp64, /*reg_renumber=*/nullptr, &written);
      for (int w = 0; w < kFirstPseudoRegno; ++w) {
        if (written[w]) {
          written_or_saved_regs.insert(w);
        }
      }
      if (in_slot) {
        break;
      }
    }
  } else if (cfg.sideband.frame_size_bytes > 0 || cfg.sideband.outgoing_args_size > 0) {
    pscan.min_prologue_save_off = cfg.sideband.outgoing_args_size + cfg.sideband.frame_size_bytes;
  }

  pscan.all_saved_gprs_16_23 = true;
  for (int r = 16; r <= 23; ++r) {
    if (!saved_gprs.contains(r)) {
      pscan.all_saved_gprs_16_23 = false;
      break;
    }
  }
  pscan.all_saved_gprs_used =
      pscan.all_saved_gprs_16_23 && (cfg.sideband.frame_pointer_needed || saved_gprs.contains(30));
  pscan.all_saved_fprs_used = true;
  for (int r = 52; r <= 62; r += 2) {
    if (!saved_fprs.contains(r)) {
      pscan.all_saved_fprs_used = false;
      break;
    }
  }
  return pscan;
}

// Phase 2 of `ClassifyPostReloadFrameSlots`: scans all non-prologue `$sp`
// accesses in `[0, min_prologue_save_off)` and records invalidated 8-byte
// spill buckets (`function.c:667-728`, `reload1.c:663, 2352-2360`).
PostReloadSpScan ScanPostReloadSpAccesses(
    const std::vector<std::vector<RtlPatternAndNotes>>& parsed_blocks,
    const PostReloadPrologueScan& pscan) {
  PostReloadSpScan scan;
  const size_t n_blocks = parsed_blocks.size();
  const int min_prologue_save_off = pscan.min_prologue_save_off;

  auto scan_non_mem_sp = [&](const auto& self, const RtlExpr& e, bool inside_mem) -> void {
    if (e.op == RtlOp::kMem) {
      for (const RtlExpr& ch : e.children) {
        self(self, ch, /*inside_mem=*/true);
      }
      return;
    }
    if (!inside_mem && e.op == RtlOp::kPlus && e.children.size() == 2 &&
        e.children[0].IsHardReg() && e.children[0].RegNo() == kStackPointerRegno &&
        e.children[1].IsConstInt()) {
      const int64_t off = e.children[1].int_val;
      if (off >= 0 && off < min_prologue_save_off) {
        scan.invalidated_buckets.insert((off / kMipsSpillSlotBucketBytes) *
                                        kMipsSpillSlotBucketBytes);
      }
    }
    for (const RtlExpr& ch : e.children) {
      self(self, ch, inside_mem);
    }
  };

  for (size_t b = 0; b < n_blocks; ++b) {
    for (size_t i = 0; i < parsed_blocks[b].size(); ++i) {
      if (b == 0 && ((pscan.found_sp_dec && i <= pscan.sp_dec_idx) ||
                     pscan.prologue_save_indices.contains(i))) {
        continue;
      }
      const RtlExpr& pat = parsed_blocks[b][i].pattern;
      pat.Visit([&](const RtlExpr& n) {
        if (n.op == RtlOp::kCall) {
          scan.has_any_call = true;
          if (n.children.size() >= 2 && n.children[1].IsConstInt()) {
            scan.max_call_arg_bytes =
                std::max(scan.max_call_arg_bytes, static_cast<int>(n.children[1].int_val));
          }
        }
      });
      scan_non_mem_sp(scan_non_mem_sp, pat, /*inside_mem=*/false);
      pat.Visit([&](const RtlExpr& n) {
        if (n.op != RtlOp::kMem) {
          return;
        }
        int64_t off = 0;
        int64_t sz = 0;
        if (!ExtractNonVolatileSpMem(n, &off, &sz)) {
          if (n.children.size() == 1 &&
              ((n.children[0].IsHardReg() && n.children[0].RegNo() == kStackPointerRegno) ||
               (n.children[0].op == RtlOp::kPlus && n.children[0].children.size() == 2 &&
                n.children[0].children[0].IsHardReg() &&
                n.children[0].children[0].RegNo() == kStackPointerRegno))) {
            for (int64_t bk = 0; bk < min_prologue_save_off; bk += kMipsSpillSlotBucketBytes) {
              scan.invalidated_buckets.insert(bk);
            }
          }
          return;
        }
        if (pat.IsSet() && &pat.SetSrc() == &n && pat.SetDest().IsHardReg() && !n.flags.in_struct) {
          scan.read_back_sp_offsets.insert(off);
        }
        if (off < 0 || off >= min_prologue_save_off) {
          return;
        }
        const int64_t bk = (off / kMipsSpillSlotBucketBytes) * kMipsSpillSlotBucketBytes;
        // Compiler-allocated reload/caller-save spill slots (`function.c:667-728`,
        // `reload1.c:2352-2360`) never carry `MEM_IN_STRUCT_P` (`mem/s`).
        if (n.flags.in_struct || sz <= 0 ||
            ((off + sz - 1) / kMipsSpillSlotBucketBytes) * kMipsSpillSlotBucketBytes != bk) {
          scan.invalidated_buckets.insert(bk);
          return;
        }
        const bool is_simple_store = pat.IsSet() && &pat.SetDest() == &n &&
                                     pat.SetSrc().IsHardReg() && !pat.SetSrc().flags.integrated;
        const bool is_simple_load = pat.IsSet() && &pat.SetSrc() == &n &&
                                    pat.SetDest().IsHardReg() && !pat.SetDest().flags.integrated;
        PostReloadSpOffSummary& sum = scan.off_map[off];
        if (sum.mode == RtlMachineMode::kNone) {
          sum.mode = n.mode;
          sum.sz = sz;
        } else if (sum.mode != n.mode || sum.sz != sz) {
          scan.invalidated_buckets.insert(bk);
        }
        if (is_simple_store) {
          ++sum.n_stores;
          sum.store_locs.emplace_back(b, i);
          const int r = pat.SetSrc().RegNo();
          sum.uniform_reg = (sum.uniform_reg == -2) ? r : (sum.uniform_reg == r ? r : -1);
        } else if (is_simple_load) {
          ++sum.n_loads;
          sum.load_locs.emplace_back(b, i);
          const int r = pat.SetDest().RegNo();
          sum.uniform_reg = (sum.uniform_reg == -2) ? r : (sum.uniform_reg == r ? r : -1);
        } else {
          sum.all_reg_moves = false;
          scan.invalidated_buckets.insert(bk);
        }
      });
    }
  }
  return scan;
}

bool IsValidPostReloadCallerSaveOffset(
    const RtlControlFlowGraph& cfg,
    const std::vector<std::vector<RtlPatternAndNotes>>& parsed_blocks,
    const PostReloadPrologueScan& pscan, const PostReloadSpScan& scan,
    const absl::btree_map<int64_t, std::vector<int64_t>>& bucket_offsets,
    const absl::btree_set<int64_t>& matched_cs_offsets, bool had_bound_conflict,
    const PostReloadFrameSlotOptions& options, bool gp64, bool fp64, int64_t off,
    const PostReloadSpOffSummary& sum) {
  const int64_t bk = (off / kMipsSpillSlotBucketBytes) * kMipsSpillSlotBucketBytes;
  if (scan.invalidated_buckets.contains(bk) || !sum.all_reg_moves || sum.n_stores < 1 ||
      sum.n_loads < 1 || !IsMipsCallerSavableHardReg(sum.uniform_reg)) {
    return false;
  }
  const int cs_r = sum.uniform_reg;
  const int cs_nw = std::max(1, StackSlotHardRegNregs(cs_r, sum.mode, gp64, fp64));
  auto reads_any = [&](const RtlExpr& expr) -> bool {
    for (int w = 0; w < cs_nw; ++w) {
      if (ExprReadsHardRegWord(expr, cs_r + w, gp64, fp64)) {
        return true;
      }
    }
    return false;
  };
  auto fusage_reads_any = [&](const RtlPatternAndNotes& pn) -> bool {
    for (int w = 0; w < cs_nw; ++w) {
      if (CallInsnFusageReadsReg(pn, cs_r + w, gp64, fp64)) {
        return true;
      }
    }
    return false;
  };
  auto is_live_in_block = [&](size_t b) -> bool {
    if (options.live_in_masks != nullptr && options.live_in_masks->size() == parsed_blocks.size()) {
      for (int w = 0; w < cs_nw; ++w) {
        if (cs_r + w < 64 && (((*options.live_in_masks)[b] & (uint64_t{1} << (cs_r + w))) != 0)) {
          return true;
        }
      }
      return false;
    }
    const auto lit = cfg.sideband.basic_block_live_at_start.find(static_cast<int>(b));
    if (lit == cfg.sideband.basic_block_live_at_start.end()) {
      return false;
    }
    for (int w = 0; w < cs_nw; ++w) {
      if (lit->second.contains(cs_r + w)) {
        return true;
      }
    }
    return false;
  };

  for (const auto& [b, s_idx] : sum.store_locs) {
    bool found_call = false;
    for (size_t k = s_idx + 1; k < parsed_blocks[b].size(); ++k) {
      const RtlPatternAndNotes& pn = parsed_blocks[b][k];
      if (ContainsCallInExpr(pn.pattern)) {
        if (fusage_reads_any(pn) || reads_any(pn.pattern)) {
          return false;
        }
        found_call = true;
        break;
      }
      if (reads_any(pn.pattern) || InsnWritesHardRegRange(pn.pattern, cs_r, cs_nw, gp64, fp64)) {
        return false;
      }
    }
    if (!found_call) {
      return false;
    }
    const bool bank_exhausted = (cs_r < 32) ? pscan.all_saved_gprs_used : pscan.all_saved_fprs_used;
    if (bucket_offsets.at(bk).size() == 1 && bank_exhausted &&
        (sum.sz != 4 || (off % kMipsSpillSlotBucketBytes) != 0)) {
      bool read_before_save = false;
      for (size_t prev = s_idx; prev > 0; --prev) {
        const RtlExpr& ppat = parsed_blocks[b][prev - 1].pattern;
        const bool reads = reads_any(ppat);
        const bool writes = InsnWritesHardRegRange(ppat, cs_r, cs_nw, gp64, fp64);
        if (reads && !writes) {
          read_before_save = true;
          break;
        }
        if (writes) {
          break;
        }
      }
      if (!read_before_save && !is_live_in_block(b)) {
        return false;
      }
    }
  }
  for (const auto& [b, l_idx] : sum.load_locs) {
    bool found_call = false;
    for (size_t prev = l_idx; prev > 0; --prev) {
      const RtlExpr& ppat = parsed_blocks[b][prev - 1].pattern;
      if (ContainsCallInExpr(ppat)) {
        if (InsnWritesHardRegRange(ppat, cs_r, cs_nw, gp64, fp64)) {
          return false;
        }
        found_call = true;
        break;
      }
      if (reads_any(ppat) || InsnWritesHardRegRange(ppat, cs_r, cs_nw, gp64, fp64)) {
        return false;
      }
    }
    if (!found_call) {
      return false;
    }
  }
  return matched_cs_offsets.contains(off) || !had_bound_conflict;
}

uint64_t StackSlotRegBitMask(int regno, RtlMachineMode mode, bool gp64, bool fp64) {
  if (regno < 0 || regno >= 64) {
    return 0;
  }
  const int nregs = std::max(1, StackSlotHardRegNregs(regno, mode, gp64, fp64));
  uint64_t mask = 0;
  for (int i = 0; i < nregs && regno + i < 64; ++i) {
    mask |= (uint64_t{1} << (regno + i));
  }
  return mask;
}

bool ExtractNonVolatileSpOrFpMem(const RtlExpr& mem, int* out_base, int64_t* out_off,
                                 int64_t* out_sz) {
  if (mem.op != RtlOp::kMem || mem.flags.volatil || mem.children.size() != 1) {
    return false;
  }
  const RtlExpr& addr = mem.children[0];
  int base = -1;
  int64_t off = 0;
  if (const auto sp_off = ExtractStackBaseOffset(addr, kStackPointerRegno); sp_off.has_value()) {
    base = kStackPointerRegno;
    off = *sp_off;
  } else if (const auto fp_off = ExtractStackBaseOffset(addr, kFramePointerRegno);
             fp_off.has_value()) {
    base = kFramePointerRegno;
    off = *fp_off;
  } else {
    return false;
  }
  if (off < 0) {
    return false;
  }
  const int sz = StackSlotModeByteSize(mem.mode);
  if (sz <= 0) {
    return false;
  }
  *out_base = base;
  *out_off = off;
  *out_sz = sz;
  return true;
}

}  // namespace

PostReloadFrameSlotClassification ClassifyPostReloadFrameSlots(
    const RtlControlFlowGraph& cfg,
    const std::vector<std::vector<RtlPatternAndNotes>>& parsed_blocks, bool gp64, bool fp64,
    const PostReloadFrameSlotOptions& options) {
  PostReloadFrameSlotClassification out;
  if (parsed_blocks.empty()) {
    return out;
  }

  const PostReloadPrologueScan pscan =
      ScanPostReloadPrologueFrame(cfg, parsed_blocks, gp64, fp64, options);
  out.found_sp_dec = pscan.found_sp_dec;
  out.sp_dec_idx = pscan.sp_dec_idx;
  out.min_prologue_save_off = pscan.min_prologue_save_off;
  out.prologue_save_indices = pscan.prologue_save_indices;
  out.prologue_save_offsets = pscan.prologue_save_offsets;

  if (cfg.sideband.frame_pointer_needed ||
      (!pscan.found_sp_dec && cfg.sideband.frame_size_bytes <= 0) ||
      pscan.min_prologue_save_off <= 0) {
    return out;
  }

  const PostReloadSpScan scan = ScanPostReloadSpAccesses(parsed_blocks, pscan);
  out.read_back_sp_offsets = scan.read_back_sp_offsets;

  // Classify Zone-2 `caller-save` pairs (`caller-save.c:249-340, 349-509, 646-770`).
  const int min_reg_parm_bytes = gp64 ? 32 : 16;
  int eff_outgoing_args = std::max(0, cfg.sideband.outgoing_args_size);
  if (eff_outgoing_args == 0 && scan.has_any_call) {
    const int inferred =
        (scan.max_call_arg_bytes > 0)
            ? std::max(min_reg_parm_bytes, AlignMipsStackBytes(scan.max_call_arg_bytes))
            : std::min(min_reg_parm_bytes, pscan.min_prologue_save_off);
    eff_outgoing_args = std::min(inferred, pscan.min_prologue_save_off);
  }
  const int eff_frame_size = std::max(0, pscan.min_prologue_save_off - eff_outgoing_args);
  if (scan.has_any_call && eff_frame_size > 0) {
    const CallerSaveMatchOptions cs_opts{
        .frame_pointer_needed = false,
        .frame_size_bytes = eff_frame_size,
        .outgoing_args_size = eff_outgoing_args,
        .gp64 = gp64,
        .fp64 = fp64,
        .opt_caller_saves_enabled = true,
    };
    out.caller_save_classification = ClassifyCallerSavePairsAcrossCfg(parsed_blocks, cs_opts);
  }

  absl::btree_map<int64_t, std::vector<int64_t>> bucket_offsets;
  for (const auto& [off, _] : scan.off_map) {
    bucket_offsets[(off / kMipsSpillSlotBucketBytes) * kMipsSpillSlotBucketBytes].push_back(off);
  }
  absl::btree_set<int64_t> matched_cs_offsets;
  for (const auto& [_, bound] : out.caller_save_classification.hr_slot_bounds) {
    matched_cs_offsets.insert(bound.offset);
  }

  const int64_t prologue_bucket =
      (pscan.min_prologue_save_off / kMipsSpillSlotBucketBytes) * kMipsSpillSlotBucketBytes;
  int64_t min_caller_save_bucket = prologue_bucket;
  int64_t max_caller_save_bucket = -1;
  absl::btree_map<int, StackSlotBound> candidate_cs_bounds;
  std::vector<int64_t> candidate_cs_buckets;
  bool cs_bounds_consistent = true;
  for (const auto& [bk, offs] : bucket_offsets) {
    if (scan.invalidated_buckets.contains(bk) || offs.empty()) {
      continue;
    }
    bool bucket_ok = true;
    for (size_t idx = 0; idx < offs.size(); ++idx) {
      if (!IsValidPostReloadCallerSaveOffset(
              cfg, parsed_blocks, pscan, scan, bucket_offsets, matched_cs_offsets,
              out.caller_save_classification.had_bound_conflict, options, gp64, fp64, offs[idx],
              scan.off_map.at(offs[idx]))) {
        bucket_ok = false;
        break;
      }
      if (idx + 1 < offs.size() && offs[idx] + scan.off_map.at(offs[idx]).sz > offs[idx + 1]) {
        bucket_ok = false;
        break;
      }
    }
    if (bucket_ok) {
      for (int64_t o : offs) {
        const PostReloadSpOffSummary& sum = scan.off_map.at(o);
        const StackSlotBound bound{.offset = o, .byte_size = static_cast<int>(sum.sz)};
        auto [it, inserted] = candidate_cs_bounds.try_emplace(sum.uniform_reg, bound);
        if (!inserted && it->second != bound) {
          cs_bounds_consistent = false;
        }
      }
      candidate_cs_buckets.push_back(bk);
    }
  }
  if (cs_bounds_consistent && VerifyMonotonicCallerSaveLayout(candidate_cs_bounds)) {
    for (int64_t bk : candidate_cs_buckets) {
      for (int64_t o : bucket_offsets.at(bk)) {
        out.caller_save_offsets.insert(o);
      }
      min_caller_save_bucket = std::min(min_caller_save_bucket, bk);
      max_caller_save_bucket = std::max(max_caller_save_bucket, bk);
    }
  }

  // Identify Zone-1 (`reload1.c:663, 2352`) and Zone-3 (`reload1.c:1446, 2352`)
  // 8-byte aligned big-endian `alter_reg` spill slots (`function.c:682-704`).
  auto try_add_spill_bucket = [&](int64_t bk) -> bool {
    if (scan.invalidated_buckets.contains(bk)) {
      return false;
    }
    const auto bit = bucket_offsets.find(bk);
    if (bit == bucket_offsets.end()) {
      return pscan.all_saved_gprs_used || pscan.all_saved_fprs_used || pscan.all_saved_gprs_16_23;
    }
    if (bit->second.size() != 1) {
      return false;
    }
    const int64_t off = bit->second[0];
    const PostReloadSpOffSummary& sum = scan.off_map.at(off);
    if (!sum.all_reg_moves || sum.n_stores < 1 || sum.n_loads < 1 ||
        off != bk + (kMipsSpillSlotBucketBytes - sum.sz)) {
      return false;
    }
    const bool is_fp = (sum.mode == RtlMachineMode::kSf || sum.mode == RtlMachineMode::kDf);
    const bool is_di_gpr = (!gp64 && sum.mode == RtlMachineMode::kDi);
    if (is_fp ? !pscan.all_saved_fprs_used
              : (is_di_gpr ? !pscan.all_saved_gprs_16_23 : !pscan.all_saved_gprs_used)) {
      return false;
    }
    out.proven_reload_spill_offsets.insert(off);
    return true;
  };

  const int64_t spill_outgoing_floor = (options.min_outgoing_args_override >= 0)
                                           ? options.min_outgoing_args_override
                                           : std::max<int64_t>(0, cfg.sideband.outgoing_args_size);
  const int64_t min_spill_bucket =
      ((spill_outgoing_floor + 7) / kMipsSpillSlotBucketBytes) * kMipsSpillSlotBucketBytes;
  for (int64_t bk = min_caller_save_bucket - kMipsSpillSlotBucketBytes; bk >= min_spill_bucket;
       bk -= kMipsSpillSlotBucketBytes) {
    if (!try_add_spill_bucket(bk)) {
      break;
    }
  }
  if (max_caller_save_bucket >= 0) {
    for (int64_t bk = max_caller_save_bucket + kMipsSpillSlotBucketBytes; bk < prologue_bucket;
         bk += kMipsSpillSlotBucketBytes) {
      if (!try_add_spill_bucket(bk)) {
        break;
      }
    }
  }
  return out;
}

bool IsNonPrologueNonSpillSpStore(const RtlExpr& pat,
                                  const PostReloadFrameSlotClassification& slots) {
  if (!pat.IsSet() || !pat.SetDest().IsMem() || pat.SetDest().children.empty()) {
    return false;
  }
  const RtlExpr& dst = pat.SetDest();
  const int sz = StackSlotModeByteSize(dst.mode);
  const std::optional<int64_t> off =
      ExtractStackBaseOffset(dst.children[0], /*base_regno=*/kStackPointerRegno);
  if (!off.has_value()) {
    return false;
  }
  if (slots.prologue_save_offsets.contains(*off)) {
    return false;
  }
  return dst.flags.in_struct || dst.flags.volatil || sz <= 0 || sz > kMipsSpillSlotBucketBytes ||
         (*off % kMipsSpillSlotBucketBytes) != (kMipsSpillSlotBucketBytes - sz) ||
         !slots.read_back_sp_offsets.contains(*off);
}

std::vector<std::vector<uint64_t>> ComputeCallerSavedArgMasksForCallFusage(
    const std::vector<std::vector<RtlPatternAndNotes>>& top_level_blocks, bool caller_saves_enabled,
    bool gp64, bool fp64) {
  const size_t n_blocks = top_level_blocks.size();
  std::vector<std::vector<uint64_t>> out(n_blocks);
  for (size_t b = 0; b < n_blocks; ++b) {
    out[b].assign(top_level_blocks[b].size(), 0);
  }
  if (!caller_saves_enabled) {
    return out;
  }

  constexpr uint64_t kArgRegMask = (uint64_t{1} << 4) | (uint64_t{1} << 5) | (uint64_t{1} << 6) |
                                   (uint64_t{1} << 7) | (uint64_t{1} << 44) | (uint64_t{1} << 45) |
                                   (uint64_t{1} << 46) | (uint64_t{1} << 47);

  auto match_arg_save = [&](const RtlExpr& pat, int* out_base, int64_t* out_off, int64_t* out_sz,
                            int* out_reg, RtlMachineMode* out_mode) -> bool {
    if (!pat.IsSet()) return false;
    const RtlExpr& dst = pat.SetDest();
    const RtlExpr& src = pat.SetSrc();
    if (dst.op != RtlOp::kMem || dst.flags.Any() || src.op != RtlOp::kReg || src.flags.Any() ||
        dst.mode != src.mode) {
      return false;
    }
    const int r = src.RegNo();
    const uint64_t bits = StackSlotRegBitMask(r, src.mode, gp64, fp64);
    if (bits == 0 || (bits & ~kArgRegMask) != 0) {
      return false;
    }
    if (!ExtractNonVolatileSpOrFpMem(dst, out_base, out_off, out_sz) || *out_off < 16) {
      return false;
    }
    *out_reg = r;
    *out_mode = src.mode;
    return true;
  };

  auto match_arg_restore = [&](const RtlExpr& pat, int* out_base, int64_t* out_off, int64_t* out_sz,
                               int* out_reg, RtlMachineMode* out_mode) -> bool {
    if (!pat.IsSet()) return false;
    const RtlExpr& dst = pat.SetDest();
    const RtlExpr& src = pat.SetSrc();
    if (dst.op != RtlOp::kReg || dst.flags.Any() || src.op != RtlOp::kMem || src.flags.Any() ||
        dst.mode != src.mode) {
      return false;
    }
    const int r = dst.RegNo();
    const uint64_t bits = StackSlotRegBitMask(r, dst.mode, gp64, fp64);
    if (bits == 0 || (bits & ~kArgRegMask) != 0) {
      return false;
    }
    if (!ExtractNonVolatileSpOrFpMem(src, out_base, out_off, out_sz) || *out_off < 16) {
      return false;
    }
    *out_reg = r;
    *out_mode = dst.mode;
    return true;
  };

  struct SlotAccess {
    int base = -1;
    int64_t off = 0;
    int64_t sz = 0;
    int reg = -1;
    RtlMachineMode mode = RtlMachineMode::kNone;
    bool is_save = false;
    bool is_restore = false;
  };
  std::vector<SlotAccess> all_stack_accesses;
  absl::btree_set<int64_t> addr_taken_offsets;
  bool has_volatile_stack_mem = false;

  auto scan_non_mem_addrs = [&](const auto& self, const RtlExpr& expr, bool top_sp_fp_set) -> void {
    if (expr.op == RtlOp::kMem) {
      if (expr.flags.volatil && !expr.children.empty()) {
        const RtlExpr& a = expr.children[0];
        if ((a.op == RtlOp::kReg &&
             (a.RegNo() == kStackPointerRegno || a.RegNo() == kFramePointerRegno)) ||
            (a.op == RtlOp::kPlus && !a.children.empty() && a.children[0].op == RtlOp::kReg &&
             (a.children[0].RegNo() == kStackPointerRegno ||
              a.children[0].RegNo() == kFramePointerRegno))) {
          has_volatile_stack_mem = true;
        }
      }
      return;
    }
    if (!top_sp_fp_set && expr.op == RtlOp::kPlus && expr.children.size() == 2 &&
        expr.children[0].op == RtlOp::kReg &&
        (expr.children[0].RegNo() == kStackPointerRegno ||
         expr.children[0].RegNo() == kFramePointerRegno) &&
        expr.children[1].op == RtlOp::kConstInt) {
      addr_taken_offsets.insert(expr.children[1].IntVal());
      return;
    }
    for (const RtlExpr& ch : expr.children) {
      self(self, ch, false);
    }
  };

  auto inspect_elem_pat = [&](const RtlExpr& pat) {
    const bool is_sp_fp_set = pat.IsSet() && pat.SetDest().op == RtlOp::kReg &&
                              (pat.SetDest().RegNo() == kStackPointerRegno ||
                               pat.SetDest().RegNo() == kFramePointerRegno);
    scan_non_mem_addrs(scan_non_mem_addrs, pat, is_sp_fp_set);

    int base = -1;
    int64_t off = 0;
    int64_t sz = 0;
    int reg = -1;
    RtlMachineMode mode = RtlMachineMode::kNone;
    if (match_arg_save(pat, &base, &off, &sz, &reg, &mode)) {
      all_stack_accesses.push_back({base, off, sz, reg, mode, true, false});
      return;
    }
    if (match_arg_restore(pat, &base, &off, &sz, &reg, &mode)) {
      all_stack_accesses.push_back({base, off, sz, reg, mode, false, true});
      return;
    }
    pat.Visit([&](const RtlExpr& n) {
      int mb = -1;
      int64_t mo = 0;
      int64_t ms = 0;
      if (ExtractNonVolatileSpOrFpMem(n, &mb, &mo, &ms)) {
        all_stack_accesses.push_back({mb, mo, ms, -1, RtlMachineMode::kNone, false, false});
      }
    });
  };

  for (size_t b = 0; b < n_blocks; ++b) {
    for (const RtlPatternAndNotes& pn : top_level_blocks[b]) {
      if (pn.pattern.op == RtlOp::kSequence && pn.pattern.children.size() == 2 &&
          !pn.pattern.children[0].children.empty() && !pn.pattern.children[1].children.empty()) {
        inspect_elem_pat(pn.pattern.children[0].children[0]);
        inspect_elem_pat(pn.pattern.children[1].children[0]);
      } else {
        inspect_elem_pat(pn.pattern);
      }
    }
  }
  if (has_volatile_stack_mem) {
    return out;
  }

  struct PureCsSlot {
    int base = -1;
    int64_t off = 0;
    int64_t sz = 0;
    int reg = -1;
    RtlMachineMode mode = RtlMachineMode::kNone;
  };
  std::vector<PureCsSlot> pure_slots;
  for (const SlotAccess& cand : all_stack_accesses) {
    if (!cand.is_save || addr_taken_offsets.contains(cand.off)) {
      continue;
    }
    bool already_added = false;
    for (const PureCsSlot& ps : pure_slots) {
      if (ps.base == cand.base && ps.off == cand.off && ps.sz == cand.sz) {
        already_added = true;
        break;
      }
    }
    if (already_added) {
      continue;
    }
    bool pure = true;
    bool saw_restore = false;
    for (const SlotAccess& other : all_stack_accesses) {
      if (other.off < cand.off + cand.sz && cand.off < other.off + other.sz) {
        if ((!other.is_save && !other.is_restore) || other.base != cand.base ||
            other.off != cand.off || other.sz != cand.sz || other.reg != cand.reg ||
            other.mode != cand.mode) {
          pure = false;
          break;
        }
        if (other.is_restore) {
          saw_restore = true;
        }
      }
    }
    if (pure && saw_restore) {
      pure_slots.push_back({cand.base, cand.off, cand.sz, cand.reg, cand.mode});
    }
  }
  if (pure_slots.empty()) {
    return out;
  }

  struct FlatElem {
    const RtlExpr* pat = nullptr;
    size_t insn_idx = 0;
    bool is_call = false;
    bool is_target_call = false;
  };
  for (size_t b = 0; b < n_blocks; ++b) {
    std::vector<FlatElem> flat;
    flat.reserve(top_level_blocks[b].size() * 2);
    for (size_t i = 0; i < top_level_blocks[b].size(); ++i) {
      const RtlPatternAndNotes& pn = top_level_blocks[b][i];
      if (pn.pattern.op == RtlOp::kSequence && pn.pattern.children.size() == 2 &&
          !pn.pattern.children[0].children.empty() && !pn.pattern.children[1].children.empty()) {
        const bool is_call_seq = (pn.pattern.children[0].op == RtlOp::kCallInsn);
        const RtlExpr* head_pat = &pn.pattern.children[0].children[0];
        const RtlExpr* slot_pat = &pn.pattern.children[1].children[0];
        if (is_call_seq) {
          flat.push_back({slot_pat, i, false, false});
          flat.push_back({head_pat, i, true, !pn.has_explicit_call_fusage});
        } else {
          flat.push_back({head_pat, i, false, false});
          flat.push_back({slot_pat, i, false, false});
        }
      } else {
        const bool is_call = ContainsCallInExpr(pn.pattern);
        flat.push_back({&pn.pattern, i, is_call, is_call && !pn.has_explicit_call_fusage});
      }
    }
    for (size_t pos = 0; pos < flat.size(); ++pos) {
      if (!flat[pos].is_target_call) {
        continue;
      }
      for (const PureCsSlot& slot : pure_slots) {
        const uint64_t arg_bits =
            StackSlotRegBitMask(slot.reg, slot.mode, gp64, fp64) & kArgRegMask;
        const int slot_nw = std::max(1, StackSlotHardRegNregs(slot.reg, slot.mode, gp64, fp64));
        bool found_pre_save = false;
        for (size_t rev = pos; rev > 0; --rev) {
          const FlatElem& prev = flat[rev - 1];
          int b_in = -1;
          int r_in = -1;
          int64_t o_in = 0;
          int64_t s_in = 0;
          RtlMachineMode m_in = RtlMachineMode::kNone;
          if (match_arg_save(*prev.pat, &b_in, &o_in, &s_in, &r_in, &m_in) && b_in == slot.base &&
              o_in == slot.off && r_in == slot.reg && m_in == slot.mode) {
            found_pre_save = true;
            break;
          }
          if (prev.is_call || InsnWritesHardRegRange(*prev.pat, slot.reg, slot_nw, gp64, fp64)) {
            break;
          }
        }
        if (!found_pre_save) {
          continue;
        }
        bool found_post_restore = false;
        for (size_t fwd = pos + 1; fwd < flat.size(); ++fwd) {
          const FlatElem& next = flat[fwd];
          int b_in = -1;
          int r_in = -1;
          int64_t o_in = 0;
          int64_t s_in = 0;
          RtlMachineMode m_in = RtlMachineMode::kNone;
          if (match_arg_restore(*next.pat, &b_in, &o_in, &s_in, &r_in, &m_in) &&
              b_in == slot.base && o_in == slot.off && r_in == slot.reg && m_in == slot.mode) {
            found_post_restore = true;
            break;
          }
          if (next.is_call || InsnWritesHardRegRange(*next.pat, slot.reg, slot_nw, gp64, fp64)) {
            break;
          }
        }
        if (found_post_restore) {
          out[b][flat[pos].insn_idx] |= arg_bits;
        }
      }
    }
  }
  return out;
}

absl::btree_set<int64_t> CollectProvenGprSpillOffsetsForCallFusage(
    const RtlControlFlowGraph& cfg,
    const std::vector<std::vector<RtlPatternAndNotes>>& top_level_blocks, bool gp64,
    int64_t effective_sp_local_limit, const absl::btree_set<int64_t>& addr_taken_sp_offsets) {
  absl::btree_set<int64_t> out;
  if (cfg.sideband.frame_pointer_needed || effective_sp_local_limit <= 0 ||
      !addr_taken_sp_offsets.empty() || top_level_blocks.empty()) {
    return out;
  }

  uint32_t saved_gpr_mask = 0;
  for (int r : cfg.sideband.saved_gpr_regnos) {
    if ((r >= 16 && r <= 23) || r == kFramePointerRegno) {
      saved_gpr_mask |= (uint32_t{1} << r);
    }
  }
  int b0_tsize = 0;
  bool saw_b0_sp_dec = false;
  auto inspect_b0 = [&](const RtlExpr& pat) -> bool {
    if (IsControlFlowBoundaryForCallerSave(pat)) {
      return false;
    }
    if (!saw_b0_sp_dec) {
      if (IsSpPrologueDecrement(pat, &b0_tsize)) {
        saw_b0_sp_dec = true;
      }
      return true;
    }
    if (pat.IsSet() && pat.SetDest().IsMem() && pat.SetDest().children.size() == 1 &&
        pat.SetSrc().IsReg()) {
      const int sr = pat.SetSrc().RegNo();
      if ((sr >= 16 && sr <= 23) || sr == kFramePointerRegno) {
        const auto off = ExtractStackBaseOffset(pat.SetDest().children[0], kStackPointerRegno);
        if (off.has_value() && *off >= 0 && *off < b0_tsize) {
          saved_gpr_mask |= (uint32_t{1} << sr);
        }
      }
    }
    return true;
  };
  for (const RtlPatternAndNotes& pn : top_level_blocks[0]) {
    if (pn.pattern.op == RtlOp::kSequence && pn.pattern.children.size() == 2 &&
        !pn.pattern.children[0].children.empty() && !pn.pattern.children[1].children.empty()) {
      if (!inspect_b0(pn.pattern.children[0].children[0]) ||
          !inspect_b0(pn.pattern.children[1].children[0])) {
        break;
      }
    } else if (!inspect_b0(pn.pattern)) {
      break;
    }
  }
  constexpr uint32_t kAllCalleeSavedGprsMask = 0x40ff0000u;
  if ((saved_gpr_mask & kAllCalleeSavedGprsMask) != kAllCalleeSavedGprsMask) {
    return out;
  }

  struct SlotStat {
    int n_stores = 0;
    int n_loads = 0;
    int64_t sz = 0;
    RtlMachineMode mode = RtlMachineMode::kNone;
    int uniform_reg = -2;
  };
  absl::btree_map<int64_t, SlotStat> slot_stats;
  absl::btree_map<int64_t, int64_t> bucket_unique_off;
  absl::btree_set<int64_t> bad_buckets;
  bool any_var_sp_mem = false;

  auto scan_pat = [&](const RtlExpr& pat) {
    pat.Visit([&](const RtlExpr& n) {
      if (any_var_sp_mem || n.op != RtlOp::kMem) {
        return;
      }
      if (n.children.size() != 1) {
        if (n.ContainsReg(kStackPointerRegno)) {
          any_var_sp_mem = true;
        }
        return;
      }
      const auto off_opt = ExtractStackBaseOffset(n.children[0], kStackPointerRegno);
      if (!off_opt.has_value()) {
        if (n.children[0].ContainsReg(kStackPointerRegno)) {
          any_var_sp_mem = true;
        }
        return;
      }
      const int64_t off = *off_opt;
      if (off < 0 || off >= effective_sp_local_limit) {
        return;
      }
      const int64_t sz = StackSlotModeByteSize(n.mode);
      const int64_t bk = (off / kMipsSpillSlotBucketBytes) * kMipsSpillSlotBucketBytes;
      if (n.flags.volatil || n.flags.in_struct || sz <= 0 ||
          ((off + sz - 1) / kMipsSpillSlotBucketBytes) * kMipsSpillSlotBucketBytes != bk) {
        bad_buckets.insert(bk);
        return;
      }
      const bool is_st = pat.IsSet() && &pat.SetDest() == &n && pat.SetSrc().IsReg() &&
                         !pat.SetSrc().flags.integrated;
      const bool is_ld = pat.IsSet() && &pat.SetSrc() == &n && pat.SetDest().IsReg() &&
                         !pat.SetDest().flags.integrated;
      if (!is_st && !is_ld) {
        bad_buckets.insert(bk);
        return;
      }
      if (const auto bit = bucket_unique_off.find(bk);
          bit != bucket_unique_off.end() && bit->second != off) {
        bad_buckets.insert(bk);
      } else {
        bucket_unique_off[bk] = off;
      }
      SlotStat& st = slot_stats[off];
      if (st.mode == RtlMachineMode::kNone) {
        st.mode = n.mode;
        st.sz = sz;
      } else if (st.mode != n.mode || st.sz != sz) {
        bad_buckets.insert(bk);
      }
      const int r = is_st ? pat.SetSrc().RegNo() : pat.SetDest().RegNo();
      st.uniform_reg = (st.uniform_reg == -2) ? r : (st.uniform_reg == r ? r : -1);
      if (is_st) {
        ++st.n_stores;
      } else {
        ++st.n_loads;
      }
    });
  };

  for (const auto& blk_pns : top_level_blocks) {
    for (const RtlPatternAndNotes& pn : blk_pns) {
      if (pn.pattern.op == RtlOp::kSequence && pn.pattern.children.size() == 2 &&
          !pn.pattern.children[0].children.empty() && !pn.pattern.children[1].children.empty()) {
        scan_pat(pn.pattern.children[0].children[0]);
        scan_pat(pn.pattern.children[1].children[0]);
      } else {
        scan_pat(pn.pattern);
      }
    }
  }
  if (any_var_sp_mem) {
    return out;
  }
  const int64_t min_spill_bk =
      ((std::max<int64_t>(gp64 ? 32 : 16, cfg.sideband.outgoing_args_size) + 7) /
       kMipsSpillSlotBucketBytes) *
      kMipsSpillSlotBucketBytes;
  for (const auto& [off, st] : slot_stats) {
    const int64_t bk = (off / kMipsSpillSlotBucketBytes) * kMipsSpillSlotBucketBytes;
    const bool valid_gpr_mode = (st.mode == RtlMachineMode::kSi && st.sz == 4 && off == bk + 4) ||
                                (gp64 && st.mode == RtlMachineMode::kDi && st.sz == 8 && off == bk);
    if (bk >= min_spill_bk && !bad_buckets.contains(bk) && valid_gpr_mode && st.n_stores >= 1 &&
        st.n_loads >= 1 && st.uniform_reg == -1) {
      out.insert(off);
    }
  }
  return out;
}

}  // namespace rom_nom_nom::lifter
