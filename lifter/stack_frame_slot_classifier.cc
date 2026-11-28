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

}  // namespace rom_nom_nom::lifter
