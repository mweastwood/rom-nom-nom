#include "lifter/invert_fill_eager_delay_slots.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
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
#include "lifter/hard_reg_dataflow.h"
#include "lifter/mips_idiom_utils.h"
#include "lifter/pipeline_search.h"
#include "lifter/reconstruct_hard_reg_liveness.h"
#include "lifter/reorg_model.h"
#include "lifter/rtl_cfg_utils.h"
#include "lifter/sched_model.h"
#include "lifter/sched_post_reload_bounds.h"

namespace rom_nom_nom::lifter {
namespace {

void TransferStrandedRegDeadToMovedInsn(std::vector<RtlPatternAndNotes>* seq, int first_passed,
                                        int moved_pos, const sched_model::MachineModel& mm,
                                        absl::btree_set<int>* mutated_out = nullptr);
void TransferStrandedRegDeadInBlockRange(RtlBasicBlock* blk, size_t first_passed, size_t moved_pos,
                                         const sched_model::MachineModel& mm,
                                         RtlPatternAndNotes* trailing_moved_pn = nullptr);

struct EagerStolenSlotSite {
  size_t block_idx = 0;
  size_t slot_idx = 0;
  std::optional<size_t> opposite_block_idx;
  bool is_cond_jump = true;
  bool thread_if_true = true;
  bool is_annulled = false;
  bool valid = true;
  std::string slot_text;
};

void ShiftEagerSitesOnInsert(std::vector<EagerStolenSlotSite>* sites, size_t insert_idx) {
  if (sites == nullptr) {
    return;
  }
  for (EagerStolenSlotSite& s : *sites) {
    if (!s.valid) {
      continue;
    }
    if (s.block_idx >= insert_idx) {
      ++s.block_idx;
    }
    if (s.opposite_block_idx.has_value() && *s.opposite_block_idx >= insert_idx) {
      ++(*s.opposite_block_idx);
    }
  }
}

void ShiftEagerSitesOnErase(std::vector<EagerStolenSlotSite>* sites, size_t erase_idx) {
  if (sites == nullptr) {
    return;
  }
  for (EagerStolenSlotSite& s : *sites) {
    if (!s.valid) {
      continue;
    }
    if (s.block_idx == erase_idx) {
      s.valid = false;
      continue;
    }
    if (s.block_idx > erase_idx) {
      --s.block_idx;
    }
    if (s.opposite_block_idx.has_value()) {
      if (*s.opposite_block_idx == erase_idx) {
        s.opposite_block_idx.reset();
        s.valid = false;
      } else if (*s.opposite_block_idx > erase_idx) {
        --(*s.opposite_block_idx);
      }
    }
  }
}

void InsertBlockAt(RtlControlFlowGraph* cfg, size_t insert_idx, RtlBasicBlock new_blk,
                   std::vector<EagerStolenSlotSite>* sites, BlockProvenance* provenance = nullptr,
                   const absl::btree_set<size_t>* explicit_sources = nullptr) {
  absl::btree_set<size_t> sources;
  if (explicit_sources != nullptr) {
    sources = *explicit_sources;
  } else if (provenance != nullptr && !provenance->empty()) {
    if (insert_idx < provenance->size()) {
      sources.insert((*provenance)[insert_idx].begin(), (*provenance)[insert_idx].end());
    }
    if (insert_idx > 0 && insert_idx - 1 < provenance->size()) {
      sources.insert((*provenance)[insert_idx - 1].begin(), (*provenance)[insert_idx - 1].end());
    }
  }
  ::rom_nom_nom::lifter::InsertBlockAt(cfg, insert_idx, std::move(new_blk), provenance, sources);
  ShiftEagerSitesOnInsert(sites, insert_idx);
}

void EraseBlockAt(RtlControlFlowGraph* cfg, size_t erase_idx,
                  std::vector<EagerStolenSlotSite>* sites = nullptr,
                  BlockProvenance* provenance = nullptr,
                  std::optional<size_t> merge_into_idx = std::nullopt) {
  cfg->rpo_blocks.erase(cfg->rpo_blocks.begin() + static_cast<ptrdiff_t>(erase_idx));
  if (provenance != nullptr && erase_idx < provenance->size()) {
    if (merge_into_idx.has_value() && *merge_into_idx < provenance->size() &&
        *merge_into_idx != erase_idx) {
      (*provenance)[*merge_into_idx].insert((*provenance)[erase_idx].begin(),
                                            (*provenance)[erase_idx].end());
    }
    provenance->erase(provenance->begin() + static_cast<ptrdiff_t>(erase_idx));
  }
  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    for (size_t& succ : cfg->rpo_blocks[b].successors) {
      if (succ > erase_idx) {
        --succ;
      }
    }
    for (size_t& t : cfg->rpo_blocks[b].addr_vec_targets) {
      if (t > erase_idx) {
        --t;
      }
    }
  }
  ShiftEagerSitesOnErase(sites, erase_idx);
}

bool IsRealActiveInsn(const RtlExpr& pat) {
  return pat.op != RtlOp::kNote && pat.op != RtlOp::kUse && pat.op != RtlOp::kClobber;
}

bool BlockFallsThroughToNext(const RtlControlFlowGraph& cfg,
                             const std::vector<std::vector<size_t>>& preds, size_t b) {
  if (b + 1 >= cfg.rpo_blocks.size()) {
    return false;
  }
  const auto& blk = cfg.rpo_blocks[b];
  if (std::find(blk.successors.begin(), blk.successors.end(), b + 1) == blk.successors.end()) {
    return false;
  }
  if (blk.instructions.empty()) {
    return true;
  }
  bool has_real_active = false;
  for (const std::string& insn_str : blk.instructions) {
    auto p = ParsePatternAndNotes(insn_str);
    if (p.ok() && IsRealActiveInsn(p->pattern)) {
      has_real_active = true;
      break;
    }
  }
  if (!has_real_active && !blk.has_label && b < preds.size() && preds[b].empty()) {
    return false;
  }
  auto parsed = ParsePatternAndNotes(blk.instructions.back());
  if (!parsed.ok()) {
    return false;
  }
  return !IsUncondJumpOrReturnOrTableJumpTopExpr(parsed->pattern);
}

bool IsAnyRegLiveAtBlockEntry(const RtlControlFlowGraph& out, absl::Span<const int> regs,
                              size_t start_b) {
  bool gp64 = false;
  bool fp64 = false;
  DetectMipsRegisterWidthFlags(out, /*profile=*/nullptr, &gp64, &fp64);

  auto is_reg_used_at_fn_exit = [&](int r, bool include_epilogue_delay) -> bool {
    if (include_epilogue_delay && out.sideband.epilogue_delay_pattern.has_value()) {
      auto ep = ParsePatternAndNotes(*out.sideband.epilogue_delay_pattern);
      if (ep.ok()) {
        if (ExprReferencesRegInSrcOrMem(ep->pattern, r)) {
          return true;
        }
        std::vector<int> ep_defs;
        CollectDefinedRegs(ep->pattern, &ep_defs);
        if (std::find(ep_defs.begin(), ep_defs.end(), r) != ep_defs.end()) {
          return false;
        }
      }
    }
    if (r == 29 || (r == 30 && out.sideband.frame_pointer_needed)) {
      return true;
    }
    if (r == 31) {
      return false;
    }
    bool integrated_ret_match = false;
    auto check_integrated_ret = [&](const RtlExpr& expr) {
      expr.Visit([&](const RtlExpr& node) {
        if (!node.IsReg() || !node.flags.integrated) {
          return;
        }
        const int ireg = node.RegNo();
        if (ireg != 2 && ireg != 3 && ireg != 32 && ireg != 33) {
          return;
        }
        const bool is_fp = (ireg >= 32);
        const bool wide_unit = is_fp ? fp64 : gp64;
        const int nregs =
            (!wide_unit && (node.mode == RtlMachineMode::kDi || node.mode == RtlMachineMode::kDf))
                ? 2
                : 1;
        if (r >= ireg && r < ireg + nregs) {
          integrated_ret_match = true;
        }
      });
    };
    if (out.sideband.epilogue_delay_pattern.has_value()) {
      auto ep = ParsePatternAndNotes(*out.sideband.epilogue_delay_pattern);
      if (ep.ok()) {
        check_integrated_ret(ep->pattern);
      }
    }
    for (const auto& blk : out.rpo_blocks) {
      for (const std::string& s : blk.instructions) {
        auto up = ParsePatternAndNotes(s);
        if (!up.ok()) {
          continue;
        }
        check_integrated_ret(up->pattern);
        if (integrated_ret_match) {
          return true;
        }
        if (up->pattern.op != RtlOp::kUse || up->pattern.children.empty() ||
            !up->pattern.children[0].IsReg()) {
          continue;
        }
        const int u_reg = up->pattern.children[0].RegNo();
        if (u_reg == 31) {
          continue;
        }
        const bool is_fp = (u_reg >= 32 && u_reg < 64);
        const bool wide_unit = is_fp ? fp64 : gp64;
        const RtlMachineMode m = up->pattern.children[0].mode;
        const int nregs =
            (!wide_unit && (m == RtlMachineMode::kDi || m == RtlMachineMode::kDf)) ? 2 : 1;
        if (r >= u_reg && r < u_reg + nregs) {
          return true;
        }
      }
    }
    return integrated_ret_match;
  };

  auto is_call_clobbered_reg = [](int r) -> bool {
    return r == 1 || (r >= 2 && r <= 15) || r == 24 || r == 25 || r == 31 || (r >= 32 && r <= 51);
  };
  auto is_call_arg_reg = [](int r) -> bool { return (r >= 4 && r <= 7) || (r >= 44 && r <= 47); };

  const size_t num_blocks = out.rpo_blocks.size();
  for (int r : regs) {
    if (start_b >= num_blocks) {
      continue;
    }
    std::vector<bool> visited(num_blocks, false);
    std::vector<size_t> worklist;
    visited[start_b] = true;
    worklist.push_back(start_b);
    for (size_t wl_idx = 0; wl_idx < worklist.size(); ++wl_idx) {
      const size_t cur_b = worklist[wl_idx];
      const auto& scan_blk = out.rpo_blocks[cur_b];
      bool killed = false;
      bool handled_succs = false;
      for (size_t idx = 0; idx < scan_blk.instructions.size(); ++idx) {
        const std::string& insn_s = scan_blk.instructions[idx];
        auto p = ParsePatternAndNotes(insn_s);
        if (!p.ok() || IsLoopHeaderNote(p->pattern) || p->pattern.op == RtlOp::kClobber) {
          continue;
        }
        if (p->pattern.op == RtlOp::kUse) {
          if (r != 31 && ExprReferencesRegInSrcOrMem(p->pattern, r)) {
            bool killed_before_exit = false;
            for (size_t j = idx + 1; j < scan_blk.instructions.size(); ++j) {
              auto q = ParsePatternAndNotes(scan_blk.instructions[j]);
              if (!q.ok() || IsLoopHeaderNote(q->pattern) || q->pattern.op == RtlOp::kClobber ||
                  q->pattern.op == RtlOp::kUse) {
                continue;
              }
              if (q->pattern.op == RtlOp::kSequence && q->pattern.children.size() == 2 &&
                  !q->pattern.children[0].flags.unchanging) {
                auto q0 = RtlPatternAndNotes::FromSequenceSubInsn(q->pattern.children[0]);
                auto q1 = RtlPatternAndNotes::FromSequenceSubInsn(q->pattern.children[1]);
                if (q0.ok() && q1.ok() && !ExprReferencesRegInSrcOrMem(q0->pattern, r) &&
                    !ExprReferencesRegInSrcOrMem(q1->pattern, r)) {
                  std::vector<int> q1_defs;
                  CollectDefinedRegs(q1->pattern, &q1_defs);
                  if (std::find(q1_defs.begin(), q1_defs.end(), r) != q1_defs.end()) {
                    killed_before_exit = true;
                  }
                }
              }
              break;
            }
            if (killed_before_exit) {
              killed = true;
              break;
            }
            return true;
          }
          continue;
        }
        if (p->pattern.op == RtlOp::kSequence && p->pattern.children.size() == 2) {
          const RtlExpr& s0 = p->pattern.children[0];
          const RtlExpr& s1 = p->pattern.children[1];
          auto sub0 = RtlPatternAndNotes::FromSequenceSubInsn(s0);
          auto sub1 = RtlPatternAndNotes::FromSequenceSubInsn(s1);
          if (sub0.ok() && ExprReferencesRegInSrcOrMem(sub0->pattern, r)) {
            return true;
          }
          if (sub1.ok() && ExprReferencesRegInSrcOrMem(sub1->pattern, r)) {
            return true;
          }
          std::vector<int> s1_defs;
          if (sub1.ok()) {
            CollectDefinedRegs(sub1->pattern, &s1_defs);
          }
          const bool s1_kills = std::find(s1_defs.begin(), s1_defs.end(), r) != s1_defs.end();
          if (s0.op == RtlOp::kCallInsn) {
            if (!s1_kills && is_call_arg_reg(r)) {
              return true;
            }
            if (s1_kills || is_call_clobbered_reg(r)) {
              killed = true;
              break;
            }
            continue;
          }
          if (sub0.ok() && (sub0->pattern.op == RtlOp::kReturn || IsReturnExpr(sub0->pattern))) {
            if (!s1_kills && is_reg_used_at_fn_exit(r, /*include_epilogue_delay=*/false)) {
              return true;
            }
            handled_succs = true;
            break;
          }
          if (!s0.flags.unchanging && s1_kills) {
            killed = true;
            break;
          }
          handled_succs = true;
          for (size_t succ : scan_blk.successors) {
            if (s0.flags.unchanging && s1.flags.in_struct && s1_kills && succ != cur_b + 1) {
              continue;
            }
            if (succ < num_blocks && !visited[succ]) {
              visited[succ] = true;
              worklist.push_back(succ);
            }
          }
          break;
        }
        if (p->pattern.op == RtlOp::kReturn || IsReturnExpr(p->pattern)) {
          if (is_reg_used_at_fn_exit(r, /*include_epilogue_delay=*/true)) {
            return true;
          }
          handled_succs = true;
          break;
        }
        if (ExprReferencesRegInSrcOrMem(p->pattern, r)) {
          return true;
        }
        std::vector<int> insn_defs;
        CollectDefinedRegs(p->pattern, &insn_defs);
        if (std::find(insn_defs.begin(), insn_defs.end(), r) != insn_defs.end()) {
          killed = true;
          break;
        }
        bool has_call = false;
        p->pattern.Visit([&](const RtlExpr& e) {
          if (e.op == RtlOp::kCall) {
            has_call = true;
          }
        });
        if (has_call) {
          if (is_call_arg_reg(r)) {
            return true;
          }
          if (is_call_clobbered_reg(r)) {
            killed = true;
            break;
          }
          continue;
        }
        if (IsAnyJumpOrReturnTopExpr(p->pattern)) {
          handled_succs = true;
          for (size_t succ : scan_blk.successors) {
            if (succ < num_blocks && !visited[succ]) {
              visited[succ] = true;
              worklist.push_back(succ);
            }
          }
          break;
        }
      }
      if (!killed && !handled_succs) {
        if (scan_blk.successors.empty()) {
          if (is_reg_used_at_fn_exit(r, /*include_epilogue_delay=*/true)) {
            return true;
          }
        } else {
          for (size_t succ : scan_blk.successors) {
            if (succ < num_blocks && !visited[succ]) {
              visited[succ] = true;
              worklist.push_back(succ);
            }
          }
        }
      }
    }
  }
  return false;
}

bool IsSlotKilledOnFallthrough(const RtlControlFlowGraph& out, const RtlExpr& slot_pat,
                               size_t start_ft_b) {
  if (!slot_pat.IsSet() || !slot_pat.SetDest().IsReg()) {
    return false;
  }
  bool has_volatile = false;
  slot_pat.Visit([&](const RtlExpr& e) {
    if (e.flags.volatil || e.op == RtlOp::kAsmInput || e.op == RtlOp::kUnspecVolatile) {
      has_volatile = true;
    }
  });
  if (has_volatile) {
    return false;
  }
  std::vector<int> remaining_defs;
  CollectDefinedRegs(slot_pat, &remaining_defs);
  if (remaining_defs.empty()) {
    return false;
  }
  auto is_call_clobbered_reg = [](int r) -> bool {
    return r == 1 || (r >= 2 && r <= 15) || r == 24 || r == 25 || r == 31 || (r >= 32 && r <= 51);
  };
  auto call_reads_reg = [](const RtlExpr& call_pat, int r) -> bool {
    return (r >= 4 && r <= 7) || (r >= 44 && r <= 47) || ExprReferencesRegInSrcOrMem(call_pat, r);
  };
  size_t cur_b = start_ft_b;
  for (int depth = 0; depth < 3 && cur_b < out.rpo_blocks.size(); ++depth) {
    const auto& scan_blk = out.rpo_blocks[cur_b];
    bool stop_chain = false;
    for (const std::string& ft_insn : scan_blk.instructions) {
      auto fp = ParsePatternAndNotes(ft_insn);
      if (!fp.ok() || IsLoopHeaderNote(fp->pattern) || fp->pattern.op == RtlOp::kClobber) {
        continue;
      }
      if (fp->pattern.op == RtlOp::kUse) {
        for (int r : remaining_defs) {
          if (r != 31 && ExprReferencesRegInSrcOrMem(fp->pattern, r)) {
            return false;
          }
        }
        continue;
      }
      if (fp->pattern.op == RtlOp::kSequence && fp->pattern.children.size() == 2) {
        const RtlExpr& s0 = fp->pattern.children[0];
        const RtlExpr& s1 = fp->pattern.children[1];
        auto sub0 = RtlPatternAndNotes::FromSequenceSubInsn(s0);
        auto sub1 = RtlPatternAndNotes::FromSequenceSubInsn(s1);
        if (!sub0.ok() || !sub1.ok()) {
          return false;
        }
        std::vector<int> sub1_defs;
        CollectDefinedRegs(sub1->pattern, &sub1_defs);
        if (s0.op == RtlOp::kCallInsn) {
          for (int r : remaining_defs) {
            if (ExprReferencesRegInSrcOrMem(sub1->pattern, r)) {
              return false;
            }
            const bool killed_by_delay =
                std::find(sub1_defs.begin(), sub1_defs.end(), r) != sub1_defs.end();
            if (!killed_by_delay && call_reads_reg(sub0->pattern, r)) {
              return false;
            }
          }
          remaining_defs.erase(std::remove_if(remaining_defs.begin(), remaining_defs.end(),
                                              [&](int r) {
                                                return is_call_clobbered_reg(r) ||
                                                       std::find(sub1_defs.begin(), sub1_defs.end(),
                                                                 r) != sub1_defs.end();
                                              }),
                               remaining_defs.end());
          if (remaining_defs.empty()) {
            return true;
          }
          continue;
        }
        for (int r : remaining_defs) {
          if (ExprReferencesRegInSrcOrMem(sub0->pattern, r)) {
            return false;
          }
        }
        if (!s0.flags.unchanging) {
          for (int r : remaining_defs) {
            if (ExprReferencesRegInSrcOrMem(sub1->pattern, r)) {
              return false;
            }
          }
          remaining_defs.erase(std::remove_if(remaining_defs.begin(), remaining_defs.end(),
                                              [&](int r) {
                                                return std::find(sub1_defs.begin(), sub1_defs.end(),
                                                                 r) != sub1_defs.end();
                                              }),
                               remaining_defs.end());
          if (remaining_defs.empty()) {
            return true;
          }
        }
        if (IsSimpleUncondJumpExpr(sub0->pattern) && !s0.flags.unchanging) {
          break;
        }
        return false;
      }
      if (IsSimpleUncondJumpExpr(fp->pattern)) {
        break;
      }
      bool has_call = false;
      fp->pattern.Visit([&](const RtlExpr& e) {
        if (e.op == RtlOp::kCall) {
          has_call = true;
        }
      });
      if (has_call) {
        for (int r : remaining_defs) {
          if (call_reads_reg(fp->pattern, r)) {
            return false;
          }
        }
        remaining_defs.erase(
            std::remove_if(remaining_defs.begin(), remaining_defs.end(), is_call_clobbered_reg),
            remaining_defs.end());
        if (remaining_defs.empty()) {
          return true;
        }
        continue;
      }
      if (!IsRealActiveInsn(fp->pattern) || IsAnyJumpOrReturnTopExpr(fp->pattern)) {
        stop_chain = true;
        break;
      }
      for (int r : remaining_defs) {
        if (ExprReferencesRegInSrcOrMem(fp->pattern, r)) {
          return false;
        }
      }
      std::vector<int> ft_defs;
      CollectDefinedRegs(fp->pattern, &ft_defs);
      remaining_defs.erase(
          std::remove_if(
              remaining_defs.begin(), remaining_defs.end(),
              [&](int r) { return std::find(ft_defs.begin(), ft_defs.end(), r) != ft_defs.end(); }),
          remaining_defs.end());
      if (remaining_defs.empty()) {
        return true;
      }
    }
    if (stop_chain || scan_blk.successors.size() != 1) {
      break;
    }
    cur_b = scan_blk.successors[0];
  }
  return false;
}

bool ExprHasMemOrVolatile(const RtlExpr& expr, bool ignore_reg_uservar = false) {
  bool found = false;
  expr.Visit([&](const RtlExpr& e) {
    // Per `rtl.h:499, 538` (`REG_USERVAR_P` vs `MEM_VOLATILE_P`), `volatil`
    // (`/v`) on a `REG` denotes a user variable, not a volatile side-effect.
    const bool is_volatil = e.flags.volatil && (!ignore_reg_uservar || e.op != RtlOp::kReg);
    if (e.op == RtlOp::kMem || is_volatil || e.op == RtlOp::kAsmInput ||
        e.op == RtlOp::kUnspecVolatile) {
      found = true;
    }
  });
  return found;
}

bool BlockHasZeroRealActiveInsns(const RtlBasicBlock& blk);

bool IsUncondTargetStealAfterCond(const RtlControlFlowGraph& out, size_t ub,
                                  const std::vector<std::vector<size_t>>& cur_preds,
                                  const std::vector<bool>& entered_with_filled_end_jump) {
  if (ub == 0 || ub >= out.rpo_blocks.size()) {
    return false;
  }
  const auto& ublk = out.rpo_blocks[ub];
  if (ublk.has_label || ublk.instructions.size() != 1 || ublk.successors.size() != 1 ||
      cur_preds[ub].size() != 1 || cur_preds[ub][0] != ub - 1) {
    return false;
  }
  auto uparsed = ParsePatternAndNotes(ublk.instructions[0]);
  if (!uparsed.ok() || uparsed->pattern.op != RtlOp::kSequence ||
      uparsed->pattern.children.size() != 2 ||
      uparsed->pattern.children[0].op != RtlOp::kJumpInsn ||
      uparsed->pattern.children[1].op != RtlOp::kInsn ||
      uparsed->pattern.children[1].flags.in_struct) {
    return false;
  }
  auto ujump = RtlPatternAndNotes::FromSequenceSubInsn(uparsed->pattern.children[0]);
  auto uslot = RtlPatternAndNotes::FromSequenceSubInsn(uparsed->pattern.children[1]);
  if (!ujump.ok() || !uslot.ok() || !IsSimpleUncondJumpExpr(ujump->pattern) ||
      !uslot->pattern.IsSet() || !uslot->pattern.SetDest().IsReg() ||
      ExprHasMemOrVolatile(uslot->pattern)) {
    return false;
  }
  const int ureg = static_cast<int>(uslot->pattern.SetDest().int_val);
  if (ureg <= 0) {
    return false;
  }
  for (const RtlRegNote& note : uslot->reg_notes) {
    if (note.kind == RtlMachineMode::kRegUnused && note.datum.IsReg() &&
        !note.datum.IsArgPointerReg() && note.datum.RegNo() == ureg) {
      return false;
    }
  }
  const size_t utarget_b = ublk.successors[0];
  const bool ureg_live_at_utarget =
      utarget_b < out.rpo_blocks.size() &&
      IsAnyRegLiveAtBlockEntry(out, absl::MakeConstSpan(&ureg, 1), utarget_b);
  const bool ureg_is_ret_reg = (ureg == 2 || ureg == 3 || ureg == 32 || ureg == 33);
  if (utarget_b < out.rpo_blocks.size() && !ureg_live_at_utarget &&
      !(ureg_is_ret_reg && out.rpo_blocks[utarget_b].successors.empty())) {
    return false;
  }
  if (utarget_b > 0 && utarget_b < out.rpo_blocks.size() && utarget_b - 1 != ub &&
      ureg_live_at_utarget) {
    const auto& ufall_blk = out.rpo_blocks[utarget_b - 1];
    const bool ufall_reaches_target =
        std::find(ufall_blk.successors.begin(), ufall_blk.successors.end(), utarget_b) !=
        ufall_blk.successors.end();
    bool ufall_falls_through = ufall_reaches_target && !ufall_blk.instructions.empty();
    if (ufall_falls_through) {
      auto uflast = ParsePatternAndNotes(ufall_blk.instructions.back());
      ufall_falls_through = uflast.ok() && !IsUncondJumpOrReturnOrTableJumpTopExpr(uflast->pattern);
    }
    if (ufall_falls_through) {
      for (size_t k = ufall_blk.instructions.size(); k > 0;) {
        --k;
        auto ufp = ParsePatternAndNotes(ufall_blk.instructions[k]);
        if (!ufp.ok() || IsLoopHeaderNote(ufp->pattern) || ufp->pattern.op == RtlOp::kUse ||
            ufp->pattern.op == RtlOp::kClobber) {
          continue;
        }
        bool has_call = false;
        ufp->pattern.Visit([&](const RtlExpr& n) {
          if (n.op == RtlOp::kCall) {
            has_call = true;
          }
        });
        if (has_call || IsAnyJumpOrReturnTopExpr(ufp->pattern)) {
          break;
        }
        std::vector<int> uf_defs;
        CollectDefinedRegs(ufp->pattern, &uf_defs);
        if (std::find(uf_defs.begin(), uf_defs.end(), ureg) != uf_defs.end()) {
          if (ufp->pattern != uslot->pattern) {
            return false;
          }
          break;
        }
      }
    }
  }
  const auto& pblk = out.rpo_blocks[ub - 1];
  if (pblk.successors.size() != 2 || pblk.instructions.empty()) {
    return false;
  }
  const size_t prev_target_b = (pblk.successors[0] == ub) ? pblk.successors[1] : pblk.successors[0];
  if (prev_target_b >= out.rpo_blocks.size() || prev_target_b == ub) {
    return false;
  }
  auto plast = ParsePatternAndNotes(pblk.instructions.back());
  if (!plast.ok()) {
    return false;
  }
  if (!entered_with_filled_end_jump[ub - 1] && IsCondJumpExpr(plast->pattern)) {
    const auto& pt_blk = out.rpo_blocks[prev_target_b];
    if (BlockHasZeroRealActiveInsns(pt_blk) && pt_blk.successors.empty() &&
        (ureg == 2 || ureg == 3 || ureg == 32 || ureg == 33)) {
      return false;
    }
    return !IsAnyRegLiveAtBlockEntry(out, absl::MakeConstSpan(&ureg, 1), prev_target_b);
  }
  if (plast->pattern.op == RtlOp::kSequence && plast->pattern.children.size() == 2 &&
      plast->pattern.children[0].op == RtlOp::kJumpInsn &&
      plast->pattern.children[1].op == RtlOp::kInsn) {
    auto pjump = RtlPatternAndNotes::FromSequenceSubInsn(plast->pattern.children[0]);
    auto pslot = RtlPatternAndNotes::FromSequenceSubInsn(plast->pattern.children[1]);
    if (!pjump.ok() || !pslot.ok() || !IsCondJumpExpr(pjump->pattern) ||
        pjump->pattern.children.size() != 2 ||
        pjump->pattern.children[1].op != RtlOp::kIfThenElse ||
        pjump->pattern.children[1].children.size() != 3) {
      return false;
    }
    const RtlExpr& pcond = pjump->pattern.children[1].children[0];
    const auto& pt_blk = out.rpo_blocks[prev_target_b];
    bool pt_has_loop_note = false;
    if (!pt_blk.instructions.empty()) {
      auto ptf = ParsePatternAndNotes(pt_blk.instructions.front());
      pt_has_loop_note = ptf.ok() && IsLoopHeaderNote(ptf->pattern);
    }
    const bool pslot_kills_ureg = pslot->pattern.IsSet() && pslot->pattern.SetDest().IsReg() &&
                                  static_cast<int>(pslot->pattern.SetDest().int_val) == ureg &&
                                  !ExprReferencesRegInSrcOrMem(pslot->pattern, ureg);
    const bool pt_is_empty_ret_exit = BlockHasZeroRealActiveInsns(pt_blk) &&
                                      pt_blk.successors.empty() &&
                                      (ureg == 2 || ureg == 3 || ureg == 32 || ureg == 33);
    const bool ureg_dead_at_prev_target =
        !pt_is_empty_ret_exit &&
        !IsAnyRegLiveAtBlockEntry(out, absl::MakeConstSpan(&ureg, 1), prev_target_b);
    if (pcond.op == RtlOp::kEq && prev_target_b > ub - 1 && !pt_has_loop_note &&
        pslot->pattern.IsSet() && (pslot_kills_ureg || ureg_dead_at_prev_target) &&
        pslot->pattern != uslot->pattern) {
      return true;
    }
  }
  return false;
}

bool BlockHasZeroRealActiveInsns(const RtlBasicBlock& blk) {
  for (const std::string& s : blk.instructions) {
    auto p = ParsePatternAndNotes(s);
    if (p.ok() && IsRealActiveInsn(p->pattern)) {
      return false;
    }
  }
  return true;
}

bool BlockIsBareUncondJumpOnly(const RtlBasicBlock& blk) {
  bool seen_jump = false;
  for (const std::string& s : blk.instructions) {
    auto p = ParsePatternAndNotes(s);
    if (!p.ok()) {
      return false;
    }
    if (!IsRealActiveInsn(p->pattern)) {
      continue;
    }
    if (seen_jump || !IsSimpleUncondJumpExpr(p->pattern)) {
      return false;
    }
    seen_jump = true;
  }
  return seen_jump;
}

bool ReachesBlockAcrossZeroActiveFallthrough(const RtlControlFlowGraph& cfg, size_t start_b,
                                             size_t goal_b, bool allow_bare_uncond_jump = false) {
  size_t cur_b = start_b;
  for (size_t step = 0; step <= cfg.rpo_blocks.size() && cur_b < cfg.rpo_blocks.size(); ++step) {
    if (cur_b == goal_b) {
      return true;
    }
    const auto& blk = cfg.rpo_blocks[cur_b];
    const bool transparent = BlockHasZeroRealActiveInsns(blk) ||
                             (allow_bare_uncond_jump && BlockIsBareUncondJumpOnly(blk));
    if (!transparent || blk.successors.size() != 1) {
      return false;
    }
    cur_b = blk.successors[0];
  }
  return false;
}

bool IsOptimizeSkipSequenceBlock(const RtlControlFlowGraph& cfg, size_t b, bool jump_annulled,
                                 const RtlExpr& slot_sub, bool is_cond_jump) {
  const auto& blk = cfg.rpo_blocks[b];
  if (blk.successors.size() != 2) {
    return false;
  }
  if (blk.successors[0] == blk.successors[1]) {
    return true;
  }
  // `reorg.c:1175-1209` (`optimize_skip`): on MIPS (`ANNUL_IFFALSE_SLOTS`,
  // `config/mips/mips.md:125-128`), `optimize_skip` always sets
  // `INSN_ANNULLED_BRANCH_P` (`jump_insn/u`). A non-annulled `insn/s`
  // conditional branch can only originate from `fill_eager_delay_slots`.
  if (is_cond_jump && jump_annulled && slot_sub.flags.in_struct && b + 1 < cfg.rpo_blocks.size()) {
    const size_t ft_b = b + 1;
    if (blk.successors[0] == ft_b &&
        ReachesBlockAcrossZeroActiveFallthrough(cfg, ft_b, blk.successors[1],
                                                /*allow_bare_uncond_jump=*/true)) {
      return true;
    }
    if (blk.successors[1] == ft_b &&
        ReachesBlockAcrossZeroActiveFallthrough(cfg, ft_b, blk.successors[0],
                                                /*allow_bare_uncond_jump=*/true)) {
      return true;
    }
  }
  return false;
}

bool EqualIgnoringRegFlags(const RtlExpr& a, const RtlExpr& b) {
  if (a.op != b.op || a.mode != b.mode || a.int_val != b.int_val ||
      a.int_val_high != b.int_val_high || a.str_val != b.str_val ||
      a.children.size() != b.children.size()) {
    return false;
  }
  if (a.op != RtlOp::kReg && a.flags != b.flags) {
    return false;
  }
  for (size_t i = 0; i < a.children.size(); ++i) {
    if (!EqualIgnoringRegFlags(a.children[i], b.children[i])) {
      return false;
    }
  }
  return true;
}

std::optional<size_t> FindSharedReturnLatchInsertBlock(
    const RtlControlFlowGraph& out, const std::vector<std::vector<size_t>>& preds,
    size_t fallthrough_b) {
  size_t insert_b = fallthrough_b;
  while (insert_b < out.rpo_blocks.size()) {
    const auto& blk = out.rpo_blocks[insert_b];
    if (blk.has_label || preds[insert_b].size() != 1 || blk.successors.size() != 1 ||
        blk.successors[0] != insert_b + 1 || blk.instructions.empty()) {
      break;
    }
    bool all_notes = true;
    for (const std::string& s : blk.instructions) {
      auto p = ParsePatternAndNotes(s);
      if (!p.ok() || p->pattern.op != RtlOp::kNote) {
        all_notes = false;
        break;
      }
    }
    if (!all_notes) {
      break;
    }
    ++insert_b;
  }
  if (insert_b >= out.rpo_blocks.size()) {
    return std::nullopt;
  }
  size_t cur = insert_b;
  bool saw_shared = false;
  while (cur < out.rpo_blocks.size()) {
    const auto& cblk = out.rpo_blocks[cur];
    if (cblk.has_label || preds[cur].size() >= 2) {
      saw_shared = true;
    }
    const bool is_exit = cblk.successors.empty();
    for (size_t fi = 0; fi < cblk.instructions.size(); ++fi) {
      auto fp = ParsePatternAndNotes(cblk.instructions[fi]);
      if (!fp.ok()) {
        return std::nullopt;
      }
      const bool is_use_or_clobber =
          (fp->pattern.op == RtlOp::kUse || fp->pattern.op == RtlOp::kClobber);
      const bool is_last_return =
          (is_exit && fi + 1 == cblk.instructions.size() && IsReturnExpr(fp->pattern));
      if (!is_use_or_clobber && !is_last_return) {
        return std::nullopt;
      }
    }
    if (is_exit) {
      return saw_shared ? std::optional<size_t>(insert_b) : std::nullopt;
    }
    if (cblk.successors.size() != 1 || cblk.successors[0] != cur + 1) {
      return std::nullopt;
    }
    cur = cur + 1;
  }
  return std::nullopt;
}

enum class FallthroughSequenceResult {
  kHandledOrSkipped,
  kProceedAsTargetSteal,
};

// Extracts the modified hard register number from an opposite-arithmetic
// delay-slot destination (`reorg.c:3541-3545`, where `fill_slots_from_thread`
// accepts any `SET_DEST` matching `XEXP (SET_SRC, 0)`, including both bare
// `(reg ...)` and `(subreg (reg ...) word)`).
std::optional<int> ExtractOppositeArithDestHardReg(const RtlExpr& dst) {
  if (dst.IsHardReg() && !dst.IsArgPointerReg()) {
    const int r = static_cast<int>(dst.int_val);
    return (r > 0) ? std::optional<int>(r) : std::nullopt;
  }
  if (dst.IsSubreg() && dst.children.size() == 1 && dst.children[0].IsHardReg() &&
      !dst.children[0].IsArgPointerReg()) {
    const int base = static_cast<int>(dst.children[0].int_val);
    const int word = static_cast<int>(dst.int_val);
    const int r = base + word;
    return (base >= 0 && word >= 0 && r > 0) ? std::optional<int>(r) : std::nullopt;
  }
  return std::nullopt;
}

ptrdiff_t FindOppositeArithCompensationInFallthroughBlock(
    const RtlControlFlowGraph& out, const std::vector<std::vector<size_t>>& preds, size_t p_blk,
    size_t target_b, const RtlExpr& slot_pat) {
  if (!slot_pat.IsSet()) {
    return -1;
  }
  const RtlExpr& dst_e = slot_pat.SetDest();
  const std::optional<int> dst_r_opt = ExtractOppositeArithDestHardReg(dst_e);
  if (!dst_r_opt.has_value()) {
    return -1;
  }
  const RtlExpr& src_e = slot_pat.SetSrc();
  const int dst_r = *dst_r_opt;
  if ((src_e.op != RtlOp::kPlus && src_e.op != RtlOp::kMinus) || src_e.children.size() != 2 ||
      !EqualIgnoringRegFlags(src_e.children[0], dst_e) ||
      ExprReferencesRegInSrcOrMem(src_e.children[1], dst_r)) {
    return -1;
  }
  const size_t ft_b = p_blk + 1;
  if (ft_b >= out.rpo_blocks.size() || out.rpo_blocks[ft_b].has_label || preds[ft_b].size() != 1 ||
      preds[ft_b][0] != p_blk) {
    return -1;
  }
  RtlExpr comp_src = src_e;
  if (src_e.children[1].op == RtlOp::kConstInt) {
    comp_src.children[1].int_val = -src_e.children[1].int_val;
  } else {
    comp_src.op = (src_e.op == RtlOp::kPlus) ? RtlOp::kMinus : RtlOp::kPlus;
  }
  const RtlExpr comp_pat = RtlExpr::MakeSet(dst_e, std::move(comp_src));
  const auto& ft_blk = out.rpo_blocks[ft_b];
  ptrdiff_t comp_idx = -1;
  for (size_t k = 0; k < ft_blk.instructions.size(); ++k) {
    auto kp = ParsePatternAndNotes(ft_blk.instructions[k]);
    if (!kp.ok() || IsLoopHeaderNote(kp->pattern) || kp->pattern.op == RtlOp::kClobber) {
      continue;
    }
    if (kp->pattern.op == RtlOp::kUse) {
      if (dst_r != 31 && ExprReferencesRegInSrcOrMem(kp->pattern, dst_r)) {
        return -1;
      }
      continue;
    }
    if (IsRealActiveInsn(kp->pattern)) {
      if (EqualIgnoringRegFlags(kp->pattern, comp_pat)) {
        comp_idx = static_cast<ptrdiff_t>(k);
      }
      break;
    }
  }
  if (comp_idx < 0) {
    return -1;
  }
  bool live_after = false;
  bool killed_in_ft = false;
  const auto is_call_clobbered_reg = [](int r) -> bool {
    return r == 1 || (r >= 2 && r <= 15) || r == 24 || r == 25 || r == 31 || (r >= 32 && r <= 51);
  };
  for (size_t k = static_cast<size_t>(comp_idx) + 1; k < ft_blk.instructions.size(); ++k) {
    auto qp = ParsePatternAndNotes(ft_blk.instructions[k]);
    if (!qp.ok() || IsLoopHeaderNote(qp->pattern) || qp->pattern.op == RtlOp::kClobber) {
      continue;
    }
    if (qp->pattern.op == RtlOp::kUse) {
      if (dst_r != 31 && ExprReferencesRegInSrcOrMem(qp->pattern, dst_r)) {
        live_after = true;
        break;
      }
      continue;
    }
    if (qp->pattern.op == RtlOp::kSequence && qp->pattern.children.size() == 2) {
      const RtlExpr& s0 = qp->pattern.children[0];
      const RtlExpr& s1 = qp->pattern.children[1];
      auto sub0 = RtlPatternAndNotes::FromSequenceSubInsn(s0);
      auto sub1 = RtlPatternAndNotes::FromSequenceSubInsn(s1);
      if ((sub0.ok() && ExprReferencesRegInSrcOrMem(sub0->pattern, dst_r)) ||
          (sub1.ok() && ExprReferencesRegInSrcOrMem(sub1->pattern, dst_r))) {
        live_after = true;
        break;
      }
      std::vector<int> sub1_defs;
      if (sub1.ok()) {
        CollectDefinedRegs(sub1->pattern, &sub1_defs);
      }
      const bool killed_by_delay =
          std::find(sub1_defs.begin(), sub1_defs.end(), dst_r) != sub1_defs.end();
      if (s0.op == RtlOp::kCallInsn) {
        if (!killed_by_delay && ((dst_r >= 4 && dst_r <= 7) || (dst_r >= 44 && dst_r <= 47))) {
          live_after = true;
          break;
        }
        if (killed_by_delay || is_call_clobbered_reg(dst_r)) {
          killed_in_ft = true;
          break;
        }
      } else if (!s0.flags.unchanging && killed_by_delay) {
        killed_in_ft = true;
        break;
      }
      continue;
    }
    if (ExprReferencesRegInSrcOrMem(qp->pattern, dst_r)) {
      live_after = true;
      break;
    }
    std::vector<int> qdefs;
    CollectDefinedRegs(qp->pattern, &qdefs);
    if (std::find(qdefs.begin(), qdefs.end(), dst_r) != qdefs.end()) {
      killed_in_ft = true;
      break;
    }
    bool has_call = false;
    qp->pattern.Visit([&](const RtlExpr& e) {
      if (e.op == RtlOp::kCall) {
        has_call = true;
      }
    });
    if (has_call) {
      if ((dst_r >= 4 && dst_r <= 7) || (dst_r >= 44 && dst_r <= 47)) {
        live_after = true;
        break;
      }
      if (is_call_clobbered_reg(dst_r)) {
        killed_in_ft = true;
        break;
      }
    }
  }
  if (!live_after && !killed_in_ft) {
    if (target_b <= p_blk) {
      live_after = true;
    } else if (ft_blk.successors.empty()) {
      live_after = (dst_r == 2 || dst_r == 3 || dst_r == 32 || dst_r == 33);
    } else {
      for (size_t succ_b : ft_blk.successors) {
        if (IsAnyRegLiveAtBlockEntry(out, absl::MakeConstSpan(&dst_r, 1), succ_b)) {
          live_after = true;
          break;
        }
      }
    }
  }
  return live_after ? comp_idx : -1;
}

size_t FirstNonNoteInsertPos(const RtlBasicBlock& blk);

// Mirrors `reorg.c:1143-1213, 2966` (`optimize_skip`): on MIPS2+, placing an
// `annul_false`-eligible `slot_pat` into an unlabeled sole-pred fallthrough
// block with 0 active insns or a single `simplejump_p` to `cond_target_b`
// triggers `optimize_skip` (annulling `b`), contradicting `!jump_sub.flags.unchanging`.
bool FallthroughSingleJumpForbiddenByOptimizeSkip(const RtlControlFlowGraph& out, size_t b,
                                                  size_t fallthrough_b, size_t cond_target_b,
                                                  bool own_fallthrough, const RtlExpr& jump_sub,
                                                  const RtlExpr& jump_pat, const RtlExpr& slot_pat,
                                                  const CompilationProfile& profile) {
  if (jump_sub.flags.unchanging || !own_fallthrough || !IsCondJumpExpr(jump_pat) ||
      fallthrough_b >= out.rpo_blocks.size() || cond_target_b >= out.rpo_blocks.size() ||
      out.rpo_blocks[fallthrough_b].successors != std::vector<size_t>{cond_target_b} ||
      !IsEligibleForMipsDelaySlot(slot_pat,
                                  MakeMipsDelaySlotOptions(profile, MipsDelaySlotKind::kBranch,
                                                           MipsDelaySlotAnnulMode::kAnnulFalse)) ||
      HasBackwardSimpleDelaySlotCandidate(
          out.rpo_blocks[b], jump_pat,
          MakeMipsDelaySlotOptions(profile, MipsDelaySlotKind::kBranch))) {
    return false;
  }
  std::optional<RtlExpr> single_active;
  for (const std::string& insn_str : out.rpo_blocks[fallthrough_b].instructions) {
    auto parsed = ParsePatternAndNotes(insn_str);
    if (!parsed.ok()) return false;
    if (!IsRealActiveInsn(parsed->pattern)) continue;
    if (single_active.has_value()) return false;
    single_active = parsed->pattern;
  }
  return !single_active.has_value() || IsSimpleUncondJumpExpr(*single_active);
}

bool DetectFallthroughEndJumpSteal(const RtlControlFlowGraph& out,
                                   const std::vector<bool>& entered_with_filled_end_jump, size_t b,
                                   size_t fallthrough_b, size_t cond_target_b, bool own_fallthrough,
                                   const RtlExpr& jump_sub, const RtlExpr& jump_pat,
                                   const RtlPatternAndNotes& slot_pat_notes,
                                   const std::vector<int>& slot_defs, bool jump_reads_slot_def,
                                   const CompilationProfile& profile,
                                   RtlPatternAndNotes* out_bare_jump_pat_notes) {
  if (FallthroughSingleJumpForbiddenByOptimizeSkip(out, b, fallthrough_b, cond_target_b,
                                                   own_fallthrough, jump_sub, jump_pat,
                                                   slot_pat_notes.pattern, profile)) {
    return false;
  }
  const auto& blk = out.rpo_blocks[b];
  const auto& ft_blk = out.rpo_blocks[fallthrough_b];
  bool ft_stole_from_end_jump = false;
  if (own_fallthrough && !entered_with_filled_end_jump[fallthrough_b] &&
      ft_blk.instructions.size() == 1) {
    auto ft_parsed = ParsePatternAndNotes(ft_blk.instructions[0]);
    if (ft_parsed.ok() &&
        (IsSimpleUncondJumpExpr(ft_parsed->pattern) || IsReturnExpr(ft_parsed->pattern))) {
      ft_stole_from_end_jump = true;
      *out_bare_jump_pat_notes = *ft_parsed;
    }
  } else if (own_fallthrough && !entered_with_filled_end_jump[fallthrough_b] &&
             ft_blk.instructions.size() >= 2) {
    auto ft_parsed = ParsePatternAndNotes(ft_blk.instructions.back());
    if (ft_parsed.ok() && IsSimpleUncondJumpExpr(ft_parsed->pattern)) {
      const MipsDelaySlotOptions branch_opts =
          MakeMipsDelaySlotOptions(profile, MipsDelaySlotKind::kBranch);
      bool all_prefix_skipped_and_independent = true;
      std::vector<RtlExpr> earlier_active;
      for (size_t k = 0; k + 1 < ft_blk.instructions.size(); ++k) {
        auto mid_parsed = ParsePatternAndNotes(ft_blk.instructions[k]);
        if (!mid_parsed.ok()) {
          all_prefix_skipped_and_independent = false;
          break;
        }
        const RtlExpr& mpat = mid_parsed->pattern;
        if (!IsRealActiveInsn(mpat)) {
          continue;
        }
        bool has_call = false;
        mpat.Visit([&](const RtlExpr& n) {
          if (n.op == RtlOp::kCall) {
            has_call = true;
          }
        });
        if (has_call || mpat.op == RtlOp::kSequence || IsAnyJumpOrReturnTopExpr(mpat) ||
            ExpressionsConflict(mpat, slot_pat_notes.pattern)) {
          all_prefix_skipped_and_independent = false;
          break;
        }
        // `reorg.c:3335-3388, 3500-3520`: `fill_slots_from_thread` can only
        // reach `steal_delay_list_from_fallthrough` at the trailing jump if
        // every preceding active insn in `ft_blk` failed to fill `b`'s delay
        // slot on its own (conflicts with an earlier insn in `ft_blk`, traps,
        // writes memory, defines a reg live at `cond_target_b`, or is not
        // delay-eligible).
        bool blocked_by_earlier = false;
        for (const RtlExpr& prev_e : earlier_active) {
          if (ExpressionsConflict(prev_e, mpat)) {
            blocked_by_earlier = true;
            break;
          }
        }
        std::vector<int> mdefs;
        CollectDefinedRegs(mpat, &mdefs);
        const bool cannot_fill_branch = blocked_by_earlier || PatternMayTrapForReorg(mpat) ||
                                        (mpat.IsSet() && mpat.SetDest().IsMem()) ||
                                        !IsEligibleForMipsDelaySlot(mpat, branch_opts) ||
                                        (cond_target_b < out.rpo_blocks.size() &&
                                         IsAnyRegLiveAtBlockEntry(out, mdefs, cond_target_b));
        if (!cannot_fill_branch) {
          all_prefix_skipped_and_independent = false;
          break;
        }
        earlier_active.push_back(mpat);
      }
      if (all_prefix_skipped_and_independent) {
        ft_stole_from_end_jump = true;
        *out_bare_jump_pat_notes = *ft_parsed;
      }
    }
  }

  if (ft_stole_from_end_jump && !jump_sub.flags.unchanging) {
    // `reorg.c:1746-1750, 2463-2464, 4257, 4330-4332`
    // (`steal_delay_list_from_fallthrough`, `mark_target_live_regs`,
    // `dbr_schedule`): `other_needed->memory` is
    // unconditionally `1` and MIPS has no `ANNUL_IFTRUE_SLOTS`
    // (`config/mips/mips.md:125-138`), so a conditional branch can never steal a
    // `may_trap_p` insn or `MEM` store from the fallthrough jump's delay slot;
    // and if `blk` already contains an eligible `fill_simple_delay_slots`
    // candidate for `jump_pat`, `blk` could never have reached
    // `fill_eager_delay_slots` unfilled (`reorg.c:4331-4332`).
    const MipsDelaySlotOptions branch_opts =
        MakeMipsDelaySlotOptions(profile, MipsDelaySlotKind::kBranch);
    if (PatternMayTrapForReorg(slot_pat_notes.pattern) ||
        (slot_pat_notes.pattern.IsSet() && slot_pat_notes.pattern.SetDest().IsMem()) ||
        (cond_target_b < out.rpo_blocks.size() &&
         IsAnyRegLiveAtBlockEntry(out, slot_defs, cond_target_b)) ||
        (jump_reads_slot_def &&
         IsSlotKilledOnFallthrough(out, slot_pat_notes.pattern, fallthrough_b)) ||
        (!jump_reads_slot_def && HasBackwardSimpleDelaySlotCandidate(blk, jump_pat, branch_opts))) {
      return false;
    }
    // `reorg.c:3691-3714` (`fill_eager_delay_slots`): when `mostly_true_jump > 0`,
    // GCC tries the target thread FIRST before falling back to fallthrough. If
    // `cond_target_b`'s leading active insn would already fill `b`'s delay slot
    // (either non-annulled or `annul_false`), `b` could never have fallen back
    // to stealing a non-`/s` slot from `fallthrough_b`.
    if (cond_target_b < out.rpo_blocks.size() &&
        MostlyTrueJumpScore(out, b, jump_pat, cond_target_b) > 0) {
      const MipsDelaySlotOptions annul_false_opts = MakeMipsDelaySlotOptions(
          profile, MipsDelaySlotKind::kBranch, MipsDelaySlotAnnulMode::kAnnulFalse);
      for (const std::string& ts : out.rpo_blocks[cond_target_b].instructions) {
        auto tp = ParsePatternAndNotes(ts);
        if (!tp.ok() || !IsRealActiveInsn(tp->pattern)) {
          continue;
        }
        bool has_call = false;
        tp->pattern.Visit([&](const RtlExpr& n) {
          if (n.op == RtlOp::kCall) {
            has_call = true;
          }
        });
        if (!has_call && tp->pattern.op != RtlOp::kSequence &&
            !IsAnyJumpOrReturnTopExpr(tp->pattern)) {
          std::vector<int> tdefs;
          CollectDefinedRegs(tp->pattern, &tdefs);
          const bool non_annul_ok = IsEligibleForMipsDelaySlot(tp->pattern, branch_opts) &&
                                    !PatternMayTrapForReorg(tp->pattern) &&
                                    !(tp->pattern.IsSet() && tp->pattern.SetDest().IsMem()) &&
                                    !IsAnyRegLiveAtBlockEntry(out, tdefs, fallthrough_b);
          const bool annul_false_ok = IsEligibleForMipsDelaySlot(tp->pattern, annul_false_opts);
          if (non_annul_ok || annul_false_ok) {
            return false;
          }
        }
        break;
      }
    }
    if (IsReturnExpr(out_bare_jump_pat_notes->pattern) && !jump_reads_slot_def) {
      bool sets_ret_val_or_mem =
          slot_pat_notes.pattern.IsSet() && slot_pat_notes.pattern.SetDest().IsMem();
      for (int r : slot_defs) {
        if (r == 2 || r == 3 || r == 32 || r == 33) {
          sets_ret_val_or_mem = true;
          break;
        }
      }
      if (!sets_ret_val_or_mem) {
        return false;
      }
    }
  }
  return ft_stole_from_end_jump;
}

// Mirrors `reorg.c:2192-2225` (`find_basic_block`), `reorg.c:2349-2376`
// (`update_live_status`), `reorg.c:2556-2748` (`mark_target_live_regs`), and
// `reorg.c:3376` (`fill_slots_from_thread`): when no `BARRIER` intervenes in
// `[fallthrough_b, cond_target_b)`, `find_basic_block(cond_target_b)` walks
// backwards past `fallthrough_b`, so `mark_target_live_regs(cond_target_b)`
// linearly traverses any `slot_pat_notes` placed at `fallthrough_b[0]`. If any
// register in `slot_defs` remains live in `opposite_needed` at `cond_target_b`,
// `fill_slots_from_thread` cannot steal `slot_pat_notes` into a non-annulled
// fallthrough delay slot (`config/mips/mips.md:127`).
bool IsSlotDefKeptLiveByBarrierFreeReorgTargetScan(const RtlControlFlowGraph& out,
                                                   size_t fallthrough_b, size_t cond_target_b,
                                                   const RtlPatternAndNotes& slot_pat_notes,
                                                   absl::Span<const int> slot_defs,
                                                   const CompilationProfile& profile) {
  if (fallthrough_b >= cond_target_b || cond_target_b >= out.rpo_blocks.size() ||
      slot_defs.empty()) {
    return false;
  }
  const sched_model::MachineModel mm = sched_model::MachineModel::FromProfile(profile);

  auto block_ends_in_barrier = [](const RtlBasicBlock& b) -> bool {
    if (b.has_trailing_barrier) {
      return true;
    }
    if (b.instructions.empty()) {
      return false;
    }
    auto last = ParsePatternAndNotes(b.instructions.back());
    if (!last.ok()) {
      return false;
    }
    if (last->pattern.op == RtlOp::kSequence && last->pattern.children.size() == 2) {
      auto head = RtlPatternAndNotes::FromSequenceSubInsn(last->pattern.children[0]);
      return head.ok() && IsUncondJumpOrReturnOrTableJumpTopExpr(head->pattern);
    }
    return IsUncondJumpOrReturnOrTableJumpTopExpr(last->pattern);
  };
  for (size_t k = fallthrough_b; k < cond_target_b; ++k) {
    if (block_ends_in_barrier(out.rpo_blocks[k])) {
      return false;
    }
  }

  auto add_reg_span = [&](int r, RtlMachineMode mode, absl::btree_set<int>* dst) {
    if (r < 0 || r >= 68) {
      return;
    }
    const int nr = std::max(1, mm.HardRegNRegs(r, mode));
    for (int i = 0; i < nr && r + i < 68; ++i) {
      dst->insert(r + i);
    }
  };
  auto erase_reg_span = [&](int r, RtlMachineMode mode, absl::btree_set<int>* dst) {
    if (r < 0 || r >= 68) {
      return;
    }
    const int nr = std::max(1, mm.HardRegNRegs(r, mode));
    for (int i = 0; i < nr && r + i < 68; ++i) {
      dst->erase(r + i);
    }
  };

  absl::btree_set<int> live;
  absl::btree_set<int> pending_dead;
  auto step_linear_insn = [&](const RtlPatternAndNotes& pn) {
    if (!IsRealActiveInsn(pn.pattern)) {
      return;
    }
    bool has_call = false;
    pn.pattern.Visit([&](const RtlExpr& node) {
      if (node.op == RtlOp::kCall) {
        has_call = true;
      }
    });
    if (has_call) {
      for (int r = 0; r < 68; ++r) {
        if (mm.CallUsed(r) && r != 0 && r != 29 && r != 30) {
          live.erase(r);
        }
      }
    }
    for (const RtlRegNote& note : pn.reg_notes) {
      if (note.kind == RtlMachineMode::kRegDead && note.datum.IsHardReg()) {
        add_reg_span(note.datum.RegNo(), note.datum.mode, &pending_dead);
      }
    }
    pn.pattern.Visit([&](const RtlExpr& node) {
      if ((node.IsSet() || node.op == RtlOp::kClobber) && !node.children.empty()) {
        const RtlExpr& dst = node.children[0];
        int r = -1;
        RtlMachineMode mode = dst.mode;
        if (dst.IsHardReg()) {
          r = dst.RegNo();
        } else if (dst.IsSubreg() && !dst.children.empty() && dst.children[0].IsHardReg()) {
          r = dst.children[0].RegNo() + static_cast<int>(dst.int_val);
        }
        if (r >= 0 && r < 68) {
          if (node.op == RtlOp::kClobber) {
            erase_reg_span(r, mode, &live);
          } else {
            add_reg_span(r, mode, &live);
            erase_reg_span(r, mode, &pending_dead);
          }
        }
      }
    });
    for (const RtlRegNote& note : pn.reg_notes) {
      if (note.kind == RtlMachineMode::kRegUnused && note.datum.IsHardReg()) {
        erase_reg_span(note.datum.RegNo(), note.datum.mode, &live);
      }
    }
  };

  // Start by applying the candidate `slot_pat_notes` placed at `fallthrough_b[0]`,
  // tracking only registers in `slot_defs`.
  step_linear_insn(slot_pat_notes);
  absl::btree_set<int> tracked_defs(slot_defs.begin(), slot_defs.end());
  for (auto it = live.begin(); it != live.end();) {
    if (!tracked_defs.contains(*it)) {
      it = live.erase(it);
    } else {
      ++it;
    }
  }
  if (live.empty()) {
    return false;
  }

  for (size_t k = fallthrough_b; k < cond_target_b; ++k) {
    const RtlBasicBlock& kb = out.rpo_blocks[k];
    if (k > fallthrough_b && kb.has_label) {
      for (int r : pending_dead) {
        live.erase(r);
      }
      pending_dead.clear();
    }
    for (const std::string& s : kb.instructions) {
      auto pn = ParsePatternAndNotes(s);
      if (!pn.ok()) {
        continue;
      }
      if (pn->pattern.op == RtlOp::kSequence && pn->pattern.children.size() == 2) {
        auto head = RtlPatternAndNotes::FromSequenceSubInsn(pn->pattern.children[0]);
        if (head.ok()) {
          step_linear_insn(*head);
        }
        if (!pn->pattern.children[0].flags.unchanging && !pn->pattern.children[1].flags.in_struct) {
          auto slot = RtlPatternAndNotes::FromSequenceSubInsn(pn->pattern.children[1]);
          if (slot.ok()) {
            step_linear_insn(*slot);
          }
        }
      } else {
        step_linear_insn(*pn);
      }
    }
  }
  // Apply `cond_target_b`'s `CODE_LABEL` pending-dead flush (`reorg.c:2648-2654`).
  for (int r : pending_dead) {
    live.erase(r);
  }
  pending_dead.clear();
  for (auto it = live.begin(); it != live.end();) {
    if (!tracked_defs.contains(*it)) {
      it = live.erase(it);
    } else {
      ++it;
    }
  }
  if (live.empty()) {
    return false;
  }

  // Apply `reorg.c:2681-2748` forward kill scan inside `cond_target_b`.
  absl::btree_set<int> needed_in_target;
  for (const std::string& ts : out.rpo_blocks[cond_target_b].instructions) {
    auto tp = ParsePatternAndNotes(ts);
    if (!tp.ok() || !IsRealActiveInsn(tp->pattern)) {
      continue;
    }
    if (IsAnyJumpOrReturnTopExpr(tp->pattern)) {
      break;
    }
    if (tp->pattern.op == RtlOp::kSequence && tp->pattern.children.size() == 2) {
      auto head = RtlPatternAndNotes::FromSequenceSubInsn(tp->pattern.children[0]);
      if (head.ok() && IsAnyJumpOrReturnTopExpr(head->pattern)) {
        break;
      }
    }
    for (int r : tracked_defs) {
      if (ExprReferencesRegInSrcOrMem(tp->pattern, r)) {
        needed_in_target.insert(r);
      }
    }
    bool has_call = false;
    tp->pattern.Visit([&](const RtlExpr& node) {
      if (node.op == RtlOp::kCall) {
        has_call = true;
      }
    });
    if (has_call) {
      for (int r : tracked_defs) {
        if (mm.CallUsed(r) && !needed_in_target.contains(r)) {
          live.erase(r);
        }
      }
    }
    std::vector<int> tdefs;
    CollectDefinedRegs(tp->pattern, &tdefs);
    for (int r : tdefs) {
      if (!needed_in_target.contains(r)) {
        live.erase(r);
      }
    }
    if (live.empty()) {
      return false;
    }
  }
  return !live.empty();
}

// `reorg.c:1090, 3633-3742, 4332`: returns true when `ft_blk` is a bare 1-insn
// unconditional jump `j utarget_b` whose solely-owned target `utarget_b` starts
// with a `kJump`-eligible delay-slot instruction, proving pass 2 stole `slot`
// from a `SEQUENCE` that `ft_blk` filled from `utarget_b` on pass 1
// (`INSN_FROM_TARGET_P`).
bool ShouldMarkRewrappedUncondJumpInStruct(const RtlControlFlowGraph& out,
                                           const std::vector<std::vector<size_t>>& preds,
                                           size_t fallthrough_b, const RtlExpr& ft_bare_jump_pat,
                                           const CompilationProfile& profile) {
  const RtlBasicBlock& ft_blk = out.rpo_blocks[fallthrough_b];
  if (ft_blk.instructions.size() != 1 || !IsSimpleUncondJumpExpr(ft_bare_jump_pat) ||
      ft_blk.successors.size() != 1) {
    return false;
  }
  const size_t utarget_b = ft_blk.successors[0];
  if (utarget_b >= out.rpo_blocks.size() || preds[utarget_b].size() != 1 ||
      preds[utarget_b][0] != fallthrough_b ||
      (utarget_b > 0 && BlockFallsThroughToNext(out, preds, utarget_b - 1))) {
    return false;
  }
  const MipsDelaySlotOptions jump_opts =
      MakeMipsDelaySlotOptions(profile, MipsDelaySlotKind::kJump);
  for (const std::string& us : out.rpo_blocks[utarget_b].instructions) {
    auto up = ParsePatternAndNotes(us);
    if (!up.ok() || !IsRealActiveInsn(up->pattern)) {
      continue;
    }
    bool has_call = false;
    up->pattern.Visit([&](const RtlExpr& n) {
      if (n.op == RtlOp::kCall) {
        has_call = true;
      }
    });
    return !has_call && up->pattern.op != RtlOp::kSequence &&
           !IsAnyJumpOrReturnTopExpr(up->pattern) &&
           IsEligibleForMipsDelaySlot(up->pattern, jump_opts);
  }
  return false;
}

// Mirrors `reorg.c:3316-3460` (`fill_slots_from_thread`, `own_thread == 1`):
// returns true iff fallthrough block `j_blk + 1` (owned exclusively by `j_blk`)
// supplies a non-annulled branch delay-slot candidate whose destination is dead
// at restored `target_b` (with `slot_pat` prepended at `target_b`).
bool FallthroughHasCompetingEagerDelayCandidate(const RtlControlFlowGraph& out,
                                                const std::vector<std::vector<size_t>>& preds,
                                                size_t j_blk, size_t target_b,
                                                const RtlExpr& slot_pat,
                                                const CompilationProfile& profile) {
  if (j_blk + 1 >= out.rpo_blocks.size() || out.rpo_blocks[j_blk + 1].has_label ||
      preds[j_blk + 1].size() != 1 || preds[j_blk + 1][0] != j_blk) {
    return false;
  }
  auto is_live_at_restored_target = [&](int regno) -> bool {
    if (ExprReferencesRegInSrcOrMem(slot_pat, regno)) {
      return true;
    }
    if (slot_pat.IsSet() && slot_pat.SetDest().IsReg() && !ExprHasMemOrVolatile(slot_pat) &&
        static_cast<int>(slot_pat.SetDest().int_val) == regno) {
      return false;
    }
    return IsAnyRegLiveAtBlockEntry(out, absl::MakeConstSpan(&regno, 1), target_b);
  };
  const MipsDelaySlotOptions branch_opts =
      MakeMipsDelaySlotOptions(profile, MipsDelaySlotKind::kBranch);
  std::vector<RtlExpr> skipped_ft_insns;
  for (const std::string& ft_s : out.rpo_blocks[j_blk + 1].instructions) {
    auto ftp = ParsePatternAndNotes(ft_s);
    if (!ftp.ok() || ftp->pattern.op == RtlOp::kNote || ftp->pattern.op == RtlOp::kUse ||
        ftp->pattern.op == RtlOp::kClobber) {
      continue;
    }
    if (ftp->pattern.op == RtlOp::kSequence || IsAnyJumpOrReturnTopExpr(ftp->pattern) ||
        ContainsCallInExpr(ftp->pattern)) {
      break;
    }
    bool conflicts_with_prior = false;
    for (const RtlExpr& prior : skipped_ft_insns) {
      if (PatternsConflictForReorg(prior, ftp->pattern)) {
        conflicts_with_prior = true;
        break;
      }
    }
    if (!conflicts_with_prior && IsEligibleForMipsDelaySlot(ftp->pattern, branch_opts) &&
        !PatternMayTrapForReorg(ftp->pattern) && ftp->pattern.IsSet() &&
        ftp->pattern.SetDest().IsReg() &&
        !ExprHasMemOrVolatile(ftp->pattern, /*ignore_reg_uservar=*/true)) {
      const int ft_dst = static_cast<int>(ftp->pattern.SetDest().int_val);
      if (ft_dst > 0 && !is_live_at_restored_target(ft_dst)) {
        return true;
      }
    }
    skipped_ft_insns.push_back(ftp->pattern);
  }
  if (!out.rpo_blocks[j_blk + 1].instructions.empty()) {
    auto ft_back = ParsePatternAndNotes(out.rpo_blocks[j_blk + 1].instructions.back());
    if (ft_back.ok() && ft_back->pattern.op == RtlOp::kSequence &&
        ft_back->pattern.children.size() == 2 &&
        ft_back->pattern.children[0].op == RtlOp::kJumpInsn &&
        !ft_back->pattern.children[0].children.empty() &&
        (IsSimpleUncondJumpExpr(ft_back->pattern.children[0].children[0]) ||
         IsReturnExpr(ft_back->pattern.children[0].children[0])) &&
        !ft_back->pattern.children[1].flags.in_struct &&
        !ft_back->pattern.children[1].children.empty()) {
      const RtlExpr& ft_slot_pat = ft_back->pattern.children[1].children[0];
      if (ft_slot_pat.IsSet() && ft_slot_pat.SetDest().IsReg() &&
          !ExprHasMemOrVolatile(ft_slot_pat)) {
        const int ft_dst = static_cast<int>(ft_slot_pat.SetDest().int_val);
        if (ft_dst > 0 && !is_live_at_restored_target(ft_dst)) {
          bool clobbered_or_used_earlier = false;
          for (size_t fi = 0; fi + 1 < out.rpo_blocks[j_blk + 1].instructions.size(); ++fi) {
            auto fp = ParsePatternAndNotes(out.rpo_blocks[j_blk + 1].instructions[fi]);
            if (!fp.ok() || !IsRealActiveInsn(fp->pattern)) {
              continue;
            }
            std::vector<int> fdefs;
            CollectDefinedRegs(fp->pattern, &fdefs);
            if (std::find(fdefs.begin(), fdefs.end(), ft_dst) != fdefs.end() ||
                ExprReferencesRegInSrcOrMem(fp->pattern, ft_dst)) {
              clobbered_or_used_earlier = true;
              break;
            }
          }
          if (!clobbered_or_used_earlier) {
            return true;
          }
        }
      }
    }
  }
  return false;
}

// Mirrors `reorg.c:3290-3435` (`fill_slots_from_thread`) + `reorg.c:1805-1844`
// (`try_merge_delay_insns`): when `b` steals the first insn `D` from
// `cond_target_b` and dominates `cond_target_b` through a fallthrough chain of
// conditional branches (each leaving `D`'s defs dead on its side exit and
// untouched along the chain, with the last branch targeting `cond_target_b`),
// `reorg` deletes `D` from `cond_target_b` and clears `INSN_FROM_TARGET_P`.
bool TryInvertMergedTargetFallthroughChain(const RtlControlFlowGraph& out,
                                           const std::vector<std::vector<size_t>>& preds, size_t b,
                                           size_t fallthrough_b, size_t cond_target_b,
                                           const RtlExpr& jump_pat,
                                           const RtlPatternAndNotes& slot_pat_notes,
                                           absl::Span<const int> slot_defs,
                                           const CompilationProfile& profile) {
  if (slot_defs.empty() || cond_target_b <= b || cond_target_b >= out.rpo_blocks.size() ||
      preds[cond_target_b].empty() || !IsAnyRegLiveAtBlockEntry(out, slot_defs, cond_target_b)) {
    return false;
  }
  // `reorg.c:3317-3377`: non-annulled target steal requires an eligible,
  // non-trapping, non-store instruction (`other_needed->memory == 1`).
  const MipsDelaySlotOptions branch_opts =
      MakeMipsDelaySlotOptions(profile, MipsDelaySlotKind::kBranch);
  if (!IsEligibleForMipsDelaySlot(slot_pat_notes.pattern, branch_opts) ||
      PatternMayTrapForReorg(slot_pat_notes.pattern) ||
      (slot_pat_notes.pattern.IsSet() && slot_pat_notes.pattern.SetDest().IsMem())) {
    return false;
  }
  // `reorg.c:3660-3730` (`fill_eager_delay_slots`): when
  // `mostly_true_jump <= 0`, GCC tries `fill_slots_from_thread` on
  // `fallthrough_b` (`own_fallthrough == 1`) BEFORE `cond_target_b`, so `slot`
  // could not have been stolen from `cond_target_b` if `fallthrough_b` itself
  // supplies an eligible competing candidate.
  if (MostlyTrueJumpScore(out, b, jump_pat, cond_target_b) <= 0 &&
      FallthroughHasCompetingEagerDelayCandidate(out, preds, b, cond_target_b,
                                                 slot_pat_notes.pattern, profile)) {
    return false;
  }
  std::vector<size_t> chain;
  size_t prev_b = b;
  size_t cur_b = fallthrough_b;
  bool reached = false;
  while (cur_b < cond_target_b && chain.size() < 4) {
    if (preds[cur_b].size() != 1 || preds[cur_b][0] != prev_b) break;
    const auto& cur_blk = out.rpo_blocks[cur_b];
    if (cur_blk.successors.size() != 2) break;
    for (const std::string& fs : cur_blk.instructions) {
      auto fp = ParsePatternAndNotes(fs);
      if (!fp.ok() || !IsRealActiveInsn(fp->pattern)) continue;
      if (ExpressionsConflict(fp->pattern, slot_pat_notes.pattern)) return false;
      for (int r : slot_defs) {
        if (ExprReferencesRegInSrcOrMem(fp->pattern, r)) return false;
      }
    }
    chain.push_back(cur_b);
    if (cur_blk.successors[0] == cond_target_b || cur_blk.successors[1] == cond_target_b) {
      const size_t side =
          (cur_blk.successors[0] == cond_target_b) ? cur_blk.successors[1] : cur_blk.successors[0];
      reached = side < out.rpo_blocks.size() && !IsAnyRegLiveAtBlockEntry(out, slot_defs, side);
      break;
    }
    const size_t next_ft = cur_b + 1;
    if (cur_blk.successors[0] != next_ft && cur_blk.successors[1] != next_ft) break;
    const size_t side =
        (cur_blk.successors[0] == next_ft) ? cur_blk.successors[1] : cur_blk.successors[0];
    if (side >= out.rpo_blocks.size() || IsAnyRegLiveAtBlockEntry(out, slot_defs, side)) break;
    prev_b = cur_b;
    cur_b = next_ft;
  }
  if (!reached) return false;
  for (size_t tp : preds[cond_target_b]) {
    if (tp != b && std::find(chain.begin(), chain.end(), tp) == chain.end()) return false;
  }
  return true;
}

bool BlockHasPriorSimpleDelaySlotCandidate(const RtlBasicBlock& blk, const RtlExpr& jump_pat) {
  size_t win_start = 0;
  for (size_t bi = 0; bi + 1 < blk.instructions.size(); ++bi) {
    auto bp = ParsePatternAndNotes(blk.instructions[bi]);
    if (!bp.ok() || bp->pattern.op == RtlOp::kSequence || IsAnyJumpOrReturnTopExpr(bp->pattern)) {
      win_start = bi + 1;
      continue;
    }
    bool has_call = false;
    bp->pattern.Visit([&](const RtlExpr& n) {
      if (n.op == RtlOp::kCall) {
        has_call = true;
      }
    });
    if (has_call) {
      win_start = bi + 1;
    }
  }
  for (size_t bi = win_start; bi + 1 < blk.instructions.size(); ++bi) {
    auto bp = ParsePatternAndNotes(blk.instructions[bi]);
    if (!bp.ok() || !IsRealActiveInsn(bp->pattern) || bp->pattern.op == RtlOp::kParallel) {
      continue;
    }
    bool is_load = false;
    if (bp->pattern.IsSet() && !bp->pattern.SetDest().IsMem()) {
      bp->pattern.SetSrc().Visit([&](const RtlExpr& n) {
        if (n.op == RtlOp::kMem) {
          is_load = true;
        }
      });
    }
    if (is_load || PatternsConflictForReorg(bp->pattern, jump_pat)) {
      continue;
    }
    bool blocked_later = false;
    for (size_t bj = bi + 1; bj + 1 < blk.instructions.size(); ++bj) {
      auto lp = ParsePatternAndNotes(blk.instructions[bj]);
      if (lp.ok() && IsRealActiveInsn(lp->pattern) &&
          PatternsConflictForReorg(bp->pattern, lp->pattern)) {
        blocked_later = true;
        break;
      }
    }
    if (!blocked_later) {
      return true;
    }
  }
  return false;
}

bool IsDiamondSplitDiSubregSteal(const RtlControlFlowGraph& out, size_t fallthrough_b,
                                 size_t cond_target_b, const RtlPatternAndNotes& slot_pat_notes) {
  auto is_di_subreg = [](const RtlExpr& e) {
    return e.IsSubreg() && e.mode == RtlMachineMode::kSi && !e.children.empty() &&
           e.children[0].IsReg() && e.children[0].mode == RtlMachineMode::kDi;
  };
  const auto& ft_blk = out.rpo_blocks[fallthrough_b];
  if (cond_target_b != fallthrough_b + 1 || cond_target_b >= out.rpo_blocks.size() ||
      ft_blk.successors.size() != 1 || ft_blk.successors[0] != cond_target_b ||
      out.rpo_blocks[cond_target_b].instructions.empty() || !slot_pat_notes.pattern.IsSet() ||
      !is_di_subreg(slot_pat_notes.pattern.SetDest()) ||
      !is_di_subreg(slot_pat_notes.pattern.SetSrc())) {
    return false;
  }
  auto t0 = ParsePatternAndNotes(out.rpo_blocks[cond_target_b].instructions.front());
  if (!t0.ok() || !t0->pattern.IsSet() || !is_di_subreg(t0->pattern.SetDest()) ||
      !is_di_subreg(t0->pattern.SetSrc())) {
    return false;
  }
  const RtlExpr& d0 = slot_pat_notes.pattern.SetDest();
  const RtlExpr& s0 = slot_pat_notes.pattern.SetSrc();
  const RtlExpr& d1 = t0->pattern.SetDest();
  const RtlExpr& s1 = t0->pattern.SetSrc();
  if (d0.children[0].RegNo() != d1.children[0].RegNo() ||
      s0.children[0].RegNo() != s1.children[0].RegNo() ||
      d0.children[0].RegNo() == s0.children[0].RegNo() ||
      !((d0.int_val == 0 && s0.int_val == 0 && d1.int_val == 1 && s1.int_val == 1) ||
        (d0.int_val == 1 && s0.int_val == 1 && d1.int_val == 0 && s1.int_val == 0))) {
    return false;
  }
  for (const std::string& fs : ft_blk.instructions) {
    auto fp = ParsePatternAndNotes(fs);
    if (!fp.ok() || IsAnyJumpOrReturnTopExpr(fp->pattern) ||
        ExpressionsConflict(fp->pattern, slot_pat_notes.pattern)) {
      return false;
    }
  }
  return true;
}

// Mirrors `reorg.c:3439-3447, 3594-3617` (`fill_slots_from_thread`): when an
// earlier jump to a join block `join_b` first copies `join_b`'s leading insn
// `slot` into its delay slot (`INSN_FROM_TARGET_P = 1`, `insn/s`) and
// redirects past `slot`, and a loop backedge `b` whose zero-active fallthrough
// chain reaches `join_b` then owns `join_b` and steals/deletes `slot` as a
// fallthrough delay slot (`INSN_FROM_TARGET_P = 0`), restore `slot` at `join_b`
// and unpack both `b` and every matching `insn/s` predecessor of `join_b`.
bool TryInvertSharedJoinTargetAndLoopLatchFallthroughSteal(
    RtlControlFlowGraph* out_ptr, const std::vector<std::vector<size_t>>& preds, size_t b,
    size_t fallthrough_b, size_t cond_target_b, const RtlPatternAndNotes& jump_pat_notes,
    const RtlPatternAndNotes& slot_pat_notes, absl::Span<const int> slot_defs,
    const CompilationProfile& profile) {
  RtlControlFlowGraph& out = *out_ptr;
  const RtlBasicBlock& blk = out.rpo_blocks[b];
  if (cond_target_b > b || cond_target_b >= out.rpo_blocks.size() || slot_defs.empty() ||
      PatternMayTrapForReorg(slot_pat_notes.pattern) ||
      (slot_pat_notes.pattern.IsSet() && slot_pat_notes.pattern.SetDest().IsMem()) ||
      !IsEligibleForMipsDelaySlot(slot_pat_notes.pattern,
                                  MakeMipsDelaySlotOptions(profile, MipsDelaySlotKind::kBranch)) ||
      IsAnyRegLiveAtBlockEntry(out, slot_defs, cond_target_b) ||
      IsSlotKilledOnFallthrough(out, slot_pat_notes.pattern, fallthrough_b) ||
      BlockHasPriorSimpleDelaySlotCandidate(blk, jump_pat_notes.pattern)) {
    return false;
  }
  size_t cur = fallthrough_b;
  size_t prev_in_chain = b;
  while (cur < out.rpo_blocks.size() && BlockHasZeroRealActiveInsns(out.rpo_blocks[cur]) &&
         out.rpo_blocks[cur].successors.size() == 1 &&
         out.rpo_blocks[cur].successors[0] == cur + 1 && preds[cur].size() == 1 &&
         preds[cur][0] == prev_in_chain) {
    prev_in_chain = cur;
    ++cur;
  }
  if (cur <= fallthrough_b || cur >= out.rpo_blocks.size() || preds[cur].size() < 2) {
    return false;
  }
  const size_t join_b = cur;
  const size_t chain_tail = prev_in_chain;
  bool saw_chain_tail = false;
  std::vector<std::pair<size_t, std::string>> matching_preds;
  for (size_t p : preds[join_b]) {
    if (p == chain_tail) {
      saw_chain_tail = true;
      continue;
    }
    if (p == b || p >= out.rpo_blocks.size() || out.rpo_blocks[p].instructions.empty()) {
      return false;
    }
    const RtlBasicBlock& p_blk = out.rpo_blocks[p];
    auto p_last = ParsePatternAndNotes(p_blk.instructions.back());
    if (!p_last.ok() || p_last->pattern.op != RtlOp::kSequence ||
        p_last->pattern.children.size() != 2 ||
        p_last->pattern.children[0].op != RtlOp::kJumpInsn ||
        p_last->pattern.children[1].op != RtlOp::kInsn ||
        !p_last->pattern.children[1].flags.in_struct) {
      return false;
    }
    auto p_jump = RtlPatternAndNotes::FromSequenceSubInsn(p_last->pattern.children[0]);
    auto p_slot = RtlPatternAndNotes::FromSequenceSubInsn(p_last->pattern.children[1]);
    if (!p_jump.ok() || !p_slot.ok() || p_slot->pattern != slot_pat_notes.pattern) {
      return false;
    }
    const bool p_is_cond = IsCondJumpExpr(p_jump->pattern);
    const bool p_is_uncond = IsSimpleUncondJumpExpr(p_jump->pattern);
    if ((!p_is_cond && !p_is_uncond) ||
        IsOptimizeSkipSequenceBlock(out, p, p_last->pattern.children[0].flags.unchanging,
                                    p_last->pattern.children[1], p_is_cond)) {
      return false;
    }
    const bool targets_join =
        p_is_uncond ? (p_blk.successors.size() == 1 && p_blk.successors[0] == join_b)
                    : (p_blk.successors.size() == 2 &&
                       ((p_blk.successors[0] == join_b && p_blk.successors[1] == p + 1) ||
                        (p_blk.successors[1] == join_b && p_blk.successors[0] == p + 1)));
    if (!targets_join) {
      return false;
    }
    matching_preds.emplace_back(p, p_jump->ToGccPrintRtlString());
  }
  if (!saw_chain_tail || matching_preds.empty()) {
    return false;
  }
  for (const std::string& js : out.rpo_blocks[join_b].instructions) {
    auto jp = ParsePatternAndNotes(js);
    if (!jp.ok() || !IsRealActiveInsn(jp->pattern)) {
      continue;
    }
    if (jp->pattern == slot_pat_notes.pattern) {
      return false;
    }
    break;
  }
  out.rpo_blocks[b].instructions.back() = jump_pat_notes.ToGccPrintRtlString();
  for (const auto& [p, unpacked_jump] : matching_preds) {
    out.rpo_blocks[p].instructions.back() = unpacked_jump;
  }
  const size_t join_ins_pos = FirstNonNoteInsertPos(out.rpo_blocks[join_b]);
  out.rpo_blocks[join_b].instructions.insert(
      out.rpo_blocks[join_b].instructions.begin() + static_cast<ptrdiff_t>(join_ins_pos),
      slot_pat_notes.ToGccPrintRtlString());
  return true;
}

// Mirrors `reorg.c:3684-3730` (`fill_eager_delay_slots`),
// `reload1.c:3606-3715` (`order_regs_for_reload`), and `global.c:962-988`
// (`find_reg` / `config/mips/mips.h:1203-1210, 1255-1274`): when a conditional
// branch `b` with no prior active insns is the sole predecessor of
// `cond_target_b` (not a switch `addr_vec_targets` destination), has
// `mostly_true_jump > 0`, and holds a non-annulled, non-trapping pure
// `(set (reg:M r) src)` (not a reg-to-reg copy) for caller-saved `r` that is
// live into `cond_target_b`, dead on `fallthrough_b`, dies inside
// `cond_target_b`, is not live-in to any other block, and an earlier
// caller-saved register in `global.c:find_reg` numerical order (aligned for
// `M` under `gp64`/`fp64`) is completely free across `b` and `cond_target_b`
// through `r`'s last use, then `slot` was a target-block reload/temp stolen
// from `cond_target_b` rather than a `global_alloc` pseudo originating in `b`.
void CollectBlockInsnHardRegRw(const RtlBasicBlock& blk, size_t idx, const RtlPatternAndNotes& pn,
                               bool gp64, bool fp64, MipsHardRegSet* defs_out,
                               MipsHardRegSet* uses_out, MipsHardRegSet* call_uses_out = nullptr,
                               MipsHardRegSet* call_slot_defs_out = nullptr) {
  auto add_one = [&](const RtlPatternAndNotes& sub_pn, bool is_call_slot) {
    MipsHardRegSet d, u;
    CollectHardRegDefsAndUses(sub_pn.pattern, gp64, fp64, &d, &u);
    defs_out->lo |= d.lo;
    defs_out->hi |= d.hi;
    uses_out->lo |= u.lo;
    uses_out->hi |= u.hi;
    if (is_call_slot && call_slot_defs_out != nullptr) {
      call_slot_defs_out->lo |= d.lo;
      call_slot_defs_out->hi |= d.hi;
    }
    if (ContainsCallInExpr(sub_pn.pattern)) {
      RtlPatternAndNotes call_pn = sub_pn;
      if (!call_pn.has_explicit_call_fusage && idx < blk.rtl_insns.size() &&
          blk.rtl_insns[idx].has_explicit_call_fusage) {
        call_pn.has_explicit_call_fusage = true;
        call_pn.call_fusage = blk.rtl_insns[idx].call_fusage;
      }
      MipsHardRegSet cd, cu;
      ApplyCallClobbersAndUses(call_pn, gp64, fp64, &cd, &cu, /*include_call_arg_uses=*/true);
      defs_out->lo |= cd.lo;
      defs_out->hi |= cd.hi;
      if (call_uses_out != nullptr) {
        call_uses_out->lo |= cu.lo;
        call_uses_out->hi |= cu.hi;
      } else {
        uses_out->lo |= cu.lo;
        uses_out->hi |= cu.hi;
      }
    }
  };
  if (pn.pattern.op == RtlOp::kSequence && pn.pattern.children.size() == 2) {
    const bool head_is_call = (pn.pattern.children[0].op == RtlOp::kCallInsn);
    if (auto s0 = RtlPatternAndNotes::FromSequenceSubInsn(pn.pattern.children[0]); s0.ok()) {
      add_one(*s0, /*is_call_slot=*/false);
    }
    if (auto s1 = RtlPatternAndNotes::FromSequenceSubInsn(pn.pattern.children[1]); s1.ok()) {
      add_one(*s1, /*is_call_slot=*/head_is_call);
    }
  } else {
    add_one(pn, /*is_call_slot=*/false);
  }
}

bool IsSolePredTargetReloadSlotSteal(const RtlControlFlowGraph& out,
                                     const std::vector<std::vector<size_t>>& preds, size_t b,
                                     size_t fallthrough_b, size_t cond_target_b,
                                     const RtlExpr& jump_pat,
                                     const RtlPatternAndNotes& slot_pat_notes,
                                     absl::Span<const int> slot_defs,
                                     const CompilationProfile& profile) {
  const RtlBasicBlock& blk = out.rpo_blocks[b];
  if (cond_target_b >= out.rpo_blocks.size() || cond_target_b == fallthrough_b ||
      preds[cond_target_b].size() != 1 || preds[cond_target_b][0] != b || slot_defs.empty() ||
      MostlyTrueJumpScore(out, b, jump_pat, cond_target_b) <= 0) {
    return false;
  }
  for (const RtlBasicBlock& ob : out.rpo_blocks) {
    if (std::find(ob.addr_vec_targets.begin(), ob.addr_vec_targets.end(), cond_target_b) !=
        ob.addr_vec_targets.end()) {
      return false;
    }
  }
  for (size_t bi = 0; bi + 1 < blk.instructions.size(); ++bi) {
    if (auto bp = ParsePatternAndNotes(blk.instructions[bi]);
        bp.ok() && IsRealActiveInsn(bp->pattern)) {
      return false;
    }
  }
  const RtlExpr& slot_pat = slot_pat_notes.pattern;
  if (!slot_pat.IsSet() || !slot_pat.SetDest().IsHardReg() || slot_pat.SetSrc().IsHardReg() ||
      PatternMayTrapForReorg(slot_pat) ||
      !IsEligibleForMipsDelaySlot(slot_pat,
                                  MakeMipsDelaySlotOptions(profile, MipsDelaySlotKind::kBranch))) {
    return false;
  }
  bool has_volatile = false;
  slot_pat.Visit([&](const RtlExpr& e) {
    if (e.flags.volatil || e.op == RtlOp::kAsmInput || e.op == RtlOp::kUnspecVolatile) {
      has_volatile = true;
    }
  });
  if (has_volatile) return false;
  const int dst_reg = slot_pat.SetDest().RegNo();
  const sched_model::MachineModel mm = sched_model::MachineModel::FromProfile(profile);
  const bool gp64 = mm.Target64Bit();
  const bool fp64 = mm.TargetFloat64();
  const int nregs = std::max(1, mm.HardRegNRegs(dst_reg, slot_pat.SetDest().mode));
  auto is_caller_gpr = [](int r) { return (r >= 2 && r <= 15) || r == 24 || r == 25; };
  auto is_caller_fpr = [](int r) { return r >= 32 && r <= 51; };
  const bool is_gpr = is_caller_gpr(dst_reg);
  if ((!is_gpr && !is_caller_fpr(dst_reg)) || (nregs > 1 && (dst_reg % 2) != 0)) return false;
  std::vector<int> dst_regs;
  dst_regs.reserve(static_cast<size_t>(nregs));
  for (int k = 0; k < nregs; ++k) {
    const int dr = dst_reg + k;
    if ((is_gpr ? !is_caller_gpr(dr) : !is_caller_fpr(dr)) ||
        ExprReferencesRegInSrcOrMem(slot_pat, dr)) {
      return false;
    }
    dst_regs.push_back(dr);
  }
  if (!IsAnyRegLiveAtBlockEntry(out, dst_regs, cond_target_b) ||
      IsAnyRegLiveAtBlockEntry(out, dst_regs, fallthrough_b)) {
    return false;
  }
  for (size_t ob = 0; ob < out.rpo_blocks.size(); ++ob) {
    if (ob != cond_target_b && IsAnyRegLiveAtBlockEntry(out, dst_regs, ob)) return false;
  }

  // Verify `dst_regs` has an explicit use inside `cond_target_b` before any
  // call/redef/clobber, is not an ABI-pinned call argument, and does not escape.
  const RtlBasicBlock& tgt_blk = out.rpo_blocks[cond_target_b];
  ptrdiff_t last_use_idx = -1;
  bool killed_in_tgt = false;
  for (size_t ti = 0; ti < tgt_blk.instructions.size(); ++ti) {
    auto tp = ParsePatternAndNotes(tgt_blk.instructions[ti]);
    if (!tp.ok() || IsLoopHeaderNote(tp->pattern)) continue;
    MipsHardRegSet defs, uses, call_uses, call_slot_defs;
    CollectBlockInsnHardRegRw(tgt_blk, ti, *tp, gp64, fp64, &defs, &uses, &call_uses,
                              &call_slot_defs);
    bool reads_slot = false;
    bool defs_slot = false;
    for (int dr : dst_regs) {
      if (call_uses.Test(dr) && !call_slot_defs.Test(dr)) return false;
      if (uses.Test(dr)) reads_slot = true;
      if (defs.Test(dr)) defs_slot = true;
    }
    if (reads_slot) last_use_idx = static_cast<ptrdiff_t>(ti);
    if (ContainsCallInExpr(tp->pattern) || defs_slot) {
      killed_in_tgt = true;
      break;
    }
  }
  if (last_use_idx < 0) return false;
  if (!killed_in_tgt) {
    if (tgt_blk.successors.empty() && tgt_blk.addr_vec_targets.empty() &&
        (dst_reg == 2 || dst_reg == 3 || dst_reg == 32 || dst_reg == 33)) {
      return false;
    }
    for (const auto* succs : {&tgt_blk.successors, &tgt_blk.addr_vec_targets}) {
      for (size_t succ : *succs) {
        if (IsAnyRegLiveAtBlockEntry(out, dst_regs, succ)) return false;
      }
    }
  }

  // Check whether an earlier caller-saved register in `global.c:find_reg`
  // numerical order is completely free across `b` and `tgt_blk[0..last_use_idx]`.
  const int bank_first = is_gpr ? 2 : 32;
  const int step = (!is_gpr && !fp64) ? 2 : (nregs > 1 ? 2 : 1);
  for (int cand = bank_first; cand < dst_reg; cand += step) {
    bool cand_ok = true;
    for (int k = 0; k < nregs && cand_ok; ++k) {
      const int c = cand + k;
      if ((is_gpr ? !is_caller_gpr(c) : !is_caller_fpr(c)) ||
          ExprReferencesRegInSrcOrMem(jump_pat, c) || ExprReferencesRegInSrcOrMem(slot_pat, c) ||
          IsAnyRegLiveAtBlockEntry(out, absl::MakeConstSpan(&c, 1), fallthrough_b) ||
          IsAnyRegLiveAtBlockEntry(out, absl::MakeConstSpan(&c, 1), cond_target_b)) {
        cand_ok = false;
        break;
      }
      for (size_t ti = 0; ti <= static_cast<size_t>(last_use_idx); ++ti) {
        auto tp = ParsePatternAndNotes(tgt_blk.instructions[ti]);
        if (!tp.ok() || IsLoopHeaderNote(tp->pattern)) continue;
        MipsHardRegSet defs, uses, call_uses;
        CollectBlockInsnHardRegRw(tgt_blk, ti, *tp, gp64, fp64, &defs, &uses, &call_uses);
        if (uses.Test(c) || defs.Test(c) || call_uses.Test(c)) {
          cand_ok = false;
          break;
        }
      }
    }
    if (cand_ok) return true;
  }
  return false;
}

// Mirrors `reorg.c:3258-3460, 3691-3697` (`fill_eager_delay_slots` /
// `fill_slots_from_thread`) + `config/mips/mips.md:3208-3221` +
// `sched.c:4825-4848` (`try_split` `movsi` `large_int`): a 32-bit `large_int`
// split (`(set (reg:SI r) (const_int hi16))` followed by `(set (reg:SI r)
// (ior:SI (reg:SI r) (const_int lo16)))`) is always emitted in-place within a
// single basic block. When `b` has no prior simple delay-slot candidate,
// `cond_target_b` is owned by `b` with `mostly_true_jump > 0`, `r` is dead on
// `fallthrough_b`, and `cond_target_b`'s first active use/def of `r` is the
// matching `ori` half, `lui` in `b`'s non-annulled delay slot was eagerly
// stolen from `cond_target_b`.
bool IsTargetLargeIntHiSlotSteal(const RtlControlFlowGraph& out,
                                 const std::vector<std::vector<size_t>>& preds, size_t b,
                                 size_t fallthrough_b, size_t cond_target_b,
                                 const RtlExpr& jump_pat, const RtlPatternAndNotes& slot_pat_notes,
                                 absl::Span<const int> slot_defs,
                                 const CompilationProfile& profile) {
  const RtlBasicBlock& blk = out.rpo_blocks[b];
  if (cond_target_b >= out.rpo_blocks.size() || cond_target_b == fallthrough_b ||
      preds[cond_target_b].size() != 1 || preds[cond_target_b][0] != b || slot_defs.empty() ||
      MostlyTrueJumpScore(out, b, jump_pat, cond_target_b) <= 0 ||
      BlockHasPriorSimpleDelaySlotCandidate(blk, jump_pat)) {
    return false;
  }
  for (const RtlBasicBlock& ob : out.rpo_blocks) {
    if (std::find(ob.addr_vec_targets.begin(), ob.addr_vec_targets.end(), cond_target_b) !=
        ob.addr_vec_targets.end()) {
      return false;
    }
  }
  const RtlExpr& slot_pat = slot_pat_notes.pattern;
  if (!slot_pat.IsSet() || slot_pat.children.size() != 2 || !slot_pat.SetDest().IsHardReg() ||
      slot_pat.SetDest().IsArgPointerReg() || slot_pat.SetDest().mode != RtlMachineMode::kSi ||
      !slot_pat.SetSrc().IsConstInt() ||
      !IsEligibleForMipsDelaySlot(slot_pat,
                                  MakeMipsDelaySlotOptions(profile, MipsDelaySlotKind::kBranch))) {
    return false;
  }
  const int r = slot_pat.SetDest().RegNo();
  const int64_t hi16 = slot_pat.SetSrc().int_val;
  const bool is_allocatable_gpr =
      (r >= 2 && r <= 25) || (r == 30 && !out.sideband.frame_pointer_needed);
  if (!is_allocatable_gpr || hi16 == 0 || (hi16 & 0xffff) != 0 || hi16 < -2147483648LL ||
      hi16 > 2147483647LL) {
    return false;
  }
  if (IsAnyRegLiveAtBlockEntry(out, slot_defs, fallthrough_b)) {
    return false;
  }
  const RtlBasicBlock& tgt_blk = out.rpo_blocks[cond_target_b];
  for (const std::string& ts : tgt_blk.instructions) {
    auto tp = ParsePatternAndNotes(ts);
    if (!tp.ok()) return false;
    const RtlExpr& tpat = tp->pattern;
    if (IsLoopHeaderNote(tpat) || tpat.op == RtlOp::kNote || tpat.op == RtlOp::kClobber) {
      continue;
    }
    if (tpat.op == RtlOp::kSequence || ContainsCallInExpr(tpat) || IsAnyJumpOrReturnTopExpr(tpat)) {
      return false;
    }
    if (tpat.IsSet() && tpat.children.size() == 2 && tpat.SetDest().IsHardReg() &&
        !tpat.SetDest().IsArgPointerReg() && tpat.SetDest().mode == RtlMachineMode::kSi &&
        tpat.SetDest().RegNo() == r && tpat.SetSrc().op == RtlOp::kIor &&
        tpat.SetSrc().mode == RtlMachineMode::kSi && tpat.SetSrc().children.size() == 2 &&
        tpat.SetSrc().children[0].IsHardReg() && !tpat.SetSrc().children[0].IsArgPointerReg() &&
        tpat.SetSrc().children[0].mode == RtlMachineMode::kSi &&
        tpat.SetSrc().children[0].RegNo() == r && tpat.SetSrc().children[1].IsConstInt()) {
      const int64_t lo16 = tpat.SetSrc().children[1].int_val;
      if (lo16 > 0 && (lo16 & ~int64_t{0xffff}) == 0) {
        return true;
      }
    }
    if (ExprReferencesRegInSrcOrMem(tpat, r)) {
      return false;
    }
    std::vector<int> tdefs;
    CollectDefinedRegs(tpat, &tdefs);
    if (std::find(tdefs.begin(), tdefs.end(), r) != tdefs.end()) {
      return false;
    }
  }
  return false;
}

// Mirrors `reorg.c:595-597, 3300, 3316-3388` (`fill_slots_from_thread`:
// `try_split`) + `config/mips/mips.md:453-480, 679-704` (`adddi3_internal_1` /
// `subdi3_internal` big-endian reg+reg `define_split`): on GP32 (`!gp64`), when
// `fill_slots_from_thread` scans forward into owned `fallthrough_b` past
// delay-ineligible / trapping non-conflicting insns, splits a 4-insn `adddi3`
// or `subdi3` `PARALLEL` in place, and steals its first word into `b`'s
// `config/mips/mips.h:1186-1193, 1241` + `config/mips/mips.c:3445-3446`:
// `$30` (`$fp`) is an allocatable `GP_REG_P` `SImode` register when
// `!frame_pointer_needed`, whereas `DImode` pairs require even alignment
// `<= 24` because `$31` (`$ra`) is fixed.
int ExtractGp32DiWordReg(const RtlExpr& e, bool frame_pointer_needed, RtlFlags* flags_out = nullptr,
                         bool* saw_di_subreg_out = nullptr) {
  if (e.IsHardReg() && e.mode == RtlMachineMode::kSi) {
    const int r = e.RegNo();
    if ((r >= 2 && r <= 25) || (r == 30 && !frame_pointer_needed)) {
      if (flags_out != nullptr) *flags_out = e.flags;
      return r;
    }
    return -1;
  }
  if (e.IsSubreg() && e.mode == RtlMachineMode::kSi && e.children.size() == 1 &&
      e.children[0].IsHardReg() && e.children[0].mode == RtlMachineMode::kDi &&
      (e.int_val == 0 || e.int_val == 1)) {
    const int base = e.children[0].RegNo();
    if (base >= 2 && base <= 24 && (base & 1) == 0) {
      if (flags_out != nullptr) *flags_out = e.children[0].flags;
      if (saw_di_subreg_out != nullptr) *saw_di_subreg_out = true;
      return base + static_cast<int>(e.int_val);
    }
    return -1;
  }
  return -1;
}

RtlFlags MergeGp32DiRegFlags(const RtlFlags& a, const RtlFlags& b) {
  RtlFlags f = a;
  f.volatil = a.volatil || b.volatil;
  f.integrated = a.integrated || b.integrated;
  return f;
}

bool IsValidGp32DiPair(int hi, int lo) {
  return hi >= 2 && hi <= 24 && !(hi & 1) && lo == hi + 1;
}

bool HasRegNoConflictNote(const RtlPatternAndNotes& pn) {
  return std::any_of(pn.reg_notes.begin(), pn.reg_notes.end(),
                     [](const RtlRegNote& n) { return n.kind == RtlMachineMode::kRegNoConflict; });
}

struct MatchedGp32SplitDiAddSub {
  bool is_add = false;
  int d_hi = -1;
  int s1_hi = -1;
  int s2_hi = -1;
  int tmp = -1;
  RtlFlags d_flags;
  RtlFlags s1_flags;
  RtlFlags s2_flags;
  RtlFlags tmp_flags;
};

// Matches `config/mips/mips.md:453-480` (`adddi3_internal_1`) and
// `config/mips/mips.md:679-704` (`subdi3_internal`) big-endian `!TARGET_64BIT`
// 4-insn `define_split` sequences.
std::optional<MatchedGp32SplitDiAddSub> MatchGp32SplitDiAddSubSequence(
    const RtlPatternAndNotes& pn0, const RtlPatternAndNotes& pn1, const RtlPatternAndNotes& pn2,
    const RtlPatternAndNotes& pn3, bool frame_pointer_needed) {
  if (HasRegNoConflictNote(pn0) || HasRegNoConflictNote(pn1) || HasRegNoConflictNote(pn2) ||
      HasRegNoConflictNote(pn3)) {
    return std::nullopt;
  }
  const RtlExpr& p0 = pn0.pattern;
  const RtlExpr& p1 = pn1.pattern;
  const RtlExpr& p2 = pn2.pattern;
  const RtlExpr& p3 = pn3.pattern;
  if (!p0.IsSet() || p0.children.size() != 2 || !p1.IsSet() || p1.children.size() != 2 ||
      !p2.IsSet() || p2.children.size() != 2 || !p3.IsSet() || p3.children.size() != 2) {
    return std::nullopt;
  }
  const RtlExpr& s0 = p0.SetSrc();
  const bool is_add = (s0.op == RtlOp::kPlus && s0.children.size() == 2);
  const bool is_sub = (s0.op == RtlOp::kLtu && s0.children.size() == 2);
  if (!is_add && !is_sub) return std::nullopt;

  RtlFlags f_r0_d, f_r0_a, f_r0_b;
  const int r0_d = ExtractGp32DiWordReg(p0.SetDest(), frame_pointer_needed, &f_r0_d);
  const int r0_a = ExtractGp32DiWordReg(s0.children[0], frame_pointer_needed, &f_r0_a);
  const int r0_b = ExtractGp32DiWordReg(s0.children[1], frame_pointer_needed, &f_r0_b);
  if (r0_d < 0 || r0_a < 0 || r0_b < 0) return std::nullopt;

  MatchedGp32SplitDiAddSub match;
  match.is_add = is_add;
  if (is_add) {
    const int d_lo = r0_d;
    match.d_hi = d_lo - 1;
    if (!IsValidGp32DiPair(match.d_hi, d_lo) || p1.SetSrc().op != RtlOp::kLtu ||
        p1.SetSrc().children.size() != 2 || p2.SetSrc().op != RtlOp::kPlus ||
        p2.SetSrc().children.size() != 2 || p3.SetSrc().op != RtlOp::kPlus ||
        p3.SetSrc().children.size() != 2) {
      return std::nullopt;
    }
    RtlFlags f_tmp1, f_r1_a, f_r1_b, f_r2_d, f_s1_hi, f_s2_hi, f_r3_d, f_r3_a, f_r3_b;
    match.tmp = ExtractGp32DiWordReg(p1.SetDest(), frame_pointer_needed, &f_tmp1);
    const int r1_a = ExtractGp32DiWordReg(p1.SetSrc().children[0], frame_pointer_needed, &f_r1_a);
    const int r1_b = ExtractGp32DiWordReg(p1.SetSrc().children[1], frame_pointer_needed, &f_r1_b);
    const int r2_d = ExtractGp32DiWordReg(p2.SetDest(), frame_pointer_needed, &f_r2_d);
    match.s1_hi = ExtractGp32DiWordReg(p2.SetSrc().children[0], frame_pointer_needed, &f_s1_hi);
    match.s2_hi = ExtractGp32DiWordReg(p2.SetSrc().children[1], frame_pointer_needed, &f_s2_hi);
    const int r3_d = ExtractGp32DiWordReg(p3.SetDest(), frame_pointer_needed, &f_r3_d);
    const int r3_a = ExtractGp32DiWordReg(p3.SetSrc().children[0], frame_pointer_needed, &f_r3_a);
    const int r3_b = ExtractGp32DiWordReg(p3.SetSrc().children[1], frame_pointer_needed, &f_r3_b);
    // Enforce exact `config/mips/mips.md:453-480` operand correspondence:
    // `p0: d_lo = s1_lo + s2_lo`, `p1: tmp = ltu(d_lo, s2_lo)`,
    // `p2: d_hi = s1_hi + s2_hi`, `p3: d_hi = d_hi + tmp`.
    if (match.tmp < 0 || match.tmp == match.d_hi || match.tmp == d_lo || r1_a != d_lo ||
        r2_d != match.d_hi || !IsValidGp32DiPair(match.s1_hi, match.s1_hi + 1) ||
        !IsValidGp32DiPair(match.s2_hi, match.s2_hi + 1) ||
        (match.d_hi == match.s1_hi && match.d_hi == match.s2_hi) || r0_a != match.s1_hi + 1 ||
        r0_b != match.s2_hi + 1 || r1_b != match.s2_hi + 1 || r3_d != match.d_hi ||
        r3_a != match.d_hi || r3_b != match.tmp) {
      return std::nullopt;
    }
    match.d_flags = MergeGp32DiRegFlags(
        f_r0_d, MergeGp32DiRegFlags(f_r2_d, MergeGp32DiRegFlags(f_r3_d, f_r3_a)));
    match.s1_flags = MergeGp32DiRegFlags(f_s1_hi, f_r0_a);
    match.s2_flags = MergeGp32DiRegFlags(f_s2_hi, MergeGp32DiRegFlags(f_r0_b, f_r1_b));
    match.tmp_flags = MergeGp32DiRegFlags(f_tmp1, f_r3_b);
    return match;
  }

  match.tmp = r0_d;
  if (p1.SetSrc().op != RtlOp::kMinus || p1.SetSrc().children.size() != 2 ||
      p2.SetSrc().op != RtlOp::kMinus || p2.SetSrc().children.size() != 2 ||
      p3.SetSrc().op != RtlOp::kMinus || p3.SetSrc().children.size() != 2) {
    return std::nullopt;
  }
  RtlFlags f_d_lo, f_r1_a, f_r1_b, f_r2_d, f_s1_hi, f_s2_hi, f_r3_d, f_r3_a, f_r3_b;
  const int d_lo = ExtractGp32DiWordReg(p1.SetDest(), frame_pointer_needed, &f_d_lo);
  match.d_hi = d_lo - 1;
  const int r1_a = ExtractGp32DiWordReg(p1.SetSrc().children[0], frame_pointer_needed, &f_r1_a);
  const int r1_b = ExtractGp32DiWordReg(p1.SetSrc().children[1], frame_pointer_needed, &f_r1_b);
  const int r2_d = ExtractGp32DiWordReg(p2.SetDest(), frame_pointer_needed, &f_r2_d);
  match.s1_hi = ExtractGp32DiWordReg(p2.SetSrc().children[0], frame_pointer_needed, &f_s1_hi);
  match.s2_hi = ExtractGp32DiWordReg(p2.SetSrc().children[1], frame_pointer_needed, &f_s2_hi);
  const int r3_d = ExtractGp32DiWordReg(p3.SetDest(), frame_pointer_needed, &f_r3_d);
  const int r3_a = ExtractGp32DiWordReg(p3.SetSrc().children[0], frame_pointer_needed, &f_r3_a);
  const int r3_b = ExtractGp32DiWordReg(p3.SetSrc().children[1], frame_pointer_needed, &f_r3_b);
  if (!IsValidGp32DiPair(match.d_hi, d_lo) || match.tmp == match.d_hi || match.tmp == d_lo ||
      r1_a != r0_a || r1_b != r0_b || r2_d != match.d_hi ||
      !IsValidGp32DiPair(match.s1_hi, match.s1_hi + 1) ||
      !IsValidGp32DiPair(match.s2_hi, match.s2_hi + 1) || match.tmp == match.s1_hi ||
      match.tmp == match.s1_hi + 1 || match.tmp == match.s2_hi || match.tmp == match.s2_hi + 1 ||
      r0_a != match.s1_hi + 1 || r0_b != match.s2_hi + 1 || r3_d != match.d_hi ||
      r3_a != match.d_hi || r3_b != match.tmp) {
    return std::nullopt;
  }
  match.d_flags =
      MergeGp32DiRegFlags(f_d_lo, MergeGp32DiRegFlags(f_r2_d, MergeGp32DiRegFlags(f_r3_d, f_r3_a)));
  match.s1_flags = MergeGp32DiRegFlags(f_s1_hi, MergeGp32DiRegFlags(f_r0_a, f_r1_a));
  match.s2_flags = MergeGp32DiRegFlags(f_s2_hi, MergeGp32DiRegFlags(f_r0_b, f_r1_b));
  match.tmp_flags = MergeGp32DiRegFlags(f_r0_d, f_r3_b);
  return match;
}

struct MatchedGp32SplitDiPair {
  RtlExpr combined_src;
  int d_hi = -1;
  RtlFlags d_flags;
  std::vector<std::pair<int, RtlFlags>> src_di_regs;
  bool saw_di_subreg = false;
  bool is_mov = false;
};

// Matches `config/mips/mips.md:1781-1790, 1824-1835, 1876-1887, 1934-1945,
// 1979-1990, 3050-3059` (`one_cmpldi2`, `nordi3`, `anddi3`, `iordi3`, `xordi3`,
// `movdi`) `!TARGET_64BIT` 2-insn `define_split` pairs.
std::optional<MatchedGp32SplitDiPair> MatchGp32SplitDiPairSequence(const RtlPatternAndNotes& pn0,
                                                                   const RtlPatternAndNotes& pn1,
                                                                   bool allow_reverse_word_order) {
  if (HasRegNoConflictNote(pn0) || HasRegNoConflictNote(pn1) || !pn0.pattern.IsSet() ||
      !pn1.pattern.IsSet() || pn0.pattern.children.size() != 2 ||
      pn1.pattern.children.size() != 2) {
    return std::nullopt;
  }
  MatchedGp32SplitDiPair match;
  auto word_reg = [&](const RtlExpr& e, RtlFlags* f_out) -> int {
    return ExtractGp32DiWordReg(e, /*frame_pointer_needed=*/true, f_out, &match.saw_di_subreg);
  };
  RtlFlags df0, df1;
  const int d0 = word_reg(pn0.pattern.SetDest(), &df0);
  const int d1 = word_reg(pn1.pattern.SetDest(), &df1);
  const bool fwd = IsValidGp32DiPair(d0, d1);
  if (!fwd && (!allow_reverse_word_order || !IsValidGp32DiPair(d1, d0))) {
    return std::nullopt;
  }
  match.d_hi = fwd ? d0 : d1;
  match.d_flags = MergeGp32DiRegFlags(df0, df1);

  auto pair_hi = [&](const RtlExpr& e0, const RtlExpr& e1, RtlFlags* f_out) -> int {
    RtlFlags f0, f1;
    const int r0 = word_reg(e0, &f0);
    const int r1 = word_reg(e1, &f1);
    if (!(fwd ? IsValidGp32DiPair(r0, r1) : IsValidGp32DiPair(r1, r0))) return -1;
    *f_out = MergeGp32DiRegFlags(f0, f1);
    return fwd ? r0 : r1;
  };

  const RtlExpr& s_src = pn0.pattern.SetSrc();
  const RtlExpr& f_src = pn1.pattern.SetSrc();
  if (s_src.op == RtlOp::kNot && f_src.op == RtlOp::kNot && s_src.children.size() == 1 &&
      f_src.children.size() == 1) {
    if (s_src.children[0].op == RtlOp::kIor && f_src.children[0].op == RtlOp::kIor &&
        s_src.children[0].children.size() == 2 && f_src.children[0].children.size() == 2) {
      RtlFlags af, bf;
      const int a_hi = pair_hi(s_src.children[0].children[0], f_src.children[0].children[0], &af);
      const int b_hi = pair_hi(s_src.children[0].children[1], f_src.children[0].children[1], &bf);
      if (a_hi < 0 || b_hi < 0) return std::nullopt;
      match.combined_src =
          RtlExpr::MakeUnary(RtlOp::kNot, RtlMachineMode::kDi,
                             RtlExpr::MakeBinary(RtlOp::kIor, RtlMachineMode::kDi,
                                                 RtlExpr::MakeReg(RtlMachineMode::kDi, a_hi, af),
                                                 RtlExpr::MakeReg(RtlMachineMode::kDi, b_hi, bf)));
      match.src_di_regs.emplace_back(a_hi, af);
      if (b_hi != a_hi) match.src_di_regs.emplace_back(b_hi, bf);
      return match;
    }
    RtlFlags af;
    const int a_hi = pair_hi(s_src.children[0], f_src.children[0], &af);
    if (a_hi < 0) return std::nullopt;
    match.combined_src = RtlExpr::MakeUnary(RtlOp::kNot, RtlMachineMode::kDi,
                                            RtlExpr::MakeReg(RtlMachineMode::kDi, a_hi, af));
    match.src_di_regs.emplace_back(a_hi, af);
    return match;
  }
  if ((s_src.op == RtlOp::kAnd || s_src.op == RtlOp::kIor || s_src.op == RtlOp::kXor) &&
      f_src.op == s_src.op && s_src.children.size() == 2 && f_src.children.size() == 2) {
    RtlFlags af, bf;
    const int a_hi = pair_hi(s_src.children[0], f_src.children[0], &af);
    const int b_hi = pair_hi(s_src.children[1], f_src.children[1], &bf);
    if (a_hi < 0 || b_hi < 0) return std::nullopt;
    match.combined_src = RtlExpr::MakeBinary(s_src.op, RtlMachineMode::kDi,
                                             RtlExpr::MakeReg(RtlMachineMode::kDi, a_hi, af),
                                             RtlExpr::MakeReg(RtlMachineMode::kDi, b_hi, bf));
    match.src_di_regs.emplace_back(a_hi, af);
    if (b_hi != a_hi) match.src_di_regs.emplace_back(b_hi, bf);
    return match;
  }
  RtlFlags af;
  const int a_hi = pair_hi(s_src, f_src, &af);
  if (a_hi < 0 || a_hi == match.d_hi) return std::nullopt;
  match.combined_src = RtlExpr::MakeReg(RtlMachineMode::kDi, a_hi, af);
  match.src_di_regs.emplace_back(a_hi, af);
  match.is_mov = true;
  return match;
}

bool IsWordDeadAfterBlockIndex(const RtlControlFlowGraph& out, const RtlBasicBlock& blk,
                               size_t end_idx, bool fp64, int r) {
  for (size_t fi = end_idx + 1; fi < blk.instructions.size(); ++fi) {
    auto np = ParsePatternAndNotes(blk.instructions[fi]);
    if (!np.ok() || IsLoopHeaderNote(np->pattern)) continue;
    MipsHardRegSet d, u;
    CollectBlockInsnHardRegRw(blk, fi, *np, /*gp64=*/false, fp64, &d, &u);
    if (u.Test(r)) return false;
    if (d.Test(r)) return true;
  }
  if (blk.successors.empty() && blk.addr_vec_targets.empty()) {
    if (out.sideband.epilogue_delay_pattern.has_value()) {
      auto ep = ParsePatternAndNotes(*out.sideband.epilogue_delay_pattern);
      if (ep.ok() && ExprReferencesRegInSrcOrMem(ep->pattern, r)) return false;
    }
    return true;
  }
  for (const auto* succs : {&blk.successors, &blk.addr_vec_targets}) {
    for (size_t succ : *succs) {
      if (IsAnyRegLiveAtBlockEntry(out, absl::MakeConstSpan(&r, 1), succ)) return false;
    }
  }
  return true;
}

bool ExprReadsDiHardReg(const RtlExpr& root, int regno) {
  auto walk = [&](const auto& self, const RtlExpr& e) -> bool {
    if (e.IsHardReg() && e.mode == RtlMachineMode::kDi && e.RegNo() == regno) return true;
    if (e.op == RtlOp::kClobber) return false;
    if (e.IsSet() && e.children.size() == 2) {
      return (e.SetDest().IsMem() && !e.SetDest().children.empty() &&
              self(self, e.SetDest().children[0])) ||
             self(self, e.SetSrc());
    }
    return std::any_of(e.children.begin(), e.children.end(),
                       [&](const RtlExpr& ch) { return self(self, ch); });
  };
  if (root.op == RtlOp::kSequence && root.children.size() == 2) {
    for (const RtlExpr& w : root.children) {
      if (auto s = RtlPatternAndNotes::FromSequenceSubInsn(w); s.ok() && walk(walk, s->pattern)) {
        return true;
      }
    }
    return false;
  }
  return walk(walk, root);
}

bool BlockReadsDiHardRegAfterIndexBeforeKill(const RtlBasicBlock& blk, size_t after_idx, int d_hi,
                                             bool fp64) {
  bool d_hi_live = true;
  bool d_lo_live = true;
  for (size_t fi = after_idx + 1; d_hi_live && d_lo_live && fi < blk.instructions.size(); ++fi) {
    auto np = ParsePatternAndNotes(blk.instructions[fi]);
    if (!np.ok() || IsLoopHeaderNote(np->pattern)) continue;
    if (ExprReadsDiHardReg(np->pattern, d_hi)) return true;
    MipsHardRegSet d, u;
    CollectBlockInsnHardRegRw(blk, fi, *np, /*gp64=*/false, fp64, &d, &u);
    if (d.Test(d_hi)) d_hi_live = false;
    if (d.Test(d_hi + 1)) d_lo_live = false;
  }
  return false;
}

// non-annulled conditional branch delay slot, unpack `b` and recombine all 4
// words back into the `DImode` `PARALLEL` at `fallthrough_b`. (3-insn
// `small_int > 0` sibling splits at `mips.md:519-540, 743-764` take a
// `CONST_INT` operand and are not matched here.)
bool TryRecombineGp32SplitDiAddSubFallthroughSteal(RtlControlFlowGraph* out_ptr, size_t b,
                                                   size_t fallthrough_b, size_t cond_target_b,
                                                   const RtlPatternAndNotes& jump_pat_notes,
                                                   const RtlPatternAndNotes& slot_pat_notes,
                                                   const sched_model::MachineModel& mm,
                                                   const CompilationProfile& profile) {
  RtlControlFlowGraph& out = *out_ptr;
  RtlBasicBlock& blk = out.rpo_blocks[b];
  RtlBasicBlock& ft_blk = out.rpo_blocks[fallthrough_b];
  const bool fp64 = mm.TargetFloat64();

  const RtlExpr& sp = slot_pat_notes.pattern;
  if (!sp.IsSet() || sp.children.size() != 2 ||
      (sp.SetSrc().op != RtlOp::kPlus && sp.SetSrc().op != RtlOp::kLtu)) {
    return false;
  }

  struct ActiveInsn {
    size_t idx = 0;
    RtlPatternAndNotes pn;
    MipsHardRegSet defs;
    MipsHardRegSet uses;
  };
  std::vector<ActiveInsn> active;
  for (size_t fi = 0; fi < ft_blk.instructions.size(); ++fi) {
    auto fp = ParsePatternAndNotes(ft_blk.instructions[fi]);
    if (!fp.ok()) break;
    if (!IsRealActiveInsn(fp->pattern)) continue;
    if (fp->pattern.op == RtlOp::kSequence || IsAnyJumpOrReturnTopExpr(fp->pattern) ||
        ContainsCallInExpr(fp->pattern)) {
      break;
    }
    MipsHardRegSet d, u;
    CollectBlockInsnHardRegRw(ft_blk, fi, *fp, /*gp64=*/false, fp64, &d, &u);
    active.push_back(ActiveInsn{.idx = fi, .pn = std::move(*fp), .defs = d, .uses = u});
  }
  if (active.size() < 3) return false;

  const MipsDelaySlotOptions branch_opts =
      MakeMipsDelaySlotOptions(profile, MipsDelaySlotKind::kBranch);
  for (size_t ai = 0; ai + 2 < active.size(); ++ai) {
    const std::optional<MatchedGp32SplitDiAddSub> matched =
        MatchGp32SplitDiAddSubSequence(slot_pat_notes, active[ai].pn, active[ai + 1].pn,
                                       active[ai + 2].pn, out.sideband.frame_pointer_needed);
    if (!matched.has_value()) continue;
    const int d_hi = matched->d_hi;
    const int s1_hi = matched->s1_hi;
    const int s2_hi = matched->s2_hi;
    const int tmp = matched->tmp;
    const bool is_add = matched->is_add;
    const RtlFlags& d_flags = matched->d_flags;
    const RtlFlags& s1_flags = matched->s1_flags;
    const RtlFlags& s2_flags = matched->s2_flags;
    const RtlFlags& tmp_flags = matched->tmp_flags;

    // Mirrors `reorg.c:595-597, 3375-3380`: for `ai > 0`,
    // `fill_slots_from_thread` checks `!insn_sets_resource_p(trial,
    // &opposite_needed, 1)` on the unsplit `PARALLEL` (`{d_hi, d_hi + 1, tmp}`)
    // before `try_split`.
    if (ai > 0) {
      const int unsplit_defs[3] = {d_hi, d_hi + 1, tmp};
      if (IsAnyRegLiveAtBlockEntry(out, unsplit_defs, cond_target_b)) {
        continue;
      }
    }

    // Verify zero RAW/WAR/WAW conflict against intervening insns `active[0..ai)`
    // and verify `reorg.c:3316-3388` would skip each intervening insn.
    MipsHardRegSet op_defs, op_uses;
    op_defs.Set(d_hi);
    op_defs.Set(d_hi + 1);
    op_defs.Set(tmp);
    op_uses.Set(s1_hi);
    op_uses.Set(s1_hi + 1);
    op_uses.Set(s2_hi);
    op_uses.Set(s2_hi + 1);
    auto sets_overlap = [](const MipsHardRegSet& a, const MipsHardRegSet& b) {
      return ((a.lo & b.lo) != 0) || ((a.hi & b.hi) != 0);
    };
    bool prefix_ok = true;
    MipsHardRegSet seen_defs, seen_uses;
    for (size_t k = 0; k < ai; ++k) {
      if (sets_overlap(active[k].defs, op_defs) || sets_overlap(active[k].uses, op_defs) ||
          sets_overlap(active[k].defs, op_uses)) {
        prefix_ok = false;
        break;
      }
      const bool blocked_by_earlier = sets_overlap(active[k].defs, seen_defs) ||
                                      sets_overlap(active[k].uses, seen_defs) ||
                                      sets_overlap(active[k].defs, seen_uses);
      std::vector<int> k_defs_vec;
      for (int r = 0; r < kMipsFirstPseudoRegister; ++r) {
        if (active[k].defs.Test(r)) k_defs_vec.push_back(r);
      }
      const bool skipped_by_reorg =
          blocked_by_earlier ||
          ExprHasMemOrVolatile(active[k].pn.pattern, /*ignore_reg_uservar=*/true) ||
          !IsEligibleForMipsDelaySlot(active[k].pn.pattern, branch_opts) ||
          IsAnyRegLiveAtBlockEntry(out, k_defs_vec, cond_target_b);
      if (!skipped_by_reorg) {
        prefix_ok = false;
        break;
      }
      seen_defs.Or(active[k].defs);
      seen_uses.Or(active[k].uses);
    }
    if (!prefix_ok) continue;

    const size_t end_idx = active[ai + 2].idx;
    if (!IsWordDeadAfterBlockIndex(out, ft_blk, end_idx, fp64, tmp)) continue;

    RtlPatternAndNotes combined;
    combined.pattern = RtlExpr::MakeParallel({
        RtlExpr::MakeSet(
            RtlExpr::MakeReg(RtlMachineMode::kDi, d_hi, d_flags),
            RtlExpr::MakeBinary(is_add ? RtlOp::kPlus : RtlOp::kMinus, RtlMachineMode::kDi,
                                RtlExpr::MakeReg(RtlMachineMode::kDi, s1_hi, s1_flags),
                                RtlExpr::MakeReg(RtlMachineMode::kDi, s2_hi, s2_flags))),
        RtlExpr::MakeClobber(RtlExpr::MakeReg(RtlMachineMode::kSi, tmp, tmp_flags)),
    });
    const std::vector<std::pair<int, RtlFlags>> src_pairs =
        (s1_hi == s2_hi)
            ? std::vector<std::pair<int, RtlFlags>>{{s1_hi,
                                                     MergeGp32DiRegFlags(s1_flags, s2_flags)}}
            : std::vector<std::pair<int, RtlFlags>>{{s1_hi, s1_flags}, {s2_hi, s2_flags}};
    for (const auto& [sr, sf] : src_pairs) {
      if (sr == d_hi) continue;
      const bool dead0 = IsWordDeadAfterBlockIndex(out, ft_blk, end_idx, fp64, sr);
      const bool dead1 = IsWordDeadAfterBlockIndex(out, ft_blk, end_idx, fp64, sr + 1);
      if (dead0 && dead1) {
        combined.reg_notes.push_back(RtlRegNote{RtlMachineMode::kRegDead, RtlOp::kExprList,
                                                RtlExpr::MakeReg(RtlMachineMode::kDi, sr, sf)});
      } else if (dead0 || dead1) {
        combined.reg_notes.push_back(
            RtlRegNote{RtlMachineMode::kRegDead, RtlOp::kExprList,
                       RtlExpr::MakeReg(RtlMachineMode::kSi, dead0 ? sr : (sr + 1), sf)});
      }
    }
    combined.reg_notes.push_back(RtlRegNote{RtlMachineMode::kRegUnused, RtlOp::kExprList,
                                            RtlExpr::MakeReg(RtlMachineMode::kSi, tmp, tmp_flags)});

    std::vector<RtlPatternAndNotes> pair = {jump_pat_notes, std::move(combined)};
    TransferStrandedRegDeadToMovedInsn(&pair, /*first_passed=*/0, /*moved_pos=*/1, mm);
    blk.instructions.back() = pair[0].ToGccPrintRtlString();
    ft_blk.instructions[active[ai].idx] = pair[1].ToGccPrintRtlString();
    ft_blk.instructions.erase(ft_blk.instructions.begin() +
                              static_cast<ptrdiff_t>(active[ai + 2].idx));
    ft_blk.instructions.erase(ft_blk.instructions.begin() +
                              static_cast<ptrdiff_t>(active[ai + 1].idx));
    ft_blk.SyncRtlInsnsFromInstructions();
    return true;
  }
  return false;
}

// Mirrors `reorg.c:3300, 3380` (`fill_slots_from_thread`: `try_split`) +
// `config/mips/mips.md:1781, 1876, 1934, 1979, 3050` (`one_cmpldi2`, `anddi3`,
// `iordi3`, `xordi3`, `movdi_internal`): on GP32 (`!gp64`), when an unfilled
// conditional branch `b` without a prior simple delay-slot candidate owns
// `fallthrough_b`, its non-annulled delay slot holds one `SImode` word of a
// split `DImode` op whose defined word is dead at `cond_target_b`, and
// `fallthrough_b`'s first real active insn holds the matching partner word
// (with either a `DI` `subreg` operand or a downstream `DI` read of the live
// destination pair in `fallthrough_b`), unpack `b` and recombine both words at
// `fallthrough_b`.
bool TryRecombineGp32SplitDiFallthroughSteal(RtlControlFlowGraph* out_ptr, size_t b,
                                             size_t fallthrough_b, size_t cond_target_b,
                                             const RtlPatternAndNotes& jump_pat_notes,
                                             const RtlPatternAndNotes& slot_pat_notes,
                                             absl::Span<const int> slot_defs,
                                             const CompilationProfile& profile) {
  RtlControlFlowGraph& out = *out_ptr;
  const sched_model::MachineModel mm = sched_model::MachineModel::FromProfile(profile);
  if (mm.Target64Bit() || cond_target_b >= out.rpo_blocks.size() || slot_defs.empty() ||
      IsAnyRegLiveAtBlockEntry(out, slot_defs, cond_target_b) || !slot_pat_notes.pattern.IsSet() ||
      BlockHasPriorSimpleDelaySlotCandidate(out.rpo_blocks[b], jump_pat_notes.pattern)) {
    return false;
  }
  if (TryRecombineGp32SplitDiAddSubFallthroughSteal(out_ptr, b, fallthrough_b, cond_target_b,
                                                    jump_pat_notes, slot_pat_notes, mm, profile)) {
    return true;
  }
  RtlBasicBlock& blk = out.rpo_blocks[b];
  RtlBasicBlock& ft_blk = out.rpo_blocks[fallthrough_b];
  size_t ft_first_idx = ft_blk.instructions.size();
  RtlPatternAndNotes ft_first_pn;
  for (size_t fi = 0; fi < ft_blk.instructions.size(); ++fi) {
    if (auto fp = ParsePatternAndNotes(ft_blk.instructions[fi]);
        fp.ok() && IsRealActiveInsn(fp->pattern)) {
      ft_first_idx = fi;
      ft_first_pn = std::move(*fp);
      break;
    }
  }
  if (ft_first_idx >= ft_blk.instructions.size() || !ft_first_pn.pattern.IsSet()) return false;
  std::optional<MatchedGp32SplitDiPair> matched =
      MatchGp32SplitDiPairSequence(slot_pat_notes, ft_first_pn, /*allow_reverse_word_order=*/true);
  if (!matched.has_value()) return false;
  const bool fp64 = mm.TargetFloat64();
  if (!matched->saw_di_subreg &&
      !BlockReadsDiHardRegAfterIndexBeforeKill(ft_blk, ft_first_idx, matched->d_hi, fp64)) {
    return false;
  }

  RtlPatternAndNotes combined;
  combined.pattern =
      RtlExpr::MakeSet(RtlExpr::MakeReg(RtlMachineMode::kDi, matched->d_hi, matched->d_flags),
                       std::move(matched->combined_src));
  for (const auto& [sr, sf] : matched->src_di_regs) {
    if (sr == matched->d_hi) continue;
    auto has_word_dead = [&](int wr) {
      auto check_notes = [&](const std::vector<RtlRegNote>& notes) {
        return std::any_of(notes.begin(), notes.end(), [&](const RtlRegNote& n) {
          if (n.kind != RtlMachineMode::kRegDead || !n.datum.IsHardReg()) return false;
          const int nr = n.datum.RegNo();
          const int nspan = std::max(1, mm.HardRegNRegs(nr, n.datum.mode));
          return wr >= nr && wr < nr + nspan;
        });
      };
      return check_notes(slot_pat_notes.reg_notes) || check_notes(ft_first_pn.reg_notes);
    };
    const bool dead0 =
        has_word_dead(sr) && IsWordDeadAfterBlockIndex(out, ft_blk, ft_first_idx, fp64, sr);
    const bool dead1 =
        has_word_dead(sr + 1) && IsWordDeadAfterBlockIndex(out, ft_blk, ft_first_idx, fp64, sr + 1);
    if (dead0 && dead1) {
      combined.reg_notes.push_back(RtlRegNote{RtlMachineMode::kRegDead, RtlOp::kExprList,
                                              RtlExpr::MakeReg(RtlMachineMode::kDi, sr, sf)});
    } else if (dead0 || dead1) {
      // Mirrors `flow.c:2527-2553`: only one word dies, so emit a partial `SI` note.
      combined.reg_notes.push_back(
          RtlRegNote{RtlMachineMode::kRegDead, RtlOp::kExprList,
                     RtlExpr::MakeReg(RtlMachineMode::kSi, dead0 ? sr : (sr + 1))});
    }
  }
  std::vector<RtlPatternAndNotes> pair = {jump_pat_notes, std::move(combined)};
  TransferStrandedRegDeadToMovedInsn(&pair, /*first_passed=*/0, /*moved_pos=*/1, mm);
  blk.instructions.back() = pair[0].ToGccPrintRtlString();
  ft_blk.instructions[ft_first_idx] = pair[1].ToGccPrintRtlString();
  return true;
}

// Mirrors `reorg.c:3316-3388, 3691-3730` (`fill_slots_from_thread` on
// `own_fallthrough`, `thread_if_true == 0`): decides whether a non-annulled
// delay-slot insn on a forward conditional branch `b` whose defined registers
// are dead at `cond_target_b` was stolen from `fallthrough_b`.
bool IsOwnFallthroughDeadOnTargetSteal(
    const RtlControlFlowGraph& out, const std::vector<bool>& entered_with_filled_end_jump, size_t b,
    size_t fallthrough_b, size_t cond_target_b, const RtlPatternAndNotes& jump_pat_notes,
    const RtlPatternAndNotes& slot_pat_notes, absl::Span<const int> slot_defs,
    bool target_has_use_before_kill, const CompilationProfile& profile) {
  const RtlBasicBlock& blk = out.rpo_blocks[b];
  const RtlBasicBlock& ft_blk = out.rpo_blocks[fallthrough_b];
  if (ft_blk.instructions.empty() || slot_defs.empty() ||
      ExprHasMemOrVolatile(slot_pat_notes.pattern, /*ignore_reg_uservar=*/true) ||
      cond_target_b <= b || cond_target_b >= out.rpo_blocks.size() || target_has_use_before_kill ||
      IsAnyRegLiveAtBlockEntry(out, slot_defs, cond_target_b) ||
      IsSlotDefKeptLiveByBarrierFreeReorgTargetScan(out, fallthrough_b, cond_target_b,
                                                    slot_pat_notes, slot_defs, profile)) {
    return false;
  }
  const RtlExpr* ite = GetCondJumpIfThenElse(jump_pat_notes.pattern);
  bool mostly_false_fwd = false;
  if (ite != nullptr && ite->children.size() == 3) {
    const RtlExpr& cond = ite->children[0];
    const bool lbl_first =
        (ite->children[1].op == RtlOp::kLabelRef && ite->children[2].op == RtlOp::kPc);
    const bool pc_first =
        (ite->children[1].op == RtlOp::kPc && ite->children[2].op == RtlOp::kLabelRef);
    if ((lbl_first && cond.op == RtlOp::kEq) || (pc_first && cond.op == RtlOp::kNe)) {
      mostly_false_fwd = true;
    } else if (lbl_first && cond.children.size() == 2 && cond.children[1].IsConstInt() &&
               cond.children[1].IntVal() == 0 &&
               (cond.op == RtlOp::kLt || cond.op == RtlOp::kLe || cond.op == RtlOp::kLtu ||
                cond.op == RtlOp::kLeu)) {
      mostly_false_fwd = true;
    }
  }
  // Mirrors `reorg.c:3316-3388` (`fill_slots_from_thread`, `own_thread == 1`):
  // GCC scans past non-conflicting delay-slot-ineligible insns (e.g., loads)
  // in `ft_blk`, so `slot_defs` may be consumed by a subsequent insn (including
  // a trailing `SEQUENCE`) after an independent leading load.
  const MipsDelaySlotOptions ft_branch_opts =
      MakeMipsDelaySlotOptions(profile, MipsDelaySlotKind::kBranch);
  const auto ft_mm = sched_model::MachineModel::FromProfile(profile);
  auto insn_reads_slot_def = [&](const RtlPatternAndNotes& pn, size_t fi) -> bool {
    for (int r : slot_defs) {
      if (ExprReferencesRegInSrcOrMem(pn.pattern, r)) return true;
    }
    if (!ContainsCallInExpr(pn.pattern)) return false;
    // `reorg.c:429, 551`: `CALL_INSN_FUNCTION_USAGE` carries call-arg
    // reads (or default O32 arg regs when `final` erased explicit fusage).
    RtlPatternAndNotes call_pn = pn;
    if (!call_pn.has_explicit_call_fusage && fi < ft_blk.rtl_insns.size() &&
        ft_blk.rtl_insns[fi].has_explicit_call_fusage) {
      call_pn.has_explicit_call_fusage = true;
      call_pn.call_fusage = ft_blk.rtl_insns[fi].call_fusage;
    }
    MipsHardRegSet call_defs, call_uses;
    ApplyCallClobbersAndUses(call_pn, ft_mm.Target64Bit(), ft_mm.TargetFloat64(), &call_defs,
                             &call_uses, /*include_call_arg_uses=*/true);
    return std::any_of(slot_defs.begin(), slot_defs.end(), [&](int r) {
      return r >= 0 && r < kMipsFirstPseudoRegister && call_uses.Test(r);
    });
  };
  bool ft_first_reads_slot_def = false;
  size_t ft_consumer_idx = ft_blk.instructions.size();
  bool ft_consumer_is_noteless_stack_store = false;
  auto is_noteless_stack_store_of_slot_def = [&](const RtlPatternAndNotes& pn) -> bool {
    if (slot_defs.size() != 1 || !slot_pat_notes.pattern.IsSet() ||
        slot_pat_notes.pattern.SetSrc().IsReg() || !pn.pattern.IsSet() ||
        !pn.pattern.SetDest().IsMem() || pn.pattern.SetDest().flags.volatil ||
        pn.pattern.SetDest().children.size() != 1) {
      return false;
    }
    const RtlExpr& addr = pn.pattern.SetDest().children[0];
    const bool is_sp_or_fp_addr =
        (addr.IsHardReg() && (addr.RegNo() == 29 || addr.RegNo() == 30)) ||
        (addr.op == RtlOp::kPlus && addr.children.size() == 2 && addr.children[0].IsHardReg() &&
         (addr.children[0].RegNo() == 29 || addr.children[0].RegNo() == 30) &&
         addr.children[1].IsConstInt());
    if (!is_sp_or_fp_addr) return false;
    const int sr = slot_defs[0];
    const RtlExpr& ssrc = pn.pattern.SetSrc();
    const bool src_matches = (ssrc.IsHardReg() && ssrc.RegNo() == sr) ||
                             (ssrc.IsSubreg() && ssrc.int_val == 0 && !ssrc.children.empty() &&
                              ssrc.children[0].IsHardReg() && ssrc.children[0].RegNo() == sr);
    if (!src_matches) return false;
    return std::none_of(pn.reg_notes.begin(), pn.reg_notes.end(), [&](const RtlRegNote& n) {
      return n.kind == RtlMachineMode::kRegDead && n.datum.IsHardReg() && n.datum.RegNo() == sr;
    });
  };
  std::vector<RtlExpr> skipped_patterns;
  for (size_t fi = 0; fi < ft_blk.instructions.size(); ++fi) {
    auto fp = ParsePatternAndNotes(ft_blk.instructions[fi]);
    if (!fp.ok() || !IsRealActiveInsn(fp->pattern)) continue;
    if (fp->pattern.op == RtlOp::kSequence && fp->pattern.children.size() == 2) {
      for (int ci = 0; ci < 2 && !ft_first_reads_slot_def; ++ci) {
        if (auto sp = RtlPatternAndNotes::FromSequenceSubInsn(fp->pattern.children[ci]);
            sp.ok() && insn_reads_slot_def(*sp, fi)) {
          ft_first_reads_slot_def = true;
          ft_consumer_idx = fi;
          ft_consumer_is_noteless_stack_store = is_noteless_stack_store_of_slot_def(*sp);
        }
      }
      break;
    }
    if (insn_reads_slot_def(*fp, fi)) {
      ft_first_reads_slot_def = true;
      ft_consumer_idx = fi;
      ft_consumer_is_noteless_stack_store = is_noteless_stack_store_of_slot_def(*fp);
      break;
    }
    // `reorg.c:3335-3388` (`own_fallthrough`, `thread_if_true == 0`): only an
    // eligible, non-trapping, non-memory insn that does not conflict with
    // earlier skipped insns and whose defined regs are dead at `cond_target_b`
    // would have been stolen ahead of `slot_pat_notes`.
    bool fp_is_competing_ft_fill = false;
    if (IsEligibleForMipsDelaySlot(fp->pattern, ft_branch_opts) &&
        !PatternMayTrapForReorg(fp->pattern) &&
        !ExprHasMemOrVolatile(fp->pattern, /*ignore_reg_uservar=*/true) &&
        std::none_of(skipped_patterns.begin(), skipped_patterns.end(), [&](const RtlExpr& prev) {
          return PatternsConflictForReorg(prev, fp->pattern);
        })) {
      std::vector<int> fp_defs;
      CollectDefinedRegs(fp->pattern, &fp_defs);
      fp_is_competing_ft_fill = !IsAnyRegLiveAtBlockEntry(out, fp_defs, cond_target_b);
    }
    if (IsAnyJumpOrReturnTopExpr(fp->pattern) || IsReorgStopSearchPattern(fp->pattern) ||
        ContainsCallInExpr(fp->pattern) ||
        PatternsConflictForReorg(fp->pattern, slot_pat_notes.pattern) || fp_is_competing_ft_fill) {
      break;
    }
    skipped_patterns.push_back(fp->pattern);
  }
  if (!ft_first_reads_slot_def && b > 0 && !out.rpo_blocks[b - 1].instructions.empty() &&
      IsAnyRegLiveAtBlockEntry(out, slot_defs, fallthrough_b)) {
    const auto& prev_blk = out.rpo_blocks[b - 1];
    const bool prev_falls_through_to_b =
        std::find(prev_blk.successors.begin(), prev_blk.successors.end(), b) !=
        prev_blk.successors.end();
    auto prev_last = ParsePatternAndNotes(prev_blk.instructions.back());
    // `reorg.c:2739`: if `b - 1` fell through to `b` with an annulled
    // `insn/s` branch, `mark_target_live_regs(b)` had to traverse `b`'s
    // unfilled jump during `fill_eager_delay_slots` rather than breaking on a
    // `fill_simple_delay_slots` `SEQUENCE` in `b`.
    if (prev_falls_through_to_b && prev_last.ok() && prev_last->pattern.op == RtlOp::kSequence &&
        prev_last->pattern.children.size() == 2 &&
        prev_last->pattern.children[0].op == RtlOp::kJumpInsn &&
        prev_last->pattern.children[0].flags.unchanging &&
        prev_last->pattern.children[1].flags.in_struct &&
        !IsOptimizeSkipSequenceBlock(out, b - 1, prev_last->pattern.children[0].flags.unchanging,
                                     prev_last->pattern.children[1],
                                     /*is_cond_jump=*/true)) {
      ft_first_reads_slot_def = true;
    }
  }
  const bool b_has_simple_cand = BlockHasPriorSimpleDelaySlotCandidate(blk, jump_pat_notes.pattern);
  bool ft_tail_shape_ok = false;
  auto ft_last_p = ParsePatternAndNotes(ft_blk.instructions.back());
  if (ft_last_p.ok()) {
    if (entered_with_filled_end_jump[fallthrough_b]) {
      ft_tail_shape_ok = (ft_consumer_idx + 1 < ft_blk.instructions.size()) ||
                         ExpressionsConflict(slot_pat_notes.pattern, ft_last_p->pattern);
    } else if (!ft_blk.addr_vec_targets.empty()) {
      // Mirrors `stmt.c:4991-5051` (`do_tablejump`) + `reorg.c:3633-3720`
      // (`fill_eager_delay_slots`): an unfilled `tablejump` dispatch block
      // begins with the index scaling / table address setup that `reorg` steals
      // into the preceding range-check branch's delay slot.
      ft_tail_shape_ok = true;
    } else {
      ft_tail_shape_ok = !IsAnyJumpOrReturnTopExpr(ft_last_p->pattern);
    }
  }
  bool b_has_no_prior_insns = true;
  for (size_t bi = 0; bi + 1 < blk.instructions.size(); ++bi) {
    auto bp = ParsePatternAndNotes(blk.instructions[bi]);
    if (bp.ok() && IsRealActiveInsn(bp->pattern)) {
      b_has_no_prior_insns = false;
      break;
    }
  }
  if ((mostly_false_fwd ||
       (b_has_no_prior_insns &&
        (ft_blk.instructions.size() == 1 || !entered_with_filled_end_jump[fallthrough_b]))) &&
      ft_first_reads_slot_def && !b_has_simple_cand && ft_tail_shape_ok) {
    return true;
  }

  // Mirrors `reorg.c:3691-3714` (`fill_eager_delay_slots`): even when
  // `mostly_true_jump > 0`, if `cond_target_b` cannot fill the branch's delay
  // slot (neither non-annulled nor `annul_false`), GCC falls back to
  // `fill_slots_from_thread(fallthrough_insn, ..., thread_if_true = 0)`.
  // `ft_consumer_is_noteless_stack_store` is a conservative witness
  // disambiguating `ft_blk`-stolen reload output-reload pairs from `B0`-owned
  // delay slots when `B0` is non-empty and `mostly_true_jump > 0`.
  if (ft_first_reads_slot_def && ft_consumer_is_noteless_stack_store && ft_tail_shape_ok &&
      !HasBackwardSimpleDelaySlotCandidate(blk, jump_pat_notes.pattern, ft_branch_opts)) {
    const MipsDelaySlotOptions annul_false_opts = MakeMipsDelaySlotOptions(
        profile, MipsDelaySlotKind::kBranch, MipsDelaySlotAnnulMode::kAnnulFalse);
    // Compute pre-steal fallthrough entry liveness:
    // `(live_in(ft_blk) \ slot_defs) ∪ slot_reads` (`reorg.c:3694`).
    bool gp64 = false;
    bool fp64 = false;
    DetectMipsRegisterWidthFlags(out, &profile, &gp64, &fp64);
    MipsHardRegSet slot_defs_hr;
    MipsHardRegSet slot_reads_hr;
    CollectHardRegDefsAndUses(slot_pat_notes.pattern, gp64, fp64, &slot_defs_hr, &slot_reads_hr);
    auto any_live_at_pre_steal_ft_entry = [&](const MipsHardRegSet& defs_hr) -> bool {
      for (int r = 0; r < kMipsFirstPseudoRegister; ++r) {
        if (!defs_hr.Test(r)) continue;
        if (slot_reads_hr.Test(r)) return true;
        if (!slot_defs_hr.Test(r) &&
            IsAnyRegLiveAtBlockEntry(out, absl::MakeConstSpan(&r, 1), fallthrough_b)) {
          return true;
        }
      }
      return false;
    };
    bool target_can_fill = false;
    std::vector<RtlExpr> earlier_target;
    for (const std::string& ts : out.rpo_blocks[cond_target_b].instructions) {
      auto tp = ParsePatternAndNotes(ts);
      if (!tp.ok() || !IsRealActiveInsn(tp->pattern)) continue;
      if (tp->pattern.op == RtlOp::kSequence || IsAnyJumpOrReturnTopExpr(tp->pattern) ||
          IsReorgStopSearchPattern(tp->pattern) || ContainsCallInExpr(tp->pattern)) {
        break;
      }
      const bool conflicts_earlier = std::any_of(
          earlier_target.begin(), earlier_target.end(),
          [&](const RtlExpr& prev) { return PatternsConflictForReorg(prev, tp->pattern); });
      if (!conflicts_earlier) {
        MipsHardRegSet tdefs_hr;
        MipsHardRegSet tuses_hr;
        CollectHardRegDefsAndUses(tp->pattern, gp64, fp64, &tdefs_hr, &tuses_hr);
        const bool non_annul_ok = IsEligibleForMipsDelaySlot(tp->pattern, ft_branch_opts) &&
                                  !PatternMayTrapForReorg(tp->pattern) &&
                                  !ExprHasMemOrVolatile(tp->pattern, /*ignore_reg_uservar=*/true) &&
                                  !any_live_at_pre_steal_ft_entry(tdefs_hr);
        const bool annul_false_ok = IsEligibleForMipsDelaySlot(tp->pattern, annul_false_opts);
        if (non_annul_ok || annul_false_ok) {
          target_can_fill = true;
          break;
        }
      }
      earlier_target.push_back(tp->pattern);
    }
    if (!target_can_fill) {
      return true;
    }
  }

  // Mirrors `reorg.c:3316-3388, 3691-3730` + `optabs.c:2485-2510`: on GP32,
  // when `mostly_false_fwd` holds or `b` has no prior insns and `cond_target_b`
  // immediately stops `fill_slots_from_thread` (so `fill_eager_delay_slots`
  // falls back to `own_fallthrough`), a delay slot setting one `SImode` half of
  // a GP32 `DImode` pair `d_hi` (either as `(subreg:SI (reg:DI d_hi) w)` or
  // flattened by `final.c:1933, 2095-2107` to bare `(reg:SI d_hi+w)`) whose
  // partner half is defined and combined `DImode` pair is consumed inside
  // `ft_blk` (before any overwrite of the slot reg and strictly before any
  // trailing filled end jump) was stolen from `ft_blk`.
  if (ft_mm.Target64Bit() || (!mostly_false_fwd && !b_has_no_prior_insns) || b_has_simple_cand ||
      !slot_pat_notes.pattern.IsSet() || slot_defs.size() != 1) {
    return false;
  }
  auto extract_di_half_dest = [](const RtlExpr& dst, int* out_d_hi, int* out_word) -> bool {
    if (dst.IsSubreg() && dst.mode == RtlMachineMode::kSi && dst.children.size() == 1 &&
        dst.children[0].IsHardReg() && dst.children[0].mode == RtlMachineMode::kDi &&
        (dst.int_val == 0 || dst.int_val == 1)) {
      const int hi = dst.children[0].RegNo();
      if (hi >= 2 && hi <= 24 && (hi & 1) == 0) {
        *out_d_hi = hi;
        *out_word = static_cast<int>(dst.int_val);
        return true;
      }
    }
    if (dst.IsHardReg() && !dst.IsArgPointerReg() && dst.mode == RtlMachineMode::kSi) {
      const int r = dst.RegNo();
      if (r >= 2 && r <= 25) {
        *out_d_hi = r & ~1;
        *out_word = r & 1;
        return true;
      }
    }
    return false;
  };
  int d_hi = -1;
  int slot_word = -1;
  if (!extract_di_half_dest(slot_pat_notes.pattern.SetDest(), &d_hi, &slot_word)) {
    return false;
  }
  if (!mostly_false_fwd) {
    bool target_stops_thread = false;
    for (const std::string& ts : out.rpo_blocks[cond_target_b].instructions) {
      auto tp = ParsePatternAndNotes(ts);
      if (!tp.ok() || !IsRealActiveInsn(tp->pattern)) continue;
      target_stops_thread = IsAnyJumpOrReturnTopExpr(tp->pattern) ||
                            IsReorgStopSearchPattern(tp->pattern) ||
                            ContainsCallInExpr(tp->pattern);
      break;
    }
    if (!target_stops_thread) {
      return false;
    }
  }
  const int slot_reg = d_hi + slot_word;
  const int partner_reg = d_hi + (1 - slot_word);
  auto expr_reads_di_pair = [&](const RtlExpr& root) -> bool {
    auto walk = [&](const auto& self, const RtlExpr& e) -> bool {
      if (e.IsHardReg() && e.mode == RtlMachineMode::kDi && e.RegNo() == d_hi) return true;
      if (e.op == RtlOp::kClobber) return false;
      if (e.IsSet() && e.children.size() == 2) {
        return (e.SetDest().IsMem() && !e.SetDest().children.empty() &&
                self(self, e.SetDest().children[0])) ||
               self(self, e.SetSrc());
      }
      if (e.IsSubreg() && !e.children.empty() && e.children[0].IsHardReg()) {
        return e.children[0].mode == RtlMachineMode::kDi && e.children[0].RegNo() == d_hi &&
               e.int_val == slot_word;
      }
      return std::any_of(e.children.begin(), e.children.end(),
                         [&](const RtlExpr& ch) { return self(self, ch); });
    };
    return walk(walk, root);
  };
  const size_t scan_limit = entered_with_filled_end_jump[fallthrough_b]
                                ? (ft_blk.instructions.size() - 1)
                                : ft_blk.instructions.size();
  bool saw_partner_def = false;
  bool saw_di_read = false;
  std::vector<RtlExpr> di_skipped;
  for (size_t fi = 0; fi < scan_limit; ++fi) {
    auto fp = ParsePatternAndNotes(ft_blk.instructions[fi]);
    if (!fp.ok() || !IsRealActiveInsn(fp->pattern)) continue;
    if (IsAnyJumpOrReturnTopExpr(fp->pattern) || IsReorgStopSearchPattern(fp->pattern) ||
        ContainsCallInExpr(fp->pattern)) {
      break;
    }
    if (saw_partner_def && expr_reads_di_pair(fp->pattern)) {
      saw_di_read = true;
      break;
    }
    std::vector<int> fp_defs;
    CollectDefinedRegs(fp->pattern, &fp_defs);
    const bool writes_slot = std::find(fp_defs.begin(), fp_defs.end(), slot_reg) != fp_defs.end();
    const bool writes_partner =
        std::find(fp_defs.begin(), fp_defs.end(), partner_reg) != fp_defs.end();
    if (!saw_partner_def) {
      if (writes_partner && !writes_slot) {
        saw_partner_def = true;
        continue;
      }
      if (PatternsConflictForReorg(fp->pattern, slot_pat_notes.pattern)) {
        break;
      }
      const bool competing_fill = IsEligibleForMipsDelaySlot(fp->pattern, ft_branch_opts) &&
                                  !PatternMayTrapForReorg(fp->pattern) &&
                                  !ExprHasMemOrVolatile(fp->pattern, /*ignore_reg_uservar=*/true) &&
                                  std::none_of(di_skipped.begin(), di_skipped.end(),
                                               [&](const RtlExpr& prev) {
                                                 return PatternsConflictForReorg(prev, fp->pattern);
                                               }) &&
                                  !IsAnyRegLiveAtBlockEntry(out, fp_defs, cond_target_b);
      if (competing_fill) {
        break;
      }
      di_skipped.push_back(fp->pattern);
    } else if (writes_slot || writes_partner) {
      break;
    }
  }
  return saw_partner_def && saw_di_read;
}

FallthroughSequenceResult TryInvertFallthroughThreadSequence(
    RtlControlFlowGraph* out_ptr, std::vector<bool>* entered_with_filled_end_jump_ptr,
    std::vector<EagerStolenSlotSite>* stolen_sites, BlockProvenance* provenance, size_t b,
    const RtlExpr& jump_sub, const RtlPatternAndNotes& jump_pat_notes,
    const RtlPatternAndNotes& slot_pat_notes, bool is_cond_jump, bool is_simple_uncond_jump,
    const CompilationProfile& profile) {
  RtlControlFlowGraph& out = *out_ptr;
  std::vector<bool>& entered_with_filled_end_jump = *entered_with_filled_end_jump_ptr;
  auto& blk = out.rpo_blocks[b];
  const RtlExpr& jump_pat = jump_pat_notes.pattern;
  auto union_prov_from_b = [&](size_t dst_b) {
    if (provenance != nullptr && b < provenance->size() && dst_b < provenance->size()) {
      (*provenance)[dst_b].insert((*provenance)[b].begin(), (*provenance)[b].end());
    }
  };
  auto insert_block_at = [&](size_t insert_idx, RtlBasicBlock new_blk,
                             const absl::btree_set<size_t>* explicit_sources = nullptr) {
    InsertBlockAt(&out, insert_idx, std::move(new_blk), stolen_sites, provenance, explicit_sources);
    entered_with_filled_end_jump.insert(
        entered_with_filled_end_jump.begin() + static_cast<ptrdiff_t>(insert_idx), false);
  };

  if (!is_cond_jump) {
    const auto cur_preds = BuildPredecessors(out);
    if (is_simple_uncond_jump &&
        IsUncondTargetStealAfterCond(out, b, cur_preds, entered_with_filled_end_jump)) {
      return FallthroughSequenceResult::kProceedAsTargetSteal;
    }
    return FallthroughSequenceResult::kHandledOrSkipped;
  }

  std::vector<int> slot_defs;
  CollectDefinedRegs(slot_pat_notes.pattern, &slot_defs);
  bool jump_reads_slot_def = false;
  for (int r : slot_defs) {
    if (ExprReferencesRegInSrcOrMem(jump_pat, r)) {
      jump_reads_slot_def = true;
      break;
    }
  }

  // Trailing conditional jump (e.g., loop latch) whose fallthrough block
  // became empty when Stage 0 stripped the function epilogue: restore the
  // trailing fallthrough block holding `slot_pat`, unless `slot_defs` is
  // live at the branch target (proving `slot_pat` was stolen from target).
  if (blk.successors.size() == 1 && b + 1 == out.rpo_blocks.size() &&
      (jump_reads_slot_def || jump_sub.flags.unchanging)) {
    if (jump_sub.flags.unchanging || !IsAnyRegLiveAtBlockEntry(out, slot_defs, blk.successors[0])) {
      blk.instructions.back() = jump_pat_notes.ToGccPrintRtlString();
      RtlBasicBlock new_ft;
      new_ft.id = static_cast<uint32_t>(b + 1);
      new_ft.has_label = false;
      new_ft.instructions.push_back(slot_pat_notes.ToGccPrintRtlString());
      out.rpo_blocks[b].successors.push_back(b + 1);
      out.rpo_blocks.push_back(std::move(new_ft));
      if (provenance != nullptr) {
        provenance->push_back((*provenance)[b]);
      }
      entered_with_filled_end_jump.push_back(false);
      return FallthroughSequenceResult::kHandledOrSkipped;
    }
    return FallthroughSequenceResult::kProceedAsTargetSteal;
  }

  if (blk.successors.size() != 2 || b + 1 >= out.rpo_blocks.size()) {
    return FallthroughSequenceResult::kHandledOrSkipped;
  }
  const size_t fallthrough_b = b + 1;
  const size_t cond_target_b =
      (blk.successors[0] == fallthrough_b) ? blk.successors[1] : blk.successors[0];

  const auto preds = BuildPredecessors(out);
  auto& ft_blk = out.rpo_blocks[fallthrough_b];
  const bool own_fallthrough =
      !ft_blk.has_label && preds[fallthrough_b].size() == 1 && preds[fallthrough_b][0] == b;

  RtlPatternAndNotes ft_bare_jump_pat_notes;
  const bool ft_stole_from_end_jump = DetectFallthroughEndJumpSteal(
      out, entered_with_filled_end_jump, b, fallthrough_b, cond_target_b, own_fallthrough, jump_sub,
      jump_pat, slot_pat_notes, slot_defs, jump_reads_slot_def, profile, &ft_bare_jump_pat_notes);

  if (!jump_sub.flags.unchanging && jump_reads_slot_def && !ft_stole_from_end_jump &&
      (FallthroughSingleJumpForbiddenByOptimizeSkip(out, b, fallthrough_b, cond_target_b,
                                                    own_fallthrough, jump_sub, jump_pat,
                                                    slot_pat_notes.pattern, profile) ||
       (!IsAnyRegLiveAtBlockEntry(out, slot_defs, fallthrough_b) &&
        (IsSlotKilledOnFallthrough(out, slot_pat_notes.pattern, fallthrough_b) ||
         (cond_target_b < out.rpo_blocks.size() &&
          IsAnyRegLiveAtBlockEntry(out, slot_defs, cond_target_b)))))) {
    return FallthroughSequenceResult::kProceedAsTargetSteal;
  }

  std::optional<size_t> shared_ret_insert_b;
  if (!jump_sub.flags.unchanging && !jump_reads_slot_def && !ft_stole_from_end_jump &&
      cond_target_b <= b && cond_target_b < out.rpo_blocks.size() && !slot_defs.empty() &&
      !IsAnyRegLiveAtBlockEntry(out, slot_defs, cond_target_b) &&
      !IsSlotKilledOnFallthrough(out, slot_pat_notes.pattern, fallthrough_b)) {
    bool sets_ret_reg = false;
    for (int r : slot_defs) {
      if (r == 2 || r == 3 || r == 32 || r == 33) {
        sets_ret_reg = true;
        break;
      }
    }
    if (sets_ret_reg) {
      shared_ret_insert_b = FindSharedReturnLatchInsertBlock(out, preds, fallthrough_b);
    }
  }
  const bool shared_return_latch_ft = shared_ret_insert_b.has_value();
  if (!jump_sub.flags.unchanging && !jump_reads_slot_def && !ft_stole_from_end_jump &&
      !shared_return_latch_ft && own_fallthrough &&
      TryInvertSharedJoinTargetAndLoopLatchFallthroughSteal(&out, preds, b, fallthrough_b,
                                                            cond_target_b, jump_pat_notes,
                                                            slot_pat_notes, slot_defs, profile)) {
    return FallthroughSequenceResult::kHandledOrSkipped;
  }

  bool blocks_earlier_ft_end_jump_steal = false;
  if (!jump_sub.flags.unchanging && !jump_reads_slot_def && !ft_stole_from_end_jump &&
      !shared_return_latch_ft && blk.has_label && !slot_defs.empty() &&
      cond_target_b < out.rpo_blocks.size() &&
      !IsAnyRegLiveAtBlockEntry(out, slot_defs, cond_target_b)) {
    bool slot_def_set_earlier_in_b = false;
    for (size_t bi = 0; bi + 1 < blk.instructions.size(); ++bi) {
      auto bp = ParsePatternAndNotes(blk.instructions[bi]);
      if (!bp.ok() || !IsRealActiveInsn(bp->pattern)) {
        continue;
      }
      std::vector<int> bdefs;
      CollectDefinedRegs(bp->pattern, &bdefs);
      for (int r : slot_defs) {
        if (std::find(bdefs.begin(), bdefs.end(), r) != bdefs.end()) {
          slot_def_set_earlier_in_b = true;
          break;
        }
      }
      if (slot_def_set_earlier_in_b) {
        break;
      }
    }
    if (!slot_def_set_earlier_in_b) {
      for (size_t p_blk : preds[b]) {
        if (p_blk >= b || p_blk + 1 >= out.rpo_blocks.size() ||
            out.rpo_blocks[p_blk].instructions.empty()) {
          continue;
        }
        const auto& p_ft = out.rpo_blocks[p_blk + 1];
        if (p_ft.has_label || preds[p_blk + 1].size() != 1 || preds[p_blk + 1][0] != p_blk ||
            p_ft.instructions.empty()) {
          continue;
        }
        auto p_ft_last = ParsePatternAndNotes(p_ft.instructions.back());
        auto p_last = ParsePatternAndNotes(out.rpo_blocks[p_blk].instructions.back());
        if (!p_ft_last.ok() || !p_last.ok()) {
          continue;
        }
        std::vector<int> p_defs;
        if (!entered_with_filled_end_jump[p_blk + 1] &&
            (IsSimpleUncondJumpExpr(p_ft_last->pattern) || IsReturnExpr(p_ft_last->pattern)) &&
            p_last->pattern.op == RtlOp::kSequence && p_last->pattern.children.size() == 2 &&
            p_last->pattern.children[0].op == RtlOp::kJumpInsn &&
            !p_last->pattern.children[1].flags.in_struct) {
          auto p_jump = RtlPatternAndNotes::FromSequenceSubInsn(p_last->pattern.children[0]);
          auto p_slot = RtlPatternAndNotes::FromSequenceSubInsn(p_last->pattern.children[1]);
          if (p_jump.ok() && p_slot.ok() && IsCondJumpExpr(p_jump->pattern)) {
            CollectDefinedRegs(p_slot->pattern, &p_defs);
          }
        } else if (entered_with_filled_end_jump[p_blk + 1] &&
                   !entered_with_filled_end_jump[p_blk] && p_ft.instructions.size() == 1 &&
                   IsCondJumpExpr(p_last->pattern) && p_ft_last->pattern.op == RtlOp::kSequence &&
                   p_ft_last->pattern.children.size() == 2 &&
                   p_ft_last->pattern.children[0].op == RtlOp::kJumpInsn &&
                   !p_ft_last->pattern.children[1].flags.in_struct) {
          auto ft_jump = RtlPatternAndNotes::FromSequenceSubInsn(p_ft_last->pattern.children[0]);
          auto ft_slot = RtlPatternAndNotes::FromSequenceSubInsn(p_ft_last->pattern.children[1]);
          if (ft_jump.ok() && ft_slot.ok() &&
              (IsSimpleUncondJumpExpr(ft_jump->pattern) || IsReturnExpr(ft_jump->pattern))) {
            CollectDefinedRegs(ft_slot->pattern, &p_defs);
          }
        }
        bool overlaps = false;
        for (int r : p_defs) {
          if (std::find(slot_defs.begin(), slot_defs.end(), r) != slot_defs.end()) {
            overlaps = true;
            break;
          }
        }
        if (overlaps) {
          blocks_earlier_ft_end_jump_steal = true;
          break;
        }
      }
    }
  }
  if (!jump_sub.flags.unchanging && !jump_reads_slot_def && !ft_stole_from_end_jump &&
      !shared_return_latch_ft && !blocks_earlier_ft_end_jump_steal && own_fallthrough &&
      (IsDiamondSplitDiSubregSteal(out, fallthrough_b, cond_target_b, slot_pat_notes) ||
       (!BlockHasPriorSimpleDelaySlotCandidate(blk, jump_pat_notes.pattern) &&
        TryInvertMergedTargetFallthroughChain(out, preds, b, fallthrough_b, cond_target_b, jump_pat,
                                              slot_pat_notes, slot_defs, profile)))) {
    blk.instructions.back() = jump_pat_notes.ToGccPrintRtlString();
    const size_t ct_ins_pos = FirstNonNoteInsertPos(out.rpo_blocks[cond_target_b]);
    out.rpo_blocks[cond_target_b].instructions.insert(
        out.rpo_blocks[cond_target_b].instructions.begin() + static_cast<ptrdiff_t>(ct_ins_pos),
        slot_pat_notes.ToGccPrintRtlString());
    union_prov_from_b(cond_target_b);
    return FallthroughSequenceResult::kHandledOrSkipped;
  }
  bool target_has_use_before_kill = false;
  if (cond_target_b < out.rpo_blocks.size() && !slot_defs.empty()) {
    for (int r : slot_defs) {
      for (const std::string& ts : out.rpo_blocks[cond_target_b].instructions) {
        auto tp = ParsePatternAndNotes(ts);
        if (!tp.ok() || IsLoopHeaderNote(tp->pattern) || tp->pattern.op == RtlOp::kClobber) {
          continue;
        }
        if (tp->pattern.op == RtlOp::kUse) {
          if (r != 31 && ExprReferencesRegInSrcOrMem(tp->pattern, r)) {
            target_has_use_before_kill = true;
            break;
          }
          continue;
        }
        if (ExprReferencesRegInSrcOrMem(tp->pattern, r)) {
          break;
        }
        std::vector<int> tdefs;
        CollectDefinedRegs(tp->pattern, &tdefs);
        if (std::find(tdefs.begin(), tdefs.end(), r) != tdefs.end()) {
          break;
        }
      }
      if (target_has_use_before_kill) {
        break;
      }
    }
  }
  const bool own_ft_dead_on_target_steal =
      !jump_sub.flags.unchanging && !jump_reads_slot_def && !ft_stole_from_end_jump &&
      !shared_return_latch_ft && !blocks_earlier_ft_end_jump_steal && own_fallthrough &&
      IsOwnFallthroughDeadOnTargetSteal(out, entered_with_filled_end_jump, b, fallthrough_b,
                                        cond_target_b, jump_pat_notes, slot_pat_notes, slot_defs,
                                        target_has_use_before_kill, profile);

  if (!jump_sub.flags.unchanging && own_fallthrough &&
      (cond_target_b <= b || (cond_target_b < out.rpo_blocks.size() &&
                              IsAnyRegLiveAtBlockEntry(out, slot_defs, cond_target_b))) &&
      FindOppositeArithCompensationInFallthroughBlock(out, preds, b, cond_target_b,
                                                      slot_pat_notes.pattern) >= 0) {
    return FallthroughSequenceResult::kProceedAsTargetSteal;
  }

  if (!jump_sub.flags.unchanging && !jump_reads_slot_def && !ft_stole_from_end_jump &&
      !shared_return_latch_ft && !blocks_earlier_ft_end_jump_steal &&
      !own_ft_dead_on_target_steal && own_fallthrough &&
      TryRecombineGp32SplitDiFallthroughSteal(&out, b, fallthrough_b, cond_target_b, jump_pat_notes,
                                              slot_pat_notes, slot_defs, profile)) {
    return FallthroughSequenceResult::kHandledOrSkipped;
  }

  if (!jump_sub.flags.unchanging && !jump_reads_slot_def && !ft_stole_from_end_jump &&
      !shared_return_latch_ft && !blocks_earlier_ft_end_jump_steal &&
      !own_ft_dead_on_target_steal &&
      (IsSolePredTargetReloadSlotSteal(out, preds, b, fallthrough_b, cond_target_b, jump_pat,
                                       slot_pat_notes, slot_defs, profile) ||
       IsTargetLargeIntHiSlotSteal(out, preds, b, fallthrough_b, cond_target_b, jump_pat,
                                   slot_pat_notes, slot_defs, profile))) {
    return FallthroughSequenceResult::kProceedAsTargetSteal;
  }

  if (!jump_sub.flags.unchanging && !jump_reads_slot_def && !ft_stole_from_end_jump &&
      !shared_return_latch_ft && !blocks_earlier_ft_end_jump_steal &&
      !own_ft_dead_on_target_steal) {
    return FallthroughSequenceResult::kHandledOrSkipped;
  }

  blk.instructions.back() = jump_pat_notes.ToGccPrintRtlString();

  if (ft_stole_from_end_jump &&
      (IsSimpleUncondJumpExpr(ft_bare_jump_pat_notes.pattern) || ft_blk.instructions.size() == 2 ||
       !jump_reads_slot_def || jump_sub.flags.unchanging)) {
    // Mirrors `reorg.c:3310-3460` + `flow.c:2504-2554`: `slot_pat_notes` is
    // restored into `ft_blk`'s trailing jump delay slot AFTER
    // `ft_blk.instructions[0 .. size-2]`. Transfer any hard-reg `REG_DEAD`
    // note stranded on those preceding instructions when `slot_pat_notes` reads
    // the same register.
    RtlPatternAndNotes rewrapped_slot = slot_pat_notes;
    if (ft_blk.instructions.size() >= 2) {
      TransferStrandedRegDeadInBlockRange(
          &ft_blk, /*first_passed=*/0, ft_blk.instructions.size() - 1,
          sched_model::MachineModel::FromProfile(profile), &rewrapped_slot);
    }
    RtlFlags rewrap_slot_flags;
    if (ShouldMarkRewrappedUncondJumpInStruct(out, preds, fallthrough_b,
                                              ft_bare_jump_pat_notes.pattern, profile)) {
      rewrap_slot_flags.in_struct = true;
    }
    ft_blk.instructions.back() =
        RtlExpr::MakeSequence(
            {
                RtlExpr::MakeInsnWrapper(RtlOp::kJumpInsn, RtlFlags{}, ft_bare_jump_pat_notes),
                RtlExpr::MakeInsnWrapper(RtlOp::kInsn, rewrap_slot_flags, rewrapped_slot),
            })
            .ToGccPrintRtlString();
    union_prov_from_b(fallthrough_b);
  } else if (own_fallthrough && !shared_return_latch_ft) {
    // Mirrors `reorg.c:3310-3460` + `flow.c:2504-2554`: when `slot_pat_notes`
    // is restored to `ft_blk[0]` AFTER `jump_pat_notes`, transfer any hard-reg
    // `REG_DEAD` note stranded on `jump_pat_notes` whose register is read by
    // `slot_pat_notes`.
    std::vector<RtlPatternAndNotes> pair = {jump_pat_notes, slot_pat_notes};
    TransferStrandedRegDeadToMovedInsn(&pair, /*first_passed=*/0, /*moved_pos=*/1,
                                       sched_model::MachineModel::FromProfile(profile));
    blk.instructions.back() = pair[0].ToGccPrintRtlString();
    const size_t ft_ins_pos = FirstNonNoteInsertPos(ft_blk);
    const std::string slot_str = pair[1].ToGccPrintRtlString();
    ft_blk.instructions.insert(ft_blk.instructions.begin() + static_cast<ptrdiff_t>(ft_ins_pos),
                               slot_str);
    union_prov_from_b(fallthrough_b);
    if (stolen_sites != nullptr) {
      stolen_sites->push_back(EagerStolenSlotSite{
          .block_idx = fallthrough_b,
          .slot_idx = ft_ins_pos,
          .opposite_block_idx = cond_target_b,
          .is_cond_jump = is_cond_jump,
          .thread_if_true = false,
          .is_annulled = jump_sub.flags.unchanging,
          .valid = true,
          .slot_text = slot_str,
      });
    }
  } else {
    const size_t ins_b = shared_return_latch_ft ? *shared_ret_insert_b : fallthrough_b;
    if (shared_return_latch_ft && ins_b < out.rpo_blocks.size() &&
        !out.rpo_blocks[ins_b].has_label && preds[ins_b].size() == 1) {
      const size_t ft_ins_pos = FirstNonNoteInsertPos(out.rpo_blocks[ins_b]);
      const std::string slot_str = slot_pat_notes.ToGccPrintRtlString();
      out.rpo_blocks[ins_b].instructions.insert(
          out.rpo_blocks[ins_b].instructions.begin() + static_cast<ptrdiff_t>(ft_ins_pos),
          slot_str);
      union_prov_from_b(ins_b);
      if (stolen_sites != nullptr) {
        stolen_sites->push_back(EagerStolenSlotSite{
            .block_idx = ins_b,
            .slot_idx = ft_ins_pos,
            .opposite_block_idx = cond_target_b,
            .is_cond_jump = is_cond_jump,
            .thread_if_true = false,
            .is_annulled = jump_sub.flags.unchanging,
            .valid = true,
            .slot_text = slot_str,
        });
      }
    } else {
      RtlBasicBlock new_ft;
      new_ft.has_label = false;
      new_ft.instructions.push_back(slot_pat_notes.ToGccPrintRtlString());
      new_ft.successors = {ins_b + 1};
      absl::btree_set<size_t> new_ft_prov;
      if (provenance != nullptr) {
        if (b < provenance->size()) {
          new_ft_prov.insert((*provenance)[b].begin(), (*provenance)[b].end());
        }
        if (ins_b < provenance->size()) {
          new_ft_prov.insert((*provenance)[ins_b].begin(), (*provenance)[ins_b].end());
        }
      }
      insert_block_at(ins_b, std::move(new_ft), provenance != nullptr ? &new_ft_prov : nullptr);
      for (size_t& succ : out.rpo_blocks[ins_b - 1].successors) {
        if (succ == ins_b + 1) {
          succ = ins_b;
          break;
        }
      }
    }
  }
  return FallthroughSequenceResult::kHandledOrSkipped;
}

bool ComputeLoopVtopNeededForTargetSteal(const RtlControlFlowGraph& out,
                                         const std::vector<std::vector<size_t>>& preds, size_t b,
                                         size_t target_b, bool is_cond_jump,
                                         bool pred_falls_through_to_target,
                                         const std::vector<size_t>& same_slot_jumpers,
                                         const RtlExpr& slot_pat,
                                         const CompilationProfile& profile) {
  if (out.rpo_blocks[target_b].successors.empty()) {
    return false;
  }
  bool target_is_loop_hdr = (is_cond_jump && target_b <= b);
  if (!target_is_loop_hdr) {
    for (size_t p_blk : preds[target_b]) {
      if (p_blk >= target_b) {
        target_is_loop_hdr = true;
        break;
      }
    }
  }
  if (!target_is_loop_hdr) {
    for (size_t succ : out.rpo_blocks[target_b].successors) {
      if (succ <= target_b) {
        target_is_loop_hdr = true;
        break;
      }
    }
  }
  if (!target_is_loop_hdr && pred_falls_through_to_target && target_b > 0) {
    for (size_t succ : out.rpo_blocks[target_b - 1].successors) {
      if (succ < target_b) {
        target_is_loop_hdr = true;
        break;
      }
    }
  }
  if (!target_is_loop_hdr) {
    return false;
  }
  bool any_jumper_needs_loop_pred = false;
  for (size_t j_blk : same_slot_jumpers) {
    if (out.rpo_blocks[j_blk].instructions.empty()) {
      continue;
    }
    auto j_last = ParsePatternAndNotes(out.rpo_blocks[j_blk].instructions.back());
    if (!j_last.ok() || j_last->pattern.op != RtlOp::kSequence ||
        j_last->pattern.children.empty()) {
      continue;
    }
    auto j_jump = RtlPatternAndNotes::FromSequenceSubInsn(j_last->pattern.children[0]);
    if (!j_jump.ok() || !IsCondJumpExpr(j_jump->pattern)) {
      continue;
    }
    // `reorg.c:1335-1429` (`mostly_true_jump`): `NOTE_INSN_LOOP_VTOP` is only
    // needed when `j_jump` would otherwise predict not-taken (`<= 0`).
    if (MostlyTrueJumpScore(out, j_blk, j_jump->pattern, target_b) > 0) {
      continue;
    }
    if (FallthroughHasCompetingEagerDelayCandidate(out, preds, j_blk, target_b, slot_pat,
                                                   profile)) {
      any_jumper_needs_loop_pred = true;
      break;
    }
  }
  if (!any_jumper_needs_loop_pred) {
    return false;
  }
  for (size_t p_blk : preds[target_b]) {
    if (p_blk < target_b &&
        std::find(same_slot_jumpers.begin(), same_slot_jumpers.end(), p_blk) ==
            same_slot_jumpers.end() &&
        !out.rpo_blocks[p_blk].instructions.empty()) {
      auto p_last = ParsePatternAndNotes(out.rpo_blocks[p_blk].instructions.back());
      if (p_last.ok() && p_last->pattern.op == RtlOp::kSequence &&
          p_last->pattern.children.size() == 2 &&
          p_last->pattern.children[0].op == RtlOp::kJumpInsn &&
          !p_last->pattern.children[0].children.empty() &&
          IsCondJumpExpr(p_last->pattern.children[0].children[0]) &&
          !p_last->pattern.children[1].flags.in_struct) {
        return false;
      }
    }
  }
  return true;
}

// Mirrors `reorg.c:2283-2306` (`update_reg_dead_notes`): when deleting a
// `reorg`-synthesized compensation delay slot (`deleted_slot_pn`) that came
// from a `(return)` `SEQUENCE` and carried `(REG_DEAD (const_int 0))`, restore
// the stolen `(REG_DEAD (reg/i:M ret_reg))` onto any bare `(use (reg/i:M
// ret_reg))` in `blk` whenever `HardRegReferencedInBody` matches and no later
// non-note, non-return instruction in `blk` references `ret_reg`.
void MaybeRestoreStolenReturnUseDeadNoteInBlock(RtlBasicBlock* blk,
                                                const RtlPatternAndNotes& deleted_slot_pn,
                                                const CompilationProfile& profile, bool gp64,
                                                bool fp64) {
  if (blk == nullptr || !ParseCompilationProfileFlags(profile).RunsOptimizerPasses() ||
      CountConstZeroRegDeadNotes(deleted_slot_pn.reg_notes) == 0) {
    return;
  }
  bool changed = false;
  for (size_t i = 0; i < blk->instructions.size(); ++i) {
    auto pn = ParsePatternAndNotes(blk->instructions[i]);
    if (!pn.ok() || pn->pattern.op != RtlOp::kUse || pn->pattern.children.size() != 1 ||
        !pn->pattern.children[0].IsHardReg() || pn->pattern.children[0].IsArgPointerReg() ||
        !pn->pattern.children[0].flags.integrated || !pn->reg_notes.empty()) {
      continue;
    }
    const RtlExpr& ret_reg = pn->pattern.children[0];
    if (!HardRegReferencedInBody(ret_reg, deleted_slot_pn.pattern, gp64, fp64)) {
      continue;
    }
    const HardRegMask ret_mask = HardRegBitMask(ret_reg.RegNo(), ret_reg.mode, gp64, fp64);
    bool later_uses_ret = false;
    for (size_t j = i + 1; j < blk->instructions.size(); ++j) {
      auto jpn = ParsePatternAndNotes(blk->instructions[j]);
      if (!jpn.ok() || jpn->pattern.op == RtlOp::kNote || IsReturnJumpPattern(jpn->pattern)) {
        continue;
      }
      jpn->pattern.Visit([&](const RtlExpr& n) {
        if (!later_uses_ret && n.IsHardReg() && !n.IsArgPointerReg() &&
            (HardRegBitMask(n.RegNo(), n.mode, gp64, fp64) & ret_mask) != 0) {
          later_uses_ret = true;
        }
      });
    }
    if (later_uses_ret) {
      continue;
    }
    pn->reg_notes.push_back(RtlRegNote{
        .kind = RtlMachineMode::kRegDead,
        .list_op = RtlOp::kExprList,
        .datum = ret_reg,
    });
    blk->instructions[i] = FormatGccPrintRtlPatternAndNotes(
        pn->pattern, pn->reg_notes, pn->bracketed_notes, /*call_fusage=*/{});
    if (blk->rtl_insns.size() == blk->instructions.size()) {
      blk->rtl_insns[i].canonical_pattern = blk->instructions[i];
    } else {
      changed = true;
    }
  }
  if (changed) {
    blk->SyncRtlInsnsFromInstructions();
  }
}

void TryRecoverMissingFallthroughCompensation(
    RtlControlFlowGraph* out_ptr, std::vector<bool>* entered_with_filled_end_jump_ptr,
    std::vector<EagerStolenSlotSite>* stolen_sites, BlockProvenance* provenance,
    size_t* rev_idx_ptr, size_t* b_ptr, size_t* target_b_ptr,
    std::vector<size_t>* same_slot_jumpers_ptr, std::vector<std::vector<size_t>>* preds_ptr,
    bool* pred_falls_through_to_target_ptr, bool* need_loop_beg_ptr, const RtlExpr& orig_slot_pat,
    const CompilationProfile& profile) {
  if (!orig_slot_pat.IsSet()) {
    return;
  }
  const RtlExpr& dst_e = orig_slot_pat.SetDest();
  const std::optional<int> dst_r_opt = ExtractOppositeArithDestHardReg(dst_e);
  if (!dst_r_opt.has_value()) {
    return;
  }
  RtlControlFlowGraph& out = *out_ptr;
  std::vector<bool>& entered_with_filled_end_jump = *entered_with_filled_end_jump_ptr;
  size_t& rev_idx = *rev_idx_ptr;
  size_t& b = *b_ptr;
  size_t& target_b = *target_b_ptr;
  std::vector<size_t>& same_slot_jumpers = *same_slot_jumpers_ptr;
  std::vector<std::vector<size_t>>& preds = *preds_ptr;
  bool& pred_falls_through_to_target = *pred_falls_through_to_target_ptr;
  bool& need_loop_beg = *need_loop_beg_ptr;

  const RtlExpr& src_e = orig_slot_pat.SetSrc();
  const int dst_r = *dst_r_opt;
  if ((src_e.op != RtlOp::kPlus && src_e.op != RtlOp::kMinus) || src_e.children.size() != 2 ||
      !EqualIgnoringRegFlags(src_e.children[0], dst_e) ||
      ExprReferencesRegInSrcOrMem(src_e.children[1], dst_r)) {
    return;
  }
  RtlExpr comp_src = src_e;
  if (src_e.children[1].op == RtlOp::kConstInt) {
    comp_src.children[1].int_val = -src_e.children[1].int_val;
  } else {
    comp_src.op = (src_e.op == RtlOp::kPlus) ? RtlOp::kMinus : RtlOp::kPlus;
  }
  const RtlExpr comp_pat = RtlExpr::MakeSet(dst_e, std::move(comp_src));
  bool gp64 = false;
  bool fp64 = false;
  DetectMipsRegisterWidthFlags(out, &profile, &gp64, &fp64);
  const HardRegMask dst_mask = HardRegBitMask(dst_r, dst_e.mode, gp64, fp64);
  for (size_t j_idx = 0; j_idx < same_slot_jumpers.size(); ++j_idx) {
    const size_t p_blk = same_slot_jumpers[j_idx];
    const size_t ft_b = p_blk + 1;
    if (ft_b >= out.rpo_blocks.size() || out.rpo_blocks[ft_b].has_label ||
        preds[ft_b].size() != 1 || preds[ft_b][0] != p_blk ||
        out.rpo_blocks[p_blk].instructions.empty()) {
      continue;
    }
    auto p_last = ParsePatternAndNotes(out.rpo_blocks[p_blk].instructions.back());
    if (!p_last.ok() || p_last->pattern.op != RtlOp::kSequence ||
        p_last->pattern.children.size() != 2 || p_last->pattern.children[0].flags.unchanging) {
      continue;
    }
    auto p_jump = RtlPatternAndNotes::FromSequenceSubInsn(p_last->pattern.children[0]);
    if (!p_jump.ok() || !IsCondJumpExpr(p_jump->pattern)) {
      continue;
    }
    auto& ft_blk = out.rpo_blocks[ft_b];
    ptrdiff_t comp_idx = -1;
    std::optional<std::string> comp_seq_unwrapped_jump;
    std::optional<RtlPatternAndNotes> deleted_comp_slot_pn;
    bool comp_seq_is_return = false;
    bool earlier_use_of_dst = false;
    bool saw_ret_use_of_dst = false;
    for (size_t k = 0; k < ft_blk.instructions.size(); ++k) {
      auto kp = ParsePatternAndNotes(ft_blk.instructions[k]);
      if (!kp.ok() || IsLoopHeaderNote(kp->pattern) || kp->pattern.op == RtlOp::kClobber) {
        continue;
      }
      if (kp->pattern.op == RtlOp::kUse) {
        if (kp->pattern.children.size() == 1 && kp->pattern.children[0].IsHardReg() &&
            !kp->pattern.children[0].IsArgPointerReg() &&
            kp->pattern.children[0].flags.integrated) {
          const HardRegMask use_mask = HardRegBitMask(kp->pattern.children[0].RegNo(),
                                                      kp->pattern.children[0].mode, gp64, fp64);
          if ((use_mask & dst_mask) != 0) {
            saw_ret_use_of_dst = true;
          }
          continue;
        }
        if (dst_r != 31 && ExprReferencesRegInSrcOrMem(kp->pattern, dst_r)) {
          earlier_use_of_dst = true;
          break;
        }
        continue;
      }
      if (IsRealActiveInsn(kp->pattern)) {
        if (EqualIgnoringRegFlags(kp->pattern, comp_pat)) {
          comp_idx = static_cast<ptrdiff_t>(k);
          deleted_comp_slot_pn = *kp;
        } else if (kp->pattern.op == RtlOp::kSequence && kp->pattern.children.size() == 2 &&
                   kp->pattern.children[0].op == RtlOp::kJumpInsn &&
                   !kp->pattern.children[0].flags.unchanging &&
                   kp->pattern.children[1].op == RtlOp::kInsn &&
                   !kp->pattern.children[1].flags.in_struct) {
          // `reorg.c:1090, 2901-2955, 3528-3586, 4326-4334`: pass 1
          // `fill_slots_from_thread` emits opposite-arithmetic compensation at
          // the start of `ft_blk`, and pass 2 `fill_simple_delay_slots` can
          // pack that compensation into `ft_blk`'s unconditional jump or
          // `return_internal` delay slot.
          auto seq_jump = RtlPatternAndNotes::FromSequenceSubInsn(kp->pattern.children[0]);
          auto seq_slot = RtlPatternAndNotes::FromSequenceSubInsn(kp->pattern.children[1]);
          if (seq_jump.ok() && seq_slot.ok() &&
              (IsSimpleUncondJumpExpr(seq_jump->pattern) || IsReturnExpr(seq_jump->pattern)) &&
              EqualIgnoringRegFlags(seq_slot->pattern, comp_pat)) {
            comp_idx = static_cast<ptrdiff_t>(k);
            comp_seq_unwrapped_jump = seq_jump->ToGccPrintRtlString();
            comp_seq_is_return = IsReturnExpr(seq_jump->pattern);
            if (comp_seq_is_return) {
              deleted_comp_slot_pn = *seq_slot;
            }
          }
        }
        break;
      }
    }
    if (earlier_use_of_dst || (saw_ret_use_of_dst && !comp_seq_is_return) || comp_idx < 0) {
      continue;
    }
    bool live_after = saw_ret_use_of_dst && comp_seq_is_return;
    bool killed_in_ft = false;
    auto is_call_clobbered_reg = [](int r) -> bool {
      return r == 1 || (r >= 2 && r <= 15) || r == 24 || r == 25 || r == 31 || (r >= 32 && r <= 51);
    };
    for (size_t k = static_cast<size_t>(comp_idx) + 1; k < ft_blk.instructions.size(); ++k) {
      auto qp = ParsePatternAndNotes(ft_blk.instructions[k]);
      if (!qp.ok() || IsLoopHeaderNote(qp->pattern) || qp->pattern.op == RtlOp::kClobber) {
        continue;
      }
      if (qp->pattern.op == RtlOp::kUse) {
        if (dst_r != 31 && ExprReferencesRegInSrcOrMem(qp->pattern, dst_r)) {
          live_after = true;
          break;
        }
        continue;
      }
      if (qp->pattern.op == RtlOp::kSequence && qp->pattern.children.size() == 2) {
        const RtlExpr& s0 = qp->pattern.children[0];
        const RtlExpr& s1 = qp->pattern.children[1];
        auto sub0 = RtlPatternAndNotes::FromSequenceSubInsn(s0);
        auto sub1 = RtlPatternAndNotes::FromSequenceSubInsn(s1);
        if (sub0.ok() && ExprReferencesRegInSrcOrMem(sub0->pattern, dst_r)) {
          live_after = true;
          break;
        }
        if (sub1.ok() && ExprReferencesRegInSrcOrMem(sub1->pattern, dst_r)) {
          live_after = true;
          break;
        }
        std::vector<int> sub1_defs;
        if (sub1.ok()) {
          CollectDefinedRegs(sub1->pattern, &sub1_defs);
        }
        const bool killed_by_delay =
            std::find(sub1_defs.begin(), sub1_defs.end(), dst_r) != sub1_defs.end();
        if (s0.op == RtlOp::kCallInsn) {
          if (!killed_by_delay && ((dst_r >= 4 && dst_r <= 7) || (dst_r >= 44 && dst_r <= 47))) {
            live_after = true;
            break;
          }
          if (killed_by_delay || is_call_clobbered_reg(dst_r)) {
            killed_in_ft = true;
            break;
          }
        } else if (!s0.flags.unchanging && killed_by_delay) {
          killed_in_ft = true;
          break;
        }
        continue;
      }
      if (ExprReferencesRegInSrcOrMem(qp->pattern, dst_r)) {
        live_after = true;
        break;
      }
      std::vector<int> qdefs;
      CollectDefinedRegs(qp->pattern, &qdefs);
      if (std::find(qdefs.begin(), qdefs.end(), dst_r) != qdefs.end()) {
        killed_in_ft = true;
        break;
      }
      bool has_call = false;
      qp->pattern.Visit([&](const RtlExpr& e) {
        if (e.op == RtlOp::kCall) {
          has_call = true;
        }
      });
      if (has_call) {
        if ((dst_r >= 4 && dst_r <= 7) || (dst_r >= 44 && dst_r <= 47)) {
          live_after = true;
          break;
        }
        if (is_call_clobbered_reg(dst_r)) {
          killed_in_ft = true;
          break;
        }
      }
    }
    if (!live_after && !killed_in_ft) {
      if (target_b <= p_blk) {
        live_after = true;
      } else if (ft_blk.successors.empty()) {
        if (dst_r == 2 || dst_r == 3 || dst_r == 32 || dst_r == 33) {
          live_after = true;
        }
      } else {
        for (size_t succ_b : ft_blk.successors) {
          if (IsAnyRegLiveAtBlockEntry(out, absl::MakeConstSpan(&dst_r, 1), succ_b)) {
            live_after = true;
            break;
          }
        }
      }
    }
    if (!live_after) {
      continue;
    }
    need_loop_beg = true;
    if (comp_seq_unwrapped_jump.has_value()) {
      ft_blk.instructions[static_cast<size_t>(comp_idx)] = *comp_seq_unwrapped_jump;
      if (deleted_comp_slot_pn.has_value()) {
        MaybeRestoreStolenReturnUseDeadNoteInBlock(&ft_blk, *deleted_comp_slot_pn, profile, gp64,
                                                   fp64);
      }
      continue;
    }
    ft_blk.instructions.erase(ft_blk.instructions.begin() + comp_idx);
    if (deleted_comp_slot_pn.has_value()) {
      MaybeRestoreStolenReturnUseDeadNoteInBlock(&ft_blk, *deleted_comp_slot_pn, profile, gp64,
                                                 fp64);
    }
    if (ft_blk.instructions.empty() && !ft_blk.has_label && ft_blk.successors.size() == 1 &&
        ft_blk.successors[0] == ft_b + 1) {
      for (size_t& succ : out.rpo_blocks[p_blk].successors) {
        if (succ == ft_b) {
          succ = ft_b + 1;
          break;
        }
      }
      EraseBlockAt(&out, ft_b, stolen_sites, provenance);
      entered_with_filled_end_jump.erase(entered_with_filled_end_jump.begin() +
                                         static_cast<ptrdiff_t>(ft_b));
      if (ft_b <= b && rev_idx > 0) {
        --rev_idx;
      }
      if (b > ft_b) {
        --b;
      }
      if (target_b > ft_b) {
        --target_b;
      }
      for (size_t& sj : same_slot_jumpers) {
        if (sj > ft_b) {
          --sj;
        }
      }
      preds = BuildPredecessors(out);
      pred_falls_through_to_target =
          target_b > 0 && (target_b - 1 != b) && BlockFallsThroughToNext(out, preds, target_b - 1);
    }
  }
}

bool PrefixInsnsAreRedundantInAllJumpers(const RtlControlFlowGraph& out,
                                         const RtlBasicBlock& pred_blk, size_t move_start,
                                         size_t pred_b,
                                         absl::Span<const size_t> same_slot_jumpers) {
  if (move_start == 0 || same_slot_jumpers.empty()) {
    return false;
  }
  std::vector<RtlExpr> prefix_insns;
  std::vector<int> prefix_defs;
  for (size_t i = 0; i < move_start; ++i) {
    auto p = ParsePatternAndNotes(pred_blk.instructions[i]);
    if (!p.ok() || p->pattern.op == RtlOp::kClobber) {
      return false;
    }
    if (!IsRealActiveInsn(p->pattern)) {
      continue;
    }
    if (!p->pattern.IsSet() || !p->pattern.SetDest().IsReg() || ExprHasMemOrVolatile(p->pattern)) {
      return false;
    }
    std::vector<int> defs;
    CollectDefinedRegs(p->pattern, &defs);
    if (defs.empty()) {
      return false;
    }
    for (int r : defs) {
      if (ExprReferencesRegInSrcOrMem(p->pattern, r)) {
        return false;
      }
    }
    for (int r : prefix_defs) {
      if (SubtreeReferencesHardReg(p->pattern, r)) {
        return false;
      }
    }
    prefix_defs.insert(prefix_defs.end(), defs.begin(), defs.end());
    prefix_insns.push_back(std::move(p->pattern));
  }
  if (prefix_insns.empty()) {
    return false;
  }

  for (size_t p_blk : same_slot_jumpers) {
    if (p_blk >= out.rpo_blocks.size() || p_blk + 1 == pred_b) {
      return false;
    }
    const auto& j_blk = out.rpo_blocks[p_blk];
    if (j_blk.instructions.size() < 2) {
      return false;
    }
    auto j_last = ParsePatternAndNotes(j_blk.instructions.back());
    if (!j_last.ok()) {
      return false;
    }
    std::vector<int> jump_defs;
    CollectDefinedRegs(j_last->pattern, &jump_defs);

    if (j_blk.successors.size() == 2 && p_blk + 1 < out.rpo_blocks.size()) {
      for (const std::string& fs : out.rpo_blocks[p_blk + 1].instructions) {
        auto fp = ParsePatternAndNotes(fs);
        if (!fp.ok() || !IsRealActiveInsn(fp->pattern)) {
          continue;
        }
        if (!IsAnyJumpOrReturnTopExpr(fp->pattern) && fp->pattern.op != RtlOp::kSequence) {
          std::vector<int> ft_defs;
          CollectDefinedRegs(fp->pattern, &ft_defs);
          for (int r : ft_defs) {
            if (std::find(prefix_defs.begin(), prefix_defs.end(), r) != prefix_defs.end()) {
              return false;
            }
          }
        }
        break;
      }
    }

    for (const RtlExpr& pref_pat : prefix_insns) {
      for (int r : jump_defs) {
        if (SubtreeReferencesHardReg(pref_pat, r)) {
          return false;
        }
      }
      bool matched = false;
      for (size_t idx = j_blk.instructions.size() - 1; idx > 0; --idx) {
        auto ip = ParsePatternAndNotes(j_blk.instructions[idx - 1]);
        if (!ip.ok()) {
          return false;
        }
        if (ip->pattern.op == RtlOp::kNote || ip->pattern.op == RtlOp::kUse) {
          continue;
        }
        if (ip->pattern.op == RtlOp::kSequence || IsAnyJumpOrReturnTopExpr(ip->pattern)) {
          break;
        }
        bool has_call = false;
        ip->pattern.Visit([&](const RtlExpr& e) {
          if (e.op == RtlOp::kCall) {
            has_call = true;
          }
        });
        if (has_call) {
          break;
        }
        if (EqualIgnoringRegFlags(ip->pattern, pref_pat)) {
          matched = true;
          break;
        }
        std::vector<int> idefs;
        CollectDefinedRegs(ip->pattern, &idefs);
        bool clobbers = false;
        for (int r : idefs) {
          if (SubtreeReferencesHardReg(pref_pat, r)) {
            clobbers = true;
            break;
          }
        }
        if (clobbers) {
          break;
        }
      }
      if (!matched) {
        return false;
      }
    }
  }
  return true;
}

// Mirrors `reorg.c:1700-1765, 3335, 3500-3520, 3674-3741, 3884-3899`:
// When an unfilled conditional branch `b` falls through to a single-insn
// unlabeled block `ft_b = b + 1` containing a non-`/s`, non-annulled
// `(sequence [(jump_insn j T) (insn S)])` whose `S` would have been stolen
// into `b`'s delay slot by `steal_delay_list_from_fallthrough` had `ft_b` held
// `[S; j T]` inline before `reorg`, `ft_b` must instead have been an unfilled
// `j L_tramp` targeting a trampoline `L_tramp: [j T, S]` whose label became
// unreachable and was deleted after `fill_eager_delay_slots` filled `ft_b`
// from `L_tramp` (after skipping `b`). Restores `L_tramp` deduplicated by
// `(T, S)` so both `fill_eager_delay_slots` and `jump2` replay faithfully.
void RestoreSharedJumpTrampolinesAfterUnfilledCondBranches(
    RtlControlFlowGraph* out_ptr, const absl::btree_set<int>& orig_unfilled_cond_branch_ids,
    std::vector<EagerStolenSlotSite>* stolen_sites, BlockProvenance* provenance,
    const CompilationProfile& profile) {
  RtlControlFlowGraph& out = *out_ptr;
  const MipsDelaySlotOptions branch_opts =
      MakeMipsDelaySlotOptions(profile, MipsDelaySlotKind::kBranch);
  while (true) {
    const auto preds = BuildPredecessors(out);
    struct TrampGroup {
      size_t tgt_b = 0;
      std::string seq_insn;
      std::string bare_jump_insn;
      std::vector<size_t> ft_blocks;
    };
    absl::btree_map<std::pair<size_t, std::string>, TrampGroup> groups;
    for (size_t b = 0; b + 1 < out.rpo_blocks.size(); ++b) {
      const RtlBasicBlock& blk = out.rpo_blocks[b];
      const size_t ft_b = b + 1;
      const RtlBasicBlock& ft_blk = out.rpo_blocks[ft_b];
      if (!orig_unfilled_cond_branch_ids.contains(static_cast<int>(blk.id)) ||
          blk.instructions.empty() || blk.successors.size() != 2 || blk.successors[1] != ft_b ||
          blk.successors[0] == ft_b || blk.successors[0] >= out.rpo_blocks.size()) {
        continue;
      }
      const size_t cond_tgt = blk.successors[0];
      auto b_last = ParsePatternAndNotes(blk.instructions.back());
      if (!b_last.ok() || b_last->pattern.op == RtlOp::kSequence ||
          !IsCondJumpExpr(b_last->pattern)) {
        continue;
      }
      if (ft_blk.has_label || preds[ft_b].size() != 1 || preds[ft_b][0] != b ||
          ft_blk.instructions.size() != 1 || ft_blk.successors.size() != 1 ||
          ft_blk.successors[0] >= out.rpo_blocks.size() || ft_blk.successors[0] == ft_b + 1) {
        continue;
      }
      const size_t tgt_b = ft_blk.successors[0];
      auto ft_parsed = ParsePatternAndNotes(ft_blk.instructions[0]);
      if (!ft_parsed.ok() || ft_parsed->pattern.op != RtlOp::kSequence ||
          ft_parsed->pattern.children.size() != 2) {
        continue;
      }
      const RtlExpr& jump_sub = ft_parsed->pattern.children[0];
      const RtlExpr& slot_sub = ft_parsed->pattern.children[1];
      if (jump_sub.op != RtlOp::kJumpInsn || jump_sub.flags.unchanging ||
          slot_sub.flags.in_struct) {
        continue;
      }
      auto jump_pn = RtlPatternAndNotes::FromSequenceSubInsn(jump_sub);
      auto slot_pn = RtlPatternAndNotes::FromSequenceSubInsn(slot_sub);
      if (!jump_pn.ok() || !slot_pn.ok() || !IsSimpleUncondJumpExpr(jump_pn->pattern)) {
        continue;
      }
      const RtlExpr& slot_pat = slot_pn->pattern;
      if (!IsEligibleForMipsDelaySlot(slot_pat, branch_opts) || PatternMayTrapForReorg(slot_pat) ||
          (slot_pat.IsSet() && slot_pat.SetDest().IsMem())) {
        continue;
      }
      std::vector<int> slot_defs;
      CollectDefinedRegs(slot_pat, &slot_defs);
      if (IsAnyRegLiveAtBlockEntry(out, slot_defs, cond_tgt) ||
          IsAnyDefinedHardRegLiveAtBlockEntry(out, slot_pat, cond_tgt)) {
        continue;
      }
      const std::string slot_key = slot_pn->ToGccPrintRtlString();
      auto& grp = groups[{tgt_b, slot_key}];
      if (grp.ft_blocks.empty()) {
        grp.tgt_b = tgt_b;
        grp.seq_insn = ft_blk.instructions[0];
        grp.bare_jump_insn = jump_pn->ToGccPrintRtlString();
      }
      grp.ft_blocks.push_back(ft_b);
    }

    bool inserted_any = false;
    for (const auto& [key, grp] : groups) {
      absl::btree_set<size_t> ft_set(grp.ft_blocks.begin(), grp.ft_blocks.end());
      std::optional<size_t> ins_pos;
      for (size_t k = grp.ft_blocks.back() + 1; k + 1 < out.rpo_blocks.size(); ++k) {
        if (!BlockFallsThroughToNext(out, preds, k) && !ft_set.contains(k)) {
          ins_pos = k + 1;
          break;
        }
      }
      if (!ins_pos.has_value()) {
        for (size_t k = 0; k < grp.ft_blocks.front(); ++k) {
          if (!BlockFallsThroughToNext(out, preds, k) && !ft_set.contains(k)) {
            ins_pos = k + 1;
            break;
          }
        }
      }
      if (!ins_pos.has_value()) {
        continue;
      }
      const size_t shifted_tgt = (grp.tgt_b >= *ins_pos) ? (grp.tgt_b + 1) : grp.tgt_b;
      RtlBasicBlock tramp_blk;
      tramp_blk.id = static_cast<uint32_t>(*ins_pos);
      tramp_blk.has_label = true;
      tramp_blk.has_trailing_barrier = true;
      tramp_blk.instructions.push_back(grp.seq_insn);
      tramp_blk.successors = {shifted_tgt};
      InsertBlockAt(&out, *ins_pos, std::move(tramp_blk), stolen_sites, provenance);
      for (size_t ft_b : grp.ft_blocks) {
        const size_t shifted_ft = (ft_b >= *ins_pos) ? (ft_b + 1) : ft_b;
        out.rpo_blocks[shifted_ft].instructions = {grp.bare_jump_insn};
        out.rpo_blocks[shifted_ft].successors = {*ins_pos};
        out.rpo_blocks[shifted_ft].has_trailing_barrier = true;
      }
      inserted_any = true;
      break;
    }
    if (!inserted_any) {
      break;
    }
  }
}

void ApplyPostEagerDelaySlotNormalizations(RtlControlFlowGraph* out_ptr,
                                           std::vector<EagerStolenSlotSite>* stolen_sites,
                                           BlockProvenance* provenance,
                                           const CompilationProfile& profile) {
  RtlControlFlowGraph& out = *out_ptr;
  for (auto& blk : out.rpo_blocks) {
    TryFoldAdjacentDiSubregCopyPairInBlock(&blk.instructions);
  }

  const auto final_preds = BuildPredecessors(out);
  // Restore redundant pure register `SET`s deleted from an unfilled intermediate
  // conditional-branch block by `reorg.c:3701-3704` (`redundant_insn` during
  // `steal_delay_list_from_target`).
  for (size_t b = 0; b + 2 < out.rpo_blocks.size(); ++b) {
    const auto& blk_b = out.rpo_blocks[b];
    if (blk_b.successors.size() != 2 || blk_b.instructions.size() < 2) {
      continue;
    }
    const size_t mid_b = (blk_b.successors[0] == b + 1) ? blk_b.successors[1] : blk_b.successors[0];
    if (mid_b == b + 1 || mid_b >= out.rpo_blocks.size() || final_preds[mid_b].size() != 1 ||
        final_preds[mid_b][0] != b) {
      continue;
    }
    auto b_jmp = ParsePatternAndNotes(blk_b.instructions.back());
    auto b_prev = ParsePatternAndNotes(blk_b.instructions[blk_b.instructions.size() - 2]);
    if (!b_jmp.ok() || !b_prev.ok() || b_jmp->pattern.op == RtlOp::kSequence ||
        !IsCondJumpExpr(b_jmp->pattern) || !b_prev->pattern.IsSet() ||
        !b_prev->pattern.SetDest().IsReg() || ExprHasMemOrVolatile(b_prev->pattern)) {
      continue;
    }
    const int dst_r = b_prev->pattern.SetDest().RegNo();
    if (dst_r <= 0 || dst_r >= 32) {
      continue;
    }
    auto& mid_blk = out.rpo_blocks[mid_b];
    if (mid_blk.successors.size() != 2 || mid_b + 1 >= out.rpo_blocks.size()) {
      continue;
    }
    const size_t nxt_b =
        (mid_blk.successors[0] == mid_b + 1) ? mid_blk.successors[1] : mid_blk.successors[0];
    if (nxt_b == mid_b + 1 || nxt_b >= out.rpo_blocks.size() || final_preds[nxt_b].size() != 1 ||
        final_preds[nxt_b][0] != mid_b) {
      continue;
    }
    int mid_active = 0;
    RtlExpr mid_sole_pat;
    for (const std::string& ms : mid_blk.instructions) {
      auto mp = ParsePatternAndNotes(ms);
      if (mp.ok() && IsRealActiveInsn(mp->pattern)) {
        ++mid_active;
        mid_sole_pat = mp->pattern;
      }
    }
    if (mid_active != 1 || mid_sole_pat.op == RtlOp::kSequence || !IsCondJumpExpr(mid_sole_pat) ||
        !mid_sole_pat.ContainsReg(dst_r)) {
      continue;
    }
    if (IsAnyRegLiveAtBlockEntry(out, absl::MakeConstSpan(&dst_r, 1), b + 1) ||
        IsAnyRegLiveAtBlockEntry(out, absl::MakeConstSpan(&dst_r, 1), mid_b + 1)) {
      continue;
    }
    RtlExpr nxt_first_pat;
    bool has_nxt_first = false;
    for (const std::string& ns : out.rpo_blocks[nxt_b].instructions) {
      auto np = ParsePatternAndNotes(ns);
      if (np.ok() && IsRealActiveInsn(np->pattern)) {
        nxt_first_pat = np->pattern;
        has_nxt_first = true;
        break;
      }
    }
    if (!has_nxt_first || !(nxt_first_pat == b_prev->pattern)) {
      continue;
    }
    RtlPatternAndNotes dup_set;
    dup_set.pattern = b_prev->pattern;
    size_t ins_pos = 0;
    while (ins_pos < mid_blk.instructions.size()) {
      auto mp = ParsePatternAndNotes(mid_blk.instructions[ins_pos]);
      if (mp.ok() && IsLoopHeaderNote(mp->pattern)) {
        ++ins_pos;
      } else {
        break;
      }
    }
    mid_blk.instructions.insert(mid_blk.instructions.begin() + static_cast<ptrdiff_t>(ins_pos),
                                dup_set.ToGccPrintRtlString());
    if (profile.optimize_level > 0 && !dup_set.pattern.SetSrc().ContainsReg(dst_r) &&
        b_jmp->pattern.ContainsReg(dst_r)) {
      const bool has_dead =
          std::any_of(b_jmp->reg_notes.begin(), b_jmp->reg_notes.end(), [&](const RtlRegNote& n) {
            return n.kind == RtlMachineMode::kRegDead && n.datum.IsReg() &&
                   !n.datum.IsArgPointerReg() && n.datum.RegNo() == dst_r;
          });
      if (!has_dead) {
        RtlExpr read_expr = b_prev->pattern.SetDest();
        read_expr.flags = RtlFlags{};
        b_jmp->pattern.Visit([&](const RtlExpr& e) {
          if (e.IsReg() && !e.IsArgPointerReg() && e.RegNo() == dst_r) {
            read_expr = e;
          }
        });
        b_jmp->reg_notes.insert(b_jmp->reg_notes.begin(), RtlRegNote{
                                                              .kind = RtlMachineMode::kRegDead,
                                                              .list_op = RtlOp::kExprList,
                                                              .datum = std::move(read_expr),
                                                          });
        out.rpo_blocks[b].instructions.back() = b_jmp->ToGccPrintRtlString();
      }
    }
  }

  for (size_t ret_b = 1; ret_b < out.rpo_blocks.size(); ++ret_b) {
    auto& ret_blk = out.rpo_blocks[ret_b];
    if (!ret_blk.has_label || !ret_blk.successors.empty() || ret_blk.instructions.size() != 1 ||
        (final_preds[ret_b].size() < 2 && ret_b + 1 == out.rpo_blocks.size())) {
      continue;
    }
    auto ret_p = ParsePatternAndNotes(ret_blk.instructions[0]);
    if (!ret_p.ok() || !IsReturnExpr(ret_p->pattern)) {
      continue;
    }
    // `reorg.c:3607-3616`: `fill_slots_from_thread` calls `get_label_before` on
    // `next_active_insn` (`return`), splitting a preceding `(use (reg/i ...))`
    // into its own bridge block (including 1-insn `(use (reg/i ...))` blocks).
    auto& prev_blk = out.rpo_blocks[ret_b - 1];
    if (!BlockFallsThroughToNext(out, final_preds, ret_b - 1) || prev_blk.instructions.empty()) {
      continue;
    }
    auto prev_last = ParsePatternAndNotes(prev_blk.instructions.back());
    if (!prev_last.ok() || prev_last->pattern.op != RtlOp::kUse ||
        prev_last->pattern.children.empty() || !prev_last->pattern.children[0].IsReg() ||
        !prev_last->pattern.children[0].flags.integrated) {
      continue;
    }
    ret_blk.instructions.insert(ret_blk.instructions.begin(), prev_blk.instructions.back());
    prev_blk.instructions.pop_back();
    if (provenance != nullptr && ret_b < provenance->size()) {
      (*provenance)[ret_b].insert((*provenance)[ret_b - 1].begin(), (*provenance)[ret_b - 1].end());
    }
  }

  for (size_t b = 0; b + 1 < out.rpo_blocks.size();) {
    const auto& blk = out.rpo_blocks[b];
    if (blk.instructions.empty() && blk.addr_vec_targets.empty() && blk.successors.size() == 1 &&
        blk.successors[0] == b + 1) {
      if (blk.has_label) {
        out.rpo_blocks[b + 1].has_label = true;
      }
      for (auto& other : out.rpo_blocks) {
        for (size_t& succ : other.successors) {
          if (succ == b) {
            succ = b + 1;
          }
        }
        for (size_t& target : other.addr_vec_targets) {
          if (target == b) {
            target = b + 1;
          }
        }
      }
      EraseBlockAt(&out, b, stolen_sites, provenance, b + 1);
      continue;
    }
    ++b;
  }
}

bool IsOptimizeSkipForm2ToUseOrClobberTarget(const RtlControlFlowGraph& out,
                                             const std::vector<std::vector<size_t>>& preds,
                                             size_t b, size_t target_b) {
  if (b + 1 >= out.rpo_blocks.size() || target_b >= out.rpo_blocks.size() ||
      preds[target_b].size() <= 1) {
    return false;
  }
  const auto& ft_blk = out.rpo_blocks[b + 1];
  const auto& tgt_blk = out.rpo_blocks[target_b];
  bool tgt_starts_with_use_or_clobber_before_active = false;
  bool saw_leading_use_or_clobber = false;
  for (const std::string& t_insn : tgt_blk.instructions) {
    auto tp = ParsePatternAndNotes(t_insn);
    if (!tp.ok() || IsLoopHeaderNote(tp->pattern)) {
      continue;
    }
    if (tp->pattern.op == RtlOp::kUse || tp->pattern.op == RtlOp::kClobber) {
      saw_leading_use_or_clobber = true;
      continue;
    }
    if (IsRealActiveInsn(tp->pattern)) {
      tgt_starts_with_use_or_clobber_before_active = saw_leading_use_or_clobber;
    }
    break;
  }
  if (!tgt_starts_with_use_or_clobber_before_active || ft_blk.has_label ||
      preds[b + 1].size() != 1 || preds[b + 1][0] != b || ft_blk.instructions.size() != 1) {
    return false;
  }
  auto ft_parsed = ParsePatternAndNotes(ft_blk.instructions[0]);
  return ft_parsed.ok() && ((IsSimpleUncondJumpExpr(ft_parsed->pattern) &&
                             ft_blk.successors.size() == 1 && ft_blk.successors[0] == target_b) ||
                            (IsReturnExpr(ft_parsed->pattern) && ft_blk.successors.empty()));
}

bool ShouldPlaceFallthroughTrampBeforeFinalUse(const RtlControlFlowGraph& out, size_t target_b,
                                               bool merged_onto_use_blk,
                                               bool pred_falls_through_to_target,
                                               bool has_other_jumpers) {
  if (merged_onto_use_blk || !pred_falls_through_to_target ||
      !BlockStartsWithUseOrClobberInsn(out.rpo_blocks[target_b])) {
    return false;
  }
  if ((target_b + 1 != out.rpo_blocks.size()) || has_other_jumpers) {
    return false;
  }
  // Mirrors `reorg.c:3609-3610`: when the final block holds zero real active
  // insns (e.g., a trailing `(use ...)` stub where `next_active_insn` is null
  // and `find_end_label()` redirects cleanly without splitting `target_b`) and
  // an earlier block already terminates with a non-table barrier jump/return,
  // placing the trampoline after that barrier preserves `target_b - 1`'s
  // fallthrough into `target_b`.
  if (BlockHasZeroRealActiveInsns(out.rpo_blocks[target_b])) {
    for (size_t k = 0; k < target_b; ++k) {
      const auto& kb = out.rpo_blocks[k];
      if (kb.instructions.empty()) {
        continue;
      }
      auto k_last = ParsePatternAndNotes(kb.instructions.back());
      if (k_last.ok() && IsUncondJumpOrReturnOrTableJumpTopExpr(k_last->pattern) &&
          !IsTableJumpExpr(k_last->pattern)) {
        return false;
      }
    }
  }
  return true;
}

void CollectSameSlotJumpersToTarget(const RtlControlFlowGraph& out,
                                    const std::vector<std::vector<size_t>>& preds, size_t b,
                                    size_t target_b, bool pred_falls_through_to_target,
                                    const RtlExpr& orig_slot_pat,
                                    const std::vector<bool>& entered_with_filled_end_jump,
                                    std::vector<size_t>* same_slot_jumpers,
                                    bool* has_other_jumpers) {
  same_slot_jumpers->clear();
  *has_other_jumpers = false;
  for (size_t p_blk : preds[target_b]) {
    if (p_blk == target_b - 1 && p_blk != b) {
      const auto& p_succs = out.rpo_blocks[p_blk].successors;
      bool ends_with_jump = false;
      if (!out.rpo_blocks[p_blk].instructions.empty()) {
        auto p_last = ParsePatternAndNotes(out.rpo_blocks[p_blk].instructions.back());
        if (p_last.ok()) {
          ends_with_jump = IsAnyJumpOrReturnTopExpr(p_last->pattern);
        }
      }
      if (!ends_with_jump ||
          (pred_falls_through_to_target && p_succs.size() == 1 && p_succs[0] == target_b)) {
        continue;
      }
    }
    if (p_blk == b) {
      same_slot_jumpers->push_back(b);
      continue;
    }
    const auto& other_blk = out.rpo_blocks[p_blk];
    bool matched_same_slot = false;
    if (!other_blk.instructions.empty() &&
        (other_blk.successors.size() != 2 || other_blk.successors[0] != other_blk.successors[1])) {
      auto other_last = ParsePatternAndNotes(other_blk.instructions.back());
      if (other_last.ok() && other_last->pattern.op == RtlOp::kSequence &&
          other_last->pattern.children.size() == 2 &&
          other_last->pattern.children[0].op == RtlOp::kJumpInsn &&
          other_last->pattern.children[1].op == RtlOp::kInsn) {
        auto other_jump = RtlPatternAndNotes::FromSequenceSubInsn(other_last->pattern.children[0]);
        auto other_slot = RtlPatternAndNotes::FromSequenceSubInsn(other_last->pattern.children[1]);
        if (other_jump.ok() && other_slot.ok() &&
            !IsOptimizeSkipSequenceBlock(
                out, p_blk, other_last->pattern.children[0].flags.unchanging,
                other_last->pattern.children[1], IsCondJumpExpr(other_jump->pattern))) {
          const bool other_is_cond = IsCondJumpExpr(other_jump->pattern);
          const bool other_is_uncond = IsSimpleUncondJumpExpr(other_jump->pattern);
          std::vector<int> other_slot_defs;
          CollectDefinedRegs(other_slot->pattern, &other_slot_defs);
          bool other_jump_reads_slot_def = false;
          for (int r : other_slot_defs) {
            if (ExprReferencesRegInSrcOrMem(other_jump->pattern, r)) {
              other_jump_reads_slot_def = true;
              break;
            }
          }
          size_t other_target =
              other_blk.successors.empty() ? out.rpo_blocks.size() : other_blk.successors[0];
          if (other_is_cond && other_blk.successors.size() == 2) {
            other_target = (other_blk.successors[0] == p_blk + 1) ? other_blk.successors[1]
                                                                  : other_blk.successors[0];
          }
          const bool other_from_target =
              other_last->pattern.children[1].flags.in_struct ||
              (other_is_uncond &&
               IsUncondTargetStealAfterCond(out, p_blk, preds, entered_with_filled_end_jump)) ||
              (other_is_cond && !other_last->pattern.children[0].flags.unchanging &&
               other_blk.successors.size() == 2 && p_blk + 1 < out.rpo_blocks.size() &&
               FindOppositeArithCompensationInFallthroughBlock(out, preds, p_blk, other_target,
                                                               other_slot->pattern) >= 0) ||
              (other_is_cond && !other_last->pattern.children[0].flags.unchanging &&
               other_jump_reads_slot_def && other_blk.successors.size() == 2 &&
               p_blk + 1 < out.rpo_blocks.size() &&
               !IsAnyRegLiveAtBlockEntry(out, other_slot_defs, p_blk + 1) &&
               (IsSlotKilledOnFallthrough(out, other_slot->pattern, p_blk + 1) ||
                (other_target < out.rpo_blocks.size() &&
                 IsAnyRegLiveAtBlockEntry(out, other_slot_defs, other_target))));
          if (other_from_target && (other_is_cond || other_is_uncond) && other_target == target_b &&
              EqualIgnoringRegFlags(other_slot->pattern, orig_slot_pat)) {
            matched_same_slot = true;
          }
        }
      }
    }
    if (matched_same_slot) {
      same_slot_jumpers->push_back(p_blk);
    } else {
      *has_other_jumpers = true;
    }
  }
}

// Mirrors GCC 2.7.2 `stmt.c:2171, 2342` (`expand_start_loop`/`expand_end_loop`)
// and `flow.c:434-457, 1396-1454` (`find_basic_blocks`/`propagate_block`): every
// synthesized `(note NOTE_INSN_LOOP_BEG)` ahead of loop header `actual_hdr_b`
// must be balanced by a matching `(note NOTE_INSN_LOOP_END)` immediately after
// the loop's final back-edge block so subsequent basic blocks do not inherit
// leaked `basic_block_loop_depth >= 2` (which inflates `reg_n_refs` and flips
// `CALLER_SAVE_PROFITABLE` in `regs.h:165` / `global.c:1085`).
void AppendPairedLoopEndIfNeeded(RtlControlFlowGraph* out,
                                 std::vector<bool>* entered_with_filled_end_jump,
                                 std::vector<EagerStolenSlotSite>* stolen_sites,
                                 BlockProvenance* provenance, size_t actual_hdr_b, size_t actual_b,
                                 size_t* rev_idx) {
  size_t loop_tail_b = actual_hdr_b;
  for (size_t k = actual_hdr_b; k < out->rpo_blocks.size(); ++k) {
    const auto& blk = out->rpo_blocks[k];
    if (std::find(blk.successors.begin(), blk.successors.end(), actual_hdr_b) !=
            blk.successors.end() ||
        std::find(blk.addr_vec_targets.begin(), blk.addr_vec_targets.end(), actual_hdr_b) !=
            blk.addr_vec_targets.end()) {
      loop_tail_b = k;
    }
  }
  const size_t after_b = loop_tail_b + 1;
  if (after_b >= out->rpo_blocks.size()) {
    return;
  }
  // Mirrors `flow.c:434-444` (`find_basic_blocks`): scan loop nesting depth
  // forward from block `0` (`depth = 1`) and emit `NOTE_INSN_LOOP_END` unless
  // post-loop depth at/after `after_b` already returns below `2` (handles
  // nested loops visited in reverse block order without leaking depth).
  int depth = 1;
  int min_depth_from_after_b = std::numeric_limits<int>::max();
  for (size_t k = 0; k < out->rpo_blocks.size(); ++k) {
    bool leading_notes = true;
    for (const std::string& s : out->rpo_blocks[k].instructions) {
      auto pn = ParsePatternAndNotes(s);
      if (pn.ok() && pn->pattern.op == RtlOp::kNote) {
        for (const auto& item : pn->pattern.generic_items) {
          if (item.text == "NOTE_INSN_LOOP_BEG") {
            ++depth;
          } else if (item.text == "NOTE_INSN_LOOP_END") {
            --depth;
          }
        }
        continue;
      }
      if (leading_notes && k >= after_b) {
        min_depth_from_after_b = std::min(min_depth_from_after_b, depth);
      }
      leading_notes = false;
    }
    if (k >= after_b) {
      min_depth_from_after_b = std::min(min_depth_from_after_b, depth);
    }
  }
  if (min_depth_from_after_b < 2) {
    return;
  }
  bool tail_uncond = false;
  if (!out->rpo_blocks[loop_tail_b].instructions.empty()) {
    auto pl = ParsePatternAndNotes(out->rpo_blocks[loop_tail_b].instructions.back());
    tail_uncond = pl.ok() && IsUncondJumpOrReturnOrTableJumpTopExpr(pl->pattern);
  }
  bool after_needs_label = out->rpo_blocks[after_b].has_label || tail_uncond;
  for (size_t p = 0; p < out->rpo_blocks.size() && !after_needs_label; ++p) {
    if (p == loop_tail_b) continue;
    const auto& pb = out->rpo_blocks[p];
    if (std::find(pb.successors.begin(), pb.successors.end(), after_b) != pb.successors.end() ||
        std::find(pb.addr_vec_targets.begin(), pb.addr_vec_targets.end(), after_b) !=
            pb.addr_vec_targets.end()) {
      after_needs_label = true;
    }
  }
  const std::string end_note = RtlExpr::MakeNote("NOTE_INSN_LOOP_END").ToGccPrintRtlString();
  if (!after_needs_label) {
    out->rpo_blocks[after_b].instructions.insert(out->rpo_blocks[after_b].instructions.begin(),
                                                 end_note);
    for (EagerStolenSlotSite& site : *stolen_sites) {
      if (site.block_idx == after_b) {
        ++site.slot_idx;
      }
    }
    return;
  }
  bool tail_falls_through = false;
  size_t tail_ft_slot = 0;
  if (!tail_uncond) {
    const auto& tail_blk = out->rpo_blocks[loop_tail_b];
    for (size_t si = 0; si < tail_blk.successors.size(); ++si) {
      if (tail_blk.successors[si] == after_b) {
        tail_falls_through = true;
        tail_ft_slot = si;
        break;
      }
    }
  }
  RtlBasicBlock end_blk;
  end_blk.has_label = false;
  end_blk.instructions = {end_note};
  end_blk.successors = {after_b + 1};
  InsertBlockAt(out, after_b, std::move(end_blk), stolen_sites, provenance);
  entered_with_filled_end_jump->insert(
      entered_with_filled_end_jump->begin() + static_cast<ptrdiff_t>(after_b), false);
  if (tail_falls_through) {
    out->rpo_blocks[loop_tail_b].successors[tail_ft_slot] = after_b;
  }
  if (actual_b >= after_b) {
    ++(*rev_idx);
  }
}

void PrependLoopVtopAndBegIfNeeded(RtlControlFlowGraph* out,
                                   std::vector<bool>* entered_with_filled_end_jump,
                                   std::vector<EagerStolenSlotSite>* stolen_sites,
                                   BlockProvenance* provenance, size_t hdr_b, bool need_loop_vtop,
                                   bool need_loop_beg, size_t b, size_t* rev_idx) {
  if (hdr_b >= out->rpo_blocks.size()) {
    return;
  }
  if (need_loop_vtop) {
    auto& hdr_blk = out->rpo_blocks[hdr_b];
    bool already_vtop = false;
    for (const std::string& s : hdr_blk.instructions) {
      auto hp = ParsePatternAndNotes(s);
      if (hp.ok() && IsLoopHeaderNote(hp->pattern)) {
        already_vtop = true;
        break;
      }
    }
    if (!already_vtop && hdr_b > 0 && !out->rpo_blocks[hdr_b - 1].instructions.empty()) {
      auto prev_p = ParsePatternAndNotes(out->rpo_blocks[hdr_b - 1].instructions.back());
      if (prev_p.ok() && IsLoopHeaderNote(prev_p->pattern)) {
        already_vtop = true;
      }
    }
    if (!already_vtop) {
      hdr_blk.instructions.insert(hdr_blk.instructions.begin(),
                                  RtlExpr::MakeNote("NOTE_INSN_LOOP_VTOP").ToGccPrintRtlString());
    }
  }
  if (!need_loop_beg) {
    return;
  }
  bool already_beg = false;
  bool prev_emits_jump = false;
  if (hdr_b > 0) {
    const auto& prev_blk = out->rpo_blocks[hdr_b - 1];
    if (!prev_blk.instructions.empty()) {
      auto pl = ParsePatternAndNotes(prev_blk.instructions.back());
      prev_emits_jump = pl.ok() && IsAnyJumpOrReturnTopExpr(pl.value().pattern);
    }
    if (!prev_emits_jump && (prev_blk.successors.size() != 1 || prev_blk.successors[0] == hdr_b)) {
      for (auto it = prev_blk.instructions.rbegin(); it != prev_blk.instructions.rend(); ++it) {
        auto pp = ParsePatternAndNotes(*it);
        if (!pp.ok() || pp->pattern.op != RtlOp::kNote) {
          break;
        }
        for (const auto& item : pp->pattern.generic_items) {
          if (item.text == "NOTE_INSN_LOOP_BEG") {
            already_beg = true;
          }
        }
      }
    }
  }
  if (already_beg) {
    return;
  }
  // Mirrors `stmt.c:2171` + `reorg.c:1359-1363` (`mostly_true_jump`): if a
  // balanced leading `(note NOTE_INSN_LOOP_BEG)` already sits at the head of
  // `hdr_b` (after its `CODE_LABEL`), relocate that single note ahead of
  // `hdr_b`'s `CODE_LABEL` instead of duplicating it and inflating
  // `basic_block_loop_depth` (`flow.c:434-444`).
  bool relocated_existing_beg = false;
  {
    auto& hblk = out->rpo_blocks[hdr_b];
    for (size_t i = 0; i < hblk.instructions.size(); ++i) {
      if (auto lk = ParseRtlLoopNoteKind(hblk.instructions[i]); lk.has_value()) {
        if (*lk == RtlLoopNoteKind::kLoopBeg) {
          hblk.instructions.erase(hblk.instructions.begin() + static_cast<ptrdiff_t>(i));
          if (hblk.rtl_insns.size() == hblk.instructions.size() + 1) {
            hblk.rtl_insns.erase(hblk.rtl_insns.begin() + static_cast<ptrdiff_t>(i));
          }
          relocated_existing_beg = true;
          break;
        }
        continue;
      }
      auto pp = ParsePatternAndNotes(hblk.instructions[i]);
      if (!pp.ok() || pp->pattern.op != RtlOp::kNote) {
        break;
      }
    }
  }
  if (hdr_b > 0 && !prev_emits_jump && out->rpo_blocks[hdr_b - 1].successors.size() == 1 &&
      out->rpo_blocks[hdr_b - 1].successors[0] == hdr_b) {
    out->rpo_blocks[hdr_b - 1].instructions.push_back(
        RtlExpr::MakeNote("NOTE_INSN_LOOP_BEG").ToGccPrintRtlString());
    if (!relocated_existing_beg) {
      AppendPairedLoopEndIfNeeded(out, entered_with_filled_end_jump, stolen_sites, provenance,
                                  hdr_b, b, rev_idx);
    }
    return;
  }
  bool prev_fell_through = false;
  size_t prev_ft_slot = 0;
  if (hdr_b > 0) {
    const auto& prev_blk = out->rpo_blocks[hdr_b - 1];
    bool prev_uncond = false;
    if (!prev_blk.instructions.empty()) {
      auto pl = ParsePatternAndNotes(prev_blk.instructions.back());
      prev_uncond = pl.ok() && IsUncondJumpOrReturnOrTableJumpTopExpr(pl->pattern);
    }
    if (!prev_uncond) {
      for (size_t si = 0; si < prev_blk.successors.size(); ++si) {
        if (prev_blk.successors[si] == hdr_b) {
          prev_fell_through = true;
          prev_ft_slot = si;
          break;
        }
      }
    }
  }
  out->rpo_blocks[hdr_b].has_label = true;
  RtlBasicBlock beg_blk;
  beg_blk.has_label = false;
  beg_blk.instructions = {RtlExpr::MakeNote("NOTE_INSN_LOOP_BEG").ToGccPrintRtlString()};
  beg_blk.successors = {hdr_b + 1};
  InsertBlockAt(out, hdr_b, std::move(beg_blk), stolen_sites, provenance);
  entered_with_filled_end_jump->insert(
      entered_with_filled_end_jump->begin() + static_cast<ptrdiff_t>(hdr_b), false);
  if (prev_fell_through) {
    out->rpo_blocks[hdr_b - 1].successors[prev_ft_slot] = hdr_b;
  }
  size_t actual_b = b;
  if (b >= hdr_b) {
    ++(*rev_idx);
    ++actual_b;
  }
  if (!relocated_existing_beg) {
    AppendPairedLoopEndIfNeeded(out, entered_with_filled_end_jump, stolen_sites, provenance,
                                hdr_b + 1, actual_b, rev_idx);
  }
}

size_t FirstNonNoteInsertPos(const RtlBasicBlock& blk) {
  size_t ins_pos = 0;
  while (ins_pos < blk.instructions.size()) {
    auto parsed = ParsePatternAndNotes(blk.instructions[ins_pos]);
    if (!parsed.ok() || parsed->pattern.op != RtlOp::kNote) {
      break;
    }
    ++ins_pos;
  }
  return ins_pos;
}

bool IsInsnSkippedByFillSlotsFromThread(const sched_model::Insn& insn,
                                        const absl::btree_set<int>* opposite_live_regs,
                                        const EagerStolenSlotSite& site,
                                        const CompilationProfile& profile,
                                        const ParsedCompilerFlags& flags,
                                        const sched_model::MachineModel& mm) {
  if (insn.kind != sched_model::Insn::Kind::kInsn) {
    return false;
  }
  const RtlExpr& pat = insn.pn.pattern;
  // `reorg.c:3330-3331` (`fill_slots_from_thread`): `USE` and `CLOBBER` insns
  // are skipped transparently without stopping the scan or recording resources.
  if (pat.op == RtlOp::kUse || pat.op == RtlOp::kClobber) {
    return true;
  }
  if (pat.op == RtlOp::kSequence || pat.op == RtlOp::kBarrier) {
    return false;
  }
  // `reorg.c:3386, 3405-3407` + `config/mips/mips.md:79-82, 125-138`:
  // instructions failing `(dslot == no && length == 1)` are always skipped.
  const MipsDelaySlotKind slot_kind =
      site.is_cond_jump ? MipsDelaySlotKind::kBranch : MipsDelaySlotKind::kJump;
  if (!IsEligibleForMipsDelaySlot(pat, MakeMipsDelaySlotOptions(profile, slot_kind))) {
    return true;
  }
  // `reorg.c:3375-3388, 3389-3411` + `config/mips/mips.md:125-128`:
  // MIPS has `ANNUL_IFTRUE == (nil)` (so fallthrough steals can never annul) and
  // `ANNUL_IFFALSE` requires `branch_likely == yes` (`-mips2`+). For conditional
  // branches (`condition != const_true_rtx`) when annulling is unavailable, any
  // insn that may trap, modifies memory (`opposite_needed.memory`), or sets a
  // register live at the opposite branch target is skipped.
  const bool can_annul = site.thread_if_true && (flags.mips_isa >= 2);
  if (site.is_cond_jump && !can_annul && !site.is_annulled) {
    if (PatternMayTrapForReorg(pat) || (pat.IsSet() && pat.SetDest().IsMem())) {
      return true;
    }
    if (opposite_live_regs != nullptr && pat.IsSet() && pat.children.size() == 2) {
      const RtlExpr* dst = &pat.SetDest();
      while ((dst->op == RtlOp::kSubreg || dst->op == RtlOp::kStrictLowPart ||
              dst->op == RtlOp::kZeroExtract || dst->op == RtlOp::kSignExtract) &&
             !dst->children.empty()) {
        dst = &dst->children[0];
      }
      if (dst->IsReg() && dst->RegNo() >= 0 && dst->RegNo() < 72) {
        const int nr = mm.HardRegNRegs(dst->RegNo(), dst->mode);
        for (int k = 0; k < nr; ++k) {
          if (opposite_live_regs->contains(dst->RegNo() + k)) {
            return true;
          }
        }
      }
    }
  }
  return false;
}

// Verifies that permuting `base` by `cand_in_base` preserves every
// `Phase::kSched2` dependence edge (`sched.c:1658-2273` `LOG_LINKS`).
bool PreservesSched2DepOrder(absl::Span<const sched_model::Insn> base,
                             absl::Span<const int> cand_in_base,
                             const sched_model::RegFacts& facts_s2,
                             const sched_model::MachineModel& mm) {
  const int n = static_cast<int>(base.size());
  if (static_cast<int>(cand_in_base.size()) != n) {
    return false;
  }
  std::vector<int> pos_of_base(static_cast<size_t>(n), -1);
  for (int pos = 0; pos < n; ++pos) {
    const int base_idx = cand_in_base[static_cast<size_t>(pos)];
    if (base_idx < 0 || base_idx >= n) {
      return false;
    }
    pos_of_base[static_cast<size_t>(base_idx)] = pos;
  }
  const sched_model::DepGraph dep =
      sched_model::Analyze(base, facts_s2, mm, sched_model::Phase::kSched2);
  for (int v = 0; v < n; ++v) {
    for (const sched_model::Link& link : dep.log_links[static_cast<size_t>(v)]) {
      if (link.target >= 0 && link.target < n &&
          pos_of_base[static_cast<size_t>(link.target)] >= pos_of_base[static_cast<size_t>(v)]) {
        return false;
      }
    }
  }
  return true;
}

// Factored Stage 1 preimage selector for `reorg.c:3258-3460`
// (`fill_slots_from_thread`): enumerates legal later positions `cand_s >= slot_s`
// within each owned target/fallthrough block gated on:
//   (1) exact `reorg.c:3316-3460` forward-scan skip legality,
//   (2) post-reload / `kSched2` DAG order safety,
// ranks them by local `kSched2` achievability and minimal displacement (with
// zero Stage 2 cross-jump lookahead and zero Stage 6 `kSched1` lookahead),
// exposes multi-candidate sites as per-block `ChoicePoint`s for
// `PipelineSolver`, and applies the assigned alternative (`0` on fast path).
// Mirrors `reorg.c:3310-3460` + `flow.c:2504-2554`: when an eagerly stolen
// delay-slot instruction originally placed at block entry is repositioned past
// earlier instructions `[first_passed, moved_pos)`, any hard register read by
// `moved_pos` whose `REG_DEAD` note was stranded on an intervening instruction
// (which was only the last reader because `reorg` had hoisted `moved_pos` out
// into the predecessor branch's delay slot) transfers its `REG_DEAD` note to
// `moved_pos` (or degrades to surviving partial words / suppresses if
// `moved_pos` overwrites part or all of the register per `flow.c:2506-2553`,
// `sched.c:2872-2906`).
void TransferStrandedRegDeadToMovedInsn(std::vector<RtlPatternAndNotes>* seq, int first_passed,
                                        int moved_pos, const sched_model::MachineModel& mm,
                                        absl::btree_set<int>* mutated_out) {
  if (seq == nullptr || first_passed < 0 || moved_pos <= first_passed ||
      moved_pos >= static_cast<int>(seq->size())) {
    return;
  }
  const bool gp64 = mm.Target64Bit();
  const bool fp64 = mm.TargetFloat64();
  auto collect_rw = [&](const RtlPatternAndNotes& pn, MipsHardRegSet* defs, MipsHardRegSet* uses) {
    CollectHardRegDefsAndUses(pn.pattern, gp64, fp64, defs, uses);
    if (ContainsCallInExpr(pn.pattern)) {
      ApplyCallClobbersAndUses(pn, gp64, fp64, defs, uses, /*include_call_arg_uses=*/true);
    }
  };
  MipsHardRegSet moved_defs, active_reads;
  collect_rw((*seq)[static_cast<size_t>(moved_pos)], &moved_defs, &active_reads);
  active_reads.Clear(0);
  if (active_reads.lo == 0 && active_reads.hi == 0) return;

  RtlPatternAndNotes& moved_pn = (*seq)[static_cast<size_t>(moved_pos)];
  auto overlaps_moved_dead = [&](int r0, int r_span) {
    return std::any_of(moved_pn.reg_notes.begin(), moved_pn.reg_notes.end(),
                       [&](const RtlRegNote& mn) {
                         if (mn.kind != RtlMachineMode::kRegDead || !mn.datum.IsHardReg()) {
                           return false;
                         }
                         const int mn_r = mn.datum.RegNo();
                         const int mn_span = std::max(1, mm.HardRegNRegs(mn_r, mn.datum.mode));
                         return mn_r < r0 + r_span && r0 < mn_r + mn_span;
                       });
  };
  for (int k = moved_pos - 1; k >= first_passed && (active_reads.lo != 0 || active_reads.hi != 0);
       --k) {
    RtlPatternAndNotes& kpn = (*seq)[static_cast<size_t>(k)];
    if (kpn.pattern.op == RtlOp::kNote) continue;
    MipsHardRegSet kwrites, kreads;
    collect_rw(kpn, &kwrites, &kreads);
    active_reads.AndNot(kwrites);
    if (active_reads.lo == 0 && active_reads.hi == 0) break;

    std::vector<RtlRegNote> kept_notes;
    kept_notes.reserve(kpn.reg_notes.size());
    bool k_mutated = false;
    for (RtlRegNote& note : kpn.reg_notes) {
      if (note.kind == RtlMachineMode::kRegDead && note.datum.IsHardReg() &&
          !note.datum.IsArgPointerReg()) {
        const int nr = note.datum.RegNo();
        const int span = std::max(1, mm.HardRegNRegs(nr, note.datum.mode));
        bool hits = false;
        int overwritten = 0;
        for (int w = 0; w < span && nr + w < kMipsFirstPseudoRegister; ++w) {
          if (active_reads.Test(nr + w)) hits = true;
          if (moved_defs.Test(nr + w)) ++overwritten;
        }
        if (hits) {
          auto ins_pos = [&]() {
            return std::find_if(
                moved_pn.reg_notes.begin(), moved_pn.reg_notes.end(),
                [](const RtlRegNote& mn) { return mn.kind == RtlMachineMode::kRegUnused; });
          };
          if (overwritten == 0) {
            if (!overlaps_moved_dead(nr, span)) {
              moved_pn.reg_notes.insert(ins_pos(), note);
            }
          } else if (overwritten < span) {
            // Mirrors `flow.c:2542-2553` & `sched.c:2896-2906`: partial overwrite
            // emits per-word `REG_DEAD` only for non-overwritten words.
            for (int w = 0; w < span && nr + w < kMipsFirstPseudoRegister; ++w) {
              const int wr = nr + w;
              if (moved_defs.Test(wr) || overlaps_moved_dead(wr, 1)) continue;
              const RtlMachineMode word_mode =
                  (wr >= 32 && wr < 64) ? (fp64 ? RtlMachineMode::kDf : RtlMachineMode::kSf)
                                        : (gp64 ? RtlMachineMode::kDi : RtlMachineMode::kSi);
              moved_pn.reg_notes.insert(ins_pos(),
                                        RtlRegNote{RtlMachineMode::kRegDead, RtlOp::kExprList,
                                                   RtlExpr::MakeReg(word_mode, wr)});
            }
          }
          for (int w = 0; w < span && nr + w < kMipsFirstPseudoRegister; ++w) {
            active_reads.Clear(nr + w);
          }
          k_mutated = true;
          continue;
        }
      }
      kept_notes.push_back(std::move(note));
    }
    kpn.reg_notes = std::move(kept_notes);
    if (k_mutated && mutated_out != nullptr) {
      mutated_out->insert(k);
      mutated_out->insert(moved_pos);
    }
  }
}

void TransferStrandedRegDeadInBlockRange(RtlBasicBlock* blk, size_t first_passed, size_t moved_pos,
                                         const sched_model::MachineModel& mm,
                                         RtlPatternAndNotes* trailing_moved_pn) {
  if (blk == nullptr || moved_pos <= first_passed) return;
  const size_t parse_end = trailing_moved_pn != nullptr ? moved_pos : moved_pos + 1;
  if (parse_end > blk->instructions.size()) return;
  std::vector<RtlPatternAndNotes> pns;
  pns.reserve(moved_pos - first_passed + 1);
  for (size_t i = first_passed; i < parse_end; ++i) {
    auto parsed = ParsePatternAndNotes(blk->instructions[i]);
    if (!parsed.ok()) return;
    pns.push_back(std::move(*parsed));
  }
  if (trailing_moved_pn != nullptr) pns.push_back(*trailing_moved_pn);
  const int local_moved = static_cast<int>(pns.size()) - 1;
  absl::btree_set<int> mutated;
  TransferStrandedRegDeadToMovedInsn(&pns, 0, local_moved, mm, &mutated);
  const bool synced = (blk->rtl_insns.size() == blk->instructions.size());
  for (int idx : mutated) {
    if (trailing_moved_pn != nullptr && idx == local_moved) {
      *trailing_moved_pn = std::move(pns[static_cast<size_t>(idx)]);
    } else {
      const size_t bi = first_passed + static_cast<size_t>(idx);
      blk->instructions[bi] = pns[static_cast<size_t>(idx)].ToGccPrintRtlString();
      if (synced) blk->rtl_insns[bi].canonical_pattern = blk->instructions[bi];
    }
  }
}

void SelectSchedAchievableEagerStolenPositions(RtlControlFlowGraph* cfg,
                                               absl::Span<const EagerStolenSlotSite> sites,
                                               const CompilationProfile& profile,
                                               const StageAssignments& assignments,
                                               uint64_t choice_id_prefix,
                                               std::vector<ChoicePoint>* out_choices) {
  // Mirrors `reorg.c:3258-3460` (`fill_slots_from_thread`): eager delay-slot
  // stealing skips ineligible/trapping/opposite-live insns at ALL `-O1+`
  // optimization levels (including `-O1` where neither `sched1` nor `sched2`
  // runs), so emit legal repositioning `ChoicePoint`s whenever `opt_level > 0`.
  const ParsedCompilerFlags flags = ParseCompilationProfileFlags(profile);
  if (cfg == nullptr || sites.empty() || flags.opt_level <= 0) {
    return;
  }
  const sched_model::MachineModel mm = sched_model::MachineModel::FromProfile(profile);
  const sched_model::RegFacts facts_s2 =
      sched_model::RegFacts::FromCfg(*cfg, profile, sched_model::Phase::kSched2);
  const sched_model::PostReloadStackBounds stack_bounds =
      sched_model::ComputePostReloadStackBounds(*cfg, mm);

  const auto preds = BuildPredecessors(*cfg);
  absl::btree_map<size_t, size_t> per_block_site_ord;
  bool any_moved = false;
  for (const EagerStolenSlotSite& site : sites) {
    if (!site.valid || site.block_idx >= cfg->rpo_blocks.size()) {
      continue;
    }
    // `reorg.c:3311-3318, 3458`: when `!own_thread`, `fill_slots_from_thread`
    // sets `lose = 1` and exits the loop on the first non-redundant insn that
    // cannot go into the delay slot, so it can never skip past earlier insns in
    // a shared (multi-predecessor or entry) target block.
    if (site.block_idx == 0 || preds[site.block_idx].size() != 1) {
      continue;
    }
    RtlBasicBlock& blk = cfg->rpo_blocks[site.block_idx];
    size_t slot_idx = site.slot_idx;
    if (slot_idx >= blk.instructions.size() || blk.instructions[slot_idx] != site.slot_text) {
      bool found = false;
      for (size_t i = 0; i < blk.instructions.size(); ++i) {
        if (blk.instructions[i] == site.slot_text) {
          slot_idx = i;
          found = true;
          break;
        }
        auto pi = ParsePatternAndNotes(blk.instructions[i]);
        if (pi.ok() && pi->pattern.op != RtlOp::kNote) {
          break;
        }
      }
      if (!found) {
        continue;
      }
    }

    // Mirrors `reorg.c:4326-4334`: `fill_simple_delay_slots` runs BEFORE
    // `fill_eager_delay_slots`, so at this inverse stage `blk` may still end
    // with a simple (non-annulled, `!in_struct`) `(sequence [head, slot])`.
    // Provisionally unpack that trailing simple `SEQUENCE` into `[slot, head]`
    // so local `kSched2` ranking sees exact dependencies into `slot`.
    RtlBasicBlock eval_blk = blk;
    size_t non_seq_orig_end = blk.instructions.size();
    if (!eval_blk.instructions.empty()) {
      auto last_p = ParsePatternAndNotes(eval_blk.instructions.back());
      if (last_p.ok() && last_p->pattern.op == RtlOp::kSequence &&
          last_p->pattern.children.size() == 2 && !last_p->pattern.children[0].flags.unchanging &&
          !last_p->pattern.children[1].flags.in_struct) {
        auto head_p = RtlPatternAndNotes::FromSequenceSubInsn(last_p->pattern.children[0]);
        auto slot_p = RtlPatternAndNotes::FromSequenceSubInsn(last_p->pattern.children[1]);
        if (head_p.ok() && slot_p.ok()) {
          slot_p->reg_notes.erase(std::remove_if(slot_p->reg_notes.begin(), slot_p->reg_notes.end(),
                                                 [](const RtlRegNote& rn) {
                                                   return rn.kind == RtlMachineMode::kRegDead &&
                                                          rn.datum.IsConstInt() &&
                                                          rn.datum.int_val == 0;
                                                 }),
                                  slot_p->reg_notes.end());
          non_seq_orig_end = eval_blk.instructions.size() - 1;
          eval_blk.instructions.pop_back();
          eval_blk.instructions.push_back(slot_p->ToGccPrintRtlString());
          eval_blk.instructions.push_back(head_p->ToGccPrintRtlString());
          eval_blk.rtl_insns.clear();
        }
      }
    }

    const sched_model::ParsedSchedRegion region =
        sched_model::ParseBlockForSchedModel(eval_blk, site.block_idx, sched_model::Phase::kSched2);
    if (!region.valid || region.has_mid_block_loop_barrier || region.sched_block.size() < 2) {
      continue;
    }
    const int n = static_cast<int>(region.sched_block.size());
    int before_seq_n = n;
    for (int i = 0; i < n; ++i) {
      if (region.sched_orig_indices[static_cast<size_t>(i)] >= non_seq_orig_end) {
        before_seq_n = i;
        break;
      }
    }
    int slot_s = -1;
    for (int i = 0; i < n; ++i) {
      if (region.sched_orig_indices[static_cast<size_t>(i)] == slot_idx) {
        slot_s = i;
        break;
      }
    }
    if (slot_s < 0) {
      continue;
    }

    const sched_model::PostReloadBodyBounds bounds =
        sched_model::FindPostReloadBodyBounds(region.sched_block, site.block_idx);
    if (slot_s < bounds.prologue_end || slot_s >= bounds.epilogue_begin ||
        bounds.epilogue_begin - bounds.prologue_end <= 1) {
      continue;
    }

    absl::btree_set<int> live_at_end_s2;
    for (size_t succ : blk.successors) {
      if (const auto it = cfg->sideband.basic_block_live_at_start.find(static_cast<int>(succ));
          it != cfg->sideband.basic_block_live_at_start.end()) {
        live_at_end_s2.insert(it->second.begin(), it->second.end());
      }
    }
    const bool base_s2_ach = !flags.RunsSched2() ||
                             sched_model::IsAchievable(region.sched_block, facts_s2, mm,
                                                       sched_model::Phase::kSched2, live_at_end_s2);
    const absl::btree_set<int> excluded_prologue_body_indices =
        sched_model::FindInterleavedPrologueSaveBodyIndices(region.sched_block, bounds,
                                                            site.block_idx, mm);

    const size_t site_ord = per_block_site_ord[site.block_idx]++;
    const uint64_t cid = choice_id_prefix | (static_cast<uint64_t>(site.block_idx) << 16) |
                         static_cast<uint64_t>(site_ord);
    const size_t assigned_alt = LookupChoiceAssignment(assignments, cid);
    if (out_choices == nullptr && assigned_alt == 0 && base_s2_ach) {
      continue;
    }

    absl::btree_set<int> opposite_live_regs;
    const absl::btree_set<int>* opp_live_ptr = nullptr;
    if (site.opposite_block_idx.has_value() && *site.opposite_block_idx < cfg->rpo_blocks.size()) {
      if (const auto it = cfg->sideband.basic_block_live_at_start.find(
              static_cast<int>(*site.opposite_block_idx));
          it != cfg->sideband.basic_block_live_at_start.end()) {
        opposite_live_regs.insert(it->second.begin(), it->second.end());
        opp_live_ptr = &opposite_live_regs;
      }
    }

    struct EagerSlotCandidate {
      int rank_tier = 3;  // 0: base when base_s2_ach; 1: direct kSched2 + strict safe;
                          // 2: direct kSched2; 3: Gate-1+2 legal (for Stage 2/3/6 backtracking).
      bool strict_safe = true;
      int cand_s = 0;
      size_t blk_pos = 0;
      bool is_base = false;
    };
    std::vector<EagerSlotCandidate> legal_cands;
    legal_cands.push_back(EagerSlotCandidate{
        .rank_tier = base_s2_ach ? 0 : 3,
        .strict_safe = true,
        .cand_s = slot_s,
        .blk_pos = slot_idx,
        .is_base = true,
    });

    constexpr size_t kMaxEagerDelaySlotAlternatives = 16;
    const bool fast_count_only = (assigned_alt == 0 && base_s2_ach);

    const RtlPatternAndNotes& slot_pn = region.sched_block[static_cast<size_t>(slot_s)].pn;
    const int cand_end = std::min(bounds.epilogue_begin, before_seq_n);
    for (int cand_s = slot_s + 1; cand_s < cand_end; ++cand_s) {
      if (fast_count_only && legal_cands.size() >= kMaxEagerDelaySlotAlternatives) {
        break;
      }
      const sched_model::Insn& k_insn = region.sched_block[static_cast<size_t>(cand_s)];
      if (k_insn.kind != sched_model::Insn::Kind::kInsn ||
          PatternsConflictForReorg(k_insn.pn.pattern, slot_pn.pattern)) {
        break;
      }
      // Mirrors `reorg.c:3316-3342, 3459-3460` (`fill_slots_from_thread`).
      bool conflicts_with_earlier_skipped = false;
      for (int prev_s = slot_s + 1; prev_s < cand_s; ++prev_s) {
        const RtlExpr& prev_pat = region.sched_block[static_cast<size_t>(prev_s)].pn.pattern;
        if (prev_pat.op == RtlOp::kUse || prev_pat.op == RtlOp::kClobber) {
          continue;
        }
        if (PatternsConflictForReorg(prev_pat, k_insn.pn.pattern)) {
          conflicts_with_earlier_skipped = true;
          break;
        }
      }
      if (!conflicts_with_earlier_skipped &&
          !IsInsnSkippedByFillSlotsFromThread(k_insn, opp_live_ptr, site, profile, flags, mm)) {
        break;
      }

      std::vector<int> cand_in_base;
      cand_in_base.reserve(static_cast<size_t>(n));
      for (int i = 0; i < n; ++i) {
        if (i != slot_s) {
          cand_in_base.push_back(i);
        }
      }
      cand_in_base.insert(cand_in_base.begin() + cand_s, slot_s);

      if (fast_count_only) {
        bool gate2_ok = flags.RunsSched2() &&
                        PreservesSched2DepOrder(region.sched_block, cand_in_base, facts_s2, mm);
        if (!gate2_ok) {
          gate2_ok = sched_model::PreservesSched2OrderSafety(
              region.sched_block, cand_in_base, bounds.prologue_end, bounds.epilogue_begin,
              live_at_end_s2, facts_s2, mm, /*allow_pure_reader_reg_dead_transfer=*/false,
              stack_bounds, excluded_prologue_body_indices);
        }
        if (gate2_ok) {
          legal_cands.push_back(EagerSlotCandidate{.rank_tier = 1, .is_base = false});
        }
        continue;
      }

      // Gate 2: post-reload / `kSched2` DAG safety.
      const bool strict_post_reload_safe = sched_model::PreservesSched2OrderSafety(
          region.sched_block, cand_in_base, bounds.prologue_end, bounds.epilogue_begin,
          live_at_end_s2, facts_s2, mm, /*allow_pure_reader_reg_dead_transfer=*/false, stack_bounds,
          excluded_prologue_body_indices);
      const bool post_sched2_dep_safe =
          flags.RunsSched2() &&
          PreservesSched2DepOrder(region.sched_block, cand_in_base, facts_s2, mm);
      if (!strict_post_reload_safe && !post_sched2_dep_safe) {
        continue;
      }

      std::vector<sched_model::Insn> cand_sched;
      cand_sched.reserve(static_cast<size_t>(n));
      std::vector<RtlPatternAndNotes> cand_pns;
      cand_pns.reserve(static_cast<size_t>(n));
      for (int pos = 0; pos < n; ++pos) {
        sched_model::Insn insn =
            region.sched_block[static_cast<size_t>(cand_in_base[static_cast<size_t>(pos)])];
        insn.luid = pos;
        cand_pns.push_back(insn.pn);
        cand_sched.push_back(std::move(insn));
      }
      TransferStrandedRegDeadToMovedInsn(&cand_pns, slot_s, cand_s, mm);
      for (int pos = slot_s; pos <= cand_s; ++pos) {
        cand_sched[static_cast<size_t>(pos)].pn = std::move(cand_pns[static_cast<size_t>(pos)]);
      }

      const bool cand_s2_ach =
          !flags.RunsSched2() ||
          sched_model::IsAchievable(cand_sched, facts_s2, mm, sched_model::Phase::kSched2,
                                    live_at_end_s2);
      const int rank_tier = cand_s2_ach ? (strict_post_reload_safe ? 1 : 2) : 3;
      legal_cands.push_back(EagerSlotCandidate{
          .rank_tier = rank_tier,
          .strict_safe = strict_post_reload_safe,
          .cand_s = cand_s,
          .blk_pos = region.sched_orig_indices[static_cast<size_t>(cand_s)],
          .is_base = false,
      });
    }

    if (!fast_count_only) {
      std::stable_sort(legal_cands.begin(), legal_cands.end(),
                       [](const EagerSlotCandidate& a, const EagerSlotCandidate& b) {
                         if (a.rank_tier != b.rank_tier) return a.rank_tier < b.rank_tier;
                         if (a.strict_safe != b.strict_safe) return a.strict_safe > b.strict_safe;
                         return a.cand_s < b.cand_s;
                       });
      if (legal_cands.size() > kMaxEagerDelaySlotAlternatives) {
        legal_cands.resize(kMaxEagerDelaySlotAlternatives);
      }
    }

    if (out_choices != nullptr && legal_cands.size() > 1) {
      ChoicePoint cp;
      cp.stage = PipelineStage::kStage1DbrSchedule;
      cp.choice_id = cid;
      cp.scope.block_indices.insert(site.block_idx);
      cp.num_alternatives = legal_cands.size();
      cp.debug_label = absl::StrCat("s1_eager_b", site.block_idx, "_s", site_ord);
      out_choices->push_back(std::move(cp));
    }

    const size_t chosen_idx = std::min(assigned_alt, legal_cands.size() - 1);
    const EagerSlotCandidate& chosen = legal_cands[chosen_idx];
    if (chosen.is_base) {
      continue;
    }
    const bool has_synced_rtl = (blk.rtl_insns.size() == blk.instructions.size());
    std::string moved_str = std::move(blk.instructions[slot_idx]);
    blk.instructions.erase(blk.instructions.begin() + static_cast<ptrdiff_t>(slot_idx));
    const size_t insert_at = chosen.blk_pos;
    blk.instructions.insert(blk.instructions.begin() + static_cast<ptrdiff_t>(insert_at),
                            std::move(moved_str));
    if (has_synced_rtl) {
      RtlInsn moved_rtl = std::move(blk.rtl_insns[slot_idx]);
      blk.rtl_insns.erase(blk.rtl_insns.begin() + static_cast<ptrdiff_t>(slot_idx));
      blk.rtl_insns.insert(blk.rtl_insns.begin() + static_cast<ptrdiff_t>(insert_at),
                           std::move(moved_rtl));
    }
    if (insert_at > slot_idx) {
      TransferStrandedRegDeadInBlockRange(&blk, slot_idx, insert_at, mm);
    }
    any_moved = true;
  }
  if (any_moved) {
    RecomputePostReloadLiveAtStart(cfg, profile);
  }
}

absl::btree_set<int> CollectOrigUnfilledCondBranchBlockIds(const RtlControlFlowGraph& cfg) {
  absl::btree_set<int> ids;
  for (const RtlBasicBlock& blk : cfg.rpo_blocks) {
    if (blk.successors.size() != 2 || blk.instructions.empty()) {
      continue;
    }
    auto p = ParsePatternAndNotes(blk.instructions.back());
    if (p.ok() && p->pattern.op != RtlOp::kSequence && IsCondJumpExpr(p->pattern)) {
      ids.insert(blk.id);
    }
  }
  return ids;
}

// Mirrors `combine.c:10831-10846` + `reorg.c:3294, 3375-3377, 3691-3730`:
// When `combine` simplifies an instruction at the head of a loop-latch block
// `fall_b` and emits a zero-code `(use (reg:M d)) (REG_DEAD d)` before
// `fall_b`'s first active insn `(set (reg:M d) <rhs>)`, `mark_target_live_regs`
// propagates `d` live around any def-free path from an enclosing branch target
// `target_b` back to `fall_b`, preventing `fill_eager_delay_slots` from pulling
// that length-1 non-trapping `SET` into an unfilled conditional branch at `b`.
// Restore `(use (reg:M d)) (REG_DEAD d)` when all conditions hold.
void RestoreCombineDeadUseForUnfilledEagerBranch(
    RtlControlFlowGraph* cfg, const absl::btree_set<int>& orig_unfilled_cond_branch_ids,
    const CompilationProfile& profile) {
  if (cfg == nullptr || profile.optimize_level <= 0 || cfg->rpo_blocks.size() < 2) {
    return;
  }
  const size_t n_blocks = cfg->rpo_blocks.size();
  const auto preds = BuildPredecessors(*cfg);
  const MipsDelaySlotOptions branch_slot_opts =
      MakeMipsDelaySlotOptions(profile, MipsDelaySlotKind::kBranch);

  bool gp64 = false;
  bool fp64 = false;
  DetectMipsRegisterWidthFlags(*cfg, &profile, &gp64, &fp64);
  auto insn_defines_gpr = [gp64, fp64](const RtlPatternAndNotes& pn, int regno) -> bool {
    MipsHardRegSet defs;
    MipsHardRegSet uses;
    CollectHardRegDefsAndUses(pn.pattern, gp64, fp64, &defs, &uses);
    bool has_call = false;
    pn.pattern.Visit([&](const RtlExpr& expr) {
      if (expr.op == RtlOp::kCall) {
        has_call = true;
      }
    });
    if (has_call) {
      ApplyCallClobbersAndUses(pn, gp64, fp64, &defs, &uses, /*include_call_arg_uses=*/false);
    }
    return defs.Test(regno);
  };
  auto block_kills_gpr = [&](size_t blk_idx, int regno) -> bool {
    for (const std::string& raw : cfg->rpo_blocks[blk_idx].instructions) {
      auto parsed = ParsePatternAndNotes(raw);
      if (!parsed.ok()) {
        return true;
      }
      const RtlExpr& pat = parsed->pattern;
      if (pat.op == RtlOp::kNote || pat.op == RtlOp::kUse || pat.op == RtlOp::kClobber) {
        continue;
      }
      if (insn_defines_gpr(*parsed, regno)) {
        return true;
      }
    }
    return false;
  };

  std::vector<int> inserted_use_regs;
  for (size_t b = 0; b + 1 < n_blocks; ++b) {
    const RtlBasicBlock& blk = cfg->rpo_blocks[b];
    if (!orig_unfilled_cond_branch_ids.contains(blk.id) || blk.successors.size() != 2 ||
        blk.instructions.empty()) {
      continue;
    }
    const size_t fall_b = b + 1;
    const size_t target_b = (blk.successors[0] == fall_b) ? blk.successors[1] : blk.successors[0];
    if (target_b == fall_b || target_b >= n_blocks || preds[fall_b].size() != 1 ||
        preds[fall_b][0] != b) {
      continue;
    }
    auto jmp_pn = ParsePatternAndNotes(blk.instructions.back());
    if (!jmp_pn.ok() || jmp_pn->pattern.op == RtlOp::kSequence ||
        !IsCondJumpExpr(jmp_pn->pattern)) {
      continue;
    }

    RtlBasicBlock& fall_blk = cfg->rpo_blocks[fall_b];
    size_t first_idx = fall_blk.instructions.size();
    RtlPatternAndNotes first_pn;
    bool has_prior_use = false;
    for (size_t i = 0; i < fall_blk.instructions.size(); ++i) {
      auto parsed = ParsePatternAndNotes(fall_blk.instructions[i]);
      if (!parsed.ok()) {
        first_idx = fall_blk.instructions.size();
        break;
      }
      if (parsed->pattern.op == RtlOp::kUse) {
        has_prior_use = true;
        continue;
      }
      if (!IsRealActiveInsn(parsed->pattern)) {
        continue;
      }
      first_idx = i;
      first_pn = std::move(*parsed);
      break;
    }
    if (has_prior_use || first_idx >= fall_blk.instructions.size()) {
      continue;
    }
    const RtlExpr& fpat = first_pn.pattern;
    // `reorg.c:3375-3387`: the branch can only stay unfilled when `fpat` is a
    // delay-eligible, non-trapping `SET` whose destination must have been in
    // `opposite_needed` at `target_b`.
    if (!fpat.IsSet() || !fpat.SetDest().IsReg() || fpat.SetDest().IsArgPointerReg() ||
        fpat.SetDest().mode != RtlMachineMode::kSi || fpat.SetSrc().op != RtlOp::kConstInt ||
        !IsEligibleForMipsDelaySlot(fpat, branch_slot_opts) || PatternMayTrapForReorg(fpat)) {
      continue;
    }
    const int dst_r = fpat.SetDest().RegNo();
    if (dst_r <= 0 || dst_r >= 32 || dst_r == 28 || dst_r == 29 || dst_r == 31 ||
        jmp_pn->pattern.ContainsReg(dst_r)) {
      continue;
    }
    if (IsAnyRegLiveAtBlockEntry(*cfg, absl::MakeConstSpan(&dst_r, 1), target_b)) {
      continue;
    }
    // Check whether `fall_b` is reachable from `target_b` along a path that
    // does not kill `dst_r` before `fall_b`, so `(use (reg:SI dst_r))` at the
    // head of `fall_b` propagates `dst_r` into `opposite_needed` at `target_b`.
    std::vector<bool> visited(n_blocks, false);
    std::vector<size_t> worklist = {target_b};
    visited[target_b] = true;
    bool reaches_fall_without_kill = false;
    while (!worklist.empty()) {
      const size_t cur = worklist.back();
      worklist.pop_back();
      if (cur == fall_b) {
        reaches_fall_without_kill = true;
        break;
      }
      if (block_kills_gpr(cur, dst_r)) {
        continue;
      }
      for (size_t succ : cfg->rpo_blocks[cur].successors) {
        if (succ < n_blocks && !visited[succ]) {
          visited[succ] = true;
          worklist.push_back(succ);
        }
      }
    }
    if (!reaches_fall_without_kill) {
      continue;
    }
    RtlPatternAndNotes use_pn;
    RtlExpr use_reg = fpat.SetDest();
    use_reg.flags = RtlFlags{};
    use_pn.pattern = RtlExpr::MakeUse(use_reg);
    use_pn.reg_notes.push_back(RtlRegNote{
        .kind = RtlMachineMode::kRegDead,
        .list_op = RtlOp::kExprList,
        .datum = std::move(use_reg),
    });
    fall_blk.instructions.insert(fall_blk.instructions.begin() + static_cast<ptrdiff_t>(first_idx),
                                 use_pn.ToGccPrintRtlString());
    inserted_use_regs.push_back(dst_r);
  }
  if (inserted_use_regs.empty()) {
    return;
  }
  // Mirrors `reorg.c:2415-2430, 2613-2654` (`mark_target_live_regs`):
  // `mark_target_live_regs` walks from the block after the preceding `BARRIER`
  // to `target`, accumulating `REG_DEAD` notes into `pending_dead_regs` and
  // clearing them from `current_live_regs` at the next `CODE_LABEL`. Once the
  // restored `(use (reg:SI dst_r))` makes `dst_r` live around the enclosing
  // loop, remove any now-stale `REG_DEAD` note for `dst_r` on instructions
  // where `dst_r` is live-out (up to the preceding definition of `dst_r`).
  RecomputePostReloadLiveAtStart(cfg, profile);
  for (int dst_r : inserted_use_regs) {
    for (size_t k = 0; k < cfg->rpo_blocks.size(); ++k) {
      RtlBasicBlock& blk = cfg->rpo_blocks[k];
      bool live_after = false;
      for (size_t succ : blk.successors) {
        if (succ < cfg->rpo_blocks.size() &&
            IsAnyRegLiveAtBlockEntry(*cfg, absl::MakeConstSpan(&dst_r, 1), succ)) {
          live_after = true;
          break;
        }
      }
      if (!live_after) {
        continue;
      }
      for (size_t rev = blk.instructions.size(); rev > 0; --rev) {
        const size_t i = rev - 1;
        auto parsed = ParsePatternAndNotes(blk.instructions[i]);
        if (!parsed.ok()) {
          break;
        }
        if (parsed->pattern.op == RtlOp::kNote || parsed->pattern.op == RtlOp::kUse ||
            parsed->pattern.op == RtlOp::kClobber) {
          continue;
        }
        bool changed_notes = false;
        std::vector<RtlRegNote> kept_notes;
        kept_notes.reserve(parsed->reg_notes.size());
        for (RtlRegNote& note : parsed->reg_notes) {
          if (note.kind == RtlMachineMode::kRegDead && note.datum.IsReg() &&
              !note.datum.IsArgPointerReg() && note.datum.RegNo() == dst_r) {
            changed_notes = true;
            continue;
          }
          kept_notes.push_back(std::move(note));
        }
        if (changed_notes) {
          parsed->reg_notes = std::move(kept_notes);
          blk.instructions[i] = parsed->ToGccPrintRtlString();
        }
        if (insn_defines_gpr(*parsed, dst_r)) {
          break;
        }
      }
    }
  }
}

// Mirrors `reorg.c:3528-3586` (`fill_slots_from_thread` opposite-arithmetic
// fallthrough compensation): when a non-annulled conditional `SEQUENCE`
// (`prev_blk`) stole `(set D (plus/minus:M D OTHER))` and emitted the opposite
// arithmetic adjustment immediately after `prev_blk`, a subsequent delay-slot
// pass or assembler scheduler may pack that compensation into the trailing
// `return_internal` `SEQUENCE` in `last_blk`. Unpack it ahead of `(use ...)`
// and split the trailing `return_internal` into a labeled exit block so
// `TryRecoverMissingFallthroughCompensation` can invert `reorg.c:3528-3586`.
void UnpackReturnSequenceCompensatingEagerDelaySlot(RtlControlFlowGraph* out_ptr,
                                                    BlockProvenance* provenance) {
  RtlControlFlowGraph& out = *out_ptr;
  if (out.rpo_blocks.size() < 2) {
    return;
  }
  RtlBasicBlock& last_blk = out.rpo_blocks.back();
  const RtlBasicBlock& prev_blk = out.rpo_blocks[out.rpo_blocks.size() - 2];
  const size_t last_id = out.rpo_blocks.size() - 1;
  const bool prev_falls_to_last = std::find(prev_blk.successors.begin(), prev_blk.successors.end(),
                                            last_id) != prev_blk.successors.end();
  if (last_blk.has_label || !last_blk.successors.empty() || last_blk.instructions.empty() ||
      prev_blk.instructions.empty() || !prev_falls_to_last) {
    return;
  }
  std::optional<size_t> seq_idx;
  for (size_t i = 0; i < last_blk.instructions.size(); ++i) {
    auto pp = ParsePatternAndNotes(last_blk.instructions[i]);
    if (!pp.ok()) {
      return;
    }
    if (pp->pattern.op == RtlOp::kSequence) {
      if (seq_idx.has_value()) {
        return;
      }
      seq_idx = i;
    } else if (pp->pattern.op != RtlOp::kUse && pp->pattern.op != RtlOp::kClobber) {
      return;
    }
  }
  if (!seq_idx.has_value()) {
    return;
  }
  auto prev_seq = ParsePatternAndNotes(prev_blk.instructions.back());
  auto ret_seq = ParsePatternAndNotes(last_blk.instructions[*seq_idx]);
  if (!prev_seq.ok() || !ret_seq.ok() || ret_seq->pattern.op != RtlOp::kSequence ||
      ret_seq->pattern.children.size() != 2 || prev_seq->pattern.op != RtlOp::kSequence ||
      prev_seq->pattern.children.size() != 2 || prev_seq->pattern.children[0].flags.unchanging) {
    return;
  }
  auto ret_pn = RtlPatternAndNotes::FromSequenceSubInsn(ret_seq->pattern.children[0]);
  auto slot_pn = RtlPatternAndNotes::FromSequenceSubInsn(ret_seq->pattern.children[1]);
  auto jump_pn = RtlPatternAndNotes::FromSequenceSubInsn(prev_seq->pattern.children[0]);
  auto eager_pn = RtlPatternAndNotes::FromSequenceSubInsn(prev_seq->pattern.children[1]);
  if (!ret_pn.ok() || !slot_pn.ok() || !jump_pn.ok() || !eager_pn.ok()) {
    return;
  }
  const bool is_ret_pat = ret_pn->pattern.op == RtlOp::kParallel &&
                          ret_pn->pattern.children.size() == 2 &&
                          ret_pn->pattern.children[0].op == RtlOp::kReturn &&
                          ret_pn->pattern.children[1].op == RtlOp::kUse;
  const bool is_cond_jump = jump_pn->pattern.IsSet() &&
                            jump_pn->pattern.SetDest().op == RtlOp::kPc &&
                            jump_pn->pattern.SetSrc().op == RtlOp::kIfThenElse;
  if (!is_ret_pat || !is_cond_jump || !eager_pn->pattern.IsSet() || !slot_pn->pattern.IsSet() ||
      !ExtractOppositeArithDestHardReg(eager_pn->pattern.SetDest()).has_value() ||
      !EqualIgnoringRegFlags(eager_pn->pattern.SetDest(), slot_pn->pattern.SetDest())) {
    return;
  }
  const RtlExpr& esrc = eager_pn->pattern.SetSrc();
  const RtlExpr& ssrc = slot_pn->pattern.SetSrc();
  bool is_opposite_arith = false;
  if ((esrc.op == RtlOp::kPlus || esrc.op == RtlOp::kMinus) && esrc.children.size() == 2 &&
      ssrc.children.size() == 2 &&
      EqualIgnoringRegFlags(esrc.children[0], eager_pn->pattern.SetDest()) &&
      EqualIgnoringRegFlags(ssrc.children[0], slot_pn->pattern.SetDest())) {
    if (esrc.children[1].IsConstInt() && ssrc.children[1].IsConstInt()) {
      is_opposite_arith =
          (esrc.op == ssrc.op && esrc.children[1].int_val == -ssrc.children[1].int_val) ||
          (esrc.op != ssrc.op && (ssrc.op == RtlOp::kPlus || ssrc.op == RtlOp::kMinus) &&
           esrc.children[1].int_val == ssrc.children[1].int_val);
    } else if ((ssrc.op == RtlOp::kPlus || ssrc.op == RtlOp::kMinus) && esrc.op != ssrc.op) {
      RtlExpr erhs = esrc.children[1];
      RtlExpr srhs = ssrc.children[1];
      auto strip_flags = [](RtlExpr& n) { n.flags = RtlFlags{}; };
      erhs.Mutate(strip_flags);
      srhs.Mutate(strip_flags);
      is_opposite_arith = (erhs == srhs);
    }
  }
  if (!is_opposite_arith) {
    return;
  }
  last_blk.instructions.erase(last_blk.instructions.begin() + static_cast<ptrdiff_t>(*seq_idx));
  const size_t last_ins_pos = FirstNonNoteInsertPos(last_blk);
  last_blk.instructions.insert(last_blk.instructions.begin() + static_cast<ptrdiff_t>(last_ins_pos),
                               slot_pn->ToGccPrintRtlString());
  const size_t end_block_id = out.rpo_blocks.size();
  last_blk.successors = {end_block_id};
  last_blk.SyncRtlInsnsFromInstructions();
  RtlBasicBlock end_blk;
  end_blk.id = static_cast<uint32_t>(end_block_id);
  end_blk.has_label = true;
  end_blk.AddPatternOnly(ret_pn->ToGccPrintRtlString());
  out.rpo_blocks.push_back(std::move(end_blk));
  if (provenance != nullptr && !provenance->empty()) {
    provenance->push_back(provenance->back());
  }
}

struct EagerTargetStealContext {
  RtlControlFlowGraph* out = nullptr;
  std::vector<bool>* entered_with_filled_end_jump = nullptr;
  std::vector<EagerStolenSlotSite>* stolen_sites = nullptr;
  BlockProvenance* provenance = nullptr;
  size_t* rev_idx = nullptr;
  size_t* b = nullptr;
  size_t* target_b = nullptr;
  std::vector<size_t>* same_slot_jumpers = nullptr;
  std::vector<std::vector<size_t>>* preds = nullptr;
  bool* pred_falls_through_to_target = nullptr;
  bool* has_other_jumpers = nullptr;
  bool is_cond_jump = false;
  bool is_annulled = false;
  bool need_loop_vtop = false;
  bool need_loop_beg = false;
  RtlExpr orig_slot_pat;
  RtlPatternAndNotes* slot_pat_notes = nullptr;

  void InsertBlock(size_t insert_idx, RtlBasicBlock new_blk,
                   const absl::btree_set<size_t>* explicit_sources = nullptr) {
    InsertBlockAt(out, insert_idx, std::move(new_blk), stolen_sites, provenance, explicit_sources);
    entered_with_filled_end_jump->insert(
        entered_with_filled_end_jump->begin() + static_cast<ptrdiff_t>(insert_idx), false);
  }

  void EraseBlock(size_t erase_idx, std::optional<size_t> merge_into_idx = std::nullopt) {
    EraseBlockAt(out, erase_idx, stolen_sites, provenance, merge_into_idx);
    entered_with_filled_end_jump->erase(entered_with_filled_end_jump->begin() +
                                        static_cast<ptrdiff_t>(erase_idx));
  }

  void MaybePrependLoopNotes(size_t hdr_b) {
    PrependLoopVtopAndBegIfNeeded(out, entered_with_filled_end_jump, stolen_sites, provenance,
                                  hdr_b, need_loop_vtop, need_loop_beg, *b, rev_idx);
  }
};

// If `reorg.c:next_active_insn` skipped a `(use ...)`/`(clobber ...)`-only
// block `target_b - 1` and inserted `target_b`'s label solely for
// `same_slot_jumpers`, re-join `target_b` onto `target_b - 1` so Case T1
// inspects `target_b - 2`.
void TryRejoinZeroActiveUseBlockBeforeTarget(EagerTargetStealContext* ctx) {
  RtlControlFlowGraph& out = *ctx->out;
  size_t& target_b = *ctx->target_b;
  size_t& b = *ctx->b;
  size_t& rev_idx = *ctx->rev_idx;
  auto& same_slot_jumpers = *ctx->same_slot_jumpers;
  auto& preds = *ctx->preds;
  if (!*ctx->pred_falls_through_to_target || *ctx->has_other_jumpers || target_b < 2 ||
      (target_b - 2 == b) || !BlockHasZeroRealActiveInsns(out.rpo_blocks[target_b - 1]) ||
      !BlockFallsThroughToNext(out, preds, target_b - 2)) {
    return;
  }
  const auto& prev2_blk = out.rpo_blocks[target_b - 2];
  ptrdiff_t prev2_active = -1;
  for (size_t i = 0; i < prev2_blk.instructions.size(); ++i) {
    auto p = ParsePatternAndNotes(prev2_blk.instructions[i]);
    if (p.ok() && IsRealActiveInsn(p->pattern)) {
      prev2_active = static_cast<ptrdiff_t>(i);
    }
  }
  if (prev2_active < 0) {
    return;
  }
  auto p2 = ParsePatternAndNotes(prev2_blk.instructions[static_cast<size_t>(prev2_active)]);
  if (!p2.ok() || !EqualIgnoringRegFlags(p2->pattern, ctx->orig_slot_pat)) {
    return;
  }
  const size_t old_target_b = target_b;
  const size_t use_blk_b = target_b - 1;
  for (size_t& p_blk : same_slot_jumpers) {
    for (size_t& succ : out.rpo_blocks[p_blk].successors) {
      if (succ == old_target_b) {
        succ = use_blk_b;
      }
    }
    if (p_blk > old_target_b) {
      --p_blk;
    }
  }
  auto& use_blk = out.rpo_blocks[use_blk_b];
  const auto& ret_blk = out.rpo_blocks[old_target_b];
  use_blk.instructions.insert(use_blk.instructions.end(), ret_blk.instructions.begin(),
                              ret_blk.instructions.end());
  use_blk.successors = ret_blk.successors;
  use_blk.addr_vec_targets = ret_blk.addr_vec_targets;
  ctx->EraseBlock(old_target_b, use_blk_b);
  if (old_target_b <= b && rev_idx > 0) {
    --rev_idx;
  }
  if (b > old_target_b) {
    --b;
  }
  target_b = use_blk_b;
  preds = BuildPredecessors(out);
  *ctx->pred_falls_through_to_target = true;
  *ctx->has_other_jumpers = false;
  for (size_t p_blk : preds[target_b]) {
    if (p_blk == target_b - 1 && p_blk != b) {
      continue;
    }
    if (std::find(same_slot_jumpers.begin(), same_slot_jumpers.end(), p_blk) ==
        same_slot_jumpers.end()) {
      *ctx->has_other_jumpers = true;
      break;
    }
  }
}

// Case T1: `!own_target` copy where `pred_b = target_b - 1` falls through to
// `target_b` and its last real active instruction (`IsRealActiveInsn`) matches
// `orig_slot_pat`.
bool TryInvertTargetStealCaseT1(EagerTargetStealContext* ctx) {
  if (!*ctx->pred_falls_through_to_target) {
    return false;
  }
  RtlControlFlowGraph& out = *ctx->out;
  size_t& target_b = *ctx->target_b;
  size_t& b = *ctx->b;
  size_t& rev_idx = *ctx->rev_idx;
  const auto& same_slot_jumpers = *ctx->same_slot_jumpers;
  const size_t pred_b = target_b - 1;
  auto& pred_blk = out.rpo_blocks[pred_b];
  ptrdiff_t last_active_idx = -1;
  size_t active_count = 0;
  for (size_t i = 0; i < pred_blk.instructions.size(); ++i) {
    auto p = ParsePatternAndNotes(pred_blk.instructions[i]);
    if (p.ok() && IsRealActiveInsn(p->pattern)) {
      last_active_idx = static_cast<ptrdiff_t>(i);
      ++active_count;
    }
  }
  if (last_active_idx < 0) {
    return false;
  }
  auto last_active_parsed =
      ParsePatternAndNotes(pred_blk.instructions[static_cast<size_t>(last_active_idx)]);
  if (!last_active_parsed.ok() ||
      !EqualIgnoringRegFlags(last_active_parsed->pattern, ctx->orig_slot_pat)) {
    return false;
  }
  size_t move_start = static_cast<size_t>(last_active_idx);
  bool target_has_loop_note = ctx->need_loop_vtop;
  for (const std::string& ts : out.rpo_blocks[target_b].instructions) {
    auto tp = ParsePatternAndNotes(ts);
    if (!tp.ok() || tp->pattern.op != RtlOp::kNote) {
      break;
    }
    if (IsLoopHeaderNote(tp->pattern)) {
      target_has_loop_note = true;
      break;
    }
  }
  int moved_subreg_di_regno = -1;
  if (last_active_parsed->pattern.IsSet() && last_active_parsed->pattern.SetDest().IsSubreg() &&
      last_active_parsed->pattern.SetDest().children.size() == 1 &&
      last_active_parsed->pattern.SetDest().children[0].IsHardReg() &&
      last_active_parsed->pattern.SetDest().children[0].mode == RtlMachineMode::kDi) {
    moved_subreg_di_regno = last_active_parsed->pattern.SetDest().children[0].RegNo();
  }
  while (move_start > 0) {
    auto prev_note = ParsePatternAndNotes(pred_blk.instructions[move_start - 1]);
    if (prev_note.ok() && IsLoopHeaderNote(prev_note->pattern)) {
      bool is_loop_cont = false;
      for (const auto& item : prev_note->pattern.generic_items) {
        if (item.text == "NOTE_INSN_LOOP_CONT") {
          is_loop_cont = true;
          break;
        }
      }
      if (active_count > 1 && is_loop_cont && target_has_loop_note) {
        break;
      }
      if (!is_loop_cont) {
        target_has_loop_note = true;
      }
      --move_start;
    } else if (moved_subreg_di_regno >= 0 && prev_note.ok() &&
               prev_note->pattern.op == RtlOp::kClobber &&
               prev_note->pattern.children.size() == 1 &&
               prev_note->pattern.children[0].IsHardReg() &&
               prev_note->pattern.children[0].mode == RtlMachineMode::kDi &&
               prev_note->pattern.children[0].RegNo() == moved_subreg_di_regno &&
               std::any_of(
                   prev_note->reg_notes.begin(), prev_note->reg_notes.end(),
                   [](const RtlRegNote& n) { return n.kind == RtlMachineMode::kRegLibcall; })) {
      // Mirrors `reorg.c:3607-3616` (`fill_slots_from_thread`): `get_label_before`
      // on `next_active_insn` leaves the leading `emit_no_conflict_block`
      // `(clobber (reg:DI dh)) (REG_LIBCALL)` stranded at the end of `pred_b`.
      --move_start;
    } else {
      break;
    }
  }

  bool gives_earlier_cond_own_fallthrough = false;
  if (active_count == 1 && move_start == 0 && !pred_blk.has_label && pred_b > 0 &&
      pred_b - 1 != b &&
      std::find(same_slot_jumpers.begin(), same_slot_jumpers.end(), pred_b - 1) ==
          same_slot_jumpers.end() &&
      out.rpo_blocks[pred_b - 1].successors.size() == 2 &&
      !out.rpo_blocks[pred_b - 1].instructions.empty()) {
    auto earlier_last = ParsePatternAndNotes(out.rpo_blocks[pred_b - 1].instructions.back());
    if (earlier_last.ok() && earlier_last->pattern.op == RtlOp::kSequence &&
        earlier_last->pattern.children.size() == 2 &&
        earlier_last->pattern.children[0].op == RtlOp::kJumpInsn &&
        earlier_last->pattern.children[1].flags.in_struct) {
      gives_earlier_cond_own_fallthrough = true;
    }
  }

  if ((active_count == 1 && move_start == 0 && !gives_earlier_cond_own_fallthrough) ||
      PrefixInsnsAreRedundantInAllJumpers(out, pred_blk, move_start, pred_b, same_slot_jumpers)) {
    // `pred_b` itself was the target block before its label shifted to
    // `target_b`. Redirect all `same_slot_jumpers` to `pred_b`.
    for (size_t p_blk : same_slot_jumpers) {
      for (size_t& succ : out.rpo_blocks[p_blk].successors) {
        if (succ == target_b) {
          succ = pred_b;
        }
      }
      if (p_blk + 1 == pred_b && out.rpo_blocks[p_blk].successors.size() == 1 &&
          !out.rpo_blocks[p_blk].instructions.empty()) {
        bool prev_inserts_before_pred = false;
        for (size_t q = 0; q < p_blk; ++q) {
          if (std::find(same_slot_jumpers.begin(), same_slot_jumpers.end(), q) !=
                  same_slot_jumpers.end() ||
              out.rpo_blocks[q].instructions.empty() || out.rpo_blocks[q].successors.size() != 2 ||
              (out.rpo_blocks[q].successors[0] != pred_b &&
               out.rpo_blocks[q].successors[1] != pred_b)) {
            continue;
          }
          auto q_last = ParsePatternAndNotes(out.rpo_blocks[q].instructions.back());
          if (q_last.ok() && q_last->pattern.op == RtlOp::kSequence &&
              q_last->pattern.children.size() == 2 &&
              q_last->pattern.children[0].op == RtlOp::kJumpInsn &&
              q_last->pattern.children[1].flags.in_struct) {
            prev_inserts_before_pred = true;
            break;
          }
        }
        auto p_last = ParsePatternAndNotes(out.rpo_blocks[p_blk].instructions.back());
        if (!prev_inserts_before_pred && p_last.ok() && IsSimpleUncondJumpExpr(p_last->pattern)) {
          out.rpo_blocks[p_blk].instructions.pop_back();
        }
      }
    }
    out.rpo_blocks[pred_b].has_label = true;
    if (!*ctx->has_other_jumpers) {
      auto& tgt_blk = out.rpo_blocks[target_b];
      const size_t leading_notes = FirstNonNoteInsertPos(tgt_blk);
      if (leading_notes > 0) {
        out.rpo_blocks[pred_b].instructions.insert(
            out.rpo_blocks[pred_b].instructions.begin(), tgt_blk.instructions.begin(),
            tgt_blk.instructions.begin() + static_cast<ptrdiff_t>(leading_notes));
      }
      out.rpo_blocks[pred_b].instructions.insert(
          out.rpo_blocks[pred_b].instructions.end(),
          tgt_blk.instructions.begin() + static_cast<ptrdiff_t>(leading_notes),
          tgt_blk.instructions.end());
      out.rpo_blocks[pred_b].successors = tgt_blk.successors;
      out.rpo_blocks[pred_b].addr_vec_targets = tgt_blk.addr_vec_targets;
      ctx->EraseBlock(target_b, pred_b);
      if (target_b <= b && rev_idx > 0) {
        --rev_idx;
      }
    }
    ctx->MaybePrependLoopNotes(pred_b);
    return true;
  }

  if (!*ctx->has_other_jumpers) {
    // Move `move_start .. end` from `pred_b` to the beginning of `target_b`.
    std::vector<std::string> moved_slice(
        pred_blk.instructions.begin() + static_cast<ptrdiff_t>(move_start),
        pred_blk.instructions.end());
    pred_blk.instructions.erase(pred_blk.instructions.begin() + static_cast<ptrdiff_t>(move_start),
                                pred_blk.instructions.end());
    auto& tgt_blk = out.rpo_blocks[target_b];
    const bool moved_starts_with_note =
        !moved_slice.empty() && ParseRtlLoopNoteKind(moved_slice[0]).has_value();
    const size_t t1_ins_pos = moved_starts_with_note ? 0 : FirstNonNoteInsertPos(tgt_blk);
    tgt_blk.instructions.insert(tgt_blk.instructions.begin() + static_cast<ptrdiff_t>(t1_ins_pos),
                                moved_slice.begin(), moved_slice.end());
    if (ctx->provenance != nullptr && target_b < ctx->provenance->size() &&
        pred_b < ctx->provenance->size()) {
      (*ctx->provenance)[target_b].insert((*ctx->provenance)[pred_b].begin(),
                                          (*ctx->provenance)[pred_b].end());
    }
    if (moved_slice.size() == 1) {
      std::optional<size_t> opp_b;
      if (ctx->is_cond_jump && same_slot_jumpers.size() == 1 && b + 1 < out.rpo_blocks.size()) {
        opp_b = b + 1;
      }
      ctx->stolen_sites->push_back(EagerStolenSlotSite{
          .block_idx = target_b,
          .slot_idx = t1_ins_pos,
          .opposite_block_idx = opp_b,
          .is_cond_jump = ctx->is_cond_jump,
          .thread_if_true = true,
          .is_annulled = ctx->is_annulled,
          .valid = true,
          .slot_text = moved_slice[0],
      });
    }
    tgt_blk.has_label = true;
    if (pred_blk.instructions.empty() && pred_blk.addr_vec_targets.empty() &&
        pred_blk.successors.size() == 1 && pred_blk.successors[0] == target_b) {
      for (auto& other : out.rpo_blocks) {
        for (size_t& succ : other.successors) {
          if (succ == pred_b) {
            succ = target_b;
          }
        }
        for (size_t& target : other.addr_vec_targets) {
          if (target == pred_b) {
            target = target_b;
          }
        }
      }
      ctx->EraseBlock(pred_b, target_b);
      if (pred_b <= b && rev_idx > 0) {
        --rev_idx;
      }
      if (b > pred_b) {
        --b;
      }
      --target_b;
    }
    ctx->MaybePrependLoopNotes(target_b);
    return true;
  }

  // `has_other_jumpers` is true: `move_start .. end` was a separate
  // fallthrough block `new_blk` between `pred_b` and `target_b` targeted by
  // `same_slot_jumpers`.
  std::vector<std::string> blk_slice(
      pred_blk.instructions.begin() + static_cast<ptrdiff_t>(move_start),
      pred_blk.instructions.end());
  pred_blk.instructions.erase(pred_blk.instructions.begin() + static_cast<ptrdiff_t>(move_start),
                              pred_blk.instructions.end());

  const size_t old_target_b = target_b;
  RtlBasicBlock new_blk;
  new_blk.has_label = true;
  new_blk.instructions = std::move(blk_slice);
  new_blk.successors = {old_target_b + 1};
  ctx->InsertBlock(old_target_b, std::move(new_blk));
  // `pred_b = old_target_b - 1` had `old_target_b` as its fallthrough
  // successor, which `InsertBlockAt` shifted to `old_target_b + 1`.
  // Restore `pred_b`'s fallthrough successor to `old_target_b` (`new_blk`).
  for (size_t& succ : out.rpo_blocks[pred_b].successors) {
    if (succ == old_target_b + 1) {
      succ = old_target_b;
      break;
    }
  }
  for (size_t p_blk : same_slot_jumpers) {
    const size_t new_p_blk = (p_blk >= old_target_b) ? p_blk + 1 : p_blk;
    for (size_t& succ : out.rpo_blocks[new_p_blk].successors) {
      if (succ == old_target_b + 1) {
        succ = old_target_b;
        break;
      }
    }
  }
  if (b >= old_target_b) {
    ++rev_idx;
  }
  ctx->MaybePrependLoopNotes(old_target_b);
  return true;
}

// Case T2: `!pred_falls_through_to_target` and `!has_other_jumpers` (all
// predecessors of `target_b` are in `same_slot_jumpers`), OR the only other
// predecessor of `target_b` is unlabeled `b + 1` (`preds[b + 1] == {b}`),
// which relied on `b`'s non-annulled steal of `slot_defs` via
// `reorg.c:redundant_insn` to read `slot_defs` at `target_b`.
bool TryInvertTargetStealCaseT2(EagerTargetStealContext* ctx) {
  if (*ctx->pred_falls_through_to_target) {
    return false;
  }
  RtlControlFlowGraph& out = *ctx->out;
  const size_t b = *ctx->b;
  const size_t target_b = *ctx->target_b;
  const auto& same_slot_jumpers = *ctx->same_slot_jumpers;
  const auto& preds = *ctx->preds;

  bool dominated_ft_jumper_shares_target = false;
  std::vector<int> t2_slot_defs;
  CollectDefinedRegs(ctx->slot_pat_notes->pattern, &t2_slot_defs);
  if (*ctx->has_other_jumpers && b + 1 < out.rpo_blocks.size() &&
      !out.rpo_blocks[b + 1].has_label && preds[b + 1].size() == 1 && preds[b + 1][0] == b &&
      !t2_slot_defs.empty() && IsAnyRegLiveAtBlockEntry(out, t2_slot_defs, target_b)) {
    bool only_ft_other_jumper = true;
    for (size_t p_blk : preds[target_b]) {
      if (p_blk != b + 1 && std::find(same_slot_jumpers.begin(), same_slot_jumpers.end(), p_blk) ==
                                same_slot_jumpers.end()) {
        only_ft_other_jumper = false;
        break;
      }
    }
    bool slot_kills_own_defs = true;
    for (int dr : t2_slot_defs) {
      if (ExprReferencesRegInSrcOrMem(ctx->slot_pat_notes->pattern, dr)) {
        slot_kills_own_defs = false;
        break;
      }
    }
    if (only_ft_other_jumper && slot_kills_own_defs) {
      bool touched_or_live_outside_target = false;
      auto insn_touches_slot_defs = [&](const std::string& insn_s) {
        auto ip = ParsePatternAndNotes(insn_s);
        if (!ip.ok()) {
          return false;
        }
        std::vector<int> defs;
        CollectDefinedRegs(ip->pattern, &defs);
        for (int dr : t2_slot_defs) {
          if (ExprReferencesRegInSrcOrMem(ip->pattern, dr) ||
              std::find(defs.begin(), defs.end(), dr) != defs.end()) {
            return true;
          }
        }
        return false;
      };
      for (const std::string& bs : out.rpo_blocks[b].instructions) {
        if (insn_touches_slot_defs(bs)) {
          touched_or_live_outside_target = true;
          break;
        }
      }
      for (const std::string& fs : out.rpo_blocks[b + 1].instructions) {
        if (touched_or_live_outside_target || insn_touches_slot_defs(fs)) {
          touched_or_live_outside_target = true;
          break;
        }
      }
      for (size_t ft_succ : out.rpo_blocks[b + 1].successors) {
        if (touched_or_live_outside_target) {
          break;
        }
        if (ft_succ != target_b && IsAnyRegLiveAtBlockEntry(out, t2_slot_defs, ft_succ)) {
          touched_or_live_outside_target = true;
        }
      }
      dominated_ft_jumper_shares_target = !touched_or_live_outside_target;
    }
  }
  if (*ctx->has_other_jumpers && !dominated_ft_jumper_shares_target) {
    return false;
  }
  auto& tgt_blk = out.rpo_blocks[target_b];
  size_t tgt_ins_pos = FirstNonNoteInsertPos(tgt_blk);
  if (const std::optional<size_t> di_consumer =
          FindPostClobberDiSubregConsumerIndex(tgt_blk, ctx->slot_pat_notes->pattern);
      di_consumer.has_value()) {
    tgt_ins_pos = *di_consumer;
  }
  const std::string slot_str = ctx->slot_pat_notes->ToGccPrintRtlString();
  tgt_blk.instructions.insert(tgt_blk.instructions.begin() + static_cast<ptrdiff_t>(tgt_ins_pos),
                              slot_str);
  if (ctx->provenance != nullptr && target_b < ctx->provenance->size()) {
    if (b < ctx->provenance->size()) {
      (*ctx->provenance)[target_b].insert((*ctx->provenance)[b].begin(),
                                          (*ctx->provenance)[b].end());
    }
    for (size_t p_blk : same_slot_jumpers) {
      if (p_blk < ctx->provenance->size()) {
        (*ctx->provenance)[target_b].insert((*ctx->provenance)[p_blk].begin(),
                                            (*ctx->provenance)[p_blk].end());
      }
    }
  }
  std::optional<size_t> opp_b;
  if (ctx->is_cond_jump && same_slot_jumpers.size() == 1 && b + 1 < out.rpo_blocks.size()) {
    opp_b = b + 1;
  }
  ctx->stolen_sites->push_back(EagerStolenSlotSite{
      .block_idx = target_b,
      .slot_idx = tgt_ins_pos,
      .opposite_block_idx = opp_b,
      .is_cond_jump = ctx->is_cond_jump,
      .thread_if_true = true,
      .is_annulled = ctx->is_annulled,
      .valid = true,
      .slot_text = slot_str,
  });
  tgt_blk.has_label = true;
  ctx->MaybePrependLoopNotes(target_b);
  return true;
}

// Case T3: `target_b` is shared with other predecessors (`has_other_jumpers`
// is true, or `pred_falls_through_to_target` is true without matching Case T1).
void InvertTargetStealCaseT3(EagerTargetStealContext* ctx) {
  RtlControlFlowGraph& out = *ctx->out;
  size_t& target_b = *ctx->target_b;
  size_t& b = *ctx->b;
  size_t& rev_idx = *ctx->rev_idx;
  auto& same_slot_jumpers = *ctx->same_slot_jumpers;
  const auto& preds = *ctx->preds;

  if (!*ctx->pred_falls_through_to_target) {
    const size_t old_target_b = target_b;
    RtlBasicBlock tramp_blk;
    tramp_blk.has_label = true;
    tramp_blk.instructions.push_back(ctx->slot_pat_notes->ToGccPrintRtlString());
    tramp_blk.successors = {old_target_b + 1};
    absl::btree_set<size_t> tramp_sources;
    if (ctx->provenance != nullptr) {
      if (old_target_b < ctx->provenance->size()) {
        tramp_sources.insert((*ctx->provenance)[old_target_b].begin(),
                             (*ctx->provenance)[old_target_b].end());
      }
      if (b < ctx->provenance->size()) {
        tramp_sources.insert((*ctx->provenance)[b].begin(), (*ctx->provenance)[b].end());
      }
      for (size_t p_blk : same_slot_jumpers) {
        if (p_blk < ctx->provenance->size()) {
          tramp_sources.insert((*ctx->provenance)[p_blk].begin(), (*ctx->provenance)[p_blk].end());
        }
      }
    }
    ctx->InsertBlock(old_target_b, std::move(tramp_blk),
                     ctx->provenance != nullptr ? &tramp_sources : nullptr);
    if (b >= old_target_b) {
      ++rev_idx;
    }
    for (size_t p_blk : same_slot_jumpers) {
      const size_t new_p_blk = (p_blk >= old_target_b) ? p_blk + 1 : p_blk;
      for (size_t& succ : out.rpo_blocks[new_p_blk].successors) {
        if (succ == old_target_b + 1) {
          succ = old_target_b;
          break;
        }
      }
    }
    ctx->MaybePrependLoopNotes(old_target_b);
    return;
  }

  // Before synthesizing a new `tramp_blk`, check if an existing unlabeled
  // reachable block `cand_b` already holds `[<slot_pat>; j target_b]` (or its
  // `fill_simple_delay_slots` `SEQUENCE` wrapper) whose `CODE_LABEL` was
  // deleted by `redirect_jump` when `same_slot_jumpers` stole from it via
  // `steal_delay_list_from_target`.
  std::optional<size_t> existing_tramp_b;
  bool has_back_edge_to_target = false;
  for (size_t p_blk : preds[target_b]) {
    if (p_blk >= target_b) {
      has_back_edge_to_target = true;
      break;
    }
  }
  if (!has_back_edge_to_target) {
    for (size_t cand_b = 0; cand_b < out.rpo_blocks.size(); ++cand_b) {
      if (cand_b == target_b || out.rpo_blocks[cand_b].has_label || preds[cand_b].empty()) {
        continue;
      }
      bool conflicts_with_jumper = false;
      for (size_t p_blk : same_slot_jumpers) {
        if (cand_b == p_blk || cand_b == p_blk + 1) {
          conflicts_with_jumper = true;
          break;
        }
      }
      if (conflicts_with_jumper) {
        continue;
      }
      const auto& cand_blk = out.rpo_blocks[cand_b];
      if (cand_blk.successors.size() != 1 ||
          (cand_blk.successors[0] != target_b &&
           !ReachesBlockAcrossZeroActiveFallthrough(out, cand_blk.successors[0], target_b))) {
        continue;
      }
      if (cand_blk.instructions.size() == 2) {
        auto cs = ParsePatternAndNotes(cand_blk.instructions[0]);
        auto cj = ParsePatternAndNotes(cand_blk.instructions[1]);
        if (cs.ok() && cj.ok() && IsSimpleUncondJumpExpr(cj->pattern) &&
            cs->pattern == ctx->orig_slot_pat) {
          out.rpo_blocks[cand_b].instructions = {
              RtlExpr::MakeSequence({
                                        RtlExpr::MakeInsnWrapper(RtlOp::kJumpInsn, RtlFlags{}, *cj),
                                        RtlExpr::MakeInsnWrapper(RtlOp::kInsn, RtlFlags{}, *cs),
                                    })
                  .ToGccPrintRtlString()};
          existing_tramp_b = cand_b;
          break;
        }
      } else if (cand_blk.instructions.size() == 1) {
        auto cseq = ParsePatternAndNotes(cand_blk.instructions[0]);
        if (cseq.ok() && cseq->pattern.op == RtlOp::kSequence &&
            cseq->pattern.children.size() == 2 &&
            cseq->pattern.children[0].op == RtlOp::kJumpInsn &&
            !cseq->pattern.children[1].flags.in_struct) {
          auto cj = RtlPatternAndNotes::FromSequenceSubInsn(cseq->pattern.children[0]);
          auto cs = RtlPatternAndNotes::FromSequenceSubInsn(cseq->pattern.children[1]);
          if (cj.ok() && cs.ok() && IsSimpleUncondJumpExpr(cj->pattern) &&
              cs->pattern == ctx->orig_slot_pat) {
            existing_tramp_b = cand_b;
            break;
          }
        }
      }
    }
  }
  if (existing_tramp_b.has_value()) {
    const size_t cand_b = *existing_tramp_b;
    out.rpo_blocks[cand_b].has_label = true;
    for (size_t p_blk : same_slot_jumpers) {
      for (size_t& succ : out.rpo_blocks[p_blk].successors) {
        if (succ == target_b) {
          succ = cand_b;
          break;
        }
      }
    }
    ctx->MaybePrependLoopNotes(cand_b);
    return;
  }

  // `target_b - 1` falls through to `target_b`, so we cannot insert a block
  // directly before `target_b` without breaking `target_b - 1`'s fallthrough.
  // If `reorg.c:next_active_insn` skipped an unlabeled `USE`/`CLOBBER`-only
  // block `target_b - 1` when stealing from `tramp_blk` (`j L_old`), merge
  // `target_b` back onto `target_b - 1` so `L_old` sits before the `USE`/
  // `CLOBBER` insns as in the pre-reorg CFG.
  bool merged_onto_use_blk = false;
  if (!*ctx->has_other_jumpers && target_b >= 2 && target_b - 1 != b &&
      !out.rpo_blocks[target_b - 1].instructions.empty() &&
      BlockHasOnlyUseOrClobberInsns(out.rpo_blocks[target_b - 1], /*skip_notes=*/false)) {
    merged_onto_use_blk = true;
    const size_t old_target_b = target_b;
    const size_t use_blk_b = target_b - 1;
    for (size_t& p_blk : same_slot_jumpers) {
      for (size_t& succ : out.rpo_blocks[p_blk].successors) {
        if (succ == old_target_b) {
          succ = use_blk_b;
        }
      }
      if (p_blk > old_target_b) {
        --p_blk;
      }
    }
    auto& use_blk = out.rpo_blocks[use_blk_b];
    const auto& tgt_blk = out.rpo_blocks[old_target_b];
    use_blk.instructions.insert(use_blk.instructions.end(), tgt_blk.instructions.begin(),
                                tgt_blk.instructions.end());
    use_blk.successors = tgt_blk.successors;
    use_blk.addr_vec_targets = tgt_blk.addr_vec_targets;
    ctx->EraseBlock(old_target_b, use_blk_b);
    if (old_target_b <= b && rev_idx > 0) {
      --rev_idx;
    }
    if (b > old_target_b) {
      --b;
    }
    target_b = use_blk_b;
  }

  out.rpo_blocks[target_b].has_label = true;
  const bool place_fallthrough_tramp_before_final_use = ShouldPlaceFallthroughTrampBeforeFinalUse(
      out, target_b, merged_onto_use_blk, *ctx->pred_falls_through_to_target,
      *ctx->has_other_jumpers);
  size_t insert_pos = out.rpo_blocks.size();
  bool found_barrier_pos = false;
  if (place_fallthrough_tramp_before_final_use) {
    insert_pos = target_b;
  } else {
    for (size_t b_scan = out.rpo_blocks.size(); b_scan > 0; --b_scan) {
      const auto& scan_blk = out.rpo_blocks[b_scan - 1];
      if (scan_blk.instructions.empty()) {
        continue;
      }
      auto scan_last = ParsePatternAndNotes(scan_blk.instructions.back());
      if (scan_last.ok() && IsUncondJumpOrReturnOrTableJumpTopExpr(scan_last->pattern) &&
          !IsTableJumpExpr(scan_last->pattern)) {
        insert_pos = b_scan;
        found_barrier_pos = true;
        break;
      }
    }
    if (!found_barrier_pos && !out.rpo_blocks.empty() &&
        BlockHasZeroRealActiveInsns(out.rpo_blocks.back())) {
      insert_pos = out.rpo_blocks.size() - 1;
    } else if (!found_barrier_pos && !out.rpo_blocks.empty() && target_b > 0) {
      // If no block ends with a barrier/uncond-jump/return, the trailing block
      // falls off directly into the epilogue. Never append `tramp_blk` after a
      // falloff exit block (that would create an infinite fallthrough loop);
      // instead insert `tramp_blk` before `target_b` and terminate `target_b - 1`
      // with an explicit jump over `tramp_blk` to `target_b`.
      insert_pos = target_b;
    }
  }

  const size_t shifted_target_b = (target_b >= insert_pos) ? (target_b + 1) : target_b;
  const bool need_skip_jump_from_prev = !place_fallthrough_tramp_before_final_use &&
                                        !found_barrier_pos && insert_pos == target_b &&
                                        target_b > 0 && *ctx->pred_falls_through_to_target;
  // `reorg.c:1678, 3423-3427, 3594-3616, 3884-3899`: when `target_b` begins
  // with a `(use ...)` / `(clobber ...)` followed by an ineligible jump/return
  // and `tramp_blk` is placed after a barrier (`insert_pos > target_b`),
  // emitting a packed `(sequence [j target_b, slot])` trampoline would cause
  // `steal_delay_list_from_target` to redirect `same_slot_jumpers` via
  // `next_active_insn(L_target)`, skipping the leading `USE`/`CLOBBER` and
  // splitting `target_b`. Splitting the trampoline into `tramp_blk = [slot]`
  // falling through into a labeled `hop_blk = [j target_b]` stops
  // `fill_simple_delay_slots` at `hop_blk`'s label so `fill_eager_delay_slots`
  // steals `slot` with `own_thread == 1` (`new_thread == thread`) and
  // `relax_delay_slots` (`reorg.c:3884-3890`) threads via `next_real_insn`
  // directly back to `L_target` before deleting both blocks.
  bool split_use_target_hop = false;
  std::optional<size_t> hop_other_jumper;
  if (!place_fallthrough_tramp_before_final_use && found_barrier_pos && insert_pos > target_b &&
      *ctx->has_other_jumpers && *ctx->pred_falls_through_to_target &&
      BlockStartsWithUseOrClobberInsn(out.rpo_blocks[target_b])) {
    bool target_first_active_is_jump = false;
    for (const std::string& insn_str : out.rpo_blocks[target_b].instructions) {
      auto parsed = ParsePatternAndNotes(insn_str);
      if (!parsed.ok() || !IsRealActiveInsn(parsed->pattern)) {
        continue;
      }
      if (parsed->pattern.op != RtlOp::kSequence && IsAnyJumpOrReturnTopExpr(parsed->pattern)) {
        target_first_active_is_jump = true;
      }
      break;
    }
    if (target_first_active_is_jump) {
      for (size_t p_blk : preds[target_b]) {
        if (p_blk + 1 == target_b && *ctx->pred_falls_through_to_target) {
          continue;
        }
        if (std::find(same_slot_jumpers.begin(), same_slot_jumpers.end(), p_blk) !=
            same_slot_jumpers.end()) {
          continue;
        }
        const auto& p_insns = out.rpo_blocks[p_blk].instructions;
        if (p_insns.empty()) {
          continue;
        }
        auto p_last = ParsePatternAndNotes(p_insns.back());
        if (!p_last.ok()) {
          continue;
        }
        const RtlExpr* p_jump = nullptr;
        if (p_last->pattern.op == RtlOp::kSequence && p_last->pattern.children.size() == 2 &&
            p_last->pattern.children[0].op == RtlOp::kJumpInsn &&
            !p_last->pattern.children[0].children.empty()) {
          p_jump = &p_last->pattern.children[0].children[0];
        } else if (IsCondJumpExpr(p_last->pattern) || IsSimpleUncondJumpExpr(p_last->pattern)) {
          p_jump = &p_last->pattern;
        }
        if (p_jump != nullptr && (IsCondJumpExpr(*p_jump) || IsSimpleUncondJumpExpr(*p_jump))) {
          hop_other_jumper = p_blk;
          split_use_target_hop = true;
          break;
        }
      }
    }
  }

  absl::btree_set<size_t> tramp_sources;
  if (ctx->provenance != nullptr) {
    auto add_src = [&](size_t idx) {
      if (idx < ctx->provenance->size()) {
        tramp_sources.insert((*ctx->provenance)[idx].begin(), (*ctx->provenance)[idx].end());
      }
    };
    add_src(target_b);
    add_src(b);
    for (size_t p_blk : same_slot_jumpers) {
      add_src(p_blk);
    }
  }

  RtlBasicBlock tramp_blk;
  tramp_blk.has_label = true;
  if (split_use_target_hop) {
    RtlBasicBlock hop_blk;
    hop_blk.has_label = true;
    hop_blk.has_trailing_barrier = true;
    hop_blk.instructions.push_back(
        RtlExpr::MakeSet(RtlExpr::MakePc(),
                         RtlExpr::MakeSymbolicLabelRef(CanonicalLabelTokenForBlock(out, target_b)))
            .ToGccPrintRtlString());
    hop_blk.successors = {target_b};
    ctx->InsertBlock(insert_pos, std::move(hop_blk), &tramp_sources);
    tramp_blk.has_trailing_barrier = false;
    tramp_blk.instructions.push_back(ctx->slot_pat_notes->ToGccPrintRtlString());
    tramp_blk.successors = {insert_pos + 1};
    ctx->InsertBlock(insert_pos, std::move(tramp_blk), &tramp_sources);
    if (insert_pos + 2 < out.rpo_blocks.size()) {
      out.rpo_blocks[insert_pos + 2].has_label = true;
    }
    if (b >= insert_pos) {
      rev_idx += 2;
    }
    for (size_t p_blk : same_slot_jumpers) {
      const size_t new_p_blk = (p_blk >= insert_pos) ? (p_blk + 2) : p_blk;
      for (size_t& succ : out.rpo_blocks[new_p_blk].successors) {
        if (succ == target_b) {
          succ = insert_pos;
          break;
        }
      }
    }
    const size_t new_hop_jumper =
        (*hop_other_jumper >= insert_pos) ? (*hop_other_jumper + 2) : *hop_other_jumper;
    for (size_t& succ : out.rpo_blocks[new_hop_jumper].successors) {
      if (succ == target_b) {
        succ = insert_pos + 1;
        break;
      }
    }
    ctx->MaybePrependLoopNotes(insert_pos);
    return;
  }
  if (!found_barrier_pos && insert_pos == target_b) {
    tramp_blk.instructions.push_back(ctx->slot_pat_notes->ToGccPrintRtlString());
  } else {
    RtlPatternAndNotes uncond_jump;
    uncond_jump.pattern =
        RtlExpr::MakeSet(RtlExpr::MakePc(),
                         RtlExpr::MakeSymbolicLabelRef(CanonicalLabelTokenForBlock(out, target_b)));
    tramp_blk.instructions.push_back(
        RtlExpr::MakeSequence(
            {
                RtlExpr::MakeInsnWrapper(RtlOp::kJumpInsn, RtlFlags{}, uncond_jump),
                RtlExpr::MakeInsnWrapper(RtlOp::kInsn, RtlFlags{}, *ctx->slot_pat_notes),
            })
            .ToGccPrintRtlString());
  }
  tramp_blk.successors = {shifted_target_b};
  ctx->InsertBlock(insert_pos, std::move(tramp_blk), &tramp_sources);
  if (need_skip_jump_from_prev) {
    out.rpo_blocks[insert_pos - 1].instructions.push_back(
        RtlExpr::MakeSet(RtlExpr::MakePc(), RtlExpr::MakeSymbolicLabelRef(
                                                CanonicalLabelTokenForBlock(out, shifted_target_b)))
            .ToGccPrintRtlString());
    out.rpo_blocks[insert_pos - 1].has_trailing_barrier = true;
  }
  if (insert_pos + 1 < out.rpo_blocks.size()) {
    out.rpo_blocks[insert_pos + 1].has_label = true;
  }
  if (b >= insert_pos) {
    ++rev_idx;
  }
  for (size_t p_blk : same_slot_jumpers) {
    const size_t new_p_blk = (p_blk >= insert_pos) ? (p_blk + 1) : p_blk;
    for (size_t& succ : out.rpo_blocks[new_p_blk].successors) {
      if (succ == shifted_target_b) {
        succ = insert_pos;
        break;
      }
    }
  }
  ctx->MaybePrependLoopNotes(insert_pos);
}

void RestoreMissingExplicitUncondJumps(RtlControlFlowGraph* out_ptr) {
  RtlControlFlowGraph& out = *out_ptr;
  for (size_t b = 0; b < out.rpo_blocks.size(); ++b) {
    RtlBasicBlock& blk = out.rpo_blocks[b];
    if (blk.successors.size() != 1 || blk.successors[0] == b + 1 ||
        blk.successors[0] >= out.rpo_blocks.size() || !blk.addr_vec_targets.empty()) {
      continue;
    }
    bool ends_with_jump = false;
    for (size_t k = blk.instructions.size(); k > 0;) {
      --k;
      auto parsed = ParsePatternAndNotes(blk.instructions[k]);
      if (!parsed.ok() || parsed->pattern.op == RtlOp::kNote) {
        continue;
      }
      if (parsed->pattern.op == RtlOp::kSequence) {
        if (!parsed->pattern.children.empty() && !parsed->pattern.children[0].children.empty() &&
            IsAnyJumpOrReturnTopExpr(parsed->pattern.children[0].children[0])) {
          ends_with_jump = true;
        }
      } else if (IsAnyJumpOrReturnTopExpr(parsed->pattern)) {
        ends_with_jump = true;
      }
      break;
    }
    if (!ends_with_jump) {
      const size_t succ_b = blk.successors[0];
      out.rpo_blocks[succ_b].has_label = true;
      blk.instructions.push_back(
          RtlExpr::MakeSet(RtlExpr::MakePc(),
                           RtlExpr::MakeSymbolicLabelRef(CanonicalLabelTokenForBlock(out, succ_b)))
              .ToGccPrintRtlString());
    }
  }
}

// Mirrors `reorg.c:3483-3495` (`fill_slots_from_thread` `validate_replace_rtx`):
// when an owned block ends with an unfilled bearer whose first eligible backward
// candidate is a reg copy `(set dst src)` followed by `next` reading `src`,
// rewrite `src -> dst` in `next` if that restores the blocking RAW dependence.
void InvertFillSlotsFromThreadRegCopyReplace(RtlControlFlowGraph* out_ptr,
                                             const CompilationProfile& profile) {
  RtlControlFlowGraph& out = *out_ptr;
  if (out.rpo_blocks.size() < 2) return;
  const auto preds = BuildPredecessors(out);
  bool gp64 = false, fp64 = false;
  DetectMipsRegisterWidthFlags(out, &profile, &gp64, &fp64);
  const MipsDelaySlotOptions call_opts = MakeMipsDelaySlotOptions(
      profile, MipsDelaySlotKind::kCall, MipsDelaySlotAnnulMode::kNormal, gp64, fp64);

  for (size_t b = 0; b < out.rpo_blocks.size(); ++b) {
    RtlBasicBlock& blk = out.rpo_blocks[b];
    if (blk.instructions.size() < 3) continue;
    auto last_pn = ParsePatternAndNotes(blk.instructions.back());
    if (!last_pn.ok() || last_pn->pattern.op == RtlOp::kSequence) continue;
    const bool is_cond = IsCondJumpExpr(last_pn->pattern);
    const bool is_call = IsCallPattern(last_pn->pattern) && !call_opts.abicalls;
    if (!IsUncondJumpOrReturnOrTableJumpTopExpr(last_pn->pattern) && !is_cond && !is_call) continue;
    const MipsDelaySlotOptions opts =
        is_call ? call_opts
                : MakeMipsDelaySlotOptions(
                      profile, is_cond ? MipsDelaySlotKind::kBranch : MipsDelaySlotKind::kJump,
                      MipsDelaySlotAnnulMode::kNormal, gp64, fp64);
    if (std::none_of(preds[b].begin(), preds[b].end(), [&](size_t p) {
          if (p >= out.rpo_blocks.size() || out.rpo_blocks[p].instructions.empty()) return false;
          auto ppn = ParsePatternAndNotes(out.rpo_blocks[p].instructions.back());
          return ppn.ok() && ppn->pattern.op != RtlOp::kSequence &&
                 (IsCondJumpExpr(ppn->pattern) || IsSimpleUncondJumpExpr(ppn->pattern));
        })) {
      continue;
    }
    const size_t bearer_idx = blk.instructions.size() - 1;
    std::vector<RtlExpr> passed;
    std::optional<size_t> copy_idx, next_idx;
    RtlPatternAndNotes copy_pn, next_pn;
    for (size_t rev = bearer_idx; rev > 0; --rev) {
      auto pn = ParsePatternAndNotes(blk.instructions[rev - 1]);
      if (!pn.ok() || IsReorgStopSearchPattern(pn->pattern) || IsCallPattern(pn->pattern)) break;
      if (!IsRealActiveInsn(pn->pattern)) continue;
      if (!PatternsConflictWithDelayBearer(pn->pattern, last_pn->pattern) &&
          std::none_of(
              passed.begin(), passed.end(),
              [&](const RtlExpr& l) { return PatternsConflictForReorg(pn->pattern, l); }) &&
          IsEligibleForMipsDelaySlot(pn->pattern, opts)) {
        for (size_t ni = rev; ni < bearer_idx; ++ni) {
          auto npn = ParsePatternAndNotes(blk.instructions[ni]);
          if (npn.ok() && npn->pattern.op == RtlOp::kNote) continue;
          if (npn.ok() && IsRealActiveInsn(npn->pattern) && npn->pattern.op != RtlOp::kSequence &&
              !IsAnyJumpOrReturnTopExpr(npn->pattern) && !IsCallPattern(npn->pattern)) {
            copy_idx = rev - 1;
            next_idx = ni;
            copy_pn = std::move(*pn);
            next_pn = std::move(*npn);
          }
          break;
        }
        break;
      }
      passed.push_back(pn->pattern);
    }
    if (!copy_idx.has_value() || !copy_pn.pattern.IsSet() ||
        !copy_pn.pattern.SetDest().IsHardReg() || !copy_pn.pattern.SetSrc().IsHardReg() ||
        copy_pn.pattern.SetDest().IsArgPointerReg() || copy_pn.pattern.SetSrc().IsArgPointerReg()) {
      continue;
    }
    const RtlExpr &dst_reg = copy_pn.pattern.SetDest(), &src_reg = copy_pn.pattern.SetSrc();
    const int dst_r = dst_reg.RegNo(), src_r = src_reg.RegNo();
    const int dst_n = MipsHardRegNregs(dst_r, dst_reg.mode, gp64, fp64);
    const int src_n = MipsHardRegNregs(src_r, src_reg.mode, gp64, fp64);
    std::vector<int> ndefs;
    CollectDefinedRegs(next_pn.pattern, &ndefs);
    auto touches = [&](int base, int n, bool reads) {
      for (int r = base; r < base + n; ++r) {
        if (std::find(ndefs.begin(), ndefs.end(), r) != ndefs.end() ||
            (reads && SubtreeReferencesHardReg(next_pn.pattern, r))) {
          return true;
        }
      }
      return false;
    };
    if (!((dst_r >= 1 && dst_r <= 31 && src_r >= 1 && src_r <= 31) ||
          (dst_r >= 32 && dst_r <= 63 && src_r >= 32 && src_r <= 63)) ||
        (dst_r < src_r + src_n && src_r < dst_r + dst_n) || dst_reg.mode != src_reg.mode ||
        touches(dst_r, dst_n, true) || touches(src_r, src_n, false)) {
      continue;
    }
    bool replaced = false;
    RtlPatternAndNotes cand_next = next_pn;
    cand_next.pattern.Mutate([&](RtlExpr& node) {
      if (node.IsHardReg() && !node.IsArgPointerReg() && node.RegNo() == src_r &&
          node.mode == src_reg.mode) {
        node = dst_reg;
        replaced = true;
      }
    });
    if (!replaced) continue;
    RtlBasicBlock trial = blk;
    trial.instructions[*next_idx] = cand_next.ToGccPrintRtlString();
    if (HasBackwardSimpleDelaySlotCandidate(trial, last_pn->pattern, opts)) continue;
    auto erase_note = [](std::vector<RtlRegNote>* ns, RtlMachineMode k, int r) {
      const size_t before = ns->size();
      ns->erase(std::remove_if(ns->begin(), ns->end(),
                               [&](const RtlRegNote& n) {
                                 return n.kind == k && n.datum.IsHardReg() && n.datum.RegNo() == r;
                               }),
                ns->end());
      return ns->size() != before;
    };
    if (erase_note(&cand_next.reg_notes, RtlMachineMode::kRegDead, src_r)) {
      erase_note(&copy_pn.reg_notes, RtlMachineMode::kRegDead, src_r);
      copy_pn.reg_notes.push_back({RtlMachineMode::kRegDead, RtlOp::kExprList, src_reg});
    }
    if (erase_note(&copy_pn.reg_notes, RtlMachineMode::kRegUnused, dst_r)) {
      cand_next.reg_notes.push_back({RtlMachineMode::kRegDead, RtlOp::kExprList, dst_reg});
    }
    blk.instructions[*copy_idx] = copy_pn.ToGccPrintRtlString();
    blk.instructions[*next_idx] = cand_next.ToGccPrintRtlString();
  }
}

// Mirrors `reorg.c:2602-2646, 2704-2705, 3375-3377`: erase speculative
// `dbr_post_simple_markers` live bits at `opposite_block_idx` refuted by a
// non-annulled conditional eager steal defining those registers.
void ClearRefutedSpeculativeOppositeLiveMarkers(RtlControlFlowGraph* out_ptr,
                                                absl::Span<const EagerStolenSlotSite> stolen_sites,
                                                const CompilationProfile& profile) {
  RtlControlFlowGraph& out = *out_ptr;
  auto is_refuting = [&](const EagerStolenSlotSite& s) {
    return s.valid && s.is_cond_jump && !s.is_annulled && s.opposite_block_idx.has_value() &&
           *s.opposite_block_idx < out.rpo_blocks.size();
  };
  if (out.sideband.basic_block_live_at_start.empty() ||
      std::none_of(stolen_sites.begin(), stolen_sites.end(), is_refuting)) {
    return;
  }
  RtlControlFlowGraph base = out;
  base.pass = RtlPassKind::kJump2;
  RecomputePostReloadLiveAtStart(&base, profile);
  for (const EagerStolenSlotSite& s : stolen_sites) {
    if (!is_refuting(s)) continue;
    const int opp_b = static_cast<int>(*s.opposite_block_idx);
    auto live_it = out.sideband.basic_block_live_at_start.find(opp_b);
    auto spn = ParsePatternAndNotes(s.slot_text);
    if (live_it == out.sideband.basic_block_live_at_start.end() || !spn.ok()) continue;
    std::vector<int> sdefs;
    CollectDefinedRegs(spn->pattern, &sdefs);
    const auto base_it = base.sideband.basic_block_live_at_start.find(opp_b);
    for (int r : sdefs) {
      if (base_it == base.sideband.basic_block_live_at_start.end() ||
          !base_it->second.contains(r)) {
        live_it->second.erase(r);
      }
    }
  }
}

bool AlreadyHadLeadingActivePatternsInAnyProvBlock(const RtlControlFlowGraph& input_cfg,
                                                   const absl::btree_set<size_t>& prov_blocks,
                                                   absl::Span<const RtlExpr> matched_pats) {
  for (size_t in_b : prov_blocks) {
    if (in_b >= input_cfg.rpo_blocks.size()) continue;
    const RtlBasicBlock& in_blk = input_cfg.rpo_blocks[in_b];
    size_t matched_cnt = 0;
    bool all_match = true;
    for (const std::string& raw : in_blk.instructions) {
      auto parsed = ParsePatternAndNotes(raw);
      if (!parsed.ok()) break;
      if (!IsRealActiveInsn(parsed->pattern)) continue;
      if (parsed->pattern.op == RtlOp::kSequence || IsAnyJumpOrReturnTopExpr(parsed->pattern) ||
          ContainsCallInExpr(parsed->pattern)) {
        break;
      }
      if (parsed->pattern != matched_pats[matched_cnt]) {
        all_match = false;
        break;
      }
      ++matched_cnt;
      if (matched_cnt == matched_pats.size()) return true;
    }
    if (all_match && matched_cnt == matched_pats.size()) return true;
  }
  return false;
}

// Mirrors `reorg.c:3300, 3380, 3399` (`fill_slots_from_thread`: `try_split`) +
// `config/mips/mips.md:453-480, 679-704, 1781-1790, 1824-1835, 1876-1887,
// 1934-1945, 1979-1990, 3050-3059`: on GP32 (`!TARGET_64BIT`), when eager
// unpacking restores the leading split `SImode` word(s) of a `DImode` op back
// to the head of a target or fallthrough block (whether from target steals,
// merged target-fallthrough chains, or Case T1 prefix merges), recombine the
// restored split sequence back into the unsplit `DImode` instruction so
// `RecomputePostReloadLiveAtStart` computes exact `DImode`-killing liveness
// (`flow.c:2185` vs `reorg.c:3294`).
void RecombineGp32SplitDiAtRestoredBlockHeads(const RtlControlFlowGraph& input_cfg,
                                              const BlockProvenance& prov,
                                              const CompilationProfile& profile,
                                              RtlControlFlowGraph* out_ptr,
                                              std::vector<EagerStolenSlotSite>* stolen_sites) {
  if (out_ptr == nullptr) return;
  const sched_model::MachineModel mm = sched_model::MachineModel::FromProfile(profile);
  if (mm.Target64Bit()) return;
  const bool fp64 = mm.TargetFloat64();
  RtlControlFlowGraph& out = *out_ptr;

  auto append_dead_notes = [&](const RtlBasicBlock& blk, size_t end_idx, int d_hi,
                               absl::Span<const std::pair<int, RtlFlags>> src_pairs,
                               std::vector<RtlRegNote>* notes_out) {
    for (const auto& [sr, sf] : src_pairs) {
      if (sr == d_hi) continue;
      const bool dead0 = IsWordDeadAfterBlockIndex(out, blk, end_idx, fp64, sr);
      const bool dead1 = IsWordDeadAfterBlockIndex(out, blk, end_idx, fp64, sr + 1);
      if (dead0 && dead1) {
        notes_out->push_back(RtlRegNote{RtlMachineMode::kRegDead, RtlOp::kExprList,
                                        RtlExpr::MakeReg(RtlMachineMode::kDi, sr, sf)});
      } else if (dead0 || dead1) {
        notes_out->push_back(
            RtlRegNote{RtlMachineMode::kRegDead, RtlOp::kExprList,
                       RtlExpr::MakeReg(RtlMachineMode::kSi, dead0 ? sr : (sr + 1), sf)});
      }
    }
  };

  for (size_t b = 0; b < out.rpo_blocks.size(); ++b) {
    if (b >= prov.size() || prov[b].empty()) continue;
    RtlBasicBlock& blk = out.rpo_blocks[b];
    if (blk.instructions.size() < 2) continue;

    struct LeadingActive {
      size_t idx = 0;
      RtlPatternAndNotes pn;
    };
    std::vector<LeadingActive> active;
    absl::btree_set<int> libcall_clobber_dhs;
    bool saw_non_note_between_active = false;
    for (size_t fi = 0; fi < blk.instructions.size() && active.size() < 4; ++fi) {
      auto parsed = ParsePatternAndNotes(blk.instructions[fi]);
      if (!parsed.ok()) break;
      if (parsed->pattern.op == RtlOp::kClobber && parsed->pattern.children.size() == 1 &&
          parsed->pattern.children[0].IsHardReg() &&
          parsed->pattern.children[0].mode == RtlMachineMode::kDi &&
          std::any_of(parsed->reg_notes.begin(), parsed->reg_notes.end(),
                      [](const RtlRegNote& n) { return n.kind == RtlMachineMode::kRegLibcall; })) {
        libcall_clobber_dhs.insert(parsed->pattern.children[0].RegNo());
      }
      if (!IsRealActiveInsn(parsed->pattern)) {
        if (!active.empty() && parsed->pattern.op != RtlOp::kNote) {
          saw_non_note_between_active = true;
        }
        continue;
      }
      if (parsed->pattern.op == RtlOp::kSequence || IsAnyJumpOrReturnTopExpr(parsed->pattern) ||
          ContainsCallInExpr(parsed->pattern)) {
        break;
      }
      if (saw_non_note_between_active) break;
      active.push_back(LeadingActive{.idx = fi, .pn = std::move(*parsed)});
    }
    if (active.size() < 2) continue;

    std::optional<RtlPatternAndNotes> combined;
    size_t consumed = 0;
    if (active.size() >= 4) {
      const std::optional<MatchedGp32SplitDiAddSub> m =
          MatchGp32SplitDiAddSubSequence(active[0].pn, active[1].pn, active[2].pn, active[3].pn,
                                         out.sideband.frame_pointer_needed);
      if (m.has_value() && !libcall_clobber_dhs.contains(m->d_hi) &&
          IsWordDeadAfterBlockIndex(out, blk, active[3].idx, fp64, m->tmp)) {
        const RtlExpr pats[4] = {active[0].pn.pattern, active[1].pn.pattern, active[2].pn.pattern,
                                 active[3].pn.pattern};
        if (!AlreadyHadLeadingActivePatternsInAnyProvBlock(input_cfg, prov[b], pats)) {
          RtlPatternAndNotes c;
          c.pattern = RtlExpr::MakeParallel({
              RtlExpr::MakeSet(RtlExpr::MakeReg(RtlMachineMode::kDi, m->d_hi, m->d_flags),
                               RtlExpr::MakeBinary(
                                   m->is_add ? RtlOp::kPlus : RtlOp::kMinus, RtlMachineMode::kDi,
                                   RtlExpr::MakeReg(RtlMachineMode::kDi, m->s1_hi, m->s1_flags),
                                   RtlExpr::MakeReg(RtlMachineMode::kDi, m->s2_hi, m->s2_flags))),
              RtlExpr::MakeClobber(RtlExpr::MakeReg(RtlMachineMode::kSi, m->tmp, m->tmp_flags)),
          });
          const std::vector<std::pair<int, RtlFlags>> src_pairs =
              (m->s1_hi == m->s2_hi)
                  ? std::vector<std::pair<int, RtlFlags>>{{m->s1_hi, MergeGp32DiRegFlags(
                                                                         m->s1_flags, m->s2_flags)}}
                  : std::vector<std::pair<int, RtlFlags>>{{m->s1_hi, m->s1_flags},
                                                          {m->s2_hi, m->s2_flags}};
          append_dead_notes(blk, active[3].idx, m->d_hi, src_pairs, &c.reg_notes);
          c.reg_notes.push_back(
              RtlRegNote{RtlMachineMode::kRegUnused, RtlOp::kExprList,
                         RtlExpr::MakeReg(RtlMachineMode::kSi, m->tmp, m->tmp_flags)});
          combined = std::move(c);
          consumed = 4;
        }
      }
    }
    if (!combined.has_value()) {
      std::optional<MatchedGp32SplitDiPair> m =
          MatchGp32SplitDiPairSequence(active[0].pn, active[1].pn,
                                       /*allow_reverse_word_order=*/false);
      if (m.has_value() && !libcall_clobber_dhs.contains(m->d_hi) &&
          (!m->is_mov || m->saw_di_subreg) &&
          (m->saw_di_subreg ||
           BlockReadsDiHardRegAfterIndexBeforeKill(blk, active[1].idx, m->d_hi, fp64))) {
        const RtlExpr pats[2] = {active[0].pn.pattern, active[1].pn.pattern};
        if (!AlreadyHadLeadingActivePatternsInAnyProvBlock(input_cfg, prov[b], pats)) {
          RtlPatternAndNotes c;
          c.pattern = RtlExpr::MakeSet(RtlExpr::MakeReg(RtlMachineMode::kDi, m->d_hi, m->d_flags),
                                       std::move(m->combined_src));
          append_dead_notes(blk, active[1].idx, m->d_hi, m->src_di_regs, &c.reg_notes);
          combined = std::move(c);
          consumed = 2;
        }
      }
    }
    if (!combined.has_value() || consumed < 2) continue;

    const size_t first_idx = active[0].idx;
    std::vector<size_t> erased_indices;
    erased_indices.reserve(consumed - 1);
    blk.instructions[first_idx] = combined->ToGccPrintRtlString();
    for (size_t k = consumed; k > 1; --k) {
      const size_t rm_idx = active[k - 1].idx;
      erased_indices.push_back(rm_idx);
      blk.instructions.erase(blk.instructions.begin() + static_cast<ptrdiff_t>(rm_idx));
    }
    blk.SyncRtlInsnsFromInstructions();

    if (stolen_sites != nullptr) {
      for (EagerStolenSlotSite& site : *stolen_sites) {
        if (!site.valid || site.block_idx != b) continue;
        if (site.slot_idx == first_idx || std::find(erased_indices.begin(), erased_indices.end(),
                                                    site.slot_idx) != erased_indices.end()) {
          site.valid = false;
          continue;
        }
        size_t shift = 0;
        for (size_t rm_idx : erased_indices) {
          if (rm_idx < site.slot_idx) ++shift;
        }
        site.slot_idx -= shift;
      }
    }
  }
}

// Mirrors `optabs.c:2487-2523`, `final.c:1548-1550`, `sched.c:2373-2704`:
// blocks whose final `SEQUENCE` is unpacked by `InvertFillEagerDelaySlots`
// (e.g. via `TryRecombineGp32SplitDiAddSubFallthroughSteal`) will not be
// touched again by `InvertFillSimpleDelaySlots`; realign their invisible
// `!gp64` `no_conflict` `CLOBBER`/`USE` markers once all `SEQUENCE`s in the
// block are gone.
void RealignUnpackedEagerNoConflictClobbers(const RtlControlFlowGraph& input_cfg,
                                            const BlockProvenance& prov,
                                            const CompilationProfile& profile,
                                            RtlControlFlowGraph* out_ptr) {
  const ParsedCompilerFlags flags = ParseProfileFlags(profile);
  if (!flags.RunsSched2() || out_ptr == nullptr) return;
  bool gp64 = false;
  bool fp64 = false;
  DetectMipsRegisterWidthFlags(*out_ptr, &profile, &gp64, &fp64);
  if (gp64) return;
  auto block_has_sequence = [](const RtlBasicBlock& blk) {
    for (const std::string& raw : blk.instructions) {
      auto parsed = ParsePatternAndNotes(raw);
      if (parsed.ok() && parsed->pattern.op == RtlOp::kSequence) return true;
    }
    return false;
  };
  std::vector<bool> input_has_seq(input_cfg.rpo_blocks.size(), false);
  for (size_t i = 0; i < input_cfg.rpo_blocks.size(); ++i) {
    input_has_seq[i] = block_has_sequence(input_cfg.rpo_blocks[i]);
  }
  absl::btree_set<size_t> realign_blocks;
  for (size_t b = 0; b < out_ptr->rpo_blocks.size(); ++b) {
    if (block_has_sequence(out_ptr->rpo_blocks[b])) continue;
    bool came_from_seq = false;
    if (b < prov.size()) {
      for (size_t in_b : prov[b]) {
        if (in_b < input_has_seq.size() && input_has_seq[in_b]) {
          came_from_seq = true;
          break;
        }
      }
    }
    if (came_from_seq) {
      realign_blocks.insert(b);
    }
  }
  if (!realign_blocks.empty()) {
    RealignNoConflictClobbersForSched2(out_ptr, gp64, fp64, &profile, &realign_blocks);
  }
}

}  // namespace

RtlControlFlowGraph InvertFillEagerDelaySlotsWithChoices(const RtlControlFlowGraph& dbr_eager_cfg_x,
                                                         const CompilationProfile& profile,
                                                         const StageAssignments& assignments,
                                                         uint64_t choice_id_prefix,
                                                         std::vector<ChoicePoint>* out_choices,
                                                         BlockProvenance* out_provenance) {
  if (!IsValidCfg(dbr_eager_cfg_x)) {
    return {};
  }
  const absl::btree_set<int> orig_unfilled_cond_branch_ids =
      CollectOrigUnfilledCondBranchBlockIds(dbr_eager_cfg_x);

  RtlControlFlowGraph out = dbr_eager_cfg_x;
  out.pass = RtlPassKind::kDbr;
  BlockProvenance prov = MakeIdentityBlockProvenance(out.rpo_blocks.size());
  UnpackReturnSequenceCompensatingEagerDelaySlot(&out, &prov);

  std::vector<bool> entered_with_filled_end_jump(out.rpo_blocks.size(), false);
  for (size_t i = 0; i < out.rpo_blocks.size(); ++i) {
    if (out.rpo_blocks[i].instructions.empty()) {
      continue;
    }
    auto p = ParsePatternAndNotes(out.rpo_blocks[i].instructions.back());
    if (p.ok() && p->pattern.op == RtlOp::kSequence && p->pattern.children.size() == 2 &&
        p->pattern.children[0].op == RtlOp::kJumpInsn) {
      entered_with_filled_end_jump[i] = true;
    }
  }
  std::vector<EagerStolenSlotSite> stolen_sites;

  // Iterate in reverse block order to invert forward `fill_eager_delay_slots`
  // transformations (`fill_slots_from_thread`, `steal_delay_list_from_target`,
  // `steal_delay_list_from_fallthrough`).
  for (size_t rev_idx = out.rpo_blocks.size(); rev_idx > 0; --rev_idx) {
    size_t b = rev_idx - 1;
    if (b >= out.rpo_blocks.size()) {
      continue;
    }
    auto& blk = out.rpo_blocks[b];
    if (blk.instructions.empty()) {
      continue;
    }
    // `optimize_skip` sequences have `same_succ == true` and belong to
    // `fill_simple_delay_slots`.
    if (blk.successors.size() == 2 && blk.successors[0] == blk.successors[1]) {
      continue;
    }

    auto last_parsed = ParsePatternAndNotes(blk.instructions.back());
    if (!last_parsed.ok() || last_parsed->pattern.op != RtlOp::kSequence ||
        last_parsed->pattern.children.size() != 2) {
      continue;
    }
    const RtlExpr& jump_sub = last_parsed->pattern.children[0];
    const RtlExpr& slot_sub = last_parsed->pattern.children[1];
    if (jump_sub.op != RtlOp::kJumpInsn || slot_sub.op != RtlOp::kInsn ||
        jump_sub.children.empty() || slot_sub.children.empty()) {
      continue;
    }
    auto jump_pat_notes = RtlPatternAndNotes::FromSequenceSubInsn(jump_sub);
    auto slot_pat_notes = RtlPatternAndNotes::FromSequenceSubInsn(slot_sub);
    if (!jump_pat_notes.ok() || !slot_pat_notes.ok()) {
      continue;
    }
    const RtlExpr& jump_pat = jump_pat_notes->pattern;
    const bool is_cond_jump = IsCondJumpExpr(jump_pat);
    const bool is_simple_uncond_jump = IsSimpleUncondJumpExpr(jump_pat);
    if (!is_cond_jump && !is_simple_uncond_jump) {
      continue;
    }
    if (IsOptimizeSkipSequenceBlock(out, b, jump_sub.flags.unchanging, slot_sub, is_cond_jump)) {
      continue;
    }

    // Case A: Fallthrough-thread (`!slot_sub.flags.in_struct`, i.e. `insn`
    // without `/s`) on a conditional jump (`is_cond_jump`).
    if (!slot_sub.flags.in_struct) {
      if (TryInvertFallthroughThreadSequence(&out, &entered_with_filled_end_jump, &stolen_sites,
                                             &prov, b, jump_sub, *jump_pat_notes, *slot_pat_notes,
                                             is_cond_jump, is_simple_uncond_jump, profile) ==
          FallthroughSequenceResult::kHandledOrSkipped) {
        continue;
      }
    }

    // Case B: Target-thread (`slot_sub.flags.in_struct == true`, i.e. `insn/s`,
    // with `same_succ == false`).
    size_t target_b = blk.successors[0];
    if (is_cond_jump && blk.successors.size() == 2) {
      const size_t fallthrough_b = b + 1;
      target_b = (blk.successors[0] == fallthrough_b) ? blk.successors[1] : blk.successors[0];
    }
    if (target_b >= out.rpo_blocks.size()) {
      continue;
    }

    const RtlExpr orig_slot_pat = slot_pat_notes->pattern;
    auto preds = BuildPredecessors(out);
    if (is_cond_jump && jump_sub.flags.unchanging && blk.successors.size() == 2 &&
        IsOptimizeSkipForm2ToUseOrClobberTarget(out, preds, b, target_b)) {
      continue;
    }
    bool pred_falls_through_to_target =
        target_b > 0 && (target_b - 1 != b) && BlockFallsThroughToNext(out, preds, target_b - 1);

    std::vector<size_t> same_slot_jumpers;
    bool has_other_jumpers = false;
    CollectSameSlotJumpersToTarget(out, preds, b, target_b, pred_falls_through_to_target,
                                   orig_slot_pat, entered_with_filled_end_jump, &same_slot_jumpers,
                                   &has_other_jumpers);

    const bool need_loop_vtop = ComputeLoopVtopNeededForTargetSteal(
        out, preds, b, target_b, is_cond_jump, pred_falls_through_to_target, same_slot_jumpers,
        slot_pat_notes->pattern, profile);
    bool need_loop_beg = false;

    // Invert `reorg.c:3528-3586` opposite-arithmetic fallthrough compensation.
    TryRecoverMissingFallthroughCompensation(&out, &entered_with_filled_end_jump, &stolen_sites,
                                             &prov, &rev_idx, &b, &target_b, &same_slot_jumpers,
                                             &preds, &pred_falls_through_to_target, &need_loop_beg,
                                             orig_slot_pat, profile);

    // Unpack the terminating `SEQUENCE` of every block in `same_slot_jumpers`.
    for (size_t p_blk : same_slot_jumpers) {
      auto& p_block = out.rpo_blocks[p_blk];
      auto p_last = ParsePatternAndNotes(p_block.instructions.back());
      if (p_last.ok() && p_last->pattern.op == RtlOp::kSequence &&
          !p_last->pattern.children.empty()) {
        auto p_jump = RtlPatternAndNotes::FromSequenceSubInsn(p_last->pattern.children[0]);
        if (p_jump.ok()) {
          p_block.instructions.back() = p_jump->ToGccPrintRtlString();
        }
      }
    }

    EagerTargetStealContext target_ctx{
        .out = &out,
        .entered_with_filled_end_jump = &entered_with_filled_end_jump,
        .stolen_sites = &stolen_sites,
        .provenance = &prov,
        .rev_idx = &rev_idx,
        .b = &b,
        .target_b = &target_b,
        .same_slot_jumpers = &same_slot_jumpers,
        .preds = &preds,
        .pred_falls_through_to_target = &pred_falls_through_to_target,
        .has_other_jumpers = &has_other_jumpers,
        .is_cond_jump = is_cond_jump,
        .is_annulled = jump_sub.flags.unchanging,
        .need_loop_vtop = need_loop_vtop,
        .need_loop_beg = need_loop_beg,
        .orig_slot_pat = orig_slot_pat,
        .slot_pat_notes = &*slot_pat_notes,
    };
    TryRejoinZeroActiveUseBlockBeforeTarget(&target_ctx);
    if (TryInvertTargetStealCaseT1(&target_ctx)) {
      continue;
    }
    if (TryInvertTargetStealCaseT2(&target_ctx)) {
      continue;
    }
    InvertTargetStealCaseT3(&target_ctx);
  }

  ApplyPostEagerDelaySlotNormalizations(&out, &stolen_sites, &prov, profile);
  InvertFillSlotsFromThreadRegCopyReplace(&out, profile);
  RestoreCombineDeadUseForUnfilledEagerBranch(&out, orig_unfilled_cond_branch_ids, profile);
  RestoreSharedJumpTrampolinesAfterUnfilledCondBranches(&out, orig_unfilled_cond_branch_ids,
                                                        &stolen_sites, &prov, profile);
  RestoreMissingExplicitUncondJumps(&out);

  // `reorg.c:790-795` (`find_end_label`): `fill_eager_delay_slots` can split a
  // trailing `(return)` block off a preceding `(use ...)`/`(clobber ...)`-only
  // block by emitting a `CODE_LABEL` before `(return)` when redirecting jumpers
  // past `(use ...)`. Once all explicit jumpers to that trailing `(return)` block
  // have been un-stolen and redirected back to the `(use ...)` block, merge the
  // trailing `(return)` block back onto its sole fallthrough predecessor so no
  // stray label remains between `(use ...)` and `(return)`.
  if (out.rpo_blocks.size() >= 2) {
    const size_t ret_b = out.rpo_blocks.size() - 1;
    const size_t use_b = ret_b - 1;
    const auto post_preds = BuildPredecessors(out);
    const RtlBasicBlock& ret_blk = out.rpo_blocks[ret_b];
    const RtlBasicBlock& use_blk = out.rpo_blocks[use_b];
    const bool no_stolen_in_ret =
        std::none_of(stolen_sites.begin(), stolen_sites.end(),
                     [ret_b](const auto& s) { return s.block_idx == ret_b; });
    if (no_stolen_in_ret && ret_blk.successors.empty() && ret_blk.instructions.size() == 1 &&
        post_preds[ret_b] == std::vector<size_t>{use_b} &&
        use_blk.successors == std::vector<size_t>{ret_b} && !use_blk.instructions.empty() &&
        BlockHasOnlyUseOrClobberInsns(use_blk, /*skip_notes=*/true)) {
      const auto ret_pn = ParsePatternAndNotes(ret_blk.instructions[0]);
      if (ret_pn.ok() && (ret_pn->pattern.op == RtlOp::kReturn || IsReturnExpr(ret_pn->pattern))) {
        out.rpo_blocks[use_b].instructions.push_back(ret_blk.instructions[0]);
        out.rpo_blocks[use_b].successors.clear();
        out.rpo_blocks[use_b].has_trailing_barrier = ret_blk.has_trailing_barrier;
        out.rpo_blocks.pop_back();
        if (ret_b < prov.size() && use_b < prov.size()) {
          prov[use_b].insert(prov[ret_b].begin(), prov[ret_b].end());
          prov.pop_back();
        }
      }
    }
  }

  RecombineGp32SplitDiAtRestoredBlockHeads(dbr_eager_cfg_x, prov, profile, &out, &stolen_sites);
  SynchronizeCanonicalLabels(&out);
  out.SyncAllBlocksPreservingMachineInsns(dbr_eager_cfg_x.rpo_blocks);
  RecomputePostReloadLiveAtStart(&out, profile);
  ClearRefutedSpeculativeOppositeLiveMarkers(&out, stolen_sites, profile);
  SelectSchedAchievableEagerStolenPositions(&out, stolen_sites, profile, assignments,
                                            choice_id_prefix, out_choices);
  RealignUnpackedEagerNoConflictClobbers(dbr_eager_cfg_x, prov, profile, &out);
  const auto final_preds = BuildPredecessors(out);
  for (size_t b = 0; b < out.rpo_blocks.size(); ++b) {
    out.rpo_blocks[b].id = static_cast<uint32_t>(b);
    out.rpo_blocks[b].predecessors = final_preds[b];
  }
  if (out_provenance != nullptr) {
    *out_provenance = std::move(prov);
  }
  return out;
}

RtlControlFlowGraph InvertFillEagerDelaySlots(const RtlControlFlowGraph& dbr_eager_cfg_x,
                                              const CompilationProfile& profile) {
  return InvertFillEagerDelaySlotsWithChoices(dbr_eager_cfg_x, profile, /*assignments=*/{},
                                              /*choice_id_prefix=*/0, /*out_choices=*/nullptr,
                                              /*out_provenance=*/nullptr);
}

RtlControlFlowGraph InvertFillEagerDelaySlots(const RtlControlFlowGraph& dbr_eager_cfg_x) {
  const CompilationProfile default_profile{.optimize_level = 2};
  return InvertFillEagerDelaySlots(dbr_eager_cfg_x, default_profile);
}

bool HasSimpleUncondTargetStealSequence(const RtlControlFlowGraph& cfg) {
  for (const RtlBasicBlock& blk : cfg.rpo_blocks) {
    if (blk.instructions.empty()) {
      continue;
    }
    auto parsed = ParsePatternAndNotes(blk.instructions.back());
    if (!parsed.ok() || parsed->pattern.op != RtlOp::kSequence ||
        parsed->pattern.children.size() != 2 ||
        parsed->pattern.children[0].op != RtlOp::kJumpInsn ||
        !parsed->pattern.children[1].flags.in_struct) {
      continue;
    }
    auto jump_pn = RtlPatternAndNotes::FromSequenceSubInsn(parsed->pattern.children[0]);
    if (jump_pn.ok() && IsSimpleUncondJumpExpr(jump_pn->pattern)) {
      return true;
    }
  }
  return false;
}

}  // namespace rom_nom_nom::lifter
