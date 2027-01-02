#include "lifter/invert_do_cross_jump.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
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
#include "lifter/local_alloc_model.h"
#include "lifter/mips_reg_alloc_common.h"
#include "lifter/post_reload_noop_moves.h"
#include "lifter/reconstruct_hard_reg_liveness.h"
#include "lifter/rtl_cfg_utils.h"
#include "lifter/rtl_liveness.h"
#include "lifter/sched_model.h"
#include "lifter/stack_frame_slot_classifier.h"

namespace rom_nom_nom::lifter {
namespace {

using sched_model::DepGraph;
using sched_model::Insn;
using sched_model::InsnType;
using sched_model::Link;
using sched_model::MachineModel;
using sched_model::Phase;
using sched_model::RegFacts;
using sched_model::UnitUse;

constexpr int kReturnAddressRegno = 31;
constexpr int kProbePseudoBase = kFirstPseudoRegister;

bool IsNoopRegMoveExpr(const RtlExpr& expr) {
  return expr.IsSet() && expr.SetDest().op == RtlOp::kReg && expr.SetSrc().op == RtlOp::kReg &&
         expr.SetDest().RegNo() == expr.SetSrc().RegNo() &&
         expr.SetDest().mode == expr.SetSrc().mode;
}

bool ContainsLabelRefInParsedInsn(const RtlPatternAndNotes& parsed) {
  bool found = false;
  auto visit_fn = [&found](const RtlExpr& node) {
    if (node.op == RtlOp::kLabelRef) {
      found = true;
    }
  };
  parsed.pattern.Visit(visit_fn);
  for (const RtlRegNote& note : parsed.reg_notes) {
    note.datum.Visit(visit_fn);
  }
  return found;
}

bool HasNonShareableEqualOrEquivNote(const RtlPatternAndNotes& parsed) {
  for (const RtlRegNote& note : parsed.reg_notes) {
    if (note.kind == RtlMachineMode::kRegEqual || note.kind == RtlMachineMode::kRegEquiv) {
      if (note.datum.op != RtlOp::kConstInt || note.datum.int_val < -kGccMaxSavedConstInt ||
          note.datum.int_val > kGccMaxSavedConstInt) {
        return true;
      }
    }
  }
  return false;
}

// Mirrors `jump.c:2371-2533` (`find_cross_jump`): returns true if `parsed` is a
// non-control, non-use/clobber, non-note instruction counted toward `minimum`
// that can cross-jump across basic blocks without altering label reference
// counts.
bool IsCrossJumpableBodyInsn(const RtlPatternAndNotes& parsed) {
  const RtlExpr& expr = parsed.pattern;
  if (IsEpilogueOrControlTopExpr(expr) || expr.op == RtlOp::kNote || expr.op == RtlOp::kAddrVec ||
      expr.op == RtlOp::kAddrDiffVec || expr.op == RtlOp::kConstInt ||
      expr.op == RtlOp::kAsmInput || expr.op == RtlOp::kAsmOperands ||
      expr.op == RtlOp::kSequence) {
    return false;
  }
  return !IsNoopRegMoveExpr(expr) && !ContainsLabelRefInParsedInsn(parsed);
}

bool IsShareableCrossJumpInsn(std::string_view pat) {
  auto parsed = ParsePatternAndNotes(pat);
  return parsed.ok() && IsCrossJumpableBodyInsn(*parsed) &&
         !HasNonShareableEqualOrEquivNote(*parsed);
}

RtlRegNote MakeRegDeadNote(RtlExpr datum) {
  return RtlRegNote{
      .kind = RtlMachineMode::kRegDead,
      .list_op = RtlOp::kExprList,
      .datum = std::move(datum),
  };
}

bool IsAnyJumpOrReturnInsn(std::string_view pat) {
  auto parsed = ParsePatternAndNotes(pat);
  return parsed.ok() && IsAnyJumpOrReturnTopExpr(parsed->pattern);
}

bool IsNormalNonJumpNonCallInsn(const RtlExpr& expr) {
  if (expr.op == RtlOp::kNote || expr.op == RtlOp::kAddrVec || expr.op == RtlOp::kAddrDiffVec ||
      expr.op == RtlOp::kSequence) {
    return false;
  }
  return !IsAnyJumpOrReturnTopExpr(expr) && !ContainsCallInExpr(expr);
}

bool IsMipsCalleeSavedGpr(int regno) {
  return (regno >= 16 && regno <= 23) || regno == 30;
}

bool IsMipsCalleeSavedReg(int regno) {
  return IsMipsCalleeSavedGpr(regno) || (regno >= 52 && regno <= 63);
}

bool IsMipsCalleeSavedOrRaReg(int regno) {
  return IsMipsCalleeSavedReg(regno) || regno == kReturnAddressRegno;
}

bool ExprHasNonGprHardReg(const RtlExpr& expr) {
  bool found = false;
  expr.Visit([&](const RtlExpr& node) {
    if (node.op == RtlOp::kReg && !node.IsArgPointerReg() &&
        (node.RegNo() < 0 || node.RegNo() > 31)) {
      found = true;
    }
  });
  return found;
}

// Mirrors `sched.c:1382` + `config/mips/mips.md:153-167`: returns true iff `pn`
// is a recognized non-control, non-call, non-memory unit-latency GPR ALU/move
// instruction (`ResultReadyCost == 1`, `UnitOf.issue == 0`, `UnitOf.unit < 0`).
bool IsUnitLatencyGprAlu(const RtlPatternAndNotes& pn, const MachineModel& mm) {
  if (!mm.IsRecognized(pn) || IsEpilogueOrControlTopExpr(pn.pattern)) {
    return false;
  }
  const InsnType type = mm.TypeOf(pn, Phase::kSched2);
  if (type == InsnType::kCall || type == InsnType::kBranch || type == InsnType::kJump ||
      type == InsnType::kLoad || type == InsnType::kStore || type == InsnType::kUnknown) {
    return false;
  }
  const UnitUse u = mm.UnitOf(type, mm.AttrModeOf(pn));
  return u.unit < 0 && u.issue == 0 && mm.ResultReadyCost(pn, Phase::kSched2) == 1 &&
         !ExprHasNonGprHardReg(pn.pattern);
}

// Mirrors `sched.c:1488, 2428` + `config/mips/mips.md:153-167`: returns true
// iff `pn` is a unit-latency GPR ALU/move or a memory store (`ready == 1`,
// `issue == 0`).
bool IsUnitLatencyAluOrStore(const RtlPatternAndNotes& pn, const MachineModel& mm) {
  if (IsUnitLatencyGprAlu(pn, mm)) {
    return true;
  }
  if (!mm.IsRecognized(pn) || IsEpilogueOrControlTopExpr(pn.pattern)) {
    return false;
  }
  const InsnType type = mm.TypeOf(pn, Phase::kSched2);
  if (type != InsnType::kStore) {
    return false;
  }
  const UnitUse u = mm.UnitOf(type, mm.AttrModeOf(pn));
  return u.issue == 0 && mm.ResultReadyCost(pn, Phase::kSched2) == 1;
}

bool IsFpArithInsn(const RtlPatternAndNotes& pn, const MachineModel& mm) {
  const InsnType type = mm.TypeOf(pn, Phase::kSched2);
  return type == InsnType::kFadd || type == InsnType::kFmul || type == InsnType::kFmadd ||
         type == InsnType::kFdiv || type == InsnType::kFsqrt;
}

bool IsMemLoadOrStoreInsn(const RtlPatternAndNotes& pn, const MachineModel& mm) {
  const InsnType type = mm.TypeOf(pn, Phase::kSched2);
  return type == InsnType::kLoad || type == InsnType::kStore || ExprHasMem(pn.pattern);
}

void MarkHardRegSpan(int regno, RtlMachineMode mode, const MachineModel& mm, HardRegSet* mask) {
  if (regno <= 0 || regno >= kFirstPseudoRegister) {
    return;
  }
  const int nregs = std::max(1, mm.HardRegNRegs(regno, mode));
  for (int k = 0; k < nregs && regno + k < kFirstPseudoRegister; ++k) {
    mask->SetBit(regno + k);
  }
}

void CollectReadRegsInSubtree(const RtlExpr& expr, const MachineModel& mm, HardRegSet* read_regs) {
  expr.Visit([&](const RtlExpr& node) {
    if (node.op == RtlOp::kReg && !node.IsArgPointerReg()) {
      MarkHardRegSpan(node.RegNo(), node.mode, mm, read_regs);
    }
  });
}

struct InsnHardRegAccess {
  bool valid = false;
  bool is_call = false;
  HardRegSet pat_read_regs;
  HardRegSet read_regs;
  HardRegSet written_regs;
};

// Collects exact hard-register read/write bitsets for `pn` using
// `MachineModel::HardRegNRegs` (`config/mips/mips.h:1255-1258`) and
// `CALL_USED_REGISTERS` (`config/mips/mips.h:1203-1209`).
InsnHardRegAccess CollectInsnHardRegAccess(const RtlPatternAndNotes& pn, const MachineModel& mm,
                                           const HardRegSet& call_used) {
  InsnHardRegAccess acc;
  const RtlExpr& expr = pn.pattern;
  if (expr.op == RtlOp::kNote || expr.op == RtlOp::kAddrVec || expr.op == RtlOp::kAddrDiffVec ||
      expr.op == RtlOp::kSequence) {
    return acc;
  }
  acc.valid = true;
  acc.is_call = ContainsCallInExpr(expr);

  auto record_element = [&](const RtlExpr& elem) {
    if (elem.IsSet()) {
      const RtlExpr& dst = elem.SetDest();
      const int dreg = TrueRegnum(dst);
      if ((dst.op == RtlOp::kReg || dst.op == RtlOp::kSubreg) && dreg >= 0) {
        MarkHardRegSpan(dreg, dst.mode, mm, &acc.written_regs);
      } else {
        CollectReadRegsInSubtree(dst, mm, &acc.pat_read_regs);
      }
      CollectReadRegsInSubtree(elem.SetSrc(), mm, &acc.pat_read_regs);
    } else if (elem.op == RtlOp::kClobber && !elem.children.empty()) {
      const RtlExpr& dst = elem.children[0];
      const int dreg = TrueRegnum(dst);
      if ((dst.op == RtlOp::kReg || dst.op == RtlOp::kSubreg) && dreg >= 0) {
        MarkHardRegSpan(dreg, dst.mode, mm, &acc.written_regs);
      } else {
        CollectReadRegsInSubtree(dst, mm, &acc.pat_read_regs);
      }
    } else {
      CollectReadRegsInSubtree(elem, mm, &acc.pat_read_regs);
    }
  };

  if (expr.op == RtlOp::kParallel) {
    for (const RtlExpr& child : expr.children) {
      record_element(child);
    }
  } else {
    record_element(expr);
  }
  acc.read_regs = acc.pat_read_regs;
  for (const RtlRegNote& note : pn.reg_notes) {
    if (note.kind == RtlMachineMode::kRegDead && note.datum.IsHardReg()) {
      MarkHardRegSpan(note.datum.RegNo(), note.datum.mode, mm, &acc.read_regs);
    }
  }
  if (acc.is_call) {
    acc.written_regs.Ior(call_used);
  }
  return acc;
}

bool HardRegSetsIntersect(const HardRegSet& a, const HardRegSet& b) {
  return ((a.lo & b.lo) != 0) || ((a.hi & b.hi) != 0);
}

bool HardRegSetIntersectsSpan(const HardRegSet& mask, int base, int span) {
  for (int w = 0; w < span; ++w) {
    if (mask.TestBit(base + w)) {
      return true;
    }
  }
  return false;
}

Insn MakeSchedInsn(RtlPatternAndNotes pn, const RtlInsn* rinsn, int luid) {
  if (rinsn != nullptr && rinsn->has_explicit_call_fusage && !pn.has_explicit_call_fusage) {
    pn.has_explicit_call_fusage = true;
    pn.call_fusage = rinsn->call_fusage;
  }
  Insn insn;
  insn.kind = sched_model::detail::ClassifyInsnKind(pn.pattern);
  insn.luid = luid;
  insn.pn = std::move(pn);
  return insn;
}

absl::btree_set<int> BuildBlockLiveAtEnd(const RtlControlFlowGraph& cfg, size_t block_idx) {
  absl::btree_set<int> live_at_end;
  if (block_idx >= cfg.rpo_blocks.size()) {
    return live_at_end;
  }
  for (size_t succ : cfg.rpo_blocks[block_idx].successors) {
    const auto it = cfg.sideband.basic_block_live_at_start.find(static_cast<int>(succ));
    if (it != cfg.sideband.basic_block_live_at_start.end()) {
      for (int r : it->second) {
        live_at_end.insert(r);
      }
    }
  }
  return live_at_end;
}

bool HasDirectDepEdge(const DepGraph& graph, int earlier, int later) {
  if (earlier < 0 || later < 0 || static_cast<size_t>(later) >= graph.log_links.size()) {
    return false;
  }
  for (const Link& l : graph.log_links[static_cast<size_t>(later)]) {
    if (l.target == earlier) {
      return true;
    }
  }
  return false;
}

// Returns true iff there is a directed dependence path `earlier ->* later` in
// `graph.log_links` (`sched.c:1658-2271`).
bool HasDepPath(const DepGraph& graph, int earlier, int later) {
  if (earlier < 0 || later <= earlier || static_cast<size_t>(later) >= graph.log_links.size()) {
    return false;
  }
  std::vector<bool> visited(static_cast<size_t>(later + 1), false);
  std::vector<int> worklist = {later};
  visited[static_cast<size_t>(later)] = true;
  while (!worklist.empty()) {
    const int cur = worklist.back();
    worklist.pop_back();
    for (const Link& l : graph.log_links[static_cast<size_t>(cur)]) {
      if (l.target == earlier) {
        return true;
      }
      if (l.target > earlier && l.target <= later && !visited[static_cast<size_t>(l.target)]) {
        visited[static_cast<size_t>(l.target)] = true;
        worklist.push_back(l.target);
      }
    }
  }
  return false;
}

// Builds the trial `sched_model::Insn` sequence for `pred_blk` with
// `shared_parsed[0..prefix_len-1]` appended ahead of any trailing unconditional
// jump, and checks `sched_model::IsAchievable(..., Phase::kSched2, ...)`
// (`sched.c:2373-2703`).
bool IsExpandedPredSched2Achievable(const RtlBasicBlock& pred_blk,
                                    absl::Span<const RtlPatternAndNotes> shared_parsed,
                                    absl::Span<const RtlInsn> shared_rtl_insns, size_t prefix_len,
                                    const RegFacts& facts, const MachineModel& mm,
                                    const absl::btree_set<int>& live_at_end) {
  std::vector<Insn> trial;
  trial.reserve(pred_blk.instructions.size() + prefix_len);
  std::optional<Insn> trailing_jump;
  for (size_t i = 0; i < pred_blk.instructions.size(); ++i) {
    auto parsed = ParsePatternAndNotes(pred_blk.instructions[i]);
    if (!parsed.ok()) {
      return false;
    }
    if (parsed->pattern.op == RtlOp::kNote) {
      continue;
    }
    const RtlInsn* rinsn = (i < pred_blk.rtl_insns.size()) ? &pred_blk.rtl_insns[i] : nullptr;
    if (i + 1 == pred_blk.instructions.size() && IsSimpleUncondJumpExpr(parsed->pattern)) {
      trailing_jump = MakeSchedInsn(std::move(*parsed), rinsn, 0);
      continue;
    }
    trial.push_back(MakeSchedInsn(std::move(*parsed), rinsn, static_cast<int>(trial.size())));
  }
  for (size_t k = 0; k < prefix_len; ++k) {
    const RtlInsn* rinsn = (k < shared_rtl_insns.size()) ? &shared_rtl_insns[k] : nullptr;
    trial.push_back(MakeSchedInsn(shared_parsed[k], rinsn, static_cast<int>(trial.size())));
  }
  if (trailing_jump.has_value()) {
    trailing_jump->luid = static_cast<int>(trial.size());
    trial.push_back(std::move(*trailing_jump));
  }
  if (trial.size() <= 1) {
    return true;
  }
  return sched_model::IsAchievable(trial, facts, mm, Phase::kSched2, live_at_end);
}

// ============================================================================
// 1. Consumed `REG_DEAD` Note Restoration (`jump.c:427-463`,
//    `flow.c:1599-1604`, `reload1.c:6487-6493`, `sched.c:2872-2905`).
// ============================================================================

struct LabelFreeRunInsn {
  size_t b = 0;
  size_t i = 0;
  RtlPatternAndNotes parsed;
  InsnHardRegAccess access;
  std::vector<int> original_dead_regnos;
  std::vector<RtlRegNote> original_dead_notes;
  std::vector<int> call_arg_dead_regnos;
  bool has_explicit_call_fusage = false;
  bool preceded_by_loop_end_note = false;
  bool from_uncross_jump_tail = false;
  bool modified = false;
};

// Flattens a contiguous `CODE_LABEL`-free run `[run_start_b, run_end_b)` matching
// `jump.c:452-454` (`prev_nonnote_insn` up to `CODE_LABEL`), recording explicit
// `REG_DEAD` notes and `CALL_INSN` argument deaths (`flow.c:1599-1604`).
std::vector<LabelFreeRunInsn> BuildLabelFreeInsnRun(
    const RtlControlFlowGraph& cfg, size_t run_start_b, size_t run_end_b, const MachineModel& mm,
    const HardRegSet& call_used, absl::Span<const size_t> uncross_copied_start_idx) {
  std::vector<LabelFreeRunInsn> run_insns;
  bool pending_loop_end_note = false;
  for (size_t b = run_start_b; b < run_end_b; ++b) {
    const auto& blk = cfg.rpo_blocks[b];
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      auto parsed = ParsePatternAndNotes(blk.instructions[i]);
      if (!parsed.ok()) {
        continue;
      }
      if (parsed->pattern.op == RtlOp::kNote) {
        const bool is_loop_end =
            (i < blk.rtl_insns.size() &&
             blk.rtl_insns[i].loop_note_kind == RtlLoopNoteKind::kLoopEnd) ||
            ParseRtlLoopNoteKind(parsed->pattern.str_val) == RtlLoopNoteKind::kLoopEnd ||
            std::any_of(parsed->pattern.generic_items.begin(), parsed->pattern.generic_items.end(),
                        [](const auto& item) {
                          return ParseRtlLoopNoteKind(item.text) == RtlLoopNoteKind::kLoopEnd;
                        });
        if (is_loop_end) {
          pending_loop_end_note = true;
        }
        continue;
      }
      LabelFreeRunInsn entry;
      entry.b = b;
      entry.i = i;
      entry.access = CollectInsnHardRegAccess(*parsed, mm, call_used);
      entry.parsed = std::move(*parsed);
      entry.preceded_by_loop_end_note = pending_loop_end_note;
      entry.from_uncross_jump_tail =
          (b < uncross_copied_start_idx.size() && i >= uncross_copied_start_idx[b]);
      pending_loop_end_note = false;
      for (const RtlRegNote& note : entry.parsed.reg_notes) {
        if (note.kind == RtlMachineMode::kRegDead && note.datum.op == RtlOp::kReg) {
          entry.original_dead_regnos.push_back(note.datum.RegNo());
          entry.original_dead_notes.push_back(note);
        }
      }
      if (entry.access.is_call && i < blk.rtl_insns.size() &&
          blk.rtl_insns[i].has_explicit_call_fusage) {
        // Mirrors `flow.c:1593-1604` (`propagate_block`): when explicit
        // `CALL_INSN_FUNCTION_USAGE` is recorded, only those `USE` hard
        // registers receive `REG_DEAD` notes on the `CALL_INSN`.
        entry.has_explicit_call_fusage = true;
        for (const RtlExpr& fu : blk.rtl_insns[i].call_fusage) {
          if (fu.op == RtlOp::kUse && !fu.children.empty() && fu.children[0].op == RtlOp::kReg &&
              !fu.children[0].IsArgPointerReg()) {
            const int arg_regno = fu.children[0].RegNo();
            const int arg_nregs = std::max(1, mm.HardRegNRegs(arg_regno, fu.children[0].mode));
            for (int w = 0; w < arg_nregs; ++w) {
              if (IsMipsO32CallArgReg(arg_regno + w)) {
                entry.call_arg_dead_regnos.push_back(arg_regno + w);
              }
            }
          }
        }
      }
      run_insns.push_back(std::move(entry));
    }
  }
  for (size_t idx = 0; idx < run_insns.size(); ++idx) {
    if (!run_insns[idx].access.is_call || run_insns[idx].has_explicit_call_fusage) {
      continue;
    }
    for (size_t prev = idx; prev > 0;) {
      --prev;
      const RtlExpr& prev_expr = run_insns[prev].parsed.pattern;
      if (run_insns[prev].access.is_call || IsAnyJumpOrReturnTopExpr(prev_expr)) {
        break;
      }
      if (IsNormalNonJumpNonCallInsn(prev_expr) && prev_expr.IsSet() &&
          prev_expr.SetDest().op == RtlOp::kReg && !prev_expr.SetDest().IsArgPointerReg()) {
        const int dst_regno = prev_expr.SetDest().RegNo();
        const int dst_nregs = std::max(1, mm.HardRegNRegs(dst_regno, prev_expr.SetDest().mode));
        for (int w = 0; w < dst_nregs; ++w) {
          if (!IsMipsO32CallArgReg(dst_regno + w)) {
            continue;
          }
          if (std::find(run_insns[idx].call_arg_dead_regnos.begin(),
                        run_insns[idx].call_arg_dead_regnos.end(),
                        dst_regno + w) == run_insns[idx].call_arg_dead_regnos.end()) {
            run_insns[idx].call_arg_dead_regnos.push_back(dst_regno + w);
          }
        }
      }
    }
  }
  return run_insns;
}

// Mirrors `sched.c:2872-2905, 2955-2985` (`attach_deaths` /
// `attach_deaths_insn`): restores a consumed `REG_DEAD` note onto `target`,
// placing it after `REG_EQUIV`/`REG_EQUAL`, ahead of `REG_UNUSED`, and in
// left-to-right operand read order (`SET_DEST` `MEM` addresses first, then
// `SET_SRC` / `PARALLEL` operands).
void InsertRestoredRegDeadInOperandOrder(LabelFreeRunInsn* target, int dreg,
                                         const RtlExpr& restore_reg, const MachineModel& mm,
                                         bool is_earlyclobber, bool skip_if_mem_dead,
                                         bool record_as_original) {
  const int restore_base = restore_reg.IsHardReg() ? restore_reg.RegNo() : dreg;
  const int restore_nregs =
      restore_reg.IsHardReg() ? std::max(1, mm.HardRegNRegs(restore_base, restore_reg.mode)) : 1;
  const bool already_has_dead =
      std::any_of(target->parsed.reg_notes.begin(), target->parsed.reg_notes.end(),
                  [dreg, restore_base, restore_nregs, skip_if_mem_dead, &mm](const RtlRegNote& n) {
                    if (n.kind != RtlMachineMode::kRegDead) {
                      return false;
                    }
                    if (skip_if_mem_dead && n.datum.op == RtlOp::kMem) {
                      return true;
                    }
                    if (n.datum.op == RtlOp::kReg) {
                      const int nr = n.datum.RegNo();
                      const int nregs = std::max(1, mm.HardRegNRegs(nr, n.datum.mode));
                      return (dreg >= nr && dreg < nr + nregs) ||
                             (nr < restore_base + restore_nregs && restore_base < nr + nregs);
                    }
                    return false;
                  });
  if (already_has_dead) {
    return;
  }

  std::vector<int> read_order;
  auto collect_reads = [&](auto&& self, const RtlExpr& x, bool is_dest) -> void {
    switch (x.op) {
      case RtlOp::kReg:
        if (!is_dest && !x.IsArgPointerReg()) {
          if (std::find(read_order.begin(), read_order.end(), x.RegNo()) == read_order.end()) {
            read_order.push_back(x.RegNo());
          }
        }
        return;
      case RtlOp::kMem:
        for (const RtlExpr& ch : x.children) {
          self(self, ch, /*is_dest=*/false);
        }
        return;
      case RtlOp::kSubreg:
      case RtlOp::kStrictLowPart:
        if (!x.children.empty()) {
          self(self, x.children[0], is_dest);
        }
        return;
      default:
        for (const RtlExpr& ch : x.children) {
          self(self, ch, /*is_dest=*/false);
        }
        return;
    }
  };
  const RtlExpr& pat = target->parsed.pattern;
  if (pat.IsSet() && pat.children.size() == 2) {
    collect_reads(collect_reads, pat.SetDest(), /*is_dest=*/true);
    collect_reads(collect_reads, pat.SetSrc(), /*is_dest=*/false);
  } else if (pat.IsParallel()) {
    for (const RtlExpr& ch : pat.children) {
      if (ch.IsSet() && ch.children.size() == 2) {
        collect_reads(collect_reads, ch.SetDest(), /*is_dest=*/true);
        collect_reads(collect_reads, ch.SetSrc(), /*is_dest=*/false);
      } else if (ch.op != RtlOp::kClobber) {
        collect_reads(collect_reads, ch, /*is_dest=*/false);
      }
    }
  } else {
    collect_reads(collect_reads, pat, /*is_dest=*/false);
  }
  auto rank_regno = [&](int r) -> size_t {
    const auto it = std::find(read_order.begin(), read_order.end(), r);
    return it == read_order.end() ? read_order.size()
                                  : static_cast<size_t>(it - read_order.begin());
  };

  RtlRegNote restored_note;
  restored_note.kind = RtlMachineMode::kRegDead;
  restored_note.list_op = RtlOp::kExprList;
  restored_note.datum = restore_reg;

  auto insert_pos = target->parsed.reg_notes.begin();
  while (insert_pos != target->parsed.reg_notes.end() &&
         (insert_pos->kind == RtlMachineMode::kRegEquiv ||
          insert_pos->kind == RtlMachineMode::kRegEqual)) {
    ++insert_pos;
  }
  if (is_earlyclobber) {
    const RtlExpr& rhs = target->parsed.pattern.children[0].SetSrc();
    if (!rhs.children[0].ContainsReg(dreg)) {
      while (insert_pos != target->parsed.reg_notes.end() &&
             insert_pos->kind == RtlMachineMode::kRegDead) {
        ++insert_pos;
      }
    }
  } else {
    const size_t new_rank = rank_regno(restore_base);
    while (insert_pos != target->parsed.reg_notes.end() &&
           insert_pos->kind == RtlMachineMode::kRegDead) {
      if (insert_pos->datum.op == RtlOp::kReg && rank_regno(insert_pos->datum.RegNo()) > new_rank) {
        break;
      }
      ++insert_pos;
    }
  }
  target->parsed.reg_notes.insert(insert_pos, restored_note);
  if (record_as_original) {
    target->original_dead_regnos.push_back(restore_base);
    target->original_dead_notes.push_back(std::move(restored_note));
  }
  target->modified = true;
}

// Mirrors `flow.c:62-66, 1599-1614`: computes exact hard-register liveness
// immediately after `run_insns[run_pos]` using precomputed
// `basic_block_live_at_start` and intra-block backward transfer.
bool IsRegSpanLiveAfterRunInsn(const RtlControlFlowGraph& cfg,
                               const std::vector<LabelFreeRunInsn>& run_insns, size_t run_pos,
                               int base_reg, int nregs, const HardRegSet& call_used) {
  const size_t b = run_insns[run_pos].b;
  HardRegSet live;
  for (size_t succ : cfg.rpo_blocks[b].successors) {
    if (const auto it = cfg.sideband.basic_block_live_at_start.find(succ);
        it != cfg.sideband.basic_block_live_at_start.end()) {
      for (int r : it->second) {
        live.SetBit(r);
      }
    }
  }
  size_t blk_end = run_pos + 1;
  while (blk_end < run_insns.size() && run_insns[blk_end].b == b) {
    ++blk_end;
  }
  for (size_t k = blk_end; k > run_pos + 1;) {
    --k;
    const LabelFreeRunInsn& e = run_insns[k];
    live.lo &= ~e.access.written_regs.lo;
    live.hi &= ~e.access.written_regs.hi;
    if (e.access.is_call) {
      live.lo &= ~call_used.lo;
      live.hi &= ~call_used.hi;
      for (int arg_r : e.call_arg_dead_regnos) {
        live.SetBit(arg_r);
      }
    }
    live.Ior(e.access.read_regs);
  }
  for (int k = 0; k < nregs; ++k) {
    if (live.TestBit(base_reg + k)) {
      return true;
    }
  }
  return false;
}

// Finds the first hard-register operand reading `dreg` in `pat` (visiting
// `SET_DEST` `MEM` addresses first, then `SET_SRC` / non-`CLOBBER` operands).
bool FindReadHardRegCovering(const RtlExpr& pat, int dreg, const MachineModel& mm,
                             RtlExpr* out_reg) {
  bool found = false;
  auto visit = [&](auto&& self, const RtlExpr& x, bool is_dest) -> void {
    if (found) {
      return;
    }
    switch (x.op) {
      case RtlOp::kReg:
        if (!is_dest && !x.IsArgPointerReg()) {
          const int nr = x.RegNo();
          const int nregs = std::max(1, mm.HardRegNRegs(nr, x.mode));
          if (dreg >= nr && dreg < nr + nregs) {
            *out_reg = x;
            found = true;
          }
        }
        return;
      case RtlOp::kMem:
        for (const RtlExpr& ch : x.children) {
          self(self, ch, /*is_dest=*/false);
        }
        return;
      case RtlOp::kSubreg:
      case RtlOp::kStrictLowPart:
        if (!x.children.empty()) {
          self(self, x.children[0], is_dest);
        }
        return;
      default:
        for (const RtlExpr& ch : x.children) {
          self(self, ch, /*is_dest=*/false);
        }
        return;
    }
  };
  if (pat.IsSet() && pat.children.size() == 2) {
    visit(visit, pat.SetDest(), /*is_dest=*/true);
    visit(visit, pat.SetSrc(), /*is_dest=*/false);
  } else if (pat.IsParallel()) {
    for (const RtlExpr& ch : pat.children) {
      if (ch.IsSet() && ch.children.size() == 2) {
        visit(visit, ch.SetDest(), /*is_dest=*/true);
        visit(visit, ch.SetSrc(), /*is_dest=*/false);
      } else if (ch.op != RtlOp::kClobber) {
        visit(visit, ch, /*is_dest=*/false);
      }
    }
  } else {
    visit(visit, pat, /*is_dest=*/false);
  }
  return found;
}

bool IsBlockMoveParallelClobberingReg(const RtlExpr& ppat, int dreg) {
  if (!ppat.IsParallel() || ppat.children.empty() || !ppat.children[0].IsSet() ||
      ppat.children[0].children.size() != 2 || ppat.children[0].SetDest().op != RtlOp::kMem ||
      ppat.children[0].SetDest().mode != RtlMachineMode::kBlk ||
      ppat.children[0].SetSrc().op != RtlOp::kMem ||
      ppat.children[0].SetSrc().mode != RtlMachineMode::kBlk) {
    return false;
  }
  for (size_t i = 1; i < ppat.children.size(); ++i) {
    if (ppat.children[i].op == RtlOp::kClobber && ppat.children[i].children.size() == 1 &&
        ppat.children[i].children[0].IsHardReg() && ppat.children[i].children[0].RegNo() == dreg) {
      return true;
    }
  }
  return false;
}

// Mirrors `flow.c:2504-2534` (`mark_used_regs` / `dead_or_set_p`),
// `local-alloc.c:1211-1300`, `reload1.c:2309-2326` (`alter_reg`), and
// `jump.c:452-458` (`remove_death`): in a multi-`SET` `PARALLEL` (e.g.,
// `divmodsi4` / `udivmodsi4`), a dying input pseudo `P_in` and an unused
// output pseudo `P_out` can share the same hard register `dreg`, so `flow`
// emits BOTH `(REG_DEAD dreg)` and `(REG_UNUSED dreg)` on the `PARALLEL`.
// When `jump2` strips `(REG_DEAD dreg)` on a subsequent move overwriting
// `dreg`, `(REG_UNUSED dreg)` remains and proves every write overlapping
// `dreg` in this multi-`SET` `PARALLEL` is an unused output rather than a
// live RMW definition.
bool IsMultiSetParallelWithUnusedWriteCoveringReg(const RtlPatternAndNotes& pn, int dreg,
                                                  const MachineModel& mm) {
  const RtlExpr& ppat = pn.pattern;
  if (!ppat.IsParallel() || ppat.children.size() < 2) {
    return false;
  }
  absl::btree_set<int> unused_regs;
  for (const RtlRegNote& note : pn.reg_notes) {
    if (note.kind == RtlMachineMode::kRegUnused && note.datum.IsHardReg()) {
      const int nr = note.datum.RegNo();
      const int nregs = std::max(1, mm.HardRegNRegs(nr, note.datum.mode));
      for (int w = 0; w < nregs; ++w) {
        unused_regs.insert(nr + w);
      }
    }
  }
  if (unused_regs.empty()) {
    return false;
  }
  int set_count = 0;
  bool writes_dreg_via_set = false;
  for (const RtlExpr& elem : ppat.children) {
    if (elem.op == RtlOp::kClobber && elem.children.size() == 1) {
      const RtlExpr& clob = (elem.children[0].IsSubreg() && !elem.children[0].children.empty())
                                ? elem.children[0].children[0]
                                : elem.children[0];
      if (clob.IsHardReg()) {
        const int cr = clob.RegNo();
        const int cnregs = std::max(1, mm.HardRegNRegs(cr, clob.mode));
        if (dreg >= cr && dreg < cr + cnregs) {
          return false;
        }
      }
      continue;
    }
    if (!elem.IsSet() || elem.children.size() != 2) {
      continue;
    }
    ++set_count;
    const RtlExpr& dst = (elem.SetDest().IsSubreg() && !elem.SetDest().children.empty())
                             ? elem.SetDest().children[0]
                             : elem.SetDest();
    if (!dst.IsHardReg()) {
      continue;
    }
    const int wr = dst.RegNo();
    const int wnregs = std::max(1, mm.HardRegNRegs(wr, dst.mode));
    if (dreg >= wr && dreg < wr + wnregs) {
      writes_dreg_via_set = true;
      for (int w = 0; w < wnregs; ++w) {
        if (!unused_regs.contains(wr + w)) {
          return false;
        }
      }
    }
  }
  return set_count >= 2 && writes_dreg_via_set;
}

// Mirrors `reload1.c:6487-6493` (`emit_reload_insns`): matches a 32-bit
// earlyclobber `DImode` GPR `PARALLEL` whose output reload move is `(set dreg sreg)`.
bool TryMatchEarlyclobberDiProducer(const RtlExpr& ppat, int dreg, int sreg, RtlExpr* out_reg) {
  if (ppat.op != RtlOp::kParallel || ppat.children.size() != 2 || !ppat.children[0].IsSet() ||
      ppat.children[0].children.size() != 2 || ppat.children[1].op != RtlOp::kClobber ||
      ppat.children[1].children.size() != 1 || !ppat.children[0].SetDest().IsHardReg() ||
      ppat.children[0].SetDest().flags.integrated ||
      ppat.children[0].SetDest().mode != RtlMachineMode::kDi ||
      ppat.children[0].SetDest().RegNo() != sreg || !ppat.children[1].children[0].IsHardReg()) {
    return false;
  }
  const int clob_hr = ppat.children[1].children[0].RegNo();
  const RtlExpr& rhs = ppat.children[0].SetSrc();
  const bool is_ec_op =
      rhs.children.size() == 2 &&
      (rhs.op == RtlOp::kPlus ||
       ((rhs.op == RtlOp::kAshift || rhs.op == RtlOp::kAshiftrt || rhs.op == RtlOp::kLshiftrt) &&
        rhs.children[1].IsHardReg()));
  if (!is_ec_op || (clob_hr >= dreg && clob_hr < dreg + 2)) {
    return false;
  }
  bool found_exact = false;
  rhs.Visit([&](const RtlExpr& node) {
    if (!found_exact && node.op == RtlOp::kReg && !node.IsArgPointerReg() &&
        node.mode == RtlMachineMode::kDi && node.RegNo() == dreg) {
      *out_reg = node;
      found_exact = true;
    }
  });
  const bool lhs_is_dreg = rhs.op == RtlOp::kPlus && rhs.children[0].IsHardReg() &&
                           rhs.children[0].mode == RtlMachineMode::kDi &&
                           rhs.children[0].RegNo() == dreg;
  return found_exact && (rhs.op != RtlOp::kPlus || !lhs_is_dreg);
}

struct SurvivingRegDeadSplit {
  size_t pred_b = 0;
  size_t pred_i = 0;
  size_t move_b = 0;
  size_t move_i = 0;
};

// Mirrors `reload1.c:5641-6639` (`emit_reload_insns`): returns true when
// `insns[read_idx]` is a `reload`-synthesized cross-bank FPR->GPR output
// reload `(set (reg:SF|DF gpr) (reg:SF|DF fpr))` (`fpr` in `32..63`) directly
// reading a non-copy FP producer of `fpr`, which never carried `REG_DEAD fpr`
// in `.10.sched2`.
bool IsCrossBankFprOutputReloadMove(const std::vector<LabelFreeRunInsn>& insns, size_t read_idx,
                                    int dreg) {
  const RtlExpr& rpat = insns[read_idx].parsed.pattern;
  if (!IsNormalNonJumpNonCallInsn(rpat) || !rpat.IsSet() || rpat.children.size() != 2 ||
      !rpat.SetDest().IsHardReg() || rpat.SetDest().flags.integrated ||
      !rpat.SetSrc().IsHardReg() || rpat.SetDest().mode != rpat.SetSrc().mode ||
      (rpat.SetDest().mode != RtlMachineMode::kSf && rpat.SetDest().mode != RtlMachineMode::kDf)) {
    return false;
  }
  const int gpr = rpat.SetDest().RegNo();
  const int fpr = rpat.SetSrc().RegNo();
  if (gpr < 2 || gpr >= 32 || fpr < 32 || fpr >= 64 || fpr != dreg) {
    return false;
  }
  for (size_t k = read_idx; k > 0;) {
    --k;
    if (insns[k].b != insns[read_idx].b || insns[k].access.is_call ||
        IsAnyJumpOrReturnTopExpr(insns[k].parsed.pattern)) {
      return false;
    }
    if (insns[k].access.written_regs.TestBit(fpr)) {
      const RtlExpr& ppat = insns[k].parsed.pattern;
      return IsNormalNonJumpNonCallInsn(ppat) && ppat.IsSet() && ppat.children.size() == 2 &&
             ppat.SetDest().IsHardReg() && ppat.SetDest().RegNo() == fpr &&
             !ppat.SetSrc().IsHardReg() && ppat.SetSrc().op != RtlOp::kMem &&
             ppat.SetSrc().op != RtlOp::kConstDouble;
    }
  }
  return false;
}

enum class CrossBankReloadScratchKind {
  kNone,
  kMove,
  kConstDouble,
};

// Mirrors `reload1.c:3445-3506` (`spill_hard_reg`), `reload1.c:5641-6639`
// (`emit_reload_insns`), and `sched.c:2083-2093`: classifies whether `dreg`
// read at `insns[read_idx]` was defined earlier in the same basic block by:
//   (1) a `reload`-synthesized cross-bank input reload move — GPR -> FPR
//       (`mtc1`, `fpr` in `32..63`) feeding a non-move/non-store FP consumer,
//       or `hi`/`lo` -> GPR (`mfhi`/`mflo`, `src` in `{64, 65}`) — with no
//       `REG_DEAD src` or `REG_EQUIV`/`REG_EQUAL` on the move (`kMove`); or
//   (2) a local `(set (reg:SF|DF fpr) (const_double ...))` (`fpr` in `32..63`,
//       no `REG_EQUIV`/`REG_EQUAL`) feeding a non-move/non-store FP consumer
//       when `fpr` is proven to be a reload spill register in the same block
//       via a cross-bank `mtc1`/`mfc1` reload with a callee-saved GPR
//       (`kConstDouble`).
// Such reload scratch registers never carried `REG_DEAD dreg` on their
// consumer in `.10.sched2`.
CrossBankReloadScratchKind ClassifyCrossBankReloadInputScratchDef(
    const RtlControlFlowGraph& cfg, const std::vector<LabelFreeRunInsn>& insns, size_t read_idx,
    int dreg, const MachineModel& mm, const HardRegSet& call_used) {
  const RtlExpr& rpat = insns[read_idx].parsed.pattern;
  const bool read_is_plain_move_or_store =
      IsNormalNonJumpNonCallInsn(rpat) && rpat.IsSet() && rpat.children.size() == 2 &&
      (rpat.SetDest().IsHardReg() || rpat.SetDest().IsMem()) && rpat.SetSrc().IsHardReg();
  for (size_t k = read_idx; k > 0;) {
    --k;
    if (insns[k].b != insns[read_idx].b || insns[k].access.is_call ||
        IsAnyJumpOrReturnTopExpr(insns[k].parsed.pattern)) {
      return CrossBankReloadScratchKind::kNone;
    }
    if (!insns[k].access.written_regs.TestBit(dreg)) {
      continue;
    }
    const RtlExpr& dpat = insns[k].parsed.pattern;
    if (!IsNormalNonJumpNonCallInsn(dpat) || !dpat.IsSet() || dpat.children.size() != 2 ||
        !dpat.SetDest().IsHardReg() || dpat.SetDest().flags.integrated) {
      return CrossBankReloadScratchKind::kNone;
    }
    const int dst = dpat.SetDest().RegNo();
    const RtlMachineMode mode = dpat.SetDest().mode;
    if (!read_is_plain_move_or_store && dpat.SetSrc().op == RtlOp::kConstDouble &&
        (mode == RtlMachineMode::kSf || mode == RtlMachineMode::kDf) && dst >= 32 && dst < 64) {
      for (const RtlRegNote& n : insns[k].parsed.reg_notes) {
        if (n.kind == RtlMachineMode::kRegEquiv || n.kind == RtlMachineMode::kRegEqual) {
          return CrossBankReloadScratchKind::kNone;
        }
      }
      const int dst_nregs = std::max(1, mm.HardRegNRegs(dst, mode));
      for (const LabelFreeRunInsn& other : insns) {
        if (other.b != insns[read_idx].b) {
          continue;
        }
        const RtlExpr& opat = other.parsed.pattern;
        if (!IsNormalNonJumpNonCallInsn(opat) || !opat.IsSet() || opat.children.size() != 2 ||
            !opat.SetDest().IsHardReg() || !opat.SetSrc().IsHardReg() ||
            opat.SetDest().mode != opat.SetSrc().mode ||
            (opat.SetDest().mode != RtlMachineMode::kSf &&
             opat.SetDest().mode != RtlMachineMode::kDf)) {
          continue;
        }
        const int od = opat.SetDest().RegNo();
        const int os = opat.SetSrc().RegNo();
        const int onregs = std::max(1, mm.HardRegNRegs(od >= 32 ? od : os, opat.SetDest().mode));
        const bool is_callee_saved_mtc1 = od >= 32 && od < 64 &&
                                          ((os >= 16 && os <= 23) || os == 30) &&
                                          od < dst + dst_nregs && dst < od + onregs;
        const bool is_callee_saved_mfc1 = os >= 32 && os < 64 &&
                                          ((od >= 16 && od <= 23) || od == 30) &&
                                          os < dst + dst_nregs && dst < os + onregs;
        if (is_callee_saved_mtc1 || is_callee_saved_mfc1) {
          return CrossBankReloadScratchKind::kConstDouble;
        }
      }
      return CrossBankReloadScratchKind::kNone;
    }
    if (!dpat.SetSrc().IsHardReg() || dpat.SetSrc().IsArgPointerReg() ||
        dpat.SetDest().mode != dpat.SetSrc().mode) {
      return CrossBankReloadScratchKind::kNone;
    }
    const int src = dpat.SetSrc().RegNo();
    // Mirrors `reload1.c:1611-1890, 3606-3712, 5641-6130`: any `FP_REGS`
    // register (`32..63`, including spilled callee-saved FPRs) can serve as a
    // cross-bank GPR->FPR (`mtc1`) input reload scratch register.
    const bool is_mtc1_reload = !read_is_plain_move_or_store &&
                                (mode == RtlMachineMode::kSf || mode == RtlMachineMode::kDf) &&
                                dst >= 32 && dst < 64 && src >= 2 && src < 32;
    const bool is_mfhilo_reload = (mode == RtlMachineMode::kSi || mode == RtlMachineMode::kDi) &&
                                  dst >= 2 && dst < 32 && (src == 64 || src == 65);
    if (!is_mtc1_reload && !is_mfhilo_reload) {
      return CrossBankReloadScratchKind::kNone;
    }
    for (const RtlRegNote& n : insns[k].parsed.reg_notes) {
      if (n.kind == RtlMachineMode::kRegEquiv || n.kind == RtlMachineMode::kRegEqual) {
        return CrossBankReloadScratchKind::kNone;
      }
      if (n.kind == RtlMachineMode::kRegDead && n.datum.IsHardReg() && n.datum.RegNo() == src) {
        return CrossBankReloadScratchKind::kNone;
      }
    }
    // Mirrors `reload1.c:6102-6130, 6237-6493`: distinguish an `mfhi`/`mflo`
    // output reload of a GPR-allocated pseudo (whose consumer `insns[read_idx]`
    // DID carry `REG_DEAD dst` before `jump2` stripped it) from a cross-bank
    // input reload scratch of a `HI_REG`/`LO_REG`-allocated (or spilled) pseudo.
    // On MIPS (`!PRESERVE_DEATH_INFO_REGNO_P`), an `mfhi`/`mflo` input reload
    // scratch either leaves `REG_DEAD src` (or `REG_DEAD mem`) on `insns[read_idx]`
    // or leaves `src` live past `insns[k]`.
    if (is_mfhilo_reload) {
      const int src_nregs = std::max(1, mm.HardRegNRegs(src, mode));
      bool read_proves_input_reload_scratch =
          IsRegSpanLiveAfterRunInsn(cfg, insns, k, src, src_nregs, call_used);
      if (!read_proves_input_reload_scratch) {
        for (const RtlRegNote& n : insns[read_idx].parsed.reg_notes) {
          if (n.kind != RtlMachineMode::kRegDead) {
            continue;
          }
          if (n.datum.IsMem()) {
            read_proves_input_reload_scratch = true;
            break;
          }
          if (n.datum.IsHardReg() && !n.datum.IsArgPointerReg()) {
            const int nr = n.datum.RegNo();
            const int nregs = std::max(1, mm.HardRegNRegs(nr, n.datum.mode));
            if (nr < src + src_nregs && src < nr + nregs) {
              read_proves_input_reload_scratch = true;
              break;
            }
          }
        }
      }
      if (!read_proves_input_reload_scratch) {
        return CrossBankReloadScratchKind::kNone;
      }
    }
    return CrossBankReloadScratchKind::kMove;
  }
  return CrossBankReloadScratchKind::kNone;
}

// Mirrors `flow.c:62-66` and `reload1.c:5641-6639` (`emit_reload_insns`):
// returns true when `insns[read_idx]` (`mtc1`) and `insns[move_idx]` (`mfc1`)
// are the input/output cross-bank reloads of a single in-place GPR-allocated
// floating-point RMW instruction on `dreg` (e.g. `fpr_in <- gpr`,
// `fpr_out <- op(fpr_in, ...)`, `gpr <- fpr_out`). Because the pre-reload RMW
// both read and overwrote the same pseudo, `flow.c:62-66` never attached
// `REG_DEAD dreg` to it in `.10.sched2`.
bool IsReloadSplitGprFpRmwPair(const std::vector<LabelFreeRunInsn>& insns, size_t read_idx,
                               size_t move_idx, int dreg) {
  if (read_idx >= move_idx || insns[read_idx].b != insns[move_idx].b) {
    return false;
  }
  const RtlExpr& rpat = insns[read_idx].parsed.pattern;
  const RtlExpr& mpat = insns[move_idx].parsed.pattern;
  if (!IsNormalNonJumpNonCallInsn(rpat) || !rpat.IsSet() || rpat.children.size() != 2 ||
      !rpat.SetDest().IsHardReg() || rpat.SetDest().flags.integrated ||
      !rpat.SetSrc().IsHardReg() || rpat.SetDest().mode != rpat.SetSrc().mode ||
      (rpat.SetDest().mode != RtlMachineMode::kSf && rpat.SetDest().mode != RtlMachineMode::kDf)) {
    return false;
  }
  if (!IsNormalNonJumpNonCallInsn(mpat) || !mpat.IsSet() || mpat.children.size() != 2 ||
      !mpat.SetDest().IsHardReg() || mpat.SetDest().flags.integrated ||
      !mpat.SetSrc().IsHardReg() || mpat.SetDest().mode != mpat.SetSrc().mode ||
      mpat.SetDest().mode != rpat.SetDest().mode) {
    return false;
  }
  const int fpr_in = rpat.SetDest().RegNo();
  const int gpr_in = rpat.SetSrc().RegNo();
  const int gpr_out = mpat.SetDest().RegNo();
  const int fpr_out = mpat.SetSrc().RegNo();
  if (gpr_in != dreg || gpr_out != dreg || gpr_in < 2 || gpr_in >= 32 || fpr_in < 32 ||
      fpr_in >= 64 || fpr_out < 32 || fpr_out >= 64 ||
      !IsCrossBankFprOutputReloadMove(insns, move_idx, fpr_out)) {
    return false;
  }
  size_t prod_idx = move_idx;
  for (size_t k = move_idx; k > read_idx;) {
    --k;
    if (insns[k].access.is_call || IsAnyJumpOrReturnTopExpr(insns[k].parsed.pattern) ||
        insns[k].access.written_regs.TestBit(dreg)) {
      return false;
    }
    if (prod_idx == move_idx && insns[k].access.written_regs.TestBit(fpr_out)) {
      prod_idx = k;
      if (!insns[k].access.pat_read_regs.TestBit(fpr_in)) {
        return false;
      }
    } else if (prod_idx < move_idx && k > read_idx &&
               insns[k].access.written_regs.TestBit(fpr_in)) {
      return false;
    }
  }
  return prod_idx < move_idx;
}

bool TryExtractSpOffset(const RtlExpr& addr, int64_t* out_off) {
  if (addr.op == RtlOp::kReg && !addr.IsArgPointerReg() && addr.RegNo() == 29) {
    *out_off = 0;
    return true;
  }
  if (addr.op == RtlOp::kPlus && addr.children.size() == 2 && addr.children[0].op == RtlOp::kReg &&
      !addr.children[0].IsArgPointerReg() && addr.children[0].RegNo() == 29 &&
      addr.children[1].op == RtlOp::kConstInt) {
    *out_off = addr.children[1].int_val;
    return true;
  }
  return false;
}

bool IsSpStackStore(const RtlExpr& pat, int64_t* out_off) {
  if (!pat.IsSet() || pat.SetDest().op != RtlOp::kMem || pat.SetDest().flags.volatil ||
      pat.SetDest().children.size() != 1) {
    return false;
  }
  return TryExtractSpOffset(pat.SetDest().children[0], out_off);
}

// Mirrors `toplev.c:3096-3103`, `function.c:5516-5537`, and
// `sched.c:3532-3585`: `thread_prologue_and_epilogue_insns` emits prologue
// callee-saved register save stores into `[sp + off]` after
// `reload_completed = 1` (after `flow` and `sched1`), so they never carried
// `REG_DEAD` in `.10.sched2`.
bool IsBlock0PrologueSaveStore(const std::vector<LabelFreeRunInsn>& insns, size_t read_idx,
                               int dreg, const MachineModel& mm) {
  if (insns[read_idx].b != 0) {
    return false;
  }
  const RtlExpr& pat = insns[read_idx].parsed.pattern;
  int sr = -1;
  int64_t sp_off = 0;
  if (!IsNormalNonJumpNonCallInsn(pat) || !IsPrologueStackRegSave(pat, &sr, &sp_off) ||
      pat.SetSrc().IsArgPointerReg() || !IsMipsCalleeSavedOrRaReg(sr)) {
    return false;
  }
  const int nregs = std::max(1, mm.HardRegNRegs(sr, pat.SetSrc().mode));
  if (dreg < sr || dreg >= sr + nregs) {
    return false;
  }
  bool saw_sp_alloc = false;
  for (size_t k = 0; k < read_idx; ++k) {
    if (insns[k].b != 0) {
      continue;
    }
    if (insns[k].access.is_call || insns[k].access.written_regs.TestBit(dreg)) {
      return false;
    }
    const RtlExpr& kpat = insns[k].parsed.pattern;
    if (kpat.IsSet() && kpat.children.size() == 2 && kpat.SetDest().IsHardReg() &&
        kpat.SetDest().RegNo() == 29) {
      saw_sp_alloc = true;
    }
  }
  return saw_sp_alloc;
}

// Mirrors `sched.c:2083-2093` and `reload1.c:5641-6639`: when a `REG_DEAD`
// note for a GPR `dreg` was originally left by `reload` on the FP instruction
// consuming a caller-saved cross-bank `mtc1` reload `(set (reg:SF|DF fpr)
// (reg:SF|DF gpr))` (`fpr` in `32..51`), redirect restoration onto that FP
// consumer rather than the reload-synthesized `mtc1`.
size_t RedirectCrossBankReloadDeadTarget(const RtlControlFlowGraph& cfg,
                                         const std::vector<LabelFreeRunInsn>& insns,
                                         size_t read_idx, size_t move_idx, int dreg,
                                         const MachineModel& mm, const HardRegSet& call_used) {
  const RtlExpr& rpat = insns[read_idx].parsed.pattern;
  if (!IsNormalNonJumpNonCallInsn(rpat) || !rpat.IsSet() || rpat.children.size() != 2 ||
      !rpat.SetDest().IsHardReg() || rpat.SetDest().flags.integrated ||
      !rpat.SetSrc().IsHardReg() || rpat.SetDest().mode != rpat.SetSrc().mode ||
      (rpat.SetDest().mode != RtlMachineMode::kSf && rpat.SetDest().mode != RtlMachineMode::kDf)) {
    return read_idx;
  }
  const int fpr = rpat.SetDest().RegNo();
  const int gpr = rpat.SetSrc().RegNo();
  if (fpr < 32 || fpr >= 52 || gpr < 2 || gpr >= 32 || gpr != dreg) {
    return read_idx;
  }
  const int fpr_nregs = std::max(1, mm.HardRegNRegs(fpr, rpat.SetDest().mode));
  for (size_t k = read_idx + 1; k < move_idx; ++k) {
    if (insns[k].b != insns[read_idx].b || insns[k].access.is_call ||
        IsAnyJumpOrReturnTopExpr(insns[k].parsed.pattern)) {
      break;
    }
    if (insns[k].access.pat_read_regs.TestBit(fpr)) {
      const bool is_reg_move = insns[k].parsed.pattern.IsSet() &&
                               insns[k].parsed.pattern.SetDest().IsHardReg() &&
                               insns[k].parsed.pattern.SetSrc().IsHardReg();
      const bool writes_fpr = insns[k].access.written_regs.TestBit(fpr);
      if (!is_reg_move &&
          (writes_fpr || !IsRegSpanLiveAfterRunInsn(cfg, insns, k, fpr, fpr_nregs, call_used))) {
        return k;
      }
      return read_idx;
    }
    if (insns[k].access.written_regs.TestBit(fpr)) {
      break;
    }
  }
  return read_idx;
}

struct ProvenSpillInfo {
  absl::btree_set<int64_t> offsets;
  std::vector<HardRegSet> block_spill_regs;
};

// Collects stack offsets `[sp + off]` proven to belong to `reload` stack-spill
// slots via either `(expr_list:REG_DEAD (mem [sp + off]) ...)` notes or
// `ClassifyPostReloadFrameSlots` (`reload1.c:1995-2013, 2352-2360, 3375-3381,
// 3445-3508, 5641-6639`), plus per-block proven reload spill scratch registers
// that are neither live-in nor live-out of their block.
ProvenSpillInfo CollectProvenSpillInfo(const RtlControlFlowGraph& cfg, const MachineModel& mm) {
  ProvenSpillInfo info;
  const size_t nb = cfg.rpo_blocks.size();
  std::vector<std::vector<RtlPatternAndNotes>> parsed_blocks(nb);
  for (size_t b = 0; b < nb; ++b) {
    parsed_blocks[b].reserve(cfg.rpo_blocks[b].instructions.size());
    for (const std::string& raw : cfg.rpo_blocks[b].instructions) {
      auto parsed = ParsePatternAndNotes(raw);
      if (!parsed.ok()) continue;
      for (const RtlRegNote& n : parsed->reg_notes) {
        int64_t off = 0;
        if (n.kind == RtlMachineMode::kRegDead && n.datum.IsMem() && !n.datum.children.empty() &&
            TryExtractSpOffset(n.datum.children[0], &off)) {
          info.offsets.insert(off);
        }
      }
      parsed_blocks[b].push_back(std::move(*parsed));
    }
  }
  const PostReloadFrameSlotClassification frame_slots =
      ClassifyPostReloadFrameSlots(cfg, parsed_blocks, mm.Target64Bit(), mm.TargetFloat64());
  for (int64_t off : frame_slots.proven_reload_spill_offsets) {
    info.offsets.insert(off);
  }
  info.block_spill_regs.resize(nb);
  if (info.offsets.empty()) return info;
  auto matches_spill_slot_load = [&](const RtlExpr& m) {
    int64_t off = 0;
    if (!m.IsMem() || m.flags.volatil || m.flags.unchanging || m.children.size() != 1 ||
        !TryExtractSpOffset(m.children[0], &off) || frame_slots.caller_save_offsets.contains(off)) {
      return false;
    }
    const int sz = StackSlotModeByteSize(m.mode);
    if (info.offsets.contains(off)) return true;
    if ((off % 8) == 4 && info.offsets.contains(off - 4) &&
        !frame_slots.caller_save_offsets.contains(off - 4)) {
      return true;
    }
    if (sz > 0) {
      if (const auto res =
              ResolveProvenBigEndianSpillOffset(off, sz, info.offsets, mm.Target64Bit());
          res.has_value() && !frame_slots.caller_save_offsets.contains(*res)) {
        return true;
      }
    }
    return false;
  };
  for (size_t b = 0; b < nb; ++b) {
    const RtlBasicBlock& blk = cfg.rpo_blocks[b];
    HardRegSet live_boundary;
    auto add_live_start = [&](size_t idx) {
      if (const auto it = cfg.sideband.basic_block_live_at_start.find(static_cast<int>(idx));
          it != cfg.sideband.basic_block_live_at_start.end()) {
        for (int r : it->second) {
          if (r >= 0 && r < 64) live_boundary.SetBit(r);
        }
      }
    };
    add_live_start(b);
    for (size_t succ : blk.successors) add_live_start(succ);
    for (size_t succ : blk.addr_vec_targets) add_live_start(succ);
    if (blk.successors.empty() && blk.addr_vec_targets.empty()) {
      for (int r : {2, 3, 32, 33}) live_boundary.SetBit(r);
    }
    for (size_t i = 0; i < parsed_blocks[b].size(); ++i) {
      if (b == 0 && frame_slots.prologue_save_indices.contains(i)) continue;
      const RtlPatternAndNotes& pn = parsed_blocks[b][i];
      const RtlExpr& pat = pn.pattern;
      if (!IsNormalNonJumpNonCallInsn(pat) || !pat.IsSet() || pat.children.size() != 2) continue;
      const bool has_equiv =
          std::any_of(pn.reg_notes.begin(), pn.reg_notes.end(), [](const RtlRegNote& n) {
            return n.kind == RtlMachineMode::kRegEquiv || n.kind == RtlMachineMode::kRegEqual;
          });
      if (has_equiv) continue;
      if (!pat.SetDest().IsHardReg() || pat.SetDest().flags.integrated ||
          !matches_spill_slot_load(pat.SetSrc())) {
        continue;
      }
      const int r0 = pat.SetDest().RegNo();
      const bool is_valid_spill_reg = (r0 >= 2 && r0 <= 25) ||
                                      (r0 == 30 && !cfg.sideband.frame_pointer_needed) ||
                                      (r0 >= 32 && r0 < 64);
      if (!is_valid_spill_reg) continue;
      const int nr = std::max(1, mm.HardRegNRegs(r0, pat.SetDest().mode));
      for (int r = r0; r < r0 + nr; ++r) {
        if (r >= 0 && r < 64 && !live_boundary.TestBit(r)) info.block_spill_regs[b].SetBit(r);
      }
    }
  }
  return info;
}

bool IsNonRegCopySetDefiningReg(const RtlExpr& pat, int regno, const MachineModel& mm) {
  if (!IsNormalNonJumpNonCallInsn(pat)) {
    return false;
  }
  auto elem_matches = [&](const RtlExpr& elem) {
    if (!elem.IsSet() || elem.children.size() != 2 || !elem.SetDest().IsHardReg() ||
        elem.SetDest().flags.integrated || elem.SetSrc().IsHardReg()) {
      return false;
    }
    const int dst = elem.SetDest().RegNo();
    const int nregs = std::max(1, mm.HardRegNRegs(dst, elem.SetDest().mode));
    return regno >= dst && regno < dst + nregs;
  };
  if (pat.IsSet()) {
    return elem_matches(pat);
  }
  if (pat.IsParallel()) {
    return std::any_of(pat.children.begin(), pat.children.end(), elem_matches);
  }
  return false;
}

// Mirrors `reload1.c:5641-6639` (`emit_reload_insns`): returns true when
// `insns[read_idx]` is a `reload`-synthesized output-reload spill store
// `(set (mem:M [sp + off]) (reg:M scr))` into a proven spill slot (`off` in
// `proven_spill_mem_dead_offsets`) whose scratch register `scr` was produced
// earlier in the same basic block by a non-copy computation (either a single
// `SET` or a `PARALLEL` element such as `divmodsi4`). Such output-reload stores
// never carried `REG_DEAD scr` in `.09.greg` / `.10.sched2`.
bool IsReloadOutputSpillStore(const std::vector<LabelFreeRunInsn>& insns, size_t read_idx, int dreg,
                              const MachineModel& mm,
                              const absl::btree_set<int64_t>& proven_spill_mem_dead_offsets) {
  if (proven_spill_mem_dead_offsets.empty()) {
    return false;
  }
  const RtlExpr& pat = insns[read_idx].parsed.pattern;
  int64_t off = 0;
  if (!IsNormalNonJumpNonCallInsn(pat) || !IsSpStackStore(pat, &off) ||
      pat.SetDest().flags.unchanging || !pat.SetSrc().IsHardReg() ||
      pat.SetSrc().IsArgPointerReg() || !proven_spill_mem_dead_offsets.contains(off)) {
    return false;
  }
  const int scr = pat.SetSrc().RegNo();
  const int nregs = std::max(1, mm.HardRegNRegs(scr, pat.SetSrc().mode));
  if (dreg < scr || dreg >= scr + nregs) {
    return false;
  }
  for (size_t k = read_idx; k > 0;) {
    --k;
    if (insns[k].b != insns[read_idx].b || insns[k].access.is_call ||
        IsAnyJumpOrReturnTopExpr(insns[k].parsed.pattern)) {
      return false;
    }
    if (insns[k].access.written_regs.TestBit(scr)) {
      const RtlExpr& kpat = insns[k].parsed.pattern;
      if (IsNonRegCopySetDefiningReg(kpat, scr, mm)) {
        return true;
      }
      // Mirrors `reload1.c:6397-6423`: an `mfhi`/`mflo` (`64 hi`/`65 lo`)
      // secondary output-reload move into `scr` followed by `(set spill_slot scr)`
      // is a spilled `MD_REGS` output reload store (no `REG_DEAD scr`).
      return IsNormalNonJumpNonCallInsn(kpat) && kpat.IsSet() && kpat.children.size() == 2 &&
             kpat.SetDest().IsHardReg() && !kpat.SetDest().IsArgPointerReg() &&
             kpat.SetDest().RegNo() == scr && kpat.SetSrc().IsHardReg() &&
             !kpat.SetSrc().IsArgPointerReg() &&
             (kpat.SetSrc().RegNo() == 64 || kpat.SetSrc().RegNo() == 65);
    }
  }
  return false;
}

// Mirrors `reload1.c:5186-5238, 5276-5356, 5477-5493, 5641-6639`
// (`choose_reload_regs` + `emit_reload_insns`): returns true when
// `insns[read_idx]` consumes a reload scratch hard register `dreg` that was
// (1) loaded via a note-free input reload from a proven spill slot
// (`spill_info.offsets`), (2) loaded with a rematerialized constant
// (`const_int`/`const_double`) into a proven block spill register
// (`spill_info.block_spill_regs`), (3) inherited from a non-copy output-reload
// computation spilled to a proven spill slot before `read_idx`, or (4) copied
// via a note-free same-mode, same-bank register-to-register
// `reload_override_in` input reload from a register itself proven by (1)-(3).
// None of these carried `REG_DEAD dreg` on `read_idx` in `.09.greg` / `.10.sched2`.
bool IsReloadSpillScratchConsumer(const std::vector<LabelFreeRunInsn>& insns, size_t read_idx,
                                  int dreg, const MachineModel& mm,
                                  const ProvenSpillInfo& spill_info) {
  if (spill_info.offsets.empty()) {
    return false;
  }
  auto matches_spill_off = [&](int64_t off, RtlMachineMode mode) {
    const int sz = StackSlotModeByteSize(mode);
    return spill_info.offsets.contains(off) ||
           ((off % 8) == 4 && spill_info.offsets.contains(off - 4)) ||
           (sz > 0 &&
            ResolveProvenBigEndianSpillOffset(off, sz, spill_info.offsets, mm.Target64Bit())
                .has_value());
  };
  bool saw_proven_spill_store = false;
  for (size_t k = read_idx; k > 0;) {
    --k;
    if (insns[k].b != insns[read_idx].b || insns[k].access.is_call ||
        IsAnyJumpOrReturnTopExpr(insns[k].parsed.pattern)) {
      return false;
    }
    const RtlExpr& kpat = insns[k].parsed.pattern;
    int64_t off = 0;
    if (IsNormalNonJumpNonCallInsn(kpat) && IsSpStackStore(kpat, &off) &&
        !kpat.SetDest().flags.unchanging && kpat.SetSrc().IsHardReg() &&
        !kpat.SetSrc().IsArgPointerReg() && matches_spill_off(off, kpat.SetDest().mode)) {
      const int sr = kpat.SetSrc().RegNo();
      const int snregs = std::max(1, mm.HardRegNRegs(sr, kpat.SetSrc().mode));
      if (dreg >= sr && dreg < sr + snregs) {
        saw_proven_spill_store = true;
      }
    }
    if (!insns[k].access.written_regs.TestBit(dreg)) {
      continue;
    }
    const bool has_equiv = std::any_of(insns[k].parsed.reg_notes.begin(),
                                       insns[k].parsed.reg_notes.end(), [](const RtlRegNote& n) {
                                         return n.kind == RtlMachineMode::kRegEquiv ||
                                                n.kind == RtlMachineMode::kRegEqual;
                                       });
    if (IsNormalNonJumpNonCallInsn(kpat) && kpat.IsSet() && kpat.children.size() == 2 &&
        kpat.SetDest().IsHardReg() && !kpat.SetDest().flags.integrated && !has_equiv) {
      if (kpat.SetSrc().op == RtlOp::kMem && !kpat.SetSrc().flags.volatil &&
          !kpat.SetSrc().flags.unchanging && kpat.SetSrc().children.size() == 1 &&
          TryExtractSpOffset(kpat.SetSrc().children[0], &off) &&
          matches_spill_off(off, kpat.SetSrc().mode)) {
        return true;
      }
      if ((kpat.SetSrc().op == RtlOp::kConstInt || kpat.SetSrc().op == RtlOp::kConstDouble) &&
          insns[k].b < spill_info.block_spill_regs.size()) {
        const int r0 = kpat.SetDest().RegNo();
        const int nr = std::max(1, mm.HardRegNRegs(r0, kpat.SetDest().mode));
        bool all_spill = true;
        for (int r = r0; r < r0 + nr; ++r) {
          if (r < 0 || r >= 64 || !spill_info.block_spill_regs[insns[k].b].TestBit(r)) {
            all_spill = false;
            break;
          }
        }
        if (all_spill) return true;
      }
      if (kpat.SetSrc().IsHardReg() && !kpat.SetSrc().IsArgPointerReg() &&
          kpat.SetDest().mode == kpat.SetSrc().mode && insns[k].parsed.reg_notes.empty() &&
          kpat.SetSrc().RegNo() != dreg && kpat.SetSrc().RegNo() != kpat.SetDest().RegNo()) {
        const int src_reg = kpat.SetSrc().RegNo();
        const bool same_bank = (dreg < 32 && src_reg < 32) ||
                               (dreg >= 32 && dreg < 64 && src_reg >= 32 && src_reg < 64);
        if (same_bank) {
          if (IsReloadSpillScratchConsumer(insns, k, src_reg, mm, spill_info)) {
            return true;
          }
          // `sched2` may also sink the output-reload spill store of `src_reg`
          // past the sibling `reload_override_in` copy `(set dreg src_reg)`
          // (`reload1.c:5186-5238, 5276-5356, 5477-5493`, `sched.c:3661-3947`).
          const int src_nregs = std::max(1, mm.HardRegNRegs(src_reg, kpat.SetSrc().mode));
          bool src_spilled_after = false;
          for (size_t f = k + 1; f < insns.size(); ++f) {
            if (insns[f].b != insns[k].b || insns[f].access.is_call ||
                IsAnyJumpOrReturnTopExpr(insns[f].parsed.pattern)) {
              break;
            }
            const RtlExpr& fpat = insns[f].parsed.pattern;
            int64_t foff = 0;
            if (IsNormalNonJumpNonCallInsn(fpat) && IsSpStackStore(fpat, &foff) &&
                !fpat.SetDest().flags.unchanging && fpat.SetSrc().IsHardReg() &&
                !fpat.SetSrc().IsArgPointerReg() && matches_spill_off(foff, fpat.SetDest().mode)) {
              const int sr = fpat.SetSrc().RegNo();
              const int snregs = std::max(1, mm.HardRegNRegs(sr, fpat.SetSrc().mode));
              if (src_reg >= sr && src_reg < sr + snregs) {
                src_spilled_after = true;
                break;
              }
            }
            bool overwrote_src = false;
            for (int w = 0; w < src_nregs && src_reg + w < 64; ++w) {
              if (insns[f].access.written_regs.TestBit(src_reg + w)) {
                overwrote_src = true;
                break;
              }
            }
            if (overwrote_src) {
              break;
            }
          }
          if (src_spilled_after) {
            for (size_t bwd = k; bwd > 0;) {
              --bwd;
              if (insns[bwd].b != insns[k].b || insns[bwd].access.is_call ||
                  IsAnyJumpOrReturnTopExpr(insns[bwd].parsed.pattern)) {
                break;
              }
              if (insns[bwd].access.written_regs.TestBit(src_reg)) {
                if (IsNonRegCopySetDefiningReg(insns[bwd].parsed.pattern, src_reg, mm)) {
                  return true;
                }
                break;
              }
            }
          }
        }
      }
    }
    return saw_proven_spill_store && IsNonRegCopySetDefiningReg(kpat, dreg, mm);
  }
  return false;
}

// Mirrors `jump.c:427-463` (`if (noop_moves)`): walks `prev_nonnote_insn`
// backward inside the `CODE_LABEL`-free run for `(set dreg sreg)` (`sreg != dreg`)
// and restores the single `REG_DEAD dreg` note consumed by `remove_death`.
void RestoreConsumedDeathForRegMove(const RtlControlFlowGraph& cfg,
                                    std::vector<LabelFreeRunInsn>* run_insns, size_t idx,
                                    const MachineModel& mm, const HardRegSet& call_used,
                                    const ProvenSpillInfo& spill_info, uint32_t func_di_pairs,
                                    absl::btree_set<size_t>* blocks_with_cross_block_restore,
                                    std::vector<SurvivingRegDeadSplit>* out_splits) {
  auto& insns = *run_insns;
  const RtlExpr& expr = insns[idx].parsed.pattern;
  if (!IsNormalNonJumpNonCallInsn(expr) || !expr.IsSet()) {
    return;
  }
  const int sreg = TrueRegnum(expr.SetSrc());
  const int dreg = TrueRegnum(expr.SetDest());
  if (sreg < 0 || dreg < 0 || sreg == dreg) {
    return;
  }
  const bool is_fixed_dreg = (dreg == 0 || dreg == 1 || dreg == 28 || dreg == 29 ||
                              (dreg == 30 && cfg.sideband.frame_pointer_needed));
  const bool is_di_gpr_reg_move =
      expr.SetDest().IsHardReg() && expr.SetSrc().IsHardReg() &&
      expr.SetDest().mode == RtlMachineMode::kDi && expr.SetSrc().mode == RtlMachineMode::kDi &&
      dreg >= 2 && dreg < 26 && sreg >= 2 && sreg < 26 && (dreg % 2) == 0 && (sreg % 2) == 0;

  bool saw_intervening_shield = insns[idx].preceded_by_loop_end_note;
  bool saw_intervening_call_clobber = false;
  bool saw_live_branch_read = false;
  bool blocked_for_mem_rmw = false;
  bool blocked_for_dying_read = false;
  bool blocked_for_earlyclobber_prod = false;
  std::optional<size_t> last_dying_read_idx;
  RtlExpr last_dying_read_reg;
  std::optional<size_t> earlyclobber_prod_idx;
  RtlExpr earlyclobber_prod_reg;
  std::optional<size_t> mem_rmw_idx;
  RtlExpr mem_rmw_read_reg;
  std::optional<size_t> general_dying_read_idx;
  RtlExpr general_dying_read_reg;
  size_t pending_output_reload_idx = 0;
  bool has_pending_output_reload = false;
  bool pending_output_reload_is_cross_bank_fpr = false;
  bool matched_any_dead = false;

  std::optional<std::pair<size_t, size_t>> prior_label_barrier;
  if (out_splits != nullptr) {
    const std::pair<size_t, size_t> cur_pos{insns[idx].b, insns[idx].i};
    for (const SurvivingRegDeadSplit& s : *out_splits) {
      const std::pair<size_t, size_t> sp{s.move_b, s.move_i};
      if (sp <= cur_pos && (!prior_label_barrier.has_value() || sp > *prior_label_barrier)) {
        prior_label_barrier = sp;
      }
    }
  }

  for (size_t prev = idx; prev > 0;) {
    --prev;
    auto& p_entry = insns[prev];
    if (prior_label_barrier.has_value() &&
        std::pair<size_t, size_t>{p_entry.b, p_entry.i} < *prior_label_barrier) {
      break;
    }
    if (auto it = std::find(p_entry.call_arg_dead_regnos.begin(),
                            p_entry.call_arg_dead_regnos.end(), dreg);
        it != p_entry.call_arg_dead_regnos.end()) {
      // Mirrors `flow.c:1599-1604` + `jump.c:452-458`: if a proven post-call
      // dying read (`earlyclobber_prod_idx` or `general_dying_read_idx`) of a
      // redefined ABI arg register `dreg` lies between this `CALL_INSN` and
      // `idx`, `remove_death` stripped that nearer `REG_DEAD` and broke before
      // reaching this `CALL_INSN`.
      if (earlyclobber_prod_idx.has_value() || general_dying_read_idx.has_value()) {
        const size_t restore_idx =
            earlyclobber_prod_idx.has_value()
                ? *earlyclobber_prod_idx
                : RedirectCrossBankReloadDeadTarget(cfg, insns, *general_dying_read_idx, idx, dreg,
                                                    mm, call_used);
        const RtlExpr& restore_reg =
            earlyclobber_prod_idx.has_value() ? earlyclobber_prod_reg : general_dying_read_reg;
        InsertRestoredRegDeadInOperandOrder(&insns[restore_idx], dreg, restore_reg, mm,
                                            earlyclobber_prod_idx.has_value(),
                                            /*skip_if_mem_dead=*/!earlyclobber_prod_idx.has_value(),
                                            /*record_as_original=*/false);
      } else {
        p_entry.call_arg_dead_regnos.erase(it);
      }
      matched_any_dead = true;
      break;
    }

    const bool crossed_uncross_label =
        !saw_intervening_call_clobber && insns[idx].from_uncross_jump_tail &&
        (p_entry.b != insns[idx].b || !p_entry.from_uncross_jump_tail);
    for (size_t k = 0; k < p_entry.original_dead_regnos.size(); ++k) {
      const int nr = p_entry.original_dead_regnos[k];
      const int nregs = std::max(1, mm.HardRegNRegs(nr, p_entry.original_dead_notes[k].datum.mode));
      if (dreg < nr || dreg >= nr + nregs) {
        continue;
      }
      // Mirrors `rtlanal.c:1229-1248`, `jump.c:452-458`, and `combine.c:10355-10367`:
      // `remove_death` strips the first matching `REG_DEAD` note and breaks.
      // Compensate whenever an intervening shield (`NOTE_INSN_LOOP_END` / read
      // of `dreg`) or an un-cross-jumped `CODE_LABEL` boundary explains
      // `p_entry`'s surviving note; otherwise record a Phase-2-deleted
      // `CODE_LABEL` barrier (`jump.c:664-669`) for non-adjacent / cross-block
      // pairs so the surviving note is preserved without duplicating `REG_DEAD`.
      if (saw_intervening_shield || crossed_uncross_label) {
        if (saw_intervening_shield && !crossed_uncross_label &&
            (earlyclobber_prod_idx.has_value() || last_dying_read_idx.has_value() ||
             general_dying_read_idx.has_value())) {
          const size_t raw_restore_idx =
              earlyclobber_prod_idx.has_value()
                  ? *earlyclobber_prod_idx
                  : (last_dying_read_idx.has_value() ? *last_dying_read_idx
                                                     : *general_dying_read_idx);
          const size_t restore_idx =
              earlyclobber_prod_idx.has_value()
                  ? raw_restore_idx
                  : RedirectCrossBankReloadDeadTarget(cfg, insns, raw_restore_idx, idx, dreg, mm,
                                                      call_used);
          const RtlExpr& restore_reg =
              earlyclobber_prod_idx.has_value()
                  ? earlyclobber_prod_reg
                  : (last_dying_read_idx.has_value() ? last_dying_read_reg
                                                     : general_dying_read_reg);
          InsertRestoredRegDeadInOperandOrder(&insns[restore_idx], dreg, restore_reg, mm,
                                              earlyclobber_prod_idx.has_value(),
                                              /*skip_if_mem_dead=*/true,
                                              /*record_as_original=*/false);
        } else if (!saw_intervening_shield && crossed_uncross_label && out_splits != nullptr &&
                   p_entry.b != insns[idx].b) {
          // Cross-block surviving `REG_DEAD` ahead of an un-cross-jumped reg
          // move: restore a Phase-2-deleted jump-to-next-insn `CODE_LABEL`
          // barrier (`jump.c:664-669`) at the entry of `insns[idx].b` (unless
          // an earlier move in `insns[idx].b` already restored a cross-block
          // `REG_DEAD`, in which case place the barrier right at `insns[idx].i`)
          // so `p_entry` never acquires a duplicate `REG_DEAD` (`sched.c:2842-2860`).
          const bool can_place_at_entry = blocks_with_cross_block_restore == nullptr ||
                                          !blocks_with_cross_block_restore->contains(insns[idx].b);
          out_splits->push_back(SurvivingRegDeadSplit{
              .pred_b = p_entry.b,
              .pred_i = p_entry.i,
              .move_b = insns[idx].b,
              .move_i = can_place_at_entry ? 0 : insns[idx].i,
          });
        } else if (out_splits != nullptr && p_entry.b != insns[idx].b) {
          // Cross-block surviving `REG_DEAD` across `NOTE_INSN_LOOP_END` with
          // no intervening dying read (`jump.c:452-458, 664-669`): emit a
          // Phase-2-deleted `CODE_LABEL` barrier at `insns[idx]` instead of
          // duplicating `REG_DEAD` on `p_entry` (`sched.c:2842-2860`).
          out_splits->push_back(SurvivingRegDeadSplit{
              .pred_b = p_entry.b,
              .pred_i = p_entry.i,
              .move_b = insns[idx].b,
              .move_i = insns[idx].i,
          });
        } else {
          p_entry.parsed.reg_notes.insert(p_entry.parsed.reg_notes.begin(),
                                          p_entry.original_dead_notes[k]);
          p_entry.modified = true;
        }
      } else if (out_splits != nullptr && (p_entry.b != insns[idx].b || prev + 1 < idx)) {
        out_splits->push_back(SurvivingRegDeadSplit{
            .pred_b = p_entry.b,
            .pred_i = p_entry.i,
            .move_b = insns[idx].b,
            .move_i = insns[idx].i,
        });
      }
      matched_any_dead = true;
      break;
    }
    if (matched_any_dead) {
      break;
    }

    const RtlExpr& ppat = p_entry.parsed.pattern;
    const bool prev_reads_dreg = p_entry.access.pat_read_regs.TestBit(dreg);
    const bool prev_writes_dreg = p_entry.access.written_regs.TestBit(dreg);
    const bool is_reload_split_rmw = IsReloadSplitGprFpRmwPair(insns, prev, idx, dreg);
    const bool is_reload_output_spill_store =
        IsReloadOutputSpillStore(insns, prev, dreg, mm, spill_info.offsets);
    const bool is_cross_bank_fpr_output_reload = IsCrossBankFprOutputReloadMove(insns, prev, dreg);
    const bool is_reload_spill_scratch_consumer =
        IsReloadSpillScratchConsumer(insns, prev, dreg, mm, spill_info);
    const CrossBankReloadScratchKind cross_bank_scratch =
        ClassifyCrossBankReloadInputScratchDef(cfg, insns, prev, dreg, mm, call_used);
    bool prev_already_has_dead_for_dreg = false;
    for (const RtlRegNote& n : p_entry.parsed.reg_notes) {
      if (n.kind == RtlMachineMode::kRegDead && n.datum.IsHardReg() && !n.datum.IsArgPointerReg()) {
        const int nr = n.datum.RegNo();
        const int nregs = std::max(1, mm.HardRegNRegs(nr, n.datum.mode));
        if (dreg >= nr && dreg < nr + nregs) {
          prev_already_has_dead_for_dreg = true;
          break;
        }
      }
    }
    if ((is_reload_output_spill_store || is_cross_bank_fpr_output_reload) &&
        !has_pending_output_reload) {
      bool record_pending = is_reload_output_spill_store;
      if (!record_pending && is_cross_bank_fpr_output_reload) {
        const RtlExpr& sr_reg = ppat.SetSrc();
        const int sr = sr_reg.RegNo();
        const int sr_nregs = std::max(1, mm.HardRegNRegs(sr, sr_reg.mode));
        record_pending = !IsRegSpanLiveAfterRunInsn(cfg, insns, prev, sr, sr_nregs, call_used);
      }
      if (record_pending) {
        pending_output_reload_idx = prev;
        has_pending_output_reload = true;
        pending_output_reload_is_cross_bank_fpr =
            !is_reload_output_spill_store && is_cross_bank_fpr_output_reload;
      }
    } else if (p_entry.access.is_call || IsAnyJumpOrReturnTopExpr(ppat) ||
               (has_pending_output_reload && p_entry.b != insns[pending_output_reload_idx].b)) {
      has_pending_output_reload = false;
      pending_output_reload_is_cross_bank_fpr = false;
    } else if (has_pending_output_reload && pending_output_reload_is_cross_bank_fpr &&
               prev_reads_dreg && !prev_writes_dreg) {
      has_pending_output_reload = false;
      pending_output_reload_is_cross_bank_fpr = false;
    }
    // Mirrors `reload.c:1575-1606` + `reload1.c:5641-6639` + `flow.c:2506-2515`
    // + `jump.c:452-458`: an output-reloaded non-copy self-RMW producer of
    // `dreg` whose result is immediately spilled or copied cross-bank out of
    // its reused dying input register by `pending_output_reload_idx` carried
    // `(REG_DEAD dreg)` for its overwritten input pseudo before `jump2`
    // stripped it.
    const bool is_dying_output_reload_rmw =
        has_pending_output_reload && prev_reads_dreg && prev_writes_dreg &&
        IsNonRegCopySetDefiningReg(ppat, dreg, mm) && !is_reload_spill_scratch_consumer;
    if (prev_writes_dreg) {
      has_pending_output_reload = false;
      pending_output_reload_is_cross_bank_fpr = false;
    }

    // Track the nearest dying read of `dreg` (`flow.c:62-66`) whose `REG_DEAD`
    // note was stripped by `jump.c:452-458` in this `CODE_LABEL`-free run.
    // Skip any `prev` that already holds a restored `REG_DEAD` covering `dreg`
    // (claimed by an earlier move in this run), because selecting it again
    // would no-op in `InsertRestoredRegDeadInOperandOrder`.
    if (!is_fixed_dreg && !general_dying_read_idx.has_value() && !prev_already_has_dead_for_dreg &&
        !p_entry.access.is_call && ppat.op != RtlOp::kUse && ppat.op != RtlOp::kClobber &&
        prev_reads_dreg &&
        (!prev_writes_dreg || IsBlockMoveParallelClobberingReg(ppat, dreg) ||
         IsMultiSetParallelWithUnusedWriteCoveringReg(p_entry.parsed, dreg, mm) ||
         is_dying_output_reload_rmw) &&
        !is_reload_split_rmw && !is_reload_output_spill_store &&
        !is_reload_spill_scratch_consumer && !is_cross_bank_fpr_output_reload &&
        cross_bank_scratch == CrossBankReloadScratchKind::kNone &&
        !IsBlock0PrologueSaveStore(insns, prev, dreg, mm)) {
      RtlExpr read_reg;
      if (FindReadHardRegCovering(ppat, dreg, mm, &read_reg)) {
        const int nr = read_reg.RegNo();
        const int rnregs = std::max(1, mm.HardRegNRegs(nr, read_reg.mode));
        if (is_dying_output_reload_rmw ||
            !IsRegSpanLiveAfterRunInsn(cfg, insns, prev, nr, rnregs, call_used)) {
          general_dying_read_idx = prev;
          general_dying_read_reg = std::move(read_reg);
        } else if (rnregs > 1 && !IsRegSpanLiveAfterRunInsn(cfg, insns, prev, dreg, 1, call_used)) {
          // Mirrors `flow.c:1943-1958, 2599-2625` +
          // `reload1.c:6243-6450, 6688-6714`: when `idx` is a narrowing
          // multi-word `SUBREG` move (without `REG_NO_CONFLICT`) or a
          // post-reload cross-bank `SFmode` output reload into one word of a
          // live multi-word pair `[nr, nr + rnregs)` whose words remain live
          // after `idx`, `prev` read a live multi-word pseudo and never
          // carried a single-word `(REG_DEAD dreg)` note.
          HardRegMask live_after_idx = 0;
          for (int w = 0; w < rnregs && nr + w < kMipsFirstPseudoRegister; ++w) {
            if (IsRegSpanLiveAfterRunInsn(cfg, insns, idx, nr + w, 1, call_used)) {
              live_after_idx |= (HardRegMask{1} << (nr + w));
            }
          }
          uint32_t live_di_after_idx = 0;
          if (!mm.Target64Bit() && rnregs == 2 && nr >= 2 && nr <= 24 && (nr % 2) == 0 &&
              (func_di_pairs & (uint32_t{1} << (nr / 2))) != 0) {
            const uint32_t pair_bit = uint32_t{1} << (nr / 2);
            bool decided = false;
            for (size_t q = idx + 1; q < insns.size(); ++q) {
              if ((CollectDiGprPairReadsInPattern(insns[q].parsed, /*gp64=*/false) & pair_bit) !=
                  0) {
                live_di_after_idx |= pair_bit;
                decided = true;
                break;
              }
              if (insns[q].access.is_call && (call_used.TestBit(nr) || call_used.TestBit(nr + 1))) {
                decided = true;
                break;
              }
              if (insns[q].access.written_regs.TestBit(nr) ||
                  insns[q].access.written_regs.TestBit(nr + 1)) {
                const RtlExpr& qpat = insns[q].parsed.pattern;
                const bool is_subreg_of_nr = qpat.IsSet() && qpat.SetDest().IsSubreg() &&
                                             !qpat.SetDest().children.empty() &&
                                             qpat.SetDest().children[0].IsHardReg() &&
                                             qpat.SetDest().children[0].RegNo() == nr &&
                                             qpat.SetDest().children[0].mode == RtlMachineMode::kDi;
                if (!is_subreg_of_nr) {
                  decided = true;
                  break;
                }
              }
            }
            if (!decided) {
              live_di_after_idx |= pair_bit;
            }
          }
          const HardRegMask non_kill_mask = NonKillPartialMultiWordWriteMask(
              insns[idx].parsed, mm.Target64Bit(), mm.TargetFloat64(), live_di_after_idx,
              live_after_idx);
          if ((non_kill_mask & (HardRegMask{1} << dreg)) == 0) {
            general_dying_read_idx = prev;
            general_dying_read_reg =
                RtlExpr::MakeReg(dreg >= 32 ? RtlMachineMode::kSf : RtlMachineMode::kSi, dreg);
          }
        }
      }
    }

    if (!blocked_for_dying_read && !last_dying_read_idx.has_value()) {
      if (IsAnyJumpOrReturnTopExpr(ppat) || p_entry.access.is_call || p_entry.b != insns[idx].b) {
        blocked_for_dying_read = true;
      } else if (!prev_already_has_dead_for_dreg && !is_reload_split_rmw &&
                 !is_reload_output_spill_store && !is_reload_spill_scratch_consumer &&
                 // Cross-bank `mtc1`/`mfhilo` reload scratches (`kMove`) never
                 // carried `REG_DEAD` on their consumer in `.10.sched2`, while
                 // `const_double` defs (`kConstDouble`) remain eligible shields
                 // when an earlier surviving `REG_DEAD` proves a shield note
                 // was consumed.
                 cross_bank_scratch != CrossBankReloadScratchKind::kMove &&
                 IsNormalNonJumpNonCallInsn(ppat) && ppat.IsSet() && ppat.children.size() == 2 &&
                 TrueRegnum(ppat.SetDest()) != dreg && prev_reads_dreg) {
        RtlExpr found_reg;
        bool found_exact = false;
        ppat.SetSrc().Visit([&](const RtlExpr& node) {
          if (!found_exact && node.op == RtlOp::kReg && !node.IsArgPointerReg() &&
              node.RegNo() == dreg) {
            found_reg = node;
            found_exact = true;
          }
        });
        if (found_exact) {
          last_dying_read_idx = prev;
          last_dying_read_reg = std::move(found_reg);
        } else {
          blocked_for_dying_read = true;
        }
      } else if (ppat.IsSet() && TrueRegnum(ppat.SetDest()) == dreg) {
        blocked_for_dying_read = true;
      }
    }

    if (is_di_gpr_reg_move && !blocked_for_earlyclobber_prod &&
        !earlyclobber_prod_idx.has_value()) {
      if (IsAnyJumpOrReturnTopExpr(ppat) || p_entry.access.is_call || p_entry.b != insns[idx].b) {
        blocked_for_earlyclobber_prod = true;
      } else if (last_dying_read_idx.has_value() && ppat.op == RtlOp::kParallel) {
        if (TryMatchEarlyclobberDiProducer(ppat, dreg, sreg, &earlyclobber_prod_reg)) {
          earlyclobber_prod_idx = prev;
        } else {
          blocked_for_earlyclobber_prod = true;
        }
      } else if (ppat.IsSet() &&
                 (TrueRegnum(ppat.SetDest()) == dreg || TrueRegnum(ppat.SetDest()) == sreg)) {
        blocked_for_earlyclobber_prod = true;
      }
    }

    if (p_entry.access.is_call && mm.CallUsed(dreg)) {
      saw_intervening_call_clobber = true;
    }

    if (!blocked_for_mem_rmw && !mem_rmw_idx.has_value()) {
      if (saw_live_branch_read && IsNormalNonJumpNonCallInsn(ppat) && ppat.IsSet() &&
          ppat.children.size() == 2 && ppat.SetDest().IsHardReg() &&
          ppat.SetDest().RegNo() == dreg && !ppat.SetDest().flags.integrated &&
          ppat.SetSrc().op == RtlOp::kMem) {
        bool found_any = false;
        RtlExpr found_read;
        ppat.SetSrc().Visit([&](const RtlExpr& node) {
          if (!found_any && node.IsHardReg() && node.RegNo() == dreg) {
            found_read = node;
            found_any = true;
          }
        });
        if (found_any) {
          mem_rmw_idx = prev;
          mem_rmw_read_reg = std::move(found_read);
          break;
        }
        blocked_for_mem_rmw = true;
      } else if (IsCondJumpExpr(ppat) && prev_reads_dreg) {
        saw_live_branch_read = true;
      } else if (prev_reads_dreg || (ppat.IsSet() && TrueRegnum(ppat.SetDest()) == dreg)) {
        blocked_for_mem_rmw = true;
      }
    }

    if (p_entry.preceded_by_loop_end_note || prev_reads_dreg) {
      saw_intervening_shield = true;
    }
  }

  auto record_restore_block = [&](size_t restore_idx) {
    if (blocks_with_cross_block_restore != nullptr && insns[restore_idx].b < insns[idx].b) {
      blocks_with_cross_block_restore->insert(insns[idx].b);
    }
  };
  if (!matched_any_dead && earlyclobber_prod_idx.has_value()) {
    InsertRestoredRegDeadInOperandOrder(&insns[*earlyclobber_prod_idx], dreg, earlyclobber_prod_reg,
                                        mm, /*is_earlyclobber=*/true, /*skip_if_mem_dead=*/false,
                                        /*record_as_original=*/true);
    record_restore_block(*earlyclobber_prod_idx);
  } else if (!matched_any_dead && mem_rmw_idx.has_value()) {
    InsertRestoredRegDeadInOperandOrder(&insns[*mem_rmw_idx], dreg, mem_rmw_read_reg, mm,
                                        /*is_earlyclobber=*/false, /*skip_if_mem_dead=*/false,
                                        /*record_as_original=*/true);
    record_restore_block(*mem_rmw_idx);
  } else if (!matched_any_dead && general_dying_read_idx.has_value()) {
    const size_t restore_idx = RedirectCrossBankReloadDeadTarget(
        cfg, insns, *general_dying_read_idx, idx, dreg, mm, call_used);
    InsertRestoredRegDeadInOperandOrder(&insns[restore_idx], dreg, general_dying_read_reg, mm,
                                        /*is_earlyclobber=*/false, /*skip_if_mem_dead=*/true,
                                        /*record_as_original=*/false);
    record_restore_block(restore_idx);
  }
}

// Mirrors `jump.c:427-463`: partitions `cfg` strictly at `CODE_LABEL`
// boundaries (`jump.c:453`) and restores `REG_DEAD` notes consumed by
// `remove_death` (`jump.c:452-458`).
std::vector<SurvivingRegDeadSplit> RestoreNoopMovesConsumedDeaths(
    RtlControlFlowGraph* cfg, const MachineModel& mm, const HardRegSet& call_used,
    absl::Span<const size_t> uncross_copied_start_idx = {}) {
  std::vector<SurvivingRegDeadSplit> splits;
  const ProvenSpillInfo spill_info = CollectProvenSpillInfo(*cfg, mm);
  const uint32_t func_di_pairs = CollectDiGprPairsInCfg(*cfg, mm.Target64Bit());
  const size_t num_blocks = cfg->rpo_blocks.size();
  size_t run_start_b = 0;
  while (run_start_b < num_blocks) {
    size_t run_end_b = run_start_b + 1;
    while (run_end_b < num_blocks && !cfg->rpo_blocks[run_end_b].has_label &&
           cfg->rpo_blocks[run_end_b - 1].addr_vec_targets.empty()) {
      ++run_end_b;
    }
    std::vector<LabelFreeRunInsn> run_insns = BuildLabelFreeInsnRun(
        *cfg, run_start_b, run_end_b, mm, call_used, uncross_copied_start_idx);
    absl::btree_set<size_t> blocks_with_cross_block_restore;
    for (size_t idx = 0; idx < run_insns.size(); ++idx) {
      RestoreConsumedDeathForRegMove(*cfg, &run_insns, idx, mm, call_used, spill_info,
                                     func_di_pairs, &blocks_with_cross_block_restore, &splits);
    }
    for (const LabelFreeRunInsn& entry : run_insns) {
      if (entry.modified) {
        cfg->rpo_blocks[entry.b].instructions[entry.i] = FormatInsnWithoutCallFusage(entry.parsed);
      }
    }
    run_start_b = run_end_b;
  }
  return splits;
}

// ============================================================================
// 2. `sched_model` + `local_alloc_model` Cross-Jump Prefix Selection
//    (`jump.c:1978, 2371-2563`, `sched.c:1451-1497, 2385-2428`,
//    `local-alloc.c:1211-1296, 1399, 1435-1563`).
// ============================================================================

struct PredCrossJumpSummary {
  size_t block_idx = 0;
  std::vector<Insn> active_insns;
  std::vector<InsnHardRegAccess> active_acc;
  std::vector<size_t> active_orig_idx;
  bool all_unit_latency = true;
  HardRegSet mem_load_written;
  HardRegSet all_written;
};

void RewriteHardRegInExpr(RtlExpr* expr, int hr, int pseudo, bool skip_integrated) {
  if (expr == nullptr) {
    return;
  }
  if (expr->IsHardReg() && expr->RegNo() == hr) {
    if (skip_integrated && expr->flags.integrated) {
      return;
    }
    expr->int_val = pseudo;
    expr->str_val.clear();
    expr->flags.integrated = false;
    return;
  }
  for (RtlExpr& child : expr->children) {
    RewriteHardRegInExpr(&child, hr, pseudo, skip_integrated);
  }
}

void RewriteHardRegInInsn(RtlPatternAndNotes* pn, int hr, int pseudo, bool skip_integrated,
                          bool rewrite_dest, bool rewrite_src) {
  if (pn->pattern.IsSet() && (!rewrite_dest || !rewrite_src)) {
    if (rewrite_dest) {
      RewriteHardRegInExpr(&pn->pattern.children[0], hr, pseudo, skip_integrated);
    }
    if (rewrite_src) {
      RewriteHardRegInExpr(&pn->pattern.children[1], hr, pseudo, skip_integrated);
    }
  } else {
    RewriteHardRegInExpr(&pn->pattern, hr, pseudo, skip_integrated);
  }
  for (RtlRegNote& note : pn->reg_notes) {
    if (note.kind == RtlMachineMode::kRegDead || note.kind == RtlMachineMode::kRegUnused) {
      RewriteHardRegInExpr(&note.datum, hr, pseudo, skip_integrated);
    }
  }
}

// Pure-forward `local_alloc_model` (`local-alloc.c:1211-1296, 1399, 1435-1563`)
// H0-vs-H1 verification: returns true iff `shared_first` kills a caller-saved
// GPR `dead_r` defined in every predecessor, some predecessor defines `dead_r`
// via an `IsMipsMatchScratchParallel` whose GPR scratch `scr_hr > dead_r`,
// and simulating `local_alloc_model` with `shared_first` placed in that
// predecessor assigns `p_dead -> dead_r` while preventing the scratch from
// colliding with `dead_r`.
bool VerifyLocalAllocScratchCrossJumpWitness(
    const RtlControlFlowGraph& cfg, absl::Span<const PredCrossJumpSummary> preds,
    const RtlPatternAndNotes& shared_first, const InsnHardRegAccess& shared_first_acc,
    const CompilationProfile& profile, const MipsTargetConfig& mips_cfg, const MachineModel& mm) {
  const HardRegSet fixed = FixedRegSet(mips_cfg);
  for (const RtlRegNote& note : shared_first.reg_notes) {
    if (note.kind != RtlMachineMode::kRegDead || !note.datum.IsHardReg()) {
      continue;
    }
    const int dead_r = note.datum.RegNo();
    if (dead_r < 2 || dead_r > 25 || fixed.TestBit(dead_r) || !mm.CallUsed(dead_r) ||
        !shared_first_acc.read_regs.TestBit(dead_r)) {
      continue;
    }
    bool all_preds_define = !preds.empty();
    std::optional<std::tuple<size_t, size_t, size_t>> witness_pred_def_scr;
    for (const PredCrossJumpSummary& pred : preds) {
      if (!pred.all_written.TestBit(dead_r)) {
        all_preds_define = false;
        break;
      }
      bool live_from_any_def = false;
      std::optional<std::pair<size_t, size_t>> def_and_scr_child;
      for (size_t i = 0; i < pred.active_insns.size(); ++i) {
        const RtlPatternAndNotes& pp = pred.active_insns[i].pn;
        if (pred.active_acc[i].written_regs.TestBit(dead_r)) {
          live_from_any_def = true;
          def_and_scr_child.reset();
          if (IsMipsMatchScratchParallel(pp.pattern) &&
              pp.pattern.children[0].SetDest().IsHardReg() &&
              pp.pattern.children[0].SetDest().RegNo() == dead_r) {
            for (const MipsMatchScratchSpec& scr :
                 CollectMipsMatchScratchSpecs(pp.pattern, mips_cfg)) {
              if (scr.reg_class == MipsRegClass::kGrRegs && scr.allocated_hard_reg > dead_r &&
                  scr.allocated_hard_reg <= 25 && !fixed.TestBit(scr.allocated_hard_reg) &&
                  mm.CallUsed(scr.allocated_hard_reg)) {
                def_and_scr_child = {pred.active_orig_idx[i], scr.parallel_child_idx};
                break;
              }
            }
          }
        } else if (HasRegDeadForRegno(pp, dead_r)) {
          live_from_any_def = false;
          def_and_scr_child.reset();
        }
      }
      if (!live_from_any_def) {
        all_preds_define = false;
        break;
      }
      if (def_and_scr_child.has_value() && !witness_pred_def_scr.has_value()) {
        witness_pred_def_scr = {pred.block_idx, def_and_scr_child->first,
                                def_and_scr_child->second};
      }
    }
    if (!all_preds_define || !witness_pred_def_scr.has_value()) {
      continue;
    }

    // Build H1 probe: move `shared_first` out of `join_b` into `witness_b`
    // (before any jump), lift `dead_r` on `[def_idx, shared_idx]` to virtual
    // pseudo `p_dead`, lift `shared_first`'s non-`dead_r` GPR dest to a
    // cross-block pseudo so `local_alloc_model` does not synthesize a spurious
    // hard-reg `phys_sugg` tie, and restore `match_scratch` clobbers to
    // `(scratch:M)`.
    const auto [witness_b, def_idx, scr_child_idx] = *witness_pred_def_scr;
    RtlControlFlowGraph probe = cfg;
    probe.pass = RtlPassKind::kSched;
    probe.sideband.reg_renumber.clear();
    std::optional<size_t> join_b_opt;
    if (probe.rpo_blocks[witness_b].successors.size() == 1) {
      const size_t join_b = probe.rpo_blocks[witness_b].successors[0];
      if (join_b < probe.rpo_blocks.size() && !probe.rpo_blocks[join_b].instructions.empty()) {
        join_b_opt = join_b;
        probe.rpo_blocks[join_b].instructions.erase(probe.rpo_blocks[join_b].instructions.begin());
        probe.rpo_blocks[join_b].SyncRtlInsnsFromInstructions();
      }
    }
    int shared_dst_hr = -1;
    if (shared_first.pattern.IsSet() && shared_first.pattern.SetDest().IsHardReg() &&
        !shared_first.pattern.SetDest().flags.integrated) {
      const int dr = shared_first.pattern.SetDest().RegNo();
      if (dr != dead_r && dr >= 2 && dr <= 25 && !fixed.TestBit(dr)) {
        shared_dst_hr = dr;
      }
    }
    RtlBasicBlock& pblk = probe.rpo_blocks[witness_b];
    size_t shared_idx = pblk.instructions.size();
    if (!pblk.instructions.empty() && IsSimpleUncondJumpInsn(pblk.instructions.back())) {
      --shared_idx;
    }
    pblk.instructions.insert(pblk.instructions.begin() + static_cast<ptrdiff_t>(shared_idx),
                             FormatInsnWithoutCallFusage(shared_first));
    for (size_t i = def_idx; i <= shared_idx; ++i) {
      auto parsed = ParsePatternAndNotes(pblk.instructions[i]);
      if (!parsed.ok()) {
        continue;
      }
      if (i == def_idx && parsed->pattern.op == RtlOp::kParallel) {
        RewriteHardRegInExpr(&parsed->pattern.children[0].children[0], dead_r, kProbePseudoBase,
                             /*skip_integrated=*/true);
        for (const MipsMatchScratchSpec& scr :
             CollectMipsMatchScratchSpecs(parsed->pattern, mips_cfg)) {
          if (scr.parallel_child_idx < parsed->pattern.children.size() &&
              parsed->pattern.children[scr.parallel_child_idx].op == RtlOp::kClobber &&
              !parsed->pattern.children[scr.parallel_child_idx].children.empty()) {
            RtlExpr s;
            s.op = RtlOp::kScratch;
            s.mode = scr.mode.mode;
            parsed->pattern.children[scr.parallel_child_idx].children[0] = std::move(s);
          }
        }
      } else {
        RewriteHardRegInInsn(&*parsed, dead_r, kProbePseudoBase, /*skip_integrated=*/true,
                             /*rewrite_dest=*/i<shared_idx, /*rewrite_src=*/i> def_idx);
        if (i == shared_idx && shared_dst_hr >= 0) {
          RewriteHardRegInInsn(&*parsed, shared_dst_hr, kProbePseudoBase + 1,
                               /*skip_integrated=*/true, /*rewrite_dest=*/true,
                               /*rewrite_src=*/false);
        }
      }
      pblk.instructions[i] = FormatInsnWithoutCallFusage(*parsed);
    }
    pblk.SyncRtlInsnsFromInstructions();
    if (shared_dst_hr >= 0 && join_b_opt.has_value()) {
      RtlBasicBlock& jblk = probe.rpo_blocks[*join_b_opt];
      for (std::string& jpat : jblk.instructions) {
        auto parsed = ParsePatternAndNotes(jpat);
        if (!parsed.ok()) {
          continue;
        }
        const bool writes_dst =
            parsed->pattern.IsSet() && TrueRegnum(parsed->pattern.SetDest()) == shared_dst_hr;
        RewriteHardRegInInsn(&*parsed, shared_dst_hr, kProbePseudoBase + 1,
                             /*skip_integrated=*/true, /*rewrite_dest=*/false,
                             /*rewrite_src=*/true);
        jpat = FormatInsnWithoutCallFusage(*parsed);
        if (writes_dst || HasRegDeadForRegno(*parsed, kProbePseudoBase + 1)) {
          break;
        }
      }
      jblk.SyncRtlInsnsFromInstructions();
    }

    ReconstructRtlLiveness(&probe, profile, {.reload_completed = false, .update_reg_notes = true});
    const MipsCfgRegAllocSummary summary = AnalyzeCfgForMipsRegAlloc(probe, probe, mips_cfg);
    const std::optional<LocalBlockAllocModel> model = BuildSingleBlockLocalAllocModel(
        witness_b, &probe, probe, mips_cfg, summary.live_at_any_block_start,
        summary.pseudo_summaries, summary.pseudo_modes, summary.float_pseudo_reg_classes,
        /*bump_caller_saves_refs=*/false, /*include_scratch_only_blocks=*/true);
    if (!model.has_value()) {
      continue;
    }
    absl::btree_map<int, int> sim_hr;
    absl::btree_map<std::pair<size_t, size_t>, int> sim_scratch_hr;
    SimulateLocalBlockAlloc(*model, /*custom_pass2_order=*/nullptr, &sim_hr, &sim_scratch_hr);
    const auto hr_it = sim_hr.find(kProbePseudoBase);
    const auto scr_it = sim_scratch_hr.find({def_idx, scr_child_idx});
    if (hr_it != sim_hr.end() && hr_it->second == dead_r && scr_it != sim_scratch_hr.end() &&
        scr_it->second != dead_r) {
      return true;
    }
  }
  return false;
}

// Mirrors `sched.c:1451-1497` + `jump.c:1978` (`find_cross_jump`): using
// `MachineModel` and `sched_model::Analyze`, returns `fp_idx + 1` when a join
// block prefix ends in a multi-cycle FP arithmetic consumer killing a
// caller-saved FPR defined by a multi-cycle FP op in every predecessor, and at
// least one predecessor scheduled that producer ahead of an independent
// unit-latency GPR ALU instruction.
size_t SelectSched2FpConsumerCrossJumpPrefixLen(absl::Span<const PredCrossJumpSummary> preds,
                                                const RtlControlFlowGraph& cfg,
                                                absl::Span<const RtlPatternAndNotes> shared_parsed,
                                                absl::Span<const RtlInsn> shared_rtl_insns,
                                                absl::Span<const InsnHardRegAccess> shared_access,
                                                const DepGraph& shared_graph, const RegFacts& facts,
                                                const MachineModel& mm) {
  auto is_non_volatile_store = [&](const RtlPatternAndNotes& pn) {
    if (mm.TypeOf(pn, Phase::kSched2) != InsnType::kStore) {
      return false;
    }
    bool has_vol = false;
    pn.pattern.Visit([&](const RtlExpr& n) {
      if (n.op == RtlOp::kMem && n.flags.volatil) {
        has_vol = true;
      }
    });
    return !has_vol;
  };
  for (size_t fp_idx = 0; fp_idx < shared_parsed.size(); ++fp_idx) {
    if (shared_access[fp_idx].is_call) {
      continue;
    }
    const bool is_fp_arith =
        !ExprHasMem(shared_parsed[fp_idx].pattern) && IsFpArithInsn(shared_parsed[fp_idx], mm);
    const bool is_fp_store = !is_fp_arith && is_non_volatile_store(shared_parsed[fp_idx]);
    if (!is_fp_arith && !is_fp_store) {
      continue;
    }
    bool prefix_ok = true;
    for (size_t k = 0; k < fp_idx && prefix_ok; ++k) {
      if (shared_access[k].is_call || (!is_fp_store && ExprHasMem(shared_parsed[k].pattern))) {
        prefix_ok = false;
        break;
      }
      if (HasDepPath(shared_graph, static_cast<int>(k), static_cast<int>(fp_idx))) {
        continue;
      }
      bool feeds_from_all_preds_dead_gpr = false;
      if (IsUnitLatencyGprAlu(shared_parsed[k], mm) ||
          (is_fp_store && is_non_volatile_store(shared_parsed[k]))) {
        for (const RtlRegNote& note : shared_parsed[k].reg_notes) {
          if (note.kind == RtlMachineMode::kRegDead && note.datum.IsHardReg()) {
            const int dg = note.datum.RegNo();
            if (dg >= 2 && dg < 32 && shared_access[k].read_regs.TestBit(dg) && !preds.empty() &&
                std::all_of(preds.begin(), preds.end(), [dg](const PredCrossJumpSummary& p) {
                  return p.all_written.TestBit(dg);
                })) {
              feeds_from_all_preds_dead_gpr = true;
              break;
            }
          }
        }
      }
      if (!feeds_from_all_preds_dead_gpr) {
        prefix_ok = false;
      }
    }
    if (!prefix_ok) {
      continue;
    }

    for (const RtlRegNote& note : shared_parsed[fp_idx].reg_notes) {
      if (note.kind != RtlMachineMode::kRegDead || !note.datum.IsHardReg()) {
        continue;
      }
      const int dead_fpr = note.datum.RegNo();
      if (dead_fpr < 32 || dead_fpr >= 52 || !shared_access[fp_idx].read_regs.TestBit(dead_fpr)) {
        continue;
      }
      bool written_in_prefix = false;
      for (size_t k = 0; k < fp_idx; ++k) {
        if (shared_access[k].written_regs.TestBit(dead_fpr)) {
          written_in_prefix = true;
          break;
        }
      }
      if (written_in_prefix) {
        continue;
      }

      bool all_preds_define_multicycle = !preds.empty();
      bool any_pred_hoisted_witness = false;
      for (const PredCrossJumpSummary& pred : preds) {
        std::optional<size_t> def_pos;
        for (size_t i = 0; i < pred.active_insns.size(); ++i) {
          const RtlPatternAndNotes& pp = pred.active_insns[i].pn;
          if (pred.active_acc[i].written_regs.TestBit(dead_fpr)) {
            const bool is_mc_fp_def = !IsMemLoadOrStoreInsn(pp, mm) &&
                                      !pred.active_acc[i].is_call &&
                                      mm.ResultReadyCost(pp, Phase::kSched2) > 1;
            def_pos = is_mc_fp_def ? std::optional<size_t>(i) : std::nullopt;
          } else if (HasRegDeadForRegno(pp, dead_fpr)) {
            def_pos.reset();
          }
        }
        if (!def_pos.has_value()) {
          all_preds_define_multicycle = false;
          break;
        }
        const DepGraph pred_graph =
            sched_model::Analyze(pred.active_insns, facts, mm, Phase::kSched2);
        for (size_t u = *def_pos + 1; u < pred.active_insns.size(); ++u) {
          if (IsUnitLatencyGprAlu(pred.active_insns[u].pn, mm) &&
              !HasDirectDepEdge(pred_graph, static_cast<int>(*def_pos), static_cast<int>(u))) {
            any_pred_hoisted_witness = true;
            break;
          }
        }
      }
      if (all_preds_define_multicycle && any_pred_hoisted_witness) {
        if (is_fp_store) {
          bool any_unach = false, all_exp_ach = true;
          for (const PredCrossJumpSummary& pred : preds) {
            const auto live = BuildBlockLiveAtEnd(cfg, pred.block_idx);
            const auto& pblk = cfg.rpo_blocks[pred.block_idx];
            if (!IsExpandedPredSched2Achievable(pblk, shared_parsed, shared_rtl_insns, 0, facts, mm,
                                                live)) {
              any_unach = true;
            }
            if (!IsExpandedPredSched2Achievable(pblk, shared_parsed, shared_rtl_insns, fp_idx + 1,
                                                facts, mm, live)) {
              all_exp_ach = false;
              break;
            }
          }
          if (!any_unach || !all_exp_ach) continue;
        }
        return fp_idx + 1;
      }
    }
  }
  return 0;
}

// Mirrors `sched.c:1451-1497, 2385-2428`: once a cross-jumped FP consumer is
// restored at `uncross_start`, sinks any Stage-1-displaced unit-latency GPR ALU
// instruction past an independent pure-FP arithmetic span back to immediately
// before its consumer (using `sched_model::Analyze` and `MachineModel`).
void SinkPreExistingGprAluPastFpArithInUncrossedPred(RtlBasicBlock* pred_blk, size_t uncross_start,
                                                     const RegFacts& facts, const MachineModel& mm,
                                                     const HardRegSet& call_used) {
  if (uncross_start < 2 || uncross_start >= pred_blk->instructions.size()) {
    return;
  }
  std::vector<Insn> blk_insns;
  std::vector<InsnHardRegAccess> blk_acc;
  blk_insns.reserve(pred_blk->instructions.size());
  blk_acc.reserve(pred_blk->instructions.size());
  for (size_t i = 0; i < pred_blk->instructions.size(); ++i) {
    auto p = ParsePatternAndNotes(pred_blk->instructions[i]);
    if (!p.ok()) {
      return;
    }
    blk_acc.push_back(CollectInsnHardRegAccess(*p, mm, call_used));
    const RtlInsn* rinsn = (i < pred_blk->rtl_insns.size()) ? &pred_blk->rtl_insns[i] : nullptr;
    blk_insns.push_back(MakeSchedInsn(std::move(*p), rinsn, static_cast<int>(i)));
  }

  for (size_t k = uncross_start; k > 0; --k) {
    const size_t idx = k - 1;
    if (!blk_acc[idx].valid || !IsUnitLatencyGprAlu(blk_insns[idx].pn, mm) ||
        (blk_acc[idx].written_regs.lo == 0 && blk_acc[idx].written_regs.hi == 0)) {
      continue;
    }
    for (size_t i = 0; i < blk_insns.size(); ++i) {
      blk_insns[i].luid = static_cast<int>(i);
    }
    const DepGraph graph = sched_model::Analyze(blk_insns, facts, mm, Phase::kSched2);
    size_t scan = idx + 1;
    bool saw_fp_arith = false;
    while (scan < uncross_start) {
      if (!blk_acc[scan].valid || ExprHasMem(blk_insns[scan].pn.pattern) || blk_acc[scan].is_call ||
          HasDirectDepEdge(graph, static_cast<int>(idx), static_cast<int>(scan)) ||
          HardRegSetIntersectsSpan(blk_acc[scan].written_regs, 1, 31)) {
        break;
      }
      if (IsFpArithInsn(blk_insns[scan].pn, mm)) {
        saw_fp_arith = true;
      }
      ++scan;
    }
    if (!saw_fp_arith || scan <= idx + 1 || (idx > 0 && scan < uncross_start)) {
      continue;
    }
    bool consumed_at_or_after = false;
    for (size_t c = scan; c < blk_acc.size(); ++c) {
      if (blk_acc[c].valid &&
          HardRegSetsIntersect(blk_acc[idx].written_regs, blk_acc[c].read_regs)) {
        consumed_at_or_after = true;
        break;
      }
    }
    if (!consumed_at_or_after) {
      continue;
    }
    auto rotate_move = [&](auto& vec) {
      std::rotate(vec.begin() + static_cast<ptrdiff_t>(idx),
                  vec.begin() + static_cast<ptrdiff_t>(idx + 1),
                  vec.begin() + static_cast<ptrdiff_t>(scan));
    };
    rotate_move(pred_blk->instructions);
    rotate_move(pred_blk->rtl_insns);
    rotate_move(blk_insns);
    rotate_move(blk_acc);
  }
}

// Mirrors `jump.c:1978` + `sched.c:1451-1497, 2385-2428`: evaluates a
// call-bearing shared prefix ending at `c_idx` (plus any dependent post-call
// unit-latency ALU chain), verifying predecessor dependence and
// `sched_model::IsAchievable(..., Phase::kSched2, ...)` when multi-cycle ops
// are present.
size_t SelectCallBearingCrossJumpPrefixLen(
    absl::Span<const PredCrossJumpSummary> preds, const RtlControlFlowGraph& cfg,
    absl::Span<const RtlPatternAndNotes> shared_parsed, absl::Span<const RtlInsn> shared_rtl_insns,
    absl::Span<const InsnHardRegAccess> shared_access, const DepGraph& shared_graph, size_t c_idx,
    const RegFacts& facts, const MachineModel& mm, bool runs_sched2) {
  if (c_idx > 0 && !runs_sched2) {
    HardRegSet call_arg_mask;
    for (int r : {4, 5, 6, 7, 44, 45, 46, 47}) {
      call_arg_mask.SetBit(r);
    }
    HardRegSet shared_written;
    for (size_t k = 0; k < c_idx; ++k) {
      shared_written.Ior(shared_access[k].written_regs);
    }
    bool any_pred_supplies_call_arg = false;
    for (const PredCrossJumpSummary& pred : preds) {
      HardRegSet live_args = pred.all_written;
      live_args.lo &= call_arg_mask.lo;
      live_args.hi &= call_arg_mask.hi;
      live_args.AndCompl(shared_written);
      if (live_args.lo != 0 || live_args.hi != 0) {
        any_pred_supplies_call_arg = true;
        break;
      }
    }
    if (!any_pred_supplies_call_arg &&
        !std::all_of(preds.begin(), preds.end(), [&](const PredCrossJumpSummary& pred) {
          return HardRegSetsIntersect(pred.all_written, shared_access[0].read_regs);
        })) {
      return 0;
    }
  }

  bool any_pre_call_multicycle = false;
  for (size_t k = 0; k < c_idx; ++k) {
    if (IsMemLoadOrStoreInsn(shared_parsed[k], mm) ||
        !HasDepPath(shared_graph, static_cast<int>(k), static_cast<int>(c_idx))) {
      return 0;
    }
    if (mm.ResultReadyCost(shared_parsed[k], Phase::kSched2) > 1) {
      any_pre_call_multicycle = true;
    }
  }

  size_t len = c_idx + 1;
  while (len < shared_parsed.size() && IsUnitLatencyGprAlu(shared_parsed[len], mm) &&
         HasDirectDepEdge(shared_graph, static_cast<int>(len - 1), static_cast<int>(len))) {
    ++len;
  }

  for (const PredCrossJumpSummary& pred : preds) {
    if (runs_sched2 && any_pre_call_multicycle && !pred.all_unit_latency) {
      const absl::btree_set<int> live_at_end = BuildBlockLiveAtEnd(cfg, pred.block_idx);
      if (!IsExpandedPredSched2Achievable(cfg.rpo_blocks[pred.block_idx], shared_parsed,
                                          shared_rtl_insns, len, facts, mm, live_at_end)) {
        return 0;
      }
    }
    if (!pred.all_unit_latency) {
      if (pred.active_insns.empty()) {
        return 0;
      }
      std::vector<Insn> trial = pred.active_insns;
      const int last_pred_idx = static_cast<int>(trial.size() - 1);
      const int call_trial_idx = static_cast<int>(trial.size() + c_idx);
      for (size_t k = 0; k <= c_idx; ++k) {
        const RtlInsn* rinsn = (k < shared_rtl_insns.size()) ? &shared_rtl_insns[k] : nullptr;
        trial.push_back(MakeSchedInsn(shared_parsed[k], rinsn, static_cast<int>(trial.size())));
      }
      const DepGraph trial_graph = sched_model::Analyze(trial, facts, mm, Phase::kSched2);
      if (!HasDepPath(trial_graph, last_pred_idx, call_trial_idx)) {
        return 0;
      }
    }
  }
  return len;
}

// Evaluates candidate shared prefix lengths `0..shared_insns.size()` using
// `sched_model::Analyze`, `sched_model::IsAchievable(kSched2)`, `MachineModel`,
// and `local_alloc_model` (`jump.c:1978, 2371-2563`, `sched.c:1451-1497`,
// `local-alloc.c:1211-1296, 1435-1563`).
size_t SelectSched2SafeSharedPrefixLen(
    const std::vector<size_t>& pred_indices, const RtlControlFlowGraph& cfg,
    absl::Span<const std::string> shared_insns, absl::Span<const RtlInsn> shared_rtl_insns,
    absl::Span<const std::string> epilogue_insns, const CompilationProfile& profile,
    const MipsTargetConfig& mips_cfg, const RegFacts& facts, const MachineModel& mm,
    const HardRegSet& call_used, bool runs_sched2, bool* out_fp_consumer_prefix = nullptr) {
  if (shared_insns.empty() || epilogue_insns.empty()) {
    return 0;
  }
  std::vector<RtlPatternAndNotes> shared_parsed;
  std::vector<InsnHardRegAccess> shared_access;
  std::vector<Insn> shared_sched;
  shared_parsed.reserve(shared_insns.size());
  shared_access.reserve(shared_insns.size());
  shared_sched.reserve(shared_insns.size());
  std::optional<size_t> last_call_idx;
  for (size_t k = 0; k < shared_insns.size(); ++k) {
    auto p = ParsePatternAndNotes(shared_insns[k]);
    if (!p.ok()) {
      return 0;
    }
    const InsnHardRegAccess acc = CollectInsnHardRegAccess(*p, mm, call_used);
    if (!acc.valid) {
      return 0;
    }
    if (acc.is_call) {
      last_call_idx = k;
    }
    const RtlInsn* rinsn = (k < shared_rtl_insns.size()) ? &shared_rtl_insns[k] : nullptr;
    shared_sched.push_back(MakeSchedInsn(*p, rinsn, static_cast<int>(k)));
    shared_access.push_back(acc);
    shared_parsed.push_back(std::move(*p));
  }
  const DepGraph shared_graph = sched_model::Analyze(shared_sched, facts, mm, Phase::kSched2);

  std::vector<PredCrossJumpSummary> preds;
  preds.reserve(pred_indices.size());
  for (size_t pred_b : pred_indices) {
    const auto& pred_blk = cfg.rpo_blocks[pred_b];
    PredCrossJumpSummary sum;
    sum.block_idx = pred_b;
    for (size_t i = 0; i < pred_blk.instructions.size(); ++i) {
      auto parsed = ParsePatternAndNotes(pred_blk.instructions[i]);
      if (!parsed.ok() || parsed->pattern.op == RtlOp::kNote ||
          IsEpilogueOrControlTopExpr(parsed->pattern)) {
        continue;
      }
      const InsnHardRegAccess acc = CollectInsnHardRegAccess(*parsed, mm, call_used);
      if (!acc.valid) {
        return 0;
      }
      if (!IsUnitLatencyGprAlu(*parsed, mm)) {
        sum.all_unit_latency = false;
      }
      if (mm.TypeOf(*parsed, Phase::kSched2) == InsnType::kLoad) {
        sum.mem_load_written.Ior(acc.written_regs);
      }
      sum.all_written.Ior(acc.written_regs);
      const RtlInsn* rinsn = (i < pred_blk.rtl_insns.size()) ? &pred_blk.rtl_insns[i] : nullptr;
      sum.active_orig_idx.push_back(i);
      sum.active_acc.push_back(acc);
      sum.active_insns.push_back(
          MakeSchedInsn(std::move(*parsed), rinsn, static_cast<int>(sum.active_insns.size())));
    }
    if (sum.active_insns.empty()) {
      return 0;
    }
    preds.push_back(std::move(sum));
  }

  if (last_call_idx.has_value()) {
    return SelectCallBearingCrossJumpPrefixLen(preds, cfg, shared_parsed, shared_rtl_insns,
                                               shared_access, shared_graph, *last_call_idx, facts,
                                               mm, runs_sched2);
  }

  // Case 2 (`sched.c:1488, 2385-2428` + `config/mips/mips.md:153-161`): shared
  // stores followed by a unit-latency GPR ALU feeding `epilogue_insns[0]`,
  // pinned behind the stores by a multi-cycle `kLoad` in every predecessor.
  if (shared_parsed.size() >= 2 &&
      mm.TypeOf(shared_parsed[0], Phase::kSched2) == InsnType::kStore) {
    size_t alu_idx = 0;
    while (alu_idx < shared_parsed.size() &&
           mm.TypeOf(shared_parsed[alu_idx], Phase::kSched2) == InsnType::kStore) {
      ++alu_idx;
    }
    auto epi_parsed = ParsePatternAndNotes(epilogue_insns.front());
    if (alu_idx >= 1 && alu_idx + 1 == shared_parsed.size() &&
        IsUnitLatencyGprAlu(shared_parsed[alu_idx], mm) && epi_parsed.ok()) {
      std::vector<Insn> alu_and_epi = {
          MakeSchedInsn(shared_parsed[alu_idx], nullptr, 0),
          MakeSchedInsn(*epi_parsed, nullptr, 1),
      };
      const DepGraph epi_graph = sched_model::Analyze(alu_and_epi, facts, mm, Phase::kSched2);
      if (HasDirectDepEdge(epi_graph, 0, 1)) {
        bool ok = true;
        for (size_t k = 0; k < alu_idx && ok; ++k) {
          ok = !HasDirectDepEdge(shared_graph, static_cast<int>(k), static_cast<int>(alu_idx));
        }
        for (const PredCrossJumpSummary& pred : preds) {
          if (!ok ||
              !HardRegSetsIntersect(pred.mem_load_written, shared_access[alu_idx].read_regs) ||
              !HardRegSetsIntersect(pred.all_written, shared_access[0].read_regs)) {
            ok = false;
            break;
          }
        }
        if (ok) {
          return shared_parsed.size();
        }
      }
    }
  }

  // Case 3 (`!runs_sched2` `-O1`): single non-volatile memory store consuming a
  // dying GPR defined by every predecessor's trailing unit-latency ALU insn.
  if (!runs_sched2 && mm.TypeOf(shared_parsed[0], Phase::kSched2) == InsnType::kStore) {
    bool has_vol_mem = false;
    shared_parsed[0].pattern.Visit([&](const RtlExpr& n) {
      if (n.op == RtlOp::kMem && n.flags.volatil) {
        has_vol_mem = true;
      }
    });
    if (!has_vol_mem) {
      for (const RtlRegNote& note : shared_parsed[0].reg_notes) {
        if (note.kind == RtlMachineMode::kRegDead && note.datum.IsHardReg()) {
          const int dead_r = note.datum.RegNo();
          if (dead_r >= 2 && dead_r < 32 && shared_access[0].read_regs.TestBit(dead_r) &&
              std::all_of(preds.begin(), preds.end(), [&](const PredCrossJumpSummary& pred) {
                return IsUnitLatencyGprAlu(pred.active_insns.back().pn, mm) &&
                       pred.active_acc.back().written_regs.TestBit(dead_r);
              })) {
            return 1;
          }
        }
      }
    }
  }

  // Case 4 (`runs_sched2`): multi-cycle FP consumer prefix.
  if (runs_sched2) {
    const size_t fp_prefix = SelectSched2FpConsumerCrossJumpPrefixLen(
        preds, cfg, shared_parsed, shared_rtl_insns, shared_access, shared_graph, facts, mm);
    if (fp_prefix > 0) {
      if (out_fp_consumer_prefix != nullptr) {
        *out_fp_consumer_prefix = true;
      }
      return fp_prefix;
    }
  }

  if (!IsUnitLatencyGprAlu(shared_parsed[0], mm)) {
    return 0;
  }

  // Case 5a (`local-alloc.c:1211-1296, 1399, 1435-1563`): `local_alloc_model`
  // scratch-conflict witness proving `shared_insns[0]` lived inside each pred.
  if (VerifyLocalAllocScratchCrossJumpWitness(cfg, preds, shared_parsed[0], shared_access[0],
                                              profile, mips_cfg, mm)) {
    return 1;
  }

  // Case 5a' (`!runs_sched2` `-O1`, `toplev.c:3105-3127`,
  // `jump.c:1978, 2371-2563`, `local-alloc.c:470-478`, `global.c:383-395`):
  // unit-latency GPR ALU consuming a dying allocatable GPR written by every
  // predecessor's trailing memory load (`InsnType::kLoad`). Without `sched2`,
  // `jump2` cross-jumps the trailing consumer after `reload`, stranding each
  // predecessor's local load result as a multi-block pseudo in `global_alloc`
  // (`UnCrossJumpJoinBlockPrefixes` emits a 2-alt `ChoicePoint`).
  if (!runs_sched2) {
    for (const RtlRegNote& note : shared_parsed[0].reg_notes) {
      if (note.kind == RtlMachineMode::kRegDead && note.datum.IsHardReg()) {
        const int dead_r = note.datum.RegNo();
        const bool is_alloc_gpr =
            dead_r >= 2 && dead_r <= 30 &&
            (dead_r <= 25 || (dead_r == 30 && !cfg.sideband.frame_pointer_needed));
        if (is_alloc_gpr && shared_access[0].read_regs.TestBit(dead_r) &&
            std::all_of(preds.begin(), preds.end(), [&](const PredCrossJumpSummary& pred) {
              return mm.TypeOf(pred.active_insns.back().pn, Phase::kSched2) == InsnType::kLoad &&
                     pred.active_acc.back().written_regs.TestBit(dead_r);
            })) {
          return 1;
        }
      }
    }
  }

  // Case 5b (`sched.c:1488, 2385-2428`): unit-latency GPR ALU chain fed by
  // every predecessor's trailing unit-latency ALU instruction, trimmed against
  // local-RMW boundaries.
  for (const PredCrossJumpSummary& pred : preds) {
    if (!IsUnitLatencyGprAlu(pred.active_insns.back().pn, mm)) {
      return 0;
    }
    std::vector<Insn> pair_insns = {
        MakeSchedInsn(pred.active_insns.back().pn, nullptr, 0),
        MakeSchedInsn(shared_parsed[0], nullptr, 1),
    };
    const DepGraph pair_graph = sched_model::Analyze(pair_insns, facts, mm, Phase::kSched2);
    if (!HasDirectDepEdge(pair_graph, 0, 1)) {
      return 0;
    }
  }

  size_t len = 1;
  while (len < shared_parsed.size() && IsUnitLatencyGprAlu(shared_parsed[len], mm) &&
         HasDirectDepEdge(shared_graph, static_cast<int>(len - 1), static_cast<int>(len))) {
    ++len;
  }
  std::vector<std::pair<RtlPatternAndNotes, InsnHardRegAccess>> epi_active;
  for (const std::string& pat : epilogue_insns) {
    auto parsed = ParsePatternAndNotes(pat);
    if (!parsed.ok() || parsed->pattern.op == RtlOp::kNote ||
        IsEpilogueOrControlTopExpr(parsed->pattern)) {
      continue;
    }
    const InsnHardRegAccess acc = CollectInsnHardRegAccess(*parsed, mm, call_used);
    if (acc.valid) {
      epi_active.emplace_back(std::move(*parsed), acc);
    }
  }
  auto check_nondead_rmw = [](const RtlPatternAndNotes& pn, const InsnHardRegAccess& acc,
                              int r) -> int {
    const bool reads_r = acc.read_regs.TestBit(r);
    const bool writes_r = acc.written_regs.TestBit(r);
    if (!reads_r && !writes_r) {
      return 0;
    }
    const bool is_integrated_dst =
        pn.pattern.IsSet() && pn.pattern.SetDest().IsReg() && pn.pattern.SetDest().flags.integrated;
    return (reads_r && writes_r && !is_integrated_dst && !HasRegDeadForRegno(pn, r)) ? 1 : -1;
  };
  while (len > 0) {
    HardRegSet prefix_written;
    for (size_t k = 0; k < len; ++k) {
      prefix_written.Ior(shared_access[k].written_regs);
    }
    bool conflicts_with_local_rmw = false;
    for (int r = 2; r <= 30 && !conflicts_with_local_rmw; ++r) {
      if ((r > 25 && (r != 30 || cfg.sideband.frame_pointer_needed)) ||
          !prefix_written.TestBit(r)) {
        continue;
      }
      int res = 0;
      for (size_t k = len; k < shared_parsed.size() && res == 0; ++k) {
        res = check_nondead_rmw(shared_parsed[k], shared_access[k], r);
      }
      for (const auto& [ep_pn, ep_acc] : epi_active) {
        if (res != 0) {
          break;
        }
        res = check_nondead_rmw(ep_pn, ep_acc, r);
      }
      if (res > 0) {
        conflicts_with_local_rmw = true;
      }
    }
    if (!conflicts_with_local_rmw) {
      break;
    }
    --len;
  }
  return len;
}

// ============================================================================
// 3. Decomposed `sched_model`-Verified Call-Arg Noop Move Restoration
//    (`jump.c:434-463`, `reload.c:5413-5592`, `config/mips/mips.c:2871-2902`,
//    `calls.c:1850-1874`, `sched.c:1488, 2385-2703`).
// ============================================================================

struct FlatCallPrefixInsn {
  size_t b = 0;
  size_t i = 0;
  RtlPatternAndNotes parsed;
  InsnHardRegAccess access;
  bool is_true_prologue_save = false;
};

struct InterveningBranch {
  size_t flat_idx = 0;
  std::vector<size_t> taken_targets;
};

struct EntryCallPrefix {
  std::vector<FlatCallPrefixInsn> insns;
  std::vector<InterveningBranch> intervening_branches;
  std::optional<size_t> first_call_flat;
  size_t call_b = 0;
  size_t call_i = 0;
  std::optional<size_t> ra_save_flat;
  int64_t min_prologue_save_off = std::numeric_limits<int64_t>::max();
  absl::btree_map<int, size_t> callee_save_flat;
};

struct CallArgCandidate {
  size_t copy_flat = 0;
  size_t copy_b = 0;
  size_t copy_i = 0;
  int saved_reg = -1;
  int arg_reg = -1;
  int saved_span = 1;
  int arg_span = 1;
  RtlMachineMode mode = RtlMachineMode::kSi;
  bool saved_reg_read_before_call = false;
};

bool IsNonUnchangingMemLoad(const RtlPatternAndNotes& pn, const MachineModel& mm) {
  if (mm.TypeOf(pn, Phase::kSched2) != InsnType::kLoad || !pn.pattern.IsSet() ||
      pn.pattern.SetDest().op == RtlOp::kMem) {
    return false;
  }
  bool has_varying_load = false;
  pn.pattern.SetSrc().Visit([&](const RtlExpr& n) {
    if ((n.op == RtlOp::kMem && !n.flags.unchanging) || n.op == RtlOp::kUnalignedLoad) {
      has_varying_load = true;
    }
  });
  return has_varying_load;
}

// Mirrors `reload.c:5413-5417` + `jump.c:452-454`: collects the label-less
// fallthrough run from block 0 through the first `CALL_INSN`.
std::optional<EntryCallPrefix> CollectEntryCallPrefix(const RtlControlFlowGraph& cfg,
                                                      const MachineModel& mm,
                                                      const HardRegSet& call_used) {
  EntryCallPrefix prefix;
  HardRegSet written_so_far;
  for (size_t b = 0; b < cfg.rpo_blocks.size(); ++b) {
    if (b > 0) {
      const auto& prev_succs = cfg.rpo_blocks[b - 1].successors;
      if (cfg.rpo_blocks[b].has_label ||
          std::find(prev_succs.begin(), prev_succs.end(), b) == prev_succs.end()) {
        break;
      }
    }
    const RtlBasicBlock& blk = cfg.rpo_blocks[b];
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      auto parsed = ParsePatternAndNotes(blk.instructions[i]);
      if (!parsed.ok()) {
        return std::nullopt;
      }
      const InsnHardRegAccess acc = CollectInsnHardRegAccess(*parsed, mm, call_used);
      bool is_prologue_save = false;
      if (!prefix.first_call_flat.has_value()) {
        if (IsAnyJumpOrReturnTopExpr(parsed->pattern)) {
          if (!IsCondJumpExpr(parsed->pattern)) {
            return std::nullopt;
          }
          InterveningBranch br{.flat_idx = prefix.insns.size()};
          for (size_t succ : blk.successors) {
            if (succ != b + 1) {
              br.taken_targets.push_back(succ);
            }
          }
          prefix.intervening_branches.push_back(std::move(br));
          written_so_far.Ior(acc.written_regs);
          prefix.insns.push_back(FlatCallPrefixInsn{b, i, std::move(*parsed), acc, false});
          break;
        }
        if (acc.is_call) {
          prefix.first_call_flat = prefix.insns.size();
          prefix.call_b = b;
          prefix.call_i = i;
        } else {
          if (b == 0) {
            int saved_reg = -1;
            int64_t sp_off = 0;
            if (IsPrologueStackRegSave(parsed->pattern, &saved_reg, &sp_off) &&
                IsMipsCalleeSavedOrRaReg(saved_reg) &&
                (saved_reg == kReturnAddressRegno || !written_so_far.TestBit(saved_reg))) {
              is_prologue_save = true;
              prefix.min_prologue_save_off = std::min(prefix.min_prologue_save_off, sp_off);
              if (saved_reg == kReturnAddressRegno && !prefix.ra_save_flat.has_value()) {
                prefix.ra_save_flat = prefix.insns.size();
              } else if (IsMipsCalleeSavedReg(saved_reg)) {
                const int save_span =
                    std::max(1, mm.HardRegNRegs(saved_reg, parsed->pattern.SetSrc().mode));
                for (int off = 0; off < save_span; ++off) {
                  prefix.callee_save_flat.try_emplace(saved_reg + off, prefix.insns.size());
                }
              }
            }
          }
          written_so_far.Ior(acc.written_regs);
        }
      }
      prefix.insns.push_back(FlatCallPrefixInsn{b, i, std::move(*parsed), acc, is_prologue_save});
    }
    if (prefix.first_call_flat.has_value()) {
      break;
    }
  }
  if (!prefix.first_call_flat.has_value() || !prefix.ra_save_flat.has_value() ||
      prefix.insns.size() < 4) {
    return std::nullopt;
  }
  return prefix;
}

// Mirrors `reload.c:5413-5592` (`find_equiv_reg`) + `config/mips/mips.c:2871-2902`
// (`function_arg`): collects candidate `(set saved_reg arg_reg)` copies whose
// subsequent `(set arg_reg saved_reg)` before the first call could have been
// deleted by `jump.c:434-463`.
std::vector<CallArgCandidate> CollectCallArgNoopMoveCandidates(
    const RtlControlFlowGraph& cfg, const EntryCallPrefix& prefix, const MachineModel& mm,
    const HardRegSet& call_used, HardRegSet* out_arg_gpr_live, HardRegSet* out_arg_word_fpr,
    HardRegSet* out_arg_gpr_saved) {
  const size_t call_flat = *prefix.first_call_flat;
  HardRegSet read_after_first_call;
  for (size_t i = call_flat + 1; i < prefix.insns.size(); ++i) {
    read_after_first_call.Ior(prefix.insns[i].access.read_regs);
  }
  auto accumulate_block_reads = [&](size_t b) {
    for (const std::string& pat : cfg.rpo_blocks[b].instructions) {
      if (auto p = ParsePatternAndNotes(pat); p.ok()) {
        const InsnHardRegAccess acc = CollectInsnHardRegAccess(*p, mm, call_used);
        if (acc.valid) {
          read_after_first_call.Ior(acc.read_regs);
        }
      }
    }
  };
  if (prefix.call_b == 0) {
    for (size_t b = 1; b < cfg.rpo_blocks.size(); ++b) {
      accumulate_block_reads(b);
    }
  } else {
    std::vector<bool> visited(cfg.rpo_blocks.size(), false);
    std::vector<size_t> worklist;
    auto push_succs = [&](size_t b) {
      for (size_t succ : cfg.rpo_blocks[b].successors) {
        if (succ < cfg.rpo_blocks.size() && !visited[succ]) {
          visited[succ] = true;
          worklist.push_back(succ);
        }
      }
    };
    push_succs(prefix.call_b);
    while (!worklist.empty()) {
      const size_t cur = worklist.back();
      worklist.pop_back();
      accumulate_block_reads(cur);
      push_succs(cur);
    }
  }

  auto find_live_def_before_call = [&](int r) -> std::optional<size_t> {
    std::optional<size_t> last_def;
    for (size_t i = 0; i < call_flat; ++i) {
      if (prefix.insns[i].access.written_regs.TestBit(r)) {
        last_def = i;
      }
    }
    if (!last_def.has_value()) {
      return std::nullopt;
    }
    for (size_t k = *last_def + 1; k < call_flat; ++k) {
      if (HasRegDeadForRegno(prefix.insns[k].parsed, r)) {
        return std::nullopt;
      }
    }
    return last_def;
  };
  for (int r = 4; r <= 7; ++r) {
    if (find_live_def_before_call(r).has_value()) {
      out_arg_gpr_live->SetBit(r);
    }
  }
  auto def_is_df = [&](size_t idx) {
    const RtlExpr& def_pat = prefix.insns[idx].parsed.pattern;
    return def_pat.IsSet() && def_pat.SetDest().mode == RtlMachineMode::kDf;
  };
  if (const std::optional<size_t> f12_def = find_live_def_before_call(44); f12_def.has_value()) {
    const bool f12_df = def_is_df(*f12_def);
    out_arg_word_fpr->SetBit(4);
    if (!mm.Target64Bit() && f12_df) {
      out_arg_word_fpr->SetBit(5);
    }
    if (const std::optional<size_t> f14_def = find_live_def_before_call(46); f14_def.has_value()) {
      const bool f14_df = def_is_df(*f14_def);
      if (mm.Target64Bit()) {
        out_arg_word_fpr->SetBit(5);
      } else {
        out_arg_word_fpr->SetBit(f12_df ? 6 : 5);
        if (f14_df) {
          out_arg_word_fpr->SetBit(6);
          out_arg_word_fpr->SetBit(7);
        }
      }
    }
  }

  auto reg_live_at_block_start = [&](size_t target_b, int regno) -> bool {
    const auto it = cfg.sideband.basic_block_live_at_start.find(static_cast<int>(target_b));
    return it != cfg.sideband.basic_block_live_at_start.end() && it->second.contains(regno);
  };

  std::vector<CallArgCandidate> candidates;
  for (size_t i = 0; i < call_flat; ++i) {
    const RtlExpr& pat = prefix.insns[i].parsed.pattern;
    if (!IsNormalNonJumpNonCallInsn(pat) || !pat.IsSet() || pat.SetDest().op != RtlOp::kReg ||
        pat.SetSrc().op != RtlOp::kReg) {
      continue;
    }
    const RtlMachineMode mode = pat.SetDest().mode;
    if (mode != pat.SetSrc().mode || (mode != RtlMachineMode::kSi && mode != RtlMachineMode::kSf &&
                                      mode != RtlMachineMode::kDi && mode != RtlMachineMode::kDf)) {
      continue;
    }
    const int saved_reg = pat.SetDest().RegNo();
    const int arg_reg = pat.SetSrc().RegNo();
    const int saved_span = std::max(1, mm.HardRegNRegs(saved_reg, mode));
    const int arg_span = std::max(1, mm.HardRegNRegs(arg_reg, mode));
    if (!IsMipsCalleeSavedReg(saved_reg) || arg_reg < 4 || arg_reg + arg_span - 1 > 7 ||
        (saved_span == 2 && !IsMipsCalleeSavedReg(saved_reg + 1)) ||
        HasRegDeadForRegno(prefix.insns[i].parsed, arg_reg)) {
      continue;
    }

    bool valid = true;
    bool saved_reg_read_before_call = false;
    for (int off = 0; off < saved_span && valid; ++off) {
      const int sr = saved_reg + off;
      if (!read_after_first_call.TestBit(sr)) {
        valid = false;
        break;
      }
      for (size_t k = i + 1; k < call_flat; ++k) {
        if (prefix.insns[k].access.written_regs.TestBit(sr)) {
          valid = false;
          break;
        }
        if (prefix.insns[k].access.read_regs.TestBit(sr)) {
          saved_reg_read_before_call = true;
        }
      }
    }
    for (int off = 0; off < arg_span && valid; ++off) {
      const int ar = arg_reg + off;
      if (out_arg_word_fpr->TestBit(ar)) {
        valid = false;
        break;
      }
      for (size_t k = 0; k < call_flat && valid; ++k) {
        if (k < i && prefix.insns[k].access.written_regs.TestBit(ar)) {
          valid = false;
        } else if (k > i && (prefix.insns[k].access.written_regs.TestBit(ar) ||
                             prefix.insns[k].access.read_regs.TestBit(ar))) {
          valid = false;
        }
      }
      for (const InterveningBranch& br : prefix.intervening_branches) {
        if (br.flat_idx > i && br.flat_idx < call_flat) {
          for (size_t target_b : br.taken_targets) {
            if (reg_live_at_block_start(target_b, ar)) {
              valid = false;
            }
          }
        }
      }
    }
    if (!valid) {
      continue;
    }
    candidates.push_back(CallArgCandidate{i, prefix.insns[i].b, prefix.insns[i].i, saved_reg,
                                          arg_reg, saved_span, arg_span, mode,
                                          saved_reg_read_before_call});
    for (int off = 0; off < arg_span; ++off) {
      out_arg_gpr_saved->SetBit(arg_reg + off);
    }
  }
  return candidates;
}

// Evaluates ABI call-argument witnesses (`config/mips/mips.c:2871-2902`,
// `sched.c:1488`) to decide whether candidate `cand` must be restored before
// the first call.
bool ShouldRestoreCallArgCandidate(const RtlControlFlowGraph& cfg, const EntryCallPrefix& prefix,
                                   const CallArgCandidate& cand, const HardRegSet& arg_gpr_live,
                                   const HardRegSet& arg_word_fpr, const HardRegSet& arg_gpr_saved,
                                   bool ra_sank_into_indirect_load_shadow, const MachineModel& mm,
                                   bool runs_sched2) {
  const RtlBasicBlock& call_blk = cfg.rpo_blocks[prefix.call_b];
  const bool has_explicit_fusage = prefix.call_i < call_blk.rtl_insns.size() &&
                                   call_blk.rtl_insns[prefix.call_i].has_explicit_call_fusage;
  if (has_explicit_fusage) {
    const auto& fu = call_blk.rtl_insns[prefix.call_i].call_fusage;
    const bool in_call_fusage = std::any_of(fu.begin(), fu.end(), [&](const RtlExpr& existing) {
      return existing.op == RtlOp::kUse && !existing.children.empty() &&
             existing.children[0].op == RtlOp::kReg && existing.children[0].RegNo() == cand.arg_reg;
    });
    if (!in_call_fusage) {
      return false;
    }
  }

  const size_t call_flat = *prefix.first_call_flat;
  int64_t call_arg_bytes = 0;
  prefix.insns[call_flat].parsed.pattern.Visit([&call_arg_bytes](const RtlExpr& n) {
    if (n.op == RtlOp::kCall && n.children.size() >= 2 && n.children[1].op == RtlOp::kConstInt) {
      call_arg_bytes = std::max(call_arg_bytes, n.children[1].int_val);
    }
  });

  bool save_hoisted_before_ra = false;
  if (prefix.call_b == 0 && !ra_sank_into_indirect_load_shadow &&
      !cand.saved_reg_read_before_call) {
    for (int off = 0; off < cand.saved_span; ++off) {
      const auto it = prefix.callee_save_flat.find(cand.saved_reg + off);
      if (it == prefix.callee_save_flat.end() || it->second >= *prefix.ra_save_flat ||
          it->second >= cand.copy_flat) {
        continue;
      }
      bool preceded_by_non_copy_gpr_alu = false;
      if (runs_sched2 && cand.saved_reg >= 32 && call_arg_bytes <= 16) {
        for (size_t k = 0; k < it->second; ++k) {
          const RtlExpr& kp = prefix.insns[k].parsed.pattern;
          if (IsUnitLatencyGprAlu(prefix.insns[k].parsed, mm) &&
              !prefix.insns[k].is_true_prologue_save && kp.IsSet() && kp.SetDest().IsHardReg() &&
              kp.SetDest().RegNo() >= 2 && kp.SetDest().RegNo() < 29 && !kp.SetSrc().IsHardReg()) {
            preceded_by_non_copy_gpr_alu = true;
            break;
          }
        }
      }
      if (!preceded_by_non_copy_gpr_alu) {
        save_hoisted_before_ra = true;
      }
    }
  }

  bool arg6_written_as_8byte = false;
  if (!mm.Target64Bit() && arg_gpr_live.TestBit(6) && arg_gpr_live.TestBit(7)) {
    for (size_t k = call_flat; k > 0; --k) {
      if (prefix.insns[k - 1].access.written_regs.TestBit(6) ||
          prefix.insns[k - 1].access.written_regs.TestBit(7)) {
        const RtlExpr& kp = prefix.insns[k - 1].parsed.pattern;
        arg6_written_as_8byte =
            kp.IsSet() && kp.SetDest().IsHardReg() && kp.SetDest().RegNo() == 6 &&
            (kp.SetDest().mode == RtlMachineMode::kDf || kp.SetDest().mode == RtlMachineMode::kDi);
        break;
      }
    }
  }

  bool higher_arg_written = false;
  for (int r = cand.arg_reg + cand.arg_span; r <= 7; ++r) {
    if (cand.arg_reg == 5 && cand.arg_span == 1 && arg6_written_as_8byte) {
      break;
    }
    if (arg_gpr_live.TestBit(r)) {
      higher_arg_written = true;
    }
  }
  for (int r = 4; r < cand.arg_reg; ++r) {
    if (cand.arg_span == 2 && cand.arg_reg == 6 && r == 5) {
      continue;
    }
    if (!arg_gpr_live.TestBit(r) && !arg_gpr_saved.TestBit(r) && !arg_word_fpr.TestBit(r)) {
      return false;
    }
  }
  return (prefix.call_b == 0) ? (save_hoisted_before_ra || higher_arg_written)
                              : (has_explicit_fusage || higher_arg_written);
}

// Mirrors `sched.c:2385-2703` + `config/mips/mips.md:153-163`: scans adjacent
// post-`sw $ra` pre-call pairs `(k, k + 1)` and probes `[k, fpr_moves, k + 1]`
// via `MachineModel`, `sched_model::Analyze`, and
// `sched_model::IsAchievable(..., Phase::kSched2, ...)` to detect a multi-cycle
// non-memory `kLoad` (`const_double`) -> FP-arith stall slot where `sched2`
// schedules independent ready `kXfer` FPR->GPR argument copies while rejecting
// head placement.
std::optional<size_t> FindPostRaSched2XferStallInsertPos(
    const RtlBasicBlock& call_blk, const EntryCallPrefix& prefix, size_t limit_pos,
    absl::Span<const RtlPatternAndNotes> fpr_move_pns, const RegFacts& facts,
    const MachineModel& mm, const absl::btree_set<int>& live_at_end) {
  const size_t win_lo = *prefix.ra_save_flat + 1;
  if (fpr_move_pns.empty() || win_lo + 1 >= limit_pos) {
    return std::nullopt;
  }
  for (size_t k = win_lo; k + 1 < limit_pos; ++k) {
    const RtlPatternAndNotes& p0 = prefix.insns[k].parsed;
    const RtlPatternAndNotes& p1 = prefix.insns[k + 1].parsed;
    if (mm.TypeOf(p0, Phase::kSched2) != InsnType::kLoad || ExprHasMem(p0.pattern) ||
        mm.ResultReadyCost(p0, Phase::kSched2) <= 1 || !IsFpArithInsn(p1, mm)) {
      continue;
    }
    const RtlInsn* r0 = (k < call_blk.rtl_insns.size()) ? &call_blk.rtl_insns[k] : nullptr;
    const RtlInsn* r1 = (k + 1 < call_blk.rtl_insns.size()) ? &call_blk.rtl_insns[k + 1] : nullptr;
    std::vector<Insn> head_win;
    std::vector<Insn> stall_win;
    head_win.reserve(fpr_move_pns.size() + 2);
    stall_win.reserve(fpr_move_pns.size() + 2);
    for (const RtlPatternAndNotes& mv : fpr_move_pns) {
      head_win.push_back(MakeSchedInsn(mv, nullptr, static_cast<int>(head_win.size())));
    }
    head_win.push_back(MakeSchedInsn(p0, r0, static_cast<int>(head_win.size())));
    head_win.push_back(MakeSchedInsn(p1, r1, static_cast<int>(head_win.size())));

    stall_win.push_back(MakeSchedInsn(p0, r0, 0));
    for (const RtlPatternAndNotes& mv : fpr_move_pns) {
      stall_win.push_back(MakeSchedInsn(mv, nullptr, static_cast<int>(stall_win.size())));
    }
    const int p1_idx = static_cast<int>(stall_win.size());
    stall_win.push_back(MakeSchedInsn(p1, r1, p1_idx));

    const DepGraph stall_graph = sched_model::Analyze(stall_win, facts, mm, Phase::kSched2);
    if (!HasDirectDepEdge(stall_graph, 0, p1_idx)) {
      continue;
    }
    bool moves_indep = true;
    for (int m = 1; m < p1_idx; ++m) {
      if (HasDirectDepEdge(stall_graph, 0, m) || HasDirectDepEdge(stall_graph, m, p1_idx)) {
        moves_indep = false;
        break;
      }
    }
    if (!moves_indep) {
      continue;
    }
    if (!sched_model::IsAchievable(head_win, facts, mm, Phase::kSched2, live_at_end) &&
        sched_model::IsAchievable(stall_win, facts, mm, Phase::kSched2, live_at_end)) {
      return k + 1;
    }
  }
  return std::nullopt;
}

// Mirrors `sched.c:1382, 2385-2703` + `calls.c:1850-1874`: restores `REG_DEAD`
// on each selected copy and inserts the restored `(set arg_reg saved_reg)`
// moves at their `sched_model::IsAchievable(kSched2)`-verified positions.
void SelectCallArgInsertPosAndApply(RtlControlFlowGraph* cfg, EntryCallPrefix* prefix,
                                    absl::Span<const CallArgCandidate> selected,
                                    const RegFacts& facts, const MachineModel& mm,
                                    bool runs_sched2) {
  RtlBasicBlock& call_blk = cfg->rpo_blocks[prefix->call_b];
  if (call_blk.rtl_insns.size() != call_blk.instructions.size()) {
    call_blk.SyncRtlInsnsFromInstructions();
  }
  const absl::btree_set<int> live_at_end = BuildBlockLiveAtEnd(*cfg, prefix->call_b);

  std::vector<std::string> restored_moves;
  std::vector<std::string> restored_fpr_moves;
  std::vector<RtlPatternAndNotes> restored_fpr_pns;
  std::vector<std::string> post_ra_stalled_moves;
  bool any_restored_fpr_src = false;
  size_t max_cand_copy_flat = 0;
  std::optional<size_t> max_same_blk_copy_i;
  int min_restored_arg_reg = 8;
  HardRegSet restored_touched_regs;

  for (const CallArgCandidate& cand : selected) {
    RtlBasicBlock& copy_blk = cfg->rpo_blocks[cand.copy_b];
    if (copy_blk.rtl_insns.size() != copy_blk.instructions.size()) {
      copy_blk.SyncRtlInsnsFromInstructions();
    }
    if (!HasRegDeadForRegno(prefix->insns[cand.copy_flat].parsed, cand.arg_reg)) {
      prefix->insns[cand.copy_flat].parsed.reg_notes.insert(
          prefix->insns[cand.copy_flat].parsed.reg_notes.begin(),
          MakeRegDeadNote(MakeGccHardReg(cand.mode, cand.arg_reg)));
      copy_blk.instructions[cand.copy_i] =
          FormatInsnWithoutCallFusage(prefix->insns[cand.copy_flat].parsed);
      copy_blk.rtl_insns[cand.copy_i].canonical_pattern = copy_blk.instructions[cand.copy_i];
    }

    RtlPatternAndNotes move_pat;
    move_pat.pattern = RtlExpr::MakeSet(MakeGccHardReg(cand.mode, cand.arg_reg),
                                        MakeGccHardReg(cand.mode, cand.saved_reg));
    std::string formatted = FormatInsnWithoutCallFusage(move_pat);

    // Check via `MachineModel::ResultReadyCost` (`config/mips/mips.md:163`,
    // `sched.c:1382`) and `sched_model::IsAchievable(kSched2)` whether `sw $ra`
    // lies inside `copy_flat`'s ready-latency shadow so `mfc1` stalls past `sw $ra`.
    bool fpr_stalled_past_ra = false;
    if (runs_sched2 && prefix->call_b == 0) {
      const int copy_ready =
          mm.ResultReadyCost(prefix->insns[cand.copy_flat].parsed, Phase::kSched2);
      if (copy_ready > 1 && *prefix->ra_save_flat > cand.copy_flat &&
          *prefix->ra_save_flat < cand.copy_flat + static_cast<size_t>(copy_ready)) {
        std::vector<Insn> pre_ra_win;
        for (size_t k = cand.copy_flat; k <= *prefix->ra_save_flat; ++k) {
          if (k == *prefix->ra_save_flat) {
            pre_ra_win.push_back(
                MakeSchedInsn(move_pat, nullptr, static_cast<int>(pre_ra_win.size())));
          }
          pre_ra_win.push_back(
              MakeSchedInsn(prefix->insns[k].parsed, nullptr, static_cast<int>(pre_ra_win.size())));
        }
        fpr_stalled_past_ra =
            !sched_model::IsAchievable(pre_ra_win, facts, mm, Phase::kSched2, live_at_end);
      }
    }

    if (fpr_stalled_past_ra) {
      post_ra_stalled_moves.push_back(std::move(formatted));
      continue;
    }
    if (cand.saved_reg >= 32) {
      restored_fpr_moves.push_back(std::move(formatted));
      restored_fpr_pns.push_back(std::move(move_pat));
      any_restored_fpr_src = true;
    } else {
      restored_moves.push_back(std::move(formatted));
    }
    max_cand_copy_flat = std::max(max_cand_copy_flat, cand.copy_flat);
    if (cand.copy_b == prefix->call_b) {
      max_same_blk_copy_i = max_same_blk_copy_i.has_value()
                                ? std::max(*max_same_blk_copy_i, cand.copy_i)
                                : cand.copy_i;
    }
    min_restored_arg_reg = std::min(min_restored_arg_reg, cand.arg_reg);
    for (int off = 0; off < cand.arg_span; ++off) {
      restored_touched_regs.SetBit(cand.arg_reg + off);
    }
    for (int off = 0; off < cand.saved_span; ++off) {
      restored_touched_regs.SetBit(cand.saved_reg + off);
    }
  }

  auto insert_moves_at = [&](size_t pos, const std::vector<std::string>& moves) {
    if (moves.empty()) {
      return;
    }
    std::vector<RtlInsn> rtl_insns;
    rtl_insns.reserve(moves.size());
    for (const std::string& pat_str : moves) {
      RtlInsn insn;
      insn.canonical_pattern = pat_str;
      insn.is_synthetic_rtl_expansion = true;
      rtl_insns.push_back(std::move(insn));
    }
    call_blk.instructions.insert(call_blk.instructions.begin() + static_cast<ptrdiff_t>(pos),
                                 moves.begin(), moves.end());
    call_blk.rtl_insns.insert(call_blk.rtl_insns.begin() + static_cast<ptrdiff_t>(pos),
                              std::make_move_iterator(rtl_insns.begin()),
                              std::make_move_iterator(rtl_insns.end()));
  };
  auto flush_fpr_moves = [&]() {
    for (std::string& m : restored_fpr_moves) {
      restored_moves.push_back(std::move(m));
    }
    restored_fpr_moves.clear();
  };
  auto is_outgoing_arg_store = [&](const FlatCallPrefixInsn& entry, bool skip_prologue) {
    int64_t sp_off = 0;
    return (!skip_prologue || !entry.is_true_prologue_save) &&
           IsSpStackStore(entry.parsed.pattern, &sp_off) && sp_off >= 16 &&
           sp_off < prefix->min_prologue_save_off;
  };
  auto is_indep_arg_alu = [&](const FlatCallPrefixInsn& entry, int min_arg_reg) {
    const RtlExpr& ppat = entry.parsed.pattern;
    return IsUnitLatencyGprAlu(entry.parsed, mm) && ppat.IsSet() &&
           ppat.SetDest().op == RtlOp::kReg && ppat.SetDest().RegNo() >= min_arg_reg &&
           ppat.SetDest().RegNo() <= 7 &&
           !HardRegSetsIntersect(entry.access.read_regs, restored_touched_regs) &&
           !HardRegSetsIntersect(entry.access.written_regs, restored_touched_regs);
  };

  std::vector<std::pair<size_t, std::vector<std::string>>> pending_inserts;
  auto apply_pending_inserts = [&]() {
    std::stable_sort(pending_inserts.begin(), pending_inserts.end(),
                     [](const auto& a, const auto& b) { return a.first > b.first; });
    for (const auto& [pos, moves] : pending_inserts) {
      insert_moves_at(pos, moves);
    }
  };

  if (!post_ra_stalled_moves.empty()) {
    size_t post_ra_pos = *prefix->ra_save_flat + 1;
    for (size_t k = *prefix->ra_save_flat + 1; k < prefix->call_i; ++k) {
      if (prefix->insns[k].is_true_prologue_save) {
        post_ra_pos = k + 1;
      }
    }
    pending_inserts.emplace_back(post_ra_pos, std::move(post_ra_stalled_moves));
  }
  if (restored_moves.empty() && restored_fpr_moves.empty()) {
    apply_pending_inserts();
    return;
  }

  size_t insert_pos = prefix->call_i;
  if (prefix->call_b == 0) {
    while (insert_pos > max_cand_copy_flat + 1 &&
           is_outgoing_arg_store(prefix->insns[insert_pos - 1], /*skip_prologue=*/true)) {
      --insert_pos;
    }
    if (runs_sched2 && *prefix->ra_save_flat > max_cand_copy_flat &&
        *prefix->ra_save_flat < insert_pos) {
      const std::optional<size_t> post_ra_xfer_stall_pos = FindPostRaSched2XferStallInsertPos(
          call_blk, *prefix, insert_pos, restored_fpr_pns, facts, mm, live_at_end);
      if (post_ra_xfer_stall_pos.has_value()) {
        pending_inserts.emplace_back(*post_ra_xfer_stall_pos, std::move(restored_fpr_moves));
        restored_fpr_moves.clear();
      } else {
        flush_fpr_moves();
      }
      if (restored_moves.empty()) {
        apply_pending_inserts();
        return;
      }
      const bool fpr_still_in_restored =
          any_restored_fpr_src && !post_ra_xfer_stall_pos.has_value();
      bool saw_varying_load_after_ra = false;
      for (size_t k = *prefix->ra_save_flat + 1; k < insert_pos; ++k) {
        if (IsNonUnchangingMemLoad(prefix->insns[k].parsed, mm)) {
          saw_varying_load_after_ra = true;
          break;
        }
      }
      if (!saw_varying_load_after_ra) {
        insert_pos = *prefix->ra_save_flat;
        while (insert_pos > max_cand_copy_flat + 1) {
          const FlatCallPrefixInsn& prev_entry = prefix->insns[insert_pos - 1];
          if (prev_entry.is_true_prologue_save ||
              (fpr_still_in_restored && is_indep_arg_alu(prev_entry, 4))) {
            --insert_pos;
          } else {
            break;
          }
        }
        // Mirrors `sched.c:2385-2703` + `config/mips/mips.md:142-151`: when an
        // independent multi-cycle `kLoad` (such as an incoming stack-arg load
        // paired with its prologue save) precedes `insert_pos`, `sched2` fills
        // its `ready_cost - 1` memory-unit blockage cycles with trailing moves
        // and schedules earlier call-arg moves ahead of the load group.
        if (!fpr_still_in_restored && restored_moves.size() >= 2 &&
            insert_pos > max_cand_copy_flat + 1) {
          const FlatCallPrefixInsn& load_entry = prefix->insns[insert_pos - 1];
          const int load_ready = mm.ResultReadyCost(load_entry.parsed, Phase::kSched2);
          if (mm.TypeOf(load_entry.parsed, Phase::kSched2) == InsnType::kLoad && load_ready > 1 &&
              !HardRegSetsIntersect(load_entry.access.read_regs, restored_touched_regs) &&
              !HardRegSetsIntersect(load_entry.access.written_regs, restored_touched_regs)) {
            size_t load_group_start = insert_pos - 1;
            while (load_group_start > max_cand_copy_flat + 1 &&
                   prefix->insns[load_group_start - 1].is_true_prologue_save) {
              --load_group_start;
            }
            const size_t suffix_count =
                std::min(restored_moves.size(), static_cast<size_t>(load_ready - 1));
            if (suffix_count < restored_moves.size()) {
              const size_t prefix_count = restored_moves.size() - suffix_count;
              std::vector<Insn> trial_win;
              auto append_move = [&](const std::string& pat) {
                if (auto mp = ParsePatternAndNotes(pat); mp.ok()) {
                  trial_win.push_back(
                      MakeSchedInsn(*mp, nullptr, static_cast<int>(trial_win.size())));
                }
              };
              for (size_t k = 0; k <= prefix->call_i; ++k) {
                if (k == load_group_start) {
                  for (size_t m = 0; m < prefix_count; ++m) append_move(restored_moves[m]);
                }
                if (k == insert_pos) {
                  for (size_t m = prefix_count; m < restored_moves.size(); ++m) {
                    append_move(restored_moves[m]);
                  }
                }
                const RtlInsn* rk =
                    (k < call_blk.rtl_insns.size()) ? &call_blk.rtl_insns[k] : nullptr;
                trial_win.push_back(
                    MakeSchedInsn(prefix->insns[k].parsed, rk, static_cast<int>(trial_win.size())));
              }
              if (sched_model::IsAchievable(trial_win, facts, mm, Phase::kSched2, live_at_end)) {
                std::vector<std::string> prefix_moves(
                    std::make_move_iterator(restored_moves.begin()),
                    std::make_move_iterator(restored_moves.begin() +
                                            static_cast<ptrdiff_t>(prefix_count)));
                std::vector<std::string> suffix_moves(
                    std::make_move_iterator(restored_moves.begin() +
                                            static_cast<ptrdiff_t>(prefix_count)),
                    std::make_move_iterator(restored_moves.end()));
                restored_moves.clear();
                pending_inserts.emplace_back(load_group_start, std::move(prefix_moves));
                pending_inserts.emplace_back(insert_pos, std::move(suffix_moves));
              }
            }
          }
        }
      }
    } else {
      flush_fpr_moves();
    }
  } else {
    flush_fpr_moves();
    const size_t call_blk_flat_base = *prefix->first_call_flat - prefix->call_i;
    const size_t min_insert_pos = max_same_blk_copy_i.has_value() ? (*max_same_blk_copy_i + 1) : 0;
    while (insert_pos > min_insert_pos) {
      const FlatCallPrefixInsn& prev_entry = prefix->insns[call_blk_flat_base + insert_pos - 1];
      if (is_outgoing_arg_store(prev_entry, /*skip_prologue=*/false) ||
          is_indep_arg_alu(prev_entry, min_restored_arg_reg + 1)) {
        --insert_pos;
      } else {
        break;
      }
    }
  }
  if (!restored_moves.empty()) {
    pending_inserts.emplace_back(insert_pos, std::move(restored_moves));
  }
  apply_pending_inserts();
}

// Reverses `jump.c:434-463` + `reload.c:5413-5592` deletion of
// `(set (reg:M arg_reg) (reg:M saved_reg))` before the first `CALL_INSN` in
// the entry label-less fallthrough run.
void RestoreDeletedNoopCallArgMoves(RtlControlFlowGraph* cfg, const RegFacts& facts,
                                    const MachineModel& mm, const HardRegSet& call_used,
                                    bool runs_sched2) {
  if (cfg->rpo_blocks.empty()) {
    return;
  }
  std::optional<EntryCallPrefix> prefix = CollectEntryCallPrefix(*cfg, mm, call_used);
  if (!prefix.has_value()) {
    return;
  }
  HardRegSet arg_gpr_live;
  HardRegSet arg_word_fpr;
  HardRegSet arg_gpr_saved;
  const std::vector<CallArgCandidate> candidates = CollectCallArgNoopMoveCandidates(
      *cfg, *prefix, mm, call_used, &arg_gpr_live, &arg_word_fpr, &arg_gpr_saved);
  if (candidates.empty()) {
    return;
  }

  bool ra_sank_into_indirect_load_shadow = false;
  if (runs_sched2 && prefix->call_b == 0) {
    int indirect_target_reg = -1;
    prefix->insns[*prefix->first_call_flat].parsed.pattern.Visit([&](const RtlExpr& n) {
      if (n.op == RtlOp::kCall && !n.children.empty() && n.children[0].op == RtlOp::kMem &&
          !n.children[0].children.empty() && n.children[0].children[0].op == RtlOp::kReg) {
        indirect_target_reg = n.children[0].children[0].RegNo();
      }
    });
    if (indirect_target_reg >= 1 && indirect_target_reg < 32 &&
        (indirect_target_reg < 4 || indirect_target_reg > 7)) {
      std::optional<size_t> target_def_idx;
      bool target_def_is_load = false;
      for (size_t i = 0; i < *prefix->first_call_flat; ++i) {
        if (prefix->insns[i].access.written_regs.TestBit(indirect_target_reg)) {
          target_def_idx = i;
          target_def_is_load =
              (mm.TypeOf(prefix->insns[i].parsed, Phase::kSched2) == InsnType::kLoad);
        }
      }
      ra_sank_into_indirect_load_shadow = target_def_idx.has_value() && target_def_is_load &&
                                          *target_def_idx < *prefix->ra_save_flat;
    }
  }

  std::vector<CallArgCandidate> selected;
  for (const CallArgCandidate& cand : candidates) {
    if (ShouldRestoreCallArgCandidate(*cfg, *prefix, cand, arg_gpr_live, arg_word_fpr,
                                      arg_gpr_saved, ra_sank_into_indirect_load_shadow, mm,
                                      runs_sched2)) {
      selected.push_back(cand);
    }
  }
  if (!selected.empty()) {
    SelectCallArgInsertPosAndApply(cfg, &*prefix, selected, facts, mm, runs_sched2);
  }
}

// ============================================================================
// 4. Decomposed `sched_model`-Verified `MD_REGS` Output-Reload Restoration
//    (`reload1.c:6487-6493`, `jump.c:434-463`, `sched.c:1200-1230, 2640-2674`,
//    `config/mips/mips.md:165-167`).
// ============================================================================

// Returns true iff `insn_idx` has a `DepGraph` ancestor in `[0, insn_idx]` with
// `MachineModel::ResultReadyCost(..., Phase::kSched2) > 1` (not separated by a
// `CALL_INSN`).
bool HasMultiCycleDepAncestor(absl::Span<const Insn> block, const DepGraph& graph,
                              const MachineModel& mm, int insn_idx) {
  std::vector<bool> visited(static_cast<size_t>(insn_idx + 1), false);
  std::vector<int> worklist = {insn_idx};
  visited[static_cast<size_t>(insn_idx)] = true;
  while (!worklist.empty()) {
    const int cur = worklist.back();
    worklist.pop_back();
    if (block[static_cast<size_t>(cur)].kind == Insn::Kind::kCall) {
      continue;
    }
    if (mm.ResultReadyCost(block[static_cast<size_t>(cur)].pn, Phase::kSched2) > 1) {
      return true;
    }
    for (const Link& l : graph.log_links[static_cast<size_t>(cur)]) {
      if (l.kind == sched_model::DepKind::kTrue && l.target >= 0 && l.target < cur &&
          !visited[static_cast<size_t>(l.target)]) {
        visited[static_cast<size_t>(l.target)] = true;
        worklist.push_back(l.target);
      }
    }
  }
  return false;
}

// Mirrors `reload1.c:6487-6493` + `jump.c:434-463` + `sched.c:1200-1230, 2640-2674`
// + `config/mips/mips.md:165-167`: finds deleted `(set (reg:DI 64 hi) (reg:DI dst))`
// output reloads in block `b` verified via `MachineModel::UnitOf(InsnType::kHilo)`
// (`issue == 3`) and `sched_model::IsAchievable(..., Phase::kSched2, ...)` trial
// insertion.
std::vector<std::pair<size_t, int>> FindMdOutputReloadInsertionsInBlock(
    RtlControlFlowGraph* cfg, size_t b, const RegFacts& facts, const MachineModel& mm,
    const HardRegSet& call_used) {
  RtlBasicBlock& blk = cfg->rpo_blocks[b];
  const size_t n = blk.instructions.size();
  if (n < 4) {
    return {};
  }
  std::vector<RtlPatternAndNotes> parsed;
  std::vector<InsnHardRegAccess> acc;
  std::vector<Insn> sched_blk;
  std::vector<int> orig_to_sched(n, -1);
  parsed.reserve(n);
  acc.reserve(n);
  sched_blk.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    auto p = ParsePatternAndNotes(blk.instructions[i]);
    if (!p.ok()) {
      return {};
    }
    acc.push_back(CollectInsnHardRegAccess(*p, mm, call_used));
    if (p->pattern.op != RtlOp::kNote) {
      orig_to_sched[i] = static_cast<int>(sched_blk.size());
      const RtlInsn* rinsn = (i < blk.rtl_insns.size()) ? &blk.rtl_insns[i] : nullptr;
      sched_blk.push_back(MakeSchedInsn(*p, rinsn, orig_to_sched[i]));
    }
    parsed.push_back(std::move(*p));
  }
  const DepGraph blk_graph = sched_model::Analyze(sched_blk, facts, mm, Phase::kSched2);

  HardRegSet cur_live;
  if (blk.successors.empty()) {
    for (int r : {28, 29, kReturnAddressRegno}) {
      cur_live.SetBit(r);
    }
    if (cfg->sideband.frame_pointer_needed) {
      cur_live.SetBit(30);
    }
    if (cfg->sideband.epilogue_delay_pattern.has_value() &&
        !cfg->sideband.epilogue_delay_pattern->empty()) {
      if (auto ep_p = ParsePatternAndNotes(*cfg->sideband.epilogue_delay_pattern); ep_p.ok()) {
        const InsnHardRegAccess ep_acc = CollectInsnHardRegAccess(*ep_p, mm, call_used);
        cur_live.AndCompl(ep_acc.written_regs);
        cur_live.Ior(ep_acc.pat_read_regs);
      }
    }
  } else {
    for (int r : BuildBlockLiveAtEnd(*cfg, b)) {
      if (r > 0 && r < kFirstPseudoRegister) {
        cur_live.SetBit(r);
      }
    }
  }

  std::vector<HardRegSet> live_after(n);
  for (size_t rev = n; rev > 0; --rev) {
    const size_t i = rev - 1;
    live_after[i] = cur_live;
    if (parsed[i].pattern.op == RtlOp::kNote) {
      continue;
    }
    cur_live.AndCompl(acc[i].written_regs);
    cur_live.Ior(acc[i].pat_read_regs);
    cur_live.ClearBit(0);
  }

  std::vector<bool> md_from_mul_div_at(n, false);
  bool md_from_mul_div = false;
  for (size_t i = 0; i < n; ++i) {
    md_from_mul_div_at[i] = md_from_mul_div;
    if (parsed[i].pattern.op == RtlOp::kNote) {
      continue;
    }
    if (acc[i].is_call) {
      md_from_mul_div = false;
    } else if (acc[i].written_regs.TestBit(64) || acc[i].written_regs.TestBit(65)) {
      const InsnType t = mm.TypeOf(parsed[i], Phase::kSched2);
      md_from_mul_div = (t == InsnType::kImul || t == InsnType::kIdiv);
    }
  }

  const UnitUse hilo_unit = mm.UnitOf(InsnType::kHilo, RtlMachineMode::kDi);
  const size_t max_hilo_stall =
      (hilo_unit.issue > 1) ? static_cast<size_t>(hilo_unit.issue - 1) : 0;
  if (max_hilo_stall == 0) {
    return {};
  }

  std::vector<std::pair<size_t, int>> insertions;
  for (size_t idx_mf = 0; idx_mf < n; ++idx_mf) {
    const RtlExpr& pat_mf = parsed[idx_mf].pattern;
    if (!IsNormalNonJumpNonCallInsn(pat_mf) || !pat_mf.IsSet() ||
        pat_mf.SetDest().op != RtlOp::kReg || pat_mf.SetDest().mode != RtlMachineMode::kDi ||
        pat_mf.SetSrc().op != RtlOp::kReg || pat_mf.SetSrc().mode != RtlMachineMode::kDi ||
        pat_mf.SetSrc().RegNo() != 64) {
      continue;
    }
    const int dst = pat_mf.SetDest().RegNo();
    if (dst < 2 || dst > 24 || (dst % 2) != 0 || md_from_mul_div_at[idx_mf] ||
        live_after[idx_mf].TestBit(64) || live_after[idx_mf].TestBit(65) ||
        std::any_of(
            parsed[idx_mf].reg_notes.begin(), parsed[idx_mf].reg_notes.end(),
            [](const RtlRegNote& note) { return note.kind == RtlMachineMode::kRegUnused; })) {
      continue;
    }

    size_t active_intervening = 0;
    std::optional<size_t> idx_cons;
    bool span_ok = true;
    for (size_t k = idx_mf + 1; k < n; ++k) {
      const RtlExpr& pk = parsed[k].pattern;
      if (pk.op == RtlOp::kNote) {
        continue;
      }
      if (acc[k].pat_read_regs.TestBit(dst) || acc[k].pat_read_regs.TestBit(dst + 1)) {
        idx_cons = k;
        break;
      }
      if (pk.op == RtlOp::kClobber || pk.op == RtlOp::kUse) {
        if (HardRegSetIntersectsSpan(acc[k].written_regs, dst, 2) ||
            HardRegSetIntersectsSpan(acc[k].written_regs, 64, 2) ||
            HardRegSetIntersectsSpan(acc[k].pat_read_regs, 64, 2)) {
          span_ok = false;
          break;
        }
        continue;
      }
      ++active_intervening;
      int saved_reg = -1;
      int64_t sp_off = 0;
      const bool is_b0_prologue_save_store = (b == 0 && pk.IsSet() && !pk.SetDest().flags.volatil &&
                                              IsPrologueStackRegSave(pk, &saved_reg, &sp_off) &&
                                              sp_off >= 0 && IsMipsCalleeSavedOrRaReg(saved_reg));
      const bool multi_cycle_tainted =
          orig_to_sched[k] >= 0 &&
          HasMultiCycleDepAncestor(sched_blk, blk_graph, mm, orig_to_sched[k]);
      if (active_intervening > max_hilo_stall ||
          !(IsUnitLatencyGprAlu(parsed[k], mm) || is_b0_prologue_save_store) ||
          multi_cycle_tainted || HardRegSetIntersectsSpan(acc[k].written_regs, dst, 2) ||
          HardRegSetIntersectsSpan(acc[k].written_regs, 64, 2)) {
        span_ok = false;
        break;
      }
    }
    if (!span_ok || !idx_cons.has_value() || active_intervening < 1 ||
        active_intervening > max_hilo_stall) {
      continue;
    }
    const size_t c_idx = *idx_cons;
    const RtlExpr& pat_cons = parsed[c_idx].pattern;
    if (!IsNormalNonJumpNonCallInsn(pat_cons) || pat_cons.op == RtlOp::kUse ||
        pat_cons.op == RtlOp::kClobber || live_after[c_idx].TestBit(dst) ||
        live_after[c_idx].TestBit(dst + 1)) {
      continue;
    }
    bool nearby_hilo_after = false;
    for (size_t k = c_idx, checked_after = 0; k < n && checked_after < 3; ++k) {
      const RtlExpr& pk = parsed[k].pattern;
      if (pk.op == RtlOp::kNote || pk.op == RtlOp::kClobber || pk.op == RtlOp::kUse) {
        continue;
      }
      if (HardRegSetIntersectsSpan(acc[k].pat_read_regs, 64, 2) ||
          HardRegSetIntersectsSpan(acc[k].written_regs, 64, 2)) {
        nearby_hilo_after = true;
        break;
      }
      ++checked_after;
    }
    if (nearby_hilo_after) {
      continue;
    }

    // Trial-verify `[idx_mf .. wb .. c_idx]` with `sched_model::IsAchievable(kSched2)`.
    const RtlExpr hi_di = RtlExpr::MakeReg(RtlMachineMode::kDi, 64);
    RtlPatternAndNotes wb_pn;
    wb_pn.pattern = RtlExpr::MakeSet(hi_di, RtlExpr::MakeReg(RtlMachineMode::kDi, dst));
    std::vector<Insn> trial_win;
    for (size_t k = idx_mf; k <= c_idx; ++k) {
      if (parsed[k].pattern.op == RtlOp::kNote) {
        continue;
      }
      if (k == c_idx) {
        trial_win.push_back(MakeSchedInsn(wb_pn, nullptr, static_cast<int>(trial_win.size())));
      }
      RtlPatternAndNotes copy_pn = parsed[k];
      if (k == c_idx && !HasRegDeadForRegno(copy_pn, 64)) {
        copy_pn.reg_notes.push_back(MakeRegDeadNote(hi_di));
      }
      trial_win.push_back(
          MakeSchedInsn(std::move(copy_pn), nullptr, static_cast<int>(trial_win.size())));
    }
    absl::btree_set<int> win_live_end;
    for (int r = 1; r < kFirstPseudoRegister; ++r) {
      if (live_after[c_idx].TestBit(r)) {
        win_live_end.insert(r);
      }
    }
    if (!sched_model::IsAchievable(trial_win, facts, mm, Phase::kSched2, win_live_end)) {
      continue;
    }

    if (!HasRegDeadForRegno(parsed[idx_mf], 64)) {
      parsed[idx_mf].reg_notes.insert(parsed[idx_mf].reg_notes.begin(), MakeRegDeadNote(hi_di));
      blk.instructions[idx_mf] = FormatInsnWithoutCallFusage(parsed[idx_mf]);
    }
    if (!HasRegDeadForRegno(parsed[c_idx], 64)) {
      auto ins_it = std::find_if(
          parsed[c_idx].reg_notes.begin(), parsed[c_idx].reg_notes.end(),
          [](const RtlRegNote& note) { return note.kind == RtlMachineMode::kRegUnused; });
      parsed[c_idx].reg_notes.insert(ins_it, MakeRegDeadNote(hi_di));
      blk.instructions[c_idx] = FormatInsnWithoutCallFusage(parsed[c_idx]);
    }
    insertions.emplace_back(c_idx, dst);
    idx_mf = c_idx;
  }
  return insertions;
}

void RestoreDeletedNoopMdOutputReloads(RtlControlFlowGraph* cfg, const RegFacts& facts,
                                       const MachineModel& mm, const HardRegSet& call_used) {
  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    const std::vector<std::pair<size_t, int>> insertions =
        FindMdOutputReloadInsertionsInBlock(cfg, b, facts, mm, call_used);
    if (insertions.empty()) {
      continue;
    }
    RtlBasicBlock& blk = cfg->rpo_blocks[b];
    if (blk.rtl_insns.size() != blk.instructions.size()) {
      blk.SyncRtlInsnsFromInstructions();
    }
    for (auto it = insertions.rbegin(); it != insertions.rend(); ++it) {
      RtlPatternAndNotes wb_pn;
      wb_pn.pattern = RtlExpr::MakeSet(RtlExpr::MakeReg(RtlMachineMode::kDi, 64),
                                       RtlExpr::MakeReg(RtlMachineMode::kDi, it->second));
      const std::string wb_str = wb_pn.ToGccPrintRtlString();
      RtlInsn wb_rinsn;
      wb_rinsn.canonical_pattern = wb_str;
      wb_rinsn.is_synthetic_rtl_expansion = true;
      blk.instructions.insert(blk.instructions.begin() + static_cast<ptrdiff_t>(it->first), wb_str);
      blk.rtl_insns.insert(blk.rtl_insns.begin() + static_cast<ptrdiff_t>(it->first),
                           std::move(wb_rinsn));
    }
  }
}

// Mirrors `jump.c:434-463` (`find_equiv_reg` + `remove_death` + `delete_insn`)
// and `sched.c:1200-1230` (post-reload `sched2` unit-hazard timing): when a
// post-`jump2` block is NOT `kSched2`-achievable because `jump2` deleted a
// redundant reverse copy `(set (reg:M src) (reg:M dst))` after `(set (reg:M dst)
// (reg:M src))` (and stripped `(REG_DEAD src)` per `jump.c:452-458`), restores
// the reverse copy and `(REG_DEAD src)` at the `kSched2`-achievable slot before
// `src`'s first subsequent use.
void RestoreSched2BlockedJump2ReverseCopies(RtlControlFlowGraph* cfg, const RegFacts& facts,
                                            const MachineModel& mm, const HardRegSet& fixed_regs,
                                            const HardRegSet& call_used) {
  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    RtlBasicBlock& blk = cfg->rpo_blocks[b];
    const sched_model::ParsedSchedRegion reg =
        sched_model::ParseBlockForSchedModel(blk, b, Phase::kSched2);
    if (!reg.valid || reg.has_mid_block_loop_barrier || reg.sched_block.size() < 4) continue;
    const absl::btree_set<int> live_at_end = BuildBlockLiveAtEnd(*cfg, b);
    if (sched_model::IsAchievable(reg.sched_block, facts, mm, Phase::kSched2, live_at_end)) {
      continue;
    }
    const size_t sn = reg.sched_block.size();
    std::vector<InsnHardRegAccess> acc;
    acc.reserve(sn);
    for (size_t i = 0; i < sn; ++i) {
      acc.push_back(CollectInsnHardRegAccess(reg.sched_block[i].pn, mm, call_used));
    }
    bool restored = false;
    for (size_t c = 0; c + 2 < sn && !restored; ++c) {
      const RtlPatternAndNotes& cpn = reg.sched_block[c].pn;
      if (reg.sched_block[c].kind != Insn::Kind::kInsn || !cpn.pattern.IsSet() ||
          !cpn.pattern.SetDest().IsHardReg() || cpn.pattern.SetDest().IsArgPointerReg() ||
          !cpn.pattern.SetSrc().IsHardReg() || cpn.pattern.SetSrc().IsArgPointerReg() ||
          cpn.pattern.SetDest().mode != cpn.pattern.SetSrc().mode) {
        continue;
      }
      const int dst = cpn.pattern.SetDest().RegNo(), src = cpn.pattern.SetSrc().RegNo();
      const RtlMachineMode mode = cpn.pattern.SetDest().mode;
      const int span = std::max(1, mm.HardRegNRegs(dst, mode));
      if (dst == src || dst <= 0 || src <= 0 || HasRegDeadForRegno(cpn, src) ||
          std::max(1, mm.HardRegNRegs(src, mode)) != span ||
          HardRegSetIntersectsSpan(fixed_regs, dst, span) ||
          HardRegSetIntersectsSpan(fixed_regs, src, span)) {
        continue;
      }
      // First consumer of `src` before any write to `src`/`dst` (`reload.c:5413-5592`).
      std::optional<size_t> first_src_use;
      for (size_t k = c + 1; k < sn; ++k) {
        if (HardRegSetIntersectsSpan(acc[k].pat_read_regs, src, span)) {
          first_src_use = k;
          break;
        }
        if (HardRegSetIntersectsSpan(acc[k].written_regs, dst, span) ||
            HardRegSetIntersectsSpan(acc[k].written_regs, src, span)) {
          break;
        }
      }
      if (!first_src_use.has_value() || *first_src_use <= c + 1) continue;
      const RtlRegNote src_dead = MakeRegDeadNote(MakeGccHardReg(mode, src));
      auto strip_dst_dead = [&](std::vector<RtlRegNote>* notes) -> bool {
        const size_t before = notes->size();
        notes->erase(std::remove_if(notes->begin(), notes->end(),
                                    [&](const RtlRegNote& n) {
                                      if (n.kind != RtlMachineMode::kRegDead ||
                                          !n.datum.IsHardReg() || n.datum.IsArgPointerReg()) {
                                        return false;
                                      }
                                      const int nr = n.datum.RegNo();
                                      const int ns = std::max(1, mm.HardRegNRegs(nr, n.datum.mode));
                                      return nr < dst + span && nr + ns > dst;
                                    }),
                     notes->end());
        return notes->size() != before;
      };
      for (size_t ins_s = *first_src_use; ins_s > c; --ins_s) {
        // Compute exact backward liveness of `dst` from block exit down to `ins_s`.
        uint32_t live_mask = 0;
        for (int w = 0; w < span; ++w) {
          if (live_at_end.contains(dst + w)) live_mask |= (1u << w);
        }
        for (size_t k = sn; k > ins_s; --k) {
          for (int w = 0; w < span; ++w) {
            const int r = dst + w;
            const bool bit = (live_mask & (1u << w)) != 0;
            const bool next =
                (bit && !acc[k - 1].written_regs.TestBit(r)) || acc[k - 1].pat_read_regs.TestBit(r);
            if (next) {
              live_mask |= (1u << w);
            } else {
              live_mask &= ~(1u << w);
            }
          }
        }
        RtlPatternAndNotes rev_pn;
        rev_pn.pattern = RtlExpr::MakeSet(MakeGccHardReg(mode, src), MakeGccHardReg(mode, dst));
        if (live_mask == 0) rev_pn.reg_notes.push_back(MakeRegDeadNote(MakeGccHardReg(mode, dst)));
        std::vector<Insn> trial = reg.sched_block;
        trial[c].pn.reg_notes.insert(trial[c].pn.reg_notes.begin(), src_dead);
        for (size_t k = c + 1; k < ins_s; ++k) strip_dst_dead(&trial[k].pn.reg_notes);
        trial.insert(trial.begin() + static_cast<ptrdiff_t>(ins_s),
                     MakeSchedInsn(rev_pn, nullptr, 0));
        for (size_t k = 0; k < trial.size(); ++k) trial[k].luid = static_cast<int>(k);
        if (!sched_model::IsAchievable(trial, facts, mm, Phase::kSched2, live_at_end)) continue;
        const size_t orig_c = reg.sched_orig_indices[c];
        const size_t orig_ins = reg.sched_orig_indices[ins_s];
        if (blk.rtl_insns.size() != blk.instructions.size()) blk.SyncRtlInsnsFromInstructions();
        RtlPatternAndNotes updated_c = cpn;
        updated_c.reg_notes.insert(updated_c.reg_notes.begin(), src_dead);
        blk.instructions[orig_c] = FormatInsnWithoutCallFusage(updated_c);
        blk.rtl_insns[orig_c].canonical_pattern = blk.instructions[orig_c];
        for (size_t k = c + 1; k < ins_s; ++k) {
          RtlPatternAndNotes kpn = reg.sched_block[k].pn;
          if (strip_dst_dead(&kpn.reg_notes)) {
            const size_t orig_k = reg.sched_orig_indices[k];
            blk.instructions[orig_k] = FormatInsnWithoutCallFusage(kpn);
            blk.rtl_insns[orig_k].canonical_pattern = blk.instructions[orig_k];
          }
        }
        const std::string rev_str = FormatInsnWithoutCallFusage(rev_pn);
        RtlInsn rev_rinsn;
        rev_rinsn.canonical_pattern = rev_str;
        rev_rinsn.is_synthetic_rtl_expansion = true;
        blk.instructions.insert(blk.instructions.begin() + static_cast<ptrdiff_t>(orig_ins),
                                rev_str);
        blk.rtl_insns.insert(blk.rtl_insns.begin() + static_cast<ptrdiff_t>(orig_ins),
                             std::move(rev_rinsn));
        restored = true;
        break;
      }
    }
  }
}

// ============================================================================
// 5. Post-Reload Trailing `return_internal` Un-Expansion
//    (`jump.c:289-306, 2065-2082, 3798-3801`, `config/mips/mips.md:5928-5941`,
//    `config/mips/mips.c:5398-5406`).
// ============================================================================

bool IsPostReloadReturnInternalPattern(const RtlExpr& pat) {
  return pat.op == RtlOp::kParallel && pat.children.size() == 2 &&
         pat.children[0].op == RtlOp::kReturn && pat.children[1].op == RtlOp::kUse &&
         pat.children[1].children.size() == 1 && pat.children[1].children[0].IsHardReg() &&
         pat.children[1].children[0].RegNo() == kReturnAddressRegno;
}

bool IsUnconditionalJumpOrTablejumpPattern(const RtlExpr& pat) {
  if (pat.op == RtlOp::kSet && pat.children.size() == 2 && pat.children[0].op == RtlOp::kPc) {
    return pat.children[1].op == RtlOp::kLabelRef || pat.children[1].op == RtlOp::kReg;
  }
  return pat.op == RtlOp::kParallel && !pat.children.empty() &&
         IsUnconditionalJumpOrTablejumpPattern(pat.children[0]);
}

bool SubtreeContainsCallOrCalleeSavedReg(const RtlExpr& expr, const MachineModel& mm) {
  bool found = false;
  expr.Visit([&](const RtlExpr& node) {
    if (found) {
      return;
    }
    if (node.op == RtlOp::kCall) {
      found = true;
      return;
    }
    if (node.IsHardReg()) {
      const int r = node.RegNo();
      const int nw = std::max(1, mm.HardRegNRegs(r, node.mode));
      for (int k = 0; k < nw; ++k) {
        if (IsMipsCalleeSavedOrRaReg(r + k)) {
          found = true;
          return;
        }
      }
    }
  });
  return found;
}

// Reverses `jump.c:289-306, 2065-2082` insertion of trailing `return_internal`
// on zero-frame `simple_epilogue_p()` leaf functions (`config/mips/mips.md:5928-5941`,
// `config/mips/mips.c:5398-5406`).
bool UnexpandPostReloadTrailingReturnInsn(RtlControlFlowGraph* cfg,
                                          const CompilationProfile& profile, const MachineModel& mm,
                                          BlockProvenance* provenance) {
  if (profile.optimize_level <= 0 || cfg->rpo_blocks.empty() ||
      cfg->sideband.frame_size_bytes != 0 || cfg->sideband.frame_pointer_needed ||
      cfg->sideband.outgoing_args_size != 0) {
    return false;
  }

  const size_t n = cfg->rpo_blocks.size();
  if (n == 1 && cfg->rpo_blocks[0].instructions.size() == 1 && !cfg->rpo_blocks[0].has_label) {
    return false;
  }

  std::vector<size_t> ret_blocks;
  for (size_t b = 0; b < n; ++b) {
    const auto& insns = cfg->rpo_blocks[b].instructions;
    for (size_t i = 0; i < insns.size(); ++i) {
      const auto parsed = ParsePatternAndNotes(insns[i]);
      if (!parsed.ok()) {
        return false;
      }
      if (IsPostReloadReturnInternalPattern(parsed->pattern)) {
        if (i + 1 != insns.size() || !parsed->reg_notes.empty()) {
          return false;
        }
        ret_blocks.push_back(b);
      }
    }
  }
  if (ret_blocks.size() != 1) {
    return false;
  }

  const size_t ret_b = ret_blocks[0];
  {
    const RtlBasicBlock& ret_blk = cfg->rpo_blocks[ret_b];
    if (!ret_blk.successors.empty() || !ret_blk.addr_vec_targets.empty()) {
      return false;
    }
    if (ret_blk.instructions.size() >= 2) {
      const auto prev_parsed =
          ParsePatternAndNotes(ret_blk.instructions[ret_blk.instructions.size() - 2]);
      if (!prev_parsed.ok() || IsUnconditionalJumpOrTablejumpPattern(prev_parsed->pattern)) {
        return false;
      }
    } else if (!ret_blk.has_label && ret_b >= 1) {
      const RtlBasicBlock& pred_blk = cfg->rpo_blocks[ret_b - 1];
      const bool pred_falls_through =
          std::find(pred_blk.successors.begin(), pred_blk.successors.end(), ret_b) !=
          pred_blk.successors.end();
      if (!pred_falls_through || pred_blk.instructions.empty()) {
        return false;
      }
      const auto pred_last = ParsePatternAndNotes(pred_blk.instructions.back());
      if (!pred_last.ok() || IsUnconditionalJumpOrTablejumpPattern(pred_last->pattern)) {
        return false;
      }
    }
  }

  if (ret_b != n - 1) {
    const RtlBasicBlock& tail_blk = cfg->rpo_blocks[n - 1];
    if (tail_blk.instructions.empty() || !tail_blk.addr_vec_targets.empty()) {
      return false;
    }
    const auto tail_last = ParsePatternAndNotes(tail_blk.instructions.back());
    if (!tail_last.ok() || !IsUnconditionalJumpOrTablejumpPattern(tail_last->pattern)) {
      return false;
    }
  }

  for (size_t b = 0; b < n; ++b) {
    const auto& insns = cfg->rpo_blocks[b].instructions;
    const size_t limit = (b == ret_b) ? (insns.size() - 1) : insns.size();
    for (size_t i = 0; i < limit; ++i) {
      const auto parsed = ParsePatternAndNotes(insns[i]);
      if (!parsed.ok() || SubtreeContainsCallOrCalleeSavedReg(parsed->pattern, mm)) {
        return false;
      }
    }
  }
  if (cfg->sideband.epilogue_delay_pattern.has_value() &&
      !cfg->sideband.epilogue_delay_pattern->empty()) {
    const auto ep_parsed = ParsePatternAndNotes(*cfg->sideband.epilogue_delay_pattern);
    if (!ep_parsed.ok() || SubtreeContainsCallOrCalleeSavedReg(ep_parsed->pattern, mm)) {
      return false;
    }
  }

  if (ret_b == n - 1) {
    RtlBasicBlock& mut_last = cfg->rpo_blocks[n - 1];
    mut_last.instructions.pop_back();
    if (!mut_last.rtl_insns.empty()) {
      mut_last.rtl_insns.pop_back();
    }
    mut_last.has_trailing_barrier = false;
    mut_last.successors.clear();
    if (n > 1 && mut_last.instructions.empty() && !mut_last.has_label &&
        mut_last.addr_vec_targets.empty()) {
      auto& pred_succs = cfg->rpo_blocks[n - 2].successors;
      pred_succs.erase(std::remove(pred_succs.begin(), pred_succs.end(), n - 1), pred_succs.end());
      cfg->rpo_blocks.pop_back();
      if (provenance != nullptr && !provenance->empty()) {
        provenance->pop_back();
      }
    }
  } else {
    size_t total_labels = 0;
    for (size_t b = 0; b < n; ++b) {
      total_labels += static_cast<size_t>(cfg->rpo_blocks[b].has_label) +
                      static_cast<size_t>(!cfg->rpo_blocks[b].addr_vec_targets.empty());
    }
    const size_t exit_idx = n;
    RtlBasicBlock exit_blk;
    exit_blk.id = static_cast<uint32_t>(exit_idx);
    exit_blk.has_label = true;
    cfg->rpo_blocks.push_back(std::move(exit_blk));
    if (provenance != nullptr) {
      provenance->push_back(ret_b < provenance->size() ? (*provenance)[ret_b]
                                                       : absl::btree_set<size_t>{});
    }

    RtlBasicBlock& mut_b = cfg->rpo_blocks[ret_b];
    if (mut_b.rtl_insns.size() != mut_b.instructions.size()) {
      mut_b.SyncRtlInsnsFromInstructions();
    }
    mut_b.rtl_insns.back().SetFromExpr(RtlExpr::MakeSet(
        RtlExpr::MakePc(), RtlExpr::MakeSymbolicLabelRef(absl::StrCat("L", total_labels))));
    mut_b.instructions.back() = mut_b.rtl_insns.back().canonical_pattern;
    mut_b.has_trailing_barrier = true;
    mut_b.successors = {exit_idx};
  }

  if (!cfg->rpo_blocks.empty() && cfg->rpo_blocks.back().successors.empty()) {
    bool has_existing_ret_use = false;
    HardRegSet saw_integrated;
    bool saw_r2_di = false;
    bool saw_f0_df = false;
    for (const RtlBasicBlock& blk : cfg->rpo_blocks) {
      for (const std::string& pat_s : blk.instructions) {
        const auto parsed = ParsePatternAndNotes(pat_s);
        if (!parsed.ok()) {
          continue;
        }
        const bool is_use = (parsed->pattern.op == RtlOp::kUse);
        parsed->pattern.Visit([&](const RtlExpr& node) {
          if (!node.IsHardReg()) {
            return;
          }
          const int r = node.RegNo();
          if (is_use && (r == 2 || r == 3 || r == 32 || r == 33)) {
            has_existing_ret_use = true;
          }
          if (node.flags.integrated && (r == 2 || r == 3 || r == 32 || r == 33)) {
            saw_integrated.SetBit(r);
            saw_r2_di |= (r == 2 && node.mode == RtlMachineMode::kDi);
            saw_f0_df |= (r == 32 && node.mode == RtlMachineMode::kDf);
          }
        });
      }
    }
    const bool has_gpr_ret = saw_integrated.TestBit(2) || saw_integrated.TestBit(3);
    const bool has_fpr_ret = saw_integrated.TestBit(32) || saw_integrated.TestBit(33);
    if (!has_existing_ret_use && (has_gpr_ret || has_fpr_ret)) {
      const int ret_regno = has_gpr_ret ? 2 : 32;
      const RtlMachineMode ret_mode =
          has_gpr_ret ? ((saw_integrated.TestBit(3) || saw_r2_di) ? RtlMachineMode::kDi
                                                                  : RtlMachineMode::kSi)
                      : ((saw_integrated.TestBit(33) || saw_f0_df) ? RtlMachineMode::kDf
                                                                   : RtlMachineMode::kSf);
      const RtlExpr ret_reg = RtlExpr::MakeReg(ret_mode, ret_regno, RtlFlags{.integrated = true});
      const std::vector<RtlRegNote> ret_use_notes = {RtlRegNote{
          .kind = RtlMachineMode::kRegDead,
          .list_op = RtlOp::kExprList,
          .datum = ret_reg,
      }};
      cfg->rpo_blocks.back().AddPatternOnly(FormatGccPrintRtlPatternAndNotes(
          RtlExpr::MakeUse(ret_reg), ret_use_notes, /*bracketed_notes=*/{}, /*call_fusage=*/{}));
    }
  }

  cfg->sideband.saved_gpr_regnos.erase(
      std::remove(cfg->sideband.saved_gpr_regnos.begin(), cfg->sideband.saved_gpr_regnos.end(),
                  kReturnAddressRegno),
      cfg->sideband.saved_gpr_regnos.end());
  RecomputePostReloadLiveAtStart(cfg, profile);
  return true;
}

// ============================================================================
// 6. Chained Pure-Fallthrough Store/ALU Tail Un-Cross-Jumping
//    (`jump.c:1978, 2371-2563`, `sched.c:1488, 2428`, `config/mips/mips.md:161`).
// ============================================================================

void CompactAbsorbedBlocks(RtlControlFlowGraph* cfg, const std::vector<bool>& absorbed) {
  const size_t num_blocks = cfg->rpo_blocks.size();
  std::vector<size_t> old_to_new(num_blocks, num_blocks);
  std::vector<RtlBasicBlock> compacted;
  compacted.reserve(num_blocks);
  for (size_t b = 0; b < num_blocks; ++b) {
    if (absorbed[b]) {
      continue;
    }
    old_to_new[b] = compacted.size();
    compacted.push_back(std::move(cfg->rpo_blocks[b]));
  }
  for (size_t nb = 0; nb < compacted.size(); ++nb) {
    auto& blk = compacted[nb];
    blk.id = static_cast<int>(nb);
    blk.predecessors.clear();
    for (size_t& s : blk.successors) {
      if (s < num_blocks && old_to_new[s] < compacted.size()) {
        s = old_to_new[s];
      }
    }
    for (size_t& t : blk.addr_vec_targets) {
      if (t < num_blocks && old_to_new[t] < compacted.size()) {
        t = old_to_new[t];
      }
    }
  }
  for (size_t nb = 0; nb < compacted.size(); ++nb) {
    for (size_t s : compacted[nb].successors) {
      if (s < compacted.size()) {
        compacted[s].predecessors.push_back(nb);
      }
    }
  }
  cfg->rpo_blocks = std::move(compacted);
}

// Validates that every predecessor in `preds` is a single-successor block
// preceding `join_b` without embedded label refs, terminating either in a
// simple unconditional jump or (for `fallthrough_pred`) a pure fallthrough
// (`jump.c:2391-2393, 2469-2470`).
bool AreValidCrossJumpPredecessors(const RtlControlFlowGraph& cfg, absl::Span<const size_t> preds,
                                   size_t join_b, size_t fallthrough_pred) {
  bool has_fallthrough_pred = false;
  for (size_t pred_b : preds) {
    if (pred_b >= join_b) {
      return false;
    }
    const auto& pred_blk = cfg.rpo_blocks[pred_b];
    if (pred_blk.instructions.empty() || pred_blk.successors.size() != 1 ||
        pred_blk.successors[0] != join_b || !pred_blk.addr_vec_targets.empty()) {
      return false;
    }
    for (size_t i = 0; i + 1 < pred_blk.instructions.size(); ++i) {
      auto parsed = ParsePatternAndNotes(pred_blk.instructions[i]);
      if (!parsed.ok() || ContainsLabelRefInParsedInsn(*parsed)) {
        return false;
      }
    }
    if (pred_b == fallthrough_pred && !IsAnyJumpOrReturnInsn(pred_blk.instructions.back())) {
      auto parsed_last = ParsePatternAndNotes(pred_blk.instructions.back());
      if (!parsed_last.ok() || ContainsLabelRefInParsedInsn(*parsed_last)) {
        return false;
      }
      has_fallthrough_pred = true;
    } else if (!IsSimpleUncondJumpInsn(pred_blk.instructions.back())) {
      return false;
    }
  }
  return has_fallthrough_pred;
}

// Splices `insns` / `rtl_insns` into `pred_blk` immediately ahead of any
// trailing simple unconditional jump, returning the start index of the splice.
size_t AppendInsnsBeforeTrailingJump(RtlBasicBlock* pred_blk, absl::Span<const std::string> insns,
                                     absl::Span<const RtlInsn> rtl_insns) {
  if (pred_blk->rtl_insns.size() != pred_blk->instructions.size()) {
    pred_blk->SyncRtlInsnsFromInstructions();
  }
  std::optional<std::pair<std::string, RtlInsn>> trailing_jmp;
  if (!pred_blk->instructions.empty() && IsSimpleUncondJumpInsn(pred_blk->instructions.back())) {
    trailing_jmp.emplace(std::move(pred_blk->instructions.back()),
                         std::move(pred_blk->rtl_insns.back()));
    pred_blk->instructions.pop_back();
    pred_blk->rtl_insns.pop_back();
  }
  const size_t start_idx = pred_blk->instructions.size();
  for (size_t k = 0; k < insns.size(); ++k) {
    pred_blk->instructions.push_back(insns[k]);
    pred_blk->rtl_insns.push_back(rtl_insns[k]);
  }
  if (trailing_jmp.has_value()) {
    pred_blk->instructions.push_back(std::move(trailing_jmp->first));
    pred_blk->rtl_insns.push_back(std::move(trailing_jmp->second));
  }
  return start_idx;
}

bool HasJumpChainBlockedIdenticalPredTails(const RtlControlFlowGraph& cfg,
                                           absl::Span<const size_t> preds, size_t join_b,
                                           absl::Span<const size_t> uncross_copied_start_idx);

struct NestedJumpChainFallthrough {
  size_t inner_b = 0;
  std::vector<size_t> inner_preds;
  std::vector<RtlPatternAndNotes> inner_parsed;
};

// Mirrors `jump.c:1985, 2391-2393` (`find_cross_jump` scanning past `CODE_LABEL`s
// in the target stream and `INSN_UID(JUMP_LABEL) >= max_uid` blocking cross-jumps
// between identical jump predecessors): detects when `join_b`'s fallthrough
// predecessor `ft_pred` is itself a jump-chain-proved pure-fallthrough join block
// whose own predecessors feed `join_b` through a 2-level nested cross-jump chain.
std::optional<NestedJumpChainFallthrough> FindNestedJumpChainFallthroughPred(
    const RtlControlFlowGraph& cfg, size_t ft_pred, size_t join_b,
    const std::vector<bool>& absorbed, const std::vector<bool>& is_addr_vec_target,
    const std::vector<bool>& block_has_label, absl::Span<const size_t> copied_starts) {
  const size_t num_blocks = cfg.rpo_blocks.size();
  if (ft_pred == 0 || ft_pred >= num_blocks || absorbed[ft_pred] || is_addr_vec_target[ft_pred] ||
      !block_has_label[ft_pred]) {
    return std::nullopt;
  }
  const RtlBasicBlock& ft_blk = cfg.rpo_blocks[ft_pred];
  if (ft_blk.instructions.empty() || !ft_blk.addr_vec_targets.empty() ||
      ft_blk.successors.size() != 1 || ft_blk.successors[0] != join_b) {
    return std::nullopt;
  }
  std::vector<RtlPatternAndNotes> ft_parsed;
  ft_parsed.reserve(ft_blk.instructions.size());
  for (const std::string& pat : ft_blk.instructions) {
    auto parsed = ParsePatternAndNotes(pat);
    if (!parsed.ok() || !IsCrossJumpableBodyInsn(*parsed)) {
      return std::nullopt;
    }
    ft_parsed.push_back(std::move(*parsed));
  }
  std::vector<size_t> inner_preds;
  for (size_t b = 0; b < num_blocks; ++b) {
    if (!absorbed[b] &&
        std::find(cfg.rpo_blocks[b].successors.begin(), cfg.rpo_blocks[b].successors.end(),
                  ft_pred) != cfg.rpo_blocks[b].successors.end()) {
      inner_preds.push_back(b);
    }
  }
  size_t inner_layout_prev = ft_pred;
  while (inner_layout_prev > 0 && absorbed[inner_layout_prev - 1]) {
    --inner_layout_prev;
  }
  if (inner_preds.size() < 2 || inner_layout_prev == 0 ||
      !AreValidCrossJumpPredecessors(cfg, inner_preds, ft_pred, inner_layout_prev - 1) ||
      !HasJumpChainBlockedIdenticalPredTails(cfg, inner_preds, ft_pred, copied_starts)) {
    return std::nullopt;
  }
  return NestedJumpChainFallthrough{
      .inner_b = ft_pred,
      .inner_preds = std::move(inner_preds),
      .inner_parsed = std::move(ft_parsed),
  };
}

// Mirrors `jump.c:1978-2001, 2371-2563, 2589-2607` (`find_cross_jump` +
// `do_cross_jump`, `jump.c:2391-2393`, `jump.c:2469-2470`) and
// `sched.c:1488, 2428` / `config/mips/mips.md:161` via `MachineModel`
// (`IsUnitLatencyAluOrStore` / `IsExpandedPredSched2Achievable`).
std::optional<std::pair<size_t, RtlPatternAndNotes>> LastNonNoteParsed(
    const RtlBasicBlock& blk, size_t limit = std::string::npos) {
  const size_t end = std::min(limit, blk.instructions.size());
  for (size_t rev = end; rev > 0; --rev) {
    if (ParseRtlLoopNoteKind(blk.instructions[rev - 1]).has_value()) continue;
    auto p = ParsePatternAndNotes(blk.instructions[rev - 1]);
    if (!p.ok()) return std::nullopt;
    return std::make_pair(rev - 1, std::move(*p));
  }
  return std::nullopt;
}

std::optional<std::vector<size_t>> CollectNonNoteIndices(const RtlBasicBlock& blk,
                                                         bool forbid_loop_beg,
                                                         bool forbid_loop_end) {
  std::vector<size_t> indices;
  for (size_t i = 0; i < blk.instructions.size(); ++i) {
    if (auto lk = ParseRtlLoopNoteKind(blk.instructions[i]); lk.has_value()) {
      if ((forbid_loop_beg && *lk == RtlLoopNoteKind::kLoopBeg) ||
          (forbid_loop_end && *lk == RtlLoopNoteKind::kLoopEnd)) {
        return std::nullopt;
      }
      continue;
    }
    indices.push_back(i);
  }
  return indices;
}

void SyncBlockRtl(RtlBasicBlock& blk) {
  if (blk.rtl_insns.size() != blk.instructions.size()) {
    blk.SyncRtlInsnsFromInstructions();
  }
}

// Mirrors `jump.c:2371-2563` (`find_cross_jump` / `do_cross_jump`) applied to a
// peeled pre-loop iteration (`loop.c:duplicate_loop_exit_test`) whose trailing
// conditional back-edge + loop-exit `break` payload + unconditional jump to the
// post-loop label was cross-jumped into the matching intra-loop conditional
// block `join_b` (`loop_hdr < join_b`) and its fallthrough `exit_b = join_b + 1`.
// Restores the peeled pre-loop conditional + `pre_exit_b` jump block and merges
// `join_b` back onto its unique remaining fallthrough predecessor `join_b - 1`.
bool UnCrossJumpIntraLoopStolenJoin(RtlControlFlowGraph* cfg,
                                    std::vector<size_t>* uncross_copied_start_idx,
                                    BlockProvenance* provenance) {
  if (cfg == nullptr || cfg->rpo_blocks.size() < 5) return false;
  bool any_changed = false;
  for (bool changed = true; changed;) {
    changed = false;
    const size_t num_blocks = cfg->rpo_blocks.size();
    if (uncross_copied_start_idx != nullptr && uncross_copied_start_idx->size() != num_blocks) {
      uncross_copied_start_idx->assign(num_blocks, std::string::npos);
    }
    std::vector<std::vector<size_t>> preds(num_blocks);
    std::vector<bool> is_addr_vec_target(num_blocks, false);
    for (size_t b = 0; b < num_blocks; ++b) {
      for (size_t s : cfg->rpo_blocks[b].successors) {
        if (s < num_blocks) preds[s].push_back(b);
      }
      for (size_t t : cfg->rpo_blocks[b].addr_vec_targets) {
        if (t < num_blocks) is_addr_vec_target[t] = true;
      }
    }
    auto has_loop_beg = [&](size_t b) {
      return std::any_of(cfg->rpo_blocks[b].instructions.begin(),
                         cfg->rpo_blocks[b].instructions.end(), [](const std::string& raw) {
                           return ParseRtlLoopNoteKind(raw) == RtlLoopNoteKind::kLoopBeg;
                         });
    };

    for (size_t join_b = 2; join_b + 2 < num_blocks; ++join_b) {
      const size_t fall_b = join_b - 1, exit_b = join_b + 1, after_b = exit_b + 1;
      if (is_addr_vec_target[join_b] || is_addr_vec_target[exit_b] || preds[join_b].size() != 2 ||
          preds[exit_b].size() != 1 || preds[exit_b][0] != join_b) {
        continue;
      }
      const size_t pred_b = preds[join_b][0] == fall_b
                                ? preds[join_b][1]
                                : (preds[join_b][1] == fall_b ? preds[join_b][0] : num_blocks);
      if (pred_b >= fall_b) continue;

      const RtlBasicBlock& join_blk = cfg->rpo_blocks[join_b];
      const RtlBasicBlock& fall_blk = cfg->rpo_blocks[fall_b];
      const RtlBasicBlock& exit_blk = cfg->rpo_blocks[exit_b];
      const RtlBasicBlock& pred_blk = cfg->rpo_blocks[pred_b];
      if (join_blk.instructions.empty() || join_blk.has_trailing_barrier ||
          !join_blk.addr_vec_targets.empty() || join_blk.successors.size() != 2 ||
          fall_blk.instructions.empty() || fall_blk.has_trailing_barrier ||
          !fall_blk.addr_vec_targets.empty() ||
          fall_blk.successors != std::vector<size_t>{join_b} || exit_blk.instructions.empty() ||
          exit_blk.has_trailing_barrier || !exit_blk.addr_vec_targets.empty() ||
          exit_blk.successors != std::vector<size_t>{after_b} || pred_blk.instructions.size() < 2 ||
          !pred_blk.addr_vec_targets.empty() ||
          pred_blk.successors != std::vector<size_t>{join_b}) {
        continue;
      }

      const size_t loop_hdr =
          join_blk.successors[0] == exit_b
              ? join_blk.successors[1]
              : (join_blk.successors[1] == exit_b ? join_blk.successors[0] : num_blocks);
      if (loop_hdr <= pred_b || loop_hdr > fall_b ||
          !std::any_of(preds[after_b].begin(), preds[after_b].end(),
                       [&](size_t q) { return q != exit_b && q >= loop_hdr && q < join_b; }) ||
          (!has_loop_beg(loop_hdr) && !has_loop_beg(loop_hdr - 1))) {
        continue;
      }

      auto join_nn = CollectNonNoteIndices(join_blk, /*forbid_loop_beg=*/true,
                                           /*forbid_loop_end=*/true);
      auto exit_nn = CollectNonNoteIndices(exit_blk, /*forbid_loop_beg=*/true,
                                           /*forbid_loop_end=*/false);
      if (!join_nn.has_value() || join_nn->empty() || !exit_nn.has_value() || exit_nn->empty()) {
        continue;
      }
      bool ok = true;
      for (size_t k = 0; k < join_nn->size() && ok; ++k) {
        auto p = ParsePatternAndNotes(join_blk.instructions[(*join_nn)[k]]);
        ok = p.ok() &&
             (k + 1 == join_nn->size() ? IsCondJumpExpr(p->pattern) : IsCrossJumpableBodyInsn(*p));
      }
      for (size_t idx : *exit_nn) {
        auto p = ParsePatternAndNotes(exit_blk.instructions[idx]);
        if (!p.ok() || !IsCrossJumpableBodyInsn(*p)) {
          ok = false;
          break;
        }
      }
      auto pred_last = LastNonNoteParsed(pred_blk);
      if (!ok || !pred_last.has_value() || pred_last->first == 0 ||
          !IsSimpleUncondJumpExpr(pred_last->second.pattern)) {
        continue;
      }
      const size_t pred_jump_idx = pred_last->first;
      auto pred_prev = LastNonNoteParsed(pred_blk, pred_jump_idx);
      auto fall_last = LastNonNoteParsed(fall_blk);
      if (!pred_prev.has_value() || !fall_last.has_value() ||
          pred_prev->second.pattern == fall_last->second.pattern) {
        continue;
      }

      // 1. Copy `join_b` non-notes onto `pred_b`; 2. Insert `pre_exit_b` at `pred_b + 1`;
      // 3. Merge `join_b` onto `fall_b` and erase `join_b`.
      for (size_t b_sync : {pred_b, fall_b, join_b, exit_b}) SyncBlockRtl(cfg->rpo_blocks[b_sync]);
      std::vector<std::string> trailing_notes(pred_blk.instructions.begin() + pred_jump_idx + 1,
                                              pred_blk.instructions.end());
      std::vector<RtlInsn> trailing_rtl(pred_blk.rtl_insns.begin() + pred_jump_idx + 1,
                                        pred_blk.rtl_insns.end());

      RtlBasicBlock pre_exit_blk;
      for (size_t idx : *exit_nn) {
        pre_exit_blk.instructions.push_back(exit_blk.instructions[idx]);
        pre_exit_blk.rtl_insns.push_back(exit_blk.rtl_insns[idx]);
      }
      RtlInsn after_jmp;
      after_jmp.SetFromExpr(
          RtlExpr::MakeSet(RtlExpr::MakePc(), RtlExpr::MakeSymbolicLabelRef("L_after")));
      pre_exit_blk.AddInsn(std::move(after_jmp));
      pre_exit_blk.has_trailing_barrier = true;
      pre_exit_blk.successors = {after_b};

      std::vector<size_t> pred_new_succs;
      for (size_t s : join_blk.successors) {
        pred_new_succs.push_back(s == exit_b ? pred_b + 1 : loop_hdr + 1);
      }
      auto& pred_mut = cfg->rpo_blocks[pred_b];
      pred_mut.instructions.resize(pred_jump_idx);
      pred_mut.rtl_insns.resize(pred_jump_idx);
      if (uncross_copied_start_idx != nullptr &&
          (*uncross_copied_start_idx)[pred_b] == std::string::npos) {
        (*uncross_copied_start_idx)[pred_b] = pred_mut.instructions.size();
      }
      for (size_t idx : *join_nn) {
        pred_mut.instructions.push_back(join_blk.instructions[idx]);
        pred_mut.rtl_insns.push_back(join_blk.rtl_insns[idx]);
      }
      pred_mut.has_trailing_barrier = false;
      pred_mut.successors = std::move(pred_new_succs);

      auto& fall_mut = cfg->rpo_blocks[fall_b];
      fall_mut.instructions.insert(fall_mut.instructions.end(), join_blk.instructions.begin(),
                                   join_blk.instructions.end());
      fall_mut.rtl_insns.insert(fall_mut.rtl_insns.end(), join_blk.rtl_insns.begin(),
                                join_blk.rtl_insns.end());
      fall_mut.successors = join_blk.successors;
      fall_mut.addr_vec_targets = join_blk.addr_vec_targets;
      fall_mut.has_trailing_barrier = join_blk.has_trailing_barrier;

      auto map_idx = [&](size_t& idx) {
        if (idx > pred_b && idx < join_b) {
          idx += 1;
        } else if (idx == join_b) {
          idx = fall_b + 1;
        }
      };
      for (size_t b = 0; b < num_blocks; ++b) {
        if (b == pred_b || b == join_b) continue;
        for (size_t& s : cfg->rpo_blocks[b].successors) map_idx(s);
        for (size_t& t : cfg->rpo_blocks[b].addr_vec_targets) map_idx(t);
      }

      if (provenance != nullptr && provenance->size() == num_blocks) {
        (*provenance)[pred_b].insert((*provenance)[join_b].begin(), (*provenance)[join_b].end());
        (*provenance)[fall_b].insert((*provenance)[join_b].begin(), (*provenance)[join_b].end());
        absl::btree_set<size_t> pre_exit_prov = (*provenance)[pred_b];
        pre_exit_prov.insert((*provenance)[exit_b].begin(), (*provenance)[exit_b].end());
        provenance->erase(provenance->begin() + static_cast<ptrdiff_t>(join_b));
        provenance->insert(provenance->begin() + static_cast<ptrdiff_t>(pred_b + 1),
                           std::move(pre_exit_prov));
      }
      if (uncross_copied_start_idx != nullptr && uncross_copied_start_idx->size() == num_blocks) {
        uncross_copied_start_idx->erase(uncross_copied_start_idx->begin() +
                                        static_cast<ptrdiff_t>(join_b));
        uncross_copied_start_idx->insert(
            uncross_copied_start_idx->begin() + static_cast<ptrdiff_t>(pred_b + 1), size_t{0});
      }
      cfg->rpo_blocks.erase(cfg->rpo_blocks.begin() + static_cast<ptrdiff_t>(join_b));
      cfg->rpo_blocks.insert(cfg->rpo_blocks.begin() + static_cast<ptrdiff_t>(pred_b + 1),
                             std::move(pre_exit_blk));

      if (!trailing_notes.empty() && pred_b + 2 < cfg->rpo_blocks.size()) {
        auto& next_mut = cfg->rpo_blocks[pred_b + 2];
        SyncBlockRtl(next_mut);
        next_mut.instructions.insert(next_mut.instructions.begin(), trailing_notes.begin(),
                                     trailing_notes.end());
        next_mut.rtl_insns.insert(next_mut.rtl_insns.begin(), trailing_rtl.begin(),
                                  trailing_rtl.end());
      }
      any_changed = changed = true;
      break;
    }
  }
  return any_changed;
}

bool UnCrossJumpChainedPureFallthroughStoreTails(RtlControlFlowGraph* cfg, const RegFacts& facts,
                                                 const MachineModel& mm, bool runs_sched2,
                                                 std::vector<size_t>* uncross_copied_start_idx,
                                                 BlockProvenance* provenance) {
  const size_t num_blocks = cfg->rpo_blocks.size();
  if (num_blocks < 3) {
    return false;
  }

  auto block_defines_hard_reg = [](const RtlBasicBlock& blk, int hr) {
    for (size_t rev = blk.instructions.size(); rev > 0; --rev) {
      auto parsed = ParsePatternAndNotes(blk.instructions[rev - 1]);
      if (!parsed.ok() || IsSimpleUncondJumpExpr(parsed->pattern)) {
        continue;
      }
      const RtlExpr& pat = parsed->pattern;
      if (pat.IsSet() && pat.SetDest().IsHardReg() && pat.SetDest().RegNo() == hr) {
        return true;
      }
      if (pat.IsParallel()) {
        for (const RtlExpr& ch : pat.children) {
          if (ch.IsSet() && ch.SetDest().IsHardReg() && ch.SetDest().RegNo() == hr) {
            return true;
          }
        }
      }
    }
    return false;
  };

  std::vector<bool> is_addr_vec_target(num_blocks, false);
  std::vector<bool> block_has_label(num_blocks, false);
  for (size_t b = 0; b < num_blocks; ++b) {
    const auto& blk = cfg->rpo_blocks[b];
    if (blk.has_label) {
      block_has_label[b] = true;
    }
    const bool ends_uncond = !blk.instructions.empty() &&
                             IsAnyJumpOrReturnInsn(blk.instructions.back()) &&
                             blk.successors.size() <= 1;
    for (size_t t : blk.addr_vec_targets) {
      if (t < num_blocks) {
        is_addr_vec_target[t] = true;
        block_has_label[t] = true;
      }
    }
    for (size_t s : blk.successors) {
      if (s < num_blocks && (s != b + 1 || ends_uncond)) {
        block_has_label[s] = true;
      }
    }
  }

  std::vector<bool> absorbed(num_blocks, false);
  bool any_absorbed = false;

  for (size_t join_b = num_blocks - 1; join_b > 0; --join_b) {
    if (absorbed[join_b] || is_addr_vec_target[join_b]) {
      continue;
    }
    const auto& join_blk = cfg->rpo_blocks[join_b];
    if (!block_has_label[join_b] || join_blk.instructions.empty() ||
        !join_blk.addr_vec_targets.empty() || join_blk.successors.size() != 1) {
      continue;
    }
    const size_t next_b = join_blk.successors[0];
    size_t layout_next = join_b + 1;
    while (layout_next < num_blocks && absorbed[layout_next]) {
      ++layout_next;
    }
    if (next_b != layout_next || next_b >= num_blocks || !block_has_label[next_b] ||
        cfg->rpo_blocks[next_b].instructions.empty()) {
      continue;
    }
    if (auto next_head = ParsePatternAndNotes(cfg->rpo_blocks[next_b].instructions.front());
        !next_head.ok() || next_head->pattern.op == RtlOp::kReturn ||
        IsSimpleUncondJumpExpr(next_head->pattern)) {
      continue;
    }

    std::vector<RtlPatternAndNotes> tail_parsed;
    tail_parsed.reserve(join_blk.instructions.size());
    bool all_body_ok = true;
    bool all_unit_latency_body = true;
    for (const std::string& pat : join_blk.instructions) {
      auto parsed = ParsePatternAndNotes(pat);
      if (!parsed.ok() || !IsCrossJumpableBodyInsn(*parsed)) {
        all_body_ok = false;
        break;
      }
      if (!IsUnitLatencyAluOrStore(*parsed, mm)) {
        all_unit_latency_body = false;
      }
      tail_parsed.push_back(std::move(*parsed));
    }
    if (!all_body_ok || !tail_parsed.front().pattern.IsSet()) {
      continue;
    }
    const RtlPatternAndNotes& head_parsed = tail_parsed.front();
    std::vector<int> consumed_candidates;
    int preserved_dst_hr = -1;
    if (head_parsed.pattern.SetDest().op == RtlOp::kMem) {
      for (const RtlRegNote& n : head_parsed.reg_notes) {
        if (n.kind == RtlMachineMode::kRegDead && n.datum.IsHardReg()) {
          const int dr = n.datum.RegNo();
          if (dr >= 2 && dr < 64 && dr != 28 && dr != 29 &&
              (head_parsed.pattern.SetSrc().ContainsReg(dr) ||
               head_parsed.pattern.SetDest().ContainsReg(dr))) {
            consumed_candidates.push_back(dr);
          }
        }
      }
      // Mirrors `flow.c:2506` + `jump.c:2371-2563` (`do_cross_jump`): a pure
      // fallthrough store tail `(set (mem ...) (reg src))` cross-jumped across
      // predecessors that each compute `src` may keep `src` live into `next_b`
      // (no `REG_DEAD` on `src`, e.g., when only the base pointer dies here).
      if (head_parsed.pattern.SetSrc().IsHardReg()) {
        const int sr = head_parsed.pattern.SetSrc().RegNo();
        const auto next_live_it = cfg->sideband.basic_block_live_at_start.find(next_b);
        const bool sr_live_at_next =
            next_live_it != cfg->sideband.basic_block_live_at_start.end() &&
            next_live_it->second.contains(sr);
        if (sr >= 2 && sr < 64 && sr != 28 && sr != 29 && sr_live_at_next &&
            std::find(consumed_candidates.begin(), consumed_candidates.end(), sr) ==
                consumed_candidates.end()) {
          consumed_candidates.push_back(sr);
        }
      }
    } else if (head_parsed.pattern.SetDest().IsHardReg() &&
               !head_parsed.pattern.SetDest().flags.integrated &&
               head_parsed.pattern.SetSrc().op != RtlOp::kReg) {
      preserved_dst_hr = head_parsed.pattern.SetDest().RegNo();
      int dead_cand = -1;
      int dead_count = 0;
      for (const RtlRegNote& n : head_parsed.reg_notes) {
        if (n.kind == RtlMachineMode::kRegDead && n.datum.IsHardReg()) {
          const int dr = n.datum.RegNo();
          if (dr != preserved_dst_hr && dr >= 2 && dr < 64 && dr != 28 && dr != 29) {
            dead_cand = dr;
            ++dead_count;
          }
        }
      }
      if (dead_count == 1 && head_parsed.pattern.SetSrc().ContainsReg(dead_cand)) {
        consumed_candidates.push_back(dead_cand);
      }
    }
    if (consumed_candidates.empty()) {
      continue;
    }

    std::vector<size_t> preds;
    for (size_t b = 0; b < num_blocks; ++b) {
      if (!absorbed[b] &&
          std::find(cfg->rpo_blocks[b].successors.begin(), cfg->rpo_blocks[b].successors.end(),
                    join_b) != cfg->rpo_blocks[b].successors.end()) {
        preds.push_back(b);
      }
    }
    size_t layout_prev = join_b;
    while (layout_prev > 0 && absorbed[layout_prev - 1]) {
      --layout_prev;
    }
    if (preds.size() < 2 || layout_prev == 0 ||
        !AreValidCrossJumpPredecessors(*cfg, preds, join_b, layout_prev - 1)) {
      continue;
    }
    // Mirrors `jump.c:1985` (`INSN_UID(JUMP_LABEL) >= max_uid`) and
    // `jump.c:2391-2393` (`find_cross_jump` scanning past `CODE_LABEL`s in the
    // target stream): when two unconditional-jump predecessors still carry
    // identical cross-jumpable tails (either directly into `join_b` or via a
    // nested jump-chain-proved pure-fallthrough join block `layout_prev - 1`),
    // `join_b`'s label was synthesized by `do_cross_jump` regardless of
    // instruction latency (e.g., multi-cycle FP arithmetic).
    const absl::Span<const size_t> copied_starts =
        uncross_copied_start_idx != nullptr ? absl::MakeConstSpan(*uncross_copied_start_idx)
                                            : absl::Span<const size_t>{};
    const bool has_direct_jump_chain_proof =
        HasJumpChainBlockedIdenticalPredTails(*cfg, preds, join_b, copied_starts);
    const std::optional<NestedJumpChainFallthrough> nested_ft =
        FindNestedJumpChainFallthroughPred(*cfg, layout_prev - 1, join_b, absorbed,
                                           is_addr_vec_target, block_has_label, copied_starts);
    const bool has_jump_chain_proof = has_direct_jump_chain_proof || nested_ft.has_value();
    if (!all_unit_latency_body && !has_jump_chain_proof) {
      continue;
    }

    const bool any_consumed_defined_by_all_preds =
        std::any_of(consumed_candidates.begin(), consumed_candidates.end(), [&](int cand_hr) {
          return std::all_of(preds.begin(), preds.end(), [&](size_t pred_b) {
            if (block_defines_hard_reg(cfg->rpo_blocks[pred_b], cand_hr)) {
              return true;
            }
            if (nested_ft.has_value() && pred_b == nested_ft->inner_b) {
              return std::all_of(nested_ft->inner_preds.begin(), nested_ft->inner_preds.end(),
                                 [&](size_t sub_b) {
                                   return block_defines_hard_reg(cfg->rpo_blocks[sub_b], cand_hr);
                                 });
            }
            return false;
          });
        });
    if (!any_consumed_defined_by_all_preds) {
      continue;
    }
    bool preserved_dst_rmw_dead_in_tail = false;
    if (preserved_dst_hr >= 0 && tail_parsed.size() >= 2 &&
        head_parsed.pattern.SetSrc().ContainsReg(preserved_dst_hr)) {
      for (size_t t = 1; t < tail_parsed.size(); ++t) {
        if (HasRegDeadForRegno(tail_parsed[t], preserved_dst_hr)) {
          preserved_dst_rmw_dead_in_tail = true;
          break;
        }
        const RtlExpr& tpat = tail_parsed[t].pattern;
        if (tpat.IsSet() && tpat.SetDest().IsHardReg() &&
            tpat.SetDest().RegNo() == preserved_dst_hr) {
          break;
        }
      }
    }
    if (cfg->rpo_blocks[join_b].rtl_insns.size() != cfg->rpo_blocks[join_b].instructions.size()) {
      cfg->rpo_blocks[join_b].SyncRtlInsnsFromInstructions();
    }
    const absl::btree_set<int> join_live_at_end =
        runs_sched2 ? BuildBlockLiveAtEnd(*cfg, join_b) : absl::btree_set<int>{};
    bool preds_ok = true;
    for (size_t pred_b : preds) {
      if (nested_ft.has_value() && pred_b == nested_ft->inner_b) {
        RtlBasicBlock& inner_blk = cfg->rpo_blocks[nested_ft->inner_b];
        if (inner_blk.rtl_insns.size() != inner_blk.instructions.size()) {
          inner_blk.SyncRtlInsnsFromInstructions();
        }
        if (preserved_dst_hr >= 0 && block_defines_hard_reg(inner_blk, preserved_dst_hr)) {
          preds_ok = false;
          break;
        }
        std::vector<RtlPatternAndNotes> combined_parsed = nested_ft->inner_parsed;
        combined_parsed.insert(combined_parsed.end(), tail_parsed.begin(), tail_parsed.end());
        std::vector<RtlInsn> combined_rtl = inner_blk.rtl_insns;
        combined_rtl.insert(combined_rtl.end(), cfg->rpo_blocks[join_b].rtl_insns.begin(),
                            cfg->rpo_blocks[join_b].rtl_insns.end());
        for (size_t sub_b : nested_ft->inner_preds) {
          const RtlBasicBlock& sub_blk = cfg->rpo_blocks[sub_b];
          if (preserved_dst_hr >= 0) {
            const bool sub_defines_dst = block_defines_hard_reg(sub_blk, preserved_dst_hr);
            if (preserved_dst_rmw_dead_in_tail ? !sub_defines_dst : sub_defines_dst) {
              preds_ok = false;
              break;
            }
          }
          if (runs_sched2 && !IsExpandedPredSched2Achievable(sub_blk, combined_parsed, combined_rtl,
                                                             combined_parsed.size(), facts, mm,
                                                             join_live_at_end)) {
            preds_ok = false;
            break;
          }
        }
        if (!preds_ok) {
          break;
        }
        continue;
      }
      const auto& pred_blk = cfg->rpo_blocks[pred_b];
      if (preserved_dst_hr >= 0) {
        const bool pred_defines_dst = block_defines_hard_reg(pred_blk, preserved_dst_hr);
        if (preserved_dst_rmw_dead_in_tail ? !pred_defines_dst : pred_defines_dst) {
          preds_ok = false;
          break;
        }
      }
      if (runs_sched2) {
        bool all_unit_latency = true;
        for (const std::string& pat : pred_blk.instructions) {
          auto parsed = ParsePatternAndNotes(pat);
          if (!parsed.ok() || parsed->pattern.op == RtlOp::kNote ||
              IsEpilogueOrControlTopExpr(parsed->pattern)) {
            continue;
          }
          if (!IsUnitLatencyAluOrStore(*parsed, mm)) {
            all_unit_latency = false;
            break;
          }
        }
        const bool is_mem_store_head = head_parsed.pattern.SetDest().op == RtlOp::kMem;
        if (!all_unit_latency &&
            ((!preserved_dst_rmw_dead_in_tail && !is_mem_store_head && !has_jump_chain_proof) ||
             !IsExpandedPredSched2Achievable(pred_blk, tail_parsed,
                                             cfg->rpo_blocks[join_b].rtl_insns, tail_parsed.size(),
                                             facts, mm, join_live_at_end))) {
          preds_ok = false;
          break;
        }
      }
    }
    if (!preds_ok) {
      continue;
    }

    const std::vector<std::string> tail_insns = cfg->rpo_blocks[join_b].instructions;
    const std::vector<RtlInsn> tail_rtl_insns = cfg->rpo_blocks[join_b].rtl_insns;
    for (size_t pred_b : preds) {
      const size_t start_idx =
          AppendInsnsBeforeTrailingJump(&cfg->rpo_blocks[pred_b], tail_insns, tail_rtl_insns);
      if (uncross_copied_start_idx != nullptr && pred_b < uncross_copied_start_idx->size()) {
        (*uncross_copied_start_idx)[pred_b] =
            std::min((*uncross_copied_start_idx)[pred_b], start_idx);
      }
      if (provenance != nullptr && pred_b < provenance->size() && join_b < provenance->size()) {
        (*provenance)[pred_b].insert((*provenance)[join_b].begin(), (*provenance)[join_b].end());
      }
      cfg->rpo_blocks[pred_b].successors[0] = next_b;
    }
    absorbed[join_b] = true;
    any_absorbed = true;
  }

  if (any_absorbed) {
    CompactAbsorbedBlocks(cfg, absorbed);
    if (uncross_copied_start_idx != nullptr && uncross_copied_start_idx->size() == num_blocks) {
      std::vector<size_t> compacted_starts;
      compacted_starts.reserve(cfg->rpo_blocks.size());
      for (size_t b = 0; b < num_blocks; ++b) {
        if (!absorbed[b]) compacted_starts.push_back((*uncross_copied_start_idx)[b]);
      }
      *uncross_copied_start_idx = std::move(compacted_starts);
    }
    if (provenance != nullptr && provenance->size() == num_blocks) {
      BlockProvenance compacted_prov;
      compacted_prov.reserve(cfg->rpo_blocks.size());
      for (size_t b = 0; b < num_blocks; ++b) {
        if (!absorbed[b]) compacted_prov.push_back(std::move((*provenance)[b]));
      }
      *provenance = std::move(compacted_prov);
    }
  }
  return any_absorbed;
}

// Mirrors `jump.c:452-458` vs `jump.c:1978, 2371-2563`: Phase 1 (`noop_moves`)
// strips the first preceding `REG_DEAD dreg` in the same `CODE_LABEL`-free run
// before Phase 2 (`do_cross_jump`) lifts shared tails into a multi-predecessor
// join block. If `shared_insns[p]` still carries a surviving `REG_DEAD` note
// overlapping `dreg` ahead of a later reg-to-reg move `(set dreg sreg)` inside
// `join_b`, `shared_insns[0..p]` must have resided behind `join_b`'s
// `CODE_LABEL` before `do_cross_jump`.
size_t SelectSurvivingRegDeadCrossJumpPrefixLen(absl::Span<const std::string> shared_insns,
                                                absl::Span<const std::string> epilogue_insns,
                                                const MachineModel& mm) {
  std::vector<RtlPatternAndNotes> join_parsed;
  join_parsed.reserve(shared_insns.size() + epilogue_insns.size());
  for (const std::string& raw : shared_insns) {
    auto p = ParsePatternAndNotes(raw);
    if (!p.ok()) {
      return 0;
    }
    join_parsed.push_back(std::move(*p));
  }
  for (const std::string& raw : epilogue_insns) {
    auto p = ParsePatternAndNotes(raw);
    if (!p.ok()) {
      return 0;
    }
    join_parsed.push_back(std::move(*p));
  }

  size_t min_prefix_len = 0;
  for (size_t q = 1; q < join_parsed.size(); ++q) {
    const RtlExpr& pat = join_parsed[q].pattern;
    if (!IsNormalNonJumpNonCallInsn(pat) || !pat.IsSet()) {
      continue;
    }
    const int sreg = TrueRegnum(pat.SetSrc());
    const int dreg = TrueRegnum(pat.SetDest());
    if (sreg < 0 || dreg < 0 || sreg == dreg) {
      continue;
    }
    for (size_t prev = q; prev > 0;) {
      --prev;
      if (join_parsed[prev].pattern.op == RtlOp::kNote) {
        continue;
      }
      bool has_dead = false;
      for (const RtlRegNote& note : join_parsed[prev].reg_notes) {
        if (note.kind == RtlMachineMode::kRegDead && note.datum.IsHardReg()) {
          const int nr = note.datum.RegNo();
          const int nregs = std::max(1, mm.HardRegNRegs(nr, note.datum.mode));
          if (dreg >= nr && dreg < nr + nregs) {
            has_dead = true;
            break;
          }
        }
      }
      if (has_dead) {
        if (prev < shared_insns.size() && (prev + 1 < q || !pat.SetDest().flags.integrated)) {
          min_prefix_len = std::max(min_prefix_len, prev + 1);
        }
        break;
      }
    }
  }
  return min_prefix_len;
}

// Distinct from `sched_stage0_attribution.cc` (`0x53320100`..`0x53320700`) and
// `sched_stage0_rmw_dead_notes.cc` (`0x53320800`).
constexpr uint64_t kStage2JoinUncrossJumpChoicePrefix = uint64_t{0x53320900u} << 32;
constexpr uint64_t kStage2CondBranchJoinCloneChoicePrefix = uint64_t{0x53320A00u} << 32;

struct PendingJoinUncrossChoice {
  uint64_t choice_id = 0;
  size_t join_b = 0;
  absl::btree_set<size_t> input_blocks;
};

// Mirrors `jump.c:2406-2410, 2537-2563` (`find_cross_jump` / `do_cross_jump`):
// when a labeled unconditional-jump tail block (`>= 1` body insn with a
// `REG_DEAD` allocatable hard reg + unconditional jump) is targeted by both a
// fallthrough predecessor `join_b - 1` and a non-fallthrough conditional branch
// `p != join_b - 1`, `jump2` may have merged a distinct labeled copy for `p`
// into `join_b` (reducing `minimum` at `CODE_LABEL`). Exposes a 2-alternative
// choice (`alt = 0`: keep merged; `alt = 1`: clone `join_b` at `join_b + 1` for
// non-fallthrough conditional-branch predecessors) so downstream `global_alloc`
// conflicts can recover exact `reg_n_refs`/`reg_n_deaths`.
void UnCrossJumpCondBranchJoinBlocks(RtlControlFlowGraph* out, const StageAssignments& assignments,
                                     std::vector<size_t>* uncross_copied_start_idx,
                                     BlockProvenance* provenance,
                                     std::vector<PendingJoinUncrossChoice>* pending_choices) {
  const size_t init_num_blocks = out->rpo_blocks.size();
  if (init_num_blocks < 3) return;
  for (size_t join_b = init_num_blocks - 1; join_b >= 1; --join_b) {
    bool is_av_target = false;
    std::vector<size_t> preds_of_join;
    for (size_t b = 0; b < out->rpo_blocks.size(); ++b) {
      for (size_t s : out->rpo_blocks[b].successors) {
        if (s == join_b) preds_of_join.push_back(b);
      }
      for (size_t t : out->rpo_blocks[b].addr_vec_targets) {
        if (t == join_b) is_av_target = true;
      }
    }
    const RtlBasicBlock& join_blk = out->rpo_blocks[join_b];
    if (is_av_target || preds_of_join.size() < 2 || join_blk.instructions.size() < 2 ||
        !join_blk.addr_vec_targets.empty() || join_blk.successors.size() != 1 ||
        join_blk.successors[0] == join_b + 1) {
      continue;
    }
    auto non_note = CollectNonNoteIndices(join_blk, /*forbid_loop_beg=*/true,
                                          /*forbid_loop_end=*/true);
    if (!non_note.has_value() || non_note->size() < 2) continue;
    bool join_ok = true;
    bool has_dead_alloc_reg = false;
    for (size_t k = 0; k < non_note->size() && join_ok; ++k) {
      auto p = ParsePatternAndNotes(join_blk.instructions[(*non_note)[k]]);
      if (!p.ok()) {
        join_ok = false;
      } else if (k + 1 == non_note->size()) {
        join_ok = IsSimpleUncondJumpExpr(p->pattern);
      } else if (!IsCrossJumpableBodyInsn(*p)) {
        join_ok = false;
      } else {
        for (const RtlRegNote& rn : p->reg_notes) {
          if (rn.kind == RtlMachineMode::kRegDead && rn.datum.IsHardReg()) {
            const int hr = rn.datum.RegNo();
            if (hr >= 2 && hr < 64 && hr != 28 && hr != 29) has_dead_alloc_reg = true;
          }
        }
      }
    }
    if (!join_ok || !has_dead_alloc_reg) continue;

    bool has_fall_pred = false;
    std::vector<size_t> cond_preds;
    for (size_t p : preds_of_join) {
      auto last_p = LastNonNoteParsed(out->rpo_blocks[p]);
      if (!last_p.has_value()) continue;
      if (p == join_b - 1 && !out->rpo_blocks[p].has_trailing_barrier &&
          !IsSimpleUncondJumpExpr(last_p->second.pattern)) {
        has_fall_pred = true;
      } else if (p != join_b - 1 && IsCondJumpExpr(last_p->second.pattern)) {
        cond_preds.push_back(p);
      }
    }
    if (!has_fall_pred || cond_preds.empty()) continue;

    const uint64_t choice_id =
        kStage2CondBranchJoinCloneChoicePrefix | static_cast<uint64_t>(join_b);
    if (pending_choices != nullptr) {
      absl::btree_set<size_t> in_blocks;
      if (provenance != nullptr && join_b < provenance->size()) {
        in_blocks.insert((*provenance)[join_b].begin(), (*provenance)[join_b].end());
        for (size_t p : preds_of_join) {
          if (p < provenance->size()) {
            in_blocks.insert((*provenance)[p].begin(), (*provenance)[p].end());
          }
        }
      } else {
        in_blocks.insert(join_b);
        in_blocks.insert(preds_of_join.begin(), preds_of_join.end());
      }
      pending_choices->push_back(PendingJoinUncrossChoice{choice_id, join_b, std::move(in_blocks)});
    }
    const auto ait = assignments.find(choice_id);
    if (ait == assignments.end() || ait->second != 1) continue;

    SyncBlockRtl(out->rpo_blocks[join_b]);
    RtlBasicBlock clone_blk = out->rpo_blocks[join_b];
    clone_blk.has_label = true;
    clone_blk.has_trailing_barrier = true;
    auto shift = [join_b](size_t& idx) {
      if (idx > join_b) idx += 1;
    };
    for (auto& blk : out->rpo_blocks) {
      for (size_t& s : blk.successors) shift(s);
      for (size_t& t : blk.addr_vec_targets) shift(t);
    }
    for (size_t& s : clone_blk.successors) shift(s);
    for (size_t p : cond_preds) {
      for (size_t& s : out->rpo_blocks[p].successors) {
        if (s == join_b) s = join_b + 1;
      }
    }
    const auto insert_pos = static_cast<ptrdiff_t>(join_b + 1);
    out->rpo_blocks.insert(out->rpo_blocks.begin() + insert_pos, std::move(clone_blk));
    if (uncross_copied_start_idx != nullptr && join_b < uncross_copied_start_idx->size()) {
      uncross_copied_start_idx->insert(uncross_copied_start_idx->begin() + insert_pos, size_t{0});
    }
    if (provenance != nullptr && join_b < provenance->size()) {
      const absl::btree_set<size_t> src = (*provenance)[join_b];
      provenance->insert(provenance->begin() + insert_pos, src);
    }
  }
}

// Un-merges cross-jumped shared prefixes from join blocks back into incoming
// predecessors (`jump.c:1978, 2371-2563`) using `SelectSched2SafeSharedPrefixLen`.
// Mirrors `jump.c:1978-2001, 2371-2432` (`jump_optimize` + `find_cross_jump`):
// when two unconditional-jump predecessors `p1 != p2` of `join_b` still end
// with matching cross-jumpable instructions before `(set (pc) (label_ref ...))`
// (at least 2 insns, or 1 insn directly preceded by a block-head label),
// `jump2` could ONLY have skipped cross-jumping `p1` and `p2` into each other
// if `INSN_UID(JUMP_LABEL) >= max_uid` (`jump.c:1985`) — i.e., `join_b`'s
// `CODE_LABEL` was newly synthesized by `do_cross_jump` during `jump2`.
bool HasJumpChainBlockedIdenticalPredTails(const RtlControlFlowGraph& cfg,
                                           absl::Span<const size_t> preds, size_t join_b,
                                           absl::Span<const size_t> uncross_copied_start_idx) {
  struct PredTail {
    std::vector<RtlPatternAndNotes> body;
    bool has_head_label = false;
  };
  auto extract_body = [&](size_t pb, bool strip_trailing_jump) -> std::optional<PredTail> {
    const RtlBasicBlock& blk = cfg.rpo_blocks[pb];
    size_t end = blk.instructions.size();
    if (strip_trailing_jump) {
      if (end == 0) return std::nullopt;
      auto last_pn = ParsePatternAndNotes(blk.instructions.back());
      if (!last_pn.ok() || !last_pn->pattern.IsSet() ||
          last_pn->pattern.SetDest().op != RtlOp::kPc ||
          last_pn->pattern.SetSrc().op != RtlOp::kLabelRef) {
        return std::nullopt;
      }
      --end;
    }
    PredTail tail;
    // Mirrors `jump.c:2406-2413` (`GET_CODE (p1) == CODE_LABEL`): only an actual
    // block-head `CODE_LABEL` justifies 1-insn cross-jumping.
    tail.has_head_label = blk.has_label;
    for (size_t idx = 0; idx < end; ++idx) {
      auto pn = ParsePatternAndNotes(blk.instructions[idx]);
      if (!pn.ok()) return std::nullopt;
      if (pn->pattern.op == RtlOp::kNote) continue;
      if (idx < blk.rtl_insns.size() && blk.rtl_insns[idx].has_explicit_call_fusage &&
          !pn->has_explicit_call_fusage) {
        pn->has_explicit_call_fusage = true;
        pn->call_fusage = blk.rtl_insns[idx].call_fusage;
      }
      tail.body.push_back(std::move(*pn));
    }
    return tail;
  };
  std::vector<PredTail> jump_preds;
  for (size_t pb : preds) {
    if (pb + 1 == join_b) continue;
    // Predecessors whose tails were already expanded by an earlier un-cross-jump
    // (e.g., `UnCrossJumpChainedPureFallthroughStoreTails`) jumped to that
    // absorbed cross-jump label in `.jump2`, NOT directly to `join_b`, so their
    // identical tails are witnesses for that earlier label, not `join_b`.
    if (pb < uncross_copied_start_idx.size() && uncross_copied_start_idx[pb] != std::string::npos) {
      continue;
    }
    std::optional<PredTail> tail = extract_body(pb, /*strip_trailing_jump=*/true);
    if (tail.has_value() && !tail->body.empty() && IsCrossJumpableBodyInsn(tail->body.back())) {
      jump_preds.push_back(std::move(*tail));
    }
  }
  if (jump_preds.size() < 2) return false;
  auto insns_match = [](const RtlPatternAndNotes& a, const RtlPatternAndNotes& b) -> bool {
    if (!IsCrossJumpableBodyInsn(a) || !IsCrossJumpableBodyInsn(b) || a.pattern != b.pattern) {
      return false;
    }
    if (ContainsCallInExpr(a.pattern)) {
      return a.has_explicit_call_fusage == b.has_explicit_call_fusage &&
             a.call_fusage == b.call_fusage;
    }
    return true;
  };
  for (size_t i = 0; i < jump_preds.size(); ++i) {
    for (size_t j = i + 1; j < jump_preds.size(); ++j) {
      const auto& a = jump_preds[i].body;
      const auto& b = jump_preds[j].body;
      size_t matched = 0;
      while (matched < a.size() && matched < b.size() &&
             insns_match(a[a.size() - 1 - matched], b[b.size() - 1 - matched])) {
        ++matched;
      }
      if (matched >= 2 || (matched == 1 && ((a.size() == 1 && jump_preds[i].has_head_label) ||
                                            (b.size() == 1 && jump_preds[j].has_head_label)))) {
        return true;
      }
    }
  }
  return false;
}

// Because `do_cross_jump` is inherently many-to-one (identical shared prefix at
// a join block may either have been cross-jumped from predecessors or lived in
// the join block originally), records a 2-alternative `ChoicePoint`
// (`alt = 0`: un-cross-jump; `alt = 1`: leave join block un-split) whenever a
// heuristic prefix without surviving `REG_DEAD` proof is selected.
void UnCrossJumpJoinBlockPrefixes(RtlControlFlowGraph* out, const CompilationProfile& profile,
                                  const MipsTargetConfig& mips_cfg, const RegFacts& facts,
                                  const MachineModel& mm, const HardRegSet& call_used,
                                  bool runs_sched2, const StageAssignments& assignments,
                                  std::vector<size_t>* uncross_copied_start_idx,
                                  BlockProvenance* provenance,
                                  std::vector<PendingJoinUncrossChoice>* pending_choices) {
  const size_t num_blocks = out->rpo_blocks.size();
  if (uncross_copied_start_idx->size() != num_blocks) {
    uncross_copied_start_idx->assign(num_blocks, std::string::npos);
  }
  std::vector<std::vector<size_t>> preds(num_blocks);
  std::vector<bool> is_addr_vec_target(num_blocks, false);
  std::vector<bool> modified_head(num_blocks, false);
  std::vector<bool> modified_tail(num_blocks, false);
  for (size_t b = 0; b < num_blocks; ++b) {
    for (size_t s : out->rpo_blocks[b].successors) {
      preds[s].push_back(b);
    }
    for (size_t t : out->rpo_blocks[b].addr_vec_targets) {
      is_addr_vec_target[t] = true;
    }
  }

  for (size_t join_b = 1; join_b < num_blocks; ++join_b) {
    if (preds[join_b].size() < 2 || is_addr_vec_target[join_b] || modified_head[join_b] ||
        modified_tail[join_b] || out->rpo_blocks[join_b].instructions.empty() ||
        std::any_of(preds[join_b].begin(), preds[join_b].end(),
                    [&](size_t pb) { return modified_tail[pb]; }) ||
        !AreValidCrossJumpPredecessors(*out, preds[join_b], join_b, join_b - 1)) {
      continue;
    }

    auto& join_blk = out->rpo_blocks[join_b];
    if (join_blk.rtl_insns.size() != join_blk.instructions.size()) {
      join_blk.SyncRtlInsnsFromInstructions();
    }
    std::vector<std::string> shared_insns;
    std::vector<RtlInsn> shared_rtl_insns;
    std::vector<std::string> epilogue_insns;
    std::vector<RtlInsn> epilogue_rtl_insns;
    for (size_t idx = 0; idx < join_blk.instructions.size(); ++idx) {
      if (epilogue_insns.empty() && IsShareableCrossJumpInsn(join_blk.instructions[idx])) {
        shared_insns.push_back(join_blk.instructions[idx]);
        shared_rtl_insns.push_back(join_blk.rtl_insns[idx]);
      } else {
        epilogue_insns.push_back(join_blk.instructions[idx]);
        epilogue_rtl_insns.push_back(join_blk.rtl_insns[idx]);
      }
    }

    bool epilogue_has_active_head = false;
    if (preds[join_b].size() >= 2 && !epilogue_insns.empty()) {
      if (auto ep_parsed = ParsePatternAndNotes(epilogue_insns.front()); ep_parsed.ok()) {
        epilogue_has_active_head =
            IsCrossJumpableBodyInsn(*ep_parsed) && HasNonShareableEqualOrEquivNote(*ep_parsed);
      }
    }
    if (epilogue_has_active_head && shared_insns.size() == 1) {
      if (auto sh_parsed = ParsePatternAndNotes(shared_insns[0]);
          sh_parsed.ok() && sh_parsed->pattern.IsSet() &&
          sh_parsed->pattern.SetDest().op == RtlOp::kMem &&
          sh_parsed->pattern.SetSrc().IsHardReg()) {
        const int stored_hr = sh_parsed->pattern.SetSrc().RegNo();
        const RtlExpr& stored_mem = sh_parsed->pattern.SetDest();
        for (size_t pred_b : preds[join_b]) {
          const auto& pred_blk = out->rpo_blocks[pred_b];
          bool found_matching_equiv = false;
          for (size_t rev = pred_blk.instructions.size(); rev > 0; --rev) {
            auto pp = ParsePatternAndNotes(pred_blk.instructions[rev - 1]);
            if (!pp.ok() || !pp->pattern.IsSet() || !pp->pattern.SetDest().IsHardReg() ||
                pp->pattern.SetDest().RegNo() != stored_hr) {
              continue;
            }
            found_matching_equiv = std::any_of(
                pp->reg_notes.begin(), pp->reg_notes.end(), [&](const RtlRegNote& note) {
                  return note.kind == RtlMachineMode::kRegEquiv && note.datum == stored_mem;
                });
            break;
          }
          if (!found_matching_equiv) {
            epilogue_has_active_head = false;
            break;
          }
        }
      }
    }
    bool epilogue_is_control_or_use = false;
    if (!epilogue_has_active_head && !epilogue_insns.empty()) {
      auto ep_parsed = ParsePatternAndNotes(epilogue_insns.front());
      epilogue_is_control_or_use =
          ep_parsed.ok() &&
          (IsAnyJumpOrReturnTopExpr(ep_parsed->pattern) || ep_parsed->pattern.op == RtlOp::kUse);
    }
    bool popped_last = false;
    if (epilogue_has_active_head) {
      if (shared_insns.empty()) continue;
    } else {
      if (shared_insns.size() < 2 && !epilogue_is_control_or_use) continue;
      if (shared_insns.size() >= 2) {
        epilogue_insns.insert(epilogue_insns.begin(), shared_insns.back());
        epilogue_rtl_insns.insert(epilogue_rtl_insns.begin(), shared_rtl_insns.back());
        shared_insns.pop_back();
        shared_rtl_insns.pop_back();
        popped_last = true;
      }
    }

    bool is_fp_consumer_prefix = false;
    size_t safe_len =
        (epilogue_has_active_head || popped_last)
            ? SelectSched2SafeSharedPrefixLen(preds[join_b], *out, shared_insns, shared_rtl_insns,
                                              epilogue_insns, profile, mips_cfg, facts, mm,
                                              call_used, runs_sched2, &is_fp_consumer_prefix)
            : 0;
    // Mirrors `jump.c:2371-2563` (`do_cross_jump`): when `join_b` ends in a
    // jump/return/`(use)` epilogue, probe the unpopped shared span for an
    // FP-consumer tail without clobbering `shared_insns` for `reg_dead_len`.
    if (safe_len == 0 && !epilogue_has_active_head && epilogue_is_control_or_use && runs_sched2 &&
        (!shared_insns.empty() || popped_last)) {
      std::vector<std::string> full_shared = shared_insns, full_epi = epilogue_insns;
      std::vector<RtlInsn> full_shared_rtl = shared_rtl_insns, full_epi_rtl = epilogue_rtl_insns;
      if (popped_last) {
        full_shared.push_back(std::move(full_epi.front()));
        full_shared_rtl.push_back(std::move(full_epi_rtl.front()));
        full_epi.erase(full_epi.begin());
        full_epi_rtl.erase(full_epi_rtl.begin());
      }
      bool full_fp = false;
      const size_t full_len = SelectSched2SafeSharedPrefixLen(
          preds[join_b], *out, full_shared, full_shared_rtl, full_epi, profile, mips_cfg, facts, mm,
          call_used, runs_sched2, &full_fp);
      if (full_len > 0 && full_fp) {
        shared_insns = std::move(full_shared);
        shared_rtl_insns = std::move(full_shared_rtl);
        epilogue_insns = std::move(full_epi);
        epilogue_rtl_insns = std::move(full_epi_rtl);
        safe_len = full_len;
        is_fp_consumer_prefix = true;
      }
    }
    const size_t reg_dead_len =
        SelectSurvivingRegDeadCrossJumpPrefixLen(shared_insns, epilogue_insns, mm);
    if (reg_dead_len > safe_len) {
      safe_len = reg_dead_len;
      is_fp_consumer_prefix = false;
    }
    const bool jump_chain_blocked_proof =
        safe_len == 0 && !shared_insns.empty() && !epilogue_insns.empty() &&
        HasJumpChainBlockedIdenticalPredTails(*out, preds[join_b], join_b,
                                              *uncross_copied_start_idx);
    if (jump_chain_blocked_proof) {
      safe_len = 1;
      is_fp_consumer_prefix = false;
    }
    if (safe_len == 0) {
      continue;
    }
    if (safe_len < shared_insns.size()) {
      epilogue_insns.insert(epilogue_insns.begin(),
                            shared_insns.begin() + static_cast<ptrdiff_t>(safe_len),
                            shared_insns.end());
      epilogue_rtl_insns.insert(epilogue_rtl_insns.begin(),
                                shared_rtl_insns.begin() + static_cast<ptrdiff_t>(safe_len),
                                shared_rtl_insns.end());
      shared_insns.resize(safe_len);
      shared_rtl_insns.resize(safe_len);
    }
    if (shared_insns.empty() || epilogue_insns.empty()) {
      continue;
    }
    if (reg_dead_len == 0 && !jump_chain_blocked_proof) {
      const uint64_t choice_id = kStage2JoinUncrossJumpChoicePrefix | static_cast<uint64_t>(join_b);
      if (pending_choices != nullptr) {
        PendingJoinUncrossChoice pc;
        pc.choice_id = choice_id;
        pc.join_b = join_b;
        pc.input_blocks.insert(join_b);
        for (size_t pred_b : preds[join_b]) {
          pc.input_blocks.insert(pred_b);
        }
        pending_choices->push_back(std::move(pc));
      }
      if (LookupChoiceAssignment(assignments, choice_id) == 1) {
        continue;
      }
    }

    for (size_t pred_b : preds[join_b]) {
      auto& pred_blk = out->rpo_blocks[pred_b];
      const size_t pred_uncross_start =
          AppendInsnsBeforeTrailingJump(&pred_blk, shared_insns, shared_rtl_insns);
      (*uncross_copied_start_idx)[pred_b] =
          std::min((*uncross_copied_start_idx)[pred_b], pred_uncross_start);
      if (provenance != nullptr && pred_b < provenance->size() && join_b < provenance->size()) {
        (*provenance)[pred_b].insert((*provenance)[join_b].begin(), (*provenance)[join_b].end());
      }
      if (is_fp_consumer_prefix) {
        SinkPreExistingGprAluPastFpArithInUncrossedPred(&pred_blk, pred_uncross_start, facts, mm,
                                                        call_used);
      }
      modified_tail[pred_b] = true;
    }
    join_blk.instructions = std::move(epilogue_insns);
    join_blk.rtl_insns = std::move(epilogue_rtl_insns);
    modified_head[join_b] = true;
  }
}

// Mirrors `jump.c:437-463` and `jump.c:466-496`: walks backward from
// `(cur_b, cur_i)` via `prev_nonnote_insn` stopping strictly at a `CODE_LABEL`
// (`has_label` or predecessor tablejump label) to detect whether re-running
// `jump_optimize(..., noop_moves=1)` Phase 1 would delete `(cur_b, cur_i)` as a
// redundant register-to-register move or constant load (`find_equiv_reg`) that
// was originally protected by a `CODE_LABEL` later deleted by Phase 2
// (`jump.c:562-2060`, e.g., jump-to-next-insn or unreachable dead block).
bool HasEarlierEquivBeforeInsn(const RtlControlFlowGraph& cfg, size_t cur_b, size_t cur_i, int dreg,
                               int sreg, bool has_const_src, int64_t const_src,
                               RtlMachineMode dst_mode, const MachineModel& mm,
                               const HardRegSet& call_used, size_t* out_hit_b, size_t* out_hit_i) {
  HardRegSet watched_regs;
  MarkHardRegSpan(dreg, dst_mode, mm, &watched_regs);
  if (sreg >= 0) {
    MarkHardRegSpan(sreg, dst_mode, mm, &watched_regs);
  }

  size_t b = cur_b;
  size_t i = cur_i;
  while (true) {
    if (i == 0) {
      if (cfg.rpo_blocks[b].has_label || b == 0 ||
          !cfg.rpo_blocks[b - 1].addr_vec_targets.empty()) {
        return false;
      }
      --b;
      i = cfg.rpo_blocks[b].instructions.size();
      continue;
    }
    --i;
    const std::string& raw = cfg.rpo_blocks[b].instructions[i];
    if (ParseRtlLoopNoteKind(raw).has_value()) {
      continue;
    }
    const auto parsed = ParsePatternAndNotes(raw);
    if (!parsed.ok() || parsed->pattern.op == RtlOp::kNote) {
      continue;
    }

    const bool is_plain_set = parsed->pattern.IsSet() && !ContainsCallInExpr(parsed->pattern) &&
                              !IsAnyJumpOrReturnTopExpr(parsed->pattern);
    if (is_plain_set && parsed->pattern.SetDest().mode == dst_mode) {
      const int td = TrueRegnum(parsed->pattern.SetDest());
      if (sreg >= 0) {
        const int ts = TrueRegnum(parsed->pattern.SetSrc());
        if ((td == dreg && ts == sreg) || (td == sreg && ts == dreg)) {
          *out_hit_b = b;
          *out_hit_i = i;
          return true;
        }
      } else if (has_const_src && td == dreg && parsed->pattern.SetSrc().IsConstInt() &&
                 parsed->pattern.SetSrc().int_val == const_src) {
        *out_hit_b = b;
        *out_hit_i = i;
        return true;
      }
    }

    const InsnHardRegAccess acc = CollectInsnHardRegAccess(*parsed, mm, call_used);
    const bool touches_watched = ((acc.written_regs.lo & watched_regs.lo) != 0) ||
                                 ((acc.written_regs.hi & watched_regs.hi) != 0);
    if (!acc.valid || acc.is_call || touches_watched) {
      return false;
    }
  }
}

// Inserts a jump-to-next-insn `(set (pc) (label_ref L_guard))` + `CODE_LABEL`
// barrier immediately before `(target_b, split_pos)`. Because `LABEL_NUSES` is
// 1 during `jump.c:241-248` and `jump.c:427-496`, the label stops Phase 1's
// backward `find_equiv_reg` scan; Phase 2 (`jump.c:664-669`, `3261-3267`
// `delete_jump`) then deletes the jump, its `BARRIER`, and the label, merging
// the blocks back bit-for-bit identically.
void InsertJumpToNextLabelBarrierAt(RtlControlFlowGraph* cfg, size_t target_b, size_t split_pos,
                                    std::vector<size_t>* uncross_copied_start_idx,
                                    BlockProvenance* provenance) {
  auto make_guard_jump = []() {
    RtlInsn jmp;
    jmp.SetFromExpr(RtlExpr::MakeSet(RtlExpr::MakePc(), RtlExpr::MakeSymbolicLabelRef("L_guard")));
    return jmp;
  };

  if (split_pos > 0) {
    RtlBasicBlock& orig = cfg->rpo_blocks[target_b];
    if (orig.rtl_insns.size() != orig.instructions.size()) {
      orig.SyncRtlInsnsFromInstructions();
    }
    RtlBasicBlock tail;
    tail.has_label = true;
    tail.instructions.assign(orig.instructions.begin() + static_cast<ptrdiff_t>(split_pos),
                             orig.instructions.end());
    tail.rtl_insns.assign(orig.rtl_insns.begin() + static_cast<ptrdiff_t>(split_pos),
                          orig.rtl_insns.end());
    tail.successors = std::move(orig.successors);
    tail.addr_vec_targets = std::move(orig.addr_vec_targets);
    tail.has_trailing_barrier = orig.has_trailing_barrier;

    orig.instructions.resize(split_pos);
    orig.rtl_insns.resize(split_pos);
    orig.AddInsn(make_guard_jump());
    orig.has_trailing_barrier = true;
    orig.successors = {target_b + 1};
    orig.addr_vec_targets.clear();

    auto shift = [target_b](size_t& idx) {
      if (idx > target_b) {
        idx += 1;
      }
    };
    for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
      if (b == target_b) {
        continue;
      }
      for (size_t& s : cfg->rpo_blocks[b].successors) shift(s);
      for (size_t& t : cfg->rpo_blocks[b].addr_vec_targets) shift(t);
    }
    for (size_t& s : tail.successors) shift(s);
    for (size_t& t : tail.addr_vec_targets) shift(t);

    cfg->rpo_blocks.insert(cfg->rpo_blocks.begin() + static_cast<ptrdiff_t>(target_b + 1),
                           std::move(tail));
    if (uncross_copied_start_idx != nullptr && target_b < uncross_copied_start_idx->size()) {
      const size_t orig_start = (*uncross_copied_start_idx)[target_b];
      size_t tail_start = std::string::npos;
      if (orig_start != std::string::npos) {
        if (split_pos <= orig_start) {
          (*uncross_copied_start_idx)[target_b] = std::string::npos;
          tail_start = orig_start - split_pos;
        } else {
          tail_start = 0;
        }
      }
      uncross_copied_start_idx->insert(
          uncross_copied_start_idx->begin() + static_cast<ptrdiff_t>(target_b + 1), tail_start);
    }
    if (provenance != nullptr && target_b < provenance->size()) {
      const absl::btree_set<size_t> src = (*provenance)[target_b];
      provenance->insert(provenance->begin() + static_cast<ptrdiff_t>(target_b + 1), src);
    }
    return;
  }

  RtlBasicBlock guard_blk;
  guard_blk.has_label = false;
  guard_blk.AddInsn(make_guard_jump());
  guard_blk.has_trailing_barrier = true;
  guard_blk.successors = {target_b + 1};

  cfg->rpo_blocks[target_b].has_label = true;
  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    for (size_t& s : cfg->rpo_blocks[b].successors) {
      if (s > target_b || (s == target_b && b + 1 != target_b)) {
        s += 1;
      }
    }
    for (size_t& t : cfg->rpo_blocks[b].addr_vec_targets) {
      if (t >= target_b) {
        t += 1;
      }
    }
  }
  cfg->rpo_blocks.insert(cfg->rpo_blocks.begin() + static_cast<ptrdiff_t>(target_b),
                         std::move(guard_blk));
  if (uncross_copied_start_idx != nullptr && target_b <= uncross_copied_start_idx->size()) {
    uncross_copied_start_idx->insert(
        uncross_copied_start_idx->begin() + static_cast<ptrdiff_t>(target_b), std::string::npos);
  }
  if (provenance != nullptr && target_b < provenance->size()) {
    const absl::btree_set<size_t> src = (*provenance)[target_b];
    provenance->insert(provenance->begin() + static_cast<ptrdiff_t>(target_b), src);
  }
}

// Restores jump-to-next-insn `CODE_LABEL` barriers (`jump.c:664-669`) before
// surviving repeated equivalent reg-to-reg moves or constant loads that would
// otherwise be deleted by `find_equiv_reg` (`jump.c:437-463, 466-496`) on
// replay after Phase 2 deleted the separating label.
void RestoreDeletedLabelBarriersForEquivInsns(RtlControlFlowGraph* cfg, const MachineModel& mm,
                                              const HardRegSet& call_used,
                                              std::vector<size_t>* uncross_copied_start_idx,
                                              BlockProvenance* provenance) {
  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    int libcall_depth = 0;
    size_t libcall_start_idx = 0;
    for (size_t i = 0; i < cfg->rpo_blocks[b].instructions.size(); ++i) {
      const std::string& raw = cfg->rpo_blocks[b].instructions[i];
      if (ParseRtlLoopNoteKind(raw).has_value()) {
        continue;
      }
      const auto parsed = ParsePatternAndNotes(raw);
      if (!parsed.ok()) {
        continue;
      }
      bool starts_lc = false;
      bool ends_lc = false;
      for (const RtlRegNote& note : parsed->reg_notes) {
        if (note.kind == RtlMachineMode::kRegLibcall) starts_lc = true;
        if (note.kind == RtlMachineMode::kRegRetval) ends_lc = true;
      }
      if (starts_lc) {
        if (libcall_depth == 0) {
          libcall_start_idx = i;
        }
        ++libcall_depth;
      }

      const bool is_plain_set = parsed->pattern.IsSet() && !ContainsCallInExpr(parsed->pattern) &&
                                !IsAnyJumpOrReturnTopExpr(parsed->pattern);
      if (is_plain_set) {
        const RtlExpr& dst = parsed->pattern.SetDest();
        const RtlExpr& src = parsed->pattern.SetSrc();
        const int dreg = TrueRegnum(dst);
        const int sreg = TrueRegnum(src);
        const bool has_const_src = (sreg < 0 && src.IsConstInt());
        const int64_t const_src = has_const_src ? src.int_val : 0;
        const bool is_reg_move = (dreg >= 0 && sreg >= 0 && dreg != sreg);
        const bool is_const_set = (dreg >= 0 && has_const_src);
        size_t hit_b = 0;
        size_t hit_i = 0;
        if ((is_reg_move || is_const_set) &&
            HasEarlierEquivBeforeInsn(*cfg, b, i, dreg, is_reg_move ? sreg : -1, has_const_src,
                                      const_src, dst.mode, mm, call_used, &hit_b, &hit_i)) {
          size_t split_pos = i;
          if (libcall_depth > 0 && (hit_b < b || hit_i < libcall_start_idx)) {
            split_pos = libcall_start_idx;
          }
          InsertJumpToNextLabelBarrierAt(cfg, b, split_pos, uncross_copied_start_idx, provenance);
          break;
        }
      }

      if (ends_lc && libcall_depth > 0) {
        --libcall_depth;
      }
    }
  }
}

// Restores jump-to-next-insn `CODE_LABEL` barriers (`jump.c:664-669`) for
// unshielded non-adjacent / cross-block surviving `REG_DEAD` pairs recorded by
// `RestoreNoopMovesConsumedDeaths` (`jump.c:452-458`), applying splits in
// descending `(block, insn)` order so earlier indices remain valid.
bool ApplySurvivingRegDeadLabelBarriers(RtlControlFlowGraph* cfg,
                                        absl::Span<const SurvivingRegDeadSplit> splits,
                                        BlockProvenance* provenance) {
  if (splits.empty()) {
    return false;
  }
  absl::btree_set<std::pair<size_t, size_t>> split_points;
  for (const SurvivingRegDeadSplit& s : splits) {
    if (s.move_b >= cfg->rpo_blocks.size() ||
        s.move_i >= cfg->rpo_blocks[s.move_b].instructions.size()) {
      continue;
    }
    size_t split_pos = s.move_i;
    int lc_depth = 0;
    size_t lc_start = 0;
    for (size_t bi = 0; bi <= s.move_i; ++bi) {
      const auto bp = ParsePatternAndNotes(cfg->rpo_blocks[s.move_b].instructions[bi]);
      if (!bp.ok()) {
        continue;
      }
      bool starts = false;
      bool ends = false;
      for (const RtlRegNote& note : bp->reg_notes) {
        if (note.kind == RtlMachineMode::kRegLibcall) starts = true;
        if (note.kind == RtlMachineMode::kRegRetval) ends = true;
      }
      if (starts) {
        if (lc_depth == 0) {
          lc_start = bi;
        }
        ++lc_depth;
      }
      if (bi < s.move_i && ends && lc_depth > 0) {
        --lc_depth;
      }
    }
    if (lc_depth > 0 && (s.pred_b < s.move_b || s.pred_i < lc_start)) {
      split_pos = lc_start;
    }
    split_points.insert({s.move_b, split_pos});
  }
  bool any_inserted = false;
  for (auto it = split_points.rbegin(); it != split_points.rend(); ++it) {
    InsertJumpToNextLabelBarrierAt(cfg, it->first, it->second, nullptr, provenance);
    any_inserted = true;
  }
  return any_inserted;
}

void RebuildCanonicalIdsAndPredecessors(RtlControlFlowGraph* cfg) {
  const std::vector<std::vector<size_t>> preds = BuildPredecessors(*cfg);
  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    cfg->rpo_blocks[b].id = static_cast<uint32_t>(b);
    cfg->rpo_blocks[b].predecessors = preds[b];
    if (cfg->rpo_blocks[b].rtl_insns.size() != cfg->rpo_blocks[b].instructions.size()) {
      cfg->rpo_blocks[b].SyncRtlInsnsFromInstructions();
    }
  }
}

}  // namespace

RtlControlFlowGraph InvertDoCrossJump(const RtlControlFlowGraph& jump2_cfg_x) {
  return InvertDoCrossJump(jump2_cfg_x, CompilationProfile{.optimize_level = 2});
}

RtlControlFlowGraph InvertDoCrossJump(const RtlControlFlowGraph& jump2_cfg_x,
                                      const CompilationProfile& profile,
                                      BlockProvenance* out_provenance) {
  return InvertDoCrossJumpWithChoices(jump2_cfg_x, profile, /*assignments=*/{}, out_provenance,
                                      /*out_choices=*/nullptr);
}

RtlControlFlowGraph InvertDoCrossJumpWithChoices(const RtlControlFlowGraph& jump2_cfg_x,
                                                 const CompilationProfile& profile,
                                                 const StageAssignments& assignments,
                                                 BlockProvenance* out_provenance,
                                                 std::vector<ChoicePoint>* out_choices) {
  if (!IsValidCfg(jump2_cfg_x, CfgEmptyBlockPolicy::kAllowTrailingTerminalEmptyBlockOnly)) {
    return RtlControlFlowGraph{};
  }

  const ParsedCompilerFlags flags = ParseCompilationProfileFlags(profile);
  const bool is_optimized = flags.opt_level > 0;
  const MipsTargetConfig mips_cfg = ExtractMipsTargetConfig(flags);
  const MachineModel mm = MachineModel::FromProfile(profile);
  const HardRegSet call_used = CallUsedRegSet(mips_cfg);

  RtlControlFlowGraph out = jump2_cfg_x;
  out.pass = RtlPassKind::kSched2;
  std::vector<size_t> uncross_copied_start_idx(out.rpo_blocks.size(), std::string::npos);
  BlockProvenance prov = MakeIdentityBlockProvenance(out.rpo_blocks.size());
  std::vector<PendingJoinUncrossChoice> pending_join_choices;

  if (is_optimized) {
    if (UnCrossJumpIntraLoopStolenJoin(&out, &uncross_copied_start_idx, &prov)) {
      SynchronizeCanonicalLabels(&out,
                                 CanonicalLabelSyncOptions{.strip_call_fusage_on_rewrite = true});
      for (auto& blk : out.rpo_blocks) {
        blk.SyncRtlInsnsFromInstructions();
      }
      RecomputePostReloadLiveAtStart(&out, profile);
    }
    RegFacts pre_facts = RegFacts::FromPrecomputedLiveness(out);
    if (UnCrossJumpChainedPureFallthroughStoreTails(&out, pre_facts, mm, flags.RunsSched2(),
                                                    &uncross_copied_start_idx, &prov)) {
      pre_facts = RegFacts::FromPrecomputedLiveness(out);
    }
    UnCrossJumpJoinBlockPrefixes(&out, profile, mips_cfg, pre_facts, mm, call_used,
                                 flags.RunsSched2(), assignments, &uncross_copied_start_idx, &prov,
                                 out_choices != nullptr ? &pending_join_choices : nullptr);
    UnCrossJumpCondBranchJoinBlocks(&out, assignments, &uncross_copied_start_idx, &prov,
                                    out_choices != nullptr ? &pending_join_choices : nullptr);
    RestoreDeletedLabelBarriersForEquivInsns(&out, mm, call_used, &uncross_copied_start_idx, &prov);
  }

  SynchronizeCanonicalLabels(&out, CanonicalLabelSyncOptions{.strip_call_fusage_on_rewrite = true});
  for (auto& blk : out.rpo_blocks) {
    blk.SyncRtlInsnsFromInstructions();
  }
  RecomputePostReloadLiveAtStart(&out, profile);
  if (is_optimized) {
    const std::vector<SurvivingRegDeadSplit> reg_dead_splits =
        RestoreNoopMovesConsumedDeaths(&out, mm, call_used, uncross_copied_start_idx);
    if (ApplySurvivingRegDeadLabelBarriers(&out, reg_dead_splits, &prov)) {
      SynchronizeCanonicalLabels(&out,
                                 CanonicalLabelSyncOptions{.strip_call_fusage_on_rewrite = true});
      for (auto& blk : out.rpo_blocks) {
        blk.SyncRtlInsnsFromInstructions();
      }
      RecomputePostReloadLiveAtStart(&out, profile);
    }
    const RegFacts post_facts = RegFacts::FromPrecomputedLiveness(out);
    RestoreDeletedNoopCallArgMoves(&out, post_facts, mm, call_used, flags.RunsSched2());
    if (!mm.Target64Bit() && flags.RunsSched2()) {
      RestoreDeletedNoopMdOutputReloads(&out, post_facts, mm, call_used);
    }
    if (flags.RunsSched2()) {
      RestoreSched2BlockedJump2ReverseCopies(&out, post_facts, mm, FixedRegSet(mips_cfg),
                                             call_used);
    }
    for (auto& blk : out.rpo_blocks) {
      blk.SyncRtlInsnsFromInstructions();
    }
    UnexpandPostReloadTrailingReturnInsn(&out, profile, mm, &prov);
    RestoreJump2DeletedNoopMoves(&out, profile);
  }
  RebuildCanonicalIdsAndPredecessors(&out);
  if (out_choices != nullptr) {
    for (const PendingJoinUncrossChoice& pc : pending_join_choices) {
      ChoiceScope scope;
      for (size_t out_b = 0; out_b < prov.size(); ++out_b) {
        for (size_t in_b : prov[out_b]) {
          if (pc.input_blocks.contains(in_b)) {
            scope.block_indices.insert(out_b);
            break;
          }
        }
      }
      if (scope.block_indices.empty()) {
        scope.block_indices = pc.input_blocks;
      }
      out_choices->push_back(ChoicePoint{
          .stage = PipelineStage::kStage2Jump2CrossJump,
          .choice_id = pc.choice_id,
          .scope = std::move(scope),
          .num_alternatives = 2,
          .debug_label = absl::StrCat((pc.choice_id & (uint64_t{0xFFFFFFFFu} << 32)) ==
                                              kStage2CondBranchJoinCloneChoicePrefix
                                          ? "stage2_cond_join_clone_b"
                                          : "stage2_join_uncross_b",
                                      pc.join_b),
      });
    }
  }
  if (out_provenance != nullptr) {
    *out_provenance = std::move(prov);
  }
  return out;
}

}  // namespace rom_nom_nom::lifter
