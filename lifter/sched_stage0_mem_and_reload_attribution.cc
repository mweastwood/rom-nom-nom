#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"
#include "absl/strings/str_cat.h"
#include "core/compiler_flags.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "lifter/mips_reg_alloc_common.h"
#include "lifter/sched_model.h"
#include "lifter/sched_stage0_attribution.h"
#include "lifter/sched_stage0_post_reload_internal.h"
#include "lifter/stack_frame_slot_classifier.h"

namespace rom_nom_nom::lifter::sched_model {
namespace {

struct Stage0PreReorgBlockInsn {
  bool is_sequence = false;
  RtlExpr seq_head_wrap;
  RtlExpr seq_slot_wrap;
  RtlPatternAndNotes top_pn;
  RtlPatternAndNotes head_pn;
  RtlPatternAndNotes slot_pn;
  bool mutated = false;
};

struct Stage0PreReorgExecStep {
  size_t insn_idx = 0;
  RtlPatternAndNotes* pn = nullptr;
  bool* mutated = nullptr;
  absl::btree_set<int> read_regs;
  absl::btree_set<int> write_regs;
  bool reads_mem = false;
  bool writes_mem = false;
  bool has_side_effects = false;
  bool is_const_call = false;
};

ParsedCompilerFlags ParseProfileFlags(const CompilationProfile& profile) {
  std::vector<std::string> tokens;
  tokens.reserve(profile.c_flags.size() + 1);
  tokens.push_back(absl::StrCat("-O", profile.optimize_level));
  tokens.insert(tokens.end(), profile.c_flags.begin(), profile.c_flags.end());
  return ParsedCompilerFlags::Parse(tokens);
}

void InsertRegSpan(int regno, RtlMachineMode mode, bool gp64, bool fp64,
                   absl::btree_set<int>* out) {
  if (regno <= 0) {
    return;
  }
  const int nregs = std::max(1, StackSlotHardRegNregs(regno, mode, gp64, fp64));
  for (int k = 0; k < nregs; ++k) {
    out->insert(regno + k);
  }
}

void AnalyzeSourceExpr(const RtlExpr& expr, bool gp64, bool fp64, absl::btree_set<int>* reads,
                       bool* reads_mem, bool* has_side_effects) {
  if (expr.op == RtlOp::kMem) {
    *reads_mem = true;
    if (expr.flags.volatil) {
      *has_side_effects = true;
    }
  }
  if (expr.op == RtlOp::kCall || expr.op == RtlOp::kUnspecVolatile || expr.op == RtlOp::kAsmInput ||
      expr.op == RtlOp::kAsmOperands || expr.op == RtlOp::kReturn) {
    *has_side_effects = true;
  }
  if (expr.op == RtlOp::kReg && !expr.IsArgPointerReg()) {
    InsertRegSpan(expr.RegNo(), expr.mode, gp64, fp64, reads);
    return;
  }
  for (const RtlExpr& ch : expr.children) {
    AnalyzeSourceExpr(ch, gp64, fp64, reads, reads_mem, has_side_effects);
  }
}

void AnalyzeDestExpr(const RtlExpr& dst, bool gp64, bool fp64, absl::btree_set<int>* reads,
                     absl::btree_set<int>* writes, bool* writes_mem, bool* has_side_effects) {
  if (dst.op == RtlOp::kMem) {
    *writes_mem = true;
    if (dst.flags.volatil) {
      *has_side_effects = true;
    }
    for (const RtlExpr& ch : dst.children) {
      bool dummy_reads_mem = false;
      AnalyzeSourceExpr(ch, gp64, fp64, reads, &dummy_reads_mem, has_side_effects);
    }
    return;
  }
  const RtlExpr* inner = &dst;
  while (inner->op == RtlOp::kSubreg && !inner->children.empty()) {
    inner = &inner->children[0];
  }
  if (inner->op == RtlOp::kReg && !inner->IsArgPointerReg()) {
    InsertRegSpan(inner->RegNo(), dst.mode, gp64, fp64, writes);
    return;
  }
  for (const RtlExpr& ch : dst.children) {
    AnalyzeDestExpr(ch, gp64, fp64, reads, writes, writes_mem, has_side_effects);
  }
}

void AnalyzeStmt(const RtlExpr& stmt, bool gp64, bool fp64, Stage0PreReorgExecStep* step) {
  if (stmt.op == RtlOp::kSet && stmt.children.size() == 2) {
    if (stmt.children[0].op == RtlOp::kPc) {
      step->has_side_effects = true;
    } else {
      AnalyzeDestExpr(stmt.children[0], gp64, fp64, &step->read_regs, &step->write_regs,
                      &step->writes_mem, &step->has_side_effects);
    }
    AnalyzeSourceExpr(stmt.children[1], gp64, fp64, &step->read_regs, &step->reads_mem,
                      &step->has_side_effects);
    return;
  }
  if (stmt.op == RtlOp::kClobber && !stmt.children.empty()) {
    AnalyzeDestExpr(stmt.children[0], gp64, fp64, &step->read_regs, &step->write_regs,
                    &step->writes_mem, &step->has_side_effects);
    return;
  }
  if (stmt.op == RtlOp::kUse && !stmt.children.empty()) {
    AnalyzeSourceExpr(stmt.children[0], gp64, fp64, &step->read_regs, &step->reads_mem,
                      &step->has_side_effects);
    return;
  }
  if (stmt.op == RtlOp::kParallel) {
    for (const RtlExpr& elem : stmt.children) {
      AnalyzeStmt(elem, gp64, fp64, step);
    }
    return;
  }
  step->has_side_effects = true;
  AnalyzeSourceExpr(stmt, gp64, fp64, &step->read_regs, &step->reads_mem, &step->has_side_effects);
}

bool BuildPreReorgSteps(const RtlBasicBlock& blk, bool gp64, bool fp64,
                        std::vector<Stage0PreReorgBlockInsn>* parsed_insns,
                        std::vector<Stage0PreReorgExecStep>* steps) {
  parsed_insns->clear();
  steps->clear();
  parsed_insns->resize(blk.instructions.size());
  for (size_t i = 0; i < blk.instructions.size(); ++i) {
    auto parsed = ParsePatternAndNotes(blk.instructions[i]);
    if (!parsed.ok()) {
      return false;
    }
    Stage0PreReorgBlockInsn& item = (*parsed_insns)[i];
    if (parsed->pattern.op == RtlOp::kSequence && parsed->pattern.children.size() == 2) {
      auto head_pn = RtlPatternAndNotes::FromSequenceSubInsn(parsed->pattern.children[0]);
      auto slot_pn = RtlPatternAndNotes::FromSequenceSubInsn(parsed->pattern.children[1]);
      if (!head_pn.ok() || !slot_pn.ok()) {
        return false;
      }
      item.is_sequence = true;
      item.seq_head_wrap = parsed->pattern.children[0];
      item.seq_slot_wrap = parsed->pattern.children[1];
      item.head_pn = std::move(*head_pn);
      if (blk.rtl_insns.size() == blk.instructions.size() &&
          item.seq_head_wrap.op == RtlOp::kCallInsn && blk.rtl_insns[i].has_explicit_call_fusage &&
          !item.head_pn.has_explicit_call_fusage) {
        item.head_pn.has_explicit_call_fusage = true;
        item.head_pn.call_fusage = blk.rtl_insns[i].call_fusage;
      }
      item.slot_pn = std::move(*slot_pn);
      if (!item.seq_slot_wrap.flags.in_struct) {
        Stage0PreReorgExecStep slot_step{
            .insn_idx = i, .pn = &item.slot_pn, .mutated = &item.mutated};
        AnalyzeStmt(item.slot_pn.pattern, gp64, fp64, &slot_step);
        steps->push_back(std::move(slot_step));
      }
      Stage0PreReorgExecStep head_step{
          .insn_idx = i,
          .pn = &item.head_pn,
          .mutated = &item.mutated,
          .is_const_call = item.seq_head_wrap.flags.unchanging,
      };
      AnalyzeStmt(item.head_pn.pattern, gp64, fp64, &head_step);
      steps->push_back(std::move(head_step));
    } else {
      item.top_pn = std::move(*parsed);
      if (blk.rtl_insns.size() == blk.instructions.size() &&
          blk.rtl_insns[i].has_explicit_call_fusage && !item.top_pn.has_explicit_call_fusage) {
        item.top_pn.has_explicit_call_fusage = true;
        item.top_pn.call_fusage = blk.rtl_insns[i].call_fusage;
      }
      Stage0PreReorgExecStep top_step{
          .insn_idx = i,
          .pn = &item.top_pn,
          .mutated = &item.mutated,
          .is_const_call = item.top_pn.pattern.flags.unchanging,
      };
      AnalyzeStmt(item.top_pn.pattern, gp64, fp64, &top_step);
      steps->push_back(std::move(top_step));
    }
  }
  return true;
}

void FlushMutatedBlockInsns(const std::vector<Stage0PreReorgBlockInsn>& parsed_insns,
                            RtlBasicBlock* blk) {
  const bool had_synced_rtl = (blk->rtl_insns.size() == blk->instructions.size());
  bool any_mutated = false;
  for (size_t i = 0; i < parsed_insns.size(); ++i) {
    const Stage0PreReorgBlockInsn& item = parsed_insns[i];
    if (!item.mutated) {
      continue;
    }
    any_mutated = true;
    if (item.is_sequence) {
      RtlPatternAndNotes seq_head_pn = item.head_pn;
      if (item.seq_head_wrap.op == RtlOp::kCallInsn) {
        seq_head_pn.reg_notes.clear();
        seq_head_pn.has_explicit_call_fusage = false;
        seq_head_pn.call_fusage.clear();
      }
      blk->instructions[i] =
          RtlExpr::MakeSequence(
              {
                  RtlExpr::MakeInsnWrapper(item.seq_head_wrap.op, item.seq_head_wrap.flags,
                                           seq_head_pn),
                  RtlExpr::MakeInsnWrapper(item.seq_slot_wrap.op, item.seq_slot_wrap.flags,
                                           item.slot_pn),
              })
              .ToGccPrintRtlString();
    } else {
      blk->instructions[i] = FormatGccPrintRtlPatternAndNotes(
          item.top_pn.pattern, item.top_pn.reg_notes, item.top_pn.bracketed_notes,
          /*call_fusage=*/{});
    }
    if (had_synced_rtl) {
      blk->rtl_insns[i].canonical_pattern = blk->instructions[i];
    }
  }
  if (any_mutated && !had_synced_rtl) {
    blk->SyncRtlInsnsFromInstructions();
  }
}

bool ExprHasCall(const RtlExpr& pat) {
  if (pat.op == RtlOp::kCall) {
    return true;
  }
  for (const RtlExpr& ch : pat.children) {
    if (ExprHasCall(ch)) {
      return true;
    }
  }
  return false;
}

bool ExprIsJumpOrReturn(const RtlExpr& pat) {
  if (pat.op == RtlOp::kReturn) {
    return true;
  }
  if (pat.op == RtlOp::kSet && !pat.children.empty() && pat.children[0].op == RtlOp::kPc) {
    return true;
  }
  if (pat.op == RtlOp::kParallel) {
    for (const RtlExpr& elem : pat.children) {
      if (ExprIsJumpOrReturn(elem)) {
        return true;
      }
    }
  }
  return false;
}

bool ExprIsReturn(const RtlExpr& pat) {
  if (pat.op == RtlOp::kReturn) {
    return true;
  }
  if (pat.op == RtlOp::kParallel) {
    for (const RtlExpr& elem : pat.children) {
      if (elem.op == RtlOp::kReturn) {
        return true;
      }
    }
  }
  return false;
}

bool ExprHasMem(const RtlExpr& expr) {
  if (expr.IsMem()) {
    return true;
  }
  for (const RtlExpr& ch : expr.children) {
    if (ExprHasMem(ch)) {
      return true;
    }
  }
  return false;
}

RtlExpr* ExtractRegLoadMem(RtlExpr* pat) {
  if (!pat->IsSet() || pat->children.size() != 2) {
    return nullptr;
  }
  const RtlExpr& dst = pat->children[0];
  const bool dst_is_hard_reg =
      dst.IsHardReg() || (dst.IsSubreg() && !dst.children.empty() && dst.children[0].IsHardReg());
  if (!dst_is_hard_reg) {
    return nullptr;
  }
  RtlExpr* rhs = &pat->children[1];
  if ((rhs->op == RtlOp::kSignExtend || rhs->op == RtlOp::kZeroExtend) &&
      rhs->children.size() == 1) {
    rhs = &rhs->children[0];
  }
  return rhs->IsMem() ? rhs : nullptr;
}

bool HasOnlyFlowLivenessNotes(const RtlPatternAndNotes& pn) {
  for (const RtlRegNote& note : pn.reg_notes) {
    if (note.kind != RtlMachineMode::kRegDead && note.kind != RtlMachineMode::kRegUnused) {
      return false;
    }
  }
  return true;
}

bool MatchPrologueSpDecrement(const RtlExpr& pat, int* out_tsize) {
  if (pat.op != RtlOp::kSet || pat.children.size() != 2) {
    return false;
  }
  const RtlExpr& dst = pat.children[0];
  const RtlExpr& src = pat.children[1];
  if (dst.op != RtlOp::kReg || dst.RegNo() != 29 || src.children.size() != 2 ||
      src.children[0].op != RtlOp::kReg || src.children[0].RegNo() != 29) {
    return false;
  }
  if (src.op == RtlOp::kMinus && src.children[1].op == RtlOp::kConstInt &&
      src.children[1].int_val > 0) {
    *out_tsize = static_cast<int>(src.children[1].int_val);
    return true;
  }
  if (src.op == RtlOp::kPlus && src.children[1].op == RtlOp::kConstInt &&
      src.children[1].int_val < 0) {
    *out_tsize = static_cast<int>(-src.children[1].int_val);
    return true;
  }
  return false;
}

bool MatchPrologueSaveStore(const RtlExpr& pat, int tsize, int* out_saved_regno) {
  if (pat.op != RtlOp::kSet || pat.children.size() != 2) {
    return false;
  }
  const RtlExpr& dst = pat.children[0];
  const RtlExpr& src = pat.children[1];
  if (dst.op != RtlOp::kMem || dst.children.size() != 1 || dst.flags.volatil ||
      dst.flags.in_struct || src.op != RtlOp::kReg || src.flags.volatil || src.flags.in_struct) {
    return false;
  }
  const int regno = src.RegNo();
  const bool is_callee_saved_gpr = (regno >= 16 && regno <= 23) || regno == 30 || regno == 31;
  const bool is_callee_saved_fpr = (regno >= 52 && regno <= 63);
  if (!is_callee_saved_gpr && !is_callee_saved_fpr) {
    return false;
  }
  const std::optional<int64_t> off = ExtractStackBaseOffset(dst.children[0], /*base_regno=*/29);
  if (!off.has_value() || *off < 0 || *off >= tsize) {
    return false;
  }
  *out_saved_regno = regno;
  return true;
}

bool IsDiMultToHi(const RtlExpr& pat) {
  return pat.op == RtlOp::kParallel && !pat.children.empty() && pat.children[0].IsSet() &&
         pat.children[0].SetDest().IsHardReg() &&
         pat.children[0].SetDest().mode == RtlMachineMode::kDi &&
         pat.children[0].SetDest().RegNo() == 64 && pat.children[0].SetSrc().op == RtlOp::kMult;
}

bool ExtractStackDisp(const RtlExpr& mem, bool allow_fp, int* out_base, int64_t* out_off,
                      int64_t* out_sz) {
  if (!mem.IsMem() || mem.children.empty()) {
    return false;
  }
  const int sz = StackSlotModeByteSize(mem.mode);
  if (sz <= 0) {
    return false;
  }
  const RtlExpr& addr = mem.children[0];
  int base = -1;
  std::optional<int64_t> off = ExtractStackBaseOffset(addr, /*base_regno=*/29);
  if (off.has_value()) {
    base = 29;
  } else if (allow_fp) {
    off = ExtractStackBaseOffset(addr, /*base_regno=*/30);
    if (off.has_value()) {
      base = 30;
    }
  }
  if (!off.has_value()) {
    return false;
  }
  if (out_base != nullptr) *out_base = base;
  if (out_off != nullptr) *out_off = *off;
  if (out_sz != nullptr) *out_sz = sz;
  return true;
}

// Tracks constant-initialized and `$sp`-derived registers through a straight-line
// instruction step (`config/mips/mips.c:4639-4676` large-frame `save_restore_insns`
// derives `$13` via `lui`/`ori` + `addu $13, $sp, $13`).
void UpdateStackDerivedRegsForStep(const Stage0PreReorgExecStep& step, RtlMachineMode ptr_mode,
                                   bool frame_pointer_needed, absl::btree_set<int>* const_regs,
                                   absl::btree_set<int>* sp_derived_regs) {
  const RtlExpr& pat = step.pn->pattern;
  std::optional<int> next_const;
  std::optional<int> next_sp_derived;
  if (pat.IsSet() && pat.SetDest().IsHardReg() && !pat.SetDest().IsArgPointerReg()) {
    const int dst = pat.SetDest().RegNo();
    const RtlExpr& src = pat.SetSrc();
    if (dst >= 1 && dst < 29) {
      if (src.IsConstInt() || src.op == RtlOp::kHigh || src.op == RtlOp::kConst) {
        next_const = dst;
      } else if ((src.op == RtlOp::kIor || src.op == RtlOp::kPlus || src.op == RtlOp::kMinus) &&
                 src.children.size() == 2 && src.children[0].IsHardReg() &&
                 !src.children[0].IsArgPointerReg() &&
                 (src.children[0].RegNo() == 0 || const_regs->contains(src.children[0].RegNo())) &&
                 src.children[1].IsConstInt()) {
        next_const = dst;
      }
    }
    if (pat.SetDest().mode == ptr_mode && dst >= 1 && dst < 31 && dst != 29 &&
        (dst != 30 || !frame_pointer_needed)) {
      if (src.IsHardReg() && !src.IsArgPointerReg() && sp_derived_regs->contains(src.RegNo())) {
        next_sp_derived = dst;
      } else if (src.op == RtlOp::kPlus && src.children.size() == 2) {
        const RtlExpr& c0 = src.children[0];
        const RtlExpr& c1 = src.children[1];
        const bool c0_sp =
            c0.IsHardReg() && !c0.IsArgPointerReg() && sp_derived_regs->contains(c0.RegNo());
        const bool c1_sp =
            c1.IsHardReg() && !c1.IsArgPointerReg() && sp_derived_regs->contains(c1.RegNo());
        const bool c0_const = c0.IsConstInt() || (c0.IsHardReg() && !c0.IsArgPointerReg() &&
                                                  const_regs->contains(c0.RegNo()));
        const bool c1_const = c1.IsConstInt() || (c1.IsHardReg() && !c1.IsArgPointerReg() &&
                                                  const_regs->contains(c1.RegNo()));
        if ((c0_sp && c1_const) || (c1_sp && c0_const)) {
          next_sp_derived = dst;
        }
      }
    }
  }
  for (int w : step.write_regs) {
    const_regs->erase(w);
    if (w != 29 && (w != 30 || !frame_pointer_needed)) {
      sp_derived_regs->erase(w);
    }
  }
  if (next_const.has_value()) {
    const_regs->insert(*next_const);
  }
  if (next_sp_derived.has_value()) {
    sp_derived_regs->insert(*next_sp_derived);
  }
}

// Identifies `$sp`-derived registers initialized in block 0's prologue
// (`config/mips/mips.c:4639-4676`, e.g. large-frame `$13 = $sp + const`).
// On small frames (`tsize < 32768`), `$13` (`$t5`) is NOT derived from `$sp`
// and remains a normal caller-saved pointer register.
absl::btree_set<int> CollectBlock0PrologueSpDerivedRegs(
    const std::vector<Stage0PreReorgExecStep>& b0_steps, bool frame_pointer_needed,
    RtlMachineMode ptr_mode) {
  absl::btree_set<int> sp_derived_regs = {29};
  if (frame_pointer_needed) {
    sp_derived_regs.insert(30);
  }
  absl::btree_set<int> const_regs;
  for (const Stage0PreReorgExecStep& st : b0_steps) {
    if (ExprHasCall(st.pn->pattern) || ExprIsJumpOrReturn(st.pn->pattern)) {
      break;
    }
    UpdateStackDerivedRegsForStep(st, ptr_mode, frame_pointer_needed, &const_regs,
                                  &sp_derived_regs);
  }
  return sp_derived_regs;
}

int ExtractGeneralVaryingPtrBase(const RtlExpr& addr, const absl::btree_set<int>& sp_derived_regs) {
  if (addr.op == RtlOp::kLoSum || addr.op == RtlOp::kSymbolRef || addr.op == RtlOp::kLabelRef ||
      addr.op == RtlOp::kConst || addr.op == RtlOp::kConstInt) {
    return -1;
  }
  const RtlExpr* base = &addr;
  if (addr.op == RtlOp::kPlus && addr.children.size() == 2 &&
      addr.children[1].op == RtlOp::kConstInt) {
    base = &addr.children[0];
  }
  if (base->op != RtlOp::kReg || base->IsArgPointerReg()) {
    return -1;
  }
  const int breg = base->RegNo();
  if (breg < 1 || breg >= 32 || sp_derived_regs.contains(breg)) {
    return -1;
  }
  return breg;
}

std::optional<std::string_view> ExtractDirectSymbolicConstBase(const RtlExpr& e) {
  if (e.IsSymbolRef() && !e.SymbolName().empty()) {
    return e.SymbolName();
  }
  if (e.op == RtlOp::kConst && e.children.size() == 1 && e.children[0].op == RtlOp::kPlus &&
      e.children[0].children.size() == 2 && e.children[0].children[0].IsSymbolRef() &&
      !e.children[0].children[0].SymbolName().empty() &&
      e.children[0].children[1].op == RtlOp::kConstInt) {
    return e.children[0].children[0].SymbolName();
  }
  return std::nullopt;
}

struct VaryingSymbolicTableRef {
  std::string_view sym;
  int idx_reg = -1;
  int64_t const_off = 0;
};

// Mirrors `sched.c:645-668` (`memrefs_conflict_p`): for canonical
// `(plus (reg r) (symbol_ref S))` or `(plus (reg r) (const (plus (symbol_ref S) c)))`,
// `XEXP(y, 0)` is a `REG` (not `CONSTANT_P`), so `memrefs_conflict_p` against a
// `$sp`-based prologue store returns `1` unless `RTX_UNCHANGING_P == 1` (`sched.c:828`).
std::optional<VaryingSymbolicTableRef> ExtractVaryingSymbolicTableRef(
    const RtlExpr& addr, const absl::btree_set<int>& sp_derived_regs) {
  if (addr.op != RtlOp::kPlus || addr.children.size() != 2 || addr.children[0].op != RtlOp::kReg ||
      addr.children[0].IsArgPointerReg()) {
    return std::nullopt;
  }
  const int idx_reg = addr.children[0].RegNo();
  if (idx_reg < 1 || idx_reg >= 32 || sp_derived_regs.contains(idx_reg)) {
    return std::nullopt;
  }
  const RtlExpr& sym_part = addr.children[1];
  if (sym_part.IsSymbolRef() && !sym_part.SymbolName().empty()) {
    return VaryingSymbolicTableRef{
        .sym = sym_part.SymbolName(), .idx_reg = idx_reg, .const_off = 0};
  }
  if (sym_part.op == RtlOp::kConst && sym_part.children.size() == 1 &&
      sym_part.children[0].op == RtlOp::kPlus && sym_part.children[0].children.size() == 2 &&
      sym_part.children[0].children[0].IsSymbolRef() &&
      !sym_part.children[0].children[0].SymbolName().empty() &&
      sym_part.children[0].children[1].op == RtlOp::kConstInt) {
    return VaryingSymbolicTableRef{
        .sym = sym_part.children[0].children[0].SymbolName(),
        .idx_reg = idx_reg,
        .const_off = sym_part.children[0].children[1].int_val,
    };
  }
  return std::nullopt;
}

std::optional<std::string_view> ExtractVaryingSymbolicTableBase(
    const RtlExpr& addr, const absl::btree_set<int>& sp_derived_regs) {
  if (const std::optional<VaryingSymbolicTableRef> ref =
          ExtractVaryingSymbolicTableRef(addr, sp_derived_regs);
      ref.has_value()) {
    return ref->sym;
  }
  return std::nullopt;
}

std::vector<Insn> BuildSchedModelInsns(const std::vector<Stage0PreReorgExecStep>& steps, size_t lo,
                                       size_t hi) {
  std::vector<Insn> out;
  if (hi <= lo || hi > steps.size()) {
    return out;
  }
  out.reserve(hi - lo);
  for (size_t i = lo; i < hi; ++i) {
    const RtlExpr& pat = steps[i].pn->pattern;
    Insn::Kind kind = Insn::Kind::kInsn;
    if (ExprHasCall(pat)) {
      kind = Insn::Kind::kCall;
    } else if (ExprIsJumpOrReturn(pat)) {
      kind = Insn::Kind::kJump;
    }
    out.push_back(Insn{
        .pn = *steps[i].pn,
        .luid = static_cast<int>(i - lo),
        .kind = kind,
        .is_const_call = steps[i].is_const_call,
    });
  }
  return out;
}

void CollectReadAndWriteMems(const RtlExpr& pat, std::vector<const RtlExpr*>* read_mems,
                             std::vector<const RtlExpr*>* write_mems) {
  auto walk_reads = [&](const auto& self, const RtlExpr& e) -> void {
    if (e.op == RtlOp::kMem) {
      read_mems->push_back(&e);
      for (const RtlExpr& ch : e.children) self(self, ch);
      return;
    }
    for (const RtlExpr& ch : e.children) self(self, ch);
  };
  auto walk_stmt = [&](const auto& self, const RtlExpr& s) -> void {
    if (s.op == RtlOp::kSet && s.children.size() == 2) {
      if (s.children[0].op == RtlOp::kMem) {
        write_mems->push_back(&s.children[0]);
        for (const RtlExpr& ch : s.children[0].children) walk_reads(walk_reads, ch);
      } else {
        walk_reads(walk_reads, s.children[0]);
      }
      walk_reads(walk_reads, s.children[1]);
      return;
    }
    if (s.op == RtlOp::kParallel) {
      for (const RtlExpr& el : s.children) self(self, el);
      return;
    }
    if (s.op == RtlOp::kClobber && !s.children.empty() && s.children[0].op == RtlOp::kMem) {
      write_mems->push_back(&s.children[0]);
      return;
    }
    walk_reads(walk_reads, s);
  };
  walk_stmt(walk_stmt, pat);
}

// Queries `sched_model::Analyze`'s `DepGraph` for the earliest store step where
// `sched.c:1740` (`pending_lists_length > 32`, `flush_pending_lists`) emitted a
// pure flush-cap `kAnti` link from an earlier register-independent non-aliasing
// memory read (`!sched_model::AntiDependence`).
std::optional<size_t> FindFirstPendingFlushStoreStep(
    const std::vector<Stage0PreReorgExecStep>& steps, size_t limit, const DepGraph& graph,
    const RegFacts& facts) {
  const size_t n = std::min({limit, steps.size(), graph.log_links.size()});
  for (size_t i = 0; i < n; ++i) {
    if (!steps[i].writes_mem) {
      continue;
    }
    std::vector<const RtlExpr*> i_read_mems;
    std::vector<const RtlExpr*> i_write_mems;
    CollectReadAndWriteMems(steps[i].pn->pattern, &i_read_mems, &i_write_mems);
    if (i_write_mems.empty()) {
      continue;
    }
    for (const Link& lk : graph.log_links[i]) {
      if (lk.kind != DepKind::kAnti || lk.target < 0 || static_cast<size_t>(lk.target) >= i) {
        continue;
      }
      const size_t r = static_cast<size_t>(lk.target);
      if (!steps[r].reads_mem || steps[r].writes_mem || steps[r].has_side_effects) {
        continue;
      }
      bool reg_anti = false;
      for (int w : steps[i].write_regs) {
        if (steps[r].read_regs.contains(w)) {
          reg_anti = true;
          break;
        }
      }
      if (reg_anti) {
        continue;
      }
      std::vector<const RtlExpr*> r_read_mems;
      std::vector<const RtlExpr*> r_write_mems;
      CollectReadAndWriteMems(steps[r].pn->pattern, &r_read_mems, &r_write_mems);
      if (r_read_mems.empty()) {
        continue;
      }
      bool any_semantic_anti = false;
      for (const RtlExpr* rm : r_read_mems) {
        for (const RtlExpr* wm : i_write_mems) {
          if (AntiDependence(*rm, *wm, facts, Phase::kSched2)) {
            any_semantic_anti = true;
            break;
          }
        }
        if (any_semantic_anti) break;
      }
      if (!any_semantic_anti) {
        return i;
      }
    }
  }
  return std::nullopt;
}

PostReloadFrameSlotClassification ClassifyStage0FrameSlotsForAttribution(
    const RtlControlFlowGraph& cfg, bool gp64, bool fp64,
    bool allow_write_only_inherited_output_reloads = true) {
  std::vector<std::vector<RtlPatternAndNotes>> parsed_blocks(cfg.rpo_blocks.size());
  for (size_t b = 0; b < cfg.rpo_blocks.size(); ++b) {
    std::vector<Stage0PreReorgBlockInsn> pi;
    std::vector<Stage0PreReorgExecStep> st;
    if (!BuildPreReorgSteps(cfg.rpo_blocks[b], gp64, fp64, &pi, &st)) {
      continue;
    }
    parsed_blocks[b].reserve(st.size());
    for (const Stage0PreReorgExecStep& step : st) {
      parsed_blocks[b].push_back(*step.pn);
    }
  }
  return ClassifyPostReloadFrameSlots(
      cfg, parsed_blocks, gp64, fp64,
      PostReloadFrameSlotOptions{
          .allow_write_only_inherited_output_reloads = allow_write_only_inherited_output_reloads,
      });
}

// Mirrors `sched.c:1740-1756, 2428`: when `sched2` hoisted `mem/u` loads ahead
// of prologue saves and `sched_model::Analyze` shows `pending_lists_length > 32`
// flushed pending stores, transfer `(REG_DEAD breg)` from flush-trapped readers
// back onto the last hoisted load in ascending `.09.greg` LUID order.
void TransferPendingFlushHoistedPtrDeadNotes(std::vector<Stage0PreReorgExecStep>* steps_ptr,
                                             const std::vector<bool>& is_prologue,
                                             size_t last_prologue_store_step,
                                             bool frame_pointer_needed,
                                             const absl::btree_set<int>& sp_derived_regs,
                                             const MachineModel& mm) {
  std::vector<Stage0PreReorgExecStep>& steps = *steps_ptr;
  std::optional<size_t> first_call_step;
  for (size_t s = 0; s < steps.size(); ++s) {
    if (ExprHasCall(steps[s].pn->pattern)) {
      first_call_step = s;
      break;
    }
    if (ExprIsJumpOrReturn(steps[s].pn->pattern)) {
      break;
    }
  }
  if (!first_call_step.has_value() || *first_call_step == 0) {
    return;
  }

  auto is_sp_reg_store = [](const Stage0PreReorgExecStep& st) -> bool {
    if (st.has_side_effects || st.reads_mem || !st.writes_mem) {
      return false;
    }
    const RtlExpr& p = st.pn->pattern;
    if (p.op != RtlOp::kSet || p.children.size() != 2 || p.children[0].op != RtlOp::kMem ||
        p.children[0].flags.volatil || p.children[0].children.size() != 1 ||
        p.children[1].op != RtlOp::kReg) {
      return false;
    }
    return ExtractStackBaseOffset(p.children[0].children[0], /*base_regno=*/29).has_value();
  };

  RegFacts facts;
  facts.frame_pointer_needed = frame_pointer_needed;
  const std::vector<Insn> prefix_insns = BuildSchedModelInsns(steps, 0, *first_call_step);
  const DepGraph prefix_graph = Analyze(prefix_insns, facts, mm, Phase::kSched2);
  const std::optional<size_t> first_flush_store_step =
      FindFirstPendingFlushStoreStep(steps, *first_call_step, prefix_graph, facts);

  std::optional<size_t> max_body_sp_store_step;
  for (size_t i = 0; i < *first_call_step; ++i) {
    if (!is_prologue[i] && is_sp_reg_store(steps[i])) {
      max_body_sp_store_step = i;
    }
  }
  if (!first_flush_store_step.has_value() || !max_body_sp_store_step.has_value() ||
      last_prologue_store_step >= *max_body_sp_store_step) {
    return;
  }

  struct HoistedPtrLoadCand {
    size_t l_s = 0;
    int breg = -1;
    size_t consumer_s = 0;
    bool dst_callee_saved = false;
  };
  std::vector<HoistedPtrLoadCand> cands;
  for (size_t l_s = 0; l_s < last_prologue_store_step; ++l_s) {
    if (is_prologue[l_s] || steps[l_s].has_side_effects || steps[l_s].writes_mem ||
        !steps[l_s].reads_mem) {
      continue;
    }
    const RtlExpr& lpat = steps[l_s].pn->pattern;
    if (lpat.op != RtlOp::kSet || lpat.children.size() != 2 || lpat.children[0].op != RtlOp::kReg) {
      continue;
    }
    const int load_dst = lpat.children[0].RegNo();
    if (load_dst < 1 || load_dst >= 64 || load_dst == 29 ||
        (frame_pointer_needed && load_dst == 30)) {
      continue;
    }
    const bool dst_callee_saved =
        !mm.CallUsed(load_dst) && (!frame_pointer_needed || load_dst != 30);
    const RtlExpr* load_rhs = &lpat.children[1];
    if ((load_rhs->op == RtlOp::kSignExtend || load_rhs->op == RtlOp::kZeroExtend) &&
        load_rhs->children.size() == 1) {
      load_rhs = &load_rhs->children[0];
    }
    if (load_rhs->op != RtlOp::kMem || !load_rhs->flags.unchanging || load_rhs->flags.volatil ||
        load_rhs->children.size() != 1) {
      continue;
    }
    const int breg = ExtractGeneralVaryingPtrBase(load_rhs->children[0], sp_derived_regs);
    if (breg == -1 || breg == load_dst) {
      continue;
    }
    std::optional<size_t> consumer_s;
    bool blocked = false;
    const size_t scan_limit = dst_callee_saved ? steps.size() : *first_call_step;
    for (size_t k = l_s + 1; k < scan_limit; ++k) {
      if (steps[k].read_regs.contains(load_dst)) {
        consumer_s = k;
        break;
      }
      if (ExprIsJumpOrReturn(steps[k].pn->pattern)) {
        break;
      }
      if (k < *first_call_step) {
        if (steps[k].has_side_effects || steps[k].write_regs.contains(load_dst) ||
            steps[k].write_regs.contains(breg) ||
            (steps[k].writes_mem && !is_sp_reg_store(steps[k]))) {
          blocked = true;
          break;
        }
      } else {
        if (ExprHasCall(steps[k].pn->pattern)) {
          continue;
        }
        if (steps[k].has_side_effects || steps[k].write_regs.contains(load_dst)) {
          blocked = true;
          break;
        }
      }
    }
    if (!blocked && consumer_s.has_value()) {
      cands.push_back(HoistedPtrLoadCand{
          .l_s = l_s,
          .breg = breg,
          .consumer_s = *consumer_s,
          .dst_callee_saved = dst_callee_saved,
      });
    }
  }

  auto is_call_used_unchanging_load_from = [&](size_t s_idx, int base_r) -> bool {
    const RtlExpr& p = steps[s_idx].pn->pattern;
    if (steps[s_idx].has_side_effects || steps[s_idx].writes_mem || !steps[s_idx].reads_mem ||
        p.op != RtlOp::kSet || p.children.size() != 2 || p.children[0].op != RtlOp::kReg) {
      return false;
    }
    const int dst_r = p.children[0].RegNo();
    if (!mm.CallUsed(dst_r)) {
      return false;
    }
    const RtlExpr* rhs = &p.children[1];
    if ((rhs->op == RtlOp::kSignExtend || rhs->op == RtlOp::kZeroExtend) &&
        rhs->children.size() == 1) {
      rhs = &rhs->children[0];
    }
    if (rhs->op != RtlOp::kMem || !rhs->flags.unchanging || rhs->flags.volatil ||
        rhs->children.size() != 1) {
      return false;
    }
    const int br = ExtractGeneralVaryingPtrBase(rhs->children[0], sp_derived_regs);
    return br >= 0 && br == base_r && br != dst_r;
  };

  for (size_t m = last_prologue_store_step + 1; m < *first_call_step; ++m) {
    auto& m_notes = steps[m].pn->reg_notes;
    for (size_t ni = 0; ni < m_notes.size();) {
      if (m_notes[ni].kind != RtlMachineMode::kRegDead || m_notes[ni].datum.op != RtlOp::kReg ||
          m_notes[ni].datum.IsArgPointerReg()) {
        ++ni;
        continue;
      }
      const int breg = m_notes[ni].datum.RegNo();
      if (!steps[m].read_regs.contains(breg)) {
        ++ni;
        continue;
      }
      std::optional<size_t> best_l_s;
      for (const HoistedPtrLoadCand& c : cands) {
        if (c.breg != breg || c.l_s >= m) {
          continue;
        }
        const bool m_trapped_after_flush_store =
            (m > *first_flush_store_step && c.dst_callee_saved &&
             is_call_used_unchanging_load_from(m, breg));
        if (c.consumer_s <= m && !m_trapped_after_flush_store) {
          continue;
        }
        if (c.consumer_s <= *max_body_sp_store_step && m > *max_body_sp_store_step &&
            !m_trapped_after_flush_store) {
          continue;
        }
        bool breg_used_other_after_consumer = false;
        for (size_t k = c.consumer_s; k < *first_call_step; ++k) {
          if (m_trapped_after_flush_store && k > *first_flush_store_step &&
              !steps[k].write_regs.contains(breg) && is_call_used_unchanging_load_from(k, breg)) {
            continue;
          }
          if (steps[k].read_regs.contains(breg) || steps[k].write_regs.contains(breg)) {
            breg_used_other_after_consumer = true;
            break;
          }
        }
        if (breg_used_other_after_consumer) {
          continue;
        }
        if (!best_l_s.has_value() || c.l_s > *best_l_s) {
          best_l_s = c.l_s;
        }
      }
      if (!best_l_s.has_value()) {
        ++ni;
        continue;
      }
      RtlRegNote moved_note = m_notes[ni];
      m_notes.erase(m_notes.begin() + static_cast<ptrdiff_t>(ni));
      *steps[m].mutated = true;
      bool l_has_dead = false;
      for (const RtlRegNote& ln : steps[*best_l_s].pn->reg_notes) {
        if (ln.kind == RtlMachineMode::kRegDead && ln.datum.op == RtlOp::kReg &&
            !ln.datum.IsArgPointerReg() && ln.datum.RegNo() == breg) {
          l_has_dead = true;
          break;
        }
      }
      if (!l_has_dead) {
        steps[*best_l_s].pn->reg_notes.push_back(std::move(moved_note));
        *steps[*best_l_s].mutated = true;
      }
    }
  }
}

// Mirrors `expr.c:4586, 4679` and `c-typeck.c:1288-1291`: a `const` pointer
// register proven `RTX_UNCHANGING_P` in block 0 (by hoisting above `$sp`
// prologue saves) retains its `TREE_READONLY` type across successor blocks
// Runs the CFG-wide forward pointer-taint fixpoint from block 0's exit for
// `seed_mask` (`1 << r` for each candidate general pointer register `r`).
// Returns the subset of `seed_mask` whose value (or any copy/offset-derived
// pointer) is stored through in any reachable successor block before being
// redefined. When `apply_flags` is true, marks all non-volatile loads from
// untainted derived registers in blocks `1..n_blocks-1` as `RTX_UNCHANGING_P`.
uint64_t RunUnchangingPtrRegsAcrossCfgFixpoint(RtlControlFlowGraph* cfg, uint64_t seed_mask,
                                               bool frame_pointer_needed, bool gp64, bool fp64,
                                               const MachineModel& mm, bool apply_flags) {
  if (cfg == nullptr || cfg->rpo_blocks.size() <= 1 || seed_mask == 0) {
    return 0;
  }
  const size_t n_blocks = cfg->rpo_blocks.size();
  const RtlMachineMode ptr_mode = gp64 ? RtlMachineMode::kDi : RtlMachineMode::kSi;

  std::vector<std::vector<Stage0PreReorgBlockInsn>> parsed_by_blk(n_blocks);
  std::vector<std::vector<Stage0PreReorgExecStep>> steps_by_blk(n_blocks);
  std::vector<bool> blk_valid(n_blocks, false);
  for (size_t b = 1; b < n_blocks; ++b) {
    if (!cfg->rpo_blocks[b].instructions.empty()) {
      blk_valid[b] =
          BuildPreReorgSteps(cfg->rpo_blocks[b], gp64, fp64, &parsed_by_blk[b], &steps_by_blk[b]);
    }
  }

  std::vector<std::vector<size_t>> preds(n_blocks);
  for (size_t u = 0; u < n_blocks; ++u) {
    for (size_t v : cfg->rpo_blocks[u].successors) {
      if (v < n_blocks) preds[v].push_back(u);
    }
    for (size_t v : cfg->rpo_blocks[u].addr_vec_targets) {
      if (v < n_blocks) preds[v].push_back(u);
    }
  }

  using RegOrigTable = std::array<uint64_t, 32>;
  auto step_block = [&](size_t b, RegOrigTable cur, bool do_apply,
                        uint64_t* tainted_seeds) -> RegOrigTable {
    if (!blk_valid[b]) {
      cur.fill(0);
      return cur;
    }
    absl::btree_set<int> sp_derived = {29};
    if (frame_pointer_needed) sp_derived.insert(30);
    absl::btree_set<int> const_regs;

    auto visit_reads = [&](auto& self, RtlExpr* expr) -> bool {
      bool changed = false;
      if (expr->op == RtlOp::kMem && !expr->children.empty()) {
        if (do_apply && !expr->flags.volatil && !expr->flags.unchanging) {
          const int breg = ExtractGeneralVaryingPtrBase(expr->children[0], sp_derived);
          if (breg >= 1 && breg < 32 && cur[static_cast<size_t>(breg)] != 0) {
            expr->flags.unchanging = true;
            changed = true;
          }
        }
        if (self(self, &expr->children[0])) changed = true;
        return changed;
      }
      for (RtlExpr& ch : expr->children) {
        if (self(self, &ch)) changed = true;
      }
      return changed;
    };
    auto visit_stmt = [&](auto& self, RtlExpr* stmt) -> bool {
      if (stmt->op == RtlOp::kSet && stmt->children.size() == 2) {
        bool changed = false;
        if (stmt->children[0].op == RtlOp::kMem && !stmt->children[0].children.empty()) {
          const int w_breg =
              ExtractGeneralVaryingPtrBase(stmt->children[0].children[0], sp_derived);
          if (w_breg >= 1 && w_breg < 32 && cur[static_cast<size_t>(w_breg)] != 0) {
            if (tainted_seeds != nullptr) *tainted_seeds |= cur[static_cast<size_t>(w_breg)];
            cur[static_cast<size_t>(w_breg)] = 0;
          }
          if (visit_reads(visit_reads, &stmt->children[0].children[0])) changed = true;
        }
        if (visit_reads(visit_reads, &stmt->children[1])) changed = true;
        return changed;
      }
      if (stmt->op == RtlOp::kParallel) {
        bool changed = false;
        for (RtlExpr& elem : stmt->children) {
          if (self(self, &elem)) changed = true;
        }
        return changed;
      }
      if (stmt->op == RtlOp::kClobber) return false;
      return visit_reads(visit_reads, stmt);
    };

    for (Stage0PreReorgExecStep& st : steps_by_blk[b]) {
      if (visit_stmt(visit_stmt, &st.pn->pattern)) {
        *st.mutated = true;
      }
      const RtlExpr& pat = st.pn->pattern;
      int preserved_dst = -1;
      uint64_t derived_orig = 0;
      if (pat.op == RtlOp::kSet && pat.children.size() == 2 && pat.children[0].op == RtlOp::kReg &&
          !pat.children[0].IsArgPointerReg()) {
        const int dst = pat.children[0].RegNo();
        const RtlExpr& rhs = pat.children[1];
        if (dst >= 1 && dst < 32 && !sp_derived.contains(dst)) {
          if (rhs.op == RtlOp::kReg && !rhs.IsArgPointerReg() && rhs.RegNo() >= 1 &&
              rhs.RegNo() < 32) {
            derived_orig = cur[static_cast<size_t>(rhs.RegNo())];
          } else if (rhs.op == RtlOp::kPlus && rhs.children.size() == 2 &&
                     rhs.children[0].op == RtlOp::kReg && !rhs.children[0].IsArgPointerReg() &&
                     rhs.children[0].RegNo() >= 1 && rhs.children[0].RegNo() < 32 &&
                     rhs.children[1].op == RtlOp::kConstInt) {
            derived_orig = cur[static_cast<size_t>(rhs.children[0].RegNo())];
          } else if (rhs.op == RtlOp::kPlus && rhs.children.size() == 2 &&
                     rhs.children[0].op == RtlOp::kReg && !rhs.children[0].IsArgPointerReg() &&
                     rhs.children[1].op == RtlOp::kReg && !rhs.children[1].IsArgPointerReg()) {
            const int r0 = rhs.children[0].RegNo();
            const int r1 = rhs.children[1].RegNo();
            const uint64_t o0 = (r0 >= 1 && r0 < 32) ? cur[static_cast<size_t>(r0)] : 0;
            const uint64_t o1 = (r1 >= 1 && r1 < 32) ? cur[static_cast<size_t>(r1)] : 0;
            if (o0 != 0 && o1 == 0) {
              derived_orig = o0;
            } else if (o1 != 0 && o0 == 0) {
              derived_orig = o1;
            }
          }
          if (derived_orig != 0) {
            preserved_dst = dst;
          }
        }
      }
      for (int w : st.write_regs) {
        if (w >= 1 && w < 32 && w != preserved_dst) {
          cur[static_cast<size_t>(w)] = 0;
        }
      }
      if (preserved_dst >= 1 && preserved_dst < 32) {
        cur[static_cast<size_t>(preserved_dst)] = derived_orig;
      }
      if (ExprHasCall(pat)) {
        for (int r = 1; r < 32; ++r) {
          if (mm.CallUsed(r)) cur[static_cast<size_t>(r)] = 0;
        }
      }
      UpdateStackDerivedRegsForStep(st, ptr_mode, frame_pointer_needed, &const_regs, &sp_derived);
    }
    return cur;
  };

  std::vector<RegOrigTable> in_orig(n_blocks);
  std::vector<RegOrigTable> out_orig(n_blocks);
  std::vector<bool> reached(n_blocks, false);
  auto solve_fixpoint = [&](uint64_t active_seeds) -> uint64_t {
    for (size_t b = 0; b < n_blocks; ++b) {
      in_orig[b].fill(0);
      out_orig[b].fill(0);
      reached[b] = false;
    }
    reached[0] = true;
    for (int r = 1; r < 32; ++r) {
      if ((active_seeds & (uint64_t{1} << r)) != 0) {
        out_orig[0][static_cast<size_t>(r)] = uint64_t{1} << r;
      }
    }
    uint64_t tainted = 0;
    bool changed = true;
    while (changed) {
      changed = false;
      for (size_t b = 1; b < n_blocks; ++b) {
        RegOrigTable meet{};
        bool has_pred = false;
        for (size_t p : preds[b]) {
          if (!reached[p]) continue;
          if (!has_pred) {
            meet = out_orig[p];
            has_pred = true;
          } else {
            for (size_t r = 1; r < 32; ++r) {
              if (meet[r] == 0 || out_orig[p][r] == 0) {
                meet[r] = 0;
              } else {
                meet[r] |= out_orig[p][r];
              }
            }
          }
        }
        if (!has_pred) continue;
        if (!reached[b] || meet != in_orig[b]) {
          const bool was_reached = reached[b];
          reached[b] = true;
          in_orig[b] = meet;
          const RegOrigTable next_out = step_block(b, meet, /*do_apply=*/false, &tainted);
          if (!was_reached || next_out != out_orig[b]) {
            out_orig[b] = next_out;
            changed = true;
          }
        }
      }
    }
    return tainted;
  };

  const uint64_t tainted = solve_fixpoint(seed_mask);
  if (!apply_flags) {
    return tainted;
  }
  if (tainted != 0) {
    seed_mask &= ~tainted;
    if (seed_mask == 0) {
      return tainted;
    }
    solve_fixpoint(seed_mask);
  }
  for (size_t b = 1; b < n_blocks; ++b) {
    if (!reached[b] || !blk_valid[b]) continue;
    (void)step_block(b, in_orig[b], /*do_apply=*/true, /*tainted_seeds=*/nullptr);
    FlushMutatedBlockInsns(parsed_by_blk[b], &cfg->rpo_blocks[b]);
  }
  return tainted;
}

void PropagateUnchangingPtrRegsAcrossCfg(RtlControlFlowGraph* cfg,
                                         const absl::btree_set<int>& b0_unchanging_ptr_regs,
                                         bool frame_pointer_needed, bool gp64, bool fp64,
                                         const MachineModel& mm) {
  if (cfg == nullptr || cfg->rpo_blocks.size() <= 1 || b0_unchanging_ptr_regs.empty()) {
    return;
  }
  uint64_t seed_mask = 0;
  for (int r : b0_unchanging_ptr_regs) {
    if (r >= 1 && r < 29) {
      seed_mask |= (uint64_t{1} << r);
    } else if (r == 30 && !frame_pointer_needed) {
      seed_mask |= (uint64_t{1} << r);
    }
  }
  (void)RunUnchangingPtrRegsAcrossCfgFixpoint(cfg, seed_mask, frame_pointer_needed, gp64, fp64, mm,
                                              /*apply_flags=*/true);
}

// Mirrors `sched.c:817-840` (`true_dependence`), `rtlanal.c:96-103`
// (`rtx_varies_p`: `stack_pointer_rtx` varies), and `config/mips/mips.c:4679-4695`
// (`save_restore_insns`): a general varying pointer load can only be scheduled
// ahead of a `$sp`-based callee-saved prologue store when `RTX_UNCHANGING_P == 1`.
void AttributePrologueHoistedUnchangingPtrMems(RtlControlFlowGraph* cfg,
                                               const ParsedCompilerFlags& flags,
                                               const MachineModel& mm) {
  if (cfg == nullptr || cfg->rpo_blocks.empty() || cfg->rpo_blocks[0].instructions.empty()) {
    return;
  }
  const bool gp64 = mm.Target64Bit();
  const bool fp64 = mm.TargetFloat64();
  const RtlMachineMode ptr_mode = gp64 ? RtlMachineMode::kDi : RtlMachineMode::kSi;

  RtlBasicBlock& entry = cfg->rpo_blocks[0];
  std::vector<Stage0PreReorgBlockInsn> parsed_insns;
  std::vector<Stage0PreReorgExecStep> steps;
  if (!BuildPreReorgSteps(entry, gp64, fp64, &parsed_insns, &steps)) {
    return;
  }

  std::optional<size_t> sp_dec_step;
  int tsize = 0;
  for (size_t s = 0; s < steps.size(); ++s) {
    int sp_dec = 0;
    if (HasOnlyFlowLivenessNotes(*steps[s].pn) &&
        MatchPrologueSpDecrement(steps[s].pn->pattern, &sp_dec) && sp_dec > 0) {
      sp_dec_step = s;
      tsize = sp_dec;
      break;
    }
    if (ExprHasCall(steps[s].pn->pattern) || ExprIsJumpOrReturn(steps[s].pn->pattern) ||
        steps[s].write_regs.contains(29)) {
      break;
    }
  }
  std::vector<bool> is_prologue(steps.size(), false);
  bool frame_pointer_needed = cfg->sideband.frame_pointer_needed;
  std::optional<size_t> first_prologue_store_step;
  std::optional<size_t> last_prologue_store_step;
  absl::btree_map<int, size_t> prologue_save_step_by_reg;
  if (sp_dec_step.has_value()) {
    is_prologue[*sp_dec_step] = true;
    absl::btree_set<int> stripped_saves;
    absl::btree_set<int> body_writes;
    for (size_t s = *sp_dec_step + 1; s < steps.size(); ++s) {
      const RtlExpr& pat = steps[s].pn->pattern;
      if (ExprHasCall(pat) || ExprIsJumpOrReturn(pat)) {
        break;
      }
      if (HasOnlyFlowLivenessNotes(*steps[s].pn)) {
        int saved_reg = -1;
        if (MatchPrologueSaveStore(pat, tsize, &saved_reg) && !stripped_saves.contains(saved_reg) &&
            !body_writes.contains(saved_reg)) {
          const RtlMachineMode src_mode = pat.children[1].mode;
          const bool second_half_clobbered =
              StackSlotHardRegNregs(saved_reg, src_mode, gp64, fp64) == 2 &&
              body_writes.contains(saved_reg + 1);
          if (!second_half_clobbered) {
            stripped_saves.insert(saved_reg);
            prologue_save_step_by_reg[saved_reg] = s;
            is_prologue[s] = true;
            if (!first_prologue_store_step.has_value()) {
              first_prologue_store_step = s;
            }
            last_prologue_store_step = s;
            continue;
          }
        }
        if (pat.op == RtlOp::kSet && pat.children.size() == 2 &&
            pat.children[0].op == RtlOp::kReg && pat.children[0].RegNo() == 30 &&
            !pat.children[0].flags.volatil && pat.children[1].op == RtlOp::kReg &&
            pat.children[1].RegNo() == 29 && !body_writes.contains(30)) {
          frame_pointer_needed = true;
          is_prologue[s] = true;
          continue;
        }
      }
      if (steps[s].write_regs.contains(29)) {
        break;
      }
      for (int r : steps[s].write_regs) {
        body_writes.insert(r);
      }
    }
  } else {
    // Large frames (`tsize > 32767`, `config/mips/mips.c:4639-4700, 5029-5040`)
    // decrement `$sp` via `$12` (`$t4`) and store callee-saved registers via
    // `$13` (`$t5 = $12 + $sp`). Reuse `ClassifyStage0FrameSlotsForAttribution`
    // (`ScanPostReloadPrologueFrame`) so `mem/u` loads hoisted ahead of
    // `$13`-based prologue saves receive `RTX_UNCHANGING_P` (`/u`).
    const PostReloadFrameSlotClassification frame_slots =
        ClassifyStage0FrameSlotsForAttribution(*cfg, gp64, fp64, flags.opt_level > 0);
    if (!frame_slots.found_sp_dec || frame_slots.prologue_save_indices.empty()) {
      return;
    }
    if (frame_slots.sp_dec_idx < steps.size()) {
      is_prologue[frame_slots.sp_dec_idx] = true;
    }
    for (size_t ps : frame_slots.prologue_save_indices) {
      if (ps < steps.size()) {
        is_prologue[ps] = true;
        first_prologue_store_step =
            first_prologue_store_step.has_value() ? std::min(*first_prologue_store_step, ps) : ps;
        last_prologue_store_step =
            last_prologue_store_step.has_value() ? std::max(*last_prologue_store_step, ps) : ps;
        const RtlExpr& ppat = steps[ps].pn->pattern;
        if (ppat.IsSet() && ppat.SetSrc().IsHardReg() && !ppat.SetSrc().IsArgPointerReg()) {
          prologue_save_step_by_reg[ppat.SetSrc().RegNo()] = ps;
        }
      }
    }
  }
  if (!last_prologue_store_step.has_value()) {
    return;
  }
  bool block0_has_call = false;
  for (const Stage0PreReorgExecStep& st : steps) {
    if (ExprHasCall(st.pn->pattern)) {
      block0_has_call = true;
      break;
    }
  }

  // Track `$sp`-derived registers step-by-step (e.g. large-frame `$13 = $sp + c`
  // from `config/mips/mips.c:4639-4676`) without blindly excluding `$13` on
  // small frames where `$13` is an ordinary caller-saved GPR.
  absl::btree_set<int> sp_derived_regs = {29};
  if (frame_pointer_needed) {
    sp_derived_regs.insert(30);
  }
  absl::btree_set<int> const_regs;

  absl::btree_set<int> unchanging_ptr_regs;
  absl::btree_set<std::string> unchanging_symbols;
  absl::btree_map<std::string, absl::btree_set<int64_t>> unchanging_sym_hoisted_offsets;
  absl::btree_set<int> regs_written_since_first_prologue_store;
  absl::btree_set<int> non_prologue_touched_since_first_save;
  auto mark_read_mems = [&](auto& self, RtlExpr* expr, bool before_prologue_store,
                            int set_dst_reg) -> bool {
    bool changed = false;
    if (expr->op == RtlOp::kMem && !expr->children.empty()) {
      const int breg = ExtractGeneralVaryingPtrBase(expr->children[0], sp_derived_regs);
      if (!expr->flags.volatil && breg != -1) {
        if (before_prologue_store || expr->flags.unchanging) {
          unchanging_ptr_regs.insert(breg);
          if (!expr->flags.unchanging) {
            expr->flags.unchanging = true;
            changed = true;
          }
        } else if (unchanging_ptr_regs.contains(breg)) {
          expr->flags.unchanging = true;
          changed = true;
        }
      } else if (!expr->flags.volatil) {
        if (const std::optional<VaryingSymbolicTableRef> sym_ref =
                ExtractVaryingSymbolicTableRef(expr->children[0], sp_derived_regs);
            sym_ref.has_value()) {
          const std::string sym_key(sym_ref->sym);
          if (before_prologue_store || expr->flags.unchanging) {
            unchanging_symbols.insert(sym_key);
            unchanging_sym_hoisted_offsets[sym_key].insert(sym_ref->const_off);
            if (!expr->flags.unchanging) {
              expr->flags.unchanging = true;
              changed = true;
            }
          } else if (unchanging_symbols.contains(sym_key)) {
            // Mirrors `c-typeck.c:1288-1291, 1448-1450`, `expr.c:4586, 4679`,
            // and `sched.c:817-840, 3098-3230`: a global aggregate symbol can
            // mix `const` (`/u`) and non-`const` (non-`/u`) member arrays at
            // distinct offsets. When a post-prologue load at a different member
            // offset has its index register already ready before the first
            // prologue save, its destination untouched by non-prologue insns in
            // `[first_prologue_store_step, s)`, and at least one leaf prologue
            // save `(pr, p_step)` (`pr != set_dst_reg`, and after `set_dst_reg`'s
            // own save when `set_dst_reg` is prologue-saved) stayed ahead of it,
            // keeping that leaf save ahead witnesses `true_dependence`
            // (`RTX_UNCHANGING_P == 0`).
            const auto off_it = unchanging_sym_hoisted_offsets.find(sym_key);
            const bool same_hoisted_offset = (off_it != unchanging_sym_hoisted_offsets.end() &&
                                              off_it->second.contains(sym_ref->const_off));
            bool blocked_by_non_unchanging_prologue_dep = false;
            if (!same_hoisted_offset &&
                !regs_written_since_first_prologue_store.contains(sym_ref->idx_reg) &&
                (set_dst_reg < 0 || !non_prologue_touched_since_first_save.contains(set_dst_reg))) {
              const auto dst_save_it = (set_dst_reg >= 0)
                                           ? prologue_save_step_by_reg.find(set_dst_reg)
                                           : prologue_save_step_by_reg.end();
              for (const auto& [pr, p_step] : prologue_save_step_by_reg) {
                if (pr == set_dst_reg) continue;
                if (regs_written_since_first_prologue_store.contains(pr)) continue;
                if (pr == 31 && block0_has_call) continue;
                if (dst_save_it != prologue_save_step_by_reg.end() &&
                    p_step <= dst_save_it->second) {
                  continue;
                }
                blocked_by_non_unchanging_prologue_dep = true;
                break;
              }
            }
            if (!blocked_by_non_unchanging_prologue_dep) {
              expr->flags.unchanging = true;
              changed = true;
            }
          }
        }
      }
      if (self(self, &expr->children[0], before_prologue_store, /*set_dst_reg=*/-1)) {
        changed = true;
      }
      return changed;
    }
    for (RtlExpr& ch : expr->children) {
      if (self(self, &ch, before_prologue_store, set_dst_reg)) {
        changed = true;
      }
    }
    return changed;
  };
  auto mark_stmt_reads = [&](auto& self, RtlExpr* stmt, bool before_prologue_store) -> bool {
    if (stmt->op == RtlOp::kSet && stmt->children.size() == 2) {
      bool changed = false;
      const int set_dst_reg =
          (stmt->children[0].IsHardReg() && !stmt->children[0].IsArgPointerReg())
              ? stmt->children[0].RegNo()
              : -1;
      if (stmt->children[0].op == RtlOp::kMem && !stmt->children[0].children.empty()) {
        const int w_breg =
            ExtractGeneralVaryingPtrBase(stmt->children[0].children[0], sp_derived_regs);
        if (w_breg != -1) {
          unchanging_ptr_regs.erase(w_breg);
        } else if (const std::optional<std::string_view> w_sym = ExtractVaryingSymbolicTableBase(
                       stmt->children[0].children[0], sp_derived_regs);
                   w_sym.has_value()) {
          unchanging_symbols.erase(std::string(*w_sym));
          unchanging_sym_hoisted_offsets.erase(std::string(*w_sym));
        } else if (const std::optional<std::string_view> w_direct_sym =
                       ExtractDirectSymbolicConstBase(stmt->children[0].children[0]);
                   w_direct_sym.has_value()) {
          unchanging_symbols.erase(std::string(*w_direct_sym));
          unchanging_sym_hoisted_offsets.erase(std::string(*w_direct_sym));
        }
        if (mark_read_mems(mark_read_mems, &stmt->children[0].children[0], before_prologue_store,
                           /*set_dst_reg=*/-1)) {
          changed = true;
        }
      }
      if (mark_read_mems(mark_read_mems, &stmt->children[1], before_prologue_store, set_dst_reg)) {
        changed = true;
      }
      return changed;
    }
    if (stmt->op == RtlOp::kParallel) {
      bool changed = false;
      for (RtlExpr& elem : stmt->children) {
        if (self(self, &elem, before_prologue_store)) {
          changed = true;
        }
      }
      return changed;
    }
    if (stmt->op == RtlOp::kClobber) {
      return false;
    }
    return mark_read_mems(mark_read_mems, stmt, before_prologue_store, /*set_dst_reg=*/-1);
  };

  for (size_t s = 0; s < steps.size(); ++s) {
    if (!is_prologue[s]) {
      const bool before_prologue_store = (s < *last_prologue_store_step);
      if (mark_stmt_reads(mark_stmt_reads, &steps[s].pn->pattern, before_prologue_store)) {
        *steps[s].mutated = true;
      }
      const RtlExpr& pat = steps[s].pn->pattern;
      int preserved_dst = -1;
      if (pat.op == RtlOp::kSet && pat.children.size() == 2 && pat.children[0].op == RtlOp::kReg &&
          !pat.children[0].IsArgPointerReg()) {
        const int dst_reg = pat.children[0].RegNo();
        const RtlExpr& rhs = pat.children[1];
        int src_ptr_reg = -1;
        if (rhs.op == RtlOp::kReg && !rhs.IsArgPointerReg()) {
          src_ptr_reg = rhs.RegNo();
        } else if (rhs.op == RtlOp::kPlus && rhs.children.size() == 2 &&
                   rhs.children[0].op == RtlOp::kReg && !rhs.children[0].IsArgPointerReg() &&
                   rhs.children[1].op == RtlOp::kConstInt) {
          src_ptr_reg = rhs.children[0].RegNo();
        } else if (rhs.op == RtlOp::kPlus && rhs.children.size() == 2 &&
                   rhs.children[0].op == RtlOp::kReg && !rhs.children[0].IsArgPointerReg() &&
                   rhs.children[1].op == RtlOp::kReg && !rhs.children[1].IsArgPointerReg()) {
          if (unchanging_ptr_regs.contains(rhs.children[0].RegNo())) {
            src_ptr_reg = rhs.children[0].RegNo();
          } else if (unchanging_ptr_regs.contains(rhs.children[1].RegNo())) {
            src_ptr_reg = rhs.children[1].RegNo();
          }
        }
        if (dst_reg >= 1 && dst_reg < 32 && unchanging_ptr_regs.contains(src_ptr_reg)) {
          unchanging_ptr_regs.insert(dst_reg);
          preserved_dst = dst_reg;
        }
      }
      for (int w : steps[s].write_regs) {
        if (w != preserved_dst) {
          unchanging_ptr_regs.erase(w);
        }
      }
      if (ExprHasCall(pat)) {
        for (int r = 1; r < 32; ++r) {
          if (mm.CallUsed(r)) {
            unchanging_ptr_regs.erase(r);
          }
        }
      }
    }
    if (first_prologue_store_step.has_value() && s >= *first_prologue_store_step) {
      for (int w : steps[s].write_regs) {
        regs_written_since_first_prologue_store.insert(w);
      }
      if (!is_prologue[s]) {
        for (int r : steps[s].read_regs) {
          non_prologue_touched_since_first_save.insert(r);
        }
        for (int w : steps[s].write_regs) {
          non_prologue_touched_since_first_save.insert(w);
        }
      }
      if (ExprHasCall(steps[s].pn->pattern)) {
        for (int r = 1; r < 32; ++r) {
          if (mm.CallUsed(r)) {
            regs_written_since_first_prologue_store.insert(r);
            if (!is_prologue[s]) {
              non_prologue_touched_since_first_save.insert(r);
            }
          }
        }
      }
    }
    UpdateStackDerivedRegsForStep(steps[s], ptr_mode, frame_pointer_needed, &const_regs,
                                  &sp_derived_regs);
  }

  if (flags.RunsSched2()) {
    const absl::btree_set<int> b0_sp_derived =
        CollectBlock0PrologueSpDerivedRegs(steps, frame_pointer_needed, ptr_mode);
    TransferPendingFlushHoistedPtrDeadNotes(&steps, is_prologue, *last_prologue_store_step,
                                            frame_pointer_needed, b0_sp_derived, mm);
  }
  FlushMutatedBlockInsns(parsed_insns, &entry);
  if (!unchanging_ptr_regs.empty() && cfg->rpo_blocks.size() > 1) {
    PropagateUnchangingPtrRegsAcrossCfg(cfg, unchanging_ptr_regs, frame_pointer_needed, gp64, fp64,
                                        mm);
  }
}

// Mirrors `expr.c:4569-4578` (`INDIRECT_REF` with `PLUS_EXPR` address),
// `expr.c:4881-4890` (`COMPONENT_REF`), and `sched.c:834-863`
// (`true_dependence`/`anti_dependence`): marks non-`QImode` indexed
// array/struct-element memory accesses (`base + idx * stride`, field offset
// `0 <= off && off + sizeof(mode) <= stride`) as `MEM_IN_STRUCT_P` (`mem/s`).
void AttributeIndexedArrayInStructMems(RtlControlFlowGraph* cfg, const ParsedCompilerFlags& flags,
                                       const MachineModel& mm) {
  if (cfg == nullptr || !flags.RunsSched2()) {
    return;
  }
  const bool gp64 = mm.Target64Bit();
  const bool fp64 = mm.TargetFloat64();
  const RtlMachineMode ptr_mode = gp64 ? RtlMachineMode::kDi : RtlMachineMode::kSi;
  struct ScaledIdx {
    int base_reg = -1;
    int64_t stride = 0;
  };
  auto extract_mem_for_in_struct = [](RtlExpr* pat) -> RtlExpr* {
    if (!pat->IsSet() || pat->children.size() != 2) {
      return nullptr;
    }
    if (pat->SetDest().IsMem()) {
      return &pat->children[0];
    }
    return ExtractRegLoadMem(pat);
  };

  for (RtlBasicBlock& blk : cfg->rpo_blocks) {
    if (blk.instructions.empty()) {
      continue;
    }
    std::vector<Stage0PreReorgBlockInsn> parsed_insns;
    std::vector<Stage0PreReorgExecStep> steps;
    if (!BuildPreReorgSteps(blk, gp64, fp64, &parsed_insns, &steps)) {
      continue;
    }
    absl::btree_map<int, ScaledIdx> scaled_idx_info;
    absl::btree_map<int, int64_t> array_elem_ptr_stride;
    bool blk_changed = false;

    for (size_t s_idx = 0; s_idx < steps.size(); ++s_idx) {
      const Stage0PreReorgExecStep& step = steps[s_idx];
      RtlExpr& pat = step.pn->pattern;
      if (ExprHasCall(pat)) {
        for (int r = 1; r < 32; ++r) {
          if (mm.CallUsed(r)) {
            scaled_idx_info.erase(r);
            array_elem_ptr_stride.erase(r);
          }
        }
        continue;
      }
      if (RtlExpr* mem = extract_mem_for_in_struct(&pat);
          mem != nullptr && !mem->flags.volatil && !mem->flags.in_struct &&
          mem->mode != RtlMachineMode::kQi && mem->children.size() == 1) {
        int ptr_reg = -1;
        int64_t off = 0;
        const RtlExpr& addr = mem->children[0];
        if (addr.IsHardReg()) {
          ptr_reg = addr.RegNo();
        } else if (addr.op == RtlOp::kPlus && addr.children.size() == 2 &&
                   addr.children[0].IsHardReg() && addr.children[1].IsConstInt()) {
          ptr_reg = addr.children[0].RegNo();
          off = addr.children[1].int_val;
        }
        if (ptr_reg >= 0 && off >= 0) {
          if (auto it = array_elem_ptr_stride.find(ptr_reg); it != array_elem_ptr_stride.end()) {
            const int64_t mode_sz = StackSlotModeByteSize(mem->mode);
            if (mode_sz > 0 && off + mode_sz <= it->second) {
              mem->flags.in_struct = true;
              *step.mutated = true;
              blk_changed = true;
            }
          }
        }
      }
      std::optional<std::pair<int, ScaledIdx>> next_scaled;
      std::optional<std::pair<int, int64_t>> next_ptr;
      if (pat.IsSet() && pat.SetDest().IsHardReg() && pat.SetDest().mode == ptr_mode) {
        const int dst = pat.SetDest().RegNo();
        if (dst >= 1 && dst < 29) {
          const RtlExpr& src = pat.SetSrc();
          if (src.op == RtlOp::kAshift && src.children.size() == 2 && src.children[0].IsHardReg() &&
              src.children[1].IsConstInt() && src.children[1].int_val >= 1 &&
              src.children[1].int_val <= 6) {
            const int sr = src.children[0].RegNo();
            const int sh = static_cast<int>(src.children[1].int_val);
            if (auto it = scaled_idx_info.find(sr); it != scaled_idx_info.end()) {
              next_scaled = {dst, ScaledIdx{it->second.base_reg, it->second.stride << sh}};
            } else {
              next_scaled = {dst, ScaledIdx{sr, int64_t{1} << sh}};
            }
          } else if (src.op == RtlOp::kPlus && src.children.size() == 2 &&
                     src.children[0].IsHardReg() && src.children[1].IsHardReg()) {
            const int r0 = src.children[0].RegNo();
            const int r1 = src.children[1].RegNo();
            if (r0 != r1 && r0 >= 1 && r0 < 31 && r1 >= 1 && r1 < 31) {
              auto it0 = scaled_idx_info.find(r0);
              auto it1 = scaled_idx_info.find(r1);
              if (it0 != scaled_idx_info.end() && it0->second.base_reg == r1) {
                next_scaled = {dst, ScaledIdx{r1, it0->second.stride + 1}};
              } else if (it1 != scaled_idx_info.end() && it1->second.base_reg == r0) {
                next_scaled = {dst, ScaledIdx{r0, it1->second.stride + 1}};
              } else if (it0 != scaled_idx_info.end()) {
                next_ptr = {dst, it0->second.stride};
              } else if (it1 != scaled_idx_info.end()) {
                next_ptr = {dst, it1->second.stride};
              }
            }
          } else if (src.op == RtlOp::kMinus && src.children.size() == 2 &&
                     src.children[0].IsHardReg() && src.children[1].IsHardReg()) {
            const int r0 = src.children[0].RegNo();
            const int r1 = src.children[1].RegNo();
            if (r0 != r1 && r0 >= 1 && r0 < 31 && r1 >= 1 && r1 < 31) {
              if (auto it0 = scaled_idx_info.find(r0); it0 != scaled_idx_info.end() &&
                                                       it0->second.base_reg == r1 &&
                                                       it0->second.stride >= 3) {
                next_scaled = {dst, ScaledIdx{r1, it0->second.stride - 1}};
              }
            }
          }
        }
      }
      for (int w : step.write_regs) {
        scaled_idx_info.erase(w);
        for (auto& [k, info] : scaled_idx_info) {
          if (info.base_reg == w) {
            info.base_reg = -1;
          }
        }
        array_elem_ptr_stride.erase(w);
      }
      if (next_scaled.has_value()) {
        scaled_idx_info[next_scaled->first] = next_scaled->second;
      }
      if (next_ptr.has_value()) {
        array_elem_ptr_stride[next_ptr->first] = next_ptr->second;
      }
    }
    if (blk_changed) {
      FlushMutatedBlockInsns(parsed_insns, &blk);
    }
  }
}

// Mirrors `sched.c:828, 845, 1425-1500, 1740, 2385-2396`: queries
// `sched_model::Analyze` + `MachineModel::ResultReadyCost` on a call-free
// post-`sched2` block (before any `pending_lists_length > 32` flush); if a
// non-stack varying load `L` (whose defs have no later `kTrue` readers in
// `DepGraph::log_links`) follows a non-prologue `$sp` store `S` and immediately
// precedes an independent non-memory instruction `X` (fresh dst, no transitive
// dependence on `S` in `DepGraph::log_links`) with
// `data_depth(S) > max_dep_depth(X)`, then `L` must carry `RTX_UNCHANGING_P` (`/u`).
void AttributePriorityInvertedUnchangingLoads(RtlControlFlowGraph* cfg,
                                              const ParsedCompilerFlags& flags,
                                              const MachineModel& mm) {
  if (cfg == nullptr || !flags.RunsSched2()) {
    return;
  }
  const bool gp64 = mm.Target64Bit();
  const bool fp64 = mm.TargetFloat64();
  const RtlMachineMode ptr_mode = gp64 ? RtlMachineMode::kDi : RtlMachineMode::kSi;

  for (RtlBasicBlock& blk : cfg->rpo_blocks) {
    if (blk.instructions.size() < 3) {
      continue;
    }
    std::vector<Stage0PreReorgBlockInsn> parsed_insns;
    std::vector<Stage0PreReorgExecStep> steps;
    if (!BuildPreReorgSteps(blk, gp64, fp64, &parsed_insns, &steps) || steps.size() < 3) {
      continue;
    }
    bool seen_call = false;
    for (const Stage0PreReorgExecStep& st : steps) {
      if (ExprHasCall(st.pn->pattern)) {
        seen_call = true;
        break;
      }
    }
    if (seen_call) {
      continue;
    }

    int tsize = 0;
    for (size_t i = 0; i < steps.size(); ++i) {
      int sp_dec = 0;
      if (MatchPrologueSpDecrement(steps[i].pn->pattern, &sp_dec) && sp_dec > 0) {
        tsize = sp_dec;
        break;
      }
      if (ExprIsJumpOrReturn(steps[i].pn->pattern) || steps[i].write_regs.contains(29)) {
        break;
      }
    }

    const size_t n = steps.size();
    RegFacts facts;
    facts.frame_pointer_needed = cfg->sideband.frame_pointer_needed;
    const std::vector<Insn> block_insns = BuildSchedModelInsns(steps, 0, n);
    const DepGraph graph = Analyze(block_insns, facts, mm, Phase::kSched2);
    const std::optional<size_t> first_flush_step =
        FindFirstPendingFlushStoreStep(steps, n, graph, facts);

    std::vector<int> ready_cost(n, 1);
    std::vector<int> data_depth(n, 1);
    std::vector<int> max_dep_depth(n, 1);
    std::vector<bool> has_mem(n, false);
    std::vector<int> max_non_prologue_sp_store_depth_before(n, 0);
    std::vector<size_t> max_non_prologue_sp_store_idx_before(n, n);
    std::vector<bool> x_dst_fresh_before(n, false);
    std::vector<bool> load_base_non_stack_varying(n, false);

    absl::btree_set<int> touched_regs;
    absl::btree_set<int> const_regs;
    absl::btree_set<int> stack_derived_regs = {29};
    if (cfg->sideband.frame_pointer_needed) {
      stack_derived_regs.insert(30);
    }

    int cur_max_sp_store_depth = 0;
    size_t cur_max_sp_store_idx = n;
    for (size_t i = 0; i < n; ++i) {
      const RtlExpr& pat = steps[i].pn->pattern;
      ready_cost[i] = mm.ResultReadyCost(*steps[i].pn, Phase::kSched2);
      has_mem[i] = ExprHasMem(pat);

      int d = 1;
      int md = 1;
      for (const Link& lk : graph.log_links[i]) {
        if (lk.target < 0 || static_cast<size_t>(lk.target) >= i) {
          continue;
        }
        const size_t t = static_cast<size_t>(lk.target);
        bool is_reg_true = false;
        if (lk.kind == DepKind::kTrue) {
          for (int w : steps[t].write_regs) {
            if (steps[i].read_regs.contains(w)) {
              is_reg_true = true;
              break;
            }
          }
        }
        if (is_reg_true) {
          d = std::max(d, data_depth[t] + ready_cost[t] - 1);
          md = std::max(md, max_dep_depth[t] + ready_cost[t] - 1);
        } else {
          md = std::max(md, max_dep_depth[t]);
        }
      }
      data_depth[i] = d;
      max_dep_depth[i] = md;
      max_non_prologue_sp_store_depth_before[i] = cur_max_sp_store_depth;
      max_non_prologue_sp_store_idx_before[i] = cur_max_sp_store_idx;

      bool dst_fresh = !steps[i].write_regs.empty();
      for (int w : steps[i].write_regs) {
        if (touched_regs.contains(w)) {
          dst_fresh = false;
          break;
        }
      }
      x_dst_fresh_before[i] = dst_fresh;

      if (RtlExpr* lmem = ExtractRegLoadMem(&steps[i].pn->pattern);
          lmem != nullptr && !lmem->flags.volatil && !lmem->flags.unchanging &&
          lmem->children.size() == 1 &&
          ExtractGeneralVaryingPtrBase(lmem->children[0], stack_derived_regs) != -1) {
        load_base_non_stack_varying[i] = true;
      }

      if (pat.IsSet() && pat.SetDest().IsMem() && !pat.SetDest().flags.volatil &&
          !pat.SetDest().flags.unchanging && !pat.SetDest().children.empty() &&
          ExtractStackBaseOffset(pat.SetDest().children[0], /*base_regno=*/29).has_value()) {
        int saved_reg = -1;
        const bool is_prologue_save = (tsize > 0 && MatchPrologueSaveStore(pat, tsize, &saved_reg));
        if (!is_prologue_save && data_depth[i] > cur_max_sp_store_depth) {
          cur_max_sp_store_depth = data_depth[i];
          cur_max_sp_store_idx = i;
        }
      }

      for (int r : steps[i].read_regs) touched_regs.insert(r);
      for (int w : steps[i].write_regs) touched_regs.insert(w);
      UpdateStackDerivedRegsForStep(steps[i], ptr_mode, cfg->sideband.frame_pointer_needed,
                                    &const_regs, &stack_derived_regs);
    }

    bool blk_changed = false;
    for (size_t l = 1; l + 1 < n; ++l) {
      if (!load_base_non_stack_varying[l] ||
          (first_flush_step.has_value() && l >= *first_flush_step) ||
          max_non_prologue_sp_store_depth_before[l] <= 1) {
        continue;
      }
      const size_t x = l + 1;
      const size_t s = max_non_prologue_sp_store_idx_before[l];
      if (s >= l || has_mem[x] || !x_dst_fresh_before[x] ||
          ExprIsJumpOrReturn(steps[x].pn->pattern) ||
          max_non_prologue_sp_store_depth_before[l] <= max_dep_depth[x]) {
        continue;
      }
      // Transitive dependence from `s` to `x` directly over `DepGraph::log_links`.
      std::vector<bool> dep_on_s(x + 1, false);
      dep_on_s[s] = true;
      for (size_t k = s + 1; k <= x; ++k) {
        for (const Link& lk : graph.log_links[k]) {
          if (lk.target >= static_cast<int>(s) && dep_on_s[static_cast<size_t>(lk.target)]) {
            dep_on_s[k] = true;
            break;
          }
        }
      }
      if (dep_on_s[x]) {
        continue;
      }
      bool x_dep_on_l = false;
      for (const Link& lk : graph.log_links[x]) {
        if (lk.target == static_cast<int>(l)) {
          x_dep_on_l = true;
          break;
        }
      }
      if (x_dep_on_l) {
        continue;
      }
      bool l_dst_read_later = false;
      for (size_t k = l + 1; k < n && !l_dst_read_later; ++k) {
        for (const Link& lk : graph.log_links[k]) {
          if (lk.target == static_cast<int>(l) && lk.kind == DepKind::kTrue) {
            l_dst_read_later = true;
            break;
          }
        }
      }
      if (l_dst_read_later) {
        continue;
      }
      if (RtlExpr* lmem = ExtractRegLoadMem(&steps[l].pn->pattern);
          lmem != nullptr && !lmem->flags.unchanging) {
        lmem->flags.unchanging = true;
        *steps[l].mutated = true;
        blk_changed = true;
      }
    }
    if (blk_changed) {
      FlushMutatedBlockInsns(parsed_insns, &blk);
    }
  }
}

// Mirrors `reload1.c:6389-6400` (`emit_reload_insns`), `sched.c:817-840, 852-863`
// (`true_dependence`/`anti_dependence`), and `rtlanal.c:96-103`: when
// `!frame_pointer_needed`, `reload` emits a `DI`-mode `mult:DI` output reload
// `s1 = (set (reg:DI gpr) (reg:DI 64 hi))` and its secondary spill store
// `s2 = (set (mem:DI [sp+off]) (reg:DI gpr))` back-to-back right after `mult:DI`;
// a non-stack varying load `L` can cross `s2` only if `RTX_UNCHANGING_P(L) == 1`.
void AttributeMdOutputSpillCrossedUnchangingLoads(
    RtlControlFlowGraph* cfg, const ParsedCompilerFlags& flags, const MachineModel& mm,
    const PostReloadFrameSlotClassification& frame_slots) {
  if (cfg == nullptr || cfg->sideband.frame_pointer_needed || !flags.RunsSched2() ||
      mm.Target64Bit()) {
    return;
  }
  const bool gp64 = mm.Target64Bit();
  const bool fp64 = mm.TargetFloat64();

  for (RtlBasicBlock& blk : cfg->rpo_blocks) {
    if (blk.instructions.size() < 4) {
      continue;
    }
    std::vector<Stage0PreReorgBlockInsn> parsed_insns;
    std::vector<Stage0PreReorgExecStep> steps;
    if (!BuildPreReorgSteps(blk, gp64, fp64, &parsed_insns, &steps) || steps.size() < 4) {
      continue;
    }
    bool blk_changed = false;
    for (size_t m_idx = 0; m_idx + 2 < steps.size(); ++m_idx) {
      if (!IsDiMultToHi(steps[m_idx].pn->pattern)) {
        continue;
      }
      size_t s1_idx = steps.size();
      int dst_gpr = -1;
      for (size_t k = m_idx + 1; k < steps.size(); ++k) {
        const RtlExpr& pat = steps[k].pn->pattern;
        if (pat.IsSet() && pat.SetDest().IsHardReg() && pat.SetDest().mode == RtlMachineMode::kDi &&
            pat.SetSrc().IsHardReg() && pat.SetSrc().mode == RtlMachineMode::kDi &&
            pat.SetSrc().RegNo() == 64) {
          dst_gpr = pat.SetDest().RegNo();
          s1_idx = k;
          break;
        }
        if (ExprHasCall(pat) || ExprIsJumpOrReturn(pat) || steps[k].write_regs.contains(64) ||
            steps[k].write_regs.contains(65)) {
          break;
        }
      }
      if (s1_idx >= steps.size() || dst_gpr < 2 || dst_gpr > 24 || (dst_gpr % 2) != 0) {
        continue;
      }
      size_t s2_idx = steps.size();
      for (size_t k = s1_idx + 1; k < steps.size(); ++k) {
        const RtlExpr& pat = steps[k].pn->pattern;
        int64_t soff = 0;
        if (pat.IsSet() && pat.SetDest().IsMem() && !pat.SetDest().flags.volatil &&
            !pat.SetDest().flags.in_struct && pat.SetDest().mode == RtlMachineMode::kDi &&
            pat.SetSrc().IsHardReg() && pat.SetSrc().mode == RtlMachineMode::kDi &&
            pat.SetSrc().RegNo() == dst_gpr &&
            ExtractStackDisp(pat.SetDest(), /*allow_fp=*/false, nullptr, &soff, nullptr) &&
            (soff % kMipsSpillSlotBucketBytes) == 0) {
          s2_idx = k;
          break;
        }
        if (ExprHasCall(pat) || ExprIsJumpOrReturn(pat) || steps[k].write_regs.contains(dst_gpr) ||
            steps[k].write_regs.contains(dst_gpr + 1)) {
          break;
        }
      }
      if (s2_idx >= steps.size()) {
        continue;
      }

      std::vector<bool> must_follow_m(s2_idx, false);
      must_follow_m[m_idx] = true;
      absl::btree_set<int> dep_touched_regs;
      absl::btree_map<int, size_t> def_since_m;
      dep_touched_regs.insert(steps[m_idx].read_regs.begin(), steps[m_idx].read_regs.end());
      for (int w : steps[m_idx].write_regs) {
        dep_touched_regs.insert(w);
        def_since_m[w] = m_idx;
      }
      bool non_stack_store_before_m = false;
      for (size_t pre = 0; pre < m_idx; ++pre) {
        const RtlExpr& ppat = steps[pre].pn->pattern;
        if (ExprHasCall(ppat) || ppat.op == RtlOp::kAsmOperands ||
            ppat.op == RtlOp::kUnspecVolatile ||
            (ppat.IsSet() && ppat.SetDest().IsMem() &&
             (!ExtractStackDisp(ppat.SetDest(), /*allow_fp=*/false, nullptr, nullptr, nullptr) ||
              IsNonPrologueNonSpillSpStore(ppat, frame_slots)))) {
          non_stack_store_before_m = true;
          break;
        }
      }
      bool seen_non_stack_store = false;
      bool seen_gap_barrier_or_non_spill_sp = false;
      for (size_t k = m_idx + 1; k < s2_idx; ++k) {
        bool kd = (k == s1_idx);
        if (!kd) {
          for (int r : steps[k].read_regs) {
            if (auto it = def_since_m.find(r);
                it != def_since_m.end() && must_follow_m[it->second]) {
              kd = true;
              break;
            }
          }
        }
        if (!kd) {
          for (int w : steps[k].write_regs) {
            if (dep_touched_regs.contains(w)) {
              kd = true;
              break;
            }
          }
        }
        must_follow_m[k] = kd;
        if (kd) {
          dep_touched_regs.insert(steps[k].read_regs.begin(), steps[k].read_regs.end());
          dep_touched_regs.insert(steps[k].write_regs.begin(), steps[k].write_regs.end());
        }
        for (int w : steps[k].write_regs) def_since_m[w] = k;

        const RtlExpr& pat = steps[k].pn->pattern;
        if (pat.op == RtlOp::kAsmOperands || pat.op == RtlOp::kUnspecVolatile) {
          seen_gap_barrier_or_non_spill_sp = true;
          continue;
        }
        if (pat.IsSet() && pat.SetDest().IsMem()) {
          if (!ExtractStackDisp(pat.SetDest(), /*allow_fp=*/false, nullptr, nullptr, nullptr)) {
            seen_non_stack_store = true;
          } else if (IsNonPrologueNonSpillSpStore(pat, frame_slots)) {
            seen_gap_barrier_or_non_spill_sp = true;
          }
          continue;
        }
        if (seen_non_stack_store) {
          continue;
        }
        bool gap_load_ok = false;
        if (!must_follow_m[k] && k < s1_idx && !non_stack_store_before_m &&
            !seen_gap_barrier_or_non_spill_sp && !steps[k].write_regs.empty()) {
          absl::btree_set<int> dep_from_k = steps[k].write_regs;
          bool feeds_before_s2 = false;
          bool stores_safe = true;
          for (size_t j = k + 1; j < steps.size(); ++j) {
            const RtlExpr& jpat = steps[j].pn->pattern;
            if (ExprIsJumpOrReturn(jpat)) {
              break;
            }
            if (ExprHasCall(jpat) || jpat.op == RtlOp::kAsmOperands ||
                jpat.op == RtlOp::kUnspecVolatile) {
              stores_safe = false;
              break;
            }
            bool j_dep = false;
            for (int r : steps[j].read_regs) {
              if (dep_from_k.contains(r)) {
                j_dep = true;
                break;
              }
            }
            if (j_dep) {
              if (j < s2_idx) {
                feeds_before_s2 = true;
              }
              dep_from_k.insert(steps[j].write_regs.begin(), steps[j].write_regs.end());
            } else {
              for (int w : steps[j].write_regs) dep_from_k.erase(w);
            }
            if (j != s2_idx && jpat.IsSet() && jpat.SetDest().IsMem() &&
                (!ExtractStackDisp(jpat.SetDest(), /*allow_fp=*/false, nullptr, nullptr, nullptr) ||
                 IsNonPrologueNonSpillSpStore(jpat, frame_slots)) &&
                !j_dep) {
              stores_safe = false;
              break;
            }
          }
          gap_load_ok = feeds_before_s2 && stores_safe;
        }
        if (!must_follow_m[k] && !gap_load_ok) {
          continue;
        }
        if (RtlExpr* lmem = ExtractRegLoadMem(&steps[k].pn->pattern);
            lmem != nullptr && !lmem->flags.volatil && !lmem->flags.unchanging) {
          if (!ExtractStackDisp(*lmem, /*allow_fp=*/false, nullptr, nullptr, nullptr) &&
              lmem->children.size() == 1 &&
              (lmem->children[0].IsHardReg() ||
               (lmem->children[0].op == RtlOp::kPlus && lmem->children[0].children.size() == 2 &&
                lmem->children[0].children[0].IsHardReg() &&
                lmem->children[0].children[1].IsConstInt()))) {
            lmem->flags.unchanging = true;
            *steps[k].mutated = true;
            blk_changed = true;
          }
        }
      }
    }
    if (blk_changed) {
      FlushMutatedBlockInsns(parsed_insns, &blk);
    }
  }
}

// Matches an output-spill producer pattern for `(reg:src_mode src_r)`
// (`reload1.c:6490, 6583` `emit_reload_insns`), covering single `SET`s
// (non-register RHS or primary `HI`/`LO` `64`/`65` MD output reloads feeding a
// secondary spill store) and `PARALLEL`s containing a matching `SET` (e.g.
// `mulsi3_internal`). Requires `SetDest`'s full word span and byte width to
// cover `src_r`'s span and `ssz`.
bool IsOutputSpillProducerPattern(const RtlExpr& pat, const absl::btree_set<int>& src_words,
                                  int64_t ssz, bool gp64, bool fp64) {
  auto matches_set = [&](const RtlExpr& s) {
    if (!s.IsSet() || !s.SetDest().IsHardReg() || s.SetDest().flags.integrated ||
        StackSlotModeByteSize(s.SetDest().mode) < ssz) {
      return false;
    }
    absl::btree_set<int> dst_words;
    InsertRegSpan(s.SetDest().RegNo(), s.SetDest().mode, gp64, fp64, &dst_words);
    for (int w : src_words) {
      if (!dst_words.contains(w)) {
        return false;
      }
    }
    if (!s.SetSrc().IsReg()) {
      return true;
    }
    return s.SetSrc().IsHardReg() && (s.SetSrc().RegNo() == 64 || s.SetSrc().RegNo() == 65);
  };
  if (matches_set(pat)) {
    return true;
  }
  if (pat.IsParallel()) {
    for (const RtlExpr& ch : pat.children) {
      if (matches_set(ch)) {
        return true;
      }
    }
  }
  return false;
}

// Returns true iff any word in `src_words` escapes live-out of block `b`
// without being redefined or call-clobbered after step `s`.
bool IsSrcSpanLiveOutAfterStep(const RtlControlFlowGraph& cfg, size_t b,
                               absl::Span<const Stage0PreReorgExecStep> steps, size_t s,
                               const absl::btree_set<int>& src_words, bool gp64, bool fp64) {
  absl::btree_set<int> surviving = src_words;
  for (size_t j = s + 1; j < steps.size() && !surviving.empty(); ++j) {
    if (ExprHasCall(steps[j].pn->pattern)) {
      for (auto it = surviving.begin(); it != surviving.end();) {
        const int r = *it;
        const bool call_clob = (r >= 2 && r <= 15) || r == 24 || r == 25 || (r >= 32 && r <= 51);
        if (call_clob) {
          it = surviving.erase(it);
        } else {
          ++it;
        }
      }
    }
    for (int w : steps[j].write_regs) {
      surviving.erase(w);
    }
  }
  if (surviving.empty()) {
    return false;
  }
  const RtlBasicBlock& blk = cfg.rpo_blocks[b];
  if (blk.successors.empty() && blk.addr_vec_targets.empty()) {
    for (int w : surviving) {
      if (w == 2 || w == 3 || w == 29 || w == 30 || w == 31 || w == 32 || w == 33) {
        return true;
      }
    }
    return false;
  }
  auto check_succ = [&](size_t succ) {
    if (auto it = cfg.sideband.basic_block_live_at_start.find(static_cast<int>(succ));
        it != cfg.sideband.basic_block_live_at_start.end()) {
      for (int w : surviving) {
        if (it->second.contains(w)) return true;
      }
      return false;
    }
    if (succ < cfg.rpo_blocks.size()) {
      std::vector<Stage0PreReorgBlockInsn> s_insns;
      std::vector<Stage0PreReorgExecStep> s_steps;
      if (BuildPreReorgSteps(cfg.rpo_blocks[succ], gp64, fp64, &s_insns, &s_steps)) {
        absl::btree_set<int> rem = surviving;
        for (const Stage0PreReorgExecStep& st : s_steps) {
          for (int w : rem) {
            if (st.read_regs.contains(w)) return true;
          }
          for (int w : st.write_regs) rem.erase(w);
          if (rem.empty()) break;
        }
      }
    }
    return false;
  };
  for (size_t succ : blk.successors) {
    if (check_succ(succ)) return true;
  }
  for (size_t succ : blk.addr_vec_targets) {
    if (check_succ(succ)) return true;
  }
  return false;
}

// Mirrors `reload1.c:3716-3721, 3773-3778` (`compare_spill_regs` sorts
// `spill_regs[]` strictly ascending by hard reg number),
// `config/mips/mips.h:1217-1238` (`GP_REG_LAST < FP_REG_FIRST < MD_REG_FIRST`),
// and `reload1.c:4757-4768, 4860, 6490, 6583`: in a CFG-wide 2-register spill
// bank `{src_r, r_k}` with `src_r < r_k`, an intervening `HI`/`LO` (`64`/`65`)
// MD output reload resets `last_spill_reg` past all `GR_REGS`/`FP_REGS` entries
// so `prod` (`src_r`) strictly preceded `load_k -> k` (`r_k`) before `sched2`.
bool IsRoundRobinOrderedAfterOutputSpillProducer(
    const RtlControlFlowGraph& cfg, size_t b, absl::Span<const Stage0PreReorgExecStep> steps,
    const PostReloadFrameSlotClassification& frame_slots, bool gp64, bool fp64, size_t prod,
    size_t k, size_t s, int src_r, const absl::btree_set<int>& src_words, int64_t wide_soff,
    const RtlExpr& lmem) {
  const RtlExpr& addr = lmem.children[0];
  const int r_k = addr.IsHardReg() ? addr.RegNo()
                  : (addr.op == RtlOp::kPlus && addr.children.size() == 2 &&
                     addr.children[0].IsHardReg() && addr.children[1].IsConstInt())
                      ? addr.children[0].RegNo()
                      : -1;
  const bool src_is_fp = (src_r >= 32 && src_r < 64);
  auto in_bank = [&](int r) {
    return src_is_fp ? (r >= 32 && r < 64) : ((r >= 2 && r <= 25) || r == 30);
  };
  if (!in_bank(r_k) || src_r >= r_k) return false;
  if (IsSrcSpanLiveOutAfterStep(cfg, b, steps, s, src_words, gp64, fp64)) return false;

  auto resolve_proven_spill_mem = [&](const RtlExpr& mem, int64_t* out_wide_off) -> bool {
    int64_t moff = 0, msz = 0;
    if (!mem.IsMem() || mem.flags.volatil || mem.flags.in_struct ||
        !ExtractStackDisp(mem, /*allow_fp=*/false, nullptr, &moff, &msz) ||
        frame_slots.caller_save_offsets.contains(moff) ||
        frame_slots.prologue_save_offsets.contains(moff) ||
        (frame_slots.min_prologue_save_off > 0 && moff >= frame_slots.min_prologue_save_off)) {
      return false;
    }
    const std::optional<int64_t> wide =
        ResolveProvenBigEndianSpillOffset(moff, msz, frame_slots.proven_reload_spill_offsets, gp64);
    if (!wide.has_value() || frame_slots.caller_save_offsets.contains(*wide)) {
      return false;
    }
    if (out_wide_off != nullptr) *out_wide_off = *wide;
    return true;
  };
  auto spill_access_reg = [&](const Stage0PreReorgExecStep& st) -> int {
    const RtlExpr& sp = st.pn->pattern;
    if (!sp.IsSet()) return -1;
    for (const RtlRegNote& n : st.pn->reg_notes) {
      if (n.kind == RtlMachineMode::kRegDead) return -1;
    }
    if (sp.SetDest().IsHardReg() && !sp.SetDest().flags.integrated &&
        resolve_proven_spill_mem(sp.SetSrc(), nullptr)) {
      return sp.SetDest().RegNo();
    }
    if (sp.SetSrc().IsHardReg() && !sp.SetSrc().flags.integrated &&
        resolve_proven_spill_mem(sp.SetDest(), nullptr)) {
      return sp.SetSrc().RegNo();
    }
    return -1;
  };
  size_t load_k = steps.size();
  for (size_t rev = k; rev > 0; --rev) {
    const size_t j = rev - 1;
    const RtlExpr& jp = steps[j].pn->pattern;
    if (ExprHasCall(jp) || ExprIsJumpOrReturn(jp)) break;
    int64_t k_wide_off = 0;
    if (jp.IsSet() && jp.SetDest().IsHardReg() && !jp.SetDest().flags.integrated &&
        jp.SetDest().RegNo() == r_k && resolve_proven_spill_mem(jp.SetSrc(), &k_wide_off) &&
        k_wide_off != wide_soff) {
      load_k = j;
      break;
    }
    if (steps[j].write_regs.contains(r_k) || steps[j].read_regs.contains(r_k)) break;
  }
  if (load_k >= k) return false;

  // Collect CFG-wide proven spill registers in the same bank (`reload1.c:3716-
  // 3721, 3773-3778`) without pre-seeding; require `bank_spill_regs == {src_r, r_k}`.
  absl::btree_set<int> bank_spill_regs;
  auto collect_block_spills = [&](absl::Span<const Stage0PreReorgExecStep> blk_steps) -> bool {
    for (const Stage0PreReorgExecStep& st : blk_steps) {
      const int r = spill_access_reg(st);
      if (in_bank(r)) {
        bank_spill_regs.insert(r);
        if (bank_spill_regs.size() > 2) return false;
      }
    }
    return true;
  };
  for (size_t pb = 0; pb < cfg.rpo_blocks.size(); ++pb) {
    if (pb == b) {
      if (!collect_block_spills(steps)) return false;
      continue;
    }
    std::vector<Stage0PreReorgBlockInsn> p_insns;
    std::vector<Stage0PreReorgExecStep> p_steps;
    if (!BuildPreReorgSteps(cfg.rpo_blocks[pb], gp64, fp64, &p_insns, &p_steps)) continue;
    if (!collect_block_spills(p_steps)) return false;
  }
  if (bank_spill_regs.size() != 2 || !bank_spill_regs.contains(src_r) ||
      !bank_spill_regs.contains(r_k)) {
    return false;
  }

  absl::btree_set<int> blocked_regs = src_words;
  blocked_regs.insert(r_k);
  for (int r : bank_spill_regs) blocked_regs.insert(r);
  for (size_t rev = std::min(load_k, prod); rev > 0; --rev) {
    const size_t j = rev - 1;
    const RtlExpr& jp = steps[j].pn->pattern;
    if (ExprHasCall(jp) || ExprIsJumpOrReturn(jp)) {
      return false;
    }
    for (int br : blocked_regs) {
      if (steps[j].read_regs.contains(br) || steps[j].write_regs.contains(br)) {
        return false;
      }
    }
    if (jp.IsSet() && jp.SetDest().IsHardReg() && !jp.SetDest().flags.integrated &&
        jp.SetSrc().IsHardReg() && (jp.SetSrc().RegNo() == 64 || jp.SetSrc().RegNo() == 65)) {
      bool md_dead = false;
      for (const RtlRegNote& n : steps[j].pn->reg_notes) {
        if (n.kind == RtlMachineMode::kRegDead && n.datum.IsHardReg() &&
            n.datum.RegNo() == jp.SetSrc().RegNo()) {
          md_dead = true;
          break;
        }
      }
      if (!md_dead) return true;
    }
  }
  return false;
}

// Mirrors `reload1.c:6389-6400` (`emit_reload_insns`), `sched.c:828, 852, 2425-2429`,
// and `rtlanal.c:96-103`: when `!frame_pointer_needed`, `$sp` is varying
// (`rtx_varies_p(sp) == 1`), so an output-reload spill store
// `s = (set (mem:M [sp+off]) (reg:M r))` emitted right after `r`'s producer `p`
// can only be sunk by `sched2` past intervening non-stack loads when those
// loads carry `MEM_UNCHANGING_P` (`/u`).
void AttributeSunkOutputReloadCrossedUnchangingLoads(
    RtlControlFlowGraph* cfg, const ParsedCompilerFlags& flags, const MachineModel& mm,
    const PostReloadFrameSlotClassification& frame_slots) {
  if (cfg == nullptr || cfg->sideband.frame_pointer_needed || !flags.RunsSched2() ||
      frame_slots.read_back_sp_offsets.empty()) {
    return;
  }
  const bool gp64 = mm.Target64Bit();
  const bool fp64 = mm.TargetFloat64();

  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    RtlBasicBlock& blk = cfg->rpo_blocks[b];
    std::vector<Stage0PreReorgBlockInsn> parsed_insns;
    std::vector<Stage0PreReorgExecStep> steps;
    if (!BuildPreReorgSteps(blk, gp64, fp64, &parsed_insns, &steps) || steps.size() < 3) {
      continue;
    }
    bool blk_changed = false;
    bool seen_varying_store = false;
    bool seen_non_spill_sp_store = false;
    for (size_t s = 0; s < steps.size(); ++s) {
      const RtlExpr& pat = steps[s].pn->pattern;
      if (ExprHasCall(pat)) {
        seen_varying_store = false;
        seen_non_spill_sp_store = false;
        continue;
      }
      int64_t soff = 0;
      int64_t ssz = 0;
      if (pat.IsSet() && pat.SetDest().IsMem() &&
          !ExtractStackDisp(pat.SetDest(), /*allow_fp=*/false, nullptr, nullptr, nullptr)) {
        seen_varying_store = true;
        continue;
      }
      if (IsNonPrologueNonSpillSpStore(pat, frame_slots)) {
        seen_non_spill_sp_store = true;
        continue;
      }
      if (seen_varying_store || !pat.IsSet() || !pat.SetDest().IsMem() ||
          pat.SetDest().flags.volatil || pat.SetDest().flags.in_struct ||
          !pat.SetSrc().IsHardReg() ||
          !ExtractStackDisp(pat.SetDest(), /*allow_fp=*/false, nullptr, &soff, &ssz) || ssz <= 0 ||
          ssz > kMipsSpillSlotBucketBytes ||
          (soff % kMipsSpillSlotBucketBytes) != (kMipsSpillSlotBucketBytes - ssz) ||
          !frame_slots.read_back_sp_offsets.contains(soff) ||
          frame_slots.prologue_save_offsets.contains(soff)) {
        continue;
      }
      const int src_r = pat.SetSrc().RegNo();
      if (src_r < 2 || src_r >= 64 || src_r == 29 || src_r == 31) {
        continue;
      }
      absl::btree_set<int> src_words;
      InsertRegSpan(src_r, pat.SetSrc().mode, gp64, fp64, &src_words);
      bool src_dead_at_s = false;
      for (const RtlRegNote& n : steps[s].pn->reg_notes) {
        if (n.kind == RtlMachineMode::kRegDead && n.datum.IsHardReg()) {
          absl::btree_set<int> dead_words;
          InsertRegSpan(n.datum.RegNo(), n.datum.mode, gp64, fp64, &dead_words);
          for (int w : src_words) {
            if (dead_words.contains(w)) {
              src_dead_at_s = true;
              break;
            }
          }
          if (src_dead_at_s) break;
        }
      }
      if (src_dead_at_s) {
        continue;
      }
      size_t prod = steps.size();
      for (size_t rev = s; rev > 0; --rev) {
        const size_t k = rev - 1;
        bool writes_src = false;
        for (int w : src_words) {
          if (steps[k].write_regs.contains(w)) {
            writes_src = true;
            break;
          }
        }
        if (writes_src) {
          prod = k;
          break;
        }
        if (ExprHasCall(steps[k].pn->pattern) || ExprIsJumpOrReturn(steps[k].pn->pattern)) {
          break;
        }
      }
      if (prod >= steps.size() || prod + 1 >= s ||
          !IsOutputSpillProducerPattern(steps[prod].pn->pattern, src_words, ssz, gp64, fp64)) {
        continue;
      }
      bool varying_store_after_s = false;
      bool non_spill_sp_store_after_s = false;
      for (size_t k = s + 1; k < steps.size(); ++k) {
        const RtlExpr& kpat = steps[k].pn->pattern;
        if (ExprHasCall(kpat) || ExprIsJumpOrReturn(kpat)) {
          break;
        }
        if (kpat.IsSet() && kpat.SetDest().IsMem() &&
            !ExtractStackDisp(kpat.SetDest(), /*allow_fp=*/false, nullptr, nullptr, nullptr)) {
          varying_store_after_s = true;
          break;
        }
        if (IsNonPrologueNonSpillSpStore(kpat, frame_slots)) {
          non_spill_sp_store_after_s = true;
        }
      }
      const RtlExpr* prod_mem = ExtractRegLoadMem(&steps[prod].pn->pattern);
      const bool prod_is_in_struct_load =
          prod_mem != nullptr && prod_mem->flags.in_struct && !prod_mem->flags.volatil;

      std::vector<bool> must_follow_prod(s, false);
      must_follow_prod[prod] = true;
      absl::btree_set<int> dep_touched_regs;
      absl::btree_map<int, size_t> def_since_prod;
      dep_touched_regs.insert(steps[prod].read_regs.begin(), steps[prod].read_regs.end());
      for (int w : steps[prod].write_regs) {
        dep_touched_regs.insert(w);
        def_since_prod[w] = prod;
      }
      for (size_t k = prod + 1; k < s; ++k) {
        bool kd = false;
        for (int r : steps[k].read_regs) {
          if (auto it = def_since_prod.find(r);
              it != def_since_prod.end() && must_follow_prod[it->second]) {
            kd = true;
            break;
          }
        }
        if (!kd) {
          for (int w : steps[k].write_regs) {
            if (dep_touched_regs.contains(w)) {
              kd = true;
              break;
            }
          }
        }
        must_follow_prod[k] = kd;
        if (kd) {
          dep_touched_regs.insert(steps[k].read_regs.begin(), steps[k].read_regs.end());
          dep_touched_regs.insert(steps[k].write_regs.begin(), steps[k].write_regs.end());
        }
        for (int w : steps[k].write_regs) def_since_prod[w] = k;

        if (RtlExpr* lmem = ExtractRegLoadMem(&steps[k].pn->pattern);
            lmem != nullptr && !lmem->flags.volatil && !lmem->flags.unchanging) {
          // Mirrors `reload1.c:6389-6400` + `sched.c:834-863`: `reload` never
          // interleaves two producers' output-reload spill stores, so if a
          // non-stack load `k` in `(prod, s)` feeds its own read-back spill
          // store `s2 > s` (giving `prod < k < s < s2`), `k` crossed `s` in
          // `sched2` and must carry `MEM_UNCHANGING_P` (`/u`).
          bool k_feeds_later_spill_store = false;
          if (!must_follow_prod[k] && !varying_store_after_s && !seen_non_spill_sp_store &&
              !non_spill_sp_store_after_s && steps[k].pn->pattern.IsSet() &&
              steps[k].pn->pattern.SetDest().IsHardReg()) {
            const int kr = steps[k].pn->pattern.SetDest().RegNo();
            if (kr >= 2 && kr < 64 && kr != 29 && kr != 30 && kr != 31 && kr != src_r) {
              bool kr_touched_before_s = false;
              for (size_t mid = k + 1; mid <= s; ++mid) {
                if (steps[mid].write_regs.contains(kr) || steps[mid].read_regs.contains(kr)) {
                  kr_touched_before_s = true;
                  break;
                }
              }
              for (size_t s2 = s + 1; !kr_touched_before_s && s2 < steps.size(); ++s2) {
                const RtlExpr& s2pat = steps[s2].pn->pattern;
                if (ExprHasCall(s2pat) || ExprIsJumpOrReturn(s2pat)) {
                  break;
                }
                int64_t soff2 = 0;
                int64_t ssz2 = 0;
                if (s2pat.IsSet() && s2pat.SetDest().IsMem() && !s2pat.SetDest().flags.volatil &&
                    !s2pat.SetDest().flags.in_struct && s2pat.SetSrc().IsHardReg() &&
                    s2pat.SetSrc().RegNo() == kr &&
                    ExtractStackDisp(s2pat.SetDest(), /*allow_fp=*/false, nullptr, &soff2, &ssz2) &&
                    soff2 != soff && ssz2 > 0 && ssz2 <= kMipsSpillSlotBucketBytes &&
                    (soff2 % kMipsSpillSlotBucketBytes) == (kMipsSpillSlotBucketBytes - ssz2) &&
                    frame_slots.read_back_sp_offsets.contains(soff2) &&
                    !frame_slots.prologue_save_offsets.contains(soff2)) {
                  bool kr_dead_at_s2 = false;
                  for (const RtlRegNote& n : steps[s2].pn->reg_notes) {
                    if (n.kind == RtlMachineMode::kRegDead && n.datum.IsHardReg() &&
                        n.datum.RegNo() == kr) {
                      kr_dead_at_s2 = true;
                      break;
                    }
                  }
                  if (!kr_dead_at_s2) {
                    k_feeds_later_spill_store = true;
                  }
                  break;
                }
                if (steps[s2].write_regs.contains(kr) || steps[s2].read_regs.contains(kr)) {
                  break;
                }
              }
            }
          }
          const bool is_non_stack_reg_addr =
              !ExtractStackDisp(*lmem, /*allow_fp=*/false, nullptr, nullptr, nullptr) &&
              lmem->children.size() == 1 &&
              (lmem->children[0].IsHardReg() ||
               (lmem->children[0].op == RtlOp::kPlus && lmem->children[0].children.size() == 2 &&
                lmem->children[0].children[0].IsHardReg() &&
                lmem->children[0].children[1].IsConstInt()));
          const std::optional<int64_t> wide_soff = ResolveProvenBigEndianSpillOffset(
              soff, ssz, frame_slots.proven_reload_spill_offsets, gp64);
          if (is_non_stack_reg_addr &&
              (must_follow_prod[k] || k_feeds_later_spill_store ||
               (!varying_store_after_s && !seen_non_spill_sp_store && !non_spill_sp_store_after_s &&
                prod_is_in_struct_load && lmem->flags.in_struct) ||
               (wide_soff.has_value() && IsRoundRobinOrderedAfterOutputSpillProducer(
                                             *cfg, b, steps, frame_slots, gp64, fp64, prod, k, s,
                                             src_r, src_words, *wide_soff, *lmem)))) {
            lmem->flags.unchanging = true;
            *steps[k].mutated = true;
            blk_changed = true;
          }
        }
      }
    }
    if (blk_changed) {
      FlushMutatedBlockInsns(parsed_insns, &blk);
    }
  }
}

bool ExprMentionsSymbolOrLabel(const RtlExpr& expr) {
  bool found = false;
  expr.Visit([&](const RtlExpr& n) {
    if (n.op == RtlOp::kSymbolRef || n.op == RtlOp::kLabelRef || n.op == RtlOp::kHigh ||
        n.op == RtlOp::kLoSum) {
      found = true;
    }
  });
  return found;
}

// Mirrors `expr.c:4586` (`expand_expr` `case INDIRECT_REF`), `expr.c:4886`
// (`case COMPONENT_REF`), `emit-rtl.c:1319` (`change_address`), and
// `sched.c:828, 852`: in GCC 2.7.2, `RTX_UNCHANGING_P` (`/u`) on a pointer
// dereference is derived solely from the pointer target's `TREE_READONLY`
// (`const T*`) — never per-field on a non-`const` struct pointer — so every
// non-volatile load through the same unmodified, never-written-through general
// pointer register version carries `RTX_UNCHANGING_P` once any load from that
// version has been proven `/u` (e.g. by crossing a sunk output spill store).
void PropagateProvenUnchangingPtrRegVersions(RtlControlFlowGraph* cfg,
                                             const ParsedCompilerFlags& flags,
                                             const MachineModel& mm) {
  if (cfg == nullptr || cfg->rpo_blocks.empty() || !flags.RunsSched2()) {
    return;
  }
  const bool gp64 = mm.Target64Bit();
  const bool fp64 = mm.TargetFloat64();
  const RtlMachineMode ptr_mode = gp64 ? RtlMachineMode::kDi : RtlMachineMode::kSi;
  const bool frame_pointer_needed = cfg->sideband.frame_pointer_needed;
  auto is_trackable_ptr_reg = [&](int r, const absl::btree_set<int>& sp_derived,
                                  const absl::btree_set<int>& sym_derived) {
    return r >= 1 && r < 32 && r != 28 && r != 31 && !sp_derived.contains(r) &&
           !sym_derived.contains(r);
  };

  using PtrVer = std::pair<int, int>;
  absl::btree_set<int> b0_exit_unchanging_regs;

  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    RtlBasicBlock& blk = cfg->rpo_blocks[b];
    if (blk.instructions.empty()) {
      continue;
    }
    std::vector<Stage0PreReorgBlockInsn> parsed_insns;
    std::vector<Stage0PreReorgExecStep> steps;
    if (!BuildPreReorgSteps(blk, gp64, fp64, &parsed_insns, &steps) || steps.size() < 2) {
      continue;
    }

    // Pass 1: track per-register SSA pointer versions, unambiguous `/u`
    // provenance origins (`reg` and `reg + const_int` only), conservative
    // taint origins (including `reg + reg`), proven `/u` reads, volatile reads,
    // and any writes through a version or its derived copies.
    absl::btree_set<int> sp_derived = {29};
    if (frame_pointer_needed) sp_derived.insert(30);
    absl::btree_set<int> const_regs;
    absl::btree_set<int> sym_derived;
    absl::btree_map<int, int> reg_ver;
    absl::btree_map<int, absl::btree_set<PtrVer>> ptr_origins;
    absl::btree_map<PtrVer, absl::btree_set<PtrVer>> ver_origins;
    absl::btree_map<int, absl::btree_set<PtrVer>> taint_origins;
    absl::btree_map<PtrVer, absl::btree_set<PtrVer>> ver_taint_origins;
    absl::btree_set<PtrVer> proven_u_vers;
    absl::btree_set<PtrVer> written_vers;
    absl::btree_set<PtrVer> volatile_vers;
    absl::btree_set<PtrVer> candidate_non_u_vers;
    absl::btree_set<int> b0_dead_regs;

    auto get_origins = [&](int r) -> absl::btree_set<PtrVer> {
      const PtrVer cur_v{r, reg_ver[r]};
      if (const auto it = ptr_origins.find(r); it != ptr_origins.end() && !it->second.empty()) {
        return it->second;
      }
      return {cur_v};
    };
    auto get_taint_origins = [&](int r) -> absl::btree_set<PtrVer> {
      const PtrVer cur_v{r, reg_ver[r]};
      if (const auto it = taint_origins.find(r); it != taint_origins.end() && !it->second.empty()) {
        return it->second;
      }
      return {cur_v};
    };
    auto update_ptr_state = [&](const Stage0PreReorgExecStep& st) {
      const RtlExpr& pat = st.pn->pattern;
      int derived_ptr_dst = -1;
      absl::btree_set<PtrVer> derived_ptr_orig;
      int derived_taint_dst = -1;
      absl::btree_set<PtrVer> derived_taint_orig;
      bool dst_is_sym = false;
      if (pat.op == RtlOp::kSet && pat.children.size() == 2 && pat.SetDest().IsHardReg() &&
          !pat.SetDest().IsArgPointerReg()) {
        const int dst = pat.SetDest().RegNo();
        const RtlExpr& rhs = pat.SetSrc();
        if (dst >= 1 && dst < 32) {
          if (ExprMentionsSymbolOrLabel(rhs)) {
            dst_is_sym = true;
          } else if (rhs.IsHardReg() && !rhs.IsArgPointerReg() &&
                     sym_derived.contains(rhs.RegNo())) {
            dst_is_sym = true;
          } else if (rhs.op == RtlOp::kPlus && rhs.children.size() == 2 &&
                     ((rhs.children[0].IsHardReg() &&
                       sym_derived.contains(rhs.children[0].RegNo())) ||
                      (rhs.children[1].IsHardReg() &&
                       sym_derived.contains(rhs.children[1].RegNo())))) {
            dst_is_sym = true;
          } else if (rhs.IsHardReg() && !rhs.IsArgPointerReg() &&
                     is_trackable_ptr_reg(rhs.RegNo(), sp_derived, sym_derived)) {
            derived_ptr_dst = dst;
            derived_ptr_orig = get_origins(rhs.RegNo());
            derived_taint_dst = dst;
            derived_taint_orig = get_taint_origins(rhs.RegNo());
          } else if (rhs.op == RtlOp::kPlus && rhs.children.size() == 2 &&
                     rhs.children[0].IsHardReg() && !rhs.children[0].IsArgPointerReg() &&
                     rhs.children[1].IsConstInt() &&
                     is_trackable_ptr_reg(rhs.children[0].RegNo(), sp_derived, sym_derived)) {
            derived_ptr_dst = dst;
            derived_ptr_orig = get_origins(rhs.children[0].RegNo());
            derived_taint_dst = dst;
            derived_taint_orig = get_taint_origins(rhs.children[0].RegNo());
          } else if (rhs.op == RtlOp::kPlus && rhs.children.size() == 2 &&
                     rhs.children[0].IsHardReg() && !rhs.children[0].IsArgPointerReg() &&
                     rhs.children[1].IsHardReg() && !rhs.children[1].IsArgPointerReg()) {
            // Ambiguous `reg + reg`: record ONLY in `taint_origins` so stores
            // and volatile reads taint both operands while `proven_u_vers`
            // never back-propagates onto an index register.
            const int r0 = rhs.children[0].RegNo();
            const int r1 = rhs.children[1].RegNo();
            if (!sp_derived.contains(r0) && !sp_derived.contains(r1)) {
              const bool t0 =
                  is_trackable_ptr_reg(r0, sp_derived, sym_derived) && !const_regs.contains(r0);
              const bool t1 =
                  is_trackable_ptr_reg(r1, sp_derived, sym_derived) && !const_regs.contains(r1);
              if (t0 || t1) {
                derived_taint_dst = dst;
                if (t0) {
                  const absl::btree_set<PtrVer> o0 = get_taint_origins(r0);
                  derived_taint_orig.insert(o0.begin(), o0.end());
                }
                if (t1) {
                  const absl::btree_set<PtrVer> o1 = get_taint_origins(r1);
                  derived_taint_orig.insert(o1.begin(), o1.end());
                }
              }
            }
          }
        }
      }
      if (ExprHasCall(pat)) {
        for (int r = 1; r < 32; ++r) {
          if (mm.CallUsed(r)) {
            ++reg_ver[r];
            ptr_origins.erase(r);
            taint_origins.erase(r);
            sym_derived.erase(r);
            b0_dead_regs.erase(r);
          }
        }
      } else {
        for (int w : st.write_regs) {
          if (w >= 1 && w < 32) {
            ++reg_ver[w];
            ptr_origins.erase(w);
            taint_origins.erase(w);
            sym_derived.erase(w);
            b0_dead_regs.erase(w);
          }
        }
        if (dst_is_sym && pat.SetDest().IsHardReg()) {
          sym_derived.insert(pat.SetDest().RegNo());
        } else {
          if (derived_ptr_dst >= 1 && derived_ptr_dst < 32) {
            const PtrVer new_v{derived_ptr_dst, reg_ver[derived_ptr_dst]};
            derived_ptr_orig.insert(new_v);
            ptr_origins[derived_ptr_dst] = derived_ptr_orig;
            ver_origins[new_v].insert(derived_ptr_orig.begin(), derived_ptr_orig.end());
          }
          if (derived_taint_dst >= 1 && derived_taint_dst < 32) {
            const PtrVer new_v{derived_taint_dst, reg_ver[derived_taint_dst]};
            derived_taint_orig.insert(new_v);
            taint_origins[derived_taint_dst] = derived_taint_orig;
            ver_taint_origins[new_v].insert(derived_taint_orig.begin(), derived_taint_orig.end());
          }
        }
      }
      if (b == 0) {
        for (const RtlRegNote& n : st.pn->reg_notes) {
          if (n.kind == RtlMachineMode::kRegDead && n.datum.IsHardReg() && n.datum.RegNo() >= 1 &&
              n.datum.RegNo() < 32) {
            b0_dead_regs.insert(n.datum.RegNo());
          }
        }
      }
      UpdateStackDerivedRegsForStep(st, ptr_mode, frame_pointer_needed, &const_regs, &sp_derived);
    };

    auto scan_reads = [&](auto& self, const RtlExpr& expr) -> void {
      if (expr.op == RtlOp::kMem && !expr.children.empty()) {
        const int breg = ExtractGeneralVaryingPtrBase(expr.children[0], sp_derived);
        if (is_trackable_ptr_reg(breg, sp_derived, sym_derived)) {
          const PtrVer key{breg, reg_ver[breg]};
          const absl::btree_set<PtrVer> origs = get_origins(breg);
          const absl::btree_set<PtrVer> taint_origs = get_taint_origins(breg);
          ver_origins[key].insert(origs.begin(), origs.end());
          ver_taint_origins[key].insert(taint_origs.begin(), taint_origs.end());
          if (expr.flags.volatil) {
            volatile_vers.insert(key);
            volatile_vers.insert(taint_origs.begin(), taint_origs.end());
          } else if (expr.flags.unchanging) {
            proven_u_vers.insert(key);
            proven_u_vers.insert(origs.begin(), origs.end());
          } else {
            candidate_non_u_vers.insert(key);
          }
        }
        self(self, expr.children[0]);
        return;
      }
      for (const RtlExpr& ch : expr.children) {
        self(self, ch);
      }
    };
    auto scan_stmt = [&](auto& self, const RtlExpr& stmt) -> void {
      if (stmt.op == RtlOp::kSet && stmt.children.size() == 2) {
        if (stmt.SetDest().op == RtlOp::kMem && !stmt.SetDest().children.empty()) {
          const int w_breg = ExtractGeneralVaryingPtrBase(stmt.SetDest().children[0], sp_derived);
          if (w_breg >= 1 && w_breg < 32 && w_breg != 28 && w_breg != 31 &&
              !sp_derived.contains(w_breg)) {
            const PtrVer key{w_breg, reg_ver[w_breg]};
            const absl::btree_set<PtrVer> taint_origs = get_taint_origins(w_breg);
            written_vers.insert(key);
            written_vers.insert(taint_origs.begin(), taint_origs.end());
          }
          scan_reads(scan_reads, stmt.SetDest().children[0]);
        }
        scan_reads(scan_reads, stmt.SetSrc());
        return;
      }
      if (stmt.op == RtlOp::kParallel) {
        for (const RtlExpr& elem : stmt.children) self(self, elem);
        return;
      }
      if (stmt.op == RtlOp::kClobber) return;
      scan_reads(scan_reads, stmt);
    };

    for (const Stage0PreReorgExecStep& st : steps) {
      scan_stmt(scan_stmt, st.pn->pattern);
      update_ptr_state(st);
    }
    if (proven_u_vers.empty()) {
      continue;
    }

    absl::btree_set<PtrVer> eligible_vers;
    auto check_ver_eligible = [&](const PtrVer& key, bool allow_taint_origin_proven) -> bool {
      if (written_vers.contains(key) || volatile_vers.contains(key)) {
        return false;
      }
      bool has_proven = proven_u_vers.contains(key);
      if (const auto oit = ver_origins.find(key); oit != ver_origins.end()) {
        for (const PtrVer& orig : oit->second) {
          if (written_vers.contains(orig) || volatile_vers.contains(orig)) {
            return false;
          }
          if (proven_u_vers.contains(orig)) {
            has_proven = true;
          }
        }
      }
      if (const auto tit = ver_taint_origins.find(key); tit != ver_taint_origins.end()) {
        for (const PtrVer& torig : tit->second) {
          if (written_vers.contains(torig) || volatile_vers.contains(torig)) {
            return false;
          }
          if (allow_taint_origin_proven && proven_u_vers.contains(torig)) {
            has_proven = true;
          }
        }
      }
      return has_proven;
    };
    for (const PtrVer& key : candidate_non_u_vers) {
      if (check_ver_eligible(key, /*allow_taint_origin_proven=*/true)) {
        eligible_vers.insert(key);
      }
    }
    if (b == 0 && cfg->rpo_blocks.size() > 1) {
      uint64_t b0_live_out_mask = 0;
      uint64_t b0_unambiguous_mask = 0;
      for (int r = 1; r < 32; ++r) {
        if (r == 28 || r == 29 || r == 31 || (r == 30 && frame_pointer_needed) ||
            b0_dead_regs.contains(r) || sp_derived.contains(r) || sym_derived.contains(r)) {
          continue;
        }
        const PtrVer exit_v{r, reg_ver[r]};
        if (check_ver_eligible(exit_v, /*allow_taint_origin_proven=*/true)) {
          b0_live_out_mask |= (uint64_t{1} << r);
          if (check_ver_eligible(exit_v, /*allow_taint_origin_proven=*/false)) {
            b0_unambiguous_mask |= (uint64_t{1} << r);
          }
        }
      }
      if (b0_live_out_mask != 0) {
        const uint64_t tainted_mask = RunUnchangingPtrRegsAcrossCfgFixpoint(
            cfg, b0_live_out_mask, frame_pointer_needed, gp64, fp64, mm, /*apply_flags=*/false);
        absl::btree_set<PtrVer> cfg_tainted_vers;
        for (int r = 1; r < 32; ++r) {
          const uint64_t bit = uint64_t{1} << r;
          if ((b0_live_out_mask & bit) == 0 || (tainted_mask & bit) == 0) continue;
          const PtrVer exit_v{r, reg_ver[r]};
          cfg_tainted_vers.insert(exit_v);
          if (const auto oit = ver_origins.find(exit_v); oit != ver_origins.end()) {
            cfg_tainted_vers.insert(oit->second.begin(), oit->second.end());
          }
          if (const auto tit = ver_taint_origins.find(exit_v); tit != ver_taint_origins.end()) {
            cfg_tainted_vers.insert(tit->second.begin(), tit->second.end());
          }
        }
        auto has_cfg_tainted_origin = [&](const PtrVer& v) -> bool {
          if (cfg_tainted_vers.contains(v)) return true;
          if (const auto tit = ver_taint_origins.find(v); tit != ver_taint_origins.end()) {
            for (const PtrVer& torig : tit->second) {
              if (cfg_tainted_vers.contains(torig)) return true;
            }
          }
          return false;
        };
        if (!cfg_tainted_vers.empty()) {
          for (auto it = eligible_vers.begin(); it != eligible_vers.end();) {
            if (has_cfg_tainted_origin(*it)) {
              it = eligible_vers.erase(it);
            } else {
              ++it;
            }
          }
        }
        for (int r = 1; r < 32; ++r) {
          const uint64_t bit = uint64_t{1} << r;
          if ((b0_unambiguous_mask & bit) == 0 || (tainted_mask & bit) != 0) continue;
          if (!has_cfg_tainted_origin({r, reg_ver[r]})) {
            b0_exit_unchanging_regs.insert(r);
          }
        }
      }
    }
    if (eligible_vers.empty()) {
      continue;
    }

    // Pass 2: replay SSA version tracking and mark every non-volatile load from
    // an eligible pointer version as `RTX_UNCHANGING_P`.
    sp_derived = {29};
    if (frame_pointer_needed) sp_derived.insert(30);
    const_regs.clear();
    sym_derived.clear();
    reg_ver.clear();
    ptr_origins.clear();
    taint_origins.clear();
    bool blk_changed = false;

    auto mark_reads = [&](auto& self, RtlExpr* expr) -> bool {
      bool changed = false;
      if (expr->op == RtlOp::kMem && !expr->children.empty()) {
        const int breg = ExtractGeneralVaryingPtrBase(expr->children[0], sp_derived);
        if (!expr->flags.volatil && !expr->flags.unchanging &&
            is_trackable_ptr_reg(breg, sp_derived, sym_derived) &&
            eligible_vers.contains({breg, reg_ver[breg]})) {
          expr->flags.unchanging = true;
          changed = true;
        }
        if (self(self, &expr->children[0])) changed = true;
        return changed;
      }
      for (RtlExpr& ch : expr->children) {
        if (self(self, &ch)) changed = true;
      }
      return changed;
    };
    auto mark_stmt = [&](auto& self, RtlExpr* stmt) -> bool {
      if (stmt->op == RtlOp::kSet && stmt->children.size() == 2) {
        bool changed = false;
        if (stmt->SetDest().op == RtlOp::kMem && !stmt->SetDest().children.empty()) {
          if (mark_reads(mark_reads, &stmt->children[0].children[0])) changed = true;
        }
        if (mark_reads(mark_reads, &stmt->children[1])) changed = true;
        return changed;
      }
      if (stmt->op == RtlOp::kParallel) {
        bool changed = false;
        for (RtlExpr& elem : stmt->children) {
          if (self(self, &elem)) changed = true;
        }
        return changed;
      }
      if (stmt->op == RtlOp::kClobber) return false;
      return mark_reads(mark_reads, stmt);
    };

    for (Stage0PreReorgExecStep& st : steps) {
      if (mark_stmt(mark_stmt, &st.pn->pattern)) {
        *st.mutated = true;
        blk_changed = true;
      }
      update_ptr_state(st);
    }
    if (blk_changed) {
      FlushMutatedBlockInsns(parsed_insns, &blk);
    }
  }

  if (!b0_exit_unchanging_regs.empty() && cfg->rpo_blocks.size() > 1) {
    PropagateUnchangingPtrRegsAcrossCfg(cfg, b0_exit_unchanging_regs, frame_pointer_needed, gp64,
                                        fp64, mm);
  }
}

bool ExtractNonStackBaseDispMem(const RtlExpr& mem, const absl::btree_set<int>& excluded_bases,
                                int* out_base, int64_t* out_off, int64_t* out_size) {
  if (mem.op != RtlOp::kMem || mem.children.size() != 1) {
    return false;
  }
  const int64_t sz = StackSlotModeByteSize(mem.mode);
  if (sz <= 0) {
    return false;
  }
  const RtlExpr& addr = mem.children[0];
  int base = -1;
  int64_t off = 0;
  if (addr.op == RtlOp::kReg && !addr.IsArgPointerReg()) {
    base = addr.RegNo();
  } else if (addr.op == RtlOp::kPlus && addr.children.size() == 2 &&
             addr.children[0].op == RtlOp::kReg && !addr.children[0].IsArgPointerReg() &&
             addr.children[1].op == RtlOp::kConstInt) {
    base = addr.children[0].RegNo();
    off = addr.children[1].int_val;
  } else {
    return false;
  }
  if (base < 1 || base >= 32 || base == 28 || base == 29 || base == 30 ||
      excluded_bases.contains(base)) {
    return false;
  }
  *out_base = base;
  *out_off = off;
  *out_size = sz;
  return true;
}

bool MarkVolatileMemsOnBaseInExpr(RtlExpr* expr, const absl::btree_set<int>& volatile_bases,
                                  const absl::btree_set<int>& excluded_bases) {
  bool changed = false;
  int base = -1;
  int64_t off = 0;
  int64_t sz = 0;
  if (ExtractNonStackBaseDispMem(*expr, excluded_bases, &base, &off, &sz) &&
      volatile_bases.contains(base) && !expr->flags.volatil) {
    expr->flags.volatil = true;
    changed = true;
  }
  for (RtlExpr& child : expr->children) {
    if (MarkVolatileMemsOnBaseInExpr(&child, volatile_bases, excluded_bases)) {
      changed = true;
    }
  }
  return changed;
}

bool IsIdentityOrder(const std::vector<int>& order, size_t n) {
  if (order.size() != n) return false;
  for (size_t i = 0; i < n; ++i) {
    if (order[i] != static_cast<int>(i)) return false;
  }
  return true;
}

bool DepGraphsEqual(const DepGraph& a, const DepGraph& b) {
  if (a.log_links.size() != b.log_links.size() || a.sched_group_p != b.sched_group_p) {
    return false;
  }
  for (size_t i = 0; i < a.log_links.size(); ++i) {
    if (a.log_links[i].size() != b.log_links[i].size()) return false;
    for (size_t j = 0; j < a.log_links[i].size(); ++j) {
      if (a.log_links[i][j].target != b.log_links[i][j].target ||
          a.log_links[i][j].kind != b.log_links[i][j].kind) {
        return false;
      }
    }
  }
  return true;
}

// Tests `sched.c:807-882` H0-vs-H1 refutation on a straight-line insn window:
// returns true iff marking `base_reg` `MEM`s `volatil` adds at least one
// dependence edge, H1 is achievable under `phase`, and H0 (without `mem/v`) is
// refuted (either across all permutations when `require_full_h0_unachievable`
// is true, or at the observed order when paired with a long-segment CSE
// self-reload witness).
bool InsnsProveVolatileBase(const std::vector<Insn>& w_h0, int base_reg,
                            const absl::btree_set<int>& excluded_bases, const RegFacts& facts,
                            const MachineModel& mm, Phase phase,
                            const absl::btree_set<int>& live_at_end,
                            bool require_full_h0_unachievable) {
  if (w_h0.size() < 2) return false;
  std::vector<Insn> w_h1 = w_h0;
  const absl::btree_set<int> target_set = {base_reg};
  bool marked_any = false;
  for (Insn& insn : w_h1) {
    if (MarkVolatileMemsOnBaseInExpr(&insn.pn.pattern, target_set, excluded_bases)) {
      marked_any = true;
    }
  }
  if (!marked_any) return false;

  const DepGraph g_h0 = Analyze(w_h0, facts, mm, phase);
  const DepGraph g_h1 = Analyze(w_h1, facts, mm, phase);
  if (DepGraphsEqual(g_h0, g_h1)) {
    return false;
  }
  // Fast O(n) check: if H0 already schedules in observed order, H0 is NOT refuted.
  if (IsIdentityOrder(Schedule(w_h0, g_h0, facts, mm, phase, live_at_end).order, w_h0.size())) {
    return false;
  }
  // Confirm H1 is achievable (fast O(n) check before bounded search).
  const bool h1_ok =
      IsIdentityOrder(Schedule(w_h1, g_h1, facts, mm, phase, live_at_end).order, w_h1.size()) ||
      IsAchievable(w_h1, facts, mm, phase, live_at_end);
  if (!h1_ok) {
    return false;
  }
  if (!require_full_h0_unachievable) {
    return true;
  }
  // Refute H0 across all pre-schedule permutations.
  return !IsAchievable(w_h0, facts, mm, phase, live_at_end);
}

bool WindowProvesVolatileBase(const std::vector<Stage0PreReorgExecStep>& seg, size_t win_lo,
                              size_t win_hi, int base_reg,
                              const absl::btree_set<int>& excluded_bases, const RegFacts& facts,
                              const MachineModel& mm, bool require_full_h0_unachievable = true) {
  const std::vector<Insn> w_h0 = BuildSchedModelInsns(seg, win_lo, win_hi + 1);
  const absl::btree_set<int> empty_live_at_end;
  return InsnsProveVolatileBase(w_h0, base_reg, excluded_bases, facts, mm, Phase::kSched2,
                                empty_live_at_end, require_full_h0_unachievable);
}

struct MmioBaseAccess {
  size_t idx = 0;
  int64_t off = 0;
  int64_t sz = 0;
  bool is_store = false;
};

enum class SelfReloadWitnessKind {
  kNone,
  kUnconditionalZeroOtherStores,
  kNeedsH0RefutationWithEarlierStore,
};

// Mirrors `cse.c:1942-1947` (`canon_hash`), `cse.c:6220` (`invalidate_memory`),
// and `sched.c:834-863`: under `optimize > 0`, a store `(set (mem [r+off]) x)`
// followed by `(set x (mem [r+off]))` of the exact same register/address/mode
// with zero intervening writes to `r`, any hard reg in `x`'s span, or memory
// unconditionally proves `MEM_VOLATILE_P == 1` only when zero other memory
// stores exist anywhere in `seg` (otherwise `sched1`/`sched2` could have
// hoisted or sunk a disjoint store out from between the store and reload).
SelfReloadWitnessKind ClassifyCseSelfReloadWitness(const std::vector<Stage0PreReorgExecStep>& seg,
                                                   const std::vector<bool>& step_has_mem_store,
                                                   const std::vector<MmioBaseAccess>& accesses,
                                                   int base_reg, bool gp64, bool fp64) {
  SelfReloadWitnessKind result = SelfReloadWitnessKind::kNone;
  for (size_t i = 0; i + 1 < accesses.size(); ++i) {
    if (!accesses[i].is_store) continue;
    const RtlExpr& st_pat = seg[accesses[i].idx].pn->pattern;
    if (!st_pat.IsSet() || !st_pat.SetDest().IsMem() || !st_pat.SetSrc().IsHardReg() ||
        st_pat.SetSrc().IsArgPointerReg()) {
      continue;
    }
    const int val_reg = st_pat.SetSrc().RegNo();
    const RtlMachineMode st_mode = st_pat.SetDest().mode;
    if (st_pat.SetSrc().mode != st_mode) {
      continue;
    }
    const int val_nregs = StackSlotHardRegNregs(val_reg, st_mode, gp64, fp64);
    for (size_t j = i + 1; j < accesses.size(); ++j) {
      if (accesses[j].is_store) break;
      if (accesses[j].off != accesses[i].off || accesses[j].sz != accesses[i].sz) continue;
      const RtlExpr& ld_pat = seg[accesses[j].idx].pn->pattern;
      if (!ld_pat.IsSet() || !ld_pat.SetSrc().IsMem() || !ld_pat.SetDest().IsHardReg() ||
          ld_pat.SetDest().IsArgPointerReg() || ld_pat.SetDest().RegNo() != val_reg ||
          ld_pat.SetSrc().mode != st_mode || ld_pat.SetDest().mode != st_mode) {
        continue;
      }
      bool intervening_hazard = false;
      for (size_t m = accesses[i].idx + 1; m < accesses[j].idx; ++m) {
        bool writes_val = false;
        for (int r = val_reg; r < val_reg + val_nregs; ++r) {
          if (seg[m].write_regs.contains(r)) {
            writes_val = true;
            break;
          }
        }
        if (writes_val || seg[m].write_regs.contains(base_reg) || ExprHasCall(seg[m].pn->pattern) ||
            step_has_mem_store[m]) {
          intervening_hazard = true;
          break;
        }
      }
      if (intervening_hazard) continue;
      bool has_trailing_store = false;
      for (size_t m = accesses[j].idx + 1; m < seg.size(); ++m) {
        if (step_has_mem_store[m]) {
          has_trailing_store = true;
          break;
        }
      }
      if (has_trailing_store) continue;
      bool has_earlier_store = false;
      for (size_t m = 0; m < accesses[i].idx; ++m) {
        if (step_has_mem_store[m]) {
          has_earlier_store = true;
          break;
        }
      }
      if (!has_earlier_store) {
        return SelfReloadWitnessKind::kUnconditionalZeroOtherStores;
      }
      result = SelfReloadWitnessKind::kNeedsH0RefutationWithEarlierStore;
    }
  }
  return result;
}

// Mirrors `sched.c:807-882` (`read_dependence`/`true_dependence`/
// `anti_dependence`/`output_dependence` volatile ordering barrier): recovers
// `MEM_VOLATILE_P` (`mem/v`) on unmodified non-stack hardware struct pointer
// bases via exact forward `sched_model::Analyze` + `IsAchievable(kSched2)`
// H0-vs-H1 refutation.
void AttributeMmioVolatileMemBaseRegs(RtlControlFlowGraph* cfg, const ParsedCompilerFlags& flags,
                                      const MachineModel& mm) {
  if (cfg == nullptr || cfg->rpo_blocks.empty() || !flags.RunsSched2()) {
    return;
  }
  const bool gp64 = mm.Target64Bit();
  const bool fp64 = mm.TargetFloat64();
  const RtlMachineMode ptr_mode = gp64 ? RtlMachineMode::kDi : RtlMachineMode::kSi;

  absl::btree_map<int, int> gpr_write_counts;
  absl::btree_set<int> single_entry_copy_gprs;
  std::vector<std::vector<Stage0PreReorgBlockInsn>> all_parsed(cfg->rpo_blocks.size());
  std::vector<std::vector<Stage0PreReorgExecStep>> all_steps(cfg->rpo_blocks.size());
  std::optional<RtlPatternAndNotes> epilogue_delay_pn;
  bool epilogue_delay_mutated = false;
  std::optional<Stage0PreReorgExecStep> epilogue_delay_step;
  if (cfg->sideband.epilogue_delay_pattern.has_value() &&
      !cfg->sideband.epilogue_delay_pattern->empty()) {
    auto ep_pn = ParsePatternAndNotes(*cfg->sideband.epilogue_delay_pattern);
    if (ep_pn.ok()) {
      epilogue_delay_pn = std::move(*ep_pn);
      Stage0PreReorgExecStep ep_st{
          .insn_idx = 0, .pn = &*epilogue_delay_pn, .mutated = &epilogue_delay_mutated};
      AnalyzeStmt(epilogue_delay_pn->pattern, gp64, fp64, &ep_st);
      for (int w : ep_st.write_regs) {
        if (w >= 1 && w < 32) gpr_write_counts[w] += 2;
      }
      epilogue_delay_step = std::move(ep_st);
    }
  }
  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    if (!BuildPreReorgSteps(cfg->rpo_blocks[b], gp64, fp64, &all_parsed[b], &all_steps[b])) {
      return;
    }
    for (const Stage0PreReorgExecStep& st : all_steps[b]) {
      const RtlExpr& pat = st.pn->pattern;
      const bool is_entry_arg_copy =
          (b == 0 && pat.IsSet() && pat.SetDest().IsHardReg() && !pat.SetDest().IsArgPointerReg() &&
           pat.SetDest().RegNo() >= 1 && pat.SetDest().RegNo() < 32 &&
           (pat.SetSrc().IsHardReg() || pat.SetSrc().IsMem()));
      for (int w : st.write_regs) {
        if (w >= 1 && w < 32) {
          gpr_write_counts[w] += is_entry_arg_copy ? 1 : 2;
          if (is_entry_arg_copy && w == pat.SetDest().RegNo()) {
            single_entry_copy_gprs.insert(w);
          }
        }
      }
      if (ExprHasCall(pat)) {
        for (int r = 1; r < 32; ++r) {
          if (mm.CallUsed(r)) gpr_write_counts[r] += 2;
        }
      }
    }
    for (const Stage0PreReorgBlockInsn& item : all_parsed[b]) {
      if (item.is_sequence && item.seq_slot_wrap.flags.in_struct) {
        Stage0PreReorgExecStep slot_step;
        AnalyzeStmt(item.slot_pn.pattern, gp64, fp64, &slot_step);
        for (int w : slot_step.write_regs) {
          if (w >= 1 && w < 32) gpr_write_counts[w] += 2;
        }
      }
    }
  }

  absl::btree_set<int> excluded_bases = CollectBlock0PrologueSpDerivedRegs(
      all_steps[0], cfg->sideband.frame_pointer_needed, ptr_mode);
  for (const auto& [r, cnt] : gpr_write_counts) {
    if (cnt > 1 || !single_entry_copy_gprs.contains(r)) {
      excluded_bases.insert(r);
    }
  }
  // `reorg.c:320, 625, 712-718, 1143-1213, 2961-2969`: exclude non-stack bases
  // dereferenced inside non-annulled, non-return `SEQUENCE` delay slots (never
  // `MEM_VOLATILE_P`); annulled `optimize_skip` (`jump_insn/u`), epilogue
  // `(return)`, and GAS-reordered `-Wa,-O1/-O2` slots are NOT excluded.
  for (int base : stage0_internal::CollectNonAnnulledDelaySlotMemBaseRegs(
           *cfg, flags.GasOptimizesAndReordersInsns())) {
    excluded_bases.insert(base);
  }

  auto byte_ranges_disjoint = [](int64_t off1, int64_t sz1, int64_t off2, int64_t sz2) {
    return (off1 + sz1 <= off2) || (off2 + sz2 <= off1);
  };

  RegFacts facts;
  facts.frame_pointer_needed = cfg->sideband.frame_pointer_needed;
  absl::btree_set<int> volatile_bases;

  for (size_t b = 0; b < all_steps.size(); ++b) {
    std::vector<Stage0PreReorgExecStep> blk_steps;
    blk_steps.reserve(all_steps[b].size() + 1);
    bool has_return_step = false;
    for (const Stage0PreReorgExecStep& st : all_steps[b]) {
      const RtlOp op = st.pn->pattern.op;
      if (op == RtlOp::kClobber || op == RtlOp::kNote) {
        continue;
      }
      if (ExprIsReturn(st.pn->pattern)) {
        has_return_step = true;
      }
      blk_steps.push_back(st);
    }
    // `fill_simple_delay_slots` (`reorg.c:2916-2918`, `reorg.c:3185-3214`)
    // skips `USE` insns when pulling a preceding insn into a `(return)` or
    // epilogue delay slot, whereas `schedule_block` (`sched.c:3293-3310`) pins
    // trailing `USE`s at block end. Restore pre-`reorg` order so the delay-slot
    // insn precedes trailing `USE`s and retains its `LOG_LINKS` during H0/H1.
    if (has_return_step && blk_steps.size() >= 3 && ExprIsReturn(blk_steps.back().pn->pattern)) {
      const Stage0PreReorgExecStep& ret_step = blk_steps.back();
      const Stage0PreReorgExecStep& slot_step = blk_steps[blk_steps.size() - 2];
      if (ret_step.insn_idx == slot_step.insn_idx && slot_step.pn->pattern.op != RtlOp::kUse) {
        size_t use_lo = blk_steps.size() - 2;
        while (use_lo > 0 && blk_steps[use_lo - 1].pn->pattern.op == RtlOp::kUse) {
          --use_lo;
        }
        if (use_lo < blk_steps.size() - 2) {
          std::rotate(blk_steps.begin() + static_cast<ptrdiff_t>(use_lo),
                      blk_steps.begin() + static_cast<ptrdiff_t>(blk_steps.size() - 2),
                      blk_steps.begin() + static_cast<ptrdiff_t>(blk_steps.size() - 1));
        }
      }
    } else if (cfg->rpo_blocks[b].successors.empty() && !cfg->rpo_blocks[b].has_trailing_barrier &&
               !has_return_step && epilogue_delay_step.has_value()) {
      size_t insert_pos = blk_steps.size();
      while (insert_pos > 0 && blk_steps[insert_pos - 1].pn->pattern.op == RtlOp::kUse) {
        --insert_pos;
      }
      blk_steps.insert(blk_steps.begin() + static_cast<ptrdiff_t>(insert_pos),
                       *epilogue_delay_step);
    }

    // Split `blk_steps` into maximal straight-line segments (retaining trailing
    // `(use ...)` + `(return)` so exit-block return loads keep real `LOG_LINKS`).
    std::vector<std::vector<Stage0PreReorgExecStep>> segments;
    std::vector<Stage0PreReorgExecStep> cur_seg;
    for (const Stage0PreReorgExecStep& st : blk_steps) {
      const bool is_call = ExprHasCall(st.pn->pattern);
      const bool is_ret = ExprIsReturn(st.pn->pattern);
      const bool is_non_ret_jump = ExprIsJumpOrReturn(st.pn->pattern) && !is_ret;
      if (is_call || is_non_ret_jump) {
        if (!cur_seg.empty()) {
          segments.push_back(std::move(cur_seg));
          cur_seg.clear();
        }
        continue;
      }
      cur_seg.push_back(st);
      if (is_ret) {
        segments.push_back(std::move(cur_seg));
        cur_seg.clear();
      }
    }
    if (!cur_seg.empty()) {
      segments.push_back(std::move(cur_seg));
    }

    for (const std::vector<Stage0PreReorgExecStep>& seg : segments) {
      absl::btree_map<int, std::vector<MmioBaseAccess>> base_accesses;
      std::vector<bool> step_has_mem_store(seg.size(), false);
      for (size_t i = 0; i < seg.size(); ++i) {
        std::vector<const RtlExpr*> read_mems;
        std::vector<const RtlExpr*> write_mems;
        CollectReadAndWriteMems(seg[i].pn->pattern, &read_mems, &write_mems);
        step_has_mem_store[i] = !write_mems.empty();
        for (const RtlExpr* wm : write_mems) {
          int base = -1;
          int64_t off = 0, sz = 0;
          if (!wm->flags.volatil &&
              ExtractNonStackBaseDispMem(*wm, excluded_bases, &base, &off, &sz)) {
            base_accesses[base].push_back(
                MmioBaseAccess{.idx = i, .off = off, .sz = sz, .is_store = true});
          }
        }
        for (const RtlExpr* rm : read_mems) {
          int base = -1;
          int64_t off = 0, sz = 0;
          if (!rm->flags.volatil &&
              ExtractNonStackBaseDispMem(*rm, excluded_bases, &base, &off, &sz)) {
            base_accesses[base].push_back(
                MmioBaseAccess{.idx = i, .off = off, .sz = sz, .is_store = false});
          }
        }
      }

      for (const auto& [base_reg, accesses] : base_accesses) {
        if (volatile_bases.contains(base_reg) || accesses.size() < 2) {
          continue;
        }
        bool has_disjoint_store_pair = false;
        for (size_t i = 0; i < accesses.size() && !has_disjoint_store_pair; ++i) {
          for (size_t j = i + 1; j < accesses.size(); ++j) {
            if ((accesses[i].is_store || accesses[j].is_store) &&
                byte_ranges_disjoint(accesses[i].off, accesses[i].sz, accesses[j].off,
                                     accesses[j].sz)) {
              has_disjoint_store_pair = true;
              break;
            }
          }
        }
        if (!has_disjoint_store_pair) {
          continue;
        }
        const SelfReloadWitnessKind witness =
            ClassifyCseSelfReloadWitness(seg, step_has_mem_store, accesses, base_reg, gp64, fp64);
        if (witness == SelfReloadWitnessKind::kUnconditionalZeroOtherStores) {
          volatile_bases.insert(base_reg);
          continue;
        }
        // Soundness invariant: `sched2` functional-unit occupancy and in-flight
        // multi-cycle latencies are NOT preserved under mid-block truncation,
        // so H0-vs-H1 refutation MUST run on the complete straight-line segment.
        constexpr size_t kMaxSegmentLen = 48;
        if (seg.size() <= kMaxSegmentLen) {
          if (WindowProvesVolatileBase(seg, 0, seg.size() - 1, base_reg, excluded_bases, facts, mm,
                                       /*require_full_h0_unachievable=*/true)) {
            volatile_bases.insert(base_reg);
          }
        } else if (witness == SelfReloadWitnessKind::kNeedsH0RefutationWithEarlierStore &&
                   WindowProvesVolatileBase(seg, 0, seg.size() - 1, base_reg, excluded_bases, facts,
                                            mm, /*require_full_h0_unachievable=*/false)) {
          volatile_bases.insert(base_reg);
        }
      }
    }
  }
  if (volatile_bases.empty()) {
    return;
  }

  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    for (Stage0PreReorgBlockInsn& item : all_parsed[b]) {
      if (item.is_sequence) {
        if (MarkVolatileMemsOnBaseInExpr(&item.head_pn.pattern, volatile_bases, excluded_bases)) {
          item.mutated = true;
        }
        if (MarkVolatileMemsOnBaseInExpr(&item.slot_pn.pattern, volatile_bases, excluded_bases)) {
          item.mutated = true;
        }
      } else if (MarkVolatileMemsOnBaseInExpr(&item.top_pn.pattern, volatile_bases,
                                              excluded_bases)) {
        item.mutated = true;
      }
    }
    FlushMutatedBlockInsns(all_parsed[b], &cfg->rpo_blocks[b]);
  }
  if (cfg->sideband.epilogue_delay_pattern.has_value() &&
      !cfg->sideband.epilogue_delay_pattern->empty()) {
    auto ep_pn = ParsePatternAndNotes(*cfg->sideband.epilogue_delay_pattern);
    if (ep_pn.ok() &&
        MarkVolatileMemsOnBaseInExpr(&ep_pn->pattern, volatile_bases, excluded_bases)) {
      cfg->sideband.epilogue_delay_pattern = FormatGccPrintRtlPatternAndNotes(
          ep_pn->pattern, ep_pn->reg_notes, ep_pn->bracketed_notes, /*call_fusage=*/{});
    }
  }
}

struct WideSpillSlotDesc {
  int64_t off = 0;
  int64_t sz = 0;
  RtlMachineMode mode = RtlMachineMode::kNone;
  bool from_store = false;
};

bool IsIntegralSpillMode(RtlMachineMode mode) {
  return mode == RtlMachineMode::kQi || mode == RtlMachineMode::kHi ||
         mode == RtlMachineMode::kSi || mode == RtlMachineMode::kDi;
}

std::string FormatSpMemInvisibleInsn(const WideSpillSlotDesc& slot, bool gp64, bool is_clobber) {
  const RtlMachineMode ptr_mode = gp64 ? RtlMachineMode::kDi : RtlMachineMode::kSi;
  RtlExpr sp_reg = RtlExpr::MakeReg(ptr_mode, 29);
  RtlExpr addr = (slot.off == 0) ? std::move(sp_reg)
                                 : RtlExpr::MakeBinary(RtlOp::kPlus, ptr_mode, std::move(sp_reg),
                                                       RtlExpr::MakeConstInt(slot.off));
  RtlExpr mem = RtlExpr::MakeUnary(RtlOp::kMem, slot.mode, std::move(addr));
  if (!is_clobber) {
    return RtlExpr::MakeUse(std::move(mem)).ToGccPrintRtlString();
  }
  RtlPatternAndNotes pn;
  pn.pattern = RtlExpr::MakeClobber(std::move(mem));
  pn.reg_notes.push_back(RtlRegNote{
      .kind = RtlMachineMode::kRegLibcall,
      .list_op = RtlOp::kInsnList,
      .datum = RtlExpr::MakeNil(),
  });
  return pn.ToGccPrintRtlString();
}

struct SubregSpillUseNeed {
  size_t access_idx = 0;
  std::string use_str;
};

struct Sched2SubregSeedInsn {
  int obs_id = -1;
  std::string text;
};

// Builds a canonical pre-`sched2` (`.09.greg`) instruction stream for `blk`
// with each reconstructed `(use (mem:M (+ sp wide_off)))` placed immediately
// before its narrowed big-endian `SUBREG` spill load (`reload1.c:2928-2970`,
// `config/mips/mips.c:4614-4821`).
std::vector<Sched2SubregSeedInsn> BuildSched2ReloadSubregUseSeed(
    size_t b, absl::Span<const Stage0PreReorgExecStep> steps,
    absl::Span<const std::string> obs_insns, const PostReloadFrameSlotClassification& frame_slots,
    absl::Span<const SubregSpillUseNeed> needs, bool gp64, bool has_trailing_seq,
    bool hoist_b0_arg_copy, bool move_tail_const_before_subreg) {
  const size_t n_obs = steps.size();
  std::vector<int> order(n_obs);
  for (size_t i = 0; i < n_obs; ++i) order[i] = static_cast<int>(i);
  auto move_rel = [&](int elem, int anchor, bool after) {
    auto it_e = std::find(order.begin(), order.end(), elem);
    if (it_e == order.end()) return;
    order.erase(it_e);
    auto it_a = std::find(order.begin(), order.end(), anchor);
    order.insert(it_a == order.end() ? order.end() : (after ? it_a + 1 : it_a), elem);
  };

  int prologue_tail = -1;
  if (b == 0 && frame_slots.found_sp_dec && !frame_slots.prologue_save_indices.empty()) {
    int anchor = static_cast<int>(frame_slots.sp_dec_idx);
    std::vector<std::pair<int, size_t>> saves;
    for (size_t ps : frame_slots.prologue_save_indices) {
      if (ps >= n_obs) continue;
      const RtlExpr& p = steps[ps].pn->pattern;
      if (p.IsSet() && p.SetDest().IsHardReg() && p.SetDest().RegNo() == 13) {
        move_rel(static_cast<int>(ps), anchor, /*after=*/true);
        anchor = static_cast<int>(ps);
      } else if (p.IsSet() && p.SetDest().op == RtlOp::kMem && p.SetSrc().IsHardReg()) {
        saves.emplace_back(p.SetSrc().RegNo(), ps);
      }
    }
    std::sort(saves.begin(), saves.end(), [](const auto& a, const auto& c) {
      const bool a_fp = a.first >= 32;
      const bool c_fp = c.first >= 32;
      if (a_fp != c_fp) return !a_fp;
      return a.first != c.first ? a.first > c.first : a.second < c.second;
    });
    for (const auto& [_, ps] : saves) {
      move_rel(static_cast<int>(ps), anchor, /*after=*/true);
      anchor = static_cast<int>(ps);
    }
    prologue_tail = anchor;
  }

  if (hoist_b0_arg_copy && b == 0 && prologue_tail >= 0) {
    absl::btree_set<int> body_written;
    for (size_t i = 0; i < n_obs; ++i) {
      if (i == frame_slots.sp_dec_idx || frame_slots.prologue_save_indices.contains(i)) continue;
      const RtlExpr& p = steps[i].pn->pattern;
      if (ExprHasCall(p) || ExprIsJumpOrReturn(p)) break;
      if (p.IsSet() && p.SetDest().IsHardReg() && !p.SetDest().flags.integrated &&
          p.SetSrc().IsHardReg() && !p.SetSrc().flags.integrated &&
          p.SetDest().RegNo() != p.SetSrc().RegNo()) {
        const int sr = p.SetSrc().RegNo();
        if (((sr >= 4 && sr <= 7) || (sr >= 44 && sr <= 47)) && !body_written.contains(sr)) {
          move_rel(static_cast<int>(i), prologue_tail, /*after=*/true);
          prologue_tail = static_cast<int>(i);
        }
      }
      body_written.insert(steps[i].write_regs.begin(), steps[i].write_regs.end());
    }
  }

  for (size_t i = 0; i < n_obs; ++i) {
    const RtlExpr& sp = steps[i].pn->pattern;
    int64_t off = 0, sz = 0;
    if (!sp.IsSet() || !sp.SetSrc().IsHardReg() || sp.SetSrc().flags.integrated ||
        !stage0_internal::ExtractStage0SpMem(sp.SetDest(), &off, &sz) ||
        !frame_slots.proven_reload_spill_offsets.contains(off) ||
        frame_slots.caller_save_offsets.contains(off)) {
      continue;
    }
    const int src_r = sp.SetSrc().RegNo();
    for (size_t k = i; k-- > 0;) {
      const RtlExpr& kp = steps[k].pn->pattern;
      if (kp.IsSet() && kp.SetDest().IsHardReg() && kp.SetDest().RegNo() == src_r) {
        // Mirrors `reload1.c:5641-6639` (`emit_reload_insns`): if `kp` is a
        // proven spill-slot input-reload load, `steps[i]` is its consumer, not
        // an output reload of `kp`.
        int64_t koff = 0, ksz = 0;
        const bool kp_is_spill_load =
            stage0_internal::ExtractStage0SpMem(kp.SetSrc(), &koff, &ksz) &&
            ResolveProvenBigEndianSpillOffset(koff, ksz, frame_slots.proven_reload_spill_offsets,
                                              gp64)
                .has_value();
        if (!kp.SetSrc().IsReg() && !kp_is_spill_load) {
          move_rel(static_cast<int>(i), static_cast<int>(k), true);
        }
        break;
      }
    }
  }

  absl::btree_map<int, std::vector<std::string>> use_before_obs;
  int first_subreg_consumer = -1;
  for (const SubregSpillUseNeed& need : needs) {
    size_t ai = n_obs;
    for (size_t s = 0; s < n_obs; ++s) {
      if (steps[s].insn_idx == need.access_idx) {
        ai = s;
        break;
      }
    }
    if (ai >= n_obs) continue;
    use_before_obs[static_cast<int>(ai)].push_back(need.use_str);
    const RtlExpr& ap = steps[ai].pn->pattern;
    if (ap.IsSet() && ap.SetDest().IsHardReg() && !ap.SetDest().flags.integrated) {
      const int r = ap.SetDest().RegNo();
      for (size_t k = ai + 1; k < n_obs; ++k) {
        if (steps[k].read_regs.contains(r)) {
          move_rel(static_cast<int>(ai), static_cast<int>(k), /*after=*/false);
          if (first_subreg_consumer < 0) first_subreg_consumer = static_cast<int>(ai);
          break;
        }
      }
    }
  }

  if (move_tail_const_before_subreg && has_trailing_seq && n_obs >= 2 &&
      first_subreg_consumer >= 0) {
    const size_t slot_idx = n_obs - 2;
    const RtlExpr& sp = steps[slot_idx].pn->pattern;
    if (sp.IsSet() && sp.SetDest().IsHardReg() && sp.SetSrc().IsConstInt()) {
      move_rel(static_cast<int>(slot_idx), first_subreg_consumer, /*after=*/false);
    }
  }

  std::vector<Sched2SubregSeedInsn> tagged;
  tagged.reserve(n_obs + needs.size());
  for (int id : order) {
    if (auto uit = use_before_obs.find(id); uit != use_before_obs.end()) {
      for (const std::string& text : uit->second) {
        tagged.push_back(Sched2SubregSeedInsn{.obs_id = -1, .text = text});
      }
    }
    tagged.push_back(
        Sched2SubregSeedInsn{.obs_id = id, .text = obs_insns[static_cast<size_t>(id)]});
  }
  return tagged;
}

absl::btree_set<int> ComputeSched2LiveAtEndForSubregUses(const RtlControlFlowGraph& cfg,
                                                         const RtlBasicBlock& blk) {
  absl::btree_set<int> live_at_end_s2;
  if (blk.successors.empty() && blk.addr_vec_targets.empty()) {
    live_at_end_s2 = {2, 3, 29, 30, 31, 32, 33};
  } else {
    auto add_succ_live = [&](size_t succ) {
      if (auto it = cfg.sideband.basic_block_live_at_start.find(static_cast<int>(succ));
          it != cfg.sideband.basic_block_live_at_start.end()) {
        live_at_end_s2.insert(it->second.begin(), it->second.end());
      }
    };
    for (size_t succ : blk.successors) add_succ_live(succ);
    for (size_t succ : blk.addr_vec_targets) add_succ_live(succ);
  }
  return live_at_end_s2;
}

// Mirrors `sched.c:2223-2261` (`sched_analyze` for non-`const` `CALL_INSN`):
// every non-`const` call flushes pending memory lists (`flush_pending_lists`)
// and clobbers all `call_used_regs`. When whole-block `kSched2` alignment fails
// in Stage 0 only because an unrelated call-delimited segment still has an
// un-hoisted Stage 1 delay slot, align each call-delimited segment that
// contains reconstructed invisible `(use|clobber (mem ...))` markers.
std::optional<std::vector<std::pair<size_t, std::string>>>
FindCallBoundedSched2ReloadSubregUsePlacements(const ParsedSchedRegion& reg,
                                               absl::Span<const Sched2SubregSeedInsn> direct,
                                               absl::Span<const Stage0PreReorgExecStep> steps,
                                               absl::Span<const uint8_t> is_inv, size_t b,
                                               size_t n_obs, size_t seq_orig_idx, size_t need_count,
                                               const RegFacts& facts_s2, const MachineModel& mm,
                                               const absl::btree_set<int>& live_at_end_s2) {
  const size_t n_reg = reg.sched_block.size();
  std::vector<std::pair<size_t, size_t>> segments;
  size_t seg_start = 0;
  for (size_t i = 0; i < n_reg; ++i) {
    const Insn& insn = reg.sched_block[i];
    if (insn.kind == Insn::Kind::kCall && !insn.is_const_call) {
      segments.emplace_back(seg_start, i + 1);
      seg_start = i + 1;
    }
  }
  if (segments.empty()) {
    return std::nullopt;
  }
  if (seg_start < n_reg) {
    segments.emplace_back(seg_start, n_reg);
  }

  std::vector<std::pair<size_t, std::string>> placements;
  for (const auto& [seg_lo, seg_hi] : segments) {
    if (seg_hi <= seg_lo) continue;
    bool has_need = false;
    size_t first_obs_in_seg = n_obs;
    for (size_t i = seg_lo; i < seg_hi; ++i) {
      const Sched2SubregSeedInsn& ti = direct[reg.sched_orig_indices[i]];
      if (ti.obs_id < 0) {
        has_need = true;
      } else if (first_obs_in_seg == n_obs) {
        first_obs_in_seg = static_cast<size_t>(ti.obs_id);
      }
    }
    if (!has_need) continue;

    std::vector<Insn> sub_block;
    sub_block.reserve(seg_hi - seg_lo);
    std::vector<uint8_t> sub_is_inv;
    sub_is_inv.reserve(seg_hi - seg_lo);
    for (size_t i = seg_lo; i < seg_hi; ++i) {
      Insn copy = reg.sched_block[i];
      copy.luid = static_cast<int>(i - seg_lo);
      sub_block.push_back(std::move(copy));
      sub_is_inv.push_back(is_inv[i]);
    }

    absl::btree_set<int> seg_live_end = live_at_end_s2;
    for (size_t i = n_reg; i-- > seg_hi;) {
      const Sched2SubregSeedInsn& ti = direct[reg.sched_orig_indices[i]];
      if (reg.sched_block[i].kind == Insn::Kind::kCall) {
        for (int r = 0; r < kMipsFirstPseudoRegister; ++r) {
          if (mm.CallUsed(r)) seg_live_end.erase(r);
        }
      }
      if (ti.obs_id >= 0) {
        const Stage0PreReorgExecStep& st = steps[static_cast<size_t>(ti.obs_id)];
        for (int d : st.write_regs) seg_live_end.erase(d);
        for (int r : st.read_regs) seg_live_end.insert(r);
      }
    }

    std::vector<int> sub_order;
    if (IsAchievable(sub_block, facts_s2, mm, Phase::kSched2, seg_live_end)) {
      sub_order.resize(sub_block.size());
      for (size_t i = 0; i < sub_order.size(); ++i) sub_order[i] = static_cast<int>(i);
    } else if (const auto perm = detail::AlignInvisibleNoConflictClobbersForSched2(
                   sub_block, sub_is_inv, facts_s2, mm, seg_live_end,
                   /*is_entry_block=*/(b == 0 && seg_lo == 0));
               perm.has_value() && perm->size() == sub_block.size()) {
      sub_order = *perm;
    } else {
      return std::nullopt;
    }

    size_t next_obs = first_obs_in_seg;
    for (int sub_pos : sub_order) {
      const size_t full_pos = seg_lo + static_cast<size_t>(sub_pos);
      const Sched2SubregSeedInsn& ti = direct[reg.sched_orig_indices[full_pos]];
      if (ti.obs_id >= 0) {
        next_obs = std::max(next_obs, static_cast<size_t>(ti.obs_id) + 1);
      } else {
        const size_t next_orig = (next_obs < n_obs) ? steps[next_obs].insn_idx : seq_orig_idx;
        placements.emplace_back(std::min(next_orig, seq_orig_idx), ti.text);
      }
    }
  }
  if (placements.size() == need_count) return placements;
  return std::nullopt;
}

// Finds the exact `.10.sched2` insertion positions (as indices into
// `blk.instructions`, strictly before any trailing delay-slot `sequence`) for
// reconstructed `reload1.c:2928-2933` `(use (mem:M (+ sp wide_off)))` insns
// by simulating forward `sched2` (`Phase::kSched2`) on canonical `.09.greg`
// seeds (`config/mips/mips.c:4614-4821`, `reload1.c:2928-2970`,
// `reorg.c:2800` `fill_simple_delay_slots`).
std::optional<std::vector<std::pair<size_t, std::string>>> FindSched2ReloadSubregUsePlacements(
    const RtlControlFlowGraph& cfg, size_t b, const CompilationProfile& profile,
    const MachineModel& mm, const PostReloadFrameSlotClassification& frame_slots,
    const std::vector<SubregSpillUseNeed>& needs) {
  const RtlBasicBlock& blk = cfg.rpo_blocks[b];
  if (blk.instructions.empty() || needs.empty()) return std::nullopt;
  std::vector<Stage0PreReorgBlockInsn> parsed_insns;
  std::vector<Stage0PreReorgExecStep> steps;
  if (!BuildPreReorgSteps(blk, mm.Target64Bit(), mm.TargetFloat64(), &parsed_insns, &steps)) {
    return std::nullopt;
  }
  const size_t n_obs = steps.size();
  const bool has_trailing_seq = !parsed_insns.empty() && parsed_insns.back().is_sequence;
  const size_t seq_orig_idx =
      has_trailing_seq ? (blk.instructions.size() - 1) : blk.instructions.size();
  std::vector<std::string> obs_insns(n_obs);
  for (size_t i = 0; i < n_obs; ++i) {
    obs_insns[i] =
        FormatGccPrintRtlPatternAndNotes(steps[i].pn->pattern, steps[i].pn->reg_notes,
                                         steps[i].pn->bracketed_notes, steps[i].pn->call_fusage);
  }

  const absl::btree_set<int> live_at_end_s2 = ComputeSched2LiveAtEndForSubregUses(cfg, blk);
  const RegFacts facts_s2 = RegFacts::FromCfg(cfg, profile, Phase::kSched2);

  const bool has_unpacked_slot =
      has_trailing_seq && !parsed_insns.back().seq_slot_wrap.flags.in_struct && n_obs >= 2;
  const int unpacked_slot_id = has_unpacked_slot ? static_cast<int>(n_obs - 2) : -1;
  auto overlaps = [](const absl::btree_set<int>& a, const absl::btree_set<int>& c) {
    return std::any_of(a.begin(), a.end(), [&](int r) { return c.contains(r); });
  };

  for (bool hoist_arg : {true, false}) {
    for (bool move_const : {true, false}) {
      const std::vector<Sched2SubregSeedInsn> seed =
          BuildSched2ReloadSubregUseSeed(b, steps, obs_insns, frame_slots, needs, mm.Target64Bit(),
                                         has_trailing_seq, hoist_arg, move_const);
      RtlBasicBlock cand_blk = blk;
      cand_blk.instructions.clear();
      cand_blk.instructions.reserve(seed.size());
      for (const Sched2SubregSeedInsn& ti : seed) cand_blk.instructions.push_back(ti.text);
      cand_blk.SyncRtlInsnsFromInstructions();
      const ParsedSchedRegion reg = ParseBlockForSchedModel(cand_blk, b, Phase::kSched2);
      if (!reg.valid || reg.has_mid_block_loop_barrier ||
          reg.sched_orig_indices.size() != seed.size()) {
        continue;
      }
      const DepGraph graph = Analyze(reg.sched_block, facts_s2, mm, Phase::kSched2);
      const ScheduleResult sr =
          Schedule(reg.sched_block, graph, facts_s2, mm, Phase::kSched2, live_at_end_s2);
      if (sr.order.size() != seed.size()) continue;

      size_t expected_obs = 0;
      bool saw_slot_early = false;
      bool matches_obs = true;
      std::vector<std::pair<size_t, std::string>> placements;
      for (int pos : sr.order) {
        const Sched2SubregSeedInsn& ti = seed[reg.sched_orig_indices[static_cast<size_t>(pos)]];
        if (ti.obs_id >= 0) {
          if (has_unpacked_slot && ti.obs_id == unpacked_slot_id &&
              static_cast<size_t>(ti.obs_id) != expected_obs) {
            saw_slot_early = true;
            continue;
          }
          if (saw_slot_early && expected_obs == static_cast<size_t>(unpacked_slot_id)) {
            ++expected_obs;
          }
          if (static_cast<size_t>(ti.obs_id) != expected_obs) {
            matches_obs = false;
            break;
          }
          if (saw_slot_early && expected_obs < static_cast<size_t>(unpacked_slot_id)) {
            const Stage0PreReorgExecStep& s_slot = steps[static_cast<size_t>(unpacked_slot_id)];
            const Stage0PreReorgExecStep& s_mid = steps[expected_obs];
            if (s_slot.reads_mem || s_slot.writes_mem || s_slot.has_side_effects ||
                overlaps(s_slot.write_regs, s_mid.read_regs) ||
                overlaps(s_slot.write_regs, s_mid.write_regs) ||
                overlaps(s_slot.read_regs, s_mid.write_regs)) {
              matches_obs = false;
              break;
            }
          }
          ++expected_obs;
        } else {
          const size_t next_orig =
              (expected_obs < n_obs) ? steps[expected_obs].insn_idx : seq_orig_idx;
          placements.emplace_back(std::min(next_orig, seq_orig_idx), ti.text);
        }
      }
      if (saw_slot_early && expected_obs == static_cast<size_t>(unpacked_slot_id)) ++expected_obs;
      if (matches_obs && expected_obs == n_obs && placements.size() == needs.size()) {
        return placements;
      }
    }
  }

  // Fallback for large/multi-call `sched2` blocks where simple `.09.greg`
  // seeds cannot reproduce the whole-block schedule: splice reconstructed
  // invisible `(clobber (mem ...))` / `(use (mem ...))` insns into the
  // unpacked pre-reorg stream and align them via
  // `AlignInvisibleNoConflictClobbersForSched2`.
  absl::btree_map<size_t, std::vector<std::string>> extra_before;
  for (const SubregSpillUseNeed& need : needs) {
    for (size_t s = 0; s < n_obs; ++s) {
      if (steps[s].insn_idx == need.access_idx) {
        extra_before[s].push_back(need.use_str);
        break;
      }
    }
  }
  std::vector<Sched2SubregSeedInsn> direct;
  direct.reserve(n_obs + needs.size());
  for (size_t s = 0; s < n_obs; ++s) {
    if (auto it = extra_before.find(s); it != extra_before.end()) {
      for (const std::string& t : it->second) {
        direct.push_back(Sched2SubregSeedInsn{.obs_id = -1, .text = t});
      }
    }
    direct.push_back(Sched2SubregSeedInsn{.obs_id = static_cast<int>(s), .text = obs_insns[s]});
  }
  RtlBasicBlock cand_blk = blk;
  cand_blk.instructions.clear();
  cand_blk.instructions.reserve(direct.size());
  for (const Sched2SubregSeedInsn& ti : direct) cand_blk.instructions.push_back(ti.text);
  cand_blk.SyncRtlInsnsFromInstructions();
  const ParsedSchedRegion reg = ParseBlockForSchedModel(cand_blk, b, Phase::kSched2);
  if (!reg.valid || reg.has_mid_block_loop_barrier ||
      reg.sched_orig_indices.size() != direct.size()) {
    return std::nullopt;
  }
  std::vector<uint8_t> is_inv(reg.sched_block.size(), 0);
  for (size_t s = 0; s < reg.sched_block.size(); ++s) {
    const Sched2SubregSeedInsn& ti = direct[reg.sched_orig_indices[s]];
    if (ti.obs_id < 0) {
      is_inv[s] = 1;
    } else {
      const RtlPatternAndNotes& pn = reg.sched_block[s].pn;
      if (pn.pattern.op == RtlOp::kClobber && pn.pattern.children.size() == 1 &&
          pn.pattern.children[0].IsHardReg() &&
          pn.pattern.children[0].mode == RtlMachineMode::kDi &&
          std::any_of(pn.reg_notes.begin(), pn.reg_notes.end(),
                      [](const RtlRegNote& n) { return n.kind == RtlMachineMode::kRegLibcall; })) {
        is_inv[s] = 1;
      }
    }
  }
  std::vector<int> aligned_order;
  if (IsAchievable(reg.sched_block, facts_s2, mm, Phase::kSched2, live_at_end_s2)) {
    aligned_order.resize(reg.sched_block.size());
    for (size_t s = 0; s < aligned_order.size(); ++s) aligned_order[s] = static_cast<int>(s);
  } else if (const auto perm = detail::AlignInvisibleNoConflictClobbersForSched2(
                 reg.sched_block, is_inv, facts_s2, mm, live_at_end_s2,
                 /*is_entry_block=*/(b == 0));
             perm.has_value() && perm->size() == reg.sched_block.size()) {
    aligned_order = *perm;
  } else {
    return FindCallBoundedSched2ReloadSubregUsePlacements(reg, direct, steps, is_inv, b, n_obs,
                                                          seq_orig_idx, needs.size(), facts_s2, mm,
                                                          live_at_end_s2);
  }
  std::vector<std::pair<size_t, std::string>> placements;
  size_t next_obs = 0;
  for (int pos : aligned_order) {
    const Sched2SubregSeedInsn& ti = direct[reg.sched_orig_indices[static_cast<size_t>(pos)]];
    if (ti.obs_id >= 0) {
      next_obs = std::max(next_obs, static_cast<size_t>(ti.obs_id) + 1);
    } else {
      const size_t next_orig = (next_obs < n_obs) ? steps[next_obs].insn_idx : seq_orig_idx;
      placements.emplace_back(std::min(next_orig, seq_orig_idx), ti.text);
    }
  }
  if (placements.size() == needs.size()) return placements;
  return std::nullopt;
}

struct InheritedSubregSpillReg {
  WideSpillSlotDesc wide;
  bool consumed_once = false;
};

void CollectOrderedReadHardRegsForSubregUse(const RtlExpr& expr, std::vector<int>* out_hrs) {
  switch (expr.op) {
    case RtlOp::kReg: {
      if (expr.IsHardReg() && !expr.IsArgPointerReg()) {
        out_hrs->push_back(expr.RegNo());
      }
      return;
    }
    case RtlOp::kSet: {
      if (expr.children.size() == 2) {
        const RtlExpr& dst = expr.SetDest();
        if (dst.op == RtlOp::kMem && !dst.children.empty()) {
          CollectOrderedReadHardRegsForSubregUse(dst.children[0], out_hrs);
        } else if (dst.op == RtlOp::kSubreg && !dst.children.empty() &&
                   dst.children[0].op == RtlOp::kMem && !dst.children[0].children.empty()) {
          CollectOrderedReadHardRegsForSubregUse(dst.children[0].children[0], out_hrs);
        } else if (dst.op == RtlOp::kZeroExtract || dst.op == RtlOp::kSignExtract ||
                   dst.op == RtlOp::kStrictLowPart) {
          CollectOrderedReadHardRegsForSubregUse(dst, out_hrs);
        }
        CollectOrderedReadHardRegsForSubregUse(expr.SetSrc(), out_hrs);
      }
      return;
    }
    case RtlOp::kClobber:
      return;
    default:
      break;
  }
  for (const RtlExpr& ch : expr.children) {
    CollectOrderedReadHardRegsForSubregUse(ch, out_hrs);
  }
}

void EraseWrittenRegsFromInheritedSubregMap(
    const RtlExpr& pat, bool gp64, bool fp64,
    const absl::btree_set<int64_t>& effective_spill_offsets,
    absl::btree_map<int, InheritedSubregSpillReg>* inherited) {
  if (pat.IsParallel()) {
    for (const RtlExpr& ch : pat.children) {
      EraseWrittenRegsFromInheritedSubregMap(ch, gp64, fp64, effective_spill_offsets, inherited);
    }
    return;
  }
  const RtlExpr* dst = nullptr;
  if (pat.IsSet()) {
    dst = &pat.SetDest();
  } else if (pat.op == RtlOp::kClobber && !pat.children.empty()) {
    dst = &pat.children[0];
  } else {
    return;
  }
  if (dst->IsHardReg() && !dst->IsArgPointerReg()) {
    const int r = dst->RegNo();
    const int nregs = std::max(1, StackSlotHardRegNregs(r, dst->mode, gp64, fp64));
    for (int k = 0; k < nregs; ++k) {
      inherited->erase(r + k);
    }
  } else if (dst->op == RtlOp::kSubreg && !dst->children.empty() && dst->children[0].IsHardReg()) {
    const int r = dst->children[0].RegNo() + std::max(0, static_cast<int>(dst->int_val));
    const int nregs = std::max(1, StackSlotHardRegNregs(r, dst->mode, gp64, fp64));
    for (int k = 0; k < nregs; ++k) {
      inherited->erase(r + k);
    }
  } else if (dst->op == RtlOp::kMem) {
    int64_t woff = 0, wsz = 0;
    if (stage0_internal::ExtractStage0SpMem(*dst, &woff, &wsz)) {
      if (const std::optional<int64_t> wide_w =
              ResolveProvenBigEndianSpillOffset(woff, wsz, effective_spill_offsets, gp64);
          wide_w.has_value()) {
        for (auto it = inherited->begin(); it != inherited->end();) {
          if (it->second.wide.off == *wide_w) {
            it = inherited->erase(it);
          } else {
            ++it;
          }
        }
      }
    }
  }
}

bool ExprHasVolatileSideEffectForSpillRetval(const RtlExpr& expr) {
  if ((expr.IsMem() || expr.op == RtlOp::kAsmOperands) && expr.flags.volatil) {
    return true;
  }
  if (expr.op == RtlOp::kUnspecVolatile) {
    return true;
  }
  for (const RtlExpr& ch : expr.children) {
    if (ExprHasVolatileSideEffectForSpillRetval(ch)) {
      return true;
    }
  }
  return false;
}

// Mirrors `optabs.c:2507-2524` (`emit_no_conflict_block`), `expr.c:940-985`
// (`convert_move`), `reload1.c:6237-6315`, and `flow.c:957-969`: when a spilled
// `!gp64` `DImode` `no_conflict` block closes with a reload load-then-store
// pair `(set (reg:DI T) (mem:DI [sp+off]))` -> `(set (mem:DI [sp+off]) (reg:DI T))`
// (lowered from `(set (reg:DI p) (reg:DI p)) (REG_RETVAL (REG_EQUAL ...))`),
// restore `REG_RETVAL` + `REG_EQUAL` onto the load instruction.
bool TryAttachStage0SpilledNoConflictDiRetvalNotes(
    const std::vector<std::optional<RtlPatternAndNotes>>& pns,
    const absl::btree_set<int64_t>& effective_spill_offsets, const WideSpillSlotDesc& wide,
    size_t w0_wr, size_t w1_wr, size_t full_rd, size_t full_wr, bool gp64, bool fp64,
    RtlPatternAndNotes* full_rd_pn) {
  if (full_rd_pn == nullptr || full_rd >= full_wr || full_wr >= pns.size() ||
      !pns[full_wr].has_value() || !full_rd_pn->pattern.IsSet() ||
      !full_rd_pn->pattern.SetDest().IsHardReg() ||
      full_rd_pn->pattern.SetDest().IsArgPointerReg() ||
      full_rd_pn->pattern.SetDest().mode != RtlMachineMode::kDi) {
    return false;
  }
  for (const RtlRegNote& n : full_rd_pn->reg_notes) {
    if (n.kind == RtlMachineMode::kRegRetval || n.kind == RtlMachineMode::kRegEqual ||
        n.kind == RtlMachineMode::kRegEquiv) {
      return false;
    }
  }
  int64_t rd_off = 0, rd_sz = 0;
  if (!stage0_internal::ExtractStage0SpMem(full_rd_pn->pattern.SetSrc(), &rd_off, &rd_sz) ||
      rd_off != wide.off || rd_sz != 8) {
    return false;
  }
  const int tmp_hr = full_rd_pn->pattern.SetDest().RegNo();
  const RtlExpr& wr_pat = pns[full_wr]->pattern;
  int64_t wr_off = 0, wr_sz = 0;
  if (!wr_pat.IsSet() || !stage0_internal::ExtractStage0SpMem(wr_pat.SetDest(), &wr_off, &wr_sz) ||
      wr_off != wide.off || wr_sz != 8 || !wr_pat.SetSrc().IsHardReg() ||
      wr_pat.SetSrc().mode != RtlMachineMode::kDi || wr_pat.SetSrc().RegNo() != tmp_hr) {
    return false;
  }
  for (size_t k = full_rd + 1; k < full_wr; ++k) {
    if (!pns[k].has_value()) continue;
    const RtlExpr& kp = pns[k]->pattern;
    if (kp.op == RtlOp::kNote || kp.op == RtlOp::kUse) continue;
    if (ExprHasCall(kp) || ExprIsJumpOrReturn(kp) || kp.op == RtlOp::kSequence) {
      return false;
    }
    if (kp.IsSet() || kp.op == RtlOp::kClobber) {
      const RtlExpr& dst = kp.IsSet() ? kp.SetDest() : kp.children[0];
      if (dst.IsHardReg() && !dst.IsArgPointerReg()) {
        const int r = dst.RegNo();
        const int nr = std::max(1, StackSlotHardRegNregs(r, dst.mode, gp64, fp64));
        const int tmp_nr =
            std::max(1, StackSlotHardRegNregs(tmp_hr, RtlMachineMode::kDi, gp64, fp64));
        if (r < tmp_hr + tmp_nr && tmp_hr < r + nr) return false;
      }
      int64_t ko = 0, ks = 0;
      if (stage0_internal::ExtractStage0SpMem(dst, &ko, &ks) && ko < wide.off + 8 &&
          wide.off < ko + ks) {
        return false;
      }
    }
  }

  auto resolve_subword_val = [&](size_t wr_idx, bool is_word0) -> std::optional<RtlExpr> {
    if (wr_idx >= pns.size() || !pns[wr_idx].has_value()) return std::nullopt;
    RtlPatternAndNotes wr_pn = *pns[wr_idx];
    if (wr_pn.pattern.op == RtlOp::kSequence && wr_pn.pattern.children.size() == 2) {
      auto spn = RtlPatternAndNotes::FromSequenceSubInsn(wr_pn.pattern.children[1]);
      if (!spn.ok()) return std::nullopt;
      wr_pn = std::move(*spn);
    }
    if (!wr_pn.pattern.IsSet()) return std::nullopt;
    const RtlExpr& rhs = wr_pn.pattern.SetSrc();
    if (rhs.IsConstInt()) return rhs;
    if (!rhs.IsHardReg() || rhs.IsArgPointerReg() || rhs.mode != RtlMachineMode::kSi) {
      return std::nullopt;
    }
    const int r = rhs.RegNo();
    auto writes_reg = [&](const RtlExpr& pat) {
      bool writes = false;
      auto check_dst = [&](const RtlExpr& dst) {
        if (dst.IsHardReg() && !dst.IsArgPointerReg()) {
          const int dr = dst.RegNo();
          const int dnr = std::max(1, StackSlotHardRegNregs(dr, dst.mode, gp64, fp64));
          if (r >= dr && r < dr + dnr) writes = true;
        }
      };
      if (pat.IsSet()) {
        check_dst(pat.SetDest());
      } else if (pat.op == RtlOp::kClobber && !pat.children.empty()) {
        check_dst(pat.children[0]);
      } else if (pat.op == RtlOp::kParallel) {
        for (const RtlExpr& ch : pat.children) {
          if (ch.IsSet()) {
            check_dst(ch.SetDest());
          } else if (ch.op == RtlOp::kClobber && !ch.children.empty()) {
            check_dst(ch.children[0]);
          }
        }
      }
      return writes;
    };
    for (size_t j = wr_idx; j-- > 0;) {
      if (!pns[j].has_value()) continue;
      const RtlExpr& jp = pns[j]->pattern;
      if (jp.op == RtlOp::kNote || jp.op == RtlOp::kUse) continue;
      if (ExprHasCall(jp) || ExprIsJumpOrReturn(jp) || jp.op == RtlOp::kSequence) break;
      if (jp.IsSet() && jp.SetDest().IsHardReg() && !jp.SetDest().IsArgPointerReg() &&
          jp.SetDest().RegNo() == r && jp.SetDest().mode == RtlMachineMode::kSi) {
        const RtlExpr& def_src = jp.SetSrc();
        if (is_word0) {
          return def_src;
        }
        int64_t so = 0, ss = 0;
        if (stage0_internal::ExtractStage0SpMem(def_src, &so, &ss) && ss == 4 &&
            effective_spill_offsets.contains(so) && !def_src.flags.volatil) {
          return def_src;
        }
        if (def_src.IsConstInt() || (!def_src.IsReg() && def_src.mode == RtlMachineMode::kSi &&
                                     !ExprHasVolatileSideEffectForSpillRetval(def_src))) {
          bool read_after = false;
          for (size_t f = wr_idx + 1; f < pns.size(); ++f) {
            if (!pns[f].has_value()) continue;
            const RtlExpr& fp = pns[f]->pattern;
            if (fp.op == RtlOp::kNote) continue;
            if (ExprHasCall(fp) || ExprIsJumpOrReturn(fp) || fp.op == RtlOp::kSequence) break;
            if (writes_reg(fp) && !(fp.IsSet() && fp.SetSrc().ContainsReg(r))) {
              break;
            }
            if (fp.ContainsReg(r)) {
              read_after = true;
              break;
            }
          }
          if (!read_after) return def_src;
        }
        break;
      }
      if (writes_reg(jp)) break;
    }
    return rhs;
  };

  const std::optional<RtlExpr> w1_val = resolve_subword_val(w1_wr, /*is_word0=*/false);
  const std::optional<RtlExpr> w0_val = resolve_subword_val(w0_wr, /*is_word0=*/true);
  if (!w1_val.has_value() || !w0_val.has_value()) {
    return false;
  }
  const bool w1_is_simple_operand =
      (w1_val->IsReg() && w1_val->mode == RtlMachineMode::kSi) ||
      (w1_val->IsMem() && w1_val->mode == RtlMachineMode::kSi && !w1_val->flags.volatil);
  std::optional<RtlExpr> reg_equal;
  if (w0_val->IsConstInt() && w0_val->int_val == 0) {
    if (w1_val->op == RtlOp::kZeroExtend && w1_val->children.size() == 1 &&
        !ExprHasVolatileSideEffectForSpillRetval(w1_val->children[0])) {
      reg_equal = RtlExpr::MakeUnary(RtlOp::kZeroExtend, RtlMachineMode::kDi, w1_val->children[0]);
    } else if (w1_val->op == RtlOp::kAnd && w1_val->children.size() == 2 &&
               w1_val->children[0].IsReg() && w1_val->children[0].mode == RtlMachineMode::kSi &&
               w1_val->children[1].IsConstInt() &&
               (w1_val->children[1].int_val == 255 || w1_val->children[1].int_val == 65535)) {
      const RtlMachineMode sub_mode =
          (w1_val->children[1].int_val == 255) ? RtlMachineMode::kQi : RtlMachineMode::kHi;
      reg_equal = RtlExpr::MakeUnary(RtlOp::kZeroExtend, RtlMachineMode::kDi,
                                     RtlExpr::MakeSubreg(sub_mode, w1_val->children[0], 0));
    } else if (w1_is_simple_operand) {
      reg_equal = RtlExpr::MakeUnary(RtlOp::kZeroExtend, RtlMachineMode::kDi, *w1_val);
    }
  } else {
    const bool w0_is_sign_fill =
        w0_val->op == RtlOp::kAshiftrt && w0_val->children.size() == 2 &&
        w0_val->children[0].IsReg() && w0_val->children[0].mode == RtlMachineMode::kSi &&
        w0_val->children[1].IsConstInt() && w0_val->children[1].int_val == 31;
    if (w0_is_sign_fill) {
      if (w1_val->op == RtlOp::kAshiftrt && w1_val->children.size() == 2 &&
          w1_val->children[0].IsReg() && w1_val->children[0].mode == RtlMachineMode::kSi &&
          w1_val->children[1].IsConstInt() &&
          (w1_val->children[1].int_val == 16 || w1_val->children[1].int_val == 24)) {
        const RtlMachineMode sub_mode =
            (w1_val->children[1].int_val == 16) ? RtlMachineMode::kHi : RtlMachineMode::kQi;
        reg_equal = RtlExpr::MakeUnary(RtlOp::kSignExtend, RtlMachineMode::kDi,
                                       RtlExpr::MakeSubreg(sub_mode, w1_val->children[0], 0));
      } else if (w1_is_simple_operand) {
        reg_equal = RtlExpr::MakeUnary(RtlOp::kSignExtend, RtlMachineMode::kDi, *w1_val);
      }
    }
  }
  if (!reg_equal.has_value()) {
    return false;
  }
  full_rd_pn->reg_notes.push_back(RtlRegNote{
      .kind = RtlMachineMode::kRegRetval,
      .list_op = RtlOp::kInsnList,
      .datum = RtlExpr::MakeNil(),
  });
  full_rd_pn->reg_notes.push_back(RtlRegNote{
      .kind = RtlMachineMode::kRegEqual,
      .list_op = RtlOp::kExprList,
      .datum = std::move(*reg_equal),
  });
  return true;
}

}  // namespace

void ReconstructStage0ReloadSubregSpillMemUses(RtlControlFlowGraph* cfg,
                                               const CompilationProfile& profile) {
  if (cfg == nullptr || cfg->rpo_blocks.empty() || profile.optimize_level <= 0 ||
      cfg->sideband.frame_pointer_needed) {
    return;
  }
  const ParsedCompilerFlags flags = ParseProfileFlags(profile);
  const MachineModel mm = MachineModel::FromProfile(profile);
  const bool gp64 = mm.Target64Bit();
  const bool fp64 = mm.TargetFloat64();
  const PostReloadFrameSlotClassification frame_slots =
      ClassifyStage0FrameSlotsForAttribution(*cfg, gp64, fp64, flags.opt_level > 0);
  absl::btree_set<int64_t> effective_spill_offsets = frame_slots.proven_reload_spill_offsets;
  if (flags.opt_level > 0) {
    std::vector<stage0_internal::Stage0BlockParsed> bp;
    stage0_internal::ParseStage0Blocks(*cfg, &bp);
    const HardRegDataflowResult df = RunHardRegDataflow(*cfg, &profile);
    const PostReloadFrameSlotClassification full_slots =
        stage0_internal::ClassifyStage0FrameSlots(*cfg, df, bp, /*allow_write_only=*/true);
    const stage0_internal::Stage0MemEquivLayout mem_layout =
        stage0_internal::ComputeStage0MemEquivLayout(
            *cfg, df, flags, bp, full_slots.found_sp_dec, full_slots.sp_dec_idx,
            full_slots.prologue_save_indices, full_slots.caller_save_offsets,
            full_slots.proven_reload_spill_offsets);
    if (!mem_layout.frame_pointer_needed && mem_layout.elim_to_reg == 29) {
      effective_spill_offsets.insert(mem_layout.spilled_incoming_arg_offsets.begin(),
                                     mem_layout.spilled_incoming_arg_offsets.end());
    }
  }
  if (effective_spill_offsets.empty()) return;

  auto is_scalar_spill_mode = [](RtlMachineMode m) {
    return IsIntegralSpillMode(m) || m == RtlMachineMode::kSf || m == RtlMachineMode::kDf;
  };
  absl::btree_map<int64_t, WideSpillSlotDesc> bucket_to_wide;
  for (const RtlBasicBlock& blk : cfg->rpo_blocks) {
    for (const std::string& s : blk.instructions) {
      auto pn = ParsePatternAndNotes(s);
      if (!pn.ok()) continue;
      pn->pattern.Visit([&](const RtlExpr& n) {
        int64_t off = 0, sz = 0;
        if (!stage0_internal::ExtractStage0SpMem(n, &off, &sz) ||
            !effective_spill_offsets.contains(off) ||
            frame_slots.caller_save_offsets.contains(off) || !is_scalar_spill_mode(n.mode) ||
            (sz != 2 && sz != 4 && sz != 8)) {
          return;
        }
        const bool is_store = pn->pattern.IsSet() && &pn->pattern.SetDest() == &n;
        const int64_t bk = (off / 8) * 8;
        auto it = bucket_to_wide.find(bk);
        if (it == bucket_to_wide.end() || sz > it->second.sz ||
            (sz == it->second.sz && off == it->second.off && is_store && !it->second.from_store)) {
          bucket_to_wide[bk] =
              WideSpillSlotDesc{.off = off, .sz = sz, .mode = n.mode, .from_store = is_store};
        }
      });
    }
  }
  if (bucket_to_wide.empty()) return;

  const size_t nb = cfg->rpo_blocks.size();
  std::vector<std::vector<size_t>> preds(nb);
  for (size_t src_b = 0; src_b < nb; ++src_b) {
    stage0_internal::ForEachStage0CfgSucc(cfg->rpo_blocks[src_b], nb, [&](size_t succ) {
      if (std::find(preds[succ].begin(), preds[succ].end(), src_b) == preds[succ].end()) {
        preds[succ].push_back(src_b);
      }
    });
  }
  absl::btree_map<int, InheritedSubregSpillReg> inherited_by_hr;

  for (size_t b = 0; b < nb; ++b) {
    RtlBasicBlock& blk = cfg->rpo_blocks[b];
    if (b == 0 || blk.has_label || preds[b].size() != 1 || preds[b][0] != b - 1) {
      inherited_by_hr.clear();
    }
    std::vector<std::optional<RtlPatternAndNotes>> pns(blk.instructions.size());
    absl::btree_map<int64_t, int> existing_use_counts;
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      if (auto pn = ParsePatternAndNotes(blk.instructions[i]); pn.ok()) {
        pns[i] = std::move(*pn);
        if (pns[i]->pattern.op == RtlOp::kUse && pns[i]->pattern.children.size() == 1) {
          int64_t off = 0, sz = 0;
          if (stage0_internal::ExtractStage0SpMem(pns[i]->pattern.children[0], &off, &sz)) {
            ++existing_use_counts[off];
          }
        }
      }
    }

    std::vector<SubregSpillUseNeed> needs;
    for (size_t i = 0; i < pns.size(); ++i) {
      if (!pns[i].has_value() || pns[i]->pattern.op == RtlOp::kUse ||
          pns[i]->pattern.op == RtlOp::kNote) {
        continue;
      }
      std::optional<SubregSpillUseNeed> found;
      std::optional<std::pair<int, WideSpillSlotDesc>> loaded_subreg_hr;
      pns[i]->pattern.Visit([&](const RtlExpr& n) {
        if (found.has_value()) return;
        int64_t sub_off = 0, sub_sz = 0;
        if (!stage0_internal::ExtractStage0SpMem(n, &sub_off, &sub_sz) || sub_off < 0 ||
            !is_scalar_spill_mode(n.mode)) {
          return;
        }
        const auto wit = bucket_to_wide.find((sub_off / 8) * 8);
        if (wit == bucket_to_wide.end()) {
          return;
        }
        const bool is_subreg_off = IsValidBigEndianReloadSubregOffset(
            wit->second.off, wit->second.sz, sub_off, sub_sz, gp64);
        const bool is_mode_pun = (sub_off == wit->second.off && sub_sz == wit->second.sz &&
                                  IsSameSizeScalarGpFpModePun(wit->second.mode, n.mode));
        if (!is_subreg_off && !is_mode_pun) {
          return;
        }
        if (pns[i]->pattern.IsSet() && &pns[i]->pattern.SetSrc() == &n &&
            pns[i]->pattern.SetDest().IsHardReg() && !pns[i]->pattern.SetDest().flags.integrated &&
            StackSlotHardRegNregs(pns[i]->pattern.SetDest().RegNo(), pns[i]->pattern.SetDest().mode,
                                  gp64, fp64) == 1) {
          loaded_subreg_hr = std::make_pair(pns[i]->pattern.SetDest().RegNo(), wit->second);
        }
        if (existing_use_counts[wit->second.off] > 0) {
          --existing_use_counts[wit->second.off];
          return;
        }
        found = SubregSpillUseNeed{
            .access_idx = i,
            .use_str = FormatSpMemInvisibleInsn(wit->second, gp64, /*is_clobber=*/false),
        };
      });
      if (found.has_value()) needs.push_back(std::move(*found));

      if (!flags.RunsSched2()) {
        // Mirrors `reload1.c:2928-2934` (`eliminate_regs`) +
        // `reload1.c:3932-3940` (`reload_as_needed`): reload inheritance stays
        // active across conditional jumps into unlabeled fallthrough blocks, so
        // an inherited consumer of a subreg spill load still emits its
        // `(use (mem:M [sp+wide_off]))` in RTL operand order without re-loading
        // from stack.
        const RtlExpr& ipat = pns[i]->pattern;
        auto emit_inherited_reads = [&](const RtlExpr& read_pat) {
          if (inherited_by_hr.empty()) return;
          std::vector<int> read_hrs;
          CollectOrderedReadHardRegsForSubregUse(read_pat, &read_hrs);
          absl::btree_set<int64_t> emitted_offs;
          absl::btree_set<int> touched_hrs;
          for (int hr : read_hrs) {
            const auto it = inherited_by_hr.find(hr);
            if (it == inherited_by_hr.end()) continue;
            touched_hrs.insert(hr);
            if (it->second.consumed_once && !emitted_offs.contains(it->second.wide.off)) {
              emitted_offs.insert(it->second.wide.off);
              if (existing_use_counts[it->second.wide.off] > 0) {
                --existing_use_counts[it->second.wide.off];
              } else {
                needs.push_back(SubregSpillUseNeed{
                    .access_idx = i,
                    .use_str =
                        FormatSpMemInvisibleInsn(it->second.wide, gp64, /*is_clobber=*/false),
                });
              }
            }
          }
          for (int hr : touched_hrs) {
            inherited_by_hr[hr].consumed_once = true;
          }
        };
        if (ipat.op == RtlOp::kSequence && ipat.children.size() == 2) {
          if (ipat.children[0].op == RtlOp::kCallInsn) {
            inherited_by_hr.clear();
          } else {
            auto hpn = RtlPatternAndNotes::FromSequenceSubInsn(ipat.children[0]);
            auto spn = RtlPatternAndNotes::FromSequenceSubInsn(ipat.children[1]);
            const bool is_cond_jump =
                hpn.ok() && hpn->pattern.IsSet() && hpn->pattern.SetSrc().op == RtlOp::kIfThenElse;
            if (hpn.ok() && !found.has_value()) {
              emit_inherited_reads(hpn->pattern);
            }
            if (!is_cond_jump) {
              inherited_by_hr.clear();
            } else if (spn.ok() &&
                       !(ipat.children[0].flags.unchanging && ipat.children[1].flags.in_struct)) {
              EraseWrittenRegsFromInheritedSubregMap(spn->pattern, gp64, fp64,
                                                     effective_spill_offsets, &inherited_by_hr);
            }
          }
        } else {
          if (!found.has_value()) {
            emit_inherited_reads(ipat);
          }
          const bool is_uncond_jump_or_ret =
              ExprIsJumpOrReturn(ipat) && !(ipat.IsSet() && ipat.SetSrc().op == RtlOp::kIfThenElse);
          if (ExprHasCall(ipat) || is_uncond_jump_or_ret) {
            inherited_by_hr.clear();
          } else {
            EraseWrittenRegsFromInheritedSubregMap(ipat, gp64, fp64, effective_spill_offsets,
                                                   &inherited_by_hr);
            if (loaded_subreg_hr.has_value()) {
              inherited_by_hr[loaded_subreg_hr->first] =
                  InheritedSubregSpillReg{.wide = loaded_subreg_hr->second, .consumed_once = false};
            }
          }
        }
      }
    }
    // Mirrors `optabs.c:2429-2526` (`emit_no_conflict_block`) +
    // `final.c:1548-1550`: when a spilled `!gp64` `DImode` pseudo is first
    // initialized via both big-endian `SImode` subword stores (`wide_off + 4`
    // and `wide_off`) before any full `DImode` write and then read in `DImode`,
    // restore its leading `(clobber (mem:DI [sp+wide_off]))` so `flow` kills
    // the pseudo before its partial `SUBREG` writes.
    if (!gp64) {
      std::vector<SubregSpillUseNeed> clobber_needs;
      for (const auto& entry : bucket_to_wide) {
        const int64_t bk = entry.first;
        const auto& wide = entry.second;
        if (wide.mode != RtlMachineMode::kDi || wide.sz != 8 || wide.off != bk ||
            !frame_slots.proven_reload_spill_offsets.contains(wide.off)) {
          continue;
        }
        bool has_clobber = false;
        size_t full_wr = pns.size();
        size_t w0_wr = pns.size();
        size_t w1_wr = pns.size();
        size_t full_rd = pns.size();
        auto scan_pat = [&](size_t i, const RtlExpr& pat) {
          int64_t off = 0, sz = 0;
          if (pat.op == RtlOp::kClobber && pat.children.size() == 1 &&
              stage0_internal::ExtractStage0SpMem(pat.children[0], &off, &sz) && off == wide.off &&
              sz == 8) {
            has_clobber = true;
            return;
          }
          if (!pat.IsSet()) return;
          if (stage0_internal::ExtractStage0SpMem(pat.SetDest(), &off, &sz)) {
            if (off == wide.off && sz == 8) full_wr = std::min(full_wr, i);
            if (off == wide.off && sz == 4) w0_wr = std::min(w0_wr, i);
            if (off == wide.off + 4 && sz == 4) w1_wr = std::min(w1_wr, i);
          }
          if (stage0_internal::ExtractStage0SpMem(pat.SetSrc(), &off, &sz) && off == wide.off &&
              sz == 8) {
            full_rd = std::min(full_rd, i);
          }
        };
        for (size_t i = 0; i < pns.size() && !has_clobber; ++i) {
          if (!pns[i].has_value()) continue;
          if (pns[i]->pattern.op == RtlOp::kSequence && pns[i]->pattern.children.size() == 2) {
            if (auto spn = RtlPatternAndNotes::FromSequenceSubInsn(pns[i]->pattern.children[1]);
                spn.ok()) {
              scan_pat(i, spn->pattern);
            }
          } else {
            scan_pat(i, pns[i]->pattern);
          }
        }
        const size_t first_sub_wr = std::min(w0_wr, w1_wr);
        const size_t last_sub_wr = std::max(w0_wr, w1_wr);
        if (!has_clobber && last_sub_wr < full_rd && full_rd < pns.size() &&
            last_sub_wr < full_wr) {
          clobber_needs.push_back(SubregSpillUseNeed{
              .access_idx = first_sub_wr,
              .use_str = FormatSpMemInvisibleInsn(wide, gp64, /*is_clobber=*/true),
          });
          if (full_rd < full_wr && pns[full_rd].has_value() &&
              TryAttachStage0SpilledNoConflictDiRetvalNotes(pns, effective_spill_offsets, wide,
                                                            w0_wr, w1_wr, full_rd, full_wr, gp64,
                                                            fp64, &(*pns[full_rd]))) {
            blk.instructions[full_rd] = pns[full_rd]->ToGccPrintRtlString();
            if (full_rd < blk.rtl_insns.size()) {
              blk.rtl_insns[full_rd].canonical_pattern = blk.instructions[full_rd];
            }
          }
        }
      }
      if (!clobber_needs.empty()) {
        clobber_needs.insert(clobber_needs.end(), needs.begin(), needs.end());
        std::stable_sort(clobber_needs.begin(), clobber_needs.end(),
                         [](const SubregSpillUseNeed& a, const SubregSpillUseNeed& c) {
                           return a.access_idx < c.access_idx;
                         });
        needs = std::move(clobber_needs);
      }
    }
    if (needs.empty()) continue;

    if (!flags.RunsSched2()) {
      // Mirrors `reload1.c:2928-2934` (`eliminate_regs`) + `reload1.c:5641-6150`
      // (`emit_reload_insns`): all `(use (mem ...))` insns for a consumer precede
      // its input reloads, and output-reload subreg stores anchor before their
      // defining insn (and any immediately preceding input reloads of it).
      auto is_spill_load = [&](const RtlExpr& p) {
        int64_t o = 0, s = 0;
        return p.IsSet() && p.SetDest().IsHardReg() &&
               stage0_internal::ExtractStage0SpMem(p.SetSrc(), &o, &s) &&
               ResolveProvenBigEndianSpillOffset(o, s, effective_spill_offsets, gp64).has_value();
      };
      std::vector<size_t> insert_pos(needs.size());
      for (size_t k = 0; k < needs.size(); ++k) insert_pos[k] = needs[k].access_idx;
      for (size_t k = 0; k < needs.size(); ++k) {
        const size_t ai = needs[k].access_idx;
        if (k > 0 && ai == needs[k - 1].access_idx + 1 && ai + 1 < pns.size() &&
            pns[ai - 1].has_value() && pns[ai].has_value() && pns[ai + 1].has_value() &&
            pns[ai - 1]->pattern.IsSet() && pns[ai]->pattern.IsSet() &&
            pns[ai - 1]->pattern.SetDest().IsHardReg() && pns[ai]->pattern.SetDest().IsHardReg() &&
            pns[ai - 1]->pattern.SetDest().RegNo() != pns[ai]->pattern.SetDest().RegNo() &&
            pns[ai + 1]->pattern.ContainsReg(pns[ai - 1]->pattern.SetDest().RegNo()) &&
            pns[ai + 1]->pattern.ContainsReg(pns[ai]->pattern.SetDest().RegNo())) {
          insert_pos[k] = insert_pos[k - 1];
        }
        if (ai < pns.size() && pns[ai].has_value() && is_spill_load(pns[ai]->pattern)) {
          const int ai_dst = pns[ai]->pattern.SetDest().RegNo();
          size_t cons = ai + 1;
          while (cons < pns.size() && pns[cons].has_value() && is_spill_load(pns[cons]->pattern) &&
                 pns[cons]->pattern.SetDest().RegNo() != ai_dst) {
            ++cons;
          }
          if (cons < pns.size() && pns[cons].has_value() &&
              pns[cons]->pattern.ContainsReg(ai_dst)) {
            size_t anchor = ai;
            while (anchor > 0 && pns[anchor - 1].has_value() &&
                   is_spill_load(pns[anchor - 1]->pattern) &&
                   pns[anchor - 1]->pattern.SetDest().RegNo() != ai_dst &&
                   pns[cons]->pattern.ContainsReg(pns[anchor - 1]->pattern.SetDest().RegNo())) {
              --anchor;
            }
            insert_pos[k] = std::min(insert_pos[k], anchor);
          }
        }
        RtlExpr acc = pns[ai]->pattern;
        if (acc.op == RtlOp::kSequence && acc.children.size() == 2) {
          auto spn = RtlPatternAndNotes::FromSequenceSubInsn(acc.children[1]);
          if (!spn.ok()) continue;
          acc = std::move(spn->pattern);
        }
        int64_t soff = 0, ssz = 0;
        if (!acc.IsSet() || !acc.SetSrc().IsHardReg() || acc.SetSrc().flags.integrated ||
            !stage0_internal::ExtractStage0SpMem(acc.SetDest(), &soff, &ssz)) {
          continue;
        }
        const int src_r = acc.SetSrc().RegNo();
        for (size_t j = ai; j-- > 0;) {
          if (!pns[j].has_value() || ExprHasCall(pns[j]->pattern) ||
              ExprIsJumpOrReturn(pns[j]->pattern) || pns[j]->pattern.op == RtlOp::kSequence) {
            break;
          }
          const RtlExpr& jp = pns[j]->pattern;
          if (jp.IsSet() && jp.SetDest().IsHardReg() && !jp.SetDest().flags.integrated &&
              jp.SetDest().RegNo() == src_r) {
            if (!jp.SetSrc().IsReg() && !is_spill_load(jp)) {
              size_t anchor = j;
              while (anchor > 0 && pns[anchor - 1].has_value() &&
                     is_spill_load(pns[anchor - 1]->pattern) &&
                     jp.ContainsReg(pns[anchor - 1]->pattern.SetDest().RegNo())) {
                --anchor;
              }
              insert_pos[k] = anchor;
            }
            break;
          }
        }
      }
      std::vector<size_t> idxs(needs.size());
      for (size_t k = 0; k < idxs.size(); ++k) idxs[k] = k;
      std::stable_sort(idxs.begin(), idxs.end(), [&](size_t a, size_t c) {
        return insert_pos[a] != insert_pos[c] ? insert_pos[a] > insert_pos[c] : a > c;
      });
      for (size_t k : idxs) {
        blk.instructions.insert(blk.instructions.begin() + static_cast<ptrdiff_t>(insert_pos[k]),
                                needs[k].use_str);
      }
      blk.SyncRtlInsnsFromInstructions();
      continue;
    }

    if (const auto placements =
            FindSched2ReloadSubregUsePlacements(*cfg, b, profile, mm, frame_slots, needs);
        placements.has_value()) {
      std::vector<size_t> idxs(placements->size());
      for (size_t k = 0; k < idxs.size(); ++k) idxs[k] = k;
      std::stable_sort(idxs.begin(), idxs.end(), [&](size_t a, size_t c) {
        return (*placements)[a].first != (*placements)[c].first
                   ? (*placements)[a].first > (*placements)[c].first
                   : a > c;
      });
      for (size_t k : idxs) {
        const size_t pos = std::min((*placements)[k].first, blk.instructions.size());
        blk.instructions.insert(blk.instructions.begin() + static_cast<ptrdiff_t>(pos),
                                (*placements)[k].second);
      }
      blk.SyncRtlInsnsFromInstructions();
    }
  }
}

void AttributeStage0PreEquivMemAliasAndVolatileFlags(RtlControlFlowGraph* cfg,
                                                     const CompilationProfile& profile) {
  if (cfg == nullptr || cfg->rpo_blocks.empty() || profile.optimize_level <= 0) {
    return;
  }
  const ParsedCompilerFlags flags = ParseProfileFlags(profile);
  const MachineModel mm = MachineModel::FromProfile(profile);
  AttributePrologueHoistedUnchangingPtrMems(cfg, flags, mm);
  AttributeIndexedArrayInStructMems(cfg, flags, mm);
  AttributePriorityInvertedUnchangingLoads(cfg, flags, mm);
  const PostReloadFrameSlotClassification frame_slots = ClassifyStage0FrameSlotsForAttribution(
      *cfg, mm.Target64Bit(), mm.TargetFloat64(), flags.opt_level > 0);
  AttributeMdOutputSpillCrossedUnchangingLoads(cfg, flags, mm, frame_slots);
  AttributeSunkOutputReloadCrossedUnchangingLoads(cfg, flags, mm, frame_slots);
  PropagateProvenUnchangingPtrRegVersions(cfg, flags, mm);
  AttributeMmioVolatileMemBaseRegs(cfg, flags, mm);
}

}  // namespace rom_nom_nom::lifter::sched_model
