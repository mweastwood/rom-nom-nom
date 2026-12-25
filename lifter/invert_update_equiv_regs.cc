#include "lifter/invert_update_equiv_regs.h"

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
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "core/compiler_flags.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "lifter/pipeline_search.h"
#include "lifter/sched_model.h"

namespace rom_nom_nom::lifter {
namespace {

constexpr int kArgPointerRegno = 0;
constexpr int kStackPointerRegno = 29;
constexpr int kFramePointerRegno = 30;
constexpr uint64_t kStage5Copy1ChoicePrefix = uint64_t{0x53550100u} << 32;
constexpr size_t kMaxStage5SingleSiteSkipAlts = 2;
constexpr size_t kMaxStage5SingleSiteForceAlts = 2;

bool ContainsUnknownOp(const RtlExpr& expr) {
  if (expr.op == RtlOp::kUnknown) {
    return true;
  }
  for (const RtlExpr& child : expr.children) {
    if (ContainsUnknownOp(child)) {
      return true;
    }
  }
  return false;
}

absl::Status ValidateRegNumbers(const RtlExpr& expr) {
  if (expr.IsReg() && expr.RegNo() < 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("InvertUpdateEquivRegs: negative register number ", expr.RegNo()));
  }
  for (const RtlExpr& child : expr.children) {
    absl::Status status = ValidateRegNumbers(child);
    if (!status.ok()) {
      return status;
    }
  }
  return absl::OkStatus();
}

absl::Status ValidateSideband(const RtlSidebandState& sideband) {
  for (const auto& [pseudo, hard] : sideband.reg_renumber) {
    if (pseudo < kMipsFirstPseudoRegister) {
      return absl::InvalidArgumentError(
          absl::StrCat("InvertUpdateEquivRegs: invalid reg_renumber key ", pseudo, " (< ",
                       kMipsFirstPseudoRegister, ")"));
    }
    if (hard < -1 || hard >= kMipsFirstPseudoRegister) {
      return absl::InvalidArgumentError(absl::StrCat(
          "InvertUpdateEquivRegs: invalid reg_renumber target ", hard, " for pseudo ", pseudo));
    }
  }
  for (const auto& [regno, refs] : sideband.reg_n_refs) {
    (void)refs;
    if (regno < 0) {
      return absl::InvalidArgumentError(
          absl::StrCat("InvertUpdateEquivRegs: negative regno in reg_n_refs: ", regno));
    }
  }
  for (const auto& [regno, sets] : sideband.reg_n_sets) {
    (void)sets;
    if (regno < 0) {
      return absl::InvalidArgumentError(
          absl::StrCat("InvertUpdateEquivRegs: negative regno in reg_n_sets: ", regno));
    }
  }
  for (const auto& [regno, deaths] : sideband.reg_n_deaths) {
    (void)deaths;
    if (regno < 0) {
      return absl::InvalidArgumentError(
          absl::StrCat("InvertUpdateEquivRegs: negative regno in reg_n_deaths: ", regno));
    }
  }
  for (const auto& [regno, len] : sideband.reg_live_length) {
    (void)len;
    if (regno < 0) {
      return absl::InvalidArgumentError(
          absl::StrCat("InvertUpdateEquivRegs: negative regno in reg_live_length: ", regno));
    }
  }
  for (const auto& [regno, calls] : sideband.reg_n_calls_crossed) {
    (void)calls;
    if (regno < 0) {
      return absl::InvalidArgumentError(
          absl::StrCat("InvertUpdateEquivRegs: negative regno in reg_n_calls_crossed: ", regno));
    }
  }
  for (const auto& [bb_idx, live_regs] : sideband.basic_block_live_at_start) {
    if (bb_idx < 0) {
      return absl::InvalidArgumentError(absl::StrCat(
          "InvertUpdateEquivRegs: negative basic_block_live_at_start block index ", bb_idx));
    }
    for (int regno : live_regs) {
      if (regno < 0) {
        return absl::InvalidArgumentError(absl::StrCat(
            "InvertUpdateEquivRegs: negative regno in basic_block_live_at_start: ", regno));
      }
    }
  }
  for (int regno : sideband.saved_gpr_regnos) {
    if (regno < 0 || regno >= kMipsFirstPseudoRegister) {
      return absl::InvalidArgumentError(
          absl::StrCat("InvertUpdateEquivRegs: invalid saved_gpr_regno ", regno));
    }
  }
  for (int regno : sideband.saved_fpr_regnos) {
    if (regno < 0 || regno >= kMipsFirstPseudoRegister) {
      return absl::InvalidArgumentError(
          absl::StrCat("InvertUpdateEquivRegs: invalid saved_fpr_regno ", regno));
    }
  }
  return absl::OkStatus();
}

const RtlExpr& UnwrapInsnContainer(const RtlExpr& expr) {
  if ((expr.op == RtlOp::kInsn || expr.op == RtlOp::kJumpInsn || expr.op == RtlOp::kCallInsn) &&
      !expr.children.empty()) {
    return expr.children[0];
  }
  return expr;
}

RtlExpr* MutableUnwrapInsnContainer(RtlExpr* expr) {
  if ((expr->op == RtlOp::kInsn || expr->op == RtlOp::kJumpInsn || expr->op == RtlOp::kCallInsn) &&
      !expr->children.empty()) {
    return &expr->children[0];
  }
  return expr;
}

// Matches GCC 2.7.2 `CONSTANT_P(x)` (`rtl.h:237-240`):
// `LABEL_REF`, `SYMBOL_REF`, `CONST_INT`, `CONST_DOUBLE`, `CONST`, `HIGH`.
bool IsConstantP(const RtlExpr& expr) {
  switch (expr.op) {
    case RtlOp::kConstInt:
    case RtlOp::kConstDouble:
    case RtlOp::kSymbolRef:
    case RtlOp::kLabelRef:
    case RtlOp::kConst:
    case RtlOp::kHigh:
      return true;
    default:
      return false;
  }
}

bool IsSymbolicPointerConstant(const RtlExpr& expr) {
  return expr.op == RtlOp::kSymbolRef || expr.op == RtlOp::kConst || expr.op == RtlOp::kLabelRef ||
         expr.op == RtlOp::kHigh;
}

// Extracts the single `(set dest src)` node from an instruction pattern,
// matching GCC's `single_set(insn)`.
const RtlExpr* FindSingleSet(const RtlExpr& raw_pattern) {
  const RtlExpr& pattern = UnwrapInsnContainer(raw_pattern);
  if (pattern.IsSet()) {
    return &pattern;
  }
  if (pattern.IsParallel()) {
    const RtlExpr* single = nullptr;
    for (const RtlExpr& elem : pattern.children) {
      if (elem.IsSet()) {
        if (single != nullptr) {
          return nullptr;
        }
        single = &elem;
      } else if (elem.op != RtlOp::kUse && elem.op != RtlOp::kClobber) {
        return nullptr;
      }
    }
    return single;
  }
  return nullptr;
}

RtlExpr* FindMutableSingleSet(RtlExpr* raw_pattern) {
  RtlExpr* pattern = MutableUnwrapInsnContainer(raw_pattern);
  if (pattern->IsSet()) {
    return pattern;
  }
  if (pattern->IsParallel()) {
    RtlExpr* single = nullptr;
    for (RtlExpr& elem : pattern->children) {
      if (elem.IsSet()) {
        if (single != nullptr) {
          return nullptr;
        }
        single = &elem;
      } else if (elem.op != RtlOp::kUse && elem.op != RtlOp::kClobber) {
        return nullptr;
      }
    }
    return single;
  }
  return nullptr;
}

void CollectAllRegsInExpr(const RtlExpr& expr, absl::btree_set<int>* out_regs) {
  if (expr.IsReg() && expr.RegNo() >= 0) {
    out_regs->insert(expr.RegNo());
  }
  for (const RtlExpr& child : expr.children) {
    CollectAllRegsInExpr(child, out_regs);
  }
}

int HardRegSpanForMode(int regno, RtlMachineMode mode) {
  if (regno < 0 || regno >= kMipsFirstPseudoRegister) {
    return 1;
  }
  switch (mode) {
    case RtlMachineMode::kDi:
    case RtlMachineMode::kDf:
      return 2;
    case RtlMachineMode::kTi:
    case RtlMachineMode::kTf:
      return 4;
    default:
      return 1;
  }
}

bool RegsOverlap(int r1, RtlMachineMode m1, int r2, RtlMachineMode m2) {
  if (r1 < 0 || r2 < 0) {
    return false;
  }
  if (r1 >= kMipsFirstPseudoRegister || r2 >= kMipsFirstPseudoRegister) {
    return r1 == r2;
  }
  const int end1 = r1 + HardRegSpanForMode(r1, m1);
  const int end2 = r2 + HardRegSpanForMode(r2, m2);
  return r1 < end2 && r2 < end1;
}

bool ExprOverlapsReg(const RtlExpr& expr, int target_regno, RtlMachineMode target_mode) {
  if (expr.IsReg()) {
    if (expr.IsArgPointerReg()) {
      return false;
    }
    return RegsOverlap(expr.RegNo(), expr.mode, target_regno, target_mode);
  }
  for (const RtlExpr& child : expr.children) {
    if (ExprOverlapsReg(child, target_regno, target_mode)) {
      return true;
    }
  }
  return false;
}

void CollectDefinedRegsInPattern(const RtlExpr& raw_pattern,
                                 absl::btree_map<int, int>* def_counts) {
  const RtlExpr& pattern = UnwrapInsnContainer(raw_pattern);
  auto record_dest = [&](const RtlExpr& dest_expr) {
    const RtlExpr* d = &dest_expr;
    while (d->op == RtlOp::kSubreg || d->op == RtlOp::kStrictLowPart ||
           d->op == RtlOp::kZeroExtract || d->op == RtlOp::kSignExtract) {
      if (d->children.empty()) {
        break;
      }
      d = &d->children[0];
    }
    if (d->IsReg() && d->RegNo() >= 0) {
      (*def_counts)[d->RegNo()] += 1;
    }
  };

  if ((pattern.op == RtlOp::kSet || pattern.op == RtlOp::kClobber) && !pattern.children.empty()) {
    record_dest(pattern.children[0]);
    return;
  }
  if (pattern.IsParallel()) {
    for (const RtlExpr& elem : pattern.children) {
      if ((elem.op == RtlOp::kSet || elem.op == RtlOp::kClobber) && !elem.children.empty()) {
        record_dest(elem.children[0]);
      }
    }
  }
}

bool IsRegSetInPattern(const RtlExpr& raw_pattern, int regno) {
  absl::btree_map<int, int> defs;
  CollectDefinedRegsInPattern(raw_pattern, &defs);
  return defs.contains(regno);
}

bool ContainsCall(const RtlExpr& expr) {
  if (expr.op == RtlOp::kCall || expr.op == RtlOp::kCallInsn) {
    return true;
  }
  for (const RtlExpr& child : expr.children) {
    if (ContainsCall(child)) {
      return true;
    }
  }
  return false;
}

// Mirrors `rtlanal.c:444-473` (`reg_set_p`): checks `REG_INC`, `CALL_INSN`
// clobbering all hard registers (`rtlanal.c:454-465`) or `CLOBBER` in
// `CALL_INSN_FUNCTION_USAGE`, and `note_stores` register overlap.
bool RegSetInInsn(const RtlPatternAndNotes& pn, int regno, RtlMachineMode mode) {
  for (const RtlRegNote& note : pn.reg_notes) {
    if (note.kind == RtlMachineMode::kRegInc && note.datum.IsReg() &&
        !note.datum.IsArgPointerReg() &&
        RegsOverlap(note.datum.RegNo(), note.datum.mode, regno, mode)) {
      return true;
    }
  }
  if (ContainsCall(pn.pattern)) {
    if (regno < kMipsFirstPseudoRegister) {
      return true;
    }
    for (const RtlExpr& fu : pn.call_fusage) {
      if (fu.op == RtlOp::kClobber && !fu.children.empty() &&
          ExprOverlapsReg(fu.children[0], regno, mode)) {
        return true;
      }
    }
  }
  const RtlExpr& pattern = UnwrapInsnContainer(pn.pattern);
  auto dest_overlaps = [&](const RtlExpr& raw_dest) -> bool {
    const RtlExpr* d = &raw_dest;
    while (d->op == RtlOp::kSubreg || d->op == RtlOp::kStrictLowPart ||
           d->op == RtlOp::kZeroExtract || d->op == RtlOp::kSignExtract) {
      if (d->children.empty()) {
        break;
      }
      d = &d->children[0];
    }
    return d->IsReg() && !d->IsArgPointerReg() && RegsOverlap(d->RegNo(), d->mode, regno, mode);
  };
  if ((pattern.op == RtlOp::kSet || pattern.op == RtlOp::kClobber) && !pattern.children.empty()) {
    return dest_overlaps(pattern.children[0]);
  }
  if (pattern.IsParallel()) {
    for (const RtlExpr& elem : pattern.children) {
      if ((elem.op == RtlOp::kSet || elem.op == RtlOp::kClobber) && !elem.children.empty() &&
          dest_overlaps(elem.children[0])) {
        return true;
      }
    }
  }
  return false;
}

bool IsTerminatorJumpPattern(const RtlExpr& raw_pattern) {
  if (raw_pattern.op == RtlOp::kJumpInsn) {
    return true;
  }
  const RtlExpr& pat = UnwrapInsnContainer(raw_pattern);
  auto is_pc_set_or_ret = [](const RtlExpr& e) {
    return e.op == RtlOp::kReturn ||
           (e.op == RtlOp::kSet && !e.children.empty() && e.children[0].op == RtlOp::kPc);
  };
  if (is_pc_set_or_ret(pat)) {
    return true;
  }
  if (pat.IsParallel()) {
    for (const RtlExpr& elem : pat.children) {
      if (is_pc_set_or_ret(elem)) {
        return true;
      }
    }
  }
  return false;
}

int CountRegOccurrences(const RtlExpr& expr, int regno) {
  int count = (expr.IsReg() && !expr.IsArgPointerReg() && expr.RegNo() == regno) ? 1 : 0;
  for (const RtlExpr& child : expr.children) {
    count += CountRegOccurrences(child, regno);
  }
  return count;
}

int ReplaceRegInExpr(RtlExpr* expr, int from_regno, const RtlExpr& replacement_reg) {
  if (expr->IsReg() && !expr->IsArgPointerReg() && expr->RegNo() == from_regno) {
    const RtlMachineMode preserved_mode =
        expr->mode != RtlMachineMode::kNone ? expr->mode : replacement_reg.mode;
    *expr = replacement_reg;
    expr->mode = preserved_mode;
    return 1;
  }
  int replaced = 0;
  for (RtlExpr& child : expr->children) {
    replaced += ReplaceRegInExpr(&child, from_regno, replacement_reg);
  }
  return replaced;
}

int FindRegDeadNoteIndex(const std::vector<RtlRegNote>& notes, int regno) {
  for (size_t i = 0; i < notes.size(); ++i) {
    if (notes[i].kind == RtlMachineMode::kRegDead && notes[i].datum.IsReg() &&
        !notes[i].datum.IsArgPointerReg() && notes[i].datum.RegNo() == regno) {
      return static_cast<int>(i);
    }
  }
  return -1;
}

// Inserts `moved_note` (`REG_DEAD`) into `*reg_notes` in the exact order
// produced by GCC 2.7.2 `sched.c:2770-2772, 2779-3018` (`attach_deaths_insn` /
// `create_reg_dead_note`) and `flow.c:2369-2554` (`mark_used_regs`):
// `attach_deaths_insn` walks `SET_SRC` right-to-left then `SET_DEST` (and
// `PARALLEL` elements right-to-left) and prepends each `REG_DEAD` note to the
// head of `REG_NOTES(insn)`. Consequently, registers visited LATER appear
// EARLIER in `REG_NOTES`, and all `REG_DEAD` notes precede non-`REG_DEAD`
// notes (`REG_UNUSED`, `REG_EQUIV`, `REG_EQUAL`, `REG_NO_CONFLICT`).
void InsertRegDeadNoteInAttachDeathsOrder(const RtlPatternAndNotes& insn, RtlRegNote moved_note,
                                          std::vector<RtlRegNote>* reg_notes) {
  absl::btree_map<int, int> visit_order;
  int step = 0;
  auto walk = [&](const auto& self, const RtlExpr& x, bool set_p) -> void {
    switch (x.op) {
      case RtlOp::kConstInt:
      case RtlOp::kConstDouble:
      case RtlOp::kLabelRef:
      case RtlOp::kSymbolRef:
      case RtlOp::kConst:
      case RtlOp::kCodeLabel:
      case RtlOp::kPc:
      case RtlOp::kCc0:
        return;
      case RtlOp::kReg:
        if (!set_p && !x.IsArgPointerReg()) {
          visit_order.try_emplace(x.RegNo(), step++);
        }
        return;
      case RtlOp::kMem:
        if (!x.children.empty()) {
          self(self, x.children[0], /*set_p=*/false);
        }
        return;
      case RtlOp::kSubreg:
      case RtlOp::kStrictLowPart:
        if (!x.children.empty()) {
          self(self, x.children[0], set_p);
        }
        return;
      case RtlOp::kZeroExtract:
      case RtlOp::kSignExtract:
        if (!x.children.empty()) {
          self(self, x.children[0], set_p);
        }
        for (size_t c = 1; c < x.children.size(); ++c) {
          self(self, x.children[c], /*set_p=*/false);
        }
        return;
      default:
        // `sched.c:2956-2963`: walk operand children right-to-left.
        for (size_t c = x.children.size(); c-- > 0;) {
          self(self, x.children[c], /*set_p=*/false);
        }
        return;
    }
  };

  const RtlExpr& pat = UnwrapInsnContainer(insn.pattern);
  if (pat.op == RtlOp::kSet && pat.children.size() == 2) {
    walk(walk, pat.SetSrc(), /*set_p=*/false);
    walk(walk, pat.SetDest(), /*set_p=*/true);
  } else if (pat.IsParallel()) {
    for (size_t i = pat.children.size(); i-- > 0;) {
      const RtlExpr& elem = pat.children[i];
      if (elem.op == RtlOp::kSet && elem.children.size() == 2) {
        walk(walk, elem.SetSrc(), /*set_p=*/false);
        walk(walk, elem.SetDest(), /*set_p=*/true);
      } else if (elem.op != RtlOp::kClobber) {
        walk(walk, elem, /*set_p=*/false);
      }
    }
  } else if (pat.op == RtlOp::kClobber) {
    if (!pat.children.empty() && pat.children[0].op == RtlOp::kMem &&
        !pat.children[0].children.empty()) {
      walk(walk, pat.children[0].children[0], /*set_p=*/false);
    }
  } else {
    walk(walk, pat, /*set_p=*/false);
  }
  if (ContainsCall(pat)) {
    for (const RtlExpr& fu : insn.call_fusage) {
      if (!fu.children.empty()) {
        walk(walk, fu.children[0], /*set_p=*/fu.op == RtlOp::kClobber);
      }
    }
  }

  const int moved_regno = (moved_note.datum.IsReg() && !moved_note.datum.IsArgPointerReg())
                              ? moved_note.datum.RegNo()
                              : -1;
  const auto moved_it = visit_order.find(moved_regno);
  const int moved_rank = (moved_it != visit_order.end()) ? moved_it->second : -1;

  auto insert_it = reg_notes->begin();
  for (; insert_it != reg_notes->end(); ++insert_it) {
    if (insert_it->kind != RtlMachineMode::kRegDead) {
      break;
    }
    if (insert_it->datum.IsReg() && !insert_it->datum.IsArgPointerReg()) {
      const auto cur_it = visit_order.find(insert_it->datum.RegNo());
      const int cur_rank = (cur_it != visit_order.end()) ? cur_it->second : -1;
      if (moved_rank > cur_rank) {
        break;
      }
    }
  }
  reg_notes->insert(insert_it, std::move(moved_note));
}

// Builds `sched_model::RegFacts` mirroring `local-alloc.c:956` ->
// `sched.c:398-439` (`init_alias_analysis`) directly from `block_asts` so
// `sched_model::TrueDependence` and `sched_model::RtxAddrVariesP` see exact
// `reg_known_value` entries without duplicating `sched.c` alias analysis.
sched_model::RegFacts BuildAliasRegFacts(
    const RtlControlFlowGraph& cfg, const std::vector<std::vector<RtlPatternAndNotes>>& block_asts,
    const absl::btree_map<int, int>& ast_def_counts) {
  sched_model::RegFacts facts;
  facts.max_reg_num = std::max(kMipsFirstPseudoRegister, cfg.sideband.max_regno);
  facts.frame_pointer_needed = cfg.sideband.frame_pointer_needed;
  for (const auto& [r, cnt] : ast_def_counts) {
    facts.reg_n_sets[r] = cnt;
    facts.max_reg_num = std::max(facts.max_reg_num, r + 1);
  }
  for (const auto& [r, cnt] : cfg.sideband.reg_n_sets) {
    facts.reg_n_sets[r] = cnt;
    facts.max_reg_num = std::max(facts.max_reg_num, r + 1);
  }
  for (const auto& asts : block_asts) {
    for (const RtlPatternAndNotes& pn : asts) {
      const RtlExpr* set = FindSingleSet(pn.pattern);
      if (set == nullptr || !set->SetDest().IsReg() || set->SetDest().IsArgPointerReg()) {
        continue;
      }
      const int r = set->SetDest().RegNo();
      if (r < kMipsFirstPseudoRegister) {
        continue;
      }
      facts.max_reg_num = std::max(facts.max_reg_num, r + 1);
      const auto ns_it = facts.reg_n_sets.find(r);
      const int n_sets = (ns_it != facts.reg_n_sets.end()) ? ns_it->second : 0;
      const RtlRegNote* chosen = nullptr;
      for (const RtlRegNote& note : pn.reg_notes) {
        if (note.kind == RtlMachineMode::kRegEqual && n_sets == 1) {
          chosen = &note;
          break;
        }
      }
      if (chosen == nullptr) {
        for (const RtlRegNote& note : pn.reg_notes) {
          if (note.kind == RtlMachineMode::kRegEquiv) {
            chosen = &note;
            break;
          }
        }
      }
      // Verbatim `sched.c:421-438` (`init_alias_analysis`): only `REG_EQUAL`
      // (with `reg_n_sets == 1`) or `REG_EQUIV` notes populate `reg_known_value`.
      // Bare `(set (reg p) (symbol_ref ...))` without a note leaves
      // `reg_known_value[p] == (reg p)`.
      if (chosen != nullptr && chosen->datum.op != RtlOp::kExprList) {
        facts.reg_known_value[r] = chosen->datum;
        if (chosen->kind == RtlMachineMode::kRegEquiv) {
          facts.reg_known_equiv_p.insert(r);
        }
      }
    }
  }
  return facts;
}

// Mirrors `local-alloc.c:540-549` (`validate_equiv_mem_from_store`) delegating
// `true_dependence` to core `sched_model::TrueDependence` (`sched.c:817-840`).
bool StoreInvalidatesEquivMem(const RtlExpr& raw_pattern, const absl::btree_set<int>& mem_regs,
                              const RtlExpr& equiv_mem, const sched_model::RegFacts& alias_facts) {
  const RtlExpr& pattern = UnwrapInsnContainer(raw_pattern);
  auto check_dest = [&](const RtlExpr& raw_dest) -> bool {
    const RtlExpr* d = &raw_dest;
    while (d->op == RtlOp::kSubreg || d->op == RtlOp::kStrictLowPart ||
           d->op == RtlOp::kZeroExtract || d->op == RtlOp::kSignExtract) {
      if (d->children.empty()) {
        break;
      }
      d = &d->children[0];
    }
    if (d->IsReg()) {
      for (int mr : mem_regs) {
        if (RegsOverlap(d->RegNo(), d->mode, mr, RtlMachineMode::kSi)) {
          return true;
        }
      }
    }
    return d->op == RtlOp::kMem &&
           sched_model::TrueDependence(*d, equiv_mem, alias_facts, sched_model::Phase::kSched1);
  };

  if ((pattern.op == RtlOp::kSet || pattern.op == RtlOp::kClobber) && !pattern.children.empty()) {
    return check_dest(pattern.children[0]);
  }
  if (pattern.IsParallel()) {
    for (const RtlExpr& elem : pattern.children) {
      if ((elem.op == RtlOp::kSet || elem.op == RtlOp::kClobber) && !elem.children.empty() &&
          check_dest(elem.children[0])) {
        return true;
      }
    }
  }
  return false;
}

// Mirrors `local-alloc.c:559-603` (`validate_equiv_mem`).
bool CanValidateEquivMem(const std::vector<RtlPatternAndNotes>& parsed_insns, size_t start_idx,
                         int regno, const RtlExpr& mem_expr,
                         const sched_model::RegFacts& alias_facts) {
  if (mem_expr.flags.volatil) {
    return false;
  }
  absl::btree_set<int> mem_regs;
  CollectAllRegsInExpr(mem_expr, &mem_regs);
  if (mem_regs.contains(regno)) {
    return false;
  }

  for (size_t i = start_idx; i < parsed_insns.size(); ++i) {
    const RtlPatternAndNotes& pn = parsed_insns[i];
    if (pn.pattern.op == RtlOp::kNote || pn.pattern.op == RtlOp::kCodeLabel ||
        pn.pattern.op == RtlOp::kBarrier) {
      continue;
    }
    if (FindRegDeadNoteIndex(pn.reg_notes, regno) >= 0) {
      return true;
    }
    const bool is_const_call = pn.pattern.flags.unchanging;
    if (ContainsCall(pn.pattern) && !mem_expr.flags.unchanging && !is_const_call) {
      return false;
    }
    if (StoreInvalidatesEquivMem(pn.pattern, mem_regs, mem_expr, alias_facts)) {
      return false;
    }
    for (const RtlRegNote& note : pn.reg_notes) {
      if ((note.kind == RtlMachineMode::kRegDead || note.kind == RtlMachineMode::kRegInc) &&
          note.datum.IsReg() && mem_regs.contains(note.datum.RegNo())) {
        return false;
      }
    }
  }
  return false;
}

// Mirrors `local-alloc.c:609-666` (`memref_referenced_p`) delegating
// `true_dependence` to core `sched_model::TrueDependence`.
bool MemrefReferencedP(const RtlExpr& memref, const RtlExpr& x,
                       const sched_model::RegFacts& alias_facts) {
  switch (x.op) {
    case RtlOp::kReg:
    case RtlOp::kConstInt:
    case RtlOp::kConst:
    case RtlOp::kLabelRef:
    case RtlOp::kSymbolRef:
    case RtlOp::kConstDouble:
    case RtlOp::kPc:
    case RtlOp::kCc0:
    case RtlOp::kHigh:
    case RtlOp::kLoSum:
      return false;
    case RtlOp::kMem:
      if (sched_model::TrueDependence(memref, x, alias_facts, sched_model::Phase::kSched1)) {
        return true;
      }
      break;
    case RtlOp::kSet:
      if (x.children.size() == 2) {
        if (x.children[0].op == RtlOp::kMem) {
          if (!x.children[0].children.empty() &&
              MemrefReferencedP(memref, x.children[0].children[0], alias_facts)) {
            return true;
          }
        } else if (MemrefReferencedP(memref, x.children[0], alias_facts)) {
          return true;
        }
        return MemrefReferencedP(memref, x.children[1], alias_facts);
      }
      break;
    default:
      break;
  }
  for (const RtlExpr& ch : x.children) {
    if (MemrefReferencedP(memref, ch, alias_facts)) {
      return true;
    }
  }
  return false;
}

// Mirrors `local-alloc.c:672-686` (`memref_used_between_p`).
bool MemrefUsedBetweenP(const std::vector<RtlPatternAndNotes>& parsed_insns, size_t start_idx,
                        size_t end_idx, const RtlExpr& memref,
                        const sched_model::RegFacts& alias_facts) {
  for (size_t i = start_idx + 1; i <= end_idx && i < parsed_insns.size(); ++i) {
    const RtlPatternAndNotes& pn = parsed_insns[i];
    if (pn.pattern.op == RtlOp::kNote || pn.pattern.op == RtlOp::kCodeLabel ||
        pn.pattern.op == RtlOp::kBarrier) {
      continue;
    }
    if (MemrefReferencedP(memref, UnwrapInsnContainer(pn.pattern), alias_facts)) {
      return true;
    }
  }
  return false;
}

bool HasSubsequentMatchingStore(const std::vector<RtlPatternAndNotes>& parsed_insns,
                                size_t start_idx, int regno, const RtlExpr& mem_expr,
                                const sched_model::RegFacts& alias_facts) {
  if (!CanValidateEquivMem(parsed_insns, start_idx, regno, mem_expr, alias_facts)) {
    return false;
  }
  for (size_t i = start_idx + 1; i < parsed_insns.size(); ++i) {
    const RtlExpr* set = FindSingleSet(parsed_insns[i].pattern);
    if (set == nullptr) {
      continue;
    }
    const RtlExpr& dest = set->SetDest();
    const RtlExpr& src = set->SetSrc();
    if (dest.op == RtlOp::kMem && src.IsReg() && src.RegNo() == regno && dest == mem_expr &&
        !MemrefUsedBetweenP(parsed_insns, start_idx, i, mem_expr, alias_facts)) {
      return true;
    }
  }
  return false;
}

std::vector<std::vector<int>> ComputeBlockInsnLoopDepths(const RtlControlFlowGraph& cfg) {
  std::vector<std::vector<int>> depths(cfg.rpo_blocks.size());
  int cur_depth = 1;
  for (size_t b = 0; b < cfg.rpo_blocks.size(); ++b) {
    const auto& insns = cfg.rpo_blocks[b].instructions;
    depths[b].resize(insns.size(), 1);
    for (size_t ii = 0; ii < insns.size(); ++ii) {
      if (std::optional<RtlLoopNoteKind> lk = ParseRtlLoopNoteKind(insns[ii]); lk.has_value()) {
        if (*lk == RtlLoopNoteKind::kLoopBeg) {
          ++cur_depth;
        } else if (*lk == RtlLoopNoteKind::kLoopEnd && cur_depth > 1) {
          --cur_depth;
        }
      }
      depths[b][ii] = cur_depth;
    }
  }
  return depths;
}

// Computes standard CFG dominator sets (`dom[b][d] == true` iff block `d`
// dominates block `b`) over `cfg.rpo_blocks`, respecting both `successors` and
// `addr_vec_targets`.
std::vector<std::vector<bool>> ComputeBlockDominators(const RtlControlFlowGraph& cfg) {
  const size_t n = cfg.rpo_blocks.size();
  std::vector<std::vector<size_t>> preds(n);
  for (size_t b = 0; b < n; ++b) {
    for (size_t succ : cfg.rpo_blocks[b].successors) {
      if (succ < n) {
        preds[succ].push_back(b);
      }
    }
    for (size_t target : cfg.rpo_blocks[b].addr_vec_targets) {
      if (target < n) {
        preds[target].push_back(b);
      }
    }
  }

  std::vector<std::vector<bool>> dom(n, std::vector<bool>(n, true));
  if (n == 0) {
    return dom;
  }
  std::fill(dom[0].begin(), dom[0].end(), false);
  dom[0][0] = true;

  bool changed = true;
  while (changed) {
    changed = false;
    for (size_t b = 1; b < n; ++b) {
      std::vector<bool> next(n, false);
      if (!preds[b].empty()) {
        std::fill(next.begin(), next.end(), true);
        for (size_t p : preds[b]) {
          for (size_t d = 0; d < n; ++d) {
            next[d] = next[d] && dom[p][d];
          }
        }
      }
      next[b] = true;
      if (next != dom[b]) {
        dom[b] = std::move(next);
        changed = true;
      }
    }
  }
  return dom;
}

// Structural provenance classes for GCC 2.7.2 `local-alloc.c:1079-1115`
// cross-block `reg_equiv_init_insn` deletion, ordered by GCC mechanism
// specificity (no ad-hoc integer magic scores).
enum class EquivOriginKind : int {
  kNone = 0,
  kVaryingAddrMem = 1,
  kZeroConst = 2,
  kNonZeroScalarConst = 3,
  kSymbolicConst = 4,
  kUnchangingMem = 5,
  kFixedAddrMem = 6,
};

struct DeletedEquivCandidateMatch {
  size_t use_insn_idx = 0;
  RtlExpr* target_slot = nullptr;
  RtlExpr equiv_expr;
  RtlMachineMode reg_mode = RtlMachineMode::kSi;
  EquivOriginKind origin = EquivOriginKind::kNone;
};

bool IsFixedArgOrFrameMemAddr(const RtlExpr& mem_expr, const sched_model::RegFacts& alias_facts) {
  if (!sched_model::RtxAddrVariesP(mem_expr, alias_facts, sched_model::Phase::kSched1)) {
    return true;
  }
  // Also recognize bare `(reg:SI 0)` / `(reg:SI 30)` without symbolic reg name
  // when all address registers are strictly `ARG_POINTER_REGNUM` (0) or
  // `FRAME_POINTER_REGNUM` (30).
  absl::btree_set<int> addr_regs;
  if (!mem_expr.children.empty()) {
    CollectAllRegsInExpr(mem_expr.children[0], &addr_regs);
  }
  if (addr_regs.empty()) {
    return false;
  }
  for (int r : addr_regs) {
    if (r != kArgPointerRegno && r != kFramePointerRegno) {
      return false;
    }
  }
  return true;
}

// Verifies that `mem_expr` remains valid (`local-alloc.c:540-603`
// `validate_equiv_mem`) along every CFG block in `path_blocks` between `b_def`
// and `(b_use, use_insn_idx)` using core `sched_model::TrueDependence`.
bool IsEquivMemInvariantAlongCfgPath(size_t b_use, size_t use_insn_idx,
                                     const absl::btree_set<size_t>& path_blocks,
                                     const RtlControlFlowGraph& cfg,
                                     const std::vector<std::vector<RtlPatternAndNotes>>& block_asts,
                                     const RtlExpr& mem_expr,
                                     const sched_model::RegFacts& alias_facts) {
  if (mem_expr.flags.volatil) {
    return false;
  }
  absl::btree_set<int> mem_regs;
  CollectAllRegsInExpr(mem_expr, &mem_regs);

  // Every non-argp/non-fp register referenced inside `mem_expr` must be live
  // on entry to `b_use` if `basic_block_live_at_start[b_use]` is present.
  const auto use_live_it = cfg.sideband.basic_block_live_at_start.find(static_cast<int>(b_use));
  if (use_live_it != cfg.sideband.basic_block_live_at_start.end()) {
    for (int mr : mem_regs) {
      if (mr != kArgPointerRegno && mr != kFramePointerRegno && !use_live_it->second.contains(mr)) {
        return false;
      }
    }
  }

  auto block_invalidates = [&](size_t blk_idx, size_t limit_idx) -> bool {
    const auto& asts = block_asts[blk_idx];
    const size_t end = std::min(limit_idx, asts.size());
    for (size_t i = 0; i < end; ++i) {
      const RtlPatternAndNotes& pn = asts[i];
      if (pn.pattern.op == RtlOp::kNote || pn.pattern.op == RtlOp::kCodeLabel ||
          pn.pattern.op == RtlOp::kBarrier) {
        continue;
      }
      const bool is_const_call = pn.pattern.flags.unchanging;
      if (ContainsCall(pn.pattern) && !mem_expr.flags.unchanging && !is_const_call) {
        return true;
      }
      if (StoreInvalidatesEquivMem(pn.pattern, mem_regs, mem_expr, alias_facts)) {
        return true;
      }
      for (const RtlRegNote& note : pn.reg_notes) {
        if ((note.kind == RtlMachineMode::kRegDead || note.kind == RtlMachineMode::kRegInc) &&
            note.datum.IsReg() && mem_regs.contains(note.datum.RegNo())) {
          return true;
        }
      }
    }
    return false;
  };

  for (size_t s : path_blocks) {
    if (s == b_use) {
      continue;
    }
    if (block_invalidates(s, block_asts[s].size())) {
      return false;
    }
  }
  return !block_invalidates(b_use, use_insn_idx);
}

// Verifies `mips.md` `validate_replace_rtx` operand legality (`local-alloc.c:1104-1105`,
// `config/mips/mips.h:1456` `INDEX_REG_CLASS NO_REGS`, `config/mips/mips.md:3294-3505`)
// and `pointer_regnos` compatibility for replacing `node` back with `(reg regno)`.
// Returns true iff `node` is one of GCC's canonical pointer-shared
// `const_tiny_rtx[0..2]` FP singletons (`0.0`, `1.0`, `2.0` with
// `CONST_DOUBLE_MEM == cc0_rtx`; `emit-rtl.c:3339-3360`). Per
// `rtlanal.c:933, 963-964`, `rtx_equal_p` returns 0 for `CONST_DOUBLE` unless
// `x == y` (pointer identity), so `local-alloc.c:1079-1082` can only match
// `rtx_equal_p(XEXP(note, 0), SET_SRC(set))` on independently parsed
// `SET_SRC` / `REG_EQUAL` trees for canonical `const_tiny_rtx` singletons.
bool IsConstTinyDouble(const RtlExpr& node) {
  if (node.op != RtlOp::kConstDouble) {
    return false;
  }
  if (node.mode != RtlMachineMode::kSf && node.mode != RtlMachineMode::kDf) {
    return false;
  }
  if (node.children.empty() || node.children[0].op != RtlOp::kCc0) {
    return false;
  }
  if (node.extra_ints.size() != 2 || node.extra_ints[0] != 0) {
    return false;
  }
  // IEEE-754 little-endian host high words for 0.0, 1.0, and 2.0 (`dconst0`,
  // `dconst1`, `dconst2` at `emit-rtl.c:3339-3359`).
  return node.extra_ints[1] == 0 || node.extra_ints[1] == 1072693248 ||
         node.extra_ints[1] == 1073741824;
}

bool IsLegalMipsEquivReplacement(RtlOp parent_op, size_t child_idx, const RtlExpr* parent_node,
                                 const RtlExpr& node, bool inside_mem_addr, bool is_ptr) {
  if (!inside_mem_addr && node.op == RtlOp::kMem) {
    if (node.flags.volatil) {
      return false;
    }
    if (parent_op == RtlOp::kSet && child_idx == 1 && parent_node != nullptr &&
        parent_node->children.size() == 2) {
      // MIPS `mov*` predicates require at least one operand to be a register
      // (`config/mips/mips.md:3294-3295, 3453-3454, 3502-3503`), so `(set (mem) (mem))`
      // is never legal.
      const RtlExpr& dst = parent_node->children[0];
      return dst.IsReg() ||
             (dst.op == RtlOp::kSubreg && !dst.children.empty() && dst.children[0].IsReg());
    }
    return parent_op == RtlOp::kSignExtend || parent_op == RtlOp::kZeroExtend ||
           parent_op == RtlOp::kFloat || parent_op == RtlOp::kUnsignedFloat;
  }

  if (IsConstantP(node)) {
    const bool is_branch_label =
        node.op == RtlOp::kLabelRef &&
        (parent_op == RtlOp::kIfThenElse ||
         (parent_op == RtlOp::kSet && parent_node != nullptr && !parent_node->children.empty() &&
          parent_node->children[0].op == RtlOp::kPc));
    if (is_branch_label) {
      return false;
    }
    // Per `config/mips/mips.h:1456` (`INDEX_REG_CLASS NO_REGS`), MIPS has no
    // reg+reg indexed addressing, so a `const_int` displacement inside
    // `(plus reg const_int)` cannot be replaced by a pseudo register.
    if (inside_mem_addr &&
        (parent_op != RtlOp::kMem || (node.op != RtlOp::kSymbolRef && node.op != RtlOp::kConst))) {
      return false;
    }
    // `REGNO_POINTER_FLAG` (`pointer_regnos`) compatibility.
    if (IsSymbolicPointerConstant(node) && !is_ptr) {
      return false;
    }
    if (is_ptr && node.op == RtlOp::kConstDouble) {
      return false;
    }
    if (node.op == RtlOp::kConstDouble && !IsConstTinyDouble(node)) {
      return false;
    }
    // MIPS `mov*` stores from immediate only accept zero
    // (`config/mips/mips.md:3296, 3455-3456, 3504-3505`).
    if (!inside_mem_addr && parent_op == RtlOp::kSet && child_idx == 1 && parent_node != nullptr &&
        !parent_node->children.empty() && parent_node->children[0].op == RtlOp::kMem) {
      if (node.op == RtlOp::kConstInt) {
        return node.int_val == 0;
      }
      if (node.op == RtlOp::kConstDouble) {
        return node.extra_ints[0] == 0 && node.extra_ints[1] == 0;
      }
      return false;
    }
    // Floating constants are only valid as `SET_SRC` (`movsf`/`movdf` `"F"`/`"G"`),
    // never inside FP arithmetic operands (`"f"` `register_operand`).
    if (node.op == RtlOp::kConstDouble && parent_op != RtlOp::kSet) {
      return false;
    }
    return true;
  }
  return false;
}

void SearchDeletedEquivExprInNode(RtlExpr* node, RtlOp parent_op, size_t child_idx,
                                  const RtlExpr* parent_node, RtlMachineMode enclosing_mode,
                                  bool inside_mem_addr, bool is_ptr, size_t b_use,
                                  size_t use_insn_idx, const absl::btree_set<size_t>& path_blocks,
                                  const RtlControlFlowGraph& cfg,
                                  const std::vector<std::vector<RtlPatternAndNotes>>& block_asts,
                                  const sched_model::RegFacts& alias_facts,
                                  DeletedEquivCandidateMatch* best) {
  if (node == nullptr) {
    return;
  }
  if (parent_op == RtlOp::kClobber || parent_op == RtlOp::kUse || parent_op == RtlOp::kAddrVec ||
      parent_op == RtlOp::kAddrDiffVec || parent_op == RtlOp::kConst || parent_op == RtlOp::kHigh ||
      parent_op == RtlOp::kUnspec || parent_op == RtlOp::kUnspecVolatile) {
    return;
  }
  if (parent_op == RtlOp::kCall && child_idx == 1) {
    return;
  }
  if (parent_op == RtlOp::kLoSum && child_idx == 1) {
    return;
  }

  if (parent_op == RtlOp::kSet && child_idx == 0) {
    if (node->op == RtlOp::kMem && !node->children.empty()) {
      SearchDeletedEquivExprInNode(&node->children[0], RtlOp::kMem, 0, node, RtlMachineMode::kSi,
                                   /*inside_mem_addr=*/true, is_ptr, b_use, use_insn_idx,
                                   path_blocks, cfg, block_asts, alias_facts, best);
    }
    return;
  }

  auto try_record = [&](EquivOriginKind origin, RtlMachineMode m) {
    if (static_cast<int>(origin) > static_cast<int>(best->origin)) {
      best->use_insn_idx = use_insn_idx;
      best->target_slot = node;
      best->equiv_expr = *node;
      best->reg_mode = (m != RtlMachineMode::kNone) ? m : RtlMachineMode::kSi;
      best->origin = origin;
    }
  };

  if (IsLegalMipsEquivReplacement(parent_op, child_idx, parent_node, *node, inside_mem_addr,
                                  is_ptr)) {
    if (node->op == RtlOp::kMem) {
      if (IsEquivMemInvariantAlongCfgPath(b_use, use_insn_idx, path_blocks, cfg, block_asts, *node,
                                          alias_facts)) {
        const EquivOriginKind origin =
            IsFixedArgOrFrameMemAddr(*node, alias_facts)
                ? EquivOriginKind::kFixedAddrMem
                : (node->flags.unchanging ? EquivOriginKind::kUnchangingMem
                                          : EquivOriginKind::kVaryingAddrMem);
        try_record(origin, node->mode != RtlMachineMode::kNone ? node->mode : enclosing_mode);
      }
    } else if (IsConstantP(*node)) {
      const EquivOriginKind origin = IsSymbolicPointerConstant(*node)
                                         ? EquivOriginKind::kSymbolicConst
                                         : ((node->op == RtlOp::kConstInt && node->int_val == 0)
                                                ? EquivOriginKind::kZeroConst
                                                : EquivOriginKind::kNonZeroScalarConst);
      const RtlMachineMode m = node->mode != RtlMachineMode::kNone ? node->mode : enclosing_mode;
      try_record(origin, m);
    }
  }

  if (node->op == RtlOp::kConst || node->op == RtlOp::kHigh) {
    return;
  }

  RtlMachineMode child_enclosing_mode =
      node->mode != RtlMachineMode::kNone ? node->mode : enclosing_mode;
  if (node->op == RtlOp::kSet && node->children.size() == 2 &&
      node->children[0].mode != RtlMachineMode::kNone) {
    child_enclosing_mode = node->children[0].mode;
  } else if ((node->op == RtlOp::kEq || node->op == RtlOp::kNe || node->op == RtlOp::kLt ||
              node->op == RtlOp::kLe || node->op == RtlOp::kGt || node->op == RtlOp::kGe ||
              node->op == RtlOp::kLtu || node->op == RtlOp::kLeu || node->op == RtlOp::kGtu ||
              node->op == RtlOp::kGeu) &&
             !node->children.empty() && node->children[0].mode != RtlMachineMode::kNone) {
    child_enclosing_mode = node->children[0].mode;
  }

  const bool next_inside_mem = inside_mem_addr || (node->op == RtlOp::kMem);
  for (size_t i = 0; i < node->children.size(); ++i) {
    SearchDeletedEquivExprInNode(&node->children[i], node->op, i, node, child_enclosing_mode,
                                 next_inside_mem, is_ptr, b_use, use_insn_idx, path_blocks, cfg,
                                 block_asts, alias_facts, best);
  }
}

bool ShiftLabelRefsByOne(RtlExpr* expr) {
  auto try_shift_label_tok = [](std::string* tok, int64_t* int_val) -> bool {
    if (tok->size() < 2 || (*tok)[0] != 'L') {
      return false;
    }
    const std::string_view suffix = std::string_view{*tok}.substr(1);
    int old_idx = -1;
    for (char ch : suffix) {
      if (ch < '0' || ch > '9') {
        return false;
      }
    }
    if (!absl::SimpleAtoi(suffix, &old_idx) || old_idx < 0) {
      return false;
    }
    if (int_val != nullptr) {
      *int_val = old_idx + 1;
    }
    *tok = absl::StrCat("L", old_idx + 1);
    return true;
  };

  bool changed = false;
  expr->Mutate([&](RtlExpr& node) {
    if (node.op == RtlOp::kLabelRef && node.children.empty()) {
      if (!node.str_val.empty()) {
        if (try_shift_label_tok(&node.str_val, &node.int_val)) {
          changed = true;
        }
      } else if (node.int_val >= 0) {
        node.int_val += 1;
        changed = true;
      }
    } else if (node.op == RtlOp::kCodeLabel) {
      if (try_shift_label_tok(&node.str_val, &node.int_val)) {
        changed = true;
      }
      for (RtlExpr::GenericItem& item : node.generic_items) {
        if (item.kind == RtlExpr::GenericItem::Kind::kBareAtom &&
            try_shift_label_tok(&item.text, nullptr)) {
          changed = true;
        }
      }
    }
  });
  return changed;
}

void PrependEntryBasicBlock(RtlControlFlowGraph* out,
                            std::vector<std::vector<RtlPatternAndNotes>>* block_asts,
                            std::vector<std::vector<int>>* loop_depths) {
  for (size_t b = 0; b < out->rpo_blocks.size(); ++b) {
    RtlBasicBlock& blk = out->rpo_blocks[b];
    blk.id += 1;
    for (size_t& succ : blk.successors) {
      succ += 1;
    }
    for (size_t& target : blk.addr_vec_targets) {
      target += 1;
    }
    for (size_t& pred : blk.predecessors) {
      pred += 1;
    }
    bool block_insns_changed = false;
    auto& asts = (*block_asts)[b];
    for (size_t ii = 0; ii < asts.size(); ++ii) {
      bool insn_changed = ShiftLabelRefsByOne(&asts[ii].pattern);
      for (RtlRegNote& note : asts[ii].reg_notes) {
        if (ShiftLabelRefsByOne(&note.datum)) {
          insn_changed = true;
        }
      }
      for (RtlExpr& fu : asts[ii].call_fusage) {
        if (ShiftLabelRefsByOne(&fu)) {
          insn_changed = true;
        }
      }
      if (insn_changed && ii < blk.instructions.size()) {
        blk.instructions[ii] = FormatGccPrintRtlPatternAndNotes(
            asts[ii].pattern, asts[ii].reg_notes, asts[ii].bracketed_notes, /*call_fusage=*/{});
        block_insns_changed = true;
      }
    }
    if (block_insns_changed) {
      blk.SyncRtlInsnsFromInstructions();
      for (size_t ii = 0; ii < blk.rtl_insns.size() && ii < asts.size(); ++ii) {
        if (asts[ii].has_explicit_call_fusage && !blk.rtl_insns[ii].has_explicit_call_fusage) {
          blk.rtl_insns[ii].has_explicit_call_fusage = true;
          blk.rtl_insns[ii].call_fusage = asts[ii].call_fusage;
        }
      }
    }
  }
  RtlBasicBlock entry_blk;
  entry_blk.id = 0;
  entry_blk.successors = {1};
  if (!out->rpo_blocks.empty()) {
    out->rpo_blocks[0].predecessors.insert(out->rpo_blocks[0].predecessors.begin(), 0);
  }
  out->rpo_blocks.insert(out->rpo_blocks.begin(), std::move(entry_blk));
  block_asts->insert(block_asts->begin(), std::vector<RtlPatternAndNotes>{});
  loop_depths->insert(loop_depths->begin(), std::vector<int>{});

  auto shifted_live = out->sideband.basic_block_live_at_start;
  shifted_live.clear();
  for (auto& [bb_idx, regs] : out->sideband.basic_block_live_at_start) {
    shifted_live[bb_idx + 1] = std::move(regs);
  }
  out->sideband.basic_block_live_at_start = std::move(shifted_live);
}

// Restores cross-block single-set / single-use `reg_equiv_init_insn` definitions
// deleted by `local-alloc.c:1079-1115`.
void RestoreDeletedEquivInitInsns(RtlControlFlowGraph* out,
                                  std::vector<std::vector<RtlPatternAndNotes>>* block_asts,
                                  std::vector<std::vector<int>>* loop_depths,
                                  const absl::btree_map<int, int>& ast_reg_occurrences,
                                  absl::btree_set<int>* restored_regnos) {
  std::vector<int> deleted_candidates;
  for (const auto& [regno, n_sets] : out->sideband.reg_n_sets) {
    if (regno < kMipsFirstPseudoRegister || n_sets != 1) {
      continue;
    }
    if (ast_reg_occurrences.contains(regno)) {
      continue;
    }
    const auto refs_it = out->sideband.reg_n_refs.find(regno);
    if (refs_it != out->sideband.reg_n_refs.end() && refs_it->second != 0) {
      continue;
    }
    const auto deaths_it = out->sideband.reg_n_deaths.find(regno);
    if (deaths_it != out->sideband.reg_n_deaths.end() && deaths_it->second != 0) {
      continue;
    }
    bool in_any_live_at_start = false;
    for (const auto& [bb_idx, live_set] : out->sideband.basic_block_live_at_start) {
      if (bb_idx >= 0 && static_cast<size_t>(bb_idx) < out->rpo_blocks.size() &&
          live_set.contains(regno)) {
        in_any_live_at_start = true;
        break;
      }
    }
    if (in_any_live_at_start) {
      deleted_candidates.push_back(regno);
    }
  }
  std::sort(deleted_candidates.begin(), deleted_candidates.end());

  const absl::btree_set<int> ptr_regno_set(out->sideband.pointer_regnos.begin(),
                                           out->sideband.pointer_regnos.end());

  for (int regno : deleted_candidates) {
    if (out->sideband.basic_block_live_at_start.contains(0) &&
        out->sideband.basic_block_live_at_start.at(0).contains(regno)) {
      PrependEntryBasicBlock(out, block_asts, loop_depths);
    }

    const size_t num_blocks = out->rpo_blocks.size();
    absl::btree_set<size_t> live_blocks;
    for (const auto& [bb_idx, live_set] : out->sideband.basic_block_live_at_start) {
      if (bb_idx >= 0 && static_cast<size_t>(bb_idx) < num_blocks && live_set.contains(regno)) {
        live_blocks.insert(static_cast<size_t>(bb_idx));
      }
    }
    if (live_blocks.empty()) {
      continue;
    }

    std::vector<size_t> sink_blocks;
    for (size_t b : live_blocks) {
      bool has_succ_in_live = false;
      for (size_t succ : out->rpo_blocks[b].successors) {
        if (live_blocks.contains(succ)) {
          has_succ_in_live = true;
          break;
        }
      }
      for (size_t target : out->rpo_blocks[b].addr_vec_targets) {
        if (live_blocks.contains(target)) {
          has_succ_in_live = true;
          break;
        }
      }
      if (!has_succ_in_live) {
        sink_blocks.push_back(b);
      }
    }
    if (sink_blocks.size() != 1) {
      continue;
    }
    const size_t b_use = sink_blocks[0];

    // Enforce CFG dominance (`b_def` strictly dominates `b_use`) and
    // `loop_depth == 1` (`local-alloc.c:1079-1082`).
    const std::vector<std::vector<bool>> dom = ComputeBlockDominators(*out);
    std::vector<size_t> pred_candidates;
    for (size_t p = 0; p < num_blocks; ++p) {
      if (live_blocks.contains(p) || p == b_use || !dom[b_use][p]) {
        continue;
      }
      bool enters_live = false;
      for (size_t succ : out->rpo_blocks[p].successors) {
        if (live_blocks.contains(succ)) {
          enters_live = true;
          break;
        }
      }
      for (size_t target : out->rpo_blocks[p].addr_vec_targets) {
        if (live_blocks.contains(target)) {
          enters_live = true;
          break;
        }
      }
      if (enters_live) {
        const int end_depth = (*loop_depths)[p].empty() ? 1 : (*loop_depths)[p].back();
        if (end_depth == 1) {
          pred_candidates.push_back(p);
        }
      }
    }
    if (pred_candidates.empty()) {
      continue;
    }

    // Choose the deepest (closest) dominating predecessor of `b_use`
    // deterministically (breaking ties by ascending block index).
    size_t b_def = pred_candidates[0];
    size_t best_dom_depth = 0;
    for (size_t p : pred_candidates) {
      const size_t d_depth = static_cast<size_t>(std::count(dom[p].begin(), dom[p].end(), true));
      if (d_depth > best_dom_depth) {
        best_dom_depth = d_depth;
        b_def = p;
      }
    }

    // Collect `path_blocks`: blocks in `live_blocks` reachable from `b_def`
    // within `live_blocks` that can reach `b_use`.
    absl::btree_set<size_t> fwd_live;
    std::vector<size_t> work;
    auto push_succs = [&](size_t u) {
      for (size_t succ : out->rpo_blocks[u].successors) {
        if (live_blocks.contains(succ) && fwd_live.insert(succ).second) {
          work.push_back(succ);
        }
      }
      for (size_t target : out->rpo_blocks[u].addr_vec_targets) {
        if (live_blocks.contains(target) && fwd_live.insert(target).second) {
          work.push_back(target);
        }
      }
    };
    push_succs(b_def);
    while (!work.empty()) {
      const size_t cur = work.back();
      work.pop_back();
      if (cur != b_use) {
        push_succs(cur);
      }
    }
    absl::btree_set<size_t> path_blocks;
    if (fwd_live.contains(b_use)) {
      path_blocks.insert(b_use);
      std::vector<size_t> rev_work = {b_use};
      while (!rev_work.empty()) {
        const size_t cur = rev_work.back();
        rev_work.pop_back();
        for (size_t cand : fwd_live) {
          if (path_blocks.contains(cand)) {
            continue;
          }
          bool edges_to_cur = false;
          for (size_t s : out->rpo_blocks[cand].successors) {
            if (s == cur) {
              edges_to_cur = true;
              break;
            }
          }
          for (size_t t : out->rpo_blocks[cand].addr_vec_targets) {
            if (t == cur) {
              edges_to_cur = true;
              break;
            }
          }
          if (edges_to_cur) {
            path_blocks.insert(cand);
            rev_work.push_back(cand);
          }
        }
      }
    } else {
      path_blocks = live_blocks;
    }

    absl::btree_map<int, int> cur_def_counts;
    for (const auto& asts : *block_asts) {
      for (const RtlPatternAndNotes& pn : asts) {
        CollectDefinedRegsInPattern(pn.pattern, &cur_def_counts);
      }
    }
    const sched_model::RegFacts alias_facts = BuildAliasRegFacts(*out, *block_asts, cur_def_counts);

    const bool is_ptr = ptr_regno_set.contains(regno);
    DeletedEquivCandidateMatch best;
    auto& use_asts = (*block_asts)[b_use];
    for (size_t u_idx = 0; u_idx < use_asts.size(); ++u_idx) {
      const int u_depth = (u_idx < (*loop_depths)[b_use].size()) ? (*loop_depths)[b_use][u_idx] : 1;
      RtlPatternAndNotes& u_pn = use_asts[u_idx];
      if (u_depth == 1 && u_pn.pattern.op != RtlOp::kNote && u_pn.pattern.op != RtlOp::kCodeLabel &&
          u_pn.pattern.op != RtlOp::kBarrier) {
        RtlExpr* inner = MutableUnwrapInsnContainer(&u_pn.pattern);
        SearchDeletedEquivExprInNode(inner, RtlOp::kNil, 0, nullptr, RtlMachineMode::kSi,
                                     /*inside_mem_addr=*/false, is_ptr, b_use, u_idx, path_blocks,
                                     *out, *block_asts, alias_facts, &best);
      }
    }

    if (best.target_slot == nullptr || best.origin == EquivOriginKind::kNone) {
      continue;
    }

    RtlExpr pseudo_reg = RtlExpr::MakeReg(best.reg_mode, regno);
    if (!is_ptr) {
      pseudo_reg.flags.volatil = true;
    }

    *best.target_slot = pseudo_reg;
    InsertRegDeadNoteInAttachDeathsOrder(use_asts[best.use_insn_idx],
                                         RtlRegNote{
                                             .kind = RtlMachineMode::kRegDead,
                                             .list_op = RtlOp::kExprList,
                                             .datum = pseudo_reg,
                                         },
                                         &use_asts[best.use_insn_idx].reg_notes);

    RtlPatternAndNotes equiv_pn;
    equiv_pn.pattern = RtlExpr::MakeSet(pseudo_reg, best.equiv_expr);
    equiv_pn.reg_notes.push_back(RtlRegNote{
        .kind =
            IsConstantP(best.equiv_expr) ? RtlMachineMode::kRegEqual : RtlMachineMode::kRegEquiv,
        .list_op = RtlOp::kExprList,
        .datum = best.equiv_expr,
    });

    auto& def_asts = (*block_asts)[b_def];
    auto& def_depths = (*loop_depths)[b_def];
    size_t insert_pos = def_asts.size();
    if (!def_asts.empty() && IsTerminatorJumpPattern(def_asts.back().pattern)) {
      insert_pos = def_asts.size() - 1;
    }
    def_asts.insert(def_asts.begin() + static_cast<std::ptrdiff_t>(insert_pos),
                    std::move(equiv_pn));
    def_depths.insert(def_depths.begin() + static_cast<std::ptrdiff_t>(insert_pos), 1);
    out->rpo_blocks[b_def].instructions.insert(
        out->rpo_blocks[b_def].instructions.begin() + static_cast<std::ptrdiff_t>(insert_pos), "");

    out->sideband.reg_n_refs[regno] = 2;
    out->sideband.reg_n_deaths[regno] = 1;
    out->sideband.reg_n_sets[regno] = 1;
    if (auto live_it = out->sideband.reg_live_length.find(regno);
        live_it != out->sideband.reg_live_length.end() && live_it->second > 1) {
      live_it->second /= 2;
    }
    restored_regnos->insert(regno);
  }
}

// Computes how many `CALL_INSN`s pseudo `target_regno` is live across using
// uniform backward CFG liveness over `block_asts` (independent of whether
// `sideband` counts were pre-populated).
int CountStructuralPseudoCallsCrossed(
    const RtlControlFlowGraph& cfg, const std::vector<std::vector<RtlPatternAndNotes>>& block_asts,
    int target_regno) {
  const size_t nb = block_asts.size();
  auto analyze_insn = [target_regno](const RtlPatternAndNotes& pn, bool* reads, bool* kills) {
    *reads = false;
    *kills = false;
    const RtlExpr& pat = UnwrapInsnContainer(pn.pattern);
    if (pat.op == RtlOp::kNote || pat.op == RtlOp::kCodeLabel || pat.op == RtlOp::kBarrier) {
      return;
    }
    auto inspect_elem = [&](const RtlExpr& elem) {
      if ((elem.op == RtlOp::kSet || elem.op == RtlOp::kClobber) && !elem.children.empty()) {
        const RtlExpr& dst = elem.children[0];
        if (dst.IsReg() && dst.RegNo() == target_regno) {
          *kills = true;
        } else if (CountRegOccurrences(dst, target_regno) > 0) {
          *reads = true;
        }
        if (elem.op == RtlOp::kSet && elem.children.size() > 1 &&
            CountRegOccurrences(elem.children[1], target_regno) > 0) {
          *reads = true;
        }
      } else if (CountRegOccurrences(elem, target_regno) > 0) {
        *reads = true;
      }
    };
    if (pat.IsParallel()) {
      for (const RtlExpr& ch : pat.children) {
        inspect_elem(ch);
      }
    } else {
      inspect_elem(pat);
    }
    for (const RtlExpr& fu : pn.call_fusage) {
      if (CountRegOccurrences(fu, target_regno) > 0) {
        *reads = true;
      }
    }
  };

  std::vector<bool> live_in(nb, false);
  bool changed = true;
  while (changed) {
    changed = false;
    for (size_t rev = nb; rev > 0; --rev) {
      const size_t b = rev - 1;
      bool cur = false;
      for (size_t succ : cfg.rpo_blocks[b].successors) {
        if (succ < nb && live_in[succ]) {
          cur = true;
          break;
        }
      }
      for (size_t i = block_asts[b].size(); i > 0; --i) {
        bool reads = false;
        bool kills = false;
        analyze_insn(block_asts[b][i - 1], &reads, &kills);
        cur = reads || (!kills && cur);
      }
      if (cur != live_in[b]) {
        live_in[b] = cur;
        changed = true;
      }
    }
  }

  int calls_crossed = 0;
  for (size_t b = 0; b < nb; ++b) {
    bool cur = false;
    for (size_t succ : cfg.rpo_blocks[b].successors) {
      if (succ < nb && live_in[succ]) {
        cur = true;
        break;
      }
    }
    for (size_t i = block_asts[b].size(); i > 0; --i) {
      const RtlPatternAndNotes& pn = block_asts[b][i - 1];
      bool reads = false;
      bool kills = false;
      analyze_insn(pn, &reads, &kills);
      if (ContainsCall(pn.pattern) && cur && !kills) {
        ++calls_crossed;
      }
      cur = reads || (!kills && cur);
    }
  }
  return calls_crossed;
}

// Reverses intra-block `optimize_reg_copy_2` self-copy pairs (`local-alloc.c:874-936`).
void ReverseOptimizeRegCopy2(RtlControlFlowGraph* out,
                             std::vector<std::vector<RtlPatternAndNotes>>* block_asts,
                             const std::vector<std::vector<int>>& loop_depths,
                             const absl::btree_map<int, int>& ast_reg_occurrences,
                             int max_seen_regno,
                             absl::btree_set<std::pair<size_t, size_t>>* restored_copy2_insns) {
  std::vector<int> candidate_dregnos;
  for (const auto& [regno, n_sets] : out->sideband.reg_n_sets) {
    if (regno < kMipsFirstPseudoRegister || n_sets < 1 || ast_reg_occurrences.contains(regno)) {
      continue;
    }
    const auto refs_it = out->sideband.reg_n_refs.find(regno);
    if (refs_it != out->sideband.reg_n_refs.end() && refs_it->second != 0) {
      continue;
    }
    bool in_live_at_start = false;
    for (const auto& [_, live_set] : out->sideband.basic_block_live_at_start) {
      if (live_set.contains(regno)) {
        in_live_at_start = true;
        break;
      }
    }
    if (!in_live_at_start) {
      candidate_dregnos.push_back(regno);
    }
  }
  std::sort(candidate_dregnos.begin(), candidate_dregnos.end());
  absl::btree_set<int> consumed_dregnos;
  int next_synthetic_pseudo = std::max({72, max_seen_regno + 1, out->sideband.max_regno});
  const absl::btree_set<int> ptr_regno_set(out->sideband.pointer_regnos.begin(),
                                           out->sideband.pointer_regnos.end());

  for (size_t b = 0; b < block_asts->size(); ++b) {
    auto& asts = (*block_asts)[b];
    for (size_t ii = 0; ii + 1 < asts.size(); ++ii) {
      const RtlExpr* first_set = FindSingleSet(asts[ii].pattern);
      if (first_set == nullptr || !first_set->SetDest().IsReg() || !first_set->SetSrc().IsReg()) {
        continue;
      }
      const RtlExpr src_reg = first_set->SetSrc();
      const int sregno = src_reg.RegNo();
      if (sregno < kMipsFirstPseudoRegister || first_set->SetDest().RegNo() != sregno ||
          first_set->SetDest().mode != src_reg.mode) {
        continue;
      }
      if (FindRegDeadNoteIndex(asts[ii].reg_notes, sregno) >= 0) {
        continue;
      }

      int span_sets = 1;
      int span_calls = 0;
      bool found_pair = false;
      size_t pp = ii + 1;
      for (; pp < asts.size(); ++pp) {
        const RtlExpr& p_inner = UnwrapInsnContainer(asts[pp].pattern);
        if (p_inner.op == RtlOp::kCodeLabel || IsTerminatorJumpPattern(asts[pp].pattern)) {
          break;
        }
        if (std::optional<RtlLoopNoteKind> lk =
                ParseRtlLoopNoteKind(out->rpo_blocks[b].instructions[pp]);
            lk.has_value() &&
            (*lk == RtlLoopNoteKind::kLoopBeg || *lk == RtlLoopNoteKind::kLoopEnd)) {
          break;
        }
        if (p_inner.op == RtlOp::kNote || p_inner.op == RtlOp::kBarrier) {
          continue;
        }

        const RtlExpr* end_set = FindSingleSet(asts[pp].pattern);
        if (end_set != nullptr && end_set->SetDest().IsReg() && end_set->SetSrc().IsReg() &&
            end_set->SetDest().RegNo() == sregno && end_set->SetSrc().RegNo() == sregno &&
            end_set->SetDest().mode == src_reg.mode &&
            FindRegDeadNoteIndex(asts[pp].reg_notes, sregno) < 0) {
          found_pair = true;
          break;
        }

        if (ContainsCall(asts[pp].pattern)) {
          ++span_calls;
          if (CountStructuralPseudoCallsCrossed(*out, *block_asts, sregno) <= span_calls) {
            break;
          }
        }
        if (IsRegSetInPattern(asts[pp].pattern, sregno)) {
          ++span_sets;
        }
      }
      if (!found_pair) {
        continue;
      }

      int chosen_dregno = -1;
      for (int cand : candidate_dregnos) {
        if (!consumed_dregnos.contains(cand) && out->sideband.reg_n_sets[cand] == span_sets) {
          chosen_dregno = cand;
          consumed_dregnos.insert(cand);
          break;
        }
      }
      if (chosen_dregno < 0 && pp > ii + 1) {
        for (int gap = 72; gap < out->sideband.max_regno; ++gap) {
          if (!ast_reg_occurrences.contains(gap) && !consumed_dregnos.contains(gap) &&
              !out->sideband.reg_renumber.contains(gap)) {
            bool in_live = false;
            for (const auto& [_, live_set] : out->sideband.basic_block_live_at_start) {
              if (live_set.contains(gap)) {
                in_live = true;
                break;
              }
            }
            if (!in_live) {
              chosen_dregno = gap;
              consumed_dregnos.insert(gap);
              break;
            }
          }
        }
        if (chosen_dregno < 0) {
          chosen_dregno = next_synthetic_pseudo++;
        }
      }
      if (chosen_dregno < 0) {
        continue;
      }

      RtlExpr dest_reg = RtlExpr::MakeReg(src_reg.mode, chosen_dregno);
      dest_reg.raw_mode = src_reg.raw_mode;
      if (!ptr_regno_set.contains(chosen_dregno)) {
        dest_reg.flags.volatil = true;
      }

      RtlExpr* mut_first_set = FindMutableSingleSet(&asts[ii].pattern);
      RtlExpr* mut_end_set = FindMutableSingleSet(&asts[pp].pattern);
      if (mut_first_set == nullptr || mut_end_set == nullptr) {
        continue;
      }
      mut_first_set->children[0] = dest_reg;
      asts[ii].reg_notes.insert(asts[ii].reg_notes.begin(), RtlRegNote{
                                                                .kind = RtlMachineMode::kRegDead,
                                                                .list_op = RtlOp::kExprList,
                                                                .datum = src_reg,
                                                            });

      const int depth_ii = (ii < loop_depths[b].size()) ? loop_depths[b][ii] : 1;
      int transferred_refs = depth_ii;
      for (size_t qq = ii + 1; qq < pp; ++qq) {
        const RtlExpr& q_inner = UnwrapInsnContainer(asts[qq].pattern);
        if (q_inner.op == RtlOp::kNote || q_inner.op == RtlOp::kCodeLabel ||
            q_inner.op == RtlOp::kBarrier) {
          continue;
        }
        if (CountRegOccurrences(asts[qq].pattern, sregno) > 0) {
          ReplaceRegInExpr(MutableUnwrapInsnContainer(&asts[qq].pattern), sregno, dest_reg);
          const int depth_qq = (qq < loop_depths[b].size()) ? loop_depths[b][qq] : 1;
          transferred_refs += depth_qq;
        }
      }

      mut_end_set->children[1] = dest_reg;
      asts[pp].reg_notes.insert(asts[pp].reg_notes.begin(), RtlRegNote{
                                                                .kind = RtlMachineMode::kRegDead,
                                                                .list_op = RtlOp::kExprList,
                                                                .datum = dest_reg,
                                                            });
      const int depth_pp = (pp < loop_depths[b].size()) ? loop_depths[b][pp] : 1;
      transferred_refs += depth_pp;

      out->sideband.reg_n_sets.try_emplace(chosen_dregno, span_sets);
      out->sideband.reg_n_refs[chosen_dregno] += transferred_refs;
      if (auto sref_it = out->sideband.reg_n_refs.find(sregno);
          sref_it != out->sideband.reg_n_refs.end() && sref_it->second > transferred_refs) {
        sref_it->second -= transferred_refs;
      }
      out->sideband.reg_n_deaths[chosen_dregno] += 1;
      out->sideband.reg_n_deaths[sregno] += 1;
      if (span_calls > 0) {
        out->sideband.reg_n_calls_crossed[chosen_dregno] += span_calls;
        if (auto sc_it = out->sideband.reg_n_calls_crossed.find(sregno);
            sc_it != out->sideband.reg_n_calls_crossed.end()) {
          sc_it->second = std::max(0, sc_it->second - span_calls);
        }
      }
      if (!out->sideband.reg_live_length.contains(chosen_dregno)) {
        out->sideband.reg_live_length[chosen_dregno] = static_cast<int>(pp - ii);
      }
      out->sideband.max_regno = std::max(out->sideband.max_regno, chosen_dregno + 1);
      if (restored_copy2_insns != nullptr) {
        restored_copy2_insns->insert({b, ii});
        restored_copy2_insns->insert({b, pp});
      }
      ii = pp;
    }
  }
}

bool RegExprFlagsAndModeMatch(const RtlExpr& a, const RtlExpr& b) {
  return a.IsReg() && b.IsReg() && a.IsArgPointerReg() == b.IsArgPointerReg() &&
         a.RegNo() == b.RegNo() && a.mode == b.mode && a.raw_mode == b.raw_mode &&
         a.flags.volatil == b.flags.volatil && a.flags.unchanging == b.flags.unchanging &&
         a.flags.in_struct == b.flags.in_struct && a.flags.integrated == b.flags.integrated;
}

// Mirrors MIPS `function_arg` (`config/mips/mips.c:2871-2944`,
// `config/mips/mips.h:1881-1886`, `config/mips/abi64.h:84-102`) and
// `CALL_INSN_FUNCTION_USAGE` (`calls.c:422-433`): when a `CALL_INSN` lacks
// explicit `call_fusage`, conservatively treat ABI argument hard registers
// within the call's argument byte size as implicitly read.
bool ImplicitCallUsesReg(const RtlExpr& pat, int regno, RtlMachineMode mode,
                         const CompilationProfile& profile) {
  if (regno < 0 || regno >= kMipsFirstPseudoRegister) {
    return false;
  }
  const sched_model::MachineModel mm = sched_model::MachineModel::FromProfile(profile);
  bool has_abi64_flag = false;
  for (std::string_view flag : profile.c_flags) {
    if (flag == "-mabi=64" || flag == "-mabi=n32") {
      has_abi64_flag = true;
    } else if (flag == "-mabi=32") {
      has_abi64_flag = false;
    }
  }
  const bool abi64 = has_abi64_flag && mm.MipsIsa() >= 3;
  const int64_t gp_word_bytes = (abi64 || mm.Target64Bit()) ? 8 : 4;
  const int64_t fallback_arg_bytes = abi64 ? 64 : (4 * gp_word_bytes);

  bool saw_call = false;
  int64_t max_arg_bytes = 0;
  pat.Visit([&](const RtlExpr& e) {
    if (e.op == RtlOp::kCall) {
      saw_call = true;
      if (e.children.size() >= 2 && e.children[1].IsConstInt()) {
        max_arg_bytes = std::max(max_arg_bytes, e.children[1].int_val);
      } else {
        max_arg_bytes = std::max(max_arg_bytes, fallback_arg_bytes);
      }
    }
  });
  if (!saw_call || max_arg_bytes <= 0) {
    return false;
  }
  const int span = std::max(1, mm.HardRegNRegs(regno, mode));
  for (int r = regno; r < regno + span; ++r) {
    if (abi64) {
      if (r >= 4 && r <= 11 && static_cast<int64_t>(r - 4) * 8 < max_arg_bytes) {
        return true;
      }
      if (r >= 44 && r <= 51) {
        if (mm.TargetFloat64()) {
          if (static_cast<int64_t>(r - 44) * 8 < max_arg_bytes) {
            return true;
          }
        } else {
          // Without `TARGET_FLOAT64`, odd FPR `r` may be either its own slot or
          // the second 32-bit half of a `DFmode` arg in even FPR `r - 1`.
          const int64_t min_bytes_before = ((r & 1) == 0) ? static_cast<int64_t>(r - 44) * 8
                                                          : static_cast<int64_t>(r - 45) * 8 + 4;
          if (min_bytes_before < max_arg_bytes) {
            return true;
          }
        }
      }
    } else {
      if (r >= 4 && r <= 7 && static_cast<int64_t>(r - 4) * gp_word_bytes < max_arg_bytes) {
        return true;
      }
      // O32 FP args (`mips.c:2871-2902, 2943`): `$f12` (44) >= 4B, `$f13` (45)
      // >= 8B (2nd half of 1st `DF`), `$f14` (46) >= 8B (`bias = 1` for 2nd
      // `SF` at `mips.c:2881-2882` as well as 2nd `DF`), `$f15` (47) >= 16B.
      if (r == 44 && max_arg_bytes >= 4) return true;
      if (r == 45 && max_arg_bytes >= 8) return true;
      if (r == 46 && max_arg_bytes >= 8) return true;
      if (r == 47 && max_arg_bytes >= 16) return true;
    }
  }
  return false;
}

// Verifies that every occurrence of `dest_reg` inside `pn.pattern` can be
// replaced back with `src_reg` so forward `local-alloc.c:766-775`
// (`validate_replace_rtx(src, dest, q)`) reproduces `pn.pattern` bit-exactly.
bool IsReplaceableInCopy1(const RtlPatternAndNotes& pn, const RtlExpr& dest_reg,
                          const RtlExpr& src_reg, const CompilationProfile& profile) {
  const RtlExpr& inner = UnwrapInsnContainer(pn.pattern);
  if (inner.op == RtlOp::kUse || inner.op == RtlOp::kClobber || inner.op == RtlOp::kAsmInput ||
      inner.op == RtlOp::kAsmOperands || inner.op == RtlOp::kUnspecVolatile) {
    return false;
  }
  const int dregno = dest_reg.RegNo();
  const int sregno = src_reg.RegNo();
  if (ContainsCall(pn.pattern)) {
    for (const RtlExpr& fu : pn.call_fusage) {
      if (ExprOverlapsReg(fu, dregno, dest_reg.mode)) {
        return false;
      }
    }
    if (!pn.has_explicit_call_fusage &&
        ImplicitCallUsesReg(pn.pattern, dregno, dest_reg.mode, profile)) {
      return false;
    }
  }

  bool saw_dest = false;
  bool ok = true;
  auto check = [&](const auto& self, const RtlExpr& e, bool inside_subreg) -> void {
    if (!ok) {
      return;
    }
    if (e.op == RtlOp::kAsmInput || e.op == RtlOp::kAsmOperands) {
      ok = false;
      return;
    }
    if (e.IsReg() && !e.IsArgPointerReg()) {
      if (RegsOverlap(e.RegNo(), e.mode, dregno, dest_reg.mode)) {
        if (!RegExprFlagsAndModeMatch(e, dest_reg)) {
          ok = false;
          return;
        }
        if (sregno < kMipsFirstPseudoRegister && inside_subreg) {
          ok = false;
          return;
        }
        saw_dest = true;
      }
      return;
    }
    const bool next_subreg = inside_subreg || (e.op == RtlOp::kSubreg);
    for (const RtlExpr& ch : e.children) {
      self(self, ch, next_subreg);
    }
  };
  check(check, inner, /*inside_subreg=*/false);
  return ok && saw_dest;
}

// Reverses intra-block `optimize_reg_copy_1` propagations (`local-alloc.c:700-857`):
// supports both pseudo and hard-register `sregno`/`dregno` (MIPS does not define
// `SMALL_REGISTER_CLASSES`, `local-alloc.c:712-719`), multi-insn spans `q in (insn, p]`
// (`L755-790`), `dest_death` relocation (`L810-813, 842-846`), `d_length`/`d_n_calls`
// restoration (`L831-832`), and `reg_live_length[sregno]` clamping at `2` (`L824-825`).
struct StrippedMemEquiv {
  size_t block_idx = 0;
  RtlExpr mem_expr;
  absl::btree_set<int> mem_regs;
};

// Mirrors `local-alloc.c:583-599` (`validate_equiv_mem`): returns true iff
// `pn` invalidates `me` when `sregno` does NOT die at `pn`.
bool InsnInvalidatesStrippedMemEquiv(const RtlPatternAndNotes& pn, const StrippedMemEquiv& me,
                                     const sched_model::RegFacts& alias_facts) {
  const bool is_const_call = pn.pattern.flags.unchanging;
  if (ContainsCall(pn.pattern) && !me.mem_expr.flags.unchanging && !is_const_call) {
    return true;
  }
  if (StoreInvalidatesEquivMem(pn.pattern, me.mem_regs, me.mem_expr, alias_facts)) {
    return true;
  }
  for (const RtlRegNote& note : pn.reg_notes) {
    if ((note.kind == RtlMachineMode::kRegDead || note.kind == RtlMachineMode::kRegInc) &&
        note.datum.IsReg() && !note.datum.IsArgPointerReg() &&
        me.mem_regs.contains(note.datum.RegNo())) {
      return true;
    }
  }
  return false;
}

RtlBasicBlock FormatBlockFromAsts(const RtlBasicBlock& base_blk,
                                  const std::vector<RtlPatternAndNotes>& asts) {
  RtlBasicBlock blk = base_blk;
  blk.instructions.resize(asts.size());
  for (size_t i = 0; i < asts.size(); ++i) {
    blk.instructions[i] = FormatGccPrintRtlPatternAndNotes(
        asts[i].pattern, asts[i].reg_notes, asts[i].bracketed_notes, /*call_fusage=*/{});
  }
  blk.SyncRtlInsnsFromInstructions();
  for (size_t i = 0; i < blk.rtl_insns.size() && i < asts.size(); ++i) {
    if (asts[i].has_explicit_call_fusage && !blk.rtl_insns[i].has_explicit_call_fusage) {
      blk.rtl_insns[i].has_explicit_call_fusage = true;
      blk.rtl_insns[i].call_fusage = asts[i].call_fusage;
    }
  }
  return blk;
}

bool IsBlockSched1Achievable(const RtlBasicBlock& base_blk, size_t block_idx,
                             const std::vector<RtlPatternAndNotes>& asts,
                             const sched_model::RegFacts& facts,
                             const sched_model::MachineModel& mm,
                             const absl::btree_set<int>& live_at_end) {
  const RtlBasicBlock formatted = FormatBlockFromAsts(base_blk, asts);
  const sched_model::ParsedSchedRegion region =
      sched_model::ParseBlockForSchedModel(formatted, block_idx, sched_model::Phase::kSched1);
  if (!region.valid || region.sched_block.size() <= 1) {
    return true;
  }
  // Exact O(N) pre-check before full `InvertBlockOrder` BFS: if there are no
  // unpaired `REG_LIBCALL` blocks and `RunForcedReplay` hits a strict non-LUID
  // priority/readiness conflict (`had_conflict == true`) even after relaxing
  // `sched.c:1740` pending-flush and `sched.c:1704` call-artifact edges, no
  // LUID permutation can realize `region.sched_block`.
  std::vector<sched_model::Insn> expanded;
  sched_model::RegFacts expanded_facts;
  if (!sched_model::detail::TryExpandUnpairedNoConflictRetvalForSched1(
          region.sched_block, facts, &expanded, &expanded_facts)) {
    const sched_model::DepGraph g =
        sched_model::Analyze(region.sched_block, facts, mm, sched_model::Phase::kSched1);
    const sched_model::ScheduleResult fwd = sched_model::Schedule(
        region.sched_block, g, facts, mm, sched_model::Phase::kSched1, live_at_end);
    bool is_identity = (fwd.order.size() == region.sched_block.size());
    for (size_t idx = 0; is_identity && idx < fwd.order.size(); ++idx) {
      if (fwd.order[idx] != static_cast<int>(idx)) {
        is_identity = false;
      }
    }
    if (is_identity) {
      return true;
    }
    if (sched_model::detail::RunForcedReplay(region.sched_block, g, facts, mm,
                                             sched_model::Phase::kSched1, live_at_end)
            .had_conflict) {
      sched_model::DepGraph relaxed = sched_model::detail::AnalyzeWithoutPendingListFlushCap(
          region.sched_block, facts, mm, sched_model::Phase::kSched1);
      for (int cons = 0; cons < static_cast<int>(region.sched_block.size()); ++cons) {
        auto& links = relaxed.log_links[static_cast<size_t>(cons)];
        links.erase(std::remove_if(links.begin(), links.end(),
                                   [&](const sched_model::Link& l) {
                                     return sched_model::detail::IsPureSched1704CallArtifactEdge(
                                         region.sched_block, relaxed, l.target, cons, mm);
                                   }),
                    links.end());
      }
      if (sched_model::detail::RunForcedReplay(region.sched_block, relaxed, facts, mm,
                                               sched_model::Phase::kSched1, live_at_end)
              .had_conflict) {
        return false;
      }
    }
  }
  return sched_model::IsAchievable(region.sched_block, facts, mm, sched_model::Phase::kSched1,
                                   live_at_end);
}

struct Sched1AchievabilityState {
  bool initialized = false;
  sched_model::MachineModel mm;
  sched_model::RegFacts facts;
  size_t block_idx = static_cast<size_t>(-1);
  absl::btree_set<int> live_at_end;
  std::optional<bool> cur_block_achievable;
};

// When `-fschedule-insns` (`toplev.c:3028`) ran before `update_equiv_regs`,
// `optimize_reg_copy_1` (`local-alloc.c:700-857`) is many-to-one on copies
// `(set dest src) (REG_DEAD src); use(dest)`: reversing a copy that `sched1`
// relied on for a RAW/WAR dependence can move the block outside `Image(sched1)`.
// Reject any candidate reversal that transitions a `sched1`-achievable block
// to a `sched1`-unachievable block.
bool CandidatePreservesSched1Achievability(
    const RtlControlFlowGraph& out, const std::vector<std::vector<RtlPatternAndNotes>>& block_asts,
    size_t b, size_t copy_idx, const std::vector<RtlPatternAndNotes>& cand_asts,
    const CompilationProfile& profile, bool runs_sched1, int sregno, int n_calls, int dregno,
    int d_n_calls, Sched1AchievabilityState* state) {
  if (!runs_sched1) {
    return true;
  }
  if (!state->initialized) {
    state->mm = sched_model::MachineModel::FromProfile(profile);
    RtlControlFlowGraph snap = out;
    for (size_t bi = 0; bi < block_asts.size() && bi < snap.rpo_blocks.size(); ++bi) {
      snap.rpo_blocks[bi] = FormatBlockFromAsts(out.rpo_blocks[bi], block_asts[bi]);
    }
    state->facts = sched_model::RegFacts::FromCfg(snap, profile, sched_model::Phase::kSched1);
    state->initialized = true;
  }
  if (state->block_idx != b) {
    state->block_idx = b;
    state->cur_block_achievable.reset();
    state->live_at_end.clear();
    auto add_live_from = [&](size_t succ) {
      if (const auto it = out.sideband.basic_block_live_at_start.find(static_cast<int>(succ));
          it != out.sideband.basic_block_live_at_start.end()) {
        state->live_at_end.insert(it->second.begin(), it->second.end());
      }
    };
    for (size_t succ : out.rpo_blocks[b].successors) {
      add_live_from(succ);
    }
    for (size_t target : out.rpo_blocks[b].addr_vec_targets) {
      add_live_from(target);
    }
  }
  if (!state->cur_block_achievable.has_value()) {
    state->cur_block_achievable = IsBlockSched1Achievable(
        out.rpo_blocks[b], b, block_asts[b], state->facts, state->mm, state->live_at_end);
  }
  sched_model::RegFacts cand_facts = state->facts;
  if (sregno >= kMipsFirstPseudoRegister && n_calls > 0) {
    cand_facts.reg_n_calls_crossed[sregno] += n_calls;
  }
  if (dregno >= kMipsFirstPseudoRegister && d_n_calls > 0) {
    cand_facts.reg_n_calls_crossed[dregno] -= d_n_calls;
  }
  if (*state->cur_block_achievable) {
    return IsBlockSched1Achievable(out.rpo_blocks[b], b, cand_asts, cand_facts, state->mm,
                                   state->live_at_end);
  }
  if (IsBlockSched1Achievable(out.rpo_blocks[b], b, cand_asts, cand_facts, state->mm,
                              state->live_at_end)) {
    return true;
  }
  // When the current block is not yet `kSched1`-achievable (e.g., before Stage 3
  // guidance has finished converging), never speculatively rewrite a pseudo back
  // to a hard register (`sregno < kMipsFirstPseudoRegister`) unless doing so
  // directly restores `kSched1` achievability: extending a hard ABI/arg register
  // live range across an unconverged block distorts `kSched1` dependencies and
  // poisons Stage 6 guidance. For pseudo-to-pseudo copies, require a strict
  // `kSched1` replay improvement without inverting `copy_idx` vs rewritten uses.
  if (sregno < kMipsFirstPseudoRegister) {
    return false;
  }
  auto eval_sched1 =
      [&](const std::vector<RtlPatternAndNotes>& asts, const sched_model::RegFacts& f,
          bool check_copy_before_uses) -> std::pair<bool, std::pair<size_t, size_t>> {
    const RtlBasicBlock blk = FormatBlockFromAsts(out.rpo_blocks[b], asts);
    const sched_model::ParsedSchedRegion reg =
        sched_model::ParseBlockForSchedModel(blk, b, sched_model::Phase::kSched1);
    if (!reg.valid || reg.sched_block.size() <= 1 || reg.has_mid_block_loop_barrier) {
      return {true, {0, 0}};
    }
    const sched_model::DepGraph g =
        sched_model::Analyze(reg.sched_block, f, state->mm, sched_model::Phase::kSched1);
    const sched_model::detail::ForcedReplayResult fr = sched_model::detail::RunForcedReplay(
        reg.sched_block, g, f, state->mm, sched_model::Phase::kSched1, state->live_at_end,
        /*continue_on_conflict=*/true);
    const sched_model::ScheduleResult sr = sched_model::Schedule(
        reg.sched_block, g, f, state->mm, sched_model::Phase::kSched1, state->live_at_end);
    size_t diffs = 0;
    for (size_t i = 0; i < sr.order.size(); ++i) {
      if (sr.order[i] != static_cast<int>(i)) ++diffs;
    }
    bool order_ok = true;
    if (check_copy_before_uses && sr.order.size() == reg.sched_orig_indices.size()) {
      absl::btree_map<size_t, size_t> sched_pos_by_orig;
      for (size_t p = 0; p < sr.order.size(); ++p) {
        const size_t si = static_cast<size_t>(sr.order[p]);
        if (si < reg.sched_orig_indices.size()) {
          sched_pos_by_orig[reg.sched_orig_indices[si]] = p;
        }
      }
      if (const auto cit = sched_pos_by_orig.find(copy_idx); cit != sched_pos_by_orig.end()) {
        for (size_t k = copy_idx + 1; k < cand_asts.size() && k < block_asts[b].size(); ++k) {
          if (cand_asts[k].pattern != block_asts[b][k].pattern) {
            if (const auto uit = sched_pos_by_orig.find(k);
                uit != sched_pos_by_orig.end() && uit->second < cit->second) {
              order_ok = false;
              break;
            }
          }
        }
      }
    }
    return {order_ok, {fr.had_conflict ? size_t{1} : size_t{0}, diffs}};
  };
  const auto [cand_order_ok, cand_score] = eval_sched1(cand_asts, cand_facts, true);
  if (!cand_order_ok) {
    return false;
  }
  const auto [cur_ok_unused, cur_score] = eval_sched1(block_asts[b], state->facts, false);
  (void)cur_ok_unused;
  return cand_score < cur_score;
}

struct Copy1SpanStep {
  size_t idx = 0;
  bool is_call = false;
  bool uses_dest = false;
  bool replaceable = false;
  int dest_dead_idx = -1;
  bool dest_dead_mode_matches = false;
};

// Returns true iff any register overlapping `(regno, mode)` is read after
// `after_idx` in block `b` before being killed (or is live-out of block `b`).
bool IsRegLiveAfterInsnInBlock(const RtlControlFlowGraph& out, size_t b,
                               const std::vector<RtlPatternAndNotes>& asts, size_t after_idx,
                               int regno, RtlMachineMode mode, const CompilationProfile& profile) {
  for (size_t jj = after_idx + 1; jj < asts.size(); ++jj) {
    const RtlPatternAndNotes& pn = asts[jj];
    const RtlExpr& inner = UnwrapInsnContainer(pn.pattern);
    if (inner.op == RtlOp::kNote || inner.op == RtlOp::kCodeLabel || inner.op == RtlOp::kBarrier) {
      continue;
    }
    bool reads = false;
    auto scan_reads = [&](const auto& self, const RtlExpr& e, bool is_set_dst) -> void {
      if (reads) {
        return;
      }
      if (e.op == RtlOp::kSet && e.children.size() == 2) {
        self(self, e.children[0], /*is_set_dst=*/true);
        self(self, e.children[1], /*is_set_dst=*/false);
        return;
      }
      if (e.op == RtlOp::kClobber) {
        if (!e.children.empty() && e.children[0].op == RtlOp::kMem) {
          self(self, e.children[0], /*is_set_dst=*/false);
        }
        return;
      }
      if (is_set_dst && e.IsReg()) {
        return;
      }
      if (is_set_dst && e.op == RtlOp::kSubreg && !e.children.empty() && e.children[0].IsReg()) {
        return;
      }
      if (e.IsReg() && !e.IsArgPointerReg() && RegsOverlap(e.RegNo(), e.mode, regno, mode)) {
        reads = true;
        return;
      }
      for (const RtlExpr& ch : e.children) {
        self(self, ch, /*is_set_dst=*/false);
      }
    };
    if (inner.IsParallel()) {
      for (const RtlExpr& elem : inner.children) {
        scan_reads(scan_reads, elem, /*is_set_dst=*/false);
      }
    } else {
      scan_reads(scan_reads, inner, /*is_set_dst=*/false);
    }
    for (const RtlExpr& fu : pn.call_fusage) {
      if (fu.op == RtlOp::kUse && !fu.children.empty() &&
          ExprOverlapsReg(fu.children[0], regno, mode)) {
        reads = true;
      }
    }
    if (!reads && !pn.has_explicit_call_fusage && ContainsCall(pn.pattern) &&
        ImplicitCallUsesReg(pn.pattern, regno, mode, profile)) {
      reads = true;
    }
    if (reads) {
      return true;
    }
    if (RegSetInInsn(pn, regno, mode)) {
      return false;
    }
  }
  const int span = HardRegSpanForMode(regno, mode);
  auto check_target = [&](size_t succ) -> bool {
    const auto it = out.sideband.basic_block_live_at_start.find(static_cast<int>(succ));
    if (it == out.sideband.basic_block_live_at_start.end()) {
      return false;
    }
    for (int k = 0; k < span; ++k) {
      if (it->second.contains(regno + k)) {
        return true;
      }
    }
    return false;
  };
  for (size_t succ : out.rpo_blocks[b].successors) {
    if (check_target(succ)) {
      return true;
    }
  }
  for (size_t target : out.rpo_blocks[b].addr_vec_targets) {
    if (check_target(target)) {
      return true;
    }
  }
  return false;
}

// Mirrors `local-alloc.c:559-603, 1019-1055`: returns true iff leaving
// `REG_DEAD sregno` in `asts` would cause forward `update_equiv_regs` Pass 1
// to attach a `REG_EQUIV (MEM)` note onto `sregno`'s single-set `MEM`-load
// initializing insn in block `b` when no `REG_EQUIV` note was originally there.
// (Note: the store-equiv arm at `local-alloc.c:990-1000` cannot spuriously fire
// when `REG_DEAD sregno` sits at `copy_idx > st_idx`, because `validate_equiv_mem`
// calls `note_stores` on `st_idx` itself with `true_dependence(dest, dest) == 1`
// before reaching `copy_idx`.)
bool WouldSpuriouslyAttachMemEquivInBlock(
    const RtlControlFlowGraph& out, const std::vector<std::vector<RtlPatternAndNotes>>& block_asts,
    size_t b, size_t copy_idx, int sregno, RtlMachineMode src_mode,
    const std::vector<RtlPatternAndNotes>& asts,
    const absl::btree_map<int, std::vector<StrippedMemEquiv>>& stripped_mem_equivs,
    const sched_model::RegFacts& alias_facts) {
  if (sregno < kMipsFirstPseudoRegister || stripped_mem_equivs.contains(sregno)) {
    return false;
  }
  // `local-alloc.c:1051`: requires `reg_basic_block[sregno] >= 0`.
  for (const auto& [_, live_set] : out.sideband.basic_block_live_at_start) {
    if (live_set.contains(sregno)) {
      return false;
    }
  }
  for (size_t ob = 0; ob < block_asts.size(); ++ob) {
    if (ob == b) {
      continue;
    }
    for (const RtlPatternAndNotes& pn : block_asts[ob]) {
      if (ExprOverlapsReg(pn.pattern, sregno, src_mode)) {
        return false;
      }
    }
  }
  // `local-alloc.c:1021`: requires `reg_n_sets[sregno] == 1`.
  if (const auto sit = out.sideband.reg_n_sets.find(sregno);
      sit != out.sideband.reg_n_sets.end() && sit->second != 1) {
    return false;
  }
  int set_count = 0;
  std::optional<size_t> init_idx;
  const RtlExpr* init_set = nullptr;
  for (size_t idx = 0; idx < asts.size(); ++idx) {
    if (RegSetInInsn(asts[idx], sregno, src_mode)) {
      ++set_count;
      if (set_count > 1) {
        return false;
      }
      if (idx < copy_idx) {
        const RtlExpr* set = FindSingleSet(asts[idx].pattern);
        if (set != nullptr && set->SetDest().IsReg() && set->SetDest().RegNo() == sregno) {
          init_idx = idx;
          init_set = set;
        }
      }
    }
  }
  if (!init_idx.has_value()) {
    return false;
  }
  const RtlPatternAndNotes& init_pn = asts[*init_idx];
  for (const RtlRegNote& note : init_pn.reg_notes) {
    if (note.kind == RtlMachineMode::kRegEquiv ||
        (note.kind == RtlMachineMode::kRegEqual && IsConstantP(note.datum))) {
      return false;
    }
  }
  // `local-alloc.c:1051-1055`: load from `MEM` with no existing `REG_EQUIV`.
  const RtlExpr& init_src = init_set->SetSrc();
  return init_src.op == RtlOp::kMem &&
         CanValidateEquivMem(asts, *init_idx, sregno, init_src, alias_facts);
}

// Reverses `optimize_reg_copy_1` `dest_death` relocation (`local-alloc.c:810-813,
// 831-832, 842-846`) on `steps.back()` when `REG_DEAD dest` sits at `index 0`
// and an earlier active insn `q_dest in (ii, p)` retains a use of `dest`.
bool TryReverseCopy1DestDeath(
    RtlControlFlowGraph* out, std::vector<std::vector<RtlPatternAndNotes>>* block_asts, size_t b,
    size_t ii, int dead_idx, const RtlExpr& dest_reg, const RtlExpr& src_reg,
    const std::vector<Copy1SpanStep>& steps, const std::vector<std::vector<int>>& loop_depths,
    const absl::btree_set<int>& pseudos_with_equiv_note,
    const absl::btree_map<int, std::vector<StrippedMemEquiv>>& stripped_mem_equivs,
    const sched_model::RegFacts& alias_facts, const CompilationProfile& profile, bool runs_sched1,
    bool cur_has_spurious_mem_equiv, bool allow_equiv_fallback,
    Sched1AchievabilityState* sched1_state, bool* out_sched1_rejected = nullptr) {
  if (steps.empty() || steps.back().dest_dead_idx < 0) {
    return false;
  }
  auto& asts = (*block_asts)[b];
  const int dregno = dest_reg.RegNo();
  const int sregno = src_reg.RegNo();
  const size_t p_si = steps.size() - 1;
  const Copy1SpanStep& p_step = steps[p_si];
  const int length = static_cast<int>(p_si + 1);
  if (!p_step.replaceable || p_step.dest_dead_idx != 0 || !p_step.dest_dead_mode_matches ||
      IsRegLiveAfterInsnInBlock(*out, b, asts, p_step.idx, sregno, src_reg.mode, profile)) {
    return false;
  }
  if (sregno >= kMipsFirstPseudoRegister && pseudos_with_equiv_note.contains(sregno)) {
    const auto live_it = out->sideband.reg_live_length.find(sregno);
    if (live_it != out->sideband.reg_live_length.end() && live_it->second > 2 &&
        ((live_it->second + length) % 2) != 0) {
      return false;
    }
  }
  std::optional<size_t> q_dest_si;
  for (size_t k = 0; k < p_si; ++k) {
    if (steps[k].uses_dest && !q_dest_si.has_value()) {
      q_dest_si = k;
    }
    if (steps[k].uses_dest && !steps[k].replaceable) {
      q_dest_si = k;
    }
  }
  if (!q_dest_si.has_value()) {
    return false;
  }

  std::vector<size_t> replace_sis;
  int delta_refs = 0;
  for (size_t k = *q_dest_si + 1; k <= p_si; ++k) {
    if (steps[k].uses_dest) {
      replace_sis.push_back(k);
      const size_t q_idx = steps[k].idx;
      delta_refs += (q_idx < loop_depths[b].size()) ? loop_depths[b][q_idx] : 1;
    }
  }
  if (replace_sis.empty()) {
    return false;
  }

  // Per `local-alloc.c:794-813`: `d_length` counts active insns strictly after
  // `q_dest` up to and including `p`; `d_n_calls` counts `CALL_INSN`s strictly
  // between `q_dest` and `p`.
  const int d_length = static_cast<int>(p_si - *q_dest_si);
  int n_calls = 0;
  for (size_t k = 0; k < p_si; ++k) {
    if (steps[k].is_call) {
      ++n_calls;
    }
  }
  int d_n_calls = 0;
  for (size_t k = *q_dest_si + 1; k < p_si; ++k) {
    if (steps[k].is_call) {
      ++d_n_calls;
    }
  }
  if (dregno >= kMipsFirstPseudoRegister) {
    if (auto dl_it = out->sideband.reg_live_length.find(dregno);
        dl_it != out->sideband.reg_live_length.end() && dl_it->second < d_length) {
      return false;
    }
    if (d_n_calls > 0) {
      auto dc_it = out->sideband.reg_n_calls_crossed.find(dregno);
      if (dc_it == out->sideband.reg_n_calls_crossed.end() || dc_it->second < d_n_calls) {
        return false;
      }
    }
    if (auto dr_it = out->sideband.reg_n_refs.find(dregno);
        dr_it != out->sideband.reg_n_refs.end() && dr_it->second <= delta_refs) {
      return false;
    }
  }

  std::vector<RtlPatternAndNotes> cand_asts = asts;
  for (size_t k : replace_sis) {
    ReplaceRegInExpr(MutableUnwrapInsnContainer(&cand_asts[steps[k].idx].pattern), dregno, src_reg);
  }
  RtlRegNote moved_dest_dead = std::move(cand_asts[p_step.idx].reg_notes[p_step.dest_dead_idx]);
  cand_asts[p_step.idx].reg_notes.erase(cand_asts[p_step.idx].reg_notes.begin() +
                                        p_step.dest_dead_idx);
  InsertRegDeadNoteInAttachDeathsOrder(cand_asts[steps[*q_dest_si].idx], std::move(moved_dest_dead),
                                       &cand_asts[steps[*q_dest_si].idx].reg_notes);

  RtlRegNote moved_src_dead = std::move(cand_asts[ii].reg_notes[dead_idx]);
  cand_asts[ii].reg_notes.erase(cand_asts[ii].reg_notes.begin() + dead_idx);
  InsertRegDeadNoteInAttachDeathsOrder(cand_asts[p_step.idx], std::move(moved_src_dead),
                                       &cand_asts[p_step.idx].reg_notes);

  // When leaving `REG_DEAD sregno` at `ii` would spuriously attach
  // `REG_EQUIV (MEM)` (`local-alloc.c:1051-1055`), only accept candidates that
  // eliminate the spurious attachment; in fallback mode (`allow_equiv_fallback`),
  // bypass the Stage 6 `sched1` filter only after Tier 1 found no
  // `sched1`-achievable eliminating span.
  if (cur_has_spurious_mem_equiv &&
      WouldSpuriouslyAttachMemEquivInBlock(*out, *block_asts, b, ii, sregno, src_reg.mode,
                                           cand_asts, stripped_mem_equivs, alias_facts)) {
    return false;
  }
  if (!allow_equiv_fallback && !CandidatePreservesSched1Achievability(
                                   *out, *block_asts, b, ii, cand_asts, profile, runs_sched1,
                                   sregno, n_calls, dregno, d_n_calls, sched1_state)) {
    if (out_sched1_rejected != nullptr) {
      *out_sched1_rejected = true;
    }
    return false;
  }
  asts = std::move(cand_asts);
  if (sched1_state->initialized) {
    if (sregno >= kMipsFirstPseudoRegister && n_calls > 0) {
      sched1_state->facts.reg_n_calls_crossed[sregno] += n_calls;
    }
    if (dregno >= kMipsFirstPseudoRegister && d_n_calls > 0) {
      sched1_state->facts.reg_n_calls_crossed[dregno] -= d_n_calls;
    }
    if (allow_equiv_fallback ||
        (sched1_state->cur_block_achievable.has_value() && !*sched1_state->cur_block_achievable)) {
      sched1_state->cur_block_achievable.reset();
    }
  }
  if (sregno >= kMipsFirstPseudoRegister) {
    if (auto live_it = out->sideband.reg_live_length.find(sregno);
        live_it != out->sideband.reg_live_length.end()) {
      live_it->second += length;
    }
    if (n_calls > 0) {
      out->sideband.reg_n_calls_crossed[sregno] += n_calls;
    }
    if (auto sref_it = out->sideband.reg_n_refs.find(sregno);
        sref_it != out->sideband.reg_n_refs.end()) {
      sref_it->second += delta_refs;
    }
  }
  if (dregno >= kMipsFirstPseudoRegister) {
    if (auto dl_it = out->sideband.reg_live_length.find(dregno);
        dl_it != out->sideband.reg_live_length.end()) {
      dl_it->second -= d_length;
    }
    if (d_n_calls > 0) {
      out->sideband.reg_n_calls_crossed[dregno] -= d_n_calls;
    }
    if (auto dr_it = out->sideband.reg_n_refs.find(dregno);
        dr_it != out->sideband.reg_n_refs.end()) {
      dr_it->second -= delta_refs;
    }
  }
  return true;
}

// Reverses non-`dest_death` `optimize_reg_copy_1` spans (`local-alloc.c:755-839`),
// selecting the longest span that preserves `sched1` achievability in O(log S).
bool TryReverseCopy1NonDestDeath(
    RtlControlFlowGraph* out, std::vector<std::vector<RtlPatternAndNotes>>* block_asts, size_t b,
    size_t ii, int dead_idx, const RtlExpr& dest_reg, const RtlExpr& src_reg,
    const std::vector<Copy1SpanStep>& steps, const std::vector<std::vector<int>>& loop_depths,
    const absl::btree_set<int>& pseudos_with_equiv_note,
    const absl::btree_map<int, std::vector<StrippedMemEquiv>>& stripped_mem_equivs,
    const sched_model::RegFacts& alias_facts, const CompilationProfile& profile, bool runs_sched1,
    bool cur_has_spurious_mem_equiv, bool allow_equiv_fallback,
    Sched1AchievabilityState* sched1_state, bool* out_sched1_rejected = nullptr) {
  auto& asts = (*block_asts)[b];
  const int dregno = dest_reg.RegNo();
  const int sregno = src_reg.RegNo();

  struct NonDdCandidate {
    size_t p_si = 0;
    int length = 0;
    int n_calls = 0;
    int delta_refs = 0;
    std::vector<size_t> replace_sis;
  };
  std::vector<NonDdCandidate> non_dd_cands;
  bool all_monotonic_prefix = true;
  int running_calls = 0;
  std::vector<size_t> running_replace_sis;
  int running_delta_refs = 0;
  for (size_t p_si = 0; p_si < steps.size(); ++p_si) {
    const Copy1SpanStep& p_step = steps[p_si];
    if (p_step.replaceable) {
      running_replace_sis.push_back(p_si);
      const size_t q_idx = p_step.idx;
      running_delta_refs += (q_idx < loop_depths[b].size()) ? loop_depths[b][q_idx] : 1;
    }
    const int length = static_cast<int>(p_si + 1);
    const int n_calls = running_calls;
    if (p_step.is_call) {
      ++running_calls;
    }
    if (!p_step.replaceable || p_step.dest_dead_idx >= 0 ||
        IsRegLiveAfterInsnInBlock(*out, b, asts, p_step.idx, sregno, src_reg.mode, profile) ||
        !IsRegLiveAfterInsnInBlock(*out, b, asts, p_step.idx, dregno, dest_reg.mode, profile)) {
      continue;
    }
    if (sregno >= kMipsFirstPseudoRegister && pseudos_with_equiv_note.contains(sregno)) {
      const auto live_it = out->sideband.reg_live_length.find(sregno);
      if (live_it != out->sideband.reg_live_length.end() && live_it->second > 2 &&
          ((live_it->second + length) % 2) != 0) {
        continue;
      }
    }
    NonDdCandidate cand;
    cand.p_si = p_si;
    cand.length = length;
    cand.n_calls = n_calls;
    cand.delta_refs = running_delta_refs;
    cand.replace_sis = running_replace_sis;
    if (dregno >= kMipsFirstPseudoRegister) {
      const auto dr_it = out->sideband.reg_n_refs.find(dregno);
      if (dr_it != out->sideband.reg_n_refs.end() && dr_it->second <= cand.delta_refs) {
        const int p_depth = (p_step.idx < loop_depths[b].size()) ? loop_depths[b][p_step.idx] : 1;
        if (dr_it->second <= p_depth) {
          continue;
        }
        cand.replace_sis = {p_si};
        cand.delta_refs = p_depth;
        all_monotonic_prefix = false;
      }
    }
    non_dd_cands.push_back(std::move(cand));
  }
  if (non_dd_cands.empty()) {
    return false;
  }

  auto build_non_dd = [&](const NonDdCandidate& cand, std::vector<RtlPatternAndNotes>* out_cand) {
    *out_cand = asts;
    for (size_t k : cand.replace_sis) {
      ReplaceRegInExpr(MutableUnwrapInsnContainer(&(*out_cand)[steps[k].idx].pattern), dregno,
                       src_reg);
    }
    const size_t p_idx = steps[cand.p_si].idx;
    RtlRegNote moved_src_dead = std::move((*out_cand)[ii].reg_notes[dead_idx]);
    (*out_cand)[ii].reg_notes.erase((*out_cand)[ii].reg_notes.begin() + dead_idx);
    InsertRegDeadNoteInAttachDeathsOrder((*out_cand)[p_idx], std::move(moved_src_dead),
                                         &(*out_cand)[p_idx].reg_notes);
  };
  auto eval_non_dd = [&](const NonDdCandidate& cand,
                         std::vector<RtlPatternAndNotes>* out_cand) -> bool {
    build_non_dd(cand, out_cand);
    return CandidatePreservesSched1Achievability(*out, *block_asts, b, ii, *out_cand, profile,
                                                 runs_sched1, sregno, cand.n_calls, dregno,
                                                 /*d_n_calls=*/0, sched1_state);
  };

  std::optional<size_t> chosen_cand;
  std::vector<RtlPatternAndNotes> chosen_asts;
  bool any_sched1_rejected = false;
  if (runs_sched1 && all_monotonic_prefix && non_dd_cands.size() >= 3 &&
      !cur_has_spurious_mem_equiv && !allow_equiv_fallback) {
    // Test longest span first (1 call in the common achievable case); if it
    // fails, test shortest prefix (2 calls reject unachievable copies in O(1));
    // otherwise binary-search the maximal achievable prefix in O(log S).
    std::vector<RtlPatternAndNotes> probe;
    if (eval_non_dd(non_dd_cands.back(), &probe)) {
      chosen_cand = non_dd_cands.size() - 1;
      chosen_asts = std::move(probe);
    } else if (eval_non_dd(non_dd_cands.front(), &probe)) {
      size_t lo = 0;
      size_t hi = non_dd_cands.size() - 1;
      chosen_cand = 0;
      chosen_asts = std::move(probe);
      while (lo + 1 < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        std::vector<RtlPatternAndNotes> mid_probe;
        if (eval_non_dd(non_dd_cands[mid], &mid_probe)) {
          lo = mid;
          chosen_cand = mid;
          chosen_asts = std::move(mid_probe);
        } else {
          hi = mid;
        }
      }
    } else {
      any_sched1_rejected = true;
    }
  } else {
    for (size_t ci = non_dd_cands.size(); ci-- > 0;) {
      std::vector<RtlPatternAndNotes> probe;
      build_non_dd(non_dd_cands[ci], &probe);
      if (cur_has_spurious_mem_equiv &&
          WouldSpuriouslyAttachMemEquivInBlock(*out, *block_asts, b, ii, sregno, src_reg.mode,
                                               probe, stripped_mem_equivs, alias_facts)) {
        continue;
      }
      if (allow_equiv_fallback ||
          CandidatePreservesSched1Achievability(*out, *block_asts, b, ii, probe, profile,
                                                runs_sched1, sregno, non_dd_cands[ci].n_calls,
                                                dregno, /*d_n_calls=*/0, sched1_state)) {
        chosen_cand = ci;
        chosen_asts = std::move(probe);
        break;
      }
      any_sched1_rejected = true;
    }
  }

  if (!chosen_cand.has_value()) {
    if (any_sched1_rejected && out_sched1_rejected != nullptr) {
      *out_sched1_rejected = true;
    }
    return false;
  }
  const NonDdCandidate& cand = non_dd_cands[*chosen_cand];
  asts = std::move(chosen_asts);
  if (sched1_state->initialized) {
    if (sregno >= kMipsFirstPseudoRegister && cand.n_calls > 0) {
      sched1_state->facts.reg_n_calls_crossed[sregno] += cand.n_calls;
    }
    if (allow_equiv_fallback ||
        (sched1_state->cur_block_achievable.has_value() && !*sched1_state->cur_block_achievable)) {
      sched1_state->cur_block_achievable.reset();
    }
  }
  if (sregno >= kMipsFirstPseudoRegister) {
    if (auto live_it = out->sideband.reg_live_length.find(sregno);
        live_it != out->sideband.reg_live_length.end()) {
      live_it->second += cand.length;
    }
    if (cand.n_calls > 0) {
      out->sideband.reg_n_calls_crossed[sregno] += cand.n_calls;
    }
    if (auto sref_it = out->sideband.reg_n_refs.find(sregno);
        sref_it != out->sideband.reg_n_refs.end()) {
      sref_it->second += cand.delta_refs;
    }
  }
  if (dregno >= kMipsFirstPseudoRegister) {
    if (auto dr_it = out->sideband.reg_n_refs.find(dregno);
        dr_it != out->sideband.reg_n_refs.end() && dr_it->second > cand.delta_refs) {
      dr_it->second -= cand.delta_refs;
    }
  }
  return true;
}

void ReverseOptimizeRegCopy1InBlock(
    size_t b, RtlControlFlowGraph* out, std::vector<std::vector<RtlPatternAndNotes>>* block_asts,
    const std::vector<std::vector<int>>& loop_depths,
    const absl::btree_set<int>& pseudos_with_equiv_note,
    const absl::btree_map<int, std::vector<StrippedMemEquiv>>& stripped_mem_equivs,
    const sched_model::RegFacts& alias_facts, const CompilationProfile& profile, bool runs_sched1,
    const absl::btree_set<std::pair<size_t, size_t>>& restored_copy2_insns,
    bool skip_all_non_forced, std::optional<size_t> skip_only_idx, bool force_all_sched1_rejected,
    std::optional<size_t> force_only_sched1_rejected_idx, Sched1AchievabilityState* sched1_state,
    std::vector<size_t>* out_non_forced_reversed_sites,
    std::vector<size_t>* out_sched1_rejected_sites) {
  auto& asts = (*block_asts)[b];
  if (asts.size() < 2) {
    return;
  }

  // Scan in reverse order so chained `optimize_reg_copy_1` propagations undo
  // in exact reverse execution order.
  for (size_t ii = asts.size() - 1; ii-- > 0;) {
    // Mirrors `local-alloc.c:711, 874-936, 1004-1016`: once
    // `optimize_reg_copy_2` turns the opening and closing copies of a span
    // into self-copies `(set src src)`, `optimize_reg_copy_1` never runs on
    // them, so Pass 3b must not strip `REG_DEAD` off restored `copy_2` ends.
    if (restored_copy2_insns.contains({b, ii})) {
      continue;
    }
    const RtlExpr* copy_set = FindSingleSet(asts[ii].pattern);
    if (copy_set == nullptr) {
      continue;
    }
    const RtlExpr dest_reg = copy_set->SetDest();
    const RtlExpr src_reg = copy_set->SetSrc();
    if (!dest_reg.IsReg() || !src_reg.IsReg() || dest_reg.IsArgPointerReg() ||
        src_reg.IsArgPointerReg()) {
      continue;
    }
    const int dregno = dest_reg.RegNo();
    const int sregno = src_reg.RegNo();
    // `local-alloc.c:711-719`: disallow self-copy, overlapping hard regs,
    // `STACK_POINTER_REGNUM`, or mismatched modes.
    if (dregno == sregno || dregno == kStackPointerRegno || sregno == kStackPointerRegno ||
        dest_reg.mode != src_reg.mode || RegsOverlap(dregno, dest_reg.mode, sregno, src_reg.mode)) {
      continue;
    }
    // Do not disturb copies carrying `REG_EQUIV`/`REG_EQUAL` notes.
    bool has_equiv_or_equal = false;
    for (const RtlRegNote& note : asts[ii].reg_notes) {
      if (note.kind == RtlMachineMode::kRegEquiv || note.kind == RtlMachineMode::kRegEqual) {
        has_equiv_or_equal = true;
        break;
      }
    }
    if (has_equiv_or_equal) {
      continue;
    }
    // `local-alloc.c:740-741`: `REG_DEAD` note for `src` must have exact mode.
    const int dead_idx = FindRegDeadNoteIndex(asts[ii].reg_notes, sregno);
    if (dead_idx < 0 || asts[ii].reg_notes[dead_idx].datum.mode != src_reg.mode) {
      continue;
    }
    // `local-alloc.c:824-825`: if `optimize_reg_copy_1` ran on pseudo `sregno`,
    // its post-pass `reg_live_length[sregno]` is clamped to `>= 2`.
    if (sregno >= kMipsFirstPseudoRegister) {
      const auto live_it = out->sideband.reg_live_length.find(sregno);
      if (live_it != out->sideband.reg_live_length.end() && live_it->second < 2) {
        continue;
      }
    }

    // If Pass 2 stripped a `validate_equiv_mem` `REG_EQUIV (MEM)` note on
    // `sregno` in this block, moving `REG_DEAD sregno` past `ii` requires
    // `validate_equiv_mem` (`local-alloc.c:559-603`) to still succeed when
    // forward `update_equiv_regs` re-runs before reaching `copy_insn`.
    const std::vector<StrippedMemEquiv>* src_mem_equivs = nullptr;
    if (auto me_it = stripped_mem_equivs.find(sregno); me_it != stripped_mem_equivs.end()) {
      src_mem_equivs = &me_it->second;
    }
    auto invalidates_src_mem_equiv = [&](const RtlPatternAndNotes& pn) -> bool {
      if (src_mem_equivs == nullptr) {
        return false;
      }
      for (const StrippedMemEquiv& me : *src_mem_equivs) {
        if (me.block_idx == b && InsnInvalidatesStrippedMemEquiv(pn, me, alias_facts)) {
          return true;
        }
      }
      return false;
    };
    if (invalidates_src_mem_equiv(asts[ii])) {
      continue;
    }

    const bool cur_has_spurious_mem_equiv = WouldSpuriouslyAttachMemEquivInBlock(
        *out, *block_asts, b, ii, sregno, src_reg.mode, asts, stripped_mem_equivs, alias_facts);
    if (!cur_has_spurious_mem_equiv &&
        (skip_all_non_forced || (skip_only_idx.has_value() && ii == *skip_only_idx))) {
      continue;
    }

    std::vector<Copy1SpanStep> steps;
    for (size_t pp = ii + 1; pp < asts.size(); ++pp) {
      const RtlPatternAndNotes& cand_pn = asts[pp];
      const RtlExpr& cand_inner = UnwrapInsnContainer(cand_pn.pattern);
      // `local-alloc.c:723-727`: stop at labels, jumps, and loop notes.
      if (cand_inner.op == RtlOp::kCodeLabel || IsTerminatorJumpPattern(cand_pn.pattern)) {
        break;
      }
      if (pp < out->rpo_blocks[b].instructions.size()) {
        if (std::optional<RtlLoopNoteKind> lk =
                ParseRtlLoopNoteKind(out->rpo_blocks[b].instructions[pp]);
            lk.has_value() &&
            (*lk == RtlLoopNoteKind::kLoopBeg || *lk == RtlLoopNoteKind::kLoopEnd)) {
          break;
        }
      }
      if (cand_inner.op == RtlOp::kNote || cand_inner.op == RtlOp::kBarrier) {
        continue;
      }
      // `local-alloc.c:732-736`, `rtlanal.c:444-473`: stop if `src` or `dest`
      // is set/clobbered (including `CALL_INSN` for hard regs), or if `src` is
      // mentioned/killed anywhere in `(ii, pp]`.
      if (RegSetInInsn(cand_pn, sregno, src_reg.mode) ||
          RegSetInInsn(cand_pn, dregno, dest_reg.mode) ||
          ExprOverlapsReg(cand_pn.pattern, sregno, src_reg.mode)) {
        break;
      }
      if (cand_inner.op == RtlOp::kUse && ExprOverlapsReg(cand_inner, dregno, dest_reg.mode)) {
        break;
      }
      // Hard-reg `src` also stops if `dead_or_set_p(pp, src)` (`local-alloc.c:853-855`).
      if (sregno < kMipsFirstPseudoRegister) {
        bool kills_src = false;
        for (const RtlRegNote& note : cand_pn.reg_notes) {
          if ((note.kind == RtlMachineMode::kRegDead || note.kind == RtlMachineMode::kRegUnused) &&
              note.datum.IsReg() && !note.datum.IsArgPointerReg() &&
              RegsOverlap(note.datum.RegNo(), note.datum.mode, sregno, src_reg.mode)) {
            kills_src = true;
            break;
          }
        }
        if (kills_src) {
          break;
        }
      }

      const bool is_call = ContainsCall(cand_pn.pattern);
      const bool uses_dest = ExprOverlapsReg(cand_pn.pattern, dregno, dest_reg.mode);
      const bool replaceable =
          uses_dest && IsReplaceableInCopy1(cand_pn, dest_reg, src_reg, profile);
      const int d_dead = FindRegDeadNoteIndex(cand_pn.reg_notes, dregno);
      const bool d_dead_exact =
          d_dead >= 0 && cand_pn.reg_notes[d_dead].datum.mode == dest_reg.mode;
      steps.push_back(Copy1SpanStep{
          .idx = pp,
          .is_call = is_call,
          .uses_dest = uses_dest,
          .replaceable = replaceable,
          .dest_dead_idx = d_dead,
          .dest_dead_mode_matches = d_dead_exact,
      });
      // `local-alloc.c:580-599`: `validate_equiv_mem` returns 1 at `REG_DEAD`
      // BEFORE checking `CALL_INSN` / `note_stores` on `pp`, so `pp` itself
      // may be an endpoint, but we must NOT scan past an invalidating insn.
      if (d_dead >= 0 || invalidates_src_mem_equiv(cand_pn)) {
        break;
      }
    }

    // Tier 1: prefer any span (`dest_death`, then `non_dest_death`) that
    // preserves `sched1` achievability (and eliminates any spurious
    // `REG_EQUIV (MEM)` attachment on replay).
    bool reversed = false;
    bool dest_sched1_rejected = false;
    bool non_dd_sched1_rejected = false;
    if (TryReverseCopy1DestDeath(out, block_asts, b, ii, dead_idx, dest_reg, src_reg, steps,
                                 loop_depths, pseudos_with_equiv_note, stripped_mem_equivs,
                                 alias_facts, profile, runs_sched1, cur_has_spurious_mem_equiv,
                                 /*allow_equiv_fallback=*/false, sched1_state,
                                 &dest_sched1_rejected)) {
      reversed = true;
    } else if (TryReverseCopy1NonDestDeath(
                   out, block_asts, b, ii, dead_idx, dest_reg, src_reg, steps, loop_depths,
                   pseudos_with_equiv_note, stripped_mem_equivs, alias_facts, profile, runs_sched1,
                   cur_has_spurious_mem_equiv,
                   /*allow_equiv_fallback=*/false, sched1_state, &non_dd_sched1_rejected)) {
      reversed = true;
    } else if (cur_has_spurious_mem_equiv) {
      // Tier 2: only when no `sched1`-preserving span exists and leaving
      // `REG_DEAD sregno` at `ii` would spuriously attach `REG_EQUIV (MEM)`
      // (`local-alloc.c:1051-1055`), fall back to Stage 5 soundness reversal.
      if (TryReverseCopy1DestDeath(out, block_asts, b, ii, dead_idx, dest_reg, src_reg, steps,
                                   loop_depths, pseudos_with_equiv_note, stripped_mem_equivs,
                                   alias_facts, profile, runs_sched1,
                                   /*cur_has_spurious_mem_equiv=*/true,
                                   /*allow_equiv_fallback=*/true, sched1_state)) {
        reversed = true;
      } else if (TryReverseCopy1NonDestDeath(out, block_asts, b, ii, dead_idx, dest_reg, src_reg,
                                             steps, loop_depths, pseudos_with_equiv_note,
                                             stripped_mem_equivs, alias_facts, profile, runs_sched1,
                                             /*cur_has_spurious_mem_equiv=*/true,
                                             /*allow_equiv_fallback=*/true, sched1_state)) {
        reversed = true;
      }
    } else if (dest_sched1_rejected || non_dd_sched1_rejected) {
      // Valid `optimize_reg_copy_1` reversal (`local-alloc.c:755-839`) vetoed
      // solely because the current upstream `sched2` order does not yet
      // replay under `kSched1`. Record the site so Stage 5 exposes a bounded
      // alternative allowing Stage 6 `kSched1` replay to guide upstream order.
      if (out_sched1_rejected_sites != nullptr) {
        out_sched1_rejected_sites->push_back(ii);
      }
      if (force_all_sched1_rejected ||
          (force_only_sched1_rejected_idx.has_value() && ii == *force_only_sched1_rejected_idx)) {
        if (TryReverseCopy1DestDeath(out, block_asts, b, ii, dead_idx, dest_reg, src_reg, steps,
                                     loop_depths, pseudos_with_equiv_note, stripped_mem_equivs,
                                     alias_facts, profile, runs_sched1,
                                     /*cur_has_spurious_mem_equiv=*/false,
                                     /*allow_equiv_fallback=*/true, sched1_state)) {
          reversed = true;
        } else if (TryReverseCopy1NonDestDeath(out, block_asts, b, ii, dead_idx, dest_reg, src_reg,
                                               steps, loop_depths, pseudos_with_equiv_note,
                                               stripped_mem_equivs, alias_facts, profile,
                                               runs_sched1, /*cur_has_spurious_mem_equiv=*/false,
                                               /*allow_equiv_fallback=*/true, sched1_state)) {
          reversed = true;
        }
      }
    }
    if (reversed && !cur_has_spurious_mem_equiv && !dest_sched1_rejected &&
        !non_dd_sched1_rejected && out_non_forced_reversed_sites != nullptr) {
      out_non_forced_reversed_sites->push_back(ii);
    }
  }
}

void ReverseOptimizeRegCopy1(
    RtlControlFlowGraph* out, std::vector<std::vector<RtlPatternAndNotes>>* block_asts,
    const std::vector<std::vector<int>>& loop_depths,
    const absl::btree_set<int>& pseudos_with_equiv_note,
    const absl::btree_map<int, std::vector<StrippedMemEquiv>>& stripped_mem_equivs,
    const sched_model::RegFacts& alias_facts, const CompilationProfile& profile, bool runs_sched1,
    const absl::btree_set<std::pair<size_t, size_t>>& restored_copy2_insns,
    const StageAssignments& assignments, std::vector<ChoicePoint>* out_choices) {
  Sched1AchievabilityState sched1_state;
  for (size_t b = 0; b < block_asts->size(); ++b) {
    if ((*block_asts)[b].size() < 2) {
      continue;
    }
    const uint64_t choice_id = kStage5Copy1ChoicePrefix | static_cast<uint64_t>(b);
    const size_t alt = LookupChoiceAssignment(assignments, choice_id);
    std::vector<size_t> non_forced_sites;
    std::vector<size_t> sched1_rejected_sites;
    bool alt0_sched1_achievable = true;
    if (alt == 0) {
      ReverseOptimizeRegCopy1InBlock(
          b, out, block_asts, loop_depths, pseudos_with_equiv_note, stripped_mem_equivs,
          alias_facts, profile, runs_sched1, restored_copy2_insns, /*skip_all_non_forced=*/false,
          /*skip_only_idx=*/std::nullopt, /*force_all_sched1_rejected=*/false,
          /*force_only_sched1_rejected_idx=*/std::nullopt, &sched1_state,
          out_choices != nullptr ? &non_forced_sites : nullptr,
          out_choices != nullptr ? &sched1_rejected_sites : nullptr);
      if (runs_sched1 && sched1_state.block_idx == b &&
          sched1_state.cur_block_achievable.has_value() && !*sched1_state.cur_block_achievable) {
        alt0_sched1_achievable = false;
      }
    } else {
      // Probe the default (`alt == 0`) set of non-forced reversible and
      // `sched1`-rejected sites for block `b` so emitted `ChoicePoint`s and
      // single-site indices stay invariant across backtracking assignments
      // (`local-alloc.c:700-857`). Save/restore only `out->sideband` and
      // `(*block_asts)[b]` rather than cloning the entire CFG.
      RtlSidebandState saved_sideband = out->sideband;
      std::vector<RtlPatternAndNotes> saved_blk_asts = (*block_asts)[b];
      Sched1AchievabilityState probe_sched1;
      ReverseOptimizeRegCopy1InBlock(
          b, out, block_asts, loop_depths, pseudos_with_equiv_note, stripped_mem_equivs,
          alias_facts, profile, runs_sched1, restored_copy2_insns, /*skip_all_non_forced=*/false,
          /*skip_only_idx=*/std::nullopt, /*force_all_sched1_rejected=*/false,
          /*force_only_sched1_rejected_idx=*/std::nullopt, &probe_sched1, &non_forced_sites,
          &sched1_rejected_sites);
      if (runs_sched1 && probe_sched1.block_idx == b &&
          probe_sched1.cur_block_achievable.has_value() && !*probe_sched1.cur_block_achievable) {
        alt0_sched1_achievable = false;
      }
      out->sideband = std::move(saved_sideband);
      (*block_asts)[b] = std::move(saved_blk_asts);

      const size_t k = non_forced_sites.size();
      const size_t r = sched1_rejected_sites.size();
      const size_t skip_alts =
          (k == 0) ? 1 : ((k == 1) ? 2 : (2 + std::min<size_t>(k, kMaxStage5SingleSiteSkipAlts)));
      const size_t single_force_alts =
          (r <= 1) ? 0 : std::min<size_t>(r, kMaxStage5SingleSiteForceAlts);

      bool skip_all = false;
      std::optional<size_t> skip_only;
      bool force_all = false;
      std::optional<size_t> force_only;
      if (k > 0 && alt == 1) {
        skip_all = true;
      } else if (k >= 2 && alt >= 2 && alt < skip_alts) {
        skip_only = non_forced_sites[alt - 2];
      } else if (r > 0 && alt >= skip_alts) {
        const size_t force_offset = alt - skip_alts;
        if (force_offset < single_force_alts) {
          force_only = sched1_rejected_sites[force_offset];
        } else {
          force_all = true;
        }
      }
      ReverseOptimizeRegCopy1InBlock(
          b, out, block_asts, loop_depths, pseudos_with_equiv_note, stripped_mem_equivs,
          alias_facts, profile, runs_sched1, restored_copy2_insns, skip_all, skip_only, force_all,
          force_only, &sched1_state, /*out_non_forced_reversed_sites=*/nullptr,
          /*out_sched1_rejected_sites=*/nullptr);
    }
    // Emit `stage5_copy1_b<b>` only when block `b` is already `kSched1`-achievable
    // (or `sched1` is disabled): on an unconverged `kSched1`-unachievable block,
    // `alt == 0` only reversed copies that strictly improved `kSched1` replay, so
    // skipping them cannot restore `kSched1` achievability and would multiply
    // upstream Stage 2/3 search.
    const size_t k = non_forced_sites.size();
    const size_t r = sched1_rejected_sites.size();
    const size_t skip_alts =
        (k == 0) ? 1 : ((k == 1) ? 2 : (2 + std::min<size_t>(k, kMaxStage5SingleSiteSkipAlts)));
    const size_t single_force_alts =
        (r <= 1) ? 0 : std::min<size_t>(r, kMaxStage5SingleSiteForceAlts);
    const size_t force_alts = (r == 0) ? 0 : (single_force_alts + 1);
    const size_t num_alts = skip_alts + force_alts;
    if (out_choices != nullptr && alt0_sched1_achievable && num_alts > 1) {
      ChoicePoint cp;
      cp.stage = PipelineStage::kStage5LregLocalAlloc;
      cp.choice_id = choice_id;
      cp.scope.block_indices.insert(b);
      cp.num_alternatives = num_alts;
      cp.debug_label = absl::StrCat("stage5_copy1_b", b);
      out_choices->push_back(std::move(cp));
    }
  }
}

}  // namespace

absl::StatusOr<RtlControlFlowGraph> InvertUpdateEquivRegsWithChoices(
    const RtlControlFlowGraph& lreg_cfg, const CompilationProfile& profile,
    const StageAssignments& assignments, std::vector<ChoicePoint>* out_choices) {
  if (lreg_cfg.rpo_blocks.empty()) {
    return absl::InvalidArgumentError("InvertUpdateEquivRegs: input CFG has no basic blocks");
  }

  const size_t initial_num_blocks = lreg_cfg.rpo_blocks.size();
  absl::Status sideband_status = ValidateSideband(lreg_cfg.sideband);
  if (!sideband_status.ok()) {
    return sideband_status;
  }

  for (size_t b = 0; b < initial_num_blocks; ++b) {
    const RtlBasicBlock& blk = lreg_cfg.rpo_blocks[b];
    for (size_t succ : blk.successors) {
      if (succ >= initial_num_blocks) {
        return absl::InvalidArgumentError(absl::StrCat("InvertUpdateEquivRegs: block ", b,
                                                       " has out-of-bounds successor ", succ,
                                                       " (num_blocks=", initial_num_blocks, ")"));
      }
    }
    for (size_t target : blk.addr_vec_targets) {
      if (target >= initial_num_blocks) {
        return absl::InvalidArgumentError(
            absl::StrCat("InvertUpdateEquivRegs: block ", b, " has out-of-bounds addr_vec target ",
                         target, " (num_blocks=", initial_num_blocks, ")"));
      }
    }
  }

  std::vector<std::vector<RtlPatternAndNotes>> block_asts(initial_num_blocks);
  absl::btree_map<int, int> ast_reg_occurrences;
  int max_seen_regno = kMipsFirstPseudoRegister;

  for (size_t b = 0; b < initial_num_blocks; ++b) {
    const auto& insns = lreg_cfg.rpo_blocks[b].instructions;
    block_asts[b].resize(insns.size());
    for (size_t ii = 0; ii < insns.size(); ++ii) {
      const std::string& pat_str = insns[ii];
      absl::StatusOr<RtlPatternAndNotes> parsed = ParsePatternAndNotes(pat_str);
      if (!parsed.ok()) {
        return parsed.status();
      }
      if (parsed->pattern.IsNil() || ContainsUnknownOp(parsed->pattern)) {
        return absl::InvalidArgumentError(absl::StrCat(
            "InvertUpdateEquivRegs: unrecognized RTL op in instruction pattern: ", pat_str));
      }
      absl::Status reg_status = ValidateRegNumbers(parsed->pattern);
      if (!reg_status.ok()) {
        return reg_status;
      }
      for (const RtlRegNote& note : parsed->reg_notes) {
        if (ContainsUnknownOp(note.datum)) {
          return absl::InvalidArgumentError(
              absl::StrCat("InvertUpdateEquivRegs: unrecognized RTL op in note: ", pat_str));
        }
        absl::Status note_reg_status = ValidateRegNumbers(note.datum);
        if (!note_reg_status.ok()) {
          return note_reg_status;
        }
      }
      absl::btree_set<int> regs_in_insn;
      CollectAllRegsInExpr(parsed->pattern, &regs_in_insn);
      for (const RtlRegNote& note : parsed->reg_notes) {
        CollectAllRegsInExpr(note.datum, &regs_in_insn);
      }
      for (int r : regs_in_insn) {
        ast_reg_occurrences[r] += 1;
        max_seen_regno = std::max(max_seen_regno, r);
      }
      if (ii < lreg_cfg.rpo_blocks[b].rtl_insns.size() &&
          lreg_cfg.rpo_blocks[b].rtl_insns[ii].has_explicit_call_fusage &&
          !parsed->has_explicit_call_fusage) {
        parsed->has_explicit_call_fusage = true;
        parsed->call_fusage = lreg_cfg.rpo_blocks[b].rtl_insns[ii].call_fusage;
      }
      block_asts[b][ii] = *std::move(parsed);
    }
  }

  RtlControlFlowGraph out = lreg_cfg;
  out.pass = RtlPassKind::kSched;

  ParsedCompilerFlags flags = ParsedCompilerFlags::DefaultO2WaG();
  if (!profile.c_flags.empty()) {
    flags = ParsedCompilerFlags::Parse(profile.c_flags);
  } else {
    flags.ApplyOptimizationLevelDefaults(profile.optimize_level);
  }
  if (flags.opt_level == 0) {
    return out;
  }

  std::vector<std::vector<int>> loop_depths = ComputeBlockInsnLoopDepths(out);

  // Pass 1: Restore deleted `reg_equiv_init_insn` definitions (`local-alloc.c:1079-1115`).
  absl::btree_set<int> restored_deleted_equiv_regnos;
  RestoreDeletedEquivInitInsns(&out, &block_asts, &loop_depths, ast_reg_occurrences,
                               &restored_deleted_equiv_regnos);

  // Pass 2: Reverse `REG_EQUIV` promotions/insertions (`local-alloc.c:990-1000,
  // 1024-1055`) BEFORE `ReverseOptimizeRegCopy2` / `ReverseOptimizeRegCopy1` so
  // Rule A/B `REG_EQUIV (MEM)` notes match the post-copy store/load patterns
  // created by earlier `optimize_reg_copy_1` / `optimize_reg_copy_2` rewrites.
  // Defer `reg_live_length /= 2` (`local-alloc.c:1058-1064`) to Pass 4 so
  // `ReverseOptimizeRegCopy1` first restores `+length` on `sregno`.
  const size_t num_blocks = out.rpo_blocks.size();
  absl::btree_map<int, int> ast_def_counts;
  absl::btree_map<int, absl::btree_set<size_t>> reg_blocks_used;
  for (size_t b = 0; b < num_blocks; ++b) {
    for (const RtlPatternAndNotes& pn : block_asts[b]) {
      CollectDefinedRegsInPattern(pn.pattern, &ast_def_counts);
      absl::btree_set<int> regs_in_insn;
      CollectAllRegsInExpr(pn.pattern, &regs_in_insn);
      for (int r : regs_in_insn) {
        reg_blocks_used[r].insert(b);
      }
    }
  }

  auto get_num_sets = [&](int regno) -> int {
    auto it = out.sideband.reg_n_sets.find(regno);
    if (it != out.sideband.reg_n_sets.end()) {
      return it->second;
    }
    auto ast_it = ast_def_counts.find(regno);
    return ast_it != ast_def_counts.end() ? ast_it->second : 0;
  };

  auto is_block_local = [&](int regno, size_t b) -> bool {
    for (const auto& [_, live_set] : out.sideband.basic_block_live_at_start) {
      if (live_set.contains(regno)) {
        return false;
      }
    }
    auto it = reg_blocks_used.find(regno);
    if (it == reg_blocks_used.end()) {
      return false;
    }
    return it->second.size() == 1 && it->second.contains(b);
  };

  const sched_model::RegFacts alias_facts = BuildAliasRegFacts(out, block_asts, ast_def_counts);
  absl::btree_set<int> regnos_to_halve_live_length;
  absl::btree_map<int, std::vector<StrippedMemEquiv>> stripped_mem_equivs;
  auto record_stripped_mem_equiv = [&](int regno, size_t block_idx, const RtlExpr& mem_expr) {
    StrippedMemEquiv me;
    me.block_idx = block_idx;
    me.mem_expr = mem_expr;
    CollectAllRegsInExpr(mem_expr, &me.mem_regs);
    stripped_mem_equivs[regno].push_back(std::move(me));
  };

  for (size_t b = 0; b < num_blocks; ++b) {
    auto& asts = block_asts[b];
    for (size_t ii = 0; ii < asts.size(); ++ii) {
      RtlPatternAndNotes& pn = asts[ii];
      if (pn.reg_notes.empty()) {
        continue;
      }
      const RtlExpr* set = FindSingleSet(pn.pattern);
      if (set == nullptr) {
        continue;
      }
      const RtlExpr& dest = set->SetDest();
      const RtlExpr& src = set->SetSrc();
      if (!dest.IsReg()) {
        continue;
      }
      const int regno = dest.RegNo();
      if (regno < kMipsFirstPseudoRegister || restored_deleted_equiv_regnos.contains(regno) ||
          get_num_sets(regno) != 1) {
        continue;
      }

      bool seen_liveness_note_before = false;
      for (auto it = pn.reg_notes.begin(); it != pn.reg_notes.end();) {
        if (it->kind == RtlMachineMode::kRegDead || it->kind == RtlMachineMode::kRegUnused) {
          seen_liveness_note_before = true;
          ++it;
          continue;
        }
        if (it->kind != RtlMachineMode::kRegEquiv) {
          ++it;
          continue;
        }

        if (IsConstantP(it->datum)) {
          // `local-alloc.c:1031-1032` mutated `REG_EQUAL <const>` in-place to
          // `REG_EQUIV <const>`, and `local-alloc.c:1058-1064` doubled
          // `reg_live_length[regno]`.
          it->kind = RtlMachineMode::kRegEqual;
          it->raw_kind.clear();
          regnos_to_halve_live_length.insert(regno);
          ++it;
          continue;
        }

        if (it->datum.op == RtlOp::kMem) {
          if (!seen_liveness_note_before && is_block_local(regno, b) && !(src == it->datum) &&
              HasSubsequentMatchingStore(asts, ii, regno, it->datum, alias_facts)) {
            // Attached later by Rule A (`local-alloc.c:990-1000`) when a
            // subsequent store `(set (mem ...) (reg regno))` in the same basic
            // block was visited. Because `insn` had already passed line 1058,
            // this note did not trigger `reg_live_length[regno]` doubling.
            record_stripped_mem_equiv(regno, b, it->datum);
            it = pn.reg_notes.erase(it);
            continue;
          }
          regnos_to_halve_live_length.insert(regno);
          if (!seen_liveness_note_before && is_block_local(regno, b) && src.op == RtlOp::kMem &&
              src == it->datum && CanValidateEquivMem(asts, ii, regno, src, alias_facts)) {
            record_stripped_mem_equiv(regno, b, src);
            it = pn.reg_notes.erase(it);
            continue;
          }
          ++it;
          continue;
        }

        // Pre-existing non-constant, non-`MEM` `REG_EQUIV` note (e.g. invariant
        // `(plus:SI (reg:SI 30 fp) (const_int ...))`): `local-alloc.c:1049, 1058-1064`
        // preserves the note and doubles `reg_live_length[regno]`.
        regnos_to_halve_live_length.insert(regno);
        ++it;
      }
    }
  }

  // Pass 3a: Reverse `optimize_reg_copy_2` self-copy pairs (`local-alloc.c:874-936`).
  absl::btree_set<std::pair<size_t, size_t>> restored_copy2_insns;
  if (flags.flag_expensive_optimizations) {
    ReverseOptimizeRegCopy2(&out, &block_asts, loop_depths, ast_reg_occurrences, max_seen_regno,
                            &restored_copy2_insns);
  }

  // Pass 3b: Reverse `optimize_reg_copy_1` propagations (`local-alloc.c:700-857`).
  if (flags.flag_expensive_optimizations) {
    const sched_model::RegFacts post_strip_alias_facts =
        BuildAliasRegFacts(out, block_asts, ast_def_counts);
    ReverseOptimizeRegCopy1(&out, &block_asts, loop_depths, regnos_to_halve_live_length,
                            stripped_mem_equivs, post_strip_alias_facts, profile,
                            flags.RunsSched1(), restored_copy2_insns, assignments, out_choices);
  }

  // Pass 4: Halve `sideband.reg_live_length` entries doubled at `local-alloc.c:1058-1064`.
  for (int regno : regnos_to_halve_live_length) {
    auto live_it = out.sideband.reg_live_length.find(regno);
    if (live_it != out.sideband.reg_live_length.end() && live_it->second > 1) {
      live_it->second /= 2;
    }
  }

  for (size_t b = 0; b < num_blocks; ++b) {
    RtlBasicBlock& blk = out.rpo_blocks[b];
    const auto& asts = block_asts[b];
    bool modified_block = (blk.instructions.size() != asts.size());
    blk.instructions.resize(asts.size());
    for (size_t ii = 0; ii < asts.size(); ++ii) {
      std::string formatted = FormatGccPrintRtlPatternAndNotes(
          asts[ii].pattern, asts[ii].reg_notes, asts[ii].bracketed_notes, /*call_fusage=*/{});
      if (formatted != blk.instructions[ii]) {
        blk.instructions[ii] = std::move(formatted);
        modified_block = true;
      }
    }
    if (modified_block) {
      blk.SyncRtlInsnsFromInstructions();
      for (size_t ii = 0; ii < blk.rtl_insns.size() && ii < asts.size(); ++ii) {
        if (asts[ii].has_explicit_call_fusage && !blk.rtl_insns[ii].has_explicit_call_fusage) {
          blk.rtl_insns[ii].has_explicit_call_fusage = true;
          blk.rtl_insns[ii].call_fusage = asts[ii].call_fusage;
        }
      }
    }
  }

  return out;
}

absl::StatusOr<RtlControlFlowGraph> InvertUpdateEquivRegs(const RtlControlFlowGraph& lreg_cfg,
                                                          const CompilationProfile& profile) {
  return InvertUpdateEquivRegsWithChoices(lreg_cfg, profile, {}, /*out_choices=*/nullptr);
}

absl::StatusOr<RtlControlFlowGraph> InvertUpdateEquivRegs(const RtlControlFlowGraph& lreg_cfg) {
  return InvertUpdateEquivRegs(lreg_cfg, {.optimize_level = 2, .c_flags = {"-O2"}});
}

}  // namespace rom_nom_nom::lifter
