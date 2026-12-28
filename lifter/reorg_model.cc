#include "lifter/reorg_model.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "absl/container/btree_set.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "core/compiler_flags.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "lifter/rtl_cfg_utils.h"

namespace rom_nom_nom::lifter {
namespace {

ParsedCompilerFlags ParseProfileFlagsForReorg(const CompilationProfile& profile) {
  std::vector<std::string> tokens;
  tokens.reserve(profile.c_flags.size() + 1);
  tokens.push_back(absl::StrCat("-O", profile.optimize_level));
  tokens.insert(tokens.end(), profile.c_flags.begin(), profile.c_flags.end());
  return ParsedCompilerFlags::Parse(tokens);
}

bool ExprHasVolatileForReorg(const RtlExpr& expr) {
  bool found = false;
  expr.Visit([&found](const RtlExpr& node) {
    if (found) {
      return;
    }
    // `rtl.h:499, 538`: `volatil` (`MEM_VOLATILE_P`) denotes volatility only on
    // `MEM` and `ASM_OPERANDS`; on `REG`, `/v` is `REG_USERVAR_P`.
    if (node.op == RtlOp::kUnspecVolatile ||
        ((node.op == RtlOp::kMem || node.op == RtlOp::kAsmOperands) && node.flags.volatil)) {
      found = true;
    }
  });
  return found;
}

bool ExprWritesMemOrCalls(const RtlExpr& expr, bool* writes_unch = nullptr) {
  bool writes = false;
  expr.Visit([&writes, writes_unch](const RtlExpr& node) {
    if (node.op == RtlOp::kCall) {
      writes = true;
    } else if (node.IsSet() && node.SetDest().IsMem()) {
      writes = true;
      if (writes_unch != nullptr && node.SetDest().flags.unchanging) {
        *writes_unch = true;
      }
    }
  });
  return writes;
}

// Mirrors `reorg.c:313-324` (`mark_referenced_resources`): classifies read
// `MEM` operands into `memory` (non-`/u`) and `unch_memory` (`/u`).
void ClassifyExprMemReads(const RtlExpr& expr, bool* reads_mem, bool* reads_unch) {
  auto scan_read = [&](const RtlExpr& e) {
    e.Visit([&](const RtlExpr& n) {
      if (n.op == RtlOp::kMem) {
        if (n.flags.unchanging) {
          *reads_unch = true;
        } else {
          *reads_mem = true;
        }
      }
    });
  };
  auto scan_elem = [&](const RtlExpr& el) {
    if (el.IsSet()) {
      if (el.SetSrc().op != RtlOp::kCall) {
        scan_read(el.SetSrc());
      }
      if (el.SetDest().IsMem() && !el.SetDest().children.empty()) {
        scan_read(el.SetDest().children[0]);
      }
    } else if (el.op != RtlOp::kCall && el.op != RtlOp::kClobber) {
      scan_read(el);
    }
  };
  if (expr.IsParallel()) {
    for (const RtlExpr& ch : expr.children) scan_elem(ch);
  } else {
    scan_elem(expr);
  }
}

bool IsMipsCallClobberedReg(int regno) {
  return regno == 1 || (regno >= 2 && regno <= 15) || regno == 24 || regno == 25 || regno == 31 ||
         (regno >= 32 && regno <= 51);
}

bool ExprTouchesCallClobberedReg(const RtlExpr& expr) {
  bool touches = false;
  expr.Visit([&touches](const RtlExpr& node) {
    if (touches || !node.IsReg() || node.IsArgPointerReg()) {
      return;
    }
    const int base = node.RegNo();
    const int span = (node.mode == RtlMachineMode::kDi || node.mode == RtlMachineMode::kDf) ? 2 : 1;
    for (int r = base; r < base + span; ++r) {
      if (IsMipsCallClobberedReg(r)) {
        touches = true;
        return;
      }
    }
  });
  return touches;
}

bool PatternsConflictForReorgImpl(const RtlExpr& a, const RtlExpr& b, bool check_volatile) {
  if (ExpressionsConflict(a, b)) {
    return true;
  }
  if (check_volatile && (ExprHasVolatileForReorg(a) || ExprHasVolatileForReorg(b))) {
    return true;
  }
  // Mirrors `reorg.c:313-324, 541, 620-626, 715-716` (`resource_conflicts_p`):
  // non-`/u` stores/calls set `memory`; `/u` stores set both `memory` and
  // `unch_memory`; `/u` loads read `unch_memory` only, non-`/u` loads `memory`.
  bool a_writes_unch = false;
  bool b_writes_unch = false;
  const bool a_writes_mem = ExprWritesMemOrCalls(a, &a_writes_unch);
  const bool b_writes_mem = ExprWritesMemOrCalls(b, &b_writes_unch);
  if (a_writes_mem || b_writes_mem) {
    bool a_reads_mem = false, a_reads_unch = false;
    bool b_reads_mem = false, b_reads_unch = false;
    ClassifyExprMemReads(a, &a_reads_mem, &a_reads_unch);
    ClassifyExprMemReads(b, &b_reads_mem, &b_reads_unch);
    if ((a_writes_mem && (b_reads_mem || b_writes_mem)) ||
        (b_writes_mem && (a_reads_mem || a_writes_mem)) ||
        (a_writes_unch && (b_reads_unch || b_writes_unch)) ||
        (b_writes_unch && (a_reads_unch || a_writes_unch))) {
      return true;
    }
  }
  if (ContainsCallInExpr(a) && ExprTouchesCallClobberedReg(b)) {
    return true;
  }
  if (ContainsCallInExpr(b) && ExprTouchesCallClobberedReg(a)) {
    return true;
  }
  return false;
}

// Mirrors `reorg.c:315-373` (`mark_referenced_resources`): tracks GCC 2.7.2's
// exact `res->volatil = MEM_VOLATILE_P (x)` overwrite semantics (assignment,
// not bitwise OR) on read `MEM` and `ASM_OPERANDS` nodes.
void UpdateReferencedVolatileFlagForReorg(const RtlExpr& expr, bool* needed_volatil) {
  switch (expr.op) {
    case RtlOp::kMem:
      *needed_volatil = expr.flags.volatil;
      if (!expr.children.empty()) {
        UpdateReferencedVolatileFlagForReorg(expr.children[0], needed_volatil);
      }
      return;
    case RtlOp::kUnspecVolatile:
    case RtlOp::kAsmInput:
      *needed_volatil = true;
      return;
    case RtlOp::kAsmOperands:
      *needed_volatil = expr.flags.volatil;
      for (const RtlExpr& ch : expr.children) {
        if (ch.op != RtlOp::kAsmInput) {
          UpdateReferencedVolatileFlagForReorg(ch, needed_volatil);
        }
      }
      return;
    case RtlOp::kCall:
      if (!expr.children.empty()) {
        const RtlExpr& fn_mem = expr.children[0];
        if (fn_mem.IsMem() && !fn_mem.children.empty()) {
          UpdateReferencedVolatileFlagForReorg(fn_mem.children[0], needed_volatil);
        } else {
          UpdateReferencedVolatileFlagForReorg(fn_mem, needed_volatil);
        }
      }
      if (expr.children.size() > 1) {
        UpdateReferencedVolatileFlagForReorg(expr.children[1], needed_volatil);
      }
      return;
    case RtlOp::kSet:
      if (expr.children.size() == 2) {
        UpdateReferencedVolatileFlagForReorg(expr.SetSrc(), needed_volatil);
        const RtlExpr* dst = &expr.SetDest();
        if (dst->op == RtlOp::kSignExtract || dst->op == RtlOp::kZeroExtract) {
          UpdateReferencedVolatileFlagForReorg(*dst, needed_volatil);
          return;
        }
        if (dst->op == RtlOp::kSubreg && !dst->children.empty()) {
          dst = &dst->children[0];
        }
        if (dst->IsMem() && !dst->children.empty()) {
          UpdateReferencedVolatileFlagForReorg(dst->children[0], needed_volatil);
        }
      }
      return;
    case RtlOp::kClobber:
      return;
    default:
      for (const RtlExpr& ch : expr.children) {
        UpdateReferencedVolatileFlagForReorg(ch, needed_volatil);
      }
      return;
  }
}

// Mirrors `reorg.c:510-669` (`mark_set_resources`): tracks GCC 2.7.2's exact
// `res->volatil = MEM_VOLATILE_P (x)` overwrite semantics (assignment, not
// bitwise OR) on destination `MEM` nodes (`reorg.c:620-629`).
void UpdateSetVolatileFlagForReorg(const RtlExpr& expr, bool in_dest, bool include_delayed_effects,
                                   bool* set_volatil) {
  switch (expr.op) {
    case RtlOp::kNote:
    case RtlOp::kUse:
    case RtlOp::kConstInt:
    case RtlOp::kConstDouble:
    case RtlOp::kLabelRef:
    case RtlOp::kSymbolRef:
    case RtlOp::kConst:
    case RtlOp::kPc:
    case RtlOp::kReg:
      return;
    case RtlOp::kSet:
      if (expr.children.size() == 2) {
        UpdateSetVolatileFlagForReorg(expr.SetDest(),
                                      include_delayed_effects || expr.SetSrc().op != RtlOp::kCall,
                                      /*include_delayed_effects=*/false, set_volatil);
        UpdateSetVolatileFlagForReorg(expr.SetSrc(), /*in_dest=*/false,
                                      /*include_delayed_effects=*/false, set_volatil);
      }
      return;
    case RtlOp::kClobber:
      if (!expr.children.empty()) {
        UpdateSetVolatileFlagForReorg(expr.children[0], /*in_dest=*/true,
                                      /*include_delayed_effects=*/false, set_volatil);
      }
      return;
    case RtlOp::kZeroExtract:
      if (expr.children.size() >= 3) {
        UpdateSetVolatileFlagForReorg(expr.children[0], in_dest, /*include_delayed_effects=*/false,
                                      set_volatil);
        UpdateSetVolatileFlagForReorg(expr.children[1], /*in_dest=*/false,
                                      /*include_delayed_effects=*/false, set_volatil);
        UpdateSetVolatileFlagForReorg(expr.children[2], /*in_dest=*/false,
                                      /*include_delayed_effects=*/false, set_volatil);
      }
      return;
    case RtlOp::kMem:
      if (in_dest) {
        *set_volatil = expr.flags.volatil;
      }
      if (!expr.children.empty()) {
        UpdateSetVolatileFlagForReorg(expr.children[0], /*in_dest=*/false,
                                      /*include_delayed_effects=*/false, set_volatil);
      }
      return;
    case RtlOp::kSubreg:
      if (in_dest && !expr.children.empty() && !expr.children[0].IsReg()) {
        UpdateSetVolatileFlagForReorg(expr.children[0], in_dest, include_delayed_effects,
                                      set_volatil);
      }
      return;
    default:
      for (const RtlExpr& ch : expr.children) {
        UpdateSetVolatileFlagForReorg(ch, in_dest, include_delayed_effects, set_volatil);
      }
      return;
  }
}

}  // namespace

// Mirrors `reorg.c:712-732` (`resource_conflicts_p`): conservatively checks
// register RAW/WAR/WAW, memory read/write/volatile, and call-clobber conflicts.
bool PatternsConflictForReorg(const RtlExpr& a, const RtlExpr& b) {
  return PatternsConflictForReorgImpl(a, b, /*check_volatile=*/true);
}

namespace {

void InsertHardRegSpanForReorg(int regno, RtlMachineMode mode, absl::btree_set<int>* out) {
  if (regno < 0 || regno >= 64) {
    return;
  }
  const int span = (mode == RtlMachineMode::kDi || mode == RtlMachineMode::kDf) ? 2 : 1;
  for (int i = 0; i < span; ++i) {
    out->insert(regno + i);
  }
}

void CollectReadRegsForReorg(const RtlExpr& expr, absl::btree_set<int>* reads) {
  if (expr.IsReg() && !expr.IsArgPointerReg()) {
    InsertHardRegSpanForReorg(expr.RegNo(), expr.mode, reads);
    return;
  }
  if (expr.op == RtlOp::kSubreg && !expr.children.empty() && expr.children[0].IsReg() &&
      !expr.children[0].IsArgPointerReg()) {
    InsertHardRegSpanForReorg(TrueRegnum(expr), expr.mode, reads);
    return;
  }
  for (const RtlExpr& ch : expr.children) {
    CollectReadRegsForReorg(ch, reads);
  }
}

// Collects immediate read/write hard-register sets of a `CALL_INSN` `PATTERN`
// with `include_delayed_effects = 0` (`reorg.c:348-353, 374-462, 530-597`):
//   - `(call (mem addr) op1)` reads only `addr` and `op1`, never `memory` (`348-353`).
//   - `(set dst (call ...))` skips marking `dst` in `set` (`582-593`); only
//     explicit `CLOBBER`s (`595-597`) and non-`CALL` `SET`s mark `writes`.
void CollectCallBearerImmediateRegResources(const RtlExpr& expr, absl::btree_set<int>* reads,
                                            absl::btree_set<int>* writes) {
  if (expr.op == RtlOp::kParallel) {
    for (const RtlExpr& ch : expr.children) {
      CollectCallBearerImmediateRegResources(ch, reads, writes);
    }
    return;
  }
  if (expr.op == RtlOp::kCall) {
    if (!expr.children.empty()) {
      const RtlExpr& fn_mem = expr.children[0];
      if (fn_mem.IsMem() && !fn_mem.children.empty()) {
        CollectReadRegsForReorg(fn_mem.children[0], reads);
      } else {
        CollectReadRegsForReorg(fn_mem, reads);
      }
    }
    if (expr.children.size() > 1) {
      CollectReadRegsForReorg(expr.children[1], reads);
    }
    return;
  }
  if (expr.IsSet()) {
    const RtlExpr& dst = expr.SetDest();
    const RtlExpr& src = expr.SetSrc();
    if (src.op == RtlOp::kCall) {
      if (dst.IsMem() && !dst.children.empty()) {
        CollectReadRegsForReorg(dst.children[0], reads);
      }
      CollectCallBearerImmediateRegResources(src, reads, writes);
      return;
    }
    if (dst.IsReg() && !dst.IsArgPointerReg()) {
      InsertHardRegSpanForReorg(dst.RegNo(), dst.mode, writes);
    } else if (dst.op == RtlOp::kSubreg && !dst.children.empty() && dst.children[0].IsReg() &&
               !dst.children[0].IsArgPointerReg()) {
      InsertHardRegSpanForReorg(TrueRegnum(dst), dst.mode, writes);
    } else if (dst.IsMem() && !dst.children.empty()) {
      CollectReadRegsForReorg(dst.children[0], reads);
    }
    CollectReadRegsForReorg(src, reads);
    return;
  }
  if (expr.op == RtlOp::kClobber && !expr.children.empty()) {
    const RtlExpr& c = expr.children[0];
    if (c.IsReg() && !c.IsArgPointerReg()) {
      InsertHardRegSpanForReorg(c.RegNo(), c.mode, writes);
    } else if (c.op == RtlOp::kSubreg && !c.children.empty() && c.children[0].IsReg() &&
               !c.children[0].IsArgPointerReg()) {
      InsertHardRegSpanForReorg(TrueRegnum(c), c.mode, writes);
    }
    return;
  }
  if (expr.op == RtlOp::kUse) {
    CollectReadRegsForReorg(expr, reads);
  }
}

void CollectTrialRegResourcesForReorg(const RtlExpr& expr, absl::btree_set<int>* reads,
                                      absl::btree_set<int>* writes) {
  if (expr.op == RtlOp::kParallel) {
    for (const RtlExpr& ch : expr.children) {
      CollectTrialRegResourcesForReorg(ch, reads, writes);
    }
    return;
  }
  if (expr.IsSet()) {
    const RtlExpr& dst = expr.SetDest();
    if (dst.IsReg() && !dst.IsArgPointerReg()) {
      InsertHardRegSpanForReorg(dst.RegNo(), dst.mode, writes);
    } else if (dst.op == RtlOp::kSubreg && !dst.children.empty() && dst.children[0].IsReg() &&
               !dst.children[0].IsArgPointerReg()) {
      InsertHardRegSpanForReorg(TrueRegnum(dst), dst.mode, writes);
    } else if (dst.IsMem() && !dst.children.empty()) {
      CollectReadRegsForReorg(dst.children[0], reads);
    } else {
      CollectReadRegsForReorg(dst, reads);
    }
    CollectReadRegsForReorg(expr.SetSrc(), reads);
    return;
  }
  if (expr.op == RtlOp::kClobber && !expr.children.empty()) {
    const RtlExpr& c = expr.children[0];
    if (c.IsReg() && !c.IsArgPointerReg()) {
      InsertHardRegSpanForReorg(c.RegNo(), c.mode, writes);
    } else if (c.op == RtlOp::kSubreg && !c.children.empty() && c.children[0].IsReg() &&
               !c.children[0].IsArgPointerReg()) {
      InsertHardRegSpanForReorg(TrueRegnum(c), c.mode, writes);
    }
    return;
  }
  CollectReadRegsForReorg(expr, reads);
}

bool RegSetsIntersect(const absl::btree_set<int>& a, const absl::btree_set<int>& b) {
  for (int r : a) {
    if (b.contains(r)) {
      return true;
    }
  }
  return false;
}

bool PatternsConflictWithDelayBearerImpl(const RtlExpr& trial, const RtlExpr& bearer,
                                         bool check_volatile) {
  if (!ContainsCallInExpr(bearer)) {
    return PatternsConflictForReorgImpl(trial, bearer, check_volatile);
  }
  if (ContainsCallInExpr(trial) ||
      (check_volatile && (ExprHasVolatileForReorg(trial) || ExprHasVolatileForReorg(bearer)))) {
    return true;
  }
  absl::btree_set<int> bearer_reads;
  absl::btree_set<int> bearer_writes;
  CollectCallBearerImmediateRegResources(bearer, &bearer_reads, &bearer_writes);
  absl::btree_set<int> trial_reads;
  absl::btree_set<int> trial_writes;
  CollectTrialRegResourcesForReorg(trial, &trial_reads, &trial_writes);
  return RegSetsIntersect(trial_writes, bearer_reads) ||
         RegSetsIntersect(trial_writes, bearer_writes) ||
         RegSetsIntersect(trial_reads, bearer_writes);
}

}  // namespace

// Mirrors `reorg.c:2905-2906`: backward delay-slot search marks the delay
// bearer with `include_delayed_effects = 0`, so for a `CALL_INSN`
// (`reorg.c:348-353, 374-462, 530-597`) neither `(call (mem ...))`'s memory
// operand nor `SET_DEST` of `CALL` participates in conflicts—only the call
// target address expression, call operand 1, explicit `CLOBBER`s, volatiles,
// and nested calls conflict.
bool PatternsConflictWithDelayBearer(const RtlExpr& trial, const RtlExpr& bearer) {
  return PatternsConflictWithDelayBearerImpl(trial, bearer, /*check_volatile=*/true);
}

namespace {

bool BlockHasActiveInsn(const RtlBasicBlock& blk) {
  for (const std::string& s : blk.instructions) {
    auto parsed = ParsePatternAndNotes(s);
    if (parsed.ok() && parsed->pattern.op != RtlOp::kNote && parsed->pattern.op != RtlOp::kUse &&
        parsed->pattern.op != RtlOp::kClobber) {
      return true;
    }
  }
  return false;
}

std::optional<RtlExpr> ExtractInStructCondSlotTargeting(const RtlControlFlowGraph& cfg,
                                                        size_t jumper_b, size_t expected_target_b) {
  if (jumper_b >= cfg.rpo_blocks.size()) {
    return std::nullopt;
  }
  const RtlBasicBlock& blk = cfg.rpo_blocks[jumper_b];
  if (blk.instructions.empty() || blk.successors.size() != 2) {
    return std::nullopt;
  }
  const size_t taken_target =
      (blk.successors[0] == jumper_b + 1) ? blk.successors[1] : blk.successors[0];
  if (taken_target != expected_target_b) {
    return std::nullopt;
  }
  auto last_parsed = ParsePatternAndNotes(blk.instructions.back());
  if (!last_parsed.ok() || last_parsed->pattern.op != RtlOp::kSequence ||
      last_parsed->pattern.children.size() != 2 ||
      last_parsed->pattern.children[0].op != RtlOp::kJumpInsn ||
      !last_parsed->pattern.children[1].flags.in_struct) {
    return std::nullopt;
  }
  auto jump_pn = RtlPatternAndNotes::FromSequenceSubInsn(last_parsed->pattern.children[0]);
  auto slot_pn = RtlPatternAndNotes::FromSequenceSubInsn(last_parsed->pattern.children[1]);
  if (!jump_pn.ok() || !slot_pn.ok() || !IsCondJumpExpr(jump_pn->pattern)) {
    return std::nullopt;
  }
  return slot_pn->pattern;
}

bool IsSimpleMipsMemAddr(const RtlExpr& addr) {
  if (addr.IsReg() && addr.RegNo() >= 0 && addr.RegNo() < 32) {
    return true;
  }
  if (addr.IsConstInt() && addr.IntVal() >= -32768 && addr.IntVal() <= 32767) {
    return true;
  }
  if (addr.op == RtlOp::kPlus && addr.children.size() == 2 && addr.children[0].IsReg() &&
      addr.children[0].RegNo() >= 0 && addr.children[0].RegNo() < 32 &&
      addr.children[1].IsConstInt() && addr.children[1].IntVal() >= -32768 &&
      addr.children[1].IntVal() <= 32767) {
    return true;
  }
  return addr.op == RtlOp::kLoSum && addr.children.size() == 2 && addr.children[0].IsReg() &&
         addr.children[0].RegNo() >= 0 && addr.children[0].RegNo() < 32;
}

bool IsNoteWithKind(const RtlExpr& pat, std::string_view kind) {
  if (pat.op != RtlOp::kNote) {
    return false;
  }
  for (const auto& item : pat.generic_items) {
    if (item.text == kind) {
      return true;
    }
  }
  return pat.str_val == kind;
}

bool IsConstantExprForMayTrap(const RtlExpr& expr) {
  switch (expr.op) {
    case RtlOp::kConstInt:
    case RtlOp::kConstDouble:
    case RtlOp::kSymbolRef:
    case RtlOp::kLabelRef:
    case RtlOp::kConst:
      return true;
    default:
      return false;
  }
}

// Mirrors `reorg.c:1287-1325` (`rare_destination`): returns `0` immediately on
// any `CODE_LABEL` (`reorg.c:1302`), `1` for `RETURN` / end-of-function
// (`reorg.c:1311-1312, 1324`), `2` for a post-call `BARRIER` (`reorg.c:1304-1309`),
// and follows up to 10 `simplejump_p` hops (`reorg.c:1313-1315`).
int RareDestinationScore(const RtlControlFlowGraph& cfg, size_t start_b) {
  const size_t num_blocks = cfg.rpo_blocks.size();
  if (start_b >= num_blocks) {
    return 1;
  }
  size_t cur_b = start_b;
  int jump_count = 0;
  while (cur_b < num_blocks) {
    const RtlBasicBlock& blk = cfg.rpo_blocks[cur_b];
    if (blk.has_label) {
      // `reorg.c:1302`: encountering a `CODE_LABEL` returns 0.
      return 0;
    }

    bool jumped = false;
    for (const std::string& insn_str : blk.instructions) {
      auto parsed = ParsePatternAndNotes(insn_str);
      if (!parsed.ok()) {
        return 0;
      }
      const RtlExpr* pat = &parsed->pattern;
      if (pat->op == RtlOp::kSequence && !pat->children.empty() &&
          !pat->children[0].children.empty()) {
        // `reorg.c:914, 923, 1295-1298`: `emit_delay_sequence` links the delay
        // slot chain back to `NEXT_INSN (seq_insn)`, so stepping into
        // `XVECEXP (PATTERN (insn), 0, 0)` inspects the head insn (jump/return)
        // and continues scanning past a `CALL_INSN` `SEQUENCE`.
        pat = &pat->children[0].children[0];
      }
      if (pat->op == RtlOp::kBarrier) {
        return 2;
      }
      // `reorg.c:1310-1318`: only a bare `RETURN` pattern returns 1; MIPS
      // `return_internal` (`config/mips/mips.md:5934-5941`) is a `PARALLEL`
      // where `GET_CODE(PATTERN(insn)) != RETURN` and `simplejump_p == 0`, so
      // it takes the `else` branch below (`IsAnyJumpOrReturnTopExpr`) -> 0.
      if (pat->op == RtlOp::kReturn) {
        return 1;
      }
      if (IsSimpleUncondJumpExpr(*pat)) {
        if (jump_count++ < 10 && !blk.successors.empty() && blk.successors[0] < num_blocks) {
          cur_b = blk.successors[0];
          jumped = true;
          break;
        }
        return 0;
      }
      if (IsAnyJumpOrReturnTopExpr(*pat)) {
        return 0;
      }
    }
    if (jumped) {
      continue;
    }
    // Check for a post-call noreturn barrier (`has_trailing_barrier` without jump/return).
    if (blk.has_trailing_barrier && blk.successors.empty()) {
      return 2;
    }
    if (blk.successors.empty()) {
      return 1;
    }
    if (blk.successors.size() == 1 && blk.successors[0] == cur_b + 1) {
      ++cur_b;
      continue;
    }
    return 0;
  }
  return 1;
}

}  // namespace

// Models 1-word `PARALLEL` `define_insn` patterns in `config/mips/mips.md`
// with `dslot == "no"` and `length == "1"` (`mips.md:79-82, 125-138`):
//   - `mulsi3_internal` (`mips.md:848-858`), `muldi3_internal` (`912-922`),
//     `mulsidi3_internal`/`64bit` (`963-984`), `umulsidi3_internal`/`64bit`
//     (`1014-1035`), and `smulsi3_highpart`/`umulsi3_highpart`/
//     `smuldi3_highpart`/`umuldi3_highpart` (`986-998, 1037-1077`):
//     `type = "imul"`, `length = "1"`, writing `HI`/`LO`/`ACCUM` (`64..66`)
//     with `CLOBBER`s on `64..66` (contrasting with `mulsi3_r4000`
//     `mips.md:860-881`, `length = "3"`, which writes a GPR `0..31`).
//   - `movstrsi_internal3` (`mips.md:3662-3676`): `type = "store"`,
//     `length = "1"` final block-move store (`(use (const_int 2))`).
bool IsEligibleMipsParallelForDelaySlot(const RtlExpr& pat, const MipsDelaySlotOptions& options) {
  if (pat.op != RtlOp::kParallel || pat.children.size() < 2 || !pat.children[0].IsSet()) {
    return false;
  }
  const RtlExpr& set0 = pat.children[0];
  const RtlExpr& dst = set0.SetDest();
  const RtlExpr& src = set0.SetSrc();

  // `movstrsi_internal3` (`config/mips/mips.md:3662-3676`).
  if (dst.IsMem() && dst.mode == RtlMachineMode::kBlk && src.IsMem() &&
      src.mode == RtlMachineMode::kBlk && !pat.children.empty() &&
      pat.children.back().op == RtlOp::kUse && pat.children.back().children.size() == 1 &&
      pat.children.back().children[0].IsConstInt() &&
      pat.children.back().children[0].IntVal() == 2) {
    return true;
  }

  // `type = "imul"`, `length = "1"` multiply into `HI`/`LO`/`ACCUM` (`64..66`).
  if (!dst.IsReg() || dst.RegNo() < 64 || dst.RegNo() > 66) {
    return false;
  }
  for (size_t i = 1; i < pat.children.size(); ++i) {
    const RtlExpr& elem = pat.children[i];
    if (elem.op != RtlOp::kClobber || elem.children.size() != 1) {
      return false;
    }
    const RtlExpr& c = elem.children[0];
    if (c.op != RtlOp::kScratch && (!c.IsReg() || c.RegNo() < 64 || c.RegNo() > 66)) {
      return false;
    }
  }
  if (src.op == RtlOp::kMult && src.children.size() == 2) {
    if (dst.mode == RtlMachineMode::kSi && src.mode == RtlMachineMode::kSi) {
      return true;  // `mulsi3_internal` (`mips.md:848-858`).
    }
    if (dst.mode == RtlMachineMode::kDi && src.mode == RtlMachineMode::kDi) {
      const bool is_widening =
          (src.children[0].op == RtlOp::kSignExtend || src.children[0].op == RtlOp::kZeroExtend) &&
          (src.children[1].op == RtlOp::kSignExtend || src.children[1].op == RtlOp::kZeroExtend);
      return is_widening || options.gp64;  // `mulsidi3_*`/`umulsidi3_*`/`muldi3_internal`.
    }
    return false;
  }
  // `smulsi3_highpart`/`umulsi3_highpart`/`smuldi3_highpart`/`umuldi3_highpart`
  // (`config/mips/mips.md:986-998, 1037-1077`).
  if (src.op == RtlOp::kTruncate && src.children.size() == 1 &&
      src.children[0].op == RtlOp::kLshiftrt && src.children[0].children.size() == 2 &&
      src.children[0].children[0].op == RtlOp::kMult) {
    return dst.mode == RtlMachineMode::kSi || (options.gp64 && dst.mode == RtlMachineMode::kDi);
  }
  return false;
}

// Mirrors `config/mips/mips.h:1534-1536` (`CONST_DOUBLE_OK_FOR_LETTER_P(VALUE, 'G')`):
// true iff `expr` is `CONST0_RTX(expected_mode)` (IEEE-754 +0.0 with all zero words).
bool IsConstDoubleZero(const RtlExpr& expr, RtlMachineMode expected_mode) {
  if (expr.op != RtlOp::kConstDouble || expr.mode != expected_mode) {
    return false;
  }
  if (expr.int_val != 0 || expr.int_val_high != 0) {
    return false;
  }
  for (int64_t w : expr.extra_ints) {
    if (w != 0) {
      return false;
    }
  }
  return true;
}

bool IsEligibleForMipsDelaySlot(const RtlExpr& pat, const MipsDelaySlotOptions& options) {
  // `config/mips/mips.md:125-138`:
  //   - `ANNUL_IFTRUE` (slot 1) is `(nil)` for branch, jump, and call.
  //   - `ANNUL_IFFALSE` (slot 2) is `(branch_likely == yes && dslot == no && length == 1)`
  //     for branches only (`(nil)` for jump and call).
  //   - Call delay slots require `abicalls == "no"` (`mips.md:135`).
  if (options.annul_mode == MipsDelaySlotAnnulMode::kAnnulTrue) {
    return false;
  }
  if (options.annul_mode == MipsDelaySlotAnnulMode::kAnnulFalse &&
      (options.kind != MipsDelaySlotKind::kBranch || options.mips_isa < 2)) {
    return false;
  }
  if (options.kind == MipsDelaySlotKind::kCall && options.abicalls) {
    return false;
  }

  if (pat.op == RtlOp::kParallel) {
    return IsEligibleMipsParallelForDelaySlot(pat, options);
  }
  // `config/mips/mips.md:79-82, 125-138, 6441-6447`: `(const_int 0)` (`nop`)
  // has `type="nop"`, `dslot="no"`, `length="1"` and is the sole non-`SET`,
  // non-`PARALLEL` delay-slot-eligible pattern (`blockage` has `length="0"`).
  if (pat.IsConstInt() && pat.IntVal() == 0) {
    return true;
  }

  // `config/mips/mips.md:79-82, 125-138`: only single-instruction `SET` patterns
  // (plus the 1-word `PARALLEL`s and `nop` checked above) with `dslot == "no"` and
  // `length == 1` are eligible. Reject `SEQUENCE`, `CALL`, jumps/returns,
  // `USE`/`CLOBBER`/`NOTE`, unaligned/asm/unspec.
  if (!pat.IsSet() || IsAnyJumpOrReturnTopExpr(pat)) {
    return false;
  }
  const RtlExpr& dst = pat.SetDest();
  const RtlExpr& src = pat.SetSrc();
  if (src.op == RtlOp::kCall || ExprHasMem(src)) {
    return false;
  }

  // Reject HI/LO/HILO/FPSW (`>= 64`, `type = hilo/fcmp` -> `dslot = yes`),
  // `unspec`/`unspec_volatile`/unaligned/asm nodes anywhere in the pattern.
  bool has_ineligible_node = false;
  pat.Visit([&has_ineligible_node](const RtlExpr& node) {
    if (has_ineligible_node) {
      return;
    }
    if ((node.IsReg() && node.RegNo() >= 64) || node.op == RtlOp::kUnspec ||
        node.op == RtlOp::kUnspecVolatile || node.op == RtlOp::kUnalignedLoad ||
        node.op == RtlOp::kUnalignedStore || node.op == RtlOp::kAsmInput ||
        node.op == RtlOp::kAsmOperands) {
      has_ineligible_node = true;
    }
  });
  if (has_ineligible_node) {
    return false;
  }

  // `config/mips/mips.md:2485-2660` (`fix_trunc*` / `floatsi*` / `floatdi*`)
  // emit multi-instruction templates (`length >= 2`). Non-zero `const_double`
  // literals load from the constant pool (`length >= 2`), whereas zero
  // `const_double` (`CONST0_RTX`, `'G'` constraint at `mips.h:1534-1536`) is
  // handled per destination below (`mips.md:3449-3525`).
  if (src.op == RtlOp::kFloat || src.op == RtlOp::kUnsignedFloat || src.op == RtlOp::kFix ||
      src.op == RtlOp::kUnsignedFix ||
      (src.op == RtlOp::kConstDouble && !IsConstDoubleZero(src, dst.mode))) {
    return false;
  }

  // `config/mips/mips.md:3037-3048` (`movdi_internal`, `!TARGET_64BIT`):
  // all 32-bit `DImode` operations/moves have `length >= 2`.
  if (!options.gp64 && (dst.mode == RtlMachineMode::kDi || src.mode == RtlMachineMode::kDi)) {
    return false;
  }

  if (dst.IsMem()) {
    if (src.op == RtlOp::kConstDouble) {
      // `config/mips/mips.md:3449-3460` (`movsf_internal1` alt 4 `("R", "fG")`,
      // `type="store"`, `length="1"`) and `mips.md:3511-3525` (`movdf_internal1a`
      // alt 3 `("R", "G")`, `TARGET_FLOAT64 && !TARGET_64BIT`, `type="store"`,
      // `length="1"`). Under `movdf_internal1` (`mips.md:3497-3509`), all `'G'`
      // store alternatives have `length="2"`.
      const bool const_zero_store_ok =
          (dst.mode == RtlMachineMode::kSf ||
           (options.fp64 && !options.gp64 && dst.mode == RtlMachineMode::kDf)) &&
          IsConstDoubleZero(src, dst.mode);
      if (!const_zero_store_ok || dst.children.size() != 1) {
        return false;
      }
      return IsSimpleMipsMemAddr(dst.children[0]);
    }
    // `config/mips/mips.md:3497-3525` (`movdf_internal1` vs `movdf_internal1a`,
    // `insn-attrtab.c:74-146, 3544-3680`): `DFmode` stores to `R` (`("R", "f")`
    // alt 2, `("*R", "*d")` alt 11) have `length="1"` ONLY under
    // `movdf_internal1a` (`TARGET_FLOAT64 && !TARGET_64BIT`); under
    // `movdf_internal1` (`!(TARGET_FLOAT64 && !TARGET_64BIT)`, including
    // `gp64 && fp64`), all `DFmode` store alternatives have `length="2"`.
    const bool mode_ok = dst.mode == RtlMachineMode::kQi || dst.mode == RtlMachineMode::kHi ||
                         dst.mode == RtlMachineMode::kSi || dst.mode == RtlMachineMode::kSf ||
                         (options.gp64 && dst.mode == RtlMachineMode::kDi) ||
                         (options.fp64 && !options.gp64 && dst.mode == RtlMachineMode::kDf);
    if (!mode_ok || dst.children.size() != 1) {
      return false;
    }
    const int src_reg = TrueRegnum(src);
    const bool valid_store_src =
        (src_reg >= 0 && src_reg < 64) || (src.IsConstInt() && src.IntVal() == 0);
    if (!valid_store_src) {
      return false;
    }
    // `config/mips/mips.c:520-596` (`simple_memory_operand`, `R` constraint;
    // `SYMBOL_REF`/`CONST` are disabled under `#if 0` at lines 563-592) and
    // `config/mips/mips.md:3278-3300, 3352-3374, 3416-3426, 3449-3474`
    // (`R` => `length = 1`, `m` => `length = 2`): symbolic stores are never
    // `length == 1` delay-slot eligible in GCC 2.7.2 even under `-G N`.
    return IsSimpleMipsMemAddr(dst.children[0]);
  }

  const int dst_reg = TrueRegnum(dst);
  if (dst_reg < 0 || dst_reg >= 64) {
    return false;
  }

  if (dst_reg >= 32) {
    // FPR destination: reject GPR-to-FPR `xfer` (`dslot == "yes"`, `mips.md:79-82`)
    // and `const_double`/`fix` nodes.
    bool touches_gpr_or_multi = false;
    src.Visit([&touches_gpr_or_multi](const RtlExpr& node) {
      if ((node.IsReg() && node.RegNo() >= 0 && node.RegNo() < 32) ||
          node.op == RtlOp::kConstDouble || node.op == RtlOp::kFix ||
          node.op == RtlOp::kUnsignedFix) {
        touches_gpr_or_multi = true;
      }
    });
    return !touches_gpr_or_multi;
  }

  // GPR destination (`0..31`).
  // `config/mips/mips.md:3497-3538` (`movdf_internal1/1a/2`,
  // `insn-attrtab.c:53-146, 3544-3680`): no `DFmode` GPR-destination
  // alternative has `dslot == "no" && length == 1` under any target flags.
  const bool gpr_mode_ok = dst.mode == RtlMachineMode::kQi || dst.mode == RtlMachineMode::kHi ||
                           dst.mode == RtlMachineMode::kSi || dst.mode == RtlMachineMode::kSf ||
                           (options.gp64 && dst.mode == RtlMachineMode::kDi);
  if (!gpr_mode_ok) {
    return false;
  }

  bool touches_fpr = false;
  src.Visit([&touches_fpr](const RtlExpr& node) {
    if (node.IsReg() && node.RegNo() >= 32 && node.RegNo() < 64) {
      touches_fpr = true;
    }
  });
  if (touches_fpr || src.op == RtlOp::kMult || src.op == RtlOp::kDiv || src.op == RtlOp::kMod ||
      src.op == RtlOp::kUdiv || src.op == RtlOp::kUmod) {
    return false;
  }

  // `high` (`lui`) and `lo_sum` (`addiu`) are 1-instruction `arith` ops.
  if (src.op == RtlOp::kHigh || src.op == RtlOp::kLoSum) {
    return true;
  }

  // `config/mips/mips.md:3449-3460` (`movsf_internal1` alt 8 `("*d", "*G*d")`,
  // `type="move"`, `length="1"`) and `movsf_internal2` alt 0 (`mips.md:3463-3474`):
  // moving `CONST0_RTX(SFmode)` to a GPR is a single `move $d, $0`. `DFmode`
  // `const_double` to GPR has `length="2"` (`movdf_internal1` alt 8,
  // `mips.md:3497-3509`).
  if (src.op == RtlOp::kConstDouble) {
    return dst.mode == RtlMachineMode::kSf && IsConstDoubleZero(src, RtlMachineMode::kSf);
  }

  // `config/mips/mips.md:3290-3300` (`movsi_internal2`): `symbol_ref`/`label_ref`/
  // `const` have `type = "load"` or `length = 2`.
  bool has_sym_or_label = false;
  src.Visit([&has_sym_or_label](const RtlExpr& node) {
    if (node.op == RtlOp::kSymbolRef || node.op == RtlOp::kLabelRef || node.op == RtlOp::kConst ||
        node.op == RtlOp::kConstDouble) {
      has_sym_or_label = true;
    }
  });
  if (has_sym_or_label) {
    return false;
  }

  if (src.IsConstInt()) {
    const int64_t v = src.IntVal();
    return (v >= -32768 && v <= 65535) ||
           ((v & 0xffff) == 0 && v >= -2147483648LL && v <= 2147483647LL);
  }

  if (src.children.size() == 2 && (src.children[0].IsConstInt() || src.children[1].IsConstInt())) {
    if (src.children[0].IsConstInt()) {
      return false;
    }
    const int64_t v = src.children[1].IntVal();
    switch (src.op) {
      case RtlOp::kAnd:
      case RtlOp::kIor:
      case RtlOp::kXor:
        return v >= 0 && v <= 65535;
      case RtlOp::kPlus:
      case RtlOp::kLt:
      case RtlOp::kLtu:
        return v >= -32768 && v <= 32767;
      case RtlOp::kLe:
        // `config/mips/mips.md:5234-5246` (`sle_si_const`): `slti %0,%1,c+1` (`length = 1`).
        return v >= -32768 && v < 32767;
      case RtlOp::kMinus:
        return v >= -32767 && v <= 32768;
      case RtlOp::kAshift:
      case RtlOp::kAshiftrt:
      case RtlOp::kLshiftrt:
        return v >= 0 && v <= (options.gp64 && dst.mode == RtlMachineMode::kDi ? 63 : 31);
      case RtlOp::kEq:
      case RtlOp::kNe:
      case RtlOp::kGt:
      case RtlOp::kGtu:
        return v == 0;
      default:
        return false;
    }
  }

  // `config/mips/mips.md:5119-5385` (`sge_si`/`sle_si_reg`/`sgeu_si`): `length = 2`.
  return src.op != RtlOp::kLe && src.op != RtlOp::kGe && src.op != RtlOp::kGeu;
}

namespace {

// Mirrors `reorg.c:1344-1351` (`LABEL_OUTSIDE_LOOP_P` at `rtl.h:545`, set by
// `loop.c:2563` and printed as `(label_ref/s ...)` at `print-rtl.c:82-83`):
// branches exiting a loop are marked highly unlikely (`-1`) before all other
// `mostly_true_jump` heuristics.
bool IsOutsideLoopBranch(const RtlExpr& jump_pat) {
  if (!jump_pat.IsSet() || jump_pat.SetSrc().op != RtlOp::kIfThenElse ||
      jump_pat.SetSrc().children.size() != 3) {
    return false;
  }
  const RtlExpr& arm1 = jump_pat.SetSrc().children[1];
  const RtlExpr& arm2 = jump_pat.SetSrc().children[2];
  return (arm1.op == RtlOp::kLabelRef && arm1.flags.in_struct) ||
         (arm2.op == RtlOp::kLabelRef && arm2.flags.in_struct);
}

}  // namespace

int MostlyTrueJumpScore(const RtlExpr& jump_pat, size_t block_b, size_t target_b) {
  if (IsOutsideLoopBranch(jump_pat)) {
    return -1;
  }
  if (IsSimpleUncondJumpExpr(jump_pat) || jump_pat.op == RtlOp::kReturn) {
    // `reorg.c:1403-1405, 1444-1448` + `jump.c:2983` (`condjump_in_parallel_p`
    // requires element 0 to be `SET`, so MIPS `return_internal` `PARALLEL` is
    // not unwrapped to `RETURN` and returns 0; only bare `RETURN` or
    // `simplejump_p` produces `const_true_rtx` -> 1).
    return 1;
  }
  const RtlExpr* ite = GetCondJumpIfThenElse(jump_pat);
  if (ite == nullptr || !ite->children[0].IsComparison()) {
    return 0;
  }
  const RtlExpr& cond = ite->children[0];
  RtlOp code = cond.op;
  // `reorg.c:1464-1471` (`get_branch_condition`): invert when arm 1 is `(pc)`.
  if (ite->children[1].op == RtlOp::kPc) {
    code = ReverseComparisonOp(code);
  }
  // `reorg.c:1401-1420`: `EQ` -> 0, `NE` -> 1, `LE`/`LT` vs 0 -> 0, `GE`/`GT` vs 0 -> 1.
  switch (code) {
    case RtlOp::kEq:
      return 0;
    case RtlOp::kNe:
      return 1;
    case RtlOp::kLe:
    case RtlOp::kLt:
      if (cond.children.size() == 2 && cond.children[1].IsConstInt() &&
          cond.children[1].IntVal() == 0) {
        return 0;
      }
      break;
    case RtlOp::kGe:
    case RtlOp::kGt:
      if (cond.children.size() == 2 && cond.children[1].IsConstInt() &&
          cond.children[1].IntVal() == 0) {
        return 1;
      }
      break;
    default:
      break;
  }
  // `reorg.c:1425-1428`: backward branches predict taken (1), forward not taken (0).
  return (target_b <= block_b) ? 1 : 0;
}

int MostlyTrueJumpScore(const RtlControlFlowGraph& cfg, size_t block_b, const RtlExpr& jump_pat,
                        size_t target_b) {
  if (IsOutsideLoopBranch(jump_pat)) {
    return -1;
  }
  const size_t num_blocks = cfg.rpo_blocks.size();
  if (target_b < num_blocks) {
    // `reorg.c:1359-1363`: backward note scan before `target_label` for
    // `NOTE_INSN_LOOP_BEG` -> returns 2.
    if (target_b > 0) {
      const auto& prev_insns = cfg.rpo_blocks[target_b - 1].instructions;
      for (size_t i = prev_insns.size(); i-- > 0;) {
        auto parsed = ParsePatternAndNotes(prev_insns[i]);
        if (!parsed.ok() || parsed->pattern.op != RtlOp::kNote) {
          break;
        }
        if (IsNoteWithKind(parsed->pattern, "NOTE_INSN_LOOP_BEG")) {
          return 2;
        }
      }
    }
    // `reorg.c:1369-1373`: immediate note after `target_label` for
    // `NOTE_INSN_LOOP_VTOP` -> returns 1.
    const auto& target_insns = cfg.rpo_blocks[target_b].instructions;
    if (!target_insns.empty()) {
      auto parsed = ParsePatternAndNotes(target_insns.front());
      if (parsed.ok() && IsNoteWithKind(parsed->pattern, "NOTE_INSN_LOOP_VTOP")) {
        return 1;
      }
    }
  }

  // `reorg.c:1341-1342, 1379-1391`: relative rarity of fallthrough vs target.
  const int rare_dest = RareDestinationScore(cfg, target_b);
  const int rare_fallthrough = RareDestinationScore(cfg, block_b + 1);
  switch (rare_fallthrough - rare_dest) {
    case -2:
      return -1;
    case -1:
      return 0;
    case 1:
      return 1;
    case 2:
      return 2;
    default:
      break;
  }

  return MostlyTrueJumpScore(jump_pat, block_b, target_b);
}

bool RtxAddrCanTrapForReorg(const RtlExpr& addr) {
  switch (addr.op) {
    case RtlOp::kSymbolRef:
    case RtlOp::kLabelRef:
      return false;
    case RtlOp::kReg: {
      // `rtlanal.c:136-139`: `$sp` (29), `$fp` (30), and `argp` do not trap.
      if (addr.IsArgPointerReg()) {
        return false;
      }
      const int r = addr.RegNo();
      return r != 29 && r != 30;
    }
    case RtlOp::kConst:
      return addr.children.empty() ? true : RtxAddrCanTrapForReorg(addr.children[0]);
    case RtlOp::kPlus:
      return addr.children.size() != 2 || RtxAddrCanTrapForReorg(addr.children[0]) ||
             !addr.children[1].IsConstInt();
    case RtlOp::kLoSum:
      return addr.children.size() != 2 || RtxAddrCanTrapForReorg(addr.children[1]);
    default:
      return true;
  }
}

bool PatternMayTrapForReorg(const RtlExpr& pat) {
  switch (pat.op) {
    case RtlOp::kConstInt:
    case RtlOp::kConstDouble:
    case RtlOp::kSymbolRef:
    case RtlOp::kLabelRef:
    case RtlOp::kConst:
    case RtlOp::kPc:
    case RtlOp::kCc0:
    case RtlOp::kReg:
    case RtlOp::kScratch:
      return false;
    case RtlOp::kUnspecVolatile:
    case RtlOp::kExprList:
    case RtlOp::kCall:
      return true;
    case RtlOp::kMem:
      return pat.children.empty() ? true : RtxAddrCanTrapForReorg(pat.children[0]);
    case RtlOp::kDiv:
    case RtlOp::kMod:
    case RtlOp::kUdiv:
    case RtlOp::kUmod:
      if (pat.children.size() < 2 || !IsConstantExprForMayTrap(pat.children[1])) {
        return true;
      }
      if (pat.children[1].IsConstInt() && pat.children[1].IntVal() == 0) {
        return true;
      }
      // `rtlanal.c:1597-1610`: note GCC 2.7.2 falls through to `EXPR_LIST` and
      // returns 1 for all `DIV`/`MOD`/`UDIV`/`UMOD` (missing `break` in
      // upstream `rtlanal.c:1606`). Mirror that exact behavior!
      return true;
    default:
      // `rtlanal.c:1613-1614`: any floating-point mode expression may trap.
      if (pat.mode == RtlMachineMode::kSf || pat.mode == RtlMachineMode::kDf ||
          pat.mode == RtlMachineMode::kTf) {
        return true;
      }
      break;
  }
  for (const RtlExpr& child : pat.children) {
    if (PatternMayTrapForReorg(child)) {
      return true;
    }
  }
  return false;
}

bool HasRegDeadConstZeroNote(const RtlPatternAndNotes& pat_notes) {
  for (const RtlRegNote& note : pat_notes.reg_notes) {
    if (note.kind == RtlMachineMode::kRegDead && note.datum.IsConstInt() &&
        note.datum.IntVal() == 0) {
      return true;
    }
  }
  return false;
}

bool BlockHasOnlyUseOrClobberInsns(const RtlBasicBlock& blk, bool skip_notes) {
  bool saw_use_or_clobber = false;
  for (const std::string& s : blk.instructions) {
    auto parsed = ParsePatternAndNotes(s);
    if (!parsed.ok()) {
      return false;
    }
    if (skip_notes && parsed->pattern.op == RtlOp::kNote) {
      continue;
    }
    if (parsed->pattern.op != RtlOp::kUse && parsed->pattern.op != RtlOp::kClobber) {
      return false;
    }
    saw_use_or_clobber = true;
  }
  return saw_use_or_clobber;
}

bool BlockStartsWithUseOrClobberInsn(const RtlBasicBlock& blk) {
  for (const std::string& s : blk.instructions) {
    auto parsed = ParsePatternAndNotes(s);
    if (!parsed.ok()) {
      return false;
    }
    if (parsed->pattern.op == RtlOp::kNote) {
      continue;
    }
    return parsed->pattern.op == RtlOp::kUse || parsed->pattern.op == RtlOp::kClobber;
  }
  return false;
}

bool RunsDbrSchedule(const CompilationProfile& profile) {
  return ParseProfileFlagsForReorg(profile).RunsDbrSchedule();
}

MipsDelaySlotOptions MakeMipsDelaySlotOptions(const CompilationProfile& profile,
                                              MipsDelaySlotKind kind,
                                              MipsDelaySlotAnnulMode annul_mode, bool gp64,
                                              bool fp64) {
  const ParsedCompilerFlags flags = ParseProfileFlagsForReorg(profile);
  // `config/mips/mips.c:3160-3183`: GCC 2.7.2 `cc1` defaults `mips_isa` to 1
  // when no explicit `-mips1..4` flag is supplied (unlike GAS's default 3).
  // `config/mips/mips.h:683-685` (`CC1_SPEC`, mirroring
  // `sched_model.cc:1224-1245`): `-mips3`/`-mips4` implicitly enable `-mgp64`
  // and (unless `-msingle-float` or `-m4650`) `-mfp64`; explicit
  // `-mgp32`/`-mgp64`/`-mfp32`/`-mfp64` override the ISA defaults.
  int explicit_isa = 0;
  bool abicalls = false;
  bool has_msingle_float = false;
  bool has_m4650 = false;
  for (const std::string& tok : flags.raw_tokens) {
    if (tok == "-mips1") {
      explicit_isa = 1;
    } else if (tok == "-mips2") {
      explicit_isa = 2;
    } else if (tok == "-mips3") {
      explicit_isa = 3;
    } else if (tok == "-mips4") {
      explicit_isa = 4;
    } else if (tok == "-mabicalls") {
      abicalls = true;
    } else if (tok == "-mno-abicalls") {
      abicalls = false;
    } else if (tok == "-msingle-float") {
      has_msingle_float = true;
    } else if (tok == "-mdouble-float") {
      has_msingle_float = false;
    } else if (tok == "-m4650") {
      has_m4650 = true;
    } else if (tok == "-mno-4650") {
      has_m4650 = false;
    }
  }
  const int mips_isa = (explicit_isa != 0) ? explicit_isa : 1;
  bool effective_gp64 = gp64;
  bool effective_fp64 = fp64;
  if (explicit_isa == 3 || explicit_isa == 4) {
    effective_gp64 = true;
    effective_fp64 = !has_msingle_float && !has_m4650;
  } else if (explicit_isa == 1 || explicit_isa == 2) {
    effective_gp64 = false;
    effective_fp64 = false;
  }
  for (const std::string& tok : flags.raw_tokens) {
    if (tok == "-mgp64") {
      effective_gp64 = true;
    } else if (tok == "-mgp32") {
      effective_gp64 = false;
    } else if (tok == "-mfp64") {
      effective_fp64 = true;
    } else if (tok == "-mfp32") {
      effective_fp64 = false;
    }
  }
  return MipsDelaySlotOptions{
      .gp64 = effective_gp64,
      .fp64 = effective_fp64,
      .mips_isa = mips_isa,
      .abicalls = abicalls,
      .kind = kind,
      .annul_mode = annul_mode,
  };
}

std::string CanonicalLabelTokenForBlock(const RtlControlFlowGraph& cfg, size_t target_b) {
  size_t label_idx = 0;
  const size_t limit = std::min(target_b, cfg.rpo_blocks.size());
  for (size_t i = 0; i < limit; ++i) {
    if (cfg.rpo_blocks[i].has_label) {
      ++label_idx;
    }
  }
  return absl::StrCat("L", label_idx);
}

bool IsReorgStopSearchPattern(const RtlExpr& pat) {
  return IsAnyJumpOrReturnTopExpr(pat) || pat.op == RtlOp::kBarrier || pat.op == RtlOp::kSequence ||
         pat.op == RtlOp::kAsmInput || pat.op == RtlOp::kAsmOperands;
}

std::optional<size_t> FindSharedUseBridgeTarget(const RtlControlFlowGraph& cfg,
                                                absl::Span<const std::vector<size_t>> preds,
                                                size_t pred_b) {
  const size_t num_blocks = cfg.rpo_blocks.size();
  if (pred_b + 2 >= num_blocks || pred_b + 2 >= preds.size()) {
    return std::nullopt;
  }
  const RtlBasicBlock& pred_blk = cfg.rpo_blocks[pred_b];
  if (pred_blk.instructions.empty() || pred_blk.successors.size() != 1 ||
      pred_blk.successors[0] != pred_b + 1) {
    return std::nullopt;
  }
  const size_t bridge_b = pred_b + 1;
  const size_t after_b = pred_b + 2;
  const RtlBasicBlock& bridge_blk = cfg.rpo_blocks[bridge_b];
  if (!bridge_blk.has_label || bridge_blk.successors.size() != 1 ||
      bridge_blk.successors[0] != after_b || !BlockHasOnlyUseOrClobberInsns(bridge_blk)) {
    return std::nullopt;
  }
  auto last_parsed = ParsePatternAndNotes(pred_blk.instructions.back());
  if (!last_parsed.ok() || IsAnyJumpOrReturnTopExpr(last_parsed->pattern)) {
    return std::nullopt;
  }
  for (size_t p1 : preds[bridge_b]) {
    if (p1 == pred_b) {
      continue;
    }
    const std::optional<RtlExpr> slot1 = ExtractInStructCondSlotTargeting(cfg, p1, bridge_b);
    if (!slot1.has_value()) {
      continue;
    }
    for (size_t p2 : preds[after_b]) {
      if (p2 == bridge_b) {
        continue;
      }
      const std::optional<RtlExpr> slot2 = ExtractInStructCondSlotTargeting(cfg, p2, after_b);
      if (slot2.has_value() && *slot2 == *slot1) {
        return bridge_b;
      }
    }
  }
  return std::nullopt;
}

bool HasBackwardSimpleDelaySlotCandidateBefore(const RtlBasicBlock& blk, size_t bearer_idx,
                                               const RtlExpr& delay_bearer_pat,
                                               const MipsDelaySlotOptions& options) {
  if (bearer_idx == 0 || bearer_idx > blk.instructions.size()) {
    return false;
  }
  // Mirrors `reorg.c:2903-2954` + `reorg.c:320, 625`: track `set.volatil` and
  // `needed.volatil` with GCC 2.7.2's exact overwrite-on-MEM assignment
  // semantics during the backward scan.
  bool set_volatil = false;
  bool needed_volatil = false;
  UpdateSetVolatileFlagForReorg(delay_bearer_pat, /*in_dest=*/false,
                                /*include_delayed_effects=*/false, &set_volatil);
  UpdateReferencedVolatileFlagForReorg(delay_bearer_pat, &needed_volatil);
  std::vector<RtlExpr> intervening;
  for (size_t i = bearer_idx; i > 0;) {
    --i;
    auto parsed = ParsePatternAndNotes(blk.instructions[i]);
    if (!parsed.ok()) {
      return false;
    }
    const RtlExpr& pat = parsed->pattern;
    if (pat.op == RtlOp::kNote || pat.op == RtlOp::kUse || pat.op == RtlOp::kClobber) {
      continue;
    }
    if (IsReorgStopSearchPattern(pat)) {
      return false;
    }
    bool conflicts = set_volatil || needed_volatil || ExprHasVolatileForReorg(pat) ||
                     PatternsConflictWithDelayBearerImpl(pat, delay_bearer_pat,
                                                         /*check_volatile=*/false);
    if (!conflicts) {
      for (const RtlExpr& later : intervening) {
        if (PatternsConflictForReorgImpl(pat, later, /*check_volatile=*/false)) {
          conflicts = true;
          break;
        }
      }
    }
    if (!conflicts && IsEligibleForMipsDelaySlot(pat, options)) {
      return true;
    }
    UpdateSetVolatileFlagForReorg(pat, /*in_dest=*/false, /*include_delayed_effects=*/true,
                                  &set_volatil);
    UpdateReferencedVolatileFlagForReorg(pat, &needed_volatil);
    intervening.push_back(pat);
  }
  return false;
}

bool HasBackwardSimpleDelaySlotCandidate(const RtlBasicBlock& blk, const RtlExpr& delay_bearer_pat,
                                         const MipsDelaySlotOptions& options) {
  if (blk.instructions.size() < 2) {
    return false;
  }
  return HasBackwardSimpleDelaySlotCandidateBefore(blk, blk.instructions.size() - 1,
                                                   delay_bearer_pat, options);
}

bool CanBackwardSimpleDelayScanPickSlotAt(absl::Span<const std::string> without_slot,
                                          size_t cand_blk_pos, size_t orig_head_blk,
                                          const RtlPatternAndNotes& slot_pn,
                                          const RtlExpr& delay_bearer_pat,
                                          const MipsDelaySlotOptions& options,
                                          bool allow_update_reg_dead_notes) {
  if (cand_blk_pos > orig_head_blk || orig_head_blk > without_slot.size()) {
    return false;
  }
  if (cand_blk_pos == orig_head_blk) {
    return true;
  }
  auto reg_dead_notes_conflict = [](const std::vector<RtlRegNote>& notes,
                                    const RtlExpr& expr) -> bool {
    for (const RtlRegNote& note : notes) {
      if (note.kind == RtlMachineMode::kRegDead && note.datum.IsReg() &&
          expr.ContainsReg(note.datum.RegNo())) {
        return true;
      }
    }
    return false;
  };
  std::vector<RtlPatternAndNotes> window;
  window.reserve(orig_head_blk - cand_blk_pos);
  for (size_t i = cand_blk_pos; i < orig_head_blk; ++i) {
    auto parsed = ParsePatternAndNotes(without_slot[i]);
    if (!parsed.ok()) {
      return false;
    }
    const RtlExpr& pat = parsed->pattern;
    if (pat.op == RtlOp::kNote || pat.op == RtlOp::kUse || pat.op == RtlOp::kClobber) {
      // `reorg.c:2917-2918`: `fill_simple_delay_slots` skips `USE` and
      // `CLOBBER` insns before checking resource conflicts.
      continue;
    }
    if (IsReorgStopSearchPattern(pat) || ContainsCallInExpr(pat)) {
      return false;
    }
    if (PatternsConflictForReorgImpl(pat, slot_pn.pattern, /*check_volatile=*/false) ||
        (!allow_update_reg_dead_notes &&
         (reg_dead_notes_conflict(slot_pn.reg_notes, pat) ||
          reg_dead_notes_conflict(parsed->reg_notes, slot_pn.pattern)))) {
      return false;
    }
    window.push_back(std::move(*parsed));
  }
  // Mirrors `reorg.c:2903-2954` + `reorg.c:320, 625`: walk backward from
  // `orig_head_blk - 1` down to `cand_blk_pos` maintaining `set.volatil` and
  // `needed.volatil` with GCC 2.7.2's overwrite-on-MEM assignment semantics so
  // a non-volatile store/load clears a prior volatile flag during the scan.
  bool set_volatil = false;
  bool needed_volatil = false;
  UpdateSetVolatileFlagForReorg(delay_bearer_pat, /*in_dest=*/false,
                                /*include_delayed_effects=*/false, &set_volatil);
  UpdateReferencedVolatileFlagForReorg(delay_bearer_pat, &needed_volatil);
  for (size_t rev = window.size(); rev > 0; --rev) {
    const size_t m = rev - 1;
    const RtlExpr& m_pat = window[m].pattern;
    const bool m_vol_conflict = set_volatil || needed_volatil || ExprHasVolatileForReorg(m_pat);
    if (!m_vol_conflict && IsEligibleForMipsDelaySlot(m_pat, options) &&
        !PatternsConflictWithDelayBearerImpl(m_pat, delay_bearer_pat, /*check_volatile=*/false)) {
      bool blocked_by_later = false;
      for (size_t later = m + 1; later < window.size(); ++later) {
        if (PatternsConflictForReorgImpl(m_pat, window[later].pattern, /*check_volatile=*/false)) {
          blocked_by_later = true;
          break;
        }
      }
      if (!blocked_by_later) {
        return false;
      }
    }
    UpdateSetVolatileFlagForReorg(m_pat, /*in_dest=*/false, /*include_delayed_effects=*/true,
                                  &set_volatil);
    UpdateReferencedVolatileFlagForReorg(m_pat, &needed_volatil);
  }
  return !set_volatil && !needed_volatil && !ExprHasVolatileForReorg(slot_pn.pattern);
}

namespace {

// Models `reorg.c:3300, 3380, 3399` + `emit-rtl.c:2006-2075` (`try_split (pat,
// trial, 0)`): returns true when a multi-instruction MIPS pattern matches a
// non-debug `define_split` in `config/mips/mips.md` whose first split
// instruction has `dslot == "no"` and `length == "1"`, making it eligible for
// a forward thread delay slot under `options`.
bool CanTrySplitProduceFirstEligibleMipsDelaySlot(const RtlExpr& pat,
                                                  const MipsDelaySlotOptions& options) {
  if (options.annul_mode == MipsDelaySlotAnnulMode::kAnnulTrue) {
    return false;
  }
  if (options.annul_mode == MipsDelaySlotAnnulMode::kAnnulFalse &&
      (options.kind != MipsDelaySlotKind::kBranch || options.mips_isa < 2)) {
    return false;
  }
  if (options.kind == MipsDelaySlotKind::kCall && options.abicalls) {
    return false;
  }
  auto is_gpr = [](const RtlExpr& e) {
    return e.IsReg() && !e.IsArgPointerReg() && e.RegNo() >= 0 && e.RegNo() < 32;
  };
  if (pat.IsSet()) {
    const RtlExpr& dst = pat.SetDest();
    const RtlExpr& src = pat.SetSrc();
    // `config/mips/mips.md:3208-3221` + `config/mips/mips.c:416-436`
    // (`large_int` `movsi` -> `lui` + `ori`, first insn `length == 1`).
    if (is_gpr(dst) && dst.mode == RtlMachineMode::kSi && src.IsConstInt()) {
      const int64_t v = src.IntVal();
      const bool fits_single = (v >= -32768 && v <= 65535) || ((v & 0xffffLL) == 0);
      return !fits_single;
    }
    if (options.gp64) {
      return false;
    }
    // `config/mips/mips.md:3050-3059` (`movdi` GPR-to-GPR) and
    // `config/mips/mips.md:3540-3548` (`movdf` GPR-to-GPR) -> two `SI` moves.
    if (is_gpr(dst) && is_gpr(src) &&
        ((dst.mode == RtlMachineMode::kDi && src.mode == RtlMachineMode::kDi) ||
         (dst.mode == RtlMachineMode::kDf && src.mode == RtlMachineMode::kDf))) {
      return true;
    }
    if (!is_gpr(dst) || dst.mode != RtlMachineMode::kDi || src.mode != RtlMachineMode::kDi) {
      return false;
    }
    // `config/mips/mips.md:1781-1790, 1824-1835` (`not:DI`, `not:DI (ior:DI ...)`).
    if (src.op == RtlOp::kNot && src.children.size() == 1) {
      const RtlExpr& inner = src.children[0];
      if (is_gpr(inner)) {
        return true;
      }
      if (inner.op == RtlOp::kIor && inner.mode == RtlMachineMode::kDi &&
          inner.children.size() == 2 && is_gpr(inner.children[0]) && is_gpr(inner.children[1])) {
        return true;
      }
      return false;
    }
    // `config/mips/mips.md:1876-1887, 1934-1945, 1979-1990` (`and`/`ior`/`xor`:DI).
    if ((src.op == RtlOp::kAnd || src.op == RtlOp::kIor || src.op == RtlOp::kXor) &&
        src.children.size() == 2 && is_gpr(src.children[0]) && is_gpr(src.children[1])) {
      return true;
    }
    return false;
  }
  if (!options.gp64 && pat.op == RtlOp::kParallel && pat.children.size() == 2 &&
      pat.children[0].IsSet() && pat.children[1].op == RtlOp::kClobber &&
      pat.children[1].children.size() == 1 && is_gpr(pat.children[1].children[0]) &&
      pat.children[1].children[0].mode == RtlMachineMode::kSi) {
    const RtlExpr& dst = pat.children[0].SetDest();
    const RtlExpr& src = pat.children[0].SetSrc();
    if (!is_gpr(dst) || dst.mode != RtlMachineMode::kDi || src.mode != RtlMachineMode::kDi ||
        src.children.size() != 2 || !is_gpr(src.children[0])) {
      return false;
    }
    // `config/mips/mips.md:424-480` (`adddi3` GPR+GPR).
    if (src.op == RtlOp::kPlus && is_gpr(src.children[1])) {
      return dst.RegNo() != src.children[0].RegNo() || dst.RegNo() != src.children[1].RegNo();
    }
    // `config/mips/mips.md:652-704` (`subdi3` GPR-GPR).
    if (src.op == RtlOp::kMinus && is_gpr(src.children[1])) {
      return true;
    }
    // `config/mips/mips.md:496-540, 720-764` (`adddi3`/`subdi3` positive `small_int`).
    if ((src.op == RtlOp::kPlus || src.op == RtlOp::kMinus) && src.children[1].IsConstInt()) {
      const int64_t v = src.children[1].IntVal();
      return v > 0 && v <= 32767;
    }
    // `config/mips/mips.md:3773-3893, 3999-4118, 4225-4344` (32-bit `DI` constant shifts).
    if ((src.op == RtlOp::kAshift || src.op == RtlOp::kAshiftrt || src.op == RtlOp::kLshiftrt) &&
        src.children[1].IsConstInt()) {
      const int64_t v = src.children[1].IntVal();
      return v >= -32768 && v <= 32767 && (v & 63) != 0;
    }
  }
  return false;
}

}  // namespace

bool CanThreadSupplyDelaySlot(const RtlControlFlowGraph& cfg,
                              absl::Span<const std::vector<size_t>> preds, size_t start_b,
                              size_t jumper_b, const MipsDelaySlotOptions& options,
                              bool allow_annul_false) {
  const size_t num_blocks = cfg.rpo_blocks.size();
  if (start_b >= num_blocks || preds.size() < num_blocks) {
    return false;
  }
  size_t cur_b = start_b;
  for (size_t steps = 0; steps < num_blocks && cur_b < num_blocks; ++steps) {
    const RtlBasicBlock& blk = cfg.rpo_blocks[cur_b];
    if (BlockHasActiveInsn(blk)) {
      break;
    }
    if (blk.successors.size() != 1 || blk.successors[0] >= num_blocks) {
      return false;
    }
    cur_b = blk.successors[0];
  }
  if (cur_b >= num_blocks || !BlockHasActiveInsn(cfg.rpo_blocks[cur_b])) {
    return false;
  }

  const RtlBasicBlock& blk = cfg.rpo_blocks[cur_b];
  bool own_thread = false;
  if (cur_b == jumper_b + 1) {
    own_thread = !blk.has_label && preds[cur_b].size() == 1 && preds[cur_b][0] == jumper_b;
  } else {
    const bool prev_falls_through =
        cur_b > 0 && std::find(cfg.rpo_blocks[cur_b - 1].successors.begin(),
                               cfg.rpo_blocks[cur_b - 1].successors.end(),
                               cur_b) != cfg.rpo_blocks[cur_b - 1].successors.end();
    own_thread = !prev_falls_through && preds[cur_b].size() == 1 && preds[cur_b][0] == jumper_b;
  }

  MipsDelaySlotOptions annul_false_opts = options;
  annul_false_opts.annul_mode = MipsDelaySlotAnnulMode::kAnnulFalse;

  std::vector<RtlExpr> earlier;
  for (const std::string& insn_str : blk.instructions) {
    auto parsed = ParsePatternAndNotes(insn_str);
    if (!parsed.ok()) {
      return false;
    }
    const RtlExpr& pat = parsed->pattern;
    if (pat.op == RtlOp::kNote || pat.op == RtlOp::kUse || pat.op == RtlOp::kClobber) {
      continue;
    }
    if (pat.op == RtlOp::kSequence) {
      // `reorg.c:1624-1627, 3500-3512, 4330-4332`: `fill_simple_delay_slots`
      // wraps all `CALL_INSN`s and backward-fillable `JUMP_INSN`s before
      // `fill_eager_delay_slots` scans `jumper_b`. `stop_search_p` stops at a
      // `SEQUENCE`, and `steal_delay_list_from_target` (`reorg.c:1625`) only
      // steals from a `JUMP_INSN` `SEQUENCE` whose head is dominated by the
      // incoming condition — for an unconditional jump (`const_true_rtx`), only
      // an unconditional jump or `RETURN` `SEQUENCE` qualifies (never a
      // conditional branch `SEQUENCE`, nor a `CALL_INSN` `SEQUENCE`).
      if (cur_b > jumper_b && pat.children.size() == 2 && pat.children[0].op == RtlOp::kJumpInsn &&
          !pat.children[1].flags.in_struct) {
        auto head_pn = RtlPatternAndNotes::FromSequenceSubInsn(pat.children[0]);
        auto slot_pn = RtlPatternAndNotes::FromSequenceSubInsn(pat.children[1]);
        const bool head_is_uncond_or_return =
            head_pn.ok() &&
            (IsSimpleUncondJumpExpr(head_pn->pattern) || IsReturnExpr(head_pn->pattern));
        if (head_is_uncond_or_return && slot_pn.ok()) {
          bool conflicts = false;
          for (const RtlExpr& prev : earlier) {
            if (PatternsConflictForReorg(slot_pn->pattern, prev)) {
              conflicts = true;
              break;
            }
          }
          if (!conflicts) {
            if (options.kind == MipsDelaySlotKind::kJump) {
              if (IsEligibleForMipsDelaySlot(slot_pn->pattern, options)) {
                return true;
              }
            } else {
              const bool is_mem_store =
                  slot_pn->pattern.IsSet() && slot_pn->pattern.SetDest().IsMem();
              if (!PatternMayTrapForReorg(slot_pn->pattern) && !is_mem_store &&
                  IsEligibleForMipsDelaySlot(slot_pn->pattern, options)) {
                return true;
              }
              if (allow_annul_false &&
                  IsEligibleForMipsDelaySlot(slot_pn->pattern, annul_false_opts)) {
                return true;
              }
            }
          }
        }
      }
      return false;
    }
    if (IsReorgStopSearchPattern(pat)) {
      return false;
    }
    bool conflicts = false;
    for (const RtlExpr& prev : earlier) {
      if (PatternsConflictForReorg(pat, prev)) {
        conflicts = true;
        break;
      }
    }
    if (!conflicts) {
      const auto eligible_with_split = [&](const MipsDelaySlotOptions& opts) {
        return IsEligibleForMipsDelaySlot(pat, opts) ||
               CanTrySplitProduceFirstEligibleMipsDelaySlot(pat, opts);
      };
      if (options.kind == MipsDelaySlotKind::kJump) {
        if (eligible_with_split(options)) {
          return true;
        }
      } else {
        const bool is_mem_store = pat.IsSet() && pat.SetDest().IsMem();
        // `reorg.c:3300`: `try_split` splits the first insn of `thread`
        // (`earlier.empty()`) before the loop's `may_trap_p` test (`3377`),
        // turning a 32-bit GPR `movdf` into a non-trapping `SImode` move.
        const bool split_removes_fp_trap =
            earlier.empty() && pat.IsSet() && pat.SetDest().mode == RtlMachineMode::kDf &&
            CanTrySplitProduceFirstEligibleMipsDelaySlot(pat, options);
        if ((!PatternMayTrapForReorg(pat) || split_removes_fp_trap) && !is_mem_store &&
            eligible_with_split(options)) {
          return true;
        }
        if (allow_annul_false && eligible_with_split(annul_false_opts)) {
          return true;
        }
      }
    }
    if (!own_thread) {
      break;
    }
    earlier.push_back(pat);
  }
  return false;
}

bool HasAnyUnfilledTrivialSimpleDelaySlot(const RtlControlFlowGraph& cfg,
                                          const CompilationProfile& profile) {
  for (const RtlBasicBlock& blk : cfg.rpo_blocks) {
    if (blk.instructions.size() < 2) {
      continue;
    }
    for (size_t i = 1; i < blk.instructions.size(); ++i) {
      auto parsed = ParsePatternAndNotes(blk.instructions[i]);
      if (!parsed.ok() || parsed->pattern.op == RtlOp::kSequence ||
          IsTableJumpExpr(parsed->pattern)) {
        continue;
      }
      const RtlExpr& pat = parsed->pattern;
      std::optional<MipsDelaySlotKind> kind;
      if (ContainsCallInExpr(pat)) {
        // `reorg.c:4330` (`fill_simple_delay_slots(first, 1)`): calls are
        // interior insns whose delay slots are filled before jumps.
        kind = MipsDelaySlotKind::kCall;
      } else if (i + 1 == blk.instructions.size()) {
        if (IsCondJumpExpr(pat)) {
          kind = MipsDelaySlotKind::kBranch;
        } else if (IsSimpleUncondJumpExpr(pat) || IsReturnExpr(pat)) {
          kind = MipsDelaySlotKind::kJump;
        }
      }
      if (!kind.has_value()) {
        continue;
      }
      const MipsDelaySlotOptions opts = MakeMipsDelaySlotOptions(profile, *kind);
      if (HasBackwardSimpleDelaySlotCandidateBefore(blk, i, pat, opts)) {
        return true;
      }
    }
  }
  return false;
}

void MarkSelfLoopSpinWaitLoadsVolatile(RtlControlFlowGraph* cfg) {
  if (cfg == nullptr) {
    return;
  }
  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    RtlBasicBlock& blk = cfg->rpo_blocks[b];
    bool has_self_edge = false;
    for (size_t succ : blk.successors) {
      if (succ == b) {
        has_self_edge = true;
        break;
      }
    }
    if (!has_self_edge || blk.instructions.size() < 2) {
      continue;
    }

    auto last_parsed = ParsePatternAndNotes(blk.instructions.back());
    if (!last_parsed.ok() || last_parsed->pattern.op == RtlOp::kSequence ||
        !last_parsed->pattern.IsSet() || last_parsed->pattern.SetDest().op != RtlOp::kPc ||
        last_parsed->pattern.SetSrc().op != RtlOp::kIfThenElse) {
      continue;
    }

    auto first_parsed = ParsePatternAndNotes(blk.instructions.front());
    if (!first_parsed.ok() || !first_parsed->pattern.IsSet() ||
        !first_parsed->pattern.SetDest().IsReg()) {
      continue;
    }
    bool first_has_mem = false;
    std::vector<int> addr_regs;
    first_parsed->pattern.SetSrc().Visit([&](const RtlExpr& node) {
      if (node.IsMem()) {
        first_has_mem = true;
        node.MemAddr().Visit([&](const RtlExpr& addr_node) {
          if (addr_node.IsReg()) {
            addr_regs.push_back(addr_node.RegNo());
          }
        });
      }
    });
    if (!first_has_mem) {
      continue;
    }

    bool invalidated_in_loop = false;
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      auto p = ParsePatternAndNotes(blk.instructions[i]);
      if (!p.ok()) {
        invalidated_in_loop = true;
        break;
      }
      p->pattern.Visit([&](const RtlExpr& node) {
        if (node.op == RtlOp::kCall || node.op == RtlOp::kUnspecVolatile ||
            node.op == RtlOp::kAsmInput || node.op == RtlOp::kAsmOperands) {
          invalidated_in_loop = true;
        }
        if ((node.IsSet() || node.op == RtlOp::kClobber) && !node.children.empty()) {
          const RtlExpr& d = node.children[0];
          if (d.IsMem()) {
            invalidated_in_loop = true;
          } else if (d.IsReg()) {
            for (int ar : addr_regs) {
              if (d.RegNo() == ar) {
                invalidated_in_loop = true;
              }
            }
          }
        }
      });
      if (invalidated_in_loop) {
        break;
      }
    }
    if (invalidated_in_loop) {
      continue;
    }

    first_parsed->pattern.MutableSetSrc().Mutate([](RtlExpr& node) {
      if (node.IsMem()) {
        node.flags.volatil = true;
      }
    });
    blk.instructions.front() = FormatGccPrintRtlPatternAndNotes(
        first_parsed->pattern, first_parsed->reg_notes, first_parsed->bracketed_notes,
        /*call_fusage=*/{});
    blk.SyncRtlInsnsFromInstructions();
  }
}

}  // namespace rom_nom_nom::lifter
