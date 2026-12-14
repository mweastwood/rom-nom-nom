#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"
#include "absl/functional/function_ref.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "lifter/combine_model.h"
#include "lifter/mips_reg_alloc_common.h"
#include "lifter/rtl_match.h"

namespace rom_nom_nom::lifter::combine_model {
namespace {

inline constexpr int kStackPointerRegnum = 29;

int FloorLog2U32(UHostWideInt x) {
  if (x == 0) {
    return -1;
  }
  int log = 0;
  while (x >>= 1U) {
    ++log;
  }
  return log;
}

int RegEndNo(const RtlExpr& reg, const CombineTargetConfig& cfg) {
  const int r = reg.RegNo();
  if (r < 0 || r >= kFirstPseudoRegister) {
    return r + 1;
  }
  return r + HardRegnoNregs(r, RegModeInfo{reg.mode, reg.raw_mode}, cfg.mips_cfg);
}

bool RegRangesOverlap(int r1, int end1, int r2, int end2) {
  return r1 < end2 && r2 < end1;
}

bool IsConstantPVal(const RtlExpr& x) {
  return x.op == RtlOp::kConstInt || x.op == RtlOp::kConstDouble || x.op == RtlOp::kSymbolRef ||
         x.op == RtlOp::kLabelRef || x.op == RtlOp::kConst || x.op == RtlOp::kHigh;
}

int RegWordCount(RtlMachineMode mode, const CombineTargetConfig& cfg) {
  const int unit = cfg.UnitsPerWord();
  return (ModeByteSizeForCombine(mode) + unit - 1) / unit;
}

HostWideInt TruncateSignedForMode(int64_t val, RtlMachineMode mode) {
  const int bits = ModeBitSize(mode);
  const UHostWideInt uv = static_cast<UHostWideInt>(static_cast<HostWideInt>(val));
  if (bits <= 0 || bits >= kHostBitsPerWideInt) {
    return static_cast<HostWideInt>(uv);
  }
  const UHostWideInt mask = (UHostWideInt{1} << bits) - 1U;
  const UHostWideInt masked = uv & mask;
  if ((masked & (UHostWideInt{1} << (bits - 1))) != 0) {
    return static_cast<HostWideInt>(masked | ~mask);
  }
  return static_cast<HostWideInt>(masked);
}

bool IsSubregLowpartP(const RtlExpr& subreg, const CombineTargetConfig& cfg) {
  if (subreg.op != RtlOp::kSubreg || subreg.children.empty()) {
    return false;
  }
  const int inner_bytes = ModeByteSizeForCombine(subreg.children[0].mode);
  const int outer_bytes = ModeByteSizeForCombine(subreg.mode);
  const int unit = cfg.UnitsPerWord();
  if (!cfg.target_big_endian || outer_bytes >= inner_bytes || inner_bytes <= unit) {
    return subreg.int_val == 0;
  }
  const int expected_word = (inner_bytes - std::max(outer_bytes, unit)) / unit;
  return subreg.int_val == expected_word;
}

// Mirrors `rtlanal.c:1035-1072` (`note_stores`): unwraps `ZERO_EXTRACT`,
// `SIGN_EXTRACT`, `STRICT_LOW_PART`, and non-hard-reg `SUBREG`s, and iterates
// `PARALLEL` elements in reverse order.
void NoteStores(const RtlExpr& pat, absl::FunctionRef<void(const RtlExpr&, const RtlExpr&)> fn) {
  auto handle = [&](const RtlExpr& x) {
    if ((x.op != RtlOp::kSet && x.op != RtlOp::kClobber) || x.children.empty()) {
      return;
    }
    const RtlExpr* dest = &x.children[0];
    while ((dest->op == RtlOp::kSubreg || dest->op == RtlOp::kZeroExtract ||
            dest->op == RtlOp::kSignExtract || dest->op == RtlOp::kStrictLowPart) &&
           !dest->children.empty()) {
      if (dest->op == RtlOp::kSubreg && dest->children[0].op == RtlOp::kReg &&
          dest->children[0].RegNo() < kFirstPseudoRegister) {
        break;
      }
      dest = &dest->children[0];
    }
    fn(*dest, x);
  };
  if (pat.op == RtlOp::kSet || pat.op == RtlOp::kClobber) {
    handle(pat);
    return;
  }
  if (pat.op == RtlOp::kParallel) {
    for (int i = static_cast<int>(pat.children.size()) - 1; i >= 0; --i) {
      handle(pat.children[i]);
    }
  }
}

bool RegMentionedP(const RtlExpr& reg, const RtlExpr& expr) {
  if (reg.op == RtlOp::kScratch) {
    if (expr.op == RtlOp::kScratch && expr.mode == reg.mode) {
      return true;
    }
  } else if (RtxEqualP(expr, reg)) {
    return true;
  }
  for (const RtlExpr& ch : expr.children) {
    if (RegMentionedP(reg, ch)) {
      return true;
    }
  }
  return false;
}

const RtlExpr* SingleSetForInsn(const CombineInsn& insn) {
  if (!insn.IsRealInsn()) {
    return nullptr;
  }
  if (insn.pattern.IsSet()) {
    return &insn.pattern;
  }
  if (insn.pattern.op != RtlOp::kParallel) {
    return nullptr;
  }
  const RtlExpr* found = nullptr;
  for (const RtlExpr& elt : insn.pattern.children) {
    if (elt.op == RtlOp::kClobber || elt.op == RtlOp::kUse) {
      continue;
    }
    if (!elt.IsSet() || found != nullptr) {
      return nullptr;
    }
    found = &elt;
  }
  return found;
}

bool HasAsmOperands(const RtlExpr& expr) {
  bool found = false;
  expr.Visit([&](const RtlExpr& n) {
    if (n.op == RtlOp::kAsmOperands || n.op == RtlOp::kAsmInput) {
      found = true;
    }
  });
  return found;
}

bool FindRegFusage(const CombineInsn& insn, RtlOp kind, const RtlExpr& reg,
                   const CombineTargetConfig& cfg) {
  for (const RtlExpr& item : insn.call_fusage) {
    if (item.op == kind && !item.children.empty() &&
        RegOverlapMentionedP(reg, item.children[0], cfg)) {
      return true;
    }
  }
  return false;
}

int StepNext(absl::Span<const CombineInsn> insns, int idx) {
  if (idx < 0 || idx >= static_cast<int>(insns.size())) {
    return -1;
  }
  if (insns[idx].linked_stream) {
    return insns[idx].next_idx;
  }
  return (idx + 1 < static_cast<int>(insns.size())) ? (idx + 1) : -1;
}

int StepPrev(absl::Span<const CombineInsn> insns, int idx) {
  if (idx < 0 || idx >= static_cast<int>(insns.size())) {
    return -1;
  }
  if (insns[idx].linked_stream) {
    return insns[idx].prev_idx;
  }
  return (idx > 0) ? (idx - 1) : -1;
}

bool RegUsedBetweenP(const RtlExpr& reg, absl::Span<const CombineInsn> insns, int from_idx,
                     int to_idx, const CombineTargetConfig& cfg) {
  if (from_idx < 0 || to_idx < 0 || from_idx == to_idx) {
    return false;
  }
  for (int i = StepNext(insns, from_idx); i >= 0 && i != to_idx; i = StepNext(insns, i)) {
    if (!insns[i].IsRealInsn()) {
      continue;
    }
    if (RegOverlapMentionedP(reg, insns[i].pattern, cfg)) {
      return true;
    }
    if (insns[i].is_call && (FindRegFusage(insns[i], RtlOp::kUse, reg, cfg) ||
                             FindRegFusage(insns[i], RtlOp::kClobber, reg, cfg))) {
      return true;
    }
  }
  return false;
}

int NextActiveInsnIdx(absl::Span<const CombineInsn> insns, int from_idx) {
  for (int i = StepNext(insns, from_idx); i >= 0; i = StepNext(insns, i)) {
    if (insns[i].IsActiveInsn()) {
      return i;
    }
  }
  return -1;
}

// Mirrors `recog.c:575-663` (`find_single_use_1`).
RtlExpr* FindSingleUse1(const RtlExpr& dest, RtlExpr* loc, const CombineTargetConfig& cfg) {
  if (loc == nullptr) {
    return nullptr;
  }
  RtlExpr& x = *loc;
  switch (x.op) {
    case RtlOp::kConstInt:
    case RtlOp::kConst:
    case RtlOp::kLabelRef:
    case RtlOp::kSymbolRef:
    case RtlOp::kConstDouble:
    case RtlOp::kClobber:
      return nullptr;
    case RtlOp::kSet:
      if (x.children.size() == 2) {
        const RtlExpr& dst = x.children[0];
        const bool pure_write =
            dst.op == RtlOp::kCc0 || dst.op == RtlOp::kPc || dst.op == RtlOp::kReg ||
            (dst.op == RtlOp::kSubreg && !dst.children.empty() &&
             dst.children[0].op == RtlOp::kReg &&
             RegWordCount(dst.children[0].mode, cfg) == RegWordCount(dst.mode, cfg));
        if (pure_write) {
          return FindSingleUse1(dest, &x.children[1], cfg);
        }
      }
      break;
    case RtlOp::kMem:
    case RtlOp::kSubreg:
      if (!x.children.empty()) {
        return FindSingleUse1(dest, &x.children[0], cfg);
      }
      return nullptr;
    default:
      break;
  }

  RtlExpr* result = nullptr;
  for (int i = static_cast<int>(x.children.size()) - 1; i >= 0; --i) {
    RtlExpr* this_result = nullptr;
    if (RtxEqualP(dest, x.children[i]) ||
        (dest.op == RtlOp::kReg && x.children[i].op == RtlOp::kReg &&
         dest.RegNo() == x.children[i].RegNo())) {
      this_result = loc;
    } else {
      this_result = FindSingleUse1(dest, &x.children[i], cfg);
    }
    if (result == nullptr) {
      result = this_result;
    } else if (this_result != nullptr) {
      return nullptr;
    }
  }
  return result;
}

void MarkUsedRegsInExpr(const RtlExpr& expr, int insn_idx, const CombineTargetConfig& cfg,
                        absl::btree_map<int, int>* reg_next_use, absl::btree_set<int>* live_regs) {
  if (expr.op == RtlOp::kReg) {
    const int r = expr.RegNo();
    const int end = RegEndNo(expr, cfg);
    // Mirrors `flow.c:2456-2474`: mark all constituent hard regs live, but
    // record `reg_next_use` only on the base `regno`.
    (*reg_next_use)[r] = insn_idx;
    for (int j = r; j < end; ++j) {
      live_regs->insert(j);
    }
    return;
  }
  if (expr.op == RtlOp::kSet && expr.children.size() == 2) {
    // Mirrors `flow.c:2584-2606`: only mark `SUBREG` dest used when `REG_SIZE`
    // (word count) of the inner object exceeds the outer mode's word count.
    const RtlExpr* testreg = &expr.children[0];
    bool mark_dest = false;
    while ((testreg->op == RtlOp::kSubreg || testreg->op == RtlOp::kZeroExtract ||
            testreg->op == RtlOp::kSignExtract || testreg->op == RtlOp::kStrictLowPart) &&
           !testreg->children.empty()) {
      if (testreg->op == RtlOp::kZeroExtract || testreg->op == RtlOp::kSignExtract) {
        mark_dest = true;
        if (testreg->children.size() > 1) {
          MarkUsedRegsInExpr(testreg->children[1], insn_idx, cfg, reg_next_use, live_regs);
        }
        if (testreg->children.size() > 2) {
          MarkUsedRegsInExpr(testreg->children[2], insn_idx, cfg, reg_next_use, live_regs);
        }
      } else if (testreg->op == RtlOp::kStrictLowPart) {
        mark_dest = true;
      } else if (testreg->op == RtlOp::kSubreg &&
                 RegWordCount(testreg->children[0].mode, cfg) > RegWordCount(testreg->mode, cfg)) {
        mark_dest = true;
      }
      testreg = &testreg->children[0];
    }
    if (mark_dest) {
      MarkUsedRegsInExpr(*testreg, insn_idx, cfg, reg_next_use, live_regs);
    } else if (testreg->op == RtlOp::kMem && !testreg->children.empty()) {
      MarkUsedRegsInExpr(testreg->children[0], insn_idx, cfg, reg_next_use, live_regs);
    }
    MarkUsedRegsInExpr(expr.children[1], insn_idx, cfg, reg_next_use, live_regs);
    return;
  }
  if (expr.op == RtlOp::kClobber) {
    // Mirrors `flow.c:2369-2374`: a `(clobber (mem addr))` still uses `addr`.
    if (!expr.children.empty() && expr.children[0].op == RtlOp::kMem &&
        !expr.children[0].children.empty()) {
      MarkUsedRegsInExpr(expr.children[0].children[0], insn_idx, cfg, reg_next_use, live_regs);
    }
    return;
  }
  for (const RtlExpr& ch : expr.children) {
    MarkUsedRegsInExpr(ch, insn_idx, cfg, reg_next_use, live_regs);
  }
}

void ReplaceExactExpr(RtlExpr* root, const RtlExpr& from, const RtlExpr& to) {
  if (RtxEqualP(*root, from)) {
    *root = to;
    return;
  }
  for (RtlExpr& ch : root->children) {
    ReplaceExactExpr(&ch, from, to);
  }
}

bool ValidateLastValueRec(RtlExpr* expr, int tick, bool replace, const CombineValueState& state,
                          const CombineTargetConfig& cfg) {
  if (expr->op == RtlOp::kReg) {
    const int regno = expr->RegNo();
    const int end = RegEndNo(*expr, cfg);
    const auto sets_it = state.reg_n_sets.find(regno);
    const bool single_pseudo =
        regno >= kFirstPseudoRegister && sets_it != state.reg_n_sets.end() && sets_it->second == 1;
    for (int j = regno; j < end; ++j) {
      const auto inv_it = state.reg_last_set_invalid.find(j);
      const bool inv = inv_it != state.reg_last_set_invalid.end() && inv_it->second;
      const auto lbl_it = state.reg_last_set_label.find(j);
      const int last_lbl = lbl_it != state.reg_last_set_label.end() ? lbl_it->second : 0;
      if (inv || (!single_pseudo && last_lbl > tick)) {
        if (replace) {
          RtlExpr clob = RtlExpr::MakeClobber(RtlExpr::MakeConstInt(0));
          clob.mode = expr->mode;
          *expr = std::move(clob);
        }
        return replace;
      }
    }
    return true;
  }
  if (expr->op == RtlOp::kParallel || expr->op == RtlOp::kAsmOperands ||
      expr->op == RtlOp::kUnspec || expr->op == RtlOp::kUnspecVolatile) {
    return false;
  }
  for (RtlExpr& ch : expr->children) {
    if (!ValidateLastValueRec(&ch, tick, replace, state, cfg)) {
      return false;
    }
  }
  return true;
}

void UpdateTableTickRec(const RtlExpr& expr, int label_tick, const CombineTargetConfig& cfg,
                        absl::btree_map<int, int>* table_tick) {
  if (expr.op == RtlOp::kReg) {
    const int r = expr.RegNo();
    const int end = RegEndNo(expr, cfg);
    for (int j = r; j < end; ++j) {
      (*table_tick)[j] = label_tick;
    }
    return;
  }
  for (const RtlExpr& ch : expr.children) {
    UpdateTableTickRec(ch, label_tick, cfg, table_tick);
  }
}

bool RegScanIsPointer(const RtlExpr& reg, const absl::btree_set<int>& ptr_regs) {
  return reg.op == RtlOp::kReg && ptr_regs.contains(reg.RegNo());
}

void RegScanMarkRefs(const RtlExpr& x, absl::Span<const RtlRegNote> notes,
                     absl::btree_set<int>* ptr_regs) {
  if (x.op == RtlOp::kSet && x.children.size() == 2) {
    const RtlExpr& dst = x.children[0];
    const RtlExpr& src = x.children[1];
    // Mirrors `regclass.c:1805-1832` verbatim.
    if (dst.IsPseudoReg() && !dst.flags.volatil && !ptr_regs->contains(dst.RegNo())) {
      auto is_sym_const_lbl = [](const RtlExpr& e) {
        return e.op == RtlOp::kConst || e.op == RtlOp::kSymbolRef || e.op == RtlOp::kLabelRef;
      };
      bool mark = false;
      if (RegScanIsPointer(src, *ptr_regs)) {
        mark = true;
      } else if ((src.op == RtlOp::kPlus || src.op == RtlOp::kLoSum) && src.children.size() == 2 &&
                 src.children[1].op == RtlOp::kConstInt &&
                 RegScanIsPointer(src.children[0], *ptr_regs)) {
        mark = true;
      } else if (is_sym_const_lbl(src)) {
        mark = true;
      } else if (src.op == RtlOp::kHigh && !src.children.empty() &&
                 is_sym_const_lbl(src.children[0])) {
        mark = true;
      } else if ((src.op == RtlOp::kPlus || src.op == RtlOp::kLoSum) && src.children.size() == 2 &&
                 is_sym_const_lbl(src.children[1])) {
        mark = true;
      } else {
        for (const RtlRegNote& n : notes) {
          if (n.kind == RtlMachineMode::kRegEqual && is_sym_const_lbl(n.datum)) {
            mark = true;
            break;
          }
        }
      }
      if (mark) {
        ptr_regs->insert(dst.RegNo());
      }
    }
  }
  for (const RtlExpr& ch : x.children) {
    RegScanMarkRefs(ch, notes, ptr_regs);
  }
}

}  // namespace

bool HasExistingFlowState(const RtlControlFlowGraph& cfg) {
  for (const RtlBasicBlock& blk : cfg.rpo_blocks) {
    for (const RtlInsn& insn : blk.rtl_insns) {
      absl::StatusOr<RtlPatternAndNotes> pn = insn.ParseExprAndNotes();
      if (!pn.ok()) {
        continue;
      }
      for (const RtlRegNote& note : pn->reg_notes) {
        if (note.kind == RtlMachineMode::kRegDead || note.kind == RtlMachineMode::kRegUnused) {
          return true;
        }
      }
    }
  }
  for (const auto& [regno, len] : cfg.sideband.reg_live_length) {
    if (regno >= kFirstPseudoRegister && len != 0) {
      return true;
    }
  }
  return false;
}

std::vector<std::vector<int>> BuildBlockLogLinks(absl::Span<const CombineInsn> block_insns,
                                                 const CombineTargetConfig& cfg,
                                                 const absl::btree_set<int>* live_out) {
  const size_t n = block_insns.size();
  std::vector<std::vector<int>> links(n);
  absl::btree_map<int, int> reg_next_use;
  absl::btree_set<int> live_regs;
  if (live_out != nullptr) {
    live_regs = *live_out;
  }
  const HardRegSet call_used = CallUsedRegSet(cfg.mips_cfg);

  for (int i = static_cast<int>(n) - 1; i >= 0; --i) {
    const CombineInsn& insn = block_insns[i];
    if (!insn.IsRealInsn()) {
      continue;
    }
    auto process_set = [&](const RtlExpr& elem) {
      if ((elem.op != RtlOp::kSet && elem.op != RtlOp::kClobber) || elem.children.empty()) {
        return;
      }
      const RtlExpr& reg = UnwrapSubregOrExtract(elem.children[0]);
      if (reg.op != RtlOp::kReg) {
        return;
      }
      const int regno = reg.RegNo();
      if (regno < 0) {
        return;
      }
      // `flow.c:1977-2009`: never link `$fp`, fixed `$argp`, or `$sp`.
      if (regno == kFramePointerRegnum || regno == kArgPointerRegnum ||
          regno == kStackPointerRegnum) {
        return;
      }
      const int end = RegEndNo(reg, cfg);
      // Verbatim `flow.c:1990-2024`: `all_needed` is a 32-bit bitmask updated
      // via `&= (needed[...] & (1U << ((regno + n) % 32)))`, which always
      // clears to 0 when a hard reg spans multiple registers (`end > regno + 1`).
      UHostWideInt all_needed =
          live_regs.contains(regno) ? (UHostWideInt{1} << (regno % kHostBitsPerWideInt)) : 0U;
      for (int j = regno + 1; j < end; ++j) {
        const UHostWideInt bit =
            live_regs.contains(j) ? (UHostWideInt{1} << (j % kHostBitsPerWideInt)) : 0U;
        all_needed &= bit;
      }
      const auto y_it = reg_next_use.find(regno);
      const int y = (y_it != reg_next_use.end()) ? y_it->second : -1;
      for (int j = regno; j < end; ++j) {
        reg_next_use.erase(j);
        live_regs.erase(j);
      }
      // `flow.c:2076-2092`: prepend `i` onto `LOG_LINKS(y)`.
      if (all_needed != 0 && y >= 0 &&
          (regno >= kFirstPseudoRegister || !HasAsmOperands(block_insns[y].pattern))) {
        links[y].insert(links[y].begin(), i);
      }
    };

    if (insn.pattern.op == RtlOp::kParallel) {
      // `flow.c:1921-1926`: scan PARALLEL elements backwards.
      for (int j = static_cast<int>(insn.pattern.children.size()) - 1; j >= 0; --j) {
        process_set(insn.pattern.children[j]);
      }
    } else {
      process_set(insn.pattern);
    }

    if (insn.is_call) {
      for (int hr = 0; hr < kFirstPseudoRegister; ++hr) {
        if (call_used.TestBit(hr)) {
          reg_next_use.erase(hr);
          live_regs.erase(hr);
        }
      }
    }
    MarkUsedRegsInExpr(insn.pattern, i, cfg, &reg_next_use, &live_regs);
    if (insn.is_call) {
      for (const RtlExpr& fu : insn.call_fusage) {
        if (fu.op == RtlOp::kUse && !fu.children.empty()) {
          MarkUsedRegsInExpr(fu.children[0], i, cfg, &reg_next_use, &live_regs);
        }
      }
    }
  }
  return links;
}

absl::btree_set<int> SimulateRegScanPointerRegnos(const RtlControlFlowGraph& cfg,
                                                  bool include_restore_reg_data) {
  // Initial `REGNO_POINTER_FLAG` hard/virtual regs (`emit-rtl.c:3268-3276`).
  absl::btree_set<int> ptr_regs = {
      kArgPointerRegnum, kStackPointerRegnum, kFramePointerRegnum, 68, 69, 70, 71};
  for (int r : cfg.sideband.pointer_regnos) {
    ptr_regs.insert(r);
  }
  if (include_restore_reg_data) {
    // Mirrors `emit-rtl.c:3095-3197` (`restore_reg_data` / `restore_reg_data_1`),
    // which runs before `reg_scan` in both `RunCombineInstructions` and
    // `ExecuteCombinePassGranular` (`function_hooks.cc:4332-4335, 4382-4385`).
    for (const RtlBasicBlock& blk : cfg.rpo_blocks) {
      for (const RtlInsn& insn : blk.rtl_insns) {
        if (insn.loop_note_kind.has_value()) {
          continue;
        }
        absl::StatusOr<RtlPatternAndNotes> pn = insn.ParseExprAndNotes();
        if (!pn.ok()) {
          continue;
        }
        pn->pattern.Visit([&](const RtlExpr& n) {
          if (n.op == RtlOp::kMem && !n.children.empty() && n.children[0].op == RtlOp::kReg) {
            ptr_regs.insert(n.children[0].RegNo());
          }
        });
      }
    }
  }
  for (const RtlBasicBlock& blk : cfg.rpo_blocks) {
    for (const RtlInsn& insn : blk.rtl_insns) {
      if (insn.loop_note_kind.has_value()) {
        continue;
      }
      absl::StatusOr<RtlPatternAndNotes> pn = insn.ParseExprAndNotes();
      if (!pn.ok()) {
        continue;
      }
      RegScanMarkRefs(pn->pattern, pn->reg_notes, &ptr_regs);
    }
  }
  // Match `gcc_context.cc:3955`: expose user pseudos (`>= 72`).
  absl::btree_set<int> out;
  for (int r : ptr_regs) {
    if (r >= kMipsFirstUserPseudoRegister) {
      out.insert(r);
    }
  }
  return out;
}

bool IsVolatileInsnP(const RtlExpr& expr) {
  if (expr.op == RtlOp::kUnspecVolatile) {
    return true;
  }
  if (expr.op == RtlOp::kAsmOperands && expr.flags.volatil) {
    return true;
  }
  if (expr.op == RtlOp::kMem || expr.op == RtlOp::kCall || expr.op == RtlOp::kClobber) {
    return false;
  }
  for (const RtlExpr& ch : expr.children) {
    if (IsVolatileInsnP(ch)) {
      return true;
    }
  }
  return false;
}

bool IsVolatileRefsP(const RtlExpr& expr) {
  if (expr.op == RtlOp::kCall || expr.op == RtlOp::kUnspecVolatile) {
    return true;
  }
  if ((expr.op == RtlOp::kMem || expr.op == RtlOp::kAsmOperands) && expr.flags.volatil) {
    return true;
  }
  if (expr.op == RtlOp::kClobber) {
    return false;
  }
  for (const RtlExpr& ch : expr.children) {
    if (IsVolatileRefsP(ch)) {
      return true;
    }
  }
  return false;
}

bool IsSideEffectsP(const RtlExpr& expr) {
  if (expr.op == RtlOp::kClobber) {
    return expr.mode != RtlMachineMode::kVoid && expr.mode != RtlMachineMode::kNone;
  }
  if (expr.op == RtlOp::kCall || expr.op == RtlOp::kUnspecVolatile) {
    return true;
  }
  if ((expr.op == RtlOp::kMem || expr.op == RtlOp::kAsmOperands) && expr.flags.volatil) {
    return true;
  }
  for (const RtlExpr& ch : expr.children) {
    if (IsSideEffectsP(ch)) {
      return true;
    }
  }
  return false;
}

// Mirrors `rtlanal.c:700-750` (`refers_to_regno_p`), including hard-reg
// `SUBREG_WORD` offset + `HARD_REGNO_NREGS(inner_regno, GET_MODE(in))` and
// `723-743` skipping bare `REG` `SET_DEST` / `CLOBBER`.
bool RefersToRegnoP(int regno, int endregno, const RtlExpr& in, const CombineTargetConfig& cfg) {
  if (in.op == RtlOp::kReg) {
    const int i = in.RegNo();
    if (i < kFirstPseudoRegister) {
      const int i_end = i + HardRegnoNregs(i, RegModeInfo{in.mode, in.raw_mode}, cfg.mips_cfg);
      return RegRangesOverlap(regno, endregno, i, i_end);
    }
    return i >= regno && i < endregno;
  }
  if (in.op == RtlOp::kSubreg && !in.children.empty() && in.children[0].op == RtlOp::kReg &&
      in.children[0].RegNo() < kFirstPseudoRegister) {
    const int inner_regno = in.children[0].RegNo() + static_cast<int>(in.int_val);
    const int inner_end =
        inner_regno +
        (inner_regno < kFirstPseudoRegister
             ? HardRegnoNregs(inner_regno, RegModeInfo{in.mode, in.raw_mode}, cfg.mips_cfg)
             : 1);
    return RegRangesOverlap(regno, endregno, inner_regno, inner_end);
  }
  if ((in.op == RtlOp::kClobber || in.op == RtlOp::kSet) && !in.children.empty()) {
    const RtlExpr& dst = in.children[0];
    if (dst.op == RtlOp::kSubreg && !dst.children.empty() && dst.children[0].op == RtlOp::kReg &&
        dst.children[0].RegNo() >= kFirstPseudoRegister &&
        RefersToRegnoP(regno, endregno, dst.children[0], cfg)) {
      return true;
    }
    if (dst.op != RtlOp::kReg && RefersToRegnoP(regno, endregno, dst, cfg)) {
      return true;
    }
    if (in.op == RtlOp::kClobber || in.children.size() < 2) {
      return false;
    }
    return RefersToRegnoP(regno, endregno, in.children[1], cfg);
  }
  for (const RtlExpr& ch : in.children) {
    if (RefersToRegnoP(regno, endregno, ch, cfg)) {
      return true;
    }
  }
  return false;
}

bool RegOverlapMentionedP(const RtlExpr& reg, const RtlExpr& expr, const CombineTargetConfig& cfg) {
  if (IsConstantPVal(reg)) {
    return false;
  }
  const RtlExpr* x = &reg;
  while (x->op == RtlOp::kStrictLowPart && !x->children.empty()) {
    x = &x->children[0];
  }
  if (x->op == RtlOp::kSubreg && !x->children.empty()) {
    const RtlExpr& inner = x->children[0];
    if (inner.op == RtlOp::kReg) {
      int r = inner.RegNo();
      int end = r + 1;
      if (r < kFirstPseudoRegister) {
        r += static_cast<int>(x->int_val);
        end = r + (r < kFirstPseudoRegister
                       ? HardRegnoNregs(r, RegModeInfo{x->mode, x->raw_mode}, cfg.mips_cfg)
                       : 1);
      }
      return RefersToRegnoP(r, end, expr, cfg);
    }
    x = &inner;
  }
  if (x->op == RtlOp::kReg) {
    return RefersToRegnoP(x->RegNo(), RegEndNo(*x, cfg), expr, cfg);
  }
  if (x->op == RtlOp::kMem) {
    bool found_mem = false;
    expr.Visit([&](const RtlExpr& node) {
      if (node.op == RtlOp::kMem) {
        found_mem = true;
      }
    });
    return found_mem;
  }
  if (x->op == RtlOp::kScratch || x->op == RtlOp::kPc || x->op == RtlOp::kCc0) {
    return RegMentionedP(*x, expr);
  }
  return false;
}

bool RegReferencedP(const RtlExpr& reg, const RtlExpr& expr, const CombineTargetConfig& cfg) {
  if (expr.op == RtlOp::kSet && expr.children.size() == 2) {
    // Mirrors `rtlanal.c:347-357`: a `SUBREG(REG)` dest is a pure write (not a
    // read) whenever inner and outer modes span the same word count.
    const RtlExpr& dst = expr.children[0];
    const bool dest_is_pure_write =
        dst.op == RtlOp::kCc0 || dst.op == RtlOp::kPc || dst.op == RtlOp::kReg ||
        (dst.op == RtlOp::kSubreg && !dst.children.empty() && dst.children[0].op == RtlOp::kReg &&
         RegWordCount(dst.children[0].mode, cfg) == RegWordCount(dst.mode, cfg));
    if (!dest_is_pure_write && RegOverlapMentionedP(reg, dst, cfg)) {
      return true;
    }
    return RegOverlapMentionedP(reg, expr.children[1], cfg);
  }
  if (expr.op == RtlOp::kParallel) {
    for (const RtlExpr& elem : expr.children) {
      if (RegReferencedP(reg, elem, cfg)) {
        return true;
      }
    }
    return false;
  }
  if (expr.op == RtlOp::kClobber) {
    return false;
  }
  return RegOverlapMentionedP(reg, expr, cfg);
}

bool RegSetP(const RtlExpr& reg, const RtlExpr& expr, const CombineTargetConfig& cfg) {
  bool found = false;
  NoteStores(expr, [&](const RtlExpr& x, const RtlExpr&) {
    if (x.op != RtlOp::kMem && RegOverlapMentionedP(reg, x, cfg)) {
      found = true;
    }
  });
  return found;
}

bool RegSetInInsnP(const RtlExpr& reg, const CombineInsn& insn, const CombineTargetConfig& cfg) {
  if (FindRegNote(insn.reg_notes, RtlMachineMode::kRegInc, &reg)) {
    return true;
  }
  if (insn.is_call && ((reg.op == RtlOp::kReg && reg.RegNo() < kFirstPseudoRegister) ||
                       reg.op == RtlOp::kMem || FindRegFusage(insn, RtlOp::kClobber, reg, cfg))) {
    return true;
  }
  return RegSetP(reg, insn.pattern, cfg);
}

bool DeadOrSetRegnoP(const CombineInsn& insn, int test_regno, const CombineTargetConfig& cfg) {
  for (const RtlRegNote& n : insn.reg_notes) {
    if (n.kind != RtlMachineMode::kRegDead || n.datum.op != RtlOp::kReg) {
      continue;
    }
    const int r = n.datum.RegNo();
    const int end = RegEndNo(n.datum, cfg);
    if (test_regno >= r && test_regno < end) {
      return true;
    }
  }
  if (insn.is_call) {
    for (const RtlExpr& item : insn.call_fusage) {
      if (item.op == RtlOp::kClobber && !item.children.empty() &&
          item.children[0].op == RtlOp::kReg) {
        const int r = item.children[0].RegNo();
        const int end = RegEndNo(item.children[0], cfg);
        if (test_regno >= r && test_regno < end) {
          return true;
        }
      }
    }
  }
  auto check_set_or_clob = [&](const RtlExpr& body) -> bool {
    if ((body.op != RtlOp::kSet && body.op != RtlOp::kClobber) || body.children.empty()) {
      return false;
    }
    const RtlExpr* dest = &body.children[0];
    if (dest->op == RtlOp::kSubreg && !dest->children.empty() &&
        RegWordCount(dest->mode, cfg) == RegWordCount(dest->children[0].mode, cfg)) {
      dest = &dest->children[0];
    }
    if (dest->op != RtlOp::kReg) {
      return false;
    }
    const int r = dest->RegNo();
    const int end = RegEndNo(*dest, cfg);
    return test_regno >= r && test_regno < end;
  };
  if (insn.pattern.IsSet()) {
    return check_set_or_clob(insn.pattern);
  }
  if (insn.pattern.op == RtlOp::kParallel) {
    for (int i = static_cast<int>(insn.pattern.children.size()) - 1; i >= 0; --i) {
      if (check_set_or_clob(insn.pattern.children[i])) {
        return true;
      }
    }
  }
  return false;
}

bool DeadOrSetP(const CombineInsn& insn, const RtlExpr& reg, const CombineTargetConfig& cfg) {
  if (reg.op == RtlOp::kCc0) {
    return true;
  }
  if (reg.op != RtlOp::kReg) {
    return false;
  }
  const int r = reg.RegNo();
  const int end = RegEndNo(reg, cfg);
  for (int i = r; i < end; ++i) {
    if (!DeadOrSetRegnoP(insn, i, cfg)) {
      return false;
    }
  }
  return true;
}

bool FindRegNote(absl::Span<const RtlRegNote> notes, RtlMachineMode kind, const RtlExpr* datum) {
  for (const RtlRegNote& n : notes) {
    if (n.kind != kind) {
      continue;
    }
    if (datum == nullptr || RtxEqualP(n.datum, *datum)) {
      return true;
    }
  }
  return false;
}

RtlExpr* FindSingleUse(const RtlExpr& dest, absl::Span<CombineInsn> insns, int insn_idx,
                       const CombineTargetConfig& cfg, int* ploc_idx, int pending_other_idx,
                       RtlExpr* pending_other_pat) {
  if (dest.op != RtlOp::kReg || insn_idx < 0 || insn_idx >= static_cast<int>(insns.size())) {
    return nullptr;
  }
  auto next_nonnote = [&](int idx) -> int {
    int p = StepNext(insns, idx);
    while (p >= 0 && (insns[p].is_deleted_note || insns[p].is_loop_note)) {
      p = StepNext(insns, p);
    }
    return p;
  };
  for (int next = next_nonnote(insn_idx); next >= 0 && !insns[next].is_label;
       next = next_nonnote(next)) {
    if (insns[next].IsRealInsn() && DeadOrSetP(insns[next], dest, cfg)) {
      bool linked = false;
      for (int link_idx : insns[next].log_links) {
        if (link_idx == insn_idx) {
          linked = true;
          break;
        }
      }
      if (linked) {
        RtlExpr* pat_ptr = (next == pending_other_idx && pending_other_pat != nullptr)
                               ? pending_other_pat
                               : &insns[next].pattern;
        RtlExpr* res = FindSingleUse1(dest, pat_ptr, cfg);
        if (ploc_idx != nullptr) {
          *ploc_idx = next;
        }
        return res;
      }
    }
  }
  return nullptr;
}

RtlExpr ExpandFieldAssignment(const RtlExpr& set_expr, const CombineTargetConfig& cfg) {
  if (!set_expr.IsSet()) {
    return set_expr;
  }
  RtlExpr cur = set_expr;
  while (cur.IsSet()) {
    const RtlExpr& dst = cur.SetDest();
    RtlExpr inner;
    RtlExpr pos;
    int len = 0;

    if (dst.op == RtlOp::kStrictLowPart && !dst.children.empty() &&
        dst.children[0].op == RtlOp::kSubreg && !dst.children[0].children.empty()) {
      inner = dst.children[0].children[0];
      len = ModeBitSize(dst.children[0].mode);
      pos = RtlExpr::MakeConstInt(0);
    } else if (dst.op == RtlOp::kZeroExtract && dst.children.size() == 3 &&
               dst.children[1].op == RtlOp::kConstInt) {
      inner = dst.children[0];
      len = static_cast<int>(dst.children[1].int_val);
      pos = dst.children[2];
      // `combine.c:4934-4936`: wrap `inner` in `USE` when field spans past width.
      // (`BITS_BIG_ENDIAN == 0` on MIPS, so `combine.c:4938-4954` is never taken.)
      if (pos.op == RtlOp::kConstInt && pos.int_val + len > ModeBitSize(inner.mode)) {
        RtlExpr use_expr;
        use_expr.op = RtlOp::kUse;
        use_expr.mode = dst.mode;
        use_expr.children.push_back(std::move(inner));
        inner = std::move(use_expr);
      }
    } else if (dst.op == RtlOp::kSubreg && !dst.children.empty() &&
               RegWordCount(dst.mode, cfg) == RegWordCount(dst.children[0].mode, cfg)) {
      // `combine.c:4959-4969`: same-word-count `SUBREG` dest -> move to src.
      RtlExpr new_src = GenLowpartForCombine(dst.children[0].mode, cur.SetSrc(), cfg);
      cur = RtlExpr::MakeSet(dst.children[0], std::move(new_src));
      continue;
    } else {
      break;
    }

    while (inner.op == RtlOp::kSubreg && !inner.children.empty() && IsSubregLowpartP(inner, cfg)) {
      AssignDetached(&inner, std::move(inner.children[0]));
    }
    const RtlMachineMode compute_mode = inner.mode;
    if (len <= 0 || len >= kHostBitsPerWideInt) {
      break;
    }
    const UHostWideInt mask_val = (UHostWideInt{1} << len) - 1U;
    const RtlExpr mask_rtx = RtlExpr::MakeConstInt(static_cast<HostWideInt>(mask_val));
    const RtlExpr src_low = GenLowpartForCombine(compute_mode, cur.SetSrc(), cfg);

    // Mirrors `combine.c:4987-5002`: `(set inner (ior (and (not (ashift mask pos)) inner)
    // (ashift (and lowpart(src) mask) pos)))`, applying `gen_binary`/`gen_unary` constant folding.
    RtlExpr clear_part;
    RtlExpr insert_part;
    if (pos.op == RtlOp::kConstInt && pos.int_val >= 0 && pos.int_val < kHostBitsPerWideInt) {
      const int p = static_cast<int>(pos.int_val);
      const UHostWideInt shifted_mask = (mask_val << p) & ModeMask32(compute_mode);
      const HostWideInt inv_mask =
          TruncateSignedForMode(static_cast<HostWideInt>(~shifted_mask), compute_mode);
      clear_part = (inv_mask == 0) ? RtlExpr::MakeConstInt(0)
                                   : RtlExpr::MakeBinary(RtlOp::kAnd, compute_mode, inner,
                                                         RtlExpr::MakeConstInt(inv_mask));
      if (src_low.op == RtlOp::kConstInt) {
        const UHostWideInt masked_src =
            (static_cast<UHostWideInt>(static_cast<HostWideInt>(src_low.int_val)) & mask_val) << p;
        insert_part = RtlExpr::MakeConstInt(
            TruncateSignedForMode(static_cast<HostWideInt>(masked_src), compute_mode));
      } else {
        RtlExpr masked = RtlExpr::MakeBinary(RtlOp::kAnd, compute_mode, src_low, mask_rtx);
        insert_part =
            (p == 0) ? std::move(masked)
                     : RtlExpr::MakeBinary(RtlOp::kAshift, compute_mode, std::move(masked), pos);
      }
    } else {
      RtlExpr shifted_mask = RtlExpr::MakeBinary(RtlOp::kAshift, compute_mode, mask_rtx, pos);
      RtlExpr not_mask = RtlExpr::MakeUnary(RtlOp::kNot, compute_mode, std::move(shifted_mask));
      clear_part = RtlExpr::MakeBinary(RtlOp::kAnd, compute_mode, std::move(not_mask), inner);
      RtlExpr masked = RtlExpr::MakeBinary(RtlOp::kAnd, compute_mode, src_low, mask_rtx);
      insert_part = RtlExpr::MakeBinary(RtlOp::kAshift, compute_mode, std::move(masked), pos);
    }

    RtlExpr combined;
    if (clear_part.op == RtlOp::kConstInt && clear_part.int_val == 0) {
      combined = std::move(insert_part);
    } else if (insert_part.op == RtlOp::kConstInt && insert_part.int_val == 0) {
      combined = std::move(clear_part);
    } else {
      combined = RtlExpr::MakeBinary(RtlOp::kIor, compute_mode, std::move(clear_part),
                                     std::move(insert_part));
    }
    cur = RtlExpr::MakeSet(std::move(inner), std::move(combined));
  }
  return cur;
}

void CombineValueState::InitFromCfg(const RtlControlFlowGraph& cfg,
                                    const CombineTargetConfig& cfg_target) {
  *this = CombineValueState{};
  for (const auto& [r, cnt] : cfg.sideband.reg_n_sets) {
    reg_n_sets[r] = cnt;
  }
  for (const auto& [blk_id, live_set] : cfg.sideband.basic_block_live_at_start) {
    auto& dst = basic_block_live_at_start[static_cast<size_t>(blk_id)];
    for (int r : live_set) {
      dst.insert(r);
    }
  }
  // Compute `reg_basic_block` (`flow.c:2058-2061`) and fill `reg_n_sets` if absent.
  const bool need_sets = reg_n_sets.empty();
  for (size_t b = 0; b < cfg.rpo_blocks.size(); ++b) {
    for (const RtlInsn& insn : cfg.rpo_blocks[b].rtl_insns) {
      if (insn.loop_note_kind.has_value()) {
        continue;
      }
      absl::StatusOr<RtlExpr> expr = insn.ParseExpr();
      if (!expr.ok()) {
        continue;
      }
      expr->Visit([&](const RtlExpr& node) {
        if (node.IsPseudoReg()) {
          const int r = node.RegNo();
          auto it = reg_basic_block.find(r);
          if (it == reg_basic_block.end()) {
            reg_basic_block[r] = static_cast<int>(b);
          } else if (it->second != static_cast<int>(b)) {
            it->second = -1;  // `REG_BLOCK_GLOBAL`
          }
        }
      });
      if (need_sets) {
        NoteStores(*expr, [&](const RtlExpr& dst, const RtlExpr&) {
          const RtlExpr& base = UnwrapSubregOrExtract(dst);
          if (base.op == RtlOp::kReg) {
            const int end = RegEndNo(base, cfg_target);
            for (int j = base.RegNo(); j < end; ++j) {
              ++reg_n_sets[j];
            }
          }
        });
      }
    }
  }
}

void CombineValueState::ResetForMainPass() {
  nonzero_sign_valid = true;
  label_tick = 1;
  last_call_cuid = 0;
  mem_last_set = 0;
  subst_low_cuid = 0;
  reg_last_set_cuid.clear();
  reg_last_set_value.clear();
  reg_last_set_mode.clear();
  reg_last_set_nonzero_bits.clear();
  reg_last_set_sign_bit_copies.clear();
  reg_last_set_label.clear();
  reg_last_set_table_tick.clear();
  reg_last_set_invalid.clear();
  reg_last_death_cuid.clear();
  reg_last_death_idx.clear();
}

void CombineValueState::RecordValueForReg(const RtlExpr& reg, int insn_cuid, const RtlExpr* value,
                                          const CombineTargetConfig& cfg) {
  if (reg.op != RtlOp::kReg) {
    return;
  }
  const int regno = reg.RegNo();
  const int end = RegEndNo(reg, cfg);
  std::optional<RtlExpr> val_copy;
  if (value != nullptr) {
    val_copy = *value;
    if (insn_cuid > 0 && RegOverlapMentionedP(reg, *val_copy, cfg)) {
      subst_low_cuid = insn_cuid;
      if (std::optional<RtlExpr> prev = GetLastValue(reg, cfg); prev.has_value()) {
        ReplaceExactExpr(&*val_copy, reg, *prev);
      }
    }
  }
  for (int i = regno; i < end; ++i) {
    if (insn_cuid > 0) {
      reg_last_set_cuid[i] = insn_cuid;
    }
    reg_last_set_value.erase(i);
    reg_last_set_mode.erase(i);
    reg_last_set_nonzero_bits.erase(i);
    reg_last_set_sign_bit_copies.erase(i);
    reg_last_death_cuid.erase(i);
    reg_last_death_idx.erase(i);
  }
  if (val_copy.has_value()) {
    UpdateTableTickRec(*val_copy, label_tick, cfg, &reg_last_set_table_tick);
  }
  for (int i = regno; i < end; ++i) {
    reg_last_set_label[i] = label_tick;
    const auto tt = reg_last_set_table_tick.find(i);
    reg_last_set_invalid[i] =
        val_copy.has_value() && tt != reg_last_set_table_tick.end() && tt->second == label_tick;
  }
  if (val_copy.has_value() &&
      !ValidateLastValueRec(&*val_copy, reg_last_set_label[regno], /*replace=*/false, *this, cfg)) {
    if (!ValidateLastValueRec(&*val_copy, reg_last_set_label[regno], /*replace=*/true, *this,
                              cfg)) {
      val_copy.reset();
    }
  }
  if (val_copy.has_value()) {
    subst_low_cuid = insn_cuid;
    const UHostWideInt nz = NonzeroBits(*val_copy, reg.mode, cfg);
    const int sbc = NumSignBitCopies(*val_copy, reg.mode, cfg);
    reg_last_set_value[regno] = *val_copy;
    reg_last_set_mode[regno] = reg.mode;
    reg_last_set_nonzero_bits[regno] = nz;
    reg_last_set_sign_bit_copies[regno] = sbc;
  }
}

void CombineValueState::RecordDeadAndSetRegs(const CombineInsn& insn,
                                             const CombineTargetConfig& cfg) {
  RecordDeadAndSetRegsAt(insn, -1, cfg);
}

void CombineValueState::RecordDeadAndSetRegsAt(const CombineInsn& insn, int insn_idx,
                                               const CombineTargetConfig& cfg) {
  for (const RtlRegNote& note : insn.reg_notes) {
    if (note.kind == RtlMachineMode::kRegDead && note.datum.op == RtlOp::kReg) {
      const int end = RegEndNo(note.datum, cfg);
      for (int i = note.datum.RegNo(); i < end; ++i) {
        reg_last_death_cuid[i] = insn.cuid;
        if (insn_idx >= 0) {
          reg_last_death_idx[i] = insn_idx;
        }
      }
    } else if (note.kind == RtlMachineMode::kRegInc && note.datum.op == RtlOp::kReg) {
      RecordValueForReg(note.datum, insn.cuid, nullptr, cfg);
    }
  }
  if (insn.is_call) {
    const HardRegSet call_used = CallUsedRegSet(cfg.mips_cfg);
    for (int hr = 0; hr < kFirstPseudoRegister; ++hr) {
      if (call_used.TestBit(hr)) {
        reg_last_set_value.erase(hr);
        reg_last_set_mode.erase(hr);
        reg_last_set_nonzero_bits.erase(hr);
        reg_last_set_sign_bit_copies.erase(hr);
        reg_last_death_cuid.erase(hr);
        reg_last_death_idx.erase(hr);
      }
    }
    last_call_cuid = insn.cuid;
    mem_last_set = insn.cuid;
  }
  NoteStores(insn.pattern, [&](const RtlExpr& dest, const RtlExpr& setter) {
    const RtlExpr& base =
        (dest.op == RtlOp::kSubreg && !dest.children.empty()) ? dest.children[0] : dest;
    if (base.op == RtlOp::kReg) {
      if (setter.IsSet() && RtxEqualP(base, setter.SetDest())) {
        RecordValueForReg(base, insn.cuid, &setter.SetSrc(), cfg);
      } else if (setter.IsSet() && setter.SetDest().op == RtlOp::kSubreg &&
                 !setter.SetDest().children.empty() &&
                 RtxEqualP(setter.SetDest().children[0], base) &&
                 ModeBitSize(base.mode) <= cfg.BitsPerWord() &&
                 IsSubregLowpartP(setter.SetDest(), cfg)) {
        // Mirrors `combine.c:9878-9885`: lowpart `SUBREG` dest within one word.
        const RtlExpr low = GenLowpartForCombine(base.mode, setter.SetSrc(), cfg);
        RecordValueForReg(base, insn.cuid, &low, cfg);
      } else {
        RecordValueForReg(base, insn.cuid, nullptr, cfg);
      }
    } else if (base.op == RtlOp::kMem) {
      mem_last_set = insn.cuid;
    }
  });
}

void CombineValueState::SetNonzeroBitsAndSignCopies(const RtlExpr& pat,
                                                    const CombineTargetConfig& cfg) {
  NoteStores(pat, [&](const RtlExpr& x, const RtlExpr& set_or_clob) {
    if (!x.IsPseudoReg()) {
      return;
    }
    const int r = x.RegNo();
    const auto sets_it = reg_n_sets.find(r);
    const auto bb_it = reg_basic_block.find(r);
    const auto live0_it = basic_block_live_at_start.find(0);
    const bool live_entry =
        live0_it != basic_block_live_at_start.end() && live0_it->second.contains(r);
    // `combine.c:724-732`: multi-set cross-block pseudo not live at entry, `<= 32` bits.
    if (sets_it == reg_n_sets.end() || sets_it->second <= 1 || bb_it == reg_basic_block.end() ||
        bb_it->second >= 0 || live_entry || ModeBitSize(x.mode) > kHostBitsPerWideInt) {
      return;
    }
    if (set_or_clob.op == RtlOp::kClobber) {
      reg_nonzero_bits[r] = ModeMask32(x.mode);
      reg_sign_bit_copies[r] = 0;
      return;
    }
    const RtlExpr expanded = ExpandFieldAssignment(set_or_clob, cfg);
    const RtlExpr& d = expanded.SetDest();
    const bool paradoxical = d.op == RtlOp::kSubreg && !d.children.empty() && d.children[0] == x &&
                             ModeByteSizeForCombine(d.mode) > ModeByteSizeForCombine(x.mode);
    if (d == x || paradoxical) {
      const RtlMachineMode nz_mode =
          ModeBitSize(x.mode) < cfg.BitsPerWord() ? RtlMachineMode::kSi : x.mode;
      reg_nonzero_bits[r] |= NonzeroBits(expanded.SetSrc(), nz_mode, cfg);
      const int num = NumSignBitCopies(expanded.SetSrc(), x.mode, cfg);
      if (reg_sign_bit_copies[r] == 0 || reg_sign_bit_copies[r] > num) {
        reg_sign_bit_copies[r] = num;
      }
    } else {
      reg_nonzero_bits[r] = ModeMask32(x.mode);
      reg_sign_bit_copies[r] = 0;
    }
  });
}

std::optional<RtlExpr> CombineValueState::GetLastValue(const RtlExpr& x,
                                                       const CombineTargetConfig& cfg,
                                                       absl::Span<const CombineInsn> insns,
                                                       int subst_insn_idx,
                                                       bool subst_prev_insn_absent) const {
  if (insns.empty() && active_insns != nullptr && !active_insns->empty()) {
    insns = absl::MakeConstSpan(*active_insns);
    subst_insn_idx = active_subst_insn_idx;
    subst_prev_insn_absent = active_subst_prev_insn_off_chain;
  }
  if (x.op == RtlOp::kSubreg && !x.children.empty() && IsSubregLowpartP(x, cfg) &&
      ModeByteSizeForCombine(x.mode) <= ModeByteSizeForCombine(x.children[0].mode)) {
    if (std::optional<RtlExpr> inner =
            GetLastValue(x.children[0], cfg, insns, subst_insn_idx, subst_prev_insn_absent);
        inner.has_value()) {
      return GenLowpartForCombine(x.mode, *inner, cfg);
    }
  }
  if (x.op != RtlOp::kReg) {
    return std::nullopt;
  }
  const int r = x.RegNo();
  const auto val_it = reg_last_set_value.find(r);
  if (val_it == reg_last_set_value.end()) {
    return std::nullopt;
  }
  const auto sets_it = reg_n_sets.find(r);
  const int nsets = (sets_it != reg_n_sets.end()) ? sets_it->second : 0;
  const auto lbl_it = reg_last_set_label.find(r);
  const int last_lbl = (lbl_it != reg_last_set_label.end()) ? lbl_it->second : 0;
  if (nsets != 1 && last_lbl != label_tick) {
    return std::nullopt;
  }
  const auto cuid_it = reg_last_set_cuid.find(r);
  const int last_cuid = (cuid_it != reg_last_set_cuid.end()) ? cuid_it->second : 0;
  RtlExpr value = val_it->second;
  if (last_cuid >= subst_low_cuid) {
    // Mirrors `combine.c:10045-10087`: when `reg_last_set` is at/after
    // `subst_low_cuid`, scan backwards from `subst_insn` for a prior `single_set`.
    if (insns.empty() || subst_prev_insn_absent || subst_insn_idx < 0 ||
        subst_insn_idx >= static_cast<int>(insns.size())) {
      return std::nullopt;
    }
    int p = StepPrev(insns, subst_insn_idx);
    while (p >= 0) {
      const CombineInsn& cand = insns[p];
      if (cand.is_deleted_note || cand.is_loop_note) {
        p = StepPrev(insns, p);
        continue;
      }
      if (cand.is_label) {
        return std::nullopt;
      }
      const bool is_use_insn =
          cand.IsRealInsn() && !cand.is_jump && !cand.is_call && cand.pattern.op == RtlOp::kUse;
      if (is_use_insn || cand.is_barrier || cand.cuid >= subst_low_cuid) {
        p = StepPrev(insns, p);
        continue;
      }
      break;
    }
    if (p < 0) {
      return std::nullopt;
    }
    const RtlExpr* set = SingleSetForInsn(insns[p]);
    if (set == nullptr || !RtxEqualP(set->SetDest(), x)) {
      return std::nullopt;
    }
    value = set->SetSrc();
    if (RegMentionedP(x, value)) {
      RtlExpr clob = RtlExpr::MakeClobber(RtlExpr::MakeConstInt(0));
      clob.mode = x.mode;
      ReplaceExactExpr(&value, x, clob);
    }
    if (RegOverlapMentionedP(x, value, cfg)) {
      return std::nullopt;
    }
  }
  if (ValidateLastValueRec(&value, last_lbl, /*replace=*/false, *this, cfg)) {
    return value;
  }
  if (ValidateLastValueRec(&value, last_lbl, /*replace=*/true, *this, cfg)) {
    return value;
  }
  return std::nullopt;
}

UHostWideInt CombineValueState::NonzeroBits(const RtlExpr& x, RtlMachineMode mode,
                                            const CombineTargetConfig& cfg) const {
  if (mode == RtlMachineMode::kVoid || mode == RtlMachineMode::kNone) {
    mode = x.mode;
  }
  if (mode == RtlMachineMode::kVoid || mode == RtlMachineMode::kNone ||
      IsFloatModeForCombine(mode) || IsFloatModeForCombine(x.mode)) {
    return ~UHostWideInt{0};
  }
  int mode_width = ModeBitSize(mode);
  UHostWideInt nonzero = ModeMask32(mode);
  if (ModeBitSize(x.mode) > mode_width) {
    mode = x.mode;
    nonzero = ModeMask32(mode);
    mode_width = ModeBitSize(mode);
  }
  // Verbatim `combine.c:6825-6828`: `HOST_BITS_PER_WIDE_INT == 32` short-circuit
  // (also short-circuits zero-width modes such as `CC_FP` / `CC_REV_FP`).
  if (mode_width <= 0 || mode_width > kHostBitsPerWideInt) {
    return ~UHostWideInt{0};
  }
  switch (x.op) {
    case RtlOp::kReg: {
      const int r = x.RegNo();
      // `combine.c:6867-6879`: `STACK_BOUNDARY == 64` -> `$sp` low 3 bits zero (`~7U`).
      if (r == kStackPointerRegnum) {
        return nonzero & ~UHostWideInt{7U};
      }
      const auto val_it = reg_last_set_value.find(r);
      const auto m_it = reg_last_set_mode.find(r);
      const auto sets_it = reg_n_sets.find(r);
      const auto lbl_it = reg_last_set_label.find(r);
      const auto cuid_it = reg_last_set_cuid.find(r);
      const auto nz_it = reg_last_set_nonzero_bits.find(r);
      if (val_it != reg_last_set_value.end() && m_it != reg_last_set_mode.end() &&
          nz_it != reg_last_set_nonzero_bits.end() && m_it->second == mode &&
          ((sets_it != reg_n_sets.end() && sets_it->second == 1) ||
           (lbl_it != reg_last_set_label.end() && lbl_it->second == label_tick)) &&
          cuid_it != reg_last_set_cuid.end() && cuid_it->second < subst_low_cuid) {
        return nz_it->second;
      }
      if (std::optional<RtlExpr> tem = GetLastValue(x, cfg); tem.has_value()) {
        return NonzeroBits(*tem, mode, cfg);
      }
      const auto g_it = reg_nonzero_bits.find(r);
      if (nonzero_sign_valid && g_it != reg_nonzero_bits.end() && g_it->second != 0) {
        return g_it->second & nonzero;
      }
      return nonzero;
    }
    case RtlOp::kConstInt:
      return static_cast<UHostWideInt>(static_cast<HostWideInt>(x.int_val));
    case RtlOp::kMem:
      // `LOAD_EXTEND_OP == ZERO_EXTEND` (`config/mips/mips.h:1163`, `combine.c:6940`).
      if (x.mode == RtlMachineMode::kQi || x.mode == RtlMachineMode::kHi) {
        nonzero &= ModeMask32(x.mode);
      }
      break;
    case RtlOp::kEq:
    case RtlOp::kNe:
    case RtlOp::kGt:
    case RtlOp::kGtu:
    case RtlOp::kLt:
    case RtlOp::kLtu:
    case RtlOp::kGe:
    case RtlOp::kGeu:
    case RtlOp::kLe:
    case RtlOp::kLeu:
      if (IsIntModeForCombine(mode)) {
        nonzero = 1U;  // `STORE_FLAG_VALUE == 1` (`combine.c:6957`).
      }
      break;
    case RtlOp::kNeg:
    case RtlOp::kAbs:
      if (!x.children.empty() &&
          NumSignBitCopies(x.children[0], x.mode, cfg) == ModeBitSize(x.mode)) {
        nonzero = 1U;
      }
      // Verbatim `combine.c:6965`: intentionally compares byte size
      // (`GET_MODE_SIZE`) against bit width (`mode_width`).
      if (x.op == RtlOp::kNeg && ModeByteSizeForCombine(x.mode) < mode_width) {
        nonzero |= ModeMask32(mode) & ~ModeMask32(x.mode);
      }
      break;
    case RtlOp::kTruncate:
      if (!x.children.empty()) {
        nonzero &= NonzeroBits(x.children[0], mode, cfg) & ModeMask32(mode);
      }
      break;
    case RtlOp::kZeroExtend:
      if (!x.children.empty()) {
        nonzero &= NonzeroBits(x.children[0], mode, cfg);
        if (x.children[0].mode != RtlMachineMode::kVoid &&
            x.children[0].mode != RtlMachineMode::kNone) {
          nonzero &= ModeMask32(x.children[0].mode);
        }
      }
      break;
    case RtlOp::kSignExtend:
      if (!x.children.empty()) {
        UHostWideInt inner = NonzeroBits(x.children[0], mode, cfg);
        const int ibits = ModeBitSize(x.children[0].mode);
        if (ibits > 0 && ibits <= kHostBitsPerWideInt) {
          inner &= ModeMask32(x.children[0].mode);
          if ((inner & (UHostWideInt{1} << (ibits - 1))) != 0) {
            inner |= ModeMask32(mode) & ~ModeMask32(x.children[0].mode);
          }
        }
        nonzero &= inner;
      }
      break;
    case RtlOp::kAnd:
      if (x.children.size() == 2) {
        nonzero &= NonzeroBits(x.children[0], mode, cfg) & NonzeroBits(x.children[1], mode, cfg);
      }
      break;
    case RtlOp::kIor:
    case RtlOp::kXor:
    case RtlOp::kUmin:
    case RtlOp::kUmax:
    case RtlOp::kSmin:
    case RtlOp::kSmax:
      if (x.children.size() == 2) {
        nonzero &= NonzeroBits(x.children[0], mode, cfg) | NonzeroBits(x.children[1], mode, cfg);
      }
      break;
    case RtlOp::kPlus:
    case RtlOp::kMinus:
    case RtlOp::kMult:
    case RtlOp::kDiv:
    case RtlOp::kUdiv:
    case RtlOp::kMod:
    case RtlOp::kUmod:
      if (x.children.size() == 2) {
        const UHostWideInt nz0 = NonzeroBits(x.children[0], mode, cfg);
        const UHostWideInt nz1 = NonzeroBits(x.children[1], mode, cfg);
        const int w0 = FloorLog2U32(nz0) + 1;
        const int w1 = FloorLog2U32(nz1) + 1;
        const int l0 = FloorLog2U32(nz0 & (UHostWideInt{0} - nz0));
        const int l1 = FloorLog2U32(nz1 & (UHostWideInt{0} - nz1));
        const bool neg0 = (nz0 & (UHostWideInt{1} << (mode_width - 1))) != 0;
        const bool neg1 = (nz1 & (UHostWideInt{1} << (mode_width - 1))) != 0;
        int rw = mode_width;
        int rl = 0;
        if (x.op == RtlOp::kPlus) {
          rw = std::max(w0, w1) + 1;
          rl = std::min(l0, l1);
        } else if (x.op == RtlOp::kMinus) {
          rl = std::min(l0, l1);
        } else if (x.op == RtlOp::kMult) {
          rw = w0 + w1;
          rl = l0 + l1;
        } else if (x.op == RtlOp::kUdiv || (x.op == RtlOp::kDiv && !neg0 && !neg1)) {
          rw = w0;
        } else if (x.op == RtlOp::kUmod || (x.op == RtlOp::kMod && !neg0 && !neg1)) {
          rw = std::min(w0, w1);
          rl = std::min(l0, l1);
        }
        if (rw >= 0 && rw < mode_width) {
          nonzero &= (UHostWideInt{1} << rw) - 1U;
        }
        if (rl > 0 && rl < kHostBitsPerWideInt) {
          nonzero &= ~((UHostWideInt{1} << rl) - 1U);
        }
      }
      break;
    case RtlOp::kZeroExtract:
      if (x.children.size() == 3 && x.children[1].op == RtlOp::kConstInt &&
          x.children[1].int_val >= 0 && x.children[1].int_val < kHostBitsPerWideInt) {
        nonzero &= (UHostWideInt{1} << x.children[1].int_val) - 1U;
      }
      break;
    case RtlOp::kSubreg:
      if (!x.children.empty()) {
        if (x.flags.in_struct && x.flags.unchanging) {
          nonzero = ModeMask32(x.mode) & NonzeroBits(x.children[0], x.mode, cfg);
        }
        const int ibits = ModeBitSize(x.children[0].mode);
        if (ibits > 0 && ibits <= cfg.BitsPerWord() && ibits <= kHostBitsPerWideInt) {
          nonzero &= NonzeroBits(x.children[0], mode, cfg);
        }
      }
      break;
    case RtlOp::kAshiftrt:
    case RtlOp::kLshiftrt:
    case RtlOp::kAshift:
    case RtlOp::kRotate:
      if (x.children.size() == 2 && x.children[1].op == RtlOp::kConstInt &&
          x.children[1].int_val >= 0 && x.children[1].int_val < kHostBitsPerWideInt) {
        const int w = ModeBitSize(x.mode);
        const int c = static_cast<int>(x.children[1].int_val);
        const UHostWideInt mm = ModeMask32(x.mode);
        const UHostWideInt op_nz = NonzeroBits(x.children[0], mode, cfg);
        UHostWideInt inner = op_nz & mm;
        const UHostWideInt outer = mode_width > w ? (op_nz & nonzero & ~mm) : 0U;
        if (x.op == RtlOp::kLshiftrt) {
          inner >>= c;
        } else if (x.op == RtlOp::kAshiftrt) {
          inner >>= c;
          if (c > 0 && w > c && (inner & (UHostWideInt{1} << (w - 1 - c))) != 0) {
            inner |= ((UHostWideInt{1} << c) - 1U) << (w - c);
          }
        } else if (x.op == RtlOp::kAshift) {
          inner <<= c;
        } else if (w > 0) {
          const int rc = c % w;
          inner = ((inner << rc) | (rc == 0 ? 0U : (inner >> (w - rc)))) & mm;
        }
        nonzero &= (outer | inner);
      }
      break;
    case RtlOp::kFfs:
      nonzero = (UHostWideInt{1} << (FloorLog2U32(static_cast<UHostWideInt>(mode_width)) + 1)) - 1U;
      break;
    case RtlOp::kIfThenElse:
      if (x.children.size() == 3) {
        nonzero &= NonzeroBits(x.children[1], mode, cfg) | NonzeroBits(x.children[2], mode, cfg);
      }
      break;
    default:
      break;
  }
  return nonzero;
}

int CombineValueState::NumSignBitCopies(const RtlExpr& x, RtlMachineMode mode,
                                        const CombineTargetConfig& cfg) const {
  if (mode == RtlMachineMode::kVoid || mode == RtlMachineMode::kNone) {
    mode = x.mode;
  }
  if (mode == RtlMachineMode::kVoid || mode == RtlMachineMode::kNone ||
      IsFloatModeForCombine(mode) || IsFloatModeForCombine(x.mode)) {
    return 1;
  }
  const int bitwidth = ModeBitSize(mode);
  if (bitwidth <= 0) {
    return 1;
  }
  const int xbits = ModeBitSize(x.mode);
  if (xbits > bitwidth) {
    return std::max(1, NumSignBitCopies(x, x.mode, cfg) - (xbits - bitwidth));
  }
  switch (x.op) {
    case RtlOp::kReg: {
      const int r = x.RegNo();
      const auto val_it = reg_last_set_value.find(r);
      const auto m_it = reg_last_set_mode.find(r);
      const auto sets_it = reg_n_sets.find(r);
      const auto lbl_it = reg_last_set_label.find(r);
      const auto cuid_it = reg_last_set_cuid.find(r);
      const auto sbc_it = reg_last_set_sign_bit_copies.find(r);
      if (val_it != reg_last_set_value.end() && m_it != reg_last_set_mode.end() &&
          sbc_it != reg_last_set_sign_bit_copies.end() && m_it->second == mode &&
          ((sets_it != reg_n_sets.end() && sets_it->second == 1) ||
           (lbl_it != reg_last_set_label.end() && lbl_it->second == label_tick)) &&
          cuid_it != reg_last_set_cuid.end() && cuid_it->second < subst_low_cuid) {
        return sbc_it->second;
      }
      if (std::optional<RtlExpr> tem = GetLastValue(x, cfg); tem.has_value()) {
        return NumSignBitCopies(*tem, mode, cfg);
      }
      const auto g_it = reg_sign_bit_copies.find(r);
      if (nonzero_sign_valid && g_it != reg_sign_bit_copies.end() && g_it->second != 0) {
        return g_it->second;
      }
      break;
    }
    case RtlOp::kConstInt: {
      UHostWideInt nz =
          static_cast<UHostWideInt>(static_cast<HostWideInt>(x.int_val)) & ModeMask32(mode);
      if (bitwidth <= kHostBitsPerWideInt && (nz & (UHostWideInt{1} << (bitwidth - 1))) != 0) {
        nz = (~nz) & ModeMask32(mode);
      }
      return nz == 0 ? bitwidth : bitwidth - FloorLog2U32(nz) - 1;
    }
    case RtlOp::kSubreg:
      if (!x.children.empty()) {
        if (x.flags.in_struct && !x.flags.unchanging) {
          return std::max(bitwidth - xbits + 1, NumSignBitCopies(x.children[0], mode, cfg));
        }
        const int ibits = ModeBitSize(x.children[0].mode);
        if (bitwidth <= ibits) {
          return std::max(
              1, NumSignBitCopies(x.children[0], RtlMachineMode::kVoid, cfg) - (ibits - bitwidth));
        }
      }
      break;
    case RtlOp::kSignExtend:
      if (!x.children.empty()) {
        return bitwidth - ModeBitSize(x.children[0].mode) +
               NumSignBitCopies(x.children[0], RtlMachineMode::kVoid, cfg);
      }
      break;
    case RtlOp::kSignExtract:
      if (x.children.size() == 3 && x.children[1].op == RtlOp::kConstInt) {
        return std::max(1, bitwidth - static_cast<int>(x.children[1].int_val));
      }
      break;
    case RtlOp::kTruncate:
      if (!x.children.empty()) {
        return std::max(1, NumSignBitCopies(x.children[0], RtlMachineMode::kVoid, cfg) -
                               (ModeBitSize(x.children[0].mode) - bitwidth));
      }
      break;
    case RtlOp::kNot:
      if (!x.children.empty()) {
        return NumSignBitCopies(x.children[0], mode, cfg);
      }
      break;
    case RtlOp::kRotate:
    case RtlOp::kRotatert:
      if (x.children.size() == 2 && x.children[1].op == RtlOp::kConstInt &&
          x.children[1].int_val >= 0 && x.children[1].int_val < bitwidth) {
        const int n0 = NumSignBitCopies(x.children[0], mode, cfg);
        const int amt = static_cast<int>(x.children[1].int_val);
        return std::max(1, n0 - (x.op == RtlOp::kRotate ? amt : bitwidth - amt));
      }
      break;
    case RtlOp::kNeg:
      if (!x.children.empty()) {
        const UHostWideInt nz = NonzeroBits(x.children[0], mode, cfg);
        if (nz == 1U) {
          return bitwidth;
        }
        int n0 = NumSignBitCopies(x.children[0], mode, cfg);
        if (n0 > 1 && bitwidth <= kHostBitsPerWideInt &&
            (nz & (UHostWideInt{1} << (bitwidth - 1))) != 0) {
          --n0;
        }
        return n0;
      }
      break;
    case RtlOp::kAnd:
    case RtlOp::kIor:
    case RtlOp::kXor:
    case RtlOp::kSmin:
    case RtlOp::kSmax:
    case RtlOp::kUmin:
    case RtlOp::kUmax:
      if (x.children.size() == 2) {
        return std::min(NumSignBitCopies(x.children[0], mode, cfg),
                        NumSignBitCopies(x.children[1], mode, cfg));
      }
      break;
    case RtlOp::kPlus:
    case RtlOp::kMinus:
      if (x.children.size() == 2) {
        if (x.op == RtlOp::kPlus && x.children[1].op == RtlOp::kConstInt &&
            x.children[1].int_val == -1 && bitwidth <= kHostBitsPerWideInt) {
          const UHostWideInt nz = NonzeroBits(x.children[0], mode, cfg);
          if ((nz & (UHostWideInt{1} << (bitwidth - 1))) == 0) {
            return (nz <= 1U) ? bitwidth : bitwidth - FloorLog2U32(nz) - 1;
          }
        }
        return std::max(1, std::min(NumSignBitCopies(x.children[0], mode, cfg),
                                    NumSignBitCopies(x.children[1], mode, cfg)) -
                               1);
      }
      break;
    case RtlOp::kMult:
      if (x.children.size() == 2) {
        const int n0 = NumSignBitCopies(x.children[0], mode, cfg);
        const int n1 = NumSignBitCopies(x.children[1], mode, cfg);
        int result = bitwidth - (bitwidth - n0) - (bitwidth - n1);
        // Verbatim `combine.c:7385-7386`: `!=` binds tighter than `&`, so
        // GCC 2.7.2 tests bit 0 of `nonzero_bits(op1)` while testing the sign
        // bit of `nonzero_bits(op0)`.
        if (result > 0 && bitwidth <= kHostBitsPerWideInt &&
            (NonzeroBits(x.children[0], mode, cfg) & (UHostWideInt{1} << (bitwidth - 1))) != 0 &&
            (NonzeroBits(x.children[1], mode, cfg) & UHostWideInt{1}) != 0) {
          --result;
        }
        return std::max(1, result);
      }
      break;
    case RtlOp::kUdiv:
      if (x.children.size() == 2) {
        return NumSignBitCopies(x.children[0], mode, cfg);
      }
      break;
    case RtlOp::kUmod:
      if (x.children.size() == 2) {
        return NumSignBitCopies(x.children[1], mode, cfg);
      }
      break;
    case RtlOp::kDiv:
      if (x.children.size() == 2) {
        int result = NumSignBitCopies(x.children[0], mode, cfg);
        if (result > 1 && bitwidth <= kHostBitsPerWideInt &&
            (NonzeroBits(x.children[1], mode, cfg) & (UHostWideInt{1} << (bitwidth - 1))) != 0) {
          --result;
        }
        return result;
      }
      break;
    case RtlOp::kMod:
      if (x.children.size() == 2) {
        int result = NumSignBitCopies(x.children[1], mode, cfg);
        if (result > 1 && bitwidth <= kHostBitsPerWideInt &&
            (NonzeroBits(x.children[1], mode, cfg) & (UHostWideInt{1} << (bitwidth - 1))) != 0) {
          --result;
        }
        return result;
      }
      break;
    case RtlOp::kAshiftrt:
      if (x.children.size() == 2) {
        int n0 = NumSignBitCopies(x.children[0], mode, cfg);
        if (x.children[1].op == RtlOp::kConstInt && x.children[1].int_val > 0) {
          if (x.children[1].int_val >= bitwidth) {
            return bitwidth;
          }
          n0 = std::min(bitwidth, n0 + static_cast<int>(x.children[1].int_val));
        }
        return n0;
      }
      break;
    case RtlOp::kAshift:
      if (x.children.size() == 2 && x.children[1].op == RtlOp::kConstInt &&
          x.children[1].int_val >= 0 && x.children[1].int_val < bitwidth) {
        return std::max(1, NumSignBitCopies(x.children[0], mode, cfg) -
                               static_cast<int>(x.children[1].int_val));
      }
      return 1;
    case RtlOp::kIfThenElse:
      if (x.children.size() == 3) {
        return std::min(NumSignBitCopies(x.children[1], mode, cfg),
                        NumSignBitCopies(x.children[2], mode, cfg));
      }
      break;
    default:
      break;
  }
  if (bitwidth > kHostBitsPerWideInt) {
    return 1;
  }
  const UHostWideInt nz = NonzeroBits(x, mode, cfg);
  return (nz & (UHostWideInt{1} << (bitwidth - 1))) != 0 ? 1 : bitwidth - FloorLog2U32(nz) - 1;
}

bool CombineValueState::UseCrossesSetP(const RtlExpr& x, int from_cuid,
                                       const CombineTargetConfig& cfg) const {
  if (x.op == RtlOp::kReg) {
    const int r = x.RegNo();
    const int end = RegEndNo(x, cfg);
    for (int j = r; j < end; ++j) {
      const auto it = reg_last_set_cuid.find(j);
      if (it != reg_last_set_cuid.end() && it->second > from_cuid) {
        return true;
      }
    }
    return false;
  }
  if (x.op == RtlOp::kMem && mem_last_set > from_cuid) {
    return true;
  }
  for (const RtlExpr& ch : x.children) {
    if (UseCrossesSetP(ch, from_cuid, cfg)) {
      return true;
    }
  }
  return false;
}

bool CombineValueState::RegDeadAtP(const RtlExpr& reg, absl::Span<const CombineInsn> insns,
                                   int insn_idx, const HardRegSet& newpat_used_regs,
                                   const CombineTargetConfig& cfg) const {
  if (reg.op != RtlOp::kReg) {
    return false;
  }
  const int r = reg.RegNo();
  const int end = RegEndNo(reg, cfg);
  if (r < kFirstPseudoRegister) {
    for (int j = r; j < end; ++j) {
      if (newpat_used_regs.TestBit(j)) {
        return false;
      }
    }
  }
  size_t blk_idx =
      insn_idx >= 0 && insn_idx < static_cast<int>(insns.size()) ? insns[insn_idx].block_idx : 0;
  bool hit_barrier = false;
  for (int i = insn_idx; i >= 0; i = StepPrev(insns, i)) {
    if (insns[i].is_label) {
      blk_idx = insns[i].block_idx;
      break;
    }
    if (insns[i].is_barrier) {
      hit_barrier = true;
      break;
    }
    if (!insns[i].IsRealInsn()) {
      continue;
    }
    blk_idx = insns[i].block_idx;
    int flag = 0;
    NoteStores(insns[i].pattern, [&](const RtlExpr& dest, const RtlExpr& setter) {
      if (dest.op == RtlOp::kReg && RegRangesOverlap(r, end, dest.RegNo(), RegEndNo(dest, cfg))) {
        flag = (setter.op == RtlOp::kClobber) ? 1 : -1;
      }
    });
    if (flag != 0) {
      return flag == 1;
    }
    for (const RtlRegNote& n : insns[i].reg_notes) {
      if (n.kind == RtlMachineMode::kRegDead && n.datum.op == RtlOp::kReg) {
        const int nr = n.datum.RegNo();
        const int nend = RegEndNo(n.datum, cfg);
        if (r >= nr && r < nend) {
          return true;
        }
      }
    }
  }
  // Mirrors `combine.c:10234-10239`: stopping at a `BARRIER` never matches
  // `basic_block_head[block]`, so `reg_dead_at_p` conservatively returns 0.
  if (hit_barrier) {
    return false;
  }
  const auto live_it = basic_block_live_at_start.find(blk_idx);
  if (live_it != basic_block_live_at_start.end()) {
    for (int j = r; j < end; ++j) {
      if (live_it->second.contains(j)) {
        return false;
      }
    }
  }
  return true;
}

CanCombineResult CanCombineP(absl::Span<const CombineInsn> insns, int insn_idx, int i3_idx,
                             int pred_idx, int succ_idx, const CombineValueState& value_state,
                             const CombineTargetConfig& cfg) {
  CanCombineResult res;
  if (insn_idx < 0 || i3_idx < 0 || insn_idx >= static_cast<int>(insns.size()) ||
      i3_idx >= static_cast<int>(insns.size())) {
    return res;
  }
  (void)pred_idx;
  const CombineInsn& insn = insns[insn_idx];
  const CombineInsn& i3 = insns[i3_idx];
  const bool all_adjacent = (succ_idx >= 0) ? (NextActiveInsnIdx(insns, insn_idx) == succ_idx &&
                                               NextActiveInsnIdx(insns, succ_idx) == i3_idx)
                                            : (NextActiveInsnIdx(insns, insn_idx) == i3_idx);

  // `combine.c:831-877`: extract single live `SET` (ignoring `CLOBBER`s and
  // side-effect-free `REG_UNUSED` `SET`s).
  const RtlExpr* set_ptr = nullptr;
  if (insn.pattern.IsSet()) {
    set_ptr = &insn.pattern;
  } else if (insn.pattern.op == RtlOp::kParallel && !insn.pattern.children.empty() &&
             insn.pattern.children[0].IsSet()) {
    for (const RtlExpr& elt : insn.pattern.children) {
      if (elt.op == RtlOp::kClobber) {
        continue;
      }
      if (elt.IsSet()) {
        if (FindRegNote(insn.reg_notes, RtlMachineMode::kRegUnused, &elt.SetDest()) &&
            !IsSideEffectsP(elt)) {
          continue;
        }
        if (set_ptr != nullptr) {
          return res;
        }
        set_ptr = &elt;
      } else {
        return res;
      }
    }
    if (set_ptr == nullptr || set_ptr->SetSrc().op == RtlOp::kAsmOperands) {
      return res;
    }
  } else {
    return res;
  }

  const RtlExpr expanded = ExpandFieldAssignment(*set_ptr, cfg);
  const RtlExpr& dest = expanded.SetDest();
  const RtlExpr& src = expanded.SetSrc();

  // `combine.c:883-930`: legality barriers.
  const bool succ_ok = succ_idx >= 0 && succ_idx < static_cast<int>(insns.size());
  if ((dest.op == RtlOp::kReg && dest.RegNo() == kStackPointerRegnum) ||
      dest.op == RtlOp::kZeroExtract || dest.op == RtlOp::kStrictLowPart ||
      (RtxEqualP(src, dest) && FindRegNote(insn.reg_notes, RtlMachineMode::kRegEqual)) ||
      src.op == RtlOp::kCall || (i3.is_call && FindRegFusage(i3, RtlOp::kUse, dest, cfg)) ||
      FindRegNote(i3.reg_notes, RtlMachineMode::kRegInc, &dest) ||
      (succ_ok && FindRegNote(insns[succ_idx].reg_notes, RtlMachineMode::kRegInc, &dest)) ||
      FindRegNote(insn.reg_notes, RtlMachineMode::kRegRetval) ||
      (succ_ok && !all_adjacent && RegUsedBetweenP(dest, insns, succ_idx, i3_idx, cfg)) ||
      (!all_adjacent &&
       (((src.op != RtlOp::kMem || !FindRegNote(insn.reg_notes, RtlMachineMode::kRegEquiv, &src)) &&
         value_state.UseCrossesSetP(src, insn.cuid, cfg)) ||
        (src.op == RtlOp::kAsmOperands && src.flags.volatil) ||
        src.op == RtlOp::kUnspecVolatile)) ||
      FindRegNote(i3.reg_notes, RtlMachineMode::kRegNoConflict, &dest) ||
      (succ_ok && FindRegNote(insns[succ_idx].reg_notes, RtlMachineMode::kRegNoConflict, &dest)) ||
      (insn.cuid < value_state.last_call_cuid && !IsConstantPVal(src))) {
    return res;
  }
  // `combine.c:933-960`: `dest` must be `REG`, and hard-reg copies must obey `HARD_REGNO_MODE_OK`.
  if (dest.op != RtlOp::kReg) {
    return res;
  }
  if (src.op == RtlOp::kReg) {
    if ((dest.RegNo() < kFirstPseudoRegister &&
         !HardRegnoModeOk(dest.RegNo(), {dest.mode, dest.raw_mode}, cfg.mips_cfg)) ||
        (src.RegNo() < kFirstPseudoRegister &&
         !HardRegnoModeOk(src.RegNo(), {src.mode, src.raw_mode}, cfg.mips_cfg))) {
      return res;
    }
  }
  // `combine.c:965-971`: `i3` `PARALLEL` `CLOBBER` overlap with `src` or equal to `dest`.
  if (i3.pattern.op == RtlOp::kParallel) {
    for (const RtlExpr& elt : i3.pattern.children) {
      const RtlExpr* clob = nullptr;
      if (MatchClobber(elt, &clob) &&
          (RegOverlapMentionedP(*clob, src, cfg) || RtxEqualP(*clob, dest))) {
        return res;
      }
    }
  }
  // `combine.c:977-989`: volatile ordering barriers between `insn` and `i3`.
  const bool src_vol = src.op == RtlOp::kAsmOperands || IsVolatileRefsP(src);
  for (int p = StepNext(insns, insn_idx); p >= 0 && p != i3_idx; p = StepNext(insns, p)) {
    if (!insns[p].IsRealInsn() || p == succ_idx) {
      continue;
    }
    if ((src_vol && IsVolatileRefsP(insns[p].pattern)) || IsVolatileInsnP(insns[p].pattern)) {
      return res;
    }
  }
  res.ok = true;
  res.dest = dest;
  res.src = src;
  return res;
}

bool CombinableI3Pat(const CombineInsn& i3, RtlExpr* loc, const RtlExpr& i2dest,
                     const RtlExpr* i1dest, bool i1_not_in_src,
                     std::optional<RtlExpr>* pi3dest_killed, const CombineTargetConfig& cfg) {
  if (loc == nullptr) {
    return true;
  }
  if (loc->IsSet()) {
    // Mirrors `combine.c:1090`: write back `expand_field_assignment` result
    // via `SUBST(*loc, set)` before subsequent checks.
    RtlExpr set = ExpandFieldAssignment(*loc, cfg);
    const RtlExpr& dest = set.SetDest();
    const RtlExpr& src = set.SetSrc();
    const RtlExpr& inner_dest = UnwrapSubregOrExtract(dest);
    if ((&inner_dest != &dest &&
         (RegOverlapMentionedP(i2dest, inner_dest, cfg) ||
          (i1dest != nullptr && RegOverlapMentionedP(*i1dest, inner_dest, cfg)))) ||
        (inner_dest.op == RtlOp::kReg && inner_dest.RegNo() < kFirstPseudoRegister &&
         !HardRegnoModeOk(inner_dest.RegNo(), {inner_dest.mode, inner_dest.raw_mode},
                          cfg.mips_cfg)) ||
        (i1_not_in_src && i1dest != nullptr && RegOverlapMentionedP(*i1dest, src, cfg))) {
      return false;
    }
    *loc = std::move(set);
    const RtlExpr& written_dest = loc->SetDest();
    // `combine.c:1145-1161`: track at most one killed non-fixed destination reg.
    if (pi3dest_killed != nullptr && written_dest.op == RtlOp::kReg &&
        RegReferencedP(written_dest, i3.pattern, cfg) &&
        written_dest.RegNo() != kFramePointerRegnum &&
        written_dest.RegNo() != kStackPointerRegnum && written_dest.RegNo() != kArgPointerRegnum) {
      if (pi3dest_killed->has_value()) {
        return false;
      }
      *pi3dest_killed = written_dest;
    }
    return true;
  }
  if (loc->op == RtlOp::kParallel) {
    for (RtlExpr& elt : loc->children) {
      if (!CombinableI3Pat(i3, &elt, i2dest, i1dest, i1_not_in_src, pi3dest_killed, cfg)) {
        return false;
      }
    }
  }
  return true;
}

bool CanCombinePairInBlock(const RtlBasicBlock& blk, size_t i2_idx, size_t i3_idx,
                           const CombineTargetConfig& cfg) {
  if (i2_idx >= i3_idx || i3_idx >= blk.rtl_insns.size()) {
    return false;
  }
  std::vector<CombineInsn> insns;
  insns.reserve(blk.rtl_insns.size());
  for (size_t i = 0; i < blk.rtl_insns.size(); ++i) {
    CombineInsn ci;
    ci.cuid = static_cast<int>(i + 1);
    ci.block_idx = 0;
    if (blk.rtl_insns[i].loop_note_kind.has_value()) {
      ci.is_loop_note = true;
    } else if (absl::StatusOr<RtlPatternAndNotes> pn = blk.rtl_insns[i].ParseExprAndNotes();
               pn.ok()) {
      ci.pattern = std::move(pn->pattern);
      ci.reg_notes = std::move(pn->reg_notes);
      ci.call_fusage = std::move(pn->call_fusage);
      ci.is_call = ci.pattern.IsCallPattern();
    } else {
      return false;
    }
    insns.push_back(std::move(ci));
  }
  CombineValueState state;
  for (size_t i = 0; i < i3_idx; ++i) {
    if (insns[i].IsRealInsn()) {
      state.RecordDeadAndSetRegs(insns[i], cfg);
    }
  }
  const CanCombineResult can =
      CanCombineP(insns, static_cast<int>(i2_idx), static_cast<int>(i3_idx), -1, -1, state, cfg);
  if (!can.ok) {
    return false;
  }
  std::optional<RtlExpr> killed;
  return CombinableI3Pat(insns[i3_idx], &insns[i3_idx].pattern, can.dest, nullptr, false, &killed,
                         cfg);
}

}  // namespace rom_nom_nom::lifter::combine_model
