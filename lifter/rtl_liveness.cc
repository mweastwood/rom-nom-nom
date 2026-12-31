#include "lifter/rtl_liveness.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/statusor.h"
#include "core/compiler_flags.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "lifter/hard_reg_dataflow.h"

namespace rom_nom_nom::lifter {
namespace {

constexpr int kMipsStackPointerRegno = 29;
constexpr int kMipsFramePointerRegno = 30;
constexpr int kMipsReturnAddressRegno = 31;
constexpr int kMipsArgPointerRegno = 0;

bool IsCallUsedMipsHardReg(int regno) {
  // Mirrors `CALL_USED_REGISTERS` in `config/mips/mips.h:1203-1210`.
  if (regno < 0 || regno >= kMipsFirstPseudoRegister) {
    return false;
  }
  if (regno <= 15) return true;
  if (regno >= 24 && regno <= 29) return true;
  if (regno == 31) return true;
  if (regno >= 32 && regno <= 51) return true;
  if (regno >= 64 && regno <= 67) return true;
  return false;
}

RtlMachineMode RawModeForMipsHardReg(int regno, bool gp64, bool fp64) {
  if (regno >= 32 && regno < 64) {
    return fp64 ? RtlMachineMode::kDf : RtlMachineMode::kSf;
  }
  if (regno == 67) {
    return RtlMachineMode::kCc;
  }
  return gp64 ? RtlMachineMode::kDi : RtlMachineMode::kSi;
}

int RegWordsSize(RtlMachineMode mode, bool gp64) {
  const int unit_bytes = gp64 ? 8 : 4;
  return std::max(1, (MipsModeByteSize(mode) + unit_bytes - 1) / unit_bytes);
}

bool IsStackPopConstPattern(const RtlExpr& pat) {
  // Mirrors `flow.c:1559-1568`:
  // `(set (reg sp) (plus (reg sp) (const_int C)))` has no effect on life.
  if (!pat.IsSet()) {
    return false;
  }
  const RtlExpr& dst = pat.SetDest();
  const RtlExpr& src = pat.SetSrc();
  return dst.IsReg() && dst.RegNo() == kMipsStackPointerRegno && src.op == RtlOp::kPlus &&
         src.children.size() == 2 && src.children[0].IsReg() &&
         src.children[0].RegNo() == kMipsStackPointerRegno && src.children[1].IsConstInt();
}

bool PatternHasDynamicStackAllocation(const RtlExpr& pat) {
  // Mirrors MIPS `FRAME_POINTER_REQUIRED (current_function_calls_alloca)`
  // (`config/mips/mips.h:1302`) under `ACCUMULATE_OUTGOING_ARGS`
  // (`config/mips/mips.h:1785`): pre-reload stack-pointer decrements come only
  // from dynamic stack allocations (`explow.c:allocate_dynamic_stack_space`).
  bool found = false;
  pat.Visit([&](const RtlExpr& node) {
    if (found || !node.IsSet()) {
      return;
    }
    const RtlExpr& dst = node.SetDest();
    const RtlExpr& src = node.SetSrc();
    if (!dst.IsReg() || dst.RegNo() != kMipsStackPointerRegno) {
      return;
    }
    if ((src.op != RtlOp::kPlus && src.op != RtlOp::kMinus) || src.children.size() != 2 ||
        !src.children[0].IsReg() || src.children[0].RegNo() != kMipsStackPointerRegno) {
      return;
    }
    const RtlExpr& rhs = src.children[1];
    if (!rhs.IsConstInt()) {
      found = true;
      return;
    }
    if ((src.op == RtlOp::kPlus && rhs.int_val < 0) ||
        (src.op == RtlOp::kMinus && rhs.int_val > 0)) {
      found = true;
    }
  });
  return found;
}

bool IsVectorFormattedOp(RtlOp op) {
  return op == RtlOp::kParallel || op == RtlOp::kSequence || op == RtlOp::kUnspec ||
         op == RtlOp::kUnspecVolatile || op == RtlOp::kAddrVec || op == RtlOp::kAddrDiffVec ||
         op == RtlOp::kAsmOperands;
}

void ScanMaxRegnoInExpr(const RtlExpr& expr, bool gp64, bool fp64, int* max_seen) {
  expr.Visit([&](const RtlExpr& node) {
    if (node.IsReg()) {
      const int r = node.RegNo();
      if (r >= 0) {
        const int span =
            (r < kMipsFirstPseudoRegister) ? MipsHardRegNregs(r, node.mode, gp64, fp64) : 1;
        *max_seen = std::max(*max_seen, r + span - 1);
      }
    }
  });
}

void ScanMaxRegnoInPn(const RtlPatternAndNotes& pn, bool gp64, bool fp64, int* max_seen) {
  ScanMaxRegnoInExpr(pn.pattern, gp64, fp64, max_seen);
  for (const RtlRegNote& note : pn.reg_notes) {
    ScanMaxRegnoInExpr(note.datum, gp64, fp64, max_seen);
  }
  for (const RtlExpr& fu : pn.call_fusage) {
    ScanMaxRegnoInExpr(fu, gp64, fp64, max_seen);
  }
}

struct ParsedInsnSlot {
  bool valid = false;
  bool is_note = false;
  std::optional<RtlLoopNoteKind> loop_note;
  int forward_loop_depth = 1;
  bool is_sequence = false;
  bool is_call_seq = false;
  bool is_annulled_target_seq = false;
  RtlPatternAndNotes top_pn;
  RtlExpr seq_head_wrap;
  RtlExpr seq_slot_wrap;
  RtlPatternAndNotes head_pn;
  RtlPatternAndNotes slot_pn;
  bool is_call = false;
};

struct RegBitSet {
  std::vector<uint64_t> words;

  explicit RegBitSet(int nregs = 0) : words(static_cast<size_t>((nregs + 63) / 64), 0) {}

  void Clear() { std::fill(words.begin(), words.end(), 0); }

  bool Test(int r) const {
    if (r < 0) return false;
    const size_t w = static_cast<size_t>(r) / 64;
    if (w >= words.size()) return false;
    return ((words[w] >> (r % 64)) & uint64_t{1}) != 0;
  }

  void Set(int r) {
    if (r < 0) return;
    const size_t w = static_cast<size_t>(r) / 64;
    if (w < words.size()) {
      words[w] |= (uint64_t{1} << (r % 64));
    }
  }

  void Reset(int r) {
    if (r < 0) return;
    const size_t w = static_cast<size_t>(r) / 64;
    if (w < words.size()) {
      words[w] &= ~(uint64_t{1} << (r % 64));
    }
  }

  bool OrWith(const RegBitSet& other) {
    bool changed = false;
    const size_t n = std::min(words.size(), other.words.size());
    for (size_t i = 0; i < n; ++i) {
      const uint64_t merged = words[i] | other.words[i];
      if (merged != words[i]) {
        words[i] = merged;
        changed = true;
      }
    }
    return changed;
  }

  void ApplyDeadAndLive(const RegBitSet& dead, const RegBitSet& live) {
    const size_t n = words.size();
    for (size_t i = 0; i < n; ++i) {
      words[i] = (words[i] & ~dead.words[i]) | live.words[i];
    }
  }

  bool operator==(const RegBitSet& other) const { return words == other.words; }
  bool operator!=(const RegBitSet& other) const { return words != other.words; }
};

void StripLivenessNotes(std::vector<RtlRegNote>* notes) {
  notes->erase(std::remove_if(notes->begin(), notes->end(),
                              [](const RtlRegNote& n) {
                                return n.kind == RtlMachineMode::kRegDead ||
                                       n.kind == RtlMachineMode::kRegUnused;
                              }),
               notes->end());
}

void PrependRegNote(std::vector<RtlRegNote>* notes, RtlMachineMode kind, RtlExpr datum) {
  notes->insert(notes->begin(), RtlRegNote{
                                    .kind = kind,
                                    .list_op = RtlOp::kExprList,
                                    .datum = std::move(datum),
                                });
}

bool DeadOrSetRegnoP(const RtlPatternAndNotes& pn, bool is_call, int test_regno, bool gp64,
                     bool fp64, bool reload_completed) {
  // Mirrors `rtlanal.c:1121-1203` (`dead_or_set_regno_p`).
  for (const RtlRegNote& note : pn.reg_notes) {
    if (note.kind != RtlMachineMode::kRegDead || !note.datum.IsReg()) {
      continue;
    }
    const int regno = note.datum.RegNo();
    const int endregno = (regno >= kMipsFirstPseudoRegister)
                             ? (regno + 1)
                             : (regno + MipsHardRegNregs(regno, note.datum.mode, gp64, fp64));
    if (test_regno >= regno && test_regno < endregno) {
      return true;
    }
  }

  if (is_call) {
    for (const RtlExpr& fu : pn.call_fusage) {
      if (fu.op == RtlOp::kClobber && !fu.children.empty() && fu.children[0].IsReg()) {
        const RtlExpr& r = fu.children[0];
        const int regno = r.RegNo();
        const int endregno = (regno >= kMipsFirstPseudoRegister)
                                 ? (regno + 1)
                                 : (regno + MipsHardRegNregs(regno, r.mode, gp64, fp64));
        if (test_regno >= regno && test_regno < endregno) {
          return true;
        }
      }
    }
  }

  auto matches_set_or_clobber = [&](const RtlExpr& body) -> bool {
    if (body.op != RtlOp::kSet && body.op != RtlOp::kClobber) {
      return false;
    }
    if (body.children.empty()) {
      return false;
    }
    const RtlExpr* dest = &body.children[0];
    int word_off = 0;
    RtlMachineMode eff_mode = dest->mode;
    if (dest->IsSubreg() && !dest->children.empty() && dest->children[0].IsReg() &&
        RegWordsSize(dest->mode, gp64) == RegWordsSize(dest->children[0].mode, gp64)) {
      const RtlMachineMode subreg_mode = dest->mode;
      if (reload_completed && dest->children[0].RegNo() < kMipsFirstPseudoRegister) {
        word_off = static_cast<int>(dest->int_val);
        eff_mode = subreg_mode;
      } else {
        eff_mode = dest->children[0].mode;
      }
      dest = &dest->children[0];
    }
    if (!dest->IsReg()) {
      return false;
    }
    const int regno = dest->RegNo() + word_off;
    const int endregno = (regno >= kMipsFirstPseudoRegister)
                             ? (regno + 1)
                             : (regno + MipsHardRegNregs(regno, eff_mode, gp64, fp64));
    return test_regno >= regno && test_regno < endregno;
  };

  if (pn.pattern.op == RtlOp::kSet || pn.pattern.op == RtlOp::kClobber) {
    return matches_set_or_clobber(pn.pattern);
  }
  if (pn.pattern.IsParallel()) {
    for (size_t i = pn.pattern.children.size(); i > 0; --i) {
      if (matches_set_or_clobber(pn.pattern.children[i - 1])) {
        return true;
      }
    }
  }
  return false;
}

bool DeadOrSetP(const RtlPatternAndNotes& pn, bool is_call, const RtlExpr& reg_expr, bool gp64,
                bool fp64, bool reload_completed) {
  // Mirrors `rtlanal.c:1093-1115` (`dead_or_set_p`).
  if (!reg_expr.IsReg()) {
    return false;
  }
  const int regno = reg_expr.RegNo();
  const int last_regno = (regno >= kMipsFirstPseudoRegister)
                             ? regno
                             : (regno + MipsHardRegNregs(regno, reg_expr.mode, gp64, fp64) - 1);
  for (int r = regno; r <= last_regno; ++r) {
    if (!DeadOrSetRegnoP(pn, is_call, r, gp64, fp64, reload_completed)) {
      return false;
    }
  }
  return true;
}

struct FlowEnv {
  int nregs = kMipsFirstPseudoRegister;
  bool gp64 = false;
  bool fp64 = false;
  bool reload_completed = false;
  bool runs_sched2 = false;
  bool fp_is_fixed = true;
  bool sp_live_at_exit = true;
  bool emit_notes_to_pn = true;
  bool include_call_reg_notes = false;
  bool model_dead_insn_elimination = false;
  std::vector<int> reg_n_refs;
  std::vector<int> reg_n_sets;
  std::vector<int> reg_n_deaths;
  std::vector<int> reg_live_length;
  std::vector<int> reg_n_calls_crossed;
};

// Mirrors `rtlanal.c:1429-1486` (`volatile_refs_p`).
bool VolatileRefsP(const RtlExpr& expr) {
  switch (expr.op) {
    case RtlOp::kLabelRef:
    case RtlOp::kSymbolRef:
    case RtlOp::kConstInt:
    case RtlOp::kConst:
    case RtlOp::kConstDouble:
    case RtlOp::kPc:
    case RtlOp::kReg:
    case RtlOp::kScratch:
    case RtlOp::kClobber:
    case RtlOp::kAsmInput:
    case RtlOp::kAddrVec:
    case RtlOp::kAddrDiffVec:
      return false;
    case RtlOp::kCall:
    case RtlOp::kUnspecVolatile:
      return true;
    case RtlOp::kMem:
    case RtlOp::kAsmOperands:
      if (expr.flags.volatil) {
        return true;
      }
      break;
    default:
      break;
  }
  for (const RtlExpr& ch : expr.children) {
    if (VolatileRefsP(ch)) {
      return true;
    }
  }
  return false;
}

// Mirrors `flow.c:957-996`: pre-pass deletion of no-op register self-moves
// without `REG_EQUAL`.
bool IsNoopSelfMoveWithoutRegEqual(const RtlPatternAndNotes& pn) {
  for (const RtlRegNote& note : pn.reg_notes) {
    if (note.kind == RtlMachineMode::kRegEqual) {
      return false;
    }
  }
  auto is_self_reg_set = [](const RtlExpr& e) -> bool {
    return e.IsSet() && e.SetDest().IsReg() && e.SetSrc().IsReg() &&
           e.SetDest().RegNo() == e.SetSrc().RegNo();
  };
  if (is_self_reg_set(pn.pattern)) {
    return true;
  }
  if (pn.pattern.IsParallel() && !pn.pattern.children.empty()) {
    for (const RtlExpr& elt : pn.pattern.children) {
      if (elt.op == RtlOp::kUse || elt.op == RtlOp::kClobber) {
        continue;
      }
      if (!is_self_reg_set(elt)) {
        return false;
      }
    }
    return true;
  }
  return false;
}

// Mirrors `flow.c:1705-1796` (`insn_dead_p`).
bool InsnDeadP(const RtlExpr& pat, const RegBitSet& needed, bool gp64, bool fp64, bool call_ok) {
  if (pat.IsSet()) {
    if (!call_ok && pat.SetSrc().op == RtlOp::kCall) {
      return false;
    }
    const RtlExpr* r = &pat.SetDest();
    while (r->IsSubreg() || r->op == RtlOp::kStrictLowPart || r->op == RtlOp::kZeroExtract ||
           r->op == RtlOp::kSignExtract) {
      if (r->children.empty()) {
        return false;
      }
      r = &r->children[0];
    }
    if (r->IsReg()) {
      const int regno = r->RegNo();
      if (regno < 0 || regno == kMipsFramePointerRegno || regno == kMipsArgPointerRegno ||
          needed.Test(regno)) {
        return false;
      }
      if (regno < kMipsFirstPseudoRegister) {
        const int n = MipsHardRegNregs(regno, r->mode, gp64, fp64);
        for (int k = 1; k < n; ++k) {
          if (needed.Test(regno + k)) {
            return false;
          }
        }
      }
      return true;
    }
    return false;
  }
  if (pat.IsParallel()) {
    for (const RtlExpr& elt : pat.children) {
      if (elt.op == RtlOp::kClobber || elt.op == RtlOp::kUse) {
        continue;
      }
      if (!InsnDeadP(elt, needed, gp64, fp64, call_ok)) {
        return false;
      }
    }
    return true;
  }
  return false;
}

void MarkSet1(const FlowEnv& env, const RtlExpr& x, const RegBitSet& needed, RegBitSet* dead,
              bool final_pass, int loop_depth, RtlPatternAndNotes* working_pn,
              FlowEnv* mutable_stats) {
  // Mirrors `flow.c:1933-2137` (`mark_set_1`).
  if (x.children.empty()) {
    return;
  }
  const RtlExpr* reg = &x.children[0];
  int subreg_word_off = 0;
  RtlMachineMode effective_mode = RtlMachineMode::kVoid;
  bool had_outer_subreg = false;
  while (reg->IsSubreg() || reg->op == RtlOp::kZeroExtract || reg->op == RtlOp::kSignExtract ||
         reg->op == RtlOp::kStrictLowPart) {
    if (env.reload_completed && reg->IsSubreg() && !reg->children.empty() &&
        reg->children[0].IsReg() && reg->children[0].RegNo() < kMipsFirstPseudoRegister) {
      subreg_word_off += static_cast<int>(reg->int_val);
      if (!had_outer_subreg) {
        effective_mode = reg->mode;
        had_outer_subreg = true;
      }
    }
    if (reg->children.empty()) {
      return;
    }
    reg = &reg->children[0];
  }

  if (reg->IsReg()) {
    const int regno = reg->RegNo() + (had_outer_subreg ? subreg_word_off : 0);
    const RtlMachineMode reg_mode = had_outer_subreg ? effective_mode : reg->mode;
    const bool ignored_fp = (regno == kMipsFramePointerRegno && env.fp_is_fixed);
    const bool ignored_argp = (regno == kMipsArgPointerRegno);
    if (regno >= 0 && regno < env.nregs && !ignored_fp && !ignored_argp) {
      dead->Set(regno);
      if (regno < kMipsFirstPseudoRegister && regno == kMipsStackPointerRegno) {
        return;
      }

      const int span = (regno < kMipsFirstPseudoRegister)
                           ? MipsHardRegNregs(regno, reg_mode, env.gp64, env.fp64)
                           : 1;
      bool some_needed = needed.Test(regno);
      bool all_needed = needed.Test(regno);
      for (int k = 1; k < span && regno + k < kMipsFirstPseudoRegister; ++k) {
        dead->Set(regno + k);
        const bool bit_needed = needed.Test(regno + k);
        some_needed = some_needed || bit_needed;
        all_needed = all_needed && bit_needed;
      }

      if (final_pass && mutable_stats != nullptr) {
        if (regno < kMipsFirstPseudoRegister) {
          for (int k = 0; k < span && regno + k < kMipsFirstPseudoRegister; ++k) {
            mutable_stats->reg_n_sets[regno + k] += 1;
          }
        } else {
          mutable_stats->reg_n_sets[regno] += 1;
          mutable_stats->reg_n_refs[regno] += loop_depth;
          mutable_stats->reg_live_length[regno] += 1;
        }

        if (!all_needed) {
          if (!some_needed) {
            RtlExpr note_reg = *reg;
            if (had_outer_subreg) {
              note_reg = RtlExpr::MakeReg(reg_mode, regno, reg->flags);
            }
            if (working_pn != nullptr) {
              PrependRegNote(&working_pn->reg_notes, RtlMachineMode::kRegUnused,
                             std::move(note_reg));
            }
            mutable_stats->reg_n_deaths[regno] += 1;
          } else if (working_pn != nullptr) {
            for (int k = span - 1; k >= 0; --k) {
              if (!needed.Test(regno + k)) {
                PrependRegNote(
                    &working_pn->reg_notes, RtlMachineMode::kRegUnused,
                    RtlExpr::MakeReg(RawModeForMipsHardReg(regno + k, env.gp64, env.fp64),
                                     regno + k));
              }
            }
          }
        }
      }
    }
    return;
  }

  if (reg->op == RtlOp::kScratch && final_pass && working_pn != nullptr) {
    PrependRegNote(&working_pn->reg_notes, RtlMachineMode::kRegUnused, *reg);
  }
}

void MarkSetRegs(const FlowEnv& env, const RtlExpr& pat, const RegBitSet& needed, RegBitSet* dead,
                 bool final_pass, int loop_depth, RtlPatternAndNotes* working_pn,
                 FlowEnv* mutable_stats) {
  // Mirrors `flow.c:1907-1928` (`mark_set_regs`).
  if (pat.op == RtlOp::kSet || pat.op == RtlOp::kClobber) {
    MarkSet1(env, pat, needed, dead, final_pass, loop_depth, working_pn, mutable_stats);
  } else if (pat.IsParallel()) {
    for (size_t i = pat.children.size(); i > 0; --i) {
      const RtlExpr& elem = pat.children[i - 1];
      if (elem.op == RtlOp::kSet || elem.op == RtlOp::kClobber) {
        MarkSet1(env, elem, needed, dead, final_pass, loop_depth, working_pn, mutable_stats);
      }
    }
  }
}

void MarkUsedRegs(const FlowEnv& env, const RtlExpr& expr, const RegBitSet& needed, RegBitSet* live,
                  bool final_pass, int loop_depth, bool is_call, RtlPatternAndNotes* working_pn,
                  FlowEnv* mutable_stats, HardRegMask suppressed_uses = 0) {
  // Mirrors `flow.c:2338-2676` (`mark_used_regs`).
  const RtlExpr* x = &expr;
  while (true) {
    int narrowed_subreg_lo = -1;
    int narrowed_subreg_hi = -1;
    switch (x->op) {
      case RtlOp::kLabelRef:
      case RtlOp::kSymbolRef:
      case RtlOp::kConstInt:
      case RtlOp::kConst:
      case RtlOp::kConstDouble:
      case RtlOp::kPc:
      case RtlOp::kAddrVec:
      case RtlOp::kAddrDiffVec:
      case RtlOp::kAsmInput:
      case RtlOp::kCc0:
      case RtlOp::kNote:
      case RtlOp::kScratch:
        return;

      case RtlOp::kClobber:
        if (!x->children.empty() && x->children[0].IsMem() && !x->children[0].children.empty()) {
          MarkUsedRegs(env, x->children[0].children[0], needed, live, final_pass, loop_depth,
                       is_call, working_pn, mutable_stats, suppressed_uses);
        }
        return;

      case RtlOp::kSubreg: {
        if (x->children.empty()) {
          return;
        }
        if (!x->children[0].IsReg()) {
          x = &x->children[0];
          continue;
        }
        // Mirror `flow.c:2387-2406` (`mark_used_regs`, `case SUBREG:` ->
        // `x = SUBREG_REG (x)`) and `sched.c:2937-2942` (`attach_deaths`,
        // `case SUBREG:` -> `attach_deaths (XEXP (x, 0), insn, set_p)`):
        // both pre-reload and post-reload passes unwrap `SUBREG` directly to
        // its inner `REG` without narrowing multi-word hard registers.
        // Post-reload `MarkSet1`, however, narrows `(set (subreg:M (reg:Inner r) w) ...)`
        // to kill only word `w`. Restrict partial-death single-word `REG_DEAD`
        // notes (`some_needed && !all_needed`) to words actually covered by the
        // `subreg` slice so reading `(subreg:SI (reg:DI r) 0)` cannot attach a
        // spurious `(REG_DEAD (reg:SI r+1))` for an unread sibling word killed
        // by a subsequent subword store.
        if (env.reload_completed && x->children[0].RegNo() >= 0 &&
            x->children[0].RegNo() < kMipsFirstPseudoRegister) {
          const int inner_regno = x->children[0].RegNo();
          const int inner_span =
              MipsHardRegNregs(inner_regno, x->children[0].mode, env.gp64, env.fp64);
          const int sub_lo = static_cast<int>(x->int_val);
          if (sub_lo >= 0 && inner_regno + sub_lo < kMipsFirstPseudoRegister) {
            const int sub_span =
                MipsHardRegNregs(inner_regno + sub_lo, x->mode, env.gp64, env.fp64);
            if (sub_span > 0 && sub_span < inner_span && sub_lo + sub_span <= inner_span) {
              narrowed_subreg_lo = sub_lo;
              narrowed_subreg_hi = sub_lo + sub_span;
            }
          }
        }
        x = &x->children[0];
        [[fallthrough]];
      }

      case RtlOp::kReg: {
        const int regno = x->RegNo();
        if (regno < 0 || regno >= env.nregs) {
          return;
        }
        if (suppressed_uses != 0 && regno < kMipsFirstPseudoRegister) {
          const HardRegMask rm = HardRegBitMask(regno, x->mode, env.gp64, env.fp64);
          if (rm != 0 && (suppressed_uses & rm) == rm) {
            return;
          }
        }
        if (!env.reload_completed || regno != kMipsArgPointerRegno) {
          live->Set(regno);
        }
        if (regno < kMipsFirstPseudoRegister) {
          if (regno == kMipsStackPointerRegno || regno == kMipsArgPointerRegno ||
              (regno == kMipsFramePointerRegno && env.fp_is_fixed)) {
            return;
          }
        }

        const int span = (regno < kMipsFirstPseudoRegister)
                             ? MipsHardRegNregs(regno, x->mode, env.gp64, env.fp64)
                             : 1;
        bool some_needed = needed.Test(regno);
        bool all_needed = needed.Test(regno);
        for (int k = 1; k < span && regno + k < kMipsFirstPseudoRegister; ++k) {
          live->Set(regno + k);
          const bool bit_needed = needed.Test(regno + k);
          some_needed = some_needed || bit_needed;
          all_needed = all_needed && bit_needed;
        }

        if (final_pass && mutable_stats != nullptr) {
          if (regno >= kMipsFirstPseudoRegister) {
            mutable_stats->reg_n_refs[regno] += loop_depth;
          }
          if (!all_needed && working_pn != nullptr &&
              !DeadOrSetP(*working_pn, is_call, *x, env.gp64, env.fp64, env.reload_completed)) {
            if (regno < kMipsFirstPseudoRegister && span > 1) {
              auto has_distinct_single_word_set_dest = [&](int target_r) -> bool {
                auto check_arm = [&](const RtlExpr& arm) -> bool {
                  if (!arm.IsSet() || !arm.SetDest().IsHardReg() ||
                      arm.SetDest().IsArgPointerReg()) {
                    return false;
                  }
                  return arm.SetDest().RegNo() == target_r &&
                         MipsHardRegNregs(target_r, arm.SetDest().mode, env.gp64, env.fp64) == 1;
                };
                if (working_pn->pattern.IsParallel()) {
                  for (const RtlExpr& ch : working_pn->pattern.children) {
                    if (check_arm(ch)) return true;
                  }
                  return false;
                }
                return check_arm(working_pn->pattern);
              };
              auto has_existing_reg_dead = [&](int target_r) -> bool {
                for (const RtlRegNote& note : working_pn->reg_notes) {
                  if (note.kind != RtlMachineMode::kRegDead || !note.datum.IsReg()) {
                    continue;
                  }
                  const int nr = note.datum.RegNo();
                  const int end_nr =
                      (nr >= kMipsFirstPseudoRegister)
                          ? (nr + 1)
                          : (nr + MipsHardRegNregs(nr, note.datum.mode, env.gp64, env.fp64));
                  if (target_r >= nr && target_r < end_nr) return true;
                }
                return false;
              };
              for (int k = 0; k < span; ++k) {
                if (DeadOrSetRegnoP(*working_pn, is_call, regno + k, env.gp64, env.fp64,
                                    env.reload_completed)) {
                  some_needed = true;
                }
              }
              // Mirrors `flow.c:2510-2534` + `reload1.c:2309-2326` (`alter_reg`) +
              // `sched.c:3764` (`schedule_block`, `attach_deaths_insn` skipped when
              // `reload_completed != 0`): when a distinct single-word pseudo dest
              // reuses word `k` (`k == 0` under both `runs_sched2` and
              // `!runs_sched2`, and `k == 1` under `!runs_sched2`) of a dying
              // 2-word input pseudo whose sibling word (`1 - k`) is neither live
              // after nor overwritten by this insn, `alter_reg` retains the full
              // wide `(REG_DEAD (reg:DI/DF regno))` (matching
              // `hard_reg_dataflow.cc:AttachHardRegNotesToElem`).
              if (env.reload_completed && span == 2 && some_needed) {
                for (int k = 0; k < (env.runs_sched2 ? 1 : 2); ++k) {
                  const int other = 1 - k;
                  if (!needed.Test(regno + other) &&
                      !DeadOrSetRegnoP(*working_pn, is_call, regno + other, env.gp64, env.fp64,
                                       env.reload_completed) &&
                      !has_existing_reg_dead(regno + k) &&
                      has_distinct_single_word_set_dest(regno + k)) {
                    some_needed = false;
                    break;
                  }
                }
              }
            }
            if (!some_needed) {
              PrependRegNote(&working_pn->reg_notes, RtlMachineMode::kRegDead, *x);
              mutable_stats->reg_n_deaths[regno] += 1;
            } else {
              for (int k = span - 1; k >= 0; --k) {
                if (narrowed_subreg_lo >= 0 &&
                    (k < narrowed_subreg_lo || k >= narrowed_subreg_hi)) {
                  continue;
                }
                if (!needed.Test(regno + k) &&
                    !DeadOrSetRegnoP(*working_pn, is_call, regno + k, env.gp64, env.fp64,
                                     env.reload_completed)) {
                  PrependRegNote(
                      &working_pn->reg_notes, RtlMachineMode::kRegDead,
                      RtlExpr::MakeReg(RawModeForMipsHardReg(regno + k, env.gp64, env.fp64),
                                       regno + k));
                }
              }
            }
          }
        }
        return;
      }

      case RtlOp::kSet: {
        if (x->children.size() < 2) {
          return;
        }
        const RtlExpr& test_dst = x->SetDest();
        const RtlExpr& set_src = x->SetSrc();
        if (test_dst.IsMem()) {
          if (!test_dst.children.empty()) {
            MarkUsedRegs(env, test_dst.children[0], needed, live, final_pass, loop_depth, is_call,
                         working_pn, mutable_stats, suppressed_uses);
          }
          x = &set_src;
          continue;
        }

        const RtlExpr* inner = &test_dst;
        bool mark_dest = false;
        while (inner->op == RtlOp::kStrictLowPart || inner->op == RtlOp::kZeroExtract ||
               inner->op == RtlOp::kSignExtract || inner->IsSubreg()) {
          if (inner->IsSubreg() && !inner->children.empty() &&
              ((env.reload_completed && inner->children[0].IsReg() &&
                inner->children[0].RegNo() < kMipsFirstPseudoRegister) ||
               !(RegWordsSize(inner->children[0].mode, env.gp64) >
                 RegWordsSize(inner->mode, env.gp64)))) {
            // Single-word mode change or post-reload hard-register subword
            // write overwrites the addressed hard register(s) directly; under
            // `!runs_sched2` below, unwritten sibling words are marked live to
            // preserve pre-reload `flow.c:2589-2603` container liveness without
            // keeping the overwritten word (or a coalesced `REG_NO_CONFLICT`
            // input in that word) artificially live.
          } else {
            mark_dest = true;
          }
          if (inner->children.empty()) {
            break;
          }
          inner = &inner->children[0];
        }

        if (inner->IsReg()) {
          const int dst_regno = inner->RegNo();
          const bool ignored_fp = (dst_regno == kMipsFramePointerRegno && env.fp_is_fixed);
          const bool ignored_argp = (dst_regno == kMipsArgPointerRegno);
          if (!ignored_fp && !ignored_argp) {
            if (!mark_dest && env.reload_completed && !env.runs_sched2 && test_dst.IsSubreg() &&
                !test_dst.children.empty() && test_dst.children[0].IsReg() &&
                dst_regno < kMipsFirstPseudoRegister &&
                RegWordsSize(test_dst.children[0].mode, env.gp64) >
                    RegWordsSize(test_dst.mode, env.gp64)) {
              const int full_span =
                  MipsHardRegNregs(dst_regno, test_dst.children[0].mode, env.gp64, env.fp64);
              const int sub_off = std::max(0, static_cast<int>(test_dst.int_val));
              const int sub_span =
                  MipsHardRegNregs(dst_regno + sub_off, test_dst.mode, env.gp64, env.fp64);
              for (int k = 0; k < full_span; ++k) {
                if ((k < sub_off || k >= sub_off + sub_span) &&
                    dst_regno + k < kMipsFirstPseudoRegister) {
                  live->Set(dst_regno + k);
                }
              }
            }
            if (mark_dest) {
              MarkUsedRegs(env, set_src, needed, live, final_pass, loop_depth, is_call, working_pn,
                           mutable_stats, suppressed_uses);
              x = &test_dst;
              continue;
            }
            x = &set_src;
            continue;
          }
        }
        break;
      }

      case RtlOp::kReturn:
        if (env.sp_live_at_exit) {
          live->Set(kMipsStackPointerRegno);
        }
        break;

      default:
        break;
    }

    if (x->children.empty()) {
      return;
    }
    if (IsVectorFormattedOp(x->op)) {
      for (const RtlExpr& child : x->children) {
        MarkUsedRegs(env, child, needed, live, final_pass, loop_depth, is_call, working_pn,
                     mutable_stats, suppressed_uses);
      }
      return;
    }
    for (size_t i = x->children.size(); i > 1; --i) {
      MarkUsedRegs(env, x->children[i - 1], needed, live, final_pass, loop_depth, is_call,
                   working_pn, mutable_stats, suppressed_uses);
    }
    x = &x->children[0];
  }
}

void CollectExactHardRegReads(const RtlExpr& expr, bool gp64, bool fp64, HardRegMask* reads) {
  switch (expr.op) {
    case RtlOp::kReg: {
      const int r = expr.RegNo();
      if (r >= 0 && r < kMipsFirstPseudoRegister) {
        *reads |= HardRegBitMask(r, expr.mode, gp64, fp64);
      }
      return;
    }
    case RtlOp::kSubreg: {
      if (!expr.children.empty() && expr.children[0].IsReg()) {
        const int base = expr.children[0].RegNo();
        if (base >= 0 && base < kMipsFirstPseudoRegister) {
          const int r = base + static_cast<int>(expr.int_val);
          if (r >= 0 && r < kMipsFirstPseudoRegister) {
            *reads |= HardRegBitMask(r, expr.mode, gp64, fp64);
          }
        }
        return;
      }
      break;
    }
    case RtlOp::kSet: {
      CollectExactHardRegReads(expr.SetSrc(), gp64, fp64, reads);
      const RtlExpr& dst = expr.SetDest();
      if (dst.op == RtlOp::kMem && !dst.children.empty()) {
        CollectExactHardRegReads(dst.children[0], gp64, fp64, reads);
      } else if (dst.op == RtlOp::kSubreg && !dst.children.empty() &&
                 dst.children[0].op == RtlOp::kMem && !dst.children[0].children.empty()) {
        CollectExactHardRegReads(dst.children[0].children[0], gp64, fp64, reads);
      } else if (dst.op == RtlOp::kZeroExtract || dst.op == RtlOp::kSignExtract ||
                 dst.op == RtlOp::kStrictLowPart) {
        CollectExactHardRegReads(dst, gp64, fp64, reads);
      }
      return;
    }
    case RtlOp::kClobber:
      return;
    default:
      break;
  }
  for (const RtlExpr& child : expr.children) {
    CollectExactHardRegReads(child, gp64, fp64, reads);
  }
}

void CollectExactHardRegWrites(const RtlExpr& expr, bool gp64, bool fp64, HardRegMask* writes) {
  if (expr.IsParallel()) {
    for (const RtlExpr& elt : expr.children) {
      CollectExactHardRegWrites(elt, gp64, fp64, writes);
    }
    return;
  }
  const RtlExpr* dst = nullptr;
  if (expr.IsSet()) {
    dst = &expr.SetDest();
  } else if (expr.op == RtlOp::kClobber && !expr.children.empty()) {
    dst = &expr.children[0];
  } else {
    return;
  }
  if (dst->IsReg()) {
    const int r = dst->RegNo();
    if (r >= 0 && r < kMipsFirstPseudoRegister) {
      *writes |= HardRegBitMask(r, dst->mode, gp64, fp64);
    }
  } else if (dst->op == RtlOp::kSubreg && !dst->children.empty() && dst->children[0].IsReg()) {
    const int base = dst->children[0].RegNo();
    if (base >= 0 && base < kMipsFirstPseudoRegister) {
      const int r = base + static_cast<int>(dst->int_val);
      if (r >= 0 && r < kMipsFirstPseudoRegister) {
        *writes |= HardRegBitMask(r, dst->mode, gp64, fp64);
      }
    }
  }
}

// Mirrors `optabs.c:2488-2525` (`emit_no_conflict_block`) + `flow.c:1917,1933,2387-2406`:
// computes which hard-register words of a post-reload `(clobber (reg:M target))` tagged
// `REG_LIBCALL` may genuinely carry a coalesced `REG_NO_CONFLICT` input live from before
// the `CLOBBER` (words read before being written, or never overwritten inside the block),
// while excluding target words defined before any exact subword read (whose sibling words
// were only marked live in `old_live` by whole-`REG` `SUBREG` tracking in `MarkUsedRegs`).
HardRegMask ComputeReloadLibcallClobberPreserveMask(const std::vector<ParsedInsnSlot>& slots,
                                                    size_t clobber_idx, bool gp64, bool fp64) {
  if (clobber_idx >= slots.size()) {
    return ~HardRegMask{0};
  }
  const ParsedInsnSlot& clobber_slot = slots[clobber_idx];
  if (!clobber_slot.valid || clobber_slot.is_note || clobber_slot.is_sequence) {
    return ~HardRegMask{0};
  }
  const RtlPatternAndNotes& pn = clobber_slot.top_pn;
  if (pn.pattern.op != RtlOp::kClobber || pn.pattern.children.empty() ||
      !pn.pattern.children[0].IsReg() ||
      pn.pattern.children[0].RegNo() >= kMipsFirstPseudoRegister) {
    return ~HardRegMask{0};
  }
  bool has_libcall = false;
  for (const RtlRegNote& note : pn.reg_notes) {
    if (note.kind == RtlMachineMode::kRegLibcall) {
      has_libcall = true;
      break;
    }
  }
  if (!has_libcall) {
    return ~HardRegMask{0};
  }
  const RtlExpr& target_reg = pn.pattern.children[0];
  const HardRegMask target_mask = HardRegBitMask(target_reg.RegNo(), target_reg.mode, gp64, fp64);

  HardRegMask written_mask = 0;
  HardRegMask read_before_write_mask = 0;
  auto step_pn = [&](const RtlPatternAndNotes& cur_pn) -> bool {
    HardRegMask reads = 0;
    HardRegMask writes = 0;
    CollectExactHardRegReads(cur_pn.pattern, gp64, fp64, &reads);
    CollectExactHardRegWrites(cur_pn.pattern, gp64, fp64, &writes);
    read_before_write_mask |= (reads & ~written_mask);
    written_mask |= writes;
    for (const RtlRegNote& note : cur_pn.reg_notes) {
      if (note.kind == RtlMachineMode::kRegRetval) {
        return false;
      }
    }
    return (written_mask & target_mask) != target_mask;
  };

  for (size_t i = clobber_idx + 1; i < slots.size(); ++i) {
    const ParsedInsnSlot& s = slots[i];
    if (!s.valid || s.is_note) {
      continue;
    }
    if (s.is_call || s.is_call_seq || s.is_annulled_target_seq) {
      break;
    }
    if (s.is_sequence) {
      if (!step_pn(s.head_pn) || !step_pn(s.slot_pn)) {
        break;
      }
      continue;
    }
    if (!step_pn(s.top_pn)) {
      break;
    }
  }
  return (read_before_write_mask | ~written_mask) & target_mask;
}

void StepSingleInsnBackward(const FlowEnv& env, RtlPatternAndNotes* pn, bool is_call,
                            bool final_pass, int loop_depth, RegBitSet* old_live,
                            RegBitSet* maxlive, FlowEnv* mutable_stats,
                            HardRegMask suppressed_uses = 0,
                            HardRegMask libcall_clobber_preserve_mask = ~HardRegMask{0},
                            uint32_t* live_di_pairs = nullptr) {
  if (pn->pattern.op == RtlOp::kNote || pn->pattern.op == RtlOp::kAddrVec ||
      pn->pattern.op == RtlOp::kAddrDiffVec) {
    return;
  }

  bool insn_is_dead = false;
  if (env.model_dead_insn_elimination) {
    if (!is_call && IsNoopSelfMoveWithoutRegEqual(*pn)) {
      return;
    }
    // Mirrors `flow.c:953-954, 1000-1001, 1478-1518`: `CALL_INSN` always sets
    // `INSN_VOLATILE = 1`; other insns check `insn_dead_p && !volatile_refs_p`.
    const bool insn_volatile =
        is_call || (pn->pattern.op != RtlOp::kUse && VolatileRefsP(pn->pattern));
    insn_is_dead =
        !insn_volatile && InsnDeadP(pn->pattern, *old_live, env.gp64, env.fp64, /*call_ok=*/false);
    if (final_pass && insn_is_dead) {
      return;
    }
  }

  // Always work on a clean note list during `final_pass` so `dead_or_set_p` and
  // `reg_n_deaths` reflect freshly synthesized notes, then commit `reg_notes`
  // back to `*pn` only when `env.emit_notes_to_pn && !is_call`.
  RtlPatternAndNotes working_pn = *pn;
  if (final_pass) {
    StripLivenessNotes(&working_pn.reg_notes);
  }

  RegBitSet dead(env.nregs);
  RegBitSet live(env.nregs);

  if (!IsStackPopConstPattern(pn->pattern)) {
    bool is_reload_libcall_clobber = false;
    if (env.reload_completed && pn->pattern.op == RtlOp::kClobber &&
        !pn->pattern.children.empty() && pn->pattern.children[0].IsReg() &&
        pn->pattern.children[0].RegNo() < kMipsFirstPseudoRegister) {
      // Pre-reload `emit_no_conflict_block` (`optabs.c:2488,2521`) emits a standalone
      // `(clobber (reg:M target))` tagged with `REG_LIBCALL`. When `global_alloc` coalesces
      // a `REG_NO_CONFLICT` input register into one subword of `target` (after `alter_reg`
      // replaces `target` with a hard register `< FIRST_PSEUDO_REGISTER`), that input subword
      // remains live across the `CLOBBER` in GCC's pre-reload `flow` live sets, and `flow.c`
      // never attaches a partial-word `REG_UNUSED` note to the pre-reload pseudo `CLOBBER`.
      // While `target` is still a pseudo (`>= FIRST_PSEUDO_REGISTER`), `flow.c:1917, 1933`
      // (`mark_set_1`) unconditionally kills the pseudo at the `CLOBBER`.
      for (const RtlRegNote& note : pn->reg_notes) {
        if (note.kind == RtlMachineMode::kRegLibcall) {
          is_reload_libcall_clobber = true;
          break;
        }
      }
    }
    MarkSetRegs(env, pn->pattern, *old_live, &dead, final_pass, loop_depth,
                (final_pass && !is_reload_libcall_clobber) ? &working_pn : nullptr, mutable_stats);
    if (env.reload_completed) {
      HardRegMask live_after_hard = 0;
      for (int r = 0; r < kMipsFirstPseudoRegister; ++r) {
        if (old_live->Test(r)) {
          live_after_hard |= (HardRegMask{1} << r);
        }
      }
      const uint32_t cur_di = (live_di_pairs != nullptr) ? *live_di_pairs : 0;
      const HardRegMask non_kill =
          NonKillPartialMultiWordWriteMask(*pn, env.gp64, env.fp64, cur_di, live_after_hard);
      if (non_kill != 0) {
        for (int r = 0; r < kMipsFirstPseudoRegister; ++r) {
          if ((non_kill & (HardRegMask{1} << r)) != 0) {
            dead.Reset(r);
          }
        }
      }
    }
    if (is_reload_libcall_clobber) {
      for (int r = 0; r < kMipsFirstPseudoRegister; ++r) {
        if ((libcall_clobber_preserve_mask & (HardRegMask{1} << r)) != 0 && old_live->Test(r)) {
          dead.Reset(r);
        }
      }
    }
    if (!insn_is_dead) {
      MarkUsedRegs(env, pn->pattern, *old_live, &live, final_pass, loop_depth, is_call,
                   final_pass ? &working_pn : nullptr, mutable_stats, suppressed_uses);
      if (suppressed_uses != 0) {
        for (int r = 0; r < kMipsFirstPseudoRegister; ++r) {
          if ((suppressed_uses & (HardRegMask{1} << r)) != 0) {
            live.Reset(r);
          }
        }
      }
    }

    if (!insn_is_dead && is_call) {
      for (const RtlExpr& fu : pn->call_fusage) {
        if (fu.op == RtlOp::kUse && !fu.children.empty()) {
          MarkUsedRegs(env, fu.children[0], *old_live, &live, final_pass, loop_depth,
                       /*is_call=*/true, final_pass ? &working_pn : nullptr, mutable_stats);
        }
      }
      for (int r = 0; r < kMipsFirstPseudoRegister; ++r) {
        if (IsCallUsedMipsHardReg(r)) {
          dead.Set(r);
        }
      }
      live.Set(kMipsStackPointerRegno);
    }

    old_live->ApplyDeadAndLive(dead, live);
    if (env.reload_completed) {
      old_live->Reset(kMipsArgPointerRegno);
      if (!env.gp64 && live_di_pairs != nullptr) {
        HardRegMask defs_to_kill_hard = 0;
        HardRegMask live_before_hard = 0;
        for (int r = 0; r < kMipsFirstPseudoRegister; ++r) {
          if (dead.Test(r)) defs_to_kill_hard |= (HardRegMask{1} << r);
          if (old_live->Test(r)) live_before_hard |= (HardRegMask{1} << r);
        }
        *live_di_pairs = StepDiPairsBackward(*pn, /*gp64=*/false, defs_to_kill_hard,
                                             live_before_hard, *live_di_pairs);
      }
    }

    if (is_call && final_pass && maxlive != nullptr && mutable_stats != nullptr) {
      const size_t n_words = old_live->words.size();
      for (size_t w = 0; w < n_words; ++w) {
        uint64_t m = old_live->words[w] & maxlive->words[w];
        while (m != 0) {
          const int bit = __builtin_ctzll(m);
          const int regno = static_cast<int>(w * 64) + bit;
          if (regno < env.nregs) {
            mutable_stats->reg_n_calls_crossed[regno] += 1;
          }
          m &= (m - 1);
        }
      }
    }
  }

  if (final_pass && maxlive != nullptr && mutable_stats != nullptr) {
    maxlive->OrWith(live);
    const size_t n_words = old_live->words.size();
    for (size_t w = 0; w < n_words; ++w) {
      uint64_t m = old_live->words[w] & maxlive->words[w];
      while (m != 0) {
        const int bit = __builtin_ctzll(m);
        const int regno = static_cast<int>(w * 64) + bit;
        if (regno < env.nregs) {
          mutable_stats->reg_live_length[regno] += 1;
        }
        m &= (m - 1);
      }
    }
    if (env.emit_notes_to_pn && (!is_call || env.include_call_reg_notes)) {
      pn->reg_notes = std::move(working_pn.reg_notes);
    }
  }
}

void StupidMarkRefs(const RtlExpr& x, int suid, int last_call_suid, bool gp64,
                    std::vector<int>* reg_where_born, std::vector<int>* reg_where_dead,
                    std::vector<uint8_t>* regs_live, std::vector<int>* reg_n_refs,
                    std::vector<int>* reg_n_calls_crossed) {
  // Mirrors `stupid.c:412-558` (`stupid_mark_refs`) for pseudo-register stats.
  if (x.op == RtlOp::kNote || x.op == RtlOp::kAddrVec || x.op == RtlOp::kAddrDiffVec) {
    return;
  }
  if (x.op == RtlOp::kSet || x.op == RtlOp::kClobber) {
    if (!x.children.empty()) {
      const RtlExpr& dst = x.children[0];
      int regno = -1;
      if (dst.IsReg()) {
        regno = dst.RegNo();
      } else if (dst.IsSubreg() && !dst.children.empty() && dst.children[0].IsReg() &&
                 dst.children[0].RegNo() >= kMipsFirstPseudoRegister) {
        regno = dst.children[0].RegNo();
      }
      if (regno >= kMipsFirstPseudoRegister &&
          static_cast<size_t>(regno) < reg_where_born->size()) {
        const int where_born = suid - (x.op == RtlOp::kClobber ? 1 : 0);
        (*reg_where_born)[regno] = where_born;
        if ((*reg_where_dead)[regno] < where_born + 2) {
          (*reg_where_dead)[regno] = where_born + 2;
          (*regs_live)[regno] = 1;
        }
        (*reg_n_refs)[regno] += 1;
        if (last_call_suid < (*reg_where_dead)[regno]) {
          (*reg_n_calls_crossed)[regno] += 1;
        }
      }
    }
    if (x.op == RtlOp::kSet && x.children.size() >= 2) {
      StupidMarkRefs(x.SetSrc(), suid, last_call_suid, gp64, reg_where_born, reg_where_dead,
                     regs_live, reg_n_refs, reg_n_calls_crossed);
      if (!x.SetDest().IsReg()) {
        StupidMarkRefs(x.SetDest(), suid, last_call_suid, gp64, reg_where_born, reg_where_dead,
                       regs_live, reg_n_refs, reg_n_calls_crossed);
      }
    }
    return;
  }
  if (x.IsReg()) {
    const int regno = x.RegNo();
    if (regno >= kMipsFirstPseudoRegister && static_cast<size_t>(regno) < reg_where_born->size()) {
      (*reg_where_born)[regno] = suid;
      (*reg_n_refs)[regno] += 1;
      if ((*regs_live)[regno] == 0) {
        (*regs_live)[regno] = 1;
        (*reg_where_dead)[regno] = suid;
      }
    }
    return;
  }
  for (size_t i = x.children.size(); i > 0; --i) {
    StupidMarkRefs(x.children[i - 1], suid, last_call_suid, gp64, reg_where_born, reg_where_dead,
                   regs_live, reg_n_refs, reg_n_calls_crossed);
  }
}

void ApplySched1PostScheduleLiveLength(const RtlControlFlowGraph& cfg, bool gp64, int nregs,
                                       const std::vector<std::vector<ParsedInsnSlot>>& block_slots,
                                       const std::vector<bool>& block_has_non_fallthrough_pred,
                                       const std::vector<RegBitSet>& live_at_start,
                                       const std::vector<RegBitSet>& live_at_end, FlowEnv* env) {
  // Mirrors `sched.c:3191-3228, 3855-3872, 4915-4947` (`schedule_block` /
  // `schedule_insns` `sched_reg_live_length` recomputation after pre-reload
  // `sched1`, skipping entry-block hard-register argument copy prefixes and
  // preserving negative `reg_live_length` sentinels).
  const size_t n_blocks = cfg.rpo_blocks.size();
  std::vector<int> sched_live_length(static_cast<size_t>(nregs), 0);
  auto sched_kill_elem = [&](const RtlExpr& elem, RegBitSet* bb_live) {
    if ((elem.op != RtlOp::kSet && elem.op != RtlOp::kClobber) || elem.children.empty()) {
      return;
    }
    const RtlExpr* reg = &elem.children[0];
    bool subreg_p = false;
    while (reg->IsSubreg() || reg->op == RtlOp::kStrictLowPart || reg->op == RtlOp::kSignExtract ||
           reg->op == RtlOp::kZeroExtract) {
      if (!reg->IsSubreg() || (!reg->children.empty() && RegWordsSize(reg->children[0].mode, gp64) >
                                                             RegWordsSize(reg->mode, gp64))) {
        subreg_p = true;
      }
      if (reg->children.empty()) {
        return;
      }
      reg = &reg->children[0];
    }
    if (!subreg_p && reg->IsReg()) {
      const int regno = reg->RegNo();
      if (regno >= kMipsFirstPseudoRegister && regno < nregs) {
        bb_live->Reset(regno);
      }
    }
  };

  auto sched_use_expr = [&](auto& self, const RtlExpr& x, bool set_p, RegBitSet* bb_live) -> void {
    switch (x.op) {
      case RtlOp::kConstInt:
      case RtlOp::kConstDouble:
      case RtlOp::kLabelRef:
      case RtlOp::kSymbolRef:
      case RtlOp::kConst:
      case RtlOp::kPc:
      case RtlOp::kCc0:
      case RtlOp::kAddrVec:
      case RtlOp::kAddrDiffVec:
      case RtlOp::kNote:
      case RtlOp::kScratch:
        return;
      case RtlOp::kReg: {
        if (!set_p) {
          const int regno = x.RegNo();
          if (regno >= kMipsFirstPseudoRegister && regno < nregs) {
            bb_live->Set(regno);
          }
        }
        return;
      }
      case RtlOp::kMem:
        if (!x.children.empty()) {
          self(self, x.children[0], false, bb_live);
        }
        return;
      case RtlOp::kSubreg:
      case RtlOp::kStrictLowPart:
        if (!x.children.empty()) {
          self(self, x.children[0], set_p, bb_live);
        }
        return;
      case RtlOp::kZeroExtract:
      case RtlOp::kSignExtract:
        if (!x.children.empty()) {
          self(self, x.children[0], set_p, bb_live);
          for (size_t k = 1; k < x.children.size(); ++k) {
            self(self, x.children[k], false, bb_live);
          }
        }
        return;
      default:
        for (const RtlExpr& child : x.children) {
          self(self, child, false, bb_live);
        }
        return;
    }
  };

  auto is_jump_pattern = [](const RtlExpr& pat) {
    if (IsReturnJumpPattern(pat)) {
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
  };

  std::vector<int> sometimes_len(static_cast<size_t>(nregs), -1);
  std::vector<int> active_regs;

  for (size_t b = 0; b < n_blocks; ++b) {
    bool block_has_non_note = false;
    for (const auto& p : block_slots[b]) {
      if (p.valid && !p.is_note) {
        block_has_non_note = true;
        break;
      }
    }
    if (b > 0 && !block_has_non_note && cfg.rpo_blocks[b].successors.empty() &&
        !cfg.rpo_blocks[b].has_label && !block_has_non_fallthrough_pred[b]) {
      continue;
    }

    if (!block_slots[b].empty()) {
      size_t head_idx = 0;
      size_t tail_idx = block_slots[b].size() - 1;
      if (b == 0) {
        while (head_idx < tail_idx &&
               (!block_slots[b][head_idx].valid || block_slots[b][head_idx].is_note)) {
          ++head_idx;
        }
        while (head_idx < tail_idx) {
          const ParsedInsnSlot& s = block_slots[b][head_idx];
          if (!s.valid || s.is_note || s.is_call || s.is_sequence ||
              is_jump_pattern(s.top_pn.pattern) || !s.top_pn.pattern.IsSet()) {
            break;
          }
          const RtlExpr* src = &s.top_pn.pattern.SetSrc();
          while ((src->IsSubreg() || src->op == RtlOp::kSignExtend ||
                  src->op == RtlOp::kZeroExtend || src->op == RtlOp::kSignExtract ||
                  src->op == RtlOp::kZeroExtract) &&
                 !src->children.empty()) {
            src = &src->children[0];
          }
          if (!src->IsReg() || src->RegNo() >= kMipsFirstPseudoRegister) {
            break;
          }
          ++head_idx;
        }
      }
      while (head_idx < tail_idx) {
        if (!block_slots[b][head_idx].valid || block_slots[b][head_idx].is_note) {
          ++head_idx;
        } else if (!block_slots[b][tail_idx].valid || block_slots[b][tail_idx].is_note) {
          --tail_idx;
        } else {
          break;
        }
      }
      const bool only_note = (head_idx == tail_idx && (!block_slots[b][head_idx].valid ||
                                                       block_slots[b][head_idx].is_note));
      if (!only_note) {
        RegBitSet bb_live = live_at_end[b];
        RegBitSet old_live = bb_live;
        active_regs.clear();
        for (size_t w = 0; w < bb_live.words.size(); ++w) {
          uint64_t mask = bb_live.words[w];
          while (mask != 0) {
            const int bit = __builtin_ctzll(mask);
            const int r = static_cast<int>(w * 64) + bit;
            if (r >= kMipsFirstPseudoRegister && r < nregs) {
              sometimes_len[static_cast<size_t>(r)] = 0;
              active_regs.push_back(r);
            }
            mask &= (mask - 1);
          }
        }

        for (size_t rev = tail_idx + 1; rev > head_idx; --rev) {
          const ParsedInsnSlot& s = block_slots[b][rev - 1];
          if (!s.valid || s.is_note) {
            continue;
          }
          const RtlPatternAndNotes& pn = s.top_pn;
          if (pn.pattern.op == RtlOp::kSet || pn.pattern.op == RtlOp::kClobber) {
            sched_kill_elem(pn.pattern, &bb_live);
          } else if (pn.pattern.IsParallel()) {
            for (size_t j = pn.pattern.children.size(); j > 0; --j) {
              const RtlExpr& sub = pn.pattern.children[j - 1];
              if (sub.op == RtlOp::kSet || sub.op == RtlOp::kClobber) {
                sched_kill_elem(sub, &bb_live);
              }
            }
          }

          if (pn.pattern.IsSet()) {
            sched_use_expr(sched_use_expr, pn.pattern.SetSrc(), false, &bb_live);
            sched_use_expr(sched_use_expr, pn.pattern.SetDest(), true, &bb_live);
          } else if (pn.pattern.IsParallel()) {
            for (size_t j = pn.pattern.children.size(); j > 0; --j) {
              const RtlExpr& sub = pn.pattern.children[j - 1];
              if (sub.IsSet()) {
                sched_use_expr(sched_use_expr, sub.SetSrc(), false, &bb_live);
                sched_use_expr(sched_use_expr, sub.SetDest(), true, &bb_live);
              } else if (sub.op != RtlOp::kClobber) {
                sched_use_expr(sched_use_expr, sub, false, &bb_live);
              }
            }
          } else if (pn.pattern.op == RtlOp::kClobber) {
            if (!pn.pattern.children.empty() && pn.pattern.children[0].IsMem() &&
                !pn.pattern.children[0].children.empty()) {
              sched_use_expr(sched_use_expr, pn.pattern.children[0].children[0], false, &bb_live);
            }
          } else {
            sched_use_expr(sched_use_expr, pn.pattern, false, &bb_live);
          }

          if (s.is_call) {
            for (const RtlExpr& fu : pn.call_fusage) {
              if (!fu.children.empty()) {
                sched_use_expr(sched_use_expr, fu.children[0], fu.op == RtlOp::kClobber, &bb_live);
              }
            }
          }

          for (size_t w = 0; w < bb_live.words.size(); ++w) {
            uint64_t diff = bb_live.words[w] & ~old_live.words[w];
            if (diff != 0) {
              old_live.words[w] |= diff;
              while (diff != 0) {
                const int bit = __builtin_ctzll(diff);
                const int r = static_cast<int>(w * 64) + bit;
                if (r >= kMipsFirstPseudoRegister && r < nregs &&
                    sometimes_len[static_cast<size_t>(r)] < 0) {
                  sometimes_len[static_cast<size_t>(r)] = 0;
                  active_regs.push_back(r);
                }
                diff &= (diff - 1);
              }
            }
          }

          for (size_t ai = 0; ai < active_regs.size(); ++ai) {
            const int r = active_regs[ai];
            sometimes_len[static_cast<size_t>(r)] += 1;
            if (!bb_live.Test(r)) {
              sched_live_length[static_cast<size_t>(r)] += sometimes_len[static_cast<size_t>(r)];
              sometimes_len[static_cast<size_t>(r)] = -1;
              old_live.Reset(r);
              active_regs[ai] = active_regs.back();
              active_regs.pop_back();
              --ai;
            }
          }
        }

        for (int r : active_regs) {
          sched_live_length[static_cast<size_t>(r)] += sometimes_len[static_cast<size_t>(r)];
          sometimes_len[static_cast<size_t>(r)] = -1;
        }
      }
    }

    if (!cfg.rpo_blocks[b].addr_vec_targets.empty()) {
      RegBitSet tbl_live(nregs);
      for (size_t t : cfg.rpo_blocks[b].addr_vec_targets) {
        if (t < n_blocks) {
          tbl_live.OrWith(live_at_start[t]);
        }
      }
      for (size_t w = 0; w < tbl_live.words.size(); ++w) {
        uint64_t mask = tbl_live.words[w];
        while (mask != 0) {
          const int bit = __builtin_ctzll(mask);
          const int r = static_cast<int>(w * 64) + bit;
          if (r >= kMipsFirstPseudoRegister && r < nregs) {
            sched_live_length[static_cast<size_t>(r)] += 1;
          }
          mask &= (mask - 1);
        }
      }
    }
  }

  for (int r = kMipsFirstPseudoRegister; r < nregs; ++r) {
    if (sched_live_length[static_cast<size_t>(r)] > 0 &&
        env->reg_live_length[static_cast<size_t>(r)] >= 0) {
      env->reg_live_length[static_cast<size_t>(r)] = sched_live_length[static_cast<size_t>(r)];
    }
  }
}

void ApplyLocalAllocUpdateEquivLiveLength(
    bool gp64, bool fp64, int nregs, const std::vector<std::vector<ParsedInsnSlot>>& block_slots,
    const std::vector<RegBitSet>& live_at_start, const std::vector<RegBitSet>& live_at_end,
    FlowEnv* env) {
  // Mirrors `local-alloc.c:990-1000, 1019-1064` (`update_equiv_regs`): for any
  // pseudo `r >= FIRST_PSEUDO_REGISTER` with `reg_n_sets[r] == 1` whose
  // single-set initializing insn carries a `REG_EQUIV` note at that point in
  // the scan (excluding notes attached retroactively by a later
  // `(set (mem ...) (reg r))` store in the same single basic block at lines
  // 990-1000), `reg_live_length[r] *= 2`.
  auto extract_single_set = [](const RtlPatternAndNotes& pn, bool is_call, bool gp64_flag,
                               bool fp64_flag) -> const RtlExpr* {
    if (pn.pattern.IsSet()) {
      return &pn.pattern;
    }
    if (!pn.pattern.IsParallel()) {
      return nullptr;
    }
    const RtlExpr* found = nullptr;
    for (const RtlExpr& sub : pn.pattern.children) {
      if (sub.IsSet()) {
        if (found != nullptr) {
          if (sub.SetDest().IsReg() &&
              DeadOrSetP(pn, is_call, sub.SetDest(), gp64_flag, fp64_flag, false)) {
            continue;
          }
          if (found->SetDest().IsReg() &&
              DeadOrSetP(pn, is_call, found->SetDest(), gp64_flag, fp64_flag, false)) {
            found = &sub;
            continue;
          }
          return nullptr;
        }
        found = &sub;
      }
    }
    return found;
  };

  for (size_t b = 0; b < block_slots.size(); ++b) {
    for (size_t i = 0; i < block_slots[b].size(); ++i) {
      const ParsedInsnSlot& s = block_slots[b][i];
      if (!s.valid || s.is_note) {
        continue;
      }
      const RtlExpr* set = extract_single_set(s.top_pn, s.is_call, gp64, fp64);
      if (set == nullptr || !set->SetDest().IsReg()) {
        continue;
      }
      const int r = set->SetDest().RegNo();
      if (r < kMipsFirstPseudoRegister || r >= nregs ||
          env->reg_n_sets[static_cast<size_t>(r)] != 1 ||
          env->reg_live_length[static_cast<size_t>(r)] < 0) {
        continue;
      }
      const RtlExpr* equiv_datum = nullptr;
      for (const RtlRegNote& note : s.top_pn.reg_notes) {
        if (note.kind == RtlMachineMode::kRegEquiv) {
          equiv_datum = &note.datum;
          break;
        }
      }
      if (equiv_datum == nullptr) {
        continue;
      }
      bool added_by_later_store = false;
      if (equiv_datum->IsMem() && *equiv_datum != set->SetSrc() && !live_at_start[b].Test(r) &&
          !live_at_end[b].Test(r)) {
        for (size_t k = i + 1; k < block_slots[b].size(); ++k) {
          const ParsedInsnSlot& sk = block_slots[b][k];
          if (!sk.valid || sk.is_note) {
            continue;
          }
          const RtlExpr* sk_set = extract_single_set(sk.top_pn, sk.is_call, gp64, fp64);
          if (sk_set != nullptr && sk_set->SetDest().IsMem() && sk_set->SetSrc().IsReg() &&
              sk_set->SetSrc().RegNo() == r && sk_set->SetDest() == *equiv_datum) {
            added_by_later_store = true;
            break;
          }
        }
      }
      if (!added_by_later_store) {
        env->reg_live_length[static_cast<size_t>(r)] *= 2;
      }
    }
  }
}

void ParseRtlLivenessBlocks(RtlControlFlowGraph* cfg, bool gp64, bool fp64,
                            const std::vector<std::vector<RtlPatternAndNotes>>* pre_parsed_blocks,
                            std::vector<std::vector<ParsedInsnSlot>>* block_slots,
                            int* max_seen_regno) {
  const size_t n_blocks = cfg->rpo_blocks.size();
  block_slots->assign(n_blocks, {});
  int running_loop_depth = 1;
  for (size_t b = 0; b < n_blocks; ++b) {
    RtlBasicBlock& blk = cfg->rpo_blocks[b];
    if (blk.rtl_insns.size() != blk.instructions.size()) {
      blk.SyncRtlInsnsFromInstructions();
    }
    const bool use_pre = (pre_parsed_blocks != nullptr && b < pre_parsed_blocks->size() &&
                          (*pre_parsed_blocks)[b].size() == blk.instructions.size());
    (*block_slots)[b].resize(blk.instructions.size());
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      ParsedInsnSlot& slot = (*block_slots)[b][i];
      std::optional<RtlLoopNoteKind> lk;
      if (use_pre) {
        const RtlPatternAndNotes& pre_pn = (*pre_parsed_blocks)[b][i];
        if (i < blk.rtl_insns.size() && blk.rtl_insns[i].loop_note_kind.has_value()) {
          lk = blk.rtl_insns[i].loop_note_kind;
        } else if (pre_pn.pattern.op == RtlOp::kNote) {
          if (!pre_pn.pattern.str_val.empty()) {
            lk = ParseRtlLoopNoteKind(pre_pn.pattern.str_val);
          } else if (!pre_pn.pattern.generic_items.empty()) {
            lk = ParseRtlLoopNoteKind(pre_pn.pattern.generic_items[0].text);
          }
        }
      } else {
        lk = ParseRtlLoopNoteKind(blk.instructions[i]);
      }
      if (lk.has_value()) {
        slot.valid = true;
        slot.is_note = true;
        slot.loop_note = lk;
        if (use_pre) {
          slot.top_pn = (*pre_parsed_blocks)[b][i];
        }
        if (*lk == RtlLoopNoteKind::kLoopBeg) {
          ++running_loop_depth;
        } else if (*lk == RtlLoopNoteKind::kLoopEnd) {
          running_loop_depth = std::max(1, running_loop_depth - 1);
        }
        slot.forward_loop_depth = running_loop_depth;
        continue;
      }

      if (use_pre) {
        const RtlPatternAndNotes& pre_pn = (*pre_parsed_blocks)[b][i];
        if (pre_pn.pattern.op == RtlOp::kUnknown) {
          continue;
        }
        slot.valid = true;
        slot.forward_loop_depth = running_loop_depth;
        slot.top_pn = pre_pn;
      } else {
        auto pn = ParsePatternAndNotes(blk.instructions[i]);
        if (!pn.ok()) {
          continue;
        }
        slot.valid = true;
        slot.forward_loop_depth = running_loop_depth;
        slot.top_pn = std::move(*pn);
      }
      if (slot.top_pn.pattern.op == RtlOp::kNote) {
        slot.is_note = true;
        continue;
      }

      const RtlInsn& src_rinsn = blk.rtl_insns[i];
      if (slot.top_pn.pattern.op == RtlOp::kSequence && slot.top_pn.pattern.children.size() == 2) {
        auto h_pn = RtlPatternAndNotes::FromSequenceSubInsn(slot.top_pn.pattern.children[0]);
        auto s_pn = RtlPatternAndNotes::FromSequenceSubInsn(slot.top_pn.pattern.children[1]);
        if (h_pn.ok() && s_pn.ok()) {
          slot.is_sequence = true;
          slot.seq_head_wrap = slot.top_pn.pattern.children[0];
          slot.seq_slot_wrap = slot.top_pn.pattern.children[1];
          slot.head_pn = std::move(*h_pn);
          slot.slot_pn = std::move(*s_pn);
          slot.is_call_seq = (slot.seq_head_wrap.op == RtlOp::kCallInsn);
          if (slot.is_call_seq && !slot.head_pn.has_explicit_call_fusage &&
              src_rinsn.has_explicit_call_fusage) {
            slot.head_pn.has_explicit_call_fusage = true;
            slot.head_pn.call_fusage = src_rinsn.call_fusage;
          }
          slot.is_annulled_target_seq =
              (slot.seq_head_wrap.op == RtlOp::kJumpInsn && slot.seq_head_wrap.flags.unchanging &&
               slot.seq_slot_wrap.flags.in_struct && i + 1 == blk.instructions.size());
          ScanMaxRegnoInPn(slot.head_pn, gp64, fp64, max_seen_regno);
          ScanMaxRegnoInPn(slot.slot_pn, gp64, fp64, max_seen_regno);
          continue;
        }
      }

      if (!slot.top_pn.has_explicit_call_fusage && src_rinsn.has_explicit_call_fusage) {
        slot.top_pn.has_explicit_call_fusage = true;
        slot.top_pn.call_fusage = src_rinsn.call_fusage;
      }
      slot.is_call = (src_rinsn.has_explicit_call_fusage || IsCallPattern(slot.top_pn.pattern));
      ScanMaxRegnoInPn(slot.top_pn, gp64, fp64, max_seen_regno);
    }
  }
}

// Mirrors `flow.c:434-472, 1385, 2067, 2501` (`basic_block_loop_depth`) when a
// post-`final` reconstructed CFG lacks `NOTE_INSN_LOOP_BEG`/`NOTE_INSN_LOOP_END`
// notes: computes dominators over reachable blocks (including tablejump
// `addr_vec_targets`), groups dominator back-edges by header `h`, and assigns
// each block `1 +` the number of distinct natural loops containing it.
void InferNaturalLoopDepthsIfNoLoopNotes(const RtlControlFlowGraph& cfg,
                                         std::vector<std::vector<ParsedInsnSlot>>* block_slots) {
  const size_t n_blocks = cfg.rpo_blocks.size();
  if (n_blocks == 0 || block_slots->size() != n_blocks) {
    return;
  }
  for (size_t b = 0; b < n_blocks; ++b) {
    for (const ParsedInsnSlot& slot : (*block_slots)[b]) {
      if (slot.loop_note.has_value() && (*slot.loop_note == RtlLoopNoteKind::kLoopBeg ||
                                         *slot.loop_note == RtlLoopNoteKind::kLoopEnd)) {
        return;
      }
    }
  }
  const std::vector<int> block_depth = ComputeNaturalLoopBlockDepths(cfg);
  for (size_t b = 0; b < n_blocks; ++b) {
    for (ParsedInsnSlot& slot : (*block_slots)[b]) {
      slot.forward_loop_depth = block_depth[b];
    }
  }
}

void RunStupidLifeAnalysis(RtlControlFlowGraph* cfg, const RtlLivenessOptions& options, int nregs,
                           bool gp64, std::vector<std::vector<ParsedInsnSlot>>* block_slots) {
  const size_t n_blocks = cfg->rpo_blocks.size();
  for (int r = 0; r < nregs; ++r) {
    cfg->sideband.reg_n_deaths[r] = 1;
  }

  struct FlatStupidInsn {
    const RtlPatternAndNotes* pn = nullptr;
    bool is_call = false;
  };
  std::vector<FlatStupidInsn> flat_insns;
  for (size_t b = 0; b < n_blocks; ++b) {
    bool block_mutated = false;
    for (size_t i = 0; i < (*block_slots)[b].size(); ++i) {
      ParsedInsnSlot& slot = (*block_slots)[b][i];
      if (!slot.valid || slot.is_note) {
        continue;
      }
      if (options.update_reg_notes) {
        if (slot.is_sequence) {
          const size_t prev_h = slot.head_pn.reg_notes.size();
          const size_t prev_s = slot.slot_pn.reg_notes.size();
          StripLivenessNotes(&slot.head_pn.reg_notes);
          StripLivenessNotes(&slot.slot_pn.reg_notes);
          if (!options.skip_instruction_string_formatting &&
              (slot.head_pn.reg_notes.size() != prev_h ||
               slot.slot_pn.reg_notes.size() != prev_s)) {
            cfg->rpo_blocks[b].instructions[i] =
                RtlExpr::MakeSequence(
                    {
                        RtlExpr::MakeInsnWrapper(slot.seq_head_wrap.op, slot.seq_head_wrap.flags,
                                                 slot.head_pn),
                        RtlExpr::MakeInsnWrapper(slot.seq_slot_wrap.op, slot.seq_slot_wrap.flags,
                                                 slot.slot_pn),
                    })
                    .ToGccPrintRtlString();
            block_mutated = true;
          }
        } else if (!slot.is_call) {
          const size_t prev_n = slot.top_pn.reg_notes.size();
          StripLivenessNotes(&slot.top_pn.reg_notes);
          if (!options.skip_instruction_string_formatting &&
              slot.top_pn.reg_notes.size() != prev_n) {
            cfg->rpo_blocks[b].instructions[i] = slot.top_pn.ToGccPrintRtlString();
            block_mutated = true;
          }
        }
      }
      if (slot.is_sequence) {
        flat_insns.push_back(FlatStupidInsn{.pn = &slot.head_pn, .is_call = slot.is_call_seq});
        flat_insns.push_back(FlatStupidInsn{.pn = &slot.slot_pn, .is_call = false});
      } else {
        flat_insns.push_back(FlatStupidInsn{.pn = &slot.top_pn, .is_call = slot.is_call});
      }
    }
    if (block_mutated) {
      cfg->rpo_blocks[b].SyncRtlInsnsFromInstructions();
    }
  }

  int last_call_suid = static_cast<int>(flat_insns.size()) + 1;
  std::vector<int> reg_where_born(static_cast<size_t>(nregs), 0);
  std::vector<int> reg_where_dead(static_cast<size_t>(nregs), 0);
  std::vector<uint8_t> regs_live(static_cast<size_t>(nregs), 0);
  std::vector<int> refs(static_cast<size_t>(nregs), 0);
  std::vector<int> calls_crossed(static_cast<size_t>(nregs), 0);

  for (size_t idx = flat_insns.size(); idx > 0; --idx) {
    const int suid = static_cast<int>(idx);
    const FlatStupidInsn& item = flat_insns[idx - 1];
    StupidMarkRefs(item.pn->pattern, suid, last_call_suid, gp64, &reg_where_born, &reg_where_dead,
                   &regs_live, &refs, &calls_crossed);
    if (item.is_call) {
      last_call_suid = suid;
      for (size_t fu_i = item.pn->call_fusage.size(); fu_i > 0; --fu_i) {
        StupidMarkRefs(item.pn->call_fusage[fu_i - 1], suid, last_call_suid, gp64, &reg_where_born,
                       &reg_where_dead, &regs_live, &refs, &calls_crossed);
      }
    }
  }

  for (int r = 0; r < nregs; ++r) {
    if (refs[r] != 0) {
      cfg->sideband.reg_n_refs[r] = refs[r];
    }
    if (calls_crossed[r] > 0) {
      cfg->sideband.reg_n_calls_crossed[r] = calls_crossed[r];
    }
  }
}

struct SavedPhantomPseudo {
  int regno = 0;
  int refs = 0;
  int deaths = 0;
  int live_length = 0;
};

std::vector<SavedPhantomPseudo> CollectPhantomPseudos(const RtlControlFlowGraph& cfg) {
  std::vector<SavedPhantomPseudo> saved_phantoms;
  for (const auto& [r, refs] : cfg.sideband.reg_n_refs) {
    if (r < kMipsFirstPseudoRegister || refs <= 0) {
      continue;
    }
    if (auto ren_it = cfg.sideband.reg_renumber.find(r);
        ren_it != cfg.sideband.reg_renumber.end() && ren_it->second >= 0) {
      continue;
    }
    if (auto set_it = cfg.sideband.reg_n_sets.find(r);
        set_it != cfg.sideband.reg_n_sets.end() && set_it->second != 0) {
      continue;
    }
    const auto d_it = cfg.sideband.reg_n_deaths.find(r);
    const auto l_it = cfg.sideband.reg_live_length.find(r);
    saved_phantoms.push_back(SavedPhantomPseudo{
        .regno = r,
        .refs = refs,
        .deaths = (d_it != cfg.sideband.reg_n_deaths.end()) ? d_it->second : 0,
        .live_length = (l_it != cfg.sideband.reg_live_length.end()) ? l_it->second : 0,
    });
  }
  std::sort(
      saved_phantoms.begin(), saved_phantoms.end(),
      [](const SavedPhantomPseudo& a, const SavedPhantomPseudo& b) { return a.regno < b.regno; });
  return saved_phantoms;
}

void RestorePhantomPseudos(const std::vector<SavedPhantomPseudo>& saved_phantoms,
                           RtlControlFlowGraph* cfg) {
  for (const SavedPhantomPseudo& ph : saved_phantoms) {
    if (cfg->sideband.reg_n_refs.contains(ph.regno) ||
        cfg->sideband.reg_n_sets.contains(ph.regno)) {
      continue;
    }
    cfg->sideband.reg_n_refs[ph.regno] = ph.refs;
    if (ph.deaths != 0) {
      cfg->sideband.reg_n_deaths[ph.regno] = ph.deaths;
    } else {
      cfg->sideband.reg_n_deaths.erase(ph.regno);
    }
    if (ph.live_length != 0) {
      cfg->sideband.reg_live_length[ph.regno] = ph.live_length;
    }
    cfg->sideband.max_regno = std::max(cfg->sideband.max_regno, ph.regno + 1);
  }
}

void SyncAndReconstructCallFusage(RtlControlFlowGraph* cfg, const CompilationProfile& profile,
                                  bool gp64, bool fp64,
                                  std::vector<std::vector<ParsedInsnSlot>>* block_slots,
                                  int* max_seen_regno) {
  const size_t n_blocks = cfg->rpo_blocks.size();
  bool needs_call_fusage_reconstruct = false;
  for (size_t b = 0; b < n_blocks; ++b) {
    RtlBasicBlock& blk = cfg->rpo_blocks[b];
    for (size_t i = 0; i < (*block_slots)[b].size(); ++i) {
      ParsedInsnSlot& slot = (*block_slots)[b][i];
      if (!slot.valid || slot.is_note || blk.rtl_insns[i].has_explicit_call_fusage) {
        continue;
      }
      if (slot.is_sequence) {
        if (!slot.is_call_seq) {
          continue;
        }
        if (slot.head_pn.has_explicit_call_fusage) {
          blk.rtl_insns[i].has_explicit_call_fusage = true;
          blk.rtl_insns[i].call_fusage = slot.head_pn.call_fusage;
        } else if (slot.top_pn.has_explicit_call_fusage) {
          slot.head_pn.has_explicit_call_fusage = true;
          slot.head_pn.call_fusage = slot.top_pn.call_fusage;
          blk.rtl_insns[i].has_explicit_call_fusage = true;
          blk.rtl_insns[i].call_fusage = slot.top_pn.call_fusage;
          ScanMaxRegnoInPn(slot.head_pn, gp64, fp64, max_seen_regno);
        } else {
          needs_call_fusage_reconstruct = true;
        }
      } else if (slot.top_pn.has_explicit_call_fusage) {
        blk.rtl_insns[i].has_explicit_call_fusage = true;
        blk.rtl_insns[i].call_fusage = slot.top_pn.call_fusage;
      } else if (slot.is_call) {
        needs_call_fusage_reconstruct = true;
      }
    }
  }
  if (!needs_call_fusage_reconstruct) {
    return;
  }
  ReconstructMissingCallFusage(cfg, profile);
  for (size_t b = 0; b < n_blocks; ++b) {
    const RtlBasicBlock& blk = cfg->rpo_blocks[b];
    for (size_t i = 0; i < (*block_slots)[b].size() && i < blk.rtl_insns.size(); ++i) {
      if (!blk.rtl_insns[i].has_explicit_call_fusage) {
        continue;
      }
      ParsedInsnSlot& slot = (*block_slots)[b][i];
      if (!slot.valid || slot.is_note) {
        continue;
      }
      if (slot.is_sequence) {
        if (slot.is_call_seq && !slot.head_pn.has_explicit_call_fusage) {
          slot.head_pn.has_explicit_call_fusage = true;
          slot.head_pn.call_fusage = blk.rtl_insns[i].call_fusage;
          ScanMaxRegnoInPn(slot.head_pn, gp64, fp64, max_seen_regno);
        }
      } else if (!slot.top_pn.has_explicit_call_fusage) {
        slot.top_pn.has_explicit_call_fusage = true;
        slot.top_pn.call_fusage = blk.rtl_insns[i].call_fusage;
        slot.is_call = true;
        ScanMaxRegnoInPn(slot.top_pn, gp64, fp64, max_seen_regno);
      }
    }
  }
}

std::vector<bool> ComputeNonFallthroughPredBlocks(
    const RtlControlFlowGraph& cfg, const std::vector<std::vector<ParsedInsnSlot>>& block_slots) {
  const size_t n_blocks = cfg.rpo_blocks.size();
  std::vector<bool> block_has_non_fallthrough_pred(n_blocks, false);
  for (size_t p = 0; p < n_blocks; ++p) {
    bool ends_with_uncond = false;
    for (size_t k = block_slots[p].size(); k > 0; --k) {
      const ParsedInsnSlot& s = block_slots[p][k - 1];
      if (!s.valid || s.is_note) {
        continue;
      }
      const RtlExpr& jpat = s.is_sequence ? s.head_pn.pattern : s.top_pn.pattern;
      if (jpat.IsSet() && jpat.SetDest().op == RtlOp::kPc && jpat.SetSrc().op == RtlOp::kLabelRef) {
        ends_with_uncond = true;
      }
      break;
    }
    for (size_t sb : cfg.rpo_blocks[p].successors) {
      if (sb < n_blocks && (sb != p + 1 || ends_with_uncond)) {
        block_has_non_fallthrough_pred[sb] = true;
      }
    }
    for (size_t tb : cfg.rpo_blocks[p].addr_vec_targets) {
      if (tb < n_blocks) {
        block_has_non_fallthrough_pred[tb] = true;
      }
    }
  }
  return block_has_non_fallthrough_pred;
}

void CommitFlowBlockFinalNotesAndLiveAtStart(
    size_t b, int nregs, const RtlLivenessOptions& options,
    const std::vector<bool>& block_has_non_fallthrough_pred,
    const std::vector<RegBitSet>& live_at_start, const std::vector<ParsedInsnSlot>& slots,
    bool block_mutated, FlowEnv* env, RtlControlFlowGraph* cfg) {
  const size_t n_blocks = cfg->rpo_blocks.size();
  if (block_mutated) {
    cfg->rpo_blocks[b].SyncRtlInsnsFromInstructions();
    for (size_t k = 0; k < slots.size() && k < cfg->rpo_blocks[b].rtl_insns.size(); ++k) {
      if (slots[k].top_pn.has_explicit_call_fusage &&
          !cfg->rpo_blocks[b].rtl_insns[k].has_explicit_call_fusage) {
        cfg->rpo_blocks[b].rtl_insns[k].has_explicit_call_fusage = true;
        cfg->rpo_blocks[b].rtl_insns[k].call_fusage = slots[k].top_pn.call_fusage;
      }
    }
  }

  // In `flow.c:find_basic_blocks`, each switch jump-table `(jump_insn (addr_vec [...]))`
  // forms a 1-instruction basic block whose live set is the union of its target blocks,
  // incrementing `reg_live_length` once for each register live across the tablejump.
  if (!cfg->rpo_blocks[b].addr_vec_targets.empty()) {
    RegBitSet tbl_live(nregs);
    for (size_t t : cfg->rpo_blocks[b].addr_vec_targets) {
      if (t < n_blocks) {
        tbl_live.OrWith(live_at_start[t]);
      }
    }
    for (size_t w = 0; w < tbl_live.words.size(); ++w) {
      uint64_t mask = tbl_live.words[w];
      while (mask != 0) {
        const int bit = __builtin_ctzll(mask);
        const int regno = static_cast<int>(w * 64) + bit;
        if (regno < nregs) {
          env->reg_live_length[regno] += 1;
        }
        mask &= (mask - 1);
      }
    }
  }

  // In `flow.c:find_basic_blocks`, a trailing RPO block containing only `NOTE_INSN_LOOP_*`
  // notes (`!block_has_non_note`) with no `CODE_LABEL` (`!has_label` and no non-fallthrough
  // incoming jump edge) does not form a basic block in `n_basic_blocks`.
  bool block_has_non_note = false;
  for (const auto& p : slots) {
    if (p.valid && !p.is_note) {
      block_has_non_note = true;
      break;
    }
  }
  if (!options.reload_completed && b > 0 && !block_has_non_note &&
      cfg->rpo_blocks[b].successors.empty() && !cfg->rpo_blocks[b].has_label &&
      !block_has_non_fallthrough_pred[b]) {
    return;
  }

  absl::flat_hash_set<int> live_set;
  for (size_t w = 0; w < live_at_start[b].words.size(); ++w) {
    uint64_t mask = live_at_start[b].words[w];
    while (mask != 0) {
      const int bit = __builtin_ctzll(mask);
      const int regno = static_cast<int>(w * 64) + bit;
      if (regno < nregs) {
        live_set.insert(regno);
      }
      mask &= (mask - 1);
    }
  }
  if (!live_set.empty()) {
    cfg->sideband.basic_block_live_at_start[static_cast<int>(b)] = std::move(live_set);
  }
}

struct LoopCfgGraph {
  size_t n_blocks = 0;
  std::vector<std::vector<size_t>> succs;
  std::vector<std::vector<size_t>> preds;
  std::vector<uint8_t> reachable;
  std::vector<RegBitSet> dom;
};

LoopCfgGraph BuildLoopCfgGraph(const RtlControlFlowGraph& cfg) {
  LoopCfgGraph g;
  g.n_blocks = cfg.rpo_blocks.size();
  if (g.n_blocks == 0) {
    return g;
  }

  g.succs.resize(g.n_blocks);
  g.preds.resize(g.n_blocks);
  for (size_t b = 0; b < g.n_blocks; ++b) {
    absl::btree_set<size_t> unique_succs;
    for (size_t s : cfg.rpo_blocks[b].successors) {
      if (s < g.n_blocks) unique_succs.insert(s);
    }
    for (size_t s : cfg.rpo_blocks[b].addr_vec_targets) {
      if (s < g.n_blocks) unique_succs.insert(s);
    }
    g.succs[b].assign(unique_succs.begin(), unique_succs.end());
    for (size_t s : g.succs[b]) {
      g.preds[s].push_back(b);
    }
  }

  g.reachable.assign(g.n_blocks, 0);
  std::vector<size_t> worklist;
  g.reachable[0] = 1;
  worklist.push_back(0);
  for (size_t wi = 0; wi < worklist.size(); ++wi) {
    for (size_t s : g.succs[worklist[wi]]) {
      if (g.reachable[s] == 0) {
        g.reachable[s] = 1;
        worklist.push_back(s);
      }
    }
  }

  RegBitSet all_reachable(static_cast<int>(g.n_blocks));
  for (size_t b = 0; b < g.n_blocks; ++b) {
    if (g.reachable[b] != 0) all_reachable.Set(static_cast<int>(b));
  }
  g.dom.assign(g.n_blocks, all_reachable);
  g.dom[0].Clear();
  g.dom[0].Set(0);
  bool changed = true;
  while (changed) {
    changed = false;
    for (size_t b = 1; b < g.n_blocks; ++b) {
      if (g.reachable[b] == 0) continue;
      RegBitSet inter(static_cast<int>(g.n_blocks));
      bool first = true;
      for (size_t p : g.preds[b]) {
        if (g.reachable[p] == 0) continue;
        if (first) {
          inter = g.dom[p];
          first = false;
        } else {
          for (size_t w = 0; w < inter.words.size(); ++w) {
            inter.words[w] &= g.dom[p].words[w];
          }
        }
      }
      if (first) inter.Clear();
      inter.Set(static_cast<int>(b));
      if (inter.words != g.dom[b].words) {
        g.dom[b] = std::move(inter);
        changed = true;
      }
    }
  }
  return g;
}

struct NaturalLoopBody {
  size_t header = 0;
  std::vector<size_t> latches;
  std::vector<uint8_t> in_loop;
};

std::vector<NaturalLoopBody> ComputeNaturalLoopBodies(const LoopCfgGraph& g) {
  std::vector<NaturalLoopBody> loops;
  if (g.n_blocks == 0) {
    return loops;
  }

  absl::btree_map<size_t, std::vector<size_t>> latches_by_header;
  for (size_t u = 0; u < g.n_blocks; ++u) {
    if (g.reachable[u] == 0) continue;
    for (size_t h : g.succs[u]) {
      if (g.reachable[h] != 0 && g.dom[u].Test(static_cast<int>(h))) {
        latches_by_header[h].push_back(u);
      }
    }
  }
  if (latches_by_header.empty()) {
    return loops;
  }

  for (const auto& [h, latches] : latches_by_header) {
    NaturalLoopBody body;
    body.header = h;
    body.latches = latches;
    body.in_loop.assign(g.n_blocks, 0);
    std::vector<size_t> stack;
    body.in_loop[h] = 1;
    for (size_t u : latches) {
      if (body.in_loop[u] == 0) {
        body.in_loop[u] = 1;
        stack.push_back(u);
      }
    }
    while (!stack.empty()) {
      const size_t cur = stack.back();
      stack.pop_back();
      for (size_t p : g.preds[cur]) {
        if (g.reachable[p] != 0 && body.in_loop[p] == 0) {
          body.in_loop[p] = 1;
          stack.push_back(p);
        }
      }
    }
    loops.push_back(std::move(body));
  }
  return loops;
}

}  // namespace

std::vector<int> ComputeNaturalLoopBlockDepths(const RtlControlFlowGraph& cfg) {
  const LoopCfgGraph g = BuildLoopCfgGraph(cfg);
  std::vector<int> block_depth(g.n_blocks, 1);
  for (const NaturalLoopBody& loop : ComputeNaturalLoopBodies(g)) {
    for (size_t b = 0; b < g.n_blocks; ++b) {
      if (loop.in_loop[b] != 0) {
        ++block_depth[b];
      }
    }
  }
  return block_depth;
}

std::vector<std::pair<size_t, size_t>> ComputeNaturalLoopBlockIntervals(
    const RtlControlFlowGraph& cfg) {
  const LoopCfgGraph g = BuildLoopCfgGraph(cfg);
  absl::btree_set<std::pair<size_t, size_t>> seen;
  std::vector<std::pair<size_t, size_t>> intervals;
  auto add_interval = [&](size_t lo, size_t hi) {
    if (seen.insert({lo, hi}).second) {
      intervals.emplace_back(lo, hi);
    }
  };
  auto has_no_external_interior_entry = [&](size_t lo, size_t hi) -> bool {
    for (size_t b = lo + 1; b < hi; ++b) {
      if (g.reachable[b] == 0) continue;
      for (size_t p : g.preds[b]) {
        if (g.reachable[p] != 0 && (p < lo || p > hi)) {
          return false;
        }
      }
    }
    return true;
  };
  const std::vector<NaturalLoopBody> dom_loops = ComputeNaturalLoopBodies(g);
  std::vector<std::pair<size_t, size_t>> dom_bounds;
  dom_bounds.reserve(dom_loops.size());
  for (const NaturalLoopBody& loop : dom_loops) {
    size_t min_b = loop.header;
    size_t max_b = loop.header;
    for (size_t b = 0; b < loop.in_loop.size(); ++b) {
      if (loop.in_loop[b] != 0) {
        min_b = std::min(min_b, b);
        max_b = std::max(max_b, b);
      }
    }
    dom_bounds.emplace_back(min_b, max_b);
  }
  for (size_t li = 0; li < dom_loops.size(); ++li) {
    const NaturalLoopBody& loop = dom_loops[li];
    const auto [min_b, max_b] = dom_bounds[li];
    if (min_b == loop.header) {
      bool contiguous = true;
      for (size_t b = min_b; b <= max_b; ++b) {
        if (loop.in_loop[b] == 0) {
          contiguous = false;
          break;
        }
      }
      const bool all_latches_unconditional =
          !loop.latches.empty() && std::all_of(loop.latches.begin(), loop.latches.end(),
                                               [&](size_t u) { return g.succs[u].size() == 1; });
      // Mirrors `stmt.c` structured loops vs backward `goto` loops placed after
      // a normal exit block: a structured loop with exclusively unconditional
      // back-edges (`while (1)`) places its exit after `NOTE_INSN_LOOP_END`,
      // whereas a cold backward `goto` after an exit block leaves an interior
      // non-loop block before the latch.
      if (!contiguous && all_latches_unconditional) {
        continue;
      }
      // Mirrors C structured loop nesting (`stmt.c`): a structured outer loop
      // cannot close solely via back-edges originating strictly inside an inner
      // loop (`u < inner_max_b`) with no latch after the inner loop (which only
      // arises from a backward `goto` jumping out of the inner loop, including
      // after `reorg.c` folds the cold `goto` block into an annulled branch).
      bool only_latched_inside_inner_loop = false;
      for (size_t lj = 0; lj < dom_loops.size(); ++lj) {
        if (lj == li || dom_loops[lj].header <= loop.header || dom_bounds[lj].first < loop.header) {
          continue;
        }
        const size_t inner_max = dom_bounds[lj].second;
        if (!loop.latches.empty() &&
            std::all_of(loop.latches.begin(), loop.latches.end(),
                        [&](size_t u) { return dom_loops[lj].in_loop[u] != 0 && u < inner_max; })) {
          only_latched_inside_inner_loop = true;
          break;
        }
      }
      if (only_latched_inside_inner_loop) {
        continue;
      }
      add_interval(loop.header, max_b);
    } else if (max_b == loop.header) {
      // Mirrors `stmt.c` / `jump.c` bottom-tested rotated loops: `B_pre -> B_test`
      // where the dominating test block sits at `max_b` and `[min_b, max_b]`
      // (including any interior early-exit blocks entered only from within the
      // loop) is bracketed by `NOTE_INSN_LOOP_BEG` / `NOTE_INSN_LOOP_END`.
      if (has_no_external_interior_entry(min_b, max_b)) {
        add_interval(min_b, max_b);
      }
    }
  }
  // Mirrors `stmt.c` / `jump.c` 2-entry rotated bottom-tested loops where the
  // preheader can enter either the top of the loop body (`h`) or the bottom
  // conditional test (`u`, or its immediate `VTOP` comparison setup block
  // `u - 1` when `u >= h + 3` and `u - 1` uniquely falls through to `u`), so
  // neither `h` nor `u` dominates the other, yet `u` conditionally branches
  // back to `h` / exits `[h, u]`, `u` is reachable from `h` within `[h, u]`,
  // no external edge enters `(h, u - 1)`, no post-loop edge (`p > u`) enters
  // `(h, u)`, and any preheader entry (`p < h`) into `u - 1` comes from a
  // preheader block not also targeting `h` while `u - 1` also has an interior
  // in-loop predecessor strictly in `(h, u - 1)`.
  auto has_only_preheader_bottom_test_entries = [&](size_t lo, size_t hi) -> bool {
    const bool allow_vtop_pred_entry = hi >= lo + 3 && g.reachable[hi - 1] != 0 &&
                                       g.succs[hi - 1].size() == 1 && g.succs[hi - 1][0] == hi;
    for (size_t b = lo + 1; b < hi; ++b) {
      if (g.reachable[b] == 0) continue;
      bool has_preheader_pred = false;
      bool has_interior_in_loop_pred = false;
      for (size_t p : g.preds[b]) {
        if (g.reachable[p] == 0) continue;
        if (p > hi) {
          return false;
        }
        if (p < lo) {
          if (!allow_vtop_pred_entry || b != hi - 1) {
            return false;
          }
          if (std::find(g.succs[p].begin(), g.succs[p].end(), lo) != g.succs[p].end()) {
            return false;
          }
          has_preheader_pred = true;
        } else if (p > lo && p < b) {
          has_interior_in_loop_pred = true;
        }
      }
      if (has_preheader_pred && !has_interior_in_loop_pred) {
        return false;
      }
    }
    return true;
  };
  for (size_t u = 0; u < g.n_blocks; ++u) {
    if (g.reachable[u] == 0 || g.succs[u].size() != 2) {
      continue;
    }
    for (size_t si = 0; si < 2; ++si) {
      const size_t h = g.succs[u][si];
      const size_t exit_s = g.succs[u][1 - si];
      if (h >= u || g.reachable[h] == 0 || g.dom[u].Test(static_cast<int>(h)) ||
          g.dom[h].Test(static_cast<int>(u)) || (exit_s >= h && exit_s <= u) ||
          !has_only_preheader_bottom_test_entries(h, u)) {
        continue;
      }
      std::vector<uint8_t> vis(u - h + 1, 0);
      std::vector<size_t> q;
      vis[0] = 1;
      q.push_back(h);
      for (size_t qi = 0; qi < q.size() && vis[u - h] == 0; ++qi) {
        for (size_t s : g.succs[q[qi]]) {
          if (s >= h && s <= u && vis[s - h] == 0) {
            vis[s - h] = 1;
            q.push_back(s);
          }
        }
      }
      if (vis[u - h] != 0) {
        add_interval(h, u);
      }
    }
  }
  std::sort(intervals.begin(), intervals.end(), [](const auto& a, const auto& b) {
    return (a.first != b.first) ? (a.first < b.first) : (a.second > b.second);
  });
  return intervals;
}

void ReconstructRtlLiveness(RtlControlFlowGraph* cfg, const CompilationProfile& profile,
                            const RtlLivenessOptions& options) {
  if (cfg == nullptr) {
    return;
  }

  const std::vector<SavedPhantomPseudo> saved_phantoms = options.preserve_phantom_pseudos
                                                             ? CollectPhantomPseudos(*cfg)
                                                             : std::vector<SavedPhantomPseudo>{};

  cfg->sideband.basic_block_live_at_start.clear();
  cfg->sideband.reg_n_refs.clear();
  cfg->sideband.reg_n_sets.clear();
  cfg->sideband.reg_n_deaths.clear();
  cfg->sideband.reg_live_length.clear();
  cfg->sideband.reg_n_calls_crossed.clear();

  if (cfg->rpo_blocks.empty()) {
    cfg->sideband.max_regno = std::max(cfg->sideband.max_regno, kMipsFirstPseudoRegister);
    RestorePhantomPseudos(saved_phantoms, cfg);
    return;
  }

  bool gp64 = false;
  bool fp64 = false;
  DetectMipsRegisterWidthFlags(*cfg, &profile, &gp64, &fp64);
  const ParsedCompilerFlags parsed_flags = ParseCompilationProfileFlags(profile);

  const size_t n_blocks = cfg->rpo_blocks.size();
  std::vector<std::vector<ParsedInsnSlot>> block_slots;
  int max_seen_regno = kMipsFirstPseudoRegister - 1;
  ParseRtlLivenessBlocks(cfg, gp64, fp64, options.pre_parsed_blocks, &block_slots, &max_seen_regno);
  SyncAndReconstructCallFusage(cfg, profile, gp64, fp64, &block_slots, &max_seen_regno);
  auto export_parsed_blocks = [&]() {
    if (options.out_parsed_blocks == nullptr && options.out_parsed_valid == nullptr) {
      return;
    }
    if (options.out_parsed_blocks != nullptr) {
      options.out_parsed_blocks->assign(n_blocks, {});
    }
    if (options.out_parsed_valid != nullptr) {
      options.out_parsed_valid->assign(n_blocks, {});
    }
    for (size_t b = 0; b < n_blocks; ++b) {
      const size_t m = block_slots[b].size();
      if (options.out_parsed_blocks != nullptr) {
        (*options.out_parsed_blocks)[b].reserve(m);
      }
      if (options.out_parsed_valid != nullptr) {
        (*options.out_parsed_valid)[b].reserve(m);
      }
      for (size_t i = 0; i < m; ++i) {
        ParsedInsnSlot& slot = block_slots[b][i];
        if (options.out_parsed_valid != nullptr) {
          (*options.out_parsed_valid)[b].push_back(slot.valid ? 1 : 0);
        }
        if (options.out_parsed_blocks != nullptr) {
          if (slot.valid) {
            if (slot.top_pn.pattern.op == RtlOp::kUnknown && slot.loop_note.has_value() &&
                i < cfg->rpo_blocks[b].instructions.size()) {
              auto reparsed = ParsePatternAndNotes(cfg->rpo_blocks[b].instructions[i]);
              (*options.out_parsed_blocks)[b].push_back(reparsed.ok() ? std::move(*reparsed)
                                                                      : RtlPatternAndNotes{});
            } else {
              (*options.out_parsed_blocks)[b].push_back(std::move(slot.top_pn));
            }
          } else {
            (*options.out_parsed_blocks)[b].push_back(RtlPatternAndNotes{});
          }
        }
      }
    }
  };

  // Mirrors `reorg.c:3156-3222` (`current_function_epilogue_delay_list`): only
  // post-`reorg` `.12.dbr` CFGs (`reload_completed == true && cfg->pass == kDbr`)
  // carry a filled epilogue delay slot; pre-reload and pre-`reorg` passes never
  // inspect `epilogue_delay_pattern`.
  std::optional<RtlPatternAndNotes> epilogue_delay_pn;
  if (options.reload_completed && options.include_epilogue_delay_slot &&
      cfg->pass == RtlPassKind::kDbr && cfg->sideband.epilogue_delay_pattern.has_value() &&
      !cfg->sideband.epilogue_delay_pattern->empty()) {
    if (auto ep = ParsePatternAndNotes(*cfg->sideband.epilogue_delay_pattern); ep.ok()) {
      ScanMaxRegnoInPn(*ep, gp64, fp64, &max_seen_regno);
      epilogue_delay_pn = std::move(*ep);
    }
  }

  const int nregs =
      std::max({cfg->sideband.max_regno, kMipsFirstPseudoRegister, max_seen_regno + 1});
  cfg->sideband.max_regno = nregs;

  // `-O0`: `stupid.c:stupid_life_analysis`.
  if (parsed_flags.opt_level == 0) {
    RunStupidLifeAnalysis(cfg, options, nregs, gp64, &block_slots);
    RestorePhantomPseudos(saved_phantoms, cfg);
    export_parsed_blocks();
    return;
  }

  if (options.infer_natural_loop_depth_if_no_notes) {
    InferNaturalLoopDepthsIfNoLoopNotes(*cfg, &block_slots);
  }

  // `-O1/-O2/-O3`: `flow.c:life_analysis` + `propagate_block`.
  FlowEnv env;
  env.nregs = nregs;
  env.gp64 = gp64;
  env.fp64 = fp64;
  env.reload_completed = options.reload_completed;
  env.runs_sched2 = parsed_flags.RunsSched2();
  env.fp_is_fixed = !options.reload_completed || cfg->sideband.frame_pointer_needed;
  // Mirrors `flow.c:1021-1030, 2636-2641` with MIPS `config/mips/mips.h:1302, 2095`
  // (`EXIT_IGNORE_STACK == 1`, `FRAME_POINTER_REQUIRED == current_function_calls_alloca`):
  // pre-reload, `$sp` is exit-live only when `!FRAME_POINTER_REQUIRED && flag_omit_frame_pointer`.
  bool calls_alloca = false;
  if (!options.reload_completed) {
    for (size_t b = 0; b < n_blocks && !calls_alloca; ++b) {
      for (const ParsedInsnSlot& s : block_slots[b]) {
        if (!s.valid || s.is_note) {
          continue;
        }
        if (s.is_sequence) {
          calls_alloca = PatternHasDynamicStackAllocation(s.head_pn.pattern) ||
                         PatternHasDynamicStackAllocation(s.slot_pn.pattern);
        } else {
          calls_alloca = PatternHasDynamicStackAllocation(s.top_pn.pattern);
        }
        if (calls_alloca) {
          break;
        }
      }
    }
  }
  env.sp_live_at_exit =
      options.reload_completed || (!calls_alloca && parsed_flags.flag_omit_frame_pointer);
  env.emit_notes_to_pn = options.update_reg_notes;
  env.include_call_reg_notes = options.include_call_reg_notes;
  env.model_dead_insn_elimination =
      options.model_dead_insn_elimination && !options.reload_completed;
  env.reg_n_refs.assign(static_cast<size_t>(nregs), 0);
  env.reg_n_sets.assign(static_cast<size_t>(nregs), 0);
  env.reg_n_deaths.assign(static_cast<size_t>(nregs), 0);
  env.reg_live_length.assign(static_cast<size_t>(nregs), 0);
  env.reg_n_calls_crossed.assign(static_cast<size_t>(nregs), 0);

  RegBitSet post_reload_exit_ret(nregs);
  if (options.reload_completed) {
    auto collect_integrated_ret = [&](const RtlExpr& expr) {
      expr.Visit([&](const RtlExpr& node) {
        if (node.IsReg() && node.flags.integrated) {
          const int r = node.RegNo();
          if (r == 2 || r == 3 || r == 32 || r == 33) {
            const int span = MipsHardRegNregs(r, node.mode, gp64, fp64);
            for (int k = 0; k < span && r + k < kMipsFirstPseudoRegister; ++k) {
              post_reload_exit_ret.Set(r + k);
            }
          }
        }
      });
    };
    for (size_t b = 0; b < n_blocks; ++b) {
      for (const ParsedInsnSlot& s : block_slots[b]) {
        if (!s.valid || s.is_note) continue;
        if (s.is_sequence) {
          collect_integrated_ret(s.head_pn.pattern);
          collect_integrated_ret(s.slot_pn.pattern);
        } else {
          collect_integrated_ret(s.top_pn.pattern);
        }
      }
    }
    if (epilogue_delay_pn.has_value()) {
      collect_integrated_ret(epilogue_delay_pn->pattern);
    }
  }

  std::vector<bool> block_can_exit(n_blocks, false);
  std::vector<bool> block_uses_epilogue_delay(n_blocks, false);
  for (size_t b = 0; b < n_blocks; ++b) {
    bool ends_with_ret = false;
    if (!block_slots[b].empty()) {
      for (size_t k = block_slots[b].size(); k > 0; --k) {
        const ParsedInsnSlot& s = block_slots[b][k - 1];
        if (!s.valid || s.is_note) continue;
        ends_with_ret = IsReturnJumpPattern(s.top_pn.pattern);
        break;
      }
    }
    if (!options.reload_completed) {
      block_can_exit[b] = (b + 1 == n_blocks);
    } else {
      block_can_exit[b] = cfg->rpo_blocks[b].successors.empty() || ends_with_ret;
      block_uses_epilogue_delay[b] =
          block_can_exit[b] && !ends_with_ret && epilogue_delay_pn.has_value();
    }
  }

  // Per `flow.c:1020-1075, 2505-2534` (`life_analysis` / `mark_used_regs`),
  // return registers are NOT implicitly live in `basic_block_live_at_end`:
  // an explicit terminal `(use (reg/i:M ret_reg))` (optionally followed only by
  // a bare non-`SEQUENCE` `(return)`) keeps `ret_reg` live above the `USE` and
  // receives `(REG_DEAD (reg/i:M ret_reg))`. Exclude those words from the
  // synthetic `post_reload_exit_ret` exit seed when no epilogue delay slot
  // executes after the `USE`.
  std::vector<HardRegMask> block_explicit_ret_use_mask(n_blocks, 0);
  if (options.reload_completed) {
    for (size_t b = 0; b < n_blocks; ++b) {
      if (!block_can_exit[b] || block_uses_epilogue_delay[b]) continue;
      bool skipped_bare_return = false;
      for (size_t k = block_slots[b].size(); k > 0; --k) {
        const ParsedInsnSlot& s = block_slots[b][k - 1];
        if (!s.valid || s.is_note) continue;
        if (!skipped_bare_return && !s.is_sequence && IsReturnJumpPattern(s.top_pn.pattern)) {
          skipped_bare_return = true;
          continue;
        }
        if (!s.is_sequence && s.top_pn.pattern.op == RtlOp::kUse &&
            s.top_pn.pattern.children.size() == 1 && s.top_pn.pattern.children[0].IsHardReg() &&
            s.top_pn.pattern.children[0].flags.integrated) {
          const RtlExpr& r = s.top_pn.pattern.children[0];
          block_explicit_ret_use_mask[b] = HardRegBitMask(r.RegNo(), r.mode, gp64, fp64);
        }
        break;
      }
    }
  }

  auto build_block_exit_live = [&](size_t b) -> std::pair<RegBitSet, uint32_t> {
    RegBitSet out(nregs);
    uint32_t out_di = 0;
    if (block_can_exit[b]) {
      if (env.sp_live_at_exit) {
        out.Set(kMipsStackPointerRegno);
      }
      if (!options.reload_completed || cfg->sideband.frame_pointer_needed) {
        out.Set(kMipsFramePointerRegno);
      }
      if (options.reload_completed) {
        out.Set(kMipsReturnAddressRegno);
        const HardRegMask explicit_ret_mask = block_explicit_ret_use_mask[b];
        for (int r : {2, 3, 32, 33}) {
          if (post_reload_exit_ret.Test(r) && (explicit_ret_mask & (HardRegMask{1} << r)) == 0) {
            out.Set(r);
          }
        }
        if (!gp64 && out.Test(2) && out.Test(3)) {
          out_di |= (uint32_t{1} << 1);
        }
        if (block_uses_epilogue_delay[b]) {
          RtlPatternAndNotes ep_copy = *epilogue_delay_pn;
          StepSingleInsnBackward(env, &ep_copy, /*is_call=*/false, /*final_pass=*/false,
                                 /*loop_depth=*/1, &out, /*maxlive=*/nullptr,
                                 /*mutable_stats=*/nullptr, /*suppressed_uses=*/0,
                                 /*libcall_clobber_preserve_mask=*/~HardRegMask{0}, &out_di);
        }
      }
    }
    return {std::move(out), out_di};
  };

  auto has_fallthrough_edge = [&](size_t b) -> bool {
    if (b + 1 >= n_blocks) return false;
    const auto& succs = cfg->rpo_blocks[b].successors;
    return std::find(succs.begin(), succs.end(), b + 1) != succs.end();
  };

  // Because `toplev.c:2983` (`flow_analysis`) computes
  // `basic_block_live_at_start[0]` BEFORE `toplev.c:3103`
  // (`thread_prologue_and_epilogue_insns`), post-reload prologue saves of
  // callee-saved registers and `$31` (`$ra`) in B0 must not mark those
  // registers live at B0 entry.
  const std::vector<std::pair<HardRegMask, HardRegMask>> b0_prologue_suppressed =
      options.reload_completed ? ComputeB0PrologueSaveSuppressedUses(*cfg, gp64, fp64)
                               : std::vector<std::pair<HardRegMask, HardRegMask>>{};

  std::vector<RegBitSet> live_at_start(n_blocks, RegBitSet(nregs));
  std::vector<RegBitSet> live_at_end(n_blocks, RegBitSet(nregs));
  std::vector<uint32_t> live_di_at_start(n_blocks, 0);
  std::vector<uint32_t> live_di_at_end(n_blocks, 0);

  auto propagate_slot_backward = [&](size_t b, size_t insn_idx, ParsedInsnSlot* slot,
                                     bool final_pass, RegBitSet* cur_live, uint32_t* cur_di,
                                     RegBitSet* maxlive) {
    if (!slot->valid || slot->is_note) {
      return;
    }
    const HardRegMask suppress_head = (b == 0 && insn_idx < b0_prologue_suppressed.size())
                                          ? b0_prologue_suppressed[insn_idx].first
                                          : 0;
    const HardRegMask suppress_slot = (b == 0 && insn_idx < b0_prologue_suppressed.size())
                                          ? b0_prologue_suppressed[insn_idx].second
                                          : 0;
    if (!slot->is_sequence) {
      const HardRegMask libcall_preserve =
          (options.reload_completed && slot->top_pn.pattern.op == RtlOp::kClobber)
              ? ComputeReloadLibcallClobberPreserveMask(block_slots[b], insn_idx, gp64, fp64)
              : ~HardRegMask{0};
      StepSingleInsnBackward(env, &slot->top_pn, slot->is_call, final_pass,
                             slot->forward_loop_depth, cur_live, maxlive,
                             final_pass ? &env : nullptr, suppress_head, libcall_preserve, cur_di);
      return;
    }
    if (slot->is_call_seq) {
      StepSingleInsnBackward(env, &slot->head_pn, /*is_call=*/true, final_pass,
                             slot->forward_loop_depth, cur_live, maxlive,
                             final_pass ? &env : nullptr, suppress_head, ~HardRegMask{0}, cur_di);
      StepSingleInsnBackward(env, &slot->slot_pn, /*is_call=*/false, final_pass,
                             slot->forward_loop_depth, cur_live, maxlive,
                             final_pass ? &env : nullptr, suppress_slot, ~HardRegMask{0}, cur_di);
      return;
    }
    if (slot->is_annulled_target_seq && has_fallthrough_edge(b)) {
      auto [taken_live, taken_di] = build_block_exit_live(b);
      for (size_t sb : cfg->rpo_blocks[b].successors) {
        if (sb != b + 1 && sb < n_blocks) {
          taken_live.OrWith(live_at_start[sb]);
          taken_di |= live_di_at_start[sb];
        }
      }
      StepSingleInsnBackward(
          env, &slot->slot_pn, /*is_call=*/false, final_pass, slot->forward_loop_depth, &taken_live,
          maxlive, final_pass ? &env : nullptr, suppress_slot, ~HardRegMask{0}, &taken_di);
      *cur_live = taken_live;
      cur_live->OrWith(live_at_start[b + 1]);
      *cur_di = taken_di | live_di_at_start[b + 1];
      StepSingleInsnBackward(env, &slot->head_pn, /*is_call=*/false, final_pass,
                             slot->forward_loop_depth, cur_live, maxlive,
                             final_pass ? &env : nullptr, suppress_head, ~HardRegMask{0}, cur_di);
      return;
    }
    StepSingleInsnBackward(env, &slot->slot_pn, /*is_call=*/false, final_pass,
                           slot->forward_loop_depth, cur_live, maxlive, final_pass ? &env : nullptr,
                           suppress_slot, ~HardRegMask{0}, cur_di);
    StepSingleInsnBackward(env, &slot->head_pn, /*is_call=*/false, final_pass,
                           slot->forward_loop_depth, cur_live, maxlive, final_pass ? &env : nullptr,
                           suppress_head, ~HardRegMask{0}, cur_di);
  };

  // Fixed-point backward relaxation across RPO basic blocks (`flow.c:1086-1193`).
  bool changed = true;
  while (changed) {
    changed = false;
    for (size_t rev = n_blocks; rev > 0; --rev) {
      const size_t b = rev - 1;
      auto [out, out_di] = build_block_exit_live(b);
      for (size_t sb : cfg->rpo_blocks[b].successors) {
        if (sb < n_blocks) {
          out.OrWith(live_at_start[sb]);
          out_di |= live_di_at_start[sb];
        }
      }
      live_at_end[b] = out;
      live_di_at_end[b] = out_di;
      RegBitSet cur = std::move(out);
      uint32_t cur_di = out_di;
      for (size_t i = block_slots[b].size(); i > 0; --i) {
        propagate_slot_backward(b, i - 1, &block_slots[b][i - 1], /*final_pass=*/false, &cur,
                                &cur_di, /*maxlive=*/nullptr);
      }
      if (options.reload_completed && b == 0 && cfg->sideband.frame_pointer_needed) {
        // `reload1.c:1946-1950`: `HARD_FRAME_POINTER_REGNUM` stays live at B0
        // start whenever `frame_pointer_needed`.
        cur.Set(kMipsFramePointerRegno);
      }
      if (cur != live_at_start[b] || cur_di != live_di_at_start[b]) {
        live_at_start[b] = std::move(cur);
        live_di_at_start[b] = cur_di;
        changed = true;
      }
    }
  }

  // Final pass (`flow.c:1218-1226`): synthesize `REG_DEAD` / `REG_UNUSED` notes
  // and accumulate `reg_n_refs`, `reg_n_sets`, `reg_n_deaths`, `reg_live_length`,
  // and `reg_n_calls_crossed`.
  const std::vector<bool> block_has_non_fallthrough_pred =
      ComputeNonFallthroughPredBlocks(*cfg, block_slots);

  for (size_t b = 0; b < n_blocks; ++b) {
    RegBitSet cur = live_at_end[b];
    uint32_t cur_di = live_di_at_end[b];
    RegBitSet maxlive = cur;
    bool block_mutated = false;
    for (size_t i = block_slots[b].size(); i > 0; --i) {
      ParsedInsnSlot& slot = block_slots[b][i - 1];
      propagate_slot_backward(b, i - 1, &slot, /*final_pass=*/true, &cur, &cur_di, &maxlive);
      if (options.update_reg_notes && !options.skip_instruction_string_formatting && slot.valid &&
          !slot.is_note) {
        std::string formatted;
        if (slot.is_sequence) {
          RtlPatternAndNotes seq_head_pn = slot.head_pn;
          if (slot.seq_head_wrap.op == RtlOp::kCallInsn) {
            seq_head_pn.reg_notes.clear();
            seq_head_pn.has_explicit_call_fusage = false;
            seq_head_pn.call_fusage.clear();
          }
          formatted = RtlExpr::MakeSequence(
                          {
                              RtlExpr::MakeInsnWrapper(slot.seq_head_wrap.op,
                                                       slot.seq_head_wrap.flags, seq_head_pn),
                              RtlExpr::MakeInsnWrapper(slot.seq_slot_wrap.op,
                                                       slot.seq_slot_wrap.flags, slot.slot_pn),
                          })
                          .ToGccPrintRtlString();
        } else if (!slot.is_call || options.include_call_reg_notes) {
          formatted = FormatGccPrintRtlPatternAndNotes(slot.top_pn.pattern, slot.top_pn.reg_notes,
                                                       slot.top_pn.bracketed_notes,
                                                       /*call_fusage=*/{});
        }
        if (!formatted.empty() && formatted != cfg->rpo_blocks[b].instructions[i - 1]) {
          cfg->rpo_blocks[b].instructions[i - 1] = std::move(formatted);
          block_mutated = true;
        }
      }
    }
    CommitFlowBlockFinalNotesAndLiveAtStart(b, nregs, options, block_has_non_fallthrough_pred,
                                            live_at_start, block_slots[b], block_mutated, &env,
                                            cfg);
  }

  const bool do_sched1_live_length =
      (options.apply_sched1_live_length || options.apply_post_sched_and_equiv_live_length) &&
      parsed_flags.RunsSched1();
  const bool do_equiv_live_length =
      options.apply_local_alloc_equiv_live_length || options.apply_post_sched_and_equiv_live_length;
  if (!options.reload_completed && do_sched1_live_length) {
    ApplySched1PostScheduleLiveLength(*cfg, gp64, nregs, block_slots,
                                      block_has_non_fallthrough_pred, live_at_start, live_at_end,
                                      &env);
  }
  if (!options.reload_completed && do_equiv_live_length) {
    ApplyLocalAllocUpdateEquivLiveLength(gp64, fp64, nregs, block_slots, live_at_start, live_at_end,
                                         &env);
  }

  for (int r = 0; r < nregs; ++r) {
    if (env.reg_n_refs[r] != 0) {
      cfg->sideband.reg_n_refs[r] = env.reg_n_refs[r];
    }
    if (env.reg_n_sets[r] != 0) {
      cfg->sideband.reg_n_sets[r] = env.reg_n_sets[r];
    }
    if (env.reg_n_deaths[r] != 0) {
      cfg->sideband.reg_n_deaths[r] = env.reg_n_deaths[r];
    }
    if (env.reg_live_length[r] > 0) {
      cfg->sideband.reg_live_length[r] = env.reg_live_length[r];
    }
    if (env.reg_n_calls_crossed[r] > 0) {
      cfg->sideband.reg_n_calls_crossed[r] = env.reg_n_calls_crossed[r];
    }
  }

  RestorePhantomPseudos(saved_phantoms, cfg);
  export_parsed_blocks();
}

bool CanonicalizeInsnLivenessNoteOrderWithSpillMap(
    RtlPatternAndNotes* pn, bool sched_note_order, bool gp64, bool fp64, bool reload_completed,
    const absl::btree_map<std::string, int>* mem_dead_to_scr_reg,
    const absl::btree_map<int, int>* reg_dead_to_scr_reg) {
  if (pn == nullptr || pn->reg_notes.empty()) {
    return false;
  }

  std::optional<size_t> first_liveness_pos;
  for (size_t i = 0; i < pn->reg_notes.size(); ++i) {
    const RtlMachineMode kind = pn->reg_notes[i].kind;
    if (kind == RtlMachineMode::kRegDead || kind == RtlMachineMode::kRegUnused) {
      first_liveness_pos = i;
      break;
    }
  }
  if (!first_liveness_pos.has_value()) {
    return false;
  }

  std::vector<RtlRegNote> prefix_non_liveness;
  std::vector<RtlRegNote> existing_dead;
  std::vector<RtlRegNote> existing_unused;
  std::vector<RtlRegNote> suffix_non_liveness;
  std::optional<size_t> first_dead_pos;
  std::optional<size_t> last_unused_pos;
  for (size_t i = 0; i < pn->reg_notes.size(); ++i) {
    const RtlRegNote& note = pn->reg_notes[i];
    if (note.kind == RtlMachineMode::kRegDead) {
      if (note.datum.IsReg() || note.datum.IsMem()) {
        if (!first_dead_pos.has_value()) {
          first_dead_pos = i;
        }
        existing_dead.push_back(note);
      } else if (i < *first_liveness_pos) {
        prefix_non_liveness.push_back(note);
      } else {
        suffix_non_liveness.push_back(note);
      }
    } else if (note.kind == RtlMachineMode::kRegUnused) {
      last_unused_pos = i;
      existing_unused.push_back(note);
    } else if (i < *first_liveness_pos) {
      prefix_non_liveness.push_back(note);
    } else {
      suffix_non_liveness.push_back(note);
    }
  }

  auto reg_span_len = [&](int regno, RtlMachineMode mode) -> int {
    if (regno < 0 || regno >= kMipsFirstPseudoRegister) {
      return 1;
    }
    return std::max(1, MipsHardRegNregs(regno, mode, gp64, fp64));
  };

  // `sched.c:3573` ("Only unlink REG_DEAD notes; leave REG_UNUSED notes alone")
  // preserves the incoming relative order of `REG_UNUSED` notes verbatim.
  std::vector<RtlRegNote> reordered_unused = std::move(existing_unused);

  std::vector<RtlRegNote> reordered_dead;
  if (existing_dead.size() >= 2) {
    std::vector<bool> dead_matched(existing_dead.size(), false);
    absl::btree_set<int> attached_regnos;

    auto visit_reg_read = [&](int regno, RtlMachineMode eff_mode) {
      if (regno < 0) {
        return;
      }
      const int span = reg_span_len(regno, eff_mode);
      bool all_attached = true;
      for (int j = 0; j < span; ++j) {
        if (!attached_regnos.contains(regno + j)) {
          all_attached = false;
          break;
        }
      }
      if (all_attached) {
        return;
      }
      for (size_t k = 0; k < existing_dead.size(); ++k) {
        if (!dead_matched[k] && existing_dead[k].datum.IsReg() &&
            existing_dead[k].datum.RegNo() == regno &&
            reg_span_len(regno, existing_dead[k].datum.mode) == span) {
          dead_matched[k] = true;
          for (int j = 0; j < span; ++j) {
            attached_regnos.insert(regno + j);
          }
          reordered_dead.insert(reordered_dead.begin(), existing_dead[k]);
          return;
        }
      }
      if (mem_dead_to_scr_reg != nullptr && regno < kMipsFirstPseudoRegister) {
        for (size_t k = 0; k < existing_dead.size(); ++k) {
          if (dead_matched[k] || !existing_dead[k].datum.IsMem()) {
            continue;
          }
          const auto it = mem_dead_to_scr_reg->find(existing_dead[k].datum.ToSexprString());
          if (it != mem_dead_to_scr_reg->end() && it->second == regno) {
            dead_matched[k] = true;
            for (int j = 0; j < span; ++j) {
              attached_regnos.insert(regno + j);
            }
            reordered_dead.insert(reordered_dead.begin(), existing_dead[k]);
            return;
          }
        }
      }
      if (reg_dead_to_scr_reg != nullptr && regno < kMipsFirstPseudoRegister) {
        for (size_t k = 0; k < existing_dead.size(); ++k) {
          if (dead_matched[k] || !existing_dead[k].datum.IsHardReg() ||
              existing_dead[k].datum.IsArgPointerReg()) {
            continue;
          }
          const int dead_r = existing_dead[k].datum.RegNo();
          if (pn->pattern.ContainsReg(dead_r)) {
            continue;
          }
          const auto it = reg_dead_to_scr_reg->find(dead_r);
          if (it != reg_dead_to_scr_reg->end() && it->second == regno) {
            dead_matched[k] = true;
            for (int j = 0; j < span; ++j) {
              attached_regnos.insert(regno + j);
            }
            reordered_dead.insert(reordered_dead.begin(), existing_dead[k]);
            return;
          }
        }
      }
      if (regno < kMipsFirstPseudoRegister && span > 1) {
        for (int j = span - 1; j >= 0; --j) {
          if (attached_regnos.contains(regno + j)) {
            continue;
          }
          for (size_t k = 0; k < existing_dead.size(); ++k) {
            if (!dead_matched[k] && existing_dead[k].datum.IsReg() &&
                existing_dead[k].datum.RegNo() == regno + j) {
              dead_matched[k] = true;
              const int nspan = reg_span_len(regno + j, existing_dead[k].datum.mode);
              for (int m = 0; m < nspan; ++m) {
                attached_regnos.insert(regno + j + m);
              }
              reordered_dead.insert(reordered_dead.begin(), existing_dead[k]);
              break;
            }
          }
        }
      }
    };

    if (sched_note_order) {
      // Mirrors `sched.c:2779-3018` (`attach_deaths` / `attach_deaths_insn`).
      auto attach_sched = [&](const auto& self, const RtlExpr& x, bool set_p) -> void {
        switch (x.op) {
          case RtlOp::kLabelRef:
          case RtlOp::kSymbolRef:
          case RtlOp::kConstInt:
          case RtlOp::kConst:
          case RtlOp::kConstDouble:
          case RtlOp::kPc:
          case RtlOp::kAddrVec:
          case RtlOp::kAddrDiffVec:
          case RtlOp::kAsmInput:
          case RtlOp::kCc0:
          case RtlOp::kNote:
          case RtlOp::kScratch:
          case RtlOp::kClobber:
            return;
          case RtlOp::kReg:
            if (!set_p) {
              visit_reg_read(x.RegNo(), x.mode);
            }
            return;
          case RtlOp::kMem:
            if (!x.children.empty()) {
              self(self, x.children[0], false);
            }
            return;
          case RtlOp::kSubreg:
            if (!x.children.empty()) {
              // Mirrors `sched.c:2937-2942` (`attach_deaths`, `case SUBREG:`).
              self(self, x.children[0], set_p);
            }
            return;
          case RtlOp::kStrictLowPart:
            if (!x.children.empty()) {
              self(self, x.children[0], set_p);
            }
            return;
          case RtlOp::kZeroExtract:
          case RtlOp::kSignExtract:
            if (x.children.size() >= 1) {
              self(self, x.children[0], set_p);
            }
            if (x.children.size() >= 2) {
              self(self, x.children[1], false);
            }
            if (x.children.size() >= 3) {
              self(self, x.children[2], false);
            }
            return;
          default:
            if (IsVectorFormattedOp(x.op)) {
              for (const RtlExpr& ch : x.children) {
                self(self, ch, false);
              }
            } else {
              for (size_t i = x.children.size(); i > 0; --i) {
                self(self, x.children[i - 1], false);
              }
            }
            return;
        }
      };

      const RtlExpr& pat = pn->pattern;
      if (pat.op == RtlOp::kSet && pat.children.size() >= 2) {
        attach_sched(attach_sched, pat.SetSrc(), false);
        attach_sched(attach_sched, pat.SetDest(), true);
      } else if (pat.IsParallel()) {
        for (size_t i = pat.children.size(); i > 0; --i) {
          const RtlExpr& elem = pat.children[i - 1];
          if (elem.op == RtlOp::kSet && elem.children.size() >= 2) {
            attach_sched(attach_sched, elem.SetSrc(), false);
            attach_sched(attach_sched, elem.SetDest(), true);
          } else if (elem.op != RtlOp::kClobber) {
            attach_sched(attach_sched, elem, false);
          }
        }
      } else if (pat.op == RtlOp::kClobber) {
        if (!pat.children.empty() && pat.children[0].IsMem() && !pat.children[0].children.empty()) {
          attach_sched(attach_sched, pat.children[0].children[0], false);
        }
      } else {
        attach_sched(attach_sched, pat, false);
      }
      for (const RtlExpr& fu : pn->call_fusage) {
        if (!fu.children.empty()) {
          attach_sched(attach_sched, fu.children[0], fu.op == RtlOp::kClobber);
        }
      }
    } else {
      // Mirrors `flow.c:2338-2676` (`mark_used_regs`).
      auto visit_flow = [&](const auto& self, const RtlExpr& expr) -> void {
        const RtlExpr* x = &expr;
        while (true) {
          switch (x->op) {
            case RtlOp::kLabelRef:
            case RtlOp::kSymbolRef:
            case RtlOp::kConstInt:
            case RtlOp::kConst:
            case RtlOp::kConstDouble:
            case RtlOp::kPc:
            case RtlOp::kAddrVec:
            case RtlOp::kAddrDiffVec:
            case RtlOp::kAsmInput:
            case RtlOp::kCc0:
            case RtlOp::kNote:
            case RtlOp::kScratch:
              return;
            case RtlOp::kClobber:
              if (!x->children.empty() && x->children[0].IsMem() &&
                  !x->children[0].children.empty()) {
                self(self, x->children[0].children[0]);
              }
              return;
            case RtlOp::kSubreg:
              if (x->children.empty()) {
                return;
              }
              if (!x->children[0].IsReg()) {
                x = &x->children[0];
                continue;
              }
              // Mirrors `flow.c:2387-2405` (`mark_used_regs`, `case SUBREG:`).
              visit_reg_read(x->children[0].RegNo(), x->children[0].mode);
              return;
            case RtlOp::kReg:
              visit_reg_read(x->RegNo(), x->mode);
              return;
            case RtlOp::kSet: {
              if (x->children.size() < 2) {
                return;
              }
              const RtlExpr& test_dst = x->SetDest();
              const RtlExpr& set_src = x->SetSrc();
              if (test_dst.IsMem()) {
                if (!test_dst.children.empty()) {
                  self(self, test_dst.children[0]);
                }
                x = &set_src;
                continue;
              }
              const RtlExpr* inner = &test_dst;
              bool mark_dest = false;
              while (inner->op == RtlOp::kStrictLowPart || inner->op == RtlOp::kZeroExtract ||
                     inner->op == RtlOp::kSignExtract || inner->IsSubreg()) {
                if (inner->IsSubreg() && !inner->children.empty() &&
                    ((reload_completed && inner->children[0].IsReg() &&
                      inner->children[0].RegNo() < kMipsFirstPseudoRegister) ||
                     !(RegWordsSize(inner->children[0].mode, gp64) >
                       RegWordsSize(inner->mode, gp64)))) {
                } else {
                  mark_dest = true;
                }
                if (inner->children.empty()) {
                  break;
                }
                inner = &inner->children[0];
              }
              if (inner->IsReg() && inner->RegNo() != kMipsArgPointerRegno) {
                if (mark_dest) {
                  self(self, set_src);
                  x = &test_dst;
                  continue;
                }
                x = &set_src;
                continue;
              }
              break;
            }
            default:
              break;
          }
          if (x->children.empty()) {
            return;
          }
          if (IsVectorFormattedOp(x->op)) {
            for (const RtlExpr& ch : x->children) {
              self(self, ch);
            }
            return;
          }
          for (size_t i = x->children.size(); i > 1; --i) {
            self(self, x->children[i - 1]);
          }
          x = &x->children[0];
        }
      };

      visit_flow(visit_flow, pn->pattern);
      for (const RtlExpr& fu : pn->call_fusage) {
        if (fu.op == RtlOp::kUse && !fu.children.empty()) {
          visit_flow(visit_flow, fu.children[0]);
        }
      }
    }

    std::vector<RtlRegNote> merged_dead;
    merged_dead.reserve(existing_dead.size());
    size_t matched_cursor = 0;
    for (size_t k = 0; k < existing_dead.size(); ++k) {
      if (dead_matched[k] && matched_cursor < reordered_dead.size()) {
        merged_dead.push_back(std::move(reordered_dead[matched_cursor++]));
      } else {
        merged_dead.push_back(std::move(existing_dead[k]));
      }
    }
    while (matched_cursor < reordered_dead.size()) {
      merged_dead.push_back(std::move(reordered_dead[matched_cursor++]));
    }
    reordered_dead = std::move(merged_dead);
  } else {
    reordered_dead = std::move(existing_dead);
  }

  // Mirrors `combine.c:2134-2160` (`i3_subst_into_i2`): when `sched` has not
  // run (`!sched_note_order`), `combine` may leave `i2`'s `REG_UNUSED` notes
  // ahead of `REG_DEAD` notes; preserve that relative partition.
  const bool preserve_unused_before_dead = !sched_note_order && !reordered_unused.empty() &&
                                           !reordered_dead.empty() && first_dead_pos.has_value() &&
                                           last_unused_pos.has_value() &&
                                           *last_unused_pos < *first_dead_pos;
  std::vector<RtlRegNote> new_notes;
  new_notes.reserve(pn->reg_notes.size());
  for (RtlRegNote& n : prefix_non_liveness) {
    new_notes.push_back(std::move(n));
  }
  if (preserve_unused_before_dead) {
    for (RtlRegNote& n : reordered_unused) {
      new_notes.push_back(std::move(n));
    }
    for (RtlRegNote& n : reordered_dead) {
      new_notes.push_back(std::move(n));
    }
  } else {
    for (RtlRegNote& n : reordered_dead) {
      new_notes.push_back(std::move(n));
    }
    for (RtlRegNote& n : reordered_unused) {
      new_notes.push_back(std::move(n));
    }
  }
  for (RtlRegNote& n : suffix_non_liveness) {
    new_notes.push_back(std::move(n));
  }

  if (new_notes.size() == pn->reg_notes.size()) {
    bool identical = true;
    for (size_t i = 0; i < new_notes.size(); ++i) {
      if (new_notes[i].kind != pn->reg_notes[i].kind ||
          new_notes[i].list_op != pn->reg_notes[i].list_op ||
          new_notes[i].datum != pn->reg_notes[i].datum) {
        identical = false;
        break;
      }
    }
    if (identical) {
      return false;
    }
  }

  pn->reg_notes = std::move(new_notes);
  return true;
}

bool CanonicalizeInsnLivenessNoteOrder(RtlPatternAndNotes* pn, bool sched_note_order, bool gp64,
                                       bool fp64, bool reload_completed) {
  return CanonicalizeInsnLivenessNoteOrderWithSpillMap(pn, sched_note_order, gp64, fp64,
                                                       reload_completed, nullptr, nullptr);
}

void UpdateBlockSpillMemToScrMap(const RtlExpr& pat, bool gp64, bool fp64,
                                 absl::btree_map<std::string, int>* mem_to_scr,
                                 absl::btree_map<int, int>* reg_to_scr) {
  auto contains_call = [](const RtlExpr& expr) {
    bool found = false;
    expr.Visit([&](const RtlExpr& n) {
      if (n.op == RtlOp::kCall || n.op == RtlOp::kCallInsn) found = true;
    });
    return found;
  };
  if (contains_call(pat)) {
    mem_to_scr->clear();
    reg_to_scr->clear();
    return;
  }
  absl::btree_set<int> written_regs;
  auto collect_def = [&](const RtlExpr& stmt) {
    if ((stmt.op != RtlOp::kSet && stmt.op != RtlOp::kClobber) || stmt.children.empty()) return;
    const RtlExpr* d = &stmt.children[0];
    while (d->IsSubreg() || d->op == RtlOp::kStrictLowPart || d->op == RtlOp::kZeroExtract ||
           d->op == RtlOp::kSignExtract) {
      if (d->children.empty()) return;
      d = &d->children[0];
    }
    if (d->IsHardReg() && !d->IsArgPointerReg()) {
      const int nr = std::max(1, MipsHardRegNregs(d->RegNo(), d->mode, gp64, fp64));
      for (int w = 0; w < nr; ++w) written_regs.insert(d->RegNo() + w);
    }
  };
  if (pat.IsParallel()) {
    for (const RtlExpr& ch : pat.children) collect_def(ch);
  } else {
    collect_def(pat);
  }
  // Propagate reload-override copy `(set (reg:M dst) (reg:M src))` before invalidating `dst`.
  std::vector<std::pair<std::string, int>> copy_updates;
  const bool is_reg_copy = pat.IsSet() && pat.children.size() == 2 && pat.SetDest().IsHardReg() &&
                           !pat.SetDest().IsArgPointerReg() && pat.SetSrc().IsHardReg() &&
                           !pat.SetSrc().IsArgPointerReg() &&
                           pat.SetDest().RegNo() != pat.SetSrc().RegNo();
  if (is_reg_copy) {
    const int src_r = pat.SetSrc().RegNo();
    const int dst_r = pat.SetDest().RegNo();
    for (const auto& [mkey, scr_r] : *mem_to_scr) {
      if (scr_r == src_r) {
        copy_updates.emplace_back(mkey, dst_r);
      }
    }
  }
  for (auto it = mem_to_scr->begin(); it != mem_to_scr->end();) {
    if (written_regs.contains(it->second)) {
      it = mem_to_scr->erase(it);
    } else {
      ++it;
    }
  }
  for (auto it = reg_to_scr->begin(); it != reg_to_scr->end();) {
    if (written_regs.contains(it->first) || written_regs.contains(it->second)) {
      it = reg_to_scr->erase(it);
    } else {
      ++it;
    }
  }
  for (auto& [mkey, dst_r] : copy_updates) {
    (*mem_to_scr)[mkey] = dst_r;
  }
  if (is_reg_copy && pat.SetDest().mode == pat.SetSrc().mode) {
    (*reg_to_scr)[pat.SetSrc().RegNo()] = pat.SetDest().RegNo();
  }
  if (pat.IsSet() && pat.children.size() == 2) {
    if (pat.SetDest().IsHardReg() && !pat.SetDest().IsArgPointerReg() &&
        pat.SetSrc().op == RtlOp::kMem) {
      (*mem_to_scr)[pat.SetSrc().ToSexprString()] = pat.SetDest().RegNo();
    } else if (pat.SetDest().op == RtlOp::kMem && pat.SetSrc().IsHardReg() &&
               !pat.SetSrc().IsArgPointerReg()) {
      (*mem_to_scr)[pat.SetDest().ToSexprString()] = pat.SetSrc().RegNo();
    }
  }
}

void CanonicalizeCfgLivenessNoteOrder(RtlControlFlowGraph* cfg, bool sched_note_order, bool gp64,
                                      bool fp64, bool reload_completed) {
  if (cfg == nullptr) {
    return;
  }
  for (RtlBasicBlock& blk : cfg->rpo_blocks) {
    bool block_changed = false;
    absl::btree_map<std::string, int> mem_dead_to_scr;
    absl::btree_map<int, int> reg_dead_to_scr;
    const absl::btree_map<std::string, int>* mem_map_ptr =
        (sched_note_order && reload_completed) ? &mem_dead_to_scr : nullptr;
    const absl::btree_map<int, int>* reg_map_ptr =
        (sched_note_order && reload_completed) ? &reg_dead_to_scr : nullptr;
    std::vector<std::optional<std::vector<RtlExpr>>> saved_fusage(blk.instructions.size());
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      if (i < blk.rtl_insns.size() && blk.rtl_insns[i].has_explicit_call_fusage) {
        saved_fusage[i] = blk.rtl_insns[i].call_fusage;
      }
      auto parsed = ParsePatternAndNotes(blk.instructions[i]);
      if (!parsed.ok()) {
        continue;
      }
      if (saved_fusage[i].has_value() && !parsed->has_explicit_call_fusage) {
        parsed->has_explicit_call_fusage = true;
        parsed->call_fusage = *saved_fusage[i];
      }
      if (parsed->pattern.op == RtlOp::kSequence && parsed->pattern.children.size() == 2) {
        auto h = RtlPatternAndNotes::FromSequenceSubInsn(parsed->pattern.children[0]);
        auto s = RtlPatternAndNotes::FromSequenceSubInsn(parsed->pattern.children[1]);
        if (h.ok() && s.ok()) {
          const RtlExpr h_wrap = parsed->pattern.children[0];
          const RtlExpr s_wrap = parsed->pattern.children[1];
          const bool ch_h = CanonicalizeInsnLivenessNoteOrderWithSpillMap(
              &(*h), sched_note_order, gp64, fp64, reload_completed, mem_map_ptr, reg_map_ptr);
          if (mem_map_ptr != nullptr) {
            UpdateBlockSpillMemToScrMap(h->pattern, gp64, fp64, &mem_dead_to_scr, &reg_dead_to_scr);
          }
          const bool ch_s = CanonicalizeInsnLivenessNoteOrderWithSpillMap(
              &(*s), sched_note_order, gp64, fp64, reload_completed, mem_map_ptr, reg_map_ptr);
          if (mem_map_ptr != nullptr) {
            UpdateBlockSpillMemToScrMap(s->pattern, gp64, fp64, &mem_dead_to_scr, &reg_dead_to_scr);
          }
          if (ch_h || ch_s) {
            if (h_wrap.op == RtlOp::kCallInsn) {
              h->reg_notes.clear();
              h->has_explicit_call_fusage = false;
              h->call_fusage.clear();
            }
            blk.instructions[i] =
                RtlExpr::MakeSequence({
                                          RtlExpr::MakeInsnWrapper(h_wrap.op, h_wrap.flags, *h),
                                          RtlExpr::MakeInsnWrapper(s_wrap.op, s_wrap.flags, *s),
                                      })
                    .ToGccPrintRtlString();
            block_changed = true;
          }
        }
        continue;
      }
      if (CanonicalizeInsnLivenessNoteOrderWithSpillMap(&(*parsed), sched_note_order, gp64, fp64,
                                                        reload_completed, mem_map_ptr,
                                                        reg_map_ptr)) {
        blk.instructions[i] = FormatGccPrintRtlPatternAndNotes(
            parsed->pattern, parsed->reg_notes, parsed->bracketed_notes, /*call_fusage=*/{});
        block_changed = true;
      }
      if (mem_map_ptr != nullptr) {
        UpdateBlockSpillMemToScrMap(parsed->pattern, gp64, fp64, &mem_dead_to_scr,
                                    &reg_dead_to_scr);
      }
    }
    if (block_changed) {
      blk.SyncRtlInsnsFromInstructions();
      for (size_t i = 0; i < blk.rtl_insns.size() && i < saved_fusage.size(); ++i) {
        if (saved_fusage[i].has_value() && !blk.rtl_insns[i].has_explicit_call_fusage) {
          blk.rtl_insns[i].has_explicit_call_fusage = true;
          blk.rtl_insns[i].call_fusage = std::move(*saved_fusage[i]);
        }
      }
    }
  }
}

void RestoreDeletedNoConflictRetvalRefCounts(RtlControlFlowGraph* cfg,
                                             const CompilationProfile& profile) {
  if (cfg == nullptr || cfg->rpo_blocks.empty()) {
    return;
  }
  const ParsedCompilerFlags parsed_flags = ParseCompilationProfileFlags(profile);
  if (parsed_flags.opt_level <= 0) {
    return;
  }
  int running_loop_depth = 1;
  for (const RtlBasicBlock& blk : cfg->rpo_blocks) {
    absl::btree_map<int, int> libcall_clobber_depth;
    absl::btree_set<int> subreg_set_pseudos;
    absl::btree_set<int> self_move_pseudos;
    for (const std::string& raw : blk.instructions) {
      if (auto lk = ParseRtlLoopNoteKind(raw); lk.has_value()) {
        if (*lk == RtlLoopNoteKind::kLoopBeg) {
          ++running_loop_depth;
        } else if (*lk == RtlLoopNoteKind::kLoopEnd) {
          running_loop_depth = std::max(1, running_loop_depth - 1);
        }
        continue;
      }
      auto pn = ParsePatternAndNotes(raw);
      if (!pn.ok()) {
        continue;
      }
      const RtlExpr& pat = pn->pattern;
      if (pat.op == RtlOp::kClobber && pat.children.size() == 1 && pat.children[0].IsPseudoReg()) {
        const bool has_libcall =
            std::any_of(pn->reg_notes.begin(), pn->reg_notes.end(),
                        [](const RtlRegNote& n) { return n.kind == RtlMachineMode::kRegLibcall; });
        if (has_libcall) {
          libcall_clobber_depth.try_emplace(pat.children[0].RegNo(), running_loop_depth);
        }
        continue;
      }
      if (pat.IsSet() && pat.children.size() == 2) {
        const RtlExpr& dst = pat.SetDest();
        const RtlExpr& src = pat.SetSrc();
        if (dst.op == RtlOp::kSubreg && !dst.children.empty() && dst.children[0].IsPseudoReg()) {
          subreg_set_pseudos.insert(dst.children[0].RegNo());
        } else if (dst.IsPseudoReg() && src.IsPseudoReg() && dst.RegNo() == src.RegNo() &&
                   dst.mode == src.mode) {
          self_move_pseudos.insert(dst.RegNo());
        }
      }
    }
    // Mirrors `optabs.c:2485-2526` (`emit_no_conflict_block`),
    // `flow.c:2063-2067, 2501` (`mark_set_1`, `mark_used_regs`), and
    // `sched.c:4803-4821` (`schedule_insns`): a deleted trailing
    // `(set (reg:M P) (reg:M P)) (REG_RETVAL)` self-move contributed
    // `2 * loop_depth` to `reg_n_refs[P]`.
    for (const auto& [p, depth] : libcall_clobber_depth) {
      if (!subreg_set_pseudos.contains(p) || self_move_pseudos.contains(p)) {
        continue;
      }
      if (auto it = cfg->sideband.reg_n_refs.find(p);
          it != cfg->sideband.reg_n_refs.end() && it->second > 0) {
        it->second += 2 * depth;
      }
    }
  }
}

void CanonicalizeCfgLivenessNoteOrder(RtlControlFlowGraph* cfg, const CompilationProfile& profile,
                                      bool sched_note_order, bool reload_completed) {
  if (cfg == nullptr) {
    return;
  }
  bool gp64 = false;
  bool fp64 = false;
  DetectMipsRegisterWidthFlags(*cfg, &profile, &gp64, &fp64);
  CanonicalizeCfgLivenessNoteOrder(cfg, sched_note_order, gp64, fp64, reload_completed);
}

}  // namespace rom_nom_nom::lifter
