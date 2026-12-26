#include "lifter/sched_post_reload_bounds.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"
#include "absl/status/statusor.h"
#include "absl/strings/ascii.h"
#include "absl/types/span.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "lifter/mips_reg_alloc_common.h"
#include "lifter/rtl_match.h"
#include "lifter/sched_model.h"
#include "lifter/stack_frame_slot_classifier.h"

namespace rom_nom_nom::lifter::sched_model {
namespace {

using detail::AnalyzeWithoutPendingListFlushCap;
using detail::CollectFullRegDefs;
using detail::CollectInsnRegReadDefDeaths;
using detail::CollectRegReads;
using detail::FindUniqueInitPosForStoreInSeq;
using detail::HasLoadEquivInvalidatorMovedIntoWindow;
using detail::HasMatchingMemRegEquivNote;
using detail::HasRegDeadNoteCovering;
using detail::HasStoreEquivInvalidatorMovedIntoWindow;
using detail::InsnRegReadDefDeaths;
using detail::IsAbiCallInterfaceHardReg;
using detail::IsCrossClassFprToGprCopyReloadInheritedRead;
using detail::IsOutgoingCallArgFprToGprCopy;
using detail::IsPureSched1704CallArtifactEdge;
using detail::IsSpillStoreCopyReloadInheritedRead;
using detail::kMipsArgPointerRegno;
using detail::kMipsArgRegFirst;
using detail::kMipsArgRegLast;
using detail::kMipsAtRegno;
using detail::kMipsFpArgRegFirst;
using detail::kMipsFpArgRegLast;
using detail::kMipsFpRegFirst;
using detail::kMipsFpRegLast;
using detail::kMipsFpRetRegLast;
using detail::kMipsFramePointerRegno;
using detail::kMipsKernelRegFirst;
using detail::kMipsMdRegFirst;
using detail::kMipsRetRegFirst;
using detail::kMipsRetRegLast;
using detail::kMipsReturnAddrRegno;
using detail::kMipsStackPointerRegno;
using detail::MemrefUsedBetweenForPostReloadGate;
using detail::ModeByteSize;
using detail::NormalizeMemForRegEquivMatchBounds;
using detail::PatternDefinesHardRegSpan;
using detail::PatternReadsHardRegSpan;
using detail::SameMemSlotIgnoringRegNamesBounds;
using detail::SingleSetOf;
using detail::StackSlotAccess;
using detail::StackSlotKey;
using detail::TryExtractPlainStackSlotOffset;
using detail::TryParsePlainStackSlotMove;
using detail::ValidateEquivMemForPostReloadGate;

bool IsFixedOrSpecialHardReg(int r, bool frame_pointer_needed = true) {
  if (r == kMipsFramePointerRegno) {
    return frame_pointer_needed;
  }
  return r == kMipsArgPointerRegno || r == kMipsAtRegno ||
         (r >= kMipsKernelRegFirst && r <= kMipsReturnAddrRegno) || r >= kMipsMdRegFirst;
}

bool IsRegOrRegSubreg(const RtlExpr& expr) {
  return expr.op == RtlOp::kReg || (expr.op == RtlOp::kSubreg && !expr.children.empty() &&
                                    expr.children[0].op == RtlOp::kReg);
}

bool ParseStackBaseOffset(const RtlExpr& addr, int* base_regno, int64_t* offset,
                          bool allow_fp_base = true) {
  auto is_stack_base = [allow_fp_base](int r) {
    return r == kMipsStackPointerRegno || (allow_fp_base && r == kMipsFramePointerRegno);
  };
  if (addr.op == RtlOp::kReg && !addr.IsArgPointerReg()) {
    const int r = addr.RegNo();
    if (is_stack_base(r)) {
      *base_regno = r;
      *offset = 0;
      return true;
    }
    return false;
  }
  if (addr.op == RtlOp::kPlus && addr.children.size() == 2 && addr.children[0].op == RtlOp::kReg &&
      !addr.children[0].IsArgPointerReg() && addr.children[1].op == RtlOp::kConstInt) {
    const int r = addr.children[0].RegNo();
    if (is_stack_base(r)) {
      *base_regno = r;
      *offset = addr.children[1].int_val;
      return true;
    }
  }
  return false;
}

bool IsAbiArgHardReg(int r) {
  return (r >= kMipsArgRegFirst && r <= kMipsArgRegLast) ||
         (r >= kMipsFpArgRegFirst && r <= kMipsFpArgRegLast);
}

// Mirrors `flow.c:2596-2603` (`mark_used_regs`) + `regs.h:29-30` (`REG_SIZE`):
// writing a register through a same-size or paradoxical `SUBREG` overwrites the
// entire register without reading its previous value.
bool IsWholeRegisterSubregDest(const RtlExpr& dst) {
  if (dst.op != RtlOp::kSubreg || dst.int_val != 0 || dst.children.size() != 1 ||
      dst.children[0].op != RtlOp::kReg) {
    return false;
  }
  const int outer_sz = ModeByteSize(dst.mode);
  const int inner_sz = ModeByteSize(dst.children[0].mode);
  return outer_sz > 0 && inner_sz > 0 && inner_sz <= outer_sz;
}

bool HasNoEquivOrEqualNotes(const Insn& insn) {
  for (const RtlRegNote& note : insn.pn.reg_notes) {
    if (note.kind == RtlMachineMode::kRegEquiv || note.kind == RtlMachineMode::kRegEqual) {
      return false;
    }
  }
  return true;
}

bool InsnReadsHardRegSpan(const Insn& insn, int r, int nr, const MachineModel& mm) {
  return PatternReadsHardRegSpan(insn.pn.pattern, r, nr, mm);
}

bool InsnDefinesHardRegSpan(const Insn& insn, int r, int nr, const MachineModel& mm) {
  return PatternDefinesHardRegSpan(insn.pn.pattern, r, nr, mm);
}

bool IsIntegralSpillMode(RtlMachineMode mode) {
  return mode == RtlMachineMode::kQi || mode == RtlMachineMode::kHi ||
         mode == RtlMachineMode::kSi || mode == RtlMachineMode::kDi;
}

bool IsMdOutputReloadInsn(const Insn& insn) {
  const RtlExpr& pat = insn.pn.pattern;
  return pat.op == RtlOp::kSet && pat.children.size() == 2 && pat.SetSrc().op == RtlOp::kReg &&
         (pat.SetSrc().RegNo() == kMipsMdRegFirst || pat.SetSrc().RegNo() == kMipsMdRegFirst + 1);
}

// Matches a single-use cross-bank `"=f"` FPR->GPR (`mfc1`) output reload
// (`reload1.c:5641, 6239-6285` `emit_reload_insns`) immediately following its
// producing FP arithmetic instruction.
bool TryMatchAdjacentFprOutputReload(const Insn& prod_insn, const Insn& mv_insn) {
  if (prod_insn.kind != Insn::Kind::kInsn || mv_insn.kind != Insn::Kind::kInsn) {
    return false;
  }
  const RtlExpr& p1 = prod_insn.pn.pattern;
  const RtlExpr& p2 = mv_insn.pn.pattern;
  if (p1.op != RtlOp::kSet || p1.children.size() != 2 || p1.SetDest().op != RtlOp::kReg ||
      p1.SetDest().flags.integrated || p2.op != RtlOp::kSet || p2.children.size() != 2 ||
      p2.SetDest().op != RtlOp::kReg || p2.SetDest().flags.integrated ||
      p2.SetSrc().op != RtlOp::kReg) {
    return false;
  }
  const int fpr = p1.SetDest().RegNo();
  const int gpr = p2.SetDest().RegNo();
  if (fpr < kMipsFpRegFirst || fpr > kMipsFpRegLast || gpr < 2 || gpr >= kMipsFpRegFirst ||
      p2.SetSrc().RegNo() != fpr || p1.SetDest().mode != p2.SetSrc().mode ||
      p2.SetDest().mode != p2.SetSrc().mode ||
      (p1.SetDest().mode != RtlMachineMode::kSf && p1.SetDest().mode != RtlMachineMode::kDf)) {
    return false;
  }
  const RtlOp sop = p1.SetSrc().op;
  if (sop == RtlOp::kReg || sop == RtlOp::kMem || sop == RtlOp::kConstDouble ||
      sop == RtlOp::kCall || sop == RtlOp::kSubreg) {
    return false;
  }
  for (const RtlRegNote& n : mv_insn.pn.reg_notes) {
    if (n.kind == RtlMachineMode::kRegEquiv || n.kind == RtlMachineMode::kRegEqual ||
        (n.kind == RtlMachineMode::kRegDead && n.datum.op == RtlOp::kReg &&
         n.datum.RegNo() == fpr)) {
      return false;
    }
  }
  return true;
}

bool IsFprOnlySchedRhsExpr(const RtlExpr& rhs) {
  const bool fp_mode = (rhs.mode == RtlMachineMode::kSF || rhs.mode == RtlMachineMode::kDF);
  switch (rhs.op) {
    case RtlOp::kPlus:
    case RtlOp::kMinus:
    case RtlOp::kMult:
    case RtlOp::kDiv:
    case RtlOp::kNeg:
    case RtlOp::kAbs:
    case RtlOp::kSqrt:
    case RtlOp::kFloat:
    case RtlOp::kUnsignedFloat:
    case RtlOp::kFloatExtend:
    case RtlOp::kFloatTruncate:
      return fp_mode;
    case RtlOp::kFix:
    case RtlOp::kUnsignedFix:
    case RtlOp::kEq:
    case RtlOp::kNe:
    case RtlOp::kLt:
    case RtlOp::kLe:
    case RtlOp::kGt:
    case RtlOp::kGe:
      return !rhs.children.empty() && (rhs.children[0].mode == RtlMachineMode::kSF ||
                                       rhs.children[0].mode == RtlMachineMode::kDF);
    default:
      return false;
  }
}

bool IsReturnInternalPattern(const RtlExpr& pat) {
  return pat.op == RtlOp::kParallel && !pat.children.empty() &&
         pat.children[0].op == RtlOp::kReturn;
}

bool IsImmediatePrologueSpDecrementPattern(const RtlExpr& pat, int64_t* out_tsize) {
  int tsize = 0;
  if (!IsSmallPrologueSpDecrement(pat, &tsize)) {
    return false;
  }
  if (out_tsize != nullptr) {
    *out_tsize = tsize;
  }
  return true;
}

bool IsLargeEpilogueSpIncrementPattern(const RtlExpr& pat) {
  const RtlExpr* dst = nullptr;
  const RtlExpr* src = nullptr;
  const RtlExpr* lhs = nullptr;
  const RtlExpr* rhs = nullptr;
  int r0 = -1;
  int r1 = -1;
  if (!MatchSet(pat, &dst, &src) || !MatchSpecificHardReg(*dst, kMipsStackPointerRegno) ||
      !MatchBinary(*src, RtlOp::kPlus, &lhs, &rhs) || !MatchHardReg(*lhs, &r0) ||
      !MatchHardReg(*rhs, &r1)) {
    return false;
  }
  return (r0 == kMipsStackPointerRegno && r1 == kMipsTemp1Regno) ||
         (r0 == kMipsTemp1Regno && r1 == kMipsStackPointerRegno);
}

bool IsPrologueSpDecrementPattern(const RtlExpr& pat) {
  return IsSmallPrologueSpDecrement(pat) || IsLargePrologueSpDecrement(pat);
}

bool MatchTempConstSingleInsn(const RtlExpr& pat, int regno, int64_t* out_val) {
  bool is_ior_lo = false;
  return MatchLargeFrameTempConstLoad(pat, regno, &is_ior_lo, out_val) && !is_ior_lo;
}

bool MatchTempRegIorLo(const RtlExpr& pat, int regno, int64_t* out_lo) {
  bool is_ior_lo = false;
  return MatchLargeFrameTempConstLoad(pat, regno, &is_ior_lo, out_lo) && is_ior_lo;
}

bool MatchBaseDispMemForReg(const RtlExpr& mem, int base_reg, int64_t* out_disp) {
  const RtlExpr* addr = nullptr;
  return MatchMem(mem, &addr, /*mode=*/nullptr, /*reject_volatile=*/true) &&
         MatchRegPlusConst(*addr, base_reg, out_disp);
}

bool MatchPrologueT5BaseSetup(const RtlExpr& pat, bool has_t4_const, int64_t t4_const,
                              bool has_t5_const, int64_t t5_const, int64_t* out_t5_base,
                              bool* out_used_t5_const) {
  bool used_t5_const = false;
  if (!IsLargePrologueT5BaseAdd(pat, has_t4_const, has_t5_const, &used_t5_const)) {
    return false;
  }
  *out_t5_base = used_t5_const ? t5_const : t4_const;
  if (out_used_t5_const != nullptr) {
    *out_used_t5_const = used_t5_const;
  }
  return true;
}

bool MatchEpilogueT5BaseSetup(const RtlExpr& pat, bool* out_used_t5_const) {
  return IsLargePrologueT5BaseAdd(pat, /*has_t4=*/true, /*has_t5_const=*/true, out_used_t5_const);
}

bool MatchPrologueCalleeSaveStore(const RtlExpr& pat, bool has_t5_base, int64_t t5_base_off,
                                  int64_t frame_size, int* out_reg, RtlMachineMode* out_mode,
                                  int64_t* out_eff_off, bool* out_uses_t5) {
  if (pat.op != RtlOp::kSet || pat.children.size() != 2) {
    return false;
  }
  const RtlExpr& dst = pat.SetDest();
  const RtlExpr& src = pat.SetSrc();
  if (dst.op != RtlOp::kMem || dst.children.empty() || dst.flags.volatil || src.op != RtlOp::kReg) {
    return false;
  }
  const int sr = src.RegNo();
  if (!IsCalleeSavedPrologueReg(sr)) {
    return false;
  }
  int64_t disp = 0;
  if (MatchBaseDispMemForReg(dst, kMipsStackPointerRegno, &disp)) {
    if (frame_size > 0 && (disp < 0 || disp >= frame_size)) {
      return false;
    }
    if (out_reg != nullptr) *out_reg = sr;
    if (out_mode != nullptr) *out_mode = src.mode;
    if (out_eff_off != nullptr) *out_eff_off = disp;
    if (out_uses_t5 != nullptr) *out_uses_t5 = false;
    return true;
  }
  if (has_t5_base && MatchBaseDispMemForReg(dst, kMipsTemp2Regno, &disp)) {
    const int64_t eff_off = t5_base_off + disp;
    if (eff_off < 0 || (frame_size > 0 && eff_off >= frame_size)) {
      return false;
    }
    if (out_reg != nullptr) *out_reg = sr;
    if (out_mode != nullptr) *out_mode = src.mode;
    if (out_eff_off != nullptr) *out_eff_off = eff_off;
    if (out_uses_t5 != nullptr) *out_uses_t5 = true;
    return true;
  }
  return false;
}

bool MatchEpilogueCalleeRestore(const RtlExpr& pat, bool allow_t5, bool* out_used_t5) {
  if (pat.op != RtlOp::kSet || pat.children.size() != 2) {
    return false;
  }
  const RtlExpr& dst = pat.SetDest();
  const RtlExpr& src = pat.SetSrc();
  if (dst.op != RtlOp::kReg || !IsCalleeSavedPrologueReg(dst.RegNo()) || src.op != RtlOp::kMem ||
      src.children.empty()) {
    return false;
  }
  int64_t disp = 0;
  if (MatchBaseDispMemForReg(src, kMipsStackPointerRegno, &disp)) {
    if (out_used_t5 != nullptr) *out_used_t5 = false;
    return true;
  }
  if (allow_t5 && MatchBaseDispMemForReg(src, kMipsTemp2Regno, &disp)) {
    if (out_used_t5 != nullptr) *out_used_t5 = true;
    return true;
  }
  return false;
}

bool PatternWritesHardRegDirect(const RtlExpr& pat, int target_reg) {
  bool written = false;
  auto check = [&](const RtlExpr& elem) {
    if ((elem.op == RtlOp::kSet || elem.op == RtlOp::kClobber) && !elem.children.empty()) {
      const RtlExpr* cur = &elem.children[0];
      if (cur->op == RtlOp::kMem) {
        return;
      }
      while ((cur->op == RtlOp::kSubreg || cur->op == RtlOp::kStrictLowPart ||
              cur->op == RtlOp::kZeroExtract || cur->op == RtlOp::kSignExtract) &&
             !cur->children.empty()) {
        cur = &cur->children[0];
      }
      if (cur->op == RtlOp::kReg && cur->RegNo() == target_reg) {
        written = true;
      }
    }
  };
  if (pat.op == RtlOp::kParallel) {
    for (const RtlExpr& ch : pat.children) {
      check(ch);
    }
  } else {
    check(pat);
  }
  return written;
}

bool IsProloguePrefixPattern(const RtlExpr& pat) {
  if (IsPrologueSpDecrementPattern(pat) || IsPrologueFpSetup(pat)) {
    return true;
  }
  if (pat.op != RtlOp::kSet || pat.children.size() != 2) {
    return false;
  }
  const RtlExpr& dst = pat.SetDest();
  const RtlExpr& src = pat.SetSrc();
  if (dst.op == RtlOp::kMem && !dst.children.empty() && src.op == RtlOp::kReg &&
      IsCalleeSavedPrologueReg(src.RegNo())) {
    const RtlExpr& addr = dst.children[0];
    return (addr.op == RtlOp::kReg && addr.RegNo() == kMipsStackPointerRegno) ||
           (addr.op == RtlOp::kPlus && addr.children.size() == 2 &&
            addr.children[0].op == RtlOp::kReg &&
            addr.children[0].RegNo() == kMipsStackPointerRegno &&
            addr.children[1].op == RtlOp::kConstInt);
  }
  return false;
}

bool IsEpilogueSuffixPattern(const RtlExpr& pat) {
  if (pat.op != RtlOp::kSet || pat.children.size() != 2) {
    return false;
  }
  const RtlExpr& dst = pat.SetDest();
  const RtlExpr& src = pat.SetSrc();
  if (dst.op == RtlOp::kReg && dst.RegNo() == kMipsStackPointerRegno) {
    if (src.op == RtlOp::kReg && src.RegNo() == kMipsFramePointerRegno) {
      return true;
    }
    if (src.op == RtlOp::kPlus && src.children.size() == 2 && src.children[0].op == RtlOp::kReg &&
        src.children[0].RegNo() == kMipsStackPointerRegno &&
        src.children[1].op == RtlOp::kConstInt) {
      return true;
    }
  }
  if (dst.op == RtlOp::kReg && src.op == RtlOp::kMem && !src.children.empty() &&
      IsCalleeSavedPrologueReg(dst.RegNo())) {
    const RtlExpr& addr = src.children[0];
    return (addr.op == RtlOp::kReg && addr.RegNo() == kMipsStackPointerRegno) ||
           (addr.op == RtlOp::kPlus && addr.children.size() == 2 &&
            addr.children[0].op == RtlOp::kReg &&
            addr.children[0].RegNo() == kMipsStackPointerRegno &&
            addr.children[1].op == RtlOp::kConstInt);
  }
  return false;
}

bool MatchPrologueStructArgShiftPrefixInsn(const Insn& insn, int* out_regno) {
  if (insn.kind != Insn::Kind::kInsn) {
    return false;
  }
  for (const RtlRegNote& n : insn.pn.reg_notes) {
    if (n.kind != RtlMachineMode::kRegDead && n.kind != RtlMachineMode::kRegUnused) {
      return false;
    }
  }
  const RtlExpr& pat = insn.pn.pattern;
  if (pat.op != RtlOp::kSet || pat.children.size() != 2) {
    return false;
  }
  const RtlExpr& dst = pat.SetDest();
  const RtlExpr& src = pat.SetSrc();
  if (dst.op != RtlOp::kReg || dst.mode != RtlMachineMode::kSi || dst.flags.volatil ||
      dst.flags.in_struct || dst.flags.integrated) {
    return false;
  }
  const int r = dst.RegNo();
  if (r < kMipsArgRegFirst || r > kMipsArgRegLast) {
    return false;
  }
  if (src.op != RtlOp::kAshiftrt || src.mode != RtlMachineMode::kSi || src.children.size() != 2 ||
      src.children[0].op != RtlOp::kReg || src.children[0].mode != RtlMachineMode::kSi ||
      src.children[0].RegNo() != r || src.children[0].flags.volatil ||
      src.children[0].flags.in_struct || src.children[0].flags.integrated ||
      src.children[1].op != RtlOp::kConstInt) {
    return false;
  }
  const int64_t sh = src.children[1].int_val;
  if (sh != 8 && sh != 16 && sh != 24) {
    return false;
  }
  *out_regno = r;
  return true;
}

bool MatchPrologueVariadicArgStorePrefixInsn(const Insn& insn, int* out_regno) {
  if (insn.kind != Insn::Kind::kInsn) {
    return false;
  }
  for (const RtlRegNote& n : insn.pn.reg_notes) {
    if (n.kind != RtlMachineMode::kRegDead && n.kind != RtlMachineMode::kRegUnused) {
      return false;
    }
  }
  const RtlExpr& pat = insn.pn.pattern;
  if (pat.op != RtlOp::kSet || pat.children.size() != 2) {
    return false;
  }
  const RtlExpr& dst = pat.SetDest();
  const RtlExpr& src = pat.SetSrc();
  if (dst.op != RtlOp::kMem || dst.children.size() != 1 || dst.flags.volatil ||
      dst.flags.in_struct || src.op != RtlOp::kReg || src.flags.volatil || src.flags.in_struct ||
      dst.mode != src.mode ||
      (dst.mode != RtlMachineMode::kSi && dst.mode != RtlMachineMode::kDi)) {
    return false;
  }
  const int r = src.RegNo();
  if (r < kMipsArgRegFirst || r > kMipsArgRegLast) {
    return false;
  }
  const int word_bytes = (dst.mode == RtlMachineMode::kDi) ? 8 : 4;
  const int64_t expected_offset = static_cast<int64_t>(r - kMipsArgRegFirst) * word_bytes;
  const RtlExpr& addr = dst.children[0];
  if (expected_offset == 0) {
    if (addr.op != RtlOp::kReg || addr.RegNo() != kMipsStackPointerRegno) {
      return false;
    }
  } else {
    if (addr.op != RtlOp::kPlus || addr.children.size() != 2 ||
        addr.children[0].op != RtlOp::kReg || addr.children[0].RegNo() != kMipsStackPointerRegno ||
        addr.children[1].op != RtlOp::kConstInt || addr.children[1].int_val != expected_offset) {
      return false;
    }
  }
  *out_regno = r;
  return true;
}

bool MatchLargeTempConstLoadAt(absl::Span<const Insn> block, int pos, int limit, int regno,
                               int64_t min_val, int64_t* out_val, int* out_len) {
  if (pos < 0 || pos >= limit) {
    return false;
  }
  const Insn& insn = block[static_cast<size_t>(pos)];
  if (insn.kind != Insn::Kind::kInsn || !HasNoEquivOrEqualNotes(insn)) {
    return false;
  }
  int64_t v = 0;
  if (!MatchTempConstSingleInsn(insn.pn.pattern, regno, &v)) {
    return false;
  }
  if (pos + 1 < limit) {
    const Insn& next = block[static_cast<size_t>(pos + 1)];
    int64_t lo = 0;
    const uint32_t hi_u32 = static_cast<uint32_t>(v);
    if (next.kind == Insn::Kind::kInsn && HasNoEquivOrEqualNotes(next) &&
        (hi_u32 & 0x0000ffffu) == 0u && hi_u32 != 0u &&
        MatchTempRegIorLo(next.pn.pattern, regno, &lo)) {
      const int64_t combined = static_cast<int32_t>(hi_u32 | static_cast<uint32_t>(lo));
      if (combined >= min_val) {
        *out_val = combined;
        *out_len = 2;
        return true;
      }
    }
  }
  if (v >= min_val) {
    *out_val = v;
    *out_len = 1;
    return true;
  }
  return false;
}

bool MatchLargeTempConstLoadEndingAt(absl::Span<const Insn> block, int end_idx, int min_idx,
                                     int regno, int64_t min_val, int64_t* out_val, int* out_len) {
  if (end_idx < min_idx || end_idx >= static_cast<int>(block.size())) {
    return false;
  }
  const Insn& last = block[static_cast<size_t>(end_idx)];
  if (last.kind != Insn::Kind::kInsn || !HasNoEquivOrEqualNotes(last)) {
    return false;
  }
  int64_t lo = 0;
  if (end_idx - 1 >= min_idx && MatchTempRegIorLo(last.pn.pattern, regno, &lo)) {
    const Insn& prev = block[static_cast<size_t>(end_idx - 1)];
    int64_t hi = 0;
    if (prev.kind == Insn::Kind::kInsn && HasNoEquivOrEqualNotes(prev) &&
        MatchTempConstSingleInsn(prev.pn.pattern, regno, &hi)) {
      const uint32_t hi_u32 = static_cast<uint32_t>(hi);
      if ((hi_u32 & 0x0000ffffu) == 0u && hi_u32 != 0u) {
        const int64_t combined = static_cast<int32_t>(hi_u32 | static_cast<uint32_t>(lo));
        if (combined >= min_val) {
          *out_val = combined;
          *out_len = 2;
          return true;
        }
      }
    }
    return false;
  }
  int64_t v = 0;
  if (MatchTempConstSingleInsn(last.pn.pattern, regno, &v) && v >= min_val) {
    *out_val = v;
    *out_len = 1;
    return true;
  }
  return false;
}

bool HasDownstreamLargeSpDec(absl::Span<const Insn> block, int start, int limit) {
  for (int k = start; k < limit; ++k) {
    const Insn& ki = block[static_cast<size_t>(k)];
    if (ki.kind == Insn::Kind::kCall || ki.kind == Insn::Kind::kJump) {
      return false;
    }
    if (ki.kind == Insn::Kind::kInsn && HasNoEquivOrEqualNotes(ki)) {
      if (IsLargePrologueSpDecrement(ki.pn.pattern)) {
        return true;
      }
      int64_t lo = 0;
      if (MatchTempRegIorLo(ki.pn.pattern, kMipsTemp1Regno, &lo)) {
        continue;
      }
    }
    if (PatternWritesHardRegDirect(ki.pn.pattern, kMipsTemp1Regno) ||
        PatternWritesHardRegDirect(ki.pn.pattern, kMipsStackPointerRegno)) {
      return false;
    }
  }
  return false;
}

bool HasDownstreamT5CalleeSaveStore(absl::Span<const Insn> block, int start, int limit,
                                    int64_t t5_base_off, int64_t frame_size) {
  for (int k = start; k < limit; ++k) {
    const Insn& ki = block[static_cast<size_t>(k)];
    if (ki.kind == Insn::Kind::kCall || ki.kind == Insn::Kind::kJump) {
      return false;
    }
    bool uses_t5 = false;
    if (ki.kind == Insn::Kind::kInsn && HasNoEquivOrEqualNotes(ki) &&
        MatchPrologueCalleeSaveStore(ki.pn.pattern, /*has_t5_base=*/true, t5_base_off, frame_size,
                                     /*out_reg=*/nullptr, /*out_mode=*/nullptr,
                                     /*out_eff_off=*/nullptr, &uses_t5) &&
        uses_t5) {
      return true;
    }
    if (PatternWritesHardRegDirect(ki.pn.pattern, kMipsTemp2Regno) ||
        PatternWritesHardRegDirect(ki.pn.pattern, kMipsStackPointerRegno)) {
      return false;
    }
  }
  return false;
}

void CollectHardRegReadSpans(const RtlExpr& x, const MachineModel& mm,
                             absl::btree_set<int>* reads) {
  if (x.op == RtlOp::kReg) {
    if (!x.IsArgPointerReg() && x.RegNo() >= 0 && x.RegNo() < kMipsFirstPseudoRegister) {
      const int nr = std::max(1, mm.HardRegNRegs(x.RegNo(), x.mode));
      for (int k = 0; k < nr; ++k) {
        reads->insert(x.RegNo() + k);
      }
    }
    return;
  }
  if (x.op == RtlOp::kSet && x.children.size() == 2) {
    const RtlExpr& dst = x.SetDest();
    if (dst.op == RtlOp::kMem && !dst.children.empty()) {
      CollectHardRegReadSpans(dst.children[0], mm, reads);
    } else if (dst.op == RtlOp::kStrictLowPart ||
               (dst.op == RtlOp::kSubreg && !IsWholeRegisterSubregDest(dst)) ||
               dst.op == RtlOp::kZeroExtract || dst.op == RtlOp::kSignExtract) {
      CollectHardRegReadSpans(dst, mm, reads);
    }
    CollectHardRegReadSpans(x.SetSrc(), mm, reads);
    return;
  }
  if (x.op == RtlOp::kClobber) {
    return;
  }
  for (const RtlExpr& ch : x.children) {
    CollectHardRegReadSpans(ch, mm, reads);
  }
}

void CollectHardRegDefSpans(const RtlExpr& x, const MachineModel& mm,
                            absl::btree_set<int>* full_defs, absl::btree_set<int>* partial_defs) {
  auto insert_span = [&](const RtlExpr& reg, absl::btree_set<int>* dst) {
    if (!reg.IsArgPointerReg() && reg.RegNo() >= 0 && reg.RegNo() < kMipsFirstPseudoRegister) {
      const int nr = std::max(1, mm.HardRegNRegs(reg.RegNo(), reg.mode));
      for (int k = 0; k < nr; ++k) {
        dst->insert(reg.RegNo() + k);
      }
    }
  };
  if (x.op == RtlOp::kSet || x.op == RtlOp::kClobber) {
    if (x.children.empty()) {
      return;
    }
    const RtlExpr& dst = x.children[0];
    if (dst.op == RtlOp::kReg) {
      insert_span(dst, full_defs);
    } else if (IsWholeRegisterSubregDest(dst)) {
      insert_span(dst.children[0], full_defs);
    } else if (dst.op == RtlOp::kSubreg || dst.op == RtlOp::kStrictLowPart ||
               dst.op == RtlOp::kZeroExtract || dst.op == RtlOp::kSignExtract) {
      const RtlExpr* inner = &dst;
      while ((inner->op == RtlOp::kSubreg || inner->op == RtlOp::kStrictLowPart ||
              inner->op == RtlOp::kZeroExtract || inner->op == RtlOp::kSignExtract) &&
             !inner->children.empty()) {
        inner = &inner->children[0];
      }
      if (inner->op == RtlOp::kReg) {
        insert_span(*inner, partial_defs);
      }
    }
    return;
  }
  if (x.op == RtlOp::kParallel) {
    for (const RtlExpr& ch : x.children) {
      CollectHardRegDefSpans(ch, mm, full_defs, partial_defs);
    }
  }
}

// Returns true iff hard register `[regno, regno + HardRegNRegs(regno, mode))`
// holds no live value after `block[cons_idx]`.
bool IsRegDeadAfterInsn(absl::Span<const Insn> block, int cons_idx, int regno, RtlMachineMode mode,
                        const MachineModel& mm, const absl::btree_set<int>& live_at_end_s2) {
  const int nregs = std::max(1, mm.HardRegNRegs(regno, mode));
  absl::btree_set<int> remaining;
  for (int o = 0; o < nregs; ++o) {
    remaining.insert(regno + o);
  }
  {
    absl::btree_set<int> fdefs;
    absl::btree_set<int> pdefs;
    CollectHardRegDefSpans(block[static_cast<size_t>(cons_idx)].pn.pattern, mm, &fdefs, &pdefs);
    for (int r : fdefs) {
      remaining.erase(r);
    }
    if (remaining.empty()) {
      return true;
    }
  }
  for (size_t k = static_cast<size_t>(cons_idx) + 1; k < block.size(); ++k) {
    const Insn& insn = block[k];
    absl::btree_set<int> reads;
    CollectHardRegReadSpans(insn.pn.pattern, mm, &reads);
    if (insn.kind == Insn::Kind::kCall) {
      for (const RtlExpr& fu : insn.pn.call_fusage) {
        CollectHardRegReadSpans(fu, mm, &reads);
      }
    }
    for (int r : remaining) {
      if (reads.contains(r)) {
        return false;
      }
    }
    absl::btree_set<int> fdefs;
    absl::btree_set<int> pdefs;
    CollectHardRegDefSpans(insn.pn.pattern, mm, &fdefs, &pdefs);
    for (int r : fdefs) {
      remaining.erase(r);
    }
    if (insn.kind == Insn::Kind::kCall) {
      for (auto it = remaining.begin(); it != remaining.end();) {
        if (mm.CallUsed(*it)) {
          it = remaining.erase(it);
        } else {
          ++it;
        }
      }
    }
    if (remaining.empty()) {
      return true;
    }
  }
  for (int r : remaining) {
    if (live_at_end_s2.contains(r)) {
      return false;
    }
  }
  return true;
}

enum class PreReloadStackBase {
  kOther,
  kSp,
  kFp,
  kArgp,
};

PreReloadStackBase ClassifyPreReloadStackBase(const RtlExpr& mem,
                                              const PostReloadStackBounds& bounds) {
  if (!bounds.valid || mem.op != RtlOp::kMem || mem.children.empty()) {
    return PreReloadStackBase::kOther;
  }
  const RtlExpr& a = mem.children[0];
  int base_reg = -1;
  int64_t off = 0;
  if (a.op == RtlOp::kReg) {
    base_reg = a.RegNo();
  } else if (a.op == RtlOp::kPlus && a.children.size() == 2 && a.children[0].op == RtlOp::kReg &&
             a.children[1].op == RtlOp::kConstInt) {
    base_reg = a.children[0].RegNo();
    off = a.children[1].int_val;
  } else {
    return PreReloadStackBase::kOther;
  }
  if (!bounds.frame_pointer_needed) {
    if (base_reg != kMipsStackPointerRegno) {
      return PreReloadStackBase::kOther;
    }
    if (bounds.frame_size > 0) {
      if (off >= bounds.frame_size) {
        return PreReloadStackBase::kArgp;
      }
      if (off >= bounds.starting_frame_offset) {
        return PreReloadStackBase::kFp;
      }
      return PreReloadStackBase::kSp;
    }
    return (off >= 0) ? PreReloadStackBase::kArgp : PreReloadStackBase::kSp;
  }
  if (base_reg == kMipsFramePointerRegno) {
    return (off >= bounds.frame_size) ? PreReloadStackBase::kArgp : PreReloadStackBase::kFp;
  }
  if (base_reg == kMipsStackPointerRegno) {
    return PreReloadStackBase::kSp;
  }
  return PreReloadStackBase::kOther;
}

// Mirrors `local-alloc.c:547` + `sched.c:636-669, 817-840` (`true_dependence`)
// on post-reload `$sp`/`$fp`-addressed `MEM`s whose pre-reload bases differed
// (`$sp` vs `$fp` vs `argp`) before `reload1.c:eliminate_regs` (`mips.h:1649, 1756`).
bool PreReloadDistinctStackBasesConflict(const RtlExpr& write_mem, const RtlExpr& read_mem,
                                         const PostReloadStackBounds& bounds) {
  if (read_mem.flags.unchanging && !write_mem.flags.unchanging) {
    return false;
  }
  const PreReloadStackBase wb = ClassifyPreReloadStackBase(write_mem, bounds);
  const PreReloadStackBase rb = ClassifyPreReloadStackBase(read_mem, bounds);
  if (wb == PreReloadStackBase::kOther || rb == PreReloadStackBase::kOther || wb == rb) {
    return false;
  }
  const bool w_varies = (wb == PreReloadStackBase::kSp);
  const bool r_varies = (rb == PreReloadStackBase::kSp);
  if (write_mem.flags.in_struct && w_varies && write_mem.mode != RtlMachineMode::kQi &&
      !read_mem.flags.in_struct && !r_varies) {
    return false;
  }
  if (read_mem.flags.in_struct && r_varies && read_mem.mode != RtlMachineMode::kQi &&
      !write_mem.flags.in_struct && !w_varies) {
    return false;
  }
  return true;
}

void InsertModeByteOffsets(int64_t off, RtlMachineMode mode, absl::btree_set<int64_t>* dst) {
  const int sz = ModeByteSize(mode);
  if (sz > 0 && sz <= 8) {
    for (int d = 0; d < sz; ++d) {
      dst->insert(off + d);
    }
  } else {
    dst->insert(off);
  }
}

absl::btree_set<int64_t> CollectStrictReloadOnlySlotOffsets(
    absl::Span<const Insn> seq, const PostReloadStackBounds& stack_bounds) {
  absl::btree_set<int64_t> strict_slots = stack_bounds.caller_save_slot_offsets;
  absl::btree_set<int64_t> reg_equiv_offsets;
  for (const Insn& insn : seq) {
    for (const RtlRegNote& note : insn.pn.reg_notes) {
      if (note.kind == RtlMachineMode::kRegEquiv && note.datum.op == RtlOp::kMem &&
          !note.datum.children.empty()) {
        int64_t eq_off = 0;
        if (TryExtractPlainStackSlotOffset(note.datum.children[0], &eq_off)) {
          InsertModeByteOffsets(eq_off, note.datum.mode, &reg_equiv_offsets);
        }
      }
    }
  }
  for (const Insn& insn : seq) {
    const RtlExpr& pat = insn.pn.pattern;
    if (pat.op == RtlOp::kClobber && pat.children.size() == 1 &&
        pat.children[0].op == RtlOp::kMem && !pat.children[0].children.empty()) {
      const bool has_libcall =
          std::any_of(insn.pn.reg_notes.begin(), insn.pn.reg_notes.end(),
                      [](const RtlRegNote& n) { return n.kind == RtlMachineMode::kRegLibcall; });
      int64_t off = 0;
      if (has_libcall && TryExtractPlainStackSlotOffset(pat.children[0].children[0], &off)) {
        InsertModeByteOffsets(off, pat.children[0].mode, &strict_slots);
      }
    } else if (pat.op == RtlOp::kUse && pat.children.size() == 1 &&
               pat.children[0].op == RtlOp::kMem && !pat.children[0].children.empty()) {
      int64_t off = 0;
      if (TryExtractPlainStackSlotOffset(pat.children[0].children[0], &off) &&
          (!stack_bounds.valid || off < stack_bounds.frame_size)) {
        const int sz = ModeByteSize(pat.children[0].mode);
        const int span = (sz > 0 && sz <= 8) ? sz : 1;
        bool overlaps_equiv = false;
        for (int d = 0; d < span; ++d) {
          if (reg_equiv_offsets.contains(off + d)) {
            overlaps_equiv = true;
            break;
          }
        }
        if (!overlaps_equiv) {
          InsertModeByteOffsets(off, pat.children[0].mode, &strict_slots);
        }
      }
    }
  }
  return strict_slots;
}

absl::btree_set<int64_t> CollectProvenReloadOnlySlotOffsets(
    absl::Span<const Insn> seq, const PostReloadStackBounds& stack_bounds) {
  absl::btree_set<int64_t> reload_only_slot_offsets =
      CollectStrictReloadOnlySlotOffsets(seq, stack_bounds);
  for (const Insn& insn : seq) {
    for (const RtlRegNote& note : insn.pn.reg_notes) {
      if (note.kind == RtlMachineMode::kRegDead && note.datum.op == RtlOp::kMem &&
          !note.datum.children.empty()) {
        int64_t off = 0;
        if (TryExtractPlainStackSlotOffset(note.datum.children[0], &off)) {
          InsertModeByteOffsets(off, note.datum.mode, &reload_only_slot_offsets);
        }
      }
    }
  }
  return reload_only_slot_offsets;
}

bool IsReloadOnlyInputLoadMove(const Insn& insn, const PostReloadStackBounds& stack_bounds,
                               const absl::btree_set<int64_t>& proven_reload_only_slots) {
  if (!insn.pn.reg_notes.empty()) {
    return false;
  }
  const auto acc = TryParsePlainStackSlotMove(insn, stack_bounds.frame_pointer_needed);
  if (!acc.has_value() || acc->is_store) {
    return false;
  }
  const int64_t off = acc->key.offset;
  if (proven_reload_only_slots.contains(off)) {
    return true;
  }
  if (!stack_bounds.valid || !stack_bounds.has_stack_slot_access_info) {
    return false;
  }
  const int64_t min_spill_off =
      std::max(stack_bounds.starting_frame_offset, stack_bounds.min_valid_reload_spill_offset);
  const int64_t upper = (stack_bounds.callee_saved_area_offset >= 0)
                            ? stack_bounds.callee_saved_area_offset
                            : stack_bounds.frame_size;
  const int sz = ModeByteSize(acc->key.mode);
  return off >= min_spill_off && off < upper && sz > 0 && sz <= 8 &&
         ((off - stack_bounds.starting_frame_offset) % 8) == (8 - sz) &&
         stack_bounds.stack_slot_store_offsets.contains(off) &&
         stack_bounds.stack_slot_load_offsets.contains(off);
}

RtlExpr UneliminateMemForRegEquivNoteIfNeeded(const RtlExpr& mem, const RtlExpr& init_pat,
                                              const PostReloadStackBounds& bounds) {
  if (!bounds.valid) {
    return mem;
  }
  const int elim_to_reg =
      bounds.frame_pointer_needed ? kMipsFramePointerRegno : kMipsStackPointerRegno;
  bool pat_triggers_elim = false;
  init_pat.Visit([&](const RtlExpr& node) {
    if (pat_triggers_elim) {
      return;
    }
    if (node.op == RtlOp::kReg &&
        (node.IsArgPointerReg() ||
         (!node.IsArgPointerReg() &&
          (node.RegNo() == elim_to_reg || node.RegNo() == kMipsFramePointerRegno)))) {
      pat_triggers_elim = true;
    }
  });
  if (pat_triggers_elim) {
    return mem;
  }
  return NormalizeMemForRegEquivMatchBounds(mem, bounds);
}

// Identifies intra-block `caller-save.c:248-340, 410-462, 575-630` save-area
// slot offsets (`s_reg == l_reg`, `CallUsed(s_reg)`, `saw_call`,
// `!redef_in_span`, no `(REG_DEAD (mem [sp/fp+off]))` spilled-pseudo note).
void CollectIntraBlockCallerSaveOffsets(absl::Span<const Insn> body_span, const MachineModel& mm,
                                        bool frame_pointer_needed,
                                        const absl::btree_set<int>& excluded_body_indices,
                                        absl::btree_set<int64_t>* caller_save_offsets) {
  const int n = static_cast<int>(body_span.size());
  absl::btree_set<int64_t> mem_reg_dead_slot_offsets;
  absl::btree_map<StackSlotKey, std::vector<std::pair<int, int>>> slot_stores;
  absl::btree_map<StackSlotKey, std::vector<std::pair<int, int>>> slot_loads;
  for (int i = 0; i < n; ++i) {
    if (excluded_body_indices.contains(i)) {
      continue;
    }
    const Insn& insn = body_span[static_cast<size_t>(i)];
    for (const RtlRegNote& note : insn.pn.reg_notes) {
      if (note.kind == RtlMachineMode::kRegDead && note.datum.op == RtlOp::kMem &&
          !note.datum.children.empty()) {
        int base = -1;
        int64_t off = 0;
        if (ParseStackBaseOffset(note.datum.children[0], &base, &off, frame_pointer_needed)) {
          mem_reg_dead_slot_offsets.insert(off);
        }
      }
    }
    if (auto acc = TryParsePlainStackSlotMove(insn, frame_pointer_needed); acc.has_value()) {
      if (acc->is_store) {
        slot_stores[acc->key].push_back({i, acc->regno});
      } else {
        slot_loads[acc->key].push_back({i, acc->regno});
      }
    }
  }
  for (const auto& [key, stores] : slot_stores) {
    if (mem_reg_dead_slot_offsets.contains(key.offset)) {
      continue;
    }
    const auto lit = slot_loads.find(key);
    if (lit == slot_loads.end()) {
      continue;
    }
    for (const auto& [s_idx, s_reg] : stores) {
      if (!mm.CallUsed(s_reg)) {
        continue;
      }
      for (const auto& [l_idx, l_reg] : lit->second) {
        if (s_idx >= l_idx || s_reg != l_reg) {
          continue;
        }
        bool saw_call = false;
        bool redef_in_span = false;
        bool slot_overwritten = false;
        for (int k = s_idx + 1; k < l_idx; ++k) {
          const Insn& mid = body_span[static_cast<size_t>(k)];
          if (mid.kind == Insn::Kind::kCall) {
            saw_call = true;
            continue;
          }
          if (auto mid_acc = TryParsePlainStackSlotMove(mid, frame_pointer_needed);
              mid_acc.has_value() && mid_acc->key.base_regno == key.base_regno &&
              mid_acc->key.offset == key.offset && mid_acc->key.mode == key.mode) {
            if (!mid_acc->is_store && mid_acc->regno == s_reg) {
              continue;
            }
            if (mid_acc->is_store) {
              slot_overwritten = true;
              break;
            }
          }
          absl::btree_set<int> mf;
          absl::btree_set<int> mp;
          CollectFullRegDefs(mid.pn.pattern, &mf, &mp);
          if (mf.contains(s_reg) || mp.contains(s_reg)) {
            redef_in_span = true;
            break;
          }
        }
        if (!slot_overwritten && saw_call && !redef_in_span) {
          caller_save_offsets->insert(key.offset);
          break;
        }
      }
    }
  }
}

// Mirrors `reload1.c:2352-2358` (`alter_reg` big-endian 8-byte spill slots) and
// `function.c:682-704` (`assign_stack_local`): finds the lowest 8-byte-aligned
// offset above all pre-reload local stack objects (structs, arrays, escaped
// addresses, and `REG_EQUIV` stack memories), excluding `caller-save.c` slots.
int64_t ComputeMinValidReloadSpillOffset(absl::Span<const Insn> post_reload_block,
                                         const PostReloadStackBounds& bounds,
                                         const MachineModel& mm, bool frame_pointer_needed) {
  if (!bounds.valid || bounds.frame_size <= bounds.starting_frame_offset) {
    return bounds.valid ? bounds.starting_frame_offset : 0;
  }
  const int64_t min_off = bounds.starting_frame_offset;
  const int64_t raw_max_off = (bounds.callee_saved_area_offset >= 0)
                                  ? std::min(bounds.frame_size, bounds.callee_saved_area_offset)
                                  : bounds.frame_size;
  const int64_t max_off =
      (raw_max_off > min_off) ? (min_off + 8 * ((raw_max_off - min_off) / 8)) : min_off;
  const int num_slots = static_cast<int>((max_off - min_off) / 8);
  if (num_slots <= 0) {
    return max_off;
  }
  absl::btree_set<int64_t> caller_save_offsets;
  const bool has_call =
      std::any_of(post_reload_block.begin(), post_reload_block.end(),
                  [](const Insn& insn) { return insn.kind == Insn::Kind::kCall; });
  if (has_call) {
    struct CallerSaveSlotInfo {
      bool ok = true;
      int regno = -1;
      bool saw_store = false;
      bool saw_load = false;
      bool saw_store_before_call = false;
      bool saw_load_after_call = false;
    };
    absl::btree_map<int64_t, CallerSaveSlotInfo> cs_info;
    bool seen_any_call = false;
    for (const Insn& insn : post_reload_block) {
      if (insn.kind == Insn::Kind::kCall) {
        seen_any_call = true;
        for (auto& [off, info] : cs_info) {
          if (info.saw_store) {
            info.saw_store_before_call = true;
          }
        }
        continue;
      }
      for (const RtlRegNote& note : insn.pn.reg_notes) {
        if ((note.kind == RtlMachineMode::kRegEquiv || note.kind == RtlMachineMode::kRegDead) &&
            note.datum.op == RtlOp::kMem && !note.datum.children.empty()) {
          int base = -1;
          int64_t off = 0;
          if (ParseStackBaseOffset(note.datum.children[0], &base, &off, frame_pointer_needed) &&
              off >= min_off && off < max_off) {
            cs_info[off].ok = false;
          }
        }
      }
      const RtlExpr& pat = insn.pn.pattern;
      if (pat.op == RtlOp::kSet && pat.children.size() == 2) {
        int base = -1;
        int64_t off = 0;
        if (pat.SetDest().op == RtlOp::kMem && !pat.SetDest().children.empty() &&
            !pat.SetDest().flags.volatil && !pat.SetDest().flags.in_struct &&
            !pat.SetDest().flags.unchanging && pat.SetSrc().op == RtlOp::kReg &&
            ParseStackBaseOffset(pat.SetDest().children[0], &base, &off, frame_pointer_needed) &&
            off >= min_off && off < max_off) {
          const int r = pat.SetSrc().RegNo();
          CallerSaveSlotInfo& info = cs_info[off];
          if (r >= 0 && r < kMipsFirstPseudoRegister && mm.CallUsed(r) &&
              (info.regno < 0 || info.regno == r)) {
            info.regno = r;
            info.saw_store = true;
          } else {
            info.ok = false;
          }
          continue;
        }
        if (pat.SetDest().op == RtlOp::kReg && pat.SetSrc().op == RtlOp::kMem &&
            !pat.SetSrc().children.empty() && !pat.SetSrc().flags.volatil &&
            !pat.SetSrc().flags.in_struct && !pat.SetSrc().flags.unchanging &&
            ParseStackBaseOffset(pat.SetSrc().children[0], &base, &off, frame_pointer_needed) &&
            off >= min_off && off < max_off) {
          const int r = pat.SetDest().RegNo();
          CallerSaveSlotInfo& info = cs_info[off];
          if (r >= 0 && r < kMipsFirstPseudoRegister && mm.CallUsed(r) &&
              (info.regno < 0 || info.regno == r)) {
            info.regno = r;
            info.saw_load = true;
            if (seen_any_call) {
              info.saw_load_after_call = true;
            }
          } else {
            info.ok = false;
          }
          continue;
        }
      }
      pat.Visit([&](const RtlExpr& node) {
        if (node.op == RtlOp::kMem && !node.children.empty()) {
          int base = -1;
          int64_t off = 0;
          if (ParseStackBaseOffset(node.children[0], &base, &off, frame_pointer_needed) &&
              off >= min_off && off < max_off) {
            cs_info[off].ok = false;
          }
        }
      });
    }
    for (const auto& [off, info] : cs_info) {
      if (info.ok && info.saw_store && info.saw_load && info.saw_store_before_call &&
          info.saw_load_after_call) {
        caller_save_offsets.insert(off);
      }
    }
  }
  struct SlotCheck {
    bool hard_invalidated = false;
    bool non_bigend_off = false;
    bool all_integral = true;
    absl::btree_set<std::pair<int64_t, RtlMachineMode>> accesses;
  };
  std::vector<SlotCheck> slots(static_cast<size_t>(num_slots));
  auto record_mem = [&](const RtlExpr& mem, bool force_invalidate, int blk_size_override = 0) {
    if (mem.op != RtlOp::kMem || mem.children.empty()) {
      return;
    }
    int base = -1;
    int64_t off = 0;
    const bool allow_fp_base = frame_pointer_needed || force_invalidate;
    if (!ParseStackBaseOffset(mem.children[0], &base, &off, allow_fp_base) || off < min_off ||
        off >= max_off) {
      return;
    }
    if (!force_invalidate && caller_save_offsets.contains(off)) {
      return;
    }
    const int sz = (mem.mode == RtlMachineMode::kBlk && blk_size_override > 0)
                       ? blk_size_override
                       : std::max(1, ModeByteSize(mem.mode));
    const int64_t rel_lo = off - min_off;
    const int64_t rel_hi = rel_lo + sz;
    const int first_s = static_cast<int>(rel_lo / 8);
    const int last_s = static_cast<int>(std::min<int64_t>(num_slots - 1, (rel_hi - 1) / 8));
    if (force_invalidate || mem.flags.volatil || mem.flags.in_struct ||
        mem.mode == RtlMachineMode::kBlk || sz > 8 || first_s != last_s) {
      for (int s = std::max(0, first_s); s <= last_s; ++s) {
        slots[static_cast<size_t>(s)].hard_invalidated = true;
      }
      return;
    }
    SlotCheck& sc = slots[static_cast<size_t>(first_s)];
    if (!IsIntegralSpillMode(mem.mode)) {
      sc.all_integral = false;
    }
    sc.accesses.insert({off, mem.mode});
  };
  auto record_escaped_stack_addr = [&](const RtlExpr& root) {
    auto walk = [&](auto& self, const RtlExpr& node, bool inside_mem_addr) -> void {
      if (node.op == RtlOp::kMem) {
        if (!node.children.empty()) {
          self(self, node.children[0], /*inside_mem_addr=*/true);
        }
        return;
      }
      if (!inside_mem_addr) {
        int base = -1;
        int64_t off = 0;
        if (ParseStackBaseOffset(node, &base, &off, frame_pointer_needed) && off >= min_off &&
            off < max_off) {
          const int s = static_cast<int>((off - min_off) / 8);
          if (s >= 0 && s < num_slots) {
            slots[static_cast<size_t>(s)].hard_invalidated = true;
          }
          return;
        }
      }
      for (const RtlExpr& ch : node.children) {
        self(self, ch, inside_mem_addr);
      }
    };
    if (root.op == RtlOp::kSet && root.children.size() == 2) {
      if (root.SetDest().op == RtlOp::kMem && !root.SetDest().children.empty()) {
        walk(walk, root.SetDest().children[0], /*inside_mem_addr=*/true);
      }
      walk(walk, root.SetSrc(), /*inside_mem_addr=*/false);
    } else {
      walk(walk, root, /*inside_mem_addr=*/false);
    }
  };
  for (const Insn& insn : post_reload_block) {
    int blk_bytes = 0;
    if (insn.pn.pattern.IsParallel()) {
      for (const RtlExpr& ch : insn.pn.pattern.children) {
        if (ch.op == RtlOp::kUse && ch.children.size() == 1 && ch.children[0].IsConstInt() &&
            ch.children[0].int_val > 0) {
          blk_bytes = static_cast<int>(ch.children[0].int_val);
          break;
        }
      }
    }
    insn.pn.pattern.Visit([&](const RtlExpr& node) {
      if (node.op == RtlOp::kMem) {
        record_mem(node, /*force_invalidate=*/false, blk_bytes);
      }
    });
    if (insn.kind != Insn::Kind::kCall) {
      record_escaped_stack_addr(insn.pn.pattern);
    }
    for (const RtlRegNote& note : insn.pn.reg_notes) {
      if (note.kind == RtlMachineMode::kRegEquiv && note.datum.op == RtlOp::kMem) {
        record_mem(note.datum, /*force_invalidate=*/true);
      }
    }
  }
  bool any_hard_invalidated = false;
  for (int s = 0; s < num_slots; ++s) {
    SlotCheck& sc = slots[static_cast<size_t>(s)];
    if (!sc.hard_invalidated && !sc.accesses.empty()) {
      int64_t wide_off = -1;
      int wide_sz = 0;
      RtlMachineMode wide_mode = RtlMachineMode::kVoid;
      for (const auto& [off, mode] : sc.accesses) {
        const int sz = std::max(1, ModeByteSize(mode));
        if (sz > wide_sz) {
          wide_sz = sz;
          wide_off = off;
          wide_mode = mode;
        }
      }
      const int64_t expected_wide = min_off + 8 * int64_t{s} + (8 - wide_sz);
      if (wide_off != expected_wide) {
        sc.non_bigend_off = true;
      }
      if (sc.accesses.size() > 1) {
        if (!sc.all_integral || wide_off != expected_wide) {
          sc.hard_invalidated = true;
        } else {
          for (const auto& [off, mode] : sc.accesses) {
            const int sz = std::max(1, ModeByteSize(mode));
            if ((off != wide_off || mode != wide_mode) &&
                !IsValidBigEndianReloadSubregOffset(wide_off, wide_sz, off, sz, mm.Target64Bit())) {
              sc.hard_invalidated = true;
              break;
            }
          }
        }
      }
    }
    if (sc.hard_invalidated) {
      any_hard_invalidated = true;
    }
  }
  int non_inv_begin = num_slots;
  while (non_inv_begin > 0) {
    const SlotCheck& sc = slots[static_cast<size_t>(non_inv_begin - 1)];
    if (sc.hard_invalidated || (any_hard_invalidated && sc.non_bigend_off)) {
      break;
    }
    --non_inv_begin;
  }
  return min_off + 8 * int64_t{non_inv_begin};
}

bool TryMatchEarlyclobberDiOutputReload(const Insn& prod, const Insn& mv, const MachineModel& mm,
                                        int* out_orig_hr, int* out_reload_hr) {
  const RtlExpr& mv_pat = mv.pn.pattern;
  if (mv.kind != Insn::Kind::kInsn || mv_pat.op != RtlOp::kSet || mv_pat.children.size() != 2 ||
      mv_pat.SetDest().op != RtlOp::kReg || mv_pat.SetSrc().op != RtlOp::kReg ||
      mv_pat.SetDest().mode != RtlMachineMode::kDi || mv_pat.SetSrc().mode != RtlMachineMode::kDi) {
    return false;
  }
  const int orig_hr = mv_pat.SetDest().RegNo();
  const int reload_hr = mv_pat.SetSrc().RegNo();
  if (orig_hr < 2 || orig_hr >= kMipsFpRegFirst - 1 || reload_hr < 2 ||
      reload_hr >= kMipsFpRegFirst - 1 || orig_hr == reload_hr || (orig_hr % 2) != 0 ||
      (reload_hr % 2) != 0) {
    return false;
  }
  const int nw = mm.HardRegNRegs(orig_hr, RtlMachineMode::kDi);
  if (nw != 2) {
    return false;
  }
  const RtlExpr& ppat = prod.pn.pattern;
  if (prod.kind != Insn::Kind::kInsn || ppat.op != RtlOp::kParallel || ppat.children.size() != 2 ||
      ppat.children[0].op != RtlOp::kSet || ppat.children[0].children.size() != 2 ||
      ppat.children[1].op != RtlOp::kClobber || ppat.children[1].children.size() != 1 ||
      ppat.children[0].SetDest().op != RtlOp::kReg || ppat.children[0].SetDest().flags.integrated ||
      ppat.children[0].SetDest().mode != RtlMachineMode::kDi ||
      ppat.children[0].SetDest().RegNo() != reload_hr ||
      ppat.children[1].children[0].op != RtlOp::kReg) {
    return false;
  }
  const int clob_hr = ppat.children[1].children[0].RegNo();
  if (clob_hr >= orig_hr && clob_hr < orig_hr + nw) {
    return false;
  }
  const RtlExpr& rhs = ppat.children[0].SetSrc();
  if (rhs.children.size() != 2) {
    return false;
  }
  auto expr_overlaps_orig = [&](const RtlExpr& e) {
    bool hit = false;
    e.Visit([&](const RtlExpr& node) {
      if (node.op == RtlOp::kReg && !node.IsArgPointerReg()) {
        const int nr = node.RegNo();
        if (nr >= 0 && nr < kMipsFirstPseudoRegister) {
          const int nnw = std::max(1, mm.HardRegNRegs(nr, node.mode));
          if (std::max(orig_hr, nr) < std::min(orig_hr + nw, nr + nnw)) {
            hit = true;
          }
        }
      }
    });
    return hit;
  };
  bool triggered = false;
  if (rhs.op == RtlOp::kPlus) {
    const bool lhs_is_orig = rhs.children[0].op == RtlOp::kReg &&
                             rhs.children[0].mode == RtlMachineMode::kDi &&
                             rhs.children[0].RegNo() == orig_hr;
    triggered = !lhs_is_orig && expr_overlaps_orig(rhs.children[1]);
  } else if ((rhs.op == RtlOp::kAshift || rhs.op == RtlOp::kAshiftrt ||
              rhs.op == RtlOp::kLshiftrt) &&
             rhs.children[1].op == RtlOp::kReg) {
    triggered = expr_overlaps_orig(rhs);
  }
  if (!triggered) {
    return false;
  }
  if (out_orig_hr != nullptr) {
    *out_orig_hr = orig_hr;
  }
  if (out_reload_hr != nullptr) {
    *out_reload_hr = reload_hr;
  }
  return true;
}

// Mirrors `global.c:1010-1014`, `local-alloc.c:2148`, and `reload1.c:5227-5238,
// 6102-6130, 6155-6493`: records same-bank hard-reg copy pairs from `(set d s)`
// into `cfg_copy_pairs`, excluding post-`global_alloc` earlyclobber `DImode`
// output-reload copies and clobber-forced reload-override input copies.
void RecordCfgCopyPairsForRegMove(absl::Span<const Insn> sched_block, int i, int prologue_end,
                                  int epilogue_begin, const absl::btree_set<int>& live_out_regs,
                                  const MachineModel& mm,
                                  absl::btree_set<std::pair<int, int>>* cfg_copy_pairs) {
  const Insn& body_insn = sched_block[static_cast<size_t>(i)];
  const RtlExpr& pat = body_insn.pn.pattern;
  if (pat.op != RtlOp::kSet || pat.children.size() != 2 || pat.SetDest().op != RtlOp::kReg ||
      pat.SetSrc().op != RtlOp::kReg) {
    return;
  }
  const int d = pat.SetDest().RegNo();
  const int s = pat.SetSrc().RegNo();
  const bool same_bank =
      (d < kMipsFpRegFirst && s < kMipsFpRegFirst) ||
      (d >= kMipsFpRegFirst && d <= kMipsFpRegLast && s >= kMipsFpRegFirst && s <= kMipsFpRegLast);
  if (!same_bank || d < 0 || d >= kMipsFirstPseudoRegister || s < 0 ||
      s >= kMipsFirstPseudoRegister || d == s) {
    return;
  }
  if (pat.SetDest().mode == RtlMachineMode::kDi && !mm.Target64Bit()) {
    for (int p = i - 1; p >= prologue_end; --p) {
      const Insn& prev_insn = sched_block[static_cast<size_t>(p)];
      if (prev_insn.kind == Insn::Kind::kCall || prev_insn.kind == Insn::Kind::kJump) {
        break;
      }
      int orig_hr = -1;
      int reload_hr = -1;
      if (TryMatchEarlyclobberDiOutputReload(prev_insn, body_insn, mm, &orig_hr, &reload_hr) &&
          orig_hr == d && reload_hr == s) {
        return;
      }
      absl::btree_set<int> pfdefs;
      absl::btree_set<int> ppdefs;
      CollectFullRegDefs(prev_insn.pn.pattern, &pfdefs, &ppdefs);
      if (pfdefs.contains(s) || ppdefs.contains(s) || pfdefs.contains(s + 1) ||
          ppdefs.contains(s + 1)) {
        break;
      }
    }
  }
  if (!HasRegDeadNoteCovering(body_insn.pn.reg_notes, s, mm)) {
    const int dn_ov = std::max(1, mm.HardRegNRegs(d, pat.SetDest().mode));
    const int sn_ov = std::max(1, mm.HardRegNRegs(s, pat.SetSrc().mode));
    for (int q = i + 1; q < epilogue_begin; ++q) {
      const Insn& q_insn = sched_block[static_cast<size_t>(q)];
      if (q_insn.kind == Insn::Kind::kCall || q_insn.kind == Insn::Kind::kJump) {
        break;
      }
      absl::btree_set<int> q_fdefs;
      absl::btree_set<int> q_pdefs;
      CollectFullRegDefs(q_insn.pn.pattern, &q_fdefs, &q_pdefs);
      const bool reads_d = InsnReadsHardRegSpan(q_insn, d, dn_ov, mm);
      bool defs_d = false;
      for (int kd = 0; kd < dn_ov; ++kd) {
        if (q_fdefs.contains(d + kd) || q_pdefs.contains(d + kd)) {
          defs_d = true;
        }
      }
      bool defs_s = false;
      for (int ks = 0; ks < sn_ov; ++ks) {
        if (q_fdefs.contains(s + ks) || q_pdefs.contains(s + ks)) {
          defs_s = true;
        }
      }
      if (reads_d) {
        if (defs_s && !defs_d && !HasRegDeadNoteCovering(q_insn.pn.reg_notes, d, mm)) {
          absl::btree_set<int> live_d;
          for (int kd = 0; kd < dn_ov; ++kd) {
            live_d.insert(d + kd);
          }
          auto insn_reads_any = [&](const Insn& ri) {
            for (int dr : live_d) {
              if (PatternReadsHardRegSpan(ri.pn.pattern, dr, 1, mm)) {
                return true;
              }
              for (const RtlExpr& fu : ri.pn.call_fusage) {
                if (PatternReadsHardRegSpan(fu, dr, 1, mm)) {
                  return true;
                }
              }
            }
            return false;
          };
          bool d_dies_after_q = true;
          for (int r = q + 1; r < static_cast<int>(sched_block.size()) && !live_d.empty(); ++r) {
            const Insn& ri = sched_block[static_cast<size_t>(r)];
            if (insn_reads_any(ri)) {
              d_dies_after_q = false;
              break;
            }
            auto erase_defs = [&](const RtlExpr& e) {
              if ((e.op == RtlOp::kSet || e.op == RtlOp::kClobber) && !e.children.empty() &&
                  e.children[0].op == RtlOp::kReg) {
                const int wr = e.children[0].RegNo();
                const int wnr = std::max(1, mm.HardRegNRegs(wr, e.children[0].mode));
                for (int kw = 0; kw < wnr; ++kw) {
                  live_d.erase(wr + kw);
                }
              }
            };
            if (ri.pn.pattern.op == RtlOp::kParallel) {
              for (const RtlExpr& ch : ri.pn.pattern.children) {
                erase_defs(ch);
              }
            } else {
              erase_defs(ri.pn.pattern);
            }
            if (ri.kind == Insn::Kind::kCall) {
              for (auto it = live_d.begin(); it != live_d.end();) {
                it = mm.CallUsed(*it) ? live_d.erase(it) : std::next(it);
              }
            }
          }
          if (d_dies_after_q && std::none_of(live_d.begin(), live_d.end(),
                                             [&](int dr) { return live_out_regs.contains(dr); })) {
            return;
          }
        }
        break;
      }
      if (defs_d || defs_s) {
        break;
      }
    }
  }
  const int dn = mm.HardRegNRegs(d, pat.SetDest().mode);
  const int sn = mm.HardRegNRegs(s, pat.SetSrc().mode);
  for (int kd = 0; kd < dn; ++kd) {
    for (int ks = 0; ks < sn; ++ks) {
      const int rd = d + kd;
      const int rs = s + ks;
      if (rd != rs) {
        cfg_copy_pairs->insert({std::min(rd, rs), std::max(rd, rs)});
      }
    }
  }
}

struct HardRegLivenessSummary {
  absl::btree_set<int> live_at_entry;
  absl::btree_set<std::pair<int, int>> interferences;
  absl::btree_set<int> call_crossing_regs;
  absl::btree_map<int, bool> mem_equiv_valid;
};

HardRegLivenessSummary ComputeHardRegLivenessSummary(
    absl::Span<const Insn> seq, absl::Span<const int> orig_ids,
    const absl::btree_set<int>& live_at_end, const RegFacts& facts_s2, const MachineModel& mm,
    const PostReloadStackBounds& stack_bounds,
    const absl::btree_set<int>& excluded_prologue_orig_ids,
    bool track_spilled_output_reload = false) {
  HardRegLivenessSummary out;
  const int n = static_cast<int>(seq.size());
  std::vector<absl::btree_set<int>> reads(static_cast<size_t>(n));
  std::vector<absl::btree_set<int>> full_defs(static_cast<size_t>(n));
  std::vector<absl::btree_set<int>> partial_defs(static_cast<size_t>(n));
  std::vector<bool> is_call(static_cast<size_t>(n), false);
  for (int i = 0; i < n; ++i) {
    is_call[static_cast<size_t>(i)] = (seq[static_cast<size_t>(i)].kind == Insn::Kind::kCall);
    CollectHardRegReadSpans(seq[static_cast<size_t>(i)].pn.pattern, mm,
                            &reads[static_cast<size_t>(i)]);
    for (const RtlExpr& fu : seq[static_cast<size_t>(i)].pn.call_fusage) {
      CollectHardRegReadSpans(fu, mm, &reads[static_cast<size_t>(i)]);
    }
    CollectHardRegDefSpans(seq[static_cast<size_t>(i)].pn.pattern, mm,
                           &full_defs[static_cast<size_t>(i)],
                           &partial_defs[static_cast<size_t>(i)]);
  }

  absl::btree_set<int> full_live;
  for (int r : live_at_end) {
    if (r >= 0 && r < kMipsFirstPseudoRegister) {
      full_live.insert(r);
    }
  }
  absl::btree_set<int> body_live = full_live;
  for (int i = n - 1; i >= 0; --i) {
    const bool is_excluded_prologue =
        excluded_prologue_orig_ids.contains(orig_ids[static_cast<size_t>(i)]);
    if (!is_excluded_prologue) {
      absl::btree_set<int> all_defs = full_defs[static_cast<size_t>(i)];
      all_defs.insert(partial_defs[static_cast<size_t>(i)].begin(),
                      partial_defs[static_cast<size_t>(i)].end());
      for (int d : all_defs) {
        for (int l : body_live) {
          if (d != l) {
            out.interferences.insert({std::min(d, l), std::max(d, l)});
          }
        }
        for (int d2 : all_defs) {
          if (d < d2) {
            out.interferences.insert({d, d2});
          }
        }
      }
      for (int d : full_defs[static_cast<size_t>(i)]) {
        body_live.erase(d);
      }
      if (is_call[static_cast<size_t>(i)]) {
        for (auto it = body_live.begin(); it != body_live.end();) {
          if (mm.CallUsed(*it)) {
            it = body_live.erase(it);
          } else {
            out.call_crossing_regs.insert(*it);
            ++it;
          }
        }
      }
      body_live.insert(reads[static_cast<size_t>(i)].begin(), reads[static_cast<size_t>(i)].end());
    }
    for (int d : full_defs[static_cast<size_t>(i)]) {
      full_live.erase(d);
    }
    if (is_call[static_cast<size_t>(i)]) {
      for (auto it = full_live.begin(); it != full_live.end();) {
        if (mm.CallUsed(*it)) {
          it = full_live.erase(it);
        } else {
          ++it;
        }
      }
    }
    full_live.insert(reads[static_cast<size_t>(i)].begin(), reads[static_cast<size_t>(i)].end());
  }
  out.live_at_entry = std::move(full_live);

  const absl::btree_set<int64_t> strict_reload_only_slots =
      CollectStrictReloadOnlySlotOffsets(seq, stack_bounds);
  for (int i = 0; i < n; ++i) {
    if (excluded_prologue_orig_ids.contains(orig_ids[static_cast<size_t>(i)])) {
      continue;
    }
    const RtlExpr& pat = seq[static_cast<size_t>(i)].pn.pattern;
    if (pat.op != RtlOp::kSet || pat.children.size() != 2) {
      continue;
    }
    if (pat.SetDest().op == RtlOp::kReg && pat.SetSrc().op == RtlOp::kMem &&
        !pat.SetSrc().children.empty()) {
      const int target_reg = pat.SetDest().RegNo();
      int64_t slot_off = 0;
      const bool has_stack_slot =
          TryExtractPlainStackSlotOffset(pat.SetSrc().children[0], &slot_off);
      const bool is_incoming_arg_with_equiv =
          stack_bounds.valid && has_stack_slot && slot_off >= stack_bounds.frame_size &&
          std::any_of(seq[static_cast<size_t>(i)].pn.reg_notes.begin(),
                      seq[static_cast<size_t>(i)].pn.reg_notes.end(), [](const RtlRegNote& n) {
                        return n.kind == RtlMachineMode::kRegEquiv && n.datum.op == RtlOp::kMem;
                      });
      const bool is_reload_only_load =
          has_stack_slot && strict_reload_only_slots.contains(slot_off);
      if (target_reg >= 0 && target_reg < kMipsFirstPseudoRegister && !is_incoming_arg_with_equiv &&
          !is_reload_only_load) {
        out.mem_equiv_valid[orig_ids[static_cast<size_t>(i)]] = ValidateEquivMemForPostReloadGate(
            seq, orig_ids, i, target_reg, pat.SetSrc(), facts_s2, mm, stack_bounds,
            excluded_prologue_orig_ids, track_spilled_output_reload);
      }
    } else if (pat.SetDest().op == RtlOp::kMem && !pat.SetDest().children.empty() &&
               pat.SetSrc().op == RtlOp::kReg) {
      const int target_reg = pat.SetSrc().RegNo();
      int64_t store_off = 0;
      const bool is_reload_only_store =
          TryExtractPlainStackSlotOffset(pat.SetDest().children[0], &store_off) &&
          strict_reload_only_slots.contains(store_off);
      if (target_reg >= 0 && target_reg < kMipsFirstPseudoRegister && !is_reload_only_store) {
        int init_idx = -1;
        for (int j = i - 1; j >= 0; --j) {
          if (is_call[static_cast<size_t>(j)]) {
            break;
          }
          if (full_defs[static_cast<size_t>(j)].contains(target_reg)) {
            const RtlExpr& jpat = seq[static_cast<size_t>(j)].pn.pattern;
            const bool is_multiset_rmw =
                reads[static_cast<size_t>(j)].contains(target_reg) &&
                !HasRegDeadNoteCovering(seq[static_cast<size_t>(j)].pn.reg_notes, target_reg, mm);
            if (!is_multiset_rmw && jpat.op == RtlOp::kSet && jpat.children.size() == 2 &&
                jpat.SetDest().op == RtlOp::kReg && jpat.SetDest().RegNo() == target_reg) {
              init_idx = j;
            }
            break;
          }
        }
        bool equiv_ok = false;
        if (init_idx >= 0 &&
            ValidateEquivMemForPostReloadGate(seq, orig_ids, init_idx, target_reg, pat.SetDest(),
                                              facts_s2, mm, stack_bounds,
                                              excluded_prologue_orig_ids) &&
            !MemrefUsedBetweenForPostReloadGate(seq, orig_ids, init_idx, i, pat.SetDest(), facts_s2,
                                                stack_bounds, excluded_prologue_orig_ids)) {
          equiv_ok = true;
        }
        out.mem_equiv_valid[orig_ids[static_cast<size_t>(i)]] = equiv_ok;
      }
    }
  }
  return out;
}

bool PreservesMemEquivValidity(absl::Span<const Insn> base_block, absl::Span<const Insn> cand_seq,
                               absl::Span<const int> cand_in_base,
                               absl::Span<const int> pos_in_cand, int prologue_end,
                               int epilogue_begin, const HardRegLivenessSummary& base_sum,
                               const HardRegLivenessSummary& cand_sum,
                               absl::Span<const InsnRegReadDefDeaths> insn_info,
                               const RegFacts& facts_s2, const MachineModel& mm,
                               const PostReloadStackBounds& stack_bounds,
                               const absl::btree_set<int>& excluded_prologue_orig_ids,
                               bool allow_moved_store_load_equiv_invalidation) {
  for (const auto& [oid, bv] : base_sum.mem_equiv_valid) {
    const auto cit = cand_sum.mem_equiv_valid.find(oid);
    const bool cv = (cit != cand_sum.mem_equiv_valid.end()) && cit->second;
    if (bv == cv) {
      if (!bv && !cv) {
        const Insn& base_insn = base_block[static_cast<size_t>(oid)];
        const RtlExpr& pat = base_insn.pn.pattern;
        if (pat.op == RtlOp::kSet && pat.children.size() == 2 && pat.SetDest().op == RtlOp::kReg &&
            pat.SetSrc().op == RtlOp::kMem &&
            HasMatchingMemRegEquivNote(base_insn, pat.SetSrc(), stack_bounds) &&
            HasLoadEquivInvalidatorMovedIntoWindow(
                oid, pat.SetSrc(), pat.SetDest().RegNo(), prologue_end, epilogue_begin, base_block,
                cand_in_base, pos_in_cand, insn_info, facts_s2, mm, stack_bounds,
                excluded_prologue_orig_ids, allow_moved_store_load_equiv_invalidation)) {
          return false;
        }
      }
      continue;
    }
    if (!bv && cv) {
      const Insn& base_insn = base_block[static_cast<size_t>(oid)];
      const RtlExpr& pat = base_insn.pn.pattern;
      if (pat.op == RtlOp::kSet && pat.children.size() == 2) {
        if (pat.SetDest().op == RtlOp::kReg && pat.SetSrc().op == RtlOp::kMem &&
            HasMatchingMemRegEquivNote(base_insn, pat.SetSrc(), stack_bounds)) {
          continue;
        }
        if (pat.SetDest().op == RtlOp::kMem && pat.SetSrc().op == RtlOp::kReg &&
            !pat.SetSrc().IsArgPointerReg()) {
          const int store_pos = pos_in_cand[static_cast<size_t>(oid)];
          const int init_pos =
              FindUniqueInitPosForStoreInSeq(cand_seq, store_pos, pat.SetSrc().RegNo(), mm);
          if (init_pos >= 0 && HasMatchingMemRegEquivNote(cand_seq[static_cast<size_t>(init_pos)],
                                                          pat.SetDest(), stack_bounds)) {
            continue;
          }
        }
      }
    }
    if (bv && !cv) {
      const Insn& base_insn = base_block[static_cast<size_t>(oid)];
      const RtlExpr& pat = base_insn.pn.pattern;
      if (pat.op == RtlOp::kSet && pat.children.size() == 2 && pat.SetDest().op == RtlOp::kMem &&
          pat.SetSrc().op == RtlOp::kReg && !pat.SetSrc().IsArgPointerReg()) {
        const int r = pat.SetSrc().RegNo();
        const int store_pos = pos_in_cand[static_cast<size_t>(oid)];
        const int init_pos = FindUniqueInitPosForStoreInSeq(cand_seq, store_pos, r, mm);
        if (init_pos >= 0 && !HasMatchingMemRegEquivNote(cand_seq[static_cast<size_t>(init_pos)],
                                                         pat.SetDest(), stack_bounds)) {
          if (!HasRegDeadNoteCovering(base_insn.pn.reg_notes, r, mm)) {
            bool moved_ahead_of_death = false;
            for (int d = oid - 1; d >= prologue_end; --d) {
              if (insn_info[static_cast<size_t>(d)].deaths.contains(r) &&
                  pos_in_cand[static_cast<size_t>(d)] > store_pos) {
                moved_ahead_of_death = true;
                break;
              }
              if (insn_info[static_cast<size_t>(d)].defs.contains(r)) {
                break;
              }
            }
            if (moved_ahead_of_death) {
              continue;
            }
          }
          if (HasStoreEquivInvalidatorMovedIntoWindow(oid, init_pos, pat.SetDest(), prologue_end,
                                                      epilogue_begin, base_block, cand_in_base,
                                                      pos_in_cand, insn_info, facts_s2, mm,
                                                      stack_bounds, excluded_prologue_orig_ids)) {
            continue;
          }
        }
      }
      if (pat.op == RtlOp::kSet && pat.children.size() == 2 && pat.SetDest().op == RtlOp::kReg &&
          pat.SetSrc().op == RtlOp::kMem &&
          !HasMatchingMemRegEquivNote(base_insn, pat.SetSrc(), stack_bounds) &&
          HasLoadEquivInvalidatorMovedIntoWindow(
              oid, pat.SetSrc(), pat.SetDest().RegNo(), prologue_end, epilogue_begin, base_block,
              cand_in_base, pos_in_cand, insn_info, facts_s2, mm, stack_bounds,
              excluded_prologue_orig_ids, allow_moved_store_load_equiv_invalidation)) {
        continue;
      }
    }
    return false;
  }
  for (const auto& [oid, cv] : cand_sum.mem_equiv_valid) {
    if (!base_sum.mem_equiv_valid.contains(oid) && cv) {
      return false;
    }
  }
  return true;
}

bool PreservesCopyTieAndMdInterferences(
    absl::Span<const Insn> base_block, absl::Span<const Insn> cand_seq,
    absl::Span<const int> base_ids, absl::Span<const int> cand_in_base, int prologue_end,
    int epilogue_begin, const absl::btree_set<int>& live_at_end_s2,
    const HardRegLivenessSummary& base_sum, const HardRegLivenessSummary& cand_sum,
    const absl::btree_set<int>& md_output_regs,
    const absl::btree_set<std::pair<int, int>>& spill_copy_reload_pairs,
    absl::Span<const InsnRegReadDefDeaths> insn_info, const RegFacts& facts_s2,
    const MachineModel& mm, const PostReloadStackBounds& stack_bounds,
    const absl::btree_set<int>& excluded_prologue_orig_ids) {
  absl::btree_set<int> non_md_body_defined_regs;
  for (int i = prologue_end; i < epilogue_begin; ++i) {
    if (excluded_prologue_orig_ids.contains(i)) {
      continue;
    }
    const Insn& insn = base_block[static_cast<size_t>(i)];
    if (IsMdOutputReloadInsn(insn) || insn.kind == Insn::Kind::kCall) {
      continue;
    }
    for (int d : insn_info[static_cast<size_t>(i)].defs) {
      if (d > 0 && d < kMipsFirstPseudoRegister) {
        non_md_body_defined_regs.insert(d);
      }
    }
  }
  auto same_reg_file = [](int a, int b) {
    return (a < kMipsFpRegFirst && b < kMipsFpRegFirst) ||
           (a >= kMipsFpRegFirst && a <= kMipsFpRegLast && b >= kMipsFpRegFirst &&
            b <= kMipsFpRegLast);
  };
  std::optional<HardRegLivenessSummary> base_sum_without_reload_spill_stores;
  auto get_base_interferences_without_reload_spill_stores =
      [&]() -> const absl::btree_set<std::pair<int, int>>& {
    if (!base_sum_without_reload_spill_stores.has_value()) {
      absl::btree_set<int> excluded_with_spills = excluded_prologue_orig_ids;
      absl::btree_set<int> body_defined_so_far;
      for (int i = prologue_end; i < epilogue_begin; ++i) {
        if (excluded_prologue_orig_ids.contains(i)) {
          continue;
        }
        if (auto acc = TryParsePlainStackSlotMove(base_block[static_cast<size_t>(i)],
                                                  stack_bounds.frame_pointer_needed);
            acc.has_value() && acc->is_store &&
            stack_bounds.stack_slot_load_offsets.contains(acc->key.offset) &&
            !stack_bounds.caller_save_slot_offsets.contains(acc->key.offset) &&
            !HasRegDeadNoteCovering(base_block[static_cast<size_t>(i)].pn.reg_notes, acc->regno,
                                    mm) &&
            body_defined_so_far.contains(acc->regno)) {
          excluded_with_spills.insert(i);
        }
        for (int d : insn_info[static_cast<size_t>(i)].defs) {
          if (d >= 0 && d < kMipsFirstPseudoRegister) {
            body_defined_so_far.insert(d);
          }
        }
      }
      base_sum_without_reload_spill_stores = ComputeHardRegLivenessSummary(
          base_block, base_ids, live_at_end_s2, facts_s2, mm, stack_bounds, excluded_with_spills);
    }
    return base_sum_without_reload_spill_stores->interferences;
  };
  auto reg_crosses_call = [&](int r) {
    if (cand_sum.call_crossing_regs.contains(r)) {
      return true;
    }
    return stack_bounds.cfg_call_crossing_regs.contains(r) &&
           (base_sum.live_at_entry.contains(r) || live_at_end_s2.contains(r));
  };
  absl::btree_set<std::pair<int, int>> earlyclobber_reload_copy_pairs;
  for (int pos = prologue_end + 1; pos < epilogue_begin; ++pos) {
    int orig_hr = -1;
    int reload_hr = -1;
    if (!TryMatchEarlyclobberDiOutputReload(cand_seq[static_cast<size_t>(pos - 1)],
                                            cand_seq[static_cast<size_t>(pos)], mm, &orig_hr,
                                            &reload_hr) ||
        !IsRegDeadAfterInsn(cand_seq, pos, reload_hr, RtlMachineMode::kDi, mm, live_at_end_s2) ||
        base_sum.live_at_entry.contains(reload_hr) ||
        base_sum.live_at_entry.contains(reload_hr + 1)) {
      continue;
    }
    bool pure_reload_scratch = true;
    for (int k = prologue_end; k < epilogue_begin; ++k) {
      if (k == pos - 1 || k == pos) {
        continue;
      }
      const auto& ki = insn_info[static_cast<size_t>(cand_in_base[static_cast<size_t>(k)])];
      if (ki.reads.contains(reload_hr) || ki.reads.contains(reload_hr + 1) ||
          ki.defs.contains(reload_hr) || ki.defs.contains(reload_hr + 1)) {
        pure_reload_scratch = false;
        break;
      }
    }
    if (pure_reload_scratch) {
      for (int w1 = 0; w1 < 2; ++w1) {
        for (int w2 = 0; w2 < 2; ++w2) {
          const int a = orig_hr + w1;
          const int b = reload_hr + w2;
          earlyclobber_reload_copy_pairs.insert({std::min(a, b), std::max(a, b)});
        }
      }
    }
  }
  for (const std::pair<int, int>& edge : base_sum.interferences) {
    if (cand_sum.interferences.contains(edge)) {
      continue;
    }
    const bool call_crossing_vs_call_used =
        (mm.CallUsed(edge.first) && reg_crosses_call(edge.second)) ||
        (mm.CallUsed(edge.second) && reg_crosses_call(edge.first));
    if (stack_bounds.cfg_copy_pairs.contains(edge) && same_reg_file(edge.first, edge.second) &&
        !call_crossing_vs_call_used) {
      if (earlyclobber_reload_copy_pairs.contains(edge) || spill_copy_reload_pairs.contains(edge) ||
          !get_base_interferences_without_reload_spill_stores().contains(edge)) {
        continue;
      }
      return false;
    }
    const int lo = edge.first;
    const int hi = edge.second;
    const bool hi_is_pure_md_reload =
        md_output_regs.contains(hi) && !non_md_body_defined_regs.contains(hi) &&
        !base_sum.live_at_entry.contains(hi) && !live_at_end_s2.contains(hi);
    const bool lo_is_used_reg = non_md_body_defined_regs.contains(lo) ||
                                base_sum.live_at_entry.contains(lo) || live_at_end_s2.contains(lo);
    const bool md_blocked =
        md_output_regs.contains(hi) && !(hi_is_pure_md_reload && lo_is_used_reg);
    if (md_blocked && !(mm.CallUsed(lo) && reg_crosses_call(hi)) && same_reg_file(lo, hi)) {
      return false;
    }
  }
  return true;
}

bool DropsPerLiveRangeLocalFindFreeRegInterference(
    absl::Span<const Insn> base_block, absl::Span<const int> cand_in_base, int prologue_end,
    int epilogue_begin, const absl::btree_set<int>& excluded_prologue_orig_ids,
    const absl::btree_set<int>& live_at_end_s2, const HardRegLivenessSummary& base_sum,
    absl::Span<const InsnRegReadDefDeaths> insn_info, const PostReloadStackBounds& stack_bounds,
    const MachineModel& mm) {
  const int body_len = epilogue_begin - prologue_end;
  if (body_len <= 1) {
    return false;
  }
  auto same_reg_file = [](int a, int b) {
    return (a < kMipsFpRegFirst && b < kMipsFpRegFirst) ||
           (a >= kMipsFpRegFirst && a <= kMipsFpRegLast && b >= kMipsFpRegFirst &&
            b <= kMipsFpRegLast);
  };
  auto is_ordinary_local_def = [&](const Insn& insn, int rel, int r, RtlMachineMode* mode_out,
                                   const std::vector<absl::btree_set<int>>& live_after) {
    if (insn.kind != Insn::Kind::kInsn || IsMdOutputReloadInsn(insn) ||
        TryParsePlainStackSlotMove(insn, stack_bounds.frame_pointer_needed).has_value()) {
      return false;
    }
    const RtlExpr* s = SingleSetOf(insn.pn.pattern);
    if (s == nullptr || s->SetDest().op != RtlOp::kReg || s->SetDest().RegNo() != r ||
        s->SetDest().flags.integrated || s->SetDest().flags.frame_related ||
        s->SetSrc().op == RtlOp::kReg) {
      return false;
    }
    const bool is_unnoted_const_double =
        ((s->SetSrc().op == RtlOp::kConstDouble || s->SetSrc().op == RtlOp::kConstInt) &&
         insn.pn.reg_notes.empty());
    const int nw = std::max(1, mm.HardRegNRegs(r, s->SetDest().mode));
    for (int j = rel + 1; j < body_len; ++j) {
      const int j_oid = prologue_end + j;
      if (excluded_prologue_orig_ids.contains(j_oid)) {
        continue;
      }
      const Insn& next = base_block[static_cast<size_t>(j_oid)];
      if (next.kind == Insn::Kind::kCall || next.kind == Insn::Kind::kJump) {
        break;
      }
      bool dead_after_j = true;
      for (int w = 0; w < nw; ++w) {
        if (live_after[static_cast<size_t>(j)].contains(r + w)) {
          dead_after_j = false;
          break;
        }
      }
      if (is_unnoted_const_double && dead_after_j) {
        bool reads_r = false;
        bool has_reg_dead_r = false;
        for (int w = 0; w < nw; ++w) {
          if (insn_info[static_cast<size_t>(j_oid)].reads.contains(r + w)) {
            reads_r = true;
          }
          if (insn_info[static_cast<size_t>(j_oid)].deaths.contains(r + w)) {
            has_reg_dead_r = true;
          }
        }
        if (reads_r && !has_reg_dead_r) {
          return false;
        }
      }
      if (auto sm = TryParsePlainStackSlotMove(next, stack_bounds.frame_pointer_needed);
          sm.has_value() && sm->is_store && sm->regno == r && dead_after_j) {
        return false;
      }
      const RtlExpr* ns = SingleSetOf(next.pn.pattern);
      if (r >= kMipsFpRegFirst && ns != nullptr && ns->SetDest().op == RtlOp::kReg &&
          ns->SetSrc().op == RtlOp::kReg && ns->SetSrc().RegNo() == r &&
          ns->SetDest().RegNo() >= 2 && ns->SetDest().RegNo() < kMipsFpRegFirst && dead_after_j) {
        return false;
      }
      bool defs_r = false;
      for (int w = 0; w < nw; ++w) {
        if (insn_info[static_cast<size_t>(j_oid)].defs.contains(r + w)) {
          defs_r = true;
          break;
        }
      }
      if (defs_r || dead_after_j) {
        break;
      }
    }
    if (mode_out != nullptr) {
      *mode_out = s->SetDest().mode;
    }
    return true;
  };
  absl::btree_set<int> copy_tied_regs;
  for (const auto& [a, b] : stack_bounds.cfg_copy_pairs) {
    copy_tied_regs.insert(a);
    copy_tied_regs.insert(b);
  }
  for (int rel = 0; rel < body_len; ++rel) {
    const int oid = prologue_end + rel;
    if (excluded_prologue_orig_ids.contains(oid)) {
      continue;
    }
    const RtlExpr* cs = SingleSetOf(base_block[static_cast<size_t>(oid)].pn.pattern);
    if (cs != nullptr && cs->SetDest().op == RtlOp::kReg && cs->SetSrc().op == RtlOp::kReg) {
      copy_tied_regs.insert(cs->SetDest().RegNo());
      copy_tied_regs.insert(cs->SetSrc().RegNo());
    }
  }
  auto compute_live_after = [&](absl::Span<const int> order) {
    std::vector<absl::btree_set<int>> live_after(static_cast<size_t>(body_len));
    absl::btree_set<int> live = live_at_end_s2;
    for (int rel = body_len - 1; rel >= 0; --rel) {
      const int oid = order[static_cast<size_t>(prologue_end + rel)];
      if (excluded_prologue_orig_ids.contains(oid)) {
        live_after[static_cast<size_t>(rel)] = live;
        continue;
      }
      live_after[static_cast<size_t>(rel)] = live;
      const Insn& insn = base_block[static_cast<size_t>(oid)];
      const auto& info = insn_info[static_cast<size_t>(oid)];
      if (insn.kind == Insn::Kind::kCall) {
        for (auto it = live.begin(); it != live.end();) {
          if (*it >= 0 && *it < kMipsFirstPseudoRegister && mm.CallUsed(*it)) {
            it = live.erase(it);
          } else {
            ++it;
          }
        }
      } else {
        for (int d : info.defs) {
          live.erase(d);
        }
      }
      for (int r : info.reads) {
        if (r >= 0 && r < kMipsFirstPseudoRegister) {
          live.insert(r);
        }
      }
    }
    return live_after;
  };
  std::vector<int> base_order(base_block.size());
  for (size_t i = 0; i < base_block.size(); ++i) {
    base_order[i] = static_cast<int>(i);
  }
  const std::vector<absl::btree_set<int>> base_live_after = compute_live_after(base_order);
  const std::vector<absl::btree_set<int>> cand_live_after = compute_live_after(cand_in_base);
  std::vector<int> orig_to_cand_rel(base_block.size(), -1);
  for (int rel = 0; rel < body_len; ++rel) {
    orig_to_cand_rel[static_cast<size_t>(cand_in_base[static_cast<size_t>(prologue_end + rel)])] =
        rel;
  }
  for (int base_rel = 0; base_rel < body_len; ++base_rel) {
    const int oid = prologue_end + base_rel;
    if (excluded_prologue_orig_ids.contains(oid)) {
      continue;
    }
    const Insn& def_insn = base_block[static_cast<size_t>(oid)];
    const RtlExpr* s = SingleSetOf(def_insn.pn.pattern);
    if (s == nullptr || s->SetDest().op != RtlOp::kReg) {
      continue;
    }
    const int hi = s->SetDest().RegNo();
    RtlMachineMode hi_mode = RtlMachineMode::kSi;
    if (hi < 2 || hi >= kMipsFirstPseudoRegister ||
        IsFixedOrSpecialHardReg(hi, stack_bounds.frame_pointer_needed) || !mm.CallUsed(hi) ||
        IsAbiCallInterfaceHardReg(hi) || copy_tied_regs.contains(hi) ||
        insn_info[static_cast<size_t>(oid)].reads.contains(hi) ||
        !is_ordinary_local_def(def_insn, base_rel, hi, &hi_mode, base_live_after)) {
      continue;
    }
    if (hi >= kMipsFpRegFirst && (hi % 2) != 0) {
      continue;
    }
    const bool hi_needs_even = (mm.HardRegNRegs(hi, hi_mode) >= 2) || (hi >= kMipsFpRegFirst);
    if (!base_live_after[static_cast<size_t>(base_rel)].contains(hi)) {
      continue;
    }
    int base_end_rel = -1;
    bool crosses_call = false;
    for (int k = base_rel + 1; k < body_len; ++k) {
      const int k_oid = prologue_end + k;
      if (base_block[static_cast<size_t>(k_oid)].kind == Insn::Kind::kCall) {
        crosses_call = true;
        break;
      }
      if (!base_live_after[static_cast<size_t>(k)].contains(hi)) {
        base_end_rel = k;
        break;
      }
    }
    if (base_end_rel <= base_rel + 1 || crosses_call ||
        insn_info[static_cast<size_t>(prologue_end + base_end_rel)].defs.contains(hi)) {
      continue;
    }
    absl::btree_set<int> straddling_lo_regs;
    for (int k = base_rel + 1; k < base_end_rel; ++k) {
      const int k_oid = prologue_end + k;
      if (excluded_prologue_orig_ids.contains(k_oid)) {
        continue;
      }
      const Insn& lo_insn = base_block[static_cast<size_t>(k_oid)];
      const RtlExpr* ls = SingleSetOf(lo_insn.pn.pattern);
      if (ls == nullptr || ls->SetDest().op != RtlOp::kReg) {
        continue;
      }
      const int lo = ls->SetDest().RegNo();
      if (lo < 2 || lo >= hi || !same_reg_file(lo, hi) || !mm.CallUsed(lo) ||
          IsFixedOrSpecialHardReg(lo, stack_bounds.frame_pointer_needed) ||
          base_sum.live_at_entry.contains(lo) || (hi_needs_even && (lo % 2) != 0) ||
          base_live_after[static_cast<size_t>(k - 1)].contains(lo) ||
          insn_info[static_cast<size_t>(k_oid)].reads.contains(lo) ||
          insn_info[static_cast<size_t>(k_oid)].reads.contains(hi) ||
          !is_ordinary_local_def(lo_insn, k, lo, nullptr, base_live_after)) {
        continue;
      }
      bool continuously_live = true;
      for (int j = k; j <= base_end_rel; ++j) {
        if (!base_live_after[static_cast<size_t>(j)].contains(lo) ||
            (j > k && insn_info[static_cast<size_t>(prologue_end + j)].defs.contains(lo))) {
          continuously_live = false;
          break;
        }
      }
      if (continuously_live) {
        straddling_lo_regs.insert(lo);
      }
    }
    if (base_rel > 0 && s->SetSrc().op != RtlOp::kConstDouble) {
      for (int lo : base_live_after[static_cast<size_t>(base_rel - 1)]) {
        if (lo < 2 || lo >= hi || !same_reg_file(lo, hi) || !mm.CallUsed(lo) ||
            IsFixedOrSpecialHardReg(lo, stack_bounds.frame_pointer_needed) ||
            base_sum.live_at_entry.contains(lo) || (hi_needs_even && (lo % 2) != 0) ||
            straddling_lo_regs.contains(lo) ||
            insn_info[static_cast<size_t>(oid)].reads.contains(lo) ||
            insn_info[static_cast<size_t>(oid)].defs.contains(lo)) {
          continue;
        }
        int lo_death = -1;
        bool redefined_in_window = false;
        for (int j = base_rel; j < base_end_rel; ++j) {
          if (insn_info[static_cast<size_t>(prologue_end + j)].defs.contains(lo)) {
            redefined_in_window = true;
            break;
          }
          if (lo_death < 0 && !base_live_after[static_cast<size_t>(j)].contains(lo)) {
            lo_death = j;
          }
        }
        if (redefined_in_window || lo_death <= base_rel) {
          continue;
        }
        int lo_birth = -1;
        bool lo_crosses_call = false;
        for (int j = base_rel - 1; j >= 0; --j) {
          const int j_oid = prologue_end + j;
          if (base_block[static_cast<size_t>(j_oid)].kind == Insn::Kind::kCall) {
            lo_crosses_call = true;
            break;
          }
          if (insn_info[static_cast<size_t>(j_oid)].defs.contains(lo)) {
            lo_birth = j;
            break;
          }
        }
        if (lo_crosses_call || lo_birth < 0) {
          continue;
        }
        const Insn& lo_birth_insn = base_block[static_cast<size_t>(prologue_end + lo_birth)];
        if (is_ordinary_local_def(lo_birth_insn, lo_birth, lo, nullptr, base_live_after)) {
          straddling_lo_regs.insert(lo);
        }
      }
    }
    if (straddling_lo_regs.empty()) {
      continue;
    }
    absl::btree_set<int> base_range_occupied;
    for (int k = base_rel; k < base_end_rel; ++k) {
      base_range_occupied.insert(base_live_after[static_cast<size_t>(k)].begin(),
                                 base_live_after[static_cast<size_t>(k)].end());
      if (k > base_rel) {
        const auto& kdefs = insn_info[static_cast<size_t>(prologue_end + k)].defs;
        base_range_occupied.insert(kdefs.begin(), kdefs.end());
      }
    }
    const int class_first = (hi >= kMipsFpRegFirst) ? kMipsFpRegFirst : 2;
    const int class_step = hi_needs_even ? 2 : 1;
    bool all_lower_occupied = true;
    for (int r = class_first; r < hi; r += class_step) {
      if (!mm.CallUsed(r) || IsFixedOrSpecialHardReg(r, stack_bounds.frame_pointer_needed)) {
        continue;
      }
      bool covered = base_range_occupied.contains(r);
      if (hi_needs_even && r + 1 < kMipsFirstPseudoRegister) {
        covered = covered || base_range_occupied.contains(r + 1);
      }
      if (!covered) {
        all_lower_occupied = false;
        break;
      }
    }
    if (!all_lower_occupied) {
      continue;
    }
    const int cand_rel = orig_to_cand_rel[static_cast<size_t>(oid)];
    if (cand_rel < 0 || !cand_live_after[static_cast<size_t>(cand_rel)].contains(hi)) {
      continue;
    }
    absl::btree_set<int> cand_overlaps;
    for (int k = cand_rel; k < body_len; ++k) {
      if (!cand_live_after[static_cast<size_t>(k)].contains(hi)) {
        break;
      }
      for (int lo : cand_live_after[static_cast<size_t>(k)]) {
        if (straddling_lo_regs.contains(lo)) {
          cand_overlaps.insert(lo);
        }
      }
    }
    if (cand_overlaps.size() < straddling_lo_regs.size()) {
      return true;
    }
  }
  return false;
}

struct Block0PrologueScanState {
  struct SaveEntry {
    bool is_fpr = false;
    int64_t eff_off = 0;
    int idx = -1;
    int t5_setup_id = -1;
  };
  std::vector<int> t4_const_indices;
  std::vector<int> pending_t4_indices;
  bool has_t4_const = false;
  int64_t t4_const = 0;
  bool saw_sp_dec = false;
  int sp_dec_idx = -1;
  int fp_setup_idx = -1;

  bool has_t5_const = false;
  int64_t t5_const = 0;
  std::vector<int> pending_t5_const_indices;
  bool has_t5_base = false;
  int64_t t5_base_off = 0;
  std::vector<int> pending_t5_setup_indices;
  int active_t5_setup_id = -1;
  std::vector<std::vector<int>> t5_setups;
  std::vector<SaveEntry> saves;
  absl::btree_set<int> saved_regs;

  void RecordSave(int idx, int sr, RtlMachineMode smode, int64_t eff_off, bool uses_t5,
                  const MachineModel& mm, Block0ProloguePlan* plan) {
    int setup_id = -1;
    if (uses_t5) {
      if (active_t5_setup_id < 0 && !pending_t5_setup_indices.empty()) {
        active_t5_setup_id = static_cast<int>(t5_setups.size());
        t5_setups.push_back(pending_t5_setup_indices);
        for (int s_idx : pending_t5_setup_indices) {
          plan->prologue_indices.insert(s_idx);
          plan->save_or_base_indices.insert(s_idx);
        }
        pending_t5_setup_indices.clear();
      }
      setup_id = active_t5_setup_id;
    }
    plan->prologue_indices.insert(idx);
    plan->save_or_base_indices.insert(idx);
    saves.push_back(SaveEntry{.is_fpr = (sr >= kMipsFpRegFirst),
                              .eff_off = eff_off,
                              .idx = idx,
                              .t5_setup_id = setup_id});
    if (eff_off >= 0 &&
        (plan->callee_saved_area_offset < 0 || eff_off < plan->callee_saved_area_offset)) {
      plan->callee_saved_area_offset = eff_off;
    }
    const int nr = mm.HardRegNRegs(sr, smode);
    for (int k = 0; k < nr; ++k) {
      saved_regs.insert(sr + k);
    }
  }
};

void CollectWrittenHardRegSpans(const RtlExpr& pat, const MachineModel& mm,
                                absl::btree_set<int>* out_defs) {
  auto handle = [&](const RtlExpr& elem) {
    if ((elem.op == RtlOp::kSet || elem.op == RtlOp::kClobber) && !elem.children.empty()) {
      const RtlExpr* cur = &elem.children[0];
      if (cur->op == RtlOp::kMem) {
        return;
      }
      while ((cur->op == RtlOp::kSubreg || cur->op == RtlOp::kStrictLowPart ||
              cur->op == RtlOp::kZeroExtract || cur->op == RtlOp::kSignExtract) &&
             !cur->children.empty()) {
        cur = &cur->children[0];
      }
      if (cur->op == RtlOp::kReg && cur->RegNo() >= 0 && cur->RegNo() < kMipsFirstPseudoRegister) {
        const int nr = mm.HardRegNRegs(cur->RegNo(), cur->mode);
        for (int k = 0; k < nr; ++k) {
          out_defs->insert(cur->RegNo() + k);
        }
      }
    }
  };
  if (pat.op == RtlOp::kParallel) {
    for (const RtlExpr& ch : pat.children) {
      handle(ch);
    }
  } else {
    handle(pat);
  }
}

void ScanBlock0ProloguePrefix(absl::Span<const Insn> sched_block, int prol_end,
                              const MachineModel& mm, Block0PrologueScanState* st,
                              Block0ProloguePlan* plan) {
  for (int i = 0; i < prol_end; ++i) {
    const Insn& insn = sched_block[static_cast<size_t>(i)];
    const RtlExpr& pat = insn.pn.pattern;
    if (!st->saw_sp_dec) {
      int64_t imm_tsize = 0;
      if (IsImmediatePrologueSpDecrementPattern(pat, &imm_tsize)) {
        st->saw_sp_dec = true;
        st->sp_dec_idx = i;
        plan->frame_size = imm_tsize;
        plan->prologue_indices.insert(i);
        continue;
      }
      if (IsLargePrologueSpDecrement(pat)) {
        st->saw_sp_dec = true;
        st->sp_dec_idx = i;
        if (st->has_t4_const) {
          plan->frame_size = st->t4_const;
          for (int t_idx : st->pending_t4_indices) {
            st->t4_const_indices.push_back(t_idx);
            plan->prologue_indices.insert(t_idx);
          }
          st->pending_t4_indices.clear();
        }
        plan->prologue_indices.insert(i);
        continue;
      }
      int64_t t4_val = 0;
      int t4_len = 0;
      if (MatchLargeTempConstLoadAt(sched_block, i, prol_end, kMipsTemp1Regno, 32768, &t4_val,
                                    &t4_len)) {
        st->has_t4_const = true;
        st->t4_const = t4_val;
        st->pending_t4_indices.clear();
        for (int k = 0; k < t4_len; ++k) {
          st->pending_t4_indices.push_back(i + k);
        }
        i += (t4_len - 1);
        continue;
      }
    }
    if (IsPrologueFpSetup(pat)) {
      st->fp_setup_idx = i;
      plan->prologue_indices.insert(i);
      st->saved_regs.insert(kMipsFramePointerRegno);
      continue;
    }
    if (st->saw_sp_dec && plan->frame_size > 32767) {
      int64_t t5_val = 0;
      int t5_len = 0;
      if (MatchLargeTempConstLoadAt(sched_block, i, prol_end, kMipsTemp2Regno, 32768, &t5_val,
                                    &t5_len) &&
          t5_val <= plan->frame_size) {
        st->has_t5_const = true;
        st->t5_const = t5_val;
        st->pending_t5_const_indices.clear();
        for (int k = 0; k < t5_len; ++k) {
          st->pending_t5_const_indices.push_back(i + k);
        }
        i += (t5_len - 1);
        continue;
      }
      int64_t new_t5_base = 0;
      bool used_t5_const = false;
      if (MatchPrologueT5BaseSetup(pat, st->has_t4_const, st->t4_const, st->has_t5_const,
                                   st->t5_const, &new_t5_base, &used_t5_const)) {
        st->has_t5_base = true;
        st->t5_base_off = new_t5_base;
        st->pending_t5_setup_indices.clear();
        if (used_t5_const) {
          st->pending_t5_setup_indices = st->pending_t5_const_indices;
          st->pending_t5_const_indices.clear();
          st->has_t5_const = false;
        }
        st->pending_t5_setup_indices.push_back(i);
        st->active_t5_setup_id = -1;
        continue;
      }
    }
    int sr = -1;
    RtlMachineMode smode = RtlMachineMode::kVoid;
    int64_t eff_off = 0;
    bool uses_t5 = false;
    if (MatchPrologueCalleeSaveStore(pat, st->has_t5_base, st->t5_base_off, plan->frame_size, &sr,
                                     &smode, &eff_off, &uses_t5)) {
      st->RecordSave(i, sr, smode, eff_off, uses_t5, mm, plan);
    }
  }
}

void ScanBlock0InterleavedPrologueBody(absl::Span<const Insn> sched_block, int prol_end,
                                       int epil_begin, const MachineModel& mm,
                                       Block0PrologueScanState* st, Block0ProloguePlan* plan) {
  absl::btree_set<int> body_writes;
  bool body_touched_sp = false;
  for (int i = prol_end; i < epil_begin; ++i) {
    const Insn& insn = sched_block[static_cast<size_t>(i)];
    if (insn.kind == Insn::Kind::kCall || insn.kind == Insn::Kind::kJump) {
      break;
    }
    const RtlExpr& pat = insn.pn.pattern;
    if (!st->saw_sp_dec) {
      if (insn.kind == Insn::Kind::kInsn && HasNoEquivOrEqualNotes(insn) && !body_touched_sp &&
          !body_writes.contains(kMipsStackPointerRegno)) {
        int64_t imm_tsize = 0;
        if (IsImmediatePrologueSpDecrementPattern(pat, &imm_tsize)) {
          st->saw_sp_dec = true;
          st->sp_dec_idx = i;
          plan->frame_size = imm_tsize;
          plan->prologue_indices.insert(i);
          continue;
        }
        if (st->has_t4_const && IsLargePrologueSpDecrement(pat)) {
          st->saw_sp_dec = true;
          st->sp_dec_idx = i;
          plan->frame_size = st->t4_const;
          for (int t_idx : st->pending_t4_indices) {
            st->t4_const_indices.push_back(t_idx);
            plan->prologue_indices.insert(t_idx);
          }
          st->pending_t4_indices.clear();
          plan->prologue_indices.insert(i);
          continue;
        }
        if (!body_writes.contains(kMipsTemp1Regno)) {
          int64_t t4_val = 0;
          int t4_len = 0;
          if (!st->has_t4_const &&
              MatchLargeTempConstLoadAt(sched_block, i, epil_begin, kMipsTemp1Regno, 32768, &t4_val,
                                        &t4_len)) {
            st->has_t4_const = true;
            st->t4_const = t4_val;
            st->pending_t4_indices.clear();
            for (int k = 0; k < t4_len; ++k) {
              st->pending_t4_indices.push_back(i + k);
            }
            i += (t4_len - 1);
            continue;
          }
          int64_t lo_v = 0;
          if (st->has_t4_const && st->pending_t4_indices.size() == 1 &&
              (static_cast<uint32_t>(st->t4_const) & 0x0000ffffu) == 0u && st->t4_const != 0 &&
              MatchTempRegIorLo(pat, kMipsTemp1Regno, &lo_v)) {
            const int64_t combined = static_cast<int32_t>(static_cast<uint32_t>(st->t4_const) |
                                                          static_cast<uint32_t>(lo_v));
            if (combined >= 32768) {
              st->t4_const = combined;
              st->pending_t4_indices.push_back(i);
              continue;
            }
          }
        }
      }
      if (pat.ContainsReg(kMipsStackPointerRegno)) {
        body_touched_sp = true;
      }
      absl::btree_set<int> defs;
      CollectWrittenHardRegSpans(pat, mm, &defs);
      if (defs.contains(kMipsTemp1Regno)) {
        st->has_t4_const = false;
        st->pending_t4_indices.clear();
      }
      body_writes.insert(defs.begin(), defs.end());
      continue;
    }

    if (insn.kind == Insn::Kind::kInsn && HasNoEquivOrEqualNotes(insn)) {
      if (IsPrologueFpSetup(pat) && st->fp_setup_idx < 0 &&
          !body_writes.contains(kMipsFramePointerRegno)) {
        st->fp_setup_idx = i;
        plan->prologue_indices.insert(i);
        st->saved_regs.insert(kMipsFramePointerRegno);
        continue;
      }
      if (plan->frame_size > 32767) {
        int64_t t5_val = 0;
        int t5_len = 0;
        if (MatchLargeTempConstLoadAt(sched_block, i, epil_begin, kMipsTemp2Regno, 32768, &t5_val,
                                      &t5_len) &&
            t5_val <= plan->frame_size) {
          st->has_t5_const = true;
          st->t5_const = t5_val;
          st->has_t5_base = false;
          st->active_t5_setup_id = -1;
          st->pending_t5_setup_indices.clear();
          st->pending_t5_const_indices.clear();
          for (int k = 0; k < t5_len; ++k) {
            st->pending_t5_const_indices.push_back(i + k);
          }
          i += (t5_len - 1);
          continue;
        }
        int64_t lo_v = 0;
        if (st->has_t5_const && st->pending_t5_const_indices.size() == 1 &&
            (static_cast<uint32_t>(st->t5_const) & 0x0000ffffu) == 0u && st->t5_const != 0 &&
            MatchTempRegIorLo(pat, kMipsTemp2Regno, &lo_v)) {
          const int64_t combined = static_cast<int32_t>(static_cast<uint32_t>(st->t5_const) |
                                                        static_cast<uint32_t>(lo_v));
          if (combined >= 32768 && combined <= plan->frame_size) {
            st->t5_const = combined;
            st->pending_t5_const_indices.push_back(i);
            continue;
          }
        }
        int64_t new_t5_base = 0;
        bool used_t5_const = false;
        if (MatchPrologueT5BaseSetup(pat, st->has_t4_const, st->t4_const, st->has_t5_const,
                                     st->t5_const, &new_t5_base, &used_t5_const)) {
          st->has_t5_base = true;
          st->t5_base_off = new_t5_base;
          st->pending_t5_setup_indices.clear();
          if (used_t5_const) {
            st->pending_t5_setup_indices = st->pending_t5_const_indices;
            st->pending_t5_const_indices.clear();
            st->has_t5_const = false;
          }
          st->pending_t5_setup_indices.push_back(i);
          st->active_t5_setup_id = -1;
          continue;
        }
      }
      int sr = -1;
      RtlMachineMode smode = RtlMachineMode::kVoid;
      int64_t eff_off = 0;
      bool uses_t5 = false;
      if (MatchPrologueCalleeSaveStore(pat, st->has_t5_base, st->t5_base_off, plan->frame_size, &sr,
                                       &smode, &eff_off, &uses_t5)) {
        const int nr = mm.HardRegNRegs(sr, smode);
        bool conflict = false;
        for (int k = 0; k < nr; ++k) {
          if (st->saved_regs.contains(sr + k) || body_writes.contains(sr + k)) {
            conflict = true;
            break;
          }
        }
        if (!conflict) {
          st->RecordSave(i, sr, smode, eff_off, uses_t5, mm, plan);
          continue;
        }
      }
    }
    absl::btree_set<int> defs;
    CollectWrittenHardRegSpans(pat, mm, &defs);
    if (defs.contains(kMipsStackPointerRegno)) {
      break;
    }
    if (defs.contains(kMipsTemp1Regno)) {
      st->has_t4_const = false;
    }
    if (defs.contains(kMipsTemp2Regno)) {
      st->has_t5_const = false;
      st->has_t5_base = false;
      st->active_t5_setup_id = -1;
      st->pending_t5_const_indices.clear();
      st->pending_t5_setup_indices.clear();
    }
    body_writes.insert(defs.begin(), defs.end());
  }
}

std::string CollapseWhitespace(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (size_t i = 0; i < s.size();) {
    if (absl::ascii_isspace(s[i])) {
      if (!out.empty() && out.back() != ' ') {
        out.push_back(' ');
      }
      while (i < s.size() && absl::ascii_isspace(s[i])) {
        ++i;
      }
      continue;
    }
    out.push_back(s[i++]);
  }
  return out;
}

bool IsJumpLikePattern(const RtlExpr& pat) {
  if (pat.op == RtlOp::kReturn) {
    return true;
  }
  if (pat.IsSet() && pat.SetDest().op == RtlOp::kPc) {
    return true;
  }
  if (pat.op == RtlOp::kParallel) {
    for (const RtlExpr& ch : pat.children) {
      if (ch.op == RtlOp::kReturn || (ch.IsSet() && ch.SetDest().op == RtlOp::kPc)) {
        return true;
      }
    }
  }
  return false;
}

bool ReplayInsnsMatch(std::string_view act, std::string_view exp, bool check_reg_dead_on_non_jump) {
  if (act == exp) {
    return true;
  }
  const auto act_pn = ParsePatternAndNotes(act);
  const auto exp_pn = ParsePatternAndNotes(exp);
  if (act_pn.ok() && exp_pn.ok()) {
    if (act_pn->pattern != exp_pn->pattern) {
      return false;
    }
    if (!check_reg_dead_on_non_jump || IsJumpLikePattern(act_pn->pattern)) {
      return true;
    }
    std::vector<const RtlExpr*> act_deads;
    act_deads.reserve(act_pn->reg_notes.size());
    for (const RtlRegNote& n : act_pn->reg_notes) {
      if (n.kind == RtlMachineMode::kRegDead) {
        act_deads.push_back(&n.datum);
      }
    }
    for (const RtlRegNote& n : exp_pn->reg_notes) {
      if (n.kind == RtlMachineMode::kRegDead &&
          std::none_of(act_deads.begin(), act_deads.end(),
                       [&](const RtlExpr* act_datum) { return *act_datum == n.datum; })) {
        return false;
      }
    }
    return true;
  }
  return CollapseWhitespace(act) == CollapseWhitespace(exp);
}

}  // namespace

namespace detail {

std::optional<StackSlotAccess> TryParsePlainStackSlotMove(const Insn& insn, bool allow_fp_base) {
  if (insn.kind != Insn::Kind::kInsn || insn.pn.pattern.op != RtlOp::kSet) {
    return std::nullopt;
  }
  if (!HasNoEquivOrEqualNotes(insn)) {
    return std::nullopt;
  }
  const RtlExpr& dst = insn.pn.pattern.SetDest();
  const RtlExpr& src = insn.pn.pattern.SetSrc();
  if (dst.op == RtlOp::kMem && src.op == RtlOp::kReg && !dst.flags.volatil &&
      !dst.flags.in_struct && !dst.flags.unchanging && !dst.children.empty()) {
    int base = -1;
    int64_t off = 0;
    if (ParseStackBaseOffset(dst.children[0], &base, &off, allow_fp_base)) {
      return StackSlotAccess{.is_store = true, .regno = src.RegNo(), .key = {base, off, dst.mode}};
    }
  }
  if (src.op == RtlOp::kMem && dst.op == RtlOp::kReg && !src.flags.volatil &&
      !src.flags.in_struct && !src.flags.unchanging && !src.children.empty()) {
    int base = -1;
    int64_t off = 0;
    if (ParseStackBaseOffset(src.children[0], &base, &off, allow_fp_base)) {
      return StackSlotAccess{.is_store = false, .regno = dst.RegNo(), .key = {base, off, src.mode}};
    }
  }
  return std::nullopt;
}

bool IsAbiCallInterfaceHardReg(int r) {
  return (r >= kMipsRetRegFirst && r <= kMipsRetRegLast) ||
         (r >= kMipsFpRegFirst && r <= kMipsFpRetRegLast) || IsAbiArgHardReg(r);
}

void CollectRegReads(const RtlExpr& x, absl::btree_set<int>* reads) {
  if (x.op == RtlOp::kReg) {
    reads->insert(x.RegNo());
    return;
  }
  if (x.op == RtlOp::kSet) {
    const RtlExpr& dst = x.SetDest();
    if (dst.op == RtlOp::kMem && !dst.children.empty()) {
      CollectRegReads(dst.children[0], reads);
    } else if (dst.op == RtlOp::kStrictLowPart ||
               (dst.op == RtlOp::kSubreg && !IsWholeRegisterSubregDest(dst)) ||
               dst.op == RtlOp::kZeroExtract || dst.op == RtlOp::kSignExtract) {
      CollectRegReads(dst, reads);
    }
    CollectRegReads(x.SetSrc(), reads);
    return;
  }
  if (x.op == RtlOp::kClobber) {
    return;
  }
  for (const RtlExpr& ch : x.children) {
    CollectRegReads(ch, reads);
  }
}

void CollectFullRegDefs(const RtlExpr& x, absl::btree_set<int>* full_defs,
                        absl::btree_set<int>* partial_defs) {
  if (x.op == RtlOp::kSet || x.op == RtlOp::kClobber) {
    if (x.children.empty()) {
      return;
    }
    const RtlExpr& dst = x.children[0];
    if (dst.op == RtlOp::kReg) {
      full_defs->insert(dst.RegNo());
    } else if (IsWholeRegisterSubregDest(dst)) {
      full_defs->insert(dst.children[0].RegNo());
    } else if (dst.op == RtlOp::kSubreg || dst.op == RtlOp::kStrictLowPart ||
               dst.op == RtlOp::kZeroExtract || dst.op == RtlOp::kSignExtract) {
      const RtlExpr* inner = &dst;
      while ((inner->op == RtlOp::kSubreg || inner->op == RtlOp::kStrictLowPart ||
              inner->op == RtlOp::kZeroExtract || inner->op == RtlOp::kSignExtract) &&
             !inner->children.empty()) {
        inner = &inner->children[0];
      }
      if (inner->op == RtlOp::kReg) {
        partial_defs->insert(inner->RegNo());
      }
    }
    return;
  }
  if (x.op == RtlOp::kParallel) {
    for (const RtlExpr& ch : x.children) {
      CollectFullRegDefs(ch, full_defs, partial_defs);
    }
  }
}

bool HasRegDeadNoteCovering(absl::Span<const RtlRegNote> notes, int r, const MachineModel& mm) {
  for (const RtlRegNote& note : notes) {
    if (note.kind != RtlMachineMode::kRegDead || note.datum.op != RtlOp::kReg) {
      continue;
    }
    const int d = note.datum.RegNo();
    if (d == r) {
      return true;
    }
    if (d >= 0 && d < kMipsFirstPseudoRegister && r >= 0 && r < kMipsFirstPseudoRegister) {
      const int nr = mm.HardRegNRegs(d, note.datum.mode);
      if (r >= d && r < d + nr) {
        return true;
      }
    }
  }
  return false;
}

bool TryExtractPlainStackSlotOffset(const RtlExpr& addr, int64_t* off_out) {
  if (addr.op == RtlOp::kReg && !addr.IsArgPointerReg() &&
      (addr.RegNo() == kMipsStackPointerRegno || addr.RegNo() == kMipsFramePointerRegno)) {
    if (off_out != nullptr) {
      *off_out = 0;
    }
    return true;
  }
  if (addr.op == RtlOp::kPlus && addr.children.size() == 2 && addr.children[0].op == RtlOp::kReg &&
      !addr.children[0].IsArgPointerReg() &&
      (addr.children[0].RegNo() == kMipsStackPointerRegno ||
       addr.children[0].RegNo() == kMipsFramePointerRegno) &&
      addr.children[1].op == RtlOp::kConstInt) {
    if (off_out != nullptr) {
      *off_out = addr.children[1].int_val;
    }
    return true;
  }
  return false;
}

bool PatternReadsHardRegSpan(const RtlExpr& pattern, int r, int nr, const MachineModel& mm) {
  bool reads_r = false;
  auto check_reads = [&](auto& self, const RtlExpr& node) -> void {
    if (reads_r) {
      return;
    }
    if (node.op == RtlOp::kReg && !node.IsArgPointerReg() && node.RegNo() >= 0 &&
        node.RegNo() < kMipsFirstPseudoRegister) {
      const int cnr = mm.HardRegNRegs(node.RegNo(), node.mode);
      if (node.RegNo() < r + nr && r < node.RegNo() + cnr) {
        reads_r = true;
      }
      return;
    }
    if (node.op == RtlOp::kSet && node.children.size() == 2) {
      if (node.SetDest().op == RtlOp::kMem && !node.SetDest().children.empty()) {
        self(self, node.SetDest().children[0]);
      } else if (node.SetDest().op != RtlOp::kReg) {
        self(self, node.SetDest());
      }
      self(self, node.SetSrc());
      return;
    }
    if (node.op == RtlOp::kClobber) {
      return;
    }
    for (const RtlExpr& ch : node.children) {
      self(self, ch);
    }
  };
  check_reads(check_reads, pattern);
  return reads_r;
}

bool PatternDefinesHardRegSpan(const RtlExpr& pattern, int r, int nr, const MachineModel& mm) {
  bool defs_r = false;
  auto check_elem = [&](const RtlExpr& elem) {
    if (defs_r || elem.op != RtlOp::kSet || elem.children.size() != 2) {
      return;
    }
    const RtlExpr& d = elem.SetDest();
    if (d.op == RtlOp::kReg && !d.IsArgPointerReg() && d.RegNo() >= 0 &&
        d.RegNo() < kMipsFirstPseudoRegister) {
      const int dnr = mm.HardRegNRegs(d.RegNo(), d.mode);
      if (d.RegNo() < r + nr && r < d.RegNo() + dnr) {
        defs_r = true;
      }
    }
  };
  if (pattern.op == RtlOp::kParallel) {
    for (const RtlExpr& ch : pattern.children) {
      check_elem(ch);
    }
  } else {
    check_elem(pattern);
  }
  return defs_r;
}

InsnRegReadDefDeaths CollectInsnRegReadDefDeaths(const Insn& insn, const MachineModel& mm) {
  InsnRegReadDefDeaths out;
  out.is_call_or_use = (insn.kind == Insn::Kind::kCall || insn.pn.pattern.op == RtlOp::kUse);
  auto insert_reg = [&](int r, RtlMachineMode mode, absl::btree_set<int>* dst) {
    if (r < 0) {
      return;
    }
    const int nr = (r < kMipsFirstPseudoRegister) ? mm.HardRegNRegs(r, mode) : 1;
    for (int k = 0; k < nr; ++k) {
      dst->insert(r + k);
    }
  };
  auto walk_reads = [&](auto& self, const RtlExpr& node) -> void {
    if (node.op == RtlOp::kReg) {
      insert_reg(node.RegNo(), node.mode, &out.reads);
      return;
    }
    if (node.op == RtlOp::kSet && node.children.size() == 2) {
      if (node.SetDest().op == RtlOp::kMem && !node.SetDest().children.empty()) {
        self(self, node.SetDest().children[0]);
      } else if (node.SetDest().op != RtlOp::kReg) {
        self(self, node.SetDest());
      }
      self(self, node.SetSrc());
      return;
    }
    if (node.op == RtlOp::kClobber) {
      return;
    }
    for (const RtlExpr& ch : node.children) {
      self(self, ch);
    }
  };
  auto walk_defs = [&](const RtlExpr& pat) {
    auto handle = [&](const RtlExpr& elem) {
      if (elem.op == RtlOp::kSet && elem.children.size() == 2) {
        const RtlExpr& d = elem.SetDest();
        if (d.op == RtlOp::kReg) {
          insert_reg(d.RegNo(), d.mode, &out.defs);
        } else if (d.op != RtlOp::kMem) {
          const RtlExpr* cur = &d;
          while ((cur->op == RtlOp::kSubreg || cur->op == RtlOp::kStrictLowPart ||
                  cur->op == RtlOp::kZeroExtract || cur->op == RtlOp::kSignExtract) &&
                 !cur->children.empty()) {
            cur = &cur->children[0];
          }
          if (cur->op == RtlOp::kReg) {
            insert_reg(cur->RegNo(), cur->mode, &out.defs);
          }
        }
      } else if (elem.op == RtlOp::kClobber && !elem.children.empty()) {
        const RtlExpr* cur = &elem.children[0];
        while (cur->op == RtlOp::kSubreg && !cur->children.empty()) {
          cur = &cur->children[0];
        }
        if (cur->op == RtlOp::kReg) {
          insert_reg(cur->RegNo(), cur->mode, &out.defs);
        }
      }
    };
    if (pat.op == RtlOp::kParallel) {
      for (const RtlExpr& ch : pat.children) {
        handle(ch);
      }
    } else {
      handle(pat);
    }
  };
  walk_reads(walk_reads, insn.pn.pattern);
  for (const RtlExpr& fu : insn.pn.call_fusage) {
    walk_reads(walk_reads, fu);
    walk_defs(fu);
  }
  walk_defs(insn.pn.pattern);
  if (insn.kind == Insn::Kind::kCall) {
    for (int hr = 0; hr < kMipsFirstPseudoRegister; ++hr) {
      if (mm.CallUsed(hr)) {
        out.defs.insert(hr);
      }
    }
  }
  for (const RtlRegNote& note : insn.pn.reg_notes) {
    if (note.kind == RtlMachineMode::kRegDead && note.datum.op == RtlOp::kReg) {
      insert_reg(note.datum.RegNo(), note.datum.mode, &out.deaths);
    }
  }
  return out;
}

bool IsOutgoingCallArgFprToGprCopy(absl::Span<const Insn> block,
                                   absl::Span<const int> order_in_block, int copy_pos, int read_pos,
                                   int r, const MachineModel& mm) {
  if (copy_pos < 0 || read_pos <= copy_pos || read_pos >= static_cast<int>(order_in_block.size())) {
    return false;
  }
  const Insn& copy_insn = block[static_cast<size_t>(order_in_block[static_cast<size_t>(copy_pos)])];
  const RtlExpr* cs = SingleSetOf(copy_insn.pn.pattern);
  if (cs == nullptr || cs->SetDest().op != RtlOp::kReg || cs->SetSrc().op != RtlOp::kReg ||
      cs->SetDest().IsArgPointerReg() || cs->SetSrc().IsArgPointerReg() ||
      cs->SetDest().mode != cs->SetSrc().mode ||
      (cs->SetDest().mode != RtlMachineMode::kSF && cs->SetDest().mode != RtlMachineMode::kDF)) {
    return false;
  }
  const int r_gpr = cs->SetDest().RegNo();
  const int r_fpr = cs->SetSrc().RegNo();
  if (r_gpr < 0 || r_gpr >= kMipsFpRegFirst || r_fpr < kMipsFpRegFirst ||
      r_fpr >= kMipsFirstPseudoRegister) {
    return false;
  }
  const int fpr_nr = std::max(1, mm.HardRegNRegs(r_fpr, cs->SetSrc().mode));
  if (r < r_fpr || r >= r_fpr + fpr_nr) {
    return false;
  }
  const int gpr_nr = std::max(1, mm.HardRegNRegs(r_gpr, cs->SetDest().mode));
  if (r_gpr < kMipsArgRegFirst || r_gpr + gpr_nr - 1 > kMipsArgRegLast) {
    return false;
  }
  for (int p = copy_pos + 1; p <= read_pos; ++p) {
    const Insn& mid = block[static_cast<size_t>(order_in_block[static_cast<size_t>(p)])];
    if (mid.kind == Insn::Kind::kCall || InsnDefinesHardRegSpan(mid, r_gpr, gpr_nr, mm) ||
        (p < read_pos && InsnDefinesHardRegSpan(mid, r_fpr, fpr_nr, mm))) {
      return false;
    }
  }
  const int n_ord = static_cast<int>(order_in_block.size());
  for (int p = read_pos + 1; p < n_ord; ++p) {
    const Insn& after = block[static_cast<size_t>(order_in_block[static_cast<size_t>(p)])];
    if (after.kind == Insn::Kind::kCall) {
      if (PatternReadsHardRegSpan(after.pn.pattern, r_gpr, gpr_nr, mm)) {
        return true;
      }
      const bool fusage_uses_gpr = std::any_of(
          after.pn.call_fusage.begin(), after.pn.call_fusage.end(), [&](const RtlExpr& fu) {
            return fu.op == RtlOp::kUse && PatternReadsHardRegSpan(fu, r_gpr, gpr_nr, mm);
          });
      return fusage_uses_gpr;
    }
    if (after.kind == Insn::Kind::kJump || InsnDefinesHardRegSpan(after, r_gpr, gpr_nr, mm)) {
      break;
    }
  }
  return false;
}

bool IsCrossClassFprToGprCopyReloadInheritedRead(absl::Span<const Insn> block,
                                                 absl::Span<const int> order_in_block, int copy_pos,
                                                 int read_pos, int r, const MachineModel& mm,
                                                 bool allow_outgoing_call_arg_copy) {
  if (copy_pos < 0 || read_pos <= copy_pos || read_pos >= static_cast<int>(order_in_block.size())) {
    return false;
  }
  const Insn& copy_insn = block[static_cast<size_t>(order_in_block[static_cast<size_t>(copy_pos)])];
  const Insn& read_insn = block[static_cast<size_t>(order_in_block[static_cast<size_t>(read_pos)])];
  const RtlExpr* cs = SingleSetOf(copy_insn.pn.pattern);
  if (cs == nullptr || cs->SetDest().op != RtlOp::kReg || cs->SetSrc().op != RtlOp::kReg ||
      cs->SetDest().IsArgPointerReg() || cs->SetSrc().IsArgPointerReg() ||
      cs->SetDest().mode != cs->SetSrc().mode ||
      (cs->SetDest().mode != RtlMachineMode::kSF && cs->SetDest().mode != RtlMachineMode::kDF)) {
    return false;
  }
  const int r_gpr = cs->SetDest().RegNo();
  const int r_fpr = cs->SetSrc().RegNo();
  if (r_gpr < 0 || r_gpr >= kMipsFpRegFirst || r_fpr < kMipsFpRegFirst ||
      r_fpr >= kMipsFirstPseudoRegister) {
    return false;
  }
  const int fpr_nr = std::max(1, mm.HardRegNRegs(r_fpr, cs->SetSrc().mode));
  if (r < r_fpr || r >= r_fpr + fpr_nr) {
    return false;
  }
  const RtlExpr* rs = SingleSetOf(read_insn.pn.pattern);
  if (rs == nullptr || !IsFprOnlySchedRhsExpr(rs->SetSrc())) {
    return false;
  }
  const int gpr_nr = std::max(1, mm.HardRegNRegs(r_gpr, cs->SetDest().mode));
  for (int p = copy_pos + 1; p < read_pos; ++p) {
    const Insn& mid = block[static_cast<size_t>(order_in_block[static_cast<size_t>(p)])];
    if (mid.kind == Insn::Kind::kCall || InsnDefinesHardRegSpan(mid, r_gpr, gpr_nr, mm) ||
        InsnDefinesHardRegSpan(mid, r_fpr, fpr_nr, mm)) {
      return false;
    }
  }
  // Per `calls.c:1843-1908` (`expand_call`) and `config/mips/mips.h:1881-1886,
  // 1915` (`GP_ARG_FIRST..GP_ARG_LAST`), when `copy_insn` already precedes
  // `read_insn` in `.13.sched2` (`!allow_outgoing_call_arg_copy`), an outgoing
  // ABI register-parameter move into `$a0..$a3` (`4..7`) carrying `(REG_DEAD r)`
  // is a `sched2`-hoisted outgoing call-arg copy whose `REG_DEAD` must be
  // un-inverted; whereas when `read_insn` preceded `copy_insn` in `.13.sched2`
  // and `sched1` had hoisted `copy_insn` ahead of `read_insn`
  // (`allow_outgoing_call_arg_copy`, `local-alloc.c:703-857`
  // `optimize_reg_copy_1` + `reload1.c:5186-5258` `choose_reload_regs`),
  // `reload()` inheritance holds.
  return allow_outgoing_call_arg_copy ||
         !IsOutgoingCallArgFprToGprCopy(block, order_in_block, copy_pos, read_pos, r, mm);
}

bool IsSpillStoreCopyReloadInheritedRead(absl::Span<const Insn> block,
                                         absl::Span<const int> order_in_block, int store_pos,
                                         int copy_pos, int r, const MachineModel& mm) {
  if (store_pos < 0 || copy_pos <= store_pos ||
      copy_pos >= static_cast<int>(order_in_block.size())) {
    return false;
  }
  const Insn& store_insn =
      block[static_cast<size_t>(order_in_block[static_cast<size_t>(store_pos)])];
  const Insn& copy_insn = block[static_cast<size_t>(order_in_block[static_cast<size_t>(copy_pos)])];
  const std::optional<StackSlotAccess> st =
      TryParsePlainStackSlotMove(store_insn, /*allow_fp_base=*/true);
  if (!st.has_value() || !st->is_store) {
    return false;
  }
  const int src_r = st->regno;
  if (src_r < 2 || src_r >= kMipsFirstPseudoRegister || src_r == 28 ||
      src_r == kMipsStackPointerRegno || src_r == 31) {
    return false;
  }
  const int src_nr = std::max(1, mm.HardRegNRegs(src_r, st->key.mode));
  if (r < src_r || r >= src_r + src_nr) {
    return false;
  }
  const RtlExpr* cs = SingleSetOf(copy_insn.pn.pattern);
  const bool is_reg_copy_to_scratch =
      cs != nullptr && cs->SetDest().op == RtlOp::kReg && cs->SetSrc().op == RtlOp::kReg &&
      !cs->SetDest().IsArgPointerReg() && !cs->SetSrc().IsArgPointerReg() &&
      !cs->SetDest().flags.integrated && cs->SetDest().mode == st->key.mode &&
      cs->SetSrc().mode == st->key.mode && cs->SetSrc().RegNo() == src_r;
  if (!is_reg_copy_to_scratch) {
    // Mirrors `reload1.c:5276-5356, 5733-5751` (`choose_reload_regs` /
    // `emit_reload_insns` -> `find_equiv_reg`) + `config/mips/mips.h:1891-1911`
    // (`LIBCALL_VALUE` / `FUNCTION_VALUE_REGNO_P`): a call return-value copy
    // store into a spilled pseudo's stack slot `(set (mem:M [sp/fp+off]) (reg:M
    // src_r))` keeps `(REG_DEAD (reg:M src_r))` from `.08.lreg`, while
    // subsequent same-block reads of that spilled pseudo before `src_r` or the
    // slot is overwritten directly inherit `src_r` without a separate
    // reg-to-reg copy or `REG_DEAD`.
    const bool is_call_ret_reg = (src_r == 2 || src_r == 3 || src_r == 32 || src_r == 34);
    if (!is_call_ret_reg || copy_insn.kind != Insn::Kind::kInsn ||
        copy_insn.pn.pattern.op == RtlOp::kUse || copy_insn.pn.pattern.op == RtlOp::kClobber) {
      return false;
    }
    bool store_has_exact_dead = false;
    for (const RtlRegNote& note : store_insn.pn.reg_notes) {
      if (note.kind == RtlMachineMode::kRegDead && note.datum.IsHardReg() &&
          note.datum.RegNo() == src_r && note.datum.mode == st->key.mode) {
        store_has_exact_dead = true;
        break;
      }
    }
    if (!store_has_exact_dead) {
      return false;
    }
    for (const RtlRegNote& note : copy_insn.pn.reg_notes) {
      if (note.kind == RtlMachineMode::kRegDead && note.datum.IsHardReg()) {
        const int nr = note.datum.RegNo();
        const int nnr = std::max(1, mm.HardRegNRegs(nr, note.datum.mode));
        if (nr < src_r + src_nr && src_r < nr + nnr) {
          return false;
        }
      }
    }
    bool defined_by_prior_call = false;
    for (int p = store_pos - 1; p >= 0; --p) {
      const Insn& prev = block[static_cast<size_t>(order_in_block[static_cast<size_t>(p)])];
      if (prev.kind == Insn::Kind::kCall) {
        defined_by_prior_call = InsnDefinesHardRegSpan(prev, src_r, src_nr, mm);
        break;
      }
      if (InsnDefinesHardRegSpan(prev, src_r, src_nr, mm)) {
        return false;
      }
    }
    if (!defined_by_prior_call) {
      return false;
    }
    for (int p = store_pos + 1; p < copy_pos; ++p) {
      const Insn& mid = block[static_cast<size_t>(order_in_block[static_cast<size_t>(p)])];
      if (mid.kind == Insn::Kind::kCall || InsnDefinesHardRegSpan(mid, src_r, src_nr, mm)) {
        return false;
      }
      if (const std::optional<StackSlotAccess> ma =
              TryParsePlainStackSlotMove(mid, /*allow_fp_base=*/true);
          ma.has_value() && ma->is_store && ma->key.base_regno == st->key.base_regno &&
          ma->key.offset == st->key.offset) {
        return false;
      }
    }
    // Confirm the stored stack slot is actually read back in `block` (proving a
    // spilled-pseudo slot rather than a write-only outgoing call-arg store).
    bool slot_read_later = false;
    for (int p = store_pos + 1; p < static_cast<int>(order_in_block.size()); ++p) {
      const Insn& later = block[static_cast<size_t>(order_in_block[static_cast<size_t>(p)])];
      if (const std::optional<StackSlotAccess> la =
              TryParsePlainStackSlotMove(later, /*allow_fp_base=*/true);
          la.has_value() && !la->is_store && la->key.base_regno == st->key.base_regno &&
          la->key.offset == st->key.offset) {
        slot_read_later = true;
        break;
      }
    }
    return slot_read_later;
  }
  const int rel_r = cs->SetDest().RegNo();
  if (rel_r == src_r || rel_r < 2 || rel_r >= kMipsFirstPseudoRegister || !mm.CallUsed(rel_r) ||
      (src_r < kMipsFpRegFirst) != (rel_r < kMipsFpRegFirst)) {
    return false;
  }
  for (int p = 0; p < store_pos; ++p) {
    if (InsnDefinesHardRegSpan(block[static_cast<size_t>(order_in_block[static_cast<size_t>(p)])],
                               src_r, src_nr, mm)) {
      return false;
    }
  }
  if (!HasNoEquivOrEqualNotes(copy_insn)) {
    return false;
  }
  const int rel_nr = std::max(1, mm.HardRegNRegs(rel_r, st->key.mode));
  for (int p = store_pos + 1; p < copy_pos; ++p) {
    const Insn& mid = block[static_cast<size_t>(order_in_block[static_cast<size_t>(p)])];
    if (mid.kind == Insn::Kind::kCall || InsnDefinesHardRegSpan(mid, src_r, src_nr, mm) ||
        InsnDefinesHardRegSpan(mid, rel_r, rel_nr, mm)) {
      return false;
    }
    if (const std::optional<StackSlotAccess> ma =
            TryParsePlainStackSlotMove(mid, /*allow_fp_base=*/true);
        ma.has_value() && ma->is_store && ma->key.base_regno == st->key.base_regno &&
        ma->key.offset == st->key.offset) {
      return false;
    }
  }
  for (int p = copy_pos + 1; p < static_cast<int>(order_in_block.size()); ++p) {
    const Insn& after = block[static_cast<size_t>(order_in_block[static_cast<size_t>(p)])];
    if (after.kind == Insn::Kind::kCall) {
      return false;
    }
    if (InsnReadsHardRegSpan(after, rel_r, rel_nr, mm)) {
      return after.pn.pattern.op != RtlOp::kUse && after.pn.pattern.op != RtlOp::kClobber;
    }
    if (InsnDefinesHardRegSpan(after, rel_r, rel_nr, mm)) {
      return false;
    }
  }
  return false;
}

bool SameAddrIgnoringRegNames(const RtlExpr& a, const RtlExpr& b) {
  if (a.op != b.op || a.mode != b.mode || a.children.size() != b.children.size()) {
    return false;
  }
  if (a.op == RtlOp::kReg) {
    return a.IsArgPointerReg() == b.IsArgPointerReg() &&
           (a.IsArgPointerReg() || a.RegNo() == b.RegNo());
  }
  if (a.int_val != b.int_val || a.int_val_high != b.int_val_high || a.str_val != b.str_val) {
    return false;
  }
  for (size_t i = 0; i < a.children.size(); ++i) {
    if (!SameAddrIgnoringRegNames(a.children[i], b.children[i])) {
      return false;
    }
  }
  return true;
}

RtlExpr NormalizeMemForRegEquivMatchBounds(const RtlExpr& mem,
                                           const PostReloadStackBounds& bounds) {
  if (!bounds.valid || mem.op != RtlOp::kMem || mem.children.empty()) {
    return mem;
  }
  const int elim_to_reg =
      bounds.frame_pointer_needed ? kMipsFramePointerRegno : kMipsStackPointerRegno;
  const std::optional<int64_t> off = ExtractStackBaseOffset(mem.children[0], elim_to_reg);
  if (!off.has_value()) {
    return mem;
  }
  RtlExpr out = mem;
  if (*off >= bounds.frame_size) {
    const int64_t arg_off = *off - bounds.frame_size;
    out.children[0] = (arg_off == 0) ? RtlExpr::MakeArgPointerReg()
                                     : RtlExpr::MakeBinary(RtlOp::kPlus, RtlMachineMode::kSi,
                                                           RtlExpr::MakeArgPointerReg(),
                                                           RtlExpr::MakeConstInt(arg_off));
    return out;
  }
  if (!bounds.frame_pointer_needed && (*off >= bounds.starting_frame_offset || *off < 0)) {
    RtlExpr fp_reg = RtlExpr::MakeReg(RtlMachineMode::kSi, kMipsFramePointerRegno);
    fp_reg.str_val = "$fp";
    out.children[0] = (*off == 0)
                          ? std::move(fp_reg)
                          : RtlExpr::MakeBinary(RtlOp::kPlus, RtlMachineMode::kSi,
                                                std::move(fp_reg), RtlExpr::MakeConstInt(*off));
    return out;
  }
  return out;
}

bool SameMemSlotIgnoringRegNamesBounds(const RtlExpr& a, const RtlExpr& b,
                                       const PostReloadStackBounds& bounds) {
  if (a.op != RtlOp::kMem || b.op != RtlOp::kMem || a.mode != b.mode || a.children.empty() ||
      b.children.empty()) {
    return false;
  }
  if (SameAddrIgnoringRegNames(a.children[0], b.children[0])) {
    return true;
  }
  const RtlExpr na = NormalizeMemForRegEquivMatchBounds(a, bounds);
  const RtlExpr nb = NormalizeMemForRegEquivMatchBounds(b, bounds);
  return !na.children.empty() && !nb.children.empty() &&
         SameAddrIgnoringRegNames(na.children[0], nb.children[0]);
}

bool ValidateEquivMemForPostReloadGate(absl::Span<const Insn> seq, absl::Span<const int> orig_ids,
                                       int start_idx, int target_reg, const RtlExpr& mem_expr,
                                       const RegFacts& facts_s2, const MachineModel& mm,
                                       const PostReloadStackBounds& stack_bounds,
                                       const absl::btree_set<int>& excluded_prologue_orig_ids,
                                       bool track_spilled_output_reload) {
  if (mem_expr.op != RtlOp::kMem || mem_expr.children.empty() || mem_expr.flags.volatil) {
    return false;
  }
  absl::btree_set<int> addr_regs;
  auto insert_span = [&](int r, RtlMachineMode mode, absl::btree_set<int>* s) {
    if (r < 0 || r >= kMipsFirstPseudoRegister) {
      return;
    }
    const int nr = mm.HardRegNRegs(r, mode);
    for (int k = 0; k < nr; ++k) {
      s->insert(r + k);
    }
  };
  auto collect_addr = [&](auto& self, const RtlExpr& node) -> void {
    if (node.op == RtlOp::kReg) {
      insert_span(node.RegNo(), node.mode, &addr_regs);
      return;
    }
    for (const RtlExpr& ch : node.children) {
      self(self, ch);
    }
  };
  collect_addr(collect_addr, mem_expr.children[0]);

  const absl::btree_set<int64_t> reload_only_slot_offsets =
      CollectProvenReloadOnlySlotOffsets(seq, stack_bounds);

  auto store_modifies_equiv = [&](const RtlExpr& pat) -> bool {
    bool modified = false;
    auto check_elem = [&](const RtlExpr& elem) {
      if (modified) {
        return;
      }
      if ((elem.op != RtlOp::kSet && elem.op != RtlOp::kClobber) || elem.children.empty()) {
        return;
      }
      const RtlExpr& dest = elem.children[0];
      if (dest.op == RtlOp::kMem) {
        int64_t dest_off = 0;
        if (!dest.children.empty() && TryExtractPlainStackSlotOffset(dest.children[0], &dest_off) &&
            reload_only_slot_offsets.contains(dest_off)) {
          return;
        }
        if (TrueDependence(dest, mem_expr, facts_s2, Phase::kSched2) ||
            PreReloadDistinctStackBasesConflict(dest, mem_expr, stack_bounds)) {
          modified = true;
        }
        return;
      }
      const RtlExpr* inner = &dest;
      while ((inner->op == RtlOp::kSubreg || inner->op == RtlOp::kStrictLowPart ||
              inner->op == RtlOp::kZeroExtract || inner->op == RtlOp::kSignExtract) &&
             !inner->children.empty()) {
        inner = &inner->children[0];
      }
      if (inner->op == RtlOp::kReg && inner->RegNo() >= 0 &&
          inner->RegNo() < kMipsFirstPseudoRegister) {
        const int nr = mm.HardRegNRegs(inner->RegNo(), inner->mode);
        for (int k = 0; k < nr; ++k) {
          if (addr_regs.contains(inner->RegNo() + k)) {
            modified = true;
            return;
          }
        }
      }
    };
    if (pat.op == RtlOp::kParallel) {
      for (const RtlExpr& ch : pat.children) {
        check_elem(ch);
      }
    } else {
      check_elem(pat);
    }
    return modified;
  };

  const int n = static_cast<int>(seq.size());
  // If any address register already carries an inverted `(REG_DEAD ar)` before
  // `start_idx` with no intervening redefinition, `mem_expr` is obstructed in
  // `seq` just as if `(REG_DEAD ar)` appeared at or after `start_idx`.
  for (int ar : addr_regs) {
    for (int k = start_idx - 1; k >= 0; --k) {
      if (excluded_prologue_orig_ids.contains(orig_ids[static_cast<size_t>(k)])) {
        continue;
      }
      if (PatternDefinesHardRegSpan(seq[static_cast<size_t>(k)].pn.pattern, ar, 1, mm)) {
        break;
      }
      if (HasRegDeadNoteCovering(seq[static_cast<size_t>(k)].pn.reg_notes, ar, mm)) {
        return false;
      }
    }
  }
  const RtlMachineMode target_mode =
      (seq[static_cast<size_t>(start_idx)].pn.pattern.IsSet() &&
       seq[static_cast<size_t>(start_idx)].pn.pattern.children.size() == 2 &&
       seq[static_cast<size_t>(start_idx)].pn.pattern.SetDest().IsReg())
          ? seq[static_cast<size_t>(start_idx)].pn.pattern.SetDest().mode
          : RtlMachineMode::kNone;
  const int target_nregs = (target_mode != RtlMachineMode::kNone)
                               ? std::max(1, mm.HardRegNRegs(target_reg, target_mode))
                               : 1;
  std::optional<RtlExpr> tracked_spill_mem;
  int64_t tracked_spill_off = 0;
  bool target_reg_redefined = false;
  for (int j = start_idx; j < n; ++j) {
    if (excluded_prologue_orig_ids.contains(orig_ids[static_cast<size_t>(j)])) {
      continue;
    }
    if (j > start_idx) {
      if (tracked_spill_mem.has_value()) {
        for (const RtlRegNote& note : seq[static_cast<size_t>(j)].pn.reg_notes) {
          if (note.kind == RtlMachineMode::kRegDead && note.datum == *tracked_spill_mem) {
            return true;
          }
        }
        const auto acc = TryParsePlainStackSlotMove(seq[static_cast<size_t>(j)],
                                                    stack_bounds.frame_pointer_needed);
        if (acc.has_value() && acc->is_store && acc->key.offset == tracked_spill_off) {
          return false;
        }
      } else {
        if (HasRegDeadNoteCovering(seq[static_cast<size_t>(j)].pn.reg_notes, target_reg, mm)) {
          return true;
        }
        // Mirrors `local-alloc.c:1051-1055` + `reload1.c:658-675`: a pseudo loaded
        // from `mem_expr` and output-spilled to a reload-only stack slot dies at
        // `(REG_DEAD <spill_mem>)`; tracking that window lets `PreservesMemEquivValidity`
        // reject Stage 3 reorderings that move an address/memory invalidator out of
        // the spilled pseudo's lifetime and falsely enable `REG_EQUIV (mem_expr)`.
        if (track_spilled_output_reload && !target_reg_redefined &&
            target_mode != RtlMachineMode::kNone) {
          const auto acc = TryParsePlainStackSlotMove(seq[static_cast<size_t>(j)],
                                                      stack_bounds.frame_pointer_needed);
          if (acc.has_value() && acc->is_store && acc->regno == target_reg &&
              acc->key.mode == target_mode && reload_only_slot_offsets.contains(acc->key.offset) &&
              !stack_bounds.caller_save_slot_offsets.contains(acc->key.offset)) {
            tracked_spill_mem = seq[static_cast<size_t>(j)].pn.pattern.SetDest();
            tracked_spill_off = acc->key.offset;
            continue;
          }
          if (PatternDefinesHardRegSpan(seq[static_cast<size_t>(j)].pn.pattern, target_reg,
                                        target_nregs, mm)) {
            target_reg_redefined = true;
          }
        }
      }
    }
    if (j > start_idx && IsReloadOnlyInputLoadMove(seq[static_cast<size_t>(j)], stack_bounds,
                                                   reload_only_slot_offsets)) {
      continue;
    }
    if (seq[static_cast<size_t>(j)].kind == Insn::Kind::kCall && !mem_expr.flags.unchanging &&
        !seq[static_cast<size_t>(j)].is_const_call) {
      return false;
    }
    if (store_modifies_equiv(seq[static_cast<size_t>(j)].pn.pattern)) {
      return false;
    }
    for (const RtlRegNote& note : seq[static_cast<size_t>(j)].pn.reg_notes) {
      if (note.kind == RtlMachineMode::kRegDead && note.datum.op == RtlOp::kReg &&
          note.datum.RegNo() >= 0 && note.datum.RegNo() < kMipsFirstPseudoRegister) {
        const int nr = mm.HardRegNRegs(note.datum.RegNo(), note.datum.mode);
        for (int k = 0; k < nr; ++k) {
          if (addr_regs.contains(note.datum.RegNo() + k)) {
            return false;
          }
        }
      }
    }
  }
  return false;
}

bool MemrefUsedBetweenForPostReloadGate(absl::Span<const Insn> seq, absl::Span<const int> orig_ids,
                                        int start_idx, int end_idx, const RtlExpr& mem_expr,
                                        const RegFacts& facts_s2,
                                        const PostReloadStackBounds& stack_bounds,
                                        const absl::btree_set<int>& excluded_prologue_orig_ids) {
  auto is_sp_addressed = [](const RtlExpr& m) {
    if (m.op != RtlOp::kMem || m.children.empty()) {
      return false;
    }
    const RtlExpr& addr = m.children[0];
    return (addr.op == RtlOp::kReg && addr.RegNo() == kMipsStackPointerRegno) ||
           (addr.op == RtlOp::kPlus && addr.children.size() == 2 &&
            addr.children[0].op == RtlOp::kReg &&
            addr.children[0].RegNo() == kMipsStackPointerRegno);
  };
  const bool store_uses_sp = !stack_bounds.valid && is_sp_addressed(mem_expr);
  const absl::btree_set<int64_t> reload_only_slot_offsets =
      CollectProvenReloadOnlySlotOffsets(seq, stack_bounds);
  bool used = false;
  auto walk = [&](auto& self, const RtlExpr& node) -> void {
    if (used) {
      return;
    }
    if (node.op == RtlOp::kMem) {
      int64_t node_off = 0;
      if (!node.children.empty() && TryExtractPlainStackSlotOffset(node.children[0], &node_off) &&
          reload_only_slot_offsets.contains(node_off)) {
        return;
      }
      if ((store_uses_sp && is_sp_addressed(node)) ||
          PreReloadDistinctStackBasesConflict(mem_expr, node, stack_bounds) ||
          TrueDependence(mem_expr, node, facts_s2, Phase::kSched2) ||
          AntiDependence(node, mem_expr, facts_s2, Phase::kSched2)) {
        used = true;
        return;
      }
    }
    if (node.op == RtlOp::kSet && node.children.size() == 2 && node.SetDest().op == RtlOp::kMem) {
      if (!node.SetDest().children.empty()) {
        self(self, node.SetDest().children[0]);
      }
      self(self, node.SetSrc());
      return;
    }
    for (const RtlExpr& ch : node.children) {
      self(self, ch);
    }
  };
  for (int j = start_idx + 1; j < end_idx && !used; ++j) {
    if (excluded_prologue_orig_ids.contains(orig_ids[static_cast<size_t>(j)]) ||
        IsReloadOnlyInputLoadMove(seq[static_cast<size_t>(j)], stack_bounds,
                                  reload_only_slot_offsets)) {
      continue;
    }
    walk(walk, seq[static_cast<size_t>(j)].pn.pattern);
  }
  return used;
}

bool HasMatchingMemRegEquivNote(const Insn& insn, const RtlExpr& target_mem,
                                const PostReloadStackBounds& stack_bounds) {
  for (const RtlRegNote& note : insn.pn.reg_notes) {
    if (note.kind == RtlMachineMode::kRegEquiv &&
        SameMemSlotIgnoringRegNamesBounds(note.datum, target_mem, stack_bounds)) {
      return true;
    }
  }
  return false;
}

int FindUniqueInitPosForStoreInSeq(absl::Span<const Insn> seq, int store_pos, int target_reg,
                                   const MachineModel& mm) {
  for (int j = store_pos - 1; j >= 0; --j) {
    const Insn& jinsn = seq[static_cast<size_t>(j)];
    if (jinsn.kind == Insn::Kind::kCall) {
      return -1;
    }
    const InsnRegReadDefDeaths jinfo = CollectInsnRegReadDefDeaths(jinsn, mm);
    if (!jinfo.defs.contains(target_reg)) {
      continue;
    }
    const bool is_multiset_rmw = jinfo.reads.contains(target_reg) &&
                                 !HasRegDeadNoteCovering(jinsn.pn.reg_notes, target_reg, mm);
    const RtlExpr* jset = SingleSetOf(jinsn.pn.pattern);
    if (!is_multiset_rmw && jset != nullptr && jset->children.size() == 2 &&
        jset->SetDest().op == RtlOp::kReg && !jset->SetDest().IsArgPointerReg() &&
        jset->SetDest().RegNo() == target_reg) {
      return j;
    }
    return -1;
  }
  return -1;
}

bool HasLoadEquivInvalidatorMovedIntoWindow(
    int oid, const RtlExpr& mem_src, int dst_r, int prologue_end, int epilogue_begin,
    absl::Span<const Insn> base_block, absl::Span<const int> cand_in_base,
    absl::Span<const int> pos_in_cand, absl::Span<const InsnRegReadDefDeaths> insn_info,
    const RegFacts& facts_s2, const MachineModel& mm, const PostReloadStackBounds& stack_bounds,
    const absl::btree_set<int>& excluded_orig_ids, bool allow_moved_store_invalidator) {
  if (mem_src.op != RtlOp::kMem || mem_src.children.empty() || mem_src.flags.volatil) {
    return false;
  }
  const int load_pos = pos_in_cand[static_cast<size_t>(oid)];
  int cand_dst_death_pos = -1;
  for (int p = load_pos + 1; p < epilogue_begin; ++p) {
    const int oi = cand_in_base[static_cast<size_t>(p)];
    if (insn_info[static_cast<size_t>(oi)].deaths.contains(dst_r) ||
        insn_info[static_cast<size_t>(oi)].defs.contains(dst_r)) {
      cand_dst_death_pos = p;
      break;
    }
  }
  int base_dst_death_pos = -1;
  for (int b = oid + 1; b < epilogue_begin; ++b) {
    if (insn_info[static_cast<size_t>(b)].deaths.contains(dst_r) ||
        insn_info[static_cast<size_t>(b)].defs.contains(dst_r)) {
      base_dst_death_pos = b;
      break;
    }
  }
  absl::btree_set<int> addr_regs;
  mem_src.children[0].Visit([&](const RtlExpr& node) {
    if (node.op == RtlOp::kReg && node.RegNo() >= 0 && node.RegNo() < kMipsFirstPseudoRegister) {
      const int nr = std::max(1, mm.HardRegNRegs(node.RegNo(), node.mode));
      for (int k = 0; k < nr; ++k) {
        addr_regs.insert(node.RegNo() + k);
      }
    }
  });
  auto store_modifies_mem = [&](const RtlExpr& pat) -> bool {
    bool modified = false;
    auto check_part = [&](const RtlExpr& p) {
      if (modified) {
        return;
      }
      if ((p.op == RtlOp::kSet || p.op == RtlOp::kClobber) && !p.children.empty() &&
          p.children[0].op == RtlOp::kMem) {
        if (TrueDependence(p.children[0], mem_src, facts_s2, Phase::kSched2) ||
            PreReloadDistinctStackBasesConflict(p.children[0], mem_src, stack_bounds)) {
          modified = true;
        }
      }
    };
    if (pat.op == RtlOp::kParallel) {
      for (const RtlExpr& sub : pat.children) {
        check_part(sub);
      }
    } else {
      check_part(pat);
    }
    return modified;
  };
  for (int d = prologue_end; d < epilogue_begin; ++d) {
    if (excluded_orig_ids.contains(d)) {
      continue;
    }
    const bool was_in_base_window =
        (d >= oid) && (base_dst_death_pos < 0 || d < base_dst_death_pos);
    if (was_in_base_window) {
      continue;
    }
    const int d_pos = pos_in_cand[static_cast<size_t>(d)];
    if (d_pos < load_pos || (cand_dst_death_pos >= 0 && d_pos >= cand_dst_death_pos)) {
      continue;
    }
    for (int dead_r : insn_info[static_cast<size_t>(d)].deaths) {
      if (addr_regs.contains(dead_r)) {
        return true;
      }
    }
    if (base_dst_death_pos >= 0 && d >= base_dst_death_pos) {
      for (int def_r : insn_info[static_cast<size_t>(d)].defs) {
        if (addr_regs.contains(def_r)) {
          return true;
        }
      }
      const Insn& d_insn = base_block[static_cast<size_t>(d)];
      if (!mem_src.flags.unchanging) {
        if (d_insn.kind == Insn::Kind::kCall && !d_insn.pn.pattern.flags.unchanging) {
          return true;
        }
        if (allow_moved_store_invalidator && store_modifies_mem(d_insn.pn.pattern)) {
          return true;
        }
      }
    }
  }
  return false;
}

bool HasStoreEquivInvalidatorMovedIntoWindow(
    int store_oid, int init_pos, const RtlExpr& mem_dst, int prologue_end, int epilogue_begin,
    absl::Span<const Insn> base_block, absl::Span<const int> cand_in_base,
    absl::Span<const int> pos_in_cand, absl::Span<const InsnRegReadDefDeaths> insn_info,
    const RegFacts& facts_s2, const MachineModel& mm, const PostReloadStackBounds& stack_bounds,
    const absl::btree_set<int>& excluded_orig_ids) {
  if (init_pos < 0 || mem_dst.op != RtlOp::kMem || mem_dst.children.empty() ||
      mem_dst.flags.volatil) {
    return false;
  }
  const int store_pos = pos_in_cand[static_cast<size_t>(store_oid)];
  const int init_oid = cand_in_base[static_cast<size_t>(init_pos)];
  if (store_pos <= init_pos) {
    return false;
  }
  absl::btree_set<int> addr_regs;
  mem_dst.children[0].Visit([&](const RtlExpr& node) {
    if (node.op == RtlOp::kReg && node.RegNo() >= 0 && node.RegNo() < kMipsFirstPseudoRegister) {
      const int nr = std::max(1, mm.HardRegNRegs(node.RegNo(), node.mode));
      for (int k = 0; k < nr; ++k) {
        addr_regs.insert(node.RegNo() + k);
      }
    }
  });
  for (int d = prologue_end; d < epilogue_begin; ++d) {
    if (excluded_orig_ids.contains(d)) {
      continue;
    }
    const bool was_in_base_window = (init_oid < store_oid) && (d >= init_oid && d < store_oid);
    if (was_in_base_window) {
      continue;
    }
    const int d_pos = pos_in_cand[static_cast<size_t>(d)];
    if (d_pos < init_pos || d_pos >= store_pos) {
      continue;
    }
    for (int r : insn_info[static_cast<size_t>(d)].defs) {
      if (addr_regs.contains(r)) {
        return true;
      }
    }
    for (int r : insn_info[static_cast<size_t>(d)].deaths) {
      if (addr_regs.contains(r)) {
        return true;
      }
    }
    const Insn& d_insn = base_block[static_cast<size_t>(d)];
    if (d_insn.kind == Insn::Kind::kCall && !mem_dst.flags.unchanging) {
      return true;
    }
    bool mem_conflict = false;
    d_insn.pn.pattern.Visit([&](const RtlExpr& node) {
      if (!mem_conflict && node.op == RtlOp::kMem &&
          (TrueDependence(node, mem_dst, facts_s2, Phase::kSched2) ||
           TrueDependence(mem_dst, node, facts_s2, Phase::kSched2) ||
           AntiDependence(node, mem_dst, facts_s2, Phase::kSched2) ||
           PreReloadDistinctStackBasesConflict(node, mem_dst, stack_bounds))) {
        mem_conflict = true;
      }
    });
    if (mem_conflict) {
      return true;
    }
  }
  return false;
}

std::vector<Stage0MemEquivAddition> CollectSched2ObstructedMemRegEquivAdditions(
    absl::Span<const Insn> base_block, absl::Span<const Insn> cand_seq,
    absl::Span<const int> cand_in_base, int prologue_end, int epilogue_begin,
    const absl::btree_set<int>& live_at_end_s2, const RegFacts& facts_s2, const MachineModel& mm,
    const PostReloadStackBounds& stack_bounds,
    const absl::btree_set<int>& excluded_prologue_body_indices,
    const absl::btree_set<int>& split_rmw_orig_ids) {
  std::vector<Stage0MemEquivAddition> additions;
  const int n = static_cast<int>(base_block.size());
  std::vector<int> base_ids(static_cast<size_t>(n));
  std::vector<int> pos_in_cand(static_cast<size_t>(n), -1);
  for (int i = 0; i < n; ++i) {
    base_ids[static_cast<size_t>(i)] = i;
    pos_in_cand[static_cast<size_t>(cand_in_base[static_cast<size_t>(i)])] = i;
  }
  absl::btree_set<int> excluded_prologue_orig_ids;
  for (int i = 0; i < prologue_end; ++i) {
    excluded_prologue_orig_ids.insert(i);
  }
  for (int rel : excluded_prologue_body_indices) {
    excluded_prologue_orig_ids.insert(prologue_end + rel);
  }

  const int64_t min_spill_off =
      stack_bounds.valid
          ? std::max(stack_bounds.starting_frame_offset, stack_bounds.min_valid_reload_spill_offset)
          : int64_t{0};
  absl::btree_map<StackSlotKey, int> first_store_pos;
  absl::btree_set<StackSlotKey> matched_spill_slots;
  for (int pos = prologue_end; pos < epilogue_begin; ++pos) {
    const int oid = cand_in_base[static_cast<size_t>(pos)];
    if (excluded_prologue_orig_ids.contains(oid)) {
      continue;
    }
    if (auto acc = TryParsePlainStackSlotMove(cand_seq[static_cast<size_t>(pos)]);
        acc.has_value()) {
      const bool in_spill_frame =
          !stack_bounds.valid ||
          (acc->key.offset >= min_spill_off && acc->key.offset < stack_bounds.frame_size);
      if (!in_spill_frame) {
        continue;
      }
      if (acc->is_store) {
        first_store_pos.try_emplace(acc->key, pos);
      } else if (const auto it = first_store_pos.find(acc->key);
                 it != first_store_pos.end() && it->second < pos) {
        matched_spill_slots.insert(acc->key);
      }
    }
  }

  std::vector<absl::btree_set<int>> call_arg_defs_in_cand(static_cast<size_t>(n));
  for (int ci = prologue_end; ci < epilogue_begin; ++ci) {
    if (cand_seq[static_cast<size_t>(ci)].kind != Insn::Kind::kCall) {
      continue;
    }
    absl::btree_set<int> needed;
    for (const RtlExpr& fu : cand_seq[static_cast<size_t>(ci)].pn.call_fusage) {
      CollectRegReads(fu, &needed);
    }
    for (int prev = ci - 1; prev >= prologue_end && !needed.empty(); --prev) {
      if (cand_seq[static_cast<size_t>(prev)].kind == Insn::Kind::kCall) {
        break;
      }
      const InsnRegReadDefDeaths info =
          CollectInsnRegReadDefDeaths(cand_seq[static_cast<size_t>(prev)], mm);
      for (int d : info.defs) {
        if (needed.contains(d)) {
          call_arg_defs_in_cand[static_cast<size_t>(prev)].insert(d);
          needed.erase(d);
        }
      }
    }
  }

  const HardRegLivenessSummary base_sum = ComputeHardRegLivenessSummary(
      base_block, base_ids, live_at_end_s2, facts_s2, mm, stack_bounds, excluded_prologue_orig_ids);
  const HardRegLivenessSummary cand_sum =
      ComputeHardRegLivenessSummary(cand_seq, cand_in_base, live_at_end_s2, facts_s2, mm,
                                    stack_bounds, excluded_prologue_orig_ids);

  auto is_allocatable_hard_reg = [&](int r) {
    return (r >= 2 && r <= 25) ||
           (r == kMipsFramePointerRegno && !stack_bounds.frame_pointer_needed) ||
           (r >= kMipsFpRegFirst && r <= kMipsFpRegLast);
  };
  auto is_matched_spill_mem = [&](const Insn& insn) {
    if (auto acc = TryParsePlainStackSlotMove(insn); acc.has_value()) {
      return matched_spill_slots.contains(acc->key);
    }
    return false;
  };
  const absl::btree_set<int64_t> cand_reload_only_slots =
      CollectProvenReloadOnlySlotOffsets(cand_seq, stack_bounds);
  auto substitute_spilled_base = [&](int mem_cpos, const RtlExpr& mem) -> RtlExpr {
    if (mem.op != RtlOp::kMem || mem.children.size() != 1) {
      return mem;
    }
    const RtlExpr& addr = mem.children[0];
    const bool is_bare_reg = addr.IsHardReg() && !addr.IsArgPointerReg();
    const bool is_plus_const = addr.op == RtlOp::kPlus && addr.children.size() == 2 &&
                               addr.children[0].IsHardReg() &&
                               !addr.children[0].IsArgPointerReg() && addr.children[1].IsConstInt();
    if (!is_bare_reg && !is_plus_const) {
      return mem;
    }
    const RtlExpr& base_reg = is_bare_reg ? addr : addr.children[0];
    const int r_base = base_reg.RegNo();
    if (!is_allocatable_hard_reg(r_base)) {
      return mem;
    }
    for (int prev = mem_cpos - 1; prev >= prologue_end; --prev) {
      const int prev_oid = cand_in_base[static_cast<size_t>(prev)];
      if (excluded_prologue_orig_ids.contains(prev_oid)) {
        continue;
      }
      const Insn& prev_insn = cand_seq[static_cast<size_t>(prev)];
      if (prev_insn.kind == Insn::Kind::kCall || prev_insn.kind == Insn::Kind::kJump) {
        break;
      }
      const InsnRegReadDefDeaths info = CollectInsnRegReadDefDeaths(prev_insn, mm);
      if (!info.defs.contains(r_base)) {
        continue;
      }
      if (!IsReloadOnlyInputLoadMove(prev_insn, stack_bounds, cand_reload_only_slots)) {
        break;
      }
      const auto acc = TryParsePlainStackSlotMove(prev_insn, stack_bounds.frame_pointer_needed);
      if (!acc.has_value() || acc->is_store || acc->regno != r_base ||
          acc->key.mode != base_reg.mode ||
          stack_bounds.caller_save_slot_offsets.contains(acc->key.offset)) {
        break;
      }
      RtlExpr out = mem;
      if (is_bare_reg) {
        out.children[0] = prev_insn.pn.pattern.SetSrc();
      } else {
        out.children[0].children[0] = prev_insn.pn.pattern.SetSrc();
      }
      return out;
    }
    return mem;
  };

  for (const auto& [oid, cv] : cand_sum.mem_equiv_valid) {
    if (!cv || oid < prologue_end || oid >= epilogue_begin ||
        excluded_prologue_orig_ids.contains(oid)) {
      continue;
    }
    const auto bit = base_sum.mem_equiv_valid.find(oid);
    const bool bv = (bit != base_sum.mem_equiv_valid.end()) && bit->second;
    const Insn& base_insn = base_block[static_cast<size_t>(oid)];
    const RtlExpr& pat = base_insn.pn.pattern;
    if (pat.op != RtlOp::kSet || pat.children.size() != 2 || is_matched_spill_mem(base_insn)) {
      continue;
    }
    const int cpos = pos_in_cand[static_cast<size_t>(oid)];
    if (cpos < prologue_end || cpos >= epilogue_begin) {
      continue;
    }

    if (pat.SetDest().op == RtlOp::kReg && !pat.SetDest().IsArgPointerReg() &&
        !pat.SetDest().flags.integrated && !pat.SetDest().flags.frame_related &&
        pat.SetSrc().op == RtlOp::kMem && !pat.SetSrc().children.empty() &&
        !pat.SetSrc().flags.volatil) {
      const int r = pat.SetDest().RegNo();
      bool death_is_split_rmw = false;
      if (bv && !split_rmw_orig_ids.empty()) {
        for (int q = cpos + 1; q < epilogue_begin; ++q) {
          const int q_orig = cand_in_base[static_cast<size_t>(q)];
          if (excluded_prologue_orig_ids.contains(q_orig)) {
            continue;
          }
          if (HasRegDeadNoteCovering(cand_seq[static_cast<size_t>(q)].pn.reg_notes, r, mm)) {
            death_is_split_rmw = split_rmw_orig_ids.contains(q_orig);
            break;
          }
          if (CollectInsnRegReadDefDeaths(cand_seq[static_cast<size_t>(q)], mm).defs.contains(r)) {
            break;
          }
        }
      }
      if (bv && !death_is_split_rmw) {
        continue;
      }
      if (!is_allocatable_hard_reg(r) ||
          call_arg_defs_in_cand[static_cast<size_t>(cpos)].contains(r)) {
        continue;
      }
      bool has_existing = false;
      for (const RtlRegNote& note : base_insn.pn.reg_notes) {
        if (note.kind == RtlMachineMode::kRegEquiv || note.kind == RtlMachineMode::kRegEqual ||
            note.kind == RtlMachineMode::kRegLibcall || note.kind == RtlMachineMode::kRegRetval) {
          has_existing = true;
          break;
        }
      }
      if (!has_existing) {
        additions.push_back(Stage0MemEquivAddition{
            .target_sched_idx = oid,
            .note =
                RtlRegNote{
                    .kind = RtlMachineMode::kRegEquiv,
                    .list_op = RtlOp::kExprList,
                    .datum = substitute_spilled_base(cpos, pat.SetSrc()),
                },
        });
      }
      continue;
    }

    if (pat.SetDest().op == RtlOp::kMem && !pat.SetDest().children.empty() &&
        !pat.SetDest().flags.volatil && pat.SetSrc().op == RtlOp::kReg &&
        !pat.SetSrc().IsArgPointerReg() && !pat.SetSrc().flags.integrated) {
      const int r = pat.SetSrc().RegNo();
      if (!is_allocatable_hard_reg(r)) {
        continue;
      }
      const int init_pos = FindUniqueInitPosForStoreInSeq(cand_seq, cpos, r, mm);
      if (init_pos < prologue_end || init_pos >= cpos) {
        continue;
      }
      const int init_orig = cand_in_base[static_cast<size_t>(init_pos)];
      if (bv && !split_rmw_orig_ids.contains(init_orig) && !split_rmw_orig_ids.contains(oid)) {
        continue;
      }
      if (excluded_prologue_orig_ids.contains(init_orig) ||
          call_arg_defs_in_cand[static_cast<size_t>(init_pos)].contains(r)) {
        continue;
      }
      const Insn& init_insn = base_block[static_cast<size_t>(init_orig)];
      const RtlExpr& ipat = init_insn.pn.pattern;
      const RtlExpr* iset = SingleSetOf(ipat);
      if (iset == nullptr || iset->children.size() != 2 || iset->SetDest().op != RtlOp::kReg ||
          iset->SetDest().mode != pat.SetSrc().mode || iset->SetDest().flags.integrated ||
          iset->SetDest().flags.frame_related) {
        continue;
      }
      const RtlExpr store_mem = substitute_spilled_base(cpos, pat.SetDest());
      if (HasMatchingMemRegEquivNote(init_insn, store_mem, stack_bounds)) {
        continue;
      }
      additions.push_back(Stage0MemEquivAddition{
          .target_sched_idx = init_orig,
          .note =
              RtlRegNote{
                  .kind = RtlMachineMode::kRegEquiv,
                  .list_op = RtlOp::kExprList,
                  .datum = UneliminateMemForRegEquivNoteIfNeeded(store_mem, ipat, stack_bounds),
              },
      });
    }
  }
  return additions;
}

}  // namespace detail

PostReloadStackBounds ComputePostReloadStackBounds(const RtlControlFlowGraph& cfg,
                                                   const MachineModel& mm,
                                                   const RtlControlFlowGraph* live_cfg) {
  PostReloadStackBounds bounds;
  if (cfg.rpo_blocks.empty()) {
    return bounds;
  }
  const RtlControlFlowGraph& liveness_src = (live_cfg != nullptr) ? *live_cfg : cfg;
  const size_t num_blocks = cfg.rpo_blocks.size();
  std::vector<std::vector<RtlPatternAndNotes>> parsed_blocks(num_blocks);
  bool any_call = !cfg.sideband.is_leaf_function;
  int64_t max_call_arg_bytes = 0;
  bool saw_fp_setup = cfg.sideband.frame_pointer_needed;
  for (size_t b = 0; b < num_blocks; ++b) {
    const RtlBasicBlock& blk = cfg.rpo_blocks[b];
    parsed_blocks[b].reserve(blk.instructions.size());
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      auto parsed = ParsePatternAndNotes(blk.instructions[i]);
      if (!parsed.ok()) {
        continue;
      }
      if (i < blk.rtl_insns.size() && blk.rtl_insns[i].has_explicit_call_fusage &&
          !parsed->has_explicit_call_fusage) {
        parsed->has_explicit_call_fusage = true;
        parsed->call_fusage = blk.rtl_insns[i].call_fusage;
      }
      if (b == 0 && IsPrologueFpSetup(parsed->pattern)) {
        saw_fp_setup = true;
      }
      auto scan_call_arg_bytes = [&](const RtlExpr& e) {
        if (e.op == RtlOp::kCall && e.children.size() >= 2 &&
            e.children[1].op == RtlOp::kConstInt) {
          any_call = true;
          max_call_arg_bytes = std::max(max_call_arg_bytes, e.children[1].int_val);
        } else if (e.op == RtlOp::kSet && e.children.size() == 2 && e.SetSrc().op == RtlOp::kCall &&
                   e.SetSrc().children.size() >= 2 &&
                   e.SetSrc().children[1].op == RtlOp::kConstInt) {
          any_call = true;
          max_call_arg_bytes = std::max(max_call_arg_bytes, e.SetSrc().children[1].int_val);
        } else if (e.op == RtlOp::kCall || e.op == RtlOp::kCallInsn) {
          any_call = true;
        }
      };
      if (parsed->pattern.op == RtlOp::kParallel) {
        for (const RtlExpr& ch : parsed->pattern.children) {
          scan_call_arg_bytes(ch);
        }
      } else {
        scan_call_arg_bytes(parsed->pattern);
      }
      parsed_blocks[b].push_back(std::move(*parsed));
    }
  }

  const PostReloadFrameSlotClassification slots =
      ClassifyPostReloadFrameSlots(cfg, parsed_blocks, mm.Target64Bit(), mm.TargetFloat64());
  bounds.valid = true;
  bounds.frame_pointer_needed = saw_fp_setup;
  bounds.caller_save_slot_offsets = slots.caller_save_offsets;

  std::vector<Insn> all_body_insns_for_spill_bounds;
  for (size_t b = 0; b < num_blocks; ++b) {
    const RtlBasicBlock& blk = cfg.rpo_blocks[b];
    const ParsedSchedRegion region = ParseBlockForSchedModel(blk, b, Phase::kSched2);
    if (!region.valid || region.sched_block.empty()) {
      continue;
    }
    const PostReloadBodyBounds body_bounds = FindPostReloadBodyBounds(region.sched_block, b);
    const absl::btree_set<int> excluded_prologue =
        FindInterleavedPrologueSaveBodyIndices(region.sched_block, body_bounds, b, mm);
    if (b == 0) {
      const Block0ProloguePlan plan =
          AnalyzeBlock0ProloguePlan(region.sched_block, body_bounds, mm);
      bounds.frame_size = plan.frame_size;
      bounds.callee_saved_area_offset = plan.callee_saved_area_offset;
      bounds.saved_callee_saved_regs = plan.saved_callee_saved_regs;
    }

    absl::btree_set<int> live_at_end;
    for (int succ : blk.successors) {
      if (const auto it = liveness_src.sideband.basic_block_live_at_start.find(succ);
          it != liveness_src.sideband.basic_block_live_at_start.end()) {
        live_at_end.insert(it->second.begin(), it->second.end());
      }
    }
    for (size_t succ : blk.addr_vec_targets) {
      if (const auto it =
              liveness_src.sideband.basic_block_live_at_start.find(static_cast<int>(succ));
          it != liveness_src.sideband.basic_block_live_at_start.end()) {
        live_at_end.insert(it->second.begin(), it->second.end());
      }
    }

    for (int i = body_bounds.prologue_end; i < body_bounds.epilogue_begin; ++i) {
      if (excluded_prologue.contains(i - body_bounds.prologue_end)) {
        continue;
      }
      const Insn& body_insn = region.sched_block[static_cast<size_t>(i)];
      all_body_insns_for_spill_bounds.push_back(body_insn);
      const RtlExpr& pat = body_insn.pn.pattern;
      if (pat.op == RtlOp::kSet && pat.children.size() == 2) {
        int64_t slot_off = 0;
        if (IsRegOrRegSubreg(pat.SetDest()) && pat.SetSrc().op == RtlOp::kMem &&
            !pat.SetSrc().children.empty() && !pat.SetSrc().flags.volatil &&
            !pat.SetSrc().flags.in_struct && !pat.SetSrc().flags.unchanging &&
            TryExtractPlainStackSlotOffset(pat.SetSrc().children[0], &slot_off)) {
          bounds.stack_slot_load_offsets.insert(slot_off);
        } else if (pat.SetDest().op == RtlOp::kMem && !pat.SetDest().children.empty() &&
                   !pat.SetDest().flags.volatil && !pat.SetDest().flags.in_struct &&
                   !pat.SetDest().flags.unchanging && IsRegOrRegSubreg(pat.SetSrc()) &&
                   TryExtractPlainStackSlotOffset(pat.SetDest().children[0], &slot_off)) {
          bounds.stack_slot_store_offsets.insert(slot_off);
        }
      }
      for (const RtlRegNote& note : body_insn.pn.reg_notes) {
        int64_t dead_off = 0;
        if (note.kind == RtlMachineMode::kRegDead && note.datum.op == RtlOp::kMem &&
            !note.datum.children.empty() && !note.datum.flags.volatil &&
            !note.datum.flags.in_struct && !note.datum.flags.unchanging &&
            TryExtractPlainStackSlotOffset(note.datum.children[0], &dead_off)) {
          bounds.stack_slot_load_offsets.insert(dead_off);
        }
      }
      RecordCfgCopyPairsForRegMove(region.sched_block, i, body_bounds.prologue_end,
                                   body_bounds.epilogue_begin, live_at_end, mm,
                                   &bounds.cfg_copy_pairs);
    }

    if (body_bounds.epilogue_begin > body_bounds.prologue_end) {
      const size_t blen =
          static_cast<size_t>(body_bounds.epilogue_begin - body_bounds.prologue_end);
      const absl::Span<const Insn> body_span =
          absl::MakeConstSpan(region.sched_block).subspan(body_bounds.prologue_end, blen);
      CollectIntraBlockCallerSaveOffsets(body_span, mm, bounds.frame_pointer_needed,
                                         excluded_prologue, &bounds.caller_save_slot_offsets);
    }

    // Track non-call-used hard registers live across any `CALL_INSN` in `b`
    // (`global.c:927`, `local-alloc.c:2106`).
    absl::btree_set<int> cur_live = live_at_end;
    for (int i = body_bounds.epilogue_begin - 1; i >= body_bounds.prologue_end; --i) {
      if (excluded_prologue.contains(i - body_bounds.prologue_end)) {
        continue;
      }
      const Insn& insn = region.sched_block[static_cast<size_t>(i)];
      absl::btree_set<int> fdefs;
      absl::btree_set<int> pdefs;
      CollectFullRegDefs(insn.pn.pattern, &fdefs, &pdefs);
      for (int d : fdefs) {
        cur_live.erase(d);
      }
      if (insn.kind == Insn::Kind::kCall) {
        for (auto it = cur_live.begin(); it != cur_live.end();) {
          if (mm.CallUsed(*it)) {
            it = cur_live.erase(it);
          } else {
            bounds.cfg_call_crossing_regs.insert(*it);
            ++it;
          }
        }
      }
      absl::btree_set<int> rds;
      CollectRegReads(insn.pn.pattern, &rds);
      for (const RtlExpr& fu : insn.pn.call_fusage) {
        CollectRegReads(fu, &rds);
      }
      for (int r : rds) {
        if (r >= 0 && r < kMipsFirstPseudoRegister) {
          cur_live.insert(r);
        }
      }
    }
  }

  if (bounds.frame_size <= 0 && cfg.sideband.frame_size_bytes > 0) {
    bounds.frame_size = cfg.sideband.frame_size_bytes;
  }
  if (bounds.callee_saved_area_offset < 0 && slots.min_prologue_save_off > 0) {
    bounds.callee_saved_area_offset = slots.min_prologue_save_off;
  }
  if (any_call) {
    const int64_t min_out = mm.Target64Bit() ? 32 : 16;
    const int64_t min_args = std::max<int64_t>(min_out, max_call_arg_bytes);
    bounds.starting_frame_offset = (min_args + 7) & ~int64_t{7};
  }
  if (cfg.sideband.outgoing_args_size > 0) {
    bounds.starting_frame_offset =
        std::max<int64_t>(bounds.starting_frame_offset, cfg.sideband.outgoing_args_size);
  }
  bounds.min_valid_reload_spill_offset = ComputeMinValidReloadSpillOffset(
      all_body_insns_for_spill_bounds, bounds, mm, bounds.frame_pointer_needed);
  bounds.has_stack_slot_access_info = true;
  return bounds;
}

PostReloadBodyBounds FindPostReloadBodyBounds(absl::Span<const Insn> sched_block,
                                              size_t block_idx) {
  const int n = static_cast<int>(sched_block.size());
  int prologue_end = 0;
  if (block_idx == 0) {
    int last_shift_reg = 3;
    while (prologue_end < n) {
      int shift_reg = -1;
      if (MatchPrologueStructArgShiftPrefixInsn(sched_block[static_cast<size_t>(prologue_end)],
                                                &shift_reg) &&
          shift_reg > last_shift_reg) {
        last_shift_reg = shift_reg;
        ++prologue_end;
        continue;
      }
      break;
    }
    {
      int scan = prologue_end;
      absl::btree_set<int> vararg_regs;
      while (scan < n) {
        int vararg_reg = -1;
        if (!MatchPrologueVariadicArgStorePrefixInsn(sched_block[static_cast<size_t>(scan)],
                                                     &vararg_reg) ||
            !vararg_regs.insert(vararg_reg).second) {
          break;
        }
        ++scan;
      }
      if (!vararg_regs.empty()) {
        const int min_reg = *vararg_regs.begin();
        const bool is_contiguous_suffix =
            *vararg_regs.rbegin() == kMipsArgRegLast &&
            static_cast<int>(vararg_regs.size()) == (kMipsArgRegLast - min_reg + 1);
        bool has_sp_dec_ahead = false;
        if (is_contiguous_suffix) {
          for (int k = scan; k < n; ++k) {
            const Insn& ki = sched_block[static_cast<size_t>(k)];
            if (ki.kind == Insn::Kind::kCall || ki.kind == Insn::Kind::kJump) {
              break;
            }
            if (IsPrologueSpDecrementPattern(ki.pn.pattern)) {
              has_sp_dec_ahead = true;
              break;
            }
            if (ki.pn.pattern.op == RtlOp::kSet && ki.pn.pattern.children.size() == 2 &&
                ki.pn.pattern.SetDest().op == RtlOp::kReg &&
                ki.pn.pattern.SetDest().RegNo() == kMipsStackPointerRegno) {
              break;
            }
          }
        }
        if (has_sp_dec_ahead) {
          prologue_end = scan;
        }
      }
    }
    bool saw_sp_dec = false;
    int64_t frame_size = 0;
    bool has_t4_const = false;
    int64_t t4_const = 0;
    bool has_t5_base = false;
    int64_t t5_base_off = 0;
    while (prologue_end < n) {
      const Insn& insn = sched_block[static_cast<size_t>(prologue_end)];
      const RtlExpr& pat = insn.pn.pattern;
      if (!saw_sp_dec) {
        int64_t imm_tsize = 0;
        if (IsImmediatePrologueSpDecrementPattern(pat, &imm_tsize)) {
          saw_sp_dec = true;
          frame_size = imm_tsize;
          ++prologue_end;
          continue;
        }
        if (has_t4_const && IsLargePrologueSpDecrement(pat)) {
          saw_sp_dec = true;
          frame_size = t4_const;
          ++prologue_end;
          continue;
        }
        int64_t t4_val = 0;
        int t4_len = 0;
        if (!has_t4_const &&
            MatchLargeTempConstLoadAt(sched_block, prologue_end, n, kMipsTemp1Regno, 32768, &t4_val,
                                      &t4_len) &&
            HasDownstreamLargeSpDec(sched_block, prologue_end + t4_len, n)) {
          has_t4_const = true;
          t4_const = t4_val;
          prologue_end += t4_len;
          continue;
        }
      }
      if (IsProloguePrefixPattern(pat)) {
        if (IsLargePrologueSpDecrement(pat)) {
          saw_sp_dec = true;
          if (has_t4_const) {
            frame_size = t4_const;
          }
        }
        ++prologue_end;
        continue;
      }
      if (saw_sp_dec && frame_size > 32767) {
        int64_t new_t5_base = 0;
        if (insn.kind == Insn::Kind::kInsn && HasNoEquivOrEqualNotes(insn) &&
            MatchPrologueT5BaseSetup(pat, has_t4_const, t4_const, /*has_t5_const=*/false, 0,
                                     &new_t5_base, /*out_used_t5_const=*/nullptr) &&
            HasDownstreamT5CalleeSaveStore(sched_block, prologue_end + 1, n, new_t5_base,
                                           frame_size)) {
          has_t5_base = true;
          t5_base_off = new_t5_base;
          ++prologue_end;
          continue;
        }
        int64_t t5_val = 0;
        int t5_len = 0;
        if (MatchLargeTempConstLoadAt(sched_block, prologue_end, n, kMipsTemp2Regno, 32768, &t5_val,
                                      &t5_len) &&
            t5_val <= frame_size && prologue_end + t5_len < n) {
          const Insn& add_insn = sched_block[static_cast<size_t>(prologue_end + t5_len)];
          bool used_t5_const = false;
          if (add_insn.kind == Insn::Kind::kInsn && HasNoEquivOrEqualNotes(add_insn) &&
              MatchPrologueT5BaseSetup(add_insn.pn.pattern, /*has_t4_const=*/false, 0,
                                       /*has_t5_const=*/true, t5_val, &new_t5_base,
                                       &used_t5_const) &&
              used_t5_const &&
              HasDownstreamT5CalleeSaveStore(sched_block, prologue_end + t5_len + 1, n, new_t5_base,
                                             frame_size)) {
            has_t5_base = true;
            t5_base_off = new_t5_base;
            prologue_end += t5_len + 1;
            continue;
          }
        }
        bool uses_t5 = false;
        if (has_t5_base &&
            MatchPrologueCalleeSaveStore(pat, /*has_t5_base=*/true, t5_base_off, frame_size,
                                         /*out_reg=*/nullptr, /*out_mode=*/nullptr,
                                         /*out_eff_off=*/nullptr, &uses_t5) &&
            uses_t5) {
          ++prologue_end;
          continue;
        }
      }
      break;
    }
  }
  int epilogue_begin = n;
  int scan = n;
  while (scan > prologue_end) {
    const RtlExpr& pat = sched_block[static_cast<size_t>(scan - 1)].pn.pattern;
    if (pat.op == RtlOp::kUse || pat.op == RtlOp::kReturn || IsReturnInternalPattern(pat)) {
      --scan;
    } else {
      break;
    }
  }
  int ep = scan;
  bool saw_large_sp_inc = false;
  bool saw_t5_restore = false;
  bool saw_t4_load = false;
  if (ep > prologue_end &&
      IsLargeEpilogueSpIncrementPattern(sched_block[static_cast<size_t>(ep - 1)].pn.pattern)) {
    saw_large_sp_inc = true;
    --ep;
  }
  while (ep > prologue_end) {
    const RtlExpr& pat = sched_block[static_cast<size_t>(ep - 1)].pn.pattern;
    if (saw_t4_load) {
      if (pat.op == RtlOp::kSet && pat.children.size() == 2 && pat.SetDest().op == RtlOp::kReg &&
          pat.SetDest().RegNo() == kMipsStackPointerRegno && pat.SetSrc().op == RtlOp::kReg &&
          pat.SetSrc().RegNo() == kMipsFramePointerRegno) {
        --ep;
        continue;
      }
      break;
    }
    if (IsEpilogueSuffixPattern(pat)) {
      --ep;
      continue;
    }
    if (!saw_large_sp_inc) {
      break;
    }
    bool used_t5 = false;
    if (MatchEpilogueCalleeRestore(pat, /*allow_t5=*/true, &used_t5)) {
      if (used_t5) {
        saw_t5_restore = true;
      }
      --ep;
      continue;
    }
    bool used_t5_const = false;
    if (saw_t5_restore && MatchEpilogueT5BaseSetup(pat, &used_t5_const)) {
      --ep;
      if (used_t5_const) {
        int64_t t5_val = 0;
        int t5_len = 0;
        if (MatchLargeTempConstLoadEndingAt(sched_block, ep - 1, prologue_end, kMipsTemp2Regno,
                                            32768, &t5_val, &t5_len)) {
          ep -= t5_len;
        }
      }
      saw_t5_restore = false;
      continue;
    }
    int64_t t4_val = 0;
    int t4_len = 0;
    if (MatchLargeTempConstLoadEndingAt(sched_block, ep - 1, prologue_end, kMipsTemp1Regno, 32768,
                                        &t4_val, &t4_len)) {
      ep -= t4_len;
      saw_t4_load = true;
      continue;
    }
    break;
  }
  if (ep < scan) {
    epilogue_begin = ep;
  } else {
    while (epilogue_begin > prologue_end) {
      const RtlExpr& pat = sched_block[static_cast<size_t>(epilogue_begin - 1)].pn.pattern;
      if (pat.op == RtlOp::kReturn || IsReturnInternalPattern(pat)) {
        --epilogue_begin;
      } else {
        break;
      }
    }
  }
  return PostReloadBodyBounds{.prologue_end = prologue_end, .epilogue_begin = epilogue_begin};
}

Block0ProloguePlan AnalyzeBlock0ProloguePlan(absl::Span<const Insn> sched_block,
                                             const PostReloadBodyBounds& bounds,
                                             const MachineModel& mm) {
  Block0ProloguePlan plan;
  const int n = static_cast<int>(sched_block.size());
  const int prol_end = std::clamp(bounds.prologue_end, 0, n);
  const int epil_begin = std::clamp(bounds.epilogue_begin, prol_end, n);
  plan.insert_pos = prol_end;

  Block0PrologueScanState st;
  ScanBlock0ProloguePrefix(sched_block, prol_end, mm, &st, &plan);
  ScanBlock0InterleavedPrologueBody(sched_block, prol_end, epil_begin, mm, &st, &plan);

  for (int idx : plan.prologue_indices) {
    if (idx < prol_end) {
      plan.insert_pos = std::min(plan.insert_pos, idx);
    }
  }

  std::stable_sort(
      st.saves.begin(), st.saves.end(),
      [](const Block0PrologueScanState::SaveEntry& a, const Block0PrologueScanState::SaveEntry& b) {
        if (a.is_fpr != b.is_fpr) {
          return !a.is_fpr && b.is_fpr;
        }
        return a.eff_off > b.eff_off;
      });
  for (int t_idx : st.t4_const_indices) {
    plan.canonical_order.push_back(t_idx);
  }
  if (st.sp_dec_idx >= 0) {
    plan.canonical_order.push_back(st.sp_dec_idx);
  }
  absl::btree_set<int> emitted_t5_setups;
  for (const Block0PrologueScanState::SaveEntry& entry : st.saves) {
    if (entry.t5_setup_id >= 0 && emitted_t5_setups.insert(entry.t5_setup_id).second) {
      for (int s_idx : st.t5_setups[static_cast<size_t>(entry.t5_setup_id)]) {
        plan.canonical_order.push_back(s_idx);
      }
    }
    plan.canonical_order.push_back(entry.idx);
    plan.canonical_save_order.push_back(entry.idx);
  }
  if (st.fp_setup_idx >= 0) {
    plan.canonical_order.push_back(st.fp_setup_idx);
  }
  plan.saved_callee_saved_regs = std::move(st.saved_regs);
  return plan;
}

absl::btree_set<int> FindInterleavedPrologueSaveBodyIndices(absl::Span<const Insn> sched_block,
                                                            const PostReloadBodyBounds& bounds,
                                                            size_t block_idx,
                                                            const MachineModel& mm) {
  absl::btree_set<int> excluded;
  if (block_idx != 0 || bounds.epilogue_begin <= bounds.prologue_end) {
    return excluded;
  }
  const Block0ProloguePlan plan = AnalyzeBlock0ProloguePlan(sched_block, bounds, mm);
  for (int idx : plan.prologue_indices) {
    if (idx >= bounds.prologue_end && idx < bounds.epilogue_begin) {
      excluded.insert(idx - bounds.prologue_end);
    }
  }
  return excluded;
}

bool IsSched2AchievableWithCanonicalPrologue(absl::Span<const Insn> seq, size_t block_idx,
                                             const RegFacts& facts_s2, const MachineModel& mm,
                                             const absl::btree_set<int>& live_at_end_s2,
                                             bool require_canonical_save_order) {
  if (block_idx != 0) {
    return IsAchievable(seq, facts_s2, mm, Phase::kSched2, live_at_end_s2);
  }
  const int n = static_cast<int>(seq.size());
  const PostReloadBodyBounds bounds = FindPostReloadBodyBounds(seq, /*block_idx=*/0);
  const Block0ProloguePlan plan = AnalyzeBlock0ProloguePlan(seq, bounds, mm);
  bool has_interleaved = false;
  for (int idx : plan.prologue_indices) {
    if (idx >= bounds.prologue_end && idx < bounds.epilogue_begin) {
      has_interleaved = true;
      break;
    }
  }
  bool saves_out_of_order = false;
  for (size_t k = 1; k < plan.canonical_save_order.size(); ++k) {
    if (plan.canonical_save_order[k] < plan.canonical_save_order[k - 1]) {
      saves_out_of_order = true;
      break;
    }
  }
  if (plan.canonical_order.empty() ||
      (!has_interleaved && (!require_canonical_save_order || !saves_out_of_order))) {
    return IsAchievable(seq, facts_s2, mm, Phase::kSched2, live_at_end_s2);
  }

  auto check_hoisted_order = [&](absl::Span<const int> prol_seq, bool check_save_order) -> bool {
    std::vector<int> preferred_order;
    preferred_order.reserve(static_cast<size_t>(n));
    for (int i = 0; i < plan.insert_pos; ++i) {
      if (!plan.prologue_indices.contains(i)) {
        preferred_order.push_back(i);
      }
    }
    preferred_order.insert(preferred_order.end(), prol_seq.begin(), prol_seq.end());
    for (int i = plan.insert_pos; i < n; ++i) {
      if (!plan.prologue_indices.contains(i)) {
        preferred_order.push_back(i);
      }
    }
    const std::optional<std::vector<int>> pre =
        InvertBlockOrder(seq, facts_s2, mm, Phase::kSched2, live_at_end_s2, preferred_order);
    if (!pre.has_value()) {
      return false;
    }
    bool saw_non_prol_body = false;
    std::vector<int> observed_pre_saves;
    observed_pre_saves.reserve(plan.canonical_save_order.size());
    absl::btree_set<int> save_set(plan.canonical_save_order.begin(),
                                  plan.canonical_save_order.end());
    for (int idx : *pre) {
      if (save_set.contains(idx)) {
        observed_pre_saves.push_back(idx);
      }
      if (plan.prologue_indices.contains(idx)) {
        if (saw_non_prol_body) {
          return false;
        }
      } else if (idx >= bounds.prologue_end && idx < bounds.epilogue_begin) {
        int shift_reg = -1;
        if (!MatchPrologueStructArgShiftPrefixInsn(seq[static_cast<size_t>(idx)], &shift_reg)) {
          saw_non_prol_body = true;
        }
      }
    }
    return !(check_save_order && observed_pre_saves != plan.canonical_save_order);
  };

  if (check_hoisted_order(plan.canonical_order, require_canonical_save_order)) {
    return true;
  }
  if (!require_canonical_save_order) {
    std::vector<int> observed_prol_order;
    observed_prol_order.reserve(plan.prologue_indices.size());
    for (int idx : plan.prologue_indices) {
      observed_prol_order.push_back(idx);
    }
    if (observed_prol_order != plan.canonical_order &&
        check_hoisted_order(observed_prol_order, /*check_save_order=*/false)) {
      return true;
    }
  }
  return false;
}

bool IsAdjacentMdOutputReloadPair(const Insn& first_insn, const Insn& second_insn) {
  if (IsMdOutputReloadInsn(first_insn)) {
    const int md_reg = first_insn.pn.pattern.SetSrc().RegNo();
    for (const RtlRegNote& note : second_insn.pn.reg_notes) {
      if (note.kind == RtlMachineMode::kRegDead && note.datum.op == RtlOp::kReg &&
          note.datum.RegNo() == md_reg) {
        return true;
      }
    }
  }
  if (!IsMdOutputReloadInsn(second_insn)) {
    return false;
  }
  const int md_reg = second_insn.pn.pattern.SetSrc().RegNo();
  if (IsMdOutputReloadInsn(first_insn) && first_insn.pn.pattern.SetSrc().RegNo() != md_reg) {
    return true;
  }
  auto sets_md_reg = [md_reg](const RtlExpr& elem) -> bool {
    if (elem.op != RtlOp::kSet || elem.children.size() != 2 || elem.SetDest().op != RtlOp::kReg) {
      return false;
    }
    const int d = elem.SetDest().RegNo();
    if (d == md_reg) {
      return true;
    }
    return d == kMipsMdRegFirst && elem.SetDest().mode == RtlMachineMode::kDi &&
           md_reg == kMipsMdRegFirst + 1;
  };
  const RtlExpr& p1 = first_insn.pn.pattern;
  if (p1.op == RtlOp::kParallel) {
    for (const RtlExpr& ch : p1.children) {
      if (sets_md_reg(ch)) {
        return true;
      }
    }
    return false;
  }
  return sets_md_reg(p1);
}

bool IsAdjacentReloadContiguityPair(const Insn& first_insn, const Insn& second_insn,
                                    const MachineModel& mm,
                                    const PostReloadStackBounds& stack_bounds) {
  auto is_plausible_spill_slot_offset = [&](int64_t off, bool need_store, bool need_load) {
    if (need_load && stack_bounds.caller_save_slot_offsets.contains(off)) {
      return false;
    }
    if (stack_bounds.valid && stack_bounds.frame_size > 0) {
      const int64_t min_spill =
          std::max(stack_bounds.starting_frame_offset, stack_bounds.min_valid_reload_spill_offset);
      if (off < min_spill || off >= stack_bounds.frame_size) {
        return false;
      }
    }
    if (stack_bounds.has_stack_slot_access_info) {
      if (need_store && !stack_bounds.stack_slot_store_offsets.contains(off)) {
        return false;
      }
      if (need_load && !stack_bounds.stack_slot_load_offsets.contains(off)) {
        return false;
      }
    }
    return true;
  };
  // (0) `reload1.c:2928-2933` `(use (mem:M (+ sp wide_off)))` paired ahead of
  //     its narrowed big-endian `SUBREG` spill input reload.
  if (first_insn.kind == Insn::Kind::kInsn && second_insn.kind == Insn::Kind::kInsn &&
      first_insn.pn.pattern.op == RtlOp::kUse && first_insn.pn.pattern.children.size() == 1 &&
      first_insn.pn.pattern.children[0].op == RtlOp::kMem &&
      !first_insn.pn.pattern.children[0].children.empty() && second_insn.pn.pattern.IsSet() &&
      second_insn.pn.pattern.SetSrc().op == RtlOp::kMem &&
      !second_insn.pn.pattern.SetSrc().children.empty()) {
    int64_t uoff = 0;
    int64_t loff = 0;
    const RtlExpr& umem = first_insn.pn.pattern.children[0];
    const RtlExpr& lmem = second_insn.pn.pattern.SetSrc();
    if (TryExtractPlainStackSlotOffset(umem.children[0], &uoff) &&
        TryExtractPlainStackSlotOffset(lmem.children[0], &loff) &&
        IsValidBigEndianReloadSubregOffset(uoff, ModeByteSize(umem.mode), loff,
                                           ModeByteSize(lmem.mode), mm.Target64Bit()) &&
        is_plausible_spill_slot_offset(uoff, /*need_store=*/true, /*need_load=*/false)) {
      return true;
    }
  }
  // (a) Stack-slot input reload or (b) cross-bank GPR->FPR (`mtc1`) input reload.
  if (first_insn.kind == Insn::Kind::kInsn && second_insn.kind != Insn::Kind::kCall &&
      HasNoEquivOrEqualNotes(first_insn)) {
    const RtlExpr& pat = first_insn.pn.pattern;
    if (pat.op == RtlOp::kSet && pat.children.size() == 2 && pat.SetDest().op == RtlOp::kReg &&
        !pat.SetDest().flags.integrated) {
      const int r = pat.SetDest().RegNo();
      const int nr = mm.HardRegNRegs(r, pat.SetDest().mode);
      if (r > 0 && r < kMipsFirstPseudoRegister && r != kMipsStackPointerRegno &&
          r != kMipsFramePointerRegno) {
        const RtlExpr& src = pat.SetSrc();
        int64_t load_off = 0;
        bool is_stack_load = false;
        if (src.op == RtlOp::kMem && !src.children.empty() && !src.flags.volatil &&
            !src.flags.in_struct && !src.flags.unchanging &&
            TryExtractPlainStackSlotOffset(src.children[0], &load_off)) {
          is_stack_load =
              is_plausible_spill_slot_offset(load_off, /*need_store=*/true, /*need_load=*/false);
          if (!is_stack_load && IsIntegralSpillMode(src.mode) && load_off >= 0) {
            const int sub_sz = ModeByteSize(src.mode);
            const int64_t bk = (load_off / 8) * 8;
            for (int wide_sz : {8, 4, 2}) {
              const int64_t cand = bk + (8 - wide_sz);
              if (IsValidBigEndianReloadSubregOffset(cand, wide_sz, load_off, sub_sz,
                                                     mm.Target64Bit()) &&
                  is_plausible_spill_slot_offset(cand, /*need_store=*/true, /*need_load=*/false)) {
                is_stack_load = true;
                break;
              }
            }
          }
        }
        bool is_gpr_to_fpr_reload =
            (r >= kMipsFpRegFirst && r <= kMipsFpRegLast && src.op == RtlOp::kReg &&
             src.RegNo() >= 2 && src.RegNo() < kMipsFpRegFirst &&
             (pat.SetDest().mode == RtlMachineMode::kSf ||
              pat.SetDest().mode == RtlMachineMode::kDf));
        if (is_gpr_to_fpr_reload) {
          const int gpr = src.RegNo();
          const int gnr = std::max(1, mm.HardRegNRegs(gpr, src.mode));
          for (const RtlRegNote& n : first_insn.pn.reg_notes) {
            if (n.kind == RtlMachineMode::kRegDead && n.datum.op == RtlOp::kReg &&
                n.datum.RegNo() >= gpr && n.datum.RegNo() < gpr + gnr) {
              is_gpr_to_fpr_reload = false;
              break;
            }
          }
        }
        if ((is_stack_load || is_gpr_to_fpr_reload) &&
            InsnReadsHardRegSpan(second_insn, r, nr, mm)) {
          return true;
        }
      }
    }
  }
  // (c) Stack-slot output spill immediately after its defining insn.
  if (first_insn.kind == Insn::Kind::kInsn && second_insn.kind == Insn::Kind::kInsn &&
      HasNoEquivOrEqualNotes(second_insn)) {
    const RtlExpr& pat2 = second_insn.pn.pattern;
    int64_t store_off = 0;
    if (pat2.op == RtlOp::kSet && pat2.children.size() == 2 && pat2.SetDest().op == RtlOp::kMem &&
        !pat2.SetDest().children.empty() && !pat2.SetDest().flags.volatil &&
        !pat2.SetDest().flags.in_struct && !pat2.SetDest().flags.unchanging &&
        pat2.SetSrc().op == RtlOp::kReg &&
        TryExtractPlainStackSlotOffset(pat2.SetDest().children[0], &store_off) &&
        is_plausible_spill_slot_offset(store_off, /*need_store=*/false, /*need_load=*/true)) {
      const int r = pat2.SetSrc().RegNo();
      if (r > 0 && r < kMipsFirstPseudoRegister && r != kMipsStackPointerRegno &&
          r != kMipsFramePointerRegno) {
        const int nr = mm.HardRegNRegs(r, pat2.SetSrc().mode);
        if (InsnDefinesHardRegSpan(first_insn, r, nr, mm)) {
          return true;
        }
      }
    }
  }
  // (d) Cross-bank `"=f"` FPR->GPR (`mfc1`) output reload immediately after its FP op.
  return TryMatchAdjacentFprOutputReload(first_insn, second_insn);
}

bool PreservesSched2OrderSafety(absl::Span<const Insn> base_block,
                                absl::Span<const int> cand_in_base, int prologue_end,
                                int epilogue_begin, const absl::btree_set<int>& live_at_end_s2,
                                const RegFacts& facts_s2, const MachineModel& mm,
                                bool allow_pure_reader_reg_dead_transfer,
                                const PostReloadStackBounds& stack_bounds,
                                const absl::btree_set<int>& excluded_prologue_body_indices,
                                bool allow_moved_store_load_equiv_invalidation) {
  const int n = static_cast<int>(base_block.size());
  if (static_cast<int>(cand_in_base.size()) != n) {
    return false;
  }
  std::vector<int> pos_in_cand(static_cast<size_t>(n), -1);
  for (int pos = 0; pos < n; ++pos) {
    pos_in_cand[static_cast<size_t>(cand_in_base[static_cast<size_t>(pos)])] = pos;
  }
  if (prologue_end > 0) {
    int prev_pos = -1;
    for (int i = 0; i < prologue_end; ++i) {
      const int p = pos_in_cand[static_cast<size_t>(i)];
      if (p <= prev_pos) {
        return false;
      }
      prev_pos = p;
    }
    const int last_prol_pos = prev_pos;
    for (int p = 0; p < last_prol_pos; ++p) {
      const int orig = cand_in_base[static_cast<size_t>(p)];
      if (orig >= prologue_end && !excluded_prologue_body_indices.contains(orig - prologue_end)) {
        return false;
      }
    }
  }
  for (int i = epilogue_begin; i < n; ++i) {
    if (pos_in_cand[static_cast<size_t>(i)] != i) {
      return false;
    }
  }

  // 1. Preserve every semantic hard-reg / memory / call dependence edge of
  //    `base_block` (exempting pure `sched.c:1704` post-call artifact edges and
  //    position-dependent `pending_lists_length > 32` flush-cap artifacts).
  const DepGraph base_graph =
      AnalyzeWithoutPendingListFlushCap(base_block, facts_s2, mm, Phase::kSched2);
  absl::btree_set<int> sched1704_hoisted_insns;
  for (int cons = 0; cons < n; ++cons) {
    for (const Link& l : base_graph.log_links[static_cast<size_t>(cons)]) {
      if (pos_in_cand[static_cast<size_t>(l.target)] >= pos_in_cand[static_cast<size_t>(cons)]) {
        if (!IsPureSched1704CallArtifactEdge(base_block, base_graph, l.target, cons, mm)) {
          return false;
        }
        sched1704_hoisted_insns.insert(cons);
      }
    }
  }

  // 2. Preserve adjacent `hi`/`lo` output-reload and stack/mtc1 reload contiguity.
  auto is_const_input_reload_for = [&](const Insn& r_insn, const Insn& c_insn) -> bool {
    if (r_insn.kind != Insn::Kind::kInsn || c_insn.kind == Insn::Kind::kCall ||
        !HasNoEquivOrEqualNotes(r_insn)) {
      return false;
    }
    const RtlExpr& rp = r_insn.pn.pattern;
    if (rp.op != RtlOp::kSet || rp.children.size() != 2 || rp.SetDest().op != RtlOp::kReg ||
        rp.SetDest().flags.integrated) {
      return false;
    }
    const int r = rp.SetDest().RegNo();
    const bool is_fp_cd = (rp.SetSrc().op == RtlOp::kConstDouble && r >= kMipsFpRegFirst &&
                           r <= kMipsFpRegLast && mm.CallUsed(r));
    const bool is_gpr_ci =
        (rp.SetSrc().op == RtlOp::kConstInt && r >= 2 && r <= 25 && r_insn.pn.reg_notes.empty());
    if (!is_fp_cd && !is_gpr_ci) {
      return false;
    }
    return InsnReadsHardRegSpan(c_insn, r, mm.HardRegNRegs(r, rp.SetDest().mode), mm);
  };
  absl::btree_set<int> md_output_regs;
  for (int i = 0; i + 1 < n; ++i) {
    const RtlExpr& p2 = base_block[static_cast<size_t>(i + 1)].pn.pattern;
    if (IsAdjacentMdOutputReloadPair(base_block[static_cast<size_t>(i)],
                                     base_block[static_cast<size_t>(i + 1)]) &&
        pos_in_cand[static_cast<size_t>(i + 1)] != pos_in_cand[static_cast<size_t>(i)] + 1) {
      return false;
    }
    if (IsMdOutputReloadInsn(base_block[static_cast<size_t>(i + 1)])) {
      if (p2.SetDest().op == RtlOp::kReg && p2.SetDest().RegNo() >= 0 &&
          p2.SetDest().RegNo() < kMipsFirstPseudoRegister) {
        const int nr = mm.HardRegNRegs(p2.SetDest().RegNo(), p2.SetDest().mode);
        for (int k = 0; k < nr; ++k) {
          md_output_regs.insert(p2.SetDest().RegNo() + k);
        }
      }
    }
    if (IsAdjacentReloadContiguityPair(base_block[static_cast<size_t>(i)],
                                       base_block[static_cast<size_t>(i + 1)], mm, stack_bounds) &&
        pos_in_cand[static_cast<size_t>(i + 1)] != pos_in_cand[static_cast<size_t>(i)] + 1) {
      const bool second_is_output_spill =
          (p2.op == RtlOp::kSet && p2.children.size() == 2 && p2.SetDest().op == RtlOp::kMem);
      const int p_first = pos_in_cand[static_cast<size_t>(i)];
      const int p_second = pos_in_cand[static_cast<size_t>(i + 1)];
      if (second_is_output_spill || p_first >= p_second) {
        return false;
      }
      for (int p = p_first + 1; p < p_second; ++p) {
        const Insn& mid = base_block[static_cast<size_t>(cand_in_base[static_cast<size_t>(p)])];
        const bool mid_is_sibling_input_reload =
            IsAdjacentReloadContiguityPair(mid, base_block[static_cast<size_t>(i + 1)], mm,
                                           stack_bounds) ||
            is_const_input_reload_for(mid, base_block[static_cast<size_t>(i + 1)]);
        if (!mid_is_sibling_input_reload) {
          return false;
        }
      }
    }
  }

  // 3. Preserve `REG_DEAD` reader order (`sched.c:3415-3611, 3764-3830`).
  std::vector<InsnRegReadDefDeaths> insn_info(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) {
    insn_info[static_cast<size_t>(i)] =
        CollectInsnRegReadDefDeaths(base_block[static_cast<size_t>(i)], mm);
  }
  absl::btree_set<std::pair<int, int>> spill_copy_reload_pairs;
  for (int i = 0; i < n; ++i) {
    if (insn_info[static_cast<size_t>(i)].deaths.empty()) {
      continue;
    }
    for (int j = 0; j < n; ++j) {
      if (i == j) {
        continue;
      }
      const bool flip_j_was_before =
          (j < i && pos_in_cand[static_cast<size_t>(j)] > pos_in_cand[static_cast<size_t>(i)]);
      const bool flip_i_was_before =
          (i < j && pos_in_cand[static_cast<size_t>(i)] > pos_in_cand[static_cast<size_t>(j)]);
      if (!flip_j_was_before && !flip_i_was_before) {
        continue;
      }
      for (int r : insn_info[static_cast<size_t>(i)].deaths) {
        if (!insn_info[static_cast<size_t>(j)].reads.contains(r)) {
          continue;
        }
        if (insn_info[static_cast<size_t>(i)].is_call_or_use ||
            insn_info[static_cast<size_t>(j)].is_call_or_use ||
            insn_info[static_cast<size_t>(i)].defs.contains(r) ||
            insn_info[static_cast<size_t>(j)].defs.contains(r)) {
          return false;
        }
        const int base_lo = std::min(i, j);
        const int base_hi = std::max(i, j);
        for (int k = base_lo + 1; k < base_hi; ++k) {
          if (insn_info[static_cast<size_t>(k)].defs.contains(r)) {
            return false;
          }
        }
        const int cand_lo =
            std::min(pos_in_cand[static_cast<size_t>(i)], pos_in_cand[static_cast<size_t>(j)]);
        const int cand_hi =
            std::max(pos_in_cand[static_cast<size_t>(i)], pos_in_cand[static_cast<size_t>(j)]);
        for (int p = cand_lo + 1; p < cand_hi; ++p) {
          if (insn_info[static_cast<size_t>(cand_in_base[static_cast<size_t>(p)])].defs.contains(
                  r)) {
            return false;
          }
        }
        if (flip_j_was_before) {
          const bool is_spill_copy_reload = IsSpillStoreCopyReloadInheritedRead(
              base_block, cand_in_base, pos_in_cand[static_cast<size_t>(i)],
              pos_in_cand[static_cast<size_t>(j)], r, mm);
          if (is_spill_copy_reload) {
            for (int d : insn_info[static_cast<size_t>(j)].defs) {
              if (d > 0 && d < kMipsFirstPseudoRegister && d != r) {
                spill_copy_reload_pairs.insert({std::min(r, d), std::max(r, d)});
              }
            }
          }
          if (!allow_pure_reader_reg_dead_transfer && !is_spill_copy_reload &&
              !IsCrossClassFprToGprCopyReloadInheritedRead(
                  base_block, cand_in_base, pos_in_cand[static_cast<size_t>(i)],
                  pos_in_cand[static_cast<size_t>(j)], r, mm,
                  /*allow_outgoing_call_arg_copy=*/true)) {
            return false;
          }
        } else if (!allow_pure_reader_reg_dead_transfer) {
          for (int p = pos_in_cand[static_cast<size_t>(i)] + 1; p < n; ++p) {
            const int m = cand_in_base[static_cast<size_t>(p)];
            if (insn_info[static_cast<size_t>(m)].defs.contains(r)) {
              break;
            }
            if (insn_info[static_cast<size_t>(m)].reads.contains(r)) {
              return false;
            }
          }
        }
      }
    }
  }

  // 4. Preserve hard-register live-at-entry, call crossings (`caller-save.c`),
  //    exact `local-alloc.c:540-603, 990-1055` (`validate_equiv_mem`) status,
  //    monotonic copy-tie / `hi`-`lo` allocation-order interferences
  //    (`global.c:962-985`, `local-alloc.c:1399`, `reload1.c:3619-3663`), and
  //    per-live-range `local-alloc.c:2158-2182` (`find_free_reg`) interferences.
  std::vector<int> base_ids(static_cast<size_t>(n));
  std::vector<Insn> cand_seq;
  cand_seq.reserve(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) {
    base_ids[static_cast<size_t>(i)] = i;
    cand_seq.push_back(base_block[static_cast<size_t>(cand_in_base[static_cast<size_t>(i)])]);
  }
  absl::btree_set<int> excluded_prologue_orig_ids;
  for (int i = 0; i < prologue_end; ++i) {
    excluded_prologue_orig_ids.insert(i);
  }
  for (int rel : excluded_prologue_body_indices) {
    excluded_prologue_orig_ids.insert(prologue_end + rel);
  }
  const HardRegLivenessSummary base_sum = ComputeHardRegLivenessSummary(
      base_block, base_ids, live_at_end_s2, facts_s2, mm, stack_bounds, excluded_prologue_orig_ids,
      /*track_spilled_output_reload=*/true);
  const HardRegLivenessSummary cand_sum = ComputeHardRegLivenessSummary(
      cand_seq, cand_in_base, live_at_end_s2, facts_s2, mm, stack_bounds,
      excluded_prologue_orig_ids, /*track_spilled_output_reload=*/true);
  if (base_sum.live_at_entry != cand_sum.live_at_entry) {
    return false;
  }
  if (base_sum.call_crossing_regs != cand_sum.call_crossing_regs) {
    for (int r : cand_sum.call_crossing_regs) {
      if (!base_sum.call_crossing_regs.contains(r)) {
        return false;
      }
    }
    for (int r : base_sum.call_crossing_regs) {
      if (cand_sum.call_crossing_regs.contains(r)) {
        continue;
      }
      bool explained_by_1704_hoist = false;
      if (!mm.CallUsed(r)) {
        for (int u : sched1704_hoisted_insns) {
          if (insn_info[static_cast<size_t>(u)].reads.contains(r)) {
            explained_by_1704_hoist = true;
            break;
          }
        }
      }
      if (!explained_by_1704_hoist) {
        return false;
      }
    }
  }
  if (!allow_pure_reader_reg_dead_transfer &&
      !PreservesMemEquivValidity(base_block, cand_seq, cand_in_base, pos_in_cand, prologue_end,
                                 epilogue_begin, base_sum, cand_sum, insn_info, facts_s2, mm,
                                 stack_bounds, excluded_prologue_orig_ids,
                                 allow_moved_store_load_equiv_invalidation)) {
    return false;
  }
  if (!PreservesCopyTieAndMdInterferences(
          base_block, cand_seq, base_ids, cand_in_base, prologue_end, epilogue_begin,
          live_at_end_s2, base_sum, cand_sum, md_output_regs, spill_copy_reload_pairs, insn_info,
          facts_s2, mm, stack_bounds, excluded_prologue_orig_ids)) {
    return false;
  }
  if (DropsPerLiveRangeLocalFindFreeRegInterference(
          base_block, cand_in_base, prologue_end, epilogue_begin, excluded_prologue_orig_ids,
          live_at_end_s2, base_sum, insn_info, stack_bounds, mm)) {
    return false;
  }
  return true;
}

std::optional<std::vector<int>> BuildInvertedRegDeadSeedOrderInBase(
    absl::Span<const Insn> base_block, int prologue_end, int epilogue_begin,
    const RegFacts& facts_s2, const MachineModel& mm, InvertedRegDeadSeedMode mode,
    const absl::btree_set<int>& excluded_prologue_body_indices, bool allow_outgoing_call_arg_copy) {
  const int n = static_cast<int>(base_block.size());
  if (epilogue_begin - prologue_end <= 1) {
    return std::nullopt;
  }
  std::vector<int> seed_in_base(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) {
    seed_in_base[static_cast<size_t>(i)] = i;
  }
  const std::vector<int> identity_order = seed_in_base;
  DepGraph base_graph = AnalyzeWithoutPendingListFlushCap(base_block, facts_s2, mm, Phase::kSched2);
  auto is_excluded_prol = [&](int idx) {
    return idx >= prologue_end && excluded_prologue_body_indices.contains(idx - prologue_end);
  };
  if (!excluded_prologue_body_indices.empty()) {
    // Interleaved prologue saves belong to the canonical pre-`sched2` prologue
    // before the entire body and must not mediate phantom `load -> save -> load`
    // dependencies between body instructions.
    for (int v = 0; v < n; ++v) {
      if (is_excluded_prol(v)) {
        base_graph.log_links[static_cast<size_t>(v)].clear();
      } else {
        auto& links = base_graph.log_links[static_cast<size_t>(v)];
        links.erase(std::remove_if(links.begin(), links.end(),
                                   [&](const Link& l) { return is_excluded_prol(l.target); }),
                    links.end());
      }
    }
  }
  bool any_inverted = false;
  for (int i = prologue_end; i < epilogue_begin; ++i) {
    if (is_excluded_prol(i)) {
      continue;
    }
    const Insn& i_insn = base_block[static_cast<size_t>(i)];
    if (i_insn.kind == Insn::Kind::kCall || i_insn.pn.pattern.op == RtlOp::kUse) {
      continue;
    }
    for (const RtlRegNote& note : i_insn.pn.reg_notes) {
      if (note.kind != RtlMachineMode::kRegDead || note.datum.op != RtlOp::kReg) {
        continue;
      }
      const int r = note.datum.RegNo();
      if (r <= 0 || r >= kMipsFirstPseudoRegister) {
        continue;
      }
      const int nr = std::max(1, mm.HardRegNRegs(r, note.datum.mode));
      if (InsnDefinesHardRegSpan(i_insn, r, nr, mm)) {
        continue;
      }
      std::vector<int> pure_readers;
      std::vector<int> equiv_deaths;
      std::vector<int> later_readers;
      for (int j = i + 1; j < epilogue_begin; ++j) {
        const Insn& j_insn = base_block[static_cast<size_t>(j)];
        if (InsnDefinesHardRegSpan(j_insn, r, nr, mm)) {
          break;
        }
        if (j_insn.kind != Insn::Kind::kCall && j_insn.pn.pattern.op != RtlOp::kUse &&
            InsnReadsHardRegSpan(j_insn, r, nr, mm)) {
          if (IsCrossClassFprToGprCopyReloadInheritedRead(base_block, identity_order, i, j, r, mm,
                                                          allow_outgoing_call_arg_copy) ||
              IsSpillStoreCopyReloadInheritedRead(base_block, identity_order, i, j, r, mm)) {
            continue;
          }
          pure_readers.push_back(j);
          later_readers.push_back(j);
          const RtlExpr* js = SingleSetOf(j_insn.pn.pattern);
          if (js != nullptr && js->SetDest().op == RtlOp::kReg &&
              !js->SetDest().IsArgPointerReg() && js->SetSrc().op == RtlOp::kMem) {
            bool has_equiv_on_r = false;
            for (const RtlRegNote& jn : j_insn.pn.reg_notes) {
              if (jn.kind == RtlMachineMode::kRegEquiv && jn.datum.op == RtlOp::kMem) {
                for (int w = 0; w < nr; ++w) {
                  if (jn.datum.ContainsReg(r + w)) {
                    has_equiv_on_r = true;
                    break;
                  }
                }
              }
              if (has_equiv_on_r) {
                break;
              }
            }
            if (has_equiv_on_r) {
              const int dst_r = js->SetDest().RegNo();
              const int dst_nr = std::max(1, mm.HardRegNRegs(dst_r, js->SetDest().mode));
              for (int d = j + 1; d < epilogue_begin; ++d) {
                const Insn& d_insn = base_block[static_cast<size_t>(d)];
                if (InsnDefinesHardRegSpan(d_insn, r, nr, mm)) {
                  break;
                }
                bool kills_dst = InsnDefinesHardRegSpan(d_insn, dst_r, dst_nr, mm);
                for (int w = 0; w < dst_nr && !kills_dst; ++w) {
                  if (HasRegDeadNoteCovering(d_insn.pn.reg_notes, dst_r + w, mm)) {
                    kills_dst = true;
                  }
                }
                if (kills_dst) {
                  if (d_insn.kind != Insn::Kind::kCall && d_insn.pn.pattern.op != RtlOp::kUse) {
                    equiv_deaths.push_back(d);
                    later_readers.push_back(d);
                    int adj = d;
                    while (
                        adj + 1 < epilogue_begin &&
                        (IsAdjacentMdOutputReloadPair(base_block[static_cast<size_t>(adj)],
                                                      base_block[static_cast<size_t>(adj + 1)]) ||
                         IsAdjacentReloadContiguityPair(base_block[static_cast<size_t>(adj)],
                                                        base_block[static_cast<size_t>(adj + 1)],
                                                        mm))) {
                      ++adj;
                      equiv_deaths.push_back(adj);
                      later_readers.push_back(adj);
                    }
                  }
                  break;
                }
              }
            }
          }
        }
      }
      if (mode == InvertedRegDeadSeedMode::kPullBeforeDead && !later_readers.empty()) {
        auto it_i = std::find(seed_in_base.begin(), seed_in_base.end(), i);
        if (it_i != seed_in_base.end()) {
          const absl::btree_set<int> later_set(later_readers.begin(), later_readers.end());
          absl::btree_set<int> after_i_set;
          std::vector<int> stack;
          absl::btree_set<int> to_pull;
          for (auto it = it_i + 1; it != seed_in_base.end(); ++it) {
            after_i_set.insert(*it);
            if (later_set.contains(*it) && to_pull.insert(*it).second) {
              stack.push_back(*it);
            }
          }
          bool depends_on_i = false;
          while (!stack.empty()) {
            const int cur = stack.back();
            stack.pop_back();
            if (cur + 1 < epilogue_begin && after_i_set.contains(cur + 1) &&
                (IsAdjacentMdOutputReloadPair(base_block[static_cast<size_t>(cur)],
                                              base_block[static_cast<size_t>(cur + 1)]) ||
                 IsAdjacentReloadContiguityPair(base_block[static_cast<size_t>(cur)],
                                                base_block[static_cast<size_t>(cur + 1)], mm)) &&
                to_pull.insert(cur + 1).second) {
              stack.push_back(cur + 1);
            }
            for (const Link& l : base_graph.log_links[static_cast<size_t>(cur)]) {
              if (l.target == i) {
                depends_on_i = true;
                break;
              }
              if (after_i_set.contains(l.target) && to_pull.insert(l.target).second) {
                stack.push_back(l.target);
              }
            }
            if (depends_on_i) {
              break;
            }
          }
          if (!depends_on_i && !to_pull.empty()) {
            std::vector<int> trailing;
            trailing.reserve(to_pull.size());
            for (auto it = it_i + 1; it != seed_in_base.end(); ++it) {
              if (to_pull.contains(*it)) {
                trailing.push_back(*it);
              }
            }
            seed_in_base.erase(std::remove_if(seed_in_base.begin(), seed_in_base.end(),
                                              [&](int node) { return to_pull.contains(node); }),
                               seed_in_base.end());
            it_i = std::find(seed_in_base.begin(), seed_in_base.end(), i);
            seed_in_base.insert(it_i, trailing.begin(), trailing.end());
            any_inverted = true;
            continue;
          }
        }
      }
      if (mode == InvertedRegDeadSeedMode::kDeferAfterReadersPullEquiv && !pure_readers.empty()) {
        auto it_i = std::find(seed_in_base.begin(), seed_in_base.end(), i);
        auto it_last_pure = it_i;
        for (int j : pure_readers) {
          auto it_j = std::find(seed_in_base.begin(), seed_in_base.end(), j);
          if (it_j != seed_in_base.end() && it_j > it_last_pure) {
            it_last_pure = it_j;
          }
        }
        if (it_i != seed_in_base.end() && it_last_pure > it_i) {
          const absl::btree_set<int> pure_set(pure_readers.begin(), pure_readers.end());
          absl::btree_set<int> fwd_closure = {i};
          bool pure_depends_on_i = false;
          for (auto it = it_i + 1; it <= it_last_pure; ++it) {
            bool dep = false;
            for (const Link& l : base_graph.log_links[static_cast<size_t>(*it)]) {
              if (fwd_closure.contains(l.target)) {
                dep = true;
                break;
              }
            }
            if (dep) {
              if (pure_set.contains(*it)) {
                pure_depends_on_i = true;
                break;
              }
              fwd_closure.insert(*it);
            }
          }
          if (!pure_depends_on_i) {
            const int last_pure_node = *it_last_pure;
            std::vector<int> deferred;
            deferred.reserve(fwd_closure.size());
            for (auto it = it_i; it <= it_last_pure; ++it) {
              if (fwd_closure.contains(*it)) {
                deferred.push_back(*it);
              }
            }
            seed_in_base.erase(std::remove_if(seed_in_base.begin(), seed_in_base.end(),
                                              [&](int node) { return fwd_closure.contains(node); }),
                               seed_in_base.end());
            auto ins_it = std::find(seed_in_base.begin(), seed_in_base.end(), last_pure_node);
            seed_in_base.insert(ins_it + 1, deferred.begin(), deferred.end());
            // Now pull any `REG_EQUIV` load destination deaths sitting after `i`
            // (and their transitive dependencies after `i` that don't depend on `i`)
            // immediately before `i` so `validate_equiv_mem` sees `(j, d)` before `(REG_DEAD r)`
            // without deferring `i`'s own consumers past unrelated trailing stores.
            if (!equiv_deaths.empty()) {
              auto it_i_new = std::find(seed_in_base.begin(), seed_in_base.end(), i);
              if (it_i_new != seed_in_base.end()) {
                const absl::btree_set<int> eq_set(equiv_deaths.begin(), equiv_deaths.end());
                absl::btree_set<int> after_i_set;
                std::vector<int> stack;
                absl::btree_set<int> to_pull;
                for (auto it = it_i_new + 1; it != seed_in_base.end(); ++it) {
                  after_i_set.insert(*it);
                  if (eq_set.contains(*it) && to_pull.insert(*it).second) {
                    stack.push_back(*it);
                  }
                }
                bool eq_depends_on_i = false;
                while (!stack.empty()) {
                  const int cur = stack.back();
                  stack.pop_back();
                  for (const Link& l : base_graph.log_links[static_cast<size_t>(cur)]) {
                    if (fwd_closure.contains(l.target)) {
                      eq_depends_on_i = true;
                      break;
                    }
                    if (after_i_set.contains(l.target) && to_pull.insert(l.target).second) {
                      stack.push_back(l.target);
                    }
                  }
                  if (eq_depends_on_i) break;
                }
                if (!eq_depends_on_i && !to_pull.empty()) {
                  std::vector<int> pulled;
                  pulled.reserve(to_pull.size());
                  for (auto it = it_i_new + 1; it != seed_in_base.end(); ++it) {
                    if (to_pull.contains(*it)) pulled.push_back(*it);
                  }
                  seed_in_base.erase(
                      std::remove_if(seed_in_base.begin(), seed_in_base.end(),
                                     [&](int node) { return to_pull.contains(node); }),
                      seed_in_base.end());
                  it_i_new = std::find(seed_in_base.begin(), seed_in_base.end(), i);
                  seed_in_base.insert(it_i_new, pulled.begin(), pulled.end());
                }
              }
            }
            any_inverted = true;
            continue;
          }
        }
      }
      if (mode == InvertedRegDeadSeedMode::kDeferAfterReaders && !later_readers.empty()) {
        auto it_i = std::find(seed_in_base.begin(), seed_in_base.end(), i);
        auto it_last = it_i;
        for (int j : later_readers) {
          auto it_j = std::find(seed_in_base.begin(), seed_in_base.end(), j);
          if (it_j != seed_in_base.end() && it_j > it_last) {
            it_last = it_j;
          }
        }
        if (it_i != seed_in_base.end() && it_last > it_i) {
          const absl::btree_set<int> later_set(later_readers.begin(), later_readers.end());
          absl::btree_set<int> fwd_closure = {i};
          bool later_depends_on_i = false;
          for (auto it = it_i + 1; it <= it_last; ++it) {
            bool dep = false;
            for (const Link& l : base_graph.log_links[static_cast<size_t>(*it)]) {
              if (fwd_closure.contains(l.target)) {
                dep = true;
                break;
              }
            }
            if (dep) {
              if (later_set.contains(*it)) {
                later_depends_on_i = true;
                break;
              }
              fwd_closure.insert(*it);
            }
          }
          if (!later_depends_on_i) {
            const int last_node = *it_last;
            std::vector<int> deferred;
            deferred.reserve(fwd_closure.size());
            for (auto it = it_i; it <= it_last; ++it) {
              if (fwd_closure.contains(*it)) {
                deferred.push_back(*it);
              }
            }
            seed_in_base.erase(std::remove_if(seed_in_base.begin(), seed_in_base.end(),
                                              [&](int node) { return fwd_closure.contains(node); }),
                               seed_in_base.end());
            auto ins_it = std::find(seed_in_base.begin(), seed_in_base.end(), last_node);
            seed_in_base.insert(ins_it + 1, deferred.begin(), deferred.end());
            any_inverted = true;
            continue;
          }
        }
      }
      for (int j : later_readers) {
        auto it_j = std::find(seed_in_base.begin(), seed_in_base.end(), j);
        auto it_i = std::find(seed_in_base.begin(), seed_in_base.end(), i);
        if (it_j == seed_in_base.end() || it_i == seed_in_base.end() || it_j <= it_i) {
          continue;
        }
        absl::btree_set<int> after_i_set;
        for (auto it = it_i + 1; it != seed_in_base.end(); ++it) {
          after_i_set.insert(*it);
        }
        absl::btree_set<int> to_hoist = {j};
        std::vector<int> stack = {j};
        bool depends_on_i = false;
        while (!stack.empty()) {
          const int cur = stack.back();
          stack.pop_back();
          for (const Link& l : base_graph.log_links[static_cast<size_t>(cur)]) {
            if (l.target == i) {
              depends_on_i = true;
              break;
            }
            if (after_i_set.contains(l.target) && to_hoist.insert(l.target).second) {
              stack.push_back(l.target);
            }
          }
          if (depends_on_i) {
            break;
          }
        }
        if (depends_on_i) {
          continue;
        }
        std::vector<int> hoist_seq;
        absl::btree_set<int> external_deps;
        for (int node : seed_in_base) {
          if (to_hoist.contains(node)) {
            hoist_seq.push_back(node);
            for (const Link& l : base_graph.log_links[static_cast<size_t>(node)]) {
              if (!to_hoist.contains(l.target)) {
                external_deps.insert(l.target);
              }
            }
          }
        }
        seed_in_base.erase(std::remove_if(seed_in_base.begin(), seed_in_base.end(),
                                          [&](int node) { return to_hoist.contains(node); }),
                           seed_in_base.end());
        it_i = std::find(seed_in_base.begin(), seed_in_base.end(), i);
        auto insert_it = seed_in_base.begin() + prologue_end;
        for (auto it = seed_in_base.begin(); it != it_i; ++it) {
          if (external_deps.contains(*it)) {
            insert_it = it + 1;
          }
        }
        if (insert_it > it_i) {
          insert_it = it_i;
        }
        seed_in_base.insert(insert_it, hoist_seq.begin(), hoist_seq.end());
        any_inverted = true;
      }
    }
  }
  if (!any_inverted) {
    return std::nullopt;
  }
  return seed_in_base;
}

bool HasInvertedPureReaderRegDeadInBody(absl::Span<const Insn> block, int prologue_end,
                                        int epilogue_begin, const MachineModel& mm,
                                        bool allow_outgoing_call_arg_copy) {
  const int begin = std::max(0, prologue_end);
  const int end = std::min(static_cast<int>(block.size()), epilogue_begin);
  std::vector<int> identity_order(block.size());
  for (size_t idx = 0; idx < block.size(); ++idx) {
    identity_order[idx] = static_cast<int>(idx);
  }
  for (int i = begin; i < end; ++i) {
    const Insn& insn = block[static_cast<size_t>(i)];
    if (insn.kind != Insn::Kind::kInsn || insn.pn.pattern.op == RtlOp::kUse ||
        insn.pn.pattern.op == RtlOp::kClobber || insn.pn.pattern.op == RtlOp::kNote ||
        insn.pn.reg_notes.empty()) {
      continue;
    }
    absl::btree_set<int> i_fdefs;
    absl::btree_set<int> i_pdefs;
    CollectHardRegDefSpans(insn.pn.pattern, mm, &i_fdefs, &i_pdefs);
    for (const RtlRegNote& note : insn.pn.reg_notes) {
      if (note.kind != RtlMachineMode::kRegDead || !note.datum.IsHardReg()) {
        continue;
      }
      const int dead_r = note.datum.RegNo();
      if (dead_r < 0 || dead_r >= kMipsFirstPseudoRegister) {
        continue;
      }
      const int nregs = std::max(1, mm.HardRegNRegs(dead_r, note.datum.mode));
      uint64_t remaining_mask = 0;
      for (int w = 0; w < nregs && w < 64; ++w) {
        remaining_mask |= (uint64_t{1} << w);
      }
      bool insn_defs_r = false;
      for (int w = 0; w < nregs; ++w) {
        if (i_fdefs.contains(dead_r + w) || i_pdefs.contains(dead_r + w)) {
          insn_defs_r = true;
          break;
        }
      }
      if (insn_defs_r) {
        continue;
      }
      for (int j = i + 1; j < end && remaining_mask != 0; ++j) {
        const Insn& j_insn = block[static_cast<size_t>(j)];
        if (j_insn.pn.pattern.op == RtlOp::kUse || j_insn.pn.pattern.op == RtlOp::kNote) {
          continue;
        }
        if (j_insn.pn.pattern.op != RtlOp::kClobber) {
          absl::btree_set<int> j_reads;
          CollectHardRegReadSpans(j_insn.pn.pattern, mm, &j_reads);
          if (j_insn.kind == Insn::Kind::kCall) {
            for (const RtlExpr& fu : j_insn.pn.call_fusage) {
              if (fu.op == RtlOp::kUse && fu.children.size() == 1) {
                CollectHardRegReadSpans(fu.children[0], mm, &j_reads);
              }
            }
          }
          bool has_live_read = false;
          for (int w = 0; w < nregs && w < 64; ++w) {
            if ((remaining_mask & (uint64_t{1} << w)) != 0 && j_reads.contains(dead_r + w)) {
              has_live_read = true;
              break;
            }
          }
          if (has_live_read &&
              !IsCrossClassFprToGprCopyReloadInheritedRead(block, identity_order, i, j, dead_r, mm,
                                                           allow_outgoing_call_arg_copy) &&
              !IsSpillStoreCopyReloadInheritedRead(block, identity_order, i, j, dead_r, mm)) {
            return true;
          }
        }
        absl::btree_set<int> j_fdefs;
        absl::btree_set<int> j_pdefs;
        CollectHardRegDefSpans(j_insn.pn.pattern, mm, &j_fdefs, &j_pdefs);
        for (int w = 0; w < nregs && w < 64; ++w) {
          if (j_fdefs.contains(dead_r + w) || j_pdefs.contains(dead_r + w) ||
              (j_insn.kind == Insn::Kind::kCall && mm.CallUsed(dead_r + w))) {
            remaining_mask &= ~(uint64_t{1} << w);
          }
        }
        if (remaining_mask == 0) {
          break;
        }
      }
    }
  }
  return false;
}

bool HasInvertedOutgoingCallArgFprToGprCopyInBody(absl::Span<const Insn> block, int prologue_end,
                                                  int epilogue_begin, const MachineModel& mm) {
  const int begin = std::max(0, prologue_end);
  const int end = std::min(static_cast<int>(block.size()), epilogue_begin);
  std::vector<int> identity_order(block.size());
  for (size_t idx = 0; idx < block.size(); ++idx) {
    identity_order[idx] = static_cast<int>(idx);
  }
  for (int i = begin; i < end; ++i) {
    const Insn& insn = block[static_cast<size_t>(i)];
    if (insn.kind != Insn::Kind::kInsn || insn.pn.reg_notes.empty()) {
      continue;
    }
    for (const RtlRegNote& note : insn.pn.reg_notes) {
      if (note.kind != RtlMachineMode::kRegDead || !note.datum.IsHardReg()) {
        continue;
      }
      const int dead_r = note.datum.RegNo();
      if (dead_r < kMipsFpRegFirst || dead_r >= kMipsFirstPseudoRegister) {
        continue;
      }
      const int nregs = std::max(1, mm.HardRegNRegs(dead_r, note.datum.mode));
      if (InsnDefinesHardRegSpan(insn, dead_r, nregs, mm)) {
        continue;
      }
      for (int j = i + 1; j < end; ++j) {
        const Insn& j_insn = block[static_cast<size_t>(j)];
        if (j_insn.pn.pattern.op == RtlOp::kUse || j_insn.pn.pattern.op == RtlOp::kNote) {
          continue;
        }
        if (j_insn.kind != Insn::Kind::kCall && j_insn.pn.pattern.op != RtlOp::kClobber &&
            InsnReadsHardRegSpan(j_insn, dead_r, nregs, mm) &&
            IsCrossClassFprToGprCopyReloadInheritedRead(block, identity_order, i, j, dead_r, mm,
                                                        /*allow_outgoing_call_arg_copy=*/true) &&
            IsOutgoingCallArgFprToGprCopy(block, identity_order, i, j, dead_r, mm)) {
          return true;
        }
        if (InsnDefinesHardRegSpan(j_insn, dead_r, nregs, mm) ||
            (j_insn.kind == Insn::Kind::kCall && mm.CallUsed(dead_r))) {
          break;
        }
      }
    }
  }
  return false;
}

absl::btree_set<size_t> CollectSchedReplayMismatchedBlocks(const RtlControlFlowGraph& replayed,
                                                           const RtlControlFlowGraph& expected,
                                                           bool check_reg_dead_on_non_jump) {
  absl::btree_set<size_t> mismatched;
  const size_t n = expected.rpo_blocks.size();
  if (replayed.rpo_blocks.size() != n) {
    for (size_t b = 0; b < n; ++b) {
      mismatched.insert(b);
    }
    return mismatched;
  }
  for (size_t b = 0; b < n; ++b) {
    const auto& act = replayed.rpo_blocks[b].instructions;
    const auto& exp = expected.rpo_blocks[b].instructions;
    if (act.size() != exp.size()) {
      mismatched.insert(b);
      continue;
    }
    for (size_t i = 0; i < act.size(); ++i) {
      if (!ReplayInsnsMatch(act[i], exp[i], check_reg_dead_on_non_jump)) {
        mismatched.insert(b);
        break;
      }
    }
  }
  return mismatched;
}

}  // namespace rom_nom_nom::lifter::sched_model
