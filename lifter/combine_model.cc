#include "lifter/combine_model.h"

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
#include "absl/types/span.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "lifter/mips_reg_alloc_common.h"
#include "lifter/rtl_liveness.h"
#include "lifter/rtl_match.h"

namespace rom_nom_nom::lifter::combine_model {
namespace {

inline constexpr int kStackPointerRegnum = 29;

int ExactLog2U32(UHostWideInt x) {
  if (x == 0 || (x & (x - 1U)) != 0) {
    return -1;
  }
  int log = 0;
  while ((x >>= 1U) != 0) {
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

int RegWordCount(RtlMachineMode mode, const CombineTargetConfig& cfg) {
  const int unit = cfg.UnitsPerWord();
  return (ModeByteSizeForCombine(mode) + unit - 1) / unit;
}

bool IsConstantP(const RtlExpr& expr) {
  return expr.op == RtlOp::kConstInt || expr.op == RtlOp::kConstDouble ||
         expr.op == RtlOp::kSymbolRef || expr.op == RtlOp::kLabelRef || expr.op == RtlOp::kConst ||
         expr.op == RtlOp::kHigh;
}

bool IsCompareOp(const RtlExpr& expr) {
  return expr.op == RtlOp::kUnknown && expr.raw_op == "compare";
}

bool SameModeInfo(RtlMachineMode m1, std::string_view raw1, RtlMachineMode m2,
                  std::string_view raw2) {
  return m1 == m2 && (m1 != RtlMachineMode::kUnknown || raw1 == raw2);
}

RtlExpr MakeCompareExpr(RtlMachineMode mode, std::string raw_mode, RtlExpr op0, RtlExpr op1) {
  RtlExpr cmp;
  cmp.op = RtlOp::kUnknown;
  cmp.raw_op = "compare";
  cmp.mode = mode;
  cmp.raw_mode = std::move(raw_mode);
  cmp.children.push_back(std::move(op0));
  cmp.children.push_back(std::move(op1));
  cmp.generic_items.push_back(
      RtlExpr::GenericItem{.kind = RtlExpr::GenericItem::Kind::kChildExpr, .child_index = 0});
  cmp.generic_items.push_back(
      RtlExpr::GenericItem{.kind = RtlExpr::GenericItem::Kind::kChildExpr, .child_index = 1});
  return cmp;
}

std::pair<RtlMachineMode, std::string> SelectCcModeMips(RtlOp op, const RtlExpr& x) {
  if (!IsFloatModeForCombine(x.mode)) {
    return {RtlMachineMode::kSi, ""};
  }
  if (op == RtlOp::kNe) {
    return {RtlMachineMode::kUnknown, "CC_REV_FP"};
  }
  return {RtlMachineMode::kUnknown, "CC_FP"};
}

// Mirrors `regclass.c:405-474` (`init_reg_modes` / `choose_hard_reg_mode(i, 1)`).
RtlMachineMode ChooseHardRegRawMode(int regno, const CombineTargetConfig& cfg) {
  static constexpr RtlMachineMode kIntModes[] = {
      RtlMachineMode::kQi,
      RtlMachineMode::kHi,
      RtlMachineMode::kSi,
      RtlMachineMode::kDi,
  };
  static constexpr RtlMachineMode kFloatModes[] = {
      RtlMachineMode::kSf,
      RtlMachineMode::kDf,
  };
  RtlMachineMode found = RtlMachineMode::kVoid;
  for (RtlMachineMode m : kIntModes) {
    if (HardRegnoNregs(regno, {m, ""}, cfg.mips_cfg) == 1 &&
        HardRegnoModeOk(regno, {m, ""}, cfg.mips_cfg)) {
      found = m;
    }
  }
  if (found != RtlMachineMode::kVoid) {
    return found;
  }
  for (RtlMachineMode m : kFloatModes) {
    if (HardRegnoNregs(regno, {m, ""}, cfg.mips_cfg) == 1 &&
        HardRegnoModeOk(regno, {m, ""}, cfg.mips_cfg)) {
      found = m;
    }
  }
  if (found != RtlMachineMode::kVoid) {
    return found;
  }
  if (HardRegnoNregs(regno, {RtlMachineMode::kCc, ""}, cfg.mips_cfg) == 1 &&
      HardRegnoModeOk(regno, {RtlMachineMode::kCc, ""}, cfg.mips_cfg)) {
    return RtlMachineMode::kCc;
  }
  return cfg.target_64bit ? RtlMachineMode::kDi : RtlMachineMode::kSi;
}

bool IsJumpPattern(const RtlExpr& pat) {
  if (pat.op == RtlOp::kReturn || pat.op == RtlOp::kAddrVec || pat.op == RtlOp::kAddrDiffVec) {
    return true;
  }
  if (pat.IsSet() && pat.SetDest().op == RtlOp::kPc) {
    return true;
  }
  if (pat.op == RtlOp::kParallel && !pat.children.empty()) {
    const RtlExpr& first = pat.children[0];
    return first.op == RtlOp::kReturn || (first.IsSet() && first.SetDest().op == RtlOp::kPc);
  }
  return false;
}

bool IsUncondJumpOrReturnPattern(const RtlExpr& pat) {
  if (pat.op == RtlOp::kReturn) {
    return true;
  }
  if (pat.IsSet() && pat.SetDest().op == RtlOp::kPc && pat.SetSrc().op != RtlOp::kIfThenElse &&
      pat.SetSrc().op != RtlOp::kPc) {
    return true;
  }
  if (pat.op == RtlOp::kParallel && !pat.children.empty()) {
    const RtlExpr& first = pat.children[0];
    if (first.op == RtlOp::kReturn) {
      return true;
    }
    if (first.IsSet() && first.SetDest().op == RtlOp::kPc &&
        first.SetSrc().op != RtlOp::kIfThenElse && first.SetSrc().op != RtlOp::kPc) {
      return true;
    }
  }
  return false;
}

bool IsSimpleJumpInsn(const CombineInsn& insn) {
  return insn.is_jump && insn.pattern.IsSet() && insn.pattern.SetDest().op == RtlOp::kPc &&
         insn.pattern.SetSrc().op == RtlOp::kLabelRef;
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

bool IsValidAsmOperands(const RtlExpr& pat) {
  if (pat.op == RtlOp::kAsmOperands) {
    return true;
  }
  if (pat.IsSet() && pat.SetSrc().op == RtlOp::kAsmOperands) {
    return true;
  }
  if (pat.op == RtlOp::kParallel) {
    for (const RtlExpr& elt : pat.children) {
      if (elt.op == RtlOp::kAsmOperands ||
          (elt.IsSet() && elt.SetSrc().op == RtlOp::kAsmOperands)) {
        return true;
      }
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

bool FindRegnoFusage(const CombineInsn& insn, RtlOp kind, int regno,
                     const CombineTargetConfig& cfg) {
  if (!insn.is_call) {
    return false;
  }
  for (const RtlExpr& item : insn.call_fusage) {
    if (item.op == kind && !item.children.empty() && item.children[0].op == RtlOp::kReg) {
      const int r = item.children[0].RegNo();
      const int end = RegEndNo(item.children[0], cfg);
      if (regno >= r && regno < end) {
        return true;
      }
    }
  }
  return false;
}

bool FindRegnoNote(const CombineInsn& insn, RtlMachineMode kind, int regno,
                   const CombineTargetConfig& cfg) {
  for (const RtlRegNote& n : insn.reg_notes) {
    if (n.kind != kind || n.datum.op != RtlOp::kReg) {
      continue;
    }
    const int r = n.datum.RegNo();
    const int end = RegEndNo(n.datum, cfg);
    if (regno >= r && regno < end) {
      return true;
    }
  }
  return false;
}

// Mirrors `rtlanal.c:231-290` (`reg_mentioned_p`), including `CODE_LABEL` vs
// `LABEL_REF` matching and register comparison by `REGNO`.
bool RegMentionedInRtx(const RtlExpr& reg, const RtlExpr& in) {
  if (in.op == RtlOp::kLabelRef && reg.op == RtlOp::kCodeLabel) {
    if (!in.str_val.empty()) {
      for (const RtlExpr::GenericItem& item : reg.generic_items) {
        if (item.kind == RtlExpr::GenericItem::Kind::kBareAtom && item.text == in.str_val) {
          return true;
        }
      }
    }
    if (in.int_val != 0) {
      for (const RtlExpr::GenericItem& item : reg.generic_items) {
        if (item.kind == RtlExpr::GenericItem::Kind::kInt && item.int_val == in.int_val) {
          return true;
        }
      }
    }
    return false;
  }
  if (in.op == RtlOp::kReg) {
    return reg.op == RtlOp::kReg && in.RegNo() == reg.RegNo();
  }
  if (in.op == RtlOp::kScratch || in.op == RtlOp::kCc0 || in.op == RtlOp::kPc ||
      in.op == RtlOp::kConstDouble) {
    return false;
  }
  if (in.op == RtlOp::kConstInt) {
    return reg.op == RtlOp::kConstInt &&
           static_cast<HostWideInt>(in.int_val) == static_cast<HostWideInt>(reg.int_val);
  }
  if (reg.op == in.op && RtxEqualP(reg, in)) {
    return true;
  }
  for (const RtlExpr& ch : in.children) {
    if (RegMentionedInRtx(reg, ch)) {
      return true;
    }
  }
  return false;
}

// Mirrors `combine.c:10529-10570` (`reg_bitfield_target_p`).
bool RegBitfieldTargetP(const RtlExpr& x, const RtlExpr& body, const CombineTargetConfig& cfg) {
  if (x.op != RtlOp::kReg) {
    return false;
  }
  if (body.IsSet()) {
    const RtlExpr& dest = body.SetDest();
    const RtlExpr* target = nullptr;
    if (dest.op == RtlOp::kZeroExtract && !dest.children.empty()) {
      target = &dest.children[0];
    } else if (dest.op == RtlOp::kStrictLowPart && !dest.children.empty() &&
               dest.children[0].op == RtlOp::kSubreg && !dest.children[0].children.empty()) {
      target = &dest.children[0].children[0];
    } else {
      return false;
    }
    if (target->op == RtlOp::kSubreg && !target->children.empty()) {
      target = &target->children[0];
    }
    if (target->op != RtlOp::kReg) {
      return false;
    }
    const int tregno = target->RegNo();
    const int regno = x.RegNo();
    if (tregno >= kFirstPseudoRegister || regno >= kFirstPseudoRegister) {
      return tregno == regno;
    }
    const int endt = RegEndNo(*target, cfg);
    const int endr = RegEndNo(x, cfg);
    return endr > tregno && regno < endt;
  }
  if (body.op == RtlOp::kParallel) {
    for (int i = static_cast<int>(body.children.size()) - 1; i >= 0; --i) {
      if (RegBitfieldTargetP(x, body.children[i], cfg)) {
        return true;
      }
    }
  }
  return false;
}

// Mirrors `combine.c:10254-10347` (`mark_used_regs_combine`).
void MarkUsedRegsCombineRec(const RtlExpr& x, const CombineTargetConfig& cfg, HardRegSet* out) {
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
      return;
    case RtlOp::kClobber:
      if (!x.children.empty() && x.children[0].op == RtlOp::kMem &&
          !x.children[0].children.empty()) {
        MarkUsedRegsCombineRec(x.children[0].children[0], cfg, out);
      }
      return;
    case RtlOp::kReg: {
      const int r = x.RegNo();
      if (r >= 0 && r < kFirstPseudoRegister) {
        if (r == kStackPointerRegnum || r == kFramePointerRegnum || r == kArgPointerRegnum) {
          return;
        }
        const int end = RegEndNo(x, cfg);
        for (int i = r; i < end && i < kFirstPseudoRegister; ++i) {
          out->SetBit(i);
        }
      }
      return;
    }
    case RtlOp::kSet:
      if (x.children.size() == 2) {
        const RtlExpr* testreg = &x.children[0];
        while ((testreg->op == RtlOp::kSubreg || testreg->op == RtlOp::kZeroExtract ||
                testreg->op == RtlOp::kSignExtract || testreg->op == RtlOp::kStrictLowPart) &&
               !testreg->children.empty()) {
          testreg = &testreg->children[0];
        }
        if (testreg->op == RtlOp::kMem && !testreg->children.empty()) {
          MarkUsedRegsCombineRec(testreg->children[0], cfg, out);
        }
        MarkUsedRegsCombineRec(x.children[1], cfg, out);
      }
      return;
    default:
      break;
  }
  for (const RtlExpr& ch : x.children) {
    MarkUsedRegsCombineRec(ch, cfg, out);
  }
}

HardRegSet MarkUsedRegsCombine(const RtlExpr& pat, const CombineTargetConfig& cfg) {
  HardRegSet used;
  MarkUsedRegsCombineRec(pat, cfg, &used);
  return used;
}

// Arena-backed doubly-linked instruction stream mirroring GCC's RTX insn chain
// with stable node IDs across `emit_insn_before`/`emit_insn_after`/`emit_barrier_after`.
struct CombineStream {
  std::vector<CombineInsn> nodes;
  std::vector<int> orig_block_insn_idx;
  std::vector<std::optional<RtlInsn>> orig_rtl_insn;
  int head = -1;
  int tail = -1;
  std::vector<int> bb_head;
  std::vector<int> bb_end;
  int this_basic_block = -1;
  int added_links_insn = -1;
  absl::btree_map<int, RtlExpr> regno_reg_rtx;
  absl::btree_map<int, int> reg_n_refs;
  absl::btree_map<int, int> reg_n_deaths;
  absl::btree_map<int, int> libcall_to_retval;
  absl::btree_map<int, int> retval_to_libcall;

  int AppendNode(CombineInsn node, int orig_idx = -1,
                 std::optional<RtlInsn> rtl_in = std::nullopt) {
    const int id = static_cast<int>(nodes.size());
    node.linked_stream = true;
    node.prev_idx = tail;
    node.next_idx = -1;
    if (tail >= 0) {
      nodes[tail].next_idx = id;
    } else {
      head = id;
    }
    tail = id;
    nodes.push_back(std::move(node));
    orig_block_insn_idx.push_back(orig_idx);
    orig_rtl_insn.push_back(std::move(rtl_in));
    return id;
  }

  int InsertAfter(int anchor_idx, CombineInsn node) {
    const int id = static_cast<int>(nodes.size());
    node.linked_stream = true;
    const int nxt = nodes[anchor_idx].next_idx;
    node.prev_idx = anchor_idx;
    node.next_idx = nxt;
    nodes[anchor_idx].next_idx = id;
    if (nxt >= 0) {
      nodes[nxt].prev_idx = id;
    } else {
      tail = id;
    }
    nodes.push_back(std::move(node));
    orig_block_insn_idx.push_back(-1);
    orig_rtl_insn.push_back(std::nullopt);
    return id;
  }

  int InsertBefore(int anchor_idx, CombineInsn node) {
    const int id = static_cast<int>(nodes.size());
    node.linked_stream = true;
    const int prv = nodes[anchor_idx].prev_idx;
    node.prev_idx = prv;
    node.next_idx = anchor_idx;
    nodes[anchor_idx].prev_idx = id;
    if (prv >= 0) {
      nodes[prv].next_idx = id;
    } else {
      head = id;
    }
    nodes.push_back(std::move(node));
    orig_block_insn_idx.push_back(-1);
    orig_rtl_insn.push_back(std::nullopt);
    return id;
  }
};

int NextNonnoteInsnIdx(const CombineStream& stream, int idx) {
  if (idx < 0) {
    return -1;
  }
  int p = stream.nodes[idx].next_idx;
  while (p >= 0 && (stream.nodes[p].is_deleted_note || stream.nodes[p].is_loop_note)) {
    p = stream.nodes[p].next_idx;
  }
  return p;
}

int PrevNonnoteInsnIdx(const CombineStream& stream, int idx) {
  if (idx < 0) {
    return -1;
  }
  int p = stream.nodes[idx].prev_idx;
  while (p >= 0 && (stream.nodes[p].is_deleted_note || stream.nodes[p].is_loop_note)) {
    p = stream.nodes[p].prev_idx;
  }
  return p;
}

int NextRealInsnIdx(const CombineStream& stream, int idx) {
  if (idx < 0) {
    return -1;
  }
  int p = stream.nodes[idx].next_idx;
  while (p >= 0 && !stream.nodes[p].IsRealInsn()) {
    p = stream.nodes[p].next_idx;
  }
  return p;
}

int PrevRealInsnIdx(const CombineStream& stream, int idx) {
  if (idx < 0) {
    return -1;
  }
  int p = stream.nodes[idx].prev_idx;
  while (p >= 0 && !stream.nodes[p].IsRealInsn()) {
    p = stream.nodes[p].prev_idx;
  }
  return p;
}

// Mirrors `combine.c:8368-8455` (`recog_for_combine`).
int RecogForCombine(RtlExpr* pnewpat, int insn_idx, std::vector<RtlRegNote>* pnotes,
                    const HardRegSet& newpat_used_regs, const CombineStream& stream,
                    const CombineValueState& state, const CombineTargetConfig& cfg,
                    bool* stripped_clobbers = nullptr) {
  pnotes->clear();
  if (stripped_clobbers != nullptr) {
    *stripped_clobbers = false;
  }
  RtlExpr pat = *pnewpat;
  if (pat.op == RtlOp::kParallel) {
    for (const RtlExpr& elt : pat.children) {
      if (elt.op == RtlOp::kClobber && !elt.children.empty() &&
          elt.children[0].op == RtlOp::kConstInt && elt.children[0].int_val == 0) {
        return -1;
      }
    }
  }
  const RecognizedInsn rec = RecogMipsInsnForCombine(pat, cfg);
  bool did_strip = false;
  if (pat.op == RtlOp::kParallel &&
      (rec.stripped_clobbers || (rec.insn_code < 0 && !HasAsmOperands(pat)))) {
    std::vector<RtlExpr> kept;
    for (const RtlExpr& elt : pat.children) {
      if (elt.op != RtlOp::kClobber) {
        kept.push_back(elt);
      }
    }
    if (!kept.empty() && kept.size() < pat.children.size()) {
      pat = (kept.size() == 1) ? std::move(kept[0]) : RtlExpr::MakeParallel(std::move(kept));
      did_strip = true;
    }
  }
  if (rec.insn_code < 0) {
    // Mirrors `combine.c:8399-8451`: stripped `CLOBBER`s are written back into
    // `*pnewpat` even when the retry `recog` still returns `-1`, enabling
    // subsequent 2-`SET` `REG_UNUSED` drop or 3->2 splitting.
    if (did_strip) {
      *pnewpat = std::move(pat);
      if (stripped_clobbers != nullptr) {
        *stripped_clobbers = true;
      }
    }
    return -1;
  }
  std::vector<RtlRegNote> notes;
  if (!rec.added_clobbers.empty()) {
    std::vector<RtlExpr> elems;
    if (pat.op == RtlOp::kParallel) {
      elems = pat.children;
    } else {
      elems.push_back(pat);
    }
    for (const RtlExpr& clob : rec.added_clobbers) {
      const RtlExpr& target = clob.children[0];
      if (target.op == RtlOp::kReg &&
          !state.RegDeadAtP(target, stream.nodes, insn_idx, newpat_used_regs, cfg)) {
        if (did_strip) {
          *pnewpat = std::move(pat);
          if (stripped_clobbers != nullptr) {
            *stripped_clobbers = true;
          }
        }
        return -1;
      }
      RtlRegNote note;
      note.kind = RtlMachineMode::kRegUnused;
      note.list_op = RtlOp::kExprList;
      note.datum = target;
      // Mirrors `combine.c:8445-8446` prepend order.
      notes.insert(notes.begin(), std::move(note));
      elems.push_back(clob);
    }
    pat = RtlExpr::MakeParallel(std::move(elems));
  }
  *pnewpat = std::move(pat);
  *pnotes = std::move(notes);
  if (stripped_clobbers != nullptr) {
    *stripped_clobbers = did_strip;
  }
  return rec.insn_code;
}

// Mirrors `combine.c:10355-10368` (`remove_death`).
std::optional<RtlRegNote> RemoveDeath(int regno, int insn_idx, CombineStream* stream,
                                      const CombineTargetConfig& cfg) {
  auto& notes = stream->nodes[insn_idx].reg_notes;
  for (auto it = notes.begin(); it != notes.end(); ++it) {
    if (it->kind != RtlMachineMode::kRegDead || it->datum.op != RtlOp::kReg) {
      continue;
    }
    const int r = it->datum.RegNo();
    const int end = RegEndNo(it->datum, cfg);
    if (regno >= r && regno < end) {
      RtlRegNote found = *it;
      --stream->reg_n_deaths[regno];
      notes.erase(it);
      return found;
    }
  }
  return std::nullopt;
}

// Mirrors `combine.c:10379-10523` (`move_deaths`).
void MoveDeaths(const RtlExpr& x, int from_cuid, int to_insn_idx, std::vector<RtlRegNote>* pnotes,
                CombineStream* stream, CombineValueState* state, const CombineTargetConfig& cfg) {
  if (x.op == RtlOp::kReg) {
    const int regno = x.RegNo();
    const auto dead_it = state->reg_last_death_idx.find(regno);
    if (dead_it == state->reg_last_death_idx.end() || dead_it->second < 0) {
      return;
    }
    const int where_dead = dead_it->second;
    int before_dead = where_dead;
    while (before_dead >= 0 && stream->nodes[before_dead].cuid == 0) {
      before_dead = stream->nodes[before_dead].prev_idx;
    }
    int after_dead = where_dead;
    while (after_dead >= 0 && stream->nodes[after_dead].cuid == 0) {
      after_dead = stream->nodes[after_dead].next_idx;
    }
    const int to_cuid = stream->nodes[to_insn_idx].cuid;
    if (before_dead >= 0 && after_dead >= 0 && stream->nodes[before_dead].cuid >= from_cuid &&
        (stream->nodes[after_dead].cuid < to_cuid ||
         (where_dead != after_dead && stream->nodes[after_dead].cuid == to_cuid))) {
      std::optional<RtlRegNote> note = RemoveDeath(regno, where_dead, stream, cfg);
      if (note.has_value() && regno < kFirstPseudoRegister && note->datum.op == RtlOp::kReg &&
          ModeByteSizeForCombine(note->datum.mode) != ModeByteSizeForCombine(x.mode)) {
        const int deadregno = note->datum.RegNo();
        const int deadend = RegEndNo(note->datum, cfg);
        const int ourend = RegEndNo(x, cfg);
        for (int i = deadregno; i < deadend; ++i) {
          if (i < regno || i >= ourend) {
            RtlRegNote piece_note;
            piece_note.kind = RtlMachineMode::kRegDead;
            piece_note.list_op = RtlOp::kExprList;
            piece_note.datum = RtlExpr::MakeReg(ChooseHardRegRawMode(i, cfg), i);
            stream->nodes[where_dead].reg_notes.insert(stream->nodes[where_dead].reg_notes.begin(),
                                                       std::move(piece_note));
          }
        }
      } else if (!note.has_value() && regno < kFirstPseudoRegister &&
                 HardRegnoNregs(regno, {x.mode, x.raw_mode}, cfg.mips_cfg) > 1) {
        const int ourend = RegEndNo(x, cfg);
        std::vector<RtlRegNote> oldnotes;
        for (int i = regno + 1; i < ourend; ++i) {
          MoveDeaths(RtlExpr::MakeReg(ChooseHardRegRawMode(i, cfg), i), from_cuid, to_insn_idx,
                     &oldnotes, stream, state, cfg);
        }
      }
      if (note.has_value() &&
          SameModeInfo(note->datum.mode, note->datum.raw_mode, x.mode, x.raw_mode)) {
        pnotes->insert(pnotes->begin(), *note);
      } else {
        RtlRegNote fresh;
        fresh.kind = RtlMachineMode::kRegDead;
        fresh.list_op = RtlOp::kExprList;
        fresh.datum = x;
        pnotes->insert(pnotes->begin(), std::move(fresh));
      }
      ++stream->reg_n_deaths[regno];
    }
    return;
  }

  if (x.op == RtlOp::kSet && x.children.size() == 2) {
    MoveDeaths(x.children[1], from_cuid, to_insn_idx, pnotes, stream, state, cfg);
    const RtlExpr* dest = &x.children[0];
    // Verbatim `combine.c:10480-10490` (preserving GCC 2.7.2's exact `==`
    // word-count test on `SUBREG`).
    if (dest->op == RtlOp::kZeroExtract || dest->op == RtlOp::kStrictLowPart ||
        (dest->op == RtlOp::kSubreg && !dest->children.empty() &&
         RegWordCount(dest->mode, cfg) == RegWordCount(dest->children[0].mode, cfg))) {
      MoveDeaths(*dest, from_cuid, to_insn_idx, pnotes, stream, state, cfg);
      return;
    }
    if (dest->op == RtlOp::kSubreg && !dest->children.empty()) {
      dest = &dest->children[0];
    }
    if (dest->op == RtlOp::kMem && !dest->children.empty()) {
      MoveDeaths(dest->children[0], from_cuid, to_insn_idx, pnotes, stream, state, cfg);
    }
    return;
  }

  if (x.op == RtlOp::kClobber) {
    return;
  }

  if (x.op == RtlOp::kParallel || x.op == RtlOp::kUnspec || x.op == RtlOp::kUnspecVolatile ||
      x.op == RtlOp::kAsmOperands) {
    for (int j = static_cast<int>(x.children.size()) - 1; j >= 0; --j) {
      MoveDeaths(x.children[j], from_cuid, to_insn_idx, pnotes, stream, state, cfg);
    }
    return;
  }
  for (const RtlExpr& ch : x.children) {
    MoveDeaths(ch, from_cuid, to_insn_idx, pnotes, stream, state, cfg);
  }
}

// Mirrors `combine.c:10998-11083` (`distribute_links`).
void DistributeLinks(absl::Span<const int> links, CombineStream* stream,
                     const CombineTargetConfig& cfg) {
  const int next_bb_head = (stream->this_basic_block >= 0 &&
                            stream->this_basic_block + 1 < static_cast<int>(stream->bb_head.size()))
                               ? stream->bb_head[stream->this_basic_block + 1]
                               : -1;
  for (int target_idx : links) {
    if (target_idx < 0 || target_idx >= static_cast<int>(stream->nodes.size()) ||
        !stream->nodes[target_idx].IsRealInsn()) {
      continue;
    }
    const RtlExpr* set = SingleSetForInsn(stream->nodes[target_idx]);
    if (set == nullptr) {
      continue;
    }
    const RtlExpr* reg = &set->SetDest();
    while ((reg->op == RtlOp::kSubreg || reg->op == RtlOp::kZeroExtract ||
            reg->op == RtlOp::kSignExtract || reg->op == RtlOp::kStrictLowPart) &&
           !reg->children.empty()) {
      reg = &reg->children[0];
    }

    int place = -1;
    for (int insn_idx = stream->nodes[target_idx].next_idx;
         insn_idx >= 0 && insn_idx != next_bb_head; insn_idx = stream->nodes[insn_idx].next_idx) {
      if (stream->nodes[insn_idx].IsRealInsn() &&
          RegOverlapMentionedP(*reg, stream->nodes[insn_idx].pattern, cfg)) {
        if (RegReferencedP(*reg, stream->nodes[insn_idx].pattern, cfg)) {
          place = insn_idx;
        }
        break;
      }
      if (stream->nodes[insn_idx].is_call &&
          FindRegFusage(stream->nodes[insn_idx], RtlOp::kUse, *reg, cfg)) {
        place = insn_idx;
        break;
      }
    }

    if (place >= 0) {
      auto& place_links = stream->nodes[place].log_links;
      if (std::find(place_links.begin(), place_links.end(), target_idx) == place_links.end()) {
        place_links.insert(place_links.begin(), target_idx);
        if (stream->nodes[place].cuid > 0 &&
            (stream->added_links_insn < 0 ||
             stream->nodes[stream->added_links_insn].cuid > stream->nodes[place].cuid)) {
          stream->added_links_insn = place;
        }
      }
    }
  }
}

bool MatchesElimReg(const RtlExpr& datum, const RtlExpr* elim) {
  if (elim == nullptr) {
    return false;
  }
  // Mirrors `combine.c:10601, 10741`: pseudos share `regno_reg_rtx[regno]`,
  // whereas hard regs (`emit-rtl.c:353`) are distinct `gen_rtx` allocations
  // except for fixed pointers (`$sp`, `$fp`, `$argp`).
  if (datum.IsPseudoReg() && elim->IsPseudoReg()) {
    return datum.RegNo() == elim->RegNo();
  }
  return datum.op == RtlOp::kReg && elim->op == RtlOp::kReg && datum.RegNo() == elim->RegNo() &&
         datum.mode == elim->mode &&
         (datum.RegNo() == kStackPointerRegnum || datum.RegNo() == kFramePointerRegnum ||
          datum.RegNo() == kArgPointerRegnum);
}

// Forward declaration for recursive dead-insn deletion inside `DistributeNotes`.
void DistributeNotes(std::vector<RtlRegNote> notes, int from_insn_idx, int i3_idx, int i2_idx,
                     const RtlExpr* elim_i2, const RtlExpr* elim_i1, CombineStream* stream,
                     CombineValueState* state, const CombineTargetConfig& cfg,
                     bool drop_old_scratch_unused = false);

// Mirrors `combine.c:10885-10960`: partial death splitting for multi-reg hard regs.
void SplitPartialHardRegDeath(int* place_ptr, const RtlExpr& datum, CombineStream* stream,
                              const CombineTargetConfig& cfg) {
  int& place = *place_ptr;
  if (place < 0 || datum.op != RtlOp::kReg) {
    return;
  }
  const int regno = datum.RegNo();
  if (regno >= kFirstPseudoRegister ||
      HardRegnoNregs(regno, {datum.mode, datum.raw_mode}, cfg.mips_cfg) <= 1) {
    return;
  }
  const int endregno = RegEndNo(datum, cfg);
  bool all_used = true;
  for (int i = regno; i < endregno; ++i) {
    const RtlExpr piece = RtlExpr::MakeReg(ChooseHardRegRawMode(i, cfg), i);
    // Mirrors `combine.c:10894-10896`: exact `[i, i + 1)` hard-reg overlap.
    if (!RefersToRegnoP(i, i + 1, stream->nodes[place].pattern, cfg) &&
        !FindRegnoFusage(stream->nodes[place], RtlOp::kUse, i, cfg)) {
      int p = place;
      bool already_present = false;
      while (true) {
        const int prv = stream->nodes[p].prev_idx;
        if (prv < 0 || !stream->nodes[prv].IsRealInsn() || stream->nodes[prv].is_jump ||
            stream->nodes[prv].is_call || stream->nodes[prv].pattern.op != RtlOp::kUse ||
            stream->nodes[prv].pattern.children.empty()) {
          break;
        }
        if (RtxEqualP(piece, stream->nodes[prv].pattern.children[0])) {
          already_present = true;
          break;
        }
        p = prv;
      }
      if (!already_present) {
        CombineInsn use_insn;
        use_insn.pattern = RtlExpr::MakeUse(piece);
        use_insn.cuid = 0;
        use_insn.block_idx = stream->nodes[place].block_idx;
        RtlRegNote dn;
        dn.kind = RtlMachineMode::kRegDead;
        dn.list_op = RtlOp::kExprList;
        dn.datum = piece;
        use_insn.reg_notes.push_back(std::move(dn));
        stream->InsertBefore(p, std::move(use_insn));
      }
      all_used = false;
    }
  }
  if (all_used) {
    for (int i = regno; i < endregno; ++i) {
      if (DeadOrSetRegnoP(stream->nodes[place], i, cfg)) {
        all_used = false;
        break;
      }
    }
  }
  if (!all_used) {
    for (int i = regno; i < endregno; ++i) {
      const RtlExpr piece = RtlExpr::MakeReg(ChooseHardRegRawMode(i, cfg), i);
      if ((RegReferencedP(piece, stream->nodes[place].pattern, cfg) ||
           (stream->nodes[place].is_call &&
            FindRegFusage(stream->nodes[place], RtlOp::kUse, piece, cfg))) &&
          !DeadOrSetP(stream->nodes[place], piece, cfg) &&
          !RegBitfieldTargetP(piece, stream->nodes[place].pattern, cfg)) {
        RtlRegNote dn;
        dn.kind = RtlMachineMode::kRegDead;
        dn.list_op = RtlOp::kExprList;
        dn.datum = piece;
        stream->nodes[place].reg_notes.insert(stream->nodes[place].reg_notes.begin(),
                                              std::move(dn));
      }
    }
    place = -1;
  }
}

// Mirrors `combine.c:10716-10962` (`case REG_DEAD:` in `distribute_notes`).
void DistributeRegDeadNote(RtlRegNote* note_ptr, int from_insn_idx, int i3_idx, int i2_idx,
                           const RtlExpr* elim_i2, const RtlExpr* elim_i1, int* place_ptr,
                           CombineStream* stream, CombineValueState* state,
                           const CombineTargetConfig& cfg) {
  RtlRegNote& note = *note_ptr;
  const RtlExpr& datum = note.datum;
  int& place = *place_ptr;

  if (from_insn_idx >= 0 && stream->nodes[from_insn_idx].is_call &&
      FindRegFusage(stream->nodes[from_insn_idx], RtlOp::kUse, datum, cfg)) {
    place = from_insn_idx;
  } else if (RegReferencedP(datum, stream->nodes[i3_idx].pattern, cfg)) {
    place = i3_idx;
  } else if (i2_idx >= 0 && NextNonnoteInsnIdx(*stream, i2_idx) == i3_idx &&
             RegReferencedP(datum, stream->nodes[i2_idx].pattern, cfg)) {
    place = i2_idx;
  }

  if (MatchesElimReg(datum, elim_i2) || MatchesElimReg(datum, elim_i1)) {
    return;
  }

  if (place == i3_idx && i2_idx >= 0 && datum.op == RtlOp::kReg &&
      stream->reg_n_refs[datum.RegNo()] == 2 &&
      RegReferencedP(datum, stream->nodes[i2_idx].pattern, cfg)) {
    stream->reg_n_refs[datum.RegNo()] = 3;
  }

  if (place < 0) {
    int tem = PrevNonnoteInsnIdx(*stream, i3_idx);
    for (; place < 0 && tem >= 0 && stream->nodes[tem].IsRealInsn() && !stream->nodes[tem].is_jump;
         tem = PrevNonnoteInsnIdx(*stream, tem)) {
      if (RegSetP(datum, stream->nodes[tem].pattern, cfg)) {
        const RtlExpr* set = SingleSetForInsn(stream->nodes[tem]);
        if (set != nullptr && !IsSideEffectsP(set->SetSrc()) &&
            (RtxEqualP(datum, set->SetDest()) ||
             (set->SetDest().op == RtlOp::kSubreg && !set->SetDest().children.empty() &&
              RtxEqualP(datum, set->SetDest().children[0])))) {
          // Dead single-SET recursive deletion (`combine.c:10784-10793`).
          std::vector<RtlRegNote> tem_notes = std::move(stream->nodes[tem].reg_notes);
          std::vector<int> tem_links = std::move(stream->nodes[tem].log_links);
          stream->nodes[tem].reg_notes.clear();
          stream->nodes[tem].log_links.clear();
          stream->nodes[tem].pattern = RtlExpr::MakePc();
          DistributeNotes(std::move(tem_notes), tem, tem, -1, nullptr, nullptr, stream, state, cfg);
          DistributeLinks(tem_links, stream, cfg);
          stream->nodes[tem].is_deleted_note = true;
          stream->nodes[tem].is_call = false;
          stream->nodes[tem].is_jump = false;
        } else {
          note.kind = RtlMachineMode::kRegUnused;
          if (datum.op != RtlOp::kReg ||
              !FindRegnoNote(stream->nodes[tem], RtlMachineMode::kRegUnused, datum.RegNo(), cfg)) {
            place = tem;
          }
          break;
        }
      } else if (RegReferencedP(datum, stream->nodes[tem].pattern, cfg) ||
                 (stream->nodes[tem].is_call &&
                  FindRegFusage(stream->nodes[tem], RtlOp::kUse, datum, cfg))) {
        place = tem;
        if (i2_idx >= 0 && stream->nodes[place].cuid > 0 &&
            stream->nodes[place].cuid > stream->nodes[i2_idx].cuid && from_insn_idx >= 0 &&
            stream->nodes[from_insn_idx].cuid > stream->nodes[i2_idx].cuid &&
            RegReferencedP(datum, stream->nodes[i2_idx].pattern, cfg)) {
          std::vector<int> p_links = std::move(stream->nodes[place].log_links);
          stream->nodes[place].log_links.clear();
          DistributeLinks(p_links, stream, cfg);
        }
        break;
      }
    }

    if (note.kind == RtlMachineMode::kRegDead && place < 0 && tem >= 0) {
      CombineInsn use_insn;
      use_insn.pattern = RtlExpr::MakeUse(datum);
      use_insn.cuid = 0;
      use_insn.block_idx = stream->nodes[i3_idx].block_idx;
      place = stream->InsertAfter(tem, std::move(use_insn));
      if (stream->this_basic_block > 0 && stream->bb_end[stream->this_basic_block - 1] == tem) {
        stream->bb_head[stream->this_basic_block] = place;
      }
    }
  }

  if (place >= 0 && note.kind == RtlMachineMode::kRegDead && datum.op == RtlOp::kReg) {
    const int regno = datum.RegNo();
    if (DeadOrSetP(stream->nodes[place], datum, cfg) ||
        RegBitfieldTargetP(datum, stream->nodes[place].pattern, cfg)) {
      const auto it = state->reg_last_death_idx.find(regno);
      if (it == state->reg_last_death_idx.end() || it->second != place) {
        state->reg_last_death_idx.erase(regno);
        state->reg_last_death_cuid.erase(regno);
      }
      place = -1;
    } else {
      state->reg_last_death_idx[regno] = place;
      state->reg_last_death_cuid[regno] = stream->nodes[place].cuid;
    }
    SplitPartialHardRegDeath(&place, datum, stream, cfg);
  }
}

// Mirrors `combine.c:10584-10991` (`distribute_notes`).
void DistributeNotes(std::vector<RtlRegNote> notes, int from_insn_idx, int i3_idx, int i2_idx,
                     const RtlExpr* elim_i2, const RtlExpr* elim_i1, CombineStream* stream,
                     CombineValueState* state, const CombineTargetConfig& cfg,
                     bool drop_old_scratch_unused) {
  for (RtlRegNote note : notes) {
    int place = -1;
    int place2 = -1;
    if (note.datum.op == RtlOp::kReg && note.datum.RegNo() >= kFirstPseudoRegister) {
      const auto it = stream->regno_reg_rtx.find(note.datum.RegNo());
      if (it != stream->regno_reg_rtx.end()) {
        note.datum = it->second;
      }
    }
    switch (note.kind) {
      case RtlMachineMode::kRegUnused:
        if (drop_old_scratch_unused && note.datum.op == RtlOp::kScratch) {
          // Mirrors `rtlanal.c:257`: `SCRATCH` rtxs compare by pointer identity,
          // so stripped clobbers never match freshly created `add_clobbers` scratches.
          break;
        }
        if (RegSetP(note.datum, stream->nodes[i3_idx].pattern, cfg)) {
          if (from_insn_idx != i3_idx) {
            break;
          }
          const bool dup = note.datum.op == RtlOp::kReg
                               ? FindRegnoNote(stream->nodes[i3_idx], RtlMachineMode::kRegUnused,
                                               note.datum.RegNo(), cfg)
                               : FindRegNote(stream->nodes[i3_idx].reg_notes,
                                             RtlMachineMode::kRegUnused, &note.datum);
          if (!dup) {
            place = i3_idx;
          }
        } else if (RegReferencedP(note.datum, stream->nodes[i3_idx].pattern, cfg)) {
          const bool dup = note.datum.op == RtlOp::kReg
                               ? FindRegnoNote(stream->nodes[i3_idx], RtlMachineMode::kRegDead,
                                               note.datum.RegNo(), cfg)
                               : FindRegNote(stream->nodes[i3_idx].reg_notes,
                                             RtlMachineMode::kRegDead, &note.datum);
          if (!dup) {
            note.kind = RtlMachineMode::kRegDead;
            place = i3_idx;
          }
        }
        break;
      case RtlMachineMode::kRegEqual:
      case RtlMachineMode::kRegEquiv:
      case RtlMachineMode::kRegNonneg:
        if (from_insn_idx == i3_idx && (note.datum.IsNil() || IsConstantP(note.datum))) {
          place = i3_idx;
        }
        break;
      case RtlMachineMode::kRegInc:
      case RtlMachineMode::kRegNoConflict:
      case RtlMachineMode::kRegLabel:
        if (RegMentionedInRtx(note.datum, stream->nodes[i3_idx].pattern)) {
          place = i3_idx;
        }
        if (i2_idx >= 0 && RegMentionedInRtx(note.datum, stream->nodes[i2_idx].pattern)) {
          if (place >= 0) {
            place2 = i2_idx;
          } else {
            place = i2_idx;
          }
        }
        break;
      case RtlMachineMode::kRegWas0:
        break;
      case RtlMachineMode::kRegRetval:
        if (from_insn_idx >= 0 && stream->nodes[from_insn_idx].IsRealInsn()) {
          place = from_insn_idx;
        } else if (from_insn_idx >= 0) {
          place = PrevRealInsnIdx(*stream, from_insn_idx);
          if (const auto it = stream->retval_to_libcall.find(from_insn_idx);
              it != stream->retval_to_libcall.end() && place >= 0) {
            const int lc_idx = it->second;
            stream->retval_to_libcall.erase(it);
            stream->retval_to_libcall[place] = lc_idx;
            stream->libcall_to_retval[lc_idx] = place;
          }
        }
        break;
      case RtlMachineMode::kRegLibcall:
        if (from_insn_idx >= 0 && stream->nodes[from_insn_idx].IsRealInsn()) {
          place = from_insn_idx;
        } else if (from_insn_idx >= 0) {
          place = NextRealInsnIdx(*stream, from_insn_idx);
          if (const auto it = stream->libcall_to_retval.find(from_insn_idx);
              it != stream->libcall_to_retval.end() && place >= 0) {
            const int rv_idx = it->second;
            stream->libcall_to_retval.erase(it);
            stream->libcall_to_retval[place] = rv_idx;
            stream->retval_to_libcall[rv_idx] = place;
          }
        }
        break;
      case RtlMachineMode::kRegDead:
        DistributeRegDeadNote(&note, from_insn_idx, i3_idx, i2_idx, elim_i2, elim_i1, &place,
                              stream, state, cfg);
        break;
      default:
        break;
    }

    if (place >= 0) {
      stream->nodes[place].reg_notes.insert(stream->nodes[place].reg_notes.begin(), note);
    } else if ((note.kind == RtlMachineMode::kRegDead || note.kind == RtlMachineMode::kRegUnused) &&
               note.datum.op == RtlOp::kReg) {
      --stream->reg_n_deaths[note.datum.RegNo()];
    }
    if (place2 >= 0) {
      if ((note.kind == RtlMachineMode::kRegDead || note.kind == RtlMachineMode::kRegUnused) &&
          note.datum.op == RtlOp::kReg) {
        ++stream->reg_n_deaths[note.datum.RegNo()];
      }
      stream->nodes[place2].reg_notes.insert(stream->nodes[place2].reg_notes.begin(), note);
    }
  }
}

struct TryCombineWork {
  int i3_idx = -1;
  int i2_idx = -1;
  int i1_idx = -1;
  bool i3_subst_into_i2 = false;
  bool added_sets_1 = false;
  bool added_sets_2 = false;
  bool i2dest_in_i2src = false;
  bool i1dest_in_i1src = false;
  bool i2dest_in_i1src = false;
  bool have_mult = false;
  bool did_sext_parallel_split = false;
  bool i3_stripped_clobbers = false;
  int extra_reg_n_sets_regno = -1;
  RtlExpr i2dest;
  RtlExpr i1dest;
  std::optional<RtlExpr> i3dest_killed;
  RtlExpr newpat;
  std::optional<RtlExpr> newi2pat;
  std::vector<RtlRegNote> new_i3_notes;
  std::vector<RtlRegNote> new_i2_notes;
  RtlExpr sext_ni2dest;
};

// Mirrors `combine.c:1273-1334`: `i3_subst_into_i2` special case.
bool TryI3SubstIntoI2(TryCombineWork* w, CombineStream* stream, CombineValueState* state,
                      const CombineTargetConfig& cfg) {
  const CombineInsn& i3 = stream->nodes[w->i3_idx];
  const CombineInsn& i2 = stream->nodes[w->i2_idx];
  if (w->i1_idx >= 0 || i3.is_jump || i3.is_call || !i3.pattern.IsSet() ||
      i3.pattern.SetSrc().op != RtlOp::kReg || i3.pattern.SetSrc().RegNo() < kFirstPseudoRegister ||
      !FindRegNote(i3.reg_notes, RtlMachineMode::kRegDead, &i3.pattern.SetSrc()) ||
      i2.pattern.op != RtlOp::kParallel || IsSideEffectsP(i3.pattern.SetDest()) ||
      i3.pattern.SetDest().op == RtlOp::kZeroExtract ||
      i3.pattern.SetDest().op == RtlOp::kStrictLowPart ||
      RegOverlapMentionedP(i3.pattern.SetSrc(), i3.pattern.SetDest(), cfg) ||
      NextRealInsnIdx(*stream, w->i2_idx) != w->i3_idx) {
    return false;
  }
  const RtlExpr& i3_dst = i3.pattern.SetDest();
  const RtlExpr& i3_src = i3.pattern.SetSrc();
  for (const RtlExpr& elt : i2.pattern.children) {
    if (elt.IsSet() && RegOverlapMentionedP(i3_dst, elt.SetDest(), cfg)) {
      return false;
    }
  }
  for (size_t idx = 0; idx < i2.pattern.children.size(); ++idx) {
    const RtlExpr& elt = i2.pattern.children[idx];
    if (elt.IsSet() && RtxEqualP(elt.SetDest(), i3_src)) {
      state->active_subst_insn_idx = w->i3_idx;
      state->subst_low_cuid = i2.cuid;
      w->added_sets_1 = false;
      w->added_sets_2 = false;
      w->i2dest = i3_src;
      w->newpat = i2.pattern;
      w->newpat.children[idx].children[0] = i3_dst;
      w->i3_subst_into_i2 = true;
      return true;
    }
  }
  return false;
}

// Mirrors `combine.c:1737-2022`: 3->2 splitting strategies (`define_split`,
// `find_split_point`, `SIGN_EXTEND` `PARALLEL`, and 2-independent-`SET` `PARALLEL`).
int TrySplitThreeIntoTwo(TryCombineWork* w, const HardRegSet& newpat_used_regs,
                         CombineStream* stream, CombineValueState* state,
                         CombineStreamContext* stream_ctx, const CombineTargetConfig& cfg) {
  const CombineInsn& i2 = stream->nodes[w->i2_idx];
  if (w->i1_idx < 0 || HasAsmOperands(w->newpat)) {
    return -1;
  }
  if (w->newpat.IsSet()) {
    // 1. Pre-reload MD `define_split` (`combine.c:1737-1816`).
    RtlExpr ni2dest = w->i2dest;
    std::optional<std::vector<RtlExpr>> m_split = SplitInsnsForCombine(w->newpat, cfg);
    if (!m_split.has_value() && !RegOverlapMentionedP(ni2dest, w->newpat, cfg)) {
      if (w->newpat.SetDest().mode != w->i2dest.mode &&
          w->newpat.SetDest().mode != RtlMachineMode::kVoid &&
          w->newpat.SetDest().mode != RtlMachineMode::kNone && w->i2dest.op == RtlOp::kReg &&
          (w->i2dest.RegNo() < kFirstPseudoRegister ||
           (state->reg_n_sets[w->i2dest.RegNo()] == 1 && !w->added_sets_2 &&
            !w->i2dest.flags.volatil))) {
        ni2dest = RtlExpr::MakeReg(w->newpat.SetDest().mode, w->i2dest.RegNo());
      }
      m_split = SplitInsnsForCombine(
          RtlExpr::MakeParallel({w->newpat, RtlExpr::MakeClobber(ni2dest)}), cfg);
    }
    if (m_split.has_value() && m_split->size() == 2 &&
        (NextRealInsnIdx(*stream, w->i2_idx) == w->i3_idx ||
         !state->UseCrossesSetP((*m_split)[0], i2.cuid, cfg))) {
      RtlExpr cand_i2 = (*m_split)[0];
      RtlExpr cand_i3 = (*m_split)[1];
      CombineInsn tmp_i2;
      tmp_i2.pattern = cand_i2;
      CombineInsn tmp_i3;
      tmp_i3.pattern = cand_i3;
      const RtlExpr* i2set = SingleSetForInsn(tmp_i2);
      const RtlExpr* i3set = SingleSetForInsn(tmp_i3);
      std::vector<RtlRegNote> cand_i2_notes;
      std::vector<RtlRegNote> cand_i3_notes;
      bool i3_stripped = false;
      const int i2_code = RecogForCombine(&cand_i2, w->i2_idx, &cand_i2_notes, newpat_used_regs,
                                          *stream, *state, cfg);
      if (i2_code >= 0 && i2set != nullptr && i3set != nullptr) {
        const int i3_code = RecogForCombine(&cand_i3, w->i3_idx, &cand_i3_notes, newpat_used_regs,
                                            *stream, *state, cfg, &i3_stripped);
        if (i3_code >= 0) {
          if (w->i2dest.op == RtlOp::kReg && w->i2dest.RegNo() >= kFirstPseudoRegister &&
              ni2dest.mode != w->i2dest.mode) {
            stream_ctx->pending_regno_reg_rtx[w->i2dest.RegNo()] = ni2dest;
          }
          if (i3set->SetDest().op == RtlOp::kReg && i2set->SetDest().op == RtlOp::kReg &&
              i3set->SetDest().RegNo() == i2set->SetDest().RegNo()) {
            w->extra_reg_n_sets_regno = i2set->SetDest().RegNo();
          }
          w->newi2pat = std::move(cand_i2);
          w->newpat = std::move(cand_i3);
          w->new_i2_notes = std::move(cand_i2_notes);
          w->new_i3_notes = std::move(cand_i3_notes);
          w->i3_stripped_clobbers = w->i3_stripped_clobbers || i3_stripped;
          return i3_code;
        }
      }
    }

    // 2. `find_split_point` (`combine.c:1821-1885`).
    RtlExpr split_pat = w->newpat;
    RtlExpr* split = FindSplitPoint(&split_pat, *state, cfg, stream_ctx);
    if (split != nullptr &&
        (split->mode == w->i2dest.mode || split->mode == RtlMachineMode::kVoid ||
         split->mode == RtlMachineMode::kNone || w->i2dest.RegNo() < kFirstPseudoRegister ||
         (state->reg_n_sets[w->i2dest.RegNo()] == 1 && !w->added_sets_2 &&
          !w->i2dest.flags.volatil)) &&
        (NextRealInsnIdx(*stream, w->i2_idx) == w->i3_idx ||
         !state->UseCrossesSetP(*split, i2.cuid, cfg)) &&
        !RegReferencedP(w->i2dest, split_pat, cfg)) {
      RtlExpr newdest = w->i2dest;
      RtlOp split_code = split->op;
      const RtlMachineMode split_mode = split->mode;
      const bool change_i2dest_mode = w->i2dest.mode != split_mode &&
                                      split_mode != RtlMachineMode::kVoid &&
                                      split_mode != RtlMachineMode::kNone;
      if (change_i2dest_mode) {
        newdest = RtlExpr::MakeReg(split_mode, w->i2dest.RegNo());
      }
      if (split_code == RtlOp::kMult && split->children.size() == 2 &&
          split->children[1].op == RtlOp::kConstInt) {
        const int log2 = ExactLog2U32(
            static_cast<UHostWideInt>(static_cast<HostWideInt>(split->children[1].int_val)));
        if (log2 >= 0) {
          *split = RtlExpr::MakeBinary(RtlOp::kAshift, split_mode, split->children[0],
                                       RtlExpr::MakeConstInt(log2));
          split_code = split->op;
        }
      }
      // `INSN_SCHEDULING` is defined on MIPS (`combine.c:1866-1872`).
      if (split_code == RtlOp::kSubreg && !split->children.empty() &&
          split->children[0].op == RtlOp::kMem) {
        *split = RtlExpr::MakeUnary(RtlOp::kZeroExtend, split_mode, split->children[0]);
      }
      RtlExpr cand_i2 = RtlExpr::MakeSet(newdest, *split);
      *split = newdest;
      std::vector<RtlRegNote> cand_i2_notes;
      std::vector<RtlRegNote> cand_i3_notes;
      bool i3_stripped = false;
      const int i2_code = RecogForCombine(&cand_i2, w->i2_idx, &cand_i2_notes, newpat_used_regs,
                                          *stream, *state, cfg);
      if (i2_code >= 0 && !(split_code == RtlOp::kMult && !w->have_mult)) {
        const int i3_code = RecogForCombine(&split_pat, w->i3_idx, &cand_i3_notes, newpat_used_regs,
                                            *stream, *state, cfg, &i3_stripped);
        if (i3_code >= 0) {
          if (change_i2dest_mode && w->i2dest.RegNo() >= kFirstPseudoRegister) {
            stream_ctx->pending_regno_reg_rtx[w->i2dest.RegNo()] = newdest;
          }
          w->newi2pat = std::move(cand_i2);
          w->newpat = std::move(split_pat);
          w->new_i2_notes = std::move(cand_i2_notes);
          w->new_i3_notes = std::move(cand_i3_notes);
          w->i3_stripped_clobbers = w->i3_stripped_clobbers || i3_stripped;
          return i3_code;
        }
      }
    }
    return -1;
  }

  if (w->newpat.op != RtlOp::kParallel || w->newpat.children.size() != 2 ||
      !w->newpat.children[0].IsSet() || !w->newpat.children[1].IsSet()) {
    return -1;
  }

  // 3. `SIGN_EXTEND` `PARALLEL` split (`combine.c:1898-1987`).
  const RtlExpr& s0 = w->newpat.children[0];
  const RtlExpr& s1 = w->newpat.children[1];
  const RtlMachineMode word_mode = cfg.target_64bit ? RtlMachineMode::kDi : RtlMachineMode::kSi;
  auto has_narrow_zero_nz = [&](const RtlExpr& reg) -> bool {
    if (reg.op != RtlOp::kReg) {
      return false;
    }
    const auto it = state->reg_nonzero_bits.find(reg.RegNo());
    return it != state->reg_nonzero_bits.end() && it->second != 0 &&
           ModeBitSize(reg.mode) < cfg.BitsPerWord() &&
           ModeBitSize(reg.mode) < kHostBitsPerWideInt && it->second != ModeMask32(word_mode);
  };
  if (s0.SetSrc().op == RtlOp::kSignExtend && !s0.SetSrc().children.empty() &&
      RtxEqualP(s1.SetSrc(), s0.SetSrc().children[0]) &&
      !state->UseCrossesSetP(s1.SetSrc(), i2.cuid, cfg) && s1.SetDest().op != RtlOp::kZeroExtract &&
      s1.SetDest().op != RtlOp::kStrictLowPart && !has_narrow_zero_nz(s1.SetDest()) &&
      !(s1.SetDest().op == RtlOp::kSubreg && !s1.SetDest().children.empty() &&
        has_narrow_zero_nz(s1.SetDest().children[0])) &&
      !RegOverlapMentionedP(s1.SetDest(), s1.SetSrc(), cfg) &&
      !FindRegNote(stream->nodes[w->i3_idx].reg_notes, RtlMachineMode::kRegUnused, &s0.SetDest())) {
    RtlExpr cand_i2 = s0;
    const RtlExpr ni2dest = s0.SetDest();
    RtlExpr cand_i3 = s1;
    cand_i3.MutableSetSrc() = GenLowpartForCombine(s1.SetSrc().mode, ni2dest, cfg);
    std::vector<RtlRegNote> cand_i2_notes;
    std::vector<RtlRegNote> cand_i3_notes;
    bool i3_stripped = false;
    const int i2_code = RecogForCombine(&cand_i2, w->i2_idx, &cand_i2_notes, newpat_used_regs,
                                        *stream, *state, cfg);
    if (i2_code >= 0) {
      const int i3_code = RecogForCombine(&cand_i3, w->i3_idx, &cand_i3_notes, newpat_used_regs,
                                          *stream, *state, cfg, &i3_stripped);
      if (i3_code >= 0) {
        w->newi2pat = std::move(cand_i2);
        w->newpat = std::move(cand_i3);
        w->new_i2_notes = std::move(cand_i2_notes);
        w->new_i3_notes = std::move(cand_i3_notes);
        w->i3_stripped_clobbers = w->i3_stripped_clobbers || i3_stripped;
        w->did_sext_parallel_split = true;
        w->sext_ni2dest = ni2dest;
        return i3_code;
      }
    }
    return -1;
  }

  // 4. Two independent `SET`s `PARALLEL` split (`combine.c:1994-2022`).
  if (s0.SetDest().op != RtlOp::kZeroExtract && s0.SetDest().op != RtlOp::kStrictLowPart &&
      s1.SetDest().op != RtlOp::kZeroExtract && s1.SetDest().op != RtlOp::kStrictLowPart &&
      s0.SetDest().op != RtlOp::kUse && s1.SetDest().op != RtlOp::kUse &&
      !state->UseCrossesSetP(s1.SetSrc(), i2.cuid, cfg) && !RegReferencedP(s1.SetDest(), s0, cfg) &&
      !RegReferencedP(s0.SetDest(), s1, cfg)) {
    RtlExpr cand_i2 = s1;
    RtlExpr cand_i3 = s0;
    std::vector<RtlRegNote> cand_i2_notes;
    std::vector<RtlRegNote> cand_i3_notes;
    bool i3_stripped = false;
    const int i2_code = RecogForCombine(&cand_i2, w->i2_idx, &cand_i2_notes, newpat_used_regs,
                                        *stream, *state, cfg);
    if (i2_code >= 0) {
      const int i3_code = RecogForCombine(&cand_i3, w->i3_idx, &cand_i3_notes, newpat_used_regs,
                                          *stream, *state, cfg, &i3_stripped);
      if (i3_code >= 0) {
        w->newi2pat = std::move(cand_i2);
        w->newpat = std::move(cand_i3);
        w->new_i2_notes = std::move(cand_i2_notes);
        w->new_i3_notes = std::move(cand_i3_notes);
        w->i3_stripped_clobbers = w->i3_stripped_clobbers || i3_stripped;
        return i3_code;
      }
    }
  }
  return -1;
}

// Mirrors `combine.c:2083-2375`: commit a validated combination, updating notes,
// links, value tracking, `reg_n_sets`, `BARRIER`, and returning the next insn.
int CommitCombine(TryCombineWork* w, CombineStream* stream, CombineValueState* state,
                  const CombineStreamContext& stream_ctx, const CombineTargetConfig& cfg,
                  std::vector<CombineSuccessEvent>* successes) {
  for (const auto& [r, expr] : stream_ctx.pending_regno_reg_rtx) {
    stream->regno_reg_rtx[r] = expr;
  }
  if (w->extra_reg_n_sets_regno >= 0) {
    ++state->reg_n_sets[w->extra_reg_n_sets_regno];
  }

  const RtlExpr* elim_i2 =
      (w->newi2pat.has_value() || w->i2dest_in_i2src || w->i2dest_in_i1src) ? nullptr : &w->i2dest;
  const RtlExpr* elim_i1 = (w->i1_idx < 0 || w->i1dest_in_i1src) ? nullptr : &w->i1dest;

  std::vector<RtlRegNote> i3notes = stream->nodes[w->i3_idx].reg_notes;
  std::vector<int> i3links = stream->nodes[w->i3_idx].log_links;
  std::vector<RtlRegNote> i2notes = stream->nodes[w->i2_idx].reg_notes;
  std::vector<int> i2links = stream->nodes[w->i2_idx].log_links;
  std::vector<RtlRegNote> i1notes;
  std::vector<int> i1links;
  if (w->i1_idx >= 0) {
    i1notes = stream->nodes[w->i1_idx].reg_notes;
    i1links = stream->nodes[w->i1_idx].log_links;
  }

  stream->nodes[w->i3_idx].pattern = w->newpat;

  if (w->did_sext_parallel_split) {
    // Mirrors `combine.c:1958-1985`.
    DistributeLinks({w->i3_idx}, stream, cfg);
    const int next_bb_head =
        (stream->this_basic_block >= 0 &&
         stream->this_basic_block + 1 < static_cast<int>(stream->bb_head.size()))
            ? stream->bb_head[stream->this_basic_block + 1]
            : -1;
    for (int insn = stream->nodes[w->i3_idx].next_idx; insn >= 0 && insn != next_bb_head;
         insn = stream->nodes[insn].next_idx) {
      if (stream->nodes[insn].IsRealInsn() &&
          RegReferencedP(w->sext_ni2dest, stream->nodes[insn].pattern, cfg)) {
        for (int& l : stream->nodes[insn].log_links) {
          if (l == w->i3_idx) {
            l = w->i1_idx;
          }
        }
        break;
      }
    }
  }

  if (w->i3_subst_into_i2) {
    // Mirrors `combine.c:2134-2160` verbatim (including GCC 2.7.2's exact
    // `basic_block_head[this_basic_block] != temp` bound).
    const int cur_bb_head =
        (stream->this_basic_block >= 0 &&
         stream->this_basic_block < static_cast<int>(stream->bb_head.size()) &&
         stream->this_basic_block < static_cast<int>(stream->bb_head.size()) - 1)
            ? stream->bb_head[stream->this_basic_block]
            : -1;
    const RtlExpr& orig_i2_pat = stream->nodes[w->i2_idx].pattern;
    if (orig_i2_pat.op == RtlOp::kParallel) {
      for (const RtlExpr& elt : orig_i2_pat.children) {
        if ((elt.IsSet() || elt.op == RtlOp::kClobber) && !elt.children.empty() &&
            elt.children[0].op == RtlOp::kReg && !RtxEqualP(elt.children[0], w->i2dest) &&
            !FindRegNote(i2notes, RtlMachineMode::kRegUnused, &elt.children[0])) {
          for (int temp = stream->nodes[w->i2_idx].next_idx; temp >= 0 && temp != cur_bb_head;
               temp = stream->nodes[temp].next_idx) {
            if (temp != w->i3_idx && stream->nodes[temp].IsRealInsn()) {
              for (int& l : stream->nodes[temp].log_links) {
                if (l == w->i2_idx) {
                  l = w->i3_idx;
                }
              }
            }
          }
        }
      }
    }
    i3notes.insert(i3notes.end(), i2notes.begin(), i2notes.end());
    i2notes.clear();
  }

  stream->nodes[w->i3_idx].log_links.clear();
  stream->nodes[w->i3_idx].reg_notes.clear();
  stream->nodes[w->i2_idx].log_links.clear();
  stream->nodes[w->i2_idx].reg_notes.clear();

  if (w->newi2pat.has_value()) {
    stream->nodes[w->i2_idx].pattern = *w->newi2pat;
  } else {
    stream->nodes[w->i2_idx].is_deleted_note = true;
    stream->nodes[w->i2_idx].is_call = false;
    stream->nodes[w->i2_idx].is_jump = false;
  }
  if (w->i1_idx >= 0) {
    stream->nodes[w->i1_idx].log_links.clear();
    stream->nodes[w->i1_idx].reg_notes.clear();
    stream->nodes[w->i1_idx].is_deleted_note = true;
    stream->nodes[w->i1_idx].is_call = false;
    stream->nodes[w->i1_idx].is_jump = false;
  }

  std::vector<RtlRegNote> midnotes;
  const int from_cuid =
      (w->i1_idx >= 0) ? stream->nodes[w->i1_idx].cuid : stream->nodes[w->i2_idx].cuid;
  MoveDeaths(w->newpat, from_cuid, w->i3_idx, &midnotes, stream, state, cfg);
  if (w->newi2pat.has_value()) {
    MoveDeaths(*w->newi2pat, stream->nodes[w->i1_idx].cuid, w->i2_idx, &midnotes, stream, state,
               cfg);
  }

  const int new_i2_idx = w->newi2pat.has_value() ? w->i2_idx : -1;
  if (!i3notes.empty()) {
    DistributeNotes(std::move(i3notes), w->i3_idx, w->i3_idx, new_i2_idx, elim_i2, elim_i1, stream,
                    state, cfg, /*drop_old_scratch_unused=*/w->i3_stripped_clobbers);
  }
  if (!i2notes.empty()) {
    DistributeNotes(std::move(i2notes), w->i2_idx, w->i3_idx, new_i2_idx, elim_i2, elim_i1, stream,
                    state, cfg);
  }
  if (!i1notes.empty()) {
    DistributeNotes(std::move(i1notes), w->i1_idx, w->i3_idx, new_i2_idx, elim_i2, elim_i1, stream,
                    state, cfg);
  }
  if (!midnotes.empty()) {
    DistributeNotes(std::move(midnotes), -1, w->i3_idx, new_i2_idx, elim_i2, elim_i1, stream, state,
                    cfg);
  }
  if (w->newi2pat.has_value() && !w->new_i2_notes.empty()) {
    for (const RtlRegNote& n : w->new_i2_notes) {
      if (n.datum.op == RtlOp::kReg) {
        ++stream->reg_n_deaths[n.datum.RegNo()];
      }
    }
    DistributeNotes(std::move(w->new_i2_notes), w->i2_idx, w->i2_idx, -1, nullptr, nullptr, stream,
                    state, cfg);
  }
  if (!w->new_i3_notes.empty()) {
    for (const RtlRegNote& n : w->new_i3_notes) {
      if (n.datum.op == RtlOp::kReg) {
        ++stream->reg_n_deaths[n.datum.RegNo()];
      }
    }
    DistributeNotes(std::move(w->new_i3_notes), w->i3_idx, w->i3_idx, -1, nullptr, nullptr, stream,
                    state, cfg);
  }
  auto distribute_killed = [&](const RtlExpr& reg, bool check_newi2_set) {
    if (reg.op == RtlOp::kReg) {
      ++stream->reg_n_deaths[reg.RegNo()];
    }
    RtlRegNote dn;
    dn.kind = RtlMachineMode::kRegDead;
    dn.list_op = RtlOp::kExprList;
    dn.datum = reg;
    if (check_newi2_set && w->newi2pat.has_value() && RegSetP(reg, *w->newi2pat, cfg)) {
      DistributeNotes({std::move(dn)}, -1, w->i2_idx, -1, nullptr, nullptr, stream, state, cfg);
    } else {
      DistributeNotes({std::move(dn)}, -1, w->i3_idx, new_i2_idx, nullptr, nullptr, stream, state,
                      cfg);
    }
  };
  if (w->i3dest_killed.has_value()) {
    distribute_killed(*w->i3dest_killed, /*check_newi2_set=*/false);
  }
  if (w->i2dest_in_i2src) {
    distribute_killed(w->i2dest, /*check_newi2_set=*/true);
  }
  if (w->i1dest_in_i1src) {
    distribute_killed(w->i1dest, /*check_newi2_set=*/true);
  }

  DistributeLinks(i3links, stream, cfg);
  DistributeLinks(i2links, stream, cfg);
  DistributeLinks(i1links, stream, cfg);

  auto update_reg_after_combine = [&](const RtlExpr& dest, bool dec_sets) {
    if (dest.op != RtlOp::kReg) {
      return;
    }
    int src_insn = -1;
    std::optional<RtlExpr> src_val;
    for (int l : stream->nodes[w->i3_idx].log_links) {
      if (l >= 0 && l < static_cast<int>(stream->nodes.size())) {
        if (const RtlExpr* s = SingleSetForInsn(stream->nodes[l]);
            s != nullptr && RtxEqualP(dest, s->SetDest())) {
          src_insn = l;
          src_val = s->SetSrc();
        }
      }
    }
    state->RecordValueForReg(dest, src_insn >= 0 ? stream->nodes[src_insn].cuid : 0,
                             src_val.has_value() ? &*src_val : nullptr, cfg);
    if (dec_sets) {
      const int regno = dest.RegNo();
      --state->reg_n_sets[regno];
      const auto live0_it = state->basic_block_live_at_start.find(0);
      const bool live_entry =
          live0_it != state->basic_block_live_at_start.end() && live0_it->second.contains(regno);
      if (state->reg_n_sets[regno] == 0 && !live_entry) {
        stream->reg_n_refs[regno] = 0;
      }
    }
  };
  update_reg_after_combine(w->i2dest,
                           !w->added_sets_2 && !w->newi2pat.has_value() && !w->i2dest_in_i2src);
  if (w->i1_idx >= 0) {
    update_reg_after_combine(w->i1dest, !w->added_sets_1 && !w->i1dest_in_i1src);
  }

  state->SetNonzeroBitsAndSignCopies(w->newpat, cfg);
  if (w->newi2pat.has_value()) {
    state->SetNonzeroBitsAndSignCopies(*w->newi2pat, cfg);
  }

  if ((w->newpat.op == RtlOp::kReturn || IsSimpleJumpInsn(stream->nodes[w->i3_idx]))) {
    const int nxt = NextNonnoteInsnIdx(*stream, w->i3_idx);
    if (nxt < 0 || !stream->nodes[nxt].is_barrier) {
      CombineInsn barrier;
      barrier.is_barrier = true;
      barrier.cuid = 0;
      barrier.block_idx = stream->nodes[w->i3_idx].block_idx;
      stream->InsertAfter(w->i3_idx, std::move(barrier));
    }
  }

  if (successes != nullptr) {
    successes->push_back(CombineSuccessEvent{
        .block_idx = stream->nodes[w->i3_idx].block_idx,
        .i1_orig_idx = w->i1_idx >= 0 ? stream->orig_block_insn_idx[w->i1_idx] : -1,
        .i2_orig_idx = stream->orig_block_insn_idx[w->i2_idx],
        .i3_orig_idx = stream->orig_block_insn_idx[w->i3_idx],
        .produced_newi2 = w->newi2pat.has_value(),
        .used_i3_subst_into_i2 = w->i3_subst_into_i2,
    });
  }

  state->active_subst_prev_insn_off_chain = false;
  const int added = stream->added_links_insn;
  if (added >= 0 &&
      (!w->newi2pat.has_value() || stream->nodes[added].cuid < stream->nodes[w->i2_idx].cuid) &&
      stream->nodes[added].cuid < stream->nodes[w->i3_idx].cuid) {
    return added;
  }
  return w->newi2pat.has_value() ? w->i2_idx : w->i3_idx;
}

// Mirrors `combine.c:1191-2375` (`try_combine`). Returns next node index on
// success, or `-1` on failure (with zero mutations to `stream`).
int TryCombine(int i3_idx, int i2_idx, int i1_idx, CombineStream* stream, CombineValueState* state,
               const CombineTargetConfig& cfg, std::vector<CombineSuccessEvent>* successes) {
  if (i3_idx < 0 || i2_idx < 0 || !stream->nodes[i3_idx].IsRealInsn() ||
      !stream->nodes[i2_idx].IsRealInsn() || (i1_idx >= 0 && !stream->nodes[i1_idx].IsRealInsn()) ||
      FindRegNote(stream->nodes[i3_idx].reg_notes, RtlMachineMode::kRegLibcall)) {
    return -1;
  }
  if (i1_idx >= 0 && stream->nodes[i1_idx].cuid > stream->nodes[i2_idx].cuid) {
    std::swap(i1_idx, i2_idx);
  }

  TryCombineWork w;
  w.i3_idx = i3_idx;
  w.i2_idx = i2_idx;
  w.i1_idx = i1_idx;
  stream->added_links_insn = -1;
  state->active_insns = &stream->nodes;
  state->active_subst_insn_idx = i3_idx;
  state->active_subst_prev_insn_off_chain = false;

  CombineStreamContext stream_ctx;
  stream_ctx.insns = absl::MakeSpan(stream->nodes);
  stream_ctx.subst_insn_idx = i3_idx;
  stream_ctx.regno_reg_rtx = &stream->regno_reg_rtx;

  if (!TryI3SubstIntoI2(&w, stream, state, cfg)) {
    // Check `can_combine_p` (`combine.c:1385-1390`).
    const CanCombineResult c2 = CanCombineP(stream->nodes, i2_idx, i3_idx, i1_idx, -1, *state, cfg);
    if (!c2.ok) {
      return -1;
    }
    CanCombineResult c1;
    if (i1_idx >= 0) {
      c1 = CanCombineP(stream->nodes, i1_idx, i3_idx, -1, i2_idx, *state, cfg);
      if (!c1.ok) {
        return -1;
      }
    }
    w.i2dest = c2.dest;
    RtlExpr i2src = c2.src;
    RtlExpr i1src;
    if (i1_idx >= 0) {
      w.i1dest = c1.dest;
      i1src = c1.src;
    }

    w.i2dest_in_i2src = RegOverlapMentionedP(w.i2dest, i2src, cfg);
    w.i1dest_in_i1src = i1_idx >= 0 && RegOverlapMentionedP(w.i1dest, i1src, cfg);
    const bool i2dest_in_i1src = i1_idx >= 0 && RegOverlapMentionedP(w.i2dest, i1src, cfg);
    w.i2dest_in_i1src = i2dest_in_i1src;
    const bool i1_feeds_i3 = i1_idx >= 0 && !RegOverlapMentionedP(w.i1dest, i2src, cfg);

    RtlExpr i3_pat = stream->nodes[i3_idx].pattern;
    if (!CombinableI3Pat(stream->nodes[i3_idx], &i3_pat, w.i2dest,
                         i1_idx >= 0 ? &w.i1dest : nullptr,
                         i1_idx >= 0 && i2dest_in_i1src && i1_feeds_i3, &w.i3dest_killed, cfg)) {
      return -1;
    }

    w.have_mult = (i2src.op == RtlOp::kMult) || (i1_idx >= 0 && i1src.op == RtlOp::kMult) ||
                  (i3_pat.IsSet() && i3_pat.SetSrc().op == RtlOp::kMult);

    const CombineInsn& i3 = stream->nodes[i3_idx];
    const CombineInsn& i2 = stream->nodes[i2_idx];
    w.added_sets_2 = !DeadOrSetP(i3, w.i2dest, cfg);
    w.added_sets_1 =
        i1_idx >= 0 &&
        !(i1_feeds_i3 ? DeadOrSetP(i3, w.i1dest, cfg)
                      : (DeadOrSetP(i3, w.i1dest, cfg) || DeadOrSetP(i2, w.i1dest, cfg)));

    const RtlExpr i2pat =
        (i2.pattern.op == RtlOp::kParallel) ? RtlExpr::MakeSet(w.i2dest, i2src) : i2.pattern;

    const RtlExpr pc = RtlExpr::MakePc();
    if (cfg.flag_expensive_optimizations) {
      if (i1_idx >= 0) {
        state->subst_low_cuid = stream->nodes[i1_idx].cuid;
        i1src = Subst(i1src, pc, pc, false, false, *state, cfg, nullptr, &stream_ctx);
      } else {
        state->subst_low_cuid = i2.cuid;
        i2src = Subst(i2src, pc, pc, false, false, *state, cfg, nullptr, &stream_ctx);
      }
    }

    int i2_is_used = 0;
    int n_occ = 0;
    if (i1_idx < 0 && w.added_sets_2 && i3_pat.IsSet() && IsCompareOp(i3_pat.SetSrc()) &&
        i3_pat.SetSrc().children.size() == 2 &&
        i3_pat.SetSrc().children[1].op == RtlOp::kConstInt &&
        i3_pat.SetSrc().children[1].int_val == 0 &&
        RtxEqualP(i3_pat.SetSrc().children[0], w.i2dest)) {
      w.newpat = i3_pat;
      w.newpat.MutableSetSrc().children[0] = i2src;
      i2_is_used = 1;
      // Mirrors `combine.c:1550-1575` (`SELECT_CC_MODE`).
      int other_idx = -1;
      if (stream_ctx.other_insn_idx < 0) {
        RtlExpr* probe =
            FindSingleUse(w.newpat.SetDest(), stream_ctx.insns, i3_idx, cfg, &other_idx);
        if (probe != nullptr) {
          const auto [cmode, craw] = SelectCcModeMips(probe->op, i2src);
          if (!SameModeInfo(cmode, craw, w.newpat.SetDest().mode, w.newpat.SetDest().raw_mode) &&
              w.newpat.SetDest().op == RtlOp::kReg) {
            const int r = w.newpat.SetDest().RegNo();
            if (r < kFirstPseudoRegister || (state->reg_n_sets[r] == 1 && !w.added_sets_2 &&
                                             !w.newpat.SetDest().flags.volatil)) {
              RtlExpr working_other = stream->nodes[other_idx].pattern;
              if (RtlExpr* cc_use = FindSingleUse(w.newpat.SetDest(), stream_ctx.insns, i3_idx, cfg,
                                                  nullptr, other_idx, &working_other);
                  cc_use != nullptr && !cc_use->children.empty()) {
                RtlExpr new_dest = RtlExpr::MakeReg(cmode, r);
                new_dest.raw_mode = craw;
                if (r >= kFirstPseudoRegister) {
                  stream_ctx.pending_regno_reg_rtx[r] = new_dest;
                }
                w.newpat.MutableSetDest() = new_dest;
                cc_use->children[0] = new_dest;
                w.newpat.MutableSetSrc() =
                    MakeCompareExpr(cmode, craw, i2src, RtlExpr::MakeConstInt(0));
                stream_ctx.other_insn_idx = other_idx;
                stream_ctx.pending_other_pat = std::move(working_other);
              }
            }
          }
        }
      }
    } else {
      state->subst_low_cuid = i2.cuid;
      w.newpat = Subst(i3_pat, w.i2dest, i2src, false, !i1_feeds_i3 && w.i1dest_in_i1src, *state,
                       cfg, &n_occ, &stream_ctx);
      i2_is_used = n_occ;
    }

    if (i1_idx >= 0 && w.newpat.op != RtlOp::kClobber) {
      CombineInsn empty_i3;
      if (!CombinableI3Pat(empty_i3, &w.newpat, w.i1dest, nullptr, false, nullptr, cfg)) {
        return -1;
      }
      n_occ = 0;
      state->subst_low_cuid = stream->nodes[i1_idx].cuid;
      w.newpat = Subst(w.newpat, w.i1dest, i1src, false, false, *state, cfg, &n_occ, &stream_ctx);
    }

    if ((FindRegNote(i2.reg_notes, RtlMachineMode::kRegInc) &&
         i2_is_used + (w.added_sets_2 ? 1 : 0) > 1) ||
        (i1_idx >= 0 && FindRegNote(stream->nodes[i1_idx].reg_notes, RtlMachineMode::kRegInc) &&
         n_occ + (w.added_sets_1 ? 1 : 0) + ((w.added_sets_2 && !i1_feeds_i3) ? 1 : 0) > 1) ||
        w.newpat.op == RtlOp::kClobber ||
        (w.newpat.IsSet() && w.newpat.SetSrc().op == RtlOp::kMult && !w.have_mult)) {
      return -1;
    }

    if (w.added_sets_1 || w.added_sets_2) {
      std::vector<RtlExpr> elems;
      if (w.newpat.op == RtlOp::kParallel) {
        elems = std::move(w.newpat.children);
      } else {
        elems.push_back(std::move(w.newpat));
      }
      const size_t total = elems.size() + (w.added_sets_1 ? 1U : 0U) + (w.added_sets_2 ? 1U : 0U);
      elems.resize(total);
      size_t slot = total;
      if (w.added_sets_1) {
        const CombineInsn& i1 = stream->nodes[i1_idx];
        elems[--slot] =
            (i1.pattern.op == RtlOp::kParallel) ? RtlExpr::MakeSet(w.i1dest, i1src) : i1.pattern;
      }
      if (w.added_sets_2) {
        elems[--slot] = (i1_idx < 0) ? i2pat
                                     : Subst(i2pat, w.i1dest, i1src, false, false, *state, cfg,
                                             nullptr, &stream_ctx);
      }
      w.newpat = RtlExpr::MakeParallel(std::move(elems));
    }
  }

  // `validate_replacement` (`combine.c:1685-2078`).
  const HardRegSet newpat_used_regs = MarkUsedRegsCombine(w.newpat, cfg);
  int insn_code = RecogForCombine(&w.newpat, i3_idx, &w.new_i3_notes, newpat_used_regs, *stream,
                                  *state, cfg, &w.i3_stripped_clobbers);

  // 2-`SET` `PARALLEL` `REG_UNUSED` drop (`combine.c:1703-1729`).
  if (insn_code < 0 && w.newpat.op == RtlOp::kParallel && w.newpat.children.size() == 2 &&
      w.newpat.children[0].IsSet() && w.newpat.children[1].IsSet() && !HasAsmOperands(w.newpat)) {
    const CombineInsn& i3 = stream->nodes[i3_idx];
    const RtlExpr& s0 = w.newpat.children[0];
    const RtlExpr& s1 = w.newpat.children[1];
    if (s1.SetDest().op == RtlOp::kReg &&
        FindRegNote(i3.reg_notes, RtlMachineMode::kRegUnused, &s1.SetDest()) &&
        !IsSideEffectsP(s1.SetSrc())) {
      RtlExpr kept = s0;
      w.newpat = std::move(kept);
      bool stripped2 = false;
      insn_code = RecogForCombine(&w.newpat, i3_idx, &w.new_i3_notes, newpat_used_regs, *stream,
                                  *state, cfg, &stripped2);
      w.i3_stripped_clobbers = w.i3_stripped_clobbers || stripped2;
    } else if (s0.SetDest().op == RtlOp::kReg &&
               FindRegNote(i3.reg_notes, RtlMachineMode::kRegUnused, &s0.SetDest()) &&
               !IsSideEffectsP(s0.SetSrc())) {
      RtlExpr kept = s1;
      w.newpat = std::move(kept);
      bool stripped2 = false;
      insn_code = RecogForCombine(&w.newpat, i3_idx, &w.new_i3_notes, newpat_used_regs, *stream,
                                  *state, cfg, &stripped2);
      w.i3_stripped_clobbers = w.i3_stripped_clobbers || stripped2;
    }
  }

  if (insn_code < 0 && i1_idx >= 0) {
    insn_code = TrySplitThreeIntoTwo(&w, newpat_used_regs, stream, state, &stream_ctx, cfg);
  }

  if (insn_code < 0 && (!IsValidAsmOperands(w.newpat) || w.added_sets_1 || w.added_sets_2)) {
    return -1;
  }

  if (stream_ctx.other_insn_idx >= 0 && stream_ctx.pending_other_pat.has_value()) {
    RtlExpr other_pat = *stream_ctx.pending_other_pat;
    std::vector<RtlRegNote> new_other_notes;
    const HardRegSet empty_used;
    bool other_stripped = false;
    const int other_code = RecogForCombine(&other_pat, stream_ctx.other_insn_idx, &new_other_notes,
                                           empty_used, *stream, *state, cfg, &other_stripped);
    if (other_code < 0 && !IsValidAsmOperands(other_pat)) {
      return -1;
    }
    CombineInsn& other = stream->nodes[stream_ctx.other_insn_idx];
    other.pattern = std::move(other_pat);
    auto& other_notes = other.reg_notes;
    for (auto it = other_notes.begin(); it != other_notes.end();) {
      if (it->kind == RtlMachineMode::kRegUnused &&
          ((other_stripped && it->datum.op == RtlOp::kScratch) ||
           !RegSetP(it->datum, other.pattern, cfg))) {
        if (it->datum.op == RtlOp::kReg) {
          --stream->reg_n_deaths[it->datum.RegNo()];
        }
        it = other_notes.erase(it);
      } else {
        ++it;
      }
    }
    for (const RtlRegNote& n : new_other_notes) {
      if (n.datum.op == RtlOp::kReg) {
        ++stream->reg_n_deaths[n.datum.RegNo()];
      }
    }
    if (!new_other_notes.empty()) {
      DistributeNotes(std::move(new_other_notes), stream_ctx.other_insn_idx,
                      stream_ctx.other_insn_idx, -1, nullptr, nullptr, stream, state, cfg);
    }
  }

  return CommitCombine(&w, stream, state, stream_ctx, cfg, successes);
}

// Mirrors `flow.c:1478-1595` (`insn_dead_p` + no-op self-move deletion) for
// synthetic CFGs where `CaptureExistingFlowState` returns `valid = false`.
bool IsDeadFlowInsn(const CombineInsn& insn, const absl::btree_set<int>& live_after,
                    const CombineTargetConfig& cfg) {
  if (!insn.IsRealInsn() || insn.is_call || insn.is_jump) {
    return false;
  }
  if (insn.pattern.op == RtlOp::kUse || insn.pattern.op == RtlOp::kClobber) {
    return false;
  }
  if (insn.pattern.IsSet() && RtxEqualP(insn.pattern.SetDest(), insn.pattern.SetSrc()) &&
      !IsSideEffectsP(insn.pattern) && !FindRegNote(insn.reg_notes, RtlMachineMode::kRegEqual)) {
    return true;
  }
  if (IsVolatileRefsP(insn.pattern) || FindRegNote(insn.reg_notes, RtlMachineMode::kRegRetval)) {
    return false;
  }
  auto set_is_dead = [&](const RtlExpr& elem) -> bool {
    if (elem.op == RtlOp::kClobber || elem.op == RtlOp::kUse) {
      return true;
    }
    if (!elem.IsSet()) {
      return false;
    }
    const RtlExpr& dst = UnwrapSubregOrExtract(elem.SetDest());
    if (dst.op != RtlOp::kReg) {
      return false;
    }
    const int r = dst.RegNo();
    if (r == kStackPointerRegnum || r == kFramePointerRegnum || r == kArgPointerRegnum) {
      return false;
    }
    const int end = RegEndNo(dst, cfg);
    for (int i = r; i < end; ++i) {
      if (live_after.contains(i)) {
        return false;
      }
    }
    return true;
  };
  if (insn.pattern.IsSet()) {
    return set_is_dead(insn.pattern);
  }
  if (insn.pattern.op == RtlOp::kParallel) {
    for (const RtlExpr& elt : insn.pattern.children) {
      if (!set_is_dead(elt)) {
        return false;
      }
    }
    return true;
  }
  return false;
}

// Determines which RPO blocks require a `CODE_LABEL` node, matching
// `gcc_harness/gcc_context.cc:3031-3076` (`MaterializeFromCfg`).
std::vector<bool> ComputeBlocksNeedingLabels(const RtlControlFlowGraph& cfg) {
  const size_t n = cfg.rpo_blocks.size();
  std::vector<bool> needs(n, false);
  for (size_t b = 0; b < n; ++b) {
    const RtlBasicBlock& blk = cfg.rpo_blocks[b];
    if (blk.has_label || blk.has_unreachable_entry_label) {
      needs[b] = true;
    }
    for (size_t t : blk.addr_vec_targets) {
      if (t < n) {
        needs[t] = true;
      }
    }
    bool ends_uncond = false;
    if (!blk.rtl_insns.empty()) {
      if (absl::StatusOr<RtlExpr> last = blk.rtl_insns.back().ParseExpr(); last.ok()) {
        ends_uncond = IsUncondJumpOrReturnPattern(*last);
        if (IsJumpPattern(*last) && !blk.successors.empty()) {
          size_t target = blk.successors[0];
          if (blk.successors.size() >= 2 && blk.successors[0] == b + 1) {
            target = blk.successors[1];
          }
          if (target < n) {
            needs[target] = true;
          }
        }
      }
    }
    for (size_t s : blk.successors) {
      if (s < n && (s != b + 1 || ends_uncond)) {
        needs[s] = true;
      }
    }
  }
  return needs;
}

// Builds `CombineStream` + `CombineValueState` from `pre_cfg`, mirroring
// `CaptureExistingFlowState` / `flow_analysis` / `RestoreExistingFlowState`
// (`function_hooks.cc:3203-3307, 4335-4346, 4385-4396`).
void BuildCombineStreamAndState(const RtlControlFlowGraph& pre_cfg,
                                const CompilationProfile& profile, const CombineTargetConfig& cfg,
                                CombineStream* stream, CombineValueState* state) {
  // Mirrors `gcc_context.cc:2747-2785` + `function_hooks.cc:3205-3230`:
  // `CaptureExistingFlowState` requires `basic_block_live_at_start != nullptr`
  // (populated iff `!pre_cfg.sideband.basic_block_live_at_start.empty()`), in
  // addition to `has_reg_dead || has_live_lengths`.
  const bool has_existing_flow =
      !pre_cfg.sideband.basic_block_live_at_start.empty() && HasExistingFlowState(pre_cfg);
  RtlControlFlowGraph liveness_cfg = pre_cfg;
  std::vector<std::vector<RtlPatternAndNotes>> liveness_parsed;
  std::vector<std::vector<uint8_t>> liveness_valid;
  RtlLivenessOptions liveness_opts;
  liveness_opts.reload_completed = false;
  liveness_opts.update_reg_notes = true;
  liveness_opts.include_call_reg_notes = true;
  // Mirrors `flow.c:950-1018, 1478-1518` (`life_analysis` / `propagate_block`):
  // `flow_analysis` ALWAYS eliminates dead stores during liveness & `LOG_LINKS`
  // construction (before `RestoreExistingFlowState` restores deleted insns).
  liveness_opts.model_dead_insn_elimination = true;
  liveness_opts.out_parsed_blocks = &liveness_parsed;
  liveness_opts.out_parsed_valid = &liveness_valid;
  liveness_opts.skip_instruction_string_formatting = true;
  ReconstructRtlLiveness(&liveness_cfg, profile, liveness_opts);

  state->InitFromCfg(has_existing_flow ? pre_cfg : liveness_cfg, cfg);
  // Always populate `basic_block_live_at_start` and missing `reg_n_sets` from
  // `liveness_cfg`, matching `flow_analysis` + `RestoreExistingFlowState`.
  state->basic_block_live_at_start.clear();
  for (const auto& [blk_id, live_vec] : liveness_cfg.sideband.basic_block_live_at_start) {
    auto& dst = state->basic_block_live_at_start[static_cast<size_t>(blk_id)];
    dst.insert(live_vec.begin(), live_vec.end());
  }
  if (!has_existing_flow) {
    state->reg_n_sets.clear();
    for (const auto& [r, cnt] : liveness_cfg.sideband.reg_n_sets) {
      state->reg_n_sets[r] = cnt;
    }
  } else {
    for (const auto& [r, cnt] : liveness_cfg.sideband.reg_n_sets) {
      if (!state->reg_n_sets.contains(r)) {
        state->reg_n_sets[r] = cnt;
      }
    }
  }
  const RtlSidebandState& ref_sb = has_existing_flow ? pre_cfg.sideband : liveness_cfg.sideband;
  for (const auto& [r, cnt] : liveness_cfg.sideband.reg_n_refs) {
    stream->reg_n_refs[r] = cnt;
  }
  for (const auto& [r, cnt] : ref_sb.reg_n_refs) {
    if (cnt > 0) {
      stream->reg_n_refs[r] = cnt;
    }
  }
  for (const auto& [r, cnt] : liveness_cfg.sideband.reg_n_deaths) {
    stream->reg_n_deaths[r] = cnt;
  }
  for (const auto& [r, cnt] : ref_sb.reg_n_deaths) {
    if (cnt > 0) {
      stream->reg_n_deaths[r] = cnt;
    }
  }

  const size_t num_blocks = pre_cfg.rpo_blocks.size();
  const std::vector<bool> block_needs_label = ComputeBlocksNeedingLabels(pre_cfg);
  // Mirrors `flow.c:559-688` (`find_basic_blocks`): mark blocks reachable from
  // entry block 0 (via `successors` and `addr_vec_targets`). Unreachable blocks
  // have all interior non-note insns physically unlinked by `flow_delete_insn`
  // (`flow.c:653-668`, which `RestoreExistingFlowState` cannot restore), while
  // `basic_block_head`/`basic_block_end` are turned into `NOTE_INSN_DELETED`
  // (`flow.c:669-688`, restored iff `has_existing_flow`).
  std::vector<bool> block_reachable(num_blocks, false);
  if (num_blocks > 0) {
    std::vector<size_t> worklist = {0};
    block_reachable[0] = true;
    for (size_t wi = 0; wi < worklist.size(); ++wi) {
      const RtlBasicBlock& wb = pre_cfg.rpo_blocks[worklist[wi]];
      for (size_t s : wb.successors) {
        if (s < num_blocks && !block_reachable[s]) {
          block_reachable[s] = true;
          worklist.push_back(s);
        }
      }
      for (size_t s : wb.addr_vec_targets) {
        if (s < num_blocks && !block_reachable[s]) {
          block_reachable[s] = true;
          worklist.push_back(s);
        }
      }
    }
  }
  stream->bb_head.clear();
  stream->bb_end.clear();

  for (size_t b = 0; b < num_blocks; ++b) {
    const RtlBasicBlock& blk = pre_cfg.rpo_blocks[b];
    std::vector<int> blk_node_ids;
    int cur_bb_head = -1;
    int cur_bb_end = -1;
    int label_id = -1;
    if (block_needs_label[b]) {
      CombineInsn lbl;
      lbl.is_label = true;
      lbl.block_idx = b;
      label_id = stream->AppendNode(std::move(lbl));
      blk_node_ids.push_back(label_id);
      cur_bb_head = label_id;
      cur_bb_end = label_id;
    }

    const size_t n_insns = std::max(blk.rtl_insns.size(), blk.instructions.size());
    bool ends_uncond = blk.has_trailing_barrier;
    for (size_t k = 0; k < n_insns; ++k) {
      RtlInsn rinsn;
      if (k < blk.rtl_insns.size()) {
        rinsn = blk.rtl_insns[k];
      } else {
        rinsn.canonical_pattern = blk.instructions[k];
        rinsn.loop_note_kind = ParseRtlLoopNoteKind(blk.instructions[k]);
      }
      CombineInsn node;
      node.block_idx = b;
      if (rinsn.loop_note_kind.has_value()) {
        node.is_loop_note = true;
      } else {
        const bool have_liveness = b < liveness_parsed.size() && k < liveness_parsed[b].size() &&
                                   b < liveness_valid.size() && k < liveness_valid[b].size() &&
                                   liveness_valid[b][k] != 0;
        absl::StatusOr<RtlPatternAndNotes> orig_pn = rinsn.ParseExprAndNotes();
        if (orig_pn.ok()) {
          node.pattern = std::move(orig_pn->pattern);
          node.is_call = node.pattern.IsCallPattern();
          node.is_jump = IsJumpPattern(node.pattern);
          ends_uncond = IsUncondJumpOrReturnPattern(node.pattern);
          if (!has_existing_flow && have_liveness) {
            node.reg_notes = liveness_parsed[b][k].reg_notes;
          } else if (node.is_call && have_liveness && orig_pn->reg_notes.empty()) {
            // Mirrors `function_hooks.cc:3270-3272`: `RestoreExistingFlowState`
            // keeps `flow_analysis`'s `REG_NOTES` on `CALL_INSN`.
            node.reg_notes = liveness_parsed[b][k].reg_notes;
          } else {
            node.reg_notes = std::move(orig_pn->reg_notes);
          }
          if (rinsn.has_explicit_call_fusage) {
            node.call_fusage = rinsn.call_fusage;
          } else if (!orig_pn->call_fusage.empty()) {
            node.call_fusage = std::move(orig_pn->call_fusage);
          } else if (have_liveness) {
            node.call_fusage = liveness_parsed[b][k].call_fusage;
          }
        } else {
          node.is_deleted_note = true;
        }
      }
      const int id = stream->AppendNode(std::move(node), static_cast<int>(k), std::move(rinsn));
      blk_node_ids.push_back(id);
      if (stream->nodes[id].IsRealInsn()) {
        if (cur_bb_head < 0) {
          cur_bb_head = id;
        }
        cur_bb_end = id;
      }
    }
    if (!block_reachable[b]) {
      // Mirrors `flow.c:638-696` + `RestoreExistingFlowState`
      // (`function_hooks.cc:3264-3269`): interior non-note insns are physically
      // unlinked via `flow_delete_insn` and cannot be restored; head/end insns
      // become `NOTE_INSN_DELETED` and are restored iff `has_existing_flow`.
      for (int id : blk_node_ids) {
        CombineInsn& ci = stream->nodes[id];
        if (!ci.IsRealInsn()) {
          continue;
        }
        if (!has_existing_flow || (id != cur_bb_head && id != cur_bb_end)) {
          ci.is_deleted_note = true;
          ci.reg_notes.clear();
        }
      }
      continue;
    }

    // Mirrors `flow.c:447-473`: only blocks containing a `CODE_LABEL` or real
    // insn form `basic_block_head`/`basic_block_end` entries (avoiding `-1`
    // placeholders that would jam `this_basic_block` progression).
    if (cur_bb_head >= 0) {
      stream->bb_head.push_back(cur_bb_head);
      stream->bb_end.push_back(cur_bb_end >= 0 ? cur_bb_end : cur_bb_head);
    }

    // Build `live_out` for block `b` from successor `basic_block_live_at_start`.
    absl::btree_set<int> live_out;
    for (size_t s : blk.successors) {
      if (const auto it = state->basic_block_live_at_start.find(s);
          it != state->basic_block_live_at_start.end()) {
        live_out.insert(it->second.begin(), it->second.end());
      }
    }
    if (blk.successors.empty()) {
      live_out.insert(kFramePointerRegnum);
      live_out.insert(kStackPointerRegnum);
      live_out.insert(kArgPointerRegnum);
    }

    // Mirror `flow.c:1478-1638` dead-insn elimination during `flow_analysis`:
    // dead insns turn into `NOTE_INSN_DELETED` and skip `mark_set_regs` /
    // `mark_used_regs` (never receiving `LOG_LINKS` or setting `reg_next_use`).
    // When `has_existing_flow` is true, `RestoreExistingFlowState`
    // (`function_hooks.cc:3264-3273`) restores the insn nodes themselves,
    // leaving their `LOG_LINKS` empty.
    std::vector<uint8_t> dead_in_flow(blk_node_ids.size(), 0);
    {
      const HardRegSet call_used = CallUsedRegSet(cfg.mips_cfg);
      absl::btree_set<int> cur_live = live_out;
      for (int idx = static_cast<int>(blk_node_ids.size()) - 1; idx >= 0; --idx) {
        CombineInsn& ci = stream->nodes[blk_node_ids[idx]];
        if (!ci.IsRealInsn()) {
          continue;
        }
        if (IsDeadFlowInsn(ci, cur_live, cfg)) {
          dead_in_flow[static_cast<size_t>(idx)] = 1;
          if (!has_existing_flow) {
            ci.is_deleted_note = true;
            ci.reg_notes.clear();
          }
          continue;
        }
        // Update `cur_live` across this surviving insn (`flow.c:1593-1638`).
        auto clear_set = [&](const RtlExpr& elt) {
          if ((elt.IsSet() || elt.op == RtlOp::kClobber) && !elt.children.empty() &&
              elt.children[0].op == RtlOp::kReg) {
            const int end = RegEndNo(elt.children[0], cfg);
            for (int r = elt.children[0].RegNo(); r < end; ++r) {
              cur_live.erase(r);
            }
          }
        };
        if (ci.pattern.op == RtlOp::kParallel) {
          for (const RtlExpr& elt : ci.pattern.children) {
            clear_set(elt);
          }
        } else {
          clear_set(ci.pattern);
        }
        if (ci.is_call) {
          for (int hr = 0; hr < kFirstPseudoRegister; ++hr) {
            if (call_used.TestBit(hr)) {
              cur_live.erase(hr);
            }
          }
          for (const RtlExpr& fu : ci.call_fusage) {
            if (fu.op == RtlOp::kClobber && !fu.children.empty() &&
                fu.children[0].op == RtlOp::kReg) {
              const int end = RegEndNo(fu.children[0], cfg);
              for (int r = fu.children[0].RegNo(); r < end; ++r) {
                cur_live.erase(r);
              }
            }
          }
        }
        ci.pattern.Visit([&](const RtlExpr& n) {
          if (n.op == RtlOp::kReg) {
            const int end = RegEndNo(n, cfg);
            for (int r = n.RegNo(); r < end; ++r) {
              if (RegReferencedP(n, ci.pattern, cfg)) {
                cur_live.insert(r);
              }
            }
          }
        });
        if (ci.is_call) {
          for (const RtlExpr& fu : ci.call_fusage) {
            if (fu.op == RtlOp::kUse && !fu.children.empty()) {
              fu.children[0].Visit([&](const RtlExpr& n) {
                if (n.op == RtlOp::kReg) {
                  const int end = RegEndNo(n, cfg);
                  for (int r = n.RegNo(); r < end; ++r) {
                    cur_live.insert(r);
                  }
                }
              });
            }
          }
        }
      }
    }

    // Compute intra-block `LOG_LINKS` via `BuildBlockLogLinks`, masking out
    // insns skipped by `flow.c:1490-1517` during `flow_analysis`.
    std::vector<CombineInsn> slice;
    slice.reserve(blk_node_ids.size());
    for (size_t i = 0; i < blk_node_ids.size(); ++i) {
      CombineInsn copy = stream->nodes[blk_node_ids[i]];
      if (dead_in_flow[i] != 0) {
        copy.is_deleted_note = true;
      }
      slice.push_back(std::move(copy));
    }
    const std::vector<std::vector<int>> local_links = BuildBlockLogLinks(slice, cfg, &live_out);
    for (size_t i = 0; i < blk_node_ids.size(); ++i) {
      auto& dst_links = stream->nodes[blk_node_ids[i]].log_links;
      dst_links.clear();
      for (int src_local : local_links[i]) {
        dst_links.push_back(blk_node_ids[static_cast<size_t>(src_local)]);
      }
    }

    if (ends_uncond || blk.has_trailing_barrier) {
      CombineInsn barrier;
      barrier.is_barrier = true;
      barrier.block_idx = b;
      stream->AppendNode(std::move(barrier));
    }
  }

  // Assign monotonic CUIDs (`combine.c:530`, `function_hooks.cc:4429-4431`) and
  // pair `REG_LIBCALL` <-> `REG_RETVAL` nodes (`gcc_context.cc:3393-3416`).
  int cuid = 0;
  std::vector<int> open_libcalls;
  for (int idx = stream->head; idx >= 0; idx = stream->nodes[idx].next_idx) {
    stream->nodes[idx].cuid = ++cuid;
    if (!stream->nodes[idx].IsRealInsn()) {
      continue;
    }
    for (const RtlRegNote& n : stream->nodes[idx].reg_notes) {
      if (n.kind == RtlMachineMode::kRegLibcall) {
        open_libcalls.push_back(idx);
      } else if (n.kind == RtlMachineMode::kRegRetval && !open_libcalls.empty()) {
        const int lc = open_libcalls.back();
        open_libcalls.pop_back();
        stream->libcall_to_retval[lc] = idx;
        stream->retval_to_libcall[idx] = lc;
      }
    }
  }
}

// Rebuilds `post_cfg` from the final `CombineStream` with exact `REG_NOTES`,
// `CALL_INSN` formatting (`gcc_context.cc:3922`), `pointer_regnos`, and barriers.
RtlControlFlowGraph RebuildPostCfgFromStream(const RtlControlFlowGraph& pre_cfg,
                                             const CombineStream& stream,
                                             const CombineValueState& state,
                                             const absl::btree_set<int>& post_ptr_regnos) {
  RtlControlFlowGraph post_cfg = pre_cfg;
  post_cfg.pass = RtlPassKind::kCombine;
  post_cfg.sideband.pointer_regnos.assign(post_ptr_regnos.begin(), post_ptr_regnos.end());
  post_cfg.sideband.reg_n_sets.clear();
  for (const auto& [r, cnt] : state.reg_n_sets) {
    if (cnt > 0) {
      post_cfg.sideband.reg_n_sets[r] = cnt;
    }
  }
  post_cfg.sideband.reg_n_refs.clear();
  for (const auto& [r, cnt] : stream.reg_n_refs) {
    if (cnt > 0) {
      post_cfg.sideband.reg_n_refs[r] = cnt;
    }
  }
  post_cfg.sideband.reg_n_deaths.clear();
  for (const auto& [r, cnt] : stream.reg_n_deaths) {
    if (cnt > 0) {
      post_cfg.sideband.reg_n_deaths[r] = cnt;
    }
  }

  for (RtlBasicBlock& blk : post_cfg.rpo_blocks) {
    blk.rtl_insns.clear();
    blk.instructions.clear();
  }

  for (int idx = stream.head; idx >= 0; idx = stream.nodes[idx].next_idx) {
    const CombineInsn& node = stream.nodes[idx];
    if (node.is_deleted_note || node.is_label) {
      continue;
    }
    if (node.block_idx >= post_cfg.rpo_blocks.size()) {
      continue;
    }
    RtlBasicBlock& blk = post_cfg.rpo_blocks[node.block_idx];
    if (node.is_barrier) {
      blk.has_trailing_barrier = true;
      continue;
    }
    if (node.is_loop_note) {
      if (stream.orig_rtl_insn[idx].has_value()) {
        blk.AddInsn(*stream.orig_rtl_insn[idx]);
      }
      continue;
    }
    RtlInsn out_insn =
        stream.orig_rtl_insn[idx].has_value() ? *stream.orig_rtl_insn[idx] : RtlInsn{};
    if (node.is_call) {
      // Mirrors `gcc_context.cc:3922`: `CALL_INSN` omits trailing `REG_NOTES`.
      out_insn.canonical_pattern = CanonicalizeRtlPattern(node.pattern.ToGccPrintRtlString());
      out_insn.has_explicit_call_fusage = true;
      out_insn.call_fusage = node.call_fusage;
    } else {
      out_insn.canonical_pattern = CanonicalizeRtlPattern(
          FormatGccPrintRtlPatternAndNotes(node.pattern, node.reg_notes, /*bracketed=*/false,
                                           /*call_fusage=*/{}));
    }
    blk.AddInsn(std::move(out_insn));
  }

  // Update successors if a conditional jump folded to `(return)` or simple jump.
  bool edges_changed = false;
  for (size_t b = 0; b < post_cfg.rpo_blocks.size(); ++b) {
    RtlBasicBlock& blk = post_cfg.rpo_blocks[b];
    const RtlInsn* last_real = nullptr;
    for (size_t k = blk.rtl_insns.size(); k > 0; --k) {
      if (!blk.rtl_insns[k - 1].loop_note_kind.has_value()) {
        last_real = &blk.rtl_insns[k - 1];
        break;
      }
    }
    if (last_real == nullptr) {
      continue;
    }
    if (absl::StatusOr<RtlExpr> last = last_real->ParseExpr(); last.ok()) {
      if (last->op == RtlOp::kReturn) {
        if (!blk.successors.empty()) {
          blk.successors.clear();
          edges_changed = true;
        }
        blk.has_trailing_barrier = true;
      } else if (last->IsSet() && last->SetDest().op == RtlOp::kPc &&
                 last->SetSrc().op == RtlOp::kLabelRef && blk.successors.size() == 2) {
        const size_t taken = (blk.successors[0] == b + 1) ? blk.successors[1] : blk.successors[0];
        blk.successors = {taken};
        blk.has_trailing_barrier = true;
        edges_changed = true;
      }
    }
  }
  // Mirror `gcc_context.cc:3677-3734` (`DematerializeToCfg`): an unlabeled
  // block whose instructions were all deleted (0 surviving insns/loop notes
  // and no `CODE_LABEL`) produces no RTL stream items and is omitted from
  // `rpo_blocks`, compacting block indices and remapping edges.
  std::vector<bool> block_has_label_node(post_cfg.rpo_blocks.size(), false);
  for (int idx = stream.head; idx >= 0; idx = stream.nodes[idx].next_idx) {
    const CombineInsn& node = stream.nodes[idx];
    if (node.is_label && node.block_idx < block_has_label_node.size()) {
      block_has_label_node[node.block_idx] = true;
    }
  }
  bool any_droppable = false;
  std::vector<bool> droppable(post_cfg.rpo_blocks.size(), false);
  if (post_cfg.rpo_blocks.size() > 1) {
    for (size_t b = 0; b < post_cfg.rpo_blocks.size(); ++b) {
      if (post_cfg.rpo_blocks[b].rtl_insns.empty() && !block_has_label_node[b] &&
          !post_cfg.rpo_blocks[b].has_label) {
        droppable[b] = true;
        any_droppable = true;
      }
    }
  }
  if (any_droppable) {
    std::vector<size_t> old_to_new(post_cfg.rpo_blocks.size(), post_cfg.rpo_blocks.size());
    std::vector<RtlBasicBlock> compacted;
    compacted.reserve(post_cfg.rpo_blocks.size());
    for (size_t b = 0; b < post_cfg.rpo_blocks.size(); ++b) {
      if (droppable[b]) continue;
      old_to_new[b] = compacted.size();
      compacted.push_back(std::move(post_cfg.rpo_blocks[b]));
      compacted.back().id = static_cast<uint32_t>(compacted.size() - 1);
    }
    if (!compacted.empty()) {
      auto remap_target = [&](size_t old_t) -> size_t {
        while (old_t < old_to_new.size() && old_to_new[old_t] >= compacted.size()) {
          ++old_t;
        }
        return (old_t < old_to_new.size()) ? old_to_new[old_t] : compacted.size();
      };
      for (RtlBasicBlock& blk : compacted) {
        std::vector<size_t> new_succs;
        for (size_t s : blk.successors) {
          const size_t ns = remap_target(s);
          if (ns < compacted.size() &&
              std::find(new_succs.begin(), new_succs.end(), ns) == new_succs.end()) {
            new_succs.push_back(ns);
          }
        }
        blk.successors = std::move(new_succs);
        for (size_t& t : blk.addr_vec_targets) {
          const size_t nt = remap_target(t);
          if (nt < compacted.size()) {
            t = nt;
          }
        }
      }
      post_cfg.rpo_blocks = std::move(compacted);
      edges_changed = true;
    }
  }

  if (edges_changed) {
    for (RtlBasicBlock& blk : post_cfg.rpo_blocks) {
      blk.predecessors.clear();
    }
    for (size_t b = 0; b < post_cfg.rpo_blocks.size(); ++b) {
      for (size_t s : post_cfg.rpo_blocks[b].successors) {
        if (s < post_cfg.rpo_blocks.size()) {
          post_cfg.rpo_blocks[s].predecessors.push_back(b);
        }
      }
    }
  }
  return post_cfg;
}

bool BlocksMatchForReplay(const RtlBasicBlock& actual, const RtlBasicBlock& expected) {
  if (actual.successors != expected.successors || actual.LoopNotes() != expected.LoopNotes() ||
      actual.instructions.size() != expected.instructions.size()) {
    return false;
  }
  for (size_t k = 0; k < actual.instructions.size(); ++k) {
    if (CanonicalizeRtlPattern(actual.instructions[k]) !=
        CanonicalizeRtlPattern(expected.instructions[k])) {
      return false;
    }
    const bool act_has_fu =
        k < actual.rtl_insns.size() && actual.rtl_insns[k].has_explicit_call_fusage;
    const bool exp_has_fu =
        k < expected.rtl_insns.size() && expected.rtl_insns[k].has_explicit_call_fusage;
    if (act_has_fu != exp_has_fu ||
        (act_has_fu && actual.rtl_insns[k].call_fusage != expected.rtl_insns[k].call_fusage)) {
      return false;
    }
  }
  return true;
}

}  // namespace

CombinePassResult RunCombinePass(const RtlControlFlowGraph& pre_cfg,
                                 const CompilationProfile& profile, DispatchMode mode) {
  CombinePassResult result;
  const CombineTargetConfig cfg = CombineTargetConfig::FromProfile(profile);
  if (cfg.optimize_level <= 0) {
    result.post_cfg = pre_cfg;
    result.post_cfg.pass = RtlPassKind::kCombine;
    return result;
  }

  // `restore_reg_data(head)` + `reg_scan(head, num_regs, 0)` run before
  // `combine` in both entry points (`function_hooks.cc:4332-4335, 4382-4385`).
  const absl::btree_set<int> pre_ptrs(pre_cfg.sideband.pointer_regnos.begin(),
                                      pre_cfg.sideband.pointer_regnos.end());
  const absl::btree_set<int> post_ptrs =
      SimulateRegScanPointerRegnos(pre_cfg, /*include_restore_reg_data=*/true);
  for (int r : post_ptrs) {
    if (!pre_ptrs.contains(r)) {
      result.added_pointer_regnos.insert(r);
    }
  }

  CombineStream stream;
  CombineValueState state;
  BuildCombineStreamAndState(pre_cfg, profile, cfg, &stream, &state);
  state.active_insns = &stream.nodes;

  // Pre-pass scan (`function_hooks.cc:4443-4456` vs `combine.c:528-542`).
  state.nonzero_sign_valid = false;
  state.label_tick = 1;
  state.last_call_cuid = 0;
  state.mem_last_set = 0;
  for (int idx = stream.head; idx >= 0; idx = stream.nodes[idx].next_idx) {
    const CombineInsn& insn = stream.nodes[idx];
    if (insn.IsRealInsn()) {
      state.subst_low_cuid = insn.cuid;
      state.active_subst_insn_idx = idx;
      if (mode == DispatchMode::kGccCombineInstructions) {
        state.SetNonzeroBitsAndSignCopies(insn.pattern, cfg);
      }
      state.RecordDeadAndSetRegsAt(insn, idx, cfg);
    } else if (insn.is_label) {
      state.AdvanceLabelTick();
    }
  }

  // Main forward fixed-point loop (`function_hooks.cc:4458-4510` vs `combine.c:544-654`).
  state.ResetForMainPass();
  state.active_insns = &stream.nodes;
  stream.this_basic_block = -1;
  const int n_blocks = static_cast<int>(stream.bb_head.size());

  for (int idx = stream.head, next = -1; idx >= 0;
       idx = (next >= 0 ? next : stream.nodes[idx].next_idx)) {
    next = -1;
    if (stream.this_basic_block + 1 < n_blocks &&
        stream.bb_head[stream.this_basic_block + 1] == idx) {
      ++stream.this_basic_block;
    }
    if (stream.nodes[idx].is_label) {
      state.AdvanceLabelTick();
      continue;
    }
    if (!stream.nodes[idx].IsRealInsn()) {
      continue;
    }

    if (mode == DispatchMode::kGranularPass) {
      // Exact `gcc_harness/function_hooks.cc:4478-4503`: fan-in 3-insn nested
      // inside 2-insn loop, followed by chained 3-insn loop.
      const std::vector<int> links = stream.nodes[idx].log_links;
      for (size_t i = 0; i < links.size() && next < 0; ++i) {
        next = TryCombine(idx, links[i], -1, &stream, &state, cfg, &result.successes);
        if (next >= 0) {
          break;
        }
        for (size_t j = i + 1; j < links.size(); ++j) {
          next = TryCombine(idx, links[i], links[j], &stream, &state, cfg, &result.successes);
          if (next >= 0) {
            break;
          }
        }
      }
      if (next < 0) {
        for (int l_i : links) {
          if (l_i >= 0 && !stream.nodes[l_i].is_deleted_note) {
            const std::vector<int> sub_links = stream.nodes[l_i].log_links;
            for (int l_k : sub_links) {
              next = TryCombine(idx, l_i, l_k, &stream, &state, cfg, &result.successes);
              if (next >= 0) {
                break;
              }
            }
          }
          if (next >= 0) {
            break;
          }
        }
      }
    } else {
      // Exact `combine.c:571-646`: 2-insn -> chained 3-insn -> fan-in 3-insn.
      const std::vector<int> links = stream.nodes[idx].log_links;
      for (int l_i : links) {
        next = TryCombine(idx, l_i, -1, &stream, &state, cfg, &result.successes);
        if (next >= 0) {
          break;
        }
      }
      if (next < 0) {
        for (int l_i : links) {
          if (l_i >= 0) {
            const std::vector<int> sub_links = stream.nodes[l_i].log_links;
            for (int l_k : sub_links) {
              next = TryCombine(idx, l_i, l_k, &stream, &state, cfg, &result.successes);
              if (next >= 0) {
                break;
              }
            }
          }
          if (next >= 0) {
            break;
          }
        }
      }
      if (next < 0) {
        for (size_t i = 0; i < links.size() && next < 0; ++i) {
          for (size_t j = i + 1; j < links.size(); ++j) {
            next = TryCombine(idx, links[i], links[j], &stream, &state, cfg, &result.successes);
            if (next >= 0) {
              break;
            }
          }
        }
      }
    }

    if (next < 0 && stream.nodes[idx].IsRealInsn()) {
      state.active_insns = &stream.nodes;
      state.RecordDeadAndSetRegsAt(stream.nodes[idx], idx, cfg);
    }
  }

  state.nonzero_sign_valid = false;
  result.post_cfg = RebuildPostCfgFromStream(pre_cfg, stream, state, post_ptrs);
  return result;
}

CombineReplayResult VerifyCombineReplay(const RtlControlFlowGraph& pre_cfg,
                                        const RtlControlFlowGraph& expected_post_cfg,
                                        const CompilationProfile& profile, DispatchMode mode) {
  CombinePassResult pass = RunCombinePass(pre_cfg, profile, mode);
  const RtlCfgPassComparison cmp = pass.post_cfg.CompareAgainst(expected_post_cfg);

  CombineReplayResult out;
  out.exact_match = cmp.MatchesExactly();
  out.pointer_regnos_match = cmp.pointer_regnos_match;
  out.successes = std::move(pass.successes);
  out.first_diff_detail = cmp.mismatch_detail;

  const size_t act_n = pass.post_cfg.rpo_blocks.size();
  const size_t exp_n = expected_post_cfg.rpo_blocks.size();
  const size_t max_n = std::max(act_n, exp_n);
  for (size_t b = 0; b < max_n; ++b) {
    if (b >= act_n || b >= exp_n ||
        !BlocksMatchForReplay(pass.post_cfg.rpo_blocks[b], expected_post_cfg.rpo_blocks[b])) {
      out.mismatched_blocks.insert(b);
    }
  }
  return out;
}

CombineReplayResult VerifyBlockLocalCombine(const RtlBasicBlock& pre_blk,
                                            const RtlBasicBlock& expected_post_blk,
                                            const CompilationProfile& profile,
                                            const RtlSidebandState* sideband, DispatchMode mode) {
  RtlControlFlowGraph pre_cfg;
  pre_cfg.pass = RtlPassKind::kFlow;
  pre_cfg.rpo_blocks.push_back(pre_blk);
  pre_cfg.rpo_blocks[0].id = 0;
  pre_cfg.rpo_blocks[0].successors.clear();
  pre_cfg.rpo_blocks[0].predecessors.clear();
  if (sideband != nullptr) {
    pre_cfg.sideband = *sideband;
  }

  RtlControlFlowGraph exp_cfg;
  exp_cfg.pass = RtlPassKind::kCombine;
  exp_cfg.rpo_blocks.push_back(expected_post_blk);
  exp_cfg.rpo_blocks[0].id = 0;
  exp_cfg.rpo_blocks[0].successors.clear();
  exp_cfg.rpo_blocks[0].predecessors.clear();
  if (sideband != nullptr) {
    exp_cfg.sideband = *sideband;
  }

  return VerifyCombineReplay(pre_cfg, exp_cfg, profile, mode);
}

}  // namespace rom_nom_nom::lifter::combine_model
