#include "lifter/flow_model.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <queue>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "core/compiler_flags.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "core/rtl_sexpr_utils.h"
#include "lifter/hard_reg_dataflow.h"
#include "lifter/mips_reg_alloc_common.h"
#include "lifter/rtl_cfg_utils.h"

namespace rom_nom_nom::lifter::flow_model {
namespace {

constexpr int kMipsArgPointerRegno = 0;
constexpr int kMipsStackPointerRegno = 29;
constexpr int kMipsFramePointerRegno = 30;
constexpr int kMipsHiloRegno = 66;
constexpr int kRegBlockUnknown = -1;
constexpr int kRegBlockGlobal = -2;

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

bool IsVectorFormattedOp(RtlOp op) {
  return op == RtlOp::kParallel || op == RtlOp::kSequence || op == RtlOp::kUnspec ||
         op == RtlOp::kUnspecVolatile || op == RtlOp::kAddrVec || op == RtlOp::kAddrDiffVec ||
         op == RtlOp::kAsmOperands;
}

bool ContainsGenericBracketedSlice(const RtlExpr& expr) {
  bool found = false;
  expr.Visit([&](const RtlExpr& node) {
    if (found) {
      return;
    }
    for (const RtlExpr::GenericItem& item : node.generic_items) {
      if (item.kind == RtlExpr::GenericItem::Kind::kBracketedChildSlice) {
        found = true;
        return;
      }
    }
  });
  return found;
}

void AppendEscapedQuotedString(std::string_view text, std::string* out) {
  out->push_back('"');
  for (char c : text) {
    switch (c) {
      case '\n':
        out->append("\\n");
        break;
      case '\r':
        out->append("\\r");
        break;
      case '\t':
        out->append("\\t");
        break;
      case '\\':
        out->append("\\\\");
        break;
      case '"':
        out->append("\\\"");
        break;
      default:
        out->push_back(c);
        break;
    }
  }
  out->push_back('"');
}

void AppendRtlHeaderToken(const RtlExpr& expr, std::string* out) {
  if (expr.op == RtlOp::kUnknown) {
    out->append(expr.raw_op);
  } else {
    out->append(RtlExpr::OpToString(expr.op));
  }
  if (expr.flags.in_struct) {
    out->append("/s");
  }
  if (expr.flags.volatil) {
    out->append("/v");
  }
  if (expr.flags.unchanging) {
    out->append("/u");
  }
  if (expr.flags.integrated) {
    out->append("/i");
  }
  if (expr.flags.frame_related) {
    out->append("/f");
  }
  if (expr.mode != RtlMachineMode::kNone) {
    out->push_back(':');
    if (expr.mode == RtlMachineMode::kUnknown) {
      out->append(expr.raw_mode);
    } else {
      out->append(RtlExpr::ModeToString(expr.mode));
    }
  }
}

// Formats an `RtlExpr` matching GCC 2.7.2 `print-rtl.c:79-221`, including `'E'`/`'V'`
// bracketed child vectors inside generic-item nodes such as `ASM_OPERANDS`
// (`0[ (elem0) (elem1) ] [ (asm_input ...) ]` and empty `0[ ] [ ]`).
void FormatExprGccPrintRtlExact(const RtlExpr& expr, std::string* out) {
  if (!ContainsGenericBracketedSlice(expr)) {
    out->append(expr.ToGccPrintRtlString());
    return;
  }
  out->push_back('(');
  AppendRtlHeaderToken(expr, out);
  if (!expr.generic_items.empty()) {
    bool sawclose = false;
    for (const RtlExpr::GenericItem& item : expr.generic_items) {
      switch (item.kind) {
        case RtlExpr::GenericItem::Kind::kBracketedChildSlice:
          if (sawclose) {
            out->push_back(' ');
          }
          out->append("[ ");
          for (size_t j = 0; j < item.child_count; ++j) {
            if (item.child_index + j >= expr.children.size()) {
              break;
            }
            if (j > 0) {
              out->push_back(' ');
            }
            FormatExprGccPrintRtlExact(expr.children[item.child_index + j], out);
          }
          if (item.child_count > 0) {
            out->push_back(' ');
          }
          out->append("] ");
          sawclose = true;
          break;
        case RtlExpr::GenericItem::Kind::kChildExpr:
          if (item.child_index < expr.children.size()) {
            out->push_back(' ');
            FormatExprGccPrintRtlExact(expr.children[item.child_index], out);
            sawclose = true;
          }
          break;
        case RtlExpr::GenericItem::Kind::kQuotedString:
          out->push_back(' ');
          AppendEscapedQuotedString(item.text, out);
          sawclose = true;
          break;
        case RtlExpr::GenericItem::Kind::kParenQuotedString:
          out->append(" (");
          AppendEscapedQuotedString(item.text, out);
          out->push_back(')');
          sawclose = true;
          break;
        case RtlExpr::GenericItem::Kind::kInt:
          absl::StrAppend(out, " ", item.int_val);
          sawclose = false;
          break;
        case RtlExpr::GenericItem::Kind::kBareAtom:
        case RtlExpr::GenericItem::Kind::kBracketedRaw:
          out->push_back(' ');
          out->append(item.text);
          sawclose = false;
          break;
      }
    }
    out->push_back(')');
    return;
  }
  if (expr.op == RtlOp::kParallel && expr.bracketed_children) {
    out->append("[ ");
    for (size_t i = 0; i < expr.children.size(); ++i) {
      if (i > 0) {
        out->push_back(' ');
      }
      FormatExprGccPrintRtlExact(expr.children[i], out);
    }
    out->append(" ] )");
    return;
  }
  if ((expr.op == RtlOp::kSequence || expr.op == RtlOp::kAddrVec) && expr.bracketed_children) {
    out->append(" [");
    for (size_t i = 0; i < expr.children.size(); ++i) {
      if (i > 0) {
        out->push_back(' ');
      }
      FormatExprGccPrintRtlExact(expr.children[i], out);
    }
    out->append("])");
    return;
  }
  if ((expr.op == RtlOp::kUnspec || expr.op == RtlOp::kUnspecVolatile) && expr.bracketed_children) {
    out->append(" [");
    for (size_t i = 0; i < expr.children.size(); ++i) {
      if (i > 0) {
        out->push_back(' ');
      }
      FormatExprGccPrintRtlExact(expr.children[i], out);
    }
    absl::StrAppend(out, "] ", expr.int_val, ")");
    return;
  }
  for (const RtlExpr& child : expr.children) {
    out->push_back(' ');
    FormatExprGccPrintRtlExact(child, out);
  }
  out->push_back(')');
}

RtlExpr BuildRegNotesChain(const std::vector<RtlRegNote>& notes) {
  RtlExpr chain = RtlExpr::MakeNil();
  for (auto it = notes.rbegin(); it != notes.rend(); ++it) {
    RtlExpr node;
    node.op = it->list_op;
    node.mode = it->kind;
    node.raw_mode = it->raw_kind;
    if (it->list_op == RtlOp::kInsnList && it->datum.IsNil()) {
      node.int_val = it->insn_id;
      node.children.push_back(std::move(chain));
    } else {
      node.children.push_back(it->datum);
      node.children.push_back(std::move(chain));
    }
    chain = std::move(node);
  }
  return chain;
}

std::string FormatFlowPatternAndNotes(const RtlPatternAndNotes& pn) {
  if (!ContainsGenericBracketedSlice(pn.pattern)) {
    return CanonicalizeRtlPattern(FormatInsnWithoutCallFusage(pn));
  }
  std::string out;
  FormatExprGccPrintRtlExact(pn.pattern, &out);
  if (!pn.reg_notes.empty()) {
    const RtlExpr chain = BuildRegNotesChain(pn.reg_notes);
    if (pn.bracketed_notes) {
      absl::StrAppend(&out, " [REG_NOTES: ", chain.ToGccPrintRtlString(), "]");
    } else {
      absl::StrAppend(&out, " ", chain.ToGccPrintRtlString());
    }
  }
  return CanonicalizeRtlPattern(out);
}

RtlMachineMode RawModeForMipsHardReg(int regno, bool gp64, bool fp64) {
  if (regno >= 32 && regno < 64) {
    return fp64 ? RtlMachineMode::kDf : RtlMachineMode::kSf;
  }
  if (regno == kMipsStatusRegnum) {
    return RtlMachineMode::kCc;
  }
  return gp64 ? RtlMachineMode::kDi : RtlMachineMode::kSi;
}

// Mirrors `regs.h:29-30` (`REG_SIZE(R)`): always uses `UNITS_PER_WORD`.
int RegWordsSize(RtlMachineMode mode, bool gp64) {
  const int unit_bytes = gp64 ? 8 : 4;
  return (MipsModeByteSize(mode) + unit_bytes - 1) / unit_bytes;
}

bool HasLong64Flag(const CompilationProfile& profile) {
  bool long64 = false;
  for (const std::string& f : profile.c_flags) {
    if (f == "-mlong64") {
      long64 = true;
    } else if (f == "-mlong32") {
      long64 = false;
    }
  }
  return long64;
}

bool IsCallPatternAst(const RtlExpr& pat) {
  if (pat.op == RtlOp::kCall) {
    return true;
  }
  if (pat.IsSet() && pat.SetSrc().op == RtlOp::kCall) {
    return true;
  }
  if (pat.IsParallel()) {
    for (const RtlExpr& ch : pat.children) {
      if (ch.op == RtlOp::kCall || (ch.IsSet() && ch.SetSrc().op == RtlOp::kCall)) {
        return true;
      }
    }
  }
  return false;
}

bool IsJumpPatternAst(const RtlExpr& pat) {
  if (IsAnyJumpOrReturnTopExpr(pat)) {
    return true;
  }
  if (pat.op == RtlOp::kAddrVec || pat.op == RtlOp::kAddrDiffVec) {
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
}

// Mirrors `rtlanal.c:1429-1486` (`volatile_refs_p`).
bool VolatileRefsP(const RtlExpr& expr) {
  switch (expr.op) {
    case RtlOp::kLabelRef:
    case RtlOp::kSymbolRef:
    case RtlOp::kConstInt:
    case RtlOp::kConst:
    case RtlOp::kConstDouble:
    case RtlOp::kCc0:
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

// Mirrors `rtlanal.c:1492-1555` (`side_effects_p`) on MIPS (where `AUTO_INC_DEC`
// is disabled so `PRE_INC`/`PRE_DEC`/`POST_INC`/`POST_DEC` cannot appear).
bool SideEffectsP(const RtlExpr& expr) {
  switch (expr.op) {
    case RtlOp::kLabelRef:
    case RtlOp::kSymbolRef:
    case RtlOp::kConstInt:
    case RtlOp::kConst:
    case RtlOp::kConstDouble:
    case RtlOp::kCc0:
    case RtlOp::kPc:
    case RtlOp::kReg:
    case RtlOp::kScratch:
    case RtlOp::kAsmInput:
    case RtlOp::kAddrVec:
    case RtlOp::kAddrDiffVec:
      return false;
    case RtlOp::kClobber:
      return expr.mode != RtlMachineMode::kVoid && expr.mode != RtlMachineMode::kNone;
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
    if (SideEffectsP(ch)) {
      return true;
    }
  }
  return false;
}

// Mirrors `rtlanal.c:231-265` (`reg_mentioned_p`) for a single register number.
bool RegMentionedP(int target_regno, const RtlExpr& expr) {
  bool found = false;
  expr.Visit([&](const RtlExpr& node) {
    if (!found && node.IsReg() && node.RegNo() == target_regno) {
      found = true;
    }
  });
  return found;
}

// Mirrors `rtlanal.c:925-1020` (`rtx_equal_p`) — ignores `rtx` header flags
// (`/s`, `/u`, `/i`, `/f`) and register display names (`str_val` on `kReg`).
bool RtxEqualP(const RtlExpr& a, const RtlExpr& b) {
  if (a.op != b.op || a.mode != b.mode || a.raw_mode != b.raw_mode) {
    return false;
  }
  switch (a.op) {
    case RtlOp::kReg:
      return a.RegNo() == b.RegNo();
    case RtlOp::kConstInt:
      return a.int_val == b.int_val;
    case RtlOp::kSymbolRef:
    case RtlOp::kConstString:
    case RtlOp::kAsmInput:
      return a.str_val == b.str_val;
    case RtlOp::kLabelRef:
      return a.str_val == b.str_val && a.int_val == b.int_val;
    case RtlOp::kSubreg:
    case RtlOp::kUnspec:
    case RtlOp::kUnspecVolatile:
      if (a.int_val != b.int_val) {
        return false;
      }
      break;
    case RtlOp::kScratch:
    case RtlOp::kConstDouble:
      // Verbatim `rtlanal.c:963-964`: `else if (code == SCRATCH || code == CONST_DOUBLE) return
      // 0;`.
      return false;
    default:
      break;
  }
  if (a.children.size() != b.children.size()) {
    return false;
  }
  for (size_t i = 0; i < a.children.size(); ++i) {
    if (!RtxEqualP(a.children[i], b.children[i])) {
      return false;
    }
  }
  return true;
}

// Mirrors `flow.c:1559-1568` & `config/mips/mips.h:2641`:
// `(set (reg:Pmode 29) (plus:Pmode (reg:Pmode 29) (const_int C)))`.
bool IsStackPopConstPattern(const RtlExpr& pat, RtlMachineMode pmode) {
  if (!pat.IsSet()) {
    return false;
  }
  const RtlExpr& dst = pat.SetDest();
  const RtlExpr& src = pat.SetSrc();
  return dst.IsReg() && dst.RegNo() == kMipsStackPointerRegno && dst.mode == pmode &&
         src.op == RtlOp::kPlus && src.children.size() == 2 && src.children[0].IsReg() &&
         src.children[0].RegNo() == kMipsStackPointerRegno && src.children[0].mode == pmode &&
         src.children[1].IsConstInt();
}

// Mirrors `flow.c:957-996`: pre-pass deletion of no-op register self-moves
// (or `PARALLEL` of only self-moves + `USE`/`CLOBBER`) without `REG_EQUAL`.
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

void CollectLabelRefTokensInExpr(const RtlExpr& expr, std::vector<std::string>* out) {
  expr.Visit([&](const RtlExpr& node) {
    if (node.op == RtlOp::kLabelRef) {
      if (!node.str_val.empty()) {
        out->push_back(node.str_val);
      } else {
        out->push_back(absl::StrCat(node.int_val));
      }
    } else if (node.op == RtlOp::kCodeLabel && !node.generic_items.empty()) {
      const RtlExpr::GenericItem& first = node.generic_items[0];
      if (first.kind == RtlExpr::GenericItem::Kind::kBareAtom && !first.text.empty()) {
        out->push_back(first.text);
      } else if (first.kind == RtlExpr::GenericItem::Kind::kInt) {
        out->push_back(absl::StrCat(first.int_val));
      }
    }
  });
}

std::string ExtractTablejumpLabelTokenAst(const RtlExpr& pat) {
  if (!pat.IsParallel()) {
    return "";
  }
  for (const RtlExpr& ch : pat.children) {
    if (ch.op == RtlOp::kUse && !ch.children.empty() && ch.children[0].op == RtlOp::kLabelRef) {
      const RtlExpr& lr = ch.children[0];
      return !lr.str_val.empty() ? lr.str_val : absl::StrCat(lr.int_val);
    }
  }
  return "";
}

// =============================================================================
// Linearized RTL Chain Mirror (`MaterializeFromCfg` + `find_basic_blocks`)
// =============================================================================

enum class ChainNodeKind {
  kNote,
  kCodeLabel,
  kBarrier,
  kInsn,
  kJumpInsn,
  kCallInsn,
  kAddrVecJump,
};

struct ChainNode {
  ChainNodeKind kind = ChainNodeKind::kNote;
  int suid = 0;  // 1-based monotonic index (`stupid.c:142-151`).
  std::optional<size_t> orig_rpo_block;
  std::optional<size_t> orig_insn_idx;
  std::optional<RtlLoopNoteKind> loop_note;
  bool is_function_beg_note = false;
  bool is_deleted = false;
  // Distinguishes physically unlinked nodes (`flow_delete_insn` at `flow.c:664, 859-867`
  // and `delete_insn(barrier)` at `jump.c:3437-3456`) from in-place `NOTE_INSN_DELETED`
  // conversions (`flow.c:669-688, 719-721`) which remain in `NEXT_INSN`/`PREV_INSN`.
  bool is_unlinked = false;
  bool insn_volatile = false;
  bool synthesized_uncond_jump = false;
  RtlPatternAndNotes pn;
  int libcall_start_node = -1;
  std::optional<size_t> jump_target_rpo_block;
  std::vector<size_t> addr_vec_target_rpo_blocks;
  std::optional<size_t> label_for_rpo_block;
  bool is_tablejump_label = false;
  int block_num = -1;

  bool IsRealInsn() const {
    return !is_deleted && (kind == ChainNodeKind::kInsn || kind == ChainNodeKind::kJumpInsn ||
                           kind == ChainNodeKind::kCallInsn || kind == ChainNodeKind::kAddrVecJump);
  }
};

struct FlowBasicBlock {
  int head_node = -1;
  int end_node = -1;
  int loop_depth = 1;
  bool drops_in = false;
  std::vector<int> label_ref_from_blocks;  // Predecessor GCC blocks jumping to `head_node`.
  std::vector<int> jump_target_blocks;     // Outgoing GCC block targets from `end_node`.
};

struct LinearFlowProgram {
  std::vector<ChainNode> nodes;
  std::vector<FlowBasicBlock> gcc_blocks;
  std::vector<int> rpo_block_label_node;
  int nregs = kMipsFirstUserPseudoRegister;
  bool gp64 = false;
  bool fp64 = false;
  RtlMachineMode pmode = RtlMachineMode::kSi;
  MipsTargetConfig mips_cfg;
  ParsedCompilerFlags parsed_flags;
  bool calls_alloca = false;
};

// Mirrors `gcc_harness/gcc_context.cc:3568-3640` (`current_function_calls_alloca`).
bool DetectCallsAlloca(const RtlControlFlowGraph& cfg,
                       const std::vector<std::vector<RtlPatternAndNotes>>& parsed_blocks,
                       const std::vector<std::vector<bool>>& is_note_blocks,
                       bool flag_omit_frame_pointer) {
  if (cfg.sideband.frame_pointer_needed && flag_omit_frame_pointer) {
    return true;
  }
  int neg_const_sp_adjusts = 0;
  bool found = false;
  auto check_expr = [&](auto& self, const RtlExpr& pat) -> void {
    if (found) return;
    if (pat.IsReg() && pat.RegNo() == kMipsFirstVirtualRegister + 2) {
      found = true;
      return;
    }
    if (pat.IsParallel()) {
      for (const RtlExpr& ch : pat.children) {
        self(self, ch);
      }
      return;
    }
    if (pat.IsSet()) {
      const RtlExpr& dst = pat.SetDest();
      const RtlExpr& src = pat.SetSrc();
      if (dst.IsReg() && dst.RegNo() == kMipsStackPointerRegno &&
          (src.op == RtlOp::kPlus || src.op == RtlOp::kMinus) && src.children.size() == 2 &&
          src.children[0].IsReg() && src.children[0].RegNo() == kMipsStackPointerRegno) {
        const RtlExpr& op1 = src.children[1];
        if (!op1.IsConstInt() && !(op1.IsReg() && op1.RegNo() == 12)) {
          found = true;
          return;
        }
        if (cfg.sideband.frame_pointer_needed && op1.IsConstInt() &&
            ((src.op == RtlOp::kPlus && op1.int_val < 0) ||
             (src.op == RtlOp::kMinus && op1.int_val > 0))) {
          ++neg_const_sp_adjusts;
          if (neg_const_sp_adjusts > 1 || cfg.pass == RtlPassKind::kGreg) {
            found = true;
            return;
          }
        }
      }
    }
    for (const RtlExpr& ch : pat.children) {
      self(self, ch);
    }
  };
  for (size_t b = 0; b < parsed_blocks.size() && !found; ++b) {
    for (size_t i = 0; i < parsed_blocks[b].size() && !found; ++i) {
      if (!is_note_blocks[b][i]) {
        check_expr(check_expr, parsed_blocks[b][i].pattern);
      }
    }
  }
  return found;
}

// Resolves every `LABEL_REF` (and `CODE_LABEL` inside `REG_LABEL`) across `out->nodes`
// to its unique materialized label UID (`gcc_context.cc:3146-3220, 3333-3342`).
void ResolveChainLabelRefs(const RtlControlFlowGraph& pre_cfg,
                           const absl::btree_map<std::string, size_t>& token_to_block,
                           const absl::btree_set<std::string>& tablejump_label_tokens,
                           const absl::btree_map<std::string, int>& tablejump_token_to_uid,
                           LinearFlowProgram* out) {
  const size_t n_blocks = pre_cfg.rpo_blocks.size();
  absl::btree_map<std::string, int> token_to_uid;
  for (size_t b = 0; b < n_blocks; ++b) {
    if (out->rpo_block_label_node[b] >= 0) {
      token_to_uid[absl::StrFormat("__blk_%zu", b)] = out->nodes[out->rpo_block_label_node[b]].suid;
    }
  }
  for (const auto& [tok, uid] : tablejump_token_to_uid) {
    token_to_uid.try_emplace(tok, uid);
  }
  for (const auto& [tok, target_b] : token_to_block) {
    if (target_b < n_blocks && out->rpo_block_label_node[target_b] >= 0) {
      token_to_uid[tok] = out->nodes[out->rpo_block_label_node[target_b]].suid;
    }
  }
  int next_unemitted_label_uid = static_cast<int>(out->nodes.size()) + 1000;
  auto resolve_token = [&](const std::string& tok) -> int {
    auto [it, inserted] = token_to_uid.try_emplace(tok, next_unemitted_label_uid);
    if (inserted) {
      ++next_unemitted_label_uid;
    }
    return it->second;
  };
  auto resolve_expr = [&](auto& self, RtlExpr* expr, std::optional<int> forced_jump_uid) -> void {
    if (expr->op == RtlOp::kLabelRef && expr->children.empty()) {
      const std::string tok = !expr->str_val.empty() ? expr->str_val : absl::StrCat(expr->int_val);
      if (forced_jump_uid.has_value() && !tablejump_label_tokens.contains(tok)) {
        expr->int_val = *forced_jump_uid;
      } else {
        expr->int_val = resolve_token(tok);
      }
      expr->str_val.clear();
      return;
    }
    if (expr->op == RtlOp::kCodeLabel && !expr->generic_items.empty()) {
      RtlExpr::GenericItem& first_item = expr->generic_items[0];
      if (first_item.kind == RtlExpr::GenericItem::Kind::kBareAtom ||
          first_item.kind == RtlExpr::GenericItem::Kind::kInt) {
        const std::string tok = (first_item.kind == RtlExpr::GenericItem::Kind::kBareAtom)
                                    ? first_item.text
                                    : absl::StrCat(first_item.int_val);
        const int uid = resolve_token(tok);
        expr->generic_items.resize(1);
        expr->generic_items[0].kind = RtlExpr::GenericItem::Kind::kInt;
        expr->generic_items[0].int_val = uid;
        expr->generic_items[0].text.clear();
        return;
      }
    }
    for (RtlExpr& child : expr->children) {
      self(self, &child, forced_jump_uid);
    }
  };

  for (ChainNode& node : out->nodes) {
    if (!node.IsRealInsn() || node.kind == ChainNodeKind::kAddrVecJump) {
      continue;
    }
    std::optional<int> forced_jump_uid;
    if (node.synthesized_uncond_jump && node.jump_target_rpo_block.has_value()) {
      const int lbl_node = out->rpo_block_label_node[*node.jump_target_rpo_block];
      if (lbl_node >= 0) {
        forced_jump_uid = out->nodes[lbl_node].suid;
      }
    } else if (node.kind == ChainNodeKind::kJumpInsn && node.orig_rpo_block.has_value() &&
               node.orig_insn_idx.has_value() &&
               *node.orig_insn_idx + 1 ==
                   pre_cfg.rpo_blocks[*node.orig_rpo_block].instructions.size() &&
               !IsTableJumpExpr(node.pn.pattern) && node.jump_target_rpo_block.has_value()) {
      const int lbl_node = out->rpo_block_label_node[*node.jump_target_rpo_block];
      if (lbl_node >= 0) {
        forced_jump_uid = out->nodes[lbl_node].suid;
      }
    }
    resolve_expr(resolve_expr, &node.pn.pattern, forced_jump_uid);
    for (RtlRegNote& note : node.pn.reg_notes) {
      resolve_expr(resolve_expr, &note.datum, std::nullopt);
    }
    for (RtlExpr& fu : node.pn.call_fusage) {
      resolve_expr(resolve_expr, &fu, std::nullopt);
    }
  }
}

absl::Status BuildLinearChain(const RtlControlFlowGraph& pre_cfg, const CompilationProfile& profile,
                              LinearFlowProgram* out) {
  if (pre_cfg.rpo_blocks.empty()) {
    return absl::InvalidArgumentError("Empty RtlControlFlowGraph");
  }
  const size_t n_blocks = pre_cfg.rpo_blocks.size();
  out->parsed_flags = ParseCompilationProfileFlags(profile);
  out->mips_cfg = ExtractMipsTargetConfig(out->parsed_flags);
  DetectMipsRegisterWidthFlags(pre_cfg, &profile, &out->gp64, &out->fp64);
  out->mips_cfg.gp_64bit = out->gp64;
  out->mips_cfg.float_64bit = out->fp64;
  out->pmode = HasLong64Flag(profile) ? RtlMachineMode::kDi : RtlMachineMode::kSi;

  // Step 1: Parse every instruction into structured ASTs & validate edges.
  std::vector<std::vector<RtlPatternAndNotes>> parsed_blocks(n_blocks);
  std::vector<std::vector<bool>> is_note_blocks(n_blocks);
  std::vector<std::vector<std::optional<RtlLoopNoteKind>>> loop_note_blocks(n_blocks);
  int max_seen_regno = kMipsFirstUserPseudoRegister - 1;

  for (size_t b = 0; b < n_blocks; ++b) {
    const RtlBasicBlock& blk = pre_cfg.rpo_blocks[b];
    for (size_t s : blk.successors) {
      if (s >= n_blocks) {
        return absl::InvalidArgumentError(
            absl::StrFormat("Out-of-range successor %zu in block %zu", s, b));
      }
    }
    for (size_t t : blk.addr_vec_targets) {
      if (t >= n_blocks) {
        return absl::InvalidArgumentError(
            absl::StrFormat("Out-of-range addr_vec target %zu in block %zu", t, b));
      }
    }
    parsed_blocks[b].resize(blk.instructions.size());
    is_note_blocks[b].assign(blk.instructions.size(), false);
    loop_note_blocks[b].resize(blk.instructions.size());
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      if (auto lk = ParseRtlLoopNoteKind(blk.instructions[i]); lk.has_value()) {
        is_note_blocks[b][i] = true;
        loop_note_blocks[b][i] = lk;
        continue;
      }
      auto pn = ParsePatternAndNotes(blk.instructions[i]);
      if (!pn.ok()) {
        return absl::InvalidArgumentError(
            absl::StrCat("Failed to parse RTL in block ", b, " insn ", i, ": ", pn.status()));
      }
      if (pn->pattern.op == RtlOp::kNote) {
        is_note_blocks[b][i] = true;
        parsed_blocks[b][i] = std::move(*pn);
        continue;
      }
      if (i < blk.rtl_insns.size() && blk.rtl_insns[i].has_explicit_call_fusage &&
          !pn->has_explicit_call_fusage) {
        pn->has_explicit_call_fusage = true;
        pn->call_fusage = blk.rtl_insns[i].call_fusage;
      }
      ScanMaxRegnoInPn(*pn, out->gp64, out->fp64, &max_seen_regno);
      parsed_blocks[b][i] = std::move(*pn);
    }
  }

  // Floor at `kMipsFirstUserPseudoRegister` (`LAST_VIRTUAL_REGISTER + 1 = 72`),
  // mirroring `emit-rtl.c:83` (`reg_rtx_no = LAST_VIRTUAL_REGISTER + 1`) and
  // `emit-rtl.c:532-535` (`max_reg_num()`).
  out->nregs =
      std::max({pre_cfg.sideband.max_regno, kMipsFirstUserPseudoRegister, max_seen_regno + 1});
  // Mirror `gcc_context.cc:3482-3507`: expand `max_regno` over every populated
  // sideband map/set so `regno` bounds match `EnsurePseudoRegsUpTo`.
  for (int r : pre_cfg.sideband.pointer_regnos) {
    out->nregs = std::max(out->nregs, r + 1);
  }
  for (const auto& [r, _] : pre_cfg.sideband.reg_renumber) {
    out->nregs = std::max(out->nregs, r + 1);
  }
  for (const auto& [r, _] : pre_cfg.sideband.reg_n_refs) {
    out->nregs = std::max(out->nregs, r + 1);
  }
  for (const auto& [r, _] : pre_cfg.sideband.reg_n_sets) {
    out->nregs = std::max(out->nregs, r + 1);
  }
  for (const auto& [r, _] : pre_cfg.sideband.reg_n_deaths) {
    out->nregs = std::max(out->nregs, r + 1);
  }
  for (const auto& [r, _] : pre_cfg.sideband.reg_live_length) {
    out->nregs = std::max(out->nregs, r + 1);
  }
  for (const auto& [r, _] : pre_cfg.sideband.reg_n_calls_crossed) {
    out->nregs = std::max(out->nregs, r + 1);
  }
  for (const auto& [_, live_set] : pre_cfg.sideband.basic_block_live_at_start) {
    for (int r : live_set) {
      out->nregs = std::max(out->nregs, r + 1);
    }
  }
  out->calls_alloca = DetectCallsAlloca(pre_cfg, parsed_blocks, is_note_blocks,
                                        out->parsed_flags.flag_omit_frame_pointer);

  // Step 2: Determine which blocks receive a `CODE_LABEL` & tablejump tokens
  // (mirrors `gcc_context.cc:3050-3165`).
  std::vector<bool> block_needs_label(n_blocks, false);
  std::vector<std::string> block_tablejump_tokens(n_blocks);
  absl::btree_set<std::string> tablejump_label_tokens;
  absl::btree_map<std::string, size_t> token_to_block;

  for (size_t b = 0; b < n_blocks; ++b) {
    const RtlBasicBlock& blk = pre_cfg.rpo_blocks[b];
    if (blk.has_label) {
      block_needs_label[b] = true;
    }
    bool ends_with_uncond = false;
    if (!blk.instructions.empty() && !is_note_blocks[b].back()) {
      const RtlExpr& last_pat = parsed_blocks[b].back().pattern;
      ends_with_uncond = IsUncondJumpOrReturnOrTableJumpTopExpr(last_pat);
      if (IsTableJumpExpr(last_pat)) {
        std::string tbl_tok = ExtractTablejumpLabelTokenAst(last_pat);
        if (!tbl_tok.empty()) {
          block_tablejump_tokens[b] = tbl_tok;
          tablejump_label_tokens.insert(tbl_tok);
        }
        for (size_t t : blk.addr_vec_targets) {
          block_needs_label[t] = true;
        }
      } else if (IsJumpPatternAst(last_pat)) {
        std::vector<std::string> refs;
        CollectLabelRefTokensInExpr(last_pat, &refs);
        if (!refs.empty() && !blk.successors.empty()) {
          size_t target_b = blk.successors[0];
          if (blk.successors.size() >= 2 && blk.successors[0] == b + 1) {
            target_b = blk.successors[1];
          }
          block_needs_label[target_b] = true;
          token_to_block.try_emplace(refs[0], target_b);
        }
      }
    }
    for (size_t s : blk.successors) {
      if (s != b + 1 || ends_with_uncond) {
        block_needs_label[s] = true;
      }
    }
  }
  for (size_t b = 0; b < n_blocks; ++b) {
    const RtlBasicBlock& blk = pre_cfg.rpo_blocks[b];
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      if (is_note_blocks[b][i]) continue;
      if (i + 1 == blk.instructions.size() && blk.successors.empty() &&
          IsJumpPatternAst(parsed_blocks[b][i].pattern)) {
        continue;
      }
      std::vector<std::string> refs;
      CollectLabelRefTokensInExpr(parsed_blocks[b][i].pattern, &refs);
      for (const RtlRegNote& note : parsed_blocks[b][i].reg_notes) {
        CollectLabelRefTokensInExpr(note.datum, &refs);
      }
      for (const std::string& tok : refs) {
        if (tablejump_label_tokens.contains(tok) || token_to_block.contains(tok)) {
          continue;
        }
        std::string_view num_part = tok;
        if (!num_part.empty() && num_part[0] == 'L') {
          num_part.remove_prefix(1);
        }
        size_t idx = 0;
        if (absl::SimpleAtoi(num_part, &idx) && idx < n_blocks) {
          size_t target_b = (idx + 1 < n_blocks && !block_needs_label[idx]) ? idx + 1 : idx;
          block_needs_label[target_b] = true;
          token_to_block.try_emplace(tok, target_b);
        }
      }
    }
  }

  // Step 3: Emit linearized chain nodes mirroring `MaterializeFromCfg`
  // (`gcc_context.cc:2990, 3165-3385`).
  out->nodes.clear();
  out->rpo_block_label_node.assign(n_blocks, -1);

  auto push_node = [&](ChainNode node) -> int {
    const int idx = static_cast<int>(out->nodes.size());
    node.suid = idx + 1;
    out->nodes.push_back(std::move(node));
    return idx;
  };

  // Entry `NOTE_INSN_FUNCTION_BEG` (`gcc_context.cc:2990`).
  {
    ChainNode beg_note;
    beg_note.kind = ChainNodeKind::kNote;
    beg_note.is_function_beg_note = true;
    push_node(std::move(beg_note));
  }

  absl::btree_map<std::string, int> tablejump_token_to_uid;

  for (size_t b = 0; b < n_blocks; ++b) {
    const RtlBasicBlock& blk = pre_cfg.rpo_blocks[b];
    if (block_needs_label[b] || blk.has_unreachable_entry_label) {
      ChainNode lbl;
      lbl.kind = ChainNodeKind::kCodeLabel;
      lbl.orig_rpo_block = b;
      lbl.label_for_rpo_block = b;
      const int lbl_idx = push_node(std::move(lbl));
      if (block_needs_label[b]) {
        out->rpo_block_label_node[b] = lbl_idx;
      }
    }
    bool emitted_uncond_or_ret = false;
    bool emitted_any_jump = false;
    absl::btree_set<int> entry_word_copied_arg_regs;
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      if (is_note_blocks[b][i]) {
        ChainNode note_node;
        note_node.kind = ChainNodeKind::kNote;
        note_node.orig_rpo_block = b;
        note_node.orig_insn_idx = i;
        note_node.loop_note = loop_note_blocks[b][i];
        note_node.pn = std::move(parsed_blocks[b][i]);
        push_node(std::move(note_node));
        continue;
      }
      const RtlPatternAndNotes& pn = parsed_blocks[b][i];
      // Narrow-arg `NOTE_INSN_DELETED` is emitted ONLY when `b == 0 && pass == kCombine`
      // (`gcc_context.cc:3175-3195`), never for `kFlow`.
      if (b == 0 && pre_cfg.pass == RtlPassKind::kCombine && pn.pattern.IsSet() &&
          pn.pattern.SetDest().IsReg() && pn.pattern.SetSrc().IsReg()) {
        const RtlExpr& d = pn.pattern.SetDest();
        const RtlExpr& s = pn.pattern.SetSrc();
        const int sr = s.RegNo();
        if (sr >= 4 && sr <= 7) {
          if (s.mode == RtlMachineMode::kSi || s.mode == RtlMachineMode::kDi) {
            entry_word_copied_arg_regs.insert(sr);
          } else if ((d.mode == RtlMachineMode::kQi || d.mode == RtlMachineMode::kHi) &&
                     (s.mode == RtlMachineMode::kQi || s.mode == RtlMachineMode::kHi) &&
                     !entry_word_copied_arg_regs.contains(sr)) {
            ChainNode del_note;
            del_note.kind = ChainNodeKind::kNote;
            del_note.orig_rpo_block = b;
            push_node(std::move(del_note));
            entry_word_copied_arg_regs.insert(sr);
          }
        }
      }

      ChainNode node;
      node.orig_rpo_block = b;
      node.orig_insn_idx = i;
      const bool is_call = pn.has_explicit_call_fusage || IsCallPatternAst(pn.pattern);
      const bool is_jump = !is_call && IsJumpPatternAst(pn.pattern);
      if (is_call) {
        node.kind = ChainNodeKind::kCallInsn;
      } else if (is_jump) {
        node.kind = ChainNodeKind::kJumpInsn;
        emitted_any_jump = true;
        if (IsUncondJumpOrReturnOrTableJumpTopExpr(pn.pattern)) {
          emitted_uncond_or_ret = true;
        }
        if (i + 1 == blk.instructions.size() && !IsTableJumpExpr(pn.pattern) &&
            !blk.successors.empty()) {
          std::vector<std::string> refs;
          CollectLabelRefTokensInExpr(pn.pattern, &refs);
          if (!refs.empty()) {
            size_t target_b = blk.successors[0];
            if (blk.successors.size() >= 2 && blk.successors[0] == b + 1) {
              target_b = blk.successors[1];
            }
            node.jump_target_rpo_block = target_b;
          }
        }
      } else {
        node.kind = ChainNodeKind::kInsn;
      }
      node.pn = std::move(parsed_blocks[b][i]);
      push_node(std::move(node));
    }

    // Synthesize explicit unconditional jump when sole successor != b + 1
    // (`gcc_context.cc:3333-3342`). Label target UID is bound in Step 3b.
    if (!emitted_uncond_or_ret && !emitted_any_jump && blk.successors.size() == 1 &&
        blk.successors[0] != b + 1 && block_needs_label[blk.successors[0]]) {
      ChainNode jmp;
      jmp.kind = ChainNodeKind::kJumpInsn;
      jmp.orig_rpo_block = b;
      jmp.synthesized_uncond_jump = true;
      jmp.jump_target_rpo_block = blk.successors[0];
      jmp.pn.pattern = RtlExpr::MakeSet(RtlExpr::MakePc(), RtlExpr::MakeLabelRef(0));
      push_node(std::move(jmp));
      emitted_uncond_or_ret = true;
    }
    if (emitted_uncond_or_ret || blk.has_trailing_barrier) {
      ChainNode bar;
      bar.kind = ChainNodeKind::kBarrier;
      bar.orig_rpo_block = b;
      push_node(std::move(bar));
    }
    if (!block_tablejump_tokens[b].empty()) {
      ChainNode tbl_lbl;
      tbl_lbl.kind = ChainNodeKind::kCodeLabel;
      tbl_lbl.is_tablejump_label = true;
      const int tbl_lbl_idx = push_node(std::move(tbl_lbl));
      tablejump_token_to_uid.try_emplace(block_tablejump_tokens[b], out->nodes[tbl_lbl_idx].suid);

      ChainNode av;
      av.kind = ChainNodeKind::kAddrVecJump;
      av.addr_vec_target_rpo_blocks =
          !blk.addr_vec_targets.empty() ? blk.addr_vec_targets : blk.successors;
      push_node(std::move(av));

      ChainNode bar;
      bar.kind = ChainNodeKind::kBarrier;
      push_node(std::move(bar));
    }
  }

  // Step 3b: Resolve every `LABEL_REF` (and `CODE_LABEL` inside `REG_LABEL`) to
  // its unique materialized label UID (`gcc_context.cc:3146-3220, 3333-3342`).
  ResolveChainLabelRefs(pre_cfg, token_to_block, tablejump_label_tokens, tablejump_token_to_uid,
                        out);

  // Step 4: Resolve function-wide LIFO `REG_LIBCALL` <-> `REG_RETVAL` pairs
  // (`gcc_context.cc:3426-3449`).
  std::vector<int> open_libcalls;
  for (int idx = 0; idx < static_cast<int>(out->nodes.size()); ++idx) {
    ChainNode& node = out->nodes[idx];
    if (!node.IsRealInsn() || node.kind == ChainNodeKind::kAddrVecJump) {
      continue;
    }
    for (const RtlRegNote& note : node.pn.reg_notes) {
      if (note.list_op != RtlOp::kInsnList) {
        continue;
      }
      if (note.kind == RtlMachineMode::kRegLibcall) {
        open_libcalls.push_back(idx);
      } else if (note.kind == RtlMachineMode::kRegRetval) {
        if (!open_libcalls.empty()) {
          node.libcall_start_node = open_libcalls.back();
          open_libcalls.pop_back();
        } else {
          node.libcall_start_node = idx;
        }
      }
    }
  }

  return absl::OkStatus();
}

// Mirrors `flow.c:765-792` (`uses_reg_or_mem` for computed-jump detection).
bool UsesRegOrMemExpr(const RtlExpr& expr) {
  if (expr.op == RtlOp::kReg) {
    return true;
  }
  if (expr.op == RtlOp::kMem) {
    const bool is_constant_pool_mem = !expr.children.empty() &&
                                      expr.children[0].op == RtlOp::kSymbolRef &&
                                      expr.children[0].flags.unchanging;
    if (!is_constant_pool_mem) {
      return true;
    }
  }
  for (const RtlExpr& ch : expr.children) {
    if (UsesRegOrMemExpr(ch)) {
      return true;
    }
  }
  return false;
}

bool IsComputedJumpExpr(const RtlExpr& pat) {
  if (pat.IsParallel()) {
    for (const RtlExpr& elem : pat.children) {
      if (elem.op == RtlOp::kUse && !elem.children.empty() &&
          elem.children[0].op == RtlOp::kLabelRef) {
        return false;
      }
    }
    for (const RtlExpr& elem : pat.children) {
      if (elem.IsSet() && elem.SetDest().op == RtlOp::kPc && UsesRegOrMemExpr(elem.SetSrc())) {
        return true;
      }
    }
    return false;
  }
  return pat.IsSet() && pat.SetDest().op == RtlOp::kPc && UsesRegOrMemExpr(pat.SetSrc());
}

bool IsSimpleUncondJumpExpr(const RtlExpr& pat) {
  return pat.IsSet() && pat.SetDest().op == RtlOp::kPc && pat.SetSrc().op == RtlOp::kLabelRef;
}

int NextInChain(const LinearFlowProgram& prog, int idx) {
  const int n_nodes = static_cast<int>(prog.nodes.size());
  for (int cur = idx + 1; cur < n_nodes; ++cur) {
    if (!prog.nodes[cur].is_unlinked) {
      return cur;
    }
  }
  return -1;
}

int PrevInChain(const LinearFlowProgram& prog, int idx) {
  for (int cur = idx - 1; cur >= 0; --cur) {
    if (!prog.nodes[cur].is_unlinked) {
      return cur;
    }
  }
  return -1;
}

// Mirrors `jump.c:3393-3456` (`delete_insn`) when called on a `BARRIER` at
// `optimize > 0`: unlinks `bar_idx` and (via a single `if`, never `while`,
// matching `jump.c:3429-3433`) at most ONE immediately following non-deleted
// `BARRIER`.
void DeleteBarrierLikeJumpDeleteInsn(LinearFlowProgram* prog, int bar_idx) {
  if (bar_idx < 0 || bar_idx >= static_cast<int>(prog->nodes.size()) ||
      prog->nodes[bar_idx].is_deleted) {
    return;
  }
  prog->nodes[bar_idx].is_deleted = true;
  prog->nodes[bar_idx].is_unlinked = true;
  const int next_idx = NextInChain(*prog, bar_idx);
  if (next_idx >= 0 && !prog->nodes[next_idx].is_deleted &&
      prog->nodes[next_idx].kind == ChainNodeKind::kBarrier) {
    prog->nodes[next_idx].is_deleted = true;
    prog->nodes[next_idx].is_unlinked = true;
  }
}

struct PartitionOptions {
  bool validate_propagate_loop_depth = true;
  absl::btree_set<size_t>* pruned_unreachable_blocks = nullptr;
  absl::btree_set<size_t>* deleted_redundant_jumps = nullptr;
};

// Mirrors `flow.c:476-506, 522-729` (`find_basic_blocks` reachability,
// `LABEL_REFS` wiring, fake reachability, unreachable block deletion, and
// redundant jump-around-deleted-block removal).
absl::Status WireReachableEdgesAndPruneUnreachableBlocks(
    LinearFlowProgram* prog, int* deleted_gcc_blocks_out,
    absl::btree_set<size_t>* pruned_unreachable_blocks,
    absl::btree_set<size_t>* deleted_redundant_jumps) {
  *deleted_gcc_blocks_out = 0;
  const int n_bb = static_cast<int>(prog->gcc_blocks.size());
  const int n_nodes = static_cast<int>(prog->nodes.size());
  if (n_bb <= 0) {
    return absl::OkStatus();
  }

  absl::btree_map<int, int> suid_to_bb;
  for (int idx = 0; idx < n_nodes; ++idx) {
    if (!prog->nodes[idx].is_deleted && prog->nodes[idx].kind == ChainNodeKind::kCodeLabel &&
        prog->nodes[idx].block_num >= 0) {
      suid_to_bb[prog->nodes[idx].suid] = prog->nodes[idx].block_num;
    }
  }

  // `flow.c:476-481, 499-501`: labels referenced by `REG_LABEL` notes stay live.
  absl::btree_set<int> label_value_bbs;
  for (const ChainNode& node : prog->nodes) {
    if (!node.IsRealInsn() || node.kind == ChainNodeKind::kAddrVecJump) {
      continue;
    }
    for (const RtlRegNote& note : node.pn.reg_notes) {
      if (note.kind == RtlMachineMode::kRegLabel && note.datum.op == RtlOp::kCodeLabel &&
          !note.datum.generic_items.empty() &&
          note.datum.generic_items[0].kind == RtlExpr::GenericItem::Kind::kInt) {
        if (auto it = suid_to_bb.find(static_cast<int>(note.datum.generic_items[0].int_val));
            it != suid_to_bb.end()) {
          label_value_bbs.insert(it->second);
        }
      }
    }
  }

  auto add_edge = [&](int b, int target_bb) {
    if (b < 0 || b >= n_bb || target_bb < 0 || target_bb >= n_bb) {
      return;
    }
    auto& out_t = prog->gcc_blocks[b].jump_target_blocks;
    if (std::find(out_t.begin(), out_t.end(), target_bb) == out_t.end()) {
      out_t.push_back(target_bb);
    }
    auto& in_f = prog->gcc_blocks[target_bb].label_ref_from_blocks;
    if (std::find(in_f.begin(), in_f.end(), b) == in_f.end()) {
      in_f.push_back(b);
    }
  };

  // Collect raw outgoing jump targets per block and apply `flow.c:535-574`
  // computed-jump `mark_label_ref` before the reachability fixed point.
  std::vector<std::vector<int>> raw_jump_targets(static_cast<size_t>(n_bb));
  auto add_raw_target = [&](int b, int target_bb) {
    if (target_bb < 0 || target_bb >= n_bb) {
      return;
    }
    auto& out_t = raw_jump_targets[b];
    if (std::find(out_t.begin(), out_t.end(), target_bb) == out_t.end()) {
      out_t.push_back(target_bb);
    }
  };
  for (int b = 0; b < n_bb; ++b) {
    const int end_idx = prog->gcc_blocks[b].end_node;
    if (end_idx < 0 || prog->nodes[end_idx].is_deleted) {
      continue;
    }
    const ChainNode& end_node = prog->nodes[end_idx];
    if (end_node.kind == ChainNodeKind::kJumpInsn) {
      if (IsTableJumpExpr(end_node.pn.pattern)) {
        // Tablejump `(use (label_ref L_tbl))` links to the immediately following
        // non-deleted `CODE_LABEL + ADDR_VEC` GCC block (`flow.c:803-850`).
        for (int s = end_idx + 1; s < n_nodes; ++s) {
          const ChainNode& sn = prog->nodes[s];
          if (sn.is_deleted) {
            continue;
          }
          if (sn.kind == ChainNodeKind::kCodeLabel && sn.is_tablejump_label) {
            add_raw_target(b, sn.block_num);
            break;
          }
          if (sn.kind != ChainNodeKind::kBarrier && sn.kind != ChainNodeKind::kNote) {
            break;
          }
        }
      } else {
        // Mirrors `flow.c:614-615, 803-853` (`mark_label_ref`): walk every
        // resolved `LABEL_REF` inside `PATTERN(end_node)` via `suid_to_bb`.
        end_node.pn.pattern.Visit([&](const RtlExpr& expr) {
          if (expr.op == RtlOp::kLabelRef && expr.children.empty()) {
            if (auto it = suid_to_bb.find(static_cast<int>(expr.int_val)); it != suid_to_bb.end()) {
              add_raw_target(b, it->second);
            }
          }
        });
      }
      // `flow.c:535-574`: every computed `JUMP_INSN` marks `label_value_list`
      // targets onto `LABEL_REFS` before the reachability loop (affecting fake
      // `basic_block_drops_in` at `flow.c:627-631` even if `b` is unreachable).
      if (IsComputedJumpExpr(end_node.pn.pattern)) {
        for (int lb : label_value_bbs) {
          add_edge(b, lb);
          add_raw_target(b, lb);
        }
      }
    } else if (end_node.kind == ChainNodeKind::kAddrVecJump) {
      for (size_t rpo_t : end_node.addr_vec_target_rpo_blocks) {
        if (rpo_t < prog->rpo_block_label_node.size() && prog->rpo_block_label_node[rpo_t] >= 0 &&
            !prog->nodes[prog->rpo_block_label_node[rpo_t]].is_deleted) {
          add_raw_target(b, prog->nodes[prog->rpo_block_label_node[rpo_t]].block_num);
        }
      }
    }
  }

  // `flow.c:597-617`: fixed-point reachability + `LABEL_REFS` edge wiring.
  std::vector<uint8_t> block_live(static_cast<size_t>(n_bb), 0);
  std::vector<uint8_t> block_marked(static_cast<size_t>(n_bb), 0);
  block_live[0] = 1;
  for (int lb : label_value_bbs) {
    if (lb >= 0 && lb < n_bb) {
      block_live[lb] = 1;
    }
  }
  bool something_marked = true;
  while (something_marked) {
    something_marked = false;
    for (int b = 0; b < n_bb; ++b) {
      if (block_live[b] != 0 && block_marked[b] == 0) {
        block_marked[b] = 1;
        something_marked = true;
        if (b + 1 < n_bb && prog->gcc_blocks[b + 1].drops_in) {
          block_live[b + 1] = 1;
        }
        for (int target_bb : raw_jump_targets[b]) {
          block_live[target_bb] = 1;
          add_edge(b, target_bb);
        }
      }
    }
  }

  // `flow.c:627-631`: fake drop-in for live-but-unreferenced preserved/REG_LABEL blocks.
  for (int b = 1; b < n_bb; ++b) {
    const int head_idx = prog->gcc_blocks[b].head_node;
    if (block_live[b] != 0 && !prog->gcc_blocks[b].drops_in && head_idx >= 0 &&
        !prog->nodes[head_idx].is_deleted &&
        prog->nodes[head_idx].kind == ChainNodeKind::kCodeLabel &&
        prog->gcc_blocks[b].label_ref_from_blocks.empty()) {
      prog->gcc_blocks[b].drops_in = true;
    }
  }

  // `flow.c:638-729`: delete unreachable blocks and no-op jumps around them.
  int deleted_gcc_blocks = 0;
  for (int b = 0; b < n_bb; ++b) {
    if (block_live[b] != 0) {
      continue;
    }
    ++deleted_gcc_blocks;
    const int head_idx = prog->gcc_blocks[b].head_node;
    const int end_idx = prog->gcc_blocks[b].end_node;

    // `flow.c:653-668`: physically unlink interior non-note insns (`flow_delete_insn`).
    if (head_idx != end_idx) {
      for (int idx = NextInChain(*prog, head_idx); idx >= 0 && idx != end_idx;
           idx = NextInChain(*prog, idx)) {
        if (prog->nodes[idx].is_deleted || prog->nodes[idx].kind == ChainNodeKind::kNote) {
          continue;
        }
        if (prog->nodes[idx].kind == ChainNodeKind::kBarrier) {
          return absl::InvalidArgumentError("flow.c:662 abort: BARRIER inside unreachable block");
        }
        if (pruned_unreachable_blocks != nullptr && prog->nodes[idx].orig_rpo_block.has_value()) {
          pruned_unreachable_blocks->insert(*prog->nodes[idx].orig_rpo_block);
        }
        prog->nodes[idx].is_deleted = true;
        prog->nodes[idx].is_unlinked = true;
      }
    }
    // `flow.c:669-688`: convert head and end in place to `NOTE_INSN_DELETED`
    // (staying linked in the chain as notes, `is_unlinked = false`).
    for (int boundary_idx : {head_idx, end_idx}) {
      if (boundary_idx < 0 || boundary_idx >= n_nodes) {
        continue;
      }
      ChainNode& bnode = prog->nodes[boundary_idx];
      if (!bnode.is_deleted && bnode.kind != ChainNodeKind::kNote) {
        if (bnode.kind == ChainNodeKind::kBarrier) {
          return absl::InvalidArgumentError("flow.c:674/684 abort: BARRIER as block head/end");
        }
        if (pruned_unreachable_blocks != nullptr && bnode.orig_rpo_block.has_value()) {
          pruned_unreachable_blocks->insert(*bnode.orig_rpo_block);
        }
        bnode.is_deleted = true;
      }
    }
    // `flow.c:694-696`: delete immediately following `BARRIER` via `jump.c:delete_insn`.
    const int after_end = NextInChain(*prog, end_idx);
    if (after_end >= 0 && !prog->nodes[after_end].is_deleted &&
        prog->nodes[after_end].kind == ChainNodeKind::kBarrier) {
      DeleteBarrierLikeJumpDeleteInsn(prog, after_end);
    }

    // `flow.c:702-728`: delete a `simplejump_p` around deleted unreachable blocks.
    if (b > 0 && block_live[b - 1] != 0) {
      for (int j = b + 1; j < n_bb; ++j) {
        if (block_live[j] != 0) {
          const int prev_end = prog->gcc_blocks[b - 1].end_node;
          if (prev_end >= 0 && !prog->nodes[prev_end].is_deleted &&
              prog->nodes[prev_end].kind == ChainNodeKind::kJumpInsn &&
              IsSimpleUncondJumpExpr(prog->nodes[prev_end].pn.pattern)) {
            const int target_uid =
                static_cast<int>(prog->nodes[prev_end].pn.pattern.SetSrc().int_val);
            if (auto it = suid_to_bb.find(target_uid); it != suid_to_bb.end() && it->second == j) {
              prog->nodes[prev_end].is_deleted = true;
              if (deleted_redundant_jumps != nullptr &&
                  prog->nodes[prev_end].orig_rpo_block.has_value()) {
                deleted_redundant_jumps->insert(*prog->nodes[prev_end].orig_rpo_block);
              }
              const int after_jmp = NextInChain(*prog, prev_end);
              if (after_jmp < 0 || prog->nodes[after_jmp].is_deleted ||
                  prog->nodes[after_jmp].kind != ChainNodeKind::kBarrier) {
                return absl::InvalidArgumentError(
                    "flow.c:722 abort: redundant simplejump not immediately followed by BARRIER");
              }
              DeleteBarrierLikeJumpDeleteInsn(prog, after_jmp);
            }
          }
          break;
        }
      }
    }
  }
  *deleted_gcc_blocks_out = deleted_gcc_blocks;
  return absl::OkStatus();
}

// Mirrors `flow.c:434-757` (`find_basic_blocks` block partitioning, loop depth,
// `drops_in`, reachability, unreachable block deletion, `LABEL_REFS` wiring, and
// pathological `deleted > 200` second-pass restart).
absl::Status PartitionGccBasicBlocks(LinearFlowProgram* prog, PartitionOptions opts = {}) {
  for (int pass = 1; pass <= 2; ++pass) {
    prog->gcc_blocks.clear();
    ChainNodeKind prev_kind = ChainNodeKind::kJumpInsn;
    int cur_bb = -1;
    int depth = 1;

    for (int idx = 0; idx < static_cast<int>(prog->nodes.size()); ++idx) {
      ChainNode& node = prog->nodes[idx];
      if (node.is_unlinked) {
        node.block_num = -1;
        continue;
      }
      if (node.kind == ChainNodeKind::kNote || node.is_deleted) {
        if (!node.is_deleted && node.loop_note.has_value()) {
          if (*node.loop_note == RtlLoopNoteKind::kLoopBeg) {
            ++depth;
          } else if (*node.loop_note == RtlLoopNoteKind::kLoopEnd) {
            --depth;
            if (opts.validate_propagate_loop_depth && depth < 1) {
              return absl::InvalidArgumentError(
                  "Unbalanced NOTE_INSN_LOOP_END drops loop_depth below 1");
            }
          }
        }
        node.block_num = cur_bb;
        continue;
      }
      const bool is_real =
          (node.kind == ChainNodeKind::kInsn || node.kind == ChainNodeKind::kJumpInsn ||
           node.kind == ChainNodeKind::kCallInsn || node.kind == ChainNodeKind::kAddrVecJump);
      if (node.kind == ChainNodeKind::kCodeLabel ||
          (is_real &&
           (prev_kind == ChainNodeKind::kJumpInsn || prev_kind == ChainNodeKind::kAddrVecJump ||
            prev_kind == ChainNodeKind::kBarrier))) {
        FlowBasicBlock bb;
        bb.head_node = idx;
        bb.end_node = idx;
        bb.loop_depth = depth;
        prog->gcc_blocks.push_back(std::move(bb));
        cur_bb = static_cast<int>(prog->gcc_blocks.size()) - 1;
      } else if (is_real && cur_bb >= 0) {
        prog->gcc_blocks[cur_bb].end_node = idx;
        prog->gcc_blocks[cur_bb].loop_depth = depth;
      }
      node.block_num = cur_bb;
      prev_kind = node.kind;
    }

    const int n_bb = static_cast<int>(prog->gcc_blocks.size());
    for (int b = 0; b < n_bb; ++b) {
      int p = PrevInChain(*prog, prog->gcc_blocks[b].head_node);
      while (p >= 0 && (prog->nodes[p].kind == ChainNodeKind::kNote || prog->nodes[p].is_deleted)) {
        p = PrevInChain(*prog, p);
      }
      prog->gcc_blocks[b].drops_in = (p >= 0 && prog->nodes[p].kind != ChainNodeKind::kBarrier);
    }

    int deleted_gcc_blocks = 0;
    if (absl::Status st = WireReachableEdgesAndPruneUnreachableBlocks(
            prog, &deleted_gcc_blocks, opts.pruned_unreachable_blocks,
            opts.deleted_redundant_jumps);
        !st.ok()) {
      return st;
    }
    // `flow.c:746-756`: pathological >200 deleted blocks triggers a second pass.
    if (pass == 1 && deleted_gcc_blocks > 200) {
      continue;
    }
    break;
  }

  if (!opts.validate_propagate_loop_depth) {
    return absl::OkStatus();
  }

  // Validate `propagate_block` trailing-note forward extension + full backward
  // loop-depth traversal (`flow.c:1396-1404, 1446-1454`).
  const int n_bb = static_cast<int>(prog->gcc_blocks.size());
  for (int b = 0; b < n_bb; ++b) {
    int ld = prog->gcc_blocks[b].loop_depth;
    int last = prog->gcc_blocks[b].end_node;
    while (true) {
      const int nxt = NextInChain(*prog, last);
      if (nxt < 0 ||
          (prog->nodes[nxt].kind != ChainNodeKind::kNote && !prog->nodes[nxt].is_deleted)) {
        break;
      }
      last = nxt;
      if (!prog->nodes[last].is_deleted && prog->nodes[last].loop_note.has_value()) {
        if (*prog->nodes[last].loop_note == RtlLoopNoteKind::kLoopBeg) {
          ++ld;
        } else if (*prog->nodes[last].loop_note == RtlLoopNoteKind::kLoopEnd) {
          --ld;
        }
      }
    }
    for (int idx = last; idx >= prog->gcc_blocks[b].head_node; idx = PrevInChain(*prog, idx)) {
      if (!prog->nodes[idx].is_deleted && prog->nodes[idx].kind == ChainNodeKind::kNote &&
          prog->nodes[idx].loop_note.has_value()) {
        if (*prog->nodes[idx].loop_note == RtlLoopNoteKind::kLoopEnd) {
          ++ld;
        } else if (*prog->nodes[idx].loop_note == RtlLoopNoteKind::kLoopBeg) {
          --ld;
        }
        if (ld <= 0) {
          return absl::InvalidArgumentError("Unbalanced loop notes cause loop_depth == 0");
        }
      }
    }
  }

  return absl::OkStatus();
}

// =============================================================================
// `-O1/-O2/-O3` `flow.c` Core (`dead_or_set_p`, `insn_dead_p`, `libcall_dead_p`,
// `mark_set_1`, `mark_used_regs`, `propagate_block`, `life_analysis`)
// =============================================================================

struct FlowState {
  FlowDispatchMode mode = FlowDispatchMode::kGranularPropagateBlock;
  int nregs = kMipsFirstUserPseudoRegister;
  bool gp64 = false;
  bool fp64 = false;
  RtlMachineMode pmode = RtlMachineMode::kSi;
  MipsTargetConfig mips_cfg;
  HardRegSet call_used_set;
  HardRegSet elim_reg_set;
  bool sp_live_at_func_exit = true;
  bool sp_live_at_return = true;

  std::vector<int> reg_n_refs;
  std::vector<int> reg_n_sets;
  std::vector<int> reg_n_deaths;
  std::vector<int> reg_live_length;
  std::vector<int> reg_n_calls_crossed;
  std::vector<int> reg_basic_block;
  std::vector<uint8_t> regs_ever_live;
  std::vector<DeletedInsnEvent> deleted_insns;
};

// Mirrors `rtlanal.c:1121-1203` (`dead_or_set_regno_p`), including
// `find_regno_fusage(insn, CLOBBER, test_regno)` and strict word-count
// equality on `SUBREG` dest unwrapping (`1154-1159, 1182-1187`).
bool DeadOrSetRegnoP(const RtlPatternAndNotes& pn, bool is_call, int test_regno, bool gp64,
                     bool fp64) {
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

  auto matches_dest = [&](const RtlExpr& body, bool allow_clobber) -> bool {
    if (body.op != RtlOp::kSet && !(allow_clobber && body.op == RtlOp::kClobber)) {
      return false;
    }
    if (body.children.empty()) {
      return false;
    }
    const RtlExpr* dest = &body.children[0];
    if (dest->IsSubreg() && !dest->children.empty() &&
        RegWordsSize(dest->mode, gp64) == RegWordsSize(dest->children[0].mode, gp64)) {
      dest = &dest->children[0];
    }
    if (!dest->IsReg()) {
      return false;
    }
    const int regno = dest->RegNo();
    const int endregno = (regno >= kMipsFirstPseudoRegister)
                             ? (regno + 1)
                             : (regno + MipsHardRegNregs(regno, dest->mode, gp64, fp64));
    return test_regno >= regno && test_regno < endregno;
  };

  if (pn.pattern.IsSet()) {
    return matches_dest(pn.pattern, /*allow_clobber=*/false);
  }
  if (pn.pattern.IsParallel() && !pn.pattern.children.empty()) {
    for (size_t i = pn.pattern.children.size(); i > 0; --i) {
      if (matches_dest(pn.pattern.children[i - 1], /*allow_clobber=*/true)) {
        return true;
      }
    }
  }
  return false;
}

bool DeadOrSetP(const RtlPatternAndNotes& pn, bool is_call, const RtlExpr& reg_expr, bool gp64,
                bool fp64) {
  if (!reg_expr.IsReg()) {
    return false;
  }
  const int regno = reg_expr.RegNo();
  const int last_regno = (regno >= kMipsFirstPseudoRegister)
                             ? regno
                             : (regno + MipsHardRegNregs(regno, reg_expr.mode, gp64, fp64) - 1);
  for (int r = regno; r <= last_regno; ++r) {
    if (!DeadOrSetRegnoP(pn, is_call, r, gp64, fp64)) {
      return false;
    }
  }
  return true;
}

// Mirrors `flow.c:1705-1796` (`insn_dead_p`).
bool InsnDeadP(const RtlExpr& pat, const RegBitSet& needed,
               const std::optional<RtlExpr>& last_mem_set, bool gp64, bool fp64, bool call_ok) {
  if (pat.IsSet()) {
    if (!call_ok && pat.SetSrc().op == RtlOp::kCall) {
      return false;
    }
    const RtlExpr* r = &pat.SetDest();
    if (r->IsMem() && last_mem_set.has_value() && !r->flags.volatil &&
        RtxEqualP(*r, *last_mem_set)) {
      return true;
    }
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
    for (size_t i = pat.children.size(); i > 0; --i) {
      const RtlExpr& elt = pat.children[i - 1];
      if (elt.op == RtlOp::kClobber || elt.op == RtlOp::kUse) {
        continue;
      }
      if (!InsnDeadP(elt, needed, last_mem_set, gp64, fp64, call_ok)) {
        return false;
      }
    }
    return true;
  }
  return false;
}

// Mirrors `flow.c:1813-1861` (`libcall_dead_p`).
bool LibcallDeadP(const LinearFlowProgram& prog, int insn_idx, const RegBitSet& needed,
                  const std::optional<RtlExpr>& last_mem_set) {
  const ChainNode& node = prog.nodes[insn_idx];
  const RtlExpr& x = node.pn.pattern;
  if (x.IsSet()) {
    if (x.SetSrc().IsReg()) {
      int call_idx = node.libcall_start_node;
      if (call_idx < 0) {
        return false;
      }
      while (call_idx < insn_idx && (prog.nodes[call_idx].is_deleted ||
                                     prog.nodes[call_idx].kind != ChainNodeKind::kCallInsn)) {
        ++call_idx;
      }
      if (call_idx >= insn_idx) {
        return false;
      }
      const RtlExpr* call_pat = &prog.nodes[call_idx].pn.pattern;
      if (call_pat->IsParallel()) {
        const RtlExpr* call_set = nullptr;
        for (size_t i = call_pat->children.size(); i > 0; --i) {
          const RtlExpr& ch = call_pat->children[i - 1];
          if (ch.IsSet() && ch.SetSrc().op == RtlOp::kCall) {
            call_set = &ch;
            break;
          }
        }
        if (call_set == nullptr) {
          return false;
        }
        call_pat = call_set;
      }
      return InsnDeadP(*call_pat, needed, last_mem_set, prog.gp64, prog.fp64, /*call_ok=*/true);
    }
  }
  return true;
}

// Mirrors `flow.c:1933-2137` (`mark_set_1`).
void MarkSet1(FlowState* st, const RtlExpr& x, const RegBitSet& needed, RegBitSet* dead,
              RegBitSet* significant, bool final_pass, int loop_depth, int block_num,
              std::optional<RtlExpr>* last_mem_set, RtlPatternAndNotes* working_pn) {
  if (x.children.empty()) {
    return;
  }
  const RtlExpr* reg = &x.children[0];
  while (reg->IsSubreg() || reg->op == RtlOp::kZeroExtract || reg->op == RtlOp::kSignExtract ||
         reg->op == RtlOp::kStrictLowPart) {
    if (reg->children.empty()) {
      return;
    }
    reg = &reg->children[0];
  }

  // `flow.c:1964-1974`: update `last_mem_set`.
  if (reg->IsMem() || (reg->IsReg() && last_mem_set->has_value() &&
                       RegOverlapMentionedP(*reg, **last_mem_set, st->mips_cfg))) {
    last_mem_set->reset();
  }
  if (reg->IsMem() && !SideEffectsP(*reg) && !RegMentionedP(kMipsStackPointerRegno, *reg)) {
    *last_mem_set = *reg;
  }

  if (reg->IsReg()) {
    const int regno = reg->RegNo();
    if (regno >= 0 && regno < st->nregs && regno != kMipsFramePointerRegno &&
        regno != kMipsArgPointerRegno) {
      if (significant != nullptr) {
        significant->Set(regno);
      }
      dead->Set(regno);
      if (regno == kMipsStackPointerRegno) {
        return;
      }

      const int span = (regno < kMipsFirstPseudoRegister)
                           ? MipsHardRegNregs(regno, reg->mode, st->gp64, st->fp64)
                           : 1;
      bool some_needed = needed.Test(regno);
      bool all_needed = needed.Test(regno);
      for (int k = 1; k < span && regno + k < kMipsFirstPseudoRegister; ++k) {
        if (significant != nullptr) {
          significant->Set(regno + k);
        }
        dead->Set(regno + k);
        const bool bit_needed = needed.Test(regno + k);
        some_needed = some_needed || bit_needed;
        all_needed = all_needed && bit_needed;
      }

      if (final_pass) {
        if (regno < kMipsFirstPseudoRegister) {
          for (int k = 0; k < span && regno + k < kMipsFirstPseudoRegister; ++k) {
            st->regs_ever_live[regno + k] = 1;
            st->reg_n_sets[regno + k] += 1;
          }
        } else {
          if (st->reg_basic_block[regno] == kRegBlockUnknown) {
            st->reg_basic_block[regno] = block_num;
          } else if (st->reg_basic_block[regno] != block_num) {
            st->reg_basic_block[regno] = kRegBlockGlobal;
          }
          st->reg_n_sets[regno] += 1;
          st->reg_n_refs[regno] += loop_depth;
          st->reg_live_length[regno] += 1;
        }

        if (!all_needed) {
          if (!some_needed) {
            if (working_pn != nullptr) {
              PrependRegNote(&working_pn->reg_notes, RtlMachineMode::kRegUnused, *reg);
            }
            st->reg_n_deaths[regno] += 1;
          } else if (working_pn != nullptr) {
            for (int k = span - 1; k >= 0; --k) {
              if (regno + k >= kMipsFirstPseudoRegister) {
                continue;
              }
              if (!needed.Test(regno + k)) {
                PrependRegNote(&working_pn->reg_notes, RtlMachineMode::kRegUnused,
                               MakeGccHardReg(RawModeForMipsHardReg(regno + k, st->gp64, st->fp64),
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

// Mirrors `flow.c:1907-1928` (`mark_set_regs`).
void MarkSetRegs(FlowState* st, const RtlExpr& pat, const RegBitSet& needed, RegBitSet* dead,
                 RegBitSet* significant, bool final_pass, int loop_depth, int block_num,
                 std::optional<RtlExpr>* last_mem_set, RtlPatternAndNotes* working_pn) {
  if (pat.op == RtlOp::kSet || pat.op == RtlOp::kClobber) {
    MarkSet1(st, pat, needed, dead, significant, final_pass, loop_depth, block_num, last_mem_set,
             working_pn);
  } else if (pat.IsParallel()) {
    for (size_t i = pat.children.size(); i > 0; --i) {
      const RtlExpr& elem = pat.children[i - 1];
      if (elem.op == RtlOp::kSet || elem.op == RtlOp::kClobber) {
        MarkSet1(st, elem, needed, dead, significant, final_pass, loop_depth, block_num,
                 last_mem_set, working_pn);
      }
    }
  }
}

// Mirrors `flow.c:2337-2676` (`mark_used_regs`).
void MarkUsedRegs(FlowState* st, const RtlExpr& expr, const RegBitSet& needed, RegBitSet* live,
                  bool final_pass, int loop_depth, int block_num, bool is_call,
                  std::optional<RtlExpr>* last_mem_set, RtlPatternAndNotes* working_pn) {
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
        if (!x->children.empty() && x->children[0].IsMem() && !x->children[0].children.empty()) {
          MarkUsedRegs(st, x->children[0].children[0], needed, live, final_pass, loop_depth,
                       block_num, is_call, last_mem_set, working_pn);
        }
        return;

      case RtlOp::kMem:
        last_mem_set->reset();
        break;

      case RtlOp::kSubreg:
        if (x->children.empty()) {
          return;
        }
        x = &x->children[0];
        if (!x->IsReg()) {
          continue;
        }
        [[fallthrough]];

      case RtlOp::kReg: {
        const int regno = x->RegNo();
        if (regno < 0 || regno >= st->nregs) {
          return;
        }
        live->Set(regno);
        if (regno < kMipsFirstPseudoRegister) {
          if (regno == kMipsStackPointerRegno || regno == kMipsFramePointerRegno ||
              regno == kMipsArgPointerRegno) {
            if (!st->elim_reg_set.TestBit(regno)) {
              st->regs_ever_live[regno] = 1;
            }
            return;
          }
        }

        const int span = (regno < kMipsFirstPseudoRegister)
                             ? MipsHardRegNregs(regno, x->mode, st->gp64, st->fp64)
                             : 1;
        bool some_needed = needed.Test(regno);
        bool all_needed = needed.Test(regno);
        for (int k = 1; k < span && regno + k < kMipsFirstPseudoRegister; ++k) {
          live->Set(regno + k);
          const bool bit_needed = needed.Test(regno + k);
          some_needed = some_needed || bit_needed;
          all_needed = all_needed && bit_needed;
        }

        if (final_pass) {
          if (regno < kMipsFirstPseudoRegister) {
            for (int k = 0; k < span && regno + k < kMipsFirstPseudoRegister; ++k) {
              st->regs_ever_live[regno + k] = 1;
            }
          } else {
            if (st->reg_basic_block[regno] == kRegBlockUnknown) {
              st->reg_basic_block[regno] = block_num;
            } else if (st->reg_basic_block[regno] != block_num) {
              st->reg_basic_block[regno] = kRegBlockGlobal;
            }
            st->reg_n_refs[regno] += loop_depth;
          }

          if (!all_needed && working_pn != nullptr &&
              !DeadOrSetP(*working_pn, is_call, *x, st->gp64, st->fp64)) {
            if (regno < kMipsFirstPseudoRegister && span > 1) {
              for (int k = 0; k < span && regno + k < kMipsFirstPseudoRegister; ++k) {
                if (DeadOrSetRegnoP(*working_pn, is_call, regno + k, st->gp64, st->fp64)) {
                  some_needed = true;
                }
              }
            }
            if (!some_needed) {
              PrependRegNote(&working_pn->reg_notes, RtlMachineMode::kRegDead, *x);
              st->reg_n_deaths[regno] += 1;
            } else {
              for (int k = span - 1; k >= 0; --k) {
                if (regno + k >= kMipsFirstPseudoRegister) {
                  continue;
                }
                if (!needed.Test(regno + k) &&
                    !DeadOrSetRegnoP(*working_pn, is_call, regno + k, st->gp64, st->fp64)) {
                  PrependRegNote(
                      &working_pn->reg_notes, RtlMachineMode::kRegDead,
                      MakeGccHardReg(RawModeForMipsHardReg(regno + k, st->gp64, st->fp64),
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
            MarkUsedRegs(st, test_dst.children[0], needed, live, final_pass, loop_depth, block_num,
                         is_call, last_mem_set, working_pn);
          }
          x = &set_src;
          continue;
        }
        const RtlExpr* inner = &test_dst;
        bool mark_dest = false;
        while (inner->op == RtlOp::kStrictLowPart || inner->op == RtlOp::kZeroExtract ||
               inner->op == RtlOp::kSignExtract || inner->IsSubreg()) {
          if (inner->IsSubreg() && !inner->children.empty() &&
              !(RegWordsSize(inner->children[0].mode, st->gp64) >
                RegWordsSize(inner->mode, st->gp64))) {
            // Single-word mode change does not read old value (`flow.c:2599-2601`).
          } else {
            mark_dest = true;
          }
          if (inner->children.empty()) {
            break;
          }
          inner = &inner->children[0];
        }
        if (inner->IsReg() && inner->RegNo() != kMipsFramePointerRegno &&
            inner->RegNo() != kMipsArgPointerRegno) {
          MarkUsedRegs(st, set_src, needed, live, final_pass, loop_depth, block_num, is_call,
                       last_mem_set, working_pn);
          if (mark_dest) {
            x = &test_dst;
            continue;
          }
          return;
        }
        break;
      }

      case RtlOp::kReturn:
        // Verbatim `flow.c:2634-2639`: `case RETURN:` always checks
        // `!FRAME_POINTER_REQUIRED && flag_omit_frame_pointer` in all modes.
        if (st->sp_live_at_return) {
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
        MarkUsedRegs(st, child, needed, live, final_pass, loop_depth, block_num, is_call,
                     last_mem_set, working_pn);
      }
      return;
    }
    for (size_t i = x->children.size(); i > 1; --i) {
      MarkUsedRegs(st, x->children[i - 1], needed, live, final_pass, loop_depth, block_num, is_call,
                   last_mem_set, working_pn);
    }
    x = &x->children[0];
  }
}

// Mirrors `flow.c:1356-1696` (`propagate_block`).
void PropagateBlock(LinearFlowProgram* prog, FlowState* st, int bnum, RegBitSet* old_live,
                    bool final_pass, RegBitSet* significant) {
  const FlowBasicBlock& bb = prog->gcc_blocks[bnum];
  if (bb.head_node < 0 || bb.end_node < 0) {
    return;
  }

  int loop_depth = bb.loop_depth;
  std::optional<RtlExpr> last_mem_set;

  // Include trailing notes (and deleted-insn notes from `find_basic_blocks`)
  // after `end_node` (`flow.c:1396-1404`).
  int last = bb.end_node;
  while (last + 1 < static_cast<int>(prog->nodes.size()) &&
         (prog->nodes[last + 1].kind == ChainNodeKind::kNote || prog->nodes[last + 1].is_deleted)) {
    ++last;
    if (!prog->nodes[last].is_deleted && prog->nodes[last].loop_note.has_value()) {
      if (*prog->nodes[last].loop_note == RtlLoopNoteKind::kLoopBeg) {
        ++loop_depth;
      } else if (*prog->nodes[last].loop_note == RtlLoopNoteKind::kLoopEnd) {
        --loop_depth;
      }
    }
  }

  RegBitSet maxlive(st->nregs);
  if (final_pass) {
    maxlive = *old_live;
    for (size_t w = 0; w < old_live->words.size(); ++w) {
      uint64_t mask = old_live->words[w];
      while (mask != 0) {
        const int bit = __builtin_ctzll(mask);
        const int r = static_cast<int>(w * 64) + bit;
        if (r < st->nregs) {
          st->reg_basic_block[r] = kRegBlockGlobal;
        }
        mask &= (mask - 1);
      }
    }
  }

  RegBitSet dead(st->nregs);
  RegBitSet live(st->nregs);

  for (int idx = last;;) {
    int prev = idx - 1;
    ChainNode& node = prog->nodes[idx];

    if (node.kind == ChainNodeKind::kNote || node.is_deleted) {
      if (!node.is_deleted && node.loop_note.has_value()) {
        if (*node.loop_note == RtlLoopNoteKind::kLoopEnd) {
          ++loop_depth;
        } else if (*node.loop_note == RtlLoopNoteKind::kLoopBeg) {
          --loop_depth;
        }
      }
    } else if (node.IsRealInsn()) {
      const bool is_call = (node.kind == ChainNodeKind::kCallInsn);
      const bool has_retval = (node.libcall_start_node >= 0);
      const bool insn_dead_raw =
          (node.kind != ChainNodeKind::kAddrVecJump) &&
          InsnDeadP(node.pn.pattern, *old_live, last_mem_set, st->gp64, st->fp64,
                    /*call_ok=*/false);
      const bool insn_is_dead = insn_dead_raw && !node.insn_volatile;
      const bool libcall_is_dead =
          insn_is_dead && has_retval && LibcallDeadP(*prog, idx, *old_live, last_mem_set);

      if (final_pass && insn_is_dead) {
        const bool is_mem_redundant = node.pn.pattern.IsSet() && node.pn.pattern.SetDest().IsMem();
        const DeletedInsnReason reason =
            libcall_is_dead ? DeletedInsnReason::kDeadLibcallSpan
                            : (is_mem_redundant ? DeletedInsnReason::kRedundantMemStore
                                                : DeletedInsnReason::kDeadRegStore);
        node.is_deleted = true;
        if (node.orig_rpo_block.has_value() && node.orig_insn_idx.has_value()) {
          st->deleted_insns.push_back(DeletedInsnEvent{
              .block_idx = *node.orig_rpo_block,
              .insn_idx = *node.orig_insn_idx,
              .reason = reason,
          });
        }
        if (libcall_is_dead) {
          int first_lc = node.libcall_start_node;
          while (first_lc < idx && prog->nodes[first_lc].is_deleted) {
            ++first_lc;
          }
          for (int p = idx - 1; p >= first_lc; --p) {
            if (!prog->nodes[p].is_deleted) {
              prog->nodes[p].is_deleted = true;
              if (prog->nodes[p].orig_rpo_block.has_value() &&
                  prog->nodes[p].orig_insn_idx.has_value()) {
                st->deleted_insns.push_back(DeletedInsnEvent{
                    .block_idx = *prog->nodes[p].orig_rpo_block,
                    .insn_idx = *prog->nodes[p].orig_insn_idx,
                    .reason = DeletedInsnReason::kDeadLibcallSpan,
                });
              }
            }
          }
        }
        if (idx <= bb.head_node) break;
        idx = prev;
        continue;
      }

      dead.Clear();
      live.Clear();

      if (libcall_is_dead) {
        // `!final_pass && libcall_is_dead` (`flow.c:1551-1558`): mark dest
        // significant and skip backward over the libcall span.
        MarkSetRegs(st, node.pn.pattern, *old_live, &dead, significant, /*final_pass=*/false,
                    loop_depth, bnum, &last_mem_set, nullptr);
        idx = node.libcall_start_node;
        prev = idx - 1;
      } else if (node.kind != ChainNodeKind::kAddrVecJump &&
                 IsStackPopConstPattern(node.pn.pattern, st->pmode)) {
        // Constant stack pop (`flow.c:1559-1568`): no effect on `old`/`last_mem_set`,
        // still increments `reg_live_length` on `final_pass`.
      } else if (node.kind != ChainNodeKind::kAddrVecJump) {
        // Keep internal `working_pn` (including on `CALL_INSN` so `dead_or_set_p`
        // sees freshly attached `REG_DEAD` notes during `final_pass`).
        RtlPatternAndNotes* working_pn = final_pass ? &node.pn : nullptr;
        MarkSetRegs(st, node.pn.pattern, *old_live, &dead, significant, final_pass, loop_depth,
                    bnum, &last_mem_set, working_pn);
        if (!insn_is_dead) {
          MarkUsedRegs(st, node.pn.pattern, *old_live, &live, final_pass, loop_depth, bnum, is_call,
                       &last_mem_set, working_pn);
        }
        if (!insn_is_dead && is_call) {
          for (const RtlExpr& fu : node.pn.call_fusage) {
            if (fu.op == RtlOp::kUse && !fu.children.empty()) {
              MarkUsedRegs(st, fu.children[0], *old_live, &live, final_pass, loop_depth, bnum,
                           /*is_call=*/true, &last_mem_set, working_pn);
            }
          }
          for (int r = 0; r < kMipsFirstPseudoRegister; ++r) {
            if (st->call_used_set.TestBit(r)) {
              dead.Set(r);
            }
          }
          live.Set(kMipsStackPointerRegno);
          last_mem_set.reset();
        }

        old_live->ApplyDeadAndLive(dead, live);

        if (is_call && final_pass) {
          for (size_t w = 0; w < old_live->words.size(); ++w) {
            uint64_t m = old_live->words[w] & maxlive.words[w];
            while (m != 0) {
              const int bit = __builtin_ctzll(m);
              const int r = static_cast<int>(w * 64) + bit;
              if (r < st->nregs) {
                st->reg_n_calls_crossed[r] += 1;
              }
              m &= (m - 1);
            }
          }
        }
      }

      if (final_pass) {
        maxlive.OrWith(live);
        for (size_t w = 0; w < old_live->words.size(); ++w) {
          uint64_t m = old_live->words[w] & maxlive.words[w];
          while (m != 0) {
            const int bit = __builtin_ctzll(m);
            const int r = static_cast<int>(w * 64) + bit;
            if (r < st->nregs) {
              st->reg_live_length[r] += 1;
            }
            m &= (m - 1);
          }
        }
      }
    }

    if (idx <= bb.head_node) {
      break;
    }
    idx = prev;
  }
}

// =============================================================================
// Dematerialization from Linear Chain back to `RtlControlFlowGraph`
// (`gcc_context.cc:3810-4148`)
// =============================================================================

void CollectUnmappedLabelUidsInExpr(const RtlExpr& expr,
                                    absl::btree_map<int, std::string>* label_map,
                                    size_t* next_lbl_idx) {
  if (expr.op == RtlOp::kLabelRef && expr.children.empty()) {
    if (expr.int_val >= 0 && !label_map->contains(expr.int_val)) {
      label_map->emplace(expr.int_val, absl::StrCat("L", (*next_lbl_idx)++));
    }
    return;
  }
  if (expr.op == RtlOp::kCodeLabel && !expr.generic_items.empty() &&
      expr.generic_items[0].kind == RtlExpr::GenericItem::Kind::kInt) {
    const int uid = static_cast<int>(expr.generic_items[0].int_val);
    if (uid >= 0 && !label_map->contains(uid)) {
      label_map->emplace(uid, absl::StrCat("L", (*next_lbl_idx)++));
    }
    return;
  }
  for (const RtlExpr& child : expr.children) {
    CollectUnmappedLabelUidsInExpr(child, label_map, next_lbl_idx);
  }
}

void ApplyLabelMapToExpr(RtlExpr* expr, const absl::btree_map<int, std::string>& label_map) {
  if (expr->op == RtlOp::kReg) {
    // GCC 2.7.2 `print-rtl.c` never prints `/f` on `REG` (`ParseRtxImpl` transfers
    // `/f` into `regno_pointer_flag` at `gcc_context.cc:1931-1957`).
    expr->flags.frame_related = false;
    return;
  }
  if (expr->op == RtlOp::kLabelRef && expr->children.empty()) {
    if (auto it = label_map.find(expr->int_val); it != label_map.end()) {
      expr->str_val = it->second;
    }
    return;
  }
  if (expr->op == RtlOp::kCodeLabel && !expr->generic_items.empty() &&
      expr->generic_items[0].kind == RtlExpr::GenericItem::Kind::kInt) {
    const int uid = static_cast<int>(expr->generic_items[0].int_val);
    if (auto it = label_map.find(uid); it != label_map.end()) {
      expr->generic_items[0].kind = RtlExpr::GenericItem::Kind::kBareAtom;
      expr->generic_items[0].text = it->second;
      expr->generic_items[0].int_val = 0;
    }
    return;
  }
  for (RtlExpr& child : expr->children) {
    ApplyLabelMapToExpr(&child, label_map);
  }
}

std::string LoopNoteToString(RtlLoopNoteKind kind) {
  switch (kind) {
    case RtlLoopNoteKind::kLoopBeg:
      return "(note NOTE_INSN_LOOP_BEG)";
    case RtlLoopNoteKind::kLoopCont:
      return "(note NOTE_INSN_LOOP_CONT)";
    case RtlLoopNoteKind::kLoopEnd:
      return "(note NOTE_INSN_LOOP_END)";
    case RtlLoopNoteKind::kLoopVtop:
      return "(note NOTE_INSN_LOOP_VTOP)";
  }
  return "(note NOTE_INSN_LOOP_BEG)";
}

// Mirrors `gcc_context.cc:3723-4176` (`DematerializeToCfg`) + delegates CFG and
// edge construction to `BuildCanonicalCfgFromFlatRtlItems`.
void DematerializeLinearChain(const RtlControlFlowGraph& pre_cfg, const LinearFlowProgram& prog,
                              const std::vector<RegBitSet>* bb_live_at_start,
                              const std::vector<uint8_t>& regs_ever_live,
                              const std::vector<int>& pointer_regnos, bool strip_call_notes,
                              FlowPassResult* result) {
  const int n_nodes = static_cast<int>(prog.nodes.size());
  auto is_deleted_entry = [&](int idx) -> bool {
    const ChainNode& n = prog.nodes[idx];
    return n.is_deleted &&
           (n.kind == ChainNodeKind::kInsn || n.kind == ChainNodeKind::kJumpInsn ||
            n.kind == ChainNodeKind::kCallInsn || n.kind == ChainNodeKind::kAddrVecJump ||
            n.kind == ChainNodeKind::kCodeLabel || n.kind == ChainNodeKind::kBarrier);
  };
  auto next_non_deleted = [&](int idx) -> int {
    int cur = idx + 1;
    while (cur < n_nodes && is_deleted_entry(cur)) {
      ++cur;
    }
    return cur < n_nodes ? cur : -1;
  };

  // Pass 1: Canonical sequential label map (`L0`, `L1`, ...), merging
  // consecutive non-tablejump `CODE_LABEL`s (`gcc_context.cc:3742-3798`).
  absl::btree_map<int, std::string> label_map;
  size_t next_lbl_idx = 0;
  std::string current_group_label;
  for (int idx = 0; idx < n_nodes; ++idx) {
    if (is_deleted_entry(idx)) {
      continue;
    }
    const ChainNode& node = prog.nodes[idx];
    if (node.kind == ChainNodeKind::kCodeLabel) {
      const int nxt = next_non_deleted(idx);
      const bool is_tbl_lbl = (nxt >= 0 && prog.nodes[nxt].kind == ChainNodeKind::kAddrVecJump);
      if (is_tbl_lbl || current_group_label.empty()) {
        current_group_label = absl::StrCat("L", next_lbl_idx++);
      }
      label_map.try_emplace(node.suid, current_group_label);
      if (is_tbl_lbl) {
        current_group_label.clear();
      }
    } else if (node.kind == ChainNodeKind::kInsn || node.kind == ChainNodeKind::kJumpInsn ||
               node.kind == ChainNodeKind::kCallInsn || node.kind == ChainNodeKind::kAddrVecJump ||
               node.kind == ChainNodeKind::kBarrier ||
               (node.kind == ChainNodeKind::kNote && node.loop_note.has_value())) {
      current_group_label.clear();
    }
  }
  for (int idx = 0; idx < n_nodes; ++idx) {
    if (is_deleted_entry(idx)) {
      continue;
    }
    const ChainNode& node = prog.nodes[idx];
    if (node.kind != ChainNodeKind::kInsn && node.kind != ChainNodeKind::kJumpInsn &&
        node.kind != ChainNodeKind::kCallInsn) {
      continue;
    }
    CollectUnmappedLabelUidsInExpr(node.pn.pattern, &label_map, &next_lbl_idx);
    for (const RtlRegNote& note : node.pn.reg_notes) {
      CollectUnmappedLabelUidsInExpr(note.datum, &label_map, &next_lbl_idx);
    }
  }

  // Pass 2: Flatten surviving nodes into `FlatRtlItem`s + tablejump side-entries
  // (`gcc_context.cc:3824-3984`).
  std::vector<FlatRtlItem> items;
  std::vector<RtlInsnEntry> raw_tablejump_entries;
  for (int idx = 0; idx < n_nodes; ++idx) {
    if (is_deleted_entry(idx)) {
      continue;
    }
    const ChainNode& node = prog.nodes[idx];
    if (node.kind == ChainNodeKind::kNote) {
      if (node.loop_note.has_value()) {
        items.push_back(FlatRtlItem{
            .kind = RtlInsnKind::kNote,
            .uid = node.suid,
            .pattern = LoopNoteToString(*node.loop_note),
        });
      }
      continue;
    }
    if (node.kind == ChainNodeKind::kCodeLabel) {
      const int nxt = next_non_deleted(idx);
      if (nxt >= 0 && prog.nodes[nxt].kind == ChainNodeKind::kAddrVecJump) {
        const ChainNode& av = prog.nodes[nxt];
        raw_tablejump_entries.push_back(RtlInsnEntry{
            .kind = RtlInsnKind::kCodeLabel,
            .uid = node.suid,
        });
        std::vector<std::string> case_refs;
        case_refs.reserve(av.addr_vec_target_rpo_blocks.size());
        for (size_t t : av.addr_vec_target_rpo_blocks) {
          const int case_uid =
              (t < prog.rpo_block_label_node.size() && prog.rpo_block_label_node[t] >= 0)
                  ? prog.nodes[prog.rpo_block_label_node[t]].suid
                  : node.suid;
          case_refs.push_back(absl::StrCat("(label_ref ", case_uid, ")"));
        }
        raw_tablejump_entries.push_back(RtlInsnEntry{
            .kind = RtlInsnKind::kJumpInsn,
            .uid = av.suid,
            .raw_sexpr = absl::StrCat("(jump_insn ", av.suid, " 0 0 (addr_vec:SI [",
                                      absl::StrJoin(case_refs, " "), "]))"),
        });
        idx = nxt;
        while (true) {
          const int maybe_bar = next_non_deleted(idx);
          if (maybe_bar < 0 || prog.nodes[maybe_bar].kind != ChainNodeKind::kBarrier) {
            break;
          }
          idx = maybe_bar;
        }
        continue;
      }
      items.push_back(FlatRtlItem{
          .kind = RtlInsnKind::kCodeLabel,
          .uid = node.suid,
      });
      continue;
    }
    if (node.kind == ChainNodeKind::kBarrier) {
      items.push_back(FlatRtlItem{
          .kind = RtlInsnKind::kBarrier,
          .uid = node.suid,
      });
      continue;
    }
    if (node.kind != ChainNodeKind::kInsn && node.kind != ChainNodeKind::kJumpInsn &&
        node.kind != ChainNodeKind::kCallInsn) {
      continue;
    }

    const std::string raw_pat = node.pn.pattern.ToGccPrintRtlString();
    RtlPatternAndNotes canon_pn = node.pn;
    ApplyLabelMapToExpr(&canon_pn.pattern, label_map);
    if (node.kind == ChainNodeKind::kCallInsn && strip_call_notes) {
      // `gcc_context.cc:3963`: `CALL_INSN` strings never carry `REG_NOTES`.
      canon_pn.reg_notes.clear();
    } else {
      for (RtlRegNote& note : canon_pn.reg_notes) {
        ApplyLabelMapToExpr(&note.datum, label_map);
      }
    }
    for (RtlExpr& fu : canon_pn.call_fusage) {
      ApplyLabelMapToExpr(&fu, label_map);
    }

    const RtlInsnKind item_kind =
        (node.kind == ChainNodeKind::kJumpInsn)
            ? RtlInsnKind::kJumpInsn
            : ((node.kind == ChainNodeKind::kCallInsn) ? RtlInsnKind::kCallInsn
                                                       : RtlInsnKind::kInsn);
    items.push_back(FlatRtlItem{
        .kind = item_kind,
        .uid = node.suid,
        .raw_pattern_for_targets = raw_pat,
        .pattern = FormatFlowPatternAndNotes(canon_pn),
        .has_explicit_call_fusage =
            (node.kind == ChainNodeKind::kCallInsn) || node.pn.has_explicit_call_fusage,
        .call_fusage = std::move(canon_pn.call_fusage),
    });
  }

  // Pass 3: Build canonical CFG & edges (`core/rtl_sexpr_utils.cc:918-1095`).
  RtlControlFlowGraph post =
      BuildCanonicalCfgFromFlatRtlItems(RtlPassKind::kFlow, items, raw_tablejump_entries);
  post.sideband = pre_cfg.sideband;
  post.sideband.max_regno = prog.nregs;
  post.sideband.pointer_regnos = pointer_regnos;
  post.sideband.basic_block_live_at_start.clear();
  post.sideband.reg_n_refs.clear();
  post.sideband.reg_n_sets.clear();
  post.sideband.reg_n_deaths.clear();
  post.sideband.reg_live_length.clear();
  post.sideband.reg_n_calls_crossed.clear();
  post.sideband.reg_renumber.clear();
  post.sideband.saved_gpr_regnos.clear();
  post.sideband.saved_fpr_regnos.clear();

  // Pass 4: Build `uid_to_rpo` + `out_block_to_in_block` using the exact same
  // block-grouping scan as `gcc_context.cc:4047-4098`.
  absl::btree_map<int, int> uid_to_rpo;
  std::vector<size_t> out_to_orig;
  {
    size_t idx = 0;
    int cur_rpo = 0;
    while (idx < items.size()) {
      while (idx < items.size() && items[idx].kind == RtlInsnKind::kBarrier) {
        ++idx;
      }
      if (idx >= items.size()) {
        break;
      }
      bool has_content = false;
      std::vector<int> blk_uids;
      std::optional<size_t> first_label_orig;
      std::optional<size_t> first_body_orig;
      while (idx < items.size() && items[idx].kind == RtlInsnKind::kCodeLabel) {
        blk_uids.push_back(items[idx].uid);
        if (!first_label_orig.has_value() && items[idx].uid > 0 && items[idx].uid <= n_nodes) {
          first_label_orig = prog.nodes[items[idx].uid - 1].orig_rpo_block;
        }
        has_content = true;
        ++idx;
      }
      while (idx < items.size() && items[idx].kind != RtlInsnKind::kCodeLabel &&
             items[idx].kind != RtlInsnKind::kBarrier) {
        const FlatRtlItem& it = items[idx];
        blk_uids.push_back(it.uid);
        if (!first_body_orig.has_value() && it.uid > 0 && it.uid <= n_nodes) {
          first_body_orig = prog.nodes[it.uid - 1].orig_rpo_block;
        }
        if (it.kind == RtlInsnKind::kInsn || it.kind == RtlInsnKind::kCallInsn ||
            it.kind == RtlInsnKind::kNote) {
          has_content = true;
          ++idx;
        } else if (it.kind == RtlInsnKind::kJumpInsn) {
          has_content = true;
          ++idx;
          break;
        } else {
          ++idx;
        }
      }
      while (idx < items.size() && items[idx].kind == RtlInsnKind::kBarrier) {
        ++idx;
      }
      if (!has_content) {
        continue;
      }
      for (int u : blk_uids) {
        if (u >= 0) {
          uid_to_rpo[u] = cur_rpo;
        }
      }
      out_to_orig.push_back(first_body_orig.value_or(first_label_orig.value_or(0)));
      ++cur_rpo;
    }
    if (out_to_orig.empty() && !post.rpo_blocks.empty()) {
      out_to_orig.push_back(0);
    }
  }

  // Pass 5: Map `bb_live_at_start` back onto `post.rpo_blocks` via `uid_to_rpo`
  // + backward single-successor propagation (`gcc_context.cc:4099-4138`).
  const size_t out_n = post.rpo_blocks.size();
  if (bb_live_at_start != nullptr && !bb_live_at_start->empty()) {
    std::vector<bool> assigned_rpo(out_n, false);
    const int n_bb = static_cast<int>(prog.gcc_blocks.size());
    for (int bb = 0; bb < n_bb; ++bb) {
      const int head = prog.gcc_blocks[bb].head_node;
      if (head < 0) {
        continue;
      }
      int dst_b = bb;
      if (!uid_to_rpo.empty()) {
        if (auto it = uid_to_rpo.find(prog.nodes[head].suid); it != uid_to_rpo.end()) {
          dst_b = it->second;
        } else if (bb == 0) {
          dst_b = 0;
        } else {
          continue;
        }
      }
      if (dst_b >= 0 && static_cast<size_t>(dst_b) < out_n) {
        assigned_rpo[dst_b] = true;
      }
      const RegBitSet& ls = (*bb_live_at_start)[bb];
      for (size_t w = 0; w < ls.words.size(); ++w) {
        uint64_t mask = ls.words[w];
        while (mask != 0) {
          const int bit = __builtin_ctzll(mask);
          const int r = static_cast<int>(w * 64) + bit;
          if (r < prog.nregs) {
            post.sideband.basic_block_live_at_start[dst_b].insert(r);
          }
          mask &= (mask - 1);
        }
      }
    }
    if (!uid_to_rpo.empty()) {
      for (int r = static_cast<int>(out_n) - 2; r >= 0; --r) {
        if (!assigned_rpo[r] && post.rpo_blocks[r].successors.size() == 1) {
          const int succ = static_cast<int>(post.rpo_blocks[r].successors[0]);
          if (auto it = post.sideband.basic_block_live_at_start.find(succ);
              it != post.sideband.basic_block_live_at_start.end()) {
            auto live_copy = it->second;
            post.sideband.basic_block_live_at_start[r] = std::move(live_copy);
          }
        }
      }
    }
  }

  for (int r = 0; r < 32; ++r) {
    if (regs_ever_live[r] != 0) {
      post.sideband.saved_gpr_regnos.push_back(r);
    }
  }
  for (int r = 32; r < 64; ++r) {
    if (regs_ever_live[r] != 0) {
      post.sideband.saved_fpr_regnos.push_back(r);
    }
  }
  for (int r = 0; r < kMipsFirstPseudoRegister; ++r) {
    if (regs_ever_live[r] != 0) {
      result->regs_ever_live.insert(r);
    }
  }
  result->post_cfg = std::move(post);
  result->out_block_to_in_block = std::move(out_to_orig);
}

// =============================================================================
// `-O0` `stupid.c:stupid_life_analysis` Forward Model (`stupid.c:114-558`)
// =============================================================================

void StupidMarkRefs(const RtlExpr& x, int suid, int last_call_suid, bool gp64, bool fp64,
                    std::vector<int>* reg_where_born, std::vector<int>* reg_where_dead,
                    std::vector<uint8_t>* regs_live, std::vector<int>* reg_n_refs,
                    std::vector<int>* reg_n_calls_crossed, std::vector<uint8_t>* regs_ever_live) {
  if (x.op == RtlOp::kNote || x.op == RtlOp::kAddrVec || x.op == RtlOp::kAddrDiffVec) {
    return;
  }
  if (x.op == RtlOp::kSet || x.op == RtlOp::kClobber) {
    if (!x.children.empty()) {
      const RtlExpr& dst = x.children[0];
      int regno = -1;
      RtlMachineMode dst_mode = dst.mode;
      if (dst.IsReg()) {
        regno = dst.RegNo();
      } else if (dst.IsSubreg() && !dst.children.empty() && dst.children[0].IsReg() &&
                 dst.children[0].RegNo() >= kMipsFirstPseudoRegister) {
        regno = dst.children[0].RegNo();
      }
      if (regno >= 0 && regno < kMipsFirstPseudoRegister) {
        const int span = MipsHardRegNregs(regno, dst_mode, gp64, fp64);
        for (int j = 0; j < span && regno + j < kMipsFirstPseudoRegister; ++j) {
          (*regs_ever_live)[regno + j] = 1;
          (*regs_live)[regno + j] = 0;
        }
      } else if (regno >= kMipsFirstPseudoRegister &&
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
      StupidMarkRefs(x.SetSrc(), suid, last_call_suid, gp64, fp64, reg_where_born, reg_where_dead,
                     regs_live, reg_n_refs, reg_n_calls_crossed, regs_ever_live);
      if (!x.SetDest().IsReg()) {
        StupidMarkRefs(x.SetDest(), suid, last_call_suid, gp64, fp64, reg_where_born,
                       reg_where_dead, regs_live, reg_n_refs, reg_n_calls_crossed, regs_ever_live);
      }
    }
    return;
  }
  if (x.IsReg()) {
    const int regno = x.RegNo();
    if (regno >= 0 && regno < kMipsFirstPseudoRegister) {
      const int span = MipsHardRegNregs(regno, x.mode, gp64, fp64);
      for (int j = 0; j < span && regno + j < kMipsFirstPseudoRegister; ++j) {
        (*regs_ever_live)[regno + j] = 1;
        (*regs_live)[regno + j] = 1;
      }
    } else if (regno >= kMipsFirstPseudoRegister &&
               static_cast<size_t>(regno) < reg_where_born->size()) {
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
    StupidMarkRefs(x.children[i - 1], suid, last_call_suid, gp64, fp64, reg_where_born,
                   reg_where_dead, regs_live, reg_n_refs, reg_n_calls_crossed, regs_ever_live);
  }
}

FlowPassResult RunStupidFlowModel(const RtlControlFlowGraph& pre_cfg, LinearFlowProgram* prog,
                                  const std::vector<int>& pointer_regnos, FlowDispatchMode mode) {
  // `ExecuteSubfunctionBoundary(kPropagateBlock)` strips `REG_DEAD`/`REG_UNUSED`
  // before `stupid_life_analysis` (`function_hooks.cc:7317`); real GCC `toplev.c:2969-2977`
  // and `VerifyPropagateBlockRightInverse` do NOT strip them.
  if (mode == FlowDispatchMode::kGranularPropagateBlock) {
    for (ChainNode& node : prog->nodes) {
      if (node.IsRealInsn() && node.kind != ChainNodeKind::kAddrVecJump) {
        StripLivenessNotes(&node.pn.reg_notes);
      }
    }
  }

  const int nregs = prog->nregs;
  const HardRegSet call_used = CallUsedRegSet(prog->mips_cfg);
  int last_idx = -1;
  for (int i = 0; i < static_cast<int>(prog->nodes.size()); ++i) {
    if (prog->nodes[i].IsRealInsn()) {
      last_idx = i;
    }
  }
  int last_call_suid = static_cast<int>(prog->nodes.size()) + 1;
  std::vector<int> reg_where_born(static_cast<size_t>(nregs), 0);
  std::vector<int> reg_where_dead(static_cast<size_t>(nregs), 0);
  std::vector<uint8_t> regs_live(static_cast<size_t>(nregs), 0);
  std::vector<int> refs(static_cast<size_t>(nregs), 0);
  std::vector<int> calls_crossed(static_cast<size_t>(nregs), 0);
  std::vector<uint8_t> regs_ever_live(kMipsFirstPseudoRegister, 0);

  for (int idx = last_idx; idx >= 0; --idx) {
    const ChainNode& node = prog->nodes[idx];
    if (!node.IsRealInsn()) {
      continue;
    }
    StupidMarkRefs(node.pn.pattern, node.suid, last_call_suid, prog->gp64, prog->fp64,
                   &reg_where_born, &reg_where_dead, &regs_live, &refs, &calls_crossed,
                   &regs_ever_live);
    if (node.kind == ChainNodeKind::kCallInsn) {
      last_call_suid = node.suid;
      for (int r = 0; r < kMipsFirstPseudoRegister; ++r) {
        if (call_used.TestBit(r)) {
          regs_live[r] = 0;
        }
      }
      // `CALL_INSN_FUNCTION_USAGE` is an `EXPR_LIST` chain scanned tail-to-head
      // (`stupid.c:237, 547-550`).
      for (size_t fu_i = node.pn.call_fusage.size(); fu_i > 0; --fu_i) {
        StupidMarkRefs(node.pn.call_fusage[fu_i - 1], node.suid, last_call_suid, prog->gp64,
                       prog->fp64, &reg_where_born, &reg_where_dead, &regs_live, &refs,
                       &calls_crossed, &regs_ever_live);
      }
    }
  }

  FlowPassResult result;
  DematerializeLinearChain(pre_cfg, *prog, /*bb_live_at_start=*/nullptr, regs_ever_live,
                           pointer_regnos, /*strip_call_notes=*/true, &result);
  for (int r = 0; r < nregs; ++r) {
    result.post_cfg.sideband.reg_n_deaths[r] = 1;
    if (refs[r] != 0) {
      result.post_cfg.sideband.reg_n_refs[r] = refs[r];
    }
    if (calls_crossed[r] > 0) {
      result.post_cfg.sideband.reg_n_calls_crossed[r] = calls_crossed[r];
    }
  }
  return result;
}

// =============================================================================
// `-O1/-O2/-O3` `life_analysis` / `ExecuteLifeAnalysisGranular` Driver
// =============================================================================

FlowPassResult RunOptimizedFlowModel(const RtlControlFlowGraph& pre_cfg, LinearFlowProgram* prog,
                                     const std::vector<int>& pointer_regnos,
                                     FlowDispatchMode mode) {
  // Always strip pre-existing `REG_DEAD`/`REG_UNUSED` (`StripFlowGeneratedNotes`,
  // `function_hooks.cc:938, 4595, 4662, 7309`).
  for (ChainNode& node : prog->nodes) {
    if (node.IsRealInsn() && node.kind != ChainNodeKind::kAddrVecJump) {
      StripLivenessNotes(&node.pn.reg_notes);
    }
  }

  FlowState st;
  st.mode = mode;
  st.nregs = prog->nregs;
  st.gp64 = prog->gp64;
  st.fp64 = prog->fp64;
  st.pmode = prog->pmode;
  st.mips_cfg = prog->mips_cfg;
  st.call_used_set = CallUsedRegSet(prog->mips_cfg);
  if (mode == FlowDispatchMode::kGccFlowAnalysis) {
    // `flow.c:332-339` (`ELIMINABLE_REGS` = `{{0,29},{0,30},{30,29}}`).
    st.elim_reg_set.SetBit(kMipsArgPointerRegno);
    st.elim_reg_set.SetBit(kMipsFramePointerRegno);
  } else {
    // `function_hooks.cc:4613-4614` (`RunFindBasicBlocks`).
    st.elim_reg_set.SetBit(kMipsFramePointerRegno);
    st.elim_reg_set.SetBit(kMipsHiloRegno);
  }
  st.sp_live_at_return = !prog->calls_alloca && prog->parsed_flags.flag_omit_frame_pointer;
  st.sp_live_at_func_exit =
      (mode == FlowDispatchMode::kGranularPropagateBlock) || st.sp_live_at_return;

  st.reg_n_refs.assign(static_cast<size_t>(st.nregs), 0);
  st.reg_n_sets.assign(static_cast<size_t>(st.nregs), 0);
  st.reg_n_deaths.assign(static_cast<size_t>(st.nregs), 0);
  st.reg_live_length.assign(static_cast<size_t>(st.nregs), 0);
  st.reg_n_calls_crossed.assign(static_cast<size_t>(st.nregs), 0);
  st.reg_basic_block.assign(static_cast<size_t>(st.nregs), kRegBlockUnknown);
  st.regs_ever_live.assign(kMipsFirstPseudoRegister, 0);

  // Pre-pass volatility & no-op self-move deletion (`flow.c:950-1018`,
  // `kGccLifeAnalysis` and `kGccFlowAnalysis` ONLY — skipped by granular).
  if (mode != FlowDispatchMode::kGranularPropagateBlock) {
    for (ChainNode& node : prog->nodes) {
      if (node.is_deleted) {
        continue;
      }
      if (node.kind == ChainNodeKind::kCallInsn) {
        node.insn_volatile = true;
      } else if (node.kind == ChainNodeKind::kInsn || node.kind == ChainNodeKind::kJumpInsn) {
        if (IsNoopSelfMoveWithoutRegEqual(node.pn)) {
          node.is_deleted = true;
          if (node.orig_rpo_block.has_value() && node.orig_insn_idx.has_value()) {
            st.deleted_insns.push_back(DeletedInsnEvent{
                .block_idx = *node.orig_rpo_block,
                .insn_idx = *node.orig_insn_idx,
                .reason = DeletedInsnReason::kNoopSelfMove,
            });
          }
        } else if (node.pn.pattern.op != RtlOp::kUse) {
          node.insn_volatile = VolatileRefsP(node.pn.pattern);
        }
      }
    }
  }

  const int n_bb = static_cast<int>(prog->gcc_blocks.size());
  std::vector<RegBitSet> live_at_start(static_cast<size_t>(n_bb), RegBitSet(st.nregs));
  std::vector<RegBitSet> live_at_end(static_cast<size_t>(n_bb), RegBitSet(st.nregs));
  std::vector<RegBitSet> new_live_at_end(static_cast<size_t>(n_bb), RegBitSet(st.nregs));
  std::vector<RegBitSet> significant(static_cast<size_t>(n_bb), RegBitSet(st.nregs));

  if (n_bb > 0) {
    if (st.sp_live_at_func_exit) {
      live_at_end[n_bb - 1].Set(kMipsStackPointerRegno);
      new_live_at_end[n_bb - 1].Set(kMipsStackPointerRegno);
    }
    live_at_end[n_bb - 1].Set(kMipsFramePointerRegno);
    new_live_at_end[n_bb - 1].Set(kMipsFramePointerRegno);
  }

  // Fixed-point backward relaxation (`flow.c:1086-1199`).
  bool first_pass = true;
  bool changed = true;
  while (changed) {
    changed = false;
    for (int i = n_bb - 1; i >= 0; --i) {
      bool consider = first_pass;
      bool must_rescan = first_pass;
      if (!first_pass) {
        const size_t nw = live_at_end[i].words.size();
        for (size_t w = 0; w < nw; ++w) {
          const uint64_t diff = new_live_at_end[i].words[w] & ~live_at_end[i].words[w];
          if (diff != 0) {
            consider = true;
            if ((diff & significant[i].words[w]) != 0) {
              must_rescan = true;
              break;
            }
          }
        }
        if (!consider) {
          continue;
        }
      }

      changed = true;
      if (!must_rescan) {
        const size_t nw = live_at_end[i].words.size();
        for (size_t w = 0; w < nw; ++w) {
          const uint64_t diff = new_live_at_end[i].words[w] & ~live_at_end[i].words[w];
          live_at_start[i].words[w] |= diff;
          live_at_end[i].words[w] |= diff;
        }
      } else {
        live_at_end[i] = new_live_at_end[i];
        live_at_start[i] = live_at_end[i];
        PropagateBlock(prog, &st, i, &live_at_start[i], /*final_pass=*/false,
                       first_pass ? &significant[i] : nullptr);
      }

      if (prog->gcc_blocks[i].drops_in && i > 0) {
        new_live_at_end[i - 1].OrWith(live_at_start[i]);
      }
      for (int from_bb : prog->gcc_blocks[i].label_ref_from_blocks) {
        if (from_bb >= 0 && from_bb < n_bb) {
          // `ExecuteLifeAnalysisGranular` (`gcc_harness/function_hooks.cc:4758-4759`)
          // follows jump edges via `basic_block_end[from_bb]->code == kJumpInsn`,
          // which is false when `find_basic_blocks` (`flow.c:719`) turned a no-op
          // jump around a deleted unreachable block into `NOTE_INSN_DELETED`.
          if (mode == FlowDispatchMode::kGranularPropagateBlock &&
              prog->gcc_blocks[from_bb].end_node >= 0 &&
              prog->nodes[prog->gcc_blocks[from_bb].end_node].is_deleted) {
            continue;
          }
          new_live_at_end[from_bb].OrWith(live_at_start[i]);
        }
      }
    }
    first_pass = false;
  }

  // Entry-live pseudos marked `REG_BLOCK_GLOBAL` (`flow.c:1200-1204`, skipped by granular).
  if (mode != FlowDispatchMode::kGranularPropagateBlock && n_bb > 0) {
    for (int r = kMipsFirstPseudoRegister; r < st.nregs; ++r) {
      if (live_at_start[0].Test(r)) {
        st.reg_basic_block[r] = kRegBlockGlobal;
      }
    }
  }

  // Final pass (`flow.c:1218-1226`).
  for (int i = 0; i < n_bb; ++i) {
    RegBitSet cur_live = live_at_end[i];
    PropagateBlock(prog, &st, i, &cur_live, /*final_pass=*/true, nullptr);
  }

  // Granular trailing `(use (reg R))` sentinel scan (`function_hooks.cc:4951-4961`).
  if (mode == FlowDispatchMode::kGranularPropagateBlock) {
    for (const ChainNode& node : prog->nodes) {
      if (!node.IsRealInsn() || node.kind == ChainNodeKind::kAddrVecJump) continue;
      if (node.pn.pattern.op == RtlOp::kUse && !node.pn.pattern.children.empty() &&
          node.pn.pattern.children[0].IsReg()) {
        const int r = node.pn.pattern.children[0].RegNo();
        if (r >= 0 && r < st.nregs && st.reg_n_deaths[r] == 0 && st.reg_n_refs[r] > 0) {
          st.reg_live_length[r] = -1;
        }
      }
    }
  }

  FlowPassResult result;
  DematerializeLinearChain(pre_cfg, *prog, &live_at_start, st.regs_ever_live, pointer_regnos,
                           /*strip_call_notes=*/true, &result);
  result.deleted_insns = std::move(st.deleted_insns);
  for (int r = 0; r < st.nregs; ++r) {
    if (st.reg_n_refs[r] != 0) {
      result.post_cfg.sideband.reg_n_refs[r] = st.reg_n_refs[r];
    }
    if (st.reg_n_sets[r] != 0) {
      result.post_cfg.sideband.reg_n_sets[r] = st.reg_n_sets[r];
    }
    if (st.reg_n_deaths[r] != 0) {
      result.post_cfg.sideband.reg_n_deaths[r] = st.reg_n_deaths[r];
    }
    if (st.reg_live_length[r] != 0) {
      result.post_cfg.sideband.reg_live_length[r] = st.reg_live_length[r];
    }
    if (st.reg_n_calls_crossed[r] > 0) {
      result.post_cfg.sideband.reg_n_calls_crossed[r] = st.reg_n_calls_crossed[r];
    }
    if (r >= kMipsFirstPseudoRegister && st.reg_basic_block[r] != kRegBlockUnknown) {
      result.reg_basic_block[r] = st.reg_basic_block[r];
    }
  }
  return result;
}

// Checks whether `actual_pat` and `expected_pat` differ ONLY by a permutation of
// their `REG_DEAD` register notes; if so, writes `expected_flow_dead_order` (the
// register-number order from `actual_pat`, i.e., `flow.c`'s order).
bool ExtractPreferredDeadNoteOrderIfPermutationOnly(std::string_view flow_actual_str,
                                                    std::string_view input_expected_str,
                                                    std::vector<int>* flow_dead_order) {
  auto act = ParsePatternAndNotes(flow_actual_str);
  auto exp = ParsePatternAndNotes(input_expected_str);
  if (!act.ok() || !exp.ok() || act->pattern != exp->pattern) {
    return false;
  }
  if (act->reg_notes.size() != exp->reg_notes.size()) {
    return false;
  }
  std::vector<int> act_dead;
  std::vector<int> exp_dead;
  for (size_t i = 0; i < act->reg_notes.size(); ++i) {
    const RtlRegNote& an = act->reg_notes[i];
    const RtlRegNote& en = exp->reg_notes[i];
    const bool a_is_reg_dead = (an.kind == RtlMachineMode::kRegDead && an.datum.IsReg());
    const bool e_is_reg_dead = (en.kind == RtlMachineMode::kRegDead && en.datum.IsReg());
    if (a_is_reg_dead != e_is_reg_dead) {
      return false;
    }
    if (a_is_reg_dead) {
      act_dead.push_back(an.datum.RegNo());
      exp_dead.push_back(en.datum.RegNo());
    } else if (an.kind != en.kind || an.list_op != en.list_op || an.datum != en.datum) {
      return false;
    }
  }
  if (act_dead.size() < 2 || act_dead == exp_dead) {
    return false;
  }
  std::vector<int> act_sorted = act_dead;
  std::vector<int> exp_sorted = exp_dead;
  std::sort(act_sorted.begin(), act_sorted.end());
  std::sort(exp_sorted.begin(), exp_sorted.end());
  if (act_sorted != exp_sorted) {
    return false;
  }
  *flow_dead_order = std::move(act_dead);
  return true;
}

template <typename MapT>
std::string DiffIntMap(std::string_view label, const MapT& actual, const MapT& expected,
                       int default_val = 0) {
  absl::btree_set<int> keys;
  for (const auto& [k, _] : actual) keys.insert(k);
  for (const auto& [k, _] : expected) keys.insert(k);
  std::vector<std::string> diffs;
  for (int k : keys) {
    auto a_it = actual.find(k);
    auto e_it = expected.find(k);
    const int av = (a_it != actual.end()) ? a_it->second : default_val;
    const int ev = (e_it != expected.end()) ? e_it->second : default_val;
    if (av != ev) {
      diffs.push_back(absl::StrFormat("r%d: got %d != exp %d", k, av, ev));
      if (diffs.size() >= 8) break;
    }
  }
  if (diffs.empty()) return "";
  return absl::StrCat(label, "{", absl::StrJoin(diffs, ", "), "}");
}

// Mirrors `toplev.c:2954-2990` and `gcc_context.cc:1935-1937, 2997-3007,
// 3518-3552, 3997-4004`: genuine GCC Stage 8 (`flow_analysis` /
// `stupid_life_analysis`) never invokes `restore_reg_data`/`reg_scan`, so
// `pointer_regnos` contains strictly user pseudos (`>= 72`) carrying `/f` on a
// `REG` or listed in `pre_cfg.sideband.pointer_regnos`.
std::vector<int> CollectMaterializedExplicitPointerRegnos(const RtlControlFlowGraph& pre_cfg,
                                                          const LinearFlowProgram& prog) {
  std::vector<uint8_t> ptr_flag(static_cast<size_t>(prog.nregs), 0);
  auto mark_f = [&](const RtlExpr& expr) {
    expr.Visit([&](const RtlExpr& n) {
      if (n.IsReg() && n.flags.frame_related && n.RegNo() >= 0 && n.RegNo() < prog.nregs) {
        ptr_flag[n.RegNo()] = 1;
      }
    });
  };
  for (const ChainNode& node : prog.nodes) {
    if (!node.IsRealInsn() || node.kind == ChainNodeKind::kAddrVecJump) {
      continue;
    }
    mark_f(node.pn.pattern);
    for (const RtlRegNote& note : node.pn.reg_notes) {
      mark_f(note.datum);
    }
    for (const RtlExpr& fu : node.pn.call_fusage) {
      mark_f(fu);
    }
  }
  for (int r : pre_cfg.sideband.pointer_regnos) {
    if (r >= 0 && r < prog.nregs) {
      ptr_flag[r] = 1;
    }
  }
  std::vector<int> result;
  for (int r = kMipsFirstUserPseudoRegister; r < prog.nregs; ++r) {
    if (ptr_flag[r] != 0) {
      result.push_back(r);
    }
  }
  return result;
}

// Mirrors `gcc_context.cc:2848-2903` (`PopulateMaterializedSidebandState`):
// computes `regs_ever_live[0..67]` from `pre_cfg` sideband and `SET`/`CLOBBER`
// hard-reg destinations BEFORE `find_basic_blocks` deletes unreachable blocks.
std::vector<uint8_t> CollectMaterializedRegsEverLive(const RtlControlFlowGraph& pre_cfg,
                                                     const LinearFlowProgram& prog) {
  std::vector<uint8_t> regs_ever_live(kMipsFirstPseudoRegister, 0);
  for (int gpr : pre_cfg.sideband.saved_gpr_regnos) {
    if (gpr >= 0 && gpr < kMipsFirstPseudoRegister) {
      regs_ever_live[gpr] = 1;
    }
  }
  for (int fpr : pre_cfg.sideband.saved_fpr_regnos) {
    if (fpr >= 0 && fpr < kMipsFirstPseudoRegister) {
      regs_ever_live[fpr] = 1;
    }
  }
  for (const auto& [_, hard_reg] : pre_cfg.sideband.reg_renumber) {
    if (hard_reg >= 0 && hard_reg < kMipsFirstPseudoRegister) {
      regs_ever_live[hard_reg] = 1;
    }
  }
  auto mark_one = [&](const RtlExpr& x) {
    if ((x.op != RtlOp::kSet && x.op != RtlOp::kClobber) || x.children.empty()) {
      return;
    }
    const RtlExpr* dst = &x.children[0];
    if (dst->op == RtlOp::kSubreg && !dst->children.empty()) {
      dst = &dst->children[0];
    }
    if (dst->IsReg() && dst->RegNo() >= 0 && dst->RegNo() < kMipsFirstPseudoRegister) {
      regs_ever_live[dst->RegNo()] = 1;
    }
  };
  auto mark_pat = [&](const RtlExpr& pat) {
    if (pat.IsParallel()) {
      for (const RtlExpr& elem : pat.children) {
        mark_one(elem);
      }
    } else {
      mark_one(pat);
    }
  };
  for (const ChainNode& node : prog.nodes) {
    if (!node.IsRealInsn() || node.kind == ChainNodeKind::kAddrVecJump) {
      continue;
    }
    if (node.pn.pattern.op == RtlOp::kSequence) {
      for (const RtlExpr& sub : node.pn.pattern.children) {
        if (!sub.children.empty()) {
          mark_pat(sub.children[0]);
        }
      }
    } else {
      mark_pat(node.pn.pattern);
    }
  }
  return regs_ever_live;
}

// Mirrors `gcc_context.cc:2757-2846, 4006-4143` + `function_hooks.cc:4646-4649`
// for standalone `kFindBasicBlocks` (preserving materialized sideband arrays
// untouched by `find_basic_blocks`, resetting `cse_jumps_altered = false`, and
// clearing `basic_block_live_at_start` at `-O1+` where `RunFindBasicBlocks`
// allocates all-zero bitsets).
void CopyMaterializedSidebandForFindBasicBlocks(const RtlControlFlowGraph& pre_cfg,
                                                const LinearFlowProgram& prog, int opt_level,
                                                RtlSidebandState* post_sb) {
  post_sb->cse_jumps_altered = false;
  for (const auto& [r, hard_reg] : pre_cfg.sideband.reg_renumber) {
    if (r >= kMipsFirstPseudoRegister && r < prog.nregs && hard_reg >= 0) {
      post_sb->reg_renumber[r] = hard_reg;
    }
  }
  for (const auto& [r, val] : pre_cfg.sideband.reg_n_sets) {
    if (r >= 0 && r < prog.nregs && val != 0) {
      post_sb->reg_n_sets[r] = val;
    }
  }
  const bool has_any_flow_sideband =
      !pre_cfg.sideband.reg_n_refs.empty() || !pre_cfg.sideband.reg_n_deaths.empty() ||
      !pre_cfg.sideband.reg_live_length.empty() || !pre_cfg.sideband.reg_n_calls_crossed.empty() ||
      !pre_cfg.sideband.basic_block_live_at_start.empty();
  if (has_any_flow_sideband) {
    for (const auto& [r, val] : pre_cfg.sideband.reg_n_refs) {
      if (r >= 0 && r < prog.nregs && val != 0) {
        post_sb->reg_n_refs[r] = val;
      }
    }
    for (const auto& [r, val] : pre_cfg.sideband.reg_n_deaths) {
      if (r >= 0 && r < prog.nregs && val != 0) {
        post_sb->reg_n_deaths[r] = val;
      }
    }
    for (const auto& [r, val] : pre_cfg.sideband.reg_live_length) {
      if (r >= 0 && r < prog.nregs && val != 0) {
        post_sb->reg_live_length[r] = val;
      }
    }
    for (const auto& [r, val] : pre_cfg.sideband.reg_n_calls_crossed) {
      if (r >= 0 && r < prog.nregs && val > 0) {
        post_sb->reg_n_calls_crossed[r] = val;
      }
    }
  }
  if (opt_level <= 0 && !pre_cfg.sideband.basic_block_live_at_start.empty()) {
    for (const auto& [bb_idx, live_set] : pre_cfg.sideband.basic_block_live_at_start) {
      if (bb_idx < 0) {
        continue;
      }
      for (int r : live_set) {
        if (r >= 0 && r < prog.nregs) {
          post_sb->basic_block_live_at_start[bb_idx].insert(r);
        }
      }
    }
  }
}

std::string DiffFlowSideband(const RtlSidebandState& actual, const RtlSidebandState& expected) {
  std::vector<std::string> parts;
  if (actual.max_regno != expected.max_regno) {
    parts.push_back(
        absl::StrFormat("max_regno got %d != exp %d", actual.max_regno, expected.max_regno));
  }
  if (actual.basic_block_live_at_start != expected.basic_block_live_at_start) {
    absl::btree_set<int> bbs;
    for (const auto& [b, _] : actual.basic_block_live_at_start) bbs.insert(b);
    for (const auto& [b, _] : expected.basic_block_live_at_start) bbs.insert(b);
    std::vector<std::string> bdiffs;
    for (int b : bbs) {
      auto a_it = actual.basic_block_live_at_start.find(b);
      auto e_it = expected.basic_block_live_at_start.find(b);
      absl::btree_set<int> aset;
      absl::btree_set<int> eset;
      if (a_it != actual.basic_block_live_at_start.end()) {
        aset.insert(a_it->second.begin(), a_it->second.end());
      }
      if (e_it != expected.basic_block_live_at_start.end()) {
        eset.insert(e_it->second.begin(), e_it->second.end());
      }
      if (aset != eset) {
        bdiffs.push_back(absl::StrFormat("B%d: got {%s} != exp {%s}", b, absl::StrJoin(aset, ","),
                                         absl::StrJoin(eset, ",")));
        if (bdiffs.size() >= 4) break;
      }
    }
    if (!bdiffs.empty()) {
      parts.push_back(absl::StrCat("live_at_start[", absl::StrJoin(bdiffs, "; "), "]"));
    }
  }
  if (std::string d = DiffIntMap("reg_n_refs", actual.reg_n_refs, expected.reg_n_refs);
      !d.empty()) {
    parts.push_back(std::move(d));
  }
  if (std::string d = DiffIntMap("reg_n_sets", actual.reg_n_sets, expected.reg_n_sets);
      !d.empty()) {
    parts.push_back(std::move(d));
  }
  if (std::string d = DiffIntMap("reg_n_deaths", actual.reg_n_deaths, expected.reg_n_deaths);
      !d.empty()) {
    parts.push_back(std::move(d));
  }
  if (std::string d =
          DiffIntMap("reg_live_length", actual.reg_live_length, expected.reg_live_length);
      !d.empty()) {
    parts.push_back(std::move(d));
  }
  if (std::string d = DiffIntMap("reg_n_calls_crossed", actual.reg_n_calls_crossed,
                                 expected.reg_n_calls_crossed);
      !d.empty()) {
    parts.push_back(std::move(d));
  }
  if (actual.saved_gpr_regnos != expected.saved_gpr_regnos) {
    parts.push_back(absl::StrFormat("saved_gpr got [%s] != exp [%s]",
                                    absl::StrJoin(actual.saved_gpr_regnos, ","),
                                    absl::StrJoin(expected.saved_gpr_regnos, ",")));
  }
  if (actual.saved_fpr_regnos != expected.saved_fpr_regnos) {
    parts.push_back(absl::StrFormat("saved_fpr got [%s] != exp [%s]",
                                    absl::StrJoin(actual.saved_fpr_regnos, ","),
                                    absl::StrJoin(expected.saved_fpr_regnos, ",")));
  }
  return absl::StrJoin(parts, " | ");
}

std::string DiffFindBasicBlocksSideband(const RtlControlFlowGraph& actual_cfg,
                                        const RtlControlFlowGraph& expected_cfg) {
  std::vector<std::string> parts;
  if (std::string base = DiffFlowSideband(actual_cfg.sideband, expected_cfg.sideband);
      !base.empty()) {
    parts.push_back(std::move(base));
  }
  if (actual_cfg.sideband.pointer_regnos != expected_cfg.sideband.pointer_regnos) {
    parts.push_back(absl::StrFormat("pointer_regnos got [%s] != exp [%s]",
                                    absl::StrJoin(actual_cfg.sideband.pointer_regnos, ","),
                                    absl::StrJoin(expected_cfg.sideband.pointer_regnos, ",")));
  }
  if (std::string d = DiffIntMap("reg_renumber", actual_cfg.sideband.reg_renumber,
                                 expected_cfg.sideband.reg_renumber, /*default_val=*/-1);
      !d.empty()) {
    parts.push_back(std::move(d));
  }
  if (actual_cfg.sideband.cse_jumps_altered != expected_cfg.sideband.cse_jumps_altered) {
    parts.push_back(absl::StrFormat("cse_jumps_altered got %s != exp %s",
                                    actual_cfg.sideband.cse_jumps_altered ? "true" : "false",
                                    expected_cfg.sideband.cse_jumps_altered ? "true" : "false"));
  }
  if (actual_cfg.rpo_blocks.size() != expected_cfg.rpo_blocks.size()) {
    parts.push_back(absl::StrFormat("addr_vec_targets block_count got %zu != exp %zu",
                                    actual_cfg.rpo_blocks.size(), expected_cfg.rpo_blocks.size()));
  } else {
    for (size_t b = 0; b < actual_cfg.rpo_blocks.size(); ++b) {
      if (actual_cfg.rpo_blocks[b].addr_vec_targets !=
          expected_cfg.rpo_blocks[b].addr_vec_targets) {
        parts.push_back(
            absl::StrFormat("B%zu addr_vec_targets got [%s] != exp [%s]", b,
                            absl::StrJoin(actual_cfg.rpo_blocks[b].addr_vec_targets, ","),
                            absl::StrJoin(expected_cfg.rpo_blocks[b].addr_vec_targets, ",")));
      }
    }
  }
  return absl::StrJoin(parts, " | ");
}

}  // namespace

absl::StatusOr<FlowPassResult> RunFlowPass(const RtlControlFlowGraph& pre_cfg,
                                           const CompilationProfile& profile,
                                           FlowDispatchMode mode) {
  LinearFlowProgram prog;
  if (absl::Status st = BuildLinearChain(pre_cfg, profile, &prog); !st.ok()) {
    return st;
  }
  const std::vector<int> pointer_regnos = CollectMaterializedExplicitPointerRegnos(pre_cfg, prog);

  if (prog.parsed_flags.opt_level <= 0) {
    return RunStupidFlowModel(pre_cfg, &prog, pointer_regnos, mode);
  }
  if (absl::Status st = PartitionGccBasicBlocks(&prog); !st.ok()) {
    return st;
  }
  return RunOptimizedFlowModel(pre_cfg, &prog, pointer_regnos, mode);
}

FlowReplayResult VerifyFlowReplay(const RtlControlFlowGraph& candidate_pre_cfg,
                                  const RtlControlFlowGraph& expected_flow_cfg,
                                  const CompilationProfile& profile, FlowDispatchMode mode) {
  FlowReplayResult res;
  absl::StatusOr<FlowPassResult> run = RunFlowPass(candidate_pre_cfg, profile, mode);
  if (!run.ok()) {
    res.exact_rtl_match = false;
    res.exact_sideband_match = false;
    res.first_diff_detail = std::string(run.status().message());
    return res;
  }

  res.deleted_insns = std::move(run->deleted_insns);
  const RtlControlFlowGraph& actual = run->post_cfg;
  const RtlCfgPassComparison cmp = actual.CompareAgainst(expected_flow_cfg);
  res.exact_rtl_match = cmp.MatchesExactly();
  res.first_diff_detail = cmp.mismatch_detail;

  const std::string sb_diff = DiffFlowSideband(actual.sideband, expected_flow_cfg.sideband);
  res.exact_sideband_match = sb_diff.empty();
  res.sideband_diff_detail = sb_diff;

  if (!res.exact_rtl_match) {
    const size_t act_n = actual.rpo_blocks.size();
    const size_t exp_n = expected_flow_cfg.rpo_blocks.size();
    const size_t min_n = std::min(act_n, exp_n);
    for (size_t b = 0; b < min_n; ++b) {
      const RtlBasicBlock& ab = actual.rpo_blocks[b];
      const RtlBasicBlock& eb = expected_flow_cfg.rpo_blocks[b];
      bool blk_bad = (ab.successors != eb.successors) ||
                     (ab.instructions.size() != eb.instructions.size()) ||
                     (ab.LoopNotes() != eb.LoopNotes());
      if (!blk_bad) {
        for (size_t i = 0; i < ab.instructions.size(); ++i) {
          if (CanonicalizeRtlPattern(ab.instructions[i]) !=
              CanonicalizeRtlPattern(eb.instructions[i])) {
            blk_bad = true;
            std::vector<int> dead_order;
            if (ExtractPreferredDeadNoteOrderIfPermutationOnly(ab.instructions[i],
                                                               eb.instructions[i], &dead_order)) {
              res.preferred_block_dead_note_orders[b][i] = std::move(dead_order);
            }
          }
          const bool a_has_fu =
              (i < ab.rtl_insns.size()) && ab.rtl_insns[i].has_explicit_call_fusage;
          const bool e_has_fu =
              (i < eb.rtl_insns.size()) && eb.rtl_insns[i].has_explicit_call_fusage;
          if (a_has_fu != e_has_fu ||
              (a_has_fu && ab.rtl_insns[i].call_fusage != eb.rtl_insns[i].call_fusage)) {
            blk_bad = true;
          }
        }
      }
      if (blk_bad) {
        res.mismatched_blocks.insert(b);
      }
    }
    for (size_t b = min_n; b < std::max(act_n, exp_n); ++b) {
      res.mismatched_blocks.insert(b);
    }
  }
  return res;
}

absl::StatusOr<FindBasicBlocksPassResult> RunFindBasicBlocksPass(
    const RtlControlFlowGraph& pre_cfg, const CompilationProfile& profile) {
  LinearFlowProgram prog;
  if (absl::Status st = BuildLinearChain(pre_cfg, profile, &prog); !st.ok()) {
    return st;
  }
  const std::vector<int> pointer_regnos = CollectMaterializedExplicitPointerRegnos(pre_cfg, prog);
  const std::vector<uint8_t> regs_ever_live = CollectMaterializedRegsEverLive(pre_cfg, prog);

  FindBasicBlocksPassResult out;
  if (prog.parsed_flags.opt_level > 0) {
    PartitionOptions opts;
    opts.validate_propagate_loop_depth = false;
    opts.pruned_unreachable_blocks = &out.pruned_unreachable_blocks;
    opts.deleted_redundant_jumps = &out.deleted_redundant_jumps;
    if (absl::Status st = PartitionGccBasicBlocks(&prog, opts); !st.ok()) {
      return st;
    }
    out.block_loop_depth.reserve(prog.gcc_blocks.size());
    out.block_drops_in.reserve(prog.gcc_blocks.size());
    for (const FlowBasicBlock& bb : prog.gcc_blocks) {
      out.block_loop_depth.push_back(bb.loop_depth);
      out.block_drops_in.push_back(bb.drops_in);
    }
  }

  FlowPassResult tmp;
  DematerializeLinearChain(pre_cfg, prog, /*bb_live_at_start=*/nullptr, regs_ever_live,
                           pointer_regnos, /*strip_call_notes=*/true, &tmp);
  CopyMaterializedSidebandForFindBasicBlocks(pre_cfg, prog, prog.parsed_flags.opt_level,
                                             &tmp.post_cfg.sideband);
  out.post_cfg = std::move(tmp.post_cfg);
  out.out_block_to_in_block = std::move(tmp.out_block_to_in_block);
  return out;
}

FindBasicBlocksReplayResult VerifyFindBasicBlocksReplay(
    const RtlControlFlowGraph& candidate_pre_cfg, const RtlControlFlowGraph& expected_post_cfg,
    const CompilationProfile& profile) {
  FindBasicBlocksReplayResult res;
  absl::StatusOr<FindBasicBlocksPassResult> run =
      RunFindBasicBlocksPass(candidate_pre_cfg, profile);
  if (!run.ok()) {
    res.exact_rtl_match = false;
    res.exact_sideband_match = false;
    res.first_diff_detail = std::string(run.status().message());
    return res;
  }

  res.pruned_unreachable_blocks = run->pruned_unreachable_blocks;
  res.deleted_redundant_jumps = run->deleted_redundant_jumps;

  const RtlControlFlowGraph& actual = run->post_cfg;
  const RtlCfgPassComparison cmp = actual.CompareAgainst(expected_post_cfg);
  res.exact_rtl_match = cmp.MatchesExactly();
  res.first_diff_detail = cmp.mismatch_detail;

  const std::string sb_diff = DiffFindBasicBlocksSideband(actual, expected_post_cfg);
  res.exact_sideband_match = sb_diff.empty();
  res.sideband_diff_detail = sb_diff;

  if (!res.exact_rtl_match) {
    // Blame pruned unreachable input blocks directly ONLY when `candidate_pre_cfg`
    // and `expected_post_cfg` share identical block-index coordinates.
    if (!run->pruned_unreachable_blocks.empty() &&
        candidate_pre_cfg.rpo_blocks.size() == expected_post_cfg.rpo_blocks.size()) {
      res.mismatched_blocks = run->pruned_unreachable_blocks;
      return res;
    }
    const size_t act_n = actual.rpo_blocks.size();
    const size_t exp_n = expected_post_cfg.rpo_blocks.size();
    const size_t min_n = std::min(act_n, exp_n);
    for (size_t b = 0; b < min_n; ++b) {
      const RtlBasicBlock& ab = actual.rpo_blocks[b];
      const RtlBasicBlock& eb = expected_post_cfg.rpo_blocks[b];
      bool blk_bad = (ab.successors != eb.successors) ||
                     (ab.instructions.size() != eb.instructions.size()) ||
                     (ab.LoopNotes() != eb.LoopNotes());
      if (!blk_bad) {
        for (size_t i = 0; i < ab.instructions.size(); ++i) {
          if (CanonicalizeRtlPattern(ab.instructions[i]) !=
              CanonicalizeRtlPattern(eb.instructions[i])) {
            blk_bad = true;
          }
          const bool a_has_fu =
              (i < ab.rtl_insns.size()) && ab.rtl_insns[i].has_explicit_call_fusage;
          const bool e_has_fu =
              (i < eb.rtl_insns.size()) && eb.rtl_insns[i].has_explicit_call_fusage;
          if (a_has_fu != e_has_fu ||
              (a_has_fu && ab.rtl_insns[i].call_fusage != eb.rtl_insns[i].call_fusage)) {
            blk_bad = true;
          }
        }
      }
      if (blk_bad) {
        res.mismatched_blocks.insert(b);
      }
    }
    for (size_t b = min_n; b < std::max(act_n, exp_n); ++b) {
      res.mismatched_blocks.insert(b);
    }
  }
  return res;
}

RtlControlFlowGraph StripFlowNotesAndSideband(const RtlControlFlowGraph& flow_cfg) {
  RtlControlFlowGraph out = flow_cfg;
  out.pass = RtlPassKind::kFlow;
  out.sideband.basic_block_live_at_start.clear();
  out.sideband.reg_n_refs.clear();
  out.sideband.reg_n_sets.clear();
  out.sideband.reg_n_deaths.clear();
  out.sideband.reg_live_length.clear();
  out.sideband.reg_n_calls_crossed.clear();
  out.sideband.reg_renumber.clear();
  out.sideband.saved_gpr_regnos.clear();
  out.sideband.saved_fpr_regnos.clear();

  for (RtlBasicBlock& blk : out.rpo_blocks) {
    if (blk.rtl_insns.size() != blk.instructions.size()) {
      blk.SyncRtlInsnsFromInstructions();
    }
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      if (ParseRtlLoopNoteKind(blk.instructions[i]).has_value()) {
        continue;
      }
      auto pn = ParsePatternAndNotes(blk.instructions[i]);
      if (!pn.ok() || pn->pattern.op == RtlOp::kNote) {
        continue;
      }
      const bool is_call =
          blk.rtl_insns[i].has_explicit_call_fusage || IsCallPatternAst(pn->pattern);
      if (is_call) {
        continue;
      }
      const size_t before_n = pn->reg_notes.size();
      StripLivenessNotes(&pn->reg_notes);
      if (pn->reg_notes.size() != before_n) {
        std::string formatted = FormatFlowPatternAndNotes(*pn);
        blk.instructions[i] = formatted;
        blk.rtl_insns[i].canonical_pattern = std::move(formatted);
      }
    }
  }
  return out;
}

namespace {

bool ParseCanonicalLabelToken(std::string_view tok, size_t* out_idx) {
  if (tok.size() < 2 || tok[0] != 'L') {
    return false;
  }
  tok.remove_prefix(1);
  return absl::SimpleAtoi(tok, out_idx);
}

struct ParsedLabelDeficitBlocks {
  std::vector<std::vector<RtlPatternAndNotes>> parsed_blocks;
  std::vector<std::vector<bool>> is_note_blocks;
};

ParsedLabelDeficitBlocks ParseBlocksForLabelDeficit(const RtlControlFlowGraph& cfg) {
  const size_t n_blocks = cfg.rpo_blocks.size();
  ParsedLabelDeficitBlocks out;
  out.parsed_blocks.resize(n_blocks);
  out.is_note_blocks.resize(n_blocks);
  for (size_t b = 0; b < n_blocks; ++b) {
    const RtlBasicBlock& blk = cfg.rpo_blocks[b];
    out.parsed_blocks[b].resize(blk.instructions.size());
    out.is_note_blocks[b].assign(blk.instructions.size(), false);
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      if (ParseRtlLoopNoteKind(blk.instructions[i]).has_value()) {
        out.is_note_blocks[b][i] = true;
        continue;
      }
      auto pn = ParsePatternAndNotes(blk.instructions[i]);
      if (!pn.ok()) {
        out.is_note_blocks[b][i] = true;
        continue;
      }
      if (pn->pattern.op == RtlOp::kNote) {
        out.is_note_blocks[b][i] = true;
        out.parsed_blocks[b][i] = std::move(*pn);
        continue;
      }
      if (i < blk.rtl_insns.size() && blk.rtl_insns[i].has_explicit_call_fusage &&
          !pn->has_explicit_call_fusage) {
        pn->has_explicit_call_fusage = true;
        pn->call_fusage = blk.rtl_insns[i].call_fusage;
      }
      out.parsed_blocks[b][i] = std::move(*pn);
    }
  }
  return out;
}

void EnumerateRankedSubsetsDfs(const std::vector<size_t>& eligible, size_t k, size_t start_idx,
                               size_t max_subsets, std::vector<size_t>* current,
                               std::vector<std::vector<size_t>>* out) {
  if (out->size() >= max_subsets) {
    return;
  }
  if (current->size() == k) {
    out->push_back(*current);
    return;
  }
  const size_t need = k - current->size();
  for (size_t i = start_idx; i + need <= eligible.size() && out->size() < max_subsets; ++i) {
    current->push_back(eligible[i]);
    EnumerateRankedSubsetsDfs(eligible, k, i + 1, max_subsets, current, out);
    current->pop_back();
  }
}

}  // namespace

LabelDeficitAnalysis AnalyzeLabelDeficitSegments(const RtlControlFlowGraph& cfg, int opt_level) {
  LabelDeficitAnalysis result;
  const size_t n_blocks = cfg.rpo_blocks.size();
  if (n_blocks == 0) {
    return result;
  }
  const ParsedLabelDeficitBlocks parsed = ParseBlocksForLabelDeficit(cfg);

  std::vector<bool> block_needs_label(n_blocks, false);
  std::vector<bool> has_tablejump_label(n_blocks, false);
  std::vector<bool> emits_trailing_barrier(n_blocks, false);
  std::vector<bool> ends_with_cond_jump(n_blocks, false);
  std::vector<bool> is_note_only(n_blocks, false);
  absl::btree_set<std::string> tablejump_label_tokens;
  absl::btree_map<std::string, size_t> token_to_block;
  absl::btree_set<size_t> reg_label_target_blocks;
  absl::btree_set<size_t> protected_unlabeled_indices;
  absl::btree_map<AnchorKey, size_t> anchors;

  auto record_anchor = [&](AnchorKey key, size_t obs_idx) {
    auto [it, inserted] = anchors.try_emplace(key, obs_idx);
    if (!inserted && it->second != obs_idx) {
      result.has_conflicting_anchors = true;
    }
  };

  // Pass 1: jump targets, tablejump labels, and trailing-barrier emission.
  for (size_t b = 0; b < n_blocks; ++b) {
    const RtlBasicBlock& blk = cfg.rpo_blocks[b];
    if (blk.has_label) {
      block_needs_label[b] = true;
    }
    if (!blk.instructions.empty()) {
      is_note_only[b] = std::all_of(parsed.is_note_blocks[b].begin(),
                                    parsed.is_note_blocks[b].end(), [](bool v) { return v; });
    }
    bool emitted_any_jump = false;
    bool ends_with_uncond = false;
    if (!blk.instructions.empty() && !parsed.is_note_blocks[b].back()) {
      const RtlPatternAndNotes& last_pn = parsed.parsed_blocks[b].back();
      const bool last_is_call =
          last_pn.has_explicit_call_fusage || IsCallPatternAst(last_pn.pattern);
      if (!last_is_call && IsJumpPatternAst(last_pn.pattern)) {
        emitted_any_jump = true;
        ends_with_uncond = IsUncondJumpOrReturnOrTableJumpTopExpr(last_pn.pattern);
        ends_with_cond_jump[b] = !ends_with_uncond;
        if (IsTableJumpExpr(last_pn.pattern)) {
          const std::string tbl_tok = ExtractTablejumpLabelTokenAst(last_pn.pattern);
          if (!tbl_tok.empty()) {
            has_tablejump_label[b] = true;
            tablejump_label_tokens.insert(tbl_tok);
            size_t obs_k = 0;
            if (ParseCanonicalLabelToken(tbl_tok, &obs_k)) {
              record_anchor(AnchorKey{b, AnchorSlot::kTableJumpAfterBlock}, obs_k);
            }
          }
          for (size_t t : blk.addr_vec_targets) {
            if (t < n_blocks) {
              block_needs_label[t] = true;
            }
          }
        } else {
          std::vector<std::string> refs;
          CollectLabelRefTokensInExpr(last_pn.pattern, &refs);
          if (!refs.empty() && !blk.successors.empty()) {
            size_t target_b = blk.successors[0];
            if (blk.successors.size() >= 2 && blk.successors[0] == b + 1) {
              target_b = blk.successors[1];
            }
            if (target_b < n_blocks) {
              block_needs_label[target_b] = true;
              token_to_block.try_emplace(refs[0], target_b);
              size_t obs_k = 0;
              if (ParseCanonicalLabelToken(refs[0], &obs_k)) {
                record_anchor(AnchorKey{target_b, AnchorSlot::kBlockHead}, obs_k);
              }
            }
          }
        }
      }
    }
    for (size_t s : blk.successors) {
      if (s < n_blocks && (s != b + 1 || ends_with_uncond)) {
        block_needs_label[s] = true;
      }
    }
    const bool synthesized_uncond = !ends_with_uncond && !emitted_any_jump &&
                                    blk.successors.size() == 1 && blk.successors[0] != b + 1 &&
                                    blk.successors[0] < n_blocks &&
                                    block_needs_label[blk.successors[0]];
    emits_trailing_barrier[b] = ends_with_uncond || synthesized_uncond || blk.has_trailing_barrier;
  }

  // Pass 2: non-jump `(label_ref L<k>)` and `REG_LABEL (code_label L<k>)` anchors
  // (`gcc_context.cc:3118-3145`).
  for (size_t b = 0; b < n_blocks; ++b) {
    const RtlBasicBlock& blk = cfg.rpo_blocks[b];
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      if (parsed.is_note_blocks[b][i]) {
        continue;
      }
      const RtlPatternAndNotes& pn = parsed.parsed_blocks[b][i];
      if (i + 1 == blk.instructions.size() && blk.successors.empty() &&
          IsJumpPatternAst(pn.pattern)) {
        continue;
      }
      auto process_token = [&](const std::string& tok, bool is_reg_label) {
        if (tablejump_label_tokens.contains(tok)) {
          return;
        }
        if (auto it = token_to_block.find(tok); it != token_to_block.end()) {
          if (is_reg_label) {
            reg_label_target_blocks.insert(it->second);
          }
          size_t obs_k = 0;
          if (ParseCanonicalLabelToken(tok, &obs_k)) {
            record_anchor(AnchorKey{it->second, AnchorSlot::kBlockHead}, obs_k);
          }
          return;
        }
        std::string_view num_part = tok;
        if (!num_part.empty() && num_part[0] == 'L') {
          num_part.remove_prefix(1);
        }
        size_t idx = 0;
        if (absl::SimpleAtoi(num_part, &idx) && idx < n_blocks) {
          const bool shifted_unlabeled = (idx + 1 < n_blocks && !block_needs_label[idx]);
          const size_t target_b = shifted_unlabeled ? (idx + 1) : idx;
          if (shifted_unlabeled) {
            protected_unlabeled_indices.insert(idx);
          }
          block_needs_label[target_b] = true;
          token_to_block.try_emplace(tok, target_b);
          if (is_reg_label) {
            reg_label_target_blocks.insert(target_b);
          }
          size_t obs_k = 0;
          if (ParseCanonicalLabelToken(tok, &obs_k)) {
            record_anchor(AnchorKey{target_b, AnchorSlot::kBlockHead}, obs_k);
          }
        }
      };

      std::vector<std::string> pat_refs;
      CollectLabelRefTokensInExpr(pn.pattern, &pat_refs);
      for (const std::string& tok : pat_refs) {
        process_token(tok, /*is_reg_label=*/false);
      }
      for (const RtlRegNote& note : pn.reg_notes) {
        std::vector<std::string> note_refs;
        CollectLabelRefTokensInExpr(note.datum, &note_refs);
        const bool is_rl = (note.kind == RtlMachineMode::kRegLabel);
        for (const std::string& tok : note_refs) {
          process_token(tok, is_rl);
        }
      }
    }
  }

  if (result.has_conflicting_anchors || anchors.empty()) {
    return result;
  }

  std::vector<bool> emits_label(n_blocks, false);
  for (size_t b = 0; b < n_blocks; ++b) {
    emits_label[b] = block_needs_label[b] || cfg.rpo_blocks[b].has_unreachable_entry_label;
  }

  // Compute `-O1+` reachability seeded from `{0}` U `reg_label_target_blocks`
  // (`flow.c:426-427, 477-481, 499-501`).
  std::vector<bool> reachable(n_blocks, false);
  if (opt_level > 0) {
    std::queue<size_t> q;
    auto mark_live = [&](size_t b) {
      if (b < n_blocks && !reachable[b]) {
        reachable[b] = true;
        q.push(b);
      }
    };
    mark_live(0);
    for (size_t rl_b : reg_label_target_blocks) {
      mark_live(rl_b);
    }
    while (!q.empty()) {
      const size_t b = q.front();
      q.pop();
      for (size_t s : cfg.rpo_blocks[b].successors) {
        mark_live(s);
      }
      for (size_t t : cfg.rpo_blocks[b].addr_vec_targets) {
        mark_live(t);
      }
      if (!emits_trailing_barrier[b] && b + 1 < n_blocks) {
        mark_live(b + 1);
      }
    }
  }

  // Precompute cumulative emitted-label counts before each anchor slot.
  std::vector<size_t> cur_before_head(n_blocks, 0);
  std::vector<size_t> cur_before_tbl(n_blocks, 0);
  size_t running_lbl = 0;
  for (size_t b = 0; b < n_blocks; ++b) {
    cur_before_head[b] = running_lbl;
    if (emits_label[b]) {
      ++running_lbl;
    }
    cur_before_tbl[b] = running_lbl;
    if (has_tablejump_label[b]) {
      ++running_lbl;
    }
  }

  // Partition anchors starting from pre-block-0 sentinel so B0 is included in `[0, first_anchor)`.
  bool has_prev = false;
  size_t prev_b = 0;
  size_t prev_obs = 0;
  size_t prev_cur = 0;
  for (const auto& [key, cur_obs] : anchors) {
    const size_t cur_c = (key.slot == AnchorSlot::kBlockHead) ? cur_before_head[key.block_idx]
                                                              : cur_before_tbl[key.block_idx];
    const size_t delta_c = cur_c - prev_cur;
    const bool negative_deficit = (cur_obs < prev_obs) || ((cur_obs - prev_obs) < delta_c);
    const size_t deficit = negative_deficit ? 0 : ((cur_obs - prev_obs) - delta_c);

    const size_t lo = has_prev ? (prev_b + 1) : 0;
    const bool has_window = (key.slot == AnchorSlot::kTableJumpAfterBlock)
                                ? (lo <= key.block_idx)
                                : (key.block_idx > 0 && lo < key.block_idx);
    const size_t hi = (key.slot == AnchorSlot::kTableJumpAfterBlock)
                          ? key.block_idx
                          : (key.block_idx > 0 ? key.block_idx - 1 : 0);

    has_prev = true;
    prev_b = key.block_idx;
    prev_obs = cur_obs;
    prev_cur = cur_c;

    if (negative_deficit) {
      result.has_unsolvable_deficit = true;
      continue;
    }
    if (deficit == 0) {
      continue;
    }

    std::vector<size_t> eligible;
    if (has_window) {
      for (size_t u = lo; u <= hi; ++u) {
        if (emits_label[u] || protected_unlabeled_indices.contains(u)) {
          continue;
        }
        // Exclude `u > 0` preceded by an empty label-only block with no trailing barrier
        // (avoids consecutive-`CODE_LABEL` coalescing in `gcc_context.cc:3755-3777`).
        if (u > 0 && cfg.rpo_blocks[u - 1].instructions.empty() && emits_label[u - 1] &&
            !emits_trailing_barrier[u - 1]) {
          continue;
        }
        if (opt_level > 0) {
          if (!reachable[u]) {
            continue;
          }
          if (is_note_only[u] && u > 0 && emits_trailing_barrier[u - 1]) {
            continue;
          }
        }
        eligible.push_back(u);
      }
    }

    if (eligible.size() < deficit) {
      result.has_unsolvable_deficit = true;
      continue;
    }

    const size_t min_u = eligible.front();
    const size_t max_u = eligible.back();
    auto rank_tier = [&](size_t u) -> int {
      if (u > 0 && ends_with_cond_jump[u - 1]) return 0;
      if (u > 0 && emits_trailing_barrier[u - 1]) return 1;
      if (u == 0) return 2;
      return 3;
    };
    std::sort(eligible.begin(), eligible.end(), [&](size_t a, size_t b) {
      const int ta = rank_tier(a);
      const int tb = rank_tier(b);
      return (ta != tb) ? (ta < tb) : (a < b);
    });

    result.segments.push_back(LabelDeficitSegment{
        .anchor = key,
        .deficit = deficit,
        .eligible_ranked = std::move(eligible),
        .scope_min_block = (min_u > 0) ? (min_u - 1) : 0,
        .scope_max_block = max_u,
    });
  }
  return result;
}

std::vector<std::vector<size_t>> EnumerateRankedLabelDeficitSubsets(
    const std::vector<size_t>& eligible_ranked, size_t deficit, size_t max_subsets) {
  std::vector<std::vector<size_t>> out;
  if (deficit == 0 || max_subsets == 0 || eligible_ranked.size() < deficit) {
    return out;
  }
  std::vector<size_t> current;
  current.reserve(deficit);
  EnumerateRankedSubsetsDfs(eligible_ranked, deficit, /*start_idx=*/0, max_subsets, &current, &out);
  return out;
}

}  // namespace rom_nom_nom::lifter::flow_model
