#include "lifter/invert_schedule_block.h"

#include <algorithm>
#include <array>
#include <bitset>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"
#include "absl/types/span.h"
#include "core/compiler_flags.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "lifter/mips_idiom_utils.h"
#include "lifter/mips_reg_alloc_common.h"
#include "lifter/post_reload_noop_move_model.h"
#include "lifter/reconstruct_hard_reg_liveness.h"
#include "lifter/rtl_liveness.h"
#include "lifter/sched_model.h"
#include "lifter/sched_post_reload_projection.h"
#include "lifter/stack_frame_slot_classifier.h"

namespace rom_nom_nom::lifter {
namespace {

// Architectural MIPS hard register numbers used in `mips.c` prologue/epilogue
// generation (`GP_ARG_FIRST..GP_ARG_LAST`, `MIPS_TEMP1_REGNUM`,
// `MIPS_TEMP2_REGNUM`, `STACK_POINTER_REGNUM`, `FRAME_POINTER_REGNUM`,
// `GP_REG_FIRST + 31`).
constexpr int kMipsFirstArgGpr = 4;
constexpr int kMipsLastArgGpr = 7;
constexpr int kMipsTemp1Regno = 12;
constexpr int kMipsTemp2Regno = 13;
constexpr int kMipsSpRegno = 29;
constexpr int kMipsFpRegno = 30;
constexpr int kMipsRaRegno = 31;
constexpr int kMipsFirstCalleeSavedGpr = 16;
constexpr int kMipsLastCalleeSavedGpr = 23;
constexpr int kMipsFirstFpr = 32;
constexpr int kMipsLastFpr = 63;
constexpr int kMipsFirstCalleeSavedFpr = 52;
constexpr int kMipsHiRegno = 64;
constexpr int kMipsLoRegno = 65;
constexpr int kMipsAccumRegno = 66;

int HardRegSpanCount(int regno, RtlMachineMode mode, bool gp64, bool fp64) {
  if (regno >= 0 && regno < kMipsFirstPseudoRegister) {
    return MipsHardRegNregs(regno, mode, gp64, fp64);
  }
  return 1;
}

void InsertRegSpan(int regno, RtlMachineMode mode, bool gp64, bool fp64,
                   absl::btree_set<int>* set) {
  if (regno < 0) {
    return;
  }
  const int count = HardRegSpanCount(regno, mode, gp64, fp64);
  for (int i = 0; i < count; ++i) {
    set->insert(regno + i);
  }
}

bool ContainsUnknownOrMalformedOp(const RtlExpr& expr, size_t num_blocks,
                                  bool allow_return = false) {
  if (expr.op == RtlOp::kUnknown) {
    return true;
  }
  if (expr.op == RtlOp::kReg && expr.RegNo() < 0) {
    return true;
  }
  if (expr.op == RtlOp::kReturn && !allow_return) {
    return true;
  }
  if (expr.op == RtlOp::kSequence) {
    if (expr.children.size() != 2 || expr.children[0].op != RtlOp::kJumpInsn ||
        expr.children[1].op != RtlOp::kInsn || expr.children[1].children.empty()) {
      return true;
    }
  }
  if (expr.op == RtlOp::kAddrVec || expr.op == RtlOp::kAddrDiffVec) {
    for (const RtlExpr& child : expr.children) {
      if (child.op == RtlOp::kLabelRef && !child.str_val.empty()) {
        if (child.str_val[0] == 'L' && child.str_val.size() > 1) {
          size_t idx = 0;
          bool all_digits = true;
          for (size_t k = 1; k < child.str_val.size(); ++k) {
            const char c = child.str_val[k];
            if (c < '0' || c > '9') {
              all_digits = false;
              break;
            }
            idx = idx * 10 + static_cast<size_t>(c - '0');
          }
          if (all_digits && idx >= num_blocks) {
            return true;
          }
        }
      }
    }
  }
  const bool child_allow_return = (expr.op == RtlOp::kParallel);
  for (const RtlExpr& child : expr.children) {
    if (ContainsUnknownOrMalformedOp(child, num_blocks, child_allow_return)) {
      return true;
    }
  }
  return false;
}

bool ValidateScheduledCfg(const RtlControlFlowGraph& cfg) {
  if (cfg.rpo_blocks.empty()) {
    return false;
  }
  const size_t n_blocks = cfg.rpo_blocks.size();
  for (size_t b = 0; b < n_blocks; ++b) {
    const RtlBasicBlock& blk = cfg.rpo_blocks[b];
    if (blk.id != static_cast<uint32_t>(b)) {
      return false;
    }
    for (size_t succ : blk.successors) {
      if (succ >= n_blocks) {
        return false;
      }
    }
    for (size_t target : blk.addr_vec_targets) {
      if (target >= n_blocks) {
        return false;
      }
    }
    for (const std::string& pat : blk.instructions) {
      if (pat.empty()) {
        return false;
      }
      auto parsed_or = ParsePatternAndNotes(pat);
      if (!parsed_or.ok()) {
        return false;
      }
      if (ContainsUnknownOrMalformedOp(parsed_or->pattern, n_blocks)) {
        return false;
      }
      for (const RtlRegNote& note : parsed_or->reg_notes) {
        if (ContainsUnknownOrMalformedOp(note.datum, n_blocks)) {
          return false;
        }
      }
      for (const RtlExpr& fu : parsed_or->call_fusage) {
        if (ContainsUnknownOrMalformedOp(fu, n_blocks)) {
          return false;
        }
      }
    }
    for (const RtlInsn& insn : blk.rtl_insns) {
      for (const RtlExpr& fu : insn.call_fusage) {
        if (ContainsUnknownOrMalformedOp(fu, n_blocks)) {
          return false;
        }
      }
    }
  }
  for (const auto& [regno, hr] : cfg.sideband.reg_renumber) {
    if (regno < kMipsFirstPseudoRegister || hr < -1 || hr >= kMipsFirstPseudoRegister) {
      return false;
    }
  }
  for (const auto& [regno, _] : cfg.sideband.reg_n_refs) {
    if (regno < 0) return false;
  }
  for (const auto& [regno, _] : cfg.sideband.reg_n_sets) {
    if (regno < 0) return false;
  }
  for (const auto& [regno, _] : cfg.sideband.reg_n_deaths) {
    if (regno < 0) return false;
  }
  for (const auto& [regno, _] : cfg.sideband.reg_live_length) {
    if (regno < 0) return false;
  }
  for (const auto& [regno, _] : cfg.sideband.reg_n_calls_crossed) {
    if (regno < 0) return false;
  }
  for (const auto& [b_idx, live_set] : cfg.sideband.basic_block_live_at_start) {
    if (b_idx < 0 || static_cast<size_t>(b_idx) >= n_blocks) {
      return false;
    }
    for (int r : live_set) {
      if (r < 0) {
        return false;
      }
    }
  }
  for (int r : cfg.sideband.pointer_regnos) {
    if (r < 0) {
      return false;
    }
  }
  for (int r : cfg.sideband.saved_gpr_regnos) {
    if (r < 0 || r >= kMipsFirstPseudoRegister) {
      return false;
    }
  }
  for (int r : cfg.sideband.saved_fpr_regnos) {
    if (r < 0 || r >= kMipsFirstPseudoRegister) {
      return false;
    }
  }
  return true;
}

void CollectReadRegsFromExpr(const RtlExpr& expr, bool gp64, bool fp64,
                             absl::btree_set<int>* reads) {
  if (expr.op == RtlOp::kReg) {
    InsertRegSpan(expr.RegNo(), expr.mode, gp64, fp64, reads);
    return;
  }
  if (expr.op == RtlOp::kSubreg && !expr.children.empty() && expr.children[0].op == RtlOp::kReg) {
    InsertRegSpan(expr.children[0].RegNo(), expr.mode, gp64, fp64, reads);
    return;
  }
  for (const RtlExpr& child : expr.children) {
    CollectReadRegsFromExpr(child, gp64, fp64, reads);
  }
}

void CollectReadWriteAndMemFromDestination(const RtlExpr& dst, bool gp64, bool fp64,
                                           absl::btree_set<int>* reads,
                                           absl::btree_set<int>* writes, bool* writes_mem,
                                           bool* has_side_effects) {
  const RtlExpr* cur = &dst;
  while (cur->op == RtlOp::kSubreg || cur->op == RtlOp::kStrictLowPart ||
         cur->op == RtlOp::kZeroExtract || cur->op == RtlOp::kSignExtract) {
    if ((cur->op == RtlOp::kZeroExtract || cur->op == RtlOp::kSignExtract) &&
        cur->children.size() >= 3) {
      CollectReadRegsFromExpr(cur->children[1], gp64, fp64, reads);
      CollectReadRegsFromExpr(cur->children[2], gp64, fp64, reads);
    }
    if (cur->children.empty()) {
      return;
    }
    cur = &cur->children[0];
  }
  if (cur->op == RtlOp::kReg) {
    InsertRegSpan(cur->RegNo(), cur->mode, gp64, fp64, writes);
  } else if (cur->op == RtlOp::kMem) {
    *writes_mem = true;
    if (cur->flags.volatil) {
      *has_side_effects = true;
    }
    if (!cur->children.empty()) {
      CollectReadRegsFromExpr(cur->children[0], gp64, fp64, reads);
    }
  } else {
    CollectReadRegsFromExpr(*cur, gp64, fp64, reads);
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
  if (expr.op == RtlOp::kCall || expr.op == RtlOp::kAsmInput || expr.op == RtlOp::kAsmOperands ||
      expr.op == RtlOp::kUnspec || expr.op == RtlOp::kUnspecVolatile ||
      expr.op == RtlOp::kUnalignedLoad || expr.op == RtlOp::kUnalignedStore) {
    *has_side_effects = true;
  }
  if (expr.op == RtlOp::kReg) {
    InsertRegSpan(expr.RegNo(), expr.mode, gp64, fp64, reads);
    return;
  }
  for (const RtlExpr& child : expr.children) {
    AnalyzeSourceExpr(child, gp64, fp64, reads, reads_mem, has_side_effects);
  }
}

struct ParsedBlockInsn {
  RtlPatternAndNotes parsed;
  std::optional<RtlInsn> orig_rtl_insn;
  absl::btree_set<int> read_regs;
  absl::btree_set<int> write_regs;
  bool reads_mem = false;
  bool writes_mem = false;
  bool has_side_effects = false;
};

void AnalyzeStatementNode(const RtlExpr& stmt, bool gp64, bool fp64, ParsedBlockInsn* info) {
  if (stmt.op == RtlOp::kSet && stmt.children.size() == 2) {
    if (stmt.children[0].op == RtlOp::kPc) {
      info->has_side_effects = true;
    } else {
      CollectReadWriteAndMemFromDestination(stmt.children[0], gp64, fp64, &info->read_regs,
                                            &info->write_regs, &info->writes_mem,
                                            &info->has_side_effects);
    }
    AnalyzeSourceExpr(stmt.children[1], gp64, fp64, &info->read_regs, &info->reads_mem,
                      &info->has_side_effects);
    return;
  }
  if (stmt.op == RtlOp::kClobber && !stmt.children.empty()) {
    CollectReadWriteAndMemFromDestination(stmt.children[0], gp64, fp64, &info->read_regs,
                                          &info->write_regs, &info->writes_mem,
                                          &info->has_side_effects);
    return;
  }
  if (stmt.op == RtlOp::kUse && !stmt.children.empty()) {
    AnalyzeSourceExpr(stmt.children[0], gp64, fp64, &info->read_regs, &info->reads_mem,
                      &info->has_side_effects);
    return;
  }
  if (stmt.op == RtlOp::kParallel) {
    for (const RtlExpr& elem : stmt.children) {
      AnalyzeStatementNode(elem, gp64, fp64, info);
    }
    return;
  }
  info->has_side_effects = true;
  AnalyzeSourceExpr(stmt, gp64, fp64, &info->read_regs, &info->reads_mem, &info->has_side_effects);
}

ParsedBlockInsn BuildParsedBlockInsn(RtlPatternAndNotes parsed, bool gp64, bool fp64,
                                     std::optional<RtlInsn> orig_insn = std::nullopt) {
  ParsedBlockInsn info;
  info.parsed = std::move(parsed);
  info.orig_rtl_insn = std::move(orig_insn);
  AnalyzeStatementNode(info.parsed.pattern, gp64, fp64, &info);
  return info;
}

bool FusageListReadsReg(absl::Span<const RtlExpr> call_fusage, int regno, bool gp64, bool fp64) {
  for (const RtlExpr& usage_elem : call_fusage) {
    if (usage_elem.op == RtlOp::kUse) {
      absl::btree_set<int> fusage_reads;
      CollectReadRegsFromExpr(usage_elem, gp64, fp64, &fusage_reads);
      if (fusage_reads.contains(regno)) {
        return true;
      }
    }
  }
  return false;
}

bool CallInsnReadsArgReg(const ParsedBlockInsn& call_insn, int regno, bool gp64, bool fp64) {
  if (call_insn.read_regs.contains(regno)) {
    return true;
  }
  if (call_insn.orig_rtl_insn.has_value() && call_insn.orig_rtl_insn->has_explicit_call_fusage) {
    return FusageListReadsReg(call_insn.orig_rtl_insn->call_fusage, regno, gp64, fp64);
  }
  if (call_insn.parsed.has_explicit_call_fusage) {
    return FusageListReadsReg(call_insn.parsed.call_fusage, regno, gp64, fp64);
  }
  return false;
}

bool HasRegDeadNoteFor(const ParsedBlockInsn& insn, int regno) {
  for (const RtlRegNote& note : insn.parsed.reg_notes) {
    if (note.kind == RtlMachineMode::kRegDead && note.datum.op == RtlOp::kReg &&
        note.datum.RegNo() == regno) {
      return true;
    }
  }
  return false;
}

bool SetsAreDisjoint(const absl::btree_set<int>& a, const absl::btree_set<int>& b) {
  for (int x : a) {
    if (b.contains(x)) {
      return false;
    }
  }
  return true;
}

bool IsCallExpr(const RtlExpr& pat) {
  if (pat.op == RtlOp::kCall) {
    return true;
  }
  for (const RtlExpr& child : pat.children) {
    if (IsCallExpr(child)) {
      return true;
    }
  }
  return false;
}

bool IsPrologueSpDecrement(const RtlExpr& pat, int* out_tsize) {
  if (pat.op != RtlOp::kSet || pat.children.size() != 2) {
    return false;
  }
  const RtlExpr& dst = pat.children[0];
  const RtlExpr& src = pat.children[1];
  if (dst.op != RtlOp::kReg || dst.RegNo() != kMipsSpRegno || src.children.size() != 2 ||
      src.children[0].op != RtlOp::kReg || src.children[0].RegNo() != kMipsSpRegno) {
    return false;
  }
  if (src.op == RtlOp::kMinus) {
    if (src.children[1].op == RtlOp::kConstInt && src.children[1].int_val > 0) {
      *out_tsize = static_cast<int>(src.children[1].int_val);
      return true;
    }
    return src.children[1].op == RtlOp::kReg && src.children[1].RegNo() == kMipsTemp1Regno;
  }
  if (src.op == RtlOp::kPlus && src.children[1].op == RtlOp::kConstInt &&
      src.children[1].int_val < 0) {
    *out_tsize = static_cast<int>(-src.children[1].int_val);
    return true;
  }
  return false;
}

bool HasOnlyFlowLivenessNotes(const RtlPatternAndNotes& pn) {
  for (const RtlRegNote& note : pn.reg_notes) {
    if (note.kind != RtlMachineMode::kRegDead && note.kind != RtlMachineMode::kRegUnused) {
      return false;
    }
  }
  return true;
}

bool MatchConstIntSetToReg(const RtlExpr& pat, int regno, int64_t* out_val) {
  if (pat.op != RtlOp::kSet || pat.children.size() != 2) {
    return false;
  }
  const RtlExpr& dst = pat.children[0];
  const RtlExpr& src = pat.children[1];
  if (dst.op != RtlOp::kReg || dst.RegNo() != regno || dst.flags.volatil) {
    return false;
  }
  if (src.op == RtlOp::kConstInt) {
    *out_val = src.int_val;
    return true;
  }
  if ((src.op == RtlOp::kIor || src.op == RtlOp::kPlus) && src.mode == RtlMachineMode::kSi &&
      src.children.size() == 2 && src.children[0].op == RtlOp::kReg &&
      src.children[0].RegNo() == 0 && src.children[1].op == RtlOp::kConstInt) {
    *out_val = src.children[1].int_val;
    return true;
  }
  return false;
}

bool MatchRegIorConstInt(const RtlExpr& pat, int regno, int64_t* out_lo) {
  if (pat.op != RtlOp::kSet || pat.children.size() != 2) {
    return false;
  }
  const RtlExpr& dst = pat.children[0];
  const RtlExpr& src = pat.children[1];
  if (dst.op != RtlOp::kReg || dst.RegNo() != regno || dst.flags.volatil || src.op != RtlOp::kIor ||
      src.children.size() != 2 || src.children[0].op != RtlOp::kReg ||
      src.children[0].RegNo() != regno || src.children[1].op != RtlOp::kConstInt) {
    return false;
  }
  *out_lo = src.children[1].int_val;
  return true;
}

// Matches `< 4`-byte by-value struct/union argument right-shifts emitted by
// `mips.c:function_arg` + `mips_expand_prologue` (`mips.c:2968-2978, 4976-4992`):
//   `(set (reg:SI r) (ashiftrt:SI (reg:SI r) (const_int 24|16|8)))`
bool MatchPrologueStructArgShift(const RtlExpr& pat, int* out_regno,
                                 MipsPrologueArgSpec* out_spec) {
  if (pat.op != RtlOp::kSet || pat.children.size() != 2) {
    return false;
  }
  const RtlExpr& dst = pat.children[0];
  const RtlExpr& src = pat.children[1];
  if (dst.op != RtlOp::kReg || dst.mode != RtlMachineMode::kSi || dst.flags.volatil ||
      dst.flags.in_struct || dst.flags.integrated) {
    return false;
  }
  const int r = dst.RegNo();
  if (r < kMipsFirstArgGpr || r > kMipsLastArgGpr) {
    return false;
  }
  if (src.op != RtlOp::kAshiftrt || src.mode != RtlMachineMode::kSi || src.children.size() != 2 ||
      src.children[0].op != RtlOp::kReg || src.children[0].mode != RtlMachineMode::kSi ||
      src.children[0].RegNo() != r || src.children[0].flags.volatil ||
      src.children[0].flags.in_struct || src.children[0].flags.integrated ||
      src.children[1].op != RtlOp::kConstInt) {
    return false;
  }
  constexpr int kGccQiMode = 1;
  constexpr int kGccHiMode = 2;
  constexpr int kGccBlkMode = 26;
  switch (src.children[1].int_val) {
    case 24:
      *out_spec = MipsPrologueArgSpec{
          .kind = MipsPrologueArgKind::kStructOrUnion,
          .byte_size = 1,
          .align_bits = 8,
          .gcc_mode = kGccQiMode,
      };
      break;
    case 16:
      *out_spec = MipsPrologueArgSpec{
          .kind = MipsPrologueArgKind::kStructOrUnion,
          .byte_size = 2,
          .align_bits = 16,
          .gcc_mode = kGccHiMode,
      };
      break;
    case 8:
      *out_spec = MipsPrologueArgSpec{
          .kind = MipsPrologueArgKind::kStructOrUnion,
          .byte_size = 3,
          .align_bits = 8,
          .gcc_mode = kGccBlkMode,
      };
      break;
    default:
      return false;
  }
  *out_regno = r;
  return true;
}

// Matches a variadic GP argument home store emitted by `mips_expand_prologue`
// (`mips.c:4998-5020`) prior to `$sp` decrement:
//   `(set (mem:SI <sp + 4*(r-4)>) (reg:SI r))` for `r` in `4..7`.
bool MatchPrologueVariadicArgStore(const RtlExpr& pat, int* out_regno) {
  if (pat.op != RtlOp::kSet || pat.children.size() != 2) {
    return false;
  }
  const RtlExpr& dst = pat.children[0];
  const RtlExpr& src = pat.children[1];
  if (dst.op != RtlOp::kMem || dst.children.size() != 1 || dst.flags.volatil ||
      dst.flags.in_struct || src.op != RtlOp::kReg || src.flags.volatil || src.flags.in_struct ||
      dst.mode != src.mode ||
      (dst.mode != RtlMachineMode::kSi && dst.mode != RtlMachineMode::kDi)) {
    return false;
  }
  const int r = src.RegNo();
  if (r < kMipsFirstArgGpr || r > kMipsLastArgGpr) {
    return false;
  }
  const int word_bytes = (dst.mode == RtlMachineMode::kDi) ? 8 : 4;
  const int expected_offset = (r - kMipsFirstArgGpr) * word_bytes;
  const RtlExpr& addr = dst.children[0];
  if (expected_offset == 0) {
    if (addr.op != RtlOp::kReg || addr.RegNo() != kMipsSpRegno) {
      return false;
    }
  } else {
    if (addr.op != RtlOp::kPlus || addr.children.size() != 2 ||
        addr.children[0].op != RtlOp::kReg || addr.children[0].RegNo() != kMipsSpRegno ||
        addr.children[1].op != RtlOp::kConstInt || addr.children[1].int_val != expected_offset) {
      return false;
    }
  }
  *out_regno = r;
  return true;
}

bool MatchPrologueRegPlusSp(const RtlExpr& pat, int dst_regno, int other_regno) {
  if (pat.op != RtlOp::kSet || pat.children.size() != 2) {
    return false;
  }
  const RtlExpr& dst = pat.children[0];
  const RtlExpr& src = pat.children[1];
  if (dst.op != RtlOp::kReg || dst.RegNo() != dst_regno || dst.flags.volatil ||
      src.op != RtlOp::kPlus || src.children.size() != 2 || src.children[0].op != RtlOp::kReg ||
      src.children[1].op != RtlOp::kReg) {
    return false;
  }
  const int r0 = src.children[0].RegNo();
  const int r1 = src.children[1].RegNo();
  return (r0 == other_regno && r1 == kMipsSpRegno) || (r0 == kMipsSpRegno && r1 == other_regno);
}

bool MatchPrologueSaveStoreWithBase(const RtlExpr& pat, bool has_active_base13_offset,
                                    int active_base13_offset, int tsize, int* out_saved_regno,
                                    int* out_save_offset) {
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
  const bool is_callee_saved_gpr =
      (regno >= kMipsFirstCalleeSavedGpr && regno <= kMipsLastCalleeSavedGpr) ||
      regno == kMipsFpRegno || regno == kMipsRaRegno;
  const bool is_callee_saved_fpr = (regno >= kMipsFirstCalleeSavedFpr && regno <= kMipsLastFpr);
  if (!is_callee_saved_gpr && !is_callee_saved_fpr) {
    return false;
  }

  const RtlExpr& addr = dst.children[0];
  if (addr.op == RtlOp::kReg) {
    if (addr.RegNo() == kMipsSpRegno) {
      *out_saved_regno = regno;
      *out_save_offset = 0;
      return true;
    }
    if (addr.RegNo() == kMipsTemp2Regno && has_active_base13_offset && active_base13_offset >= 0 &&
        active_base13_offset < tsize) {
      *out_saved_regno = regno;
      *out_save_offset = active_base13_offset;
      return true;
    }
    return false;
  }
  if (addr.op == RtlOp::kPlus && addr.children.size() == 2 && addr.children[0].op == RtlOp::kReg &&
      addr.children[1].op == RtlOp::kConstInt) {
    const int base_reg = addr.children[0].RegNo();
    const int disp = static_cast<int>(addr.children[1].int_val);
    if (base_reg == kMipsSpRegno && disp >= 0 && disp < tsize) {
      *out_saved_regno = regno;
      *out_save_offset = disp;
      return true;
    }
    if (base_reg == kMipsTemp2Regno && has_active_base13_offset) {
      const int eff_offset = active_base13_offset + disp;
      if (eff_offset >= 0 && eff_offset < tsize) {
        *out_saved_regno = regno;
        *out_save_offset = eff_offset;
        return true;
      }
    }
  }
  return false;
}

bool IsPrologueFpSetup(const RtlExpr& pat) {
  return pat.op == RtlOp::kSet && pat.children.size() == 2 && pat.children[0].op == RtlOp::kReg &&
         pat.children[0].RegNo() == kMipsFpRegno && !pat.children[0].flags.volatil &&
         pat.children[1].op == RtlOp::kReg && pat.children[1].RegNo() == kMipsSpRegno;
}

bool IsJumpOrReturnExpr(const RtlExpr& pat) {
  if (pat.op == RtlOp::kReturn) {
    return true;
  }
  if (pat.op == RtlOp::kSet && !pat.children.empty() && pat.children[0].op == RtlOp::kPc) {
    return true;
  }
  if (pat.op == RtlOp::kSequence && !pat.children.empty() &&
      pat.children[0].op == RtlOp::kJumpInsn) {
    return true;
  }
  if (pat.op == RtlOp::kParallel) {
    for (const RtlExpr& elem : pat.children) {
      if (IsJumpOrReturnExpr(elem)) {
        return true;
      }
    }
  }
  return false;
}

bool IsUnconditionalJumpOrReturnExpr(const RtlExpr& pat) {
  if (pat.op == RtlOp::kReturn) {
    return true;
  }
  if (pat.op == RtlOp::kSet && pat.children.size() == 2 && pat.children[0].op == RtlOp::kPc &&
      pat.children[1].op != RtlOp::kIfThenElse) {
    return true;
  }
  if (pat.op == RtlOp::kSequence && !pat.children.empty() &&
      pat.children[0].op == RtlOp::kJumpInsn && !pat.children[0].children.empty()) {
    return IsUnconditionalJumpOrReturnExpr(pat.children[0].children[0]);
  }
  if (pat.op == RtlOp::kParallel) {
    for (const RtlExpr& elem : pat.children) {
      if (IsUnconditionalJumpOrReturnExpr(elem)) {
        return true;
      }
    }
  }
  return false;
}

int64_t ScalarMemModeByteSize(RtlMachineMode mode) {
  switch (mode) {
    case RtlMachineMode::kQi:
      return 1;
    case RtlMachineMode::kHi:
      return 2;
    case RtlMachineMode::kSi:
    case RtlMachineMode::kSf:
      return 4;
    case RtlMachineMode::kDi:
    case RtlMachineMode::kDf:
      return 8;
    default:
      return 0;
  }
}

bool ExtractStackBaseDispMem(const RtlExpr& mem, int* out_base, int64_t* out_off,
                             int64_t* out_size) {
  if (mem.op != RtlOp::kMem || mem.flags.volatil || mem.children.size() != 1) {
    return false;
  }
  const int64_t sz = ScalarMemModeByteSize(mem.mode);
  if (sz <= 0) {
    return false;
  }
  const RtlExpr& addr = mem.children[0];
  int base = -1;
  int64_t off = 0;
  if (addr.op == RtlOp::kReg) {
    base = addr.RegNo();
  } else if (addr.op == RtlOp::kPlus && addr.children.size() == 2 &&
             addr.children[0].op == RtlOp::kReg && addr.children[1].op == RtlOp::kConstInt) {
    base = addr.children[0].RegNo();
    off = addr.children[1].int_val;
  } else {
    return false;
  }
  if ((base != kMipsSpRegno && base != kMipsFpRegno) || off < 0) {
    return false;
  }
  *out_base = base;
  *out_off = off;
  *out_size = sz;
  return true;
}

void PreserveBlockLabelsAndBarriers(RtlControlFlowGraph* cfg) {
  const size_t num_blocks = cfg->rpo_blocks.size();
  if (num_blocks == 0) {
    return;
  }

  std::vector<bool> ends_with_jump(num_blocks, false);
  std::vector<bool> ends_with_uncond_jump(num_blocks, false);
  std::vector<bool> starts_with_note(num_blocks, false);
  std::vector<bool> has_fallthrough_succ(num_blocks, false);

  for (size_t b = 0; b < num_blocks; ++b) {
    const RtlBasicBlock& blk = cfg->rpo_blocks[b];
    if (b + 1 < num_blocks &&
        std::find(blk.successors.begin(), blk.successors.end(), b + 1) != blk.successors.end()) {
      has_fallthrough_succ[b] = true;
    }
    if (!blk.instructions.empty()) {
      auto first_parsed = ParsePatternAndNotes(blk.instructions.front());
      if (first_parsed.ok() && first_parsed->pattern.op == RtlOp::kNote) {
        starts_with_note[b] = true;
      }
      auto last_parsed = ParsePatternAndNotes(blk.instructions.back());
      if (last_parsed.ok()) {
        ends_with_jump[b] = IsJumpOrReturnExpr(last_parsed->pattern);
        ends_with_uncond_jump[b] =
            IsUnconditionalJumpOrReturnExpr(last_parsed->pattern) || !blk.addr_vec_targets.empty();
      }
    }
  }

  auto compute_emits_label = [&]() {
    std::vector<bool> emits(num_blocks, false);
    for (size_t b = 0; b < num_blocks; ++b) {
      if (cfg->rpo_blocks[b].has_label || cfg->rpo_blocks[b].has_unreachable_entry_label) {
        emits[b] = true;
      }
    }
    for (size_t p = 0; p < num_blocks; ++p) {
      for (size_t t : cfg->rpo_blocks[p].addr_vec_targets) {
        if (t < num_blocks) {
          emits[t] = true;
        }
      }
      for (size_t s : cfg->rpo_blocks[p].successors) {
        if (s < num_blocks && (s != p + 1 || ends_with_uncond_jump[p])) {
          emits[s] = true;
        }
      }
    }
    return emits;
  };

  const std::vector<bool> old_emits = compute_emits_label();

  for (size_t b = 1; b < num_blocks; ++b) {
    const bool prev_followed_by_barrier =
        ends_with_uncond_jump[b - 1] || (!ends_with_jump[b - 1] && !has_fallthrough_succ[b - 1]);
    if (cfg->rpo_blocks[b].instructions.empty() ||
        (!ends_with_jump[b - 1] && has_fallthrough_succ[b - 1]) ||
        (prev_followed_by_barrier && !starts_with_note[b])) {
      cfg->rpo_blocks[b].has_label = true;
    }
  }

  for (size_t b = 0; b + 1 < num_blocks; ++b) {
    RtlBasicBlock& blk = cfg->rpo_blocks[b];
    const bool materialize_synthesizes_uncond_jump =
        !ends_with_jump[b] && blk.successors.size() == 1 && blk.successors[0] != b + 1;
    if (!ends_with_uncond_jump[b] && !has_fallthrough_succ[b] &&
        !materialize_synthesizes_uncond_jump) {
      if (!ends_with_jump[b]) {
        blk.has_trailing_barrier = true;
      } else if (!cfg->rpo_blocks[b + 1].has_label) {
        blk.has_trailing_barrier = true;
        RtlBasicBlock& next_blk = cfg->rpo_blocks[b + 1];
        if (next_blk.predecessors.empty() && !starts_with_note[b + 1]) {
          next_blk.has_unreachable_entry_label = true;
        }
      }
    }
  }

  const std::vector<bool> new_emits = compute_emits_label();
  if (new_emits != old_emits) {
    std::vector<std::string> label_remap;
    label_remap.reserve(num_blocks * 2);
    size_t new_idx = 0;
    for (size_t b = 0; b < num_blocks; ++b) {
      if (old_emits[b]) {
        label_remap.push_back("L" + std::to_string(new_idx++));
      } else if (new_emits[b]) {
        ++new_idx;
      }
      if (!cfg->rpo_blocks[b].addr_vec_targets.empty()) {
        label_remap.push_back("L" + std::to_string(new_idx++));
      }
    }
    const ptrdiff_t extra_shift =
        static_cast<ptrdiff_t>(new_idx) - static_cast<ptrdiff_t>(label_remap.size());
    for (size_t b = 0; b < num_blocks; ++b) {
      RtlBasicBlock& blk = cfg->rpo_blocks[b];
      const bool had_synced = (blk.rtl_insns.size() == blk.instructions.size());
      bool blk_mutated = false;
      for (size_t i = 0; i < blk.instructions.size(); ++i) {
        auto parsed = ParsePatternAndNotes(blk.instructions[i]);
        if (!parsed.ok()) {
          continue;
        }
        bool insn_mutated = false;
        auto remap_node = [&](RtlExpr& node) {
          if ((node.op == RtlOp::kLabelRef || node.op == RtlOp::kCodeLabel) &&
              node.str_val.size() >= 2 && node.str_val[0] == 'L') {
            size_t old_num = 0;
            bool digits_ok = true;
            for (size_t ch_i = 1; ch_i < node.str_val.size(); ++ch_i) {
              const char ch = node.str_val[ch_i];
              if (ch < '0' || ch > '9') {
                digits_ok = false;
                break;
              }
              old_num = old_num * 10 + static_cast<size_t>(ch - '0');
            }
            if (!digits_ok) {
              return;
            }
            if (old_num < label_remap.size()) {
              if (label_remap[old_num] != node.str_val) {
                node.str_val = label_remap[old_num];
                insn_mutated = true;
              }
            } else if (extra_shift > 0) {
              node.str_val = "L" + std::to_string(static_cast<size_t>(
                                       static_cast<ptrdiff_t>(old_num) + extra_shift));
              insn_mutated = true;
            }
          }
        };
        parsed->pattern.Mutate(remap_node);
        for (RtlRegNote& note : parsed->reg_notes) {
          note.datum.Mutate(remap_node);
        }
        if (insn_mutated) {
          blk.instructions[i] = FormatGccPrintRtlPatternAndNotes(parsed->pattern, parsed->reg_notes,
                                                                 parsed.value().bracketed_notes,
                                                                 /*call_fusage=*/{});
          if (had_synced) {
            blk.rtl_insns[i].canonical_pattern = blk.instructions[i];
          }
          blk_mutated = true;
        }
      }
      if (blk_mutated && !had_synced) {
        blk.SyncRtlInsnsFromInstructions();
      }
    }
  }
}

void RecoverOutgoingArgsAndFrameSize(RtlControlFlowGraph* cfg, const ParsedCompilerFlags& flags,
                                     bool gp64, bool found_sp_decrement, int tsize,
                                     bool saw_save_store, int min_save_offset,
                                     const std::vector<bool>& entry_strip) {
  const int min_reg_parm_bytes = gp64 ? 32 : 16;
  bool has_call = false;
  int max_call_arg_bytes = 0;
  bool has_dynamic_sp_alloc = (cfg->sideband.frame_pointer_needed && flags.flag_omit_frame_pointer);

  auto inspect_kept_pattern = [&](const RtlExpr& pat) {
    pat.Visit([&](const RtlExpr& node) {
      if (node.op == RtlOp::kCall) {
        has_call = true;
        if (node.children.size() >= 2 && node.children[1].op == RtlOp::kConstInt) {
          max_call_arg_bytes =
              std::max(max_call_arg_bytes, static_cast<int>(node.children[1].int_val));
        }
      }
      if (node.op == RtlOp::kSet && node.children.size() == 2 &&
          node.children[0].op == RtlOp::kReg && node.children[0].RegNo() == kMipsSpRegno &&
          (node.children[1].op == RtlOp::kPlus || node.children[1].op == RtlOp::kMinus) &&
          node.children[1].children.size() == 2 && node.children[1].children[0].op == RtlOp::kReg &&
          node.children[1].children[0].RegNo() == kMipsSpRegno) {
        const RtlExpr& op1 = node.children[1].children[1];
        if (op1.op != RtlOp::kConstInt &&
            (op1.op != RtlOp::kReg || op1.RegNo() != kMipsTemp1Regno)) {
          has_dynamic_sp_alloc = true;
        } else if (cfg->sideband.frame_pointer_needed && op1.op == RtlOp::kConstInt &&
                   ((node.children[1].op == RtlOp::kPlus && op1.int_val < 0) ||
                    (node.children[1].op == RtlOp::kMinus && op1.int_val > 0))) {
          has_dynamic_sp_alloc = true;
        }
      }
    });
  };

  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    const RtlBasicBlock& blk = cfg->rpo_blocks[b];
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      if (b == 0 && i < entry_strip.size() && entry_strip[i]) {
        continue;
      }
      const auto parsed = ParsePatternAndNotes(blk.instructions[i]);
      if (parsed.ok()) {
        inspect_kept_pattern(parsed->pattern);
      }
    }
  }
  if (cfg->sideband.epilogue_delay_pattern.has_value() &&
      !cfg->sideband.epilogue_delay_pattern->empty()) {
    const auto ep_parsed = ParsePatternAndNotes(*cfg->sideband.epilogue_delay_pattern);
    if (ep_parsed.ok()) {
      inspect_kept_pattern(ep_parsed->pattern);
    }
  }

  const int frame_non_save_cap =
      (found_sp_decrement && tsize > 0) ? (saw_save_store ? min_save_offset : tsize) : 0;
  if (!has_call) {
    cfg->sideband.outgoing_args_size = 0;
  } else if (max_call_arg_bytes > 0) {
    cfg->sideband.outgoing_args_size = std::max(min_reg_parm_bytes, (max_call_arg_bytes + 7) & ~7);
  } else {
    cfg->sideband.outgoing_args_size =
        (!found_sp_decrement || frame_non_save_cap >= min_reg_parm_bytes) ? min_reg_parm_bytes
                                                                          : frame_non_save_cap;
  }

  const int args_size = (cfg->sideband.outgoing_args_size + 7) & ~7;
  const int effective_args_size =
      (args_size == 0 && has_dynamic_sp_alloc) ? min_reg_parm_bytes : args_size;
  cfg->sideband.frame_size_bytes =
      (found_sp_decrement && tsize > 0) ? std::max(0, frame_non_save_cap - effective_args_size) : 0;
}

int FirstReadRegPreorderIndex(const RtlExpr& root, const absl::btree_set<int>& target_words) {
  int counter = 0;
  int found = -1;
  auto walk = [&](const auto& self, const RtlExpr& e, bool in_dst) -> void {
    if (found != -1 || e.op == RtlOp::kClobber) {
      return;
    }
    if (e.IsSet()) {
      if (!e.SetDest().IsReg()) {
        self(self, e.SetDest(), /*in_dst=*/true);
      }
      self(self, e.SetSrc(), /*in_dst=*/false);
      return;
    }
    if (in_dst && e.op == RtlOp::kMem) {
      for (const RtlExpr& ch : e.children) {
        self(self, ch, /*in_dst=*/false);
      }
      return;
    }
    if (!in_dst && e.op == RtlOp::kReg && !e.IsArgPointerReg()) {
      ++counter;
      if (target_words.contains(e.RegNo())) {
        found = counter;
      }
      return;
    }
    for (const RtlExpr& ch : e.children) {
      self(self, ch, in_dst);
    }
  };
  walk(walk, root, /*in_dst=*/false);
  return found;
}

int FindMinProvenGprReloadSpillReg(const std::vector<std::vector<ParsedBlockInsn>>& block_insns,
                                   const absl::btree_set<int64_t>& proven_reload_spill_offsets) {
  if (proven_reload_spill_offsets.empty()) {
    return -1;
  }
  absl::btree_set<int> gpr_spills;
  for (const auto& insns : block_insns) {
    for (const ParsedBlockInsn& insn : insns) {
      const RtlExpr& pat = insn.parsed.pattern;
      int base = -1;
      int64_t off = 0, sz = 0;
      if (pat.IsSet() && pat.SetDest().IsHardReg() && insn.parsed.reg_notes.empty() &&
          ExtractStackBaseDispMem(pat.SetSrc(), &base, &off, &sz) && base == kMipsSpRegno &&
          proven_reload_spill_offsets.contains(off)) {
        const int r = pat.SetDest().RegNo();
        if (r >= 2 && r < kMipsFirstFpr) {
          gpr_spills.insert(r);
        }
      }
    }
  }
  if (gpr_spills.size() < 2) {
    return -1;
  }
  return *std::min_element(gpr_spills.begin(), gpr_spills.end());
}

// Builds an exact `n x n` GCC 2.7.2 `sched.c:1658-2273` (`sched_analyze`)
// post-reload dependence matrix (`has_dep[a][b]` iff `a < b` and either `b`
// directly depends on `a` in `sched_model::Analyze(..., Phase::kSched2)` or
// `a`/`b` is a non-schedulable barrier/control instruction).
std::vector<std::vector<bool>> BuildSched2HazardMatrix(const std::vector<ParsedBlockInsn>& insns,
                                                       const sched_model::RegFacts& facts_s2,
                                                       const sched_model::MachineModel& mm) {
  const size_t n = insns.size();
  std::vector<std::vector<bool>> has_dep(n, std::vector<bool>(n, false));
  if (n <= 1) {
    return has_dep;
  }
  auto is_barrier_op = [](const ParsedBlockInsn& insn) {
    const RtlExpr& pat = insn.parsed.pattern;
    const RtlOp op = pat.op;
    return insn.has_side_effects || op == RtlOp::kCodeLabel || op == RtlOp::kBarrier ||
           op == RtlOp::kAddrVec || op == RtlOp::kAddrDiffVec || op == RtlOp::kNote ||
           op == RtlOp::kUse || op == RtlOp::kClobber || op == RtlOp::kSequence ||
           op == RtlOp::kAsmOperands || op == RtlOp::kUnspecVolatile || IsCallExpr(pat) ||
           IsJumpOrReturnExpr(pat);
  };

  std::vector<sched_model::Insn> model_block;
  model_block.reserve(n);
  std::vector<bool> barrier(n, false);
  for (size_t i = 0; i < n; ++i) {
    barrier[i] = is_barrier_op(insns[i]);
    sched_model::Insn mi;
    mi.pn = insns[i].parsed;
    if (insns[i].orig_rtl_insn.has_value() && insns[i].orig_rtl_insn->has_explicit_call_fusage &&
        !mi.pn.has_explicit_call_fusage) {
      mi.pn.has_explicit_call_fusage = true;
      mi.pn.call_fusage = insns[i].orig_rtl_insn->call_fusage;
    }
    mi.luid = static_cast<int>(i);
    if (IsCallExpr(mi.pn.pattern)) {
      mi.kind = sched_model::Insn::Kind::kCall;
    } else if (IsJumpOrReturnExpr(mi.pn.pattern)) {
      mi.kind = sched_model::Insn::Kind::kJump;
    } else {
      mi.kind = sched_model::Insn::Kind::kInsn;
    }
    model_block.push_back(std::move(mi));
  }

  const sched_model::DepGraph g =
      sched_model::Analyze(model_block, facts_s2, mm, sched_model::Phase::kSched2);
  for (size_t b = 0; b < n; ++b) {
    for (const sched_model::Link& l : g.log_links[b]) {
      if (l.target >= 0 && static_cast<size_t>(l.target) < b) {
        has_dep[static_cast<size_t>(l.target)][b] = true;
      }
    }
    for (size_t a = 0; a < b; ++a) {
      if (barrier[a] || barrier[b]) {
        has_dep[a][b] = true;
      }
    }
  }
  return has_dep;
}

// Restores pre-`sched2` ordering when `reload1.c` cross-bank `spill_regs[]`
// round-robin witnesses that a `GR_REGS` spill-slot reload + consumer `[g1, g1+1]`
// using `min_gpr_spill_reg` (`spill_regs[0]`) could not have been separated from
// the next `GR_REGS` spill-slot load `g2` (`r2 > min_gpr_spill_reg`) by an
// `FP_REGS` spill-register reload `[f, f+1]` (`reload1.c:2229, 4758-4766`).
bool RestoreCrossBankReloadSpillRoundRobinOrder(
    const RtlControlFlowGraph& cfg, size_t b, bool gp64, bool fp64, int min_gpr_spill_reg,
    const absl::btree_set<int64_t>& proven_reload_spill_offsets,
    const absl::btree_set<int>& use_pinned_regs, const sched_model::RegFacts& facts_s2,
    const sched_model::MachineModel& mm, std::vector<ParsedBlockInsn>* block_ptr) {
  if (min_gpr_spill_reg < 2 || proven_reload_spill_offsets.empty()) {
    return false;
  }
  auto& insns = *block_ptr;
  auto extract_gpr_spill_load = [&](size_t idx, int* out_reg, RtlMachineMode* out_mode) {
    const RtlExpr& pat = insns[idx].parsed.pattern;
    int base = -1;
    int64_t off = 0, sz = 0;
    if (!pat.IsSet() || !pat.SetDest().IsHardReg() || !insns[idx].parsed.reg_notes.empty() ||
        !ExtractStackBaseDispMem(pat.SetSrc(), &base, &off, &sz) || base != kMipsSpRegno ||
        !proven_reload_spill_offsets.contains(off)) {
      return false;
    }
    const int r = pat.SetDest().RegNo();
    if (r < 2 || r >= kMipsFirstFpr || use_pinned_regs.contains(r)) {
      return false;
    }
    *out_reg = r;
    *out_mode = pat.SetDest().mode;
    return true;
  };
  auto is_dead_after = [&](size_t cons_idx, const absl::btree_set<int>& words) {
    for (int w : words) {
      if (insns[cons_idx].write_regs.contains(w) || HasRegDeadNoteFor(insns[cons_idx], w)) {
        continue;
      }
      bool killed = false;
      for (size_t k = cons_idx + 1; k < insns.size(); ++k) {
        if (insns[k].read_regs.contains(w) ||
            (IsCallExpr(insns[k].parsed.pattern) && CallInsnReadsArgReg(insns[k], w, gp64, fp64))) {
          return false;
        }
        if (insns[k].write_regs.contains(w) ||
            (IsCallExpr(insns[k].parsed.pattern) && IsMipsCallerSavableHardReg(w))) {
          killed = true;
          break;
        }
      }
      if (!killed) {
        for (size_t succ : cfg.rpo_blocks[b].successors) {
          const auto it = cfg.sideband.basic_block_live_at_start.find(static_cast<int>(succ));
          if (it != cfg.sideband.basic_block_live_at_start.end() && it->second.contains(w)) {
            return false;
          }
        }
        if (cfg.rpo_blocks[b].successors.empty() && (w == 2 || w == 3 || w == 32 || w == 33)) {
          return false;
        }
      }
    }
    return true;
  };
  auto match_fp_spill_reload_pair = [&](size_t f) {
    if (f + 1 >= insns.size() || !insns[f].parsed.reg_notes.empty()) {
      return false;
    }
    const RtlExpr& fpat = insns[f].parsed.pattern;
    if (!fpat.IsSet() || !fpat.SetDest().IsHardReg() ||
        (fpat.SetDest().mode != RtlMachineMode::kSf &&
         fpat.SetDest().mode != RtlMachineMode::kDf)) {
      return false;
    }
    const int fpr = fpat.SetDest().RegNo();
    if (fpr < kMipsFirstFpr || fpr >= 64 || use_pinned_regs.contains(fpr)) {
      return false;
    }
    bool valid_src = fpat.SetSrc().IsHardReg() && fpat.SetSrc().mode == fpat.SetDest().mode &&
                     fpat.SetSrc().RegNo() >= 2 && fpat.SetSrc().RegNo() < kMipsFirstFpr;
    if (!valid_src) {
      int base = -1;
      int64_t off = 0, sz = 0;
      valid_src = ExtractStackBaseDispMem(fpat.SetSrc(), &base, &off, &sz) &&
                  base == kMipsSpRegno && proven_reload_spill_offsets.contains(off);
    }
    if (!valid_src) {
      return false;
    }
    const RtlExpr& cpat = insns[f + 1].parsed.pattern;
    if (!cpat.IsSet() || cpat.SetSrc().IsReg() || cpat.SetSrc().IsMem() || cpat.SetDest().IsMem() ||
        IsCallExpr(cpat) || IsJumpOrReturnExpr(cpat)) {
      return false;
    }
    absl::btree_set<int> fpr_words;
    InsertRegSpan(fpr, fpat.SetDest().mode, gp64, fp64, &fpr_words);
    return !SetsAreDisjoint(insns[f + 1].read_regs, fpr_words) && is_dead_after(f + 1, fpr_words);
  };

  std::vector<std::vector<bool>> has_dep = BuildSched2HazardMatrix(insns, facts_s2, mm);
  bool any_changed = false;
  for (size_t g1 = 0; g1 + 4 < insns.size(); ++g1) {
    int r1 = -1;
    RtlMachineMode m1 = RtlMachineMode::kNone;
    int prev_r = -1;
    RtlMachineMode prev_m = RtlMachineMode::kNone;
    if (!extract_gpr_spill_load(g1, &r1, &m1) || r1 != min_gpr_spill_reg ||
        (g1 > 0 && extract_gpr_spill_load(g1 - 1, &prev_r, &prev_m))) {
      continue;
    }
    absl::btree_set<int> r1_words;
    InsertRegSpan(r1, m1, gp64, fp64, &r1_words);
    const RtlExpr& g1_cpat = insns[g1 + 1].parsed.pattern;
    if (!g1_cpat.IsSet() || g1_cpat.SetSrc().IsReg() || IsCallExpr(g1_cpat) ||
        IsJumpOrReturnExpr(g1_cpat) || SetsAreDisjoint(insns[g1 + 1].read_regs, r1_words) ||
        !is_dead_after(g1 + 1, r1_words)) {
      continue;
    }
    size_t g2 = insns.size();
    int r2 = -1;
    size_t f_last = insns.size();
    bool min_gpr_touched = false;
    bool aborted = false;
    for (size_t k = g1 + 2; k < insns.size(); ++k) {
      if (IsCallExpr(insns[k].parsed.pattern) || IsJumpOrReturnExpr(insns[k].parsed.pattern)) {
        aborted = true;
        break;
      }
      int rk = -1;
      RtlMachineMode mk = RtlMachineMode::kNone;
      if (extract_gpr_spill_load(k, &rk, &mk)) {
        g2 = k;
        r2 = rk;
        break;
      }
      if (!SetsAreDisjoint(insns[k].read_regs, r1_words) ||
          !SetsAreDisjoint(insns[k].write_regs, r1_words)) {
        min_gpr_touched = true;
      }
      if (match_fp_spill_reload_pair(k)) {
        f_last = k;
      }
    }
    if (aborted || g2 >= insns.size() || r2 <= min_gpr_spill_reg || min_gpr_touched ||
        f_last >= insns.size() || f_last + 1 >= g2) {
      continue;
    }
    bool can_sink_g1 = true;
    for (size_t k = g1 + 2; k <= f_last + 1 && can_sink_g1; ++k) {
      if (has_dep[g1][k] || has_dep[g1 + 1][k]) {
        can_sink_g1 = false;
      }
    }
    if (can_sink_g1) {
      std::rotate(insns.begin() + static_cast<ptrdiff_t>(g1),
                  insns.begin() + static_cast<ptrdiff_t>(g1 + 2),
                  insns.begin() + static_cast<ptrdiff_t>(f_last + 2));
      has_dep = BuildSched2HazardMatrix(insns, facts_s2, mm);
      any_changed = true;
    }
  }
  return any_changed;
}

// Mirrors `reload1.c:702, 2229, 4758-4766` (`allocate_reload_reg`): `reload`
// initializes `last_spill_reg = -1` and advances round-robin through
// `spill_regs[]` (which orders tied call-used FP spill regs in ascending regno
// order on MIPS). When `sched2` schedules two independent cross-bank FP reload
// groups `[g1_start, g1_end)` (using `r1`) and `[g2_start, g2_end)` (using
// `r2`) out of round-robin order (`r2 < r1`) before either spill reg has been
// used earlier in the function, rotate `G2` ahead of `G1` when no strict order
// hazard prevents it.
bool RestoreRoundRobinFpReloadGroupOrder(const sched_model::RegFacts& facts_s2,
                                         const sched_model::MachineModel& mm,
                                         absl::btree_set<int>* ever_used_fprs,
                                         std::vector<ParsedBlockInsn>* insns_ptr) {
  auto& insns = *insns_ptr;
  auto match_cross_bank_fp_out_mv = [](const ParsedBlockInsn& insn, int* out_fpr) {
    const RtlExpr& mv = insn.parsed.pattern;
    if (!mv.IsSet() || mv.children.size() != 2 || !mv.SetDest().IsHardReg() ||
        mv.SetDest().flags.integrated || !mv.SetSrc().IsHardReg() ||
        mv.SetSrc().mode != mv.SetDest().mode ||
        (mv.SetDest().mode != RtlMachineMode::kSf && mv.SetDest().mode != RtlMachineMode::kDf)) {
      return false;
    }
    const int dst_gpr = mv.SetDest().RegNo();
    const int src_fpr = mv.SetSrc().RegNo();
    if (dst_gpr < 2 || dst_gpr >= 32 || src_fpr < 32 || src_fpr >= 52 ||
        HasRegDeadNoteFor(insn, src_fpr)) {
      return false;
    }
    *out_fpr = src_fpr;
    return true;
  };
  auto is_cross_bank_fp_in_mv = [](const ParsedBlockInsn& insn, int fpr) {
    const RtlExpr& mv = insn.parsed.pattern;
    if (!mv.IsSet() || mv.children.size() != 2 || !mv.SetDest().IsHardReg() ||
        mv.SetDest().flags.integrated || mv.SetDest().RegNo() != fpr || !mv.SetSrc().IsHardReg() ||
        mv.SetSrc().mode != mv.SetDest().mode) {
      return false;
    }
    const int src_gpr = mv.SetSrc().RegNo();
    return src_gpr >= 2 && src_gpr < 32;
  };
  struct FpReloadGroup {
    size_t start = 0;
    size_t end = 0;
    int fpr = -1;
  };
  auto is_any_prologue_gpr_save = [](const ParsedBlockInsn& insn, int* out_gpr = nullptr) {
    const RtlExpr& pat = insn.parsed.pattern;
    if (!pat.IsSet() || !pat.SetSrc().IsHardReg()) {
      return false;
    }
    const int gpr = pat.SetSrc().RegNo();
    const bool is_callee_saved_gpr = (gpr >= 16 && gpr <= 23) || gpr == 30;
    if (!is_callee_saved_gpr) {
      return false;
    }
    int sbase = -1;
    int64_t soff = 0;
    int64_t ssz = 0;
    if (!ExtractStackBaseDispMem(pat.SetDest(), &sbase, &soff, &ssz) || sbase != kMipsSpRegno) {
      return false;
    }
    if (out_gpr != nullptr) {
      *out_gpr = gpr;
    }
    return true;
  };
  auto find_group_at_out_mv = [&](size_t out_idx, FpReloadGroup* out_group) {
    int fpr = -1;
    if (out_idx == 0 || !match_cross_bank_fp_out_mv(insns[out_idx], &fpr)) {
      return false;
    }
    size_t prod_idx = out_idx - 1;
    while (prod_idx > 0 && is_any_prologue_gpr_save(insns[prod_idx])) {
      --prod_idx;
    }
    const RtlExpr& prod = insns[prod_idx].parsed.pattern;
    if (!prod.IsSet() || !prod.SetDest().IsHardReg() || prod.SetDest().flags.integrated ||
        prod.SetDest().RegNo() != fpr || prod.SetSrc().IsReg() || prod.SetSrc().op == RtlOp::kMem ||
        prod.SetSrc().op == RtlOp::kConstDouble || IsCallExpr(prod) || IsJumpOrReturnExpr(prod)) {
      return false;
    }
    size_t start = prod_idx;
    size_t scan = prod_idx;
    while (scan > 0) {
      if (is_cross_bank_fp_in_mv(insns[scan - 1], fpr)) {
        --scan;
        start = scan;
      } else if (is_any_prologue_gpr_save(insns[scan - 1])) {
        --scan;
      } else {
        break;
      }
    }
    out_group->start = start;
    out_group->end = out_idx + 1;
    out_group->fpr = fpr;
    return true;
  };

  bool modified = false;
  std::vector<FpReloadGroup> groups;
  for (size_t i = 1; i < insns.size(); ++i) {
    FpReloadGroup g;
    if (find_group_at_out_mv(i, &g)) {
      if (groups.empty() || g.start >= groups.back().end) {
        groups.push_back(g);
      }
    }
  }
  const std::vector<std::vector<bool>> has_dep = BuildSched2HazardMatrix(insns, facts_s2, mm);
  absl::btree_set<int> used_before = *ever_used_fprs;
  size_t scan_pos = 0;
  for (size_t gi = 0; gi + 1 < groups.size(); ++gi) {
    while (scan_pos < groups[gi].start) {
      for (int r : insns[scan_pos].read_regs) {
        if (r >= 32 && r < 64) used_before.insert(r);
      }
      for (int r : insns[scan_pos].write_regs) {
        if (r >= 32 && r < 64) used_before.insert(r);
      }
      ++scan_pos;
    }
    const FpReloadGroup& g1 = groups[gi];
    const FpReloadGroup& g2 = groups[gi + 1];
    if (g2.fpr >= g1.fpr || used_before.contains(g1.fpr) || used_before.contains(g2.fpr)) {
      continue;
    }
    const int g2_out_gpr = insns[g2.end - 1].parsed.pattern.SetDest().RegNo();
    bool has_hazard = false;
    std::vector<size_t> hoistable_saves;
    for (size_t a = g1.start; a < g2.start && !has_hazard; ++a) {
      bool conflicts_g2 = false;
      for (size_t b = g2.start; b < g2.end; ++b) {
        if (has_dep[a][b]) {
          conflicts_g2 = true;
          break;
        }
      }
      if (!conflicts_g2) {
        continue;
      }
      // A `B0` prologue save `(set (mem:SI (+ sp off)) (reg:SI g2_out_gpr))`
      // interleaved inside `[g1.start, g2.start)` can be hoisted ahead of `G1`
      // before rotating `G2` ahead of `G1` when it has no hazard against
      // `[g1.start, a)`.
      int saved_gpr = -1;
      const bool is_g2_prologue_save =
          is_any_prologue_gpr_save(insns[a], &saved_gpr) && saved_gpr == g2_out_gpr;
      bool can_hoist_save = is_g2_prologue_save;
      for (size_t m = g1.start; m < a && can_hoist_save; ++m) {
        if (has_dep[m][a]) {
          can_hoist_save = false;
        }
      }
      if (can_hoist_save) {
        hoistable_saves.push_back(a);
      } else {
        has_hazard = true;
      }
    }
    if (!has_hazard) {
      size_t cur_g1_start = g1.start;
      for (size_t s_idx : hoistable_saves) {
        std::rotate(insns.begin() + static_cast<ptrdiff_t>(cur_g1_start),
                    insns.begin() + static_cast<ptrdiff_t>(s_idx),
                    insns.begin() + static_cast<ptrdiff_t>(s_idx + 1));
        ++cur_g1_start;
      }
      std::rotate(insns.begin() + static_cast<ptrdiff_t>(cur_g1_start),
                  insns.begin() + static_cast<ptrdiff_t>(g2.start),
                  insns.begin() + static_cast<ptrdiff_t>(g2.end));
      modified = true;
      break;
    }
  }
  for (const ParsedBlockInsn& insn : insns) {
    for (int r : insn.read_regs) {
      if (r >= 32 && r < 64) ever_used_fprs->insert(r);
    }
    for (int r : insn.write_regs) {
      if (r >= 32 && r < 64) ever_used_fprs->insert(r);
    }
  }
  return modified;
}

absl::btree_set<int> CollectBlockLiveBoundary(const RtlControlFlowGraph& cfg, size_t b,
                                              const absl::btree_set<int>& exclude_live_in,
                                              int exit_ret_lo, int exit_ret_hi) {
  absl::btree_set<int> live_boundary;
  auto add_start = [&](size_t idx, bool filter_excluded) {
    if (auto it = cfg.sideband.basic_block_live_at_start.find(static_cast<int>(idx));
        it != cfg.sideband.basic_block_live_at_start.end()) {
      for (int r : it->second) {
        if (!filter_excluded || !exclude_live_in.contains(r)) live_boundary.insert(r);
      }
    }
  };
  add_start(b, /*filter_excluded=*/true);
  for (size_t succ : cfg.rpo_blocks[b].successors) add_start(succ, false);
  for (size_t succ : cfg.rpo_blocks[b].addr_vec_targets) add_start(succ, false);
  if (cfg.rpo_blocks[b].successors.empty() && cfg.rpo_blocks[b].addr_vec_targets.empty()) {
    live_boundary.insert(exit_ret_lo);
    live_boundary.insert(exit_ret_hi);
  }
  return live_boundary;
}

// Collects `FP_REGS` hard registers proven to act as `reload` spill registers
// in block `b` (`reload1.c:3445-3508` `spill_hard_reg`), via either a
// `proven_reload_spill_offsets` FP load/store or a cross-bank `mtc1`/`mfc1`
// reload in `insns`, excluding any FPR live-in or live-out of block `b`.
absl::btree_set<int> CollectBlockProvenFpSpillRegs(
    const RtlControlFlowGraph& cfg, size_t b, const std::vector<ParsedBlockInsn>& insns,
    const absl::btree_set<int64_t>& proven_reload_spill_offsets,
    const absl::btree_set<int>& use_pinned_regs, bool gp64, bool fp64) {
  const absl::btree_set<int> live_boundary = CollectBlockLiveBoundary(cfg, b, {}, 32, 33);
  const int expected_base = cfg.sideband.frame_pointer_needed ? kMipsFpRegno : kMipsSpRegno;
  absl::btree_set<int> proven;
  auto maybe_add = [&](int r, RtlMachineMode mode) {
    if (r < 32 || r >= 64 || use_pinned_regs.contains(r)) {
      return;
    }
    absl::btree_set<int> words;
    InsertRegSpan(r, mode, gp64, fp64, &words);
    if (SetsAreDisjoint(words, live_boundary)) {
      proven.insert(r);
    }
  };
  for (const ParsedBlockInsn& insn : insns) {
    const RtlExpr& pat = insn.parsed.pattern;
    if (!pat.IsSet() || pat.children.size() != 2) {
      continue;
    }
    const RtlExpr& dst = pat.SetDest();
    const RtlExpr& src = pat.SetSrc();
    int base = -1;
    int64_t off = 0, sz = 0;
    if (dst.IsHardReg() && !dst.flags.integrated && dst.RegNo() >= 32 && dst.RegNo() < 64 &&
        (dst.mode == RtlMachineMode::kSf || dst.mode == RtlMachineMode::kDf)) {
      if (src.IsHardReg() && src.mode == dst.mode &&
          ((src.RegNo() >= 16 && src.RegNo() <= 23) || src.RegNo() == 30)) {
        maybe_add(dst.RegNo(), dst.mode);
      } else if (ExtractStackBaseDispMem(src, &base, &off, &sz) && base == expected_base &&
                 proven_reload_spill_offsets.contains(off)) {
        maybe_add(dst.RegNo(), dst.mode);
      }
    } else if (src.IsHardReg() && !src.flags.integrated && src.RegNo() >= 32 && src.RegNo() < 64 &&
               (src.mode == RtlMachineMode::kSf || src.mode == RtlMachineMode::kDf)) {
      // Do NOT add `src` from a stack spill store alone: `reload1.c:4712` may
      // reuse a dying allocated pseudo's hard register for an output reload
      // without spilling `src` via `spill_hard_reg`.
      if (dst.IsHardReg() && !dst.flags.integrated && dst.mode == src.mode &&
          ((dst.RegNo() >= 16 && dst.RegNo() <= 23) || dst.RegNo() == 30) &&
          !HasRegDeadNoteFor(insn, src.RegNo())) {
        maybe_add(src.RegNo(), src.mode);
      }
    }
  }
  return proven;
}

struct B0PrologueGprSaves {
  size_t body_start = 0;
  absl::btree_set<int> saved_regs;
};

// Scans `B0`'s contiguous prologue starting at its `$sp` decrement
// (`config/mips/mips.c:4891, 5022-5044` `mips_expand_prologue`), recording saved
// GPRs listed in `cfg.sideband.saved_gpr_regnos` and the index right after the
// prologue.
B0PrologueGprSaves ScanB0PrologueGprSaves(
    const RtlControlFlowGraph& cfg, size_t b, const std::vector<ParsedBlockInsn>& insns,
    const absl::btree_set<int64_t>& proven_reload_spill_offsets, bool gp64, bool fp64) {
  B0PrologueGprSaves res;
  if (b != 0) return res;
  const absl::btree_set<int> allowed_gprs(cfg.sideband.saved_gpr_regnos.begin(),
                                          cfg.sideband.saved_gpr_regnos.end());
  const absl::btree_set<int> allowed_fprs(cfg.sideband.saved_fpr_regnos.begin(),
                                          cfg.sideband.saved_fpr_regnos.end());
  const int expected_base = cfg.sideband.frame_pointer_needed ? kMipsFpRegno : kMipsSpRegno;
  bool saw_sp_dec = false;
  absl::btree_set<int> body_defs;
  for (size_t k = 0; k < insns.size(); ++k) {
    const RtlExpr& pat = insns[k].parsed.pattern;
    if (IsCallExpr(pat) || IsJumpOrReturnExpr(pat)) break;
    int tsize = 0;
    if (!saw_sp_dec) {
      if (IsPrologueSpDecrement(pat, &tsize)) {
        saw_sp_dec = true;
        res.body_start = k + 1;
      } else {
        body_defs.insert(insns[k].write_regs.begin(), insns[k].write_regs.end());
      }
      continue;
    }
    if (insns[k].write_regs.contains(kMipsSpRegno)) break;
    if (pat.IsSet() && pat.SetDest().IsHardReg() && pat.SetDest().RegNo() == kMipsFpRegno &&
        pat.SetSrc().IsHardReg() && pat.SetSrc().RegNo() == kMipsSpRegno) {
      res.body_start = k + 1;
      continue;
    }
    int base = -1;
    int64_t off = 0, sz = 0;
    if (pat.IsSet() && pat.SetSrc().IsHardReg() &&
        ExtractStackBaseDispMem(pat.SetDest(), &base, &off, &sz) &&
        (base == kMipsSpRegno || base == expected_base) &&
        !ResolveProvenBigEndianSpillOffset(off, sz, proven_reload_spill_offsets, gp64)
             .has_value()) {
      const int sr = pat.SetSrc().RegNo();
      if (allowed_gprs.contains(sr) && !body_defs.contains(sr)) {
        InsertRegSpan(sr, pat.SetSrc().mode, gp64, fp64, &res.saved_regs);
        res.body_start = k + 1;
        continue;
      }
      if (allowed_fprs.contains(sr)) {
        res.body_start = k + 1;
        continue;
      }
    }
    break;
  }
  return res;
}

// Collects `GR_REGS` hard registers proven to act as `reload` spill registers
// in block `b` (`reload1.c:3445-3508` `spill_hard_reg`): GPRs loaded from a
// `proven_reload_spill_offsets` slot somewhere in `cfg`, disjoint from `b`'s
// live boundary and `USE`-pinned registers, and referenced in `insns`.
absl::btree_set<int> CollectBlockProvenGprSpillRegs(
    const RtlControlFlowGraph& cfg, size_t b, const std::vector<ParsedBlockInsn>& insns,
    const absl::btree_set<int64_t>& proven_reload_spill_offsets,
    const absl::btree_set<int>& use_pinned_regs, bool gp64, bool fp64) {
  const int expected_base = cfg.sideband.frame_pointer_needed ? kMipsFpRegno : kMipsSpRegno;
  absl::btree_map<int, absl::btree_set<int>> cfg_gpr_spill_words;
  for (const RtlBasicBlock& blk : cfg.rpo_blocks) {
    for (const std::string& raw : blk.instructions) {
      auto pn = ParsePatternAndNotes(raw);
      if (!pn.ok() || !pn->pattern.IsSet() || pn->pattern.children.size() != 2) continue;
      const RtlExpr& dst = pn->pattern.SetDest();
      const RtlExpr& src = pn->pattern.SetSrc();
      if (!dst.IsHardReg() || dst.flags.integrated) continue;
      const int r = dst.RegNo();
      const bool valid_gpr =
          (r >= 2 && r <= 25) || (r == kMipsFpRegno && !cfg.sideband.frame_pointer_needed);
      if (!valid_gpr || src.flags.in_struct || src.flags.unchanging) continue;
      int base = -1;
      int64_t off = 0, sz = 0;
      if (ExtractStackBaseDispMem(src, &base, &off, &sz) && base == expected_base &&
          ResolveProvenBigEndianSpillOffset(off, sz, proven_reload_spill_offsets, gp64)
              .has_value()) {
        InsertRegSpan(r, dst.mode, gp64, fp64, &cfg_gpr_spill_words[r]);
      }
    }
  }
  if (cfg_gpr_spill_words.size() < 2) return {};
  const B0PrologueGprSaves b0_prol =
      ScanB0PrologueGprSaves(cfg, b, insns, proven_reload_spill_offsets, gp64, fp64);
  const absl::btree_set<int> live_boundary =
      CollectBlockLiveBoundary(cfg, b, b0_prol.saved_regs, 2, 3);
  absl::btree_set<int> touched;
  for (const ParsedBlockInsn& insn : insns) {
    touched.insert(insn.read_regs.begin(), insn.read_regs.end());
    touched.insert(insn.write_regs.begin(), insn.write_regs.end());
  }
  absl::btree_set<int> proven;
  for (const auto& [r, words] : cfg_gpr_spill_words) {
    if (!touched.contains(r) || use_pinned_regs.contains(r)) continue;
    if (SetsAreDisjoint(words, live_boundary) && SetsAreDisjoint(words, use_pinned_regs)) {
      proven.insert(r);
    }
  }
  return proven;
}

struct MemAndUnsafeScan {
  int mem_count = 0;
  bool has_unsafe_op = false;
};

MemAndUnsafeScan ScanMemAndUnsafeOps(const RtlExpr& expr) {
  MemAndUnsafeScan scan;
  expr.Visit([&](const RtlExpr& n) {
    if (n.op == RtlOp::kMem) ++scan.mem_count;
    if (n.flags.volatil || n.op == RtlOp::kAsmOperands || n.op == RtlOp::kAsmInput ||
        n.op == RtlOp::kUnspecVolatile) {
      scan.has_unsafe_op = true;
    }
  });
  return scan;
}

template <typename VerifyFn>
bool TrySinkRoundRobinGroupPast(size_t g1_start, size_t g1_end, size_t g2_start, size_t g2_end,
                                const std::vector<std::vector<bool>>& has_dep,
                                const VerifyFn& verify_cand, std::vector<ParsedBlockInsn>* insns,
                                size_t* sunk_start_out = nullptr) {
  auto try_sink_mask = [&](const std::vector<bool>& in_sink) -> bool {
    std::vector<ParsedBlockInsn> cand = *insns;
    std::vector<ParsedBlockInsn> stayed;
    std::vector<ParsedBlockInsn> sunk;
    for (size_t k = g1_start; k < g2_end; ++k) {
      (in_sink[k - g1_start] ? sunk : stayed).push_back(cand[k]);
    }
    const size_t landed_start = g1_start + stayed.size();
    size_t dst = g1_start;
    for (auto& x : stayed) cand[dst++] = std::move(x);
    for (auto& x : sunk) cand[dst++] = std::move(x);
    if (!verify_cand(cand)) return false;
    *insns = std::move(cand);
    if (sunk_start_out != nullptr) *sunk_start_out = landed_start;
    return true;
  };
  struct StackMemInterval {
    int base = -1;
    int64_t off = 0;
    int64_t size = 0;
  };
  auto check_and_extract_mem = [](const ParsedBlockInsn& insn, StackMemInterval* out,
                                  bool* has_mem) -> bool {
    const RtlExpr& pat = insn.parsed.pattern;
    const MemAndUnsafeScan scan = ScanMemAndUnsafeOps(pat);
    if (insn.has_side_effects || scan.has_unsafe_op || scan.mem_count > 1 || IsCallExpr(pat) ||
        IsJumpOrReturnExpr(pat)) {
      return false;
    }
    *has_mem = (scan.mem_count == 1);
    if (!*has_mem) return true;
    return pat.IsSet() &&
           (ExtractStackBaseDispMem(pat.SetDest(), &out->base, &out->off, &out->size) ||
            ExtractStackBaseDispMem(pat.SetSrc(), &out->base, &out->off, &out->size)) &&
           out->size > 0;
  };
  bool solo_ok = true;
  absl::btree_set<int> g1_reads;
  absl::btree_set<int> g1_writes;
  std::vector<StackMemInterval> g1_mems;
  for (size_t k = g1_start; k < g1_end; ++k) {
    StackMemInterval km;
    bool has_mem = false;
    if (!check_and_extract_mem((*insns)[k], &km, &has_mem)) {
      solo_ok = false;
      break;
    }
    g1_reads.insert((*insns)[k].read_regs.begin(), (*insns)[k].read_regs.end());
    g1_writes.insert((*insns)[k].write_regs.begin(), (*insns)[k].write_regs.end());
    if (has_mem) g1_mems.push_back(km);
  }
  for (size_t m = g1_end; m < g2_end && solo_ok; ++m) {
    StackMemInterval mm_iv;
    bool has_mem = false;
    if (!check_and_extract_mem((*insns)[m], &mm_iv, &has_mem) ||
        !SetsAreDisjoint(g1_writes, (*insns)[m].read_regs) ||
        !SetsAreDisjoint(g1_writes, (*insns)[m].write_regs) ||
        !SetsAreDisjoint(g1_reads, (*insns)[m].write_regs)) {
      solo_ok = false;
      break;
    }
    if (has_mem) {
      for (const StackMemInterval& gm : g1_mems) {
        if (gm.base != mm_iv.base ||
            std::max(gm.off, mm_iv.off) < std::min(gm.off + gm.size, mm_iv.off + mm_iv.size)) {
          solo_ok = false;
          break;
        }
      }
    }
  }
  if (solo_ok) {
    std::vector<bool> solo_sink(g2_end - g1_start, false);
    for (size_t k = g1_start; k < g1_end; ++k) solo_sink[k - g1_start] = true;
    if (try_sink_mask(solo_sink)) return true;
  }
  std::vector<bool> in_sink(g2_end - g1_start, false);
  for (size_t k = g1_start; k < g1_end; ++k) in_sink[k - g1_start] = true;
  for (size_t k = g1_end; k < g2_start; ++k) {
    for (size_t m = g1_start; m < k; ++m) {
      if (in_sink[m - g1_start] && has_dep[m][k]) {
        in_sink[k - g1_start] = true;
        break;
      }
    }
  }
  for (size_t a = g1_start; a < g2_end; ++a) {
    if (!in_sink[a - g1_start]) continue;
    for (size_t m = a + 1; m < g2_end; ++m) {
      if (!in_sink[m - g1_start] && has_dep[a][m]) return false;
    }
  }
  return try_sink_mask(in_sink);
}

bool InsnSetsHardRegWithMode(const RtlExpr& root, int regno, RtlMachineMode mode) {
  auto matches_set = [&](const RtlExpr& se) {
    return se.IsSet() && se.children.size() == 2 && se.SetDest().IsHardReg() &&
           se.SetDest().RegNo() == regno && se.SetDest().mode == mode;
  };
  if (root.IsSet()) return matches_set(root);
  if (root.IsParallel()) {
    return std::any_of(root.children.begin(), root.children.end(), matches_set);
  }
  return false;
}

// Mirrors `sched.c:2557-2609` (`kSched1` latency fill): after sinking a
// long-latency `MD` pair `(M; R)` past an `r_lo` group to restore `reload1.c`
// round-robin parity, refill up to `ResultReadyCost(M) - 1` slots between
// `(M; R)` and `R`'s first consumer with independent note-free register-only
// non-spill insns hoisted by `sched2`, verified against `verify_cand`.
template <typename MatchReloadFn, typename VerifyFn>
void RefillSunkMdLatencyGap(size_t body_start, size_t new_md_start, size_t new_md_end,
                            const absl::btree_set<int>& spill_regs,
                            const sched_model::MachineModel& mm,
                            const MatchReloadFn& is_reload_mem_op, const VerifyFn& verify_cand,
                            std::vector<ParsedBlockInsn>* insns_ptr) {
  auto& insns = *insns_ptr;
  if (new_md_end - new_md_start != 2 || new_md_end > insns.size()) return;
  const int md_lat = mm.ResultReadyCost(insns[new_md_start].parsed, sched_model::Phase::kSched1);
  const RtlExpr& rpat = insns[new_md_end - 1].parsed.pattern;
  if (md_lat < 4 || !rpat.IsSet() || !rpat.SetDest().IsHardReg()) return;
  const int r_dst = rpat.SetDest().RegNo();
  const int r_dst_nregs = std::max(1, mm.HardRegNRegs(r_dst, rpat.SetDest().mode));
  auto touches_r_dst = [&](const absl::btree_set<int>& regs) {
    for (int w = 0; w < r_dst_nregs && r_dst + w < kMipsFirstPseudoRegister; ++w) {
      if (regs.contains(r_dst + w)) return true;
    }
    return false;
  };
  size_t c_idx = insns.size();
  for (size_t j = new_md_end; j < insns.size(); ++j) {
    if (touches_r_dst(insns[j].read_regs)) {
      c_idx = j;
      break;
    }
    if (touches_r_dst(insns[j].write_regs) || IsCallExpr(insns[j].parsed.pattern) ||
        IsJumpOrReturnExpr(insns[j].parsed.pattern)) {
      break;
    }
  }
  if (c_idx >= insns.size()) return;
  int gap = 0;
  for (size_t j = new_md_end; j < c_idx; ++j) {
    const RtlOp jop = insns[j].parsed.pattern.op;
    if (jop == RtlOp::kNote || jop == RtlOp::kCodeLabel || jop == RtlOp::kBarrier) continue;
    const bool is_spill_const_reload =
        insns[j].parsed.pattern.IsSet() && insns[j].read_regs.empty() &&
        !insns[j].write_regs.empty() &&
        std::all_of(insns[j].write_regs.begin(), insns[j].write_regs.end(),
                    [&](int r) { return spill_regs.contains(r); });
    if (!is_reload_mem_op(insns[j]) && !is_spill_const_reload) ++gap;
  }
  // Mirrors `sched.c:4803-4818`: unpaired `REG_LIBCALL` multi-word blocks have
  // a deleted `(set (reg d) (reg d)) (REG_RETVAL)` self-move occupying 1
  // `kSched1` cycle immediately after the block's final subword write.
  for (size_t i = body_start; i < c_idx; ++i) {
    const RtlExpr& ip = insns[i].parsed.pattern;
    if (ip.op != RtlOp::kClobber || ip.children.size() != 1 || !ip.children[0].IsHardReg()) {
      continue;
    }
    const bool has_libcall = std::any_of(
        insns[i].parsed.reg_notes.begin(), insns[i].parsed.reg_notes.end(),
        [](const RtlRegNote& note) { return note.kind == RtlMachineMode::kRegLibcall; });
    if (!has_libcall) continue;
    const int d_reg = ip.children[0].RegNo();
    const int d_nregs = mm.HardRegNRegs(d_reg, ip.children[0].mode);
    if (d_nregs < 2) continue;
    auto touches_d = [&](const absl::btree_set<int>& regs) {
      for (int off = 0; off < d_nregs; ++off) {
        if (regs.contains(d_reg + off)) return true;
      }
      return false;
    };
    size_t last_def = insns.size();
    bool has_retval = false;
    for (size_t j = i + 1; j < insns.size(); ++j) {
      if (IsCallExpr(insns[j].parsed.pattern) || IsJumpOrReturnExpr(insns[j].parsed.pattern)) {
        break;
      }
      if (std::any_of(
              insns[j].parsed.reg_notes.begin(), insns[j].parsed.reg_notes.end(),
              [](const RtlRegNote& note) { return note.kind == RtlMachineMode::kRegRetval; }) &&
          touches_d(insns[j].write_regs)) {
        has_retval = true;
        break;
      }
      if (insns[j].parsed.pattern.op == RtlOp::kClobber && touches_d(insns[j].write_regs)) {
        break;
      }
      const bool writes_d = touches_d(insns[j].write_regs);
      const bool reads_d = touches_d(insns[j].read_regs);
      const bool is_subreg_set =
          insns[j].parsed.pattern.IsSet() && insns[j].parsed.pattern.SetDest().op == RtlOp::kSubreg;
      if (reads_d && (!writes_d || !is_subreg_set)) break;
      if (writes_d) last_def = j;
    }
    if (!has_retval && last_def >= new_md_end && last_def < c_idx) {
      ++gap;
    }
  }
  auto is_pure_reg_filler = [&](const ParsedBlockInsn& insn) {
    const RtlExpr& pat = insn.parsed.pattern;
    const MemAndUnsafeScan scan = ScanMemAndUnsafeOps(pat);
    return pat.IsSet() && !insn.has_side_effects && scan.mem_count == 0 && !scan.has_unsafe_op &&
           insn.parsed.reg_notes.empty() && SetsAreDisjoint(insn.read_regs, spill_regs) &&
           SetsAreDisjoint(insn.write_regs, spill_regs) && !insn.read_regs.contains(kMipsHiRegno) &&
           !insn.read_regs.contains(kMipsLoRegno) && !insn.write_regs.contains(kMipsHiRegno) &&
           !insn.write_regs.contains(kMipsLoRegno);
  };
  auto note_kills_reads = [&](const ParsedBlockInsn& insn, const absl::btree_set<int>& reads) {
    for (const RtlRegNote& note : insn.parsed.reg_notes) {
      if (note.kind != RtlMachineMode::kRegDead || !note.datum.IsHardReg() ||
          note.datum.IsArgPointerReg()) {
        continue;
      }
      const int dr = note.datum.RegNo();
      for (int w = 0, dnr = std::max(1, mm.HardRegNRegs(dr, note.datum.mode));
           w < dnr && dr + w < kMipsFirstPseudoRegister; ++w) {
        if (reads.contains(dr + w)) return true;
      }
    }
    return false;
  };
  size_t insert_at = new_md_end;
  while (gap + 1 < md_lat) {
    bool refilled = false;
    for (size_t rev = new_md_start; rev > body_start; --rev) {
      const size_t k = rev - 1;
      const RtlExpr& kp = insns[k].parsed.pattern;
      if (IsCallExpr(kp) || IsJumpOrReturnExpr(kp)) break;
      if (!is_pure_reg_filler(insns[k])) continue;
      bool ok = true;
      for (size_t j = k + 1; j < insert_at; ++j) {
        const RtlOp jop = insns[j].parsed.pattern.op;
        if (note_kills_reads(insns[j], insns[k].read_regs) || insns[j].has_side_effects ||
            jop == RtlOp::kUse || jop == RtlOp::kAsmOperands || jop == RtlOp::kAsmInput ||
            jop == RtlOp::kUnspecVolatile || IsCallExpr(insns[j].parsed.pattern) ||
            IsJumpOrReturnExpr(insns[j].parsed.pattern) ||
            !SetsAreDisjoint(insns[k].write_regs, insns[j].read_regs) ||
            !SetsAreDisjoint(insns[k].write_regs, insns[j].write_regs) ||
            !SetsAreDisjoint(insns[k].read_regs, insns[j].write_regs)) {
          ok = false;
          break;
        }
      }
      if (!ok) continue;
      std::vector<ParsedBlockInsn> cand = insns;
      std::rotate(cand.begin() + static_cast<ptrdiff_t>(k),
                  cand.begin() + static_cast<ptrdiff_t>(k + 1),
                  cand.begin() + static_cast<ptrdiff_t>(insert_at));
      if (verify_cand(cand)) {
        insns = std::move(cand);
        --new_md_start;
        --new_md_end;
        ++gap;
        refilled = true;
        break;
      }
    }
    if (!refilled) break;
  }
}

bool IsReloadMdOutputMove(const RtlPatternAndNotes& pn, int* md_reg_out = nullptr) {
  const RtlExpr& pat = pn.pattern;
  if (!pat.IsSet() || !pat.SetDest().IsHardReg() || pat.SetDest().flags.integrated ||
      !pat.SetSrc().IsHardReg()) {
    return false;
  }
  const int md_r = pat.SetSrc().RegNo();
  if (md_r != kMipsHiRegno && md_r != kMipsLoRegno) return false;
  const bool has_dead =
      std::any_of(pn.reg_notes.begin(), pn.reg_notes.end(), [md_r](const RtlRegNote& n) {
        return n.kind == RtlMachineMode::kRegDead && n.datum.IsHardReg() && n.datum.RegNo() == md_r;
      });
  if (has_dead) return false;
  if (md_reg_out != nullptr) *md_reg_out = md_r;
  return true;
}

// Detects whether `64 hi` or `65 lo` is in `reload1.c`'s function-wide
// `spill_regs[]` via reload-inserted `(set dst (reg 64/65))` moves lacking
// `(REG_DEAD 64/65)` (`reload1.c:5641`).
void DetectSpilledMdRegs(const RtlControlFlowGraph& cfg, size_t b,
                         absl::Span<const ParsedBlockInsn> insns, bool* has_spilled_hi,
                         bool* has_spilled_lo) {
  *has_spilled_hi = false;
  *has_spilled_lo = false;
  auto record = [&](const RtlPatternAndNotes& pn) {
    int md_r = -1;
    if (!IsReloadMdOutputMove(pn, &md_r)) return false;
    if (md_r == kMipsHiRegno) *has_spilled_hi = true;
    if (md_r == kMipsLoRegno) *has_spilled_lo = true;
    return *has_spilled_hi && *has_spilled_lo;
  };
  for (const ParsedBlockInsn& insn : insns) {
    if (record(insn.parsed)) return;
  }
  for (size_t ob = 0; ob < cfg.rpo_blocks.size(); ++ob) {
    if (ob == b) continue;
    const RtlBasicBlock& oblk = cfg.rpo_blocks[ob];
    const bool synced_rtl = (oblk.rtl_insns.size() == oblk.instructions.size());
    for (size_t oi = 0; oi < oblk.instructions.size(); ++oi) {
      if (synced_rtl && oblk.rtl_insns[oi].loop_note_kind.has_value()) {
        continue;
      }
      if (const absl::StatusOr<RtlPatternAndNotes> pn = ParsePatternAndNotes(oblk.instructions[oi]);
          pn.ok() && record(*pn)) {
        return;
      }
    }
  }
}

// Mirrors `reload1.c:3716-3721, 3773-3778, 4084-4088, 4757-4768, 4860`:
// solitary MD `(clobber (reg 64/65))` in a `PARALLEL` advances `last_spill_reg`
// past bank spills when `64 hi`/`65 lo` is in `spill_regs[]`.
bool HasSpilledMdScratchClobber(const RtlExpr& pat, bool has_spilled_hi, bool has_spilled_lo) {
  if ((!has_spilled_hi && !has_spilled_lo) || !pat.IsParallel()) return false;
  bool clobbers_spilled_md = false;
  for (const RtlExpr& ch : pat.children) {
    if (ch.IsSet() && ch.SetDest().IsHardReg() &&
        (ch.SetDest().RegNo() == kMipsHiRegno || ch.SetDest().RegNo() == kMipsLoRegno)) {
      return false;
    }
    if (ch.op == RtlOp::kClobber && ch.children.size() == 1 && ch.children[0].IsHardReg()) {
      const int r = ch.children[0].RegNo();
      if ((r == kMipsHiRegno && has_spilled_hi) || (r == kMipsLoRegno && has_spilled_lo)) {
        clobbers_spilled_md = true;
      }
    }
  }
  return clobbers_spilled_md;
}

// Mirrors `reload1.c:4758-4766` (`choose_reload_regs`: `i = (last_spill_reg + 1) % n_spills`):
// when a block uses exactly two proven `FP_REGS` or `GR_REGS` spill registers
// `{r_a, r_b}` and `sched2` reordered two independent reload groups `G1, G2`
// breaking strict 2-register round-robin alternation, try rotating `G2` (with
// its backward dep closure) ahead of `G1` or sinking `G1` (with its forward
// dep closure) past `G2` when verified against exact `kSched2` forward replay.
template <typename VerifyFn>
bool RestoreRoundRobinTwoRegSpillOrder(const RtlControlFlowGraph& cfg, size_t b, bool gp64,
                                       bool fp64, bool is_fp_bank,
                                       const absl::btree_set<int64_t>& proven_spill_offsets,
                                       const sched_model::RegFacts& facts_s2,
                                       const sched_model::MachineModel& mm,
                                       const VerifyFn& verify_cand,
                                       std::vector<ParsedBlockInsn>* insns_ptr) {
  auto& insns = *insns_ptr;
  if (insns.size() < 4) {
    return false;
  }
  absl::btree_set<int> use_pinned_regs;
  for (const ParsedBlockInsn& insn : insns) {
    if (insn.parsed.pattern.op == RtlOp::kUse && insn.parsed.pattern.children.size() == 1 &&
        insn.parsed.pattern.children[0].IsHardReg()) {
      InsertRegSpan(insn.parsed.pattern.children[0].RegNo(), insn.parsed.pattern.children[0].mode,
                    gp64, fp64, &use_pinned_regs);
    }
  }
  const absl::btree_set<int> spill_regs =
      is_fp_bank ? CollectBlockProvenFpSpillRegs(cfg, b, insns, proven_spill_offsets,
                                                 use_pinned_regs, gp64, fp64)
                 : CollectBlockProvenGprSpillRegs(cfg, b, insns, proven_spill_offsets,
                                                  use_pinned_regs, gp64, fp64);
  if (spill_regs.size() != 2) {
    return false;
  }
  const int r_hi = *spill_regs.rbegin();
  const int expected_base = cfg.sideband.frame_pointer_needed ? kMipsFpRegno : kMipsSpRegno;
  auto match_in_reload = [&](const ParsedBlockInsn& insn) -> int {
    const RtlExpr& pat = insn.parsed.pattern;
    if (!pat.IsSet() || !pat.SetDest().IsHardReg() || pat.SetDest().flags.integrated) {
      return -1;
    }
    const int r = pat.SetDest().RegNo();
    if (!spill_regs.contains(r)) {
      return -1;
    }
    const RtlExpr& src = pat.SetSrc();
    if (is_fp_bank && src.op == RtlOp::kConstDouble) {
      return r;
    }
    if (!is_fp_bank && src.op == RtlOp::kConstInt && insn.parsed.reg_notes.empty()) {
      return r;
    }
    if (src.IsHardReg() && src.RegNo() >= 2 && src.RegNo() < 32 &&
        (is_fp_bank || !spill_regs.contains(src.RegNo())) && src.mode == pat.SetDest().mode) {
      return r;
    }
    int base = -1;
    int64_t off = 0, sz = 0;
    if (ExtractStackBaseDispMem(src, &base, &off, &sz) && base == expected_base &&
        ResolveProvenBigEndianSpillOffset(off, sz, proven_spill_offsets, gp64).has_value()) {
      return r;
    }
    return -1;
  };
  auto match_out_reload = [&](const ParsedBlockInsn& insn) -> int {
    const RtlExpr& pat = insn.parsed.pattern;
    if (!pat.IsSet() || !pat.SetSrc().IsHardReg() || pat.SetSrc().flags.integrated) {
      return -1;
    }
    const int r = pat.SetSrc().RegNo();
    if (!spill_regs.contains(r) || HasRegDeadNoteFor(insn, r)) {
      return -1;
    }
    const RtlExpr& dst = pat.SetDest();
    if (dst.IsHardReg() && dst.RegNo() >= 2 && dst.RegNo() < 32 &&
        (is_fp_bank || !spill_regs.contains(dst.RegNo())) && dst.mode == pat.SetSrc().mode) {
      return r;
    }
    int base = -1;
    int64_t off = 0, sz = 0;
    if (ExtractStackBaseDispMem(dst, &base, &off, &sz) && base == expected_base &&
        ResolveProvenBigEndianSpillOffset(off, sz, proven_spill_offsets, gp64).has_value()) {
      return r;
    }
    return -1;
  };
  auto touched_spill_regs = [&](const ParsedBlockInsn& insn) {
    absl::btree_set<int> s;
    for (int r : spill_regs) {
      if (insn.read_regs.contains(r) || insn.write_regs.contains(r)) {
        s.insert(r);
      }
    }
    return s;
  };

  struct ReloadGroup {
    size_t start = 0;
    size_t end = 0;
    int fpr = -1;  // >= 0 iff single-spill-reg group; -2 if multi-spill-reg barrier.
    int first_in_fpr = -1;
    int last_out_fpr = -1;
    bool is_md_barrier = false;
  };

  const size_t body_start =
      (b == 0 && !is_fp_bank)
          ? ScanB0PrologueGprSaves(cfg, b, insns, proven_spill_offsets, gp64, fp64).body_start
          : 0;
  bool has_spilled_hi = false;
  bool has_spilled_lo = false;
  DetectSpilledMdRegs(cfg, b, insns, &has_spilled_hi, &has_spilled_lo);
  bool any_modified = false;
  for (int iter = 0; iter < 16; ++iter) {
    std::vector<ReloadGroup> groups;
    auto push_md_wrap = [&](size_t s, size_t e, bool is_bar) {
      groups.push_back(ReloadGroup{.start = s,
                                   .end = e,
                                   .fpr = -2,
                                   .first_in_fpr = -1,
                                   .last_out_fpr = r_hi,
                                   .is_md_barrier = is_bar});
    };
    size_t idx = body_start;
    while (idx < insns.size()) {
      if (IsCallExpr(insns[idx].parsed.pattern) || IsJumpOrReturnExpr(insns[idx].parsed.pattern)) {
        groups.push_back(ReloadGroup{.start = idx, .end = idx + 1, .fpr = -2});
        ++idx;
        continue;
      }
      const int in_r = match_in_reload(insns[idx]);
      if (in_r >= 0) {
        size_t g_start = idx;
        absl::btree_set<int> used_regs;
        used_regs.insert(in_r);
        int first_r = in_r;
        int last_r = in_r;
        size_t cur = idx + 1;
        while (cur < insns.size()) {
          const int next_in = match_in_reload(insns[cur]);
          if (next_in < 0 || used_regs.contains(next_in)) {
            break;
          }
          used_regs.insert(next_in);
          last_r = next_in;
          ++cur;
        }
        if (cur < insns.size() && !IsCallExpr(insns[cur].parsed.pattern) &&
            !IsJumpOrReturnExpr(insns[cur].parsed.pattern)) {
          const size_t cons_pos = cur;
          const auto c_regs = touched_spill_regs(insns[cons_pos]);
          if (!c_regs.empty()) {
            for (int r : c_regs) used_regs.insert(r);
            int first_alloc_r = first_r;
            int last_alloc_r = last_r;
            if (used_regs.size() == 2) {
              if (!is_fp_bank && c_regs.size() == 2) {
                // `reload.c:find_reloads` records operand 0 (earlyclobber output)
                // before operand 1 (input), so `choose_reload_regs` allocates the
                // write-only output spill reg before the read-only input spill reg.
                for (int r : used_regs) {
                  if (insns[cons_pos].write_regs.contains(r) &&
                      !insns[cons_pos].read_regs.contains(r)) {
                    first_alloc_r = r;
                    last_alloc_r = (r == first_r) ? last_r : first_r;
                  }
                }
              } else {
                // `reload1.c:4758-4860`: for a 2-spill-reg consumer insn, `op1`
                // is allocated before `op2`, so `last_spill_reg` ends on the
                // spill reg with the larger left-to-right operand read index
                // even if `emit_reload_insns` emitted an output-sharing `op2`
                // reload ahead of `op1`.
                int best_ord = -1;
                for (int r : used_regs) {
                  absl::btree_set<int> rw;
                  InsertRegSpan(r, is_fp_bank ? RtlMachineMode::kSf : RtlMachineMode::kSi, gp64,
                                fp64, &rw);
                  const int ord = FirstReadRegPreorderIndex(insns[cons_pos].parsed.pattern, rw);
                  if (ord >= 0 && (ord > best_ord || (ord == best_ord && r > last_alloc_r))) {
                    best_ord = ord;
                    last_alloc_r = r;
                  }
                }
              }
            }
            ++cur;
            if (!is_fp_bank && used_regs.size() == 1) {
              // Group consecutive same-spill-reg auto-increment / RMW insns
              // (`load r; use r; inc r; store r`) into a single atomic unit.
              const int solo_r = *used_regs.begin();
              while (cur < insns.size() && match_in_reload(insns[cur]) < 0 &&
                     match_out_reload(insns[cur]) < 0 && !IsCallExpr(insns[cur].parsed.pattern) &&
                     !IsJumpOrReturnExpr(insns[cur].parsed.pattern)) {
                const auto next_t = touched_spill_regs(insns[cur]);
                if (next_t.size() == 1 && next_t.contains(solo_r)) {
                  ++cur;
                } else {
                  break;
                }
              }
            }
            if (cur < insns.size()) {
              const int out_r = match_out_reload(insns[cur]);
              if (out_r >= 0 && used_regs.contains(out_r)) {
                ++cur;
              }
            }
            // Include any immediately following pure consumer inheriting a
            // spill reg loaded by this 2-reg group (`reload1.c:5186-5258`).
            while (used_regs.size() == 2 && cur < insns.size() && match_in_reload(insns[cur]) < 0 &&
                   match_out_reload(insns[cur]) < 0 && !IsCallExpr(insns[cur].parsed.pattern) &&
                   !IsJumpOrReturnExpr(insns[cur].parsed.pattern)) {
              const auto next_t = touched_spill_regs(insns[cur]);
              if (next_t.size() == 1 && used_regs.contains(*next_t.begin()) &&
                  !insns[cur].write_regs.contains(*next_t.begin())) {
                ++cur;
              } else {
                break;
              }
            }
            if (HasSpilledMdScratchClobber(insns[cons_pos].parsed.pattern, has_spilled_hi,
                                           has_spilled_lo)) {
              push_md_wrap(g_start, g_start, /*is_bar=*/false);
            }
            groups.push_back(ReloadGroup{
                .start = g_start,
                .end = cur,
                .fpr = (used_regs.size() == 1) ? *used_regs.begin() : -2,
                .first_in_fpr = (used_regs.size() == 1) ? first_r : first_alloc_r,
                .last_out_fpr = (used_regs.size() == 1) ? *used_regs.begin() : last_alloc_r,
            });
            idx = cur;
            continue;
          }
        }
        idx = g_start + 1;
        continue;
      }
      const auto t_regs = touched_spill_regs(insns[idx]);
      if (t_regs.empty()) {
        // Mirrors `reload1.c:3716-3721, 3773-3778` (`compare_spill_regs` sorts
        // `spill_regs[]` strictly ascending by hard reg number),
        // `config/mips/mips.h:1217-1238` (`GP_REG_LAST < FP_REG_FIRST <
        // MD_REG_FIRST`), and `reload1.c:4757-4768, 4860`: a reload-inserted
        // `HI`/`LO` (`64`/`65`) MD output reload or spilled MD scratch clobber
        // sets `last_spill_reg = spill_reg_order[64/65]` past all
        // `GR_REGS`/`FP_REGS` entries in `spill_regs[]`, so the next bank spill
        // allocation wraps around to `r_lo` (equivalent to `prev_fpr = r_hi`).
        const RtlExpr& pat = insns[idx].parsed.pattern;
        if (IsReloadMdOutputMove(insns[idx].parsed)) {
          size_t md_start = idx;
          if (idx > body_start && (groups.empty() || groups.back().end <= idx - 1) &&
              touched_spill_regs(insns[idx - 1]).empty() &&
              InsnSetsHardRegWithMode(insns[idx - 1].parsed.pattern, pat.SetSrc().RegNo(),
                                      pat.SetSrc().mode)) {
            md_start = idx - 1;
          }
          push_md_wrap(md_start, idx + 1, /*is_bar=*/true);
        } else if (HasSpilledMdScratchClobber(pat, has_spilled_hi, has_spilled_lo)) {
          push_md_wrap(idx, idx + 1, /*is_bar=*/false);
        }
        ++idx;
        continue;
      }
      if (!t_regs.empty()) {
        size_t g_start = idx;
        size_t cur = idx + 1;
        absl::btree_set<int> used_regs = t_regs;
        if (cur < insns.size()) {
          const int out_r = match_out_reload(insns[cur]);
          if (out_r >= 0 && used_regs.contains(out_r)) {
            ++cur;
          }
        }
        const bool has_md_scratch_wrap =
            HasSpilledMdScratchClobber(insns[idx].parsed.pattern, has_spilled_hi, has_spilled_lo);
        // `reload1.c:4757-4870, 5186-5258`: pure reader inherits without allocating.
        if (cur == idx + 1 && SetsAreDisjoint(insns[idx].write_regs, t_regs)) {
          if (has_md_scratch_wrap) {
            groups.push_back(ReloadGroup{
                .start = idx, .end = idx + 1, .fpr = -2, .first_in_fpr = -1, .last_out_fpr = r_hi});
          }
          ++idx;
          continue;
        }
        if (has_md_scratch_wrap) {
          groups.push_back(ReloadGroup{.start = g_start,
                                       .end = g_start,
                                       .fpr = -2,
                                       .first_in_fpr = -1,
                                       .last_out_fpr = r_hi});
        }
        groups.push_back(ReloadGroup{
            .start = g_start,
            .end = cur,
            .fpr = (used_regs.size() == 1) ? *used_regs.begin() : -2,
            .first_in_fpr = (used_regs.size() == 1) ? *used_regs.begin() : -1,
            .last_out_fpr = (used_regs.size() == 1) ? *used_regs.begin() : -1,
        });
        idx = cur;
        continue;
      }
      ++idx;
    }

    const std::vector<std::vector<bool>> has_dep = BuildSched2HazardMatrix(insns, facts_s2, mm);
    bool applied = false;
    int prev_fpr = -1;
    for (size_t gi = 0; gi < groups.size(); ++gi) {
      const ReloadGroup& g1 = groups[gi];
      // `reload1.c:4758-4766, 5186-5258`: if a 2-reg group
      // `[in0(r0), in1(r1), cons, inh_cons]` has `r0 == prev_fpr`, `r1 != prev_fpr`,
      // and `inh_cons` only reads `r1` (inheriting `r1`), un-swap to
      // `[in1(r1), inh_cons, in0(r0), cons]` when verified against exact `kSched2`.
      if (g1.fpr == -2 && prev_fpr >= 0 && g1.first_in_fpr == prev_fpr && g1.end - g1.start == 4) {
        const int r0 = match_in_reload(insns[g1.start]);
        const int r1 = match_in_reload(insns[g1.start + 1]);
        const auto inh_regs = touched_spill_regs(insns[g1.start + 3]);
        if (r0 == prev_fpr && r1 >= 0 && r1 != prev_fpr && inh_regs.size() == 1 &&
            inh_regs.contains(r1) && !insns[g1.start + 3].write_regs.contains(r1) &&
            !has_dep[g1.start][g1.start + 1] && !has_dep[g1.start][g1.start + 3] &&
            !has_dep[g1.start + 2][g1.start + 3]) {
          std::vector<ParsedBlockInsn> cand = insns;
          cand[g1.start] = insns[g1.start + 1];
          cand[g1.start + 1] = insns[g1.start + 3];
          cand[g1.start + 2] = insns[g1.start];
          cand[g1.start + 3] = insns[g1.start + 2];
          if (verify_cand(cand)) {
            insns = std::move(cand);
            any_modified = true;
            applied = true;
            break;
          }
        }
      }
      if (g1.is_md_barrier && gi + 2 < groups.size()) {
        const int r_lo = *spill_regs.begin();
        const ReloadGroup& g_lo1 = groups[gi + 1];
        const ReloadGroup& g_lo2 = groups[gi + 2];
        // Mirrors `reload1.c:4757-4771, 4795-4835, 4860`: a single-reg `r_lo`
        // input reload (`force_group == 0`) immediately following another
        // `r_lo` group requires an intervening `MD` (`hi`/`lo`) barrier to wrap
        // `last_spill_reg` back to `r_lo`; sink a preceding hoisted `MD` pair
        // past `g_lo1` when verified.
        size_t sunk_start = 0;
        if (g_lo1.fpr == r_lo && g_lo2.fpr == r_lo && match_in_reload(insns[g_lo2.start]) == r_lo &&
            MipsHardRegNregs(r_lo, insns[g_lo2.start].parsed.pattern.SetDest().mode, gp64, fp64) ==
                1 &&
            TrySinkRoundRobinGroupPast(g1.start, g1.end, g_lo1.start, g_lo1.end, has_dep,
                                       verify_cand, &insns, &sunk_start)) {
          const size_t md_len = g1.end - g1.start;
          const size_t new_md_start = sunk_start;
          const size_t new_md_end = sunk_start + md_len;
          RefillSunkMdLatencyGap(
              body_start, new_md_start, new_md_end, spill_regs, mm,
              [&](const ParsedBlockInsn& insn) {
                return match_in_reload(insn) >= 0 || match_out_reload(insn) >= 0;
              },
              verify_cand, &insns);
          any_modified = true;
          applied = true;
          break;
        }
      }
      if (g1.fpr < 0) {
        prev_fpr = g1.last_out_fpr;
        continue;
      }
      if (gi + 1 >= groups.size()) {
        break;
      }
      const ReloadGroup& g2 = groups[gi + 1];
      const bool single_pair_violation =
          (prev_fpr >= 0 && g1.fpr == prev_fpr && g2.fpr >= 0 && g2.fpr != prev_fpr);
      // Mirrors `reload1.c:4757-4766` (`allocate_reload_reg` round-robin):
      // at the start of a segment (`prev_fpr < 0`), a leading `(A, B, B)` or
      // `(A, B, {first_in=B, ...})` sequence breaks strict 2-register alternation
      // and can only originate from `(B, A, ...)` if `sched2` swapped the first two.
      const bool leading_pair_violation =
          (prev_fpr < 0 && g2.fpr >= 0 && g1.fpr != g2.fpr && gi + 2 < groups.size() &&
           (groups[gi + 2].fpr == g2.fpr ||
            (groups[gi + 2].fpr == -2 && groups[gi + 2].first_in_fpr == g2.fpr)));
      const bool single_before_two_reg_violation =
          (g2.fpr == -2 && g2.first_in_fpr == g1.fpr && g2.last_out_fpr >= 0 &&
           g2.last_out_fpr != g1.fpr && (prev_fpr < 0 || prev_fpr != g2.first_in_fpr));
      if (single_pair_violation || leading_pair_violation || single_before_two_reg_violation) {
        // Direction 1: hoist `g2` (with minimal backward dep closure inside
        // `[g1.end, g2.end)`) ahead of `g1`.
        std::vector<bool> in_move(g2.end - g1.start, false);
        for (size_t k = g2.start; k < g2.end; ++k) in_move[k - g1.start] = true;
        for (size_t k = g2.start; k > g1.end; --k) {
          const size_t pos = k - 1;
          for (size_t m = pos + 1; m < g2.end; ++m) {
            if (in_move[m - g1.start] && has_dep[pos][m]) {
              in_move[pos - g1.start] = true;
              break;
            }
          }
        }
        bool legal = true;
        for (size_t a = g1.start; a < g2.end && legal; ++a) {
          if (in_move[a - g1.start]) continue;
          for (size_t m = a + 1; m < g2.end; ++m) {
            if (in_move[m - g1.start] && has_dep[a][m]) {
              legal = false;
              break;
            }
          }
        }
        if (legal) {
          std::vector<ParsedBlockInsn> cand = insns;
          std::vector<ParsedBlockInsn> moved;
          std::vector<ParsedBlockInsn> stayed;
          for (size_t k = g1.start; k < g2.end; ++k) {
            (in_move[k - g1.start] ? moved : stayed).push_back(cand[k]);
          }
          size_t dst = g1.start;
          for (auto& x : moved) cand[dst++] = std::move(x);
          for (auto& x : stayed) cand[dst++] = std::move(x);
          if (verify_cand(cand)) {
            insns = std::move(cand);
            any_modified = true;
            applied = true;
            break;
          }
        }
        // Direction 2: sink `g1` immediately after `g2`.
        if (TrySinkRoundRobinGroupPast(g1.start, g1.end, g2.start, g2.end, has_dep, verify_cand,
                                       &insns)) {
          any_modified = true;
          applied = true;
          break;
        }
      }
      prev_fpr = g1.fpr;
    }
    if (!applied) {
      break;
    }
  }
  return any_modified;
}

// =============================================================================
// Model-Guided Stage 6 (`kSched1`) Inversion & Stage 3 (`kSched2`) Selection
// =============================================================================

bool ExtractBasePseudoOrRegNo(const RtlExpr& x, int* out_regno) {
  if (x.op == RtlOp::kReg) {
    *out_regno = x.RegNo();
    return true;
  }
  if (x.op == RtlOp::kSubreg && !x.children.empty() && x.children[0].op == RtlOp::kReg) {
    *out_regno = x.children[0].RegNo();
    return true;
  }
  return false;
}

bool IsMipsLargeIntForSched1Split(int64_t val) {
  // Mirrors `config/mips/mips.c:416` (`large_int`): does not fit in signed
  // 16-bit, unsigned 16-bit, or a bare upper 16-bit `lui` constant.
  const uint32_t u32 = static_cast<uint32_t>(val);
  return (val < -32768 || val > 32767) && (val < 0 || val > 65535) && ((u32 & 0x0000ffffu) != 0u);
}

// Finds split `large_int` `lui`/`ori` pairs (`mips.md:3208-3221`) in `block` so
// `InvertBlockOrder(kSched1)` contracts them back into adjacent `lui; ori` pairs
// for `InvertUpdateFlowInfo` whenever compatible with exact forward `sched1` replay.
std::vector<sched_model::AdjacentPair> FindSplitLargeIntAdjacentPairs(
    absl::Span<const sched_model::Insn> block) {
  std::vector<sched_model::AdjacentPair> pairs;
  const int n = static_cast<int>(block.size());
  std::vector<bool> used(static_cast<size_t>(n), false);

  auto is_barrier = [](const sched_model::Insn& insn) {
    if (!insn.leading_loop_notes.empty()) {
      return true;
    }
    bool barrier = false;
    insn.pn.pattern.Visit([&](const RtlExpr& node) {
      if (node.op == RtlOp::kAsmInput || (node.op == RtlOp::kAsmOperands && node.flags.volatil) ||
          node.op == RtlOp::kUnspecVolatile ||
          (node.op == RtlOp::kUnknown && node.raw_op == "trap_if")) {
        barrier = true;
      }
    });
    return barrier;
  };

  for (int i = 0; i < n; ++i) {
    if (used[static_cast<size_t>(i)] ||
        block[static_cast<size_t>(i)].kind != sched_model::Insn::Kind::kInsn) {
      continue;
    }
    const RtlExpr& pat1 = block[static_cast<size_t>(i)].pn.pattern;
    if (pat1.op != RtlOp::kSet || pat1.SetSrc().op != RtlOp::kConstInt) {
      continue;
    }
    const RtlExpr& dst1 = pat1.SetDest();
    if (dst1.mode != RtlMachineMode::kSi) {
      continue;
    }
    int dest_regno = -1;
    if (!ExtractBasePseudoOrRegNo(dst1, &dest_regno)) {
      continue;
    }
    const uint32_t hi_u32 = static_cast<uint32_t>(pat1.SetSrc().int_val);
    if ((hi_u32 & 0x0000ffffu) != 0u) {
      continue;
    }

    for (int j = i + 1; j < n; ++j) {
      if (is_barrier(block[static_cast<size_t>(j)])) {
        break;
      }
      const RtlExpr& pat2 = block[static_cast<size_t>(j)].pn.pattern;
      if (!used[static_cast<size_t>(j)] &&
          block[static_cast<size_t>(j)].kind == sched_model::Insn::Kind::kInsn &&
          pat2.op == RtlOp::kSet && pat2.children.size() >= 2 && pat2.SetDest() == dst1 &&
          pat2.SetSrc().op == RtlOp::kIor && pat2.SetSrc().mode == RtlMachineMode::kSi &&
          pat2.SetSrc().children.size() == 2 && pat2.SetSrc().children[0] == dst1 &&
          pat2.SetSrc().children[1].op == RtlOp::kConstInt) {
        const uint32_t lo_u32 = static_cast<uint32_t>(pat2.SetSrc().children[1].int_val);
        if ((lo_u32 & 0xffff0000u) == 0u &&
            IsMipsLargeIntForSched1Split(static_cast<int32_t>(hi_u32 | lo_u32))) {
          pairs.push_back(sched_model::AdjacentPair{.first = i, .second = j});
          used[static_cast<size_t>(i)] = true;
          used[static_cast<size_t>(j)] = true;
          break;
        }
      }
      // Stop if an intervening instruction mentions `dest_regno`.
      bool touches_reg = false;
      pat2.Visit([&](const RtlExpr& node) {
        if (node.op == RtlOp::kReg && node.RegNo() == dest_regno) {
          touches_reg = true;
        }
      });
      if (touches_reg) {
        break;
      }
    }
  }
  return pairs;
}

void ApplyReorderedSchedRegion(RtlBasicBlock* blk, const sched_model::ParsedSchedRegion& region,
                               absl::Span<const int> order_in_sched) {
  const std::vector<std::string> orig_insns = blk->instructions;
  const std::vector<RtlInsn> orig_rtl = blk->rtl_insns;
  const bool has_synced_rtl = (orig_rtl.size() == orig_insns.size());

  std::vector<std::string> new_insns;
  std::vector<std::optional<std::vector<RtlExpr>>> new_fusage;
  new_insns.reserve(orig_insns.size());
  new_fusage.reserve(orig_insns.size());

  auto push_orig = [&](size_t idx) {
    new_insns.push_back(orig_insns[idx]);
    if (has_synced_rtl && orig_rtl[idx].has_explicit_call_fusage) {
      new_fusage.push_back(orig_rtl[idx].call_fusage);
    } else {
      new_fusage.push_back(std::nullopt);
    }
  };

  for (size_t idx : region.prefix_orig_indices) {
    push_orig(idx);
  }
  for (RtlLoopNoteKind nk : region.region_note_list) {
    new_insns.push_back(std::string(RtlLoopNoteKindToSexpr(nk)));
    new_fusage.push_back(std::nullopt);
  }
  for (int sched_idx : order_in_sched) {
    const auto& insn = region.sched_block[static_cast<size_t>(sched_idx)];
    for (RtlLoopNoteKind nk : insn.leading_loop_notes) {
      new_insns.push_back(std::string(RtlLoopNoteKindToSexpr(nk)));
      new_fusage.push_back(std::nullopt);
    }
    push_orig(region.sched_orig_indices[static_cast<size_t>(sched_idx)]);
  }
  for (size_t idx : region.suffix_orig_indices) {
    push_orig(idx);
  }

  blk->instructions = std::move(new_insns);
  blk->SyncRtlInsnsFromInstructions();
  for (size_t i = 0; i < blk->rtl_insns.size() && i < new_fusage.size(); ++i) {
    if (new_fusage[i].has_value() && !blk->rtl_insns[i].has_explicit_call_fusage) {
      blk->rtl_insns[i].has_explicit_call_fusage = true;
      blk->rtl_insns[i].call_fusage = std::move(*new_fusage[i]);
    }
  }
}

std::string BuildSchedModelPatternKey(const sched_model::Insn& insn) {
  std::string key = insn.pn.pattern.ToGccPrintRtlString();
  if (insn.pn.has_explicit_call_fusage) {
    key.push_back('|');
    for (const RtlExpr& fu : insn.pn.call_fusage) {
      key.append(fu.ToGccPrintRtlString());
      key.push_back(';');
    }
  }
  return key;
}

void UnscheduleSched1WithModel(RtlControlFlowGraph* cfg, const CompilationProfile& profile) {
  const sched_model::MachineModel mm = sched_model::MachineModel::FromProfile(profile);
  const sched_model::RegFacts facts =
      sched_model::RegFacts::FromCfg(*cfg, profile, sched_model::Phase::kSched1);
  RtlControlFlowGraph live_cfg = *cfg;
  ReconstructRtlLiveness(
      &live_cfg, profile,
      {.reload_completed = false, .update_reg_notes = false, .preserve_phantom_pseudos = false});

  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    RtlBasicBlock& blk = cfg->rpo_blocks[b];
    const sched_model::ParsedSchedRegion region =
        sched_model::ParseBlockForSchedModel(blk, b, sched_model::Phase::kSched1);
    if (!region.valid || region.sched_block.size() <= 1) {
      continue;
    }

    absl::btree_set<int> live_at_end;
    for (int succ : blk.successors) {
      if (const auto it = live_cfg.sideband.basic_block_live_at_start.find(succ);
          it != live_cfg.sideband.basic_block_live_at_start.end()) {
        live_at_end.insert(it->second.begin(), it->second.end());
      }
    }

    const std::vector<sched_model::AdjacentPair> split_pairs =
        FindSplitLargeIntAdjacentPairs(region.sched_block);
    const std::vector<int> preferred_order = sched_model::BuildCanonicalPreSched1PreferenceOrder(
        region.sched_block, b, facts, mm, split_pairs);

    auto violates_b0_prefix_skip = [&](absl::Span<const int> cand) -> bool {
      // Never place a `sched.c:3197-3214` hard-reg-source copy at index 0 of
      // block 0's scheduled region (unless index 0 already matched it), as GCC
      // would absorb it into the unscheduled prefix on forward replay.
      return b == 0 && !cand.empty() && cand[0] != 0 &&
             !sched_model::IsSched1Block0PrefixAbsorbable(region.sched_block[0]) &&
             sched_model::IsSched1Block0PrefixAbsorbable(
                 region.sched_block[static_cast<size_t>(cand[0])]);
    };

    std::optional<std::vector<int>> inv =
        sched_model::InvertBlockOrder(region.sched_block, facts, mm, sched_model::Phase::kSched1,
                                      live_at_end, preferred_order, split_pairs);
    if (inv.has_value() && violates_b0_prefix_skip(*inv) && !preferred_order.empty()) {
      inv =
          sched_model::InvertBlockOrder(region.sched_block, facts, mm, sched_model::Phase::kSched1,
                                        live_at_end, /*preferred_order=*/{}, split_pairs);
    }
    if (inv.has_value() && violates_b0_prefix_skip(*inv) && !split_pairs.empty()) {
      inv =
          sched_model::InvertBlockOrder(region.sched_block, facts, mm, sched_model::Phase::kSched1,
                                        live_at_end, /*preferred_order=*/{},
                                        /*preferred_adjacent=*/{});
    }
    if (inv.has_value() && !violates_b0_prefix_skip(*inv)) {
      ApplyReorderedSchedRegion(&blk, region, *inv);
    }
  }
}

void MoveOrderElemBefore(std::vector<int>* order, int elem, int anchor) {
  if (elem == anchor) {
    return;
  }
  auto it_elem = std::find(order->begin(), order->end(), elem);
  if (it_elem == order->end()) {
    return;
  }
  order->erase(it_elem);
  auto it_anchor = std::find(order->begin(), order->end(), anchor);
  if (it_anchor != order->end()) {
    order->insert(it_anchor, elem);
  }
}

void MoveOrderElemAfter(std::vector<int>* order, int elem, int anchor) {
  if (elem == anchor) {
    return;
  }
  auto it_elem = std::find(order->begin(), order->end(), elem);
  if (it_elem == order->end()) {
    return;
  }
  order->erase(it_elem);
  auto it_anchor = std::find(order->begin(), order->end(), anchor);
  if (it_anchor != order->end()) {
    order->insert(it_anchor + 1, elem);
  }
}

bool HasRegDeadCoveringSpan(const RtlPatternAndNotes& pn, int regno, RtlMachineMode mode,
                            const sched_model::MachineModel& mm) {
  const int nr = std::max(1, mm.HardRegNRegs(regno, mode));
  for (const RtlRegNote& note : pn.reg_notes) {
    if (note.kind == RtlMachineMode::kRegDead && note.datum.op == RtlOp::kReg &&
        !note.datum.IsArgPointerReg()) {
      const int dr = note.datum.RegNo();
      if (dr >= 0 && dr < kMipsFirstPseudoRegister) {
        const int dnr = std::max(1, mm.HardRegNRegs(dr, note.datum.mode));
        if (dr < regno + nr && regno < dr + dnr) {
          return true;
        }
      }
    }
  }
  return false;
}

bool HasEquivOrEqualNote(const RtlPatternAndNotes& pn) {
  for (const RtlRegNote& note : pn.reg_notes) {
    if (note.kind == RtlMachineMode::kRegEquiv || note.kind == RtlMachineMode::kRegEqual) {
      return true;
    }
  }
  return false;
}

void CollectModelInsnReadWriteHardRegs(const sched_model::Insn& insn,
                                       const sched_model::MachineModel& mm,
                                       absl::btree_set<int>* reads, absl::btree_set<int>* writes) {
  auto insert_span = [&](int r, RtlMachineMode m, absl::btree_set<int>* out) {
    if (r < 0 || r >= kMipsFirstPseudoRegister) {
      return;
    }
    const int nr = std::max(1, mm.HardRegNRegs(r, m));
    for (int w = 0; w < nr; ++w) {
      out->insert(r + w);
    }
  };
  auto walk = [&](const auto& self, const RtlExpr& e, bool in_dst) -> void {
    if (e.op == RtlOp::kSet && e.children.size() == 2) {
      if (e.SetDest().op == RtlOp::kMem) {
        self(self, e.SetDest(), /*in_dst=*/false);
      } else if (e.SetDest().op != RtlOp::kPc) {
        self(self, e.SetDest(), /*in_dst=*/true);
      }
      self(self, e.SetSrc(), /*in_dst=*/false);
      return;
    }
    if (e.op == RtlOp::kClobber && !e.children.empty()) {
      self(self, e.children[0], /*in_dst=*/true);
      return;
    }
    if (e.op == RtlOp::kSubreg && !e.children.empty() && e.children[0].op == RtlOp::kReg) {
      insert_span(e.children[0].RegNo(), e.mode, in_dst ? writes : reads);
      return;
    }
    if (e.op == RtlOp::kReg && !e.IsArgPointerReg()) {
      insert_span(e.RegNo(), e.mode, in_dst ? writes : reads);
      return;
    }
    for (const RtlExpr& ch : e.children) {
      self(self, ch, in_dst);
    }
  };
  walk(walk, insn.pn.pattern, /*in_dst=*/false);
  for (const RtlExpr& fu : insn.pn.call_fusage) {
    if (fu.op == RtlOp::kUse) {
      walk(walk, fu, /*in_dst=*/false);
    }
  }
}

struct PostReloadBlockSchedInfo {
  int n = 0;
  sched_model::PostReloadBodyBounds bounds;
  sched_model::DepGraph dep_graph;
  std::vector<std::vector<bool>> reach;
  std::vector<absl::btree_set<int>> reads;
  std::vector<absl::btree_set<int>> writes;
  absl::btree_set<int> use_pinned_regs;
  bool is_exit_block = false;
  bool fp_needed = false;
  absl::btree_set<int> live_at_end;
};

PostReloadBlockSchedInfo BuildPostReloadBlockSchedInfo(absl::Span<const sched_model::Insn> block,
                                                       size_t block_idx,
                                                       const sched_model::RegFacts& facts_s2,
                                                       const sched_model::MachineModel& mm,
                                                       const absl::btree_set<int>& live_at_end,
                                                       bool is_exit_block, bool fp_needed) {
  PostReloadBlockSchedInfo info;
  info.n = static_cast<int>(block.size());
  info.bounds = sched_model::FindPostReloadBodyBounds(block, block_idx);
  info.dep_graph = sched_model::detail::AnalyzeWithoutPendingListFlushCap(
      block, facts_s2, mm, sched_model::Phase::kSched2);
  info.is_exit_block = is_exit_block;
  info.fp_needed = fp_needed;
  info.live_at_end = live_at_end;
  info.reads.resize(static_cast<size_t>(info.n));
  info.writes.resize(static_cast<size_t>(info.n));
  for (int i = 0; i < info.n; ++i) {
    CollectModelInsnReadWriteHardRegs(block[static_cast<size_t>(i)], mm,
                                      &info.reads[static_cast<size_t>(i)],
                                      &info.writes[static_cast<size_t>(i)]);
    const RtlExpr& pat = block[static_cast<size_t>(i)].pn.pattern;
    if (pat.op == RtlOp::kUse && pat.children.size() == 1 && pat.children[0].IsHardReg()) {
      const int ur = pat.children[0].RegNo();
      const int unr = std::max(1, mm.HardRegNRegs(ur, pat.children[0].mode));
      for (int w = 0; w < unr; ++w) {
        info.use_pinned_regs.insert(ur + w);
      }
    }
  }
  info.reach.assign(static_cast<size_t>(info.n),
                    std::vector<bool>(static_cast<size_t>(info.n), false));
  for (int v = 0; v < info.n; ++v) {
    for (const sched_model::Link& l : info.dep_graph.log_links[static_cast<size_t>(v)]) {
      if (l.target >= 0 && l.target < v) {
        info.reach[static_cast<size_t>(l.target)][static_cast<size_t>(v)] = true;
      }
    }
  }
  if (info.n <= 512) {
    for (int k = 0; k < info.n; ++k) {
      for (int u = 0; u < k; ++u) {
        if (!info.reach[static_cast<size_t>(u)][static_cast<size_t>(k)]) {
          continue;
        }
        for (int v = k + 1; v < info.n; ++v) {
          if (info.reach[static_cast<size_t>(k)][static_cast<size_t>(v)]) {
            info.reach[static_cast<size_t>(u)][static_cast<size_t>(v)] = true;
          }
        }
      }
    }
  }
  return info;
}

bool IsHardRegSpanDeadAfter(const PostReloadBlockSchedInfo& info,
                            absl::Span<const sched_model::Insn> block, int idx, int regno,
                            RtlMachineMode mode, const sched_model::MachineModel& mm) {
  const int nr = std::max(1, mm.HardRegNRegs(regno, mode));
  for (int w = 0; w < nr; ++w) {
    const int r = regno + w;
    if (info.writes[static_cast<size_t>(idx)].contains(r) ||
        HasRegDeadCoveringSpan(block[static_cast<size_t>(idx)].pn, r, RtlMachineMode::kSi, mm)) {
      continue;
    }
    bool killed = false;
    for (int k = idx + 1; k < info.n; ++k) {
      if (info.reads[static_cast<size_t>(k)].contains(r)) {
        return false;
      }
      if (info.writes[static_cast<size_t>(k)].contains(r) ||
          (block[static_cast<size_t>(k)].kind == sched_model::Insn::Kind::kCall &&
           mm.CallUsed(r))) {
        killed = true;
        break;
      }
    }
    if (!killed) {
      if (info.live_at_end.contains(r) ||
          (info.is_exit_block && (r == 2 || r == 3 || r == 32 || r == 33))) {
        return false;
      }
    }
  }
  return true;
}

// Mirrors `reload1.c:2928-2934` (`eliminate_regs` `case SUBREG`) +
// Mirrors `reload1.c:2928-2934` (`eliminate_regs` `case SUBREG`): pairs each
// `(use (mem:M (+ sp wide_off)))` immediately before its narrowed big-endian
// `SUBREG` input reload in `movable`.
template <typename AddAdjFn>
void PairSubregSpillMemUsesBeforeInputReloads(absl::Span<const sched_model::Insn> block,
                                              absl::Span<const int> movable, int body_lo,
                                              int body_hi, int expected_base,
                                              const PostReloadFrameSlotClassification& frame_slots,
                                              bool target_64bit, absl::btree_set<int>* paired_uses,
                                              std::vector<int>* preferred_order,
                                              const AddAdjFn& add_adj) {
  for (int m_idx : movable) {
    const RtlExpr& mp = block[static_cast<size_t>(m_idx)].pn.pattern;
    int mbase = -1;
    int64_t moff = 0, msz = 0;
    if (!mp.IsSet()) continue;
    const bool has_src_mem =
        ExtractStackBaseDispMem(mp.SetSrc(), &mbase, &moff, &msz) && mbase == expected_base;
    const bool has_dst_mem = !has_src_mem &&
                             ExtractStackBaseDispMem(mp.SetDest(), &mbase, &moff, &msz) &&
                             mbase == expected_base;
    if (!has_src_mem && !has_dst_mem) {
      continue;
    }
    const std::optional<int64_t> wide_off = ResolveProvenBigEndianSpillOffset(
        moff, msz, frame_slots.proven_reload_spill_offsets, target_64bit);
    if (!wide_off.has_value()) continue;
    for (int u = body_lo; u < body_hi; ++u) {
      if (paired_uses->contains(u)) continue;
      const RtlExpr& up = block[static_cast<size_t>(u)].pn.pattern;
      int ubase = -1;
      int64_t uoff = 0, usz = 0;
      if (up.op == RtlOp::kUse && up.children.size() == 1 &&
          ExtractStackBaseDispMem(up.children[0], &ubase, &uoff, &usz) && ubase == expected_base &&
          uoff == *wide_off && usz > msz) {
        MoveOrderElemBefore(preferred_order, u, m_idx);
        add_adj(u, m_idx);
        paired_uses->insert(u);
        break;
      }
    }
  }
}

// Mirrors `reload1.c:2928-2934` (`eliminate_regs` `case SUBREG`) for narrowed
// big-endian `SUBREG` spill stores (e.g., spilled `DImode`
// `emit_no_conflict_block` word stores): pairs each unpaired `(use (mem:M (+ sp
// wide_off)))` immediately before the store's earliest movable input reload (or
// the store itself when it has no movable input reload). Leaves `(clobber
// (mem:M ...))` independent because `sched1` freely hoists `(clobber (reg:DI
// P))` far ahead of `P`'s word writes.
template <typename AddAdjFn>
void PairSubregSpillMemUsesBeforeSubregStores(
    absl::Span<const sched_model::Insn> block, const PostReloadBlockSchedInfo& info, int body_lo,
    int body_hi, int expected_base, const PostReloadFrameSlotClassification& frame_slots,
    bool target_64bit, const absl::btree_map<int, int>& first_input_reload_for_cons,
    absl::btree_set<int>* paired_uses, std::vector<int>* preferred_order, const AddAdjFn& add_adj) {
  for (int st = body_lo; st < body_hi; ++st) {
    if (block[static_cast<size_t>(st)].kind != sched_model::Insn::Kind::kInsn) {
      continue;
    }
    const RtlExpr& sp = block[static_cast<size_t>(st)].pn.pattern;
    int sbase = -1;
    int64_t soff = 0, ssz = 0;
    if (!sp.IsSet() || sp.SetDest().flags.in_struct ||
        !ExtractStackBaseDispMem(sp.SetDest(), &sbase, &soff, &ssz) || sbase != expected_base) {
      continue;
    }
    const std::optional<int64_t> wide_off = ResolveProvenBigEndianSpillOffset(
        soff, ssz, frame_slots.proven_reload_spill_offsets, target_64bit);
    if (!wide_off.has_value()) continue;
    // Mirrors `reload1.c:2928-2934` (`eliminate_regs`) + `reload1.c:6490`
    // (`emit_reload_insns`): when `st` is an output-reload spill store of a
    // compute insn `owner` (e.g. `(set (subreg:SI (reg:DI P) 0) (ashiftrt ...))`),
    // `(use (mem:M ...))` precedes `owner` (and any input reloads of `owner`),
    // while any `caller-save.c:411, 573-624` restore chains ahead of `(use ...)`.
    int owner = st;
    if (sp.SetSrc().IsHardReg() && !sp.SetSrc().flags.integrated) {
      const int src_r = sp.SetSrc().RegNo();
      for (int k = st - 1; k >= body_lo; --k) {
        if (block[static_cast<size_t>(k)].kind != sched_model::Insn::Kind::kInsn) break;
        if (info.writes[static_cast<size_t>(k)].contains(src_r)) {
          const RtlExpr& kp = block[static_cast<size_t>(k)].pn.pattern;
          int kb = -1;
          int64_t ko = 0, ks = 0;
          if (kp.IsSet() && kp.SetDest().IsHardReg() && !kp.SetDest().flags.integrated &&
              kp.SetDest().RegNo() == src_r && !kp.SetSrc().IsReg() &&
              !(ExtractStackBaseDispMem(kp.SetSrc(), &kb, &ko, &ks) && kb == expected_base &&
                (frame_slots.caller_save_offsets.contains(ko) ||
                 ResolveProvenBigEndianSpillOffset(ko, ks, frame_slots.proven_reload_spill_offsets,
                                                   target_64bit)
                     .has_value()))) {
            owner = k;
          }
          break;
        }
      }
    }
    int anchor = owner;
    if (auto it = first_input_reload_for_cons.find(owner);
        it != first_input_reload_for_cons.end()) {
      anchor = it->second;
    }
    for (int u = body_lo; u < st; ++u) {
      if (paired_uses->contains(u)) continue;
      const RtlExpr& up = block[static_cast<size_t>(u)].pn.pattern;
      int ubase = -1;
      int64_t uoff = 0, usz = 0;
      if (up.op == RtlOp::kUse && up.children.size() == 1 &&
          ExtractStackBaseDispMem(up.children[0], &ubase, &uoff, &usz) && ubase == expected_base &&
          uoff == *wide_off && usz > ssz) {
        MoveOrderElemBefore(preferred_order, u, anchor);
        add_adj(u, anchor);
        paired_uses->insert(u);
        break;
      }
    }
  }
}

// Matches a proven spill-slot output reload store `(set (mem:M [base+off]) (reg:M r))`
// (`reload1.c:6490, 6583` `emit_reload_insns`), covering full-width and big-endian
// subreg spill stores across GPRs (including `$30` when `!fp_needed`) and FPRs.
// Rejects stores carrying `REG_DEAD` overlapping `r`'s register span, since
// reload-emitted output spill stores never carry `REG_DEAD` on their reload reg.
bool MatchProvenOutputSpillStore(const sched_model::Insn& insn, int expected_base,
                                 const PostReloadFrameSlotClassification& frame_slots,
                                 const sched_model::MachineModel& mm, bool fp_needed,
                                 int* out_src_r, int64_t* out_off, int64_t* out_sz,
                                 int64_t* out_wide_off = nullptr) {
  if (insn.kind != sched_model::Insn::Kind::kInsn) {
    return false;
  }
  const RtlExpr& sp = insn.pn.pattern;
  int base = -1;
  int64_t off = 0, sz = 0;
  if (!sp.IsSet() || !sp.SetSrc().IsHardReg() || sp.SetSrc().flags.integrated ||
      sp.SetDest().flags.in_struct || sp.SetDest().flags.volatil || sp.SetDest().flags.unchanging ||
      !ExtractStackBaseDispMem(sp.SetDest(), &base, &off, &sz) || base != expected_base ||
      frame_slots.caller_save_offsets.contains(off)) {
    return false;
  }
  const std::optional<int64_t> wide_off = ResolveProvenBigEndianSpillOffset(
      off, sz, frame_slots.proven_reload_spill_offsets, mm.Target64Bit());
  if (!wide_off.has_value() || frame_slots.caller_save_offsets.contains(*wide_off)) {
    return false;
  }
  const int src_r = sp.SetSrc().RegNo();
  const bool valid_src = (src_r >= 2 && src_r <= 25) || (src_r == kMipsFpRegno && !fp_needed) ||
                         (src_r >= kMipsFirstFpr && src_r <= kMipsLastFpr);
  if (!valid_src || HasRegDeadCoveringSpan(insn.pn, src_r, sp.SetSrc().mode, mm)) {
    return false;
  }
  *out_src_r = src_r;
  *out_off = off;
  *out_sz = sz;
  if (out_wide_off != nullptr) {
    *out_wide_off = *wide_off;
  }
  return true;
}

// Finds the defining producer `prod < st` of a proven output reload spill store
// `st` (`reload1.c:6490, 6583`), including single-`SET` producers, multi-`SET`
// `PARALLEL` producers, secondary `HI`/`LO` (`64`/`65`) output-reload moves, and
// same-slot spilled self-copies. Checks full multi-word register span and byte-width
// coverage so narrow sub-word defs or intervening high-word writes never mis-pair.
int FindProvenOutputSpillProducer(absl::Span<const sched_model::Insn> block,
                                  const PostReloadBlockSchedInfo& info,
                                  const PostReloadFrameSlotClassification& frame_slots, int st,
                                  int body_lo, int expected_base,
                                  const sched_model::MachineModel& mm, int src_r, int64_t off,
                                  int64_t sz, int64_t wide_off) {
  const bool gp64 = mm.Target64Bit();
  const bool fp64 = mm.TargetFloat64();
  const RtlMachineMode src_mode = block[static_cast<size_t>(st)].pn.pattern.SetSrc().mode;
  absl::btree_set<int> src_words;
  InsertRegSpan(src_r, src_mode, gp64, fp64, &src_words);
  auto overlaps_src = [&](const absl::btree_set<int>& regs) {
    for (int w : src_words) {
      if (regs.contains(w)) return true;
    }
    return false;
  };
  auto matches_output_set = [&](const RtlExpr& s) {
    if (!s.IsSet() || !s.SetDest().IsHardReg() || s.SetDest().flags.integrated ||
        StackSlotModeByteSize(s.SetDest().mode) < sz) {
      return false;
    }
    absl::btree_set<int> dst_words;
    InsertRegSpan(s.SetDest().RegNo(), s.SetDest().mode, gp64, fp64, &dst_words);
    for (int w : src_words) {
      if (!dst_words.contains(w)) {
        return false;
      }
    }
    if (s.SetSrc().IsReg()) {
      const bool is_md_output_reload =
          s.SetSrc().IsHardReg() &&
          (s.SetSrc().RegNo() == kMipsHiRegno || s.SetSrc().RegNo() == kMipsLoRegno);
      if (!is_md_output_reload) {
        return false;
      }
    }
    int kbase = -1;
    int64_t koff = 0, ksz = 0;
    return !(
        ExtractStackBaseDispMem(s.SetSrc(), &kbase, &koff, &ksz) && kbase == expected_base &&
        !(koff == off && ksz == sz) &&
        ResolveProvenBigEndianSpillOffset(koff, ksz, frame_slots.proven_reload_spill_offsets, gp64)
            .has_value());
  };
  for (int k = st - 1; k >= body_lo; --k) {
    if (block[static_cast<size_t>(k)].kind != sched_model::Insn::Kind::kInsn) {
      break;
    }
    if (overlaps_src(info.writes[static_cast<size_t>(k)])) {
      const RtlExpr& pp = block[static_cast<size_t>(k)].pn.pattern;
      if (matches_output_set(pp)) {
        return k;
      }
      if (pp.IsParallel()) {
        for (const RtlExpr& ch : pp.children) {
          if (matches_output_set(ch)) {
            return k;
          }
        }
      }
      break;
    }
    if (overlaps_src(info.reads[static_cast<size_t>(k)])) {
      // Mirrors `reload1.c:5276-5356, 6490, 6583`: a consumer immediately
      // inheriting `src_r` after a proven reload output spill store only
      // reads `src_r`, so `sched2` has no hazard with the spill store and can
      // hoist the consumer ahead of `st`. Only stop scanning if `k` also
      // touches the same spill slot `[expected_base + wide_off]`.
      bool touches_same_slot = false;
      block[static_cast<size_t>(k)].pn.pattern.Visit([&](const RtlExpr& n) {
        int mb = -1;
        int64_t moff = 0, msz = 0;
        if (!touches_same_slot && ExtractStackBaseDispMem(n, &mb, &moff, &msz) &&
            mb == expected_base &&
            ResolveProvenBigEndianSpillOffset(moff, msz, frame_slots.proven_reload_spill_offsets,
                                              gp64) == wide_off) {
          touches_same_slot = true;
        }
      });
      if (touches_same_slot) {
        break;
      }
    }
  }
  return -1;
}

template <typename AddAdjFn>
void CollectProvenOutputSpillPreferences(absl::Span<const sched_model::Insn> block,
                                         const PostReloadBlockSchedInfo& info,
                                         const PostReloadFrameSlotClassification& frame_slots,
                                         int body_lo, int body_hi, int expected_base,
                                         const sched_model::MachineModel& mm,
                                         std::vector<int>* preferred_order,
                                         const AddAdjFn& add_adj) {
  // 3. Proven spill-slot output reload stores (`reload1.c:6490, 6583`).
  //    Pass `add_adj(prod, st)` for BOTH split (`prod + 1 < st`) and already-
  //    adjacent (`prod + 1 == st`) output spill pairs so `InvertBlockOrder`
  //    never slips an independent insn between `prod` and `st` (violating
  //    `PreservesPostReloadOrderSafety`'s `IsAdjacentReloadContiguityPair`).
  for (int st = body_lo + 1; st < body_hi; ++st) {
    int src_r = -1;
    int64_t off = 0, sz = 0, wide_off = 0;
    if (!MatchProvenOutputSpillStore(block[static_cast<size_t>(st)], expected_base, frame_slots, mm,
                                     info.fp_needed, &src_r, &off, &sz, &wide_off)) {
      continue;
    }
    const int prod = FindProvenOutputSpillProducer(block, info, frame_slots, st, body_lo,
                                                   expected_base, mm, src_r, off, sz, wide_off);
    if (prod < 0) {
      continue;
    }
    add_adj(prod, st);
    if (prod + 1 < st) {
      bool st_blocked = false;
      for (int k = prod + 1; k < st; ++k) {
        if (info.reach[static_cast<size_t>(k)][static_cast<size_t>(st)]) {
          st_blocked = true;
          break;
        }
      }
      if (!st_blocked) {
        MoveOrderElemAfter(preferred_order, st, prod);
      } else {
        bool prod_blocked = false;
        for (int k = prod + 1; k < st; ++k) {
          if (info.reach[static_cast<size_t>(prod)][static_cast<size_t>(k)]) {
            prod_blocked = true;
            break;
          }
        }
        if (!prod_blocked) {
          MoveOrderElemBefore(preferred_order, prod, st);
        }
      }
    }
  }
}

// 2. Cross-bank FPR->GPR output reloads (`reload1.c:6490, 6583`).
template <typename AddAdjFn>
void CollectFprToGprOutputReloadPreferences(absl::Span<const sched_model::Insn> block,
                                            const PostReloadBlockSchedInfo& info,
                                            const absl::btree_set<int>& hoisted_prol,
                                            const sched_model::MachineModel& mm, int body_lo,
                                            int body_hi, std::vector<int>* preferred_order,
                                            const AddAdjFn& add_adj) {
  for (int mv = body_lo + 1; mv < body_hi; ++mv) {
    if (block[static_cast<size_t>(mv)].kind != sched_model::Insn::Kind::kInsn) {
      continue;
    }
    const RtlExpr& mp = block[static_cast<size_t>(mv)].pn.pattern;
    if (!mp.IsSet() || !mp.SetDest().IsHardReg() || mp.SetDest().flags.integrated ||
        !mp.SetSrc().IsHardReg() || mp.SetSrc().flags.integrated ||
        mp.SetDest().mode != mp.SetSrc().mode ||
        (mp.SetDest().mode != RtlMachineMode::kSf && mp.SetDest().mode != RtlMachineMode::kDf)) {
      continue;
    }
    const int dst_gpr = mp.SetDest().RegNo();
    const int fpr = mp.SetSrc().RegNo();
    const bool valid_dst_gpr =
        (dst_gpr >= 2 && dst_gpr <= 25) || (dst_gpr == kMipsFpRegno && !info.fp_needed);
    if (!valid_dst_gpr || fpr < kMipsFirstFpr || fpr > kMipsLastFpr ||
        HasRegDeadCoveringSpan(block[static_cast<size_t>(mv)].pn, fpr, mp.SetSrc().mode, mm) ||
        !IsHardRegSpanDeadAfter(info, block, mv, fpr, mp.SetSrc().mode, mm)) {
      continue;
    }
    int prod = -1;
    for (int k = mv - 1; k >= body_lo; --k) {
      if (block[static_cast<size_t>(k)].kind != sched_model::Insn::Kind::kInsn) {
        break;
      }
      if (info.writes[static_cast<size_t>(k)].contains(fpr)) {
        const RtlExpr& pp = block[static_cast<size_t>(k)].pn.pattern;
        if (pp.IsSet() && pp.SetDest().IsHardReg() && !pp.SetDest().flags.integrated &&
            pp.SetDest().RegNo() == fpr && pp.SetDest().mode == mp.SetSrc().mode &&
            !pp.SetSrc().IsReg() && pp.SetSrc().op != RtlOp::kMem &&
            pp.SetSrc().op != RtlOp::kConstDouble) {
          prod = k;
        }
        break;
      }
    }
    if (prod < 0) {
      continue;
    }
    add_adj(prod, mv);
    if (prod + 1 == mv) {
      continue;
    }
    bool mv_blocked_by_body = false;
    for (int k = prod + 1; k < mv; ++k) {
      if (!hoisted_prol.contains(k) &&
          info.reach[static_cast<size_t>(k)][static_cast<size_t>(mv)]) {
        mv_blocked_by_body = true;
        break;
      }
    }
    if (!mv_blocked_by_body) {
      MoveOrderElemAfter(preferred_order, mv, prod);
    } else {
      bool prod_blocked_by_body = false;
      for (int k = prod + 1; k < mv; ++k) {
        if (!hoisted_prol.contains(k) &&
            info.reach[static_cast<size_t>(prod)][static_cast<size_t>(k)]) {
          prod_blocked_by_body = true;
          break;
        }
      }
      if (!prod_blocked_by_body) {
        MoveOrderElemBefore(preferred_order, prod, mv);
      }
    }
  }
}

// Collects GCC 2.7.2 `reload1.c:6475-6493, 6583, 6631` (`emit_reload_insns`) and
// `config/mips/mips.md:842, 959, 986, 1285, 1335` output/input reload soft
// adjacency pairs and canonical pre-`sched2` preference moves for `block`.
// Mirrors `reload1.c:5276-5356, 5641-6130` (`choose_reload_regs` reload
// inheritance): when a proven spill-slot input reload `(set rel_r [sp+off])`
// is inherited by a subsequent consumer in the same block before `rel_r` dies
// (or before an in-place RMW + writeback to the same spill slot kills `rel_r`),
// `reload` still emitted the load immediately before its first consumer `cons`.
bool IsInheritedSpillReloadDeadAfterChain(const PostReloadBlockSchedInfo& info,
                                          absl::Span<const sched_model::Insn> block, int cons,
                                          int body_hi, int rel_r, RtlMachineMode rel_mode,
                                          const absl::btree_set<int>& rel_words, int expected_base,
                                          int64_t proven_wide_off,
                                          const PostReloadFrameSlotClassification& frame_slots,
                                          const sched_model::MachineModel& mm) {
  auto has_same_slot_writeback = [&](int rmw_idx) -> bool {
    for (int w = rmw_idx + 1; w < body_hi; ++w) {
      if (block[static_cast<size_t>(w)].kind == sched_model::Insn::Kind::kCall ||
          block[static_cast<size_t>(w)].kind == sched_model::Insn::Kind::kJump) {
        return false;
      }
      const RtlExpr& np = block[static_cast<size_t>(w)].pn.pattern;
      int wbase = -1;
      int64_t woff = 0, wsz = 0;
      if (np.IsSet() && np.SetSrc().IsHardReg() && np.SetSrc().RegNo() == rel_r &&
          np.SetSrc().mode == rel_mode &&
          ExtractStackBaseDispMem(np.SetDest(), &wbase, &woff, &wsz) && wbase == expected_base &&
          ResolveProvenBigEndianSpillOffset(woff, wsz, frame_slots.proven_reload_spill_offsets,
                                            mm.Target64Bit()) == proven_wide_off &&
          IsHardRegSpanDeadAfter(info, block, w, rel_r, rel_mode, mm)) {
        return true;
      }
      if (!SetsAreDisjoint(info.writes[static_cast<size_t>(w)], rel_words)) {
        return false;
      }
    }
    return false;
  };
  const bool cons_writes = !SetsAreDisjoint(info.writes[static_cast<size_t>(cons)], rel_words);
  if (cons_writes) {
    return has_same_slot_writeback(cons);
  }
  for (int k = cons + 1; k < body_hi; ++k) {
    if (block[static_cast<size_t>(k)].kind == sched_model::Insn::Kind::kCall ||
        block[static_cast<size_t>(k)].kind == sched_model::Insn::Kind::kJump) {
      return false;
    }
    const bool reads = !SetsAreDisjoint(info.reads[static_cast<size_t>(k)], rel_words);
    const bool writes = !SetsAreDisjoint(info.writes[static_cast<size_t>(k)], rel_words);
    if (reads) {
      if (!writes && IsHardRegSpanDeadAfter(info, block, k, rel_r, rel_mode, mm)) {
        return true;
      }
      if (writes) {
        return has_same_slot_writeback(k);
      }
    } else if (writes) {
      return false;
    }
  }
  return false;
}

// Returns true when `cons` is a valid first consumer for a proven spill-slot
// input reload `(set rel_r [base+proven_wide_off])`. If `rel_r` does not die at
// `cons` (`!dead_after`), requires an inherited reload chain ending in a dying
// read or same-slot RMW writeback. If `cons` overwrites `rel_r` and its result
// feeds a proven spill-slot store, requires that writeback to target the same
// spill slot (`proven_wide_off`), while still permitting reunion when `cons`
// overwrites `rel_r` as a non-spilled register or call-argument destination.
bool IsValidProvenSpillInputReloadConsumer(const PostReloadBlockSchedInfo& info,
                                           absl::Span<const sched_model::Insn> block, int cons,
                                           int body_hi, int rel_r, RtlMachineMode rel_mode,
                                           const absl::btree_set<int>& rel_words, int expected_base,
                                           int64_t proven_wide_off,
                                           const PostReloadFrameSlotClassification& frame_slots,
                                           const sched_model::MachineModel& mm) {
  if (!IsHardRegSpanDeadAfter(info, block, cons, rel_r, rel_mode, mm)) {
    return IsInheritedSpillReloadDeadAfterChain(info, block, cons, body_hi, rel_r, rel_mode,
                                                rel_words, expected_base, proven_wide_off,
                                                frame_slots, mm);
  }
  if (!SetsAreDisjoint(info.writes[static_cast<size_t>(cons)], rel_words)) {
    for (int w = cons + 1; w < body_hi; ++w) {
      if (block[static_cast<size_t>(w)].kind == sched_model::Insn::Kind::kCall ||
          block[static_cast<size_t>(w)].kind == sched_model::Insn::Kind::kJump) {
        break;
      }
      if (!SetsAreDisjoint(info.reads[static_cast<size_t>(w)], rel_words)) {
        const RtlExpr& np = block[static_cast<size_t>(w)].pn.pattern;
        int wbase = -1;
        int64_t woff = 0, wsz = 0;
        if (np.IsSet() && np.SetSrc().IsHardReg() && np.SetSrc().RegNo() == rel_r &&
            np.SetSrc().mode == rel_mode &&
            ExtractStackBaseDispMem(np.SetDest(), &wbase, &woff, &wsz) && wbase == expected_base &&
            ResolveProvenBigEndianSpillOffset(woff, wsz, frame_slots.proven_reload_spill_offsets,
                                              mm.Target64Bit())
                .has_value()) {
          return IsInheritedSpillReloadDeadAfterChain(info, block, cons, body_hi, rel_r, rel_mode,
                                                      rel_words, expected_base, proven_wide_off,
                                                      frame_slots, mm);
        }
        break;
      }
      if (!SetsAreDisjoint(info.writes[static_cast<size_t>(w)], rel_words)) {
        break;
      }
    }
  }
  return true;
}

void CollectPostReloadReloadPreferences(
    absl::Span<const sched_model::Insn> block, const PostReloadBlockSchedInfo& info,
    const PostReloadFrameSlotClassification& frame_slots, const absl::btree_set<int>& hoisted_prol,
    const sched_model::MachineModel& mm, bool include_sibling_swaps,
    std::vector<int>* preferred_order, std::vector<sched_model::AdjacentPair>* preferred_adjacent) {
  const int body_lo = info.bounds.prologue_end;
  const int body_hi = info.bounds.epilogue_begin;
  const int expected_base = info.fp_needed ? kMipsFpRegno : kMipsSpRegno;
  absl::btree_set<int> used_in_adj_first;
  absl::btree_set<int> used_in_adj_second;
  auto add_adj = [&](int a, int b) {
    if (a < 0 || b < 0 || a >= info.n || b >= info.n || a == b) {
      return;
    }
    if (!used_in_adj_first.contains(a) && !used_in_adj_second.contains(b)) {
      used_in_adj_first.insert(a);
      used_in_adj_second.insert(b);
      preferred_adjacent->push_back(sched_model::AdjacentPair{.first = a, .second = b});
    }
  };

  // 1. MD (`hi`/`lo`) output reloads (`reload1.c:6490, 6583`, `mips.md:842, 959, 986, 1285, 1335`).
  for (int i = body_lo; i < body_hi; ++i) {
    const RtlExpr& p0 = block[static_cast<size_t>(i)].pn.pattern;
    if (p0.op != RtlOp::kParallel || p0.children.empty() || !p0.children[0].IsSet() ||
        !p0.children[0].SetDest().IsHardReg()) {
      continue;
    }
    const int md_r = p0.children[0].SetDest().RegNo();
    const RtlMachineMode md_mode = p0.children[0].SetDest().mode;
    const RtlOp src_op = p0.children[0].SetSrc().op;
    // 1a. 64-bit `mulsidi3_internal` / `umulsidi3_internal` + optional secondary DI spill store.
    if (md_r == kMipsHiRegno && md_mode == RtlMachineMode::kDi && src_op == RtlOp::kMult) {
      int s1 = -1;
      for (int k = i + 1; k < body_hi; ++k) {
        if (block[static_cast<size_t>(k)].kind != sched_model::Insn::Kind::kInsn) {
          break;
        }
        const RtlExpr& kp = block[static_cast<size_t>(k)].pn.pattern;
        if (kp.IsSet() && kp.SetDest().IsHardReg() && !kp.SetDest().flags.integrated &&
            kp.SetDest().mode == RtlMachineMode::kDi && kp.SetSrc().IsHardReg() &&
            kp.SetSrc().mode == RtlMachineMode::kDi && kp.SetSrc().RegNo() == kMipsHiRegno) {
          s1 = k;
          break;
        }
        if (info.writes[static_cast<size_t>(k)].contains(64) ||
            info.writes[static_cast<size_t>(k)].contains(65)) {
          break;
        }
      }
      if (s1 > i) {
        const int dst_gpr = block[static_cast<size_t>(s1)].pn.pattern.SetDest().RegNo();
        int s2 = -1;
        for (int k = s1 + 1; k < body_hi; ++k) {
          if (block[static_cast<size_t>(k)].kind != sched_model::Insn::Kind::kInsn) {
            break;
          }
          const RtlExpr& kp = block[static_cast<size_t>(k)].pn.pattern;
          int base = -1;
          int64_t off = 0, sz = 0;
          if (kp.IsSet() && kp.SetSrc().IsHardReg() && kp.SetSrc().mode == RtlMachineMode::kDi &&
              kp.SetSrc().RegNo() == dst_gpr &&
              !HasRegDeadCoveringSpan(block[static_cast<size_t>(k)].pn, dst_gpr,
                                      RtlMachineMode::kDi, mm) &&
              ExtractStackBaseDispMem(kp.SetDest(), &base, &off, &sz) && base == expected_base &&
              !kp.SetDest().flags.in_struct &&
              (frame_slots.min_prologue_save_off <= 0 || off < frame_slots.min_prologue_save_off) &&
              !frame_slots.caller_save_offsets.contains(off)) {
            s2 = k;
            break;
          }
          if (info.writes[static_cast<size_t>(k)].contains(dst_gpr) ||
              info.writes[static_cast<size_t>(k)].contains(dst_gpr + 1)) {
            break;
          }
        }
        if (s2 > s1) {
          // Hoist independent non-`/u` loads scheduled between `mult:DI` and `s1` ahead of
          // `mult:DI` so `s2` can re-adjoin after `s1` without crossing an anti-dependent load.
          for (int k = i + 1; k < s1; ++k) {
            const RtlExpr& kp = block[static_cast<size_t>(k)].pn.pattern;
            if (kp.IsSet() && kp.SetSrc().op == RtlOp::kMem && !kp.SetSrc().flags.unchanging &&
                !info.reach[static_cast<size_t>(i)][static_cast<size_t>(k)]) {
              MoveOrderElemBefore(preferred_order, k, i);
            }
          }
        }
        add_adj(i, s1);
        MoveOrderElemAfter(preferred_order, s1, i);
        if (s2 > s1) {
          add_adj(s1, s2);
          MoveOrderElemAfter(preferred_order, s2, s1);
        }
      }
      continue;
    }
    // 1b. 32-bit `mulsi3_internal` / `smulsi3_highpart` / `divmodsi4` / `udivmodsi4`.
    const bool is_32_md =
        md_mode == RtlMachineMode::kSi &&
        ((md_r == 64 &&
          (src_op == RtlOp::kTruncate || src_op == RtlOp::kMod || src_op == RtlOp::kUmod)) ||
         (md_r == 65 &&
          (src_op == RtlOp::kMult || src_op == RtlOp::kDiv || src_op == RtlOp::kUdiv)));
    if (is_32_md) {
      int mv = -1;
      for (int k = i + 1; k < body_hi; ++k) {
        if (block[static_cast<size_t>(k)].kind != sched_model::Insn::Kind::kInsn) {
          break;
        }
        const RtlExpr& kp = block[static_cast<size_t>(k)].pn.pattern;
        if (kp.IsSet() && kp.SetDest().IsHardReg() && !kp.SetDest().flags.integrated &&
            kp.SetDest().mode == RtlMachineMode::kSi && kp.SetSrc().IsHardReg() &&
            kp.SetSrc().mode == RtlMachineMode::kSi && kp.SetSrc().RegNo() == md_r) {
          mv = k;
          break;
        }
        if (info.writes[static_cast<size_t>(k)].contains(md_r)) {
          break;
        }
      }
      if (mv > i) {
        const int dst_gpr = block[static_cast<size_t>(mv)].pn.pattern.SetDest().RegNo();
        // If a later consumer of `dst_gpr` carries `(REG_DEAD md_r)`, `mv` is an input reload
        // of an `md_r`-allocated pseudo rather than an output reload (`reload1.c:6481`).
        bool consumer_kills_md = false;
        for (int k = mv + 1; k < body_hi; ++k) {
          if (info.reads[static_cast<size_t>(k)].contains(dst_gpr)) {
            if (HasRegDeadCoveringSpan(block[static_cast<size_t>(k)].pn, md_r, RtlMachineMode::kSi,
                                       mm)) {
              consumer_kills_md = true;
            }
            break;
          }
          if (info.writes[static_cast<size_t>(k)].contains(dst_gpr)) {
            break;
          }
        }
        if (!consumer_kills_md) {
          add_adj(i, mv);
          MoveOrderElemAfter(preferred_order, mv, i);
        }
      }
    }
  }

  CollectFprToGprOutputReloadPreferences(block, info, hoisted_prol, mm, body_lo, body_hi,
                                         preferred_order, add_adj);

  CollectProvenOutputSpillPreferences(block, info, frame_slots, body_lo, body_hi, expected_base, mm,
                                      preferred_order, add_adj);

  // 4. Input reloads feeding a unique consumer & operand-preorder canonicalization
  //    (`reload1.c:6475-6482`).
  absl::btree_set<int> block_proven_gpr_spills;
  for (int i = body_lo; i < body_hi; ++i) {
    if (block[static_cast<size_t>(i)].kind != sched_model::Insn::Kind::kInsn) continue;
    const RtlExpr& p = block[static_cast<size_t>(i)].pn.pattern;
    int b_base = -1;
    int64_t b_off = 0, b_sz = 0;
    if (p.IsSet() && p.SetDest().IsHardReg() && !p.SetDest().flags.integrated &&
        p.SetDest().RegNo() >= 2 && p.SetDest().RegNo() <= 25 &&
        ExtractStackBaseDispMem(p.SetSrc(), &b_base, &b_off, &b_sz) && b_base == expected_base &&
        !p.SetSrc().flags.in_struct && !p.SetSrc().flags.unchanging &&
        !frame_slots.caller_save_offsets.contains(b_off) &&
        ResolveProvenBigEndianSpillOffset(b_off, b_sz, frame_slots.proven_reload_spill_offsets,
                                          mm.Target64Bit())
            .has_value()) {
      block_proven_gpr_spills.insert(p.SetDest().RegNo());
    }
  }
  struct InputReloadItem {
    int idx = -1;
    int reg = -1;
    bool is_output_sharing_cd = false;
    bool is_adjacent_caller_mtc1 = false;
    int preorder_ord = std::numeric_limits<int>::max();
  };
  absl::btree_map<int, std::vector<InputReloadItem>> input_groups;
  for (int i = body_lo; i < body_hi; ++i) {
    if (block[static_cast<size_t>(i)].kind != sched_model::Insn::Kind::kInsn ||
        HasEquivOrEqualNote(block[static_cast<size_t>(i)].pn)) {
      continue;
    }
    const RtlExpr& pat = block[static_cast<size_t>(i)].pn.pattern;
    if (!pat.IsSet() || !pat.SetDest().IsHardReg() || pat.SetDest().flags.integrated) {
      continue;
    }
    const int rel_r = pat.SetDest().RegNo();
    const RtlMachineMode rel_mode = pat.SetDest().mode;
    if (rel_r < 2 || rel_r >= kMipsHiRegno) {
      continue;
    }
    int base = -1;
    int64_t off = 0, sz = 0;
    const bool is_sp_load = ExtractStackBaseDispMem(pat.SetSrc(), &base, &off, &sz) &&
                            base == expected_base && !pat.SetSrc().flags.in_struct &&
                            !pat.SetSrc().flags.unchanging;
    const std::optional<int64_t> proven_wide_off =
        (is_sp_load && !frame_slots.caller_save_offsets.contains(off))
            ? ResolveProvenBigEndianSpillOffset(off, sz, frame_slots.proven_reload_spill_offsets,
                                                mm.Target64Bit())
            : std::nullopt;
    const bool is_proven_spill_load = proven_wide_off.has_value();
    const bool is_plain_stack_reload =
        is_sp_load && !is_proven_spill_load && mm.CallUsed(rel_r) &&
        (frame_slots.min_prologue_save_off <= 0 || off < frame_slots.min_prologue_save_off) &&
        !frame_slots.caller_save_offsets.contains(off);
    // Mirrors `reload1.c:1968-1988, 5641` (`reg_equiv_mem` -> `MEM`,
    // `emit_reload_insns`): a spilled incoming stack-argument `reg_equiv_mem`
    // input reload has `off >= min_prologue_save_off` and is paired with an
    // exact `(REG_DEAD (mem:M (+ sp off)))` note on its unique consumer.
    const bool is_incoming_mem_dead_reload_cand = is_sp_load && !is_proven_spill_load &&
                                                  !is_plain_stack_reload && mm.CallUsed(rel_r) &&
                                                  !frame_slots.caller_save_offsets.contains(off);
    // Mirrors `reload1.c:1611-1890, 3606-3712, 5641-6130`: any `FP_REGS`
    // register (`32..63`, including spilled callee-saved FPRs) can serve as a
    // cross-bank GPR->FPR (`mtc1`) or `const_double` input reload register.
    const bool is_gpr_to_fpr_shape =
        rel_r >= kMipsFirstFpr && rel_r <= kMipsLastFpr &&
        (rel_mode == RtlMachineMode::kSf || rel_mode == RtlMachineMode::kDf) &&
        pat.SetSrc().IsHardReg() && pat.SetSrc().mode == rel_mode &&
        ((pat.SetSrc().RegNo() >= 2 && pat.SetSrc().RegNo() <= 25) ||
         pat.SetSrc().RegNo() == kMipsFpRegno) &&
        !HasRegDeadCoveringSpan(block[static_cast<size_t>(i)].pn, pat.SetSrc().RegNo(),
                                pat.SetSrc().mode, mm);
    const bool is_cs_mtc1 =
        is_gpr_to_fpr_shape && ((pat.SetSrc().RegNo() >= kMipsFirstCalleeSavedGpr &&
                                 pat.SetSrc().RegNo() <= kMipsLastCalleeSavedGpr) ||
                                pat.SetSrc().RegNo() == kMipsFpRegno);
    const bool is_caller_mtc1 = is_gpr_to_fpr_shape && !is_cs_mtc1;
    const bool is_cd_load = rel_r >= kMipsFirstFpr && rel_r <= kMipsLastFpr &&
                            (rel_mode == RtlMachineMode::kSf || rel_mode == RtlMachineMode::kDf) &&
                            pat.SetSrc().op == RtlOp::kConstDouble;
    // Mirrors `reload1.c:517-524, 5641-6130`: rematerialized `const_int`
    // input reload into a proven GPR spill register (no notes on def or death).
    const bool is_ci_spill_load = rel_r >= 2 && rel_r <= 25 &&
                                  pat.SetSrc().op == RtlOp::kConstInt &&
                                  block[static_cast<size_t>(i)].pn.reg_notes.empty() &&
                                  block_proven_gpr_spills.contains(rel_r);
    // Mirrors `reload1.c:5276-5356, 5733-5751` (`choose_reload_regs` /
    // `find_equiv_reg`) + `sched.c`: a reload-inherited GPR-to-GPR input copy
    // `(set (reg:M rel_r) (reg:M src_r))` emitted after a spill store
    // `(set (mem:M [sp+off]) (reg:M src_r))` can be hoisted by `sched2` ahead
    // of that spill store because neither instruction modifies `src_r`.
    int inherited_copy_store_idx = -1;
    if (!is_proven_spill_load && !is_plain_stack_reload && !is_cs_mtc1 && !is_caller_mtc1 &&
        !is_cd_load && !is_ci_spill_load && mm.CallUsed(rel_r) && rel_r >= 2 && rel_r <= 25 &&
        pat.SetSrc().IsHardReg() && !pat.SetSrc().flags.integrated &&
        pat.SetSrc().mode == rel_mode && pat.SetSrc().RegNo() >= 2 && pat.SetSrc().RegNo() <= 25 &&
        pat.SetSrc().RegNo() != rel_r) {
      const int src_r = pat.SetSrc().RegNo();
      for (int st = i + 1; st < body_hi; ++st) {
        if (block[static_cast<size_t>(st)].kind == sched_model::Insn::Kind::kCall ||
            block[static_cast<size_t>(st)].kind == sched_model::Insn::Kind::kJump) {
          break;
        }
        const RtlExpr& stp = block[static_cast<size_t>(st)].pn.pattern;
        int sbase = -1;
        int64_t soff = 0, ssz = 0;
        if (stp.IsSet() && stp.SetSrc().IsHardReg() && stp.SetSrc().RegNo() == src_r &&
            stp.SetSrc().mode == rel_mode && !stp.SetDest().flags.in_struct &&
            ExtractStackBaseDispMem(stp.SetDest(), &sbase, &soff, &ssz) && sbase == expected_base &&
            (frame_slots.proven_reload_spill_offsets.contains(soff) ||
             ((frame_slots.min_prologue_save_off <= 0 ||
               soff < frame_slots.min_prologue_save_off) &&
              !frame_slots.caller_save_offsets.contains(soff)))) {
          inherited_copy_store_idx = st;
          break;
        }
        if (info.writes[static_cast<size_t>(st)].contains(src_r)) {
          break;
        }
      }
    }
    const bool is_inherited_copy_reload = (inherited_copy_store_idx > i);
    if (!is_proven_spill_load && !is_plain_stack_reload && !is_incoming_mem_dead_reload_cand &&
        !is_cs_mtc1 && !is_caller_mtc1 && !is_cd_load && !is_ci_spill_load &&
        !is_inherited_copy_reload) {
      continue;
    }

    absl::btree_set<int> rel_words;
    const int nr = std::max(1, mm.HardRegNRegs(rel_r, rel_mode));
    for (int w = 0; w < nr; ++w) {
      rel_words.insert(rel_r + w);
    }
    int cons = -1;
    for (int k = i + 1; k < info.n; ++k) {
      if (block[static_cast<size_t>(k)].kind == sched_model::Insn::Kind::kCall) {
        break;
      }
      if (!SetsAreDisjoint(info.reads[static_cast<size_t>(k)], rel_words)) {
        cons = k;
        break;
      }
      if (!SetsAreDisjoint(info.writes[static_cast<size_t>(k)], rel_words) ||
          block[static_cast<size_t>(k)].kind == sched_model::Insn::Kind::kJump) {
        break;
      }
    }
    if (cons < 0) {
      continue;
    }
    const bool cons_is_jump =
        (block[static_cast<size_t>(cons)].kind == sched_model::Insn::Kind::kJump);
    if (cons >= body_hi && (!cons_is_jump || cons != body_hi)) {
      continue;
    }
    const RtlExpr& cpat = block[static_cast<size_t>(cons)].pn.pattern;
    if (cpat.op == RtlOp::kUse || cpat.op == RtlOp::kClobber) {
      continue;
    }
    if (cons_is_jump && (is_cs_mtc1 || is_caller_mtc1 || is_cd_load || is_ci_spill_load)) {
      continue;
    }
    const bool dead_after = IsHardRegSpanDeadAfter(info, block, cons, rel_r, rel_mode, mm);
    const bool cons_has_dead =
        HasRegDeadCoveringSpan(block[static_cast<size_t>(cons)].pn, rel_r, rel_mode, mm);
    const bool cons_writes_rel =
        !SetsAreDisjoint(info.writes[static_cast<size_t>(cons)], rel_words);
    if (is_proven_spill_load && !IsValidProvenSpillInputReloadConsumer(
                                    info, block, cons, body_hi, rel_r, rel_mode, rel_words,
                                    expected_base, *proven_wide_off, frame_slots, mm)) {
      continue;
    }
    if (is_plain_stack_reload && (!dead_after || !cons_has_dead)) {
      continue;
    }
    if (is_incoming_mem_dead_reload_cand) {
      bool cons_has_src_mem_dead = false;
      for (const RtlRegNote& note : block[static_cast<size_t>(cons)].pn.reg_notes) {
        if (note.kind == RtlMachineMode::kRegDead && note.datum == pat.SetSrc()) {
          cons_has_src_mem_dead = true;
          break;
        }
      }
      // Mirrors `flow.c:2506-2515` vs `reload1.c:1917-1929, 5641-6150`: a
      // loop-live spilled `reg_equiv_mem` incoming stack-argument reload has no
      // `REG_NOTES` on the load and no `REG_DEAD` (neither hard-reg nor `MEM`)
      // on its dying non-overwriting consumer.
      const bool no_note_dead_incoming_reload =
          block[static_cast<size_t>(i)].pn.reg_notes.empty() && !cons_has_dead && !cons_writes_rel;
      if (!dead_after || (!cons_has_src_mem_dead && !no_note_dead_incoming_reload)) {
        continue;
      }
    }
    if ((is_cs_mtc1 || is_caller_mtc1 || is_cd_load) && rel_r >= kMipsFirstCalleeSavedFpr &&
        (!dead_after ||
         (cpat.IsSet() && (cpat.SetSrc().IsReg() || cpat.SetSrc().op == RtlOp::kMem)))) {
      continue;
    }
    if (is_cs_mtc1 && !dead_after && (cons - i > 2)) {
      continue;
    }
    if (is_caller_mtc1 && (!dead_after && !cons_writes_rel)) {
      continue;
    }
    if (is_cd_load && !cons_writes_rel && !dead_after) {
      continue;
    }
    if (is_ci_spill_load && (!dead_after || cons_has_dead)) {
      continue;
    }
    if (is_inherited_copy_reload && (cons <= inherited_copy_store_idx || !dead_after)) {
      continue;
    }
    const int ord = FirstReadRegPreorderIndex(cpat, rel_words);
    input_groups[cons].push_back(InputReloadItem{
        .idx = i,
        .reg = rel_r,
        .is_output_sharing_cd = is_cd_load && cons_writes_rel,
        .is_adjacent_caller_mtc1 = is_caller_mtc1 && cons <= i + 1,
        .preorder_ord = (ord > 0) ? ord : std::numeric_limits<int>::max(),
    });
  }

  absl::btree_set<int> paired_uses;
  absl::btree_map<int, int> first_input_reload_for_cons;
  for (auto& [cons, group] : input_groups) {
    if (group.size() == 1 && group[0].is_adjacent_caller_mtc1) {
      continue;
    }
    if (include_sibling_swaps && group.size() >= 2) {
      std::stable_sort(group.begin(), group.end(),
                       [](const InputReloadItem& a, const InputReloadItem& b) {
                         if (a.is_output_sharing_cd != b.is_output_sharing_cd) {
                           return a.is_output_sharing_cd;
                         }
                         if (a.preorder_ord != b.preorder_ord) {
                           return a.preorder_ord < b.preorder_ord;
                         }
                         return a.idx < b.idx;
                       });
    }
    std::vector<int> movable;
    absl::btree_set<int> group_set;
    for (const InputReloadItem& item : group) {
      group_set.insert(item.idx);
    }
    for (const InputReloadItem& item : group) {
      bool blocked = false;
      for (int m = item.idx + 1; m < cons; ++m) {
        if (!group_set.contains(m) &&
            info.reach[static_cast<size_t>(item.idx)][static_cast<size_t>(m)]) {
          blocked = true;
          break;
        }
      }
      if (!blocked) {
        movable.push_back(item.idx);
      }
    }
    if (movable.empty()) {
      continue;
    }
    first_input_reload_for_cons[cons] = movable.front();
    for (size_t k = 0; k < movable.size(); ++k) {
      MoveOrderElemBefore(preferred_order, movable[k], cons);
      if (k + 1 < movable.size()) {
        add_adj(movable[k], movable[k + 1]);
      } else {
        add_adj(movable[k], cons);
      }
    }
    PairSubregSpillMemUsesBeforeInputReloads(block, movable, body_lo, body_hi, expected_base,
                                             frame_slots, mm.Target64Bit(), &paired_uses,
                                             preferred_order, add_adj);
  }
  PairSubregSpillMemUsesBeforeSubregStores(
      block, info, body_lo, body_hi, expected_base, frame_slots, mm.Target64Bit(),
      first_input_reload_for_cons, &paired_uses, preferred_order, add_adj);
}

bool IsSched2NoopSelfMoveInsn(const sched_model::Insn& insn);

enum class Sched2PrefRuleMask {
  kAll,
  kMidBlockNoops,
  kPrologueSaves,
  kCallerSaves,
  kReloads,
  kSchedHeuristics,
};

// Identifies `< 4`-byte by-value struct/union argument right-shifts emitted by
// `mips_expand_prologue` (`config/mips/mips.c:2968-2978, 4976-4992`) before
// `$sp` decrement that `sched2` interleaved after `$sp -= frame_size`. Because
// these shifts do not touch `$sp`, `sched2` can legally sink them into the body
// right before their `assign_parms` consumer (`ashift` + `REG_EQUIV (mem argp)`).
// Every hoisted candidate is forward-verified by `InvertBlockOrder`.
std::vector<std::pair<int, int>> CollectInterleavedPrologueStructShifts(
    absl::Span<const sched_model::Insn> block, int body_hi, int* out_leading_shift_end) {
  auto contains_argp_mem = [](const RtlExpr& expr) -> bool {
    bool found = false;
    expr.Visit([&](const RtlExpr& n) {
      if (!found && n.IsArgPointerReg()) {
        found = true;
      }
    });
    return found;
  };
  auto is_strict_struct_shift = [](const sched_model::Insn& insn, int* out_reg,
                                   int64_t* out_amt) -> bool {
    if (insn.kind != sched_model::Insn::Kind::kInsn || !HasOnlyFlowLivenessNotes(insn.pn)) {
      return false;
    }
    MipsPrologueArgSpec spec;
    // `MatchPrologueStructArgShift` already rejects `/v` (`REG_USERVAR_P`),
    // `/s`, `/i` (`mips.c:2973` emits bare `gen_rtx(REG, word_mode, r)`).
    if (!MatchPrologueStructArgShift(insn.pn.pattern, out_reg, &spec)) {
      return false;
    }
    *out_amt = insn.pn.pattern.SetSrc().children[1].int_val;
    return true;
  };
  auto has_small_struct_consumer = [&](int shift_idx, int regno, int64_t shift_amt) -> bool {
    for (int j = shift_idx + 1; j < body_hi; ++j) {
      const sched_model::Insn& cand = block[static_cast<size_t>(j)];
      if (cand.kind == sched_model::Insn::Kind::kCall ||
          cand.kind == sched_model::Insn::Kind::kJump) {
        break;
      }
      const RtlExpr& pat = cand.pn.pattern;
      // Witness (`function.c:assign_parms`): matching `(set (reg:SI r)
      // (ashift:SI (reg:SI r) (const_int shift_amt)))` with `REG_EQUIV (mem argp)`.
      if (pat.IsSet() && pat.SetDest().IsHardReg() && pat.SetDest().RegNo() == regno &&
          pat.SetSrc().op == RtlOp::kAshift && pat.SetSrc().children.size() == 2 &&
          pat.SetSrc().children[0].IsHardReg() && pat.SetSrc().children[0].RegNo() == regno &&
          pat.SetSrc().children[1].IsConstInt() && pat.SetSrc().children[1].int_val == shift_amt) {
        for (const RtlRegNote& note : cand.pn.reg_notes) {
          if (note.kind == RtlMachineMode::kRegEquiv && contains_argp_mem(note.datum)) {
            return true;
          }
        }
      }
      if (pat.IsSet() && pat.SetDest().IsHardReg() && pat.SetDest().RegNo() == regno) {
        break;
      }
    }
    return false;
  };

  int leading_end = 0;
  int last_leading_reg = kMipsFirstArgGpr - 1;
  while (leading_end < body_hi) {
    int r = -1;
    int64_t amt = 0;
    if (is_strict_struct_shift(block[static_cast<size_t>(leading_end)], &r, &amt) &&
        r > last_leading_reg) {
      last_leading_reg = r;
      ++leading_end;
      continue;
    }
    break;
  }
  *out_leading_shift_end = leading_end;

  absl::btree_set<int> touched_regs;
  for (int i = 0; i < leading_end; ++i) {
    block[static_cast<size_t>(i)].pn.pattern.Visit([&](const RtlExpr& n) {
      if (n.IsHardReg()) {
        touched_regs.insert(n.RegNo());
      }
    });
  }

  std::vector<std::pair<int, int>> interleaved;
  for (int i = leading_end; i < body_hi; ++i) {
    const sched_model::Insn& insn = block[static_cast<size_t>(i)];
    if (insn.kind == sched_model::Insn::Kind::kCall ||
        insn.kind == sched_model::Insn::Kind::kJump) {
      break;
    }
    int r = -1;
    int64_t amt = 0;
    if (is_strict_struct_shift(insn, &r, &amt) && !touched_regs.contains(r) &&
        r > last_leading_reg && has_small_struct_consumer(i, r, amt)) {
      interleaved.emplace_back(r, i);
      touched_regs.insert(r);
      continue;
    }
    insn.pn.pattern.Visit([&](const RtlExpr& n) {
      if (n.IsHardReg()) {
        touched_regs.insert(n.RegNo());
      }
    });
  }
  std::sort(interleaved.begin(), interleaved.end(),
            [](const auto& a, const auto& b) { return a.first < b.first; });
  return interleaved;
}

// Builds the unified pre-`sched2` preference order and soft reload-contiguity
// `AdjacentPair` list for block `b` from GCC 2.7.2 prologue/reload/caller-save/
// scheduling semantics (`config/mips/mips.c:4587, 4891`, `reload1.c:6475-6493, 6583, 6631`,
// `caller-save.c:410, 455-462, 568-615`, `sched.c:1704, 2385, 3191, 4803-4821`).
void CollectPostReloadSched2Preferences(absl::Span<const sched_model::Insn> block, size_t block_idx,
                                        const PostReloadBlockSchedInfo& info,
                                        const PostReloadFrameSlotClassification& frame_slots,
                                        const sched_model::MachineModel& mm, bool runs_sched1,
                                        Sched2PrefRuleMask mask, bool include_sibling_swaps,
                                        std::vector<int>* preferred_order,
                                        std::vector<sched_model::AdjacentPair>* preferred_adjacent,
                                        absl::btree_set<int>* out_excluded_prologue) {
  preferred_order->resize(static_cast<size_t>(info.n));
  for (int i = 0; i < info.n; ++i) {
    (*preferred_order)[static_cast<size_t>(i)] = i;
  }
  preferred_adjacent->clear();
  out_excluded_prologue->clear();

  const int body_lo = info.bounds.prologue_end;
  const int body_hi = info.bounds.epilogue_begin;
  const bool want_prol =
      (mask == Sched2PrefRuleMask::kAll || mask == Sched2PrefRuleMask::kPrologueSaves);
  const bool want_cs =
      (mask == Sched2PrefRuleMask::kAll || mask == Sched2PrefRuleMask::kCallerSaves);
  const bool want_reloads =
      (mask == Sched2PrefRuleMask::kAll || mask == Sched2PrefRuleMask::kReloads);
  const bool want_heur =
      (mask == Sched2PrefRuleMask::kAll || mask == Sched2PrefRuleMask::kSchedHeuristics);
  const bool want_noops =
      (mask == Sched2PrefRuleMask::kAll || mask == Sched2PrefRuleMask::kMidBlockNoops);

  // Rule A: Block-0 interleaved prologue struct-arg shifts (`mips.c:4976-4992`),
  // large-frame `$12`/`$13` setup (`mips.c:4587-4822, 5022-5053`), `sp -= N`,
  // GPR then FPR saves descending (`mips.c:4614-4821`), & `$fp = $sp`
  // (`mips.c:4587, 4891`, `sched.c:3191`).
  absl::btree_set<int> hoisted_prol;
  if (block_idx == 0 && body_lo < body_hi) {
    const sched_model::Block0ProloguePlan prol_plan =
        sched_model::AnalyzeBlock0ProloguePlan(block, info.bounds, mm);
    for (int idx : prol_plan.prologue_indices) {
      if (idx >= body_lo && idx < body_hi) {
        out_excluded_prologue->insert(idx - body_lo);
      }
    }
    if (want_prol) {
      int leading_shift_end = 0;
      const std::vector<std::pair<int, int>> interleaved_shifts =
          CollectInterleavedPrologueStructShifts(block, body_hi, &leading_shift_end);
      int shift_hoist_count = 0;
      if (!interleaved_shifts.empty()) {
        std::vector<int> shift_order;
        shift_order.reserve(interleaved_shifts.size());
        for (const auto& [_, idx] : interleaved_shifts) {
          shift_order.push_back(idx);
          hoisted_prol.insert(idx);
          if (idx >= body_lo) {
            out_excluded_prologue->insert(idx - body_lo);
            ++shift_hoist_count;
          }
        }
        for (int p : shift_order) {
          auto it = std::find(preferred_order->begin(), preferred_order->end(), p);
          if (it != preferred_order->end()) {
            preferred_order->erase(it);
          }
        }
        preferred_order->insert(preferred_order->begin() + leading_shift_end, shift_order.begin(),
                                shift_order.end());
      }

      std::vector<int> prol_order;
      prol_order.reserve(prol_plan.canonical_order.size());
      for (int idx : prol_plan.canonical_order) {
        if (!hoisted_prol.contains(idx)) {
          prol_order.push_back(idx);
          hoisted_prol.insert(idx);
        }
      }
      if (!prol_order.empty()) {
        for (int p : prol_order) {
          auto it = std::find(preferred_order->begin(), preferred_order->end(), p);
          if (it != preferred_order->end()) {
            preferred_order->erase(it);
          }
        }
        const int insert_at = std::min(static_cast<int>(preferred_order->size()),
                                       prol_plan.insert_pos + shift_hoist_count);
        preferred_order->insert(preferred_order->begin() + insert_at, prol_order.begin(),
                                prol_order.end());
      }
    }
  }

  // Rule F: Caller-save restore placement before first post-call consumer
  // (`caller-save.c:411, 573-624`). Runs before `CollectPostReloadReloadPreferences`
  // mirroring GCC `reload1.c:1906, 1938` (`save_call_clobbered_regs` before
  // `reload_as_needed`) so restores precede the consumer's own input reloads.
  struct CallerSaveRestoreItem {
    int idx = -1;
    int reg = -1;
  };
  absl::btree_map<int, std::vector<CallerSaveRestoreItem>> cs_groups;
  if (want_cs && !frame_slots.caller_save_offsets.empty()) {
    bool saw_call = false;
    for (int r_idx = body_lo; r_idx < body_hi; ++r_idx) {
      if (block[static_cast<size_t>(r_idx)].kind == sched_model::Insn::Kind::kCall) {
        saw_call = true;
        continue;
      }
      if (!saw_call || block[static_cast<size_t>(r_idx)].kind != sched_model::Insn::Kind::kInsn ||
          HasEquivOrEqualNote(block[static_cast<size_t>(r_idx)].pn)) {
        continue;
      }
      const RtlExpr& rpat = block[static_cast<size_t>(r_idx)].pn.pattern;
      int base = -1;
      int64_t off = 0, sz = 0;
      if (!rpat.IsSet() || !rpat.SetDest().IsHardReg() || rpat.SetDest().flags.integrated ||
          !ExtractStackBaseDispMem(rpat.SetSrc(), &base, &off, &sz) || base != kMipsSpRegno ||
          !frame_slots.caller_save_offsets.contains(off)) {
        continue;
      }
      const int r_reg = rpat.SetDest().RegNo();
      if (r_reg < 2 || r_reg >= kMipsHiRegno || !mm.CallUsed(r_reg)) {
        continue;
      }
      absl::btree_set<int> r_words;
      const int nr = std::max(1, mm.HardRegNRegs(r_reg, rpat.SetDest().mode));
      for (int w = 0; w < nr; ++w) {
        r_words.insert(r_reg + w);
      }
      int first_user = -1;
      for (int k = r_idx + 1; k < body_hi; ++k) {
        if (block[static_cast<size_t>(k)].kind == sched_model::Insn::Kind::kCall) {
          break;
        }
        // Mirrors `caller-save.c:498-504`: any caller-saved register remaining
        // live at the end of a basic block ending in `JUMP_INSN` is restored
        // immediately before that `JUMP_INSN` (and before its input reloads,
        // `reload1.c:1906, 1938`).
        if (block[static_cast<size_t>(k)].kind == sched_model::Insn::Kind::kJump) {
          if (k == body_hi - 1) {
            first_user = k;
          }
          break;
        }
        if (!SetsAreDisjoint(info.reads[static_cast<size_t>(k)], r_words)) {
          first_user = k;
          break;
        }
        if (!SetsAreDisjoint(info.writes[static_cast<size_t>(k)], r_words)) {
          break;
        }
      }
      if (first_user > r_idx) {
        cs_groups[first_user].push_back(CallerSaveRestoreItem{.idx = r_idx, .reg = r_reg});
      }
    }
    for (auto& [first_user, grp] : cs_groups) {
      std::stable_sort(grp.begin(), grp.end(),
                       [](const CallerSaveRestoreItem& a, const CallerSaveRestoreItem& b) {
                         return (a.reg != b.reg) ? (a.reg < b.reg) : (a.idx < b.idx);
                       });
      absl::btree_set<int> grp_set;
      for (const CallerSaveRestoreItem& item : grp) {
        grp_set.insert(item.idx);
      }
      std::vector<CallerSaveRestoreItem> movable;
      for (const CallerSaveRestoreItem& item : grp) {
        bool blocked = false;
        for (int k = item.idx + 1; k < first_user; ++k) {
          if (!grp_set.contains(k) &&
              info.reach[static_cast<size_t>(item.idx)][static_cast<size_t>(k)]) {
            blocked = true;
            break;
          }
        }
        if (!blocked) {
          movable.push_back(item);
        }
      }
      grp = std::move(movable);
      for (const CallerSaveRestoreItem& item : grp) {
        MoveOrderElemBefore(preferred_order, item.idx, first_user);
      }
    }
    // Rule F2: Caller-save save stores immediately before `CALL_INSN` in ascending
    // hard-reg order (`caller-save.c:455-462` `save_call_clobbered_regs`).
    for (int c_idx = body_lo; c_idx < body_hi; ++c_idx) {
      if (block[static_cast<size_t>(c_idx)].kind != sched_model::Insn::Kind::kCall) {
        continue;
      }
      std::vector<CallerSaveRestoreItem> saves;
      absl::btree_set<int> save_set;
      for (int s_idx = c_idx - 1; s_idx >= body_lo; --s_idx) {
        if (block[static_cast<size_t>(s_idx)].kind == sched_model::Insn::Kind::kCall) break;
        const RtlExpr& spat = block[static_cast<size_t>(s_idx)].pn.pattern;
        int base = -1;
        int64_t off = 0, sz = 0;
        if (block[static_cast<size_t>(s_idx)].kind == sched_model::Insn::Kind::kInsn &&
            spat.IsSet() && spat.SetSrc().IsHardReg() &&
            ExtractStackBaseDispMem(spat.SetDest(), &base, &off, &sz) && base == kMipsSpRegno &&
            frame_slots.caller_save_offsets.contains(off) && mm.CallUsed(spat.SetSrc().RegNo())) {
          saves.push_back(CallerSaveRestoreItem{.idx = s_idx, .reg = spat.SetSrc().RegNo()});
          save_set.insert(s_idx);
        }
      }
      std::stable_sort(saves.begin(), saves.end(),
                       [](const CallerSaveRestoreItem& a, const CallerSaveRestoreItem& b) {
                         return (a.reg != b.reg) ? (a.reg < b.reg) : (a.idx < b.idx);
                       });
      for (const CallerSaveRestoreItem& item : saves) {
        bool blocked = false;
        for (int k = item.idx + 1; k < c_idx; ++k) {
          if (!save_set.contains(k) &&
              info.reach[static_cast<size_t>(item.idx)][static_cast<size_t>(k)]) {
            blocked = true;
            break;
          }
        }
        if (!blocked) {
          MoveOrderElemBefore(preferred_order, item.idx, c_idx);
        }
      }
    }
  }

  // Rules B-E: Output/input reload contiguity & operand-preorder canonicalization.
  if (want_reloads) {
    CollectPostReloadReloadPreferences(block, info, frame_slots, hoisted_prol, mm,
                                       include_sibling_swaps, preferred_order, preferred_adjacent);
  }

  // Chain Rule F caller-save restore `AdjacentPair`s (`caller-save.c:411, 573-624`,
  // `reload1.c:1906, 1938`) into `first_user` (or its leading input reload when
  // present) so `InvertBlockOrder` contracts `(restore, consumer)` into a supernode.
  if (!cs_groups.empty()) {
    absl::btree_map<int, int> first_adj_before;
    absl::btree_set<int> used_first;
    absl::btree_set<int> used_second;
    for (const sched_model::AdjacentPair& ap : *preferred_adjacent) {
      used_first.insert(ap.first);
      used_second.insert(ap.second);
      first_adj_before[ap.second] = ap.first;
    }
    auto find_chain_head = [&](int node) {
      int cur = node;
      absl::btree_set<int> visited;
      while (true) {
        const auto it = first_adj_before.find(cur);
        if (it == first_adj_before.end() || visited.contains(it->second)) {
          break;
        }
        visited.insert(cur);
        cur = it->second;
      }
      return cur;
    };
    auto add_cs_adj = [&](int a, int b) {
      if (a >= 0 && b >= 0 && a != b && !used_first.contains(a) && !used_second.contains(b)) {
        used_first.insert(a);
        used_second.insert(b);
        preferred_adjacent->push_back(sched_model::AdjacentPair{.first = a, .second = b});
      }
    };
    for (const auto& [first_user, grp] : cs_groups) {
      if (grp.empty()) {
        continue;
      }
      const int anchor = find_chain_head(first_user);
      for (size_t k = 0; k < grp.size(); ++k) {
        const int nxt = (k + 1 < grp.size()) ? grp[k + 1].idx : anchor;
        add_cs_adj(grp[k].idx, nxt);
      }
    }
  }

  // Rule G1: `sched.c:1704` callee-saved FP ALU sunk across the first call.
  if (want_heur) {
    int first_call = -1;
    for (int i = body_lo; i < body_hi; ++i) {
      if (block[static_cast<size_t>(i)].kind == sched_model::Insn::Kind::kCall) {
        first_call = i;
        break;
      }
    }
    if (first_call >= 0) {
      for (int u = first_call + 1; u < body_hi; ++u) {
        if (block[static_cast<size_t>(u)].kind != sched_model::Insn::Kind::kInsn) {
          continue;
        }
        const sched_model::InsnType ut =
            mm.TypeOf(block[static_cast<size_t>(u)].pn, sched_model::Phase::kSched2);
        const bool is_fp_alu =
            (ut == sched_model::InsnType::kFadd || ut == sched_model::InsnType::kFmul ||
             ut == sched_model::InsnType::kFmadd || ut == sched_model::InsnType::kFdiv ||
             ut == sched_model::InsnType::kFabs || ut == sched_model::InsnType::kFneg ||
             ut == sched_model::InsnType::kFcvt || ut == sched_model::InsnType::kFsqrt);
        const RtlExpr& upat = block[static_cast<size_t>(u)].pn.pattern;
        if (!is_fp_alu || !upat.IsSet() || !upat.SetDest().IsHardReg() ||
            upat.SetDest().RegNo() < kMipsFirstCalleeSavedFpr ||
            upat.SetDest().RegNo() > kMipsLastFpr) {
          continue;
        }
        bool blocked = false;
        for (const sched_model::Link& l : info.dep_graph.log_links[static_cast<size_t>(u)]) {
          if (l.target < first_call) {
            continue;
          }
          if (!sched_model::detail::IsPureSched1704CallArtifactEdge(block, info.dep_graph, l.target,
                                                                    u, mm)) {
            blocked = true;
            break;
          }
        }
        if (!blocked) {
          MoveOrderElemBefore(preferred_order, u, first_call);
        }
      }
    }

    // Rule G2 (`!runs_sched1`): `sched.c:2385` (`rank_for_schedule`) load + 1-cycle
    // integer ALU pair feeding a shared downstream consumer.
    if (!runs_sched1) {
      auto is_direct_sym_load = [](const RtlExpr& pat) {
        if (!pat.IsSet() || pat.SetSrc().op != RtlOp::kMem || pat.SetSrc().children.empty()) {
          return false;
        }
        const RtlOp aop = pat.SetSrc().MemAddr().op;
        return aop == RtlOp::kSymbolRef || aop == RtlOp::kLoSum || aop == RtlOp::kConst;
      };
      std::vector<bool> swapped(static_cast<size_t>(info.n), false);
      for (int i = body_lo; i + 1 < body_hi; ++i) {
        if (swapped[static_cast<size_t>(i)] || hoisted_prol.contains(i) ||
            block[static_cast<size_t>(i)].kind != sched_model::Insn::Kind::kInsn) {
          continue;
        }
        const RtlExpr& ipat = block[static_cast<size_t>(i)].pn.pattern;
        if (!ipat.IsSet() || !ipat.SetDest().IsHardReg() ||
            mm.TypeOf(block[static_cast<size_t>(i)].pn, sched_model::Phase::kSched2) !=
                sched_model::InsnType::kLoad ||
            is_direct_sym_load(ipat)) {
          continue;
        }
        int sbase = -1;
        int64_t soff = 0, ssz = 0;
        if (ExtractStackBaseDispMem(ipat.SetSrc(), &sbase, &soff, &ssz) &&
            (frame_slots.proven_reload_spill_offsets.contains(soff) ||
             frame_slots.caller_save_offsets.contains(soff))) {
          continue;
        }
        for (int j = i + 1; j < body_hi; ++j) {
          if (info.reach[static_cast<size_t>(i)][static_cast<size_t>(j)]) {
            break;
          }
          if (swapped[static_cast<size_t>(j)] || hoisted_prol.contains(j) ||
              block[static_cast<size_t>(j)].kind != sched_model::Insn::Kind::kInsn) {
            continue;
          }
          const RtlExpr& jpat = block[static_cast<size_t>(j)].pn.pattern;
          const sched_model::InsnType jt =
              mm.TypeOf(block[static_cast<size_t>(j)].pn, sched_model::Phase::kSched2);
          const bool is_1cy_int_alu =
              jpat.IsSet() && jpat.SetDest().IsHardReg() && jpat.SetSrc().op != RtlOp::kConstInt &&
              !jpat.SetSrc().IsReg() &&
              (jt == sched_model::InsnType::kArith || jt == sched_model::InsnType::kDarith ||
               jt == sched_model::InsnType::kIcmp) &&
              mm.ResultReadyCost(block[static_cast<size_t>(j)].pn, sched_model::Phase::kSched2) ==
                  1;
          if (!is_1cy_int_alu) {
            continue;
          }
          // Require a shared non-`use` downstream consumer reached via `kTrue` edges.
          bool has_shared_consumer = false;
          for (int c = j + 1; c < body_hi; ++c) {
            if (block[static_cast<size_t>(c)].pn.pattern.op == RtlOp::kUse) {
              continue;
            }
            if (info.reach[static_cast<size_t>(i)][static_cast<size_t>(c)] &&
                info.reach[static_cast<size_t>(j)][static_cast<size_t>(c)]) {
              has_shared_consumer = true;
              break;
            }
          }
          if (has_shared_consumer) {
            MoveOrderElemBefore(preferred_order, j, i);
            swapped[static_cast<size_t>(i)] = true;
            swapped[static_cast<size_t>(j)] = true;
            break;
          }
        }
      }
    }
  }

  // Rule H: `sched.c:4803-4821` deletes every post-reload no-op self-move
  // except `basic_block_end[b]` before `schedule_block`; any surviving no-op
  // self-move scheduled mid-block must be restored to `n - 1`.
  if (want_noops) {
    for (int i = 0; i + 1 < info.n; ++i) {
      if (IsSched2NoopSelfMoveInsn(block[static_cast<size_t>(i)])) {
        MoveOrderElemAfter(preferred_order, i, preferred_order->back());
      }
    }
  }
}

// True iff `cur_region` replays `target_region` bit-for-bit under
// `Phase::kSched2` without any mid-block deleted no-op self-move
// (`sched.c:3144-3939, 4803-4821`).
bool BlockReplaysSched2Target(const sched_model::ParsedSchedRegion& cur_region,
                              const sched_model::ParsedSchedRegion& target_region,
                              const sched_model::RegFacts& facts_s2,
                              const sched_model::MachineModel& mm,
                              const absl::btree_set<int>& live_at_end) {
  const int n = static_cast<int>(target_region.sched_block.size());
  if (!cur_region.valid || static_cast<int>(cur_region.sched_block.size()) != n) {
    return false;
  }
  for (int pos = 0; pos + 1 < n; ++pos) {
    if (IsSched2NoopSelfMoveInsn(cur_region.sched_block[static_cast<size_t>(pos)])) {
      return false;
    }
  }
  const sched_model::DepGraph g =
      sched_model::Analyze(cur_region.sched_block, facts_s2, mm, sched_model::Phase::kSched2);
  const sched_model::ScheduleResult sr = sched_model::Schedule(
      cur_region.sched_block, g, facts_s2, mm, sched_model::Phase::kSched2, live_at_end);
  if (static_cast<int>(sr.order.size()) != n) {
    return false;
  }
  for (int pos = 0; pos < n; ++pos) {
    if (cur_region.sched_block[static_cast<size_t>(sr.order[static_cast<size_t>(pos)])]
            .pn.pattern.ToGccPrintRtlString() !=
        target_region.sched_block[static_cast<size_t>(pos)].pn.pattern.ToGccPrintRtlString()) {
      return false;
    }
  }
  return true;
}

// Verifies that `blk` replays `target_region` under `Phase::kSched2` without a
// mid-block deleted no-op self-move (`sched.c:3144-3939, 4803-4821`). When a
// block is not a fixed point of `schedule_insns` (e.g. `sched.c:1704-1707` call
// barrier or `sched.c:1740-1748` `pending_lists_length > 32` flush shift) and
// soft preferences left it unchanged, computes a verified right-inverse via
// `sched_model::InvertBlockOrder`.
void RepairNonFixedPointSched2Block(
    RtlBasicBlock* blk, const sched_model::ParsedSchedRegion& target_region, size_t block_idx,
    const absl::btree_map<std::string, std::vector<int>>& target_buckets,
    const sched_model::RegFacts& facts_s2, const sched_model::MachineModel& mm,
    const absl::btree_set<int>& live_at_end) {
  const int n = static_cast<int>(target_region.sched_block.size());
  const sched_model::ParsedSchedRegion cur_region =
      sched_model::ParseBlockForSchedModel(*blk, block_idx, sched_model::Phase::kSched2);
  if (!cur_region.valid || static_cast<int>(cur_region.sched_block.size()) != n) {
    return;
  }
  if (BlockReplaysSched2Target(cur_region, target_region, facts_s2, mm, live_at_end)) {
    return;
  }
  const std::optional<std::vector<int>> inv_in_target = sched_model::InvertBlockOrder(
      target_region.sched_block, facts_s2, mm, sched_model::Phase::kSched2, live_at_end);
  if (!inv_in_target.has_value()) {
    return;
  }
  absl::btree_map<std::string, size_t> bucket_cursor;
  std::vector<int> target_to_cur(static_cast<size_t>(n), -1);
  for (int ci = 0; ci < n; ++ci) {
    const std::string key =
        BuildSchedModelPatternKey(cur_region.sched_block[static_cast<size_t>(ci)]);
    const auto it = target_buckets.find(key);
    if (it == target_buckets.end()) {
      return;
    }
    size_t& cur = bucket_cursor[key];
    if (cur >= it->second.size()) {
      return;
    }
    target_to_cur[static_cast<size_t>(it->second[cur++])] = ci;
  }
  std::vector<int> inv_in_cur(static_cast<size_t>(n));
  for (int pos = 0; pos < n; ++pos) {
    const int ci = target_to_cur[static_cast<size_t>((*inv_in_target)[static_cast<size_t>(pos)])];
    if (ci < 0) {
      return;
    }
    inv_in_cur[static_cast<size_t>(pos)] = ci;
  }
  ApplyReorderedSchedRegion(blk, cur_region, inv_in_cur);
}

PostReloadFrameSlotClassification ClassifyCfgPostReloadFrameSlots(const RtlControlFlowGraph& cfg,
                                                                  bool gp64, bool fp64) {
  std::vector<std::vector<RtlPatternAndNotes>> parsed_blocks(cfg.rpo_blocks.size());
  for (size_t b = 0; b < cfg.rpo_blocks.size(); ++b) {
    const RtlBasicBlock& blk = cfg.rpo_blocks[b];
    parsed_blocks[b].reserve(blk.instructions.size());
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      auto parsed = ParsePatternAndNotes(blk.instructions[i]);
      if (!parsed.ok()) {
        parsed_blocks[b].clear();
        break;
      }
      if (i < blk.rtl_insns.size() && blk.rtl_insns[i].has_explicit_call_fusage &&
          !parsed->has_explicit_call_fusage) {
        parsed->has_explicit_call_fusage = true;
        parsed->call_fusage = blk.rtl_insns[i].call_fusage;
      }
      parsed_blocks[b].push_back(std::move(*parsed));
    }
  }
  return ClassifyPostReloadFrameSlots(cfg, parsed_blocks, gp64, fp64);
}

// Unified `sched_model`-driven post-reload (`kSched2`) block unscheduler
// (`sched.c:1658-2273, 2385-2429, 3144-3939, 4803-4821`). Every emitted block
// order is strictly verified against exact `Schedule(Q, kSched2) == P` via
// `sched_model::InvertBlockOrder` and `PreservesPostReloadOrderSafety`.
void UnscheduleSched2WithModel(RtlControlFlowGraph* out, const RtlControlFlowGraph& scheduled_cfg,
                               const CompilationProfile& profile, bool gp64, bool fp64,
                               bool runs_sched1) {
  if (out->rpo_blocks.size() != scheduled_cfg.rpo_blocks.size()) {
    return;
  }
  const sched_model::MachineModel mm = sched_model::MachineModel::FromProfile(profile);
  const sched_model::RegFacts facts_s2 =
      sched_model::RegFacts::FromCfg(scheduled_cfg, profile, sched_model::Phase::kSched2);

  RtlControlFlowGraph live_cfg = *out;
  ReconstructRtlLiveness(
      &live_cfg, profile,
      {.reload_completed = true, .update_reg_notes = false, .preserve_phantom_pseudos = false});
  const std::vector<int> restored_b0_args =
      PredictSched2RestoredEntryArgSelfMoveRegs(*out, profile);
  const sched_model::CfgSched1Context cfg_ctx =
      sched_model::ComputeCfgSched1Context(*out, live_cfg, mm, restored_b0_args);

  const PostReloadFrameSlotClassification frame_slots =
      ClassifyCfgPostReloadFrameSlots(*out, gp64, fp64);

  for (size_t b = 0; b < out->rpo_blocks.size(); ++b) {
    RtlBasicBlock& blk = out->rpo_blocks[b];
    const sched_model::ParsedSchedRegion target_region = sched_model::ParseBlockForSchedModel(
        scheduled_cfg.rpo_blocks[b], b, sched_model::Phase::kSched2);
    if (!target_region.valid || target_region.sched_block.size() <= 1) {
      continue;
    }
    const int n = static_cast<int>(target_region.sched_block.size());
    const sched_model::PostReloadBodyBounds target_bounds =
        sched_model::FindPostReloadBodyBounds(target_region.sched_block, b);
    absl::btree_set<int> target_excluded_prologue =
        sched_model::FindInterleavedPrologueSaveBodyIndices(target_region.sched_block,
                                                            target_bounds, b, mm);
    if (b == 0 && target_bounds.prologue_end < target_bounds.epilogue_begin) {
      int unused_leading_end = 0;
      for (const auto& [_, shift_idx] : CollectInterleavedPrologueStructShifts(
               target_region.sched_block, target_bounds.epilogue_begin, &unused_leading_end)) {
        if (shift_idx >= target_bounds.prologue_end) {
          target_excluded_prologue.insert(shift_idx - target_bounds.prologue_end);
        }
      }
    }
    absl::btree_set<int> live_at_end;
    for (int succ : blk.successors) {
      if (const auto it = live_cfg.sideband.basic_block_live_at_start.find(succ);
          it != live_cfg.sideband.basic_block_live_at_start.end()) {
        live_at_end.insert(it->second.begin(), it->second.end());
      }
    }
    absl::btree_map<std::string, std::vector<int>> target_buckets;
    for (int t = 0; t < n; ++t) {
      target_buckets[BuildSchedModelPatternKey(target_region.sched_block[static_cast<size_t>(t)])]
          .push_back(t);
    }

    auto try_apply_mask = [&](Sched2PrefRuleMask mask, bool include_sibling_swaps,
                              bool bypass_safety_for_illegal_noop = false) -> bool {
      const sched_model::ParsedSchedRegion cur_region =
          sched_model::ParseBlockForSchedModel(blk, b, sched_model::Phase::kSched2);
      if (!cur_region.valid || cur_region.has_mid_block_loop_barrier ||
          static_cast<int>(cur_region.sched_block.size()) != n) {
        return false;
      }
      absl::btree_map<std::string, size_t> bucket_cursor;
      std::vector<int> cur_to_target(static_cast<size_t>(n), -1);
      std::vector<int> target_to_cur(static_cast<size_t>(n), -1);
      for (int ci = 0; ci < n; ++ci) {
        const std::string key =
            BuildSchedModelPatternKey(cur_region.sched_block[static_cast<size_t>(ci)]);
        const auto it = target_buckets.find(key);
        if (it == target_buckets.end()) {
          return false;
        }
        size_t& cur = bucket_cursor[key];
        if (cur >= it->second.size()) {
          return false;
        }
        const int t = it->second[cur++];
        cur_to_target[static_cast<size_t>(ci)] = t;
        target_to_cur[static_cast<size_t>(t)] = ci;
      }

      const PostReloadBlockSchedInfo info =
          BuildPostReloadBlockSchedInfo(cur_region.sched_block, b, facts_s2, mm, live_at_end,
                                        blk.successors.empty(), out->sideband.frame_pointer_needed);
      std::vector<int> pref_in_cur;
      std::vector<sched_model::AdjacentPair> adj_in_cur;
      absl::btree_set<int> excluded_prologue;
      CollectPostReloadSched2Preferences(cur_region.sched_block, b, info, frame_slots, mm,
                                         runs_sched1, mask, include_sibling_swaps, &pref_in_cur,
                                         &adj_in_cur, &excluded_prologue);
      bool differs = !adj_in_cur.empty();
      for (int i = 0; i < n && !differs; ++i) {
        if (pref_in_cur[static_cast<size_t>(i)] != i) {
          differs = true;
        }
      }
      if (!differs) {
        return false;
      }
      std::vector<int> pref_in_target(static_cast<size_t>(n));
      for (int pos = 0; pos < n; ++pos) {
        pref_in_target[static_cast<size_t>(pos)] =
            cur_to_target[static_cast<size_t>(pref_in_cur[static_cast<size_t>(pos)])];
      }
      std::vector<sched_model::AdjacentPair> adj_in_target;
      adj_in_target.reserve(adj_in_cur.size());
      for (const sched_model::AdjacentPair& ap : adj_in_cur) {
        adj_in_target.push_back(sched_model::AdjacentPair{
            .first = cur_to_target[static_cast<size_t>(ap.first)],
            .second = cur_to_target[static_cast<size_t>(ap.second)],
        });
      }
      const std::optional<std::vector<int>> inv_in_target = sched_model::InvertBlockOrder(
          target_region.sched_block, facts_s2, mm, sched_model::Phase::kSched2, live_at_end,
          pref_in_target, adj_in_target);
      if (!inv_in_target.has_value()) {
        return false;
      }
      bool cur_differs_from_target = false;
      bool inv_is_target_identity = true;
      for (int pos = 0; pos < n; ++pos) {
        if (cur_to_target[static_cast<size_t>(pos)] != pos) {
          cur_differs_from_target = true;
        }
        if ((*inv_in_target)[static_cast<size_t>(pos)] != pos) {
          inv_is_target_identity = false;
        }
      }
      if (cur_differs_from_target && inv_is_target_identity) {
        return false;
      }
      std::vector<int> inv_in_cur(static_cast<size_t>(n));
      bool inv_differs = false;
      for (int pos = 0; pos < n; ++pos) {
        const int ci =
            target_to_cur[static_cast<size_t>((*inv_in_target)[static_cast<size_t>(pos)])];
        inv_in_cur[static_cast<size_t>(pos)] = ci;
        if (ci != pos) {
          inv_differs = true;
        }
      }
      if (!inv_differs) {
        return false;
      }
      if (!bypass_safety_for_illegal_noop &&
          !sched_model::PreservesPostReloadOrderSafety(
              target_region.sched_block, *inv_in_target, target_bounds.prologue_end,
              target_bounds.epilogue_begin, live_at_end, cfg_ctx.cfg_copy_pairs, facts_s2, mm,
              /*allow_pure_reader_reg_dead_transfer=*/false, cfg_ctx.stack_layout,
              target_excluded_prologue)) {
        return false;
      }
      ApplyReorderedSchedRegion(&blk, cur_region, inv_in_cur);
      return true;
    };

    bool applied_verified_mask = false;
    if (!target_region.has_mid_block_loop_barrier) {
      // `sched.c:4803-4821`: a mid-block no-op self-move (`pos < n - 1`) would be
      // deleted by post-reload `schedule_insns` before `schedule_block`, so restore
      // it to `n - 1` first via `InvertBlockOrder` whenever present.
      bool has_mid_block_noop = false;
      for (int i = 0; i + 1 < n; ++i) {
        if (IsSched2NoopSelfMoveInsn(target_region.sched_block[static_cast<size_t>(i)])) {
          has_mid_block_noop = true;
          break;
        }
      }
      if (has_mid_block_noop) {
        applied_verified_mask |=
            try_apply_mask(Sched2PrefRuleMask::kMidBlockNoops, /*include_sibling_swaps=*/false,
                           /*bypass_safety_for_illegal_noop=*/true);
      }

      if (try_apply_mask(Sched2PrefRuleMask::kAll, /*include_sibling_swaps=*/true)) {
        applied_verified_mask = true;
      } else if (try_apply_mask(Sched2PrefRuleMask::kAll, /*include_sibling_swaps=*/false)) {
        applied_verified_mask = true;
        try_apply_mask(Sched2PrefRuleMask::kReloads, /*include_sibling_swaps=*/true);
      } else {
        // Incremental per-rule fallback for large blocks where one preference collides
        // with `PreservesPostReloadOrderSafety` so independent valid moves still commit.
        applied_verified_mask |=
            try_apply_mask(Sched2PrefRuleMask::kPrologueSaves, /*include_sibling_swaps=*/false);
        applied_verified_mask |=
            try_apply_mask(Sched2PrefRuleMask::kCallerSaves, /*include_sibling_swaps=*/false);
        if (try_apply_mask(Sched2PrefRuleMask::kReloads, /*include_sibling_swaps=*/true)) {
          applied_verified_mask = true;
        } else {
          applied_verified_mask |=
              try_apply_mask(Sched2PrefRuleMask::kReloads, /*include_sibling_swaps=*/false);
        }
        applied_verified_mask |=
            try_apply_mask(Sched2PrefRuleMask::kSchedHeuristics, /*include_sibling_swaps=*/false);
      }
    }
    if (!applied_verified_mask) {
      RepairNonFixedPointSched2Block(&blk, target_region, b, target_buckets, facts_s2, mm,
                                     live_at_end);
    }
  }
}

// Matches a `caller-save.c:455-462` (`save_call_clobbered_regs`) save store
// `(set (mem:M [sp+off]) (reg:M r))` into a known caller-save slot; returns
// the saved hard register `r`, or `-1` if `insn` is not a caller-save store.
int MatchCallerSaveStoreReg(const sched_model::Insn& insn, const sched_model::MachineModel& mm,
                            const absl::btree_set<int64_t>& caller_save_offsets) {
  if (insn.kind != sched_model::Insn::Kind::kInsn || !insn.pn.reg_notes.empty()) {
    return -1;
  }
  const RtlExpr& pat = insn.pn.pattern;
  if (!pat.IsSet() || !pat.SetSrc().IsHardReg() || pat.SetSrc().flags.integrated) {
    return -1;
  }
  const int r = pat.SetSrc().RegNo();
  if (r <= 0 || r >= kMipsFirstPseudoRegister || !mm.CallUsed(r)) {
    return -1;
  }
  int base = -1;
  int64_t off = 0;
  int64_t sz = 0;
  if (!ExtractStackBaseDispMem(pat.SetDest(), &base, &off, &sz) || base != kMipsSpRegno ||
      !caller_save_offsets.contains(off)) {
    return -1;
  }
  return r;
}

// Shared per-block inputs for Stage 3's 3-gate verified `kSched1`-achievable
// `sched2` preimage search.
struct Stage3Sched1PreimageContext {
  const sched_model::ParsedSchedRegion& base_region;
  const sched_model::ParsedSchedRegion& target_region;
  size_t block_idx;
  int n;
  sched_model::PostReloadBodyBounds bounds;
  const sched_model::MachineModel& mm;
  const sched_model::RegFacts& facts_s2;
  const sched_model::CfgSched1Context& cfg_ctx;
  const sched_model::Sched1ProjectionContext& proj_ctx;
  const absl::btree_set<int>& live_at_end_s2;
  const std::vector<int>& base_to_target;
  const std::vector<int>& target_to_base;
  const std::vector<sched_model::AdjacentPair>& reload_adjacent;
  bool allow_moved_store_load_equiv_invalidation = false;
  bool fp_needed = false;
};

bool LiftSched1ViewToPreferredTarget(const Stage3Sched1PreimageContext& ctx,
                                     const std::vector<int>& cur_to_base,
                                     const sched_model::Sched1ProjectionView& view,
                                     const absl::btree_set<int>& excluded_prologue,
                                     absl::Span<const int> extra_pinned_body_indices,
                                     std::vector<int>* preferred_out,
                                     absl::Span<const int> explicit_s1_order = {}) {
  const int prologue_end = ctx.bounds.prologue_end;
  const int epilogue_begin = ctx.bounds.epilogue_begin;
  const int body_len = epilogue_begin - prologue_end;
  const int num_core = static_cast<int>(view.core_insns.size());
  std::vector<int> s1_order;
  if (!explicit_s1_order.empty()) {
    if (static_cast<int>(explicit_s1_order.size()) != num_core) {
      return false;
    }
    s1_order.assign(explicit_s1_order.begin(), explicit_s1_order.end());
  } else {
    s1_order = sched_model::ScheduleSched1ViewCoreOrder(view, ctx.mm);
    if (static_cast<int>(s1_order.size()) != num_core) {
      return false;
    }
  }
  std::vector<int> body_to_core(static_cast<size_t>(body_len), -1);
  for (int ci = 0; ci < num_core; ++ci) {
    body_to_core[static_cast<size_t>(view.core_to_orig_index[static_cast<size_t>(ci)])] = ci;
  }
  absl::btree_set<int> pinned_prefix_set(view.pinned_prefix_orig_indices.begin(),
                                         view.pinned_prefix_orig_indices.end());
  absl::btree_set<int> extra_pinned_core_set;
  std::vector<int> extra_pinned_cores;
  for (int rel : extra_pinned_body_indices) {
    if (rel >= 0 && rel < body_len) {
      const int ci = body_to_core[static_cast<size_t>(rel)];
      if (ci >= 0 && extra_pinned_core_set.insert(ci).second) {
        extra_pinned_cores.push_back(ci);
      }
    }
  }
  std::vector<int> interleaved_prologue_cur;
  std::vector<int> pinned_prefix_cur;
  std::vector<std::vector<int>> before_core(static_cast<size_t>(num_core));
  std::vector<std::vector<int>> after_core(static_cast<size_t>(num_core));
  std::vector<int> after_last_core;
  for (int rel = 0; rel < body_len; ++rel) {
    if (body_to_core[static_cast<size_t>(rel)] >= 0) {
      continue;
    }
    const int cur_i = prologue_end + rel;
    if (excluded_prologue.contains(rel)) {
      interleaved_prologue_cur.push_back(cur_i);
      continue;
    }
    if (pinned_prefix_set.contains(rel)) {
      pinned_prefix_cur.push_back(cur_i);
      continue;
    }
    if (const auto ait = view.output_reload_after_core.find(rel);
        ait != view.output_reload_after_core.end() && ait->second >= 0 && ait->second < num_core) {
      after_core[static_cast<size_t>(ait->second)].push_back(cur_i);
      continue;
    }
    if (const auto bit = view.input_reload_before_core.find(rel);
        bit != view.input_reload_before_core.end() && bit->second >= 0 && bit->second < num_core) {
      before_core[static_cast<size_t>(bit->second)].push_back(cur_i);
      continue;
    }
    int next_core = -1;
    for (int k = rel + 1; k < body_len; ++k) {
      if (body_to_core[static_cast<size_t>(k)] >= 0) {
        next_core = body_to_core[static_cast<size_t>(k)];
        break;
      }
    }
    if (next_core >= 0) {
      before_core[static_cast<size_t>(next_core)].push_back(cur_i);
    } else {
      after_last_core.push_back(cur_i);
    }
  }
  // Preserve `reload1.c` emission order before each core insn:
  // `caller-save.c:411, 573-629` (`save_call_clobbered_regs` at `reload1.c:1906`)
  // restores precede `caller-save.c:455-462` caller-save stores (in ascending
  // hard-reg order before `CALL_INSN`), which precede `reload1.c:2928-2934`
  // `(use (mem ...))`, which precede `reload1.c:5641-6160` (`emit_reload_insns`)
  // input reloads.
  for (size_t ci = 0; ci < before_core.size(); ++ci) {
    std::vector<int>& grp = before_core[ci];
    if (grp.size() < 2) {
      continue;
    }
    const int core_cur = prologue_end + view.core_to_orig_index[ci];
    const bool core_is_call =
        ctx.base_region.sched_block[static_cast<size_t>(cur_to_base[static_cast<size_t>(core_cur)])]
            .kind == sched_model::Insn::Kind::kCall;
    auto tier_and_reg = [&](int cur_i) -> std::pair<int, int> {
      if (view.caller_save_restore_body_indices.contains(cur_i - prologue_end)) {
        return {0, 0};
      }
      const sched_model::Insn& insn =
          ctx.base_region.sched_block[static_cast<size_t>(cur_to_base[static_cast<size_t>(cur_i)])];
      if (core_is_call) {
        const int cs_reg = MatchCallerSaveStoreReg(
            insn, ctx.mm, ctx.cfg_ctx.stack_layout.caller_save_slot_offsets);
        if (cs_reg >= 0) {
          return {1, cs_reg};
        }
      }
      return (insn.pn.pattern.op == RtlOp::kUse ||
              !view.input_reload_before_core.contains(cur_i - prologue_end))
                 ? std::make_pair(2, 0)
                 : std::make_pair(3, 0);
    };
    std::stable_sort(grp.begin(), grp.end(),
                     [&](int a, int b) { return tier_and_reg(a) < tier_and_reg(b); });
  }
  preferred_out->clear();
  preferred_out->reserve(static_cast<size_t>(ctx.n));
  auto push_cur = [&](int cur_i) {
    preferred_out->push_back(
        ctx.base_to_target[static_cast<size_t>(cur_to_base[static_cast<size_t>(cur_i)])]);
  };
  for (int i = 0; i < prologue_end; ++i) {
    push_cur(i);
  }
  for (int p_cur : interleaved_prologue_cur) {
    push_cur(p_cur);
  }
  for (int pp_cur : pinned_prefix_cur) {
    push_cur(pp_cur);
  }
  for (int ci : extra_pinned_cores) {
    for (int aux_cur : before_core[static_cast<size_t>(ci)]) {
      push_cur(aux_cur);
    }
    push_cur(prologue_end + view.core_to_orig_index[static_cast<size_t>(ci)]);
    for (int aux_cur : after_core[static_cast<size_t>(ci)]) {
      push_cur(aux_cur);
    }
  }
  for (int ci : s1_order) {
    if (extra_pinned_core_set.contains(ci)) {
      continue;
    }
    for (int aux_cur : before_core[static_cast<size_t>(ci)]) {
      push_cur(aux_cur);
    }
    push_cur(prologue_end + view.core_to_orig_index[static_cast<size_t>(ci)]);
    for (int aux_cur : after_core[static_cast<size_t>(ci)]) {
      push_cur(aux_cur);
    }
  }
  for (int aux_cur : after_last_core) {
    push_cur(aux_cur);
  }
  for (int i = epilogue_begin; i < ctx.n; ++i) {
    push_cur(i);
  }
  return static_cast<int>(preferred_out->size()) == ctx.n;
}

bool IsSched1ViewCommittedAchievable(const sched_model::Sched1ProjectionView& view,
                                     const sched_model::MachineModel& mm) {
  return !view.has_displaced_di_subreg_output_reload && view.core_insns.size() > 1 &&
         sched_model::IsAchievable(view.core_insns, view.facts_s1, mm, sched_model::Phase::kSched1,
                                   view.live_at_end_s1);
}

bool TryCommitAchievableSched1Candidate(const Stage3Sched1PreimageContext& ctx,
                                        const std::vector<int>& cand_in_base,
                                        const std::vector<sched_model::Insn>& cand_seq,
                                        bool cand_strict_safe, RtlBasicBlock* out_blk) {
  const int prologue_end = ctx.bounds.prologue_end;
  const int epilogue_begin = ctx.bounds.epilogue_begin;
  const int body_len = epilogue_begin - prologue_end;
  if (!sched_model::BuildInvertedRegDeadSeedOrderInBase(cand_seq, prologue_end, epilogue_begin,
                                                        ctx.facts_s2, ctx.mm)
           .has_value()) {
    if (!cand_strict_safe) {
      return false;
    }
    ApplyReorderedSchedRegion(out_blk, ctx.base_region, cand_in_base);
    return true;
  }
  // `cand_seq` already achieves `kSched1` and replays `kSched2`, but retains a
  // local `sched2`-inverted pure-reader `REG_DEAD` (`sched.c:2872-2906,
  // 3415-3611`). Apply one bounded `kDeferAfterReaders` / `kPullBeforeDead`
  // repair directly on `cand_seq` and re-verify all four gates.
  for (const sched_model::InvertedRegDeadSeedMode mode :
       {sched_model::InvertedRegDeadSeedMode::kDeferAfterReaders,
        sched_model::InvertedRegDeadSeedMode::kPullBeforeDead}) {
    const std::optional<std::vector<int>> fix_in_cand =
        sched_model::BuildInvertedRegDeadSeedOrderInBase(cand_seq, prologue_end, epilogue_begin,
                                                         ctx.facts_s2, ctx.mm, mode);
    if (!fix_in_cand.has_value()) {
      continue;
    }
    std::vector<int> fix_pref_target(static_cast<size_t>(ctx.n));
    for (int pos = 0; pos < ctx.n; ++pos) {
      fix_pref_target[static_cast<size_t>(pos)] = ctx.base_to_target[static_cast<size_t>(
          cand_in_base[static_cast<size_t>((*fix_in_cand)[static_cast<size_t>(pos)])])];
    }
    const std::optional<std::vector<int>> rep_in_target = sched_model::InvertBlockOrder(
        ctx.target_region.sched_block, ctx.facts_s2, ctx.mm, sched_model::Phase::kSched2,
        ctx.live_at_end_s2, fix_pref_target, ctx.reload_adjacent);
    if (!rep_in_target.has_value()) {
      continue;
    }
    std::vector<int> rep_in_base(static_cast<size_t>(ctx.n));
    for (int pos = 0; pos < ctx.n; ++pos) {
      rep_in_base[static_cast<size_t>(pos)] =
          ctx.target_to_base[static_cast<size_t>((*rep_in_target)[static_cast<size_t>(pos)])];
    }
    const bool rep_safe = sched_model::PreservesPostReloadOrderSafety(
        ctx.base_region.sched_block, rep_in_base, prologue_end, epilogue_begin, ctx.live_at_end_s2,
        ctx.cfg_ctx.cfg_copy_pairs, ctx.facts_s2, ctx.mm,
        /*allow_pure_reader_reg_dead_transfer=*/false, ctx.cfg_ctx.stack_layout,
        ctx.proj_ctx.excluded_prologue_body_indices, ctx.allow_moved_store_load_equiv_invalidation);
    if (!rep_safe) {
      continue;
    }
    std::vector<sched_model::Insn> rep_seq;
    rep_seq.reserve(static_cast<size_t>(ctx.n));
    for (int pos = 0; pos < ctx.n; ++pos) {
      sched_model::Insn insn =
          ctx.base_region.sched_block[static_cast<size_t>(rep_in_base[static_cast<size_t>(pos)])];
      insn.luid = pos;
      rep_seq.push_back(std::move(insn));
    }
    if (sched_model::BuildInvertedRegDeadSeedOrderInBase(rep_seq, prologue_end, epilogue_begin,
                                                         ctx.facts_s2, ctx.mm)
            .has_value()) {
      continue;
    }
    std::vector<sched_model::Insn> rep_body;
    rep_body.reserve(static_cast<size_t>(body_len));
    for (int pos = prologue_end; pos < epilogue_begin; ++pos) {
      sched_model::Insn insn = rep_seq[static_cast<size_t>(pos)];
      insn.luid = pos - prologue_end;
      rep_body.push_back(std::move(insn));
    }
    sched_model::Sched1ProjectionContext rep_ctx = ctx.proj_ctx;
    rep_ctx.excluded_prologue_body_indices = sched_model::FindInterleavedPrologueSaveBodyIndices(
        rep_seq, ctx.bounds, ctx.block_idx, ctx.mm);
    const sched_model::Sched1ProjectionView rep_view =
        sched_model::ProjectPostReloadBlockToSched1View(rep_body, ctx.mm, ctx.live_at_end_s2,
                                                        rep_ctx);
    const bool rep_ach = IsSched1ViewCommittedAchievable(rep_view, ctx.mm);
    if (rep_ach) {
      ApplyReorderedSchedRegion(out_blk, ctx.base_region, rep_in_base);
      return true;
    }
    // `rep_seq` already replays `kSched2`, satisfies strict post-reload
    // safety, and eliminates the `REG_DEAD` inversion; run a short bounded
    // `kSched1` fixed-point + tie-flip/consumer-hoist refinement from it.
    std::vector<int> cur_rep_base = rep_in_base;
    std::vector<sched_model::Insn> cur_rep_seq = rep_seq;
    sched_model::Sched1ProjectionView cur_rep_view = rep_view;
    absl::btree_set<int> cur_rep_excl = rep_ctx.excluded_prologue_body_indices;
    absl::btree_set<std::vector<int>> rep_tried;
    auto eval_rep_pref = [&](const std::vector<int>& pref_target) -> bool {
      if (!rep_tried.insert(pref_target).second) {
        return false;
      }
      const std::optional<std::vector<int>> nxt_target = sched_model::InvertBlockOrder(
          ctx.target_region.sched_block, ctx.facts_s2, ctx.mm, sched_model::Phase::kSched2,
          ctx.live_at_end_s2, pref_target, ctx.reload_adjacent);
      if (!nxt_target.has_value()) {
        return false;
      }
      std::vector<int> nxt_base(static_cast<size_t>(ctx.n));
      for (int pos = 0; pos < ctx.n; ++pos) {
        nxt_base[static_cast<size_t>(pos)] =
            ctx.target_to_base[static_cast<size_t>((*nxt_target)[static_cast<size_t>(pos)])];
      }
      if (!sched_model::PreservesPostReloadOrderSafety(
              ctx.base_region.sched_block, nxt_base, prologue_end, epilogue_begin,
              ctx.live_at_end_s2, ctx.cfg_ctx.cfg_copy_pairs, ctx.facts_s2, ctx.mm,
              /*allow_pure_reader_reg_dead_transfer=*/false, ctx.cfg_ctx.stack_layout,
              ctx.proj_ctx.excluded_prologue_body_indices,
              ctx.allow_moved_store_load_equiv_invalidation)) {
        return false;
      }
      std::vector<sched_model::Insn> nxt_seq;
      nxt_seq.reserve(static_cast<size_t>(ctx.n));
      for (int pos = 0; pos < ctx.n; ++pos) {
        sched_model::Insn insn =
            ctx.base_region.sched_block[static_cast<size_t>(nxt_base[static_cast<size_t>(pos)])];
        insn.luid = pos;
        nxt_seq.push_back(std::move(insn));
      }
      if (sched_model::BuildInvertedRegDeadSeedOrderInBase(nxt_seq, prologue_end, epilogue_begin,
                                                           ctx.facts_s2, ctx.mm)
              .has_value()) {
        return false;
      }
      std::vector<sched_model::Insn> nxt_body;
      nxt_body.reserve(static_cast<size_t>(body_len));
      for (int pos = prologue_end; pos < epilogue_begin; ++pos) {
        sched_model::Insn insn = nxt_seq[static_cast<size_t>(pos)];
        insn.luid = pos - prologue_end;
        nxt_body.push_back(std::move(insn));
      }
      sched_model::Sched1ProjectionContext nxt_ctx = ctx.proj_ctx;
      nxt_ctx.excluded_prologue_body_indices = sched_model::FindInterleavedPrologueSaveBodyIndices(
          nxt_seq, ctx.bounds, ctx.block_idx, ctx.mm);
      sched_model::Sched1ProjectionView nxt_view = sched_model::ProjectPostReloadBlockToSched1View(
          nxt_body, ctx.mm, ctx.live_at_end_s2, nxt_ctx);
      if (IsSched1ViewCommittedAchievable(nxt_view, ctx.mm)) {
        ApplyReorderedSchedRegion(out_blk, ctx.base_region, nxt_base);
        return true;
      }
      cur_rep_base = std::move(nxt_base);
      cur_rep_seq = std::move(nxt_seq);
      cur_rep_view = std::move(nxt_view);
      cur_rep_excl = std::move(nxt_ctx.excluded_prologue_body_indices);
      return false;
    };
    for (int r = 0; r < 4; ++r) {
      std::vector<int> pref_target;
      if (!LiftSched1ViewToPreferredTarget(ctx, cur_rep_base, cur_rep_view, cur_rep_excl, {},
                                           &pref_target)) {
        break;
      }
      if (eval_rep_pref(pref_target)) {
        return true;
      }
    }
    const std::vector<int> snap_base = cur_rep_base;
    const std::vector<sched_model::Insn> snap_seq = cur_rep_seq;
    const sched_model::Sched1ProjectionView snap_view = cur_rep_view;
    const absl::btree_set<int> snap_excl = cur_rep_excl;
    const std::vector<std::pair<int, int>> rep_s2_edges = sched_model::ExtractCoreSched2Edges(
        snap_seq, prologue_end, epilogue_begin, snap_view, ctx.facts_s2, ctx.mm);
    std::vector<int> snap_to_target(static_cast<size_t>(ctx.n), -1);
    for (int pos = 0; pos < ctx.n; ++pos) {
      snap_to_target[static_cast<size_t>(pos)] =
          ctx.base_to_target[static_cast<size_t>(snap_base[static_cast<size_t>(pos)])];
    }
    const std::vector<std::pair<int, int>> rep_s2_replay_edges =
        sched_model::ExtractCoreSched2ReplayEdges(
            ctx.target_region.sched_block, snap_to_target, prologue_end, epilogue_begin, snap_view,
            ctx.facts_s2, ctx.mm, ctx.live_at_end_s2, /*preserve_reg_dead_reader_order=*/true);
    std::vector<std::vector<int>> alt_orders = sched_model::CollectSched1TieFlipCoreOrders(
        snap_view, ctx.mm, /*max_orders=*/12, rep_s2_edges, rep_s2_replay_edges);
    for (std::vector<int>& ord :
         sched_model::CollectSched1SunkConsumerHoistCoreOrders(snap_view, ctx.mm,
                                                               /*max_orders=*/8)) {
      alt_orders.push_back(std::move(ord));
    }
    for (const std::vector<int>& alt_ord : alt_orders) {
      std::vector<int> pref_target;
      if (!LiftSched1ViewToPreferredTarget(ctx, snap_base, snap_view, snap_excl, {}, &pref_target,
                                           alt_ord)) {
        continue;
      }
      if (eval_rep_pref(pref_target)) {
        return true;
      }
    }
  }
  return false;
}

struct Stage3ResidualState {
  int s1_diffs = std::numeric_limits<int>::max();
  std::vector<int> to_base;
  std::vector<sched_model::Insn> seq;
  sched_model::Sched1ProjectionView view;
  absl::btree_set<int> excluded;
  std::vector<int> extra_pinned;
};

int CountSched1ViewOrderDiffs(const sched_model::Sched1ProjectionView& view,
                              const sched_model::MachineModel& mm) {
  const std::vector<int> ord = sched_model::ScheduleSched1ViewCoreOrder(view, mm);
  if (ord.size() != view.core_insns.size()) {
    return static_cast<int>(view.core_insns.size());
  }
  int diffs = 0;
  for (int i = 0; i < static_cast<int>(ord.size()); ++i) {
    if (ord[static_cast<size_t>(i)] != i) {
      ++diffs;
    }
  }
  return diffs;
}

// Refines a single candidate target preference `init_pref_in_target` through up
// to 4 rounds of exact `kSched2` inversion (`InvertBlockOrder`), post-reload
// safety (`PreservesPostReloadOrderSafety`), and `kSched1` achievability
// (`sched.c:schedule_block`). Commits to `*out_blk` on first 3-gate hit, or
// records the lowest-residual state in `*best_residual` when `record_best` is set.
bool RefineStage3TargetPrefForBlock(const Stage3Sched1PreimageContext& ctx,
                                    const std::vector<int>& init_pref_in_target,
                                    bool hoist_displaced_b0_args, bool allow_relaxed,
                                    bool record_best,
                                    absl::btree_set<std::vector<int>>* active_tried_prefs,
                                    Stage3ResidualState* best_residual, RtlBasicBlock* out_blk) {
  const int n = ctx.n;
  const int prologue_end = ctx.bounds.prologue_end;
  const int epilogue_begin = ctx.bounds.epilogue_begin;
  const int body_len = epilogue_begin - prologue_end;

  std::vector<int> seed_to_base;
  sched_model::Sched1ProjectionView seed_view;
  absl::btree_set<int> seed_excluded;
  std::vector<int> seed_extra_pinned;
  std::vector<int> preferred_in_target = init_pref_in_target;
  constexpr int kMaxSeedRefineRounds = 4;
  for (int sround = 0; sround < kMaxSeedRefineRounds; ++sround) {
    if (sround > 0 && !LiftSched1ViewToPreferredTarget(ctx, seed_to_base, seed_view, seed_excluded,
                                                       seed_extra_pinned, &preferred_in_target)) {
      break;
    }
    if (!active_tried_prefs->insert(preferred_in_target).second) {
      break;
    }
    const std::optional<std::vector<int>> cand_in_target = sched_model::InvertBlockOrder(
        ctx.target_region.sched_block, ctx.facts_s2, ctx.mm, sched_model::Phase::kSched2,
        ctx.live_at_end_s2, preferred_in_target, ctx.reload_adjacent);
    if (!cand_in_target.has_value()) {
      break;
    }
    std::vector<int> cand_in_base(static_cast<size_t>(n));
    bool differs_from_base = false;
    for (int pos = 0; pos < n; ++pos) {
      const int bi =
          ctx.target_to_base[static_cast<size_t>((*cand_in_target)[static_cast<size_t>(pos)])];
      cand_in_base[static_cast<size_t>(pos)] = bi;
      if (bi != pos) {
        differs_from_base = true;
      }
    }
    if (!differs_from_base) {
      break;
    }
    const bool strict_safety_ok = sched_model::PreservesPostReloadOrderSafety(
        ctx.base_region.sched_block, cand_in_base, prologue_end, epilogue_begin, ctx.live_at_end_s2,
        ctx.cfg_ctx.cfg_copy_pairs, ctx.facts_s2, ctx.mm,
        /*allow_pure_reader_reg_dead_transfer=*/false, ctx.cfg_ctx.stack_layout,
        ctx.proj_ctx.excluded_prologue_body_indices, ctx.allow_moved_store_load_equiv_invalidation);
    if (!strict_safety_ok &&
        (!allow_relaxed ||
         !sched_model::PreservesPostReloadOrderSafety(
             ctx.base_region.sched_block, cand_in_base, prologue_end, epilogue_begin,
             ctx.live_at_end_s2, ctx.cfg_ctx.cfg_copy_pairs, ctx.facts_s2, ctx.mm,
             /*allow_pure_reader_reg_dead_transfer=*/true, ctx.cfg_ctx.stack_layout,
             ctx.proj_ctx.excluded_prologue_body_indices,
             ctx.allow_moved_store_load_equiv_invalidation))) {
      break;
    }
    std::vector<sched_model::Insn> cand_seq;
    cand_seq.reserve(static_cast<size_t>(n));
    for (int pos = 0; pos < n; ++pos) {
      sched_model::Insn insn =
          ctx.base_region.sched_block[static_cast<size_t>(cand_in_base[static_cast<size_t>(pos)])];
      insn.luid = pos;
      cand_seq.push_back(std::move(insn));
    }
    std::vector<sched_model::Insn> cand_body;
    cand_body.reserve(static_cast<size_t>(body_len));
    for (int pos = prologue_end; pos < epilogue_begin; ++pos) {
      sched_model::Insn insn = cand_seq[static_cast<size_t>(pos)];
      insn.luid = pos - prologue_end;
      cand_body.push_back(std::move(insn));
    }
    sched_model::Sched1ProjectionContext cand_proj_ctx = ctx.proj_ctx;
    cand_proj_ctx.excluded_prologue_body_indices =
        sched_model::FindInterleavedPrologueSaveBodyIndices(cand_seq, ctx.bounds, ctx.block_idx,
                                                            ctx.mm);
    sched_model::Sched1ProjectionView cand_view = sched_model::ProjectPostReloadBlockToSched1View(
        cand_body, ctx.mm, ctx.live_at_end_s2, cand_proj_ctx);
    const bool is_ach_cand = IsSched1ViewCommittedAchievable(cand_view, ctx.mm);
    if (is_ach_cand && TryCommitAchievableSched1Candidate(ctx, cand_in_base, cand_seq,
                                                          strict_safety_ok, out_blk)) {
      return true;
    }
    seed_to_base = std::move(cand_in_base);
    seed_excluded = std::move(cand_proj_ctx.excluded_prologue_body_indices);
    seed_view = std::move(cand_view);
    if (hoist_displaced_b0_args && ctx.block_idx == 0) {
      seed_extra_pinned = sched_model::CollectDisplacedBlock0EntryArgCopyBodyIndices(
          cand_body, seed_view, seed_excluded, ctx.mm, ctx.fp_needed);
    }
    if (record_best && best_residual != nullptr && seed_view.core_insns.size() > 1) {
      const int nd = CountSched1ViewOrderDiffs(seed_view, ctx.mm);
      if (nd > 0 && nd < best_residual->s1_diffs) {
        best_residual->s1_diffs = nd;
        best_residual->to_base = seed_to_base;
        best_residual->seq = std::move(cand_seq);
        best_residual->view = seed_view;
        best_residual->excluded = seed_excluded;
        best_residual->extra_pinned = seed_extra_pinned;
      }
    }
  }
  return false;
}

// Explores `sched.c:1704` call-hoist candidates, equal-priority `kSched1`
// tie-flip orders (`sched.c:2385-2429`), and sunk-consumer hoist descents for
// `TrySelectSched1AchievablePreimageForBlock`.
bool RunStage3TieFlipAndHoistSearch(
    const Stage3Sched1PreimageContext& ctx, const std::vector<sched_model::Insn>& base_body,
    const sched_model::Sched1ProjectionView& base_view, const std::vector<int>& cur_to_base,
    const sched_model::Sched1ProjectionView& cur_view, const absl::btree_set<int>& cur_excluded,
    bool hoist_displaced_b0_args, bool allow_relaxed,
    absl::btree_set<std::vector<int>>* active_tried_prefs, RtlBasicBlock* out_blk) {
  const int n = ctx.n;
  const int prologue_end = ctx.bounds.prologue_end;
  const int epilogue_begin = ctx.bounds.epilogue_begin;
  const int body_len = epilogue_begin - prologue_end;

  std::vector<int> extra_pinned;
  if (hoist_displaced_b0_args && ctx.block_idx == 0) {
    std::vector<sched_model::Insn> cur_body;
    cur_body.reserve(static_cast<size_t>(body_len));
    for (int pos = prologue_end; pos < epilogue_begin; ++pos) {
      sched_model::Insn insn =
          ctx.base_region.sched_block[static_cast<size_t>(cur_to_base[static_cast<size_t>(pos)])];
      insn.luid = pos - prologue_end;
      cur_body.push_back(std::move(insn));
    }
    extra_pinned = sched_model::CollectDisplacedBlock0EntryArgCopyBodyIndices(
        cur_body, cur_view, cur_excluded, ctx.mm, ctx.fp_needed);
  }
  std::vector<sched_model::Insn> cur_seq_for_edges;
  cur_seq_for_edges.reserve(static_cast<size_t>(n));
  for (int pos = 0; pos < n; ++pos) {
    sched_model::Insn insn =
        ctx.base_region.sched_block[static_cast<size_t>(cur_to_base[static_cast<size_t>(pos)])];
    insn.luid = pos;
    cur_seq_for_edges.push_back(std::move(insn));
  }

  const int cur_s1_diffs = CountSched1ViewOrderDiffs(cur_view, ctx.mm);
  Stage3ResidualState best_residual;

  // (a) Hoist callee-saved insns sunk across a call (`sched.c:1704, 2223-2244`).
  for (const std::vector<int>& hoist_in_cur : sched_model::CollectSched1704CallHoistCandidatePrefs(
           cur_seq_for_edges, prologue_end, epilogue_begin, cur_view, ctx.facts_s2, ctx.mm)) {
    std::vector<int> hoist_in_target(static_cast<size_t>(n));
    for (int pos = 0; pos < n; ++pos) {
      hoist_in_target[static_cast<size_t>(pos)] = ctx.base_to_target[static_cast<size_t>(
          cur_to_base[static_cast<size_t>(hoist_in_cur[static_cast<size_t>(pos)])])];
    }
    if (RefineStage3TargetPrefForBlock(ctx, hoist_in_target, hoist_displaced_b0_args, allow_relaxed,
                                       /*record_best=*/true, active_tried_prefs, &best_residual,
                                       out_blk)) {
      return true;
    }
  }

  auto run_tie_flips_on_state =
      [&](const std::vector<int>& st_to_base, const std::vector<sched_model::Insn>& st_seq,
          const sched_model::Sched1ProjectionView& st_view, const absl::btree_set<int>& st_excluded,
          const std::vector<int>& st_extra_pinned, int max_orders, bool record_best) -> bool {
    const std::vector<std::pair<int, int>> core_s2_edges = sched_model::ExtractCoreSched2Edges(
        st_seq, prologue_end, epilogue_begin, st_view, ctx.facts_s2, ctx.mm);
    std::vector<int> st_to_target(static_cast<size_t>(n), -1);
    for (int pos = 0; pos < n; ++pos) {
      st_to_target[static_cast<size_t>(pos)] =
          ctx.base_to_target[static_cast<size_t>(st_to_base[static_cast<size_t>(pos)])];
    }
    const std::vector<std::pair<int, int>> core_s2_replay_edges =
        sched_model::ExtractCoreSched2ReplayEdges(
            ctx.target_region.sched_block, st_to_target, prologue_end, epilogue_begin, st_view,
            ctx.facts_s2, ctx.mm, ctx.live_at_end_s2,
            /*preserve_reg_dead_reader_order=*/!allow_relaxed);
    const std::vector<std::vector<int>> tie_flip_orders =
        sched_model::CollectSched1TieFlipCoreOrders(st_view, ctx.mm, max_orders, core_s2_edges,
                                                    core_s2_replay_edges);
    for (const std::vector<int>& alt_s1_order : tie_flip_orders) {
      std::vector<int> preferred_in_target;
      if (!LiftSched1ViewToPreferredTarget(ctx, st_to_base, st_view, st_excluded, st_extra_pinned,
                                           &preferred_in_target, alt_s1_order)) {
        continue;
      }
      if (RefineStage3TargetPrefForBlock(ctx, preferred_in_target, hoist_displaced_b0_args,
                                         allow_relaxed, record_best, active_tried_prefs,
                                         &best_residual, out_blk)) {
        return true;
      }
    }
    return false;
  };

  if (run_tie_flips_on_state(cur_to_base, cur_seq_for_edges, cur_view, cur_excluded, extra_pinned,
                             /*max_orders=*/24, /*record_best=*/true)) {
    return true;
  }

  bool cur_differs_from_base = false;
  for (int pos = 0; pos < n; ++pos) {
    if (cur_to_base[static_cast<size_t>(pos)] != pos) {
      cur_differs_from_base = true;
      break;
    }
  }
  if (cur_differs_from_base) {
    std::vector<int> id_to_base(static_cast<size_t>(n));
    std::vector<sched_model::Insn> id_seq;
    id_seq.reserve(static_cast<size_t>(n));
    for (int pos = 0; pos < n; ++pos) {
      id_to_base[static_cast<size_t>(pos)] = pos;
      sched_model::Insn insn = ctx.base_region.sched_block[static_cast<size_t>(pos)];
      insn.luid = pos;
      id_seq.push_back(std::move(insn));
    }
    std::vector<int> base_extra_pinned;
    if (hoist_displaced_b0_args && ctx.block_idx == 0) {
      base_extra_pinned = sched_model::CollectDisplacedBlock0EntryArgCopyBodyIndices(
          base_body, base_view, ctx.proj_ctx.excluded_prologue_body_indices, ctx.mm, ctx.fp_needed);
    }
    if (run_tie_flips_on_state(id_to_base, id_seq, base_view,
                               ctx.proj_ctx.excluded_prologue_body_indices, base_extra_pinned,
                               /*max_orders=*/24, /*record_best=*/true)) {
      return true;
    }
  }

  auto run_sunk_consumer_hoists_on_state =
      [&](const std::vector<int>& st_to_base, const sched_model::Sched1ProjectionView& st_view,
          const absl::btree_set<int>& st_excluded, const std::vector<int>& st_extra_pinned,
          int max_orders, bool record_best) -> bool {
    const std::vector<std::vector<int>> hoist_orders =
        sched_model::CollectSched1SunkConsumerHoistCoreOrders(st_view, ctx.mm, max_orders);
    for (const std::vector<int>& alt_s1_order : hoist_orders) {
      std::vector<int> preferred_in_target;
      if (!LiftSched1ViewToPreferredTarget(ctx, st_to_base, st_view, st_excluded, st_extra_pinned,
                                           &preferred_in_target, alt_s1_order)) {
        continue;
      }
      if (RefineStage3TargetPrefForBlock(ctx, preferred_in_target, hoist_displaced_b0_args,
                                         allow_relaxed, record_best, active_tried_prefs,
                                         &best_residual, out_blk)) {
        return true;
      }
    }
    return false;
  };

  if (best_residual.s1_diffs < cur_s1_diffs && !best_residual.to_base.empty()) {
    for (int descent = 0; descent < 5; ++descent) {
      const auto snap_h = best_residual;
      if (run_sunk_consumer_hoists_on_state(snap_h.to_base, snap_h.view, snap_h.excluded,
                                            snap_h.extra_pinned, /*max_orders=*/12,
                                            /*record_best=*/true)) {
        return true;
      }
      const auto snap_t = best_residual;
      if (run_tie_flips_on_state(snap_t.to_base, snap_t.seq, snap_t.view, snap_t.excluded,
                                 snap_t.extra_pinned, /*max_orders=*/12,
                                 /*record_best=*/true)) {
        return true;
      }
      if (best_residual.s1_diffs >= snap_h.s1_diffs) {
        break;
      }
    }
  } else if (cur_s1_diffs > 0) {
    if (run_sunk_consumer_hoists_on_state(cur_to_base, cur_view, cur_excluded, extra_pinned,
                                          /*max_orders=*/12, /*record_best=*/false)) {
      return true;
    }
  }
  return false;
}

// Runs fixed-point Stage 3 (`kSched2`) -> Stage 6 (`kSched1`) preimage search
// from `initial_seed` (or `base_view` when null), optionally continuing into
// `RunStage3TieFlipAndHoistSearch`.
bool RunStage3FixedPointSearch(const Stage3Sched1PreimageContext& ctx,
                               const std::vector<sched_model::Insn>& base_body,
                               const sched_model::Sched1ProjectionView& base_view,
                               bool hoist_displaced_b0_args, bool run_tie_flips,
                               const std::vector<int>* initial_seed, bool use_closest_s1,
                               absl::btree_set<std::vector<int>>* shared_tried_prefs,
                               RtlBasicBlock* out_blk) {
  const int n = ctx.n;
  const int prologue_end = ctx.bounds.prologue_end;
  const int epilogue_begin = ctx.bounds.epilogue_begin;
  const int body_len = epilogue_begin - prologue_end;
  const bool allow_relaxed = (initial_seed != nullptr);
  absl::btree_set<std::vector<int>> local_tried_prefs;
  absl::btree_set<std::vector<int>>& active_tried_prefs =
      allow_relaxed ? local_tried_prefs : *shared_tried_prefs;

  std::vector<int> cur_to_base(static_cast<size_t>(n));
  sched_model::Sched1ProjectionView cur_view = base_view;
  absl::btree_set<int> cur_excluded = ctx.proj_ctx.excluded_prologue_body_indices;
  if (initial_seed != nullptr && static_cast<int>(initial_seed->size()) == n) {
    cur_to_base = *initial_seed;
    std::vector<sched_model::Insn> seed_seq;
    seed_seq.reserve(static_cast<size_t>(n));
    for (int pos = 0; pos < n; ++pos) {
      sched_model::Insn insn =
          ctx.base_region.sched_block[static_cast<size_t>(cur_to_base[static_cast<size_t>(pos)])];
      insn.luid = pos;
      seed_seq.push_back(std::move(insn));
    }
    std::vector<sched_model::Insn> seed_body;
    seed_body.reserve(static_cast<size_t>(body_len));
    for (int pos = prologue_end; pos < epilogue_begin; ++pos) {
      sched_model::Insn insn = seed_seq[static_cast<size_t>(pos)];
      insn.luid = pos - prologue_end;
      seed_body.push_back(std::move(insn));
    }
    sched_model::Sched1ProjectionContext seed_proj_ctx = ctx.proj_ctx;
    seed_proj_ctx.excluded_prologue_body_indices =
        sched_model::FindInterleavedPrologueSaveBodyIndices(seed_seq, ctx.bounds, ctx.block_idx,
                                                            ctx.mm);
    cur_excluded = seed_proj_ctx.excluded_prologue_body_indices;
    cur_view = sched_model::ProjectPostReloadBlockToSched1View(seed_body, ctx.mm,
                                                               ctx.live_at_end_s2, seed_proj_ctx);
    if (cur_view.core_insns.size() <= 1) {
      return false;
    }
  } else {
    for (int i = 0; i < n; ++i) {
      cur_to_base[static_cast<size_t>(i)] = i;
    }
  }

  constexpr int kMaxFixedPointRounds = 4;
  for (int round = 0; round < kMaxFixedPointRounds; ++round) {
    std::vector<int> extra_pinned;
    if (hoist_displaced_b0_args && ctx.block_idx == 0) {
      std::vector<sched_model::Insn> cur_body;
      cur_body.reserve(static_cast<size_t>(body_len));
      for (int pos = prologue_end; pos < epilogue_begin; ++pos) {
        sched_model::Insn insn =
            ctx.base_region.sched_block[static_cast<size_t>(cur_to_base[static_cast<size_t>(pos)])];
        insn.luid = pos - prologue_end;
        cur_body.push_back(std::move(insn));
      }
      extra_pinned = sched_model::CollectDisplacedBlock0EntryArgCopyBodyIndices(
          cur_body, cur_view, cur_excluded, ctx.mm, ctx.fp_needed);
      if (round == 0 && extra_pinned.empty()) {
        return false;
      }
    }
    std::vector<int> closest_s1;
    if (use_closest_s1) {
      closest_s1 = sched_model::ScheduleClosestSched1CoreOrder(cur_view, ctx.mm);
    }
    std::vector<int> preferred_in_target;
    if (!LiftSched1ViewToPreferredTarget(ctx, cur_to_base, cur_view, cur_excluded, extra_pinned,
                                         &preferred_in_target, closest_s1)) {
      break;
    }
    if ((!run_tie_flips || allow_relaxed) &&
        !active_tried_prefs.insert(preferred_in_target).second) {
      break;
    }
    const std::optional<std::vector<int>> cand_in_target = sched_model::InvertBlockOrder(
        ctx.target_region.sched_block, ctx.facts_s2, ctx.mm, sched_model::Phase::kSched2,
        ctx.live_at_end_s2, preferred_in_target, ctx.reload_adjacent);
    if (!cand_in_target.has_value()) {
      break;
    }
    std::vector<int> cand_in_base(static_cast<size_t>(n));
    bool differs_from_base = false;
    for (int pos = 0; pos < n; ++pos) {
      const int bi =
          ctx.target_to_base[static_cast<size_t>((*cand_in_target)[static_cast<size_t>(pos)])];
      cand_in_base[static_cast<size_t>(pos)] = bi;
      if (bi != pos) {
        differs_from_base = true;
      }
    }
    if (!differs_from_base) {
      break;
    }
    const bool strict_safety_ok = sched_model::PreservesPostReloadOrderSafety(
        ctx.base_region.sched_block, cand_in_base, prologue_end, epilogue_begin, ctx.live_at_end_s2,
        ctx.cfg_ctx.cfg_copy_pairs, ctx.facts_s2, ctx.mm,
        /*allow_pure_reader_reg_dead_transfer=*/false, ctx.cfg_ctx.stack_layout,
        ctx.proj_ctx.excluded_prologue_body_indices, ctx.allow_moved_store_load_equiv_invalidation);
    if (!strict_safety_ok &&
        (!allow_relaxed ||
         !sched_model::PreservesPostReloadOrderSafety(
             ctx.base_region.sched_block, cand_in_base, prologue_end, epilogue_begin,
             ctx.live_at_end_s2, ctx.cfg_ctx.cfg_copy_pairs, ctx.facts_s2, ctx.mm,
             /*allow_pure_reader_reg_dead_transfer=*/true, ctx.cfg_ctx.stack_layout,
             ctx.proj_ctx.excluded_prologue_body_indices,
             ctx.allow_moved_store_load_equiv_invalidation))) {
      break;
    }
    std::vector<sched_model::Insn> cand_seq;
    cand_seq.reserve(static_cast<size_t>(n));
    for (int pos = 0; pos < n; ++pos) {
      sched_model::Insn insn =
          ctx.base_region.sched_block[static_cast<size_t>(cand_in_base[static_cast<size_t>(pos)])];
      insn.luid = pos;
      cand_seq.push_back(std::move(insn));
    }
    std::vector<sched_model::Insn> cand_body;
    cand_body.reserve(static_cast<size_t>(body_len));
    for (int pos = prologue_end; pos < epilogue_begin; ++pos) {
      sched_model::Insn insn = cand_seq[static_cast<size_t>(pos)];
      insn.luid = pos - prologue_end;
      cand_body.push_back(std::move(insn));
    }
    sched_model::Sched1ProjectionContext cand_proj_ctx = ctx.proj_ctx;
    cand_proj_ctx.excluded_prologue_body_indices =
        sched_model::FindInterleavedPrologueSaveBodyIndices(cand_seq, ctx.bounds, ctx.block_idx,
                                                            ctx.mm);
    sched_model::Sched1ProjectionView cand_view = sched_model::ProjectPostReloadBlockToSched1View(
        cand_body, ctx.mm, ctx.live_at_end_s2, cand_proj_ctx);
    if (cand_view.core_insns.size() <= 1) {
      break;
    }
    if (IsSched1ViewCommittedAchievable(cand_view, ctx.mm) &&
        TryCommitAchievableSched1Candidate(ctx, cand_in_base, cand_seq, strict_safety_ok,
                                           out_blk)) {
      return true;
    }
    cur_to_base = std::move(cand_in_base);
    cur_excluded = std::move(cand_proj_ctx.excluded_prologue_body_indices);
    cur_view = std::move(cand_view);
  }

  if (!run_tie_flips) {
    return false;
  }
  return RunStage3TieFlipAndHoistSearch(ctx, base_body, base_view, cur_to_base, cur_view,
                                        cur_excluded, hoist_displaced_b0_args, allow_relaxed,
                                        &active_tried_prefs, out_blk);
}

// Verifies an inverted-`REG_DEAD` seed (`sched.c:2872-2906, 3415-3611`) under
// exact `kSched2` replay and `PreservesPostReloadOrderSafety`; commits directly
// if `kSched1`-achievable or appends to `*verified_reg_dead_seeds` for refinement.
bool TryInvertedRegDeadSeedForBlock(const Stage3Sched1PreimageContext& ctx,
                                    const std::vector<int>& seed_in_base,
                                    std::vector<std::vector<int>>* verified_reg_dead_seeds,
                                    RtlBasicBlock* out_blk) {
  const int n = ctx.n;
  const int prologue_end = ctx.bounds.prologue_end;
  const int epilogue_begin = ctx.bounds.epilogue_begin;
  const int body_len = epilogue_begin - prologue_end;

  std::vector<int> preferred_in_target(static_cast<size_t>(n));
  for (int pos = 0; pos < n; ++pos) {
    preferred_in_target[static_cast<size_t>(pos)] =
        ctx.base_to_target[static_cast<size_t>(seed_in_base[static_cast<size_t>(pos)])];
  }
  const std::optional<std::vector<int>> cand_in_target = sched_model::InvertBlockOrder(
      ctx.target_region.sched_block, ctx.facts_s2, ctx.mm, sched_model::Phase::kSched2,
      ctx.live_at_end_s2, preferred_in_target, ctx.reload_adjacent);
  if (!cand_in_target.has_value()) {
    return false;
  }
  std::vector<int> cand_in_base(static_cast<size_t>(n));
  for (int pos = 0; pos < n; ++pos) {
    cand_in_base[static_cast<size_t>(pos)] =
        ctx.target_to_base[static_cast<size_t>((*cand_in_target)[static_cast<size_t>(pos)])];
  }
  std::vector<sched_model::Insn> cand_seq;
  cand_seq.reserve(static_cast<size_t>(n));
  for (int pos = 0; pos < n; ++pos) {
    sched_model::Insn insn =
        ctx.base_region.sched_block[static_cast<size_t>(cand_in_base[static_cast<size_t>(pos)])];
    insn.luid = pos;
    cand_seq.push_back(std::move(insn));
  }
  if (sched_model::BuildInvertedRegDeadSeedOrderInBase(cand_seq, prologue_end, epilogue_begin,
                                                       ctx.facts_s2, ctx.mm)
          .has_value()) {
    return false;
  }
  if (!sched_model::PreservesPostReloadOrderSafety(
          ctx.base_region.sched_block, cand_in_base, prologue_end, epilogue_begin,
          ctx.live_at_end_s2, ctx.cfg_ctx.cfg_copy_pairs, ctx.facts_s2, ctx.mm,
          /*allow_pure_reader_reg_dead_transfer=*/false, ctx.cfg_ctx.stack_layout,
          ctx.proj_ctx.excluded_prologue_body_indices,
          ctx.allow_moved_store_load_equiv_invalidation)) {
    return false;
  }
  std::vector<sched_model::Insn> cand_body;
  cand_body.reserve(static_cast<size_t>(body_len));
  for (int pos = prologue_end; pos < epilogue_begin; ++pos) {
    sched_model::Insn insn = cand_seq[static_cast<size_t>(pos)];
    insn.luid = pos - prologue_end;
    cand_body.push_back(std::move(insn));
  }
  sched_model::Sched1ProjectionContext cand_proj_ctx = ctx.proj_ctx;
  cand_proj_ctx.excluded_prologue_body_indices =
      sched_model::FindInterleavedPrologueSaveBodyIndices(cand_seq, ctx.bounds, ctx.block_idx,
                                                          ctx.mm);
  sched_model::Sched1ProjectionView cand_view = sched_model::ProjectPostReloadBlockToSched1View(
      cand_body, ctx.mm, ctx.live_at_end_s2, cand_proj_ctx);
  if (!IsSched1ViewCommittedAchievable(cand_view, ctx.mm)) {
    if (std::find(verified_reg_dead_seeds->begin(), verified_reg_dead_seeds->end(), cand_in_base) ==
        verified_reg_dead_seeds->end()) {
      verified_reg_dead_seeds->push_back(std::move(cand_in_base));
    }
    return false;
  }
  ApplyReorderedSchedRegion(out_blk, ctx.base_region, cand_in_base);
  return true;
}

bool TrySelectSched1AchievablePreimageForBlock(
    RtlBasicBlock* out_blk_ptr, const RtlBasicBlock& target_blk, size_t b,
    const sched_model::MachineModel& mm, const sched_model::RegFacts& facts_s2,
    const sched_model::CfgSched1Context& cfg_ctx, const RtlControlFlowGraph& live_cfg,
    bool allow_moved_store_load_equiv_invalidation = false) {
  RtlBasicBlock& out_blk = *out_blk_ptr;
  const sched_model::ParsedSchedRegion base_region =
      sched_model::ParseBlockForSchedModel(out_blk, b, sched_model::Phase::kSched2);
  const sched_model::ParsedSchedRegion target_region =
      sched_model::ParseBlockForSchedModel(target_blk, b, sched_model::Phase::kSched2);
  if (!base_region.valid || !target_region.valid || base_region.has_mid_block_loop_barrier ||
      target_region.has_mid_block_loop_barrier) {
    return true;
  }
  const int n = static_cast<int>(base_region.sched_block.size());
  if (n <= 2 || static_cast<int>(target_region.sched_block.size()) != n) {
    return true;
  }

  absl::btree_set<int> live_at_end_s2;
  for (int succ : out_blk.successors) {
    if (const auto it = live_cfg.sideband.basic_block_live_at_start.find(succ);
        it != live_cfg.sideband.basic_block_live_at_start.end()) {
      live_at_end_s2.insert(it->second.begin(), it->second.end());
    }
  }

  // Exclude prologue prefix (block 0), interleaved block-0 prologue callee-save
  // stores (`toplev.c:3103`, `function.c:5516`, `mips.c:expand_prologue`), and
  // epilogue suffix from the `sched1` projection because `thread_prologue_and_epilogue_insns`
  // runs after `reload` and after `sched1`.
  const sched_model::PostReloadBodyBounds bounds =
      sched_model::FindPostReloadBodyBounds(base_region.sched_block, b);
  const int prologue_end = bounds.prologue_end;
  const int epilogue_begin = bounds.epilogue_begin;
  const int body_len = epilogue_begin - prologue_end;
  if (body_len <= 1) {
    return true;
  }

  std::vector<sched_model::Insn> base_body;
  base_body.reserve(static_cast<size_t>(body_len));
  for (int i = prologue_end; i < epilogue_begin; ++i) {
    sched_model::Insn insn = base_region.sched_block[static_cast<size_t>(i)];
    insn.luid = i - prologue_end;
    base_body.push_back(std::move(insn));
  }

  sched_model::Sched1ProjectionContext proj_ctx =
      sched_model::BuildSched1ProjectionContextForBlock(b, cfg_ctx);
  const bool fp_needed = !proj_ctx.stack_layout.valid || proj_ctx.stack_layout.frame_pointer_needed;
  // Stage 4 (`invert_alter_reg.cc`, `flow.c:2506-2515`) splits a hard-reg RMW
  // into distinct pseudos only when an explicit `(REG_DEAD r)` note is present
  // (either from real GCC RTL or restored at Stage 0). Never hallucinate
  // implicit post-call `combine_regs` splits here that Stage 4 will not emit.
  proj_ctx.allow_post_call_combine_regs_split = false;
  proj_ctx.excluded_prologue_body_indices =
      sched_model::FindInterleavedPrologueSaveBodyIndices(base_region.sched_block, bounds, b, mm);
  const sched_model::Sched1ProjectionView base_view =
      sched_model::ProjectPostReloadBlockToSched1View(base_body, mm, live_at_end_s2, proj_ctx);
  if (base_view.core_insns.size() <= 1) {
    return true;
  }
  // Fast path: if `Q_base`'s body is already in `Im(F_sched1)`, has no stale
  // `sched2`-inverted pure-reader `REG_DEAD` (`sched.c:2872-2906, 3415-3611`),
  // AND actually replays `target_region` under `kSched2` without a mid-block
  // deleted no-op self-move (`sched.c:4803-4818`), keep it untouched — EXCEPT
  // on block 0 when `sched2` displaced `function.c:assign_parms` entry-parameter
  // copies (`sched.c:3191-3215`) below non-copy insns (in which case we first
  // attempt to hoist them to B0 head under all three gates, falling back to
  // keeping `Q_base` if no hoisted preimage exists).
  const std::optional<std::vector<int>> inverted_reg_dead_seed =
      sched_model::BuildInvertedRegDeadSeedOrderInBase(base_region.sched_block, prologue_end,
                                                       epilogue_begin, facts_s2, mm);
  const bool base_ach = IsSched1ViewCommittedAchievable(base_view, mm);
  bool prefer_hoist_b0_arg = false;
  if (b == 0) {
    for (int rel : sched_model::CollectDisplacedBlock0EntryArgCopyBodyIndices(
             base_body, base_view, proj_ctx.excluded_prologue_body_indices, mm, fp_needed)) {
      const RtlExpr& pat = base_body[static_cast<size_t>(rel)].pn.pattern;
      if (pat.op == RtlOp::kSet && pat.children.size() == 2 &&
          ((pat.SetDest().op == RtlOp::kReg && pat.SetDest().flags.integrated) ||
           pat.SetDest().op == RtlOp::kMem)) {
        prefer_hoist_b0_arg = true;
        break;
      }
      // Mirrors `function.c:assign_parms`, `sched.c:3191-3215`,
      // `local-alloc.c:1662-1695` (`qty_sugg_compare_1`), and
      // `global.c:587-608` (`allocno_compare`): if a B0 entry-arg copy to hard
      // reg `dr` was sunk below an earlier def of a lower same-bank hard reg
      // (either both live-out, or a block-local copy sunk below an earlier
      // entry-arg copy), keeping it sunk shrinks its live length and inverts
      // allocator priority.
      if (pat.op == RtlOp::kSet && pat.children.size() == 2 && pat.SetDest().op == RtlOp::kReg) {
        const int dr = pat.SetDest().RegNo();
        const bool dr_live_out = live_at_end_s2.contains(dr);
        const bool dr_fp = (dr >= kMipsFirstFpr && dr <= kMipsLastFpr);
        for (int prev = 0; prev < rel; ++prev) {
          if (proj_ctx.excluded_prologue_body_indices.contains(prev)) continue;
          const RtlExpr& pp = base_body[static_cast<size_t>(prev)].pn.pattern;
          if (pp.IsSet() && pp.SetDest().IsHardReg()) {
            const int pr = pp.SetDest().RegNo();
            const bool pr_fp = (pr >= kMipsFirstFpr && pr <= kMipsLastFpr);
            const RtlExpr* psrc = &pp.SetSrc();
            while ((psrc->op == RtlOp::kSubreg || psrc->op == RtlOp::kSignExtend ||
                    psrc->op == RtlOp::kZeroExtend) &&
                   !psrc->children.empty()) {
              psrc = &psrc->children[0];
            }
            const bool prev_is_arg_copy =
                psrc->IsHardReg() && ((psrc->RegNo() >= sched_model::detail::kMipsArgRegFirst &&
                                       psrc->RegNo() <= sched_model::detail::kMipsArgRegLast) ||
                                      (psrc->RegNo() >= sched_model::detail::kMipsFpArgRegFirst &&
                                       psrc->RegNo() <= sched_model::detail::kMipsFpArgRegLast));
            if (pr_fp == dr_fp && pr < dr &&
                (dr_live_out ? live_at_end_s2.contains(pr) : prev_is_arg_copy)) {
              prefer_hoist_b0_arg = true;
              break;
            }
          }
        }
        if (prefer_hoist_b0_arg) break;
      }
    }
  }
  bool base_already_valid = false;
  if (!inverted_reg_dead_seed.has_value() && base_ach) {
    bool base_replays_s2 = true;
    for (int pos = 0; pos + 1 < n; ++pos) {
      if (IsSched2NoopSelfMoveInsn(base_region.sched_block[static_cast<size_t>(pos)])) {
        base_replays_s2 = false;
        break;
      }
    }
    if (base_replays_s2) {
      const sched_model::DepGraph g_base_s2 =
          sched_model::Analyze(base_region.sched_block, facts_s2, mm, sched_model::Phase::kSched2);
      const sched_model::ScheduleResult sr_base_s2 =
          sched_model::Schedule(base_region.sched_block, g_base_s2, facts_s2, mm,
                                sched_model::Phase::kSched2, live_at_end_s2);
      if (static_cast<int>(sr_base_s2.order.size()) != n) {
        base_replays_s2 = false;
      } else {
        for (int pos = 0; pos < n; ++pos) {
          if (base_region
                  .sched_block[static_cast<size_t>(sr_base_s2.order[static_cast<size_t>(pos)])]
                  .pn.pattern.ToGccPrintRtlString() !=
              target_region.sched_block[static_cast<size_t>(pos)]
                  .pn.pattern.ToGccPrintRtlString()) {
            base_replays_s2 = false;
            break;
          }
        }
      }
    }
    if (base_replays_s2) {
      if (!prefer_hoist_b0_arg) {
        return true;
      }
      base_already_valid = true;
    }
  }

  // Build bijection between `base_region.sched_block` and `target_region.sched_block`
  // by pattern + call_fusage.
  absl::btree_map<std::string, std::vector<int>> target_buckets;
  for (int t = 0; t < n; ++t) {
    target_buckets[BuildSchedModelPatternKey(target_region.sched_block[static_cast<size_t>(t)])]
        .push_back(t);
  }
  absl::btree_map<std::string, size_t> bucket_cursor;
  std::vector<int> base_to_target(static_cast<size_t>(n), -1);
  std::vector<int> target_to_base(static_cast<size_t>(n), -1);
  for (int bi = 0; bi < n; ++bi) {
    const std::string key =
        BuildSchedModelPatternKey(base_region.sched_block[static_cast<size_t>(bi)]);
    const auto it = target_buckets.find(key);
    if (it == target_buckets.end()) {
      return false;
    }
    size_t& cur = bucket_cursor[key];
    if (cur >= it->second.size()) {
      return false;
    }
    const int t = it->second[cur++];
    base_to_target[static_cast<size_t>(bi)] = t;
    target_to_base[static_cast<size_t>(t)] = bi;
  }

  // Preserve adjacent `hi`/`lo` (`64`/`65`) output-reload and stack-slot input-reload
  // pairs (`reload1.c:emit_reload_insns`) via supernode adjacency in `InvertBlockOrder`.
  std::vector<sched_model::AdjacentPair> reload_adjacent;
  for (int i = 0; i + 1 < n; ++i) {
    if (sched_model::IsAdjacentMdOutputReloadPair(
            base_region.sched_block[static_cast<size_t>(i)],
            base_region.sched_block[static_cast<size_t>(i + 1)]) ||
        sched_model::IsAdjacentReloadContiguityPair(
            base_region.sched_block[static_cast<size_t>(i)],
            base_region.sched_block[static_cast<size_t>(i + 1)], mm, cfg_ctx.stack_layout)) {
      reload_adjacent.push_back(sched_model::AdjacentPair{
          .first = base_to_target[static_cast<size_t>(i)],
          .second = base_to_target[static_cast<size_t>(i + 1)],
      });
    }
  }

  const Stage3Sched1PreimageContext stage3_ctx{
      .base_region = base_region,
      .target_region = target_region,
      .block_idx = b,
      .n = n,
      .bounds = bounds,
      .mm = mm,
      .facts_s2 = facts_s2,
      .cfg_ctx = cfg_ctx,
      .proj_ctx = proj_ctx,
      .live_at_end_s2 = live_at_end_s2,
      .base_to_target = base_to_target,
      .target_to_base = target_to_base,
      .reload_adjacent = reload_adjacent,
      .allow_moved_store_load_equiv_invalidation = allow_moved_store_load_equiv_invalidation,
      .fp_needed = fp_needed,
  };

  absl::btree_set<std::vector<int>> tried_prefs;
  auto run_fp = [&](bool hoist_b0, bool tie_flips, const std::vector<int>* seed = nullptr,
                    bool closest = false) {
    return RunStage3FixedPointSearch(stage3_ctx, base_body, base_view, hoist_b0, tie_flips, seed,
                                     closest, &tried_prefs, &out_blk);
  };
  auto refine_verified_seed = [&](const std::vector<int>& seed) {
    return run_fp(false, false, &seed) || (b == 0 && run_fp(true, false, &seed)) ||
           run_fp(false, false, &seed, true) || (b == 0 && run_fp(true, false, &seed, true)) ||
           run_fp(false, true, &seed) || (b == 0 && run_fp(true, true, &seed));
  };

  if (base_already_valid) {
    // `Q_base` already passed all three gates, but has displaced B0 entry-arg
    // copies (`sched.c:3191-3215`); try strictly hoisting them first, and keep
    // `Q_base` if no hoisted preimage passes all three gates.
    (void)(run_fp(true, false, nullptr, false) || run_fp(true, false, nullptr, true) ||
           run_fp(true, true, nullptr, false));
    return true;
  }

  std::vector<std::vector<int>> verified_reg_dead_seeds;
  bool solved = false;
  if (inverted_reg_dead_seed.has_value()) {
    solved = TryInvertedRegDeadSeedForBlock(stage3_ctx, *inverted_reg_dead_seed,
                                            &verified_reg_dead_seeds, &out_blk);
    for (const sched_model::InvertedRegDeadSeedMode alt_mode :
         {sched_model::InvertedRegDeadSeedMode::kPullBeforeDead,
          sched_model::InvertedRegDeadSeedMode::kDeferAfterReaders}) {
      if (solved) {
        break;
      }
      const std::optional<std::vector<int>> alt_seed =
          sched_model::BuildInvertedRegDeadSeedOrderInBase(base_region.sched_block, prologue_end,
                                                           epilogue_begin, facts_s2, mm, alt_mode);
      if (alt_seed.has_value() && *alt_seed != *inverted_reg_dead_seed) {
        solved = TryInvertedRegDeadSeedForBlock(stage3_ctx, *alt_seed, &verified_reg_dead_seeds,
                                                &out_blk);
      }
    }
  }
  auto run_b0_ordered = [&](bool tie_flips, bool closest) {
    if (prefer_hoist_b0_arg) {
      return run_fp(true, tie_flips, nullptr, closest) ||
             run_fp(false, tie_flips, nullptr, closest);
    }
    return run_fp(false, tie_flips, nullptr, closest) ||
           (b == 0 && run_fp(true, tie_flips, nullptr, closest));
  };
  if (!solved) {
    solved = run_b0_ordered(/*tie_flips=*/false, /*closest=*/false);
  }
  if (!solved) {
    solved = run_b0_ordered(/*tie_flips=*/false, /*closest=*/true);
  }
  if (!solved) {
    solved = run_b0_ordered(/*tie_flips=*/true, /*closest=*/false);
  }
  // When strict search cannot solve a block whose `base_region` has
  // `sched2`-inverted pure-reader `REG_DEAD` notes (e.g. multiple registers or
  // `sched.c:1704` call-sunk insns), run relaxed intermediate refinement from
  // verified inverted-`REG_DEAD` seeds and (if needed) `base_region` itself;
  // final commit still strictly enforces all four gates (`kSched2` replay,
  // strict safety, zero remaining `REG_DEAD` inversions, and
  // `IsAchievable(kSched1)`).
  for (const std::vector<int>& vseed : verified_reg_dead_seeds) {
    if (solved) {
      break;
    }
    solved = refine_verified_seed(vseed);
  }
  if (!solved && inverted_reg_dead_seed.has_value()) {
    std::vector<int> identity_seed(static_cast<size_t>(n));
    for (int pos = 0; pos < n; ++pos) {
      identity_seed[static_cast<size_t>(pos)] = pos;
    }
    solved = refine_verified_seed(identity_seed);
  }
  return solved;
}

// `caller-save.c:455-462` (`save_call_clobbered_regs`): canonicalizes
// contiguous caller-save stores immediately preceding each `CALL_INSN` (and any
// contiguous call-target input reloads emitted after them by `reload1.c:1938`)
// into ascending hard-register order when verified via `try_candidate_order`.
template <typename MatchInputReloadFn, typename TryCandidateFn>
void CanonicalizeCallerSaveStoresBeforeCalls(const std::vector<sched_model::Insn>& cur_seq,
                                             int prologue_end, int epilogue_begin,
                                             const sched_model::MachineModel& mm,
                                             const absl::btree_set<int64_t>& caller_save_offsets,
                                             MatchInputReloadFn&& match_input_reload_for_user,
                                             TryCandidateFn&& try_candidate_order) {
  const int n = static_cast<int>(cur_seq.size());
  for (int c = prologue_end + 2; c < epilogue_begin; ++c) {
    if (cur_seq[static_cast<size_t>(c)].kind != sched_model::Insn::Kind::kCall) {
      continue;
    }
    int grp_end = c;
    while (grp_end > prologue_end &&
           match_input_reload_for_user(cur_seq[static_cast<size_t>(grp_end - 1)],
                                       cur_seq[static_cast<size_t>(c)], nullptr, nullptr)) {
      --grp_end;
    }
    int grp_begin = grp_end;
    while (grp_begin > prologue_end &&
           MatchCallerSaveStoreReg(cur_seq[static_cast<size_t>(grp_begin - 1)], mm,
                                   caller_save_offsets) >= 0) {
      --grp_begin;
    }
    for (int pass = grp_begin; pass < grp_end - 1; ++pass) {
      for (int k = grp_begin; k < grp_end - 1; ++k) {
        const int ra =
            MatchCallerSaveStoreReg(cur_seq[static_cast<size_t>(k)], mm, caller_save_offsets);
        const int rb =
            MatchCallerSaveStoreReg(cur_seq[static_cast<size_t>(k + 1)], mm, caller_save_offsets);
        if (ra >= 0 && rb >= 0 && rb < ra) {
          std::vector<int> swap_cand(static_cast<size_t>(n));
          std::iota(swap_cand.begin(), swap_cand.end(), 0);
          std::swap(swap_cand[static_cast<size_t>(k)], swap_cand[static_cast<size_t>(k + 1)]);
          try_candidate_order(swap_cand, /*check_order_safety=*/false);
        }
      }
    }
  }
}

// `reload1.c:6476-6482` (`other_input_reload_insns` emitted before
// `input_reload_insns[j]`): canonicalizes adjacent independent non-constant
// input reloads feeding the same consumer `u` into ascending operand preorder
// (`FirstReadRegPreorderIndex`) when verified via `try_candidate_order`.
bool IsSubregSpillMemUseInsn(const sched_model::Insn& insn) {
  return insn.kind == sched_model::Insn::Kind::kInsn && insn.pn.pattern.op == RtlOp::kUse &&
         insn.pn.pattern.children.size() == 1 && insn.pn.pattern.children[0].op == RtlOp::kMem;
}

bool IsSubregSpillMemClobberInsn(const sched_model::Insn& insn) {
  return insn.kind == sched_model::Insn::Kind::kInsn && insn.pn.pattern.op == RtlOp::kClobber &&
         insn.pn.pattern.children.size() == 1 && insn.pn.pattern.children[0].op == RtlOp::kMem &&
         std::any_of(insn.pn.reg_notes.begin(), insn.pn.reg_notes.end(),
                     [](const RtlRegNote& rn) { return rn.kind == RtlMachineMode::kRegLibcall; });
}

template <typename MatchInputReloadFn, typename InsnTouchesRegSpanFn, typename TryCandidateFn>
void CanonicalizeInputReloadsBeforeUsers(const std::vector<sched_model::Insn>& cur_seq,
                                         int prologue_end, int epilogue_begin,
                                         MatchInputReloadFn&& match_input_reload_for_user,
                                         InsnTouchesRegSpanFn&& insn_touches_reg_span,
                                         TryCandidateFn&& try_candidate_order) {
  const int n = static_cast<int>(cur_seq.size());
  for (int u = prologue_end + 2; u < epilogue_begin; ++u) {
    int grp_begin = u;
    while (grp_begin > prologue_end &&
           match_input_reload_for_user(cur_seq[static_cast<size_t>(grp_begin - 1)],
                                       cur_seq[static_cast<size_t>(u)], nullptr, nullptr)) {
      --grp_begin;
    }
    if (u - grp_begin < 2) {
      continue;
    }
    for (int pass = grp_begin; pass < u - 1; ++pass) {
      for (int k = grp_begin; k < u - 1; ++k) {
        int ra = -1, nra = 0, rb = -1, nrb = 0;
        if (!match_input_reload_for_user(cur_seq[static_cast<size_t>(k)],
                                         cur_seq[static_cast<size_t>(u)], &ra, &nra) ||
            !match_input_reload_for_user(cur_seq[static_cast<size_t>(k + 1)],
                                         cur_seq[static_cast<size_t>(u)], &rb, &nrb)) {
          continue;
        }
        if (cur_seq[static_cast<size_t>(k)].pn.pattern.SetSrc().op == RtlOp::kConstDouble ||
            cur_seq[static_cast<size_t>(k + 1)].pn.pattern.SetSrc().op == RtlOp::kConstDouble) {
          continue;
        }
        if (ra < rb + nrb && rb < ra + nra) {
          continue;
        }
        if (insn_touches_reg_span(cur_seq[static_cast<size_t>(k + 1)], ra, nra) ||
            insn_touches_reg_span(cur_seq[static_cast<size_t>(k)], rb, nrb)) {
          continue;
        }
        absl::btree_set<int> words_a;
        for (int w = 0; w < nra; ++w) {
          words_a.insert(ra + w);
        }
        absl::btree_set<int> words_b;
        for (int w = 0; w < nrb; ++w) {
          words_b.insert(rb + w);
        }
        const int idx_a =
            FirstReadRegPreorderIndex(cur_seq[static_cast<size_t>(u)].pn.pattern, words_a);
        const int idx_b =
            FirstReadRegPreorderIndex(cur_seq[static_cast<size_t>(u)].pn.pattern, words_b);
        if (idx_a >= 0 && idx_b >= 0 && idx_b < idx_a) {
          std::vector<int> swap_cand(static_cast<size_t>(n));
          std::iota(swap_cand.begin(), swap_cand.end(), 0);
          std::swap(swap_cand[static_cast<size_t>(k)], swap_cand[static_cast<size_t>(k + 1)]);
          // Swapping two independent input reloads in `u`'s contiguous prefix
          // preserves reload contiguity (`reload1.c:6481`), so verify exact
          // forward `kSched2` replay and `IsAchievable(kSched1)` directly.
          try_candidate_order(swap_cand, /*check_order_safety=*/false);
        }
      }
    }
  }

  // Mirrors `reload1.c:2928-2934` (`eliminate_regs` `case SUBREG`) and
  // `optabs.c:2485-2498` (`emit_no_conflict_block`): re-sink any
  // `sched2`-hoisted `(use (mem:M [sp+off]))`, then any hoisted spilled
  // `(clobber (mem:M [sp+off])) (REG_LIBCALL)`, immediately before its matching
  // `(use (mem:M [sp+off]))` or next narrowed subreg access (and any preceding
  // input reload or output-reload producer).
  for (int phase = 0; phase < 2; ++phase) {
    const bool clobber_phase = (phase == 1);
    for (int i = epilogue_begin - 1; i >= prologue_end; --i) {
      const sched_model::Insn& cur_i = cur_seq[static_cast<size_t>(i)];
      if (clobber_phase ? !IsSubregSpillMemClobberInsn(cur_i) : !IsSubregSpillMemUseInsn(cur_i)) {
        continue;
      }
      int base = -1;
      int64_t off = 0, sz = 0;
      if (!ExtractStackBaseDispMem(cur_i.pn.pattern.children[0], &base, &off, &sz) ||
          base != kMipsSpRegno || sz <= 0) {
        continue;
      }
      int sub_idx = -1;
      bool matched_use = false;
      for (int k = i + 1; k < epilogue_begin; ++k) {
        const sched_model::Insn& ki = cur_seq[static_cast<size_t>(k)];
        if (ki.kind != sched_model::Insn::Kind::kInsn) break;
        int kb = -1;
        int64_t ko = 0, ks = 0;
        if (IsSubregSpillMemUseInsn(ki) &&
            ExtractStackBaseDispMem(ki.pn.pattern.children[0], &kb, &ko, &ks) && kb == base &&
            ko == off && ks == sz) {
          if (clobber_phase) {
            sub_idx = k;
            matched_use = true;
          }
          break;
        }
        if (clobber_phase && IsSubregSpillMemClobberInsn(ki) &&
            ExtractStackBaseDispMem(ki.pn.pattern.children[0], &kb, &ko, &ks) && kb == base &&
            ko == off && ks == sz) {
          break;
        }
        bool hit_sub = false, hit_full = false;
        ki.pn.pattern.Visit([&](const RtlExpr& e) {
          int eb = -1;
          int64_t eo = 0, es = 0;
          if (e.op == RtlOp::kMem && ExtractStackBaseDispMem(e, &eb, &eo, &es) && eb == base &&
              es > 0 && eo >= off && eo + es <= off + sz) {
            if (es < sz) {
              hit_sub = true;
            } else {
              hit_full = true;
            }
          }
        });
        if (hit_sub) {
          sub_idx = k;
          break;
        }
        if (hit_full) break;
      }
      if (sub_idx < 0) continue;
      int target = sub_idx;
      if (!matched_use) {
        while (target > i + 1 && match_input_reload_for_user(
                                     cur_seq[static_cast<size_t>(target - 1)],
                                     cur_seq[static_cast<size_t>(sub_idx)], nullptr, nullptr)) {
          --target;
        }
        if (target == sub_idx) {
          const int prod = (target == i + 1) ? (i - 1) : (target - 1);
          if (prod >= prologue_end) {
            const RtlExpr& sp = cur_seq[static_cast<size_t>(sub_idx)].pn.pattern;
            const RtlExpr& pp = cur_seq[static_cast<size_t>(prod)].pn.pattern;
            if (sp.op == RtlOp::kSet && sp.children.size() == 2 && sp.SetDest().IsMem() &&
                sp.SetSrc().IsHardReg() && pp.op == RtlOp::kSet && pp.children.size() == 2 &&
                pp.SetDest().IsHardReg() && pp.SetDest().RegNo() == sp.SetSrc().RegNo() &&
                !pp.SetSrc().IsReg() && !pp.SetSrc().IsMem()) {
              target = prod;
            }
          }
        }
      }
      if (target == i + 1 || target == i) continue;
      std::vector<int> cand(static_cast<size_t>(n));
      std::iota(cand.begin(), cand.end(), 0);
      if (target > i + 1) {
        std::rotate(cand.begin() + i, cand.begin() + i + 1, cand.begin() + target);
      } else {
        std::rotate(cand.begin() + target, cand.begin() + i, cand.begin() + i + 1);
      }
      try_candidate_order(cand, /*check_order_safety=*/false);
    }
  }
}

// Single reverse pass sinking each caller-save restore immediately before its
// first post-call consumer (preceding contiguous input reloads and
// `reload1.c:2928-2934` `(use (mem ...))` markers, per `caller-save.c:410-411,
// 573-629` and `reload1.c:1906, 1938`).
template <typename MatchCsRestoreFn, typename InsnTouchesRegSpanFn, typename MatchInputReloadFn,
          typename TryCandidateFn>
void SinkSingleCallerSaveRestoresPass(const std::vector<sched_model::Insn>& cur_seq,
                                      int prologue_end, int epilogue_begin,
                                      MatchCsRestoreFn&& match_cs_restore,
                                      InsnTouchesRegSpanFn&& insn_touches_reg_span,
                                      MatchInputReloadFn&& match_input_reload_for_user,
                                      TryCandidateFn&& try_candidate_order) {
  const int n = static_cast<int>(cur_seq.size());
  for (int rev = epilogue_begin; rev > prologue_end; --rev) {
    const int i = rev - 1;
    int cs_r = -1;
    int cs_nr = 0;
    if (!match_cs_restore(cur_seq[static_cast<size_t>(i)], &cs_r, &cs_nr)) {
      continue;
    }
    int first_stop = epilogue_begin;
    for (int k = i + 1; k < epilogue_begin; ++k) {
      if (insn_touches_reg_span(cur_seq[static_cast<size_t>(k)], cs_r, cs_nr)) {
        first_stop = k;
        break;
      }
    }
    if (first_stop >= epilogue_begin) {
      continue;
    }
    int target = first_stop;
    while (target > i + 1 && (match_input_reload_for_user(cur_seq[static_cast<size_t>(target - 1)],
                                                          cur_seq[static_cast<size_t>(first_stop)],
                                                          nullptr, nullptr) ||
                              IsSubregSpillMemUseInsn(cur_seq[static_cast<size_t>(target - 1)]))) {
      --target;
    }
    while (target > i + 1) {
      int prev_r = -1;
      int prev_nr = 0;
      if (!match_cs_restore(cur_seq[static_cast<size_t>(target - 1)], &prev_r, &prev_nr) ||
          prev_r <= cs_r) {
        break;
      }
      bool prev_used = false;
      for (int m = target; m < first_stop; ++m) {
        if (insn_touches_reg_span(cur_seq[static_cast<size_t>(m)], prev_r, prev_nr)) {
          prev_used = true;
          break;
        }
      }
      if (prev_used) {
        break;
      }
      --target;
    }
    // Symmetric case: if `i` sits immediately after one or more input reloads
    // or `(use (mem ...))` markers feeding `first_stop` (so `sched2` hoisted
    // them past the caller-save restore), float `i` back ahead of them.
    if (target == i + 1) {
      int float_pos = i;
      while (float_pos > prologue_end &&
             (match_input_reload_for_user(cur_seq[static_cast<size_t>(float_pos - 1)],
                                          cur_seq[static_cast<size_t>(first_stop)], nullptr,
                                          nullptr) ||
              IsSubregSpillMemUseInsn(cur_seq[static_cast<size_t>(float_pos - 1)]))) {
        --float_pos;
      }
      if (float_pos < i) {
        std::vector<int> float_restore_cand(static_cast<size_t>(n));
        std::iota(float_restore_cand.begin(), float_restore_cand.end(), 0);
        std::rotate(float_restore_cand.begin() + float_pos, float_restore_cand.begin() + i,
                    float_restore_cand.begin() + i + 1);
        try_candidate_order(float_restore_cand);
      }
      continue;
    }

    bool applied = false;
    if (target == first_stop &&
        cur_seq[static_cast<size_t>(first_stop)].kind == sched_model::Insn::Kind::kInsn) {
      std::vector<int> hoist_user_cand(static_cast<size_t>(n));
      std::iota(hoist_user_cand.begin(), hoist_user_cand.end(), 0);
      std::rotate(hoist_user_cand.begin() + i + 1, hoist_user_cand.begin() + first_stop,
                  hoist_user_cand.begin() + first_stop + 1);
      applied = try_candidate_order(hoist_user_cand);
    }
    if (!applied) {
      // `caller-save.c:411, 573-629` (`restore_referenced_regs`, called from
      // `reload1.c:1906` AFTER register allocation) emits post-call restores
      // directly before `first_stop` for a hard reg that was already live
      // continuously across the preceding `CALL_INSN`. Tightening a verified
      // post-call restore down to `target` (`<= first_stop`) only removes
      // spurious post-reload interferences introduced by `sched2` hoisting,
      // while Gate (a) exact `kSched2` replay and Gate (c) `IsAchievable(kSched1)`
      // remain strictly enforced.
      bool is_verified_post_call_cs_restore = cur_seq[static_cast<size_t>(i)].pn.reg_notes.empty();
      if (is_verified_post_call_cs_restore) {
        int last_call = -1;
        for (int k = i - 1; k >= prologue_end; --k) {
          if (cur_seq[static_cast<size_t>(k)].kind == sched_model::Insn::Kind::kCall) {
            last_call = k;
            break;
          }
          if (insn_touches_reg_span(cur_seq[static_cast<size_t>(k)], cs_r, cs_nr)) {
            break;
          }
        }
        is_verified_post_call_cs_restore = (last_call >= prologue_end);
      }
      std::vector<int> sink_restore_cand(static_cast<size_t>(n));
      std::iota(sink_restore_cand.begin(), sink_restore_cand.end(), 0);
      std::rotate(sink_restore_cand.begin() + i, sink_restore_cand.begin() + i + 1,
                  sink_restore_cand.begin() + target);
      try_candidate_order(sink_restore_cand,
                          /*check_order_safety=*/!is_verified_post_call_cs_restore);
    }
  }
}

struct InsnMoveRw {
  std::bitset<kMipsFirstPseudoRegister> reads;
  std::bitset<kMipsFirstPseudoRegister> writes;
  std::bitset<kMipsFirstPseudoRegister> deaths;
  std::vector<std::pair<int64_t, int64_t>> sp_reads;
  bool non_sp_mem_read = false;
  bool unchanging_non_sp_mem_read = false;
  bool mem_write = false;
  bool unchanging_mem_write = false;
};

bool ExtractSubregDestHardReg(const RtlExpr& pat, const sched_model::MachineModel& mm, int* out_reg,
                              int* out_nr) {
  if (pat.op != RtlOp::kSet || pat.children.size() != 2 || pat.SetDest().op != RtlOp::kSubreg ||
      pat.SetDest().children.empty() || !pat.SetDest().children[0].IsHardReg() ||
      pat.SetDest().children[0].IsArgPointerReg()) {
    return false;
  }
  const RtlExpr& inner = pat.SetDest().children[0];
  const int r = inner.RegNo();
  if (r <= 0 || r >= kMipsFirstPseudoRegister) return false;
  *out_reg = r;
  *out_nr = std::max(1, mm.HardRegNRegs(r, inner.mode));
  return true;
}

void AccumulateInsnMoveRw(const sched_model::Insn& insn, const sched_model::MachineModel& mm,
                          InsnMoveRw* out) {
  auto add_span = [&](const RtlExpr& reg, std::bitset<kMipsFirstPseudoRegister>* dst) {
    if (!reg.IsHardReg() || reg.IsArgPointerReg()) return;
    const int r = reg.RegNo();
    if (r < 0 || r >= kMipsFirstPseudoRegister) return;
    const int nr = std::max(1, mm.HardRegNRegs(r, reg.mode));
    for (int w = 0; w < nr && r + w < kMipsFirstPseudoRegister; ++w) {
      dst->set(static_cast<size_t>(r + w));
    }
  };
  auto walk = [&](const auto& self, const RtlExpr& e, bool in_dst) -> void {
    if (e.op == RtlOp::kClobber && !e.children.empty()) {
      if (e.children[0].op == RtlOp::kReg) {
        add_span(e.children[0], &out->writes);
      } else if (e.children[0].op == RtlOp::kMem) {
        out->mem_write = true;
      }
      return;
    }
    if (e.op == RtlOp::kMem) {
      int base = -1;
      int64_t off = 0, sz = 0;
      if (in_dst) {
        out->mem_write = true;
        if (e.flags.unchanging) out->unchanging_mem_write = true;
      } else if (ExtractStackBaseDispMem(e, &base, &off, &sz) && base == kMipsSpRegno && sz > 0) {
        out->sp_reads.push_back({off, off + sz});
      } else if (e.flags.unchanging) {
        out->unchanging_non_sp_mem_read = true;
      } else {
        out->non_sp_mem_read = true;
      }
      for (const RtlExpr& ch : e.children) self(self, ch, false);
      return;
    }
    if (e.op == RtlOp::kReg) {
      add_span(e, in_dst ? &out->writes : &out->reads);
      return;
    }
    if (e.op == RtlOp::kSet && e.children.size() == 2) {
      self(self, e.children[1], false);
      self(self, e.children[0], true);
      return;
    }
    for (const RtlExpr& ch : e.children) self(self, ch, in_dst);
  };
  walk(walk, insn.pn.pattern, false);
  for (const RtlRegNote& rn : insn.pn.reg_notes) {
    if (rn.kind == RtlMachineMode::kRegDead) {
      add_span(rn.datum, &out->deaths);
    }
  }
}

bool HasMovePastHazard(const InsnMoveRw& moved, const sched_model::Insn& step,
                       const sched_model::MachineModel& mm) {
  if (step.kind != sched_model::Insn::Kind::kInsn || moved.mem_write) return true;
  InsnMoveRw s_rw;
  AccumulateInsnMoveRw(step, mm, &s_rw);
  // Reject RAW/WAW/WAR hazards across all hard registers (`0..71`, including
  // `hi`/`lo`/`accum`) and preserve `REG_DEAD` reader order (`flow.c:2504-2529`).
  if ((moved.writes & (s_rw.reads | s_rw.writes)).any() || (moved.reads & s_rw.writes).any() ||
      (moved.reads & s_rw.deaths).any() || (moved.deaths & s_rw.reads).any()) {
    return true;
  }
  if (!s_rw.mem_write) return false;
  if (moved.non_sp_mem_read) return true;
  // Mirrors `sched.c:817-829, 845-853` (`true_dependence`/`anti_dependence`):
  // an `RTX_UNCHANGING_P` read does not conflict with a non-unchanging store.
  if (moved.unchanging_non_sp_mem_read && s_rw.unchanging_mem_write) return true;
  if (moved.sp_reads.empty()) return false;
  const RtlExpr* wmem =
      (step.pn.pattern.op == RtlOp::kSet && step.pn.pattern.children.size() == 2)
          ? &step.pn.pattern.SetDest()
      : (step.pn.pattern.op == RtlOp::kClobber && !step.pn.pattern.children.empty())
          ? &step.pn.pattern.children[0]
          : nullptr;
  int base = -1;
  int64_t off = 0, sz = 0;
  if (wmem == nullptr || !ExtractStackBaseDispMem(*wmem, &base, &off, &sz) ||
      base != kMipsSpRegno || sz <= 0) {
    return true;
  }
  return std::any_of(moved.sp_reads.begin(), moved.sp_reads.end(),
                     [&](const auto& sp) { return off < sp.second && sp.first < off + sz; });
}

// Mirrors `reload1.c:emit_reload_insns`: returns true iff inserting relocated
// insns right before `pos` would split an adjacent MD or reload-contiguity
// pair `(cur_seq[pos - 1], cur_seq[pos])`.
bool SplitsAdjacentReloadPairAtBoundary(const std::vector<sched_model::Insn>& cur_seq, int pos,
                                        int prologue_end, int epilogue_begin,
                                        const absl::btree_set<int>& moved_set,
                                        const sched_model::MachineModel& mm,
                                        const sched_model::PostReloadStackLayout& stack_layout) {
  if (pos <= prologue_end || pos >= epilogue_begin) return false;
  if (moved_set.contains(pos - 1) || moved_set.contains(pos)) return false;
  return sched_model::IsAdjacentMdOutputReloadPair(cur_seq[static_cast<size_t>(pos - 1)],
                                                   cur_seq[static_cast<size_t>(pos)]) ||
         sched_model::IsAdjacentReloadContiguityPair(cur_seq[static_cast<size_t>(pos - 1)],
                                                     cur_seq[static_cast<size_t>(pos)], mm,
                                                     stack_layout);
}

std::vector<int> BuildRelocatedOrder(int n, const std::vector<int>& unit,
                                     const absl::btree_set<int>& unit_set, int sink_pos) {
  std::vector<int> cand;
  cand.reserve(static_cast<size_t>(n));
  for (int p = 0; p < sink_pos; ++p) {
    if (!unit_set.contains(p)) cand.push_back(p);
  }
  for (int idx : unit) cand.push_back(idx);
  for (int p = sink_pos; p < n; ++p) {
    if (!unit_set.contains(p)) cand.push_back(p);
  }
  return cand;
}

// Mirrors `optabs.c:2485-2526` (`emit_no_conflict_block`): re-sinks the hoisted
// prefix (`(clobber (reg:M d))` + earlier `(set (subreg (reg:M d) w) ...)`) of
// a split multi-word `REG_LIBCALL` sequence right before its sibling subreg
// store, gated on exact `kSched2` replay and `IsAchievable(kSched1)`.
template <typename MatchCsRestoreFn, typename InsnTouchesRegSpanFn, typename MatchInputReloadFn,
          typename TryCandidateFn>
void RejoinSplitRegLibcallGroupsPass(
    const std::vector<sched_model::Insn>& cur_seq, int prologue_end, int epilogue_begin,
    const sched_model::MachineModel& mm, const sched_model::PostReloadStackLayout& stack_layout,
    MatchCsRestoreFn&& match_cs_restore, InsnTouchesRegSpanFn&& insn_touches_reg_span,
    MatchInputReloadFn&& match_input_reload_for_user, TryCandidateFn&& try_candidate_order) {
  for (int round = 0; round < 8; ++round) {
    const int n = static_cast<int>(cur_seq.size());
    bool made_progress = false;
    for (int c = epilogue_begin - 1; c >= prologue_end && !made_progress; --c) {
      const sched_model::Insn& ci = cur_seq[static_cast<size_t>(c)];
      if (ci.kind != sched_model::Insn::Kind::kInsn || ci.pn.pattern.op != RtlOp::kClobber ||
          ci.pn.pattern.children.size() != 1 || !ci.pn.pattern.children[0].IsHardReg() ||
          ci.pn.pattern.children[0].IsArgPointerReg() ||
          std::none_of(ci.pn.reg_notes.begin(), ci.pn.reg_notes.end(), [](const RtlRegNote& rn) {
            return rn.kind == RtlMachineMode::kRegLibcall;
          })) {
        continue;
      }
      const int d = ci.pn.pattern.children[0].RegNo();
      const int dnr = std::max(1, mm.HardRegNRegs(d, ci.pn.pattern.children[0].mode));
      if (d <= 0 || d >= kMipsFirstPseudoRegister || dnr < 2) continue;
      std::vector<int> subregs;
      for (int k = c + 1; k < epilogue_begin; ++k) {
        const sched_model::Insn& ki = cur_seq[static_cast<size_t>(k)];
        if (ki.kind != sched_model::Insn::Kind::kInsn) break;
        if (!insn_touches_reg_span(ki, d, dnr)) continue;
        int kr = -1, knr = 0;
        if (ExtractSubregDestHardReg(ki.pn.pattern, mm, &kr, &knr) && kr == d && knr == dnr) {
          subregs.push_back(k);
        } else {
          break;
        }
      }
      if (subregs.size() < 2) continue;
      const int s_last = subregs.back();
      int target = s_last;
      while (target > c + 1) {
        const sched_model::Insn& prev = cur_seq[static_cast<size_t>(target - 1)];
        int cs_r = -1, cs_nr = 0;
        if (!match_input_reload_for_user(prev, cur_seq[static_cast<size_t>(s_last)], nullptr,
                                         nullptr) &&
            !IsSubregSpillMemUseInsn(prev) &&
            !(prev.pn.reg_notes.empty() && match_cs_restore(prev, &cs_r, &cs_nr) &&
              insn_touches_reg_span(cur_seq[static_cast<size_t>(s_last)], cs_r, cs_nr))) {
          break;
        }
        --target;
      }
      std::vector<int> prefix = {c};
      for (int s : subregs) {
        if (s < target) prefix.push_back(s);
      }
      if (prefix.size() < 2 || prefix.back() + 1 >= target) continue;
      const absl::btree_set<int> pset(prefix.begin(), prefix.end());
      InsnMoveRw moved_rw;
      bool hazard = false;
      for (int m = prefix.front(); m < target && !hazard; ++m) {
        if (pset.contains(m)) {
          AccumulateInsnMoveRw(cur_seq[static_cast<size_t>(m)], mm, &moved_rw);
        } else {
          hazard = HasMovePastHazard(moved_rw, cur_seq[static_cast<size_t>(m)], mm);
        }
      }
      if (!hazard &&
          !SplitsAdjacentReloadPairAtBoundary(cur_seq, target, prologue_end, epilogue_begin, pset,
                                              mm, stack_layout) &&
          try_candidate_order(BuildRelocatedOrder(n, prefix, pset, target), false)) {
        made_progress = true;
      }
    }
    if (!made_progress) break;
  }
}

// Mirrors `sched.c:2385-2429` (`INSN_LUID` tie-breaking) + `caller-save.c:410-411,
// 573-629` (`restore_referenced_regs`) + `optabs.c:2485-2526`: when an earlier
// post-call caller-save restore `R_a` is LUID-blocked by a later restore `R_b`
// whose consumer unit `u_b` was hoisted ahead of `u_a`, sinks `R_b`'s unit past
// `u_a` (with or without simultaneously sinking `R_a`), preserving `LUID(R_a) <
// LUID(R_b)`, gated on exact `kSched2` replay and `IsAchievable(kSched1)`.
template <typename MatchCsRestoreFn, typename InsnTouchesRegSpanFn, typename MatchInputReloadFn,
          typename TryCandidateFn>
void SinkLuidBlockedCallerSaveRestoreGroups(
    const std::vector<sched_model::Insn>& cur_seq, int prologue_end, int epilogue_begin,
    const sched_model::MachineModel& mm, const sched_model::PostReloadStackLayout& stack_layout,
    MatchCsRestoreFn&& match_cs_restore, InsnTouchesRegSpanFn&& insn_touches_reg_span,
    MatchInputReloadFn&& match_input_reload_for_user, TryCandidateFn&& try_candidate_order) {
  struct PostCallRestore {
    int idx, last_call, first_stop, target;
  };
  for (int round = 0; round < 8; ++round) {
    const int n = static_cast<int>(cur_seq.size());
    std::vector<PostCallRestore> restores;
    for (int i = prologue_end; i < epilogue_begin; ++i) {
      int cs_r = -1, cs_nr = 0;
      if (!cur_seq[static_cast<size_t>(i)].pn.reg_notes.empty() ||
          !match_cs_restore(cur_seq[static_cast<size_t>(i)], &cs_r, &cs_nr)) {
        continue;
      }
      int last_call = -1;
      for (int k = i - 1; k >= prologue_end; --k) {
        if (cur_seq[static_cast<size_t>(k)].kind == sched_model::Insn::Kind::kCall) {
          last_call = k;
          break;
        }
        if (insn_touches_reg_span(cur_seq[static_cast<size_t>(k)], cs_r, cs_nr)) break;
      }
      if (last_call < prologue_end) continue;
      int first_stop = epilogue_begin;
      for (int k = i + 1; k < epilogue_begin; ++k) {
        if (insn_touches_reg_span(cur_seq[static_cast<size_t>(k)], cs_r, cs_nr)) {
          first_stop = k;
          break;
        }
      }
      if (first_stop >= epilogue_begin) continue;
      int target = first_stop;
      while (target > i + 1 &&
             (match_input_reload_for_user(cur_seq[static_cast<size_t>(target - 1)],
                                          cur_seq[static_cast<size_t>(first_stop)], nullptr,
                                          nullptr) ||
              IsSubregSpillMemUseInsn(cur_seq[static_cast<size_t>(target - 1)]))) {
        --target;
      }
      restores.push_back(PostCallRestore{i, last_call, first_stop, target});
    }

    bool made_progress = false;
    for (size_t bi = restores.size(); bi > 0 && !made_progress; --bi) {
      const PostCallRestore& blk_r = restores[bi - 1];
      const int u_j = blk_r.first_stop;
      if (cur_seq[static_cast<size_t>(u_j)].kind != sched_model::Insn::Kind::kInsn) continue;
      int max_blocked_stop = -1;
      std::vector<PostCallRestore> blocked_early;
      for (size_t ei = 0; ei + 1 < bi; ++ei) {
        const PostCallRestore& e = restores[ei];
        if (e.last_call == blk_r.last_call && e.target > e.idx + 1 && e.target > blk_r.idx &&
            u_j < e.target) {
          max_blocked_stop = std::max(max_blocked_stop, e.first_stop);
          blocked_early.push_back(e);
        }
      }
      if (max_blocked_stop <= u_j) continue;

      std::vector<int> min_unit = {blk_r.idx};
      for (int p = blk_r.idx + 1; p < u_j; ++p) {
        if (match_input_reload_for_user(cur_seq[static_cast<size_t>(p)],
                                        cur_seq[static_cast<size_t>(u_j)], nullptr, nullptr) ||
            IsSubregSpillMemUseInsn(cur_seq[static_cast<size_t>(p)])) {
          min_unit.push_back(p);
        }
      }
      min_unit.push_back(u_j);

      std::vector<std::vector<int>> units;
      int dst_r = -1, dst_nr = 0;
      if (ExtractSubregDestHardReg(cur_seq[static_cast<size_t>(u_j)].pn.pattern, mm, &dst_r,
                                   &dst_nr)) {
        std::vector<int> comp;
        for (int k = u_j - 1; k > blk_r.last_call; --k) {
          if (std::find(min_unit.begin(), min_unit.end(), k) != min_unit.end() ||
              !insn_touches_reg_span(cur_seq[static_cast<size_t>(k)], dst_r, dst_nr)) {
            continue;
          }
          const RtlExpr& kp = cur_seq[static_cast<size_t>(k)].pn.pattern;
          int kr = -1, knr = 0;
          if (kp.op == RtlOp::kClobber && kp.children.size() == 1 && kp.children[0].IsHardReg() &&
              !kp.children[0].IsArgPointerReg() && kp.children[0].RegNo() == dst_r &&
              std::max(1, mm.HardRegNRegs(dst_r, kp.children[0].mode)) == dst_nr) {
            comp.push_back(k);
            break;
          }
          if (ExtractSubregDestHardReg(kp, mm, &kr, &knr) && kr == dst_r && knr == dst_nr) {
            comp.push_back(k);
          } else {
            comp.clear();
            break;
          }
        }
        if (!comp.empty()) {
          comp.insert(comp.end(), min_unit.begin(), min_unit.end());
          std::sort(comp.begin(), comp.end());
          units.push_back(std::move(comp));
        }
      }
      units.push_back(std::move(min_unit));

      for (const std::vector<int>& unit : units) {
        const absl::btree_set<int> uset(unit.begin(), unit.end());
        InsnMoveRw moved_rw;
        int max_sink = epilogue_begin;
        for (int m = unit.front(); m < epilogue_begin; ++m) {
          if (uset.contains(m)) {
            AccumulateInsnMoveRw(cur_seq[static_cast<size_t>(m)], mm, &moved_rw);
          } else if (HasMovePastHazard(moved_rw, cur_seq[static_cast<size_t>(m)], mm)) {
            max_sink = m;
            break;
          }
        }
        if (max_sink <= max_blocked_stop) continue;

        int pref = max_blocked_stop + 1;
        int br = -1, bnr = 0;
        if (ExtractSubregDestHardReg(cur_seq[static_cast<size_t>(max_blocked_stop)].pn.pattern, mm,
                                     &br, &bnr)) {
          while (pref < max_sink) {
            int nr = -1, nnr = 0;
            if (!ExtractSubregDestHardReg(cur_seq[static_cast<size_t>(pref)].pn.pattern, mm, &nr,
                                          &nnr) ||
                nr != br || nnr != bnr) {
              break;
            }
            ++pref;
          }
        }
        std::vector<int> positions;
        if (pref <= max_sink) positions.push_back(pref);
        for (int pos = max_blocked_stop + 1; pos <= max_sink && positions.size() < 8; ++pos) {
          if (pos != pref) positions.push_back(pos);
        }
        absl::btree_set<int> early_set;
        absl::btree_map<int, std::vector<int>> early_by_target;
        for (const PostCallRestore& e : blocked_early) {
          if (!uset.contains(e.idx) && !uset.contains(e.target)) {
            early_set.insert(e.idx);
            early_by_target[e.target].push_back(e.idx);
          }
        }
        for (int sink_pos : positions) {
          if (!early_set.empty()) {
            absl::btree_set<int> moved_all = uset;
            moved_all.insert(early_set.begin(), early_set.end());
            bool splits_joint = SplitsAdjacentReloadPairAtBoundary(
                cur_seq, sink_pos, prologue_end, epilogue_begin, moved_all, mm, stack_layout);
            for (const auto& [et, _] : early_by_target) {
              if (splits_joint) break;
              splits_joint = SplitsAdjacentReloadPairAtBoundary(
                  cur_seq, et, prologue_end, epilogue_begin, moved_all, mm, stack_layout);
            }
            if (!splits_joint) {
              std::vector<int> joint;
              joint.reserve(static_cast<size_t>(n));
              for (int p = 0; p < n; ++p) {
                if (p == sink_pos) joint.insert(joint.end(), unit.begin(), unit.end());
                if (uset.contains(p) || early_set.contains(p)) continue;
                if (auto it = early_by_target.find(p); it != early_by_target.end()) {
                  joint.insert(joint.end(), it->second.begin(), it->second.end());
                }
                joint.push_back(p);
              }
              if (sink_pos == n) joint.insert(joint.end(), unit.begin(), unit.end());
              if (static_cast<int>(joint.size()) == n && try_candidate_order(joint, false)) {
                made_progress = true;
                break;
              }
            }
          }
          if (!SplitsAdjacentReloadPairAtBoundary(cur_seq, sink_pos, prologue_end, epilogue_begin,
                                                  uset, mm, stack_layout) &&
              try_candidate_order(BuildRelocatedOrder(n, unit, uset, sink_pos), false)) {
            made_progress = true;
            break;
          }
        }
        if (made_progress) break;
      }
    }
    if (!made_progress) break;
    SinkSingleCallerSaveRestoresPass(cur_seq, prologue_end, epilogue_begin, match_cs_restore,
                                     insn_touches_reg_span, match_input_reload_for_user,
                                     try_candidate_order);
  }
}

std::string PostReloadInsnReplayKey(const sched_model::Insn& insn) {
  std::string k = insn.pn.pattern.ToSexprString();
  if (insn.pn.has_explicit_call_fusage) {
    k.push_back('|');
    for (const RtlExpr& e : insn.pn.call_fusage) {
      k.append(e.ToSexprString());
      k.push_back(';');
    }
  }
  return k;
}

struct PostReloadSched2BlockVerifier {
  sched_model::ParsedSchedRegion base_region;
  sched_model::PostReloadBodyBounds bounds;
  absl::btree_set<int> live_at_end_s2;
  std::vector<std::string> target_keys;
  sched_model::Sched1ProjectionContext proj_ctx;
  size_t b = 0;
  int n = 0;
  const sched_model::MachineModel* mm = nullptr;
  const sched_model::RegFacts* facts_s2 = nullptr;
  const sched_model::CfgSched1Context* cfg_ctx = nullptr;

  bool Init(const RtlBasicBlock& out_blk, const RtlBasicBlock& target_blk, size_t block_idx,
            const sched_model::MachineModel& model, const sched_model::RegFacts& s2_facts,
            const sched_model::CfgSched1Context& cctx, const RtlControlFlowGraph& live_cfg,
            int min_n, int min_body) {
    base_region =
        sched_model::ParseBlockForSchedModel(out_blk, block_idx, sched_model::Phase::kSched2);
    const sched_model::ParsedSchedRegion target_region =
        sched_model::ParseBlockForSchedModel(target_blk, block_idx, sched_model::Phase::kSched2);
    if (!base_region.valid || !target_region.valid || base_region.has_mid_block_loop_barrier ||
        target_region.has_mid_block_loop_barrier) {
      return false;
    }
    n = static_cast<int>(base_region.sched_block.size());
    if (n <= min_n || static_cast<int>(target_region.sched_block.size()) != n) return false;
    bounds = sched_model::FindPostReloadBodyBounds(base_region.sched_block, block_idx);
    if (bounds.epilogue_begin - bounds.prologue_end <= min_body) return false;
    b = block_idx;
    mm = &model;
    facts_s2 = &s2_facts;
    cfg_ctx = &cctx;
    for (int succ : out_blk.successors) {
      if (const auto it = live_cfg.sideband.basic_block_live_at_start.find(succ);
          it != live_cfg.sideband.basic_block_live_at_start.end()) {
        live_at_end_s2.insert(it->second.begin(), it->second.end());
      }
    }
    target_keys.resize(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
      target_keys[static_cast<size_t>(i)] =
          PostReloadInsnReplayKey(target_region.sched_block[static_cast<size_t>(i)]);
    }
    proj_ctx = sched_model::BuildSched1ProjectionContextForBlock(b, cctx);
    proj_ctx.allow_post_call_combine_regs_split = false;
    return true;
  }

  sched_model::Sched1ProjectionView Project(const std::vector<sched_model::Insn>& seq,
                                            absl::btree_set<int>* out_excl) const {
    *out_excl = sched_model::FindInterleavedPrologueSaveBodyIndices(seq, bounds, b, *mm);
    std::vector<sched_model::Insn> body;
    body.reserve(static_cast<size_t>(bounds.epilogue_begin - bounds.prologue_end));
    for (int pos = bounds.prologue_end; pos < bounds.epilogue_begin; ++pos) {
      sched_model::Insn insn = seq[static_cast<size_t>(pos)];
      insn.luid = pos - bounds.prologue_end;
      body.push_back(std::move(insn));
    }
    sched_model::Sched1ProjectionContext ctx = proj_ctx;
    ctx.excluded_prologue_body_indices = *out_excl;
    return sched_model::ProjectPostReloadBlockToSched1View(body, *mm, live_at_end_s2, ctx);
  }

  bool IsOrderSafe(const std::vector<int>& cand_in_base,
                   const absl::btree_set<int>& cand_excl) const {
    return sched_model::PreservesPostReloadOrderSafety(
        base_region.sched_block, cand_in_base, bounds.prologue_end, bounds.epilogue_begin,
        live_at_end_s2, cfg_ctx->cfg_copy_pairs, *facts_s2, *mm,
        /*allow_pure_reader_reg_dead_transfer=*/false, cfg_ctx->stack_layout, cand_excl);
  }

  bool ReplaysSched2Target(const std::vector<sched_model::Insn>& cand_seq) const {
    const sched_model::DepGraph g_s2 =
        sched_model::Analyze(cand_seq, *facts_s2, *mm, sched_model::Phase::kSched2);
    const sched_model::ScheduleResult sr_s2 = sched_model::Schedule(
        cand_seq, g_s2, *facts_s2, *mm, sched_model::Phase::kSched2, live_at_end_s2);
    if (static_cast<int>(sr_s2.order.size()) != n) return false;
    for (int pos = 0; pos < n; ++pos) {
      if (PostReloadInsnReplayKey(
              cand_seq[static_cast<size_t>(sr_s2.order[static_cast<size_t>(pos)])]) !=
          target_keys[static_cast<size_t>(pos)]) {
        return false;
      }
    }
    return true;
  }
};

// Mirrors `caller-save.c:410-411, 568-615` (`restore_referenced_regs`):
// post-call caller-save restores are emitted immediately in front of the first
// post-call instruction that references the restored hard register (in
// ascending hard-register order when multiple restores share a consumer).
// Re-sinks any `sched2`-hoisted caller-save restore
// (`cfg_ctx.stack_layout.caller_save_slot_offsets`) immediately before its
// first consumer (and canonicalizes contiguous caller-save stores per
// `caller-save.c:455-462` and input reloads per `reload1.c:6476-6482`)
// strictly gated on:
//   (a) exact forward `sched_model::Schedule(..., Phase::kSched2)` replay
//       against `target_blk`,
//   (b) `PreservesPostReloadOrderSafety` (for core-insn hoisting; verified
//       post-call caller-save restores whose pre-reload live range already
//       spanned the `CALL_INSN`, as well as `RejoinSplitRegLibcallGroupsPass`
//       and `SinkLuidBlockedCallerSaveRestoreGroups`, enforce explicit
//       `HasMovePastHazard` hard-reg/`hi`/`lo`/`accum`/`REG_DEAD`-order checks
//       plus `SplitsAdjacentReloadPairAtBoundary` reload-contiguity checks), AND
//   (c) `IsAchievable(ProjectPostReloadBlockToSched1View(Q_cand), kSched1)`
//       with `!has_displaced_di_subreg_output_reload`.
void SinkCallerSaveRestoresIfVerified(RtlBasicBlock* out_blk, const RtlBasicBlock& target_blk,
                                      size_t b, const sched_model::MachineModel& mm,
                                      const sched_model::RegFacts& facts_s2,
                                      const sched_model::CfgSched1Context& cfg_ctx,
                                      const RtlControlFlowGraph& live_cfg) {
  if (cfg_ctx.stack_layout.caller_save_slot_offsets.empty()) return;
  PostReloadSched2BlockVerifier v;
  if (!v.Init(*out_blk, target_blk, b, mm, facts_s2, cfg_ctx, live_cfg, 2, 1)) return;
  const int n = v.n;
  const int prologue_end = v.bounds.prologue_end;
  const int epilogue_begin = v.bounds.epilogue_begin;

  auto match_cs_restore = [&](const sched_model::Insn& insn, int* out_reg, int* out_nregs) -> bool {
    if (insn.kind != sched_model::Insn::Kind::kInsn) {
      return false;
    }
    const RtlExpr& pat = insn.pn.pattern;
    if (pat.op != RtlOp::kSet || pat.children.size() != 2 || pat.SetDest().op != RtlOp::kReg ||
        pat.SetDest().flags.integrated) {
      return false;
    }
    for (const RtlRegNote& note : insn.pn.reg_notes) {
      if (note.kind == RtlMachineMode::kRegEquiv || note.kind == RtlMachineMode::kRegEqual) {
        return false;
      }
    }
    const int r = pat.SetDest().RegNo();
    if (r <= 0 || r >= kMipsFirstPseudoRegister || !mm.CallUsed(r)) {
      return false;
    }
    int base = -1;
    int64_t off = 0;
    int64_t sz = 0;
    if (!ExtractStackBaseDispMem(pat.SetSrc(), &base, &off, &sz) || base != kMipsSpRegno ||
        !cfg_ctx.stack_layout.caller_save_slot_offsets.contains(off)) {
      return false;
    }
    *out_reg = r;
    *out_nregs = std::max(1, mm.HardRegNRegs(r, pat.SetDest().mode));
    return true;
  };

  auto insn_touches_reg_span = [&](const sched_model::Insn& insn, int r, int nr) -> bool {
    if (insn.kind == sched_model::Insn::Kind::kCall ||
        insn.kind == sched_model::Insn::Kind::kJump) {
      return true;
    }
    bool hit = false;
    auto check_expr = [&](const RtlExpr& root) {
      root.Visit([&](const RtlExpr& e) {
        if (hit || e.op != RtlOp::kReg || e.IsArgPointerReg()) {
          return;
        }
        const int er = e.RegNo();
        if (er < 0 || er >= kMipsFirstPseudoRegister) {
          return;
        }
        const int enr = std::max(1, mm.HardRegNRegs(er, e.mode));
        if (er < r + nr && r < er + enr) {
          hit = true;
        }
      });
    };
    check_expr(insn.pn.pattern);
    for (const RtlExpr& fu : insn.pn.call_fusage) {
      check_expr(fu);
    }
    return hit;
  };

  auto insn_reads_reg_span = [&](const sched_model::Insn& insn, int r, int nr) -> bool {
    bool hit = false;
    auto check_reads = [&](const auto& self, const RtlExpr& e, bool in_dst) -> void {
      if (hit || e.op == RtlOp::kClobber) {
        return;
      }
      if (e.op == RtlOp::kReg && !e.IsArgPointerReg()) {
        if (!in_dst) {
          const int er = e.RegNo();
          if (er >= 0 && er < kMipsFirstPseudoRegister) {
            const int enr = std::max(1, mm.HardRegNRegs(er, e.mode));
            if (er < r + nr && r < er + enr) {
              hit = true;
            }
          }
        }
        return;
      }
      if (e.op == RtlOp::kSet && e.children.size() == 2) {
        self(self, e.children[1], false);
        if (e.children[0].op == RtlOp::kMem) {
          self(self, e.children[0], false);
        } else {
          self(self, e.children[0], true);
        }
        return;
      }
      for (const RtlExpr& ch : e.children) {
        self(self, ch, in_dst);
      }
    };
    check_reads(check_reads, insn.pn.pattern, false);
    return hit;
  };

  auto has_reg_dead_covering = [&](const sched_model::Insn& insn, int r, int nr) -> bool {
    for (const RtlRegNote& note : insn.pn.reg_notes) {
      if (note.kind == RtlMachineMode::kRegDead && note.datum.op == RtlOp::kReg &&
          !note.datum.IsArgPointerReg()) {
        const int dr = note.datum.RegNo();
        if (dr >= 0 && dr < kMipsFirstPseudoRegister) {
          const int dnr = std::max(1, mm.HardRegNRegs(dr, note.datum.mode));
          if (dr < r + nr && r < dr + dnr) {
            return true;
          }
        }
      }
    }
    return false;
  };

  // Matches a `reload1.c:1938, 5641-6485` (`reload_as_needed` /
  // `emit_reload_insns`) input reload into a call-used scratch register feeding
  // `user_insn` without a `(REG_DEAD lr)` note on `user_insn`.
  auto match_input_reload_for_user = [&](const sched_model::Insn& r_insn,
                                         const sched_model::Insn& u_insn, int* out_reg,
                                         int* out_nregs) -> bool {
    if (r_insn.kind != sched_model::Insn::Kind::kInsn ||
        (u_insn.kind != sched_model::Insn::Kind::kInsn &&
         u_insn.kind != sched_model::Insn::Kind::kJump) ||
        !r_insn.pn.reg_notes.empty()) {
      return false;
    }
    int dummy_r = -1;
    int dummy_nr = 0;
    if (match_cs_restore(r_insn, &dummy_r, &dummy_nr)) {
      return false;
    }
    const RtlExpr& pat = r_insn.pn.pattern;
    if (pat.op != RtlOp::kSet || pat.children.size() != 2 || pat.SetDest().op != RtlOp::kReg ||
        pat.SetDest().flags.integrated) {
      return false;
    }
    const int lr = pat.SetDest().RegNo();
    if (lr <= 0 || lr >= kMipsFirstPseudoRegister || !mm.CallUsed(lr)) {
      return false;
    }
    const RtlExpr& src = pat.SetSrc();
    int base = -1;
    int64_t off = 0;
    int64_t sz = 0;
    const bool is_stack_load =
        ExtractStackBaseDispMem(src, &base, &off, &sz) &&
        (base == kMipsSpRegno ||
         (cfg_ctx.stack_layout.frame_pointer_needed && base == kMipsFpRegno));
    const bool is_gpr_to_fpr = (lr >= 32 && lr < 64 && src.op == RtlOp::kReg &&
                                !src.IsArgPointerReg() && src.RegNo() >= 2 && src.RegNo() < 32);
    const bool is_const_double = (src.op == RtlOp::kConstDouble);
    if (!is_stack_load && !is_gpr_to_fpr && !is_const_double) {
      return false;
    }
    const int lnr = std::max(1, mm.HardRegNRegs(lr, pat.SetDest().mode));
    if (!insn_reads_reg_span(u_insn, lr, lnr) || has_reg_dead_covering(u_insn, lr, lnr)) {
      return false;
    }
    if (out_reg != nullptr) {
      *out_reg = lr;
    }
    if (out_nregs != nullptr) {
      *out_nregs = lnr;
    }
    return true;
  };

  std::vector<int> cur_in_base(static_cast<size_t>(n));
  std::iota(cur_in_base.begin(), cur_in_base.end(), 0);
  std::vector<sched_model::Insn> cur_seq = v.base_region.sched_block;
  bool changed = false;

  auto try_candidate_order = [&](const std::vector<int>& cand_in_cur,
                                 bool check_order_safety = true) -> bool {
    std::vector<int> cand_in_base(static_cast<size_t>(n));
    std::vector<sched_model::Insn> cand_seq;
    cand_seq.reserve(static_cast<size_t>(n));
    for (int pos = 0; pos < n; ++pos) {
      cand_in_base[static_cast<size_t>(pos)] =
          cur_in_base[static_cast<size_t>(cand_in_cur[static_cast<size_t>(pos)])];
      sched_model::Insn insn = cur_seq[static_cast<size_t>(cand_in_cur[static_cast<size_t>(pos)])];
      insn.luid = pos;
      cand_seq.push_back(std::move(insn));
    }
    absl::btree_set<int> cand_excl;
    const sched_model::Sched1ProjectionView cand_view = v.Project(cand_seq, &cand_excl);
    if ((check_order_safety && !v.IsOrderSafe(cand_in_base, cand_excl)) ||
        !v.ReplaysSched2Target(cand_seq) || cand_view.has_displaced_di_subreg_output_reload ||
        (cand_view.core_insns.size() > 1 && !IsSched1ViewCommittedAchievable(cand_view, mm))) {
      return false;
    }
    cur_in_base = std::move(cand_in_base);
    cur_seq = std::move(cand_seq);
    changed = true;
    return true;
  };

  SinkSingleCallerSaveRestoresPass(cur_seq, prologue_end, epilogue_begin, match_cs_restore,
                                   insn_touches_reg_span, match_input_reload_for_user,
                                   try_candidate_order);
  RejoinSplitRegLibcallGroupsPass(cur_seq, prologue_end, epilogue_begin, mm, cfg_ctx.stack_layout,
                                  match_cs_restore, insn_touches_reg_span,
                                  match_input_reload_for_user, try_candidate_order);
  SinkLuidBlockedCallerSaveRestoreGroups(
      cur_seq, prologue_end, epilogue_begin, mm, cfg_ctx.stack_layout, match_cs_restore,
      insn_touches_reg_span, match_input_reload_for_user, try_candidate_order);
  RejoinSplitRegLibcallGroupsPass(cur_seq, prologue_end, epilogue_begin, mm, cfg_ctx.stack_layout,
                                  match_cs_restore, insn_touches_reg_span,
                                  match_input_reload_for_user, try_candidate_order);
  CanonicalizeCallerSaveStoresBeforeCalls(cur_seq, prologue_end, epilogue_begin, mm,
                                          cfg_ctx.stack_layout.caller_save_slot_offsets,
                                          match_input_reload_for_user, try_candidate_order);
  CanonicalizeInputReloadsBeforeUsers(cur_seq, prologue_end, epilogue_begin,
                                      match_input_reload_for_user, insn_touches_reg_span,
                                      try_candidate_order);

  if (changed) {
    ApplyReorderedSchedRegion(out_blk, v.base_region, cur_in_base);
  }
}

// Mirrors `local-alloc.c:1396-1401` (`alloc_qty_for_scratch`),
// `local-alloc.c:1416-1417`, `local-alloc.c:2158-2182` (`find_free_reg`), and
// `config/mips/mips.h:1186-1193` (`FIXED_REGISTERS`, ascending numeric
// allocation order when `REG_ALLOC_ORDER` is undefined):
// for a `match_scratch` `PARALLEL` carrying `(clobber (reg:M scr_hr))`,
// `block_alloc` assigns `scr_hr` only when every earlier non-fixed hard
// register in `scr_hr`'s class is occupied across `[2*p - 1, 2*p + 1]`.
// When post-reload `sched2` hoisted the death chain of an earlier register `r`
// above `p`, sink that independent chain past `p` iff the resulting block
// strictly passes `PreservesPostReloadOrderSafety`, exact forward `kSched2`
// replay against `target_blk`, and eliminates the missing scratch barrier(s)
// (preferring a candidate that also satisfies `IsAchievable(kSched1)`).
void SinkPreScratchDeadChainsIfVerified(RtlBasicBlock* out_blk, const RtlBasicBlock& target_blk,
                                        size_t b, const sched_model::MachineModel& mm,
                                        const sched_model::RegFacts& facts_s2,
                                        const sched_model::CfgSched1Context& cfg_ctx,
                                        const RtlControlFlowGraph& live_cfg) {
  PostReloadSched2BlockVerifier v;
  if (!v.Init(*out_blk, target_blk, b, mm, facts_s2, cfg_ctx, live_cfg, 2, 1)) return;
  const auto& base_region = v.base_region;
  const int n = v.n;
  const int prologue_end = v.bounds.prologue_end;
  const int epilogue_begin = v.bounds.epilogue_begin;
  const auto& live_at_end_s2 = v.live_at_end_s2;

  struct ScratchSite {
    int insn_idx = -1;
    int scr_hr = -1;
    RtlMachineMode mode = RtlMachineMode::kSi;
  };
  std::vector<ScratchSite> sites;
  for (int i = prologue_end; i < epilogue_begin; ++i) {
    const sched_model::Insn& insn = base_region.sched_block[static_cast<size_t>(i)];
    if (insn.kind != sched_model::Insn::Kind::kInsn ||
        !IsMipsMatchScratchParallel(insn.pn.pattern)) {
      continue;
    }
    for (const RtlExpr& elem : insn.pn.pattern.children) {
      if (elem.op != RtlOp::kClobber || elem.children.size() != 1 || !elem.children[0].IsReg() ||
          elem.children[0].IsArgPointerReg()) {
        continue;
      }
      const int hr = elem.children[0].RegNo();
      const bool in_gr = (hr >= 2 && hr <= 25);
      const bool in_fp = (hr >= 32 && hr <= 63);
      if (!in_gr && !in_fp) {
        continue;
      }
      const bool has_unused = std::any_of(
          insn.pn.reg_notes.begin(), insn.pn.reg_notes.end(), [&](const RtlRegNote& rn) {
            return rn.kind == RtlMachineMode::kRegUnused && rn.datum.IsReg() &&
                   !rn.datum.IsArgPointerReg() && rn.datum.RegNo() == hr;
          });
      if (has_unused) {
        sites.push_back(ScratchSite{.insn_idx = i, .scr_hr = hr, .mode = elem.children[0].mode});
      }
    }
  }
  if (sites.empty()) {
    return;
  }

  auto collect_rw = [&](const sched_model::Insn& insn, absl::btree_set<int>* reads,
                        absl::btree_set<int>* writes) {
    auto add_span = [&](int r, RtlMachineMode mode, absl::btree_set<int>* dst) {
      if (r < 0 || r >= kMipsFirstPseudoRegister) {
        return;
      }
      const int nr = std::max(1, mm.HardRegNRegs(r, mode));
      for (int k = 0; k < nr && r + k < kMipsFirstPseudoRegister; ++k) {
        dst->insert(r + k);
      }
    };
    auto walk_reads = [&](const RtlExpr& root) {
      root.Visit([&](const RtlExpr& e) {
        if (e.op == RtlOp::kReg && !e.IsArgPointerReg()) {
          add_span(e.RegNo(), e.mode, reads);
        }
      });
    };
    auto handle_elem = [&](const RtlExpr& elem) {
      if (elem.IsSet() && elem.children.size() == 2) {
        const RtlExpr& d = elem.SetDest();
        if (d.op == RtlOp::kReg && !d.IsArgPointerReg()) {
          add_span(d.RegNo(), d.mode, writes);
        } else if (d.op == RtlOp::kSubreg && !d.children.empty() && d.children[0].IsReg() &&
                   !d.children[0].IsArgPointerReg()) {
          add_span(d.children[0].RegNo(), d.children[0].mode, writes);
        } else {
          walk_reads(d);
        }
        walk_reads(elem.SetSrc());
      } else if (elem.op == RtlOp::kClobber && elem.children.size() == 1) {
        const RtlExpr& d = elem.children[0];
        if (d.op == RtlOp::kReg && !d.IsArgPointerReg()) {
          add_span(d.RegNo(), d.mode, writes);
        }
      } else {
        walk_reads(elem);
      }
    };
    if (insn.pn.pattern.op == RtlOp::kParallel) {
      for (const RtlExpr& ch : insn.pn.pattern.children) {
        handle_elem(ch);
      }
    } else {
      handle_elem(insn.pn.pattern);
    }
    for (const RtlExpr& fu : insn.pn.call_fusage) {
      if (fu.op == RtlOp::kUse && !fu.children.empty()) {
        walk_reads(fu.children[0]);
      } else if (fu.op == RtlOp::kClobber && !fu.children.empty() && fu.children[0].IsReg()) {
        add_span(fu.children[0].RegNo(), fu.children[0].mode, writes);
      }
    }
    if (insn.kind == sched_model::Insn::Kind::kCall) {
      for (int r = 0; r < kMipsFirstPseudoRegister; ++r) {
        if (mm.CallUsed(r)) {
          writes->insert(r);
        }
      }
    }
  };

  auto compute_missing_barriers =
      [&](const std::vector<sched_model::Insn>& seq,
          absl::btree_map<int, absl::btree_set<int>>* missing_by_pos) -> int {
    missing_by_pos->clear();
    std::vector<absl::btree_set<int>> insn_reads(static_cast<size_t>(n));
    std::vector<absl::btree_set<int>> insn_writes(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
      collect_rw(seq[static_cast<size_t>(i)], &insn_reads[static_cast<size_t>(i)],
                 &insn_writes[static_cast<size_t>(i)]);
    }
    std::vector<absl::btree_set<int>> live_after(static_cast<size_t>(n));
    std::vector<absl::btree_set<int>> live_before(static_cast<size_t>(n));
    absl::btree_set<int> cur_live = live_at_end_s2;
    for (int i = n - 1; i >= 0; --i) {
      live_after[static_cast<size_t>(i)] = cur_live;
      for (int w : insn_writes[static_cast<size_t>(i)]) {
        cur_live.erase(w);
      }
      for (int r : insn_reads[static_cast<size_t>(i)]) {
        cur_live.insert(r);
      }
      live_before[static_cast<size_t>(i)] = cur_live;
    }
    int total_missing = 0;
    for (int i = prologue_end; i < epilogue_begin; ++i) {
      const sched_model::Insn& insn = seq[static_cast<size_t>(i)];
      if (insn.kind != sched_model::Insn::Kind::kInsn ||
          !IsMipsMatchScratchParallel(insn.pn.pattern)) {
        continue;
      }
      absl::btree_set<int> busy = live_before[static_cast<size_t>(i)];
      busy.insert(live_after[static_cast<size_t>(i)].begin(),
                  live_after[static_cast<size_t>(i)].end());
      busy.insert(insn_reads[static_cast<size_t>(i)].begin(),
                  insn_reads[static_cast<size_t>(i)].end());
      busy.insert(insn_writes[static_cast<size_t>(i)].begin(),
                  insn_writes[static_cast<size_t>(i)].end());
      for (const RtlExpr& elem : insn.pn.pattern.children) {
        if (elem.op != RtlOp::kClobber || elem.children.size() != 1 || !elem.children[0].IsReg() ||
            elem.children[0].IsArgPointerReg()) {
          continue;
        }
        const int hr = elem.children[0].RegNo();
        const bool in_gr = (hr >= 2 && hr <= 25);
        const bool in_fp = (hr >= 32 && hr <= 63);
        if (!in_gr && !in_fp) {
          continue;
        }
        // Mirrors `local-alloc.c:2158-2177` (`find_free_reg`) and
        // `config/mips/mips.h:1273-1274` (`HARD_REGNO_MODE_OK`): only hard
        // registers legal for the scratch operand's mode (e.g. even FPRs for
        // `SFmode`/`DFmode` under `-mfp32`) are candidates ahead of `hr`.
        MipsTargetConfig mode_cfg;
        mode_cfg.gp_64bit = mm.Target64Bit();
        mode_cfg.float_64bit = mm.TargetFloat64();
        const RegModeInfo scr_mode_info{.mode = elem.children[0].mode};
        const int start_r = in_gr ? 2 : 32;
        for (int r = start_r; r < hr; ++r) {
          if (!HardRegnoModeOk(r, scr_mode_info, mode_cfg)) {
            continue;
          }
          const int nr = std::max(1, mm.HardRegNRegs(r, elem.children[0].mode));
          bool all_free = true;
          for (int k = 0; k < nr; ++k) {
            if (busy.contains(r + k)) {
              all_free = false;
              break;
            }
          }
          if (all_free) {
            (*missing_by_pos)[i].insert(r);
            ++total_missing;
          }
        }
      }
    }
    return total_missing;
  };

  absl::btree_map<int, absl::btree_set<int>> base_missing;
  const int base_missing_count = compute_missing_barriers(base_region.sched_block, &base_missing);
  if (base_missing_count == 0) {
    return;
  }

  const int last_p = base_missing.rbegin()->first;
  absl::btree_map<int, int> earliest_site_for_reg;
  for (const auto& [p_pos, regs] : base_missing) {
    for (int r : regs) {
      earliest_site_for_reg.try_emplace(r, p_pos);
    }
  }

  std::vector<absl::btree_set<int>> base_reads(static_cast<size_t>(n));
  std::vector<absl::btree_set<int>> base_writes(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) {
    collect_rw(base_region.sched_block[static_cast<size_t>(i)], &base_reads[static_cast<size_t>(i)],
               &base_writes[static_cast<size_t>(i)]);
  }

  absl::btree_set<int> minimal_seeds;
  for (const auto& [r, first_p] : earliest_site_for_reg) {
    for (int k = first_p - 1; k >= prologue_end; --k) {
      if (base_reads[static_cast<size_t>(k)].contains(r)) {
        minimal_seeds.insert(k);
        break;
      }
      if (base_writes[static_cast<size_t>(k)].contains(r)) {
        break;
      }
    }
  }
  if (minimal_seeds.empty()) {
    return;
  }

  const sched_model::DepGraph g_base =
      sched_model::Analyze(base_region.sched_block, facts_s2, mm, sched_model::Phase::kSched2);
  std::vector<std::vector<int>> fwd_edges(static_cast<size_t>(n));
  for (int cons = 0; cons < n; ++cons) {
    for (const sched_model::Link& l : g_base.log_links[static_cast<size_t>(cons)]) {
      fwd_edges[static_cast<size_t>(l.target)].push_back(cons);
    }
  }

  auto build_forward_closure = [&](const absl::btree_set<int>& seeds) -> absl::btree_set<int> {
    absl::btree_set<int> closure = seeds;
    std::vector<int> work(seeds.begin(), seeds.end());
    while (!work.empty()) {
      const int u = work.back();
      work.pop_back();
      for (int v : fwd_edges[static_cast<size_t>(u)]) {
        if (v >= prologue_end && v < last_p && closure.insert(v).second) {
          work.push_back(v);
        }
      }
    }
    return closure;
  };

  auto is_pure_alu_producer = [](const sched_model::Insn& insn) -> bool {
    if (insn.kind != sched_model::Insn::Kind::kInsn || !insn.pn.pattern.IsSet() ||
        insn.pn.pattern.children.size() != 2) {
      return false;
    }
    const RtlExpr& dst = insn.pn.pattern.SetDest();
    if (!dst.IsReg() || dst.IsArgPointerReg() || dst.flags.integrated) {
      return false;
    }
    bool has_mem_or_fp = false;
    insn.pn.pattern.SetSrc().Visit([&](const RtlExpr& e) {
      if (e.op == RtlOp::kMem || e.op == RtlOp::kUnalignedLoad || e.op == RtlOp::kUnalignedStore ||
          e.op == RtlOp::kCall || e.op == RtlOp::kUnspecVolatile ||
          (e.op == RtlOp::kReg && e.RegNo() >= 32)) {
        has_mem_or_fp = true;
      }
    });
    return !has_mem_or_fp;
  };

  // Expand `minimal_seeds` backwards to include pure-ALU producers whose sole
  // consumers before `last_p` are already inside the sinking set (restoring
  // the pre-`sched2` integer tail block as a unit when `sched2` hoisted it).
  absl::btree_set<int> wide_seeds = build_forward_closure(minimal_seeds);
  bool grew = true;
  while (grew) {
    grew = false;
    for (int u = last_p - 1; u >= prologue_end; --u) {
      if (wide_seeds.contains(u) ||
          !is_pure_alu_producer(base_region.sched_block[static_cast<size_t>(u)])) {
        continue;
      }
      bool has_in_set_succ = false;
      bool has_outside_succ = false;
      for (int v : fwd_edges[static_cast<size_t>(u)]) {
        if (v < last_p) {
          if (wide_seeds.contains(v)) {
            has_in_set_succ = true;
          } else {
            has_outside_succ = true;
            break;
          }
        } else if (base_missing.contains(v)) {
          has_outside_succ = true;
          break;
        }
      }
      if (has_in_set_succ && !has_outside_succ) {
        wide_seeds.insert(u);
        grew = true;
      }
    }
  }

  std::optional<std::vector<int>> fallback_cand;
  for (const absl::btree_set<int>& seed_set : {wide_seeds, build_forward_closure(minimal_seeds)}) {
    bool blocked = false;
    for (int u : seed_set) {
      for (int v : fwd_edges[static_cast<size_t>(u)]) {
        if (v <= last_p && !seed_set.contains(v)) {
          blocked = true;
          break;
        }
      }
      if (blocked) break;
    }
    if (blocked) continue;

    std::vector<int> cand_in_base;
    cand_in_base.reserve(static_cast<size_t>(n));
    for (int i = 0; i < prologue_end; ++i) cand_in_base.push_back(i);
    for (int i = prologue_end; i <= last_p; ++i) {
      if (!seed_set.contains(i)) cand_in_base.push_back(i);
    }
    for (int i = prologue_end; i < last_p; ++i) {
      if (seed_set.contains(i)) cand_in_base.push_back(i);
    }
    for (int i = last_p + 1; i < n; ++i) cand_in_base.push_back(i);

    std::vector<sched_model::Insn> cand_seq;
    cand_seq.reserve(static_cast<size_t>(n));
    for (int pos = 0; pos < n; ++pos) {
      sched_model::Insn insn =
          base_region.sched_block[static_cast<size_t>(cand_in_base[static_cast<size_t>(pos)])];
      insn.luid = pos;
      cand_seq.push_back(std::move(insn));
    }
    absl::btree_map<int, absl::btree_set<int>> cand_missing;
    if (compute_missing_barriers(cand_seq, &cand_missing) >= base_missing_count) continue;
    absl::btree_set<int> cand_excl;
    const sched_model::Sched1ProjectionView cand_view = v.Project(cand_seq, &cand_excl);
    if (!v.IsOrderSafe(cand_in_base, cand_excl) || !v.ReplaysSched2Target(cand_seq)) continue;
    const bool s1_ach =
        cand_view.core_insns.size() <= 1 ||
        sched_model::IsAchievable(cand_view.core_insns, cand_view.facts_s1, mm,
                                  sched_model::Phase::kSched1, cand_view.live_at_end_s1);
    if (s1_ach) {
      ApplyReorderedSchedRegion(out_blk, base_region, cand_in_base);
      return;
    }
    if (!fallback_cand.has_value()) fallback_cand = std::move(cand_in_base);
  }
  if (fallback_cand.has_value()) {
    ApplyReorderedSchedRegion(out_blk, base_region, *fallback_cand);
  }
}

// Mirrors `local-alloc.c:1598-1695` (`qty_compare_1`, `qty_sugg_compare_1`):
// integer priority `floor((floor_log2(n_refs) * n_refs * qty_size / span) * 10000)`.
int ComputeLocalQtyPriority(int n_refs, int qty_size, int birth_half, int death_half) {
  const int span = death_half - birth_half;
  if (n_refs <= 0 || qty_size <= 0 || span <= 0) return 0;
  int log2_refs = 0;
  for (int v = n_refs; v > 1; v >>= 1) ++log2_refs;
  return static_cast<int>(
      (static_cast<double>(log2_refs * n_refs * qty_size) / static_cast<double>(span)) * 10000.0);
}

// Mirrors `local-alloc.c:1266-1297, 1855-1870`: returns true iff `SET_SRC`
// references `regno` as a direct `REG`/`SUBREG` operand (never inside `MEM`).
bool IsDirectRegOperandOfSetSrc(const RtlExpr& pat, int regno) {
  const RtlExpr* set = (pat.IsSet() && pat.children.size() == 2) ? &pat : nullptr;
  if (set == nullptr && pat.op == RtlOp::kParallel) {
    for (const RtlExpr& ch : pat.children) {
      if (ch.IsSet() && ch.children.size() == 2) {
        set = &ch;
        break;
      }
    }
  }
  if (set == nullptr || set->SetSrc().op == RtlOp::kMem) return false;
  auto is_reg = [&](const RtlExpr& e) {
    const RtlExpr* r = (e.op == RtlOp::kSubreg && !e.children.empty()) ? &e.children[0] : &e;
    return r->IsHardReg() && !r->IsArgPointerReg() && r->RegNo() == regno;
  };
  const RtlExpr& src = set->SetSrc();
  return is_reg(src) || std::any_of(src.children.begin(), src.children.end(), is_reg);
}

struct LocalQtyEstimate {
  int hr = -1, nregs = 1, qty_size = 4;
  int birth_ci = -1, death_ci = -1, birth_seq = -1, death_seq = -1;
  int n_refs = 0, copy_sugg_cnt = 0, priority = 0;
  uint64_t copy_sugg_mask = 0;
  bool clobber_birth = false, is_di_libcall = false;
  bool crosses_call = false, live_out = false, in_fp = false, is_pseudo = false;
};

struct LocalPriorityInversion {
  LocalQtyEstimate a;
  LocalQtyEstimate b;
};

struct LocalCiRw {
  uint64_t r_mask = 0, w_mask = 0;
  std::array<int, 64> r_cnt{};
  int dh = -1, dnr = 1, db = 4;
  bool dc = false, dsub = false;
};

uint64_t LocalAllocRegMask64(int r, int nr) {
  uint64_t m = 0;
  for (int w = 0; w < nr && r + w < 64; ++w) {
    if (r + w >= 0) m |= (uint64_t{1} << (r + w));
  }
  return m;
}

LocalCiRw CollectLocalAllocInsnRw(const sched_model::Insn& insn,
                                  const sched_model::MachineModel& mm, uint64_t call_used_mask) {
  LocalCiRw out;
  auto add_r = [&](const RtlExpr& e) {
    if (!e.IsHardReg() || e.IsArgPointerReg() || e.RegNo() < 0 || e.RegNo() >= 64) return;
    out.r_mask |= LocalAllocRegMask64(e.RegNo(), std::max(1, mm.HardRegNRegs(e.RegNo(), e.mode)));
    out.r_cnt[static_cast<size_t>(e.RegNo())] += 1;
  };
  auto walk_r = [&](const RtlExpr& root) {
    root.Visit([&](const RtlExpr& e) {
      if (e.op == RtlOp::kReg) add_r(e);
    });
  };
  const bool is_scratch = IsMipsMatchScratchParallel(insn.pn.pattern);
  auto record_def = [&](const RtlExpr& reg, bool clob, bool sub) {
    const int nr = std::max(1, mm.HardRegNRegs(reg.RegNo(), reg.mode));
    out.w_mask |= LocalAllocRegMask64(reg.RegNo(), nr);
    if (sub && nr > 1) {
      out.r_mask |= LocalAllocRegMask64(reg.RegNo(), nr);
      out.r_cnt[static_cast<size_t>(reg.RegNo())] += 1;
      out.dsub = true;
    }
    if (out.dh < 0) {
      out.dh = reg.RegNo();
      out.dnr = nr;
      out.db = nr * 4;
      out.dc = clob;
    }
  };
  auto handle = [&](const RtlExpr& elem) {
    if (elem.IsSet() && elem.children.size() == 2) {
      const RtlExpr& d = elem.SetDest();
      const RtlExpr* inner = (d.op == RtlOp::kSubreg && !d.children.empty()) ? &d.children[0] : &d;
      if (inner->IsHardReg() && !inner->IsArgPointerReg() && inner->RegNo() >= 0 &&
          inner->RegNo() < 64) {
        record_def(*inner, /*clob=*/false, d.op == RtlOp::kSubreg);
      } else {
        walk_r(d);
      }
      walk_r(elem.SetSrc());
    } else if (elem.op == RtlOp::kClobber && elem.children.size() == 1 && !is_scratch &&
               elem.children[0].IsHardReg() && !elem.children[0].IsArgPointerReg() &&
               elem.children[0].RegNo() >= 0 && elem.children[0].RegNo() < 64) {
      record_def(elem.children[0], /*clob=*/true, /*sub=*/false);
    } else if (elem.op != RtlOp::kClobber) {
      walk_r(elem);
    }
  };
  if (insn.pn.pattern.op == RtlOp::kParallel) {
    for (const RtlExpr& ch : insn.pn.pattern.children) handle(ch);
  } else {
    handle(insn.pn.pattern);
  }
  for (const RtlExpr& fu : insn.pn.call_fusage) {
    if (fu.op == RtlOp::kUse && !fu.children.empty()) walk_r(fu.children[0]);
  }
  if (insn.kind == sched_model::Insn::Kind::kCall) out.w_mask |= call_used_mask;
  return out;
}

bool CorePatternDefIsPseudo(const RtlExpr& p) {
  if (p.op == RtlOp::kClobber && p.children.size() == 1 && p.children[0].IsReg()) {
    return p.children[0].RegNo() >= kMipsFirstPseudoRegister;
  }
  const RtlExpr* s = (p.IsSet() && p.children.size() == 2) ? &p : nullptr;
  if (s == nullptr && p.op == RtlOp::kParallel) {
    for (const RtlExpr& ch : p.children) {
      if (ch.IsSet() && ch.children.size() == 2) {
        s = &ch;
        break;
      }
    }
  }
  if (s == nullptr) return false;
  const RtlExpr& d = s->SetDest();
  const RtlExpr* r = (d.op == RtlOp::kSubreg && !d.children.empty()) ? &d.children[0] : &d;
  return r->IsReg() && r->RegNo() >= kMipsFirstPseudoRegister;
}

// Mirrors `local-alloc.c:1266-1365, 1954-1970, 2056-2058` + `flow.c:2504-2534,
// 2599-2625`: reconstructs approximate pre-`local_alloc` quantities and
// non-pseudo half-step occupancy `base_busy_half` over `view`.
void CollectLocalAllocQtyInfo(const std::vector<sched_model::Insn>& seq,
                              const sched_model::Sched1ProjectionView& view, int prologue_end,
                              size_t b, const sched_model::MachineModel& mm,
                              const absl::btree_set<int>& live_at_end_s2,
                              std::vector<LocalQtyEstimate>* qtys_out,
                              std::vector<uint64_t>* base_busy_half_out) {
  qtys_out->clear();
  base_busy_half_out->clear();
  std::vector<int> local_seq;
  absl::btree_map<int, const sched_model::Insn*> seq_to_core;
  absl::btree_set<int> pinned_seqs;
  for (int orig : view.pinned_prefix_orig_indices) {
    local_seq.push_back(prologue_end + orig);
    pinned_seqs.insert(prologue_end + orig);
  }
  for (size_t ci = 0; ci < view.core_to_orig_index.size(); ++ci) {
    const int sidx = prologue_end + view.core_to_orig_index[ci];
    local_seq.push_back(sidx);
    seq_to_core[sidx] = &view.core_insns[ci];
  }
  std::sort(local_seq.begin(), local_seq.end());
  local_seq.erase(std::unique(local_seq.begin(), local_seq.end()), local_seq.end());
  const int m = static_cast<int>(local_seq.size());
  if (m <= 1) return;

  uint64_t call_used_mask = 0;
  for (int r = 0; r < 64; ++r) {
    if (mm.CallUsed(r)) call_used_mask |= (uint64_t{1} << r);
  }
  std::vector<LocalCiRw> ci_rw(static_cast<size_t>(m));
  for (int ci = 0; ci < m; ++ci) {
    ci_rw[static_cast<size_t>(ci)] = CollectLocalAllocInsnRw(
        seq[static_cast<size_t>(local_seq[static_cast<size_t>(ci)])], mm, call_used_mask);
  }
  std::vector<uint64_t> live_before(static_cast<size_t>(m), 0),
      live_after(static_cast<size_t>(m), 0);
  uint64_t cur_live = 0;
  for (int r : live_at_end_s2) {
    if (r >= 0 && r < 64) cur_live |= (uint64_t{1} << r);
  }
  for (int ci = m - 1; ci >= 0; --ci) {
    live_after[static_cast<size_t>(ci)] = cur_live;
    cur_live =
        (cur_live & ~ci_rw[static_cast<size_t>(ci)].w_mask) | ci_rw[static_cast<size_t>(ci)].r_mask;
    live_before[static_cast<size_t>(ci)] = cur_live;
  }

  auto is_arg_reg = [](int r) {
    return (r >= sched_model::detail::kMipsArgRegFirst &&
            r <= sched_model::detail::kMipsArgRegLast) ||
           (r >= sched_model::detail::kMipsFpArgRegFirst &&
            r <= sched_model::detail::kMipsFpArgRegLast);
  };
  auto is_pseudo_def = [&](int sidx) {
    if (pinned_seqs.contains(sidx)) return true;
    auto it = seq_to_core.find(sidx);
    return it != seq_to_core.end() && CorePatternDefIsPseudo(it->second->pn.pattern);
  };

  std::vector<LocalQtyEstimate>& qtys = *qtys_out;
  std::array<int, 64> active;
  active.fill(-1);
  auto close_active = [&](int q_idx) {
    if (q_idx < 0) return;
    const LocalQtyEstimate& q = qtys[static_cast<size_t>(q_idx)];
    for (int w = 0; w < q.nregs && q.hr + w < 64; ++w) {
      if (active[static_cast<size_t>(q.hr + w)] == q_idx) {
        active[static_cast<size_t>(q.hr + w)] = -1;
      }
    }
  };
  base_busy_half_out->assign(static_cast<size_t>(2 * m), 0);
  bool prev_was_call = false;
  for (int ci = 0; ci < m; ++ci) {
    const int sidx = local_seq[static_cast<size_t>(ci)];
    const sched_model::Insn& insn = seq[static_cast<size_t>(sidx)];
    const LocalCiRw& rw = ci_rw[static_cast<size_t>(ci)];
    const std::array<int, 64> active_before = active;
    if (insn.kind == sched_model::Insn::Kind::kCall) {
      for (int r = 0; r < 64; ++r) {
        if (active[static_cast<size_t>(r)] >= 0) {
          qtys[static_cast<size_t>(active[static_cast<size_t>(r)])].crosses_call = true;
          if (mm.CallUsed(r)) close_active(active[static_cast<size_t>(r)]);
        }
      }
      prev_was_call = true;
    } else {
      absl::btree_set<int> touched_q;
      for (int r = 0; r < 64; ++r) {
        if (rw.r_cnt[static_cast<size_t>(r)] > 0 && active[static_cast<size_t>(r)] >= 0) {
          const int qi = active[static_cast<size_t>(r)];
          if (touched_q.insert(qi).second) {
            qtys[static_cast<size_t>(qi)].n_refs += rw.r_cnt[static_cast<size_t>(r)];
            qtys[static_cast<size_t>(qi)].death_ci = ci;
            qtys[static_cast<size_t>(qi)].death_seq = sidx;
          }
        }
      }
      if (insn.pn.pattern.IsSet() && insn.pn.pattern.children.size() == 2 &&
          insn.pn.pattern.SetDest().IsHardReg() && insn.pn.pattern.SetSrc().IsHardReg()) {
        const int sr = insn.pn.pattern.SetSrc().RegNo(), dr = insn.pn.pattern.SetDest().RegNo();
        if (sr >= 0 && sr < 64 && dr >= 0 && dr < 64 && active[static_cast<size_t>(sr)] >= 0 &&
            (insn.pn.pattern.SetDest().flags.integrated || is_arg_reg(dr)) &&
            !is_pseudo_def(sidx)) {
          LocalQtyEstimate& sq = qtys[static_cast<size_t>(active[static_cast<size_t>(sr)])];
          if ((sq.copy_sugg_mask & (uint64_t{1} << dr)) == 0) {
            sq.copy_sugg_mask |= (uint64_t{1} << dr);
            ++sq.copy_sugg_cnt;
          }
        }
      }
      const bool has_libcall =
          std::any_of(insn.pn.reg_notes.begin(), insn.pn.reg_notes.end(),
                      [](const RtlRegNote& rn) { return rn.kind == RtlMachineMode::kRegLibcall; });
      const bool kills_dh =
          rw.dh >= 0 && std::any_of(insn.pn.reg_notes.begin(), insn.pn.reg_notes.end(),
                                    [&](const RtlRegNote& rn) {
                                      return rn.kind == RtlMachineMode::kRegDead &&
                                             rn.datum.IsHardReg() && !rn.datum.IsArgPointerReg() &&
                                             rn.datum.RegNo() == rw.dh;
                                    });
      if (rw.dh >= 0) {
        const int cur_q = active[static_cast<size_t>(rw.dh)];
        const bool continues_cur_q =
            !rw.dc && cur_q >= 0 && qtys[static_cast<size_t>(cur_q)].hr == rw.dh &&
            (rw.dsub || (rw.r_cnt[static_cast<size_t>(rw.dh)] > 0 &&
                         (!kills_dh || (rw.dnr == qtys[static_cast<size_t>(cur_q)].nregs &&
                                        IsDirectRegOperandOfSetSrc(insn.pn.pattern, rw.dh)))));
        if (continues_cur_q) {
          LocalQtyEstimate& q = qtys[static_cast<size_t>(cur_q)];
          q.n_refs += 1;
          q.death_ci = ci;
          q.death_seq = sidx;
        } else {
          for (int w = 0; w < rw.dnr && rw.dh + w < 64; ++w) {
            close_active(active[static_cast<size_t>(rw.dh + w)]);
          }
          if ((rw.dh >= 2 && rw.dh <= 25) || (rw.dh >= 32 && rw.dh <= 63)) {
            LocalQtyEstimate q;
            q.hr = rw.dh;
            q.nregs = rw.dnr;
            q.qty_size = rw.db;
            q.birth_ci = q.death_ci = ci;
            q.birth_seq = q.death_seq = sidx;
            q.n_refs = 1;
            q.clobber_birth = rw.dc;
            q.is_di_libcall = rw.dc && has_libcall && rw.dnr == 2;
            q.in_fp = (rw.dh >= 32);
            q.is_pseudo = is_pseudo_def(sidx);
            if (!rw.dc && insn.pn.pattern.IsSet() && insn.pn.pattern.children.size() == 2 &&
                insn.pn.pattern.SetSrc().IsHardReg()) {
              const int sr = insn.pn.pattern.SetSrc().RegNo();
              if (sr >= 0 && sr < 64 &&
                  ((b == 0 && is_arg_reg(sr) && pinned_seqs.contains(sidx)) ||
                   (prev_was_call && (sr == 2 || sr == 32)))) {
                q.copy_sugg_mask |= (uint64_t{1} << sr);
                q.copy_sugg_cnt = 1;
              }
            }
            const int qi = static_cast<int>(qtys.size());
            qtys.push_back(q);
            for (int w = 0; w < rw.dnr && rw.dh + w < 64; ++w) {
              active[static_cast<size_t>(rw.dh + w)] = qi;
            }
          }
        }
      }
      for (const RtlRegNote& rn : insn.pn.reg_notes) {
        if (rn.kind == RtlMachineMode::kRegDead && rn.datum.IsHardReg() &&
            !rn.datum.IsArgPointerReg() && rn.datum.RegNo() >= 0 && rn.datum.RegNo() < 64 &&
            rn.datum.RegNo() != rw.dh) {
          close_active(active[static_cast<size_t>(rn.datum.RegNo())]);
        }
      }
      prev_was_call = false;
    }
    const uint64_t before_m = live_before[static_cast<size_t>(ci)] | rw.r_mask;
    const uint64_t after_m = live_after[static_cast<size_t>(ci)] | rw.w_mask;
    for (int r = 0; r < 64; ++r) {
      const uint64_t bit = uint64_t{1} << r;
      if ((before_m & bit) != 0 &&
          (active_before[static_cast<size_t>(r)] < 0 ||
           !qtys[static_cast<size_t>(active_before[static_cast<size_t>(r)])].is_pseudo)) {
        (*base_busy_half_out)[static_cast<size_t>(2 * ci)] |= bit;
      }
      if ((after_m & bit) != 0 &&
          (active[static_cast<size_t>(r)] < 0 ||
           !qtys[static_cast<size_t>(active[static_cast<size_t>(r)])].is_pseudo)) {
        (*base_busy_half_out)[static_cast<size_t>(2 * ci + 1)] |= bit;
      }
    }
  }
  for (LocalQtyEstimate& q : qtys) {
    if (q.death_ci >= 0 &&
        (live_after[static_cast<size_t>(q.death_ci)] & LocalAllocRegMask64(q.hr, q.nregs)) != 0) {
      q.live_out = true;
    }
    q.priority = ComputeLocalQtyPriority(
        q.n_refs, q.qty_size, 2 * q.birth_ci - (q.clobber_birth ? 1 : 0), 2 * q.death_ci);
  }
}

// Mirrors `local-alloc.c:1469-1540, 1598-1695, 2108-2182`: detects overlapping
// local pseudo quantities `(qa, qb)` where `qa.hr < qb.hr`, `qb.priority >
// qa.priority`, and `qa.hr` is unoccupied across `qb`'s lifetime `[b_bh, b_dh)`.
std::vector<LocalPriorityInversion> FindLocalAllocPriorityInversions(
    const std::vector<LocalQtyEstimate>& qtys, const std::vector<uint64_t>& base_busy_half) {
  std::vector<LocalPriorityInversion> invs;
  const int n_half = static_cast<int>(base_busy_half.size());
  for (size_t ia = 0; ia < qtys.size(); ++ia) {
    const LocalQtyEstimate& qa = qtys[ia];
    if (!qa.is_pseudo || qa.crosses_call || qa.live_out || qa.death_ci <= qa.birth_ci ||
        qa.priority <= 0) {
      continue;
    }
    const int a_bh = 2 * qa.birth_ci - (qa.clobber_birth ? 1 : 0), a_dh = 2 * qa.death_ci;
    for (size_t ib = 0; ib < qtys.size(); ++ib) {
      if (ia == ib) continue;
      const LocalQtyEstimate& qb = qtys[ib];
      if (!qb.is_pseudo || qb.crosses_call || qb.live_out || qb.death_ci <= qb.birth_ci ||
          qa.in_fp != qb.in_fp || qa.nregs != qb.nregs || qa.hr >= qb.hr ||
          (qb.copy_sugg_mask & LocalAllocRegMask64(qb.hr, qb.nregs)) != 0 ||
          qa.copy_sugg_cnt != qb.copy_sugg_cnt) {
        continue;
      }
      const int b_bh = 2 * qb.birth_ci - (qb.clobber_birth ? 1 : 0), b_dh = 2 * qb.death_ci;
      const bool equal_pri_birth_inv =
          !qa.is_di_libcall && !qb.is_di_libcall && qb.priority == qa.priority && ib < ia;
      if (std::max(a_bh, b_bh) >= std::min(a_dh, b_dh) || qb.priority < qa.priority ||
          (qb.priority == qa.priority && !equal_pri_birth_inv)) {
        continue;
      }

      const uint64_t am = LocalAllocRegMask64(qa.hr, qb.nregs);
      bool free_for_b = true;
      for (int h = std::max(0, b_bh); h < std::min(n_half, b_dh); ++h) {
        if ((base_busy_half[static_cast<size_t>(h)] & am) != 0) {
          free_for_b = false;
          break;
        }
      }
      for (size_t ic = 0; ic < qtys.size() && free_for_b; ++ic) {
        if (ic == ia || ic == ib) continue;
        const LocalQtyEstimate& qc = qtys[ic];
        if ((LocalAllocRegMask64(qc.hr, qc.nregs) & am) == 0) continue;
        const int c_bh = 2 * qc.birth_ci - (qc.clobber_birth ? 1 : 0), c_dh = 2 * qc.death_ci;
        if (std::max(c_bh, b_bh) >= std::min(c_dh, b_dh)) continue;
        const bool c_pass1 =
            qc.copy_sugg_cnt > 0 && (qc.copy_sugg_mask & LocalAllocRegMask64(qc.hr, qc.nregs)) != 0;
        if (!qc.is_pseudo || qc.crosses_call || qc.live_out || c_pass1 ||
            qc.priority > qb.priority || (qc.priority == qb.priority && ic < ib)) {
          free_for_b = false;
        }
      }
      if (free_for_b) invs.push_back(LocalPriorityInversion{qa, qb});
    }
  }
  return invs;
}

template <typename TryAcceptFn>
bool TrySinkDiLibcallForInversion(const std::vector<sched_model::Insn>& cur_seq,
                                  const LocalPriorityInversion& inv, int prologue_end,
                                  int epilogue_begin, const sched_model::MachineModel& mm,
                                  const sched_model::PostReloadStackLayout& stack_layout,
                                  TryAcceptFn&& try_accept) {
  const int n = static_cast<int>(cur_seq.size());
  const int c = inv.a.birth_seq;
  std::vector<int> unit = {c};
  int s_last = c;
  for (int k = c + 1; k < inv.a.death_seq; ++k) {
    const sched_model::Insn& ki = cur_seq[static_cast<size_t>(k)];
    if (ki.kind != sched_model::Insn::Kind::kInsn) break;
    int kr = -1, knr = 0;
    const bool is_sub = ExtractSubregDestHardReg(ki.pn.pattern, mm, &kr, &knr) && kr == inv.a.hr &&
                        knr == inv.a.nregs;
    const bool is_ret =
        ki.pn.pattern.IsSet() && ki.pn.pattern.SetDest().IsHardReg() &&
        ki.pn.pattern.SetDest().RegNo() == inv.a.hr &&
        std::any_of(ki.pn.reg_notes.begin(), ki.pn.reg_notes.end(),
                    [](const RtlRegNote& rn) { return rn.kind == RtlMachineMode::kRegRetval; });
    if (is_sub || is_ret) {
      unit.push_back(k);
      s_last = k;
    }
  }
  if (unit.size() < 2) return false;
  absl::btree_set<int> uset(unit.begin(), unit.end());
  std::bitset<kMipsFirstPseudoRegister> dead_in_u, reads_in_u, a_span;
  for (int w = 0; w < inv.a.nregs && inv.a.hr + w < kMipsFirstPseudoRegister; ++w) {
    a_span.set(static_cast<size_t>(inv.a.hr + w));
  }
  for (int idx : unit) {
    InsnMoveRw rw;
    AccumulateInsnMoveRw(cur_seq[static_cast<size_t>(idx)], mm, &rw);
    reads_in_u |= (rw.reads & ~a_span);
    dead_in_u |= rw.deaths;
  }
  for (int k = s_last - 1; k >= std::max(prologue_end, c - 2); --k) {
    if (uset.contains(k)) continue;
    const sched_model::Insn& ki = cur_seq[static_cast<size_t>(k)];
    if (ki.kind != sched_model::Insn::Kind::kInsn || !ki.pn.pattern.IsSet() ||
        !ki.pn.pattern.SetDest().IsHardReg()) {
      if (k < c) break;
      continue;
    }
    const int tr = ki.pn.pattern.SetDest().RegNo();
    const bool ok_tr =
        tr >= 0 && tr < kMipsFirstPseudoRegister && reads_in_u.test(static_cast<size_t>(tr));
    const bool is_paired_reload = ok_tr && uset.contains(k + 1) &&
                                  sched_model::IsAdjacentReloadContiguityPair(
                                      ki, cur_seq[static_cast<size_t>(k + 1)], mm, stack_layout);
    if (!ok_tr || (!dead_in_u.test(static_cast<size_t>(tr)) && !is_paired_reload)) {
      if (k < c) break;
      continue;
    }
    uset.insert(k);
    InsnMoveRw rw;
    AccumulateInsnMoveRw(ki, mm, &rw);
    if (!rw.reads.test(static_cast<size_t>(tr))) reads_in_u.reset(static_cast<size_t>(tr));
    reads_in_u |= (rw.reads & ~a_span);
    dead_in_u |= rw.deaths;
  }
  unit.assign(uset.begin(), uset.end());
  InsnMoveRw moved_rw;
  int max_sink = inv.a.death_seq;
  for (int m = unit.front(); m < inv.a.death_seq; ++m) {
    if (uset.contains(m)) {
      AccumulateInsnMoveRw(cur_seq[static_cast<size_t>(m)], mm, &moved_rw);
    } else if (HasMovePastHazard(moved_rw, cur_seq[static_cast<size_t>(m)], mm)) {
      max_sink = m;
      break;
    }
  }
  std::vector<int> targets;
  for (int p = max_sink; p >= s_last + 1; --p) {
    const sched_model::Insn& prev = cur_seq[static_cast<size_t>(p - 1)];
    int pr = -1, pnr = 0;
    if (ExtractSubregDestHardReg(prev.pn.pattern, mm, &pr, &pnr) ||
        std::any_of(prev.pn.reg_notes.begin(), prev.pn.reg_notes.end(),
                    [](const RtlRegNote& rn) { return rn.kind == RtlMachineMode::kRegRetval; })) {
      targets.push_back(p);
    }
  }
  for (int p = max_sink; p >= s_last + 1 && targets.size() < 12; --p) {
    if (std::find(targets.begin(), targets.end(), p) == targets.end()) targets.push_back(p);
  }
  for (int sink_pos : targets) {
    if (!SplitsAdjacentReloadPairAtBoundary(cur_seq, sink_pos, prologue_end, epilogue_begin, uset,
                                            mm, stack_layout) &&
        try_accept(BuildRelocatedOrder(n, unit, uset, sink_pos))) {
      return true;
    }
  }
  return false;
}

template <typename TryAcceptFn>
bool TrySinkDeathChainForInversion(const std::vector<sched_model::Insn>& cur_seq,
                                   const LocalPriorityInversion& inv, int prologue_end,
                                   int epilogue_begin, const sched_model::MachineModel& mm,
                                   const sched_model::PostReloadStackLayout& stack_layout,
                                   TryAcceptFn&& try_accept) {
  auto sp_store_end = [&](int idx) -> int {
    if (idx + 1 >= epilogue_begin) return idx + 1;
    const RtlExpr& p0 = cur_seq[static_cast<size_t>(idx)].pn.pattern;
    const RtlExpr& p1 = cur_seq[static_cast<size_t>(idx + 1)].pn.pattern;
    int base = -1;
    int64_t off = 0, sz = 0;
    if (p0.IsSet() && p0.SetDest().IsHardReg() && p1.IsSet() && p1.SetDest().IsMem() &&
        ExtractStackBaseDispMem(p1.SetDest(), &base, &off, &sz) && base == kMipsSpRegno) {
      const RtlExpr* src = &p1.SetSrc();
      if (src->op == RtlOp::kSubreg && !src->children.empty()) src = &src->children[0];
      if (src->IsHardReg() && src->RegNo() == p0.SetDest().RegNo()) return idx + 2;
    }
    return idx + 1;
  };
  const int b_end = sp_store_end(inv.b.death_seq);
  const int sink_pos = sp_store_end(inv.a.death_seq);
  if (b_end >= sink_pos) return false;
  int chain_begin = inv.b.death_seq;
  std::bitset<kMipsFirstPseudoRegister> b_span;
  for (int w = 0; w < inv.b.nregs && inv.b.hr + w < kMipsFirstPseudoRegister; ++w) {
    b_span.set(static_cast<size_t>(inv.b.hr + w));
  }
  while (chain_begin > inv.b.birth_seq) {
    InsnMoveRw prw;
    AccumulateInsnMoveRw(cur_seq[static_cast<size_t>(chain_begin - 1)], mm, &prw);
    if ((prw.reads & b_span).any() && (prw.writes & b_span).none() && !prw.mem_write) {
      --chain_begin;
    } else {
      break;
    }
  }
  std::vector<int> starts = {chain_begin};
  if (chain_begin < inv.b.death_seq) starts.push_back(inv.b.death_seq);
  for (int u_beg : starts) {
    std::vector<int> unit;
    for (int k = u_beg; k < b_end; ++k) unit.push_back(k);
    const absl::btree_set<int> uset(unit.begin(), unit.end());
    InsnMoveRw moved_rw;
    bool hazard = false;
    for (int m = u_beg; m < sink_pos && !hazard; ++m) {
      if (uset.contains(m)) {
        AccumulateInsnMoveRw(cur_seq[static_cast<size_t>(m)], mm, &moved_rw);
      } else {
        hazard = HasMovePastHazard(moved_rw, cur_seq[static_cast<size_t>(m)], mm);
      }
    }
    if (!hazard &&
        !SplitsAdjacentReloadPairAtBoundary(cur_seq, sink_pos, prologue_end, epilogue_begin, uset,
                                            mm, stack_layout) &&
        try_accept(BuildRelocatedOrder(static_cast<int>(cur_seq.size()), unit, uset, sink_pos))) {
      return true;
    }
  }
  return false;
}

// Mirrors `local-alloc.c:1469-1540, 1598-1623` (`block_alloc`, `qty_compare_1`)
// + `reload1.c:emit_reload_insns`: when `sched2` hoisted `inv.b`'s def ahead of
// `inv.a`'s def (creating a priority or equal-priority birth-order tie-break
// inversion), tries hoisting `inv.a`'s def (with any immediately preceding
// input-reload move/load feeding it) ahead of `inv.b.birth_seq`, optionally
// also hoisting `inv.a.death_seq` ahead of `inv.b.death_seq`.
template <typename TryAcceptFn>
bool TryHoistQtyDefAndDeathForInversion(const std::vector<sched_model::Insn>& cur_seq,
                                        const LocalPriorityInversion& inv, int prologue_end,
                                        int epilogue_begin, const sched_model::MachineModel& mm,
                                        const sched_model::PostReloadStackLayout& stack_layout,
                                        TryAcceptFn&& try_accept) {
  const int n = static_cast<int>(cur_seq.size());
  if (inv.b.birth_seq < prologue_end || inv.b.birth_seq >= inv.a.birth_seq ||
      inv.a.birth_seq >= epilogue_begin) {
    return false;
  }
  auto is_input_reload_for_rw = [&](int idx, const InsnMoveRw& user_rw) -> bool {
    const sched_model::Insn& insn = cur_seq[static_cast<size_t>(idx)];
    if (insn.kind != sched_model::Insn::Kind::kInsn || !insn.pn.pattern.IsSet() ||
        insn.pn.pattern.children.size() != 2 || !insn.pn.pattern.SetDest().IsHardReg()) {
      return false;
    }
    const RtlExpr& src = insn.pn.pattern.SetSrc();
    if (!src.IsHardReg() && src.op != RtlOp::kMem && src.op != RtlOp::kConstDouble) return false;
    InsnMoveRw prw;
    AccumulateInsnMoveRw(insn, mm, &prw);
    return !prw.mem_write && (prw.writes & user_rw.reads).any();
  };
  auto build_hoist_unit = [&](int tail_idx, int min_pos) -> std::vector<int> {
    std::vector<int> unit = {tail_idx};
    InsnMoveRw urw;
    AccumulateInsnMoveRw(cur_seq[static_cast<size_t>(tail_idx)], mm, &urw);
    int beg = tail_idx;
    while (beg > min_pos && (tail_idx - beg) < 2 && is_input_reload_for_rw(beg - 1, urw)) {
      --beg;
      unit.insert(unit.begin(), beg);
      AccumulateInsnMoveRw(cur_seq[static_cast<size_t>(beg)], mm, &urw);
    }
    return unit;
  };
  auto can_hoist = [&](const std::vector<sched_model::Insn>& seq, const std::vector<int>& unit,
                       const absl::btree_set<int>& uset, int target_pos) -> bool {
    if (unit.empty() || target_pos < prologue_end || target_pos >= unit.front()) return false;
    InsnMoveRw unit_rw;
    for (int k : unit) {
      if (seq[static_cast<size_t>(k)].kind != sched_model::Insn::Kind::kInsn) return false;
      AccumulateInsnMoveRw(seq[static_cast<size_t>(k)], mm, &unit_rw);
    }
    for (int m = target_pos; m < unit.front(); ++m) {
      if (!uset.contains(m) && HasMovePastHazard(unit_rw, seq[static_cast<size_t>(m)], mm)) {
        return false;
      }
    }
    return !SplitsAdjacentReloadPairAtBoundary(seq, target_pos, prologue_end, epilogue_begin, uset,
                                               mm, stack_layout);
  };

  const std::vector<int> def_unit = build_hoist_unit(inv.a.birth_seq, inv.b.birth_seq);
  const absl::btree_set<int> def_set(def_unit.begin(), def_unit.end());
  if (!can_hoist(cur_seq, def_unit, def_set, inv.b.birth_seq)) return false;
  const std::vector<int> perm1 = BuildRelocatedOrder(n, def_unit, def_set, inv.b.birth_seq);
  if (try_accept(perm1)) return true;

  if (inv.a.death_seq <= inv.b.death_seq || inv.a.death_seq >= epilogue_begin ||
      inv.a.death_seq == inv.a.birth_seq) {
    return false;
  }
  std::vector<sched_model::Insn> seq1;
  seq1.reserve(static_cast<size_t>(n));
  int a_death1 = -1, b_death1 = -1;
  for (int pos = 0; pos < n; ++pos) {
    const int ci = perm1[static_cast<size_t>(pos)];
    if (ci == inv.a.death_seq) a_death1 = pos;
    if (ci == inv.b.death_seq) b_death1 = pos;
    sched_model::Insn insn = cur_seq[static_cast<size_t>(ci)];
    insn.luid = pos;
    seq1.push_back(std::move(insn));
  }
  if (a_death1 < 0 || b_death1 < 0 || b_death1 >= a_death1) return false;
  const std::vector<int> death_unit = {a_death1};
  const absl::btree_set<int> death_set = {a_death1};
  if (!can_hoist(seq1, death_unit, death_set, b_death1)) return false;
  const std::vector<int> sub_perm = BuildRelocatedOrder(n, death_unit, death_set, b_death1);
  std::vector<int> perm2(static_cast<size_t>(n));
  for (int pos = 0; pos < n; ++pos) {
    perm2[static_cast<size_t>(pos)] =
        perm1[static_cast<size_t>(sub_perm[static_cast<size_t>(pos)])];
  }
  return try_accept(perm2);
}

// Mirrors `local-alloc.c:1469-1540, 1598-1695, 2158-2182` + `optabs.c:2485-2526`
// + `sched.c`: re-sinks `sched2`-hoisted multi-word `REG_LIBCALL` def units or
// local death chains that create proven `block_alloc` priority inversions,
// strictly gated on `HasMovePastHazard`, `SplitsAdjacentReloadPairAtBoundary`,
// `PreservesPostReloadOrderSafety`, exact `kSched2` replay, and
// `IsSched1ViewCommittedAchievable`.
void ResolveLocalAllocPriorityInversionsIfVerified(RtlBasicBlock* out_blk,
                                                   const RtlBasicBlock& target_blk, size_t b,
                                                   const sched_model::MachineModel& mm,
                                                   const sched_model::RegFacts& facts_s2,
                                                   const sched_model::CfgSched1Context& cfg_ctx,
                                                   const RtlControlFlowGraph& live_cfg) {
  PostReloadSched2BlockVerifier v;
  if (!v.Init(*out_blk, target_blk, b, mm, facts_s2, cfg_ctx, live_cfg, 3, 2)) return;
  auto analyze = [&](const std::vector<sched_model::Insn>& seq,
                     const sched_model::Sched1ProjectionView& view,
                     std::vector<LocalQtyEstimate>* qtys_out = nullptr) {
    std::vector<LocalQtyEstimate> qtys;
    std::vector<uint64_t> base_busy;
    CollectLocalAllocQtyInfo(seq, view, v.bounds.prologue_end, b, mm, v.live_at_end_s2, &qtys,
                             &base_busy);
    std::vector<LocalPriorityInversion> invs = FindLocalAllocPriorityInversions(qtys, base_busy);
    if (qtys_out != nullptr) *qtys_out = std::move(qtys);
    return invs;
  };

  std::vector<int> cur_in_base(static_cast<size_t>(v.n));
  std::iota(cur_in_base.begin(), cur_in_base.end(), 0);
  std::vector<sched_model::Insn> cur_seq = v.base_region.sched_block;
  bool changed = false;

  for (int round = 0; round < 8; ++round) {
    absl::btree_set<int> cur_excl;
    const sched_model::Sched1ProjectionView cur_view = v.Project(cur_seq, &cur_excl);
    std::vector<LocalQtyEstimate> cur_qtys;
    const std::vector<LocalPriorityInversion> cur_invs = analyze(cur_seq, cur_view, &cur_qtys);
    if (cur_invs.empty()) break;

    auto try_accept = [&](const std::vector<int>& perm_in_cur) -> bool {
      std::vector<int> cand_in_base(static_cast<size_t>(v.n));
      std::vector<sched_model::Insn> cand_seq;
      cand_seq.reserve(static_cast<size_t>(v.n));
      for (int pos = 0; pos < v.n; ++pos) {
        const int ci = perm_in_cur[static_cast<size_t>(pos)];
        cand_in_base[static_cast<size_t>(pos)] = cur_in_base[static_cast<size_t>(ci)];
        sched_model::Insn insn = cur_seq[static_cast<size_t>(ci)];
        insn.luid = pos;
        cand_seq.push_back(std::move(insn));
      }
      absl::btree_set<int> cand_excl;
      const sched_model::Sched1ProjectionView cand_view = v.Project(cand_seq, &cand_excl);
      if (cand_view.has_displaced_di_subreg_output_reload ||
          analyze(cand_seq, cand_view).size() >= cur_invs.size() ||
          !v.IsOrderSafe(cand_in_base, cand_excl) || !v.ReplaysSched2Target(cand_seq) ||
          (cand_view.core_insns.size() > 1 && !IsSched1ViewCommittedAchievable(cand_view, mm))) {
        return false;
      }
      cur_in_base = std::move(cand_in_base);
      cur_seq = std::move(cand_seq);
      changed = true;
      return true;
    };

    bool made_progress = false;
    for (const LocalPriorityInversion& inv : cur_invs) {
      if (inv.a.is_di_libcall &&
          TrySinkDiLibcallForInversion(cur_seq, inv, v.bounds.prologue_end, v.bounds.epilogue_begin,
                                       mm, cfg_ctx.stack_layout, try_accept)) {
        made_progress = true;
        break;
      }
      if (!inv.a.is_di_libcall && !inv.b.is_di_libcall && inv.b.death_seq < inv.a.death_seq &&
          TrySinkDeathChainForInversion(cur_seq, inv, v.bounds.prologue_end,
                                        v.bounds.epilogue_begin, mm, cfg_ctx.stack_layout,
                                        try_accept)) {
        made_progress = true;
        break;
      }
      if (!inv.a.is_di_libcall && !inv.b.is_di_libcall && inv.b.birth_seq < inv.a.birth_seq &&
          TryHoistQtyDefAndDeathForInversion(cur_seq, inv, v.bounds.prologue_end,
                                             v.bounds.epilogue_begin, mm, cfg_ctx.stack_layout,
                                             try_accept)) {
        made_progress = true;
        break;
      }
      // Mirrors `local-alloc.c:1598-1623` (`qty_compare_1`): when `sched2`
      // sank a lower-hard-reg quantity `q_mid` (`q_mid.hr < inv.a.hr`) into
      // `(inv.a.birth_seq, inv.b.birth_seq)`, stretching `inv.a`'s span past
      // `inv.b`'s span, hoisting `q_mid` back ahead of its earliest preceding
      // higher-hard-reg quantity restores `inv.a`'s true span and eliminates
      // the inversion.
      if (!inv.a.is_di_libcall && !inv.b.is_di_libcall && inv.a.birth_seq < inv.b.birth_seq &&
          inv.a.death_seq < inv.b.death_seq) {
        for (const LocalQtyEstimate& q_mid : cur_qtys) {
          if (!q_mid.is_pseudo || q_mid.crosses_call || q_mid.live_out || q_mid.is_di_libcall ||
              q_mid.in_fp != inv.a.in_fp || q_mid.nregs != inv.a.nregs || q_mid.hr >= inv.a.hr ||
              q_mid.birth_seq <= inv.a.birth_seq || q_mid.birth_seq >= inv.b.birth_seq) {
            continue;
          }
          const LocalQtyEstimate* q_first = nullptr;
          for (const LocalQtyEstimate& cand : cur_qtys) {
            if (!cand.is_pseudo || cand.crosses_call || cand.live_out || cand.is_di_libcall ||
                cand.in_fp != q_mid.in_fp || cand.nregs != q_mid.nregs || cand.hr <= q_mid.hr ||
                cand.birth_seq >= q_mid.birth_seq) {
              continue;
            }
            if (q_first == nullptr || cand.birth_seq < q_first->birth_seq) {
              q_first = &cand;
            }
          }
          if (q_first != nullptr &&
              TryHoistQtyDefAndDeathForInversion(cur_seq, LocalPriorityInversion{q_mid, *q_first},
                                                 v.bounds.prologue_end, v.bounds.epilogue_begin, mm,
                                                 cfg_ctx.stack_layout, try_accept)) {
            made_progress = true;
            break;
          }
        }
        if (made_progress) break;
      }
    }
    if (!made_progress) break;
  }

  if (changed) {
    ApplyReorderedSchedRegion(out_blk, v.base_region, cur_in_base);
  }
}

// Mirrors `sched.c:4803-4821` (`single_set(insn)` + `rtx_equal_p(SET_SRC, SET_DEST)`
// with `rtx_equal_function_value_matters == 0`, `toplev.c:2779`).
bool RtxEqualForNoopMove(const RtlExpr& a, const RtlExpr& b) {
  if (a.op != b.op || a.mode != b.mode || a.children.size() != b.children.size()) {
    return false;
  }
  if (a.op == RtlOp::kReg) {
    return a.RegNo() == b.RegNo();
  }
  if (a.op == RtlOp::kConstInt || a.op == RtlOp::kCodeLabel) {
    return a.int_val == b.int_val;
  }
  if (a.op == RtlOp::kSymbolRef || a.op == RtlOp::kLabelRef) {
    return a.SymbolName() == b.SymbolName() && a.int_val == b.int_val;
  }
  for (size_t i = 0; i < a.children.size(); ++i) {
    if (!RtxEqualForNoopMove(a.children[i], b.children[i])) {
      return false;
    }
  }
  return a.ToSexprString() == b.ToSexprString();
}

bool IsSched2NoopSelfMoveInsn(const sched_model::Insn& insn) {
  if (insn.kind != sched_model::Insn::Kind::kInsn) {
    return false;
  }
  const RtlExpr* set = nullptr;
  if (insn.pn.pattern.op == RtlOp::kSet && insn.pn.pattern.children.size() >= 2) {
    set = &insn.pn.pattern;
  } else if (insn.pn.pattern.op == RtlOp::kParallel) {
    for (const RtlExpr& ch : insn.pn.pattern.children) {
      if (ch.op == RtlOp::kSet && ch.children.size() >= 2) {
        if (set != nullptr) {
          return false;
        }
        set = &ch;
      } else if (ch.op != RtlOp::kClobber && ch.op != RtlOp::kUse) {
        return false;
      }
    }
  }
  return set != nullptr && RtxEqualForNoopMove(set->SetSrc(), set->SetDest());
}

// Mirrors `reload1.c:6475-6486` (`emit_reload_insns`), `reload1.c:2928-2934`
// (`eliminate_regs` `case SUBREG`), and `reload1.c:3646-3675`: reunites any
// post-reload `sched2`-split proven spill-slot input reload with its unique
// consumer (either by hoisting the consumer immediately after the input reload
// or by sinking the input reload glued with any adjacent preceding matching
// `(use (mem ...))` immediately before the consumer), skipping already-
// contiguous multi-operand input reloads of `cons`. Every accepted move
// strictly enforces `ReplaysSched2Target`, `PreservesPostReloadOrderSafety`,
// and `!has_displaced_di_subreg_output_reload`, preferring candidates that also
// satisfy `IsSched1ViewCommittedAchievable` before falling back when
// `ProjectPostReloadBlockToSched1View` cannot see reload-deleted noop copies.
void ReuniteSplitInputReloadsIfVerified(RtlBasicBlock* out_blk, const RtlBasicBlock& target_blk,
                                        size_t b, const sched_model::MachineModel& mm,
                                        const sched_model::RegFacts& facts_s2,
                                        const sched_model::CfgSched1Context& cfg_ctx,
                                        const RtlControlFlowGraph& live_cfg,
                                        const PostReloadFrameSlotClassification& frame_slots) {
  const bool has_incoming_arg_slots =
      cfg_ctx.stack_layout.valid && cfg_ctx.stack_layout.frame_size > 0;
  if (frame_slots.proven_reload_spill_offsets.empty() && !has_incoming_arg_slots) return;
  PostReloadSched2BlockVerifier v;
  if (!v.Init(*out_blk, target_blk, b, mm, facts_s2, cfg_ctx, live_cfg, 2, 1)) return;
  const int n = v.n;
  const int prologue_end = v.bounds.prologue_end;
  const int epilogue_begin = v.bounds.epilogue_begin;
  const int expected_base = cfg_ctx.stack_layout.frame_pointer_needed ? kMipsFpRegno : kMipsSpRegno;
  // Mirrors `config/mips/mips.h:1002, 1820-1821, 1886` (`UNITS_PER_WORD`,
  // `REG_PARM_STACK_SPACE`, `MAX_ARGS_IN_REGISTERS = 4`): incoming stack
  // arguments reside at `argp + 16` (`!gp64`) or `argp + 32` (`gp64`).
  const int64_t incoming_arg_min_off =
      cfg_ctx.stack_layout.frame_size + (mm.Target64Bit() ? 32 : 16);
  const bool is_exit_block = out_blk->successors.empty() && out_blk->addr_vec_targets.empty();

  std::vector<int> cur_in_base(static_cast<size_t>(n));
  std::iota(cur_in_base.begin(), cur_in_base.end(), 0);
  std::vector<sched_model::Insn> cur_seq = v.base_region.sched_block;
  bool changed = false;

  auto try_candidate_order = [&](const std::vector<int>& cand_in_cur, bool check_order_safety,
                                 bool require_s1_achievable) -> bool {
    std::vector<int> cand_in_base(static_cast<size_t>(n));
    std::vector<sched_model::Insn> cand_seq;
    cand_seq.reserve(static_cast<size_t>(n));
    for (int pos = 0; pos < n; ++pos) {
      cand_in_base[static_cast<size_t>(pos)] =
          cur_in_base[static_cast<size_t>(cand_in_cur[static_cast<size_t>(pos)])];
      sched_model::Insn insn = cur_seq[static_cast<size_t>(cand_in_cur[static_cast<size_t>(pos)])];
      insn.luid = pos;
      cand_seq.push_back(std::move(insn));
    }
    absl::btree_set<int> cand_excl;
    const sched_model::Sched1ProjectionView cand_view = v.Project(cand_seq, &cand_excl);
    if ((check_order_safety && !v.IsOrderSafe(cand_in_base, cand_excl)) ||
        !v.ReplaysSched2Target(cand_seq) || cand_view.has_displaced_di_subreg_output_reload ||
        (require_s1_achievable && cand_view.core_insns.size() > 1 &&
         !IsSched1ViewCommittedAchievable(cand_view, mm))) {
      return false;
    }
    cur_in_base = std::move(cand_in_base);
    cur_seq = std::move(cand_seq);
    changed = true;
    return true;
  };

  auto match_proven_input_reload = [&](const sched_model::Insn& insn, int* out_reg,
                                       RtlMachineMode* out_mode, int64_t* out_wide_off,
                                       int64_t* out_sub_sz, bool* out_is_incoming_arg) -> bool {
    if (insn.kind != sched_model::Insn::Kind::kInsn || HasEquivOrEqualNote(insn.pn)) {
      return false;
    }
    const RtlExpr& pat = insn.pn.pattern;
    if (!pat.IsSet() || !pat.SetDest().IsHardReg() || pat.SetDest().flags.integrated) {
      return false;
    }
    const int rel_r = pat.SetDest().RegNo();
    // Mirrors `reload1.c:3646-3675`: exclude fixed/eliminable GPRs ($0/$1,
    // $26..$31: $k0/$k1/$gp/$sp/$fp/$ra) and non-GPR/FPR special regs.
    if (rel_r < 2 || (rel_r >= 26 && rel_r <= 31) || rel_r >= kMipsHiRegno) {
      return false;
    }
    int base = -1;
    int64_t off = 0, sz = 0;
    if (!ExtractStackBaseDispMem(pat.SetSrc(), &base, &off, &sz) || base != expected_base ||
        pat.SetSrc().flags.in_struct || pat.SetSrc().flags.unchanging ||
        pat.SetSrc().flags.volatil || frame_slots.caller_save_offsets.contains(off)) {
      return false;
    }
    const std::optional<int64_t> wide_off = ResolveProvenBigEndianSpillOffset(
        off, sz, frame_slots.proven_reload_spill_offsets, mm.Target64Bit());
    if (wide_off.has_value() && !frame_slots.caller_save_offsets.contains(*wide_off)) {
      *out_reg = rel_r;
      *out_mode = pat.SetDest().mode;
      *out_wide_off = *wide_off;
      *out_sub_sz = sz;
      *out_is_incoming_arg = false;
      return true;
    }
    // Mirrors `reload1.c:1917-1929, 6475-6486`: a spilled `reg_equiv_mem`
    // incoming stack argument (`off >= frame_size + REG_PARM_STACK_SPACE`)
    // reloads directly from the incoming stack slot into a spill register
    // without `REG_EQUIV`/`REG_EQUAL` and without `(REG_DEAD rel_r)` on its
    // dying consumer.
    if (has_incoming_arg_slots && off >= incoming_arg_min_off && pat.SetSrc().op == RtlOp::kMem &&
        pat.SetDest().mode == pat.SetSrc().mode && insn.pn.reg_notes.empty()) {
      *out_reg = rel_r;
      *out_mode = pat.SetDest().mode;
      *out_wide_off = off;
      *out_sub_sz = sz;
      *out_is_incoming_arg = true;
      return true;
    }
    return false;
  };

  auto insn_has_reg_dead_overlapping = [&](const sched_model::Insn& insn, int r,
                                           RtlMachineMode mode) -> bool {
    const int nr = std::max(1, mm.HardRegNRegs(r, mode));
    for (const RtlRegNote& note : insn.pn.reg_notes) {
      if (note.kind == RtlMachineMode::kRegDead && note.datum.IsHardReg() &&
          !note.datum.IsArgPointerReg()) {
        const int dr = note.datum.RegNo();
        const int dnr = std::max(1, mm.HardRegNRegs(dr, note.datum.mode));
        if (dr < r + nr && r < dr + dnr) return true;
      }
    }
    return false;
  };

  for (int iter = 0; iter < 4; ++iter) {
    bool iter_progress = false;
    const PostReloadBlockSchedInfo info =
        BuildPostReloadBlockSchedInfo(cur_seq, b, facts_s2, mm, v.live_at_end_s2, is_exit_block,
                                      cfg_ctx.stack_layout.frame_pointer_needed);
    for (int i = prologue_end; i < epilogue_begin; ++i) {
      int rel_r = -1;
      RtlMachineMode rel_mode = RtlMachineMode::kSi;
      int64_t wide_off = 0, sub_sz = 0;
      bool is_incoming_arg = false;
      if (!match_proven_input_reload(cur_seq[static_cast<size_t>(i)], &rel_r, &rel_mode, &wide_off,
                                     &sub_sz, &is_incoming_arg)) {
        continue;
      }
      absl::btree_set<int> rel_words;
      const int nr = std::max(1, mm.HardRegNRegs(rel_r, rel_mode));
      for (int w = 0; w < nr; ++w) rel_words.insert(rel_r + w);
      int cons = -1;
      for (int k = i + 1; k < epilogue_begin; ++k) {
        if (cur_seq[static_cast<size_t>(k)].kind == sched_model::Insn::Kind::kCall) break;
        if (!SetsAreDisjoint(info.reads[static_cast<size_t>(k)], rel_words)) {
          cons = k;
          break;
        }
        if (!SetsAreDisjoint(info.writes[static_cast<size_t>(k)], rel_words) ||
            cur_seq[static_cast<size_t>(k)].kind == sched_model::Insn::Kind::kJump) {
          break;
        }
      }
      if (cons <= i + 1) continue;
      const RtlExpr& cpat = cur_seq[static_cast<size_t>(cons)].pn.pattern;
      if (cpat.op == RtlOp::kUse || cpat.op == RtlOp::kClobber) continue;
      if (is_incoming_arg) {
        // Mirrors `reload1.c:5276-5356, 5641-6130`: accept either a single
        // dying consumer or an inherited read-only chain ending at `last_u`
        // without `(REG_DEAD rel_r)`.
        int last_u = -1;
        if (SetsAreDisjoint(info.writes[static_cast<size_t>(cons)], rel_words)) {
          if (IsHardRegSpanDeadAfter(info, cur_seq, cons, rel_r, rel_mode, mm)) {
            last_u = cons;
          } else {
            for (int k = cons + 1; k < epilogue_begin; ++k) {
              if (cur_seq[static_cast<size_t>(k)].kind == sched_model::Insn::Kind::kCall ||
                  cur_seq[static_cast<size_t>(k)].kind == sched_model::Insn::Kind::kJump ||
                  !SetsAreDisjoint(info.writes[static_cast<size_t>(k)], rel_words)) {
                break;
              }
              if (!SetsAreDisjoint(info.reads[static_cast<size_t>(k)], rel_words) &&
                  IsHardRegSpanDeadAfter(info, cur_seq, k, rel_r, rel_mode, mm)) {
                last_u = k;
                break;
              }
            }
          }
        }
        if (last_u < 0 ||
            insn_has_reg_dead_overlapping(cur_seq[static_cast<size_t>(last_u)], rel_r, rel_mode)) {
          continue;
        }
      } else if (!IsValidProvenSpillInputReloadConsumer(info, cur_seq, cons, epilogue_begin, rel_r,
                                                        rel_mode, rel_words, expected_base,
                                                        wide_off, frame_slots, mm)) {
        continue;
      }

      // Per `reload1.c:6475-6486`, `emit_reload_insns` emits all input reloads
      // for `cons` contiguously ahead of `cons` (after any `eliminate_regs`
      // `SUBREG` `(use (mem ...))` marker). Do not treat `i` as split from
      // `cons` when every intervening insn in `(i, cons)` is either a subreg
      // spill `USE` marker or another single-def register load whose result is
      // read by and dies at `cons`.
      bool all_intervening_for_cons = true;
      for (int m = i + 1; m < cons; ++m) {
        const sched_model::Insn& mi = cur_seq[static_cast<size_t>(m)];
        if (IsSubregSpillMemUseInsn(mi)) continue;
        if (mi.kind != sched_model::Insn::Kind::kInsn || !mi.pn.pattern.IsSet() ||
            !mi.pn.pattern.SetDest().IsHardReg() ||
            !IsHardRegSpanDeadAfter(info, cur_seq, cons, mi.pn.pattern.SetDest().RegNo(),
                                    mi.pn.pattern.SetDest().mode, mm)) {
          all_intervening_for_cons = false;
          break;
        }
        const int mr = mi.pn.pattern.SetDest().RegNo();
        const int mnr = std::max(1, mm.HardRegNRegs(mr, mi.pn.pattern.SetDest().mode));
        bool read_by_cons = false;
        bool touched_between = false;
        for (int w = 0; w < mnr; ++w) {
          if (info.reads[static_cast<size_t>(cons)].contains(mr + w)) read_by_cons = true;
          for (int q = m + 1; q < cons; ++q) {
            if (info.reads[static_cast<size_t>(q)].contains(mr + w) ||
                info.writes[static_cast<size_t>(q)].contains(mr + w)) {
              touched_between = true;
              break;
            }
          }
        }
        if (!read_by_cons || touched_between) {
          all_intervening_for_cons = false;
          break;
        }
      }
      if (all_intervening_for_cons) continue;

      int unit_lo = i;
      if (i > prologue_end && IsSubregSpillMemUseInsn(cur_seq[static_cast<size_t>(i - 1)])) {
        int ub = -1;
        int64_t uo = 0, us = 0;
        if (ExtractStackBaseDispMem(cur_seq[static_cast<size_t>(i - 1)].pn.pattern.children[0], &ub,
                                    &uo, &us) &&
            ub == expected_base && uo == wide_off && us > sub_sz) {
          unit_lo = i - 1;
        }
      }

      // Direction 1: Hoist `cons` immediately after `i` when `sched2` kept the
      // input reload early and sank its consumer past independent insns.
      // Direction 2: Sink `[unit_lo, i]` immediately before `cons` when `sched2`
      // hoisted the input reload (and any paired subreg `USE`) ahead of
      // unrelated instructions (e.g., load-delay fillers).
      // Prefer a candidate that also satisfies `IsAchievable(kSched1)` before
      // falling back to exact `kSched2` replay + `PreservesPostReloadOrderSafety`
      // (a split proven spill input reload cannot exist in `Im(F_greg)`, while
      // `ProjectPostReloadBlockToSched1View` cannot see reload-deleted noop
      // copies such as call-argument moves).
      // Prefer sinking `[unit_lo, i]` ahead of any contiguous sibling input
      // reloads immediately preceding `cons` (`reload1.c:6475-6486`) so earlier
      // sibling input reloads preserve their relative `LUID` order.
      int sibling_lo = cons;
      for (int m = cons - 1; m > i; --m) {
        const sched_model::Insn& mi = cur_seq[static_cast<size_t>(m)];
        if (IsSubregSpillMemUseInsn(mi)) {
          sibling_lo = m;
          continue;
        }
        int mr = -1;
        RtlMachineMode m_mode = RtlMachineMode::kSi;
        int64_t m_wo = 0, m_sz = 0;
        bool m_inc = false;
        if (!match_proven_input_reload(mi, &mr, &m_mode, &m_wo, &m_sz, &m_inc) ||
            !IsHardRegSpanDeadAfter(info, cur_seq, cons, mr, m_mode, mm) ||
            (m_inc &&
             insn_has_reg_dead_overlapping(cur_seq[static_cast<size_t>(cons)], mr, m_mode))) {
          break;
        }
        const int mnr = std::max(1, mm.HardRegNRegs(mr, m_mode));
        bool read_by_cons = false;
        bool touched_between = false;
        for (int w = 0; w < mnr; ++w) {
          if (info.reads[static_cast<size_t>(cons)].contains(mr + w)) read_by_cons = true;
          for (int q = m + 1; q < cons; ++q) {
            if (info.reads[static_cast<size_t>(q)].contains(mr + w) ||
                info.writes[static_cast<size_t>(q)].contains(mr + w)) {
              touched_between = true;
              break;
            }
          }
        }
        if (!read_by_cons || touched_between) break;
        sibling_lo = m;
      }

      bool moved = false;
      for (bool require_s1 : {true, false}) {
        if (!moved && cur_seq[static_cast<size_t>(cons)].kind == sched_model::Insn::Kind::kInsn) {
          std::vector<int> cand(static_cast<size_t>(n));
          std::iota(cand.begin(), cand.end(), 0);
          std::rotate(cand.begin() + i + 1, cand.begin() + cons, cand.begin() + cons + 1);
          moved = try_candidate_order(cand, /*check_order_safety=*/true, require_s1);
        }
        if (!moved && sibling_lo < cons) {
          std::vector<int> cand(static_cast<size_t>(n));
          std::iota(cand.begin(), cand.end(), 0);
          std::rotate(cand.begin() + unit_lo, cand.begin() + i + 1, cand.begin() + sibling_lo);
          moved = try_candidate_order(cand, /*check_order_safety=*/true, require_s1);
        }
        if (!moved) {
          std::vector<int> cand(static_cast<size_t>(n));
          std::iota(cand.begin(), cand.end(), 0);
          std::rotate(cand.begin() + unit_lo, cand.begin() + i + 1, cand.begin() + cons);
          moved = try_candidate_order(cand, /*check_order_safety=*/true, require_s1);
        }
        if (moved) break;
      }
      if (moved) {
        iter_progress = true;
        break;
      }
    }
    if (!iter_progress) break;
  }

  if (changed) {
    ApplyReorderedSchedRegion(out_blk, v.base_region, cur_in_base);
  }
}

// Mirrors `reload1.c:6490, 6583` (`emit_reload_insns`): when Stage 3's
// `kSched1` preimage fallback to `pre_unsched_cfg` leaves a proven spill-slot
// output reload store `st` separated from its producer `prod`, reunite `st`
// immediately after `prod` (or sink `prod` immediately before `st`) strictly
// under `ReplaysSched2Target`, `PreservesPostReloadOrderSafety`, and
// `!has_displaced_di_subreg_output_reload`, preferring `IsAchievable(kSched1)`.
void ReuniteSplitOutputSpillReloadsIfVerified(
    RtlBasicBlock* out_blk, const RtlBasicBlock& target_blk, size_t b,
    const sched_model::MachineModel& mm, const sched_model::RegFacts& facts_s2,
    const sched_model::CfgSched1Context& cfg_ctx, const RtlControlFlowGraph& live_cfg,
    const PostReloadFrameSlotClassification& frame_slots) {
  if (frame_slots.proven_reload_spill_offsets.empty()) return;
  PostReloadSched2BlockVerifier v;
  if (!v.Init(*out_blk, target_blk, b, mm, facts_s2, cfg_ctx, live_cfg, 2, 1)) return;
  const int n = v.n;
  const int prologue_end = v.bounds.prologue_end;
  const int epilogue_begin = v.bounds.epilogue_begin;
  const bool fp_needed = cfg_ctx.stack_layout.frame_pointer_needed;
  const int expected_base = fp_needed ? kMipsFpRegno : kMipsSpRegno;
  const bool is_exit_block = out_blk->successors.empty() && out_blk->addr_vec_targets.empty();

  std::vector<int> cur_in_base(static_cast<size_t>(n));
  std::iota(cur_in_base.begin(), cur_in_base.end(), 0);
  std::vector<sched_model::Insn> cur_seq = v.base_region.sched_block;
  bool changed = false;

  auto try_candidate_order = [&](const std::vector<int>& cand_in_cur,
                                 bool require_s1_achievable) -> bool {
    std::vector<int> cand_in_base(static_cast<size_t>(n));
    std::vector<sched_model::Insn> cand_seq;
    cand_seq.reserve(static_cast<size_t>(n));
    for (int pos = 0; pos < n; ++pos) {
      cand_in_base[static_cast<size_t>(pos)] =
          cur_in_base[static_cast<size_t>(cand_in_cur[static_cast<size_t>(pos)])];
      sched_model::Insn insn = cur_seq[static_cast<size_t>(cand_in_cur[static_cast<size_t>(pos)])];
      insn.luid = pos;
      cand_seq.push_back(std::move(insn));
    }
    absl::btree_set<int> cand_excl;
    const sched_model::Sched1ProjectionView cand_view = v.Project(cand_seq, &cand_excl);
    if (!v.IsOrderSafe(cand_in_base, cand_excl) || !v.ReplaysSched2Target(cand_seq) ||
        cand_view.has_displaced_di_subreg_output_reload ||
        (require_s1_achievable && cand_view.core_insns.size() > 1 &&
         !IsSched1ViewCommittedAchievable(cand_view, mm))) {
      return false;
    }
    cur_in_base = std::move(cand_in_base);
    cur_seq = std::move(cand_seq);
    changed = true;
    return true;
  };

  for (int iter = 0; iter < 4; ++iter) {
    bool iter_progress = false;
    const PostReloadBlockSchedInfo info = BuildPostReloadBlockSchedInfo(
        cur_seq, b, facts_s2, mm, v.live_at_end_s2, is_exit_block, fp_needed);
    for (int st = prologue_end + 1; st < epilogue_begin; ++st) {
      int src_r = -1;
      int64_t off = 0, sz = 0, wide_off = 0;
      if (!MatchProvenOutputSpillStore(cur_seq[static_cast<size_t>(st)], expected_base, frame_slots,
                                       mm, fp_needed, &src_r, &off, &sz, &wide_off)) {
        continue;
      }
      const int prod = FindProvenOutputSpillProducer(cur_seq, info, frame_slots, st, prologue_end,
                                                     expected_base, mm, src_r, off, sz, wide_off);
      if (prod < prologue_end || prod + 1 >= st) {
        continue;
      }
      // Do not treat `st` as split when every intervening insn in `(prod, st)`
      // is already a sibling output spill store of the same multi-`SET` `prod`.
      bool all_sibling_spills = true;
      for (int m = prod + 1; m < st; ++m) {
        int mr = -1;
        int64_t moff = 0, msz = 0, mwide = 0;
        if (!MatchProvenOutputSpillStore(cur_seq[static_cast<size_t>(m)], expected_base,
                                         frame_slots, mm, fp_needed, &mr, &moff, &msz, &mwide) ||
            FindProvenOutputSpillProducer(cur_seq, info, frame_slots, m, prologue_end,
                                          expected_base, mm, mr, moff, msz, mwide) != prod) {
          all_sibling_spills = false;
          break;
        }
      }
      if (all_sibling_spills) {
        continue;
      }
      bool moved = false;
      for (bool require_s1 : {true, false}) {
        {
          std::vector<int> cand(static_cast<size_t>(n));
          std::iota(cand.begin(), cand.end(), 0);
          std::rotate(cand.begin() + prod + 1, cand.begin() + st, cand.begin() + st + 1);
          moved = try_candidate_order(cand, require_s1);
        }
        if (!moved) {
          std::vector<int> cand(static_cast<size_t>(n));
          std::iota(cand.begin(), cand.end(), 0);
          std::rotate(cand.begin() + prod, cand.begin() + prod + 1, cand.begin() + st);
          moved = try_candidate_order(cand, require_s1);
        }
        if (moved) break;
      }
      if (moved) {
        iter_progress = true;
        break;
      }
    }
    if (!iter_progress) break;
  }

  if (changed) {
    ApplyReorderedSchedRegion(out_blk, v.base_region, cur_in_base);
  }
}

void SelectSched1AchievablePreimageForSched2(RtlControlFlowGraph* out,
                                             const RtlControlFlowGraph& scheduled_cfg,
                                             const CompilationProfile& profile,
                                             const RtlControlFlowGraph* pre_unsched_cfg = nullptr) {
  if (out->rpo_blocks.size() != scheduled_cfg.rpo_blocks.size()) {
    return;
  }
  const sched_model::MachineModel mm = sched_model::MachineModel::FromProfile(profile);
  const sched_model::RegFacts facts_s2 =
      sched_model::RegFacts::FromCfg(scheduled_cfg, profile, sched_model::Phase::kSched2);

  RtlControlFlowGraph live_cfg = *out;
  ReconstructRtlLiveness(
      &live_cfg, profile,
      {.reload_completed = true, .update_reg_notes = false, .preserve_phantom_pseudos = false});
  const std::vector<int> restored_b0_args =
      PredictSched2RestoredEntryArgSelfMoveRegs(*out, profile);
  const sched_model::CfgSched1Context cfg_ctx =
      sched_model::ComputeCfgSched1Context(*out, live_cfg, mm, restored_b0_args);
  const PostReloadFrameSlotClassification frame_slots =
      ClassifyCfgPostReloadFrameSlots(*out, mm.Target64Bit(), mm.TargetFloat64());

  std::optional<RtlControlFlowGraph> pre_live_cfg;
  std::optional<sched_model::CfgSched1Context> pre_cfg_ctx;

  for (size_t b = 0; b < out->rpo_blocks.size(); ++b) {
    auto finalize_block = [&](RtlBasicBlock* blk, const sched_model::CfgSched1Context& ctx,
                              const RtlControlFlowGraph& lcfg) {
      SinkCallerSaveRestoresIfVerified(blk, scheduled_cfg.rpo_blocks[b], b, mm, facts_s2, ctx,
                                       lcfg);
      ReuniteSplitInputReloadsIfVerified(blk, scheduled_cfg.rpo_blocks[b], b, mm, facts_s2, ctx,
                                         lcfg, frame_slots);
      ReuniteSplitOutputSpillReloadsIfVerified(blk, scheduled_cfg.rpo_blocks[b], b, mm, facts_s2,
                                               ctx, lcfg, frame_slots);
      SinkPreScratchDeadChainsIfVerified(blk, scheduled_cfg.rpo_blocks[b], b, mm, facts_s2, ctx,
                                         lcfg);
      ResolveLocalAllocPriorityInversionsIfVerified(blk, scheduled_cfg.rpo_blocks[b], b, mm,
                                                    facts_s2, ctx, lcfg);
    };
    if (TrySelectSched1AchievablePreimageForBlock(&out->rpo_blocks[b], scheduled_cfg.rpo_blocks[b],
                                                  b, mm, facts_s2, cfg_ctx, live_cfg)) {
      finalize_block(&out->rpo_blocks[b], cfg_ctx, live_cfg);
      continue;
    }
    // If `UnscheduleSched2WithModel` locked an incompatible `reload_adjacent`
    // or base ordering for Stage 6 `kSched1` achievability, retry strictly from
    // `pre_unsched_cfg` under all three gates.
    auto fallback_replays_s2 = [&](const RtlBasicBlock& cand_blk) -> bool {
      if (cand_blk.instructions != pre_unsched_cfg->rpo_blocks[b].instructions) {
        return true;
      }
      const sched_model::ParsedSchedRegion cand_reg =
          sched_model::ParseBlockForSchedModel(cand_blk, b, sched_model::Phase::kSched2);
      const sched_model::ParsedSchedRegion target_reg = sched_model::ParseBlockForSchedModel(
          scheduled_cfg.rpo_blocks[b], b, sched_model::Phase::kSched2);
      absl::btree_set<int> live_end;
      for (int succ : cand_blk.successors) {
        if (const auto it = pre_live_cfg->sideband.basic_block_live_at_start.find(succ);
            it != pre_live_cfg->sideband.basic_block_live_at_start.end()) {
          live_end.insert(it->second.begin(), it->second.end());
        }
      }
      return BlockReplaysSched2Target(cand_reg, target_reg, facts_s2, mm, live_end);
    };
    bool solved_from_pre = false;
    if (pre_unsched_cfg != nullptr &&
        pre_unsched_cfg->rpo_blocks.size() == out->rpo_blocks.size() &&
        pre_unsched_cfg->rpo_blocks[b].instructions != out->rpo_blocks[b].instructions) {
      if (!pre_live_cfg.has_value()) {
        pre_live_cfg = *pre_unsched_cfg;
        ReconstructRtlLiveness(&*pre_live_cfg, profile,
                               {.reload_completed = true,
                                .update_reg_notes = false,
                                .preserve_phantom_pseudos = false});
        const std::vector<int> pre_b0_args =
            PredictSched2RestoredEntryArgSelfMoveRegs(*pre_unsched_cfg, profile);
        pre_cfg_ctx =
            sched_model::ComputeCfgSched1Context(*pre_unsched_cfg, *pre_live_cfg, mm, pre_b0_args);
      }
      RtlBasicBlock fallback_blk = pre_unsched_cfg->rpo_blocks[b];
      if (TrySelectSched1AchievablePreimageForBlock(&fallback_blk, scheduled_cfg.rpo_blocks[b], b,
                                                    mm, facts_s2, *pre_cfg_ctx, *pre_live_cfg) &&
          fallback_replays_s2(fallback_blk)) {
        finalize_block(&fallback_blk, *pre_cfg_ctx, *pre_live_cfg);
        out->rpo_blocks[b] = std::move(fallback_blk);
        solved_from_pre = true;
      }
    }
    if (!solved_from_pre) {
      // When strict `validate_equiv_mem` preservation finds no `kSched1`
      // preimage (e.g., `sched2` hoisted `REG_DEAD dst_r` ahead of an aliasing
      // store and Stage 0 stripped the spurious load `REG_EQUIV`, `local-alloc.c:
      // 540-603, 1049-1055`), retry allowing aliasing stores to move back into
      // `[load, dst_death)` for loads without a matching `REG_EQUIV`.
      if (TrySelectSched1AchievablePreimageForBlock(
              &out->rpo_blocks[b], scheduled_cfg.rpo_blocks[b], b, mm, facts_s2, cfg_ctx, live_cfg,
              /*allow_moved_store_load_equiv_invalidation=*/true)) {
        finalize_block(&out->rpo_blocks[b], cfg_ctx, live_cfg);
        solved_from_pre = true;
      } else if (pre_unsched_cfg != nullptr &&
                 pre_unsched_cfg->rpo_blocks.size() == out->rpo_blocks.size() &&
                 pre_unsched_cfg->rpo_blocks[b].instructions != out->rpo_blocks[b].instructions) {
        RtlBasicBlock fallback_blk = pre_unsched_cfg->rpo_blocks[b];
        if (TrySelectSched1AchievablePreimageForBlock(
                &fallback_blk, scheduled_cfg.rpo_blocks[b], b, mm, facts_s2, *pre_cfg_ctx,
                *pre_live_cfg, /*allow_moved_store_load_equiv_invalidation=*/true) &&
            fallback_replays_s2(fallback_blk)) {
          finalize_block(&fallback_blk, *pre_cfg_ctx, *pre_live_cfg);
          out->rpo_blocks[b] = std::move(fallback_blk);
          solved_from_pre = true;
        }
      }
    }
    if (!solved_from_pre) {
      finalize_block(&out->rpo_blocks[b], cfg_ctx, live_cfg);
    }
  }
}

// Re-aligns any block where `RestoreSched2DeletedNoopMoves` inserted a
// `sched.c:4803-4821`-deleted early-return noop copy `(set (reg/i:M r) (reg:M r))`
// immediately before its conditional jump. Because `sched2` deletes the noop
// copy before scheduling while `sched1` schedules the pre-allocation copy
// `(set (reg/i:M r) (reg:M P))` in place, verifies:
//   (a) `Schedule(Q_cand \ {copy}, kSched2) == P_target`,
//   (b) `PreservesPostReloadOrderSafety(Q_base \ {copy}, Q_cand \ {copy}, ...)`,
//   (c) `IsAchievable(ProjectPostReloadBlockToSched1View(Q_cand), kSched1)`.
void AlignEarlyReturnNoopMoveBlockForSched1(RtlControlFlowGraph* out,
                                            const RtlControlFlowGraph& scheduled_cfg,
                                            const CompilationProfile& profile) {
  if (out == nullptr || out->rpo_blocks.size() != scheduled_cfg.rpo_blocks.size()) {
    return;
  }
  const sched_model::MachineModel mm = sched_model::MachineModel::FromProfile(profile);
  const sched_model::RegFacts facts_s2 =
      sched_model::RegFacts::FromCfg(scheduled_cfg, profile, sched_model::Phase::kSched2);

  RtlControlFlowGraph live_cfg = *out;
  ReconstructRtlLiveness(
      &live_cfg, profile,
      {.reload_completed = true, .update_reg_notes = false, .preserve_phantom_pseudos = false});
  const std::vector<int> restored_b0_args =
      PredictSched2RestoredEntryArgSelfMoveRegs(*out, profile);
  const sched_model::CfgSched1Context cfg_ctx =
      sched_model::ComputeCfgSched1Context(*out, live_cfg, mm, restored_b0_args);

  auto is_noop_self_move_insn = [](const sched_model::Insn& insn) {
    return insn.kind == sched_model::Insn::Kind::kInsn && insn.pn.pattern.IsSet() &&
           insn.pn.pattern.SetDest().IsHardReg() && insn.pn.pattern.SetSrc().IsHardReg() &&
           insn.pn.pattern.SetDest().RegNo() == insn.pn.pattern.SetSrc().RegNo() &&
           insn.pn.pattern.SetDest().mode == insn.pn.pattern.SetSrc().mode;
  };

  for (size_t b = 0; b < out->rpo_blocks.size(); ++b) {
    RtlBasicBlock& out_blk = out->rpo_blocks[b];
    const RtlBasicBlock& target_blk = scheduled_cfg.rpo_blocks[b];
    if (out_blk.instructions.size() <= target_blk.instructions.size()) {
      continue;
    }
    const sched_model::ParsedSchedRegion out_region =
        sched_model::ParseBlockForSchedModel(out_blk, b, sched_model::Phase::kSched2);
    const sched_model::ParsedSchedRegion target_region =
        sched_model::ParseBlockForSchedModel(target_blk, b, sched_model::Phase::kSched2);
    const int m = static_cast<int>(out_region.sched_block.size());
    const int n = static_cast<int>(target_region.sched_block.size());
    if (!out_region.valid || !target_region.valid || m <= n || n <= 1) {
      continue;
    }
    const int copy_idx = m - 2;
    const sched_model::Insn& copy_insn = out_region.sched_block[static_cast<size_t>(copy_idx)];
    const sched_model::Insn& tail_insn = out_region.sched_block[static_cast<size_t>(m - 1)];
    if (tail_insn.kind != sched_model::Insn::Kind::kJump || !is_noop_self_move_insn(copy_insn) ||
        !copy_insn.pn.pattern.SetDest().flags.integrated) {
      continue;
    }
    const sched_model::PostReloadBodyBounds bounds =
        sched_model::FindPostReloadBodyBounds(out_region.sched_block, b);
    const int prologue_end = bounds.prologue_end;
    const int epilogue_begin = bounds.epilogue_begin;
    const int body_len = epilogue_begin - prologue_end;
    if (body_len <= 2 || copy_idx < prologue_end || copy_idx >= epilogue_begin) {
      continue;
    }

    absl::btree_set<int> live_at_end_s2;
    for (int succ : target_blk.successors) {
      if (const auto it = live_cfg.sideband.basic_block_live_at_start.find(succ);
          it != live_cfg.sideband.basic_block_live_at_start.end()) {
        live_at_end_s2.insert(it->second.begin(), it->second.end());
      }
    }

    std::vector<sched_model::Insn> out_body;
    out_body.reserve(static_cast<size_t>(body_len));
    for (int i = prologue_end; i < epilogue_begin; ++i) {
      sched_model::Insn insn = out_region.sched_block[static_cast<size_t>(i)];
      insn.luid = i - prologue_end;
      out_body.push_back(std::move(insn));
    }
    sched_model::Sched1ProjectionContext proj_ctx =
        sched_model::BuildSched1ProjectionContextForBlock(b, cfg_ctx);
    proj_ctx.allow_post_call_combine_regs_split = false;
    proj_ctx.excluded_prologue_body_indices =
        sched_model::FindInterleavedPrologueSaveBodyIndices(out_region.sched_block, bounds, b, mm);
    const sched_model::Sched1ProjectionView out_view =
        sched_model::ProjectPostReloadBlockToSched1View(out_body, mm, live_at_end_s2, proj_ctx);
    const int num_core = static_cast<int>(out_view.core_insns.size());
    if (num_core <= 1 ||
        num_core + static_cast<int>(out_view.pinned_prefix_orig_indices.size()) != body_len ||
        sched_model::IsAchievable(out_view.core_insns, out_view.facts_s1, mm,
                                  sched_model::Phase::kSched1, out_view.live_at_end_s1)) {
      continue;
    }

    const std::vector<int> s1_order = sched_model::ScheduleSched1ViewCoreOrder(out_view, mm);
    if (static_cast<int>(s1_order.size()) != num_core) {
      continue;
    }
    std::vector<int> cand_in_out;
    cand_in_out.reserve(static_cast<size_t>(m));
    for (int i = 0; i < prologue_end; ++i) {
      cand_in_out.push_back(i);
    }
    for (int pp_rel : out_view.pinned_prefix_orig_indices) {
      cand_in_out.push_back(prologue_end + pp_rel);
    }
    for (int ci : s1_order) {
      cand_in_out.push_back(prologue_end + out_view.core_to_orig_index[static_cast<size_t>(ci)]);
    }
    for (int i = epilogue_begin; i < m; ++i) {
      cand_in_out.push_back(i);
    }
    if (static_cast<int>(cand_in_out.size()) != m ||
        cand_in_out[static_cast<size_t>(m - 1)] != m - 1) {
      continue;
    }

    // Build `base_wo` and `cand_wo` without non-block-end `noop_move_p` insns
    // (`sched.c:4805-4818` deletes them before `schedule_block`) and verify Gate (a) + Gate (b).
    absl::btree_set<int> noop_indices;
    for (int i = 0; i + 1 < m; ++i) {
      if (is_noop_self_move_insn(out_region.sched_block[static_cast<size_t>(i)])) {
        noop_indices.insert(i);
      }
    }
    if (m - static_cast<int>(noop_indices.size()) != n) {
      continue;
    }
    std::vector<sched_model::Insn> base_wo;
    std::vector<int> out_to_wo(static_cast<size_t>(m), -1);
    base_wo.reserve(static_cast<size_t>(n));
    for (int i = 0; i < m; ++i) {
      if (noop_indices.contains(i)) {
        continue;
      }
      out_to_wo[static_cast<size_t>(i)] = static_cast<int>(base_wo.size());
      sched_model::Insn insn = out_region.sched_block[static_cast<size_t>(i)];
      insn.luid = static_cast<int>(base_wo.size());
      base_wo.push_back(std::move(insn));
    }
    std::vector<int> cand_wo_in_base;
    cand_wo_in_base.reserve(static_cast<size_t>(n));
    std::vector<sched_model::Insn> cand_wo;
    cand_wo.reserve(static_cast<size_t>(n));
    for (int oi : cand_in_out) {
      if (noop_indices.contains(oi)) {
        continue;
      }
      const int bi = out_to_wo[static_cast<size_t>(oi)];
      cand_wo_in_base.push_back(bi);
      sched_model::Insn insn = base_wo[static_cast<size_t>(bi)];
      insn.luid = static_cast<int>(cand_wo.size());
      cand_wo.push_back(std::move(insn));
    }
    if (static_cast<int>(cand_wo.size()) != n) {
      continue;
    }
    const sched_model::DepGraph cand_wo_graph =
        sched_model::Analyze(cand_wo, facts_s2, mm, sched_model::Phase::kSched2);
    const std::vector<int> replayed_s2 =
        sched_model::Schedule(cand_wo, cand_wo_graph, facts_s2, mm, sched_model::Phase::kSched2,
                              live_at_end_s2)
            .order;
    if (static_cast<int>(replayed_s2.size()) != n) {
      continue;
    }
    bool gate_a_ok = true;
    for (int i = 0; i < n; ++i) {
      if (BuildSchedModelPatternKey(
              cand_wo[static_cast<size_t>(replayed_s2[static_cast<size_t>(i)])]) !=
          BuildSchedModelPatternKey(target_region.sched_block[static_cast<size_t>(i)])) {
        gate_a_ok = false;
        break;
      }
    }
    if (!gate_a_ok) {
      continue;
    }
    const sched_model::PostReloadBodyBounds wo_bounds =
        sched_model::FindPostReloadBodyBounds(base_wo, b);
    if (!sched_model::PreservesPostReloadOrderSafety(
            base_wo, cand_wo_in_base, wo_bounds.prologue_end, wo_bounds.epilogue_begin,
            live_at_end_s2, cfg_ctx.cfg_copy_pairs, facts_s2, mm,
            /*allow_pure_reader_reg_dead_transfer=*/false, cfg_ctx.stack_layout,
            proj_ctx.excluded_prologue_body_indices)) {
      continue;
    }

    // Verify Gate (c) on `cand_in_out` WITH `copy_idx`.
    std::vector<sched_model::Insn> cand_body;
    cand_body.reserve(static_cast<size_t>(body_len));
    for (int pos = prologue_end; pos < epilogue_begin; ++pos) {
      sched_model::Insn insn =
          out_region.sched_block[static_cast<size_t>(cand_in_out[static_cast<size_t>(pos)])];
      insn.luid = pos - prologue_end;
      cand_body.push_back(std::move(insn));
    }
    const sched_model::Sched1ProjectionView cand_view =
        sched_model::ProjectPostReloadBlockToSched1View(cand_body, mm, live_at_end_s2, proj_ctx);
    if (cand_view.core_insns.size() <= 1 ||
        !sched_model::IsAchievable(cand_view.core_insns, cand_view.facts_s1, mm,
                                   sched_model::Phase::kSched1, cand_view.live_at_end_s1)) {
      continue;
    }
    ApplyReorderedSchedRegion(&out_blk, out_region, cand_in_out);
  }
}

// Restores and aligns a `sched.c:4803-4821`-deleted `COND_EXPR` diamond
// pre-branch noop copy `(set (reg:M r) (reg:M r)) (REG_DEAD r)`
// (`expr.c:5867-5908`, `jump.c:699-834` `if (...) x = a; else x = b;` ->
// `x = b; if (...) x = a;`) ONLY when the block is otherwise NOT in
// `Im(F_sched1)` and the restored + reordered block strictly passes all three gates:
//   (a) `Schedule(Q_cand \ {noops}, kSched2) == P_target` (via `InvertBlockOrder`),
//   (b) `PreservesPostReloadOrderSafety(Q_base \ {noops}, Q_cand \ {noops}, ...)`,
//   (c) `IsAchievable(ProjectPostReloadBlockToSched1View(Q_cand), kSched1)`.
void RestoreAndAlignCondExprNoopMoveForSched1(RtlControlFlowGraph* out,
                                              const RtlControlFlowGraph& scheduled_cfg,
                                              const CompilationProfile& profile) {
  if (out == nullptr || out->rpo_blocks.size() != scheduled_cfg.rpo_blocks.size()) {
    return;
  }
  const sched_model::MachineModel mm = sched_model::MachineModel::FromProfile(profile);
  const sched_model::RegFacts facts_s2 =
      sched_model::RegFacts::FromCfg(scheduled_cfg, profile, sched_model::Phase::kSched2);

  RtlControlFlowGraph live_cfg = *out;
  ReconstructRtlLiveness(
      &live_cfg, profile,
      {.reload_completed = true, .update_reg_notes = false, .preserve_phantom_pseudos = false});
  const std::vector<int> restored_b0_args =
      PredictSched2RestoredEntryArgSelfMoveRegs(*out, profile);
  const sched_model::CfgSched1Context cfg_ctx =
      sched_model::ComputeCfgSched1Context(*out, live_cfg, mm, restored_b0_args);

  auto is_noop_self_move_insn = [](const sched_model::Insn& insn) {
    return insn.kind == sched_model::Insn::Kind::kInsn && insn.pn.pattern.IsSet() &&
           insn.pn.pattern.SetDest().IsHardReg() && insn.pn.pattern.SetSrc().IsHardReg() &&
           insn.pn.pattern.SetDest().RegNo() == insn.pn.pattern.SetSrc().RegNo() &&
           insn.pn.pattern.SetDest().mode == insn.pn.pattern.SetSrc().mode;
  };
  auto extract_zero_cmp_hard_reg = [](const RtlExpr& jump_pat, int* out_reg,
                                      RtlMachineMode* out_mode) -> bool {
    if (!jump_pat.IsSet() || jump_pat.SetDest().op != RtlOp::kPc ||
        jump_pat.SetSrc().op != RtlOp::kIfThenElse || jump_pat.SetSrc().children.size() != 3) {
      return false;
    }
    const RtlExpr& cond = jump_pat.SetSrc().children[0];
    if (cond.children.size() != 2) {
      return false;
    }
    const RtlExpr* reg_side = nullptr;
    if (cond.children[0].IsHardReg() && !cond.children[0].IsArgPointerReg() &&
        cond.children[1].IsConstInt() && cond.children[1].int_val == 0) {
      reg_side = &cond.children[0];
    } else if (cond.children[1].IsHardReg() && !cond.children[1].IsArgPointerReg() &&
               cond.children[0].IsConstInt() && cond.children[0].int_val == 0) {
      reg_side = &cond.children[1];
    }
    if (reg_side == nullptr || reg_side->RegNo() < 2 || reg_side->RegNo() >= 64) {
      return false;
    }
    *out_reg = reg_side->RegNo();
    *out_mode = reg_side->mode;
    return true;
  };
  auto block_unconditionally_overwrites_reg = [](const RtlBasicBlock& blk, int regno,
                                                 RtlMachineMode mode) -> bool {
    bool saw_set = false;
    for (const std::string& raw : blk.instructions) {
      auto p = ParsePatternAndNotes(raw);
      if (!p.ok()) {
        return false;
      }
      if (p->pattern.op == RtlOp::kNote || p->pattern.op == RtlOp::kCodeLabel) {
        continue;
      }
      if (p->pattern.IsSet() && p->pattern.SetDest().IsHardReg() &&
          p->pattern.SetDest().RegNo() == regno && p->pattern.SetDest().mode == mode &&
          !p->pattern.SetSrc().ContainsReg(regno)) {
        saw_set = true;
        continue;
      }
      return false;
    }
    return saw_set;
  };

  for (size_t b = 0; b < out->rpo_blocks.size(); ++b) {
    RtlBasicBlock& out_blk = out->rpo_blocks[b];
    const RtlBasicBlock& target_blk = scheduled_cfg.rpo_blocks[b];
    if (out_blk.successors.size() != 2) {
      continue;
    }
    const sched_model::ParsedSchedRegion out_region =
        sched_model::ParseBlockForSchedModel(out_blk, b, sched_model::Phase::kSched2);
    const sched_model::ParsedSchedRegion target_region =
        sched_model::ParseBlockForSchedModel(target_blk, b, sched_model::Phase::kSched2);
    const int n = static_cast<int>(target_region.sched_block.size());
    const int m_orig = static_cast<int>(out_region.sched_block.size());
    if (!out_region.valid || !target_region.valid || n <= 2 || m_orig < n ||
        out_region.has_mid_block_loop_barrier || target_region.has_mid_block_loop_barrier) {
      continue;
    }
    const sched_model::Insn& tail_insn = out_region.sched_block.back();
    int cond_reg = -1;
    RtlMachineMode cond_mode = RtlMachineMode::kNone;
    if (tail_insn.kind != sched_model::Insn::Kind::kJump ||
        !extract_zero_cmp_hard_reg(tail_insn.pn.pattern, &cond_reg, &cond_mode)) {
      continue;
    }
    // Verify diamond `b -> {b_fall, b_merge}` where `b_fall` unconditionally
    // overwrites `cond_reg` and has sole successor `b_merge`, and `cond_reg` is
    // live-in at `b_merge`.
    const size_t s0 = out_blk.successors[0];
    const size_t s1 = out_blk.successors[1];
    auto is_diamond_pair = [&](size_t fall_id, size_t merge_id) -> bool {
      if (fall_id >= out->rpo_blocks.size() || merge_id >= out->rpo_blocks.size()) {
        return false;
      }
      const RtlBasicBlock& fall_blk = out->rpo_blocks[fall_id];
      if (fall_blk.successors.size() != 1 || fall_blk.successors[0] != merge_id) {
        return false;
      }
      const auto live_it =
          live_cfg.sideband.basic_block_live_at_start.find(static_cast<int>(merge_id));
      if (live_it == live_cfg.sideband.basic_block_live_at_start.end() ||
          !live_it->second.contains(cond_reg)) {
        return false;
      }
      return block_unconditionally_overwrites_reg(fall_blk, cond_reg, cond_mode);
    };
    if (!is_diamond_pair(s0, s1) && !is_diamond_pair(s1, s0)) {
      continue;
    }

    absl::btree_set<int> live_at_end_s2;
    for (int succ : target_blk.successors) {
      if (const auto it = live_cfg.sideband.basic_block_live_at_start.find(succ);
          it != live_cfg.sideband.basic_block_live_at_start.end()) {
        live_at_end_s2.insert(it->second.begin(), it->second.end());
      }
    }
    const sched_model::PostReloadBodyBounds orig_bounds =
        sched_model::FindPostReloadBodyBounds(out_region.sched_block, b);
    const int orig_body_len = orig_bounds.epilogue_begin - orig_bounds.prologue_end;
    if (orig_body_len <= 2) {
      continue;
    }
    std::vector<sched_model::Insn> orig_body;
    orig_body.reserve(static_cast<size_t>(orig_body_len));
    for (int i = orig_bounds.prologue_end; i < orig_bounds.epilogue_begin; ++i) {
      sched_model::Insn insn = out_region.sched_block[static_cast<size_t>(i)];
      insn.luid = i - orig_bounds.prologue_end;
      orig_body.push_back(std::move(insn));
    }
    sched_model::Sched1ProjectionContext proj_ctx =
        sched_model::BuildSched1ProjectionContextForBlock(b, cfg_ctx);
    proj_ctx.allow_post_call_combine_regs_split = false;
    proj_ctx.excluded_prologue_body_indices = sched_model::FindInterleavedPrologueSaveBodyIndices(
        out_region.sched_block, orig_bounds, b, mm);
    const sched_model::Sched1ProjectionView orig_view =
        sched_model::ProjectPostReloadBlockToSched1View(orig_body, mm, live_at_end_s2, proj_ctx);
    if (orig_view.core_insns.size() <= 1 ||
        sched_model::IsAchievable(orig_view.core_insns, orig_view.facts_s1, mm,
                                  sched_model::Phase::kSched1, orig_view.live_at_end_s1)) {
      continue;
    }

    // Build trial block inserting `(set (reg:M cond_reg) (reg:M cond_reg)) (REG_DEAD cond_reg)`
    // immediately before the trailing conditional jump.
    RtlPatternAndNotes noop_pn;
    RtlExpr reg_expr;
    reg_expr.op = RtlOp::kReg;
    reg_expr.mode = cond_mode;
    reg_expr.int_val = cond_reg;
    noop_pn.pattern = RtlExpr::MakeSet(reg_expr, reg_expr);
    noop_pn.reg_notes.push_back(RtlRegNote{
        .kind = RtlMachineMode::kRegDead,
        .list_op = RtlOp::kExprList,
        .datum = reg_expr,
    });
    const std::string noop_str = FormatGccPrintRtlPatternAndNotes(
        noop_pn.pattern, noop_pn.reg_notes, noop_pn.bracketed_notes, /*call_fusage=*/{});
    const size_t jump_orig_idx = out_region.sched_orig_indices.back();
    RtlBasicBlock trial_blk = out_blk;
    if (trial_blk.rtl_insns.size() != trial_blk.instructions.size()) {
      trial_blk.SyncRtlInsnsFromInstructions();
    }
    trial_blk.instructions.insert(trial_blk.instructions.begin() + jump_orig_idx, noop_str);
    RtlInsn noop_rinsn;
    noop_rinsn.canonical_pattern = noop_str;
    noop_rinsn.is_synthetic_rtl_expansion = true;
    trial_blk.rtl_insns.insert(trial_blk.rtl_insns.begin() + jump_orig_idx, std::move(noop_rinsn));

    const sched_model::ParsedSchedRegion trial_region =
        sched_model::ParseBlockForSchedModel(trial_blk, b, sched_model::Phase::kSched2);
    const int m = static_cast<int>(trial_region.sched_block.size());
    if (!trial_region.valid || m != m_orig + 1) {
      continue;
    }
    const sched_model::PostReloadBodyBounds bounds =
        sched_model::FindPostReloadBodyBounds(trial_region.sched_block, b);
    const int prologue_end = bounds.prologue_end;
    const int epilogue_begin = bounds.epilogue_begin;
    const int body_len = epilogue_begin - prologue_end;
    if (body_len <= 2) {
      continue;
    }
    absl::btree_set<int> noop_indices;
    for (int i = 0; i + 1 < m; ++i) {
      if (is_noop_self_move_insn(trial_region.sched_block[static_cast<size_t>(i)])) {
        noop_indices.insert(i);
      }
    }
    if (m - static_cast<int>(noop_indices.size()) != n) {
      continue;
    }
    std::vector<sched_model::Insn> base_wo;
    std::vector<int> trial_to_wo(static_cast<size_t>(m), -1);
    std::vector<int> wo_to_trial;
    base_wo.reserve(static_cast<size_t>(n));
    wo_to_trial.reserve(static_cast<size_t>(n));
    for (int i = 0; i < m; ++i) {
      if (noop_indices.contains(i)) {
        continue;
      }
      trial_to_wo[static_cast<size_t>(i)] = static_cast<int>(base_wo.size());
      wo_to_trial.push_back(i);
      sched_model::Insn insn = trial_region.sched_block[static_cast<size_t>(i)];
      insn.luid = static_cast<int>(base_wo.size());
      base_wo.push_back(std::move(insn));
    }
    absl::btree_map<std::string, std::vector<int>> target_buckets;
    for (int t = 0; t < n; ++t) {
      target_buckets[BuildSchedModelPatternKey(target_region.sched_block[static_cast<size_t>(t)])]
          .push_back(t);
    }
    absl::btree_map<std::string, size_t> bucket_cursor;
    std::vector<int> wo_to_target(static_cast<size_t>(n), -1);
    std::vector<int> target_to_wo(static_cast<size_t>(n), -1);
    bool bij_ok = true;
    for (int bi = 0; bi < n; ++bi) {
      const std::string key = BuildSchedModelPatternKey(base_wo[static_cast<size_t>(bi)]);
      const auto it = target_buckets.find(key);
      if (it == target_buckets.end() || bucket_cursor[key] >= it->second.size()) {
        bij_ok = false;
        break;
      }
      const int t = it->second[bucket_cursor[key]++];
      wo_to_target[static_cast<size_t>(bi)] = t;
      target_to_wo[static_cast<size_t>(t)] = bi;
    }
    if (!bij_ok) {
      continue;
    }
    const sched_model::PostReloadBodyBounds wo_bounds =
        sched_model::FindPostReloadBodyBounds(base_wo, b);

    auto eval_and_commit = [&](const std::vector<int>& trial_order) -> bool {
      std::vector<int> pref_wo_in_target;
      pref_wo_in_target.reserve(static_cast<size_t>(n));
      // Record each stripped noop's next non-noop anchor in `trial_order`.
      absl::btree_map<int, std::vector<int>> noops_before_wo;
      std::vector<int> pending_noops;
      for (int oi : trial_order) {
        if (noop_indices.contains(oi)) {
          pending_noops.push_back(oi);
          continue;
        }
        const int wi = trial_to_wo[static_cast<size_t>(oi)];
        if (!pending_noops.empty()) {
          auto& vec = noops_before_wo[wi];
          vec.insert(vec.end(), pending_noops.begin(), pending_noops.end());
          pending_noops.clear();
        }
        pref_wo_in_target.push_back(wo_to_target[static_cast<size_t>(wi)]);
      }
      if (static_cast<int>(pref_wo_in_target.size()) != n || !pending_noops.empty()) {
        return false;
      }
      const std::optional<std::vector<int>> cand_wo_in_target = sched_model::InvertBlockOrder(
          target_region.sched_block, facts_s2, mm, sched_model::Phase::kSched2, live_at_end_s2,
          pref_wo_in_target);
      if (!cand_wo_in_target.has_value()) {
        return false;
      }
      std::vector<int> cand_wo_in_base(static_cast<size_t>(n));
      for (int pos = 0; pos < n; ++pos) {
        cand_wo_in_base[static_cast<size_t>(pos)] =
            target_to_wo[static_cast<size_t>((*cand_wo_in_target)[static_cast<size_t>(pos)])];
      }
      if (!sched_model::PreservesPostReloadOrderSafety(
              base_wo, cand_wo_in_base, wo_bounds.prologue_end, wo_bounds.epilogue_begin,
              live_at_end_s2, cfg_ctx.cfg_copy_pairs, facts_s2, mm,
              /*allow_pure_reader_reg_dead_transfer=*/false, cfg_ctx.stack_layout,
              proj_ctx.excluded_prologue_body_indices)) {
        return false;
      }
      std::vector<int> cand_in_trial;
      cand_in_trial.reserve(static_cast<size_t>(m));
      for (int wi : cand_wo_in_base) {
        if (const auto nit = noops_before_wo.find(wi); nit != noops_before_wo.end()) {
          cand_in_trial.insert(cand_in_trial.end(), nit->second.begin(), nit->second.end());
        }
        cand_in_trial.push_back(wo_to_trial[static_cast<size_t>(wi)]);
      }
      if (static_cast<int>(cand_in_trial.size()) != m) {
        return false;
      }
      std::vector<sched_model::Insn> cand_body;
      cand_body.reserve(static_cast<size_t>(body_len));
      for (int pos = prologue_end; pos < epilogue_begin; ++pos) {
        sched_model::Insn insn =
            trial_region.sched_block[static_cast<size_t>(cand_in_trial[static_cast<size_t>(pos)])];
        insn.luid = pos - prologue_end;
        cand_body.push_back(std::move(insn));
      }
      const sched_model::Sched1ProjectionView cand_view =
          sched_model::ProjectPostReloadBlockToSched1View(cand_body, mm, live_at_end_s2, proj_ctx);
      if (cand_view.core_insns.size() <= 1 ||
          !sched_model::IsAchievable(cand_view.core_insns, cand_view.facts_s1, mm,
                                     sched_model::Phase::kSched1, cand_view.live_at_end_s1)) {
        return false;
      }
      ApplyReorderedSchedRegion(&trial_blk, trial_region, cand_in_trial);
      out_blk = std::move(trial_blk);
      return true;
    };

    std::vector<sched_model::Insn> trial_body;
    trial_body.reserve(static_cast<size_t>(body_len));
    for (int i = prologue_end; i < epilogue_begin; ++i) {
      sched_model::Insn insn = trial_region.sched_block[static_cast<size_t>(i)];
      insn.luid = i - prologue_end;
      trial_body.push_back(std::move(insn));
    }
    const sched_model::Sched1ProjectionView trial_view =
        sched_model::ProjectPostReloadBlockToSched1View(trial_body, mm, live_at_end_s2, proj_ctx);
    const int num_core = static_cast<int>(trial_view.core_insns.size());
    if (num_core <= 1 ||
        num_core + static_cast<int>(trial_view.pinned_prefix_orig_indices.size()) != body_len) {
      continue;
    }
    auto lift_core_order = [&](absl::Span<const int> core_ord) -> std::vector<int> {
      std::vector<int> full;
      full.reserve(static_cast<size_t>(m));
      for (int i = 0; i < prologue_end; ++i) {
        full.push_back(i);
      }
      for (int pp_rel : trial_view.pinned_prefix_orig_indices) {
        full.push_back(prologue_end + pp_rel);
      }
      for (int ci : core_ord) {
        full.push_back(prologue_end + trial_view.core_to_orig_index[static_cast<size_t>(ci)]);
      }
      for (int i = epilogue_begin; i < m; ++i) {
        full.push_back(i);
      }
      return full;
    };
    const std::vector<int> s1_order = sched_model::ScheduleSched1ViewCoreOrder(trial_view, mm);
    if (static_cast<int>(s1_order.size()) == num_core &&
        eval_and_commit(lift_core_order(s1_order))) {
      continue;
    }
    const std::vector<std::vector<int>> tie_orders =
        sched_model::CollectSched1TieFlipCoreOrders(trial_view, mm, /*max_orders=*/24);
    for (const std::vector<int>& alt : tie_orders) {
      if (static_cast<int>(alt.size()) == num_core && eval_and_commit(lift_core_order(alt))) {
        break;
      }
    }
  }
}

// Mirrors `optabs.c:2507-2523` (`emit_no_conflict_block`) + `sched.c:4803-4818`:
// when a `!gp64` post-`sched2` block is not `kSched1`-achievable without the
// `sched2`-deleted `(set (reg:DI dh) (reg:DI dh)) (REG_RETVAL)` self-move(s) of
// its disjoint `sign_extend`/`zero_extend` `(clobber (reg:DI dh)) (REG_LIBCALL)`
// block(s), restore those synthetic `REG_RETVAL` no-ops at `last_ext + 1` so
// `AlignRestoredNoConflictRetvalNoopsForSched1` can align them to exact `kSched1`
// slots while `sched2` (`sched.c:4813`) deletes them cleanly on replay.
void RestoreDisjointNoConflictRetvalNoopsIfNeededForSched1(
    RtlControlFlowGraph* out, const CompilationProfile& profile,
    const sched_model::PostReloadStackLayout* stripped_prologue_layout = nullptr) {
  if (out == nullptr) {
    return;
  }
  const sched_model::MachineModel mm = sched_model::MachineModel::FromProfile(profile);
  if (mm.Target64Bit()) {
    return;
  }
  bool any_libcall_clobber = false;
  for (const RtlBasicBlock& blk : out->rpo_blocks) {
    for (const std::string& s : blk.instructions) {
      const absl::StatusOr<RtlPatternAndNotes> pn = ParsePatternAndNotes(s);
      if (!pn.ok()) {
        continue;
      }
      if (pn->pattern.op == RtlOp::kClobber && pn->pattern.children.size() == 1 &&
          pn->pattern.children[0].IsHardReg() &&
          pn->pattern.children[0].mode == RtlMachineMode::kDi &&
          std::any_of(pn->reg_notes.begin(), pn->reg_notes.end(),
                      [](const RtlRegNote& n) { return n.kind == RtlMachineMode::kRegLibcall; })) {
        any_libcall_clobber = true;
        break;
      }
    }
    if (any_libcall_clobber) break;
  }
  if (!any_libcall_clobber) {
    return;
  }
  RtlControlFlowGraph live_cfg = *out;
  ReconstructRtlLiveness(
      &live_cfg, profile,
      {.reload_completed = true, .update_reg_notes = false, .preserve_phantom_pseudos = false});
  const sched_model::CfgSched1Context cfg_ctx = sched_model::ComputeCfgSched1Context(
      *out, live_cfg, mm, /*extra_b0_defs=*/{}, stripped_prologue_layout);

  for (size_t b = 0; b < out->rpo_blocks.size(); ++b) {
    RtlBasicBlock& blk = out->rpo_blocks[b];
    const sched_model::ParsedSchedRegion region =
        sched_model::ParseBlockForSchedModel(blk, b, sched_model::Phase::kSched2);
    if (!region.valid || region.sched_block.size() < 3) {
      continue;
    }
    absl::btree_set<int> live_at_end_s2;
    for (int succ_id : blk.successors) {
      if (const auto it = live_cfg.sideband.basic_block_live_at_start.find(succ_id);
          it != live_cfg.sideband.basic_block_live_at_start.end()) {
        live_at_end_s2.insert(it->second.begin(), it->second.end());
      }
    }
    const sched_model::PostReloadBodyBounds bounds =
        sched_model::FindPostReloadBodyBounds(region.sched_block, b);
    const int body_len = bounds.epilogue_begin - bounds.prologue_end;
    if (body_len < 3) {
      continue;
    }
    std::vector<sched_model::Insn> body;
    body.reserve(static_cast<size_t>(body_len));
    for (int i = bounds.prologue_end; i < bounds.epilogue_begin; ++i) {
      sched_model::Insn copy = region.sched_block[static_cast<size_t>(i)];
      copy.luid = i - bounds.prologue_end;
      body.push_back(std::move(copy));
    }
    sched_model::Sched1ProjectionContext proj_ctx =
        sched_model::BuildSched1ProjectionContextForBlock(b, cfg_ctx);
    proj_ctx.allow_post_call_combine_regs_split = false;
    proj_ctx.excluded_prologue_body_indices =
        sched_model::FindInterleavedPrologueSaveBodyIndices(region.sched_block, bounds, b, mm);
    const sched_model::Sched1ProjectionView view =
        sched_model::ProjectPostReloadBlockToSched1View(body, mm, live_at_end_s2, proj_ctx);
    if (view.core_insns.size() < 3 ||
        sched_model::InvertBlockOrder(view.core_insns, view.facts_s1, mm,
                                      sched_model::Phase::kSched1, view.live_at_end_s1)
            .has_value()) {
      continue;
    }
    std::vector<sched_model::Insn> expanded;
    sched_model::RegFacts expanded_facts;
    std::vector<int> exp_to_orig;
    if (!sched_model::detail::TryExpandUnpairedNoConflictRetvalForSched1(
            view.core_insns, view.facts_s1, &expanded, &expanded_facts, &exp_to_orig,
            /*include_disjoint_extends=*/true) ||
        !sched_model::IsAchievable(view.core_insns, view.facts_s1, mm, sched_model::Phase::kSched1,
                                   view.live_at_end_s1)) {
      continue;
    }
    // Map each synthetic `REG_RETVAL` target pseudo back to its post-reload
    // hard reg `dh` and insert right after its preceding core insn in `blk`.
    absl::btree_map<int, RtlExpr> pseudo_to_dh_expr;
    for (size_t ci = 0; ci < view.core_insns.size(); ++ci) {
      const RtlExpr& cpat = view.core_insns[ci].pn.pattern;
      if (cpat.op == RtlOp::kClobber && cpat.children.size() == 1 &&
          cpat.children[0].op == RtlOp::kReg && cpat.children[0].mode == RtlMachineMode::kDi) {
        const RtlExpr& bpat = body[static_cast<size_t>(view.core_to_orig_index[ci])].pn.pattern;
        if (bpat.op == RtlOp::kClobber && bpat.children.size() == 1 &&
            bpat.children[0].IsHardReg()) {
          RtlExpr reg_dh = bpat.children[0];
          reg_dh.flags = RtlFlags{};
          pseudo_to_dh_expr[cpat.children[0].RegNo()] = std::move(reg_dh);
        }
      }
    }
    std::vector<std::pair<size_t, std::string>> insertions;
    int last_core = -1;
    for (size_t ei = 0; ei < expanded.size(); ++ei) {
      if (exp_to_orig[ei] >= 0) {
        last_core = exp_to_orig[ei];
        continue;
      }
      if (last_core < 0) continue;
      const int target_r = expanded[ei].pn.pattern.SetDest().RegNo();
      const auto it = pseudo_to_dh_expr.find(target_r);
      if (it == pseudo_to_dh_expr.end()) continue;
      const int prev_si =
          bounds.prologue_end + view.core_to_orig_index[static_cast<size_t>(last_core)];
      const size_t ins_pos =
          static_cast<size_t>(region.sched_orig_indices[static_cast<size_t>(prev_si)]) + 1;
      RtlPatternAndNotes rv;
      rv.pattern = RtlExpr::MakeSet(it->second, it->second);
      rv.reg_notes.push_back(RtlRegNote{
          .kind = RtlMachineMode::kRegRetval,
          .list_op = RtlOp::kInsnList,
          .datum = RtlExpr::MakeNil(),
      });
      insertions.emplace_back(ins_pos, rv.ToGccPrintRtlString());
    }
    if (insertions.empty()) continue;
    std::stable_sort(insertions.begin(), insertions.end(),
                     [](const auto& a, const auto& b_i) { return a.first < b_i.first; });
    if (blk.rtl_insns.size() != blk.instructions.size()) {
      blk.SyncRtlInsnsFromInstructions();
    }
    const size_t m = blk.instructions.size();
    std::vector<std::string> new_insns;
    std::vector<RtlInsn> new_rtl_insns;
    new_insns.reserve(m + insertions.size());
    new_rtl_insns.reserve(m + insertions.size());
    size_t cur = 0;
    for (size_t i = 0; i <= m; ++i) {
      while (cur < insertions.size() && insertions[cur].first == i) {
        RtlInsn ri;
        ri.canonical_pattern = insertions[cur].second;
        ri.is_synthetic_rtl_expansion = true;
        new_insns.push_back(insertions[cur].second);
        new_rtl_insns.push_back(std::move(ri));
        ++cur;
      }
      if (i < m) {
        new_insns.push_back(std::move(blk.instructions[i]));
        new_rtl_insns.push_back(std::move(blk.rtl_insns[i]));
      }
    }
    blk.instructions = std::move(new_insns);
    blk.rtl_insns = std::move(new_rtl_insns);
  }
}

// Aligns synthetic `(set (reg:DI dh) (reg:DI dh)) (REG_RETVAL)` no-op moves
// restored by `RestoreSched2PreScheduleDeletedNoopMoves` (`reload1.c`/`sched.c:4803-4821`)
// when `sched1` scheduled an independent insn between the last `REG_NO_CONFLICT`
// subword set and the `REG_RETVAL` no-op (`sched.c:schedule_block`). Moving a
// synthetic no-op self-move across independent insns that do not touch `dh` is
// invisible to `sched2`/`reload`/`local-alloc` and restores exact `kSched1` placement.
void AlignRestoredNoConflictRetvalNoopsForSched1(
    RtlControlFlowGraph* out, const CompilationProfile& profile,
    const sched_model::PostReloadStackLayout* stripped_prologue_layout = nullptr) {
  if (out == nullptr) {
    return;
  }
  auto has_synth_retval_note = [](const RtlBasicBlock& blk, size_t i) -> bool {
    if (i >= blk.rtl_insns.size() || !blk.rtl_insns[i].is_synthetic_rtl_expansion) {
      return false;
    }
    const absl::StatusOr<RtlPatternAndNotes> parsed = ParsePatternAndNotes(blk.instructions[i]);
    if (!parsed.ok()) {
      return false;
    }
    return std::any_of(
        parsed->reg_notes.begin(), parsed->reg_notes.end(),
        [](const RtlRegNote& note) { return note.kind == RtlMachineMode::kRegRetval; });
  };
  bool any_candidate = false;
  for (const RtlBasicBlock& blk : out->rpo_blocks) {
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      if (has_synth_retval_note(blk, i)) {
        any_candidate = true;
        break;
      }
    }
    if (any_candidate) {
      break;
    }
  }
  if (!any_candidate) {
    return;
  }

  const sched_model::MachineModel mm = sched_model::MachineModel::FromProfile(profile);
  RtlControlFlowGraph live_cfg = *out;
  ReconstructRtlLiveness(
      &live_cfg, profile,
      {.reload_completed = true, .update_reg_notes = false, .preserve_phantom_pseudos = false});
  const sched_model::CfgSched1Context cfg_ctx = sched_model::ComputeCfgSched1Context(
      *out, live_cfg, mm, /*extra_b0_defs=*/{}, stripped_prologue_layout);

  auto is_synth_retval_di_self_move = [&](const RtlBasicBlock& blk,
                                          const sched_model::ParsedSchedRegion& region,
                                          int sched_idx, int* out_dh) -> bool {
    const int orig_idx = region.sched_orig_indices[static_cast<size_t>(sched_idx)];
    if (orig_idx < 0 || static_cast<size_t>(orig_idx) >= blk.rtl_insns.size() ||
        !blk.rtl_insns[static_cast<size_t>(orig_idx)].is_synthetic_rtl_expansion) {
      return false;
    }
    const sched_model::Insn& insn = region.sched_block[static_cast<size_t>(sched_idx)];
    const RtlExpr& pat = insn.pn.pattern;
    if (insn.kind != sched_model::Insn::Kind::kInsn || !pat.IsSet() || !pat.SetDest().IsHardReg() ||
        !pat.SetSrc().IsHardReg() || pat.SetDest().mode != RtlMachineMode::kDi ||
        pat.SetSrc().mode != RtlMachineMode::kDi || pat.SetDest().RegNo() != pat.SetSrc().RegNo()) {
      return false;
    }
    const bool has_retval =
        std::any_of(insn.pn.reg_notes.begin(), insn.pn.reg_notes.end(),
                    [](const RtlRegNote& note) { return note.kind == RtlMachineMode::kRegRetval; });
    if (!has_retval) {
      return false;
    }
    *out_dh = pat.SetDest().RegNo();
    return true;
  };

  for (size_t b = 0; b < out->rpo_blocks.size(); ++b) {
    RtlBasicBlock& blk = out->rpo_blocks[b];
    bool blk_has_synth_retval = false;
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      if (has_synth_retval_note(blk, i)) {
        blk_has_synth_retval = true;
        break;
      }
    }
    if (!blk_has_synth_retval) {
      continue;
    }
    const sched_model::ParsedSchedRegion region =
        sched_model::ParseBlockForSchedModel(blk, b, sched_model::Phase::kSched2);
    if (!region.valid || region.sched_block.size() <= 1) {
      continue;
    }
    const int n = static_cast<int>(region.sched_block.size());
    absl::btree_set<int> live_at_end_s2;
    for (int succ_id : blk.successors) {
      const auto it = live_cfg.sideband.basic_block_live_at_start.find(succ_id);
      if (it != live_cfg.sideband.basic_block_live_at_start.end()) {
        live_at_end_s2.insert(it->second.begin(), it->second.end());
      }
    }
    const sched_model::PostReloadBodyBounds bounds =
        sched_model::FindPostReloadBodyBounds(region.sched_block, b);
    const int prologue_end = bounds.prologue_end;
    const int epilogue_begin = bounds.epilogue_begin;
    const int body_len = epilogue_begin - prologue_end;
    if (body_len <= 1) {
      continue;
    }
    std::vector<sched_model::Insn> body;
    body.reserve(static_cast<size_t>(body_len));
    for (int i = prologue_end; i < epilogue_begin; ++i) {
      sched_model::Insn copy = region.sched_block[static_cast<size_t>(i)];
      copy.luid = i - prologue_end;
      body.push_back(std::move(copy));
    }
    sched_model::Sched1ProjectionContext proj_ctx =
        sched_model::BuildSched1ProjectionContextForBlock(b, cfg_ctx);
    proj_ctx.allow_post_call_combine_regs_split = false;
    proj_ctx.excluded_prologue_body_indices =
        sched_model::FindInterleavedPrologueSaveBodyIndices(region.sched_block, bounds, b, mm);
    const sched_model::Sched1ProjectionView view =
        sched_model::ProjectPostReloadBlockToSched1View(body, mm, live_at_end_s2, proj_ctx);
    const int num_core = static_cast<int>(view.core_insns.size());
    if (num_core <= 1 ||
        sched_model::IsAchievable(view.core_insns, view.facts_s1, mm, sched_model::Phase::kSched1,
                                  view.live_at_end_s1)) {
      continue;
    }
    absl::btree_map<int, int> synth_retval_core_dh;
    for (int ci = 0; ci < num_core; ++ci) {
      const int si = prologue_end + view.core_to_orig_index[static_cast<size_t>(ci)];
      int dh = -1;
      if (is_synth_retval_di_self_move(blk, region, si, &dh)) {
        synth_retval_core_dh[ci] = dh;
      }
    }
    if (synth_retval_core_dh.empty()) {
      continue;
    }

    // Verify `order` preserves every non-synthetic-`REG_RETVAL` core insn in
    // its exact original relative order and only shifts synthetic `REG_RETVAL`
    // no-op moves across independent insns.
    absl::btree_map<int, std::vector<int>> insert_before_base_si;
    std::vector<int> insert_at_body_end;
    absl::btree_set<int> moved_base_sis;
    auto try_extract_synth_moves = [&](const std::vector<int>& order) -> bool {
      if (static_cast<int>(order.size()) != num_core) {
        return false;
      }
      insert_before_base_si.clear();
      insert_at_body_end.clear();
      moved_base_sis.clear();
      int expected_real = 0;
      while (expected_real < num_core && synth_retval_core_dh.contains(expected_real)) {
        ++expected_real;
      }
      for (size_t pos = 0; pos < order.size(); ++pos) {
        const int ci = order[pos];
        if (!synth_retval_core_dh.contains(ci)) {
          if (ci != expected_real) {
            return false;
          }
          ++expected_real;
          while (expected_real < num_core && synth_retval_core_dh.contains(expected_real)) {
            ++expected_real;
          }
          continue;
        }
        const int rv_si = prologue_end + view.core_to_orig_index[static_cast<size_t>(ci)];
        int next_non_rv_si = epilogue_begin;
        int next_non_rv_ci = -1;
        for (size_t q = pos + 1; q < order.size(); ++q) {
          if (!synth_retval_core_dh.contains(order[q])) {
            next_non_rv_ci = order[q];
            next_non_rv_si = prologue_end + view.core_to_orig_index[static_cast<size_t>(order[q])];
            break;
          }
        }
        // Mirrors `reload1.c:5641-6160` (`emit_reload_insns`): never insert a
        // synthetic `REG_RETVAL` self-move between a core insn and its folded
        // input reloads (`input_reload_before_core`).
        if (next_non_rv_ci >= 0) {
          for (const auto& [reload_rel, cons_ci] : view.input_reload_before_core) {
            if (cons_ci == next_non_rv_ci) {
              const int reload_si = prologue_end + reload_rel;
              if (reload_si < next_non_rv_si) {
                next_non_rv_si = reload_si;
              }
            }
          }
        }
        if (next_non_rv_si < rv_si) {
          return false;
        }
        if (next_non_rv_si == rv_si) {
          continue;
        }
        const int dh = synth_retval_core_dh[ci];
        for (int mid = rv_si + 1; mid < next_non_rv_si; ++mid) {
          const sched_model::Insn& minsn = region.sched_block[static_cast<size_t>(mid)];
          if (minsn.kind == sched_model::Insn::Kind::kCall ||
              minsn.kind == sched_model::Insn::Kind::kJump || minsn.pn.pattern.ContainsReg(dh) ||
              minsn.pn.pattern.ContainsReg(dh + 1)) {
            return false;
          }
        }
        moved_base_sis.insert(rv_si);
        if (next_non_rv_si < epilogue_begin) {
          insert_before_base_si[next_non_rv_si].push_back(rv_si);
        } else {
          insert_at_body_end.push_back(rv_si);
        }
      }
      return !moved_base_sis.empty();
    };
    if (!try_extract_synth_moves(sched_model::ScheduleSched1ViewCoreOrder(view, mm)) &&
        !try_extract_synth_moves(sched_model::ScheduleClosestSched1CoreOrder(view, mm))) {
      continue;
    }

    std::vector<int> cand_in_base;
    cand_in_base.reserve(static_cast<size_t>(n));
    for (int si = 0; si < n; ++si) {
      if (si == epilogue_begin) {
        for (int rv_si : insert_at_body_end) {
          cand_in_base.push_back(rv_si);
        }
      }
      if (const auto it = insert_before_base_si.find(si); it != insert_before_base_si.end()) {
        for (int rv_si : it->second) {
          cand_in_base.push_back(rv_si);
        }
      }
      if (!moved_base_sis.contains(si)) {
        cand_in_base.push_back(si);
      }
    }
    if (epilogue_begin == n) {
      for (int rv_si : insert_at_body_end) {
        cand_in_base.push_back(rv_si);
      }
    }
    if (static_cast<int>(cand_in_base.size()) != n) {
      continue;
    }
    bool changed = false;
    for (int i = 0; i < n; ++i) {
      if (cand_in_base[static_cast<size_t>(i)] != i) {
        changed = true;
        break;
      }
    }
    if (!changed) {
      continue;
    }

    std::vector<sched_model::Insn> cand_body;
    cand_body.reserve(static_cast<size_t>(body_len));
    for (int pos = prologue_end; pos < epilogue_begin; ++pos) {
      sched_model::Insn copy =
          region.sched_block[static_cast<size_t>(cand_in_base[static_cast<size_t>(pos)])];
      copy.luid = pos - prologue_end;
      cand_body.push_back(std::move(copy));
    }
    const sched_model::Sched1ProjectionView cand_view =
        sched_model::ProjectPostReloadBlockToSched1View(cand_body, mm, live_at_end_s2, proj_ctx);
    if (cand_view.core_insns.size() > 1 &&
        sched_model::IsAchievable(cand_view.core_insns, cand_view.facts_s1, mm,
                                  sched_model::Phase::kSched1, cand_view.live_at_end_s1)) {
      ApplyReorderedSchedRegion(&blk, region, cand_in_base);
    }
  }
}

// After `SelectSched1AchievablePreimageForSched2` re-adjoins reload groups,
// restores `reload1.c:702, 2229, 4758-4766` round-robin spill-register
// ordering (`RestoreCrossBankReloadSpillRoundRobinOrder`,
// `RestoreRoundRobinFpReloadGroupOrder`, `RestoreRoundRobinTwoRegFpSpillOrder`)
// strictly gated on exact forward `sched_model::Schedule(..., Phase::kSched2)`
// verification against `scheduled_cfg`.
// Canonicalizes adjacent sibling stack-spill input reloads feeding `insns[i + 2]`
// into ascending operand preorder (`reload1.c:6478-6482` `emit_reload_insns`:
// `for (j = 0; j < reload_n_operands; j++) emit_insns_before(input_reload_insns[j], ...)`),
// verified per-swap against exact `kSched2` forward replay (`verify_cand`).
template <typename VerifyFn>
bool RestoreAdjacentInputReloadOperandOrder(const RtlControlFlowGraph& live_cfg, size_t block_idx,
                                            bool gp64, bool fp64,
                                            const absl::btree_set<int64_t>& proven_spill_offsets,
                                            const sched_model::RegFacts& facts_s2,
                                            const sched_model::MachineModel& mm,
                                            const VerifyFn& verify_cand,
                                            std::vector<ParsedBlockInsn>* insns_ptr) {
  std::vector<ParsedBlockInsn>& insns = *insns_ptr;
  if (insns.size() < 3 || proven_spill_offsets.empty()) {
    return false;
  }
  const int expected_base = live_cfg.sideband.frame_pointer_needed ? kMipsFpRegno : kMipsSpRegno;
  absl::btree_set<int> live_at_end;
  if (block_idx < live_cfg.rpo_blocks.size()) {
    for (int succ : live_cfg.rpo_blocks[block_idx].successors) {
      if (const auto it = live_cfg.sideband.basic_block_live_at_start.find(succ);
          it != live_cfg.sideband.basic_block_live_at_start.end()) {
        live_at_end.insert(it->second.begin(), it->second.end());
      }
    }
  }
  auto is_dead_after = [&](size_t cons_idx, const absl::btree_set<int>& regs) {
    for (int r : regs) {
      if (insns[cons_idx].write_regs.contains(r)) {
        continue;
      }
      bool killed = false;
      for (size_t k = cons_idx + 1; k < insns.size(); ++k) {
        if (insns[k].read_regs.contains(r)) {
          return false;
        }
        if (insns[k].write_regs.contains(r) ||
            (IsCallExpr(insns[k].parsed.pattern) && mm.CallUsed(r))) {
          killed = true;
          break;
        }
      }
      if (!killed && live_at_end.contains(r)) {
        return false;
      }
    }
    return true;
  };
  auto extract_spill_load = [&](size_t idx, int64_t* out_off, int* out_reg,
                                RtlMachineMode* out_mode) {
    const RtlExpr& pat = insns[idx].parsed.pattern;
    int base = -1;
    int64_t off = 0, sz = 0;
    if (!pat.IsSet() || !pat.SetDest().IsHardReg() || pat.SetDest().flags.integrated ||
        !insns[idx].parsed.reg_notes.empty() ||
        !ExtractStackBaseDispMem(pat.SetSrc(), &base, &off, &sz) || base != expected_base ||
        pat.SetSrc().flags.in_struct || pat.SetSrc().flags.unchanging ||
        !proven_spill_offsets.contains(off)) {
      return false;
    }
    *out_off = off;
    *out_reg = pat.SetDest().RegNo();
    *out_mode = pat.SetDest().mode;
    return true;
  };

  bool any_changed = false;
  for (size_t i = 0; i + 2 < insns.size(); ++i) {
    int64_t off0 = 0, off1 = 0;
    int r0 = -1, r1 = -1;
    RtlMachineMode m0 = RtlMachineMode::kNone, m1 = RtlMachineMode::kNone;
    if (!extract_spill_load(i, &off0, &r0, &m0) || !extract_spill_load(i + 1, &off1, &r1, &m1) ||
        off0 == off1) {
      continue;
    }
    absl::btree_set<int> w0, w1;
    InsertRegSpan(r0, m0, gp64, fp64, &w0);
    InsertRegSpan(r1, m1, gp64, fp64, &w1);
    if (!SetsAreDisjoint(w0, w1)) {
      continue;
    }
    const RtlExpr& cpat = insns[i + 2].parsed.pattern;
    if (IsCallExpr(cpat) || IsJumpOrReturnExpr(cpat) || cpat.op == RtlOp::kUse ||
        cpat.op == RtlOp::kClobber || SetsAreDisjoint(insns[i + 2].read_regs, w0) ||
        SetsAreDisjoint(insns[i + 2].read_regs, w1) || !is_dead_after(i + 2, w0) ||
        !is_dead_after(i + 2, w1)) {
      continue;
    }
    const int ord0 = FirstReadRegPreorderIndex(cpat, w0);
    const int ord1 = FirstReadRegPreorderIndex(cpat, w1);
    if (ord0 <= 0 || ord1 <= 0 || ord1 >= ord0) {
      continue;
    }
    const std::vector<std::vector<bool>> hazard = BuildSched2HazardMatrix(insns, facts_s2, mm);
    if (hazard[i][i + 1]) {
      continue;
    }
    std::vector<ParsedBlockInsn> trial = insns;
    std::swap(trial[i], trial[i + 1]);
    if (verify_cand(trial)) {
      insns = std::move(trial);
      any_changed = true;
    }
  }
  return any_changed;
}

// Mirrors `local-alloc.c:2158-2182` (`find_free_reg` ascending hard-register
// scan) + `reload1.c:6490, 6583` (`emit_reload_insns`): when `sched2` sinks an
// adjacent proven single-block output-spill pair `(prod, st)` (defining
// non-self-RMW spill register `src_r` and storing to spill slot `[base+off]`
// that dies in-block at `last_u`) past an independent instruction `k < prod`
// carrying `(REG_DEAD r)` for a lower same-bank register `r < src_r` that is
// otherwise completely unused across `[k+1, last_u]`, `r` would be free across
// the entire spilled live range, making `local_alloc`'s choice of `src_r`
// impossible. Hoist `(prod, st)` ahead of `k` (and any contiguous immediately
// preceding independent same-bank `REG_DEAD`-carrying instructions) whenever
// verified against exact `kSched2` forward replay.
template <typename VerifyFn>
bool RestoreSunkOutputSpillLiveOverlap(const RtlControlFlowGraph& live_cfg, size_t b, bool gp64,
                                       bool fp64, const PostReloadFrameSlotClassification& slots,
                                       const sched_model::RegFacts& facts_s2,
                                       const sched_model::MachineModel& mm,
                                       const VerifyFn& verify_cand,
                                       std::vector<ParsedBlockInsn>* insns_ptr) {
  auto& insns = *insns_ptr;
  if (insns.size() < 4 || slots.proven_reload_spill_offsets.empty()) return false;
  const bool fp_needed = live_cfg.sideband.frame_pointer_needed;
  const int exp_base = fp_needed ? kMipsFpRegno : kMipsSpRegno;
  const size_t body_start =
      (b == 0) ? ScanB0PrologueGprSaves(live_cfg, b, insns, slots.proven_reload_spill_offsets, gp64,
                                        fp64)
                     .body_start
               : 0;
  auto resolve_spill = [&](const RtlExpr& e, int64_t* mo_out = nullptr,
                           int64_t* ms_out = nullptr) -> std::optional<int64_t> {
    int mb = -1;
    int64_t mo = 0, ms = 0;
    if (!ExtractStackBaseDispMem(e, &mb, &mo, &ms) || mb != exp_base) return std::nullopt;
    if (mo_out) *mo_out = mo;
    if (ms_out) *ms_out = ms;
    return ResolveProvenBigEndianSpillOffset(mo, ms, slots.proven_reload_spill_offsets, gp64);
  };
  auto is_barrier_insn = [](const ParsedBlockInsn& insn) {
    const RtlExpr& p = insn.parsed.pattern;
    if (p.op == RtlOp::kSequence || IsCallExpr(p) || IsJumpOrReturnExpr(p)) return true;
    return std::any_of(
        insn.parsed.reg_notes.begin(), insn.parsed.reg_notes.end(), [](const RtlRegNote& n) {
          return n.kind == RtlMachineMode::kRegLibcall || n.kind == RtlMachineMode::kRegRetval;
        });
  };
  auto touches_slot = [&](const ParsedBlockInsn& insn, std::optional<int64_t> wide_off,
                          int64_t wide_sz) {
    bool hit = false;
    insn.parsed.pattern.Visit([&](const RtlExpr& n) {
      if (hit) return;
      int64_t mo = 0, ms = 0;
      const auto resolved = resolve_spill(n, &mo, &ms);
      if (!wide_off.has_value()) {
        hit = resolved.has_value();
      } else if (resolved == wide_off ||
                 (ms > 0 && mo < *wide_off + wide_sz && *wide_off < mo + ms)) {
        hit = true;
      }
    });
    return hit;
  };

  bool any_changed = false;
  for (int iter = 0; iter < 8; ++iter) {
    std::optional<std::vector<std::vector<bool>>> has_dep_opt;
    bool applied = false;
    for (size_t st = body_start + 2; st < insns.size() && !applied; ++st) {
      const RtlExpr& sp = insns[st].parsed.pattern;
      int64_t off = 0, sz = 0;
      if (!sp.IsSet() || !sp.SetSrc().IsHardReg() || sp.SetSrc().flags.integrated ||
          sp.SetDest().flags.in_struct || sp.SetDest().flags.volatil ||
          sp.SetDest().flags.unchanging) {
        continue;
      }
      const auto wide_off = resolve_spill(sp.SetDest(), &off, &sz);
      if (!wide_off.has_value() || slots.caller_save_offsets.contains(off) ||
          slots.caller_save_offsets.contains(*wide_off)) {
        continue;
      }
      const int src_r = sp.SetSrc().RegNo();
      const RtlMachineMode src_mode = sp.SetSrc().mode;
      const bool is_fpr = (src_r >= kMipsFirstFpr && src_r <= kMipsLastFpr);
      const bool is_gpr = (src_r >= 2 && src_r <= 25) || (src_r == kMipsFpRegno && !fp_needed);
      if ((!is_gpr && !is_fpr) || HasRegDeadCoveringSpan(insns[st].parsed, src_r, src_mode, mm)) {
        continue;
      }
      const int src_nw = std::max(1, mm.HardRegNRegs(src_r, src_mode));
      const int64_t reg_unit_sz = is_fpr ? (fp64 ? 8 : 4) : (gp64 ? 8 : 4);
      const int64_t wide_sz = std::max<int64_t>(sz, static_cast<int64_t>(src_nw) * reg_unit_sz);
      absl::btree_set<int> src_words;
      InsertRegSpan(src_r, src_mode, gp64, fp64, &src_words);

      const size_t prod = st - 1;
      const RtlExpr& pp = insns[prod].parsed.pattern;
      if (is_barrier_insn(insns[prod]) || is_barrier_insn(insns[st]) ||
          !SetsAreDisjoint(insns[prod].read_regs, src_words) ||
          touches_slot(insns[prod], wide_off, wide_sz)) {
        continue;
      }
      auto defines_full_src = [&](const RtlExpr& s) {
        if (!s.IsSet() || !s.SetDest().IsHardReg() || s.SetDest().flags.integrated ||
            StackSlotModeByteSize(s.SetDest().mode) < sz || s.SetSrc().IsReg()) {
          return false;
        }
        absl::btree_set<int> dw;
        InsertRegSpan(s.SetDest().RegNo(), s.SetDest().mode, gp64, fp64, &dw);
        return std::all_of(src_words.begin(), src_words.end(),
                           [&](int w) { return dw.contains(w); });
      };
      const bool prod_ok = defines_full_src(pp) ||
                           (pp.IsParallel() &&
                            std::any_of(pp.children.begin(), pp.children.end(), defines_full_src));
      if (!prod_ok || std::any_of(insns.begin(), insns.begin() + static_cast<std::ptrdiff_t>(prod),
                                  [&](const ParsedBlockInsn& x) {
                                    return touches_slot(x, wide_off, wide_sz);
                                  })) {
        continue;
      }
      size_t last_u = insns.size();
      bool crosses_call = false;
      for (size_t m = st + 1; m < insns.size(); ++m) {
        crosses_call |= IsCallExpr(insns[m].parsed.pattern);
        if (std::any_of(insns[m].parsed.reg_notes.begin(), insns[m].parsed.reg_notes.end(),
                        [&](const RtlRegNote& n) {
                          return n.kind == RtlMachineMode::kRegDead &&
                                 resolve_spill(n.datum) == wide_off;
                        })) {
          last_u = m;
          break;
        }
        if (insns[m].parsed.pattern.IsSet() &&
            resolve_spill(insns[m].parsed.pattern.SetDest()) == wide_off) {
          break;
        }
      }
      if (last_u >= insns.size()) continue;
      if (!has_dep_opt.has_value()) has_dep_opt = BuildSched2HazardMatrix(insns, facts_s2, mm);
      const auto& has_dep = *has_dep_opt;
      const int bank_lo = is_fpr ? kMipsFirstFpr : 2;
      const int bank_hi = is_fpr ? kMipsLastFpr : 25;
      auto is_same_bank_dead_cand = [&](size_t k, bool require_lower_free) -> bool {
        for (const RtlRegNote& n : insns[k].parsed.reg_notes) {
          if (n.kind != RtlMachineMode::kRegDead || !n.datum.IsHardReg() ||
              n.datum.IsArgPointerReg()) {
            continue;
          }
          const int r = n.datum.RegNo();
          if (r < bank_lo || r > bank_hi) continue;
          if (!require_lower_free) return true;
          if (r >= src_r || mm.HardRegNRegs(r, src_mode) != src_nw ||
              (is_fpr && !fp64 && (r & 1) != 0) ||
              (src_nw == 2 && ((r & 1) != 0 || r + 1 > bank_hi)) ||
              std::max(1, mm.HardRegNRegs(r, n.datum.mode)) < src_nw) {
            continue;
          }
          absl::btree_set<int> r_words;
          bool legal = true;
          for (int w = 0; w < src_nw; ++w) {
            r_words.insert(r + w);
            if (crosses_call && mm.CallUsed(r + w)) legal = false;
          }
          if (!SetsAreDisjoint(insns[k].write_regs, r_words)) {
            legal = false;
          }
          for (size_t m = k + 1; m <= last_u && legal; ++m) {
            if (!SetsAreDisjoint(insns[m].read_regs, r_words) ||
                !SetsAreDisjoint(insns[m].write_regs, r_words)) {
              legal = false;
            }
          }
          if (legal) return true;
        }
        return false;
      };
      auto can_cross = [&](size_t k) {
        return !has_dep[k][prod] && !has_dep[k][st] && !is_barrier_insn(insns[k]) &&
               !touches_slot(insns[k], std::nullopt, 0) &&
               SetsAreDisjoint(insns[k].read_regs, src_words) &&
               SetsAreDisjoint(insns[k].write_regs, src_words);
      };

      std::optional<size_t> k_viol;
      for (size_t k = prod; k > body_start; --k) {
        if (!can_cross(k - 1)) break;
        if (is_same_bank_dead_cand(k - 1, /*require_lower_free=*/true)) {
          k_viol = k - 1;
          break;
        }
      }
      if (!k_viol.has_value()) continue;
      size_t hoist_to = *k_viol;
      while (hoist_to > body_start && can_cross(hoist_to - 1) &&
             is_same_bank_dead_cand(hoist_to - 1, /*require_lower_free=*/false)) {
        --hoist_to;
      }
      for (size_t pos = hoist_to; pos <= *k_viol; ++pos) {
        std::vector<ParsedBlockInsn> cand;
        cand.reserve(insns.size());
        cand.insert(cand.end(), insns.begin(), insns.begin() + static_cast<std::ptrdiff_t>(pos));
        cand.push_back(insns[prod]);
        cand.push_back(insns[st]);
        cand.insert(cand.end(), insns.begin() + static_cast<std::ptrdiff_t>(pos),
                    insns.begin() + static_cast<std::ptrdiff_t>(prod));
        cand.insert(cand.end(), insns.begin() + static_cast<std::ptrdiff_t>(st + 1), insns.end());
        if (verify_cand(cand)) {
          insns = std::move(cand);
          any_changed = true;
          applied = true;
          break;
        }
      }
    }
    if (!applied) break;
  }
  return any_changed;
}

void CollectStackBaseReadMemRanges(const RtlExpr& root, int exp_base,
                                   std::vector<std::pair<int64_t, int64_t>>* out,
                                   std::vector<std::pair<int64_t, int64_t>>* writes_out = nullptr) {
  auto record_mem = [&](const RtlExpr& e, std::vector<std::pair<int64_t, int64_t>>* dst_vec) {
    int mb = -1;
    int64_t mo = 0, ms = 0;
    if (ExtractStackBaseDispMem(e, &mb, &mo, &ms) && mb == exp_base && ms > 0) {
      dst_vec->emplace_back(mo, mo + ms);
    }
  };
  auto walk_read = [&](const auto& self, const RtlExpr& e) -> void {
    if (e.IsMem()) {
      record_mem(e, out);
      if (!e.children.empty()) self(self, e.children[0]);
      return;
    }
    for (const RtlExpr& ch : e.children) self(self, ch);
  };
  auto walk_stmt = [&](const auto& self, const RtlExpr& stmt) -> void {
    if (stmt.IsSet() && stmt.children.size() == 2) {
      const RtlExpr* dst = &stmt.SetDest();
      while (dst->op == RtlOp::kSubreg || dst->op == RtlOp::kStrictLowPart ||
             dst->op == RtlOp::kZeroExtract || dst->op == RtlOp::kSignExtract) {
        if ((dst->op == RtlOp::kZeroExtract || dst->op == RtlOp::kSignExtract) &&
            dst->children.size() >= 3) {
          walk_read(walk_read, dst->children[1]);
          walk_read(walk_read, dst->children[2]);
        }
        if (dst->children.empty()) break;
        dst = &dst->children[0];
      }
      if (dst->IsMem()) {
        if (writes_out != nullptr) record_mem(*dst, writes_out);
        if (!dst->children.empty()) walk_read(walk_read, dst->children[0]);
      }
      walk_read(walk_read, stmt.SetSrc());
    } else if (stmt.IsParallel()) {
      for (const RtlExpr& ch : stmt.children) self(self, ch);
    } else if (stmt.op == RtlOp::kClobber) {
      if (writes_out != nullptr && !stmt.children.empty() && stmt.children[0].IsMem()) {
        record_mem(stmt.children[0], writes_out);
      }
    } else {
      walk_read(walk_read, stmt);
    }
  };
  walk_stmt(walk_stmt, root);
}

void CollectStackBaseAllMemRanges(const RtlPatternAndNotes& pn, int exp_base,
                                  std::vector<std::pair<int64_t, int64_t>>* out) {
  auto walk = [&](const auto& self, const RtlExpr& e) -> void {
    if (e.IsMem()) {
      int mb = -1;
      int64_t mo = 0, ms = 0;
      if (ExtractStackBaseDispMem(e, &mb, &mo, &ms) && mb == exp_base && ms > 0) {
        out->emplace_back(mo, mo + ms);
      }
      if (!e.children.empty()) self(self, e.children[0]);
      return;
    }
    for (const RtlExpr& ch : e.children) self(self, ch);
  };
  walk(walk, pn.pattern);
  for (const RtlRegNote& note : pn.reg_notes) {
    if (note.kind == RtlMachineMode::kRegDead) walk(walk, note.datum);
  }
}

struct DyingUseHardSpan {
  int r = -1;
  bool is_fpr = false;
  bool is_md_origin = false;
  int md_src_reg = -1;
  int nregs = 1;
  int64_t mode_bytes = 0;
  int64_t spill_offset = -1;
  size_t pre_def_idx = 0;
  size_t def_idx = 0;
  std::optional<size_t> spill_st_idx;
  std::optional<size_t> reload_ld_idx;
  size_t use_idx = 0;
  HardRegSet words;
  HardRegSet spill_st_words;
  HardRegSet reload_ld_words;
};

bool HardRegSetsOverlap(HardRegSet x, HardRegSet y) {
  return ((x.lo & y.lo) | ((x.hi & y.hi) & 0xfULL)) != 0;
}

HardRegSet ExtractHardRegNoteMask(const RtlPatternAndNotes& pn, RtlMachineMode kind, bool gp64,
                                  bool fp64) {
  HardRegSet out;
  for (const RtlRegNote& note : pn.reg_notes) {
    if (note.kind == kind && note.datum.IsHardReg() && !note.datum.IsArgPointerReg()) {
      const int dr = note.datum.RegNo();
      const int dnr = MipsHardRegNregs(dr, note.datum.mode, gp64, fp64);
      for (int w = 0; w < dnr && dr + w < kMipsFirstPseudoRegister; ++w) out.SetBit(dr + w);
    }
  }
  return out;
}

int CountSpanHardRegReads(const RtlExpr& root, HardRegSet words, bool gp64, bool fp64) {
  int count = 0;
  auto walk_read = [&](const auto& self, const RtlExpr& e) -> void {
    const RtlExpr* reg =
        e.IsReg() ? &e
                  : ((e.op == RtlOp::kSubreg && !e.children.empty() && e.children[0].IsReg())
                         ? &e.children[0]
                         : nullptr);
    if (reg != nullptr) {
      if (reg->IsHardReg() && !reg->IsArgPointerReg()) {
        const int nr = reg->RegNo();
        const int nw = MipsHardRegNregs(nr, reg->mode, gp64, fp64);
        for (int w = 0; w < nw; ++w) {
          if (words.TestBit(nr + w)) {
            ++count;
            break;
          }
        }
      }
      return;
    }
    for (const RtlExpr& ch : e.children) self(self, ch);
  };
  auto walk_stmt = [&](const auto& self, const RtlExpr& stmt) -> void {
    if (stmt.IsSet() && stmt.children.size() == 2) {
      const RtlExpr* dst = &stmt.SetDest();
      while (dst->op == RtlOp::kSubreg || dst->op == RtlOp::kStrictLowPart ||
             dst->op == RtlOp::kZeroExtract || dst->op == RtlOp::kSignExtract) {
        if ((dst->op == RtlOp::kZeroExtract || dst->op == RtlOp::kSignExtract) &&
            dst->children.size() >= 3) {
          walk_read(walk_read, dst->children[1]);
          walk_read(walk_read, dst->children[2]);
        }
        if (dst->children.empty()) break;
        dst = &dst->children[0];
      }
      if (dst->IsMem() && !dst->children.empty()) walk_read(walk_read, dst->children[0]);
      walk_read(walk_read, stmt.SetSrc());
    } else if (stmt.IsParallel()) {
      for (const RtlExpr& ch : stmt.children) self(self, ch);
    } else if (stmt.op != RtlOp::kClobber) {
      walk_read(walk_read, stmt);
    }
  };
  walk_stmt(walk_stmt, root);
  return count;
}

bool IsSpanNonMovableInsn(const ParsedBlockInsn& insn) {
  const RtlExpr& p = insn.parsed.pattern;
  const RtlOp op = p.op;
  if (insn.has_side_effects || op == RtlOp::kCodeLabel || op == RtlOp::kBarrier ||
      op == RtlOp::kAddrVec || op == RtlOp::kAddrDiffVec || op == RtlOp::kNote ||
      op == RtlOp::kUse || op == RtlOp::kClobber || op == RtlOp::kSequence ||
      op == RtlOp::kAsmOperands || op == RtlOp::kAsmInput || op == RtlOp::kUnspecVolatile ||
      IsCallExpr(p) || IsJumpOrReturnExpr(p)) {
    return true;
  }
  return std::any_of(
      insn.parsed.reg_notes.begin(), insn.parsed.reg_notes.end(), [](const RtlRegNote& note) {
        return note.kind == RtlMachineMode::kRegLibcall || note.kind == RtlMachineMode::kRegRetval;
      });
}

bool IsAllocatableGprForSpan(int r, bool fp_needed) {
  return (r >= 2 && r <= 25) || (r == kMipsFpRegno && !fp_needed);
}

bool IsProvenSpillMemExprForSpan(const RtlExpr& e, int exp_base,
                                 const absl::btree_set<int64_t>& offsets, bool gp64) {
  if ((e.op == RtlOp::kZeroExtend || e.op == RtlOp::kSignExtend) && e.children.size() == 1) {
    return IsProvenSpillMemExprForSpan(e.children[0], exp_base, offsets, gp64);
  }
  int mb = -1;
  int64_t mo = 0, ms = 0;
  return ExtractStackBaseDispMem(e, &mb, &mo, &ms) && mb == exp_base &&
         ResolveProvenBigEndianSpillOffset(mo, ms, offsets, gp64).has_value();
}

bool IsProvenSpillMemOpForSpan(const ParsedBlockInsn& insn, int exp_base,
                               const absl::btree_set<int64_t>& offsets, bool gp64) {
  const RtlExpr& p = insn.parsed.pattern;
  return !offsets.empty() && p.IsSet() && p.children.size() == 2 &&
         ((p.SetDest().IsHardReg() &&
           IsProvenSpillMemExprForSpan(p.SetSrc(), exp_base, offsets, gp64)) ||
          (IsProvenSpillMemExprForSpan(p.SetDest(), exp_base, offsets, gp64) &&
           p.SetSrc().IsHardReg()));
}

bool IsMdOutputReloadForSpan(const ParsedBlockInsn& insn, bool fp_needed, bool gp64) {
  const RtlExpr& p = insn.parsed.pattern;
  if (!p.IsSet() || p.children.size() != 2 || !p.SetDest().IsHardReg() ||
      p.SetDest().IsArgPointerReg() || p.SetDest().flags.integrated || !p.SetSrc().IsHardReg() ||
      p.SetDest().mode != p.SetSrc().mode ||
      (p.SetDest().mode != RtlMachineMode::kSi && p.SetDest().mode != RtlMachineMode::kDi)) {
    return false;
  }
  const int dst_r = p.SetDest().RegNo();
  const int src_r = p.SetSrc().RegNo();
  return IsAllocatableGprForSpan(dst_r, fp_needed) &&
         (src_r == kMipsHiRegno || src_r == kMipsLoRegno) && !HasRegDeadNoteFor(insn, src_r) &&
         (gp64 || p.SetDest().mode != RtlMachineMode::kDi ||
          ((dst_r & 1) == 0 && src_r == kMipsHiRegno));
}

// Collects single-block, non-call-crossing, single-def / single-use spans in
// `insns[body_start..n)`, covering:
// - non-MD `local_alloc` spans (`local-alloc.c:1598-1623, 2158-2182`),
// - `hi`/`lo` (`CLASS_LIKELY_SPILLED_P`, `local-alloc.c:470-478`) `global_alloc`
//   spans (`global.c:586-608, 951-988`), and
// - single-block, single-def, single-use spilled spans to proven stack slots
//   (`reload1.c:3628-3712, 5641-6423`) with zero overlap in any other block.
std::vector<DyingUseHardSpan> CollectBlockSingleDefSingleUseSpans(
    const std::vector<ParsedBlockInsn>& insns, size_t body_start, int exp_base, bool fp_needed,
    bool gp64, bool fp64, const sched_model::MachineModel& mm,
    const absl::btree_set<int64_t>& effective_spill_offsets,
    const std::vector<std::pair<int64_t, int64_t>>& other_block_stack_ranges,
    const std::vector<HardRegSet>& read_m, const std::vector<HardRegSet>& write_m,
    const std::vector<HardRegSet>& live_after, const std::vector<bool>& counts) {
  const size_t n = insns.size();
  std::vector<std::vector<std::pair<int64_t, int64_t>>> insn_stack_ranges(n);
  bool block_has_asm = false;
  for (size_t i = 0; i < n; ++i) {
    const RtlOp op = insns[i].parsed.pattern.op;
    if (op == RtlOp::kAsmOperands || op == RtlOp::kAsmInput) block_has_asm = true;
    CollectStackBaseAllMemRanges(insns[i].parsed, exp_base, &insn_stack_ranges[i]);
  }
  auto overlaps_ranges = [](const std::vector<std::pair<int64_t, int64_t>>& ranges, int64_t lo,
                            int64_t hi) {
    for (const auto& [r_lo, r_hi] : ranges) {
      if (lo < r_hi && r_lo < hi) return true;
    }
    return false;
  };
  auto has_exact_dead_stack_mem = [&](const RtlPatternAndNotes& pn, int64_t mo, int64_t ms) {
    for (const RtlRegNote& note : pn.reg_notes) {
      int nb = -1;
      int64_t no = 0, ns = 0;
      if (note.kind == RtlMachineMode::kRegDead &&
          ExtractStackBaseDispMem(note.datum, &nb, &no, &ns) && nb == exp_base && no == mo &&
          ns == ms) {
        return true;
      }
    }
    return false;
  };
  auto build_bank_words = [&](int r, int nregs, bool is_fpr, HardRegSet* out) {
    *out = {};
    for (int w = 0; w < nregs; ++w) {
      const int rw = r + w;
      if (!(is_fpr ? (rw >= kMipsFirstFpr && rw <= kMipsLastFpr)
                   : IsAllocatableGprForSpan(rw, fp_needed))) {
        return false;
      }
      out->SetBit(rw);
    }
    return true;
  };
  auto try_match_spilled_span = [&](size_t pre_def_idx, size_t def_idx, size_t st_idx, int r,
                                    bool is_fpr, bool is_md_origin, int md_src_reg, int nregs,
                                    int64_t mode_bytes, HardRegSet words,
                                    std::vector<DyingUseHardSpan>* out_spans) {
    if (block_has_asm || HardRegSetsOverlap(live_after[st_idx], words)) return;
    const RtlExpr& stp = insns[st_idx].parsed.pattern;
    if (!stp.IsSet() || stp.children.size() != 2 || !stp.SetSrc().IsHardReg() ||
        stp.SetSrc().RegNo() != r || StackSlotModeByteSize(stp.SetSrc().mode) != mode_bytes) {
      return;
    }
    int mb = -1;
    int64_t mo = 0, ms = 0;
    if (!ExtractStackBaseDispMem(stp.SetDest(), &mb, &mo, &ms) || mb != exp_base ||
        ms != mode_bytes ||
        !ResolveProvenBigEndianSpillOffset(mo, ms, effective_spill_offsets, gp64).has_value()) {
      return;
    }
    const int64_t hi = mo + ms;
    if (overlaps_ranges(other_block_stack_ranges, mo, hi)) return;
    std::vector<size_t> touching;
    for (size_t i = 0; i < n; ++i) {
      if (overlaps_ranges(insn_stack_ranges[i], mo, hi)) touching.push_back(i);
    }
    if (touching.size() < 2 || touching[0] != st_idx) return;
    size_t use_idx = n;
    std::optional<size_t> reload_ld_idx;
    HardRegSet reload_ld_words;
    if (touching.size() == 2) {
      const size_t cand_u = touching[1];
      if (!has_exact_dead_stack_mem(insns[cand_u].parsed, mo, ms) ||
          IsSpanNonMovableInsn(insns[cand_u]) ||
          IsProvenSpillMemOpForSpan(insns[cand_u], exp_base, effective_spill_offsets, gp64)) {
        return;
      }
      std::vector<std::pair<int64_t, int64_t>> u_reads, u_writes;
      CollectStackBaseReadMemRanges(insns[cand_u].parsed.pattern, exp_base, &u_reads, &u_writes);
      if (overlaps_ranges(u_writes, mo, hi)) return;
      int exact_reads = 0;
      for (const auto& [r_lo, r_hi] : u_reads) {
        if (mo < r_hi && r_lo < hi) {
          if (r_lo != mo || r_hi != hi) return;
          ++exact_reads;
        }
      }
      if (exact_reads != 1) return;
      use_idx = cand_u;
    } else if (touching.size() == 3) {
      const size_t ld_idx = touching[1], cand_u = touching[2];
      const RtlExpr& ldp = insns[ld_idx].parsed.pattern;
      int lb = -1;
      int64_t lo_o = 0, ls = 0;
      if (IsSpanNonMovableInsn(insns[ld_idx]) || !ldp.IsSet() || ldp.children.size() != 2 ||
          !ldp.SetDest().IsHardReg() || ldp.SetDest().IsArgPointerReg() ||
          ldp.SetDest().flags.integrated || ldp.SetDest().mode != ldp.SetSrc().mode ||
          !ExtractStackBaseDispMem(ldp.SetSrc(), &lb, &lo_o, &ls) || lb != exp_base || lo_o != mo ||
          ls != ms) {
        return;
      }
      const int lr = ldp.SetDest().RegNo();
      const bool lfpr = (lr >= kMipsFirstFpr && lr <= kMipsLastFpr);
      const int lnregs = MipsHardRegNregs(lr, ldp.SetDest().mode, gp64, fp64);
      HardRegSet lwords;
      if (lfpr != is_fpr || lnregs != nregs || lnregs != mm.HardRegNRegs(lr, ldp.SetDest().mode) ||
          (lnregs > 1 && (lr & 1) != 0) || (lfpr && !fp64 && (lr & 1) != 0) ||
          !build_bank_words(lr, lnregs, lfpr, &lwords)) {
        return;
      }
      for (size_t m = ld_idx + 1; m < cand_u; ++m) {
        if (IsCallExpr(insns[m].parsed.pattern) || HardRegSetsOverlap(read_m[m], lwords) ||
            HardRegSetsOverlap(write_m[m], lwords)) {
          return;
        }
      }
      const RtlExpr& upat = insns[cand_u].parsed.pattern;
      const bool plain_move = upat.IsSet() && upat.children.size() == 2 &&
                              upat.SetDest().IsHardReg() && upat.SetSrc().IsHardReg();
      if (IsSpanNonMovableInsn(insns[cand_u]) ||
          IsProvenSpillMemOpForSpan(insns[cand_u], exp_base, effective_spill_offsets, gp64) ||
          plain_move || !has_exact_dead_stack_mem(insns[cand_u].parsed, mo, ms) ||
          HardRegSetsOverlap(write_m[cand_u], lwords) ||
          HardRegSetsOverlap(live_after[cand_u], lwords) ||
          CountSpanHardRegReads(upat, lwords, gp64, fp64) != 1) {
        return;
      }
      reload_ld_idx = ld_idx;
      reload_ld_words = lwords;
      use_idx = cand_u;
    } else {
      return;
    }
    for (size_t m = pre_def_idx + 1; m <= use_idx; ++m) {
      if (IsCallExpr(insns[m].parsed.pattern)) return;
    }
    DyingUseHardSpan sp{-1, is_fpr,      is_md_origin,   md_src_reg, nregs,         mode_bytes,
                        mo, pre_def_idx, def_idx,        st_idx,     reload_ld_idx, use_idx,
                        {}, words,       reload_ld_words};
    out_spans->push_back(sp);
  };

  std::vector<DyingUseHardSpan> spans;
  for (size_t def_idx = body_start; def_idx + 1 < n; ++def_idx) {
    if (IsSpanNonMovableInsn(insns[def_idx]) ||
        IsProvenSpillMemOpForSpan(insns[def_idx], exp_base, effective_spill_offsets, gp64)) {
      continue;
    }
    const bool is_md_reload = IsMdOutputReloadForSpan(insns[def_idx], fp_needed, gp64);
    size_t pre_def_idx = def_idx;
    int md_src_reg = -1;
    if (is_md_reload) {
      const RtlExpr& rp = insns[def_idx].parsed.pattern;
      md_src_reg = rp.SetSrc().RegNo();
      const RtlMachineMode md_mode = rp.SetSrc().mode;
      HardRegSet md_words;
      for (int w = 0, md_nr = MipsHardRegNregs(md_src_reg, md_mode, gp64, fp64);
           w < md_nr && md_src_reg + w < kMipsFirstPseudoRegister; ++w) {
        md_words.SetBit(md_src_reg + w);
      }
      bool found_prod = false;
      for (size_t rev = def_idx; rev > body_start; --rev) {
        const size_t p = rev - 1;
        if (IsCallExpr(insns[p].parsed.pattern) || IsJumpOrReturnExpr(insns[p].parsed.pattern)) {
          break;
        }
        if (!HardRegSetsOverlap(write_m[p], md_words)) continue;
        if (counts[p] && !IsSpanNonMovableInsn(insns[p]) &&
            InsnSetsHardRegWithMode(insns[p].parsed.pattern, md_src_reg, md_mode)) {
          pre_def_idx = p;
          found_prod = true;
        }
        break;
      }
      if (!found_prod) continue;
    }
    const RtlExpr& dpat = insns[def_idx].parsed.pattern;
    const HardRegSet unused_m =
        ExtractHardRegNoteMask(insns[def_idx].parsed, RtlMachineMode::kRegUnused, gp64, fp64);
    auto try_def = [&](const RtlExpr& se) {
      if (!se.IsSet() || se.children.size() != 2 || !se.SetDest().IsHardReg() ||
          se.SetDest().IsArgPointerReg() || se.SetDest().flags.integrated ||
          (!is_md_reload && se.SetSrc().IsHardReg())) {
        return;
      }
      const int r = se.SetDest().RegNo();
      const RtlMachineMode mode = se.SetDest().mode;
      const bool is_fpr = (r >= kMipsFirstFpr && r <= kMipsLastFpr);
      if ((!is_fpr && !IsAllocatableGprForSpan(r, fp_needed)) ||
          (is_fpr && !fp64 && (r & 1) != 0)) {
        return;
      }
      const int nregs = MipsHardRegNregs(r, mode, gp64, fp64);
      const int64_t reg_unit_sz = is_fpr ? (fp64 ? 8 : 4) : (gp64 ? 8 : 4);
      const int64_t mode_bytes = StackSlotModeByteSize(mode);
      HardRegSet words;
      if (nregs < 1 || nregs != mm.HardRegNRegs(r, mode) || (nregs > 1 && (r & 1) != 0) ||
          mode_bytes <= 0 || mode_bytes > static_cast<int64_t>(nregs) * reg_unit_sz ||
          !build_bank_words(r, nregs, is_fpr, &words) ||
          HardRegSetsOverlap(read_m[def_idx], words) || HardRegSetsOverlap(unused_m, words)) {
        return;
      }
      for (size_t k = def_idx + 1; k < n; ++k) {
        if (IsCallExpr(insns[k].parsed.pattern)) break;
        const bool reads_any = HardRegSetsOverlap(read_m[k], words);
        const bool writes_any = HardRegSetsOverlap(write_m[k], words);
        if (!reads_any && !writes_any) continue;
        if (writes_any) break;
        if (IsProvenSpillMemOpForSpan(insns[k], exp_base, effective_spill_offsets, gp64)) {
          try_match_spilled_span(pre_def_idx, def_idx, k, r, is_fpr, is_md_reload, md_src_reg,
                                 nregs, mode_bytes, words, &spans);
          break;
        }
        const RtlExpr& upat = insns[k].parsed.pattern;
        const bool plain_move = upat.IsSet() && upat.children.size() == 2 &&
                                upat.SetDest().IsHardReg() && upat.SetSrc().IsHardReg();
        HardRegSet missing = words;
        missing.AndCompl(
            ExtractHardRegNoteMask(insns[k].parsed, RtlMachineMode::kRegDead, gp64, fp64));
        if (!IsSpanNonMovableInsn(insns[k]) && !plain_move &&
            !HardRegSetsOverlap(live_after[k], words) && missing.IsEmpty() &&
            CountSpanHardRegReads(upat, words, gp64, fp64) == 1 &&
            std::none_of(
                insns.begin() + static_cast<ptrdiff_t>(pre_def_idx + 1),
                insns.begin() + static_cast<ptrdiff_t>(def_idx),
                [](const ParsedBlockInsn& insn) { return IsCallExpr(insn.parsed.pattern); })) {
          spans.push_back(DyingUseHardSpan{r,
                                           is_fpr,
                                           is_md_reload,
                                           md_src_reg,
                                           nregs,
                                           mode_bytes,
                                           -1,
                                           pre_def_idx,
                                           def_idx,
                                           std::nullopt,
                                           std::nullopt,
                                           k,
                                           words,
                                           {},
                                           {}});
        }
        break;
      }
    };
    if (dpat.IsSet()) {
      try_def(dpat);
    } else if (dpat.IsParallel()) {
      for (const RtlExpr& ch : dpat.children) try_def(ch);
    }
  }
  return spans;
}

// Mirrors `local-alloc.c:470-478, 1598-1623, 2158-2182` (`local_alloc`,
// `qty_compare_1`, `find_free_reg`), `global.c:586-608, 951-988`
// (`allocno_compare`, `find_reg`), `sched.c:2385-2429, 3144-3356`
// (`rank_for_schedule`, `schedule_block`), and `reload1.c:3628-3712, 5641-6423`
// (`order_regs_for_reload`, `emit_reload_insns`): when two strictly
// overlapping, single-block, non-call-crossing, single-def / single-use spans
// `A` and `B` in the same allocator bucket (`local_alloc` non-MD or
// `global_alloc` `CLASS_LIKELY_SPILLED_P` `hi`/`lo`) have `B` allocated to
// hard reg `B.r` (`B.r` free across `A` outside `B`) and `A` either allocated
// to a higher hard reg `A.r > B.r` or spilled to a single-block stack slot
// with no earlier free same-bank reg `< B.r` across `A`, and `sched2` hoisted
// `A.use` so `pre_span(A) < pre_span(B)` (or equal with `A.def < B.def`), sink
// `A`'s forward dependence cone (`cone.size() <= 4`) until `new_pre_span(A) >
// new_pre_span(B)` (or equal with `A.def > B.def`) whenever verified against
// exact `kSched2` replay and `kSched1` achievability.
template <typename VerifyFn>
bool RestoreHoistedDyingUseSpanOrder(
    const RtlControlFlowGraph& live_cfg, size_t b, bool gp64, bool fp64,
    const PostReloadFrameSlotClassification& slots,
    const std::vector<std::vector<ParsedBlockInsn>>& all_parsed_blocks,
    const std::vector<bool>& block_parse_ok, const sched_model::RegFacts& facts_s2,
    const sched_model::MachineModel& mm, const VerifyFn& verify_cand,
    std::vector<ParsedBlockInsn>* insns_ptr) {
  auto& insns = *insns_ptr;
  const size_t n = insns.size();
  if (n < 4) return false;
  const bool fp_needed = live_cfg.sideband.frame_pointer_needed;
  const int exp_base = fp_needed ? kMipsFpRegno : kMipsSpRegno;
  const size_t body_start =
      (b == 0) ? ScanB0PrologueGprSaves(live_cfg, b, insns, slots.proven_reload_spill_offsets, gp64,
                                        fp64)
                     .body_start
               : 0;
  auto set_to_mask = [](const auto& regs) {
    HardRegSet s;
    for (int r : regs) {
      if (r >= 0 && r < kMipsFirstPseudoRegister) s.SetBit(r);
    }
    return s;
  };
  auto is_alloc_gpr = [&](int r) {
    return (r >= 2 && r <= 25) || (r == kMipsFpRegno && !fp_needed);
  };
  absl::btree_set<int64_t> effective_spill_offsets = slots.proven_reload_spill_offsets;
  for (const ParsedBlockInsn& insn : insns) {
    for (const RtlRegNote& note : insn.parsed.reg_notes) {
      int mb = -1;
      int64_t mo = 0, ms = 0;
      if (note.kind == RtlMachineMode::kRegDead &&
          ExtractStackBaseDispMem(note.datum, &mb, &mo, &ms) && mb == exp_base) {
        effective_spill_offsets.insert(mo);
      }
    }
  }
  std::vector<std::pair<int64_t, int64_t>> other_block_stack_ranges;
  for (size_t ob = 0; ob < all_parsed_blocks.size(); ++ob) {
    if (ob == b) continue;
    if (ob < block_parse_ok.size() && block_parse_ok[ob]) {
      for (const ParsedBlockInsn& oi : all_parsed_blocks[ob]) {
        CollectStackBaseAllMemRanges(oi.parsed, exp_base, &other_block_stack_ranges);
      }
    } else {
      other_block_stack_ranges.emplace_back(std::numeric_limits<int64_t>::min(),
                                            std::numeric_limits<int64_t>::max());
      break;
    }
  }
  auto is_cross_bank_fp_reload = [&](const ParsedBlockInsn& insn) -> bool {
    const RtlExpr& p = insn.parsed.pattern;
    if (!p.IsSet() || p.children.size() != 2 || !p.SetDest().IsHardReg() ||
        p.SetDest().IsArgPointerReg() || p.SetDest().flags.integrated || !p.SetSrc().IsHardReg() ||
        p.SetSrc().IsArgPointerReg() || p.SetDest().mode != p.SetSrc().mode ||
        (p.SetDest().mode != RtlMachineMode::kSf && p.SetDest().mode != RtlMachineMode::kDf)) {
      return false;
    }
    const int dr = p.SetDest().RegNo();
    const int sr = p.SetSrc().RegNo();
    const bool dfp = (dr >= kMipsFirstFpr && dr <= kMipsLastFpr);
    const bool sfp = (sr >= kMipsFirstFpr && sr <= kMipsLastFpr);
    return (dfp && IsAllocatableGprForSpan(sr, fp_needed)) ||
           (IsAllocatableGprForSpan(dr, fp_needed) && sfp);
  };
  auto counts_in_pre_reload = [&](const ParsedBlockInsn& insn) -> bool {
    const RtlOp op = insn.parsed.pattern.op;
    return op != RtlOp::kNote && op != RtlOp::kCodeLabel && op != RtlOp::kBarrier &&
           op != RtlOp::kAddrVec && op != RtlOp::kAddrDiffVec &&
           !IsProvenSpillMemOpForSpan(insn, exp_base, effective_spill_offsets, gp64) &&
           !IsMdOutputReloadForSpan(insn, fp_needed, gp64) && !is_cross_bank_fp_reload(insn);
  };

  HardRegSet live_out_set;
  for (size_t succ : live_cfg.rpo_blocks[b].successors) {
    auto it = live_cfg.sideband.basic_block_live_at_start.find(succ);
    if (it != live_cfg.sideband.basic_block_live_at_start.end()) {
      live_out_set.Ior(set_to_mask(it->second));
    }
  }

  std::vector<size_t> orig_ids(n);
  for (size_t i = 0; i < n; ++i) orig_ids[i] = i;
  absl::btree_set<std::vector<size_t>> seen_perms = {orig_ids};

  bool any_changed = false;
  for (int iter = 0; iter < 8; ++iter) {
    std::vector<HardRegSet> read_m(n), write_m(n), live_after(n), live_before(n);
    std::vector<bool> counts(n, false);
    std::vector<size_t> pre_pos(n + 1, 0);
    for (size_t i = 0; i < n; ++i) {
      read_m[i] = set_to_mask(insns[i].read_regs);
      write_m[i] = set_to_mask(insns[i].write_regs);
      counts[i] = counts_in_pre_reload(insns[i]);
      pre_pos[i + 1] = pre_pos[i] + (counts[i] ? 1 : 0);
    }
    HardRegSet live = live_out_set;
    for (size_t rev = n; rev > 0; --rev) {
      const size_t i = rev - 1;
      live_after[i] = live;
      const bool is_call = IsCallExpr(insns[i].parsed.pattern);
      if (is_call) {
        for (int r = 0; r < kMipsFirstPseudoRegister; ++r) {
          if (mm.CallUsed(r) && (is_alloc_gpr(r) || (r >= kMipsFirstFpr && r <= kMipsLastFpr))) {
            live.ClearBit(r);
          }
        }
      }
      live.AndCompl(write_m[i]);
      live.Ior(read_m[i]);
      if (is_call) {
        for (int r = 0; r < kMipsFirstPseudoRegister; ++r) {
          if (CallInsnReadsArgReg(insns[i], r, gp64, fp64)) live.SetBit(r);
        }
      }
      live_before[i] = live;
    }

    HardRegSet block_spill_regs;
    if (body_start < n) {
      HardRegSet boundary_live = live_before[body_start];
      boundary_live.Ior(live_out_set);
      for (size_t i = body_start; i < n; ++i) {
        if (!IsProvenSpillMemOpForSpan(insns[i], exp_base, effective_spill_offsets, gp64)) continue;
        const RtlExpr& sp = insns[i].parsed.pattern;
        const RtlExpr& rop = sp.SetDest().IsHardReg() ? sp.SetDest() : sp.SetSrc();
        if (rop.IsArgPointerReg() || rop.flags.integrated) continue;
        HardRegSet rw;
        for (int w = 0, nr = MipsHardRegNregs(rop.RegNo(), rop.mode, gp64, fp64);
             w < nr && rop.RegNo() + w < kMipsFirstPseudoRegister; ++w) {
          rw.SetBit(rop.RegNo() + w);
        }
        if (!HardRegSetsOverlap(rw, boundary_live)) block_spill_regs.Ior(rw);
      }
    }

    const std::vector<DyingUseHardSpan> spans = CollectBlockSingleDefSingleUseSpans(
        insns, body_start, exp_base, fp_needed, gp64, fp64, mm, effective_spill_offsets,
        other_block_stack_ranges, read_m, write_m, live_after, counts);

    auto b_free_outside = [&](const DyingUseHardSpan& a, const DyingUseHardSpan& bs) {
      if (a.pre_def_idx < bs.pre_def_idx) {
        if (HardRegSetsOverlap(write_m[a.pre_def_idx], bs.words) ||
            HardRegSetsOverlap(live_after[a.pre_def_idx], bs.words)) {
          return false;
        }
        for (size_t m = a.pre_def_idx + 1; m < bs.pre_def_idx; ++m) {
          if (HardRegSetsOverlap(read_m[m], bs.words) || HardRegSetsOverlap(write_m[m], bs.words) ||
              HardRegSetsOverlap(live_after[m], bs.words)) {
            return false;
          }
        }
      }
      if (a.use_idx > bs.use_idx) {
        for (size_t m = bs.use_idx + 1; m < a.use_idx; ++m) {
          if (HardRegSetsOverlap(read_m[m], bs.words) || HardRegSetsOverlap(write_m[m], bs.words) ||
              HardRegSetsOverlap(live_before[m], bs.words)) {
            return false;
          }
        }
        if (HardRegSetsOverlap(read_m[a.use_idx], bs.words) ||
            HardRegSetsOverlap(live_before[a.use_idx], bs.words)) {
          return false;
        }
      }
      return true;
    };
    auto no_earlier_free_reg_across = [&](const DyingUseHardSpan& a, int limit_r) {
      HardRegSet spill_mask = block_spill_regs;
      HardRegSet own_words = a.spill_st_words;
      own_words.Ior(a.reload_ld_words);
      for (int rw = 0; rw < kMipsFirstPseudoRegister; ++rw) {
        if (!own_words.TestBit(rw) || spill_mask.TestBit(rw)) continue;
        bool ok = true;
        for (size_t m = a.pre_def_idx; m <= a.use_idx && ok; ++m) {
          if (a.spill_st_idx && a.spill_st_words.TestBit(rw) && m >= a.def_idx &&
              m <= *a.spill_st_idx) {
            ok = !((m == a.def_idx && m > a.pre_def_idx && live_before[m].TestBit(rw)) ||
                   (m != a.def_idx && write_m[m].TestBit(rw)) ||
                   (m != *a.spill_st_idx && read_m[m].TestBit(rw)) ||
                   (m == *a.spill_st_idx && m < a.use_idx && live_after[m].TestBit(rw)));
          } else if (a.reload_ld_idx && a.reload_ld_words.TestBit(rw) && m >= *a.reload_ld_idx) {
            ok = !((m == *a.reload_ld_idx && live_before[m].TestBit(rw)) ||
                   (m != *a.reload_ld_idx && write_m[m].TestBit(rw)) ||
                   (m != a.use_idx && read_m[m].TestBit(rw)));
          } else {
            ok = !((m != a.pre_def_idx && read_m[m].TestBit(rw)) ||
                   (m != a.use_idx && write_m[m].TestBit(rw)) ||
                   (m == a.use_idx ? live_before[m].TestBit(rw) : live_after[m].TestBit(rw)));
          }
        }
        if (ok) spill_mask.SetBit(rw);
      }
      const int lo_r = a.is_fpr ? kMipsFirstFpr : 2;
      const int step = (a.is_fpr && !fp64) ? 2 : (a.nregs > 1 ? 2 : 1);
      for (int cr = lo_r; cr < limit_r; cr += step) {
        HardRegSet cw;
        bool valid_cand = true;
        for (int w = 0; w < a.nregs; ++w) {
          const int rw = cr + w;
          if (!(a.is_fpr ? (rw >= kMipsFirstFpr && rw <= kMipsLastFpr) : is_alloc_gpr(rw))) {
            valid_cand = false;
            break;
          }
          cw.SetBit(rw);
        }
        if (!valid_cand) continue;
        HardRegSet rem = cw;
        rem.AndCompl(spill_mask);
        if (rem.IsEmpty()) return false;
        bool free_across = !HardRegSetsOverlap(write_m[a.pre_def_idx], rem) &&
                           !HardRegSetsOverlap(live_after[a.pre_def_idx], rem) &&
                           !HardRegSetsOverlap(read_m[a.use_idx], rem) &&
                           !HardRegSetsOverlap(live_before[a.use_idx], rem);
        for (size_t m = a.pre_def_idx + 1; m < a.use_idx && free_across; ++m) {
          if (HardRegSetsOverlap(read_m[m], rem) || HardRegSetsOverlap(write_m[m], rem) ||
              HardRegSetsOverlap(live_after[m], rem)) {
            free_across = false;
          }
        }
        if (free_across) return false;
      }
      return true;
    };

    std::optional<std::vector<std::vector<bool>>> has_dep_opt;
    bool applied = false;
    for (size_t ai = 0; ai < spans.size() && !applied; ++ai) {
      const DyingUseHardSpan& a = spans[ai];
      const size_t span_a = pre_pos[a.use_idx] - pre_pos[a.pre_def_idx];
      std::vector<size_t> inv_bs;
      for (size_t bi = 0; bi < spans.size(); ++bi) {
        const DyingUseHardSpan& bs = spans[bi];
        if (bi == ai || bs.r < 0 || a.is_fpr != bs.is_fpr || a.is_md_origin != bs.is_md_origin ||
            a.md_src_reg != bs.md_src_reg || a.nregs != bs.nregs || a.mode_bytes != bs.mode_bytes ||
            (a.r >= 0 && a.r <= bs.r) || a.use_idx == bs.use_idx || a.pre_def_idx >= bs.use_idx ||
            bs.pre_def_idx >= a.use_idx || HardRegSetsOverlap(a.words, bs.words)) {
          continue;
        }
        const size_t span_b = pre_pos[bs.use_idx] - pre_pos[bs.pre_def_idx];
        if (span_a > span_b || (span_a == span_b && a.pre_def_idx >= bs.pre_def_idx)) continue;
        if (!b_free_outside(a, bs)) continue;
        if (a.r < 0 && !no_earlier_free_reg_across(a, bs.r)) continue;
        inv_bs.push_back(bi);
      }
      if (inv_bs.empty()) continue;
      std::sort(inv_bs.begin(), inv_bs.end(), [&](size_t x, size_t y) {
        const size_t sx = pre_pos[spans[x].use_idx] - pre_pos[spans[x].pre_def_idx];
        const size_t sy = pre_pos[spans[y].use_idx] - pre_pos[spans[y].pre_def_idx];
        if (sx != sy) return sx > sy;
        if (spans[x].pre_def_idx != spans[y].pre_def_idx) {
          return spans[x].pre_def_idx < spans[y].pre_def_idx;
        }
        return spans[x].r < spans[y].r;
      });
      if (!has_dep_opt.has_value()) has_dep_opt = BuildSched2HazardMatrix(insns, facts_s2, mm);
      const auto& has_dep = *has_dep_opt;

      for (size_t bi : inv_bs) {
        const DyingUseHardSpan& bs = spans[bi];
        const size_t span_b = pre_pos[bs.use_idx] - pre_pos[bs.pre_def_idx];
        std::vector<size_t> cone = {a.use_idx};
        std::vector<size_t> skipped;
        HardRegSet cone_reads = read_m[a.use_idx];
        HardRegSet cone_deads =
            ExtractHardRegNoteMask(insns[a.use_idx].parsed, RtlMachineMode::kRegDead, gp64, fp64);
        std::vector<std::pair<int64_t, int64_t>> cone_stack_reads;
        CollectStackBaseReadMemRanges(insns[a.use_idx].parsed.pattern, exp_base, &cone_stack_reads);
        size_t skipped_pre = 0;
        size_t cone_pre_before_b = (bs.use_idx > a.use_idx && counts[a.use_idx]) ? 1 : 0;

        for (size_t k = a.use_idx + 1; k < n; ++k) {
          if (IsSpanNonMovableInsn(insns[k])) break;
          const bool dep =
              std::any_of(cone.begin(), cone.end(), [&](size_t c) { return has_dep[c][k]; });
          const HardRegSet k_deads =
              ExtractHardRegNoteMask(insns[k].parsed, RtlMachineMode::kRegDead, gp64, fp64);
          bool kills_stack_mem_read = false;
          if (!cone_stack_reads.empty()) {
            for (const RtlRegNote& note : insns[k].parsed.reg_notes) {
              int mb = -1;
              int64_t mo = 0, ms = 0;
              if (note.kind == RtlMachineMode::kRegDead &&
                  ExtractStackBaseDispMem(note.datum, &mb, &mo, &ms) && mb == exp_base && ms > 0) {
                for (const auto& [c_lo, c_hi] : cone_stack_reads) {
                  if (mo < c_hi && c_lo < mo + ms) {
                    kills_stack_mem_read = true;
                    break;
                  }
                }
              }
              if (kills_stack_mem_read) break;
            }
          }
          const bool kills_read = HardRegSetsOverlap(k_deads, cone_reads) || kills_stack_mem_read;
          const bool touches_a =
              HardRegSetsOverlap(read_m[k], a.words) || HardRegSetsOverlap(write_m[k], a.words);
          if (dep || kills_read || touches_a) {
            if (k == bs.use_idx || cone.size() >= 4) break;
            cone.push_back(k);
            cone_reads.Ior(read_m[k]);
            cone_deads.Ior(k_deads);
            CollectStackBaseReadMemRanges(insns[k].parsed.pattern, exp_base, &cone_stack_reads);
            if (bs.use_idx > a.use_idx && k < bs.use_idx && counts[k]) ++cone_pre_before_b;
            continue;
          }
          bool inverts_other_dead = false;
          for (int rs = 2; rs <= kMipsLastFpr && !inverts_other_dead; ++rs) {
            if (!k_deads.TestBit(rs) || !live_after[a.use_idx].TestBit(rs)) continue;
            const bool rs_fp = (rs >= kMipsFirstFpr);
            const int lo = rs_fp ? kMipsFirstFpr : 2;
            for (int rc = lo; rc < rs; ++rc) {
              if (cone_deads.TestBit(rc) && (rs_fp || is_alloc_gpr(rc))) {
                inverts_other_dead = true;
                break;
              }
            }
          }
          if (inverts_other_dead) break;
          skipped.push_back(k);
          if (counts[k]) ++skipped_pre;
          const size_t new_span_a = span_a + skipped_pre;
          const size_t new_span_b =
              (bs.use_idx > a.use_idx && bs.use_idx <= k) ? (span_b - cone_pre_before_b) : span_b;
          const bool span_resolved =
              (a.r < 0) ? (new_span_a > new_span_b ||
                           (new_span_a == new_span_b && a.pre_def_idx > bs.pre_def_idx))
                        : (new_span_a > new_span_b);
          if (!span_resolved) {
            continue;
          }

          auto try_emit_cand = [&](bool move_ld) -> bool {
            const bool has_ld = move_ld && a.reload_ld_idx.has_value();
            const size_t ld_idx = has_ld ? *a.reload_ld_idx : 0;
            if (has_ld) {
              if (ld_idx >= a.use_idx) return false;
              for (size_t m = ld_idx + 1; m < a.use_idx; ++m) {
                if (IsSpanNonMovableInsn(insns[m]) || has_dep[ld_idx][m]) return false;
              }
              for (size_t s : skipped) {
                if (has_dep[ld_idx][s]) return false;
              }
            }
            std::vector<size_t> cand_ids;
            cand_ids.reserve(n);
            for (size_t i = 0; i < a.use_idx; ++i) {
              if (!has_ld || i != ld_idx) cand_ids.push_back(orig_ids[i]);
            }
            for (size_t s : skipped) cand_ids.push_back(orig_ids[s]);
            if (has_ld) cand_ids.push_back(orig_ids[ld_idx]);
            for (size_t c : cone) cand_ids.push_back(orig_ids[c]);
            for (size_t i = k + 1; i < n; ++i) cand_ids.push_back(orig_ids[i]);
            if (seen_perms.contains(cand_ids)) return false;

            std::vector<ParsedBlockInsn> cand;
            cand.reserve(n);
            for (size_t i = 0; i < a.use_idx; ++i) {
              if (!has_ld || i != ld_idx) cand.push_back(insns[i]);
            }
            for (size_t s : skipped) cand.push_back(insns[s]);
            if (has_ld) cand.push_back(insns[ld_idx]);
            for (size_t c : cone) cand.push_back(insns[c]);
            for (size_t i = k + 1; i < n; ++i) cand.push_back(insns[i]);
            if (!verify_cand(cand)) return false;
            insns = std::move(cand);
            orig_ids = std::move(cand_ids);
            seen_perms.insert(orig_ids);
            any_changed = true;
            applied = true;
            return true;
          };
          if ((a.reload_ld_idx.has_value() && try_emit_cand(/*move_ld=*/true)) ||
              try_emit_cand(/*move_ld=*/false)) {
            break;
          }
        }
        if (applied) break;
      }
    }
    if (!applied) break;
  }
  return any_changed;
}

void RunVerifiedRoundRobinPostPass(RtlControlFlowGraph* out,
                                   const RtlControlFlowGraph& scheduled_cfg,
                                   const CompilationProfile& profile, bool gp64, bool fp64) {
  const sched_model::MachineModel mm = sched_model::MachineModel::FromProfile(profile);
  const sched_model::RegFacts facts_s2 =
      sched_model::RegFacts::FromCfg(scheduled_cfg, profile, sched_model::Phase::kSched2);
  RtlControlFlowGraph live_cfg = *out;
  ReconstructRtlLiveness(
      &live_cfg, profile,
      {.reload_completed = true, .update_reg_notes = false, .preserve_phantom_pseudos = false});

  std::vector<std::vector<ParsedBlockInsn>> all_parsed_blocks(out->rpo_blocks.size());
  std::vector<std::vector<RtlPatternAndNotes>> all_parsed_pn(out->rpo_blocks.size());
  std::vector<bool> block_parse_ok(out->rpo_blocks.size(), false);
  for (size_t b = 0; b < out->rpo_blocks.size(); ++b) {
    const RtlBasicBlock& blk = out->rpo_blocks[b];
    all_parsed_blocks[b].reserve(blk.instructions.size());
    all_parsed_pn[b].reserve(blk.instructions.size());
    bool ok = true;
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      auto parsed = ParsePatternAndNotes(blk.instructions[i]);
      if (!parsed.ok()) {
        ok = false;
        break;
      }
      std::optional<RtlInsn> orig_insn =
          (i < blk.rtl_insns.size()) ? std::optional<RtlInsn>(blk.rtl_insns[i]) : std::nullopt;
      if (orig_insn.has_value() && orig_insn->has_explicit_call_fusage &&
          !parsed->has_explicit_call_fusage) {
        parsed->has_explicit_call_fusage = true;
        parsed->call_fusage = orig_insn->call_fusage;
      }
      all_parsed_pn[b].push_back(*parsed);
      all_parsed_blocks[b].push_back(
          BuildParsedBlockInsn(std::move(*parsed), gp64, fp64, orig_insn));
    }
    block_parse_ok[b] = ok;
  }
  const PostReloadFrameSlotClassification frame_slots =
      ClassifyPostReloadFrameSlots(*out, all_parsed_pn, gp64, fp64);
  const int min_gpr_spill_reg =
      FindMinProvenGprReloadSpillReg(all_parsed_blocks, frame_slots.proven_reload_spill_offsets);

  absl::btree_set<int> ever_used_fprs;
  std::optional<sched_model::CfgSched1Context> rr_cfg_ctx;
  for (size_t b = 0; b < out->rpo_blocks.size(); ++b) {
    if (!block_parse_ok[b]) {
      continue;
    }
    RtlBasicBlock& blk = out->rpo_blocks[b];
    auto& parsed_insns = all_parsed_blocks[b];
    const sched_model::ParsedSchedRegion tgt_reg = sched_model::ParseBlockForSchedModel(
        scheduled_cfg.rpo_blocks[b], b, sched_model::Phase::kSched2);
    if (!tgt_reg.valid) {
      continue;
    }
    absl::btree_set<int> live_end;
    for (size_t succ : live_cfg.rpo_blocks[b].successors) {
      auto it = live_cfg.sideband.basic_block_live_at_start.find(succ);
      if (it != live_cfg.sideband.basic_block_live_at_start.end()) {
        live_end.insert(it->second.begin(), it->second.end());
      }
    }
    auto build_and_verify_s2 = [&](const std::vector<ParsedBlockInsn>& cand_insns,
                                   RtlBasicBlock* out_cand_blk) -> bool {
      RtlBasicBlock cand_blk = blk;
      cand_blk.instructions.clear();
      cand_blk.rtl_insns.clear();
      cand_blk.instructions.reserve(cand_insns.size());
      cand_blk.rtl_insns.reserve(cand_insns.size());
      for (const ParsedBlockInsn& pi : cand_insns) {
        cand_blk.instructions.push_back(FormatGccPrintRtlPatternAndNotes(
            pi.parsed.pattern, pi.parsed.reg_notes, pi.parsed.bracketed_notes,
            /*call_fusage=*/{}));
        if (pi.orig_rtl_insn.has_value()) {
          cand_blk.rtl_insns.push_back(*pi.orig_rtl_insn);
        }
      }
      if (cand_blk.rtl_insns.size() != cand_blk.instructions.size()) {
        cand_blk.SyncRtlInsnsFromInstructions();
      }
      const sched_model::ParsedSchedRegion cand_reg =
          sched_model::ParseBlockForSchedModel(cand_blk, b, sched_model::Phase::kSched2);
      if (!cand_reg.valid || cand_reg.sched_block.size() != tgt_reg.sched_block.size()) {
        return false;
      }
      const sched_model::DepGraph g_s2 =
          sched_model::Analyze(cand_reg.sched_block, facts_s2, mm, sched_model::Phase::kSched2);
      const sched_model::ScheduleResult sr = sched_model::Schedule(
          cand_reg.sched_block, g_s2, facts_s2, mm, sched_model::Phase::kSched2, live_end);
      if (sr.order.size() != tgt_reg.sched_block.size()) {
        return false;
      }
      for (size_t pos = 0; pos < sr.order.size(); ++pos) {
        const auto& a = cand_reg.sched_block[static_cast<size_t>(sr.order[pos])].pn.pattern;
        const auto& t = tgt_reg.sched_block[pos].pn.pattern;
        if (a.ToSexprString() != t.ToSexprString()) {
          return false;
        }
      }
      if (out_cand_blk != nullptr) {
        *out_cand_blk = std::move(cand_blk);
      }
      return true;
    };

    absl::btree_set<int> use_pinned_regs;
    for (const ParsedBlockInsn& insn : parsed_insns) {
      if (insn.parsed.pattern.op == RtlOp::kUse && insn.parsed.pattern.children.size() == 1 &&
          insn.parsed.pattern.children[0].IsHardReg()) {
        InsertRegSpan(insn.parsed.pattern.children[0].RegNo(), insn.parsed.pattern.children[0].mode,
                      gp64, fp64, &use_pinned_regs);
      }
    }
    const RtlBasicBlock orig_blk = blk;
    bool block_modified = false;
    if (min_gpr_spill_reg >= 2) {
      std::vector<ParsedBlockInsn> cross_work = parsed_insns;
      if (RestoreCrossBankReloadSpillRoundRobinOrder(live_cfg, b, gp64, fp64, min_gpr_spill_reg,
                                                     frame_slots.proven_reload_spill_offsets,
                                                     use_pinned_regs, facts_s2, mm, &cross_work)) {
        RtlBasicBlock cand_blk;
        if (build_and_verify_s2(cross_work, &cand_blk)) {
          blk = std::move(cand_blk);
          parsed_insns = std::move(cross_work);
          block_modified = true;
        }
      }
    }
    std::vector<ParsedBlockInsn> work_insns = parsed_insns;
    if (RestoreRoundRobinFpReloadGroupOrder(facts_s2, mm, &ever_used_fprs, &work_insns)) {
      RtlBasicBlock cand_blk;
      if (build_and_verify_s2(work_insns, &cand_blk)) {
        blk = std::move(cand_blk);
        parsed_insns = std::move(work_insns);
        block_modified = true;
      }
    }
    for (bool is_fp_bank : {true, false}) {
      if (RestoreRoundRobinTwoRegSpillOrder(
              live_cfg, b, gp64, fp64, is_fp_bank, frame_slots.proven_reload_spill_offsets,
              facts_s2, mm,
              [&](const std::vector<ParsedBlockInsn>& cand) {
                return build_and_verify_s2(cand, nullptr);
              },
              &parsed_insns)) {
        RtlBasicBlock cand_blk;
        if (build_and_verify_s2(parsed_insns, &cand_blk)) {
          blk = std::move(cand_blk);
          block_modified = true;
        }
      }
    }
    if (RestoreAdjacentInputReloadOperandOrder(
            live_cfg, b, gp64, fp64, frame_slots.proven_reload_spill_offsets, facts_s2, mm,
            [&](const std::vector<ParsedBlockInsn>& cand) {
              return build_and_verify_s2(cand, nullptr);
            },
            &parsed_insns)) {
      RtlBasicBlock cand_blk;
      if (build_and_verify_s2(parsed_insns, &cand_blk)) {
        blk = std::move(cand_blk);
        block_modified = true;
      }
    }
    if (RestoreSunkOutputSpillLiveOverlap(
            live_cfg, b, gp64, fp64, frame_slots, facts_s2, mm,
            [&](const std::vector<ParsedBlockInsn>& cand) {
              return build_and_verify_s2(cand, nullptr);
            },
            &parsed_insns)) {
      RtlBasicBlock cand_blk;
      if (build_and_verify_s2(parsed_insns, &cand_blk)) {
        blk = std::move(cand_blk);
        block_modified = true;
      }
    }
    auto ensure_rr_cfg_ctx = [&]() {
      if (rr_cfg_ctx.has_value()) return;
      const std::vector<int> restored_b0_args =
          PredictSched2RestoredEntryArgSelfMoveRegs(*out, profile);
      rr_cfg_ctx = sched_model::ComputeCfgSched1Context(*out, live_cfg, mm, restored_b0_args);
    };
    const bool runs_sched1 = ParseCompilationProfileFlags(profile).RunsSched1();
    std::optional<bool> base_sched1_achievable;
    auto is_blk_sched1_achievable = [&](const RtlBasicBlock& check_blk) -> bool {
      ensure_rr_cfg_ctx();
      PostReloadSched2BlockVerifier v;
      if (!v.Init(check_blk, scheduled_cfg.rpo_blocks[b], b, mm, facts_s2, *rr_cfg_ctx, live_cfg,
                  /*min_n=*/1, /*min_body=*/1)) {
        return true;
      }
      absl::btree_set<int> excl;
      const sched_model::Sched1ProjectionView view = v.Project(v.base_region.sched_block, &excl);
      return view.core_insns.size() <= 1 || IsSched1ViewCommittedAchievable(view, mm);
    };
    auto verify_hoisted_dying_use = [&](const std::vector<ParsedBlockInsn>& cand) -> bool {
      RtlBasicBlock cand_blk;
      if (!build_and_verify_s2(cand, &cand_blk)) return false;
      if (!runs_sched1) return true;
      if (!base_sched1_achievable.has_value()) {
        base_sched1_achievable = is_blk_sched1_achievable(orig_blk);
      }
      return !*base_sched1_achievable || is_blk_sched1_achievable(cand_blk);
    };
    if (RestoreHoistedDyingUseSpanOrder(live_cfg, b, gp64, fp64, frame_slots, all_parsed_blocks,
                                        block_parse_ok, facts_s2, mm, verify_hoisted_dying_use,
                                        &parsed_insns)) {
      RtlBasicBlock cand_blk;
      if (build_and_verify_s2(parsed_insns, &cand_blk)) {
        blk = std::move(cand_blk);
        block_modified = true;
      }
      for (bool is_fp_bank : {true, false}) {
        if (RestoreRoundRobinTwoRegSpillOrder(live_cfg, b, gp64, fp64, is_fp_bank,
                                              frame_slots.proven_reload_spill_offsets, facts_s2, mm,
                                              verify_hoisted_dying_use, &parsed_insns)) {
          RtlBasicBlock rr_blk;
          if (build_and_verify_s2(parsed_insns, &rr_blk)) {
            blk = std::move(rr_blk);
            block_modified = true;
          }
        }
      }
    }
    if (block_modified) {
      ensure_rr_cfg_ctx();
      ReuniteSplitOutputSpillReloadsIfVerified(&blk, scheduled_cfg.rpo_blocks[b], b, mm, facts_s2,
                                               *rr_cfg_ctx, live_cfg, frame_slots);
      // Mirrors `toplev.c:3028` + `reload1.c:4748-4860` (`allocate_reload_reg`
      // via `choose_reload_regs`, round-robin `last_spill_reg`): if restoring
      // post-reload round-robin spill order vacated an earlier `sched1` delay
      // slot (e.g., a `-march=mips1` load delay slot), re-project `blk` into
      // `Im(sched1)` only when the repaired schedule remains in `Im(sched1)`
      // after reuniting split output spills and preserves every restored pair
      // inversion from `orig_blk -> blk` (never undoing round-robin or
      // sunk-output-spill order).
      if (runs_sched1 && !is_blk_sched1_achievable(blk)) {
        RtlBasicBlock repaired = blk;
        if (TrySelectSched1AchievablePreimageForBlock(&repaired, scheduled_cfg.rpo_blocks[b], b, mm,
                                                      facts_s2, *rr_cfg_ctx, live_cfg)) {
          ReuniteSplitOutputSpillReloadsIfVerified(&repaired, scheduled_cfg.rpo_blocks[b], b, mm,
                                                   facts_s2, *rr_cfg_ctx, live_cfg, frame_slots);
          auto map_positions = [](const RtlBasicBlock& ref, const RtlBasicBlock& target) {
            absl::btree_map<std::string, std::vector<size_t>> buckets;
            for (size_t i = 0; i < target.instructions.size(); ++i) {
              buckets[target.instructions[i]].push_back(i);
            }
            absl::btree_map<std::string, size_t> cursor;
            std::vector<size_t> pos(ref.instructions.size(), target.instructions.size());
            for (size_t i = 0; i < ref.instructions.size(); ++i) {
              auto it = buckets.find(ref.instructions[i]);
              if (it == buckets.end()) return std::vector<size_t>{};
              size_t& c = cursor[ref.instructions[i]];
              if (c >= it->second.size()) return std::vector<size_t>{};
              pos[i] = it->second[c++];
            }
            return pos;
          };
          const std::vector<size_t> in_orig = map_positions(blk, orig_blk);
          const std::vector<size_t> in_rep = map_positions(blk, repaired);
          bool preserves_restored_order = !in_orig.empty() && !in_rep.empty();
          for (size_t i = 0; i < in_orig.size() && preserves_restored_order; ++i) {
            for (size_t j = i + 1; j < in_orig.size(); ++j) {
              if (in_orig[i] > in_orig[j] && in_rep[i] > in_rep[j]) {
                preserves_restored_order = false;
                break;
              }
            }
          }
          if (preserves_restored_order && repaired.instructions != blk.instructions &&
              is_blk_sched1_achievable(repaired)) {
            blk = std::move(repaired);
          }
        }
      }
    }
  }
}

// Matches a prologue constant load into `regno` ending before `limit`
// (`config/mips/mips.c:5029-5034`, `save_restore_insns` `config/mips/mips.c:4662, 4773`),
// supporting both single `(set (reg regno) (const_int C))` and split `lui`+`ior`.
bool FindPrologueConstLoadBefore(const std::vector<ParsedBlockInsn>& insns,
                                 const std::vector<bool>& strip, size_t limit, int regno,
                                 int* out_val, size_t* out_idx1, std::optional<size_t>* out_idx0) {
  for (size_t rev = limit; rev > 0; --rev) {
    const size_t j = rev - 1;
    if (strip[j]) {
      continue;
    }
    const ParsedBlockInsn& cand = insns[j];
    if (HasOnlyFlowLivenessNotes(cand.parsed)) {
      int64_t imm = 0;
      if (MatchConstIntSetToReg(cand.parsed.pattern, regno, &imm) && imm > 0) {
        *out_val = static_cast<int>(imm);
        *out_idx1 = j;
        *out_idx0 = std::nullopt;
        return true;
      }
      int64_t lo = 0;
      if (MatchRegIorConstInt(cand.parsed.pattern, regno, &lo)) {
        for (size_t rev2 = j; rev2 > 0; --rev2) {
          const size_t k = rev2 - 1;
          if (strip[k]) {
            continue;
          }
          int64_t hi = 0;
          if (HasOnlyFlowLivenessNotes(insns[k].parsed) &&
              MatchConstIntSetToReg(insns[k].parsed.pattern, regno, &hi)) {
            const uint32_t hi_u32 = static_cast<uint32_t>(hi);
            const uint32_t lo_u32 = static_cast<uint32_t>(lo);
            if ((hi_u32 & 0x0000ffffu) == 0u && (lo_u32 & 0xffff0000u) == 0u) {
              const int32_t combined = static_cast<int32_t>(hi_u32 | lo_u32);
              if (combined > 0) {
                *out_val = combined;
                *out_idx1 = j;
                *out_idx0 = k;
                return true;
              }
            }
          }
          if (insns[k].read_regs.contains(regno) || insns[k].write_regs.contains(regno) ||
              IsCallExpr(insns[k].parsed.pattern) || IsJumpOrReturnExpr(insns[k].parsed.pattern)) {
            break;
          }
        }
        return false;
      }
    }
    if (cand.read_regs.contains(regno) || cand.write_regs.contains(regno) ||
        IsCallExpr(cand.parsed.pattern) || IsJumpOrReturnExpr(cand.parsed.pattern)) {
      return false;
    }
  }
  return false;
}

struct PrologueSpDecrementInfo {
  bool found = false;
  bool large_reg12_defined = false;
  size_t sp_dec_idx = 0;
  int tsize = 0;
};

// Phase 1 (`config/mips/mips.c:5022-5042`): locates `$sp` decrement (`tsize > 0`),
// supporting both small immediate frames and `> 32KB` `$12` (`MIPS_TEMP1_REGNUM`)
// frame adjustments.
PrologueSpDecrementInfo LocatePrologueSpDecrement(const std::vector<ParsedBlockInsn>& insns,
                                                  std::vector<bool>* strip) {
  const size_t n = insns.size();
  PrologueSpDecrementInfo info{.sp_dec_idx = n};
  for (size_t i = 0; i < n; ++i) {
    const RtlExpr& pat = insns[i].parsed.pattern;
    if (IsCallExpr(pat) || IsJumpOrReturnExpr(pat)) {
      break;
    }
    if (HasOnlyFlowLivenessNotes(insns[i].parsed)) {
      int sp_dec = 0;
      if (IsPrologueSpDecrement(pat, &sp_dec)) {
        if (sp_dec > 0) {
          info.found = true;
          info.sp_dec_idx = i;
          info.tsize = sp_dec;
          (*strip)[i] = true;
          break;
        }
        int reg12_val = 0;
        size_t idx1 = 0;
        std::optional<size_t> idx0;
        if (FindPrologueConstLoadBefore(insns, *strip, i, kMipsTemp1Regno, &reg12_val, &idx1,
                                        &idx0)) {
          info.found = true;
          info.large_reg12_defined = true;
          info.sp_dec_idx = i;
          info.tsize = reg12_val;
          if (idx0.has_value()) {
            (*strip)[*idx0] = true;
          }
          (*strip)[idx1] = true;
          (*strip)[i] = true;
          break;
        }
      }
    }
    if (insns[i].write_regs.contains(kMipsSpRegno)) {
      break;
    }
  }
  return info;
}

struct PrologueStructShiftInfo {
  std::array<std::optional<MipsPrologueArgSpec>, 4> arg_shift_specs;
  bool saw_any_shift = false;
};

// Phase 2 (`config/mips/mips.c:4976-4992`): locates `< 4`-byte by-value
// struct/union right-shifts (`ASHIFTRT` by `24`, `16`, or `8` on `$4..$7`)
// emitted before `$sp` adjustment (even when `tsize == 0`).
PrologueStructShiftInfo LocatePrologueStructArgShifts(const std::vector<ParsedBlockInsn>& insns,
                                                      size_t pre_sp_limit,
                                                      std::vector<bool>* strip) {
  PrologueStructShiftInfo info;
  absl::btree_set<int> pre_reads;
  absl::btree_set<int> pre_writes;
  int last_shifted_reg = kMipsFirstArgGpr - 1;
  for (size_t i = 0; i < pre_sp_limit; ++i) {
    if ((*strip)[i]) {
      continue;
    }
    const RtlExpr& pat = insns[i].parsed.pattern;
    if (IsCallExpr(pat) || pat.op == RtlOp::kReturn ||
        (pat.op == RtlOp::kSet && !pat.children.empty() && pat.children[0].op == RtlOp::kPc)) {
      break;
    }
    int shift_reg = -1;
    MipsPrologueArgSpec spec;
    if (HasOnlyFlowLivenessNotes(insns[i].parsed) &&
        MatchPrologueStructArgShift(pat, &shift_reg, &spec) && shift_reg > last_shifted_reg &&
        !pre_reads.contains(shift_reg) && !pre_writes.contains(shift_reg)) {
      info.arg_shift_specs[static_cast<size_t>(shift_reg - kMipsFirstArgGpr)] = spec;
      last_shifted_reg = shift_reg;
      info.saw_any_shift = true;
      (*strip)[i] = true;
      continue;
    }
    for (int r : insns[i].read_regs) {
      pre_reads.insert(r);
    }
    for (int r : insns[i].write_regs) {
      pre_writes.insert(r);
    }
  }
  return info;
}

struct PrologueVariadicStoreInfo {
  bool saw_variadic_stores = false;
  int variadic_start_reg = kMipsLastArgGpr + 1;
};

// Phase 3 (`config/mips/mips.c:4949, 5005-5020`): locates variadic (`...`) GP
// argument home stores (`$start_reg .. $7` to `0..12($sp)`) emitted before
// `$sp` adjustment (even when `tsize == 0`).
PrologueVariadicStoreInfo LocatePrologueVariadicArgStores(const RtlControlFlowGraph& out,
                                                          const std::vector<ParsedBlockInsn>& insns,
                                                          const PrologueSpDecrementInfo& sp_info,
                                                          std::vector<bool>* strip) {
  PrologueVariadicStoreInfo info;
  const size_t n = insns.size();
  const size_t pre_sp_limit = sp_info.found ? sp_info.sp_dec_idx : n;

  auto mode_byte_size = [](RtlMachineMode m) -> int {
    switch (m) {
      case RtlMachineMode::kQi:
        return 1;
      case RtlMachineMode::kHi:
        return 2;
      case RtlMachineMode::kDi:
      case RtlMachineMode::kDf:
        return 8;
      default:
        return 4;
    }
  };
  auto extract_sp_disp = [](const RtlExpr& addr, int* out_disp) -> bool {
    if (addr.op == RtlOp::kReg && addr.RegNo() == kMipsSpRegno) {
      *out_disp = 0;
      return true;
    }
    if (addr.op == RtlOp::kPlus && addr.children.size() == 2 &&
        addr.children[0].op == RtlOp::kReg && addr.children[0].RegNo() == kMipsSpRegno &&
        addr.children[1].op == RtlOp::kConstInt) {
      *out_disp = static_cast<int>(addr.children[1].int_val);
      return true;
    }
    return false;
  };

  std::array<std::optional<size_t>, 4> store_idx;
  absl::btree_set<int> pre_writes;
  absl::btree_set<int> accessed_sp_bytes;
  bool saw_aliasing_mem_barrier = false;
  for (size_t i = 0; i < pre_sp_limit; ++i) {
    if ((*strip)[i]) {
      continue;
    }
    const RtlExpr& pat = insns[i].parsed.pattern;
    if (IsCallExpr(pat) || IsJumpOrReturnExpr(pat) || insns[i].write_regs.contains(kMipsSpRegno)) {
      break;
    }
    int store_reg = -1;
    if (!saw_aliasing_mem_barrier && HasOnlyFlowLivenessNotes(insns[i].parsed) &&
        MatchPrologueVariadicArgStore(pat, &store_reg) && !pre_writes.contains(store_reg)) {
      const RtlMachineMode store_mode = pat.children[0].mode;
      const int word_bytes = (store_mode == RtlMachineMode::kDi) ? 8 : 4;
      const int slot_offset = (store_reg - kMipsFirstArgGpr) * word_bytes;
      bool slot_already_accessed = false;
      for (int b = 0; b < word_bytes; ++b) {
        if (accessed_sp_bytes.contains(slot_offset + b)) {
          slot_already_accessed = true;
          break;
        }
      }
      const size_t slot = static_cast<size_t>(store_reg - kMipsFirstArgGpr);
      if (!slot_already_accessed && !store_idx[slot].has_value()) {
        store_idx[slot] = i;
        for (int b = 0; b < word_bytes; ++b) {
          accessed_sp_bytes.insert(slot_offset + b);
        }
        for (int r : insns[i].write_regs) {
          pre_writes.insert(r);
        }
        continue;
      }
    }

    pat.Visit([&](const RtlExpr& node) {
      if (node.op != RtlOp::kMem || node.children.empty()) {
        return;
      }
      if (node.flags.volatil) {
        saw_aliasing_mem_barrier = true;
        return;
      }
      int disp = 0;
      if (extract_sp_disp(node.children[0], &disp)) {
        const int sz = mode_byte_size(node.mode);
        for (int b = 0; b < sz; ++b) {
          accessed_sp_bytes.insert(disp + b);
        }
      }
    });
    if (insns[i].writes_mem) {
      bool is_sp_const_store = false;
      if (pat.op == RtlOp::kSet && pat.children.size() == 2 && pat.children[0].op == RtlOp::kMem &&
          !pat.children[0].children.empty() && !pat.children[0].flags.volatil) {
        int disp = 0;
        is_sp_const_store = extract_sp_disp(pat.children[0].children[0], &disp);
      }
      if (!is_sp_const_store) {
        saw_aliasing_mem_barrier = true;
      }
    }
    for (int r : insns[i].write_regs) {
      pre_writes.insert(r);
    }
  }

  auto extract_reg_disp = [](const RtlExpr& addr, int* out_reg, int* out_disp) -> bool {
    if (addr.op == RtlOp::kReg) {
      *out_reg = addr.RegNo();
      *out_disp = 0;
      return true;
    }
    if (addr.op == RtlOp::kPlus && addr.children.size() == 2 &&
        addr.children[0].op == RtlOp::kReg && addr.children[1].op == RtlOp::kConstInt) {
      *out_reg = addr.children[0].RegNo();
      *out_disp = static_cast<int>(addr.children[1].int_val);
      return true;
    }
    return false;
  };

  bool body_has_fp_setup = out.sideband.frame_pointer_needed;
  if (sp_info.found && !body_has_fp_setup) {
    for (size_t i = sp_info.sp_dec_idx + 1; i < n; ++i) {
      if (IsPrologueFpSetup(insns[i].parsed.pattern)) {
        body_has_fp_setup = true;
        break;
      }
    }
  }

  // In `config/mips/mips.c:4949, 5005`, `variadic_start_reg` is the last named
  // GP parameter, so `va_arg` accesses start strictly above caller-home slot
  // `S = (cand_start - 4) * word_bytes`. A single store to slot `S` paired with
  // a direct `MEM` read overlapping `S` comes from `assign_parms` alone.
  auto count_and_check_caller_home_slot = [&](int cand_reg, int word_bytes, int* out_store_count,
                                              bool* out_directly_read) {
    const int slot_rel = (cand_reg - kMipsFirstArgGpr) * word_bytes;
    int store_count = 0;
    bool directly_read = false;

    auto overlaps_caller_home = [&](int base_reg, int disp, int access_bytes,
                                    bool after_sp_dec) -> bool {
      int caller_base = 0;
      if (!after_sp_dec) {
        if (base_reg != kMipsSpRegno) {
          return false;
        }
        caller_base = slot_rel;
      } else {
        if (base_reg != kMipsSpRegno && (!body_has_fp_setup || base_reg != kMipsFpRegno)) {
          return false;
        }
        caller_base = sp_info.tsize + slot_rel;
      }
      return disp < caller_base + word_bytes && disp + access_bytes > caller_base;
    };

    auto scan_reads = [&](auto& self, const RtlExpr& expr, bool after_sp_dec) -> void {
      if (directly_read) {
        return;
      }
      if (expr.op == RtlOp::kSet && expr.children.size() == 2 &&
          expr.children[0].op == RtlOp::kMem) {
        if (!expr.children[0].children.empty()) {
          self(self, expr.children[0].children[0], after_sp_dec);
        }
        self(self, expr.children[1], after_sp_dec);
        return;
      }
      if (expr.op == RtlOp::kMem && !expr.children.empty()) {
        int breg = -1;
        int disp = 0;
        if (extract_reg_disp(expr.children[0], &breg, &disp) &&
            overlaps_caller_home(breg, disp, mode_byte_size(expr.mode), after_sp_dec)) {
          directly_read = true;
          return;
        }
      }
      for (const RtlExpr& child : expr.children) {
        self(self, child, after_sp_dec);
      }
    };

    auto scan_stores = [&](const RtlExpr& pat, bool after_sp_dec) {
      auto check_set = [&](const RtlExpr& s) {
        if (s.op == RtlOp::kSet && s.children.size() == 2 && s.children[0].op == RtlOp::kMem &&
            !s.children[0].children.empty()) {
          int breg = -1;
          int disp = 0;
          if (extract_reg_disp(s.children[0].children[0], &breg, &disp) &&
              overlaps_caller_home(breg, disp, mode_byte_size(s.children[0].mode), after_sp_dec)) {
            ++store_count;
          }
        }
      };
      if (pat.op == RtlOp::kParallel) {
        for (const RtlExpr& elem : pat.children) {
          check_set(elem);
        }
      } else {
        check_set(pat);
      }
    };

    for (size_t b = 0; b < out.rpo_blocks.size(); ++b) {
      if (b == 0) {
        for (size_t i = 0; i < n; ++i) {
          if (sp_info.found && i == sp_info.sp_dec_idx) {
            continue;
          }
          const bool after_sp_dec = sp_info.found && i > sp_info.sp_dec_idx;
          scan_stores(insns[i].parsed.pattern, after_sp_dec);
          scan_reads(scan_reads, insns[i].parsed.pattern, after_sp_dec);
        }
      } else {
        for (const std::string& text : out.rpo_blocks[b].instructions) {
          if (directly_read) {
            break;
          }
          const auto parsed = ParsePatternAndNotes(text);
          if (parsed.ok()) {
            scan_reads(scan_reads, parsed->pattern, sp_info.found);
          }
        }
      }
    }
    *out_store_count = store_count;
    *out_directly_read = directly_read;
  };

  for (int cand_start = kMipsFirstArgGpr; cand_start <= kMipsLastArgGpr; ++cand_start) {
    bool contiguous_to_end = true;
    for (int r = cand_start; r <= kMipsLastArgGpr; ++r) {
      if (!store_idx[static_cast<size_t>(r - kMipsFirstArgGpr)].has_value()) {
        contiguous_to_end = false;
        break;
      }
    }
    if (contiguous_to_end) {
      const size_t first_idx = *store_idx[static_cast<size_t>(cand_start - kMipsFirstArgGpr)];
      const RtlMachineMode first_mode = insns[first_idx].parsed.pattern.children[0].mode;
      const int first_word_bytes = (first_mode == RtlMachineMode::kDi) ? 8 : 4;
      int slot_stores = 0;
      bool slot_directly_read = false;
      count_and_check_caller_home_slot(cand_start, first_word_bytes, &slot_stores,
                                       &slot_directly_read);
      if (slot_stores < 2 && slot_directly_read) {
        continue;
      }
      info.saw_variadic_stores = true;
      info.variadic_start_reg = cand_start;
      for (int r = cand_start; r <= kMipsLastArgGpr; ++r) {
        const size_t idx = *store_idx[static_cast<size_t>(r - kMipsFirstArgGpr)];
        (*strip)[idx] = true;
      }
      break;
    }
  }
  return info;
}

struct PrologueSaveStripInfo {
  std::vector<int> saved_gprs;
  std::vector<int> saved_fprs;
  int min_save_offset = 0;
  bool saw_save_store = false;
};

// Phase 4 (`config/mips/mips.c:4587, 4639-4667, 4750-4778, 5044-5052`):
// locates post-`$sp` `$13` (`MIPS_TEMP2_REGNUM`) large-frame base setup,
// callee-saved GPR/FPR save stores, and `$30` (`$fp`) frame-pointer setup.
PrologueSaveStripInfo LocatePrologueCalleeSavesAndFpSetup(const std::vector<ParsedBlockInsn>& insns,
                                                          const PrologueSpDecrementInfo& sp_info,
                                                          bool gp64, bool fp64,
                                                          RtlControlFlowGraph* out,
                                                          std::vector<bool>* strip) {
  PrologueSaveStripInfo info{
      .saved_gprs = out->sideband.saved_gpr_regnos,
      .saved_fprs = out->sideband.saved_fpr_regnos,
      .min_save_offset = sp_info.tsize,
  };
  if (!sp_info.found) {
    return info;
  }
  const size_t n = insns.size();
  absl::btree_set<int> body_writes;
  for (size_t i = 0; i < sp_info.sp_dec_idx; ++i) {
    if (!(*strip)[i]) {
      for (int r : insns[i].write_regs) {
        body_writes.insert(r);
      }
    }
  }

  absl::btree_set<int> stripped_saves;
  bool has_active_base13_offset = false;
  int active_base13_offset = 0;
  bool reg12_clobbered = body_writes.contains(kMipsTemp1Regno);

  for (size_t i = sp_info.sp_dec_idx + 1; i < n; ++i) {
    if ((*strip)[i]) {
      continue;
    }
    const RtlExpr& pat = insns[i].parsed.pattern;
    if (IsCallExpr(pat) || pat.op == RtlOp::kReturn ||
        (pat.op == RtlOp::kSet && !pat.children.empty() && pat.children[0].op == RtlOp::kPc)) {
      break;
    }

    if (HasOnlyFlowLivenessNotes(insns[i].parsed)) {
      // `$13 = $12 + $sp` (`config/mips/mips.c:4639-4646, 4750-4757`).
      if (sp_info.large_reg12_defined && !reg12_clobbered &&
          MatchPrologueRegPlusSp(pat, kMipsTemp2Regno, kMipsTemp1Regno)) {
        has_active_base13_offset = true;
        active_base13_offset = sp_info.tsize;
        (*strip)[i] = true;
        continue;
      }
      // `$13 = C; $13 = $13 + $sp` (`config/mips/mips.c:4658-4667, 4769-4778`).
      if (MatchPrologueRegPlusSp(pat, kMipsTemp2Regno, kMipsTemp2Regno)) {
        int reg13_val = 0;
        size_t idx1 = 0;
        std::optional<size_t> idx0;
        if (FindPrologueConstLoadBefore(insns, *strip, i, kMipsTemp2Regno, &reg13_val, &idx1,
                                        &idx0)) {
          has_active_base13_offset = true;
          active_base13_offset = reg13_val;
          if (idx0.has_value()) {
            (*strip)[*idx0] = true;
          }
          (*strip)[idx1] = true;
          (*strip)[i] = true;
          continue;
        }
      }

      int saved_reg = -1;
      int save_offset = 0;
      if (MatchPrologueSaveStoreWithBase(pat, has_active_base13_offset, active_base13_offset,
                                         sp_info.tsize, &saved_reg, &save_offset) &&
          !stripped_saves.contains(saved_reg) && !body_writes.contains(saved_reg)) {
        const RtlMachineMode src_mode = pat.children[1].mode;
        const bool second_half_clobbered = MipsHardRegNregs(saved_reg, src_mode, gp64, fp64) == 2 &&
                                           body_writes.contains(saved_reg + 1);
        if (!second_half_clobbered) {
          stripped_saves.insert(saved_reg);
          info.saw_save_store = true;
          info.min_save_offset = std::min(info.min_save_offset, save_offset);
          if (saved_reg == kMipsRaRegno) {
            out->sideband.is_leaf_function = false;
          }
          if (saved_reg >= kMipsFirstCalleeSavedFpr && saved_reg <= kMipsLastFpr) {
            if (std::find(info.saved_fprs.begin(), info.saved_fprs.end(), saved_reg) ==
                info.saved_fprs.end()) {
              info.saved_fprs.push_back(saved_reg);
            }
          } else {
            if (std::find(info.saved_gprs.begin(), info.saved_gprs.end(), saved_reg) ==
                info.saved_gprs.end()) {
              info.saved_gprs.push_back(saved_reg);
            }
          }
          (*strip)[i] = true;
          continue;
        }
      }

      if (IsPrologueFpSetup(pat) && !body_writes.contains(kMipsFpRegno)) {
        out->sideband.frame_pointer_needed = true;
        (*strip)[i] = true;
        continue;
      }
    }

    if (insns[i].write_regs.contains(kMipsSpRegno)) {
      break;
    }
    if (insns[i].write_regs.contains(kMipsTemp1Regno)) {
      reg12_clobbered = true;
    }
    if (insns[i].write_regs.contains(kMipsTemp2Regno)) {
      has_active_base13_offset = false;
    }
    for (int r : insns[i].write_regs) {
      body_writes.insert(r);
    }
  }
  return info;
}

// Phase 5 (`function.c:5516-5538`, `sched.c:4803-4821`): commits recovered
// prologue sideband metadata (`prologue_args`, `is_variadic`, `saved_*_regnos`),
// transfers any `REG_DEAD` notes from stripped prologue instructions back to
// preceding kept body readers, strips prologue instructions from entry block 0,
// and restores pre-schedule deleted noop self-moves.
void StripPrologueAndFinalizeEntryBlock(
    const CompilationProfile& profile, const ParsedCompilerFlags& flags, RtlPassKind input_pass,
    bool gp64, bool fp64, bool had_synced_rtl_insns, const PrologueSpDecrementInfo& sp_info,
    const PrologueStructShiftInfo& shift_info, const PrologueVariadicStoreInfo& variadic_info,
    PrologueSaveStripInfo save_info, const std::vector<bool>& strip,
    std::vector<ParsedBlockInsn>* insns_ptr, RtlControlFlowGraph* out) {
  sched_model::PostReloadStackLayout stripped_layout;
  const bool has_stripped_layout = sp_info.found || save_info.saw_save_store;
  if (has_stripped_layout) {
    stripped_layout.frame_size = sp_info.found ? sp_info.tsize : 0;
    stripped_layout.frame_pointer_needed = out->sideband.frame_pointer_needed;
    if (save_info.saw_save_store) {
      stripped_layout.callee_saved_area_offset = save_info.min_save_offset;
    }
    stripped_layout.saved_callee_saved_regs.insert(save_info.saved_gprs.begin(),
                                                   save_info.saved_gprs.end());
    stripped_layout.saved_callee_saved_regs.insert(save_info.saved_fprs.begin(),
                                                   save_info.saved_fprs.end());
  }
  auto restore_pre_sched_noops = [&]() {
    if (flags.opt_level > 0 && flags.RunsSched2() &&
        (input_pass == RtlPassKind::kSched2 || input_pass == RtlPassKind::kGreg)) {
      RestoreSched2PreScheduleDeletedNoopMoves(out, profile);
      if (flags.RunsSched1()) {
        const sched_model::PostReloadStackLayout* layout_ptr =
            has_stripped_layout ? &stripped_layout : nullptr;
        RestoreDisjointNoConflictRetvalNoopsIfNeededForSched1(out, profile, layout_ptr);
        AlignRestoredNoConflictRetvalNoopsForSched1(out, profile, layout_ptr);
      }
    }
  };

  const bool any_stripped = std::any_of(strip.begin(), strip.end(), [](bool s) { return s; });
  if (!any_stripped) {
    restore_pre_sched_noops();
    return;
  }

  if (shift_info.saw_any_shift || variadic_info.saw_variadic_stores) {
    const int hidden_slots = out->sideband.returns_aggregate_in_memory ? 1 : 0;
    size_t target_len = out->sideband.prologue_args.size();
    for (int slot = 0; slot < 4; ++slot) {
      if (shift_info.arg_shift_specs[static_cast<size_t>(slot)].has_value() &&
          slot >= hidden_slots) {
        target_len = std::max(target_len, static_cast<size_t>(slot - hidden_slots + 1));
      }
    }
    if (variadic_info.saw_variadic_stores) {
      out->sideband.is_variadic = true;
      const int var_user_slots =
          std::max(0, (variadic_info.variadic_start_reg - kMipsFirstArgGpr + 1) - hidden_slots);
      target_len = static_cast<size_t>(var_user_slots);
    }
    const MipsPrologueArgSpec default_word_spec{
        .kind = MipsPrologueArgKind::kGeneralWord,
        .byte_size = 4,
        .align_bits = 32,
        .gcc_mode = 0,
    };
    if (out->sideband.prologue_args.size() < target_len) {
      out->sideband.prologue_args.resize(target_len, default_word_spec);
    } else if (variadic_info.saw_variadic_stores &&
               out->sideband.prologue_args.size() > target_len) {
      out->sideband.prologue_args.resize(target_len);
    }
    for (int slot = hidden_slots; slot < 4; ++slot) {
      const size_t user_idx = static_cast<size_t>(slot - hidden_slots);
      if (shift_info.arg_shift_specs[static_cast<size_t>(slot)].has_value() &&
          user_idx < out->sideband.prologue_args.size()) {
        out->sideband.prologue_args[user_idx] =
            *shift_info.arg_shift_specs[static_cast<size_t>(slot)];
      }
    }
  }

  if (sp_info.found) {
    std::sort(save_info.saved_gprs.begin(), save_info.saved_gprs.end());
    std::sort(save_info.saved_fprs.begin(), save_info.saved_fprs.end());
    out->sideband.saved_gpr_regnos = std::move(save_info.saved_gprs);
    out->sideband.saved_fpr_regnos = std::move(save_info.saved_fprs);
  }

  std::vector<ParsedBlockInsn>& insns = *insns_ptr;
  const size_t n = insns.size();
  std::vector<bool> mutated_notes(n, false);
  for (size_t p = 0; p < n; ++p) {
    if (!strip[p]) {
      continue;
    }
    for (const RtlRegNote& note : insns[p].parsed.reg_notes) {
      if (note.kind != RtlMachineMode::kRegDead || note.datum.op != RtlOp::kReg) {
        continue;
      }
      const int dead_reg = note.datum.RegNo();
      if (dead_reg <= 0 || dead_reg == kMipsSpRegno || dead_reg == kMipsFpRegno ||
          dead_reg == kMipsRaRegno || dead_reg == kMipsTemp1Regno || dead_reg == kMipsTemp2Regno) {
        continue;
      }
      for (size_t rev = p; rev > 0; --rev) {
        const size_t k = rev - 1;
        if (strip[k]) {
          if (insns[k].write_regs.contains(dead_reg)) {
            break;
          }
          continue;
        }
        if (insns[k].read_regs.contains(dead_reg) && !insns[k].write_regs.contains(dead_reg)) {
          if (!HasRegDeadNoteFor(insns[k], dead_reg)) {
            insns[k].parsed.reg_notes.push_back(note);
            mutated_notes[k] = true;
          }
          break;
        }
        if (insns[k].write_regs.contains(dead_reg) || IsCallExpr(insns[k].parsed.pattern)) {
          break;
        }
      }
    }
  }

  RtlBasicBlock& entry = out->rpo_blocks[0];
  std::vector<std::string> kept_insns;
  std::vector<RtlInsn> kept_rtl_insns;
  kept_insns.reserve(n);
  if (had_synced_rtl_insns) {
    kept_rtl_insns.reserve(n);
  }
  for (size_t i = 0; i < n; ++i) {
    if (strip[i]) {
      continue;
    }
    if (mutated_notes[i] && flags.RunsSched1()) {
      CanonicalizeInsnLivenessNoteOrder(&insns[i].parsed, /*sched_note_order=*/true, gp64, fp64,
                                        /*reload_completed=*/true);
    }
    std::string pat_str =
        mutated_notes[i]
            ? FormatGccPrintRtlPatternAndNotes(insns[i].parsed.pattern, insns[i].parsed.reg_notes,
                                               insns[i].parsed.bracketed_notes, /*call_fusage=*/{})
            : entry.instructions[i];
    if (had_synced_rtl_insns) {
      RtlInsn moved = std::move(*insns[i].orig_rtl_insn);
      moved.canonical_pattern = pat_str;
      kept_rtl_insns.push_back(std::move(moved));
    }
    kept_insns.push_back(std::move(pat_str));
  }

  entry.instructions = std::move(kept_insns);
  if (had_synced_rtl_insns) {
    entry.rtl_insns = std::move(kept_rtl_insns);
  } else {
    entry.SyncRtlInsnsFromInstructions();
  }
  restore_pre_sched_noops();
}

}  // namespace

RtlControlFlowGraph InvertScheduleBlock(const RtlControlFlowGraph& scheduled_cfg) {
  const CompilationProfile default_profile{.optimize_level = 2, .c_flags = {"-O2"}};
  return InvertScheduleBlock(scheduled_cfg, default_profile);
}

RtlControlFlowGraph InvertScheduleBlock(const RtlControlFlowGraph& scheduled_cfg,
                                        const CompilationProfile& profile) {
  if (!ValidateScheduledCfg(scheduled_cfg)) {
    return {};
  }

  const ParsedCompilerFlags flags = ParseCompilationProfileFlags(profile);
  bool gp64 = false;
  bool fp64 = false;
  DetectMipsRegisterWidthFlags(scheduled_cfg, &profile, &gp64, &fp64);

  RtlControlFlowGraph out = scheduled_cfg;
  const bool had_empty_live_at_start = scheduled_cfg.sideband.basic_block_live_at_start.empty();
  bool has_prologue = false;
  if (scheduled_cfg.pass == RtlPassKind::kSched2) {
    if (out.sideband.basic_block_live_at_start.empty()) {
      ReconstructRtlLiveness(&out, profile, {.reload_completed = true, .update_reg_notes = false});
    }
    out.pass = RtlPassKind::kGreg;
    for (const std::string& pat_str : out.rpo_blocks[0].instructions) {
      int tsize = 0;
      auto parsed = ParsePatternAndNotes(pat_str);
      if (parsed.ok() && IsPrologueSpDecrement(parsed->pattern, &tsize)) {
        has_prologue = true;
        break;
      }
    }
    if (has_prologue) {
      for (auto& [_, live_set] : out.sideband.basic_block_live_at_start) {
        live_set.insert(kMipsSpRegno);
      }
    }
  } else if (scheduled_cfg.pass == RtlPassKind::kSched) {
    out.pass = RtlPassKind::kCombine;
  }

  if (flags.opt_level <= 0) {
    return out;
  }

  const bool ran_sched = (scheduled_cfg.pass == RtlPassKind::kSched2)  ? flags.RunsSched2()
                         : (scheduled_cfg.pass == RtlPassKind::kSched) ? flags.RunsSched1()
                                                                       : true;
  if (ran_sched) {
    if (scheduled_cfg.pass == RtlPassKind::kSched) {
      UnscheduleSched1WithModel(&out, profile);
    } else if (scheduled_cfg.pass == RtlPassKind::kSched2) {
      const RtlControlFlowGraph pre_unsched_cfg = out;
      UnscheduleSched2WithModel(&out, scheduled_cfg, profile, gp64, fp64, flags.RunsSched1());
      RestoreNoConflictExtendClobbers(&out, gp64, fp64);
      if (flags.RunsSched1()) {
        SelectSched1AchievablePreimageForSched2(&out, scheduled_cfg, profile, &pre_unsched_cfg);
      }
      RunVerifiedRoundRobinPostPass(&out, scheduled_cfg, profile, gp64, fp64);
    }
  }
  if (scheduled_cfg.pass == RtlPassKind::kSched2) {
    PreserveBlockLabelsAndBarriers(&out);
    if (ran_sched) {
      RestoreSched2DeletedNoopMoves(&out, profile);
      if (flags.RunsSched1()) {
        AlignEarlyReturnNoopMoveBlockForSched1(&out, scheduled_cfg, profile);
        RestoreAndAlignCondExprNoopMoveForSched1(&out, scheduled_cfg, profile);
      }
    }
    if (had_empty_live_at_start) {
      out.sideband.basic_block_live_at_start.clear();
    }
  }

  return out;
}

RtlControlFlowGraph InvertThreadPrologueAndEpilogueInsns(const RtlControlFlowGraph& scheduled_cfg) {
  const CompilationProfile default_profile{.optimize_level = 2, .c_flags = {"-O2"}};
  return InvertThreadPrologueAndEpilogueInsns(scheduled_cfg, default_profile);
}

// Mirrors `function.c:5516-5611` (`thread_prologue_and_epilogue_insns`) and
// `config/mips/mips.c:4587, 4891-5063` (`save_restore_insns` /
// `mips_expand_prologue`).
RtlControlFlowGraph InvertThreadPrologueAndEpilogueInsns(const RtlControlFlowGraph& scheduled_cfg,
                                                         const CompilationProfile& profile) {
  if (!ValidateScheduledCfg(scheduled_cfg)) {
    return {};
  }

  const ParsedCompilerFlags flags = ParseCompilationProfileFlags(profile);
  bool gp64 = false;
  bool fp64 = false;
  DetectMipsRegisterWidthFlags(scheduled_cfg, &profile, &gp64, &fp64);

  RtlControlFlowGraph out = scheduled_cfg;
  if (flags.opt_level > 0 && scheduled_cfg.pass == RtlPassKind::kSched2) {
    PreserveBlockLabelsAndBarriers(&out);
  }

  RtlBasicBlock& entry = out.rpo_blocks[0];
  if (entry.instructions.empty()) {
    RecoverOutgoingArgsAndFrameSize(&out, flags, gp64, /*found_sp_decrement=*/false, /*tsize=*/0,
                                    /*saw_save_store=*/false, /*min_save_offset=*/0, {});
    return out;
  }

  const size_t n = entry.instructions.size();
  const bool had_synced_rtl_insns = (entry.rtl_insns.size() == n);
  std::vector<ParsedBlockInsn> insns;
  insns.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    auto parsed = ParsePatternAndNotes(entry.instructions[i]);
    if (!parsed.ok()) {
      return out;
    }
    std::optional<RtlInsn> orig_insn;
    if (had_synced_rtl_insns) {
      orig_insn = entry.rtl_insns[i];
    }
    insns.push_back(BuildParsedBlockInsn(std::move(*parsed), gp64, fp64, std::move(orig_insn)));
  }

  std::vector<bool> strip(n, false);
  const PrologueSpDecrementInfo sp_info = LocatePrologueSpDecrement(insns, &strip);
  const size_t pre_sp_limit = sp_info.found ? sp_info.sp_dec_idx : n;
  const PrologueStructShiftInfo shift_info =
      LocatePrologueStructArgShifts(insns, pre_sp_limit, &strip);
  const PrologueVariadicStoreInfo variadic_info =
      LocatePrologueVariadicArgStores(out, insns, sp_info, &strip);
  PrologueSaveStripInfo save_info =
      LocatePrologueCalleeSavesAndFpSetup(insns, sp_info, gp64, fp64, &out, &strip);

  RecoverOutgoingArgsAndFrameSize(&out, flags, gp64, sp_info.found, sp_info.tsize,
                                  save_info.saw_save_store, save_info.min_save_offset, strip);
  StripPrologueAndFinalizeEntryBlock(profile, flags, scheduled_cfg.pass, gp64, fp64,
                                     had_synced_rtl_insns, sp_info, shift_info, variadic_info,
                                     std::move(save_info), strip, &insns, &out);
  return out;
}

void RestoreSched2DeletedNoopMoves(RtlControlFlowGraph* cfg, const CompilationProfile& profile) {
  post_reload_noop_model::RestoreDeletedNoopMoves(
      cfg, profile, post_reload_noop_model::DeletionStage::kSched2PostSchedule);
}

void RestoreSched2PreScheduleDeletedNoopMoves(RtlControlFlowGraph* cfg,
                                              const CompilationProfile& profile) {
  post_reload_noop_model::RestoreDeletedNoopMoves(
      cfg, profile, post_reload_noop_model::DeletionStage::kSched2PreSchedule);
}

std::vector<int> PredictSched2RestoredEntryArgSelfMoveRegs(const RtlControlFlowGraph& cfg,
                                                           const CompilationProfile& profile) {
  return post_reload_noop_model::PredictRestoredEntryArgSelfMoveRegs(cfg, profile);
}

}  // namespace rom_nom_nom::lifter
