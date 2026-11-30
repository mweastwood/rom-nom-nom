#include "lifter/invert_schedule_block.h"

#include <algorithm>
#include <array>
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

// Collects `FP_REGS` hard registers proven to act as `reload` spill registers
// in block `b` (`reload1.c:3445-3508` `spill_hard_reg`), via either a
// `proven_reload_spill_offsets` FP load/store or a cross-bank `mtc1`/`mfc1`
// reload in `insns`, excluding any FPR live-in or live-out of block `b`.
absl::btree_set<int> CollectBlockProvenFpSpillRegs(
    const RtlControlFlowGraph& cfg, size_t b, const std::vector<ParsedBlockInsn>& insns,
    const absl::btree_set<int64_t>& proven_reload_spill_offsets,
    const absl::btree_set<int>& use_pinned_regs, bool gp64, bool fp64) {
  absl::btree_set<int> live_boundary;
  if (auto it = cfg.sideband.basic_block_live_at_start.find(static_cast<int>(b));
      it != cfg.sideband.basic_block_live_at_start.end()) {
    live_boundary.insert(it->second.begin(), it->second.end());
  }
  for (size_t succ : cfg.rpo_blocks[b].successors) {
    if (auto it = cfg.sideband.basic_block_live_at_start.find(static_cast<int>(succ));
        it != cfg.sideband.basic_block_live_at_start.end()) {
      live_boundary.insert(it->second.begin(), it->second.end());
    }
  }
  if (cfg.rpo_blocks[b].successors.empty()) {
    live_boundary.insert(32);
    live_boundary.insert(33);
  }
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

// Mirrors `reload1.c:4758-4766` (`choose_reload_regs`: `i = (last_spill_reg + 1) % n_spills`):
// when a block uses exactly two proven `FP_REGS` spill registers `{r_a, r_b}`
// and `sched2` reordered two independent single-spill-reg reload groups
// `G1, G2` so that `G1.fpr == prev_fpr` and `G2.fpr != prev_fpr` (breaking strict
// 2-register round-robin alternation), try rotating `G2` (with its minimal
// backward dependency closure inside `[G1.end, G2.end)`) ahead of `G1` when
// verified against exact `kSched2` forward replay.
template <typename VerifyFn>
bool RestoreRoundRobinTwoRegFpSpillOrder(const RtlControlFlowGraph& cfg, size_t b, bool gp64,
                                         bool fp64,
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
      use_pinned_regs.insert(insn.parsed.pattern.children[0].RegNo());
    }
  }
  const absl::btree_set<int> fp_spills = CollectBlockProvenFpSpillRegs(
      cfg, b, insns, proven_spill_offsets, use_pinned_regs, gp64, fp64);
  if (fp_spills.size() != 2) {
    return false;
  }
  const int expected_base = cfg.sideband.frame_pointer_needed ? kMipsFpRegno : kMipsSpRegno;
  auto match_in_reload = [&](const ParsedBlockInsn& insn) -> int {
    const RtlExpr& pat = insn.parsed.pattern;
    if (!pat.IsSet() || !pat.SetDest().IsHardReg() || pat.SetDest().flags.integrated) {
      return -1;
    }
    const int r = pat.SetDest().RegNo();
    if (!fp_spills.contains(r)) {
      return -1;
    }
    const RtlExpr& src = pat.SetSrc();
    if (src.op == RtlOp::kConstDouble) {
      return r;
    }
    if (src.IsHardReg() && src.RegNo() >= 2 && src.RegNo() < 32 && src.mode == pat.SetDest().mode) {
      return r;
    }
    int base = -1;
    int64_t off = 0, sz = 0;
    if (ExtractStackBaseDispMem(src, &base, &off, &sz) && base == expected_base &&
        proven_spill_offsets.contains(off)) {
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
    if (!fp_spills.contains(r) || HasRegDeadNoteFor(insn, r)) {
      return -1;
    }
    const RtlExpr& dst = pat.SetDest();
    if (dst.IsHardReg() && dst.RegNo() >= 2 && dst.RegNo() < 32 && dst.mode == pat.SetSrc().mode) {
      return r;
    }
    int base = -1;
    int64_t off = 0, sz = 0;
    if (ExtractStackBaseDispMem(dst, &base, &off, &sz) && base == expected_base &&
        proven_spill_offsets.contains(off)) {
      return r;
    }
    return -1;
  };
  auto touched_spill_regs = [&](const ParsedBlockInsn& insn) {
    absl::btree_set<int> s;
    for (int r : fp_spills) {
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
  };

  bool any_modified = false;
  for (int iter = 0; iter < 16; ++iter) {
    std::vector<ReloadGroup> groups;
    size_t idx = 0;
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
            int last_alloc_r = last_r;
            if (used_regs.size() == 2) {
              // `reload1.c:4758-4860`: for a 2-spill-reg consumer insn, `op1`
              // is allocated before `op2`, so `last_spill_reg` ends on the
              // spill reg with the larger left-to-right operand read index
              // even if `emit_reload_insns` emitted an output-sharing `op2`
              // reload ahead of `op1`.
              int best_ord = -1;
              for (int r : used_regs) {
                absl::btree_set<int> rw;
                InsertRegSpan(r, RtlMachineMode::kSf, gp64, fp64, &rw);
                const int ord = FirstReadRegPreorderIndex(insns[cons_pos].parsed.pattern, rw);
                if (ord >= 0 && (ord > best_ord || (ord == best_ord && r > last_alloc_r))) {
                  best_ord = ord;
                  last_alloc_r = r;
                }
              }
            }
            ++cur;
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
            groups.push_back(ReloadGroup{
                .start = g_start,
                .end = cur,
                .fpr = (used_regs.size() == 1) ? *used_regs.begin() : -2,
                .first_in_fpr = first_r,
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
      const bool single_before_two_reg_violation =
          (g2.fpr == -2 && g2.first_in_fpr == g1.fpr && g2.last_out_fpr >= 0 &&
           g2.last_out_fpr != g1.fpr && (prev_fpr < 0 || prev_fpr != g2.first_in_fpr));
      if (single_pair_violation || single_before_two_reg_violation) {
        // Compute minimal backward dependency closure of `g2` inside `[g1.end, g2.end)`.
        std::vector<bool> in_move(g2.end - g1.start, false);
        for (size_t k = g2.start; k < g2.end; ++k) {
          in_move[k - g1.start] = true;
        }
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
          if (in_move[a - g1.start]) {
            continue;
          }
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
            if (in_move[k - g1.start]) {
              moved.push_back(cand[k]);
            } else {
              stayed.push_back(cand[k]);
            }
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

// Matches instructions skipped by GCC 2.7.2 `sched.c:3191-3214` at the head of
// block 0 when `reload_completed == 0`: an `INSN` whose pattern is `(set dst src)`
// where stripping `subreg` / `sign_extend` / `zero_extend` / `sign_extract` /
// `zero_extract` from `src` yields a hard register (`< FIRST_PSEUDO_REGISTER`).
bool IsSched1Block0PrefixAbsorbable(const sched_model::Insn& insn) {
  if (insn.kind != sched_model::Insn::Kind::kInsn || insn.pn.pattern.op != RtlOp::kSet ||
      insn.pn.pattern.children.size() < 2) {
    return false;
  }
  const RtlExpr* src = &insn.pn.pattern.SetSrc();
  while ((src->op == RtlOp::kSubreg || src->op == RtlOp::kSignExtend ||
          src->op == RtlOp::kZeroExtend || src->op == RtlOp::kSignExtract ||
          src->op == RtlOp::kZeroExtract) &&
         !src->children.empty()) {
    src = &src->children[0];
  }
  return src->op == RtlOp::kReg && !src->IsArgPointerReg() &&
         src->RegNo() < kMipsFirstPseudoRegister;
}

// Computes a deterministic canonical pre-`sched1` preference order directly from
// `sched_model::Analyze(..., Phase::kSched1)` (`sched.c:1658-2273`),
// `MachineModel::ResultReadyCost` (`sched.c:1382`, `config/mips/mips.md:153-307`),
// `sched.c:3191-3214` (block-0 hard-reg-source prefix skip), and
// `sched.c:3293-3325` / `flow.c:447-452` (tail pinning for `JUMP_INSN`/`CALL_INSN`/`USE`):
//   1. Pin the trailing `sched.c:3293-3325` tail (`JUMP_INSN`, `CALL_INSN`, `(use ...)`,
//      and `SCHED_GROUP_P` chain) in place so no live-out body insn moves past a jump.
//   2. On block 0, prevent later `sched.c:3197-3214` hard-reg-source copies from moving
//      to position 0 where GCC's block-0 head-skip loop would absorb them.
//   3. Anchor every non-sink instruction to the earliest side-effect sink reachable via
//      `kTrue` dependence edges (defaulting to `tail_start`), then run Kahn topo sort
//      ordered by `(anchor_sink[u], mm.ResultReadyCost(u, Phase::kSched1), u)`.
//   4. Re-adjoin split `large_int` `lui`/`ori` pairs (`config/mips/mips.md:3208-3221`).
std::vector<int> BuildCanonicalPreSched1PreferenceOrder(
    absl::Span<const sched_model::Insn> block, size_t block_idx, const sched_model::RegFacts& facts,
    const sched_model::MachineModel& mm, absl::Span<const sched_model::AdjacentPair> split_pairs) {
  const int n = static_cast<int>(block.size());
  if (n <= 1) {
    return {};
  }
  const sched_model::DepGraph g =
      sched_model::Analyze(block, facts, mm, sched_model::Phase::kSched1);

  // Pin `sched.c:3293-3325` tail (`CALL_INSN`/`JUMP_INSN`/`USE` + `SCHED_GROUP_P`).
  int tail_start = n;
  {
    int idx = n - 1;
    while (idx >= 0) {
      const sched_model::Insn& insn = block[static_cast<size_t>(idx)];
      const bool is_tail_insn =
          insn.kind == sched_model::Insn::Kind::kCall ||
          insn.kind == sched_model::Insn::Kind::kJump ||
          (insn.kind == sched_model::Insn::Kind::kInsn && insn.pn.pattern.op == RtlOp::kUse);
      if (!is_tail_insn) {
        break;
      }
      while (idx > 0 && g.sched_group_p[static_cast<size_t>(idx)]) {
        --idx;
      }
      tail_start = idx;
      --idx;
    }
  }

  auto is_side_effect_sink = [](const sched_model::Insn& insn) -> bool {
    if (insn.kind == sched_model::Insn::Kind::kCall ||
        insn.kind == sched_model::Insn::Kind::kJump) {
      return true;
    }
    bool sink = false;
    auto check_stmt = [&](const RtlExpr& s) {
      if (s.op == RtlOp::kUse || s.op == RtlOp::kReturn || s.op == RtlOp::kCall ||
          s.op == RtlOp::kAsmInput || s.op == RtlOp::kAsmOperands ||
          s.op == RtlOp::kUnspecVolatile) {
        sink = true;
      } else if (s.op == RtlOp::kSet && s.children.size() == 2 &&
                 (s.SetDest().op == RtlOp::kMem || s.SetDest().op == RtlOp::kPc)) {
        sink = true;
      }
    };
    const RtlExpr& pat = insn.pn.pattern;
    if (pat.op == RtlOp::kParallel) {
      for (const RtlExpr& ch : pat.children) {
        check_stmt(ch);
      }
    } else {
      check_stmt(pat);
    }
    return sink;
  };

  std::vector<bool> is_sink(static_cast<size_t>(n), false);
  std::vector<int> anchor_sink(static_cast<size_t>(n), tail_start);
  std::vector<int> ready_cost(static_cast<size_t>(n), 1);
  for (int i = 0; i < n; ++i) {
    is_sink[static_cast<size_t>(i)] =
        (i >= tail_start) || is_side_effect_sink(block[static_cast<size_t>(i)]);
    if (is_sink[static_cast<size_t>(i)]) {
      anchor_sink[static_cast<size_t>(i)] = i;
    }
    ready_cost[static_cast<size_t>(i)] =
        mm.ResultReadyCost(block[static_cast<size_t>(i)].pn, sched_model::Phase::kSched1);
  }
  for (int cons = n - 1; cons >= 0; --cons) {
    for (const sched_model::Link& l : g.log_links[static_cast<size_t>(cons)]) {
      if (l.kind == sched_model::DepKind::kTrue && l.target >= 0 && l.target < cons &&
          !is_sink[static_cast<size_t>(l.target)]) {
        anchor_sink[static_cast<size_t>(l.target)] = std::min(
            anchor_sink[static_cast<size_t>(l.target)], anchor_sink[static_cast<size_t>(cons)]);
      }
    }
  }
  // Anchor direct call return-value copies (`calls.c:2039, 2114`:
  // `(set (reg dst) (reg valreg))` reading the hard return register explicitly
  // set by the `CALL_INSN`) immediately to their producing `CALL_INSN` so they
  // stay ahead of subsequent call argument setup without falsely anchoring
  // unrelated `REG_EQUIV (mem (+ argp ...))` pseudos that depend on `argp` (`$0`).
  auto call_explicitly_sets_reg = [&](const sched_model::Insn& call_insn, int regno) -> bool {
    if (regno < 0 || regno >= kMipsFirstPseudoRegister) {
      return false;
    }
    bool sets = false;
    auto check_elem = [&](const RtlExpr& elem) {
      if (elem.op == RtlOp::kSet && elem.children.size() == 2 && elem.SetDest().op == RtlOp::kReg) {
        const int dr = elem.SetDest().RegNo();
        const int dnr = std::max(1, mm.HardRegNRegs(dr, elem.SetDest().mode));
        if (regno >= dr && regno < dr + dnr) {
          sets = true;
        }
      }
    };
    const RtlExpr& cpat = call_insn.pn.pattern;
    if (cpat.op == RtlOp::kParallel) {
      for (const RtlExpr& ch : cpat.children) {
        check_elem(ch);
      }
    } else {
      check_elem(cpat);
    }
    return sets;
  };
  for (int u = 0; u < n; ++u) {
    if (is_sink[static_cast<size_t>(u)]) {
      continue;
    }
    const RtlExpr& upat = block[static_cast<size_t>(u)].pn.pattern;
    if (upat.op != RtlOp::kSet || upat.children.size() != 2 || upat.SetDest().op != RtlOp::kReg ||
        upat.SetSrc().op != RtlOp::kReg) {
      continue;
    }
    const int src_reg = upat.SetSrc().RegNo();
    if (src_reg < 0 || src_reg >= kMipsFirstPseudoRegister) {
      continue;
    }
    for (const sched_model::Link& l : g.log_links[static_cast<size_t>(u)]) {
      if (l.kind == sched_model::DepKind::kTrue && l.target >= 0 && l.target < u &&
          block[static_cast<size_t>(l.target)].kind == sched_model::Insn::Kind::kCall &&
          call_explicitly_sets_reg(block[static_cast<size_t>(l.target)], src_reg)) {
        anchor_sink[static_cast<size_t>(u)] =
            std::min(anchor_sink[static_cast<size_t>(u)], l.target);
      }
    }
  }

  std::vector<int> indeg(static_cast<size_t>(n), 0);
  std::vector<std::vector<int>> succs(static_cast<size_t>(n));
  std::vector<absl::btree_set<int>> pred_sets(static_cast<size_t>(n));
  auto add_edge = [&](int u, int v) {
    if (u >= 0 && v >= 0 && u < v && pred_sets[static_cast<size_t>(v)].insert(u).second) {
      succs[static_cast<size_t>(u)].push_back(v);
      ++indeg[static_cast<size_t>(v)];
    }
  };
  for (int cons = 0; cons < n; ++cons) {
    for (const sched_model::Link& l : g.log_links[static_cast<size_t>(cons)]) {
      add_edge(l.target, cons);
    }
  }
  if (tail_start < n) {
    for (int u = 0; u < tail_start; ++u) {
      add_edge(u, tail_start);
    }
    for (int k = tail_start; k + 1 < n; ++k) {
      add_edge(k, k + 1);
    }
  }
  // Preserve `REG_DEAD` reader order (`sched.c:3532-3611`) unless a multi-cycle
  // FP ALU producer (`ready_cost > 1`) was hoisted ahead of a `MEM` store
  // cluster (`sched.c:2385` `rank_for_schedule`).
  {
    std::vector<absl::btree_set<int>> reads(static_cast<size_t>(n));
    std::vector<absl::btree_set<int>> writes(static_cast<size_t>(n));
    auto add_reg_span = [&](int r, RtlMachineMode m, absl::btree_set<int>* out) {
      if (r < 0) {
        return;
      }
      if (r >= kMipsFirstPseudoRegister) {
        out->insert(r);
        return;
      }
      const int nr = std::max(1, mm.HardRegNRegs(r, m));
      for (int w = 0; w < nr; ++w) {
        out->insert(r + w);
      }
    };
    for (int i = 0; i < n; ++i) {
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
        if (e.op == RtlOp::kSubreg && !e.children.empty() && e.children[0].op == RtlOp::kReg &&
            !e.children[0].IsArgPointerReg()) {
          add_reg_span(
              e.children[0].RegNo(),
              e.children[0].RegNo() < kMipsFirstPseudoRegister ? e.mode : e.children[0].mode,
              in_dst ? &writes[static_cast<size_t>(i)] : &reads[static_cast<size_t>(i)]);
          return;
        }
        if (e.op == RtlOp::kReg && !e.IsArgPointerReg()) {
          add_reg_span(e.RegNo(), e.mode,
                       in_dst ? &writes[static_cast<size_t>(i)] : &reads[static_cast<size_t>(i)]);
          return;
        }
        for (const RtlExpr& ch : e.children) {
          self(self, ch, in_dst);
        }
      };
      walk(walk, block[static_cast<size_t>(i)].pn.pattern, /*in_dst=*/false);
      for (const RtlExpr& fu : block[static_cast<size_t>(i)].pn.call_fusage) {
        if (fu.op == RtlOp::kUse) {
          walk(walk, fu, /*in_dst=*/false);
        }
      }
    }
    auto is_fp_alu_insn = [&](int idx) {
      const sched_model::InsnType t =
          mm.TypeOf(block[static_cast<size_t>(idx)].pn, sched_model::Phase::kSched1);
      return ready_cost[static_cast<size_t>(idx)] > 1 &&
             (t == sched_model::InsnType::kFadd || t == sched_model::InsnType::kFmul ||
              t == sched_model::InsnType::kFmadd || t == sched_model::InsnType::kFdiv ||
              t == sched_model::InsnType::kFabs || t == sched_model::InsnType::kFneg ||
              t == sched_model::InsnType::kFcvt || t == sched_model::InsnType::kFsqrt);
    };
    for (int v = 1; v < n; ++v) {
      const RtlExpr& vpat = block[static_cast<size_t>(v)].pn.pattern;
      const bool v_is_store =
          vpat.IsSet() && vpat.children.size() == 2 && vpat.SetDest().op == RtlOp::kMem;
      for (const RtlRegNote& note : block[static_cast<size_t>(v)].pn.reg_notes) {
        if (note.kind != RtlMachineMode::kRegDead || note.datum.op != RtlOp::kReg ||
            note.datum.IsArgPointerReg()) {
          continue;
        }
        absl::btree_set<int> span;
        add_reg_span(note.datum.RegNo(), note.datum.mode, &span);
        for (int u = v - 1; u >= 0; --u) {
          if (!SetsAreDisjoint(writes[static_cast<size_t>(u)], span)) {
            break;
          }
          if (!SetsAreDisjoint(reads[static_cast<size_t>(u)], span)) {
            if (!(v_is_store && is_fp_alu_insn(u))) {
              add_edge(u, v);
            }
          }
        }
      }
    }
  }
  // On block 0, keep `sched.c:3197-3214` hard-reg-source copies behind the first
  // non-absorbable instruction so GCC's head-skip loop does not absorb them.
  if (block_idx == 0) {
    int first_non_abs = -1;
    for (int i = 0; i < n; ++i) {
      if (!IsSched1Block0PrefixAbsorbable(block[static_cast<size_t>(i)])) {
        first_non_abs = i;
        break;
      }
    }
    if (first_non_abs >= 0) {
      for (int u = first_non_abs + 1; u < n; ++u) {
        if (IsSched1Block0PrefixAbsorbable(block[static_cast<size_t>(u)])) {
          add_edge(first_non_abs, u);
        }
      }
    }
  }

  auto key_of = [&](int u) {
    return std::tuple<int, int, int>(anchor_sink[static_cast<size_t>(u)],
                                     ready_cost[static_cast<size_t>(u)], u);
  };
  absl::btree_set<std::tuple<int, int, int>> ready;
  for (int i = 0; i < n; ++i) {
    if (indeg[static_cast<size_t>(i)] == 0) {
      ready.insert(key_of(i));
    }
  }
  std::vector<int> order;
  order.reserve(static_cast<size_t>(n));
  while (!ready.empty()) {
    const int u = std::get<2>(*ready.begin());
    ready.erase(ready.begin());
    order.push_back(u);
    for (int v : succs[static_cast<size_t>(u)]) {
      if (--indeg[static_cast<size_t>(v)] == 0) {
        ready.insert(key_of(v));
      }
    }
  }
  if (static_cast<int>(order.size()) != n) {
    order.resize(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
      order[static_cast<size_t>(i)] = i;
    }
  }
  for (const sched_model::AdjacentPair& p : split_pairs) {
    auto it_second = std::find(order.begin(), order.end(), p.second);
    if (it_second != order.end()) {
      order.erase(it_second);
      auto it_first = std::find(order.begin(), order.end(), p.first);
      if (it_first != order.end()) {
        order.insert(it_first + 1, p.second);
      }
    }
  }
  return order;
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
    const std::vector<int> preferred_order =
        BuildCanonicalPreSched1PreferenceOrder(region.sched_block, b, facts, mm, split_pairs);

    auto violates_b0_prefix_skip = [&](absl::Span<const int> cand) -> bool {
      // Never place a `sched.c:3197-3214` hard-reg-source copy at index 0 of
      // block 0's scheduled region (unless index 0 already matched it), as GCC
      // would absorb it into the unscheduled prefix on forward replay.
      return b == 0 && !cand.empty() && cand[0] != 0 &&
             !IsSched1Block0PrefixAbsorbable(region.sched_block[0]) &&
             IsSched1Block0PrefixAbsorbable(region.sched_block[static_cast<size_t>(cand[0])]);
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

// Collects GCC 2.7.2 `reload1.c:6475-6493, 6583, 6631` (`emit_reload_insns`) and
// `config/mips/mips.md:842, 959, 986, 1285, 1335` output/input reload soft
// adjacency pairs and canonical pre-`sched2` preference moves for `block`.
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

  // 2. Cross-bank FPR->GPR output reloads (`reload1.c:6490, 6583`).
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
    if (!valid_dst_gpr || fpr < kMipsFirstFpr || fpr >= kMipsFirstCalleeSavedFpr ||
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
    if (prod < 0 || prod + 1 == mv) {
      continue;
    }
    add_adj(prod, mv);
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

  // 3. Proven spill-slot output reload stores (`reload1.c:6490, 6583`).
  for (int st = body_lo + 1; st < body_hi; ++st) {
    if (block[static_cast<size_t>(st)].kind != sched_model::Insn::Kind::kInsn) {
      continue;
    }
    const RtlExpr& sp = block[static_cast<size_t>(st)].pn.pattern;
    int base = -1;
    int64_t off = 0, sz = 0;
    if (!sp.IsSet() || !sp.SetSrc().IsHardReg() || sp.SetSrc().flags.integrated ||
        sp.SetDest().flags.in_struct || !ExtractStackBaseDispMem(sp.SetDest(), &base, &off, &sz) ||
        base != expected_base || !frame_slots.proven_reload_spill_offsets.contains(off) ||
        frame_slots.caller_save_offsets.contains(off)) {
      continue;
    }
    const int src_r = sp.SetSrc().RegNo();
    if (src_r < 2 || src_r >= kMipsHiRegno || info.use_pinned_regs.contains(src_r)) {
      continue;
    }
    int prod = -1;
    for (int k = st - 1; k >= body_lo; --k) {
      if (block[static_cast<size_t>(k)].kind != sched_model::Insn::Kind::kInsn) {
        break;
      }
      if (info.writes[static_cast<size_t>(k)].contains(src_r)) {
        const RtlExpr& pp = block[static_cast<size_t>(k)].pn.pattern;
        if (pp.IsSet() && pp.SetDest().IsHardReg() && !pp.SetDest().flags.integrated &&
            pp.SetDest().RegNo() == src_r && !pp.SetSrc().IsReg()) {
          prod = k;
        }
        break;
      }
      if (info.reads[static_cast<size_t>(k)].contains(src_r)) {
        break;
      }
    }
    if (prod >= 0 && prod + 1 < st) {
      add_adj(prod, st);
      MoveOrderElemAfter(preferred_order, st, prod);
    }
  }

  // 4. Input reloads feeding a unique consumer & operand-preorder canonicalization
  //    (`reload1.c:6475-6482`).
  struct InputReloadItem {
    int idx = -1;
    int reg = -1;
    bool is_output_sharing_cd = false;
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
    const bool is_proven_spill_load = is_sp_load &&
                                      frame_slots.proven_reload_spill_offsets.contains(off) &&
                                      !frame_slots.caller_save_offsets.contains(off);
    const bool is_plain_stack_reload =
        is_sp_load && !is_proven_spill_load && mm.CallUsed(rel_r) &&
        (frame_slots.min_prologue_save_off <= 0 || off < frame_slots.min_prologue_save_off) &&
        !frame_slots.caller_save_offsets.contains(off);
    const bool is_gpr_to_fpr_shape =
        rel_r >= kMipsFirstFpr && rel_r < kMipsFirstCalleeSavedFpr &&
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
    const bool is_cd_load = rel_r >= kMipsFirstFpr && rel_r < kMipsFirstCalleeSavedFpr &&
                            (rel_mode == RtlMachineMode::kSf || rel_mode == RtlMachineMode::kDf) &&
                            pat.SetSrc().op == RtlOp::kConstDouble;
    if (!is_proven_spill_load && !is_plain_stack_reload && !is_cs_mtc1 && !is_caller_mtc1 &&
        !is_cd_load) {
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
    if (cons_is_jump && (is_cs_mtc1 || is_caller_mtc1 || is_cd_load)) {
      continue;
    }
    const bool dead_after = IsHardRegSpanDeadAfter(info, block, cons, rel_r, rel_mode, mm);
    const bool cons_has_dead =
        HasRegDeadCoveringSpan(block[static_cast<size_t>(cons)].pn, rel_r, rel_mode, mm);
    const bool cons_writes_rel =
        !SetsAreDisjoint(info.writes[static_cast<size_t>(cons)], rel_words);
    if (is_proven_spill_load && !dead_after) {
      continue;
    }
    if (is_plain_stack_reload && (!dead_after || !cons_has_dead)) {
      continue;
    }
    if (is_cs_mtc1 && !dead_after && (cons - i > 2)) {
      continue;
    }
    if (is_caller_mtc1 && (cons <= i + 1 || (!dead_after && !cons_writes_rel))) {
      continue;
    }
    if (is_cd_load && !cons_writes_rel && !dead_after) {
      continue;
    }
    const int ord = FirstReadRegPreorderIndex(cpat, rel_words);
    input_groups[cons].push_back(InputReloadItem{
        .idx = i,
        .reg = rel_r,
        .is_output_sharing_cd = is_cd_load && cons_writes_rel,
        .preorder_ord = (ord > 0) ? ord : std::numeric_limits<int>::max(),
    });
  }

  for (auto& [cons, group] : input_groups) {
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
    for (size_t k = 0; k < movable.size(); ++k) {
      MoveOrderElemBefore(preferred_order, movable[k], cons);
      if (k + 1 < movable.size()) {
        add_adj(movable[k], movable[k + 1]);
      } else {
        add_adj(movable[k], cons);
      }
    }
  }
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
  // `sp -= frame_size`, GPR then FPR saves (`mips.c:4614-4720`), & `$fp = $sp`
  // (`mips.c:4587, 4891`, `sched.c:3191`).
  absl::btree_set<int> hoisted_prol;
  if (block_idx == 0 && body_lo < body_hi) {
    *out_excluded_prologue =
        sched_model::FindInterleavedPrologueSaveBodyIndices(block, info.bounds, block_idx, mm);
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

      int sp_dec_idx = -1;
      struct ProlSaveEntry {
        bool is_fpr = false;
        int64_t offset = 0;
        int idx = -1;
      };
      std::vector<ProlSaveEntry> prol_saves;
      for (int rel : *out_excluded_prologue) {
        const int idx = body_lo + rel;
        if (hoisted_prol.contains(idx)) {
          continue;
        }
        int tsize = 0;
        if (IsPrologueSpDecrement(block[static_cast<size_t>(idx)].pn.pattern, &tsize)) {
          sp_dec_idx = idx;
          hoisted_prol.insert(idx);
          continue;
        }
        int base = -1;
        int64_t off = 0, sz = 0;
        const RtlExpr& pat = block[static_cast<size_t>(idx)].pn.pattern;
        if (pat.IsSet() && ExtractStackBaseDispMem(pat.SetDest(), &base, &off, &sz)) {
          const bool is_fpr = pat.SetSrc().IsHardReg() && pat.SetSrc().RegNo() >= 32;
          prol_saves.push_back(ProlSaveEntry{.is_fpr = is_fpr, .offset = off, .idx = idx});
          hoisted_prol.insert(idx);
        }
      }
      // `mips.c:4614-4720`: GP register saves are emitted descending first,
      // followed by FP register saves descending.
      std::stable_sort(prol_saves.begin(), prol_saves.end(),
                       [](const ProlSaveEntry& a, const ProlSaveEntry& b) {
                         if (a.is_fpr != b.is_fpr) {
                           return !a.is_fpr && b.is_fpr;
                         }
                         return a.offset > b.offset;
                       });
      std::vector<int> prol_order;
      if (sp_dec_idx >= 0) {
        prol_order.push_back(sp_dec_idx);
      }
      for (const ProlSaveEntry& entry : prol_saves) {
        prol_order.push_back(entry.idx);
      }
      for (int i = body_lo; i < body_hi; ++i) {
        if (IsPrologueFpSetup(block[static_cast<size_t>(i)].pn.pattern)) {
          prol_order.push_back(i);
          hoisted_prol.insert(i);
        }
      }
      if (!prol_order.empty()) {
        for (int p : prol_order) {
          auto it = std::find(preferred_order->begin(), preferred_order->end(), p);
          if (it != preferred_order->end()) {
            preferred_order->erase(it);
          }
        }
        preferred_order->insert(preferred_order->begin() + body_lo + shift_hoist_count,
                                prol_order.begin(), prol_order.end());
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
        if (block[static_cast<size_t>(k)].kind == sched_model::Insn::Kind::kCall ||
            block[static_cast<size_t>(k)].kind == sched_model::Insn::Kind::kJump) {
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

  std::vector<std::vector<RtlPatternAndNotes>> parsed_blocks(out->rpo_blocks.size());
  for (size_t b = 0; b < out->rpo_blocks.size(); ++b) {
    const RtlBasicBlock& blk = out->rpo_blocks[b];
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
  const PostReloadFrameSlotClassification frame_slots =
      ClassifyPostReloadFrameSlots(*out, parsed_blocks, gp64, fp64);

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
      if (!bypass_safety_for_illegal_noop) {
        const bool safe = sched_model::PreservesPostReloadOrderSafety(
            target_region.sched_block, *inv_in_target, target_bounds.prologue_end,
            target_bounds.epilogue_begin, live_at_end, cfg_ctx.cfg_copy_pairs, facts_s2, mm,
            /*allow_pure_reader_reg_dead_transfer=*/false, cfg_ctx.stack_layout,
            target_excluded_prologue);
        if (!safe) {
          return false;
        }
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
    const bool rep_ach =
        rep_view.core_insns.size() > 1 &&
        sched_model::IsAchievable(rep_view.core_insns, rep_view.facts_s1, ctx.mm,
                                  sched_model::Phase::kSched1, rep_view.live_at_end_s1);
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
      if (nxt_view.core_insns.size() > 1 &&
          sched_model::IsAchievable(nxt_view.core_insns, nxt_view.facts_s1, ctx.mm,
                                    sched_model::Phase::kSched1, nxt_view.live_at_end_s1)) {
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
    const bool is_ach_cand =
        cand_view.core_insns.size() > 1 &&
        sched_model::IsAchievable(cand_view.core_insns, cand_view.facts_s1, ctx.mm,
                                  sched_model::Phase::kSched1, cand_view.live_at_end_s1);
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
    for (int descent = 0; descent < 2; ++descent) {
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
    const bool cand_ach =
        sched_model::IsAchievable(cand_view.core_insns, cand_view.facts_s1, ctx.mm,
                                  sched_model::Phase::kSched1, cand_view.live_at_end_s1);
    if (cand_ach && TryCommitAchievableSched1Candidate(ctx, cand_in_base, cand_seq,
                                                       strict_safety_ok, out_blk)) {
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
  if (cand_view.core_insns.size() <= 1 ||
      !sched_model::IsAchievable(cand_view.core_insns, cand_view.facts_s1, ctx.mm,
                                 sched_model::Phase::kSched1, cand_view.live_at_end_s1)) {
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
  // deleted no-op self-move (`sched.c:4803-4818`), keep it untouched!
  const std::optional<std::vector<int>> inverted_reg_dead_seed =
      sched_model::BuildInvertedRegDeadSeedOrderInBase(base_region.sched_block, prologue_end,
                                                       epilogue_begin, facts_s2, mm);
  const bool base_ach =
      sched_model::IsAchievable(base_view.core_insns, base_view.facts_s1, mm,
                                sched_model::Phase::kSched1, base_view.live_at_end_s1);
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
      return true;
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

  bool has_displaced_integrated_b0_arg = false;
  if (b == 0) {
    for (int rel : sched_model::CollectDisplacedBlock0EntryArgCopyBodyIndices(
             base_body, base_view, proj_ctx.excluded_prologue_body_indices, mm, fp_needed)) {
      const RtlExpr& pat = base_body[static_cast<size_t>(rel)].pn.pattern;
      if (pat.op == RtlOp::kSet && pat.children.size() == 2 &&
          ((pat.SetDest().op == RtlOp::kReg && pat.SetDest().flags.integrated) ||
           pat.SetDest().op == RtlOp::kMem)) {
        has_displaced_integrated_b0_arg = true;
        break;
      }
    }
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
    if (has_displaced_integrated_b0_arg) {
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

// Mirrors `caller-save.c:410-411, 568-615` (`restore_referenced_regs`):
// post-call caller-save restores are emitted immediately in front of the first
// post-call instruction that references the restored hard register (in
// ascending hard-register order when multiple restores share a consumer).
// Re-sinks any `sched2`-hoisted caller-save restore
// (`cfg_ctx.stack_layout.caller_save_slot_offsets`) immediately before its
// first consumer (and canonicalizes contiguous input reloads per
// `reload1.c:6476-6482`) strictly gated on:
//   (a) exact forward `sched_model::Schedule(..., Phase::kSched2)` replay
//       against `target_blk`,
//   (b) `PreservesPostReloadOrderSafety` (for caller-save re-sinking), AND
//   (c) `IsAchievable(ProjectPostReloadBlockToSched1View(Q_cand), kSched1)`.
void SinkCallerSaveRestoresIfVerified(RtlBasicBlock* out_blk, const RtlBasicBlock& target_blk,
                                      size_t b, const sched_model::MachineModel& mm,
                                      const sched_model::RegFacts& facts_s2,
                                      const sched_model::CfgSched1Context& cfg_ctx,
                                      const RtlControlFlowGraph& live_cfg) {
  if (cfg_ctx.stack_layout.caller_save_slot_offsets.empty()) {
    return;
  }
  const sched_model::ParsedSchedRegion base_region =
      sched_model::ParseBlockForSchedModel(*out_blk, b, sched_model::Phase::kSched2);
  const sched_model::ParsedSchedRegion target_region =
      sched_model::ParseBlockForSchedModel(target_blk, b, sched_model::Phase::kSched2);
  if (!base_region.valid || !target_region.valid || base_region.has_mid_block_loop_barrier ||
      target_region.has_mid_block_loop_barrier) {
    return;
  }
  const int n = static_cast<int>(base_region.sched_block.size());
  if (n <= 2 || static_cast<int>(target_region.sched_block.size()) != n) {
    return;
  }
  const sched_model::PostReloadBodyBounds bounds =
      sched_model::FindPostReloadBodyBounds(base_region.sched_block, b);
  const int prologue_end = bounds.prologue_end;
  const int epilogue_begin = bounds.epilogue_begin;
  const int body_len = epilogue_begin - prologue_end;
  if (body_len <= 1) {
    return;
  }

  absl::btree_set<int> live_at_end_s2;
  for (int succ : out_blk->successors) {
    if (const auto it = live_cfg.sideband.basic_block_live_at_start.find(succ);
        it != live_cfg.sideband.basic_block_live_at_start.end()) {
      live_at_end_s2.insert(it->second.begin(), it->second.end());
    }
  }
  sched_model::Sched1ProjectionContext proj_ctx =
      sched_model::BuildSched1ProjectionContextForBlock(b, cfg_ctx);
  proj_ctx.allow_post_call_combine_regs_split = false;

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
        u_insn.kind != sched_model::Insn::Kind::kInsn || !r_insn.pn.reg_notes.empty()) {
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

  auto insn_key = [](const sched_model::Insn& insn) {
    std::string k = insn.pn.pattern.ToSexprString();
    if (insn.pn.has_explicit_call_fusage) {
      k.push_back('|');
      for (const RtlExpr& e : insn.pn.call_fusage) {
        k.append(e.ToSexprString());
        k.push_back(';');
      }
    }
    return k;
  };
  std::vector<std::string> target_keys(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) {
    target_keys[static_cast<size_t>(i)] =
        insn_key(target_region.sched_block[static_cast<size_t>(i)]);
  }

  std::vector<int> cur_in_base(static_cast<size_t>(n));
  std::iota(cur_in_base.begin(), cur_in_base.end(), 0);
  std::vector<sched_model::Insn> cur_seq = base_region.sched_block;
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

    const absl::btree_set<int> cand_excl =
        sched_model::FindInterleavedPrologueSaveBodyIndices(cand_seq, bounds, b, mm);
    if (check_order_safety &&
        !sched_model::PreservesPostReloadOrderSafety(
            base_region.sched_block, cand_in_base, prologue_end, epilogue_begin, live_at_end_s2,
            cfg_ctx.cfg_copy_pairs, facts_s2, mm,
            /*allow_pure_reader_reg_dead_transfer=*/false, cfg_ctx.stack_layout, cand_excl)) {
      return false;
    }
    const sched_model::DepGraph g_s2 =
        sched_model::Analyze(cand_seq, facts_s2, mm, sched_model::Phase::kSched2);
    const sched_model::ScheduleResult sr_s2 = sched_model::Schedule(
        cand_seq, g_s2, facts_s2, mm, sched_model::Phase::kSched2, live_at_end_s2);
    if (static_cast<int>(sr_s2.order.size()) != n) {
      return false;
    }
    for (int pos = 0; pos < n; ++pos) {
      if (insn_key(cand_seq[static_cast<size_t>(sr_s2.order[static_cast<size_t>(pos)])]) !=
          target_keys[static_cast<size_t>(pos)]) {
        return false;
      }
    }

    std::vector<sched_model::Insn> cand_body;
    cand_body.reserve(static_cast<size_t>(body_len));
    for (int pos = prologue_end; pos < epilogue_begin; ++pos) {
      sched_model::Insn insn = cand_seq[static_cast<size_t>(pos)];
      insn.luid = pos - prologue_end;
      cand_body.push_back(std::move(insn));
    }
    sched_model::Sched1ProjectionContext cand_ctx = proj_ctx;
    cand_ctx.excluded_prologue_body_indices = cand_excl;
    const sched_model::Sched1ProjectionView cand_view =
        sched_model::ProjectPostReloadBlockToSched1View(cand_body, mm, live_at_end_s2, cand_ctx);
    if (cand_view.core_insns.size() > 1 &&
        !sched_model::IsAchievable(cand_view.core_insns, cand_view.facts_s1, mm,
                                   sched_model::Phase::kSched1, cand_view.live_at_end_s1)) {
      return false;
    }
    cur_in_base = std::move(cand_in_base);
    cur_seq = std::move(cand_seq);
    changed = true;
    return true;
  };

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
    // `reload1.c:1906` (`save_call_clobbered_regs`) runs strictly BEFORE
    // `reload1.c:1938, 5641` (`reload_as_needed` / `emit_reload_insns`), so
    // any caller-save restore for `first_stop` precedes `first_stop`'s
    // contiguous input reload(s).
    int target = first_stop;
    while (target > i + 1 && match_input_reload_for_user(cur_seq[static_cast<size_t>(target - 1)],
                                                         cur_seq[static_cast<size_t>(first_stop)],
                                                         nullptr, nullptr)) {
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
    // feeding `first_stop` (so `sched2` hoisted the input reload past the
    // caller-save restore), float `i` back ahead of those input reloads.
    if (target == i + 1) {
      int float_pos = i;
      while (float_pos > prologue_end &&
             match_input_reload_for_user(cur_seq[static_cast<size_t>(float_pos - 1)],
                                         cur_seq[static_cast<size_t>(first_stop)], nullptr,
                                         nullptr)) {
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
      std::vector<int> sink_restore_cand(static_cast<size_t>(n));
      std::iota(sink_restore_cand.begin(), sink_restore_cand.end(), 0);
      std::rotate(sink_restore_cand.begin() + i, sink_restore_cand.begin() + i + 1,
                  sink_restore_cand.begin() + target);
      try_candidate_order(sink_restore_cand);
    }
  }

  // `reload1.c:6476-6482` (`other_input_reload_insns` emitted before
  // `input_reload_insns[j]`): canonicalize adjacent independent non-constant
  // input reloads feeding the same consumer `u` into ascending operand preorder
  // (`FirstReadRegPreorderIndex`) when verified against `kSched2` replay and
  // `IsAchievable(kSched1)`.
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

  if (changed) {
    ApplyReorderedSchedRegion(out_blk, base_region, cur_in_base);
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
  const sched_model::ParsedSchedRegion base_region =
      sched_model::ParseBlockForSchedModel(*out_blk, b, sched_model::Phase::kSched2);
  const sched_model::ParsedSchedRegion target_region =
      sched_model::ParseBlockForSchedModel(target_blk, b, sched_model::Phase::kSched2);
  if (!base_region.valid || !target_region.valid || base_region.has_mid_block_loop_barrier ||
      target_region.has_mid_block_loop_barrier) {
    return;
  }
  const int n = static_cast<int>(base_region.sched_block.size());
  if (n <= 2 || static_cast<int>(target_region.sched_block.size()) != n) {
    return;
  }
  const sched_model::PostReloadBodyBounds bounds =
      sched_model::FindPostReloadBodyBounds(base_region.sched_block, b);
  const int prologue_end = bounds.prologue_end;
  const int epilogue_begin = bounds.epilogue_begin;
  const int body_len = epilogue_begin - prologue_end;
  if (body_len <= 1) {
    return;
  }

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

  absl::btree_set<int> live_at_end_s2;
  for (int succ : out_blk->successors) {
    if (const auto it = live_cfg.sideband.basic_block_live_at_start.find(succ);
        it != live_cfg.sideband.basic_block_live_at_start.end()) {
      live_at_end_s2.insert(it->second.begin(), it->second.end());
    }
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
        const int start_r = in_gr ? 2 : 32;
        const int step = in_gr ? 1 : std::max(1, mm.HardRegNRegs(32, elem.children[0].mode));
        for (int r = start_r; r < hr; r += step) {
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

  auto insn_key = [](const sched_model::Insn& insn) {
    std::string k = insn.pn.pattern.ToSexprString();
    if (insn.pn.has_explicit_call_fusage) {
      k.push_back('|');
      for (const RtlExpr& e : insn.pn.call_fusage) {
        k.append(e.ToSexprString());
        k.push_back(';');
      }
    }
    return k;
  };
  std::vector<std::string> target_keys(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) {
    target_keys[static_cast<size_t>(i)] =
        insn_key(target_region.sched_block[static_cast<size_t>(i)]);
  }
  sched_model::Sched1ProjectionContext proj_ctx =
      sched_model::BuildSched1ProjectionContextForBlock(b, cfg_ctx);
  proj_ctx.allow_post_call_combine_regs_split = false;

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
      if (blocked) {
        break;
      }
    }
    if (blocked) {
      continue;
    }

    std::vector<int> cand_in_base;
    cand_in_base.reserve(static_cast<size_t>(n));
    for (int i = 0; i < prologue_end; ++i) {
      cand_in_base.push_back(i);
    }
    for (int i = prologue_end; i <= last_p; ++i) {
      if (!seed_set.contains(i)) {
        cand_in_base.push_back(i);
      }
    }
    for (int i = prologue_end; i < last_p; ++i) {
      if (seed_set.contains(i)) {
        cand_in_base.push_back(i);
      }
    }
    for (int i = last_p + 1; i < n; ++i) {
      cand_in_base.push_back(i);
    }

    std::vector<sched_model::Insn> cand_seq;
    cand_seq.reserve(static_cast<size_t>(n));
    for (int pos = 0; pos < n; ++pos) {
      sched_model::Insn insn =
          base_region.sched_block[static_cast<size_t>(cand_in_base[static_cast<size_t>(pos)])];
      insn.luid = pos;
      cand_seq.push_back(std::move(insn));
    }

    absl::btree_map<int, absl::btree_set<int>> cand_missing;
    if (compute_missing_barriers(cand_seq, &cand_missing) >= base_missing_count) {
      continue;
    }

    const absl::btree_set<int> cand_excl =
        sched_model::FindInterleavedPrologueSaveBodyIndices(cand_seq, bounds, b, mm);
    if (!sched_model::PreservesPostReloadOrderSafety(
            base_region.sched_block, cand_in_base, prologue_end, epilogue_begin, live_at_end_s2,
            cfg_ctx.cfg_copy_pairs, facts_s2, mm,
            /*allow_pure_reader_reg_dead_transfer=*/false, cfg_ctx.stack_layout, cand_excl)) {
      continue;
    }

    const sched_model::DepGraph g_s2 =
        sched_model::Analyze(cand_seq, facts_s2, mm, sched_model::Phase::kSched2);
    const sched_model::ScheduleResult sr_s2 = sched_model::Schedule(
        cand_seq, g_s2, facts_s2, mm, sched_model::Phase::kSched2, live_at_end_s2);
    if (static_cast<int>(sr_s2.order.size()) != n) {
      continue;
    }
    bool replay_ok = true;
    for (int pos = 0; pos < n; ++pos) {
      if (insn_key(cand_seq[static_cast<size_t>(sr_s2.order[static_cast<size_t>(pos)])]) !=
          target_keys[static_cast<size_t>(pos)]) {
        replay_ok = false;
        break;
      }
    }
    if (!replay_ok) {
      continue;
    }

    std::vector<sched_model::Insn> cand_body;
    cand_body.reserve(static_cast<size_t>(body_len));
    for (int pos = prologue_end; pos < epilogue_begin; ++pos) {
      sched_model::Insn insn = cand_seq[static_cast<size_t>(pos)];
      insn.luid = pos - prologue_end;
      cand_body.push_back(std::move(insn));
    }
    sched_model::Sched1ProjectionContext cand_ctx = proj_ctx;
    cand_ctx.excluded_prologue_body_indices = cand_excl;
    const sched_model::Sched1ProjectionView cand_view =
        sched_model::ProjectPostReloadBlockToSched1View(cand_body, mm, live_at_end_s2, cand_ctx);
    const bool s1_ach =
        cand_view.core_insns.size() <= 1 ||
        sched_model::IsAchievable(cand_view.core_insns, cand_view.facts_s1, mm,
                                  sched_model::Phase::kSched1, cand_view.live_at_end_s1);
    if (s1_ach) {
      ApplyReorderedSchedRegion(out_blk, base_region, cand_in_base);
      return;
    }
    if (!fallback_cand.has_value()) {
      fallback_cand = std::move(cand_in_base);
    }
  }
  if (fallback_cand.has_value()) {
    ApplyReorderedSchedRegion(out_blk, base_region, *fallback_cand);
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

  std::optional<RtlControlFlowGraph> pre_live_cfg;
  std::optional<sched_model::CfgSched1Context> pre_cfg_ctx;

  for (size_t b = 0; b < out->rpo_blocks.size(); ++b) {
    if (TrySelectSched1AchievablePreimageForBlock(&out->rpo_blocks[b], scheduled_cfg.rpo_blocks[b],
                                                  b, mm, facts_s2, cfg_ctx, live_cfg)) {
      SinkCallerSaveRestoresIfVerified(&out->rpo_blocks[b], scheduled_cfg.rpo_blocks[b], b, mm,
                                       facts_s2, cfg_ctx, live_cfg);
      SinkPreScratchDeadChainsIfVerified(&out->rpo_blocks[b], scheduled_cfg.rpo_blocks[b], b, mm,
                                         facts_s2, cfg_ctx, live_cfg);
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
        SinkCallerSaveRestoresIfVerified(&fallback_blk, scheduled_cfg.rpo_blocks[b], b, mm,
                                         facts_s2, *pre_cfg_ctx, *pre_live_cfg);
        SinkPreScratchDeadChainsIfVerified(&fallback_blk, scheduled_cfg.rpo_blocks[b], b, mm,
                                           facts_s2, *pre_cfg_ctx, *pre_live_cfg);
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
        SinkCallerSaveRestoresIfVerified(&out->rpo_blocks[b], scheduled_cfg.rpo_blocks[b], b, mm,
                                         facts_s2, cfg_ctx, live_cfg);
        SinkPreScratchDeadChainsIfVerified(&out->rpo_blocks[b], scheduled_cfg.rpo_blocks[b], b, mm,
                                           facts_s2, cfg_ctx, live_cfg);
        solved_from_pre = true;
      } else if (pre_unsched_cfg != nullptr &&
                 pre_unsched_cfg->rpo_blocks.size() == out->rpo_blocks.size() &&
                 pre_unsched_cfg->rpo_blocks[b].instructions != out->rpo_blocks[b].instructions) {
        RtlBasicBlock fallback_blk = pre_unsched_cfg->rpo_blocks[b];
        if (TrySelectSched1AchievablePreimageForBlock(
                &fallback_blk, scheduled_cfg.rpo_blocks[b], b, mm, facts_s2, *pre_cfg_ctx,
                *pre_live_cfg, /*allow_moved_store_load_equiv_invalidation=*/true) &&
            fallback_replays_s2(fallback_blk)) {
          SinkCallerSaveRestoresIfVerified(&fallback_blk, scheduled_cfg.rpo_blocks[b], b, mm,
                                           facts_s2, *pre_cfg_ctx, *pre_live_cfg);
          SinkPreScratchDeadChainsIfVerified(&fallback_blk, scheduled_cfg.rpo_blocks[b], b, mm,
                                             facts_s2, *pre_cfg_ctx, *pre_live_cfg);
          out->rpo_blocks[b] = std::move(fallback_blk);
          solved_from_pre = true;
        }
      }
    }
    if (!solved_from_pre) {
      SinkCallerSaveRestoresIfVerified(&out->rpo_blocks[b], scheduled_cfg.rpo_blocks[b], b, mm,
                                       facts_s2, cfg_ctx, live_cfg);
      SinkPreScratchDeadChainsIfVerified(&out->rpo_blocks[b], scheduled_cfg.rpo_blocks[b], b, mm,
                                         facts_s2, cfg_ctx, live_cfg);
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

// Aligns synthetic `(set (reg:DI dh) (reg:DI dh)) (REG_RETVAL)` no-op moves
// restored by `RestoreSched2PreScheduleDeletedNoopMoves` (`reload1.c`/`sched.c:4803-4821`)
// when `sched1` scheduled an independent insn between the last `REG_NO_CONFLICT`
// subword set and the `REG_RETVAL` no-op (`sched.c:schedule_block`). Moving a
// synthetic no-op self-move across independent insns that do not touch `dh` is
// invisible to `sched2`/`reload`/`local-alloc` and restores exact `kSched1` placement.
void AlignRestoredNoConflictRetvalNoopsForSched1(RtlControlFlowGraph* out,
                                                 const CompilationProfile& profile) {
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
  const sched_model::CfgSched1Context cfg_ctx =
      sched_model::ComputeCfgSched1Context(*out, live_cfg, mm);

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
    const std::vector<int> s1_order = sched_model::ScheduleSched1ViewCoreOrder(view, mm);
    if (static_cast<int>(s1_order.size()) != num_core) {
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

    // Verify `s1_order` preserves every non-synthetic-`REG_RETVAL` core insn in
    // its exact original relative order and only shifts synthetic `REG_RETVAL`
    // no-op moves across independent insns.
    int expected_real = 0;
    while (expected_real < num_core && synth_retval_core_dh.contains(expected_real)) {
      ++expected_real;
    }
    bool only_synth_moved = true;
    absl::btree_map<int, std::vector<int>> insert_before_base_si;
    std::vector<int> insert_at_body_end;
    absl::btree_set<int> moved_base_sis;
    for (size_t pos = 0; pos < s1_order.size(); ++pos) {
      const int ci = s1_order[pos];
      if (!synth_retval_core_dh.contains(ci)) {
        if (ci != expected_real) {
          only_synth_moved = false;
          break;
        }
        ++expected_real;
        while (expected_real < num_core && synth_retval_core_dh.contains(expected_real)) {
          ++expected_real;
        }
        continue;
      }
      const int rv_si = prologue_end + view.core_to_orig_index[static_cast<size_t>(ci)];
      int next_non_rv_si = epilogue_begin;
      for (size_t q = pos + 1; q < s1_order.size(); ++q) {
        if (!synth_retval_core_dh.contains(s1_order[q])) {
          next_non_rv_si = prologue_end + view.core_to_orig_index[static_cast<size_t>(s1_order[q])];
          break;
        }
      }
      if (next_non_rv_si <= rv_si) {
        only_synth_moved = false;
        break;
      }
      const int dh = synth_retval_core_dh[ci];
      for (int mid = rv_si + 1; mid < next_non_rv_si; ++mid) {
        const sched_model::Insn& minsn = region.sched_block[static_cast<size_t>(mid)];
        if (minsn.kind == sched_model::Insn::Kind::kCall ||
            minsn.kind == sched_model::Insn::Kind::kJump || minsn.pn.pattern.ContainsReg(dh) ||
            minsn.pn.pattern.ContainsReg(dh + 1)) {
          only_synth_moved = false;
          break;
        }
      }
      if (!only_synth_moved) {
        break;
      }
      moved_base_sis.insert(rv_si);
      if (next_non_rv_si < epilogue_begin) {
        insert_before_base_si[next_non_rv_si].push_back(rv_si);
      } else {
        insert_at_body_end.push_back(rv_si);
      }
    }
    if (!only_synth_moved || moved_base_sis.empty()) {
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
    if (min_gpr_spill_reg >= 2) {
      std::vector<ParsedBlockInsn> cross_work = parsed_insns;
      if (RestoreCrossBankReloadSpillRoundRobinOrder(live_cfg, b, gp64, fp64, min_gpr_spill_reg,
                                                     frame_slots.proven_reload_spill_offsets,
                                                     use_pinned_regs, facts_s2, mm, &cross_work)) {
        RtlBasicBlock cand_blk;
        if (build_and_verify_s2(cross_work, &cand_blk)) {
          blk = std::move(cand_blk);
          parsed_insns = std::move(cross_work);
        }
      }
    }
    std::vector<ParsedBlockInsn> work_insns = parsed_insns;
    if (RestoreRoundRobinFpReloadGroupOrder(facts_s2, mm, &ever_used_fprs, &work_insns)) {
      RtlBasicBlock cand_blk;
      if (build_and_verify_s2(work_insns, &cand_blk)) {
        blk = std::move(cand_blk);
        parsed_insns = std::move(work_insns);
      }
    }
    if (RestoreRoundRobinTwoRegFpSpillOrder(
            live_cfg, b, gp64, fp64, frame_slots.proven_reload_spill_offsets, facts_s2, mm,
            [&](const std::vector<ParsedBlockInsn>& cand) {
              return build_and_verify_s2(cand, nullptr);
            },
            &parsed_insns)) {
      RtlBasicBlock cand_blk;
      if (build_and_verify_s2(parsed_insns, &cand_blk)) {
        blk = std::move(cand_blk);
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
  auto restore_pre_sched_noops = [&]() {
    if (flags.opt_level > 0 && flags.RunsSched2() &&
        (input_pass == RtlPassKind::kSched2 || input_pass == RtlPassKind::kGreg)) {
      RestoreSched2PreScheduleDeletedNoopMoves(out, profile);
      if (flags.RunsSched1()) {
        AlignRestoredNoConflictRetvalNoopsForSched1(out, profile);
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
