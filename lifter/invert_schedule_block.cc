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
#include <tuple>
#include <utility>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "core/compiler_flags.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "lifter/mips_idiom_utils.h"
#include "lifter/mips_reg_alloc_common.h"
#include "lifter/pipeline_search.h"
#include "lifter/post_reload_noop_move_model.h"
#include "lifter/reconstruct_hard_reg_liveness.h"
#include "lifter/rtl_cfg_utils.h"
#include "lifter/rtl_liveness.h"
#include "lifter/sched_model.h"
#include "lifter/sched_post_reload_bounds.h"
#include "lifter/stack_frame_slot_classifier.h"

namespace rom_nom_nom::lifter {
namespace {

// Architectural MIPS hard register numbers used in `mips.c` prologue/epilogue
// generation (`GP_ARG_FIRST..GP_ARG_LAST`, `MIPS_TEMP1_REGNUM`,
// `MIPS_TEMP2_REGNUM`, `STACK_POINTER_REGNUM`, `FRAME_POINTER_REGNUM`,
// `GP_REG_FIRST + 31`).
constexpr int kMipsFirstArgGpr = 4;
constexpr int kMipsLastArgGpr = 7;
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

bool IsPrologueSpDecrement(const RtlExpr& pat, int* out_tsize) {
  return IsSmallPrologueSpDecrement(pat, out_tsize) || IsLargePrologueSpDecrement(pat);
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
  bool is_ior_lo = false;
  return MatchLargeFrameTempConstLoad(pat, regno, &is_ior_lo, out_val) && !is_ior_lo;
}

bool MatchRegIorConstInt(const RtlExpr& pat, int regno, int64_t* out_lo) {
  bool is_ior_lo = false;
  return MatchLargeFrameTempConstLoad(pat, regno, &is_ior_lo, out_lo) && is_ior_lo;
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
    std::vector<std::string> old_block_label(num_blocks);
    std::vector<std::string> new_block_label(num_blocks);
    std::vector<std::string> label_remap;
    label_remap.reserve(num_blocks * 2);
    size_t old_idx = 0;
    size_t new_idx = 0;
    for (size_t b = 0; b < num_blocks; ++b) {
      if (old_emits[b]) {
        old_block_label[b] = "L" + std::to_string(old_idx++);
        new_block_label[b] = "L" + std::to_string(new_idx);
        label_remap.push_back("L" + std::to_string(new_idx++));
      } else if (new_emits[b]) {
        new_block_label[b] = "L" + std::to_string(new_idx++);
      }
      if (!cfg->rpo_blocks[b].addr_vec_targets.empty()) {
        ++old_idx;
        label_remap.push_back("L" + std::to_string(new_idx++));
      }
    }
    // CFGs from `DematerializeToCfg` / `BuildCanonicalCfgFromRtlDump` strip
    // `has_label` for `pass != kRtl` even though their `L0, L1, ...` numbering
    // already accounts for `CODE_LABEL`s on fall-through/empty blocks. Skip
    // remapping when existing jump targets already follow `new_emits` numbering.
    size_t matches_old = 0;
    size_t matches_new = 0;
    for (size_t b = 0; b < num_blocks; ++b) {
      const RtlBasicBlock& blk = cfg->rpo_blocks[b];
      if (!ends_with_jump[b] || !blk.addr_vec_targets.empty() || blk.successors.empty() ||
          blk.instructions.empty()) {
        continue;
      }
      size_t target_b = blk.successors[0];
      if (blk.successors.size() >= 2 && blk.successors[0] == b + 1) {
        target_b = blk.successors[1];
      }
      if (target_b >= num_blocks || old_block_label[target_b] == new_block_label[target_b]) {
        continue;
      }
      auto parsed = ParsePatternAndNotes(blk.instructions.back());
      if (!parsed.ok()) continue;
      std::string ref_label;
      parsed->pattern.Visit([&](const RtlExpr& node) {
        if (ref_label.empty() && node.op == RtlOp::kLabelRef && !node.str_val.empty()) {
          ref_label = node.str_val;
        }
      });
      if (ref_label.empty()) continue;
      if (ref_label == new_block_label[target_b]) {
        ++matches_new;
      } else if (ref_label == old_block_label[target_b]) {
        ++matches_old;
      }
    }
    if (matches_new > 0 && matches_old == 0) {
      return;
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

// Mirrors `sched.c:1669-1681, 2026-2027` (`sched_analyze_insn` ->
// `sched_analyze_1`) and `rtlanal.c:1035-1070` (`note_stores`): returns true
// iff `pat` is a bare `(clobber <reg>)` (unwrapping `subreg`/`strict_low_part`),
// which creates write dependencies solely on the clobbered register span rather
// than acting as a global scheduling barrier (unlike `(clobber (mem ...))` or
// `(clobber (scratch ...))`).
bool IsStandaloneRegClobberPattern(const RtlExpr& pat) {
  if (pat.op != RtlOp::kClobber || pat.children.size() != 1) {
    return false;
  }
  const RtlExpr* dest = &pat.children[0];
  while (dest->op == RtlOp::kSubreg || dest->op == RtlOp::kStrictLowPart) {
    if (dest->children.empty()) {
      return false;
    }
    dest = &dest->children[0];
  }
  return dest->IsReg();
}

// Builds an exact `n x n` GCC 2.7.2 `sched.c:1658-2273` (`sched_analyze`)
// post-reload dependence matrix (`has_dep[a][b]` iff `a < b` and either `b`
// directly depends on `a` in `sched_model::Analyze(..., Phase::kSched2)` or
// `a`/`b` is a non-schedulable barrier/control instruction).
std::vector<std::vector<bool>> BuildSched2HazardMatrix(const std::vector<ParsedBlockInsn>& insns,
                                                       const sched_model::RegFacts& facts_s2,
                                                       const sched_model::MachineModel& mm,
                                                       bool allow_reg_clobber_bypass = false) {
  const size_t n = insns.size();
  std::vector<std::vector<bool>> has_dep(n, std::vector<bool>(n, false));
  if (n <= 1) {
    return has_dep;
  }
  auto is_barrier_op = [allow_reg_clobber_bypass](const ParsedBlockInsn& insn) {
    const RtlExpr& pat = insn.parsed.pattern;
    const RtlOp op = pat.op;
    // Mirrors `sched.c:1658-1735, 2026-2027` (`sched_analyze_insn` ->
    // `sched_analyze_1`) and `rtlanal.c:1035-1070` (`note_stores`): a bare
    // `(clobber (reg ...))` (such as an `optabs.c:2485-2525` `REG_LIBCALL`
    // multi-word clobber) is a write hazard solely on the clobbered register
    // span (already captured in `g.log_links` via `sched_model::Analyze`),
    // not a global scheduling barrier. Non-register clobbers (e.g.,
    // `(clobber (mem ...))` or `(clobber (scratch ...))`) remain barriers.
    const bool is_reg_clobber = allow_reg_clobber_bypass && IsStandaloneRegClobberPattern(pat);
    return insn.has_side_effects || op == RtlOp::kCodeLabel || op == RtlOp::kBarrier ||
           op == RtlOp::kAddrVec || op == RtlOp::kAddrDiffVec || op == RtlOp::kNote ||
           op == RtlOp::kUse || (op == RtlOp::kClobber && !is_reg_clobber) ||
           op == RtlOp::kSequence || op == RtlOp::kAsmOperands || op == RtlOp::kUnspecVolatile ||
           ContainsCallInExpr(pat) || IsJumpOrReturnExpr(pat);
  };

  std::vector<sched_model::Insn> model_block;
  model_block.reserve(n);
  std::vector<bool> barrier(n, false);
  std::vector<sched_model::LibcallScopeEntry> open_libcall_is_const_call;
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
    if (ContainsCallInExpr(mi.pn.pattern)) {
      mi.kind = sched_model::Insn::Kind::kCall;
    } else if (IsJumpOrReturnExpr(mi.pn.pattern)) {
      mi.kind = sched_model::Insn::Kind::kJump;
    } else {
      mi.kind = sched_model::Insn::Kind::kInsn;
    }
    sched_model::UpdateConstCallAndLibcallStack(&mi, &open_libcall_is_const_call);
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
        if (insns[k].read_regs.contains(w) || (ContainsCallInExpr(insns[k].parsed.pattern) &&
                                               CallInsnReadsArgReg(insns[k], w, gp64, fp64))) {
          return false;
        }
        if (insns[k].write_regs.contains(w) ||
            (ContainsCallInExpr(insns[k].parsed.pattern) && IsMipsCallerSavableHardReg(w))) {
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
        ContainsCallInExpr(cpat) || IsJumpOrReturnExpr(cpat)) {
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
    if (!g1_cpat.IsSet() || g1_cpat.SetSrc().IsReg() || ContainsCallInExpr(g1_cpat) ||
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
      if (ContainsCallInExpr(insns[k].parsed.pattern) ||
          IsJumpOrReturnExpr(insns[k].parsed.pattern)) {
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
// order on MIPS). When `sched2` schedules two independent FP output-reload
// groups `[g1_start, g1_end)` (using `r1`) and `[g2_start, g2_end)` (using
// `r2`) — either cross-bank GPR moves or proven stack spill-slot stores — out
// of round-robin order (`r2 < r1`) before either spill reg has been used
// earlier in the function, rotate `G2` ahead of `G1` when no strict order
// hazard prevents it. Note: `sched.c:3764` (`reload_completed == 1`) does not
// rewrite `REG_DEAD` notes during `sched2`, so Stage 3 leaves `REG_DEAD` notes
// untouched (any pure-reader `REG_DEAD` inversion is handled by Stage 2).
bool RestoreRoundRobinFpReloadGroupOrder(const RtlControlFlowGraph& cfg, bool gp64,
                                         const absl::btree_set<int64_t>& proven_spill_offsets,
                                         const sched_model::RegFacts& facts_s2,
                                         const sched_model::MachineModel& mm,
                                         absl::btree_set<int>* ever_used_fprs,
                                         std::vector<ParsedBlockInsn>* insns_ptr) {
  auto& insns = *insns_ptr;
  const int expected_base = cfg.sideband.frame_pointer_needed ? kMipsFpRegno : kMipsSpRegno;
  auto match_fp_reload_out_mv = [&](const ParsedBlockInsn& insn, int* out_fpr) {
    const RtlExpr& mv = insn.parsed.pattern;
    if (!mv.IsSet() || mv.children.size() != 2 || !mv.SetSrc().IsHardReg() ||
        mv.SetSrc().flags.integrated || mv.SetSrc().mode != mv.SetDest().mode ||
        (mv.SetSrc().mode != RtlMachineMode::kSf && mv.SetSrc().mode != RtlMachineMode::kDf)) {
      return false;
    }
    const int src_fpr = mv.SetSrc().RegNo();
    if (src_fpr < 32 || src_fpr >= 52 || HasRegDeadNoteFor(insn, src_fpr)) {
      return false;
    }
    const RtlExpr& dst = mv.SetDest();
    if (dst.IsHardReg() && !dst.flags.integrated && dst.RegNo() >= 2 && dst.RegNo() < 32) {
      *out_fpr = src_fpr;
      return true;
    }
    int base = -1;
    int64_t off = 0, sz = 0;
    if (ExtractStackBaseDispMem(dst, &base, &off, &sz) && base == expected_base &&
        ResolveProvenBigEndianSpillOffset(off, sz, proven_spill_offsets, gp64).has_value()) {
      *out_fpr = src_fpr;
      return true;
    }
    return false;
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
    if (out_idx == 0 || !match_fp_reload_out_mv(insns[out_idx], &fpr)) {
      return false;
    }
    size_t prod_idx = out_idx - 1;
    while (prod_idx > 0 && is_any_prologue_gpr_save(insns[prod_idx])) {
      --prod_idx;
    }
    const RtlExpr& prod = insns[prod_idx].parsed.pattern;
    if (!prod.IsSet() || !prod.SetDest().IsHardReg() || prod.SetDest().flags.integrated ||
        prod.SetDest().RegNo() != fpr || prod.SetSrc().IsReg() || prod.SetSrc().op == RtlOp::kMem ||
        prod.SetSrc().op == RtlOp::kConstDouble || ContainsCallInExpr(prod) ||
        IsJumpOrReturnExpr(prod)) {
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
    const RtlExpr& g2_dst = insns[g2.end - 1].parsed.pattern.SetDest();
    const int g2_out_gpr = g2_dst.IsHardReg() ? g2_dst.RegNo() : -1;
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
      const bool is_g2_prologue_save = g2_out_gpr >= 0 &&
                                       is_any_prologue_gpr_save(insns[a], &saved_gpr) &&
                                       saved_gpr == g2_out_gpr;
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
  // Mirrors `reload1.c:3445-3508` (`spill_hard_reg`) + `reload.c:1313, 1624-1740`
  // (`find_dummy_reload`): in a block needing `FP_REGS` spills, every pseudo
  // overlapping a true FP spill register is evicted, so an FPR carrying
  // `(REG_DEAD r)` in `insns` is an allocated pseudo (whose dying reg may be
  // reused by `find_dummy_reload` for a cross-bank output reload), never in
  // `spill_regs[]`.
  absl::btree_set<int> reg_dead_fprs;
  for (const ParsedBlockInsn& insn : insns) {
    for (const RtlRegNote& note : insn.parsed.reg_notes) {
      if (note.kind == RtlMachineMode::kRegDead && note.datum.IsHardReg() &&
          !note.datum.IsArgPointerReg() && note.datum.RegNo() >= 32 && note.datum.RegNo() < 64) {
        InsertRegSpan(note.datum.RegNo(), note.datum.mode, gp64, fp64, &reg_dead_fprs);
      }
    }
  }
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
      // Do NOT add `src` from a stack spill store alone (or from a dying
      // allocated pseudo reused via `find_dummy_reload`): `reload.c:1624-1740`
      // may reuse a dying allocated pseudo's hard register for an output reload
      // without spilling `src` via `spill_hard_reg`.
      if (dst.IsHardReg() && !dst.flags.integrated && dst.mode == src.mode &&
          ((dst.RegNo() >= 16 && dst.RegNo() <= 23) || dst.RegNo() == 30) &&
          !HasRegDeadNoteFor(insn, src.RegNo())) {
        absl::btree_set<int> src_span;
        InsertRegSpan(src.RegNo(), src.mode, gp64, fp64, &src_span);
        if (SetsAreDisjoint(src_span, reg_dead_fprs)) {
          maybe_add(src.RegNo(), src.mode);
        }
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
    if (ContainsCallInExpr(pat) || IsJumpOrReturnExpr(pat)) break;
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

// Mirrors `reload1.c:3445-3508, 3965-3971, 5641-6150` (`spill_hard_reg`,
// `reload_as_needed`, `emit_reload_insns`): returns true iff a stack load into
// `words` at `b_insns[k]` has a genuine intra-block non-call/non-use/non-clobber
// reader before any redefinition or call and does not escape live into a labeled
// successor block (which excludes global-pseudo home copies from spill slots).
bool IsIntraBlockGprSpillWitnessLoad(const RtlControlFlowGraph& cfg, size_t src_b,
                                     absl::Span<const ParsedBlockInsn> b_insns, size_t k,
                                     const absl::btree_set<int>& words) {
  bool has_reader = false;
  bool redefined_after = false;
  for (size_t u = k + 1; u < b_insns.size(); ++u) {
    const RtlExpr& upat = b_insns[u].parsed.pattern;
    if (ContainsCallInExpr(upat)) {
      break;
    }
    if (upat.op != RtlOp::kUse && upat.op != RtlOp::kClobber &&
        !SetsAreDisjoint(b_insns[u].read_regs, words)) {
      has_reader = true;
    }
    if (!SetsAreDisjoint(b_insns[u].write_regs, words)) {
      redefined_after = true;
      break;
    }
  }
  if (!has_reader) {
    return false;
  }
  if (!redefined_after && src_b < cfg.rpo_blocks.size()) {
    auto escapes_labeled_succ = [&](size_t succ) {
      if (succ >= cfg.rpo_blocks.size() || !cfg.rpo_blocks[succ].has_label) {
        return false;
      }
      const auto it = cfg.sideband.basic_block_live_at_start.find(static_cast<int>(succ));
      if (it == cfg.sideband.basic_block_live_at_start.end()) {
        return false;
      }
      return std::any_of(it->second.begin(), it->second.end(),
                         [&](int live_r) { return words.contains(live_r); });
    };
    for (size_t succ : cfg.rpo_blocks[src_b].successors) {
      if (escapes_labeled_succ(succ)) return false;
    }
    for (size_t succ : cfg.rpo_blocks[src_b].addr_vec_targets) {
      if (escapes_labeled_succ(succ)) return false;
    }
  }
  return true;
}

// Collects `GR_REGS` hard registers proven to act as `reload` spill registers
// in block `b` (`reload1.c:3445-3508` `spill_hard_reg`): GPRs loaded from a
// `proven_reload_spill_offsets` slot as an intra-block reload witness somewhere
// in `cfg`, disjoint from `b`'s live boundary and `USE`-pinned registers, and
// referenced in `insns`.
absl::btree_set<int> CollectBlockProvenGprSpillRegs(
    const RtlControlFlowGraph& cfg, size_t b, const std::vector<ParsedBlockInsn>& insns,
    const absl::btree_set<int64_t>& proven_reload_spill_offsets,
    const absl::btree_set<int>& use_pinned_regs, bool gp64, bool fp64) {
  const int expected_base = cfg.sideband.frame_pointer_needed ? kMipsFpRegno : kMipsSpRegno;
  absl::btree_map<int, absl::btree_set<int>> cfg_gpr_spill_words;
  for (size_t src_b = 0; src_b < cfg.rpo_blocks.size(); ++src_b) {
    const RtlBasicBlock& blk = cfg.rpo_blocks[src_b];
    std::vector<ParsedBlockInsn> parsed_blk;
    absl::Span<const ParsedBlockInsn> b_span;
    if (src_b == b) {
      b_span = insns;
    } else {
      parsed_blk.reserve(blk.instructions.size());
      bool ok = true;
      for (const std::string& raw : blk.instructions) {
        auto pn = ParsePatternAndNotes(raw);
        if (!pn.ok()) {
          ok = false;
          break;
        }
        parsed_blk.push_back(BuildParsedBlockInsn(std::move(*pn), gp64, fp64));
      }
      if (!ok) continue;
      b_span = parsed_blk;
    }
    for (size_t k = 0; k < b_span.size(); ++k) {
      const RtlExpr& pat = b_span[k].parsed.pattern;
      if (!pat.IsSet() || pat.children.size() != 2) continue;
      const RtlExpr& dst = pat.SetDest();
      const RtlExpr& src = pat.SetSrc();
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
        absl::btree_set<int> words;
        InsertRegSpan(r, dst.mode, gp64, fp64, &words);
        if (IsIntraBlockGprSpillWitnessLoad(cfg, src_b, b_span, k, words)) {
          cfg_gpr_spill_words[r].insert(words.begin(), words.end());
        }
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
                                size_t* sunk_start_out = nullptr,
                                const std::vector<bool>* group_occupied_mask = nullptr) {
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
    const RtlOp op = pat.op;
    const MemAndUnsafeScan scan = ScanMemAndUnsafeOps(pat);
    if (insn.has_side_effects || scan.has_unsafe_op || scan.mem_count > 1 ||
        op == RtlOp::kClobber || op == RtlOp::kUse || op == RtlOp::kCodeLabel ||
        op == RtlOp::kBarrier || op == RtlOp::kNote || op == RtlOp::kSequence ||
        op == RtlOp::kAddrVec || op == RtlOp::kAddrDiffVec || ContainsCallInExpr(pat) ||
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
  if (try_sink_mask(in_sink)) return true;
  // Mirrors `sched.c:2385-2429` (`rank_for_schedule` `INSN_LUID` tie-breaker):
  // when `sched2` hoisted `g1` alongside independent non-group sibling insns in
  // `[g1_end, g2_start)` that have no forward dependencies into any stayed node,
  // co-sink those leaf siblings after `g1` to preserve their relative LUIDs.
  if (group_occupied_mask != nullptr && group_occupied_mask->size() == insns->size() &&
      g1_end < g2_start) {
    const size_t span = g2_end - g1_start;
    std::vector<bool> must_stay(span, false);
    for (size_t k = g2_start; k < g2_end; ++k) must_stay[k - g1_start] = true;
    for (size_t k = g1_end; k < g2_start; ++k) {
      if (!in_sink[k - g1_start] && (*group_occupied_mask)[k]) {
        must_stay[k - g1_start] = true;
      }
    }
    for (size_t rev = g2_start; rev > g1_end; --rev) {
      const size_t k = rev - 1;
      if (in_sink[k - g1_start] || must_stay[k - g1_start]) continue;
      for (size_t u = k + 1; u < g2_end; ++u) {
        if (must_stay[u - g1_start] && has_dep[k][u]) {
          must_stay[k - g1_start] = true;
          break;
        }
      }
    }
    std::vector<bool> with_siblings = in_sink;
    bool added_any = false;
    for (size_t k = g1_end; k < g2_start; ++k) {
      if (!with_siblings[k - g1_start] && !must_stay[k - g1_start]) {
        with_siblings[k - g1_start] = true;
        added_any = true;
      }
    }
    if (added_any && try_sink_mask(with_siblings)) return true;
  }
  return false;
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
    if (touches_r_dst(insns[j].write_regs) || ContainsCallInExpr(insns[j].parsed.pattern) ||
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
      if (ContainsCallInExpr(insns[j].parsed.pattern) ||
          IsJumpOrReturnExpr(insns[j].parsed.pattern)) {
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
      if (ContainsCallInExpr(kp) || IsJumpOrReturnExpr(kp)) break;
      if (!is_pure_reg_filler(insns[k])) continue;
      bool ok = true;
      for (size_t j = k + 1; j < insert_at; ++j) {
        const RtlOp jop = insns[j].parsed.pattern.op;
        if (note_kills_reads(insns[j], insns[k].read_regs) || insns[j].has_side_effects ||
            jop == RtlOp::kUse || jop == RtlOp::kAsmOperands || jop == RtlOp::kAsmInput ||
            jop == RtlOp::kUnspecVolatile || ContainsCallInExpr(insns[j].parsed.pattern) ||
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
// `spill_regs[]` with non-group (`SImode`) `basic_block_needs` via
// reload-inserted `(set dst (reg:SI 64/65))` moves lacking `(REG_DEAD 64/65)`
// (`reload1.c:3513-3525, 5641`; `DImode` `mulsidi3` uses `group_size == 2` and
// does not set `basic_block_needs`, so `spill_hard_reg` preserves `SImode`
// `match_scratch` `HI`/`LO` clobbers).
void DetectSpilledMdRegs(const RtlControlFlowGraph& cfg, size_t b,
                         absl::Span<const ParsedBlockInsn> insns, bool* has_spilled_hi,
                         bool* has_spilled_lo) {
  *has_spilled_hi = false;
  *has_spilled_lo = false;
  auto record = [&](const RtlPatternAndNotes& pn) {
    int md_r = -1;
    if (!IsReloadMdOutputMove(pn, &md_r) || pn.pattern.SetSrc().mode != RtlMachineMode::kSi) {
      return false;
    }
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
struct RoundRobinReloadGroup {
  size_t start = 0;
  size_t end = 0;
  int fpr = -1;  // >= 0 iff single-spill-reg group; -2 if multi-spill-reg barrier.
  int first_in_fpr = -1;
  int last_out_fpr = -1;
  bool is_md_barrier = false;
  bool is_cross_bank_wrap = false;
};

// When pairwise swaps cannot cross a multi-cycle load-delay tie-breaker on a
// clustered 2-register spill run (e.g. `A, A, A, B, B, B` under `-mips1`),
// tries whole-run strict round-robin interleaving (`A, B, A, B, ...` /
// `B, A, B, A, ...`) preserving every `has_dep` hazard edge via topological
// scheduling of group and non-group macro-nodes, gated by `verify_cand`.
template <typename VerifyFn>
bool TryInterleaveTwoRegRoundRobinRun(const std::vector<RoundRobinReloadGroup>& groups,
                                      const std::vector<std::vector<bool>>& has_dep,
                                      const VerifyFn& verify_cand,
                                      std::vector<ParsedBlockInsn>* insns_ptr) {
  auto& insns = *insns_ptr;
  size_t run_s = 0;
  while (run_s < groups.size()) {
    if (groups[run_s].fpr < 0) {
      ++run_s;
      continue;
    }
    size_t run_e = run_s + 1;
    while (run_e < groups.size() && groups[run_e].fpr >= 0) {
      ++run_e;
    }
    const size_t run_len = run_e - run_s;
    bool has_violation = false;
    for (size_t k = run_s + 1; k < run_e; ++k) {
      if (groups[k].fpr == groups[k - 1].fpr) {
        has_violation = true;
        break;
      }
    }
    if (run_len >= 4 && has_violation) {
      const int reg_a = groups[run_s].fpr;
      std::vector<size_t> qa;
      std::vector<size_t> qb;
      for (size_t k = run_s; k < run_e; ++k) {
        if (groups[k].fpr == reg_a) {
          qa.push_back(k);
        } else {
          qb.push_back(k);
        }
      }
      const size_t diff =
          (qa.size() >= qb.size()) ? (qa.size() - qb.size()) : (qb.size() - qa.size());
      if (!qa.empty() && !qb.empty() && diff <= 1) {
        std::vector<std::vector<size_t>> orders;
        if (qa.size() >= qb.size()) {
          std::vector<size_t> ord;
          ord.reserve(run_len);
          for (size_t i = 0; i < qa.size(); ++i) {
            ord.push_back(qa[i]);
            if (i < qb.size()) ord.push_back(qb[i]);
          }
          orders.push_back(std::move(ord));
        }
        if (qb.size() >= qa.size()) {
          std::vector<size_t> ord;
          ord.reserve(run_len);
          for (size_t i = 0; i < qb.size(); ++i) {
            ord.push_back(qb[i]);
            if (i < qa.size()) ord.push_back(qa[i]);
          }
          orders.push_back(std::move(ord));
        }
        const size_t span_start = groups[run_s].start;
        const size_t span_end = groups[run_e - 1].end;
        const size_t span_len = span_end - span_start;
        std::vector<size_t> node_starts;
        std::vector<size_t> node_ends;
        std::vector<size_t> node_of(span_len, 0);
        absl::btree_map<size_t, size_t> group_to_node;
        size_t cur_gi = run_s;
        for (size_t pos = span_start; pos < span_end;) {
          if (cur_gi < run_e && pos == groups[cur_gi].start) {
            const size_t nid = node_starts.size();
            node_starts.push_back(groups[cur_gi].start);
            node_ends.push_back(groups[cur_gi].end);
            group_to_node[cur_gi] = nid;
            for (size_t p = groups[cur_gi].start; p < groups[cur_gi].end; ++p) {
              node_of[p - span_start] = nid;
            }
            pos = groups[cur_gi].end;
            ++cur_gi;
          } else {
            const size_t nid = node_starts.size();
            node_starts.push_back(pos);
            node_ends.push_back(pos + 1);
            node_of[pos - span_start] = nid;
            ++pos;
          }
        }
        const size_t num_nodes = node_starts.size();
        for (const std::vector<size_t>& ord : orders) {
          std::vector<absl::btree_set<size_t>> adj(num_nodes);
          std::vector<size_t> indeg(num_nodes, 0);
          auto add_edge = [&](size_t u, size_t v) {
            if (u != v && adj[u].insert(v).second) {
              ++indeg[v];
            }
          };
          for (size_t u_pos = span_start; u_pos < span_end; ++u_pos) {
            const size_t nu = node_of[u_pos - span_start];
            for (size_t v_pos = u_pos + 1; v_pos < span_end; ++v_pos) {
              if (has_dep[u_pos][v_pos]) {
                add_edge(nu, node_of[v_pos - span_start]);
              }
            }
          }
          for (size_t k = 0; k + 1 < ord.size(); ++k) {
            add_edge(group_to_node[ord[k]], group_to_node[ord[k + 1]]);
          }
          absl::btree_set<std::pair<size_t, size_t>> ready;
          for (size_t u = 0; u < num_nodes; ++u) {
            if (indeg[u] == 0) ready.emplace(node_starts[u], u);
          }
          std::vector<size_t> emitted;
          emitted.reserve(num_nodes);
          while (!ready.empty()) {
            const size_t u = ready.begin()->second;
            ready.erase(ready.begin());
            emitted.push_back(u);
            for (size_t v : adj[u]) {
              if (--indeg[v] == 0) ready.emplace(node_starts[v], v);
            }
          }
          if (emitted.size() != num_nodes) continue;
          std::vector<ParsedBlockInsn> cand = insns;
          size_t dst = span_start;
          bool changed = false;
          for (size_t u : emitted) {
            for (size_t p = node_starts[u]; p < node_ends[u]; ++p) {
              if (dst != p) changed = true;
              cand[dst++] = insns[p];
            }
          }
          if (changed && verify_cand(cand)) {
            insns = std::move(cand);
            return true;
          }
        }
      }
    }
    run_s = run_e;
  }
  return false;
}

// Executes one verified pairwise or `MD`-barrier-wrap repair step on `groups`
// (`reload1.c:3716-3721, 3773-3778, 4757-4771, 4795-4835, 4860, 5186-5258`).
// Hoists `[move_start, move_end)` (together with its minimal backward
// dependence + pure-reader `REG_DEAD` closure inside `[stay_end, move_start)`)
// immediately ahead of `[target_start, stay_end)` when legal and verified
// against exact `kSched2` replay.
template <typename VerifyFn>
bool TryHoistRoundRobinGroupWithDepClosure(size_t target_start, size_t stay_end, size_t move_start,
                                           size_t move_end, bool gp64, bool fp64,
                                           const std::vector<std::vector<bool>>& has_dep,
                                           const VerifyFn& verify_cand,
                                           std::vector<ParsedBlockInsn>* insns_ptr) {
  auto& insns = *insns_ptr;
  if (target_start >= stay_end || stay_end > move_start || move_start >= move_end ||
      move_end > insns.size()) {
    return false;
  }
  const size_t span = move_end - target_start;
  std::vector<absl::btree_set<int>> pure_dead_words(span);
  for (size_t k = target_start; k < move_end; ++k) {
    for (const RtlRegNote& n : insns[k].parsed.reg_notes) {
      if (n.kind == RtlMachineMode::kRegDead && n.datum.IsHardReg() && !n.datum.IsArgPointerReg()) {
        absl::btree_set<int> words;
        InsertRegSpan(n.datum.RegNo(), n.datum.mode, gp64, fp64, &words);
        for (int w : words) {
          if (!insns[k].write_regs.contains(w)) {
            pure_dead_words[k - target_start].insert(w);
          }
        }
      }
    }
  }
  auto has_pure_dead_dep = [&](size_t a, size_t m) -> bool {
    const absl::btree_set<int>& m_dead = pure_dead_words[m - target_start];
    if (m_dead.empty() || SetsAreDisjoint(insns[a].read_regs, m_dead)) {
      return false;
    }
    for (int w : m_dead) {
      if (!insns[a].read_regs.contains(w)) continue;
      bool killed = false;
      for (size_t mid = a + 1; mid < m; ++mid) {
        if (insns[mid].write_regs.contains(w)) {
          killed = true;
          break;
        }
      }
      if (!killed) return true;
    }
    return false;
  };

  std::vector<bool> in_move(span, false);
  for (size_t k = move_start; k < move_end; ++k) in_move[k - target_start] = true;
  for (size_t k = move_start; k > stay_end; --k) {
    const size_t pos = k - 1;
    for (size_t m = pos + 1; m < move_end; ++m) {
      if (in_move[m - target_start] && (has_dep[pos][m] || has_pure_dead_dep(pos, m))) {
        in_move[pos - target_start] = true;
        break;
      }
    }
  }
  for (size_t a = target_start; a < move_end; ++a) {
    if (in_move[a - target_start]) continue;
    for (size_t m = a + 1; m < move_end; ++m) {
      if (in_move[m - target_start] && (has_dep[a][m] || has_pure_dead_dep(a, m))) {
        return false;
      }
    }
  }
  std::vector<ParsedBlockInsn> cand = insns;
  std::vector<ParsedBlockInsn> moved;
  std::vector<ParsedBlockInsn> stayed;
  moved.reserve(span);
  stayed.reserve(span);
  for (size_t k = target_start; k < move_end; ++k) {
    (in_move[k - target_start] ? moved : stayed).push_back(cand[k]);
  }
  size_t dst = target_start;
  for (auto& x : moved) cand[dst++] = std::move(x);
  for (auto& x : stayed) cand[dst++] = std::move(x);
  if (!verify_cand(cand)) {
    return false;
  }
  insns = std::move(cand);
  return true;
}

template <typename MatchInReloadFn, typename MatchOutReloadFn, typename TouchedSpillRegsFn,
          typename VerifyFn>
bool TryApplyTwoRegRoundRobinGroupStep(
    size_t body_start, bool is_fp_bank, const absl::btree_set<int>& spill_regs, bool gp64,
    bool fp64, const sched_model::MachineModel& mm,
    const std::vector<RoundRobinReloadGroup>& groups, const std::vector<std::vector<bool>>& has_dep,
    const MatchInReloadFn& match_in_reload, const MatchOutReloadFn& match_out_reload,
    const TouchedSpillRegsFn& touched_spill_regs, const VerifyFn& verify_cand,
    std::vector<ParsedBlockInsn>* insns_ptr, bool allow_reg_clobber_bypass = false) {
  auto& insns = *insns_ptr;
  using ReloadGroup = RoundRobinReloadGroup;
  const int r_lo = *spill_regs.begin();
  const int r_hi = *spill_regs.rbegin();

  std::vector<bool> group_occupied(insns.size(), false);
  for (const ReloadGroup& g : groups) {
    for (size_t k = g.start; k < g.end && k < group_occupied.size(); ++k) {
      group_occupied[k] = true;
    }
  }
  auto is_wrap_barrier = [](const ReloadGroup& g) -> bool {
    return g.is_md_barrier || g.is_cross_bank_wrap;
  };
  auto is_single_word_r_lo_group = [&](const ReloadGroup& g) -> bool {
    if (g.fpr != r_lo || g.start >= g.end || g.end > insns.size()) return false;
    // Mirrors `reload1.c:4731, 4757`: a single-reload FP group (`last_reload == 1`)
    // has `force_group == 0` even for `DFmode` (`reload_nregs == 2` under `-mfp32`)
    // and therefore uses round-robin `i = last_spill_reg`.
    if (match_in_reload(insns[g.start]) == r_lo &&
        (is_fp_bank ||
         MipsHardRegNregs(r_lo, insns[g.start].parsed.pattern.SetDest().mode, gp64, fp64) == 1)) {
      return true;
    }
    return match_out_reload(insns[g.end - 1]) == r_lo &&
           (is_fp_bank ||
            MipsHardRegNregs(r_lo, insns[g.end - 1].parsed.pattern.SetSrc().mode, gp64, fp64) == 1);
  };

  int prev_fpr = -1;
  for (size_t gi = 0; gi < groups.size(); ++gi) {
    const ReloadGroup& g1 = groups[gi];
    // `reload1.c:4758-4766, 5186-5258`: if a 2-reg group
    // `[in0(r0), in1(r1), cons, inh_cons]` has `r0 == prev_fpr`, `r1 != prev_fpr`,
    // and `inh_cons` only reads `r1` (inheriting `r1`), un-swap to
    // `[in1(r1), inh_cons, in0(r0), cons]` when verified against exact `kSched2`.
    if (g1.fpr == -2 && prev_fpr >= 0 && g1.end - g1.start == 4) {
      const int r0 = match_in_reload(insns[g1.start]);
      const int r1 = match_in_reload(insns[g1.start + 1]);
      const auto inh_regs = touched_spill_regs(insns[g1.start + 3]);
      if (g1.first_in_fpr == prev_fpr && r0 == prev_fpr && r1 >= 0 && r1 != prev_fpr &&
          inh_regs.size() == 1 && inh_regs.contains(r1) &&
          !insns[g1.start + 3].write_regs.contains(r1) && !has_dep[g1.start][g1.start + 1] &&
          !has_dep[g1.start][g1.start + 3] && !has_dep[g1.start + 2][g1.start + 3]) {
        std::vector<ParsedBlockInsn> cand = insns;
        cand[g1.start] = insns[g1.start + 1];
        cand[g1.start + 1] = insns[g1.start + 3];
        cand[g1.start + 2] = insns[g1.start];
        cand[g1.start + 3] = insns[g1.start + 2];
        if (verify_cand(cand)) {
          insns = std::move(cand);
          return true;
        }
      }
      // Symmetric case: `r0 != prev_fpr`, `r1 == prev_fpr`, `inh_cons` reads
      // only `r0`, and `r1` precedes `r0` in `cons` operand preorder ->
      // un-swap `[in0(r0), in1(r1), cons, inh_cons]` to
      // `[in0(r0), inh_cons, in1(r1), cons]`.
      if (r0 >= 0 && r0 != prev_fpr && r1 == prev_fpr && inh_regs.size() == 1 &&
          inh_regs.contains(r0) && !insns[g1.start + 3].write_regs.contains(r0) &&
          !has_dep[g1.start + 1][g1.start + 3] && !has_dep[g1.start + 2][g1.start + 3]) {
        absl::btree_set<int> w0, w1;
        InsertRegSpan(r0, insns[g1.start].parsed.pattern.SetDest().mode, gp64, fp64, &w0);
        InsertRegSpan(r1, insns[g1.start + 1].parsed.pattern.SetDest().mode, gp64, fp64, &w1);
        const int o0 = FirstReadRegPreorderIndex(insns[g1.start + 2].parsed.pattern, w0);
        const int o1 = FirstReadRegPreorderIndex(insns[g1.start + 2].parsed.pattern, w1);
        if (o1 > 0 && o0 > o1) {
          std::vector<ParsedBlockInsn> cand = insns;
          cand[g1.start] = insns[g1.start];
          cand[g1.start + 1] = insns[g1.start + 3];
          cand[g1.start + 2] = insns[g1.start + 1];
          cand[g1.start + 3] = insns[g1.start + 2];
          if (verify_cand(cand)) {
            insns = std::move(cand);
            return true;
          }
        }
      }
    }
    if (is_wrap_barrier(g1) && gi + 2 < groups.size()) {
      const ReloadGroup& g_lo1 = groups[gi + 1];
      const ReloadGroup& g_lo2 = groups[gi + 2];
      // Mirrors `reload1.c:4757-4771, 4795-4835, 4860`: a single-reg `r_lo`
      // reload (`force_group == 0`) immediately following another `r_lo` group
      // requires an intervening cross-bank (`MD` / other-bank spill) barrier to
      // wrap `last_spill_reg` back to `r_lo`; sink a preceding hoisted barrier
      // past `g_lo1` when verified.
      size_t sunk_start = 0;
      if (g_lo1.fpr == r_lo && is_single_word_r_lo_group(g_lo2) &&
          TrySinkRoundRobinGroupPast(g1.start, g1.end, g_lo1.start, g_lo1.end, has_dep, verify_cand,
                                     &insns, &sunk_start, &group_occupied)) {
        if (g1.is_md_barrier) {
          const size_t md_len = g1.end - g1.start;
          RefillSunkMdLatencyGap(
              body_start, sunk_start, sunk_start + md_len, spill_regs, mm,
              [&](const ParsedBlockInsn& insn) {
                return match_in_reload(insn) >= 0 || match_out_reload(insn) >= 0;
              },
              verify_cand, &insns);
        }
        return true;
      }
    }
    if (g1.fpr < 0) {
      if (g1.last_out_fpr != -2) {
        prev_fpr = g1.last_out_fpr;
      }
      continue;
    }
    // Symmetric `reload1.c:3716-3721, 3773-3778, 4757-4768, 4860` cross-bank
    // (`MD` / other-bank spill) wrap cases:
    // (a) `(..., r_lo, r_lo, WRAP...)`: two consecutive `r_lo` groups adjacent
    //     to a cross-bank wrap barrier; sink `g1` past the adjacent wrap run.
    // (b) `(..., r_hi|WRAP, r_lo, WRAP..., r_hi)`: an `r_hi` group immediately
    //     follows a wrap barrier because `sched2` hoisted the intervening
    //     1-reg `r_lo` group ahead of that wrap barrier run.
    if (prev_fpr == r_lo && is_single_word_r_lo_group(g1) && gi + 1 < groups.size() &&
        is_wrap_barrier(groups[gi + 1])) {
      size_t md_last = gi + 1;
      while (md_last + 1 < groups.size() && is_wrap_barrier(groups[md_last + 1])) {
        ++md_last;
      }
      // Try sinking `g1` past the full contiguous wrap run first so we do not
      // split an alternating other-bank round-robin pair with a cross-bank
      // wrap barrier (`reload1.c:4757-4768, 4860`).
      for (size_t mj = md_last + 1; mj-- > gi + 1;) {
        if (TrySinkRoundRobinGroupPast(g1.start, g1.end, groups[mj].start, groups[mj].end, has_dep,
                                       verify_cand, &insns, nullptr, &group_occupied)) {
          return true;
        }
      }
    }
    if (prev_fpr == r_hi && g1.fpr == r_hi && gi >= 2 && is_wrap_barrier(groups[gi - 1])) {
      size_t md_first = gi - 1;
      while (md_first > 0 && is_wrap_barrier(groups[md_first - 1])) {
        --md_first;
      }
      if (md_first >= 1 && is_single_word_r_lo_group(groups[md_first - 1])) {
        const bool pred_ok =
            (md_first == 1) || (groups[md_first - 2].fpr == r_hi) ||
            (groups[md_first - 2].fpr < 0 && groups[md_first - 2].last_out_fpr == r_hi);
        if (pred_ok &&
            TrySinkRoundRobinGroupPast(groups[md_first - 1].start, groups[md_first - 1].end,
                                       groups[gi - 1].start, groups[gi - 1].end, has_dep,
                                       verify_cand, &insns, nullptr, &group_occupied)) {
          return true;
        }
      }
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
      // Mirrors `optabs.c:2485-2525` (`emit_no_conflict_block`): if `g1` is
      // immediately preceded by a bare `(clobber (reg ...))` whose clobbered
      // register is written by `g1`, keep that opening clobber attached to `g1`
      // so hoisting `g2` ahead of `g1` does not trap `g2` inside `g1`'s
      // `REG_LIBCALL` multi-word block.
      size_t effective_g1_start = g1.start;
      if (allow_reg_clobber_bypass && g1.start > body_start && !group_occupied[g1.start - 1]) {
        const RtlExpr& prev_pat = insns[g1.start - 1].parsed.pattern;
        if (IsStandaloneRegClobberPattern(prev_pat)) {
          for (size_t k = g1.start; k < g1.end; ++k) {
            if (!SetsAreDisjoint(insns[g1.start - 1].write_regs, insns[k].write_regs)) {
              effective_g1_start = g1.start - 1;
              break;
            }
          }
        }
      }
      // Direction 1: hoist `g2` (with minimal backward dep closure inside
      // `[g1.end, g2.end)`) ahead of `g1`.
      if (TryHoistRoundRobinGroupWithDepClosure(effective_g1_start, g1.end, g2.start, g2.end, gp64,
                                                fp64, has_dep, verify_cand, &insns) ||
          (effective_g1_start != g1.start &&
           TryHoistRoundRobinGroupWithDepClosure(g1.start, g1.end, g2.start, g2.end, gp64, fp64,
                                                 has_dep, verify_cand, &insns))) {
        return true;
      }
      // Direction 2: sink `g1` immediately after `g2`.
      if (TrySinkRoundRobinGroupPast(effective_g1_start, g1.end, g2.start, g2.end, has_dep,
                                     verify_cand, &insns) ||
          (effective_g1_start != g1.start &&
           TrySinkRoundRobinGroupPast(g1.start, g1.end, g2.start, g2.end, has_dep, verify_cand,
                                      &insns))) {
        return true;
      }
    }
    // Fallback for `(..., r_lo, r_lo, ..., WRAP...)` (`reload1.c:4757-4768,
    // 4860`): only after local adjacent same-bank repair (`single_pair_violation`)
    // did not apply or could not legally swap `(g1, g2)`, hoist a subsequent
    // cross-bank wrap run ahead of `g1` so minimal-displacement same-bank
    // alternation takes priority over displacing distant other-bank groups.
    if (prev_fpr == r_lo && is_single_word_r_lo_group(g1)) {
      for (size_t mj = gi + 1; mj < groups.size(); ++mj) {
        if (groups[mj].fpr < 0 && !is_wrap_barrier(groups[mj]) && groups[mj].first_in_fpr < 0) {
          break;  // Stop at call/jump barrier.
        }
        if (!is_wrap_barrier(groups[mj])) continue;
        size_t mj_last = mj;
        while (mj_last + 1 < groups.size() && is_wrap_barrier(groups[mj_last + 1]) &&
               groups[mj_last + 1].is_cross_bank_wrap == groups[mj].is_cross_bank_wrap) {
          ++mj_last;
        }
        for (size_t end_j = mj_last + 1; end_j > mj; --end_j) {
          if (TryHoistRoundRobinGroupWithDepClosure(g1.start, g1.end, groups[mj].start,
                                                    groups[end_j - 1].end, gp64, fp64, has_dep,
                                                    verify_cand, &insns)) {
            return true;
          }
        }
        mj = mj_last;
      }
    }
    prev_fpr = g1.fpr;
  }
  return false;
}

// Mirrors `reload1.c:3716-3721, 3773-3778, 4757-4868` +
// `config/mips/mips.h:1217-1238` (`GP_REG_LAST < FP_REG_FIRST < MD_REG_FIRST`):
// returns the exclusive end index `> idx` of an other-bank (`FP_REGS` when
// `!current_is_fp_bank`, `GR_REGS` when `current_is_fp_bank`) spill-register
// reload group starting at `idx`, or `0` if `insns[idx]` does not start one.
size_t TryMatchOtherBankSpillWrapGroup(const std::vector<ParsedBlockInsn>& insns, size_t idx,
                                       bool current_is_fp_bank,
                                       const absl::btree_set<int>& other_spill_regs,
                                       const absl::btree_set<int64_t>& proven_spill_offsets,
                                       int expected_base, bool gp64) {
  if (other_spill_regs.empty() || idx >= insns.size()) return 0;
  const bool other_is_fp = !current_is_fp_bank;
  auto match_other_in = [&](const ParsedBlockInsn& insn) -> int {
    const RtlExpr& pat = insn.parsed.pattern;
    if (!pat.IsSet() || !pat.SetDest().IsHardReg() || pat.SetDest().flags.integrated) return -1;
    const int r = pat.SetDest().RegNo();
    if (!other_spill_regs.contains(r)) return -1;
    const RtlExpr& src = pat.SetSrc();
    if (other_is_fp && src.op == RtlOp::kConstDouble) return r;
    if (!other_is_fp && src.op == RtlOp::kConstInt && insn.parsed.reg_notes.empty()) return r;
    if (other_is_fp && src.IsHardReg() && src.RegNo() >= 2 && src.RegNo() < 32 &&
        src.mode == pat.SetDest().mode) {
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
  auto match_other_out = [&](const ParsedBlockInsn& insn) -> int {
    const RtlExpr& pat = insn.parsed.pattern;
    if (!pat.IsSet() || !pat.SetSrc().IsHardReg() || pat.SetSrc().flags.integrated) return -1;
    const int r = pat.SetSrc().RegNo();
    if (!other_spill_regs.contains(r) || HasRegDeadNoteFor(insn, r)) return -1;
    const RtlExpr& dst = pat.SetDest();
    if (other_is_fp && dst.IsHardReg() && dst.RegNo() >= 2 && dst.RegNo() < 32 &&
        dst.mode == pat.SetSrc().mode) {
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
  const int in_r = match_other_in(insns[idx]);
  if (in_r >= 0) {
    absl::btree_set<int> regs{in_r};
    size_t cur = idx + 1;
    while (cur < insns.size()) {
      const int nr = match_other_in(insns[cur]);
      if (nr < 0 || regs.contains(nr)) break;
      regs.insert(nr);
      ++cur;
    }
    if (cur < insns.size() && !ContainsCallInExpr(insns[cur].parsed.pattern) &&
        !IsJumpOrReturnExpr(insns[cur].parsed.pattern)) {
      bool touches = false;
      for (int r : regs) {
        if (insns[cur].read_regs.contains(r) || insns[cur].write_regs.contains(r)) {
          touches = true;
          break;
        }
      }
      if (touches) {
        ++cur;
        if (cur < insns.size() && regs.contains(match_other_out(insns[cur]))) {
          ++cur;
        }
        return cur;
      }
    }
    return 0;
  }
  if (idx + 1 < insns.size()) {
    const int out_r = match_other_out(insns[idx + 1]);
    if (out_r >= 0 && insns[idx].write_regs.contains(out_r) &&
        !ContainsCallInExpr(insns[idx].parsed.pattern) &&
        !IsJumpOrReturnExpr(insns[idx].parsed.pattern)) {
      return idx + 2;
    }
  }
  return 0;
}

// Mirrors `reload1.c:3445-3508, 3965-3971, 5186-5258`: `spill_regs[]` is
// function-wide and `reg_reloaded_contents[]` survives unlabeled fallthrough
// boundaries while resetting at every `CODE_LABEL`. Augment a block's proven FP
// spill registers with function-wide proven FP spill registers used in input
// reloads or output spill stores here when disjoint from boundary liveness and
// `USE`-pinned registers.
void AugmentBlockFpSpillRegsFromCfg(const RtlControlFlowGraph& cfg, size_t b,
                                    const std::vector<ParsedBlockInsn>& insns,
                                    const absl::btree_set<int64_t>& proven_spill_offsets,
                                    const absl::btree_set<int>& cfg_proven_fp_spill_regs,
                                    const absl::btree_set<int>& use_pinned_regs, bool gp64,
                                    bool fp64, absl::btree_set<int>* spill_regs) {
  if (spill_regs->size() >= 2 || cfg_proven_fp_spill_regs.empty()) {
    return;
  }
  const absl::btree_set<int> live_boundary = CollectBlockLiveBoundary(cfg, b, {}, 32, 33);
  absl::btree_set<int> strict_boundary;
  auto add_live_start = [&](size_t idx) {
    if (auto it = cfg.sideband.basic_block_live_at_start.find(static_cast<int>(idx));
        it != cfg.sideband.basic_block_live_at_start.end()) {
      strict_boundary.insert(it->second.begin(), it->second.end());
    }
  };
  add_live_start(b);
  for (size_t succ : cfg.rpo_blocks[b].successors) {
    if (succ < cfg.rpo_blocks.size() && cfg.rpo_blocks[succ].has_label) {
      add_live_start(succ);
    }
  }
  for (size_t succ : cfg.rpo_blocks[b].addr_vec_targets) {
    add_live_start(succ);
  }
  if (cfg.rpo_blocks[b].successors.empty() && cfg.rpo_blocks[b].addr_vec_targets.empty()) {
    strict_boundary.insert(32);
    strict_boundary.insert(33);
  }
  const int expected_base_fp = cfg.sideband.frame_pointer_needed ? kMipsFpRegno : kMipsSpRegno;
  for (const ParsedBlockInsn& insn : insns) {
    const RtlExpr& pat = insn.parsed.pattern;
    if (!pat.IsSet() || pat.children.size() != 2) continue;
    const RtlExpr& dst = pat.SetDest();
    const RtlExpr& src = pat.SetSrc();
    int base = -1;
    int64_t off = 0, sz = 0;
    if (src.IsHardReg() && !src.flags.integrated) {
      const int r = src.RegNo();
      if (cfg_proven_fp_spill_regs.contains(r) && !use_pinned_regs.contains(r) &&
          !HasRegDeadNoteFor(insn, r) && ExtractStackBaseDispMem(dst, &base, &off, &sz) &&
          base == expected_base_fp &&
          ResolveProvenBigEndianSpillOffset(off, sz, proven_spill_offsets, gp64).has_value()) {
        absl::btree_set<int> words;
        InsertRegSpan(r, src.mode, gp64, fp64, &words);
        if (SetsAreDisjoint(words, live_boundary)) {
          spill_regs->insert(r);
        }
      }
    }
    if (dst.IsHardReg() && !dst.flags.integrated &&
        (dst.mode == RtlMachineMode::kSf || dst.mode == RtlMachineMode::kDf)) {
      const int r = dst.RegNo();
      if (cfg_proven_fp_spill_regs.contains(r) && !use_pinned_regs.contains(r)) {
        const bool is_proven_in_reload =
            (src.IsHardReg() && src.mode == dst.mode &&
             ((src.RegNo() >= 16 && src.RegNo() <= 23) ||
              (src.RegNo() == kMipsFpRegno && !cfg.sideband.frame_pointer_needed))) ||
            (ExtractStackBaseDispMem(src, &base, &off, &sz) && base == expected_base_fp &&
             ResolveProvenBigEndianSpillOffset(off, sz, proven_spill_offsets, gp64).has_value());
        if (is_proven_in_reload) {
          absl::btree_set<int> words;
          InsertRegSpan(r, dst.mode, gp64, fp64, &words);
          if (SetsAreDisjoint(words, strict_boundary)) {
            spill_regs->insert(r);
          }
        }
      }
    }
  }
}

absl::btree_set<int> CollectOtherBankSpillRegs(const RtlControlFlowGraph& cfg, size_t b,
                                               const std::vector<ParsedBlockInsn>& insns,
                                               bool is_fp_bank,
                                               const absl::btree_set<int64_t>& proven_spill_offsets,
                                               const absl::btree_set<int>& cfg_proven_fp_spill_regs,
                                               const absl::btree_set<int>& use_pinned_regs,
                                               bool gp64, bool fp64) {
  absl::btree_set<int> other_spill_regs =
      is_fp_bank ? CollectBlockProvenGprSpillRegs(cfg, b, insns, proven_spill_offsets,
                                                  use_pinned_regs, gp64, fp64)
                 : CollectBlockProvenFpSpillRegs(cfg, b, insns, proven_spill_offsets,
                                                 use_pinned_regs, gp64, fp64);
  if (!is_fp_bank && !cfg_proven_fp_spill_regs.empty()) {
    const absl::btree_set<int> fp_live_boundary = CollectBlockLiveBoundary(cfg, b, {}, 32, 33);
    for (int r : cfg_proven_fp_spill_regs) {
      if (use_pinned_regs.contains(r)) continue;
      absl::btree_set<int> words;
      InsertRegSpan(r, RtlMachineMode::kDf, gp64, fp64, &words);
      if (SetsAreDisjoint(words, fp_live_boundary)) {
        other_spill_regs.insert(r);
      }
    }
  }
  return other_spill_regs;
}

template <typename VerifyFn>
bool RestoreRoundRobinTwoRegSpillOrder(
    const RtlControlFlowGraph& cfg, size_t b, bool gp64, bool fp64, bool is_fp_bank,
    const absl::btree_set<int64_t>& proven_spill_offsets,
    const absl::btree_set<int>& cfg_proven_fp_spill_regs, const sched_model::RegFacts& facts_s2,
    const sched_model::MachineModel& mm, const VerifyFn& verify_cand,
    std::vector<ParsedBlockInsn>* insns_ptr, bool allow_reg_clobber_bypass = true) {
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
  absl::btree_set<int> spill_regs =
      is_fp_bank ? CollectBlockProvenFpSpillRegs(cfg, b, insns, proven_spill_offsets,
                                                 use_pinned_regs, gp64, fp64)
                 : CollectBlockProvenGprSpillRegs(cfg, b, insns, proven_spill_offsets,
                                                  use_pinned_regs, gp64, fp64);
  if (is_fp_bank) {
    AugmentBlockFpSpillRegsFromCfg(cfg, b, insns, proven_spill_offsets, cfg_proven_fp_spill_regs,
                                   use_pinned_regs, gp64, fp64, &spill_regs);
  }
  if (spill_regs.size() != 2) {
    return false;
  }
  const absl::btree_set<int> other_spill_regs =
      CollectOtherBankSpillRegs(cfg, b, insns, is_fp_bank, proven_spill_offsets,
                                cfg_proven_fp_spill_regs, use_pinned_regs, gp64, fp64);
  const int r_hi = *spill_regs.rbegin();
  const int expected_base = cfg.sideband.frame_pointer_needed ? kMipsFpRegno : kMipsSpRegno;
  auto extract_spill_slot_off = [&](const RtlExpr& mem) -> int64_t {
    int base = -1;
    int64_t off = 0, sz = 0;
    if (ExtractStackBaseDispMem(mem, &base, &off, &sz) && base == expected_base) {
      if (const auto wide = ResolveProvenBigEndianSpillOffset(off, sz, proven_spill_offsets, gp64);
          wide.has_value()) {
        return *wide;
      }
    }
    return -1;
  };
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

  using ReloadGroup = RoundRobinReloadGroup;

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
    absl::btree_set<int> live_spill_regs;
    absl::btree_map<int, int64_t> live_spill_slot_off;
    absl::btree_set<int> dangling_in_reload_regs;
    while (idx < insns.size()) {
      const bool is_call = ContainsCallInExpr(insns[idx].parsed.pattern);
      if (is_call || IsJumpOrReturnExpr(insns[idx].parsed.pattern)) {
        // Mirrors `reload1.c:3975-3981, 4757, 4860`: `CALL_INSN` clobbers
        // call-used reload inheritance (`live_spill_regs`) but preserves
        // `last_spill_reg` across the call (encoded as `last_out_fpr = -2` when
        // no spill reg was touched or left dangling).
        const int call_last_out =
            (is_call && dangling_in_reload_regs.empty() && touched_spill_regs(insns[idx]).empty())
                ? -2
                : -1;
        groups.push_back(
            ReloadGroup{.start = idx, .end = idx + 1, .fpr = -2, .last_out_fpr = call_last_out});
        live_spill_regs.clear();
        live_spill_slot_off.clear();
        dangling_in_reload_regs.clear();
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
        if (cur < insns.size() && !ContainsCallInExpr(insns[cur].parsed.pattern) &&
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
                     match_out_reload(insns[cur]) < 0 &&
                     !ContainsCallInExpr(insns[cur].parsed.pattern) &&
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
                   match_out_reload(insns[cur]) < 0 &&
                   !ContainsCallInExpr(insns[cur].parsed.pattern) &&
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
            for (int r : used_regs) {
              live_spill_regs.insert(r);
              live_spill_slot_off[r] = -1;
              dangling_in_reload_regs.erase(r);
            }
            for (size_t k = g_start; k < cons_pos; ++k) {
              const int kr = match_in_reload(insns[k]);
              if (kr >= 0) {
                live_spill_slot_off[kr] = extract_spill_slot_off(insns[k].parsed.pattern.SetSrc());
              }
            }
            if (cur > cons_pos + 1) {
              const int out_r = match_out_reload(insns[cur - 1]);
              if (out_r >= 0) {
                live_spill_slot_off[out_r] =
                    extract_spill_slot_off(insns[cur - 1].parsed.pattern.SetDest());
              }
            }
            idx = cur;
            continue;
          }
        }
        dangling_in_reload_regs.insert(in_r);
        idx = g_start + 1;
        continue;
      }
      const auto t_regs = touched_spill_regs(insns[idx]);
      if (t_regs.empty()) {
        // Mirrors `reload1.c:3716-3721, 3773-3778` (`compare_spill_regs` sorts
        // `spill_regs[]` strictly ascending by hard reg number),
        // `config/mips/mips.h:1217-1238` (`GP_REG_LAST < FP_REG_FIRST <
        // MD_REG_FIRST`), and `reload1.c:4757-4768, 4860`: a reload-inserted
        // `HI`/`LO` (`64`/`65`) MD output reload, spilled MD scratch clobber,
        // or other-bank (`FP_REGS`/`GR_REGS`) spill reload sets `last_spill_reg`
        // outside `[r_lo, r_hi]`, so the next allocation in this bank wraps to
        // `r_lo` (equivalent to `prev_fpr = r_hi`).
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
        } else if (const size_t ob_end =
                       TryMatchOtherBankSpillWrapGroup(insns, idx, is_fp_bank, other_spill_regs,
                                                       proven_spill_offsets, expected_base, gp64);
                   ob_end > idx) {
          groups.push_back(ReloadGroup{.start = idx,
                                       .end = ob_end,
                                       .fpr = -2,
                                       .first_in_fpr = -1,
                                       .last_out_fpr = r_hi,
                                       .is_cross_bank_wrap = true});
          idx = ob_end;
          continue;
        }
        ++idx;
        continue;
      }
      if (!t_regs.empty()) {
        size_t g_start = idx;
        size_t cur = idx + 1;
        absl::btree_set<int> used_regs = t_regs;
        int64_t out_slot_off = -1;
        if (cur < insns.size()) {
          const int out_r = match_out_reload(insns[cur]);
          if (out_r >= 0 && used_regs.contains(out_r)) {
            out_slot_off = extract_spill_slot_off(insns[cur].parsed.pattern.SetDest());
            ++cur;
          }
        }
        const bool has_md_scratch_wrap =
            HasSpilledMdScratchClobber(insns[idx].parsed.pattern, has_spilled_hi, has_spilled_lo);
        // `reload.c:1451-1559` (`combine_reloads`) + `reload1.c:3938,
        // 4757-4870, 5186-5258, 5411`: a pure reader OR an inherited
        // read-modify-write reload (reading a spill reg already live from an
        // earlier reload group with no preceding `in_reload`) inherits via
        // `reg_last_reload_reg[]` without calling `allocate_reload_reg`, so
        // `last_spill_reg` does not advance. On single-`SET` insns,
        // `combine_reloads` folds `RELOAD_FOR_INPUT` + `RELOAD_FOR_OUTPUT`
        // into one `RELOAD_OTHER` reload even when targeting a different spill
        // slot; multi-`SET` `PARALLEL` insns (e.g. `divmodsi4` with multiple
        // output reloads) skip `combine_reloads` (`reload.c:1451-1457`), so an
        // output store to a different spill slot allocates a fresh reload reg.
        auto is_multi_set_parallel = [](const RtlExpr& pat) {
          if (!pat.IsParallel()) return false;
          size_t count_sets = 0;
          for (const RtlExpr& ch : pat.children) {
            if (ch.IsSet() && ++count_sets >= 2) return true;
          }
          return false;
        };
        const bool is_pure_reader =
            (cur == idx + 1 && SetsAreDisjoint(insns[idx].write_regs, t_regs));
        bool same_out_slot = (cur == idx + 1) || !is_multi_set_parallel(insns[idx].parsed.pattern);
        if (!same_out_slot && t_regs.size() == 1) {
          const auto sit = live_spill_slot_off.find(*t_regs.begin());
          same_out_slot = (out_slot_off < 0) ||
                          (sit != live_spill_slot_off.end() && sit->second == out_slot_off);
        }
        const bool is_inherited_rmw_reload =
            (t_regs.size() == 1 && insns[idx].read_regs.contains(*t_regs.begin()) &&
             live_spill_regs.contains(*t_regs.begin()) &&
             !dangling_in_reload_regs.contains(*t_regs.begin()) && same_out_slot);
        if (is_pure_reader || is_inherited_rmw_reload) {
          if (has_md_scratch_wrap) {
            groups.push_back(ReloadGroup{
                .start = idx, .end = cur, .fpr = -2, .first_in_fpr = -1, .last_out_fpr = r_hi});
          }
          if (cur == idx + 1 && !SetsAreDisjoint(insns[idx].write_regs, t_regs)) {
            // Mirrors `reload1.c:3938` (`forget_old_reloads_1`): an inherited
            // RMW writing `*t_regs.begin()` without a matching output spill
            // store invalidates the cached reload register.
            live_spill_regs.erase(*t_regs.begin());
            live_spill_slot_off.erase(*t_regs.begin());
          }
          idx = cur;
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
        for (int r : used_regs) {
          live_spill_regs.insert(r);
          live_spill_slot_off[r] = (cur == idx + 2) ? out_slot_off : -1;
          dangling_in_reload_regs.erase(r);
        }
        idx = cur;
        continue;
      }
      ++idx;
    }

    const std::vector<std::vector<bool>> has_dep =
        BuildSched2HazardMatrix(insns, facts_s2, mm, allow_reg_clobber_bypass);
    const bool applied = TryApplyTwoRegRoundRobinGroupStep(
        body_start, is_fp_bank, spill_regs, gp64, fp64, mm, groups, has_dep, match_in_reload,
        match_out_reload, touched_spill_regs, verify_cand, &insns, allow_reg_clobber_bypass);
    if (applied) {
      any_modified = true;
      continue;
    }
    if (TryInterleaveTwoRegRoundRobinRun(groups, has_dep, verify_cand, &insns)) {
      any_modified = true;
      continue;
    }
    break;
  }
  return any_modified;
}

// Mirrors `reload1.c:702, 2229, 2271, 3716-3721, 3773-3778, 4757-4868`
// (`reload`, `new_spill_reg`, `compare_spill_regs`, `reload_as_needed`,
// `allocate_reload_reg`): at block 0 entry (`last_spill_reg = -1`), GCC
// allocates GPR reload spill registers circularly across the sorted
// function-wide `spill_regs[]` list (ordered `GPR < FPR < MD`,
// `config/mips/mips.h:1217-1238`), respecting `HARD_REGNO_MODE_OK` alignment
// and consecutive multi-word (`DImode`) spans. When `n_spills >= 2` and
// `sched2` reorders independent block-0 spill groups out of exact round-robin
// order (before any call/jump or intervening FP/MD spill wrap-around), restore
// the unique round-robin order verified against exact `kSched2` replay.
template <typename VerifyFn>
bool RestoreEntryBlockMultiRegGprRoundRobinOrder(
    const RtlControlFlowGraph& cfg, bool gp64, bool fp64,
    const absl::btree_set<int64_t>& proven_spill_offsets,
    const absl::btree_set<int>& cfg_proven_fp_spill_regs, const absl::btree_set<int>& use_pinned,
    const sched_model::RegFacts& facts_s2, const sched_model::MachineModel& mm,
    const VerifyFn& verify_cand, std::vector<ParsedBlockInsn>* insns_ptr) {
  auto& insns = *insns_ptr;
  if (cfg.rpo_blocks.empty() || insns.size() < 4 || proven_spill_offsets.empty()) {
    return false;
  }
  const int expected_base = cfg.sideband.frame_pointer_needed ? kMipsFpRegno : kMipsSpRegno;
  const B0PrologueGprSaves b0_prol =
      ScanB0PrologueGprSaves(cfg, /*b=*/0, insns, proven_spill_offsets, gp64, fp64);
  auto add_block_live_start = [&](size_t bk, absl::btree_set<int>* dst) {
    if (const auto it = cfg.sideband.basic_block_live_at_start.find(static_cast<int>(bk));
        it != cfg.sideband.basic_block_live_at_start.end()) {
      dst->insert(it->second.begin(), it->second.end());
    }
  };
  absl::btree_set<int> b0_live_out;
  for (size_t succ : cfg.rpo_blocks[0].successors) add_block_live_start(succ, &b0_live_out);
  for (size_t succ : cfg.rpo_blocks[0].addr_vec_targets) add_block_live_start(succ, &b0_live_out);
  if (cfg.rpo_blocks[0].successors.empty() && cfg.rpo_blocks[0].addr_vec_targets.empty()) {
    b0_live_out.insert(2);
    b0_live_out.insert(3);
  }
  // Do NOT seed `func_live_boundary` with `b0_prol.saved_regs`: callee-saved
  // GPRs chosen as reload spill regs (`reload1.c:2271`) are saved in B0's
  // prologue and therefore excluded from B0's live-in by
  // `CollectBlockLiveBoundary`.
  absl::btree_set<int> func_live_boundary;
  func_live_boundary.insert(use_pinned.begin(), use_pinned.end());
  for (size_t bk = 1; bk < cfg.rpo_blocks.size(); ++bk) {
    add_block_live_start(bk, &func_live_boundary);
  }
  const absl::btree_set<int> b0_live_boundary =
      CollectBlockLiveBoundary(cfg, /*b=*/0, b0_prol.saved_regs, 2, 3);
  func_live_boundary.insert(b0_live_boundary.begin(), b0_live_boundary.end());

  absl::btree_set<int> spill_words;
  absl::btree_set<int> fp_spill_words = cfg_proven_fp_spill_regs;
  for (const RtlBasicBlock& blk : cfg.rpo_blocks) {
    std::vector<ParsedBlockInsn> b_insns;
    b_insns.reserve(blk.instructions.size());
    bool ok = true;
    for (const std::string& raw : blk.instructions) {
      auto pn = ParsePatternAndNotes(raw);
      if (!pn.ok()) {
        ok = false;
        break;
      }
      b_insns.push_back(BuildParsedBlockInsn(std::move(*pn), gp64, fp64));
    }
    if (!ok) continue;
    for (size_t k = 0; k < b_insns.size(); ++k) {
      const RtlExpr& pat = b_insns[k].parsed.pattern;
      if (!pat.IsSet() || pat.children.size() != 2 || !pat.SetDest().IsHardReg() ||
          pat.SetDest().flags.integrated) {
        continue;
      }
      const int r = pat.SetDest().RegNo();
      const bool valid_gpr =
          (r >= 2 && r <= 25) || (r == kMipsFpRegno && !cfg.sideband.frame_pointer_needed);
      const bool valid_fpr = (r >= kMipsFirstFpr && r <= kMipsLastFpr);
      if ((!valid_gpr && !valid_fpr) || pat.SetSrc().flags.in_struct ||
          pat.SetSrc().flags.unchanging) {
        continue;
      }
      int base = -1;
      int64_t off = 0, sz = 0;
      if (!ExtractStackBaseDispMem(pat.SetSrc(), &base, &off, &sz) || base != expected_base ||
          !ResolveProvenBigEndianSpillOffset(off, sz, proven_spill_offsets, gp64).has_value()) {
        continue;
      }
      absl::btree_set<int> words;
      InsertRegSpan(r, pat.SetDest().mode, gp64, fp64, &words);
      if (!SetsAreDisjoint(words, func_live_boundary)) continue;
      if (valid_fpr) {
        fp_spill_words.insert(words.begin(), words.end());
        continue;
      }
      // Exclude call-argument loads (no non-call reader before call/jump/redef)
      // and `find_dummy_reload` loads (overwritten without spill writeback).
      bool non_dummy_consumer = false;
      for (size_t u = k + 1; u < b_insns.size(); ++u) {
        if (ContainsCallInExpr(b_insns[u].parsed.pattern)) break;
        if (!SetsAreDisjoint(b_insns[u].read_regs, words)) {
          if (SetsAreDisjoint(b_insns[u].write_regs, words)) {
            non_dummy_consumer = true;
          } else {
            for (size_t s = u + 1; s < b_insns.size(); ++s) {
              if (ContainsCallInExpr(b_insns[s].parsed.pattern) ||
                  IsJumpOrReturnExpr(b_insns[s].parsed.pattern)) {
                break;
              }
              const RtlExpr& sp = b_insns[s].parsed.pattern;
              int sb = -1;
              int64_t so = 0, ssz = 0;
              if (sp.IsSet() && sp.SetSrc().IsHardReg() && sp.SetSrc().RegNo() == r &&
                  sp.SetSrc().mode == pat.SetDest().mode &&
                  ExtractStackBaseDispMem(sp.SetDest(), &sb, &so, &ssz) && sb == expected_base &&
                  ResolveProvenBigEndianSpillOffset(so, ssz, proven_spill_offsets, gp64)
                      .has_value()) {
                non_dummy_consumer = true;
                break;
              }
              if (!SetsAreDisjoint(b_insns[s].write_regs, words)) break;
            }
          }
          break;
        }
        if (!SetsAreDisjoint(b_insns[u].write_regs, words) ||
            IsJumpOrReturnExpr(b_insns[u].parsed.pattern)) {
          break;
        }
      }
      if (non_dummy_consumer) {
        spill_words.insert(words.begin(), words.end());
      }
    }
  }
  if (spill_words.size() < 2) {
    return false;
  }
  bool has_spilled_hi = false;
  bool has_spilled_lo = false;
  DetectSpilledMdRegs(cfg, /*b=*/0, insns, &has_spilled_hi, &has_spilled_lo);
  const std::vector<int> sorted_spills(spill_words.begin(), spill_words.end());
  const int n_spills = static_cast<int>(sorted_spills.size());
  auto expected_next = [&](int last_idx, int nw, const absl::btree_set<int>& busy_regs) -> int {
    for (int step = 1; step <= n_spills; ++step) {
      const int idx = (last_idx + step) % n_spills;
      const int r = sorted_spills[static_cast<size_t>(idx)];
      if (nw > 1 && (r % nw) != 0) continue;
      bool span_ok = true;
      for (int w = 0; w < nw; ++w) {
        if (!spill_words.contains(r + w) || busy_regs.contains(r + w)) {
          span_ok = false;
          break;
        }
      }
      if (span_ok) return idx;
    }
    return -1;
  };
  auto is_proven_spill_mem = [&](const RtlExpr& e) -> bool {
    int base = -1;
    int64_t off = 0, sz = 0;
    return ExtractStackBaseDispMem(e, &base, &off, &sz) && base == expected_base &&
           ResolveProvenBigEndianSpillOffset(off, sz, proven_spill_offsets, gp64).has_value();
  };

  struct EntrySpillGroup {
    size_t start = 0;
    size_t end = 0;
    int reg = -1;
    int nregs = 1;
  };
  bool any_modified = false;
  for (int iter = 0; iter < 8; ++iter) {
    std::vector<EntrySpillGroup> groups;
    size_t idx = b0_prol.body_start;
    while (idx < insns.size()) {
      const RtlExpr& pat = insns[idx].parsed.pattern;
      if (ContainsCallInExpr(pat) || IsJumpOrReturnExpr(pat)) break;
      // Mirrors `reload1.c:3716-3721, 3775, 4757-4768, 4860` and
      // `config/mips/mips.h:1217-1238`: `spill_regs[]` is one sorted array
      // (`GPR < FPR < MD`), so an intervening FP (`32..63`) or `HI`/`LO`
      // (`64..65`) spill reload sets `last_spill_reg >= n_gpr_spills` and
      // wraps the next GPR reload back to `sorted_spills[0]`. Stop the B0
      // entry-prefix scan so post-wrap GPR groups are never misordered.
      const bool is_md_spill_reload =
          IsReloadMdOutputMove(insns[idx].parsed) ||
          HasSpilledMdScratchClobber(pat, has_spilled_hi, has_spilled_lo);
      const bool is_fp_spill_reload =
          !SetsAreDisjoint(insns[idx].write_regs, fp_spill_words) ||
          (pat.IsSet() && pat.children.size() == 2 && pat.SetSrc().IsHardReg() &&
           !pat.SetSrc().flags.integrated && pat.SetSrc().RegNo() >= kMipsFirstFpr &&
           pat.SetSrc().RegNo() <= kMipsLastFpr && is_proven_spill_mem(pat.SetDest()) &&
           !HasRegDeadNoteFor(insns[idx], pat.SetSrc().RegNo()));
      if (is_md_spill_reload || is_fp_spill_reload) break;
      const bool touches_spill = !SetsAreDisjoint(insns[idx].read_regs, spill_words) ||
                                 !SetsAreDisjoint(insns[idx].write_regs, spill_words);
      if (!touches_spill) {
        ++idx;
        continue;
      }
      // Pure reader of an already-loaded spill register inherits without
      // advancing `last_spill_reg`.
      if (SetsAreDisjoint(insns[idx].write_regs, spill_words)) {
        ++idx;
        continue;
      }
      if (!pat.IsSet() || !pat.SetDest().IsHardReg() || pat.SetDest().flags.integrated) break;
      const int r = pat.SetDest().RegNo();
      const RtlMachineMode mode = pat.SetDest().mode;
      const int nw = std::max(1, MipsHardRegNregs(r, mode, gp64, fp64));
      bool all_in = true;
      for (int w = 0; w < nw; ++w) {
        if (!spill_words.contains(r + w)) all_in = false;
      }
      if (!all_in) break;
      if (idx + 1 < insns.size()) {
        const RtlExpr& np = insns[idx + 1].parsed.pattern;
        if (np.IsSet() && np.SetSrc().IsHardReg() && np.SetSrc().RegNo() == r &&
            np.SetSrc().mode == mode && is_proven_spill_mem(np.SetDest()) &&
            !HasRegDeadNoteFor(insns[idx + 1], r)) {
          groups.push_back(EntrySpillGroup{.start = idx, .end = idx + 2, .reg = r, .nregs = nw});
          idx += 2;
          continue;
        }
      }
      if (is_proven_spill_mem(pat.SetSrc())) {
        groups.push_back(EntrySpillGroup{.start = idx, .end = idx + 1, .reg = r, .nregs = nw});
        ++idx;
        continue;
      }
      break;
    }
    if (groups.size() < 2) break;
    const std::vector<std::vector<bool>> has_dep = BuildSched2HazardMatrix(insns, facts_s2, mm);
    // Compute intra-block live-before sets from `b0_live_out` (NOT
    // `b0_live_boundary`, which includes `live_in[0]`) so `expected_next`
    // skips spill registers currently holding a live value at
    // `groups[gi].start` (`reload1.c:4757-4868`, `choose_reload_regs`).
    std::vector<absl::btree_set<int>> live_before(insns.size());
    absl::btree_set<int> cur_live = b0_live_out;
    for (size_t k = insns.size(); k > 0; --k) {
      const size_t i = k - 1;
      for (int w : insns[i].write_regs) cur_live.erase(w);
      cur_live.insert(insns[i].read_regs.begin(), insns[i].read_regs.end());
      live_before[i] = cur_live;
    }
    int last_idx = -1;
    bool step_applied = false;
    for (size_t gi = 0; gi < groups.size(); ++gi) {
      const absl::btree_set<int>& busy = live_before[groups[gi].start];
      const int exp_i = expected_next(last_idx, groups[gi].nregs, busy);
      if (exp_i >= 0 && sorted_spills[static_cast<size_t>(exp_i)] == groups[gi].reg) {
        last_idx = exp_i;
        continue;
      }
      for (size_t gj = gi + 1; gj < groups.size(); ++gj) {
        const int exp_j = expected_next(last_idx, groups[gj].nregs, busy);
        if (exp_j < 0 || sorted_spills[static_cast<size_t>(exp_j)] != groups[gj].reg) continue;
        // Direction 1: hoist `groups[gj]` directly ahead of `groups[gi]`.
        bool hoist_ok = true;
        for (size_t a = groups[gi].start; a < groups[gj].start && hoist_ok; ++a) {
          for (size_t m = groups[gj].start; m < groups[gj].end; ++m) {
            if (has_dep[a][m]) {
              hoist_ok = false;
              break;
            }
          }
        }
        if (hoist_ok) {
          std::vector<ParsedBlockInsn> cand = insns;
          std::rotate(cand.begin() + static_cast<ptrdiff_t>(groups[gi].start),
                      cand.begin() + static_cast<ptrdiff_t>(groups[gj].start),
                      cand.begin() + static_cast<ptrdiff_t>(groups[gj].end));
          if (verify_cand(cand)) {
            insns = std::move(cand);
            step_applied = true;
            break;
          }
        }
        // Direction 2: sink `groups[gi]` immediately after `groups[gj]`.
        if (TrySinkRoundRobinGroupPast(groups[gi].start, groups[gi].end, groups[gj].start,
                                       groups[gj].end, has_dep, verify_cand, &insns)) {
          step_applied = true;
          break;
        }
      }
      break;
    }
    if (!step_applied) break;
    any_modified = true;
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
  std::vector<bool> new_is_synth;
  new_insns.reserve(orig_insns.size());
  new_fusage.reserve(orig_insns.size());
  new_is_synth.reserve(orig_insns.size());

  auto push_orig = [&](size_t idx) {
    new_insns.push_back(orig_insns[idx]);
    if (has_synced_rtl && orig_rtl[idx].has_explicit_call_fusage) {
      new_fusage.push_back(orig_rtl[idx].call_fusage);
    } else {
      new_fusage.push_back(std::nullopt);
    }
    new_is_synth.push_back(has_synced_rtl && orig_rtl[idx].is_synthetic_rtl_expansion);
  };

  for (size_t idx : region.prefix_orig_indices) {
    push_orig(idx);
  }
  for (RtlLoopNoteKind nk : region.region_note_list) {
    new_insns.push_back(std::string(RtlLoopNoteKindToSexpr(nk)));
    new_fusage.push_back(std::nullopt);
    new_is_synth.push_back(false);
  }
  for (int sched_idx : order_in_sched) {
    const auto& insn = region.sched_block[static_cast<size_t>(sched_idx)];
    for (RtlLoopNoteKind nk : insn.leading_loop_notes) {
      new_insns.push_back(std::string(RtlLoopNoteKindToSexpr(nk)));
      new_fusage.push_back(std::nullopt);
      new_is_synth.push_back(false);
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
    if (i < new_is_synth.size() && new_is_synth[i]) {
      blk->rtl_insns[i].is_synthetic_rtl_expansion = true;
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

void UnscheduleSched1WithModel(RtlControlFlowGraph* cfg, const CompilationProfile& profile,
                               const StageGuidance& guidance) {
  const sched_model::MachineModel mm = sched_model::MachineModel::FromProfile(profile);
  sched_model::RegFacts facts =
      sched_model::RegFacts::FromCfg(*cfg, profile, sched_model::Phase::kSched1);
  RtlControlFlowGraph live_cfg = *cfg;
  ReconstructRtlLiveness(&live_cfg, profile,
                         {.reload_completed = false,
                          .update_reg_notes = false,
                          .preserve_phantom_pseudos = false,
                          .model_dead_insn_elimination = true});
  // Mirror `RunScheduleInsns` (`flow.c:1478-1518, 1705-1796, 2040-2065` +
  // `RestoreExistingFlowState` at `gcc_harness/function_hooks.cc:3260-3307`):
  // `ReconstructRtlLiveness` with `model_dead_insn_elimination = true` already
  // skips dead insns (`rtl_liveness.cc:1013-1015`) while preserving non-dead
  // hard-register `reg_n_sets` (`sched.c:2490`). Keep the `active_in_gcc_flow`
  // (`reg_live_length > 0`) guard strictly on the `cfg->sideband.reg_n_sets`
  // overlay loop so dead pseudos cannot trigger `birthing_insn_p`
  // (`sched.c:2490-2492`).
  facts.reg_n_sets.clear();
  facts.reg_n_sets.insert(live_cfg.sideband.reg_n_sets.begin(), live_cfg.sideband.reg_n_sets.end());
  auto active_in_gcc_flow = [&](int r) -> bool {
    const auto it = live_cfg.sideband.reg_live_length.find(r);
    return it != live_cfg.sideband.reg_live_length.end() && it->second > 0;
  };
  for (const auto& [r, sets] : cfg->sideband.reg_n_sets) {
    if (sets > 0 && active_in_gcc_flow(r)) {
      facts.reg_n_sets[r] = sets;
    }
  }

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
    const std::vector<int> default_preferred_order =
        sched_model::BuildCanonicalPreSched1PreferenceOrder(region.sched_block, b, facts, mm,
                                                            split_pairs);
    std::vector<int> preferred_order = default_preferred_order;
    bool using_guided_order = false;
    if (const auto git = guidance.preferred_input_insn_order.find(b);
        git != guidance.preferred_input_insn_order.end() && !git->second.empty()) {
      const size_t n = region.sched_block.size();
      absl::btree_map<size_t, int> orig_to_pos;
      for (size_t p = 0; p < n; ++p) {
        orig_to_pos[region.sched_orig_indices[p]] = static_cast<int>(p);
      }
      std::vector<int> guided_order;
      guided_order.reserve(n);
      std::vector<bool> seen_pos(n, false);
      for (size_t orig_idx : git->second) {
        const auto it = orig_to_pos.find(orig_idx);
        if (it != orig_to_pos.end() && !seen_pos[static_cast<size_t>(it->second)]) {
          seen_pos[static_cast<size_t>(it->second)] = true;
          guided_order.push_back(it->second);
          // Keep split `large_int` `(lui, ori)` pairs glued together when the
          // `lui` index carries provenance for the merged post-`InvertUpdateFlowInfo`
          // constant (`sched.c:3098, 4825-4854`).
          for (const sched_model::AdjacentPair& sp : split_pairs) {
            if (sp.first == it->second && sp.second >= 0 && static_cast<size_t>(sp.second) < n &&
                !seen_pos[static_cast<size_t>(sp.second)]) {
              seen_pos[static_cast<size_t>(sp.second)] = true;
              guided_order.push_back(sp.second);
            }
          }
        }
      }
      if (guided_order.size() >= 2) {
        if (default_preferred_order.size() == n) {
          for (int p : default_preferred_order) {
            if (p >= 0 && static_cast<size_t>(p) < n && !seen_pos[static_cast<size_t>(p)]) {
              seen_pos[static_cast<size_t>(p)] = true;
              guided_order.push_back(p);
            }
          }
        }
        for (size_t p = 0; p < n; ++p) {
          if (!seen_pos[p]) {
            seen_pos[p] = true;
            guided_order.push_back(static_cast<int>(p));
          }
        }
        preferred_order = std::move(guided_order);
        using_guided_order = true;
      }
    }

    auto violates_b0_prefix_skip = [&](absl::Span<const int> cand) -> bool {
      // Never place a `sched.c:3197-3214` hard-reg-source copy at index 0 of
      // block 0's scheduled region (unless index 0 already matched it), as GCC
      // would absorb it into the unscheduled prefix on forward replay.
      return b == 0 && !cand.empty() && cand[0] != 0 &&
             !sched_model::IsSched1Block0PrefixAbsorbable(region.sched_block[0]) &&
             sched_model::IsSched1Block0PrefixAbsorbable(
                 region.sched_block[static_cast<size_t>(cand[0])]);
    };

    auto run_invert_for_block =
        [&](absl::Span<const sched_model::Insn> block_view) -> std::optional<std::vector<int>> {
      std::optional<std::vector<int>> cand =
          sched_model::InvertBlockOrder(block_view, facts, mm, sched_model::Phase::kSched1,
                                        live_at_end, preferred_order, split_pairs);
      if (using_guided_order && (!cand.has_value() || violates_b0_prefix_skip(*cand))) {
        cand = sched_model::InvertBlockOrder(block_view, facts, mm, sched_model::Phase::kSched1,
                                             live_at_end, default_preferred_order, split_pairs);
      }
      if (cand.has_value() && violates_b0_prefix_skip(*cand) && !default_preferred_order.empty()) {
        cand = sched_model::InvertBlockOrder(block_view, facts, mm, sched_model::Phase::kSched1,
                                             live_at_end, /*preferred_order=*/{}, split_pairs);
      }
      if (cand.has_value() && violates_b0_prefix_skip(*cand) && !split_pairs.empty()) {
        cand = sched_model::InvertBlockOrder(block_view, facts, mm, sched_model::Phase::kSched1,
                                             live_at_end, /*preferred_order=*/{},
                                             /*preferred_adjacent=*/{});
      }
      if (cand.has_value() && violates_b0_prefix_skip(*cand)) {
        return std::nullopt;
      }
      return cand;
    };

    std::optional<std::vector<int>> inv = run_invert_for_block(region.sched_block);
    if (!inv.has_value() && !split_pairs.empty()) {
      // Mirrors `sched.c:4825-4848` (`try_split` before `schedule_block`):
      // split `large_int` pairs (`config/mips/mips.md:3208-3221`) are fresh
      // insns created after `flow`, so they enter `sched_analyze` with empty
      // `LOG_LINKS` (e.g., a partial-word `SUBREG` `lui` has `REG_DEP_OUTPUT`
      // from a prior full-register write rather than a `flow.c:2076-2092`
      // `kTrue` link). Retry with `created_by_sched1_split = true` so
      // `InvertUpdateFlowInfoForSched1Replay` can recombine them.
      std::vector<sched_model::Insn> split_marked_block = region.sched_block;
      for (const sched_model::AdjacentPair& sp : split_pairs) {
        if (sp.first >= 0 && static_cast<size_t>(sp.first) < split_marked_block.size()) {
          split_marked_block[static_cast<size_t>(sp.first)].created_by_sched1_split = true;
        }
        if (sp.second >= 0 && static_cast<size_t>(sp.second) < split_marked_block.size()) {
          split_marked_block[static_cast<size_t>(sp.second)].created_by_sched1_split = true;
        }
      }
      inv = run_invert_for_block(split_marked_block);
    }
    if (inv.has_value()) {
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
      const bool live_at_exit =
          info.is_exit_block &&
          (!info.use_pinned_regs.empty() ? info.use_pinned_regs.contains(r)
                                         : (r == 2 || r == 3 || r == 32 || r == 33));
      if (info.live_at_end.contains(r) || live_at_exit) {
        return false;
      }
    }
  }
  return true;
}

// Returns true when any word of `(reg:mode regno)` written at `idx` reaches the
// end of the basic block live (`live_at_end` or function return `live_at_exit`)
// without being overwritten or clobbered by a later call. Per `reload1.c:2229,
// 3445-3508, 4757-4868`, a reload register allocated for an input reload
// (including `reload.c:1490-1560` `combine_reloads`) is block-local and never
// reaches block exit live.
bool IsWrittenHardRegSpanLiveOutOfBlock(const PostReloadBlockSchedInfo& info,
                                        absl::Span<const sched_model::Insn> block, int idx,
                                        int regno, RtlMachineMode mode,
                                        const sched_model::MachineModel& mm) {
  const int nr = std::max(1, mm.HardRegNRegs(regno, mode));
  for (int w = 0; w < nr; ++w) {
    const int r = regno + w;
    bool killed = false;
    for (int k = idx + 1; k < info.n; ++k) {
      if (info.writes[static_cast<size_t>(k)].contains(r) ||
          (block[static_cast<size_t>(k)].kind == sched_model::Insn::Kind::kCall &&
           mm.CallUsed(r))) {
        killed = true;
        break;
      }
    }
    if (!killed) {
      const bool live_at_exit =
          info.is_exit_block &&
          (!info.use_pinned_regs.empty() ? info.use_pinned_regs.contains(r)
                                         : (r == 2 || r == 3 || r == 32 || r == 33));
      if (info.live_at_end.contains(r) || live_at_exit) {
        return true;
      }
    }
  }
  return false;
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
    const RtlExpr& src_inner =
        ((s.SetSrc().op == RtlOp::kZeroExtend || s.SetSrc().op == RtlOp::kSignExtend) &&
         s.SetSrc().children.size() == 1)
            ? s.SetSrc().children[0]
            : s.SetSrc();
    int kbase = -1;
    int64_t koff = 0, ksz = 0;
    return !(
        ExtractStackBaseDispMem(src_inner, &kbase, &koff, &ksz) && kbase == expected_base &&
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

// Collects GPRs (`2..25`) loaded from a proven reload spill slot inside
// `block[body_lo..body_hi)` (`reload1.c:517-524, 5641-6130`).
absl::btree_set<int> CollectBlockProvenGprSpillLoadRegs(
    absl::Span<const sched_model::Insn> block, int body_lo, int body_hi, int expected_base,
    const PostReloadFrameSlotClassification& frame_slots, bool gp64) {
  absl::btree_set<int> regs;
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
                                          gp64)
            .has_value()) {
      regs.insert(p.SetDest().RegNo());
    }
  }
  return regs;
}

// Mirrors `reload1.c:517-524, 5186-5258, 5641-6130`: returns true iff an input
// reload into `[rel_r, rel_r + nr)` consumed at `cons` either dies after `cons`
// without `(REG_DEAD rel_r)` or is inherited by subsequent read-only consumers
// in `(cons, body_hi)` and dies after its last consumer `last_u` with no
// intervening call, jump, write to `rel_words`, or `(REG_DEAD rel_r)`.
bool IsInheritedReadOnlyInputReloadChainDead(const PostReloadBlockSchedInfo& info,
                                             absl::Span<const sched_model::Insn> block, int cons,
                                             int body_hi, int rel_r, RtlMachineMode rel_mode,
                                             const absl::btree_set<int>& rel_words,
                                             const sched_model::MachineModel& mm) {
  if (HasRegDeadCoveringSpan(block[static_cast<size_t>(cons)].pn, rel_r, rel_mode, mm)) {
    return false;
  }
  if (IsHardRegSpanDeadAfter(info, block, cons, rel_r, rel_mode, mm)) {
    return true;
  }
  if (!SetsAreDisjoint(info.writes[static_cast<size_t>(cons)], rel_words)) {
    return false;
  }
  for (int k = cons + 1; k < body_hi; ++k) {
    if (block[static_cast<size_t>(k)].kind == sched_model::Insn::Kind::kCall ||
        block[static_cast<size_t>(k)].kind == sched_model::Insn::Kind::kJump ||
        !SetsAreDisjoint(info.writes[static_cast<size_t>(k)], rel_words)) {
      return false;
    }
    if (!SetsAreDisjoint(info.reads[static_cast<size_t>(k)], rel_words)) {
      if (HasRegDeadCoveringSpan(block[static_cast<size_t>(k)].pn, rel_r, rel_mode, mm)) {
        return false;
      }
      if (IsHardRegSpanDeadAfter(info, block, k, rel_r, rel_mode, mm)) {
        return true;
      }
    }
  }
  return false;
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
  const absl::btree_set<int> block_proven_gpr_spills = CollectBlockProvenGprSpillLoadRegs(
      block, body_lo, body_hi, expected_base, frame_slots, mm.Target64Bit());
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
    if (is_plain_stack_reload) {
      const bool cons_has_src_mem_dead = std::any_of(
          block[static_cast<size_t>(cons)].pn.reg_notes.begin(),
          block[static_cast<size_t>(cons)].pn.reg_notes.end(), [&](const RtlRegNote& note) {
            return note.kind == RtlMachineMode::kRegDead && note.datum == pat.SetSrc();
          });
      if (!dead_after || (!cons_has_dead && !cons_has_src_mem_dead)) {
        continue;
      }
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
          !cons_is_jump && block[static_cast<size_t>(i)].pn.reg_notes.empty() && !cons_has_dead &&
          !cons_writes_rel;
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
    if (is_cd_load && ((!cons_writes_rel && !dead_after) || cons_has_dead)) {
      continue;
    }
    if (is_ci_spill_load && !IsInheritedReadOnlyInputReloadChainDead(
                                info, block, cons, body_hi, rel_r, rel_mode, rel_words, mm)) {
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
      const bool jump_without_input_reload =
          block[static_cast<size_t>(first_user)].kind == sched_model::Insn::Kind::kJump &&
          anchor == first_user;
      absl::btree_set<int> grp_indices;
      if (jump_without_input_reload) {
        for (const CallerSaveRestoreItem& item : grp) {
          grp_indices.insert(item.idx);
        }
      }
      for (size_t k = 0; k < grp.size(); ++k) {
        const int nxt = (k + 1 < grp.size()) ? grp[k + 1].idx : anchor;
        // Mirrors `caller-save.c:498-504`: end-of-block caller-save restores
        // before a `JUMP_INSN` with no folded input reload must not hoist a
        // later restore above an intervening instruction feeding `first_user`.
        if (jump_without_input_reload && k + 1 < grp.size() && grp[k].idx < nxt) {
          bool separated_by_jump_feeder = false;
          for (int m = grp[k].idx + 1; m < nxt; ++m) {
            if (!grp_indices.contains(m) &&
                info.reach[static_cast<size_t>(m)][static_cast<size_t>(first_user)]) {
              separated_by_jump_feeder = true;
              break;
            }
          }
          if (separated_by_jump_feeder) {
            continue;
          }
        }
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

// Directly hoists `mips_expand_prologue`'s canonical block-0 prologue sequence
// (`plan.canonical_order` -> `plan.insert_pos`) when `kSched2` interleaved
// saves past body instructions and `InvertBlockOrder` could not resolve all
// saves within its refinement cap, strictly gated on `BlockReplaysSched2Target`.
std::optional<RtlBasicBlock> TryBuildCanonicalHoistedPrologueBlock0(
    const RtlBasicBlock& blk, const RtlBasicBlock& target_blk,
    const sched_model::RegFacts& facts_s2, const sched_model::MachineModel& mm,
    const absl::btree_set<int>& live_at_end_s2) {
  const sched_model::ParsedSchedRegion cur_reg =
      sched_model::ParseBlockForSchedModel(blk, 0, sched_model::Phase::kSched2);
  const sched_model::ParsedSchedRegion target_reg =
      sched_model::ParseBlockForSchedModel(target_blk, 0, sched_model::Phase::kSched2);
  if (!cur_reg.valid || !target_reg.valid || cur_reg.has_mid_block_loop_barrier ||
      cur_reg.sched_block.size() != target_reg.sched_block.size()) {
    return std::nullopt;
  }
  const int n = static_cast<int>(cur_reg.sched_block.size());
  const sched_model::PostReloadBodyBounds bounds =
      sched_model::FindPostReloadBodyBounds(cur_reg.sched_block, 0);
  if (sched_model::FindInterleavedPrologueSaveBodyIndices(cur_reg.sched_block, bounds, 0, mm)
          .empty()) {
    return std::nullopt;
  }
  const sched_model::Block0ProloguePlan plan =
      sched_model::AnalyzeBlock0ProloguePlan(cur_reg.sched_block, bounds, mm);
  if (plan.canonical_order.empty()) return std::nullopt;
  std::vector<int> perm;
  perm.reserve(static_cast<size_t>(n));
  for (int i = 0; i < plan.insert_pos; ++i) {
    if (!plan.prologue_indices.contains(i)) perm.push_back(i);
  }
  perm.insert(perm.end(), plan.canonical_order.begin(), plan.canonical_order.end());
  for (int i = plan.insert_pos; i < n; ++i) {
    if (!plan.prologue_indices.contains(i)) perm.push_back(i);
  }
  if (static_cast<int>(perm.size()) != n) return std::nullopt;
  RtlBasicBlock hoisted = blk;
  ApplyReorderedSchedRegion(&hoisted, cur_reg, perm);
  const sched_model::ParsedSchedRegion hoisted_reg =
      sched_model::ParseBlockForSchedModel(hoisted, 0, sched_model::Phase::kSched2);
  if (!BlockReplaysSched2Target(hoisted_reg, target_reg, facts_s2, mm, live_at_end_s2)) {
    return std::nullopt;
  }
  return hoisted;
}

// Mirrors `function.c:5516-5611` (`thread_prologue_and_epilogue_insns`) and
// `config/mips/mips.c:4891-5063`: if `cur_region` already has a clean
// (non-interleaved) block-0 prologue, ensure `*inv_in_target` does not
// re-interleave prologue saves into the body (which could pass `sched2` replay
// only while the prologue stays interleaved, then break after prologue
// stripping/re-insertion). If re-interleaved, attempts canonical hoisting and
// verifies exact `BlockReplaysSched2Target`; returns false if unhoistable.
bool TryPreserveCleanBlock0PrologueInTargetPerm(size_t b,
                                                const sched_model::ParsedSchedRegion& cur_region,
                                                const sched_model::ParsedSchedRegion& target_region,
                                                const sched_model::RegFacts& facts_s2,
                                                const sched_model::MachineModel& mm,
                                                const absl::btree_set<int>& live_at_end,
                                                std::vector<int>* inv_in_target) {
  if (b != 0 || inv_in_target == nullptr) {
    return true;
  }
  const int n = static_cast<int>(target_region.sched_block.size());
  if (static_cast<int>(inv_in_target->size()) != n) {
    return false;
  }
  const sched_model::PostReloadBodyBounds cur_bounds =
      sched_model::FindPostReloadBodyBounds(cur_region.sched_block, /*block_idx=*/0);
  if (!sched_model::FindInterleavedPrologueSaveBodyIndices(cur_region.sched_block, cur_bounds, 0,
                                                           mm)
           .empty()) {
    return true;
  }
  std::vector<sched_model::Insn> cand_seq;
  cand_seq.reserve(static_cast<size_t>(n));
  for (int pos = 0; pos < n; ++pos) {
    sched_model::Insn insn =
        target_region.sched_block[static_cast<size_t>((*inv_in_target)[static_cast<size_t>(pos)])];
    insn.luid = pos;
    cand_seq.push_back(std::move(insn));
  }
  const sched_model::PostReloadBodyBounds cand_bounds =
      sched_model::FindPostReloadBodyBounds(cand_seq, /*block_idx=*/0);
  if (sched_model::FindInterleavedPrologueSaveBodyIndices(cand_seq, cand_bounds, 0, mm).empty()) {
    return true;
  }
  const sched_model::Block0ProloguePlan plan =
      sched_model::AnalyzeBlock0ProloguePlan(cand_seq, cand_bounds, mm);
  if (plan.canonical_order.empty()) {
    return false;
  }
  std::vector<int> hoist_perm;
  hoist_perm.reserve(static_cast<size_t>(n));
  for (int i = 0; i < plan.insert_pos; ++i) {
    if (!plan.prologue_indices.contains(i)) {
      hoist_perm.push_back(i);
    }
  }
  hoist_perm.insert(hoist_perm.end(), plan.canonical_order.begin(), plan.canonical_order.end());
  for (int i = plan.insert_pos; i < n; ++i) {
    if (!plan.prologue_indices.contains(i)) {
      hoist_perm.push_back(i);
    }
  }
  if (static_cast<int>(hoist_perm.size()) != n) {
    return false;
  }
  std::vector<int> hoisted_in_target(static_cast<size_t>(n));
  std::vector<sched_model::Insn> hoisted_seq;
  hoisted_seq.reserve(static_cast<size_t>(n));
  for (int pos = 0; pos < n; ++pos) {
    const int src_pos = hoist_perm[static_cast<size_t>(pos)];
    const int t = (*inv_in_target)[static_cast<size_t>(src_pos)];
    hoisted_in_target[static_cast<size_t>(pos)] = t;
    sched_model::Insn insn = target_region.sched_block[static_cast<size_t>(t)];
    insn.luid = pos;
    hoisted_seq.push_back(std::move(insn));
  }
  const sched_model::PostReloadBodyBounds hoisted_bounds =
      sched_model::FindPostReloadBodyBounds(hoisted_seq, /*block_idx=*/0);
  if (!sched_model::FindInterleavedPrologueSaveBodyIndices(hoisted_seq, hoisted_bounds, 0, mm)
           .empty()) {
    return false;
  }
  sched_model::ParsedSchedRegion hoisted_reg = target_region;
  hoisted_reg.sched_block = std::move(hoisted_seq);
  if (!BlockReplaysSched2Target(hoisted_reg, target_region, facts_s2, mm, live_at_end)) {
    return false;
  }
  *inv_in_target = std::move(hoisted_in_target);
  return true;
}

// Unified `sched_model`-driven post-reload (`kSched2`) single-block unscheduler
// (`sched.c:1658-2273, 2385-2429, 3144-3939, 4803-4821`). Every emitted block
// order is strictly verified against exact `Schedule(Q, kSched2) == P` via
// `sched_model::InvertBlockOrder` and `PreservesSched2OrderSafety`.
void UnscheduleSched2BlockWithOptions(RtlBasicBlock* blk_ptr, const RtlBasicBlock& target_blk,
                                      size_t b, const sched_model::RegFacts& facts_s2,
                                      const sched_model::MachineModel& mm,
                                      const sched_model::PostReloadStackBounds& stack_bounds,
                                      const PostReloadFrameSlotClassification& frame_slots,
                                      const absl::btree_set<int>& live_at_end,
                                      bool frame_pointer_needed, bool runs_sched1,
                                      bool include_heuristics) {
  RtlBasicBlock& blk = *blk_ptr;
  const sched_model::ParsedSchedRegion target_region =
      sched_model::ParseBlockForSchedModel(target_blk, b, sched_model::Phase::kSched2);
  if (!target_region.valid || target_region.sched_block.size() <= 1) {
    return;
  }
  const int n = static_cast<int>(target_region.sched_block.size());
  const sched_model::PostReloadBodyBounds target_bounds =
      sched_model::FindPostReloadBodyBounds(target_region.sched_block, b);
  absl::btree_set<int> target_excluded_prologue =
      sched_model::FindInterleavedPrologueSaveBodyIndices(target_region.sched_block, target_bounds,
                                                          b, mm);
  if (b == 0 && target_bounds.prologue_end < target_bounds.epilogue_begin) {
    int unused_leading_end = 0;
    for (const auto& [_, shift_idx] : CollectInterleavedPrologueStructShifts(
             target_region.sched_block, target_bounds.epilogue_begin, &unused_leading_end)) {
      if (shift_idx >= target_bounds.prologue_end) {
        target_excluded_prologue.insert(shift_idx - target_bounds.prologue_end);
      }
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
                                      blk.successors.empty(), frame_pointer_needed);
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
    std::optional<std::vector<int>> inv_in_target = sched_model::InvertBlockOrder(
        target_region.sched_block, facts_s2, mm, sched_model::Phase::kSched2, live_at_end,
        pref_in_target, adj_in_target);
    if (!inv_in_target.has_value()) {
      return false;
    }
    if (!TryPreserveCleanBlock0PrologueInTargetPerm(b, cur_region, target_region, facts_s2, mm,
                                                    live_at_end, &*inv_in_target)) {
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
      const int ci = target_to_cur[static_cast<size_t>((*inv_in_target)[static_cast<size_t>(pos)])];
      inv_in_cur[static_cast<size_t>(pos)] = ci;
      if (ci != pos) {
        inv_differs = true;
      }
    }
    if (!inv_differs) {
      return false;
    }
    if (!bypass_safety_for_illegal_noop &&
        !sched_model::PreservesSched2OrderSafety(
            target_region.sched_block, *inv_in_target, target_bounds.prologue_end,
            target_bounds.epilogue_begin, live_at_end, facts_s2, mm,
            /*allow_pure_reader_reg_dead_transfer=*/false, stack_bounds,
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

    if (b == 0) {
      if (std::optional<RtlBasicBlock> hoisted =
              TryBuildCanonicalHoistedPrologueBlock0(blk, target_blk, facts_s2, mm, live_at_end);
          hoisted.has_value()) {
        blk = std::move(*hoisted);
        applied_verified_mask = true;
      }
    }

    if (include_heuristics &&
        try_apply_mask(Sched2PrefRuleMask::kAll, /*include_sibling_swaps=*/true)) {
      applied_verified_mask = true;
    } else if (include_heuristics &&
               try_apply_mask(Sched2PrefRuleMask::kAll, /*include_sibling_swaps=*/false)) {
      applied_verified_mask = true;
      try_apply_mask(Sched2PrefRuleMask::kReloads, /*include_sibling_swaps=*/true);
    } else {
      // Incremental per-rule application (also used when `include_heuristics == false`
      // to keep `sched1`-scheduled order intact while restoring prologue/caller-save/reloads).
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
      if (include_heuristics) {
        applied_verified_mask |=
            try_apply_mask(Sched2PrefRuleMask::kSchedHeuristics, /*include_sibling_swaps=*/false);
      }
    }
    if (b == 0) {
      if (std::optional<RtlBasicBlock> hoisted =
              TryBuildCanonicalHoistedPrologueBlock0(blk, target_blk, facts_s2, mm, live_at_end);
          hoisted.has_value()) {
        blk = std::move(*hoisted);
        applied_verified_mask = true;
      }
    }
  }
  if (!applied_verified_mask) {
    RepairNonFixedPointSched2Block(&blk, target_region, b, target_buckets, facts_s2, mm,
                                   live_at_end);
  }
}

uint64_t MixStage3Hash(uint64_t h, uint64_t v) {
  h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
  return h;
}

void HashStage3String(const std::string& s, uint64_t* h) {
  *h = MixStage3Hash(*h, s.size());
  for (unsigned char c : s) {
    *h = MixStage3Hash(*h, c);
  }
}

void HashStage3BasicBlock(const RtlBasicBlock& blk, uint64_t* h) {
  *h = MixStage3Hash(*h, blk.id);
  *h = MixStage3Hash(*h, blk.start_vram);
  *h = MixStage3Hash(*h, blk.end_vram);
  *h = MixStage3Hash(*h, (blk.has_label ? 1ULL : 0ULL) | (blk.has_trailing_barrier ? 2ULL : 0ULL) |
                             (blk.has_unreachable_entry_label ? 4ULL : 0ULL));
  *h = MixStage3Hash(*h, blk.instructions.size());
  for (const std::string& s : blk.instructions) {
    HashStage3String(s, h);
  }
  *h = MixStage3Hash(*h, blk.successors.size());
  for (size_t s : blk.successors) {
    *h = MixStage3Hash(*h, s);
  }
  *h = MixStage3Hash(*h, blk.predecessors.size());
  for (size_t p : blk.predecessors) {
    *h = MixStage3Hash(*h, p);
  }
  *h = MixStage3Hash(*h, blk.addr_vec_targets.size());
  for (size_t t : blk.addr_vec_targets) {
    *h = MixStage3Hash(*h, t);
  }
  *h = MixStage3Hash(*h, blk.rtl_insns.size());
  for (const RtlInsn& insn : blk.rtl_insns) {
    *h = MixStage3Hash(*h, static_cast<uint64_t>(insn.idiom_kind));
    *h = MixStage3Hash(*h, insn.vram);
    *h = MixStage3Hash(*h, (insn.is_prologue_insn ? 1ULL : 0ULL) |
                               (insn.is_synthetic_rtl_expansion ? 2ULL : 0ULL) |
                               (insn.has_explicit_call_fusage ? 4ULL : 0ULL) |
                               (insn.loop_note_kind.has_value()
                                    ? (static_cast<uint64_t>(*insn.loop_note_kind) + 1ULL) << 4
                                    : 0ULL));
    *h = MixStage3Hash(*h, insn.call_fusage.size());
    *h = MixStage3Hash(*h, insn.machine_instructions.size());
  }
}

bool SameStage3BasicBlock(const RtlBasicBlock& ba, const RtlBasicBlock& bb) {
  if (ba.id != bb.id || ba.start_vram != bb.start_vram || ba.end_vram != bb.end_vram ||
      ba.instructions != bb.instructions || ba.successors != bb.successors ||
      ba.predecessors != bb.predecessors || ba.addr_vec_targets != bb.addr_vec_targets ||
      ba.has_label != bb.has_label || ba.has_trailing_barrier != bb.has_trailing_barrier ||
      ba.has_unreachable_entry_label != bb.has_unreachable_entry_label ||
      ba.rtl_insns.size() != bb.rtl_insns.size()) {
    return false;
  }
  for (size_t j = 0; j < ba.rtl_insns.size(); ++j) {
    const RtlInsn& ia = ba.rtl_insns[j];
    const RtlInsn& ib = bb.rtl_insns[j];
    if (ia.canonical_pattern != ib.canonical_pattern ||
        ia.rtl_sexpr_pattern != ib.rtl_sexpr_pattern || ia.idiom_kind != ib.idiom_kind ||
        ia.vram != ib.vram || ia.is_prologue_insn != ib.is_prologue_insn ||
        ia.is_synthetic_rtl_expansion != ib.is_synthetic_rtl_expansion ||
        ia.loop_note_kind != ib.loop_note_kind ||
        ia.has_explicit_call_fusage != ib.has_explicit_call_fusage ||
        ia.call_fusage != ib.call_fusage ||
        ia.machine_instructions.size() != ib.machine_instructions.size()) {
      return false;
    }
    for (size_t k = 0; k < ia.machine_instructions.size(); ++k) {
      if (ia.machine_instructions[k].raw_word != ib.machine_instructions[k].raw_word ||
          ia.machine_instructions[k].vram != ib.machine_instructions[k].vram ||
          ia.machine_instructions[k].unscheduled_clobber_reg !=
              ib.machine_instructions[k].unscheduled_clobber_reg ||
          ia.machine_instructions[k].was_unscheduled_delay_slot !=
              ib.machine_instructions[k].was_unscheduled_delay_slot) {
        return false;
      }
    }
  }
  return true;
}

struct Stage3MachineKey {
  sched_model::MipsCpu cpu = sched_model::MipsCpu::kR3000;
  int mips_isa = 1;
  int optimize = 2;
  bool target_64bit = false;
  bool target_float64 = false;

  static Stage3MachineKey From(const sched_model::MachineModel& mm) {
    return Stage3MachineKey{.cpu = mm.Cpu(),
                            .mips_isa = mm.MipsIsa(),
                            .optimize = mm.Optimize(),
                            .target_64bit = mm.Target64Bit(),
                            .target_float64 = mm.TargetFloat64()};
  }

  bool operator==(const Stage3MachineKey& o) const {
    return cpu == o.cpu && mips_isa == o.mips_isa && optimize == o.optimize &&
           target_64bit == o.target_64bit && target_float64 == o.target_float64;
  }

  void HashInto(uint64_t* h) const {
    *h = MixStage3Hash(*h, static_cast<uint64_t>(cpu));
    *h = MixStage3Hash(*h, static_cast<uint64_t>(mips_isa));
    *h = MixStage3Hash(*h, static_cast<uint64_t>(optimize));
    *h = MixStage3Hash(*h, (target_64bit ? 1ULL : 0ULL) | (target_float64 ? 2ULL : 0ULL));
  }
};

struct Stage3FactsKey {
  bool frame_pointer_needed = false;
  int max_reg_num = kMipsFirstPseudoRegister;
  absl::btree_map<int, int> reg_n_sets;
  absl::btree_map<int, int> reg_n_calls_crossed;
  absl::btree_map<int, RtlExpr> reg_known_value;
  absl::btree_set<int> reg_known_equiv_p;

  static Stage3FactsKey From(const sched_model::RegFacts& f) {
    return Stage3FactsKey{.frame_pointer_needed = f.frame_pointer_needed,
                          .max_reg_num = f.max_reg_num,
                          .reg_n_sets = f.reg_n_sets,
                          .reg_n_calls_crossed = f.reg_n_calls_crossed,
                          .reg_known_value = f.reg_known_value,
                          .reg_known_equiv_p = f.reg_known_equiv_p};
  }

  bool operator==(const Stage3FactsKey& o) const {
    return frame_pointer_needed == o.frame_pointer_needed && max_reg_num == o.max_reg_num &&
           reg_n_sets == o.reg_n_sets && reg_n_calls_crossed == o.reg_n_calls_crossed &&
           reg_known_equiv_p == o.reg_known_equiv_p && reg_known_value == o.reg_known_value;
  }

  void HashInto(uint64_t* h) const {
    *h = MixStage3Hash(*h, frame_pointer_needed ? 1ULL : 0ULL);
    *h = MixStage3Hash(*h, static_cast<uint64_t>(max_reg_num));
    *h = MixStage3Hash(*h, reg_n_sets.size());
    for (const auto& [r, v] : reg_n_sets) {
      *h = MixStage3Hash(*h, (static_cast<uint64_t>(r) << 32) ^ static_cast<uint32_t>(v));
    }
    *h = MixStage3Hash(*h, reg_n_calls_crossed.size());
    for (const auto& [r, v] : reg_n_calls_crossed) {
      *h = MixStage3Hash(*h, (static_cast<uint64_t>(r) << 32) ^ static_cast<uint32_t>(v));
    }
    *h = MixStage3Hash(*h, reg_known_value.size());
    for (const auto& [r, _] : reg_known_value) {
      *h = MixStage3Hash(*h, static_cast<uint64_t>(r));
    }
    *h = MixStage3Hash(*h, reg_known_equiv_p.size());
    for (int r : reg_known_equiv_p) {
      *h = MixStage3Hash(*h, static_cast<uint64_t>(r) ^ 0x55aaULL);
    }
  }
};

struct Stage3StackBoundsKey {
  bool valid = false;
  bool frame_pointer_needed = false;
  int64_t starting_frame_offset = 0;
  int64_t frame_size = 0;
  bool has_stack_slot_access_info = false;
  absl::btree_set<int64_t> stack_slot_load_offsets;
  absl::btree_set<int64_t> stack_slot_store_offsets;
  absl::btree_set<int64_t> caller_save_slot_offsets;
  int64_t min_valid_reload_spill_offset = 0;
  int64_t callee_saved_area_offset = -1;
  absl::btree_set<int> saved_callee_saved_regs;
  absl::btree_set<std::pair<int, int>> cfg_copy_pairs;
  absl::btree_set<int> cfg_call_crossing_regs;

  static Stage3StackBoundsKey From(const sched_model::PostReloadStackBounds& b) {
    return Stage3StackBoundsKey{
        .valid = b.valid,
        .frame_pointer_needed = b.frame_pointer_needed,
        .starting_frame_offset = b.starting_frame_offset,
        .frame_size = b.frame_size,
        .has_stack_slot_access_info = b.has_stack_slot_access_info,
        .stack_slot_load_offsets = b.stack_slot_load_offsets,
        .stack_slot_store_offsets = b.stack_slot_store_offsets,
        .caller_save_slot_offsets = b.caller_save_slot_offsets,
        .min_valid_reload_spill_offset = b.min_valid_reload_spill_offset,
        .callee_saved_area_offset = b.callee_saved_area_offset,
        .saved_callee_saved_regs = b.saved_callee_saved_regs,
        .cfg_copy_pairs = b.cfg_copy_pairs,
        .cfg_call_crossing_regs = b.cfg_call_crossing_regs,
    };
  }

  bool operator==(const Stage3StackBoundsKey& o) const {
    return valid == o.valid && frame_pointer_needed == o.frame_pointer_needed &&
           starting_frame_offset == o.starting_frame_offset && frame_size == o.frame_size &&
           has_stack_slot_access_info == o.has_stack_slot_access_info &&
           min_valid_reload_spill_offset == o.min_valid_reload_spill_offset &&
           callee_saved_area_offset == o.callee_saved_area_offset &&
           stack_slot_load_offsets == o.stack_slot_load_offsets &&
           stack_slot_store_offsets == o.stack_slot_store_offsets &&
           caller_save_slot_offsets == o.caller_save_slot_offsets &&
           saved_callee_saved_regs == o.saved_callee_saved_regs &&
           cfg_copy_pairs == o.cfg_copy_pairs && cfg_call_crossing_regs == o.cfg_call_crossing_regs;
  }

  void HashInto(uint64_t* h) const {
    *h = MixStage3Hash(*h, (valid ? 1ULL : 0ULL) | (frame_pointer_needed ? 2ULL : 0ULL) |
                               (has_stack_slot_access_info ? 4ULL : 0ULL));
    *h = MixStage3Hash(*h, static_cast<uint64_t>(starting_frame_offset));
    *h = MixStage3Hash(*h, static_cast<uint64_t>(frame_size));
    *h = MixStage3Hash(*h, static_cast<uint64_t>(min_valid_reload_spill_offset));
    *h = MixStage3Hash(*h, static_cast<uint64_t>(callee_saved_area_offset));
    for (int64_t v : stack_slot_load_offsets) *h = MixStage3Hash(*h, static_cast<uint64_t>(v));
    for (int64_t v : stack_slot_store_offsets) *h = MixStage3Hash(*h, static_cast<uint64_t>(v));
    for (int64_t v : caller_save_slot_offsets) *h = MixStage3Hash(*h, static_cast<uint64_t>(v));
    for (int v : saved_callee_saved_regs) *h = MixStage3Hash(*h, static_cast<uint64_t>(v));
    for (const auto& [u, v] : cfg_copy_pairs) {
      *h = MixStage3Hash(*h, (static_cast<uint64_t>(u) << 32) ^ static_cast<uint32_t>(v));
    }
    for (int v : cfg_call_crossing_regs) *h = MixStage3Hash(*h, static_cast<uint64_t>(v));
  }
};

struct Stage3FrameSlotsKey {
  bool found_sp_dec = false;
  size_t sp_dec_idx = 0;
  int min_prologue_save_off = 0;
  absl::btree_set<size_t> prologue_save_indices;
  absl::btree_set<int64_t> prologue_save_offsets;
  absl::btree_set<int64_t> read_back_sp_offsets;
  absl::btree_set<int64_t> caller_save_offsets;
  absl::btree_set<int64_t> proven_reload_spill_offsets;

  static Stage3FrameSlotsKey From(const PostReloadFrameSlotClassification& f) {
    return Stage3FrameSlotsKey{
        .found_sp_dec = f.found_sp_dec,
        .sp_dec_idx = f.sp_dec_idx,
        .min_prologue_save_off = f.min_prologue_save_off,
        .prologue_save_indices = f.prologue_save_indices,
        .prologue_save_offsets = f.prologue_save_offsets,
        .read_back_sp_offsets = f.read_back_sp_offsets,
        .caller_save_offsets = f.caller_save_offsets,
        .proven_reload_spill_offsets = f.proven_reload_spill_offsets,
    };
  }

  bool operator==(const Stage3FrameSlotsKey& o) const {
    return found_sp_dec == o.found_sp_dec && sp_dec_idx == o.sp_dec_idx &&
           min_prologue_save_off == o.min_prologue_save_off &&
           prologue_save_indices == o.prologue_save_indices &&
           prologue_save_offsets == o.prologue_save_offsets &&
           read_back_sp_offsets == o.read_back_sp_offsets &&
           caller_save_offsets == o.caller_save_offsets &&
           proven_reload_spill_offsets == o.proven_reload_spill_offsets;
  }

  void HashInto(uint64_t* h) const {
    *h = MixStage3Hash(*h, found_sp_dec ? 1ULL : 0ULL);
    *h = MixStage3Hash(*h, sp_dec_idx);
    *h = MixStage3Hash(*h, static_cast<uint64_t>(min_prologue_save_off));
    for (size_t v : prologue_save_indices) *h = MixStage3Hash(*h, v);
    for (int64_t v : prologue_save_offsets) *h = MixStage3Hash(*h, static_cast<uint64_t>(v));
    for (int64_t v : read_back_sp_offsets) *h = MixStage3Hash(*h, static_cast<uint64_t>(v));
    for (int64_t v : caller_save_offsets) *h = MixStage3Hash(*h, static_cast<uint64_t>(v));
    for (int64_t v : proven_reload_spill_offsets) *h = MixStage3Hash(*h, static_cast<uint64_t>(v));
  }
};

struct OtherBlockTouchSummary {
  std::vector<uint64_t> touched_mask;
  std::vector<uint8_t> has_call_or_invalid;

  bool operator==(const OtherBlockTouchSummary& o) const {
    return touched_mask == o.touched_mask && has_call_or_invalid == o.has_call_or_invalid;
  }

  void HashInto(uint64_t* h) const {
    *h = MixStage3Hash(*h, touched_mask.size());
    for (size_t i = 0; i < touched_mask.size(); ++i) {
      *h = MixStage3Hash(*h, touched_mask[i]);
      *h = MixStage3Hash(*h, has_call_or_invalid[i]);
    }
  }
};

OtherBlockTouchSummary ComputeOtherBlockTouchSummary(const RtlControlFlowGraph& live_cfg,
                                                     const sched_model::MachineModel& mm) {
  OtherBlockTouchSummary out;
  const size_t nb = live_cfg.rpo_blocks.size();
  out.touched_mask.assign(nb, 0);
  out.has_call_or_invalid.assign(nb, 0);
  for (size_t ob = 0; ob < nb; ++ob) {
    const sched_model::ParsedSchedRegion oreg = sched_model::ParseBlockForSchedModel(
        live_cfg.rpo_blocks[ob], ob, sched_model::Phase::kSched2);
    if (!oreg.valid) {
      out.has_call_or_invalid[ob] = 1;
      continue;
    }
    uint64_t mask = 0;
    for (const sched_model::Insn& oi : oreg.sched_block) {
      if (oi.kind == sched_model::Insn::Kind::kCall) {
        out.has_call_or_invalid[ob] = 1;
        break;
      }
      const auto oinfo = sched_model::detail::CollectInsnRegReadDefDeaths(oi, mm);
      for (int r : oinfo.reads) {
        if (r >= 0 && r < 64) mask |= (uint64_t{1} << r);
      }
      for (int r : oinfo.defs) {
        if (r >= 0 && r < 64) mask |= (uint64_t{1} << r);
      }
    }
    out.touched_mask[ob] = mask;
  }
  return out;
}

template <typename KeyT, typename ValueT>
struct Stage3PerBlockMemoTable {
  static constexpr size_t kNumSets = 512;
  static constexpr size_t kWays = 4;
  struct Entry {
    bool valid = false;
    uint64_t hash = 0;
    KeyT key;
    ValueT value;
  };
  struct Set {
    std::array<Entry, kWays> ways{};
    size_t next_evict = 0;
  };
  std::array<Set, kNumSets> sets{};

  const ValueT* Lookup(uint64_t hash, const KeyT& key) const {
    const Set& s = sets[hash & (kNumSets - 1)];
    for (const Entry& e : s.ways) {
      if (e.valid && e.hash == hash && e.key == key) {
        return &e.value;
      }
    }
    return nullptr;
  }

  void Insert(uint64_t hash, KeyT key, ValueT value) {
    Set& s = sets[hash & (kNumSets - 1)];
    Entry* target = nullptr;
    for (Entry& e : s.ways) {
      if (!e.valid) {
        target = &e;
        break;
      }
    }
    if (target == nullptr) {
      target = &s.ways[s.next_evict];
      s.next_evict = (s.next_evict + 1) & (kWays - 1);
    }
    target->valid = true;
    target->hash = hash;
    target->key = std::move(key);
    target->value = std::move(value);
  }

  void Clear() {
    for (Set& s : sets) {
      for (Entry& e : s.ways) {
        e.valid = false;
        e.key = {};
        e.value = {};
      }
      s.next_evict = 0;
    }
  }
};

struct UnschedBlockMemoKey {
  size_t b = 0;
  bool frame_pointer_needed = false;
  bool runs_sched1 = false;
  bool include_heuristics = true;
  Stage3MachineKey mm;
  Stage3StackBoundsKey stack_bounds;
  Stage3FrameSlotsKey frame_slots;
  Stage3FactsKey facts_s2;
  absl::btree_set<int> live_at_end;
  RtlBasicBlock blk;
  RtlBasicBlock target_blk;

  bool operator==(const UnschedBlockMemoKey& o) const {
    return b == o.b && frame_pointer_needed == o.frame_pointer_needed &&
           runs_sched1 == o.runs_sched1 && include_heuristics == o.include_heuristics &&
           mm == o.mm && stack_bounds == o.stack_bounds && frame_slots == o.frame_slots &&
           facts_s2 == o.facts_s2 && live_at_end == o.live_at_end &&
           SameStage3BasicBlock(blk, o.blk) && SameStage3BasicBlock(target_blk, o.target_blk);
  }

  uint64_t Hash() const {
    uint64_t h = 0xcbf29ce484222325ULL;
    h = MixStage3Hash(h, b);
    h = MixStage3Hash(h, (frame_pointer_needed ? 1ULL : 0ULL) | (runs_sched1 ? 2ULL : 0ULL) |
                             (include_heuristics ? 4ULL : 0ULL));
    mm.HashInto(&h);
    stack_bounds.HashInto(&h);
    frame_slots.HashInto(&h);
    facts_s2.HashInto(&h);
    for (int r : live_at_end) h = MixStage3Hash(h, static_cast<uint64_t>(r));
    HashStage3BasicBlock(blk, &h);
    HashStage3BasicBlock(target_blk, &h);
    return h;
  }
};

absl::btree_map<int, absl::btree_set<int>> ToSortedLiveAtStart(
    const absl::flat_hash_map<int, absl::flat_hash_set<int>>& src) {
  absl::btree_map<int, absl::btree_set<int>> out;
  for (const auto& [bi, regs] : src) {
    out.emplace(bi, absl::btree_set<int>(regs.begin(), regs.end()));
  }
  return out;
}

struct ContigBlockMemoKey {
  size_t b = 0;
  bool live_frame_pointer_needed = false;
  Stage3MachineKey mm;
  Stage3StackBoundsKey stack_bounds;
  Stage3FrameSlotsKey frame_slots;
  Stage3FactsKey facts_s2;
  absl::btree_map<int, absl::btree_set<int>> basic_block_live_at_start;
  OtherBlockTouchSummary other_blocks;
  RtlBasicBlock blk;
  RtlBasicBlock target_blk;

  bool operator==(const ContigBlockMemoKey& o) const {
    return b == o.b && live_frame_pointer_needed == o.live_frame_pointer_needed && mm == o.mm &&
           stack_bounds == o.stack_bounds && frame_slots == o.frame_slots &&
           facts_s2 == o.facts_s2 && basic_block_live_at_start == o.basic_block_live_at_start &&
           other_blocks == o.other_blocks && SameStage3BasicBlock(blk, o.blk) &&
           SameStage3BasicBlock(target_blk, o.target_blk);
  }

  uint64_t Hash() const {
    uint64_t h = 0xcbf29ce484222325ULL;
    h = MixStage3Hash(h, b);
    h = MixStage3Hash(h, live_frame_pointer_needed ? 1ULL : 0ULL);
    mm.HashInto(&h);
    stack_bounds.HashInto(&h);
    frame_slots.HashInto(&h);
    facts_s2.HashInto(&h);
    for (const auto& [bi, regs] : basic_block_live_at_start) {
      h = MixStage3Hash(h, static_cast<uint64_t>(bi));
      for (int r : regs) h = MixStage3Hash(h, static_cast<uint64_t>(r));
    }
    other_blocks.HashInto(&h);
    HashStage3BasicBlock(blk, &h);
    HashStage3BasicBlock(target_blk, &h);
    return h;
  }
};

struct EnumBlockMemoKey {
  size_t b = 0;
  bool live_frame_pointer_needed = false;
  Stage3MachineKey mm;
  Stage3StackBoundsKey stack_bounds;
  Stage3FrameSlotsKey frame_slots;
  Stage3FactsKey facts_s2;
  absl::btree_map<int, absl::btree_set<int>> basic_block_live_at_start;
  OtherBlockTouchSummary other_blocks;
  RtlBasicBlock canonical_blk;
  RtlBasicBlock target_blk;
  RtlBasicBlock pre_unsched_blk;
  RtlBasicBlock after_unsched_blk;
  RtlBasicBlock rr_clobber_barrier_blk;

  bool operator==(const EnumBlockMemoKey& o) const {
    return b == o.b && live_frame_pointer_needed == o.live_frame_pointer_needed && mm == o.mm &&
           stack_bounds == o.stack_bounds && frame_slots == o.frame_slots &&
           facts_s2 == o.facts_s2 && basic_block_live_at_start == o.basic_block_live_at_start &&
           other_blocks == o.other_blocks && SameStage3BasicBlock(canonical_blk, o.canonical_blk) &&
           SameStage3BasicBlock(target_blk, o.target_blk) &&
           SameStage3BasicBlock(pre_unsched_blk, o.pre_unsched_blk) &&
           SameStage3BasicBlock(after_unsched_blk, o.after_unsched_blk) &&
           SameStage3BasicBlock(rr_clobber_barrier_blk, o.rr_clobber_barrier_blk);
  }

  uint64_t Hash() const {
    uint64_t h = 0xcbf29ce484222325ULL;
    h = MixStage3Hash(h, b);
    h = MixStage3Hash(h, live_frame_pointer_needed ? 1ULL : 0ULL);
    mm.HashInto(&h);
    stack_bounds.HashInto(&h);
    frame_slots.HashInto(&h);
    facts_s2.HashInto(&h);
    for (const auto& [bi, regs] : basic_block_live_at_start) {
      h = MixStage3Hash(h, static_cast<uint64_t>(bi));
      for (int r : regs) h = MixStage3Hash(h, static_cast<uint64_t>(r));
    }
    other_blocks.HashInto(&h);
    HashStage3BasicBlock(canonical_blk, &h);
    HashStage3BasicBlock(target_blk, &h);
    HashStage3BasicBlock(pre_unsched_blk, &h);
    HashStage3BasicBlock(after_unsched_blk, &h);
    HashStage3BasicBlock(rr_clobber_barrier_blk, &h);
    return h;
  }
};

Stage3PerBlockMemoTable<UnschedBlockMemoKey, RtlBasicBlock>& ThreadLocalUnschedBlockCache() {
  thread_local Stage3PerBlockMemoTable<UnschedBlockMemoKey, RtlBasicBlock> cache;
  return cache;
}

Stage3PerBlockMemoTable<ContigBlockMemoKey, RtlBasicBlock>& ThreadLocalContigBlockCache() {
  thread_local Stage3PerBlockMemoTable<ContigBlockMemoKey, RtlBasicBlock> cache;
  return cache;
}

Stage3PerBlockMemoTable<EnumBlockMemoKey, std::vector<RtlBasicBlock>>& ThreadLocalEnumBlockCache() {
  thread_local Stage3PerBlockMemoTable<EnumBlockMemoKey, std::vector<RtlBasicBlock>> cache;
  return cache;
}

void UnscheduleSched2WithModel(RtlControlFlowGraph* out, const RtlControlFlowGraph& scheduled_cfg,
                               const CompilationProfile& profile, bool gp64, bool fp64,
                               bool runs_sched1,
                               const sched_model::RegFacts* precomputed_facts_s2 = nullptr) {
  if (out->rpo_blocks.size() != scheduled_cfg.rpo_blocks.size()) {
    return;
  }
  const sched_model::MachineModel mm = sched_model::MachineModel::FromProfile(profile);
  std::optional<sched_model::RegFacts> owned_facts_s2;
  if (precomputed_facts_s2 == nullptr) {
    owned_facts_s2 =
        sched_model::RegFacts::FromCfg(scheduled_cfg, profile, sched_model::Phase::kSched2);
  }
  const sched_model::RegFacts& facts_s2 =
      (precomputed_facts_s2 != nullptr) ? *precomputed_facts_s2 : *owned_facts_s2;

  RtlControlFlowGraph live_cfg = *out;
  ReconstructRtlLiveness(
      &live_cfg, profile,
      {.reload_completed = true, .update_reg_notes = false, .preserve_phantom_pseudos = false});
  const sched_model::PostReloadStackBounds stack_bounds =
      sched_model::ComputePostReloadStackBounds(*out, mm, &live_cfg);
  const PostReloadFrameSlotClassification frame_slots =
      ClassifyCfgPostReloadFrameSlots(*out, gp64, fp64);

  const Stage3MachineKey mm_key = Stage3MachineKey::From(mm);
  const Stage3StackBoundsKey bounds_key = Stage3StackBoundsKey::From(stack_bounds);
  const Stage3FrameSlotsKey slots_key = Stage3FrameSlotsKey::From(frame_slots);
  const Stage3FactsKey facts_key = Stage3FactsKey::From(facts_s2);
  auto& unsched_cache = ThreadLocalUnschedBlockCache();

  for (size_t b = 0; b < out->rpo_blocks.size(); ++b) {
    RtlBasicBlock& blk = out->rpo_blocks[b];
    absl::btree_set<int> live_at_end;
    for (int succ : blk.successors) {
      if (const auto it = live_cfg.sideband.basic_block_live_at_start.find(succ);
          it != live_cfg.sideband.basic_block_live_at_start.end()) {
        live_at_end.insert(it->second.begin(), it->second.end());
      }
    }
    if (blk.instructions.size() > 2) {
      UnschedBlockMemoKey key{
          .b = b,
          .frame_pointer_needed = out->sideband.frame_pointer_needed,
          .runs_sched1 = runs_sched1,
          .include_heuristics = true,
          .mm = mm_key,
          .stack_bounds = bounds_key,
          .frame_slots = slots_key,
          .facts_s2 = facts_key,
          .live_at_end = live_at_end,
          .blk = blk,
          .target_blk = scheduled_cfg.rpo_blocks[b],
      };
      const uint64_t h = key.Hash();
      if (const RtlBasicBlock* hit = unsched_cache.Lookup(h, key); hit != nullptr) {
        blk = *hit;
        continue;
      }
      UnscheduleSched2BlockWithOptions(&blk, scheduled_cfg.rpo_blocks[b], b, facts_s2, mm,
                                       stack_bounds, frame_slots, live_at_end,
                                       out->sideband.frame_pointer_needed, runs_sched1,
                                       /*include_heuristics=*/true);
      unsched_cache.Insert(h, std::move(key), blk);
    } else {
      UnscheduleSched2BlockWithOptions(&blk, scheduled_cfg.rpo_blocks[b], b, facts_s2, mm,
                                       stack_bounds, frame_slots, live_at_end,
                                       out->sideband.frame_pointer_needed, runs_sched1,
                                       /*include_heuristics=*/true);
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
    // Mirrors `caller-save.c:insert_save`: caller-save stores are emitted
    // immediately ahead of the call (or its input reloads). When `sched2`
    // hoisted a caller-save store ahead of independent body instructions in
    // the same call-free window, sink it back before `grp_begin`.
    int window_lo = grp_begin;
    while (window_lo > prologue_end &&
           cur_seq[static_cast<size_t>(window_lo - 1)].kind != sched_model::Insn::Kind::kCall) {
      --window_lo;
    }
    for (int k = grp_begin - 1; k >= window_lo; --k) {
      if (MatchCallerSaveStoreReg(cur_seq[static_cast<size_t>(k)], mm, caller_save_offsets) < 0) {
        continue;
      }
      std::vector<int> sink_cand(static_cast<size_t>(n));
      std::iota(sink_cand.begin(), sink_cand.end(), 0);
      std::rotate(sink_cand.begin() + k, sink_cand.begin() + k + 1, sink_cand.begin() + grp_begin);
      if (try_candidate_order(sink_cand, /*check_order_safety=*/true)) {
        --grp_begin;
      }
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
                                         const sched_model::MachineModel& mm,
                                         MatchInputReloadFn&& match_input_reload_for_user,
                                         InsnTouchesRegSpanFn&& insn_touches_reg_span,
                                         TryCandidateFn&& try_candidate_order) {
  const int n = static_cast<int>(cur_seq.size());
  auto is_inherited_caller_mtc1 = [&](int r_idx, int u_idx, int r, int nr) -> bool {
    const RtlExpr& pat = cur_seq[static_cast<size_t>(r_idx)].pn.pattern;
    if (!pat.IsSet() || !pat.SetSrc().IsHardReg() || r < kMipsFirstFpr || r > kMipsLastFpr) {
      return false;
    }
    const int src_r = pat.SetSrc().RegNo();
    if (src_r < 2 || src_r >= kMipsFirstFpr || !mm.CallUsed(src_r)) return false;
    const auto u_info =
        sched_model::detail::CollectInsnRegReadDefDeaths(cur_seq[static_cast<size_t>(u_idx)], mm);
    for (int w = 0; w < nr; ++w) {
      if (u_info.defs.contains(r + w)) return false;
    }
    for (int m = u_idx + 1; m < epilogue_begin; ++m) {
      if (cur_seq[static_cast<size_t>(m)].kind == sched_model::Insn::Kind::kCall) break;
      const auto m_info =
          sched_model::detail::CollectInsnRegReadDefDeaths(cur_seq[static_cast<size_t>(m)], mm);
      for (int w = 0; w < nr; ++w) {
        if (m_info.reads.contains(r + w)) return true;
        if (m_info.defs.contains(r + w)) return false;
      }
    }
    return false;
  };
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
        if (is_inherited_caller_mtc1(k, u, ra, nra) ||
            is_inherited_caller_mtc1(k + 1, u, rb, nrb)) {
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
          // forward `kSched2` replay directly.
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
                                        const sched_model::PostReloadStackBounds& stack_bounds) {
  if (pos <= prologue_end || pos >= epilogue_begin) return false;
  if (moved_set.contains(pos - 1) || moved_set.contains(pos)) return false;
  return sched_model::IsAdjacentMdOutputReloadPair(cur_seq[static_cast<size_t>(pos - 1)],
                                                   cur_seq[static_cast<size_t>(pos)]) ||
         sched_model::IsAdjacentReloadContiguityPair(cur_seq[static_cast<size_t>(pos - 1)],
                                                     cur_seq[static_cast<size_t>(pos)], mm,
                                                     stack_bounds);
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
// store, gated on exact `kSched2` replay.
template <typename MatchCsRestoreFn, typename InsnTouchesRegSpanFn, typename MatchInputReloadFn,
          typename TryCandidateFn>
void RejoinSplitRegLibcallGroupsPass(
    const std::vector<sched_model::Insn>& cur_seq, int prologue_end, int epilogue_begin,
    const sched_model::MachineModel& mm, const sched_model::PostReloadStackBounds& stack_bounds,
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
      if (prefix.size() >= 2 && prefix.back() + 1 < target) {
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
                                                mm, stack_bounds) &&
            try_candidate_order(BuildRelocatedOrder(n, prefix, pset, target), false)) {
          made_progress = true;
          continue;
        }
        // Symmetric fallback: if `sched2` sank the trailing subreg write
        // `[target, s_last]` (e.g., `(set (subreg:SI (reg:DI d) 0) (const_int 0))`)
        // past independent instructions, hoist `[target, s_last]` back
        // immediately after `prefix.back()`.
        std::vector<int> tail_unit;
        for (int m = target; m <= s_last; ++m) tail_unit.push_back(m);
        const absl::btree_set<int> tset(tail_unit.begin(), tail_unit.end());
        InsnMoveRw tail_rw;
        for (int m : tail_unit) {
          AccumulateInsnMoveRw(cur_seq[static_cast<size_t>(m)], mm, &tail_rw);
        }
        bool tail_hazard = false;
        const int hoist_pos = prefix.back() + 1;
        for (int m = hoist_pos; m < target && !tail_hazard; ++m) {
          if (!tset.contains(m)) {
            tail_hazard = HasMovePastHazard(tail_rw, cur_seq[static_cast<size_t>(m)], mm);
          }
        }
        if (!tail_hazard &&
            !SplitsAdjacentReloadPairAtBoundary(cur_seq, hoist_pos, prologue_end, epilogue_begin,
                                                tset, mm, stack_bounds) &&
            try_candidate_order(BuildRelocatedOrder(n, tail_unit, tset, hoist_pos), true)) {
          made_progress = true;
          continue;
        }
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
// LUID(R_b)`, gated on exact `kSched2` replay.
template <typename MatchCsRestoreFn, typename InsnTouchesRegSpanFn, typename MatchInputReloadFn,
          typename TryCandidateFn>
void SinkLuidBlockedCallerSaveRestoreGroups(
    const std::vector<sched_model::Insn>& cur_seq, int prologue_end, int epilogue_begin,
    const sched_model::MachineModel& mm, const sched_model::PostReloadStackBounds& stack_bounds,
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
                cur_seq, sink_pos, prologue_end, epilogue_begin, moved_all, mm, stack_bounds);
            for (const auto& [et, _] : early_by_target) {
              if (splits_joint) break;
              splits_joint = SplitsAdjacentReloadPairAtBoundary(
                  cur_seq, et, prologue_end, epilogue_begin, moved_all, mm, stack_bounds);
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
                                                  uset, mm, stack_bounds) &&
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
  sched_model::ParsedSchedRegion target_region;
  sched_model::PostReloadBodyBounds bounds;
  absl::btree_set<int> live_at_end_s2;
  std::vector<std::string> target_keys;
  size_t b = 0;
  int n = 0;
  const sched_model::MachineModel* mm = nullptr;
  const sched_model::RegFacts* facts_s2 = nullptr;
  const sched_model::PostReloadStackBounds* stack_bounds = nullptr;

  bool Init(const RtlBasicBlock& out_blk, const RtlBasicBlock& target_blk, size_t block_idx,
            const sched_model::MachineModel& model, const sched_model::RegFacts& s2_facts,
            const sched_model::PostReloadStackBounds& bounds_in,
            const RtlControlFlowGraph& live_cfg, int min_n, int min_body) {
    base_region =
        sched_model::ParseBlockForSchedModel(out_blk, block_idx, sched_model::Phase::kSched2);
    target_region =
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
    stack_bounds = &bounds_in;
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
    return true;
  }

  absl::btree_set<int> FindExcludedPrologue(const std::vector<sched_model::Insn>& seq) const {
    return sched_model::FindInterleavedPrologueSaveBodyIndices(seq, bounds, b, *mm);
  }

  bool IsOrderSafe(const std::vector<int>& cand_in_base,
                   const absl::btree_set<int>& cand_excl) const {
    return sched_model::PreservesSched2OrderSafety(
        base_region.sched_block, cand_in_base, bounds.prologue_end, bounds.epilogue_begin,
        live_at_end_s2, *facts_s2, *mm, /*allow_pure_reader_reg_dead_transfer=*/false,
        *stack_bounds, cand_excl);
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
// (`stack_bounds.caller_save_slot_offsets`) immediately before its first
// consumer (and canonicalizes contiguous caller-save stores per
// `caller-save.c:455-462` and input reloads per `reload1.c:6476-6482`)
// strictly gated on exact forward `kSched2` replay and
// `PreservesSched2OrderSafety`.
void SinkCallerSaveRestoresIfVerified(RtlBasicBlock* out_blk, const RtlBasicBlock& target_blk,
                                      size_t b, const sched_model::MachineModel& mm,
                                      const sched_model::RegFacts& facts_s2,
                                      const sched_model::PostReloadStackBounds& stack_bounds,
                                      const RtlControlFlowGraph& live_cfg) {
  const bool has_caller_saves = !stack_bounds.caller_save_slot_offsets.empty();
  PostReloadSched2BlockVerifier v;
  if (!v.Init(*out_blk, target_blk, b, mm, facts_s2, stack_bounds, live_cfg, 2, 1)) return;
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
        !stack_bounds.caller_save_slot_offsets.contains(off)) {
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
        (base == kMipsSpRegno || (stack_bounds.frame_pointer_needed && base == kMipsFpRegno));
    const bool is_gpr_to_fpr = (lr >= 32 && lr < 64 && src.op == RtlOp::kReg &&
                                !src.IsArgPointerReg() && src.RegNo() >= 2 && src.RegNo() < 32);
    const bool is_const_double = (src.op == RtlOp::kConstDouble);
    if (!is_stack_load && !is_gpr_to_fpr && !is_const_double) {
      return false;
    }
    // Mirrors `caller-save.c:498-504` vs `reload1.c:1906, 1938`: an incoming
    // stack-argument load (`off >= frame_size`) feeding a `JUMP_INSN` is only a
    // proven `reload_as_needed` input reload when the `JUMP_INSN` carries
    // `(REG_DEAD <src>)`.
    if (u_insn.kind == sched_model::Insn::Kind::kJump && is_stack_load &&
        stack_bounds.frame_size > 0 && off >= stack_bounds.frame_size) {
      const bool has_src_mem_dead = std::any_of(
          u_insn.pn.reg_notes.begin(), u_insn.pn.reg_notes.end(), [&](const RtlRegNote& note) {
            return note.kind == RtlMachineMode::kRegDead && note.datum == src;
          });
      if (!has_src_mem_dead) {
        return false;
      }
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
    const absl::btree_set<int> cand_excl = v.FindExcludedPrologue(cand_seq);
    if ((check_order_safety && !v.IsOrderSafe(cand_in_base, cand_excl)) ||
        !v.ReplaysSched2Target(cand_seq)) {
      return false;
    }
    cur_in_base = std::move(cand_in_base);
    cur_seq = std::move(cand_seq);
    changed = true;
    return true;
  };

  if (has_caller_saves) {
    SinkSingleCallerSaveRestoresPass(cur_seq, prologue_end, epilogue_begin, match_cs_restore,
                                     insn_touches_reg_span, match_input_reload_for_user,
                                     try_candidate_order);
  }
  RejoinSplitRegLibcallGroupsPass(cur_seq, prologue_end, epilogue_begin, mm, stack_bounds,
                                  match_cs_restore, insn_touches_reg_span,
                                  match_input_reload_for_user, try_candidate_order);
  if (has_caller_saves) {
    SinkLuidBlockedCallerSaveRestoreGroups(cur_seq, prologue_end, epilogue_begin, mm, stack_bounds,
                                           match_cs_restore, insn_touches_reg_span,
                                           match_input_reload_for_user, try_candidate_order);
    RejoinSplitRegLibcallGroupsPass(cur_seq, prologue_end, epilogue_begin, mm, stack_bounds,
                                    match_cs_restore, insn_touches_reg_span,
                                    match_input_reload_for_user, try_candidate_order);
    CanonicalizeCallerSaveStoresBeforeCalls(cur_seq, prologue_end, epilogue_begin, mm,
                                            stack_bounds.caller_save_slot_offsets,
                                            match_input_reload_for_user, try_candidate_order);
  }
  CanonicalizeInputReloadsBeforeUsers(cur_seq, prologue_end, epilogue_begin, mm,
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
void CollectScratchBarrierInsnRw(const sched_model::Insn& insn, const sched_model::MachineModel& mm,
                                 absl::btree_set<int>* reads, absl::btree_set<int>* writes) {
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
}

bool IsUnusedClobberBarrierParallel(const RtlExpr& pat, bool include_non_scratch_parallels) {
  if (pat.op != RtlOp::kParallel) return false;
  if (IsMipsMatchScratchParallel(pat)) return true;
  if (!include_non_scratch_parallels) return false;
  return !ExprContainsOp(pat, RtlOp::kCall) && !ExprContainsOp(pat, RtlOp::kUnspecVolatile) &&
         !ExprContainsOp(pat, RtlOp::kAsmOperands);
}

bool HasUnusedMatchScratchParallel(const std::vector<sched_model::Insn>& seq, int prologue_end,
                                   int epilogue_begin, bool include_non_scratch_parallels = false) {
  for (int i = prologue_end; i < epilogue_begin; ++i) {
    const sched_model::Insn& insn = seq[static_cast<size_t>(i)];
    if (insn.kind != sched_model::Insn::Kind::kInsn ||
        !IsUnusedClobberBarrierParallel(insn.pn.pattern, include_non_scratch_parallels)) {
      continue;
    }
    for (const RtlExpr& elem : insn.pn.pattern.children) {
      if (elem.op != RtlOp::kClobber || elem.children.size() != 1 || !elem.children[0].IsReg() ||
          elem.children[0].IsArgPointerReg()) {
        continue;
      }
      const int hr = elem.children[0].RegNo();
      if (!((hr >= 2 && hr <= 25) || (hr >= 32 && hr <= 63))) continue;
      if (std::any_of(insn.pn.reg_notes.begin(), insn.pn.reg_notes.end(),
                      [&](const RtlRegNote& rn) {
                        return rn.kind == RtlMachineMode::kRegUnused && rn.datum.IsReg() &&
                               !rn.datum.IsArgPointerReg() && rn.datum.RegNo() == hr;
                      })) {
        return true;
      }
    }
  }
  return false;
}

int ComputeMissingScratchBarriers(const std::vector<sched_model::Insn>& seq, int prologue_end,
                                  int epilogue_begin, const absl::btree_set<int>& live_at_end_s2,
                                  const sched_model::MachineModel& mm,
                                  absl::btree_map<int, absl::btree_set<int>>* missing_by_pos,
                                  bool include_non_scratch_parallels = false) {
  missing_by_pos->clear();
  const int n = static_cast<int>(seq.size());
  std::vector<absl::btree_set<int>> insn_reads(static_cast<size_t>(n));
  std::vector<absl::btree_set<int>> insn_writes(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) {
    CollectScratchBarrierInsnRw(seq[static_cast<size_t>(i)], mm,
                                &insn_reads[static_cast<size_t>(i)],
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
        !IsUnusedClobberBarrierParallel(insn.pn.pattern, include_non_scratch_parallels)) {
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
      if (include_non_scratch_parallels &&
          std::none_of(insn.pn.reg_notes.begin(), insn.pn.reg_notes.end(),
                       [&](const RtlRegNote& rn) {
                         return rn.kind == RtlMachineMode::kRegUnused && rn.datum.IsReg() &&
                                !rn.datum.IsArgPointerReg() && rn.datum.RegNo() == hr;
                       })) {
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
}

// When post-reload `sched2` hoisted the death chain of an earlier register `r`
// above `p`, sink that independent chain past `p` iff the resulting block
// strictly passes `PreservesSched2OrderSafety`, exact forward `kSched2`
// replay against `target_blk`, and eliminates the missing scratch barrier(s).
void SinkPreScratchDeadChainsIfVerified(RtlBasicBlock* out_blk, const RtlBasicBlock& target_blk,
                                        size_t b, const sched_model::MachineModel& mm,
                                        const sched_model::RegFacts& facts_s2,
                                        const sched_model::PostReloadStackBounds& stack_bounds,
                                        const RtlControlFlowGraph& live_cfg) {
  PostReloadSched2BlockVerifier v;
  if (!v.Init(*out_blk, target_blk, b, mm, facts_s2, stack_bounds, live_cfg, 2, 1)) return;
  const auto& base_region = v.base_region;
  const int n = v.n;
  const int prologue_end = v.bounds.prologue_end;
  const int epilogue_begin = v.bounds.epilogue_begin;
  const auto& live_at_end_s2 = v.live_at_end_s2;
  if (!HasUnusedMatchScratchParallel(base_region.sched_block, prologue_end, epilogue_begin)) {
    return;
  }

  absl::btree_map<int, absl::btree_set<int>> base_missing;
  const int base_missing_count = ComputeMissingScratchBarriers(
      base_region.sched_block, prologue_end, epilogue_begin, live_at_end_s2, mm, &base_missing);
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
    CollectScratchBarrierInsnRw(base_region.sched_block[static_cast<size_t>(i)], mm,
                                &base_reads[static_cast<size_t>(i)],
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
    if (ComputeMissingScratchBarriers(cand_seq, prologue_end, epilogue_begin, live_at_end_s2, mm,
                                      &cand_missing) >= base_missing_count) {
      continue;
    }
    const absl::btree_set<int> cand_excl = v.FindExcludedPrologue(cand_seq);
    if (!v.IsOrderSafe(cand_in_base, cand_excl) || !v.ReplaysSched2Target(cand_seq)) continue;
    ApplyReorderedSchedRegion(out_blk, base_region, cand_in_base);
    return;
  }
}

// Dual of `SinkPreScratchDeadChainsIfVerified`: when post-reload `sched2` sank
// the defining unit of a missing lower hard-reg barrier `r < scr_hr` (including
// multi-word `(clobber (reg:M d)) (REG_LIBCALL)` + subreg defs and their paired
// input reloads) past a `match_scratch` parallel `p_pos`, hoist that unit back
// before `p_pos` iff `ComputeMissingScratchBarriers` strictly decreases and the
// resulting block passes `IsOrderSafe` + exact forward `kSched2` replay.
void HoistPostScratchBarrierDefsIfVerified(RtlBasicBlock* out_blk, const RtlBasicBlock& target_blk,
                                           size_t b, const sched_model::MachineModel& mm,
                                           const sched_model::RegFacts& facts_s2,
                                           const sched_model::PostReloadStackBounds& stack_bounds,
                                           const RtlControlFlowGraph& live_cfg) {
  PostReloadSched2BlockVerifier v;
  if (!v.Init(*out_blk, target_blk, b, mm, facts_s2, stack_bounds, live_cfg, 2, 1)) return;
  const int n = v.n;
  const int prologue_end = v.bounds.prologue_end;
  const int epilogue_begin = v.bounds.epilogue_begin;
  if (!HasUnusedMatchScratchParallel(v.base_region.sched_block, prologue_end, epilogue_begin,
                                     /*include_non_scratch_parallels=*/true)) {
    return;
  }

  std::vector<int> cur_in_base(static_cast<size_t>(n));
  std::iota(cur_in_base.begin(), cur_in_base.end(), 0);
  std::vector<sched_model::Insn> cur_seq = v.base_region.sched_block;
  bool changed = false;

  for (int round = 0; round < 8; ++round) {
    absl::btree_map<int, absl::btree_set<int>> cur_missing;
    const int cur_missing_count = ComputeMissingScratchBarriers(
        cur_seq, prologue_end, epilogue_begin, v.live_at_end_s2, mm, &cur_missing,
        /*include_non_scratch_parallels=*/true);
    if (cur_missing_count == 0) break;

    std::vector<absl::btree_set<int>> cur_reads(static_cast<size_t>(n));
    std::vector<absl::btree_set<int>> cur_writes(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
      CollectScratchBarrierInsnRw(cur_seq[static_cast<size_t>(i)], mm,
                                  &cur_reads[static_cast<size_t>(i)],
                                  &cur_writes[static_cast<size_t>(i)]);
    }
    const sched_model::DepGraph g_cur =
        sched_model::Analyze(cur_seq, facts_s2, mm, sched_model::Phase::kSched2);

    bool made_progress = false;
    for (const auto& [p_pos, missing_regs] : cur_missing) {
      std::vector<absl::btree_set<int>> units;
      absl::btree_set<int> seen_first_defs;
      for (int r : missing_regs) {
        int first_def = -1;
        for (int k = p_pos + 1; k < epilogue_begin; ++k) {
          const sched_model::Insn::Kind kind = cur_seq[static_cast<size_t>(k)].kind;
          if (kind == sched_model::Insn::Kind::kCall || kind == sched_model::Insn::Kind::kJump) {
            break;
          }
          if (cur_reads[static_cast<size_t>(k)].contains(r)) break;
          if (cur_writes[static_cast<size_t>(k)].contains(r)) {
            first_def = k;
            break;
          }
        }
        if (first_def < 0 || !seen_first_defs.insert(first_def).second) continue;

        absl::btree_set<int> seeds = {first_def};
        int mw_reg = -1;
        int mw_nregs = 0;
        const sched_model::Insn& fi = cur_seq[static_cast<size_t>(first_def)];
        if (fi.kind == sched_model::Insn::Kind::kInsn && fi.pn.pattern.op == RtlOp::kClobber &&
            fi.pn.pattern.children.size() == 1 && fi.pn.pattern.children[0].IsHardReg() &&
            !fi.pn.pattern.children[0].IsArgPointerReg()) {
          const int dr = fi.pn.pattern.children[0].RegNo();
          const int dnr = std::max(1, mm.HardRegNRegs(dr, fi.pn.pattern.children[0].mode));
          if (dnr >= 2 && r >= dr && r < dr + dnr) {
            mw_reg = dr;
            mw_nregs = dnr;
          }
        } else {
          int sr = -1, snr = 0;
          if (ExtractSubregDestHardReg(fi.pn.pattern, mm, &sr, &snr) && snr >= 2 && r >= sr &&
              r < sr + snr) {
            mw_reg = sr;
            mw_nregs = snr;
          }
        }
        if (mw_reg >= 0) {
          for (int j = first_def + 1; j < epilogue_begin; ++j) {
            const sched_model::Insn& ji = cur_seq[static_cast<size_t>(j)];
            if (ji.kind != sched_model::Insn::Kind::kInsn) break;
            int jr = -1, jnr = 0;
            if (ExtractSubregDestHardReg(ji.pn.pattern, mm, &jr, &jnr) && jr == mw_reg &&
                jnr == mw_nregs) {
              seeds.insert(j);
              continue;
            }
            if (ji.pn.pattern.IsSet() && ji.pn.pattern.children.size() == 2 &&
                ji.pn.pattern.SetDest().IsHardReg() && ji.pn.pattern.SetSrc().IsHardReg() &&
                ji.pn.pattern.SetDest().RegNo() == mw_reg &&
                ji.pn.pattern.SetSrc().RegNo() == mw_reg &&
                std::any_of(
                    ji.pn.reg_notes.begin(), ji.pn.reg_notes.end(),
                    [](const RtlRegNote& rn) { return rn.kind == RtlMachineMode::kRegRetval; })) {
              seeds.insert(j);
              break;
            }
            bool touches_mw = false;
            for (int w = mw_reg; w < mw_reg + mw_nregs; ++w) {
              if (cur_reads[static_cast<size_t>(j)].contains(w) ||
                  cur_writes[static_cast<size_t>(j)].contains(w)) {
                touches_mw = true;
                break;
              }
            }
            if (touches_mw) break;
          }
        } else if (fi.kind == sched_model::Insn::Kind::kInsn && fi.pn.pattern.IsSet() &&
                   fi.pn.pattern.children.size() == 2 && fi.pn.pattern.SetDest().IsHardReg() &&
                   fi.pn.pattern.SetSrc().op == RtlOp::kMem && first_def + 1 < epilogue_begin) {
          // Keep a reload-spilled self-move pair `(set r mem); (set mem r)`
          // atomic when hoisting it ahead of a scratch parallel.
          const sched_model::Insn& nxt = cur_seq[static_cast<size_t>(first_def + 1)];
          if (nxt.kind == sched_model::Insn::Kind::kInsn && nxt.pn.pattern.IsSet() &&
              nxt.pn.pattern.children.size() == 2 &&
              nxt.pn.pattern.SetDest() == fi.pn.pattern.SetSrc() &&
              nxt.pn.pattern.SetSrc() == fi.pn.pattern.SetDest()) {
            seeds.insert(first_def + 1);
          }
        }

        // Compute backward `g_cur` dependency closure strictly within `(p_pos, epilogue_begin)`.
        absl::btree_set<int> unit = seeds;
        std::vector<int> work(seeds.begin(), seeds.end());
        bool blocked = false;
        while (!work.empty() && !blocked) {
          const int u = work.back();
          work.pop_back();
          for (const sched_model::Link& l : g_cur.log_links[static_cast<size_t>(u)]) {
            if (l.target == p_pos) {
              blocked = true;
              break;
            }
            if (l.target > p_pos && l.target < epilogue_begin) {
              const sched_model::Insn::Kind tk = cur_seq[static_cast<size_t>(l.target)].kind;
              if (tk == sched_model::Insn::Kind::kCall || tk == sched_model::Insn::Kind::kJump) {
                blocked = true;
                break;
              }
              if (unit.insert(l.target).second) {
                work.push_back(l.target);
              }
            }
          }
        }
        if (!blocked && !unit.empty()) {
          units.push_back(std::move(unit));
        }
      }

      if (units.empty()) continue;
      // Try hoisting the combined barrier-def group first so relative LUID
      // ordering among co-sunk barrier defs is preserved before falling back
      // to individual units.
      std::vector<absl::btree_set<int>> candidates;
      if (units.size() >= 2) {
        absl::btree_set<int> combined;
        for (const auto& u : units) combined.insert(u.begin(), u.end());
        candidates.push_back(std::move(combined));
      }
      for (auto& u : units) candidates.push_back(std::move(u));

      for (const absl::btree_set<int>& unit : candidates) {
        int default_insert = p_pos;
        if (SplitsAdjacentReloadPairAtBoundary(cur_seq, default_insert, prologue_end,
                                               epilogue_begin, unit, mm, stack_bounds)) {
          while (default_insert > prologue_end &&
                 SplitsAdjacentReloadPairAtBoundary(cur_seq, default_insert, prologue_end,
                                                    epilogue_begin, unit, mm, stack_bounds)) {
            const int prev_idx = default_insert - 1;
            bool unit_depends_on_prev = false;
            for (int u : unit) {
              for (const sched_model::Link& l : g_cur.log_links[static_cast<size_t>(u)]) {
                if (l.target == prev_idx) {
                  unit_depends_on_prev = true;
                  break;
                }
              }
              if (unit_depends_on_prev) break;
            }
            if (unit_depends_on_prev) break;
            --default_insert;
          }
        }
        int earliest_insert = prologue_end;
        for (int k = prologue_end; k < default_insert; ++k) {
          const sched_model::Insn::Kind kind = cur_seq[static_cast<size_t>(k)].kind;
          if (kind == sched_model::Insn::Kind::kCall || kind == sched_model::Insn::Kind::kJump) {
            earliest_insert = std::max(earliest_insert, k + 1);
          }
        }
        for (int u : unit) {
          for (const sched_model::Link& l : g_cur.log_links[static_cast<size_t>(u)]) {
            if (l.target < default_insert) {
              earliest_insert = std::max(earliest_insert, l.target + 1);
            }
          }
        }
        std::vector<int> insert_positions = {default_insert};
        if (earliest_insert < default_insert &&
            !SplitsAdjacentReloadPairAtBoundary(cur_seq, earliest_insert, prologue_end,
                                                epilogue_begin, unit, mm, stack_bounds)) {
          insert_positions.push_back(earliest_insert);
        }

        for (int insert_pos : insert_positions) {
          std::vector<int> cand_in_cur;
          cand_in_cur.reserve(static_cast<size_t>(n));
          for (int i = 0; i < insert_pos; ++i) cand_in_cur.push_back(i);
          for (int u : unit) cand_in_cur.push_back(u);
          for (int i = insert_pos; i < epilogue_begin; ++i) {
            if (!unit.contains(i)) cand_in_cur.push_back(i);
          }
          for (int i = epilogue_begin; i < n; ++i) cand_in_cur.push_back(i);

          std::vector<int> cand_in_base(static_cast<size_t>(n));
          std::vector<sched_model::Insn> cand_seq;
          cand_seq.reserve(static_cast<size_t>(n));
          for (int pos = 0; pos < n; ++pos) {
            const int ci = cand_in_cur[static_cast<size_t>(pos)];
            cand_in_base[static_cast<size_t>(pos)] = cur_in_base[static_cast<size_t>(ci)];
            sched_model::Insn insn = cur_seq[static_cast<size_t>(ci)];
            insn.luid = pos;
            cand_seq.push_back(std::move(insn));
          }
          absl::btree_map<int, absl::btree_set<int>> cand_missing;
          if (ComputeMissingScratchBarriers(
                  cand_seq, prologue_end, epilogue_begin, v.live_at_end_s2, mm, &cand_missing,
                  /*include_non_scratch_parallels=*/true) >= cur_missing_count) {
            continue;
          }
          const absl::btree_set<int> cand_excl = v.FindExcludedPrologue(cand_seq);
          if (!v.IsOrderSafe(cand_in_base, cand_excl) || !v.ReplaysSched2Target(cand_seq)) {
            continue;
          }
          cur_in_base = std::move(cand_in_base);
          cur_seq = std::move(cand_seq);
          changed = true;
          made_progress = true;
          break;
        }
        if (made_progress) break;
      }
      if (made_progress) break;
    }
    if (!made_progress) break;
  }

  if (changed) {
    ApplyReorderedSchedRegion(out_blk, v.base_region, cur_in_base);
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

// Mirrors `local-alloc.c:1266-1365, 1954-1970, 2056-2058` + `flow.c:2504-2534,
// 2599-2625`: reconstructs approximate pre-`local_alloc` quantities and
// non-pseudo half-step occupancy `base_busy_half` directly from post-reload
// body instructions (excluding interleaved prologue saves and reload overhead).
void CollectLocalAllocQtyInfo(const std::vector<sched_model::Insn>& seq, int prologue_end,
                              int epilogue_begin, const absl::btree_set<int>& excluded_prologue,
                              size_t b, const sched_model::MachineModel& mm,
                              const sched_model::PostReloadStackBounds& stack_bounds,
                              const absl::btree_set<int>& live_at_end_s2,
                              std::vector<LocalQtyEstimate>* qtys_out,
                              std::vector<uint64_t>* base_busy_half_out) {
  qtys_out->clear();
  base_busy_half_out->clear();
  auto is_reload_overhead = [&](int idx) -> bool {
    const sched_model::Insn& insn = seq[static_cast<size_t>(idx)];
    if (insn.kind != sched_model::Insn::Kind::kInsn) return false;
    if (IsSubregSpillMemUseInsn(insn)) return true;
    const auto slot =
        sched_model::detail::TryParsePlainStackSlotMove(insn, stack_bounds.frame_pointer_needed);
    if (slot.has_value() && stack_bounds.caller_save_slot_offsets.contains(slot->key.offset)) {
      return true;
    }
    if (idx + 1 < epilogue_begin &&
        sched_model::IsAdjacentReloadContiguityPair(insn, seq[static_cast<size_t>(idx + 1)], mm,
                                                    stack_bounds)) {
      if (slot.has_value() && !slot->is_store) return true;
      const RtlExpr& p = insn.pn.pattern;
      if (p.IsSet() && p.SetDest().IsHardReg() && p.SetSrc().IsHardReg() &&
          p.SetDest().RegNo() >= kMipsFirstFpr && p.SetSrc().RegNo() < kMipsFirstFpr) {
        return true;
      }
    }
    if (idx > prologue_end && slot.has_value() && slot->is_store &&
        sched_model::IsAdjacentReloadContiguityPair(seq[static_cast<size_t>(idx - 1)], insn, mm,
                                                    stack_bounds)) {
      return true;
    }
    return false;
  };
  std::vector<int> local_seq;
  absl::btree_set<int> pinned_seqs;
  bool in_b0_prefix = (b == 0);
  for (int sidx = prologue_end; sidx < epilogue_begin; ++sidx) {
    if (excluded_prologue.contains(sidx - prologue_end) || is_reload_overhead(sidx)) {
      continue;
    }
    local_seq.push_back(sidx);
    if (in_b0_prefix) {
      if (sched_model::detail::IsBlock0PinnedParamCopy(seq[static_cast<size_t>(sidx)])) {
        pinned_seqs.insert(sidx);
      } else {
        in_b0_prefix = false;
      }
    }
  }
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
  // Identify non-pseudo ABI hard-register defs (outgoing call-argument setup
  // directly feeding a `CALL_INSN`, or `/i` function return-value setup).
  absl::btree_set<int> non_pseudo_def_ci;
  for (int ci = 0; ci < m; ++ci) {
    const sched_model::Insn& insn = seq[static_cast<size_t>(local_seq[static_cast<size_t>(ci)])];
    if (insn.kind != sched_model::Insn::Kind::kCall) continue;
    uint64_t needed_args = 0;
    for (const RtlExpr& fu : insn.pn.call_fusage) {
      if (fu.op == RtlOp::kUse && !fu.children.empty() && fu.children[0].IsHardReg()) {
        const int fr = fu.children[0].RegNo();
        if (fr >= 0 && fr < 64) {
          needed_args |=
              LocalAllocRegMask64(fr, std::max(1, mm.HardRegNRegs(fr, fu.children[0].mode)));
        }
      }
    }
    for (int p = ci - 1; p >= 0 && needed_args != 0; --p) {
      if (seq[static_cast<size_t>(local_seq[static_cast<size_t>(p)])].kind ==
          sched_model::Insn::Kind::kCall) {
        break;
      }
      if ((ci_rw[static_cast<size_t>(p)].w_mask & needed_args) != 0) {
        if (ci_rw[static_cast<size_t>(p)].dh >= 0 &&
            (LocalAllocRegMask64(ci_rw[static_cast<size_t>(p)].dh,
                                 ci_rw[static_cast<size_t>(p)].dnr) &
             needed_args) != 0) {
          non_pseudo_def_ci.insert(p);
        }
        needed_args &= ~ci_rw[static_cast<size_t>(p)].w_mask;
      }
    }
  }
  auto is_pseudo_def = [&](int ci, int sidx) -> bool {
    if (pinned_seqs.contains(sidx)) return true;
    if (non_pseudo_def_ci.contains(ci)) return false;
    const sched_model::Insn& insn = seq[static_cast<size_t>(sidx)];
    if (insn.kind != sched_model::Insn::Kind::kInsn) return false;
    const RtlExpr& p = insn.pn.pattern;
    if (p.op == RtlOp::kClobber && p.children.size() == 1 && p.children[0].IsHardReg()) {
      const int r = p.children[0].RegNo();
      return (r >= 2 && r <= 25) || (r >= 32 && r <= 63);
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
    if (!r->IsHardReg() || r->IsArgPointerReg() || r->flags.integrated) return false;
    const int hr = r->RegNo();
    return (hr >= 2 && hr <= 25) || (hr >= 32 && hr <= 63);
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
            !is_pseudo_def(ci, sidx)) {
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
        // Mirrors `local-alloc.c:1773-1774` (`combine_regs`: cannot combine into
        // `sreg` when `reg_qty[sreg] == -1`, e.g., non-local/spilled output) and
        // `reload1.c:6489-6493` (`emit_reload_insns` output reload spill store).
        bool is_spilled_output = false;
        if (sidx + 1 < epilogue_begin &&
            sched_model::IsAdjacentReloadContiguityPair(insn, seq[static_cast<size_t>(sidx + 1)],
                                                        mm, stack_bounds)) {
          const auto next_slot = sched_model::detail::TryParsePlainStackSlotMove(
              seq[static_cast<size_t>(sidx + 1)], stack_bounds.frame_pointer_needed);
          is_spilled_output = next_slot.has_value() && next_slot->is_store;
        }
        const int cur_q = active[static_cast<size_t>(rw.dh)];
        const bool continues_cur_q =
            !rw.dc && cur_q >= 0 && qtys[static_cast<size_t>(cur_q)].hr == rw.dh &&
            (rw.dsub || (rw.r_cnt[static_cast<size_t>(rw.dh)] > 0 &&
                         (!kills_dh ||
                          (!is_spilled_output && rw.dnr == qtys[static_cast<size_t>(cur_q)].nregs &&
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
            q.is_pseudo = is_pseudo_def(ci, sidx) && !is_spilled_output;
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
  for (size_t qi = 0; qi < qtys.size(); ++qi) {
    LocalQtyEstimate& q = qtys[qi];
    bool still_active_at_end = false;
    for (int w = 0; w < q.nregs && q.hr + w < 64; ++w) {
      if (active[static_cast<size_t>(q.hr + w)] == static_cast<int>(qi)) {
        still_active_at_end = true;
        break;
      }
    }
    if (still_active_at_end && q.death_ci >= 0 &&
        (live_after[static_cast<size_t>(q.death_ci)] & LocalAllocRegMask64(q.hr, q.nregs)) != 0) {
      q.live_out = true;
    }
    q.priority = ComputeLocalQtyPriority(
        q.n_refs, q.qty_size, 2 * q.birth_ci - (q.clobber_birth ? 1 : 0), 2 * q.death_ci);
  }
}

// Mirrors `local-alloc.c:2158-2182` (`find_free_reg`, `#ifndef REG_ALLOC_ORDER`):
// returns true if a lower call-used register in the same bank and alignment is
// completely untouched anywhere in the block, meaning no local-order rewrite
// can make `find_free_reg` skip that lower register to allocate `hr`.
bool HasUntouchedLowerCallUsedReg(int hr, int nregs, bool in_fp, uint64_t block_touched_mask,
                                  const sched_model::MachineModel& mm) {
  const int lo_begin = in_fp ? kMipsFirstFpr : 2;
  const int lo_limit = mm.CallUsed(hr) ? hr : (in_fp ? (kMipsLastFpr + 1) : 26);
  const int step = in_fp ? (mm.TargetFloat64() ? 1 : 2) : std::max(1, nregs);
  for (int r2 = lo_begin; r2 + nregs <= lo_limit; r2 += step) {
    if (r2 >= 64) break;
    bool all_call_used = true;
    for (int w = 0; w < nregs; ++w) {
      if (!mm.CallUsed(r2 + w)) {
        all_call_used = false;
        break;
      }
    }
    if (!all_call_used) continue;
    if ((block_touched_mask & LocalAllocRegMask64(r2, nregs)) == 0) {
      return true;
    }
  }
  return false;
}

// Mirrors `local-alloc.c:1469-1540, 1598-1695, 2108-2182`: detects overlapping
// local pseudo quantities `(qa, qb)` where `qa.hr < qb.hr`, `qb.priority >
// qa.priority`, and `qa.hr` is unoccupied across `qb`'s lifetime `[b_bh, b_dh)`.
std::vector<LocalPriorityInversion> FindLocalAllocPriorityInversions(
    const std::vector<LocalQtyEstimate>& qtys, const std::vector<uint64_t>& base_busy_half,
    uint64_t block_touched_mask, const sched_model::MachineModel& mm) {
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
          qa.copy_sugg_cnt != qb.copy_sugg_cnt ||
          HasUntouchedLowerCallUsedReg(qb.hr, qb.nregs, qb.in_fp, block_touched_mask, mm)) {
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
                                  const sched_model::PostReloadStackBounds& stack_bounds,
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
                                      ki, cur_seq[static_cast<size_t>(k + 1)], mm, stack_bounds);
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
                                            mm, stack_bounds) &&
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
                                   const sched_model::PostReloadStackBounds& stack_bounds,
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
                                            mm, stack_bounds) &&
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
                                        const sched_model::PostReloadStackBounds& stack_bounds,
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
                                               mm, stack_bounds);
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
// `PreservesSched2OrderSafety`, and exact `kSched2` replay.
void ResolveLocalAllocPriorityInversionsIfVerified(
    RtlBasicBlock* out_blk, const RtlBasicBlock& target_blk, size_t b,
    const sched_model::MachineModel& mm, const sched_model::RegFacts& facts_s2,
    const sched_model::PostReloadStackBounds& stack_bounds, const RtlControlFlowGraph& live_cfg) {
  PostReloadSched2BlockVerifier v;
  if (!v.Init(*out_blk, target_blk, b, mm, facts_s2, stack_bounds, live_cfg, 3, 2)) return;
  uint64_t live_boundary_mask = 0;
  for (int r : v.live_at_end_s2) {
    if (r >= 0 && r < 64) live_boundary_mask |= (uint64_t{1} << r);
  }
  if (const auto lit = live_cfg.sideband.basic_block_live_at_start.find(static_cast<int>(b));
      lit != live_cfg.sideband.basic_block_live_at_start.end()) {
    for (int r : lit->second) {
      if (r >= 0 && r < 64) live_boundary_mask |= (uint64_t{1} << r);
    }
  }
  auto analyze = [&](const std::vector<sched_model::Insn>& seq, const absl::btree_set<int>& excl,
                     std::vector<LocalQtyEstimate>* qtys_out = nullptr) {
    std::vector<LocalQtyEstimate> qtys;
    std::vector<uint64_t> base_busy;
    CollectLocalAllocQtyInfo(seq, v.bounds.prologue_end, v.bounds.epilogue_begin, excl, b, mm,
                             stack_bounds, v.live_at_end_s2, &qtys, &base_busy);
    uint64_t block_touched_mask = live_boundary_mask;
    for (uint64_t m : base_busy) block_touched_mask |= m;
    for (const LocalQtyEstimate& q : qtys) {
      if (q.hr >= 0 && q.hr < 64) block_touched_mask |= LocalAllocRegMask64(q.hr, q.nregs);
    }
    for (int k = v.bounds.prologue_end; k < v.bounds.epilogue_begin; ++k) {
      const auto kinfo =
          sched_model::detail::CollectInsnRegReadDefDeaths(seq[static_cast<size_t>(k)], mm);
      for (int r : kinfo.reads) {
        if (r >= 0 && r < 64) block_touched_mask |= (uint64_t{1} << r);
      }
      for (int r : kinfo.defs) {
        if (r >= 0 && r < 64) block_touched_mask |= (uint64_t{1} << r);
      }
      for (int r : kinfo.deaths) {
        if (r >= 0 && r < 64) block_touched_mask |= (uint64_t{1} << r);
      }
    }
    std::vector<LocalPriorityInversion> invs =
        FindLocalAllocPriorityInversions(qtys, base_busy, block_touched_mask, mm);
    if (qtys_out != nullptr) *qtys_out = std::move(qtys);
    return invs;
  };

  std::vector<int> cur_in_base(static_cast<size_t>(v.n));
  std::iota(cur_in_base.begin(), cur_in_base.end(), 0);
  std::vector<sched_model::Insn> cur_seq = v.base_region.sched_block;
  bool changed = false;

  for (int round = 0; round < 8; ++round) {
    const absl::btree_set<int> cur_excl = v.FindExcludedPrologue(cur_seq);
    std::vector<LocalQtyEstimate> cur_qtys;
    const std::vector<LocalPriorityInversion> cur_invs = analyze(cur_seq, cur_excl, &cur_qtys);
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
      const absl::btree_set<int> cand_excl = v.FindExcludedPrologue(cand_seq);
      if (analyze(cand_seq, cand_excl).size() >= cur_invs.size() ||
          !v.IsOrderSafe(cand_in_base, cand_excl) || !v.ReplaysSched2Target(cand_seq)) {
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
                                       mm, stack_bounds, try_accept)) {
        made_progress = true;
        break;
      }
      if (!inv.a.is_di_libcall && !inv.b.is_di_libcall && inv.b.death_seq < inv.a.death_seq &&
          TrySinkDeathChainForInversion(cur_seq, inv, v.bounds.prologue_end,
                                        v.bounds.epilogue_begin, mm, stack_bounds, try_accept)) {
        made_progress = true;
        break;
      }
      if (!inv.a.is_di_libcall && !inv.b.is_di_libcall && inv.b.birth_seq < inv.a.birth_seq &&
          TryHoistQtyDefAndDeathForInversion(cur_seq, inv, v.bounds.prologue_end,
                                             v.bounds.epilogue_begin, mm, stack_bounds,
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
                                                 stack_bounds, try_accept)) {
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
// strictly enforces `ReplaysSched2Target` and `PreservesSched2OrderSafety`.
void ReuniteSplitInputReloadsIfVerified(RtlBasicBlock* out_blk, const RtlBasicBlock& target_blk,
                                        size_t b, const sched_model::MachineModel& mm,
                                        const sched_model::RegFacts& facts_s2,
                                        const sched_model::PostReloadStackBounds& stack_bounds,
                                        const RtlControlFlowGraph& live_cfg,
                                        const PostReloadFrameSlotClassification& frame_slots) {
  const bool has_incoming_arg_slots = stack_bounds.valid && stack_bounds.frame_size > 0;
  PostReloadSched2BlockVerifier v;
  if (!v.Init(*out_blk, target_blk, b, mm, facts_s2, stack_bounds, live_cfg, 2, 1)) return;
  const int n = v.n;
  const int prologue_end = v.bounds.prologue_end;
  const int epilogue_begin = v.bounds.epilogue_begin;
  const int expected_base = stack_bounds.frame_pointer_needed ? kMipsFpRegno : kMipsSpRegno;
  // Mirrors `config/mips/mips.h:1002, 1820-1821, 1886` (`UNITS_PER_WORD`,
  // `REG_PARM_STACK_SPACE`, `MAX_ARGS_IN_REGISTERS = 4`): incoming stack
  // arguments reside at `argp + 16` (`!gp64`) or `argp + 32` (`gp64`).
  const int64_t incoming_arg_min_off = stack_bounds.frame_size + (mm.Target64Bit() ? 32 : 16);
  const bool is_exit_block = out_blk->successors.empty() && out_blk->addr_vec_targets.empty();

  std::vector<int> cur_in_base(static_cast<size_t>(n));
  std::iota(cur_in_base.begin(), cur_in_base.end(), 0);
  std::vector<sched_model::Insn> cur_seq = v.base_region.sched_block;
  bool changed = false;

  auto try_candidate_order = [&](const std::vector<int>& cand_in_cur,
                                 bool check_order_safety) -> bool {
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
    const absl::btree_set<int> cand_excl = v.FindExcludedPrologue(cand_seq);
    if ((check_order_safety && !v.IsOrderSafe(cand_in_base, cand_excl)) ||
        !v.ReplaysSched2Target(cand_seq)) {
      return false;
    }
    cur_in_base = std::move(cand_in_base);
    cur_seq = std::move(cand_seq);
    changed = true;
    return true;
  };

  enum class SplitInputReloadKind {
    kProvenSpill,
    kIncomingArg,
    kCrossBankMtc1,
    kInheritedSpillCopy,
    kConstDouble,
    kConstIntSpill,
  };

  std::vector<int> identity_order(static_cast<size_t>(n));
  std::iota(identity_order.begin(), identity_order.end(), 0);
  // Mirror `RestoreHoistedDyingUseSpanOrder`: a `(REG_DEAD (mem [base+off]))`
  // note proves `[base+off]` is a spilled pseudo slot (`reload1.c:2515`), never
  // a `caller-save.c` save/restore slot.
  PostReloadFrameSlotClassification effective_slots = frame_slots;
  for (const sched_model::Insn& insn : cur_seq) {
    for (const RtlRegNote& note : insn.pn.reg_notes) {
      int mb = -1;
      int64_t mo = 0, ms = 0;
      if (note.kind == RtlMachineMode::kRegDead &&
          ExtractStackBaseDispMem(note.datum, &mb, &mo, &ms) && mb == expected_base) {
        effective_slots.caller_save_offsets.erase(mo);
        effective_slots.proven_reload_spill_offsets.insert(mo);
      }
    }
  }
  const absl::btree_set<int> block_proven_gpr_spills = CollectBlockProvenGprSpillLoadRegs(
      cur_seq, prologue_end, epilogue_begin, expected_base, effective_slots, mm.Target64Bit());

  auto match_proven_input_reload = [&](int idx, int* out_reg, RtlMachineMode* out_mode,
                                       int64_t* out_wide_off, int64_t* out_sub_sz,
                                       SplitInputReloadKind* out_kind) -> bool {
    const sched_model::Insn& insn = cur_seq[static_cast<size_t>(idx)];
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
    if (ExtractStackBaseDispMem(pat.SetSrc(), &base, &off, &sz) && base == expected_base &&
        !pat.SetSrc().flags.in_struct && !pat.SetSrc().flags.unchanging &&
        !pat.SetSrc().flags.volatil && !effective_slots.caller_save_offsets.contains(off)) {
      const std::optional<int64_t> wide_off = ResolveProvenBigEndianSpillOffset(
          off, sz, effective_slots.proven_reload_spill_offsets, mm.Target64Bit());
      if (wide_off.has_value() && !effective_slots.caller_save_offsets.contains(*wide_off)) {
        *out_reg = rel_r;
        *out_mode = pat.SetDest().mode;
        *out_wide_off = *wide_off;
        *out_sub_sz = sz;
        *out_kind = SplitInputReloadKind::kProvenSpill;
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
        *out_kind = SplitInputReloadKind::kIncomingArg;
        return true;
      }
    }
    // Mirrors `reload1.c:5641-6486` (`emit_reload_insns`): cross-bank
    // GPR->FPR (`mtc1`) input reload into a call-used FPR without notes.
    if (insn.pn.reg_notes.empty() && rel_r >= kMipsFirstFpr && rel_r <= kMipsLastFpr &&
        mm.CallUsed(rel_r) &&
        (pat.SetDest().mode == RtlMachineMode::kSf || pat.SetDest().mode == RtlMachineMode::kDf) &&
        pat.SetSrc().IsHardReg() && pat.SetSrc().mode == pat.SetDest().mode &&
        ((pat.SetSrc().RegNo() >= 2 && pat.SetSrc().RegNo() <= 25) ||
         pat.SetSrc().RegNo() == kMipsFpRegno)) {
      *out_reg = rel_r;
      *out_mode = pat.SetDest().mode;
      *out_wide_off = 0;
      *out_sub_sz = 0;
      *out_kind = SplitInputReloadKind::kCrossBankMtc1;
      return true;
    }
    // Mirrors `reload1.c:517-524, 6583`: rematerialized `const_double` input
    // reload into a call-used FPR without notes.
    if (insn.pn.reg_notes.empty() && rel_r >= kMipsFirstFpr && rel_r <= kMipsLastFpr &&
        mm.CallUsed(rel_r) &&
        (pat.SetDest().mode == RtlMachineMode::kSf || pat.SetDest().mode == RtlMachineMode::kDf) &&
        pat.SetSrc().op == RtlOp::kConstDouble) {
      *out_reg = rel_r;
      *out_mode = pat.SetDest().mode;
      *out_wide_off = 0;
      *out_sub_sz = 0;
      *out_kind = SplitInputReloadKind::kConstDouble;
      return true;
    }
    // Mirrors `reload1.c:517-524, 5641-6130`: rematerialized `const_int` input
    // reload into a proven GPR spill register without notes.
    if (insn.pn.reg_notes.empty() && rel_r >= 2 && rel_r <= 25 &&
        pat.SetSrc().op == RtlOp::kConstInt && block_proven_gpr_spills.contains(rel_r)) {
      *out_reg = rel_r;
      *out_mode = pat.SetDest().mode;
      *out_wide_off = 0;
      *out_sub_sz = 0;
      *out_kind = SplitInputReloadKind::kConstIntSpill;
      return true;
    }
    // Mirrors `reload1.c:5276-5356, 5733-5751` (`choose_reload_regs` /
    // `find_equiv_reg`): inherited spill-store GPR-to-GPR input reload copy
    // `(set (reg rel_r) (reg src_r))` emitted after `(set [sp+off] src_r)
    // (REG_DEAD src_r)` (without notes on the copy).
    if (insn.pn.reg_notes.empty() && mm.CallUsed(rel_r) && rel_r >= 2 && rel_r <= 25 &&
        pat.SetSrc().IsHardReg() && !pat.SetSrc().flags.integrated &&
        pat.SetSrc().mode == pat.SetDest().mode && pat.SetSrc().RegNo() >= 2 &&
        pat.SetSrc().RegNo() <= 25 && pat.SetSrc().RegNo() != rel_r) {
      const int src_r = pat.SetSrc().RegNo();
      for (int st = idx - 1; st >= prologue_end; --st) {
        if (cur_seq[static_cast<size_t>(st)].kind == sched_model::Insn::Kind::kCall ||
            cur_seq[static_cast<size_t>(st)].kind == sched_model::Insn::Kind::kJump) {
          break;
        }
        if (sched_model::detail::IsSpillStoreCopyReloadInheritedRead(cur_seq, identity_order, st,
                                                                     idx, src_r, mm)) {
          *out_reg = rel_r;
          *out_mode = pat.SetDest().mode;
          *out_wide_off = 0;
          *out_sub_sz = 0;
          *out_kind = SplitInputReloadKind::kInheritedSpillCopy;
          return true;
        }
      }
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
                                      stack_bounds.frame_pointer_needed);
    for (int i = prologue_end; i < epilogue_begin; ++i) {
      int rel_r = -1;
      RtlMachineMode rel_mode = RtlMachineMode::kSi;
      int64_t wide_off = 0, sub_sz = 0;
      SplitInputReloadKind kind = SplitInputReloadKind::kProvenSpill;
      if (!match_proven_input_reload(i, &rel_r, &rel_mode, &wide_off, &sub_sz, &kind)) {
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
      if (kind == SplitInputReloadKind::kIncomingArg &&
          cur_seq[static_cast<size_t>(cons)].kind == sched_model::Insn::Kind::kJump) {
        const RtlExpr& src_mem = cur_seq[static_cast<size_t>(i)].pn.pattern.SetSrc();
        const bool cons_has_src_mem_dead = std::any_of(
            cur_seq[static_cast<size_t>(cons)].pn.reg_notes.begin(),
            cur_seq[static_cast<size_t>(cons)].pn.reg_notes.end(), [&](const RtlRegNote& note) {
              return note.kind == RtlMachineMode::kRegDead && note.datum == src_mem;
            });
        if (!cons_has_src_mem_dead) {
          continue;
        }
      }
      if (kind == SplitInputReloadKind::kConstIntSpill) {
        if (!IsInheritedReadOnlyInputReloadChainDead(info, cur_seq, cons, epilogue_begin, rel_r,
                                                     rel_mode, rel_words, mm)) {
          continue;
        }
      } else if (kind == SplitInputReloadKind::kIncomingArg ||
                 kind == SplitInputReloadKind::kCrossBankMtc1 ||
                 kind == SplitInputReloadKind::kInheritedSpillCopy ||
                 kind == SplitInputReloadKind::kConstDouble) {
        // Mirrors `reload.c:1490-1560` + `reload1.c:5276-5356, 5641-6130`:
        // accept either a single dying consumer, an inherited read-only chain
        // ending at `last_u` without `(REG_DEAD rel_r)`, or a single
        // overwriting `combine_reloads` consumer without `(REG_DEAD rel_r)`.
        int last_u = -1;
        if (!SetsAreDisjoint(info.writes[static_cast<size_t>(cons)], rel_words)) {
          if (!insn_has_reg_dead_overlapping(cur_seq[static_cast<size_t>(cons)], rel_r, rel_mode) &&
              !IsWrittenHardRegSpanLiveOutOfBlock(info, cur_seq, cons, rel_r, rel_mode, mm)) {
            last_u = cons;
          }
        } else {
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
                                                        wide_off, effective_slots, mm)) {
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
            !mi.pn.pattern.SetDest().IsHardReg()) {
          all_intervening_for_cons = false;
          break;
        }
        const int mr = mi.pn.pattern.SetDest().RegNo();
        const RtlMachineMode m_mode = mi.pn.pattern.SetDest().mode;
        int dummy_r = -1;
        RtlMachineMode dummy_mode = RtlMachineMode::kSi;
        int64_t dummy_wo = 0, dummy_sz = 0;
        SplitInputReloadKind dummy_kind = SplitInputReloadKind::kProvenSpill;
        const bool is_sibling_reload =
            match_proven_input_reload(m, &dummy_r, &dummy_mode, &dummy_wo, &dummy_sz, &dummy_kind);
        if (!IsHardRegSpanDeadAfter(info, cur_seq, cons, mr, m_mode, mm) && !is_sibling_reload) {
          all_intervening_for_cons = false;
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
        if (!read_by_cons || touched_between) {
          all_intervening_for_cons = false;
          break;
        }
      }
      if (all_intervening_for_cons) continue;

      int unit_lo = i;
      if (kind == SplitInputReloadKind::kProvenSpill && i > prologue_end &&
          IsSubregSpillMemUseInsn(cur_seq[static_cast<size_t>(i - 1)])) {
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
        SplitInputReloadKind m_kind = SplitInputReloadKind::kProvenSpill;
        if (!match_proven_input_reload(m, &mr, &m_mode, &m_wo, &m_sz, &m_kind) ||
            !IsHardRegSpanDeadAfter(info, cur_seq, cons, mr, m_mode, mm) ||
            (m_kind != SplitInputReloadKind::kProvenSpill &&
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

      const bool cons_is_mem_store =
          cur_seq[static_cast<size_t>(cons)].kind == sched_model::Insn::Kind::kInsn &&
          cur_seq[static_cast<size_t>(cons)].pn.pattern.IsSet() &&
          cur_seq[static_cast<size_t>(cons)].pn.pattern.SetDest().op == RtlOp::kMem;
      auto try_sink_input_reload = [&]() -> bool {
        if (sibling_lo < cons) {
          std::vector<int> cand(static_cast<size_t>(n));
          std::iota(cand.begin(), cand.end(), 0);
          std::rotate(cand.begin() + unit_lo, cand.begin() + i + 1, cand.begin() + sibling_lo);
          if (try_candidate_order(cand, /*check_order_safety=*/true)) return true;
        }
        std::vector<int> cand(static_cast<size_t>(n));
        std::iota(cand.begin(), cand.end(), 0);
        std::rotate(cand.begin() + unit_lo, cand.begin() + i + 1, cand.begin() + cons);
        return try_candidate_order(cand, /*check_order_safety=*/true);
      };
      auto try_hoist_span = [&](int lo, int hi) -> bool {
        std::vector<int> cand(static_cast<size_t>(n));
        std::iota(cand.begin(), cand.end(), 0);
        std::rotate(cand.begin() + i + 1, cand.begin() + lo, cand.begin() + hi);
        return try_candidate_order(cand, /*check_order_safety=*/true);
      };
      int cons_end = cons + 1;
      bool moved = false;
      if (cons_is_mem_store) {
        moved = try_sink_input_reload();
      }
      if (!moved && cur_seq[static_cast<size_t>(cons)].kind == sched_model::Insn::Kind::kInsn) {
        if (cons_end < epilogue_begin &&
            !SetsAreDisjoint(info.writes[static_cast<size_t>(cons)], rel_words)) {
          const RtlExpr& out_p = cur_seq[static_cast<size_t>(cons_end)].pn.pattern;
          if (cur_seq[static_cast<size_t>(cons_end)].kind == sched_model::Insn::Kind::kInsn &&
              out_p.IsSet() && out_p.SetSrc().IsHardReg() && out_p.SetSrc().RegNo() == rel_r &&
              out_p.SetSrc().mode == rel_mode &&
              !insn_has_reg_dead_overlapping(cur_seq[static_cast<size_t>(cons_end)], rel_r,
                                             rel_mode)) {
            const bool out_is_gpr_mv =
                (rel_r >= kMipsFirstFpr && out_p.SetDest().IsHardReg() &&
                 out_p.SetDest().RegNo() >= 2 && out_p.SetDest().RegNo() < kMipsFirstFpr);
            int ob = -1;
            int64_t oo = 0, os = 0;
            const bool out_is_spill =
                ExtractStackBaseDispMem(out_p.SetDest(), &ob, &oo, &os) && ob == expected_base &&
                ResolveProvenBigEndianSpillOffset(
                    oo, os, effective_slots.proven_reload_spill_offsets, mm.Target64Bit())
                    .has_value();
            if (out_is_gpr_mv || out_is_spill) {
              ++cons_end;
            }
          }
        }
        if (cons_end > cons + 1) {
          moved = try_hoist_span(cons, cons_end);
        }
        if (!moved) {
          moved = try_hoist_span(cons, cons + 1);
        }
      }
      if (!moved && !cons_is_mem_store) {
        moved = try_sink_input_reload();
      }
      // Mirrors `reload1.c:6475-6486` (`emit_reload_insns`): when neither
      // hoisting `cons` alone nor sinking `i` succeeds because `cons` has
      // contiguous sibling input reloads `[sibling_lo, cons)` immediately
      // before it, hoist `[sibling_lo, cons_end)` together after `i` so true
      // dependencies on sibling input reloads are preserved.
      if (!moved && sibling_lo < cons &&
          cur_seq[static_cast<size_t>(cons)].kind == sched_model::Insn::Kind::kInsn) {
        if (cons_end > cons + 1) {
          moved = try_hoist_span(sibling_lo, cons_end);
        }
        if (!moved) {
          moved = try_hoist_span(sibling_lo, cons + 1);
        }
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

// Partitions `(prod, st)` by `info.reach` (`AnalyzeWithoutPendingListFlushCap`
// transitive closure) into independent insns `I` and `prod`'s transitive
// dependent cone `D`, returning `[0..prod) + I + [prod] + [st..unit_end) + D +
// [unit_end..n)` when `I` and `D` are both non-empty and no `d in D` must
// precede `[st..unit_end)`. Mirrors `reload1.c:6490, 6583` (`emit_reload_insns`)
// + `sched.c:1740-1748` (`pending_lists_length > 32`): when `sched2` hoists
// `prod` and its dependent chain `D` ahead of independent work `I` while
// sinking `prod`'s output spill store `st` behind `I` (especially when `st`
// triggers a pending-list flush after `I`), hoisting `st` alone shifts the flush
// boundary ahead of `I`, whereas sinking `[prod, st, D]` behind `I` restores
// the exact pre-`sched2` partition.
std::optional<std::vector<int>> BuildSinkProdWithDepChainOrder(const PostReloadBlockSchedInfo& info,
                                                               int n, int prod, int st,
                                                               int unit_end) {
  if (info.n != n || info.n > 512 || prod < 0 || prod + 1 >= st || unit_end <= st || unit_end > n) {
    return std::nullopt;
  }
  std::vector<int> indep;
  std::vector<int> dep;
  for (int k = prod + 1; k < st; ++k) {
    if (info.reach[static_cast<size_t>(prod)][static_cast<size_t>(k)]) {
      for (int u = st; u < unit_end; ++u) {
        if (info.reach[static_cast<size_t>(k)][static_cast<size_t>(u)]) {
          return std::nullopt;
        }
      }
      dep.push_back(k);
    } else {
      indep.push_back(k);
    }
  }
  if (indep.empty() || dep.empty()) {
    return std::nullopt;
  }
  std::vector<int> cand;
  cand.reserve(static_cast<size_t>(n));
  for (int i = 0; i < prod; ++i) cand.push_back(i);
  for (int i : indep) cand.push_back(i);
  cand.push_back(prod);
  for (int i = st; i < unit_end; ++i) cand.push_back(i);
  for (int i : dep) cand.push_back(i);
  for (int i = unit_end; i < n; ++i) cand.push_back(i);
  return cand;
}

// Mirrors `reload1.c:6490, 6583` (`emit_reload_insns`): when a proven
// spill-slot output reload store `st` is separated from its producer `prod`,
// reunites `st` immediately after `prod` (or sinks `prod` immediately before
// `st`) strictly under `ReplaysSched2Target` and `PreservesSched2OrderSafety`.
void ReuniteSplitOutputSpillReloadsIfVerified(
    RtlBasicBlock* out_blk, const RtlBasicBlock& target_blk, size_t b,
    const sched_model::MachineModel& mm, const sched_model::RegFacts& facts_s2,
    const sched_model::PostReloadStackBounds& stack_bounds, const RtlControlFlowGraph& live_cfg,
    const PostReloadFrameSlotClassification& frame_slots) {
  PostReloadSched2BlockVerifier v;
  if (!v.Init(*out_blk, target_blk, b, mm, facts_s2, stack_bounds, live_cfg, 2, 1)) return;
  const int n = v.n;
  const int prologue_end = v.bounds.prologue_end;
  const int epilogue_begin = v.bounds.epilogue_begin;
  const bool fp_needed = stack_bounds.frame_pointer_needed;
  const int expected_base = fp_needed ? kMipsFpRegno : kMipsSpRegno;
  const bool is_exit_block = out_blk->successors.empty() && out_blk->addr_vec_targets.empty();

  std::vector<int> cur_in_base(static_cast<size_t>(n));
  std::iota(cur_in_base.begin(), cur_in_base.end(), 0);
  std::vector<sched_model::Insn> cur_seq = v.base_region.sched_block;
  absl::btree_set<std::vector<int>> visited_orders;
  visited_orders.insert(cur_in_base);
  bool changed = false;

  auto try_candidate_order = [&](const std::vector<int>& cand_in_cur) -> bool {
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
    if (visited_orders.contains(cand_in_base)) {
      return false;
    }
    const absl::btree_set<int> cand_excl = v.FindExcludedPrologue(cand_seq);
    if (!v.IsOrderSafe(cand_in_base, cand_excl) || !v.ReplaysSched2Target(cand_seq)) {
      return false;
    }
    visited_orders.insert(cand_in_base);
    cur_in_base = std::move(cand_in_base);
    cur_seq = std::move(cand_seq);
    changed = true;
    return true;
  };

  auto try_invert_reunite_order = [&](const std::vector<int>& cand_in_cur, int prod,
                                      int st) -> bool {
    std::vector<int> cur_to_target(static_cast<size_t>(n), -1);
    std::vector<int> target_to_cur(static_cast<size_t>(n), -1);
    std::vector<bool> used_target(static_cast<size_t>(n), false);
    for (int ci = 0; ci < n; ++ci) {
      const std::string ckey = PostReloadInsnReplayKey(cur_seq[static_cast<size_t>(ci)]);
      for (int ti = 0; ti < n; ++ti) {
        if (!used_target[static_cast<size_t>(ti)] &&
            v.target_keys[static_cast<size_t>(ti)] == ckey) {
          cur_to_target[static_cast<size_t>(ci)] = ti;
          target_to_cur[static_cast<size_t>(ti)] = ci;
          used_target[static_cast<size_t>(ti)] = true;
          break;
        }
      }
      if (cur_to_target[static_cast<size_t>(ci)] < 0) return false;
    }
    const int t_prod = cur_to_target[static_cast<size_t>(prod)];
    const int t_st = cur_to_target[static_cast<size_t>(st)];
    std::vector<int> pref_in_target(static_cast<size_t>(n));
    for (int p = 0; p < n; ++p) {
      pref_in_target[static_cast<size_t>(p)] =
          cur_to_target[static_cast<size_t>(cand_in_cur[static_cast<size_t>(p)])];
    }
    std::vector<sched_model::AdjacentPair> adj = {
        sched_model::AdjacentPair{.first = t_prod, .second = t_st}};
    const std::optional<std::vector<int>> inv_in_target = sched_model::InvertBlockOrder(
        v.target_region.sched_block, facts_s2, mm, sched_model::Phase::kSched2, v.live_at_end_s2,
        pref_in_target, adj);
    if (!inv_in_target.has_value() || static_cast<int>(inv_in_target->size()) != n) {
      return false;
    }
    std::vector<int> perm_in_target = *inv_in_target;
    auto build_seq_from_target = [&](const std::vector<int>& pt) {
      std::vector<sched_model::Insn> seq;
      seq.reserve(static_cast<size_t>(n));
      for (int p = 0; p < n; ++p) {
        sched_model::Insn insn = cur_seq[static_cast<size_t>(
            target_to_cur[static_cast<size_t>(pt[static_cast<size_t>(p)])])];
        insn.luid = p;
        seq.push_back(std::move(insn));
      }
      return seq;
    };
    std::vector<sched_model::Insn> inv_seq = build_seq_from_target(perm_in_target);
    const bool cur_clean_prol = (b != 0) || v.FindExcludedPrologue(cur_seq).empty();
    if (b == 0 && cur_clean_prol) {
      const sched_model::PostReloadBodyBounds ibds =
          sched_model::FindPostReloadBodyBounds(inv_seq, b);
      if (!sched_model::FindInterleavedPrologueSaveBodyIndices(inv_seq, ibds, b, mm).empty()) {
        const sched_model::Block0ProloguePlan plan =
            sched_model::AnalyzeBlock0ProloguePlan(inv_seq, ibds, mm);
        if (plan.canonical_order.empty()) return false;
        std::vector<int> hp;
        hp.reserve(static_cast<size_t>(n));
        for (int i = 0; i < plan.insert_pos; ++i) {
          if (!plan.prologue_indices.contains(i)) hp.push_back(i);
        }
        hp.insert(hp.end(), plan.canonical_order.begin(), plan.canonical_order.end());
        for (int i = plan.insert_pos; i < n; ++i) {
          if (!plan.prologue_indices.contains(i)) hp.push_back(i);
        }
        if (static_cast<int>(hp.size()) != n) return false;
        std::vector<int> hoisted_target(static_cast<size_t>(n));
        for (int p = 0; p < n; ++p) {
          hoisted_target[static_cast<size_t>(p)] =
              perm_in_target[static_cast<size_t>(hp[static_cast<size_t>(p)])];
        }
        perm_in_target = std::move(hoisted_target);
        inv_seq = build_seq_from_target(perm_in_target);
      }
    }
    int pos_prod = -1, pos_st = -1;
    for (int p = 0; p < n; ++p) {
      if (perm_in_target[static_cast<size_t>(p)] == t_prod) pos_prod = p;
      if (perm_in_target[static_cast<size_t>(p)] == t_st) pos_st = p;
    }
    if (pos_prod < 0 || pos_st != pos_prod + 1) return false;
    const sched_model::PostReloadBodyBounds inv_bds =
        sched_model::FindPostReloadBodyBounds(inv_seq, b);
    const absl::btree_set<int> inv_excl =
        sched_model::FindInterleavedPrologueSaveBodyIndices(inv_seq, inv_bds, b, mm);
    if (b == 0 && cur_clean_prol && !inv_excl.empty()) return false;
    const bool cur_clean_dead =
        !sched_model::HasInvertedPureReaderRegDeadInBody(cur_seq, prologue_end, epilogue_begin, mm);
    if (cur_clean_dead && sched_model::HasInvertedPureReaderRegDeadInBody(
                              inv_seq, inv_bds.prologue_end, inv_bds.epilogue_begin, mm)) {
      return false;
    }
    if (!v.ReplaysSched2Target(inv_seq)) return false;
    std::vector<int> inv_in_base(static_cast<size_t>(n));
    for (int p = 0; p < n; ++p) {
      inv_in_base[static_cast<size_t>(p)] = cur_in_base[static_cast<size_t>(
          target_to_cur[static_cast<size_t>(perm_in_target[static_cast<size_t>(p)])])];
    }
    const sched_model::PostReloadBodyBounds target_bds =
        sched_model::FindPostReloadBodyBounds(v.target_region.sched_block, b);
    if (!v.IsOrderSafe(inv_in_base, inv_excl) &&
        !sched_model::PreservesSched2OrderSafety(
            v.target_region.sched_block, perm_in_target, target_bds.prologue_end,
            target_bds.epilogue_begin, v.live_at_end_s2, facts_s2, mm,
            /*allow_pure_reader_reg_dead_transfer=*/false, stack_bounds, inv_excl)) {
      return false;
    }
    cur_in_base = std::move(inv_in_base);
    cur_seq = std::move(inv_seq);
    changed = true;
    return true;
  };

  auto match_cross_bank_output_reload = [&](const sched_model::Insn& insn, int* out_fpr,
                                            RtlMachineMode* out_mode) -> bool {
    if (insn.kind != sched_model::Insn::Kind::kInsn || !insn.pn.reg_notes.empty()) return false;
    const RtlExpr& p = insn.pn.pattern;
    if (!p.IsSet() || !p.SetDest().IsHardReg() || p.SetDest().flags.integrated ||
        !p.SetSrc().IsHardReg() || p.SetDest().mode != p.SetSrc().mode ||
        (p.SetDest().mode != RtlMachineMode::kSf && p.SetDest().mode != RtlMachineMode::kDf)) {
      return false;
    }
    const int dst_r = p.SetDest().RegNo();
    const int src_r = p.SetSrc().RegNo();
    if (!((dst_r >= 2 && dst_r <= 25) || dst_r == kMipsFpRegno) || src_r < kMipsFirstFpr ||
        src_r > kMipsLastFpr || !mm.CallUsed(src_r)) {
      return false;
    }
    *out_fpr = src_r;
    *out_mode = p.SetSrc().mode;
    return true;
  };

  const int max_iters = std::min(32, std::max(4, epilogue_begin - prologue_end));
  for (int iter = 0; iter < max_iters; ++iter) {
    bool iter_progress = false;
    const PostReloadBlockSchedInfo info = BuildPostReloadBlockSchedInfo(
        cur_seq, b, facts_s2, mm, v.live_at_end_s2, is_exit_block, fp_needed);
    for (int st = prologue_end + 1; st < epilogue_begin; ++st) {
      int src_r = -1;
      int64_t off = 0, sz = 0, wide_off = 0;
      int prod = -1;
      bool is_md_output_reload = false;
      const bool is_stack_spill =
          !frame_slots.proven_reload_spill_offsets.empty() &&
          MatchProvenOutputSpillStore(cur_seq[static_cast<size_t>(st)], expected_base, frame_slots,
                                      mm, fp_needed, &src_r, &off, &sz, &wide_off);
      if (is_stack_spill) {
        prod = FindProvenOutputSpillProducer(cur_seq, info, frame_slots, st, prologue_end,
                                             expected_base, mm, src_r, off, sz, wide_off);
      } else {
        int md_r = -1;
        RtlMachineMode out_mode = RtlMachineMode::kSf;
        if (!frame_slots.proven_reload_spill_offsets.empty() && st + 1 < epilogue_begin &&
            cur_seq[static_cast<size_t>(st)].kind == sched_model::Insn::Kind::kInsn &&
            IsReloadMdOutputMove(cur_seq[static_cast<size_t>(st)].pn, &md_r) &&
            cur_seq[static_cast<size_t>(st)].pn.pattern.SetDest().RegNo() < 32) {
          // Only reunite split MD output moves (`mflo`/`mfhi`) that feed an
          // immediately-attached proven output spill store (`reload1.c:6490,
          // 6583` spilled-MD output reload cluster `[mflo scratch; sw scratch,
          // spill_slot]`), leaving plain non-spilled `mflo` barriers untouched.
          int next_spill_r = -1;
          int64_t next_off = 0, next_sz = 0, next_wide_off = 0;
          const int md_dst_r = cur_seq[static_cast<size_t>(st)].pn.pattern.SetDest().RegNo();
          const bool has_attached_spill =
              MatchProvenOutputSpillStore(cur_seq[static_cast<size_t>(st + 1)], expected_base,
                                          frame_slots, mm, fp_needed, &next_spill_r, &next_off,
                                          &next_sz, &next_wide_off) &&
              next_spill_r == md_dst_r;
          if (!has_attached_spill) {
            continue;
          }
          is_md_output_reload = true;
          const RtlMachineMode md_mode = cur_seq[static_cast<size_t>(st)].pn.pattern.SetSrc().mode;
          absl::btree_set<int> md_words;
          const int mnr = std::max(1, mm.HardRegNRegs(md_r, md_mode));
          for (int w = 0; w < mnr; ++w) md_words.insert(md_r + w);
          for (int k = st - 1; k >= prologue_end; --k) {
            if (cur_seq[static_cast<size_t>(k)].kind == sched_model::Insn::Kind::kCall ||
                cur_seq[static_cast<size_t>(k)].kind == sched_model::Insn::Kind::kJump) {
              break;
            }
            if (!SetsAreDisjoint(info.writes[static_cast<size_t>(k)], md_words)) {
              if (sched_model::IsAdjacentMdOutputReloadPair(cur_seq[static_cast<size_t>(k)],
                                                            cur_seq[static_cast<size_t>(st)])) {
                prod = k;
              }
              break;
            }
          }
        } else if (match_cross_bank_output_reload(cur_seq[static_cast<size_t>(st)], &src_r,
                                                  &out_mode)) {
          absl::btree_set<int> src_words;
          const int snr = std::max(1, mm.HardRegNRegs(src_r, out_mode));
          for (int w = 0; w < snr; ++w) src_words.insert(src_r + w);
          for (int k = st - 1; k >= prologue_end; --k) {
            if (cur_seq[static_cast<size_t>(k)].kind == sched_model::Insn::Kind::kCall ||
                cur_seq[static_cast<size_t>(k)].kind == sched_model::Insn::Kind::kJump) {
              break;
            }
            if (!SetsAreDisjoint(info.writes[static_cast<size_t>(k)], src_words)) {
              const RtlExpr& kp = cur_seq[static_cast<size_t>(k)].pn.pattern;
              if (cur_seq[static_cast<size_t>(k)].kind == sched_model::Insn::Kind::kInsn &&
                  kp.IsSet() && kp.SetDest().IsHardReg() && kp.SetDest().RegNo() == src_r &&
                  !kp.SetSrc().IsReg() && kp.SetSrc().op != RtlOp::kMem &&
                  kp.SetSrc().op != RtlOp::kConstDouble) {
                prod = k;
              }
              break;
            }
          }
        } else {
          continue;
        }
      }
      if (prod < prologue_end || prod + 1 >= st) {
        continue;
      }
      // Do not treat `st` as split when every intervening insn in `(prod, st)`
      // is already a sibling output spill store of the same multi-`SET` `prod`
      // (or sibling MD output reload + spill of `prod`).
      if (is_stack_spill) {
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
      }
      int unit_end = st + 1;
      if (is_md_output_reload) {
        // Keep any immediately-attached output spill store of the MD move's
        // destination glued with `st` so reuniting `mflo`/`mfhi` with `mult`
        // does not split `(mflo dst; sw dst, spill_slot)`.
        while (unit_end < epilogue_begin) {
          const sched_model::Insn& prev_u = cur_seq[static_cast<size_t>(unit_end - 1)];
          const sched_model::Insn& next_u = cur_seq[static_cast<size_t>(unit_end)];
          const bool is_attached_spill =
              next_u.pn.pattern.IsSet() && next_u.pn.pattern.children.size() == 2 &&
              next_u.pn.pattern.SetDest().op == RtlOp::kMem &&
              sched_model::IsAdjacentReloadContiguityPair(prev_u, next_u, mm, stack_bounds);
          if (!is_attached_spill) break;
          ++unit_end;
        }
      }
      bool moved = false;
      {
        std::vector<int> cand(static_cast<size_t>(n));
        std::iota(cand.begin(), cand.end(), 0);
        std::rotate(cand.begin() + prod + 1, cand.begin() + st, cand.begin() + unit_end);
        moved = try_candidate_order(cand);
      }
      if (!moved) {
        std::vector<int> cand(static_cast<size_t>(n));
        std::iota(cand.begin(), cand.end(), 0);
        std::rotate(cand.begin() + prod, cand.begin() + prod + 1, cand.begin() + st);
        moved = try_candidate_order(cand);
      }
      if (!moved) {
        if (const std::optional<std::vector<int>> dep_cand =
                BuildSinkProdWithDepChainOrder(info, n, prod, st, unit_end);
            dep_cand.has_value()) {
          moved = try_candidate_order(*dep_cand);
        }
      }
      if (!moved) {
        // When sinking `prod` past `(prod, st)` would cross an instruction `k`
        // carrying `(REG_DEAD ar)` for an address register `ar` of a
        // `(REG_EQUIV (mem ...))` load whose destination dies at `prod`, defer
        // those address-killing instructions past `st` together with sinking
        // `prod` before `st` so the `REG_EQUIV` remains valid
        // (`local-alloc.c:540-603`).
        const auto prod_rd = sched_model::detail::CollectInsnRegReadDefDeaths(
            cur_seq[static_cast<size_t>(prod)], mm);
        absl::btree_set<int> equiv_addr_regs;
        for (int dr : prod_rd.deaths) {
          for (int q = prod - 1; q >= prologue_end; --q) {
            const auto q_rd = sched_model::detail::CollectInsnRegReadDefDeaths(
                cur_seq[static_cast<size_t>(q)], mm);
            if (!q_rd.defs.contains(dr)) continue;
            for (const RtlRegNote& note : cur_seq[static_cast<size_t>(q)].pn.reg_notes) {
              if (note.kind == RtlMachineMode::kRegEquiv && note.datum.op == RtlOp::kMem &&
                  !note.datum.children.empty()) {
                sched_model::detail::CollectRegReads(note.datum.children[0], &equiv_addr_regs);
              }
            }
            break;
          }
        }
        if (!equiv_addr_regs.empty()) {
          std::vector<int> defer_after_st;
          absl::btree_set<int> defer_set;
          for (int k = prod + 1; k < st; ++k) {
            const auto k_rd = sched_model::detail::CollectInsnRegReadDefDeaths(
                cur_seq[static_cast<size_t>(k)], mm);
            if (!SetsAreDisjoint(k_rd.deaths, equiv_addr_regs)) {
              defer_after_st.push_back(k);
              defer_set.insert(k);
            }
          }
          if (!defer_after_st.empty()) {
            std::vector<int> cand;
            cand.reserve(static_cast<size_t>(n));
            for (int i = 0; i < prod; ++i) cand.push_back(i);
            for (int i = prod + 1; i < st; ++i) {
              if (!defer_set.contains(i)) cand.push_back(i);
            }
            cand.push_back(prod);
            cand.push_back(st);
            for (int k : defer_after_st) cand.push_back(k);
            for (int i = st + 1; i < n; ++i) cand.push_back(i);
            moved = try_candidate_order(cand) || try_invert_reunite_order(cand, prod, st);
          }
        }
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

// Priority-encoded Stage 3 `choice_id` prefixes (higher `choice_id` is flipped
// first by `PipelineSolver` CBJ `*explain_keys.rbegin()`):
//   0x53330500: synthetic `REG_RETVAL` alignment
//   0x53330400: disjoint `no_conflict` `REG_RETVAL` restore
//   0x53330300: `COND_EXPR` diamond noop restore/align
//   0x53330200: early-return noop-move alignment
//   0x53330100: block `kSched2` preimage alternatives
constexpr uint64_t kStage3BlockPreimageChoicePrefix = uint64_t{0x53330100u} << 32;
constexpr uint64_t kStage3EarlyReturnNoopChoicePrefix = uint64_t{0x53330200u} << 32;
constexpr uint64_t kStage3CondExprNoopChoicePrefix = uint64_t{0x53330300u} << 32;
constexpr uint64_t kStage3DisjointRetvalRestorePrefix = uint64_t{0x53330400u} << 32;
constexpr uint64_t kStage3RetvalAlignPrefix = uint64_t{0x53330500u} << 32;
constexpr size_t kMaxStage3BlockPreimageAlts = 5;
constexpr size_t kMaxStage3NoopSlotAlts = 4;

// Mirrors `function.c:3668-3742, 5129-5144` (`assign_parms`) +
// `sched.c:3191-3215`: returns body-relative indices of block-0 entry-parameter
// copies (`$a0-$a3` / `$f12-$f15` -> non-fixed reg or proven spill slot) that
// `sched2` displaced below leading non-copy body instructions.
std::vector<int> CollectDisplacedBlock0EntryArgCopies(
    absl::Span<const sched_model::Insn> post_reload_body,
    const absl::btree_set<int>& excluded_prologue_body_indices, const sched_model::MachineModel& mm,
    const sched_model::PostReloadStackBounds& stack_bounds,
    const PostReloadFrameSlotClassification& frame_slots) {
  std::vector<int> displaced;
  const int body_len = static_cast<int>(post_reload_body.size());
  if (body_len <= 1) return displaced;

  int limit = body_len;
  int first_call_idx = -1;
  for (int i = 0; i < body_len; ++i) {
    if (post_reload_body[static_cast<size_t>(i)].kind == sched_model::Insn::Kind::kCall) {
      first_call_idx = i;
      limit = i;
      break;
    }
    if (post_reload_body[static_cast<size_t>(i)].kind == sched_model::Insn::Kind::kJump) {
      limit = i;
      break;
    }
  }
  if (limit <= 1) return displaced;

  std::vector<absl::btree_set<int>> call_arg_defs(static_cast<size_t>(limit));
  if (first_call_idx >= 0) {
    absl::btree_set<int> needed_args;
    for (const RtlExpr& fu : post_reload_body[static_cast<size_t>(first_call_idx)].pn.call_fusage) {
      sched_model::detail::CollectRegReads(fu, &needed_args);
    }
    for (int prev = first_call_idx - 1; prev >= 0 && !needed_args.empty(); --prev) {
      if (excluded_prologue_body_indices.contains(prev)) continue;
      const auto info = sched_model::detail::CollectInsnRegReadDefDeaths(
          post_reload_body[static_cast<size_t>(prev)], mm);
      for (int d : info.defs) {
        if (needed_args.contains(d)) {
          call_arg_defs[static_cast<size_t>(prev)].insert(d);
          needed_args.erase(d);
        }
      }
    }
  }

  auto is_incoming_arg_reg = [](int r) {
    return (r >= sched_model::detail::kMipsArgRegFirst &&
            r <= sched_model::detail::kMipsArgRegLast) ||
           (r >= sched_model::detail::kMipsFpArgRegFirst &&
            r <= sched_model::detail::kMipsFpArgRegFirst + 3);
  };
  auto is_fixed_or_special = [&](int r) {
    return r <= 1 || (r >= 26 && r <= 29) || r == kMipsRaRegno || r >= kMipsFirstPseudoRegister ||
           (r == kMipsFpRegno && stack_bounds.frame_pointer_needed);
  };

  bool in_leading_pinned = true;
  absl::btree_set<int> written_hard_regs;
  absl::btree_set<int> word_copied_args;
  const int expected_base = stack_bounds.frame_pointer_needed ? kMipsFpRegno : kMipsSpRegno;
  for (int rel = 0; rel < limit; ++rel) {
    if (excluded_prologue_body_indices.contains(rel)) continue;
    const sched_model::Insn& insn = post_reload_body[static_cast<size_t>(rel)];
    const RtlExpr& pat = insn.pn.pattern;
    if (in_leading_pinned && sched_model::detail::IsBlock0PinnedParamCopy(insn)) {
      if (pat.IsSet() && pat.children.size() == 2 && pat.SetDest().IsHardReg() &&
          pat.SetSrc().IsHardReg()) {
        const RtlExpr& s = pat.SetSrc();
        if ((s.mode == RtlMachineMode::kSi || s.mode == RtlMachineMode::kDi) &&
            s.RegNo() >= sched_model::detail::kMipsArgRegFirst &&
            s.RegNo() <= sched_model::detail::kMipsArgRegLast) {
          word_copied_args.insert(s.RegNo());
        }
      }
      const auto info = sched_model::detail::CollectInsnRegReadDefDeaths(insn, mm);
      written_hard_regs.insert(info.defs.begin(), info.defs.end());
      continue;
    }
    in_leading_pinned = false;

    if (insn.kind == sched_model::Insn::Kind::kInsn && pat.IsSet() && pat.children.size() == 2 &&
        pat.SetDest().op == RtlOp::kMem && pat.SetSrc().IsHardReg() &&
        !pat.SetSrc().IsArgPointerReg()) {
      int base = -1;
      int64_t off = 0, sz = 0;
      const int sr = pat.SetSrc().RegNo();
      if (is_incoming_arg_reg(sr) && ExtractStackBaseDispMem(pat.SetDest(), &base, &off, &sz) &&
          base == expected_base &&
          (frame_slots.proven_reload_spill_offsets.contains(off) ||
           stack_bounds.stack_slot_store_offsets.contains(off)) &&
          !stack_bounds.caller_save_slot_offsets.contains(off)) {
        const int snr = mm.HardRegNRegs(sr, pat.SetSrc().mode);
        bool src_clobbered = false;
        for (int k = 0; k < snr; ++k) {
          if (written_hard_regs.contains(sr + k)) src_clobbered = true;
        }
        const bool narrow_unpaired = (pat.SetDest().mode == RtlMachineMode::kQi ||
                                      pat.SetDest().mode == RtlMachineMode::kHi) &&
                                     (pat.SetSrc().mode == RtlMachineMode::kQi ||
                                      pat.SetSrc().mode == RtlMachineMode::kHi) &&
                                     sr >= sched_model::detail::kMipsArgRegFirst &&
                                     sr <= sched_model::detail::kMipsArgRegLast &&
                                     !word_copied_args.contains(sr);
        if (!src_clobbered && !narrow_unpaired) {
          displaced.push_back(rel);
          if ((pat.SetSrc().mode == RtlMachineMode::kSi ||
               pat.SetSrc().mode == RtlMachineMode::kDi) &&
              sr >= sched_model::detail::kMipsArgRegFirst &&
              sr <= sched_model::detail::kMipsArgRegLast) {
            word_copied_args.insert(sr);
          }
        }
      }
    } else if (insn.kind == sched_model::Insn::Kind::kInsn && pat.IsSet() &&
               pat.children.size() == 2 && pat.SetDest().IsHardReg() &&
               !pat.SetDest().IsArgPointerReg() && !pat.SetDest().flags.frame_related &&
               (!pat.SetDest().flags.integrated ||
                !written_hard_regs.contains(pat.SetDest().RegNo()))) {
      const RtlExpr& dst = pat.SetDest();
      const int dr = dst.RegNo();
      const RtlExpr* inner_src = &pat.SetSrc();
      while ((inner_src->op == RtlOp::kSubreg || inner_src->op == RtlOp::kSignExtend ||
              inner_src->op == RtlOp::kZeroExtend || inner_src->op == RtlOp::kSignExtract ||
              inner_src->op == RtlOp::kZeroExtract) &&
             !inner_src->children.empty()) {
        inner_src = &inner_src->children[0];
      }
      if (!is_fixed_or_special(dr) && inner_src->IsHardReg() && !inner_src->IsArgPointerReg() &&
          is_incoming_arg_reg(inner_src->RegNo()) && inner_src->RegNo() != dr &&
          !call_arg_defs[static_cast<size_t>(rel)].contains(dr)) {
        const int sr = inner_src->RegNo();
        const int snr = mm.HardRegNRegs(sr, inner_src->mode);
        bool src_clobbered = false;
        for (int k = 0; k < snr; ++k) {
          if (written_hard_regs.contains(sr + k)) src_clobbered = true;
        }
        const bool narrow_unpaired =
            pat.SetSrc().op == RtlOp::kReg &&
            (dst.mode == RtlMachineMode::kQi || dst.mode == RtlMachineMode::kHi) &&
            (pat.SetSrc().mode == RtlMachineMode::kQi ||
             pat.SetSrc().mode == RtlMachineMode::kHi) &&
            sr >= sched_model::detail::kMipsArgRegFirst &&
            sr <= sched_model::detail::kMipsArgRegLast && !word_copied_args.contains(sr);
        const bool is_scratch_mtc1_reload =
            dr >= sched_model::detail::kMipsFpRegFirst &&
            dr < sched_model::detail::kMipsCalleeSavedFprFirst &&
            sr < sched_model::detail::kMipsFpRegFirst && rel + 1 < body_len &&
            sched_model::IsAdjacentReloadContiguityPair(
                insn, post_reload_body[static_cast<size_t>(rel + 1)], mm, stack_bounds);
        if (!src_clobbered && !narrow_unpaired && !is_scratch_mtc1_reload) {
          displaced.push_back(rel);
          if ((pat.SetSrc().mode == RtlMachineMode::kSi ||
               pat.SetSrc().mode == RtlMachineMode::kDi) &&
              sr >= sched_model::detail::kMipsArgRegFirst &&
              sr <= sched_model::detail::kMipsArgRegLast) {
            word_copied_args.insert(sr);
          }
        }
      }
    }
    const auto info = sched_model::detail::CollectInsnRegReadDefDeaths(insn, mm);
    written_hard_regs.insert(info.defs.begin(), info.defs.end());
  }
  return displaced;
}

bool BuildBlockBijectionAndReloadAdjacent(const sched_model::ParsedSchedRegion& base_region,
                                          const sched_model::ParsedSchedRegion& target_region,
                                          const sched_model::MachineModel& mm,
                                          const sched_model::PostReloadStackBounds& stack_bounds,
                                          std::vector<int>* base_to_target,
                                          std::vector<int>* target_to_base,
                                          std::vector<sched_model::AdjacentPair>* reload_adjacent) {
  const int n = static_cast<int>(base_region.sched_block.size());
  if (!base_region.valid || !target_region.valid ||
      static_cast<int>(target_region.sched_block.size()) != n) {
    return false;
  }
  absl::btree_map<std::string, std::vector<int>> target_buckets;
  for (int t = 0; t < n; ++t) {
    target_buckets[BuildSchedModelPatternKey(target_region.sched_block[static_cast<size_t>(t)])]
        .push_back(t);
  }
  absl::btree_map<std::string, size_t> cursor;
  base_to_target->assign(static_cast<size_t>(n), -1);
  target_to_base->assign(static_cast<size_t>(n), -1);
  for (int bi = 0; bi < n; ++bi) {
    const std::string key =
        BuildSchedModelPatternKey(base_region.sched_block[static_cast<size_t>(bi)]);
    const auto it = target_buckets.find(key);
    if (it == target_buckets.end() || cursor[key] >= it->second.size()) {
      return false;
    }
    const int t = it->second[cursor[key]++];
    (*base_to_target)[static_cast<size_t>(bi)] = t;
    (*target_to_base)[static_cast<size_t>(t)] = bi;
  }
  reload_adjacent->clear();
  for (int i = 0; i + 1 < n; ++i) {
    if (sched_model::IsAdjacentMdOutputReloadPair(
            base_region.sched_block[static_cast<size_t>(i)],
            base_region.sched_block[static_cast<size_t>(i + 1)]) ||
        sched_model::IsAdjacentReloadContiguityPair(
            base_region.sched_block[static_cast<size_t>(i)],
            base_region.sched_block[static_cast<size_t>(i + 1)], mm, stack_bounds)) {
      reload_adjacent->push_back(sched_model::AdjacentPair{
          .first = (*base_to_target)[static_cast<size_t>(i)],
          .second = (*base_to_target)[static_cast<size_t>(i + 1)],
      });
    }
  }
  return true;
}

std::optional<std::vector<int>> TryInvertWithPrefInBase(
    const sched_model::ParsedSchedRegion& base_region,
    const sched_model::ParsedSchedRegion& target_region,
    const sched_model::PostReloadBodyBounds& bounds, size_t b, const sched_model::MachineModel& mm,
    const sched_model::RegFacts& facts_s2, const sched_model::PostReloadStackBounds& stack_bounds,
    const absl::btree_set<int>& live_at_end_s2, const std::vector<int>& base_to_target,
    const std::vector<int>& target_to_base, const std::vector<int>& pref_in_base,
    absl::Span<const sched_model::AdjacentPair> reload_adjacent, bool check_safety,
    bool require_no_inverted_reg_dead, bool repair_inverted_reg_dead = false,
    bool allow_guided_call_arg_copy_reload = false) {
  const int n = static_cast<int>(base_region.sched_block.size());
  if (static_cast<int>(pref_in_base.size()) != n) return std::nullopt;
  std::vector<int> pref_in_target(static_cast<size_t>(n));
  for (int pos = 0; pos < n; ++pos) {
    pref_in_target[static_cast<size_t>(pos)] =
        base_to_target[static_cast<size_t>(pref_in_base[static_cast<size_t>(pos)])];
  }
  const std::optional<std::vector<int>> inv_in_target = sched_model::InvertBlockOrder(
      target_region.sched_block, facts_s2, mm, sched_model::Phase::kSched2, live_at_end_s2,
      pref_in_target, reload_adjacent);
  if (!inv_in_target.has_value()) {
    return std::nullopt;
  }
  std::vector<int> cand_in_base(static_cast<size_t>(n));
  std::vector<sched_model::Insn> cand_seq;
  cand_seq.reserve(static_cast<size_t>(n));
  for (int pos = 0; pos < n; ++pos) {
    const int bi = target_to_base[static_cast<size_t>((*inv_in_target)[static_cast<size_t>(pos)])];
    cand_in_base[static_cast<size_t>(pos)] = bi;
    sched_model::Insn insn = base_region.sched_block[static_cast<size_t>(bi)];
    insn.luid = pos;
    cand_seq.push_back(std::move(insn));
  }
  if (b == 0 &&
      sched_model::FindInterleavedPrologueSaveBodyIndices(base_region.sched_block, bounds, b, mm)
          .empty()) {
    const sched_model::PostReloadBodyBounds cand_bounds =
        sched_model::FindPostReloadBodyBounds(cand_seq, b);
    if (!sched_model::FindInterleavedPrologueSaveBodyIndices(cand_seq, cand_bounds, b, mm)
             .empty()) {
      const sched_model::Block0ProloguePlan plan =
          sched_model::AnalyzeBlock0ProloguePlan(cand_seq, cand_bounds, mm);
      if (plan.canonical_order.empty()) {
        return std::nullopt;
      }
      std::vector<int> hoist_perm;
      hoist_perm.reserve(static_cast<size_t>(n));
      for (int i = 0; i < plan.insert_pos; ++i) {
        if (!plan.prologue_indices.contains(i)) hoist_perm.push_back(i);
      }
      hoist_perm.insert(hoist_perm.end(), plan.canonical_order.begin(), plan.canonical_order.end());
      for (int i = plan.insert_pos; i < n; ++i) {
        if (!plan.prologue_indices.contains(i)) hoist_perm.push_back(i);
      }
      if (static_cast<int>(hoist_perm.size()) != n) {
        return std::nullopt;
      }
      std::vector<int> hoisted_in_base(static_cast<size_t>(n));
      std::vector<sched_model::Insn> hoisted_seq;
      hoisted_seq.reserve(static_cast<size_t>(n));
      for (int pos = 0; pos < n; ++pos) {
        const int src_pos = hoist_perm[static_cast<size_t>(pos)];
        hoisted_in_base[static_cast<size_t>(pos)] = cand_in_base[static_cast<size_t>(src_pos)];
        sched_model::Insn insn = cand_seq[static_cast<size_t>(src_pos)];
        insn.luid = pos;
        hoisted_seq.push_back(std::move(insn));
      }
      const sched_model::PostReloadBodyBounds hoisted_bounds =
          sched_model::FindPostReloadBodyBounds(hoisted_seq, b);
      if (!sched_model::FindInterleavedPrologueSaveBodyIndices(hoisted_seq, hoisted_bounds, b, mm)
               .empty()) {
        return std::nullopt;
      }
      sched_model::ParsedSchedRegion hoisted_reg = base_region;
      hoisted_reg.sched_block = hoisted_seq;
      if (!BlockReplaysSched2Target(hoisted_reg, target_region, facts_s2, mm, live_at_end_s2)) {
        return std::nullopt;
      }
      cand_in_base = std::move(hoisted_in_base);
      cand_seq = std::move(hoisted_seq);
    }
  }
  if (require_no_inverted_reg_dead && sched_model::HasInvertedPureReaderRegDeadInBody(
                                          cand_seq, bounds.prologue_end, bounds.epilogue_begin, mm,
                                          allow_guided_call_arg_copy_reload)) {
    bool repaired_ok = false;
    if (repair_inverted_reg_dead) {
      for (sched_model::InvertedRegDeadSeedMode mode :
           {sched_model::InvertedRegDeadSeedMode::kDeferAfterReaders,
            sched_model::InvertedRegDeadSeedMode::kDeferAfterReadersPullEquiv}) {
        const std::optional<std::vector<int>> rep_in_cand =
            sched_model::BuildInvertedRegDeadSeedOrderInBase(
                cand_seq, bounds.prologue_end, bounds.epilogue_begin, facts_s2, mm, mode,
                /*excluded_prologue_body_indices=*/{}, allow_guided_call_arg_copy_reload);
        if (!rep_in_cand.has_value() || static_cast<int>(rep_in_cand->size()) != n) continue;
        std::vector<int> rep_in_base(static_cast<size_t>(n));
        std::vector<sched_model::Insn> rep_seq;
        rep_seq.reserve(static_cast<size_t>(n));
        for (int pos = 0; pos < n; ++pos) {
          const int src_pos = (*rep_in_cand)[static_cast<size_t>(pos)];
          rep_in_base[static_cast<size_t>(pos)] = cand_in_base[static_cast<size_t>(src_pos)];
          sched_model::Insn insn = cand_seq[static_cast<size_t>(src_pos)];
          insn.luid = pos;
          rep_seq.push_back(std::move(insn));
        }
        auto accept_rep = [&](std::vector<int>&& next_in_base,
                              std::vector<sched_model::Insn>&& next_seq) -> bool {
          if (sched_model::HasInvertedPureReaderRegDeadInBody(next_seq, bounds.prologue_end,
                                                              bounds.epilogue_begin, mm,
                                                              allow_guided_call_arg_copy_reload)) {
            return false;
          }
          if (b == 0 && sched_model::FindInterleavedPrologueSaveBodyIndices(base_region.sched_block,
                                                                            bounds, b, mm)
                            .empty()) {
            const sched_model::PostReloadBodyBounds nb =
                sched_model::FindPostReloadBodyBounds(next_seq, b);
            if (!sched_model::FindInterleavedPrologueSaveBodyIndices(next_seq, nb, b, mm).empty()) {
              return false;
            }
          }
          cand_in_base = std::move(next_in_base);
          cand_seq = std::move(next_seq);
          return true;
        };
        sched_model::ParsedSchedRegion rep_reg = base_region;
        rep_reg.sched_block = rep_seq;
        if (BlockReplaysSched2Target(rep_reg, target_region, facts_s2, mm, live_at_end_s2) &&
            accept_rep(std::move(rep_in_base), std::move(rep_seq))) {
          repaired_ok = true;
          break;
        }
        std::vector<int> rep_pref_in_target(static_cast<size_t>(n));
        for (int pos = 0; pos < n; ++pos) {
          rep_pref_in_target[static_cast<size_t>(pos)] =
              base_to_target[static_cast<size_t>(rep_in_base[static_cast<size_t>(pos)])];
        }
        const std::optional<std::vector<int>> reinv_in_target = sched_model::InvertBlockOrder(
            target_region.sched_block, facts_s2, mm, sched_model::Phase::kSched2, live_at_end_s2,
            rep_pref_in_target, reload_adjacent);
        if (reinv_in_target.has_value() && static_cast<int>(reinv_in_target->size()) == n) {
          std::vector<int> reinv_in_base(static_cast<size_t>(n));
          std::vector<sched_model::Insn> reinv_seq;
          reinv_seq.reserve(static_cast<size_t>(n));
          for (int pos = 0; pos < n; ++pos) {
            const int bi =
                target_to_base[static_cast<size_t>((*reinv_in_target)[static_cast<size_t>(pos)])];
            reinv_in_base[static_cast<size_t>(pos)] = bi;
            sched_model::Insn insn = base_region.sched_block[static_cast<size_t>(bi)];
            insn.luid = pos;
            reinv_seq.push_back(std::move(insn));
          }
          if (accept_rep(std::move(reinv_in_base), std::move(reinv_seq))) {
            repaired_ok = true;
            break;
          }
        }
      }
    }
    if (!repaired_ok) {
      return std::nullopt;
    }
  }
  if (check_safety) {
    const absl::btree_set<int> cand_excl =
        sched_model::FindInterleavedPrologueSaveBodyIndices(cand_seq, bounds, b, mm);
    if (!sched_model::PreservesSched2OrderSafety(
            base_region.sched_block, cand_in_base, bounds.prologue_end, bounds.epilogue_begin,
            live_at_end_s2, facts_s2, mm, /*allow_pure_reader_reg_dead_transfer=*/false,
            stack_bounds, cand_excl)) {
      return std::nullopt;
    }
  }
  return cand_in_base;
}

std::vector<int> BuildHoistBlock0EntryArgPrefInBase(
    const sched_model::ParsedSchedRegion& base_region,
    const sched_model::PostReloadBodyBounds& bounds, const absl::btree_set<int>& excluded_prologue,
    const std::vector<int>& displaced_rel) {
  const int n = static_cast<int>(base_region.sched_block.size());
  const int prologue_end = bounds.prologue_end;
  const int epilogue_begin = bounds.epilogue_begin;
  absl::btree_set<int> displaced_set;
  for (int rel : displaced_rel) displaced_set.insert(prologue_end + rel);
  int insert_pos = prologue_end;
  while (insert_pos < epilogue_begin &&
         (excluded_prologue.contains(insert_pos - prologue_end) ||
          sched_model::detail::IsBlock0PinnedParamCopy(
              base_region.sched_block[static_cast<size_t>(insert_pos)]))) {
    ++insert_pos;
  }
  std::vector<int> pref;
  pref.reserve(static_cast<size_t>(n));
  for (int i = 0; i < insert_pos; ++i) {
    if (!displaced_set.contains(i)) pref.push_back(i);
  }
  for (int rel : displaced_rel) pref.push_back(prologue_end + rel);
  for (int i = insert_pos; i < n; ++i) {
    if (!displaced_set.contains(i)) pref.push_back(i);
  }
  return pref;
}

// Pure `Phase::kSched2` pre-pass on `alt = 0`: repairs any `sched2`-inverted
// pure-reader `REG_DEAD` (`flow.c:2504-2529`) and hoists displaced block-0
// `assign_parms` entry-arg copies that would invert allocator priority.
void FixInvertedRegDeadAndB0ArgsPureSched2(RtlBasicBlock* out_blk, const RtlBasicBlock& target_blk,
                                           size_t b, const sched_model::MachineModel& mm,
                                           const sched_model::RegFacts& facts_s2,
                                           const sched_model::PostReloadStackBounds& stack_bounds,
                                           const RtlControlFlowGraph& live_cfg,
                                           const PostReloadFrameSlotClassification& frame_slots,
                                           bool allow_guided_call_arg_copy_reload = false) {
  auto load_regions = [&](sched_model::ParsedSchedRegion* base_region,
                          sched_model::ParsedSchedRegion* target_region,
                          sched_model::PostReloadBodyBounds* bounds,
                          absl::btree_set<int>* live_at_end_s2, std::vector<int>* base_to_target,
                          std::vector<int>* target_to_base,
                          std::vector<sched_model::AdjacentPair>* reload_adjacent) -> bool {
    *base_region = sched_model::ParseBlockForSchedModel(*out_blk, b, sched_model::Phase::kSched2);
    *target_region =
        sched_model::ParseBlockForSchedModel(target_blk, b, sched_model::Phase::kSched2);
    if (!base_region->valid || !target_region->valid || base_region->has_mid_block_loop_barrier ||
        target_region->has_mid_block_loop_barrier || base_region->sched_block.size() <= 2) {
      return false;
    }
    *bounds = sched_model::FindPostReloadBodyBounds(base_region->sched_block, b);
    if (bounds->epilogue_begin - bounds->prologue_end <= 1) return false;
    live_at_end_s2->clear();
    for (int succ : out_blk->successors) {
      if (const auto it = live_cfg.sideband.basic_block_live_at_start.find(succ);
          it != live_cfg.sideband.basic_block_live_at_start.end()) {
        live_at_end_s2->insert(it->second.begin(), it->second.end());
      }
    }
    return BuildBlockBijectionAndReloadAdjacent(*base_region, *target_region, mm, stack_bounds,
                                                base_to_target, target_to_base, reload_adjacent);
  };

  sched_model::ParsedSchedRegion base_region, target_region;
  sched_model::PostReloadBodyBounds bounds;
  absl::btree_set<int> live_at_end_s2;
  std::vector<int> base_to_target, target_to_base;
  std::vector<sched_model::AdjacentPair> reload_adjacent;
  if (!load_regions(&base_region, &target_region, &bounds, &live_at_end_s2, &base_to_target,
                    &target_to_base, &reload_adjacent)) {
    return;
  }

  if (sched_model::HasInvertedPureReaderRegDeadInBody(base_region.sched_block, bounds.prologue_end,
                                                      bounds.epilogue_begin, mm,
                                                      allow_guided_call_arg_copy_reload)) {
    bool repaired_dead = false;
    const sched_model::PostReloadBodyBounds target_bounds =
        sched_model::FindPostReloadBodyBounds(target_region.sched_block, b);
    auto try_seed_in_base = [&](const std::vector<int>& seed, bool check_against_target) -> bool {
      for (bool use_adj : {true, false}) {
        const absl::Span<const sched_model::AdjacentPair> adj =
            use_adj ? absl::MakeConstSpan(reload_adjacent)
                    : absl::Span<const sched_model::AdjacentPair>{};
        const std::optional<std::vector<int>> cand = TryInvertWithPrefInBase(
            base_region, target_region, bounds, b, mm, facts_s2, stack_bounds, live_at_end_s2,
            base_to_target, target_to_base, seed, adj, /*check_safety=*/!check_against_target,
            /*require_clean_dead=*/true, /*repair_inverted_reg_dead=*/false,
            allow_guided_call_arg_copy_reload);
        if (!cand.has_value()) continue;
        if (check_against_target) {
          const int n = static_cast<int>(cand->size());
          std::vector<int> cand_in_target(static_cast<size_t>(n));
          std::vector<sched_model::Insn> cand_seq;
          cand_seq.reserve(static_cast<size_t>(n));
          for (int pos = 0; pos < n; ++pos) {
            const int bi = (*cand)[static_cast<size_t>(pos)];
            cand_in_target[static_cast<size_t>(pos)] = base_to_target[static_cast<size_t>(bi)];
            sched_model::Insn insn = base_region.sched_block[static_cast<size_t>(bi)];
            insn.luid = pos;
            cand_seq.push_back(std::move(insn));
          }
          const sched_model::PostReloadBodyBounds cand_bounds =
              sched_model::FindPostReloadBodyBounds(cand_seq, b);
          const absl::btree_set<int> cand_excl =
              sched_model::FindInterleavedPrologueSaveBodyIndices(cand_seq, cand_bounds, b, mm);
          if (!sched_model::PreservesSched2OrderSafety(
                  target_region.sched_block, cand_in_target, target_bounds.prologue_end,
                  target_bounds.epilogue_begin, live_at_end_s2, facts_s2, mm,
                  /*allow_pure_reader_reg_dead_transfer=*/false, stack_bounds, cand_excl)) {
            continue;
          }
        }
        ApplyReorderedSchedRegion(out_blk, base_region, *cand);
        repaired_dead = true;
        return true;
      }
      return false;
    };
    const std::initializer_list<sched_model::InvertedRegDeadSeedMode> modes = {
        sched_model::InvertedRegDeadSeedMode::kHoistEarliest,
        sched_model::InvertedRegDeadSeedMode::kPullBeforeDead,
        sched_model::InvertedRegDeadSeedMode::kDeferAfterReaders,
        sched_model::InvertedRegDeadSeedMode::kDeferAfterReadersPullEquiv};
    const absl::btree_set<int> base_excluded_prol =
        sched_model::FindInterleavedPrologueSaveBodyIndices(base_region.sched_block, bounds, b, mm);
    const absl::btree_set<int> target_excluded_prol =
        sched_model::FindInterleavedPrologueSaveBodyIndices(target_region.sched_block,
                                                            target_bounds, b, mm);
    for (bool check_against_target : {false, true}) {
      for (const sched_model::InvertedRegDeadSeedMode mode : modes) {
        const std::optional<std::vector<int>> seed =
            sched_model::BuildInvertedRegDeadSeedOrderInBase(
                base_region.sched_block, bounds.prologue_end, bounds.epilogue_begin, facts_s2, mm,
                mode, base_excluded_prol, allow_guided_call_arg_copy_reload);
        if (seed.has_value() && try_seed_in_base(*seed, check_against_target)) break;
      }
      if (repaired_dead) break;
      // When unscheduling already hoisted block-0 prologue saves ahead of entry
      // body loads, `base_region`-seeded preference orders can reject Phase 1
      // fast-check and drop the un-inversion; retry seeded directly from
      // `target_region` so `TryInvertWithPrefInBase` re-hoists the prologue
      // after un-inverting `(REG_DEAD r)`.
      for (const sched_model::InvertedRegDeadSeedMode mode : modes) {
        const std::optional<std::vector<int>> tseed =
            sched_model::BuildInvertedRegDeadSeedOrderInBase(
                target_region.sched_block, target_bounds.prologue_end, target_bounds.epilogue_begin,
                facts_s2, mm, mode, target_excluded_prol, allow_guided_call_arg_copy_reload);
        if (!tseed.has_value() || tseed->size() != target_to_base.size()) continue;
        std::vector<int> seed_in_base(tseed->size());
        for (size_t p = 0; p < tseed->size(); ++p) {
          seed_in_base[p] = target_to_base[static_cast<size_t>((*tseed)[p])];
        }
        if (try_seed_in_base(seed_in_base, check_against_target)) break;
      }
      if (repaired_dead) break;
    }
    if (repaired_dead && !load_regions(&base_region, &target_region, &bounds, &live_at_end_s2,
                                       &base_to_target, &target_to_base, &reload_adjacent)) {
      return;
    }
  }

  if (b == 0) {
    const absl::btree_set<int> excl =
        sched_model::FindInterleavedPrologueSaveBodyIndices(base_region.sched_block, bounds, b, mm);
    const int body_len = bounds.epilogue_begin - bounds.prologue_end;
    std::vector<sched_model::Insn> body(base_region.sched_block.begin() + bounds.prologue_end,
                                        base_region.sched_block.begin() + bounds.epilogue_begin);
    for (int i = 0; i < body_len; ++i) body[static_cast<size_t>(i)].luid = i;
    const std::vector<int> displaced =
        CollectDisplacedBlock0EntryArgCopies(body, excl, mm, stack_bounds, frame_slots);
    bool prefer_hoist_b0_arg = false;
    for (int rel : displaced) {
      const RtlExpr& pat = body[static_cast<size_t>(rel)].pn.pattern;
      if (pat.IsSet() && pat.children.size() == 2 &&
          ((pat.SetDest().IsHardReg() && pat.SetDest().flags.integrated) ||
           pat.SetDest().op == RtlOp::kMem)) {
        prefer_hoist_b0_arg = true;
        break;
      }
      if (pat.IsSet() && pat.children.size() == 2 && pat.SetDest().IsHardReg()) {
        const int dr = pat.SetDest().RegNo();
        const bool dr_live_out = live_at_end_s2.contains(dr);
        const bool dr_fp = (dr >= kMipsFirstFpr && dr <= kMipsLastFpr);
        for (int prev = 0; prev < rel; ++prev) {
          if (excl.contains(prev)) continue;
          const RtlExpr& pp = body[static_cast<size_t>(prev)].pn.pattern;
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
            // Mirrors `function.c:assign_parms` + `sched.c:3191-3215` +
            // `mips.md:movsf_internal1`/`movdf_internal1` (`type = xfer`):
            // a live-out cross-bank FPR copy from an incoming GPR arg reg
            // (`mtc1 $a*, $f*`) precedes non-arg-copy body insns before
            // `sched2` (`sched1` skips it before `NOTE_INSN_FUNCTION_BEG`),
            // while `sched2` defers it behind lower-hazard GPR ALU ops.
            const bool cross_bank_live_out_arg_copy =
                dr_fp && dr_live_out && pat.SetSrc().IsHardReg() &&
                pat.SetSrc().RegNo() < kMipsFirstFpr && !prev_is_arg_copy;
            if ((pr_fp == dr_fp && pr < dr &&
                 (dr_live_out ? live_at_end_s2.contains(pr) : prev_is_arg_copy)) ||
                cross_bank_live_out_arg_copy) {
              prefer_hoist_b0_arg = true;
              break;
            }
          }
        }
        if (prefer_hoist_b0_arg) break;
      }
    }
    if (prefer_hoist_b0_arg) {
      const bool base_clean = !sched_model::HasInvertedPureReaderRegDeadInBody(
          base_region.sched_block, bounds.prologue_end, bounds.epilogue_begin, mm,
          allow_guided_call_arg_copy_reload);
      const std::vector<int> pref =
          BuildHoistBlock0EntryArgPrefInBase(base_region, bounds, excl, displaced);
      auto try_direct_pref = [&](const std::vector<int>& cand_pref) -> bool {
        const int n = static_cast<int>(base_region.sched_block.size());
        if (static_cast<int>(cand_pref.size()) != n) return false;
        std::vector<sched_model::Insn> pref_seq;
        pref_seq.reserve(static_cast<size_t>(n));
        for (int pos = 0; pos < n; ++pos) {
          sched_model::Insn insn =
              base_region.sched_block[static_cast<size_t>(cand_pref[static_cast<size_t>(pos)])];
          insn.luid = pos;
          pref_seq.push_back(std::move(insn));
        }
        const sched_model::PostReloadBodyBounds pref_bounds =
            sched_model::FindPostReloadBodyBounds(pref_seq, b);
        const absl::btree_set<int> pref_excl =
            sched_model::FindInterleavedPrologueSaveBodyIndices(pref_seq, pref_bounds, b, mm);
        sched_model::ParsedSchedRegion pref_reg = base_region;
        pref_reg.sched_block = pref_seq;
        if ((!base_clean || !sched_model::HasInvertedPureReaderRegDeadInBody(
                                pref_seq, pref_bounds.prologue_end, pref_bounds.epilogue_begin, mm,
                                allow_guided_call_arg_copy_reload)) &&
            sched_model::PreservesSched2OrderSafety(
                base_region.sched_block, cand_pref, bounds.prologue_end, bounds.epilogue_begin,
                live_at_end_s2, facts_s2, mm, /*allow_pure_reader_reg_dead_transfer=*/false,
                stack_bounds, pref_excl) &&
            BlockReplaysSched2Target(pref_reg, target_region, facts_s2, mm, live_at_end_s2)) {
          ApplyReorderedSchedRegion(out_blk, base_region, cand_pref);
          return true;
        }
        return false;
      };
      if (!try_direct_pref(pref)) {
        bool hoisted_any = false;
        if (const std::optional<std::vector<int>> cand = TryInvertWithPrefInBase(
                base_region, target_region, bounds, b, mm, facts_s2, stack_bounds, live_at_end_s2,
                base_to_target, target_to_base, pref, reload_adjacent, /*check_safety=*/true,
                /*require_no_inverted_reg_dead=*/base_clean, /*repair_inverted_reg_dead=*/false,
                allow_guided_call_arg_copy_reload);
            cand.has_value()) {
          for (int rel : displaced) {
            const int orig_idx = bounds.prologue_end + rel;
            const auto it = std::find(cand->begin(), cand->end(), orig_idx);
            if (it != cand->end() && (it - cand->begin()) < orig_idx) {
              hoisted_any = true;
              break;
            }
          }
          if (hoisted_any) {
            ApplyReorderedSchedRegion(out_blk, base_region, *cand);
          }
        }
        if (!hoisted_any && displaced.size() > 1) {
          for (int rel : displaced) {
            const std::vector<int> single_pref =
                BuildHoistBlock0EntryArgPrefInBase(base_region, bounds, excl, {rel});
            if (try_direct_pref(single_pref)) break;
          }
        }
      }
    }
  }
}

// Mirrors `local-alloc.c:540-603, 990-1055` (`update_equiv_regs` /
// `validate_equiv_mem`): when a single-def non-`REG_EQUIV` plain `MEM` load `L`
// (non-stack, non-`/u`, non-volatile) dies in-block at `D` with `(REG_DEAD r)`
// and has NO aliasing store or `CALL_INSN` in `(L, D)` (so Stage 5 would
// spuriously attach `(REG_EQUIV mem)`), while a later aliasing store `S > D`
// exists in the same block, relocate `S` ahead of `D` (or sink `D` past `S`)
// strictly gated on `ReplaysSched2Target` and `PreservesSched2OrderSafety(...,
// allow_moved_store_load_equiv_invalidation = true)`.
void RestoreInvalidatedLoadMemEquivStoresIfVerified(
    RtlBasicBlock* out_blk, const RtlBasicBlock& target_blk, size_t b,
    const sched_model::MachineModel& mm, const sched_model::RegFacts& facts_s2,
    const sched_model::PostReloadStackBounds& stack_bounds, const RtlControlFlowGraph& live_cfg) {
  PostReloadSched2BlockVerifier v;
  if (!v.Init(*out_blk, target_blk, b, mm, facts_s2, stack_bounds, live_cfg, 3, 2)) return;
  const int n = v.n;
  const int prologue_end = v.bounds.prologue_end;
  const int epilogue_begin = v.bounds.epilogue_begin;

  std::vector<int> cur_in_base(static_cast<size_t>(n));
  std::iota(cur_in_base.begin(), cur_in_base.end(), 0);
  std::vector<sched_model::Insn> cur_seq = v.base_region.sched_block;
  bool changed = false;

  auto try_order = [&](const std::vector<int>& cand_in_cur) -> bool {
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
    const absl::btree_set<int> cand_excl = v.FindExcludedPrologue(cand_seq);
    if (!sched_model::PreservesSched2OrderSafety(
            v.base_region.sched_block, cand_in_base, prologue_end, epilogue_begin, v.live_at_end_s2,
            facts_s2, mm, /*allow_pure_reader_reg_dead_transfer=*/false, stack_bounds, cand_excl,
            /*allow_moved_store_load_equiv_invalidation=*/true) ||
        !v.ReplaysSched2Target(cand_seq)) {
      return false;
    }
    cur_in_base = std::move(cand_in_base);
    cur_seq = std::move(cand_seq);
    changed = true;
    return true;
  };

  for (int iter = 0; iter < 4; ++iter) {
    bool iter_progress = false;
    std::vector<sched_model::detail::InsnRegReadDefDeaths> insn_info(static_cast<size_t>(n));
    for (int k = prologue_end; k < epilogue_begin; ++k) {
      insn_info[static_cast<size_t>(k)] =
          sched_model::detail::CollectInsnRegReadDefDeaths(cur_seq[static_cast<size_t>(k)], mm);
    }
    for (int ld = prologue_end; ld + 2 < epilogue_begin; ++ld) {
      const sched_model::Insn& l_insn = cur_seq[static_cast<size_t>(ld)];
      if (l_insn.kind != sched_model::Insn::Kind::kInsn || HasEquivOrEqualNote(l_insn.pn)) continue;
      const RtlExpr& pat = l_insn.pn.pattern;
      if (!pat.IsSet() || !pat.SetDest().IsHardReg() || pat.SetDest().flags.integrated ||
          pat.SetSrc().op != RtlOp::kMem || pat.SetSrc().flags.volatil ||
          pat.SetSrc().flags.unchanging) {
        continue;
      }
      if (sched_model::detail::TryParsePlainStackSlotMove(l_insn, stack_bounds.frame_pointer_needed)
              .has_value()) {
        continue;
      }
      const int dst_r = pat.SetDest().RegNo();
      if (dst_r < 2 || dst_r >= kMipsFirstPseudoRegister || v.live_at_end_s2.contains(dst_r)) {
        continue;
      }
      const int dst_nr = std::max(1, mm.HardRegNRegs(dst_r, pat.SetDest().mode));
      const RtlExpr& load_mem = pat.SetSrc();
      absl::btree_set<int> addr_regs;
      load_mem.Visit([&](const RtlExpr& e) {
        if (e.IsHardReg() && !e.IsArgPointerReg() && e.RegNo() >= 0 &&
            e.RegNo() < kMipsFirstPseudoRegister) {
          const int nr = std::max(1, mm.HardRegNRegs(e.RegNo(), e.mode));
          for (int w = 0; w < nr; ++w) addr_regs.insert(e.RegNo() + w);
        }
      });
      int death = -1;
      bool has_aliasing_in_span = false;
      bool addr_or_dst_modified = false;
      for (int k = ld + 1; k < epilogue_begin; ++k) {
        const sched_model::Insn& ki = cur_seq[static_cast<size_t>(k)];
        if (ki.kind == sched_model::Insn::Kind::kCall) {
          has_aliasing_in_span = true;
          break;
        }
        const auto& kinfo = insn_info[static_cast<size_t>(k)];
        for (int ar : addr_regs) {
          if (kinfo.defs.contains(ar)) {
            addr_or_dst_modified = true;
            break;
          }
        }
        if (addr_or_dst_modified) break;
        bool reads_dst = false;
        bool defs_dst = false;
        bool kills_dst = false;
        for (int w = 0; w < dst_nr; ++w) {
          if (kinfo.reads.contains(dst_r + w)) reads_dst = true;
          if (kinfo.defs.contains(dst_r + w)) defs_dst = true;
          if (kinfo.deaths.contains(dst_r + w)) kills_dst = true;
        }
        if (defs_dst && !reads_dst && !kills_dst) {
          addr_or_dst_modified = true;
          break;
        }
        if (ki.pn.pattern.IsSet() && ki.pn.pattern.SetDest().op == RtlOp::kMem &&
            sched_model::TrueDependence(ki.pn.pattern.SetDest(), load_mem, facts_s2,
                                        sched_model::Phase::kSched2)) {
          has_aliasing_in_span = true;
          break;
        }
        if (kills_dst || (reads_dst && defs_dst)) {
          death = k;
          break;
        }
      }
      if (death <= ld || has_aliasing_in_span || addr_or_dst_modified) continue;
      for (int st = death + 1; st < epilogue_begin; ++st) {
        const sched_model::Insn& si = cur_seq[static_cast<size_t>(st)];
        if (si.kind == sched_model::Insn::Kind::kCall ||
            si.kind == sched_model::Insn::Kind::kJump) {
          break;
        }
        if (si.kind != sched_model::Insn::Kind::kInsn || !si.pn.pattern.IsSet() ||
            si.pn.pattern.SetDest().op != RtlOp::kMem ||
            sched_model::detail::TryParsePlainStackSlotMove(si, stack_bounds.frame_pointer_needed)
                .has_value()) {
          continue;
        }
        if (!sched_model::TrueDependence(si.pn.pattern.SetDest(), load_mem, facts_s2,
                                         sched_model::Phase::kSched2)) {
          continue;
        }
        std::vector<int> cand_hoist(static_cast<size_t>(n));
        std::iota(cand_hoist.begin(), cand_hoist.end(), 0);
        std::rotate(cand_hoist.begin() + death, cand_hoist.begin() + st,
                    cand_hoist.begin() + st + 1);
        if (try_order(cand_hoist)) {
          iter_progress = true;
          break;
        }
        std::vector<int> cand_sink(static_cast<size_t>(n));
        std::iota(cand_sink.begin(), cand_sink.end(), 0);
        std::rotate(cand_sink.begin() + death, cand_sink.begin() + death + 1,
                    cand_sink.begin() + st + 1);
        if (try_order(cand_sink)) {
          iter_progress = true;
          break;
        }
      }
      if (iter_progress) break;
    }
    if (!iter_progress) break;
  }

  if (changed) {
    ApplyReorderedSchedRegion(out_blk, v.base_region, cur_in_base);
  }
}

// Mirrors `local-alloc.c:2158-2182` (`find_free_reg`) and `global.c:find_reg`:
// 1. If a local non-copy-tied single-word pseudo `q` allocated to call-used
//    hard reg `hr` has a strictly lower call-used same-bank reg `lo < hr`
//    completely unoccupied across `[2 * q.birth_seq, 2 * q.death_seq)`, move
//    `q.death_seq` past the next def of `lo` (or hoist that def before
//    `q.death_seq`) so `lo` blocks `find_free_reg` from choosing `lo`.
// 2. If a cross-block (`live_out`) non-copy-tied def `d` of call-used hard reg
//    `hr` sits after `k < d` carrying `(REG_DEAD lo)` for a strictly lower
//    call-used same-bank reg `lo < hr` that is completely unused in every CFG
//    block where `hr` is live-in, hoist `d` before `k`.
void RestoreMissingLowerHardRegBarriersIfVerified(
    RtlBasicBlock* out_blk, const RtlBasicBlock& target_blk, size_t b,
    const sched_model::MachineModel& mm, const sched_model::RegFacts& facts_s2,
    const sched_model::PostReloadStackBounds& stack_bounds, const RtlControlFlowGraph& live_cfg,
    const OtherBlockTouchSummary* precomputed_other_blocks = nullptr) {
  PostReloadSched2BlockVerifier v;
  if (!v.Init(*out_blk, target_blk, b, mm, facts_s2, stack_bounds, live_cfg, 3, 2)) return;
  const int n = v.n;
  const int prologue_end = v.bounds.prologue_end;
  const int epilogue_begin = v.bounds.epilogue_begin;

  absl::btree_set<int> copy_tied_regs;
  for (const auto& [ra, rb] : stack_bounds.cfg_copy_pairs) {
    copy_tied_regs.insert(ra);
    copy_tied_regs.insert(rb);
  }
  for (int i = prologue_end; i < epilogue_begin; ++i) {
    const RtlExpr& p = v.base_region.sched_block[static_cast<size_t>(i)].pn.pattern;
    if (p.IsSet() && p.SetDest().IsHardReg() && p.SetSrc().IsHardReg()) {
      copy_tied_regs.insert(p.SetDest().RegNo());
      copy_tied_regs.insert(p.SetSrc().RegNo());
    }
  }

  std::vector<int> cur_in_base(static_cast<size_t>(n));
  std::iota(cur_in_base.begin(), cur_in_base.end(), 0);
  std::vector<sched_model::Insn> cur_seq = v.base_region.sched_block;
  bool changed = false;

  auto try_order = [&](const std::vector<int>& cand_in_cur) -> bool {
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
    const absl::btree_set<int> cand_excl = v.FindExcludedPrologue(cand_seq);
    if (!v.IsOrderSafe(cand_in_base, cand_excl) || !v.ReplaysSched2Target(cand_seq)) {
      return false;
    }
    cur_in_base = std::move(cand_in_base);
    cur_seq = std::move(cand_seq);
    changed = true;
    return true;
  };

  // Part A: local-alloc missing lower hard-reg barrier.
  uint64_t part_a_boundary_mask = 0;
  for (int r : v.live_at_end_s2) {
    if (r >= 0 && r < 64) part_a_boundary_mask |= (uint64_t{1} << r);
  }
  if (const auto lit = live_cfg.sideband.basic_block_live_at_start.find(static_cast<int>(b));
      lit != live_cfg.sideband.basic_block_live_at_start.end()) {
    for (int r : lit->second) {
      if (r >= 0 && r < 64) part_a_boundary_mask |= (uint64_t{1} << r);
    }
  }
  for (int round = 0; round < 4; ++round) {
    const absl::btree_set<int> cur_excl = v.FindExcludedPrologue(cur_seq);
    std::vector<LocalQtyEstimate> qtys;
    std::vector<uint64_t> base_busy;
    CollectLocalAllocQtyInfo(cur_seq, prologue_end, epilogue_begin, cur_excl, b, mm, stack_bounds,
                             v.live_at_end_s2, &qtys, &base_busy);
    std::vector<sched_model::detail::InsnRegReadDefDeaths> insn_info(static_cast<size_t>(n));
    uint64_t part_a_touched_mask = part_a_boundary_mask;
    for (uint64_t m : base_busy) part_a_touched_mask |= m;
    for (const LocalQtyEstimate& o : qtys) {
      if (o.hr >= 0 && o.hr < 64) part_a_touched_mask |= LocalAllocRegMask64(o.hr, o.nregs);
    }
    for (int k = prologue_end; k < epilogue_begin; ++k) {
      insn_info[static_cast<size_t>(k)] =
          sched_model::detail::CollectInsnRegReadDefDeaths(cur_seq[static_cast<size_t>(k)], mm);
      for (int r : insn_info[static_cast<size_t>(k)].reads) {
        if (r >= 0 && r < 64) part_a_touched_mask |= (uint64_t{1} << r);
      }
      for (int r : insn_info[static_cast<size_t>(k)].defs) {
        if (r >= 0 && r < 64) part_a_touched_mask |= (uint64_t{1} << r);
      }
      for (int r : insn_info[static_cast<size_t>(k)].deaths) {
        if (r >= 0 && r < 64) part_a_touched_mask |= (uint64_t{1} << r);
      }
    }
    bool made_progress = false;
    auto reg_span_all_call_used = [&](int base_r, int nregs) -> bool {
      if (base_r < 0 || base_r + nregs > 64) return false;
      for (int w = 0; w < nregs; ++w) {
        if (!mm.CallUsed(base_r + w)) return false;
      }
      return true;
    };
    auto set_intersects_span = [](const absl::btree_set<int>& regs, int base_r, int nregs) -> bool {
      for (int w = 0; w < nregs; ++w) {
        if (regs.contains(base_r + w)) return true;
      }
      return false;
    };
    for (const LocalQtyEstimate& q : qtys) {
      // Mirrors `local-alloc.c:2158-2182` (`find_free_reg` ascending scan),
      // `config/mips/mips.h:1203-1210, 1255-1258` (`CALL_USED_REGISTERS`,
      // `HARD_REGNO_NREGS`), and `config/mips/mips.c:3448-3453`
      // (`mips_hard_regno_mode_ok` even-FPR alignment when `!TARGET_FLOAT64`).
      const bool valid_gpr = !q.in_fp && q.nregs == 1 && q.hr >= 3 && q.hr <= 25;
      const bool valid_fpr =
          q.in_fp && q.hr > kMipsFirstFpr && q.hr <= 51 &&
          (mm.TargetFloat64() ? (q.nregs == 1)
                              : (((q.hr & 1) == 0) && (q.nregs == 1 || q.nregs == 2)));
      if (!q.is_pseudo || q.crosses_call || q.live_out || q.is_di_libcall ||
          (!valid_gpr && !valid_fpr) || !reg_span_all_call_used(q.hr, q.nregs) ||
          q.copy_sugg_cnt > 0 || q.birth_ci < 0 || q.death_ci <= q.birth_ci ||
          HasUntouchedLowerCallUsedReg(q.hr, q.nregs, q.in_fp, part_a_touched_mask, mm)) {
        continue;
      }
      // Mirrors `reload1.c:4757-4768` (`choose_reload_regs`): an un-noted stack-slot
      // load `(set hr (mem [sp/fp+off]))` is an input reload allocated from
      // `spill_regs`, not a `local-alloc.c:find_free_reg` pseudo quantity.
      if (const auto birth_slot = sched_model::detail::TryParsePlainStackSlotMove(
              cur_seq[static_cast<size_t>(q.birth_seq)], stack_bounds.frame_pointer_needed);
          birth_slot.has_value() && !birth_slot->is_store &&
          std::none_of(cur_seq[static_cast<size_t>(q.birth_seq)].pn.reg_notes.begin(),
                       cur_seq[static_cast<size_t>(q.birth_seq)].pn.reg_notes.end(),
                       [](const RtlRegNote& rn) { return rn.kind == RtlMachineMode::kRegEquiv; })) {
        continue;
      }
      uint64_t busy = 0;
      const int hi_half = std::min(static_cast<int>(base_busy.size()), 2 * q.death_ci);
      for (int h = 2 * q.birth_ci; h < hi_half; ++h) {
        busy |= base_busy[static_cast<size_t>(h)];
      }
      for (const LocalQtyEstimate& o : qtys) {
        if (&o == &q || o.hr < 0 || o.hr >= 64) continue;
        if (o.birth_ci < q.death_ci && q.birth_ci < o.death_ci) {
          busy |= LocalAllocRegMask64(o.hr, o.nregs);
        }
      }
      const int lo_begin = q.in_fp ? kMipsFirstFpr : 2;
      const int lo_step = q.in_fp ? (mm.TargetFloat64() ? 1 : 2) : 1;
      for (int lo = lo_begin; lo + q.nregs <= q.hr; lo += lo_step) {
        if (!reg_span_all_call_used(lo, q.nregs) ||
            (busy & LocalAllocRegMask64(lo, q.nregs)) != 0) {
          continue;
        }
        // Look for a nearby def of `lo` right after `q.death_seq`.
        int next_lo = -1;
        const int search_end = std::min(epilogue_begin, q.death_seq + 7);
        for (int k = q.death_seq + 1; k < search_end; ++k) {
          if (cur_seq[static_cast<size_t>(k)].kind == sched_model::Insn::Kind::kCall ||
              cur_seq[static_cast<size_t>(k)].kind == sched_model::Insn::Kind::kJump) {
            break;
          }
          if (cur_seq[static_cast<size_t>(k)].pn.pattern.op == RtlOp::kClobber) {
            continue;
          }
          if (set_intersects_span(insn_info[static_cast<size_t>(k)].defs, lo, q.nregs)) {
            next_lo = k;
            break;
          }
        }
        if (next_lo >= 0) {
          // Mirrors `reload1.c:6475-6493` (`emit_reload_insns`): keep an
          // immediately attached input reload load or output reload spill store
          // atomic with its host instruction when restoring the overlap barrier.
          int death_unit_end = q.death_seq + 1;
          if (death_unit_end < next_lo &&
              sched_model::IsAdjacentReloadContiguityPair(
                  cur_seq[static_cast<size_t>(q.death_seq)],
                  cur_seq[static_cast<size_t>(death_unit_end)], mm, stack_bounds)) {
            const auto next_slot = sched_model::detail::TryParsePlainStackSlotMove(
                cur_seq[static_cast<size_t>(death_unit_end)], stack_bounds.frame_pointer_needed);
            if (next_slot.has_value() && next_slot->is_store) {
              ++death_unit_end;
            }
          }
          int next_lo_begin = next_lo;
          if (next_lo_begin > q.death_seq + 1 &&
              sched_model::IsAdjacentReloadContiguityPair(
                  cur_seq[static_cast<size_t>(next_lo_begin - 1)],
                  cur_seq[static_cast<size_t>(next_lo)], mm, stack_bounds)) {
            const auto prev_slot = sched_model::detail::TryParsePlainStackSlotMove(
                cur_seq[static_cast<size_t>(next_lo_begin - 1)], stack_bounds.frame_pointer_needed);
            if (prev_slot.has_value() && !prev_slot->is_store) {
              --next_lo_begin;
            }
          }
          const bool next_lo_unused = std::any_of(
              cur_seq[static_cast<size_t>(next_lo)].pn.reg_notes.begin(),
              cur_seq[static_cast<size_t>(next_lo)].pn.reg_notes.end(), [&](const RtlRegNote& rn) {
                if (rn.kind != RtlMachineMode::kRegUnused || !rn.datum.IsHardReg()) return false;
                const int ur = rn.datum.RegNo();
                const int unw = std::max(1, mm.HardRegNRegs(ur, rn.datum.mode));
                return ur < lo + q.nregs && lo < ur + unw;
              });
          auto try_hoist_birth = [&]() -> bool {
            absl::btree_set<int> moved_next_lo;
            for (int idx = next_lo_begin; idx <= next_lo; ++idx) {
              moved_next_lo.insert(idx);
            }
            if (SplitsAdjacentReloadPairAtBoundary(cur_seq, q.birth_seq, prologue_end,
                                                   epilogue_begin, moved_next_lo, mm,
                                                   stack_bounds)) {
              return false;
            }
            // Hoisting `[next_lo_begin, next_lo]` ahead of `q.birth_seq` restores
            // both the overlap barrier and `local-alloc.c:1598-1623` birth-order
            // tie breaking while keeping any adjacent input reload atomic.
            std::vector<int> cand_hoist_birth(static_cast<size_t>(n));
            std::iota(cand_hoist_birth.begin(), cand_hoist_birth.end(), 0);
            std::rotate(cand_hoist_birth.begin() + q.birth_seq,
                        cand_hoist_birth.begin() + next_lo_begin,
                        cand_hoist_birth.begin() + next_lo + 1);
            return try_order(cand_hoist_birth);
          };
          auto try_sink_death = [&]() -> bool {
            std::vector<int> cand_sink(static_cast<size_t>(n));
            std::iota(cand_sink.begin(), cand_sink.end(), 0);
            std::rotate(cand_sink.begin() + q.death_seq, cand_sink.begin() + death_unit_end,
                        cand_sink.begin() + next_lo + 1);
            return try_order(cand_sink);
          };
          auto try_hoist_death = [&]() -> bool {
            std::vector<int> cand_hoist(static_cast<size_t>(n));
            std::iota(cand_hoist.begin(), cand_hoist.end(), 0);
            std::rotate(cand_hoist.begin() + q.death_seq, cand_hoist.begin() + next_lo_begin,
                        cand_hoist.begin() + next_lo + 1);
            return try_order(cand_hoist);
          };
          if ((!next_lo_unused && try_hoist_birth()) || try_sink_death() || try_hoist_death()) {
            made_progress = true;
            break;
          }
        }
        // Symmetric check: look for a nearby `(REG_DEAD lo)` right before
        // `q.birth_seq` with no intervening def/call/jump, and hoist `q.birth_seq`
        // before `prev_dead_lo` so `q` overlaps `lo`.
        int prev_dead_lo = -1;
        const int search_start = std::max(prologue_end, q.birth_seq - 6);
        for (int k = q.birth_seq - 1; k >= search_start; --k) {
          if (cur_seq[static_cast<size_t>(k)].kind == sched_model::Insn::Kind::kCall ||
              cur_seq[static_cast<size_t>(k)].kind == sched_model::Insn::Kind::kJump ||
              set_intersects_span(insn_info[static_cast<size_t>(k)].defs, lo, q.nregs)) {
            break;
          }
          if (set_intersects_span(insn_info[static_cast<size_t>(k)].deaths, lo, q.nregs)) {
            prev_dead_lo = k;
            break;
          }
        }
        if (prev_dead_lo >= 0) {
          int birth_unit_begin = q.birth_seq;
          if (birth_unit_begin > prev_dead_lo + 1 &&
              sched_model::IsAdjacentReloadContiguityPair(
                  cur_seq[static_cast<size_t>(birth_unit_begin - 1)],
                  cur_seq[static_cast<size_t>(q.birth_seq)], mm, stack_bounds)) {
            const auto prev_slot = sched_model::detail::TryParsePlainStackSlotMove(
                cur_seq[static_cast<size_t>(birth_unit_begin - 1)],
                stack_bounds.frame_pointer_needed);
            if (prev_slot.has_value() && !prev_slot->is_store) {
              --birth_unit_begin;
            }
          }
          absl::btree_set<int> moved_birth_unit;
          for (int idx = birth_unit_begin; idx <= q.birth_seq; ++idx) {
            moved_birth_unit.insert(idx);
          }
          if (!SplitsAdjacentReloadPairAtBoundary(cur_seq, prev_dead_lo, prologue_end,
                                                  epilogue_begin, moved_birth_unit, mm,
                                                  stack_bounds)) {
            std::vector<int> cand_hoist_q(static_cast<size_t>(n));
            std::iota(cand_hoist_q.begin(), cand_hoist_q.end(), 0);
            std::rotate(cand_hoist_q.begin() + prev_dead_lo,
                        cand_hoist_q.begin() + birth_unit_begin,
                        cand_hoist_q.begin() + q.birth_seq + 1);
            if (try_order(cand_hoist_q)) {
              made_progress = true;
              break;
            }
          }
        }
      }
      if (made_progress) break;
    }
    if (!made_progress) break;
  }

  // Part B: cross-block (`live_out`) missing lower hard-reg barrier.
  OtherBlockTouchSummary owned_other_blocks;
  const OtherBlockTouchSummary* other_blocks =
      (precomputed_other_blocks != nullptr &&
       precomputed_other_blocks->touched_mask.size() == live_cfg.rpo_blocks.size())
          ? precomputed_other_blocks
          : nullptr;
  auto ensure_other_blocks_parsed = [&]() {
    if (other_blocks != nullptr) return;
    owned_other_blocks = ComputeOtherBlockTouchSummary(live_cfg, mm);
    other_blocks = &owned_other_blocks;
  };
  const auto live_in_b_it = live_cfg.sideband.basic_block_live_at_start.find(static_cast<int>(b));
  auto is_live_in_b = [&](int r) {
    return live_in_b_it != live_cfg.sideband.basic_block_live_at_start.end() &&
           live_in_b_it->second.contains(r);
  };
  for (int round = 0; round < 4; ++round) {
    std::vector<sched_model::detail::InsnRegReadDefDeaths> insn_info(static_cast<size_t>(n));
    uint64_t block_touched_mask = 0;
    for (int k = prologue_end; k < epilogue_begin; ++k) {
      insn_info[static_cast<size_t>(k)] =
          sched_model::detail::CollectInsnRegReadDefDeaths(cur_seq[static_cast<size_t>(k)], mm);
      for (int r : insn_info[static_cast<size_t>(k)].reads) {
        if (r >= 0 && r < 64) block_touched_mask |= (uint64_t{1} << r);
      }
      for (int r : insn_info[static_cast<size_t>(k)].defs) {
        if (r >= 0 && r < 64) block_touched_mask |= (uint64_t{1} << r);
      }
    }
    bool made_progress = false;
    for (int d = prologue_end + 1; d < epilogue_begin; ++d) {
      const sched_model::Insn& di = cur_seq[static_cast<size_t>(d)];
      if (di.kind != sched_model::Insn::Kind::kInsn || !di.pn.pattern.IsSet() ||
          !di.pn.pattern.SetDest().IsHardReg() || di.pn.pattern.SetDest().flags.integrated ||
          di.pn.pattern.SetSrc().IsHardReg()) {
        continue;
      }
      const int hr = di.pn.pattern.SetDest().RegNo();
      if (hr < 3 || hr > 25 || !mm.CallUsed(hr) ||
          mm.HardRegNRegs(hr, di.pn.pattern.SetDest().mode) != 1 ||
          !v.live_at_end_s2.contains(hr) || insn_info[static_cast<size_t>(d)].reads.contains(hr)) {
        continue;
      }
      // If `hr` is already live at `d` (either live-in to block `b` without an
      // intervening death or defined earlier in `[prologue_end, d)`), `hr`
      // already overlaps earlier instructions; hoisting `d` adds no barrier.
      bool hr_live_before_d = is_live_in_b(hr);
      for (int k = prologue_end; k < d; ++k) {
        if (cur_seq[static_cast<size_t>(k)].kind == sched_model::Insn::Kind::kCall ||
            insn_info[static_cast<size_t>(k)].deaths.contains(hr)) {
          hr_live_before_d = false;
        }
        if (insn_info[static_cast<size_t>(k)].defs.contains(hr)) {
          hr_live_before_d = true;
        }
      }
      if (hr_live_before_d) continue;
      bool touched_after = false;
      for (int k = d + 1; k < epilogue_begin; ++k) {
        if (cur_seq[static_cast<size_t>(k)].kind == sched_model::Insn::Kind::kCall ||
            insn_info[static_cast<size_t>(k)].reads.contains(hr) ||
            insn_info[static_cast<size_t>(k)].defs.contains(hr)) {
          touched_after = true;
          break;
        }
      }
      if (touched_after) continue;
      // Mirrors `global.c:find_reg`: if any lower call-used register `r2 < hr`
      // is completely unreferenced in block `b` and in every other block where
      // `hr` is live-in, hoisting `d` inside `b` cannot make `r2` interfere.
      ensure_other_blocks_parsed();
      auto reg_interferes_elsewhere = [&](int r) {
        for (size_t ob = 0; ob < live_cfg.rpo_blocks.size(); ++ob) {
          if (ob == b) continue;
          const auto it = live_cfg.sideband.basic_block_live_at_start.find(static_cast<int>(ob));
          if (it == live_cfg.sideband.basic_block_live_at_start.end() || !it->second.contains(hr)) {
            continue;
          }
          if (it->second.contains(r) || other_blocks->has_call_or_invalid[ob] != 0 ||
              ((other_blocks->touched_mask[ob] >> r) & uint64_t{1}) != 0) {
            return true;
          }
        }
        return false;
      };
      bool has_unblockable_lower_reg = false;
      for (int r2 = 2; r2 < hr; ++r2) {
        if (!mm.CallUsed(r2) || v.live_at_end_s2.contains(r2) || is_live_in_b(r2) ||
            ((block_touched_mask >> r2) & uint64_t{1}) != 0 || reg_interferes_elsewhere(r2)) {
          continue;
        }
        has_unblockable_lower_reg = true;
        break;
      }
      if (has_unblockable_lower_reg) continue;
      for (int lo = 2; lo < hr; ++lo) {
        if (!mm.CallUsed(lo) || v.live_at_end_s2.contains(lo)) continue;
        // Find the most recent `(REG_DEAD lo)` before `d` with no intervening def of `lo`.
        int dead_k = -1;
        for (int k = d - 1; k >= prologue_end; --k) {
          if (cur_seq[static_cast<size_t>(k)].kind == sched_model::Insn::Kind::kCall ||
              insn_info[static_cast<size_t>(k)].defs.contains(lo)) {
            break;
          }
          if (insn_info[static_cast<size_t>(k)].deaths.contains(lo)) {
            dead_k = k;
            break;
          }
        }
        if (dead_k < 0) continue;
        if (reg_interferes_elsewhere(lo)) continue;
        std::vector<int> cand_hoist(static_cast<size_t>(n));
        std::iota(cand_hoist.begin(), cand_hoist.end(), 0);
        std::rotate(cand_hoist.begin() + dead_k, cand_hoist.begin() + d,
                    cand_hoist.begin() + d + 1);
        if (try_order(cand_hoist)) {
          made_progress = true;
          break;
        }
      }
      if (made_progress) break;
    }
    if (!made_progress) break;
  }

  if (changed) {
    ApplyReorderedSchedRegion(out_blk, v.base_region, cur_in_base);
  }
}

// Mirrors `config/mips/mips.md:72-80, 3208-3221` (`define_split` of `SImode`
// `large_int`), `config/mips/mips.c:416-436`, and `sched.c:1318-1356,
// 1438-1498, 1681-1708, 3658-3940`: in entry block `b == 0`, when `r` has no
// downstream consumer in `B0` (`INSN_PRIORITY == 1` in `sched1`), reverse list
// scheduling in `sched1` selects `memory`-unit loads (`PotentialHazard > 0` on
// `-mips1`) near the block tail so `lui r; ori r` are adjacent ahead of an
// incoming stack load `def(cs)`. In post-reload `sched2`, the interleaved
// prologue store `sw cs` (`REG_DEP_ANTI` on `def(cs)`) can separate `lui r`
// and `ori r` into `lui r < sw cs < def(cs) < ori r`. Reunite `(lui r, ori r)`
// (preferring hoisting `ori r` immediately after `lui r` to preserve `r`'s live
// range and pre-reload `sched1` order, falling back to sinking `lui r` before
// `ori r`) strictly when `v.IsOrderSafe` and `v.ReplaysSched2Target` hold.
void SinkPrologueSeparatedLargeIntHighIfVerified(
    RtlBasicBlock* out_blk, const RtlBasicBlock& target_blk, size_t b,
    const sched_model::MachineModel& mm, const sched_model::RegFacts& facts_s2,
    const sched_model::PostReloadStackBounds& stack_bounds, const RtlControlFlowGraph& live_cfg) {
  if (b != 0) return;
  PostReloadSched2BlockVerifier v;
  if (!v.Init(*out_blk, target_blk, b, mm, facts_s2, stack_bounds, live_cfg, 3, 2)) return;
  const sched_model::PostReloadBodyBounds target_bounds =
      sched_model::FindPostReloadBodyBounds(v.target_region.sched_block, b);
  const absl::btree_set<int> target_excl = sched_model::FindInterleavedPrologueSaveBodyIndices(
      v.target_region.sched_block, target_bounds, b, mm);
  if (target_excl.empty()) return;

  const bool gp64 = mm.Target64Bit();
  const bool fp64 = mm.TargetFloat64();
  auto is_valid_large_int_gpr = [&](int r) -> bool {
    return (r >= 2 && r <= 25) || (r == kMipsFpRegno && !stack_bounds.frame_pointer_needed);
  };
  auto insn_touches_reg = [&](const sched_model::Insn& insn, int target_r) -> bool {
    bool touched = false;
    insn.pn.pattern.Visit([&](const RtlExpr& e) {
      if (touched || !e.IsHardReg() || e.IsArgPointerReg()) return;
      const int hr = e.RegNo();
      const int nw = std::max(1, MipsHardRegNregs(hr, e.mode, gp64, fp64));
      if (target_r >= hr && target_r < hr + nw) touched = true;
    });
    return touched;
  };
  auto is_large_int = [](int64_t val) -> bool {
    const uint32_t u32 = static_cast<uint32_t>(val);
    const bool fits_s16 = (val >= -32768 && val <= 32767);
    const bool fits_u16 = (val >= 0 && val <= 65535);
    const bool fits_lui = ((u32 & 0x0000ffffu) == 0u);
    return !fits_s16 && !fits_u16 && !fits_lui;
  };
  auto match_lui = [&](const sched_model::Insn& insn, int* out_r, uint32_t* out_hi) -> bool {
    if (insn.kind != sched_model::Insn::Kind::kInsn) return false;
    const RtlExpr& p = insn.pn.pattern;
    if (!p.IsSet() || !p.SetDest().IsHardReg() || p.SetDest().mode != RtlMachineMode::kSi ||
        p.SetSrc().op != RtlOp::kConstInt) {
      return false;
    }
    const int r = p.SetDest().RegNo();
    const uint32_t hi = static_cast<uint32_t>(p.SetSrc().int_val);
    if (!is_valid_large_int_gpr(r) || (hi & 0x0000ffffu) != 0u) return false;
    *out_r = r;
    *out_hi = hi;
    return true;
  };
  auto match_ori = [&](const sched_model::Insn& insn, int r, uint32_t hi,
                       uint32_t* out_lo) -> bool {
    if (insn.kind != sched_model::Insn::Kind::kInsn) return false;
    const RtlExpr& p = insn.pn.pattern;
    if (!p.IsSet() || !p.SetDest().IsHardReg() || p.SetDest().mode != RtlMachineMode::kSi ||
        p.SetDest().RegNo() != r || p.SetSrc().op != RtlOp::kIor ||
        p.SetSrc().mode != RtlMachineMode::kSi || p.SetSrc().children.size() != 2 ||
        !p.SetSrc().children[0].IsHardReg() || p.SetSrc().children[0].mode != RtlMachineMode::kSi ||
        p.SetSrc().children[0].RegNo() != r || p.SetSrc().children[1].op != RtlOp::kConstInt) {
      return false;
    }
    const uint32_t lo = static_cast<uint32_t>(p.SetSrc().children[1].int_val);
    const int64_t combined = static_cast<int32_t>(hi | lo);
    if ((lo & 0xffff0000u) != 0u || !is_large_int(combined)) return false;
    *out_lo = lo;
    return true;
  };

  // Identify `(r, hi, lo)` pairs in `.15.sched2` (`v.target_region`) that
  // have no downstream consumer in `B0` (`INSN_PRIORITY == 1` in `sched1`,
  // `sched.c:1438, 1488`) and genuinely bracket `sw cs` (`in target_excl`)
  // followed by a cycle-0-ready body def of `cs` (no RAW dependence on any
  // earlier non-prologue body def in `B0`).
  absl::btree_set<std::tuple<int, uint32_t, uint32_t>> eligible_pairs;
  const auto& t_seq = v.target_region.sched_block;
  absl::btree_set<int> prior_body_defs;
  for (int ti = target_bounds.prologue_end; ti < target_bounds.epilogue_begin; ++ti) {
    const int ti_rel = ti - target_bounds.prologue_end;
    const auto ti_info =
        sched_model::detail::CollectInsnRegReadDefDeaths(t_seq[static_cast<size_t>(ti)], mm);
    int r = -1;
    uint32_t hi = 0;
    if (!target_excl.contains(ti_rel) && match_lui(t_seq[static_cast<size_t>(ti)], &r, &hi)) {
      int tj = -1;
      uint32_t lo = 0;
      for (int tk = ti + 1; tk < target_bounds.epilogue_begin; ++tk) {
        if (t_seq[static_cast<size_t>(tk)].kind != sched_model::Insn::Kind::kInsn) break;
        if (!insn_touches_reg(t_seq[static_cast<size_t>(tk)], r)) continue;
        if (match_ori(t_seq[static_cast<size_t>(tk)], r, hi, &lo)) tj = tk;
        break;
      }
      bool touched_after_ori_in_b0 = false;
      if (tj > ti + 1) {
        for (size_t tk = static_cast<size_t>(tj) + 1; tk < t_seq.size(); ++tk) {
          if (insn_touches_reg(t_seq[tk], r)) {
            touched_after_ori_in_b0 = true;
            break;
          }
        }
      }
      if (tj > ti + 1 && !touched_after_ori_in_b0) {
        absl::btree_set<int> saved_regs_seen;
        absl::btree_set<int> running_body_defs = prior_body_defs;
        for (int df_r : ti_info.defs) running_body_defs.insert(df_r);
        bool saw_prologue_gated_def = false;
        for (int tk = ti + 1; tk < tj; ++tk) {
          const int rel = tk - target_bounds.prologue_end;
          const auto info =
              sched_model::detail::CollectInsnRegReadDefDeaths(t_seq[static_cast<size_t>(tk)], mm);
          if (target_excl.contains(rel)) {
            for (int rd : info.reads) {
              if (rd != kMipsSpRegno && rd != kMipsFpRegno) saved_regs_seen.insert(rd);
            }
          } else {
            const bool depends_on_prior_body_def =
                std::any_of(info.reads.begin(), info.reads.end(),
                            [&](int rd) { return running_body_defs.contains(rd); });
            if (!depends_on_prior_body_def) {
              for (int df_r : info.defs) {
                if (saved_regs_seen.contains(df_r)) {
                  saw_prologue_gated_def = true;
                  break;
                }
              }
            }
            for (int df_r : info.defs) running_body_defs.insert(df_r);
          }
          if (saw_prologue_gated_def) break;
        }
        if (saw_prologue_gated_def) {
          eligible_pairs.emplace(r, hi, lo);
        }
      }
    }
    if (!target_excl.contains(ti_rel)) {
      for (int df_r : ti_info.defs) prior_body_defs.insert(df_r);
    }
  }
  if (eligible_pairs.empty()) return;

  const int n = v.n;
  const int prologue_end = v.bounds.prologue_end;
  const int epilogue_begin = v.bounds.epilogue_begin;
  std::vector<int> cur_in_base(static_cast<size_t>(n));
  std::iota(cur_in_base.begin(), cur_in_base.end(), 0);
  std::vector<sched_model::Insn> cur_seq = v.base_region.sched_block;
  bool changed = false;

  for (int iter = 0; iter < n; ++iter) {
    bool made_progress = false;
    for (int i = prologue_end; i < epilogue_begin; ++i) {
      int r = -1;
      uint32_t hi = 0;
      if (!match_lui(cur_seq[static_cast<size_t>(i)], &r, &hi)) continue;
      int match_j = -1;
      uint32_t lo = 0;
      for (int k = i + 1; k < epilogue_begin; ++k) {
        if (cur_seq[static_cast<size_t>(k)].kind != sched_model::Insn::Kind::kInsn) break;
        if (!insn_touches_reg(cur_seq[static_cast<size_t>(k)], r)) continue;
        if (match_ori(cur_seq[static_cast<size_t>(k)], r, hi, &lo)) match_j = k;
        break;
      }
      if (match_j <= i + 1 || !eligible_pairs.contains(std::make_tuple(r, hi, lo))) continue;

      std::vector<int> hoist_ori_order;
      hoist_ori_order.reserve(static_cast<size_t>(n));
      for (int k = 0; k <= i; ++k) hoist_ori_order.push_back(k);
      hoist_ori_order.push_back(match_j);
      for (int k = i + 1; k < match_j; ++k) hoist_ori_order.push_back(k);
      for (int k = match_j + 1; k < n; ++k) hoist_ori_order.push_back(k);

      std::vector<int> sink_lui_order;
      sink_lui_order.reserve(static_cast<size_t>(n));
      for (int k = 0; k < i; ++k) sink_lui_order.push_back(k);
      for (int k = i + 1; k < match_j; ++k) sink_lui_order.push_back(k);
      sink_lui_order.push_back(i);
      for (int k = match_j; k < n; ++k) sink_lui_order.push_back(k);

      for (const std::vector<int>& cand_order : {hoist_ori_order, sink_lui_order}) {
        std::vector<int> cand_in_base(static_cast<size_t>(n));
        std::vector<sched_model::Insn> cand_seq;
        cand_seq.reserve(static_cast<size_t>(n));
        for (int pos = 0; pos < n; ++pos) {
          const int src = cand_order[static_cast<size_t>(pos)];
          cand_in_base[static_cast<size_t>(pos)] = cur_in_base[static_cast<size_t>(src)];
          sched_model::Insn insn = cur_seq[static_cast<size_t>(src)];
          insn.luid = pos;
          cand_seq.push_back(std::move(insn));
        }
        const absl::btree_set<int> cand_excl = v.FindExcludedPrologue(cand_seq);
        if (!v.IsOrderSafe(cand_in_base, cand_excl) || !v.ReplaysSched2Target(cand_seq)) {
          continue;
        }
        cur_in_base = std::move(cand_in_base);
        cur_seq = std::move(cand_seq);
        changed = true;
        made_progress = true;
        break;
      }
      if (made_progress) break;
    }
    if (!made_progress) break;
  }

  if (changed) {
    ApplyReorderedSchedRegion(out_blk, v.base_region, cur_in_base);
  }
}

void RunPostReloadContiguityOnlyOnBlock(RtlBasicBlock* blk, const RtlBasicBlock& target_blk,
                                        size_t b, const sched_model::MachineModel& mm,
                                        const sched_model::RegFacts& facts_s2,
                                        const sched_model::PostReloadStackBounds& stack_bounds,
                                        const RtlControlFlowGraph& live_cfg,
                                        const PostReloadFrameSlotClassification& frame_slots,
                                        bool allow_guided_call_arg_copy_reload = false) {
  FixInvertedRegDeadAndB0ArgsPureSched2(blk, target_blk, b, mm, facts_s2, stack_bounds, live_cfg,
                                        frame_slots, allow_guided_call_arg_copy_reload);
  SinkCallerSaveRestoresIfVerified(blk, target_blk, b, mm, facts_s2, stack_bounds, live_cfg);
  ReuniteSplitOutputSpillReloadsIfVerified(blk, target_blk, b, mm, facts_s2, stack_bounds, live_cfg,
                                           frame_slots);
  ReuniteSplitInputReloadsIfVerified(blk, target_blk, b, mm, facts_s2, stack_bounds, live_cfg,
                                     frame_slots);
  SinkPrologueSeparatedLargeIntHighIfVerified(blk, target_blk, b, mm, facts_s2, stack_bounds,
                                              live_cfg);
}

void RunPostReloadContiguityAndLocalAllocPassesOnBlock(
    RtlBasicBlock* blk, const RtlBasicBlock& target_blk, size_t b,
    const sched_model::MachineModel& mm, const sched_model::RegFacts& facts_s2,
    const sched_model::PostReloadStackBounds& stack_bounds, const RtlControlFlowGraph& live_cfg,
    const PostReloadFrameSlotClassification& frame_slots,
    const OtherBlockTouchSummary* precomputed_other_blocks = nullptr) {
  FixInvertedRegDeadAndB0ArgsPureSched2(blk, target_blk, b, mm, facts_s2, stack_bounds, live_cfg,
                                        frame_slots);
  SinkCallerSaveRestoresIfVerified(blk, target_blk, b, mm, facts_s2, stack_bounds, live_cfg);
  ReuniteSplitOutputSpillReloadsIfVerified(blk, target_blk, b, mm, facts_s2, stack_bounds, live_cfg,
                                           frame_slots);
  ReuniteSplitInputReloadsIfVerified(blk, target_blk, b, mm, facts_s2, stack_bounds, live_cfg,
                                     frame_slots);
  RestoreInvalidatedLoadMemEquivStoresIfVerified(blk, target_blk, b, mm, facts_s2, stack_bounds,
                                                 live_cfg);
  SinkPreScratchDeadChainsIfVerified(blk, target_blk, b, mm, facts_s2, stack_bounds, live_cfg);
  HoistPostScratchBarrierDefsIfVerified(blk, target_blk, b, mm, facts_s2, stack_bounds, live_cfg);
  ResolveLocalAllocPriorityInversionsIfVerified(blk, target_blk, b, mm, facts_s2, stack_bounds,
                                                live_cfg);
  RestoreMissingLowerHardRegBarriersIfVerified(blk, target_blk, b, mm, facts_s2, stack_bounds,
                                               live_cfg, precomputed_other_blocks);
  ReuniteSplitOutputSpillReloadsIfVerified(blk, target_blk, b, mm, facts_s2, stack_bounds, live_cfg,
                                           frame_slots);
  ReuniteSplitInputReloadsIfVerified(blk, target_blk, b, mm, facts_s2, stack_bounds, live_cfg,
                                     frame_slots);
  SinkPrologueSeparatedLargeIntHighIfVerified(blk, target_blk, b, mm, facts_s2, stack_bounds,
                                              live_cfg);
}

void RunPostReloadContiguityAndLocalAllocPasses(
    RtlControlFlowGraph* out, const RtlControlFlowGraph& scheduled_cfg,
    const CompilationProfile& profile,
    const sched_model::RegFacts* precomputed_facts_s2 = nullptr) {
  if (out->rpo_blocks.size() != scheduled_cfg.rpo_blocks.size()) {
    return;
  }
  const sched_model::MachineModel mm = sched_model::MachineModel::FromProfile(profile);
  std::optional<sched_model::RegFacts> owned_facts_s2;
  if (precomputed_facts_s2 == nullptr) {
    owned_facts_s2 =
        sched_model::RegFacts::FromCfg(scheduled_cfg, profile, sched_model::Phase::kSched2);
  }
  const sched_model::RegFacts& facts_s2 =
      (precomputed_facts_s2 != nullptr) ? *precomputed_facts_s2 : *owned_facts_s2;
  RtlControlFlowGraph live_cfg = *out;
  ReconstructRtlLiveness(
      &live_cfg, profile,
      {.reload_completed = true, .update_reg_notes = false, .preserve_phantom_pseudos = false});
  const sched_model::PostReloadStackBounds stack_bounds =
      sched_model::ComputePostReloadStackBounds(*out, mm, &live_cfg);
  const PostReloadFrameSlotClassification frame_slots =
      ClassifyCfgPostReloadFrameSlots(*out, mm.Target64Bit(), mm.TargetFloat64());
  const OtherBlockTouchSummary other_blocks = ComputeOtherBlockTouchSummary(live_cfg, mm);

  const Stage3MachineKey mm_key = Stage3MachineKey::From(mm);
  const Stage3StackBoundsKey bounds_key = Stage3StackBoundsKey::From(stack_bounds);
  const Stage3FrameSlotsKey slots_key = Stage3FrameSlotsKey::From(frame_slots);
  const Stage3FactsKey facts_key = Stage3FactsKey::From(facts_s2);
  const absl::btree_map<int, absl::btree_set<int>> sorted_live_at_start =
      ToSortedLiveAtStart(live_cfg.sideband.basic_block_live_at_start);
  auto& contig_cache = ThreadLocalContigBlockCache();

  for (size_t b = 0; b < out->rpo_blocks.size(); ++b) {
    RtlBasicBlock& blk = out->rpo_blocks[b];
    if (blk.instructions.size() > 2) {
      OtherBlockTouchSummary masked_other = other_blocks;
      if (b < masked_other.touched_mask.size()) {
        masked_other.touched_mask[b] = 0;
        masked_other.has_call_or_invalid[b] = 0;
      }
      ContigBlockMemoKey key{
          .b = b,
          .live_frame_pointer_needed = live_cfg.sideband.frame_pointer_needed,
          .mm = mm_key,
          .stack_bounds = bounds_key,
          .frame_slots = slots_key,
          .facts_s2 = facts_key,
          .basic_block_live_at_start = sorted_live_at_start,
          .other_blocks = std::move(masked_other),
          .blk = blk,
          .target_blk = scheduled_cfg.rpo_blocks[b],
      };
      const uint64_t h = key.Hash();
      if (const RtlBasicBlock* hit = contig_cache.Lookup(h, key); hit != nullptr) {
        blk = *hit;
        continue;
      }
      RunPostReloadContiguityAndLocalAllocPassesOnBlock(&blk, scheduled_cfg.rpo_blocks[b], b, mm,
                                                        facts_s2, stack_bounds, live_cfg,
                                                        frame_slots, &other_blocks);
      contig_cache.Insert(h, std::move(key), blk);
    } else {
      RunPostReloadContiguityAndLocalAllocPassesOnBlock(&blk, scheduled_cfg.rpo_blocks[b], b, mm,
                                                        facts_s2, stack_bounds, live_cfg,
                                                        frame_slots, &other_blocks);
    }
  }
}

struct ForcedReplayDagInfo {
  sched_model::DepGraph dep_graph;
  std::vector<absl::btree_set<int>> edges;  // u -> v means u must precede v in Q.
  bool is_rigid = true;
  std::vector<bool> has_freedom;  // True iff node has >= 1 incomparable body peer.
};

ForcedReplayDagInfo BuildBlockForcedReplayDag(absl::Span<const sched_model::Insn> target_block,
                                              const sched_model::PostReloadBodyBounds& bounds,
                                              const sched_model::RegFacts& facts_s2,
                                              const sched_model::MachineModel& mm,
                                              const absl::btree_set<int>& live_at_end_s2) {
  ForcedReplayDagInfo info;
  const int n = static_cast<int>(target_block.size());
  info.dep_graph = sched_model::Analyze(target_block, facts_s2, mm, sched_model::Phase::kSched2);
  info.edges.resize(static_cast<size_t>(n));
  info.has_freedom.assign(static_cast<size_t>(n), false);

  for (int cons = 0; cons < n; ++cons) {
    for (const sched_model::Link& l : info.dep_graph.log_links[static_cast<size_t>(cons)]) {
      if (l.target >= 0 && l.target < n && l.target != cons) {
        info.edges[static_cast<size_t>(l.target)].insert(cons);
      }
    }
  }
  const sched_model::detail::ForcedReplayResult fr = sched_model::detail::RunForcedReplay(
      target_block, info.dep_graph, facts_s2, mm, sched_model::Phase::kSched2, live_at_end_s2,
      /*continue_on_conflict=*/true);
  for (const sched_model::Constraint& c : fr.constraints) {
    if (c.than >= 0 && c.than < n && c.must_have_greater_luid >= 0 &&
        c.must_have_greater_luid < n && c.than != c.must_have_greater_luid) {
      info.edges[static_cast<size_t>(c.than)].insert(c.must_have_greater_luid);
    }
  }

  // Kahn's algorithm rigidity test: a DAG has a unique topological sort iff the
  // ready set never has >= 2 simultaneously ready nodes.
  std::vector<int> indeg(static_cast<size_t>(n), 0);
  for (int u = 0; u < n; ++u) {
    for (int v : info.edges[static_cast<size_t>(u)]) ++indeg[static_cast<size_t>(v)];
  }
  std::vector<int> ready;
  for (int u = 0; u < n; ++u) {
    if (indeg[static_cast<size_t>(u)] == 0) ready.push_back(u);
  }
  int visited = 0;
  info.is_rigid = true;
  while (!ready.empty()) {
    if (ready.size() >= 2) {
      info.is_rigid = false;
      for (int r : ready) info.has_freedom[static_cast<size_t>(r)] = true;
    }
    const int u = ready.back();
    ready.pop_back();
    ++visited;
    for (int v : info.edges[static_cast<size_t>(u)]) {
      if (--indeg[static_cast<size_t>(v)] == 0) ready.push_back(v);
    }
  }
  if (visited < n) {
    info.is_rigid = false;
  }

  // Mark any body node that lacks a direct or transitive relation with at least
  // one other body node (bounded BFS for blocks up to 128 insns).
  const int lo = bounds.prologue_end;
  const int hi = bounds.epilogue_begin;
  if (!info.is_rigid && hi - lo > 1 && hi - lo <= 128) {
    std::vector<std::vector<uint8_t>> reach(static_cast<size_t>(n),
                                            std::vector<uint8_t>(static_cast<size_t>(n), 0));
    for (int src = lo; src < hi; ++src) {
      std::vector<int> stack = {src};
      reach[static_cast<size_t>(src)][static_cast<size_t>(src)] = 1;
      while (!stack.empty()) {
        const int u = stack.back();
        stack.pop_back();
        for (int v : info.edges[static_cast<size_t>(u)]) {
          if (!reach[static_cast<size_t>(src)][static_cast<size_t>(v)]) {
            reach[static_cast<size_t>(src)][static_cast<size_t>(v)] = 1;
            stack.push_back(v);
          }
        }
      }
    }
    for (int u = lo; u < hi; ++u) {
      for (int v = u + 1; v < hi; ++v) {
        if (!reach[static_cast<size_t>(u)][static_cast<size_t>(v)] &&
            !reach[static_cast<size_t>(v)][static_cast<size_t>(u)]) {
          info.has_freedom[static_cast<size_t>(u)] = true;
          info.has_freedom[static_cast<size_t>(v)] = true;
        }
      }
    }
  } else if (!info.is_rigid) {
    for (int u = lo; u < hi; ++u) info.has_freedom[static_cast<size_t>(u)] = true;
  }
  return info;
}

std::vector<RtlBasicBlock> EnumerateVerifiedSched2PreimagesForBlock(
    const RtlBasicBlock& canonical_blk, const RtlBasicBlock& target_blk,
    const RtlBasicBlock& pre_unsched_blk, const RtlBasicBlock& after_unsched_blk,
    const RtlBasicBlock& rr_clobber_barrier_blk, size_t b, const sched_model::MachineModel& mm,
    const sched_model::RegFacts& facts_s2, const sched_model::PostReloadStackBounds& stack_bounds,
    const RtlControlFlowGraph& live_cfg, const PostReloadFrameSlotClassification& frame_slots,
    const OtherBlockTouchSummary* precomputed_other_blocks = nullptr) {
  std::vector<RtlBasicBlock> cands;
  cands.push_back(canonical_blk);

  const sched_model::ParsedSchedRegion canonical_reg =
      sched_model::ParseBlockForSchedModel(canonical_blk, b, sched_model::Phase::kSched2);
  const sched_model::ParsedSchedRegion target_reg =
      sched_model::ParseBlockForSchedModel(target_blk, b, sched_model::Phase::kSched2);
  if (!canonical_reg.valid || !target_reg.valid || canonical_reg.has_mid_block_loop_barrier ||
      target_reg.has_mid_block_loop_barrier) {
    return cands;
  }
  const int n = static_cast<int>(target_reg.sched_block.size());
  if (n <= 2 || static_cast<int>(canonical_reg.sched_block.size()) != n) {
    return cands;
  }
  const sched_model::PostReloadBodyBounds bounds =
      sched_model::FindPostReloadBodyBounds(canonical_reg.sched_block, b);
  const int prologue_end = bounds.prologue_end;
  const int epilogue_begin = bounds.epilogue_begin;
  if (epilogue_begin - prologue_end <= 1) {
    return cands;
  }
  absl::btree_set<int> live_at_end_s2;
  for (int succ : canonical_blk.successors) {
    if (const auto it = live_cfg.sideband.basic_block_live_at_start.find(succ);
        it != live_cfg.sideband.basic_block_live_at_start.end()) {
      live_at_end_s2.insert(it->second.begin(), it->second.end());
    }
  }
  const ForcedReplayDagInfo dag =
      BuildBlockForcedReplayDag(target_reg.sched_block, bounds, facts_s2, mm, live_at_end_s2);
  if (dag.is_rigid && canonical_blk.instructions == pre_unsched_blk.instructions &&
      canonical_blk.instructions == after_unsched_blk.instructions &&
      canonical_blk.instructions == rr_clobber_barrier_blk.instructions) {
    return cands;
  }

  std::vector<int> base_to_target, target_to_base;
  std::vector<sched_model::AdjacentPair> reload_adjacent;
  if (!BuildBlockBijectionAndReloadAdjacent(canonical_reg, target_reg, mm, stack_bounds,
                                            &base_to_target, &target_to_base, &reload_adjacent)) {
    return cands;
  }

  const bool canonical_clean_dead = !sched_model::HasInvertedPureReaderRegDeadInBody(
      canonical_reg.sched_block, prologue_end, epilogue_begin, mm);
  const bool canonical_clean_prologue =
      b != 0 ||
      sched_model::FindInterleavedPrologueSaveBodyIndices(canonical_reg.sched_block, bounds, b, mm)
          .empty();

  absl::btree_set<std::vector<std::string>> seen;
  seen.insert(canonical_blk.instructions);
  auto try_add_block = [&](const RtlBasicBlock& cand_blk) {
    if (cands.size() >= kMaxStage3BlockPreimageAlts || seen.contains(cand_blk.instructions)) {
      return;
    }
    const sched_model::ParsedSchedRegion cand_reg =
        sched_model::ParseBlockForSchedModel(cand_blk, b, sched_model::Phase::kSched2);
    if (!cand_reg.valid || static_cast<int>(cand_reg.sched_block.size()) != n) return;
    if (b == 0 && canonical_clean_prologue) {
      const sched_model::PostReloadBodyBounds cand_bounds =
          sched_model::FindPostReloadBodyBounds(cand_reg.sched_block, b);
      if (!sched_model::FindInterleavedPrologueSaveBodyIndices(cand_reg.sched_block, cand_bounds, b,
                                                               mm)
               .empty()) {
        return;
      }
    }
    if (canonical_clean_dead && sched_model::HasInvertedPureReaderRegDeadInBody(
                                    cand_reg.sched_block, prologue_end, epilogue_begin, mm)) {
      return;
    }
    if (!BlockReplaysSched2Target(cand_reg, target_reg, facts_s2, mm, live_at_end_s2)) {
      return;
    }
    seen.insert(cand_blk.instructions);
    cands.push_back(cand_blk);
  };
  auto try_add_pref = [&](const std::vector<int>& pref_in_base, bool use_reload_adj,
                          bool check_safety) {
    if (cands.size() >= kMaxStage3BlockPreimageAlts) return;
    const absl::Span<const sched_model::AdjacentPair> adj_span =
        use_reload_adj ? absl::MakeConstSpan(reload_adjacent)
                       : absl::Span<const sched_model::AdjacentPair>{};
    const std::optional<std::vector<int>> perm = TryInvertWithPrefInBase(
        canonical_reg, target_reg, bounds, b, mm, facts_s2, stack_bounds, live_at_end_s2,
        base_to_target, target_to_base, pref_in_base, adj_span, check_safety, canonical_clean_dead,
        /*repair_inverted_reg_dead=*/false);
    if (!perm.has_value()) return;
    RtlBasicBlock cand_blk = canonical_blk;
    ApplyReorderedSchedRegion(&cand_blk, canonical_reg, *perm);
    if (!check_safety || !use_reload_adj) {
      RunPostReloadContiguityOnlyOnBlock(&cand_blk, target_blk, b, mm, facts_s2, stack_bounds,
                                         live_cfg, frame_slots);
      try_add_block(cand_blk);
      return;
    }
    if (!seen.contains(cand_blk.instructions)) {
      seen.insert(cand_blk.instructions);
      cands.push_back(std::move(cand_blk));
    }
  };

  // 1. Targeted GCC structural preimages first so they are never starved by
  //    generic unschedule fallbacks:
  // 1.0 Register-clobber-barrier round-robin block (`rr_clobber_barrier_blk`):
  //     when exact `sched.c:2026-2027` register-scoped `(clobber (reg ...))`
  //     bypass reordered a 2-reg spill group across a `REG_LIBCALL` clobber
  //     (`optabs.c:2485-2525`), expose the distinct verified clobber-barrier
  //     round-robin preimage as an alternative so `PipelineSolver` can choose
  //     between both valid `kSched2` preimages.
  if (cands.size() < kMaxStage3BlockPreimageAlts &&
      rr_clobber_barrier_blk.instructions != canonical_blk.instructions) {
    try_add_block(rr_clobber_barrier_blk);
  }
  // 1a. Block-0 displaced entry-arg copy hoist (`function.c:assign_parms`).
  if (b == 0 && cands.size() < kMaxStage3BlockPreimageAlts) {
    const absl::btree_set<int> excl = sched_model::FindInterleavedPrologueSaveBodyIndices(
        canonical_reg.sched_block, bounds, b, mm);
    const int body_len = epilogue_begin - prologue_end;
    std::vector<sched_model::Insn> body(canonical_reg.sched_block.begin() + prologue_end,
                                        canonical_reg.sched_block.begin() + epilogue_begin);
    for (int i = 0; i < body_len; ++i) body[static_cast<size_t>(i)].luid = i;
    const std::vector<int> displaced =
        CollectDisplacedBlock0EntryArgCopies(body, excl, mm, stack_bounds, frame_slots);
    if (!displaced.empty()) {
      const std::vector<int> pref =
          BuildHoistBlock0EntryArgPrefInBase(canonical_reg, bounds, excl, displaced);
      try_add_pref(pref, /*use_reload_adj=*/true, /*check_safety=*/true);
      try_add_pref(pref, /*use_reload_adj=*/false, /*check_safety=*/true);
    }
  }

  // 1b. `sched.c:1704` post-call artifact hoists (hoisting callee-saved body insns
  //     blocked solely by GCC's `call_used_regs[0]` word-offset bug ahead of their call).
  const sched_model::DepGraph g_base =
      sched_model::Analyze(canonical_reg.sched_block, facts_s2, mm, sched_model::Phase::kSched2);
  if (cands.size() < kMaxStage3BlockPreimageAlts) {
    for (int call_i = prologue_end; call_i < epilogue_begin; ++call_i) {
      if (canonical_reg.sched_block[static_cast<size_t>(call_i)].kind !=
          sched_model::Insn::Kind::kCall) {
        continue;
      }
      std::vector<int> hoisted;
      for (int k = call_i + 1; k < epilogue_begin; ++k) {
        if (sched_model::detail::IsPureSched1704CallArtifactEdge(canonical_reg.sched_block, g_base,
                                                                 call_i, k, mm)) {
          hoisted.push_back(k);
        }
      }
      if (!hoisted.empty()) {
        absl::btree_set<int> hset(hoisted.begin(), hoisted.end());
        std::vector<int> pref;
        pref.reserve(static_cast<size_t>(n));
        for (int i = 0; i < call_i; ++i) pref.push_back(i);
        for (int h : hoisted) pref.push_back(h);
        for (int i = call_i; i < n; ++i) {
          if (!hset.contains(i)) pref.push_back(i);
        }
        try_add_pref(pref, /*use_reload_adj=*/true, /*check_safety=*/true);
        try_add_pref(pref, /*use_reload_adj=*/false, /*check_safety=*/true);
      }
    }
  }

  // 1c. Alternative inverted-`REG_DEAD` seed modes.
  const absl::btree_set<int> canonical_excluded_prol =
      sched_model::FindInterleavedPrologueSaveBodyIndices(canonical_reg.sched_block, bounds, b, mm);
  for (const sched_model::InvertedRegDeadSeedMode mode :
       {sched_model::InvertedRegDeadSeedMode::kHoistEarliest,
        sched_model::InvertedRegDeadSeedMode::kPullBeforeDead,
        sched_model::InvertedRegDeadSeedMode::kDeferAfterReaders,
        sched_model::InvertedRegDeadSeedMode::kDeferAfterReadersPullEquiv}) {
    if (cands.size() >= kMaxStage3BlockPreimageAlts) break;
    if (const std::optional<std::vector<int>> seed =
            sched_model::BuildInvertedRegDeadSeedOrderInBase(canonical_reg.sched_block,
                                                             prologue_end, epilogue_begin, facts_s2,
                                                             mm, mode, canonical_excluded_prol);
        seed.has_value()) {
      try_add_pref(*seed, /*use_reload_adj=*/true, /*check_safety=*/true);
      try_add_pref(*seed, /*use_reload_adj=*/false, /*check_safety=*/true);
    }
  }

  // 2. No-heuristics `kSched2` unscheduling (preserves `sched1`-hoisted order while
  //    still restoring prologue, caller-save, and reload contiguity).
  if (cands.size() < kMaxStage3BlockPreimageAlts &&
      pre_unsched_blk.instructions.size() == canonical_blk.instructions.size()) {
    RtlBasicBlock no_heur_blk = pre_unsched_blk;
    UnscheduleSched2BlockWithOptions(&no_heur_blk, target_blk, b, facts_s2, mm, stack_bounds,
                                     frame_slots, live_at_end_s2, stack_bounds.frame_pointer_needed,
                                     /*runs_sched1=*/true, /*include_heuristics=*/false);
    RtlBasicBlock no_heur_contiguity = no_heur_blk;
    RunPostReloadContiguityOnlyOnBlock(&no_heur_contiguity, target_blk, b, mm, facts_s2,
                                       stack_bounds, live_cfg, frame_slots);
    try_add_block(no_heur_contiguity);
    RtlBasicBlock no_heur_repaired = no_heur_blk;
    RunPostReloadContiguityAndLocalAllocPassesOnBlock(&no_heur_repaired, target_blk, b, mm,
                                                      facts_s2, stack_bounds, live_cfg, frame_slots,
                                                      precomputed_other_blocks);
    try_add_block(no_heur_repaired);

    // 3. Raw `pre_unsched_blk` with contiguity and/or local-alloc repairs
    //    (filtered by `try_add_block` to reject unhoisted block-0 prologues).
    RtlBasicBlock pre_contiguity = pre_unsched_blk;
    RunPostReloadContiguityOnlyOnBlock(&pre_contiguity, target_blk, b, mm, facts_s2, stack_bounds,
                                       live_cfg, frame_slots);
    try_add_block(pre_contiguity);
    RtlBasicBlock pre_repaired = pre_unsched_blk;
    RunPostReloadContiguityAndLocalAllocPassesOnBlock(&pre_repaired, target_blk, b, mm, facts_s2,
                                                      stack_bounds, live_cfg, frame_slots,
                                                      precomputed_other_blocks);
    try_add_block(pre_repaired);
  }
  // 4. Post-unschedule block with contiguity repairs prior to local-alloc/round-robin passes.
  if (cands.size() < kMaxStage3BlockPreimageAlts) {
    RtlBasicBlock after_contiguity = after_unsched_blk;
    RunPostReloadContiguityOnlyOnBlock(&after_contiguity, target_blk, b, mm, facts_s2, stack_bounds,
                                       live_cfg, frame_slots);
    try_add_block(after_contiguity);
  }
  return cands;
}

// Applies pass-agnostic input-order refinement guidance (distinct instruction
// indices in `target_blk.instructions` ordered by a downstream conflict witness)
// to `canonical_blk` while keeping post-reload reload clusters atomic and
// strictly verifying `BlockReplaysSched2Target` (`Phase::kSched2`).
std::optional<RtlBasicBlock> TryApplyInputOrderGuidanceForBlock(
    const RtlBasicBlock& canonical_blk, const RtlBasicBlock& target_blk, size_t b,
    const sched_model::MachineModel& mm, const sched_model::RegFacts& facts_s2,
    const sched_model::PostReloadStackBounds& stack_bounds, const RtlControlFlowGraph& live_cfg,
    const PostReloadFrameSlotClassification& frame_slots,
    absl::Span<const size_t> preferred_input_order) {
  if (preferred_input_order.empty()) return std::nullopt;
  const sched_model::ParsedSchedRegion canonical_reg =
      sched_model::ParseBlockForSchedModel(canonical_blk, b, sched_model::Phase::kSched2);
  const sched_model::ParsedSchedRegion target_reg =
      sched_model::ParseBlockForSchedModel(target_blk, b, sched_model::Phase::kSched2);
  if (!canonical_reg.valid || !target_reg.valid || canonical_reg.has_mid_block_loop_barrier ||
      target_reg.has_mid_block_loop_barrier) {
    return std::nullopt;
  }
  const int n = static_cast<int>(target_reg.sched_block.size());
  if (n <= 2 || static_cast<int>(canonical_reg.sched_block.size()) != n) {
    return std::nullopt;
  }
  const sched_model::PostReloadBodyBounds bounds =
      sched_model::FindPostReloadBodyBounds(canonical_reg.sched_block, b);
  const int prologue_end = bounds.prologue_end;
  const int epilogue_begin = bounds.epilogue_begin;
  if (epilogue_begin - prologue_end <= 1) return std::nullopt;

  absl::btree_set<int> live_at_end_s2;
  for (int succ : canonical_blk.successors) {
    if (const auto it = live_cfg.sideband.basic_block_live_at_start.find(succ);
        it != live_cfg.sideband.basic_block_live_at_start.end()) {
      live_at_end_s2.insert(it->second.begin(), it->second.end());
    }
  }
  std::vector<int> base_to_target, target_to_base;
  std::vector<sched_model::AdjacentPair> reload_adjacent;
  if (!BuildBlockBijectionAndReloadAdjacent(canonical_reg, target_reg, mm, stack_bounds,
                                            &base_to_target, &target_to_base, &reload_adjacent)) {
    return std::nullopt;
  }

  absl::btree_map<size_t, int> orig_to_target_pos;
  for (int t = 0; t < n; ++t) {
    orig_to_target_pos[target_reg.sched_orig_indices[static_cast<size_t>(t)]] = t;
  }
  absl::btree_map<int, int> rank_by_base;
  int next_rank = 0;
  for (size_t orig_idx : preferred_input_order) {
    const auto it = orig_to_target_pos.find(orig_idx);
    if (it == orig_to_target_pos.end()) continue;
    const int base_idx = target_to_base[static_cast<size_t>(it->second)];
    if (base_idx >= prologue_end && base_idx < epilogue_begin && !rank_by_base.contains(base_idx)) {
      rank_by_base[base_idx] = next_rank++;
    }
  }
  if (rank_by_base.size() < 2) return std::nullopt;

  const sched_model::DepGraph g_base =
      sched_model::Analyze(canonical_reg.sched_block, facts_s2, mm, sched_model::Phase::kSched2);
  const int expected_base = stack_bounds.frame_pointer_needed ? kMipsFpRegno : kMipsSpRegno;
  const bool fp_needed = stack_bounds.frame_pointer_needed;
  // Mirrors `config/mips/mips.h:1186-1200, 1255-1273` (`FIXED_REGISTERS`,
  // `HARD_REGNO_NREGS`) and `reload1.c:2149`: excludes fixed GPRs (`$0/$1`,
  // `$26..$29`, `$31`), `$30/$fp` when `frame_pointer_needed`, and multi-word
  // spans crossing `$26` or `$31`.
  auto is_allocatable_gpr_span = [&](int r, RtlMachineMode mode) -> bool {
    const int nregs = std::max(1, mm.HardRegNRegs(r, mode));
    if (r >= 2 && r + nregs - 1 <= 25) {
      return true;
    }
    return r == kMipsFpRegno && !fp_needed && nregs == 1;
  };
  auto is_reload_input = [&](int idx) -> bool {
    const sched_model::Insn& insn = canonical_reg.sched_block[static_cast<size_t>(idx)];
    if (IsSubregSpillMemUseInsn(insn)) return true;
    if (insn.kind != sched_model::Insn::Kind::kInsn || !insn.pn.reg_notes.empty()) return false;
    const RtlExpr& p = insn.pn.pattern;
    if (!p.IsSet() || p.children.size() != 2 || !p.SetDest().IsHardReg() ||
        p.SetDest().flags.integrated) {
      return false;
    }
    int mb = -1;
    int64_t mo = 0, ms = 0;
    if (ExtractStackBaseDispMem(p.SetSrc(), &mb, &mo, &ms) && mb == expected_base &&
        (frame_slots.proven_reload_spill_offsets.contains(mo) ||
         frame_slots.caller_save_offsets.contains(mo))) {
      return true;
    }
    const int r = p.SetDest().RegNo();
    return r >= kMipsFirstFpr && r <= kMipsLastFpr && mm.CallUsed(r) &&
           (p.SetDest().mode == RtlMachineMode::kSf || p.SetDest().mode == RtlMachineMode::kDf) &&
           (p.SetSrc().op == RtlOp::kConstDouble ||
            (p.SetSrc().IsHardReg() && p.SetSrc().mode == p.SetDest().mode &&
             is_allocatable_gpr_span(p.SetSrc().RegNo(), p.SetSrc().mode)));
  };
  auto is_reload_output = [&](int idx) -> bool {
    const sched_model::Insn& insn = canonical_reg.sched_block[static_cast<size_t>(idx)];
    if (insn.kind != sched_model::Insn::Kind::kInsn) return false;
    const RtlExpr& p = insn.pn.pattern;
    if (!p.IsSet() || p.children.size() != 2 || !p.SetSrc().IsHardReg()) return false;
    if (p.SetDest().IsHardReg() &&
        (p.SetSrc().RegNo() == kMipsHiRegno || p.SetSrc().RegNo() == kMipsLoRegno)) {
      return true;
    }
    int mb = -1;
    int64_t mo = 0, ms = 0;
    // Only true spill-output stores belong after their producer (`reload1.c`);
    // caller-save stores (`caller-save.c:insert_save_restore`) belong immediately
    // before the following `CALL_INSN` (`!is_output_aux`).
    if (ExtractStackBaseDispMem(p.SetDest(), &mb, &mo, &ms) && mb == expected_base &&
        frame_slots.proven_reload_spill_offsets.contains(mo)) {
      return true;
    }
    // Mirrors `reload1.c:6478-6583` (`emit_reload_insns` output reload): an
    // unranked reg-to-reg copy `(set (reg:M dst) (reg:M src))` (FPR reload
    // copy or GPR earlyclobber `=&d` output reload with empty notes or
    // `(REG_DEAD src)`) belongs immediately after its producer.
    if (p.SetDest().IsHardReg() && p.SetDest().mode == p.SetSrc().mode &&
        !p.SetDest().flags.integrated) {
      const int sr = p.SetSrc().RegNo();
      const int dr = p.SetDest().RegNo();
      if (sr >= kMipsFirstFpr && sr <= kMipsLastFpr && mm.CallUsed(sr) &&
          is_allocatable_gpr_span(dr, p.SetDest().mode) && insn.pn.reg_notes.empty()) {
        return true;
      }
      if (sr != dr && is_allocatable_gpr_span(sr, p.SetSrc().mode) &&
          is_allocatable_gpr_span(dr, p.SetDest().mode)) {
        const int sr_nregs = std::max(1, mm.HardRegNRegs(sr, p.SetSrc().mode));
        if (insn.pn.reg_notes.empty() ||
            std::all_of(insn.pn.reg_notes.begin(), insn.pn.reg_notes.end(),
                        [&](const RtlRegNote& rn) {
                          return rn.kind == RtlMachineMode::kRegDead && rn.datum.IsHardReg() &&
                                 rn.datum.RegNo() >= sr && rn.datum.RegNo() < sr + sr_nregs;
                        })) {
          return true;
        }
      }
    }
    return false;
  };

  const absl::btree_set<int> excluded_prologue =
      sched_model::FindInterleavedPrologueSaveBodyIndices(canonical_reg.sched_block, bounds, b, mm);
  struct BodyCluster {
    int lo = 0;
    int hi = 0;
    int orig_idx = 0;
    int major_rank = -1;
    int minor_rank = 0;
    bool is_prologue_save = false;
    bool is_output_aux = false;
  };
  std::vector<BodyCluster> clusters;
  int cur = prologue_end;
  while (cur < epilogue_begin) {
    const int lo = cur;
    int hi = cur;
    const bool lo_is_prologue = excluded_prologue.contains(lo - prologue_end);
    while (!lo_is_prologue && hi + 1 < epilogue_begin &&
           !excluded_prologue.contains(hi + 1 - prologue_end)) {
      const bool next_unranked = !rank_by_base.contains(hi + 1);
      bool glue_adj = g_base.sched_group_p[static_cast<size_t>(hi + 1)] ||
                      sched_model::IsAdjacentMdOutputReloadPair(
                          canonical_reg.sched_block[static_cast<size_t>(hi)],
                          canonical_reg.sched_block[static_cast<size_t>(hi + 1)]) ||
                      sched_model::IsAdjacentReloadContiguityPair(
                          canonical_reg.sched_block[static_cast<size_t>(hi)],
                          canonical_reg.sched_block[static_cast<size_t>(hi + 1)], mm, stack_bounds);
      if (!glue_adj && next_unranked && is_reload_output(hi + 1)) {
        const auto hi_info = sched_model::detail::CollectInsnRegReadDefDeaths(
            canonical_reg.sched_block[static_cast<size_t>(hi)], mm);
        const auto nx_info = sched_model::detail::CollectInsnRegReadDefDeaths(
            canonical_reg.sched_block[static_cast<size_t>(hi + 1)], mm);
        if (!SetsAreDisjoint(hi_info.defs, nx_info.reads) ||
            (!rank_by_base.contains(hi) && is_reload_output(hi))) {
          glue_adj = true;
        }
      }
      auto is_remat_const_double_reload = [&](int idx) -> bool {
        return is_reload_input(idx) &&
               canonical_reg.sched_block[static_cast<size_t>(idx)].pn.pattern.IsSet() &&
               canonical_reg.sched_block[static_cast<size_t>(idx)].pn.pattern.SetSrc().op ==
                   RtlOp::kConstDouble;
      };
      bool glue_in = false;
      const bool hi_is_remat_const_double_reload = is_remat_const_double_reload(hi);
      if (!glue_adj && is_reload_input(hi) &&
          (!rank_by_base.contains(hi) || hi_is_remat_const_double_reload)) {
        const auto hi_info = sched_model::detail::CollectInsnRegReadDefDeaths(
            canonical_reg.sched_block[static_cast<size_t>(hi)], mm);
        const auto nx_info = sched_model::detail::CollectInsnRegReadDefDeaths(
            canonical_reg.sched_block[static_cast<size_t>(hi + 1)], mm);
        if (!SetsAreDisjoint(hi_info.defs, nx_info.reads) ||
            (!rank_by_base.contains(hi) &&
             (IsSubregSpillMemUseInsn(canonical_reg.sched_block[static_cast<size_t>(hi)]) ||
              (next_unranked && is_reload_input(hi + 1))))) {
          glue_in = true;
        }
      }
      if (!glue_adj && !glue_in) break;
      ++hi;
    }
    // Mirrors `reload1.c:566-583, 1917-1929, 6478-6486`: when a rematerialized
    // `const_double` input reload is glued ahead of its primary consumer insn
    // in `[lo, hi]`, rank the cluster by its non-remat consumer insn rather
    // than the rematerialized reload's earlier pre-reload init rank.
    int primary_best_r = -1;
    int any_best_r = -1;
    for (int k = lo; k <= hi; ++k) {
      if (const auto it = rank_by_base.find(k); it != rank_by_base.end()) {
        if (any_best_r < 0 || it->second < any_best_r) any_best_r = it->second;
        const bool is_remat_cd =
            is_reload_input(k) &&
            canonical_reg.sched_block[static_cast<size_t>(k)].pn.pattern.IsSet() &&
            canonical_reg.sched_block[static_cast<size_t>(k)].pn.pattern.SetSrc().op ==
                RtlOp::kConstDouble;
        if (!is_remat_cd && (primary_best_r < 0 || it->second < primary_best_r)) {
          primary_best_r = it->second;
        }
      }
    }
    const int best_r = (primary_best_r >= 0) ? primary_best_r : any_best_r;
    clusters.push_back(BodyCluster{
        .lo = lo,
        .hi = hi,
        .orig_idx = static_cast<int>(clusters.size()),
        .major_rank = lo_is_prologue ? -2 : best_r,
        .minor_rank = (best_r >= 0) ? 0 : (lo_is_prologue ? -2 : 0),
        .is_prologue_save = lo_is_prologue,
        .is_output_aux =
            (!lo_is_prologue && best_r < 0 && is_reload_output(lo) && !is_reload_input(lo)),
    });
    cur = hi + 1;
  }

  // Attach unranked output-aux clusters after the preceding ranked cluster, and
  // unranked input-aux clusters before the following ranked cluster (mirroring
  // `reload1.c:6478-6583` `emit_reload_insns` input-before / output-after).
  std::vector<int> next_ranked(clusters.size(), -1);
  int seen_after = -1;
  for (size_t i = clusters.size(); i > 0; --i) {
    BodyCluster& cl = clusters[i - 1];
    if (cl.major_rank >= 0) {
      seen_after = cl.major_rank;
    } else {
      next_ranked[i - 1] = seen_after;
    }
  }
  int last_seen_rank = -1;
  for (size_t i = 0; i < clusters.size(); ++i) {
    BodyCluster& cl = clusters[i];
    if (cl.is_prologue_save) {
      continue;
    }
    if (cl.major_rank >= 0) {
      last_seen_rank = cl.major_rank;
    } else if (cl.is_output_aux || next_ranked[i] < 0) {
      cl.major_rank = last_seen_rank;
      cl.minor_rank = 1;
    } else {
      cl.major_rank = next_ranked[i];
      cl.minor_rank = -1;
    }
  }
  std::stable_sort(clusters.begin(), clusters.end(),
                   [](const BodyCluster& a, const BodyCluster& b) {
                     if (a.major_rank != b.major_rank) return a.major_rank < b.major_rank;
                     if (a.minor_rank != b.minor_rank) return a.minor_rank < b.minor_rank;
                     return a.orig_idx < b.orig_idx;
                   });

  std::vector<int> pref_in_base;
  pref_in_base.reserve(static_cast<size_t>(n));
  for (int i = 0; i < prologue_end; ++i) pref_in_base.push_back(i);
  for (const BodyCluster& cl : clusters) {
    for (int k = cl.lo; k <= cl.hi; ++k) pref_in_base.push_back(k);
  }
  for (int i = epilogue_begin; i < n; ++i) pref_in_base.push_back(i);

  const bool canonical_clean_dead = !sched_model::HasInvertedPureReaderRegDeadInBody(
      canonical_reg.sched_block, prologue_end, epilogue_begin, mm);
  const sched_model::PostReloadBodyBounds target_bounds =
      sched_model::FindPostReloadBodyBounds(target_reg.sched_block, b);
  const bool allow_guided_call_arg_copy =
      !sched_model::HasInvertedOutgoingCallArgFprToGprCopyInBody(
          target_reg.sched_block, target_bounds.prologue_end, target_bounds.epilogue_begin, mm);
  const bool canonical_clean_prologue =
      b != 0 ||
      sched_model::FindInterleavedPrologueSaveBodyIndices(canonical_reg.sched_block, bounds, b, mm)
          .empty();
  auto try_mode = [&](bool use_reload_adj, bool check_safety) -> std::optional<RtlBasicBlock> {
    const absl::Span<const sched_model::AdjacentPair> adj_span =
        use_reload_adj ? absl::MakeConstSpan(reload_adjacent)
                       : absl::Span<const sched_model::AdjacentPair>{};
    const std::optional<std::vector<int>> perm = TryInvertWithPrefInBase(
        canonical_reg, target_reg, bounds, b, mm, facts_s2, stack_bounds, live_at_end_s2,
        base_to_target, target_to_base, pref_in_base, adj_span, check_safety, canonical_clean_dead,
        /*repair_inverted_reg_dead=*/true,
        /*allow_guided_call_arg_copy_reload=*/allow_guided_call_arg_copy);
    if (!perm.has_value()) {
      return std::nullopt;
    }
    RtlBasicBlock cand_blk = canonical_blk;
    ApplyReorderedSchedRegion(&cand_blk, canonical_reg, *perm);
    if (!check_safety || !use_reload_adj) {
      RunPostReloadContiguityOnlyOnBlock(&cand_blk, target_blk, b, mm, facts_s2, stack_bounds,
                                         live_cfg, frame_slots, allow_guided_call_arg_copy);
      const sched_model::ParsedSchedRegion cand_reg =
          sched_model::ParseBlockForSchedModel(cand_blk, b, sched_model::Phase::kSched2);
      const bool ok_len = cand_reg.valid && static_cast<int>(cand_reg.sched_block.size()) == n;
      if (!ok_len) {
        return std::nullopt;
      }
      const sched_model::PostReloadBodyBounds cand_bounds =
          sched_model::FindPostReloadBodyBounds(cand_reg.sched_block, b);
      const absl::btree_set<int> cand_excl = sched_model::FindInterleavedPrologueSaveBodyIndices(
          cand_reg.sched_block, cand_bounds, b, mm);
      if (b == 0 && canonical_clean_prologue && !cand_excl.empty()) {
        return std::nullopt;
      }
      if (canonical_clean_dead &&
          sched_model::HasInvertedPureReaderRegDeadInBody(
              cand_reg.sched_block, prologue_end, epilogue_begin, mm, allow_guided_call_arg_copy)) {
        return std::nullopt;
      }
      if (!BlockReplaysSched2Target(cand_reg, target_reg, facts_s2, mm, live_at_end_s2)) {
        return std::nullopt;
      }
    }
    return cand_blk;
  };
  if (auto r = try_mode(/*use_reload_adj=*/true, /*check_safety=*/true); r.has_value()) return r;
  if (auto r = try_mode(/*use_reload_adj=*/false, /*check_safety=*/true); r.has_value()) return r;
  if (auto r = try_mode(/*use_reload_adj=*/true, /*check_safety=*/false); r.has_value()) return r;
  return try_mode(/*use_reload_adj=*/false, /*check_safety=*/false);
}

// Exposes valid earlier positions for a `RestoreSched2DeletedNoopMoves`-restored
// early-return noop self-move `(set (reg/i:M r) (reg:M r))` sitting at `m - 2`
// before a trailing `kJump` (`sched.c:4803-4821`).
void ApplyStage3EarlyReturnNoopChoices(RtlControlFlowGraph* out,
                                       const RtlControlFlowGraph& scheduled_cfg,
                                       const CompilationProfile& profile,
                                       const StageAssignments& assignments,
                                       std::vector<ChoicePoint>* out_choices) {
  if (out == nullptr || out->rpo_blocks.size() != scheduled_cfg.rpo_blocks.size()) return;
  const sched_model::MachineModel mm = sched_model::MachineModel::FromProfile(profile);
  const sched_model::PostReloadStackBounds stack_bounds =
      sched_model::ComputePostReloadStackBounds(*out, mm);

  for (size_t b = 0; b < out->rpo_blocks.size(); ++b) {
    RtlBasicBlock& out_blk = out->rpo_blocks[b];
    const RtlBasicBlock& target_blk = scheduled_cfg.rpo_blocks[b];
    if (out_blk.instructions.size() <= target_blk.instructions.size()) continue;
    const sched_model::ParsedSchedRegion out_region =
        sched_model::ParseBlockForSchedModel(out_blk, b, sched_model::Phase::kSched2);
    const int m = static_cast<int>(out_region.sched_block.size());
    if (!out_region.valid || m <= 2) continue;
    const int copy_idx = m - 2;
    const sched_model::Insn& copy_insn = out_region.sched_block[static_cast<size_t>(copy_idx)];
    const sched_model::Insn& tail_insn = out_region.sched_block[static_cast<size_t>(m - 1)];
    if (tail_insn.kind != sched_model::Insn::Kind::kJump || !IsSched2NoopSelfMoveInsn(copy_insn) ||
        !copy_insn.pn.pattern.SetDest().IsHardReg() ||
        !copy_insn.pn.pattern.SetDest().flags.integrated) {
      continue;
    }
    const sched_model::PostReloadBodyBounds bounds =
        sched_model::FindPostReloadBodyBounds(out_region.sched_block, b);
    if (bounds.epilogue_begin - bounds.prologue_end <= 2 || copy_idx < bounds.prologue_end ||
        copy_idx >= bounds.epilogue_begin) {
      continue;
    }
    const int r = copy_insn.pn.pattern.SetDest().RegNo();
    const int nr = std::max(1, mm.HardRegNRegs(r, copy_insn.pn.pattern.SetDest().mode));
    std::vector<int> valid_positions;
    for (int k = copy_idx - 1; k >= bounds.prologue_end; --k) {
      const sched_model::Insn& ki = out_region.sched_block[static_cast<size_t>(k)];
      if (ki.kind == sched_model::Insn::Kind::kCall || ki.kind == sched_model::Insn::Kind::kJump ||
          sched_model::detail::PatternReadsHardRegSpan(ki.pn.pattern, r, nr, mm) ||
          sched_model::detail::PatternDefinesHardRegSpan(ki.pn.pattern, r, nr, mm)) {
        break;
      }
      if (!SplitsAdjacentReloadPairAtBoundary(out_region.sched_block, k, bounds.prologue_end,
                                              bounds.epilogue_begin, {copy_idx}, mm,
                                              stack_bounds)) {
        valid_positions.push_back(k);
      }
    }
    if (valid_positions.empty()) continue;
    std::reverse(valid_positions.begin(), valid_positions.end());
    if (valid_positions.size() > kMaxStage3NoopSlotAlts) {
      valid_positions.resize(kMaxStage3NoopSlotAlts);
    }
    const size_t num_alts = 1 + valid_positions.size();
    const uint64_t choice_id = kStage3EarlyReturnNoopChoicePrefix | static_cast<uint64_t>(b);
    if (out_choices != nullptr) {
      out_choices->push_back(ChoicePoint{
          .stage = PipelineStage::kStage3Sched2PostReload,
          .choice_id = choice_id,
          .scope = ChoiceScope{.block_indices = {b}},
          .num_alternatives = num_alts,
          .debug_label = absl::StrCat("stage3_early_ret_noop_b", b),
          .overrides_input_order_guidance = true,
      });
    }
    const auto ait = assignments.find(choice_id);
    const size_t alt = (ait != assignments.end()) ? ait->second : 0;
    if (alt > 0 && alt < num_alts) {
      const int dest_pos = valid_positions[alt - 1];
      std::vector<int> perm(static_cast<size_t>(m));
      std::iota(perm.begin(), perm.end(), 0);
      std::rotate(perm.begin() + dest_pos, perm.begin() + copy_idx, perm.begin() + copy_idx + 1);
      ApplyReorderedSchedRegion(&out_blk, out_region, perm);
    }
  }
}

// Exposes restoration and valid pre-jump placement slots for a
// `sched.c:4803-4821`-deleted `COND_EXPR` diamond noop self-move
// `(set (reg:M cond_reg) (reg:M cond_reg)) (REG_DEAD cond_reg)`.
void ApplyStage3CondExprNoopChoices(RtlControlFlowGraph* out,
                                    const RtlControlFlowGraph& scheduled_cfg,
                                    const CompilationProfile& profile,
                                    const StageAssignments& assignments,
                                    std::vector<ChoicePoint>* out_choices) {
  if (out == nullptr || out->rpo_blocks.size() != scheduled_cfg.rpo_blocks.size()) return;
  const sched_model::MachineModel mm = sched_model::MachineModel::FromProfile(profile);
  RtlControlFlowGraph live_cfg = *out;
  ReconstructRtlLiveness(
      &live_cfg, profile,
      {.reload_completed = true, .update_reg_notes = false, .preserve_phantom_pseudos = false});
  const sched_model::PostReloadStackBounds stack_bounds =
      sched_model::ComputePostReloadStackBounds(*out, mm, &live_cfg);

  auto extract_zero_cmp_hard_reg = [](const RtlExpr& jump_pat, int* out_reg,
                                      RtlMachineMode* out_mode) -> bool {
    if (!jump_pat.IsSet() || jump_pat.SetDest().op != RtlOp::kPc ||
        jump_pat.SetSrc().op != RtlOp::kIfThenElse || jump_pat.SetSrc().children.size() != 3) {
      return false;
    }
    const RtlExpr& cond = jump_pat.SetSrc().children[0];
    if (cond.children.size() != 2) return false;
    const RtlExpr* reg_side = nullptr;
    if (cond.children[0].IsHardReg() && !cond.children[0].IsArgPointerReg() &&
        cond.children[1].IsConstInt() && cond.children[1].int_val == 0) {
      reg_side = &cond.children[0];
    } else if (cond.children[1].IsHardReg() && !cond.children[1].IsArgPointerReg() &&
               cond.children[0].IsConstInt() && cond.children[0].int_val == 0) {
      reg_side = &cond.children[1];
    }
    if (reg_side == nullptr || reg_side->RegNo() < 2 || reg_side->RegNo() >= 64) return false;
    *out_reg = reg_side->RegNo();
    *out_mode = reg_side->mode;
    return true;
  };
  auto block_unconditionally_overwrites_reg = [](const RtlBasicBlock& blk, int regno,
                                                 RtlMachineMode mode) -> bool {
    bool saw_set = false;
    for (const std::string& raw : blk.instructions) {
      auto p = ParsePatternAndNotes(raw);
      if (!p.ok()) return false;
      if (p->pattern.op == RtlOp::kNote || p->pattern.op == RtlOp::kCodeLabel) continue;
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
    if (out_blk.successors.size() != 2) continue;
    const sched_model::ParsedSchedRegion out_region =
        sched_model::ParseBlockForSchedModel(out_blk, b, sched_model::Phase::kSched2);
    const int m_orig = static_cast<int>(out_region.sched_block.size());
    if (!out_region.valid || m_orig <= 2 || out_region.has_mid_block_loop_barrier) continue;
    const sched_model::Insn& tail_insn = out_region.sched_block.back();
    int cond_reg = -1;
    RtlMachineMode cond_mode = RtlMachineMode::kNone;
    if (tail_insn.kind != sched_model::Insn::Kind::kJump ||
        !extract_zero_cmp_hard_reg(tail_insn.pn.pattern, &cond_reg, &cond_mode)) {
      continue;
    }
    const size_t s0 = out_blk.successors[0];
    const size_t s1 = out_blk.successors[1];
    auto is_diamond_pair = [&](size_t fall_id, size_t merge_id) -> bool {
      if (fall_id >= out->rpo_blocks.size() || merge_id >= out->rpo_blocks.size()) return false;
      const RtlBasicBlock& fall_blk = out->rpo_blocks[fall_id];
      if (fall_blk.successors.size() != 1 || fall_blk.successors[0] != merge_id) return false;
      const auto live_it =
          live_cfg.sideband.basic_block_live_at_start.find(static_cast<int>(merge_id));
      if (live_it == live_cfg.sideband.basic_block_live_at_start.end() ||
          !live_it->second.contains(cond_reg)) {
        return false;
      }
      return block_unconditionally_overwrites_reg(fall_blk, cond_reg, cond_mode);
    };
    if (!is_diamond_pair(s0, s1) && !is_diamond_pair(s1, s0)) continue;

    const sched_model::PostReloadBodyBounds bounds =
        sched_model::FindPostReloadBodyBounds(out_region.sched_block, b);
    if (bounds.epilogue_begin - bounds.prologue_end <= 2) continue;

    // Collect valid insertion positions: right before `tail_insn` (`m_orig - 1`)
    // first, followed by earlier positions not crossing `cond_reg` accesses.
    const int nr = std::max(1, mm.HardRegNRegs(cond_reg, cond_mode));
    std::vector<int> insert_before_sched_idx = {m_orig - 1};
    for (int k = m_orig - 2; k >= bounds.prologue_end; --k) {
      const sched_model::Insn& ki = out_region.sched_block[static_cast<size_t>(k)];
      if (ki.kind == sched_model::Insn::Kind::kCall || ki.kind == sched_model::Insn::Kind::kJump ||
          sched_model::detail::PatternReadsHardRegSpan(ki.pn.pattern, cond_reg, nr, mm) ||
          sched_model::detail::PatternDefinesHardRegSpan(ki.pn.pattern, cond_reg, nr, mm)) {
        break;
      }
      if (!SplitsAdjacentReloadPairAtBoundary(out_region.sched_block, k, bounds.prologue_end,
                                              bounds.epilogue_begin, {}, mm, stack_bounds)) {
        insert_before_sched_idx.push_back(k);
        if (insert_before_sched_idx.size() >= kMaxStage3NoopSlotAlts) break;
      }
    }
    // Emit a fixed `1 + kMaxStage3NoopSlotAlts` alternative count so
    // `num_alternatives` stays strictly invariant across Stage 3 input-order
    // guidance, allowing guidance to co-operate with `COND_EXPR` noop insertion.
    const size_t num_alts = 1 + kMaxStage3NoopSlotAlts;
    const uint64_t choice_id = kStage3CondExprNoopChoicePrefix | static_cast<uint64_t>(b);
    if (out_choices != nullptr) {
      out_choices->push_back(ChoicePoint{
          .stage = PipelineStage::kStage3Sched2PostReload,
          .choice_id = choice_id,
          .scope = ChoiceScope{.block_indices = {b}},
          .num_alternatives = num_alts,
          .debug_label = absl::StrCat("stage3_cond_expr_noop_b", b),
      });
    }
    const auto ait = assignments.find(choice_id);
    const size_t alt = (ait != assignments.end()) ? ait->second : 0;
    if (alt > 0 && alt < num_alts) {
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
      const int target_sched_idx =
          insert_before_sched_idx[std::min(alt - 1, insert_before_sched_idx.size() - 1)];
      const size_t ins_orig_idx =
          out_region.sched_orig_indices[static_cast<size_t>(target_sched_idx)];
      if (out_blk.rtl_insns.size() != out_blk.instructions.size()) {
        out_blk.SyncRtlInsnsFromInstructions();
      }
      out_blk.instructions.insert(out_blk.instructions.begin() + ins_orig_idx, noop_str);
      RtlInsn noop_rinsn;
      noop_rinsn.canonical_pattern = noop_str;
      noop_rinsn.is_synthetic_rtl_expansion = true;
      out_blk.rtl_insns.insert(out_blk.rtl_insns.begin() + ins_orig_idx, std::move(noop_rinsn));
    }
  }
}

// Mirrors `optabs.c:2507-2524` (`emit_no_conflict_block`), `expr.c:940-985`
// (`convert_move`), and `flow.c:957-969`: infers the `REG_EQUAL` expression
// attached to a closing `(set (reg:DI target_dh) (reg:DI target_dh))
// (REG_RETVAL)` self-move from its `subreg:SI 1` / `subreg:SI 0` writes in
// `(lc_idx, last_idx]`. Without `REG_EQUAL`, `flow.c:957-969` deletes the
// self-move unconditionally.
std::optional<RtlExpr> InferNoConflictDiRetvalRegEqual(absl::Span<const sched_model::Insn> block,
                                                       int lc_idx, int last_idx, int target_dh,
                                                       const RtlControlFlowGraph* cfg = nullptr,
                                                       size_t block_idx = 0) {
  const RtlExpr* word1_src = nullptr;
  const RtlExpr* word0_src = nullptr;
  int word1_idx = -1;
  int word0_idx = -1;
  for (int k = lc_idx + 1; k <= last_idx && k < static_cast<int>(block.size()); ++k) {
    const RtlExpr& pat = block[static_cast<size_t>(k)].pn.pattern;
    if (!pat.IsSet() || pat.children.size() != 2 || pat.SetDest().op != RtlOp::kSubreg ||
        pat.SetDest().mode != RtlMachineMode::kSi || pat.SetDest().children.empty() ||
        !pat.SetDest().children[0].IsReg() ||
        pat.SetDest().children[0].mode != RtlMachineMode::kDi ||
        pat.SetDest().children[0].RegNo() != target_dh) {
      continue;
    }
    if (pat.SetDest().int_val == 1 && word1_src == nullptr) {
      word1_src = &pat.SetSrc();
      word1_idx = k;
    } else if (pat.SetDest().int_val == 0 && word0_src == nullptr) {
      word0_src = &pat.SetSrc();
      word0_idx = k;
    }
  }
  if (word1_src == nullptr || word0_src == nullptr || word1_idx < 0 || word0_idx < 0) {
    return std::nullopt;
  }
  auto is_zero_fill = [](const RtlExpr& e) { return e.IsConstInt() && e.int_val == 0; };
  auto is_sign_fill = [](const RtlExpr& e) {
    return e.op == RtlOp::kAshiftrt && e.children.size() == 2 && e.children[0].IsReg() &&
           e.children[0].mode == RtlMachineMode::kSi && e.children[1].IsConstInt() &&
           e.children[1].int_val == 31;
  };
  auto is_trackable_word0_carrier = [](const RtlExpr& e) {
    return (e.IsReg() && !e.IsArgPointerReg() && e.mode == RtlMachineMode::kSi) ||
           (e.IsMem() && e.mode == RtlMachineMode::kSi && !e.flags.volatil);
  };
  // Mirrors `sched.c` / `reload1.c` stack-frame non-aliasing: when no insn in
  // `cfg` computes a `$sp` pointer outside `MEM` addresses or `$sp` updates
  // (and no frame pointer aliases stack slots), a `$sp + off` stack slot only
  // aliases overlapping `$sp + off'` stores.
  bool sp_addr_taken = (cfg == nullptr || cfg->sideband.frame_pointer_needed);
  if (cfg != nullptr) {
    for (const RtlBasicBlock& blk : cfg->rpo_blocks) {
      for (const std::string& raw : blk.instructions) {
        auto parsed = ParsePatternAndNotes(raw);
        if (!parsed.ok()) {
          sp_addr_taken = true;
          break;
        }
        const RtlExpr& p = parsed->pattern;
        if (!p.IsSet() || p.children.size() != 2) continue;
        if (p.SetDest().IsHardReg() && p.SetDest().RegNo() == kMipsSpRegno) continue;
        if (p.SetSrc().ContainsReg(kMipsSpRegno) && !p.SetSrc().IsMem()) {
          sp_addr_taken = true;
          break;
        }
      }
      if (sp_addr_taken) break;
    }
  }
  auto expr_overwrites_carrier = [sp_addr_taken](const RtlExpr& pat, const RtlExpr& carrier) {
    int cbase = -1;
    int64_t coff = 0, csz = 0;
    const bool carrier_is_unaliased_sp_slot =
        !sp_addr_taken && carrier.IsMem() &&
        ExtractStackBaseDispMem(carrier, &cbase, &coff, &csz) && cbase == kMipsSpRegno;
    auto writes_dst = [&](const RtlExpr& raw) {
      const RtlExpr& dst =
          (raw.op == RtlOp::kSubreg && !raw.children.empty()) ? raw.children[0] : raw;
      if (carrier.IsReg()) {
        if (!dst.IsReg() || dst.IsArgPointerReg()) return false;
        const int cr = carrier.RegNo(), dr = dst.RegNo();
        const int span = (dr < kMipsFirstPseudoRegister &&
                          (dst.mode == RtlMachineMode::kDi || dst.mode == RtlMachineMode::kDf))
                             ? 2
                             : 1;
        return cr >= dr && cr < dr + span;
      }
      if (dst.IsMem()) {
        if (carrier_is_unaliased_sp_slot) {
          int dbase = -1;
          int64_t doff = 0, dsz = 0;
          if (!ExtractStackBaseDispMem(dst, &dbase, &doff, &dsz) || dbase != kMipsSpRegno) {
            return false;
          }
          return !(doff + dsz <= coff || coff + csz <= doff);
        }
        return true;
      }
      return dst.IsReg() && !dst.IsArgPointerReg() && carrier.ContainsReg(dst.RegNo());
    };
    auto check_arm = [&](const RtlExpr& e) {
      if (e.IsSet() && e.children.size() == 2) return writes_dst(e.SetDest());
      if (e.op == RtlOp::kClobber && !e.children.empty()) return writes_dst(e.children[0]);
      return false;
    };
    if (pat.op == RtlOp::kParallel) {
      return std::any_of(pat.children.begin(), pat.children.end(), check_arm);
    }
    return check_arm(pat);
  };
  // Follow reaching defs in `block` (<= 3 hops, e.g. `ashiftrt 31 -> reg ->
  // spill mem -> reg -> subreg 0`) so plain `REG`/`MEM` only match when proven
  // to carry `(const_int 0)` or `(ashiftrt 31)`.
  RtlExpr resolved_word0 = *word0_src;
  int cur_idx = word0_idx;
  bool blocked_in_block = false;
  for (int hop = 0; hop < 3 && !is_zero_fill(resolved_word0) && !is_sign_fill(resolved_word0) &&
                    is_trackable_word0_carrier(resolved_word0);
       ++hop) {
    bool found_def = false;
    for (int k = cur_idx - 1; k >= 0; --k) {
      const sched_model::Insn& ki = block[static_cast<size_t>(k)];
      const RtlExpr& kp = ki.pn.pattern;
      if (kp.op == RtlOp::kNote || kp.op == RtlOp::kUse) continue;
      if (ki.kind == sched_model::Insn::Kind::kCall || ki.kind == sched_model::Insn::Kind::kJump ||
          kp.op == RtlOp::kReturn || kp.op == RtlOp::kSequence) {
        blocked_in_block = true;
        break;
      }
      if (kp.IsSet() && kp.children.size() == 2 && kp.SetDest() == resolved_word0) {
        resolved_word0 = kp.SetSrc();
        cur_idx = k;
        found_def = true;
        break;
      }
      if (expr_overwrites_carrier(kp, resolved_word0)) {
        blocked_in_block = true;
        break;
      }
    }
    if (!found_def) break;
  }
  // Mirrors `loop.c` invariant hoisting (`move_movables`): when the sign-fill
  // `(ashiftrt:SI word1_src 31)` or zero-fill `(const_int 0)` was hoisted into
  // a dominating preheader block before `block_idx` and `resolved_word0` is
  // loop-invariant across any enclosing back-edge, resolve it along the unique
  // forward predecessor chain (`<= 4` block hops), also tracking `word1_src`
  // through reload spill/copy chains when `word1_src` is a trackable carrier.
  if (!blocked_in_block && cfg != nullptr && block_idx < cfg->rpo_blocks.size() &&
      !is_zero_fill(resolved_word0) && !is_sign_fill(resolved_word0) &&
      is_trackable_word0_carrier(resolved_word0)) {
    RtlExpr resolved_word1 = *word1_src;
    bool word1_valid = is_trackable_word0_carrier(resolved_word1);
    if (word1_valid) {
      int cur_w1_idx = word1_idx;
      for (int hop = 0; hop < 3 && is_trackable_word0_carrier(resolved_word1); ++hop) {
        bool found_def = false;
        for (int k = cur_w1_idx - 1; k >= 0; --k) {
          const sched_model::Insn& ki = block[static_cast<size_t>(k)];
          const RtlExpr& kp = ki.pn.pattern;
          if (kp.op == RtlOp::kNote || kp.op == RtlOp::kUse) continue;
          if (ki.kind == sched_model::Insn::Kind::kCall ||
              ki.kind == sched_model::Insn::Kind::kJump || kp.op == RtlOp::kReturn ||
              kp.op == RtlOp::kSequence) {
            word1_valid = false;
            break;
          }
          if (kp.IsSet() && kp.children.size() == 2 && kp.SetDest() == resolved_word1) {
            if (is_trackable_word0_carrier(kp.SetSrc())) {
              resolved_word1 = kp.SetSrc();
              cur_w1_idx = k;
              found_def = true;
            } else {
              word1_valid = false;
            }
            break;
          }
          if (expr_overwrites_carrier(kp, resolved_word1)) {
            word1_valid = false;
            break;
          }
        }
        if (!found_def || !word1_valid) break;
      }
    }
    const size_t n_blocks = cfg->rpo_blocks.size();
    const int64_t call_arg_area_end =
        std::max<int64_t>(16, static_cast<int64_t>(cfg->sideband.outgoing_args_size));
    auto call_clobbers_carrier = [sp_addr_taken, call_arg_area_end](const RtlExpr& carrier) {
      if (carrier.IsReg()) {
        return carrier.RegNo() < kMipsFirstPseudoRegister &&
               !((carrier.RegNo() >= 16 && carrier.RegNo() <= 23) || carrier.RegNo() == 30);
      }
      if (carrier.IsMem()) {
        if (sp_addr_taken) return true;
        int cbase = -1;
        int64_t coff = 0, csz = 0;
        if (!ExtractStackBaseDispMem(carrier, &cbase, &coff, &csz) || cbase != kMipsSpRegno) {
          return true;
        }
        return coff < call_arg_area_end;
      }
      return false;
    };
    auto block_overwrites = [&](size_t bi, const RtlExpr& carrier) {
      for (const std::string& raw : cfg->rpo_blocks[bi].instructions) {
        auto parsed = ParsePatternAndNotes(raw);
        if (!parsed.ok()) return true;
        const RtlExpr& pat = parsed->pattern;
        if (pat.op == RtlOp::kNote || pat.op == RtlOp::kUse) continue;
        if (pat.IsCallPattern()) {
          if (call_clobbers_carrier(carrier)) {
            return true;
          }
          continue;
        }
        if (expr_overwrites_carrier(pat, carrier)) return true;
      }
      return false;
    };
    size_t cur_b = block_idx;
    for (int bhop = 0; bhop < 4 && !is_zero_fill(resolved_word0) && !is_sign_fill(resolved_word0) &&
                       is_trackable_word0_carrier(resolved_word0);
         ++bhop) {
      std::vector<size_t> fwd_preds;
      size_t max_back_pred = 0;
      bool has_back_pred = false;
      for (size_t p = 0; p < n_blocks; ++p) {
        const auto& succs = cfg->rpo_blocks[p].successors;
        if (std::find(succs.begin(), succs.end(), cur_b) == succs.end()) continue;
        if (p < cur_b) {
          fwd_preds.push_back(p);
        } else {
          has_back_pred = true;
          max_back_pred = std::max(max_back_pred, p);
        }
      }
      if (fwd_preds.size() != 1) break;
      if (has_back_pred) {
        bool inv = true;
        for (size_t bi = cur_b; bi <= max_back_pred && bi < n_blocks; ++bi) {
          if (block_overwrites(bi, resolved_word0)) {
            inv = false;
            break;
          }
          if (word1_valid && block_overwrites(bi, resolved_word1)) {
            word1_valid = false;
          }
        }
        if (!inv) break;
      }
      cur_b = fwd_preds[0];
      const auto& pinsns = cfg->rpo_blocks[cur_b].instructions;
      bool blocked_pred = false;
      for (size_t rev = pinsns.size(); rev > 0; --rev) {
        auto parsed = ParsePatternAndNotes(pinsns[rev - 1]);
        if (!parsed.ok()) {
          blocked_pred = true;
          break;
        }
        const RtlExpr& kp = parsed->pattern;
        if (kp.op == RtlOp::kNote || kp.op == RtlOp::kUse) continue;
        if (kp.IsCallPattern()) {
          if (call_clobbers_carrier(resolved_word0)) {
            blocked_pred = true;
            break;
          }
          if (word1_valid && call_clobbers_carrier(resolved_word1)) {
            word1_valid = false;
          }
          continue;
        }
        if (kp.IsSet() && kp.children.size() == 2 && kp.SetDest() == resolved_word0) {
          const RtlExpr& src = kp.SetSrc();
          if (is_zero_fill(src) ||
              (is_sign_fill(src) && (src.children[0] == *word1_src ||
                                     (word1_valid && src.children[0] == resolved_word1)))) {
            resolved_word0 = src;
            break;
          }
          if (is_trackable_word0_carrier(src)) {
            resolved_word0 = src;
            continue;
          }
          blocked_pred = true;
          break;
        }
        if (word1_valid && kp.IsSet() && kp.children.size() == 2 &&
            kp.SetDest() == resolved_word1) {
          if (is_trackable_word0_carrier(kp.SetSrc())) {
            resolved_word1 = kp.SetSrc();
          } else {
            word1_valid = false;
          }
        } else if (word1_valid && expr_overwrites_carrier(kp, resolved_word1)) {
          word1_valid = false;
        }
        if (expr_overwrites_carrier(kp, resolved_word0)) {
          blocked_pred = true;
          break;
        }
      }
      if (blocked_pred) break;
    }
  }
  if (is_zero_fill(resolved_word0)) {
    if (word1_src->IsReg() && word1_src->mode == RtlMachineMode::kSi) {
      return RtlExpr::MakeUnary(RtlOp::kZeroExtend, RtlMachineMode::kDi, *word1_src);
    }
    if (word1_src->op == RtlOp::kZeroExtend && word1_src->children.size() == 1) {
      return RtlExpr::MakeUnary(RtlOp::kZeroExtend, RtlMachineMode::kDi, word1_src->children[0]);
    }
    if (word1_src->op == RtlOp::kAnd && word1_src->children.size() == 2 &&
        word1_src->children[0].IsReg() && word1_src->children[0].mode == RtlMachineMode::kSi &&
        word1_src->children[1].IsConstInt() &&
        (word1_src->children[1].int_val == 255 || word1_src->children[1].int_val == 65535)) {
      const RtlMachineMode sub_mode =
          (word1_src->children[1].int_val == 255) ? RtlMachineMode::kQi : RtlMachineMode::kHi;
      return RtlExpr::MakeUnary(RtlOp::kZeroExtend, RtlMachineMode::kDi,
                                RtlExpr::MakeSubreg(sub_mode, word1_src->children[0], 0));
    }
    if (word1_src->IsMem() && word1_src->mode == RtlMachineMode::kSi && !word1_src->flags.volatil) {
      return RtlExpr::MakeUnary(RtlOp::kZeroExtend, RtlMachineMode::kDi, *word1_src);
    }
    return std::nullopt;
  }
  if (!is_sign_fill(resolved_word0)) {
    return std::nullopt;
  }
  if (word1_src->IsReg() && word1_src->mode == RtlMachineMode::kSi) {
    return RtlExpr::MakeUnary(RtlOp::kSignExtend, RtlMachineMode::kDi, *word1_src);
  }
  if (word1_src->op == RtlOp::kAshiftrt && word1_src->children.size() == 2 &&
      word1_src->children[0].IsReg() && word1_src->children[0].mode == RtlMachineMode::kSi &&
      word1_src->children[1].IsConstInt() &&
      (word1_src->children[1].int_val == 16 || word1_src->children[1].int_val == 24)) {
    const RtlMachineMode sub_mode =
        (word1_src->children[1].int_val == 16) ? RtlMachineMode::kHi : RtlMachineMode::kQi;
    return RtlExpr::MakeUnary(RtlOp::kSignExtend, RtlMachineMode::kDi,
                              RtlExpr::MakeSubreg(sub_mode, word1_src->children[0], 0));
  }
  if (word1_src->IsMem() && word1_src->mode == RtlMachineMode::kSi && !word1_src->flags.volatil) {
    return RtlExpr::MakeUnary(RtlOp::kSignExtend, RtlMachineMode::kDi, *word1_src);
  }
  return std::nullopt;
}

// Restores `sched.c:4803-4818`-deleted `(set (reg:DI dh) (reg:DI dh))
// (REG_RETVAL)` self-moves for any unpaired `!gp64` disjoint `no_conflict`
// `(clobber (reg:DI dh)) (REG_LIBCALL)` whenever either:
//   (a) its span falls strictly inside an enclosing paired
//       `REG_LIBCALL(X) .. REG_RETVAL(X)` block, or
//   (b) a `CALL_INSN` or `REG_RETVAL` appears later in the same block or any
//       subsequent block,
// so LIFO `REG_LIBCALL` <-> `REG_RETVAL` pairing (`optabs.c:2485-2526`,
// `local-alloc.c:583, 1317-1352, 2282-2312`, `sched.c:2251`) never misbinds a
// subsequent `REG_RETVAL` or leaks `CONST_CALL_P` onto subsequent calls.
void RestoreNestedUnpairedRegLibcallRetvals(RtlControlFlowGraph* out,
                                            const CompilationProfile& profile) {
  if (out == nullptr) return;
  const sched_model::MachineModel mm = sched_model::MachineModel::FromProfile(profile);
  if (mm.Target64Bit()) return;

  const size_t num_blocks = out->rpo_blocks.size();
  std::vector<bool> block_has_call(num_blocks, false);
  std::vector<bool> block_has_retval(num_blocks, false);
  for (size_t b = 0; b < num_blocks; ++b) {
    for (const std::string& raw : out->rpo_blocks[b].instructions) {
      auto parsed = ParsePatternAndNotes(raw);
      if (!parsed.ok()) continue;
      if (parsed->pattern.IsCallPattern()) {
        block_has_call[b] = true;
      }
      if (std::any_of(parsed->reg_notes.begin(), parsed->reg_notes.end(),
                      [](const RtlRegNote& rn) { return rn.kind == RtlMachineMode::kRegRetval; })) {
        block_has_retval[b] = true;
      }
      if (block_has_call[b] && block_has_retval[b]) break;
    }
  }
  std::vector<bool> later_block_has_call(num_blocks, false);
  std::vector<bool> later_block_has_retval(num_blocks, false);
  bool seen_later_call = false;
  bool seen_later_retval = false;
  for (size_t rev = num_blocks; rev > 0; --rev) {
    const size_t b = rev - 1;
    later_block_has_call[b] = seen_later_call;
    later_block_has_retval[b] = seen_later_retval;
    if (block_has_call[b]) seen_later_call = true;
    if (block_has_retval[b]) seen_later_retval = true;
  }

  const sched_model::RegFacts empty_facts;
  for (size_t b = 0; b < num_blocks; ++b) {
    if (!block_has_call[b] && !block_has_retval[b] && !later_block_has_call[b] &&
        !later_block_has_retval[b]) {
      continue;
    }
    RtlBasicBlock& blk = out->rpo_blocks[b];
    const sched_model::ParsedSchedRegion region =
        sched_model::ParseBlockForSchedModel(blk, b, sched_model::Phase::kSched2);
    const size_t sn = region.sched_block.size();
    if (!region.valid || sn < 3) continue;

    // Collect every paired `(clobber (reg:DI x)) (REG_LIBCALL)` .. `(set (reg:DI x) (reg:DI x))
    // (REG_RETVAL)` range `[lc_i, rv_i]` in `region.sched_block`.
    std::vector<std::pair<size_t, size_t>> paired_ranges;
    for (size_t i = 0; i < sn; ++i) {
      const RtlPatternAndNotes& ipn = region.sched_block[i].pn;
      if (ipn.pattern.op != RtlOp::kClobber || ipn.pattern.children.size() != 1 ||
          !ipn.pattern.children[0].IsHardReg() ||
          ipn.pattern.children[0].mode != RtlMachineMode::kDi ||
          std::none_of(ipn.reg_notes.begin(), ipn.reg_notes.end(), [](const RtlRegNote& rn) {
            return rn.kind == RtlMachineMode::kRegLibcall;
          })) {
        continue;
      }
      const int x = ipn.pattern.children[0].RegNo();
      for (size_t j = i + 1; j < sn; ++j) {
        const RtlPatternAndNotes& jpn = region.sched_block[j].pn;
        if (std::none_of(jpn.reg_notes.begin(), jpn.reg_notes.end(), [](const RtlRegNote& rn) {
              return rn.kind == RtlMachineMode::kRegRetval;
            })) {
          continue;
        }
        if (jpn.pattern.IsSet() && jpn.pattern.children.size() == 2 &&
            jpn.pattern.SetDest().IsHardReg() && jpn.pattern.SetDest().RegNo() == x) {
          paired_ranges.emplace_back(i, j);
          break;
        }
      }
    }

    std::vector<sched_model::Insn> expanded;
    sched_model::RegFacts expanded_facts;
    std::vector<int> exp_to_orig;
    if (!sched_model::detail::TryExpandUnpairedNoConflictRetvalForSched1(
            region.sched_block, empty_facts, &expanded, &expanded_facts, &exp_to_orig,
            /*include_disjoint_extends=*/true)) {
      continue;
    }

    std::vector<bool> later_in_block_has_call(sn, false);
    bool seen_in_block_call = false;
    for (size_t rev = sn; rev > 0; --rev) {
      const size_t k = rev - 1;
      later_in_block_has_call[k] = seen_in_block_call;
      if (region.sched_block[k].kind == sched_model::Insn::Kind::kCall) {
        seen_in_block_call = true;
      }
    }

    // Keep insertions whose corresponding unpaired `REG_LIBCALL` clobber is
    // nested inside a paired `(lc_i, rv_i)` OR followed by any `CALL_INSN`,
    // any unmatched intra-block `REG_RETVAL`, or any subsequent-block
    // `REG_RETVAL` (`gcc_context.cc:3427-3450`).
    std::vector<std::pair<size_t, std::string>> insertions;
    int last_orig = -1;
    for (size_t ei = 0; ei < expanded.size(); ++ei) {
      if (exp_to_orig[ei] >= 0) {
        last_orig = exp_to_orig[ei];
        continue;
      }
      if (last_orig < 0) continue;
      const int target_dh = expanded[ei].pn.pattern.SetDest().RegNo();
      if (target_dh < 0 || target_dh >= kMipsFirstPseudoRegister) continue;
      // Locate the nearest preceding `(clobber (reg:DI target_dh)) (REG_LIBCALL)`.
      int lc_orig = -1;
      for (int k = last_orig; k >= 0; --k) {
        const RtlPatternAndNotes& kpn = region.sched_block[static_cast<size_t>(k)].pn;
        if (kpn.pattern.op == RtlOp::kClobber && kpn.pattern.children.size() == 1 &&
            kpn.pattern.children[0].IsHardReg() && kpn.pattern.children[0].RegNo() == target_dh &&
            std::any_of(kpn.reg_notes.begin(), kpn.reg_notes.end(), [](const RtlRegNote& rn) {
              return rn.kind == RtlMachineMode::kRegLibcall;
            })) {
          lc_orig = k;
          break;
        }
      }
      if (lc_orig < 0) continue;
      bool has_later_unmatched_in_block_retval = false;
      int local_open = 0;
      for (size_t k = static_cast<size_t>(last_orig) + 1; k < sn; ++k) {
        for (const RtlRegNote& rn : region.sched_block[k].pn.reg_notes) {
          if (rn.list_op != RtlOp::kInsnList) continue;
          if (rn.kind == RtlMachineMode::kRegLibcall) {
            ++local_open;
          } else if (rn.kind == RtlMachineMode::kRegRetval) {
            if (local_open > 0) {
              --local_open;
            } else {
              has_later_unmatched_in_block_retval = true;
              break;
            }
          }
        }
        if (has_later_unmatched_in_block_retval) break;
      }
      bool needs_close = later_block_has_call[b] || later_block_has_retval[b] ||
                         later_in_block_has_call[static_cast<size_t>(last_orig)] ||
                         has_later_unmatched_in_block_retval;
      for (const auto& [pi, pj] : paired_ranges) {
        if (static_cast<size_t>(lc_orig) > pi && static_cast<size_t>(last_orig) < pj) {
          needs_close = true;
          break;
        }
      }
      if (!needs_close) continue;
      const size_t ins_pos = region.sched_orig_indices[static_cast<size_t>(last_orig)] + 1;
      RtlExpr reg_dh = RtlExpr::MakeReg(RtlMachineMode::kDi, target_dh);
      RtlPatternAndNotes rv;
      rv.pattern = RtlExpr::MakeSet(reg_dh, reg_dh);
      rv.reg_notes.push_back(RtlRegNote{
          .kind = RtlMachineMode::kRegRetval,
          .list_op = RtlOp::kInsnList,
          .datum = RtlExpr::MakeNil(),
      });
      if (const std::optional<RtlExpr> reg_equal = InferNoConflictDiRetvalRegEqual(
              region.sched_block, lc_orig, last_orig, target_dh, out, b);
          reg_equal.has_value()) {
        rv.reg_notes.push_back(RtlRegNote{
            .kind = RtlMachineMode::kRegEqual,
            .list_op = RtlOp::kExprList,
            .datum = *reg_equal,
        });
      }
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

// Exposes 2-alternative restoration of `sched.c:4803-4818`-deleted synthetic
// `(set (reg:DI dh) (reg:DI dh)) (REG_RETVAL)` self-moves for unpaired
// `!gp64` disjoint `no_conflict` `(clobber (reg:DI dh)) (REG_LIBCALL)` blocks.
void ApplyStage3DisjointRetvalRestoreChoices(RtlControlFlowGraph* out,
                                             const CompilationProfile& profile,
                                             const StageAssignments& assignments,
                                             std::vector<ChoicePoint>* out_choices) {
  if (out == nullptr) return;
  const sched_model::MachineModel mm = sched_model::MachineModel::FromProfile(profile);
  if (mm.Target64Bit()) return;

  const sched_model::RegFacts empty_facts;
  for (size_t b = 0; b < out->rpo_blocks.size(); ++b) {
    RtlBasicBlock& blk = out->rpo_blocks[b];
    const sched_model::ParsedSchedRegion region =
        sched_model::ParseBlockForSchedModel(blk, b, sched_model::Phase::kSched2);
    if (!region.valid || region.sched_block.size() < 3) continue;

    std::vector<sched_model::Insn> expanded;
    sched_model::RegFacts expanded_facts;
    std::vector<int> exp_to_orig;
    if (!sched_model::detail::TryExpandUnpairedNoConflictRetvalForSched1(
            region.sched_block, empty_facts, &expanded, &expanded_facts, &exp_to_orig,
            /*include_disjoint_extends=*/true)) {
      continue;
    }

    std::vector<std::pair<size_t, std::string>> insertions;
    int last_orig = -1;
    for (size_t ei = 0; ei < expanded.size(); ++ei) {
      if (exp_to_orig[ei] >= 0) {
        last_orig = exp_to_orig[ei];
        continue;
      }
      if (last_orig < 0) continue;
      const int target_dh = expanded[ei].pn.pattern.SetDest().RegNo();
      if (target_dh < 0 || target_dh >= kMipsFirstPseudoRegister) continue;
      int lc_orig = -1;
      for (int k = last_orig; k >= 0; --k) {
        const RtlPatternAndNotes& kpn = region.sched_block[static_cast<size_t>(k)].pn;
        if (kpn.pattern.op == RtlOp::kClobber && kpn.pattern.children.size() == 1 &&
            kpn.pattern.children[0].IsHardReg() && kpn.pattern.children[0].RegNo() == target_dh &&
            std::any_of(kpn.reg_notes.begin(), kpn.reg_notes.end(), [](const RtlRegNote& rn) {
              return rn.kind == RtlMachineMode::kRegLibcall;
            })) {
          lc_orig = k;
          break;
        }
      }
      const size_t ins_pos = region.sched_orig_indices[static_cast<size_t>(last_orig)] + 1;
      RtlExpr reg_dh = RtlExpr::MakeReg(RtlMachineMode::kDi, target_dh);
      RtlPatternAndNotes rv;
      rv.pattern = RtlExpr::MakeSet(reg_dh, reg_dh);
      rv.reg_notes.push_back(RtlRegNote{
          .kind = RtlMachineMode::kRegRetval,
          .list_op = RtlOp::kInsnList,
          .datum = RtlExpr::MakeNil(),
      });
      if (lc_orig >= 0) {
        if (const std::optional<RtlExpr> reg_equal =
                InferNoConflictDiRetvalRegEqual(region.sched_block, lc_orig, last_orig, target_dh);
            reg_equal.has_value()) {
          rv.reg_notes.push_back(RtlRegNote{
              .kind = RtlMachineMode::kRegEqual,
              .list_op = RtlOp::kExprList,
              .datum = *reg_equal,
          });
        }
      }
      insertions.emplace_back(ins_pos, rv.ToGccPrintRtlString());
    }
    if (insertions.empty()) continue;

    const uint64_t choice_id = kStage3DisjointRetvalRestorePrefix | static_cast<uint64_t>(b);
    if (out_choices != nullptr) {
      out_choices->push_back(ChoicePoint{
          .stage = PipelineStage::kStage3Sched2PostReload,
          .choice_id = choice_id,
          .scope = ChoiceScope{.block_indices = {b}},
          .num_alternatives = 2,
          .debug_label = absl::StrCat("stage3_disjoint_retval_b", b),
      });
    }
    const auto ait = assignments.find(choice_id);
    if (ait == assignments.end() || ait->second != 1) continue;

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

// Matches synthetic `emit_no_conflict_block` (`optabs.c:2485-2526`) `DImode`
// return-value self-moves `(set (reg:DI dh) (reg:DI dh)) (REG_RETVAL)` without
// `REG_DEAD`, excluding post-libcall return self-moves that carry both
// `REG_DEAD` and `REG_RETVAL` (`optabs.c:2554-2618`).
bool IsNoConflictSynthRetvalDiSelfMove(const RtlPatternAndNotes& pn, int* out_dh) {
  const RtlExpr& pat = pn.pattern;
  if (!pat.IsSet() || !pat.SetDest().IsHardReg() || !pat.SetSrc().IsHardReg() ||
      pat.SetDest().mode != RtlMachineMode::kDi || pat.SetSrc().mode != RtlMachineMode::kDi ||
      pat.SetDest().RegNo() != pat.SetSrc().RegNo()) {
    return false;
  }
  const bool has_retval =
      std::any_of(pn.reg_notes.begin(), pn.reg_notes.end(),
                  [](const RtlRegNote& note) { return note.kind == RtlMachineMode::kRegRetval; });
  const bool has_reg_dead =
      std::any_of(pn.reg_notes.begin(), pn.reg_notes.end(),
                  [](const RtlRegNote& note) { return note.kind == RtlMachineMode::kRegDead; });
  if (!has_retval || has_reg_dead) {
    return false;
  }
  if (out_dh != nullptr) {
    *out_dh = pat.SetDest().RegNo();
  }
  return true;
}

// Matches synthetic pre-`sched2` MIPS O32 call-argument self-moves
// `(set (reg:M hr) (reg:M hr)) (REG_DEAD (reg:M hr))` restored by
// `RestorePreScheduleCallArgNoopMoves` (`calls.c:479`, `sched.c:4803-4821`).
bool IsSynthPreSched2CallArgSelfMove(const RtlPatternAndNotes& pn, int* out_hr) {
  const RtlExpr& pat = pn.pattern;
  if (!pat.IsSet() || !pat.SetDest().IsHardReg() || !pat.SetSrc().IsHardReg() ||
      pat.SetDest().flags.integrated || pat.SetDest().RegNo() != pat.SetSrc().RegNo() ||
      pat.SetDest().mode != pat.SetSrc().mode) {
    return false;
  }
  const int hr = pat.SetDest().RegNo();
  const bool is_o32_arg = (hr >= 4 && hr <= 7) || hr == 44 || hr == 46;
  if (!is_o32_arg) {
    return false;
  }
  bool has_reg_dead = false;
  for (const RtlRegNote& note : pn.reg_notes) {
    if (note.kind == RtlMachineMode::kRegRetval || note.kind == RtlMachineMode::kRegLibcall) {
      return false;
    }
    if (note.kind == RtlMachineMode::kRegDead) {
      has_reg_dead = true;
    }
  }
  if (!has_reg_dead) {
    return false;
  }
  if (out_hr != nullptr) {
    *out_hr = hr;
  }
  return true;
}

bool PatternWritesOrClobbersHardRegSpan(const RtlExpr& expr, int base_hr, int nregs, bool gp64,
                                        bool fp64) {
  auto overlaps_dst = [&](const RtlExpr& dst) {
    const RtlExpr* r = &dst;
    int word_off = 0;
    if (r->op == RtlOp::kSubreg && !r->children.empty()) {
      word_off = static_cast<int>(r->int_val);
      r = &r->children[0];
    }
    if (!r->IsHardReg()) {
      return false;
    }
    const int hr = r->RegNo() + word_off;
    const int nw = std::max(1, MipsHardRegNregs(hr, dst.mode, gp64, fp64));
    return hr < base_hr + nregs && base_hr < hr + nw;
  };
  if ((expr.op == RtlOp::kSet || expr.op == RtlOp::kClobber) && !expr.children.empty()) {
    return overlaps_dst(expr.children[0]);
  }
  if (expr.op == RtlOp::kParallel) {
    for (const RtlExpr& ch : expr.children) {
      if (PatternWritesOrClobbersHardRegSpan(ch, base_hr, nregs, gp64, fp64)) {
        return true;
      }
    }
  }
  return false;
}

// Exposes bounded forward-shift alignment positions for synthetic
// `(set (reg:DI dh) (reg:DI dh)) (REG_RETVAL)` self-moves restored after
// `RestoreSched2PreScheduleDeletedNoopMoves` (`sched.c:4803-4821`).
void ApplyStage3RetvalAlignChoices(RtlControlFlowGraph* out, const CompilationProfile& profile,
                                   const StageAssignments& assignments,
                                   std::vector<ChoicePoint>* out_choices) {
  if (out == nullptr) return;
  const sched_model::MachineModel mm = sched_model::MachineModel::FromProfile(profile);
  const sched_model::PostReloadStackBounds stack_bounds =
      sched_model::ComputePostReloadStackBounds(*out, mm);

  auto is_synth_retval_di_self_move = [](const RtlBasicBlock& blk,
                                         const sched_model::ParsedSchedRegion& region, int si,
                                         int* out_dh) -> bool {
    const size_t orig_idx = region.sched_orig_indices[static_cast<size_t>(si)];
    if (orig_idx >= blk.rtl_insns.size() || !blk.rtl_insns[orig_idx].is_synthetic_rtl_expansion) {
      return false;
    }
    const sched_model::Insn& insn = region.sched_block[static_cast<size_t>(si)];
    if (insn.kind != sched_model::Insn::Kind::kInsn) {
      return false;
    }
    return IsNoConflictSynthRetvalDiSelfMove(insn.pn, out_dh);
  };

  for (size_t b = 0; b < out->rpo_blocks.size(); ++b) {
    // Skip `stage3_retval_align` when a non-zero `stage3_sched2_preimage`
    // choice is active on block `b` (`kStage3BlockPreimageChoicePrefix <
    // kStage3RetvalAlignPrefix`, so `num_alternatives` stays invariant across
    // guidance and higher-`choice_id` flips).
    const uint64_t preimage_choice_id = kStage3BlockPreimageChoicePrefix | static_cast<uint64_t>(b);
    if (const auto pit = assignments.find(preimage_choice_id);
        pit != assignments.end() && pit->second > 0) {
      continue;
    }
    RtlBasicBlock& blk = out->rpo_blocks[b];
    const sched_model::ParsedSchedRegion region =
        sched_model::ParseBlockForSchedModel(blk, b, sched_model::Phase::kSched2);
    const int n = static_cast<int>(region.sched_block.size());
    if (!region.valid || n <= 1) continue;
    const sched_model::PostReloadBodyBounds bounds =
        sched_model::FindPostReloadBodyBounds(region.sched_block, b);
    if (bounds.epilogue_begin - bounds.prologue_end <= 1) continue;

    std::vector<std::pair<int, int>> synth_rvs;  // (sched_idx, dh)
    for (int si = bounds.prologue_end; si < bounds.epilogue_begin; ++si) {
      int dh = -1;
      if (is_synth_retval_di_self_move(blk, region, si, &dh)) {
        synth_rvs.emplace_back(si, dh);
      }
    }
    if (synth_rvs.empty()) continue;

    std::vector<int> multi_cycle_dest_per_rv;
    std::vector<int> first_dest_per_rv;
    std::vector<int> last_dest_per_rv;
    multi_cycle_dest_per_rv.reserve(synth_rvs.size());
    first_dest_per_rv.reserve(synth_rvs.size());
    last_dest_per_rv.reserve(synth_rvs.size());
    for (const auto& [rv_si, dh] : synth_rvs) {
      int first_valid = rv_si + 1;
      int last_valid = rv_si + 1;
      for (int dest_si = rv_si + 2; dest_si <= bounds.epilogue_begin; ++dest_si) {
        const sched_model::Insn& crossed = region.sched_block[static_cast<size_t>(dest_si - 1)];
        const bool crosses_libcall_boundary = std::any_of(
            crossed.pn.reg_notes.begin(), crossed.pn.reg_notes.end(), [](const RtlRegNote& rn) {
              return rn.kind == RtlMachineMode::kRegLibcall ||
                     rn.kind == RtlMachineMode::kRegRetval;
            });
        if (crossed.kind == sched_model::Insn::Kind::kCall ||
            crossed.kind == sched_model::Insn::Kind::kJump || crosses_libcall_boundary ||
            crossed.pn.pattern.ContainsReg(dh) || crossed.pn.pattern.ContainsReg(dh + 1)) {
          break;
        }
        if (dest_si == bounds.epilogue_begin ||
            !SplitsAdjacentReloadPairAtBoundary(region.sched_block, dest_si, bounds.prologue_end,
                                                bounds.epilogue_begin, {rv_si}, mm, stack_bounds)) {
          if (first_valid == rv_si + 1) {
            first_valid = dest_si;
          }
          last_valid = dest_si;
        }
      }
      const bool next_is_multi_cycle =
          first_valid > rv_si + 1 && rv_si + 1 < bounds.epilogue_begin &&
          mm.ResultReadyCost(region.sched_block[static_cast<size_t>(rv_si + 1)].pn,
                             sched_model::Phase::kSched2) > 1;
      multi_cycle_dest_per_rv.push_back(next_is_multi_cycle ? first_valid : rv_si + 1);
      first_dest_per_rv.push_back(first_valid);
      last_dest_per_rv.push_back(last_valid);
    }
    auto build_joint_perm = [&](const std::vector<int>& dests) -> std::vector<int> {
      absl::btree_map<int, std::vector<int>> insert_before;
      absl::btree_set<int> moved;
      for (size_t idx = 0; idx < synth_rvs.size(); ++idx) {
        const int rv_si = synth_rvs[idx].first;
        const int dest_si = dests[idx];
        if (dest_si > rv_si + 1) {
          moved.insert(rv_si);
          insert_before[dest_si].push_back(rv_si);
        }
      }
      std::vector<int> joint;
      joint.reserve(static_cast<size_t>(n));
      for (int si = 0; si <= n; ++si) {
        if (const auto it = insert_before.find(si); it != insert_before.end()) {
          joint.insert(joint.end(), it->second.begin(), it->second.end());
        }
        if (si < n && !moved.contains(si)) joint.push_back(si);
      }
      return (static_cast<int>(joint.size()) == n) ? joint : std::vector<int>{};
    };

    // Emit a fixed `synth_rvs.size()`-dependent alternative count so
    // `num_alternatives` is strictly invariant across Stage 3 input-order
    // guidance. When `synth_rvs.size() == 1`, `multi_cycle` is always identical
    // to either identity or `+1`, so 3 alternatives (`0 = id`, `1 = +1`,
    // `2 = max-valid`) cover all distinct shifts without redundant no-ops.
    const size_t num_alts = (synth_rvs.size() == 1) ? 3u : 4u;
    const uint64_t choice_id = kStage3RetvalAlignPrefix | static_cast<uint64_t>(b);
    if (out_choices != nullptr) {
      out_choices->push_back(ChoicePoint{
          .stage = PipelineStage::kStage3Sched2PostReload,
          .choice_id = choice_id,
          .scope = ChoiceScope{.block_indices = {b}},
          .num_alternatives = num_alts,
          .debug_label = absl::StrCat("stage3_retval_align_b", b),
      });
    }
    const auto ait = assignments.find(choice_id);
    const size_t alt = (ait != assignments.end()) ? ait->second : 0;
    if (alt >= 1 && alt < num_alts) {
      std::vector<int> identity_dest_per_rv;
      identity_dest_per_rv.reserve(synth_rvs.size());
      for (const auto& [rv_si, _] : synth_rvs) {
        identity_dest_per_rv.push_back(rv_si + 1);
      }
      auto dests_for_alt = [&](size_t a) -> const std::vector<int>& {
        if (a == 0) return identity_dest_per_rv;
        if (num_alts == 3u) return (a == 1) ? first_dest_per_rv : last_dest_per_rv;
        return (a == 1) ? multi_cycle_dest_per_rv
                        : ((a == 2) ? first_dest_per_rv : last_dest_per_rv);
      };
      const std::vector<int>& dests = dests_for_alt(alt);
      bool is_duplicate = false;
      for (size_t prev = 0; prev < alt; ++prev) {
        if (dests == dests_for_alt(prev)) {
          is_duplicate = true;
          break;
        }
      }
      if (is_duplicate) {
        continue;
      }
      const std::vector<int> perm = build_joint_perm(dests);
      if (static_cast<int>(perm.size()) == n) {
        ApplyReorderedSchedRegion(&blk, region, perm);
      }
    }
  }
}

// After `RunPostReloadContiguityAndLocalAllocPasses` re-adjoins reload groups,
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
  if (insns.size() < 3) {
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
            (ContainsCallInExpr(insns[k].parsed.pattern) && mm.CallUsed(r))) {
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
  enum class InputReloadKind {
    kStackSpill,
    kMtc1,
    kConstDouble,
    kGprConst,
  };
  struct InputReloadInfo {
    InputReloadKind kind = InputReloadKind::kStackSpill;
    int64_t key = 0;
    int reg = -1;
    RtlMachineMode mode = RtlMachineMode::kNone;
    bool is_mtc1 = false;
  };
  auto extract_input_reload = [&](size_t idx, InputReloadInfo* out_info) {
    const RtlExpr& pat = insns[idx].parsed.pattern;
    if (!pat.IsSet() || !pat.SetDest().IsHardReg() || pat.SetDest().flags.integrated ||
        !insns[idx].parsed.reg_notes.empty()) {
      return false;
    }
    const int r = pat.SetDest().RegNo();
    int base = -1;
    int64_t off = 0, sz = 0;
    if (!proven_spill_offsets.empty() && ExtractStackBaseDispMem(pat.SetSrc(), &base, &off, &sz) &&
        base == expected_base && !pat.SetSrc().flags.in_struct && !pat.SetSrc().flags.unchanging &&
        proven_spill_offsets.contains(off)) {
      *out_info = InputReloadInfo{.kind = InputReloadKind::kStackSpill,
                                  .key = off,
                                  .reg = r,
                                  .mode = pat.SetDest().mode,
                                  .is_mtc1 = false};
      return true;
    }
    if (r >= kMipsFirstFpr && r <= kMipsLastFpr && mm.CallUsed(r) &&
        (pat.SetDest().mode == RtlMachineMode::kSf || pat.SetDest().mode == RtlMachineMode::kDf) &&
        pat.SetSrc().IsHardReg() && pat.SetSrc().mode == pat.SetDest().mode &&
        ((pat.SetSrc().RegNo() >= 2 && pat.SetSrc().RegNo() <= 25) ||
         pat.SetSrc().RegNo() == kMipsFpRegno)) {
      *out_info = InputReloadInfo{.kind = InputReloadKind::kMtc1,
                                  .key = static_cast<int64_t>(pat.SetSrc().RegNo()),
                                  .reg = r,
                                  .mode = pat.SetDest().mode,
                                  .is_mtc1 = true};
      return true;
    }
    if (r >= kMipsFirstFpr && r <= kMipsLastFpr && mm.CallUsed(r) &&
        (pat.SetDest().mode == RtlMachineMode::kSf || pat.SetDest().mode == RtlMachineMode::kDf) &&
        pat.SetSrc().op == RtlOp::kConstDouble) {
      *out_info = InputReloadInfo{.kind = InputReloadKind::kConstDouble,
                                  .key = static_cast<int64_t>(idx),
                                  .reg = r,
                                  .mode = pat.SetDest().mode,
                                  .is_mtc1 = true};
      return true;
    }
    // Mirrors `reload1.c:569, 2271, 6475-6486` (`new_spill_reg`,
    // `emit_reload_insns`) + `config/mips/mips.h:1186-1193`: a note-less
    // rematerialized constant/symbol input reload into any allocatable GPR
    // (`$2..$25`, or `$30` when `!frame_pointer_needed`) is emitted in consumer
    // operand order alongside sibling spill-slot reloads.
    const bool allocatable_gpr =
        (r >= 2 && r <= 25) || (r == kMipsFpRegno && !live_cfg.sideband.frame_pointer_needed);
    if (allocatable_gpr &&
        (pat.SetSrc().IsConstInt() || pat.SetSrc().op == RtlOp::kSymbolRef ||
         pat.SetSrc().op == RtlOp::kLabelRef || pat.SetSrc().op == RtlOp::kConst)) {
      *out_info = InputReloadInfo{.kind = InputReloadKind::kGprConst,
                                  .key = static_cast<int64_t>(idx),
                                  .reg = r,
                                  .mode = pat.SetDest().mode,
                                  .is_mtc1 = false};
      return true;
    }
    return false;
  };

  bool any_changed = false;
  for (size_t i = 0; i + 2 < insns.size(); ++i) {
    InputReloadInfo info0, info1;
    if (!extract_input_reload(i, &info0) || !extract_input_reload(i + 1, &info1) ||
        (info0.kind == info1.kind && info0.key == info1.key)) {
      continue;
    }
    absl::btree_set<int> w0, w1;
    InsertRegSpan(info0.reg, info0.mode, gp64, fp64, &w0);
    InsertRegSpan(info1.reg, info1.mode, gp64, fp64, &w1);
    if (!SetsAreDisjoint(w0, w1)) {
      continue;
    }
    const RtlExpr& cpat = insns[i + 2].parsed.pattern;
    if (ContainsCallInExpr(cpat) || IsJumpOrReturnExpr(cpat) || cpat.op == RtlOp::kUse ||
        cpat.op == RtlOp::kClobber || SetsAreDisjoint(insns[i + 2].read_regs, w0) ||
        SetsAreDisjoint(insns[i + 2].read_regs, w1)) {
      continue;
    }
    // In `reload.c:find_reloads` / `reload1.c:emit_reload_insns`, an input reload
    // that shares its hard register with `SET_DEST` (`recog_operand[0]`, merged
    // with the output reload into reload slot 0) is emitted BEFORE later operand
    // input reloads; never swap it after `i + 1`.
    if (!SetsAreDisjoint(insns[i + 2].write_regs, w0)) {
      continue;
    }
    // A rematerialized constant/symbol GPR input reload (`kGprConst`) never
    // carries `(REG_DEAD r)` on its consumer in MIPS GCC 2.7.2 (`reload1.c:569,
    // 6105-6130`). When `i + 1` is `kGprConst`, also require `insns[i + 2]` not
    // to overwrite `w1`: otherwise an ordinary RMW destination omits `REG_DEAD`
    // in `flow.c` while `is_dead_after` treats `w1` as killed.
    if ((info0.kind == InputReloadKind::kGprConst && HasRegDeadNoteFor(insns[i + 2], info0.reg)) ||
        (info1.kind == InputReloadKind::kGprConst &&
         (HasRegDeadNoteFor(insns[i + 2], info1.reg) ||
          !SetsAreDisjoint(insns[i + 2].write_regs, w1)))) {
      continue;
    }
    const bool ok0 = is_dead_after(i + 2, w0) ||
                     (info0.is_mtc1 && !SetsAreDisjoint(insns[i + 2].write_regs, w1));
    const bool ok1 = is_dead_after(i + 2, w1) ||
                     (info1.is_mtc1 && !SetsAreDisjoint(insns[i + 2].write_regs, w0));
    if (!ok0 || !ok1) {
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
  if (insns.size() < 4 || slots.proven_reload_spill_offsets.empty()) {
    return false;
  }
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
    if (p.op == RtlOp::kSequence || ContainsCallInExpr(p) || IsJumpOrReturnExpr(p)) return true;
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
        crosses_call |= ContainsCallInExpr(insns[m].parsed.pattern);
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
      if (!k_viol.has_value()) {
        continue;
      }
      size_t hoist_to = *k_viol;
      while (hoist_to > body_start && can_cross(hoist_to - 1) &&
             is_same_bank_dead_cand(hoist_to - 1, /*require_lower_free=*/false)) {
        --hoist_to;
      }
      // Do not split `insns[hoist_to]` from an immediately preceding
      // independent input reload of a different spill slot feeding it.
      while (hoist_to > body_start) {
        const size_t prev = hoist_to - 1;
        const RtlExpr& prev_pat = insns[prev].parsed.pattern;
        if (has_dep[prev][prod] || has_dep[prev][st] || is_barrier_insn(insns[prev]) ||
            touches_slot(insns[prev], wide_off, wide_sz) ||
            !SetsAreDisjoint(insns[prev].read_regs, src_words) ||
            !SetsAreDisjoint(insns[prev].write_regs, src_words) || !prev_pat.IsSet() ||
            !prev_pat.SetDest().IsHardReg() || !resolve_spill(prev_pat.SetSrc()).has_value() ||
            SetsAreDisjoint(insns[hoist_to].read_regs, insns[prev].write_regs)) {
          break;
        }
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
  bool has_rmw_combine = false;
  int md_src_reg = -1;
  int nregs = 1;
  int n_refs = 2;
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

int ComputeSpanLocalAllocPriority(int n_refs, size_t pre_span, int nregs) {
  int log2_refs = 0;
  for (int x = n_refs; x > 1; x >>= 1) {
    ++log2_refs;
  }
  const int span_len = std::max(1, static_cast<int>(2 * pre_span));
  return static_cast<int>(
      ((static_cast<double>(log2_refs * n_refs * nregs)) / static_cast<double>(span_len)) *
      10000.0);
}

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

bool IsSpanStructuralBarrierInsn(const ParsedBlockInsn& insn) {
  const RtlExpr& p = insn.parsed.pattern;
  const RtlOp op = p.op;
  if (op == RtlOp::kCodeLabel || op == RtlOp::kBarrier || op == RtlOp::kAddrVec ||
      op == RtlOp::kAddrDiffVec || op == RtlOp::kNote || op == RtlOp::kUse ||
      op == RtlOp::kClobber || op == RtlOp::kSequence || op == RtlOp::kAsmOperands ||
      op == RtlOp::kAsmInput || op == RtlOp::kUnspecVolatile || ContainsCallInExpr(p) ||
      IsJumpOrReturnExpr(p)) {
    return true;
  }
  return std::any_of(
      insn.parsed.reg_notes.begin(), insn.parsed.reg_notes.end(), [](const RtlRegNote& note) {
        return note.kind == RtlMachineMode::kRegLibcall || note.kind == RtlMachineMode::kRegRetval;
      });
}

bool IsSpanNonMovableInsn(const ParsedBlockInsn& insn) {
  return insn.has_side_effects || IsSpanStructuralBarrierInsn(insn);
}

bool IsPlainVolatileMemSetInsn(const ParsedBlockInsn& insn) {
  if (!insn.has_side_effects || IsSpanStructuralBarrierInsn(insn)) return false;
  const RtlExpr& p = insn.parsed.pattern;
  if (!p.IsSet() || p.children.size() != 2 || p.SetDest().op == RtlOp::kPc) return false;
  bool has_other_unsafe = false;
  p.Visit([&](const RtlExpr& node) {
    if (node.op == RtlOp::kUnspec || node.op == RtlOp::kUnspecVolatile ||
        node.op == RtlOp::kUnalignedLoad || node.op == RtlOp::kUnalignedStore ||
        node.op == RtlOp::kAsmInput || node.op == RtlOp::kAsmOperands || node.op == RtlOp::kCall) {
      has_other_unsafe = true;
    }
  });
  return !has_other_unsafe && (insn.reads_mem || insn.writes_mem);
}

// Mirrors `local-alloc.c:2158-2182` (`find_free_reg`, `#ifndef REG_ALLOC_ORDER`
// on MIPS: natural ascending order `0 .. FIRST_PSEUDO_REGISTER - 1`, with
// `FRAME_POINTER_REGNUM` excluded from `local_alloc` candidates): for a
// non-spilled, non-MD, non-call-crossing local span `a` assigned `a.r`, finds
// every lower same-bank aligned reg `cr < a.r` that is completely free across
// `[a.pre_def_idx, a.use_idx]` (and not written at `a.use_idx`). If every such
// `cr` has a post-`a.use_idx` definition `k_cr` before the next structural
// barrier, returns those `k_cr` targets (largest first); if any such `cr` has
// no post-`a.use_idx` definition (so sinking `a.use_idx` could never block it),
// returns empty.
std::vector<size_t> FindMissingEarlierFreeRegTargetsForSpan(
    const DyingUseHardSpan& a, const std::vector<ParsedBlockInsn>& insns,
    const std::vector<HardRegSet>& read_m, const std::vector<HardRegSet>& write_m,
    const std::vector<HardRegSet>& live_before, const std::vector<HardRegSet>& live_after,
    const HardRegSet& block_spill_regs, bool fp64) {
  std::vector<size_t> targets;
  if (a.r < 0 || a.is_md_origin) return targets;
  if (!a.is_fpr && a.r == kMipsFpRegno) return targets;
  const int lo_r = a.is_fpr ? kMipsFirstFpr : 2;
  const int step = (a.is_fpr && !fp64) ? 2 : (a.nregs > 1 ? 2 : 1);
  if (a.r <= lo_r) return targets;
  absl::btree_set<size_t> seen_k;
  for (int cr = lo_r; cr < a.r; cr += step) {
    HardRegSet cw;
    bool valid = true;
    for (int w = 0; w < a.nregs; ++w) {
      const int rw = cr + w;
      if (!(a.is_fpr ? (rw >= kMipsFirstFpr && rw <= kMipsLastFpr) : (rw >= 2 && rw <= 25))) {
        valid = false;
        break;
      }
      cw.SetBit(rw);
    }
    if (!valid || HardRegSetsOverlap(cw, a.words) || HardRegSetsOverlap(cw, block_spill_regs)) {
      continue;
    }
    bool free_across = !HardRegSetsOverlap(write_m[a.pre_def_idx], cw) &&
                       !HardRegSetsOverlap(live_after[a.pre_def_idx], cw) &&
                       !HardRegSetsOverlap(read_m[a.use_idx], cw) &&
                       !HardRegSetsOverlap(write_m[a.use_idx], cw) &&
                       !HardRegSetsOverlap(live_before[a.use_idx], cw);
    for (size_t m = a.pre_def_idx + 1; m < a.use_idx && free_across; ++m) {
      if (HardRegSetsOverlap(read_m[m], cw) || HardRegSetsOverlap(write_m[m], cw) ||
          HardRegSetsOverlap(live_after[m], cw)) {
        free_across = false;
      }
    }
    if (!free_across) continue;
    bool found_later_def = false;
    for (size_t k = a.use_idx + 1; k < insns.size(); ++k) {
      if (IsSpanStructuralBarrierInsn(insns[k])) break;
      if (HardRegSetsOverlap(write_m[k], cw)) {
        if (seen_k.insert(k).second) targets.push_back(k);
        found_later_def = true;
        break;
      }
    }
    if (!found_later_def) {
      return {};
    }
  }
  std::sort(targets.begin(), targets.end(), std::greater<size_t>());
  return targets;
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
        if (ContainsCallInExpr(insns[m].parsed.pattern) || HardRegSetsOverlap(read_m[m], lwords) ||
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
      if (ContainsCallInExpr(insns[m].parsed.pattern)) return;
    }
    DyingUseHardSpan sp{.r = -1,
                        .is_fpr = is_fpr,
                        .is_md_origin = is_md_origin,
                        .md_src_reg = md_src_reg,
                        .nregs = nregs,
                        .n_refs = 2,
                        .mode_bytes = mode_bytes,
                        .spill_offset = mo,
                        .pre_def_idx = pre_def_idx,
                        .def_idx = def_idx,
                        .spill_st_idx = st_idx,
                        .reload_ld_idx = reload_ld_idx,
                        .use_idx = use_idx,
                        .words = {},
                        .spill_st_words = words,
                        .reload_ld_words = reload_ld_words};
    out_spans->push_back(sp);
  };

  std::vector<DyingUseHardSpan> spans;
  for (size_t def_idx = body_start; def_idx + 1 < n; ++def_idx) {
    if (IsSpanStructuralBarrierInsn(insns[def_idx]) ||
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
        if (ContainsCallInExpr(insns[p].parsed.pattern) ||
            IsJumpOrReturnExpr(insns[p].parsed.pattern)) {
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
      int n_refs = 1;
      bool has_rmw_combine = false;
      for (size_t k = def_idx + 1; k < n; ++k) {
        if (ContainsCallInExpr(insns[k].parsed.pattern)) break;
        const bool reads_any = HardRegSetsOverlap(read_m[k], words);
        const bool writes_any = HardRegSetsOverlap(write_m[k], words);
        if (!reads_any && !writes_any) continue;
        if (writes_any) {
          // Mirrors `local-alloc.c:1211-1297, 1722` (`combine_regs`): a same-reg
          // RMW carrying `(REG_DEAD r)` ties the dying pseudo into a single
          // combined `local_alloc` quantity spanning `[def_idx, use_idx]`.
          const RtlExpr& kpat = insns[k].parsed.pattern;
          const HardRegSet k_unused =
              ExtractHardRegNoteMask(insns[k].parsed, RtlMachineMode::kRegUnused, gp64, fp64);
          HardRegSet k_missing = words;
          k_missing.AndCompl(
              ExtractHardRegNoteMask(insns[k].parsed, RtlMachineMode::kRegDead, gp64, fp64));
          const int k_reads = CountSpanHardRegReads(kpat, words, gp64, fp64);
          if (!is_md_reload && reads_any && k_reads > 0 && !IsSpanNonMovableInsn(insns[k]) &&
              kpat.IsSet() && kpat.children.size() == 2 && kpat.SetDest().IsHardReg() &&
              !kpat.SetDest().IsArgPointerReg() && !kpat.SetDest().flags.integrated &&
              kpat.SetDest().RegNo() == r && kpat.SetDest().mode == mode &&
              !kpat.SetSrc().IsHardReg() && !HardRegSetsOverlap(k_unused, words) &&
              k_missing.IsEmpty() && HardRegSetsOverlap(live_after[k], words)) {
            has_rmw_combine = true;
            n_refs += k_reads + 1;
            continue;
          }
          break;
        }
        if (n_refs == 1 &&
            IsProvenSpillMemOpForSpan(insns[k], exp_base, effective_spill_offsets, gp64)) {
          try_match_spilled_span(pre_def_idx, def_idx, k, r, is_fpr, is_md_reload, md_src_reg,
                                 nregs, mode_bytes, words, &spans);
          break;
        }
        const RtlExpr& upat = insns[k].parsed.pattern;
        const bool plain_move = upat.IsSet() && upat.children.size() == 2 &&
                                upat.SetDest().IsHardReg() && upat.SetSrc().IsHardReg();
        const int read_cnt = CountSpanHardRegReads(upat, words, gp64, fp64);
        if (read_cnt <= 0) break;
        n_refs += read_cnt;
        HardRegSet missing = words;
        missing.AndCompl(
            ExtractHardRegNoteMask(insns[k].parsed, RtlMachineMode::kRegDead, gp64, fp64));
        if (HardRegSetsOverlap(live_after[k], words)) {
          // Non-dying intermediate read of a single-def multi-use local web:
          // accumulate `n_refs` until the unique dying use.
          if (plain_move || is_md_reload) break;
          continue;
        }
        if (!IsSpanNonMovableInsn(insns[k]) && !plain_move && missing.IsEmpty() &&
            ((!has_rmw_combine && n_refs == 2) ? read_cnt == 1 : !is_md_reload) &&
            std::none_of(insns.begin() + static_cast<ptrdiff_t>(pre_def_idx + 1),
                         insns.begin() + static_cast<ptrdiff_t>(def_idx),
                         [](const ParsedBlockInsn& insn) {
                           return ContainsCallInExpr(insn.parsed.pattern);
                         })) {
          spans.push_back(DyingUseHardSpan{.r = r,
                                           .is_fpr = is_fpr,
                                           .is_md_origin = is_md_reload,
                                           .has_rmw_combine = has_rmw_combine,
                                           .md_src_reg = md_src_reg,
                                           .nregs = nregs,
                                           .n_refs = n_refs,
                                           .mode_bytes = mode_bytes,
                                           .spill_offset = -1,
                                           .pre_def_idx = pre_def_idx,
                                           .def_idx = def_idx,
                                           .spill_st_idx = std::nullopt,
                                           .reload_ld_idx = std::nullopt,
                                           .use_idx = k,
                                           .words = words,
                                           .spill_st_words = {},
                                           .reload_ld_words = {}});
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
    std::vector<ParsedBlockInsn>* insns_ptr, bool missing_fpr_only = false) {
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
      const bool is_call = ContainsCallInExpr(insns[i].parsed.pattern);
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
      const int pri_a = ComputeSpanLocalAllocPriority(a.n_refs, span_a, a.nregs);
      std::vector<size_t> inv_bs;
      if (!missing_fpr_only && !a.has_rmw_combine && a.n_refs == 2) {
        for (size_t bi = 0; bi < spans.size(); ++bi) {
          const DyingUseHardSpan& bs = spans[bi];
          if (bi == ai || bs.r < 0 || bs.has_rmw_combine || bs.n_refs != 2 ||
              a.is_fpr != bs.is_fpr || a.is_md_origin != bs.is_md_origin ||
              a.md_src_reg != bs.md_src_reg || a.nregs != bs.nregs ||
              a.mode_bytes != bs.mode_bytes || (a.r >= 0 && a.r <= bs.r) ||
              a.use_idx == bs.use_idx || a.pre_def_idx >= bs.use_idx ||
              bs.pre_def_idx >= a.use_idx || HardRegSetsOverlap(a.words, bs.words)) {
            continue;
          }
          const size_t span_b = pre_pos[bs.use_idx] - pre_pos[bs.pre_def_idx];
          const int pri_b = ComputeSpanLocalAllocPriority(bs.n_refs, span_b, bs.nregs);
          if (pri_a < pri_b || (pri_a == pri_b && a.pre_def_idx >= bs.pre_def_idx)) continue;
          if (!b_free_outside(a, bs)) continue;
          if (a.r < 0 && !no_earlier_free_reg_across(a, bs.r)) continue;
          inv_bs.push_back(bi);
        }
      }
      // Only infer missing earlier free-reg interference when the block has no
      // stack spills (`effective_spill_offsets.empty()`): otherwise `reload()`
      // may have evicted a pseudo that originally occupied `cr < a.r` during
      // `local_alloc`, making `cr` appear falsely free post-reload.
      const std::vector<size_t> missing_reg_targets =
          (effective_spill_offsets.empty() && (!missing_fpr_only || a.is_fpr) &&
           (a.has_rmw_combine || !HasEquivOrEqualNote(insns[a.def_idx].parsed)))
              ? FindMissingEarlierFreeRegTargetsForSpan(a, insns, read_m, write_m, live_before,
                                                        live_after, block_spill_regs, fp64)
              : std::vector<size_t>{};
      if (inv_bs.empty() && missing_reg_targets.empty()) continue;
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

      auto dying_non_rmw_mask = [&](size_t idx) {
        HardRegSet d =
            ExtractHardRegNoteMask(insns[idx].parsed, RtlMachineMode::kRegDead, gp64, fp64);
        d.AndCompl(write_m[idx]);
        return d;
      };
      auto try_sink_for_goal = [&](const DyingUseHardSpan* bs_ptr, size_t min_target_k) -> bool {
        const size_t span_b =
            (bs_ptr != nullptr) ? (pre_pos[bs_ptr->use_idx] - pre_pos[bs_ptr->pre_def_idx]) : 0;
        std::vector<size_t> cone = {a.use_idx};
        std::vector<size_t> skipped;
        HardRegSet cone_reads = read_m[a.use_idx];
        HardRegSet cone_writes = write_m[a.use_idx];
        HardRegSet cone_deads = dying_non_rmw_mask(a.use_idx);
        bool cone_has_mem = insns[a.use_idx].reads_mem || insns[a.use_idx].writes_mem;
        std::vector<std::pair<int64_t, int64_t>> cone_stack_reads;
        CollectStackBaseReadMemRanges(insns[a.use_idx].parsed.pattern, exp_base, &cone_stack_reads);
        size_t skipped_pre = 0;
        size_t cone_pre_before_b =
            (bs_ptr != nullptr && bs_ptr->use_idx > a.use_idx && counts[a.use_idx]) ? 1 : 0;
        bool target_skipped = false;

        for (size_t k = a.use_idx + 1; k < n; ++k) {
          const bool k_plain_vol = IsPlainVolatileMemSetInsn(insns[k]);
          if (IsSpanStructuralBarrierInsn(insns[k]) ||
              (insns[k].has_side_effects && (!k_plain_vol || cone_has_mem))) {
            break;
          }
          const bool dep = k_plain_vol ? (HardRegSetsOverlap(cone_writes, read_m[k]) ||
                                          HardRegSetsOverlap(cone_writes, write_m[k]) ||
                                          HardRegSetsOverlap(cone_reads, write_m[k]))
                                       : std::any_of(cone.begin(), cone.end(),
                                                     [&](size_t c) { return has_dep[c][k]; });
          const HardRegSet k_deads =
              ExtractHardRegNoteMask(insns[k].parsed, RtlMachineMode::kRegDead, gp64, fp64);
          const HardRegSet k_true_deads = dying_non_rmw_mask(k);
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
            if (k_plain_vol || (bs_ptr != nullptr && k == bs_ptr->use_idx) ||
                (bs_ptr == nullptr && k == min_target_k) || cone.size() >= 4) {
              break;
            }
            cone.push_back(k);
            cone_reads.Ior(read_m[k]);
            cone_writes.Ior(write_m[k]);
            cone_deads.Ior(k_true_deads);
            cone_has_mem = cone_has_mem || insns[k].reads_mem || insns[k].writes_mem;
            CollectStackBaseReadMemRanges(insns[k].parsed.pattern, exp_base, &cone_stack_reads);
            if (bs_ptr != nullptr && bs_ptr->use_idx > a.use_idx && k < bs_ptr->use_idx &&
                counts[k]) {
              ++cone_pre_before_b;
            }
            continue;
          }
          bool inverts_other_dead = false;
          for (int rs = 2; rs <= kMipsLastFpr && !inverts_other_dead; ++rs) {
            if (!k_true_deads.TestBit(rs) || !live_after[a.use_idx].TestBit(rs)) continue;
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
          if (bs_ptr == nullptr && k >= min_target_k) target_skipped = true;
          bool goal_reached = false;
          if (bs_ptr != nullptr) {
            const size_t new_span_a = span_a + skipped_pre;
            const size_t new_span_b = (bs_ptr->use_idx > a.use_idx && bs_ptr->use_idx <= k)
                                          ? (span_b - cone_pre_before_b)
                                          : span_b;
            const int new_pri_a = ComputeSpanLocalAllocPriority(a.n_refs, new_span_a, a.nregs);
            const int new_pri_b =
                ComputeSpanLocalAllocPriority(bs_ptr->n_refs, new_span_b, bs_ptr->nregs);
            goal_reached = (a.r < 0)
                               ? (new_pri_a < new_pri_b ||
                                  (new_pri_a == new_pri_b && a.pre_def_idx > bs_ptr->pre_def_idx))
                               : (new_pri_a < new_pri_b);
          } else {
            goal_reached = target_skipped;
          }
          if (!goal_reached) {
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
            return true;
          }
        }
        return false;
      };

      for (size_t bi : inv_bs) {
        if (try_sink_for_goal(&spans[bi], /*min_target_k=*/0)) break;
      }
      if (!applied) {
        for (size_t target_k : missing_reg_targets) {
          if (try_sink_for_goal(/*bs_ptr=*/nullptr, target_k)) break;
        }
      }
    }
    if (!applied) break;
  }
  return any_changed;
}

// Symmetric `reload1.c:2229, 4758-4766` cross-bank round-robin invariant
// (`GR_REGS < FP_REGS` in `spill_regs[]`): an `FP_REGS` reload group using
// `min_fp` followed by a `GR_REGS` spill-slot reload (`r_gpr < min_fp` resets
// `last_spill_reg` below `min_fp`) cannot precede an `FP_REGS` reload group
// whose first allocated FP spill register is `r2 > min_fp`. Sink the leading
// `min_fp` group past the intervening GPR spill group when verified.
template <typename VerifyFn>
bool RestoreFpGprFpCrossBankRoundRobinOrder(const RtlControlFlowGraph& cfg, size_t b, bool gp64,
                                            bool fp64,
                                            const absl::btree_set<int64_t>& proven_spill_offsets,
                                            const absl::btree_set<int>& use_pinned_regs,
                                            const sched_model::RegFacts& facts_s2,
                                            const sched_model::MachineModel& mm,
                                            const VerifyFn& verify_cand,
                                            std::vector<ParsedBlockInsn>* insns_ptr) {
  auto& insns = *insns_ptr;
  if (insns.size() < 6 || proven_spill_offsets.empty()) return false;
  const absl::btree_set<int> fp_spills = CollectBlockProvenFpSpillRegs(
      cfg, b, insns, proven_spill_offsets, use_pinned_regs, gp64, fp64);
  if (fp_spills.size() < 2) return false;
  const int min_fp = *fp_spills.begin();
  const int expected_base = cfg.sideband.frame_pointer_needed ? kMipsFpRegno : kMipsSpRegno;
  auto match_fp_in_reg = [&](const ParsedBlockInsn& insn) -> int {
    const RtlExpr& pat = insn.parsed.pattern;
    if (!pat.IsSet() || !pat.SetDest().IsHardReg() || pat.SetDest().flags.integrated ||
        !insn.parsed.reg_notes.empty()) {
      return -1;
    }
    const int r = pat.SetDest().RegNo();
    if (!fp_spills.contains(r)) return -1;
    const RtlExpr& src = pat.SetSrc();
    if (src.op == RtlOp::kConstDouble) return r;
    if (src.IsHardReg() && src.RegNo() >= 2 && src.RegNo() < kMipsFirstFpr &&
        src.mode == pat.SetDest().mode) {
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
  auto is_gpr_spill_load = [&](const ParsedBlockInsn& insn) -> bool {
    const RtlExpr& pat = insn.parsed.pattern;
    if (!pat.IsSet() || !pat.SetDest().IsHardReg() || !insn.parsed.reg_notes.empty()) return false;
    const int r = pat.SetDest().RegNo();
    if (r < 2 || r >= kMipsFirstFpr || use_pinned_regs.contains(r)) return false;
    int base = -1;
    int64_t off = 0, sz = 0;
    return ExtractStackBaseDispMem(pat.SetSrc(), &base, &off, &sz) && base == expected_base &&
           ResolveProvenBigEndianSpillOffset(off, sz, proven_spill_offsets, gp64).has_value();
  };
  auto is_fp_out_mv = [&](const ParsedBlockInsn& insn, int fpr) -> bool {
    const RtlExpr& pat = insn.parsed.pattern;
    if (!pat.IsSet() || !pat.SetSrc().IsHardReg() || pat.SetSrc().RegNo() != fpr) return false;
    if (pat.SetDest().IsHardReg() && pat.SetDest().RegNo() >= 2 &&
        pat.SetDest().RegNo() < kMipsFirstFpr) {
      return true;
    }
    int base = -1;
    int64_t off = 0, sz = 0;
    return ExtractStackBaseDispMem(pat.SetDest(), &base, &off, &sz) && base == expected_base &&
           ResolveProvenBigEndianSpillOffset(off, sz, proven_spill_offsets, gp64).has_value();
  };
  std::vector<std::vector<bool>> has_dep = BuildSched2HazardMatrix(insns, facts_s2, mm);
  bool any_changed = false;
  for (size_t f1 = 0; f1 + 4 < insns.size(); ++f1) {
    if (match_fp_in_reg(insns[f1]) != min_fp) continue;
    size_t f1_end = f1 + 1;
    if (f1_end < insns.size() &&
        (insns[f1_end].read_regs.contains(min_fp) || insns[f1_end].write_regs.contains(min_fp))) {
      ++f1_end;
      if (f1_end < insns.size() && is_fp_out_mv(insns[f1_end], min_fp)) ++f1_end;
    }
    if (f1_end == f1 + 1 || f1_end >= insns.size()) continue;
    size_t g_last_end = 0;
    int next_fp_r = -1;
    bool aborted = false;
    for (size_t k = f1_end; k < insns.size(); ++k) {
      if (ContainsCallInExpr(insns[k].parsed.pattern) ||
          IsJumpOrReturnExpr(insns[k].parsed.pattern)) {
        aborted = true;
        break;
      }
      if (is_gpr_spill_load(insns[k])) {
        size_t ge = k + 1;
        while (ge < insns.size() && !is_gpr_spill_load(insns[ge]) &&
               match_fp_in_reg(insns[ge]) < 0 && !ContainsCallInExpr(insns[ge].parsed.pattern) &&
               !IsJumpOrReturnExpr(insns[ge].parsed.pattern)) {
          int b2 = -1;
          int64_t o2 = 0, s2 = 0;
          if (insns[ge].parsed.pattern.IsSet() &&
              ExtractStackBaseDispMem(insns[ge].parsed.pattern.SetDest(), &b2, &o2, &s2) &&
              b2 == expected_base &&
              ResolveProvenBigEndianSpillOffset(o2, s2, proven_spill_offsets, gp64).has_value()) {
            ++ge;
            break;
          }
          ++ge;
          if (ge - k >= 4) break;
        }
        g_last_end = ge;
        continue;
      }
      const int fk = match_fp_in_reg(insns[k]);
      if (fk >= 0) {
        if (k + 1 < insns.size() && match_fp_in_reg(insns[k + 1]) >= 0 &&
            match_fp_in_reg(insns[k + 1]) != fk && k + 2 < insns.size()) {
          const int r0 = fk;
          const int r1 = match_fp_in_reg(insns[k + 1]);
          absl::btree_set<int> w0, w1;
          InsertRegSpan(r0, insns[k].parsed.pattern.SetDest().mode, gp64, fp64, &w0);
          InsertRegSpan(r1, insns[k + 1].parsed.pattern.SetDest().mode, gp64, fp64, &w1);
          const int o0 = FirstReadRegPreorderIndex(insns[k + 2].parsed.pattern, w0);
          const int o1 = FirstReadRegPreorderIndex(insns[k + 2].parsed.pattern, w1);
          next_fp_r = (o1 > 0 && (o0 <= 0 || o1 < o0)) ? r1 : r0;
        } else {
          next_fp_r = fk;
        }
        break;
      }
    }
    if (aborted || g_last_end <= f1_end || next_fp_r <= min_fp) continue;
    if (TrySinkRoundRobinGroupPast(f1, f1_end, f1_end, g_last_end, has_dep, verify_cand, &insns)) {
      has_dep = BuildSched2HazardMatrix(insns, facts_s2, mm);
      any_changed = true;
      break;
    }
  }
  return any_changed;
}

struct Stage3RoundRobinCache {
  const sched_model::RegFacts* facts_s2 = nullptr;
  const RtlControlFlowGraph* live_cfg = nullptr;
  const sched_model::PostReloadStackBounds* stack_bounds = nullptr;
  const PostReloadFrameSlotClassification* frame_slots = nullptr;
  const std::vector<std::vector<ParsedBlockInsn>>* base_parsed_blocks = nullptr;
  const std::vector<bool>* base_block_parse_ok = nullptr;
  const absl::btree_set<int>* cfg_proven_fp_spill_regs = nullptr;
  const std::vector<sched_model::ParsedSchedRegion>* target_sched_regions = nullptr;
};

bool ParseBlockIntoParsedBlockInsns(const RtlBasicBlock& blk, bool gp64, bool fp64,
                                    std::vector<ParsedBlockInsn>* out_parsed_blocks,
                                    std::vector<RtlPatternAndNotes>* out_parsed_pn) {
  out_parsed_blocks->clear();
  out_parsed_blocks->reserve(blk.instructions.size());
  if (out_parsed_pn != nullptr) {
    out_parsed_pn->clear();
    out_parsed_pn->reserve(blk.instructions.size());
  }
  for (size_t i = 0; i < blk.instructions.size(); ++i) {
    auto parsed = ParsePatternAndNotes(blk.instructions[i]);
    if (!parsed.ok()) {
      return false;
    }
    std::optional<RtlInsn> orig_insn =
        (i < blk.rtl_insns.size()) ? std::optional<RtlInsn>(blk.rtl_insns[i]) : std::nullopt;
    if (orig_insn.has_value() && orig_insn->has_explicit_call_fusage &&
        !parsed->has_explicit_call_fusage) {
      parsed->has_explicit_call_fusage = true;
      parsed->call_fusage = orig_insn->call_fusage;
    }
    if (out_parsed_pn != nullptr) {
      out_parsed_pn->push_back(*parsed);
    }
    out_parsed_blocks->push_back(BuildParsedBlockInsn(std::move(*parsed), gp64, fp64, orig_insn));
  }
  return true;
}

// Mirrors `reload1.c:657-658, 2331-2361, 6490-6583` (`alter_reg` ascending
// pseudo spill-slot allocation via `function.c:682-686, 703-705`
// `assign_stack_local` + `emit_reload_insns` contiguous output reload) and
// `sched.c:1425-1498, 2385-2429` (`priority`, `rank_for_schedule`): when
// `sched2` delays an adjacent proven reload RMW output-spill pair `(prod, st)`
// carrying `(REG_DEAD src_r)` below one or more higher-offset proven reload
// spill stores `k` (`*koff > *wide_off`) whose slots are also first born in `b`
// with compatible slot size/alignment, hoist `(prod, st)` back into monotonic
// `alter_reg` birth order immediately after the last preceding lower-offset
// spill store whenever exact `Phase::kSched2` forward replay verifies.
template <typename VerifyFn>
bool RestoreSunkRmwOutputSpillOrder(
    const RtlControlFlowGraph& live_cfg, size_t b, bool gp64, bool fp64,
    const PostReloadFrameSlotClassification& slots,
    const std::vector<std::vector<ParsedBlockInsn>>& all_parsed_blocks,
    const std::vector<bool>& block_parse_ok, const sched_model::RegFacts& facts_s2,
    const sched_model::MachineModel& mm, const VerifyFn& verify_cand,
    std::vector<ParsedBlockInsn>* insns_ptr) {
  auto& insns = *insns_ptr;
  if (slots.proven_reload_spill_offsets.empty()) return false;
  for (size_t eb = 0; eb < b; ++eb) {
    if (eb >= all_parsed_blocks.size() || eb >= block_parse_ok.size() || !block_parse_ok[eb]) {
      return false;
    }
  }
  const bool fp_needed = live_cfg.sideband.frame_pointer_needed;
  const int exp_base = fp_needed ? kMipsFpRegno : kMipsSpRegno;
  const size_t body_start =
      (b == 0) ? ScanB0PrologueGprSaves(live_cfg, b, insns, slots.proven_reload_spill_offsets, gp64,
                                        fp64)
                     .body_start
               : 0;
  if (insns.size() <= body_start + 2) return false;
  const size_t b0_body_start =
      (b > 0) ? ScanB0PrologueGprSaves(live_cfg, 0, all_parsed_blocks[0],
                                       slots.proven_reload_spill_offsets, gp64, fp64)
                    .body_start
              : body_start;

  std::vector<std::pair<int64_t, int64_t>> earlier_block_stack_ranges;
  for (size_t eb = 0; eb < b; ++eb) {
    const size_t start_i = (eb == 0) ? b0_body_start : 0;
    for (size_t i = start_i; i < all_parsed_blocks[eb].size(); ++i) {
      CollectStackBaseAllMemRanges(all_parsed_blocks[eb][i].parsed, exp_base,
                                   &earlier_block_stack_ranges);
    }
  }
  auto touched_in_earlier_blocks = [&](int64_t slot_off, int64_t slot_sz) {
    for (const auto& [lo, hi] : earlier_block_stack_ranges) {
      if (slot_off < hi && lo < slot_off + slot_sz) return true;
    }
    return false;
  };
  auto resolve_spill = [&](const RtlExpr& e, int64_t* mo_out = nullptr,
                           int64_t* ms_out = nullptr) -> std::optional<int64_t> {
    int mb = -1;
    int64_t mo = 0, ms = 0;
    if (!ExtractStackBaseDispMem(e, &mb, &mo, &ms) || mb != exp_base) return std::nullopt;
    if (mo_out != nullptr) *mo_out = mo;
    if (ms_out != nullptr) *ms_out = ms;
    const auto wide =
        ResolveProvenBigEndianSpillOffset(mo, ms, slots.proven_reload_spill_offsets, gp64);
    if (!wide.has_value() || slots.caller_save_offsets.contains(mo) ||
        slots.caller_save_offsets.contains(*wide)) {
      return std::nullopt;
    }
    return wide;
  };
  auto spill_store_info = [&](size_t idx, int64_t* sz_out,
                              int64_t* wide_sz_out) -> std::optional<int64_t> {
    const RtlExpr& p = insns[idx].parsed.pattern;
    if (!p.IsSet() || !p.SetSrc().IsHardReg() || p.SetSrc().flags.integrated ||
        p.SetDest().flags.in_struct || p.SetDest().flags.volatil || p.SetDest().flags.unchanging) {
      return std::nullopt;
    }
    int64_t sz = 0;
    const auto wide = resolve_spill(p.SetDest(), nullptr, &sz);
    if (!wide.has_value()) return std::nullopt;
    const int sr = p.SetSrc().RegNo();
    const bool sr_fpr = (sr >= kMipsFirstFpr && sr <= kMipsLastFpr);
    const int sr_nw = std::max(1, mm.HardRegNRegs(sr, p.SetSrc().mode));
    const int64_t unit_sz = sr_fpr ? (fp64 ? 8 : 4) : (gp64 ? 8 : 4);
    if (sz_out != nullptr) *sz_out = sz;
    if (wide_sz_out != nullptr) {
      *wide_sz_out = std::max<int64_t>(sz, static_cast<int64_t>(sr_nw) * unit_sz);
    }
    return wide;
  };
  auto touches_slot = [&](const ParsedBlockInsn& insn, int64_t wide_off, int64_t wide_sz) {
    bool hit = false;
    insn.parsed.pattern.Visit([&](const RtlExpr& n) {
      if (hit) return;
      int64_t mo = 0, ms = 0;
      const auto res = resolve_spill(n, &mo, &ms);
      if (res == wide_off ||
          (res.has_value() && ms > 0 && mo < wide_off + wide_sz && wide_off < mo + ms)) {
        hit = true;
      }
    });
    return hit;
  };
  auto dead_words_of = [&](const ParsedBlockInsn& insn) {
    absl::btree_set<int> out;
    for (const RtlRegNote& n : insn.parsed.reg_notes) {
      if (n.kind == RtlMachineMode::kRegDead && n.datum.IsHardReg() && !n.datum.IsArgPointerReg()) {
        InsertRegSpan(n.datum.RegNo(), n.datum.mode, gp64, fp64, &out);
      }
    }
    return out;
  };
  auto unit_ready = [&](size_t idx) -> int {
    const RtlPatternAndNotes& pn = insns[idx].parsed;
    if (!mm.IsRecognized(pn)) return 1;
    return mm.UnitOf(mm.TypeOf(pn, sched_model::Phase::kSched2), mm.AttrModeOf(pn)).ready;
  };

  bool any_changed = false;
  const size_t max_iters = slots.proven_reload_spill_offsets.size();
  for (size_t iter = 0; iter < max_iters; ++iter) {
    bool applied = false;
    std::optional<std::vector<std::vector<bool>>> has_dep_opt;
    std::vector<int> s2_pri;
    for (size_t st = body_start + 2; st < insns.size() && !applied; ++st) {
      int64_t sz = 0, wide_sz = 0;
      const auto wide_off = spill_store_info(st, &sz, &wide_sz);
      if (!wide_off.has_value() || touched_in_earlier_blocks(*wide_off, wide_sz)) continue;
      const RtlExpr& sp = insns[st].parsed.pattern;
      const int src_r = sp.SetSrc().RegNo();
      const RtlMachineMode src_mode = sp.SetSrc().mode;
      const bool is_fpr = (src_r >= kMipsFirstFpr && src_r <= kMipsLastFpr);
      const bool is_gpr = (src_r >= 2 && src_r <= 25) || (src_r == kMipsFpRegno && !fp_needed);
      if ((!is_gpr && !is_fpr) || HasRegDeadCoveringSpan(insns[st].parsed, src_r, src_mode, mm)) {
        continue;
      }
      absl::btree_set<int> src_words;
      InsertRegSpan(src_r, src_mode, gp64, fp64, &src_words);

      const size_t prod = st - 1;
      const RtlExpr& pp = insns[prod].parsed.pattern;
      if (IsSpanStructuralBarrierInsn(insns[prod]) || IsSpanStructuralBarrierInsn(insns[st]) ||
          touches_slot(insns[prod], *wide_off, wide_sz) || !pp.IsSet() ||
          !pp.SetDest().IsHardReg() || pp.SetDest().flags.integrated || pp.SetSrc().IsReg() ||
          ExprContainsOp(pp.SetSrc(), RtlOp::kMem) ||
          StackSlotModeByteSize(pp.SetDest().mode) < sz) {
        continue;
      }
      absl::btree_set<int> prod_dw;
      InsertRegSpan(pp.SetDest().RegNo(), pp.SetDest().mode, gp64, fp64, &prod_dw);
      if (prod_dw != src_words) continue;
      const bool is_rmw = !SetsAreDisjoint(insns[prod].read_regs, src_words);
      if (!is_rmw || !HasRegDeadCoveringSpan(insns[prod].parsed, src_r, src_mode, mm)) continue;
      bool touched_elsewhere = false;
      for (size_t m = 0; m < insns.size(); ++m) {
        if (m != st && touches_slot(insns[m], *wide_off, wide_sz)) {
          touched_elsewhere = true;
          break;
        }
      }
      if (touched_elsewhere) continue;

      if (!has_dep_opt.has_value()) {
        has_dep_opt = BuildSched2HazardMatrix(insns, facts_s2, mm);
        s2_pri.assign(insns.size(), 1);
        for (size_t x = body_start; x < insns.size(); ++x) {
          const int true_cost = std::max(1, unit_ready(x));
          for (size_t y = x + 1; y < insns.size(); ++y) {
            if (!(*has_dep_opt)[x][y]) continue;
            const int c = !SetsAreDisjoint(insns[x].write_regs, insns[y].read_regs) ? true_cost : 1;
            s2_pri[y] = std::max(s2_pri[y], s2_pri[x] + c - 1);
          }
        }
      }
      const auto& has_dep = *has_dep_opt;
      std::vector<bool> reaches_prod(prod + 1, false);
      reaches_prod[prod] = true;
      bool prod_has_multicycle_anc = (unit_ready(prod) > 1);
      for (size_t rev = prod; rev > body_start; --rev) {
        const size_t anc = rev - 1;
        for (size_t m = anc + 1; m <= prod; ++m) {
          if (reaches_prod[m] && has_dep[anc][m]) {
            reaches_prod[anc] = true;
            break;
          }
        }
        if (reaches_prod[anc] && unit_ready(anc) > 1) prod_has_multicycle_anc = true;
      }

      const absl::btree_set<int> prod_dead = dead_words_of(insns[prod]);
      size_t min_pos = prod;
      while (min_pos > body_start) {
        const size_t k = min_pos - 1;
        const absl::btree_set<int> k_dead = dead_words_of(insns[k]);
        if (has_dep[k][prod] || has_dep[k][st] || IsSpanStructuralBarrierInsn(insns[k]) ||
            touches_slot(insns[k], *wide_off, wide_sz) ||
            !SetsAreDisjoint(insns[k].read_regs, src_words) ||
            !SetsAreDisjoint(insns[k].write_regs, src_words) ||
            !SetsAreDisjoint(insns[k].read_regs, prod_dead) ||
            !SetsAreDisjoint(insns[k].write_regs, insns[prod].read_regs) ||
            !SetsAreDisjoint(k_dead, insns[prod].read_regs)) {
          break;
        }
        --min_pos;
      }
      std::optional<size_t> last_lower_st;
      for (size_t k = min_pos; k < prod; ++k) {
        const auto koff = spill_store_info(k, nullptr, nullptr);
        if (koff.has_value() && *koff < *wide_off) last_lower_st = k;
      }
      const size_t target_pos = last_lower_st.has_value() ? (*last_lower_st + 1) : min_pos;
      if (target_pos < min_pos || target_pos >= prod) continue;

      auto is_valid_inverted_higher_spill = [&](size_t k, int64_t koff, int64_t k_sz,
                                                int64_t k_wide_sz) {
        if (koff <= *wide_off || k_sz != sz || k_wide_sz != wide_sz ||
            touched_in_earlier_blocks(koff, k_wide_sz)) {
          return false;
        }
        for (size_t m = 0; m < k; ++m) {
          if (touches_slot(insns[m], koff, k_wide_sz)) return false;
        }
        absl::btree_set<int> k_src_words;
        const RtlExpr& k_src = insns[k].parsed.pattern.SetSrc();
        InsertRegSpan(k_src.RegNo(), k_src.mode, gp64, fp64, &k_src_words);
        std::optional<size_t> prod_k;
        for (size_t rev = k; rev > body_start; --rev) {
          if (!SetsAreDisjoint(insns[rev - 1].write_regs, k_src_words)) {
            prod_k = rev - 1;
            break;
          }
        }
        if (!prod_k.has_value() || reaches_prod[*prod_k] || has_dep[*prod_k][st]) return false;
        if (*prod_k < target_pos &&
            (!SetsAreDisjoint(insns[*prod_k].read_regs, src_words) ||
             !SetsAreDisjoint(insns[*prod_k].write_regs, src_words) ||
             !SetsAreDisjoint(insns[*prod_k].read_regs, prod_dead) ||
             !SetsAreDisjoint(insns[*prod_k].write_regs, insns[prod].read_regs) ||
             !SetsAreDisjoint(dead_words_of(insns[*prod_k]), insns[prod].read_regs))) {
          return false;
        }
        return prod_has_multicycle_anc || s2_pri[*prod_k] >= s2_pri[prod];
      };
      bool has_inverted_higher_after_target = false;
      for (size_t k = target_pos; k < prod; ++k) {
        int64_t k_sz = 0, k_wide_sz = 0;
        const auto koff = spill_store_info(k, &k_sz, &k_wide_sz);
        if (koff.has_value() && is_valid_inverted_higher_spill(k, *koff, k_sz, k_wide_sz)) {
          has_inverted_higher_after_target = true;
          break;
        }
      }
      if (!has_inverted_higher_after_target) continue;
      std::vector<ParsedBlockInsn> cand;
      cand.reserve(insns.size());
      cand.insert(cand.end(), insns.begin(),
                  insns.begin() + static_cast<std::ptrdiff_t>(target_pos));
      cand.push_back(insns[prod]);
      cand.push_back(insns[st]);
      cand.insert(cand.end(), insns.begin() + static_cast<std::ptrdiff_t>(target_pos),
                  insns.begin() + static_cast<std::ptrdiff_t>(prod));
      cand.insert(cand.end(), insns.begin() + static_cast<std::ptrdiff_t>(st + 1), insns.end());
      if (verify_cand(cand)) {
        insns = std::move(cand);
        any_changed = true;
        applied = true;
      }
    }
    if (!applied) break;
  }
  return any_changed;
}

struct SingleDefLiveOutWebStats {
  size_t def_idx = 0;
  size_t st_idx = 0;
  int hr = -1;
  int64_t spill_off = -1;
  int total_n_refs = 0;
  int other_blocks_live_len = 0;
  int calls_crossed = 0;
  std::optional<size_t> last_prev_touch_idx;
  std::optional<std::pair<size_t, size_t>> earliest_ref_before_b;
};

struct BlockLiveOutAllocnoContext {
  std::vector<SingleDefLiveOutWebStats> leaves;
  std::vector<SingleDefLiveOutWebStats> spills;
  int64_t min_evicted_off = 0;
  bool all_callee_gprs_live_end = true;
};

bool IsPrologueOrEpilogueFrameInsn(size_t bb, size_t idx, size_t b0_body_start, bool fp_needed,
                                   int exp_base, const PostReloadFrameSlotClassification& slots,
                                   const ParsedBlockInsn& insn) {
  if (bb == 0 && idx < b0_body_start) return true;
  const RtlExpr& p = insn.parsed.pattern;
  if (!p.IsSet() || p.children.size() != 2) return false;
  if (p.SetDest().IsHardReg() && p.SetDest().RegNo() == kMipsSpRegno &&
      (!fp_needed || (p.SetSrc().IsHardReg() && p.SetSrc().RegNo() == kMipsFpRegno) ||
       (p.SetSrc().op == RtlOp::kPlus &&
        ExtractStackBaseOffset(p.SetSrc(), kMipsSpRegno).value_or(0) > 0))) {
    return true;
  }
  if (bb == 0 && fp_needed && p.SetDest().IsHardReg() && p.SetDest().RegNo() == kMipsFpRegno &&
      p.SetSrc().IsHardReg() && p.SetSrc().RegNo() == kMipsSpRegno) {
    return true;
  }
  auto is_saved_reg = [](const RtlExpr& r) {
    if (!r.IsHardReg() || r.IsArgPointerReg()) return false;
    const int rn = r.RegNo();
    return IsCalleeSavedPrologueReg(rn) || rn == 31 || (rn >= 52 && rn <= 63);
  };
  auto is_save_mem = [&](const RtlExpr& m) {
    int mb = -1;
    int64_t mo = 0, ms = 0;
    return ExtractStackBaseDispMem(m, &mb, &mo, &ms) && (mb == exp_base || mb == kMipsSpRegno) &&
           slots.prologue_save_offsets.contains(mo);
  };
  return (bb == 0 && is_saved_reg(p.SetSrc()) && is_save_mem(p.SetDest())) ||
         (is_saved_reg(p.SetDest()) && is_save_mem(p.SetSrc()));
}

// Mirrors `reload1.c:657-658, 2362-2401, 3463-3499, 6055-6260`: `reload()`
// assigns stack slots for `reg_renumber == -1` pseudos (`from_reg == -1`)
// before any `spill_hard_reg(regno)` eviction allocates `spill_stack_slot[r]`
// at the top of `proven_reload_spill_offsets`. In a block `b` with `GR_REGS`
// spilling, `spill_hard_reg(r)` evicts all local and global pseudos from `r`,
// leaving only `gen_reload` moves/addresses or output-reload producers.
int64_t ComputeMinEvictedSpillOffsetForBlock(size_t b, size_t b0_body_start, bool fp_needed,
                                             int exp_base, bool gp64, bool has_untouched_gpr,
                                             const PostReloadFrameSlotClassification& slots,
                                             const absl::btree_set<int>& live_end,
                                             const std::vector<ParsedBlockInsn>& insns,
                                             const HardRegSet& live_in_b,
                                             const std::vector<HardRegSet>& live_after_b) {
  if (has_untouched_gpr || slots.proven_reload_spill_offsets.empty()) {
    return std::numeric_limits<int64_t>::max();
  }
  auto is_proven_spill_mem = [&](const RtlExpr& e) {
    int mb = -1;
    int64_t mo = 0, ms = 0;
    if (!ExtractStackBaseDispMem(e, &mb, &mo, &ms) || mb != exp_base) return false;
    const auto wide =
        ResolveProvenBigEndianSpillOffset(mo, ms, slots.proven_reload_spill_offsets, gp64);
    return wide.has_value() && !slots.caller_save_offsets.contains(mo) &&
           !slots.caller_save_offsets.contains(*wide) && !slots.prologue_save_offsets.contains(mo);
  };
  size_t evicted_ub = 0;
  for (int r = 2; r <= kMipsFpRegno; ++r) {
    if (r > 25 && (r != kMipsFpRegno || fp_needed)) continue;
    if (live_end.contains(r) || live_in_b.TestBit(r)) continue;
    bool all_reload_defs = true;
    for (size_t d = 0; d < insns.size(); ++d) {
      if (IsPrologueOrEpilogueFrameInsn(b, d, b0_body_start, fp_needed, exp_base, slots,
                                        insns[d]) ||
          !insns[d].write_regs.contains(r)) {
        continue;
      }
      bool is_output_reload = false;
      for (size_t m = d + 1; m < insns.size(); ++m) {
        if (IsPrologueOrEpilogueFrameInsn(b, m, b0_body_start, fp_needed, exp_base, slots,
                                          insns[m])) {
          continue;
        }
        if (!insns[m].read_regs.contains(r) && !insns[m].write_regs.contains(r)) continue;
        const RtlExpr& mp = insns[m].parsed.pattern;
        is_output_reload = mp.IsSet() && mp.children.size() == 2 && mp.SetSrc().IsHardReg() &&
                           mp.SetSrc().RegNo() == r && is_proven_spill_mem(mp.SetDest()) &&
                           !live_after_b[m].TestBit(r);
        break;
      }
      if (is_output_reload) continue;
      const RtlExpr& dp = insns[d].parsed.pattern;
      bool is_gen_reload = false;
      if (dp.IsSet() && dp.children.size() == 2 && dp.SetDest().IsHardReg() &&
          dp.SetDest().RegNo() == r) {
        const RtlExpr& rhs = dp.SetSrc();
        is_gen_reload =
            rhs.IsReg() || rhs.op == RtlOp::kSubreg || rhs.op == RtlOp::kMem || rhs.IsConstInt() ||
            rhs.op == RtlOp::kConstDouble || rhs.op == RtlOp::kConst || rhs.op == RtlOp::kHigh ||
            rhs.op == RtlOp::kSymbolRef || rhs.op == RtlOp::kLabelRef || rhs.op == RtlOp::kPlus ||
            ((rhs.op == RtlOp::kZeroExtend || rhs.op == RtlOp::kSignExtend) &&
             rhs.children.size() == 1 && rhs.children[0].op == RtlOp::kMem) ||
            (rhs.op == RtlOp::kIor && rhs.children.size() == 2 && rhs.children[0].IsHardReg() &&
             rhs.children[0].RegNo() == r && rhs.children[1].IsConstInt());
      }
      if (!is_gen_reload) {
        all_reload_defs = false;
        break;
      }
    }
    if (all_reload_defs) ++evicted_ub;
  }
  if (evicted_ub == 0) return std::numeric_limits<int64_t>::max();
  if (evicted_ub >= slots.proven_reload_spill_offsets.size()) return 0;
  auto it = slots.proven_reload_spill_offsets.rbegin();
  std::advance(it, evicted_ub - 1);
  return *it;
}

// Mirrors `flow.c:1633-1686, 2067-2074, 2501` (`propagate_block` loop-depth
// `reg_n_refs`, `reg_live_length`, and `reg_n_calls_crossed`) across `live_cfg`
// to reconstruct exact pre-reload `global.c:384-424` allocno statistics for
// single-def, zero-in-block-consumer, live-out, no-copy-preference callee-saved
// GPR ALU leaf webs and proven reload GPR spill-slot webs born in block `b`.
BlockLiveOutAllocnoContext CollectBlockLiveOutAllocnoContext(
    const RtlControlFlowGraph& live_cfg, size_t b, bool gp64, bool fp64,
    const PostReloadFrameSlotClassification& slots,
    const std::vector<std::vector<ParsedBlockInsn>>& all_parsed_blocks,
    const absl::btree_set<int>& live_end, const std::vector<ParsedBlockInsn>& insns,
    size_t body_start, size_t body_end, const sched_model::MachineModel& mm) {
  BlockLiveOutAllocnoContext ctx;
  const size_t n_blocks = all_parsed_blocks.size();
  const bool fp_needed = live_cfg.sideband.frame_pointer_needed;
  const int exp_base = fp_needed ? kMipsFpRegno : kMipsSpRegno;
  for (int r = 16; r <= 23; ++r) {
    if (!live_end.contains(r)) ctx.all_callee_gprs_live_end = false;
  }
  if (!fp_needed && !live_end.contains(kMipsFpRegno)) ctx.all_callee_gprs_live_end = false;
  const size_t b0_body_start =
      (b == 0) ? body_start
               : ScanB0PrologueGprSaves(live_cfg, 0, all_parsed_blocks[0],
                                        slots.proven_reload_spill_offsets, gp64, fp64)
                     .body_start;
  auto resolve_spill = [&](const RtlExpr& e, int64_t* sz_out = nullptr) -> std::optional<int64_t> {
    int mb = -1;
    int64_t mo = 0, ms = 0;
    if (!ExtractStackBaseDispMem(e, &mb, &mo, &ms) || mb != exp_base) return std::nullopt;
    if (sz_out != nullptr) *sz_out = ms;
    const auto wide =
        ResolveProvenBigEndianSpillOffset(mo, ms, slots.proven_reload_spill_offsets, gp64);
    if (!wide.has_value() || slots.caller_save_offsets.contains(mo) ||
        slots.caller_save_offsets.contains(*wide) || slots.prologue_save_offsets.contains(mo)) {
      return std::nullopt;
    }
    return wide;
  };
  auto is_spill_or_caller_save_mem = [&](const RtlExpr& e) {
    int mb = -1;
    int64_t mo = 0, ms = 0;
    if (!ExtractStackBaseDispMem(e, &mb, &mo, &ms) || mb != exp_base) return false;
    return slots.caller_save_offsets.contains(mo) ||
           ResolveProvenBigEndianSpillOffset(mo, ms, slots.proven_reload_spill_offsets, gp64)
               .has_value();
  };
  auto is_counted_pre_reload = [&](size_t bb, size_t idx, const ParsedBlockInsn& insn) {
    if (IsPrologueOrEpilogueFrameInsn(bb, idx, b0_body_start, fp_needed, exp_base, slots, insn)) {
      return false;
    }
    const RtlExpr& p = insn.parsed.pattern;
    const RtlOp op = p.op;
    if (op == RtlOp::kNote || op == RtlOp::kCodeLabel || op == RtlOp::kBarrier ||
        op == RtlOp::kAddrVec || op == RtlOp::kAddrDiffVec ||
        IsMdOutputReloadForSpan(insn, fp_needed, gp64)) {
      return false;
    }
    if (p.IsSet() && p.children.size() == 2 &&
        ((p.SetDest().IsHardReg() && is_spill_or_caller_save_mem(p.SetSrc())) ||
         (p.SetSrc().IsHardReg() && is_spill_or_caller_save_mem(p.SetDest())))) {
      return false;
    }
    return true;
  };
  auto is_plain_reg_copy_from = [](const RtlExpr& pat, int regno) {
    if (!pat.IsSet() || pat.children.size() != 2) return false;
    const RtlExpr* src = &pat.SetSrc();
    if (src->op == RtlOp::kSubreg && !src->children.empty()) src = &src->children[0];
    return src->IsHardReg() && !src->IsArgPointerReg() && src->RegNo() == regno;
  };
  auto is_alu_rhs = [](const RtlExpr& rhs) {
    return !rhs.IsConstInt() && rhs.op != RtlOp::kConstDouble && rhs.op != RtlOp::kConst &&
           rhs.op != RtlOp::kSymbolRef && rhs.op != RtlOp::kLabelRef && !rhs.IsReg() &&
           rhs.op != RtlOp::kSubreg && !ExprContainsOp(rhs, RtlOp::kMem);
  };

  const std::vector<int> blk_loop_depths = ComputeNaturalLoopBlockDepths(live_cfg);
  std::vector<std::vector<int>> pre_idx_of(n_blocks);
  std::vector<int> pre_count(n_blocks, 0);
  HardRegSet ever_touched;
  for (size_t bb = 0; bb < n_blocks; ++bb) {
    const auto& bblk = (bb == b) ? insns : all_parsed_blocks[bb];
    pre_idx_of[bb].assign(bblk.size(), -1);
    int cur = 0;
    for (size_t i = 0; i < bblk.size(); ++i) {
      if (IsPrologueOrEpilogueFrameInsn(bb, i, b0_body_start, fp_needed, exp_base, slots,
                                        bblk[i])) {
        continue;
      }
      for (int r : bblk[i].read_regs) ever_touched.SetBit(r);
      for (int r : bblk[i].write_regs) ever_touched.SetBit(r);
      if (is_counted_pre_reload(bb, i, bblk[i])) pre_idx_of[bb][i] = cur++;
    }
    pre_count[bb] = cur;
  }
  bool has_untouched_gpr = false;
  for (int r = 2; r <= 25; ++r) {
    if (!ever_touched.TestBit(r)) {
      has_untouched_gpr = true;
      break;
    }
  }

  auto propagate_and_finalize = [&](const std::vector<bool>& gen,
                                    const std::vector<int>& last_read_pre, int other_refs,
                                    int in_b_calls, SingleDefLiveOutWebStats* out_stats) -> bool {
    if (other_refs <= 0) return false;
    std::vector<bool> live_in(n_blocks, false), live_out(n_blocks, false);
    bool changed = true;
    while (changed) {
      changed = false;
      for (size_t rev = n_blocks; rev > 0; --rev) {
        const size_t bb = rev - 1;
        bool lo = false;
        for (size_t s : live_cfg.rpo_blocks[bb].successors) {
          if (s < n_blocks && live_in[s]) lo = true;
        }
        for (size_t s : live_cfg.rpo_blocks[bb].addr_vec_targets) {
          if (s < n_blocks && live_in[s]) lo = true;
        }
        const bool li = (bb == b) ? false : (gen[bb] || lo);
        if (lo != live_out[bb] || li != live_in[bb]) {
          live_out[bb] = lo;
          live_in[bb] = li;
          changed = true;
        }
      }
    }
    if (!live_out[b] || (b != 0 && live_in[0])) return false;
    const int b_depth = (b < blk_loop_depths.size()) ? std::max(1, blk_loop_depths[b]) : 1;
    out_stats->total_n_refs = b_depth + other_refs;
    out_stats->other_blocks_live_len = 0;
    out_stats->calls_crossed = in_b_calls;
    for (size_t ob = 0; ob < n_blocks; ++ob) {
      if (ob == b || (!live_out[ob] && !gen[ob])) continue;
      out_stats->other_blocks_live_len += live_out[ob] ? pre_count[ob] : (last_read_pre[ob] + 1);
      for (size_t i = 0; i < all_parsed_blocks[ob].size(); ++i) {
        if (!ContainsCallInExpr(all_parsed_blocks[ob][i].parsed.pattern)) continue;
        if (live_out[ob] || (pre_idx_of[ob][i] >= 0 && pre_idx_of[ob][i] < last_read_pre[ob])) {
          ++out_stats->calls_crossed;
        }
      }
    }
    return true;
  };

  std::vector<HardRegSet> live_after_b(insns.size());
  HardRegSet cur_live_b;
  for (int r : live_end) cur_live_b.SetBit(r);
  for (size_t rev = insns.size(); rev > 0; --rev) {
    const size_t idx = rev - 1;
    live_after_b[idx] = cur_live_b;
    if (IsPrologueOrEpilogueFrameInsn(b, idx, b0_body_start, fp_needed, exp_base, slots,
                                      insns[idx])) {
      continue;
    }
    if (ContainsCallInExpr(insns[idx].parsed.pattern)) {
      for (int r = 0; r < kMipsFirstPseudoRegister; ++r) {
        if (mm.CallUsed(r)) cur_live_b.ClearBit(r);
      }
    }
    for (int r : insns[idx].write_regs) cur_live_b.ClearBit(r);
    for (int r : insns[idx].read_regs) cur_live_b.SetBit(r);
  }
  ctx.min_evicted_off = ComputeMinEvictedSpillOffsetForBlock(
      b, b0_body_start, fp_needed, exp_base, gp64, has_untouched_gpr, slots, live_end, insns,
      cur_live_b, live_after_b);

  for (size_t i = body_start; i < body_end; ++i) {
    if (IsPrologueOrEpilogueFrameInsn(b, i, b0_body_start, fp_needed, exp_base, slots, insns[i]) ||
        IsSpanStructuralBarrierInsn(insns[i]) || HasEquivOrEqualNote(insns[i].parsed)) {
      continue;
    }
    const RtlExpr& p = insns[i].parsed.pattern;
    if (!p.IsSet() || p.children.size() != 2 || !p.SetDest().IsHardReg() ||
        p.SetDest().flags.integrated || !is_alu_rhs(p.SetSrc())) {
      continue;
    }
    const int hr = p.SetDest().RegNo();
    const bool is_callee = (hr >= 16 && hr <= 23) || (hr == kMipsFpRegno && !fp_needed);
    if (!is_callee || mm.HardRegNRegs(hr, p.SetDest().mode) != 1 || !live_end.contains(hr) ||
        cur_live_b.TestBit(hr) || insns[i].read_regs.contains(hr)) {
      continue;
    }
    bool touched_after_i = false;
    std::optional<size_t> last_prev_touch;
    int in_b_calls = 0;
    for (size_t m = body_start; m < insns.size(); ++m) {
      if (m == i || IsPrologueOrEpilogueFrameInsn(b, m, b0_body_start, fp_needed, exp_base, slots,
                                                  insns[m])) {
        continue;
      }
      if (insns[m].read_regs.contains(hr) || insns[m].write_regs.contains(hr)) {
        if (m > i) {
          touched_after_i = true;
          break;
        }
        last_prev_touch = m;
      }
      if (m > i && ContainsCallInExpr(insns[m].parsed.pattern)) ++in_b_calls;
    }
    if (touched_after_i) continue;
    if (last_prev_touch.has_value()) {
      const ParsedBlockInsn& prev = insns[*last_prev_touch];
      const RtlExpr& prev_p = prev.parsed.pattern;
      const bool prev_is_spill_store =
          prev_p.IsSet() && prev_p.children.size() == 2 && prev_p.SetSrc().IsHardReg() &&
          prev_p.SetSrc().RegNo() == hr && resolve_spill(prev_p.SetDest()).has_value();
      if (live_after_b[*last_prev_touch].TestBit(hr) ||
          (!prev_is_spill_store &&
           !HasRegDeadCoveringSpan(prev.parsed, hr, p.SetDest().mode, mm))) {
        continue;
      }
    }

    HardRegSet hr_mask;
    hr_mask.SetBit(hr);
    std::vector<bool> gen(n_blocks, false);
    std::vector<int> last_read_pre(n_blocks, -1);
    int other_refs = 0;
    bool valid_single_def = true;
    SingleDefLiveOutWebStats st{
        .def_idx = i, .st_idx = i, .hr = hr, .last_prev_touch_idx = last_prev_touch};
    for (size_t ob = 0; ob < n_blocks && valid_single_def; ++ob) {
      if (ob == b) continue;
      const int ob_depth = (ob < blk_loop_depths.size()) ? std::max(1, blk_loop_depths[ob]) : 1;
      for (size_t u = 0; u < all_parsed_blocks[ob].size(); ++u) {
        const ParsedBlockInsn& ui = all_parsed_blocks[ob][u];
        if (IsPrologueOrEpilogueFrameInsn(ob, u, b0_body_start, fp_needed, exp_base, slots, ui)) {
          continue;
        }
        if (ui.write_regs.contains(hr)) {
          valid_single_def = false;
          break;
        }
        if (!ui.read_regs.contains(hr)) continue;
        if (pre_idx_of[ob][u] < 0 || is_plain_reg_copy_from(ui.parsed.pattern, hr)) {
          valid_single_def = false;
          break;
        }
        const int rc = CountSpanHardRegReads(ui.parsed.pattern, hr_mask, gp64, fp64);
        if (rc <= 0) {
          valid_single_def = false;
          break;
        }
        other_refs += rc * ob_depth;
        gen[ob] = true;
        last_read_pre[ob] = std::max(last_read_pre[ob], pre_idx_of[ob][u]);
        if (ob < b && !st.earliest_ref_before_b.has_value()) {
          st.earliest_ref_before_b = std::pair<size_t, size_t>{ob, u};
        }
      }
    }
    if (valid_single_def &&
        propagate_and_finalize(gen, last_read_pre, other_refs, in_b_calls, &st)) {
      ctx.leaves.push_back(st);
    }
  }

  const int64_t gpr_word_bytes = gp64 ? 8 : 4;
  for (size_t st_i = body_start + 1; st_i < body_end; ++st_i) {
    if (IsPrologueOrEpilogueFrameInsn(b, st_i, b0_body_start, fp_needed, exp_base, slots,
                                      insns[st_i])) {
      continue;
    }
    const RtlExpr& sp = insns[st_i].parsed.pattern;
    if (!sp.IsSet() || sp.children.size() != 2 || !sp.SetSrc().IsHardReg() ||
        sp.SetSrc().flags.integrated || sp.SetDest().flags.in_struct ||
        sp.SetDest().flags.volatil || sp.SetDest().flags.unchanging) {
      continue;
    }
    int64_t sz = 0;
    const auto woff = resolve_spill(sp.SetDest(), &sz);
    const int tmp_r = sp.SetSrc().RegNo();
    const RtlMachineMode sm = sp.SetSrc().mode;
    const bool is_int_mode = (sm == RtlMachineMode::kQi || sm == RtlMachineMode::kHi ||
                              sm == RtlMachineMode::kSi || (gp64 && sm == RtlMachineMode::kDi));
    if (!woff.has_value() || sz != gpr_word_bytes || !is_int_mode ||
        !IsAllocatableGprForSpan(tmp_r, fp_needed) || mm.HardRegNRegs(tmp_r, sm) != 1 ||
        live_after_b[st_i].TestBit(tmp_r)) {
      continue;
    }
    std::optional<size_t> prod_i;
    for (size_t rev = st_i; rev > body_start; --rev) {
      const size_t p = rev - 1;
      if (IsPrologueOrEpilogueFrameInsn(b, p, b0_body_start, fp_needed, exp_base, slots,
                                        insns[p])) {
        continue;
      }
      if (insns[p].write_regs.contains(tmp_r)) {
        prod_i = p;
        break;
      }
      if (insns[p].read_regs.contains(tmp_r) || IsSpanStructuralBarrierInsn(insns[p])) break;
    }
    if (!prod_i.has_value() || IsSpanStructuralBarrierInsn(insns[*prod_i]) ||
        HasEquivOrEqualNote(insns[*prod_i].parsed)) {
      continue;
    }
    const RtlExpr& pp = insns[*prod_i].parsed.pattern;
    if (!pp.IsSet() || pp.children.size() != 2 || !pp.SetDest().IsHardReg() ||
        pp.SetDest().RegNo() != tmp_r || pp.SetDest().flags.integrated ||
        mm.HardRegNRegs(tmp_r, pp.SetDest().mode) != 1 || !is_alu_rhs(pp.SetSrc()) ||
        (insns[*prod_i].read_regs.contains(tmp_r) &&
         !HasRegDeadCoveringSpan(insns[*prod_i].parsed, tmp_r, sm, mm))) {
      continue;
    }
    bool slot_touched_elsewhere_in_b = false;
    int in_b_calls = 0;
    for (size_t m = 0; m < insns.size(); ++m) {
      if (m > *prod_i && ContainsCallInExpr(insns[m].parsed.pattern)) ++in_b_calls;
      if (m == st_i) continue;
      bool hit = false;
      insns[m].parsed.pattern.Visit([&](const RtlExpr& n) {
        if (!hit && resolve_spill(n) == *woff) hit = true;
      });
      if (hit) {
        slot_touched_elsewhere_in_b = true;
        break;
      }
    }
    if (slot_touched_elsewhere_in_b) continue;

    std::vector<bool> gen(n_blocks, false);
    std::vector<int> last_read_pre(n_blocks, -1);
    int other_refs = 0;
    bool valid_single_def = true;
    SingleDefLiveOutWebStats sw{.def_idx = *prod_i, .st_idx = st_i, .spill_off = *woff};
    for (size_t ob = 0; ob < n_blocks && valid_single_def; ++ob) {
      if (ob == b) continue;
      const auto& bblk = all_parsed_blocks[ob];
      const int ob_depth = (ob < blk_loop_depths.size()) ? std::max(1, blk_loop_depths[ob]) : 1;
      for (size_t ld = 0; ld < bblk.size() && valid_single_def; ++ld) {
        if (IsPrologueOrEpilogueFrameInsn(ob, ld, b0_body_start, fp_needed, exp_base, slots,
                                          bblk[ld])) {
          continue;
        }
        const RtlExpr& lp = bblk[ld].parsed.pattern;
        bool writes_slot = false;
        if (lp.IsSet() && resolve_spill(lp.SetDest()) == *woff) writes_slot = true;
        if (writes_slot) {
          valid_single_def = false;
          break;
        }
        bool has_any_ref = false;
        lp.Visit([&](const RtlExpr& n) {
          if (resolve_spill(n) == *woff) has_any_ref = true;
        });
        if (!has_any_ref) continue;
        if (!lp.IsSet() || lp.children.size() != 2 || !lp.SetDest().IsHardReg() ||
            resolve_spill(lp.SetSrc()) != *woff) {
          valid_single_def = false;
          break;
        }
        const int rl_r = lp.SetDest().RegNo();
        if (mm.HardRegNRegs(rl_r, lp.SetDest().mode) != 1) {
          valid_single_def = false;
          break;
        }
        HardRegSet rl_mask;
        rl_mask.SetBit(rl_r);
        bool saw_consumer = false;
        for (size_t u = ld + 1; u < bblk.size(); ++u) {
          if (IsPrologueOrEpilogueFrameInsn(ob, u, b0_body_start, fp_needed, exp_base, slots,
                                            bblk[u])) {
            continue;
          }
          const bool u_reads = bblk[u].read_regs.contains(rl_r);
          const bool u_writes = bblk[u].write_regs.contains(rl_r);
          if (u_reads) {
            if (pre_idx_of[ob][u] < 0 || is_plain_reg_copy_from(bblk[u].parsed.pattern, rl_r)) {
              valid_single_def = false;
              break;
            }
            const int rc = CountSpanHardRegReads(bblk[u].parsed.pattern, rl_mask, gp64, fp64);
            if (rc <= 0) {
              valid_single_def = false;
              break;
            }
            saw_consumer = true;
            other_refs += rc * ob_depth;
            gen[ob] = true;
            last_read_pre[ob] = std::max(last_read_pre[ob], pre_idx_of[ob][u]);
            if (ob < b && !sw.earliest_ref_before_b.has_value()) {
              sw.earliest_ref_before_b = std::pair<size_t, size_t>{ob, u};
            }
          }
          if (u_writes || HasRegDeadNoteFor(bblk[u], rl_r) ||
              (ContainsCallInExpr(bblk[u].parsed.pattern) && mm.CallUsed(rl_r))) {
            break;
          }
        }
        if (!saw_consumer) valid_single_def = false;
      }
    }
    if (valid_single_def &&
        propagate_and_finalize(gen, last_read_pre, other_refs, in_b_calls, &sw)) {
      ctx.spills.push_back(sw);
    }
  }
  return ctx;
}

// Mirrors `global.c:384-424, 587-608, 922-928, 962-988, 1083-1087`
// (`allocno_compare` priority + natural ascending `find_reg` allocation order),
// `flow.c:1679-1686` (`reg_live_length`), `reload1.c:657-658, 3463-3499,
// 3689-3711`, and `sched.c:1425-1498, 2385-2429`: `reload` turns spilled
// single-def leaves into `priority >= 2` `(prod, st)` pairs while leaving
// unspilled single-def callee-saved GPR ALU leaves at `priority == 1`, so
// `sched2` either hoists early-ready `priority == 1` leaves into upper-block
// stall slots (inflating their `in_b` live length) or sinks `priority == 1`
// leaves below `priority >= 2` reload pairs / higher-numbered leaves
// (shrinking their `in_b` live length). Move a `priority == 1` leaf ONLY when
// its current position in `b` violates `allocno_compare` order against a
// conflicting callee-saved leaf web (`hr_1 < hr_2`) or conflicting `from_reg ==
// -1` spilled GPR web, to a `Phase::kSched2`-verified position reducing total
// violations.
template <typename VerifyFn>
bool RestoreDisplacedLiveOutCalleeSavedLeafOrder(
    const RtlControlFlowGraph& live_cfg, size_t b, bool gp64, bool fp64,
    const PostReloadFrameSlotClassification& slots,
    const std::vector<std::vector<ParsedBlockInsn>>& all_parsed_blocks,
    const std::vector<bool>& block_parse_ok, const absl::btree_set<int>& live_end,
    const sched_model::RegFacts& facts_s2, const sched_model::MachineModel& mm,
    const VerifyFn& verify_cand, std::vector<ParsedBlockInsn>* insns_ptr) {
  auto& insns = *insns_ptr;
  if (live_end.empty() || all_parsed_blocks.size() <= 1 ||
      all_parsed_blocks.size() != live_cfg.rpo_blocks.size()) {
    return false;
  }
  for (size_t bb = 0; bb < all_parsed_blocks.size(); ++bb) {
    if (bb >= block_parse_ok.size() || !block_parse_ok[bb]) return false;
  }
  const bool fp_needed = live_cfg.sideband.frame_pointer_needed;
  const int exp_base = fp_needed ? kMipsFpRegno : kMipsSpRegno;
  const size_t body_start =
      (b == 0) ? ScanB0PrologueGprSaves(live_cfg, b, insns, slots.proven_reload_spill_offsets, gp64,
                                        fp64)
                     .body_start
               : 0;
  const size_t b0_body_start =
      (b == 0) ? body_start
               : ScanB0PrologueGprSaves(live_cfg, 0, all_parsed_blocks[0],
                                        slots.proven_reload_spill_offsets, gp64, fp64)
                     .body_start;
  auto is_spill_or_caller_save_mem = [&](const RtlExpr& e) {
    int mb = -1;
    int64_t mo = 0, ms = 0;
    if (!ExtractStackBaseDispMem(e, &mb, &mo, &ms) || mb != exp_base) return false;
    return slots.caller_save_offsets.contains(mo) ||
           ResolveProvenBigEndianSpillOffset(mo, ms, slots.proven_reload_spill_offsets, gp64)
               .has_value();
  };
  auto counts_in_b = [&](size_t idx, const ParsedBlockInsn& insn) {
    if (IsPrologueOrEpilogueFrameInsn(b, idx, b0_body_start, fp_needed, exp_base, slots, insn)) {
      return false;
    }
    const RtlExpr& p = insn.parsed.pattern;
    const RtlOp op = p.op;
    if (op == RtlOp::kNote || op == RtlOp::kCodeLabel || op == RtlOp::kBarrier ||
        op == RtlOp::kAddrVec || op == RtlOp::kAddrDiffVec ||
        IsMdOutputReloadForSpan(insn, fp_needed, gp64)) {
      return false;
    }
    if (p.IsSet() && p.children.size() == 2 &&
        ((p.SetDest().IsHardReg() && is_spill_or_caller_save_mem(p.SetSrc())) ||
         (p.SetSrc().IsHardReg() && is_spill_or_caller_save_mem(p.SetDest())))) {
      return false;
    }
    return true;
  };
  auto dead_words_of = [&](const ParsedBlockInsn& insn) {
    absl::btree_set<int> out;
    for (const RtlRegNote& n : insn.parsed.reg_notes) {
      if (n.kind == RtlMachineMode::kRegDead && n.datum.IsHardReg() && !n.datum.IsArgPointerReg()) {
        InsertRegSpan(n.datum.RegNo(), n.datum.mode, gp64, fp64, &out);
      }
    }
    return out;
  };
  auto allocno_beats = [](int pri1, std::pair<size_t, size_t> pos1, int pri2,
                          std::pair<size_t, size_t> pos2) {
    return (pri1 != pri2) ? (pri1 > pri2) : (pos1 < pos2);
  };

  bool any_changed = false;
  while (true) {
    size_t body_end = insns.size();
    while (body_end > body_start && IsSpanStructuralBarrierInsn(insns[body_end - 1])) {
      --body_end;
    }
    if (body_end <= body_start + 1) break;
    const BlockLiveOutAllocnoContext ctx =
        CollectBlockLiveOutAllocnoContext(live_cfg, b, gp64, fp64, slots, all_parsed_blocks,
                                          live_end, insns, body_start, body_end, mm);
    if (ctx.leaves.empty() || (ctx.leaves.size() < 2 && ctx.spills.empty())) break;

    auto eval_order = [&](const std::vector<size_t>& perm, std::vector<bool>* need_sink,
                          std::vector<bool>* need_hoist) -> int {
      std::vector<size_t> pos_of(insns.size(), 0);
      std::vector<int> pre_after(perm.size(), 0);
      int suffix_pre = 0;
      for (size_t rev = perm.size(); rev > 0; --rev) {
        const size_t pos = rev - 1;
        pos_of[perm[pos]] = pos;
        pre_after[pos] = suffix_pre;
        if (counts_in_b(pos, insns[perm[pos]])) ++suffix_pre;
      }
      auto key_of = [&](const SingleDefLiveOutWebStats& w) {
        const size_t dpos = pos_of[w.def_idx];
        const int live_len = w.other_blocks_live_len + 1 + pre_after[dpos];
        const int pri = ComputeAllocnoPriority(w.total_n_refs, live_len, 1);
        const auto fpos = w.earliest_ref_before_b.value_or(std::pair<size_t, size_t>{b, dpos});
        return std::make_pair(pri, fpos);
      };
      int violations = 0;
      for (size_t i = 0; i < ctx.leaves.size(); ++i) {
        const auto [pri_i, pos_i] = key_of(ctx.leaves[i]);
        const auto prev_i = ctx.leaves[i].last_prev_touch_idx;
        for (size_t j = 0; j < ctx.leaves.size(); ++j) {
          if (ctx.leaves[i].hr >= ctx.leaves[j].hr) continue;
          if (prev_i.has_value() && pos_of[ctx.leaves[j].def_idx] <= pos_of[*prev_i]) continue;
          const auto [pri_j, pos_j] = key_of(ctx.leaves[j]);
          if (!allocno_beats(pri_i, pos_i, pri_j, pos_j)) {
            ++violations;
            if (need_sink != nullptr) (*need_sink)[i] = true;
            if (need_hoist != nullptr) (*need_hoist)[j] = true;
          }
        }
        for (const SingleDefLiveOutWebStats& sw : ctx.spills) {
          if (prev_i.has_value() && pos_of[sw.def_idx] <= pos_of[*prev_i]) continue;
          const bool spill_competed = (sw.spill_off < ctx.min_evicted_off) ||
                                      (ctx.all_callee_gprs_live_end && sw.calls_crossed > 0 &&
                                       4 * sw.calls_crossed >= sw.total_n_refs);
          if (!spill_competed) continue;
          const auto [pri_s, pos_s] = key_of(sw);
          if (!allocno_beats(pri_i, pos_i, pri_s, pos_s)) {
            ++violations;
            if (need_sink != nullptr) (*need_sink)[i] = true;
          }
        }
      }
      return violations;
    };

    std::vector<size_t> id_perm(insns.size());
    for (size_t i = 0; i < insns.size(); ++i) id_perm[i] = i;
    std::vector<bool> need_sink(ctx.leaves.size(), false);
    std::vector<bool> need_hoist(ctx.leaves.size(), false);
    const int cur_v = eval_order(id_perm, &need_sink, &need_hoist);
    if (cur_v == 0) break;

    absl::btree_set<std::pair<size_t, size_t>> adj_spill_pairs;
    for (const SingleDefLiveOutWebStats& sw : ctx.spills) {
      if (sw.st_idx == sw.def_idx + 1) adj_spill_pairs.insert({sw.def_idx, sw.st_idx});
    }
    const auto has_dep = BuildSched2HazardMatrix(insns, facts_s2, mm);
    auto pair_has_dep = [&](size_t a_orig, size_t b_orig) {
      return (a_orig < b_orig) ? has_dep[a_orig][b_orig] : has_dep[b_orig][a_orig];
    };
    int best_v = cur_v;
    size_t best_disp = insns.size() * 2 + 1;
    std::vector<ParsedBlockInsn> best_cand;

    auto try_commit_perm = [&](const std::vector<size_t>& perm, size_t disp) {
      const int v = eval_order(perm, nullptr, nullptr);
      if (v > best_v || (v == best_v && disp >= best_disp) || v >= cur_v) return;
      std::vector<ParsedBlockInsn> cand;
      cand.reserve(perm.size());
      for (size_t idx : perm) cand.push_back(insns[idx]);
      if (verify_cand(cand)) {
        best_v = v;
        best_disp = disp;
        best_cand = std::move(cand);
      }
    };

    auto for_each_leaf_move = [&](const std::vector<size_t>& base_perm, size_t li, bool do_sink,
                                  bool do_hoist, const auto& on_perm) {
      const SingleDefLiveOutWebStats& mv = ctx.leaves[li];
      size_t src_pos = base_perm.size();
      for (size_t p = 0; p < base_perm.size(); ++p) {
        if (base_perm[p] == mv.def_idx) {
          src_pos = p;
          break;
        }
      }
      if (src_pos < body_start || src_pos >= body_end) return;
      absl::btree_set<int> mv_all = insns[mv.def_idx].read_regs;
      mv_all.insert(mv.hr);
      absl::btree_set<int> mv_write_dead = dead_words_of(insns[mv.def_idx]);
      mv_write_dead.insert(mv.hr);

      if (do_sink) {
        for (size_t k = src_pos + 1; k < body_end; ++k) {
          const size_t ko = base_perm[k];
          if (pair_has_dep(mv.def_idx, ko) || IsSpanStructuralBarrierInsn(insns[ko]) ||
              !SetsAreDisjoint(insns[ko].write_regs, mv_all) ||
              !SetsAreDisjoint(insns[ko].read_regs, mv_write_dead) ||
              !SetsAreDisjoint(dead_words_of(insns[ko]), insns[mv.def_idx].read_regs)) {
            break;
          }
          if (k + 1 < base_perm.size() && adj_spill_pairs.contains({ko, base_perm[k + 1]})) {
            continue;
          }
          std::vector<size_t> perm;
          perm.reserve(base_perm.size());
          for (size_t p = 0; p < src_pos; ++p) perm.push_back(base_perm[p]);
          for (size_t p = src_pos + 1; p <= k; ++p) perm.push_back(base_perm[p]);
          perm.push_back(mv.def_idx);
          for (size_t p = k + 1; p < base_perm.size(); ++p) perm.push_back(base_perm[p]);
          on_perm(perm, k - src_pos);
        }
      }
      if (do_hoist) {
        for (size_t rev = src_pos; rev > body_start; --rev) {
          const size_t k = rev - 1;
          const size_t ko = base_perm[k];
          if (pair_has_dep(ko, mv.def_idx) || IsSpanStructuralBarrierInsn(insns[ko]) ||
              !SetsAreDisjoint(insns[ko].write_regs, mv_all) ||
              !SetsAreDisjoint(insns[ko].read_regs, mv_write_dead) ||
              dead_words_of(insns[ko]).contains(mv.hr)) {
            break;
          }
          if (k > 0 && adj_spill_pairs.contains({base_perm[k - 1], ko})) continue;
          std::vector<size_t> perm;
          perm.reserve(base_perm.size());
          for (size_t p = 0; p < k; ++p) perm.push_back(base_perm[p]);
          perm.push_back(mv.def_idx);
          for (size_t p = k; p < src_pos; ++p) perm.push_back(base_perm[p]);
          for (size_t p = src_pos + 1; p < base_perm.size(); ++p) perm.push_back(base_perm[p]);
          on_perm(perm, src_pos - k);
        }
      }
    };

    for (size_t li = 0; li < ctx.leaves.size(); ++li) {
      for_each_leaf_move(id_perm, li, need_sink[li], need_hoist[li], try_commit_perm);
    }
    if (best_cand.empty()) {
      for (size_t li = 0; li < ctx.leaves.size(); ++li) {
        if (!need_sink[li] && !need_hoist[li]) continue;
        for_each_leaf_move(
            id_perm, li, need_sink[li], need_hoist[li],
            [&](const std::vector<size_t>& perm1, size_t disp1) {
              std::vector<bool> sink2(ctx.leaves.size(), false), hoist2(ctx.leaves.size(), false);
              eval_order(perm1, &sink2, &hoist2);
              for (size_t lj = 0; lj < ctx.leaves.size(); ++lj) {
                if (lj == li || (!sink2[lj] && !hoist2[lj])) continue;
                for_each_leaf_move(perm1, lj, sink2[lj], hoist2[lj],
                                   [&](const std::vector<size_t>& perm2, size_t disp2) {
                                     try_commit_perm(perm2, disp1 + disp2);
                                   });
              }
            });
      }
    }
    if (best_cand.empty()) break;
    insns = std::move(best_cand);
    any_changed = true;
  }
  return any_changed;
}

// Mirrors `reload1.c:2910-2970` (`eliminate_regs` on non-paradoxical `SUBREG`
// of a spilled pseudo): GCC emits `(use (mem [base+off]))` immediately before
// the reload/consumer reading that spill bucket. When `sched2` (or an earlier
// round-robin move) separates `(use (mem))` at `u` from its matching reload
// starting at `r > u + 1`, reunite them by hoisting the reload group right
// after `u` (preserving `u`'s `LUID` before the intervening gap) or falling
// back to sinking `u` immediately before `r`, verified against exact `kSched2`.
template <typename VerifyFn>
bool ReuniteSeparatedUseMemSpillReloads(const RtlControlFlowGraph& cfg, bool gp64, bool fp64,
                                        const absl::btree_set<int64_t>& proven_spill_offsets,
                                        const sched_model::RegFacts& facts_s2,
                                        const sched_model::MachineModel& mm,
                                        const VerifyFn& verify_cand,
                                        std::vector<ParsedBlockInsn>* insns_ptr) {
  auto& insns = *insns_ptr;
  if (proven_spill_offsets.empty() || insns.size() < 3) {
    return false;
  }
  const int expected_base = cfg.sideband.frame_pointer_needed ? kMipsFpRegno : kMipsSpRegno;
  auto extract_wide_spill_off = [&](const RtlExpr& expr) -> std::optional<int64_t> {
    int base = -1;
    int64_t off = 0, sz = 0;
    if (ExtractStackBaseDispMem(expr, &base, &off, &sz) && base == expected_base) {
      return ResolveProvenBigEndianSpillOffset(off, sz, proven_spill_offsets, gp64);
    }
    return std::nullopt;
  };
  auto expr_reads_wide_spill = [&](const RtlExpr& expr, int64_t target_wide) -> bool {
    bool found = false;
    expr.Visit([&](const RtlExpr& n) {
      if (found || n.op != RtlOp::kMem) return;
      if (const auto w = extract_wide_spill_off(n); w.has_value() && *w == target_wide) {
        found = true;
      }
    });
    return found;
  };
  bool any_modified = false;
  for (int iter = 0; iter < 16; ++iter) {
    const std::vector<std::vector<bool>> has_dep = BuildSched2HazardMatrix(insns, facts_s2, mm);
    bool step_applied = false;
    for (size_t u = 0; u + 2 < insns.size(); ++u) {
      const RtlExpr& upat = insns[u].parsed.pattern;
      if (upat.op != RtlOp::kUse || upat.children.size() != 1) continue;
      const std::optional<int64_t> use_wide = extract_wide_spill_off(upat.children[0]);
      if (!use_wide.has_value()) continue;
      size_t r = insns.size();
      for (size_t k = u + 1; k < insns.size(); ++k) {
        const RtlExpr& kpat = insns[k].parsed.pattern;
        if (ContainsCallInExpr(kpat) || IsJumpOrReturnExpr(kpat)) break;
        if (kpat.op == RtlOp::kUse && kpat.children.size() == 1) {
          if (const auto w = extract_wide_spill_off(kpat.children[0]);
              w.has_value() && *w == *use_wide) {
            break;
          }
          continue;
        }
        if (kpat.IsSet() && kpat.children.size() == 2) {
          if (const auto dw = extract_wide_spill_off(kpat.SetDest());
              dw.has_value() && *dw == *use_wide) {
            break;
          }
          if (expr_reads_wide_spill(kpat.SetSrc(), *use_wide)) {
            r = k;
            break;
          }
        } else if (expr_reads_wide_spill(kpat, *use_wide)) {
          r = k;
          break;
        }
      }
      if (r >= insns.size() || r == u + 1) continue;
      // Include the immediately following consumer of an input reload at `r`
      // so we keep `[reload, consumer]` contiguous when hoisting back after `u`.
      size_t group_end = r + 1;
      const RtlExpr& rpat = insns[r].parsed.pattern;
      if (rpat.IsSet() && rpat.children.size() == 2 && rpat.SetDest().IsHardReg() &&
          !rpat.SetDest().flags.integrated) {
        const int rel_r = rpat.SetDest().RegNo();
        size_t cur = r + 1;
        while (cur < insns.size() && insns[cur].parsed.pattern.IsSet() &&
               insns[cur].parsed.pattern.children.size() == 2 &&
               insns[cur].parsed.pattern.SetDest().IsHardReg() &&
               insns[cur].parsed.pattern.SetDest().RegNo() != rel_r &&
               !insns[cur].read_regs.contains(rel_r) &&
               (extract_wide_spill_off(insns[cur].parsed.pattern.SetSrc()).has_value() ||
                (insns[cur].parsed.pattern.SetSrc().IsHardReg() &&
                 insns[cur].parsed.pattern.SetSrc().mode ==
                     insns[cur].parsed.pattern.SetDest().mode))) {
          ++cur;
        }
        if (cur < insns.size() && !ContainsCallInExpr(insns[cur].parsed.pattern) &&
            !IsJumpOrReturnExpr(insns[cur].parsed.pattern) &&
            insns[cur].read_regs.contains(rel_r)) {
          group_end = cur + 1;
        }
      }
      // Mirrors `reload1.c:2932-2933, 6475-6485` (`eliminate_regs` +
      // `emit_reload_insns`): `(use (mem))` is emitted before the consuming
      // insn `consumer = group_end - 1` prior to `emit_reload_insns` inserting
      // all input reloads for `consumer`, so sibling input reloads of
      // `consumer` legitimately precede `r` right after `u`. Keep `u` ahead of
      // any contiguous sibling input reloads `[sink_target, r)` of `consumer`.
      size_t sink_target = r;
      if (group_end > r + 1) {
        const size_t consumer = group_end - 1;
        while (sink_target > u + 1) {
          const RtlExpr& prev_pat = insns[sink_target - 1].parsed.pattern;
          const bool is_sibling_use = prev_pat.op == RtlOp::kUse && prev_pat.children.size() == 1 &&
                                      extract_wide_spill_off(prev_pat.children[0]).has_value();
          const bool is_sibling_reload =
              prev_pat.IsSet() && prev_pat.children.size() == 2 && prev_pat.SetDest().IsHardReg() &&
              !prev_pat.SetDest().flags.integrated &&
              insns[consumer].read_regs.contains(prev_pat.SetDest().RegNo());
          if (!is_sibling_use && !is_sibling_reload) {
            break;
          }
          --sink_target;
        }
        if (sink_target == u + 1) {
          continue;
        }
      }
      if (group_end > r + 1 &&
          TryHoistRoundRobinGroupWithDepClosure(u + 1, sink_target, sink_target, group_end, gp64,
                                                fp64, has_dep, verify_cand, &insns)) {
        step_applied = true;
        break;
      }
      if (sink_target == r && TryHoistRoundRobinGroupWithDepClosure(u + 1, r, r, r + 1, gp64, fp64,
                                                                    has_dep, verify_cand, &insns)) {
        step_applied = true;
        break;
      }
      // Mirrors `sched.c:1899-1941, 2040-2041`: `(use (mem [base+off]))` is
      // analyzed by `sched2` as a memory read + read of `base` (not a generic
      // scheduling barrier), so check its real control/base/memory hazards
      // against `insns[u+1..sink_target-1]` instead of
      // `BuildSched2HazardMatrix`'s conservative `kUse` barrier bit.
      int use_base = -1;
      int64_t use_off = 0, use_sz = 0;
      bool sink_legal = !upat.children[0].flags.volatil &&
                        ExtractStackBaseDispMem(upat.children[0], &use_base, &use_off, &use_sz) &&
                        use_base == expected_base;
      for (size_t m = u + 1; sink_legal && m < sink_target; ++m) {
        const RtlExpr& mpat = insns[m].parsed.pattern;
        const RtlOp mop = mpat.op;
        if (insns[m].has_side_effects || mop == RtlOp::kCodeLabel || mop == RtlOp::kBarrier ||
            mop == RtlOp::kAddrVec || mop == RtlOp::kAddrDiffVec || mop == RtlOp::kNote ||
            mop == RtlOp::kUse || mop == RtlOp::kClobber || mop == RtlOp::kSequence ||
            mop == RtlOp::kAsmOperands || mop == RtlOp::kUnspecVolatile ||
            ContainsCallInExpr(mpat) || IsJumpOrReturnExpr(mpat) ||
            insns[m].write_regs.contains(expected_base)) {
          sink_legal = false;
          break;
        }
        if (insns[m].writes_mem) {
          int m_base = -1;
          int64_t m_off = 0, m_sz = 0;
          const bool is_disjoint_stack_store =
              mpat.IsSet() && mpat.children.size() == 2 &&
              ExtractStackBaseDispMem(mpat.SetDest(), &m_base, &m_off, &m_sz) &&
              m_base == expected_base && !(m_off < use_off + use_sz && use_off < m_off + m_sz) &&
              extract_wide_spill_off(mpat.SetDest()) != use_wide;
          if (!is_disjoint_stack_store) {
            sink_legal = false;
            break;
          }
        }
      }
      if (sink_legal) {
        std::vector<ParsedBlockInsn> cand = insns;
        std::rotate(cand.begin() + static_cast<std::ptrdiff_t>(u),
                    cand.begin() + static_cast<std::ptrdiff_t>(u + 1),
                    cand.begin() + static_cast<std::ptrdiff_t>(sink_target));
        if (verify_cand(cand)) {
          insns = std::move(cand);
          step_applied = true;
          break;
        }
      }
    }
    if (!step_applied) break;
    any_modified = true;
  }
  return any_modified;
}

// Mirrors `reload1.c:5276-5356, 5733-5751` (`choose_reload_regs` /
// `emit_reload_insns` -> `find_equiv_reg`) + `config/mips/mips.h:1891-1911`
// (`LIBCALL_VALUE` / `FUNCTION_VALUE_REGNO_P`) + `sched.c`: when a call
// return-value spill store `(set (mem:M [sp/fp+off]) (reg:M src_r)) (REG_DEAD
// (reg:M src_r))` had its value directly inherited by a subsequent same-block
// consumer `first_inh`, neither insn modifies `src_r`, so `sched2` can hoist
// `first_inh` ahead of the spill store. Hoist the spill store back ahead of
// `first_inh` when legal and verified against exact `kSched2` replay so Stage
// 4's direct-copy inheritance reversal sees the spill store before its
// inherited consumers.
template <typename VerifyFn>
bool RestoreSunkCallRetSpillStoreBeforeInheritedRead(
    const RtlControlFlowGraph& cfg, bool gp64, bool fp64,
    const absl::btree_set<int64_t>& proven_spill_offsets, const sched_model::RegFacts& facts_s2,
    const sched_model::MachineModel& mm, const VerifyFn& verify_cand,
    std::vector<ParsedBlockInsn>* insns_ptr) {
  auto& insns = *insns_ptr;
  if (proven_spill_offsets.empty() || insns.size() < 3) {
    return false;
  }
  const int expected_base = cfg.sideband.frame_pointer_needed ? kMipsFpRegno : kMipsSpRegno;
  auto extract_wide_spill_off = [&](const RtlExpr& expr) -> std::optional<int64_t> {
    int base = -1;
    int64_t off = 0, sz = 0;
    if (ExtractStackBaseDispMem(expr, &base, &off, &sz) && base == expected_base) {
      return ResolveProvenBigEndianSpillOffset(off, sz, proven_spill_offsets, gp64);
    }
    return std::nullopt;
  };
  bool any_modified = false;
  for (int iter = 0; iter < 16; ++iter) {
    const std::vector<std::vector<bool>> has_dep = BuildSched2HazardMatrix(insns, facts_s2, mm);
    bool step_applied = false;
    for (size_t st = 2; st < insns.size(); ++st) {
      const RtlExpr& pat = insns[st].parsed.pattern;
      if (!pat.IsSet() || pat.children.size() != 2 || !pat.SetSrc().IsHardReg() ||
          pat.SetSrc().flags.integrated) {
        continue;
      }
      const int src_r = pat.SetSrc().RegNo();
      const bool is_call_ret_reg = (src_r == 2 || src_r == 3 || src_r == 32 || src_r == 34);
      if (!is_call_ret_reg) continue;
      const RtlMachineMode smode = pat.SetSrc().mode;
      const std::optional<int64_t> wide_off = extract_wide_spill_off(pat.SetDest());
      if (!wide_off.has_value()) continue;
      bool has_exact_dead = false;
      for (const RtlRegNote& note : insns[st].parsed.reg_notes) {
        if (note.kind == RtlMachineMode::kRegDead && note.datum.IsHardReg() &&
            note.datum.RegNo() == src_r && note.datum.mode == smode) {
          has_exact_dead = true;
          break;
        }
      }
      if (!has_exact_dead) continue;
      absl::btree_set<int> src_words;
      InsertRegSpan(src_r, smode, gp64, fp64, &src_words);
      bool found_call_def = false;
      size_t first_inh = st;
      for (size_t rev = st; rev > 0; --rev) {
        const size_t k = rev - 1;
        const RtlExpr& kpat = insns[k].parsed.pattern;
        if (ContainsCallInExpr(kpat)) {
          found_call_def = !SetsAreDisjoint(insns[k].write_regs, src_words);
          break;
        }
        if (IsJumpOrReturnExpr(kpat) || !SetsAreDisjoint(insns[k].write_regs, src_words)) {
          break;
        }
        if (kpat.IsSet() && kpat.children.size() == 2 &&
            extract_wide_spill_off(kpat.SetDest()) == wide_off) {
          break;
        }
        if (kpat.op != RtlOp::kUse && kpat.op != RtlOp::kClobber &&
            !SetsAreDisjoint(insns[k].read_regs, src_words) &&
            !HasRegDeadNoteFor(insns[k], src_r)) {
          first_inh = k;
        }
      }
      if (!found_call_def || first_inh >= st) continue;
      bool hoist_legal = true;
      for (size_t a = first_inh; a < st; ++a) {
        if (has_dep[a][st]) {
          hoist_legal = false;
          break;
        }
      }
      if (!hoist_legal) continue;
      std::vector<ParsedBlockInsn> cand = insns;
      std::rotate(cand.begin() + static_cast<std::ptrdiff_t>(first_inh),
                  cand.begin() + static_cast<std::ptrdiff_t>(st),
                  cand.begin() + static_cast<std::ptrdiff_t>(st + 1));
      if (verify_cand(cand)) {
        insns = std::move(cand);
        step_applied = true;
        break;
      }
    }
    if (!step_applied) break;
    any_modified = true;
  }
  return any_modified;
}

// Mirrors `sched.c:1658-1735, 2026-2027` (`sched_analyze_insn` ->
// `sched_analyze_1`) and `reload1.c:4812-4848`: after conservative
// `REG_LIBCALL`-barrier round-robin passes finish, applies exact
// register-clobber-scoped 2-register spill round-robin restoration only on
// blocks containing a standalone `(clobber (reg ...))`.
template <typename VerifyAndBuildFn>
void ApplyVerifiedRegClobberBypassRoundRobinForBlock(
    const RtlControlFlowGraph& live_cfg, size_t b, bool gp64, bool fp64,
    const absl::btree_set<int64_t>& proven_spill_offsets,
    const absl::btree_set<int>& cfg_proven_fp_spill_regs, const sched_model::RegFacts& facts_s2,
    const sched_model::MachineModel& mm, const VerifyAndBuildFn& build_and_verify_s2,
    RtlBasicBlock* blk) {
  if (blk == nullptr || proven_spill_offsets.empty() || blk->instructions.size() < 4) {
    return;
  }
  std::vector<ParsedBlockInsn> parsed_insns;
  parsed_insns.reserve(blk->instructions.size());
  bool has_reg_clobber = false;
  for (size_t i = 0; i < blk->instructions.size(); ++i) {
    auto parsed = ParsePatternAndNotes(blk->instructions[i]);
    if (!parsed.ok()) {
      return;
    }
    const RtlExpr& pat = parsed->pattern;
    if (IsStandaloneRegClobberPattern(pat)) {
      has_reg_clobber = true;
    }
    std::optional<RtlInsn> orig_insn =
        (i < blk->rtl_insns.size()) ? std::optional<RtlInsn>(blk->rtl_insns[i]) : std::nullopt;
    if (orig_insn.has_value() && orig_insn->has_explicit_call_fusage &&
        !parsed->has_explicit_call_fusage) {
      parsed->has_explicit_call_fusage = true;
      parsed->call_fusage = orig_insn->call_fusage;
    }
    parsed_insns.push_back(BuildParsedBlockInsn(std::move(*parsed), gp64, fp64, orig_insn));
  }
  if (!has_reg_clobber) {
    return;
  }
  for (bool is_fp_bank : {true, false}) {
    if (RestoreRoundRobinTwoRegSpillOrder(
            live_cfg, b, gp64, fp64, is_fp_bank, proven_spill_offsets, cfg_proven_fp_spill_regs,
            facts_s2, mm,
            [&](const std::vector<ParsedBlockInsn>& cand) {
              return build_and_verify_s2(cand, nullptr);
            },
            &parsed_insns, /*allow_reg_clobber_bypass=*/true)) {
      RtlBasicBlock cand_blk;
      if (build_and_verify_s2(parsed_insns, &cand_blk)) {
        *blk = std::move(cand_blk);
      }
    }
  }
}

void RunVerifiedRoundRobinPostPass(
    RtlControlFlowGraph* out, const RtlControlFlowGraph& scheduled_cfg,
    const CompilationProfile& profile, bool gp64, bool fp64,
    const absl::btree_set<size_t>* only_blocks = nullptr, bool two_reg_spill_only = false,
    const absl::btree_set<size_t>* restore_hoisted_blocks = nullptr,
    const Stage3RoundRobinCache* rr_cache = nullptr,
    RtlControlFlowGraph* out_clobber_barrier_cfg = nullptr,
    const absl::btree_set<size_t>* skip_clobber_bypass_blocks = nullptr) {
  if (out_clobber_barrier_cfg != nullptr) {
    *out_clobber_barrier_cfg = *out;
  }
  const sched_model::MachineModel mm = sched_model::MachineModel::FromProfile(profile);
  const bool use_cached =
      (rr_cache != nullptr && two_reg_spill_only && only_blocks != nullptr &&
       rr_cache->facts_s2 != nullptr && rr_cache->live_cfg != nullptr &&
       rr_cache->stack_bounds != nullptr && rr_cache->frame_slots != nullptr &&
       rr_cache->base_parsed_blocks != nullptr && rr_cache->base_block_parse_ok != nullptr &&
       rr_cache->cfg_proven_fp_spill_regs != nullptr && rr_cache->target_sched_regions != nullptr &&
       rr_cache->base_parsed_blocks->size() == out->rpo_blocks.size());
  if (use_cached && rr_cache->frame_slots->proven_reload_spill_offsets.empty() &&
      (restore_hoisted_blocks == nullptr || restore_hoisted_blocks->empty())) {
    return;
  }

  const bool has_cached_facts = (rr_cache != nullptr && rr_cache->facts_s2 != nullptr);
  std::optional<sched_model::RegFacts> owned_facts_s2;
  if (!has_cached_facts) {
    owned_facts_s2 =
        sched_model::RegFacts::FromCfg(scheduled_cfg, profile, sched_model::Phase::kSched2);
  }
  const sched_model::RegFacts& facts_s2 = has_cached_facts ? *rr_cache->facts_s2 : *owned_facts_s2;

  std::optional<RtlControlFlowGraph> owned_live_cfg;
  if (!use_cached) {
    owned_live_cfg = *out;
    ReconstructRtlLiveness(
        &*owned_live_cfg, profile,
        {.reload_completed = true, .update_reg_notes = false, .preserve_phantom_pseudos = false});
  }
  const RtlControlFlowGraph& live_cfg = use_cached ? *rr_cache->live_cfg : *owned_live_cfg;

  std::vector<std::vector<ParsedBlockInsn>> all_parsed_blocks(out->rpo_blocks.size());
  std::vector<std::vector<RtlPatternAndNotes>> all_parsed_pn;
  std::vector<bool> block_parse_ok(out->rpo_blocks.size(), false);
  if (use_cached) {
    // Only parse blocks in `*only_blocks`; copy base parsed blocks only if
    // `RestoreHoistedDyingUseSpanOrder` actually needs cross-block view.
    const bool need_other_blocks = rr_cache->frame_slots->proven_reload_spill_offsets.empty() &&
                                   restore_hoisted_blocks != nullptr &&
                                   !restore_hoisted_blocks->empty();
    for (size_t b = 0; b < out->rpo_blocks.size(); ++b) {
      if (only_blocks->contains(b)) {
        block_parse_ok[b] = ParseBlockIntoParsedBlockInsns(
            out->rpo_blocks[b], gp64, fp64, &all_parsed_blocks[b], /*out_parsed_pn=*/nullptr);
      } else if (need_other_blocks) {
        all_parsed_blocks[b] = (*rr_cache->base_parsed_blocks)[b];
        block_parse_ok[b] = (*rr_cache->base_block_parse_ok)[b];
      }
    }
  } else {
    all_parsed_pn.resize(out->rpo_blocks.size());
    for (size_t b = 0; b < out->rpo_blocks.size(); ++b) {
      block_parse_ok[b] = ParseBlockIntoParsedBlockInsns(out->rpo_blocks[b], gp64, fp64,
                                                         &all_parsed_blocks[b], &all_parsed_pn[b]);
    }
  }

  std::optional<PostReloadFrameSlotClassification> owned_frame_slots;
  if (!use_cached) {
    owned_frame_slots = ClassifyPostReloadFrameSlots(*out, all_parsed_pn, gp64, fp64);
  }
  const PostReloadFrameSlotClassification& frame_slots =
      use_cached ? *rr_cache->frame_slots : *owned_frame_slots;
  if (!use_cached && two_reg_spill_only && frame_slots.proven_reload_spill_offsets.empty() &&
      (restore_hoisted_blocks == nullptr || restore_hoisted_blocks->empty())) {
    return;
  }
  const int min_gpr_spill_reg =
      two_reg_spill_only ? -1
                         : FindMinProvenGprReloadSpillReg(all_parsed_blocks,
                                                          frame_slots.proven_reload_spill_offsets);
  absl::btree_set<int> owned_cfg_proven_fp_spill_regs;
  if (!use_cached) {
    for (size_t bb = 0; bb < out->rpo_blocks.size(); ++bb) {
      if (!block_parse_ok[bb]) continue;
      absl::btree_set<int> bb_use_pinned;
      for (const ParsedBlockInsn& insn : all_parsed_blocks[bb]) {
        if (insn.parsed.pattern.op == RtlOp::kUse && insn.parsed.pattern.children.size() == 1 &&
            insn.parsed.pattern.children[0].IsHardReg()) {
          InsertRegSpan(insn.parsed.pattern.children[0].RegNo(),
                        insn.parsed.pattern.children[0].mode, gp64, fp64, &bb_use_pinned);
        }
      }
      const absl::btree_set<int> bb_fp = CollectBlockProvenFpSpillRegs(
          live_cfg, bb, all_parsed_blocks[bb], frame_slots.proven_reload_spill_offsets,
          bb_use_pinned, gp64, fp64);
      owned_cfg_proven_fp_spill_regs.insert(bb_fp.begin(), bb_fp.end());
    }
  }
  const absl::btree_set<int>& cfg_proven_fp_spill_regs =
      use_cached ? *rr_cache->cfg_proven_fp_spill_regs : owned_cfg_proven_fp_spill_regs;

  absl::btree_set<int> ever_used_fprs;
  std::optional<sched_model::PostReloadStackBounds> rr_stack_bounds;
  if (use_cached) {
    rr_stack_bounds = *rr_cache->stack_bounds;
  }
  for (size_t b = 0; b < out->rpo_blocks.size(); ++b) {
    if (only_blocks != nullptr && !only_blocks->contains(b)) {
      if (!two_reg_spill_only && block_parse_ok[b]) {
        for (const ParsedBlockInsn& insn : all_parsed_blocks[b]) {
          for (int r : insn.read_regs) {
            if (r >= kMipsFirstFpr && r <= kMipsLastFpr) ever_used_fprs.insert(r);
          }
          for (int r : insn.write_regs) {
            if (r >= kMipsFirstFpr && r <= kMipsLastFpr) ever_used_fprs.insert(r);
          }
        }
      }
      continue;
    }
    if (!block_parse_ok[b]) {
      continue;
    }
    RtlBasicBlock& blk = out->rpo_blocks[b];
    auto& parsed_insns = all_parsed_blocks[b];
    std::optional<sched_model::ParsedSchedRegion> owned_tgt_reg;
    if (!use_cached || b >= rr_cache->target_sched_regions->size()) {
      owned_tgt_reg = sched_model::ParseBlockForSchedModel(scheduled_cfg.rpo_blocks[b], b,
                                                           sched_model::Phase::kSched2);
    }
    const sched_model::ParsedSchedRegion& tgt_reg =
        owned_tgt_reg.has_value() ? *owned_tgt_reg : (*rr_cache->target_sched_regions)[b];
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
      RtlBasicBlock cand_blk;
      sched_model::ParsedSchedRegion cand_reg;
      if (out_cand_blk != nullptr) {
        cand_blk = blk;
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
        cand_reg = sched_model::ParseBlockForSchedModel(cand_blk, b, sched_model::Phase::kSched2);
      } else {
        // Probe-only path: avoid string formatting and re-parsing by building
        // `ParsedSchedRegion` directly from `cand_insns`.
        RtlBasicBlock meta_blk;
        meta_blk.id = blk.id;
        meta_blk.has_label = blk.has_label;
        meta_blk.instructions.resize(cand_insns.size());
        meta_blk.rtl_insns.reserve(cand_insns.size());
        std::vector<RtlPatternAndNotes> cand_pns;
        cand_pns.reserve(cand_insns.size());
        bool all_have_orig = true;
        for (const ParsedBlockInsn& pi : cand_insns) {
          cand_pns.push_back(pi.parsed);
          if (pi.orig_rtl_insn.has_value()) {
            meta_blk.rtl_insns.push_back(*pi.orig_rtl_insn);
          } else {
            all_have_orig = false;
          }
        }
        if (!all_have_orig) {
          meta_blk.rtl_insns.clear();
        }
        cand_reg = sched_model::ParseBlockForSchedModelFromParsed(meta_blk, cand_pns, b,
                                                                  sched_model::Phase::kSched2);
      }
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
    bool block_modified = false;
    if (!two_reg_spill_only && min_gpr_spill_reg >= 2) {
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
    if (!two_reg_spill_only && RestoreFpGprFpCrossBankRoundRobinOrder(
                                   live_cfg, b, gp64, fp64, frame_slots.proven_reload_spill_offsets,
                                   use_pinned_regs, facts_s2, mm,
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
    if (!two_reg_spill_only) {
      std::vector<ParsedBlockInsn> work_insns = parsed_insns;
      if (RestoreRoundRobinFpReloadGroupOrder(live_cfg, gp64,
                                              frame_slots.proven_reload_spill_offsets, facts_s2, mm,
                                              &ever_used_fprs, &work_insns)) {
        RtlBasicBlock cand_blk;
        if (build_and_verify_s2(work_insns, &cand_blk)) {
          blk = std::move(cand_blk);
          parsed_insns = std::move(work_insns);
          block_modified = true;
        }
      }
    }
    for (bool is_fp_bank : {true, false}) {
      if (RestoreRoundRobinTwoRegSpillOrder(
              live_cfg, b, gp64, fp64, is_fp_bank, frame_slots.proven_reload_spill_offsets,
              cfg_proven_fp_spill_regs, facts_s2, mm,
              [&](const std::vector<ParsedBlockInsn>& cand) {
                return build_and_verify_s2(cand, nullptr);
              },
              &parsed_insns, /*allow_reg_clobber_bypass=*/false)) {
        RtlBasicBlock cand_blk;
        if (build_and_verify_s2(parsed_insns, &cand_blk)) {
          blk = std::move(cand_blk);
          block_modified = true;
        }
      }
    }
    if (!frame_slots.proven_reload_spill_offsets.empty() &&
        ReuniteSeparatedUseMemSpillReloads(
            live_cfg, gp64, fp64, frame_slots.proven_reload_spill_offsets, facts_s2, mm,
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
    if (!frame_slots.proven_reload_spill_offsets.empty() &&
        RestoreSunkCallRetSpillStoreBeforeInheritedRead(
            live_cfg, gp64, fp64, frame_slots.proven_reload_spill_offsets, facts_s2, mm,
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
    if (b == 0 && !two_reg_spill_only &&
        RestoreEntryBlockMultiRegGprRoundRobinOrder(
            live_cfg, gp64, fp64, frame_slots.proven_reload_spill_offsets, cfg_proven_fp_spill_regs,
            use_pinned_regs, facts_s2, mm,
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
    if (!two_reg_spill_only &&
        RestoreAdjacentInputReloadOperandOrder(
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
    if (!two_reg_spill_only && RestoreSunkOutputSpillLiveOverlap(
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
    if (!two_reg_spill_only &&
        RestoreSunkRmwOutputSpillOrder(
            live_cfg, b, gp64, fp64, frame_slots, all_parsed_blocks, block_parse_ok, facts_s2, mm,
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
    auto verify_hoisted_dying_use = [&](const std::vector<ParsedBlockInsn>& cand) -> bool {
      return build_and_verify_s2(cand, nullptr);
    };
    const bool should_restore_hoisted =
        !two_reg_spill_only ||
        (frame_slots.proven_reload_spill_offsets.empty() && restore_hoisted_blocks != nullptr &&
         restore_hoisted_blocks->contains(b));
    if (should_restore_hoisted &&
        RestoreHoistedDyingUseSpanOrder(live_cfg, b, gp64, fp64, frame_slots, all_parsed_blocks,
                                        block_parse_ok, facts_s2, mm, verify_hoisted_dying_use,
                                        &parsed_insns, /*missing_fpr_only=*/two_reg_spill_only)) {
      RtlBasicBlock cand_blk;
      if (build_and_verify_s2(parsed_insns, &cand_blk)) {
        blk = std::move(cand_blk);
        block_modified = true;
      }
      for (bool is_fp_bank : {true, false}) {
        if (RestoreRoundRobinTwoRegSpillOrder(
                live_cfg, b, gp64, fp64, is_fp_bank, frame_slots.proven_reload_spill_offsets,
                cfg_proven_fp_spill_regs, facts_s2, mm, verify_hoisted_dying_use, &parsed_insns,
                /*allow_reg_clobber_bypass=*/false)) {
          RtlBasicBlock rr_blk;
          if (build_and_verify_s2(parsed_insns, &rr_blk)) {
            blk = std::move(rr_blk);
            block_modified = true;
          }
        }
      }
    }
    if (!two_reg_spill_only &&
        RestoreDisplacedLiveOutCalleeSavedLeafOrder(
            live_cfg, b, gp64, fp64, frame_slots, all_parsed_blocks, block_parse_ok, live_end,
            facts_s2, mm, verify_hoisted_dying_use, &parsed_insns)) {
      RtlBasicBlock cand_blk;
      if (build_and_verify_s2(parsed_insns, &cand_blk)) {
        blk = std::move(cand_blk);
        block_modified = true;
      }
    }
    if (block_modified || only_blocks != nullptr) {
      if (!rr_stack_bounds.has_value()) {
        rr_stack_bounds = sched_model::ComputePostReloadStackBounds(*out, mm, &live_cfg);
      }
      const std::vector<std::string> pre_reunite_insns = blk.instructions;
      ReuniteSplitOutputSpillReloadsIfVerified(&blk, scheduled_cfg.rpo_blocks[b], b, mm, facts_s2,
                                               *rr_stack_bounds, live_cfg, frame_slots);
      ReuniteSplitInputReloadsIfVerified(&blk, scheduled_cfg.rpo_blocks[b], b, mm, facts_s2,
                                         *rr_stack_bounds, live_cfg, frame_slots);
      SinkPrologueSeparatedLargeIntHighIfVerified(&blk, scheduled_cfg.rpo_blocks[b], b, mm,
                                                  facts_s2, *rr_stack_bounds, live_cfg);
      if (blk.instructions != pre_reunite_insns) {
        block_modified = true;
      }
    }
    if (block_modified) {
      std::vector<ParsedBlockInsn> refreshed;
      refreshed.reserve(blk.instructions.size());
      bool refresh_ok = true;
      for (size_t i = 0; i < blk.instructions.size(); ++i) {
        auto parsed = ParsePatternAndNotes(blk.instructions[i]);
        if (!parsed.ok()) {
          refresh_ok = false;
          break;
        }
        std::optional<RtlInsn> orig_insn =
            (i < blk.rtl_insns.size()) ? std::optional<RtlInsn>(blk.rtl_insns[i]) : std::nullopt;
        if (orig_insn.has_value() && orig_insn->has_explicit_call_fusage &&
            !parsed->has_explicit_call_fusage) {
          parsed->has_explicit_call_fusage = true;
          parsed->call_fusage = orig_insn->call_fusage;
        }
        refreshed.push_back(BuildParsedBlockInsn(std::move(*parsed), gp64, fp64, orig_insn));
      }
      if (refresh_ok &&
          RestoreAdjacentInputReloadOperandOrder(
              live_cfg, b, gp64, fp64, frame_slots.proven_reload_spill_offsets, facts_s2, mm,
              [&](const std::vector<ParsedBlockInsn>& cand) {
                return build_and_verify_s2(cand, nullptr);
              },
              &refreshed)) {
        RtlBasicBlock adj_blk;
        if (build_and_verify_s2(refreshed, &adj_blk)) {
          blk = std::move(adj_blk);
        }
      }
    }
    if (out_clobber_barrier_cfg != nullptr && b < out_clobber_barrier_cfg->rpo_blocks.size()) {
      out_clobber_barrier_cfg->rpo_blocks[b] = blk;
    }
    if (skip_clobber_bypass_blocks == nullptr || !skip_clobber_bypass_blocks->contains(b)) {
      ApplyVerifiedRegClobberBypassRoundRobinForBlock(
          live_cfg, b, gp64, fp64, frame_slots.proven_reload_spill_offsets,
          cfg_proven_fp_spill_regs, facts_s2, mm, build_and_verify_s2, &blk);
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
              ContainsCallInExpr(insns[k].parsed.pattern) ||
              IsJumpOrReturnExpr(insns[k].parsed.pattern)) {
            break;
          }
        }
        return false;
      }
    }
    if (cand.read_regs.contains(regno) || cand.write_regs.contains(regno) ||
        ContainsCallInExpr(cand.parsed.pattern) || IsJumpOrReturnExpr(cand.parsed.pattern)) {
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
    if (ContainsCallInExpr(pat) || IsJumpOrReturnExpr(pat)) {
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
    if (ContainsCallInExpr(pat) || pat.op == RtlOp::kReturn ||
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
    if (ContainsCallInExpr(pat) || IsJumpOrReturnExpr(pat) ||
        insns[i].write_regs.contains(kMipsSpRegno)) {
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
    if (ContainsCallInExpr(pat) || pat.op == RtlOp::kReturn ||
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
    const StageAssignments& assignments, std::vector<ChoicePoint>* out_choices,
    std::vector<ParsedBlockInsn>* insns_ptr, RtlControlFlowGraph* out) {
  auto restore_pre_sched_noops = [&]() {
    if (flags.opt_level > 0 && flags.RunsSched2() &&
        (input_pass == RtlPassKind::kSched2 || input_pass == RtlPassKind::kGreg)) {
      RestoreSched2PreScheduleDeletedNoopMoves(out, profile);
      RestoreNestedUnpairedRegLibcallRetvals(out, profile);
      if (flags.RunsSched1() && (out_choices != nullptr || !assignments.empty())) {
        ApplyStage3DisjointRetvalRestoreChoices(out, profile, assignments, out_choices);
        ApplyStage3RetvalAlignChoices(out, profile, assignments, out_choices);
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
        if (insns[k].write_regs.contains(dead_reg) || ContainsCallInExpr(insns[k].parsed.pattern)) {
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

struct ReconciledSingleBlockKey {
  bool is_guided = false;
  bool skip_rr = false;
  bool skip_clobber_bypass = false;
  std::vector<std::string> instructions;
  std::vector<std::pair<size_t, std::vector<std::string>>> call_fusage;

  bool operator<(const ReconciledSingleBlockKey& o) const {
    return std::tie(is_guided, skip_rr, skip_clobber_bypass, instructions, call_fusage) <
           std::tie(o.is_guided, o.skip_rr, o.skip_clobber_bypass, o.instructions, o.call_fusage);
  }
};

struct Stage3Sched2MemoEntry {
  bool valid = false;
  uint64_t fingerprint = 0;
  CompilationProfile profile;
  bool runs_sched1 = false;
  RtlControlFlowGraph scheduled_cfg_in;
  RtlControlFlowGraph base_out;
  RtlControlFlowGraph pre_unsched_cfg;
  RtlControlFlowGraph after_unsched_cfg;
  RtlControlFlowGraph rr_clobber_barrier_cfg;
  bool facts_s2_ready = false;
  bool facts_computed = false;
  sched_model::RegFacts facts_s2;
  RtlControlFlowGraph live_cfg;
  sched_model::PostReloadStackBounds stack_bounds;
  PostReloadFrameSlotClassification frame_slots;
  OtherBlockTouchSummary other_blocks;
  std::vector<uint8_t> block_cands_computed;
  std::vector<std::vector<RtlBasicBlock>> per_block_cands;
  bool rr_ctx_computed = false;
  std::vector<std::vector<ParsedBlockInsn>> base_parsed_blocks;
  std::vector<bool> base_block_parse_ok;
  absl::btree_set<int> cfg_proven_fp_spill_regs;
  std::vector<sched_model::ParsedSchedRegion> target_sched_regions;
  bool synth_in_equivs_computed = false;
  std::vector<std::vector<std::pair<RtlExpr, RtlExpr>>> synth_in_equivs;
  // Bounded per-block caches for guided order application and single-block
  // round-robin + `REG_EQUIV` reconciliation so repeated probe/full/linked
  // visits to the same `(alt, preferred_order)` avoid redundant `kSched2` solves.
  std::vector<absl::btree_map<std::pair<size_t, std::vector<size_t>>, std::optional<RtlBasicBlock>>>
      guided_block_cache;
  std::vector<absl::btree_map<ReconciledSingleBlockKey, RtlBasicBlock>>
      reconciled_single_block_cache;
};

void ReconcileMemRegEquivNotesForReorderedBlocks(
    RtlControlFlowGraph* out, const RtlControlFlowGraph& scheduled_cfg,
    const absl::btree_set<size_t>& reordered_blocks, const CompilationProfile& profile, bool gp64,
    bool fp64,
    const std::vector<std::vector<std::pair<RtlExpr, RtlExpr>>>* cached_synth_in_equivs = nullptr) {
  if (out == nullptr || reordered_blocks.empty()) return;
  RtlControlFlowGraph synth = *out;
  SynthesizePostReloadMemRegEquivNotes(&synth, profile);
  RtlControlFlowGraph synth_in;
  if (cached_synth_in_equivs == nullptr) {
    synth_in = scheduled_cfg;
    SynthesizePostReloadMemRegEquivNotes(&synth_in, profile);
  }
  for (size_t b : reordered_blocks) {
    if (b >= out->rpo_blocks.size() || b >= synth.rpo_blocks.size()) {
      continue;
    }
    if (cached_synth_in_equivs == nullptr && b >= synth_in.rpo_blocks.size()) {
      continue;
    }
    if (cached_synth_in_equivs != nullptr && b >= cached_synth_in_equivs->size()) {
      continue;
    }
    RtlBasicBlock& blk = out->rpo_blocks[b];
    const RtlBasicBlock& syn_blk = synth.rpo_blocks[b];
    if (blk.instructions.size() != syn_blk.instructions.size()) continue;
    std::vector<std::pair<RtlExpr, RtlExpr>> owned_sched_in_synth_equivs;
    if (cached_synth_in_equivs == nullptr) {
      for (const std::string& in_str : synth_in.rpo_blocks[b].instructions) {
        auto in_pn = ParsePatternAndNotes(in_str);
        if (!in_pn.ok()) continue;
        for (const RtlRegNote& note : in_pn->reg_notes) {
          if (note.kind == RtlMachineMode::kRegEquiv && note.datum.op == RtlOp::kMem) {
            owned_sched_in_synth_equivs.emplace_back(in_pn->pattern, note.datum);
          }
        }
      }
    }
    const std::vector<std::pair<RtlExpr, RtlExpr>>& sched_in_synth_equivs =
        cached_synth_in_equivs != nullptr ? (*cached_synth_in_equivs)[b]
                                          : owned_sched_in_synth_equivs;
    const bool synced = (blk.rtl_insns.size() == blk.instructions.size());
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      if (blk.instructions[i] == syn_blk.instructions[i]) continue;
      auto out_pn = ParsePatternAndNotes(blk.instructions[i]);
      auto syn_pn = ParsePatternAndNotes(syn_blk.instructions[i]);
      if (!out_pn.ok() || !syn_pn.ok()) continue;
      bool has_blocking = false;
      for (const RtlRegNote& note : out_pn->reg_notes) {
        if (note.kind == RtlMachineMode::kRegEqual || note.kind == RtlMachineMode::kRegLibcall ||
            note.kind == RtlMachineMode::kRegRetval) {
          has_blocking = true;
          break;
        }
      }
      if (has_blocking) continue;
      bool changed = false;
      // Strip any `REG_EQUIV (mem ...)` invalidated by Stage 3 reordering
      // (`!syn_pn.has(note)`). For load patterns (`set_src == note.datum`),
      // preserve Stage-2-attributed notes that
      // `SynthesizePostReloadMemRegEquivNotes` did not synthesize on
      // `scheduled_cfg` (`!valid_in_sched_in`), and only strip notes that were
      // synthesized on `scheduled_cfg` (`valid_in_sched_in`) due to `sched2`
      // sinking an aliasing write or base-register `REG_DEAD` below the load's
      // death (`local-alloc.c:559-603, 990-1000, 1051-1055`).
      const RtlExpr* set_src = (out_pn->pattern.IsSet() && out_pn->pattern.children.size() == 2)
                                   ? &out_pn->pattern.SetSrc()
                                   : nullptr;
      const size_t before_erase = out_pn->reg_notes.size();
      out_pn->reg_notes.erase(
          std::remove_if(
              out_pn->reg_notes.begin(), out_pn->reg_notes.end(),
              [&](const RtlRegNote& note) {
                if (note.kind != RtlMachineMode::kRegEquiv || note.datum.op != RtlOp::kMem) {
                  return false;
                }
                if (set_src != nullptr && *set_src == note.datum) {
                  const bool valid_in_sched_in =
                      std::any_of(sched_in_synth_equivs.begin(), sched_in_synth_equivs.end(),
                                  [&](const std::pair<RtlExpr, RtlExpr>& p) {
                                    return p.first == out_pn->pattern && p.second == note.datum;
                                  });
                  if (!valid_in_sched_in) {
                    return false;
                  }
                }
                return std::none_of(
                    syn_pn->reg_notes.begin(), syn_pn->reg_notes.end(), [&](const RtlRegNote& sn) {
                      return sn.kind == RtlMachineMode::kRegEquiv && sn.datum == note.datum;
                    });
              }),
          out_pn->reg_notes.end());
      if (out_pn->reg_notes.size() != before_erase) {
        changed = true;
      }
      std::vector<RtlRegNote> missing_equivs;
      for (const RtlRegNote& note : syn_pn->reg_notes) {
        if (note.kind != RtlMachineMode::kRegEquiv || note.datum.op != RtlOp::kMem) continue;
        const bool already_present = std::any_of(out_pn->reg_notes.begin(), out_pn->reg_notes.end(),
                                                 [&](const RtlRegNote& ex) {
                                                   return (ex.kind == RtlMachineMode::kRegEquiv ||
                                                           ex.kind == RtlMachineMode::kRegEqual) &&
                                                          ex.datum == note.datum;
                                                 });
        if (already_present) continue;
        // Do not re-add notes that were already valid in `scheduled_cfg` and
        // intentionally absent (e.g. suppressed by a Stage 2 choice).
        const bool valid_in_sched_in =
            std::any_of(sched_in_synth_equivs.begin(), sched_in_synth_equivs.end(),
                        [&](const std::pair<RtlExpr, RtlExpr>& p) {
                          return p.first == out_pn->pattern && p.second == note.datum;
                        });
        if (!valid_in_sched_in) {
          missing_equivs.push_back(note);
        }
      }
      if (!missing_equivs.empty()) {
        // Mirrors `local-alloc.c:990-1000, 1049-1055`: `update_equiv_regs` prepends
        // `REG_EQUIV` notes ahead of any `REG_DEAD`/`REG_UNUSED` notes.
        out_pn->reg_notes.insert(out_pn->reg_notes.begin(), missing_equivs.begin(),
                                 missing_equivs.end());
        changed = true;
      }
      if (!changed) continue;
      CanonicalizeInsnLivenessNoteOrder(&*out_pn, /*sched_note_order=*/true, gp64, fp64,
                                        /*reload_completed=*/true);
      blk.instructions[i] = FormatGccPrintRtlPatternAndNotes(
          out_pn->pattern, out_pn->reg_notes, out_pn->bracketed_notes, /*call_fusage=*/{});
      if (synced) {
        blk.rtl_insns[i].canonical_pattern = blk.instructions[i];
      }
    }
  }
}

constexpr size_t kStage3Sched2MemoRingSize = 256;
struct Stage3Sched2MemoRing {
  std::array<Stage3Sched2MemoEntry, kStage3Sched2MemoRingSize> slots;
  size_t next_slot = 0;

  void Clear() {
    for (Stage3Sched2MemoEntry& s : slots) {
      s = {};
    }
    next_slot = 0;
  }
};

Stage3Sched2MemoRing& ThreadLocalStage3WholeCfgMemoRing() {
  thread_local Stage3Sched2MemoRing cache_ring;
  return cache_ring;
}

void ApplyStage3Sched2WithMemoizedPreimages(RtlControlFlowGraph* out,
                                            const RtlControlFlowGraph& scheduled_cfg,
                                            const CompilationProfile& profile, bool gp64, bool fp64,
                                            bool runs_sched1, bool emit_choices,
                                            const StageAssignments& assignments,
                                            const StageGuidance& guidance,
                                            std::vector<ChoicePoint>* out_choices) {
  Stage3Sched2MemoRing& cache_ring = ThreadLocalStage3WholeCfgMemoRing();
  const uint64_t fp = FingerprintRtlCfg(scheduled_cfg, profile, static_cast<uint64_t>(runs_sched1));
  size_t cache_slot = kStage3Sched2MemoRingSize;
  for (size_t s = 0; s < kStage3Sched2MemoRingSize; ++s) {
    const Stage3Sched2MemoEntry& entry = cache_ring.slots[s];
    if (entry.valid && entry.fingerprint == fp && entry.runs_sched1 == runs_sched1 &&
        entry.profile == profile &&
        RtlCfgsStructurallyEqual(entry.scheduled_cfg_in, scheduled_cfg)) {
      cache_slot = s;
      break;
    }
  }
  if (cache_slot == kStage3Sched2MemoRingSize) {
    cache_slot = cache_ring.next_slot;
    cache_ring.next_slot = (cache_ring.next_slot + 1) % kStage3Sched2MemoRingSize;
    Stage3Sched2MemoEntry& cache = cache_ring.slots[cache_slot];
    cache.valid = true;
    cache.fingerprint = fp;
    cache.profile = profile;
    cache.runs_sched1 = runs_sched1;
    cache.scheduled_cfg_in = scheduled_cfg;
    cache.pre_unsched_cfg = *out;
    cache.facts_s2 =
        sched_model::RegFacts::FromCfg(scheduled_cfg, profile, sched_model::Phase::kSched2);
    cache.facts_s2_ready = true;
    UnscheduleSched2WithModel(out, scheduled_cfg, profile, gp64, fp64, runs_sched1,
                              &cache.facts_s2);
    RestoreNoConflictExtendClobbers(out, gp64, fp64);
    cache.after_unsched_cfg = *out;
    if (runs_sched1) {
      RunPostReloadContiguityAndLocalAllocPasses(out, scheduled_cfg, profile, &cache.facts_s2);
    }
    const Stage3RoundRobinCache facts_only_rr_cache{.facts_s2 = &cache.facts_s2};
    RunVerifiedRoundRobinPostPass(out, scheduled_cfg, profile, gp64, fp64,
                                  /*only_blocks=*/nullptr, /*two_reg_spill_only=*/false,
                                  /*restore_hoisted_blocks=*/nullptr, &facts_only_rr_cache,
                                  &cache.rr_clobber_barrier_cfg);
    cache.base_out = *out;
    cache.facts_computed = false;
    cache.block_cands_computed.clear();
    cache.per_block_cands.clear();
    cache.other_blocks = {};
    cache.rr_ctx_computed = false;
    cache.base_parsed_blocks.clear();
    cache.base_block_parse_ok.clear();
    cache.cfg_proven_fp_spill_regs.clear();
    cache.target_sched_regions.clear();
    cache.synth_in_equivs_computed = false;
    cache.synth_in_equivs.clear();
    cache.guided_block_cache.clear();
    cache.reconciled_single_block_cache.clear();
  } else {
    *out = cache_ring.slots[cache_slot].base_out;
  }
  Stage3Sched2MemoEntry& cache = cache_ring.slots[cache_slot];

  if (!runs_sched1 || (!emit_choices && guidance.preferred_input_insn_order.empty())) {
    return;
  }
  const size_t num_blocks = out->rpo_blocks.size();
  bool any_block_needs_facts = !guidance.preferred_input_insn_order.empty();
  if (!any_block_needs_facts && emit_choices) {
    for (size_t b = 0; b < num_blocks; ++b) {
      const uint64_t choice_id = kStage3BlockPreimageChoicePrefix | static_cast<uint64_t>(b);
      const auto ait = assignments.find(choice_id);
      const size_t alt = (ait != assignments.end()) ? ait->second : 0;
      if (!guidance.suppress_choice_blocks.contains(b) || alt > 0) {
        any_block_needs_facts = true;
        break;
      }
    }
  }
  if (!any_block_needs_facts) {
    return;
  }
  const sched_model::MachineModel mm = sched_model::MachineModel::FromProfile(profile);
  if (!cache.facts_computed) {
    cache.facts_computed = true;
    cache.block_cands_computed.assign(num_blocks, 0);
    cache.per_block_cands.assign(num_blocks, {});
    if (!cache.facts_s2_ready) {
      cache.facts_s2 =
          sched_model::RegFacts::FromCfg(scheduled_cfg, profile, sched_model::Phase::kSched2);
      cache.facts_s2_ready = true;
    }
    cache.live_cfg = *out;
    ReconstructRtlLiveness(
        &cache.live_cfg, profile,
        {.reload_completed = true, .update_reg_notes = false, .preserve_phantom_pseudos = false});
    cache.stack_bounds = sched_model::ComputePostReloadStackBounds(*out, mm, &cache.live_cfg);
    cache.frame_slots = ClassifyCfgPostReloadFrameSlots(*out, gp64, fp64);
    cache.other_blocks = ComputeOtherBlockTouchSummary(cache.live_cfg, mm);
  }
  const Stage3MachineKey enum_mm_key = Stage3MachineKey::From(mm);
  const Stage3StackBoundsKey enum_bounds_key = Stage3StackBoundsKey::From(cache.stack_bounds);
  const Stage3FrameSlotsKey enum_slots_key = Stage3FrameSlotsKey::From(cache.frame_slots);
  const Stage3FactsKey enum_facts_key = Stage3FactsKey::From(cache.facts_s2);
  const absl::btree_map<int, absl::btree_set<int>> sorted_enum_live_at_start =
      ToSortedLiveAtStart(cache.live_cfg.sideband.basic_block_live_at_start);
  auto& enum_cache = ThreadLocalEnumBlockCache();
  absl::btree_set<size_t> reordered_blocks;
  absl::btree_set<size_t> guided_blocks;
  absl::btree_set<size_t> skip_rr_blocks;
  absl::btree_set<size_t> skip_clobber_bypass_blocks;
  for (size_t b = 0; b < num_blocks; ++b) {
    const uint64_t choice_id = kStage3BlockPreimageChoicePrefix | static_cast<uint64_t>(b);
    const auto ait = assignments.find(choice_id);
    const size_t alt = (ait != assignments.end()) ? ait->second : 0;
    const bool want_cands =
        emit_choices && (!guidance.suppress_choice_blocks.contains(b) || alt > 0);
    if (want_cands && !cache.block_cands_computed[b]) {
      if (cache.base_out.rpo_blocks[b].instructions.size() > 2) {
        OtherBlockTouchSummary masked_other = cache.other_blocks;
        if (b < masked_other.touched_mask.size()) {
          masked_other.touched_mask[b] = 0;
          masked_other.has_call_or_invalid[b] = 0;
        }
        EnumBlockMemoKey key{
            .b = b,
            .live_frame_pointer_needed = cache.live_cfg.sideband.frame_pointer_needed,
            .mm = enum_mm_key,
            .stack_bounds = enum_bounds_key,
            .frame_slots = enum_slots_key,
            .facts_s2 = enum_facts_key,
            .basic_block_live_at_start = sorted_enum_live_at_start,
            .other_blocks = std::move(masked_other),
            .canonical_blk = cache.base_out.rpo_blocks[b],
            .target_blk = scheduled_cfg.rpo_blocks[b],
            .pre_unsched_blk = cache.pre_unsched_cfg.rpo_blocks[b],
            .after_unsched_blk = cache.after_unsched_cfg.rpo_blocks[b],
            .rr_clobber_barrier_blk = cache.rr_clobber_barrier_cfg.rpo_blocks[b],
        };
        const uint64_t h = key.Hash();
        if (const std::vector<RtlBasicBlock>* hit = enum_cache.Lookup(h, key); hit != nullptr) {
          cache.per_block_cands[b] = *hit;
        } else {
          cache.per_block_cands[b] = EnumerateVerifiedSched2PreimagesForBlock(
              cache.base_out.rpo_blocks[b], scheduled_cfg.rpo_blocks[b],
              cache.pre_unsched_cfg.rpo_blocks[b], cache.after_unsched_cfg.rpo_blocks[b],
              cache.rr_clobber_barrier_cfg.rpo_blocks[b], b, mm, cache.facts_s2, cache.stack_bounds,
              cache.live_cfg, cache.frame_slots, &cache.other_blocks);
          enum_cache.Insert(h, std::move(key), cache.per_block_cands[b]);
        }
      } else {
        cache.per_block_cands[b] = EnumerateVerifiedSched2PreimagesForBlock(
            cache.base_out.rpo_blocks[b], scheduled_cfg.rpo_blocks[b],
            cache.pre_unsched_cfg.rpo_blocks[b], cache.after_unsched_cfg.rpo_blocks[b],
            cache.rr_clobber_barrier_cfg.rpo_blocks[b], b, mm, cache.facts_s2, cache.stack_bounds,
            cache.live_cfg, cache.frame_slots, &cache.other_blocks);
      }
      cache.block_cands_computed[b] = 1;
    }
    if (want_cands) {
      const std::vector<RtlBasicBlock>& cands = cache.per_block_cands[b];
      if (cands.size() > 1 && out_choices != nullptr) {
        out_choices->push_back(ChoicePoint{
            .stage = PipelineStage::kStage3Sched2PostReload,
            .choice_id = choice_id,
            .scope = ChoiceScope{.block_indices = {b}},
            .num_alternatives = cands.size(),
            .debug_label = absl::StrCat("stage3_sched2_preimage_b", b),
        });
      }
      if (alt > 0 && alt < cands.size()) {
        if (cands[alt].instructions != out->rpo_blocks[b].instructions) {
          reordered_blocks.insert(b);
          if (cands[alt].instructions == cache.rr_clobber_barrier_cfg.rpo_blocks[b].instructions) {
            skip_rr_blocks.insert(b);
            skip_clobber_bypass_blocks.insert(b);
          }
        }
        out->rpo_blocks[b] = cands[alt];
      }
    }
    if (const auto git = guidance.preferred_input_insn_order.find(b);
        git != guidance.preferred_input_insn_order.end() && !git->second.empty()) {
      if (cache.guided_block_cache.size() != num_blocks) {
        cache.guided_block_cache.assign(num_blocks, {});
      }
      const size_t effective_alt =
          (want_cands && alt > 0 && alt < cache.per_block_cands[b].size()) ? alt : 0;
      const std::pair<size_t, std::vector<size_t>> gkey = {effective_alt, git->second};
      auto& gmap = cache.guided_block_cache[b];
      auto ghit = gmap.find(gkey);
      std::optional<RtlBasicBlock> guided;
      if (ghit != gmap.end()) {
        guided = ghit->second;
      } else {
        guided = TryApplyInputOrderGuidanceForBlock(out->rpo_blocks[b], scheduled_cfg.rpo_blocks[b],
                                                    b, mm, cache.facts_s2, cache.stack_bounds,
                                                    cache.live_cfg, cache.frame_slots, git->second);
        constexpr size_t kMaxGuidedCachePerBlock = 256;
        if (gmap.size() < kMaxGuidedCachePerBlock) {
          gmap.emplace(gkey, guided);
        }
      }
      if (guided.has_value()) {
        if (guided->instructions != out->rpo_blocks[b].instructions) {
          reordered_blocks.insert(b);
          guided_blocks.insert(b);
          skip_rr_blocks.erase(b);
        }
        out->rpo_blocks[b] = std::move(*guided);
      }
    }
  }
  if (!reordered_blocks.empty()) {
    const bool single_reordered = (reordered_blocks.size() == 1);
    const size_t single_b = single_reordered ? *reordered_blocks.begin() : 0;
    ReconciledSingleBlockKey rkey;
    if (single_reordered) {
      if (cache.reconciled_single_block_cache.size() != num_blocks) {
        cache.reconciled_single_block_cache.assign(num_blocks, {});
      }
      rkey.is_guided = guided_blocks.contains(single_b);
      rkey.skip_rr = skip_rr_blocks.contains(single_b);
      rkey.skip_clobber_bypass = skip_clobber_bypass_blocks.contains(single_b);
      rkey.instructions = out->rpo_blocks[single_b].instructions;
      for (size_t ii = 0; ii < out->rpo_blocks[single_b].rtl_insns.size(); ++ii) {
        const RtlInsn& insn = out->rpo_blocks[single_b].rtl_insns[ii];
        if (!insn.has_explicit_call_fusage) continue;
        std::vector<std::string> fusage_strs;
        fusage_strs.reserve(insn.call_fusage.size());
        for (const RtlExpr& fe : insn.call_fusage) {
          fusage_strs.push_back(fe.ToSexprString());
        }
        rkey.call_fusage.emplace_back(ii, std::move(fusage_strs));
      }
      if (const auto rhit = cache.reconciled_single_block_cache[single_b].find(rkey);
          rhit != cache.reconciled_single_block_cache[single_b].end()) {
        out->rpo_blocks[single_b] = rhit->second;
        return;
      }
    }
    if (!cache.rr_ctx_computed) {
      cache.rr_ctx_computed = true;
      cache.base_parsed_blocks.resize(num_blocks);
      cache.base_block_parse_ok.assign(num_blocks, false);
      cache.target_sched_regions.resize(num_blocks);
      for (size_t b = 0; b < num_blocks; ++b) {
        cache.base_block_parse_ok[b] = ParseBlockIntoParsedBlockInsns(
            cache.base_out.rpo_blocks[b], gp64, fp64, &cache.base_parsed_blocks[b],
            /*out_parsed_pn=*/nullptr);
        cache.target_sched_regions[b] = sched_model::ParseBlockForSchedModel(
            scheduled_cfg.rpo_blocks[b], b, sched_model::Phase::kSched2);
      }
      cache.cfg_proven_fp_spill_regs.clear();
      for (size_t bb = 0; bb < num_blocks; ++bb) {
        if (!cache.base_block_parse_ok[bb]) continue;
        absl::btree_set<int> bb_use_pinned;
        for (const ParsedBlockInsn& insn : cache.base_parsed_blocks[bb]) {
          if (insn.parsed.pattern.op == RtlOp::kUse && insn.parsed.pattern.children.size() == 1 &&
              insn.parsed.pattern.children[0].IsHardReg()) {
            InsertRegSpan(insn.parsed.pattern.children[0].RegNo(),
                          insn.parsed.pattern.children[0].mode, gp64, fp64, &bb_use_pinned);
          }
        }
        const absl::btree_set<int> bb_fp = CollectBlockProvenFpSpillRegs(
            cache.live_cfg, bb, cache.base_parsed_blocks[bb],
            cache.frame_slots.proven_reload_spill_offsets, bb_use_pinned, gp64, fp64);
        cache.cfg_proven_fp_spill_regs.insert(bb_fp.begin(), bb_fp.end());
      }
    }
    bool can_reuse_frame_and_bounds = true;
    if (reordered_blocks.contains(0) && !out->rpo_blocks.empty()) {
      const sched_model::MachineModel mm_b0 = sched_model::MachineModel::FromProfile(profile);
      auto has_interleaved_prologue = [&](const RtlBasicBlock& b0_blk) {
        const sched_model::ParsedSchedRegion reg =
            sched_model::ParseBlockForSchedModel(b0_blk, 0, sched_model::Phase::kSched2);
        if (!reg.valid) return true;
        const sched_model::PostReloadBodyBounds b0_bounds =
            sched_model::FindPostReloadBodyBounds(reg.sched_block, 0);
        return !sched_model::FindInterleavedPrologueSaveBodyIndices(reg.sched_block, b0_bounds, 0,
                                                                    mm_b0)
                    .empty();
      };
      if (has_interleaved_prologue(cache.base_out.rpo_blocks[0]) ||
          has_interleaved_prologue(out->rpo_blocks[0])) {
        can_reuse_frame_and_bounds = false;
      }
    }
    if (can_reuse_frame_and_bounds) {
      for (size_t rb : reordered_blocks) {
        if (rb >= cache.base_parsed_blocks.size() || !cache.base_block_parse_ok[rb]) {
          can_reuse_frame_and_bounds = false;
          break;
        }
        bool rb_has_call = false;
        bool rb_has_non_prologue_stack_access = false;
        for (const ParsedBlockInsn& insn : cache.base_parsed_blocks[rb]) {
          const RtlExpr& pat = insn.parsed.pattern;
          if (ExprContainsOp(pat, RtlOp::kCall)) {
            rb_has_call = true;
          }
          if (IsNonPrologueNonSpillSpStore(pat, cache.frame_slots)) {
            can_reuse_frame_and_bounds = false;
            break;
          }
          pat.Visit([&](const RtlExpr& e) {
            if (!can_reuse_frame_and_bounds) {
              return;
            }
            if (e.IsSet() && e.SetDest().IsMem() && !e.SetDest().children.empty()) {
              if (const std::optional<int64_t> off =
                      ExtractStackBaseOffset(e.SetDest().children[0], kMipsSpRegno);
                  off.has_value() && !cache.frame_slots.prologue_save_offsets.contains(*off)) {
                rb_has_non_prologue_stack_access = true;
                if (!cache.frame_slots.read_back_sp_offsets.contains(*off)) {
                  can_reuse_frame_and_bounds = false;
                  return;
                }
              }
            }
            if (!rb_has_non_prologue_stack_access && e.IsMem() && !e.children.empty()) {
              if (const std::optional<int64_t> sp_off =
                      ExtractStackBaseOffset(e.children[0], kMipsSpRegno);
                  sp_off.has_value() &&
                  !cache.frame_slots.prologue_save_offsets.contains(*sp_off)) {
                rb_has_non_prologue_stack_access = true;
              } else if (ExtractStackBaseOffset(e.children[0], kMipsFpRegno).has_value()) {
                rb_has_non_prologue_stack_access = true;
              }
            }
          });
          if (!can_reuse_frame_and_bounds) {
            break;
          }
        }
        if (rb_has_call && rb_has_non_prologue_stack_access) {
          can_reuse_frame_and_bounds = false;
        }
        if (!can_reuse_frame_and_bounds) {
          break;
        }
      }
    }
    const Stage3RoundRobinCache rr_cache{
        .facts_s2 = &cache.facts_s2,
        .live_cfg = &cache.live_cfg,
        .stack_bounds = can_reuse_frame_and_bounds ? &cache.stack_bounds : nullptr,
        .frame_slots = can_reuse_frame_and_bounds ? &cache.frame_slots : nullptr,
        .base_parsed_blocks = &cache.base_parsed_blocks,
        .base_block_parse_ok = &cache.base_block_parse_ok,
        .cfg_proven_fp_spill_regs = &cache.cfg_proven_fp_spill_regs,
        .target_sched_regions = &cache.target_sched_regions,
    };
    absl::btree_set<size_t> rr_blocks;
    for (size_t rb : reordered_blocks) {
      if (!skip_rr_blocks.contains(rb)) {
        rr_blocks.insert(rb);
      }
    }
    if (!rr_blocks.empty()) {
      RunVerifiedRoundRobinPostPass(out, scheduled_cfg, profile, gp64, fp64, &rr_blocks,
                                    /*two_reg_spill_only=*/true, &guided_blocks, &rr_cache,
                                    /*out_clobber_barrier_cfg=*/nullptr,
                                    &skip_clobber_bypass_blocks);
    }
    if (!cache.synth_in_equivs_computed) {
      cache.synth_in_equivs_computed = true;
      RtlControlFlowGraph synth_in = scheduled_cfg;
      SynthesizePostReloadMemRegEquivNotes(&synth_in, profile);
      cache.synth_in_equivs.assign(synth_in.rpo_blocks.size(), {});
      for (size_t b = 0; b < synth_in.rpo_blocks.size(); ++b) {
        for (const std::string& in_str : synth_in.rpo_blocks[b].instructions) {
          auto in_pn = ParsePatternAndNotes(in_str);
          if (!in_pn.ok()) continue;
          for (const RtlRegNote& note : in_pn->reg_notes) {
            if (note.kind == RtlMachineMode::kRegEquiv && note.datum.op == RtlOp::kMem) {
              cache.synth_in_equivs[b].emplace_back(in_pn->pattern, note.datum);
            }
          }
        }
      }
    }
    ReconcileMemRegEquivNotesForReorderedBlocks(out, scheduled_cfg, reordered_blocks, profile, gp64,
                                                fp64, &cache.synth_in_equivs);
    if (single_reordered) {
      constexpr size_t kMaxReconciledCachePerBlock = 256;
      auto& rmap = cache.reconciled_single_block_cache[single_b];
      if (rmap.size() < kMaxReconciledCachePerBlock) {
        rmap.emplace(std::move(rkey), out->rpo_blocks[single_b]);
      }
    }
  }
}

}  // namespace

void ClearStage3PerBlockMemoCaches() {
  ThreadLocalStage3WholeCfgMemoRing().Clear();
  ThreadLocalUnschedBlockCache().Clear();
  ThreadLocalContigBlockCache().Clear();
  ThreadLocalEnumBlockCache().Clear();
}

RtlControlFlowGraph InvertScheduleBlock(const RtlControlFlowGraph& scheduled_cfg) {
  const CompilationProfile default_profile{.optimize_level = 2, .c_flags = {"-O2"}};
  return InvertScheduleBlock(scheduled_cfg, default_profile);
}

RtlControlFlowGraph InvertScheduleBlock(const RtlControlFlowGraph& scheduled_cfg,
                                        const CompilationProfile& profile) {
  return InvertScheduleBlockWithChoices(scheduled_cfg, profile, /*assignments=*/{},
                                        /*out_choices=*/nullptr);
}

RtlControlFlowGraph InvertScheduleBlockWithChoices(const RtlControlFlowGraph& scheduled_cfg,
                                                   const CompilationProfile& profile,
                                                   const StageAssignments& assignments,
                                                   std::vector<ChoicePoint>* out_choices,
                                                   const StageGuidance& guidance) {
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
  const bool emit_choices = (out_choices != nullptr || !assignments.empty());
  if (ran_sched) {
    if (scheduled_cfg.pass == RtlPassKind::kSched) {
      UnscheduleSched1WithModel(&out, profile, guidance);
      // Mirrors `combine.c:2134-2160` (`i3_subst_into_i2`) + `sched.c:2779-3018`:
      // restore pre-`sched1` `[REG_UNUSED(rev scratch), REG_DEAD]` note order on
      // hard-reg/`MEM`-dest `PARALLEL`s with distinct-mode `(clobber (scratch:M))`.
      auto is_scratch_unused = [](const RtlRegNote& rn) {
        return rn.kind == RtlMachineMode::kRegUnused && rn.datum.op == RtlOp::kScratch;
      };
      for (RtlBasicBlock& blk : out.rpo_blocks) {
        const bool synced = (blk.rtl_insns.size() == blk.instructions.size());
        for (size_t i = 0; i < blk.instructions.size(); ++i) {
          auto parsed = ParsePatternAndNotes(blk.instructions[i]);
          if (!parsed.ok() || !parsed->pattern.IsParallel() ||
              parsed->pattern.children.size() < 3 || !parsed->pattern.children[0].IsSet()) {
            continue;
          }
          const RtlExpr& dst = parsed->pattern.children[0].SetDest();
          if (!dst.IsHardReg() && !dst.IsMem()) continue;
          std::vector<RtlMachineMode> arm_modes;
          for (size_t c = 1; c < parsed->pattern.children.size(); ++c) {
            const RtlExpr& ch = parsed->pattern.children[c];
            if (ch.op == RtlOp::kClobber && ch.children.size() == 1 &&
                ch.children[0].op == RtlOp::kScratch) {
              arm_modes.push_back(ch.children[0].mode);
            }
          }
          if (arm_modes.size() < 2 ||
              std::equal(arm_modes.begin(), arm_modes.end(), arm_modes.rbegin())) {
            continue;
          }
          std::vector<RtlMachineMode> note_modes;
          bool seen_dead = false, has_dead_before_scratch = false;
          for (const RtlRegNote& rn : parsed->reg_notes) {
            if (rn.kind == RtlMachineMode::kRegDead) seen_dead = true;
            if (is_scratch_unused(rn)) {
              has_dead_before_scratch = has_dead_before_scratch || seen_dead;
              note_modes.push_back(rn.datum.mode);
            }
          }
          if (!has_dead_before_scratch || note_modes.size() != arm_modes.size() ||
              !std::equal(note_modes.begin(), note_modes.end(), arm_modes.rbegin())) {
            continue;
          }
          std::stable_partition(parsed->reg_notes.begin(), parsed->reg_notes.end(),
                                is_scratch_unused);
          blk.instructions[i] = FormatGccPrintRtlPatternAndNotes(
              parsed->pattern, parsed->reg_notes, parsed->bracketed_notes, /*call_fusage=*/{});
          if (synced) blk.rtl_insns[i].canonical_pattern = blk.instructions[i];
        }
      }
    } else if (scheduled_cfg.pass == RtlPassKind::kSched2) {
      ApplyStage3Sched2WithMemoizedPreimages(&out, scheduled_cfg, profile, gp64, fp64,
                                             flags.RunsSched1(), emit_choices, assignments,
                                             guidance, out_choices);
    }
  }
  if (scheduled_cfg.pass == RtlPassKind::kSched2) {
    PreserveBlockLabelsAndBarriers(&out);
    if (ran_sched) {
      RestoreSched2DeletedNoopMoves(&out, profile);
      if (flags.RunsSched1() && emit_choices) {
        ApplyStage3EarlyReturnNoopChoices(&out, scheduled_cfg, profile, assignments, out_choices);
        ApplyStage3CondExprNoopChoices(&out, scheduled_cfg, profile, assignments, out_choices);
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

RtlControlFlowGraph InvertThreadPrologueAndEpilogueInsns(const RtlControlFlowGraph& scheduled_cfg,
                                                         const CompilationProfile& profile) {
  return InvertThreadPrologueAndEpilogueInsnsWithChoices(scheduled_cfg, profile, /*assignments=*/{},
                                                         /*out_choices=*/nullptr);
}

// Mirrors `function.c:5516-5611` (`thread_prologue_and_epilogue_insns`) and
// `config/mips/mips.c:4587, 4891-5063` (`save_restore_insns` /
// `mips_expand_prologue`).
RtlControlFlowGraph InvertThreadPrologueAndEpilogueInsnsWithChoices(
    const RtlControlFlowGraph& scheduled_cfg, const CompilationProfile& profile,
    const StageAssignments& assignments, std::vector<ChoicePoint>* out_choices) {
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
  StripPrologueAndFinalizeEntryBlock(
      profile, flags, scheduled_cfg.pass, gp64, fp64, had_synced_rtl_insns, sp_info, shift_info,
      variadic_info, std::move(save_info), strip, assignments, out_choices, &insns, &out);
  return out;
}

void ApplyGuidedStage3SynthRetvalAlignment(
    RtlControlFlowGraph* out, const std::vector<std::vector<std::optional<size_t>>>& out_to_in_prov,
    const CompilationProfile& profile, const StageAssignments& assignments,
    const StageGuidance& guidance) {
  if (out == nullptr || guidance.preferred_input_insn_order.empty()) return;
  const sched_model::MachineModel mm = sched_model::MachineModel::FromProfile(profile);
  const sched_model::PostReloadStackBounds stack_bounds =
      sched_model::ComputePostReloadStackBounds(*out, mm);
  bool gp64 = false;
  bool fp64 = false;
  DetectMipsRegisterWidthFlags(*out, &profile, &gp64, &fp64);

  for (size_t b = 0; b < out->rpo_blocks.size() && b < out_to_in_prov.size(); ++b) {
    const auto git = guidance.preferred_input_insn_order.find(b);
    if (git == guidance.preferred_input_insn_order.end() || git->second.empty()) continue;
    const bool has_synth_tok = std::any_of(git->second.begin(), git->second.end(), [](size_t tok) {
      return IsStage3SynthRetvalToken(tok);
    });
    if (!has_synth_tok) continue;
    // Explicit non-zero `stage3_retval_align` choice takes precedence over guided alignment.
    const uint64_t align_cid = kStage3RetvalAlignPrefix | static_cast<uint64_t>(b);
    if (const auto ait = assignments.find(align_cid); ait != assignments.end() && ait->second > 0) {
      continue;
    }

    RtlBasicBlock& blk = out->rpo_blocks[b];
    const auto& prov_b = out_to_in_prov[b];
    const sched_model::ParsedSchedRegion region =
        sched_model::ParseBlockForSchedModel(blk, b, sched_model::Phase::kSched2);
    const int n = static_cast<int>(region.sched_block.size());
    if (!region.valid || n <= 1) continue;
    const sched_model::PostReloadBodyBounds bounds =
        sched_model::FindPostReloadBodyBounds(region.sched_block, b);
    if (bounds.epilogue_begin - bounds.prologue_end <= 1) continue;

    absl::btree_map<size_t, size_t> token_rank;
    for (size_t r = 0; r < git->second.size(); ++r) {
      token_rank.try_emplace(git->second[r], r);
    }

    struct SynthRvEntry {
      int sched_idx = -1;
      int dh = -1;
      int nregs = 1;
      bool is_call_arg_self_move = false;
      size_t rank = 0;
    };
    std::vector<SynthRvEntry> synth_rvs;
    absl::btree_set<int> all_rv_sis;
    for (int si = bounds.prologue_end; si < bounds.epilogue_begin; ++si) {
      const size_t orig_idx = region.sched_orig_indices[static_cast<size_t>(si)];
      if (orig_idx >= prov_b.size() || !prov_b[orig_idx].has_value() ||
          !IsStage3SynthRetvalToken(*prov_b[orig_idx])) {
        continue;
      }
      const auto rit = token_rank.find(*prov_b[orig_idx]);
      if (rit == token_rank.end()) continue;
      const sched_model::Insn& insn = region.sched_block[static_cast<size_t>(si)];
      if (!insn.pn.pattern.IsSet() || !insn.pn.pattern.SetDest().IsHardReg()) continue;
      const int dh = insn.pn.pattern.SetDest().RegNo();
      int call_arg_hr = -1;
      const bool is_call_arg = IsSynthPreSched2CallArgSelfMove(insn.pn, &call_arg_hr);
      const int nregs =
          std::max(1, MipsHardRegNregs(dh, insn.pn.pattern.SetDest().mode, gp64, fp64));
      synth_rvs.push_back(SynthRvEntry{
          .sched_idx = si,
          .dh = dh,
          .nregs = nregs,
          .is_call_arg_self_move = is_call_arg,
          .rank = rit->second,
      });
      all_rv_sis.insert(si);
    }
    if (synth_rvs.empty()) continue;

    absl::btree_map<int, std::vector<int>> insert_before;
    absl::btree_set<int> moved;
    for (const SynthRvEntry& rv : synth_rvs) {
      if (rv.is_call_arg_self_move) {
        int best_dest = rv.sched_idx;
        bool last_ranked_succeeds_rv = false;
        for (int dest_si = rv.sched_idx; dest_si > bounds.prologue_end; --dest_si) {
          const sched_model::Insn& crossed = region.sched_block[static_cast<size_t>(dest_si - 1)];
          const bool crosses_libcall_boundary = std::any_of(
              crossed.pn.reg_notes.begin(), crossed.pn.reg_notes.end(), [](const RtlRegNote& rn) {
                return rn.kind == RtlMachineMode::kRegLibcall ||
                       rn.kind == RtlMachineMode::kRegRetval;
              });
          if (crossed.kind == sched_model::Insn::Kind::kCall ||
              crossed.kind == sched_model::Insn::Kind::kJump || crosses_libcall_boundary ||
              PatternWritesOrClobbersHardRegSpan(crossed.pn.pattern, rv.dh, rv.nregs, gp64, fp64)) {
            break;
          }
          const size_t crossed_orig = region.sched_orig_indices[static_cast<size_t>(dest_si - 1)];
          if (crossed_orig < prov_b.size() && prov_b[crossed_orig].has_value()) {
            if (const auto cit = token_rank.find(*prov_b[crossed_orig]); cit != token_rank.end()) {
              if (cit->second < rv.rank) {
                break;
              }
              last_ranked_succeeds_rv = true;
            }
          }
          if (last_ranked_succeeds_rv && !SplitsAdjacentReloadPairAtBoundary(
                                             region.sched_block, dest_si - 1, bounds.prologue_end,
                                             bounds.epilogue_begin, all_rv_sis, mm, stack_bounds)) {
            best_dest = dest_si - 1;
          }
        }
        if (best_dest < rv.sched_idx) {
          moved.insert(rv.sched_idx);
          insert_before[best_dest].push_back(rv.sched_idx);
        }
        continue;
      }

      int best_dest = rv.sched_idx + 1;
      bool last_ranked_precedes_rv = false;
      for (int dest_si = rv.sched_idx + 2; dest_si <= bounds.epilogue_begin; ++dest_si) {
        const sched_model::Insn& crossed = region.sched_block[static_cast<size_t>(dest_si - 1)];
        const bool crosses_libcall_boundary = std::any_of(
            crossed.pn.reg_notes.begin(), crossed.pn.reg_notes.end(), [](const RtlRegNote& rn) {
              return rn.kind == RtlMachineMode::kRegLibcall ||
                     rn.kind == RtlMachineMode::kRegRetval;
            });
        if (crossed.kind == sched_model::Insn::Kind::kCall ||
            crossed.kind == sched_model::Insn::Kind::kJump || crosses_libcall_boundary ||
            crossed.pn.pattern.ContainsReg(rv.dh) || crossed.pn.pattern.ContainsReg(rv.dh + 1)) {
          break;
        }
        const size_t crossed_orig = region.sched_orig_indices[static_cast<size_t>(dest_si - 1)];
        if (crossed_orig < prov_b.size() && prov_b[crossed_orig].has_value()) {
          if (const auto cit = token_rank.find(*prov_b[crossed_orig]); cit != token_rank.end()) {
            if (cit->second > rv.rank) {
              break;
            }
            last_ranked_precedes_rv = true;
          }
        }
        if (last_ranked_precedes_rv && (dest_si == bounds.epilogue_begin ||
                                        !SplitsAdjacentReloadPairAtBoundary(
                                            region.sched_block, dest_si, bounds.prologue_end,
                                            bounds.epilogue_begin, all_rv_sis, mm, stack_bounds))) {
          best_dest = dest_si;
        }
      }
      if (best_dest > rv.sched_idx + 1) {
        moved.insert(rv.sched_idx);
        insert_before[best_dest].push_back(rv.sched_idx);
      }
    }
    if (moved.empty()) continue;

    std::vector<int> perm;
    perm.reserve(static_cast<size_t>(n));
    for (int si = 0; si <= n; ++si) {
      if (const auto it = insert_before.find(si); it != insert_before.end()) {
        perm.insert(perm.end(), it->second.begin(), it->second.end());
      }
      if (si < n && !moved.contains(si)) perm.push_back(si);
    }
    if (static_cast<int>(perm.size()) == n) {
      ApplyReorderedSchedRegion(&blk, region, perm);
    }
  }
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

namespace {

std::string CanonicalCorePatternKey(const std::string& insn_str) {
  auto parsed = ParsePatternAndNotes(insn_str);
  if (!parsed.ok()) {
    return insn_str;
  }
  const RtlExpr& pat = parsed->pattern;
  if (pat.op == RtlOp::kParallel && pat.children.size() >= 2 && pat.children[0].IsSet()) {
    bool rest_clobbers = true;
    for (size_t i = 1; i < pat.children.size(); ++i) {
      if (pat.children[i].op != RtlOp::kClobber) {
        rest_clobbers = false;
        break;
      }
    }
    if (rest_clobbers) {
      return pat.children[0].ToSexprString();
    }
  }
  return pat.ToSexprString();
}

}  // namespace

std::vector<std::vector<std::optional<size_t>>> BuildStage3OutputInsnProvenance(
    const RtlControlFlowGraph& in_cfg, const RtlControlFlowGraph& out_cfg) {
  std::vector<std::vector<std::optional<size_t>>> prov(out_cfg.rpo_blocks.size());
  if (in_cfg.rpo_blocks.size() != out_cfg.rpo_blocks.size()) {
    return prov;
  }
  for (size_t b = 0; b < out_cfg.rpo_blocks.size(); ++b) {
    const auto& in_insns = in_cfg.rpo_blocks[b].instructions;
    const auto& out_insns = out_cfg.rpo_blocks[b].instructions;
    absl::btree_map<std::string, std::vector<size_t>> exact_buckets;
    absl::btree_map<std::string, std::vector<size_t>> core_buckets;
    for (size_t i = 0; i < in_insns.size(); ++i) {
      auto parsed = ParsePatternAndNotes(in_insns[i]);
      const std::string exact = parsed.ok() ? parsed->pattern.ToSexprString() : in_insns[i];
      exact_buckets[exact].push_back(i);
      core_buckets[CanonicalCorePatternKey(in_insns[i])].push_back(i);
    }
    std::vector<bool> used(in_insns.size(), false);
    absl::btree_map<std::string, size_t> exact_cur;
    absl::btree_map<std::string, size_t> core_cur;
    absl::btree_map<int, size_t> synth_retval_occ;
    prov[b].assign(out_insns.size(), std::nullopt);
    for (size_t o = 0; o < out_insns.size(); ++o) {
      auto parsed = ParsePatternAndNotes(out_insns[o]);
      const std::string exact = parsed.ok() ? parsed->pattern.ToSexprString() : out_insns[o];
      std::optional<size_t> matched;
      if (const auto it = exact_buckets.find(exact); it != exact_buckets.end()) {
        size_t& cur = exact_cur[exact];
        while (cur < it->second.size() && used[it->second[cur]]) ++cur;
        if (cur < it->second.size()) {
          matched = it->second[cur++];
        }
      }
      if (!matched.has_value()) {
        const std::string core = CanonicalCorePatternKey(out_insns[o]);
        if (const auto it = core_buckets.find(core); it != core_buckets.end()) {
          size_t& cur = core_cur[core];
          while (cur < it->second.size() && used[it->second[cur]]) ++cur;
          if (cur < it->second.size()) {
            matched = it->second[cur++];
          }
        }
      }
      if (matched.has_value()) {
        used[*matched] = true;
        prov[b][o] = *matched;
      } else if (o < out_cfg.rpo_blocks[b].rtl_insns.size() &&
                 out_cfg.rpo_blocks[b].rtl_insns[o].is_synthetic_rtl_expansion && parsed.ok()) {
        int dh = -1;
        if (IsNoConflictSynthRetvalDiSelfMove(*parsed, &dh) ||
            IsSynthPreSched2CallArgSelfMove(*parsed, &dh)) {
          prov[b][o] = MakeStage3SynthRetvalToken(dh, synth_retval_occ[dh]++);
        }
      }
    }
  }
  return prov;
}

std::vector<std::vector<std::pair<size_t, size_t>>> BuildStage3OutputMustPrecede(
    const RtlControlFlowGraph& sched2_cfg_x, const RtlControlFlowGraph& out_cfg,
    const std::vector<std::vector<std::optional<size_t>>>& prov,
    const CompilationProfile& profile) {
  std::vector<std::vector<std::pair<size_t, size_t>>> all_edges(out_cfg.rpo_blocks.size());
  if (sched2_cfg_x.rpo_blocks.size() != out_cfg.rpo_blocks.size() ||
      prov.size() != out_cfg.rpo_blocks.size()) {
    return all_edges;
  }
  const sched_model::MachineModel mm = sched_model::MachineModel::FromProfile(profile);
  const sched_model::PostReloadStackBounds stack_bounds =
      sched_model::ComputePostReloadStackBounds(out_cfg, mm);
  const sched_model::RegFacts facts_target =
      sched_model::RegFacts::FromCfg(sched2_cfg_x, profile, sched_model::Phase::kSched2);
  const sched_model::RegFacts facts_out =
      sched_model::RegFacts::FromCfg(out_cfg, profile, sched_model::Phase::kSched2);
  RtlControlFlowGraph target_live = sched2_cfg_x;
  if (target_live.sideband.basic_block_live_at_start.empty()) {
    ReconstructRtlLiveness(&target_live, profile,
                           {.reload_completed = true, .update_reg_notes = false});
  }
  for (size_t b = 0; b < out_cfg.rpo_blocks.size(); ++b) {
    const sched_model::ParsedSchedRegion target_reg = sched_model::ParseBlockForSchedModel(
        sched2_cfg_x.rpo_blocks[b], b, sched_model::Phase::kSched2);
    const sched_model::ParsedSchedRegion out_reg =
        sched_model::ParseBlockForSchedModel(out_cfg.rpo_blocks[b], b, sched_model::Phase::kSched2);
    if (!target_reg.valid || !out_reg.valid || out_reg.sched_block.size() <= 1 ||
        out_reg.has_mid_block_loop_barrier || target_reg.has_mid_block_loop_barrier) {
      continue;
    }
    absl::btree_map<size_t, int> target_orig_to_sched;
    for (size_t t = 0; t < target_reg.sched_orig_indices.size(); ++t) {
      target_orig_to_sched[target_reg.sched_orig_indices[t]] = static_cast<int>(t);
    }
    std::vector<int> out_to_target(out_reg.sched_block.size(), -1);
    for (size_t o = 0; o < out_reg.sched_orig_indices.size(); ++o) {
      const size_t orig_o = out_reg.sched_orig_indices[o];
      if (orig_o < prov[b].size() && prov[b][orig_o].has_value()) {
        if (const auto it = target_orig_to_sched.find(*prov[b][orig_o]);
            it != target_orig_to_sched.end()) {
          out_to_target[o] = it->second;
        }
      }
    }
    absl::btree_set<int> live_at_end;
    for (int succ : sched2_cfg_x.rpo_blocks[b].successors) {
      if (const auto it = target_live.sideband.basic_block_live_at_start.find(succ);
          it != target_live.sideband.basic_block_live_at_start.end()) {
        live_at_end.insert(it->second.begin(), it->second.end());
      }
    }
    std::vector<std::pair<int, int>> reload_in_to_owner;
    std::vector<std::pair<int, int>> reload_out_to_owner;
    for (size_t o = 0; o + 1 < out_reg.sched_block.size(); ++o) {
      const int t0 = out_to_target[o];
      const int t1 = out_to_target[o + 1];
      if (t0 < 0 || t1 < 0) continue;
      if (sched_model::IsAdjacentMdOutputReloadPair(out_reg.sched_block[o],
                                                    out_reg.sched_block[o + 1])) {
        reload_out_to_owner.emplace_back(t1, t0);
        continue;
      }
      if (sched_model::IsAdjacentReloadContiguityPair(
              out_reg.sched_block[o], out_reg.sched_block[o + 1], mm, stack_bounds)) {
        const RtlExpr& p1 = out_reg.sched_block[o + 1].pn.pattern;
        const bool second_is_output_spill =
            p1.op == RtlOp::kSet && p1.children.size() == 2 && p1.SetDest().op == RtlOp::kMem;
        if (second_is_output_spill) {
          reload_out_to_owner.emplace_back(t1, t0);
        } else {
          reload_in_to_owner.emplace_back(t0, t1);
        }
      }
    }
    const std::vector<std::pair<int, int>> sched_edges =
        sched_model::detail::ExtractSched2OutputMustPrecede(
            target_reg.sched_block, out_reg.sched_block, out_to_target, facts_target, facts_out, mm,
            live_at_end, reload_in_to_owner, reload_out_to_owner);
    all_edges[b].reserve(sched_edges.size());
    for (const auto& [u, v] : sched_edges) {
      all_edges[b].emplace_back(out_reg.sched_orig_indices[static_cast<size_t>(u)],
                                out_reg.sched_orig_indices[static_cast<size_t>(v)]);
    }
  }
  return all_edges;
}

RtlControlFlowGraph CanonicalizeBlock0PrologueForSched2Replay(const RtlControlFlowGraph& cfg,
                                                              const CompilationProfile& profile) {
  RtlControlFlowGraph replay_check_cfg = cfg;
  if (replay_check_cfg.rpo_blocks.empty()) {
    return replay_check_cfg;
  }
  const sched_model::MachineModel mm = sched_model::MachineModel::FromProfile(profile);
  RtlBasicBlock& blk0 = replay_check_cfg.rpo_blocks[0];
  const sched_model::ParsedSchedRegion reg0 =
      sched_model::ParseBlockForSchedModel(blk0, 0, sched_model::Phase::kSched2);
  if (!reg0.valid || reg0.has_mid_block_loop_barrier) {
    return replay_check_cfg;
  }
  const sched_model::PostReloadBodyBounds bounds0 =
      sched_model::FindPostReloadBodyBounds(reg0.sched_block, 0);
  if (sched_model::FindInterleavedPrologueSaveBodyIndices(reg0.sched_block, bounds0, 0, mm)
          .empty()) {
    return replay_check_cfg;
  }
  const sched_model::Block0ProloguePlan plan =
      sched_model::AnalyzeBlock0ProloguePlan(reg0.sched_block, bounds0, mm);
  const int n0 = static_cast<int>(reg0.sched_block.size());
  std::vector<int> perm;
  perm.reserve(static_cast<size_t>(n0));
  for (int i = 0; i < plan.insert_pos; ++i) {
    if (!plan.prologue_indices.contains(i)) perm.push_back(i);
  }
  perm.insert(perm.end(), plan.canonical_order.begin(), plan.canonical_order.end());
  for (int i = plan.insert_pos; i < n0; ++i) {
    if (!plan.prologue_indices.contains(i)) perm.push_back(i);
  }
  if (!plan.canonical_order.empty() && static_cast<int>(perm.size()) == n0) {
    const std::vector<std::string> orig_insns = blk0.instructions;
    const std::vector<RtlInsn> orig_rtl = blk0.rtl_insns;
    const bool synced = (orig_rtl.size() == orig_insns.size());
    for (int pos = 0; pos < n0; ++pos) {
      const size_t dst = reg0.sched_orig_indices[static_cast<size_t>(pos)];
      const size_t src =
          reg0.sched_orig_indices[static_cast<size_t>(perm[static_cast<size_t>(pos)])];
      blk0.instructions[dst] = orig_insns[src];
      if (synced) blk0.rtl_insns[dst] = orig_rtl[src];
    }
  }
  return replay_check_cfg;
}

}  // namespace rom_nom_nom::lifter
