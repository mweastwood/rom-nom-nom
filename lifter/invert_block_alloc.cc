#include "lifter/invert_block_alloc.h"

#include <algorithm>
#include <cstddef>
#include <string>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "core/compiler_flags.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "lifter/mips_reg_alloc_common.h"

namespace rom_nom_nom::lifter {
namespace {

struct RestoredScratchClobber {
  int regno = -1;
  RtlMachineMode mode = RtlMachineMode::kNone;
  bool consumed_in_notes = false;
};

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
        absl::StrCat("InvertBlockAlloc: negative register number ", expr.RegNo()));
  }
  for (const RtlExpr& child : expr.children) {
    absl::Status status = ValidateRegNumbers(child);
    if (!status.ok()) {
      return status;
    }
  }
  return absl::OkStatus();
}

RtlExpr* MutableUnwrapInsnContainer(RtlExpr* expr) {
  if ((expr->op == RtlOp::kInsn || expr->op == RtlOp::kJumpInsn || expr->op == RtlOp::kCallInsn) &&
      !expr->children.empty()) {
    return &expr->children[0];
  }
  return expr;
}

bool RestoreScratchClobbersInInsn(RtlPatternAndNotes* parsed, const MipsTargetConfig& mips_cfg,
                                  const HardRegSet& fixed_regs,
                                  absl::btree_map<int, int>* restored_scratch_set_counts,
                                  absl::btree_map<int, int>* restored_scratch_death_counts,
                                  int* block_scratches, int* total_scratches_seen,
                                  int* last_restored_scratch_ordinal) {
  if (parsed->pattern.op == RtlOp::kCallInsn) {
    return false;
  }
  RtlExpr* inner = MutableUnwrapInsnContainer(&parsed->pattern);
  if (!IsMipsMatchScratchParallel(*inner)) {
    return false;
  }

  // `config/mips/mips.md:2485-2574` (`fix_trunc*`): when the destination is an
  // FPR (`alternative 1`), the FPR scratch constraint is `*X`, so any FPR
  // clobber is not a `block_alloc` `(match_scratch ...)` allocation.
  bool is_fpr_dest_fix = false;
  for (const RtlExpr& elem : inner->children) {
    if (elem.op == RtlOp::kSet && elem.children.size() == 2 && elem.children[1].op == RtlOp::kFix &&
        elem.children[0].IsReg() && !elem.children[0].IsArgPointerReg() &&
        elem.children[0].RegNo() >= kFirstFprRegnum && elem.children[0].RegNo() <= kLastFprRegnum) {
      is_fpr_dest_fix = true;
      break;
    }
  }

  std::vector<RestoredScratchClobber> restored_scratches;
  for (RtlExpr& elem : inner->children) {
    if (elem.op == RtlOp::kClobber && elem.children.size() == 1 &&
        elem.children[0].op == RtlOp::kScratch) {
      ++(*block_scratches);
      ++(*total_scratches_seen);
      continue;
    }
    if (elem.op == RtlOp::kClobber && elem.children.size() == 1 && elem.children[0].IsReg() &&
        !elem.children[0].IsArgPointerReg()) {
      const int regno = elem.children[0].RegNo();
      const RtlMachineMode mode = elem.children[0].mode;
      const std::string raw_mode = elem.children[0].raw_mode;
      if (is_fpr_dest_fix && regno >= kFirstFprRegnum && regno <= kLastFprRegnum) {
        continue;
      }
      if (regno >= 0 && regno < kMipsFirstPseudoRegister && !fixed_regs.TestBit(regno)) {
        const int span = HardRegnoNregs(regno, {mode, raw_mode}, mips_cfg);
        for (int k = regno; k < regno + span && k < kMipsFirstPseudoRegister; ++k) {
          (*restored_scratch_set_counts)[k] += 1;
        }
        restored_scratches.push_back(RestoredScratchClobber{
            .regno = regno,
            .mode = mode,
            .consumed_in_notes = false,
        });
        elem.children[0] = RtlExpr::MakeScratch(mode);
        ++(*block_scratches);
        ++(*total_scratches_seen);
        *last_restored_scratch_ordinal = *total_scratches_seen;
      }
    }
  }

  if (restored_scratches.empty()) {
    return false;
  }

  // In GCC (`flow.c:mark_set_1`), the `REG_UNUSED` note attached for a
  // `(clobber (scratch:M))` shares the exact same `SCRATCH` rtx pointer as the
  // clobber operand, so `block_alloc` mutates both in-place to `(reg:M regno)`.
  // Restore matching `REG_UNUSED` notes back to `(scratch:M)` in forward order.
  for (RtlRegNote& note : parsed->reg_notes) {
    if (note.kind == RtlMachineMode::kRegUnused && note.datum.IsReg()) {
      for (RestoredScratchClobber& restored : restored_scratches) {
        if (!restored.consumed_in_notes && restored.regno == note.datum.RegNo() &&
            restored.mode == note.datum.mode) {
          note.datum = RtlExpr::MakeScratch(restored.mode);
          (*restored_scratch_death_counts)[restored.regno] += 1;
          restored.consumed_in_notes = true;
          break;
        }
      }
    }
  }

  return true;
}

absl::Status ValidateSideband(const RtlSidebandState& sideband) {
  for (const auto& [pseudo, hard] : sideband.reg_renumber) {
    if (pseudo < kMipsFirstPseudoRegister) {
      return absl::InvalidArgumentError(absl::StrCat("InvertBlockAlloc: invalid reg_renumber key ",
                                                     pseudo, " (< ", kMipsFirstPseudoRegister,
                                                     ")"));
    }
    if (hard < -1 || hard >= kMipsFirstPseudoRegister) {
      return absl::InvalidArgumentError(absl::StrCat(
          "InvertBlockAlloc: invalid reg_renumber target ", hard, " for pseudo ", pseudo));
    }
  }
  for (const auto& [regno, refs] : sideband.reg_n_refs) {
    (void)refs;
    if (regno < 0) {
      return absl::InvalidArgumentError(
          absl::StrCat("InvertBlockAlloc: negative regno in reg_n_refs: ", regno));
    }
  }
  for (const auto& [regno, sets] : sideband.reg_n_sets) {
    (void)sets;
    if (regno < 0) {
      return absl::InvalidArgumentError(
          absl::StrCat("InvertBlockAlloc: negative regno in reg_n_sets: ", regno));
    }
  }
  for (const auto& [regno, deaths] : sideband.reg_n_deaths) {
    (void)deaths;
    if (regno < 0) {
      return absl::InvalidArgumentError(
          absl::StrCat("InvertBlockAlloc: negative regno in reg_n_deaths: ", regno));
    }
  }
  for (const auto& [regno, len] : sideband.reg_live_length) {
    (void)len;
    if (regno < 0) {
      return absl::InvalidArgumentError(
          absl::StrCat("InvertBlockAlloc: negative regno in reg_live_length: ", regno));
    }
  }
  for (const auto& [regno, calls] : sideband.reg_n_calls_crossed) {
    (void)calls;
    if (regno < 0) {
      return absl::InvalidArgumentError(
          absl::StrCat("InvertBlockAlloc: negative regno in reg_n_calls_crossed: ", regno));
    }
  }
  for (const auto& [bb_idx, live_regs] : sideband.basic_block_live_at_start) {
    if (bb_idx < 0) {
      return absl::InvalidArgumentError(absl::StrCat(
          "InvertBlockAlloc: negative basic_block_live_at_start block index ", bb_idx));
    }
    for (int regno : live_regs) {
      if (regno < 0) {
        return absl::InvalidArgumentError(
            absl::StrCat("InvertBlockAlloc: negative regno in basic_block_live_at_start: ", regno));
      }
    }
  }
  for (int regno : sideband.saved_gpr_regnos) {
    if (regno < 0 || regno >= kMipsFirstPseudoRegister) {
      return absl::InvalidArgumentError(
          absl::StrCat("InvertBlockAlloc: invalid saved_gpr_regno ", regno));
    }
  }
  for (int regno : sideband.saved_fpr_regnos) {
    if (regno < 0 || regno >= kMipsFirstPseudoRegister) {
      return absl::InvalidArgumentError(
          absl::StrCat("InvertBlockAlloc: invalid saved_fpr_regno ", regno));
    }
  }
  return absl::OkStatus();
}

}  // namespace

absl::StatusOr<RtlControlFlowGraph> InvertBlockAlloc(const RtlControlFlowGraph& lreg_cfg,
                                                     const CompilationProfile& profile) {
  if (lreg_cfg.rpo_blocks.empty()) {
    return absl::InvalidArgumentError("InvertBlockAlloc: input CFG has no basic blocks");
  }

  const size_t num_blocks = lreg_cfg.rpo_blocks.size();
  absl::Status sideband_status = ValidateSideband(lreg_cfg.sideband);
  if (!sideband_status.ok()) {
    return sideband_status;
  }

  ParsedCompilerFlags flags = ParsedCompilerFlags::DefaultO2WaG();
  if (!profile.c_flags.empty()) {
    flags = ParsedCompilerFlags::Parse(profile.c_flags);
  } else {
    flags.ApplyOptimizationLevelDefaults(profile.optimize_level);
  }
  MipsTargetConfig mips_cfg = ExtractMipsTargetConfig(flags);
  for (const std::string& tok : flags.raw_tokens) {
    if (tok == "-mgp64" || tok == "-mips3" || tok == "-mips4") {
      mips_cfg.gp_64bit = true;
    } else if (tok == "-mgp32" || tok == "-mips1" || tok == "-mips2") {
      mips_cfg.gp_64bit = false;
    }
    if (tok == "-mfp64" || tok == "-mips3" || tok == "-mips4") {
      mips_cfg.float_64bit = true;
    } else if (tok == "-mfp32" || tok == "-mips1" || tok == "-mips2") {
      mips_cfg.float_64bit = false;
    }
  }
  const HardRegSet fixed_regs = FixedRegSet(mips_cfg);

  // Neither `local_alloc()` nor `block_alloc()` (`local-alloc.c`) ever
  // modifies `regs_ever_live`; `mark_home_live()` and `mark_scratch_live()`
  // run exclusively inside `reload()` (`reload1.c:483-506, 2426-2450`).
  // Leave `saved_gpr_regnos` / `saved_fpr_regnos` untouched here — all
  // post-reload `regs_ever_live` pruning lives atomically in `InvertReload`.
  RtlControlFlowGraph out = lreg_cfg;
  out.pass = RtlPassKind::kLreg;
  out.sideband.reg_renumber.clear();

  absl::btree_map<int, int> restored_scratch_set_counts;
  absl::btree_map<int, int> restored_scratch_death_counts;
  int max_scratch_in_block = 0;
  int total_scratches_seen = 0;
  int last_restored_scratch_ordinal = 0;

  for (size_t b = 0; b < num_blocks; ++b) {
    RtlBasicBlock& blk = out.rpo_blocks[b];
    int block_scratches = 0;
    for (size_t succ : blk.successors) {
      if (succ >= num_blocks) {
        return absl::InvalidArgumentError(absl::StrCat("InvertBlockAlloc: block ", b,
                                                       " has out-of-bounds successor ", succ,
                                                       " (num_blocks=", num_blocks, ")"));
      }
    }
    for (size_t target : blk.addr_vec_targets) {
      if (target >= num_blocks) {
        return absl::InvalidArgumentError(absl::StrCat("InvertBlockAlloc: block ", b,
                                                       " has out-of-bounds addr_vec target ",
                                                       target, " (num_blocks=", num_blocks, ")"));
      }
    }

    bool modified_block = false;
    for (size_t ii = 0; ii < blk.instructions.size(); ++ii) {
      std::string& pat_str = blk.instructions[ii];
      absl::StatusOr<RtlPatternAndNotes> parsed = ParsePatternAndNotes(pat_str);
      if (!parsed.ok()) {
        return parsed.status();
      }
      if (parsed->pattern.IsNil() || ContainsUnknownOp(parsed->pattern)) {
        return absl::InvalidArgumentError(absl::StrCat(
            "InvertBlockAlloc: unrecognized RTL op in instruction pattern: ", pat_str));
      }
      absl::Status reg_status = ValidateRegNumbers(parsed->pattern);
      if (!reg_status.ok()) {
        return reg_status;
      }
      for (const RtlRegNote& note : parsed->reg_notes) {
        if (ContainsUnknownOp(note.datum)) {
          return absl::InvalidArgumentError(
              absl::StrCat("InvertBlockAlloc: unrecognized RTL op in note: ", pat_str));
        }
        absl::Status note_reg_status = ValidateRegNumbers(note.datum);
        if (!note_reg_status.ok()) {
          return note_reg_status;
        }
      }

      if (flags.opt_level > 0 && RestoreScratchClobbersInInsn(
                                     &(*parsed), mips_cfg, fixed_regs, &restored_scratch_set_counts,
                                     &restored_scratch_death_counts, &block_scratches,
                                     &total_scratches_seen, &last_restored_scratch_ordinal)) {
        pat_str = FormatGccPrintRtlPatternAndNotes(parsed->pattern, parsed->reg_notes,
                                                   parsed->bracketed_notes, /*call_fusage=*/{});
        modified_block = true;
      }
    }
    max_scratch_in_block = std::max(max_scratch_in_block, block_scratches);
    if (modified_block) {
      const std::vector<RtlInsn> prev_rtl = blk.rtl_insns;
      blk.SyncRtlInsnsFromInstructions();
      for (size_t k = 0; k < prev_rtl.size() && k < blk.rtl_insns.size(); ++k) {
        if (prev_rtl[k].has_explicit_call_fusage && !blk.rtl_insns[k].has_explicit_call_fusage) {
          blk.rtl_insns[k].has_explicit_call_fusage = true;
          blk.rtl_insns[k].call_fusage = prev_rtl[k].call_fusage;
        }
      }
    }
  }

  if (flags.opt_level > 0) {
    // `flow.c:1216, 1694-1695` (`propagate_block`) + `local-alloc.c:413, 424,
    // 1399`: `local_alloc` sets `scratch_list_length = (max_regno -
    // FIRST_PSEUDO_REGISTER) + max_scratch` and only allocates a `SCRATCH`
    // while `scratches_allocated++ < scratch_list_length`. Ensure `max_regno`
    // is large enough for the last allocated scratch restored across blocks.
    if (last_restored_scratch_ordinal > 0) {
      const int min_max_regno = kMipsFirstPseudoRegister +
                                std::max(0, last_restored_scratch_ordinal - max_scratch_in_block);
      out.sideband.max_regno = std::max(out.sideband.max_regno, min_max_regno);
    }
    // `flow.c:2046-2047` (`mark_set_1`) and `local-alloc.c:1396-1401`
    // (`block_alloc` / `alloc_qty_for_scratch`): pre-`local_alloc`
    // `(clobber (scratch:M))` operands are not hard-register `SET`/`CLOBBER`s
    // and are never counted in `reg_n_sets[hr]` / `reg_n_deaths[hr]`. Remove
    // the counts attributed to scratch hard regs restored back to `(scratch:M)`.
    for (const auto& [hr, cnt] : restored_scratch_set_counts) {
      if (const auto it = out.sideband.reg_n_sets.find(hr); it != out.sideband.reg_n_sets.end()) {
        it->second -= cnt;
        if (it->second <= 0) {
          out.sideband.reg_n_sets.erase(it);
        }
      }
    }
    for (const auto& [hr, cnt] : restored_scratch_death_counts) {
      if (const auto it = out.sideband.reg_n_deaths.find(hr);
          it != out.sideband.reg_n_deaths.end()) {
        it->second -= cnt;
        if (it->second <= 0) {
          out.sideband.reg_n_deaths.erase(it);
        }
      }
    }
  }

  return out;
}

absl::StatusOr<RtlControlFlowGraph> InvertBlockAlloc(const RtlControlFlowGraph& lreg_cfg) {
  return InvertBlockAlloc(lreg_cfg, {.optimize_level = 2, .c_flags = {"-O2"}});
}

}  // namespace rom_nom_nom::lifter
