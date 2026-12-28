#include "lifter/global_alloc_model.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"
#include "absl/functional/function_ref.h"
#include "absl/numeric/bits.h"
#include "absl/status/statusor.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "lifter/mips_reg_alloc_common.h"

namespace rom_nom_nom::lifter {
namespace {

bool SameMipsTargetConfig(const MipsTargetConfig& a, const MipsTargetConfig& b) {
  return a.gp_64bit == b.gp_64bit && a.float_64bit == b.float_64bit &&
         a.soft_float == b.soft_float && a.single_float == b.single_float &&
         a.omit_frame_pointer == b.omit_frame_pointer && a.caller_saves == b.caller_saves &&
         a.mem_move_cost_6 == b.mem_move_cost_6 && a.runs_sched1 == b.runs_sched1 &&
         a.expensive_optimizations == b.expensive_optimizations;
}

uint16_t InternCompiledMode(const RegModeInfo& mode, const MipsTargetConfig& mips_cfg,
                            std::vector<CompiledGlobalAllocTape::ModeInfo>* mode_table) {
  for (size_t i = 0; i < mode_table->size(); ++i) {
    if ((*mode_table)[i].mode.mode == mode.mode &&
        (*mode_table)[i].mode.raw_mode == mode.raw_mode) {
      return static_cast<uint16_t>(i);
    }
  }
  CompiledGlobalAllocTape::ModeInfo entry;
  entry.mode = mode;
  bool all_nregs_1 = true;
  for (int r = 0; r < kFirstPseudoRegister; ++r) {
    const int nr = HardRegnoNregs(r, mode, mips_cfg);
    entry.nregs_by_hr[r] = static_cast<uint8_t>(std::clamp(nr, 1, kFirstPseudoRegister));
    if (HardRegnoModeOk(r, mode, mips_cfg)) {
      entry.mode_ok.SetBit(r);
      if (nr != 1) {
        all_nregs_1 = false;
      }
    }
  }
  entry.uniform_nregs_1 = all_nregs_1 ? 1 : 0;
  mode_table->push_back(std::move(entry));
  return static_cast<uint16_t>(mode_table->size() - 1);
}

// Mirrors `global.c:365-430`: assigns allocno indices to unallocated live
// pseudos and populates sizes, single-block ownership, call-crossing counts,
// ref/live-length weights, target hard regs, and MIPS register classes
// (`regclass.c:631-978`, `config/mips/mips.h:2914-2929`).
void InitGlobalAllocnosAndClasses(
    const RtlControlFlowGraph& out, const RtlControlFlowGraph& liveness_cfg,
    const RtlControlFlowGraph& greg_cfg, const MipsTargetConfig& mips_cfg,
    const absl::btree_map<int, PseudoLivenessSummary>& pseudo_summaries,
    const absl::btree_map<int, RegModeInfo>& pseudo_modes,
    const absl::btree_map<int, PseudoRegClassChoice>& float_pseudo_reg_classes,
    std::vector<int>* reg_live_length_out, GlobalAllocModel* m) {
  m->mips_cfg = mips_cfg;
  m->max_regno = std::max(out.sideband.max_regno, kFirstPseudoRegister);
  m->reg_allocno.assign(m->max_regno, -1);
  m->local_reg_renumber.assign(m->max_regno, -1);
  m->has_target_greg = !greg_cfg.rpo_blocks.empty() || !greg_cfg.sideband.reg_renumber.empty();
  m->target_reg_renumber.assign(m->max_regno, -1);
  m->pseudo_modes.assign(m->max_regno, {RtlMachineMode::kSi, ""});
  m->reg_n_refs.assign(m->max_regno, 0);
  reg_live_length_out->assign(m->max_regno, 0);
  m->local_renumbered_pseudos.clear();

  for (const auto& [regno, info] : pseudo_modes) {
    if (regno >= 0 && regno < m->max_regno) {
      m->pseudo_modes[regno] = info;
    }
  }
  for (const auto& [regno, hr] : out.sideband.reg_renumber) {
    if (regno >= kFirstPseudoRegister && regno < m->max_regno && hr >= 0) {
      m->local_reg_renumber[regno] = hr;
    }
  }
  for (const auto& [regno, refs] : out.sideband.reg_n_refs) {
    if (regno >= kFirstPseudoRegister && regno < m->max_regno) {
      m->reg_n_refs[regno] = refs;
    }
  }
  for (const auto& [regno, len] : out.sideband.reg_live_length) {
    if (regno >= kFirstPseudoRegister && regno < m->max_regno) {
      (*reg_live_length_out)[regno] = len;
    }
  }
  if (m->has_target_greg) {
    for (const auto& [regno, hr] : greg_cfg.sideband.reg_renumber) {
      if (regno >= kFirstPseudoRegister && regno < m->max_regno && hr >= 0) {
        m->target_reg_renumber[regno] = hr;
      }
    }
  }

  for (int i = kFirstPseudoRegister; i < m->max_regno; ++i) {
    if (m->local_reg_renumber[i] >= 0) {
      m->local_renumbered_pseudos.push_back(i);
    } else {
      const int n_refs = m->reg_n_refs[i];
      const int live_len = (*reg_live_length_out)[i];
      if (n_refs != 0 && live_len != -1 && live_len != 0) {
        m->reg_allocno[i] = m->max_allocno++;
      } else if (n_refs != 0 && live_len == -1) {
        m->suppressed_negative_live_pseudos.push_back(i);
      }
    }
  }
  if (m->max_allocno == 0) {
    return;
  }

  m->num_blocks = static_cast<int>(liveness_cfg.rpo_blocks.size());
  m->allocno_reg.assign(m->max_allocno, 0);
  m->allocno_size.assign(m->max_allocno, 1);
  m->allocno_calls_crossed.assign(m->max_allocno, 0);
  m->allocno_n_refs.assign(m->max_allocno, 0);
  m->allocno_live_length.assign(m->max_allocno, 0);
  m->allocno_single_block.assign(m->max_allocno, -2);
  m->pref_class.assign(m->max_allocno, MipsRegClass::kGrRegs);
  m->alt_class.assign(m->max_allocno, MipsRegClass::kNoRegs);
  m->target_hr.assign(m->max_allocno, -1);
  m->allocno_md_clobber_blocks.resize(m->max_allocno);
  m->block_md_pseudos.resize(m->num_blocks);
  m->block_hard_md_needs.resize(m->num_blocks);

  std::vector<uint8_t> live_at_block_start(m->max_regno, 0);
  for (const auto& [bb_idx, live_set] : out.sideband.basic_block_live_at_start) {
    if (bb_idx >= 0 && bb_idx < m->num_blocks) {
      for (int r : live_set) {
        if (r >= kFirstPseudoRegister && r < m->max_regno) {
          live_at_block_start[r] = 1;
        }
      }
    }
  }

  for (int i = kFirstPseudoRegister; i < m->max_regno; ++i) {
    const int a = m->reg_allocno[i];
    if (a < 0) {
      continue;
    }
    m->allocno_reg[a] = i;
    m->allocno_size[a] = std::max(1, PseudoRegnoSize(m->pseudo_modes[i], mips_cfg));
    if (live_at_block_start[i] == 0) {
      if (auto sum_sb = pseudo_summaries.find(i);
          sum_sb != pseudo_summaries.end() && sum_sb->second.blocks_referenced.size() == 1) {
        m->allocno_single_block[a] = static_cast<int>(*sum_sb->second.blocks_referenced.begin());
      }
    }
    if (auto c_it = out.sideband.reg_n_calls_crossed.find(i);
        c_it != out.sideband.reg_n_calls_crossed.end()) {
      m->allocno_calls_crossed[a] += c_it->second;
    }
    m->allocno_n_refs[a] += m->reg_n_refs[i];
    if (m->allocno_live_length[a] < (*reg_live_length_out)[i]) {
      m->allocno_live_length[a] = (*reg_live_length_out)[i];
    }
    if (m->allocno_live_length[a] == 0) {
      m->allocno_live_length[a] = -1;
    }
    if (m->has_target_greg) {
      m->target_hr[a] = m->target_reg_renumber[i];
    } else if (auto t_it = greg_cfg.sideband.reg_renumber.find(i);
               t_it != greg_cfg.sideband.reg_renumber.end()) {
      m->target_hr[a] = t_it->second;
    }

    const RegModeInfo& pmode = m->pseudo_modes[i];
    const auto sum_it = pseudo_summaries.find(i);
    if (IsFpCcMode(pmode)) {
      m->pref_class[a] = MipsRegClass::kStRegs;
      m->alt_class[a] = MipsRegClass::kNoRegs;
    } else if (sum_it == pseudo_summaries.end() || !sum_it->second.has_regclass_insn_ref) {
      // Zero-occurrence phantom pseudo or pseudo appearing solely in
      // `USE`/`CLOBBER`/`ASM_INPUT` insns skipped by `regclass.c:736-743`
      // (`costs[i] == 0` for all classes and `mem_cost == 0`): in
      // `regclass.c:931-975` with MIPS `CLASS_MAX_NREGS` (`mips.h:1608-1613`),
      // the downward scan picks the highest-numbered class whose size covers
      // `PseudoRegnoSize(pmode)` (`ST_REGS` for 1-word, `MD_REGS` for 2-word,
      // `FP_REGS` otherwise) and `alt = NO_REGS`.
      const int nwords = PseudoRegnoSize(pmode, mips_cfg);
      m->pref_class[a] = (nwords <= 1)
                             ? MipsRegClass::kStRegs
                             : (nwords <= 2 ? MipsRegClass::kMdRegs : MipsRegClass::kFpRegs);
      m->alt_class[a] = MipsRegClass::kNoRegs;
    } else if (auto fc_it = float_pseudo_reg_classes.find(i);
               fc_it != float_pseudo_reg_classes.end()) {
      m->pref_class[a] = fc_it->second.pref_class;
      m->alt_class[a] = fc_it->second.alt_class;
    } else if (IsFloatOrComplexFloatMode(pmode)) {
      if (mips_cfg.soft_float || (mips_cfg.single_float && pmode.mode == RtlMachineMode::kDf)) {
        m->pref_class[a] = MipsRegClass::kGrRegs;
        m->alt_class[a] = MipsRegClass::kNoRegs;
      } else {
        m->pref_class[a] = MipsRegClass::kFpRegs;
        m->alt_class[a] = mips_cfg.mem_move_cost_6 ? MipsRegClass::kGrRegs : MipsRegClass::kNoRegs;
      }
    } else if (sum_it->second.total_def_count == 1 &&
               sum_it->second.single_reg_md_class != MipsRegClass::kNoRegs &&
               !sum_it->second.used_in_mem_address && sum_it->second.total_read_count <= 1) {
      m->pref_class[a] = sum_it->second.single_reg_md_class;
      m->alt_class[a] = MipsRegClass::kGrRegs;
    } else if (!mips_cfg.gp_64bit && sum_it->second.total_def_count == 1 &&
               sum_it->second.defined_by_di_mult && !sum_it->second.used_in_mem_address &&
               sum_it->second.total_read_count <= 1) {
      m->pref_class[a] = MipsRegClass::kMdRegs;
      m->alt_class[a] = MipsRegClass::kGrRegs;
    } else {
      m->pref_class[a] = MipsRegClass::kGrRegs;
      m->alt_class[a] = MipsRegClass::kNoRegs;
    }
  }
}

// Mirrors MIPS `FRAME_POINTER_REQUIRED (current_function_calls_alloca)`
// (`config/mips/mips.h:1302`) and `global.c:283-288`: pre-reload dynamic stack
// allocations (`explow.c:allocate_dynamic_stack_space`) force `need_fp = 1`
// even when `-fomit-frame-pointer` is active and `frame_pointer_needed` is not
// yet set before `reload()`.
bool BlockInsnsCallAlloca(const ParsedGlobalAllocCfg::BlockInsns& pblk) {
  constexpr int kMipsStackPointerRegnum = 29;
  constexpr int kMipsVirtualStackDynamicRegnum = kFirstPseudoRegister + 2;
  bool found = false;
  for (size_t i = 0; i < pblk.out_insns.size() && !found; ++i) {
    if (!pblk.out_valid[i]) {
      continue;
    }
    pblk.out_insns[i].pattern.Visit([&](const RtlExpr& node) {
      if (found) {
        return;
      }
      if (node.IsReg() && node.RegNo() == kMipsVirtualStackDynamicRegnum) {
        found = true;
        return;
      }
      if (!node.IsSet()) {
        return;
      }
      const RtlExpr& dst = node.SetDest();
      const RtlExpr& src = node.SetSrc();
      if (!dst.IsReg() || dst.RegNo() != kMipsStackPointerRegnum) {
        return;
      }
      if ((src.op != RtlOp::kPlus && src.op != RtlOp::kMinus) || src.children.size() != 2 ||
          !src.children[0].IsReg() || src.children[0].RegNo() != kMipsStackPointerRegnum) {
        return;
      }
      const RtlExpr& rhs = src.children[1];
      if (!rhs.IsConstInt() || (src.op == RtlOp::kPlus && rhs.int_val < 0) ||
          (src.op == RtlOp::kMinus && rhs.int_val > 0)) {
        found = true;
      }
    });
  }
  return found;
}

// Precompiles invariant per-instruction conflict, preference, MD-need, alloca,
// and `expand_preferences` events for a single reachable block
// (`global.c:614-824, 1236-1605`) so repeated `BuildGlobalAllocModel` calls
// replay flat integer slices without re-walking `RtlExpr` ASTs.
CompiledGlobalAllocTape::BlockTape CompileSingleGlobalAllocTapeBlock(
    const ParsedGlobalAllocCfg::BlockInsns& pblk, const MipsTargetConfig& mips_cfg,
    std::vector<CompiledGlobalAllocTape::ModeInfo>* mode_table) {
  auto intern = [&](const RegModeInfo& mode) -> uint16_t {
    return InternCompiledMode(mode, mips_cfg, mode_table);
  };
  CompiledGlobalAllocTape::BlockTape b_tape;
  b_tape.calls_alloca = BlockInsnsCallAlloca(pblk);
  b_tape.insns.reserve(pblk.out_insns.size());
  std::vector<CompiledGlobalAllocTape::RegEvent> regs_set;
  for (size_t i = 0; i < pblk.out_insns.size(); ++i) {
    if (!pblk.out_valid[i]) {
      continue;
    }
    const RtlPatternAndNotes& parsed = pblk.out_insns[i];
    regs_set.clear();
    CompiledGlobalAllocTape::InsnSlice slice;
    slice.clobber_begin = static_cast<uint32_t>(b_tape.clobbers.size());
    NoteStores(parsed.pattern, [&](const RtlExpr& orig_reg, const RtlExpr& setter) {
      if (setter.op != RtlOp::kClobber) {
        return;
      }
      const RtlExpr* reg = &orig_reg;
      if (reg->op == RtlOp::kSubreg && !reg->children.empty()) {
        reg = &reg->children[0];
      }
      if (reg->op != RtlOp::kReg) {
        return;
      }
      const int regno = reg->IsArgPointerReg() ? kArgPointerRegnum : reg->RegNo();
      const uint16_t mode_idx = intern({reg->mode, reg->raw_mode});
      regs_set.push_back({regno, mode_idx});
      b_tape.clobbers.push_back({regno, mode_idx});
    });
    slice.clobber_end = static_cast<uint32_t>(b_tape.clobbers.size());

    slice.reg_dead_begin = static_cast<uint32_t>(b_tape.reg_deads.size());
    for (const RtlRegNote& note : parsed.reg_notes) {
      if (note.kind == RtlMachineMode::kRegDead && note.datum.op == RtlOp::kReg) {
        const int regno = note.datum.IsArgPointerReg() ? kArgPointerRegnum : note.datum.RegNo();
        b_tape.reg_deads.push_back({regno, intern({note.datum.mode, note.datum.raw_mode})});
      }
    }
    slice.reg_dead_end = static_cast<uint32_t>(b_tape.reg_deads.size());

    if (!ExprContainsOp(parsed.pattern, RtlOp::kCall)) {
      if (InsnTouchesMdRegsOrCall(parsed.pattern)) {
        slice.touches_md_non_call = 1;
        b_tape.has_any_md_insn = true;
      }
      CollectHardAndScratchMdNeeds(parsed.pattern, mips_cfg, &b_tape.hard_md_needs);
      absl::btree_map<int, MipsRegClass> insn_single_md;
      CollectSingleRegMdOutputClasses(parsed.pattern, mips_cfg, &insn_single_md);
      for (const auto& [p, cls] : insn_single_md) {
        HardRegSet req;
        if (cls == MipsRegClass::kHiReg) {
          req.SetBit(kHiRegnum);
        } else if (cls == MipsRegClass::kLoReg) {
          req.SetBit(kLoRegnum);
        } else if (cls == MipsRegClass::kHiloReg) {
          req.SetBit(kHiloRegnum);
        }
        if (!req.IsEmpty()) {
          b_tape.md_pseudos.push_back({p, req});
        }
      }
      if (!mips_cfg.gp_64bit) {
        absl::btree_set<int> insn_di_mult;
        CollectDiMultDestRegs(parsed.pattern, &insn_di_mult);
        for (int p : insn_di_mult) {
          HardRegSet req;
          req.SetBit(kHiRegnum);
          req.SetBit(kLoRegnum);
          b_tape.md_pseudos.push_back({p, req});
        }
      }
    }

    slice.store_begin = static_cast<uint32_t>(b_tape.stores.size());
    NoteStores(parsed.pattern, [&](const RtlExpr& orig_reg, const RtlExpr& setter) {
      const RtlExpr* reg = &orig_reg;
      if (reg->op == RtlOp::kSubreg && !reg->children.empty()) {
        reg = &reg->children[0];
      }
      if (reg->op != RtlOp::kReg) {
        return;
      }
      const int regno = reg->IsArgPointerReg() ? kArgPointerRegnum : reg->RegNo();
      const uint16_t mode_idx = intern({reg->mode, reg->raw_mode});
      regs_set.push_back({regno, mode_idx});
      CompiledGlobalAllocTape::StoreEvent ev;
      ev.regno = regno;
      ev.mode_idx = mode_idx;
      ev.is_clobber = (setter.op == RtlOp::kClobber) ? 1 : 0;
      if (setter.op == RtlOp::kSet && setter.children.size() >= 2) {
        const RtlExpr* src = &setter.children[1];
        int offset = 0;
        bool copy = true;
        if (FirstFormatCharIsExpr(src->op) && !src->children.empty()) {
          src = &src->children[0];
          copy = false;
        }
        int src_regno = -1;
        if (src->op == RtlOp::kReg) {
          src_regno = src->IsArgPointerReg() ? kArgPointerRegnum : src->RegNo();
        } else if (src->op == RtlOp::kSubreg && !src->children.empty() &&
                   src->children[0].op == RtlOp::kReg) {
          src_regno =
              src->children[0].IsArgPointerReg() ? kArgPointerRegnum : src->children[0].RegNo();
          offset += static_cast<int>(src->int_val);
        }
        if (src_regno >= 0) {
          ev.pref_src_regno = src_regno;
          ev.pref_src_mode_idx = intern({src->mode, src->raw_mode});
          ev.pref_offset = static_cast<int16_t>(offset);
          ev.pref_copy = copy ? 1 : 0;
        }
      }
      b_tape.stores.push_back(ev);
    });
    slice.store_end = static_cast<uint32_t>(b_tape.stores.size());

    slice.par_out_death_begin = static_cast<uint32_t>(b_tape.par_out_deaths.size());
    const RtlExpr* sset = SingleSet(parsed);
    if (parsed.pattern.op == RtlOp::kParallel && sset == nullptr) {
      for (const RtlRegNote& note : parsed.reg_notes) {
        if (note.kind == RtlMachineMode::kRegDead) {
          bool used_in_output = false;
          for (int idx = static_cast<int>(parsed.pattern.children.size()) - 1; idx >= 0; --idx) {
            const RtlExpr& sub = parsed.pattern.children[idx];
            if (sub.op == RtlOp::kSet && !sub.children.empty() &&
                sub.children[0].op != RtlOp::kReg && note.datum != sub.children[0] &&
                RegOverlapMentionedP(note.datum, sub.children[0], mips_cfg)) {
              used_in_output = true;
            }
          }
          if (used_in_output) {
            const RtlExpr* r = &note.datum;
            if (r->op == RtlOp::kSubreg && !r->children.empty()) {
              r = &r->children[0];
            }
            if (r->op == RtlOp::kReg) {
              const int regno = r->IsArgPointerReg() ? kArgPointerRegnum : r->RegNo();
              b_tape.par_out_deaths.push_back({regno, intern({r->mode, r->raw_mode})});
            }
          }
        }
      }
    }
    slice.par_out_death_end = static_cast<uint32_t>(b_tape.par_out_deaths.size());

    slice.unused_death_begin = static_cast<uint32_t>(b_tape.unused_deaths.size());
    while (!regs_set.empty()) {
      const CompiledGlobalAllocTape::RegEvent ev = regs_set.back();
      regs_set.pop_back();
      if (HasRegUnusedNoteForRegno(parsed.reg_notes, ev.regno)) {
        b_tape.unused_deaths.push_back(ev);
      }
    }
    slice.unused_death_end = static_cast<uint32_t>(b_tape.unused_deaths.size());
    b_tape.insns.push_back(slice);

    if (sset != nullptr && sset->children.size() >= 2 && sset->children[0].op == RtlOp::kReg &&
        !sset->children[0].IsArgPointerReg()) {
      const int dst_regno = sset->children[0].RegNo();
      if (dst_regno >= kFirstPseudoRegister) {
        for (const RtlRegNote& note : parsed.reg_notes) {
          if (note.kind == RtlMachineMode::kRegDead && note.datum.op == RtlOp::kReg &&
              !note.datum.IsArgPointerReg()) {
            const int dead_regno = note.datum.RegNo();
            if (dead_regno >= kFirstPseudoRegister) {
              const bool is_copy = sset->children[1].op == RtlOp::kReg &&
                                   !sset->children[1].IsArgPointerReg() &&
                                   sset->children[1].RegNo() == dead_regno;
              b_tape.expand_pref_pairs.push_back(
                  {dst_regno, dead_regno, static_cast<uint8_t>(is_copy ? 1 : 0)});
            }
          }
        }
      }
    }
  }
  return b_tape;
}

CompiledGlobalAllocTape CompileGlobalAllocTape(const ParsedGlobalAllocCfg& parsed_cfg,
                                               const MipsTargetConfig& mips_cfg) {
  CompiledGlobalAllocTape tape;
  tape.valid = true;
  tape.calls_alloca = false;
  tape.mips_cfg = mips_cfg;
  tape.blocks.resize(parsed_cfg.blocks.size());
  for (size_t b = 0; b < parsed_cfg.blocks.size(); ++b) {
    if (b < parsed_cfg.reachable_blocks.size() && !parsed_cfg.reachable_blocks[b]) {
      continue;
    }
    tape.blocks[b] =
        CompileSingleGlobalAllocTapeBlock(parsed_cfg.blocks[b], mips_cfg, &tape.mode_table);
    tape.calls_alloca |= tape.blocks[b].calls_alloca;
  }
  return tape;
}

// Reconstructs `regs_ever_live` (`flow.c:2046, 2443, 2485`), `bad_spill_regs`,
// `base_regs_used_so_far`, `base_local_reg_n_refs`/`live_length`, and
// `non_move_read_pseudo_groups`, excluding `local_alloc` `scratch_list`
// allocations (`global.c:451`, `reload1.c:486, 506`).
void ComputeRegsEverLiveAndBaseUseStats(const RtlControlFlowGraph& out,
                                        const ParsedGlobalAllocCfg& parsed_cfg,
                                        const CompiledGlobalAllocTape& tape,
                                        const MipsTargetConfig& mips_cfg,
                                        const HardRegSet& scratch_hard_regs,
                                        const std::vector<int>& reg_live_length,
                                        GlobalAllocModel* m) {
  m->fixed_regs = FixedRegSet(mips_cfg);
  m->call_fixed_regs = CallFixedRegSet(mips_cfg);
  m->call_used_regs = CallUsedRegSet(mips_cfg);
  m->no_global_alloc_regs.Clear();
  m->no_global_alloc_regs.SetBit(kArgPointerRegnum);
  if (!mips_cfg.omit_frame_pointer || out.sideband.frame_pointer_needed || tape.calls_alloca) {
    m->no_global_alloc_regs.SetBit(kFramePointerRegnum);
  }

  const HardRegSet& regs_ever_live = parsed_cfg.regs_ever_live;
  m->non_move_read_pseudo_groups = parsed_cfg.non_move_read_pseudo_groups;
  m->non_move_read_pseudo_const_masks = parsed_cfg.non_move_read_pseudo_const_masks;
  m->const_int_equiv_values = parsed_cfg.const_int_equiv_values;

  m->bad_spill_regs = m->fixed_regs;
  m->bad_spill_regs.SetBit(kArgPointerRegnum);
  m->bad_spill_regs.SetBit(kFramePointerRegnum);
  m->bad_spill_regs.Ior(regs_ever_live);

  m->base_regs_used_so_far = m->call_used_regs;
  m->base_regs_used_so_far.Ior(regs_ever_live);
  // Mirrors `global.c:358-360` verbatim: GCC sets only the base register bit
  // `reg_renumber[i]` (not subsequent words of a multi-word pseudo) in
  // `regs_used_so_far` before global allocation begins.
  m->base_local_reg_n_refs.assign(kFirstPseudoRegister, 0);
  m->base_local_reg_live_length.assign(kFirstPseudoRegister, 0);
  for (int i : m->local_renumbered_pseudos) {
    const int regno = m->local_reg_renumber[i];
    if (regno >= 0 && regno < kFirstPseudoRegister) {
      m->base_regs_used_so_far.SetBit(regno);
      if (m->reg_allocno[i] < 0) {
        const int endregno = regno + HardRegnoNregs(regno, m->pseudo_modes[i], mips_cfg);
        const int refs = m->reg_n_refs[i];
        const int len = reg_live_length[i];
        for (int j = regno; j < endregno && j < kFirstPseudoRegister; ++j) {
          m->base_local_reg_n_refs[j] += refs;
          m->base_local_reg_live_length[j] += len;
        }
      }
    }
  }
  m->has_any_local_reg = false;
  for (int r = 0; r < kFirstPseudoRegister; ++r) {
    if (regs_ever_live.TestBit(r) || scratch_hard_regs.TestBit(r)) {
      m->base_local_reg_n_refs[r] = 0;
    } else if (m->base_local_reg_n_refs[r] != 0) {
      m->has_any_local_reg = true;
    }
  }
}

// Mirrors `flow.c:425-645` (`find_basic_blocks`): marks blocks reachable from
// entry block 0 (plus any block targeted by a `REG_LABEL` / non-jump
// `label_ref`) via `successors` and `addr_vec_targets`. Unreachable blocks are
// deleted by `find_basic_blocks` before `global_conflicts()` /
// `expand_preferences()` run (`global.c:614-824`).
std::vector<uint8_t> ComputeReachableBlocksForGlobalAlloc(const RtlControlFlowGraph& cfg,
                                                          const ParsedGlobalAllocCfg& parsed_cfg) {
  const size_t n = cfg.rpo_blocks.size();
  std::vector<uint8_t> reachable(n, 0);
  if (n == 0) {
    return reachable;
  }
  std::vector<size_t> worklist;
  auto mark = [&](size_t b) {
    if (b < n && !reachable[b]) {
      reachable[b] = 1;
      worklist.push_back(b);
    }
  };
  mark(0);
  std::vector<std::optional<size_t>> label_to_block;
  for (size_t b = 0; b < n; ++b) {
    if (cfg.rpo_blocks[b].has_label) label_to_block.push_back(b);
    bool has_tbl = !cfg.rpo_blocks[b].addr_vec_targets.empty();
    if (!has_tbl && b < parsed_cfg.blocks.size()) {
      for (size_t i = parsed_cfg.blocks[b].live_insns.size(); i > 0; --i) {
        if (!parsed_cfg.blocks[b].live_valid[i - 1]) continue;
        const RtlExpr& p = parsed_cfg.blocks[b].live_insns[i - 1].pattern;
        if (p.op == RtlOp::kNote || p.op == RtlOp::kBarrier) continue;
        has_tbl =
            (p.op == RtlOp::kParallel && p.children.size() >= 2 && p.children[0].IsSet() &&
             p.children[0].SetDest().op == RtlOp::kPc && p.children[1].op == RtlOp::kUse &&
             !p.children[1].children.empty() && p.children[1].children[0].op == RtlOp::kLabelRef);
        break;
      }
    }
    if (has_tbl) label_to_block.push_back(std::nullopt);
  }
  for (size_t b = 0; !label_to_block.empty() && b < parsed_cfg.blocks.size() && b < n; ++b) {
    for (size_t i = 0; i < parsed_cfg.blocks[b].live_insns.size(); ++i) {
      if (!parsed_cfg.blocks[b].live_valid[i]) continue;
      for (const RtlRegNote& note : parsed_cfg.blocks[b].live_insns[i].reg_notes) {
        if (note.kind != RtlMachineMode::kRegLabel || note.datum.op != RtlOp::kLabelRef) continue;
        const std::string_view lbl = note.datum.str_val;
        size_t idx = 0;
        bool ok = lbl.size() >= 2 && lbl[0] == 'L';
        for (size_t k = 1; ok && k < lbl.size(); ++k) {
          ok = (lbl[k] >= '0' && lbl[k] <= '9');
          idx = idx * 10 + static_cast<size_t>(lbl[k] - '0');
        }
        if (ok && idx < label_to_block.size() && label_to_block[idx].has_value()) {
          mark(*label_to_block[idx]);
        }
      }
    }
  }
  for (size_t head = 0; head < worklist.size(); ++head) {
    const size_t u = worklist[head];
    for (size_t s : cfg.rpo_blocks[u].successors) mark(s);
    for (size_t s : cfg.rpo_blocks[u].addr_vec_targets) mark(s);
  }
  return reachable;
}

// Mirrors `global.c:614-775` (`global_conflicts`), `global.c:1236`
// (`record_one_conflict`), `global.c:1317` (`mark_reg_store`), `global.c:1381`
// (`mark_reg_clobber`), `global.c:1477` (`mark_reg_death`), and
// `global.c:1535-1605` (`set_preference`) by replaying the precompiled
// invariant `CompiledGlobalAllocTape` with compact 64-bit bitsets.
void RecordGlobalConflictsAndPreferences(const RtlControlFlowGraph& out,
                                         const ParsedGlobalAllocCfg& parsed_cfg,
                                         const CompiledGlobalAllocTape& tape,
                                         const MipsTargetConfig& mips_cfg, GlobalAllocModel* m) {
  m->base_hard_reg_conflicts.assign(m->max_allocno, {});
  m->base_hard_reg_preferences.assign(m->max_allocno, {});
  m->base_hard_reg_copy_preferences.assign(m->max_allocno, {});
  m->base_hard_reg_full_preferences.assign(m->max_allocno, {});
  m->conflicts.clear();
  const int words = (m->max_allocno + 63) >> 6;
  m->conflict_words = words;
  m->conflict_bits.assign(static_cast<size_t>(m->max_allocno) * words, 0);

  std::vector<uint64_t> allocnos_live(words, 0);
  std::vector<uint64_t> block_md_clobber_allocnos(words, 0);
  std::vector<int> block_start_allocnos;
  HardRegSet hard_regs_live;

  auto record_one_conflict = [&](int regno) {
    if (regno < kFirstPseudoRegister) {
      for (int w = 0; w < words; ++w) {
        uint64_t bits = allocnos_live[w];
        while (bits != 0) {
          const int j = (w << 6) + absl::countr_zero(bits);
          bits &= (bits - 1);
          m->base_hard_reg_conflicts[j].SetBit(regno);
        }
      }
    } else {
      const int ialloc = m->reg_allocno[regno];
      if (ialloc >= 0) {
        m->base_hard_reg_conflicts[ialloc].Ior(hard_regs_live);
        uint64_t* row = &m->conflict_bits[static_cast<size_t>(ialloc) * words];
        for (int w = 0; w < words; ++w) {
          row[w] |= allocnos_live[w];
        }
      }
    }
  };

  auto mark_reg_death = [&](int orig_regno, uint16_t mode_idx) {
    int regno = orig_regno;
    if (regno >= kFirstPseudoRegister && regno < m->max_regno &&
        m->local_reg_renumber[regno] >= 0) {
      regno = m->local_reg_renumber[regno];
    }
    if (regno >= kFirstPseudoRegister) {
      if (regno < m->max_regno && m->reg_allocno[regno] >= 0) {
        const int a = m->reg_allocno[regno];
        allocnos_live[a >> 6] &= ~(uint64_t{1} << (a & 63));
      }
    } else if (regno >= 0 && !m->fixed_regs.TestBit(regno)) {
      const int last = regno + tape.mode_table[mode_idx].nregs_by_hr[regno];
      for (int r = regno; r < last && r < kFirstPseudoRegister; ++r) {
        hard_regs_live.ClearBit(r);
      }
    }
  };

  auto mark_reg_live_and_conflict = [&](int orig_regno, uint16_t mode_idx) {
    int regno = orig_regno;
    if (regno >= kFirstPseudoRegister && regno < m->max_regno &&
        m->local_reg_renumber[regno] >= 0) {
      regno = m->local_reg_renumber[regno];
    }
    if (regno >= kFirstPseudoRegister) {
      if (regno < m->max_regno && m->reg_allocno[regno] >= 0) {
        const int a = m->reg_allocno[regno];
        allocnos_live[a >> 6] |= (uint64_t{1} << (a & 63));
        record_one_conflict(regno);
      }
    } else if (regno >= 0 && !m->fixed_regs.TestBit(regno)) {
      const int last = regno + tape.mode_table[mode_idx].nregs_by_hr[regno];
      for (int r = regno; r < last && r < kFirstPseudoRegister; ++r) {
        record_one_conflict(r);
        hard_regs_live.SetBit(r);
      }
    }
  };

  for (size_t b = 0; b < tape.blocks.size(); ++b) {
    if (b < parsed_cfg.reachable_blocks.size() && !parsed_cfg.reachable_blocks[b]) {
      continue;
    }
    std::fill(allocnos_live.begin(), allocnos_live.end(), 0);
    hard_regs_live.Clear();
    block_start_allocnos.clear();

    if (auto live_it = out.sideband.basic_block_live_at_start.find(static_cast<int>(b));
        live_it != out.sideband.basic_block_live_at_start.end()) {
      for (int r : live_it->second) {
        if (r >= 0 && r < kFirstPseudoRegister) {
          hard_regs_live.SetBit(r);
        } else if (r >= kFirstPseudoRegister && r < m->max_regno) {
          if (m->reg_allocno[r] >= 0) {
            const int a = m->reg_allocno[r];
            allocnos_live[a >> 6] |= (uint64_t{1} << (a & 63));
            block_start_allocnos.push_back(a);
          } else if (m->local_reg_renumber[r] >= 0) {
            const int hr = m->local_reg_renumber[r];
            const int last = hr + HardRegnoNregs(hr, m->pseudo_modes[r], mips_cfg);
            for (int k = hr; k < last && k < kFirstPseudoRegister; ++k) {
              hard_regs_live.SetBit(k);
            }
          }
        }
      }
    }
    for (int a : block_start_allocnos) {
      m->base_hard_reg_conflicts[a].Ior(hard_regs_live);
      uint64_t* row = &m->conflict_bits[static_cast<size_t>(a) * words];
      for (int w = 0; w < words; ++w) {
        row[w] |= allocnos_live[w];
      }
    }

    const CompiledGlobalAllocTape::BlockTape& b_tape = tape.blocks[b];
    if (b < static_cast<size_t>(m->num_blocks)) {
      m->block_hard_md_needs[b] = b_tape.hard_md_needs;
      m->block_md_pseudos[b] = b_tape.md_pseudos;
    }
    if (b_tape.has_any_md_insn) {
      std::fill(block_md_clobber_allocnos.begin(), block_md_clobber_allocnos.end(), 0);
    }

    for (const CompiledGlobalAllocTape::InsnSlice& slice : b_tape.insns) {
      for (uint32_t k = slice.clobber_begin; k < slice.clobber_end; ++k) {
        const CompiledGlobalAllocTape::RegEvent& ev = b_tape.clobbers[k];
        mark_reg_live_and_conflict(ev.regno, ev.mode_idx);
      }
      for (uint32_t k = slice.reg_dead_begin; k < slice.reg_dead_end; ++k) {
        const CompiledGlobalAllocTape::RegEvent& ev = b_tape.reg_deads[k];
        mark_reg_death(ev.regno, ev.mode_idx);
      }
      if (slice.touches_md_non_call != 0) {
        for (int w = 0; w < words; ++w) {
          block_md_clobber_allocnos[w] |= allocnos_live[w];
        }
      }
      for (uint32_t k = slice.store_begin; k < slice.store_end; ++k) {
        const CompiledGlobalAllocTape::StoreEvent& ev = b_tape.stores[k];
        if (ev.pref_src_regno >= 0) {
          int src_regno = ev.pref_src_regno;
          int dest_regno = ev.regno;
          if (src_regno >= kFirstPseudoRegister && src_regno < m->max_regno &&
              m->local_reg_renumber[src_regno] >= 0) {
            src_regno = m->local_reg_renumber[src_regno];
          }
          if (dest_regno >= kFirstPseudoRegister && dest_regno < m->max_regno &&
              m->local_reg_renumber[dest_regno] >= 0) {
            dest_regno = m->local_reg_renumber[dest_regno];
          }
          if (dest_regno >= 0 && dest_regno < kFirstPseudoRegister &&
              src_regno >= kFirstPseudoRegister && src_regno < m->max_regno &&
              m->reg_allocno[src_regno] >= 0) {
            const int adj_dest = dest_regno - ev.pref_offset;
            const int a = m->reg_allocno[src_regno];
            if (adj_dest >= 0 && adj_dest < kFirstPseudoRegister) {
              if (ev.pref_copy != 0) {
                m->base_hard_reg_copy_preferences[a].SetBit(adj_dest);
              }
              m->base_hard_reg_preferences[a].SetBit(adj_dest);
              const int nregs = tape.mode_table[ev.mode_idx].nregs_by_hr[adj_dest];
              for (int r = adj_dest; r < adj_dest + nregs && r < kFirstPseudoRegister; ++r) {
                m->base_hard_reg_full_preferences[a].SetBit(r);
              }
            }
          }
          if (src_regno >= 0 && src_regno < kFirstPseudoRegister &&
              dest_regno >= kFirstPseudoRegister && dest_regno < m->max_regno &&
              m->reg_allocno[dest_regno] >= 0) {
            const int adj_src = src_regno + ev.pref_offset;
            const int a = m->reg_allocno[dest_regno];
            if (adj_src >= 0 && adj_src < kFirstPseudoRegister) {
              if (ev.pref_copy != 0) {
                m->base_hard_reg_copy_preferences[a].SetBit(adj_src);
              }
              m->base_hard_reg_preferences[a].SetBit(adj_src);
              const int nregs = tape.mode_table[ev.pref_src_mode_idx].nregs_by_hr[adj_src];
              for (int r = adj_src; r < adj_src + nregs && r < kFirstPseudoRegister; ++r) {
                m->base_hard_reg_full_preferences[a].SetBit(r);
              }
            }
          }
        }
        mark_reg_live_and_conflict(ev.regno, ev.mode_idx);
      }
      for (uint32_t k = slice.par_out_death_begin; k < slice.par_out_death_end; ++k) {
        const CompiledGlobalAllocTape::RegEvent& ev = b_tape.par_out_deaths[k];
        int regno = ev.regno;
        if (regno >= kFirstPseudoRegister && regno < m->max_regno &&
            m->local_reg_renumber[regno] >= 0) {
          regno = m->local_reg_renumber[regno];
        }
        if (regno >= kFirstPseudoRegister) {
          if (regno < m->max_regno && m->reg_allocno[regno] >= 0) {
            record_one_conflict(regno);
          }
        } else if (regno >= 0 && !m->fixed_regs.TestBit(regno)) {
          const int last = regno + tape.mode_table[ev.mode_idx].nregs_by_hr[regno];
          for (int hr = regno; hr < last && hr < kFirstPseudoRegister; ++hr) {
            record_one_conflict(hr);
          }
        }
      }
      for (uint32_t k = slice.unused_death_begin; k < slice.unused_death_end; ++k) {
        const CompiledGlobalAllocTape::RegEvent& ev = b_tape.unused_deaths[k];
        mark_reg_death(ev.regno, ev.mode_idx);
      }
    }

    if (b_tape.has_any_md_insn) {
      for (int w = 0; w < words; ++w) {
        uint64_t bits = block_md_clobber_allocnos[w];
        while (bits != 0) {
          const int j = (w << 6) + absl::countr_zero(bits);
          bits &= (bits - 1);
          m->allocno_md_clobber_blocks[j].insert(static_cast<int>(b));
        }
      }
    }
  }
}

// Mirrors `global.c:513-523` (`eliminable_regset` masking) and
// `global.c:781-824` (`expand_preferences`), and precomputes order-invariant
// simulation acceleration structures (`sym_conflict_neighbors`,
// `allocno_mode_ok`, pre-pruned preferences, `allocno_pref_base_used`, and
// `has_any_md_activity`).
void FinalizeEliminableAndExpandPreferences(const CompiledGlobalAllocTape& tape,
                                            GlobalAllocModel* m) {
  const HardRegSet elim = EliminableRegSet();
  for (int a = 0; a < m->max_allocno; ++a) {
    m->base_hard_reg_conflicts[a].AndCompl(elim);
    m->base_hard_reg_copy_preferences[a].AndCompl(elim);
    m->base_hard_reg_preferences[a].AndCompl(elim);
  }

  for (const CompiledGlobalAllocTape::BlockTape& bt : tape.blocks) {
    for (const CompiledGlobalAllocTape::ExpandPrefPair& pair : bt.expand_pref_pairs) {
      if (pair.dst_regno < m->max_regno && m->reg_allocno[pair.dst_regno] >= 0 &&
          pair.dead_regno < m->max_regno && m->reg_allocno[pair.dead_regno] >= 0) {
        const int a1 = m->reg_allocno[pair.dst_regno];
        const int a2 = m->reg_allocno[pair.dead_regno];
        if (!m->ConflictP(a1, a2) && !m->ConflictP(a2, a1)) {
          if (pair.is_copy != 0) {
            m->base_hard_reg_copy_preferences[a1].Ior(m->base_hard_reg_copy_preferences[a2]);
            m->base_hard_reg_copy_preferences[a2].Ior(m->base_hard_reg_copy_preferences[a1]);
          }
          m->base_hard_reg_preferences[a1].Ior(m->base_hard_reg_preferences[a2]);
          m->base_hard_reg_preferences[a2].Ior(m->base_hard_reg_preferences[a1]);
          m->base_hard_reg_full_preferences[a1].Ior(m->base_hard_reg_full_preferences[a2]);
          m->base_hard_reg_full_preferences[a2].Ior(m->base_hard_reg_full_preferences[a1]);
        }
      }
    }
  }

  const int words = m->conflict_words;
  std::vector<uint64_t> sym_bits = m->conflict_bits;
  for (int i = 0; i < m->max_allocno; ++i) {
    const uint64_t* row = &m->conflict_bits[static_cast<size_t>(i) * words];
    const int i_word = i >> 6;
    const uint64_t i_mask = uint64_t{1} << (i & 63);
    for (int w = 0; w < words; ++w) {
      uint64_t bits = row[w];
      while (bits != 0) {
        const int j = (w << 6) + absl::countr_zero(bits);
        bits &= (bits - 1);
        sym_bits[static_cast<size_t>(j) * words + i_word] |= i_mask;
      }
    }
  }
  m->sym_conflict_neighbors.assign(m->max_allocno, {});
  for (int i = 0; i < m->max_allocno; ++i) {
    const uint64_t* srow = &sym_bits[static_cast<size_t>(i) * words];
    std::vector<int>& nbrs = m->sym_conflict_neighbors[i];
    for (int w = 0; w < words; ++w) {
      uint64_t bits = srow[w];
      while (bits != 0) {
        nbrs.push_back((w << 6) + absl::countr_zero(bits));
        bits &= (bits - 1);
      }
    }
  }

  m->allocno_mode_ok.assign(m->max_allocno, {});
  m->allocno_uniform_nregs_1.assign(m->max_allocno, 1);
  m->pruned_hard_reg_preferences.assign(m->max_allocno, {});
  m->pruned_hard_reg_copy_preferences.assign(m->max_allocno, {});
  m->pruned_hard_reg_full_preferences.assign(m->max_allocno, {});
  m->allocno_pref_base_used.assign(m->max_allocno, {});
  m->allocno_has_pruned_full_pref.assign(m->max_allocno, 0);
  m->pruned_prefs_ready = true;
  m->any_pruned_full_pref = false;
  m->has_any_md_activity = false;
  auto class_contains_md = [](MipsRegClass cls) {
    return cls == MipsRegClass::kHiReg || cls == MipsRegClass::kLoReg ||
           cls == MipsRegClass::kHiloReg || cls == MipsRegClass::kMdRegs ||
           cls == MipsRegClass::kAllRegs;
  };
  for (int a = 0; a < m->max_allocno; ++a) {
    const RegModeInfo& mode = m->pseudo_modes[m->allocno_reg[a]];
    bool found_mode = false;
    for (const CompiledGlobalAllocTape::ModeInfo& entry : tape.mode_table) {
      if (entry.mode.mode == mode.mode && entry.mode.raw_mode == mode.raw_mode) {
        m->allocno_mode_ok[a] = entry.mode_ok;
        m->allocno_uniform_nregs_1[a] = entry.uniform_nregs_1;
        found_mode = true;
        break;
      }
    }
    if (!found_mode) {
      HardRegSet ok;
      bool all_nregs_1 = true;
      for (int r = 0; r < kFirstPseudoRegister; ++r) {
        if (HardRegnoModeOk(r, mode, m->mips_cfg)) {
          ok.SetBit(r);
          if (HardRegnoNregs(r, mode, m->mips_cfg) != 1) {
            all_nregs_1 = false;
          }
        }
      }
      m->allocno_mode_ok[a] = ok;
      m->allocno_uniform_nregs_1[a] = all_nregs_1 ? 1 : 0;
    }

    const HardRegSet& call_mask =
        (m->allocno_calls_crossed[a] == 0) ? m->fixed_regs : m->call_used_regs;
    const HardRegSet& pref_cls_mask = RegClassContents(m->pref_class[a]);

    HardRegSet base_used = call_mask;
    base_used.Ior(m->no_global_alloc_regs);
    base_used.IorCompl(pref_cls_mask);
    m->allocno_pref_base_used[a] = base_used;

    HardRegSet prune_mask = m->base_hard_reg_conflicts[a];
    prune_mask.Ior(call_mask);
    prune_mask.IorCompl(pref_cls_mask);
    m->pruned_hard_reg_preferences[a] = m->base_hard_reg_preferences[a];
    m->pruned_hard_reg_preferences[a].AndCompl(prune_mask);
    m->pruned_hard_reg_copy_preferences[a] = m->base_hard_reg_copy_preferences[a];
    m->pruned_hard_reg_copy_preferences[a].AndCompl(prune_mask);
    m->pruned_hard_reg_full_preferences[a] = m->base_hard_reg_full_preferences[a];
    m->pruned_hard_reg_full_preferences[a].AndCompl(prune_mask);
    if (!m->pruned_hard_reg_full_preferences[a].IsEmpty()) {
      m->allocno_has_pruned_full_pref[a] = 1;
      m->any_pruned_full_pref = true;
    }

    if (class_contains_md(m->pref_class[a]) || class_contains_md(m->alt_class[a])) {
      m->has_any_md_activity = true;
    }
  }
  if (!m->has_any_md_activity) {
    for (int b = 0; b < m->num_blocks; ++b) {
      if (!m->block_hard_md_needs[b].IsEmpty() || !m->block_md_pseudos[b].empty()) {
        m->has_any_md_activity = true;
        break;
      }
    }
  }
  if (!m->has_any_md_activity) {
    for (int k : m->local_renumbered_pseudos) {
      if (m->local_reg_renumber[k] >= kHiRegnum && m->local_reg_renumber[k] <= kHiloRegnum) {
        m->has_any_md_activity = true;
        break;
      }
    }
  }
}

// Mirrors `global.c:580` (`reload(..., /*global=*/1, ...)`),
// `reload1.c:709` (`forbidden_regs = bad_spill_regs`), `reload1.c:1611`
// (class enum order: `GR_REGS` before `MD_REGS`), `reload1.c:3445`
// (`spill_hard_reg`), and `global.c:1203` (`retry_global_alloc`).
void SimulateGlobalReloadMdAndGrSpills(
    const GlobalAllocModel& m,
    absl::FunctionRef<void(int allocno, HardRegSet losers, bool alt_regs_p)> retry_find_reg,
    std::vector<int>* reg_renumber) {
  HardRegSet forbidden_regs = m.bad_spill_regs;
  int spilled_gr_count = 0;

  auto spill_one_hard_reg = [&](int spill_hr, const std::vector<HardRegSet>* md_needs_by_bb) {
    forbidden_regs.SetBit(spill_hr);
    for (int reg_i = kFirstPseudoRegister; reg_i < m.max_regno; ++reg_i) {
      const int cur_hr = (*reg_renumber)[reg_i];
      if (cur_hr < 0) {
        continue;
      }
      const int end_hr = cur_hr + HardRegnoNregs(cur_hr, m.pseudo_modes[reg_i], m.mips_cfg);
      if (cur_hr > spill_hr || spill_hr >= end_hr) {
        continue;
      }
      const int a = m.reg_allocno[reg_i];
      if (md_needs_by_bb != nullptr && a >= 0 &&
          static_cast<size_t>(a) < m.allocno_single_block.size()) {
        const int sb = m.allocno_single_block[a];
        if (sb >= 0 && sb < m.num_blocks && !(*md_needs_by_bb)[sb].TestBit(spill_hr)) {
          continue;
        }
      }
      (*reg_renumber)[reg_i] = -1;
      if (a >= 0) {
        retry_find_reg(a, forbidden_regs, false);
        if ((*reg_renumber)[reg_i] < 0 && m.alt_class[a] != MipsRegClass::kNoRegs) {
          retry_find_reg(a, forbidden_regs, true);
        }
      }
    }
  };

  for (int pass = 0; pass < 4; ++pass) {
    bool spilled_any = false;
    // Mirrors `reload1.c:550-573, 1169-1225, 1611-1895` and
    // `config/mips/mips.h:1507-1525` (`CONST_OK_FOR_LETTER_P`): both `MD_REGS`
    // (`64..66`) operands and unallocated non-FP/non-FPCC spilled GPR pseudos
    // whose `REG_EQUIV (const_int C)` (if any) fails the consuming MIPS operand
    // constraint (`'I'`/`'K'`/`'J'`/direct move RHS) demand `GR_REGS` reload
    // registers before `spill_hard_reg(64/65/66)` runs.
    auto const_int_satisfies_mask = [](uint8_t mask, int64_t c) -> bool {
      if (c == 0) return (mask & 0x01u) != 0;
      if (c > 0 && c <= 32767) return (mask & 0x02u) != 0;
      if (c >= -32768 && c < 0) return (mask & 0x04u) != 0;
      if (c >= 32768 && c <= 65535) return (mask & 0x08u) != 0;
      return (mask & 0x10u) != 0;
    };
    int max_gr_need = 0;
    for (size_t g = 0; g < m.non_move_read_pseudo_groups.size(); ++g) {
      const std::vector<int>& grp = m.non_move_read_pseudo_groups[g];
      const std::vector<uint8_t>* masks =
          (g < m.non_move_read_pseudo_const_masks.size() &&
           m.non_move_read_pseudo_const_masks[g].size() == grp.size())
              ? &m.non_move_read_pseudo_const_masks[g]
              : nullptr;
      int insn_gr_need = 0;
      for (size_t idx = 0; idx < grp.size(); ++idx) {
        const int p = grp[idx];
        if (p < kFirstPseudoRegister || p >= m.max_regno) {
          continue;
        }
        const int hr = (*reg_renumber)[p];
        if (hr >= kHiRegnum && hr <= kHiloRegnum) {
          ++insn_gr_need;
          continue;
        }
        if (m.count_unallocated_gpr_needs && hr < 0 &&
            !IsFloatOrComplexFloatMode(m.pseudo_modes[p]) && !IsFpCcMode(m.pseudo_modes[p])) {
          bool const_equiv_fits_use = false;
          if (masks != nullptr && (*masks)[idx] != 0) {
            if (const auto cit = m.const_int_equiv_values.find(p);
                cit != m.const_int_equiv_values.end()) {
              const_equiv_fits_use = const_int_satisfies_mask((*masks)[idx], cit->second);
            }
          }
          if (!const_equiv_fits_use) {
            ++insn_gr_need;
          }
        }
      }
      max_gr_need = std::max(max_gr_need, insn_gr_need);
    }

    std::vector<HardRegSet> block_needs_md = m.block_hard_md_needs;
    block_needs_md.resize(m.num_blocks);
    for (int b = 0; b < m.num_blocks && static_cast<size_t>(b) < m.block_md_pseudos.size(); ++b) {
      for (const BlockMdPseudoNeed& need : m.block_md_pseudos[b]) {
        HardRegSet got;
        if (need.regno >= 0 && need.regno < m.max_regno && (*reg_renumber)[need.regno] >= 0) {
          const int hr = (*reg_renumber)[need.regno];
          const int nregs = HardRegnoNregs(hr, m.pseudo_modes[need.regno], m.mips_cfg);
          for (int k = hr; k < hr + nregs && k < kFirstPseudoRegister; ++k) {
            got.SetBit(k);
          }
        }
        HardRegSet missing = need.required_md;
        missing.AndCompl(got);
        block_needs_md[b].Ior(missing);
      }
    }
    for (int a = 0; a < m.max_allocno; ++a) {
      const int p = m.allocno_reg[a];
      const int hr = (*reg_renumber)[p];
      if (hr >= kHiRegnum && hr <= kHiloRegnum &&
          static_cast<size_t>(a) < m.allocno_md_clobber_blocks.size()) {
        const int nregs = HardRegnoNregs(hr, m.pseudo_modes[p], m.mips_cfg);
        for (int b : m.allocno_md_clobber_blocks[a]) {
          if (b >= 0 && b < m.num_blocks) {
            for (int k = hr; k < hr + nregs && k < kFirstPseudoRegister; ++k) {
              block_needs_md[b].SetBit(k);
            }
          }
        }
      }
    }

    while (spilled_gr_count < max_gr_need) {
      std::array<int, 32> hr_uses{};
      for (int i = kFirstPseudoRegister; i < m.max_regno; ++i) {
        const int r = (*reg_renumber)[i];
        if (r >= 0 && r < kFirstFprRegnum) {
          const int lim =
              std::min(kFirstFprRegnum, r + HardRegnoNregs(r, m.pseudo_modes[i], m.mips_cfg));
          const int a = (i < static_cast<int>(m.reg_allocno.size())) ? m.reg_allocno[i] : -1;
          const int refs =
              (a >= 0 && static_cast<size_t>(a) < m.allocno_n_refs.size())
                  ? m.allocno_n_refs[a]
                  : (static_cast<size_t>(i) < m.reg_n_refs.size() ? m.reg_n_refs[i] : 0);
          for (int k = r; k < lim; ++k) {
            hr_uses[k] += refs;
          }
        }
      }
      int best_gr = -1;
      for (int r = 0; r < 32; ++r) {
        if (!forbidden_regs.TestBit(r) && hr_uses[r] == 0 && m.call_used_regs.TestBit(r)) {
          best_gr = r;
          break;
        }
      }
      if (best_gr < 0) {
        for (int r = 0; r < 32; ++r) {
          if (!forbidden_regs.TestBit(r) && hr_uses[r] == 0 && !m.call_used_regs.TestBit(r)) {
            best_gr = r;
            break;
          }
        }
      }
      if (best_gr < 0) {
        for (int r = 0; r < 32; ++r) {
          if (!forbidden_regs.TestBit(r) && (best_gr < 0 || hr_uses[r] < hr_uses[best_gr])) {
            best_gr = r;
          }
        }
      }
      if (best_gr < 0) {
        break;
      }
      ++spilled_gr_count;
      spilled_any = true;
      spill_one_hard_reg(best_gr, nullptr);
    }

    for (int md_hr : {kHiRegnum, kLoRegnum, kHiloRegnum}) {
      if (forbidden_regs.TestBit(md_hr)) {
        continue;
      }
      bool any_need = false;
      for (int b = 0; b < m.num_blocks; ++b) {
        if (block_needs_md[b].TestBit(md_hr)) {
          any_need = true;
          break;
        }
      }
      if (!any_need) {
        continue;
      }
      spilled_any = true;
      spill_one_hard_reg(md_hr, &block_needs_md);
    }
    if (!spilled_any) {
      break;
    }
  }
}

std::pair<int, int> SimulateGlobalAllocCore(const GlobalAllocModel& m,
                                            const std::vector<int>& order,
                                            bool simulate_reload_spills,
                                            GlobalAllocSimScratch* scratch) {
  if (m.max_allocno == 0) {
    scratch->allocno_hr.clear();
    scratch->reg_renumber.clear();
    return {0, 0};
  }

  const bool fast_pruned = m.pruned_prefs_ready && m.conflict_words > 0;
  const bool will_run_reload_spills =
      simulate_reload_spills && m.has_any_md_activity && m.num_blocks > 0 &&
      !std::any_of(m.target_reg_renumber.begin(), m.target_reg_renumber.end(),
                   [](int hr) { return hr >= kHiRegnum && hr <= kHiloRegnum; });

  std::vector<int>& reg_renumber = scratch->reg_renumber;
  reg_renumber.assign(m.local_reg_renumber.begin(), m.local_reg_renumber.end());
  HardRegSet regs_used_so_far = m.base_regs_used_so_far;
  std::vector<int>& local_reg_n_refs = scratch->local_reg_n_refs;
  if (m.has_any_local_reg) {
    local_reg_n_refs.assign(m.base_local_reg_n_refs.begin(), m.base_local_reg_n_refs.end());
  }
  const std::vector<int>& local_reg_live_length = m.base_local_reg_live_length;
  std::vector<HardRegSet>& hard_reg_conflicts = scratch->hard_reg_conflicts;
  hard_reg_conflicts.assign(m.base_hard_reg_conflicts.begin(), m.base_hard_reg_conflicts.end());
  std::vector<HardRegSet>& hard_reg_preferences = scratch->hard_reg_preferences;
  std::vector<HardRegSet>& hard_reg_copy_preferences = scratch->hard_reg_copy_preferences;
  std::vector<HardRegSet>& hard_reg_full_preferences = scratch->hard_reg_full_preferences;
  std::vector<HardRegSet>& regs_someone_prefers = scratch->regs_someone_prefers;

  // `prune_preferences()` (`global.c:834-886`).
  const bool use_someone_prefers = !fast_pruned || m.any_pruned_full_pref;
  if (fast_pruned) {
    if (will_run_reload_spills) {
      hard_reg_preferences.assign(m.pruned_hard_reg_preferences.begin(),
                                  m.pruned_hard_reg_preferences.end());
      hard_reg_copy_preferences.assign(m.pruned_hard_reg_copy_preferences.begin(),
                                       m.pruned_hard_reg_copy_preferences.end());
    }
    if (m.any_pruned_full_pref) {
      regs_someone_prefers.resize(m.max_allocno);
      const int words = m.conflict_words;
      std::vector<uint64_t>& nonempty_bits = scratch->nonempty_pref_bits;
      nonempty_bits.assign(words, 0);
      for (int i = m.max_allocno - 1; i >= 0; --i) {
        const int allocno = order[i];
        HardRegSet rsp;
        const uint64_t* row = &m.conflict_bits[static_cast<size_t>(allocno) * words];
        const int allocno_sz = m.allocno_size[allocno];
        const HardRegSet& allocno_full_pref = m.pruned_hard_reg_full_preferences[allocno];
        for (int w = 0; w < words; ++w) {
          uint64_t bits = row[w] & nonempty_bits[w];
          while (bits != 0) {
            const int other = (w << 6) + absl::countr_zero(bits);
            bits &= (bits - 1);
            HardRegSet other_pref = m.pruned_hard_reg_full_preferences[other];
            if (m.allocno_size[other] <= allocno_sz) {
              other_pref.AndCompl(allocno_full_pref);
            }
            rsp.Ior(other_pref);
          }
        }
        regs_someone_prefers[allocno] = rsp;
        if (m.allocno_has_pruned_full_pref[allocno] != 0) {
          nonempty_bits[allocno >> 6] |= (uint64_t{1} << (allocno & 63));
        }
      }
    }
  } else {
    hard_reg_preferences.assign(m.base_hard_reg_preferences.begin(),
                                m.base_hard_reg_preferences.end());
    hard_reg_copy_preferences.assign(m.base_hard_reg_copy_preferences.begin(),
                                     m.base_hard_reg_copy_preferences.end());
    hard_reg_full_preferences.assign(m.base_hard_reg_full_preferences.begin(),
                                     m.base_hard_reg_full_preferences.end());
    regs_someone_prefers.resize(m.max_allocno);
    std::vector<int>& nonempty_pref_allocnos = scratch->nonempty_pref_pos;
    nonempty_pref_allocnos.clear();
    for (int i = m.max_allocno - 1; i >= 0; --i) {
      const int allocno = order[i];
      HardRegSet temp = hard_reg_conflicts[allocno];
      if (m.allocno_calls_crossed[allocno] == 0) {
        temp.Ior(m.fixed_regs);
      } else {
        temp.Ior(m.call_used_regs);
      }
      temp.IorCompl(RegClassContents(m.pref_class[allocno]));

      hard_reg_preferences[allocno].AndCompl(temp);
      hard_reg_copy_preferences[allocno].AndCompl(temp);
      hard_reg_full_preferences[allocno].AndCompl(temp);
      regs_someone_prefers[allocno].Clear();

      for (int other : nonempty_pref_allocnos) {
        if (m.ConflictP(allocno, other)) {
          HardRegSet other_pref = hard_reg_full_preferences[other];
          if (m.allocno_size[other] <= m.allocno_size[allocno]) {
            other_pref.AndCompl(hard_reg_full_preferences[allocno]);
          }
          regs_someone_prefers[allocno].Ior(other_pref);
        }
      }
      if (!hard_reg_full_preferences[allocno].IsEmpty()) {
        nonempty_pref_allocnos.push_back(allocno);
      }
    }
  }

  // `find_reg()` (`global.c:904-1195`), scanning hard registers in natural
  // MIPS order `0 .. FIRST_PSEUDO_REGISTER - 1` (`global.c:964-990, 1107-1118`,
  // `#ifndef REG_ALLOC_ORDER`).
  auto find_reg = [&](auto& self, int allocno, HardRegSet losers, bool alt_regs_p,
                      bool accept_call_clobbered, bool retrying) -> void {
    const RegModeInfo& mode = m.pseudo_modes[m.allocno_reg[allocno]];
    const HardRegSet mode_ok = m.allocno_mode_ok[allocno];
    const bool uniform_1 = m.allocno_uniform_nregs_1[allocno] != 0;

    // Mirrors `global.c:922-927` (`find_reg`): `accept_call_clobbered` uses
    // `call_fixed_reg_set` (excluding unsavable odd `-mfp32` FPRs & `HI`/`LO`/
    // `HILO`), non-call-crossing uses `fixed_reg_set`, otherwise `call_used_reg_set`.
    HardRegSet used2;
    if (fast_pruned && !alt_regs_p && !accept_call_clobbered && !retrying) {
      used2 = m.allocno_pref_base_used[allocno];
    } else {
      const MipsRegClass cls = alt_regs_p ? m.alt_class[allocno] : m.pref_class[allocno];
      used2 = accept_call_clobbered
                  ? m.call_fixed_regs
                  : (m.allocno_calls_crossed[allocno] == 0 ? m.fixed_regs : m.call_used_regs);
      used2.Ior(m.no_global_alloc_regs);
      used2.Ior(losers);
      used2.IorCompl(RegClassContents(cls));
    }
    HardRegSet used1 = used2;
    used1.Ior(hard_reg_conflicts[allocno]);

    HardRegSet used = used1;
    used.IorCompl(regs_used_so_far);
    if (use_someone_prefers) {
      used.Ior(regs_someone_prefers[allocno]);
    }

    int best_reg = -1;
    for (int pass = 0; pass <= 1 && best_reg < 0; ++pass) {
      if (pass == 1) {
        used = used1;
      }
      const uint64_t avail_lo = (~used.lo) & mode_ok.lo;
      const uint64_t avail_hi = (~used.hi) & mode_ok.hi;
      if (uniform_1) {
        if (avail_lo != 0) {
          best_reg = absl::countr_zero(avail_lo);
        } else if (avail_hi != 0) {
          best_reg = 64 + absl::countr_zero(avail_hi);
        }
      } else {
        uint64_t w = avail_lo;
        while (w != 0) {
          const int regno = absl::countr_zero(w);
          w &= (w - 1);
          const int lim = regno + HardRegnoNregs(regno, mode, m.mips_cfg);
          int j = regno + 1;
          while (j < lim && !used.TestBit(j)) {
            ++j;
          }
          if (j == lim) {
            best_reg = regno;
            break;
          }
        }
        if (best_reg < 0) {
          uint64_t wh = avail_hi;
          while (wh != 0) {
            const int regno = 64 + absl::countr_zero(wh);
            wh &= (wh - 1);
            const int lim = regno + HardRegnoNregs(regno, mode, m.mips_cfg);
            int j = regno + 1;
            while (j < lim && !used.TestBit(j)) {
              ++j;
            }
            if (j == lim) {
              best_reg = regno;
              break;
            }
          }
        }
      }
    }

    auto try_pref_set = [&](HardRegSet* pref_set) -> bool {
      pref_set->AndCompl(used);
      if (pref_set->IsEmpty() || best_reg < 0) {
        return false;
      }
      const MipsRegClass best_cls = RegNoRegClass(best_reg);
      auto scan_word = [&](uint64_t w, int base) -> bool {
        while (w != 0) {
          const int r = base + absl::countr_zero(w);
          w &= (w - 1);
          if (RegClassRelatedP(RegNoRegClass(r), best_cls)) {
            if (uniform_1) {
              best_reg = r;
              return true;
            }
            const int lim = r + HardRegnoNregs(r, mode, m.mips_cfg);
            int j = r + 1;
            while (j < lim && !used.TestBit(j) &&
                   RegClassRelatedP(RegNoRegClass(j), RegNoRegClass(best_reg + (j - r)))) {
              ++j;
            }
            if (j == lim) {
              best_reg = r;
              return true;
            }
          }
        }
        return false;
      };
      return scan_word(pref_set->lo & mode_ok.lo, 0) || scan_word(pref_set->hi & mode_ok.hi, 64);
    };

    if (fast_pruned && !will_run_reload_spills) {
      if (best_reg >= 0) {
        HardRegSet copy_pref = m.pruned_hard_reg_copy_preferences[allocno];
        if (!try_pref_set(&copy_pref)) {
          HardRegSet pref = m.pruned_hard_reg_preferences[allocno];
          try_pref_set(&pref);
        }
      }
    } else {
      if (!try_pref_set(&hard_reg_copy_preferences[allocno])) {
        try_pref_set(&hard_reg_preferences[allocno]);
      }
    }

    // `CALLER_SAVE_PROFITABLE` (`regs.h:165`, `global.c:1083-1095`).
    if (m.mips_cfg.caller_saves && best_reg < 0 && !accept_call_clobbered &&
        m.allocno_calls_crossed[allocno] != 0 &&
        (4 * m.allocno_calls_crossed[allocno] < m.allocno_n_refs[allocno])) {
      self(self, allocno, losers, alt_regs_p, true, retrying);
      if (reg_renumber[m.allocno_reg[allocno]] >= 0) {
        return;
      }
    }

    // Local-alloc eviction (`global.c:1102-1157`).
    if (best_reg < 0 && !retrying && m.has_any_local_reg && m.allocno_size[allocno] == 1) {
      const double tmp2 =
          static_cast<double>(m.allocno_n_refs[allocno]) / m.allocno_live_length[allocno];
      for (int regno = kFirstPseudoRegister - 1; regno >= 0; --regno) {
        if (local_reg_n_refs[regno] != 0 && !used2.TestBit(regno) && mode_ok.TestBit(regno)) {
          const double tmp1 =
              static_cast<double>(local_reg_n_refs[regno]) / local_reg_live_length[regno];
          if (tmp1 < tmp2) {
            for (int k = kFirstPseudoRegister; k < m.max_regno; ++k) {
              if (reg_renumber[k] >= 0) {
                const int r = reg_renumber[k];
                const int endregno = r + HardRegnoNregs(r, m.pseudo_modes[k], m.mips_cfg);
                if (regno >= r && regno < endregno) {
                  reg_renumber[k] = -1;
                }
              }
            }
            best_reg = regno;
            break;
          }
        }
      }
    }

    if (best_reg >= 0) {
      reg_renumber[m.allocno_reg[allocno]] = best_reg;
      HardRegSet this_reg;
      const int lim =
          uniform_1 ? (best_reg + 1) : (best_reg + HardRegnoNregs(best_reg, mode, m.mips_cfg));
      for (int j = best_reg; j < lim; ++j) {
        this_reg.SetBit(j);
        regs_used_so_far.SetBit(j);
        if (m.has_any_local_reg) {
          local_reg_n_refs[j] = 0;
        }
      }
      for (int j : m.sym_conflict_neighbors[allocno]) {
        hard_reg_conflicts[j].Ior(this_reg);
      }
    }
  };

  for (int i = 0; i < m.max_allocno; ++i) {
    const int allocno = order[i];
    if (m.allocno_live_length[allocno] >= 0) {
      find_reg(find_reg, allocno, {}, false, false, false);
      if (reg_renumber[m.allocno_reg[allocno]] >= 0) {
        continue;
      }
      if (m.alt_class[allocno] != MipsRegClass::kNoRegs) {
        find_reg(find_reg, allocno, {}, true, false, false);
      }
    }
  }

  // Pre-existing Stage 4 post-pass guard extracted verbatim from
  // `invert_global_alloc.cc` (zero `pre_state` peeking): skips the reload MD
  // spill approximation when the target `.09.greg` state explicitly retains an
  // MD hard register (`hi`/`lo`/`hilo`) on ANY pseudo (local or global). Pure
  // forward callers pass an empty `greg_cfg` (`target_reg_renumber` all `-1`),
  // so `any_target_md` is false.
  if (will_run_reload_spills) {
    SimulateGlobalReloadMdAndGrSpills(
        m,
        [&](int a, HardRegSet losers, bool alt_regs_p) {
          find_reg(find_reg, a, losers, alt_regs_p, false, true);
        },
        &reg_renumber);
  }

  scratch->allocno_hr.resize(m.max_allocno);
  int primary_mismatches = 0;
  int secondary_mismatches = 0;
  for (int a = 0; a < m.max_allocno; ++a) {
    const int hr = reg_renumber[m.allocno_reg[a]];
    scratch->allocno_hr[a] = hr;
    if (m.target_hr[a] >= 0) {
      if (hr != m.target_hr[a]) {
        ++primary_mismatches;
      }
    } else if (hr >= 0) {
      ++secondary_mismatches;
    }
  }
  auto score_local_pseudo = [&](int k) {
    const int expected_hr = m.has_target_greg ? m.target_reg_renumber[k] : m.local_reg_renumber[k];
    if (expected_hr >= 0) {
      if (reg_renumber[k] != expected_hr) {
        ++primary_mismatches;
      }
    } else if (reg_renumber[k] >= 0) {
      ++secondary_mismatches;
    }
  };
  if (fast_pruned) {
    for (int k : m.local_renumbered_pseudos) {
      score_local_pseudo(k);
    }
  } else {
    for (int k = kFirstPseudoRegister; k < m.max_regno; ++k) {
      if (m.local_reg_renumber[k] >= 0) {
        score_local_pseudo(k);
      }
    }
  }
  return {primary_mismatches, secondary_mismatches};
}

}  // namespace

ParsedGlobalAllocCfg ParseCfgForGlobalAllocModel(const RtlControlFlowGraph& out,
                                                 const RtlControlFlowGraph& liveness_cfg,
                                                 const MipsTargetConfig& mips_cfg,
                                                 const HardRegSet& scratch_hard_regs) {
  ParsedGlobalAllocCfg parsed_cfg;
  const size_t num_blocks = liveness_cfg.rpo_blocks.size();
  parsed_cfg.blocks.resize(num_blocks);

  for (size_t b = 0; b < num_blocks; ++b) {
    ParsedGlobalAllocCfg::BlockInsns& pblk = parsed_cfg.blocks[b];
    const RtlBasicBlock& live_blk = liveness_cfg.rpo_blocks[b];
    pblk.live_insns.resize(live_blk.instructions.size());
    pblk.live_valid.assign(live_blk.instructions.size(), false);
    for (size_t i = 0; i < live_blk.instructions.size(); ++i) {
      auto pn = ParsePatternAndNotes(live_blk.instructions[i]);
      if (!pn.ok()) continue;
      pblk.live_insns[i] = std::move(*pn);
      pblk.live_valid[i] = true;
    }
    if (b < out.rpo_blocks.size()) {
      const RtlBasicBlock& out_blk = out.rpo_blocks[b];
      pblk.out_insns.resize(out_blk.instructions.size());
      pblk.out_valid.assign(out_blk.instructions.size(), false);
      for (size_t i = 0; i < out_blk.instructions.size(); ++i) {
        if (i < live_blk.instructions.size() && pblk.live_valid[i] &&
            out_blk.instructions[i] == live_blk.instructions[i]) {
          pblk.out_insns[i] = pblk.live_insns[i];
          pblk.out_valid[i] = true;
        } else {
          auto pn = ParsePatternAndNotes(out_blk.instructions[i]);
          if (!pn.ok()) continue;
          if (ExprContainsOp(pn->pattern, RtlOp::kCall) && i < pblk.live_insns.size() &&
              pblk.live_valid[i]) {
            pn->reg_notes = pblk.live_insns[i].reg_notes;
          }
          pblk.out_insns[i] = std::move(*pn);
          pblk.out_valid[i] = true;
        }
      }
    }
  }

  parsed_cfg.reachable_blocks = ComputeReachableBlocksForGlobalAlloc(liveness_cfg, parsed_cfg);
  RecomputeParsedGlobalAllocCfgSummaries(mips_cfg, scratch_hard_regs, &parsed_cfg);
  return parsed_cfg;
}

ParsedGlobalAllocCfg BuildParsedGlobalAllocCfgFromPreParsed(
    const RtlControlFlowGraph& liveness_cfg,
    const std::vector<std::vector<RtlPatternAndNotes>>& live_blocks,
    const std::vector<std::vector<uint8_t>>& live_valid, const MipsTargetConfig& mips_cfg,
    const HardRegSet& scratch_hard_regs) {
  ParsedGlobalAllocCfg parsed_cfg;
  const size_t num_blocks = liveness_cfg.rpo_blocks.size();
  parsed_cfg.blocks.resize(num_blocks);

  for (size_t b = 0; b < num_blocks; ++b) {
    ParsedGlobalAllocCfg::BlockInsns& pblk = parsed_cfg.blocks[b];
    const RtlBasicBlock& live_blk = liveness_cfg.rpo_blocks[b];
    const size_t n = live_blk.instructions.size();
    const bool use_pre = (b < live_blocks.size() && live_blocks[b].size() == n);
    const bool has_valid = (b < live_valid.size() && live_valid[b].size() == n);
    pblk.live_insns.resize(n);
    pblk.live_valid.assign(n, false);
    pblk.out_insns.resize(n);
    pblk.out_valid.assign(n, false);
    for (size_t i = 0; i < n; ++i) {
      if (use_pre) {
        if (has_valid && !live_valid[b][i]) {
          continue;
        }
        pblk.live_insns[i] = live_blocks[b][i];
        pblk.live_valid[i] = true;
        pblk.out_insns[i] = live_blocks[b][i];
        pblk.out_valid[i] = true;
      } else {
        auto pn = ParsePatternAndNotes(live_blk.instructions[i]);
        if (!pn.ok()) continue;
        pblk.live_insns[i] = *pn;
        pblk.live_valid[i] = true;
        pblk.out_insns[i] = std::move(*pn);
        pblk.out_valid[i] = true;
      }
    }
  }

  parsed_cfg.reachable_blocks = ComputeReachableBlocksForGlobalAlloc(liveness_cfg, parsed_cfg);
  RecomputeParsedGlobalAllocCfgSummaries(mips_cfg, scratch_hard_regs, &parsed_cfg);
  return parsed_cfg;
}

namespace {

constexpr uint8_t kMipsConstMaskNone = 0x00u;
constexpr uint8_t kMipsConstMaskJ = 0x01u;    // `0` (`config/mips/mips.h:1512`)
constexpr uint8_t kMipsConstMaskI = 0x07u;    // `[-32768, 32767]` (`mips.h:1507, 1511`)
constexpr uint8_t kMipsConstMaskK = 0x0bu;    // `[0, 65535]` (`mips.h:1508, 1513`)
constexpr uint8_t kMipsConstMaskIK = 0x0fu;   // `[-32768, 65535]` (`movqi`/`movhi`)
constexpr uint8_t kMipsConstMaskAny = 0x1fu;  // any `const_int` (`movsi`/`movdi` reg RHS)

// Collects every read pseudo in `pat` along with the intersection of MIPS
// immediate constraint masks (`config/mips/mips.h:1507-1525`,
// `config/mips/mips.md`) permitted at each of its read operand positions.
void CollectNonMoveReadPseudoMasks(const RtlExpr& pat, const MipsTargetConfig& mips_cfg,
                                   absl::btree_map<int, uint8_t>* out) {
  auto record_read = [&](int regno, uint8_t mask) {
    auto [it, inserted] = out->emplace(regno, mask);
    if (!inserted) {
      it->second &= mask;
    }
  };
  auto collect_reg_only = [&](const auto& self, const RtlExpr& e, bool is_dst) -> void {
    if (e.op == RtlOp::kSet && e.children.size() == 2) {
      self(self, e.children[0], true);
      self(self, e.children[1], false);
      return;
    }
    if (e.op == RtlOp::kClobber) {
      if (!e.children.empty() && e.children[0].op == RtlOp::kMem) {
        self(self, e.children[0], false);
      }
      return;
    }
    if (is_dst && (e.op == RtlOp::kReg || (e.op == RtlOp::kSubreg && !e.children.empty() &&
                                           e.children[0].op == RtlOp::kReg))) {
      return;
    }
    if (e.IsPseudoReg()) {
      record_read(e.RegNo(), kMipsConstMaskNone);
      return;
    }
    for (const RtlExpr& ch : e.children) {
      self(self, ch, false);
    }
  };
  auto collect_operand = [&](const RtlExpr& op, uint8_t mask) {
    if (op.IsPseudoReg()) {
      record_read(op.RegNo(), mask);
    } else {
      collect_reg_only(collect_reg_only, op, false);
    }
  };
  if (pat.op != RtlOp::kSet || pat.children.size() != 2) {
    collect_reg_only(collect_reg_only, pat, false);
    return;
  }
  const RtlExpr& dst = pat.children[0];
  const RtlExpr& src = pat.children[1];
  collect_reg_only(collect_reg_only, dst, /*is_dst=*/true);

  if (src.IsPseudoReg()) {
    uint8_t mask = kMipsConstMaskNone;
    if (dst.op == RtlOp::kMem) {
      // `movqi`/`movhi`/`movsi`/`movdi_internal2` stores allow `'J'` (`0`)
      // (`config/mips/mips.md:3062-3063, 3291-3292, 3365-3366, 3417-3418`).
      if (dst.mode == RtlMachineMode::kQi || dst.mode == RtlMachineMode::kHi ||
          dst.mode == RtlMachineMode::kSi ||
          (dst.mode == RtlMachineMode::kDi && mips_cfg.gp_64bit)) {
        mask = kMipsConstMaskJ;
      }
    } else if (dst.op == RtlOp::kReg || (dst.op == RtlOp::kSubreg && !dst.children.empty() &&
                                         dst.children[0].op == RtlOp::kReg)) {
      if (src.mode == RtlMachineMode::kQi || src.mode == RtlMachineMode::kHi) {
        mask = kMipsConstMaskIK;
      } else if (src.mode == RtlMachineMode::kSi || src.mode == RtlMachineMode::kDi) {
        mask = kMipsConstMaskAny;
      }
    }
    record_read(src.RegNo(), mask);
    return;
  }

  const RtlExpr* rhs = &src;
  if (mips_cfg.gp_64bit && rhs->op == RtlOp::kSignExtend && rhs->mode == RtlMachineMode::kDi &&
      rhs->children.size() == 1 &&
      (rhs->children[0].op == RtlOp::kPlus || rhs->children[0].op == RtlOp::kMinus) &&
      rhs->children[0].mode == RtlMachineMode::kSi) {
    rhs = &rhs->children[0];
  }

  const bool mode_ok_si_or_gp64_di =
      (rhs->mode == RtlMachineMode::kSi) || (rhs->mode == RtlMachineMode::kDi && mips_cfg.gp_64bit);

  if ((rhs->op == RtlOp::kPlus || rhs->op == RtlOp::kMinus) && rhs->children.size() == 2 &&
      mode_ok_si_or_gp64_di) {
    // `mips.md:367-368, 544-545, 560-561, 604-605, 768-769, 784-785`: `"dJ"`, `"dI"`.
    collect_operand(rhs->children[0], kMipsConstMaskJ);
    collect_operand(rhs->children[1], kMipsConstMaskI);
    return;
  }
  if ((rhs->op == RtlOp::kAnd || rhs->op == RtlOp::kIor || rhs->op == RtlOp::kXor) &&
      rhs->children.size() == 2 &&
      (rhs->mode == RtlMachineMode::kSi ||
       (rhs->mode == RtlMachineMode::kDi && mips_cfg.gp_64bit && rhs->op != RtlOp::kIor))) {
    // `mips.md:1848-1849, 1891-1892, 1903-1904, 1949-1950, 1995`: `"%d,d"`, `"d,K"`.
    const bool lhs_can_swap_k =
        rhs->children[0].IsPseudoReg() && !rhs->children[1].IsConstInt() &&
        !(rhs->children[1].IsPseudoReg() && rhs->children[1].RegNo() == rhs->children[0].RegNo());
    collect_operand(rhs->children[0], lhs_can_swap_k ? kMipsConstMaskK : kMipsConstMaskNone);
    collect_operand(rhs->children[1], kMipsConstMaskK);
    return;
  }
  if (rhs->op == RtlOp::kNot && rhs->children.size() == 1 && rhs->children[0].op == RtlOp::kIor &&
      rhs->children[0].children.size() == 2 &&
      (rhs->mode == RtlMachineMode::kSi ||
       (rhs->mode == RtlMachineMode::kDi && mips_cfg.gp_64bit))) {
    // `mips.md:1798-1799` (`norsi3`): `"dJ"`, `"dJ"`.
    collect_operand(rhs->children[0].children[0], kMipsConstMaskJ);
    collect_operand(rhs->children[0].children[1], kMipsConstMaskJ);
    return;
  }
  if ((rhs->op == RtlOp::kAshift || rhs->op == RtlOp::kAshiftrt || rhs->op == RtlOp::kLshiftrt ||
       rhs->op == RtlOp::kLt || rhs->op == RtlOp::kLtu || rhs->op == RtlOp::kGe ||
       rhs->op == RtlOp::kGeu) &&
      rhs->children.size() == 2 && mode_ok_si_or_gp64_di) {
    // `mips.md:3689, 3899, 3916, 4124, 4141, 4350, 5122, 5145, 5191, 5201,
    // 5380, 5403, 5449, 5459`: `"d"`, `"dI"`.
    collect_operand(rhs->children[0], kMipsConstMaskNone);
    collect_operand(rhs->children[1], kMipsConstMaskI);
    return;
  }
  if ((rhs->op == RtlOp::kGt || rhs->op == RtlOp::kGtu) && rhs->children.size() == 2 &&
      mode_ok_si_or_gp64_di) {
    // `mips.md:5079, 5089, 5337, 5347`: `"d"`, `"dJ"`.
    collect_operand(rhs->children[0], kMipsConstMaskNone);
    collect_operand(rhs->children[1], kMipsConstMaskJ);
    return;
  }
  if ((rhs->op == RtlOp::kEq || rhs->op == RtlOp::kNe) && rhs->children.size() == 2 &&
      mode_ok_si_or_gp64_di) {
    // `mips.md:4903, 4929, 5001, 5027`: `"%d,d"`, `"d,K"`.
    const bool lhs_can_swap_k =
        rhs->children[0].IsPseudoReg() && !rhs->children[1].IsConstInt() &&
        !(rhs->children[1].IsPseudoReg() && rhs->children[1].RegNo() == rhs->children[0].RegNo());
    collect_operand(rhs->children[0], lhs_can_swap_k ? kMipsConstMaskK : kMipsConstMaskNone);
    collect_operand(rhs->children[1], kMipsConstMaskK);
    return;
  }
  collect_reg_only(collect_reg_only, src, /*is_dst=*/false);
}

void RecomputeSingleBlockSummary(const MipsTargetConfig& mips_cfg,
                                 const HardRegSet& scratch_hard_regs,
                                 ParsedGlobalAllocCfg::BlockInsns* pblk) {
  pblk->block_regs_ever_live.Clear();
  pblk->block_non_move_read_pseudo_groups.clear();
  pblk->block_non_move_read_pseudo_const_masks.clear();
  pblk->block_const_int_equiv_values.clear();
  for (size_t i = 0; i < pblk->live_insns.size(); ++i) {
    if (!pblk->live_valid[i]) continue;
    const RtlPatternAndNotes& pn = pblk->live_insns[i];
    if (pn.pattern.op == RtlOp::kNote || pn.pattern.op == RtlOp::kCodeLabel ||
        pn.pattern.op == RtlOp::kBarrier) {
      continue;
    }
    if (const RtlExpr* sset_eq = SingleSet(pn);
        sset_eq != nullptr && sset_eq->children.size() == 2 && sset_eq->children[0].IsPseudoReg()) {
      for (const RtlRegNote& note : pn.reg_notes) {
        if (note.kind == RtlMachineMode::kRegEquiv && note.datum.IsConstInt()) {
          pblk->block_const_int_equiv_values[sset_eq->children[0].RegNo()] = note.datum.int_val;
          break;
        }
      }
    }
    // Mirrors `flow.c:2046, 2443, 2485` (`mark_set_1`, `mark_used_regs`) +
    // `local-alloc.c:1303-1363` (`scratch_list`): exclude only `(clobber (reg hr))`
    // `match_scratch` operands allocated by `local_alloc` (preserving
    // `regs_ever_live[hr]` when `hr` also appears as an explicit non-scratch
    // hard register elsewhere in the function).
    bool insn_has_gpr_or_fpr_match_scratch = false;
    if (pn.pattern.op == RtlOp::kParallel && !pn.pattern.children.empty() &&
        pn.pattern.children[0].op == RtlOp::kSet && pn.pattern.children[0].children.size() == 2) {
      const RtlExpr& dst0 = pn.pattern.children[0].children[0];
      const RtlExpr& src0 = pn.pattern.children[0].children[1];
      if (src0.op == RtlOp::kFfs || src0.op == RtlOp::kFix || src0.op == RtlOp::kUnsignedFix ||
          (dst0.op == RtlOp::kMem && dst0.mode == RtlMachineMode::kBLK && src0.op == RtlOp::kMem &&
           src0.mode == RtlMachineMode::kBLK)) {
        insn_has_gpr_or_fpr_match_scratch = true;
      }
    }
    auto is_scratch_clobber_expr = [&](const RtlExpr& expr) {
      if (expr.op != RtlOp::kClobber || expr.children.empty() ||
          expr.children[0].op != RtlOp::kReg || expr.children[0].IsArgPointerReg() ||
          expr.children[0].RegNo() >= kFirstPseudoRegister) {
        return false;
      }
      const int hr = expr.children[0].RegNo();
      const bool is_md_scratch = (hr == kHiRegnum || hr == kLoRegnum || hr == kHiloRegnum);
      return (is_md_scratch || insn_has_gpr_or_fpr_match_scratch) && scratch_hard_regs.TestBit(hr);
    };
    auto mark_explicit_hard_regs = [&](const auto& self, const RtlExpr& e,
                                       bool is_store_dst) -> void {
      if (is_scratch_clobber_expr(e)) {
        return;
      }
      if (e.op == RtlOp::kReg) {
        if (e.IsArgPointerReg() || e.RegNo() >= kFirstPseudoRegister) {
          return;
        }
        const int r0 = e.RegNo();
        if (r0 == kArgPointerRegnum || (r0 == kFramePointerRegnum && !is_store_dst)) {
          return;
        }
        const int nregs = HardRegnoNregs(r0, {e.mode, e.raw_mode}, mips_cfg);
        for (int k = r0; k < r0 + nregs && k < kFirstPseudoRegister; ++k) {
          pblk->block_regs_ever_live.SetBit(k);
        }
        return;
      }
      for (const RtlExpr& ch : e.children) {
        self(self, ch, is_store_dst);
      }
    };
    NoteStores(pn.pattern, [&](const RtlExpr& dst, const RtlExpr& setter) {
      if (is_scratch_clobber_expr(setter)) {
        return;
      }
      const RtlExpr* base_dst = &dst;
      while ((base_dst->op == RtlOp::kSubreg || base_dst->op == RtlOp::kStrictLowPart ||
              base_dst->op == RtlOp::kZeroExtract || base_dst->op == RtlOp::kSignExtract) &&
             !base_dst->children.empty()) {
        base_dst = &base_dst->children[0];
      }
      if (base_dst->op == RtlOp::kReg) {
        mark_explicit_hard_regs(mark_explicit_hard_regs, *base_dst, /*is_store_dst=*/true);
      }
    });
    mark_explicit_hard_regs(mark_explicit_hard_regs, pn.pattern, /*is_store_dst=*/false);
    for (const RtlExpr& fu : pn.call_fusage) {
      mark_explicit_hard_regs(mark_explicit_hard_regs, fu, /*is_store_dst=*/false);
    }

    if (pn.pattern.op != RtlOp::kUse) {
      const RtlExpr* sset = SingleSet(pn);
      const bool is_plain_reg_move = sset != nullptr && sset->children.size() == 2 &&
                                     sset->children[0].op == RtlOp::kReg &&
                                     sset->children[1].op == RtlOp::kReg;
      if (!is_plain_reg_move) {
        absl::btree_map<int, uint8_t> read_pseudo_masks;
        CollectNonMoveReadPseudoMasks(pn.pattern, mips_cfg, &read_pseudo_masks);
        if (!read_pseudo_masks.empty()) {
          std::vector<int> grp;
          std::vector<uint8_t> masks;
          grp.reserve(read_pseudo_masks.size());
          masks.reserve(read_pseudo_masks.size());
          for (const auto& [p, mask] : read_pseudo_masks) {
            grp.push_back(p);
            masks.push_back(mask);
          }
          pblk->block_non_move_read_pseudo_groups.push_back(std::move(grp));
          pblk->block_non_move_read_pseudo_const_masks.push_back(std::move(masks));
        }
      }
    }
  }
}

void MergeParsedGlobalAllocBlockSummaries(ParsedGlobalAllocCfg* parsed_cfg) {
  parsed_cfg->regs_ever_live.Clear();
  parsed_cfg->non_move_read_pseudo_groups.clear();
  parsed_cfg->non_move_read_pseudo_const_masks.clear();
  parsed_cfg->const_int_equiv_values.clear();
  for (size_t b = 0; b < parsed_cfg->blocks.size(); ++b) {
    if (b < parsed_cfg->reachable_blocks.size() && !parsed_cfg->reachable_blocks[b]) {
      continue;
    }
    const ParsedGlobalAllocCfg::BlockInsns& pblk = parsed_cfg->blocks[b];
    parsed_cfg->regs_ever_live.Ior(pblk.block_regs_ever_live);
    for (const std::vector<int>& grp : pblk.block_non_move_read_pseudo_groups) {
      parsed_cfg->non_move_read_pseudo_groups.push_back(grp);
    }
    for (const std::vector<uint8_t>& masks : pblk.block_non_move_read_pseudo_const_masks) {
      parsed_cfg->non_move_read_pseudo_const_masks.push_back(masks);
    }
    for (const auto& [p, val] : pblk.block_const_int_equiv_values) {
      parsed_cfg->const_int_equiv_values[p] = val;
    }
  }
}

}  // namespace

void RecomputeParsedGlobalAllocCfgSummaries(const MipsTargetConfig& mips_cfg,
                                            const HardRegSet& scratch_hard_regs,
                                            ParsedGlobalAllocCfg* parsed_cfg, bool compile_tape) {
  const size_t num_blocks = parsed_cfg->blocks.size();
  for (size_t b = 0; b < num_blocks; ++b) {
    if (b < parsed_cfg->reachable_blocks.size() && !parsed_cfg->reachable_blocks[b]) {
      parsed_cfg->blocks[b].block_regs_ever_live.Clear();
      parsed_cfg->blocks[b].block_non_move_read_pseudo_groups.clear();
      parsed_cfg->blocks[b].block_non_move_read_pseudo_const_masks.clear();
      parsed_cfg->blocks[b].block_const_int_equiv_values.clear();
      continue;
    }
    RecomputeSingleBlockSummary(mips_cfg, scratch_hard_regs, &parsed_cfg->blocks[b]);
  }
  MergeParsedGlobalAllocBlockSummaries(parsed_cfg);
  if (compile_tape) {
    parsed_cfg->compiled_tape = CompileGlobalAllocTape(*parsed_cfg, mips_cfg);
  } else {
    parsed_cfg->compiled_tape.valid = false;
  }
}

void RecomputeParsedGlobalAllocCfgBlock(size_t block_idx, const MipsTargetConfig& mips_cfg,
                                        const HardRegSet& scratch_hard_regs,
                                        ParsedGlobalAllocCfg* parsed_cfg) {
  if (block_idx >= parsed_cfg->blocks.size()) {
    return;
  }
  const bool reachable =
      block_idx >= parsed_cfg->reachable_blocks.size() || parsed_cfg->reachable_blocks[block_idx];
  if (reachable) {
    RecomputeSingleBlockSummary(mips_cfg, scratch_hard_regs, &parsed_cfg->blocks[block_idx]);
  } else {
    parsed_cfg->blocks[block_idx].block_regs_ever_live.Clear();
    parsed_cfg->blocks[block_idx].block_non_move_read_pseudo_groups.clear();
    parsed_cfg->blocks[block_idx].block_non_move_read_pseudo_const_masks.clear();
    parsed_cfg->blocks[block_idx].block_const_int_equiv_values.clear();
  }
  MergeParsedGlobalAllocBlockSummaries(parsed_cfg);
  if (parsed_cfg->compiled_tape.valid &&
      SameMipsTargetConfig(parsed_cfg->compiled_tape.mips_cfg, mips_cfg) &&
      parsed_cfg->compiled_tape.blocks.size() == parsed_cfg->blocks.size()) {
    if (reachable) {
      parsed_cfg->compiled_tape.blocks[block_idx] = CompileSingleGlobalAllocTapeBlock(
          parsed_cfg->blocks[block_idx], mips_cfg, &parsed_cfg->compiled_tape.mode_table);
    } else {
      parsed_cfg->compiled_tape.blocks[block_idx] = CompiledGlobalAllocTape::BlockTape{};
    }
    bool any_alloca = false;
    for (const CompiledGlobalAllocTape::BlockTape& bt : parsed_cfg->compiled_tape.blocks) {
      if (bt.calls_alloca) {
        any_alloca = true;
        break;
      }
    }
    parsed_cfg->compiled_tape.calls_alloca = any_alloca;
  } else {
    parsed_cfg->compiled_tape.valid = false;
  }
}

SimResult SimulateGlobalAlloc(const GlobalAllocModel& m, const std::vector<int>& order,
                              bool simulate_reload_spills, GlobalAllocSimScratch* scratch) {
  SimResult res;
  if (m.max_allocno == 0) {
    return res;
  }
  GlobalAllocSimScratch local_scratch;
  GlobalAllocSimScratch* s = (scratch != nullptr) ? scratch : &local_scratch;
  const auto [pri_mis, sec_mis] = SimulateGlobalAllocCore(m, order, simulate_reload_spills, s);
  res.primary_mismatches = pri_mis;
  res.secondary_mismatches = sec_mis;
  if (scratch != nullptr) {
    res.allocno_hr = s->allocno_hr;
    res.reg_renumber = s->reg_renumber;
  } else {
    res.allocno_hr = std::move(s->allocno_hr);
    res.reg_renumber = std::move(s->reg_renumber);
  }
  return res;
}

std::pair<int, int> SimulateGlobalAllocScoreOnly(const GlobalAllocModel& m,
                                                 const std::vector<int>& order,
                                                 GlobalAllocSimScratch* scratch,
                                                 bool simulate_reload_spills) {
  return SimulateGlobalAllocCore(m, order, simulate_reload_spills, scratch);
}

bool HasSurvivingLocalPreference(const GlobalAllocModel& m, int allocno, int p_loc, int hr_loc) {
  if (allocno < 0 || allocno >= m.max_allocno || hr_loc < 0 || hr_loc >= kFirstPseudoRegister) {
    return false;
  }
  const RegModeInfo loc_mode = (p_loc >= 0 && p_loc < static_cast<int>(m.pseudo_modes.size()))
                                   ? m.pseudo_modes[p_loc]
                                   : RegModeInfo{};
  const int loc_span = std::max(1, HardRegnoNregs(hr_loc, loc_mode, m.mips_cfg));
  const int glob_span = std::max(1, m.allocno_size[allocno]);
  const int lo = std::max(0, hr_loc - (glob_span - 1));
  const int hi = std::min(kFirstPseudoRegister, hr_loc + loc_span);
  HardRegSet prefs;
  HardRegSet full_prefs;
  if (m.pruned_prefs_ready && static_cast<size_t>(allocno) < m.pruned_hard_reg_preferences.size() &&
      static_cast<size_t>(allocno) < m.pruned_hard_reg_full_preferences.size()) {
    prefs = m.pruned_hard_reg_preferences[allocno];
    full_prefs = m.pruned_hard_reg_full_preferences[allocno];
  } else {
    HardRegSet prune_mask = m.base_hard_reg_conflicts[allocno];
    prune_mask.Ior(m.allocno_calls_crossed[allocno] == 0 ? m.fixed_regs : m.call_used_regs);
    prune_mask.IorCompl(RegClassContents(m.pref_class[allocno]));
    prefs = m.base_hard_reg_preferences[allocno];
    prefs.AndCompl(prune_mask);
    full_prefs = m.base_hard_reg_full_preferences[allocno];
    full_prefs.AndCompl(prune_mask);
  }
  for (int r = lo; r < hi; ++r) {
    if (prefs.TestBit(r) || full_prefs.TestBit(r)) {
      return true;
    }
  }
  return false;
}

std::vector<int> SortAllocnoOrder(const GlobalAllocModel& m) {
  std::vector<int> order(m.max_allocno);
  for (int i = 0; i < m.max_allocno; ++i) {
    order[i] = i;
  }
  std::sort(order.begin(), order.end(), [&](int a, int b) {
    const int pri_a =
        ComputeAllocnoPriority(m.allocno_n_refs[a], m.allocno_live_length[a], m.allocno_size[a]);
    const int pri_b =
        ComputeAllocnoPriority(m.allocno_n_refs[b], m.allocno_live_length[b], m.allocno_size[b]);
    if (pri_a != pri_b) {
      return pri_a > pri_b;
    }
    return a < b;
  });
  return order;
}

GlobalAllocModel BuildGlobalAllocModel(
    const RtlControlFlowGraph& out, const RtlControlFlowGraph& liveness_cfg,
    const RtlControlFlowGraph& greg_cfg, const MipsTargetConfig& mips_cfg,
    const absl::btree_map<int, PseudoLivenessSummary>& pseudo_summaries,
    const absl::btree_map<int, RegModeInfo>& pseudo_modes,
    const absl::btree_map<int, PseudoRegClassChoice>& float_pseudo_reg_classes,
    const HardRegSet& scratch_hard_regs, const ParsedGlobalAllocCfg* parsed_cache) {
  GlobalAllocModel m;
  std::vector<int> reg_live_length;
  InitGlobalAllocnosAndClasses(out, liveness_cfg, greg_cfg, mips_cfg, pseudo_summaries,
                               pseudo_modes, float_pseudo_reg_classes, &reg_live_length, &m);
  if (m.max_allocno == 0) {
    return m;
  }
  ParsedGlobalAllocCfg owned_parsed;
  const ParsedGlobalAllocCfg* pcfg = parsed_cache;
  if (pcfg == nullptr) {
    owned_parsed = ParseCfgForGlobalAllocModel(out, liveness_cfg, mips_cfg, scratch_hard_regs);
    pcfg = &owned_parsed;
  }
  CompiledGlobalAllocTape owned_tape;
  const CompiledGlobalAllocTape* tape = &pcfg->compiled_tape;
  if (!tape->valid || !SameMipsTargetConfig(tape->mips_cfg, mips_cfg)) {
    owned_tape = CompileGlobalAllocTape(*pcfg, mips_cfg);
    tape = &owned_tape;
  }
  ComputeRegsEverLiveAndBaseUseStats(out, *pcfg, *tape, mips_cfg, scratch_hard_regs,
                                     reg_live_length, &m);
  RecordGlobalConflictsAndPreferences(out, *pcfg, *tape, mips_cfg, &m);
  FinalizeEliminableAndExpandPreferences(*tape, &m);
  return m;
}

}  // namespace rom_nom_nom::lifter
