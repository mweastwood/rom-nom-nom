#include "lifter/invert_alter_reg.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/container/inlined_vector.h"
#include "absl/status/statusor.h"
#include "absl/strings/numbers.h"
#include "absl/types/span.h"
#include "core/compiler_flags.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "lifter/global_alloc_model.h"
#include "lifter/local_alloc_model.h"
#include "lifter/mips_reg_alloc_common.h"
#include "lifter/reconstruct_hard_reg_liveness.h"
#include "lifter/rtl_liveness.h"
#include "lifter/sched_model.h"
#include "lifter/stack_frame_slot_classifier.h"

namespace rom_nom_nom::lifter {
namespace {

constexpr int kStackPointerRegno = 29;
constexpr int kFramePointerRegno = 30;
constexpr int kStackSlotAlignmentBytes = static_cast<int>(kMipsSpillSlotBucketBytes);

// Reaching-definition token sentinels on physical hard-register words `0..67`:
// - `kPinnedAbiToken`: value originates from a hardware-pinned ABI boundary
//   (entry incoming parameter `$a0..$a3` / `$f12..$f15`, `CALL_INSN` hardware
//   return register, or `REG_FUNCTION_VALUE_P` `/i` write).
// - `kUninitEntryToken`: upward-exposed entry token for non-ABI allocatable
//   hard registers so multiple upward-exposed reads of an uninitialized hard
//   register in synthetic snippets unify per signature.
constexpr int kPinnedAbiToken = -1;
constexpr int kUninitEntryToken = -2;

using WordReachList = absl::InlinedVector<int, 4>;
using WordReachArray = std::array<WordReachList, kFirstPseudoRegister>;

RtlControlFlowGraph BuildPreAllocSched1ProbeCfg(
    const RtlControlFlowGraph& base_cfg,
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks,
    const absl::btree_map<int, int>& extra_rewrite, const CompilationProfile& profile,
    bool update_reg_notes,
    std::vector<std::vector<RtlPatternAndNotes>>* probe_parsed_out = nullptr) {
  RtlControlFlowGraph probe = base_cfg;
  const bool fast_ast_only = (probe_parsed_out != nullptr);
  auto rewrite_fn = [&](RtlExpr& r) {
    if (r.IsPseudoReg()) {
      if (const auto it = extra_rewrite.find(r.RegNo()); it != extra_rewrite.end()) {
        r.SetRegNo(it->second);
        if (it->second == kFramePointerRegno) {
          r.str_val = "$fp";
        }
      }
    }
  };
  std::vector<std::vector<RtlPatternAndNotes>> in_parsed(probe.rpo_blocks.size());
  for (size_t bi = 0; bi < all_parsed_blocks.size() && bi < probe.rpo_blocks.size(); ++bi) {
    RtlBasicBlock& blk = probe.rpo_blocks[bi];
    const size_t n = all_parsed_blocks[bi].size();
    const bool aligned_rtl_insns = (blk.rtl_insns.size() == n);
    const bool aligned_insns = (blk.instructions.size() == n);
    std::vector<RtlInsn> old_rtl_insns;
    std::vector<std::string> old_insns;
    if (aligned_rtl_insns) {
      old_rtl_insns = std::move(blk.rtl_insns);
      blk.rtl_insns.clear();
      blk.rtl_insns.reserve(n);
    }
    if (aligned_insns) {
      old_insns = std::move(blk.instructions);
    }
    blk.instructions.clear();
    blk.instructions.reserve(n);
    in_parsed[bi].reserve(n);
    for (size_t i = 0; i < n; ++i) {
      const RtlPatternAndNotes& src_pn = all_parsed_blocks[bi][i];
      const RtlExpr& pat = src_pn.pattern;
      if (pat.op == RtlOp::kNote &&
          (pat.str_val == "NOTE_INSN_DELETED" ||
           (!pat.generic_items.empty() && pat.generic_items[0].text == "NOTE_INSN_DELETED"))) {
        continue;
      }
      RtlPatternAndNotes pn = src_pn;
      if (!extra_rewrite.empty()) {
        pn.RewriteRegs(rewrite_fn);
      }
      if (fast_ast_only) {
        if (aligned_insns) {
          blk.instructions.push_back(std::move(old_insns[i]));
        } else {
          blk.instructions.emplace_back();
        }
        if (aligned_rtl_insns) {
          RtlInsn ri = std::move(old_rtl_insns[i]);
          if (pn.has_explicit_call_fusage) {
            ri.has_explicit_call_fusage = true;
            ri.call_fusage = pn.call_fusage;
          } else if (!extra_rewrite.empty() && ri.has_explicit_call_fusage) {
            for (RtlExpr& fu : ri.call_fusage) {
              fu.RewriteRegs(rewrite_fn);
            }
          }
          blk.rtl_insns.push_back(std::move(ri));
        }
        in_parsed[bi].push_back(std::move(pn));
        continue;
      }
      std::string formatted = FormatGccPrintRtlPatternAndNotes(
          pn.pattern, pn.reg_notes, pn.bracketed_notes, /*call_fusage=*/{});
      if (!aligned_rtl_insns) {
        blk.instructions.push_back(std::move(formatted));
        in_parsed[bi].push_back(std::move(pn));
        continue;
      }
      RtlInsn ri = std::move(old_rtl_insns[i]);
      ri.canonical_pattern = formatted;
      if (pn.has_explicit_call_fusage) {
        ri.has_explicit_call_fusage = true;
        ri.call_fusage = pn.call_fusage;
      } else if (!extra_rewrite.empty() && ri.has_explicit_call_fusage) {
        for (RtlExpr& fu : ri.call_fusage) {
          fu.RewriteRegs(rewrite_fn);
        }
      }
      ri.loop_note_kind = ParseRtlLoopNoteKind(ri.canonical_pattern);
      blk.instructions.push_back(std::move(formatted));
      blk.rtl_insns.push_back(std::move(ri));
      in_parsed[bi].push_back(std::move(pn));
    }
    if (!aligned_rtl_insns) {
      blk.SyncRtlInsnsFromInstructions();
    }
  }
  probe.sideband.reg_n_sets.clear();
  probe.sideband.reg_n_calls_crossed.clear();
  probe.sideband.reg_live_length.clear();
  probe.sideband.basic_block_live_at_start.clear();
  ReconstructRtlLiveness(&probe, profile,
                         RtlLivenessOptions{
                             .reload_completed = false,
                             .update_reg_notes = update_reg_notes,
                             .preserve_phantom_pseudos = true,
                             .include_call_reg_notes = true,
                             .pre_parsed_blocks = &in_parsed,
                             .out_parsed_blocks = probe_parsed_out,
                             .skip_instruction_string_formatting = fast_ast_only,
                         });
  return probe;
}

absl::btree_set<int> CollectBlockLiveAtEnd(const RtlControlFlowGraph& probe, size_t b) {
  absl::btree_set<int> live_at_end;
  auto union_live_at_start = [&](size_t target) {
    if (const auto it = probe.sideband.basic_block_live_at_start.find(static_cast<int>(target));
        it != probe.sideband.basic_block_live_at_start.end()) {
      live_at_end.insert(it->second.begin(), it->second.end());
    }
  };
  for (size_t succ : probe.rpo_blocks[b].successors) {
    union_live_at_start(succ);
  }
  for (size_t target : probe.rpo_blocks[b].addr_vec_targets) {
    union_live_at_start(target);
  }
  return live_at_end;
}

bool IsPreAllocCfgBlocksSched1Achievable(
    const RtlControlFlowGraph& probe, absl::Span<const size_t> check_blocks,
    const CompilationProfile& profile,
    const std::vector<std::vector<RtlPatternAndNotes>>* parsed_blocks = nullptr) {
  if (check_blocks.empty()) {
    return true;
  }
  const sched_model::MachineModel mm = sched_model::MachineModel::FromProfile(profile);
  const sched_model::RegFacts facts =
      sched_model::RegFacts::FromPrecomputedLiveness(probe, parsed_blocks);
  for (size_t b : check_blocks) {
    if (b >= probe.rpo_blocks.size()) {
      continue;
    }
    const sched_model::ParsedSchedRegion region =
        (parsed_blocks != nullptr && b < parsed_blocks->size() &&
         (*parsed_blocks)[b].size() == probe.rpo_blocks[b].instructions.size())
            ? sched_model::ParseBlockForSchedModelFromParsed(
                  probe.rpo_blocks[b], (*parsed_blocks)[b], b, sched_model::Phase::kSched1)
            : sched_model::ParseBlockForSchedModel(probe.rpo_blocks[b], b,
                                                   sched_model::Phase::kSched1);
    if (!region.valid || region.has_mid_block_loop_barrier || region.sched_block.size() <= 1) {
      continue;
    }
    const absl::btree_set<int> live_at_end = CollectBlockLiveAtEnd(probe, b);
    if (!sched_model::IsAchievable(region.sched_block, facts, mm, sched_model::Phase::kSched1,
                                   live_at_end)) {
      return false;
    }
  }
  return true;
}

// Mirrors `sched.c:2469-2549` (`birthing_insn_p`, `adjust_priority`) and
// `sched.c:1658-1792` (`sched_analyze_1`): checks whether block `b` (or all
// blocks in `check_blocks`) remains in `Im(F_sched1)` after applying
// `extra_rewrite` (`pseudo -> hard_reg` or `pseudo -> coalesced_pseudo`).
bool ArePreAllocBlocksSched1Achievable(
    const RtlControlFlowGraph& base_cfg, absl::Span<const size_t> check_blocks,
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks,
    const absl::btree_map<int, int>& extra_rewrite, const CompilationProfile& profile,
    bool update_reg_notes = false) {
  if (check_blocks.empty()) {
    return true;
  }
  std::vector<std::vector<RtlPatternAndNotes>> probe_parsed;
  const RtlControlFlowGraph probe = BuildPreAllocSched1ProbeCfg(
      base_cfg, all_parsed_blocks, extra_rewrite, profile, update_reg_notes, &probe_parsed);
  return IsPreAllocCfgBlocksSched1Achievable(probe, check_blocks, profile, &probe_parsed);
}

std::optional<RtlLoopNoteKind> ExtractLoopNoteKind(const RtlBasicBlock& blk, size_t idx,
                                                   const RtlExpr& pat) {
  if (idx < blk.rtl_insns.size() && blk.rtl_insns[idx].loop_note_kind.has_value()) {
    return blk.rtl_insns[idx].loop_note_kind;
  }
  if (pat.op != RtlOp::kNote) {
    return std::nullopt;
  }
  if (auto lk = ParseRtlLoopNoteKind(pat.str_val); lk.has_value()) {
    return lk;
  }
  for (const auto& item : pat.generic_items) {
    if (auto lk = ParseRtlLoopNoteKind(item.text); lk.has_value()) {
      return lk;
    }
  }
  return std::nullopt;
}

struct ReachState {
  WordReachArray defs{};
  WordReachArray partial_overwriters{};
};

struct RegWebSignature {
  int hard_regno = -1;
  RtlMachineMode mode = RtlMachineMode::kNone;
  bool volatil = false;
  bool in_struct = false;
  bool unchanging = false;

  bool operator==(const RegWebSignature& other) const {
    return hard_regno == other.hard_regno && mode == other.mode && volatil == other.volatil &&
           in_struct == other.in_struct && unchanging == other.unchanging;
  }

  bool operator!=(const RegWebSignature& other) const { return !(*this == other); }

  bool operator<(const RegWebSignature& other) const {
    if (hard_regno != other.hard_regno) return hard_regno < other.hard_regno;
    if (mode != other.mode) return mode < other.mode;
    if (volatil != other.volatil) return volatil < other.volatil;
    if (in_struct != other.in_struct) return in_struct < other.in_struct;
    return unchanging < other.unchanging;
  }

  template <typename H>
  friend H AbslHashValue(H h, const RegWebSignature& s) {
    return H::combine(std::move(h), s.hard_regno, static_cast<int>(s.mode), s.volatil, s.in_struct,
                      s.unchanging);
  }
};

// Mirrors `stor-layout.c:893-925` (`UNION_TYPE` scalar integer `TYPE_MODE`),
// `config/mips/mips.h:1255-1258`, `config/mips/mips.c:3445-3446`,
// `reload.c:1010-1026` (`push_reload`), `reload1.c:2309-2326, 5704-5707`
// (`alter_reg` / `emit_reload_insns`), and `final.c:2095-2107`
// (`alter_subreg`): a same-size integer GPR-allocated pseudo (`SImode`/`DImode`)
// accessed as `(subreg:SF (reg[/v]:SI p) 0)` or `(subreg:DF (reg[/v]:DI p) 0)`
// collapses to unflagged `(reg:SF/DF hr)` while integer accesses and `REG_DEAD`
// notes remain `(reg[/v]:SI/DI hr)`.
bool IsSameSizeGprIntFloatPunPair(const RegWebSignature& a, const RegWebSignature& b, bool gp64) {
  if (a.hard_regno != b.hard_regno || a.in_struct != b.in_struct || a.unchanging != b.unchanging) {
    return false;
  }
  if (!((a.hard_regno >= 2 && a.hard_regno <= 25) || a.hard_regno == kFramePointerRegno)) {
    return false;
  }
  if (a.mode == RtlMachineMode::kSI && b.mode == RtlMachineMode::kSF && !b.volatil) {
    return true;
  }
  if (a.mode == RtlMachineMode::kSF && b.mode == RtlMachineMode::kSI && !a.volatil) {
    return true;
  }
  if (gp64 || (a.hard_regno & 1) == 0) {
    if (a.mode == RtlMachineMode::kDI && b.mode == RtlMachineMode::kDF && !b.volatil) {
      return true;
    }
    if (a.mode == RtlMachineMode::kDF && b.mode == RtlMachineMode::kDI && !a.volatil) {
      return true;
    }
  }
  return false;
}

struct RegOccurrence {
  RegWebSignature sig;
  int word_span = 1;
  int ref_weight = 0;
  int set_count = 0;
  int linear_suid = -1;
  int block_idx = -1;
  int insn_idx = -1;
  bool is_clobber_only = false;
  bool is_clobber_dest = false;
  bool is_top_level_use = false;
};

struct PendingO0BackEdgeUse {
  int occ_id = -1;
  int def_tok = -1;
  int word = -1;
  bool has_fwd_same_sig = false;
  bool has_uninit_entry = false;
};

// Mirrors `stupid.c:142-148`: computes per-block leading label and trailing
// jump/barrier/addr_vec SUID offsets in physical RPO layout order.
void ComputeO0BlockSuidOffsets(const RtlControlFlowGraph& cfg,
                               const std::vector<std::vector<RtlPatternAndNotes>>& parsed_blocks,
                               std::vector<bool>* block_needs_label,
                               std::vector<int>* trailing_suids) {
  const size_t nblocks = parsed_blocks.size();
  block_needs_label->assign(nblocks, false);
  trailing_suids->assign(nblocks, 0);
  for (size_t b = 0; b < nblocks; ++b) {
    const RtlBasicBlock& blk = cfg.rpo_blocks[b];
    if (blk.has_label) (*block_needs_label)[b] = true;
    for (size_t succ : blk.addr_vec_targets) {
      if (succ < nblocks) (*block_needs_label)[succ] = true;
    }
    bool any_jump = false, uncond = false, has_label_ref = false;
    if (!parsed_blocks[b].empty()) {
      const RtlExpr* top = &parsed_blocks[b].back().pattern;
      if (top->op == RtlOp::kSequence && !top->children.empty() &&
          !top->children[0].children.empty()) {
        top = &top->children[0].children[0];
      }
      if (top->op == RtlOp::kParallel && !top->children.empty()) top = &top->children[0];
      if (top->op == RtlOp::kReturn) {
        any_jump = uncond = true;
      } else if (top->op == RtlOp::kSet && top->children.size() == 2 &&
                 top->children[0].op == RtlOp::kPc) {
        any_jump = true;
        uncond = (top->children[1].op != RtlOp::kIfThenElse);
        top->Visit([&](const RtlExpr& n) { has_label_ref |= (n.op == RtlOp::kLabelRef); });
      }
    }
    if (has_label_ref && blk.addr_vec_targets.empty() && !blk.successors.empty()) {
      const size_t target_b = (blk.successors.size() >= 2 && blk.successors[0] == b + 1)
                                  ? blk.successors[1]
                                  : blk.successors[0];
      if (target_b < nblocks) (*block_needs_label)[target_b] = true;
    }
    for (size_t succ : blk.successors) {
      if (succ < nblocks && (succ != b + 1 || uncond)) (*block_needs_label)[succ] = true;
    }
    int extra = 0;
    if (!uncond && !any_jump && blk.successors.size() == 1 && blk.successors[0] != b + 1 &&
        blk.successors[0] < nblocks) {
      ++extra;
      uncond = true;
    }
    if (uncond || blk.has_trailing_barrier) ++extra;
    if (!blk.addr_vec_targets.empty()) extra += 3;
    (*trailing_suids)[b] = extra;
  }
}

struct WebComponentStats {
  RegWebSignature sig;
  int pseudo_regno = -1;
  int n_refs = 0;
  int n_sets = 0;
  bool has_non_clobber_ref = false;
};

struct StackSlotStats {
  RtlMachineMode mode = RtlMachineMode::kNone;
  bool unchanging = false;
  bool has_entry_arg_store = false;
  int n_refs = 0;
  int n_sets = 0;
  bool valid = true;
};

class WebUnionFind {
 public:
  explicit WebUnionFind(size_t n) : parent_(n), rank_(n, 0) {
    for (size_t i = 0; i < n; ++i) {
      parent_[i] = static_cast<int>(i);
    }
  }

  int Find(int x) {
    int root = x;
    while (parent_[root] != root) {
      root = parent_[root];
    }
    while (parent_[x] != root) {
      const int next = parent_[x];
      parent_[x] = root;
      x = next;
    }
    return root;
  }

  void Union(int a, int b) {
    int ra = Find(a);
    int rb = Find(b);
    if (ra == rb) {
      return;
    }
    if (rank_[ra] < rank_[rb]) {
      std::swap(ra, rb);
    }
    parent_[rb] = ra;
    if (rank_[ra] == rank_[rb]) {
      ++rank_[ra];
    }
  }

 private:
  std::vector<int> parent_;
  std::vector<uint8_t> rank_;
};

// Returns true if `regno` is an allocatable MIPS GPR (`$2..$25`, plus `$30/s8`
// when `!fp_is_fixed`) or FPR (`$32..$63`). Fixed/reserved registers (`$0`,
// `$1/at`, `$26..$29`, `$30/$fp` when `fp_is_fixed`, `$31/ra`), MD accumulators
// (`64..66`), and `$fcr31` (`67`) are never lifted to pseudos.
bool IsAllocatableHardReg(int regno, bool fp_is_fixed) {
  return (regno >= 2 && regno <= 25) || (!fp_is_fixed && regno == kFramePointerRegno) ||
         (regno >= 32 && regno <= 63);
}

// Returns true if `regno` is a MIPS hardware incoming argument register
// (`$4..$7` / `a0..a3` or `$44..$47` / `$f12..$f15`).
bool IsIncomingArgumentHardReg(int regno) {
  return (regno >= 4 && regno <= 7) || (regno >= 44 && regno <= 47);
}

// Returns true if `regno` is a MIPS hardware scalar/pair function return value
// register (`$2..$3` / `v0..v1` or `$32..$35` / `$f0..$f3`).
bool IsFunctionReturnHardReg(int regno) {
  return (regno == 2 || regno == 3) || (regno >= 32 && regno <= 35);
}

// Mirrors `CALL_USED_REGISTERS` in `config/mips/mips.h:1203-1210`.
bool IsCallUsedHardReg(int regno) {
  if (regno < 0 || regno >= kFirstPseudoRegister) {
    return false;
  }
  if (regno <= 15) return true;
  if (regno >= 24 && regno <= 29) return true;
  if (regno == 31) return true;
  if (regno >= 32 && regno <= 51) return true;
  if (regno >= 64 && regno <= 67) return true;
  return false;
}

bool IsAllocatableMode(RtlMachineMode mode) {
  return mode != RtlMachineMode::kNone && mode != RtlMachineMode::kCC &&
         mode != RtlMachineMode::kBLK && mode != RtlMachineMode::kUnknown;
}

// Returns true if `reg` is an allocatable hard-register node whose full
// multi-word span lies in `IsAllocatableHardReg(..., fp_is_fixed)`. Hardware
// return registers (`/i`) and frame-related/pointer-flagged registers (`/f`)
// are never lifted.
bool IsCandidateHardRegNode(const RtlExpr& reg, bool gp64, bool fp64, bool fp_is_fixed) {
  if (reg.op != RtlOp::kReg || reg.flags.integrated || reg.flags.frame_related ||
      !IsAllocatableMode(reg.mode)) {
    return false;
  }
  const int regno = reg.RegNo();
  if (!IsAllocatableHardReg(regno, fp_is_fixed)) {
    return false;
  }
  const int span = std::max(1, MipsHardRegNregs(regno, reg.mode, gp64, fp64));
  for (int k = 0; k < span; ++k) {
    if (!IsAllocatableHardReg(regno + k, fp_is_fixed)) {
      return false;
    }
  }
  return true;
}

// Returns true if `reg` is a non-fixed hard-register node eligible as a
// standalone dead `(clobber (reg:M hr))` carrying `(REG_UNUSED (reg:M hr))`.
// Mirrors `config/mips/mips.h:1186-1193` (`FIXED_REGISTERS`), `flow.c:2035-2049`
// (`regs_ever_live`), and `reload1.c:486, 3651-3661` (`regs_explicitly_used` /
// `bad_spill_regs`): leaving a dead pseudo's `MD_REGS` (`64`/`65`/`66`)
// standalone clobber as an explicit hard reg poisons `bad_spill_regs` and can
// cause `spill_failure` on `umulsidi3_internal`/`mulsidi3_internal`.
bool IsStandaloneDeadClobberHardRegNode(const RtlExpr& reg, bool gp64, bool fp64,
                                        bool fp_is_fixed) {
  if (reg.op != RtlOp::kReg || reg.flags.integrated || reg.flags.frame_related ||
      !IsAllocatableMode(reg.mode)) {
    return false;
  }
  const int regno = reg.RegNo();
  const auto is_non_fixed_word = [&](int w) {
    return IsAllocatableHardReg(w, fp_is_fixed) || w == kHiRegnum || w == kLoRegnum ||
           (gp64 && w == kHiloRegnum);
  };
  if (!is_non_fixed_word(regno)) {
    return false;
  }
  const int span = std::max(1, MipsHardRegNregs(regno, reg.mode, gp64, fp64));
  for (int k = 0; k < span; ++k) {
    if (!is_non_fixed_word(regno + k)) {
      return false;
    }
  }
  return true;
}

bool IsStandaloneDeadHardClobberInsn(const RtlPatternAndNotes& pn, bool gp64, bool fp64,
                                     bool fp_is_fixed) {
  if (pn.pattern.op != RtlOp::kClobber || pn.pattern.children.size() != 1) {
    return false;
  }
  const RtlExpr& target = pn.pattern.children[0];
  if (!IsStandaloneDeadClobberHardRegNode(target, gp64, fp64, fp_is_fixed)) {
    return false;
  }
  for (const RtlRegNote& n : pn.reg_notes) {
    if (n.list_op == RtlOp::kExprList && n.kind == RtlMachineMode::kRegUnused &&
        n.datum.IsHardReg() && n.datum.RegNo() == target.RegNo() && n.datum.mode == target.mode) {
      return true;
    }
  }
  return false;
}

RegWebSignature MakeRegWebSignature(const RtlExpr& reg) {
  return RegWebSignature{
      .hard_regno = reg.RegNo(),
      .mode = reg.mode,
      .volatil = reg.flags.volatil,
      .in_struct = reg.flags.in_struct,
      .unchanging = reg.flags.unchanging,
  };
}

int GetStackSpillModeSizeBytes(RtlMachineMode mode) {
  switch (mode) {
    case RtlMachineMode::kQI:
      return 1;
    case RtlMachineMode::kHI:
      return 2;
    case RtlMachineMode::kSI:
    case RtlMachineMode::kSF:
      return 4;
    case RtlMachineMode::kDI:
    case RtlMachineMode::kDF:
      return 8;
    default:
      return 0;
  }
}

bool HasNegativeRegNo(const RtlExpr& expr) {
  if (expr.op == RtlOp::kReg && expr.RegNo() < 0) {
    return true;
  }
  for (const RtlExpr& child : expr.children) {
    if (HasNegativeRegNo(child)) {
      return true;
    }
  }
  return false;
}

bool ValidateExprStructure(const RtlExpr& expr, size_t num_blocks) {
  if (expr.op == RtlOp::kUnknown || HasNegativeRegNo(expr)) {
    return false;
  }
  if (expr.op == RtlOp::kSequence) {
    if (expr.children.size() < 2) {
      return false;
    }
    for (const RtlExpr& child : expr.children) {
      auto sub = RtlPatternAndNotes::FromSequenceSubInsn(child);
      if (!sub.ok()) {
        return false;
      }
      if (!ValidateExprStructure(sub->pattern, num_blocks)) {
        return false;
      }
      for (const RtlRegNote& note : sub->reg_notes) {
        if (note.kind == RtlMachineMode::kUnknown ||
            (note.list_op == RtlOp::kExprList && !ValidateExprStructure(note.datum, num_blocks))) {
          return false;
        }
      }
    }
  }
  if (expr.op == RtlOp::kAddrVec || expr.op == RtlOp::kAddrDiffVec) {
    if (expr.children.empty()) {
      return false;
    }
    for (const RtlExpr& child : expr.children) {
      if (child.op == RtlOp::kLabelRef) {
        if (child.str_val.size() < 2 || child.str_val[0] != 'L') {
          return false;
        }
        int lbl_id = -1;
        std::string_view digits(child.str_val.data() + 1, child.str_val.size() - 1);
        if (!absl::SimpleAtoi(digits, &lbl_id) || lbl_id < 0 ||
            static_cast<size_t>(lbl_id) >= num_blocks) {
          return false;
        }
      }
    }
  }
  for (const RtlExpr& child : expr.children) {
    if (!ValidateExprStructure(child, num_blocks)) {
      return false;
    }
  }
  return true;
}

void RecordMaxRegNo(const RtlExpr& expr, int* max_regno) {
  if (expr.op == RtlOp::kReg) {
    *max_regno = std::max(*max_regno, expr.RegNo());
  }
  for (const RtlExpr& child : expr.children) {
    RecordMaxRegNo(child, max_regno);
  }
}

void InvalidateSlotRange(int64_t start_byte, int64_t end_byte, int frame_size_bytes,
                         absl::flat_hash_set<int>* invalidated_slots) {
  if (frame_size_bytes <= 0 || end_byte <= 0 || start_byte >= frame_size_bytes ||
      start_byte >= end_byte) {
    return;
  }
  const int64_t clamped_start = std::max<int64_t>(0, start_byte);
  const int64_t clamped_end = std::min<int64_t>(frame_size_bytes, end_byte);
  const int first_slot =
      static_cast<int>((clamped_start / kStackSlotAlignmentBytes) * kStackSlotAlignmentBytes);
  const int last_slot =
      static_cast<int>(((clamped_end - 1) / kStackSlotAlignmentBytes) * kStackSlotAlignmentBytes);
  for (int s = first_slot; s <= last_slot; s += kStackSlotAlignmentBytes) {
    invalidated_slots->insert(s);
  }
}

std::optional<int64_t> ExtractBaseRelativeConstOffset(const RtlExpr& addr, int base_regno) {
  if (addr.flags.Any() || (addr.mode != RtlMachineMode::kSi && addr.mode != RtlMachineMode::kDi)) {
    return std::nullopt;
  }
  if (addr.op == RtlOp::kPlus && (addr.children.size() != 2 || addr.children[0].flags.Any() ||
                                  (addr.children[0].mode != RtlMachineMode::kSi &&
                                   addr.children[0].mode != RtlMachineMode::kDi))) {
    return std::nullopt;
  }
  return ExtractStackBaseOffset(addr, base_regno);
}

std::optional<int64_t> ExtractFpRelativeOffset(const RtlExpr& addr) {
  if (addr.flags.Any()) {
    return std::nullopt;
  }
  return ExtractMipsStackSlotOffset(addr, /*frame_pointer_needed=*/true,
                                    std::numeric_limits<int64_t>::min());
}

void AnalyzeFpStackSlots(const RtlExpr& expr, bool in_set_dest, bool in_note, int ref_weight,
                         int frame_size_bytes, int outgoing_args_size,
                         absl::flat_hash_map<int, StackSlotStats>* slots,
                         absl::flat_hash_set<int>* invalidated_slots) {
  if (expr.op == RtlOp::kSequence) {
    for (const RtlExpr& sub : expr.children) {
      if (!sub.children.empty()) {
        AnalyzeFpStackSlots(sub.children[0], /*in_set_dest=*/false, in_note, ref_weight,
                            frame_size_bytes, outgoing_args_size, slots, invalidated_slots);
      }
      for (size_t idx = 1; idx < sub.children.size(); ++idx) {
        AnalyzeFpStackSlots(sub.children[idx], /*in_set_dest=*/false, /*in_note=*/true, ref_weight,
                            frame_size_bytes, outgoing_args_size, slots, invalidated_slots);
      }
    }
    return;
  }

  if (expr.op == RtlOp::kSet && expr.children.size() == 2) {
    AnalyzeFpStackSlots(expr.children[0], /*in_set_dest=*/true, in_note, ref_weight,
                        frame_size_bytes, outgoing_args_size, slots, invalidated_slots);
    AnalyzeFpStackSlots(expr.children[1], /*in_set_dest=*/false, in_note, ref_weight,
                        frame_size_bytes, outgoing_args_size, slots, invalidated_slots);
    return;
  }

  if (expr.op == RtlOp::kMem && expr.children.size() == 1) {
    const std::optional<int64_t> fp_off = ExtractFpRelativeOffset(expr.children[0]);
    if (fp_off.has_value()) {
      const int64_t rel_off = *fp_off - outgoing_args_size;
      if (expr.mode == RtlMachineMode::kBLK) {
        if (rel_off < frame_size_bytes) {
          const int64_t start_slot =
              (rel_off <= 0) ? 0
                             : ((rel_off / kStackSlotAlignmentBytes) * kStackSlotAlignmentBytes);
          InvalidateSlotRange(start_slot, frame_size_bytes, frame_size_bytes, invalidated_slots);
        }
        return;
      }
      const int mode_size = GetStackSpillModeSizeBytes(expr.mode);
      if (mode_size <= 0) {
        if (rel_off < frame_size_bytes) {
          const int64_t start_slot =
              (rel_off <= 0) ? 0
                             : ((rel_off / kStackSlotAlignmentBytes) * kStackSlotAlignmentBytes);
          InvalidateSlotRange(start_slot, frame_size_bytes, frame_size_bytes, invalidated_slots);
        }
        return;
      }
      if (rel_off < frame_size_bytes && rel_off + mode_size > 0) {
        const int slot_base =
            (rel_off >= 0)
                ? static_cast<int>((rel_off / kStackSlotAlignmentBytes) * kStackSlotAlignmentBytes)
                : -1;
        const int expected_rel_off = slot_base + (kStackSlotAlignmentBytes - mode_size);
        if (rel_off < 0 || rel_off + mode_size > frame_size_bytes || rel_off != expected_rel_off ||
            expr.flags.volatil || expr.flags.in_struct || expr.flags.integrated ||
            expr.flags.frame_related) {
          InvalidateSlotRange(rel_off, rel_off + mode_size, frame_size_bytes, invalidated_slots);
        } else {
          auto it = slots->find(slot_base);
          if (it == slots->end()) {
            StackSlotStats st;
            st.mode = expr.mode;
            st.unchanging = expr.flags.unchanging;
            st.n_refs = in_note ? 0 : ref_weight;
            st.n_sets = (!in_note && in_set_dest) ? 1 : 0;
            slots->emplace(slot_base, st);
          } else {
            if (it->second.mode != expr.mode || it->second.unchanging != expr.flags.unchanging) {
              it->second.valid = false;
              invalidated_slots->insert(slot_base);
            } else if (!in_note) {
              it->second.n_refs += ref_weight;
              if (in_set_dest) {
                it->second.n_sets += 1;
              }
            }
          }
        }
      }
      return;
    }
  }

  // Any `$fp + const_int` outside a `(mem ...)` address indicates an
  // address-taken C stack local/aggregate and invalidates all 8-byte slots from
  // its base upward through `frame_size_bytes`.
  if (expr.op == RtlOp::kPlus && expr.children.size() == 2) {
    const std::optional<int64_t> fp_off = ExtractFpRelativeOffset(expr);
    if (fp_off.has_value()) {
      const int64_t rel_off = *fp_off - outgoing_args_size;
      if (rel_off < frame_size_bytes) {
        const int64_t start_slot =
            (rel_off <= 0) ? 0 : ((rel_off / kStackSlotAlignmentBytes) * kStackSlotAlignmentBytes);
        InvalidateSlotRange(start_slot, frame_size_bytes, frame_size_bytes, invalidated_slots);
      }
      return;
    }
  }
  // Any bare or dynamically-indexed `$fp` escape (e.g. `(plus $fp reg)` or
  // copying `$fp` to a GPR) invalidates the entire local frame `[0, frame_size_bytes)`.
  if (expr.op == RtlOp::kReg && expr.RegNo() == kFramePointerRegno) {
    InvalidateSlotRange(0, frame_size_bytes, frame_size_bytes, invalidated_slots);
    return;
  }

  for (const RtlExpr& child : expr.children) {
    AnalyzeFpStackSlots(child, /*in_set_dest=*/false, in_note, ref_weight, frame_size_bytes,
                        outgoing_args_size, slots, invalidated_slots);
  }
}

// Mirrors `reload1.c:2363-2401, 3445-3508` (`alter_reg`, `spill_hard_reg`) and
// `config/mips/mips.h` (`SECONDARY_OUTPUT_RELOAD_CLASS(MD_REGS) == GR_REGS`):
// at `-O0` (`global == 0`), a spilled `HI`/`LO` multiply output stores to
// `spill_stack_slot[64/65]` via the 3-insn secondary-reload chain:
//   [i-2]: (parallel [(set (reg:M 64/65) (truncate/mult ...)) (clobber ...)])
//   [i-1]: (set (reg:M tmp_gpr) (reg:M 64/65))
//   [i  ]: (set (mem:M [fp+off]) (reg:M tmp_gpr))
// Invalidate that `$fp` slot here so `AssignUnoptimizedStackSlotPseudos` leaves
// `spill_stack_slot[64/65]` intact for `InvertReload` instead of collapsing
// all independent `HI`/`LO` spills into one unallocated pseudo.
void InvalidateO0MdSecondarySpillFpSlot(const std::vector<RtlPatternAndNotes>& blk, size_t i,
                                        bool gp64, int frame_size_bytes, int outgoing_args_size,
                                        absl::flat_hash_set<int>* invalidated_slots) {
  if (i < 2) {
    return;
  }
  const RtlExpr& st = blk[i].pattern;
  if (st.op != RtlOp::kSet || st.children.size() != 2 || st.children[0].op != RtlOp::kMem ||
      st.children[0].children.size() != 1 || !st.children[1].IsHardReg()) {
    return;
  }
  const RtlMachineMode m = st.children[0].mode;
  if ((m != RtlMachineMode::kSI && !(gp64 && m == RtlMachineMode::kDI)) ||
      st.children[1].mode != m) {
    return;
  }
  const int tmp_hr = st.children[1].RegNo();
  if (tmp_hr < 2 || tmp_hr >= 32) {
    return;
  }
  const std::optional<int64_t> fp_off = ExtractFpRelativeOffset(st.children[0].children[0]);
  if (!fp_off.has_value()) {
    return;
  }
  const RtlExpr& mv = blk[i - 1].pattern;
  if (mv.op != RtlOp::kSet || mv.children.size() != 2 || !mv.children[0].IsHardReg() ||
      mv.children[0].mode != m || mv.children[0].RegNo() != tmp_hr || !mv.children[1].IsHardReg() ||
      mv.children[1].mode != m) {
    return;
  }
  const int md_hr = mv.children[1].RegNo();
  if (md_hr != 64 && md_hr != 65) {
    return;
  }
  const RtlExpr& prod = blk[i - 2].pattern;
  if (prod.op != RtlOp::kParallel || prod.children.size() < 2 || !prod.children[0].IsSet() ||
      prod.children[0].children.size() != 2 || !prod.children[0].children[0].IsHardReg() ||
      prod.children[0].children[0].mode != m || prod.children[0].children[0].RegNo() != md_hr) {
    return;
  }
  const RtlExpr& rhs = prod.children[0].children[1];
  const bool valid_hi =
      (md_hr == 64 && rhs.op == RtlOp::kTruncate && rhs.children.size() == 1 &&
       rhs.children[0].op == RtlOp::kLshiftrt && !rhs.children[0].children.empty() &&
       rhs.children[0].children[0].op == RtlOp::kMult);
  const bool valid_lo = (md_hr == 65 && rhs.op == RtlOp::kMult);
  if (!valid_hi && !valid_lo) {
    return;
  }
  const int64_t rel_off = *fp_off - outgoing_args_size;
  const int mode_size = GetStackSpillModeSizeBytes(m);
  if (mode_size > 0 && rel_off >= 0 && rel_off + mode_size <= frame_size_bytes) {
    InvalidateSlotRange(rel_off, rel_off + mode_size, frame_size_bytes, invalidated_slots);
  }
}

bool ContainsCallOp(const RtlExpr& expr);

void MarkEntryArgFpSlotAndStepB0Writes(const RtlExpr& pat, bool gp64, bool fp64,
                                       int frame_size_bytes, int outgoing_args_size,
                                       std::array<bool, kFirstPseudoRegister>* b0_written,
                                       absl::flat_hash_map<int, StackSlotStats>* slots) {
  if (pat.op == RtlOp::kSet && pat.children.size() == 2 && pat.children[0].op == RtlOp::kMem &&
      pat.children[0].children.size() == 1 && pat.children[1].op == RtlOp::kReg) {
    const int src_hr = pat.children[1].RegNo();
    if (IsIncomingArgumentHardReg(src_hr)) {
      const int span = std::max(1, MipsHardRegNregs(src_hr, pat.children[1].mode, gp64, fp64));
      bool any_written = false;
      for (int w = src_hr; w < std::min(kFirstPseudoRegister, src_hr + span); ++w) {
        if ((*b0_written)[w]) {
          any_written = true;
          break;
        }
      }
      if (!any_written) {
        const std::optional<int64_t> fp_off = ExtractFpRelativeOffset(pat.children[0].children[0]);
        if (fp_off.has_value()) {
          const int64_t rel_off = *fp_off - outgoing_args_size;
          if (rel_off >= 0 && rel_off < frame_size_bytes) {
            const int slot_base =
                static_cast<int>((rel_off / kStackSlotAlignmentBytes) * kStackSlotAlignmentBytes);
            auto it = slots->find(slot_base);
            if (it != slots->end()) {
              it->second.has_entry_arg_store = true;
            }
          }
        }
      }
    }
  }
  auto mark_dest = [&](const RtlExpr& dst) {
    const RtlExpr* d = &dst;
    while ((d->op == RtlOp::kSubreg || d->op == RtlOp::kStrictLowPart ||
            d->op == RtlOp::kZeroExtract || d->op == RtlOp::kSignExtract) &&
           !d->children.empty()) {
      d = &d->children[0];
    }
    if (d->op == RtlOp::kReg && d->RegNo() >= 0 && d->RegNo() < kFirstPseudoRegister) {
      const int hr = d->RegNo();
      const int span = std::max(1, MipsHardRegNregs(hr, d->mode, gp64, fp64));
      for (int w = hr; w < std::min(kFirstPseudoRegister, hr + span); ++w) {
        (*b0_written)[w] = true;
      }
    }
  };
  if (ContainsCallOp(pat)) {
    for (int hr : {2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15, 24, 25, 31, 32, 33,
                   34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51}) {
      (*b0_written)[hr] = true;
    }
  }
  pat.Visit([&](const RtlExpr& n) {
    if (n.op == RtlOp::kSet && n.children.size() == 2) {
      mark_dest(n.children[0]);
    } else if (n.op == RtlOp::kClobber && !n.children.empty()) {
      mark_dest(n.children[0]);
    }
  });
}

bool ContainsCallOp(const RtlExpr& expr) {
  if (expr.op == RtlOp::kCall) {
    return true;
  }
  for (const RtlExpr& child : expr.children) {
    if (ContainsCallOp(child)) {
      return true;
    }
  }
  return false;
}

void InsertSortedUniqueToken(int tok, WordReachList* dst) {
  auto it = std::lower_bound(dst->begin(), dst->end(), tok);
  if (it == dst->end() || *it != tok) {
    dst->insert(it, tok);
  }
}

bool MergeWordReachList(const WordReachList& src, WordReachList* dst) {
  bool changed = false;
  for (int tok : src) {
    auto it = std::lower_bound(dst->begin(), dst->end(), tok);
    if (it == dst->end() || *it != tok) {
      dst->insert(it, tok);
      changed = true;
    }
  }
  return changed;
}

bool MergeReachState(const ReachState& src, ReachState* dst) {
  bool changed = false;
  for (int w = 0; w < kFirstPseudoRegister; ++w) {
    if (MergeWordReachList(src.defs[w], &dst->defs[w])) {
      changed = true;
    }
    if (MergeWordReachList(src.partial_overwriters[w], &dst->partial_overwriters[w])) {
      changed = true;
    }
  }
  return changed;
}

void RecordPartialMultiWordOverwrite(int write_start, int write_span, int overwriter_tok,
                                     const std::vector<RegOccurrence>& occs, ReachState* state) {
  const int w_begin = std::max(0, write_start);
  const int w_end = std::min(kFirstPseudoRegister, write_start + std::max(1, write_span));
  absl::InlinedVector<int, 4> overwritten_toks;
  for (int w = w_begin; w < w_end; ++w) {
    for (int tok : state->defs[w]) {
      if (tok >= 0 && !occs[tok].is_clobber_only && tok != overwriter_tok) {
        InsertSortedUniqueToken(tok, &overwritten_toks);
      }
    }
  }
  if (overwritten_toks.empty()) {
    return;
  }
  for (int tok : overwritten_toks) {
    const int tok_start = occs[tok].sig.hard_regno;
    const int tok_end = std::min(kFirstPseudoRegister, tok_start + occs[tok].word_span);
    for (int other_w = std::max(0, tok_start); other_w < tok_end; ++other_w) {
      if (other_w >= w_begin && other_w < w_end) {
        continue;
      }
      if (std::binary_search(state->defs[other_w].begin(), state->defs[other_w].end(), tok)) {
        InsertSortedUniqueToken(overwriter_tok, &state->partial_overwriters[other_w]);
      }
    }
  }
}

void SetWordRangeSingleToken(ReachState* state, int start_word, int span, int token) {
  const int end_word = std::min(kFirstPseudoRegister, start_word + std::max(1, span));
  for (int w = std::max(0, start_word); w < end_word; ++w) {
    state->defs[w].clear();
    state->defs[w].push_back(token);
    state->partial_overwriters[w].clear();
  }
}

void ClearWordRange(ReachState* state, int start_word, int span) {
  const int end_word = std::min(kFirstPseudoRegister, start_word + std::max(1, span));
  for (int w = std::max(0, start_word); w < end_word; ++w) {
    state->defs[w].clear();
    state->partial_overwriters[w].clear();
  }
}

// Registers all candidate `(reg ...)` AST occurrences inside a non-`SEQUENCE`
// body pattern `expr` in deterministic pre-order.
void RegisterPatternOccurrences(const RtlExpr& expr, bool in_set_dest, bool in_clobber,
                                int ref_weight, bool gp64, bool fp64, bool fp_is_fixed,
                                bool lift_di_clobber, std::vector<RegOccurrence>* occs,
                                absl::flat_hash_map<const RtlExpr*, int>* expr_to_occ) {
  if (expr.op == RtlOp::kNote || expr.op == RtlOp::kCodeLabel || expr.op == RtlOp::kBarrier ||
      expr.op == RtlOp::kAddrVec || expr.op == RtlOp::kAddrDiffVec || expr.op == RtlOp::kReturn) {
    return;
  }

  if (IsCandidateHardRegNode(expr, gp64, fp64, fp_is_fixed)) {
    const int occ_id = static_cast<int>(occs->size());
    const int span = std::max(1, MipsHardRegNregs(expr.RegNo(), expr.mode, gp64, fp64));
    occs->push_back(RegOccurrence{
        .sig = MakeRegWebSignature(expr),
        .word_span = span,
        .ref_weight = in_clobber ? 0 : ref_weight,
        .set_count = (!in_clobber && in_set_dest) ? 1 : 0,
        .is_clobber_only = in_clobber,
        .is_clobber_dest = in_clobber,
    });
    expr_to_occ->emplace(&expr, occ_id);
    return;
  }

  if (expr.op == RtlOp::kSet && expr.children.size() == 2) {
    RegisterPatternOccurrences(expr.children[0], /*in_set_dest=*/true, /*in_clobber=*/false,
                               ref_weight, gp64, fp64, fp_is_fixed, lift_di_clobber, occs,
                               expr_to_occ);
    RegisterPatternOccurrences(expr.children[1], /*in_set_dest=*/false, /*in_clobber=*/false,
                               ref_weight, gp64, fp64, fp_is_fixed, lift_di_clobber, occs,
                               expr_to_occ);
    return;
  }

  if (expr.op == RtlOp::kClobber && !expr.children.empty()) {
    RegisterPatternOccurrences(expr.children[0], /*in_set_dest=*/true, /*in_clobber=*/true,
                               ref_weight, gp64, fp64, fp_is_fixed, lift_di_clobber, occs,
                               expr_to_occ);
    return;
  }

  // On 32-bit GPR MIPS (`!TARGET_64BIT`), `mips.md` `DI`-mode arithmetic and
  // shift expanders (`adddi3`, `subdi3`, `negdi2`, `ashldi3`, `ashrdi3`,
  // `lshrdi3`) allocate their `SImode` carry/temp clobber via
  // `(clobber (match_operand:SI 3 "register_operand" "=d"))` (`gen_reg_rtx`)
  // rather than `match_scratch`. Register any non-fixed `SImode` GPR clobber on
  // these patterns as a single-def occurrence so `InvertAlterReg` lifts it to a
  // pseudo.
  if (lift_di_clobber && !gp64 && !in_clobber && expr.op == RtlOp::kParallel &&
      expr.children.size() == 2 && expr.children[0].op == RtlOp::kSet &&
      expr.children[0].children.size() == 2 &&
      expr.children[0].children[0].mode == RtlMachineMode::kDI &&
      expr.children[0].children[1].mode == RtlMachineMode::kDI &&
      (expr.children[0].children[1].op == RtlOp::kPlus ||
       expr.children[0].children[1].op == RtlOp::kMinus ||
       expr.children[0].children[1].op == RtlOp::kNeg ||
       expr.children[0].children[1].op == RtlOp::kAshift ||
       expr.children[0].children[1].op == RtlOp::kAshiftrt ||
       expr.children[0].children[1].op == RtlOp::kLshiftrt) &&
      expr.children[1].op == RtlOp::kClobber && expr.children[1].children.size() == 1 &&
      expr.children[1].children[0].op == RtlOp::kReg &&
      expr.children[1].children[0].mode == RtlMachineMode::kSI &&
      expr.children[1].children[0].RegNo() >= 2 && expr.children[1].children[0].RegNo() < 32) {
    RegisterPatternOccurrences(expr.children[0], /*in_set_dest=*/false, /*in_clobber=*/false,
                               ref_weight, gp64, fp64, fp_is_fixed, lift_di_clobber, occs,
                               expr_to_occ);
    const size_t clob_begin = occs->size();
    RegisterPatternOccurrences(expr.children[1].children[0], /*in_set_dest=*/true,
                               /*in_clobber=*/false, ref_weight, gp64, fp64, fp_is_fixed,
                               lift_di_clobber, occs, expr_to_occ);
    for (size_t k = clob_begin; k < occs->size(); ++k) {
      (*occs)[k].is_clobber_dest = true;
    }
    return;
  }

  if (expr.op == RtlOp::kMem) {
    for (const RtlExpr& child : expr.children) {
      RegisterPatternOccurrences(child, /*in_set_dest=*/false, /*in_clobber=*/false, ref_weight,
                                 gp64, fp64, fp_is_fixed, lift_di_clobber, occs, expr_to_occ);
    }
    return;
  }

  const bool pass_dest =
      in_set_dest && (expr.op == RtlOp::kSubreg || expr.op == RtlOp::kStrictLowPart ||
                      expr.op == RtlOp::kZeroExtract || expr.op == RtlOp::kSignExtract);
  for (size_t i = 0; i < expr.children.size(); ++i) {
    const bool child_dest = pass_dest && (i == 0);
    RegisterPatternOccurrences(expr.children[i], child_dest, in_clobber, ref_weight, gp64, fp64,
                               fp_is_fixed, lift_di_clobber, occs, expr_to_occ);
  }
}

struct WebCollector {
  const std::vector<RegOccurrence>* occs = nullptr;
  const absl::flat_hash_map<const RtlExpr*, int>* expr_to_occ = nullptr;
  WebUnionFind* uf = nullptr;
  std::vector<bool>* pinned_seed = nullptr;
  std::vector<absl::InlinedVector<int, 4>>* pin_adj = nullptr;
  absl::flat_hash_map<RegWebSignature, int>* uninit_anchors = nullptr;
  absl::flat_hash_map<RegWebSignature, int>* latest_set_occ_by_sig = nullptr;
  absl::btree_map<RegWebSignature, int>* o0_scope_start_occ_by_sig = nullptr;
  std::vector<bool>* stored_to_spill_slot = nullptr;
  const std::vector<bool>* pun_output_reload_def = nullptr;
  std::vector<int>* pun_output_reload_int_anchor = nullptr;
  std::vector<bool>* pun_output_reload_ambiguous = nullptr;
  const absl::flat_hash_set<int64_t>* reload_spill_offsets = nullptr;
  std::vector<PendingO0BackEdgeUse>* pending_o0_back_edge_uses = nullptr;
  int spill_base_regno = 29;
  bool allow_unreachable_use_unify = false;
  bool is_optimized = false;
  bool has_liveness_notes = false;
  bool gp64 = false;

  void AddPinEdge(int a, int b) {
    if (a == b) {
      return;
    }
    auto& adj_a = (*pin_adj)[a];
    if (std::find(adj_a.begin(), adj_a.end(), b) == adj_a.end()) {
      adj_a.push_back(b);
    }
    auto& adj_b = (*pin_adj)[b];
    if (std::find(adj_b.begin(), adj_b.end(), a) == adj_b.end()) {
      adj_b.push_back(a);
    }
  }

  void RecordReadOccurrence(int occ_id, int start_word, int span, const ReachState& reach,
                            std::vector<int>* insn_read_occs) {
    if (insn_read_occs != nullptr) {
      insn_read_occs->push_back(occ_id);
    }
    const RegWebSignature& u_sig = (*occs)[occ_id].sig;
    const int u_suid = (*occs)[occ_id].linear_suid;
    const int end_word = std::min(kFirstPseudoRegister, start_word + std::max(1, span));
    for (int w = std::max(0, start_word); w < end_word; ++w) {
      bool has_fwd_same_sig_o0 = false;
      bool has_uninit_entry_o0 = false;
      if (pending_o0_back_edge_uses != nullptr && u_suid >= 0) {
        for (int tok : reach.defs[w]) {
          if (tok == kUninitEntryToken) {
            has_uninit_entry_o0 = true;
          } else if (tok >= 0 && (*occs)[tok].linear_suid >= 0 &&
                     (*occs)[tok].linear_suid < u_suid && (*occs)[tok].sig == u_sig) {
            has_fwd_same_sig_o0 = true;
          }
        }
      }
      if (!reach.partial_overwriters[w].empty()) {
        bool only_o0_back_edge_pw = has_fwd_same_sig_o0;
        if (only_o0_back_edge_pw) {
          for (int pw_tok : reach.partial_overwriters[w]) {
            if (pw_tok < 0 || (*occs)[pw_tok].linear_suid <= u_suid) {
              only_o0_back_edge_pw = false;
              break;
            }
          }
        }
        if (!only_o0_back_edge_pw) {
          bool all_same_sig = true;
          for (int tok : reach.defs[w]) {
            if (tok == kPinnedAbiToken ||
                (tok >= 0 && (*occs)[tok].sig != u_sig &&
                 !(has_fwd_same_sig_o0 && (*occs)[tok].linear_suid > u_suid))) {
              all_same_sig = false;
            }
          }
          for (int pw_tok : reach.partial_overwriters[w]) {
            if (pw_tok < 0 || (*occs)[pw_tok].sig != u_sig) {
              all_same_sig = false;
            }
          }
          if (all_same_sig) {
            for (int pw_tok : reach.partial_overwriters[w]) {
              AddPinEdge(pw_tok, occ_id);
              uf->Union(pw_tok, occ_id);
            }
          } else {
            (*pinned_seed)[occ_id] = true;
            for (int tok : reach.defs[w]) {
              if (tok >= 0 && !(has_fwd_same_sig_o0 && (*occs)[tok].linear_suid > u_suid)) {
                (*pinned_seed)[tok] = true;
              }
            }
            for (int pw_tok : reach.partial_overwriters[w]) {
              if (pw_tok >= 0) {
                (*pinned_seed)[pw_tok] = true;
              }
            }
          }
        }
      }
      if (reach.defs[w].empty()) {
        if (allow_unreachable_use_unify) {
          bool unified = false;
          if (latest_set_occ_by_sig != nullptr) {
            if (auto set_it = latest_set_occ_by_sig->find(u_sig);
                set_it != latest_set_occ_by_sig->end()) {
              AddPinEdge(set_it->second, occ_id);
              uf->Union(set_it->second, occ_id);
              unified = true;
            }
          }
          if (o0_scope_start_occ_by_sig != nullptr) {
            if (auto start_it = o0_scope_start_occ_by_sig->find(u_sig);
                start_it != o0_scope_start_occ_by_sig->end()) {
              AddPinEdge(start_it->second, occ_id);
              uf->Union(start_it->second, occ_id);
              unified = true;
            }
          }
          if (unified) {
            continue;
          }
        }
        // Reading a hard-register word with zero reaching definitions (e.g. a
        // post-reload `define_split` reading a `PARALLEL` `match_scratch`
        // `CLOBBER` register, or reading a call-clobbered register after a call)
        // must stay pinned on the physical hard register.
        (*pinned_seed)[occ_id] = true;
        continue;
      }
      bool has_same_sig_def = false;
      if (is_optimized && (*occs)[occ_id].is_top_level_use) {
        for (int tok : reach.defs[w]) {
          if (tok >= 0 && (*occs)[tok].sig == u_sig) {
            has_same_sig_def = true;
            break;
          }
        }
      }
      for (int tok : reach.defs[w]) {
        if (tok == kPinnedAbiToken) {
          if (has_same_sig_def) {
            auto [it, inserted] = uninit_anchors->try_emplace(u_sig, occ_id);
            if (!inserted) {
              uf->Union(it->second, occ_id);
            }
          } else {
            (*pinned_seed)[occ_id] = true;
          }
        } else if (tok == kUninitEntryToken) {
          auto [it, inserted] = uninit_anchors->try_emplace(u_sig, occ_id);
          if (!inserted) {
            uf->Union(it->second, occ_id);
          }
        } else if (tok >= 0) {
          if (pending_o0_back_edge_uses != nullptr && u_suid >= 0 &&
              (*occs)[tok].linear_suid > u_suid) {
            pending_o0_back_edge_uses->push_back(PendingO0BackEdgeUse{
                .occ_id = occ_id,
                .def_tok = tok,
                .word = w,
                .has_fwd_same_sig = has_fwd_same_sig_o0,
                .has_uninit_entry = has_uninit_entry_o0,
            });
            continue;
          }
          if ((*occs)[tok].sig == u_sig) {
            AddPinEdge(tok, occ_id);
            uf->Union(tok, occ_id);
          } else if (is_optimized && pun_output_reload_def != nullptr &&
                     (*pun_output_reload_def)[tok] &&
                     IsSameSizeGprIntFloatPunPair((*occs)[tok].sig, u_sig, gp64)) {
            // Mirrors `reload.c:1013-1025` (`push_reload`) +
            // `reload1.c:2309-2326` (`alter_reg`): pin `tok` ONLY when this
            // proven FP ALU `mfc1`/`dmfc1` output reload actually reaches a
            // same-size integer read `(reg[/v]:SI|DI gpr)` (leaving pure-float
            // GPR-allocated pseudos unpinned), while allowing all reaching
            // same-signature integer reads to lift into one unpinned integer
            // pseudo web for `InvertReload` to reconstruct as
            // `(subreg:SF|DF (reg:SI|DI p) 0)`.
            (*pinned_seed)[tok] = true;
            if ((*pun_output_reload_ambiguous)[tok]) {
              (*pinned_seed)[occ_id] = true;
            } else {
              const int prev_anchor = (*pun_output_reload_int_anchor)[tok];
              if (prev_anchor < 0) {
                (*pun_output_reload_int_anchor)[tok] = occ_id;
              } else if ((*occs)[prev_anchor].sig == u_sig) {
                AddPinEdge(prev_anchor, occ_id);
                uf->Union(prev_anchor, occ_id);
              } else {
                (*pun_output_reload_ambiguous)[tok] = true;
                (*pinned_seed)[prev_anchor] = true;
                (*pinned_seed)[occ_id] = true;
              }
            }
          } else {
            AddPinEdge(tok, occ_id);
            (*pinned_seed)[tok] = true;
            (*pinned_seed)[occ_id] = true;
          }
        }
      }
    }
  }

  void PinReachingDefs(int start_word, int span, const ReachState& reach) {
    const int end_word = std::min(kFirstPseudoRegister, start_word + std::max(1, span));
    for (int w = std::max(0, start_word); w < end_word; ++w) {
      for (int tok : reach.defs[w]) {
        if (tok >= 0) {
          (*pinned_seed)[tok] = true;
        }
      }
      for (int pw_tok : reach.partial_overwriters[w]) {
        if (pw_tok >= 0) {
          (*pinned_seed)[pw_tok] = true;
        }
      }
    }
  }
};

struct InsnNoteContext {
  ReachState pre_reach{};
  ReachState post_reach{};
  absl::InlinedVector<int, 4> read_occs;
  absl::InlinedVector<int, 4> write_occs;
};

struct ActiveLibcallNoteScope {
  ReachState pre_reach{};
  int target_pseudo = -1;
  int clobber_hard_regno = -1;
  RtlMachineMode clobber_mode = RtlMachineMode::kNone;
};

int LookupOccId(const RtlExpr& expr, const absl::flat_hash_map<const RtlExpr*, int>& expr_to_occ) {
  const auto it = expr_to_occ.find(&expr);
  return (it != expr_to_occ.end()) ? it->second : -1;
}

bool HasRegNoteKind(const RtlPatternAndNotes& pn, RtlMachineMode kind) {
  for (const RtlRegNote& note : pn.reg_notes) {
    if (note.kind == kind) {
      return true;
    }
  }
  return false;
}

int ExtractStandaloneClobberTargetOccId(
    const RtlExpr& pat, const absl::flat_hash_map<const RtlExpr*, int>& expr_to_occ) {
  if (pat.op != RtlOp::kClobber || pat.children.empty()) {
    return -1;
  }
  const RtlExpr* target = &pat.children[0];
  if (target->op == RtlOp::kSubreg && !target->children.empty()) {
    target = &target->children[0];
  }
  if (target->op != RtlOp::kReg) {
    return -1;
  }
  return LookupOccId(*target, expr_to_occ);
}

bool HasRegDeadOverlappingRange(absl::Span<const RtlRegNote> reg_notes, int write_start,
                                int write_span, bool gp64, bool fp64) {
  const int w_end = std::min(kFirstPseudoRegister, write_start + std::max(1, write_span));
  for (const RtlRegNote& note : reg_notes) {
    if (note.kind == RtlMachineMode::kRegDead && note.datum.IsHardReg() &&
        !note.datum.IsArgPointerReg()) {
      const int nr = note.datum.RegNo();
      const int nspan = std::max(1, MipsHardRegNregs(nr, note.datum.mode, gp64, fp64));
      if (std::max(write_start, nr) < std::min(w_end, nr + nspan)) {
        return true;
      }
    }
  }
  return false;
}

void UnifyWriteWithClobbers(int occ_id, int write_start, int write_span, bool gp64, bool fp64,
                            const ReachState& state, absl::Span<const RtlRegNote> reg_notes,
                            absl::Span<const int> active_libcall_clobbers,
                            WebCollector* collector) {
  if (occ_id < 0 || collector == nullptr) {
    return;
  }
  const RegWebSignature& w_sig = (*collector->occs)[occ_id].sig;
  for (int clobber_occ : active_libcall_clobbers) {
    if (clobber_occ >= 0 && (*collector->occs)[clobber_occ].sig == w_sig) {
      collector->AddPinEdge(clobber_occ, occ_id);
      collector->uf->Union(clobber_occ, occ_id);
    }
  }
  const int end_word = std::min(kFirstPseudoRegister, write_start + std::max(1, write_span));
  bool has_uninit_entry = false;
  bool has_pinned_abi = false;
  for (int w = std::max(0, write_start); w < end_word; ++w) {
    for (int tok : state.defs[w]) {
      if (tok == kPinnedAbiToken) {
        has_pinned_abi = true;
      } else if (tok == kUninitEntryToken) {
        has_uninit_entry = true;
      } else if (tok >= 0 &&
                 ((*collector->occs)[tok].is_clobber_only ||
                  (*collector->occs)[tok].is_top_level_use) &&
                 (*collector->occs)[tok].sig == w_sig) {
        collector->AddPinEdge(tok, occ_id);
        collector->uf->Union(tok, occ_id);
      }
    }
  }
  if (has_uninit_entry && !has_pinned_abi &&
      !HasRegDeadOverlappingRange(reg_notes, write_start, write_span, gp64, fp64)) {
    // Unify read-modify-write initialization of an uninitialized local pseudo
    // (e.g. byte/halfword/bitfield lane insertion into a union local), unless an
    // explicit `REG_DEAD` note proves the read web died before this write.
    const auto it = collector->uninit_anchors->find(w_sig);
    if (it != collector->uninit_anchors->end()) {
      collector->AddPinEdge(it->second, occ_id);
      collector->uf->Union(it->second, occ_id);
    }
  }
}

void StepExprReads(const RtlExpr& expr, bool gp64, bool fp64, ReachState* state,
                   const absl::flat_hash_map<const RtlExpr*, int>& expr_to_occ,
                   WebCollector* collector, std::vector<int>* insn_read_occs) {
  if (expr.op == RtlOp::kNote || expr.op == RtlOp::kCodeLabel || expr.op == RtlOp::kBarrier ||
      expr.op == RtlOp::kAddrVec || expr.op == RtlOp::kAddrDiffVec || expr.op == RtlOp::kReturn ||
      expr.op == RtlOp::kPc || expr.op == RtlOp::kConstInt || expr.op == RtlOp::kConstDouble ||
      expr.op == RtlOp::kSymbolRef || expr.op == RtlOp::kLabelRef) {
    return;
  }

  if (expr.op == RtlOp::kSubreg && !expr.children.empty() && expr.children[0].op == RtlOp::kReg) {
    const RtlExpr& inner = expr.children[0];
    const int occ_id = LookupOccId(inner, expr_to_occ);
    if (occ_id >= 0 && collector != nullptr) {
      const int r = inner.RegNo();
      const int full_span = std::max(1, MipsHardRegNregs(r, inner.mode, gp64, fp64));
      const int word_off = std::max(0, static_cast<int>(expr.int_val));
      const int sub_span = std::max(1, MipsHardRegNregs(r + word_off, expr.mode, gp64, fp64));
      if (word_off < full_span && sub_span < full_span) {
        const int clamped_span = std::min(sub_span, full_span - word_off);
        collector->RecordReadOccurrence(occ_id, r + word_off, clamped_span, *state, insn_read_occs);
      } else {
        collector->RecordReadOccurrence(occ_id, r, full_span, *state, insn_read_occs);
      }
    }
    return;
  }

  if (expr.op == RtlOp::kReg) {
    const int occ_id = LookupOccId(expr, expr_to_occ);
    if (occ_id >= 0 && collector != nullptr) {
      const int r = expr.RegNo();
      const int span = std::max(1, MipsHardRegNregs(r, expr.mode, gp64, fp64));
      collector->RecordReadOccurrence(occ_id, r, span, *state, insn_read_occs);
    }
    return;
  }

  for (const RtlExpr& child : expr.children) {
    StepExprReads(child, gp64, fp64, state, expr_to_occ, collector, insn_read_occs);
  }
}

void StepSetDestReads(const RtlExpr& dst, bool gp64, bool fp64, ReachState* state,
                      const absl::flat_hash_map<const RtlExpr*, int>& expr_to_occ,
                      WebCollector* collector, std::vector<int>* insn_read_occs) {
  if (dst.op == RtlOp::kMem) {
    for (const RtlExpr& child : dst.children) {
      StepExprReads(child, gp64, fp64, state, expr_to_occ, collector, insn_read_occs);
    }
    return;
  }
  if (dst.op == RtlOp::kStrictLowPart || dst.op == RtlOp::kZeroExtract ||
      dst.op == RtlOp::kSignExtract) {
    // Read-modify-write bitfield / strict_low_part destination reads both the
    // underlying register and any bit-offset/width expressions.
    for (const RtlExpr& child : dst.children) {
      StepExprReads(child, gp64, fp64, state, expr_to_occ, collector, insn_read_occs);
    }
    return;
  }
  if (dst.op == RtlOp::kSubreg && !dst.children.empty() && dst.children[0].op != RtlOp::kReg) {
    StepSetDestReads(dst.children[0], gp64, fp64, state, expr_to_occ, collector, insn_read_occs);
  }
}

bool MatchesActiveNoConflictClobber(int occ_id, absl::Span<const int> active_libcall_clobbers,
                                    const std::vector<RegOccurrence>& occs) {
  if (occ_id < 0) {
    return false;
  }
  const RegWebSignature& w_sig = occs[occ_id].sig;
  for (int clobber_occ : active_libcall_clobbers) {
    if (clobber_occ >= 0 && occs[clobber_occ].sig == w_sig) {
      return true;
    }
  }
  return false;
}

void StepSetDestWrite(const RtlExpr& dst, bool is_call_return_dest, bool gp64, bool fp64,
                      absl::Span<const RtlRegNote> reg_notes,
                      absl::Span<const int> active_libcall_clobbers, ReachState* state,
                      const std::vector<RegOccurrence>& occs,
                      const absl::flat_hash_map<const RtlExpr*, int>& expr_to_occ,
                      WebCollector* collector, std::vector<int>* insn_write_occs) {
  if (dst.op == RtlOp::kMem || dst.op == RtlOp::kPc) {
    return;
  }

  if (dst.op == RtlOp::kStrictLowPart || dst.op == RtlOp::kZeroExtract ||
      dst.op == RtlOp::kSignExtract) {
    if (!dst.children.empty()) {
      StepSetDestWrite(dst.children[0], is_call_return_dest, gp64, fp64, reg_notes,
                       active_libcall_clobbers, state, occs, expr_to_occ, collector,
                       insn_write_occs);
    }
    return;
  }

  if (dst.op == RtlOp::kSubreg && !dst.children.empty() && dst.children[0].op == RtlOp::kReg) {
    const RtlExpr& inner = dst.children[0];
    const int r = inner.RegNo();
    if (r < 0 || r >= kFirstPseudoRegister) {
      return;
    }
    const int full_span = std::max(1, MipsHardRegNregs(r, inner.mode, gp64, fp64));
    const int word_off = std::max(0, static_cast<int>(dst.int_val));
    const int sub_span = std::max(1, MipsHardRegNregs(r + word_off, dst.mode, gp64, fp64));
    const int write_start = (word_off < full_span && sub_span < full_span) ? (r + word_off) : r;
    const int write_span = (word_off < full_span && sub_span < full_span)
                               ? std::min(sub_span, full_span - word_off)
                               : full_span;
    const int occ_id = LookupOccId(inner, expr_to_occ);
    if (is_call_return_dest || inner.flags.integrated) {
      if (occ_id >= 0 && collector != nullptr) {
        (*collector->pinned_seed)[occ_id] = true;
      }
      RecordPartialMultiWordOverwrite(write_start, write_span, kPinnedAbiToken, occs, state);
      SetWordRangeSingleToken(state, write_start, write_span, kPinnedAbiToken);
    } else if (occ_id >= 0) {
      if (insn_write_occs != nullptr) {
        insn_write_occs->push_back(occ_id);
      }
      if (collector != nullptr && collector->latest_set_occ_by_sig != nullptr) {
        (*collector->latest_set_occ_by_sig)[occs[occ_id].sig] = occ_id;
      }
      UnifyWriteWithClobbers(occ_id, write_start, write_span, gp64, fp64, *state, reg_notes,
                             active_libcall_clobbers, collector);
      if (!MatchesActiveNoConflictClobber(occ_id, active_libcall_clobbers, occs)) {
        // Mirrors `flow.c:2560-2625`: a strict subword `(set (subreg:M
        // (reg:W r) w) ...)` preserves the unwritten sibling word(s) of the
        // same multi-word pseudo rather than starting a fresh live range.
        // Under `-O1+` with liveness notes (`is_optimized &&
        // has_liveness_notes`), dead prior multi-word pseudos are already
        // cleared by `REG_DEAD`/`REG_UNUSED`, so when the written word(s) carry
        // only live non-clobber same-signature tokens, any non-clobber
        // same-signature token reaching an unwritten sibling word belongs to
        // the same live multi-word pseudo. Under `-O0`, un-annotated CFGs, or
        // unpaired clobber tokens on the written word, keep the
        // `written_words_empty` guard.
        if (collector != nullptr && write_span < full_span) {
          const int full_end = std::min(kFirstPseudoRegister, r + full_span);
          const int write_end = write_start + write_span;
          const RegWebSignature& w_sig = occs[occ_id].sig;
          bool written_words_empty = true;
          bool written_words_live_same_sig =
              collector->is_optimized && collector->has_liveness_notes;
          for (int w = write_start; w < write_end; ++w) {
            if (!state->defs[w].empty()) {
              written_words_empty = false;
              if (written_words_live_same_sig) {
                for (int tok : state->defs[w]) {
                  if (tok < 0 || occs[tok].is_clobber_only || occs[tok].sig != w_sig) {
                    written_words_live_same_sig = false;
                    break;
                  }
                }
              }
            }
          }
          if (written_words_empty || written_words_live_same_sig) {
            for (int w = r; w < full_end; ++w) {
              if (w >= write_start && w < write_end) continue;
              for (int tok : state->defs[w]) {
                if (tok >= 0 && !occs[tok].is_clobber_only && occs[tok].sig == w_sig) {
                  collector->AddPinEdge(tok, occ_id);
                  collector->uf->Union(tok, occ_id);
                }
              }
            }
          }
        }
        RecordPartialMultiWordOverwrite(write_start, write_span, occ_id, occs, state);
      }
      SetWordRangeSingleToken(state, write_start, write_span, occ_id);
    } else {
      RecordPartialMultiWordOverwrite(write_start, write_span, kPinnedAbiToken, occs, state);
      ClearWordRange(state, write_start, write_span);
    }
    return;
  }

  if (dst.op == RtlOp::kReg) {
    const int r = dst.RegNo();
    if (r < 0 || r >= kFirstPseudoRegister) {
      return;
    }
    const int span = std::max(1, MipsHardRegNregs(r, dst.mode, gp64, fp64));
    const int occ_id = LookupOccId(dst, expr_to_occ);
    if (is_call_return_dest || dst.flags.integrated) {
      if (occ_id >= 0 && collector != nullptr) {
        (*collector->pinned_seed)[occ_id] = true;
      }
      RecordPartialMultiWordOverwrite(r, span, kPinnedAbiToken, occs, state);
      SetWordRangeSingleToken(state, r, span, kPinnedAbiToken);
    } else if (occ_id >= 0) {
      if (insn_write_occs != nullptr) {
        insn_write_occs->push_back(occ_id);
      }
      if (collector != nullptr && collector->latest_set_occ_by_sig != nullptr) {
        (*collector->latest_set_occ_by_sig)[occs[occ_id].sig] = occ_id;
      }
      UnifyWriteWithClobbers(occ_id, r, span, gp64, fp64, *state, reg_notes,
                             active_libcall_clobbers, collector);
      RecordPartialMultiWordOverwrite(r, span, occ_id, occs, state);
      SetWordRangeSingleToken(state, r, span, occ_id);
    } else {
      RecordPartialMultiWordOverwrite(r, span, kPinnedAbiToken, occs, state);
      ClearWordRange(state, r, span);
    }
  }
}

void ApplyClobberTarget(const RtlExpr& clobber_expr, bool standalone_top_level,
                        bool has_libcall_note, bool gp64, bool fp64, ReachState* state,
                        const std::vector<RegOccurrence>& occs,
                        const absl::flat_hash_map<const RtlExpr*, int>& expr_to_occ,
                        std::vector<int>* insn_write_occs) {
  if (clobber_expr.op != RtlOp::kClobber || clobber_expr.children.empty()) {
    return;
  }
  const RtlExpr* target = &clobber_expr.children[0];
  if (target->op == RtlOp::kSubreg && !target->children.empty()) {
    target = &target->children[0];
  }
  if (target->op != RtlOp::kReg) {
    return;
  }
  const int r = target->RegNo();
  if (r < 0 || r >= kFirstPseudoRegister) {
    return;
  }
  const int span = std::max(1, MipsHardRegNregs(r, target->mode, gp64, fp64));
  const int occ_id = LookupOccId(*target, expr_to_occ);
  if (occ_id >= 0 && insn_write_occs != nullptr) {
    insn_write_occs->push_back(occ_id);
  }
  if (standalone_top_level && has_libcall_note && occ_id >= 0) {
    // `emit_no_conflict_block` (`optabs.c:2485-2525`): `local_alloc` may tie
    // `op0`/`op1` and `target` to the same hard register, so keep `state`
    // live across the `REG_LIBCALL` `CLOBBER` until inner `SET`s write each word.
    return;
  }
  if (standalone_top_level && occ_id >= 0 && !occs[occ_id].is_clobber_only) {
    // Standalone dead `(clobber (reg:M hr))` carrying `REG_UNUSED` dies
    // immediately (`flow.c:2099-2115`), so never expose `occ_id` as a live
    // reaching def to subsequent instructions.
    RecordPartialMultiWordOverwrite(r, span, occ_id, occs, state);
    ClearWordRange(state, r, span);
  } else if (standalone_top_level && occ_id >= 0) {
    RecordPartialMultiWordOverwrite(r, span, occ_id, occs, state);
    SetWordRangeSingleToken(state, r, span, occ_id);
  } else if (occ_id >= 0 && !occs[occ_id].is_clobber_only) {
    // Non-`match_scratch` `PARALLEL` clobber operand lifted as a pseudo def
    // (e.g. `mips.md` `adddi3`/`subdi3` `SImode` carry/temp operand). When
    // `reload` spills it (`reload1.c:6237-6315`), the immediately following
    // output reload `(set (mem slot) (reg r))` reads `r`; keep `occ_id` as the
    // reaching def so the output store unifies with the clobber pseudo.
    RecordPartialMultiWordOverwrite(r, span, occ_id, occs, state);
    SetWordRangeSingleToken(state, r, span, occ_id);
  } else {
    RecordPartialMultiWordOverwrite(r, span, kPinnedAbiToken, occs, state);
    ClearWordRange(state, r, span);
  }
}

void ApplyCallFusageAndCallClobbers(const std::vector<RtlExpr>& call_fusage, bool gp64, bool fp64,
                                    ReachState* state, WebCollector* collector) {
  if (collector != nullptr) {
    for (const RtlExpr& item : call_fusage) {
      if (item.op == RtlOp::kUse && !item.children.empty() && item.children[0].op == RtlOp::kReg) {
        const RtlExpr& ureg = item.children[0];
        const int r = ureg.RegNo();
        if (r >= 0 && r < kFirstPseudoRegister) {
          const int span = std::max(1, MipsHardRegNregs(r, ureg.mode, gp64, fp64));
          collector->PinReachingDefs(r, span, *state);
        }
      }
    }
  }

  for (int w = 0; w < kFirstPseudoRegister; ++w) {
    if (IsCallUsedHardReg(w)) {
      state->defs[w].clear();
      state->partial_overwriters[w].clear();
    }
  }
  for (const RtlExpr& item : call_fusage) {
    if (item.op == RtlOp::kClobber && !item.children.empty() &&
        item.children[0].op == RtlOp::kReg) {
      const RtlExpr& creg = item.children[0];
      const int r = creg.RegNo();
      if (r >= 0 && r < kFirstPseudoRegister) {
        const int span = std::max(1, MipsHardRegNregs(r, creg.mode, gp64, fp64));
        ClearWordRange(state, r, span);
      }
    }
  }
}

void StepCallTargetReadsInPattern(const RtlExpr& pat, bool gp64, bool fp64, ReachState* state,
                                  const absl::flat_hash_map<const RtlExpr*, int>& expr_to_occ,
                                  WebCollector* collector, std::vector<int>* insn_read_occs) {
  if (pat.op == RtlOp::kCall) {
    for (const RtlExpr& child : pat.children) {
      StepExprReads(child, gp64, fp64, state, expr_to_occ, collector, insn_read_occs);
    }
    return;
  }
  if (pat.op == RtlOp::kSet && pat.children.size() == 2) {
    StepSetDestReads(pat.children[0], gp64, fp64, state, expr_to_occ, collector, insn_read_occs);
    StepExprReads(pat.children[1], gp64, fp64, state, expr_to_occ, collector, insn_read_occs);
    return;
  }
  if (pat.op == RtlOp::kParallel) {
    for (const RtlExpr& elem : pat.children) {
      if (elem.op == RtlOp::kClobber) {
        if (!elem.children.empty() && elem.children[0].op == RtlOp::kMem) {
          StepSetDestReads(elem.children[0], gp64, fp64, state, expr_to_occ, collector,
                           insn_read_occs);
        }
      } else {
        StepCallTargetReadsInPattern(elem, gp64, fp64, state, expr_to_occ, collector,
                                     insn_read_occs);
      }
    }
  }
}

void StepCallReturnWritesInPattern(const RtlExpr& pat, bool gp64, bool fp64, ReachState* state,
                                   const std::vector<RegOccurrence>& occs,
                                   const absl::flat_hash_map<const RtlExpr*, int>& expr_to_occ,
                                   WebCollector* collector, std::vector<int>* insn_write_occs) {
  if (pat.op == RtlOp::kSet && pat.children.size() == 2) {
    StepSetDestWrite(pat.children[0], /*is_call_return_dest=*/true, gp64, fp64, {}, {}, state, occs,
                     expr_to_occ, collector, insn_write_occs);
    return;
  }
  if (pat.op == RtlOp::kParallel) {
    for (const RtlExpr& elem : pat.children) {
      if (elem.op == RtlOp::kClobber) {
        ApplyClobberTarget(elem, /*standalone_top_level=*/false, /*has_libcall_note=*/false, gp64,
                           fp64, state, occs, expr_to_occ, insn_write_occs);
      }
    }
    for (const RtlExpr& elem : pat.children) {
      if (elem.op == RtlOp::kSet && elem.children.size() == 2) {
        StepSetDestWrite(elem.children[0], /*is_call_return_dest=*/true, gp64, fp64, {}, {}, state,
                         occs, expr_to_occ, collector, insn_write_occs);
      }
    }
  }
}

void CollectWrittenHardRegWordsInPattern(const RtlExpr& pat, bool gp64, bool fp64,
                                         std::array<bool, kFirstPseudoRegister>* written) {
  auto mark_dst = [&](const RtlExpr& dst) {
    const RtlExpr* d = &dst;
    while ((d->op == RtlOp::kSubreg || d->op == RtlOp::kStrictLowPart ||
            d->op == RtlOp::kZeroExtract || d->op == RtlOp::kSignExtract) &&
           !d->children.empty()) {
      d = &d->children[0];
    }
    if (d->op == RtlOp::kReg && d->RegNo() >= 0 && d->RegNo() < kFirstPseudoRegister) {
      const int r = d->RegNo();
      const int span = std::max(1, MipsHardRegNregs(r, d->mode, gp64, fp64));
      for (int w = r; w < std::min(kFirstPseudoRegister, r + span); ++w) {
        (*written)[w] = true;
      }
    }
  };
  if (pat.op == RtlOp::kSet && pat.children.size() == 2) {
    mark_dst(pat.children[0]);
  } else if (pat.op == RtlOp::kClobber && !pat.children.empty()) {
    mark_dst(pat.children[0]);
  } else if (pat.op == RtlOp::kParallel) {
    for (const RtlExpr& elem : pat.children) {
      if (elem.op == RtlOp::kSet && elem.children.size() == 2) {
        mark_dst(elem.children[0]);
      } else if (elem.op == RtlOp::kClobber && !elem.children.empty()) {
        mark_dst(elem.children[0]);
      }
    }
  }
}

void ApplyRegDeadNotesForUnwrittenWords(const RtlExpr& pat,
                                        const std::vector<RtlRegNote>& reg_notes, bool gp64,
                                        bool fp64, ReachState* state) {
  if (reg_notes.empty()) {
    return;
  }
  std::array<bool, kFirstPseudoRegister> written{};
  CollectWrittenHardRegWordsInPattern(pat, gp64, fp64, &written);
  for (const RtlRegNote& note : reg_notes) {
    if (note.kind != RtlMachineMode::kRegDead || note.datum.op != RtlOp::kReg) {
      continue;
    }
    const int r = note.datum.RegNo();
    if (r < 0 || r >= kFirstPseudoRegister) {
      continue;
    }
    const int span = std::max(1, MipsHardRegNregs(r, note.datum.mode, gp64, fp64));
    const int end_w = std::min(kFirstPseudoRegister, r + span);
    bool overlaps_write = false;
    for (int w = r; w < end_w; ++w) {
      if (written[w]) {
        overlaps_write = true;
        break;
      }
    }
    if (!overlaps_write) {
      ClearWordRange(state, r, span);
    }
  }
}

// Mirrors `flow.c:2506-2515` (`mark_used_regs`, `!dead_or_set_p`) and
// `rtlanal.c:1151-1160` (`dead_or_set_regno_p`): for an optimized non-copy
// `SET` whose destination is a non-integrated hard `REG` (or `SUBREG` of one)
// with no overlapping `REG_DEAD` (or `REG_UNUSED` when `check_unused_arm` is
// true), any read operand with the same `(regno, mode, flags)` signature was
// the same pre-`alter_reg` pseudo.
void UnifyInPlaceSetDestWithMatchingReads(
    const RtlExpr& set_expr, bool check_unused_arm, absl::Span<const RtlRegNote> reg_notes,
    absl::Span<const int> active_libcall_clobbers, bool gp64, bool fp64,
    const ReachState& pre_write_reach, const std::vector<RegOccurrence>& occs,
    const absl::flat_hash_map<const RtlExpr*, int>& expr_to_occ, absl::Span<const int> read_occs,
    WebCollector* collector) {
  if (collector == nullptr || !collector->is_optimized || set_expr.op != RtlOp::kSet ||
      set_expr.children.size() != 2 || set_expr.children[1].IsReg()) {
    return;
  }
  const RtlExpr* dst_reg = &set_expr.children[0];
  if (dst_reg->op == RtlOp::kSubreg && !dst_reg->children.empty()) {
    dst_reg = &dst_reg->children[0];
  }
  if (dst_reg->op != RtlOp::kReg || dst_reg->flags.integrated) {
    return;
  }
  const int r = dst_reg->RegNo();
  if (r < 0 || r >= kFirstPseudoRegister) {
    return;
  }
  const int span = std::max(1, MipsHardRegNregs(r, dst_reg->mode, gp64, fp64));
  const int end_w = std::min(kFirstPseudoRegister, r + span);
  // Only suppress in-place unification when an active `NO_CONFLICT`
  // `REG_LIBCALL` clobber (`optabs.c:2487-2523`) overlaps `[r, end_w)`;
  // an unrelated scheduled insn inside another register's libcall span still
  // obeys `flow.c:2506-2515` (`!dead_or_set_p`).
  for (int clobber_occ : active_libcall_clobbers) {
    if (clobber_occ >= 0) {
      const RegWebSignature& csig = occs[clobber_occ].sig;
      const int cspan = std::max(1, MipsHardRegNregs(csig.hard_regno, csig.mode, gp64, fp64));
      if (std::max(r, csig.hard_regno) < std::min(end_w, csig.hard_regno + cspan)) {
        return;
      }
    }
  }
  if (check_unused_arm) {
    for (const RtlRegNote& note : reg_notes) {
      if (note.kind == RtlMachineMode::kRegUnused && note.datum.IsHardReg() &&
          !note.datum.IsArgPointerReg()) {
        const int nr = note.datum.RegNo();
        const int nspan = std::max(1, MipsHardRegNregs(nr, note.datum.mode, gp64, fp64));
        if (std::max(r, nr) < std::min(end_w, nr + nspan)) {
          return;
        }
      }
    }
  }
  if (collector->stored_to_spill_slot != nullptr) {
    for (int w = r; w < end_w; ++w) {
      for (int tok : pre_write_reach.defs[w]) {
        if (tok >= 0 && (*collector->stored_to_spill_slot)[tok]) {
          return;
        }
      }
    }
  }
  const bool is_multiword_subreg = (set_expr.children[0].op == RtlOp::kSubreg && span > 1);
  if (is_multiword_subreg) {
    for (int w = r; w < end_w; ++w) {
      for (int tok : pre_write_reach.defs[w]) {
        if (tok >= 0 && occs[tok].is_clobber_only) {
          return;
        }
      }
    }
  }
  const int wocc = LookupOccId(*dst_reg, expr_to_occ);
  if (wocc < 0 || HasRegDeadOverlappingRange(reg_notes, r, span, gp64, fp64)) {
    return;
  }
  for (int rocc : read_occs) {
    if (rocc >= 0 && occs[rocc].sig == occs[wocc].sig) {
      if (is_multiword_subreg) {
        const int r_root = collector->uf->Find(rocc);
        bool reaches_unpaired_clobber = false;
        for (size_t k = 0; k < occs.size(); ++k) {
          if (occs[k].is_clobber_only && occs[k].sig == occs[wocc].sig &&
              collector->uf->Find(static_cast<int>(k)) == r_root) {
            reaches_unpaired_clobber = true;
            break;
          }
        }
        if (reaches_unpaired_clobber) {
          continue;
        }
      }
      collector->uf->Union(rocc, wocc);
      collector->AddPinEdge(rocc, wocc);
    }
  }
}

// Mirrors `reload1.c:emit_reload_insns` + `reload.c:alter_subreg`: on 32-bit
// GPR targets (`!gp64`), a cross-bank GPR<->FPR reload move for a union-punned
// `(subreg:SF/DF (reg:DI p) w)` operand collapses to bare `(reg:SF/DF gpr)`.
// When the reaching state on `[check_start, check_start + check_span)` carries
// only non-integrated `DImode` occurrences for `pair_base`, return those tokens
// so the bare cross-bank move stays pinned for `InvertReload`'s
// `TryReconstructAlteredGprSubregInBlock` without pinning the live `DImode` web.
bool TryCollectActiveDiPairTokensForCrossBankMove(const ReachState& state,
                                                  const std::vector<RegOccurrence>& occs,
                                                  int pair_base, int check_start, int check_span,
                                                  bool require_all_words_defined,
                                                  WordReachList* out_di_tokens) {
  out_di_tokens->clear();
  if (pair_base < 2 || pair_base > 24 || (pair_base % 2) != 0) {
    return false;
  }
  const int check_end = std::min(kFirstPseudoRegister, check_start + std::max(1, check_span));
  for (int w = std::max(0, check_start); w < check_end; ++w) {
    if (require_all_words_defined && state.defs[w].empty()) {
      return false;
    }
    for (int tok : state.defs[w]) {
      if (tok < 0 || occs[tok].sig.mode != RtlMachineMode::kDI ||
          occs[tok].sig.hard_regno != pair_base) {
        return false;
      }
      InsertSortedUniqueToken(tok, out_di_tokens);
    }
    for (int pw_tok : state.partial_overwriters[w]) {
      if (pw_tok < 0 || occs[pw_tok].sig.mode != RtlMachineMode::kDI ||
          occs[pw_tok].sig.hard_regno != pair_base) {
        return false;
      }
      InsertSortedUniqueToken(pw_tok, out_di_tokens);
    }
  }
  return !out_di_tokens->empty();
}

// Mirrors `reload.c:1013-1025` (`push_reload`) + `reload1.c:2309-2326,
// 5704-5707` (`alter_reg` / `emit_reload_insns`): when a bare `mtc1`/`dmtc1`
// input reload `(set (reg:SF|DF fpr) (reg:SF|DF gpr))` reads a GPR whose
// reaching state carries only same-size integer (`SImode` for `SFmode`,
// `DImode` for `DFmode`) definitions for `gpr`, keep the `mtc1` source pinned
// as bare `(reg:SF|DF gpr)` while leaving the integer web unpinned for
// `InvertReload`'s `TryReconstructAlteredGprSubregInBlock`.
bool TryCollectActiveSameSizeIntTokensForCrossBankMove(const ReachState& state,
                                                       const std::vector<RegOccurrence>& occs,
                                                       int gpr, int check_span,
                                                       RtlMachineMode expected_int_mode,
                                                       bool in_struct, bool unchanging) {
  const int check_end = std::min(kFirstPseudoRegister, gpr + std::max(1, check_span));
  bool saw_any = false;
  std::optional<bool> seen_volatil;
  for (int w = std::max(0, gpr); w < check_end; ++w) {
    if (state.defs[w].empty()) {
      return false;
    }
    for (int tok : state.defs[w]) {
      if (tok < 0 || occs[tok].sig.hard_regno != gpr || occs[tok].sig.mode != expected_int_mode ||
          occs[tok].sig.in_struct != in_struct || occs[tok].sig.unchanging != unchanging) {
        return false;
      }
      if (!seen_volatil.has_value()) {
        seen_volatil = occs[tok].sig.volatil;
      } else if (*seen_volatil != occs[tok].sig.volatil) {
        return false;
      }
      saw_any = true;
    }
    for (int pw_tok : state.partial_overwriters[w]) {
      if (pw_tok < 0 || occs[pw_tok].sig.hard_regno != gpr ||
          occs[pw_tok].sig.mode != expected_int_mode || occs[pw_tok].sig.in_struct != in_struct ||
          occs[pw_tok].sig.unchanging != unchanging) {
        return false;
      }
      if (!seen_volatil.has_value()) {
        seen_volatil = occs[pw_tok].sig.volatil;
      } else if (*seen_volatil != occs[pw_tok].sig.volatil) {
        return false;
      }
    }
  }
  return saw_any;
}

// Steps a single non-`SEQUENCE` pattern forward through `state`.
void StepSinglePatternForward(const RtlExpr& pat, const std::vector<RtlRegNote>& reg_notes,
                              bool kill_dead_hard_regs, const std::vector<RtlExpr>& call_fusage,
                              bool is_exit_tail_use, bool has_libcall_note,
                              absl::Span<const int> active_libcall_clobbers, bool gp64, bool fp64,
                              ReachState* state, const std::vector<RegOccurrence>& occs,
                              const absl::flat_hash_map<const RtlExpr*, int>& expr_to_occ,
                              WebCollector* collector, InsnNoteContext* out_note_ctx,
                              bool is_o0_scope_start_use = false,
                              bool suppress_exit_use_pin = false,
                              bool allow_mtc1_int_float_pun = false) {
  std::vector<int> read_occs;
  std::vector<int> write_occs;
  if (out_note_ctx != nullptr) {
    out_note_ctx->pre_reach = *state;
  }

  if (pat.op == RtlOp::kNote || pat.op == RtlOp::kCodeLabel || pat.op == RtlOp::kBarrier ||
      pat.op == RtlOp::kAddrVec || pat.op == RtlOp::kAddrDiffVec || pat.op == RtlOp::kReturn) {
    if (out_note_ctx != nullptr) {
      out_note_ctx->post_reach = *state;
    }
    return;
  }

  if (ContainsCallOp(pat)) {
    StepCallTargetReadsInPattern(pat, gp64, fp64, state, expr_to_occ, collector, &read_occs);
    ApplyCallFusageAndCallClobbers(call_fusage, gp64, fp64, state, collector);
    StepCallReturnWritesInPattern(pat, gp64, fp64, state, occs, expr_to_occ, collector,
                                  &write_occs);
    if (kill_dead_hard_regs) {
      ApplyRegDeadNotesForUnwrittenWords(pat, reg_notes, gp64, fp64, state);
    }
    if (out_note_ctx != nullptr) {
      out_note_ctx->post_reach = *state;
      out_note_ctx->read_occs.assign(read_occs.begin(), read_occs.end());
      out_note_ctx->write_occs.assign(write_occs.begin(), write_occs.end());
    }
    return;
  }

  if (pat.op == RtlOp::kUse && !pat.children.empty()) {
    const RtlExpr& inner = pat.children[0];
    if (is_o0_scope_start_use && inner.op == RtlOp::kReg && inner.RegNo() >= 0 &&
        inner.RegNo() < kFirstPseudoRegister) {
      const int r = inner.RegNo();
      const int span = std::max(1, MipsHardRegNregs(r, inner.mode, gp64, fp64));
      const int occ_id = LookupOccId(inner, expr_to_occ);
      if (occ_id >= 0) {
        SetWordRangeSingleToken(state, r, span, occ_id);
        if (collector != nullptr && collector->o0_scope_start_occ_by_sig != nullptr) {
          (*collector->o0_scope_start_occ_by_sig)[occs[occ_id].sig] = occ_id;
        }
        write_occs.push_back(occ_id);
        read_occs.push_back(occ_id);
      }
      if (out_note_ctx != nullptr) {
        out_note_ctx->post_reach = *state;
        out_note_ctx->read_occs.assign(read_occs.begin(), read_occs.end());
        out_note_ctx->write_occs.assign(write_occs.begin(), write_occs.end());
      }
      return;
    }
    if (inner.op == RtlOp::kReg && inner.RegNo() >= 0 && inner.RegNo() < kFirstPseudoRegister &&
        (inner.flags.integrated ||
         (!inner.flags.volatil && is_exit_tail_use && !suppress_exit_use_pin &&
          IsFunctionReturnHardReg(inner.RegNo()) && !state->defs[inner.RegNo()].empty()))) {
      const int r = inner.RegNo();
      const int span = std::max(1, MipsHardRegNregs(r, inner.mode, gp64, fp64));
      if (collector != nullptr) {
        collector->PinReachingDefs(r, span, *state);
        const int occ_id = LookupOccId(inner, expr_to_occ);
        if (occ_id >= 0) {
          (*collector->pinned_seed)[occ_id] = true;
        }
      }
      if (out_note_ctx != nullptr) {
        out_note_ctx->post_reach = *state;
      }
      return;
    }
    const bool prev_allow = (collector != nullptr) ? collector->allow_unreachable_use_unify : false;
    if (collector != nullptr && collector->latest_set_occ_by_sig != nullptr) {
      collector->allow_unreachable_use_unify = true;
    }
    StepExprReads(inner, gp64, fp64, state, expr_to_occ, collector, &read_occs);
    if (collector != nullptr) {
      collector->allow_unreachable_use_unify = prev_allow;
      if (collector->o0_scope_start_occ_by_sig != nullptr && inner.op == RtlOp::kReg &&
          inner.RegNo() >= 0 && inner.RegNo() < kFirstPseudoRegister) {
        const int occ_id = LookupOccId(inner, expr_to_occ);
        if (occ_id >= 0) {
          collector->o0_scope_start_occ_by_sig->erase(occs[occ_id].sig);
        }
      }
    }
    if (kill_dead_hard_regs) {
      ApplyRegDeadNotesForUnwrittenWords(pat, reg_notes, gp64, fp64, state);
    }
    if (out_note_ctx != nullptr) {
      out_note_ctx->post_reach = *state;
      out_note_ctx->read_occs.assign(read_occs.begin(), read_occs.end());
      out_note_ctx->write_occs.assign(write_occs.begin(), write_occs.end());
    }
    return;
  }

  if (pat.op == RtlOp::kClobber && !pat.children.empty()) {
    if (pat.children[0].op == RtlOp::kMem) {
      StepSetDestReads(pat.children[0], gp64, fp64, state, expr_to_occ, collector, &read_occs);
    } else {
      ApplyClobberTarget(pat, /*standalone_top_level=*/true, has_libcall_note, gp64, fp64, state,
                         occs, expr_to_occ, &write_occs);
    }
    if (kill_dead_hard_regs) {
      ApplyRegDeadNotesForUnwrittenWords(pat, reg_notes, gp64, fp64, state);
    }
    if (out_note_ctx != nullptr) {
      out_note_ctx->post_reach = *state;
      out_note_ctx->read_occs.assign(read_occs.begin(), read_occs.end());
      out_note_ctx->write_occs.assign(write_occs.begin(), write_occs.end());
    }
    return;
  }

  if (pat.op == RtlOp::kSet && pat.children.size() == 2) {
    const ReachState pre_write_reach = *state;
    auto is_allocatable_pun_gpr = [](int r) {
      return (r >= 2 && r <= 25) || r == kFramePointerRegno;
    };
    const bool is_cross_bank_fp_move =
        pat.children[0].IsHardReg() && pat.children[1].IsHardReg() &&
        !pat.children[0].IsArgPointerReg() && !pat.children[1].IsArgPointerReg() &&
        !pat.children[0].flags.integrated && !pat.children[1].flags.integrated &&
        pat.children[0].mode == pat.children[1].mode &&
        (pat.children[0].mode == RtlMachineMode::kSF ||
         pat.children[0].mode == RtlMachineMode::kDF);
    bool handled_punned_gpr_src = false;
    const bool is_bare_mtc1_move = is_cross_bank_fp_move && pat.children[0].RegNo() >= 32 &&
                                   pat.children[0].RegNo() < 64 &&
                                   is_allocatable_pun_gpr(pat.children[1].RegNo());
    if (!gp64 && is_bare_mtc1_move && pat.children[1].RegNo() <= 25) {
      const int gpr = pat.children[1].RegNo();
      const int pair_base = gpr & ~1;
      const int gpr_span = (pat.children[1].mode == RtlMachineMode::kDF) ? 2 : 1;
      WordReachList di_toks;
      if ((gpr_span == 1 || gpr == pair_base) &&
          TryCollectActiveDiPairTokensForCrossBankMove(*state, occs, pair_base, gpr, gpr_span,
                                                       /*require_all_words_defined=*/true,
                                                       &di_toks)) {
        handled_punned_gpr_src = true;
        const int src_occ = LookupOccId(pat.children[1], expr_to_occ);
        if (src_occ >= 0) {
          read_occs.push_back(src_occ);
          if (collector != nullptr) {
            (*collector->pinned_seed)[src_occ] = true;
          }
        }
      }
    }
    if (!handled_punned_gpr_src && is_bare_mtc1_move && !pat.children[1].flags.volatil &&
        collector != nullptr && collector->is_optimized && allow_mtc1_int_float_pun) {
      const int gpr = pat.children[1].RegNo();
      const RtlMachineMode expected_int_mode =
          (pat.children[1].mode == RtlMachineMode::kSF) ? RtlMachineMode::kSI : RtlMachineMode::kDI;
      const int gpr_span = std::max(1, MipsHardRegNregs(gpr, pat.children[1].mode, gp64, fp64));
      if (TryCollectActiveSameSizeIntTokensForCrossBankMove(
              *state, occs, gpr, gpr_span, expected_int_mode, pat.children[1].flags.in_struct,
              pat.children[1].flags.unchanging)) {
        handled_punned_gpr_src = true;
        const int src_occ = LookupOccId(pat.children[1], expr_to_occ);
        if (src_occ >= 0) {
          read_occs.push_back(src_occ);
          (*collector->pinned_seed)[src_occ] = true;
        }
      }
    }
    StepSetDestReads(pat.children[0], gp64, fp64, state, expr_to_occ, collector, &read_occs);
    if (!handled_punned_gpr_src) {
      StepExprReads(pat.children[1], gp64, fp64, state, expr_to_occ, collector, &read_occs);
    }
    if (collector != nullptr && collector->is_optimized &&
        collector->stored_to_spill_slot != nullptr && collector->reload_spill_offsets != nullptr &&
        !collector->reload_spill_offsets->empty() && pat.children[0].op == RtlOp::kMem &&
        !pat.children[0].flags.volatil && !pat.children[0].flags.in_struct &&
        pat.children[0].children.size() == 1 && pat.children[1].op == RtlOp::kReg &&
        !pat.children[1].flags.integrated) {
      const int sr = pat.children[1].RegNo();
      const std::optional<int64_t> mem_off =
          ExtractBaseRelativeConstOffset(pat.children[0].children[0], collector->spill_base_regno);
      if (sr >= 0 && sr < kFirstPseudoRegister && mem_off.has_value() &&
          collector->reload_spill_offsets->contains(*mem_off)) {
        const int sspan = std::max(1, MipsHardRegNregs(sr, pat.children[1].mode, gp64, fp64));
        const int send = std::min(kFirstPseudoRegister, sr + sspan);
        for (int w = sr; w < send; ++w) {
          for (int tok : pre_write_reach.defs[w]) {
            if (tok >= 0) {
              (*collector->stored_to_spill_slot)[tok] = true;
            }
          }
        }
      }
    }
    bool handled_punned_gpr_dst = false;
    if (!gp64 && is_cross_bank_fp_move && pat.children[0].RegNo() >= 2 &&
        pat.children[0].RegNo() <= 25 && pat.children[1].RegNo() >= 32 &&
        pat.children[1].RegNo() < 64) {
      const int gpr = pat.children[0].RegNo();
      const int pair_base = gpr & ~1;
      const int gpr_span = (pat.children[0].mode == RtlMachineMode::kDF) ? 2 : 1;
      WordReachList di_toks;
      if ((gpr_span == 1 || gpr == pair_base) &&
          TryCollectActiveDiPairTokensForCrossBankMove(pre_write_reach, occs, pair_base, pair_base,
                                                       /*check_span=*/2,
                                                       /*require_all_words_defined=*/false,
                                                       &di_toks)) {
        handled_punned_gpr_dst = true;
        const int dst_occ = LookupOccId(pat.children[0], expr_to_occ);
        if (dst_occ >= 0) {
          write_occs.push_back(dst_occ);
          if (collector != nullptr) {
            (*collector->pinned_seed)[dst_occ] = true;
          }
        }
        for (int w = gpr; w < std::min(kFirstPseudoRegister, gpr + gpr_span); ++w) {
          state->defs[w] = di_toks;
          state->partial_overwriters[w].clear();
        }
      }
    }
    if (!handled_punned_gpr_dst) {
      StepSetDestWrite(pat.children[0], /*is_call_return_dest=*/false, gp64, fp64, reg_notes,
                       active_libcall_clobbers, state, occs, expr_to_occ, collector, &write_occs);
    }
    if (collector != nullptr && collector->is_optimized &&
        collector->stored_to_spill_slot != nullptr && pat.children[0].op == RtlOp::kReg &&
        !pat.children[0].flags.Any()) {
      bool is_reload_input_def = (pat.children[0].mode == RtlMachineMode::kSF ||
                                  pat.children[0].mode == RtlMachineMode::kDF) &&
                                 pat.children[1].op == RtlOp::kReg &&
                                 pat.children[1].mode == pat.children[0].mode &&
                                 pat.children[0].RegNo() >= 32 && pat.children[0].RegNo() <= 63 &&
                                 pat.children[1].RegNo() >= 2 && pat.children[1].RegNo() <= 31;
      if (!is_reload_input_def && pat.children[1].op == RtlOp::kReg &&
          pat.children[1].RegNo() >= 0 && pat.children[1].RegNo() < kFirstPseudoRegister) {
        const int src_r = pat.children[1].RegNo();
        const int src_span = std::max(1, MipsHardRegNregs(src_r, pat.children[1].mode, gp64, fp64));
        const int src_end = std::min(kFirstPseudoRegister, src_r + src_span);
        for (int w = src_r; w < src_end && !is_reload_input_def; ++w) {
          for (int tok : pre_write_reach.defs[w]) {
            if (tok >= 0 && (*collector->stored_to_spill_slot)[tok]) {
              is_reload_input_def = true;
              break;
            }
          }
        }
      }
      if (!is_reload_input_def && collector->reload_spill_offsets != nullptr &&
          !collector->reload_spill_offsets->empty() && pat.children[1].op == RtlOp::kMem &&
          !pat.children[1].flags.volatil && !pat.children[1].flags.in_struct &&
          pat.children[1].children.size() == 1) {
        const std::optional<int64_t> load_off = ExtractBaseRelativeConstOffset(
            pat.children[1].children[0], collector->spill_base_regno);
        is_reload_input_def =
            load_off.has_value() && collector->reload_spill_offsets->contains(*load_off);
      }
      if (is_reload_input_def) {
        const int wocc = LookupOccId(pat.children[0], expr_to_occ);
        if (wocc >= 0) {
          (*collector->stored_to_spill_slot)[wocc] = true;
        }
      }
    }
    UnifyInPlaceSetDestWithMatchingReads(pat, /*check_unused_arm=*/false, reg_notes,
                                         active_libcall_clobbers, gp64, fp64, pre_write_reach, occs,
                                         expr_to_occ, read_occs, collector);
    if (kill_dead_hard_regs) {
      ApplyRegDeadNotesForUnwrittenWords(pat, reg_notes, gp64, fp64, state);
    }
    if (out_note_ctx != nullptr) {
      out_note_ctx->post_reach = *state;
      out_note_ctx->read_occs.assign(read_occs.begin(), read_occs.end());
      out_note_ctx->write_occs.assign(write_occs.begin(), write_occs.end());
    }
    return;
  }

  if (pat.op == RtlOp::kParallel) {
    // Evaluate all inputs against the pre-`PARALLEL` state before applying any
    // parallel clobbers or destination writes.
    ReachState input_state = *state;
    for (const RtlExpr& elem : pat.children) {
      if (elem.op == RtlOp::kSet && elem.children.size() == 2) {
        StepSetDestReads(elem.children[0], gp64, fp64, &input_state, expr_to_occ, collector,
                         &read_occs);
        StepExprReads(elem.children[1], gp64, fp64, &input_state, expr_to_occ, collector,
                      &read_occs);
      } else if (elem.op == RtlOp::kUse && !elem.children.empty()) {
        StepExprReads(elem.children[0], gp64, fp64, &input_state, expr_to_occ, collector,
                      &read_occs);
      } else if (elem.op == RtlOp::kClobber && !elem.children.empty() &&
                 elem.children[0].op == RtlOp::kMem) {
        StepSetDestReads(elem.children[0], gp64, fp64, &input_state, expr_to_occ, collector,
                         &read_occs);
      } else if (elem.op != RtlOp::kClobber && elem.op != RtlOp::kReturn) {
        StepExprReads(elem, gp64, fp64, &input_state, expr_to_occ, collector, &read_occs);
      }
    }
    *state = std::move(input_state);
    const ReachState pre_write_reach = *state;
    for (const RtlExpr& elem : pat.children) {
      if (elem.op == RtlOp::kClobber) {
        ApplyClobberTarget(elem, /*standalone_top_level=*/false, /*has_libcall_note=*/false, gp64,
                           fp64, state, occs, expr_to_occ, &write_occs);
      }
    }
    int parallel_set_count = 0;
    for (const RtlExpr& elem : pat.children) {
      if (elem.op == RtlOp::kSet && elem.children.size() == 2) {
        ++parallel_set_count;
      }
    }
    for (const RtlExpr& elem : pat.children) {
      if (elem.op == RtlOp::kSet && elem.children.size() == 2) {
        StepSetDestWrite(elem.children[0], /*is_call_return_dest=*/false, gp64, fp64, reg_notes,
                         active_libcall_clobbers, state, occs, expr_to_occ, collector, &write_occs);
        // Mirrors `flow.c:2506-2515` (`!dead_or_set_p`) for multi-`SET`
        // `PARALLEL`s (e.g., `divmodsi4` in-place quotient RMW) and `DImode`
        // `adddi3`/`subdi3` `PARALLEL`s (`config/mips/mips.md:407-540,
        // 1285-1369`): a non-unused hard-reg destination with no overlapping
        // `REG_DEAD` note was the same pre-`alter_reg` pseudo as any matching
        // input operand.
        const RtlExpr& elem_dst_reg =
            (elem.children[0].op == RtlOp::kSubreg && !elem.children[0].children.empty())
                ? elem.children[0].children[0]
                : elem.children[0];
        if (parallel_set_count >= 2 || elem_dst_reg.mode == RtlMachineMode::kDI) {
          UnifyInPlaceSetDestWithMatchingReads(elem, /*check_unused_arm=*/true, reg_notes,
                                               active_libcall_clobbers, gp64, fp64, pre_write_reach,
                                               occs, expr_to_occ, read_occs, collector);
        }
      }
    }
    if (kill_dead_hard_regs) {
      ApplyRegDeadNotesForUnwrittenWords(pat, reg_notes, gp64, fp64, state);
    }
    if (out_note_ctx != nullptr) {
      out_note_ctx->post_reach = *state;
      out_note_ctx->read_occs.assign(read_occs.begin(), read_occs.end());
      out_note_ctx->write_occs.assign(write_occs.begin(), write_occs.end());
    }
    return;
  }

  StepExprReads(pat, gp64, fp64, state, expr_to_occ, collector, &read_occs);
  if (kill_dead_hard_regs) {
    ApplyRegDeadNotesForUnwrittenWords(pat, reg_notes, gp64, fp64, state);
  }
  if (out_note_ctx != nullptr) {
    out_note_ctx->post_reach = *state;
    out_note_ctx->read_occs.assign(read_occs.begin(), read_occs.end());
    out_note_ctx->write_occs.assign(write_occs.begin(), write_occs.end());
  }
}

bool IsTrivialExitTailInsn(const RtlExpr& pat) {
  if (pat.op == RtlOp::kNote || pat.op == RtlOp::kUse || pat.op == RtlOp::kClobber ||
      pat.op == RtlOp::kReturn) {
    return true;
  }
  if (pat.op == RtlOp::kParallel && !pat.children.empty() && pat.children[0].op == RtlOp::kReturn) {
    return true;
  }
  return false;
}

int LookupPseudoForOcc(int occ_id, WebUnionFind* uf, const std::vector<bool>& pinned_occ,
                       const absl::flat_hash_map<int, WebComponentStats>& comp_stats) {
  if (occ_id < 0 || pinned_occ[occ_id]) {
    return -1;
  }
  const int root = uf->Find(occ_id);
  const auto it = comp_stats.find(root);
  if (it == comp_stats.end() || it->second.pseudo_regno < kFirstPseudoRegister) {
    return -1;
  }
  return it->second.pseudo_regno;
}

int LookupNotePseudoFromOccList(const RegWebSignature& sig, absl::Span<const int> occ_list,
                                const std::vector<RegOccurrence>& occs, WebUnionFind* uf,
                                const std::vector<bool>& pinned_occ,
                                const absl::flat_hash_map<int, WebComponentStats>& comp_stats) {
  for (int occ_id : occ_list) {
    if (occ_id >= 0 && occs[occ_id].sig == sig) {
      const int pseudo = LookupPseudoForOcc(occ_id, uf, pinned_occ, comp_stats);
      if (pseudo >= kFirstPseudoRegister) {
        return pseudo;
      }
    }
  }
  return -1;
}

int LookupNotePseudoFromReach(const RtlExpr& reg, bool gp64, bool fp64, const ReachState& reach,
                              const std::vector<RegOccurrence>& occs, WebUnionFind* uf,
                              const std::vector<bool>& pinned_occ,
                              const absl::flat_hash_map<int, WebComponentStats>& comp_stats,
                              const std::vector<int>* pun_output_reload_int_anchor = nullptr,
                              const std::vector<bool>* pun_output_reload_ambiguous = nullptr) {
  const RegWebSignature sig = MakeRegWebSignature(reg);
  const int r = reg.RegNo();
  const int span = std::max(1, MipsHardRegNregs(r, reg.mode, gp64, fp64));
  const int end_word = std::min(kFirstPseudoRegister, r + span);
  auto resolve_tok = [&](int tok) -> int {
    if (tok >= 0 && pinned_occ[tok] && pun_output_reload_int_anchor != nullptr &&
        pun_output_reload_ambiguous != nullptr && !(*pun_output_reload_ambiguous)[tok]) {
      const int anchor = (*pun_output_reload_int_anchor)[tok];
      if (anchor >= 0 && !pinned_occ[anchor] && occs[anchor].sig == sig) {
        return anchor;
      }
    }
    return tok;
  };
  for (int w = std::max(0, r); w < end_word; ++w) {
    for (int tok : reach.defs[w]) {
      const int rtok = resolve_tok(tok);
      if (rtok == kPinnedAbiToken || (rtok >= 0 && pinned_occ[rtok])) {
        return -1;
      }
    }
  }
  for (int w = std::max(0, r); w < end_word; ++w) {
    for (int tok : reach.defs[w]) {
      const int rtok = resolve_tok(tok);
      if (rtok >= 0 && occs[rtok].sig == sig) {
        const int pseudo = LookupPseudoForOcc(rtok, uf, pinned_occ, comp_stats);
        if (pseudo >= kFirstPseudoRegister) {
          return pseudo;
        }
      }
    }
  }
  return -1;
}

void RewritePatternAst(RtlExpr* expr, int outgoing_args_size,
                       const absl::flat_hash_map<const RtlExpr*, int>& expr_to_occ,
                       WebUnionFind* uf, const std::vector<bool>& pinned_occ,
                       const absl::flat_hash_map<int, WebComponentStats>& comp_stats,
                       const absl::flat_hash_map<int, int>& slot_to_pseudo) {
  const int occ_id = LookupOccId(*expr, expr_to_occ);
  if (occ_id >= 0) {
    const int pseudo = LookupPseudoForOcc(occ_id, uf, pinned_occ, comp_stats);
    if (pseudo >= kFirstPseudoRegister) {
      expr->SetRegNo(pseudo);
    }
    return;
  }

  if (!slot_to_pseudo.empty() && expr->op == RtlOp::kMem && expr->children.size() == 1) {
    const std::optional<int64_t> fp_off = ExtractFpRelativeOffset(expr->children[0]);
    if (fp_off.has_value()) {
      const int64_t rel_off = *fp_off - outgoing_args_size;
      if (rel_off >= 0) {
        const int slot_base =
            static_cast<int>((rel_off / kStackSlotAlignmentBytes) * kStackSlotAlignmentBytes);
        const auto it = slot_to_pseudo.find(slot_base);
        if (it != slot_to_pseudo.end()) {
          *expr = RtlExpr::MakeReg(expr->mode, it->second, expr->flags);
          return;
        }
      }
    }
  }

  for (RtlExpr& child : expr->children) {
    RewritePatternAst(&child, outgoing_args_size, expr_to_occ, uf, pinned_occ, comp_stats,
                      slot_to_pseudo);
  }
}

void RewriteNoteDatumExpr(RtlExpr* expr, RtlMachineMode note_kind, bool gp64, bool fp64,
                          bool fp_is_fixed, int outgoing_args_size, const InsnNoteContext& note_ctx,
                          const ReachState* retval_libcall_reach,
                          const ActiveLibcallNoteScope* active_libcall_scope,
                          const std::vector<RegOccurrence>& occs, WebUnionFind* uf,
                          const std::vector<bool>& pinned_occ,
                          const absl::flat_hash_map<int, WebComponentStats>& comp_stats,
                          const absl::flat_hash_map<int, int>& slot_to_pseudo,
                          const absl::btree_set<int64_t>* unelim_fp_note_offsets = nullptr,
                          const std::vector<int>* pun_output_reload_int_anchor = nullptr,
                          const std::vector<bool>* pun_output_reload_ambiguous = nullptr) {
  const bool is_cand_hr = IsCandidateHardRegNode(*expr, gp64, fp64, fp_is_fixed);
  if (is_cand_hr || (note_kind == RtlMachineMode::kRegUnused &&
                     IsStandaloneDeadClobberHardRegNode(*expr, gp64, fp64, fp_is_fixed))) {
    const RegWebSignature sig = MakeRegWebSignature(*expr);
    int pseudo = -1;
    if (note_kind == RtlMachineMode::kRegUnused) {
      pseudo =
          LookupNotePseudoFromOccList(sig, note_ctx.write_occs, occs, uf, pinned_occ, comp_stats);
      if (is_cand_hr && pseudo < kFirstPseudoRegister) {
        pseudo = LookupNotePseudoFromReach(*expr, gp64, fp64, note_ctx.post_reach, occs, uf,
                                           pinned_occ, comp_stats, pun_output_reload_int_anchor,
                                           pun_output_reload_ambiguous);
      }
    } else if (note_kind == RtlMachineMode::kRegInc) {
      pseudo =
          LookupNotePseudoFromOccList(sig, note_ctx.write_occs, occs, uf, pinned_occ, comp_stats);
      if (pseudo < kFirstPseudoRegister) {
        pseudo =
            LookupNotePseudoFromOccList(sig, note_ctx.read_occs, occs, uf, pinned_occ, comp_stats);
      }
    } else if ((note_kind == RtlMachineMode::kRegEqual || note_kind == RtlMachineMode::kRegEquiv) &&
               retval_libcall_reach != nullptr) {
      pseudo = LookupNotePseudoFromReach(*expr, gp64, fp64, *retval_libcall_reach, occs, uf,
                                         pinned_occ, comp_stats, pun_output_reload_int_anchor,
                                         pun_output_reload_ambiguous);
      if (pseudo < kFirstPseudoRegister) {
        pseudo = LookupNotePseudoFromReach(*expr, gp64, fp64, note_ctx.pre_reach, occs, uf,
                                           pinned_occ, comp_stats, pun_output_reload_int_anchor,
                                           pun_output_reload_ambiguous);
      }
    } else if (note_kind == RtlMachineMode::kRegNoConflict) {
      pseudo =
          LookupNotePseudoFromOccList(sig, note_ctx.read_occs, occs, uf, pinned_occ, comp_stats);
      if (pseudo < kFirstPseudoRegister ||
          (active_libcall_scope != nullptr && pseudo == active_libcall_scope->target_pseudo)) {
        const int cur_reach_pseudo = LookupNotePseudoFromReach(
            *expr, gp64, fp64, note_ctx.pre_reach, occs, uf, pinned_occ, comp_stats,
            pun_output_reload_int_anchor, pun_output_reload_ambiguous);
        if (cur_reach_pseudo >= kFirstPseudoRegister &&
            (active_libcall_scope == nullptr ||
             cur_reach_pseudo != active_libcall_scope->target_pseudo)) {
          pseudo = cur_reach_pseudo;
        } else if (active_libcall_scope != nullptr) {
          pseudo = LookupNotePseudoFromReach(
              *expr, gp64, fp64, active_libcall_scope->pre_reach, occs, uf, pinned_occ, comp_stats,
              pun_output_reload_int_anchor, pun_output_reload_ambiguous);
        } else {
          pseudo = cur_reach_pseudo;
        }
      }
    } else {
      pseudo =
          LookupNotePseudoFromOccList(sig, note_ctx.read_occs, occs, uf, pinned_occ, comp_stats);
      if (pseudo < kFirstPseudoRegister) {
        pseudo = LookupNotePseudoFromReach(*expr, gp64, fp64, note_ctx.pre_reach, occs, uf,
                                           pinned_occ, comp_stats, pun_output_reload_int_anchor,
                                           pun_output_reload_ambiguous);
      }
      // Mirrors `reload1.c:2309-2326` (`alter_reg`): `alter_reg` only mutates
      // `REGNO (regno_reg_rtx[i]) = reg_renumber[i] >= 0 ? reg_renumber[i] : i`
      // without changing `GET_MODE` or splitting a multi-word pseudo `REG_DEAD`
      // into a distinct partial-word hard register (`r + 1`). Never widen a
      // narrow partial-word `REG_DEAD` (e.g., `(reg:SI 3 v1)` or `(reg:SF 35 $f3)`)
      // into a multi-word pseudo `(reg:DI/DF p)`, as doing so unconditionally
      // violates `f_alter_reg(g_alter_reg(x)) == x`.
    }
    if (pseudo >= kFirstPseudoRegister) {
      expr->SetRegNo(pseudo);
    }
    return;
  }

  if (!slot_to_pseudo.empty() && expr->op == RtlOp::kMem && expr->children.size() == 1) {
    const std::optional<int64_t> fp_off = ExtractFpRelativeOffset(expr->children[0]);
    if (fp_off.has_value()) {
      const int64_t rel_off = *fp_off - outgoing_args_size;
      if (rel_off >= 0) {
        const int slot_base =
            static_cast<int>((rel_off / kStackSlotAlignmentBytes) * kStackSlotAlignmentBytes);
        const auto it = slot_to_pseudo.find(slot_base);
        if (it != slot_to_pseudo.end()) {
          *expr = RtlExpr::MakeReg(expr->mode, it->second, expr->flags);
          return;
        }
      }
    }
  }

  // Mirrors `reload1.c:3378-3381` (`eliminate_regs` skipped on `REG_NOTES` when
  // the insn pattern itself triggers no elimination): under `!fp_is_fixed`, a
  // `REG_EQUIV`/`REG_EQUAL (mem (+ (reg 30 $fp) off))` whose `off` matches an
  // eliminated `sp + off` stack access in the block (and no `$30 + off` mem)
  // refers to the uneliminated soft `FRAME_POINTER_REGNUM`, not a GPR pseudo
  // allocated to `$30`.
  if (!fp_is_fixed && unelim_fp_note_offsets != nullptr &&
      (note_kind == RtlMachineMode::kRegEquiv || note_kind == RtlMachineMode::kRegEqual) &&
      expr->op == RtlOp::kMem && expr->children.size() == 1) {
    if (const std::optional<int64_t> fp_off = ExtractFpRelativeOffset(expr->children[0]);
        fp_off.has_value() && unelim_fp_note_offsets->contains(*fp_off)) {
      return;
    }
  }

  for (RtlExpr& child : expr->children) {
    RewriteNoteDatumExpr(&child, note_kind, gp64, fp64, fp_is_fixed, outgoing_args_size, note_ctx,
                         retval_libcall_reach, active_libcall_scope, occs, uf, pinned_occ,
                         comp_stats, slot_to_pseudo, unelim_fp_note_offsets,
                         pun_output_reload_int_anchor, pun_output_reload_ambiguous);
  }
}

void RewriteSequenceSubInsnNotesChain(
    RtlExpr* chain, bool gp64, bool fp64, bool fp_is_fixed, int outgoing_args_size,
    const InsnNoteContext& note_ctx, const std::vector<RegOccurrence>& occs, WebUnionFind* uf,
    const std::vector<bool>& pinned_occ,
    const absl::flat_hash_map<int, WebComponentStats>& comp_stats,
    const absl::flat_hash_map<int, int>& slot_to_pseudo,
    const std::vector<int>* pun_output_reload_int_anchor = nullptr,
    const std::vector<bool>* pun_output_reload_ambiguous = nullptr) {
  if (chain->op == RtlOp::kExprList && chain->mode != RtlMachineMode::kNone &&
      !chain->children.empty()) {
    RewriteNoteDatumExpr(&chain->children[0], chain->mode, gp64, fp64, fp_is_fixed,
                         outgoing_args_size, note_ctx,
                         /*retval_libcall_reach=*/nullptr, /*active_libcall_scope=*/nullptr, occs,
                         uf, pinned_occ, comp_stats, slot_to_pseudo,
                         /*unelim_fp_note_offsets=*/nullptr, pun_output_reload_int_anchor,
                         pun_output_reload_ambiguous);
    if (chain->children.size() >= 2) {
      RewriteSequenceSubInsnNotesChain(&chain->children[1], gp64, fp64, fp_is_fixed,
                                       outgoing_args_size, note_ctx, occs, uf, pinned_occ,
                                       comp_stats, slot_to_pseudo, pun_output_reload_int_anchor,
                                       pun_output_reload_ambiguous);
    }
    return;
  }
  if (chain->op == RtlOp::kInsnList && chain->children.size() >= 2) {
    RewriteSequenceSubInsnNotesChain(&chain->children[1], gp64, fp64, fp_is_fixed,
                                     outgoing_args_size, note_ctx, occs, uf, pinned_occ, comp_stats,
                                     slot_to_pseudo, pun_output_reload_int_anchor,
                                     pun_output_reload_ambiguous);
  }
}

void PrecomputeO0ScopeUseFlags(const RtlControlFlowGraph& cfg,
                               const std::vector<std::vector<RtlPatternAndNotes>>& parsed_blocks,
                               const std::vector<std::vector<bool>>& is_exit_tail, int opt_level,
                               bool gp64, bool fp64,
                               std::vector<std::vector<uint8_t>>* is_o0_scope_start_use,
                               std::vector<std::vector<bool>>* suppress_exit_use_pin) {
  const size_t num_blocks = parsed_blocks.size();
  is_o0_scope_start_use->assign(num_blocks, {});
  suppress_exit_use_pin->assign(num_blocks, {});
  for (size_t b = 0; b < num_blocks; ++b) {
    (*is_o0_scope_start_use)[b].assign(parsed_blocks[b].size(), 0);
    (*suppress_exit_use_pin)[b].assign(parsed_blocks[b].size(), false);
  }
  std::array<bool, kFirstPseudoRegister> has_non_exit_top_use{};
  if (opt_level == 0) {
    for (size_t b = 0; b < num_blocks; ++b) {
      for (size_t i = 0; i < parsed_blocks[b].size(); ++i) {
        const RtlExpr& pat = parsed_blocks[b][i].pattern;
        if (!is_exit_tail[b][i] && pat.op == RtlOp::kUse && pat.children.size() == 1 &&
            pat.children[0].IsHardReg() && !pat.children[0].flags.integrated) {
          const int hr = pat.children[0].RegNo();
          if (hr >= 0 && hr < kFirstPseudoRegister) {
            has_non_exit_top_use[hr] = true;
          }
        }
      }
    }
  }

  auto expr_reads_word = [&](const auto& self, const RtlExpr& e, int w, bool in_set_dst) -> bool {
    if (e.op == RtlOp::kSet && e.children.size() == 2) {
      return self(self, e.children[1], w, false) || self(self, e.children[0], w, true);
    }
    if (e.op == RtlOp::kClobber) {
      if (!e.children.empty() && e.children[0].op == RtlOp::kMem) {
        return self(self, e.children[0], w, false);
      }
      return false;
    }
    if (in_set_dst) {
      if (e.op == RtlOp::kReg ||
          (e.op == RtlOp::kSubreg && !e.children.empty() && e.children[0].op == RtlOp::kReg)) {
        return false;
      }
    }
    if (e.op == RtlOp::kSubreg && !e.children.empty() && e.children[0].IsHardReg()) {
      const int r = e.children[0].RegNo();
      const int off = std::max(0, static_cast<int>(e.int_val));
      const int sub_span = std::max(1, MipsHardRegNregs(r + off, e.mode, gp64, fp64));
      return w >= r + off && w < r + off + sub_span;
    }
    if (e.IsHardReg() && !e.IsArgPointerReg()) {
      const int r = e.RegNo();
      const int sp = std::max(1, MipsHardRegNregs(r, e.mode, gp64, fp64));
      return w >= r && w < r + sp;
    }
    for (const RtlExpr& ch : e.children) {
      if (self(self, ch, w, false)) {
        return true;
      }
    }
    return false;
  };

  auto insn_writes_word = [&](const RtlExpr& pat, int w) -> bool {
    auto elem_writes = [&](const RtlExpr& el) -> bool {
      if (el.op != RtlOp::kSet && (el.op != RtlOp::kClobber || pat.op == RtlOp::kParallel)) {
        return false;
      }
      if (el.children.empty()) {
        return false;
      }
      const RtlExpr& d = el.children[0];
      if (d.op == RtlOp::kSubreg && !d.children.empty() && d.children[0].IsHardReg()) {
        const int r = d.children[0].RegNo();
        const int off = std::max(0, static_cast<int>(d.int_val));
        const int sub_span = std::max(1, MipsHardRegNregs(r + off, d.mode, gp64, fp64));
        return w >= r + off && w < r + off + sub_span;
      }
      if (d.IsHardReg() && !d.IsArgPointerReg() && !d.flags.integrated) {
        const int r = d.RegNo();
        const int sp = std::max(1, MipsHardRegNregs(r, d.mode, gp64, fp64));
        return w >= r && w < r + sp;
      }
      return false;
    };
    if (pat.op == RtlOp::kParallel) {
      for (const RtlExpr& ch : pat.children) {
        if (elem_writes(ch)) {
          return true;
        }
      }
      return false;
    }
    return elem_writes(pat);
  };

  auto call_fusage_reads_word = [&](size_t cb, size_t k, const RtlPatternAndNotes& kpn,
                                    int w) -> bool {
    if (!ContainsCallOp(kpn.pattern)) {
      return false;
    }
    auto check_list = [&](const std::vector<RtlExpr>& fusages) -> bool {
      for (const RtlExpr& fu : fusages) {
        if (fu.op == RtlOp::kUse && expr_reads_word(expr_reads_word, fu, w, false)) {
          return true;
        }
      }
      return false;
    };
    if (kpn.has_explicit_call_fusage) {
      return check_list(kpn.call_fusage);
    }
    if (kpn.pattern.op == RtlOp::kSequence && !kpn.pattern.children.empty() &&
        kpn.pattern.children[0].op == RtlOp::kCallInsn) {
      auto sub = RtlPatternAndNotes::FromSequenceSubInsn(kpn.pattern.children[0]);
      if (sub.ok() && sub->has_explicit_call_fusage) {
        return check_list(sub->call_fusage);
      }
    }
    if (cb < cfg.rpo_blocks.size() && k < cfg.rpo_blocks[cb].rtl_insns.size() &&
        cfg.rpo_blocks[cb].rtl_insns[k].has_explicit_call_fusage) {
      return check_list(cfg.rpo_blocks[cb].rtl_insns[k].call_fusage);
    }
    return false;
  };

  for (size_t b = 0; b < num_blocks; ++b) {
    for (size_t i = 0; i < parsed_blocks[b].size(); ++i) {
      const RtlExpr& pat = parsed_blocks[b][i].pattern;
      if (pat.op != RtlOp::kUse || pat.children.size() != 1 || !pat.children[0].IsHardReg() ||
          pat.children[0].IsArgPointerReg() || pat.children[0].flags.integrated) {
        continue;
      }
      const RtlExpr& ureg = pat.children[0];
      const int hr = ureg.RegNo();
      if (hr < 0 || hr >= kFirstPseudoRegister) {
        continue;
      }
      if (is_exit_tail[b][i]) {
        if (has_non_exit_top_use[hr]) {
          (*suppress_exit_use_pin)[b][i] = true;
        }
        continue;
      }
      const int span = std::max(1, MipsHardRegNregs(hr, ureg.mode, gp64, fp64));
      bool all_killed_before_read = true;
      for (int w = hr; w < std::min(kFirstPseudoRegister, hr + span); ++w) {
        bool word_killed = false;
        for (size_t k = i + 1; k < parsed_blocks[b].size(); ++k) {
          const RtlPatternAndNotes& kpn = parsed_blocks[b][k];
          if (kpn.pattern.op == RtlOp::kNote || kpn.pattern.op == RtlOp::kUse) {
            continue;
          }
          const bool reads_w = expr_reads_word(expr_reads_word, kpn.pattern, w, false) ||
                               call_fusage_reads_word(b, k, kpn, w);
          if (reads_w) {
            break;
          }
          if (insn_writes_word(kpn.pattern, w)) {
            word_killed = true;
            break;
          }
        }
        if (!word_killed) {
          all_killed_before_read = false;
          break;
        }
      }
      if (all_killed_before_read) {
        (*is_o0_scope_start_use)[b][i] = 1;
      } else if (opt_level == 0) {
        // Per `stmt.c:3498-3499`, `-O0` `OBEY_REGDECLS` scope-start `USE`s
        // (e.g. function-entry `SAVE_EXPR` or `register` decl `USE`s in `B0`)
        // can precede definitions located in downstream basic blocks.
        bool cross_block_ok = true;
        for (int w = hr; w < std::min(kFirstPseudoRegister, hr + span); ++w) {
          bool saw_write = false;
          bool read_before_write = false;
          std::vector<bool> visited(num_blocks, false);
          std::vector<std::pair<size_t, size_t>> queue = {{b, i + 1}};
          for (size_t head = 0; head < queue.size() && !read_before_write; ++head) {
            const auto [cb, start_k] = queue[head];
            bool killed_on_path = false;
            for (size_t k = start_k; k < parsed_blocks[cb].size(); ++k) {
              const RtlPatternAndNotes& kpn = parsed_blocks[cb][k];
              if (kpn.pattern.op == RtlOp::kNote || kpn.pattern.op == RtlOp::kUse) {
                continue;
              }
              const bool reads_w = expr_reads_word(expr_reads_word, kpn.pattern, w, false) ||
                                   call_fusage_reads_word(cb, k, kpn, w);
              if (reads_w) {
                read_before_write = true;
                break;
              }
              if (insn_writes_word(kpn.pattern, w)) {
                saw_write = true;
                killed_on_path = true;
                break;
              }
              if (ContainsCallOp(kpn.pattern) && IsCallUsedHardReg(w)) {
                killed_on_path = true;
                break;
              }
            }
            if (!killed_on_path && !read_before_write && cb < cfg.rpo_blocks.size()) {
              auto enqueue = [&](size_t succ) {
                if (succ < num_blocks && !visited[succ]) {
                  visited[succ] = true;
                  queue.push_back({succ, 0});
                }
              };
              for (size_t succ : cfg.rpo_blocks[cb].successors) enqueue(succ);
              for (size_t succ : cfg.rpo_blocks[cb].addr_vec_targets) enqueue(succ);
            }
          }
          if (read_before_write || !saw_write) {
            cross_block_ok = false;
            break;
          }
        }
        if (cross_block_ok) {
          (*is_o0_scope_start_use)[b][i] = 2;
        }
      }
    }
  }
}

void PrecomputePairedLibcallScopes(
    const std::vector<std::vector<RtlPatternAndNotes>>& parsed_blocks,
    const std::vector<RegOccurrence>& occs,
    const absl::flat_hash_map<const RtlExpr*, int>& expr_to_occ,
    std::vector<std::vector<bool>>* is_paired_libcall,
    std::vector<std::vector<bool>>* is_paired_retval) {
  const size_t num_blocks = parsed_blocks.size();
  is_paired_libcall->resize(num_blocks);
  is_paired_retval->resize(num_blocks);
  for (size_t b = 0; b < num_blocks; ++b) {
    const size_t n_insns = parsed_blocks[b].size();
    (*is_paired_libcall)[b].assign(n_insns, false);
    (*is_paired_retval)[b].assign(n_insns, false);
    struct PendingLibcall {
      size_t insn_idx = 0;
      int clobber_occ = -1;
    };
    struct UnpairedClobberSpan {
      size_t clobber_idx = 0;
      size_t limit_idx = 0;
      int clobber_occ = -1;
    };
    std::vector<PendingLibcall> pending;
    std::vector<UnpairedClobberSpan> unpaired_clobbers;
    for (size_t i = 0; i < n_insns; ++i) {
      const RtlPatternAndNotes& pn = parsed_blocks[b][i];
      if (HasRegNoteKind(pn, RtlMachineMode::kRegLibcall)) {
        pending.push_back(PendingLibcall{
            .insn_idx = i,
            .clobber_occ = ExtractStandaloneClobberTargetOccId(pn.pattern, expr_to_occ),
        });
      }
      bool has_call = false;
      pn.pattern.Visit([&](const RtlExpr& e) {
        if (e.op == RtlOp::kCall || e.op == RtlOp::kCallInsn) {
          has_call = true;
        }
      });
      if (has_call) {
        // Per `optabs.c:2485-2525` (`emit_no_conflict_block`) and `sched.c`
        // (`sched1`), a standalone `(clobber (reg:M P))` (`REG_LIBCALL`) of a
        // multi-word pseudo can be hoisted above an unrelated `CALL_INSN`, in
        // which case `global_alloc` allocates `P` to a callee-saved register.
        // Only flush call-clobbered standalone `CLOBBER`s across a call; keep
        // callee-saved ones pending so they pair with their post-call
        // `REG_RETVAL`.
        auto is_callee_saved_clobber = [&](int occ_id) {
          if (occ_id < 0) {
            return false;
          }
          const RegOccurrence& co = occs[occ_id];
          for (int w = 0; w < co.word_span; ++w) {
            if (IsCallUsedHardReg(co.sig.hard_regno + w)) {
              return false;
            }
          }
          return true;
        };
        for (const PendingLibcall& p : pending) {
          if (p.clobber_occ >= 0 && !is_callee_saved_clobber(p.clobber_occ)) {
            unpaired_clobbers.push_back(UnpairedClobberSpan{
                .clobber_idx = p.insn_idx,
                .limit_idx = i,
                .clobber_occ = p.clobber_occ,
            });
          }
        }
        pending.erase(std::remove_if(pending.begin(), pending.end(),
                                     [&](const PendingLibcall& p) {
                                       return p.clobber_occ >= 0 &&
                                              !is_callee_saved_clobber(p.clobber_occ);
                                     }),
                      pending.end());
      }
      if (HasRegNoteKind(pn, RtlMachineMode::kRegRetval)) {
        for (size_t rev = pending.size(); rev > 0; --rev) {
          const size_t pi = rev - 1;
          const PendingLibcall& top = pending[pi];
          if (top.clobber_occ >= 0) {
            bool matches_clobber_target = false;
            const RegWebSignature& clob_sig = occs[top.clobber_occ].sig;
            auto check_set = [&](const RtlExpr& s) {
              if (s.op == RtlOp::kSet && !s.children.empty()) {
                const RtlExpr* dst_node =
                    (s.children[0].op == RtlOp::kSubreg && !s.children[0].children.empty())
                        ? &s.children[0].children[0]
                        : &s.children[0];
                const int dst_occ = LookupOccId(*dst_node, expr_to_occ);
                if (dst_occ >= 0 && occs[dst_occ].sig.hard_regno == clob_sig.hard_regno &&
                    occs[dst_occ].sig.mode == clob_sig.mode) {
                  matches_clobber_target = true;
                }
              }
            };
            if (pn.pattern.op == RtlOp::kParallel) {
              for (const RtlExpr& sub : pn.pattern.children) {
                check_set(sub);
              }
            } else {
              check_set(pn.pattern);
            }
            if (!matches_clobber_target) {
              continue;
            }
          }
          (*is_paired_libcall)[b][top.insn_idx] = true;
          (*is_paired_retval)[b][i] = true;
          pending.erase(pending.begin() + static_cast<ptrdiff_t>(pi));
          break;
        }
      }
    }
    for (const PendingLibcall& p : pending) {
      if (p.clobber_occ >= 0) {
        unpaired_clobbers.push_back(UnpairedClobberSpan{
            .clobber_idx = p.insn_idx,
            .limit_idx = n_insns,
            .clobber_occ = p.clobber_occ,
        });
      }
    }
    for (const UnpairedClobberSpan& sp : unpaired_clobbers) {
      const RegWebSignature& clob_sig = occs[sp.clobber_occ].sig;
      if (clob_sig.mode != RtlMachineMode::kDi) {
        continue;
      }
      const int hr_hi = clob_sig.hard_regno;
      const int hr_lo = hr_hi + std::max(1, occs[sp.clobber_occ].word_span) - 1;
      auto expr_touches_pair = [&](const RtlExpr& e) {
        bool hit = false;
        e.Visit([&](const RtlExpr& n) {
          if (hit || !n.IsHardReg() || n.IsArgPointerReg()) return;
          const int r = n.RegNo();
          const int n_occ = LookupOccId(n, expr_to_occ);
          const int span =
              (n_occ >= 0)
                  ? std::max(1, occs[n_occ].word_span)
                  : ((n.mode == RtlMachineMode::kDi || n.mode == RtlMachineMode::kDf) ? 2 : 1);
          if (r <= hr_lo && r + span > hr_hi) {
            hit = true;
          }
        });
        return hit;
      };
      int word0_writes = 0;
      int word1_writes = 0;
      bool saw_word1_before_word0 = false;
      bool saw_const_zero_word0 = false;
      std::optional<size_t> last_subreg_idx;
      for (size_t k = sp.clobber_idx + 1; k < sp.limit_idx; ++k) {
        const RtlExpr& kpat = parsed_blocks[b][k].pattern;
        // Another standalone `(clobber (reg:DI hr))` or a non-`SUBREG` write /
        // full-`DImode` read of `hr..hr+1` terminates `sp.clobber_idx`'s
        // `emit_no_conflict_block` span (`optabs.c:2485-2526`, covering both
        // `extendsidi2` `[word1, word0]` and `rotldi3`/`rotrdi3` multi-write
        // word spans) so an earlier clobber cannot steal a later block's writes.
        if (kpat.op == RtlOp::kClobber && kpat.children.size() == 1 &&
            kpat.children[0].IsHardReg() && kpat.children[0].mode == RtlMachineMode::kDi &&
            kpat.children[0].RegNo() == hr_hi) {
          break;
        }
        if (kpat.IsSet() && kpat.SetDest().op == RtlOp::kSubreg &&
            !kpat.SetDest().children.empty()) {
          const int dst_occ = LookupOccId(kpat.SetDest().children[0], expr_to_occ);
          if (dst_occ >= 0 && occs[dst_occ].sig.hard_regno == hr_hi &&
              occs[dst_occ].sig.mode == RtlMachineMode::kDi) {
            if (kpat.SetDest().int_val == 1) {
              if (word0_writes == 0) saw_word1_before_word0 = true;
              ++word1_writes;
              last_subreg_idx = k;
            } else if (kpat.SetDest().int_val == 0) {
              if (kpat.SetSrc().IsConstInt() && kpat.SetSrc().IntVal() == 0) {
                saw_const_zero_word0 = true;
              }
              ++word0_writes;
              last_subreg_idx = k;
            }
            continue;
          }
        }
        if (kpat.IsSet() && expr_touches_pair(kpat.SetDest())) {
          break;
        }
        if (expr_touches_pair(kpat)) {
          bool reads_full_di = false;
          kpat.Visit([&](const RtlExpr& n) {
            if (n.IsHardReg() && !n.IsArgPointerReg() && n.mode == RtlMachineMode::kDi &&
                n.RegNo() == hr_hi) {
              reads_full_di = true;
            }
          });
          if (reads_full_di) {
            break;
          }
        }
      }
      // `optabs.c:2485-2526` + `sched.c`: in big-endian `zero_extendsidi2`,
      // `(set (subreg:SI (reg:DI P) 0) (const_int 0))` has no dependence on the
      // word-1 source and may be scheduled ahead of the word-1 write.
      const bool valid_extend_span = (word0_writes >= 1 && word1_writes >= 1 &&
                                      (saw_word1_before_word0 || saw_const_zero_word0));
      const bool valid_rotate_span = (word0_writes >= 2 && word1_writes >= 2);
      if ((valid_extend_span || valid_rotate_span) && last_subreg_idx.has_value() &&
          !(*is_paired_retval)[b][*last_subreg_idx]) {
        (*is_paired_libcall)[b][sp.clobber_idx] = true;
        (*is_paired_retval)[b][*last_subreg_idx] = true;
      }
    }
  }
}

void AssignUnoptimizedStackSlotPseudos(const RtlControlFlowGraph& allocated_cfg,
                                       const std::vector<RegOccurrence>& occs,
                                       const absl::flat_hash_map<int, StackSlotStats>& stack_slots,
                                       const absl::flat_hash_set<int>& invalidated_slots,
                                       int frame_size_bytes, int* next_pseudo,
                                       absl::flat_hash_map<int, int>* slot_to_pseudo,
                                       RtlControlFlowGraph* out) {
  absl::flat_hash_set<int> seen_hard_regs;
  for (int hr : allocated_cfg.sideband.saved_gpr_regnos) {
    seen_hard_regs.insert(hr);
  }
  for (int hr : allocated_cfg.sideband.saved_fpr_regnos) {
    seen_hard_regs.insert(hr);
  }
  for (const RegOccurrence& occ : occs) {
    for (int w = 0; w < occ.word_span; ++w) {
      seen_hard_regs.insert(occ.sig.hard_regno + w);
    }
  }
  bool all_saved_gprs_used = true;
  for (int hr = 16; hr <= 23; ++hr) {
    if (!seen_hard_regs.contains(hr)) {
      all_saved_gprs_used = false;
      break;
    }
  }
  bool all_saved_fprs_used = true;
  for (int hr = 52; hr <= 62; hr += 2) {
    if (!seen_hard_regs.contains(hr)) {
      all_saved_fprs_used = false;
      break;
    }
  }

  std::vector<int> valid_top_slot_bases;
  for (int slot_base = frame_size_bytes - kStackSlotAlignmentBytes; slot_base >= 0;
       slot_base -= kStackSlotAlignmentBytes) {
    if (invalidated_slots.contains(slot_base)) {
      break;
    }
    auto it = stack_slots.find(slot_base);
    if (it == stack_slots.end() || !it->second.valid || it->second.n_refs <= 0) {
      break;
    }
    if (it->second.mode == RtlMachineMode::kDF && !all_saved_fprs_used &&
        !it->second.has_entry_arg_store) {
      break;
    }
    if (it->second.mode == RtlMachineMode::kDI && !all_saved_gprs_used &&
        !it->second.has_entry_arg_store) {
      break;
    }
    valid_top_slot_bases.push_back(slot_base);
  }
  std::reverse(valid_top_slot_bases.begin(), valid_top_slot_bases.end());
  for (int slot_base : valid_top_slot_bases) {
    const StackSlotStats& st = stack_slots.at(slot_base);
    const int pseudo = (*next_pseudo)++;
    (*slot_to_pseudo)[slot_base] = pseudo;
    out->sideband.reg_renumber[pseudo] = -1;
    out->sideband.reg_n_refs[pseudo] = std::max(1, st.n_refs);
    out->sideband.reg_n_sets[pseudo] = st.n_sets;
    out->sideband.frame_size_bytes -= kStackSlotAlignmentBytes;
  }
}

void CoalesceO0ExhaustedCalleeSavedFprPseudos(
    std::vector<std::vector<RtlPatternAndNotes>>* all_blocks, RtlControlFlowGraph* out) {
  absl::flat_hash_map<int, RtlMachineMode> pseudo_widest_mode;
  for (const auto& blk : *all_blocks) {
    for (const RtlPatternAndNotes& pn : blk) {
      pn.pattern.Visit([&](const RtlExpr& n) {
        if (n.IsPseudoReg()) {
          auto it = pseudo_widest_mode.find(n.RegNo());
          if (it == pseudo_widest_mode.end() ||
              MipsModeByteSize(n.mode) > MipsModeByteSize(it->second)) {
            pseudo_widest_mode[n.RegNo()] = n.mode;
          }
        }
      });
    }
  }
  bool has_fp_in_callee_saved_gpr = false;
  for (const auto& [p, hr] : out->sideband.reg_renumber) {
    if (hr >= 16 && hr <= 23) {
      const auto it = pseudo_widest_mode.find(p);
      if (it != pseudo_widest_mode.end() &&
          (it->second == RtlMachineMode::kSf || it->second == RtlMachineMode::kDf)) {
        has_fp_in_callee_saved_gpr = true;
        break;
      }
    }
  }
  if (!has_fp_in_callee_saved_gpr) {
    return;
  }
  absl::flat_hash_map<int, int> canonical_for_hr;
  absl::flat_hash_map<int, int> remap;
  std::vector<int> pseudos;
  for (const auto& [p, hr] : out->sideband.reg_renumber) {
    if (hr >= 52 && hr < 64) {
      pseudos.push_back(p);
    }
  }
  std::sort(pseudos.begin(), pseudos.end());
  for (int p : pseudos) {
    const int hr = out->sideband.reg_renumber.at(p);
    auto [it, inserted] = canonical_for_hr.emplace(hr, p);
    if (!inserted) {
      remap[p] = it->second;
    }
  }
  if (remap.empty()) {
    return;
  }
  for (auto& blk : *all_blocks) {
    for (RtlPatternAndNotes& pn : blk) {
      pn.RewriteRegs([&](RtlExpr& r) {
        if (r.IsPseudoReg()) {
          if (auto it = remap.find(r.RegNo()); it != remap.end()) {
            r.SetRegNo(it->second);
          }
        }
      });
    }
  }
  for (const auto& [dead_p, _] : remap) {
    out->sideband.reg_renumber.erase(dead_p);
  }
}

void CompactAndRefreshPreAlterSideband(int first_pseudo_regno, int input_max_regno, int opt_level,
                                       const absl::btree_map<int, int>& pun_n_sets,
                                       std::vector<std::vector<RtlPatternAndNotes>>* all_blocks,
                                       RtlControlFlowGraph* out) {
  std::vector<int> existing_pseudos;
  existing_pseudos.reserve(out->sideband.reg_renumber.size());
  for (const auto& [p, _] : out->sideband.reg_renumber) {
    if (p >= first_pseudo_regno) {
      existing_pseudos.push_back(p);
    }
  }
  std::sort(existing_pseudos.begin(), existing_pseudos.end(), [&](int a, int b) {
    if (opt_level == 0) {
      const int ha = out->sideband.reg_renumber.at(a);
      const int hb = out->sideband.reg_renumber.at(b);
      const int ka = (ha < 0) ? 1000 : ha;
      const int kb = (hb < 0) ? 1000 : hb;
      if (ka != kb) {
        return ka < kb;
      }
    }
    return a < b;
  });

  absl::flat_hash_set<int> reserved_unowned_pseudos;
  auto collect_unowned = [&](const RtlExpr& expr) {
    expr.Visit([&](const RtlExpr& n) {
      if (n.IsPseudoReg() && n.RegNo() >= first_pseudo_regno &&
          !out->sideband.reg_renumber.contains(n.RegNo())) {
        reserved_unowned_pseudos.insert(n.RegNo());
      }
    });
  };
  for (const auto& blk : *all_blocks) {
    for (const RtlPatternAndNotes& pn : blk) {
      collect_unowned(pn.pattern);
      for (const RtlRegNote& note : pn.reg_notes) {
        if (note.list_op == RtlOp::kExprList) {
          collect_unowned(note.datum);
        }
      }
      for (const RtlExpr& fu : pn.call_fusage) {
        collect_unowned(fu);
      }
    }
  }
  if (out->sideband.epilogue_delay_pattern.has_value() &&
      !out->sideband.epilogue_delay_pattern->empty()) {
    if (auto ep = ParsePatternAndNotes(*out->sideband.epilogue_delay_pattern); ep.ok()) {
      collect_unowned(ep->pattern);
      for (const RtlRegNote& note : ep->reg_notes) {
        if (note.list_op == RtlOp::kExprList) {
          collect_unowned(note.datum);
        }
      }
    }
  }

  // Mirrors `emit-rtl.c:515-518` (`gen_reg_rtx`) + `reload1.c:657-658, 2309`
  // (`alter_reg`): at `-O1+`, each distinct non-prologue hard-reg stack spill
  // store `(set (mem [sp/fp+off]) (reg hr))` left pinned by `InvertAlterReg`
  // corresponds to a spilled pseudo that existed at that RPO site before
  // `reload`. Reserve one gap regno at its first store site so `InvertReload`
  // can place a re-attached reconstructed pseudo into its original RPO slot
  // without renaming any `pre_alter` pseudo.
  std::vector<std::pair<size_t, size_t>> pinned_spill_store_sites;
  absl::btree_map<int, std::pair<size_t, size_t>> pseudo_first_pos;
  if (opt_level > 0 && out->sideband.frame_size_bytes > 0) {
    absl::btree_set<int> prologue_saved(out->sideband.saved_gpr_regnos.begin(),
                                        out->sideband.saved_gpr_regnos.end());
    prologue_saved.insert(out->sideband.saved_fpr_regnos.begin(),
                          out->sideband.saved_fpr_regnos.end());
    const int stack_base = out->sideband.frame_pointer_needed ? 30 : 29;
    absl::btree_set<int64_t> seen_offs;
    for (size_t b = 0; b < all_blocks->size(); ++b) {
      for (size_t i = 0; i < (*all_blocks)[b].size(); ++i) {
        const RtlExpr& pat = (*all_blocks)[b][i].pattern;
        pat.Visit([&](const RtlExpr& n) {
          if (n.IsPseudoReg() && n.RegNo() >= first_pseudo_regno &&
              out->sideband.reg_renumber.contains(n.RegNo())) {
            pseudo_first_pos.try_emplace(n.RegNo(), std::make_pair(b, i));
          }
        });
        if (!pat.IsSet() || !pat.SetDest().IsMem() || pat.SetDest().children.empty() ||
            pat.SetDest().flags.volatil || pat.SetDest().flags.in_struct ||
            !pat.SetSrc().IsHardReg() || pat.SetSrc().flags.integrated) {
          continue;
        }
        const int src_hr = pat.SetSrc().RegNo();
        if (src_hr < 2 || src_hr == 28 || src_hr == 29 || src_hr == 31 ||
            (out->sideband.frame_pointer_needed && src_hr == 30) ||
            (b == 0 && prologue_saved.contains(src_hr))) {
          continue;
        }
        const RtlExpr& addr = pat.SetDest().children[0];
        int64_t off = -1;
        if (addr.IsHardReg() && addr.RegNo() == stack_base) {
          off = 0;
        } else if (addr.op == RtlOp::kPlus && addr.children.size() == 2 &&
                   addr.children[0].IsHardReg() && addr.children[0].RegNo() == stack_base &&
                   addr.children[1].IsConstInt()) {
          off = addr.children[1].int_val;
        }
        if (off >= out->sideband.outgoing_args_size &&
            off < out->sideband.outgoing_args_size + out->sideband.frame_size_bytes &&
            seen_offs.insert(off).second) {
          pinned_spill_store_sites.emplace_back(b, i);
        }
      }
    }
  }

  absl::flat_hash_map<int, int> renumber_map;
  int next_p = first_pseudo_regno;
  size_t spill_site_idx = 0;
  bool any_renamed = false;
  for (int old_p : existing_pseudos) {
    if (!pinned_spill_store_sites.empty()) {
      if (const auto pit = pseudo_first_pos.find(old_p); pit != pseudo_first_pos.end()) {
        while (spill_site_idx < pinned_spill_store_sites.size() &&
               pinned_spill_store_sites[spill_site_idx] < pit->second) {
          if (next_p > first_pseudo_regno) ++next_p;
          ++spill_site_idx;
        }
      } else {
        while (spill_site_idx < pinned_spill_store_sites.size()) {
          if (next_p > first_pseudo_regno) ++next_p;
          ++spill_site_idx;
        }
      }
    }
    while (reserved_unowned_pseudos.contains(next_p)) {
      ++next_p;
    }
    const int new_p = next_p++;
    renumber_map[old_p] = new_p;
    if (new_p != old_p) {
      any_renamed = true;
    }
  }

  if (any_renamed) {
    absl::flat_hash_map<int, int> new_reg_renumber;
    for (const auto& [p, hr] : out->sideband.reg_renumber) {
      auto it = renumber_map.find(p);
      new_reg_renumber[(it != renumber_map.end()) ? it->second : p] = hr;
    }
    out->sideband.reg_renumber = std::move(new_reg_renumber);

    auto rewrite_p = [&](RtlExpr& r) {
      if (r.IsPseudoReg()) {
        if (auto it = renumber_map.find(r.RegNo()); it != renumber_map.end()) {
          r.SetRegNo(it->second);
        }
      }
    };
    for (auto& blk : *all_blocks) {
      for (RtlPatternAndNotes& pn : blk) {
        pn.RewriteRegs(rewrite_p);
      }
    }
    if (out->sideband.epilogue_delay_pattern.has_value() &&
        !out->sideband.epilogue_delay_pattern->empty()) {
      if (auto ep = ParsePatternAndNotes(*out->sideband.epilogue_delay_pattern); ep.ok()) {
        ep->RewriteRegs(rewrite_p);
        out->sideband.epilogue_delay_pattern = ep->ToGccPrintRtlString();
      }
    }
  }

  out->sideband.reg_n_refs.clear();
  out->sideband.reg_n_sets.clear();
  int max_seen = std::max(kFirstPseudoRegister - 1, next_p - 1);
  for (const auto& [p, _] : out->sideband.reg_renumber) {
    max_seen = std::max(max_seen, p);
  }

  auto scan_pattern = [&](const RtlExpr& root, int weight,
                          absl::Span<const RtlRegNote> insn_notes) {
    const bool is_standalone_clobber = (root.op == RtlOp::kClobber);
    const bool standalone_clobber_has_reg_unused =
        is_standalone_clobber &&
        std::any_of(insn_notes.begin(), insn_notes.end(), [](const RtlRegNote& n) {
          return n.list_op == RtlOp::kExprList && n.kind == RtlMachineMode::kRegUnused;
        });
    auto walk = [&](const auto& self, const RtlExpr& e, bool in_dst) -> void {
      if (e.op == RtlOp::kSet && e.children.size() >= 2) {
        self(self, e.children[0], true);
        for (size_t k = 1; k < e.children.size(); ++k) {
          self(self, e.children[k], false);
        }
        return;
      }
      if (e.op == RtlOp::kClobber) {
        if (!e.children.empty()) {
          if (e.children[0].op == RtlOp::kMem) {
            self(self, e.children[0], false);
          } else {
            const RtlExpr* t = &e.children[0];
            while (t->op == RtlOp::kSubreg && !t->children.empty()) {
              t = &t->children[0];
            }
            // Mirrors `flow.c:1916-1917, 2065, 2099-2101`: count non-standalone
            // `PARALLEL` clobbers, `-O0` clobbers, and standalone dead
            // `REG_UNUSED` clobbers lifted by `IsStandaloneDeadHardClobberInsn`.
            if (t->IsPseudoReg() &&
                (!is_standalone_clobber || opt_level == 0 || standalone_clobber_has_reg_unused)) {
              out->sideband.reg_n_sets[t->RegNo()] += 1;
              max_seen = std::max(max_seen, t->RegNo());
            }
          }
        }
        return;
      }
      if (in_dst &&
          (e.op == RtlOp::kZeroExtract || e.op == RtlOp::kSignExtract ||
           e.op == RtlOp::kStrictLowPart) &&
          !e.children.empty()) {
        self(self, e.children[0], true);
        for (size_t k = 1; k < e.children.size(); ++k) {
          self(self, e.children[k], false);
        }
        return;
      }
      if (in_dst && e.op == RtlOp::kSubreg && !e.children.empty() && e.children[0].IsPseudoReg()) {
        const int p = e.children[0].RegNo();
        out->sideband.reg_n_refs[p] += weight;
        out->sideband.reg_n_sets[p] += 1;
        max_seen = std::max(max_seen, p);
        return;
      }
      if (e.IsPseudoReg()) {
        const int p = e.RegNo();
        out->sideband.reg_n_refs[p] += weight;
        if (in_dst) {
          out->sideband.reg_n_sets[p] += 1;
        }
        max_seen = std::max(max_seen, p);
        return;
      }
      for (const RtlExpr& ch : e.children) {
        self(self, ch, false);
      }
    };
    if (root.op == RtlOp::kSequence) {
      for (const RtlExpr& sub : root.children) {
        if (!sub.children.empty()) {
          walk(walk, sub.children[0], false);
        }
      }
    } else {
      walk(walk, root, false);
    }
  };

  int loop_depth = 1;
  absl::btree_map<int, int> dead_note_pseudo_weight;
  for (size_t b = 0; b < all_blocks->size(); ++b) {
    RtlBasicBlock& blk = out->rpo_blocks[b];
    for (size_t i = 0; i < (*all_blocks)[b].size(); ++i) {
      if (auto lk = ExtractLoopNoteKind(blk, i, (*all_blocks)[b][i].pattern); lk.has_value()) {
        if (*lk == RtlLoopNoteKind::kLoopBeg) {
          ++loop_depth;
        } else if (*lk == RtlLoopNoteKind::kLoopEnd) {
          loop_depth = std::max(1, loop_depth - 1);
        }
      }
      const int w = (opt_level > 0) ? loop_depth : 1;
      scan_pattern((*all_blocks)[b][i].pattern, w, (*all_blocks)[b][i].reg_notes);
      for (const RtlExpr& fu : (*all_blocks)[b][i].call_fusage) {
        scan_pattern(fu, w, {});
      }
      const RtlPatternAndNotes& pn = (*all_blocks)[b][i];
      if (opt_level > 0) {
        for (const RtlRegNote& note : pn.reg_notes) {
          if (note.kind == RtlMachineMode::kRegDead && note.list_op == RtlOp::kExprList &&
              note.datum.IsPseudoReg()) {
            dead_note_pseudo_weight.try_emplace(note.datum.RegNo(), w);
          }
        }
      }
      blk.instructions[i] = FormatGccPrintRtlPatternAndNotes(
          pn.pattern, pn.reg_notes, pn.bracketed_notes, /*call_fusage=*/{});
    }
    blk.SyncRtlInsnsFromInstructions();
    for (size_t i = 0; i < blk.rtl_insns.size() && i < (*all_blocks)[b].size(); ++i) {
      if ((*all_blocks)[b][i].has_explicit_call_fusage &&
          !blk.rtl_insns[i].has_explicit_call_fusage) {
        blk.rtl_insns[i].has_explicit_call_fusage = true;
        blk.rtl_insns[i].call_fusage = (*all_blocks)[b][i].call_fusage;
      }
    }
  }
  if (out->sideband.epilogue_delay_pattern.has_value() &&
      !out->sideband.epilogue_delay_pattern->empty()) {
    if (auto ep = ParsePatternAndNotes(*out->sideband.epilogue_delay_pattern); ep.ok()) {
      scan_pattern(ep->pattern, 1, ep->reg_notes);
    }
  }
  if (opt_level > 0 && !dead_note_pseudo_weight.empty()) {
    // Mirrors `reload1.c:6970-6974` (`delete_output_reload`): `flow`'s pre-reload
    // `reg_n_sets` (1) and `reg_n_refs` (`2 * weight`) survive on an orphan
    // `REG_DEAD` pseudo even after `reload` replaced both pattern occurrences.
    for (const auto& [p, w] : dead_note_pseudo_weight) {
      if (out->sideband.reg_renumber.contains(p) && out->sideband.reg_n_sets[p] == 0 &&
          out->sideband.reg_n_refs[p] == 0) {
        out->sideband.reg_n_sets[p] = 1;
        out->sideband.reg_n_refs[p] = std::max(2, 2 * w);
        max_seen = std::max(max_seen, p);
      }
    }
  }
  if (opt_level == 0) {
    // At `-O0`, `cleanup_subreg_operands` inside `reload()` (`reload1.c:2058`)
    // lowers `(set (subreg:SI (reg:DI p) 0/1) ...)` into bare `SImode` writes
    // without re-running `reg_scan`, leaving `reg_n_sets[p]` populated with the
    // pre-`alter_subreg` subword write count even when `p` only survives on
    // whole-register `(use (reg:DI p))` markers in `pre_alter`.
    absl::flat_hash_map<int, RtlMachineMode> pseudo_mode;
    for (const auto& blk : *all_blocks) {
      for (const RtlPatternAndNotes& pn : blk) {
        pn.pattern.Visit([&](const RtlExpr& n) {
          if (n.IsPseudoReg() &&
              MipsModeByteSize(n.mode) > MipsModeByteSize(pseudo_mode[n.RegNo()])) {
            pseudo_mode[n.RegNo()] = n.mode;
          }
        });
      }
    }
    for (const auto& entry : out->sideband.reg_renumber) {
      const int p = entry.first;
      const int hr = entry.second;
      if (hr < 0 || out->sideband.reg_n_sets[p] > 0) {
        continue;
      }
      const auto mit = pseudo_mode.find(p);
      if (mit == pseudo_mode.end() || MipsModeByteSize(mit->second) <= 1) {
        continue;
      }
      const int span = std::max(1, MipsModeByteSize(mit->second) / 4);
      int subword_sets = 0;
      for (const auto& blk : *all_blocks) {
        for (const RtlPatternAndNotes& pn : blk) {
          auto check_set = [&](const RtlExpr& s) {
            if (!s.IsSet() || !s.SetDest().IsReg() ||
                MipsModeByteSize(s.SetDest().mode) >= MipsModeByteSize(mit->second)) {
              return;
            }
            const int d_reg = s.SetDest().RegNo();
            int d_hr = d_reg;
            if (d_reg >= kFirstPseudoRegister) {
              const auto rit = out->sideband.reg_renumber.find(d_reg);
              d_hr = (rit != out->sideband.reg_renumber.end()) ? rit->second : -1;
            }
            if (d_hr >= hr && d_hr < hr + span) {
              ++subword_sets;
            }
          };
          if (pn.pattern.op == RtlOp::kParallel) {
            for (const RtlExpr& ch : pn.pattern.children) {
              check_set(ch);
            }
          } else {
            check_set(pn.pattern);
          }
        }
      }
      if (subword_sets > 0) {
        out->sideband.reg_n_sets[p] = subword_sets;
      }
    }
  } else {
    // Mirrors `reload.c:1013-1025` (`push_reload`) + `reload1.c:2309-2326`
    // (`alter_reg`): apply exact reaching-defs-proven FP-ALU `mfc1`/`dmfc1`
    // output-reload set counts propagated from `AssignPseudosAndRewriteCfg`
    // through `PostProcessPreAlterCfg` onto the compacted pseudo numbers.
    for (const auto& [old_p, sets] : pun_n_sets) {
      if (sets <= 0) {
        continue;
      }
      int new_p = -1;
      if (const auto rit = renumber_map.find(old_p); rit != renumber_map.end()) {
        new_p = rit->second;
      } else if (old_p < first_pseudo_regno) {
        new_p = old_p;
      }
      if (new_p >= kFirstPseudoRegister && out->sideband.reg_renumber.contains(new_p)) {
        out->sideband.reg_n_sets[new_p] += sets;
      }
    }
  }
  for (const auto& [p, _] : out->sideband.reg_renumber) {
    out->sideband.reg_n_refs[p] = std::max(1, out->sideband.reg_n_refs[p]);
    out->sideband.reg_n_sets.try_emplace(p, 0);
  }
  if (out->sideband.reg_renumber.empty()) {
    bool any_pseudo_live_len = false;
    for (const auto& [r, len] : out->sideband.reg_live_length) {
      if (r >= kFirstPseudoRegister && len != 0) {
        any_pseudo_live_len = true;
        break;
      }
    }
    if (!any_pseudo_live_len) {
      out->sideband.reg_live_length.try_emplace(first_pseudo_regno, -1);
      out->sideband.basic_block_live_at_start.try_emplace(0);
    }
  }
  out->sideband.max_regno = std::max(input_max_regno, max_seen + 1);
}

bool CanDirectMoveMemAndHardReg(int hr, RtlMachineMode mode) {
  if (hr >= 1 && hr <= 31) {
    return true;
  }
  if (hr >= 32 && hr <= 63) {
    return mode == RtlMachineMode::kSF || mode == RtlMachineMode::kDF ||
           mode == RtlMachineMode::kSI || mode == RtlMachineMode::kDI;
  }
  return false;
}

// Identifies intra-block `caller-save` (`caller-save.c:insert_save_restore`)
// save/restore instructions in `allocated_cfg` via the deterministic
// `stack_frame_slot_classifier` so `InvertAlterReg` leaves their
// `regno_reg_rtx[hr]` operands as unflagged hard registers and preserves
// reaching-definition tokens across `CALL_INSN`s without pinning `/v` webs.
void PrecomputeCallerSavePairs(const RtlControlFlowGraph& allocated_cfg,
                               const ParsedCompilerFlags& compiler_flags, bool gp64, bool fp64,
                               const std::vector<std::vector<RtlPatternAndNotes>>& parsed_blocks,
                               std::vector<std::vector<int>>* cs_save_span,
                               std::vector<std::vector<int>>* cs_restore_span) {
  const CallerSaveMatchOptions opts{
      .frame_pointer_needed = allocated_cfg.sideband.frame_pointer_needed,
      .frame_size_bytes = allocated_cfg.sideband.frame_size_bytes,
      .outgoing_args_size = allocated_cfg.sideband.outgoing_args_size,
      .gp64 = gp64,
      .fp64 = fp64,
      .opt_caller_saves_enabled =
          (compiler_flags.opt_level > 0 && compiler_flags.flag_caller_saves),
  };
  CallerSaveCfgClassification cls = ClassifyCallerSavePairsAcrossCfg(parsed_blocks, opts);
  *cs_save_span = std::move(cls.save_span);
  *cs_restore_span = std::move(cls.restore_span);
}

// Demotes `reload`-introduced scratch registers back to physical hard registers
// (`regno_reg_rtx[hr]`) before RMW coalescing so `InvertAlterReg` produces the
// exact pre-`alter_reg` boundary expected by `SubfunctionId::kReload`.
struct ScratchCandStats {
  int def_count = 0;
  int use_count = 0;
  size_t first_block = 0;
  bool seen_block = false;
  bool multi_block = false;
  bool has_flags = false;
  bool blocked = false;
};

absl::flat_hash_map<int, ScratchCandStats> CollectScratchCandStats(
    const std::vector<std::vector<RtlPatternAndNotes>>& parsed_blocks,
    const RtlControlFlowGraph& out) {
  absl::flat_hash_map<int, ScratchCandStats> stats;
  auto record_reg = [&](const RtlExpr& r, size_t b, bool is_def, bool is_use, bool block_it) {
    if (!r.IsPseudoReg()) {
      return;
    }
    ScratchCandStats& st = stats[r.RegNo()];
    if (!st.seen_block) {
      st.seen_block = true;
      st.first_block = b;
    } else if (st.first_block != b) {
      st.multi_block = true;
    }
    if (is_def) {
      ++st.def_count;
    }
    if (is_use) {
      ++st.use_count;
    }
    if (r.flags.Any()) {
      st.has_flags = true;
    }
    if (block_it) {
      st.blocked = true;
    }
  };

  auto scan_expr = [&](const auto& self, const RtlExpr& e, size_t b, bool in_dst,
                       bool top_use_or_fusage) -> void {
    if (e.op == RtlOp::kSequence) {
      e.Visit([&](const RtlExpr& n) {
        if (n.IsPseudoReg()) {
          record_reg(n, b, false, false, /*block_it=*/true);
        }
      });
      return;
    }
    if (e.op == RtlOp::kUse) {
      for (const RtlExpr& ch : e.children) {
        self(self, ch, b, false, /*top_use_or_fusage=*/true);
      }
      return;
    }
    if (e.op == RtlOp::kClobber) {
      if (!e.children.empty()) {
        if (e.children[0].op == RtlOp::kMem) {
          self(self, e.children[0], b, false, top_use_or_fusage);
        } else {
          e.children[0].Visit([&](const RtlExpr& n) {
            if (n.IsPseudoReg()) {
              record_reg(n, b, true, false, /*block_it=*/true);
            }
          });
        }
      }
      return;
    }
    if (e.op == RtlOp::kSet && e.children.size() >= 2) {
      self(self, e.children[0], b, true, top_use_or_fusage);
      for (size_t k = 1; k < e.children.size(); ++k) {
        self(self, e.children[k], b, false, top_use_or_fusage);
      }
      return;
    }
    if (in_dst &&
        (e.op == RtlOp::kSubreg || e.op == RtlOp::kStrictLowPart || e.op == RtlOp::kZeroExtract ||
         e.op == RtlOp::kSignExtract) &&
        !e.children.empty()) {
      e.Visit([&](const RtlExpr& n) {
        if (n.IsPseudoReg()) {
          record_reg(n, b, true, true, /*block_it=*/true);
        }
      });
      return;
    }
    if (in_dst && e.op == RtlOp::kMem) {
      for (const RtlExpr& ch : e.children) {
        self(self, ch, b, false, top_use_or_fusage);
      }
      return;
    }
    if (e.IsPseudoReg()) {
      record_reg(e, b, in_dst, !in_dst, top_use_or_fusage);
      return;
    }
    for (const RtlExpr& ch : e.children) {
      self(self, ch, b, false, top_use_or_fusage);
    }
  };

  for (size_t b = 0; b < parsed_blocks.size(); ++b) {
    for (const RtlPatternAndNotes& pn : parsed_blocks[b]) {
      scan_expr(scan_expr, pn.pattern, b, false, false);
      for (const RtlExpr& fu : pn.call_fusage) {
        scan_expr(scan_expr, fu, b, false, true);
      }
      for (const RtlRegNote& note : pn.reg_notes) {
        if (note.list_op == RtlOp::kExprList && note.kind != RtlMachineMode::kRegDead &&
            note.kind != RtlMachineMode::kRegUnused) {
          note.datum.Visit([&](const RtlExpr& n) {
            if (n.IsPseudoReg()) {
              stats[n.RegNo()].blocked = true;
            }
          });
        }
      }
    }
  }
  if (out.sideband.epilogue_delay_pattern.has_value() &&
      !out.sideband.epilogue_delay_pattern->empty()) {
    if (auto ep = ParsePatternAndNotes(*out.sideband.epilogue_delay_pattern); ep.ok()) {
      ep->pattern.Visit([&](const RtlExpr& n) {
        if (n.IsPseudoReg()) {
          stats[n.RegNo()].blocked = true;
        }
      });
    }
  }
  return stats;
}

void DemoteInheritedSpillOutputFprScratches(
    bool gp64, bool fp64, const absl::flat_hash_map<int, ScratchCandStats>& stats,
    const absl::flat_hash_set<int>& proven_spill_output_scratches,
    const std::vector<std::vector<RtlPatternAndNotes>>& parsed_blocks,
    const RtlControlFlowGraph& out, absl::flat_hash_map<int, int>* demote_to_hr) {
  if (proven_spill_output_scratches.empty()) {
    return;
  }
  auto eff_hr = [&](const RtlExpr& r) -> int {
    if (r.op != RtlOp::kReg || r.IsArgPointerReg()) {
      return -1;
    }
    if (r.RegNo() < kFirstPseudoRegister) {
      return r.RegNo();
    }
    const auto it = out.sideband.reg_renumber.find(r.RegNo());
    return (it != out.sideband.reg_renumber.end()) ? it->second : -1;
  };
  auto has_only_dead_or_unused_notes = [](const RtlPatternAndNotes& pn) {
    for (const RtlRegNote& note : pn.reg_notes) {
      if (note.list_op != RtlOp::kExprList ||
          (note.kind != RtlMachineMode::kRegDead && note.kind != RtlMachineMode::kRegUnused)) {
        return false;
      }
    }
    return true;
  };
  auto has_reg_dead_for = [&](const RtlPatternAndNotes& pn, int p, int hr) {
    for (const RtlRegNote& note : pn.reg_notes) {
      if (note.list_op == RtlOp::kExprList && note.kind == RtlMachineMode::kRegDead &&
          note.datum.op == RtlOp::kReg && !note.datum.IsArgPointerReg() &&
          (note.datum.RegNo() == p || eff_hr(note.datum) == hr)) {
        return true;
      }
    }
    return false;
  };
  auto insn_touches_hr = [&](const RtlExpr& pat, int hr, int nw) {
    bool hit = false;
    pat.Visit([&](const RtlExpr& n) {
      if (hit || n.op != RtlOp::kReg || n.IsArgPointerReg()) {
        return;
      }
      const int nhr = eff_hr(n);
      if (nhr >= 0) {
        const int nnw = std::max(1, MipsHardRegNregs(nhr, n.mode, gp64, fp64));
        if (nhr < hr + nw && hr < nhr + nnw) {
          hit = true;
        }
      }
    });
    return hit;
  };
  auto is_barrier_or_branch_or_call = [](const RtlExpr& pat) {
    if (ContainsCallOp(pat) || pat.op == RtlOp::kReturn || pat.op == RtlOp::kCodeLabel ||
        pat.op == RtlOp::kBarrier || pat.op == RtlOp::kSequence) {
      return true;
    }
    const auto is_pc_set = [](const RtlExpr& s) {
      return s.IsSet() && s.SetDest().op == RtlOp::kPc;
    };
    if (is_pc_set(pat)) {
      return true;
    }
    if (pat.op == RtlOp::kParallel) {
      for (const RtlExpr& ch : pat.children) {
        if (ch.op == RtlOp::kReturn || is_pc_set(ch)) {
          return true;
        }
      }
    }
    return false;
  };

  for (size_t b = 0; b < parsed_blocks.size(); ++b) {
    const auto& blk = parsed_blocks[b];
    for (size_t i = 0; i + 1 < blk.size(); ++i) {
      const RtlPatternAndNotes& pn = blk[i];
      if (!pn.pattern.IsSet() || !has_only_dead_or_unused_notes(pn)) {
        continue;
      }
      const RtlExpr& dst = pn.pattern.SetDest();
      const RtlExpr& src = pn.pattern.SetSrc();
      if (!dst.IsPseudoReg() ||
          (dst.mode != RtlMachineMode::kSF && dst.mode != RtlMachineMode::kDF) ||
          !src.IsPseudoReg() || src.mode != dst.mode ||
          !proven_spill_output_scratches.contains(src.RegNo())) {
        continue;
      }
      const int p_in = dst.RegNo();
      const auto sit = stats.find(p_in);
      if (sit == stats.end() || sit->second.def_count != 1 || sit->second.use_count != 1 ||
          sit->second.multi_block || sit->second.first_block != b || sit->second.has_flags ||
          sit->second.blocked) {
        continue;
      }
      const auto rit = out.sideband.reg_renumber.find(p_in);
      if (rit == out.sideband.reg_renumber.end() || rit->second < 32 || rit->second > 63) {
        continue;
      }
      const int fpr_hr = rit->second;
      const int nw = std::max(1, MipsHardRegNregs(fpr_hr, dst.mode, gp64, fp64));
      for (size_t k = i + 1; k < blk.size(); ++k) {
        if (blk[k].pattern.ContainsReg(p_in)) {
          const RtlExpr& up = blk[k].pattern;
          if (up.IsSet() && up.SetDest().IsPseudoReg()) {
            const auto dit = demote_to_hr->find(up.SetDest().RegNo());
            if (dit != demote_to_hr->end() && dit->second == fpr_hr &&
                !has_reg_dead_for(blk[k], p_in, fpr_hr)) {
              (*demote_to_hr)[p_in] = fpr_hr;
            }
          }
          break;
        }
        if (is_barrier_or_branch_or_call(blk[k].pattern) ||
            insn_touches_hr(blk[k].pattern, fpr_hr, nw)) {
          break;
        }
      }
    }
  }
}

void CleanInvalidOrDuplicateRegDeadNotesOnInsn(RtlPatternAndNotes* pn, bool gp64);

// Rewrites demoted reload-scratch pseudos in `parsed_blocks` back to their
// physical hard registers, erases them from `reg_renumber`, and returns per-
// block, per-insn hard-register bitmasks of the demoted reload scratches so
// `ResolveLocalFalseCombineAndSuggPseudos` ignores post-`local_alloc` reload
// scratches (`toplev.c:3098-3142`, `local-alloc.c:1798, 1824`, `reload1.c:663`).
std::vector<std::vector<uint64_t>> ApplyDemotedReloadScratches(
    bool gp64, bool fp64, const absl::flat_hash_map<int, int>& demote_to_hr,
    std::vector<std::vector<RtlPatternAndNotes>>* parsed_blocks, RtlControlFlowGraph* out,
    absl::btree_map<int, int>* pun_n_sets) {
  std::vector<std::vector<uint64_t>> scratch_masks(parsed_blocks->size());
  for (size_t b = 0; b < parsed_blocks->size(); ++b) {
    scratch_masks[b].assign((*parsed_blocks)[b].size(), 0);
  }
  if (demote_to_hr.empty()) {
    return scratch_masks;
  }
  for (size_t b = 0; b < parsed_blocks->size(); ++b) {
    auto& blk = (*parsed_blocks)[b];
    for (size_t i = 0; i < blk.size(); ++i) {
      RtlPatternAndNotes& pn = blk[i];
      uint64_t insn_mask = 0;
      auto rewrite_demoted = [&](RtlExpr& r) {
        if (r.IsPseudoReg()) {
          if (const auto it = demote_to_hr.find(r.RegNo()); it != demote_to_hr.end()) {
            const int hr = it->second;
            if (hr >= 0 && hr < 64) {
              const int span = std::max(1, MipsHardRegNregs(hr, r.mode, gp64, fp64));
              for (int w = 0; w < span && hr + w < 64; ++w) {
                insn_mask |= (uint64_t{1} << (hr + w));
              }
            }
            r.SetRegNo(hr);
            if (hr == kFramePointerRegno) {
              r.str_val = "$fp";
            }
          }
        }
      };
      pn.RewriteRegs(rewrite_demoted);
      scratch_masks[b][i] = insn_mask;
      if (insn_mask != 0) {
        CleanInvalidOrDuplicateRegDeadNotesOnInsn(&pn, gp64);
      }
    }
  }
  for (const auto& [p, _] : demote_to_hr) {
    out->sideband.reg_renumber.erase(p);
    if (pun_n_sets != nullptr) {
      pun_n_sets->erase(p);
    }
  }
  return scratch_masks;
}

// Mirrors `reload1.c:2309-2420` (`alter_reg`) + `reload1.c:2941-2970`
// (`eliminate_regs` `case SUBREG` on big-endian MIPS): validates that all
// `(offset, mode)` accesses within an 8-byte stack bucket `slot_base` have a
// unique widest access `(wide_off, wide_mode)` with every narrower access
// landing at a valid big-endian `SUBREG` offset inside it.
bool ValidateSpillBucketAccesses(
    const absl::btree_set<std::pair<int64_t, RtlMachineMode>>& accesses, int64_t slot_base,
    bool gp64, bool require_bigend_wide, int64_t* wide_off_out, RtlMachineMode* wide_mode_out,
    bool* non_bigend_out) {
  if (accesses.empty()) {
    return false;
  }
  int wide_sz = 0;
  for (const auto& [off, mode] : accesses) {
    (void)off;
    wide_sz = std::max(wide_sz, std::max(1, MipsModeByteSize(mode)));
  }
  int wide_count = 0;
  int64_t wide_off = -1;
  RtlMachineMode wide_mode = RtlMachineMode::kNone;
  for (const auto& [off, mode] : accesses) {
    if (std::max(1, MipsModeByteSize(mode)) == wide_sz) {
      if (wide_count == 0) {
        ++wide_count;
        wide_off = off;
        wide_mode = mode;
      } else if (off != wide_off || !IsSameSizeScalarGpFpModePun(wide_mode, mode)) {
        return false;
      }
    }
  }
  if (wide_count != 1) {
    return false;
  }
  const bool is_bigend = (wide_off == slot_base + (8 - wide_sz));
  if (non_bigend_out != nullptr) {
    *non_bigend_out = !is_bigend;
  }
  if (!is_bigend && (require_bigend_wide || accesses.size() > 1)) {
    return false;
  }
  for (const auto& [off, mode] : accesses) {
    if (off == wide_off && (mode == wide_mode || IsSameSizeScalarGpFpModePun(wide_mode, mode))) {
      continue;
    }
    const int sub_sz = std::max(1, MipsModeByteSize(mode));
    if (!IsValidBigEndianReloadSubregOffset(wide_off, wide_sz, off, sub_sz, gp64)) {
      return false;
    }
  }
  if (wide_off_out != nullptr) {
    *wide_off_out = wide_off;
  }
  if (wide_mode_out != nullptr) {
    *wide_mode_out = wide_mode;
  }
  return true;
}

// Discovers proven 8-byte aligned big-endian `reload` stack-spill slots in
// `[min_off, frame_top)` while tagging caller-save slots. Per
// `reload1.c:658, 1446, 2253, 2941-2970, 3499`, `alter_reg` allocates 8-byte
// aligned spill slots both before `setup_save_areas` (initial unallocated
// pseudos) and after `setup_save_areas` (subsequent reload passes calling
// `spill_hard_reg`), and `eliminate_regs` may narrow wider spill slots (e.g.,
// `DImode`) via big-endian `SUBREG` offsets within the same 8-byte bucket.
absl::flat_hash_map<int64_t, RtlMachineMode> FindProvenReloadSpillSlots(
    const ParsedCompilerFlags& compiler_flags, bool gp64,
    const std::vector<std::vector<int>>& cs_save_span,
    const std::vector<std::vector<RtlPatternAndNotes>>& parsed_blocks,
    const RtlControlFlowGraph& out) {
  absl::flat_hash_map<int64_t, RtlMachineMode> proven_spill_offs;
  if (compiler_flags.opt_level <= 0 || out.sideband.frame_size_bytes <= 0 ||
      out.sideband.outgoing_args_size < 0) {
    return proven_spill_offs;
  }
  const int elim_reg = out.sideband.frame_pointer_needed ? kFramePointerRegno : 29;
  const int64_t min_off = out.sideband.outgoing_args_size;
  int64_t pre_cs_top = min_off + out.sideband.frame_size_bytes;
  if (((pre_cs_top - min_off) % 8) == 4) {
    bool odd_word_used = false;
    for (size_t b = 0; b < parsed_blocks.size() && !odd_word_used; ++b) {
      for (const RtlPatternAndNotes& pn : parsed_blocks[b]) {
        if (ExprOverlapsStackInterval(pn.pattern, elim_reg, pre_cs_top - 4, pre_cs_top)) {
          odd_word_used = true;
          break;
        }
        for (const RtlRegNote& n : pn.reg_notes) {
          if (n.list_op == RtlOp::kExprList &&
              ExprOverlapsStackInterval(n.datum, elim_reg, pre_cs_top - 4, pre_cs_top)) {
            odd_word_used = true;
            break;
          }
        }
      }
    }
    if (!odd_word_used) {
      pre_cs_top -= 4;
    }
  }

  const int64_t cand_bytes = pre_cs_top - min_off;
  if (cand_bytes < 8 || (cand_bytes % 8) != 0) {
    return proven_spill_offs;
  }
  const int num_slots = static_cast<int>(cand_bytes / 8);
  struct SlotInfo {
    bool invalidated = false;
    bool is_caller_save = false;
    bool has_access = false;
    bool has_store = false;
    bool has_load = false;
    bool has_live_note = false;
    RtlMachineMode mode = RtlMachineMode::kNone;
    int64_t exact_off = -1;
    absl::btree_set<std::pair<int64_t, RtlMachineMode>> accesses;
  };
  std::vector<SlotInfo> slots(num_slots);
  for (size_t b = 0; b < parsed_blocks.size(); ++b) {
    for (size_t i = 0; i < parsed_blocks[b].size(); ++i) {
      if (b < cs_save_span.size() && i < cs_save_span[b].size() && cs_save_span[b][i] > 0) {
        const RtlExpr& dst = parsed_blocks[b][i].pattern.SetDest();
        if (dst.op == RtlOp::kMem && dst.children.size() == 1) {
          if (const auto off = ExtractStackBaseOffset(dst.children[0], elim_reg);
              off.has_value() && *off >= min_off && *off < pre_cs_top) {
            const int sz = std::max(1, MipsModeByteSize(dst.mode));
            const int fs = static_cast<int>((*off - min_off) / 8);
            const int ls =
                static_cast<int>(std::min<int64_t>(num_slots - 1, (*off - min_off + sz - 1) / 8));
            for (int s = std::max(0, fs); s <= ls; ++s) {
              slots[s].is_caller_save = true;
            }
          }
        }
      }
    }
  }
  int min_escaped = num_slots;
  auto inspect_slot_expr = [&](const RtlExpr& root, bool in_note, bool is_live_note,
                               bool is_equiv_note) {
    auto walk = [&](const auto& self, const RtlExpr& e, bool in_addr, bool in_dst) -> void {
      if (e.op == RtlOp::kMem && e.children.size() == 1) {
        const auto off = ExtractStackBaseOffset(e.children[0], elim_reg);
        if (off.has_value() && *off >= min_off && *off < pre_cs_top) {
          const int sz = std::max(1, MipsModeByteSize(e.mode));
          const int64_t rel_lo = *off - min_off;
          const int64_t rel_hi = rel_lo + sz;
          const int fs = static_cast<int>(rel_lo / 8);
          const int ls = static_cast<int>(std::min<int64_t>(num_slots - 1, (rel_hi - 1) / 8));
          const bool is_fp_mode = (e.mode == RtlMachineMode::kSF || e.mode == RtlMachineMode::kDF);
          if ((is_equiv_note && !in_addr) || e.flags.volatil || e.flags.in_struct ||
              e.mode == RtlMachineMode::kBLK || sz > 8 || fs != ls ||
              (compiler_flags.flag_float_store && is_fp_mode)) {
            for (int s = std::max(0, fs); s <= ls; ++s) {
              slots[s].invalidated = true;
            }
            return;
          }
          SlotInfo& si = slots[fs];
          si.has_access = true;
          si.accesses.insert({*off, e.mode});
          if (is_live_note) {
            si.has_live_note = true;
          } else if (!in_note) {
            if (in_dst) {
              si.has_store = true;
            } else {
              si.has_load = true;
            }
          }
          return;
        }
        self(self, e.children[0], true, false);
        return;
      }
      if (!in_addr) {
        const auto off = ExtractStackBaseOffset(e, elim_reg);
        if (off.has_value() && *off >= min_off && *off < pre_cs_top) {
          const int s = static_cast<int>((*off - min_off) / 8);
          if (s >= 0 && s < num_slots) {
            slots[s].invalidated = true;
            min_escaped = std::min(min_escaped, s);
          }
          return;
        }
      }
      const bool pass_dst = in_dst && (e.op == RtlOp::kSubreg || e.op == RtlOp::kStrictLowPart ||
                                       e.op == RtlOp::kZeroExtract || e.op == RtlOp::kSignExtract);
      for (size_t ci = 0; ci < e.children.size(); ++ci) {
        self(self, e.children[ci], in_addr,
             e.op == RtlOp::kSet ? (ci == 0) : (pass_dst && ci == 0));
      }
    };
    walk(walk, root, false, false);
  };

  for (const auto& blk : parsed_blocks) {
    for (const RtlPatternAndNotes& pn : blk) {
      inspect_slot_expr(pn.pattern, false, false, false);
      for (const RtlRegNote& n : pn.reg_notes) {
        if (n.list_op == RtlOp::kExprList) {
          const bool live_n =
              (n.kind == RtlMachineMode::kRegDead || n.kind == RtlMachineMode::kRegUnused);
          // Mirrors `local-alloc.c:990-1055` (`update_equiv_regs`): any stack
          // `MEM` named in a `REG_EQUIV` note predated `reload1.c:658`
          // (`alter_reg`) and cannot be a reload spill slot.
          const bool equiv_n = (n.kind == RtlMachineMode::kRegEquiv);
          inspect_slot_expr(n.datum, true, live_n, equiv_n);
        }
      }
      for (const RtlExpr& fu : pn.call_fusage) {
        inspect_slot_expr(fu, false, false, false);
      }
    }
  }
  for (int s = 0; s < num_slots; ++s) {
    if (slots[s].has_access && !slots[s].invalidated && !slots[s].is_caller_save) {
      if (!ValidateSpillBucketAccesses(slots[s].accesses, min_off + 8 * int64_t{s}, gp64,
                                       /*require_bigend_wide=*/true, &slots[s].exact_off,
                                       &slots[s].mode, nullptr)) {
        slots[s].invalidated = true;
      }
    }
  }
  for (int s = min_escaped; s < num_slots; ++s) {
    if (slots[s].has_store && !slots[s].has_load && !slots[s].has_live_note) {
      slots[s].invalidated = true;
    }
  }
  int non_inv_begin = num_slots;
  while (non_inv_begin > 0 &&
         (!slots[non_inv_begin - 1].invalidated || slots[non_inv_begin - 1].is_caller_save)) {
    --non_inv_begin;
  }
  int first_spill = non_inv_begin;
  if (non_inv_begin > 0) {
    while (first_spill < num_slots && !slots[first_spill].has_access) {
      ++first_spill;
    }
  }
  for (int s = first_spill; s < num_slots; ++s) {
    if (slots[s].has_access && !slots[s].invalidated && !slots[s].is_caller_save) {
      proven_spill_offs[slots[s].exact_off] = slots[s].mode;
    }
  }
  // Mirrors `reload1.c:2362-2371, 2928-2934` (`alter_reg` / `eliminate_regs`):
  // an unmodified incoming-argument stack slot (`off >= pre_cs_top`) referenced
  // by a post-reload `(use (mem ...))` or `(REG_DEAD (mem ...))` and never named
  // in a `REG_EQUIV` note is a spilled `reg_equiv_mem` parameter whose subword
  // and full-width loads use reload spill registers.
  absl::btree_map<int64_t, RtlMachineMode> spilled_incoming_cands;
  absl::btree_set<int64_t> bad_incoming_offs;
  auto mark_bad_incoming = [&](int64_t off, int sz) {
    for (int64_t a = (off / 4) * 4; a < off + sz; a += 4) {
      bad_incoming_offs.insert(a);
    }
  };
  for (const auto& blk : parsed_blocks) {
    for (const RtlPatternAndNotes& pn : blk) {
      if (pn.pattern.op == RtlOp::kUse && pn.pattern.children.size() == 1 &&
          pn.pattern.children[0].op == RtlOp::kMem && !pn.pattern.children[0].flags.volatil &&
          !pn.pattern.children[0].flags.in_struct && pn.pattern.children[0].children.size() == 1) {
        if (const auto off = ExtractStackBaseOffset(pn.pattern.children[0].children[0], elim_reg);
            off.has_value() && *off >= pre_cs_top) {
          const RtlMachineMode m = pn.pattern.children[0].mode;
          auto it = spilled_incoming_cands.find(*off);
          if (it == spilled_incoming_cands.end() ||
              MipsModeByteSize(m) > MipsModeByteSize(it->second)) {
            spilled_incoming_cands[*off] = m;
          }
        }
      }
      if (pn.pattern.IsSet() && pn.pattern.SetDest().op == RtlOp::kMem &&
          pn.pattern.SetDest().children.size() == 1) {
        if (const auto off = ExtractStackBaseOffset(pn.pattern.SetDest().children[0], elim_reg);
            off.has_value() && *off >= pre_cs_top) {
          mark_bad_incoming(*off, std::max(1, MipsModeByteSize(pn.pattern.SetDest().mode)));
        }
      }
      for (const RtlRegNote& n : pn.reg_notes) {
        if (n.list_op != RtlOp::kExprList || n.datum.op != RtlOp::kMem ||
            n.datum.children.size() != 1) {
          continue;
        }
        const auto off = ExtractStackBaseOffset(n.datum.children[0], elim_reg);
        if (!off.has_value() || *off < pre_cs_top) continue;
        if (n.kind == RtlMachineMode::kRegEquiv) {
          mark_bad_incoming(*off, std::max(1, MipsModeByteSize(n.datum.mode)));
        } else if (n.kind == RtlMachineMode::kRegDead && !n.datum.flags.volatil &&
                   !n.datum.flags.in_struct) {
          auto it = spilled_incoming_cands.find(*off);
          if (it == spilled_incoming_cands.end() ||
              MipsModeByteSize(n.datum.mode) > MipsModeByteSize(it->second)) {
            spilled_incoming_cands[*off] = n.datum.mode;
          }
        }
      }
    }
  }
  for (const auto& [off, mode] : spilled_incoming_cands) {
    const int sz = std::max(1, MipsModeByteSize(mode));
    bool bad = false;
    for (int64_t a = (off / 4) * 4; a < off + sz; a += 4) {
      if (bad_incoming_offs.contains(a)) {
        bad = true;
        break;
      }
    }
    if (!bad) {
      proven_spill_offs[off] = mode;
    }
  }
  return proven_spill_offs;
}

// Mirrors `reload1.c:517-524, 566-573, 6475-6486, 6583` (`reg_equiv_constant`
// + `emit_reload_insns` + `reg_last_reload_reg`), `reload.c:2504-2508`
// (`find_reloads` constant substitution), and `local-alloc.c:1798-1820,
// 2092-2093`: demote single-block note-free rematerialized `const_double:SF/DF`
// input reloads into proven call-used FP spill regs whose consumers carry no
// `REG_DEAD` for the reload register, so `FoldReloadScratchesInSimBlock` folds
// them rather than leaving raw hard-reg operands that inject phantom
// `qty_phys_sugg` preferences.
void DemoteRematerializedConstDoubleScratches(
    bool gp64, bool fp64, const absl::flat_hash_map<int, ScratchCandStats>& stats,
    const std::vector<std::vector<RtlPatternAndNotes>>& parsed_blocks,
    const RtlControlFlowGraph& out, absl::flat_hash_map<int, int>* demote_to_hr) {
  absl::btree_set<int> proven_fp_spill_hrs;
  for (const auto& [p, hr] : *demote_to_hr) {
    if (hr >= 32 && hr < 52) {
      proven_fp_spill_hrs.insert(hr);
    }
  }
  if (proven_fp_spill_hrs.empty()) {
    return;
  }
  auto eff_hr = [&](const RtlExpr& r) -> int {
    if (r.op != RtlOp::kReg || r.IsArgPointerReg()) {
      return -1;
    }
    if (r.RegNo() < kFirstPseudoRegister) {
      return r.RegNo();
    }
    const auto it = out.sideband.reg_renumber.find(r.RegNo());
    return (it != out.sideband.reg_renumber.end()) ? it->second : -1;
  };
  auto is_barrier_or_branch_or_call = [](const RtlExpr& pat) -> bool {
    if (pat.op == RtlOp::kCall || pat.op == RtlOp::kAsmInput || pat.op == RtlOp::kAsmOperands ||
        pat.op == RtlOp::kUnspecVolatile) {
      return true;
    }
    if (pat.IsSet() && pat.SetDest().op == RtlOp::kPc) {
      return true;
    }
    if (pat.op == RtlOp::kParallel) {
      for (const RtlExpr& ch : pat.children) {
        if (ch.op == RtlOp::kCall || (ch.IsSet() && ch.SetSrc().op == RtlOp::kCall) ||
            (ch.IsSet() && ch.SetDest().op == RtlOp::kPc)) {
          return true;
        }
      }
    }
    return pat.IsSet() && pat.SetSrc().op == RtlOp::kCall;
  };
  auto insn_touches_hr = [&](const RtlExpr& pat, int hr, int nw) -> bool {
    bool hit = false;
    pat.Visit([&](const RtlExpr& n) {
      if (hit || n.op != RtlOp::kReg || n.IsArgPointerReg()) {
        return;
      }
      const int nhr = eff_hr(n);
      if (nhr < 0) {
        return;
      }
      const int nnw = std::max(1, MipsHardRegNregs(nhr, n.mode, gp64, fp64));
      if (nhr < hr + nw && hr < nhr + nnw) {
        hit = true;
      }
    });
    return hit;
  };
  auto has_reg_dead_for = [&](const RtlPatternAndNotes& pn, int regno, int hr) -> bool {
    for (const RtlRegNote& n : pn.reg_notes) {
      if (n.kind != RtlMachineMode::kRegDead || n.list_op != RtlOp::kExprList ||
          n.datum.op != RtlOp::kReg || n.datum.IsArgPointerReg()) {
        continue;
      }
      if (n.datum.RegNo() == regno || (hr >= 0 && eff_hr(n.datum) == hr)) {
        return true;
      }
    }
    return false;
  };
  for (size_t b = 0; b < parsed_blocks.size(); ++b) {
    if (b >= out.rpo_blocks.size()) {
      continue;
    }
    const auto& blk = parsed_blocks[b];
    for (size_t i = 0; i + 1 < blk.size(); ++i) {
      const RtlPatternAndNotes& pn = blk[i];
      if (!pn.reg_notes.empty() || !pn.pattern.IsSet()) {
        continue;
      }
      const RtlExpr& dst = pn.pattern.SetDest();
      const RtlExpr& src = pn.pattern.SetSrc();
      if (!dst.IsPseudoReg() || dst.flags.Any() || src.op != RtlOp::kConstDouble ||
          dst.mode != src.mode ||
          (dst.mode != RtlMachineMode::kSF && dst.mode != RtlMachineMode::kDF)) {
        continue;
      }
      const int p_cd = dst.RegNo();
      const auto sit = stats.find(p_cd);
      if (sit == stats.end() || sit->second.multi_block || sit->second.first_block != b ||
          sit->second.def_count != 1 || sit->second.use_count <= 0 || sit->second.has_flags ||
          sit->second.blocked || demote_to_hr->contains(p_cd)) {
        continue;
      }
      const auto rit = out.sideband.reg_renumber.find(p_cd);
      if (rit == out.sideband.reg_renumber.end() || !proven_fp_spill_hrs.contains(rit->second)) {
        continue;
      }
      const int cd_hr = rit->second;
      const int use_cnt = sit->second.use_count;
      const int nw = std::max(1, MipsHardRegNregs(cd_hr, dst.mode, gp64, fp64));
      int matched_uses = 0;
      bool valid = true;
      for (size_t k = i + 1; k < blk.size(); ++k) {
        if (blk[k].pattern.ContainsReg(p_cd)) {
          const RtlExpr& up = blk[k].pattern;
          const bool is_plain_copy_or_marker =
              up.op == RtlOp::kUse || up.op == RtlOp::kClobber ||
              (up.IsSet() && (up.SetSrc().op == RtlOp::kReg || up.SetSrc().op == RtlOp::kMem ||
                              up.SetDest().op == RtlOp::kMem));
          if (!is_plain_copy_or_marker && !is_barrier_or_branch_or_call(up) &&
              !has_reg_dead_for(blk[k], p_cd, cd_hr)) {
            int hits = 0;
            up.Visit([&](const RtlExpr& n) {
              if (n.IsPseudoReg() && n.RegNo() == p_cd) {
                ++hits;
              }
            });
            matched_uses += hits;
            if (matched_uses == use_cnt) {
              break;
            }
            continue;
          }
          valid = false;
          break;
        }
        if (is_barrier_or_branch_or_call(blk[k].pattern) ||
            insn_touches_hr(blk[k].pattern, cd_hr, nw)) {
          valid = false;
          break;
        }
      }
      if (valid && matched_uses == use_cnt) {
        (*demote_to_hr)[p_cd] = cd_hr;
      }
    }
  }
}

struct ScratchDemoteContext {
  const ParsedCompilerFlags& compiler_flags;
  bool gp64 = false;
  bool fp64 = false;
  const absl::flat_hash_map<int, ScratchCandStats>& stats;
  const RtlControlFlowGraph& out;

  int EffectiveHardReg(const RtlExpr& r) const {
    if (r.op != RtlOp::kReg || r.IsArgPointerReg()) {
      return -1;
    }
    if (r.RegNo() < kFirstPseudoRegister) {
      return r.RegNo();
    }
    const auto it = out.sideband.reg_renumber.find(r.RegNo());
    return (it != out.sideband.reg_renumber.end()) ? it->second : -1;
  }

  bool IsSingleBlockSingleDefScratch(int p, size_t b, int req_uses) const {
    const auto it = stats.find(p);
    if (it == stats.end()) {
      return false;
    }
    const ScratchCandStats& st = it->second;
    if (st.multi_block || st.first_block != b || st.def_count != 1 || st.has_flags || st.blocked ||
        st.use_count <= 0 || (req_uses >= 0 && st.use_count != req_uses)) {
      return false;
    }
    const auto rit = out.sideband.reg_renumber.find(p);
    return rit != out.sideband.reg_renumber.end() && rit->second >= 0 &&
           rit->second < kFirstPseudoRegister;
  }

  bool IsFallthroughSingleDefScratch(int p, size_t b) const {
    const auto it = stats.find(p);
    if (it == stats.end()) {
      return false;
    }
    const ScratchCandStats& st = it->second;
    if (!st.multi_block || st.first_block != b || st.def_count != 1 || st.has_flags || st.blocked ||
        st.use_count <= 0) {
      return false;
    }
    const auto rit = out.sideband.reg_renumber.find(p);
    return rit != out.sideband.reg_renumber.end() && rit->second >= 0 &&
           rit->second < kFirstPseudoRegister;
  }

  static bool HasRegDeadFor(const RtlPatternAndNotes& pn, int p, int hr) {
    for (const RtlRegNote& n : pn.reg_notes) {
      if (n.kind == RtlMachineMode::kRegDead && n.datum.op == RtlOp::kReg &&
          (n.datum.RegNo() == p || (hr >= 0 && n.datum.RegNo() == hr))) {
        return true;
      }
    }
    return false;
  }

  static bool HasOnlyDeadOrUnusedNotes(const RtlPatternAndNotes& pn) {
    for (const RtlRegNote& n : pn.reg_notes) {
      if (n.list_op == RtlOp::kExprList && n.kind != RtlMachineMode::kRegDead &&
          n.kind != RtlMachineMode::kRegUnused) {
        return false;
      }
    }
    return true;
  }

  bool InsnTouchesHardReg(const RtlExpr& pat, int hr, int nw, int ignore_pseudo = -1) const {
    bool hit = false;
    pat.Visit([&](const RtlExpr& n) {
      if (hit || n.op != RtlOp::kReg || n.IsArgPointerReg() ||
          (ignore_pseudo >= 0 && n.IsPseudoReg() && n.RegNo() == ignore_pseudo)) {
        return;
      }
      const int nhr = EffectiveHardReg(n);
      if (nhr >= 0) {
        const int nnw = std::max(1, MipsHardRegNregs(nhr, n.mode, gp64, fp64));
        if (nhr < hr + nw && hr < nhr + nnw) {
          hit = true;
        }
      }
    });
    return hit;
  }

  static bool IsBarrierOrBranchOrCall(const RtlExpr& pat) {
    if (ContainsCallOp(pat) || pat.op == RtlOp::kReturn || pat.op == RtlOp::kCodeLabel ||
        pat.op == RtlOp::kBarrier || pat.op == RtlOp::kSequence) {
      return true;
    }
    const auto is_pc_set = [](const RtlExpr& s) {
      return s.IsSet() && s.SetDest().op == RtlOp::kPc;
    };
    if (is_pc_set(pat)) {
      return true;
    }
    if (pat.op == RtlOp::kParallel) {
      for (const RtlExpr& ch : pat.children) {
        if (ch.op == RtlOp::kReturn || is_pc_set(ch)) {
          return true;
        }
      }
    }
    return false;
  }
};

// 1. `-O0` `mulsidi3` top-of-frame `$fp` 8-byte `DImode` spill scratches.
void DemoteO0Mulsidi3SpillScratches(const ScratchDemoteContext& ctx,
                                    const std::vector<std::vector<RtlPatternAndNotes>>& blocks,
                                    absl::flat_hash_map<int, int>* demote_to_hr) {
  if (ctx.compiler_flags.opt_level != 0 || !ctx.out.sideband.frame_pointer_needed ||
      ctx.out.sideband.outgoing_args_size < 0) {
    return;
  }
  const bool has_top_fp_off = (ctx.out.sideband.frame_size_bytes >= kStackSlotAlignmentBytes);
  const int64_t top_fp_off = static_cast<int64_t>(ctx.out.sideband.outgoing_args_size) +
                             ctx.out.sideband.frame_size_bytes - kStackSlotAlignmentBytes;
  auto match_top_di_spill_slot = [&](const RtlExpr& m) -> int {
    if (m.IsPseudoReg() && m.mode == RtlMachineMode::kDI) {
      const auto rit = ctx.out.sideband.reg_renumber.find(m.RegNo());
      if (rit != ctx.out.sideband.reg_renumber.end() && rit->second < 0) {
        return m.RegNo();
      }
    }
    if (!has_top_fp_off || m.op != RtlOp::kMem || m.flags.volatil ||
        m.mode != RtlMachineMode::kDI || m.children.size() != 1) {
      return -1;
    }
    const std::optional<int64_t> off = ExtractFpRelativeOffset(m.children[0]);
    return (off.has_value() && *off == top_fp_off) ? 0 : -1;
  };
  for (size_t b = 0; b < blocks.size(); ++b) {
    const auto& blk = blocks[b];
    for (size_t i = 0; i + 2 < blk.size(); ++i) {
      const RtlExpr& mpat = blk[i].pattern;
      if (mpat.op != RtlOp::kParallel || mpat.children.empty() || !mpat.children[0].IsSet() ||
          mpat.children[0].SetDest().mode != RtlMachineMode::kDI ||
          !mpat.children[0].SetDest().IsReg() || mpat.children[0].SetSrc().op != RtlOp::kMult) {
        continue;
      }
      const int mul_r = mpat.children[0].SetDest().RegNo();
      int cand_sec_p = -1;
      int spill_tag = -1;
      size_t store_end = 0;
      const RtlExpr& s1 = blk[i + 1].pattern;
      if (s1.IsSet() && s1.SetSrc().IsReg() && s1.SetSrc().RegNo() == mul_r) {
        const int tag = match_top_di_spill_slot(s1.SetDest());
        if (tag >= 0) {
          if (mul_r >= kFirstPseudoRegister) {
            cand_sec_p = mul_r;
          }
          spill_tag = tag;
          store_end = i + 1;
        }
      }
      if (store_end == 0 && i + 3 < blk.size() &&
          ctx.EffectiveHardReg(mpat.children[0].SetDest()) == 64 && s1.IsSet() &&
          s1.SetDest().IsPseudoReg() && s1.SetDest().mode == RtlMachineMode::kDI &&
          s1.SetSrc().IsReg() && s1.SetSrc().RegNo() == mul_r) {
        const int sec_p = s1.SetDest().RegNo();
        const RtlExpr& s2 = blk[i + 2].pattern;
        const int tag = s2.IsSet() ? match_top_di_spill_slot(s2.SetDest()) : -1;
        if (tag >= 0 && s2.SetSrc().IsPseudoReg() && s2.SetSrc().RegNo() == sec_p) {
          cand_sec_p = sec_p;
          spill_tag = tag;
          store_end = i + 2;
        }
      }
      if (store_end == 0) {
        continue;
      }
      for (size_t k = store_end + 1; k + 1 < blk.size(); ++k) {
        if (blk[k].pattern.IsSet() && blk[k].pattern.SetDest().IsReg() &&
            match_top_di_spill_slot(blk[k].pattern.SetSrc()) == spill_tag) {
          if (mul_r >= kFirstPseudoRegister &&
              ctx.IsSingleBlockSingleDefScratch(mul_r, b, /*req_uses=*/1)) {
            (*demote_to_hr)[mul_r] = ctx.out.sideband.reg_renumber.at(mul_r);
          }
          if (cand_sec_p >= kFirstPseudoRegister &&
              ctx.IsSingleBlockSingleDefScratch(cand_sec_p, b, /*req_uses=*/1)) {
            (*demote_to_hr)[cand_sec_p] = ctx.out.sideband.reg_renumber.at(cand_sec_p);
          }
          const RtlExpr& ldst = blk[k].pattern.SetDest();
          const RtlExpr& upat = blk[k + 1].pattern;
          const RtlExpr* u_set =
              upat.IsSet() ? &upat
              : (upat.op == RtlOp::kParallel && !upat.children.empty() && upat.children[0].IsSet())
                  ? &upat.children[0]
                  : nullptr;
          const bool rmw_same_hr =
              u_set != nullptr && u_set->SetDest().IsPseudoReg() && ldst.IsPseudoReg() &&
              ctx.EffectiveHardReg(u_set->SetDest()) == ctx.EffectiveHardReg(ldst);
          if (!rmw_same_hr && ldst.IsPseudoReg() &&
              ctx.IsSingleBlockSingleDefScratch(ldst.RegNo(), b, /*req_uses=*/1) &&
              upat.ContainsReg(ldst.RegNo())) {
            (*demote_to_hr)[ldst.RegNo()] = ctx.out.sideband.reg_renumber.at(ldst.RegNo());
          }
          break;
        }
      }
    }
  }
}

// 1b. `-O0` `HI`/`LO` (`64`/`65`) secondary-reload `$fp` spill scratches
// (`reload1.c:2363-2401, 3445-3508`, `config/mips/mips.h`
// `SECONDARY_OUTPUT_RELOAD_CLASS(MD_REGS) == GR_REGS`).
void DemoteO0MdSecondarySpillScratches(const ScratchDemoteContext& ctx,
                                       const std::vector<std::vector<RtlPatternAndNotes>>& blocks,
                                       absl::flat_hash_map<int, int>* demote_to_hr) {
  if (ctx.compiler_flags.opt_level != 0 || !ctx.out.sideband.frame_pointer_needed ||
      ctx.out.sideband.outgoing_args_size < 0 || ctx.out.sideband.frame_size_bytes <= 0) {
    return;
  }
  const int64_t frame_lo = ctx.out.sideband.outgoing_args_size;
  const int64_t frame_hi = frame_lo + ctx.out.sideband.frame_size_bytes;
  absl::btree_map<int64_t, RtlMachineMode> md_spill_fp_offs;

  for (size_t b = 0; b < blocks.size(); ++b) {
    const auto& blk = blocks[b];
    for (size_t i = 2; i < blk.size(); ++i) {
      const RtlExpr& st = blk[i].pattern;
      if (st.op != RtlOp::kSet || st.children.size() != 2 || st.children[0].op != RtlOp::kMem ||
          st.children[0].flags.volatil || st.children[0].children.size() != 1 ||
          !st.children[1].IsReg() || st.children[1].IsArgPointerReg()) {
        continue;
      }
      const RtlMachineMode m = st.children[0].mode;
      if ((m != RtlMachineMode::kSI && !(ctx.gp64 && m == RtlMachineMode::kDI)) ||
          st.children[1].mode != m) {
        continue;
      }
      const int store_r = st.children[1].RegNo();
      const int store_hr = ctx.EffectiveHardReg(st.children[1]);
      if (store_hr < 2 || store_hr >= 32) {
        continue;
      }
      const std::optional<int64_t> fp_off = ExtractFpRelativeOffset(st.children[0].children[0]);
      if (!fp_off.has_value() || *fp_off < frame_lo || *fp_off >= frame_hi) {
        continue;
      }
      const RtlExpr& mv = blk[i - 1].pattern;
      if (mv.op != RtlOp::kSet || mv.children.size() != 2 || !mv.children[0].IsReg() ||
          mv.children[0].IsArgPointerReg() || mv.children[0].mode != m ||
          mv.children[0].RegNo() != store_r || !mv.children[1].IsReg() ||
          mv.children[1].IsArgPointerReg() || mv.children[1].mode != m) {
        continue;
      }
      const int md_r = mv.children[1].RegNo();
      const int md_hr = ctx.EffectiveHardReg(mv.children[1]);
      if (md_hr != 64 && md_hr != 65) {
        continue;
      }
      const RtlExpr& prod = blk[i - 2].pattern;
      if (prod.op != RtlOp::kParallel || prod.children.size() < 2 || !prod.children[0].IsSet() ||
          prod.children[0].children.size() != 2 || !prod.children[0].children[0].IsReg() ||
          prod.children[0].children[0].IsArgPointerReg() ||
          prod.children[0].children[0].mode != m || prod.children[0].children[0].RegNo() != md_r) {
        continue;
      }
      const RtlExpr& rhs = prod.children[0].children[1];
      const bool valid_hi =
          (md_hr == 64 && rhs.op == RtlOp::kTruncate && rhs.children.size() == 1 &&
           rhs.children[0].op == RtlOp::kLshiftrt && !rhs.children[0].children.empty() &&
           rhs.children[0].children[0].op == RtlOp::kMult);
      const bool valid_lo = (md_hr == 65 && rhs.op == RtlOp::kMult);
      if (!valid_hi && !valid_lo) {
        continue;
      }
      md_spill_fp_offs[*fp_off] = m;
      if (store_r >= kFirstPseudoRegister &&
          ctx.IsSingleBlockSingleDefScratch(store_r, b, /*req_uses=*/1)) {
        (*demote_to_hr)[store_r] = store_hr;
      }
      if (md_r >= kFirstPseudoRegister &&
          ctx.IsSingleBlockSingleDefScratch(md_r, b, /*req_uses=*/1)) {
        (*demote_to_hr)[md_r] = md_hr;
      }
    }
  }
  if (md_spill_fp_offs.empty()) {
    return;
  }

  for (size_t b = 0; b < blocks.size(); ++b) {
    const auto& blk = blocks[b];
    for (size_t i = 0; i + 1 < blk.size(); ++i) {
      const RtlExpr& ld = blk[i].pattern;
      if (!ld.IsSet() || !ld.SetDest().IsPseudoReg() || ld.SetSrc().op != RtlOp::kMem ||
          ld.SetSrc().flags.volatil || ld.SetSrc().children.size() != 1 ||
          ld.SetDest().mode != ld.SetSrc().mode) {
        continue;
      }
      const std::optional<int64_t> fp_off = ExtractFpRelativeOffset(ld.SetSrc().children[0]);
      if (!fp_off.has_value()) {
        continue;
      }
      const auto oit = md_spill_fp_offs.find(*fp_off);
      if (oit == md_spill_fp_offs.end() || oit->second != ld.SetDest().mode) {
        continue;
      }
      const int p_rel = ld.SetDest().RegNo();
      if (!ctx.IsSingleBlockSingleDefScratch(p_rel, b, /*req_uses=*/1)) {
        continue;
      }
      const int rel_hr = ctx.out.sideband.reg_renumber.at(p_rel);
      if (rel_hr < 2 || rel_hr >= 32) {
        continue;
      }
      const RtlExpr& upat = blk[i + 1].pattern;
      const RtlExpr* u_set =
          upat.IsSet() ? &upat
          : (upat.op == RtlOp::kParallel && !upat.children.empty() && upat.children[0].IsSet())
              ? &upat.children[0]
              : nullptr;
      const bool rmw_same_hr = u_set != nullptr && u_set->SetDest().IsPseudoReg() &&
                               ctx.EffectiveHardReg(u_set->SetDest()) == rel_hr;
      if (!rmw_same_hr && upat.ContainsReg(p_rel)) {
        (*demote_to_hr)[p_rel] = rel_hr;
      }
    }
  }
}

// 2a & 2b. Single/multi-use cross-bank `"f"` FPR input reloads & `"=f"` FPR
// output reloads (`reload1.c:3965-3981, 5186-5258`, `cse.c:481-486`).
void DemoteCrossBankFprReloadScratches(const ScratchDemoteContext& ctx,
                                       const std::vector<std::vector<RtlPatternAndNotes>>& blocks,
                                       absl::flat_hash_map<int, int>* demote_to_hr) {
  const size_t nblocks = std::min(blocks.size(), ctx.out.rpo_blocks.size());
  std::vector<std::vector<size_t>> preds(nblocks);
  for (size_t pb = 0; pb < nblocks; ++pb) {
    for (size_t s : ctx.out.rpo_blocks[pb].successors) {
      if (s < nblocks) {
        preds[s].push_back(pb);
      }
    }
    for (size_t s : ctx.out.rpo_blocks[pb].addr_vec_targets) {
      if (s < nblocks) {
        preds[s].push_back(pb);
      }
    }
  }
  auto is_cond_jump = [](const RtlExpr& pat) -> bool {
    return pat.IsSet() && pat.SetDest().op == RtlOp::kPc && pat.SetSrc().op == RtlOp::kIfThenElse;
  };
  auto insn_writes_hr = [&](const RtlExpr& pat, int target_hr, int target_nw) -> bool {
    auto check_arm = [&](const RtlExpr& arm) -> bool {
      const RtlExpr* target = nullptr;
      if (arm.IsSet() && !arm.children.empty()) {
        target = &arm.SetDest();
      } else if (arm.op == RtlOp::kClobber && !arm.children.empty()) {
        target = &arm.children[0];
      }
      if (target == nullptr) {
        return false;
      }
      if (target->IsSubreg() && !target->children.empty()) {
        target = &target->children[0];
      }
      const int thr = ctx.EffectiveHardReg(*target);
      if (thr < 0) {
        return false;
      }
      const int tnw = std::max(1, MipsHardRegNregs(thr, target->mode, ctx.gp64, ctx.fp64));
      return thr < target_hr + target_nw && target_hr < thr + tnw;
    };
    if (pat.op == RtlOp::kParallel) {
      for (const RtlExpr& arm : pat.children) {
        if (check_arm(arm)) {
          return true;
        }
      }
      return false;
    }
    return check_arm(pat);
  };

  for (size_t b = 0; b < blocks.size(); ++b) {
    const auto& blk = blocks[b];
    for (size_t i = 0; i + 1 < blk.size(); ++i) {
      const RtlPatternAndNotes& pn = blk[i];
      if (!pn.pattern.IsSet() || !ScratchDemoteContext::HasOnlyDeadOrUnusedNotes(pn)) {
        continue;
      }
      const RtlExpr& dst = pn.pattern.SetDest();
      const RtlExpr& src = pn.pattern.SetSrc();

      // 2a. `"f"` input reload: `(set:SF/DF p_fpr src_gpr) ... <fp_op(p_fpr)>`
      // (single-use, or `reload1.c:3965-3981, 5186-5258` `choose_reload_regs`
      // multi-use inherited callee-saved-GPR -> call-used-FPR input reload,
      // including across unlabeled fallthrough conditional branches).
      if (dst.IsPseudoReg() &&
          (dst.mode == RtlMachineMode::kSF || dst.mode == RtlMachineMode::kDF) && src.IsReg() &&
          src.mode == dst.mode) {
        const int p_fpr = dst.RegNo();
        const bool single_blk_ok = ctx.IsSingleBlockSingleDefScratch(p_fpr, b, /*req_uses=*/-1);
        bool multi_blk_ok = false;
        if (!single_blk_ok && ctx.compiler_flags.opt_level > 0) {
          const auto sit = ctx.stats.find(p_fpr);
          const auto rit = ctx.out.sideband.reg_renumber.find(p_fpr);
          multi_blk_ok = sit != ctx.stats.end() && sit->second.multi_block &&
                         sit->second.first_block == b && sit->second.def_count == 1 &&
                         !sit->second.has_flags && !sit->second.blocked &&
                         sit->second.use_count >= 2 && rit != ctx.out.sideband.reg_renumber.end() &&
                         rit->second >= 32 && rit->second < 52;
        }
        if (single_blk_ok || multi_blk_ok) {
          const int fpr_hr = ctx.out.sideband.reg_renumber.at(p_fpr);
          const int src_hr = ctx.EffectiveHardReg(src);
          const int use_cnt = ctx.stats.at(p_fpr).use_count;
          const bool gpr_callee_saved = (src_hr >= 16 && src_hr <= 23) || src_hr == 30;
          const bool allowed_uses = (!multi_blk_ok && use_cnt == 1) ||
                                    (ctx.compiler_flags.opt_level > 0 && use_cnt >= 2 &&
                                     fpr_hr >= 32 && fpr_hr < 52 && gpr_callee_saved);
          if (allowed_uses && fpr_hr >= 32 && fpr_hr <= 63 && src_hr >= 2 && src_hr <= 31) {
            const int nw = std::max(1, MipsHardRegNregs(fpr_hr, dst.mode, ctx.gp64, ctx.fp64));
            const int src_nw = std::max(1, MipsHardRegNregs(src_hr, src.mode, ctx.gp64, ctx.fp64));
            int matched_uses = 0;
            bool valid = true;
            size_t cur_b = b;
            size_t start_k = i + 1;
            while (valid && matched_uses < use_cnt && cur_b < blocks.size()) {
              const auto& cur_blk = blocks[cur_b];
              for (size_t k = start_k; k < cur_blk.size(); ++k) {
                const RtlExpr& up = cur_blk[k].pattern;
                if (up.ContainsReg(p_fpr)) {
                  const bool is_plain_copy_or_marker =
                      up.op == RtlOp::kUse || up.op == RtlOp::kClobber ||
                      (up.IsSet() &&
                       (up.SetSrc().op == RtlOp::kReg || up.SetSrc().op == RtlOp::kMem ||
                        up.SetDest().op == RtlOp::kMem));
                  if (!is_plain_copy_or_marker &&
                      !ScratchDemoteContext::IsBarrierOrBranchOrCall(up) &&
                      (ctx.compiler_flags.opt_level == 0 ||
                       !ScratchDemoteContext::HasRegDeadFor(cur_blk[k], p_fpr, fpr_hr))) {
                    int hits = 0;
                    up.Visit([&](const RtlExpr& n) {
                      if (n.IsPseudoReg() && n.RegNo() == p_fpr) {
                        ++hits;
                      }
                    });
                    matched_uses += hits;
                    if (matched_uses == use_cnt) {
                      break;
                    }
                    if (multi_blk_ok && insn_writes_hr(up, src_hr, src_nw)) {
                      valid = false;
                      break;
                    }
                    continue;
                  }
                  valid = false;
                  break;
                }
                const bool allowed_cond_jump =
                    multi_blk_ok && k + 1 == cur_blk.size() && is_cond_jump(up);
                if ((!allowed_cond_jump && ScratchDemoteContext::IsBarrierOrBranchOrCall(up)) ||
                    ctx.InsnTouchesHardReg(up, fpr_hr, nw) ||
                    (multi_blk_ok && insn_writes_hr(up, src_hr, src_nw))) {
                  valid = false;
                  break;
                }
              }
              if (!valid || matched_uses == use_cnt) {
                break;
              }
              if (!multi_blk_ok) {
                break;
              }
              const size_t next_b = cur_b + 1;
              if (next_b >= nblocks || ctx.out.rpo_blocks[next_b].has_label ||
                  ctx.out.rpo_blocks[cur_b].has_trailing_barrier || preds[next_b].size() != 1 ||
                  preds[next_b][0] != cur_b) {
                valid = false;
                break;
              }
              cur_b = next_b;
              start_k = 0;
            }
            if (valid && matched_uses == use_cnt) {
              (*demote_to_hr)[p_fpr] = fpr_hr;
            }
          }
        }
      }

      // 2b. `opt_level > 0` `"=f"` output reload: `(set:SF/DF p_fpr <fp_op>) ... (set dst_gpr
      // p_fpr)` (plus optional `reload1.c:5186-5249` `choose_reload_regs` inherited FP reads).
      if (ctx.compiler_flags.opt_level > 0 && dst.IsPseudoReg() &&
          (dst.mode == RtlMachineMode::kSF || dst.mode == RtlMachineMode::kDF) &&
          src.op != RtlOp::kReg && src.op != RtlOp::kMem && src.op != RtlOp::kConstDouble &&
          src.op != RtlOp::kCall && src.op != RtlOp::kSubreg) {
        const int p_fpr = dst.RegNo();
        const auto sit = ctx.stats.find(p_fpr);
        const auto rit = ctx.out.sideband.reg_renumber.find(p_fpr);
        if (sit != ctx.stats.end() && rit != ctx.out.sideband.reg_renumber.end() &&
            !sit->second.multi_block && sit->second.first_block == b &&
            sit->second.def_count == 1 && sit->second.use_count >= 1 && !sit->second.has_flags &&
            !sit->second.blocked && rit->second >= 32 && rit->second <= 63) {
          const int fpr_hr = rit->second;
          const int nw = std::max(1, MipsHardRegNregs(fpr_hr, dst.mode, ctx.gp64, ctx.fp64));
          int matched_output_reloads = 0;
          int matched_uses = 0;
          bool output_reload_to_hard_arg_gpr = false;
          bool invalid_use = false;
          for (size_t k = i + 1; k < blk.size(); ++k) {
            if (blk[k].pattern.ContainsReg(p_fpr)) {
              const RtlPatternAndNotes& use_pn = blk[k];
              if (use_pn.pattern.IsSet() && use_pn.pattern.SetSrc().IsPseudoReg() &&
                  use_pn.pattern.SetSrc().RegNo() == p_fpr && use_pn.pattern.SetDest().IsReg()) {
                const int d_hr = ctx.EffectiveHardReg(use_pn.pattern.SetDest());
                const bool valid_d_gpr =
                    (d_hr >= 2 && d_hr <= 25) ||
                    (d_hr == kFramePointerRegno && !ctx.out.sideband.frame_pointer_needed);
                if (valid_d_gpr && !ScratchDemoteContext::HasRegDeadFor(use_pn, p_fpr, fpr_hr)) {
                  if (use_pn.pattern.SetDest().IsHardReg() && d_hr >= 4 && d_hr <= 7) {
                    output_reload_to_hard_arg_gpr = true;
                  }
                  ++matched_output_reloads;
                  ++matched_uses;
                  if (matched_uses == sit->second.use_count) {
                    break;
                  }
                  continue;
                }
                invalid_use = true;
                break;
              }
              const RtlExpr& up = use_pn.pattern;
              const bool is_plain_copy_or_marker =
                  up.op == RtlOp::kUse || up.op == RtlOp::kClobber ||
                  (up.IsSet() && (up.SetSrc().op == RtlOp::kReg || up.SetSrc().op == RtlOp::kMem ||
                                  up.SetDest().op == RtlOp::kMem));
              if (!is_plain_copy_or_marker && !ScratchDemoteContext::IsBarrierOrBranchOrCall(up) &&
                  !ScratchDemoteContext::HasRegDeadFor(use_pn, p_fpr, fpr_hr)) {
                ++matched_uses;
                if (matched_uses == sit->second.use_count) {
                  break;
                }
                continue;
              }
              invalid_use = true;
              break;
            }
            if (ScratchDemoteContext::IsBarrierOrBranchOrCall(blk[k].pattern) ||
                ctx.InsnTouchesHardReg(blk[k].pattern, fpr_hr, nw)) {
              break;
            }
          }
          // `cse.c:481-486`: a multi-use FP value copied to an outgoing call-arg hard register
          // `$a0..$a3` and also read by a pure FP arithmetic insn is a real `FP_REGS` pseudo.
          if (!invalid_use && matched_output_reloads == 1 &&
              matched_uses == sit->second.use_count &&
              (matched_uses <= 1 || !output_reload_to_hard_arg_gpr)) {
            (*demote_to_hr)[p_fpr] = fpr_hr;
          }
        }
      }
    }
  }
}

// 2c & 2d. `!gp64` `DImode` `"=&d"` earlyclobber output reload scratches and
// `opt_level > 0` `movstrsi` earlyclobber unused output reload destinations.
void DemoteEarlyclobberDiAndMovstrsiScratches(
    const ScratchDemoteContext& ctx, const std::vector<std::vector<RtlPatternAndNotes>>& blocks,
    absl::flat_hash_map<int, int>* demote_to_hr) {
  if (!ctx.gp64) {
    for (size_t b = 0; b < blocks.size(); ++b) {
      const auto& blk = blocks[b];
      for (size_t i = 0; i + 1 < blk.size(); ++i) {
        const RtlExpr& p0 = blk[i].pattern;
        if (p0.op != RtlOp::kParallel || p0.children.size() < 2 || !p0.children[0].IsSet() ||
            p0.children[1].op != RtlOp::kClobber || !p0.children[0].SetDest().IsPseudoReg() ||
            p0.children[0].SetDest().mode != RtlMachineMode::kDI) {
          continue;
        }
        const RtlOp op0 = p0.children[0].SetSrc().op;
        if (op0 != RtlOp::kPlus && op0 != RtlOp::kMinus && op0 != RtlOp::kAshift &&
            op0 != RtlOp::kAshiftrt && op0 != RtlOp::kLshiftrt) {
          continue;
        }
        const int p_scr = p0.children[0].SetDest().RegNo();
        if (!ctx.IsSingleBlockSingleDefScratch(p_scr, b, /*req_uses=*/1)) {
          continue;
        }
        const int scr_hr = ctx.out.sideband.reg_renumber.at(p_scr);
        if (scr_hr < 2 || scr_hr > 24) {
          continue;
        }
        for (size_t k = i + 1; k < blk.size(); ++k) {
          const RtlExpr& pk = blk[k].pattern;
          if (pk.ContainsReg(p_scr)) {
            if (pk.IsSet() && pk.SetDest().IsReg() &&
                (ctx.compiler_flags.opt_level > 0 || pk.SetDest().IsPseudoReg()) &&
                pk.SetDest().mode == RtlMachineMode::kDI && pk.SetSrc().IsPseudoReg() &&
                pk.SetSrc().RegNo() == p_scr &&
                !ScratchDemoteContext::HasRegDeadFor(blk[k], p_scr, scr_hr)) {
              const int dst_hr = ctx.EffectiveHardReg(pk.SetDest());
              if (dst_hr >= 2 && dst_hr <= 24 && dst_hr != scr_hr &&
                  ctx.InsnTouchesHardReg(p0.children[0].SetSrc(), dst_hr, 2)) {
                (*demote_to_hr)[p_scr] = scr_hr;
              }
            }
            break;
          }
          if (ScratchDemoteContext::IsBarrierOrBranchOrCall(pk) ||
              ctx.InsnTouchesHardReg(pk, scr_hr, 2)) {
            break;
          }
        }
      }
    }

    if (ctx.compiler_flags.opt_level == 0) {
      for (size_t b = 0; b < blocks.size(); ++b) {
        const auto& blk = blocks[b];
        for (size_t i = 0; i + 1 < blk.size(); ++i) {
          const RtlPatternAndNotes& p0 = blk[i];
          const RtlPatternAndNotes& p1 = blk[i + 1];
          if (!p0.reg_notes.empty() || !p0.pattern.IsSet() || !p0.pattern.SetDest().IsPseudoReg() ||
              p0.pattern.SetDest().mode != RtlMachineMode::kDI ||
              !p0.pattern.SetSrc().IsConstInt() || p0.pattern.SetSrc().int_val != 0 ||
              !ScratchDemoteContext::HasOnlyDeadOrUnusedNotes(p1) || !p1.pattern.IsSet() ||
              p1.pattern.SetDest().op != RtlOp::kMem ||
              p1.pattern.SetDest().mode != RtlMachineMode::kDI ||
              !p1.pattern.SetSrc().IsPseudoReg() ||
              p1.pattern.SetSrc().mode != RtlMachineMode::kDI ||
              p1.pattern.SetSrc().RegNo() != p0.pattern.SetDest().RegNo() ||
              p1.pattern.SetDest().ContainsReg(p0.pattern.SetDest().RegNo())) {
            continue;
          }
          const int p_scr = p0.pattern.SetDest().RegNo();
          if (!ctx.IsSingleBlockSingleDefScratch(p_scr, b, /*req_uses=*/1)) {
            continue;
          }
          const int scr_hr = ctx.out.sideband.reg_renumber.at(p_scr);
          if (scr_hr >= 2 && scr_hr <= 24 && (scr_hr % 2) == 0 &&
              !ScratchDemoteContext::HasRegDeadFor(p1, p_scr, scr_hr)) {
            (*demote_to_hr)[p_scr] = scr_hr;
          }
        }
      }
    }
  }

  if (ctx.compiler_flags.opt_level > 0) {
    for (size_t b = 0; b < blocks.size(); ++b) {
      const auto& blk = blocks[b];
      for (size_t i = 0; i + 1 < blk.size(); ++i) {
        const RtlExpr& p0 = blk[i].pattern;
        if (p0.op != RtlOp::kParallel || p0.children.size() < 5 || !p0.children[0].IsSet() ||
            p0.children[0].SetDest().op != RtlOp::kMem ||
            p0.children[0].SetDest().mode != RtlMachineMode::kBLK ||
            p0.children[0].SetSrc().op != RtlOp::kMem ||
            p0.children[0].SetSrc().mode != RtlMachineMode::kBLK) {
          continue;
        }
        absl::btree_set<int> clob_hrs;
        for (size_t c = 1; c < p0.children.size(); ++c) {
          if (p0.children[c].op == RtlOp::kClobber && !p0.children[c].children.empty() &&
              p0.children[c].children[0].IsReg()) {
            const int chr = ctx.EffectiveHardReg(p0.children[c].children[0]);
            if (chr >= 2 && chr <= 25) {
              clob_hrs.insert(chr);
            }
          }
        }
        for (size_t k = i + 1; k < blk.size() && k <= i + 2; ++k) {
          const RtlPatternAndNotes& pnk = blk[k];
          if (!pnk.reg_notes.empty() || !pnk.pattern.IsSet() ||
              !pnk.pattern.SetDest().IsPseudoReg() || !pnk.pattern.SetSrc().IsHardReg() ||
              !clob_hrs.contains(pnk.pattern.SetSrc().RegNo())) {
            break;
          }
          const int p_dst = pnk.pattern.SetDest().RegNo();
          const auto sit = ctx.stats.find(p_dst);
          const auto rit = ctx.out.sideband.reg_renumber.find(p_dst);
          if (sit != ctx.stats.end() && rit != ctx.out.sideband.reg_renumber.end() &&
              rit->second >= 2 && rit->second <= 25 && !sit->second.multi_block &&
              sit->second.first_block == b && sit->second.def_count == 1 &&
              sit->second.use_count == 0 && !sit->second.has_flags && !sit->second.blocked) {
            (*demote_to_hr)[p_dst] = rit->second;
          }
        }
      }
    }
  }
}

struct OutputPseudoInputReloadCand {
  size_t b = 0;
  size_t load_idx = 0;
  size_t use_idx = 0;
  int p_rel = -1;
  int p_out = -1;
  int rel_hr = -1;
  RtlExpr out_reg_expr;
};

// Mirrors `reload1.c:6490, 6678-6800` (`emit_reload_insns` / `delete_output_reload`):
// a single-block multi-def output-reload scratch (`def_count >= 2`) whose defs
// and uses form a straight-line chain ending at a proven spill-slot store
// `(set slot_mem p_scr)` without `REG_DEAD` (e.g., `set p (op ...); set p (op p ...);
// set slot_mem p` or inherited `load; op; store; op; store`) is a pure reload
// spill scratch that must be demoted before `DemoteSpilledParallelClobberPseudos`.
template <typename IsSpillMemFn, typename FindSetFn, typename RecordSpillFn>
bool TryDemoteMultiDefSpillOutputChain(const ScratchDemoteContext& ctx,
                                       const std::vector<RtlPatternAndNotes>& blk, size_t b,
                                       size_t store_idx, int p_scr, RtlMachineMode src_mode,
                                       const IsSpillMemFn& is_proven_spill_mem,
                                       const FindSetFn& find_unique_set_to_pseudo,
                                       const RecordSpillFn& record_pure_spill_span,
                                       absl::flat_hash_map<int, int>* demote_to_hr,
                                       absl::flat_hash_set<int>* proven_spill_output_scratches) {
  if (demote_to_hr->contains(p_scr)) return false;
  const auto sit = ctx.stats.find(p_scr);
  const auto rit = ctx.out.sideband.reg_renumber.find(p_scr);
  if (sit == ctx.stats.end() || rit == ctx.out.sideband.reg_renumber.end() || rit->second < 0 ||
      rit->second >= kFirstPseudoRegister) {
    return false;
  }
  const ScratchCandStats& st = sit->second;
  if (st.multi_block || st.first_block != b || st.def_count < 2 || st.use_count <= 0 ||
      st.has_flags || st.blocked) {
    return false;
  }
  const int scr_hr = rit->second;
  if (ScratchDemoteContext::HasRegDeadFor(blk[store_idx], p_scr, scr_hr)) {
    return false;
  }
  const int nw = std::max(1, MipsHardRegNregs(scr_hr, src_mode, ctx.gp64, ctx.fp64));
  int seen_defs = 0;
  int seen_uses = 1;
  bool valid_chain = true;
  for (size_t rev = store_idx; rev > 0 && seen_defs < st.def_count; --rev) {
    const size_t k = rev - 1;
    const RtlExpr& kp = blk[k].pattern;
    if (ScratchDemoteContext::IsBarrierOrBranchOrCall(kp) ||
        ctx.InsnTouchesHardReg(kp, scr_hr, nw, p_scr)) {
      valid_chain = false;
      break;
    }
    if (!kp.ContainsReg(p_scr)) {
      continue;
    }
    if (!ScratchDemoteContext::HasOnlyDeadOrUnusedNotes(blk[k]) ||
        ScratchDemoteContext::HasRegDeadFor(blk[k], p_scr, scr_hr)) {
      valid_chain = false;
      break;
    }
    if (const RtlExpr* kset = find_unique_set_to_pseudo(kp, p_scr); kset != nullptr) {
      if (kset->SetDest().mode != src_mode) {
        valid_chain = false;
        break;
      }
      const bool plain_reg_copy = kp.IsSet() && kset->SetSrc().op == RtlOp::kReg &&
                                  !(kset->SetSrc().IsHardReg() &&
                                    (kset->SetSrc().RegNo() == 64 || kset->SetSrc().RegNo() == 65));
      if (plain_reg_copy) {
        valid_chain = false;
        break;
      }
      int rhs_uses = 0;
      kset->SetSrc().Visit([&](const RtlExpr& n) {
        if (n.IsPseudoReg() && n.RegNo() == p_scr) ++rhs_uses;
      });
      ++seen_defs;
      seen_uses += rhs_uses;
    } else if (kp.IsSet() && is_proven_spill_mem(kp.SetDest()) && kp.SetSrc().IsPseudoReg() &&
               kp.SetSrc().RegNo() == p_scr && kp.SetSrc().mode == src_mode) {
      ++seen_uses;
    } else {
      valid_chain = false;
      break;
    }
  }
  if (!valid_chain || seen_defs != st.def_count) {
    return false;
  }
  // Mirrors `reload1.c:5186-5250, 6583-6640`: an output reload scratch stored
  // to its spill slot at `store_idx` may also be inherited by later reads in
  // `blk` before any barrier/branch/call or hard-reg clobber (`reg_last_reload_reg`).
  bool post_store_uses_ok = (seen_uses == st.use_count);
  if (!post_store_uses_ok && seen_uses < st.use_count) {
    int seen_post = seen_uses;
    for (size_t m = store_idx + 1; m < blk.size(); ++m) {
      int m_hits = 0;
      blk[m].pattern.Visit([&](const RtlExpr& n) {
        if (n.IsPseudoReg() && n.RegNo() == p_scr) {
          ++m_hits;
        }
      });
      if (m_hits > 0) {
        if (ScratchDemoteContext::HasRegDeadFor(blk[m], p_scr, scr_hr)) {
          break;
        }
        seen_post += m_hits;
        if (seen_post == st.use_count) {
          post_store_uses_ok = true;
          break;
        }
      }
      if (ScratchDemoteContext::IsBarrierOrBranchOrCall(blk[m].pattern) ||
          ctx.InsnTouchesHardReg(blk[m].pattern, scr_hr, nw, p_scr)) {
        break;
      }
    }
  }
  if (!post_store_uses_ok) {
    return false;
  }
  (*demote_to_hr)[p_scr] = scr_hr;
  proven_spill_output_scratches->insert(p_scr);
  record_pure_spill_span(scr_hr, nw);
  return true;
}

// 3. `opt_level > 0` proven 8-byte big-endian `reload` stack-spill input/output
// and read-write scratches (`reload1.c:2309-2420, 2941-2970, 5641-6160`).
void DemoteProvenReloadSpillScratches(
    const ScratchDemoteContext& ctx, const std::vector<std::vector<int>>& cs_save_span,
    const std::vector<std::vector<RtlPatternAndNotes>>& blocks,
    absl::flat_hash_map<int, int>* demote_to_hr,
    absl::flat_hash_set<int>* proven_spill_output_scratches,
    std::vector<OutputPseudoInputReloadCand>* output_pseudo_input_cands,
    absl::btree_set<int>* pure_spill_hrs) {
  const absl::flat_hash_map<int64_t, RtlMachineMode> proven_spill_offs =
      FindProvenReloadSpillSlots(ctx.compiler_flags, ctx.gp64, cs_save_span, blocks, ctx.out);
  if (proven_spill_offs.empty()) {
    return;
  }
  const int elim_reg = ctx.out.sideband.frame_pointer_needed ? kFramePointerRegno : 29;
  const int64_t min_off = std::max(0, ctx.out.sideband.outgoing_args_size);
  auto is_proven_spill_mem = [&](const RtlExpr& m) -> bool {
    if (m.op != RtlOp::kMem || m.flags.volatil || m.flags.in_struct || m.children.size() != 1) {
      return false;
    }
    const auto off = ExtractStackBaseOffset(m.children[0], elim_reg);
    if (!off.has_value()) {
      return false;
    }
    if (const auto it = proven_spill_offs.find(*off);
        it != proven_spill_offs.end() &&
        (it->second == m.mode || IsSameSizeScalarGpFpModePun(it->second, m.mode))) {
      return true;
    }
    if (*off < min_off) {
      return false;
    }
    const int sub_sz = std::max(1, MipsModeByteSize(m.mode));
    const int64_t bk = min_off + 8 * ((*off - min_off) / 8);
    for (int wide_sz : {8, 4, 2}) {
      if (sub_sz >= wide_sz) {
        continue;
      }
      const int64_t wide_off = bk + (8 - wide_sz);
      if (const auto it = proven_spill_offs.find(wide_off);
          it != proven_spill_offs.end() && std::max(1, MipsModeByteSize(it->second)) == wide_sz &&
          IsValidBigEndianReloadSubregOffset(wide_off, wide_sz, *off, sub_sz, ctx.gp64)) {
        return true;
      }
    }
    return false;
  };
  auto single_set_of = [](const RtlExpr& pat) -> const RtlExpr* {
    if (pat.IsSet()) {
      return &pat;
    }
    if (pat.IsParallel()) {
      const RtlExpr* found = nullptr;
      for (const RtlExpr& ch : pat.children) {
        if (ch.IsSet()) {
          if (found != nullptr) {
            return nullptr;
          }
          found = &ch;
        }
      }
      return found;
    }
    return nullptr;
  };
  auto find_unique_set_to_pseudo = [](const RtlExpr& pat, int regno) -> const RtlExpr* {
    if (pat.IsSet()) {
      return (pat.SetDest().IsPseudoReg() && pat.SetDest().RegNo() == regno) ? &pat : nullptr;
    }
    if (pat.IsParallel()) {
      const RtlExpr* found = nullptr;
      for (const RtlExpr& ch : pat.children) {
        if (ch.IsSet() && ch.SetDest().IsPseudoReg() && ch.SetDest().RegNo() == regno) {
          if (found != nullptr) {
            return nullptr;
          }
          found = &ch;
        } else if (ch.op == RtlOp::kClobber && ch.children.size() == 1 &&
                   ch.children[0].IsPseudoReg() && ch.children[0].RegNo() == regno) {
          return nullptr;
        }
      }
      return found;
    }
    return nullptr;
  };
  auto record_pure_spill_span = [&](int hr, int nw) {
    if (pure_spill_hrs != nullptr && hr >= 0) {
      for (int w = 0; w < nw && hr + w < kFirstPseudoRegister; ++w) {
        pure_spill_hrs->insert(hr + w);
      }
    }
  };
  const size_t nb = blocks.size();
  std::vector<std::vector<size_t>> preds(nb);
  for (size_t src_b = 0; src_b < nb && src_b < ctx.out.rpo_blocks.size(); ++src_b) {
    for (size_t succ : ctx.out.rpo_blocks[src_b].successors) {
      if (succ < nb &&
          std::find(preds[succ].begin(), preds[succ].end(), src_b) == preds[succ].end()) {
        preds[succ].push_back(src_b);
      }
    }
    for (size_t succ : ctx.out.rpo_blocks[src_b].addr_vec_targets) {
      if (succ < nb &&
          std::find(preds[succ].begin(), preds[succ].end(), src_b) == preds[succ].end()) {
        preds[succ].push_back(src_b);
      }
    }
  }

  for (size_t b = 0; b < blocks.size(); ++b) {
    const auto& blk = blocks[b];
    for (size_t i = 0; i < blk.size(); ++i) {
      const RtlPatternAndNotes& pn = blk[i];
      if (!pn.pattern.IsSet()) {
        continue;
      }
      const RtlExpr& dst = pn.pattern.SetDest();
      const RtlExpr& src = pn.pattern.SetSrc();

      // Read-write (`RELOAD_OTHER` / in-out) spill scratch (`reload1.c:5641-6160`):
      // `(set p_rw slot_mem); <set p_rw (op p_rw ...)>; (set slot_mem p_rw)`
      // with `def_count == 2`, `use_count == 2`, and no `REG_DEAD` for `p_rw`.
      if (pn.reg_notes.empty() && dst.IsPseudoReg() && is_proven_spill_mem(src)) {
        const int p_rw = dst.RegNo();
        const auto sit = ctx.stats.find(p_rw);
        const auto rit = ctx.out.sideband.reg_renumber.find(p_rw);
        if (sit != ctx.stats.end() && rit != ctx.out.sideband.reg_renumber.end() &&
            rit->second >= 0 && rit->second < kFirstPseudoRegister && !sit->second.multi_block &&
            sit->second.first_block == b && sit->second.def_count == 2 &&
            sit->second.use_count == 2 && !sit->second.has_flags && !sit->second.blocked) {
          const int rw_hr = rit->second;
          const int nw = std::max(1, MipsHardRegNregs(rw_hr, dst.mode, ctx.gp64, ctx.fp64));
          const auto src_off = ExtractStackBaseOffset(src.children[0], elim_reg);
          bool saw_rmw = false;
          bool saw_store = false;
          for (size_t k = i + 1; k < blk.size(); ++k) {
            const RtlExpr& kp = blk[k].pattern;
            if (kp.ContainsReg(p_rw)) {
              const RtlExpr* kset = single_set_of(kp);
              if (!saw_rmw && kset != nullptr && kset->SetDest().IsPseudoReg() &&
                  kset->SetDest().RegNo() == p_rw && kset->SetDest().mode == dst.mode &&
                  kset->SetSrc().ContainsReg(p_rw) &&
                  !ScratchDemoteContext::HasRegDeadFor(blk[k], p_rw, rw_hr)) {
                saw_rmw = true;
                continue;
              }
              if (saw_rmw && kp.IsSet() && kp.SetSrc().IsPseudoReg() &&
                  kp.SetSrc().RegNo() == p_rw && kp.SetSrc().mode == dst.mode &&
                  is_proven_spill_mem(kp.SetDest()) && kp.SetDest().mode == src.mode &&
                  ExtractStackBaseOffset(kp.SetDest().children[0], elim_reg) == src_off &&
                  ScratchDemoteContext::HasOnlyDeadOrUnusedNotes(blk[k]) &&
                  !ScratchDemoteContext::HasRegDeadFor(blk[k], p_rw, rw_hr)) {
                saw_store = true;
              }
              break;
            }
            if (ScratchDemoteContext::IsBarrierOrBranchOrCall(kp) ||
                ctx.InsnTouchesHardReg(kp, rw_hr, nw, p_rw)) {
              break;
            }
          }
          if (saw_store) {
            (*demote_to_hr)[p_rw] = rw_hr;
            proven_spill_output_scratches->insert(p_rw);
            record_pure_spill_span(rw_hr, nw);
            continue;
          }
        }
      }

      // Input reload load `(set p_rel slot_mem)` without `REG_DEAD` on its last use
      // (either within `b` or inherited across conditional-jump fallthrough edges
      // into unlabeled single-predecessor blocks, `reload1.c:3932-3940, 5186-5258`).
      const bool single_blk_input =
          pn.reg_notes.empty() && dst.IsPseudoReg() && is_proven_spill_mem(src) &&
          ctx.IsSingleBlockSingleDefScratch(dst.RegNo(), b, /*req_uses=*/-1);
      const bool fallthrough_input = !single_blk_input && pn.reg_notes.empty() &&
                                     dst.IsPseudoReg() && is_proven_spill_mem(src) &&
                                     ctx.IsFallthroughSingleDefScratch(dst.RegNo(), b);
      if (single_blk_input || fallthrough_input) {
        const int p_rel = dst.RegNo();
        const int rel_hr = ctx.out.sideband.reg_renumber.at(p_rel);
        const ScratchCandStats& st = ctx.stats.at(p_rel);
        if (single_blk_input && st.use_count == 1 && i + 1 < blk.size() &&
            blk[i + 1].pattern.IsSet() && blk[i + 1].pattern.SetDest().IsReg() &&
            blk[i + 1].pattern.SetSrc().IsPseudoReg() &&
            blk[i + 1].pattern.SetSrc().RegNo() == p_rel &&
            CanDirectMoveMemAndHardReg(ctx.EffectiveHardReg(blk[i + 1].pattern.SetDest()),
                                       dst.mode)) {
          continue;
        }
        size_t last_use_b = b;
        size_t last_use_idx = i;
        int seen_uses = 0;
        int last_use_hits = 0;
        bool aborted = false;
        const int nw = std::max(1, MipsHardRegNregs(rel_hr, dst.mode, ctx.gp64, ctx.fp64));
        size_t cur_b = b;
        size_t start_k = i + 1;
        while (cur_b < nb && !aborted && seen_uses < st.use_count) {
          const auto& cblk = blocks[cur_b];
          bool saw_cond_jump = false;
          for (size_t k = start_k; k < cblk.size(); ++k) {
            int hits = 0;
            cblk[k].pattern.Visit([&](const RtlExpr& n) {
              if (n.IsPseudoReg() && n.RegNo() == p_rel) {
                ++hits;
              }
            });
            if (hits > 0) {
              seen_uses += hits;
              last_use_b = cur_b;
              last_use_idx = k;
              last_use_hits = hits;
              if (seen_uses == st.use_count) {
                break;
              }
            }
            const bool is_cond_jump = cblk[k].pattern.IsSet() &&
                                      cblk[k].pattern.SetDest().op == RtlOp::kPc &&
                                      cblk[k].pattern.SetSrc().op == RtlOp::kIfThenElse;
            if (fallthrough_input && is_cond_jump && k + 1 == cblk.size() &&
                !ctx.InsnTouchesHardReg(cblk[k].pattern, rel_hr, nw, p_rel)) {
              saw_cond_jump = true;
              break;
            }
            if (ScratchDemoteContext::IsBarrierOrBranchOrCall(cblk[k].pattern) ||
                ctx.InsnTouchesHardReg(cblk[k].pattern, rel_hr, nw, p_rel)) {
              aborted = true;
              break;
            }
          }
          if (seen_uses == st.use_count || aborted || !fallthrough_input) {
            break;
          }
          const size_t next_b = cur_b + 1;
          const auto& succs = ctx.out.rpo_blocks[cur_b].successors;
          if (!saw_cond_jump || next_b >= nb || ctx.out.rpo_blocks[next_b].has_label ||
              preds[next_b].size() != 1 || preds[next_b][0] != cur_b ||
              std::find(succs.begin(), succs.end(), next_b) == succs.end()) {
            aborted = true;
            break;
          }
          cur_b = next_b;
          start_k = 0;
        }
        if (!aborted && seen_uses == st.use_count && (last_use_b > b || last_use_idx > i) &&
            !ScratchDemoteContext::HasRegDeadFor(blocks[last_use_b][last_use_idx], p_rel, rel_hr)) {
          // Mirrors `reload.c:1311-1326, 1662-1703` (`find_dummy_reload`): reuse
          // of consumer output `p_out` (same hr/mode) merges into `p_out`, and
          // reuse of an explicit hard-reg dest is not a `spill_hard_reg` proof.
          const RtlExpr* reused_out_reg = nullptr;
          bool reused_explicit_hard_dest = false;
          if (last_use_b == b && last_use_hits == st.use_count) {
            auto check_set_dest = [&](const RtlExpr& s) {
              if (!s.IsSet() || !s.SetDest().IsReg() || s.SetDest().mode != dst.mode) {
                return;
              }
              const RtlExpr& od = s.SetDest();
              if (od.IsHardReg() && od.RegNo() == rel_hr) {
                reused_explicit_hard_dest = true;
              } else if (reused_out_reg == nullptr && od.IsPseudoReg() && od.RegNo() != p_rel) {
                const auto oit = ctx.out.sideband.reg_renumber.find(od.RegNo());
                if (oit != ctx.out.sideband.reg_renumber.end() && oit->second == rel_hr) {
                  reused_out_reg = &od;
                }
              }
            };
            const RtlExpr& cpat = blocks[last_use_b][last_use_idx].pattern;
            if (cpat.IsSet()) {
              check_set_dest(cpat);
            } else if (cpat.IsParallel()) {
              for (const RtlExpr& ch : cpat.children) {
                check_set_dest(ch);
              }
            }
          }
          (*demote_to_hr)[p_rel] = rel_hr;
          if (last_use_b == b && reused_out_reg != nullptr &&
              output_pseudo_input_cands != nullptr) {
            output_pseudo_input_cands->push_back(OutputPseudoInputReloadCand{
                .b = b,
                .load_idx = i,
                .use_idx = last_use_idx,
                .p_rel = p_rel,
                .p_out = reused_out_reg->RegNo(),
                .rel_hr = rel_hr,
                .out_reg_expr = *reused_out_reg,
            });
          } else if (!reused_explicit_hard_dest) {
            record_pure_spill_span(rel_hr, nw);
          }
        }
      }

      // Output reload store `(set slot_mem p_scr)` without `REG_DEAD` on `I_store`.
      if (is_proven_spill_mem(dst) && src.IsPseudoReg() &&
          ScratchDemoteContext::HasOnlyDeadOrUnusedNotes(pn) &&
          !ctx.IsSingleBlockSingleDefScratch(src.RegNo(), b, /*req_uses=*/-1)) {
        if (TryDemoteMultiDefSpillOutputChain(ctx, blk, b, i, src.RegNo(), src.mode,
                                              is_proven_spill_mem, find_unique_set_to_pseudo,
                                              record_pure_spill_span, demote_to_hr,
                                              proven_spill_output_scratches)) {
          continue;
        }
      }
      if (is_proven_spill_mem(dst) && src.IsPseudoReg() &&
          ScratchDemoteContext::HasOnlyDeadOrUnusedNotes(pn) &&
          ctx.IsSingleBlockSingleDefScratch(src.RegNo(), b, /*req_uses=*/-1)) {
        const int p_scr = src.RegNo();
        const int scr_hr = ctx.out.sideband.reg_renumber.at(p_scr);
        if (!ScratchDemoteContext::HasRegDeadFor(pn, p_scr, scr_hr)) {
          const int nw = std::max(1, MipsHardRegNregs(scr_hr, src.mode, ctx.gp64, ctx.fp64));
          int pre_store_uses = 1;
          for (size_t rev = i; rev > 0; --rev) {
            const size_t d_idx = rev - 1;
            const RtlExpr& dp = blk[d_idx].pattern;
            const RtlExpr* dset = find_unique_set_to_pseudo(dp, p_scr);
            if (dset != nullptr) {
              bool other_dest_touches_scr = false;
              bool any_src_touches_scr = ctx.InsnTouchesHardReg(dset->SetSrc(), scr_hr, nw);
              if (dp.IsParallel()) {
                for (const RtlExpr& ch : dp.children) {
                  if (&ch == dset) {
                    continue;
                  }
                  if (ch.IsSet()) {
                    if (ctx.InsnTouchesHardReg(ch.SetDest(), scr_hr, nw)) {
                      other_dest_touches_scr = true;
                    }
                    if (ctx.InsnTouchesHardReg(ch.SetSrc(), scr_hr, nw)) {
                      any_src_touches_scr = true;
                    }
                  } else if (ch.op == RtlOp::kClobber && ctx.InsnTouchesHardReg(ch, scr_hr, nw)) {
                    other_dest_touches_scr = true;
                  }
                }
              }
              const bool plain_direct_reg =
                  dp.IsSet() && dset->SetSrc().op == RtlOp::kReg &&
                  CanDirectMoveMemAndHardReg(ctx.EffectiveHardReg(dset->SetSrc()), src.mode) &&
                  ctx.stats.at(p_scr).use_count == 1;
              bool dying_in_place_reuse =
                  !dset->SetSrc().ContainsReg(p_scr) &&
                  ScratchDemoteContext::HasRegDeadFor(blk[d_idx], -1, scr_hr);
              if (!dying_in_place_reuse && !dset->SetSrc().ContainsReg(p_scr) &&
                  dset->SetSrc().op != RtlOp::kReg) {
                bool all_overlapping_die_at_d = true;
                bool saw_overlapping = false;
                dset->SetSrc().Visit([&](const RtlExpr& n) {
                  if (!all_overlapping_die_at_d || n.op != RtlOp::kReg || n.IsArgPointerReg()) {
                    return;
                  }
                  const int nhr = ctx.EffectiveHardReg(n);
                  if (nhr < 0) {
                    return;
                  }
                  const int nnw = std::max(1, MipsHardRegNregs(nhr, n.mode, ctx.gp64, ctx.fp64));
                  if (nhr >= scr_hr + nw || scr_hr >= nhr + nnw) {
                    return;
                  }
                  saw_overlapping = true;
                  if (!n.IsPseudoReg() || n.RegNo() == p_scr) {
                    all_overlapping_die_at_d = false;
                    return;
                  }
                  const int r = n.RegNo();
                  // Mirrors `reload.c:1311-1326, 1662-1703` (`find_dummy_reload`)
                  // and `reload1.c:4470-4520` (`choose_reload_regs`): `reload`
                  // reuses an input pseudo's hard register when `blk[d_idx]`
                  // carries `(REG_DEAD (reg r))`, whether `r` is single-block
                  // or multi-block.
                  if (ScratchDemoteContext::HasRegDeadFor(blk[d_idx], r, -1)) {
                    return;
                  }
                  const auto sit = ctx.stats.find(r);
                  if (sit == ctx.stats.end() || sit->second.multi_block ||
                      sit->second.first_block != b || sit->second.blocked) {
                    all_overlapping_die_at_d = false;
                    return;
                  }
                  for (size_t m = d_idx + 1; m < blk.size(); ++m) {
                    if (blk[m].pattern.ContainsReg(r)) {
                      all_overlapping_die_at_d = false;
                      return;
                    }
                  }
                });
                if (saw_overlapping && all_overlapping_die_at_d) {
                  dying_in_place_reuse = true;
                }
              }
              bool post_store_uses_ok = (pre_store_uses == ctx.stats.at(p_scr).use_count);
              if (!post_store_uses_ok && pre_store_uses < ctx.stats.at(p_scr).use_count) {
                int seen_post = pre_store_uses;
                for (size_t m = i + 1; m < blk.size(); ++m) {
                  int m_hits = 0;
                  blk[m].pattern.Visit([&](const RtlExpr& n) {
                    if (n.IsPseudoReg() && n.RegNo() == p_scr) {
                      ++m_hits;
                    }
                  });
                  if (m_hits > 0) {
                    seen_post += m_hits;
                    if (seen_post == ctx.stats.at(p_scr).use_count) {
                      post_store_uses_ok =
                          !ScratchDemoteContext::HasRegDeadFor(blk[m], p_scr, scr_hr);
                      break;
                    }
                  }
                  if (ScratchDemoteContext::IsBarrierOrBranchOrCall(blk[m].pattern) ||
                      ctx.InsnTouchesHardReg(blk[m].pattern, scr_hr, nw, p_scr)) {
                    break;
                  }
                }
              }
              if (!plain_direct_reg && !other_dest_touches_scr && post_store_uses_ok &&
                  (!any_src_touches_scr || dying_in_place_reuse)) {
                (*demote_to_hr)[p_scr] = scr_hr;
                proven_spill_output_scratches->insert(p_scr);
                if (!dying_in_place_reuse) {
                  record_pure_spill_span(scr_hr, nw);
                }
              }
              break;
            }
            int mid_hits = 0;
            dp.Visit([&](const RtlExpr& n) {
              if (n.IsPseudoReg() && n.RegNo() == p_scr) {
                ++mid_hits;
              }
            });
            pre_store_uses += mid_hits;
            if (ScratchDemoteContext::IsBarrierOrBranchOrCall(dp) ||
                ctx.InsnTouchesHardReg(dp, scr_hr, nw, p_scr)) {
              break;
            }
          }
        }
      }
    }
  }
}

// Mirrors `reload.c:1311-1326` (`push_reload` -> `find_dummy_reload`): when an
// input reload `(set p_rel spill_mem)` feeds a consumer whose output pseudo
// `p_out` survives (not demoted) on the same hard register and mode, merge
// `p_rel` into `p_out` instead of demoting `p_rel` to a raw hard register.
void MergeOutputPseudoInputReloads(const std::vector<OutputPseudoInputReloadCand>& cands,
                                   absl::flat_hash_map<int, int>* demote_to_hr,
                                   std::vector<std::vector<RtlPatternAndNotes>>* parsed_blocks,
                                   RtlControlFlowGraph* out,
                                   absl::btree_map<int, int>* pun_n_sets) {
  for (const OutputPseudoInputReloadCand& c : cands) {
    if (demote_to_hr->contains(c.p_out) || !demote_to_hr->contains(c.p_rel)) {
      continue;
    }
    auto replace_rel = [&](RtlExpr& r) {
      if (r.IsPseudoReg() && r.RegNo() == c.p_rel && r.mode == c.out_reg_expr.mode) {
        r = c.out_reg_expr;
      }
    };
    (*parsed_blocks)[c.b][c.load_idx].RewriteRegs(replace_rel);
    (*parsed_blocks)[c.b][c.use_idx].RewriteRegs(replace_rel);
    demote_to_hr->erase(c.p_rel);
    out->sideband.reg_renumber.erase(c.p_rel);
    if (pun_n_sets != nullptr) {
      if (const auto pit = pun_n_sets->find(c.p_rel); pit != pun_n_sets->end()) {
        (*pun_n_sets)[c.p_out] += pit->second;
        pun_n_sets->erase(pit);
      }
    }
  }
}

// Mirrors `reload1.c:486, 3493-3500, 3651-3661, 6257-6262`: demote single-insn
// non-call `PARALLEL` `(clobber (reg:M p))` (`REG_UNUSED`) on pure-spill hard
// regs with no surviving non-clobber pseudo or explicit hard-reg use.
void DemoteSpilledParallelClobberPseudos(
    bool gp64, bool fp64, const absl::flat_hash_map<int, ScratchCandStats>& stats,
    const absl::btree_set<int>& pure_spill_hrs,
    const std::vector<std::vector<RtlPatternAndNotes>>& parsed_blocks,
    const RtlControlFlowGraph& out, absl::flat_hash_map<int, int>* demote_to_hr,
    const absl::btree_set<int>* explicit_hrs_override = nullptr) {
  if (pure_spill_hrs.empty()) {
    return;
  }
  absl::btree_map<int, RtlMachineMode> clobber_cand_mode;
  absl::btree_map<int, RtlMachineMode> pseudo_widest_mode;
  absl::btree_set<int> surviving_non_clobber_hrs;
  if (explicit_hrs_override != nullptr) {
    surviving_non_clobber_hrs = *explicit_hrs_override;
  }
  auto record_explicit_hrs = [&](const RtlExpr& root) {
    root.Visit([&](const RtlExpr& n) {
      if (n.IsHardReg()) {
        const int hr = n.RegNo();
        const int nw = std::max(1, MipsHardRegNregs(hr, n.mode, gp64, fp64));
        for (int w = 0; w < nw && hr + w < kFirstPseudoRegister; ++w) {
          surviving_non_clobber_hrs.insert(hr + w);
        }
      }
    });
  };
  for (const auto& blk : parsed_blocks) {
    for (const RtlPatternAndNotes& pn : blk) {
      pn.pattern.Visit([&](const RtlExpr& n) {
        if (n.IsPseudoReg()) {
          const int p = n.RegNo();
          auto mit = pseudo_widest_mode.find(p);
          if (mit == pseudo_widest_mode.end() ||
              MipsModeByteSize(n.mode) > MipsModeByteSize(mit->second)) {
            pseudo_widest_mode[p] = n.mode;
          }
        }
      });
      if (explicit_hrs_override == nullptr) {
        if (pn.pattern.IsParallel()) {
          for (const RtlExpr& ch : pn.pattern.children) {
            if (ch.op != RtlOp::kClobber) {
              record_explicit_hrs(ch);
            }
          }
        } else if (pn.pattern.op != RtlOp::kClobber) {
          record_explicit_hrs(pn.pattern);
        }
        for (const RtlExpr& fu : pn.call_fusage) {
          record_explicit_hrs(fu);
        }
      }
      if (pn.pattern.op != RtlOp::kParallel || ContainsCallOp(pn.pattern)) {
        continue;
      }
      for (const RtlExpr& ch : pn.pattern.children) {
        if (ch.op != RtlOp::kClobber || ch.children.size() != 1 || !ch.children[0].IsPseudoReg()) {
          continue;
        }
        const int p = ch.children[0].RegNo();
        const auto sit = stats.find(p);
        if (sit == stats.end() || sit->second.def_count != 1 || sit->second.use_count != 0) {
          continue;
        }
        const bool has_unused =
            std::any_of(pn.reg_notes.begin(), pn.reg_notes.end(), [&](const RtlRegNote& note) {
              return note.kind == RtlMachineMode::kRegUnused && note.datum.IsPseudoReg() &&
                     note.datum.RegNo() == p && note.datum.mode == ch.children[0].mode;
            });
        if (has_unused) {
          clobber_cand_mode[p] = ch.children[0].mode;
        }
      }
    }
  }
  if (clobber_cand_mode.empty()) {
    return;
  }
  for (const auto& [p, hr] : out.sideband.reg_renumber) {
    if (p < kFirstPseudoRegister || hr < 0 || hr >= kFirstPseudoRegister ||
        demote_to_hr->contains(p) || clobber_cand_mode.contains(p)) {
      continue;
    }
    const auto mit = pseudo_widest_mode.find(p);
    if (mit == pseudo_widest_mode.end()) {
      continue;
    }
    const RtlMachineMode pm = mit->second;
    const int nw = std::max(1, MipsHardRegNregs(hr, pm, gp64, fp64));
    for (int w = 0; w < nw && hr + w < kFirstPseudoRegister; ++w) {
      surviving_non_clobber_hrs.insert(hr + w);
    }
  }
  for (const auto& [p, cmode] : clobber_cand_mode) {
    if (demote_to_hr->contains(p)) {
      continue;
    }
    const auto rit = out.sideband.reg_renumber.find(p);
    if (rit == out.sideband.reg_renumber.end() || rit->second < 0 ||
        rit->second >= kFirstPseudoRegister) {
      continue;
    }
    const int hr = rit->second;
    const int nw = std::max(1, MipsHardRegNregs(hr, cmode, gp64, fp64));
    bool all_pure_spill_and_free = true;
    for (int w = 0; w < nw; ++w) {
      const int h = hr + w;
      if (!pure_spill_hrs.contains(h) || surviving_non_clobber_hrs.contains(h)) {
        all_pure_spill_and_free = false;
        break;
      }
    }
    if (all_pure_spill_and_free) {
      (*demote_to_hr)[p] = hr;
    }
  }
}

// Mirrors `reload1.c:3445-3508` (`spill_hard_reg`) + `reload1.c:6929-6974`
// (`delete_output_reload`): when a pure-spill hard register span `[hr, hr+nw)`
// holds a single-block, single-def, single-use computed value feeding a
// consumer that already writes/touches `[hr, hr+nw)` as a demoted reload
// scratch and carries `(REG_DEAD (reg:M p))`, `delete_output_reload` eliminated
// `p`'s spill store, replaced `p` in both patterns with `(reg:M hr)`, set
// `reg_renumber[p] = hr`, and left `(REG_DEAD (reg:M p))` on the consumer.
// Demote `p` in the two patterns to `(reg:M hr)` and preserve the orphan
// `REG_DEAD` pseudo in `reg_renumber` so `pre_alter` lies in `Im(reload)` and
// `InvertReload` reclaims the exact `delete_output_orphan`.
void DemoteDeleteOutputReloadPseudosOnPureSpillRegs(
    const ScratchDemoteContext& ctx, const absl::btree_set<int>& pure_spill_hrs,
    std::vector<std::vector<uint64_t>>* scratch_masks,
    std::vector<std::vector<RtlPatternAndNotes>>* parsed_blocks, RtlControlFlowGraph* out,
    absl::btree_map<int, int>* pun_n_sets) {
  if (ctx.compiler_flags.opt_level <= 0 || pure_spill_hrs.empty()) {
    return;
  }
  struct DeleteOutputCand {
    size_t b = 0;
    size_t def_idx = 0;
    size_t use_idx = 0;
    int p = -1;
    int hr = -1;
    int nw = 1;
    uint64_t hr_mask = 0;
    RtlMachineMode mode = RtlMachineMode::kNone;
  };
  auto extract_single_set = [](const RtlExpr& pat) -> const RtlExpr* {
    if (pat.IsSet() && pat.children.size() == 2) {
      return &pat;
    }
    if (pat.op == RtlOp::kParallel) {
      const RtlExpr* found = nullptr;
      for (const RtlExpr& ch : pat.children) {
        if (ch.IsSet() && ch.children.size() == 2) {
          if (found != nullptr) {
            return nullptr;
          }
          found = &ch;
        } else if (ch.op != RtlOp::kClobber) {
          return nullptr;
        }
      }
      return found;
    }
    return nullptr;
  };
  auto pattern_writes_pseudo = [](const RtlExpr& pat, int regno) -> bool {
    bool writes = false;
    auto check_arm = [&](const RtlExpr& arm) {
      const RtlExpr* d = nullptr;
      if (arm.IsSet() && !arm.children.empty()) {
        d = &arm.SetDest();
      } else if (arm.op == RtlOp::kClobber && !arm.children.empty()) {
        d = &arm.children[0];
      }
      while (d != nullptr && d->IsSubreg() && !d->children.empty()) {
        d = &d->children[0];
      }
      if (d != nullptr && d->IsPseudoReg() && d->RegNo() == regno) {
        writes = true;
      }
    };
    if (pat.op == RtlOp::kParallel) {
      for (const RtlExpr& ch : pat.children) {
        check_arm(ch);
      }
    } else {
      check_arm(pat);
    }
    return writes;
  };

  std::vector<DeleteOutputCand> cands;
  int max_regno = kFirstPseudoRegister - 1;
  for (const auto& [p, _] : out->sideband.reg_renumber) {
    max_regno = std::max(max_regno, p);
  }
  for (size_t b = 0; b < parsed_blocks->size(); ++b) {
    const auto& blk = (*parsed_blocks)[b];
    for (size_t i = 0; i < blk.size(); ++i) {
      blk[i].pattern.Visit([&](const RtlExpr& n) {
        if (n.IsPseudoReg()) {
          max_regno = std::max(max_regno, n.RegNo());
        }
      });
      for (const RtlRegNote& note : blk[i].reg_notes) {
        if (note.list_op == RtlOp::kExprList) {
          note.datum.Visit([&](const RtlExpr& n) {
            if (n.IsPseudoReg()) {
              max_regno = std::max(max_regno, n.RegNo());
            }
          });
        }
      }
    }
  }

  for (size_t b = 0; b < parsed_blocks->size(); ++b) {
    const auto& blk = (*parsed_blocks)[b];
    for (size_t def_idx = 0; def_idx + 1 < blk.size(); ++def_idx) {
      const RtlPatternAndNotes& dpn = blk[def_idx];
      if (ScratchDemoteContext::IsBarrierOrBranchOrCall(dpn.pattern) ||
          !ScratchDemoteContext::HasOnlyDeadOrUnusedNotes(dpn)) {
        continue;
      }
      const RtlExpr* dset = extract_single_set(dpn.pattern);
      if (dset == nullptr) {
        continue;
      }
      const RtlExpr& dst = dset->SetDest();
      const RtlExpr& src = dset->SetSrc();
      if (!dst.IsPseudoReg() || dst.flags.Any() || src.IsReg() || src.IsMem() || src.IsConstInt() ||
          src.op == RtlOp::kConstDouble) {
        continue;
      }
      const int p = dst.RegNo();
      if (src.ContainsReg(p) || !out->sideband.reg_renumber.contains(p) ||
          !ctx.IsSingleBlockSingleDefScratch(p, b, /*req_uses=*/1)) {
        continue;
      }
      const int hr = out->sideband.reg_renumber.at(p);
      if (hr < 2 || hr >= 64 || hr == kFramePointerRegno) {
        continue;
      }
      const int nw = std::max(1, MipsHardRegNregs(hr, dst.mode, ctx.gp64, ctx.fp64));
      if (hr + nw > 64) {
        continue;
      }
      bool all_pure_spill = true;
      uint64_t hr_mask = 0;
      for (int w = 0; w < nw; ++w) {
        if (!pure_spill_hrs.contains(hr + w)) {
          all_pure_spill = false;
          break;
        }
        hr_mask |= (uint64_t{1} << (hr + w));
      }
      if (!all_pure_spill) {
        continue;
      }
      for (size_t k = def_idx + 1; k < blk.size(); ++k) {
        const RtlPatternAndNotes& upn = blk[k];
        if (upn.pattern.ContainsReg(p)) {
          if (!ScratchDemoteContext::IsBarrierOrBranchOrCall(upn.pattern) &&
              !pattern_writes_pseudo(upn.pattern, p) &&
              ((*scratch_masks)[b][k] & hr_mask) == hr_mask) {
            const bool has_dead =
                std::any_of(upn.reg_notes.begin(), upn.reg_notes.end(), [&](const RtlRegNote& n) {
                  return n.kind == RtlMachineMode::kRegDead && n.list_op == RtlOp::kExprList &&
                         n.datum.IsPseudoReg() && n.datum.RegNo() == p && n.datum.mode == dst.mode;
                });
            if (has_dead) {
              cands.push_back(DeleteOutputCand{
                  .b = b,
                  .def_idx = def_idx,
                  .use_idx = k,
                  .p = p,
                  .hr = hr,
                  .nw = nw,
                  .hr_mask = hr_mask,
                  .mode = dst.mode,
              });
            }
          }
          break;
        }
        if (ScratchDemoteContext::IsBarrierOrBranchOrCall(upn.pattern) ||
            ctx.InsnTouchesHardReg(upn.pattern, hr, nw, p)) {
          break;
        }
      }
    }
  }
  if (cands.empty()) {
    return;
  }

  for (const DeleteOutputCand& c : cands) {
    const int p_orphan = ++max_regno;
    auto demote_pattern = [&](RtlExpr& root) {
      root.RewriteRegs([&](RtlExpr& r) {
        if (r.IsPseudoReg() && r.RegNo() == c.p) {
          r.SetRegNo(c.hr);
        }
      });
    };
    demote_pattern((*parsed_blocks)[c.b][c.def_idx].pattern);
    demote_pattern((*parsed_blocks)[c.b][c.use_idx].pattern);
    for (RtlRegNote& n : (*parsed_blocks)[c.b][c.use_idx].reg_notes) {
      if (n.list_op != RtlOp::kExprList) {
        continue;
      }
      if (n.kind == RtlMachineMode::kRegDead && n.datum.IsPseudoReg() && n.datum.RegNo() == c.p &&
          n.datum.mode == c.mode) {
        n.datum.SetRegNo(p_orphan);
      } else {
        demote_pattern(n.datum);
      }
    }
    out->sideband.reg_renumber.erase(c.p);
    if (pun_n_sets != nullptr) {
      pun_n_sets->erase(c.p);
    }
    out->sideband.reg_renumber[p_orphan] = c.hr;
    (*scratch_masks)[c.b][c.def_idx] |= c.hr_mask;
    (*scratch_masks)[c.b][c.use_idx] |= c.hr_mask;
  }
}

std::vector<std::vector<uint64_t>> DemoteReloadAndCallerSaveHardScratches(
    const ParsedCompilerFlags& compiler_flags, bool gp64, bool fp64,
    const std::vector<std::vector<int>>& cs_save_span,
    std::vector<std::vector<RtlPatternAndNotes>>* parsed_blocks, RtlControlFlowGraph* out,
    absl::btree_map<int, int>* pun_n_sets, absl::btree_set<int>* pure_spill_hrs_out = nullptr,
    absl::btree_set<int>* orig_explicit_hrs_out = nullptr) {
  if (orig_explicit_hrs_out != nullptr) {
    orig_explicit_hrs_out->clear();
    auto record_hr = [&](const RtlExpr& root) {
      root.Visit([&](const RtlExpr& n) {
        if (n.IsHardReg()) {
          const int hr = n.RegNo();
          const int nw = std::max(1, MipsHardRegNregs(hr, n.mode, gp64, fp64));
          for (int w = 0; w < nw && hr + w < kFirstPseudoRegister; ++w) {
            orig_explicit_hrs_out->insert(hr + w);
          }
        }
      });
    };
    for (const auto& blk : *parsed_blocks) {
      for (const RtlPatternAndNotes& pn : blk) {
        if (pn.pattern.IsParallel()) {
          for (const RtlExpr& ch : pn.pattern.children) {
            if (ch.op != RtlOp::kClobber) record_hr(ch);
          }
        } else if (pn.pattern.op != RtlOp::kClobber) {
          record_hr(pn.pattern);
        }
        for (const RtlExpr& fu : pn.call_fusage) record_hr(fu);
      }
    }
  }
  const absl::flat_hash_map<int, ScratchCandStats> stats =
      CollectScratchCandStats(*parsed_blocks, *out);
  const ScratchDemoteContext ctx{
      .compiler_flags = compiler_flags,
      .gp64 = gp64,
      .fp64 = fp64,
      .stats = stats,
      .out = *out,
  };

  absl::flat_hash_map<int, int> demote_to_hr;
  absl::flat_hash_set<int> proven_spill_output_scratches;
  std::vector<OutputPseudoInputReloadCand> output_pseudo_input_cands;
  absl::btree_set<int> pure_spill_hrs;

  DemoteO0Mulsidi3SpillScratches(ctx, *parsed_blocks, &demote_to_hr);
  DemoteO0MdSecondarySpillScratches(ctx, *parsed_blocks, &demote_to_hr);
  DemoteCrossBankFprReloadScratches(ctx, *parsed_blocks, &demote_to_hr);
  DemoteEarlyclobberDiAndMovstrsiScratches(ctx, *parsed_blocks, &demote_to_hr);
  DemoteProvenReloadSpillScratches(ctx, cs_save_span, *parsed_blocks, &demote_to_hr,
                                   &proven_spill_output_scratches, &output_pseudo_input_cands,
                                   &pure_spill_hrs);
  DemoteInheritedSpillOutputFprScratches(gp64, fp64, stats, proven_spill_output_scratches,
                                         *parsed_blocks, *out, &demote_to_hr);
  if (compiler_flags.opt_level > 0) {
    DemoteRematerializedConstDoubleScratches(gp64, fp64, stats, *parsed_blocks, *out,
                                             &demote_to_hr);
  }
  MergeOutputPseudoInputReloads(output_pseudo_input_cands, &demote_to_hr, parsed_blocks, out,
                                pun_n_sets);
  DemoteSpilledParallelClobberPseudos(gp64, fp64, stats, pure_spill_hrs, *parsed_blocks, *out,
                                      &demote_to_hr);
  absl::erase_if(demote_to_hr, [](const auto& kv) { return kv.second == kFramePointerRegno; });
  std::vector<std::vector<uint64_t>> scratch_masks =
      ApplyDemotedReloadScratches(gp64, fp64, demote_to_hr, parsed_blocks, out, pun_n_sets);
  DemoteDeleteOutputReloadPseudosOnPureSpillRegs(ctx, pure_spill_hrs, &scratch_masks, parsed_blocks,
                                                 out, pun_n_sets);
  if (pure_spill_hrs_out != nullptr) {
    *pure_spill_hrs_out = std::move(pure_spill_hrs);
  }
  return scratch_masks;
}

void SyncLiveProbeFromParsedBlocks(
    const CompilationProfile& profile,
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks,
    RtlControlFlowGraph* live_probe, bool update_reg_notes = true,
    std::vector<std::vector<RtlPatternAndNotes>>* out_live_blocks = nullptr,
    std::vector<std::vector<uint8_t>>* out_live_valid = nullptr,
    bool skip_instruction_string_formatting = false) {
  const bool opt_enabled = ParseCompilationProfileFlags(profile).opt_level > 0;
  for (size_t b = 0; b < all_parsed_blocks.size(); ++b) {
    RtlBasicBlock& blk = live_probe->rpo_blocks[b];
    const size_t n = all_parsed_blocks[b].size();
    const bool aligned_rtl_insns = (blk.rtl_insns.size() == n);
    const bool aligned_insns = (blk.instructions.size() == n);
    blk.instructions.resize(n);
    const bool defer_fmt_to_liveness =
        skip_instruction_string_formatting || (opt_enabled && update_reg_notes && aligned_insns);
    for (size_t i = 0; i < n; ++i) {
      const RtlPatternAndNotes& pn = all_parsed_blocks[b][i];
      if (!defer_fmt_to_liveness || pn.pattern.op == RtlOp::kNote ||
          pn.pattern.op == RtlOp::kUnknown) {
        blk.instructions[i] = FormatGccPrintRtlPatternAndNotes(
            pn.pattern, pn.reg_notes, pn.bracketed_notes, /*call_fusage=*/{});
      }
      if (aligned_rtl_insns) {
        if (!defer_fmt_to_liveness || pn.pattern.op == RtlOp::kNote ||
            pn.pattern.op == RtlOp::kUnknown) {
          blk.rtl_insns[i].canonical_pattern = blk.instructions[i];
          blk.rtl_insns[i].loop_note_kind = ParseRtlLoopNoteKind(blk.instructions[i]);
        }
        if (pn.has_explicit_call_fusage) {
          blk.rtl_insns[i].has_explicit_call_fusage = true;
          blk.rtl_insns[i].call_fusage = pn.call_fusage;
        } else {
          blk.rtl_insns[i].has_explicit_call_fusage = false;
          blk.rtl_insns[i].call_fusage.clear();
        }
      }
    }
    if (!aligned_rtl_insns) {
      blk.SyncRtlInsnsFromInstructions();
      for (size_t i = 0; i < blk.rtl_insns.size() && i < n; ++i) {
        if (all_parsed_blocks[b][i].has_explicit_call_fusage &&
            !blk.rtl_insns[i].has_explicit_call_fusage) {
          blk.rtl_insns[i].has_explicit_call_fusage = true;
          blk.rtl_insns[i].call_fusage = all_parsed_blocks[b][i].call_fusage;
        }
      }
    }
  }
  ReconstructRtlLiveness(
      live_probe, profile,
      RtlLivenessOptions{
          .reload_completed = false,
          .update_reg_notes = update_reg_notes,
          .preserve_phantom_pseudos = true,
          .apply_post_sched_and_equiv_live_length = true,
          .include_call_reg_notes = true,
          .pre_parsed_blocks = &all_parsed_blocks,
          .out_parsed_blocks = out_live_blocks,
          .out_parsed_valid = out_live_valid,
          .skip_instruction_string_formatting = skip_instruction_string_formatting,
      });
}

// Identifies the single-register MD output register (`64 hi` / `65 lo`) and
// whether a `PARALLEL` producer matches `config/mips/mips.md:848-853`
// (`mulsi3_internal` `"=l"`), `986-998, 1037-1077` (`smulsi3_highpart` /
// `umulsi3_highpart` / `smuldi3_highpart` / `umuldi3_highpart` `"=h"`), or
// `-O0 && !gp64` `963-972, 1014-1023` (`mulsidi3_internal`/`umulsidi3_internal`
// `"=x"`) via shared `mips_reg_alloc_common` classifiers.
bool ClassifyHardMdProducer(const RtlExpr& pat, const ParsedCompilerFlags& compiler_flags,
                            const MipsTargetConfig& mips_cfg, int* md_hr_out,
                            RtlMachineMode* md_mode_out, bool* is_o0_di_md_out) {
  if (pat.op != RtlOp::kParallel || pat.children.size() < 2 || !pat.children[0].IsSet() ||
      !pat.children[0].SetDest().IsHardReg()) {
    return false;
  }
  const int md_hr = pat.children[0].SetDest().RegNo();
  const RtlMachineMode md_mode = pat.children[0].SetDest().mode;
  if (md_hr != kHiRegnum && md_hr != kLoRegnum) {
    return false;
  }
  constexpr int kProbePseudo = 1000000;
  RtlExpr probe = pat;
  probe.children[0].children[0] = RtlExpr::MakeReg(md_mode, kProbePseudo);
  absl::btree_map<int, MipsRegClass> single_md;
  CollectSingleRegMdOutputClasses(probe, mips_cfg, &single_md);
  if (auto it = single_md.find(kProbePseudo);
      it != single_md.end() && md_mode == RtlMachineMode::kSI) {
    if ((md_hr == kHiRegnum && it->second == MipsRegClass::kHiReg) ||
        (md_hr == kLoRegnum && it->second == MipsRegClass::kLoReg)) {
      *md_hr_out = md_hr;
      *md_mode_out = md_mode;
      *is_o0_di_md_out = false;
      return true;
    }
  }
  if (compiler_flags.opt_level == 0 && !mips_cfg.gp_64bit && md_hr == kHiRegnum &&
      md_mode == RtlMachineMode::kDI && pat.children.size() == 2 &&
      pat.children[1].op == RtlOp::kClobber) {
    absl::btree_set<int> di_mults;
    CollectDiMultDestRegs(probe, &di_mults);
    if (di_mults.contains(kProbePseudo)) {
      *md_hr_out = md_hr;
      *md_mode_out = md_mode;
      *is_o0_di_md_out = true;
      return true;
    }
  }
  return false;
}

struct MdPromoCandidate {
  size_t prod_idx = 0;
  size_t mv_idx = 0;
  size_t use_idx = 0;
  std::optional<size_t> shared_output_store_idx;
  int p_scratch = -1;
  int md_hr = -1;
  int scratch_gpr = -1;
  RtlMachineMode mode = RtlMachineMode::kSI;
};

// Mirrors `local-alloc.c:76-77, 472-474` and `local_alloc_model.cc:70-79`:
// returns true when `p`'s preferred class is `CLASS_LIKELY_SPILLED_P` and an
// alternate class exists, so `local_alloc` skips `p` and leaves it for
// `global_alloc`.
bool IsLikelySpilledLocalPseudo(int p, const MipsCfgRegAllocSummary& summary) {
  if (const auto fc_it = summary.float_pseudo_reg_classes.find(p);
      fc_it != summary.float_pseudo_reg_classes.end()) {
    return fc_it->second.alt_class != MipsRegClass::kNoRegs &&
           IsMipsRegClassLikelySpilled(fc_it->second.pref_class);
  }
  const auto sit = summary.pseudo_summaries.find(p);
  return sit != summary.pseudo_summaries.end() && sit->second.def_count_in_block == 1 &&
         sit->second.single_reg_md_class != MipsRegClass::kNoRegs &&
         !sit->second.used_in_mem_address && sit->second.total_read_count <= 1;
}

// Forward-verifies candidate single-block `MD_REGS` (`64 hi` / `65 lo`) pseudo
// promotions in block `b` against `regclass.c` (`local-alloc.c:76-77, 472-474`
// `CLASS_LIKELY_SPILLED_P`), `global.c:365-430, 904-1193`, and
// `reload1.c:715-719, 1611-1890, 3445` (`spill_hard_reg`) via
// `BuildGlobalAllocModel` + `SimulateGlobalAlloc`.
bool VerifyBlockMdPromotionsWithGlobalModel(
    size_t b, const CompilationProfile& profile, const MipsTargetConfig& mips_cfg,
    const std::vector<std::vector<RtlPatternAndNotes>>& parsed_blocks,
    const RtlControlFlowGraph& out, const std::vector<MdPromoCandidate>& promos,
    const absl::btree_set<size_t>& covered_md_insns) {
  RtlControlFlowGraph trial = out;
  std::vector<std::vector<RtlPatternAndNotes>> trial_blocks = parsed_blocks;
  auto& tblk = trial_blocks[b];
  absl::btree_set<int> promoted_pseudos;
  for (const MdPromoCandidate& pr : promos) {
    promoted_pseudos.insert(pr.p_scratch);
    const RtlFlags md_flags = tblk[pr.prod_idx].pattern.children[0].SetDest().flags;
    tblk[pr.prod_idx].pattern.children[0].children[0] =
        RtlExpr::MakeReg(pr.mode, pr.p_scratch, md_flags);
    tblk[pr.mv_idx] = RtlPatternAndNotes{.pattern = RtlExpr::MakeNote("NOTE_INSN_DELETED")};
    if (pr.shared_output_store_idx.has_value()) {
      if (tblk[pr.use_idx].pattern.IsSet() && tblk[pr.use_idx].pattern.SetDest().IsPseudoReg() &&
          tblk[pr.use_idx].pattern.SetDest().RegNo() == pr.p_scratch) {
        tblk[pr.use_idx].pattern.children[0].SetRegNo(pr.scratch_gpr);
      }
      tblk[*pr.shared_output_store_idx].pattern.Mutate([&](RtlExpr& n) {
        if (n.IsPseudoReg() && n.RegNo() == pr.p_scratch) {
          n.SetRegNo(pr.scratch_gpr);
        }
      });
      for (RtlRegNote& n : tblk[*pr.shared_output_store_idx].reg_notes) {
        n.datum.Mutate([&](RtlExpr& e) {
          if (e.IsPseudoReg() && e.RegNo() == pr.p_scratch) {
            e.SetRegNo(pr.scratch_gpr);
          }
        });
      }
    }
    for (RtlRegNote& n : tblk[pr.use_idx].reg_notes) {
      if (n.kind == RtlMachineMode::kRegDead && n.datum.op == RtlOp::kReg &&
          n.datum.RegNo() == pr.md_hr) {
        n.datum = RtlExpr::MakeReg(pr.mode, pr.p_scratch, md_flags);
      }
    }
    trial.sideband.reg_renumber.erase(pr.p_scratch);
  }
  // Restore `match_scratch` MD clobbers on non-promoted `PARALLEL`s in block
  // `b` so `CollectHardAndScratchMdNeeds` models `reload1.c:1611-1890, 3445` MD
  // reload needs accurately.
  HardRegSet non_covered_hard_md_needs;
  for (size_t i = 0; i < tblk.size(); ++i) {
    if (covered_md_insns.contains(i)) {
      continue;
    }
    RtlExpr& pat = tblk[i].pattern;
    if (IsMipsMatchScratchParallel(pat)) {
      for (const MipsMatchScratchSpec& sp : CollectMipsMatchScratchSpecs(pat, mips_cfg)) {
        if ((sp.reg_class == MipsRegClass::kHiReg || sp.reg_class == MipsRegClass::kLoReg ||
             sp.reg_class == MipsRegClass::kHiloReg || sp.reg_class == MipsRegClass::kMdRegs) &&
            sp.parallel_child_idx < pat.children.size() &&
            pat.children[sp.parallel_child_idx].op == RtlOp::kClobber &&
            !pat.children[sp.parallel_child_idx].children.empty()) {
          pat.children[sp.parallel_child_idx].children[0] = RtlExpr::MakeScratch(sp.mode.mode);
        }
      }
    }
    pat.Visit([&](const RtlExpr& n) {
      if (n.op != RtlOp::kReg || n.IsArgPointerReg()) {
        return;
      }
      int hr = n.RegNo();
      if (hr >= kFirstPseudoRegister) {
        const auto rit = trial.sideband.reg_renumber.find(hr);
        hr = (rit != trial.sideband.reg_renumber.end()) ? rit->second : -1;
      }
      if (hr == kHiRegnum || hr == kLoRegnum) {
        non_covered_hard_md_needs.SetBit(hr);
      }
    });
  }
  SyncLiveProbeFromParsedBlocks(profile, trial_blocks, &trial);
  const MipsCfgRegAllocSummary summary = AnalyzeCfgForMipsRegAlloc(trial, trial, mips_cfg);
  for (const MdPromoCandidate& pr : promos) {
    const MipsRegClass want_cls =
        (pr.md_hr == kHiRegnum) ? MipsRegClass::kHiReg : MipsRegClass::kLoReg;
    MipsRegClass got_pref = MipsRegClass::kNoRegs;
    MipsRegClass got_alt = MipsRegClass::kNoRegs;
    if (auto fc_it = summary.float_pseudo_reg_classes.find(pr.p_scratch);
        fc_it != summary.float_pseudo_reg_classes.end()) {
      got_pref = fc_it->second.pref_class;
      got_alt = fc_it->second.alt_class;
    } else if (auto s_it = summary.pseudo_summaries.find(pr.p_scratch);
               s_it != summary.pseudo_summaries.end() && s_it->second.total_def_count == 1 &&
               s_it->second.total_read_count <= 1 && !s_it->second.used_in_mem_address) {
      got_pref = s_it->second.single_reg_md_class;
      got_alt = MipsRegClass::kGrRegs;
    }
    if (got_pref != want_cls || got_alt != MipsRegClass::kGrRegs ||
        !IsMipsRegClassLikelySpilled(got_pref)) {
      return false;
    }
  }
  // Keep only non-promoted single-block local pseudos in `local_reg_renumber`
  // so `BuildGlobalAllocModel` allocates every promoted MD pseudo (and any
  // competing global pseudo) through `global_alloc` + `reload` MD spills.
  for (auto it = trial.sideband.reg_renumber.begin(); it != trial.sideband.reg_renumber.end();) {
    const int p = it->first;
    const auto sum_it = summary.pseudo_summaries.find(p);
    const auto d_it = trial.sideband.reg_n_deaths.find(p);
    const bool is_local =
        !promoted_pseudos.contains(p) && !summary.live_at_any_block_start.contains(p) &&
        sum_it != summary.pseudo_summaries.end() && sum_it->second.blocks_referenced.size() == 1 &&
        sum_it->second.has_set_in_block && !sum_it->second.used_before_set &&
        !sum_it->second.alive_after_redef && sum_it->second.note_deaths == 1 &&
        d_it != trial.sideband.reg_n_deaths.end() && d_it->second == 1 &&
        !IsLikelySpilledLocalPseudo(p, summary) && it->second != kFramePointerRegno;
    if (!is_local) {
      trial.sideband.reg_renumber.erase(it++);
    } else {
      ++it;
    }
  }
  const RtlControlFlowGraph empty_greg;
  GlobalAllocModel gm = BuildGlobalAllocModel(
      trial, trial, empty_greg, mips_cfg, summary.pseudo_summaries, summary.pseudo_modes,
      summary.float_pseudo_reg_classes, summary.scratch_hard_regs);
  if (b < gm.block_hard_md_needs.size()) {
    gm.block_hard_md_needs[b].Ior(non_covered_hard_md_needs);
  }
  const SimResult sim =
      SimulateGlobalAlloc(gm, SortAllocnoOrder(gm), /*simulate_reload_spills=*/true);
  for (const MdPromoCandidate& pr : promos) {
    if (pr.p_scratch >= static_cast<int>(sim.reg_renumber.size()) ||
        sim.reg_renumber[pr.p_scratch] != pr.md_hr) {
      return false;
    }
  }
  return true;
}

// Reverses `alter_reg` on single-block `MD_REGS` (`64 hi` / `65 lo`) pseudos
// (`local-alloc.c:76-77, 472-474` `CLASS_LIKELY_SPILLED_P`) whose sole consumer
// required a GPR `"d"` input reload (`mflo`/`mfhi $gpr`), restoring
// `reg_renumber[p] = 64|65` and `(set (reg:M gpr) (reg:M p))` when verified by
// `global_alloc_model` (at `-O>0`) or `-O0` `mulsidi3 -> mem:DI` (`stupid.c`).
bool PromoteNonConflictingSingleBlockMdPseudos(
    const CompilationProfile& profile, const ParsedCompilerFlags& compiler_flags,
    std::vector<std::vector<RtlPatternAndNotes>>* parsed_blocks, RtlControlFlowGraph* out) {
  bool any_promoted = false;
  const MipsTargetConfig mips_cfg = ExtractMipsTargetConfig(compiler_flags);
  struct MdPseudoSummary {
    int def_count = 0;
    int use_count = 0;
    size_t first_block = 0;
    bool seen_block = false;
    bool multi_block = false;
    bool has_flags = false;
    bool blocked = false;
  };
  absl::btree_map<int, MdPseudoSummary> summaries;
  for (size_t b = 0; b < parsed_blocks->size(); ++b) {
    for (const RtlPatternAndNotes& pn : (*parsed_blocks)[b]) {
      auto rec = [&](const RtlExpr& r, bool is_def, bool is_use, bool blk_flag) {
        if (!r.IsPseudoReg()) {
          return;
        }
        MdPseudoSummary& s = summaries[r.RegNo()];
        if (!s.seen_block) {
          s.seen_block = true;
          s.first_block = b;
        } else if (s.first_block != b) {
          s.multi_block = true;
        }
        if (is_def) ++s.def_count;
        if (is_use) ++s.use_count;
        if (r.flags.Any()) s.has_flags = true;
        if (blk_flag) s.blocked = true;
      };
      if (pn.pattern.op == RtlOp::kUse || pn.pattern.op == RtlOp::kSequence) {
        pn.pattern.Visit([&](const RtlExpr& n) { rec(n, false, false, true); });
      } else if (pn.pattern.IsSet()) {
        if (pn.pattern.SetDest().IsPseudoReg()) {
          rec(pn.pattern.SetDest(), true, false, false);
        } else {
          pn.pattern.SetDest().Visit([&](const RtlExpr& n) {
            rec(n, pn.pattern.SetDest().op != RtlOp::kMem, true,
                pn.pattern.SetDest().op != RtlOp::kMem);
          });
        }
        pn.pattern.SetSrc().Visit([&](const RtlExpr& n) { rec(n, false, true, false); });
      } else {
        pn.pattern.Visit([&](const RtlExpr& n) { rec(n, false, true, true); });
      }
      for (const RtlExpr& fu : pn.call_fusage) {
        fu.Visit([&](const RtlExpr& n) { rec(n, false, false, true); });
      }
      for (const RtlRegNote& note : pn.reg_notes) {
        if (note.list_op == RtlOp::kExprList && note.kind != RtlMachineMode::kRegDead &&
            note.kind != RtlMachineMode::kRegUnused) {
          note.datum.Visit([&](const RtlExpr& n) {
            if (n.IsPseudoReg()) {
              summaries[n.RegNo()].blocked = true;
            }
          });
        }
      }
    }
  }

  auto eff_hr = [&](const RtlExpr& r) -> int {
    if (r.op != RtlOp::kReg || r.IsArgPointerReg()) {
      return -1;
    }
    if (r.RegNo() < kFirstPseudoRegister) {
      return r.RegNo();
    }
    const auto it = out->sideband.reg_renumber.find(r.RegNo());
    return (it != out->sideband.reg_renumber.end()) ? it->second : -1;
  };
  auto is_ctrl = [](const RtlExpr& pat) -> bool {
    if (ContainsCallOp(pat) || pat.op == RtlOp::kReturn || pat.op == RtlOp::kCodeLabel ||
        pat.op == RtlOp::kBarrier || pat.op == RtlOp::kSequence || pat.op == RtlOp::kNote) {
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
  };

  for (size_t b = 0; b < parsed_blocks->size(); ++b) {
    auto& blk = (*parsed_blocks)[b];
    std::vector<MdPromoCandidate> promos;
    absl::btree_set<size_t> covered_md_insns;
    for (size_t i = 0; i + 2 < blk.size(); ++i) {
      int md_hr = -1;
      RtlMachineMode md_mode = RtlMachineMode::kSI;
      bool is_o0_di_md = false;
      if (!ClassifyHardMdProducer(blk[i].pattern, compiler_flags, mips_cfg, &md_hr, &md_mode,
                                  &is_o0_di_md)) {
        continue;
      }
      size_t mv_idx = blk.size();
      for (size_t k = i + 1; k < blk.size(); ++k) {
        const RtlExpr& pk = blk[k].pattern;
        if (pk.IsSet() && pk.SetDest().IsPseudoReg() && pk.SetDest().mode == md_mode &&
            pk.SetSrc().IsHardReg() && pk.SetSrc().mode == md_mode &&
            pk.SetSrc().RegNo() == md_hr) {
          mv_idx = k;
          break;
        }
        if (is_ctrl(pk) || InsnTouchesMdRegsOrCall(pk)) {
          break;
        }
      }
      if (mv_idx >= blk.size()) {
        continue;
      }
      const bool dead_on_mv = std::any_of(
          blk[mv_idx].reg_notes.begin(), blk[mv_idx].reg_notes.end(), [&](const RtlRegNote& n) {
            return n.kind == RtlMachineMode::kRegDead && n.datum.op == RtlOp::kReg &&
                   n.datum.RegNo() == md_hr;
          });
      if (dead_on_mv) {
        continue;
      }
      const int p_scr = blk[mv_idx].pattern.SetDest().RegNo();
      const auto sit = summaries.find(p_scr);
      const auto rit = out->sideband.reg_renumber.find(p_scr);
      const bool simple_single_use =
          (sit != summaries.end() && sit->second.def_count == 1 && sit->second.use_count == 1);
      // Also handle the reload reuse case (`reload1.c:4903` `choose_reload_regs`,
      // `reload1.c:5641` `emit_reload_insns`) where the same spill GPR holds
      // both the `MD_REGS -> GR_REGS` input reload and the consumer's spilled
      // output reload `(set gpr (op gpr ...)) ; (set mem gpr)`, causing
      // `InvertAlterReg` to coalesce both defs into `def_count == 2, use_count == 2`.
      const bool shared_output_reload_candidate =
          (!is_o0_di_md && sit != summaries.end() && sit->second.def_count == 2 &&
           sit->second.use_count == 2);
      if (sit == summaries.end() || sit->second.multi_block || sit->second.first_block != b ||
          (!simple_single_use && !shared_output_reload_candidate) || sit->second.has_flags ||
          sit->second.blocked || rit == out->sideband.reg_renumber.end() || rit->second < 2 ||
          rit->second > 25 || (is_o0_di_md && ((rit->second % 2) != 0 || rit->second > 24))) {
        continue;
      }
      const int gpr = rit->second;
      const int gpr_span = is_o0_di_md ? 2 : 1;
      size_t use_idx = blk.size();
      for (size_t k = mv_idx + 1; k < blk.size(); ++k) {
        if (blk[k].pattern.ContainsReg(p_scr)) {
          use_idx = k;
          break;
        }
        bool touches_gpr = false;
        blk[k].pattern.Visit([&](const RtlExpr& n) {
          if (n.op == RtlOp::kReg && !n.IsArgPointerReg()) {
            const int nhr = eff_hr(n);
            if (nhr >= gpr && nhr < gpr + gpr_span) {
              touches_gpr = true;
            }
          }
        });
        if (is_ctrl(blk[k].pattern) || InsnTouchesMdRegsOrCall(blk[k].pattern) || touches_gpr) {
          break;
        }
      }
      if (use_idx >= blk.size() || !blk[use_idx].pattern.IsSet() || is_ctrl(blk[use_idx].pattern)) {
        continue;
      }
      const RtlExpr& up = blk[use_idx].pattern;
      const RtlOp uop = up.SetSrc().op;
      // Only consumers that require a GPR `"d"` input reload (`reload.c` +
      // `config/mips/mips.md:3037-3048, 3290-3300`, where plain `REG <- HI/LO`
      // moves do not need a reload copy) are eligible.
      const bool non_fp =
          up.SetDest().mode != RtlMachineMode::kSF && up.SetDest().mode != RtlMachineMode::kDF &&
          up.SetSrc().mode != RtlMachineMode::kSF && up.SetSrc().mode != RtlMachineMode::kDF;
      const bool needs_gpr_input_reload =
          is_o0_di_md ? (uop == RtlOp::kReg && up.SetDest().op == RtlOp::kMem &&
                         up.SetDest().mode == RtlMachineMode::kDI && up.SetSrc().IsPseudoReg() &&
                         up.SetSrc().RegNo() == p_scr && !up.SetDest().ContainsReg(p_scr))
                      : ((uop == RtlOp::kFloat && up.SetDest().IsReg() &&
                          eff_hr(up.SetDest()) >= kFirstFprRegnum &&
                          eff_hr(up.SetDest()) <= kLastFprRegnum) ||
                         (compiler_flags.opt_level > 0 && uop == RtlOp::kReg && non_fp &&
                          up.SetDest().op == RtlOp::kMem && up.SetSrc().IsPseudoReg() &&
                          up.SetSrc().RegNo() == p_scr) ||
                         (non_fp && up.SetDest().IsReg() && uop != RtlOp::kReg &&
                          uop != RtlOp::kMem && !InsnTouchesMdRegsOrCall(up) &&
                          uop != RtlOp::kFloat && uop != RtlOp::kUnsignedFloat));
      if (!needs_gpr_input_reload) {
        continue;
      }
      const bool has_dead_p_or_gpr = std::any_of(
          blk[use_idx].reg_notes.begin(), blk[use_idx].reg_notes.end(), [&](const RtlRegNote& n) {
            return n.kind == RtlMachineMode::kRegDead && n.datum.op == RtlOp::kReg &&
                   (n.datum.RegNo() == p_scr || n.datum.RegNo() == gpr);
          });
      if (compiler_flags.opt_level > 0 && has_dead_p_or_gpr) {
        continue;
      }
      std::optional<size_t> shared_output_store_idx;
      if (shared_output_reload_candidate) {
        if (!up.SetDest().IsPseudoReg() || up.SetDest().RegNo() != p_scr ||
            up.SetDest().mode != md_mode || !up.SetSrc().ContainsReg(p_scr)) {
          continue;
        }
        size_t st_idx = blk.size();
        for (size_t k = use_idx + 1; k < blk.size(); ++k) {
          const RtlExpr& pk = blk[k].pattern;
          if (pk.IsSet() && pk.SetDest().op == RtlOp::kMem && pk.SetSrc().IsPseudoReg() &&
              pk.SetSrc().RegNo() == p_scr && pk.SetSrc().mode == md_mode &&
              !pk.SetDest().ContainsReg(p_scr)) {
            st_idx = k;
            break;
          }
          if (is_ctrl(pk) || pk.ContainsReg(p_scr)) {
            break;
          }
        }
        if (st_idx >= blk.size()) {
          continue;
        }
        shared_output_store_idx = st_idx;
      }
      promos.push_back(MdPromoCandidate{
          .prod_idx = i,
          .mv_idx = mv_idx,
          .use_idx = use_idx,
          .shared_output_store_idx = shared_output_store_idx,
          .p_scratch = p_scr,
          .md_hr = md_hr,
          .scratch_gpr = gpr,
          .mode = md_mode,
      });
      covered_md_insns.insert(i);
      covered_md_insns.insert(mv_idx);
    }
    if (promos.empty()) {
      continue;
    }
    if (compiler_flags.opt_level > 0 &&
        !VerifyBlockMdPromotionsWithGlobalModel(b, profile, mips_cfg, *parsed_blocks, *out, promos,
                                                covered_md_insns)) {
      continue;
    }
    for (const MdPromoCandidate& pr : promos) {
      const RtlFlags md_flags = blk[pr.prod_idx].pattern.children[0].SetDest().flags;
      out->sideband.reg_renumber[pr.p_scratch] = pr.md_hr;
      blk[pr.prod_idx].pattern.children[0].children[0] =
          RtlExpr::MakeReg(pr.mode, pr.p_scratch, md_flags);
      blk[pr.mv_idx].pattern = RtlExpr::MakeSet(RtlExpr::MakeReg(pr.mode, pr.scratch_gpr),
                                                RtlExpr::MakeReg(pr.mode, pr.p_scratch, md_flags));
      blk[pr.use_idx].pattern.Mutate([&](RtlExpr& n) {
        if (n.IsPseudoReg() && n.RegNo() == pr.p_scratch) {
          n.SetRegNo(pr.scratch_gpr);
        }
      });
      if (pr.shared_output_store_idx.has_value()) {
        blk[*pr.shared_output_store_idx].pattern.Mutate([&](RtlExpr& n) {
          if (n.IsPseudoReg() && n.RegNo() == pr.p_scratch) {
            n.SetRegNo(pr.scratch_gpr);
          }
        });
        for (RtlRegNote& n : blk[*pr.shared_output_store_idx].reg_notes) {
          n.datum.Mutate([&](RtlExpr& e) {
            if (e.IsPseudoReg() && e.RegNo() == pr.p_scratch) {
              e.SetRegNo(pr.scratch_gpr);
            }
          });
        }
      }
      auto& notes = blk[pr.use_idx].reg_notes;
      notes.erase(std::remove_if(notes.begin(), notes.end(),
                                 [&](const RtlRegNote& n) {
                                   return n.kind == RtlMachineMode::kRegDead &&
                                          n.datum.op == RtlOp::kReg &&
                                          (n.datum.RegNo() == pr.p_scratch ||
                                           n.datum.RegNo() == pr.scratch_gpr);
                                 }),
                  notes.end());
      for (RtlRegNote& n : notes) {
        if (n.kind == RtlMachineMode::kRegDead && n.datum.op == RtlOp::kReg &&
            n.datum.RegNo() == pr.md_hr) {
          n.datum = RtlExpr::MakeReg(pr.mode, pr.p_scratch, md_flags);
        }
      }
      any_promoted = true;
    }
  }
  return any_promoted;
}

void UnifyO0NoConflictBlockClobberAndSelfMove(
    std::vector<std::vector<RtlPatternAndNotes>>* parsed_blocks, RtlControlFlowGraph* out) {
  for (auto& blk : *parsed_blocks) {
    for (size_t c_idx = 0; c_idx + 3 < blk.size(); ++c_idx) {
      const RtlExpr& cpat = blk[c_idx].pattern;
      if (cpat.op != RtlOp::kClobber || cpat.children.size() != 1 ||
          !cpat.children[0].IsHardReg() || cpat.children[0].mode != RtlMachineMode::kDI ||
          cpat.children[0].flags.integrated) {
        continue;
      }
      const int hr = cpat.children[0].RegNo();
      if (hr < 2 || hr > 24 || (hr % 2) != 0) {
        continue;
      }
      for (size_t k = c_idx + 1; k + 2 < blk.size(); ++k) {
        const RtlExpr& p0 = blk[k].pattern;
        const RtlExpr& p1 = blk[k + 1].pattern;
        const RtlExpr& mv = blk[k + 2].pattern;
        if (p0.IsSet() && p1.IsSet() && mv.IsSet() && p0.SetDest().IsHardReg() &&
            p1.SetDest().IsHardReg() && p0.SetDest().mode == RtlMachineMode::kSI &&
            p1.SetDest().mode == RtlMachineMode::kSI && mv.SetDest().IsPseudoReg() &&
            mv.SetDest().mode == RtlMachineMode::kDI && mv.SetSrc().IsHardReg() &&
            mv.SetSrc().mode == RtlMachineMode::kDI && mv.SetSrc().RegNo() == hr) {
          const int r0 = p0.SetDest().RegNo();
          const int r1 = p1.SetDest().RegNo();
          const int p = mv.SetDest().RegNo();
          const auto rit = out->sideband.reg_renumber.find(p);
          if (((r0 == hr && r1 == hr + 1) || (r0 == hr + 1 && r1 == hr)) &&
              rit != out->sideband.reg_renumber.end() && rit->second == hr) {
            const RtlExpr p_reg = RtlExpr::MakeReg(RtlMachineMode::kDI, p, mv.SetDest().flags);
            blk[c_idx].pattern.children[0] = p_reg;
            blk[k + 2].pattern.children[1] = p_reg;
            c_idx = k + 2;
            break;
          }
        }
        if (ContainsCallOp(p0) || p0.op == RtlOp::kCodeLabel || p0.op == RtlOp::kBarrier ||
            (p0.IsSet() && p0.SetDest().op == RtlOp::kPc) || p0.ContainsReg(hr) ||
            p0.ContainsReg(hr + 1)) {
          break;
        }
      }
    }
  }
}

// Mirrors `reload1.c:2352-2358` (`alter_reg` -> `assign_stack_local(..., -1)`
// with MIPS `BIGGEST_ALIGNMENT == 8` and big-endian offset `slot_base + (8 - sz)`)
// and `invert_reload.cc:3110-3200`: reload spill slots occupy only the contiguous
// upper 8-byte suffix above any pre-reload local aggregate, address-taken slot,
// `REG_EQUIV` stack slot, or non-big-endian-aligned access (e.g. `SImode` at
// `slot_base + 0` inside a local `s32[]` stack array).
absl::flat_hash_set<int64_t> CollectReloadSpillSlotOffsets(
    const std::vector<std::vector<RtlPatternAndNotes>>& parsed_blocks,
    const std::vector<std::vector<int>>& cs_save_span,
    const std::vector<std::vector<int>>& cs_restore_span, int base_regno, int frame_size_bytes,
    int outgoing_args_size, bool gp64) {
  absl::flat_hash_set<int64_t> result;
  if (frame_size_bytes <= 0) {
    return result;
  }
  const int64_t min_off = std::max(0, outgoing_args_size);
  const int64_t max_off = min_off + frame_size_bytes;
  const int num_slots = static_cast<int>((max_off - min_off) / 8);
  struct SlotCheck {
    bool hard_invalidated = false;
    bool non_bigend_off = false;
    bool has_access = false;
    bool has_store = false;
    bool has_load = false;
    absl::btree_set<std::pair<int64_t, RtlMachineMode>> accesses;
  };
  std::vector<SlotCheck> slots(static_cast<size_t>(std::max(0, num_slots)));
  absl::flat_hash_map<int64_t, int> stored_off_bytes;
  absl::flat_hash_set<int64_t> loaded_word_offs;
  int min_escaped_slot = num_slots;

  auto record_slot_mem = [&](const RtlExpr& mem, int64_t off, bool force_invalidate, bool is_store,
                             bool is_load) {
    if (num_slots <= 0 || off < min_off || off >= max_off) {
      return;
    }
    const int sz = std::max(1, MipsModeByteSize(mem.mode));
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
    sc.has_access = true;
    sc.accesses.insert({off, mem.mode});
    if (is_store) {
      sc.has_store = true;
    }
    if (is_load) {
      sc.has_load = true;
    }
  };

  auto scan_expr = [&](auto& self, const RtlExpr& expr, bool in_set_dest) -> void {
    if (expr.op == RtlOp::kSequence) {
      for (const RtlExpr& sub : expr.children) {
        if (!sub.children.empty()) {
          self(self, sub.children[0], /*in_set_dest=*/false);
        }
      }
      return;
    }
    if (expr.op == RtlOp::kSet && expr.children.size() == 2) {
      if (expr.children[0].op == RtlOp::kMem && expr.children[0].children.size() == 1) {
        const std::optional<int64_t> off =
            ExtractBaseRelativeConstOffset(expr.children[0].children[0], base_regno);
        if (off.has_value() && *off >= min_off && *off < max_off) {
          record_slot_mem(expr.children[0], *off, /*force_invalidate=*/false,
                          /*is_store=*/true, /*is_load=*/false);
          if (!expr.children[0].flags.volatil && !expr.children[0].flags.in_struct &&
              expr.children[0].mode != RtlMachineMode::kBlk && expr.children[1].op == RtlOp::kReg &&
              expr.children[1].RegNo() >= 0 && expr.children[1].RegNo() < kFirstPseudoRegister) {
            const int sz = std::max(4, MipsModeByteSize(expr.children[0].mode));
            stored_off_bytes[*off] = std::max(stored_off_bytes[*off], sz);
          }
        }
      }
      self(self, expr.children[0], /*in_set_dest=*/true);
      self(self, expr.children[1], /*in_set_dest=*/false);
      return;
    }
    if (expr.op == RtlOp::kMem && expr.children.size() == 1) {
      const std::optional<int64_t> off =
          ExtractBaseRelativeConstOffset(expr.children[0], base_regno);
      if (off.has_value()) {
        if (*off >= min_off && *off < max_off) {
          record_slot_mem(expr, *off, /*force_invalidate=*/false,
                          /*is_store=*/in_set_dest, /*is_load=*/!in_set_dest);
        }
        if (!in_set_dest && !expr.flags.volatil && !expr.flags.in_struct &&
            expr.mode != RtlMachineMode::kBlk && *off >= min_off && *off < max_off) {
          const int sz = std::max(4, MipsModeByteSize(expr.mode));
          for (int k = 0; k < sz; k += 4) {
            loaded_word_offs.insert(*off + k);
          }
        }
        return;
      }
    }
    // Mirrors `function.c:698-722` (`assign_stack_local`, `#ifndef
    // FRAME_GROWS_DOWNWARD`: `frame_offset += size`) and
    // `reload1.c:2352-2358` (`alter_reg`): on MIPS, pre-reload address-taken
    // local variables/aggregates sit at lower offsets and `alter_reg` spill
    // slots occupy the contiguous 8-byte upper suffix above them. Only
    // invalidate the escaped slot itself (plus store-only slots above it),
    // never spill slots strictly above the escaped local aggregate.
    if (expr.op == RtlOp::kPlus && expr.children.size() == 2) {
      const std::optional<int64_t> off = ExtractBaseRelativeConstOffset(expr, base_regno);
      if (off.has_value() && *off >= min_off && *off < max_off) {
        const int esc_s = static_cast<int>((*off - min_off) / 8);
        if (esc_s >= 0 && esc_s < num_slots) {
          slots[static_cast<size_t>(esc_s)].hard_invalidated = true;
          min_escaped_slot = std::min(min_escaped_slot, esc_s);
        }
        return;
      }
    }
    for (const RtlExpr& ch : expr.children) {
      self(self, ch, /*in_set_dest=*/false);
    }
  };

  for (size_t b = 0; b < parsed_blocks.size(); ++b) {
    for (size_t i = 0; i < parsed_blocks[b].size(); ++i) {
      if (cs_save_span[b][i] > 0 || cs_restore_span[b][i] > 0) {
        continue;
      }
      scan_expr(scan_expr, parsed_blocks[b][i].pattern, /*in_set_dest=*/false);
      for (const RtlRegNote& note : parsed_blocks[b][i].reg_notes) {
        if (note.kind == RtlMachineMode::kRegEquiv && note.datum.op == RtlOp::kMem &&
            note.datum.children.size() == 1) {
          if (const std::optional<int64_t> off =
                  ExtractBaseRelativeConstOffset(note.datum.children[0], base_regno);
              off.has_value()) {
            record_slot_mem(note.datum, *off, /*force_invalidate=*/true,
                            /*is_store=*/false, /*is_load=*/false);
          }
        }
      }
    }
  }

  for (int s = 0; s < num_slots; ++s) {
    SlotCheck& sc = slots[static_cast<size_t>(s)];
    if (sc.has_access && !sc.hard_invalidated) {
      bool non_bigend = false;
      if (!ValidateSpillBucketAccesses(sc.accesses, min_off + 8 * int64_t{s}, gp64,
                                       /*require_bigend_wide=*/false, nullptr, nullptr,
                                       &non_bigend)) {
        sc.hard_invalidated = true;
      } else if (non_bigend) {
        sc.non_bigend_off = true;
      }
    }
  }
  for (int s = min_escaped_slot; s < num_slots; ++s) {
    if (slots[static_cast<size_t>(s)].has_store && !slots[static_cast<size_t>(s)].has_load) {
      slots[static_cast<size_t>(s)].hard_invalidated = true;
    }
  }

  bool any_hard_invalidated = (min_escaped_slot < num_slots);
  for (int s = 0; s < num_slots; ++s) {
    if (slots[static_cast<size_t>(s)].hard_invalidated) {
      any_hard_invalidated = true;
      break;
    }
  }
  int non_invalidated_begin = num_slots;
  while (non_invalidated_begin > 0) {
    const SlotCheck& sc = slots[static_cast<size_t>(non_invalidated_begin - 1)];
    if (sc.hard_invalidated || (any_hard_invalidated && sc.non_bigend_off)) {
      break;
    }
    --non_invalidated_begin;
  }
  if (non_invalidated_begin > 0) {
    while (non_invalidated_begin < num_slots &&
           !slots[static_cast<size_t>(non_invalidated_begin)].has_access) {
      ++non_invalidated_begin;
    }
  }
  const int64_t min_valid_spill_off = min_off + 8 * int64_t{non_invalidated_begin};

  for (const auto& [off, sz] : stored_off_bytes) {
    if (off < min_valid_spill_off) {
      continue;
    }
    bool any_loaded = false;
    for (int k = 0; k < sz; k += 4) {
      if (loaded_word_offs.contains(off + k)) {
        any_loaded = true;
        break;
      }
    }
    if (any_loaded) {
      for (int k = 0; k < sz; k += 4) {
        result.insert(off + k);
      }
    }
  }
  return result;
}

// Strips any `REG_DEAD` note for a pseudo register totally replaced by a
// `SET`/`CLOBBER` in `pn` (`flow.c:2506-2515` `!dead_or_set_p`,
// `rtlanal.c:1092-1199`). Hard-register `REG_DEAD` notes on a `SET`/`CLOBBER`
// of the same hard register and pre-existing duplicate `REG_DEAD` notes (e.g.,
// `jump.c:452-459` `remove_death` compensation notes) are preserved because
// `alter_reg` (`reload1.c:2309-2326`) only substitutes `REGNO` without deleting
// or deduplicating `REG_DEAD`.
void CleanInvalidOrDuplicateRegDeadNotesOnInsn(RtlPatternAndNotes* pn, bool gp64) {
  if (pn->reg_notes.empty()) {
    return;
  }
  const int word_bytes = gp64 ? 8 : 4;
  absl::flat_hash_set<int> pseudo_set_set;
  auto collect_set = [&](const RtlExpr& elem) {
    if ((elem.op != RtlOp::kSet && elem.op != RtlOp::kClobber) || elem.children.empty()) {
      return;
    }
    const RtlExpr* dst = &elem.children[0];
    bool partial_write_wrapper = false;
    bool subreg_word_count_changed = false;
    if (dst->op == RtlOp::kSubreg && !dst->children.empty()) {
      const int outer_bytes = GetStackSpillModeSizeBytes(dst->mode);
      const int inner_bytes = GetStackSpillModeSizeBytes(dst->children[0].mode);
      if (outer_bytes > 0 && inner_bytes > 0 &&
          ((outer_bytes + word_bytes - 1) / word_bytes) !=
              ((inner_bytes + word_bytes - 1) / word_bytes)) {
        subreg_word_count_changed = true;
      }
      dst = &dst->children[0];
    }
    while ((dst->op == RtlOp::kStrictLowPart || dst->op == RtlOp::kZeroExtract ||
            dst->op == RtlOp::kSignExtract) &&
           !dst->children.empty()) {
      partial_write_wrapper = true;
      dst = &dst->children[0];
    }
    if (!partial_write_wrapper && !subreg_word_count_changed && dst->IsPseudoReg()) {
      pseudo_set_set.insert(dst->RegNo());
    }
  };
  if (pn->pattern.IsParallel()) {
    for (const RtlExpr& ch : pn->pattern.children) {
      collect_set(ch);
    }
  } else {
    collect_set(pn->pattern);
  }
  std::vector<RtlRegNote> kept;
  kept.reserve(pn->reg_notes.size());
  for (RtlRegNote& n : pn->reg_notes) {
    if (n.kind == RtlMachineMode::kRegDead && n.datum.op == RtlOp::kReg &&
        !n.datum.IsArgPointerReg()) {
      const int r = n.datum.RegNo();
      if (r >= kFirstPseudoRegister && pseudo_set_set.contains(r)) {
        continue;
      }
    }
    kept.push_back(std::move(n));
  }
  pn->reg_notes = std::move(kept);
}

bool ApplyLocalResolutionRewrites(const absl::btree_map<int, int>& coalesce_into,
                                  const absl::btree_map<int, int>& demote_to_hr, bool gp64,
                                  std::vector<std::vector<RtlPatternAndNotes>>* all_parsed_blocks,
                                  RtlControlFlowGraph* out,
                                  absl::btree_map<int, int>* pun_n_sets = nullptr) {
  if (coalesce_into.empty() && demote_to_hr.empty()) {
    return false;
  }
  auto resolve_coalesce_target = [&](int regno) -> int {
    int cur = regno;
    for (size_t hops = 0; hops <= coalesce_into.size(); ++hops) {
      const auto cit = coalesce_into.find(cur);
      if (cit == coalesce_into.end() || cit->second == cur) {
        break;
      }
      cur = cit->second;
    }
    return cur;
  };
  auto rewrite_pn = [&](RtlPatternAndNotes* pn) {
    if (!coalesce_into.empty()) {
      bool coalesced_here = false;
      pn->RewriteRegs([&](RtlExpr& r) {
        if (r.IsPseudoReg() && coalesce_into.contains(r.RegNo())) {
          const int target = resolve_coalesce_target(r.RegNo());
          if (target != r.RegNo()) {
            r.SetRegNo(target);
            coalesced_here = true;
          }
        }
      });
      if (coalesced_here) {
        CleanInvalidOrDuplicateRegDeadNotesOnInsn(pn, gp64);
      }
    }
    if (!demote_to_hr.empty()) {
      bool demoted_here = false;
      pn->RewriteRegs([&](RtlExpr& r) {
        if (r.IsPseudoReg()) {
          if (const auto dit = demote_to_hr.find(r.RegNo()); dit != demote_to_hr.end()) {
            r.SetRegNo(dit->second);
            if (dit->second == kFramePointerRegno) {
              r.str_val = "$fp";
            }
            demoted_here = true;
          }
        }
      });
      if (demoted_here) {
        CleanInvalidOrDuplicateRegDeadNotesOnInsn(pn, gp64);
      }
    }
  };
  for (auto& blk : *all_parsed_blocks) {
    for (RtlPatternAndNotes& pn : blk) {
      rewrite_pn(&pn);
    }
  }
  if (out->sideband.epilogue_delay_pattern.has_value() &&
      !out->sideband.epilogue_delay_pattern->empty()) {
    if (auto ep = ParsePatternAndNotes(*out->sideband.epilogue_delay_pattern); ep.ok()) {
      rewrite_pn(&(*ep));
      out->sideband.epilogue_delay_pattern = ep->ToGccPrintRtlString();
    }
  }
  for (const auto& [p, _] : coalesce_into) {
    const int target = resolve_coalesce_target(p);
    if (target != p) {
      out->sideband.reg_renumber.erase(p);
      if (pun_n_sets != nullptr) {
        if (const auto pit = pun_n_sets->find(p); pit != pun_n_sets->end()) {
          (*pun_n_sets)[target] += pit->second;
          pun_n_sets->erase(pit);
        }
      }
    }
  }
  for (const auto& [p, _] : demote_to_hr) {
    out->sideband.reg_renumber.erase(p);
    if (pun_n_sets != nullptr) {
      pun_n_sets->erase(p);
    }
  }
  return true;
}

const RtlExpr* ExtractSingleSetInPattern(const RtlExpr& pat) {
  if (pat.IsSet()) {
    return &pat;
  }
  if (pat.IsParallel()) {
    const RtlExpr* found = nullptr;
    for (const RtlExpr& ch : pat.children) {
      if (ch.IsSet()) {
        if (found != nullptr) {
          return nullptr;
        }
        found = &ch;
      }
    }
    return found;
  }
  return nullptr;
}

bool HasRegDeadOrUnusedNoteForReg(const RtlPatternAndNotes& pn, int regno, bool include_unused) {
  for (const RtlRegNote& n : pn.reg_notes) {
    if ((n.kind == RtlMachineMode::kRegDead ||
         (include_unused && n.kind == RtlMachineMode::kRegUnused)) &&
        n.datum.op == RtlOp::kReg && !n.datum.IsArgPointerReg() && n.datum.RegNo() == regno) {
      return true;
    }
  }
  return false;
}

// Mirrors `reload1.c:5641` (`emit_reload_insns`),
// `config/mips/mips.md:3722-3753, 3949-3980, 4174-4205` (`ash*di3`/`lshrdi3`
// `"=&d"` earlyclobber), and `flow.c:2504-2520`: returns true if
// demoting `cand_p` to `target_mask` would cause `InvertReload`'s earlyclobber
// fold to emit a self-setting `REG_DEAD` overlapping `target_mask`.
bool WouldEarlyclobberFoldCreateSelfSetRegDead(int cand_p, uint64_t target_mask,
                                               const std::vector<RtlPatternAndNotes>& b_insns,
                                               size_t birth_i, size_t death_i, bool gp64,
                                               bool fp64) {
  if (gp64) {
    return false;
  }
  const size_t limit = std::min(death_i + 1, b_insns.size());
  for (size_t i = birth_i; i < limit; ++i) {
    const RtlExpr& pat = b_insns[i].pattern;
    if (!pat.IsSet() || !pat.SetDest().IsPseudoReg() || pat.SetDest().RegNo() != cand_p ||
        pat.SetDest().mode != RtlMachineMode::kDI || !pat.SetSrc().IsHardReg() ||
        pat.SetSrc().IsArgPointerReg() || pat.SetSrc().mode != RtlMachineMode::kDI) {
      continue;
    }
    const int scr_hr = pat.SetSrc().RegNo();
    if (scr_hr < 2 || scr_hr > 24) {
      continue;
    }
    const uint64_t scr_mask = HardRegSpanMask64(scr_hr, RtlMachineMode::kDI, gp64, fp64);
    for (size_t rev = i; rev > 0; --rev) {
      const size_t k = rev - 1;
      const RtlExpr& pk = b_insns[k].pattern;
      if (ContainsCallOp(pk) || pk.op == RtlOp::kSequence ||
          (pk.IsSet() && pk.SetDest().op == RtlOp::kPc)) {
        break;
      }
      if (pk.op == RtlOp::kParallel && pk.children.size() >= 2 && pk.children[0].IsSet() &&
          pk.children[1].op == RtlOp::kClobber && pk.children[0].SetDest().IsHardReg() &&
          !pk.children[0].SetDest().IsArgPointerReg() &&
          !pk.children[0].SetDest().flags.integrated &&
          pk.children[0].SetDest().RegNo() == scr_hr &&
          pk.children[0].SetDest().mode == RtlMachineMode::kDI) {
        const RtlOp op0 = pk.children[0].SetSrc().op;
        if (op0 == RtlOp::kPlus || op0 == RtlOp::kMinus || op0 == RtlOp::kAshift ||
            op0 == RtlOp::kAshiftrt || op0 == RtlOp::kLshiftrt) {
          for (const RtlRegNote& n : b_insns[k].reg_notes) {
            if (n.kind == RtlMachineMode::kRegDead && n.datum.IsHardReg() &&
                !n.datum.IsArgPointerReg() &&
                (HardRegSpanMask64(n.datum.RegNo(), n.datum.mode, gp64, fp64) & target_mask) != 0) {
              return true;
            }
          }
        }
        break;
      }
      bool touches_scr = false;
      pk.Visit([&](const RtlExpr& node) {
        if (!touches_scr && node.IsHardReg() && !node.IsArgPointerReg() &&
            (HardRegSpanMask64(node.RegNo(), node.mode, gp64, fp64) & scr_mask) != 0) {
          touches_scr = true;
        }
      });
      if (touches_scr) {
        break;
      }
    }
  }
  return false;
}

// Mirrors `flow.c:2504-2520` / `sched.c:2872-2906` (`!dead_or_set_p`): returns
// true iff demoting `cand_p` to `target_mask` would produce an instruction that
// both sets a hard register overlapping `target_mask` and carries `REG_DEAD`
// overlapping `target_mask`.
bool WouldDemoteCreateSelfSetRegDead(int cand_p, uint64_t target_mask,
                                     const std::vector<RtlPatternAndNotes>& b_insns, size_t birth_i,
                                     size_t death_i, bool gp64, bool fp64) {
  const size_t limit = std::min(death_i + 1, b_insns.size());
  for (size_t i = birth_i; i < limit; ++i) {
    bool creates_self_set = false;
    auto check_set_dest = [&](const RtlExpr& st_dest) {
      if (creates_self_set) {
        return;
      }
      const RtlExpr* dst = &st_dest;
      if (dst->op == RtlOp::kSubreg && !dst->children.empty()) {
        dst = &dst->children[0];
      }
      if (dst->IsPseudoReg() && dst->RegNo() == cand_p) {
        for (const RtlRegNote& n : b_insns[i].reg_notes) {
          if (n.kind == RtlMachineMode::kRegDead && n.datum.IsHardReg() &&
              !n.datum.IsArgPointerReg() &&
              (HardRegSpanMask64(n.datum.RegNo(), n.datum.mode, gp64, fp64) & target_mask) != 0) {
            creates_self_set = true;
            return;
          }
        }
      } else if (dst->IsHardReg() && !dst->IsArgPointerReg() &&
                 (HardRegSpanMask64(dst->RegNo(), dst->mode, gp64, fp64) & target_mask) != 0) {
        if (HasRegDeadOrUnusedNoteForReg(b_insns[i], cand_p, /*include_unused=*/false)) {
          creates_self_set = true;
        }
      }
    };
    if (b_insns[i].pattern.IsSet()) {
      check_set_dest(b_insns[i].pattern.SetDest());
    } else if (b_insns[i].pattern.IsParallel()) {
      for (const RtlExpr& ch : b_insns[i].pattern.children) {
        if (ch.IsSet()) {
          check_set_dest(ch.SetDest());
        }
      }
    }
    if (creates_self_set) {
      return true;
    }
  }
  return WouldEarlyclobberFoldCreateSelfSetRegDead(cand_p, target_mask, b_insns, birth_i, death_i,
                                                   gp64, fp64);
}

// Returns true when `regno` is defined by a multi-clobber `PARALLEL`
// (`mulsi3_internal`, `divmodsi4`, `config/mips/mips.md:848-866, 1285-1396`) or
// its `MD_REGS` output reload (`reload1.c:6583`).
bool HasMultiClobberParallelDef(const std::vector<RtlPatternAndNotes>& b_insns, int regno) {
  auto is_multi_clobber_parallel = [](const RtlExpr& pat, const auto& matches_dest) {
    if (!pat.IsParallel()) {
      return false;
    }
    int clobbers = 0;
    bool distinct_clobbers = false;
    const RtlExpr* first_clobber = nullptr;
    bool sets_target = false;
    for (const RtlExpr& ch : pat.children) {
      if (ch.op == RtlOp::kClobber) {
        ++clobbers;
        if (first_clobber == nullptr) {
          first_clobber = &ch;
        } else if (!(*first_clobber == ch)) {
          distinct_clobbers = true;
        }
      } else if (ch.IsSet() && matches_dest(ch.SetDest())) {
        sets_target = true;
      }
    }
    return sets_target && clobbers >= 2 && distinct_clobbers;
  };
  for (size_t i = 0; i < b_insns.size(); ++i) {
    const RtlExpr& pat = b_insns[i].pattern;
    if (is_multi_clobber_parallel(
            pat, [&](const RtlExpr& d) { return d.IsPseudoReg() && d.RegNo() == regno; })) {
      return true;
    }
    if (i > 0 && pat.IsSet() && pat.SetDest().IsPseudoReg() && pat.SetDest().RegNo() == regno &&
        pat.SetSrc().IsHardReg() &&
        (pat.SetSrc().RegNo() == kHiRegnum || pat.SetSrc().RegNo() == kLoRegnum)) {
      const int md_hr = pat.SetSrc().RegNo();
      if (is_multi_clobber_parallel(b_insns[i - 1].pattern, [&](const RtlExpr& d) {
            return d.IsHardReg() && d.RegNo() == md_hr;
          })) {
        return true;
      }
    }
  }
  return false;
}

// Mirrors `local-alloc.c:1266-1297`: returns true if demoting `cand_p` would
// inject `(REG_DEAD target_hr)` onto a downstream member's def that already
// carries a conflicting dying hard register (`qty_phys_sugg != target_hr`).
bool PoisonsDownstreamQtyMember(int cand_p, uint64_t target_mask, const std::vector<int>& members,
                                const std::vector<RtlPatternAndNotes>& b_insns, size_t birth_i,
                                size_t death_i, bool gp64, bool fp64) {
  const size_t limit = std::min(death_i + 1, b_insns.size());
  for (size_t i = birth_i; i < limit; ++i) {
    const RtlExpr* st = ExtractSingleSetInPattern(b_insns[i].pattern);
    if (st == nullptr) {
      continue;
    }
    const RtlExpr* dst = &st->SetDest();
    if (dst->op == RtlOp::kSubreg && !dst->children.empty()) {
      dst = &dst->children[0];
    }
    if (!dst->IsPseudoReg() || dst->RegNo() == cand_p ||
        std::find(members.begin(), members.end(), dst->RegNo()) == members.end()) {
      continue;
    }
    bool has_dead_cand = false;
    bool has_conflicting_hard_dead = false;
    for (const RtlRegNote& n : b_insns[i].reg_notes) {
      if (n.kind != RtlMachineMode::kRegDead || n.datum.IsArgPointerReg()) {
        continue;
      }
      if (n.datum.IsPseudoReg() && n.datum.RegNo() == cand_p) {
        has_dead_cand = true;
      } else if (n.datum.IsHardReg() &&
                 (HardRegSpanMask64(n.datum.RegNo(), n.datum.mode, gp64, fp64) & target_mask) ==
                     0) {
        has_conflicting_hard_dead = true;
      }
    }
    if (has_dead_cand && has_conflicting_hard_dead) {
      return true;
    }
  }
  return false;
}

// Mirrors `reload1.c:2309-2420`: returns true when `p` references a reload
// spill slot offset in `reload_spill_offsets` within `[bi, di]`.
bool PseudoTouchesReloadSpillSlot(const std::vector<RtlPatternAndNotes>& b_insns, int p, size_t bi,
                                  size_t di, int spill_base_r,
                                  const absl::flat_hash_set<int64_t>& reload_spill_offsets) {
  if (reload_spill_offsets.empty()) {
    return false;
  }
  const size_t limit = std::min(di + 1, b_insns.size());
  for (size_t k = bi; k < limit; ++k) {
    if (!b_insns[k].pattern.ContainsReg(p)) {
      continue;
    }
    bool hit = false;
    b_insns[k].pattern.Visit([&](const RtlExpr& e) {
      if (hit || e.op != RtlOp::kMem || e.children.empty() || e.flags.volatil ||
          e.flags.in_struct) {
        return;
      }
      const std::optional<int64_t> off =
          ExtractBaseRelativeConstOffset(e.children[0], spill_base_r);
      if (off.has_value() && reload_spill_offsets.contains(*off)) {
        hit = true;
      }
    });
    if (hit) {
      return true;
    }
  }
  return false;
}

// Read-only pre-reload simulation view of the current `InvertAlterReg` state.
// Because `InvertAlterReg` runs before `InvertReload`, four post-reload
// artifacts are temporarily projected out onto `sim_blocks` / `sim_cfg`
// (preserving 1-to-1 instruction indices via `NOTE_INSN_DELETED`) so
// `local_alloc_model` and `global_alloc_model` evaluate the true pre-reload
// `.08.lreg` semantics:
//   1. Demoted input reload scratches (`demoted_reload_scratch_masks`),
//   2. MD-promoted GPR input reloads (`(set gpr p_md)` where `p_md -> 64|65`),
//   3. Demoted FPR output reload scratches (`reload1.c:5641`),
//   4. Reload spill slots (`reload_spill_offsets` -> synthetic spilled pseudos
//      with `reg_renumber == -1`, `reload1.c:2309-2420`).
struct PreReloadSimView {
  RtlControlFlowGraph sim_cfg;
  std::vector<std::vector<RtlPatternAndNotes>> sim_blocks;
  std::vector<std::vector<RtlPatternAndNotes>> live_blocks;
  std::vector<std::vector<uint8_t>> live_valid;
  MipsCfgRegAllocSummary summary;
  absl::btree_set<int> synthetic_spill_pseudos;
  absl::btree_set<int> equiv_pseudos;
  absl::btree_map<int, int> raw_note_deaths;
  absl::btree_map<int, RtlExpr> sample_expr;
  absl::btree_set<int> cached_global_unalloc_locals;
  std::optional<ParsedGlobalAllocCfg> cached_parsed_global_cfg;
  std::optional<GlobalAllocModel> cached_global_model;
  std::optional<SimResult> cached_global_sim;
  LocalBlockAllocScratch local_alloc_scratch;
  mutable absl::btree_map<size_t, bool> cached_sim_sched1_ok;
  bool sim_cfg_strings_formatted = false;
};

bool IsSimViewBlocksSched1Achievable(const PreReloadSimView& view, absl::Span<const size_t> blocks,
                                     const CompilationProfile& profile);

void EnsureSimCfgInstructionsFormatted(PreReloadSimView* view) {
  if (view == nullptr || view->sim_cfg_strings_formatted) {
    return;
  }
  const size_t nb = std::min(view->sim_blocks.size(), view->sim_cfg.rpo_blocks.size());
  for (size_t b = 0; b < nb; ++b) {
    RtlBasicBlock& blk = view->sim_cfg.rpo_blocks[b];
    const auto& src_blk =
        (b < view->live_blocks.size() && view->live_blocks[b].size() == view->sim_blocks[b].size())
            ? view->live_blocks[b]
            : view->sim_blocks[b];
    blk.instructions.resize(src_blk.size());
    blk.rtl_insns.resize(src_blk.size());
    for (size_t i = 0; i < src_blk.size(); ++i) {
      const RtlPatternAndNotes& pn = src_blk[i];
      blk.instructions[i] = FormatGccPrintRtlPatternAndNotes(
          pn.pattern, pn.reg_notes, pn.bracketed_notes, /*call_fusage=*/{});
      blk.rtl_insns[i].canonical_pattern = blk.instructions[i];
      if (pn.has_explicit_call_fusage) {
        blk.rtl_insns[i].has_explicit_call_fusage = true;
        blk.rtl_insns[i].call_fusage = pn.call_fusage;
      }
    }
  }
  view->sim_cfg_strings_formatted = true;
}

bool CfgHasAnyDeathNotes(const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks) {
  for (const auto& blk : all_parsed_blocks) {
    for (const RtlPatternAndNotes& pn : blk) {
      for (const RtlRegNote& note : pn.reg_notes) {
        if (note.kind == RtlMachineMode::kRegDead || note.kind == RtlMachineMode::kRegUnused) {
          return true;
        }
      }
    }
  }
  return false;
}

// Rewrites only READ occurrences of hard register `hr` (with matching `mode`)
// inside `pat` to `replacement`, leaving pure `SET_DEST` / `CLOBBER` targets
// untouched.
bool RewriteHardRegReadsInPattern(int hr, RtlMachineMode mode, const RtlExpr& replacement,
                                  RtlExpr* pat) {
  bool changed = false;
  auto walk = [&](auto&& self, RtlExpr* e, bool in_dest) -> void {
    if (e->op == RtlOp::kSet && e->children.size() == 2) {
      self(self, &e->children[0], /*in_dest=*/true);
      self(self, &e->children[1], /*in_dest=*/false);
      return;
    }
    if (e->op == RtlOp::kClobber) {
      return;
    }
    if (in_dest && e->op == RtlOp::kMem) {
      for (RtlExpr& ch : e->children) {
        self(self, &ch, /*in_dest=*/false);
      }
      return;
    }
    if (in_dest && (e->op == RtlOp::kZeroExtract || e->op == RtlOp::kSignExtract) &&
        e->children.size() == 3) {
      self(self, &e->children[1], /*in_dest=*/false);
      self(self, &e->children[2], /*in_dest=*/false);
      return;
    }
    if (!in_dest && e->IsReg() && !e->IsArgPointerReg() && e->RegNo() == hr && e->mode == mode) {
      *e = replacement;
      changed = true;
      return;
    }
    for (RtlExpr& ch : e->children) {
      self(self, &ch, in_dest);
    }
  };
  walk(walk, pat, /*in_dest=*/false);
  return changed;
}

// Checks whether `pat` (single `SET`, `CLOBBER`, `PARALLEL`, or other
// pattern) reads any hard register overlapping `mask` and/or fully
// overwrites/clobbers `mask`, without misclassifying pure register `SET_DEST`
// or `CLOBBER` targets in `PARALLEL`s (e.g. `divmodsi4`/`udivmodsi4`, void
// `CALL_INSN`, or `(parallel [(asm_operands ...) (clobber (reg ...))])`) as
// reads. Mirrors `flow.c:1916-1927` (`mark_set_regs`), `flow.c:2369-2675`
// (`mark_used_regs`), and `sched.c:2026-2041` (`sched_analyze_insn`).
template <typename RegRenumberMap>
void CheckInsnHardRegReadWrite(const RtlExpr& pat, uint64_t mask,
                               const RegRenumberMap& reg_renumber, bool gp64, bool fp64,
                               bool* reads_out, bool* writes_full_out,
                               uint64_t* written_mask_out = nullptr) {
  *reads_out = false;
  *writes_full_out = false;
  if (written_mask_out != nullptr) *written_mask_out = 0;
  auto resolve_hr = [&](const RtlExpr& n) -> int {
    if (!n.IsReg() || n.IsArgPointerReg()) return -1;
    int hr = n.RegNo();
    if (hr >= kFirstPseudoRegister) {
      const auto rit = reg_renumber.find(hr);
      hr = (rit != reg_renumber.end()) ? rit->second : -1;
    }
    return (hr >= 0 && hr < 64) ? hr : -1;
  };
  auto visit_reads = [&](const RtlExpr& e) {
    e.Visit([&](const RtlExpr& n) {
      if (const int hr = resolve_hr(n);
          hr >= 0 && (HardRegSpanMask64(hr, n.mode, gp64, fp64) & mask) != 0) {
        *reads_out = true;
      }
    });
  };
  uint64_t wmask = 0;
  auto inspect_dest = [&](const RtlExpr& dst) {
    if (dst.op == RtlOp::kReg && !dst.IsArgPointerReg()) {
      if (const int dst_hr = resolve_hr(dst); dst_hr >= 0) {
        wmask |= HardRegSpanMask64(dst_hr, dst.mode, gp64, fp64);
      }
    } else {
      visit_reads(dst);
    }
  };
  auto handle_stmt = [&](const RtlExpr& st) {
    if (st.IsSet()) {
      inspect_dest(st.SetDest());
      visit_reads(st.SetSrc());
    } else if (st.op == RtlOp::kClobber && !st.children.empty()) {
      inspect_dest(st.children[0]);
    } else {
      visit_reads(st);
    }
  };
  if (pat.IsParallel()) {
    for (const RtlExpr& ch : pat.children) handle_stmt(ch);
  } else {
    handle_stmt(pat);
  }
  *writes_full_out = mask != 0 && (wmask & mask) == mask;
  if (written_mask_out != nullptr) *written_mask_out = (wmask & mask);
}

bool HardRegUsedLaterBeforeDef(const std::vector<RtlPatternAndNotes>& blk, size_t start_idx, int hr,
                               RtlMachineMode mode,
                               const absl::flat_hash_map<int, int>& reg_renumber, bool gp64,
                               bool fp64, uint64_t live_out_mask = 0) {
  uint64_t remaining = HardRegSpanMask64(hr, mode, gp64, fp64);
  if (remaining == 0) return false;
  for (size_t k = start_idx; k < blk.size(); ++k) {
    const RtlExpr& pat = blk[k].pattern;
    if (pat.op == RtlOp::kNote) continue;
    bool reads = false;
    bool writes_full = false;
    uint64_t written_mask = 0;
    CheckInsnHardRegReadWrite(pat, remaining, reg_renumber, gp64, fp64, &reads, &writes_full,
                              &written_mask);
    if (reads) return true;
    // Mirrors `flow.c:1593-1615` (`propagate_block`: `USE` + `call_used_regs`)
    // and `sched.c:2044-2051` (`sched_analyze_insn`: `CALL_INSN_FUNCTION_USAGE`
    // `CLOBBER`): a `CALL_INSN` reads any `(use ...)` entries and any address
    // registers inside `(clobber (mem ...))` before clobbering call-used
    // registers and any explicit `(clobber (reg ...))` entries.
    if (ContainsCallOp(pat)) {
      uint64_t call_clobber_mask = 0;
      for (const RtlExpr& item : blk[k].call_fusage) {
        if (item.op == RtlOp::kUse && !item.children.empty()) {
          bool fu_reads = false;
          bool fu_writes = false;
          CheckInsnHardRegReadWrite(item, remaining, reg_renumber, gp64, fp64, &fu_reads,
                                    &fu_writes);
          if (fu_reads) return true;
        } else if (item.op == RtlOp::kClobber && !item.children.empty()) {
          bool fu_reads = false;
          bool fu_writes = false;
          uint64_t fu_written = 0;
          CheckInsnHardRegReadWrite(item, remaining, reg_renumber, gp64, fp64, &fu_reads,
                                    &fu_writes, &fu_written);
          if (fu_reads) return true;
          call_clobber_mask |= fu_written;
        }
      }
      for (int r = 0; r < kFirstPseudoRegister && r < 64; ++r) {
        if (IsCallUsedHardReg(r)) {
          call_clobber_mask |= (uint64_t{1} << r);
        }
      }
      remaining &= ~(written_mask | call_clobber_mask);
      if (remaining == 0) return false;
      continue;
    }
    remaining &= ~written_mask;
    if (remaining == 0) return false;
  }
  return (remaining & live_out_mask) != 0;
}

struct SpillSlotProjectionRef {
  int pseudo = -1;
  RtlMachineMode wide_mode = RtlMachineMode::kNone;
  int64_t wide_off = -1;
};

struct BlockLiveOutMasks {
  uint64_t raw_and_exit_mask = 0;
  absl::btree_map<int, uint64_t> pseudo_masks;

  uint64_t MaskExcludingPseudo(int exclude_pseudo = -1) const {
    uint64_t m = raw_and_exit_mask;
    for (const auto& [p, pmask] : pseudo_masks) {
      if (p != exclude_pseudo) m |= pmask;
    }
    return m;
  }
};

// Finds the unique `SET` in a single-`SET` or multi-`SET` `PARALLEL` pattern
// whose `SET_DEST` is register `(regno, mode, is_pseudo)`. Returns `nullptr`
// if zero or multiple `SET`s match, or if another `SET_DEST`/`CLOBBER` in a
// `PARALLEL` overlaps the target register (span-checked for hard regs).
RtlExpr* FindMutableSetForRegInPattern(RtlExpr* pat, int regno, RtlMachineMode mode, bool is_pseudo,
                                       bool gp64, bool fp64) {
  const uint64_t target_mask =
      is_pseudo ? 0
                : (mode != RtlMachineMode::kNone
                       ? HardRegSpanMask64(regno, mode, gp64, fp64)
                       : (regno >= 0 && regno < 64 ? (uint64_t{1} << regno) : 0));
  auto matches_dest = [&](const RtlExpr& e) {
    return e.IsReg() && !e.IsArgPointerReg() && (e.IsPseudoReg() == is_pseudo) &&
           e.RegNo() == regno && (mode == RtlMachineMode::kNone || e.mode == mode);
  };
  auto overlaps_target = [&](const RtlExpr& e) {
    if (!e.IsReg() || e.IsArgPointerReg() || e.IsPseudoReg() != is_pseudo) return false;
    return is_pseudo ? (e.RegNo() == regno)
                     : ((HardRegSpanMask64(e.RegNo(), e.mode, gp64, fp64) & target_mask) != 0);
  };
  if (pat->IsSet()) return matches_dest(pat->SetDest()) ? pat : nullptr;
  if (pat->IsParallel()) {
    RtlExpr* found = nullptr;
    for (RtlExpr& ch : pat->children) {
      if (ch.IsSet()) {
        if (matches_dest(ch.SetDest())) {
          if (found != nullptr) return nullptr;
          found = &ch;
        } else if (overlaps_target(ch.SetDest())) {
          return nullptr;
        }
      } else if (ch.op == RtlOp::kClobber && !ch.children.empty() &&
                 overlaps_target(ch.children[0])) {
        return nullptr;
      }
    }
    return found;
  }
  return nullptr;
}

const RtlExpr* FindSetForRegInPattern(const RtlExpr& pat, int regno, RtlMachineMode mode,
                                      bool is_pseudo, bool gp64, bool fp64) {
  return FindMutableSetForRegInPattern(const_cast<RtlExpr*>(&pat), regno, mode, is_pseudo, gp64,
                                       fp64);
}

// Mirrors `rtlanal.c:reg_referenced_p` on `CALL_INSN` + `CALL_INSN_FUNCTION_USAGE`
// (`calls.c:2001-2025`, `reload1.c:5186-5258`): returns true iff `pn.pattern`
// or any `(use ...)` / `(clobber ...)` entry in `pn.call_fusage` reads a hard
// register overlapping `mask`.
bool CallReadsHardRegMask(const RtlPatternAndNotes& pn, uint64_t mask,
                          const absl::flat_hash_map<int, int>& reg_renumber, bool gp64, bool fp64) {
  bool reads = false;
  bool writes_full = false;
  uint64_t written = 0;
  CheckInsnHardRegReadWrite(pn.pattern, mask, reg_renumber, gp64, fp64, &reads, &writes_full,
                            &written);
  if (reads) {
    return true;
  }
  for (const RtlExpr& item : pn.call_fusage) {
    if ((item.op == RtlOp::kUse || item.op == RtlOp::kClobber) && !item.children.empty()) {
      bool fu_reads = false;
      bool fu_writes = false;
      uint64_t fu_written = 0;
      CheckInsnHardRegReadWrite(item, mask, reg_renumber, gp64, fp64, &fu_reads, &fu_writes,
                                &fu_written);
      if (fu_reads) {
        return true;
      }
    }
  }
  return false;
}

// Projects reload spill-slot stores, reload-inherited post-store reads, spill
// loads (scanning past sibling spill loads of other operands), and remaining
// spill-slot `MEM` references onto synthetic spilled pseudos in `blk`
// (`reload1.c:2928-2970, 5186-5258, 5641`).
void ProjectReloadSpillSlotsInSimBlock(
    const RtlControlFlowGraph& out, int spill_base,
    const absl::btree_map<int64_t, SpillSlotProjectionRef>& spill_slot_by_offset,
    const absl::btree_map<int, int>& pseudo_mention_count,
    const std::vector<uint64_t>* block_scratch_masks, uint64_t live_out_mask, bool gp64, bool fp64,
    std::vector<RtlPatternAndNotes>* blk_ptr) {
  if (spill_slot_by_offset.empty()) {
    return;
  }
  auto& blk = *blk_ptr;
  const size_t m = blk.size();
  auto make_deleted = []() {
    return RtlPatternAndNotes{.pattern = RtlExpr::MakeNote("NOTE_INSN_DELETED")};
  };
  auto match_spill_mem = [&](const RtlExpr& e,
                             bool unwrap_subreg_for_note = false) -> std::optional<RtlExpr> {
    if (e.op != RtlOp::kMem || e.children.empty() || e.flags.volatil || e.flags.in_struct) {
      return std::nullopt;
    }
    const std::optional<int64_t> off = ExtractBaseRelativeConstOffset(e.children[0], spill_base);
    if (!off.has_value()) {
      return std::nullopt;
    }
    const auto it = spill_slot_by_offset.find(*off);
    if (it == spill_slot_by_offset.end()) {
      return std::nullopt;
    }
    const SpillSlotProjectionRef& ref = it->second;
    if (!gp64 && ref.wide_mode == RtlMachineMode::kDI && e.mode == RtlMachineMode::kSI &&
        (*off == ref.wide_off || *off == ref.wide_off + 4)) {
      if (unwrap_subreg_for_note) {
        return RtlExpr::MakeReg(RtlMachineMode::kDI, ref.pseudo);
      }
      const int word = (*off == ref.wide_off) ? 0 : 1;
      return RtlExpr::MakeSubreg(RtlMachineMode::kSI,
                                 RtlExpr::MakeReg(RtlMachineMode::kDI, ref.pseudo), word);
    }
    return RtlExpr::MakeReg(e.mode, ref.pseudo);
  };
  auto check_insn_read_write = [&](const RtlExpr& up, uint64_t scr_mask, bool* reads_scr,
                                   bool* writes_full, uint64_t* written_mask) {
    CheckInsnHardRegReadWrite(up, scr_mask, out.sideband.reg_renumber, gp64, fp64, reads_scr,
                              writes_full, written_mask);
  };
  auto try_rewrite_all_reads = [&](absl::Span<const size_t> idxs, int hr, RtlMachineMode mode,
                                   const RtlExpr& sp_expr) {
    std::vector<RtlExpr> rewritten;
    rewritten.reserve(idxs.size());
    for (size_t u : idxs) {
      RtlExpr trial = blk[u].pattern;
      if (!RewriteHardRegReadsInPattern(hr, mode, sp_expr, &trial)) return false;
      rewritten.push_back(std::move(trial));
    }
    for (size_t i = 0; i < idxs.size(); ++i) blk[idxs[i]].pattern = std::move(rewritten[i]);
    return true;
  };

  // 1-pre. Strip `reload1.c:2928-2934` subreg-spill `(use (mem off))` markers
  //        emitted after `local_alloc` during register elimination.
  for (size_t k = 0; k < m; ++k) {
    const RtlExpr& pat = blk[k].pattern;
    if (pat.op == RtlOp::kUse && pat.children.size() == 1 &&
        match_spill_mem(pat.children[0]).has_value()) {
      blk[k] = make_deleted();
    }
  }

  // 1a. Fold spill loads `(set r_scr (mem off)); ... <reads r_scr>`, scanning
  //     past sibling spill loads of other operands (`reload1.c:5641`). Running
  //     spill-load folding before spill-store folding lets in-out
  //     `RELOAD_READ_WRITE` sequences (`load -> RMW op -> store`) fold cleanly.
  for (size_t k = 0; k + 1 < m; ++k) {
    const RtlExpr& pat = blk[k].pattern;
    if (!pat.IsSet() || !pat.SetDest().IsReg() || pat.SetDest().IsArgPointerReg()) {
      continue;
    }
    const std::optional<RtlExpr> sp_expr = match_spill_mem(pat.SetSrc());
    if (!sp_expr.has_value()) {
      continue;
    }
    const RtlMachineMode lmode = pat.SetDest().mode;
    if (pat.SetDest().IsPseudoReg()) {
      // Mirrors `reload.c:1311-1326` + `reload1.c:5641`: fold an output-pseudo
      // input reload `(set p_out (mem off))` into the adjacent consumer (single
      // `SET` or multi-`SET` `PARALLEL`) that reads and overwrites `p_out`,
      // scanning only past `NOTE`s and sibling input-reload loads.
      if (!blk[k].reg_notes.empty()) {
        continue;
      }
      const int p_out = pat.SetDest().RegNo();
      auto sets_p_out = [&](const RtlExpr& s) {
        return s.IsSet() && s.SetDest().IsPseudoReg() && s.SetDest().RegNo() == p_out &&
               s.SetDest().mode == lmode;
      };
      for (size_t u = k + 1; u < m; ++u) {
        const RtlExpr& up = blk[u].pattern;
        if (up.op == RtlOp::kNote) {
          continue;
        }
        if (up.op == RtlOp::kUse || up.op == RtlOp::kSequence || ContainsCallOp(up) ||
            (up.IsSet() && up.SetDest().op == RtlOp::kPc)) {
          break;
        }
        if (!up.ContainsReg(p_out)) {
          const bool sibling_reload =
              up.IsSet() && up.SetDest().IsReg() && !up.SetDest().IsArgPointerReg() &&
              blk[u].reg_notes.empty() &&
              (match_spill_mem(up.SetSrc()).has_value() ||
               (!up.SetDest().IsPseudoReg() && block_scratch_masks != nullptr &&
                u < block_scratch_masks->size() && (*block_scratch_masks)[u] != 0));
          if (!sibling_reload) {
            break;
          }
          continue;
        }
        const bool writes_p_out =
            sets_p_out(up) ||
            (up.IsParallel() && std::any_of(up.children.begin(), up.children.end(), sets_p_out));
        if (writes_p_out && RewriteHardRegReadsInPattern(p_out, lmode, *sp_expr, &blk[u].pattern)) {
          blk[k] = make_deleted();
        }
        break;
      }
      continue;
    }
    const int scr_hr = pat.SetDest().RegNo();
    const uint64_t scr_mask = HardRegSpanMask64(scr_hr, lmode, gp64, fp64);
    std::vector<size_t> use_idxs;
    bool valid_fold = true;
    bool killed_in_block = false;
    for (size_t u = k + 1; u < m; ++u) {
      const RtlExpr& up = blk[u].pattern;
      if (up.op == RtlOp::kNote) {
        continue;
      }
      if (up.op == RtlOp::kUse) {
        bool reads_up = false;
        bool writes_full_up = false;
        uint64_t written_mask_up = 0;
        check_insn_read_write(up, scr_mask, &reads_up, &writes_full_up, &written_mask_up);
        if (reads_up) {
          valid_fold = false;
          break;
        }
        continue;
      }
      if (up.op == RtlOp::kSequence || (up.IsSet() && up.SetDest().op == RtlOp::kPc)) {
        bool reads_up = false;
        bool writes_full_up = false;
        uint64_t written_mask_up = 0;
        check_insn_read_write(up, scr_mask, &reads_up, &writes_full_up, &written_mask_up);
        if (reads_up || use_idxs.empty()) {
          valid_fold = false;
        }
        break;
      }
      if (ContainsCallOp(up)) {
        if (CallReadsHardRegMask(blk[u], scr_mask, out.sideband.reg_renumber, gp64, fp64) ||
            !IsCallUsedHardReg(scr_hr)) {
          valid_fold = false;
        } else {
          killed_in_block = true;
        }
        break;
      }
      bool reads_scr = false;
      bool writes_full = false;
      uint64_t written_mask = 0;
      check_insn_read_write(up, scr_mask, &reads_scr, &writes_full, &written_mask);
      if (reads_scr) {
        use_idxs.push_back(u);
        if (HasRegDeadOrUnusedNoteForReg(blk[u], scr_hr, /*include_unused=*/false)) {
          killed_in_block = true;
          break;
        }
      }
      if (writes_full) {
        killed_in_block = true;
        break;
      }
      if (written_mask != 0) {
        valid_fold = false;
        break;
      }
    }
    if (valid_fold && !use_idxs.empty() && (killed_in_block || (scr_mask & live_out_mask) == 0) &&
        try_rewrite_all_reads(use_idxs, scr_hr, lmode, *sp_expr)) {
      blk[k] = make_deleted();
    }
  }

  // 1b. Fold spill stores `(set r_scr <expr>); ... (set (mem off) r_scr)` ->
  //     `(set p_spill <expr>)`, including `reload1.c:5186-5258` reload-inherited
  //     post-store reads of hard-reg `r_scr`, `PARALLEL` single-set defs,
  //     proven demoted non-spill `MEM` loads, single-def/single-use pseudo
  //     output-spill scratches stored directly into `off`, and
  //     `reload.c:916-972` paradoxical-subreg output reloads
  //     `(set (reg:W p_scr) <op>); (set (mem:M off) (subreg:M (reg:W p_scr) 0))`.
  auto is_scalar_int_mode = [](RtlMachineMode mode) {
    return mode == RtlMachineMode::kQi || mode == RtlMachineMode::kHi ||
           mode == RtlMachineMode::kSi || mode == RtlMachineMode::kDi;
  };
  const int units_per_word = gp64 ? 8 : 4;
  for (size_t k = 0; k < m; ++k) {
    const RtlExpr& pat = blk[k].pattern;
    if (!pat.IsSet()) {
      continue;
    }
    const RtlExpr& store_src = pat.SetSrc();
    bool src_is_lowpart_subreg = false;
    const RtlExpr* src_reg_expr = nullptr;
    RtlMachineMode smode = RtlMachineMode::kNone;
    if (store_src.IsReg() && !store_src.IsArgPointerReg()) {
      src_reg_expr = &store_src;
      smode = store_src.mode;
    } else if (store_src.op == RtlOp::kSubreg && store_src.int_val == 0 &&
               store_src.children.size() == 1 && store_src.children[0].IsPseudoReg() &&
               is_scalar_int_mode(store_src.mode) &&
               is_scalar_int_mode(store_src.children[0].mode) &&
               MipsModeByteSize(store_src.mode) < MipsModeByteSize(store_src.children[0].mode) &&
               MipsModeByteSize(store_src.children[0].mode) <= units_per_word) {
      src_is_lowpart_subreg = true;
      src_reg_expr = &store_src.children[0];
      smode = store_src.mode;
    } else {
      continue;
    }
    const std::optional<RtlExpr> sp_expr = match_spill_mem(pat.SetDest());
    if (!sp_expr.has_value()) {
      continue;
    }
    const bool src_is_pseudo = src_reg_expr->IsPseudoReg();
    const int scr_reg = src_reg_expr->RegNo();
    const RtlMachineMode def_mode = src_reg_expr->mode;
    if (src_is_pseudo) {
      if (src_is_lowpart_subreg && (sp_expr->op == RtlOp::kSubreg || sp_expr->mode != smode)) {
        continue;
      }
      const auto mit = pseudo_mention_count.find(scr_reg);
      if (mit == pseudo_mention_count.end() || mit->second != 2) {
        continue;
      }
      size_t def_idx = m;
      for (size_t rev = k; rev > 0; --rev) {
        const size_t d = rev - 1;
        const RtlExpr& dp = blk[d].pattern;
        if (dp.op == RtlOp::kNote) {
          continue;
        }
        const RtlExpr* dset =
            FindSetForRegInPattern(dp, scr_reg, def_mode, /*is_pseudo=*/true, gp64, fp64);
        const bool md_move_src =
            !src_is_lowpart_subreg && dset != nullptr && dset->SetSrc().IsHardReg() &&
            !dset->SetSrc().IsArgPointerReg() &&
            (dset->SetSrc().RegNo() == kHiRegnum || dset->SetSrc().RegNo() == kLoRegnum);
        const bool non_spill_mem_src = !src_is_lowpart_subreg && dset != nullptr &&
                                       dset->SetSrc().op == RtlOp::kMem &&
                                       !match_spill_mem(dset->SetSrc()).has_value();
        const bool valid_paradoxical_rhs =
            !src_is_lowpart_subreg ||
            (dset != nullptr && dset->SetSrc().op != RtlOp::kConstInt &&
             dset->SetSrc().op != RtlOp::kConstDouble && !ContainsCallOp(dset->SetSrc()));
        if (dset != nullptr && !dset->SetSrc().ContainsReg(scr_reg) && valid_paradoxical_rhs &&
            ((dset->SetSrc().op != RtlOp::kReg && dset->SetSrc().op != RtlOp::kMem) ||
             md_move_src || non_spill_mem_src)) {
          def_idx = d;
          break;
        }
        if (ContainsCallOp(dp) || dp.op == RtlOp::kSequence ||
            (dp.IsSet() && dp.SetDest().op == RtlOp::kPc) || dp.ContainsReg(scr_reg)) {
          break;
        }
      }
      if (def_idx < m) {
        if (RtlExpr* mset = FindMutableSetForRegInPattern(&blk[def_idx].pattern, scr_reg, def_mode,
                                                          /*is_pseudo=*/true, gp64, fp64);
            mset != nullptr) {
          mset->children[0] =
              src_is_lowpart_subreg ? RtlExpr::MakeSubreg(def_mode, *sp_expr, 0) : *sp_expr;
          blk[k] = make_deleted();
        }
      }
      continue;
    }
    const int scr_hr = scr_reg;
    const uint64_t scr_mask = HardRegSpanMask64(scr_hr, smode, gp64, fp64);
    auto pattern_defines_pseudo_or_spill = [&](const RtlExpr& p) {
      auto check_dst = [&](const RtlExpr& raw_dst) {
        const RtlExpr* dst = &raw_dst;
        while (dst->op == RtlOp::kSubreg || dst->op == RtlOp::kStrictLowPart ||
               dst->op == RtlOp::kZeroExtract || dst->op == RtlOp::kSignExtract) {
          if (dst->children.empty()) {
            return false;
          }
          dst = &dst->children[0];
        }
        return dst->IsPseudoReg() || match_spill_mem(*dst).has_value();
      };
      if (p.IsSet()) {
        return check_dst(p.SetDest());
      }
      if (p.IsParallel()) {
        for (const RtlExpr& ch : p.children) {
          if (ch.IsSet() && check_dst(ch.SetDest())) {
            return true;
          }
          if (ch.op == RtlOp::kClobber && !ch.children.empty() && check_dst(ch.children[0])) {
            return true;
          }
        }
      } else if (p.op == RtlOp::kClobber && !p.children.empty()) {
        return check_dst(p.children[0]);
      }
      return false;
    };
    bool saw_intervening_pseudo_def = false;
    size_t def_idx = m;
    for (size_t rev = k; rev > 0; --rev) {
      const size_t d = rev - 1;
      const RtlExpr& dp = blk[d].pattern;
      if (dp.op == RtlOp::kNote) {
        continue;
      }
      // Mirrors `calls.c:397-398, 2039, 2114`, `local-alloc.c:2101-2109`, and
      // `global.c:922-936`: a `CALL_INSN` always returns into its ABI hard
      // register `valreg` (`scr_hr`), which remains in `regs_live_at` until the
      // spilled return copy `(set (mem off) (reg scr_hr))` at `k`. Do not fold
      // `k` into `CALL_INSN` `d` when any intervening insn in `(d, k)` defines
      // a pseudo (or spill slot) that could otherwise falsely allocate `scr_hr`
      // in `local-alloc`, or when `scr_hr` is not call-used.
      if (ContainsCallOp(dp) && (saw_intervening_pseudo_def || !IsCallUsedHardReg(scr_hr))) {
        break;
      }
      const RtlExpr* dset =
          FindSetForRegInPattern(dp, scr_hr, smode, /*is_pseudo=*/false, gp64, fp64);
      const bool md_move_src =
          dset != nullptr && dset->SetSrc().IsHardReg() && !dset->SetSrc().IsArgPointerReg() &&
          (dset->SetSrc().RegNo() == kHiRegnum || dset->SetSrc().RegNo() == kLoRegnum);
      const bool demoted_non_spill_mem_src =
          dset != nullptr && dset->SetSrc().op == RtlOp::kMem &&
          !match_spill_mem(dset->SetSrc()).has_value() && block_scratch_masks != nullptr &&
          d < block_scratch_masks->size() && ((*block_scratch_masks)[d] & scr_mask) != 0;
      if (dset != nullptr &&
          ((dset->SetSrc().op != RtlOp::kReg && dset->SetSrc().op != RtlOp::kMem) || md_move_src ||
           demoted_non_spill_mem_src)) {
        def_idx = d;
        break;
      }
      if (ContainsCallOp(dp) || dp.op == RtlOp::kSequence ||
          (dp.IsSet() && dp.SetDest().op == RtlOp::kPc) || dp.ContainsReg(scr_hr)) {
        break;
      }
      if (pattern_defines_pseudo_or_spill(dp)) {
        saw_intervening_pseudo_def = true;
      }
    }
    if (def_idx >= m) {
      continue;
    }
    bool can_fold = true;
    std::vector<size_t> inherited_reads;
    if (HardRegUsedLaterBeforeDef(blk, k + 1, scr_hr, smode, out.sideband.reg_renumber, gp64, fp64,
                                  live_out_mask)) {
      bool killed_in_block = false;
      bool all_reads_marked_scratch = true;
      for (size_t u = k + 1; u < m; ++u) {
        const RtlExpr& up = blk[u].pattern;
        if (up.op == RtlOp::kNote) {
          continue;
        }
        if (up.op == RtlOp::kUse) {
          bool reads_up = false;
          bool writes_full_up = false;
          uint64_t written_mask_up = 0;
          check_insn_read_write(up, scr_mask, &reads_up, &writes_full_up, &written_mask_up);
          if (reads_up) {
            can_fold = false;
            break;
          }
          continue;
        }
        if (up.op == RtlOp::kSequence || (up.IsSet() && up.SetDest().op == RtlOp::kPc)) {
          bool reads_up = false;
          bool writes_full_up = false;
          uint64_t written_mask_up = 0;
          check_insn_read_write(up, scr_mask, &reads_up, &writes_full_up, &written_mask_up);
          if (!reads_up && !inherited_reads.empty() && all_reads_marked_scratch &&
              (scr_mask & live_out_mask) == 0) {
            killed_in_block = true;
          } else {
            can_fold = false;
          }
          break;
        }
        if (ContainsCallOp(up)) {
          if (!CallReadsHardRegMask(blk[u], scr_mask, out.sideband.reg_renumber, gp64, fp64) &&
              IsCallUsedHardReg(scr_hr)) {
            killed_in_block = true;
          } else {
            can_fold = false;
          }
          break;
        }
        bool reads_scr = false;
        bool writes_full = false;
        uint64_t written_mask = 0;
        check_insn_read_write(up, scr_mask, &reads_scr, &writes_full, &written_mask);
        if (reads_scr) {
          inherited_reads.push_back(u);
          if (block_scratch_masks == nullptr || u >= block_scratch_masks->size() ||
              ((*block_scratch_masks)[u] & scr_mask) == 0) {
            all_reads_marked_scratch = false;
          }
          if (HasRegDeadOrUnusedNoteForReg(blk[u], scr_hr, /*include_unused=*/false)) {
            killed_in_block = true;
            break;
          }
        }
        if (writes_full) {
          killed_in_block = true;
          break;
        }
        if (written_mask != 0) {
          can_fold = false;
          break;
        }
      }
      if (can_fold && !killed_in_block && !inherited_reads.empty() && all_reads_marked_scratch &&
          (scr_mask & live_out_mask) == 0) {
        killed_in_block = true;
      }
      if (!killed_in_block) {
        can_fold = false;
      }
    }
    if (can_fold) {
      if (RtlExpr* mset = FindMutableSetForRegInPattern(&blk[def_idx].pattern, scr_hr, smode,
                                                        /*is_pseudo=*/false, gp64, fp64);
          mset != nullptr && try_rewrite_all_reads(inherited_reads, scr_hr, smode, *sp_expr)) {
        mset->children[0] = *sp_expr;
        blk[k] = make_deleted();
      }
    }
  }

  // 1c. Rewrite any remaining `(mem off)` references in patterns and liveness
  //     notes to `(reg p_spill)` (or `(subreg:SI (reg:DI p_spill) w)`).
  auto rewrite_mem = [&](auto&& self, RtlExpr* e, bool unwrap_subreg) -> void {
    if (const std::optional<RtlExpr> sp_expr = match_spill_mem(*e, unwrap_subreg);
        sp_expr.has_value()) {
      *e = *sp_expr;
      return;
    }
    for (RtlExpr& ch : e->children) {
      self(self, &ch, unwrap_subreg);
    }
  };
  for (RtlPatternAndNotes& pn : blk) {
    if (pn.pattern.op != RtlOp::kNote) {
      rewrite_mem(rewrite_mem, &pn.pattern, /*unwrap_subreg=*/false);
      for (RtlRegNote& note : pn.reg_notes) {
        if (note.kind == RtlMachineMode::kRegDead || note.kind == RtlMachineMode::kRegUnused) {
          rewrite_mem(rewrite_mem, &note.datum, /*unwrap_subreg=*/true);
        }
      }
    }
  }
}

// Mirrors `reload1.c:5186-5258` (`choose_reload_regs` output-reload
// inheritance) for `sim_view`: when `(set (reg:SF|DF fpr) <fp_alu>)` +
// `(set (reg:SF|DF gpr) (reg:SF|DF fpr))` has a reconstructed same-size integer
// pseudo destination `folded_dst = (subreg:SF|DF (reg[/v]:SI|DI p) 0)` and
// later insns in `blk` inherit `fpr` up to a consumer carrying `(REG_DEAD p)`,
// rewrites those inherited `fpr` reads to `folded_dst` and folds the `mfc1`.
bool TryFoldInheritedFprOutputReloadInSimBlock(const RtlControlFlowGraph& out,
                                               const BlockLiveOutMasks& live_out, size_t def_idx,
                                               int fpr, RtlMachineMode fmode, int gpr,
                                               const RtlExpr& folded_dst, bool gp64, bool fp64,
                                               std::vector<RtlPatternAndNotes>* blk_ptr) {
  if (!folded_dst.IsSubreg() || folded_dst.children.empty() ||
      !folded_dst.children[0].IsPseudoReg()) {
    return false;
  }
  auto& blk = *blk_ptr;
  const size_t m = blk.size();
  const int p = folded_dst.children[0].RegNo();
  const uint64_t fpr_mask = HardRegSpanMask64(fpr, fmode, gp64, fp64);
  const uint64_t gpr_mask = HardRegSpanMask64(gpr, fmode, gp64, fp64);
  std::vector<size_t> use_idxs;
  bool killed = false;
  for (size_t u = def_idx + 2; u < m; ++u) {
    const RtlExpr& up = blk[u].pattern;
    if (up.op == RtlOp::kNote) continue;
    if (up.op == RtlOp::kUse) {
      bool reads_f = false;
      bool writes_f = false;
      CheckInsnHardRegReadWrite(up, fpr_mask, out.sideband.reg_renumber, gp64, fp64, &reads_f,
                                &writes_f);
      if (reads_f) return false;
      continue;
    }
    if (up.op == RtlOp::kSequence || (up.IsSet() && up.SetDest().op == RtlOp::kPc)) {
      bool reads_f = false;
      bool writes_f = false;
      CheckInsnHardRegReadWrite(up, fpr_mask, out.sideband.reg_renumber, gp64, fp64, &reads_f,
                                &writes_f);
      if (reads_f) return false;
      break;
    }
    if (ContainsCallOp(up)) {
      if (!CallReadsHardRegMask(blk[u], fpr_mask, out.sideband.reg_renumber, gp64, fp64) &&
          IsCallUsedHardReg(fpr) && !IsCallUsedHardReg(gpr)) {
        killed = true;
        break;
      }
      return false;
    }
    bool reads_f = false;
    bool writes_full_f = false;
    uint64_t written_f = 0;
    CheckInsnHardRegReadWrite(up, fpr_mask, out.sideband.reg_renumber, gp64, fp64, &reads_f,
                              &writes_full_f, &written_f);
    bool reads_g = false;
    bool writes_full_g = false;
    uint64_t written_g = 0;
    CheckInsnHardRegReadWrite(up, gpr_mask, out.sideband.reg_renumber, gp64, fp64, &reads_g,
                              &writes_full_g, &written_g);
    if (reads_f) {
      if (HasRegDeadOrUnusedNoteForReg(blk[u], fpr, /*include_unused=*/true)) return false;
      use_idxs.push_back(u);
      if (writes_full_f) {
        killed = true;
        break;
      }
      if (HasRegDeadOrUnusedNoteForReg(blk[u], p, /*include_unused=*/false) &&
          !HardRegUsedLaterBeforeDef(blk, u + 1, fpr, fmode, out.sideband.reg_renumber, gp64, fp64,
                                     live_out.MaskExcludingPseudo(p))) {
        killed = true;
        break;
      }
      if (written_f != 0 || written_g != 0) {
        return false;
      }
    } else if (writes_full_f) {
      killed = true;
      break;
    } else if (written_f != 0 || written_g != 0) {
      return false;
    }
  }
  if (use_idxs.empty() || (!killed && (fpr_mask & live_out.MaskExcludingPseudo(p)) != 0) ||
      !HasRegDeadOrUnusedNoteForReg(blk[use_idxs.back()], p, /*include_unused=*/false)) {
    return false;
  }
  std::vector<RtlExpr> rewritten;
  rewritten.reserve(use_idxs.size());
  for (size_t u : use_idxs) {
    RtlExpr trial = blk[u].pattern;
    if (!RewriteHardRegReadsInPattern(fpr, fmode, folded_dst, &trial)) return false;
    rewritten.push_back(std::move(trial));
  }
  for (size_t idx = 0; idx < use_idxs.size(); ++idx) {
    blk[use_idxs[idx]].pattern = std::move(rewritten[idx]);
  }
  blk[def_idx].pattern.children[0] = folded_dst;
  blk[def_idx + 1] = RtlPatternAndNotes{.pattern = RtlExpr::MakeNote("NOTE_INSN_DELETED")};
  return true;
}

// Reconstructs `(subreg:SF|DF (reg[/v]:SI|DI p) w)` on any surviving unfolded
// cross-bank `mtc1`/`dmtc1`/`mfc1`/`dmfc1` move in `sim_view` so `local_alloc`
// and `global_alloc` simulation do not observe a phantom conflict between live
// integer pseudo `p` and its own bare home hard GPR (`reload.c:1013-1025`).
void ReconstructSurvivingCrossBankGprSubregsInSimBlock(const RtlControlFlowGraph& out,
                                                       int opt_level, bool gp64, bool fp64,
                                                       std::vector<RtlPatternAndNotes>* blk_ptr) {
  auto& blk = *blk_ptr;
  const size_t m = blk.size();
  auto is_fpr_reg = [&](const RtlExpr& e) {
    if (!e.IsReg() || e.IsArgPointerReg()) return false;
    int hr = e.RegNo();
    if (hr >= kFirstPseudoRegister) {
      const auto rit = out.sideband.reg_renumber.find(hr);
      hr = (rit != out.sideband.reg_renumber.end()) ? rit->second : -1;
    }
    return hr >= kFirstFprRegnum && hr <= kLastFprRegnum;
  };
  for (size_t i = 0; i < m; ++i) {
    RtlExpr& pat = blk[i].pattern;
    if (!pat.IsSet() || pat.children.size() != 2 || pat.SetDest().mode != pat.SetSrc().mode ||
        (pat.SetDest().mode != RtlMachineMode::kSF && pat.SetDest().mode != RtlMachineMode::kDF)) {
      continue;
    }
    if (is_fpr_reg(pat.SetDest()) && pat.SetSrc().IsHardReg() && !pat.SetSrc().flags.Any()) {
      if (const std::optional<RtlExpr> pun_subreg = TryReconstructAlteredGprSubregInBlock(
              blk, i, /*is_write=*/false, out.sideband.reg_renumber, pat.SetSrc(), opt_level, gp64,
              fp64, out.sideband.frame_pointer_needed);
          pun_subreg.has_value()) {
        pat.children[1] = *pun_subreg;
      }
    } else if (is_fpr_reg(pat.SetSrc()) && pat.SetDest().IsHardReg() &&
               !pat.SetDest().flags.Any()) {
      if (const std::optional<RtlExpr> pun_subreg = TryReconstructAlteredGprSubregInBlock(
              blk, i, /*is_write=*/true, out.sideband.reg_renumber, pat.SetDest(), opt_level, gp64,
              fp64, out.sideband.frame_pointer_needed);
          pun_subreg.has_value()) {
        pat.children[0] = *pun_subreg;
      }
    }
  }
}

// Folds remaining non-spill input/output reload scratches onto `blk` after
// reload spill slots have been projected (`reload1.c:5186-5258, 5641`,
// `config/mips/mips.md:407-422, 848-866, 963-1077, 3722-3753, 3949-3980,
// 4174-4205`).
void FoldReloadScratchesInSimBlock(const RtlControlFlowGraph& out,
                                   const std::vector<uint64_t>* block_scratch_masks,
                                   const BlockLiveOutMasks& live_out, int opt_level, bool gp64,
                                   bool fp64, std::vector<RtlPatternAndNotes>* blk_ptr) {
  auto& blk = *blk_ptr;
  const size_t m = blk.size();
  auto make_deleted = []() {
    return RtlPatternAndNotes{.pattern = RtlExpr::MakeNote("NOTE_INSN_DELETED")};
  };

  // 2. Fold demoted input reload scratches (`demoted_reload_scratch_masks`),
  //    refusing to substitute `src_expr` across any intervening insn that
  //    writes/clobbers a register referenced by `src_expr`.
  if (block_scratch_masks != nullptr) {
    absl::btree_map<size_t, std::pair<int, RtlMachineMode>> folded_def_insns;
    for (size_t i = 0; i < m && i < block_scratch_masks->size(); ++i) {
      const uint64_t smask = (*block_scratch_masks)[i];
      if (smask == 0 || blk[i].pattern.op == RtlOp::kNote) {
        continue;
      }
      for (int hr = 0; hr < 64; ++hr) {
        if ((smask & (uint64_t{1} << hr)) == 0 || !blk[i].pattern.ContainsReg(hr)) {
          continue;
        }
        for (size_t rev = i; rev > 0; --rev) {
          const size_t k = rev - 1;
          const RtlExpr& pk = blk[k].pattern;
          if (pk.op == RtlOp::kNote) {
            continue;
          }
          if (pk.IsSet() && pk.SetDest().IsHardReg() && !pk.SetDest().IsArgPointerReg() &&
              pk.SetDest().RegNo() == hr) {
            if (k >= block_scratch_masks->size() ||
                ((*block_scratch_masks)[k] & (uint64_t{1} << hr)) == 0) {
              break;
            }
            const RtlOp src_op = pk.SetSrc().op;
            const bool simple_reload_src =
                (src_op == RtlOp::kReg || src_op == RtlOp::kMem || src_op == RtlOp::kConstInt ||
                 src_op == RtlOp::kConstDouble || src_op == RtlOp::kSubreg);
            if (!simple_reload_src) {
              break;
            }
            absl::btree_set<int> src_pseudos;
            HardRegSet src_hard_regs;
            pk.SetSrc().Visit([&](const RtlExpr& n) {
              if (n.op == RtlOp::kReg && !n.IsArgPointerReg()) {
                if (n.IsPseudoReg()) {
                  src_pseudos.insert(n.RegNo());
                } else {
                  const int nregs = std::max(1, MipsHardRegNregs(n.RegNo(), n.mode, gp64, fp64));
                  for (int w = 0; w < nregs && n.RegNo() + w < kFirstPseudoRegister; ++w) {
                    src_hard_regs.SetBit(n.RegNo() + w);
                  }
                }
              }
            });
            bool src_clobbered = false;
            if (!src_pseudos.empty() || !src_hard_regs.IsEmpty()) {
              for (size_t mid = k + 1; mid < i && !src_clobbered; ++mid) {
                const RtlExpr& mp = blk[mid].pattern;
                if (mp.op == RtlOp::kNote) {
                  continue;
                }
                auto check_write = [&](const RtlExpr& raw_dst) {
                  const RtlExpr* dst = &raw_dst;
                  while (dst->op == RtlOp::kSubreg || dst->op == RtlOp::kStrictLowPart ||
                         dst->op == RtlOp::kZeroExtract || dst->op == RtlOp::kSignExtract) {
                    if (dst->children.empty()) {
                      return;
                    }
                    dst = &dst->children[0];
                  }
                  if (dst->op != RtlOp::kReg || dst->IsArgPointerReg()) {
                    return;
                  }
                  if (dst->IsPseudoReg()) {
                    if (src_pseudos.contains(dst->RegNo())) {
                      src_clobbered = true;
                      return;
                    }
                    if (!src_hard_regs.IsEmpty()) {
                      const auto rit = out.sideband.reg_renumber.find(dst->RegNo());
                      if (rit != out.sideband.reg_renumber.end() && rit->second >= 0) {
                        const int nregs =
                            std::max(1, MipsHardRegNregs(rit->second, dst->mode, gp64, fp64));
                        for (int w = 0; w < nregs && rit->second + w < kFirstPseudoRegister; ++w) {
                          if (src_hard_regs.TestBit(rit->second + w)) {
                            src_clobbered = true;
                            break;
                          }
                        }
                      }
                    }
                  } else if (!src_hard_regs.IsEmpty()) {
                    const int nregs =
                        std::max(1, MipsHardRegNregs(dst->RegNo(), dst->mode, gp64, fp64));
                    for (int w = 0; w < nregs && dst->RegNo() + w < kFirstPseudoRegister; ++w) {
                      if (src_hard_regs.TestBit(dst->RegNo() + w)) {
                        src_clobbered = true;
                        break;
                      }
                    }
                  }
                };
                if (mp.IsSet()) {
                  check_write(mp.SetDest());
                } else if (mp.IsParallel()) {
                  for (const RtlExpr& ch : mp.children) {
                    if (ch.IsSet()) {
                      check_write(ch.SetDest());
                    } else if (ch.op == RtlOp::kClobber && !ch.children.empty()) {
                      check_write(ch.children[0]);
                    }
                  }
                } else if (mp.op == RtlOp::kClobber && !mp.children.empty()) {
                  check_write(mp.children[0]);
                }
                if (!src_clobbered && !src_hard_regs.IsEmpty() && ContainsCallOp(mp)) {
                  for (int r = 0; r < kFirstPseudoRegister; ++r) {
                    if (IsCallUsedHardReg(r) && src_hard_regs.TestBit(r)) {
                      src_clobbered = true;
                      break;
                    }
                  }
                  if (!src_clobbered) {
                    for (const RtlExpr& fu : blk[mid].call_fusage) {
                      if (fu.op == RtlOp::kClobber && !fu.children.empty()) {
                        check_write(fu.children[0]);
                      }
                    }
                  }
                }
              }
            }
            if (src_clobbered) {
              break;
            }
            const RtlMachineMode hmode = pk.SetDest().mode;
            RtlExpr src_expr = pk.SetSrc();
            if (src_expr.IsHardReg() && !src_expr.flags.Any() &&
                (src_expr.mode == RtlMachineMode::kSF || src_expr.mode == RtlMachineMode::kDF)) {
              if (const std::optional<RtlExpr> pun_subreg = TryReconstructAlteredGprSubregInBlock(
                      blk, k, /*is_write=*/false, out.sideband.reg_renumber, src_expr, opt_level,
                      gp64, fp64, out.sideband.frame_pointer_needed);
                  pun_subreg.has_value()) {
                src_expr = *pun_subreg;
              }
            }
            if (RewriteHardRegReadsInPattern(hr, hmode, src_expr, &blk[i].pattern)) {
              if (src_expr.IsPseudoReg() &&
                  HasRegDeadOrUnusedNoteForReg(blk[k], src_expr.RegNo(),
                                               /*include_unused=*/false)) {
                blk[i].reg_notes.push_back(RtlRegNote{
                    .kind = RtlMachineMode::kRegDead,
                    .list_op = RtlOp::kExprList,
                    .datum = src_expr,
                });
              }
              folded_def_insns.try_emplace(k, std::make_pair(hr, hmode));
            }
            break;
          }
          if (ContainsCallOp(pk) || pk.op == RtlOp::kSequence ||
              (pk.IsSet() && pk.SetDest().op == RtlOp::kPc)) {
            break;
          }
        }
      }
    }
    for (const auto& [k, hr_mode] : folded_def_insns) {
      if (!HardRegUsedLaterBeforeDef(blk, k + 1, hr_mode.first, hr_mode.second,
                                     out.sideband.reg_renumber, gp64, fp64,
                                     live_out.MaskExcludingPseudo())) {
        blk[k] = make_deleted();
      }
    }
  }

  // 3. Fold MD-promoted GPR input reloads `(set (reg gpr) (reg p_md))`
  //    (`reload.c:1311-1326`, `reload1.c:4768, 5641`: non-earlyclobber insns
  //    may reuse the destination's hard reg for an input reload, overwriting
  //    `gpr` at `blk[i + 1]` even when the destination pseudo is live-out).
  for (size_t i = 0; i + 1 < m; ++i) {
    const RtlExpr& pat = blk[i].pattern;
    if (!pat.IsSet() || !pat.SetDest().IsHardReg() || pat.SetDest().IsArgPointerReg() ||
        pat.SetDest().RegNo() < 2 || pat.SetDest().RegNo() >= 32 || !pat.SetSrc().IsPseudoReg()) {
      continue;
    }
    const auto rit = out.sideband.reg_renumber.find(pat.SetSrc().RegNo());
    if (rit == out.sideband.reg_renumber.end() ||
        (rit->second != kHiRegnum && rit->second != kLoRegnum)) {
      continue;
    }
    const int gpr = pat.SetDest().RegNo();
    const uint64_t gpr_mask = HardRegSpanMask64(gpr, pat.SetDest().mode, gp64, fp64);
    bool reads_consumer = false;
    bool writes_full_consumer = false;
    CheckInsnHardRegReadWrite(blk[i + 1].pattern, gpr_mask, out.sideband.reg_renumber, gp64, fp64,
                              &reads_consumer, &writes_full_consumer);
    if (reads_consumer &&
        (writes_full_consumer ||
         !HardRegUsedLaterBeforeDef(blk, i + 2, gpr, pat.SetDest().mode, out.sideband.reg_renumber,
                                    gp64, fp64, live_out.MaskExcludingPseudo())) &&
        RewriteHardRegReadsInPattern(gpr, pat.SetDest().mode, pat.SetSrc(), &blk[i + 1].pattern)) {
      blk[i] = make_deleted();
    }
  }

  // 3b. Fold already-pinned cross-bank GPR->FPR (`mtc1`/`dmtc1`) input reload
  //     scratches `(set (reg:SF/DF fpr) (reg:SF/DF gpr))` into their sole
  //     subsequent non-copy FP ALU consumer (`reload1.c:5641`,
  //     `local-alloc.c:1798-1820`). When an earlier wider-mode scratch on the
  //     same hard FPR left `fpr` pinned as a raw hard reg during web
  //     construction, `DemoteCrossBankFprReloadScratches` skips it; leaving the
  //     raw hard FPR exposed in `sim_view` would inject a phantom
  //     `qty_phys_sugg` on the consumer's destination pseudo.
  for (size_t i = 0; i + 1 < m; ++i) {
    const RtlExpr& pat = blk[i].pattern;
    if (!pat.IsSet() || !pat.SetDest().IsHardReg() || pat.SetDest().IsArgPointerReg() ||
        pat.SetDest().flags.integrated || pat.SetDest().mode != pat.SetSrc().mode) {
      continue;
    }
    const RtlExpr* inner_src = &pat.SetSrc();
    if (inner_src->op == RtlOp::kSubreg && !inner_src->children.empty()) {
      inner_src = &inner_src->children[0];
    }
    if (!inner_src->IsReg() || inner_src->IsArgPointerReg()) {
      continue;
    }
    const RtlMachineMode dmode = pat.SetDest().mode;
    if (dmode != RtlMachineMode::kSF && dmode != RtlMachineMode::kDF) {
      continue;
    }
    const int fpr = pat.SetDest().RegNo();
    const int fpr_nw = std::max(1, MipsHardRegNregs(fpr, dmode, gp64, fp64));
    if (fpr < kFirstFprRegnum || fpr + fpr_nw - 1 > kLastFprRegnum) {
      continue;
    }
    int src_hr = -1;
    if (inner_src->IsPseudoReg()) {
      const auto rit = out.sideband.reg_renumber.find(inner_src->RegNo());
      if (rit == out.sideband.reg_renumber.end()) {
        continue;
      }
      src_hr = rit->second;
    } else {
      src_hr = inner_src->RegNo();
    }
    const int src_nw = std::max(std::max(1, MipsHardRegNregs(src_hr, dmode, gp64, fp64)),
                                MipsHardRegNregs(src_hr, inner_src->mode, gp64, fp64));
    const bool valid_src_gpr =
        (src_hr >= 2 && src_hr + src_nw - 1 <= 25) ||
        (src_hr == kFramePointerRegno && !out.sideband.frame_pointer_needed && src_nw == 1);
    if (!valid_src_gpr) {
      continue;
    }
    bool notes_ok = true;
    for (const RtlRegNote& note : blk[i].reg_notes) {
      if (note.kind != RtlMachineMode::kRegDead && note.kind != RtlMachineMode::kRegUnused) {
        notes_ok = false;
        break;
      }
      if (note.datum.IsHardReg() && note.datum.RegNo() == fpr) {
        notes_ok = false;
        break;
      }
    }
    if (!notes_ok) {
      continue;
    }
    auto insn_writes_reg_span = [&](const RtlExpr& p, int base_hr, int nw, int match_pseudo) {
      bool hit = false;
      auto check_dst = [&](const RtlExpr& raw_dst) {
        const RtlExpr* d = &raw_dst;
        while (d->op == RtlOp::kSubreg || d->op == RtlOp::kStrictLowPart ||
               d->op == RtlOp::kZeroExtract || d->op == RtlOp::kSignExtract) {
          if (d->children.empty()) return;
          d = &d->children[0];
        }
        if (d->op != RtlOp::kReg || d->IsArgPointerReg()) return;
        if (d->IsPseudoReg()) {
          if (match_pseudo >= 0 && d->RegNo() == match_pseudo) {
            hit = true;
            return;
          }
          const auto rit = out.sideband.reg_renumber.find(d->RegNo());
          if (rit != out.sideband.reg_renumber.end() && rit->second >= 0) {
            const int dnw = std::max(1, MipsHardRegNregs(rit->second, d->mode, gp64, fp64));
            if (rit->second < base_hr + nw && base_hr < rit->second + dnw) {
              hit = true;
            }
          }
        } else {
          const int dnw = std::max(1, MipsHardRegNregs(d->RegNo(), d->mode, gp64, fp64));
          if (d->RegNo() < base_hr + nw && base_hr < d->RegNo() + dnw) {
            hit = true;
          }
        }
      };
      if (p.IsSet()) {
        check_dst(p.SetDest());
      } else if (p.IsParallel()) {
        for (const RtlExpr& ch : p.children) {
          if (ch.IsSet()) {
            check_dst(ch.SetDest());
          } else if (ch.op == RtlOp::kClobber && !ch.children.empty()) {
            check_dst(ch.children[0]);
          }
        }
      } else if (p.op == RtlOp::kClobber && !p.children.empty()) {
        check_dst(p.children[0]);
      }
      return hit;
    };
    const int src_pseudo = inner_src->IsPseudoReg() ? inner_src->RegNo() : -1;
    for (size_t u = i + 1; u < m; ++u) {
      const RtlExpr& up = blk[u].pattern;
      if (up.op == RtlOp::kNote) {
        continue;
      }
      if (ContainsCallOp(up) || up.op == RtlOp::kSequence ||
          (up.IsSet() && up.SetDest().op == RtlOp::kPc)) {
        break;
      }
      if (up.ContainsReg(fpr)) {
        const bool is_plain_copy_or_mem_or_marker =
            up.op == RtlOp::kUse || up.op == RtlOp::kClobber ||
            (up.IsSet() && (up.SetSrc().op == RtlOp::kReg || up.SetSrc().op == RtlOp::kMem ||
                            up.SetDest().op == RtlOp::kMem));
        bool reads_consumer = false;
        bool writes_full_consumer = false;
        CheckInsnHardRegReadWrite(up, HardRegSpanMask64(fpr, dmode, gp64, fp64),
                                  out.sideband.reg_renumber, gp64, fp64, &reads_consumer,
                                  &writes_full_consumer);
        if (!is_plain_copy_or_mem_or_marker && reads_consumer &&
            !HasRegDeadOrUnusedNoteForReg(blk[u], fpr, /*include_unused=*/true) &&
            (writes_full_consumer ||
             !HardRegUsedLaterBeforeDef(blk, u + 1, fpr, dmode, out.sideband.reg_renumber, gp64,
                                        fp64, live_out.MaskExcludingPseudo()))) {
          RtlExpr src_expr = pat.SetSrc();
          if (src_expr.IsHardReg() && !src_expr.flags.Any() &&
              (src_expr.mode == RtlMachineMode::kSF || src_expr.mode == RtlMachineMode::kDF)) {
            if (const std::optional<RtlExpr> pun_subreg = TryReconstructAlteredGprSubregInBlock(
                    blk, i, /*is_write=*/false, out.sideband.reg_renumber, src_expr, opt_level,
                    gp64, fp64, out.sideband.frame_pointer_needed);
                pun_subreg.has_value()) {
              src_expr = *pun_subreg;
            }
          }
          if (RewriteHardRegReadsInPattern(fpr, dmode, src_expr, &blk[u].pattern)) {
            if (inner_src->IsPseudoReg() &&
                HasRegDeadOrUnusedNoteForReg(blk[i], inner_src->RegNo(),
                                             /*include_unused=*/false)) {
              blk[u].reg_notes.push_back(RtlRegNote{
                  .kind = RtlMachineMode::kRegDead,
                  .list_op = RtlOp::kExprList,
                  .datum = *inner_src,
              });
            }
            blk[i] = make_deleted();
          }
        }
        break;
      }
      if (insn_writes_reg_span(up, fpr, fpr_nw, -1) ||
          insn_writes_reg_span(up, src_hr, src_nw, src_pseudo)) {
        break;
      }
    }
  }

  // 4. Fold demoted output reloads: MD (`64 hi`/`65 lo`) parallel output
  //    reloads (`config/mips/mips.md:848-866, 963-1077`), `!gp64` `DImode`
  //    `"&d"` earlyclobber output reloads (`407-422, 3722-3753, 3949-3980,
  //    4174-4205`), and FPR output reload scratches (`reload1.c:5641`).
  for (size_t i = 0; i + 1 < m; ++i) {
    const RtlExpr& pat = blk[i].pattern;
    if (pat.IsParallel() && pat.children.size() >= 2 && pat.children[0].IsSet() &&
        pat.children[0].SetDest().IsHardReg() && !pat.children[0].SetDest().IsArgPointerReg()) {
      const int dst_hr = pat.children[0].SetDest().RegNo();
      const RtlMachineMode dmode = pat.children[0].SetDest().mode;
      const RtlExpr& npat = blk[i + 1].pattern;
      if ((dst_hr == kHiRegnum || dst_hr == kLoRegnum) && npat.IsSet() &&
          npat.SetDest().IsPseudoReg() && npat.SetDest().mode == dmode &&
          npat.SetSrc().IsHardReg() && !npat.SetSrc().IsArgPointerReg() &&
          npat.SetSrc().RegNo() == dst_hr && npat.SetSrc().mode == dmode) {
        const auto rit = out.sideband.reg_renumber.find(npat.SetDest().RegNo());
        if (rit != out.sideband.reg_renumber.end() && rit->second != kHiRegnum &&
            rit->second != kLoRegnum) {
          bool md_read_later = false;
          for (size_t u = i + 2; u < m; ++u) {
            if (blk[u].pattern.op == RtlOp::kNote) {
              continue;
            }
            if (blk[u].pattern.ContainsReg(dst_hr)) {
              const bool pure_overwrite = blk[u].pattern.IsParallel() &&
                                          !blk[u].pattern.children.empty() &&
                                          blk[u].pattern.children[0].IsSet() &&
                                          blk[u].pattern.children[0].SetDest().IsHardReg() &&
                                          blk[u].pattern.children[0].SetDest().RegNo() == dst_hr &&
                                          !blk[u].pattern.children[0].SetSrc().ContainsReg(dst_hr);
              if (!pure_overwrite) {
                md_read_later = true;
              }
              break;
            }
            if (ContainsCallOp(blk[u].pattern)) {
              break;
            }
          }
          if (!md_read_later) {
            blk[i].pattern.children[0].children[0] = npat.SetDest();
            blk[i + 1] = make_deleted();
            continue;
          }
        }
      }
      if (!gp64 && pat.children[1].op == RtlOp::kClobber &&
          !pat.children[0].SetDest().flags.integrated && dmode == RtlMachineMode::kDI) {
        const RtlOp op0 = pat.children[0].SetSrc().op;
        if ((op0 == RtlOp::kPlus || op0 == RtlOp::kMinus || op0 == RtlOp::kAshift ||
             op0 == RtlOp::kAshiftrt || op0 == RtlOp::kLshiftrt) &&
            dst_hr >= 2 && dst_hr <= 24) {
          if (npat.IsSet() &&
              (npat.SetDest().IsPseudoReg() ||
               (npat.SetDest().IsHardReg() && npat.SetDest().flags.integrated)) &&
              npat.SetDest().mode == RtlMachineMode::kDI && npat.SetSrc().IsHardReg() &&
              !npat.SetSrc().IsArgPointerReg() && npat.SetSrc().RegNo() == dst_hr &&
              npat.SetSrc().mode == RtlMachineMode::kDI &&
              !HardRegUsedLaterBeforeDef(
                  blk, i + 2, dst_hr, RtlMachineMode::kDI, out.sideband.reg_renumber, gp64, fp64,
                  live_out.MaskExcludingPseudo(npat.SetDest().IsPseudoReg() ? npat.SetDest().RegNo()
                                                                            : -1))) {
            blk[i].pattern.children[0].children[0] = npat.SetDest();
            blk[i + 1] = make_deleted();
            continue;
          }
        }
      }
    }
    if (!pat.IsSet() || !pat.SetDest().IsHardReg() || pat.SetDest().IsArgPointerReg() ||
        pat.SetDest().RegNo() < kFirstFprRegnum || pat.SetDest().RegNo() > kLastFprRegnum ||
        pat.SetSrc().op == RtlOp::kReg || pat.SetSrc().op == RtlOp::kMem) {
      continue;
    }
    const int fpr = pat.SetDest().RegNo();
    const RtlExpr& npat = blk[i + 1].pattern;
    if (!npat.IsSet() || !npat.SetSrc().IsHardReg() || npat.SetSrc().IsArgPointerReg() ||
        npat.SetSrc().RegNo() != fpr || npat.SetSrc().mode != pat.SetDest().mode ||
        npat.SetDest().op != RtlOp::kReg || npat.SetDest().IsArgPointerReg() ||
        npat.SetDest().mode != npat.SetSrc().mode) {
      continue;
    }
    const int dst_r = npat.SetDest().RegNo();
    const bool dst_is_gpr_or_pseudo = (dst_r >= kFirstPseudoRegister) || (dst_r >= 2 && dst_r < 32);
    if (dst_is_gpr_or_pseudo) {
      RtlExpr folded_dst = npat.SetDest();
      int dst_excl_p = npat.SetDest().IsPseudoReg() ? dst_r : -1;
      if (folded_dst.IsHardReg() && !folded_dst.flags.Any() &&
          (folded_dst.mode == RtlMachineMode::kSF || folded_dst.mode == RtlMachineMode::kDF)) {
        if (const std::optional<RtlExpr> pun_subreg = TryReconstructAlteredGprSubregInBlock(
                blk, i + 1, /*is_write=*/true, out.sideband.reg_renumber, folded_dst, opt_level,
                gp64, fp64, out.sideband.frame_pointer_needed);
            pun_subreg.has_value()) {
          folded_dst = *pun_subreg;
          dst_excl_p = folded_dst.children[0].RegNo();
        }
      }
      if (!HardRegUsedLaterBeforeDef(blk, i + 2, fpr, pat.SetDest().mode, out.sideband.reg_renumber,
                                     gp64, fp64, live_out.MaskExcludingPseudo(dst_excl_p))) {
        blk[i].pattern.children[0] = std::move(folded_dst);
        blk[i + 1] = make_deleted();
      } else if (npat.SetDest().IsHardReg() && folded_dst.IsSubreg()) {
        (void)TryFoldInheritedFprOutputReloadInSimBlock(out, live_out, i, fpr, pat.SetDest().mode,
                                                        dst_r, folded_dst, gp64, fp64, blk_ptr);
      }
    }
  }
  ReconstructSurvivingCrossBankGprSubregsInSimBlock(out, opt_level, gp64, fp64, blk_ptr);
}

void ProjectPostReloadArtifactsOntoSimBlocks(
    const RtlControlFlowGraph& out, const absl::flat_hash_set<int64_t>& reload_spill_offsets,
    const std::vector<std::vector<uint64_t>>& demoted_reload_scratch_masks,
    const std::vector<std::vector<int>>& cs_save_span,
    const std::vector<std::vector<int>>& cs_restore_span, int opt_level, bool gp64, bool fp64,
    std::vector<std::vector<RtlPatternAndNotes>>* sim_blocks,
    absl::btree_map<int64_t, int>* spill_pseudo_by_offset,
    absl::btree_set<int>* synthetic_spill_pseudos, int* next_synth_regno) {
  const int spill_base =
      out.sideband.frame_pointer_needed ? kFramePointerRegno : kStackPointerRegno;
  const int64_t min_off = std::max(0, out.sideband.outgoing_args_size);
  absl::btree_map<int64_t, RtlMachineMode> wide_mode_by_off;
  if (!reload_spill_offsets.empty()) {
    for (const auto& sblk : *sim_blocks) {
      for (const RtlPatternAndNotes& pn : sblk) {
        if (pn.pattern.op == RtlOp::kNote) {
          continue;
        }
        pn.pattern.Visit([&](const RtlExpr& n) {
          if (n.op == RtlOp::kMem && !n.children.empty() && !n.flags.volatil &&
              !n.flags.in_struct) {
            if (const std::optional<int64_t> off =
                    ExtractBaseRelativeConstOffset(n.children[0], spill_base);
                off.has_value() && reload_spill_offsets.contains(*off)) {
              const auto it = wide_mode_by_off.find(*off);
              if (it == wide_mode_by_off.end() ||
                  MipsModeByteSize(n.mode) > MipsModeByteSize(it->second)) {
                wide_mode_by_off[*off] = n.mode;
              }
            }
          }
        });
      }
    }
  }
  std::vector<int64_t> sorted_offsets(reload_spill_offsets.begin(), reload_spill_offsets.end());
  std::sort(sorted_offsets.begin(), sorted_offsets.end());
  absl::btree_map<int64_t, SpillSlotProjectionRef> spill_slot_by_offset;
  for (int64_t off : sorted_offsets) {
    if (spill_slot_by_offset.contains(off)) {
      continue;
    }
    const auto mit = wide_mode_by_off.find(off);
    const RtlMachineMode wmode =
        (mit != wide_mode_by_off.end()) ? mit->second : RtlMachineMode::kSi;
    const int sp = (*next_synth_regno)++;
    const SpillSlotProjectionRef ref{.pseudo = sp, .wide_mode = wmode, .wide_off = off};
    (*spill_pseudo_by_offset)[off] = sp;
    spill_slot_by_offset[off] = ref;
    synthetic_spill_pseudos->insert(sp);
    if (!gp64 && MipsModeByteSize(wmode) == 8 && off >= min_off && ((off - min_off) % 8) == 0 &&
        reload_spill_offsets.contains(off + 4)) {
      (*spill_pseudo_by_offset)[off + 4] = sp;
      spill_slot_by_offset[off + 4] = ref;
    }
  }

  absl::btree_map<int, int> pseudo_mention_count;
  if (!spill_slot_by_offset.empty()) {
    for (const auto& sblk : *sim_blocks) {
      for (const RtlPatternAndNotes& pn : sblk) {
        if (pn.pattern.op == RtlOp::kNote) {
          continue;
        }
        pn.pattern.Visit([&](const RtlExpr& n) {
          if (n.IsPseudoReg()) {
            ++pseudo_mention_count[n.RegNo()];
          }
        });
      }
    }
  }

  absl::btree_map<int, RtlMachineMode> pseudo_modes;
  uint64_t exit_live_mask = 0;
  for (const auto& sblk : *sim_blocks) {
    for (const RtlPatternAndNotes& pn : sblk) {
      if (pn.pattern.op == RtlOp::kNote) continue;
      pn.pattern.Visit([&](const RtlExpr& n) {
        if (n.IsPseudoReg() && n.mode != RtlMachineMode::kNone) {
          const auto mit = pseudo_modes.find(n.RegNo());
          if (mit == pseudo_modes.end() ||
              MipsModeByteSize(n.mode) > MipsModeByteSize(mit->second)) {
            pseudo_modes[n.RegNo()] = n.mode;
          }
        } else if (n.IsHardReg() && !n.IsArgPointerReg() && n.flags.integrated) {
          const int r = n.RegNo();
          if (IsFunctionReturnHardReg(r)) {
            exit_live_mask |= HardRegSpanMask64(r, n.mode, gp64, fp64);
          }
        }
      });
    }
  }
  if (out.sideband.epilogue_delay_pattern.has_value() &&
      !out.sideband.epilogue_delay_pattern->empty()) {
    if (const absl::StatusOr<RtlPatternAndNotes> ep_pn =
            ParsePatternAndNotes(*out.sideband.epilogue_delay_pattern);
        ep_pn.ok()) {
      for (int r = 0; r < kFirstPseudoRegister && r < 64; ++r) {
        bool reads = false;
        bool writes_full = false;
        CheckInsnHardRegReadWrite(ep_pn->pattern, uint64_t{1} << r, out.sideband.reg_renumber, gp64,
                                  fp64, &reads, &writes_full);
        if (reads) {
          exit_live_mask |= (uint64_t{1} << r);
        }
      }
    }
  }

  for (size_t b = 0; b < sim_blocks->size(); ++b) {
    auto& blk = (*sim_blocks)[b];
    BlockLiveOutMasks live_out;
    if (b < out.rpo_blocks.size()) {
      const RtlBasicBlock& rblk = out.rpo_blocks[b];
      auto add_live_in = [&](size_t target) {
        const auto it = out.sideband.basic_block_live_at_start.find(static_cast<int>(target));
        if (it == out.sideband.basic_block_live_at_start.end()) return;
        for (int r : it->second) {
          if (r >= 0 && r < 64) {
            live_out.raw_and_exit_mask |= (uint64_t{1} << r);
          } else if (r >= kFirstPseudoRegister) {
            if (const auto rit = out.sideband.reg_renumber.find(r);
                rit != out.sideband.reg_renumber.end() && rit->second >= 0 && rit->second < 64) {
              const auto mit = pseudo_modes.find(r);
              const RtlMachineMode pmode =
                  (mit != pseudo_modes.end()) ? mit->second : RtlMachineMode::kSi;
              live_out.pseudo_masks[r] |= HardRegSpanMask64(rit->second, pmode, gp64, fp64);
            }
          }
        }
      };
      for (size_t succ : rblk.successors) {
        add_live_in(succ);
      }
      for (size_t target : rblk.addr_vec_targets) {
        add_live_in(target);
      }
      if (rblk.successors.empty() && rblk.addr_vec_targets.empty()) {
        live_out.raw_and_exit_mask |= exit_live_mask;
      }
    }
    // 0. Strip post-alloc `caller-save` save/restore insns (`caller-save.c`,
    //    `reload1.c:1446, 1906`) so `local_alloc_model` sees exact pre-reload
    //    `n_refs`, `n_sets`, and single-def liveness for call-crossing pseudos.
    for (size_t i = 0; i < blk.size(); ++i) {
      const bool is_cs_save =
          (b < cs_save_span.size() && i < cs_save_span[b].size() && cs_save_span[b][i] > 0);
      const bool is_cs_restore = (b < cs_restore_span.size() && i < cs_restore_span[b].size() &&
                                  cs_restore_span[b][i] > 0);
      if (is_cs_save || is_cs_restore) {
        blk[i] = RtlPatternAndNotes{.pattern = RtlExpr::MakeNote("NOTE_INSN_DELETED")};
      }
    }
    // 1. Project reload spill slots BEFORE folding demoted input scratches so
    //    reload-inherited output spills do not get cloned as expressions.
    const std::vector<uint64_t>* block_masks =
        (b < demoted_reload_scratch_masks.size()) ? &demoted_reload_scratch_masks[b] : nullptr;
    ProjectReloadSpillSlotsInSimBlock(out, spill_base, spill_slot_by_offset, pseudo_mention_count,
                                      block_masks, live_out.MaskExcludingPseudo(), gp64, fp64,
                                      &blk);
    // 2–4. Fold remaining non-spill input/output reload scratches.
    FoldReloadScratchesInSimBlock(out, block_masks, live_out, opt_level, gp64, fp64, &blk);
  }

  // 5. Split reused single-block reload spill slots (`reload1.c:2352-2358`):
  //    when a synthetic spill pseudo is referenced in only one block and is
  //    purely redefined (without reading itself) after an earlier def, each
  //    store-delimited span belongs to a distinct pre-reload local pseudo.
  absl::btree_map<int, absl::btree_set<size_t>> synth_blocks;
  for (size_t b = 0; b < sim_blocks->size(); ++b) {
    for (const RtlPatternAndNotes& pn : (*sim_blocks)[b]) {
      if (pn.pattern.op == RtlOp::kNote) {
        continue;
      }
      pn.pattern.Visit([&](const RtlExpr& n) {
        if (n.IsPseudoReg() && synthetic_spill_pseudos->contains(n.RegNo())) {
          synth_blocks[n.RegNo()].insert(b);
        }
      });
    }
  }
  for (const auto& entry : synth_blocks) {
    const int sp = entry.first;
    const auto& blks = entry.second;
    if (blks.size() != 1) {
      continue;
    }
    auto& blk = (*sim_blocks)[*blks.begin()];
    bool seen_first_def = false;
    int active_sp = sp;
    for (RtlPatternAndNotes& pn : blk) {
      if (pn.pattern.op == RtlOp::kNote || !pn.pattern.ContainsReg(sp)) {
        continue;
      }
      const RtlExpr* st = FindSetForRegInPattern(pn.pattern, sp, RtlMachineMode::kNone,
                                                 /*is_pseudo=*/true, /*gp64=*/false,
                                                 /*fp64=*/false);
      bool any_reads_sp = (st != nullptr && st->SetSrc().ContainsReg(sp));
      if (st != nullptr && !any_reads_sp && pn.pattern.IsParallel()) {
        for (const RtlExpr& ch : pn.pattern.children) {
          if (&ch == st || ch.op == RtlOp::kClobber) continue;
          if (ch.IsSet()) {
            const bool pure_reg_dst = ch.SetDest().IsReg() && !ch.SetDest().IsArgPointerReg();
            if ((!pure_reg_dst && ch.SetDest().ContainsReg(sp)) || ch.SetSrc().ContainsReg(sp)) {
              any_reads_sp = true;
              break;
            }
          } else if (ch.ContainsReg(sp)) {
            any_reads_sp = true;
            break;
          }
        }
      }
      const bool is_pure_def = (st != nullptr && !any_reads_sp);
      if (!seen_first_def) {
        if (!is_pure_def) {
          break;
        }
        seen_first_def = true;
        continue;
      }
      if (is_pure_def) {
        active_sp = (*next_synth_regno)++;
        synthetic_spill_pseudos->insert(active_sp);
      }
      if (active_sp != sp) {
        pn.RewriteRegs([&](RtlExpr& r) {
          if (r.IsPseudoReg() && r.RegNo() == sp) {
            r.SetRegNo(active_sp);
          }
        });
      }
    }
  }
}

PreReloadSimView BuildPreReloadSimView(
    const CompilationProfile& profile, const MipsTargetConfig& mips_cfg,
    const RtlControlFlowGraph& out,
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks,
    const absl::flat_hash_set<int64_t>& reload_spill_offsets,
    const std::vector<std::vector<uint64_t>>& demoted_reload_scratch_masks,
    const std::vector<std::vector<int>>& cs_save_span,
    const std::vector<std::vector<int>>& cs_restore_span, bool gp64, bool fp64,
    bool skip_instruction_string_formatting = false) {
  PreReloadSimView view;
  view.sim_cfg = out;
  view.sim_blocks = all_parsed_blocks;

  int max_regno = std::max(out.sideband.max_regno, kFirstPseudoRegister);
  for (const auto& [p, _] : out.sideband.reg_renumber) {
    max_regno = std::max(max_regno, p + 1);
  }
  for (const auto& blk : all_parsed_blocks) {
    for (const RtlPatternAndNotes& pn : blk) {
      pn.pattern.Visit([&](const RtlExpr& n) {
        if (n.IsPseudoReg()) {
          max_regno = std::max(max_regno, n.RegNo() + 1);
          view.sample_expr.try_emplace(n.RegNo(), n);
        }
      });
      absl::btree_set<int> insn_dead;
      for (const RtlRegNote& note : pn.reg_notes) {
        if ((note.kind == RtlMachineMode::kRegDead || note.kind == RtlMachineMode::kRegUnused) &&
            note.datum.IsPseudoReg() && insn_dead.insert(note.datum.RegNo()).second) {
          ++view.raw_note_deaths[note.datum.RegNo()];
        }
        if (note.kind == RtlMachineMode::kRegEquiv) {
          if (const RtlExpr* st = ExtractSingleSetInPattern(pn.pattern); st != nullptr) {
            const RtlExpr* d = &st->SetDest();
            if (d->op == RtlOp::kSubreg && !d->children.empty()) {
              d = &d->children[0];
            }
            if (d->IsPseudoReg()) {
              view.equiv_pseudos.insert(d->RegNo());
            }
          }
        }
      }
    }
  }

  int next_synth_regno = max_regno;
  absl::btree_map<int64_t, int> spill_pseudo_by_offset;
  ProjectPostReloadArtifactsOntoSimBlocks(out, reload_spill_offsets, demoted_reload_scratch_masks,
                                          cs_save_span, cs_restore_span, profile.optimize_level,
                                          gp64, fp64, &view.sim_blocks, &spill_pseudo_by_offset,
                                          &view.synthetic_spill_pseudos, &next_synth_regno);
  view.sim_cfg.sideband.max_regno = next_synth_regno;
  for (int sp : view.synthetic_spill_pseudos) {
    view.sim_cfg.sideband.reg_renumber[sp] = -1;
  }

  SyncLiveProbeFromParsedBlocks(profile, view.sim_blocks, &view.sim_cfg,
                                /*update_reg_notes=*/true, &view.live_blocks, &view.live_valid,
                                skip_instruction_string_formatting);
  view.sim_cfg_strings_formatted = !skip_instruction_string_formatting;
  view.summary = AnalyzeCfgForMipsRegAlloc(view.sim_cfg, view.sim_cfg, mips_cfg, &view.live_blocks,
                                           &view.live_valid);
  return view;
}

// Filters `reg_renumber` in-place to retain ONLY locally allocated single-block
// pseudos (clearing multi-block, multi-death, MD `CLASS_LIKELY_SPILLED_P`, and
// unallocated fallthrough pseudos so `global_alloc_model` creates allocnos for
// them per `global.c:365-430`).
void FilterPreGlobalLocalRenumber(const RtlControlFlowGraph& sim_cfg,
                                  const MipsCfgRegAllocSummary& summary,
                                  const absl::btree_set<int>& synthetic_spill_pseudos,
                                  const absl::btree_set<int>& unalloc_local_pseudos,
                                  RtlSidebandState* sideband) {
  for (auto it = sideband->reg_renumber.begin(); it != sideband->reg_renumber.end();) {
    const int p = it->first;
    const auto sit = summary.pseudo_summaries.find(p);
    const auto dit = sim_cfg.sideband.reg_n_deaths.find(p);
    const bool is_local_alloc =
        !synthetic_spill_pseudos.contains(p) && !unalloc_local_pseudos.contains(p) &&
        !summary.live_at_any_block_start.contains(p) && sit != summary.pseudo_summaries.end() &&
        sit->second.blocks_referenced.size() == 1 && sit->second.has_set_in_block &&
        !sit->second.used_before_set && !sit->second.alive_after_redef &&
        sit->second.note_deaths == 1 && dit != sim_cfg.sideband.reg_n_deaths.end() &&
        dit->second == 1 && !IsLikelySpilledLocalPseudo(p, summary) &&
        it->second != kFramePointerRegno;
    if (!is_local_alloc) {
      sideband->reg_renumber.erase(it++);
    } else {
      ++it;
    }
  }
}

// Builds a sideband-only pre-`global_alloc` input CFG for
// `BuildGlobalAllocModel(..., parsed_cache)` without copying `rpo_blocks`.
RtlControlFlowGraph BuildPreGlobalSidebandOnlyCfg(
    const RtlControlFlowGraph& sim_cfg, const MipsCfgRegAllocSummary& summary,
    const absl::btree_set<int>& synthetic_spill_pseudos,
    const absl::btree_set<int>& unalloc_local_pseudos) {
  RtlControlFlowGraph pre_global;
  pre_global.sideband = sim_cfg.sideband;
  FilterPreGlobalLocalRenumber(sim_cfg, summary, synthetic_spill_pseudos, unalloc_local_pseudos,
                               &pre_global.sideband);
  return pre_global;
}

// Builds the pre-`global_alloc` input CFG for `BuildGlobalAllocModel`: retains
// `reg_renumber` ONLY for locally allocated single-block pseudos (clearing
// multi-block, multi-death, MD `CLASS_LIKELY_SPILLED_P`, and unallocated
// fallthrough pseudos so `global_alloc_model` creates allocnos for them per
// `global.c:365-430`).
RtlControlFlowGraph BuildPreGlobalInputCfg(const RtlControlFlowGraph& sim_cfg,
                                           const MipsCfgRegAllocSummary& summary,
                                           const absl::btree_set<int>& synthetic_spill_pseudos,
                                           const absl::btree_set<int>& unalloc_local_pseudos) {
  RtlControlFlowGraph pre_global = sim_cfg;
  FilterPreGlobalLocalRenumber(sim_cfg, summary, synthetic_spill_pseudos, unalloc_local_pseudos,
                               &pre_global.sideband);
  return pre_global;
}

const ParsedGlobalAllocCfg& EnsureParsedGlobalCfg(const MipsTargetConfig& mips_cfg,
                                                  PreReloadSimView* view) {
  if (!view->cached_parsed_global_cfg.has_value()) {
    view->cached_parsed_global_cfg =
        BuildParsedGlobalAllocCfgFromPreParsed(view->sim_cfg, view->live_blocks, view->live_valid,
                                               mips_cfg, view->summary.scratch_hard_regs);
  }
  return *view->cached_parsed_global_cfg;
}

const SimResult& EnsureGlobalModelSimulated(const MipsTargetConfig& mips_cfg,
                                            PreReloadSimView* view,
                                            const absl::btree_set<int>& unalloc_locals = {}) {
  if (!view->cached_global_model.has_value() ||
      unalloc_locals != view->cached_global_unalloc_locals) {
    const ParsedGlobalAllocCfg& parsed_cfg = EnsureParsedGlobalCfg(mips_cfg, view);
    const RtlControlFlowGraph pre_global = BuildPreGlobalSidebandOnlyCfg(
        view->sim_cfg, view->summary, view->synthetic_spill_pseudos, unalloc_locals);
    view->cached_global_unalloc_locals = unalloc_locals;
    view->cached_global_model = BuildGlobalAllocModel(
        pre_global, view->sim_cfg, view->sim_cfg, mips_cfg, view->summary.pseudo_summaries,
        view->summary.pseudo_modes, view->summary.float_pseudo_reg_classes,
        view->summary.scratch_hard_regs, &parsed_cfg);
    view->cached_global_sim = SimulateGlobalAlloc(*view->cached_global_model,
                                                  SortAllocnoOrder(*view->cached_global_model),
                                                  /*simulate_reload_spills=*/true);
  }
  return *view->cached_global_sim;
}

struct LocalBlockEvalResult {
  std::optional<LocalBlockAllocModel> model;
  absl::btree_map<int, int> sim_hr;
  absl::btree_set<int> forced_spill_qtys;
  absl::btree_set<int> unalloc_locals;
  absl::btree_set<int> mismatched_pseudos;
  std::vector<int> mismatched_qtys;
  int total_mismatches = 0;
};

// Computes GCC 2.7.2's exact Pass 1 (`qty_sugg_compare`, `local-alloc.c:1435-1464`)
// followed by Pass 2 (`qty_compare`, `local-alloc.c:1489-1513`) allocation order
// over `eff_m.qtys` so the first mismatched quantity in allocation order is
// identified as the causal root of any cascade.
std::vector<int> ComputeLocalAllocOrder(const LocalBlockAllocModel& eff_m) {
  const int nq = static_cast<int>(eff_m.qtys.size());
  auto qty_pri = [&](int q) {
    return ComputeLocalQtyPriority(eff_m.qtys[q].n_refs, eff_m.qtys[q].death - eff_m.qtys[q].birth,
                                   eff_m.qtys[q].size);
  };
  auto qty_sugg_cmp = [&](int q1, int q2) {
    const int s1 = (eff_m.qtys[q1].num_copy_sugg != 0)
                       ? eff_m.qtys[q1].num_copy_sugg
                       : eff_m.qtys[q1].num_sugg * kFirstPseudoRegister;
    const int s2 = (eff_m.qtys[q2].num_copy_sugg != 0)
                       ? eff_m.qtys[q2].num_copy_sugg
                       : eff_m.qtys[q2].num_sugg * kFirstPseudoRegister;
    if (s1 != s2) {
      return s1 - s2;
    }
    return qty_pri(q2) - qty_pri(q1);
  };
  auto run_gcc_sort = [&](std::vector<int>* ord, const auto& cmp) {
    switch (nq) {
      case 3:
        if (cmp(0, 1) > 0) std::swap((*ord)[0], (*ord)[1]);
        if (cmp(1, 2) > 0) std::swap((*ord)[2], (*ord)[1]);
        [[fallthrough]];
      case 2:
        if (cmp(0, 1) > 0) std::swap((*ord)[0], (*ord)[1]);
        break;
      case 1:
      case 0:
        break;
      default:
        std::sort(ord->begin(), ord->end(), [&](int a, int b) {
          const int c = cmp(a, b);
          return (c != 0) ? (c < 0) : (a < b);
        });
        break;
    }
  };
  std::vector<int> sugg_ord(nq), pass2_ord(nq);
  for (int i = 0; i < nq; ++i) {
    sugg_ord[i] = i;
    pass2_ord[i] = i;
  }
  run_gcc_sort(&sugg_ord, qty_sugg_cmp);
  run_gcc_sort(&pass2_ord, [&](int q1, int q2) { return qty_pri(q2) - qty_pri(q1); });

  std::vector<int> combined;
  combined.reserve(nq);
  absl::btree_set<int> emitted;
  for (int q : sugg_ord) {
    if ((eff_m.qtys[q].num_sugg != 0 || eff_m.qtys[q].num_copy_sugg != 0) &&
        emitted.insert(q).second) {
      combined.push_back(q);
    }
  }
  for (int q : pass2_ord) {
    if (emitted.insert(q).second) {
      combined.push_back(q);
    }
  }
  return combined;
}

// `REG_LIBCALL`/`REG_NO_CONFLICT` (`local-alloc.c:1317-1352, 2282-2312`,
// `flow.c:1705-1739, 1916-1917`): returns true if `p` is the `(clobber p)
// (REG_LIBCALL)` destination or a same-`target_hr` `REG_NO_CONFLICT` input of
// a `REG_LIBCALL`/`REG_RETVAL` block in `blk`. Demoting such a pair to the
// same hard register turns `(clobber p)` into `(clobber hr)` before `(set
// (subreg hr ...) hr)`, causing `flow.c:mark_set_1`/`insn_dead_p` to kill the
// preceding definition of `hr` as dead code.
bool IsProtectedNoConflictLibcallPseudo(const std::vector<RtlPatternAndNotes>& blk, int p, int exp,
                                        const absl::btree_map<int, int>& target_hr_by_pseudo) {
  for (size_t i = 0; i < blk.size(); ++i) {
    if (blk[i].pattern.op == RtlOp::kClobber && blk[i].pattern.children.size() == 1 &&
        blk[i].pattern.children[0].IsPseudoReg() &&
        HasRegNoteKind(blk[i], RtlMachineMode::kRegLibcall)) {
      const int lc_dest = blk[i].pattern.children[0].RegNo();
      const auto d_it = target_hr_by_pseudo.find(lc_dest);
      for (size_t k = i + 1; k < blk.size(); ++k) {
        for (const RtlRegNote& rn : blk[k].reg_notes) {
          if (rn.kind == RtlMachineMode::kRegNoConflict && rn.datum.IsPseudoReg()) {
            if (lc_dest == p || (rn.datum.RegNo() == p && d_it != target_hr_by_pseudo.end() &&
                                 d_it->second == exp)) {
              return true;
            }
          }
        }
        // Also protect same-base-hard-reg inputs consumed inside a multi-word
        // `(clobber (reg:DI lc_dest)) (REG_LIBCALL)` subreg write sequence even
        // when `REG_NO_CONFLICT` was absent on `blk[k]` (`flow.c:2103-2114`).
        const RtlExpr& kp = blk[k].pattern;
        if (kp.IsSet() && kp.children.size() == 2 && kp.SetDest().op == RtlOp::kSubreg &&
            !kp.SetDest().children.empty() && kp.SetDest().children[0].IsPseudoReg() &&
            kp.SetDest().children[0].RegNo() == lc_dest && d_it != target_hr_by_pseudo.end()) {
          bool overlap_input = false;
          kp.SetSrc().Visit([&](const RtlExpr& n) {
            if (!n.IsPseudoReg()) return;
            const auto q_it = target_hr_by_pseudo.find(n.RegNo());
            if (q_it != target_hr_by_pseudo.end() &&
                (q_it->second == d_it->second || q_it->second == d_it->second + 1)) {
              if (lc_dest == p || (n.RegNo() == p && q_it->second == exp)) {
                overlap_input = true;
              }
            }
          });
          if (overlap_input) {
            return true;
          }
        }
        if (HasRegNoteKind(blk[k], RtlMachineMode::kRegRetval)) {
          break;
        }
      }
    }
  }
  return false;
}

// Mirrors `flow.c:2103-2114, 2599`: on a multi-word pseudo `p` (e.g. `DImode`
// under `!gp64`), `(clobber (reg:DI p)) (REG_LIBCALL)` followed by `(subreg:SI
// (reg:DI p) 0/1)` writes keeps `p` live without `REG_UNUSED`, whereas demoting
// `p` to a hard register flattens the subregs to independent full-word writes
// and causes `flow.c` to attach `(REG_UNUSED (reg:DI hr))` or delete earlier
// definitions of `hr`.
bool IsUnunusedMultiWordLibcallClobberPseudo(const std::vector<RtlPatternAndNotes>& blk, int p,
                                             bool gp64) {
  const int word_bytes = gp64 ? 8 : 4;
  for (const RtlPatternAndNotes& pn : blk) {
    if (pn.pattern.op == RtlOp::kClobber && pn.pattern.children.size() == 1 &&
        pn.pattern.children[0].IsPseudoReg() && pn.pattern.children[0].RegNo() == p &&
        MipsModeByteSize(pn.pattern.children[0].mode) > word_bytes &&
        HasRegNoteKind(pn, RtlMachineMode::kRegLibcall) &&
        !HasRegNoteKind(pn, RtlMachineMode::kRegUnused)) {
      return true;
    }
  }
  return false;
}

// Mirrors `sched.c:2770-2772, 3566-3611` + `local-alloc.c:1019-1022`: when a
// block-local pseudo's defining insn carries `REG_EQUIV` ahead of `REG_DEAD`,
// demoting it to a hard register prevents `InvertUpdateEquivRegs` from
// stripping `REG_EQUIV`, leaving `(REG_EQUIV ...)(REG_DEAD ...)` outside
// `Im(F_sched1)` and `Im(F_flow)`.
bool HasRegEquivBeforeRegDeadOnDef(const std::vector<RtlPatternAndNotes>& blk, int regno) {
  for (const RtlPatternAndNotes& pn : blk) {
    const RtlExpr* ss = SingleSet(pn);
    if (ss == nullptr || !ss->SetDest().IsPseudoReg() || ss->SetDest().RegNo() != regno) {
      continue;
    }
    bool saw_equiv = false;
    for (const RtlRegNote& n : pn.reg_notes) {
      if (n.kind == RtlMachineMode::kRegEquiv) {
        saw_equiv = true;
      } else if (n.kind == RtlMachineMode::kRegDead && saw_equiv) {
        return true;
      }
    }
  }
  return false;
}

// Evaluates block `b` against GCC 2.7.2 `local-alloc.c:block_alloc` using
// `local_alloc_model::BuildSingleBlockLocalAllocModel` +
// `SimulateLocalBlockAlloc(eff_m, nullptr)` (exact natural priority & `case 3:`
// literal `(0, 1)` order). Any quantity left unallocated (`-1`) by `local_alloc`
// is verified via `global_alloc_model` (`global.c:587-1193`).
LocalBlockEvalResult EvaluateLocalBlockWithModel(
    size_t b, const MipsTargetConfig& mips_cfg, PreReloadSimView* view,
    bool allow_global_fallthrough = true,
    const std::vector<RtlPatternAndNotes>* pre_parsed_blk = nullptr) {
  LocalBlockEvalResult res;
  const std::vector<RtlPatternAndNotes>* parsed_ptr =
      (pre_parsed_blk != nullptr)
          ? pre_parsed_blk
          : ((b < view->live_blocks.size() &&
              view->live_blocks[b].size() == view->sim_cfg.rpo_blocks[b].instructions.size())
                 ? &view->live_blocks[b]
                 : nullptr);
  const auto saved_reg_n_refs = view->sim_cfg.sideband.reg_n_refs;
  res.model = BuildSingleBlockLocalAllocModel(
      b, &view->sim_cfg, view->sim_cfg, mips_cfg, view->summary.live_at_any_block_start,
      view->summary.pseudo_summaries, view->summary.pseudo_modes,
      view->summary.float_pseudo_reg_classes, /*bump_caller_saves_refs=*/true,
      /*include_scratch_only_blocks=*/false, /*unclosed_qty_pseudos_out=*/nullptr, parsed_ptr);
  view->sim_cfg.sideband.reg_n_refs = saved_reg_n_refs;
  if (!res.model.has_value()) {
    return res;
  }

  LocalBlockAllocModel eff_m = *res.model;
  // Synthetic reload spill pseudo semantics (`local-alloc.c:470-478, 1773-1774`,
  // `reload1.c:1611-1890, 2309-2420`):
  // - Non-call-crossing single-member synthetic spill pseudos (`calls_crossed == 0`)
  //   were allocated a hard register in `local_alloc` and later evicted by
  //   `reload()`'s `spill_hard_reg`; leave them eligible in `local_alloc` so they
  //   faithfully occupy their pre-eviction registers in `regs_live_at`.
  // - Case S-A: quantity either starts with a non-spill pseudo combined via
  //   `combine_regs` into a single-block spilled local (whose merged quantity
  //   spilled with `qty_phys_reg == -1` and occupied zero ticks in `regs_live_at`)
  //   or is a call-crossing single-member spill -> force `kNoRegs`.
  // - Call-crossing Case S-B: `[p_spill, pd]` starting with a call-crossing
  //   spill pseudo -> leave `eff_m.qtys[q]` eligible to detect spurious
  //   callee-saved allocation, but restore genuine un-bumped `n_refs` so
  //   `bump_caller_saves_refs` never inflates a spilled pseudo into a phantom
  //   `CALLER_SAVE_PROFITABLE` allocation (`local-alloc.c:2206-2217`).
  for (int q = 0; q < static_cast<int>(eff_m.qtys.size()); ++q) {
    const LocalBlockQty& qty = eff_m.qtys[q];
    if (qty.member_regs.empty()) {
      continue;
    }
    bool contains_spill = false;
    for (int mp : qty.member_regs) {
      if (view->synthetic_spill_pseudos.contains(mp)) {
        contains_spill = true;
        break;
      }
    }
    if (!contains_spill) {
      continue;
    }
    if ((qty.member_regs.size() > 1 && !view->synthetic_spill_pseudos.contains(qty.first_reg)) ||
        (qty.calls_crossed > 0 && qty.member_regs.size() == 1)) {
      eff_m.qtys[q].min_class = MipsRegClass::kNoRegs;
      eff_m.qtys[q].alt_class = MipsRegClass::kNoRegs;
      res.forced_spill_qtys.insert(q);
    } else if (qty.calls_crossed > 0) {
      int unbumped_refs = 0;
      for (int mp : qty.member_regs) {
        if (const auto rit = saved_reg_n_refs.find(mp); rit != saved_reg_n_refs.end()) {
          unbumped_refs += rit->second;
        }
      }
      eff_m.qtys[q].n_refs = unbumped_refs;
    }
  }

  const std::vector<int> alloc_order = ComputeLocalAllocOrder(eff_m);
  auto score_sim = [&](const absl::btree_map<int, int>& sim_hr, std::vector<int>* mism_qtys_out,
                       absl::btree_set<int>* unalloc_out,
                       absl::btree_set<int>* mism_pseudos_out) -> int {
    unalloc_out->clear();
    mism_pseudos_out->clear();
    for (int q : alloc_order) {
      if (eff_m.qtys[q].first_reg < 0) {
        continue;
      }
      for (int p : eff_m.qtys[q].member_regs) {
        if (!view->synthetic_spill_pseudos.contains(p) && sim_hr.at(p) < 0 &&
            eff_m.target_hr_by_pseudo.at(p) >= 0) {
          unalloc_out->insert(p);
        }
      }
    }
    const SimResult* gsim_ptr = nullptr;
    if (!unalloc_out->empty() && allow_global_fallthrough) {
      gsim_ptr = &EnsureGlobalModelSimulated(mips_cfg, view, *unalloc_out);
    }
    int total = 0;
    mism_qtys_out->clear();
    for (int q : alloc_order) {
      if (eff_m.qtys[q].first_reg < 0) {
        continue;
      }
      const bool is_forced_spill = res.forced_spill_qtys.contains(q);
      if (is_forced_spill && gsim_ptr == nullptr) {
        continue;
      }
      bool q_mismatched = false;
      for (int p : eff_m.qtys[q].member_regs) {
        const int exp = eff_m.target_hr_by_pseudo.at(p);
        const int got = sim_hr.at(p);
        if (got == exp) {
          continue;
        }
        if (view->synthetic_spill_pseudos.contains(p)) {
          // Case S-B: call-crossing `p_spill` got allocated (`got >= 0`) instead of spilling.
          if (!is_forced_spill && got >= 0 && eff_m.qtys[q].calls_crossed > 0) {
            q_mismatched = true;
            mism_pseudos_out->insert(p);
            ++total;
          }
          continue;
        }
        if (!view->raw_note_deaths.empty()) {
          const auto rdit = view->raw_note_deaths.find(p);
          if (rdit == view->raw_note_deaths.end() || rdit->second != 1) {
            continue;
          }
        }
        if (got < 0 && exp >= 0 && gsim_ptr != nullptr &&
            p < static_cast<int>(gsim_ptr->reg_renumber.size()) &&
            gsim_ptr->reg_renumber[p] == exp) {
          continue;
        }
        if (b < view->live_blocks.size() &&
            IsProtectedNoConflictLibcallPseudo(view->live_blocks[b], p, exp,
                                               eff_m.target_hr_by_pseudo)) {
          continue;
        }
        q_mismatched = true;
        mism_pseudos_out->insert(p);
        ++total;
      }
      if (q_mismatched) {
        mism_qtys_out->push_back(q);
      }
    }
    return total;
  };

  view->local_alloc_scratch.ResetModelCache();
  SimulateLocalBlockAlloc(eff_m, /*custom_pass2_order=*/nullptr, &res.sim_hr,
                          /*sim_scratch_hr_out=*/nullptr, &view->local_alloc_scratch);
  res.total_mismatches =
      score_sim(res.sim_hr, &res.mismatched_qtys, &res.unalloc_locals, &res.mismatched_pseudos);
  if (res.total_mismatches == 0) {
    return res;
  }

  // Test Pass 1 settled-first + ascending `target_hr` priority tie-breaking in
  // `SimulateLocalBlockAlloc`: preserves strict Pass 1 `qty_sugg_compare`
  // (`s1 != s2`, `local-alloc.c:1633-1659`) and `case 3:` literal `(0, 1)`
  // steals (`local-alloc.c:1440-1513`), while prioritizing quantities whose
  // `target_hr` matches their Pass 1 suggestion ahead of equal-sugg quantities
  // that must fall through to Pass 2 (matching `InvertGlobalAlloc`'s
  // `qty_pass1_settled` priority ordering). Call-crossing caller-save targets
  // (`local-alloc.c:2206-2217`) sort after callee-saved targets because
  // `find_free_reg` only falls back to `accept_call_clobbered` once
  // callee-saved registers are full.
  const int nq = static_cast<int>(eff_m.qtys.size());
  std::vector<int> pass2_target_order(nq);
  for (int q = 0; q < nq; ++q) {
    pass2_target_order[q] = q;
  }
  auto qty_target_hr = [&](int q) -> int {
    for (int p : eff_m.qtys[q].member_regs) {
      if (!view->synthetic_spill_pseudos.contains(p)) {
        const int hr = eff_m.target_hr_by_pseudo.at(p);
        if (hr >= 0) {
          return hr;
        }
      }
    }
    if (eff_m.qtys[q].calls_crossed == 0) {
      for (int p : eff_m.qtys[q].member_regs) {
        if (const auto sit = res.sim_hr.find(p); sit != res.sim_hr.end() && sit->second >= 0) {
          return sit->second;
        }
      }
    }
    return 1000;
  };
  auto qty_sort_key = [&](int q) -> std::tuple<int, int, int, int> {
    const int hr = qty_target_hr(q);
    const bool has_sugg = (eff_m.qtys[q].num_copy_sugg != 0 || eff_m.qtys[q].num_sugg != 0);
    // `local-alloc.c:1469-1477, 2205-2215` runs Pass 1 (`just_try_suggested = 1`)
    // with `accept_call_clobbered = 0`, so a call-crossing quantity targeting a
    // call-clobbered register can never settle in Pass 1.
    const bool is_caller_save_target =
        (eff_m.qtys[q].calls_crossed > 0 && hr >= 0 && hr < 64 && eff_m.call_used_regs.TestBit(hr));
    const bool pass1_settled =
        !is_caller_save_target && has_sugg && hr >= 0 && hr < 64 &&
        ((eff_m.qtys[q].num_copy_sugg != 0) ? eff_m.qtys[q].phys_copy_sugg.TestBit(hr)
                                            : eff_m.qtys[q].phys_sugg.TestBit(hr));
    return {pass1_settled ? 0 : 1, is_caller_save_target ? 1 : 0, hr, q};
  };
  std::sort(pass2_target_order.begin(), pass2_target_order.end(),
            [&](int a, int b_q) { return qty_sort_key(a) < qty_sort_key(b_q); });

  absl::btree_map<int, int> alt_sim;
  std::vector<int> alt_mism_qtys;
  absl::btree_set<int> alt_unalloc;
  absl::btree_set<int> alt_mism_pseudos;
  SimulateLocalBlockAlloc(eff_m, &pass2_target_order, &alt_sim, /*sim_scratch_hr_out=*/nullptr,
                          &view->local_alloc_scratch);
  const int alt_mism = score_sim(alt_sim, &alt_mism_qtys, &alt_unalloc, &alt_mism_pseudos);
  if (alt_mism < res.total_mismatches) {
    res.total_mismatches = alt_mism;
    res.sim_hr = std::move(alt_sim);
    res.mismatched_qtys = std::move(alt_mism_qtys);
    res.unalloc_locals = std::move(alt_unalloc);
    res.mismatched_pseudos = std::move(alt_mism_pseudos);
  }
  return res;
}

// Fast single-block trial evaluation of demoting strictly block-`b`-local
// pseudo `cand_p` to `cand_hr` without rebuilding liveness for other blocks.
LocalBlockEvalResult TrialEvaluateSingleBlockDemotion(size_t b, int cand_p, int cand_hr, bool gp64,
                                                      const MipsTargetConfig& mips_cfg,
                                                      PreReloadSimView* view) {
  // Pre-build `cached_parsed_global_cfg` on the clean CFG once before mutating
  // `live_blocks[b]` so single-block incremental tape updates are reused across
  // all demotion trials instead of re-parsing/recompiling on every trial.
  if (!view->cached_parsed_global_cfg.has_value()) {
    (void)EnsureParsedGlobalCfg(mips_cfg, view);
  }
  std::vector<RtlPatternAndNotes>& live_blk = view->live_blocks[b];
  std::vector<std::pair<size_t, RtlPatternAndNotes>> saved_live;
  for (size_t i = 0; i < live_blk.size(); ++i) {
    RtlPatternAndNotes& pn = live_blk[i];
    bool touches = pn.pattern.ContainsReg(cand_p);
    if (!touches) {
      for (const RtlRegNote& n : pn.reg_notes) {
        if (n.datum.ContainsReg(cand_p)) {
          touches = true;
          break;
        }
      }
    }
    if (!touches) {
      for (const RtlExpr& fu : pn.call_fusage) {
        if (fu.ContainsReg(cand_p)) {
          touches = true;
          break;
        }
      }
    }
    if (!touches) {
      continue;
    }
    RtlPatternAndNotes orig = pn;
    bool changed = false;
    pn.RewriteRegs([&](RtlExpr& r) {
      if (r.IsPseudoReg() && r.RegNo() == cand_p) {
        r.SetRegNo(cand_hr);
        if (cand_hr == kFramePointerRegno) {
          r.str_val = "$fp";
        }
        changed = true;
      }
    });
    if (changed) {
      CleanInvalidOrDuplicateRegDeadNotesOnInsn(&pn, gp64);
      saved_live.emplace_back(i, std::move(orig));
    }
  }

  std::vector<std::pair<size_t, RtlPatternAndNotes>> saved_pcfg_live;
  std::vector<std::pair<size_t, RtlPatternAndNotes>> saved_pcfg_out;
  HardRegSet saved_regs_ever_live;
  HardRegSet saved_block_regs_ever_live;
  std::vector<std::vector<int>> saved_non_move_groups;
  std::vector<std::vector<int>> saved_block_non_move_groups;
  std::vector<std::vector<uint8_t>> saved_non_move_const_masks;
  std::vector<std::vector<uint8_t>> saved_block_non_move_const_masks;
  absl::btree_map<int, int64_t> saved_const_int_equivs;
  absl::btree_map<int, int64_t> saved_block_const_int_equivs;
  bool saved_tape_valid = false;
  bool saved_calls_alloca = false;
  bool saved_block_tape_moved = false;
  CompiledGlobalAllocTape::BlockTape saved_block_tape;
  const bool patched_pcfg = view->cached_parsed_global_cfg.has_value() &&
                            b < view->cached_parsed_global_cfg->blocks.size();
  if (patched_pcfg) {
    ParsedGlobalAllocCfg& pcfg = *view->cached_parsed_global_cfg;
    ParsedGlobalAllocCfg::BlockInsns& pblk = pcfg.blocks[b];
    saved_regs_ever_live = pcfg.regs_ever_live;
    saved_block_regs_ever_live = pblk.block_regs_ever_live;
    saved_non_move_groups = pcfg.non_move_read_pseudo_groups;
    saved_block_non_move_groups = pblk.block_non_move_read_pseudo_groups;
    saved_non_move_const_masks = pcfg.non_move_read_pseudo_const_masks;
    saved_block_non_move_const_masks = pblk.block_non_move_read_pseudo_const_masks;
    saved_const_int_equivs = pcfg.const_int_equiv_values;
    saved_block_const_int_equivs = pblk.block_const_int_equiv_values;
    saved_tape_valid = pcfg.compiled_tape.valid;
    saved_calls_alloca = pcfg.compiled_tape.calls_alloca;
    if (saved_tape_valid && b < pcfg.compiled_tape.blocks.size()) {
      saved_block_tape = std::move(pcfg.compiled_tape.blocks[b]);
      saved_block_tape_moved = true;
    }
    for (const auto& [idx, _] : saved_live) {
      if (idx < pblk.live_insns.size()) {
        saved_pcfg_live.emplace_back(idx, std::move(pblk.live_insns[idx]));
        pblk.live_insns[idx] = live_blk[idx];
      }
      if (idx < pblk.out_insns.size()) {
        saved_pcfg_out.emplace_back(idx, std::move(pblk.out_insns[idx]));
        pblk.out_insns[idx] = live_blk[idx];
      }
    }
    RecomputeParsedGlobalAllocCfgBlock(b, mips_cfg, view->summary.scratch_hard_regs, &pcfg);
  }

  const auto saved_ren_it = view->sim_cfg.sideband.reg_renumber.find(cand_p);
  const std::optional<int> saved_ren = (saved_ren_it != view->sim_cfg.sideband.reg_renumber.end())
                                           ? std::optional<int>(saved_ren_it->second)
                                           : std::nullopt;
  const auto saved_sum_it = view->summary.pseudo_summaries.find(cand_p);
  const std::optional<PseudoLivenessSummary> saved_sum =
      (saved_sum_it != view->summary.pseudo_summaries.end())
          ? std::optional<PseudoLivenessSummary>(saved_sum_it->second)
          : std::nullopt;
  absl::btree_set<int> saved_unalloc = std::move(view->cached_global_unalloc_locals);
  std::optional<GlobalAllocModel> saved_gmodel = std::move(view->cached_global_model);
  std::optional<SimResult> saved_gsim = std::move(view->cached_global_sim);
  view->cached_global_unalloc_locals.clear();
  view->cached_global_model.reset();
  view->cached_global_sim.reset();

  view->sim_cfg.sideband.reg_renumber.erase(cand_p);
  view->summary.pseudo_summaries.erase(cand_p);

  const LocalBlockEvalResult res =
      EvaluateLocalBlockWithModel(b, mips_cfg, view, /*allow_global_fallthrough=*/true, &live_blk);

  if (patched_pcfg) {
    ParsedGlobalAllocCfg& pcfg = *view->cached_parsed_global_cfg;
    ParsedGlobalAllocCfg::BlockInsns& pblk = pcfg.blocks[b];
    for (auto& [idx, orig_pn] : saved_pcfg_live) {
      pblk.live_insns[idx] = std::move(orig_pn);
    }
    for (auto& [idx, orig_pn] : saved_pcfg_out) {
      pblk.out_insns[idx] = std::move(orig_pn);
    }
    pblk.block_regs_ever_live = saved_block_regs_ever_live;
    pblk.block_non_move_read_pseudo_groups = std::move(saved_block_non_move_groups);
    pblk.block_non_move_read_pseudo_const_masks = std::move(saved_block_non_move_const_masks);
    pblk.block_const_int_equiv_values = std::move(saved_block_const_int_equivs);
    pcfg.regs_ever_live = saved_regs_ever_live;
    pcfg.non_move_read_pseudo_groups = std::move(saved_non_move_groups);
    pcfg.non_move_read_pseudo_const_masks = std::move(saved_non_move_const_masks);
    pcfg.const_int_equiv_values = std::move(saved_const_int_equivs);
    pcfg.compiled_tape.valid = saved_tape_valid;
    pcfg.compiled_tape.calls_alloca = saved_calls_alloca;
    if (saved_block_tape_moved && b < pcfg.compiled_tape.blocks.size()) {
      pcfg.compiled_tape.blocks[b] = std::move(saved_block_tape);
    }
  } else {
    // If `EvaluateLocalBlockWithModel` lazily constructed `cached_parsed_global_cfg`
    // while `live_blk` was patched, drop it so future calls build from the restored block.
    view->cached_parsed_global_cfg.reset();
  }
  for (auto& [idx, orig_pn] : saved_live) {
    live_blk[idx] = std::move(orig_pn);
  }
  if (saved_ren.has_value()) {
    view->sim_cfg.sideband.reg_renumber[cand_p] = *saved_ren;
  }
  if (saved_sum.has_value()) {
    view->summary.pseudo_summaries[cand_p] = *saved_sum;
  }
  view->cached_global_unalloc_locals = std::move(saved_unalloc);
  view->cached_global_model = std::move(saved_gmodel);
  view->cached_global_sim = std::move(saved_gsim);
  return res;
}

// Mirrors `global.c:614-824, 962-1044, 1535-1619` (`global_conflicts` /
// `expand_preferences` / `find_reg` / `set_preference`): demoting a
// single-block local pseudo in block `b` to raw hard register `dhr` on an
// instruction that feeds a global allocno `g` (`target_hr[g] == dhr`)
// pre-seeds `hard_reg_preferences[g] |= {dhr}` during `global_conflicts`
// across all blocks BEFORE the single-pass `expand_preferences` scan.
// If any other block `b_other != b` feeds `g` from a single-block local pseudo
// `p_other` (`target_hr[p_other] = h_other < dhr`, same register class), verify
// via `global.c:796-802` (`REG_DEAD` edge + non-conflict) and
// `BuildGlobalAllocModel` with `unalloc_locals | {p_other}` whether keeping
// `p_other` local poisons `g` with `h_other < dhr` while handing `p_other` to
// `global_alloc` lets `expand_preferences` propagate `{dhr}` onto `p_other`
// with `dhr` usable across its full multi-word span (free in
// `hard_reg_conflicts`, legal for `p_other`'s mode, and respecting
// `CallUsedRegSet(mips_cfg)`), creating an unsolvable catch-22.
bool DemotionCreatesCrossBlockLocalPrefCatch22(size_t b, const absl::btree_map<int, int>& demotes,
                                               const MipsTargetConfig& mips_cfg,
                                               const absl::btree_set<int>& unalloc_locals,
                                               PreReloadSimView* view) {
  absl::btree_map<int, int> same_hr_globals;
  for (const RtlPatternAndNotes& pn : view->live_blocks[b]) {
    VisitSetPreferenceEdges(pn.pattern, [&](int p1, int p2) {
      auto check_dir = [&](int cand, int other) {
        const auto dit = demotes.find(cand);
        if (dit == demotes.end() || demotes.contains(other)) {
          return;
        }
        const auto rit = view->sim_cfg.sideband.reg_renumber.find(other);
        if (rit == view->sim_cfg.sideband.reg_renumber.end() || rit->second != dit->second) {
          return;
        }
        const auto sit = view->summary.pseudo_summaries.find(other);
        const bool is_global = unalloc_locals.contains(other) ||
                               view->summary.live_at_any_block_start.contains(other) ||
                               sit == view->summary.pseudo_summaries.end() ||
                               sit->second.blocks_referenced.size() > 1 ||
                               sit->second.note_deaths != 1;
        if (is_global) {
          same_hr_globals[other] = dit->second;
        }
      };
      check_dir(p1, p2);
      check_dir(p2, p1);
    });
  }
  if (same_hr_globals.empty()) {
    return false;
  }

  const SimResult& base_sim = EnsureGlobalModelSimulated(mips_cfg, view, unalloc_locals);
  const GlobalAllocModel& base_gm = *view->cached_global_model;
  if (base_gm.max_allocno == 0) {
    return false;
  }

  // Mirrors `global.c:790-798` (`expand_preferences`): an insn transfers
  // preferences between two allocnos only when it is a `single_set` whose
  // `SET_DEST` is a bare `REG` and the other pseudo dies via `REG_DEAD`.
  auto block_has_expand_pref_edge = [&](size_t b_idx, int r1, int r2) -> bool {
    for (const RtlPatternAndNotes& insn : view->live_blocks[b_idx]) {
      const RtlExpr* sset = SingleSet(insn);
      if (sset == nullptr || sset->children.size() < 2 || !sset->children[0].IsPseudoReg()) {
        continue;
      }
      const int dst = sset->children[0].RegNo();
      if (dst != r1 && dst != r2) {
        continue;
      }
      const int want_dead = (dst == r1) ? r2 : r1;
      for (const RtlRegNote& note : insn.reg_notes) {
        if (note.kind == RtlMachineMode::kRegDead && note.datum.IsPseudoReg() &&
            note.datum.RegNo() == want_dead) {
          return true;
        }
      }
    }
    return false;
  };

  const ParsedGlobalAllocCfg& parsed_cfg = EnsureParsedGlobalCfg(mips_cfg, view);
  const HardRegSet call_used = CallUsedRegSet(mips_cfg);
  absl::btree_set<std::pair<int, int>> checked_pairs;

  for (size_t b_other = 0; b_other < view->live_blocks.size(); ++b_other) {
    if (b_other == b) {
      continue;
    }
    for (const RtlPatternAndNotes& pn : view->live_blocks[b_other]) {
      bool catch22 = false;
      VisitSetPreferenceEdges(pn.pattern, [&](int p1, int p2) {
        if (catch22) {
          return;
        }
        auto check_other = [&](int g, int p_other) {
          if (catch22) {
            return;
          }
          const auto git = same_hr_globals.find(g);
          if (git == same_hr_globals.end() || unalloc_locals.contains(p_other) ||
              demotes.contains(p_other) ||
              view->summary.live_at_any_block_start.contains(p_other)) {
            return;
          }
          const int dhr = git->second;
          const auto prit = view->sim_cfg.sideband.reg_renumber.find(p_other);
          if (prit == view->sim_cfg.sideband.reg_renumber.end() || prit->second < 0 ||
              prit->second >= dhr || RegNoRegClass(prit->second) != RegNoRegClass(dhr)) {
            return;
          }
          const int h_other = prit->second;
          // Necessary condition (`global.c:962-1044`): keeping `p_other` local
          // only creates a catch-22 if `g` does not conflict with `h_other` and
          // fails to obtain `dhr` in the base global model.
          const int a_g_base =
              (g < static_cast<int>(base_gm.reg_allocno.size())) ? base_gm.reg_allocno[g] : -1;
          if (a_g_base < 0 || base_gm.base_hard_reg_conflicts[a_g_base].TestBit(h_other) ||
              base_sim.allocno_hr[a_g_base] == dhr) {
            return;
          }
          const auto psit = view->summary.pseudo_summaries.find(p_other);
          if (psit == view->summary.pseudo_summaries.end() ||
              psit->second.blocks_referenced.size() != 1 ||
              *psit->second.blocks_referenced.begin() != b_other || psit->second.note_deaths != 1) {
            return;
          }
          if (!checked_pairs.insert({p_other, g}).second) {
            return;
          }
          if (!block_has_expand_pref_edge(b_other, g, p_other)) {
            return;
          }
          // Model handing `p_other` to `global_alloc` (`unalloc_locals |
          // {p_other}`) while `demotes` remain pinned to their demoted hard
          // registers (`global.c:614-824, 1535-1619`): verify non-conflict
          // (`global.c:799-802`), `expand_preferences` propagation of `{dhr}`
          // onto `p_other`, and full multi-word usability of `dhr` for
          // `p_other` (conflicts, fixed/eliminable, class membership,
          // `HardRegnoModeOk`, and `CallUsedRegSet(mips_cfg)`).
          absl::btree_set<int> trial_unalloc = unalloc_locals;
          for (const auto& [cand_p, _] : demotes) {
            trial_unalloc.erase(cand_p);
          }
          trial_unalloc.insert(p_other);
          RtlControlFlowGraph pre_global = BuildPreGlobalSidebandOnlyCfg(
              view->sim_cfg, view->summary, view->synthetic_spill_pseudos, trial_unalloc);
          for (const auto& [cand_p, cand_hr] : demotes) {
            pre_global.sideband.reg_renumber[cand_p] = cand_hr;
          }
          const GlobalAllocModel trial_gm = BuildGlobalAllocModel(
              pre_global, view->sim_cfg, view->sim_cfg, mips_cfg, view->summary.pseudo_summaries,
              view->summary.pseudo_modes, view->summary.float_pseudo_reg_classes,
              view->summary.scratch_hard_regs, &parsed_cfg);
          if (g >= static_cast<int>(trial_gm.reg_allocno.size()) ||
              p_other >= static_cast<int>(trial_gm.reg_allocno.size())) {
            return;
          }
          const int a_g = trial_gm.reg_allocno[g];
          const int a_other = trial_gm.reg_allocno[p_other];
          if (a_g < 0 || a_other < 0 || trial_gm.ConflictP(a_g, a_other) ||
              trial_gm.ConflictP(a_other, a_g)) {
            return;
          }
          if (!trial_gm.base_hard_reg_preferences[a_other].TestBit(dhr)) {
            return;
          }
          const RegModeInfo& p_mode = trial_gm.pseudo_modes[p_other];
          const int nregs = HardRegnoNregs(dhr, p_mode, mips_cfg);
          if (!HardRegnoModeOk(dhr, p_mode, mips_cfg) || dhr + nregs > kFirstPseudoRegister) {
            return;
          }
          HardRegSet used = trial_gm.base_hard_reg_conflicts[a_other];
          used.Ior(trial_gm.fixed_regs);
          used.Ior(trial_gm.no_global_alloc_regs);
          if (trial_gm.allocno_calls_crossed[a_other] > 0) {
            used.Ior(call_used);
          }
          const HardRegSet pref_cls_regs = RegClassContents(trial_gm.pref_class[a_other]);
          const HardRegSet eff_cls_regs = pref_cls_regs.TestBit(dhr)
                                              ? pref_cls_regs
                                              : RegClassContents(trial_gm.alt_class[a_other]);
          used.IorCompl(eff_cls_regs);
          for (int r = dhr; r < dhr + nregs; ++r) {
            if (used.TestBit(r)) {
              return;
            }
          }
          catch22 = true;
        };
        check_other(p1, p2);
        check_other(p2, p1);
      });
      if (catch22) {
        return true;
      }
    }
  }
  return false;
}

// Mirrors `global.c:781-824, 1535-1619` (`expand_preferences` / `set_preference`):
// returns true if jointly demoting `demotes` (`pseudo -> hard_reg`) in block
// `b` does not inject a destructive hard-register preference onto any remaining
// global or fallthrough allocno (directly or transitively through a spilled
// allocno via `expand_preferences`). When `poisoned_globals_out` is non-null,
// populates it with every allocno that received an unsafe preference bit.
bool DemotionsPreserveGlobalPreferences(size_t b, const absl::btree_map<int, int>& demotes,
                                        bool gp64, const MipsTargetConfig& mips_cfg,
                                        const absl::btree_set<int>& unalloc_locals,
                                        PreReloadSimView* view,
                                        absl::btree_set<int>* poisoned_globals_out = nullptr) {
  if (poisoned_globals_out != nullptr) {
    poisoned_globals_out->clear();
  }
  if (demotes.empty()) {
    return true;
  }
  if (poisoned_globals_out == nullptr &&
      DemotionCreatesCrossBlockLocalPrefCatch22(b, demotes, mips_cfg, unalloc_locals, view)) {
    return false;
  }
  absl::btree_map<int, absl::btree_set<int>> touched_global_hrs;
  for (const RtlPatternAndNotes& pn : view->live_blocks[b]) {
    absl::btree_set<int> demoted_hrs_in_insn;
    pn.pattern.Visit([&](const RtlExpr& n) {
      if (n.IsPseudoReg()) {
        if (const auto dit = demotes.find(n.RegNo()); dit != demotes.end()) {
          demoted_hrs_in_insn.insert(dit->second);
        }
      }
    });
    if (demoted_hrs_in_insn.empty()) {
      continue;
    }
    pn.pattern.Visit([&](const RtlExpr& n) {
      if (!n.IsPseudoReg() || demotes.contains(n.RegNo())) {
        return;
      }
      const int g = n.RegNo();
      const bool is_spill = view->synthetic_spill_pseudos.contains(g);
      const auto rit = view->sim_cfg.sideband.reg_renumber.find(g);
      if (!is_spill && (rit == view->sim_cfg.sideband.reg_renumber.end() || rit->second < 0)) {
        return;
      }
      const auto sit = view->summary.pseudo_summaries.find(g);
      const bool is_global = is_spill || unalloc_locals.contains(g) ||
                             view->summary.live_at_any_block_start.contains(g) ||
                             sit == view->summary.pseudo_summaries.end() ||
                             sit->second.blocks_referenced.size() > 1 ||
                             sit->second.note_deaths != 1;
      if (!is_global) {
        return;
      }
      // Mirrors `global.c:781-824` (`expand_preferences`): even when
      // `rit->second == dhr`, injecting `hard_reg_preferences[g] |= {dhr}` can
      // propagate transitively onto a connected allocno `g'` whose target hard
      // register differs from `dhr`. Always inspect `g`.
      for (int dhr : demoted_hrs_in_insn) {
        touched_global_hrs[g].insert(dhr);
      }
    });
  }
  bool has_callee_saved_demote = false;
  for (const auto& [_, dhr] : demotes) {
    if (!IsCallUsedHardReg(dhr)) {
      has_callee_saved_demote = true;
      break;
    }
  }
  if (touched_global_hrs.empty() && !has_callee_saved_demote) {
    return true;
  }

  const SimResult& base_sim = EnsureGlobalModelSimulated(mips_cfg, view, unalloc_locals);
  const GlobalAllocModel& base_gm = *view->cached_global_model;
  if (base_gm.max_allocno == 0) {
    return true;
  }
  bool any_exposed_global = has_callee_saved_demote;
  for (const auto& [g, dhrs] : touched_global_hrs) {
    if (any_exposed_global) {
      break;
    }
    if (g < static_cast<int>(base_gm.reg_allocno.size()) && base_gm.reg_allocno[g] >= 0) {
      const int a = base_gm.reg_allocno[g];
      if (view->synthetic_spill_pseudos.contains(g)) {
        any_exposed_global = true;
        break;
      }
      for (int dhr : dhrs) {
        if (!base_gm.base_hard_reg_conflicts[a].TestBit(dhr)) {
          any_exposed_global = true;
          break;
        }
      }
      if (any_exposed_global) {
        break;
      }
    }
  }
  if (!any_exposed_global) {
    return true;
  }

  absl::btree_set<int> unalloc_with_cands = unalloc_locals;
  for (const auto& [p, _] : demotes) {
    unalloc_with_cands.insert(p);
  }
  const ParsedGlobalAllocCfg& base_parsed_cfg = EnsureParsedGlobalCfg(mips_cfg, view);
  const RtlControlFlowGraph pre_global_unalloc = BuildPreGlobalSidebandOnlyCfg(
      view->sim_cfg, view->summary, view->synthetic_spill_pseudos, unalloc_with_cands);
  const GlobalAllocModel unalloc_gm = BuildGlobalAllocModel(
      pre_global_unalloc, view->sim_cfg, view->sim_cfg, mips_cfg, view->summary.pseudo_summaries,
      view->summary.pseudo_modes, view->summary.float_pseudo_reg_classes,
      view->summary.scratch_hard_regs, &base_parsed_cfg);
  const SimResult unalloc_sim = SimulateGlobalAlloc(unalloc_gm, SortAllocnoOrder(unalloc_gm),
                                                    /*simulate_reload_spills=*/true);
  const int ref_mismatches = std::min(base_sim.primary_mismatches, unalloc_sim.primary_mismatches);
  if (has_callee_saved_demote &&
      (base_sim.secondary_mismatches > 0 || unalloc_sim.secondary_mismatches > 0)) {
    return false;
  }

  std::vector<RtlPatternAndNotes>& live_blk = view->live_blocks[b];
  std::vector<std::pair<size_t, RtlPatternAndNotes>> saved_live;
  for (size_t i = 0; i < live_blk.size(); ++i) {
    bool touches_any = false;
    live_blk[i].pattern.Visit([&](const RtlExpr& n) {
      if (!touches_any && n.IsPseudoReg() && demotes.contains(n.RegNo())) {
        touches_any = true;
      }
    });
    if (!touches_any) {
      for (const RtlRegNote& n : live_blk[i].reg_notes) {
        n.datum.Visit([&](const RtlExpr& e) {
          if (!touches_any && e.IsPseudoReg() && demotes.contains(e.RegNo())) {
            touches_any = true;
          }
        });
        if (touches_any) {
          break;
        }
      }
    }
    if (!touches_any) {
      continue;
    }
    RtlPatternAndNotes orig = live_blk[i];
    bool changed = false;
    live_blk[i].RewriteRegs([&](RtlExpr& r) {
      if (r.IsPseudoReg()) {
        if (const auto dit = demotes.find(r.RegNo()); dit != demotes.end()) {
          r.SetRegNo(dit->second);
          if (dit->second == kFramePointerRegno) {
            r.str_val = "$fp";
          }
          changed = true;
        }
      }
    });
    if (changed) {
      CleanInvalidOrDuplicateRegDeadNotesOnInsn(&live_blk[i], gp64);
      saved_live.emplace_back(i, std::move(orig));
    }
  }

  ParsedGlobalAllocCfg& pcfg = *view->cached_parsed_global_cfg;
  const HardRegSet saved_regs_ever_live = pcfg.regs_ever_live;
  HardRegSet saved_block_regs_ever_live;
  std::vector<std::vector<int>> saved_non_move_groups = pcfg.non_move_read_pseudo_groups;
  std::vector<std::vector<int>> saved_block_non_move_groups;
  std::vector<std::vector<uint8_t>> saved_non_move_const_masks =
      pcfg.non_move_read_pseudo_const_masks;
  std::vector<std::vector<uint8_t>> saved_block_non_move_const_masks;
  absl::btree_map<int, int64_t> saved_const_int_equivs = pcfg.const_int_equiv_values;
  absl::btree_map<int, int64_t> saved_block_const_int_equivs;
  const bool saved_tape_valid = pcfg.compiled_tape.valid;
  const bool saved_calls_alloca = pcfg.compiled_tape.calls_alloca;
  bool saved_block_tape_moved = false;
  CompiledGlobalAllocTape::BlockTape saved_block_tape;
  std::vector<std::pair<size_t, RtlPatternAndNotes>> saved_pcfg_live;
  std::vector<std::pair<size_t, RtlPatternAndNotes>> saved_pcfg_out;
  bool can_reuse_summary = true;
  for (const auto& [p, dhr] : demotes) {
    if (dhr >= kFirstFprRegnum || view->summary.float_pseudo_reg_classes.contains(p)) {
      can_reuse_summary = false;
      break;
    }
  }
  if (b < pcfg.blocks.size()) {
    ParsedGlobalAllocCfg::BlockInsns& pblk = pcfg.blocks[b];
    saved_block_regs_ever_live = pblk.block_regs_ever_live;
    saved_block_non_move_groups = pblk.block_non_move_read_pseudo_groups;
    saved_block_non_move_const_masks = pblk.block_non_move_read_pseudo_const_masks;
    saved_block_const_int_equivs = pblk.block_const_int_equiv_values;
    if (saved_tape_valid && b < pcfg.compiled_tape.blocks.size()) {
      saved_block_tape = std::move(pcfg.compiled_tape.blocks[b]);
      saved_block_tape_moved = true;
    }
    for (const auto& [idx, _] : saved_live) {
      if (can_reuse_summary) {
        live_blk[idx].pattern.Visit([&](const RtlExpr& e) {
          if (!can_reuse_summary) return;
          if (e.op == RtlOp::kClobber || e.op == RtlOp::kMult || e.op == RtlOp::kDiv ||
              e.op == RtlOp::kUdiv || e.op == RtlOp::kMod || e.op == RtlOp::kUmod ||
              (e.op == RtlOp::kSubreg && IsFloatOrComplexFloatMode({e.mode, e.raw_mode})) ||
              (e.IsPseudoReg() && (IsFloatOrComplexFloatMode({e.mode, e.raw_mode}) ||
                                   view->summary.float_pseudo_reg_classes.contains(e.RegNo())))) {
            can_reuse_summary = false;
          }
        });
      }
      if (idx < pblk.live_insns.size()) {
        saved_pcfg_live.emplace_back(idx, std::move(pblk.live_insns[idx]));
        pblk.live_insns[idx] = live_blk[idx];
      }
      if (idx < pblk.out_insns.size()) {
        saved_pcfg_out.emplace_back(idx, std::move(pblk.out_insns[idx]));
        pblk.out_insns[idx] = live_blk[idx];
      }
    }
  }
  std::vector<std::pair<int, int>> saved_ren;
  absl::btree_set<int> trial_unalloc = unalloc_locals;
  for (const auto& [p, _] : demotes) {
    if (const auto rit = view->sim_cfg.sideband.reg_renumber.find(p);
        rit != view->sim_cfg.sideband.reg_renumber.end()) {
      saved_ren.emplace_back(p, rit->second);
      view->sim_cfg.sideband.reg_renumber.erase(rit);
    }
    trial_unalloc.erase(p);
  }

  std::optional<MipsCfgRegAllocSummary> full_trial_sum;
  absl::btree_map<int, PseudoLivenessSummary> fast_pseudo_summaries;
  const absl::btree_map<int, PseudoLivenessSummary>* trial_pseudo_summaries = nullptr;
  const absl::btree_map<int, RegModeInfo>* trial_pseudo_modes = nullptr;
  const absl::btree_map<int, PseudoRegClassChoice>* trial_float_classes = nullptr;
  const HardRegSet* trial_scratch_hrs = nullptr;
  const MipsCfgRegAllocSummary* pre_global_sum_ptr = nullptr;
  MipsCfgRegAllocSummary fast_summary_shell;
  if (can_reuse_summary) {
    fast_pseudo_summaries = view->summary.pseudo_summaries;
    for (const auto& [p, _] : demotes) {
      fast_pseudo_summaries.erase(p);
    }
    fast_summary_shell.live_at_any_block_start = view->summary.live_at_any_block_start;
    fast_summary_shell.pseudo_summaries = fast_pseudo_summaries;
    fast_summary_shell.all_di_mult_pseudos = view->summary.all_di_mult_pseudos;
    trial_pseudo_summaries = &fast_summary_shell.pseudo_summaries;
    trial_pseudo_modes = &view->summary.pseudo_modes;
    trial_float_classes = &view->summary.float_pseudo_reg_classes;
    trial_scratch_hrs = &view->summary.scratch_hard_regs;
    pre_global_sum_ptr = &fast_summary_shell;
  } else {
    full_trial_sum = AnalyzeCfgForMipsRegAlloc(view->sim_cfg, view->sim_cfg, mips_cfg,
                                               &view->live_blocks, &view->live_valid);
    trial_pseudo_summaries = &full_trial_sum->pseudo_summaries;
    trial_pseudo_modes = &full_trial_sum->pseudo_modes;
    trial_float_classes = &full_trial_sum->float_pseudo_reg_classes;
    trial_scratch_hrs = &full_trial_sum->scratch_hard_regs;
    pre_global_sum_ptr = &*full_trial_sum;
  }
  RecomputeParsedGlobalAllocCfgBlock(b, mips_cfg, *trial_scratch_hrs, &pcfg);
  const RtlControlFlowGraph pre_global = BuildPreGlobalSidebandOnlyCfg(
      view->sim_cfg, *pre_global_sum_ptr, view->synthetic_spill_pseudos, trial_unalloc);
  const GlobalAllocModel trial_gm = BuildGlobalAllocModel(
      pre_global, view->sim_cfg, view->sim_cfg, mips_cfg, *trial_pseudo_summaries,
      *trial_pseudo_modes, *trial_float_classes, *trial_scratch_hrs, &pcfg);

  if (b < pcfg.blocks.size()) {
    ParsedGlobalAllocCfg::BlockInsns& pblk = pcfg.blocks[b];
    for (auto& [idx, orig_pn] : saved_pcfg_live) {
      pblk.live_insns[idx] = std::move(orig_pn);
    }
    for (auto& [idx, orig_pn] : saved_pcfg_out) {
      pblk.out_insns[idx] = std::move(orig_pn);
    }
    pblk.block_regs_ever_live = saved_block_regs_ever_live;
    pblk.block_non_move_read_pseudo_groups = std::move(saved_block_non_move_groups);
    pblk.block_non_move_read_pseudo_const_masks = std::move(saved_block_non_move_const_masks);
    pblk.block_const_int_equiv_values = std::move(saved_block_const_int_equivs);
  }
  pcfg.regs_ever_live = saved_regs_ever_live;
  pcfg.non_move_read_pseudo_groups = std::move(saved_non_move_groups);
  pcfg.non_move_read_pseudo_const_masks = std::move(saved_non_move_const_masks);
  pcfg.const_int_equiv_values = std::move(saved_const_int_equivs);
  pcfg.compiled_tape.valid = saved_tape_valid;
  pcfg.compiled_tape.calls_alloca = saved_calls_alloca;
  if (saved_block_tape_moved && b < pcfg.compiled_tape.blocks.size()) {
    pcfg.compiled_tape.blocks[b] = std::move(saved_block_tape);
  }
  for (auto& [idx, orig_pn] : saved_live) {
    live_blk[idx] = std::move(orig_pn);
  }
  for (const auto& [p, hr] : saved_ren) {
    view->sim_cfg.sideband.reg_renumber[p] = hr;
  }
  bool any_poisoned = false;
  for (int a_t = 0; a_t < trial_gm.max_allocno; ++a_t) {
    const int g = trial_gm.allocno_reg[a_t];
    if (demotes.contains(g) || g >= static_cast<int>(unalloc_gm.reg_allocno.size()) ||
        unalloc_gm.reg_allocno[g] < 0) {
      continue;
    }
    const int a_u = unalloc_gm.reg_allocno[g];
    HardRegSet usable = RegClassContents(trial_gm.pref_class[a_t]);
    usable.AndCompl(trial_gm.base_hard_reg_conflicts[a_t]);
    usable.AndCompl(trial_gm.fixed_regs);
    if (trial_gm.allocno_calls_crossed[a_t] > 0) {
      usable.AndCompl(trial_gm.call_used_regs);
    }
    // Mirrors `global.c:1005-1071` (`find_reg`): GCC scans
    // `hard_reg_copy_preferences` in ascending hard-reg order `0 .. 67` first,
    // then `hard_reg_preferences` in ascending order `0 .. 67`. An injected
    // preference bit `r > thr` in the same or lower tier cannot override an
    // already-present usable `thr` preference.
    HardRegSet added_copy = trial_gm.base_hard_reg_copy_preferences[a_t];
    added_copy.AndCompl(unalloc_gm.base_hard_reg_copy_preferences[a_u]);
    added_copy.lo &= usable.lo;
    added_copy.hi &= usable.hi;
    HardRegSet added_pref = trial_gm.base_hard_reg_preferences[a_t];
    added_pref.AndCompl(unalloc_gm.base_hard_reg_preferences[a_u]);
    added_pref.lo &= usable.lo;
    added_pref.hi &= usable.hi;
    const int thr = trial_gm.target_hr[a_t];
    if (thr >= 0 && thr < kFirstPseudoRegister) {
      added_copy.ClearBit(thr);
      added_pref.ClearBit(thr);
      if (usable.TestBit(thr)) {
        if (trial_gm.base_hard_reg_copy_preferences[a_t].TestBit(thr)) {
          added_pref.Clear();
          for (int r = thr + 1; r < kFirstPseudoRegister; ++r) {
            added_copy.ClearBit(r);
          }
        } else if (trial_gm.base_hard_reg_preferences[a_t].TestBit(thr)) {
          for (int r = thr + 1; r < kFirstPseudoRegister; ++r) {
            added_pref.ClearBit(r);
          }
        }
      }
    }
    if (!added_copy.IsEmpty() || !added_pref.IsEmpty()) {
      any_poisoned = true;
      if (poisoned_globals_out == nullptr) {
        return false;
      }
      poisoned_globals_out->insert(g);
    }
  }
  if (any_poisoned) {
    return false;
  }
  const SimResult trial_sim =
      SimulateGlobalAlloc(trial_gm, SortAllocnoOrder(trial_gm), /*simulate_reload_spills=*/true);
  // Mirrors `global.c:446-448, 1102-1157` (`if (regs_ever_live[i])
  // local_reg_n_refs[i] = 0`): demoting a callee-saved pseudo to a raw hard
  // register permanently sets `regs_ever_live[dhr] = 1`, disabling local-alloc
  // eviction on `dhr`. Reject whenever any spilled pseudo still receives a
  // register (`secondary_mismatches > 0`) so `InvertGlobalAlloc`'s
  // `ReconstructLocalAllocEvictions` retains full eviction freedom on `dhr`.
  if (has_callee_saved_demote &&
      (base_sim.secondary_mismatches > 0 || unalloc_sim.secondary_mismatches > 0 ||
       trial_sim.secondary_mismatches > 0)) {
    return false;
  }
  return trial_sim.primary_mismatches <= ref_mismatches;
}

bool DemotionPreservesGlobalPreferences(size_t b, int cand_p, int cand_hr, bool gp64,
                                        const MipsTargetConfig& mips_cfg,
                                        const absl::btree_set<int>& unalloc_locals,
                                        PreReloadSimView* view,
                                        absl::btree_set<int>* poisoned_globals_out = nullptr) {
  return DemotionsPreserveGlobalPreferences(b, {{cand_p, cand_hr}}, gp64, mips_cfg, unalloc_locals,
                                            view, poisoned_globals_out);
}

std::pair<size_t, size_t> FindPseudoSpanInBlock(const std::vector<RtlPatternAndNotes>& blk, int p) {
  size_t bi = blk.size();
  size_t di = 0;
  for (size_t i = 0; i < blk.size(); ++i) {
    if (blk[i].pattern.ContainsReg(p) ||
        HasRegDeadOrUnusedNoteForReg(blk[i], p, /*include_unused=*/true)) {
      bi = std::min(bi, i);
      di = std::max(di, i);
    }
  }
  return {bi, di};
}

// Coalesces a single-block `$fp` (`30`, `$s8` when `!frame_pointer_needed`)
// pseudo with a same-mode/flags `$fp` pseudo in a disjoint block so the merged
// pseudo graduates to `global_alloc` (`local-alloc.c:472, 2122-2128`).
std::optional<std::pair<int, int>> TryCoalesceDisjointBlockFramePointerLocal(
    size_t b, int p, const PreReloadSimView& view, const absl::btree_map<int, int>& coalesce_into) {
  if (view.sim_cfg.sideband.frame_pointer_needed || view.equiv_pseudos.contains(p)) {
    return std::nullopt;
  }
  const auto p_expr_it = view.sample_expr.find(p);
  const auto p_sum_it = view.summary.pseudo_summaries.find(p);
  if (p_expr_it == view.sample_expr.end() || p_sum_it == view.summary.pseudo_summaries.end()) {
    return std::nullopt;
  }
  auto resolve_canon = [&](int regno) {
    int cur = regno;
    for (size_t hops = 0; hops <= coalesce_into.size() && coalesce_into.contains(cur); ++hops) {
      cur = coalesce_into.at(cur);
    }
    return cur;
  };
  absl::btree_set<size_t> cur_blocks = p_sum_it->second.blocks_referenced;
  for (const auto& [src_p, _] : coalesce_into) {
    if (resolve_canon(src_p) == p) {
      if (auto sit = view.summary.pseudo_summaries.find(src_p);
          sit != view.summary.pseudo_summaries.end()) {
        cur_blocks.insert(sit->second.blocks_referenced.begin(),
                          sit->second.blocks_referenced.end());
      }
    }
  }

  std::vector<int> fp_cands;
  for (const auto& [other_p, other_hr] : view.sim_cfg.sideband.reg_renumber) {
    if (other_p == p || other_hr != kFramePointerRegno) {
      continue;
    }
    const int canon = resolve_canon(other_p);
    if (canon != p && !view.equiv_pseudos.contains(canon)) {
      fp_cands.push_back(canon);
    }
  }
  std::sort(fp_cands.begin(), fp_cands.end());
  fp_cands.erase(std::unique(fp_cands.begin(), fp_cands.end()), fp_cands.end());

  // Collect the target hard registers of pseudos defined by insns that read
  // `p` in block `b` (`global.c:781-824, 1535-1619` `set_preference` +
  // `expand_preferences`): coalescing `p` into a disjoint-block `$fp` pseudo
  // `canon` that has a hard-reg preference `pref_hr` (e.g. `$a0` at a call
  // setup) would propagate `pref_hr` into `p`'s consumers in block `b`.
  absl::btree_set<int> consumer_target_hrs;
  if (b < view.sim_blocks.size()) {
    for (const RtlPatternAndNotes& insn : view.sim_blocks[b]) {
      const RtlExpr* sset = SingleSet(insn);
      if (sset == nullptr || sset->children.size() != 2 || !sset->children[0].IsPseudoReg() ||
          !sset->children[1].ContainsReg(p)) {
        continue;
      }
      const int dst_p = sset->children[0].RegNo();
      if (dst_p == p) {
        continue;
      }
      if (const auto dit = view.sim_cfg.sideband.reg_renumber.find(dst_p);
          dit != view.sim_cfg.sideband.reg_renumber.end() && dit->second >= 0 &&
          dit->second < kFirstPseudoRegister) {
        consumer_target_hrs.insert(dit->second);
      }
    }
  }
  auto canon_has_conflicting_hard_pref = [&](int canon) -> bool {
    if (consumer_target_hrs.empty()) {
      return false;
    }
    for (size_t ob = 0; ob < view.sim_blocks.size(); ++ob) {
      for (const RtlPatternAndNotes& insn : view.sim_blocks[ob]) {
        const RtlExpr* sset = SingleSet(insn);
        if (sset == nullptr || sset->children.size() != 2) {
          continue;
        }
        const RtlExpr& dst = sset->children[0];
        const RtlExpr& src = sset->children[1];
        int pref_hr = -1;
        if (dst.IsHardReg() && !dst.IsArgPointerReg() && dst.RegNo() != kFramePointerRegno &&
            src.ContainsReg(canon)) {
          pref_hr = dst.RegNo();
        } else if (dst.IsPseudoReg() && dst.RegNo() == canon && src.IsHardReg() &&
                   !src.IsArgPointerReg() && src.RegNo() != kFramePointerRegno) {
          pref_hr = src.RegNo();
        }
        if (pref_hr >= 2 && pref_hr < kFirstPseudoRegister &&
            !consumer_target_hrs.contains(pref_hr)) {
          return true;
        }
      }
    }
    return false;
  };

  for (int canon : fp_cands) {
    const auto ce_it = view.sample_expr.find(canon);
    const auto cs_it = view.summary.pseudo_summaries.find(canon);
    if (ce_it == view.sample_expr.end() || cs_it == view.summary.pseudo_summaries.end()) {
      continue;
    }
    if (ce_it->second.mode != p_expr_it->second.mode ||
        ce_it->second.raw_mode != p_expr_it->second.raw_mode ||
        ce_it->second.flags != p_expr_it->second.flags) {
      continue;
    }
    bool shares_block = false;
    for (size_t ob : cs_it->second.blocks_referenced) {
      if (cur_blocks.contains(ob)) {
        shares_block = true;
        break;
      }
    }
    for (const auto& [src_p, _] : coalesce_into) {
      if (!shares_block && resolve_canon(src_p) == canon) {
        if (auto sit = view.summary.pseudo_summaries.find(src_p);
            sit != view.summary.pseudo_summaries.end()) {
          for (size_t ob : sit->second.blocks_referenced) {
            if (cur_blocks.contains(ob)) {
              shares_block = true;
              break;
            }
          }
        }
      }
    }
    if (!shares_block && !canon_has_conflicting_hard_pref(canon)) {
      return std::make_pair(p, canon);
    }
  }
  return std::nullopt;
}

enum class Sched1ProbeMode { kNone, kSimBlocks, kRawBlocks };

struct LazySched1ProbeMode {
  std::function<Sched1ProbeMode()> compute;
  mutable std::optional<Sched1ProbeMode> cached;

  Sched1ProbeMode Get() const {
    if (!cached.has_value()) {
      cached = compute ? compute() : Sched1ProbeMode::kNone;
    }
    return *cached;
  }
};

bool PreservesBlockSched1(Sched1ProbeMode mode, size_t b, const RtlControlFlowGraph& raw_cfg,
                          const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks,
                          const PreReloadSimView& view, const absl::btree_map<int, int>& rewrite,
                          const CompilationProfile& profile) {
  const std::array<size_t, 1> check_b = {b};
  switch (mode) {
    case Sched1ProbeMode::kNone:
      return true;
    case Sched1ProbeMode::kSimBlocks:
      return ArePreAllocBlocksSched1Achievable(view.sim_cfg, check_b, view.sim_blocks, rewrite,
                                               profile, /*update_reg_notes=*/true);
    case Sched1ProbeMode::kRawBlocks:
      return ArePreAllocBlocksSched1Achievable(raw_cfg, check_b, all_parsed_blocks, rewrite,
                                               profile, /*update_reg_notes=*/false);
  }
  return true;
}

// Mirrors `flow.c:2506-2515` (`mark_used_regs` / `dead_or_set_p`) and
// `reload1.c:2309-2326` (`alter_reg`): an instruction that sets/clobbers
// `p_dst` while carrying `REG_DEAD p_dead` (`p_dst != p_dead`) proves `p_dst`
// and `p_dead` were distinct pseudos in pre-`alter_reg` RTL. Coalescing them
// would strip `REG_DEAD` via `CleanInvalidOrDuplicateRegDeadNotesOnInsn`.
bool CoalesceWouldDropSelfSetRegDead(
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks, int p1, int p2) {
  auto insn_sets_or_clobbers = [](const RtlExpr& pat, int p) -> bool {
    auto check = [&](const RtlExpr& e) -> bool {
      if ((e.op != RtlOp::kSet && e.op != RtlOp::kClobber) || e.children.empty()) {
        return false;
      }
      const RtlExpr* dst = &e.children[0];
      while (dst->op == RtlOp::kSubreg && !dst->children.empty()) {
        dst = &dst->children[0];
      }
      return dst->IsPseudoReg() && dst->RegNo() == p;
    };
    if (pat.op == RtlOp::kParallel) {
      return std::any_of(pat.children.begin(), pat.children.end(), check);
    }
    return check(pat);
  };
  for (const auto& blk : all_parsed_blocks) {
    for (const RtlPatternAndNotes& pn : blk) {
      if (pn.reg_notes.empty()) {
        continue;
      }
      bool dead_p1 = false;
      bool dead_p2 = false;
      for (const RtlRegNote& note : pn.reg_notes) {
        if (note.kind == RtlMachineMode::kRegDead && note.datum.IsPseudoReg()) {
          if (note.datum.RegNo() == p1) {
            dead_p1 = true;
          } else if (note.datum.RegNo() == p2) {
            dead_p2 = true;
          }
        }
      }
      if ((dead_p1 && insn_sets_or_clobbers(pn.pattern, p2)) ||
          (dead_p2 && insn_sets_or_clobbers(pn.pattern, p1))) {
        return true;
      }
    }
  }
  return false;
}

// Mirrors `reload1.c:6237-6315` (`emit_reload_insns`) and `global.c:1174`
// (`retry_global_alloc`): a single-def pseudo whose sole definition in block
// `b` is a copy `(set (reg p) (reg 64|65|66))` from `HI`/`LO`/`HILO` may be a
// pre-`InvertReload` MD output reload whose consumer `InvertReload` folds back
// into `(set (reg p) (mult/div/mod ...))`. Keep `p` as a pseudo so
// `InvertReload` can restore its `HI`/`LO` assignment.
bool IsMdOutputReloadDestPseudo(const std::vector<RtlPatternAndNotes>& blk, int p) {
  int def_count = 0;
  bool def_is_from_md = false;
  for (const RtlPatternAndNotes& pn : blk) {
    auto check = [&](const RtlExpr& e) {
      if ((e.op != RtlOp::kSet && e.op != RtlOp::kClobber) || e.children.empty()) {
        return;
      }
      const RtlExpr* dst = &e.children[0];
      while (dst->op == RtlOp::kSubreg && !dst->children.empty()) {
        dst = &dst->children[0];
      }
      if (dst->IsPseudoReg() && dst->RegNo() == p) {
        ++def_count;
        if (e.op == RtlOp::kSet && e.children.size() == 2 && e.children[0].IsPseudoReg() &&
            e.children[1].IsHardReg() && e.children[1].RegNo() >= kHiRegnum &&
            e.children[1].RegNo() <= kHiloRegnum) {
          def_is_from_md = true;
        }
      }
    };
    if (pn.pattern.op == RtlOp::kParallel) {
      for (const RtlExpr& ch : pn.pattern.children) {
        check(ch);
      }
    } else {
      check(pn.pattern);
    }
  }
  return def_count == 1 && def_is_from_md;
}

// Mirrors `local-alloc.c:1541-1565` and `EnforceBlockAllocQuantityAtomicity`:
// a multi-member local quantity whose non-spill members require distinct
// `base_hr` values (including mixed allocated `>= 0` vs unallocated/spilled
// `-1`, matching `invert_global_alloc.cc:2232-2238`) cannot stay local and will
// be handed atomically to `global_alloc`.
void AddMixedBaseLocalQtyMembers(const LocalBlockAllocModel& model,
                                 const absl::btree_set<int>& synthetic_spill_pseudos,
                                 absl::btree_set<int>* unalloc_locals) {
  for (const LocalBlockQty& qty : model.qtys) {
    if (qty.first_reg < kFirstPseudoRegister || qty.member_regs.size() < 2) {
      continue;
    }
    int base_hr = -2;
    bool mixed_base = false;
    for (size_t mi = 0; mi < qty.member_regs.size(); ++mi) {
      const int mp = qty.member_regs[mi];
      if (synthetic_spill_pseudos.contains(mp)) {
        continue;
      }
      const auto tit = model.target_hr_by_pseudo.find(mp);
      const int thr = (tit != model.target_hr_by_pseudo.end()) ? tit->second : -1;
      const int cand_base = (thr >= 0) ? (thr - qty.member_offsets[mi]) : -1;
      if (base_hr == -2) {
        base_hr = cand_base;
      } else if (cand_base != base_hr) {
        mixed_base = true;
        break;
      }
    }
    if (mixed_base) {
      for (int mp : qty.member_regs) {
        if (!synthetic_spill_pseudos.contains(mp)) {
          unalloc_locals->insert(mp);
        }
      }
    }
  }
}

// Attempts to resolve a single-member mismatched local quantity `p` (`target_hr`)
// by coalescing it with a disjoint same-`target_hr`, same-mode/flags pseudo
// `p_other` in block `b` so the merged pseudo graduates from `local_alloc` to
// Mirrors `expmed.c:3194-3209` (`expand_divmod`) and
// `config/mips/mips.md:1285-1369`: a pseudo whose sole occurrence(s) in the CFG
// are `REG_UNUSED` `SET` destinations inside non-call multi-`SET` `PARALLEL`s
// is a dedicated discarded output temporary (`gen_reg_rtx`) and must never be
// coalesced with unrelated value-carrying pseudos.
bool IsDedicatedUnusedMultiSetParallelPseudo(
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks, int regno) {
  bool saw_unused_parallel_set = false;
  for (const auto& blk : all_parsed_blocks) {
    for (const RtlPatternAndNotes& pn : blk) {
      if (!pn.pattern.ContainsReg(regno)) {
        for (const RtlExpr& fu : pn.call_fusage) {
          if (fu.ContainsReg(regno)) {
            return false;
          }
        }
        continue;
      }
      if (pn.pattern.op != RtlOp::kParallel || ContainsCallOp(pn.pattern)) {
        return false;
      }
      int set_count = 0;
      bool matched_unused_set = false;
      for (const RtlExpr& elem : pn.pattern.children) {
        if (elem.IsSet()) {
          ++set_count;
          if (elem.SetSrc().ContainsReg(regno)) {
            return false;
          }
          if (elem.SetDest().ContainsReg(regno)) {
            if (!elem.SetDest().IsPseudoReg() || elem.SetDest().RegNo() != regno) {
              return false;
            }
            matched_unused_set = true;
          }
        } else if (elem.ContainsReg(regno)) {
          return false;
        }
      }
      if (set_count < 2 || !matched_unused_set ||
          !HasRegDeadOrUnusedNoteForReg(pn, regno, /*include_unused=*/true)) {
        return false;
      }
      const bool has_reg_unused =
          std::any_of(pn.reg_notes.begin(), pn.reg_notes.end(), [regno](const RtlRegNote& n) {
            return n.kind == RtlMachineMode::kRegUnused && n.datum.IsPseudoReg() &&
                   n.datum.RegNo() == regno;
          });
      if (!has_reg_unused) {
        return false;
      }
      saw_unused_parallel_set = true;
    }
  }
  return saw_unused_parallel_set;
}

// Precomputes in O(|insns|) the exact set of unordered pseudo pairs `{min, max}`
// for which `CoalesceWouldDropSelfSetRegDead(all_parsed_blocks, p1, p2)` is true.
absl::btree_set<std::pair<int, int>> CollectSelfSetRegDeadForbiddenPairs(
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks) {
  absl::btree_set<std::pair<int, int>> forbidden;
  std::vector<int> dead_pseudos;
  std::vector<int> set_pseudos;
  auto collect_set = [&](const RtlExpr& e) {
    if ((e.op != RtlOp::kSet && e.op != RtlOp::kClobber) || e.children.empty()) {
      return;
    }
    const RtlExpr* dst = &e.children[0];
    while (dst->op == RtlOp::kSubreg && !dst->children.empty()) {
      dst = &dst->children[0];
    }
    if (dst->IsPseudoReg()) {
      set_pseudos.push_back(dst->RegNo());
    }
  };
  for (const auto& blk : all_parsed_blocks) {
    for (const RtlPatternAndNotes& pn : blk) {
      if (pn.reg_notes.empty()) {
        continue;
      }
      dead_pseudos.clear();
      for (const RtlRegNote& note : pn.reg_notes) {
        if (note.kind == RtlMachineMode::kRegDead && note.datum.IsPseudoReg()) {
          dead_pseudos.push_back(note.datum.RegNo());
        }
      }
      if (dead_pseudos.empty()) {
        continue;
      }
      set_pseudos.clear();
      if (pn.pattern.op == RtlOp::kParallel) {
        for (const RtlExpr& ch : pn.pattern.children) {
          collect_set(ch);
        }
      } else {
        collect_set(pn.pattern);
      }
      for (int dp : dead_pseudos) {
        for (int sp : set_pseudos) {
          if (dp != sp) {
            forbidden.emplace(std::min(dp, sp), std::max(dp, sp));
          }
        }
      }
    }
  }
  return forbidden;
}

// Precomputes in O(|insns|) the exact set of pseudos for which
// `IsDedicatedUnusedMultiSetParallelPseudo` or shared
// `IsDedicatedParallelClobberPseudo` is true.
absl::btree_set<int> CollectDedicatedUnusedOrClobberParallelPseudos(
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks) {
  absl::btree_set<int> result =
      CollectDedicatedParallelClobberPseudos(all_parsed_blocks, /*require_single_unused=*/false);
  absl::btree_set<int> saw_valid_set;
  absl::btree_set<int> disqualified_set;
  for (const auto& blk : all_parsed_blocks) {
    for (const RtlPatternAndNotes& pn : blk) {
      for (const RtlExpr& fu : pn.call_fusage) {
        fu.Visit([&](const RtlExpr& n) {
          if (n.IsPseudoReg()) disqualified_set.insert(n.RegNo());
        });
      }
      if (pn.pattern.op != RtlOp::kParallel || ContainsCallOp(pn.pattern)) {
        pn.pattern.Visit([&](const RtlExpr& n) {
          if (n.IsPseudoReg()) disqualified_set.insert(n.RegNo());
        });
        continue;
      }
      int set_count = 0;
      for (const RtlExpr& elem : pn.pattern.children) {
        if (elem.IsSet()) ++set_count;
      }
      absl::btree_set<int> unused_note_pseudos;
      for (const RtlRegNote& n : pn.reg_notes) {
        if (n.kind == RtlMachineMode::kRegUnused && n.datum.IsPseudoReg()) {
          unused_note_pseudos.insert(n.datum.RegNo());
        }
      }
      for (const RtlExpr& elem : pn.pattern.children) {
        if (set_count >= 2 && elem.IsSet()) {
          elem.SetSrc().Visit([&](const RtlExpr& n) {
            if (n.IsPseudoReg()) disqualified_set.insert(n.RegNo());
          });
          if (elem.SetDest().IsPseudoReg()) {
            const int r = elem.SetDest().RegNo();
            if (unused_note_pseudos.contains(r)) {
              saw_valid_set.insert(r);
            } else {
              disqualified_set.insert(r);
            }
          } else {
            elem.SetDest().Visit([&](const RtlExpr& n) {
              if (n.IsPseudoReg()) disqualified_set.insert(n.RegNo());
            });
          }
        } else {
          elem.Visit([&](const RtlExpr& n) {
            if (n.IsPseudoReg()) disqualified_set.insert(n.RegNo());
          });
        }
      }
    }
  }
  for (int r : saw_valid_set) {
    if (!disqualified_set.contains(r)) {
      result.insert(r);
    }
  }
  return result;
}

// Searches for a compatible single-block partner pseudo on `target_hr` to
// coalesce with mismatched local pseudo `p` (splitting/re-coalescing a
// `local-alloc` qty so `p` receives `target_hr` without perturbing
// `global_alloc`, `local-alloc.c:472-474`, `global.c:962-1118`), verified by
// `local_alloc_model`, `global_alloc_model`, and `sched_model`.
std::optional<std::pair<int, int>> TryCoalesceMismatchedLocalQty(
    size_t b, int p, int target_hr, int cur_block_mismatches, const CompilationProfile& profile,
    const MipsTargetConfig& mips_cfg, bool gp64, bool fp64,
    const LazySched1ProbeMode& sched1_mode_probe, const RtlControlFlowGraph& raw_cfg,
    const absl::flat_hash_set<int64_t>& reload_spill_offsets,
    const absl::btree_set<int>& base_unalloc_locals,
    const absl::btree_map<int, int>& base_local_sim_hr,
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks, PreReloadSimView* view,
    absl::btree_set<std::pair<int, int>>* iter_tested_pairs,
    absl::btree_set<std::pair<int, int>>* sched1_rejected_pairs) {
  if (view->equiv_pseudos.contains(p) || IsMdOutputReloadDestPseudo(all_parsed_blocks[b], p) ||
      IsDedicatedUnusedMultiSetParallelPseudo(all_parsed_blocks, p) ||
      IsDedicatedParallelClobberPseudo(all_parsed_blocks, p)) {
    return std::nullopt;
  }
  const int spill_base =
      view->sim_cfg.sideband.frame_pointer_needed ? kFramePointerRegno : kStackPointerRegno;
  const auto [p_bi, p_di] = FindPseudoSpanInBlock(all_parsed_blocks[b], p);
  if (p_bi >= all_parsed_blocks[b].size() ||
      PseudoTouchesReloadSpillSlot(all_parsed_blocks[b], p, p_bi, p_di, spill_base,
                                   reload_spill_offsets)) {
    return std::nullopt;
  }
  const auto p_expr_it = view->sample_expr.find(p);
  if (p_expr_it == view->sample_expr.end()) {
    return std::nullopt;
  }
  const RtlExpr* p_expr = &p_expr_it->second;
  const uint64_t target_mask = HardRegSpanMask64(target_hr, p_expr->mode, gp64, fp64);
  bool target_is_call_used = false;
  for (int hr = 0; hr < 64; ++hr) {
    if ((target_mask & (uint64_t{1} << hr)) != 0 && IsCallUsedHardReg(hr)) {
      target_is_call_used = true;
      break;
    }
  }

  std::vector<int> partners;
  for (const auto& [cand, hr] : view->sim_cfg.sideband.reg_renumber) {
    if (cand == p || cand < kFirstPseudoRegister || hr != target_hr ||
        view->synthetic_spill_pseudos.contains(cand) || view->equiv_pseudos.contains(cand)) {
      continue;
    }
    const auto sit = view->summary.pseudo_summaries.find(cand);
    if (sit == view->summary.pseudo_summaries.end() || !sit->second.blocks_referenced.contains(b)) {
      continue;
    }
    const auto ce_it = view->sample_expr.find(cand);
    if (ce_it == view->sample_expr.end() || ce_it->second.mode != p_expr->mode ||
        ce_it->second.raw_mode != p_expr->raw_mode || ce_it->second.flags != p_expr->flags) {
      continue;
    }
    partners.push_back(cand);
  }
  std::sort(partners.begin(), partners.end());

  const std::vector<RtlPatternAndNotes>& gap_blk =
      (b < view->sim_blocks.size()) ? view->sim_blocks[b] : all_parsed_blocks[b];
  for (int partner : partners) {
    const int keep = std::min(p, partner);
    const int drop = std::max(p, partner);
    const std::pair<int, int> pair_key{keep, drop};
    if ((sched1_rejected_pairs != nullptr && sched1_rejected_pairs->contains(pair_key)) ||
        (iter_tested_pairs != nullptr && !iter_tested_pairs->insert(pair_key).second)) {
      continue;
    }
    const auto [o_bi, o_di] = FindPseudoSpanInBlock(all_parsed_blocks[b], partner);
    if (o_bi >= all_parsed_blocks[b].size()) {
      continue;
    }
    // Unlike `p` (whose own post-reload hard register is no witness of a
    // `local_alloc` mismatch when `p` is a dedicated `PARALLEL` scratch that
    // `reload` reassigns, `reload1.c:3493-3499, 6254-6262`), a dedicated
    // scratch `partner` is merged into a pseudo with `reg_n_deaths == 2`
    // (`flow.c:2093-2101`), i.e. a `global_alloc` allocno (`local-alloc.c:
    // 472-474`). The `retry_global_alloc` hazard (`reload1.c:3492-3497`) of
    // such a merge is verified below by `SimulateGlobalAlloc(...,
    // simulate_reload_spills=true)` (`keep` must receive `target_hr` and the
    // allocated-spilled pseudo count must not grow).
    if (PseudoTouchesReloadSpillSlot(all_parsed_blocks[b], partner, o_bi, o_di, spill_base,
                                     reload_spill_offsets) ||
        IsMdOutputReloadDestPseudo(all_parsed_blocks[b], partner) ||
        IsDedicatedUnusedMultiSetParallelPseudo(all_parsed_blocks, partner)) {
      continue;
    }
    if (o_di >= p_bi && p_di >= o_bi) {
      continue;
    }
    if (view->summary.live_at_any_block_start.contains(partner) ||
        CoalesceWouldDropSelfSetRegDead(all_parsed_blocks, p, partner)) {
      continue;
    }
    // Reject coalescing across an intervening pre-reload explicit hard-register
    // use/def or `CALL_INSN` clobber of `target_hr` (`global.c:614-775`,
    // `sched.c:1689-1734, 2183-2263`): scan `view->sim_blocks[b]` (1-to-1
    // indices with post-reload output-reload spill stores projected away to
    // `NOTE_INSN_DELETED`) so post-reload spill scratches using `target_hr` do
    // not falsely block valid pre-reload coalesces.
    const size_t lo_di = std::min(o_di, p_di);
    const size_t hi_bi = std::max(o_bi, p_bi);
    bool target_busy_in_gap = false;
    for (size_t k = lo_di + 1; k < hi_bi && k < gap_blk.size() && !target_busy_in_gap; ++k) {
      const RtlExpr& pat = gap_blk[k].pattern;
      if (pat.op == RtlOp::kNote) {
        continue;
      }
      if (target_is_call_used && ContainsCallOp(pat)) {
        target_busy_in_gap = true;
        break;
      }
      pat.Visit([&](const RtlExpr& n) {
        if (!target_busy_in_gap && n.IsHardReg() && !n.IsArgPointerReg() &&
            (HardRegSpanMask64(n.RegNo(), n.mode, gp64, fp64) & target_mask) != 0) {
          target_busy_in_gap = true;
        }
      });
    }
    if (target_busy_in_gap) {
      continue;
    }

    const auto p_sum_it = view->summary.pseudo_summaries.find(p);
    const auto o_sum_it = view->summary.pseudo_summaries.find(partner);
    if (p_sum_it != view->summary.pseudo_summaries.end() &&
        o_sum_it != view->summary.pseudo_summaries.end() &&
        p_sum_it->second.blocks_referenced.size() == 1 &&
        o_sum_it->second.blocks_referenced.size() == 1 && b < view->live_blocks.size()) {
      std::vector<RtlPatternAndNotes> fast_blk = view->live_blocks[b];
      for (RtlPatternAndNotes& pn : fast_blk) {
        bool changed = false;
        pn.RewriteRegs([&](RtlExpr& r) {
          if (r.IsPseudoReg() && r.RegNo() == drop) {
            r.SetRegNo(keep);
            changed = true;
          }
        });
        if (changed) {
          CleanInvalidOrDuplicateRegDeadNotesOnInsn(&pn, gp64);
        }
      }
      const auto saved_drop_ren_it = view->sim_cfg.sideband.reg_renumber.find(drop);
      const std::optional<int> saved_drop_ren =
          (saved_drop_ren_it != view->sim_cfg.sideband.reg_renumber.end())
              ? std::optional<int>(saved_drop_ren_it->second)
              : std::nullopt;
      const PseudoLivenessSummary saved_keep_sum = view->summary.pseudo_summaries.at(keep);
      const PseudoLivenessSummary saved_drop_sum = view->summary.pseudo_summaries.at(drop);
      const auto saved_keep_raw_it = view->raw_note_deaths.find(keep);
      const std::optional<int> saved_keep_raw = (saved_keep_raw_it != view->raw_note_deaths.end())
                                                    ? std::optional<int>(saved_keep_raw_it->second)
                                                    : std::nullopt;
      view->sim_cfg.sideband.reg_renumber.erase(drop);
      view->summary.pseudo_summaries.erase(drop);
      view->summary.pseudo_summaries[keep].note_deaths = 2;
      view->raw_note_deaths[keep] = 2;
      const LocalBlockEvalResult fast_res = EvaluateLocalBlockWithModel(
          b, mips_cfg, view, /*allow_global_fallthrough=*/false, &fast_blk);
      if (saved_drop_ren.has_value()) {
        view->sim_cfg.sideband.reg_renumber[drop] = *saved_drop_ren;
      }
      view->summary.pseudo_summaries[keep] = saved_keep_sum;
      view->summary.pseudo_summaries[drop] = saved_drop_sum;
      if (saved_keep_raw.has_value()) {
        view->raw_note_deaths[keep] = *saved_keep_raw;
      } else {
        view->raw_note_deaths.erase(keep);
      }
      const int min_possible_mismatches =
          fast_res.total_mismatches - static_cast<int>(fast_res.unalloc_locals.size());
      if (min_possible_mismatches >= cur_block_mismatches) {
        continue;
      }
    }
    const auto drop_sum_it = view->summary.pseudo_summaries.find(drop);
    const bool drop_only_in_b = (drop_sum_it != view->summary.pseudo_summaries.end() &&
                                 drop_sum_it->second.blocks_referenced.size() == 1 &&
                                 drop_sum_it->second.blocks_referenced.contains(b));
    if (drop_only_in_b && !view->cached_parsed_global_cfg.has_value()) {
      (void)EnsureParsedGlobalCfg(mips_cfg, view);
    }
    std::vector<std::vector<RtlPatternAndNotes>> trial_sim_blocks = view->sim_blocks;
    const size_t bi_begin = drop_only_in_b ? b : 0;
    const size_t bi_end =
        drop_only_in_b ? std::min(b + 1, trial_sim_blocks.size()) : trial_sim_blocks.size();
    for (size_t bi = bi_begin; bi < bi_end; ++bi) {
      for (size_t ii = 0; ii < trial_sim_blocks[bi].size(); ++ii) {
        RtlPatternAndNotes& pn = trial_sim_blocks[bi][ii];
        bool touches_drop = pn.pattern.ContainsReg(drop);
        if (!touches_drop) {
          for (const RtlRegNote& n : pn.reg_notes) {
            if (n.datum.ContainsReg(drop)) {
              touches_drop = true;
              break;
            }
          }
        }
        if (!touches_drop) {
          for (const RtlExpr& fu : pn.call_fusage) {
            if (fu.ContainsReg(drop)) {
              touches_drop = true;
              break;
            }
          }
        }
        if (!touches_drop) {
          continue;
        }
        bool changed = false;
        pn.RewriteRegs([&](RtlExpr& r) {
          if (r.IsPseudoReg() && r.RegNo() == drop) {
            r.SetRegNo(keep);
            changed = true;
          }
        });
        if (changed) {
          CleanInvalidOrDuplicateRegDeadNotesOnInsn(&pn, gp64);
        }
      }
    }
    PreReloadSimView trial_view;
    trial_view.sim_cfg = view->sim_cfg;
    trial_view.sim_cfg.sideband.reg_renumber.erase(drop);
    SyncLiveProbeFromParsedBlocks(profile, trial_sim_blocks, &trial_view.sim_cfg,
                                  /*update_reg_notes=*/true, &trial_view.live_blocks,
                                  &trial_view.live_valid,
                                  /*skip_instruction_string_formatting=*/true);
    trial_view.sim_cfg_strings_formatted = false;
    trial_view.summary = AnalyzeCfgForMipsRegAlloc(trial_view.sim_cfg, trial_view.sim_cfg, mips_cfg,
                                                   &trial_view.live_blocks, &trial_view.live_valid);
    trial_view.synthetic_spill_pseudos = view->synthetic_spill_pseudos;
    trial_view.raw_note_deaths = view->raw_note_deaths;
    trial_view.raw_note_deaths[keep] = 2;

    const bool reuse_single_block_pcfg =
        drop_only_in_b && view->cached_parsed_global_cfg.has_value() &&
        b < view->cached_parsed_global_cfg->blocks.size() && b < trial_view.live_blocks.size();
    HardRegSet saved_regs_ever_live;
    HardRegSet saved_block_regs_ever_live;
    std::vector<std::vector<int>> saved_non_move_groups;
    std::vector<std::vector<int>> saved_block_non_move_groups;
    std::vector<std::vector<uint8_t>> saved_non_move_const_masks;
    std::vector<std::vector<uint8_t>> saved_block_non_move_const_masks;
    absl::btree_map<int, int64_t> saved_const_int_equivs;
    absl::btree_map<int, int64_t> saved_block_const_int_equivs;
    bool saved_tape_valid = false;
    bool saved_calls_alloca = false;
    bool saved_block_tape_moved = false;
    CompiledGlobalAllocTape::BlockTape saved_block_tape;
    std::vector<RtlPatternAndNotes> saved_pblk_live;
    std::vector<bool> saved_pblk_live_valid;
    std::vector<RtlPatternAndNotes> saved_pblk_out;
    std::vector<bool> saved_pblk_out_valid;
    if (reuse_single_block_pcfg) {
      ParsedGlobalAllocCfg& pcfg = *view->cached_parsed_global_cfg;
      ParsedGlobalAllocCfg::BlockInsns& pblk = pcfg.blocks[b];
      saved_regs_ever_live = pcfg.regs_ever_live;
      saved_block_regs_ever_live = pblk.block_regs_ever_live;
      saved_non_move_groups = pcfg.non_move_read_pseudo_groups;
      saved_block_non_move_groups = pblk.block_non_move_read_pseudo_groups;
      saved_non_move_const_masks = pcfg.non_move_read_pseudo_const_masks;
      saved_block_non_move_const_masks = pblk.block_non_move_read_pseudo_const_masks;
      saved_const_int_equivs = pcfg.const_int_equiv_values;
      saved_block_const_int_equivs = pblk.block_const_int_equiv_values;
      saved_tape_valid = pcfg.compiled_tape.valid;
      saved_calls_alloca = pcfg.compiled_tape.calls_alloca;
      if (saved_tape_valid && b < pcfg.compiled_tape.blocks.size()) {
        saved_block_tape = std::move(pcfg.compiled_tape.blocks[b]);
        saved_block_tape_moved = true;
      }
      saved_pblk_live = std::move(pblk.live_insns);
      saved_pblk_live_valid = std::move(pblk.live_valid);
      saved_pblk_out = std::move(pblk.out_insns);
      saved_pblk_out_valid = std::move(pblk.out_valid);
      const size_t n = trial_view.live_blocks[b].size();
      pblk.live_insns = trial_view.live_blocks[b];
      pblk.out_insns = trial_view.live_blocks[b];
      pblk.live_valid.assign(n, true);
      pblk.out_valid.assign(n, true);
      if (b < trial_view.live_valid.size() && trial_view.live_valid[b].size() == n) {
        for (size_t ii = 0; ii < n; ++ii) {
          pblk.live_valid[ii] = (trial_view.live_valid[b][ii] != 0);
          pblk.out_valid[ii] = (trial_view.live_valid[b][ii] != 0);
        }
      }
      RecomputeParsedGlobalAllocCfgBlock(b, mips_cfg, trial_view.summary.scratch_hard_regs, &pcfg);
      trial_view.cached_parsed_global_cfg = std::move(pcfg);
      view->cached_parsed_global_cfg.reset();
    }
    auto restore_pcfg = [&]() {
      if (!reuse_single_block_pcfg || !trial_view.cached_parsed_global_cfg.has_value()) {
        return;
      }
      ParsedGlobalAllocCfg pcfg = std::move(*trial_view.cached_parsed_global_cfg);
      trial_view.cached_parsed_global_cfg.reset();
      ParsedGlobalAllocCfg::BlockInsns& pblk = pcfg.blocks[b];
      pblk.live_insns = std::move(saved_pblk_live);
      pblk.live_valid = std::move(saved_pblk_live_valid);
      pblk.out_insns = std::move(saved_pblk_out);
      pblk.out_valid = std::move(saved_pblk_out_valid);
      pblk.block_regs_ever_live = saved_block_regs_ever_live;
      pblk.block_non_move_read_pseudo_groups = std::move(saved_block_non_move_groups);
      pblk.block_non_move_read_pseudo_const_masks = std::move(saved_block_non_move_const_masks);
      pblk.block_const_int_equiv_values = std::move(saved_block_const_int_equivs);
      pcfg.regs_ever_live = saved_regs_ever_live;
      pcfg.non_move_read_pseudo_groups = std::move(saved_non_move_groups);
      pcfg.non_move_read_pseudo_const_masks = std::move(saved_non_move_const_masks);
      pcfg.const_int_equiv_values = std::move(saved_const_int_equivs);
      pcfg.compiled_tape.valid = saved_tape_valid;
      pcfg.compiled_tape.calls_alloca = saved_calls_alloca;
      if (saved_block_tape_moved && b < pcfg.compiled_tape.blocks.size()) {
        pcfg.compiled_tape.blocks[b] = std::move(saved_block_tape);
      }
      view->cached_parsed_global_cfg = std::move(pcfg);
    };

    const LocalBlockEvalResult local_res =
        EvaluateLocalBlockWithModel(b, mips_cfg, &trial_view, /*allow_global_fallthrough=*/true);
    if (local_res.total_mismatches >= cur_block_mismatches) {
      restore_pcfg();
      continue;
    }
    // Promoting `keep` out of `local_alloc` (`local-alloc.c:472`) removes its
    // live ticks from `regs_live_at` and breaks any `combine_regs` tie on a
    // dedicated `REG_UNUSED` multi-`SET` `PARALLEL` output; reject the coalesce
    // if an overlapping local pseudo now steals `target_hr` or if a previously
    // matching dedicated `REG_UNUSED` multi-`SET` `PARALLEL` output mismatches.
    bool exposes_local_steal = false;
    for (int mp : local_res.mismatched_pseudos) {
      if (const auto sit = local_res.sim_hr.find(mp);
          sit != local_res.sim_hr.end() && sit->second == target_hr) {
        exposes_local_steal = true;
        break;
      }
      if (IsDedicatedUnusedMultiSetParallelPseudo(all_parsed_blocks, mp)) {
        const auto bit = base_local_sim_hr.find(mp);
        const auto tit = trial_view.sim_cfg.sideband.reg_renumber.find(mp);
        if (bit != base_local_sim_hr.end() &&
            tit != trial_view.sim_cfg.sideband.reg_renumber.end() && bit->second == tit->second) {
          exposes_local_steal = true;
          break;
        }
      }
    }
    if (exposes_local_steal) {
      restore_pcfg();
      continue;
    }

    absl::btree_set<int> trial_unalloc_locals = local_res.unalloc_locals;
    if (local_res.model.has_value()) {
      AddMixedBaseLocalQtyMembers(*local_res.model, view->synthetic_spill_pseudos,
                                  &trial_unalloc_locals);
    }
    const RtlControlFlowGraph pre_global =
        BuildPreGlobalSidebandOnlyCfg(trial_view.sim_cfg, trial_view.summary,
                                      view->synthetic_spill_pseudos, trial_unalloc_locals);
    const ParsedGlobalAllocCfg& trial_pcfg = EnsureParsedGlobalCfg(mips_cfg, &trial_view);
    const GlobalAllocModel trial_gm =
        BuildGlobalAllocModel(pre_global, trial_view.sim_cfg, trial_view.sim_cfg, mips_cfg,
                              trial_view.summary.pseudo_summaries, trial_view.summary.pseudo_modes,
                              trial_view.summary.float_pseudo_reg_classes,
                              trial_view.summary.scratch_hard_regs, &trial_pcfg);
    const SimResult trial_gsim =
        SimulateGlobalAlloc(trial_gm, SortAllocnoOrder(trial_gm), /*simulate_reload_spills=*/true);
    restore_pcfg();
    const SimResult& base_gsim = EnsureGlobalModelSimulated(mips_cfg, view, base_unalloc_locals);
    const GlobalAllocModel& base_gm = *view->cached_global_model;
    auto count_allocated_spilled_pseudos = [&](const absl::btree_map<int, int>& local_sim_hr,
                                               const absl::btree_set<int>& unalloc_locals,
                                               const SimResult& gsim) {
      int count = 0;
      auto check_spilled = [&](int sp) {
        int eff_hr = -1;
        if (!unalloc_locals.contains(sp)) {
          if (const auto lit = local_sim_hr.find(sp); lit != local_sim_hr.end()) {
            eff_hr = lit->second;
          }
        }
        if (eff_hr < 0 && sp >= 0 && sp < static_cast<int>(gsim.reg_renumber.size())) {
          eff_hr = gsim.reg_renumber[sp];
        }
        if (eff_hr >= 0) {
          ++count;
        }
      };
      for (int sp : view->synthetic_spill_pseudos) {
        check_spilled(sp);
      }
      for (int ep : view->equiv_pseudos) {
        if (view->synthetic_spill_pseudos.contains(ep)) {
          continue;
        }
        const auto rit = view->sim_cfg.sideband.reg_renumber.find(ep);
        if (rit == view->sim_cfg.sideband.reg_renumber.end() || rit->second < 0) {
          check_spilled(ep);
        }
      }
      return count;
    };
    if (keep >= static_cast<int>(trial_gsim.reg_renumber.size()) ||
        trial_gsim.reg_renumber[keep] != target_hr ||
        trial_gsim.primary_mismatches > base_gsim.primary_mismatches ||
        count_allocated_spilled_pseudos(local_res.sim_hr, trial_unalloc_locals, trial_gsim) >
            count_allocated_spilled_pseudos(base_local_sim_hr, base_unalloc_locals, base_gsim)) {
      continue;
    }

    // Promoting `partner` out of `local_alloc` into `global_alloc` must not
    // strip `target_hr` from `base_hard_reg_conflicts` of any conflicting
    // higher-order live-through global (`local-alloc.c:472`, `global.c:1060-1118`).
    bool exposes_higher_live_through_global = false;
    const MipsRegClass target_cls = RegNoRegClass(target_hr);
    for (int a = 0; a < base_gm.max_allocno; ++a) {
      const int g_reg = base_gm.allocno_reg[a];
      const int g_hr = base_gm.target_hr[a];
      if (g_reg == keep || g_reg == drop || g_hr <= target_hr ||
          RegNoRegClass(g_hr) != target_cls) {
        continue;
      }
      const auto g_sit = view->summary.pseudo_summaries.find(g_reg);
      if (b == 0 || !view->summary.live_at_any_block_start.contains(g_reg) ||
          g_sit == view->summary.pseudo_summaries.end() ||
          g_sit->second.blocks_referenced.size() <= 1) {
        continue;
      }
      if (base_gm.base_hard_reg_conflicts[a].TestBit(target_hr) &&
          g_reg < static_cast<int>(trial_gm.reg_allocno.size()) &&
          trial_gm.reg_allocno[g_reg] >= 0 &&
          !trial_gm.base_hard_reg_conflicts[trial_gm.reg_allocno[g_reg]].TestBit(target_hr)) {
        exposes_higher_live_through_global = true;
        break;
      }
    }
    if (exposes_higher_live_through_global) {
      continue;
    }

    const Sched1ProbeMode sched1_mode = sched1_mode_probe.Get();
    if (sched1_mode != Sched1ProbeMode::kNone) {
      const absl::btree_map<int, int> rewrite = {{drop, keep}};
      if (!PreservesBlockSched1(sched1_mode, b, raw_cfg, all_parsed_blocks, *view, rewrite,
                                profile)) {
        if (sched1_rejected_pairs != nullptr) {
          sched1_rejected_pairs->insert(pair_key);
        }
        continue;
      }
    }

    return std::make_pair(drop, keep);
  }
  return std::nullopt;
}

struct LocalResolutionAction {
  absl::btree_map<int, int> demotes;
  absl::btree_map<int, int> coalesces;

  bool Empty() const { return demotes.empty() && coalesces.empty(); }
};

// Mirrors `global.c:834-883` (`prune_preferences`: `COPY_HARD_REG_SET (temp,
// hard_reg_conflicts[allocno]); ... AND_COMPL_HARD_REG_SET
// (hard_reg_preferences[allocno], temp);`) and `flow.c:2504-2515`
// (`!dead_or_set_p`): when a poisoned consumer `g` (`target = g_hr`) cannot be
// demoted to `g_hr` because it dies on an insn setting `g_hr` (e.g. a function
// return `(set (reg/i:SI 2 v0) (... g))`), coalesce `g` with a disjoint
// same-`(g_hr, mode, raw_mode, flags)` single-block pseudo `partner` in block
// `b` that hard-conflicts with `cand_hr` (either already or by jointly
// demoting a clean `cand_hr`-targeted single-block shield pseudo whose live
// range lies inside `partner`'s span), so `prune_preferences` strips `cand_hr`
// from the merged pseudo's preferences while keeping `g` a pseudo.
LocalResolutionAction TryShieldUnDemotablePoisonedConsumer(
    size_t b, int cand_p, int cand_hr, const absl::btree_map<int, int>& base_demotes, int g,
    int g_hr, const LocalBlockEvalResult& cur_eval, const CompilationProfile& profile,
    const MipsTargetConfig& mips_cfg, bool gp64, bool fp64,
    const LazySched1ProbeMode& sched1_mode_probe, const RtlControlFlowGraph& raw_cfg,
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks, PreReloadSimView* view) {
  const std::vector<RtlPatternAndNotes>& raw_blk = all_parsed_blocks[b];
  const std::vector<RtlPatternAndNotes>& sim_blk =
      (b < view->sim_blocks.size()) ? view->sim_blocks[b] : raw_blk;
  const auto g_expr_it = view->sample_expr.find(g);
  if (g_expr_it == view->sample_expr.end()) {
    return {};
  }
  const RtlExpr* g_expr = &g_expr_it->second;
  const auto [g_bi, g_di] = FindPseudoSpanInBlock(raw_blk, g);
  if (g_bi >= raw_blk.size()) {
    return {};
  }
  const RtlMachineMode cand_mode =
      view->sample_expr.contains(cand_p) ? view->sample_expr.at(cand_p).mode : RtlMachineMode::kSI;
  const uint64_t cand_mask = HardRegSpanMask64(cand_hr, cand_mode, gp64, fp64);

  std::vector<int> partners;
  for (const auto& [cand, hr] : view->sim_cfg.sideband.reg_renumber) {
    if (cand == g || cand < kFirstPseudoRegister || hr != g_hr || base_demotes.contains(cand) ||
        view->synthetic_spill_pseudos.contains(cand) || view->equiv_pseudos.contains(cand) ||
        view->summary.live_at_any_block_start.contains(cand)) {
      continue;
    }
    const auto sit = view->summary.pseudo_summaries.find(cand);
    if (sit == view->summary.pseudo_summaries.end() || sit->second.blocks_referenced.size() != 1 ||
        *sit->second.blocks_referenced.begin() != b || !sit->second.has_set_in_block ||
        sit->second.used_before_set) {
      continue;
    }
    const auto ce_it = view->sample_expr.find(cand);
    if (ce_it == view->sample_expr.end() || ce_it->second.mode != g_expr->mode ||
        ce_it->second.raw_mode != g_expr->raw_mode || ce_it->second.flags != g_expr->flags) {
      continue;
    }
    const auto cc_it = view->sim_cfg.sideband.reg_n_calls_crossed.find(cand);
    if (cc_it != view->sim_cfg.sideband.reg_n_calls_crossed.end() && cc_it->second > 0) {
      continue;
    }
    if (IsMdOutputReloadDestPseudo(raw_blk, cand) ||
        IsDedicatedUnusedMultiSetParallelPseudo(all_parsed_blocks, cand) ||
        IsDedicatedParallelClobberPseudo(all_parsed_blocks, cand)) {
      continue;
    }
    const auto [p_bi, p_di] = FindPseudoSpanInBlock(raw_blk, cand);
    if (p_bi >= raw_blk.size() || (p_di >= g_bi && g_di >= p_bi)) {
      continue;
    }
    if (CoalesceWouldDropSelfSetRegDead(all_parsed_blocks, g, cand)) {
      continue;
    }
    partners.push_back(cand);
  }
  if (partners.empty()) {
    return {};
  }
  std::sort(partners.begin(), partners.end());

  const SimResult& base_gsim = EnsureGlobalModelSimulated(mips_cfg, view, cur_eval.unalloc_locals);
  const GlobalAllocModel& base_gm = *view->cached_global_model;

  // Try zero-extra-demotion partners first (`phase 0`, where `partner` already
  // hard-conflicts with `cand_hr` per `global.c:849-862` `prune_preferences` or
  // carries a higher-priority `g_hr` preference per `global.c:1005-1071`
  // `find_reg`), then fall back to adding an overlapping `cand_hr` shield
  // demotion (`phase 1`).
  for (int phase = 0; phase < 2; ++phase) {
    for (int partner : partners) {
      const auto [p_sim_bi, p_sim_di] = FindPseudoSpanInBlock(sim_blk, partner);
      if (p_sim_bi >= sim_blk.size()) {
        continue;
      }
      const int keep = std::min(g, partner);
      const int drop = std::max(g, partner);

      std::vector<int> shield_cands;
      if (phase == 0) {
        shield_cands.push_back(-1);
      } else {
        std::vector<int> non_equiv_shields;
        std::vector<int> equiv_shields;
        for (const auto& [s, shr] : view->sim_cfg.sideband.reg_renumber) {
          if (s < kFirstPseudoRegister || shr != cand_hr || s == cand_p || s == g || s == partner ||
              base_demotes.contains(s) || view->synthetic_spill_pseudos.contains(s) ||
              view->summary.live_at_any_block_start.contains(s)) {
            continue;
          }
          const auto sit = view->summary.pseudo_summaries.find(s);
          if (sit == view->summary.pseudo_summaries.end() ||
              sit->second.blocks_referenced.size() != 1 ||
              *sit->second.blocks_referenced.begin() != b || !sit->second.has_set_in_block ||
              sit->second.used_before_set) {
            continue;
          }
          if (IsCallUsedHardReg(cand_hr)) {
            const auto cc_it = view->sim_cfg.sideband.reg_n_calls_crossed.find(s);
            if (cc_it != view->sim_cfg.sideband.reg_n_calls_crossed.end() && cc_it->second > 0) {
              continue;
            }
          }
          if ((b < view->live_blocks.size() &&
               IsProtectedNoConflictLibcallPseudo(view->live_blocks[b], s, cand_hr,
                                                  cur_eval.model->target_hr_by_pseudo)) ||
              IsMdOutputReloadDestPseudo(raw_blk, s) || HasMultiClobberParallelDef(raw_blk, s)) {
            continue;
          }
          const auto [s_bi, s_di] = FindPseudoSpanInBlock(sim_blk, s);
          if (s_bi >= sim_blk.size() || p_sim_bi >= s_di || s_bi >= p_sim_di) {
            continue;
          }
          if (WouldDemoteCreateSelfSetRegDead(s, cand_mask, sim_blk, s_bi, s_di, gp64, fp64)) {
            continue;
          }
          if (view->equiv_pseudos.contains(s)) {
            equiv_shields.push_back(s);
          } else {
            non_equiv_shields.push_back(s);
          }
        }
        std::sort(non_equiv_shields.begin(), non_equiv_shields.end());
        std::sort(equiv_shields.begin(), equiv_shields.end());
        shield_cands.insert(shield_cands.end(), non_equiv_shields.begin(), non_equiv_shields.end());
        shield_cands.insert(shield_cands.end(), equiv_shields.begin(), equiv_shields.end());
      }

      for (int shield_p : shield_cands) {
        absl::btree_map<int, int> trial_demotes = base_demotes;
        if (shield_p >= 0) {
          trial_demotes[shield_p] = cand_hr;
        }
        const absl::btree_map<int, int> trial_coalesces = {{drop, keep}};

        EnsureSimCfgInstructionsFormatted(view);
        RtlControlFlowGraph trial_cfg = view->sim_cfg;
        RtlBasicBlock& tblk = trial_cfg.rpo_blocks[b];
        for (size_t ii = 0; ii < sim_blk.size() && ii < tblk.instructions.size(); ++ii) {
          RtlPatternAndNotes pn = sim_blk[ii];
          bool changed = false;
          pn.RewriteRegs([&](RtlExpr& r) {
            if (!r.IsPseudoReg()) {
              return;
            }
            if (r.RegNo() == drop) {
              r.SetRegNo(keep);
              changed = true;
            } else if (const auto dit = trial_demotes.find(r.RegNo()); dit != trial_demotes.end()) {
              r.SetRegNo(dit->second);
              if (dit->second == kFramePointerRegno) {
                r.str_val = "$fp";
              }
              changed = true;
            }
          });
          if (changed) {
            CleanInvalidOrDuplicateRegDeadNotesOnInsn(&pn, gp64);
            tblk.instructions[ii] = FormatGccPrintRtlPatternAndNotes(
                pn.pattern, pn.reg_notes, pn.bracketed_notes, /*call_fusage=*/{});
            if (ii < tblk.rtl_insns.size()) {
              tblk.rtl_insns[ii].canonical_pattern = tblk.instructions[ii];
              if (pn.has_explicit_call_fusage) {
                tblk.rtl_insns[ii].has_explicit_call_fusage = true;
                tblk.rtl_insns[ii].call_fusage = std::move(pn.call_fusage);
              }
            }
          }
        }
        trial_cfg.sideband.reg_renumber.erase(drop);
        for (const auto& [dp, _] : trial_demotes) {
          trial_cfg.sideband.reg_renumber.erase(dp);
        }
        ReconstructRtlLiveness(&trial_cfg, profile,
                               RtlLivenessOptions{
                                   .reload_completed = false,
                                   .update_reg_notes = true,
                                   .preserve_phantom_pseudos = true,
                                   .apply_post_sched_and_equiv_live_length = true,
                                   .include_call_reg_notes = true,
                               });
        const MipsCfgRegAllocSummary trial_sum =
            AnalyzeCfgForMipsRegAlloc(trial_cfg, trial_cfg, mips_cfg);

        PreReloadSimView trial_view;
        trial_view.sim_cfg = trial_cfg;
        trial_view.summary = trial_sum;
        trial_view.synthetic_spill_pseudos = view->synthetic_spill_pseudos;
        trial_view.raw_note_deaths = view->raw_note_deaths;
        trial_view.raw_note_deaths[keep] = 2;
        trial_view.raw_note_deaths.erase(drop);
        for (const auto& [dp, _] : trial_demotes) {
          trial_view.raw_note_deaths.erase(dp);
        }
        const LocalBlockEvalResult local_res = EvaluateLocalBlockWithModel(
            b, mips_cfg, &trial_view, /*allow_global_fallthrough=*/true);
        if (local_res.total_mismatches >= cur_eval.total_mismatches) {
          continue;
        }

        const RtlControlFlowGraph pre_global = BuildPreGlobalInputCfg(
            trial_cfg, trial_sum, view->synthetic_spill_pseudos, local_res.unalloc_locals);
        const GlobalAllocModel trial_gm =
            BuildGlobalAllocModel(pre_global, trial_cfg, trial_cfg, mips_cfg,
                                  trial_sum.pseudo_summaries, trial_sum.pseudo_modes,
                                  trial_sum.float_pseudo_reg_classes, trial_sum.scratch_hard_regs);
        if (keep >= static_cast<int>(trial_gm.reg_allocno.size()) ||
            trial_gm.reg_allocno[keep] < 0) {
          continue;
        }
        const int keep_a = trial_gm.reg_allocno[keep];
        // Mirrors `global.c:849-862` (`prune_preferences`) and
        // `global.c:1005-1071` (`find_reg`): `cand_hr` is neutralized when
        // `keep` hard-conflicts with `cand_hr` OR inherits a usable
        // higher-priority preference for `g_hr`.
        const bool conflicts_cand_hr = trial_gm.base_hard_reg_conflicts[keep_a].TestBit(cand_hr);
        const bool g_hr_dominates_cand_hr =
            !trial_gm.base_hard_reg_conflicts[keep_a].TestBit(g_hr) &&
            (trial_gm.base_hard_reg_copy_preferences[keep_a].TestBit(g_hr) ||
             (g_hr < cand_hr && trial_gm.base_hard_reg_preferences[keep_a].TestBit(g_hr) &&
              !trial_gm.base_hard_reg_copy_preferences[keep_a].TestBit(cand_hr)));
        if (!conflicts_cand_hr && !g_hr_dominates_cand_hr) {
          continue;
        }
        bool poisoned_other = false;
        for (int a_t = 0; a_t < trial_gm.max_allocno; ++a_t) {
          const int reg = trial_gm.allocno_reg[a_t];
          if (reg == keep || reg >= static_cast<int>(base_gm.reg_allocno.size()) ||
              base_gm.reg_allocno[reg] < 0) {
            continue;
          }
          const int a_b = base_gm.reg_allocno[reg];
          HardRegSet usable = RegClassContents(trial_gm.pref_class[a_t]);
          usable.AndCompl(trial_gm.base_hard_reg_conflicts[a_t]);
          usable.AndCompl(trial_gm.fixed_regs);
          if (trial_gm.allocno_calls_crossed[a_t] > 0) {
            usable.AndCompl(trial_gm.call_used_regs);
          }
          HardRegSet added_copy = trial_gm.base_hard_reg_copy_preferences[a_t];
          added_copy.AndCompl(base_gm.base_hard_reg_copy_preferences[a_b]);
          added_copy.lo &= usable.lo;
          added_copy.hi &= usable.hi;
          HardRegSet added_pref = trial_gm.base_hard_reg_preferences[a_t];
          added_pref.AndCompl(base_gm.base_hard_reg_preferences[a_b]);
          added_pref.lo &= usable.lo;
          added_pref.hi &= usable.hi;
          const int thr = trial_gm.target_hr[a_t];
          if (thr >= 0 && thr < kFirstPseudoRegister) {
            added_copy.ClearBit(thr);
            added_pref.ClearBit(thr);
            if (usable.TestBit(thr)) {
              if (trial_gm.base_hard_reg_copy_preferences[a_t].TestBit(thr)) {
                added_pref.Clear();
                for (int r = thr + 1; r < kFirstPseudoRegister; ++r) {
                  added_copy.ClearBit(r);
                }
              } else if (trial_gm.base_hard_reg_preferences[a_t].TestBit(thr)) {
                for (int r = thr + 1; r < kFirstPseudoRegister; ++r) {
                  added_pref.ClearBit(r);
                }
              }
            }
          }
          if (!added_copy.IsEmpty() || !added_pref.IsEmpty()) {
            poisoned_other = true;
            break;
          }
        }
        if (poisoned_other) {
          continue;
        }

        const SimResult trial_gsim = SimulateGlobalAlloc(trial_gm, SortAllocnoOrder(trial_gm),
                                                         /*simulate_reload_spills=*/true);
        if (keep >= static_cast<int>(trial_gsim.reg_renumber.size()) ||
            trial_gsim.reg_renumber[keep] != g_hr ||
            trial_gsim.primary_mismatches > base_gsim.primary_mismatches ||
            trial_gsim.secondary_mismatches > base_gsim.secondary_mismatches) {
          continue;
        }

        const Sched1ProbeMode sched1_mode = sched1_mode_probe.Get();
        if (sched1_mode != Sched1ProbeMode::kNone) {
          absl::btree_map<int, int> rewrite = trial_demotes;
          rewrite[drop] = keep;
          if (!PreservesBlockSched1(sched1_mode, b, raw_cfg, all_parsed_blocks, *view, rewrite,
                                    profile)) {
            continue;
          }
        }
        return LocalResolutionAction{
            .demotes = std::move(trial_demotes),
            .coalesces = std::move(trial_coalesces),
        };
      }
    }
  }
  return {};
}

// Mirrors `global.c:781-824` (`expand_preferences`), `global.c:834-883`
// (`prune_preferences`), and `flow.c:2504-2515`: when demoting
// `cand_p -> cand_hr` in block `b` is blocked solely because it injects a
// hard-register preference (directly or through a spilled bridge allocno) onto
// one or more single-block, non-call-crossing, call-used consumers `g` in
// block `b`, verify whether jointly demoting `cand_p` and every demotable
// poisoned consumer `g` — or shielding an un-demotable self-setting `REG_DEAD`
// consumer via `prune_preferences` coalescing — preserves global preferences
// and `sched1` achievability atomically.
LocalResolutionAction TryBuildPoisonedConsumerJointDemotion(
    size_t b, int cand_p, int cand_hr, const LocalBlockEvalResult& cur_eval,
    const CompilationProfile& profile, const MipsTargetConfig& mips_cfg, bool gp64, bool fp64,
    const LazySched1ProbeMode& sched1_mode_probe, const RtlControlFlowGraph& raw_cfg,
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks, PreReloadSimView* view) {
  absl::btree_set<int> poisoned_globals;
  if (DemotionPreservesGlobalPreferences(b, cand_p, cand_hr, gp64, mips_cfg,
                                         cur_eval.unalloc_locals, view, &poisoned_globals) ||
      poisoned_globals.empty()) {
    return {};
  }
  const std::vector<RtlPatternAndNotes>& raw_blk = all_parsed_blocks[b];
  const std::vector<RtlPatternAndNotes>& sim_blk =
      (b < view->sim_blocks.size()) ? view->sim_blocks[b] : raw_blk;
  absl::btree_map<int, int> joint_demotes = {{cand_p, cand_hr}};
  std::vector<std::pair<int, int>> undemotable_poisoned;
  for (int g : poisoned_globals) {
    if (view->synthetic_spill_pseudos.contains(g) || view->equiv_pseudos.contains(g) ||
        view->summary.live_at_any_block_start.contains(g)) {
      return {};
    }
    const auto sit = view->summary.pseudo_summaries.find(g);
    if (sit == view->summary.pseudo_summaries.end() || sit->second.blocks_referenced.size() != 1 ||
        *sit->second.blocks_referenced.begin() != b || !sit->second.has_set_in_block ||
        sit->second.used_before_set) {
      return {};
    }
    const auto rit = view->sim_cfg.sideband.reg_renumber.find(g);
    if (rit == view->sim_cfg.sideband.reg_renumber.end() || rit->second < 2 || rit->second >= 64 ||
        rit->second == kFramePointerRegno || !IsCallUsedHardReg(rit->second)) {
      return {};
    }
    const int g_hr = rit->second;
    const auto cc_it = view->sim_cfg.sideband.reg_n_calls_crossed.find(g);
    if (cc_it != view->sim_cfg.sideband.reg_n_calls_crossed.end() && cc_it->second > 0) {
      return {};
    }
    if ((b < view->live_blocks.size() &&
         IsProtectedNoConflictLibcallPseudo(view->live_blocks[b], g, g_hr,
                                            cur_eval.model->target_hr_by_pseudo)) ||
        IsMdOutputReloadDestPseudo(raw_blk, g) || HasMultiClobberParallelDef(raw_blk, g)) {
      return {};
    }
    const auto [sim_bi, sim_di] = FindPseudoSpanInBlock(sim_blk, g);
    const RtlMachineMode gmode =
        view->sample_expr.contains(g) ? view->sample_expr.at(g).mode : RtlMachineMode::kSI;
    const uint64_t g_mask = HardRegSpanMask64(g_hr, gmode, gp64, fp64);
    // Mirrors `flow.c:2504-2515` (`!dead_or_set_p`) and `sched.c:2872-2873`
    // (`attach_deaths`): `CleanInvalidOrDuplicateRegDeadNotesOnInsn` preserves
    // hard-register `REG_DEAD` notes (`reload1.c:2309-2326`), so demoting `g`
    // onto a hard register set by the same insn carrying `REG_DEAD g` creates a
    // self-setting hard-reg `REG_DEAD` outside `Im(F_sched1)`. Route such
    // consumers to `prune_preferences` / `find_reg` coalesce shielding instead
    // of demotion.
    if (sim_bi < sim_blk.size() &&
        WouldDemoteCreateSelfSetRegDead(g, g_mask, sim_blk, sim_bi, sim_di, gp64, fp64)) {
      undemotable_poisoned.emplace_back(g, g_hr);
      continue;
    }
    joint_demotes[g] = g_hr;
  }
  if (!undemotable_poisoned.empty()) {
    if (undemotable_poisoned.size() != 1) {
      return {};
    }
    return TryShieldUnDemotablePoisonedConsumer(
        b, cand_p, cand_hr, joint_demotes, undemotable_poisoned[0].first,
        undemotable_poisoned[0].second, cur_eval, profile, mips_cfg, gp64, fp64, sched1_mode_probe,
        raw_cfg, all_parsed_blocks, view);
  }
  if (!DemotionsPreserveGlobalPreferences(b, joint_demotes, gp64, mips_cfg, cur_eval.unalloc_locals,
                                          view)) {
    return {};
  }
  const Sched1ProbeMode sched1_mode = sched1_mode_probe.Get();
  if (sched1_mode != Sched1ProbeMode::kNone &&
      !PreservesBlockSched1(sched1_mode, b, raw_cfg, all_parsed_blocks, *view, joint_demotes,
                            profile)) {
    return {};
  }
  return LocalResolutionAction{.demotes = std::move(joint_demotes)};
}

// Selects the single best pseudo (or atomic candidate + poisoned-consumer
// demotion/coalesce action) in block `b` using `local_alloc_model` trial
// evaluation, `global_alloc_model` preference preservation, structural
// `REG_DEAD`/earlyclobber legality, and `sched_model::IsAchievable(kSched1)`.
struct LocalBlockDemoteSharedCache {
  bool bank_stats_ready = false;
  std::array<bool, 2> has_spilled_in_bank = {false, false};
  std::array<int, 2> free_call_used_in_bank = {0, 0};
  std::array<std::optional<bool>, 2> base_has_secondary_mismatches;
  HardRegSet md_output_reload_target_hrs;
  absl::btree_map<std::pair<int, int>, LocalBlockEvalResult> demote_eval_cache;
  absl::btree_map<std::pair<int, int>, bool> global_pref_ok_cache;
};

void EnsureLocalBlockDemoteBankStats(
    const MipsTargetConfig& mips_cfg, bool gp64, bool fp64,
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks,
    const PreReloadSimView& view, LocalBlockDemoteSharedCache* cache) {
  if (cache->bank_stats_ready) {
    return;
  }
  cache->bank_stats_ready = true;
  auto bank_idx_of_mode = [](RtlMachineMode m) -> int {
    return (m == RtlMachineMode::kSF || m == RtlMachineMode::kDF) ? 1 : 0;
  };
  for (int sp : view.synthetic_spill_pseudos) {
    const auto se_it = view.sample_expr.find(sp);
    const int bi = (se_it != view.sample_expr.end()) ? bank_idx_of_mode(se_it->second.mode) : 0;
    cache->has_spilled_in_bank[bi] = true;
  }
  if (!cache->has_spilled_in_bank[0] || !cache->has_spilled_in_bank[1]) {
    for (const auto& [p_any, _] : view.summary.pseudo_summaries) {
      if (p_any < kFirstPseudoRegister || view.sim_cfg.sideband.reg_renumber.contains(p_any) ||
          view.equiv_pseudos.contains(p_any)) {
        continue;
      }
      const auto se_it = view.sample_expr.find(p_any);
      const int bi = (se_it != view.sample_expr.end()) ? bank_idx_of_mode(se_it->second.mode) : 0;
      cache->has_spilled_in_bank[bi] = true;
      if (cache->has_spilled_in_bank[0] && cache->has_spilled_in_bank[1]) {
        break;
      }
    }
  }
  if (cache->has_spilled_in_bank[0] || cache->has_spilled_in_bank[1]) {
    uint64_t used_bank_mask = 0;
    for (const auto& [p_any, hr_any] : view.sim_cfg.sideband.reg_renumber) {
      if (p_any < kFirstPseudoRegister || hr_any < 0 || hr_any >= 64) {
        continue;
      }
      const RtlMachineMode pmode =
          view.sample_expr.contains(p_any) ? view.sample_expr.at(p_any).mode : RtlMachineMode::kSI;
      used_bank_mask |= HardRegSpanMask64(hr_any, pmode, gp64, fp64);
    }
    for (const auto& blk : all_parsed_blocks) {
      for (const RtlPatternAndNotes& pn : blk) {
        pn.pattern.Visit([&](const RtlExpr& n) {
          if (n.IsHardReg() && !n.IsArgPointerReg() && n.RegNo() >= 0 && n.RegNo() < 64) {
            used_bank_mask |= HardRegSpanMask64(n.RegNo(), n.mode, gp64, fp64);
          }
        });
      }
    }
    for (int r = 32; r < 52; r += 2) {
      if ((used_bank_mask & (uint64_t{1} << r)) == 0) {
        ++cache->free_call_used_in_bank[1];
      }
    }
    for (int r = 2; r <= 25; ++r) {
      if (IsCallUsedHardReg(r) && (used_bank_mask & (uint64_t{1} << r)) == 0) {
        ++cache->free_call_used_in_bank[0];
      }
    }
  }
  for (const auto& ob : all_parsed_blocks) {
    for (const RtlPatternAndNotes& opn : ob) {
      const RtlExpr* ss = SingleSet(opn);
      if (ss != nullptr && ss->children.size() == 2 && ss->children[0].IsPseudoReg() &&
          ss->children[1].IsHardReg() && ss->children[1].RegNo() >= kHiRegnum &&
          ss->children[1].RegNo() <= kHiloRegnum) {
        const int mp = ss->children[0].RegNo();
        if (const auto mrit = view.sim_cfg.sideband.reg_renumber.find(mp);
            mrit != view.sim_cfg.sideband.reg_renumber.end() && mrit->second >= 2 &&
            mrit->second < 64 && IsMdOutputReloadDestPseudo(ob, mp)) {
          const int mp_nregs = std::max(
              1, HardRegnoNregs(mrit->second, {ss->children[0].mode, ss->children[0].raw_mode},
                                mips_cfg));
          for (int w = 0; w < mp_nregs && mrit->second + w < 64; ++w) {
            cache->md_output_reload_target_hrs.SetBit(mrit->second + w);
          }
        }
      }
    }
  }
}

LocalResolutionAction SelectLocalDemotionWithModel(
    size_t b, int target_q_idx, const LocalBlockEvalResult& cur_eval,
    const absl::btree_set<int>& effective_base_unalloc_locals, const CompilationProfile& profile,
    const MipsTargetConfig& mips_cfg, bool gp64, bool fp64,
    const LazySched1ProbeMode& sched1_mode_probe, const RtlControlFlowGraph& raw_cfg,
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks, PreReloadSimView* view,
    LocalBlockDemoteSharedCache* shared_cache = nullptr) {
  const LocalBlockAllocModel& model = *cur_eval.model;
  const LocalBlockQty& target_qty = model.qtys[target_q_idx];
  const int nq = static_cast<int>(model.qtys.size());

  auto qty_bank = [&](const LocalBlockQty& q) -> MipsRegClass {
    for (int p : q.member_regs) {
      if (auto it = model.target_hr_by_pseudo.find(p);
          it != model.target_hr_by_pseudo.end() && it->second >= 0) {
        return RegNoRegClass(it->second);
      }
    }
    return q.min_class;
  };
  const MipsRegClass target_bank = qty_bank(target_qty);

  LocalBlockDemoteSharedCache local_cache;
  LocalBlockDemoteSharedCache* cache = (shared_cache != nullptr) ? shared_cache : &local_cache;
  EnsureLocalBlockDemoteBankStats(mips_cfg, gp64, fp64, all_parsed_blocks, *view, cache);
  const int bank_idx = (target_bank == MipsRegClass::kFpRegs) ? 1 : 0;
  const bool has_spilled_in_target_bank = cache->has_spilled_in_bank[bank_idx];
  const int free_call_used_in_target_bank = cache->free_call_used_in_bank[bank_idx];
  const int min_free_call_used_for_cs_demote = (target_bank == MipsRegClass::kFpRegs) ? 3 : 4;
  bool base_has_secondary_mismatches = false;
  if (has_spilled_in_target_bank &&
      free_call_used_in_target_bank >= min_free_call_used_for_cs_demote) {
    if (!cache->base_has_secondary_mismatches[bank_idx].has_value()) {
      const SimResult& base_gsim =
          EnsureGlobalModelSimulated(mips_cfg, view, effective_base_unalloc_locals);
      cache->base_has_secondary_mismatches[bank_idx] = (base_gsim.secondary_mismatches > 0);
    }
    base_has_secondary_mismatches = *cache->base_has_secondary_mismatches[bank_idx];
  }
  const HardRegSet& md_output_reload_target_hrs = cache->md_output_reload_target_hrs;

  struct DemoteCandidate {
    int regno = -1;
    int hr = -1;
    int qty_idx = -1;
    bool in_target_q = false;
    int callee_saved_with_bank_spills = 0;
    int crosses_call = 0;
    int reverse_member_pos = 0;
  };
  std::vector<DemoteCandidate> candidates;
  absl::btree_set<int> seen_cands;
  for (int q = 0; q < nq; ++q) {
    const LocalBlockQty& qty = model.qtys[q];
    const bool in_target = (q == target_q_idx);
    if (qty.first_reg < 0 || (!in_target && cur_eval.forced_spill_qtys.contains(q))) {
      continue;
    }
    const bool overlaps = (qty.birth < target_qty.death && target_qty.birth < qty.death);
    if (!in_target && nq != 3 && (!overlaps || qty_bank(qty) != target_bank)) {
      continue;
    }
    const int nmem = static_cast<int>(qty.member_regs.size());
    const bool is_forced_spill_q = cur_eval.forced_spill_qtys.contains(q);
    for (int idx = 0; idx < nmem; ++idx) {
      const int p = qty.member_regs[idx];
      if (view->synthetic_spill_pseudos.contains(p) || !seen_cands.insert(p).second) {
        continue;
      }
      if (is_forced_spill_q && !cur_eval.mismatched_pseudos.contains(p)) {
        continue;
      }
      const auto rit = view->sim_cfg.sideband.reg_renumber.find(p);
      if (rit == view->sim_cfg.sideband.reg_renumber.end() || rit->second < 2 ||
          rit->second >= 64 || rit->second == kFramePointerRegno) {
        continue;
      }
      // Mirrors `global.c:446-448` (`if (regs_ever_live[i]) local_reg_n_refs[i] = 0`)
      // and `reload1.c:486, 709, 3651-3662` (`bad_spill_regs`): demoting a
      // callee-saved pseudo (`16..23`, `52..63`) when the bank has spilled
      // pseudos permanently sets `regs_ever_live[hr] = 1` and marks `hr` in
      // `bad_spill_regs`. Only permit it as a lower-ranked fallback for a
      // call-crossing quantity when plenty of unused call-used spill registers
      // remain in the bank (`>= 4` GPRs or `>= 3` FPRs) and no spilled pseudo
      // still requires local-alloc eviction (`base_has_secondary_mismatches`).
      const int callee_saved_with_bank_spills =
          (has_spilled_in_target_bank && !IsCallUsedHardReg(rit->second)) ? 1 : 0;
      if (callee_saved_with_bank_spills != 0 &&
          (qty.calls_crossed <= 0 || base_has_secondary_mismatches ||
           free_call_used_in_target_bank < min_free_call_used_for_cs_demote)) {
        continue;
      }
      // Never demote a call-crossing caller-saved pseudo back to a call-used
      // hard register (`local-alloc.c:2206-2217`, `caller-save.c`): pre-reload
      // RTL cannot keep a call-clobbered hard register live across a `CALL_INSN`.
      const auto cc_it = view->sim_cfg.sideband.reg_n_calls_crossed.find(p);
      const bool crosses_call =
          (cc_it != view->sim_cfg.sideband.reg_n_calls_crossed.end() && cc_it->second > 0);
      if (crosses_call && IsCallUsedHardReg(rit->second)) {
        continue;
      }
      if (HasMultiClobberParallelDef(all_parsed_blocks[b], p)) {
        continue;
      }
      if (b < view->live_blocks.size() &&
          IsProtectedNoConflictLibcallPseudo(view->live_blocks[b], p, rit->second,
                                             model.target_hr_by_pseudo)) {
        continue;
      }
      const auto pmit = view->summary.pseudo_modes.find(p);
      const RegModeInfo pmode =
          (pmit != view->summary.pseudo_modes.end())
              ? pmit->second
              : (view->sample_expr.contains(p)
                     ? RegModeInfo{view->sample_expr.at(p).mode, view->sample_expr.at(p).raw_mode}
                     : RegModeInfo{RtlMachineMode::kSI, ""});
      const int p_nregs = std::max(1, HardRegnoNregs(rit->second, pmode, mips_cfg));
      bool overlaps_md_output_target = false;
      for (int w = 0; w < p_nregs && rit->second + w < 64; ++w) {
        if (md_output_reload_target_hrs.TestBit(rit->second + w)) {
          overlaps_md_output_target = true;
          break;
        }
      }
      if (IsMdOutputReloadDestPseudo(all_parsed_blocks[b], p) || overlaps_md_output_target) {
        continue;
      }
      candidates.push_back(DemoteCandidate{
          .regno = p,
          .hr = rit->second,
          .qty_idx = q,
          .in_target_q = in_target,
          .callee_saved_with_bank_spills = callee_saved_with_bank_spills,
          .crosses_call = crosses_call ? 1 : 0,
          .reverse_member_pos = (nmem - 1) - idx,
      });
    }
  }
  if (candidates.empty()) {
    return {};
  }

  struct CandidateRank {
    int global_pref_broken = 0;
    int callee_saved_with_bank_spills = 0;
    int breaks_sched1_equiv_note_order = 0;
    int not_clean = 0;
    int case3_nonzero_mismatches = 0;
    int not_in_target_q = 0;
    int trial_mismatches = 0;
    int crosses_call = 0;
    int reverse_member_pos = 0;
    int regno = 0;

    bool operator<(const CandidateRank& o) const {
      return std::tie(global_pref_broken, callee_saved_with_bank_spills,
                      breaks_sched1_equiv_note_order, not_clean, case3_nonzero_mismatches,
                      not_in_target_q, trial_mismatches, crosses_call, reverse_member_pos, regno) <
             std::tie(o.global_pref_broken, o.callee_saved_with_bank_spills,
                      o.breaks_sched1_equiv_note_order, o.not_clean, o.case3_nonzero_mismatches,
                      o.not_in_target_q, o.trial_mismatches, o.crosses_call, o.reverse_member_pos,
                      o.regno);
    }
  };

  std::vector<std::pair<CandidateRank, DemoteCandidate>> ranked;
  ranked.reserve(candidates.size());
  const std::vector<RtlPatternAndNotes>& raw_blk = all_parsed_blocks[b];
  const std::vector<RtlPatternAndNotes>& sim_blk =
      (b < view->sim_blocks.size()) ? view->sim_blocks[b] : raw_blk;

  const bool target_q_unalloc_in_local = cur_eval.sim_hr.contains(target_qty.first_reg) &&
                                         cur_eval.sim_hr.at(target_qty.first_reg) < 0;
  const bool target_q_has_spilled_member =
      std::any_of(target_qty.member_regs.begin(), target_qty.member_regs.end(), [&](int mp) {
        return view->synthetic_spill_pseudos.contains(mp) ||
               !model.target_hr_by_pseudo.contains(mp) || model.target_hr_by_pseudo.at(mp) < 0;
      });
  // Pre-populate `cached_parsed_global_cfg` once before the candidate loop so
  // `TrialEvaluateSingleBlockDemotion` patches only the touched instructions
  // in-place instead of re-parsing the CFG on every candidate.
  (void)EnsureParsedGlobalCfg(mips_cfg, view);
  for (const DemoteCandidate& cand : candidates) {
    const auto ckey = std::make_pair(cand.regno, cand.hr);
    auto eval_it = cache->demote_eval_cache.find(ckey);
    if (eval_it == cache->demote_eval_cache.end()) {
      eval_it = cache->demote_eval_cache
                    .emplace(ckey, TrialEvaluateSingleBlockDemotion(b, cand.regno, cand.hr, gp64,
                                                                    mips_cfg, view))
                    .first;
    }
    const LocalBlockEvalResult& trial_eval = eval_it->second;
    // Mirrors `local-alloc.c:1469-1565` + `global.c:384-397`: when `target_qty`
    // is already left unallocated (`sim_hr < 0`) by `local_alloc`, its members
    // are allocated individually by `global_alloc`; demoting an already-matching
    // member of `target_qty` cannot resolve another member's global conflict
    // unless doing so strictly reduces `total_mismatches`.
    if ((!cand.in_target_q ||
         (target_q_unalloc_in_local && !cur_eval.mismatched_pseudos.contains(cand.regno))) &&
        trial_eval.total_mismatches >= cur_eval.total_mismatches) {
      continue;
    }
    // Never accept a demotion that strictly worsens `(total_mismatches,
    // unalloc_locals.size())` (e.g. splitting a combined `local_alloc` quantity
    // into a high-priority stub that evicts another live quantity without
    // reducing mismatches). When `target_qty` contains a spilled bridge pseudo
    // (`target_q_has_spilled_member`), moving the bridge into `unalloc_locals`
    // is expected so `global_alloc` / joint poisoned-consumer demotion can run.
    if (!target_q_has_spilled_member &&
        (trial_eval.total_mismatches > cur_eval.total_mismatches ||
         (trial_eval.total_mismatches == cur_eval.total_mismatches &&
          trial_eval.unalloc_locals.size() > cur_eval.unalloc_locals.size()))) {
      continue;
    }

    const auto [bi, di] = FindPseudoSpanInBlock(raw_blk, cand.regno);
    const auto [sim_bi, sim_di] = FindPseudoSpanInBlock(sim_blk, cand.regno);
    const RtlMachineMode cmode = view->sample_expr.contains(cand.regno)
                                     ? view->sample_expr.at(cand.regno).mode
                                     : RtlMachineMode::kSI;
    const uint64_t target_mask = HardRegSpanMask64(cand.hr, cmode, gp64, fp64);
    const bool has_equiv = view->equiv_pseudos.contains(cand.regno);
    const bool multi_clob = HasMultiClobberParallelDef(raw_blk, cand.regno);
    // Evaluate self-setting `REG_DEAD` (`flow.c:2506-2515`) on pre-reload
    // `sim_blk` so post-reload spill-store scratches do not falsely mark a
    // clean pre-reload pseudo as self-setting dead.
    const bool self_dead = (sim_bi < sim_blk.size()) &&
                           WouldDemoteCreateSelfSetRegDead(cand.regno, target_mask, sim_blk, sim_bi,
                                                           sim_di, gp64, fp64);
    const bool poisons_dn =
        cand.in_target_q && (bi < raw_blk.size()) &&
        PoisonsDownstreamQtyMember(cand.regno, target_mask, model.qtys[cand.qty_idx].member_regs,
                                   raw_blk, bi, di, gp64, fp64);
    const bool clean = !has_equiv && !multi_clob && !self_dead && !poisons_dn;

    const int breaks_sched1_equiv_order =
        (HasRegEquivBeforeRegDeadOnDef(raw_blk, cand.regno) ||
         (b < view->live_blocks.size() &&
          IsUnunusedMultiWordLibcallClobberPseudo(view->live_blocks[b], cand.regno, gp64)))
            ? 1
            : 0;
    const CandidateRank rank{
        .global_pref_broken = 0,
        .callee_saved_with_bank_spills = cand.callee_saved_with_bank_spills,
        .breaks_sched1_equiv_note_order = breaks_sched1_equiv_order,
        .not_clean = clean ? 0 : 1,
        .case3_nonzero_mismatches = (nq == 3 && trial_eval.total_mismatches > 0) ? 1 : 0,
        .not_in_target_q = cand.in_target_q ? 0 : 1,
        .trial_mismatches = trial_eval.total_mismatches,
        .crosses_call = cand.crosses_call,
        .reverse_member_pos = cand.reverse_member_pos,
        .regno = cand.regno,
    };
    ranked.emplace_back(rank, cand);
  }
  if (ranked.empty()) {
    return {};
  }
  std::sort(ranked.begin(), ranked.end(),
            [](const auto& a, const auto& b) { return a.first < b.first; });

  // Evaluate `DemotionPreservesGlobalPreferences` (most-significant tie-break
  // tier) and `PreservesBlockSched1` lazily in ascending rank order: when at
  // most one candidate satisfies `DemotionPreservesGlobalPreferences`, it is
  // selected unconditionally without probing `sched1` achievability.
  auto demotion_preserves_global_prefs = [&](int regno, int hr) -> bool {
    const auto gkey = std::make_pair(regno, hr);
    auto git = cache->global_pref_ok_cache.find(gkey);
    if (git == cache->global_pref_ok_cache.end()) {
      // Mirrors `local-alloc.c:1541-1565` (`EnforceBlockAllocQuantityAtomicity`):
      // evaluate `DemotionPreservesGlobalPreferences` against the post-demotion
      // unallocated/mixed-base local set from `trial_eval` rather than pre-split
      // `target_q`, so splitting a mixed-base quantity into clean local members
      // does not falsely treat those clean local members as global allocnos.
      absl::btree_set<int> trial_effective_unalloc = cur_eval.unalloc_locals;
      if (const auto eval_it = cache->demote_eval_cache.find(gkey);
          eval_it != cache->demote_eval_cache.end() && eval_it->second.model.has_value()) {
        AddMixedBaseLocalQtyMembers(*eval_it->second.model, view->synthetic_spill_pseudos,
                                    &trial_effective_unalloc);
      }
      git = cache->global_pref_ok_cache
                .emplace(gkey, DemotionPreservesGlobalPreferences(b, regno, hr, gp64, mips_cfg,
                                                                  trial_effective_unalloc, view))
                .first;
    }
    return git->second;
  };
  const std::pair<CandidateRank, DemoteCandidate>* best = nullptr;
  const std::pair<CandidateRank, DemoteCandidate>* first_global_ok = nullptr;
  size_t first_global_idx = ranked.size();
  for (size_t i = 0; i < ranked.size(); ++i) {
    if (demotion_preserves_global_prefs(ranked[i].second.regno, ranked[i].second.hr)) {
      first_global_ok = &ranked[i];
      first_global_idx = i;
      break;
    }
  }
  if (first_global_ok != nullptr) {
    size_t second_global_idx = ranked.size();
    for (size_t i = first_global_idx + 1; i < ranked.size(); ++i) {
      if (demotion_preserves_global_prefs(ranked[i].second.regno, ranked[i].second.hr)) {
        second_global_idx = i;
        break;
      }
    }
    if (second_global_idx == ranked.size()) {
      best = first_global_ok;
    } else {
      const Sched1ProbeMode sched1_mode = sched1_mode_probe.Get();
      if (sched1_mode == Sched1ProbeMode::kNone) {
        best = first_global_ok;
      } else {
        auto preserves_entry = [&](const std::pair<CandidateRank, DemoteCandidate>& entry) {
          const absl::btree_map<int, int> rewrite = {{entry.second.regno, entry.second.hr}};
          return PreservesBlockSched1(sched1_mode, b, raw_cfg, all_parsed_blocks, *view, rewrite,
                                      profile);
        };
        if (preserves_entry(*first_global_ok)) {
          best = first_global_ok;
        } else if (preserves_entry(ranked[second_global_idx])) {
          best = &ranked[second_global_idx];
        } else {
          for (size_t i = second_global_idx + 1; i < ranked.size(); ++i) {
            if (!demotion_preserves_global_prefs(ranked[i].second.regno, ranked[i].second.hr)) {
              continue;
            }
            if (preserves_entry(ranked[i])) {
              best = &ranked[i];
              break;
            }
          }
          if (best == nullptr) {
            best = first_global_ok;
          }
        }
      }
    }
  }

  if (best == nullptr) {
    for (const auto& entry : ranked) {
      LocalResolutionAction joint = TryBuildPoisonedConsumerJointDemotion(
          b, entry.second.regno, entry.second.hr, cur_eval, profile, mips_cfg, gp64, fp64,
          sched1_mode_probe, raw_cfg, all_parsed_blocks, view);
      if (!joint.Empty()) {
        return joint;
      }
    }
    return {};
  }
  return LocalResolutionAction{.demotes = {{best->second.regno, best->second.hr}}};
}

// Projects Stage 5 `local-alloc.c:700-857` (`optimize_reg_copy_1`) reversal onto
// a disposable `kSched1` probe copy of block `b`: for each `(set p hr)` copy
// with `(REG_DEAD hr)`, rewrites read occurrences of `p` back to `hr` up to the
// first `local-alloc.c:723-736` / `rtlanal.c:454-465` barrier so
// `sched_model::IsAchievable` sees the exact pre-`local_alloc` anti-dependences
// and `REG_DEAD` boundaries.
bool ProjectCopy1ReversalOnBlockForSched1(const RtlBasicBlock& orig_blk, bool gp64, bool fp64,
                                          std::vector<RtlPatternAndNotes>* blk_ptr) {
  bool any_changed = false;
  auto& blk = *blk_ptr;
  const size_t m = blk.size();
  // Strip Stage-5-added (`local-alloc.c:1049-1055`) `REG_EQUIV (mem ...)` notes
  // from single-def block-local `(set p (mem ...))` insns whose `MEM` matches
  // the note datum, matching `InvertUpdateEquivRegs` before copy-1 reversal so
  // `sched_model::RegFacts::FromCfg` does not inject phantom `REG_EQUIV`
  // base-register dependences.
  for (size_t i = 0; i < m; ++i) {
    const RtlExpr& pat = blk[i].pattern;
    if (!pat.IsSet() || !pat.SetDest().IsPseudoReg() || pat.SetSrc().op != RtlOp::kMem) {
      continue;
    }
    const int p = pat.SetDest().RegNo();
    absl::btree_set<int> addr_regs;
    pat.SetSrc().Visit([&](const RtlExpr& n) {
      if (n.op == RtlOp::kReg && !n.IsArgPointerReg()) {
        addr_regs.insert(n.RegNo());
      }
    });
    bool base_dies_before_p = false;
    bool p_redefined = false;
    for (size_t k = i + 1; k < m; ++k) {
      if (blk[k].pattern.op == RtlOp::kNote) {
        continue;
      }
      if (blk[k].pattern.IsSet() && blk[k].pattern.SetDest().IsPseudoReg() &&
          blk[k].pattern.SetDest().RegNo() == p) {
        p_redefined = true;
        break;
      }
      if (HasRegDeadOrUnusedNoteForReg(blk[k], p, /*include_unused=*/false)) {
        break;
      }
      for (int ar : addr_regs) {
        if (HasRegDeadOrUnusedNoteForReg(blk[k], ar, /*include_unused=*/false)) {
          base_dies_before_p = true;
        }
      }
    }
    if (p_redefined || base_dies_before_p) {
      continue;
    }
    auto& notes = blk[i].reg_notes;
    const size_t old_size = notes.size();
    notes.erase(std::remove_if(notes.begin(), notes.end(),
                               [&](const RtlRegNote& n) {
                                 return n.kind == RtlMachineMode::kRegEquiv &&
                                        n.datum == pat.SetSrc();
                               }),
                notes.end());
    if (notes.size() != old_size) {
      any_changed = true;
    }
  }

  auto rewrite_pseudo_reads = [](int pseudo, RtlMachineMode mode, const RtlExpr& repl,
                                 RtlExpr* pat) -> bool {
    bool changed = false;
    auto walk = [&](auto&& self, RtlExpr* e, bool in_dest) -> void {
      if (e->op == RtlOp::kSet && e->children.size() == 2) {
        self(self, &e->children[0], /*in_dest=*/true);
        self(self, &e->children[1], /*in_dest=*/false);
        return;
      }
      if (e->op == RtlOp::kClobber) {
        return;
      }
      if (in_dest && e->op == RtlOp::kMem) {
        for (RtlExpr& ch : e->children) {
          self(self, &ch, /*in_dest=*/false);
        }
        return;
      }
      if (!in_dest && e->IsPseudoReg() && e->RegNo() == pseudo && e->mode == mode) {
        *e = repl;
        changed = true;
        return;
      }
      for (RtlExpr& ch : e->children) {
        self(self, &ch, in_dest);
      }
    };
    walk(walk, pat, /*in_dest=*/false);
    return changed;
  };
  for (size_t i = 0; i < m; ++i) {
    const RtlExpr& pat = blk[i].pattern;
    if (!pat.IsSet() || !pat.SetDest().IsPseudoReg() || !pat.SetSrc().IsHardReg() ||
        pat.SetSrc().IsArgPointerReg() || pat.SetDest().mode != pat.SetSrc().mode) {
      continue;
    }
    const int p = pat.SetDest().RegNo();
    const int hr = pat.SetSrc().RegNo();
    if (hr < 2 || hr >= 64 || hr == 29 || hr == kFramePointerRegno ||
        !HasRegDeadOrUnusedNoteForReg(blk[i], hr, /*include_unused=*/false)) {
      continue;
    }
    const RtlMachineMode mode = pat.SetDest().mode;
    const uint64_t hr_mask = HardRegSpanMask64(hr, mode, gp64, fp64);
    const RtlExpr hr_expr = pat.SetSrc();
    for (size_t k = i + 1; k < m; ++k) {
      const RtlExpr& pk = blk[k].pattern;
      // Mirrors `local-alloc.c:723-736` + `rtlanal.c:454-465`: stop before
      // rewriting reads on loop notes (`NOTE_INSN_LOOP_BEG`/`NOTE_INSN_LOOP_END`),
      // `CODE_LABEL`, `JUMP_INSN`, `USE`, `SEQUENCE`, any `CALL_INSN`
      // (`reg_set_p(src, p)` returns 1 for all hard registers on a `CALL_INSN`),
      // or any insn that sets/clobbers `p` or overlaps `hr`.
      if (pk.op == RtlOp::kNote) {
        if (const auto lk = ExtractLoopNoteKind(orig_blk, k, pk);
            lk.has_value() &&
            (*lk == RtlLoopNoteKind::kLoopBeg || *lk == RtlLoopNoteKind::kLoopEnd)) {
          break;
        }
        continue;
      }
      if (pk.op == RtlOp::kCodeLabel || pk.op == RtlOp::kBarrier || pk.op == RtlOp::kReturn ||
          pk.op == RtlOp::kUse || pk.op == RtlOp::kSequence || ContainsCallOp(pk) ||
          (pk.IsSet() && pk.SetDest().op == RtlOp::kPc)) {
        break;
      }
      bool writes_p = false;
      bool writes_hr = false;
      auto check_dst = [&](const RtlExpr& raw_d) {
        const RtlExpr* d = &raw_d;
        while (d->op == RtlOp::kSubreg || d->op == RtlOp::kStrictLowPart ||
               d->op == RtlOp::kZeroExtract || d->op == RtlOp::kSignExtract) {
          if (d->children.empty()) {
            return;
          }
          d = &d->children[0];
        }
        if (d->IsPseudoReg() && d->RegNo() == p) {
          writes_p = true;
        } else if (d->IsHardReg() && !d->IsArgPointerReg() &&
                   (HardRegSpanMask64(d->RegNo(), d->mode, gp64, fp64) & hr_mask) != 0) {
          writes_hr = true;
        }
      };
      if (pk.IsSet()) {
        check_dst(pk.SetDest());
      } else if (pk.op == RtlOp::kClobber && !pk.children.empty()) {
        check_dst(pk.children[0]);
      } else if (pk.IsParallel()) {
        for (const RtlExpr& ch : pk.children) {
          if (ch.IsSet()) {
            if (ch.SetDest().op == RtlOp::kPc) {
              writes_hr = true;
            } else {
              check_dst(ch.SetDest());
            }
          } else if (ch.op == RtlOp::kClobber && !ch.children.empty()) {
            check_dst(ch.children[0]);
          } else if (ch.op == RtlOp::kReturn) {
            writes_hr = true;
          }
        }
      }
      if (writes_p || writes_hr) {
        break;
      }
      if (rewrite_pseudo_reads(p, mode, hr_expr, &blk[k].pattern)) {
        any_changed = true;
      }
    }
  }
  return any_changed;
}

// Precomputes per-(pseudo, block) exact def/read event lists once across
// `probe_blocks` so `AreDisjoint(p, q)` replays the exact backward liveness
// check in O(|events(p)| + |events(q)|) across shared blocks instead of
// scanning every instruction of the CFG per candidate pair.
struct PseudoCfgDisjointnessIndex {
  struct Event {
    size_t idx = 0;
    bool is_def = false;
    bool is_read = false;
  };
  struct BlockEntry {
    size_t block = 0;
    bool live_start = false;
    bool live_end = false;
    std::vector<Event> events;
  };
  absl::btree_map<int, std::vector<BlockEntry>> by_pseudo;

  static PseudoCfgDisjointnessIndex Build(
      const RtlControlFlowGraph& probe,
      const std::vector<std::vector<RtlPatternAndNotes>>& probe_blocks,
      const std::vector<absl::btree_set<int>>& all_live_end,
      const absl::btree_set<int>& relevant_pseudos) {
    PseudoCfgDisjointnessIndex idx;
    if (relevant_pseudos.empty()) {
      return idx;
    }
    auto collect_reads = [&](auto&& self, const RtlExpr& e, absl::btree_set<int>* reads) -> void {
      if (e.IsPseudoReg()) {
        if (relevant_pseudos.contains(e.RegNo())) {
          reads->insert(e.RegNo());
        }
        return;
      }
      if (e.op == RtlOp::kClobber) {
        return;
      }
      if (e.IsSet()) {
        self(self, e.SetSrc(), reads);
        if (!e.SetDest().IsPseudoReg()) {
          self(self, e.SetDest(), reads);
        }
        return;
      }
      for (const RtlExpr& c : e.children) {
        self(self, c, reads);
      }
    };
    const auto& live_start_map = probe.sideband.basic_block_live_at_start;
    for (size_t k = 0; k < probe.rpo_blocks.size(); ++k) {
      absl::btree_map<int, BlockEntry> blk_entries;
      if (const auto it = live_start_map.find(static_cast<int>(k)); it != live_start_map.end()) {
        for (int r : it->second) {
          if (relevant_pseudos.contains(r)) {
            BlockEntry& be = blk_entries[r];
            be.block = k;
            be.live_start = true;
          }
        }
      }
      for (int r : all_live_end[k]) {
        if (relevant_pseudos.contains(r)) {
          BlockEntry& be = blk_entries[r];
          be.block = k;
          be.live_end = true;
        }
      }
      if (k < probe_blocks.size()) {
        for (size_t i = 0; i < probe_blocks[k].size(); ++i) {
          const RtlExpr& pat = probe_blocks[k][i].pattern;
          if (pat.op == RtlOp::kNote) {
            continue;
          }
          absl::btree_set<int> defs;
          NoteStores(pat, [&](const RtlExpr& dest, const RtlExpr&) {
            if (const RtlExpr* u = UnwrapNoteStoresDest(dest);
                u != nullptr && u->IsPseudoReg() && relevant_pseudos.contains(u->RegNo())) {
              defs.insert(u->RegNo());
            }
          });
          absl::btree_set<int> reads;
          collect_reads(collect_reads, pat, &reads);
          for (int r : defs) {
            BlockEntry& be = blk_entries[r];
            be.block = k;
            be.events.push_back(Event{.idx = i, .is_def = true, .is_read = reads.contains(r)});
          }
          for (int r : reads) {
            if (defs.contains(r)) {
              continue;
            }
            BlockEntry& be = blk_entries[r];
            be.block = k;
            be.events.push_back(Event{.idx = i, .is_def = false, .is_read = true});
          }
        }
      }
      for (auto& [r, entry] : blk_entries) {
        idx.by_pseudo[r].push_back(std::move(entry));
      }
    }
    return idx;
  }

  bool AreDisjoint(int p, int q) const {
    const auto pit = by_pseudo.find(p);
    const auto qit = by_pseudo.find(q);
    if (pit == by_pseudo.end() || qit == by_pseudo.end()) {
      return true;
    }
    const auto& pb = pit->second;
    const auto& qb = qit->second;
    size_t i = 0;
    size_t j = 0;
    while (i < pb.size() && j < qb.size()) {
      if (pb[i].block < qb[j].block) {
        ++i;
        continue;
      }
      if (qb[j].block < pb[i].block) {
        ++j;
        continue;
      }
      const BlockEntry& ep = pb[i++];
      const BlockEntry& eq = qb[j++];
      if ((ep.live_start && eq.live_start) || (ep.live_end && eq.live_end)) {
        return false;
      }
      bool lp = ep.live_end;
      bool lq = eq.live_end;
      size_t ip = ep.events.size();
      size_t iq = eq.events.size();
      while (ip > 0 || iq > 0) {
        size_t cur_idx = 0;
        if (ip > 0 && iq > 0) {
          cur_idx = std::max(ep.events[ip - 1].idx, eq.events[iq - 1].idx);
        } else if (ip > 0) {
          cur_idx = ep.events[ip - 1].idx;
        } else {
          cur_idx = eq.events[iq - 1].idx;
        }
        bool def_p = false, read_p = false;
        if (ip > 0 && ep.events[ip - 1].idx == cur_idx) {
          def_p = ep.events[ip - 1].is_def;
          read_p = ep.events[ip - 1].is_read;
          --ip;
        }
        bool def_q = false, read_q = false;
        if (iq > 0 && eq.events[iq - 1].idx == cur_idx) {
          def_q = eq.events[iq - 1].is_def;
          read_q = eq.events[iq - 1].is_read;
          --iq;
        }
        if ((def_p && lq) || (def_q && lp)) {
          return false;
        }
        lp = (lp && !def_p) || read_p;
        lq = (lq && !def_q) || read_q;
        if (lp && lq) {
          return false;
        }
      }
    }
    return true;
  }
};

// Mirrors `sched.c:2469-2549` (`birthing_insn_p`, `adjust_priority`): when
// post-reload `sched2` (`reload_completed == 1`, `birthing_insn_p == 0`) left a
// block in an order that is unachievable under `sched1` (`reload_completed == 0`)
// solely because one or more lifted single-def local pseudos `p`
// (`reg_n_sets[p] == 1`, `birthing_insn_p == 1`) get promoted to `max_priority`
// ahead of competing insns, finds an inclusion-minimal subset of such pseudos
// whose hard register `hr` already has `reg_n_sets[hr] >= 1` (so demoting
// `p -> hr` raises `reg_n_sets[hr] >= 2` and clears `birthing_insn_p`) that
// restores `sched_model::IsAchievable(kSched1)` while preserving zero
// `local_alloc_model` mismatches and `global_alloc_model` preferences.
struct Sched1BaseConflictProfile {
  bool block_has_call = false;
  bool has_call_artifact_edge = false;
  bool has_prefix_flow_links = false;
  bool has_sched_group = false;
  bool has_pending_flush = false;
  bool has_unpaired_libcall = false;
  bool has_expanded_libcall = false;
  bool expanded_include_disjoint = false;
  size_t expanded_size = 0;
  std::vector<int> base_expanded_sched_order;
  absl::btree_set<int> pseudos_with_reg_equal;
  absl::btree_set<int> known_value_pseudos;
  absl::btree_set<int> first_conflict_pseudos;
  sched_model::DepGraph base_graph;
  sched_model::detail::ForcedReplayResult base_replay;
  std::optional<sched_model::DepGraph> base_nocap_graph;
  std::optional<sched_model::detail::ForcedReplayResult> base_nocap_replay;
  std::optional<sched_model::detail::ForcedReplayResult> base_unexp_replay;
  std::optional<sched_model::detail::ForcedReplayResult> base_unexp_nocap_replay;

  bool MustBypassForcedReplayFilter() const {
    return has_call_artifact_edge || has_prefix_flow_links || has_sched_group ||
           has_unpaired_libcall;
  }
};

// Verifies that rewriting `src_reg -> [dst_lo, dst_hi]` in `sched_block`
// preserves the exact `REG_DEAD` / `REG_UNUSED` note set that
// `ReconstructRtlLiveness(update_reg_notes = true)` (`flow.c:2182`) computes:
// returns false if `[dst_lo, dst_hi]` includes fixed `$argp`/`$sp`/`$fp`, if
// any `src_reg` occurrence has a mismatched hard-reg word span, if any insn
// mentions both `src_reg` and `[dst_lo, dst_hi]` (e.g., RMW `(set dst (op src))`
// where `REG_DEAD` disappears), or if either range is live immediately after an
// insn referencing the other.
bool RewritePreservesSchedBlockRegDead(absl::Span<const sched_model::Insn> sched_block,
                                       const absl::btree_set<int>& live_at_end, int src_reg,
                                       int dst_lo, int dst_hi, const MipsTargetConfig& mips_cfg) {
  if (dst_lo < kFirstPseudoRegister &&
      (dst_lo <= kArgPointerRegnum ||
       (dst_lo <= kFramePointerRegno && dst_hi >= kStackPointerRegno))) {
    return false;
  }
  const int expected_dst_span = dst_hi - dst_lo + 1;
  bool span_mismatch = false;
  auto touches_reg = [&](const RtlExpr& expr, int lo, int hi, bool check_src_span) -> bool {
    bool hit = false;
    expr.Visit([&](const RtlExpr& e) {
      if (span_mismatch || !e.IsReg()) return;
      const int r = e.RegNo();
      if (r >= kFirstPseudoRegister) {
        if (r >= lo && r <= hi) {
          hit = true;
          if (check_src_span && dst_lo < kFirstPseudoRegister &&
              HardRegnoNregs(dst_lo, {e.mode, e.raw_mode}, mips_cfg) != expected_dst_span) {
            span_mismatch = true;
          }
        }
      } else if (r >= 0) {
        const int nw = HardRegnoNregs(r, {e.mode, e.raw_mode}, mips_cfg);
        if (r <= hi && r + nw - 1 >= lo) hit = true;
      }
    });
    return hit;
  };
  auto is_pure_full_def = [&](const RtlExpr& pat, int lo, int hi) -> bool {
    if (!pat.IsSet() || !pat.SetDest().IsReg() || pat.SetDest().IsArgPointerReg()) {
      return false;
    }
    const RtlExpr& d = pat.SetDest();
    const int r = d.RegNo();
    const int d_hi = (r >= kFirstPseudoRegister)
                         ? r
                         : (r + HardRegnoNregs(r, {d.mode, d.raw_mode}, mips_cfg) - 1);
    return r <= lo && d_hi >= hi && !touches_reg(pat.SetSrc(), lo, hi, /*check_src_span=*/false);
  };
  bool src_live = live_at_end.contains(src_reg);
  bool dst_live = false;
  for (int w = dst_lo; w <= dst_hi; ++w) {
    if (live_at_end.contains(w)) {
      dst_live = true;
      break;
    }
  }
  for (size_t rev = sched_block.size(); rev > 0; --rev) {
    const RtlPatternAndNotes& pn = sched_block[rev - 1].pn;
    bool src_here = touches_reg(pn.pattern, src_reg, src_reg, /*check_src_span=*/true);
    bool dst_here = touches_reg(pn.pattern, dst_lo, dst_hi, /*check_src_span=*/false);
    for (const RtlRegNote& note : pn.reg_notes) {
      if (touches_reg(note.datum, src_reg, src_reg, /*check_src_span=*/true)) src_here = true;
      if (!dst_here && touches_reg(note.datum, dst_lo, dst_hi, /*check_src_span=*/false)) {
        dst_here = true;
      }
    }
    for (const RtlExpr& fu : pn.call_fusage) {
      if (touches_reg(fu, src_reg, src_reg, /*check_src_span=*/true)) src_here = true;
      if (!dst_here && touches_reg(fu, dst_lo, dst_hi, /*check_src_span=*/false)) {
        dst_here = true;
      }
    }
    if (span_mismatch || (src_here && dst_here) || (src_here && dst_live) ||
        (dst_here && src_live)) {
      return false;
    }
    if (is_pure_full_def(pn.pattern, src_reg, src_reg)) {
      src_live = false;
    } else if (src_here) {
      src_live = true;
    }
    if (is_pure_full_def(pn.pattern, dst_lo, dst_hi)) {
      dst_live = false;
    } else if (dst_here) {
      dst_live = true;
    }
  }
  return true;
}

void UpdateTrialRegKnownFacts(sched_model::RegFacts* trial_facts, int target_reg, int old_nsets,
                              int drop_reg = -1) {
  if (drop_reg >= 0) {
    trial_facts->reg_known_value.erase(drop_reg);
    trial_facts->reg_known_equiv_p.erase(drop_reg);
    for (auto it = trial_facts->reg_known_value.begin();
         it != trial_facts->reg_known_value.end();) {
      bool refs_drop = false;
      it->second.Visit([&](const RtlExpr& e) {
        if (e.IsPseudoReg() && e.RegNo() == drop_reg) {
          refs_drop = true;
        }
      });
      if (refs_drop) {
        trial_facts->reg_known_equiv_p.erase(it->first);
        it = trial_facts->reg_known_value.erase(it);
      } else {
        ++it;
      }
    }
  }
  const auto nit = trial_facts->reg_n_sets.find(target_reg);
  const int new_nsets = (nit != trial_facts->reg_n_sets.end()) ? nit->second : 0;
  if (old_nsets == 1 && new_nsets != 1) {
    trial_facts->reg_known_value.erase(target_reg);
    trial_facts->reg_known_equiv_p.erase(target_reg);
  }
}

bool SameForcedReplayConflict(const sched_model::detail::ForcedReplayResult& a,
                              const sched_model::detail::ForcedReplayResult& b) {
  return a.had_conflict && b.had_conflict && a.first_conflict_target == b.first_conflict_target &&
         a.first_conflict_competitor == b.first_conflict_competitor;
}

bool SameForcedReplayConstraints(const sched_model::detail::ForcedReplayResult& a,
                                 const sched_model::detail::ForcedReplayResult& b) {
  if (a.had_conflict != b.had_conflict || a.constraints.size() != b.constraints.size()) {
    return false;
  }
  for (size_t i = 0; i < a.constraints.size(); ++i) {
    if (a.constraints[i].must_have_greater_luid != b.constraints[i].must_have_greater_luid ||
        a.constraints[i].than != b.constraints[i].than) {
      return false;
    }
  }
  return true;
}

// Returns true iff any `sched.c:1704` (`sched_analyze_1`) post-call
// anti-dependence artifact edge (`IsPureSched1704CallArtifactEdge`) in `g`
// could affect `replay` at or before `t = replay.first_conflict_target` under
// relaxing any subset `S` of pure `sched.c:1704` edges (including moving `v`
// before `c` in `EnqueueCallBugRelaxations`, `sched_model.cc:6256-6274`).
//
// Because GCC 2.7.2 schedules backward (`n - 1` down to `0`) and `priority()`
// (`sched.c:1424-1500`) propagates forward along `LOG_LINKS` (`c -> v -> u`),
// `replay` through `cursor == t` is strictly invariant under every subset `S`
// when ALL four conditions hold:
//   1. `replay.had_conflict` with `t = replay.first_conflict_target`, every
//      artifact target `v < t`, and every artifact call `c < t` (and
//      `c < replay.last_tail`), so `last_scheduled_insn_` during `[n - 1, t]`
//      is always `> t` and never in `art_targets`.
//   2. No artifact target `v` nor any non-artifact ancestor `m` with
//      `c < m <= v` touches a `MEM` operand or a pseudo with
//      `reg_n_calls_crossed == 0` (`sched.c:2182-2244` `sched_before_next_call`),
//      so moving `v` (and `m`) before `c` creates zero new edges in `Analyze`,
//      AND every such `m` / `v` has a non-artifact consumer `<= t` (so its
//      changed `luid` never enters `ready`/`insn_queue` during `[n - 1, t]`).
//   3. Every artifact call `c` has at least one non-artifact consumer `<= t`
//      (so `insn_ref_count_[c] >= 1` throughout `[n - 1, t]`).
//   4. Comparing exact forward `ComputePriority` (`sched.c:1424-1500`) on `g`
//      (`pri_full`) vs `g \ A` (`pri_no_art`), every node `y` with
//      `pri_full[y] != pri_no_art[y]` satisfies `y < t` AND has at least one
//      non-artifact consumer `<= t` (so no priority-altered node — including
//      any leaf entering `ready` at `clock == 0` or any descendant `u >= t` —
//      can ever enter `ready`/`insn_queue` during `[n - 1, t]`).
bool CallArtifactMayAffectReplay(absl::Span<const sched_model::Insn> blk,
                                 const sched_model::DepGraph& g,
                                 const sched_model::detail::ForcedReplayResult& replay,
                                 const sched_model::RegFacts& facts,
                                 const sched_model::MachineModel& mm) {
  const int n = static_cast<int>(blk.size());
  // Collect all `sched.c:1704` pure call-artifact edges `(c -> v)` in `g`.
  std::vector<std::pair<int, int>> all_art_edges;
  for (int cons = 0; cons < n; ++cons) {
    for (const sched_model::Link& l : g.log_links[static_cast<size_t>(cons)]) {
      if (sched_model::detail::IsPureSched1704CallArtifactEdge(blk, g, l.target, cons, mm)) {
        all_art_edges.emplace_back(l.target, cons);
      }
    }
  }
  if (all_art_edges.empty()) {
    return false;
  }
  const int t = replay.first_conflict_target;
  if (!replay.had_conflict || t < 0 || t >= n ||
      (t + 1 < n && g.sched_group_p[static_cast<size_t>(t + 1)])) {
    return true;
  }

  // Filter to relaxable artifact edges `R`: an artifact edge `(c -> v)` cannot
  // be relaxed (`extra_edges.insert({v, c})`) if `v` is already reachable from
  // `c` via non-artifact edges `g \ A` (moving `v` before `c` would cycle).
  auto contains_edge = [](const std::vector<std::pair<int, int>>& edges, int u, int v) -> bool {
    for (const auto& [eu, ev] : edges) {
      if (eu == u && ev == v) return true;
    }
    return false;
  };
  absl::btree_set<int> distinct_calls;
  for (const auto& [c, v] : all_art_edges) {
    distinct_calls.insert(c);
  }
  std::vector<std::pair<int, int>> relaxable_edges;
  for (int c : distinct_calls) {
    std::vector<uint8_t> reach_from_c(static_cast<size_t>(n), 0);
    reach_from_c[static_cast<size_t>(c)] = 1;
    for (int cons = c + 1; cons < n; ++cons) {
      for (const sched_model::Link& l : g.log_links[static_cast<size_t>(cons)]) {
        if (l.target >= c && l.target < cons && reach_from_c[static_cast<size_t>(l.target)] != 0 &&
            !contains_edge(all_art_edges, l.target, cons)) {
          reach_from_c[static_cast<size_t>(cons)] = 1;
          break;
        }
      }
    }
    for (const auto& [ec, ev] : all_art_edges) {
      if (ec == c && reach_from_c[static_cast<size_t>(ev)] == 0) {
        relaxable_edges.emplace_back(ec, ev);
      }
    }
  }
  if (relaxable_edges.empty()) {
    return false;
  }

  std::vector<uint8_t> is_art_call(static_cast<size_t>(n), 0);
  std::vector<uint8_t> is_art_target(static_cast<size_t>(n), 0);
  std::vector<int> min_art_call_for_target(static_cast<size_t>(n), n);
  for (const auto& [c, v] : relaxable_edges) {
    is_art_call[static_cast<size_t>(c)] = 1;
    is_art_target[static_cast<size_t>(v)] = 1;
    min_art_call_for_target[static_cast<size_t>(v)] =
        std::min(min_art_call_for_target[static_cast<size_t>(v)], c);
  }
  for (int i = 0; i < n; ++i) {
    if (is_art_target[static_cast<size_t>(i)] != 0 && i >= t) {
      return true;
    }
    if (is_art_call[static_cast<size_t>(i)] != 0 &&
        (i >= t || (replay.last_tail >= 0 && i >= replay.last_tail))) {
      return true;
    }
  }

  // Condition 2: propagate `min_art_call_for_target` backward along `g \ R` so
  // every insn `m` (`min_art_call < m <= v`) that could be pulled ahead of `c`
  // is identified. Any `m` with a `MEM` operand could shift pending-memory
  // flushes; any `m` with a `calls_crossed == 0` pseudo could synthesize
  // `(m -> c, kAnti)` via `AddSchedBeforeNextCall` (`sched.c:2182-2244`), which
  // we model soundly by adding `(m -> c)` into `pri_hi` below.
  std::vector<int> ancestor_min_call = min_art_call_for_target;
  for (int cons = n - 1; cons >= 0; --cons) {
    const int mc = ancestor_min_call[static_cast<size_t>(cons)];
    if (mc >= n) {
      continue;
    }
    for (const sched_model::Link& l : g.log_links[static_cast<size_t>(cons)]) {
      if (l.target < 0 || l.target >= cons || contains_edge(relaxable_edges, l.target, cons)) {
        continue;
      }
      if (l.target > mc) {
        ancestor_min_call[static_cast<size_t>(l.target)] =
            std::min(ancestor_min_call[static_cast<size_t>(l.target)], mc);
      }
    }
  }
  std::vector<std::pair<int, int>> possible_rev_call_edges;
  for (int i = 0; i < n; ++i) {
    const int mc = ancestor_min_call[static_cast<size_t>(i)];
    if (mc >= i) {
      continue;
    }
    bool has_mem = false;
    bool has_non_call_crossing_pseudo = false;
    blk[static_cast<size_t>(i)].pn.pattern.Visit([&](const RtlExpr& e) {
      if (e.op == RtlOp::kMem) {
        has_mem = true;
      } else if (e.IsPseudoReg()) {
        const auto it = facts.reg_n_calls_crossed.find(e.RegNo());
        if (it == facts.reg_n_calls_crossed.end() || it->second == 0) {
          has_non_call_crossing_pseudo = true;
        }
      }
    });
    if (has_mem || !blk[static_cast<size_t>(i)].prefix_flow_links.empty() ||
        g.sched_group_p[static_cast<size_t>(i)] ||
        (i + 1 < n && g.sched_group_p[static_cast<size_t>(i + 1)])) {
      return true;
    }
    if (has_non_call_crossing_pseudo) {
      for (int c : distinct_calls) {
        if (c >= mc && c < i && is_art_call[static_cast<size_t>(c)] != 0) {
          possible_rev_call_edges.emplace_back(i, c);
        }
      }
    }
  }

  // Exact forward `ComputePriority` (`sched.c:1424-1500`):
  // - `pri_lo`: priority on `g \ R` (exact lower bound across all `S <= R`).
  // - `pri_hi`: priority on `g` plus any `AddSchedBeforeNextCall` reverse edges
  //   `(m -> c, kAnti)` from hoisted `calls_crossed == 0` ancestors (exact upper
  //   bound across all `S <= R`).
  std::vector<uint8_t> recognized(static_cast<size_t>(n), 0);
  std::vector<int> ready_cost(static_cast<size_t>(n), 1);
  for (int i = 0; i < n; ++i) {
    recognized[static_cast<size_t>(i)] = mm.IsRecognized(blk[static_cast<size_t>(i)].pn) ? 1 : 0;
    ready_cost[static_cast<size_t>(i)] =
        recognized[static_cast<size_t>(i)] != 0
            ? std::max(1, mm.ResultReadyCost(blk[static_cast<size_t>(i)].pn,
                                             sched_model::Phase::kSched1))
            : 1;
  }
  std::vector<uint8_t> has_non_art_cons_le_t(static_cast<size_t>(n), 0);
  std::vector<int> pri_lo(static_cast<size_t>(n), 1);
  std::vector<int> pri_hi(static_cast<size_t>(n), 1);
  for (int cons = 0; cons < n; ++cons) {
    int plo = 1;
    int phi = 1;
    for (const sched_model::Link& l : g.log_links[static_cast<size_t>(cons)]) {
      if (l.target < 0 || l.target >= cons) {
        continue;
      }
      const int cost =
          (recognized[static_cast<size_t>(cons)] == 0 || l.kind != sched_model::DepKind::kTrue)
              ? 1
              : ready_cost[static_cast<size_t>(l.target)];
      phi = std::max(phi, pri_hi[static_cast<size_t>(l.target)] + cost - 1);
      if (!contains_edge(relaxable_edges, l.target, cons)) {
        plo = std::max(plo, pri_lo[static_cast<size_t>(l.target)] + cost - 1);
        if (cons <= t) {
          has_non_art_cons_le_t[static_cast<size_t>(l.target)] = 1;
        }
      }
    }
    pri_lo[static_cast<size_t>(cons)] = plo;
    pri_hi[static_cast<size_t>(cons)] = phi;
  }
  if (!possible_rev_call_edges.empty()) {
    bool converged = false;
    for (int iter = 0; iter <= static_cast<int>(distinct_calls.size()) + 1; ++iter) {
      bool changed = false;
      for (const auto& [m_idx, c_idx] : possible_rev_call_edges) {
        if (pri_hi[static_cast<size_t>(m_idx)] > pri_hi[static_cast<size_t>(c_idx)]) {
          pri_hi[static_cast<size_t>(c_idx)] = pri_hi[static_cast<size_t>(m_idx)];
          changed = true;
        }
      }
      if (!changed) {
        converged = true;
        break;
      }
      for (int cons = 0; cons < n; ++cons) {
        int phi = pri_hi[static_cast<size_t>(cons)];
        for (const sched_model::Link& l : g.log_links[static_cast<size_t>(cons)]) {
          if (l.target < 0 || l.target >= cons) continue;
          const int cost =
              (recognized[static_cast<size_t>(cons)] == 0 || l.kind != sched_model::DepKind::kTrue)
                  ? 1
                  : ready_cost[static_cast<size_t>(l.target)];
          phi = std::max(phi, pri_hi[static_cast<size_t>(l.target)] + cost - 1);
        }
        pri_hi[static_cast<size_t>(cons)] = phi;
      }
    }
    if (!converged) {
      return true;
    }
  }

  for (int i = 0; i < n; ++i) {
    if (is_art_call[static_cast<size_t>(i)] != 0 &&
        has_non_art_cons_le_t[static_cast<size_t>(i)] == 0) {
      return true;
    }
    if (ancestor_min_call[static_cast<size_t>(i)] < i &&
        has_non_art_cons_le_t[static_cast<size_t>(i)] == 0) {
      return true;
    }
    if (pri_hi[static_cast<size_t>(i)] != pri_lo[static_cast<size_t>(i)] &&
        (i >= t || has_non_art_cons_le_t[static_cast<size_t>(i)] == 0)) {
      return true;
    }
  }
  return false;
}

Sched1BaseConflictProfile BuildSched1BaseConflictProfile(
    absl::Span<const sched_model::Insn> sched_block, const sched_model::RegFacts& facts,
    const sched_model::MachineModel& mm, const absl::btree_set<int>& live_at_end) {
  Sched1BaseConflictProfile prof;
  int mem_ops = 0;
  int libcall_count = 0;
  int retval_count = 0;
  for (const sched_model::Insn& insn : sched_block) {
    if (insn.kind == sched_model::Insn::Kind::kCall) {
      prof.block_has_call = true;
    }
    if (!insn.prefix_flow_links.empty()) {
      prof.has_prefix_flow_links = true;
    }
    insn.pn.pattern.Visit([&](const RtlExpr& e) {
      if (e.op == RtlOp::kMem) ++mem_ops;
    });
    for (const RtlRegNote& note : insn.pn.reg_notes) {
      if (note.kind == RtlMachineMode::kRegLibcall) {
        ++libcall_count;
      } else if (note.kind == RtlMachineMode::kRegRetval) {
        ++retval_count;
      } else if (note.kind == RtlMachineMode::kRegEqual && insn.pn.pattern.IsSet() &&
                 insn.pn.pattern.SetDest().IsPseudoReg()) {
        prof.pseudos_with_reg_equal.insert(insn.pn.pattern.SetDest().RegNo());
      }
    }
  }
  for (int r : facts.reg_known_equiv_p) {
    prof.known_value_pseudos.insert(r);
  }
  for (const auto& [r, expr] : facts.reg_known_value) {
    prof.known_value_pseudos.insert(r);
    expr.Visit([&](const RtlExpr& e) {
      if (e.IsPseudoReg()) {
        prof.known_value_pseudos.insert(e.RegNo());
      }
    });
  }
  prof.has_unpaired_libcall = (libcall_count > retval_count);
  prof.has_pending_flush = (mem_ops > 32);
  if (prof.has_prefix_flow_links) {
    return prof;
  }

  std::vector<sched_model::Insn> exp_blk;
  sched_model::RegFacts exp_facts;
  std::vector<int> exp_to_orig;
  bool did_expand = false;
  bool expand_disjoint = false;
  if (prof.has_unpaired_libcall) {
    if (sched_model::detail::TryExpandUnpairedNoConflictRetvalForSched1(
            sched_block, facts, &exp_blk, &exp_facts, &exp_to_orig,
            /*include_disjoint_extends=*/false)) {
      did_expand = true;
    } else if (sched_model::detail::TryExpandUnpairedNoConflictRetvalForSched1(
                   sched_block, facts, &exp_blk, &exp_facts, &exp_to_orig,
                   /*include_disjoint_extends=*/true)) {
      did_expand = true;
      expand_disjoint = true;
    }
  }
  const absl::Span<const sched_model::Insn> eval_blk =
      did_expand ? absl::MakeConstSpan(exp_blk) : sched_block;
  const sched_model::RegFacts& eval_facts = did_expand ? exp_facts : facts;

  prof.base_graph = sched_model::Analyze(eval_blk, eval_facts, mm, sched_model::Phase::kSched1);
  prof.has_sched_group = std::any_of(prof.base_graph.sched_group_p.begin(),
                                     prof.base_graph.sched_group_p.end(), [](bool v) { return v; });
  if (prof.has_sched_group) {
    return prof;
  }
  prof.base_replay = sched_model::detail::RunForcedReplay(eval_blk, prof.base_graph, eval_facts, mm,
                                                          sched_model::Phase::kSched1, live_at_end,
                                                          /*continue_on_conflict=*/false);
  if (prof.block_has_call &&
      CallArtifactMayAffectReplay(eval_blk, prof.base_graph, prof.base_replay, eval_facts, mm)) {
    prof.has_call_artifact_edge = true;
    return prof;
  }
  if (prof.has_pending_flush) {
    prof.base_nocap_graph = sched_model::detail::AnalyzeWithoutPendingListFlushCap(
        eval_blk, eval_facts, mm, sched_model::Phase::kSched1);
    if (std::any_of(prof.base_nocap_graph->sched_group_p.begin(),
                    prof.base_nocap_graph->sched_group_p.end(), [](bool v) { return v; })) {
      prof.has_sched_group = true;
      return prof;
    }
    prof.base_nocap_replay = sched_model::detail::RunForcedReplay(
        eval_blk, *prof.base_nocap_graph, eval_facts, mm, sched_model::Phase::kSched1, live_at_end,
        /*continue_on_conflict=*/false);
    if (prof.block_has_call &&
        CallArtifactMayAffectReplay(eval_blk, *prof.base_nocap_graph, *prof.base_nocap_replay,
                                    eval_facts, mm)) {
      prof.has_call_artifact_edge = true;
      return prof;
    }
  }
  if (did_expand) {
    prof.has_expanded_libcall = true;
    prof.expanded_include_disjoint = expand_disjoint;
    prof.has_unpaired_libcall = false;
    prof.expanded_size = exp_blk.size();
    prof.base_expanded_sched_order =
        sched_model::Schedule(eval_blk, prof.base_graph, eval_facts, mm,
                              sched_model::Phase::kSched1, live_at_end)
            .order;
    if (expand_disjoint) {
      const sched_model::DepGraph ug =
          sched_model::Analyze(sched_block, facts, mm, sched_model::Phase::kSched1);
      prof.base_unexp_replay = sched_model::detail::RunForcedReplay(
          sched_block, ug, facts, mm, sched_model::Phase::kSched1, live_at_end,
          /*continue_on_conflict=*/false);
      if (prof.block_has_call &&
          CallArtifactMayAffectReplay(sched_block, ug, *prof.base_unexp_replay, facts, mm)) {
        prof.has_call_artifact_edge = true;
        return prof;
      }
      if (prof.has_pending_flush) {
        const sched_model::DepGraph ung = sched_model::detail::AnalyzeWithoutPendingListFlushCap(
            sched_block, facts, mm, sched_model::Phase::kSched1);
        prof.base_unexp_nocap_replay = sched_model::detail::RunForcedReplay(
            sched_block, ung, facts, mm, sched_model::Phase::kSched1, live_at_end,
            /*continue_on_conflict=*/false);
        if (prof.block_has_call &&
            CallArtifactMayAffectReplay(sched_block, ung, *prof.base_unexp_nocap_replay, facts,
                                        mm)) {
          prof.has_call_artifact_edge = true;
          return prof;
        }
      }
    }
  }
  if (prof.base_replay.had_conflict && !prof.MustBypassForcedReplayFilter()) {
    for (int idx :
         {prof.base_replay.first_conflict_target, prof.base_replay.first_conflict_competitor}) {
      if (idx >= 0 && static_cast<size_t>(idx) < eval_blk.size()) {
        eval_blk[static_cast<size_t>(idx)].pn.pattern.Visit([&](const RtlExpr& e) {
          if (e.IsPseudoReg()) {
            prof.first_conflict_pseudos.insert(e.RegNo());
          }
        });
      }
    }
  }
  return prof;
}

bool ExternalCandidateMayResolveSched1Conflict(const Sched1BaseConflictProfile& prof,
                                               absl::Span<const sched_model::Insn> sched_block,
                                               int p, int q, bool changes_call_crossed,
                                               const sched_model::RegFacts& trial_facts,
                                               const sched_model::MachineModel& mm,
                                               const absl::btree_set<int>& live_at_end) {
  if (prof.MustBypassForcedReplayFilter() || prof.has_expanded_libcall || changes_call_crossed ||
      prof.pseudos_with_reg_equal.contains(p) || prof.known_value_pseudos.contains(p) ||
      prof.known_value_pseudos.contains(q)) {
    return true;
  }
  // `sched_model::Analyze` does not read `reg_n_sets` (only `BirthingInsnP`
  // during `RunForcedReplay` / `Schedule` does), and `!changes_call_crossed`
  // leaves `reg_n_calls_crossed` and every insn identical, so `prof.base_graph`
  // and `*prof.base_nocap_graph` are exact for `trial_facts`.
  const sched_model::detail::ForcedReplayResult trial_replay = sched_model::detail::RunForcedReplay(
      sched_block, prof.base_graph, trial_facts, mm, sched_model::Phase::kSched1, live_at_end,
      /*continue_on_conflict=*/false);
  const bool same_cap = prof.base_replay.had_conflict
                            ? SameForcedReplayConflict(prof.base_replay, trial_replay)
                            : SameForcedReplayConstraints(prof.base_replay, trial_replay);
  if (!same_cap) {
    return true;
  }
  if (!prof.has_pending_flush) {
    return false;
  }
  const sched_model::detail::ForcedReplayResult trial_nocap = sched_model::detail::RunForcedReplay(
      sched_block, *prof.base_nocap_graph, trial_facts, mm, sched_model::Phase::kSched1,
      live_at_end, /*continue_on_conflict=*/false);
  const bool same_nocap = prof.base_nocap_replay->had_conflict
                              ? SameForcedReplayConflict(*prof.base_nocap_replay, trial_nocap)
                              : SameForcedReplayConstraints(*prof.base_nocap_replay, trial_nocap);
  return !same_nocap;
}

bool PreservesExpandedRealInsnOrder(absl::Span<const int> order, absl::Span<const int> exp_to_orig,
                                    size_t orig_block_size) {
  if (order.size() != exp_to_orig.size()) {
    return false;
  }
  int next_real = 0;
  for (int idx : order) {
    if (idx < 0 || static_cast<size_t>(idx) >= exp_to_orig.size()) {
      return false;
    }
    const int orig = exp_to_orig[static_cast<size_t>(idx)];
    if (orig >= 0 && orig != next_real++) {
      return false;
    }
  }
  return next_real == static_cast<int>(orig_block_size);
}

// Checks whether a trial rewrite of an expanded `REG_RETVAL` block can satisfy
// `sched_model::IsAchievable`'s shifted-synthetic-order paths
// (`sched_model.cc:9068-9104`) even when `RunForcedReplay` hit the same hard
// conflict as `prof.base_replay`: returns true if `trial_order` preserves every
// real insn in order, if the hard conflict touches a synthetic insn, if `(t, c)`
// is not inverted in `prof.base_expanded_sched_order`, if `trial_order` differs
// from `prof.base_expanded_sched_order`, or if `t`, `c`, or any synthetic
// `REG_RETVAL` insn changed its dep edges.
bool ExpandedTrialMayResolveSched1Conflict(
    const Sched1BaseConflictProfile& prof, absl::Span<const int> trial_order,
    absl::Span<const int> exp_to_orig, size_t orig_block_size,
    const sched_model::detail::ForcedReplayResult& trial_replay,
    const sched_model::DepGraph& trial_graph) {
  if (PreservesExpandedRealInsnOrder(trial_order, exp_to_orig, orig_block_size) ||
      !trial_replay.had_conflict) {
    return true;
  }
  const int n = static_cast<int>(exp_to_orig.size());
  const int t = trial_replay.first_conflict_target;
  const int c = trial_replay.first_conflict_competitor;
  if (t < 0 || t >= n || c < 0 || c >= n || exp_to_orig[static_cast<size_t>(t)] < 0 ||
      exp_to_orig[static_cast<size_t>(c)] < 0 || trial_order.size() != static_cast<size_t>(n) ||
      prof.base_expanded_sched_order.size() != static_cast<size_t>(n) ||
      prof.base_graph.log_links.size() != static_cast<size_t>(n) ||
      trial_graph.log_links.size() != static_cast<size_t>(n)) {
    return true;
  }
  if (!std::equal(trial_order.begin(), trial_order.end(), prof.base_expanded_sched_order.begin(),
                  prof.base_expanded_sched_order.end())) {
    return true;
  }
  int base_pos_t = -1;
  int base_pos_c = -1;
  for (int pos = 0; pos < n; ++pos) {
    const int bi = prof.base_expanded_sched_order[static_cast<size_t>(pos)];
    if (bi == t) base_pos_t = pos;
    if (bi == c) base_pos_c = pos;
  }
  // `RunForcedReplay` schedules backward from `n - 1` down to `0` (`c < t`),
  // while `Schedule` reverses into forward order `base_expanded_sched_order`,
  // so `(t, c)` is inverted iff `(t < c) != (base_pos_t < base_pos_c)`.
  const bool pair_inverted_in_base = ((t < c) != (base_pos_t < base_pos_c));
  if (base_pos_t < 0 || base_pos_c < 0 || !pair_inverted_in_base) {
    return true;
  }
  auto same_links = [](const std::vector<sched_model::Link>& a,
                       const std::vector<sched_model::Link>& b) -> bool {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
      if (a[i].target != b[i].target || a[i].kind != b[i].kind) return false;
    }
    return true;
  };
  if (!same_links(trial_graph.log_links[static_cast<size_t>(t)],
                  prof.base_graph.log_links[static_cast<size_t>(t)]) ||
      !same_links(trial_graph.log_links[static_cast<size_t>(c)],
                  prof.base_graph.log_links[static_cast<size_t>(c)])) {
    return true;
  }
  for (int s = 0; s < n; ++s) {
    if (exp_to_orig[static_cast<size_t>(s)] >= 0) continue;
    if (!same_links(trial_graph.log_links[static_cast<size_t>(s)],
                    prof.base_graph.log_links[static_cast<size_t>(s)])) {
      return true;
    }
  }
  return false;
}

bool InBlockCandidateMayResolveSched1Conflict(const Sched1BaseConflictProfile& prof,
                                              absl::Span<const sched_model::Insn> local_blk,
                                              const sched_model::RegFacts& trial_facts,
                                              const sched_model::MachineModel& mm,
                                              const absl::btree_set<int>& trial_live_end) {
  if (prof.MustBypassForcedReplayFilter()) {
    return true;
  }
  auto replay_changed = [](const sched_model::detail::ForcedReplayResult& base,
                           const sched_model::detail::ForcedReplayResult& trial) {
    if (!base.had_conflict) {
      return !SameForcedReplayConstraints(base, trial);
    }
    if (!trial.had_conflict) {
      return true;
    }
    return !SameForcedReplayConflict(base, trial);
  };
  std::vector<sched_model::Insn> exp_blk;
  sched_model::RegFacts exp_facts;
  std::vector<int> exp_to_orig;
  if (prof.has_expanded_libcall) {
    if (!sched_model::detail::TryExpandUnpairedNoConflictRetvalForSched1(
            local_blk, trial_facts, &exp_blk, &exp_facts, &exp_to_orig,
            prof.expanded_include_disjoint) ||
        exp_blk.size() != prof.expanded_size) {
      return true;
    }
    if (prof.expanded_include_disjoint && prof.base_unexp_replay.has_value()) {
      if (prof.block_has_call) {
        const sched_model::DepGraph ug =
            sched_model::Analyze(local_blk, trial_facts, mm, sched_model::Phase::kSched1);
        const sched_model::detail::ForcedReplayResult ur = sched_model::detail::RunForcedReplay(
            local_blk, ug, trial_facts, mm, sched_model::Phase::kSched1, trial_live_end,
            /*continue_on_conflict=*/false);
        if (replay_changed(*prof.base_unexp_replay, ur) ||
            CallArtifactMayAffectReplay(local_blk, ug, ur, trial_facts, mm)) {
          return true;
        }
        if (prof.has_pending_flush && prof.base_unexp_nocap_replay.has_value()) {
          const sched_model::DepGraph ung = sched_model::detail::AnalyzeWithoutPendingListFlushCap(
              local_blk, trial_facts, mm, sched_model::Phase::kSched1);
          const sched_model::detail::ForcedReplayResult unr = sched_model::detail::RunForcedReplay(
              local_blk, ung, trial_facts, mm, sched_model::Phase::kSched1, trial_live_end,
              /*continue_on_conflict=*/false);
          if (replay_changed(*prof.base_unexp_nocap_replay, unr) ||
              CallArtifactMayAffectReplay(local_blk, ung, unr, trial_facts, mm)) {
            return true;
          }
        }
      } else {
        const sched_model::detail::ForcedReplayResult ur =
            sched_model::detail::AnalyzeAndRunForcedReplayCached(
                local_blk, trial_facts, mm, sched_model::Phase::kSched1, trial_live_end,
                /*disable_pending_flush_cap=*/false);
        if (replay_changed(*prof.base_unexp_replay, ur)) {
          return true;
        }
        if (prof.has_pending_flush && prof.base_unexp_nocap_replay.has_value()) {
          const sched_model::detail::ForcedReplayResult unr =
              sched_model::detail::AnalyzeAndRunForcedReplayCached(
                  local_blk, trial_facts, mm, sched_model::Phase::kSched1, trial_live_end,
                  /*disable_pending_flush_cap=*/true);
          if (replay_changed(*prof.base_unexp_nocap_replay, unr)) {
            return true;
          }
        }
      }
    }
  }
  const absl::Span<const sched_model::Insn> eval_blk =
      prof.has_expanded_libcall ? absl::MakeConstSpan(exp_blk) : local_blk;
  const sched_model::RegFacts& eval_facts = prof.has_expanded_libcall ? exp_facts : trial_facts;

  if (!prof.has_expanded_libcall) {
    if (prof.block_has_call) {
      const sched_model::DepGraph trial_graph =
          sched_model::Analyze(eval_blk, eval_facts, mm, sched_model::Phase::kSched1);
      const sched_model::detail::ForcedReplayResult trial_replay =
          sched_model::detail::RunForcedReplay(eval_blk, trial_graph, eval_facts, mm,
                                               sched_model::Phase::kSched1, trial_live_end,
                                               /*continue_on_conflict=*/false);
      if (replay_changed(prof.base_replay, trial_replay) ||
          CallArtifactMayAffectReplay(eval_blk, trial_graph, trial_replay, eval_facts, mm)) {
        return true;
      }
      if (!prof.has_pending_flush) {
        return false;
      }
      const sched_model::DepGraph trial_nocap_graph =
          sched_model::detail::AnalyzeWithoutPendingListFlushCap(eval_blk, eval_facts, mm,
                                                                 sched_model::Phase::kSched1);
      const sched_model::detail::ForcedReplayResult trial_nocap =
          sched_model::detail::RunForcedReplay(eval_blk, trial_nocap_graph, eval_facts, mm,
                                               sched_model::Phase::kSched1, trial_live_end,
                                               /*continue_on_conflict=*/false);
      return replay_changed(*prof.base_nocap_replay, trial_nocap) ||
             CallArtifactMayAffectReplay(eval_blk, trial_nocap_graph, trial_nocap, eval_facts, mm);
    }
    const sched_model::detail::ForcedReplayResult trial_replay =
        sched_model::detail::AnalyzeAndRunForcedReplayCached(
            eval_blk, eval_facts, mm, sched_model::Phase::kSched1, trial_live_end,
            /*disable_pending_flush_cap=*/false);
    if (replay_changed(prof.base_replay, trial_replay)) {
      return true;
    }
    if (!prof.has_pending_flush) {
      return false;
    }
    const sched_model::detail::ForcedReplayResult trial_nocap =
        sched_model::detail::AnalyzeAndRunForcedReplayCached(
            eval_blk, eval_facts, mm, sched_model::Phase::kSched1, trial_live_end,
            /*disable_pending_flush_cap=*/true);
    return replay_changed(*prof.base_nocap_replay, trial_nocap);
  }

  const sched_model::DepGraph trial_graph =
      sched_model::Analyze(eval_blk, eval_facts, mm, sched_model::Phase::kSched1);
  const sched_model::detail::ForcedReplayResult trial_replay = sched_model::detail::RunForcedReplay(
      eval_blk, trial_graph, eval_facts, mm, sched_model::Phase::kSched1, trial_live_end,
      /*continue_on_conflict=*/false);
  if (replay_changed(prof.base_replay, trial_replay) ||
      (prof.block_has_call &&
       CallArtifactMayAffectReplay(eval_blk, trial_graph, trial_replay, eval_facts, mm))) {
    return true;
  }
  const sched_model::ScheduleResult trial_sr = sched_model::Schedule(
      eval_blk, trial_graph, eval_facts, mm, sched_model::Phase::kSched1, trial_live_end);
  if (ExpandedTrialMayResolveSched1Conflict(prof, trial_sr.order, exp_to_orig, local_blk.size(),
                                            trial_replay, trial_graph)) {
    return true;
  }
  if (!prof.has_pending_flush) {
    return false;
  }
  if (prof.block_has_call) {
    const sched_model::DepGraph trial_nocap_graph =
        sched_model::detail::AnalyzeWithoutPendingListFlushCap(eval_blk, eval_facts, mm,
                                                               sched_model::Phase::kSched1);
    const sched_model::detail::ForcedReplayResult trial_nocap =
        sched_model::detail::RunForcedReplay(eval_blk, trial_nocap_graph, eval_facts, mm,
                                             sched_model::Phase::kSched1, trial_live_end,
                                             /*continue_on_conflict=*/false);
    return replay_changed(*prof.base_nocap_replay, trial_nocap) ||
           CallArtifactMayAffectReplay(eval_blk, trial_nocap_graph, trial_nocap, eval_facts, mm);
  }
  const sched_model::detail::ForcedReplayResult trial_nocap =
      sched_model::detail::AnalyzeAndRunForcedReplayCached(
          eval_blk, eval_facts, mm, sched_model::Phase::kSched1, trial_live_end,
          /*disable_pending_flush_cap=*/true);
  return replay_changed(*prof.base_nocap_replay, trial_nocap);
}

absl::btree_map<int, int> TryRepairUnachievableSched1Block(size_t b,
                                                           const CompilationProfile& profile,
                                                           const MipsTargetConfig& mips_cfg,
                                                           bool gp64, bool fp64,
                                                           PreReloadSimView* view) {
  absl::btree_map<int, int> result;
  if (!mips_cfg.runs_sched1 || view->synthetic_spill_pseudos.empty() ||
      b >= view->sim_blocks.size() || b >= view->sim_cfg.rpo_blocks.size() ||
      view->sim_blocks[b].size() <= 1) {
    return result;
  }
  const LocalBlockEvalResult base_eval = EvaluateLocalBlockWithModel(b, mips_cfg, view);
  if (base_eval.total_mismatches != 0 || !base_eval.model.has_value() ||
      base_eval.forced_spill_qtys.empty()) {
    return result;
  }
  absl::btree_set<int> forced_spill_members;
  for (int fq : base_eval.forced_spill_qtys) {
    for (int mp : base_eval.model->qtys[fq].member_regs) {
      forced_spill_members.insert(mp);
    }
  }
  std::vector<std::vector<RtlPatternAndNotes>> probe_blocks = view->sim_blocks;
  ProjectCopy1ReversalOnBlockForSched1(view->sim_cfg.rpo_blocks[b], gp64, fp64, &probe_blocks[b]);
  const RtlControlFlowGraph probe = BuildPreAllocSched1ProbeCfg(
      view->sim_cfg, probe_blocks, /*extra_rewrite=*/{}, profile, /*update_reg_notes=*/true);
  if (b >= probe.rpo_blocks.size()) {
    return result;
  }
  const sched_model::MachineModel mm = sched_model::MachineModel::FromProfile(profile);
  const sched_model::RegFacts facts = sched_model::RegFacts::FromPrecomputedLiveness(probe);
  const sched_model::ParsedSchedRegion region =
      sched_model::ParseBlockForSchedModel(probe.rpo_blocks[b], b, sched_model::Phase::kSched1);
  if (!region.valid || region.has_mid_block_loop_barrier || region.sched_block.size() <= 1) {
    return result;
  }
  const absl::btree_set<int> live_at_end = CollectBlockLiveAtEnd(probe, b);
  if (sched_model::IsAchievable(region.sched_block, facts, mm, sched_model::Phase::kSched1,
                                live_at_end)) {
    return result;
  }

  struct Sched1DemoteCand {
    int regno = -1;
    int hr = -1;
    size_t sched_pos = 0;
  };
  std::vector<Sched1DemoteCand> raw_cands;
  absl::btree_set<int> seen_cands;
  auto collect_set_dest = [&](const RtlExpr& pat, size_t sched_pos) {
    auto try_set = [&](const RtlExpr& s) {
      if (!s.IsSet() || !s.SetDest().IsPseudoReg()) {
        return;
      }
      const int p = s.SetDest().RegNo();
      if (view->synthetic_spill_pseudos.contains(p) || seen_cands.contains(p)) {
        return;
      }
      const auto nset_p = facts.reg_n_sets.find(p);
      if (nset_p == facts.reg_n_sets.end() || nset_p->second != 1) {
        return;
      }
      const auto sit = view->summary.pseudo_summaries.find(p);
      if (sit == view->summary.pseudo_summaries.end() ||
          sit->second.blocks_referenced.size() != 1 ||
          view->summary.live_at_any_block_start.contains(p)) {
        return;
      }
      const auto rit = view->sim_cfg.sideband.reg_renumber.find(p);
      if (rit == view->sim_cfg.sideband.reg_renumber.end() || rit->second < 2 ||
          rit->second >= 64 || rit->second == kFramePointerRegno) {
        return;
      }
      const int hr = rit->second;
      const auto nset_hr = facts.reg_n_sets.find(hr);
      if (nset_hr == facts.reg_n_sets.end() || nset_hr->second < 1) {
        return;
      }
      const auto cc_it = view->sim_cfg.sideband.reg_n_calls_crossed.find(p);
      const bool crosses_call =
          (cc_it != view->sim_cfg.sideband.reg_n_calls_crossed.end() && cc_it->second > 0);
      if (crosses_call && IsCallUsedHardReg(hr)) {
        return;
      }
      if (b < view->live_blocks.size() &&
          IsProtectedNoConflictLibcallPseudo(view->live_blocks[b], p, hr,
                                             base_eval.model->target_hr_by_pseudo)) {
        return;
      }
      if (b < view->sim_blocks.size() && HasRegEquivBeforeRegDeadOnDef(view->sim_blocks[b], p)) {
        return;
      }
      seen_cands.insert(p);
      raw_cands.push_back(Sched1DemoteCand{.regno = p, .hr = hr, .sched_pos = sched_pos});
    };
    if (pat.IsSet()) {
      try_set(pat);
    } else if (pat.IsParallel()) {
      for (const RtlExpr& ch : pat.children) {
        try_set(ch);
      }
    }
  };
  for (size_t pos = 0; pos < region.sched_block.size(); ++pos) {
    collect_set_dest(region.sched_block[pos].pn.pattern, pos);
  }
  if (raw_cands.empty()) {
    return result;
  }

  // Filter lazily: test in-memory `RunForcedReplay` conflict resolution first
  // (avoiding O(|raw_cands|) `SimulateGlobalAlloc` and `ReconstructRtlLiveness`
  // rebuilds on blocks whose `kSched1` conflict is unrelated to `birthing_insn_p`),
  // then verify `local_alloc_model`, `global_alloc_model`, and full
  // `ArePreAllocBlocksSched1Achievable` only on subsets that break the conflict.
  const Sched1BaseConflictProfile conflict_prof =
      BuildSched1BaseConflictProfile(region.sched_block, facts, mm, live_at_end);
  absl::btree_map<int, bool> alloc_safe_cache;
  auto is_alloc_safe = [&](const Sched1DemoteCand& c) -> bool {
    auto [it, inserted] = alloc_safe_cache.emplace(c.regno, false);
    if (inserted) {
      const bool local_ok = forced_spill_members.contains(c.regno) ||
                            TrialEvaluateSingleBlockDemotion(b, c.regno, c.hr, gp64, mips_cfg, view)
                                    .total_mismatches == 0;
      it->second = local_ok && DemotionPreservesGlobalPreferences(b, c.regno, c.hr, gp64, mips_cfg,
                                                                  base_eval.unalloc_locals, view);
    }
    return it->second;
  };
  auto may_resolve_in_mem = [&](const absl::btree_map<int, int>& sub) -> bool {
    if (conflict_prof.MustBypassForcedReplayFilter() || conflict_prof.block_has_call) {
      return true;
    }
    sched_model::RegFacts trial_facts = facts;
    std::vector<sched_model::Insn> local_blk = region.sched_block;
    absl::btree_set<int> trial_live_end = live_at_end;
    for (const auto& [p, hr] : sub) {
      if (conflict_prof.known_value_pseudos.contains(p) ||
          conflict_prof.pseudos_with_reg_equal.contains(p) ||
          view->synthetic_spill_pseudos.contains(p)) {
        return true;
      }
      const auto mit = view->summary.pseudo_modes.find(p);
      const int nw =
          (mit != view->summary.pseudo_modes.end()) ? HardRegnoNregs(hr, mit->second, mips_cfg) : 1;
      if (!RewritePreservesSchedBlockRegDead(local_blk, trial_live_end, p, hr, hr + nw - 1,
                                             mips_cfg)) {
        return true;
      }
      const auto nit = trial_facts.reg_n_sets.find(p);
      const int p_sets = (nit != trial_facts.reg_n_sets.end()) ? nit->second : 1;
      if (nit != trial_facts.reg_n_sets.end()) {
        trial_facts.reg_n_sets.erase(nit);
      }
      const auto cit = trial_facts.reg_n_calls_crossed.find(p);
      const int p_cc = (cit != trial_facts.reg_n_calls_crossed.end()) ? cit->second : 0;
      if (cit != trial_facts.reg_n_calls_crossed.end()) {
        trial_facts.reg_n_calls_crossed.erase(cit);
      }
      for (int w = hr; w < hr + nw && w < kFirstPseudoRegister; ++w) {
        if (conflict_prof.known_value_pseudos.contains(w)) {
          return true;
        }
        const auto w_nit = trial_facts.reg_n_sets.find(w);
        const int old_w_sets = (w_nit != trial_facts.reg_n_sets.end()) ? w_nit->second : 0;
        trial_facts.reg_n_sets[w] = old_w_sets + p_sets;
        if (p_cc > 0) {
          trial_facts.reg_n_calls_crossed[w] += p_cc;
        }
        UpdateTrialRegKnownFacts(&trial_facts, w, old_w_sets, p);
      }
      auto step_rw = [src_p = p, dst_hr = hr](RtlExpr& reg_expr) {
        if (reg_expr.IsPseudoReg() && reg_expr.RegNo() == src_p) {
          reg_expr.int_val = dst_hr;
        }
      };
      for (sched_model::Insn& insn : local_blk) {
        insn.pn.RewriteRegs(step_rw);
      }
      if (trial_live_end.erase(p) > 0) {
        for (int w = hr; w < hr + nw && w < kFirstPseudoRegister; ++w) {
          trial_live_end.insert(w);
        }
      }
    }
    return InBlockCandidateMayResolveSched1Conflict(conflict_prof, local_blk, trial_facts, mm,
                                                    trial_live_end);
  };

  // Clearing `birthing_insn_p` on unrelated pseudos is non-monotonic (it can
  // break scheduling at their own sites), so search minimal sets in ascending
  // cardinality: singletons first, then nearby pairs and triples (`span <= 12`).
  const std::array<size_t, 1> check_b = {b};
  constexpr size_t kMaxClusterSpan = 12;
  int full_checks = 0;
  constexpr int kMaxFullChecks = 48;
  int in_mem_checks = 0;
  constexpr int kMaxInMemMultiChecks = 64;
  auto try_subset =
      [&](absl::Span<const Sched1DemoteCand> cands) -> std::optional<absl::btree_map<int, int>> {
    if (full_checks >= kMaxFullChecks) {
      return std::nullopt;
    }
    if (cands.size() > 1) {
      if (in_mem_checks >= kMaxInMemMultiChecks) {
        return std::nullopt;
      }
      ++in_mem_checks;
    }
    absl::btree_map<int, int> sub;
    for (const Sched1DemoteCand& c : cands) {
      sub[c.regno] = c.hr;
    }
    if (!may_resolve_in_mem(sub)) {
      return std::nullopt;
    }
    for (const Sched1DemoteCand& c : cands) {
      if (!is_alloc_safe(c)) {
        return std::nullopt;
      }
    }
    ++full_checks;
    if (ArePreAllocBlocksSched1Achievable(view->sim_cfg, check_b, probe_blocks, sub, profile,
                                          /*update_reg_notes=*/true)) {
      return sub;
    }
    return std::nullopt;
  };
  for (const Sched1DemoteCand& c : raw_cands) {
    const std::array<Sched1DemoteCand, 1> single = {c};
    if (auto hit = try_subset(single); hit.has_value()) {
      return *hit;
    }
  }
  for (size_t i = 0;
       i < raw_cands.size() && full_checks < kMaxFullChecks && in_mem_checks < kMaxInMemMultiChecks;
       ++i) {
    for (size_t j = i + 1; j < raw_cands.size() && full_checks < kMaxFullChecks &&
                           in_mem_checks < kMaxInMemMultiChecks;
         ++j) {
      if (raw_cands[j].sched_pos - raw_cands[i].sched_pos > kMaxClusterSpan) {
        break;
      }
      const std::array<Sched1DemoteCand, 2> pair_cands = {raw_cands[i], raw_cands[j]};
      if (auto hit = try_subset(pair_cands); hit.has_value()) {
        return *hit;
      }
    }
  }
  for (size_t i = 0;
       i < raw_cands.size() && full_checks < kMaxFullChecks && in_mem_checks < kMaxInMemMultiChecks;
       ++i) {
    for (size_t j = i + 1; j < raw_cands.size() && full_checks < kMaxFullChecks &&
                           in_mem_checks < kMaxInMemMultiChecks;
         ++j) {
      if (raw_cands[j].sched_pos - raw_cands[i].sched_pos > kMaxClusterSpan) {
        break;
      }
      for (size_t k = j + 1; k < raw_cands.size() && full_checks < kMaxFullChecks &&
                             in_mem_checks < kMaxInMemMultiChecks;
           ++k) {
        if (raw_cands[k].sched_pos - raw_cands[i].sched_pos > kMaxClusterSpan) {
          break;
        }
        const std::array<Sched1DemoteCand, 3> triple_cands = {raw_cands[i], raw_cands[j],
                                                              raw_cands[k]};
        if (auto hit = try_subset(triple_cands); hit.has_value()) {
          return *hit;
        }
      }
    }
  }
  return result;
}

struct DisjointSched1CoalCand {
  int p = -1;
  int q = -1;
  int hr = -1;
  bool q_in_b = false;
  bool touches_conflict = false;
  int dist = 0;
  size_t hr_rank = 0;
};

struct TwoStepSched1Seed {
  size_t cand_idx = 0;
  int drop = -1;
  int keep = -1;
  int hr = -1;
};

void ApplyInBlockSched1Rewrite(
    int drop, int keep, const absl::btree_map<int, std::vector<size_t>>& sched_insns_by_pseudo,
    std::vector<sched_model::Insn>* out_blk, sched_model::RegFacts* out_facts,
    absl::btree_set<int>* out_live_end) {
  auto lookup = [](const absl::btree_map<int, int>& m, int reg) {
    const auto it = m.find(reg);
    return (it != m.end()) ? it->second : 0;
  };
  if (const auto sit = sched_insns_by_pseudo.find(drop); sit != sched_insns_by_pseudo.end()) {
    auto local_rw = [drop, keep](RtlExpr& reg_expr) {
      if (reg_expr.IsPseudoReg() && reg_expr.RegNo() == drop) {
        reg_expr.int_val = keep;
      }
    };
    for (size_t pos : sit->second) {
      (*out_blk)[pos].pn.RewriteRegs(local_rw);
    }
  }
  const int keep_sets = lookup(out_facts->reg_n_sets, keep);
  const int drop_sets = lookup(out_facts->reg_n_sets, drop);
  out_facts->reg_n_sets[keep] = std::max(2, keep_sets + std::max(1, drop_sets));
  out_facts->reg_n_sets.erase(drop);
  out_facts->reg_n_calls_crossed[keep] =
      lookup(out_facts->reg_n_calls_crossed, keep) + lookup(out_facts->reg_n_calls_crossed, drop);
  out_facts->reg_n_calls_crossed.erase(drop);
  UpdateTrialRegKnownFacts(out_facts, keep, keep_sets, drop);
  if (out_live_end->erase(drop) > 0) {
    out_live_end->insert(keep);
  }
}

bool IsInBlockSched1CoalesceBlocked(const Sched1BaseConflictProfile& prof,
                                    const std::vector<sched_model::Insn>& blk,
                                    const absl::btree_set<int>& live_end, int drop, int keep,
                                    const absl::btree_set<int>& synthetic_spill_pseudos,
                                    const MipsTargetConfig& mips_cfg) {
  return prof.has_prefix_flow_links || prof.known_value_pseudos.contains(keep) ||
         prof.known_value_pseudos.contains(drop) || prof.pseudos_with_reg_equal.contains(keep) ||
         prof.pseudos_with_reg_equal.contains(drop) || synthetic_spill_pseudos.contains(keep) ||
         synthetic_spill_pseudos.contains(drop) ||
         !RewritePreservesSchedBlockRegDead(blk, live_end, drop, keep, keep, mips_cfg);
}

// Full-CFG verification for 1- or 2-pair disjoint same-hard-reg `kSched1`
// coalescing: checks `ArePreAllocBlocksSched1Achievable`, non-regressing
// `local_alloc_model` across all touched blocks, and `global_alloc_model`
// target hard-register preservation without increasing primary mismatches.
bool VerifyDisjointSched1CoalesceRewrite(
    size_t b, const CompilationProfile& profile, const MipsTargetConfig& mips_cfg,
    const RtlControlFlowGraph& probe,
    const std::vector<std::vector<RtlPatternAndNotes>>& probe_blocks,
    const std::vector<std::vector<RtlPatternAndNotes>>& rebuilt_probe_parsed,
    bool need_rebuilt_probe, const absl::btree_set<int>& base_unalloc_locals,
    const SimResult& base_gsim, const absl::btree_map<int, int>& rewrite,
    const absl::btree_map<int, int>& keep_to_hr, absl::btree_map<size_t, bool>* base_tb_achievable,
    PreReloadSimView* view) {
  absl::btree_set<size_t> touched_set = {b};
  for (const auto& [drop, keep] : rewrite) {
    for (int r : {drop, keep}) {
      if (const auto s = view->summary.pseudo_summaries.find(r);
          s != view->summary.pseudo_summaries.end()) {
        touched_set.insert(s->second.blocks_referenced.begin(), s->second.blocks_referenced.end());
      }
    }
  }
  std::vector<size_t> check_blocks = {b};
  for (size_t tb : touched_set) {
    if (tb == b || tb >= probe.rpo_blocks.size()) continue;
    auto [it, inserted] = base_tb_achievable->emplace(tb, false);
    if (inserted) {
      const std::array<size_t, 1> sb = {tb};
      if (!need_rebuilt_probe) {
        it->second = IsSimViewBlocksSched1Achievable(*view, sb, profile);
      } else {
        it->second = IsPreAllocCfgBlocksSched1Achievable(probe, sb, profile, &rebuilt_probe_parsed);
      }
    }
    if (it->second) {
      check_blocks.push_back(tb);
    }
  }
  if (!ArePreAllocBlocksSched1Achievable(view->sim_cfg, check_blocks, probe_blocks, rewrite,
                                         profile, /*update_reg_notes=*/true)) {
    return false;
  }

  std::vector<std::vector<RtlPatternAndNotes>> trial_parsed;
  RtlControlFlowGraph trial_cfg =
      BuildPreAllocSched1ProbeCfg(view->sim_cfg, view->sim_blocks, rewrite, profile,
                                  /*update_reg_notes=*/true, &trial_parsed);
  for (const auto& [drop, _] : rewrite) {
    trial_cfg.sideband.reg_renumber.erase(drop);
  }
  std::vector<std::vector<uint8_t>> trial_valid(trial_parsed.size());
  for (size_t bi = 0; bi < trial_parsed.size(); ++bi) {
    trial_valid[bi].assign(trial_parsed[bi].size(), 1);
  }
  const MipsCfgRegAllocSummary trial_sum =
      AnalyzeCfgForMipsRegAlloc(trial_cfg, trial_cfg, mips_cfg, &trial_parsed, &trial_valid);
  PreReloadSimView trial_view;
  trial_view.sim_cfg = trial_cfg;
  trial_view.live_blocks = trial_parsed;
  trial_view.live_valid = trial_valid;
  trial_view.summary = trial_sum;
  trial_view.synthetic_spill_pseudos = view->synthetic_spill_pseudos;
  trial_view.raw_note_deaths = view->raw_note_deaths;
  absl::btree_set<int> trial_unalloc_locals = base_unalloc_locals;
  for (const auto& [drop, keep] : rewrite) {
    trial_view.raw_note_deaths[keep] = 2;
    trial_view.raw_note_deaths.erase(drop);
    trial_unalloc_locals.erase(drop);
  }
  for (size_t tb : touched_set) {
    const LocalBlockEvalResult base_ev = EvaluateLocalBlockWithModel(tb, mips_cfg, view);
    const LocalBlockEvalResult tr_ev =
        EvaluateLocalBlockWithModel(tb, mips_cfg, &trial_view, /*allow_global_fallthrough=*/true);
    if (tr_ev.total_mismatches > base_ev.total_mismatches) {
      return false;
    }
    for (int u : base_ev.unalloc_locals) {
      trial_unalloc_locals.erase(u);
    }
    trial_unalloc_locals.insert(tr_ev.unalloc_locals.begin(), tr_ev.unalloc_locals.end());
  }
  const RtlControlFlowGraph pre_global = BuildPreGlobalInputCfg(
      trial_cfg, trial_sum, view->synthetic_spill_pseudos, trial_unalloc_locals);
  const ParsedGlobalAllocCfg trial_parsed_global = BuildParsedGlobalAllocCfgFromPreParsed(
      trial_cfg, trial_parsed, trial_valid, mips_cfg, trial_sum.scratch_hard_regs);
  const GlobalAllocModel trial_gm =
      BuildGlobalAllocModel(pre_global, trial_cfg, trial_cfg, mips_cfg, trial_sum.pseudo_summaries,
                            trial_sum.pseudo_modes, trial_sum.float_pseudo_reg_classes,
                            trial_sum.scratch_hard_regs, &trial_parsed_global);
  const SimResult trial_gsim = SimulateGlobalAlloc(trial_gm, SortAllocnoOrder(trial_gm),
                                                   /*simulate_reload_spills=*/true);
  if (trial_gsim.primary_mismatches > base_gsim.primary_mismatches) {
    return false;
  }
  for (const auto& [keep, hr] : keep_to_hr) {
    if (keep < 0 || keep >= static_cast<int>(trial_gsim.reg_renumber.size()) ||
        trial_gsim.reg_renumber[keep] != hr) {
      return false;
    }
  }
  return true;
}

// Mirrors `sched.c:2469-2549` (`birthing_insn_p`): when a block contains two
// independent split multi-def webs that each introduce a `kSched1` conflict,
// neither single coalesce makes the block achievable alone. Composes each
// strictly conflict-advancing 1-step seed with a second disjoint same-hard-reg
// candidate and accepts ONLY when the atomic 2-pair rewrite achieves full
// `kSched1` achievability and passes `VerifyDisjointSched1CoalesceRewrite`.
absl::btree_map<int, int> TryComposeTwoStepSched1Coalesce(
    size_t b, const CompilationProfile& profile, const MipsTargetConfig& mips_cfg,
    const sched_model::MachineModel& mm, const RtlControlFlowGraph& probe,
    const std::vector<std::vector<RtlPatternAndNotes>>& probe_blocks,
    const std::vector<std::vector<RtlPatternAndNotes>>& rebuilt_probe_parsed,
    bool need_rebuilt_probe, const sched_model::ParsedSchedRegion& region,
    const sched_model::RegFacts& facts, const absl::btree_set<int>& live_at_end_b,
    const absl::btree_map<int, std::vector<size_t>>& sched_insns_by_pseudo,
    const absl::btree_set<int>& base_unalloc_locals, const SimResult& base_gsim,
    absl::Span<const DisjointSched1CoalCand> cand_pairs, absl::Span<const TwoStepSched1Seed> seeds,
    absl::btree_map<size_t, bool>* base_tb_achievable, PreReloadSimView* view) {
  for (const TwoStepSched1Seed& seed : seeds) {
    std::vector<sched_model::Insn> seed_blk = region.sched_block;
    sched_model::RegFacts seed_facts = facts;
    absl::btree_set<int> seed_live_end = live_at_end_b;
    ApplyInBlockSched1Rewrite(seed.drop, seed.keep, sched_insns_by_pseudo, &seed_blk, &seed_facts,
                              &seed_live_end);
    const Sched1BaseConflictProfile seed_prof =
        BuildSched1BaseConflictProfile(seed_blk, seed_facts, mm, seed_live_end);

    std::vector<size_t> step2_order;
    step2_order.reserve(cand_pairs.size());
    for (size_t i = 0; i < cand_pairs.size(); ++i) {
      if (i == seed.cand_idx || !cand_pairs[i].q_in_b) continue;
      const int k2 = std::min(cand_pairs[i].p, cand_pairs[i].q);
      const int d2 = std::max(cand_pairs[i].p, cand_pairs[i].q);
      if (k2 != seed.keep && k2 != seed.drop && d2 != seed.keep && d2 != seed.drop) {
        step2_order.push_back(i);
      }
    }
    std::stable_sort(step2_order.begin(), step2_order.end(), [&](size_t ia, size_t ib) {
      const DisjointSched1CoalCand& a = cand_pairs[ia];
      const DisjointSched1CoalCand& b_c = cand_pairs[ib];
      const bool ta = seed_prof.first_conflict_pseudos.contains(a.p) ||
                      seed_prof.first_conflict_pseudos.contains(a.q);
      const bool tb = seed_prof.first_conflict_pseudos.contains(b_c.p) ||
                      seed_prof.first_conflict_pseudos.contains(b_c.q);
      if (ta != tb) return ta;
      if (a.hr_rank != b_c.hr_rank) return a.hr_rank < b_c.hr_rank;
      return a.dist < b_c.dist;
    });

    constexpr size_t kMaxStep2ChecksPerSeed = 64;
    size_t step2_checks = 0;
    std::vector<sched_model::Insn> trial_blk = seed_blk;
    for (size_t idx2 : step2_order) {
      const DisjointSched1CoalCand& c2 = cand_pairs[idx2];
      const bool touches_seed_conflict = seed_prof.first_conflict_pseudos.contains(c2.p) ||
                                         seed_prof.first_conflict_pseudos.contains(c2.q);
      if (!touches_seed_conflict && step2_checks >= kMaxStep2ChecksPerSeed) {
        break;
      }
      ++step2_checks;
      const int k2 = std::min(c2.p, c2.q);
      const int d2 = std::max(c2.p, c2.q);
      if (IsInBlockSched1CoalesceBlocked(seed_prof, seed_blk, seed_live_end, d2, k2,
                                         view->synthetic_spill_pseudos, mips_cfg)) {
        continue;
      }
      sched_model::RegFacts trial_facts = seed_facts;
      absl::btree_set<int> trial_live_end = seed_live_end;
      ApplyInBlockSched1Rewrite(d2, k2, sched_insns_by_pseudo, &trial_blk, &trial_facts,
                                &trial_live_end);
      const bool ach = InBlockCandidateMayResolveSched1Conflict(seed_prof, trial_blk, trial_facts,
                                                                mm, trial_live_end) &&
                       sched_model::IsAchievable(trial_blk, trial_facts, mm,
                                                 sched_model::Phase::kSched1, trial_live_end);
      if (const auto sit = sched_insns_by_pseudo.find(d2); sit != sched_insns_by_pseudo.end()) {
        for (size_t pos : sit->second) trial_blk[pos] = seed_blk[pos];
      }
      if (!ach) {
        continue;
      }
      const absl::btree_map<int, int> rewrite = {{seed.drop, seed.keep}, {d2, k2}};
      const absl::btree_map<int, int> keep_to_hr = {{seed.keep, seed.hr}, {k2, c2.hr}};
      if (VerifyDisjointSched1CoalesceRewrite(
              b, profile, mips_cfg, probe, probe_blocks, rebuilt_probe_parsed, need_rebuilt_probe,
              base_unalloc_locals, base_gsim, rewrite, keep_to_hr, base_tb_achievable, view)) {
        return rewrite;
      }
    }
  }
  return {};
}

// Mirrors `sched.c:2469-2549` (`birthing_insn_p`, `adjust_priority`): when
// block `b` is unachievable under `sched1` because a single-def pseudo `p`
// (`reg_n_sets[p] == 1`) gets promoted by `birthing_insn_p`, finds a
// non-interfering same-hard-reg, same-mode/flags pseudo `q` (or an atomic
// 2-web pair when two independent multi-def webs conflict in the same block)
// whose coalescing raises `reg_n_sets >= 2` while restoring
// `sched_model::IsAchievable(kSched1)` and preserving `local_alloc_model` and
// `global_alloc_model` target `hr`.
absl::btree_map<int, int> TryCoalesceDisjointSameHrPseudosForSched1(
    size_t b, const CompilationProfile& profile, const MipsTargetConfig& mips_cfg, bool gp64,
    bool fp64, const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks,
    const sched_model::MachineModel& mm, const sched_model::RegFacts& sim_base_facts,
    PreReloadSimView* view) {
  if (!mips_cfg.runs_sched1 || b >= view->sim_blocks.size() ||
      b >= view->sim_cfg.rpo_blocks.size() || view->sim_blocks[b].size() <= 1) {
    return {};
  }
  const bool sim_b_has_deleted = std::any_of(
      view->sim_blocks[b].begin(), view->sim_blocks[b].end(), [](const RtlPatternAndNotes& pn) {
        return pn.pattern.op == RtlOp::kNote &&
               (pn.pattern.str_val == "NOTE_INSN_DELETED" ||
                (!pn.pattern.generic_items.empty() &&
                 pn.pattern.generic_items[0].text == "NOTE_INSN_DELETED"));
      });
  std::vector<RtlPatternAndNotes> proj_blk = view->sim_blocks[b];
  const bool proj_changed =
      ProjectCopy1ReversalOnBlockForSched1(view->sim_cfg.rpo_blocks[b], gp64, fp64, &proj_blk);
  // Pre-filter before rebuilding probes or running `sched_model::IsAchievable`:
  // if no single-def non-synthetic/non-equiv pseudo defined in `proj_blk` has
  // at least one distinct same-`hr` non-synthetic/non-equiv partner pseudo in
  // `reg_renumber`, coalescing cannot find any candidate pair in block `b`.
  {
    std::array<int, 64> hr_partner_count{};
    for (const auto& [regno, qhr] : view->sim_cfg.sideband.reg_renumber) {
      if (regno >= kFirstPseudoRegister && qhr >= 2 && qhr < 64 &&
          !(qhr == kFramePointerRegno && view->sim_cfg.sideband.frame_pointer_needed) &&
          !view->synthetic_spill_pseudos.contains(regno) && !view->equiv_pseudos.contains(regno)) {
        ++hr_partner_count[static_cast<size_t>(qhr)];
      }
    }
    bool has_candidate_def = false;
    auto check_def = [&](const RtlExpr& s) {
      if (has_candidate_def || !s.IsSet() || !s.SetDest().IsPseudoReg()) return;
      const int p = s.SetDest().RegNo();
      const auto ren = view->sim_cfg.sideband.reg_renumber.find(p);
      if (ren == view->sim_cfg.sideband.reg_renumber.end() || ren->second < 2 ||
          ren->second >= 64 || hr_partner_count[static_cast<size_t>(ren->second)] < 2 ||
          view->synthetic_spill_pseudos.contains(p) || view->equiv_pseudos.contains(p)) {
        return;
      }
      if (!sim_b_has_deleted && !proj_changed) {
        const auto nset = sim_base_facts.reg_n_sets.find(p);
        if (nset == sim_base_facts.reg_n_sets.end() || nset->second != 1) return;
      }
      has_candidate_def = true;
    };
    for (const RtlPatternAndNotes& pn : proj_blk) {
      if (pn.pattern.IsParallel()) {
        for (const RtlExpr& ch : pn.pattern.children) check_def(ch);
      } else {
        check_def(pn.pattern);
      }
      if (has_candidate_def) break;
    }
    if (!has_candidate_def) {
      return {};
    }
  }
  const bool need_rebuilt_probe = (sim_b_has_deleted || proj_changed);
  if (!need_rebuilt_probe) {
    if (const auto cit = view->cached_sim_sched1_ok.find(b);
        cit != view->cached_sim_sched1_ok.end() && cit->second) {
      return {};
    }
  }
  std::vector<std::vector<RtlPatternAndNotes>> probe_blocks;
  std::vector<std::vector<RtlPatternAndNotes>> rebuilt_probe_parsed;
  std::optional<RtlControlFlowGraph> rebuilt_probe;
  std::optional<sched_model::RegFacts> rebuilt_facts;
  if (need_rebuilt_probe) {
    probe_blocks = view->sim_blocks;
    probe_blocks[b] = std::move(proj_blk);
    rebuilt_probe =
        BuildPreAllocSched1ProbeCfg(view->sim_cfg, probe_blocks, /*extra_rewrite=*/{}, profile,
                                    /*update_reg_notes=*/true, &rebuilt_probe_parsed);
    if (b >= rebuilt_probe->rpo_blocks.size()) return {};
    rebuilt_facts =
        sched_model::RegFacts::FromPrecomputedLiveness(*rebuilt_probe, &rebuilt_probe_parsed);
  }
  const RtlControlFlowGraph& probe = need_rebuilt_probe ? *rebuilt_probe : view->sim_cfg;
  const sched_model::RegFacts& facts = need_rebuilt_probe ? *rebuilt_facts : sim_base_facts;
  const std::vector<std::vector<RtlPatternAndNotes>>& probe_parsed_ref =
      need_rebuilt_probe ? rebuilt_probe_parsed : view->live_blocks;
  const sched_model::ParsedSchedRegion region =
      (b < probe_parsed_ref.size() &&
       probe_parsed_ref[b].size() == probe.rpo_blocks[b].instructions.size())
          ? sched_model::ParseBlockForSchedModelFromParsed(probe.rpo_blocks[b], probe_parsed_ref[b],
                                                           b, sched_model::Phase::kSched1)
          : sched_model::ParseBlockForSchedModel(probe.rpo_blocks[b], b,
                                                 sched_model::Phase::kSched1);
  const absl::btree_set<int> live_at_end_b = CollectBlockLiveAtEnd(probe, b);
  if (!region.valid || region.has_mid_block_loop_barrier || region.sched_block.size() <= 1) {
    if (!need_rebuilt_probe) {
      view->cached_sim_sched1_ok[b] = true;
    }
    return {};
  }
  bool base_achievable = false;
  if (!need_rebuilt_probe && view->cached_sim_sched1_ok.contains(b)) {
    base_achievable = view->cached_sim_sched1_ok.at(b);
  } else {
    base_achievable = sched_model::IsAchievable(region.sched_block, facts, mm,
                                                sched_model::Phase::kSched1, live_at_end_b);
    if (!need_rebuilt_probe) {
      view->cached_sim_sched1_ok[b] = base_achievable;
    }
  }
  if (base_achievable) {
    return {};
  }
  if (!need_rebuilt_probe) {
    probe_blocks = view->sim_blocks;
  }
  const Sched1BaseConflictProfile conflict_prof =
      BuildSched1BaseConflictProfile(region.sched_block, facts, mm, live_at_end_b);

  std::vector<absl::btree_set<int>> all_live_end(probe.rpo_blocks.size());
  for (size_t k = 0; k < probe.rpo_blocks.size(); ++k) {
    all_live_end[k] = CollectBlockLiveAtEnd(probe, k);
  }
  absl::btree_set<int> live_start_b;
  if (const auto ls_it = probe.sideband.basic_block_live_at_start.find(static_cast<int>(b));
      ls_it != probe.sideband.basic_block_live_at_start.end()) {
    live_start_b.insert(ls_it->second.begin(), ls_it->second.end());
  }
  absl::btree_map<size_t, bool> base_tb_achievable;
  auto lookup_fact = [](const absl::btree_map<int, int>& m, int reg) {
    const auto it = m.find(reg);
    return (it != m.end()) ? it->second : 0;
  };

  std::vector<std::pair<int, int>> single_def_pseudos;
  absl::btree_set<int> seen_p;
  auto collect_def = [&](const RtlExpr& s) {
    if (!s.IsSet() || !s.SetDest().IsPseudoReg()) return;
    const int p = s.SetDest().RegNo();
    const auto nset = facts.reg_n_sets.find(p);
    const auto ren = view->sim_cfg.sideband.reg_renumber.find(p);
    if (!seen_p.insert(p).second || view->synthetic_spill_pseudos.contains(p) ||
        view->equiv_pseudos.contains(p) || nset == facts.reg_n_sets.end() || nset->second != 1 ||
        ren == view->sim_cfg.sideband.reg_renumber.end() || ren->second < 2 || ren->second >= 64 ||
        (ren->second == kFramePointerRegno && view->sim_cfg.sideband.frame_pointer_needed)) {
      return;
    }
    single_def_pseudos.emplace_back(p, ren->second);
  };
  for (const sched_model::Insn& insn : region.sched_block) {
    if (insn.pn.pattern.IsParallel()) {
      for (const RtlExpr& ch : insn.pn.pattern.children) collect_def(ch);
    } else {
      collect_def(insn.pn.pattern);
    }
  }
  if (single_def_pseudos.empty()) return {};

  absl::btree_set<int> relevant_hrs;
  absl::btree_set<int> relevant_pseudos;
  for (const auto& [p, hr] : single_def_pseudos) {
    relevant_hrs.insert(hr);
    relevant_pseudos.insert(p);
  }
  absl::btree_map<int, std::vector<int>> partners_by_hr;
  for (const auto& [q, qhr] : view->sim_cfg.sideband.reg_renumber) {
    if (q >= kFirstPseudoRegister && relevant_hrs.contains(qhr)) {
      partners_by_hr[qhr].push_back(q);
      relevant_pseudos.insert(q);
    }
  }
  for (auto& [hr, vec] : partners_by_hr) {
    std::sort(vec.begin(), vec.end());
  }
  const PseudoCfgDisjointnessIndex disjoint_idx =
      PseudoCfgDisjointnessIndex::Build(probe, probe_blocks, all_live_end, relevant_pseudos);

  absl::btree_set<int> base_unalloc_locals;
  for (size_t k = 0; k < view->sim_blocks.size(); ++k) {
    const LocalBlockEvalResult ev = EvaluateLocalBlockWithModel(k, mips_cfg, view);
    base_unalloc_locals.insert(ev.unalloc_locals.begin(), ev.unalloc_locals.end());
  }
  const SimResult base_gsim = EnsureGlobalModelSimulated(mips_cfg, view, base_unalloc_locals);
  const GlobalAllocModel& base_gm = *view->cached_global_model;

  absl::btree_map<int, int> first_def_pos_in_b;
  absl::btree_map<int, std::vector<size_t>> sched_insns_by_pseudo;
  for (size_t pos = 0; pos < region.sched_block.size(); ++pos) {
    auto record_def = [&](const RtlExpr& s) {
      if (s.IsSet() && s.SetDest().IsPseudoReg()) {
        first_def_pos_in_b.emplace(s.SetDest().RegNo(), static_cast<int>(pos));
      }
    };
    const RtlExpr& pat = region.sched_block[pos].pn.pattern;
    if (pat.IsParallel()) {
      for (const RtlExpr& ch : pat.children) record_def(ch);
    } else {
      record_def(pat);
    }
    absl::btree_set<int> touched_here;
    auto mark_reg = [&](const RtlExpr& n) {
      if (n.IsPseudoReg() && relevant_pseudos.contains(n.RegNo())) {
        touched_here.insert(n.RegNo());
      }
    };
    pat.Visit(mark_reg);
    for (const RtlRegNote& note : region.sched_block[pos].pn.reg_notes) {
      note.datum.Visit(mark_reg);
    }
    for (const RtlExpr& fu : region.sched_block[pos].pn.call_fusage) {
      fu.Visit(mark_reg);
    }
    for (int r : touched_here) {
      sched_insns_by_pseudo[r].push_back(pos);
    }
  }
  const absl::btree_set<std::pair<int, int>> forbidden_self_dead_pairs =
      CollectSelfSetRegDeadForbiddenPairs(all_parsed_blocks);
  const absl::btree_set<int> dedicated_unused_parallel =
      CollectDedicatedUnusedOrClobberParallelPseudos(all_parsed_blocks);
  std::vector<DisjointSched1CoalCand> cand_pairs;
  absl::btree_set<std::pair<int, int>> seen_pairs;
  for (const auto& [p, hr] : single_def_pseudos) {
    if (dedicated_unused_parallel.contains(p)) continue;
    const auto pe_it = view->sample_expr.find(p);
    if (pe_it == view->sample_expr.end()) continue;
    const auto pit_hr = partners_by_hr.find(hr);
    if (pit_hr == partners_by_hr.end()) continue;
    for (int q : pit_hr->second) {
      if (q == p) continue;
      if (!seen_pairs.insert({std::min(p, q), std::max(p, q)}).second) continue;
      if (view->synthetic_spill_pseudos.contains(q) || view->equiv_pseudos.contains(q) ||
          dedicated_unused_parallel.contains(q)) {
        continue;
      }
      const auto qe_it = view->sample_expr.find(q);
      if (qe_it == view->sample_expr.end() || qe_it->second.mode != pe_it->second.mode ||
          qe_it->second.raw_mode != pe_it->second.raw_mode ||
          qe_it->second.flags != pe_it->second.flags ||
          forbidden_self_dead_pairs.contains({std::min(p, q), std::max(p, q)})) {
        continue;
      }
      if (p < static_cast<int>(base_gm.reg_allocno.size()) &&
          q < static_cast<int>(base_gm.reg_allocno.size())) {
        const int ap = base_gm.reg_allocno[p], aq = base_gm.reg_allocno[q];
        if (ap >= 0 && aq >= 0 && (base_gm.ConflictP(ap, aq) || base_gm.ConflictP(aq, ap))) {
          continue;
        }
      }
      if (!disjoint_idx.AreDisjoint(p, q)) continue;
      const auto qs_it = view->summary.pseudo_summaries.find(q);
      const bool q_in_b = (qs_it != view->summary.pseudo_summaries.end() &&
                           qs_it->second.blocks_referenced.contains(b)) ||
                          live_start_b.contains(q) || live_at_end_b.contains(q);
      int dist = static_cast<int>(region.sched_block.size());
      if (q_in_b) {
        const auto pit = first_def_pos_in_b.find(p);
        const auto qit = first_def_pos_in_b.find(q);
        if (pit != first_def_pos_in_b.end() && qit != first_def_pos_in_b.end()) {
          dist = std::abs(pit->second - qit->second);
        }
      }
      const bool touches_conflict = conflict_prof.first_conflict_pseudos.contains(p) ||
                                    conflict_prof.first_conflict_pseudos.contains(q);
      cand_pairs.push_back(DisjointSched1CoalCand{.p = p,
                                                  .q = q,
                                                  .hr = hr,
                                                  .q_in_b = q_in_b,
                                                  .touches_conflict = touches_conflict,
                                                  .dist = dist});
    }
  }
  const bool use_conflict_rr_order = !conflict_prof.MustBypassForcedReplayFilter();
  std::stable_sort(cand_pairs.begin(), cand_pairs.end(),
                   [](const DisjointSched1CoalCand& a, const DisjointSched1CoalCand& b_cand) {
                     if (a.q_in_b != b_cand.q_in_b) return !a.q_in_b;
                     return a.dist < b_cand.dist;
                   });
  if (use_conflict_rr_order) {
    absl::btree_map<int, size_t> in_blk_rank_by_hr;
    for (DisjointSched1CoalCand& c : cand_pairs) {
      if (c.q_in_b) c.hr_rank = in_blk_rank_by_hr[c.hr]++;
    }
    std::stable_sort(cand_pairs.begin(), cand_pairs.end(),
                     [](const DisjointSched1CoalCand& a, const DisjointSched1CoalCand& b_cand) {
                       if (a.q_in_b != b_cand.q_in_b) return !a.q_in_b;
                       if (a.q_in_b) {
                         if (a.touches_conflict != b_cand.touches_conflict) {
                           return a.touches_conflict;
                         }
                         if (a.hr_rank != b_cand.hr_rank) return a.hr_rank < b_cand.hr_rank;
                       }
                       return a.dist < b_cand.dist;
                     });
  }

  constexpr size_t kLargeBlockInsnThreshold = 48;
  constexpr size_t kMaxLargeBlockInBlockChecks = 48;
  constexpr size_t kMaxLargeBlockConflictChecks = 24;
  constexpr size_t kMaxTwoStepSeeds = 6;
  size_t in_block_checks = 0;
  size_t conflict_in_block_checks = 0;
  absl::btree_map<std::pair<int, size_t>, bool> ext_sched1_ok_cache;
  std::vector<sched_model::Insn> reusable_local_blk;
  std::vector<TwoStepSched1Seed> two_step_seeds;
  for (size_t cand_idx = 0; cand_idx < cand_pairs.size(); ++cand_idx) {
    const DisjointSched1CoalCand& cand = cand_pairs[cand_idx];
    const int p = cand.p;
    const int q = cand.q;
    const int hr = cand.hr;
    const int keep = std::min(p, q), drop = std::max(p, q);
    const int p_nsets = lookup_fact(facts.reg_n_sets, p);
    const int q_nsets = lookup_fact(facts.reg_n_sets, q);
    const int p_cc = lookup_fact(facts.reg_n_calls_crossed, p);
    const int q_cc = lookup_fact(facts.reg_n_calls_crossed, q);
    if (!cand.q_in_b) {
      const bool ext_bypass =
          conflict_prof.known_value_pseudos.contains(p) ||
          conflict_prof.known_value_pseudos.contains(q) ||
          conflict_prof.pseudos_with_reg_equal.contains(p) || live_at_end_b.contains(q) ||
          view->synthetic_spill_pseudos.contains(p) || view->synthetic_spill_pseudos.contains(q);
      if (!ext_bypass) {
        const bool changes_cc = (conflict_prof.block_has_call && p_cc == 0 && q_cc > 0);
        const size_t cc_bucket = changes_cc ? 1u : 0u;
        const auto key = std::make_pair(p, cc_bucket);
        auto [it, inserted] = ext_sched1_ok_cache.emplace(key, false);
        if (inserted) {
          sched_model::RegFacts trial_facts = facts;
          trial_facts.reg_n_sets[p] = std::max(2, p_nsets + std::max(1, q_nsets));
          if (cc_bucket == 1u) {
            trial_facts.reg_n_calls_crossed[p] = std::max(1, p_cc + q_cc);
          }
          UpdateTrialRegKnownFacts(&trial_facts, p, p_nsets, q);
          if (ExternalCandidateMayResolveSched1Conflict(conflict_prof, region.sched_block, p, q,
                                                        changes_cc, trial_facts, mm,
                                                        live_at_end_b)) {
            it->second = sched_model::IsAchievable(region.sched_block, trial_facts, mm,
                                                   sched_model::Phase::kSched1, live_at_end_b);
          }
        }
        if (!it->second) {
          continue;
        }
      }
    } else {
      if (region.sched_block.size() > kLargeBlockInsnThreshold) {
        if (use_conflict_rr_order && cand.touches_conflict) {
          if (conflict_in_block_checks >= kMaxLargeBlockConflictChecks) {
            continue;
          }
          ++conflict_in_block_checks;
        } else {
          if (in_block_checks >= kMaxLargeBlockInBlockChecks) {
            break;
          }
          ++in_block_checks;
        }
      }
      if (!IsInBlockSched1CoalesceBlocked(conflict_prof, region.sched_block, live_at_end_b, drop,
                                          keep, view->synthetic_spill_pseudos, mips_cfg)) {
        if (reusable_local_blk.empty()) {
          reusable_local_blk = region.sched_block;
        }
        sched_model::RegFacts trial_facts = facts;
        absl::btree_set<int> trial_live_end = live_at_end_b;
        ApplyInBlockSched1Rewrite(drop, keep, sched_insns_by_pseudo, &reusable_local_blk,
                                  &trial_facts, &trial_live_end);
        auto restore_local_blk = [&]() {
          if (const auto sit = sched_insns_by_pseudo.find(drop);
              sit != sched_insns_by_pseudo.end()) {
            for (size_t pos : sit->second) {
              reusable_local_blk[pos] = region.sched_block[pos];
            }
          }
        };
        if (!InBlockCandidateMayResolveSched1Conflict(conflict_prof, reusable_local_blk,
                                                      trial_facts, mm, trial_live_end)) {
          restore_local_blk();
          continue;
        }
        if (!sched_model::IsAchievable(reusable_local_blk, trial_facts, mm,
                                       sched_model::Phase::kSched1, trial_live_end)) {
          if (two_step_seeds.size() < kMaxTwoStepSeeds &&
              !conflict_prof.MustBypassForcedReplayFilter() &&
              !conflict_prof.has_expanded_libcall) {
            const sched_model::detail::ForcedReplayResult trial_replay =
                sched_model::detail::AnalyzeAndRunForcedReplayCached(
                    reusable_local_blk, trial_facts, mm, sched_model::Phase::kSched1,
                    trial_live_end, /*disable_pending_flush_cap=*/false);
            const bool advances = !conflict_prof.base_replay.had_conflict
                                      ? !trial_replay.had_conflict
                                      : (!trial_replay.had_conflict ||
                                         trial_replay.first_conflict_target <
                                             conflict_prof.base_replay.first_conflict_target ||
                                         (trial_replay.first_conflict_target ==
                                              conflict_prof.base_replay.first_conflict_target &&
                                          trial_replay.first_conflict_competitor !=
                                              conflict_prof.base_replay.first_conflict_competitor));
            if (advances) {
              two_step_seeds.push_back(
                  TwoStepSched1Seed{.cand_idx = cand_idx, .drop = drop, .keep = keep, .hr = hr});
            }
          }
          restore_local_blk();
          continue;
        }
        restore_local_blk();
      }
    }

    const absl::btree_map<int, int> rewrite = {{drop, keep}};
    const absl::btree_map<int, int> keep_to_hr = {{keep, hr}};
    if (VerifyDisjointSched1CoalesceRewrite(
            b, profile, mips_cfg, probe, probe_blocks, rebuilt_probe_parsed, need_rebuilt_probe,
            base_unalloc_locals, base_gsim, rewrite, keep_to_hr, &base_tb_achievable, view)) {
      return rewrite;
    }
  }
  if (!two_step_seeds.empty()) {
    return TryComposeTwoStepSched1Coalesce(
        b, profile, mips_cfg, mm, probe, probe_blocks, rebuilt_probe_parsed, need_rebuilt_probe,
        region, facts, live_at_end_b, sched_insns_by_pseudo, base_unalloc_locals, base_gsim,
        cand_pairs, two_step_seeds, &base_tb_achievable, view);
  }
  return {};
}

// Mirrors `global.c:384-397` (`reg_allocno[i] = max_allocno++`),
// `global.c:586-608` (`allocno_compare`: `if (pri2 - pri1) return pri2 - pri1;
// return *v1 - *v2;`), `global.c:1005-1155` (`find_reg`, `#ifndef
// REG_ALLOC_ORDER` plain ascending hard-reg scan), and `reload1.c:657-658`
// (`alter_reg(i, -1)`): alpha-renames ONLY allocated (`target_hr >= 0`)
// `global_alloc` allocnos within their own existing pseudo-ID set sorted by
// ascending `target_hr` whenever doing so strictly reduces `global_alloc`
// primary mismatches without increasing secondary mismatches. Spilled pseudos
// (`target_hr < 0`) keep their exact IDs and relative order so `alter_reg`
// stack spill-slot offsets remain invariant; `sched1` and `local_alloc` are
// invariant under pseudo alpha-renaming.
bool TryReorderAllocatedPseudosForGlobalAllocTies(
    const MipsTargetConfig& mips_cfg, const absl::btree_set<int>& unalloc_locals,
    PreReloadSimView* view, std::vector<std::vector<RtlPatternAndNotes>>* all_parsed_blocks_ptr,
    RtlControlFlowGraph* out, absl::btree_map<int, int>* pun_n_sets = nullptr) {
  const SimResult& base_gsim = EnsureGlobalModelSimulated(mips_cfg, view, unalloc_locals);
  if (base_gsim.primary_mismatches == 0 || !view->cached_global_model.has_value()) {
    return false;
  }
  const GlobalAllocModel& gm = *view->cached_global_model;
  // Group allocated (`target_hr >= 0`) non-spill allocnos by exact
  // `global.c:586-608` (`allocno_compare`) priority so pseudo IDs are ONLY
  // permuted within true tie groups (`pri1 == pri2`), leaving cross-priority
  // pseudo IDs and `reload1.c:657` `alter_reg` scan order untouched.
  absl::btree_map<int, std::vector<int>> tie_groups;
  std::vector<int> pri(static_cast<size_t>(gm.max_allocno), 0);
  for (int a = 0; a < gm.max_allocno; ++a) {
    pri[static_cast<size_t>(a)] =
        ComputeAllocnoPriority(gm.allocno_n_refs[a], gm.allocno_live_length[a], gm.allocno_size[a]);
    const int p = gm.allocno_reg[a];
    const int thr = gm.target_hr[a];
    if (p < kFirstPseudoRegister || thr < 0 || thr >= kFirstPseudoRegister ||
        view->synthetic_spill_pseudos.contains(p)) {
      continue;
    }
    const auto rit = out->sideband.reg_renumber.find(p);
    if (rit == out->sideband.reg_renumber.end() || rit->second < 0) {
      continue;
    }
    tie_groups[pri[static_cast<size_t>(a)]].push_back(p);
  }
  absl::btree_map<int, int> remap;
  bool any_change = false;
  for (auto& [_, group] : tie_groups) {
    std::sort(group.begin(), group.end());
    group.erase(std::unique(group.begin(), group.end()), group.end());
    if (group.size() < 2) {
      continue;
    }
    std::vector<int> ordered = group;
    std::sort(ordered.begin(), ordered.end(), [&](int a, int b) {
      const int ha = out->sideband.reg_renumber.at(a);
      const int hb = out->sideband.reg_renumber.at(b);
      if (ha != hb) {
        return ha < hb;
      }
      return a < b;
    });
    for (size_t i = 0; i < group.size(); ++i) {
      remap[ordered[i]] = group[i];
      if (ordered[i] != group[i]) {
        any_change = true;
      }
    }
  }
  if (!any_change) {
    return false;
  }

  // Evaluate exact `global.c:586-608` tie-break permutation without rebuilding
  // `GlobalAllocModel`: alpha-renaming only permutes tie-break keys `new_regno`.
  std::vector<int> new_regno(static_cast<size_t>(gm.max_allocno));
  std::vector<int> trial_order(static_cast<size_t>(gm.max_allocno));
  for (int a = 0; a < gm.max_allocno; ++a) {
    trial_order[static_cast<size_t>(a)] = a;
    const int p = gm.allocno_reg[a];
    const auto it = remap.find(p);
    new_regno[static_cast<size_t>(a)] = (it != remap.end()) ? it->second : p;
  }
  std::sort(trial_order.begin(), trial_order.end(), [&](int a, int b) {
    if (pri[static_cast<size_t>(a)] != pri[static_cast<size_t>(b)]) {
      return pri[static_cast<size_t>(a)] > pri[static_cast<size_t>(b)];
    }
    return new_regno[static_cast<size_t>(a)] < new_regno[static_cast<size_t>(b)];
  });
  GlobalAllocSimScratch scratch;
  const auto [trial_pri_mis, trial_sec_mis] =
      SimulateGlobalAllocScoreOnly(gm, trial_order, &scratch, /*simulate_reload_spills=*/true);
  if (trial_pri_mis >= base_gsim.primary_mismatches ||
      trial_sec_mis > base_gsim.secondary_mismatches) {
    return false;
  }
  // Also reject any tie permutation that turns a `global_alloc`-spilled pseudo
  // into a `reload` `spill_hard_reg`-evicted pseudo (`reload1.c:657-658,
  // 3463-3500`), which would perturb `alter_reg` stack spill-slot offsets.
  const std::vector<int> base_order = SortAllocnoOrder(gm);
  const auto [base_pri_raw, base_sec_raw] =
      SimulateGlobalAllocScoreOnly(gm, base_order, &scratch, /*simulate_reload_spills=*/false);
  const auto [trial_pri_raw, trial_sec_raw] =
      SimulateGlobalAllocScoreOnly(gm, trial_order, &scratch, /*simulate_reload_spills=*/false);
  if (trial_pri_raw > base_pri_raw || trial_sec_raw > base_sec_raw) {
    return false;
  }

  auto rewrite_p = [&](RtlExpr& r) {
    if (r.IsPseudoReg()) {
      if (const auto it = remap.find(r.RegNo()); it != remap.end()) {
        r.SetRegNo(it->second);
      }
    }
  };
  for (auto& blk : *all_parsed_blocks_ptr) {
    for (RtlPatternAndNotes& pn : blk) {
      pn.RewriteRegs(rewrite_p);
    }
  }
  if (out->sideband.epilogue_delay_pattern.has_value() &&
      !out->sideband.epilogue_delay_pattern->empty()) {
    if (auto ep = ParsePatternAndNotes(*out->sideband.epilogue_delay_pattern); ep.ok()) {
      ep->RewriteRegs(rewrite_p);
      out->sideband.epilogue_delay_pattern = ep->ToGccPrintRtlString();
    }
  }
  decltype(out->sideband.reg_renumber) new_renumber;
  new_renumber.reserve(out->sideband.reg_renumber.size());
  for (const auto& [p, hr] : out->sideband.reg_renumber) {
    const auto it = remap.find(p);
    new_renumber[(it != remap.end()) ? it->second : p] = hr;
  }
  out->sideband.reg_renumber = std::move(new_renumber);
  if (pun_n_sets != nullptr && !pun_n_sets->empty()) {
    absl::btree_map<int, int> remapped_pun_n_sets;
    for (const auto& [p, sets] : *pun_n_sets) {
      const auto it = remap.find(p);
      remapped_pun_n_sets[(it != remap.end()) ? it->second : p] += sets;
    }
    *pun_n_sets = std::move(remapped_pun_n_sets);
  }
  return true;
}

// Forward-model-driven single-block local allocation resolver. Replaces legacy
// hand-enumerated local conflict heuristics with `local_alloc_model` +
// `global_alloc_model` + `sched_model::IsAchievable(kSched1)` verification
// (`local-alloc.c:470-478, 1211-1297, 1435-1565, 1722-1886, 2073-2217`).
void ResolveLocalFalseCombineAndSuggPseudos(
    const CompilationProfile& profile, const ParsedCompilerFlags& compiler_flags, bool gp64,
    bool fp64, const absl::flat_hash_set<int64_t>& reload_spill_offsets,
    const std::vector<std::vector<uint64_t>>& demoted_reload_scratch_masks,
    const std::vector<std::vector<int>>& cs_save_span,
    const std::vector<std::vector<int>>& cs_restore_span, RtlControlFlowGraph* out,
    std::vector<std::vector<RtlPatternAndNotes>>* all_parsed_blocks_ptr,
    PreReloadSimView* initial_view = nullptr, absl::btree_map<int, int>* pun_n_sets = nullptr) {
  auto& all_parsed_blocks = *all_parsed_blocks_ptr;
  if (!CfgHasAnyDeathNotes(all_parsed_blocks)) {
    return;
  }
  const MipsTargetConfig mips_cfg = ExtractMipsTargetConfig(compiler_flags);
  int sched1_repairs = 0;
  bool tried_global_tie_reorder = false;
  std::vector<absl::btree_set<std::pair<int, int>>> sched1_rejected_by_block(
      all_parsed_blocks.size());

  for (int iter = 0; iter < 64; ++iter) {
    PreReloadSimView view =
        (iter == 0 && initial_view != nullptr)
            ? std::move(*initial_view)
            : BuildPreReloadSimView(profile, mips_cfg, *out, all_parsed_blocks,
                                    reload_spill_offsets, demoted_reload_scratch_masks,
                                    cs_save_span, cs_restore_span, gp64, fp64,
                                    /*skip_instruction_string_formatting=*/true);
    absl::btree_map<int, int> coalesce_into;
    absl::btree_map<int, int> demote_to_hr;
    bool reordered_for_global_ties = false;

    for (size_t b = 0; b < all_parsed_blocks.size(); ++b) {
      if (all_parsed_blocks[b].empty()) {
        continue;
      }
      const LocalBlockEvalResult eval = EvaluateLocalBlockWithModel(b, mips_cfg, &view);
      if (eval.total_mismatches == 0 || eval.mismatched_qtys.empty()) {
        continue;
      }
      // Wait until all pure `local_alloc` mismatches (`sim_hr >= 0`) are
      // resolved before running `TryReorderAllocatedPseudosForGlobalAllocTies`,
      // so the `global_alloc` allocno set and tie groups reflect the final
      // post-`local_alloc` residual rather than transient local stealers.
      bool has_pure_local_mismatch = false;
      for (int mp : eval.mismatched_pseudos) {
        if (const auto sit = eval.sim_hr.find(mp); sit != eval.sim_hr.end() && sit->second >= 0) {
          has_pure_local_mismatch = true;
          break;
        }
      }
      if (!tried_global_tie_reorder && !has_pure_local_mismatch && !eval.unalloc_locals.empty()) {
        tried_global_tie_reorder = true;
        if (TryReorderAllocatedPseudosForGlobalAllocTies(mips_cfg, eval.unalloc_locals, &view,
                                                         all_parsed_blocks_ptr, out, pun_n_sets)) {
          reordered_for_global_ties = true;
          break;
        }
      }

      // First try resolving any mismatched single-member `$fp` (`30`) local via
      // disjoint-block coalescing (`local-alloc.c:2122-2128`), and among
      // remaining mismatched quantities prioritize causal stealers ahead of
      // bumped-up victims (`local-alloc.c:2158-2182` scans hard regs ascending):
      //   tier 0: Pass 1 suggested-register stealer
      //   tier 1: lower-register stealer (`eff_got >= 0 && (exp < 0 || eff_got < exp)`)
      //   tier 2: victim (`eff_got > exp` or `eff_got < 0`), tie-breaking by `min_hr`.
      std::vector<std::tuple<int, int, int>> ordered_qtys;
      bool handled_fp_coalesce = false;
      for (int q : eval.mismatched_qtys) {
        const LocalBlockQty& qty = eval.model->qtys[q];
        int min_hr = 1000;
        bool all_fp = true;
        bool is_sugg_steal = false;
        bool is_lower_steal = false;
        for (int p : qty.member_regs) {
          const int got = eval.sim_hr.at(p);
          if (view.synthetic_spill_pseudos.contains(p)) {
            if (got >= 0 && qty.calls_crossed > 0) {
              is_lower_steal = true;
            }
            continue;
          }
          int eff_got = got;
          if (eff_got < 0 && view.cached_global_sim.has_value() &&
              p < static_cast<int>(view.cached_global_sim->reg_renumber.size())) {
            eff_got = view.cached_global_sim->reg_renumber[p];
          }
          if (auto it = eval.model->target_hr_by_pseudo.find(p);
              it != eval.model->target_hr_by_pseudo.end() && it->second >= 0) {
            min_hr = std::min(min_hr, it->second);
            if (it->second != kFramePointerRegno) {
              all_fp = false;
            }
            if (eff_got >= 0 && eff_got != it->second) {
              if (got >= 0 && (qty.phys_copy_sugg.TestBit(got) || qty.phys_sugg.TestBit(got))) {
                is_sugg_steal = true;
              }
              if (eff_got < it->second) {
                is_lower_steal = true;
              }
            }
          }
        }
        if (all_fp && min_hr == kFramePointerRegno) {
          if (qty.member_regs.size() == 1 &&
              !view.synthetic_spill_pseudos.contains(qty.first_reg)) {
            if (const auto fp_coal = TryCoalesceDisjointBlockFramePointerLocal(b, qty.first_reg,
                                                                               view, coalesce_into);
                fp_coal.has_value()) {
              coalesce_into[fp_coal->first] = fp_coal->second;
              handled_fp_coalesce = true;
              break;
            }
          }
          continue;
        }
        const int causal_tier = is_sugg_steal ? 0 : (is_lower_steal ? 1 : 2);
        ordered_qtys.emplace_back(causal_tier, min_hr, q);
      }
      if (handled_fp_coalesce || ordered_qtys.empty()) {
        continue;
      }
      std::sort(ordered_qtys.begin(), ordered_qtys.end());

      LazySched1ProbeMode sched1_mode_probe{
          .compute = [&]() -> Sched1ProbeMode {
            if (!mips_cfg.runs_sched1) {
              return Sched1ProbeMode::kNone;
            }
            Sched1ProbeMode mode = Sched1ProbeMode::kNone;
            const std::array<size_t, 1> check_b = {b};
            const bool sim_b_has_deleted =
                b < view.sim_blocks.size() &&
                std::any_of(view.sim_blocks[b].begin(), view.sim_blocks[b].end(),
                            [](const RtlPatternAndNotes& pn) {
                              return pn.pattern.op == RtlOp::kNote &&
                                     (pn.pattern.str_val == "NOTE_INSN_DELETED" ||
                                      (!pn.pattern.generic_items.empty() &&
                                       pn.pattern.generic_items[0].text == "NOTE_INSN_DELETED"));
                            });
            const bool sim_ok =
                sim_b_has_deleted
                    ? ArePreAllocBlocksSched1Achievable(view.sim_cfg, check_b, view.sim_blocks,
                                                        /*extra_rewrite=*/{}, profile,
                                                        /*update_reg_notes=*/true)
                    : IsPreAllocCfgBlocksSched1Achievable(view.sim_cfg, check_b, profile,
                                                          &view.live_blocks);
            if (sim_ok) {
              mode = Sched1ProbeMode::kSimBlocks;
            } else {
              const bool raw_identical_to_sim =
                  !sim_b_has_deleted && view.sim_blocks == all_parsed_blocks &&
                  b < view.live_blocks.size() && view.live_blocks[b] == all_parsed_blocks[b];
              if (!raw_identical_to_sim &&
                  ArePreAllocBlocksSched1Achievable(*out, check_b, all_parsed_blocks,
                                                    /*extra_rewrite=*/{}, profile,
                                                    /*update_reg_notes=*/false)) {
                mode = Sched1ProbeMode::kRawBlocks;
              }
            }
            return mode;
          },
      };

      absl::btree_set<int> mixed_base_local_members;
      if (eval.model.has_value()) {
        AddMixedBaseLocalQtyMembers(*eval.model, view.synthetic_spill_pseudos,
                                    &mixed_base_local_members);
      }
      absl::btree_set<int> effective_base_unalloc_locals = eval.unalloc_locals;
      effective_base_unalloc_locals.insert(mixed_base_local_members.begin(),
                                           mixed_base_local_members.end());
      absl::btree_set<std::pair<int, int>> iter_tested_pairs;
      LocalBlockDemoteSharedCache block_demote_cache;
      for (const auto& [causal_tier, min_hr, target_q] : ordered_qtys) {
        (void)causal_tier;
        (void)min_hr;
        const LocalBlockQty& tqty = eval.model->qtys[target_q];
        bool resolved_via_coalesce = false;
        for (int mp : tqty.member_regs) {
          // Members of a mixed-base multi-member local quantity are handed
          // atomically to `global_alloc` (`local-alloc.c:1541-1565`,
          // `EnforceBlockAllocQuantityAtomicity`) rather than resolved via
          // single-member local coalescing.
          if (view.synthetic_spill_pseudos.contains(mp) || !eval.mismatched_pseudos.contains(mp) ||
              mixed_base_local_members.contains(mp)) {
            continue;
          }
          const auto tit = eval.model->target_hr_by_pseudo.find(mp);
          if (tit == eval.model->target_hr_by_pseudo.end() || tit->second < 2 ||
              tit->second >= 64 || tit->second == kFramePointerRegno) {
            continue;
          }
          const auto coal = TryCoalesceMismatchedLocalQty(
              b, mp, tit->second, eval.total_mismatches, profile, mips_cfg, gp64, fp64,
              sched1_mode_probe, *out, reload_spill_offsets, effective_base_unalloc_locals,
              eval.sim_hr, all_parsed_blocks, &view, &iter_tested_pairs,
              &sched1_rejected_by_block[b]);
          if (coal.has_value()) {
            coalesce_into[coal->first] = coal->second;
            resolved_via_coalesce = true;
            break;
          }
        }
        if (resolved_via_coalesce) {
          break;
        }

        const LocalResolutionAction act = SelectLocalDemotionWithModel(
            b, target_q, eval, effective_base_unalloc_locals, profile, mips_cfg, gp64, fp64,
            sched1_mode_probe, *out, all_parsed_blocks, &view, &block_demote_cache);
        if (!act.Empty()) {
          for (const auto& [cp, ctarget] : act.coalesces) {
            coalesce_into[cp] = ctarget;
          }
          for (const auto& [dp, dhr] : act.demotes) {
            demote_to_hr[dp] = dhr;
          }
          break;
        }
      }
    }

    if (reordered_for_global_ties) {
      for (auto& s : sched1_rejected_by_block) {
        s.clear();
      }
      continue;
    }

    if (coalesce_into.empty() && demote_to_hr.empty() && mips_cfg.runs_sched1 &&
        sched1_repairs < 2) {
      const sched_model::MachineModel mm = sched_model::MachineModel::FromProfile(profile);
      const sched_model::RegFacts sim_base_facts =
          sched_model::RegFacts::FromPrecomputedLiveness(view.sim_cfg, &view.live_blocks);
      for (size_t b = 0; b < all_parsed_blocks.size(); ++b) {
        const absl::btree_map<int, int> rep =
            TryRepairUnachievableSched1Block(b, profile, mips_cfg, gp64, fp64, &view);
        if (!rep.empty()) {
          for (const auto& [rp, rhr] : rep) {
            demote_to_hr[rp] = rhr;
          }
          ++sched1_repairs;
          break;
        }
        const absl::btree_map<int, int> coal = TryCoalesceDisjointSameHrPseudosForSched1(
            b, profile, mips_cfg, gp64, fp64, all_parsed_blocks, mm, sim_base_facts, &view);
        if (!coal.empty()) {
          for (const auto& [drop_p, keep_p] : coal) {
            coalesce_into[drop_p] = keep_p;
          }
          ++sched1_repairs;
          break;
        }
      }
    }

    if (!ApplyLocalResolutionRewrites(coalesce_into, demote_to_hr, gp64, all_parsed_blocks_ptr, out,
                                      pun_n_sets)) {
      break;
    }
    if (!coalesce_into.empty()) {
      for (auto& s : sched1_rejected_by_block) {
        for (auto it = s.begin(); it != s.end();) {
          if (coalesce_into.contains(it->first) || coalesce_into.contains(it->second)) {
            it = s.erase(it);
          } else {
            ++it;
          }
        }
      }
    }
  }
}

// Enforces GCC 2.7.2's `local-alloc.c:2092-2093` birth/death invariant
// (`born_index >= 0 && born_index <= dead_index`) directly via
// `BuildSingleBlockLocalAllocModel(..., &unclosed_qty_pseudos)`: any
// single-block local pseudo whose raw notes leave its quantity unclosed
// (missing `REG_DEAD`/`REG_UNUSED`, or redefined after death without a closing
// death note) is either coalesced with its same-insn RMW successor or demoted
// to its hard register (preserving plain return self-copies, indirect call
// targets whose `CALL_INSN` death note is reconstructed by `local_alloc_model`,
// and multi-use `FP_REGS` pseudos copied into O32 GPR call args per
// `cse.c:481-486`).
bool ResolveDeathlessLocalPseudos(
    const CompilationProfile& profile, const ParsedCompilerFlags& compiler_flags, bool gp64,
    RtlControlFlowGraph* out, std::vector<std::vector<RtlPatternAndNotes>>* all_parsed_blocks_ptr,
    absl::btree_map<int, int>* pun_n_sets = nullptr) {
  auto& all_parsed_blocks = *all_parsed_blocks_ptr;
  if (!CfgHasAnyDeathNotes(all_parsed_blocks)) {
    return false;
  }

  const MipsTargetConfig mips_cfg = ExtractMipsTargetConfig(compiler_flags);
  bool any_modified = false;

  for (int iter = 0; iter < 8; ++iter) {
    RtlControlFlowGraph raw_probe = *out;
    std::vector<std::vector<RtlPatternAndNotes>> raw_parsed;
    std::vector<std::vector<uint8_t>> raw_valid;
    SyncLiveProbeFromParsedBlocks(profile, all_parsed_blocks, &raw_probe,
                                  /*update_reg_notes=*/false, &raw_parsed, &raw_valid,
                                  /*skip_instruction_string_formatting=*/true);
    const MipsCfgRegAllocSummary raw_sum =
        AnalyzeCfgForMipsRegAlloc(raw_probe, raw_probe, mips_cfg, &raw_parsed, &raw_valid);
    bool any_potential_deathless = false;
    for (const auto& [p, s] : raw_sum.pseudo_summaries) {
      if (s.blocks_referenced.size() == 1 && s.has_set_in_block &&
          !raw_sum.live_at_any_block_start.contains(p) && out->sideband.reg_renumber.contains(p) &&
          out->sideband.reg_renumber.at(p) >= 0 &&
          (s.note_deaths == 0 || s.alive_after_redef || s.death_insn_idx <= s.def_insn_idx)) {
        any_potential_deathless = true;
        break;
      }
    }
    if (!any_potential_deathless) {
      break;
    }
    RtlControlFlowGraph live_probe = *out;
    std::vector<std::vector<RtlPatternAndNotes>> live_parsed;
    SyncLiveProbeFromParsedBlocks(profile, all_parsed_blocks, &live_probe,
                                  /*update_reg_notes=*/true, &live_parsed,
                                  /*out_live_valid=*/nullptr,
                                  /*skip_instruction_string_formatting=*/true);

    absl::btree_map<int, const RtlExpr*> sample_expr;
    absl::btree_set<int> equiv_pseudos;
    for (const auto& blk : all_parsed_blocks) {
      for (const RtlPatternAndNotes& pn : blk) {
        pn.pattern.Visit([&](const RtlExpr& n) {
          if (n.IsPseudoReg()) {
            sample_expr.try_emplace(n.RegNo(), &n);
          }
        });
        for (const RtlRegNote& note : pn.reg_notes) {
          if (note.kind == RtlMachineMode::kRegEquiv) {
            NoteStores(pn.pattern, [&](const RtlExpr& dest, const RtlExpr&) {
              if (const RtlExpr* u = UnwrapNoteStoresDest(dest); u != nullptr && u->IsPseudoReg()) {
                equiv_pseudos.insert(u->RegNo());
              }
            });
          }
        }
      }
    }

    // Prepare a relaxed copy of `raw_probe` / `raw_sum` so
    // `BuildSingleBlockLocalAllocModel` runs `local-alloc.c:block_alloc`
    // birth/death tracking on every single-block pseudo with `has_set_in_block`
    // (including those with `note_deaths == 0` or `alive_after_redef`).
    RtlControlFlowGraph raw_check = raw_probe;
    absl::btree_map<int, PseudoLivenessSummary> relaxed_sums = raw_sum.pseudo_summaries;
    for (auto& [p, s] : relaxed_sums) {
      if (s.blocks_referenced.size() == 1 && s.has_set_in_block &&
          out->sideband.reg_renumber.contains(p) && out->sideband.reg_renumber.at(p) >= 0) {
        raw_check.sideband.reg_n_deaths[p] = 1;
        raw_check.sideband.reg_n_refs[p] = std::max(1, raw_check.sideband.reg_n_refs[p]);
        s.used_before_set = false;
        s.alive_after_redef = false;
        s.note_deaths = 1;
      }
    }

    absl::btree_map<int, int> coalesce_into;
    absl::btree_map<int, int> demote_to_hr;

    for (size_t b = 0; b < all_parsed_blocks.size(); ++b) {
      absl::btree_set<int> unclosed_pseudos;
      // Match `ParseBlockInsnsForLocalAlloc` (`local_alloc_model.cc:151-155`):
      // use `raw_parsed[b]` notes on non-call insns and `live_parsed[b]` notes
      // on `CALL_INSN`s so indirect-call target death notes are preserved.
      std::vector<RtlPatternAndNotes> merged_block_insns;
      const std::vector<RtlPatternAndNotes>* pre_parsed_ptr = nullptr;
      if (b < raw_parsed.size()) {
        merged_block_insns = raw_parsed[b];
        if (b < live_parsed.size()) {
          for (size_t i = 0; i < merged_block_insns.size() && i < live_parsed[b].size(); ++i) {
            if (ExprContainsOp(merged_block_insns[i].pattern, RtlOp::kCall)) {
              merged_block_insns[i].reg_notes = live_parsed[b][i].reg_notes;
            }
          }
        }
        pre_parsed_ptr = &merged_block_insns;
      }
      BuildSingleBlockLocalAllocModel(
          b, &raw_check, live_probe, mips_cfg, raw_sum.live_at_any_block_start, relaxed_sums,
          raw_sum.pseudo_modes, /*float_pseudo_reg_classes=*/{}, /*bump_caller_saves_refs=*/false,
          /*include_scratch_only_blocks=*/false, &unclosed_pseudos, pre_parsed_ptr);
      if (unclosed_pseudos.empty()) {
        continue;
      }

      const auto& blk = all_parsed_blocks[b];
      absl::btree_map<int, size_t> first_mention;
      absl::btree_map<int, size_t> last_def;
      absl::btree_map<int, size_t> last_read;
      for (size_t i = 0; i < blk.size(); ++i) {
        if (blk[i].pattern.op == RtlOp::kNote) {
          continue;
        }
        absl::btree_set<int> used;
        absl::btree_set<int> defs;
        CollectInsnElementUsesAndDefs(blk[i].pattern, &used, &defs, nullptr, nullptr);
        for (int p : defs) {
          first_mention.try_emplace(p, i);
          last_def[p] = i;
        }
        for (int p : used) {
          first_mention.try_emplace(p, i);
          last_read[p] = i;
        }
      }

      for (int p : unclosed_pseudos) {
        if (coalesce_into.contains(p) || demote_to_hr.contains(p)) {
          continue;
        }
        const auto rit = out->sideband.reg_renumber.find(p);
        if (rit == out->sideband.reg_renumber.end() || rit->second < 0) {
          continue;
        }
        const int hr = rit->second;
        int coal_partner = -1;
        bool coal_into_partner = false;
        const auto lrit = last_read.find(p);
        const auto fmit = first_mention.find(p);
        const auto spit = sample_expr.find(p);
        if (lrit != last_read.end() && spit != sample_expr.end() && !equiv_pseudos.contains(p) &&
            !ContainsCallOp(blk[lrit->second].pattern)) {
          const size_t ri = lrit->second;
          NoteStores(blk[ri].pattern, [&](const RtlExpr& dest, const RtlExpr& setter) {
            if (coal_partner >= 0 || setter.op == RtlOp::kClobber) {
              return;
            }
            const RtlExpr* d = UnwrapNoteStoresDest(dest);
            if (d == nullptr || !d->IsPseudoReg()) {
              return;
            }
            const int p2 = d->RegNo();
            if (p2 == p || equiv_pseudos.contains(p2) || coalesce_into.contains(p2) ||
                demote_to_hr.contains(p2)) {
              return;
            }
            const auto r2it = out->sideband.reg_renumber.find(p2);
            const auto s2it = raw_sum.pseudo_summaries.find(p2);
            if (r2it == out->sideband.reg_renumber.end() || r2it->second != hr ||
                s2it == raw_sum.pseudo_summaries.end() || d->mode != spit->second->mode ||
                d->raw_mode != spit->second->raw_mode || d->flags != spit->second->flags) {
              return;
            }
            const auto fm2it = first_mention.find(p2);
            if (s2it->second.blocks_referenced.size() == 1 && fm2it != first_mention.end() &&
                fm2it->second >= ri) {
              coal_partner = p2;
              return;
            }
            // Mirrors `flow.c:2506` + `local-alloc.c:1370-1390, 2092-2093`: a
            // pre-`alter_reg` no-op self-move bracket `(set p2 p2) ; ... ;
            // (set p2 p2)` suppresses `REG_DEAD` on the closing copy; when web
            // splitting separated the inner subrange into a deathless single-
            // block pseudo `p` with identical `(hr, mode, flags)`, no def of
            // `p` at/after `ri`, and `p2` untouched between `fi` and `ri`,
            // coalesce `p` back into `p2`.
            if (fmit != first_mention.end() && fmit->second < ri &&
                (!last_def.contains(p) || last_def.at(p) < ri) && blk[ri].pattern.IsSet() &&
                blk[ri].pattern.children.size() == 2 && blk[ri].pattern.SetDest().IsPseudoReg() &&
                blk[ri].pattern.SetDest().RegNo() == p2 && blk[ri].pattern.SetSrc().IsPseudoReg() &&
                blk[ri].pattern.SetSrc().RegNo() == p && blk[fmit->second].pattern.IsSet() &&
                blk[fmit->second].pattern.children.size() == 2 &&
                blk[fmit->second].pattern.SetDest().IsPseudoReg() &&
                blk[fmit->second].pattern.SetDest().RegNo() == p &&
                blk[fmit->second].pattern.SetSrc().IsPseudoReg() &&
                blk[fmit->second].pattern.SetSrc().RegNo() == p2) {
              bool p2_mentioned_between = false;
              for (size_t k = fmit->second + 1; k < ri; ++k) {
                if (blk[k].pattern.ContainsReg(p2) ||
                    std::any_of(blk[k].reg_notes.begin(), blk[k].reg_notes.end(),
                                [p2](const RtlRegNote& n) { return n.datum.ContainsReg(p2); })) {
                  p2_mentioned_between = true;
                  break;
                }
              }
              if (!p2_mentioned_between) {
                coal_partner = p2;
                coal_into_partner = true;
              }
            }
          });
        }
        if (coal_partner >= 0) {
          if (coal_into_partner) {
            coalesce_into[p] = coal_partner;
          } else {
            coalesce_into[std::max(p, coal_partner)] = std::min(p, coal_partner);
          }
          continue;
        }

        // Preserve plain return self-copies `(set (reg/i:M hr) (reg:M p))` and
        // multi-use `FP_REGS` pseudos copied into outgoing O32 GPR call args
        // (`cse.c:481-486`); demote all other unclosed locals.
        bool must_demote = true;
        if (lrit != last_read.end() && last_def.contains(p) && lrit->second > last_def.at(p)) {
          const RtlExpr& rpat = blk[lrit->second].pattern;
          const bool is_plain_ret_copy =
              rpat.IsSet() && rpat.children.size() == 2 && rpat.SetDest().IsHardReg() &&
              rpat.SetDest().flags.integrated && rpat.SetDest().RegNo() == hr &&
              rpat.SetSrc().IsPseudoReg() && rpat.SetSrc().RegNo() == p;
          if (is_plain_ret_copy) {
            must_demote = false;
          } else if (hr >= kFirstFprRegnum && hr <= kLastFprRegnum && !ContainsCallOp(rpat)) {
            for (size_t k = last_def.at(p) + 1; k < lrit->second; ++k) {
              const RtlExpr& kpat = blk[k].pattern;
              if (kpat.IsSet() && kpat.children.size() == 2 && kpat.SetDest().IsHardReg() &&
                  kpat.SetDest().RegNo() >= 4 && kpat.SetDest().RegNo() <= 7 &&
                  kpat.SetSrc().IsPseudoReg() && kpat.SetSrc().RegNo() == p) {
                must_demote = false;
                break;
              }
            }
          }
        }
        if (must_demote) {
          demote_to_hr[p] = hr;
        }
      }
    }

    if (!ApplyLocalResolutionRewrites(coalesce_into, demote_to_hr, gp64, all_parsed_blocks_ptr, out,
                                      pun_n_sets)) {
      break;
    }
    any_modified = true;
  }
  return any_modified;
}

absl::btree_set<int> CollectBlockedCoalescePseudos(
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks,
    bool include_reg_equiv = true) {
  absl::btree_set<int> blocked;
  auto collect_dest = [&](const RtlExpr& pat) {
    auto mark_lhs = [&](const RtlExpr& lhs) {
      const RtlExpr* cur = &lhs;
      while ((cur->op == RtlOp::kSubreg || cur->op == RtlOp::kStrictLowPart ||
              cur->op == RtlOp::kZeroExtract || cur->op == RtlOp::kSignExtract) &&
             !cur->children.empty()) {
        cur = &cur->children[0];
      }
      if (cur->IsPseudoReg()) {
        blocked.insert(cur->RegNo());
      }
    };
    if ((pat.op == RtlOp::kSet || pat.op == RtlOp::kClobber) && !pat.children.empty()) {
      mark_lhs(pat.children[0]);
    } else if (pat.op == RtlOp::kParallel) {
      for (const RtlExpr& elem : pat.children) {
        if ((elem.op == RtlOp::kSet || elem.op == RtlOp::kClobber) && !elem.children.empty()) {
          mark_lhs(elem.children[0]);
        }
      }
    }
  };
  for (const auto& blk : all_parsed_blocks) {
    for (const RtlPatternAndNotes& pn : blk) {
      bool insn_blocks_defs = false;
      for (const RtlRegNote& note : pn.reg_notes) {
        if ((include_reg_equiv && note.kind == RtlMachineMode::kRegEquiv) ||
            (note.kind == RtlMachineMode::kRegLibcall &&
             !(pn.pattern.op == RtlOp::kClobber && pn.pattern.children.size() == 1 &&
               pn.pattern.children[0].IsPseudoReg() && pn.pattern.children[0].flags.volatil)) ||
            (note.kind == RtlMachineMode::kRegRetval &&
             !(pn.pattern.IsSet() && pn.pattern.SetDest().IsPseudoReg() &&
               pn.pattern.SetDest().flags.volatil))) {
          insn_blocks_defs = true;
        }
        if (note.kind == RtlMachineMode::kRegNoConflict) {
          note.datum.Visit([&](const RtlExpr& n) {
            if (n.IsPseudoReg()) {
              blocked.insert(n.RegNo());
            }
          });
        }
      }
      if (insn_blocks_defs) {
        collect_dest(pn.pattern);
      }
    }
  }
  // Mirrors `config/mips/mips.md:386-405` (`adddi3`/`subdi3` `gen_reg_rtx`
  // scratch clobbers) and `flow.c:2024-2055`: a pseudo whose sole pattern
  // occurrence(s) are `(clobber (reg:M p))` inside a non-call `PARALLEL` (with
  // zero reads or `SET`s anywhere in the CFG) is a dedicated single-insn
  // scratch temporary and can never alias a value-carrying pseudo in another
  // block (nor a fallthrough reload scratch).
  absl::btree_set<int> parallel_clobber_pseudos;
  absl::btree_set<int> non_clobber_pseudos;
  absl::btree_set<int> parallel_unused_set_pseudos;
  absl::btree_set<int> non_unused_parallel_set_pseudos;
  for (const auto& blk : all_parsed_blocks) {
    for (const RtlPatternAndNotes& pn : blk) {
      if (pn.pattern.op == RtlOp::kParallel && !ContainsCallOp(pn.pattern)) {
        int set_count = 0;
        for (const RtlExpr& elem : pn.pattern.children) {
          if (elem.IsSet()) {
            ++set_count;
          }
        }
        for (const RtlExpr& elem : pn.pattern.children) {
          if (elem.op == RtlOp::kClobber && elem.children.size() == 1 &&
              elem.children[0].IsPseudoReg()) {
            parallel_clobber_pseudos.insert(elem.children[0].RegNo());
            non_unused_parallel_set_pseudos.insert(elem.children[0].RegNo());
          } else if (set_count >= 2 && elem.IsSet() && elem.SetDest().IsPseudoReg()) {
            const int dst_p = elem.SetDest().RegNo();
            non_clobber_pseudos.insert(dst_p);
            const bool has_reg_unused =
                std::any_of(pn.reg_notes.begin(), pn.reg_notes.end(), [dst_p](const RtlRegNote& n) {
                  return n.kind == RtlMachineMode::kRegUnused && n.datum.IsPseudoReg() &&
                         n.datum.RegNo() == dst_p;
                });
            if (has_reg_unused) {
              parallel_unused_set_pseudos.insert(dst_p);
            } else {
              non_unused_parallel_set_pseudos.insert(dst_p);
            }
            elem.SetSrc().Visit([&](const RtlExpr& n) {
              if (n.IsPseudoReg()) {
                non_clobber_pseudos.insert(n.RegNo());
                non_unused_parallel_set_pseudos.insert(n.RegNo());
              }
            });
          } else {
            elem.Visit([&](const RtlExpr& n) {
              if (n.IsPseudoReg()) {
                non_clobber_pseudos.insert(n.RegNo());
                non_unused_parallel_set_pseudos.insert(n.RegNo());
              }
            });
          }
        }
      } else {
        pn.pattern.Visit([&](const RtlExpr& n) {
          if (n.IsPseudoReg()) {
            non_clobber_pseudos.insert(n.RegNo());
            non_unused_parallel_set_pseudos.insert(n.RegNo());
          }
        });
      }
      for (const RtlExpr& fu : pn.call_fusage) {
        fu.Visit([&](const RtlExpr& n) {
          if (n.IsPseudoReg()) {
            non_unused_parallel_set_pseudos.insert(n.RegNo());
          }
        });
      }
    }
  }
  for (int p : parallel_clobber_pseudos) {
    if (!non_clobber_pseudos.contains(p)) {
      blocked.insert(p);
    }
  }
  for (int p : parallel_unused_set_pseudos) {
    if (!non_unused_parallel_set_pseudos.contains(p)) {
      blocked.insert(p);
    }
  }
  return blocked;
}

const RtlExpr* ExtractSingleSetForRmw(const RtlExpr& pat) {
  if (pat.op == RtlOp::kSet && pat.children.size() == 2) {
    return &pat;
  }
  if (pat.op == RtlOp::kParallel) {
    const RtlExpr* found = nullptr;
    for (const RtlExpr& elem : pat.children) {
      if (elem.op == RtlOp::kSet && elem.children.size() == 2) {
        if (found != nullptr) {
          return nullptr;
        }
        found = &elem;
      } else if (elem.op != RtlOp::kClobber && elem.op != RtlOp::kUse) {
        return nullptr;
      }
    }
    return found;
  }
  return nullptr;
}

void CollectRmwMatchingReadPseudos(const RtlPatternAndNotes& pn, const RtlExpr& single_set,
                                   const RtlExpr& dst, int hr, const RtlControlFlowGraph& out,
                                   const absl::btree_set<int>& blocked,
                                   std::vector<int>* read_cands) {
  if (pn.pattern.op == RtlOp::kSet && single_set.children[1].IsPseudoReg()) {
    return;
  }
  auto walk = [&](const auto& self, const RtlExpr& n, bool inside_mem) -> void {
    if (n.op == RtlOp::kMem) {
      for (const RtlExpr& ch : n.children) {
        self(self, ch, /*inside_mem=*/true);
      }
      return;
    }
    if (!n.IsPseudoReg()) {
      for (const RtlExpr& ch : n.children) {
        self(self, ch, inside_mem);
      }
      return;
    }
    const int p_r = n.RegNo();
    if (inside_mem || p_r == dst.RegNo() || blocked.contains(p_r) || n.mode != dst.mode ||
        n.raw_mode != dst.raw_mode || n.flags != dst.flags) {
      return;
    }
    const auto rit = out.sideband.reg_renumber.find(p_r);
    if (rit == out.sideband.reg_renumber.end() || rit->second != hr) {
      return;
    }
    read_cands->push_back(p_r);
  };
  walk(walk, single_set.children[1], /*inside_mem=*/false);
  if (pn.pattern.op == RtlOp::kParallel) {
    for (const RtlExpr& elem : pn.pattern.children) {
      if (elem.op == RtlOp::kUse && !elem.children.empty()) {
        walk(walk, elem.children[0], /*inside_mem=*/false);
      }
    }
  }
}

// Mirrors GCC 2.7.2 `stupid.c:114-239, 462-540` (`stupid_life_analysis` linear
// SUID timeline): at `-O0`, coalesces same-`reg_renumber` RMW pseudos `(p_r,
// p_w)` whenever `p_r`'s linear SUID span overlaps or immediately precedes `p_w`.
void CoalesceO0SameRegRenumberRmwPseudos(
    bool gp64, RtlControlFlowGraph* out,
    std::vector<std::vector<RtlPatternAndNotes>>* all_parsed_blocks_ptr) {
  auto& all_parsed_blocks = *all_parsed_blocks_ptr;
  const size_t nblocks = all_parsed_blocks.size();
  auto is_non_note_suid = [](const RtlPatternAndNotes& pn) {
    return pn.pattern.op != RtlOp::kNote && pn.pattern.op != RtlOp::kAddrVec &&
           pn.pattern.op != RtlOp::kAddrDiffVec;
  };
  std::vector<bool> block_needs_label;
  std::vector<int> trailing_suids;
  ComputeO0BlockSuidOffsets(*out, all_parsed_blocks, &block_needs_label, &trailing_suids);

  const absl::btree_set<int> blocked = CollectBlockedCoalescePseudos(all_parsed_blocks);
  absl::btree_map<int, int> stupid_max_suid;
  absl::btree_map<int, absl::btree_set<int>> stupid_set_suids;
  int build_suid = 0;
  for (size_t b = 0; b < nblocks; ++b) {
    if (block_needs_label[b]) {
      ++build_suid;
    }
    for (const RtlPatternAndNotes& pn : all_parsed_blocks[b]) {
      ++build_suid;
      if (!is_non_note_suid(pn)) {
        continue;
      }
      const int s = build_suid;
      auto record_use = [&](const RtlExpr& n) {
        if (n.IsPseudoReg()) {
          int& mx = stupid_max_suid[n.RegNo()];
          mx = std::max(mx, s);
        }
      };
      pn.pattern.Visit(record_use);
      for (const RtlExpr& fu : pn.call_fusage) {
        fu.Visit(record_use);
      }
      auto record_set = [&](const RtlExpr& elem) {
        if (elem.op == RtlOp::kSet && !elem.children.empty()) {
          const RtlExpr& d = elem.children[0];
          if (d.IsPseudoReg()) {
            stupid_set_suids[d.RegNo()].insert(s);
          } else if (d.IsSubreg() && !d.children.empty() && d.children[0].IsPseudoReg()) {
            stupid_set_suids[d.children[0].RegNo()].insert(s);
          }
        }
      };
      if (pn.pattern.op == RtlOp::kSet) {
        record_set(pn.pattern);
      } else if (pn.pattern.op == RtlOp::kParallel) {
        for (const RtlExpr& elem : pn.pattern.children) {
          record_set(elem);
        }
      }
    }
    build_suid += trailing_suids[b];
  }

  absl::btree_map<int, int> parent;
  auto find_root = [&](int r) {
    int cur = r;
    while (true) {
      const auto it = parent.find(cur);
      if (it == parent.end() || it->second == cur) {
        return cur;
      }
      cur = it->second;
    }
  };
  int scan_suid = 0;
  for (size_t b = 0; b < nblocks; ++b) {
    if (block_needs_label[b]) {
      ++scan_suid;
    }
    for (const RtlPatternAndNotes& pn : all_parsed_blocks[b]) {
      const int cur_suid = ++scan_suid;
      if (!is_non_note_suid(pn) || ContainsCallOp(pn.pattern)) {
        continue;
      }
      const RtlExpr* single_set = ExtractSingleSetForRmw(pn.pattern);
      if (single_set == nullptr || !single_set->children[0].IsPseudoReg()) {
        continue;
      }
      const RtlExpr& dst = single_set->children[0];
      const int p_w = dst.RegNo();
      const auto wit = out->sideband.reg_renumber.find(p_w);
      if (blocked.contains(p_w) || wit == out->sideband.reg_renumber.end() || wit->second < 0) {
        continue;
      }
      std::vector<int> read_cands;
      CollectRmwMatchingReadPseudos(pn, *single_set, dst, wit->second, *out, blocked, &read_cands);
      for (int p_r : read_cands) {
        const int root_r = find_root(p_r);
        const int root_w = find_root(p_w);
        if (root_r == root_w) {
          continue;
        }
        bool has_dead = false;
        for (const RtlRegNote& note : pn.reg_notes) {
          if (note.kind == RtlMachineMode::kRegDead && note.datum.IsPseudoReg() &&
              find_root(note.datum.RegNo()) == root_r) {
            has_dead = true;
            break;
          }
        }
        if (has_dead) {
          continue;
        }
        const auto sets_it = stupid_set_suids.find(root_r);
        const bool born_at_prev =
            sets_it != stupid_set_suids.end() && sets_it->second.contains(cur_suid - 1);
        if (stupid_max_suid[root_r] > cur_suid || born_at_prev) {
          const int keep = std::min(root_r, root_w);
          const int drop = std::max(root_r, root_w);
          parent[drop] = keep;
          parent[keep] = keep;
          stupid_max_suid[keep] = std::max(stupid_max_suid[keep], stupid_max_suid[drop]);
          if (const auto dit = stupid_set_suids.find(drop); dit != stupid_set_suids.end()) {
            stupid_set_suids[keep].insert(dit->second.begin(), dit->second.end());
          }
        }
      }
    }
    scan_suid += trailing_suids[b];
  }

  absl::btree_map<int, int> coalesce_into;
  for (const auto& [regno, _] : parent) {
    const int root = find_root(regno);
    if (root != regno) {
      coalesce_into[regno] = root;
    }
  }
  ApplyLocalResolutionRewrites(coalesce_into, /*demote_to_hr=*/{}, gp64, all_parsed_blocks_ptr,
                               out);
}

struct PseudoShapeInfo {
  RtlMachineMode mode = RtlMachineMode::kNone;
  std::string raw_mode;
  RtlFlags flags;
  bool uniform_shape = true;
  bool has_flags = false;
  absl::btree_set<size_t> blocks_ref;
  absl::btree_set<size_t> def_blocks;
  absl::btree_set<size_t> read_blocks;
};

absl::btree_map<int, PseudoShapeInfo> CollectPseudoShapes(
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks) {
  absl::btree_map<int, PseudoShapeInfo> shapes;
  for (size_t b = 0; b < all_parsed_blocks.size(); ++b) {
    for (const RtlPatternAndNotes& pn : all_parsed_blocks[b]) {
      if (pn.pattern.op == RtlOp::kNote) {
        continue;
      }
      auto scan = [&](const auto& self, const RtlExpr& e, bool in_dst) -> void {
        if (e.op == RtlOp::kSet && e.children.size() >= 2) {
          self(self, e.children[0], /*in_dst=*/true);
          for (size_t k = 1; k < e.children.size(); ++k) {
            self(self, e.children[k], /*in_dst=*/false);
          }
          return;
        }
        if (e.op == RtlOp::kClobber && !e.children.empty()) {
          self(self, e.children[0], /*in_dst=*/e.children[0].op != RtlOp::kMem);
          return;
        }
        if (in_dst && e.op == RtlOp::kMem) {
          for (const RtlExpr& ch : e.children) {
            self(self, ch, /*in_dst=*/false);
          }
          return;
        }
        if (e.IsPseudoReg()) {
          PseudoShapeInfo& info = shapes[e.RegNo()];
          info.blocks_ref.insert(b);
          if (info.mode == RtlMachineMode::kNone) {
            info.mode = e.mode;
            info.raw_mode = e.raw_mode;
            info.flags = e.flags;
          } else if (info.mode != e.mode || info.raw_mode != e.raw_mode || info.flags != e.flags) {
            info.uniform_shape = false;
          }
          if (e.flags.Any()) {
            info.has_flags = true;
          }
          if (in_dst) {
            info.def_blocks.insert(b);
          } else {
            info.read_blocks.insert(b);
          }
          return;
        }
        for (const RtlExpr& ch : e.children) {
          self(self, ch,
               in_dst && (e.op == RtlOp::kSubreg || e.op == RtlOp::kStrictLowPart ||
                          e.op == RtlOp::kZeroExtract || e.op == RtlOp::kSignExtract));
        }
      };
      scan(scan, pn.pattern, /*in_dst=*/false);
      for (const RtlExpr& fu : pn.call_fusage) {
        scan(scan, fu, /*in_dst=*/false);
      }
    }
  }
  return shapes;
}

// Mirrors GCC 2.7.2 `global.c:834-883` (`prune_preferences`): returns hard
// registers preferred by `allocno` after removing conflicts, fixed/call-used
// registers, and registers outside `pref_class`.
HardRegSet PrunedGlobalPreferences(const GlobalAllocModel& m, int allocno) {
  HardRegSet temp = m.base_hard_reg_conflicts[allocno];
  if (m.allocno_calls_crossed[allocno] == 0) {
    temp.Ior(m.fixed_regs);
  } else {
    temp.Ior(m.call_used_regs);
  }
  temp.Ior(m.no_global_alloc_regs);
  temp.IorCompl(RegClassContents(m.pref_class[allocno]));
  HardRegSet prefs = m.base_hard_reg_preferences[allocno];
  prefs.Ior(m.base_hard_reg_copy_preferences[allocno]);
  prefs.Ior(m.base_hard_reg_full_preferences[allocno]);
  prefs.AndCompl(temp);
  return prefs;
}

struct PreAlterModelEnv {
  const CompilationProfile& profile;
  const ParsedCompilerFlags& parsed_flags;
  MipsTargetConfig mips_cfg;
  bool gp64 = false;
  bool fp64 = false;
  const absl::flat_hash_set<int64_t>& reload_spill_offsets;
  const std::vector<std::vector<uint64_t>>& demoted_reload_scratch_masks;
  const std::vector<std::vector<int>>& cs_save_span;
  const std::vector<std::vector<int>>& cs_restore_span;
  absl::btree_map<int, int>* pun_n_sets = nullptr;
};

struct PreAlterTrialScore {
  int local_mismatches = 0;
  int global_primary_mismatches = 0;
  int global_secondary_mismatches = 0;
  bool tracked_pseudo_matches = false;
  bool sched1_achievable = true;
};

// Mirrors `sched.c:2469-2501` (`birthing_insn_p`) on the pre-reload simulated
// view (where post-reload spills are folded so `sched1` sees the actual
// pre-reload instruction stream).
bool IsSimViewBlocksSched1Achievable(const PreReloadSimView& view, absl::Span<const size_t> blocks,
                                     const CompilationProfile& profile) {
  for (size_t b : blocks) {
    if (b >= view.sim_blocks.size() || b >= view.sim_cfg.rpo_blocks.size()) {
      continue;
    }
    if (const auto cit = view.cached_sim_sched1_ok.find(b);
        cit != view.cached_sim_sched1_ok.end()) {
      if (!cit->second) {
        return false;
      }
      continue;
    }
    const std::array<size_t, 1> check_b = {b};
    const bool sim_b_has_deleted = std::any_of(
        view.sim_blocks[b].begin(), view.sim_blocks[b].end(), [](const RtlPatternAndNotes& pn) {
          return pn.pattern.op == RtlOp::kNote &&
                 (pn.pattern.str_val == "NOTE_INSN_DELETED" ||
                  (!pn.pattern.generic_items.empty() &&
                   pn.pattern.generic_items[0].text == "NOTE_INSN_DELETED"));
        });
    const bool ok = sim_b_has_deleted
                        ? ArePreAllocBlocksSched1Achievable(view.sim_cfg, check_b, view.sim_blocks,
                                                            /*extra_rewrite=*/{}, profile,
                                                            /*update_reg_notes=*/true)
                        : IsPreAllocCfgBlocksSched1Achievable(view.sim_cfg, check_b, profile,
                                                              &view.live_blocks);
    view.cached_sim_sched1_ok[b] = ok;
    if (!ok) {
      return false;
    }
  }
  return true;
}

PreAlterTrialScore EvaluateTrialPreAlterRewrite(
    const PreAlterModelEnv& env, const std::vector<std::vector<RtlPatternAndNotes>>& base_blocks,
    const RtlControlFlowGraph& base_out, const absl::btree_map<int, int>& coalesce_into,
    const absl::btree_map<int, int>& demote_to_hr, const std::vector<size_t>& check_local_blocks,
    bool check_sched1, PreReloadSimView* trial_view_out = nullptr, int tracked_pseudo = -1,
    int tracked_hr = -1, const absl::btree_set<int>& unalloc_locals = {}) {
  std::vector<std::vector<RtlPatternAndNotes>> trial_blocks = base_blocks;
  RtlControlFlowGraph trial_out = base_out;
  ApplyLocalResolutionRewrites(coalesce_into, demote_to_hr, env.gp64, &trial_blocks, &trial_out);
  PreReloadSimView trial_view = BuildPreReloadSimView(
      env.profile, env.mips_cfg, trial_out, trial_blocks, env.reload_spill_offsets,
      env.demoted_reload_scratch_masks, env.cs_save_span, env.cs_restore_span, env.gp64, env.fp64,
      /*skip_instruction_string_formatting=*/true);
  PreAlterTrialScore score;
  bool tracked_matched_local = false;
  for (size_t b : check_local_blocks) {
    const LocalBlockEvalResult leval = EvaluateLocalBlockWithModel(b, env.mips_cfg, &trial_view);
    score.local_mismatches += leval.total_mismatches;
    if (tracked_pseudo >= 0 && tracked_hr >= 0) {
      if (const auto sit = leval.sim_hr.find(tracked_pseudo);
          sit != leval.sim_hr.end() && sit->second == tracked_hr) {
        tracked_matched_local = true;
      }
    }
  }
  const SimResult& gsim = EnsureGlobalModelSimulated(env.mips_cfg, &trial_view, unalloc_locals);
  score.global_primary_mismatches = gsim.primary_mismatches;
  score.global_secondary_mismatches = gsim.secondary_mismatches;
  if (tracked_pseudo >= 0 && tracked_hr >= 0) {
    const GlobalAllocModel& gm = *trial_view.cached_global_model;
    const int ta = (tracked_pseudo < static_cast<int>(gm.reg_allocno.size()))
                       ? gm.reg_allocno[tracked_pseudo]
                       : -1;
    score.tracked_pseudo_matches =
        (ta >= 0) ? (gsim.allocno_hr[ta] == tracked_hr) : tracked_matched_local;
  }
  if (check_sched1 && env.parsed_flags.RunsSched1() && !check_local_blocks.empty()) {
    score.sched1_achievable = ArePreAllocBlocksSched1Achievable(
        trial_out, check_local_blocks, trial_blocks, /*extra_demote=*/{}, env.profile);
  }
  if (trial_view_out != nullptr) {
    *trial_view_out = std::move(trial_view);
  }
  return score;
}

// Counts allocnos with `calls_crossed == 0` targeting a callee-saved hard
// register (`!call_used_regs`) that `global.c:find_reg` assigned to a
// call-used register; priority tuning alone cannot move such a pseudo into a
// callee-saved register while a call-used register is free, whereas coalescing
// it into a same-hard-reg call-crossing web eliminates the class mismatch.
int CountNonCallCrossingCalleeSavedMismatches(const GlobalAllocModel& m, const SimResult& sim) {
  int count = 0;
  for (int a = 0; a < m.max_allocno; ++a) {
    const int target = m.target_hr[a];
    const int got = (a < static_cast<int>(sim.allocno_hr.size())) ? sim.allocno_hr[a] : -1;
    if (m.allocno_calls_crossed[a] == 0 && target >= 0 && target < 64 && got >= 0 && got < 64 &&
        target != got && !m.call_used_regs.TestBit(target) && m.call_used_regs.TestBit(got)) {
      ++count;
    }
  }
  return count;
}

// Returns true iff coalescing `p_drop -> p_keep` produces a genuine allocation
// improvement (or repairs `sched1` achievability) rather than a cardinality-only
// drop from deleting an already-mismatching `p_drop` while `p_keep` still
// mismatches.
bool IsGenuineCoalesceImprovement(int base_local, int base_global, bool base_sched1_ok,
                                  bool drop_mismatched, const PreAlterTrialScore& trial) {
  const int base_total = base_local + base_global;
  const int trial_total = trial.local_mismatches + trial.global_primary_mismatches;
  const int effective_base_total =
      base_total - ((drop_mismatched && !trial.tracked_pseudo_matches) ? 1 : 0);
  const bool improves_alloc =
      trial.local_mismatches <= base_local && trial.global_primary_mismatches <= base_global &&
      trial_total < effective_base_total && (!base_sched1_ok || trial.sched1_achievable);
  const bool repairs_sched1 = trial.local_mismatches == base_local &&
                              trial.global_primary_mismatches == base_global && !base_sched1_ok &&
                              trial.sched1_achievable;
  return improves_alloc || repairs_sched1;
}

// Forward-verified model-driven RMW coalescing at `opt_level > 0`:
// - Same-scope `(p_r, p_w)` (both local or both global, or `reg/v`) sharing
//   `(reg_renumber, mode, raw_mode, flags)` without `REG_DEAD(p_r)` coalesce
//   directly so `local-alloc.c` / `global.c` see a single RMW web.
// - Cross-scope `(p_loc, p_glob)` RMW pairs coalesce ONLY when verified via
//   `local_alloc_model::SimulateLocalBlockAlloc`,
//   `global_alloc_model::SimulateGlobalAlloc`, and
//   `sched_model::IsAchievable(kSched1)` to strictly reduce mismatches (or
//   repair `sched1` achievability) without regressing any model.
void CoalesceRmwSameRegPseudosWithModel(
    const PreAlterModelEnv& env,
    std::vector<std::vector<RtlPatternAndNotes>>* all_parsed_blocks_ptr, RtlControlFlowGraph* out,
    PreReloadSimView* view) {
  auto& all_parsed_blocks = *all_parsed_blocks_ptr;
  const absl::btree_set<int> blocked = CollectBlockedCoalescePseudos(all_parsed_blocks);
  auto rebuild_view = [&]() {
    *view = BuildPreReloadSimView(env.profile, env.mips_cfg, *out, all_parsed_blocks,
                                  env.reload_spill_offsets, env.demoted_reload_scratch_masks,
                                  env.cs_save_span, env.cs_restore_span, env.gp64, env.fp64,
                                  /*skip_instruction_string_formatting=*/true);
  };

  // Phase 1: Same-scope or `reg/v` RMW coalescing.
  {
    const RtlControlFlowGraph pre_global = BuildPreGlobalInputCfg(
        view->sim_cfg, view->summary, view->synthetic_spill_pseudos, /*unalloc_local_pseudos=*/{});
    auto is_global_p = [&](int p) { return !pre_global.sideband.reg_renumber.contains(p); };
    absl::btree_map<int, int> parent;
    auto find_root = [&](int r) {
      int cur = r;
      while (true) {
        const auto it = parent.find(cur);
        if (it == parent.end() || it->second == cur) {
          return cur;
        }
        cur = it->second;
      }
    };
    absl::btree_set<int> global_roots;
    for (const auto& [p, _] : out->sideband.reg_renumber) {
      if (is_global_p(p)) {
        global_roots.insert(p);
      }
    }
    for (size_t b = 0; b < all_parsed_blocks.size(); ++b) {
      for (const RtlPatternAndNotes& pn : all_parsed_blocks[b]) {
        if (ContainsCallOp(pn.pattern)) {
          continue;
        }
        const RtlExpr* single_set = ExtractSingleSetForRmw(pn.pattern);
        if (single_set == nullptr || !single_set->children[0].IsPseudoReg()) {
          continue;
        }
        const RtlExpr& dst = single_set->children[0];
        const int p_w = dst.RegNo();
        const auto wit = out->sideband.reg_renumber.find(p_w);
        if (blocked.contains(p_w) || wit == out->sideband.reg_renumber.end() || wit->second < 0) {
          continue;
        }
        std::vector<int> read_cands;
        CollectRmwMatchingReadPseudos(pn, *single_set, dst, wit->second, *out, blocked,
                                      &read_cands);
        for (int p_r : read_cands) {
          const int root_r = find_root(p_r);
          const int root_w = find_root(p_w);
          if (root_r == root_w) {
            continue;
          }
          bool has_dead = false;
          for (const RtlRegNote& note : pn.reg_notes) {
            if (note.kind == RtlMachineMode::kRegDead && note.datum.IsPseudoReg() &&
                find_root(note.datum.RegNo()) == root_r) {
              has_dead = true;
              break;
            }
          }
          if (has_dead) {
            continue;
          }
          if (global_roots.contains(root_r) == global_roots.contains(root_w) || dst.flags.volatil) {
            const int keep = std::min(root_r, root_w);
            const int drop = std::max(root_r, root_w);
            parent[drop] = keep;
            parent[keep] = keep;
            if (global_roots.contains(drop)) {
              global_roots.insert(keep);
            }
          }
        }
      }
    }
    absl::btree_map<int, int> coalesce_into;
    for (const auto& [regno, _] : parent) {
      const int root = find_root(regno);
      if (root != regno) {
        coalesce_into[regno] = root;
      }
    }
    if (ApplyLocalResolutionRewrites(coalesce_into, /*demote_to_hr=*/{}, env.gp64,
                                     all_parsed_blocks_ptr, out, env.pun_n_sets)) {
      rebuild_view();
    }
  }

  // Phase 2: Forward-verified cross-scope `(p_loc, p_glob)` RMW coalescing.
  for (int iter = 0; iter < 16; ++iter) {
    const RtlControlFlowGraph pre_global = BuildPreGlobalInputCfg(
        view->sim_cfg, view->summary, view->synthetic_spill_pseudos, /*unalloc_local_pseudos=*/{});
    const SimResult& base_gsim = EnsureGlobalModelSimulated(env.mips_cfg, view);
    const GlobalAllocModel& gm = *view->cached_global_model;
    bool applied_any = false;
    for (size_t b = 0; b < all_parsed_blocks.size() && !applied_any; ++b) {
      std::optional<LocalBlockEvalResult> base_local_eval;
      std::optional<bool> base_sched1_ok;
      for (size_t i = 0; i < all_parsed_blocks[b].size() && !applied_any; ++i) {
        const RtlPatternAndNotes& pn = all_parsed_blocks[b][i];
        if (ContainsCallOp(pn.pattern)) {
          continue;
        }
        const RtlExpr* single_set = ExtractSingleSetForRmw(pn.pattern);
        if (single_set == nullptr || !single_set->children[0].IsPseudoReg() ||
            single_set->children[0].flags.volatil) {
          continue;
        }
        const RtlExpr& dst = single_set->children[0];
        const int p_w = dst.RegNo();
        const auto wit = out->sideband.reg_renumber.find(p_w);
        if (blocked.contains(p_w) || wit == out->sideband.reg_renumber.end() || wit->second < 0) {
          continue;
        }
        const int hr = wit->second;
        const bool w_local = pre_global.sideband.reg_renumber.contains(p_w);
        std::vector<int> read_cands;
        CollectRmwMatchingReadPseudos(pn, *single_set, dst, hr, *out, blocked, &read_cands);
        for (int p_r : read_cands) {
          if (pre_global.sideband.reg_renumber.contains(p_r) == w_local ||
              HasRegDeadOrUnusedNoteForReg(pn, p_r, /*include_unused=*/false)) {
            continue;
          }
          if (!base_local_eval.has_value()) {
            base_local_eval = EvaluateLocalBlockWithModel(b, env.mips_cfg, view);
          }
          const int p_loc = w_local ? p_w : p_r;
          const int p_glob = w_local ? p_r : p_w;
          const auto lit = base_local_eval->sim_hr.find(p_loc);
          const bool loc_mismatch = (lit == base_local_eval->sim_hr.end() || lit->second != hr);
          const int ag = (p_glob >= 0 && p_glob < static_cast<int>(gm.reg_allocno.size()))
                             ? gm.reg_allocno[p_glob]
                             : -1;
          const bool glob_mismatch = (ag >= 0 && base_gsim.allocno_hr[ag] != hr);
          if (!base_sched1_ok.has_value()) {
            base_sched1_ok =
                !env.parsed_flags.RunsSched1() ||
                ArePreAllocBlocksSched1Achievable(*out, {b}, all_parsed_blocks, {}, env.profile);
          }
          if (!loc_mismatch && !glob_mismatch && *base_sched1_ok) {
            continue;
          }
          const int p_keep = std::min(p_r, p_w);
          const int p_drop = std::max(p_r, p_w);
          const bool drop_mismatched = (p_drop == p_loc) ? loc_mismatch : glob_mismatch;
          const absl::btree_map<int, int> trial_coal = {{p_drop, p_keep}};
          PreReloadSimView trial_view;
          const PreAlterTrialScore trial = EvaluateTrialPreAlterRewrite(
              env, all_parsed_blocks, *out, trial_coal, /*demote_to_hr=*/{}, {b},
              /*check_sched1=*/true, &trial_view, p_keep, hr);
          if (IsGenuineCoalesceImprovement(base_local_eval->total_mismatches,
                                           base_gsim.primary_mismatches, *base_sched1_ok,
                                           drop_mismatched, trial)) {
            ApplyLocalResolutionRewrites(trial_coal, /*demote_to_hr=*/{}, env.gp64,
                                         all_parsed_blocks_ptr, out, env.pun_n_sets);
            *view = std::move(trial_view);
            applied_any = true;
            break;
          }
        }
      }
    }
    if (!applied_any) {
      break;
    }
  }
}

// Returns true when single-block local `p_loc` and global `p_glob` are live on
// strictly disjoint instruction ranges inside block `b` of `view`.
bool AreLocalAndGlobalDisjointInBlock(const PreReloadSimView& view, size_t b, int p_loc, int p_glob,
                                      int hr, bool caller_saves) {
  const auto& blk_pns = view.live_blocks[b];
  const size_t m = blk_pns.size();
  size_t l_birth = m;
  size_t l_death = 0;
  for (size_t i = 0; i < m; ++i) {
    if (blk_pns[i].pattern.ContainsReg(p_loc)) {
      l_birth = std::min(l_birth, i);
      l_death = std::max(l_death, i);
    }
  }
  if (l_birth >= m) {
    return false;
  }
  bool cur_live = false;
  if (const auto lit = view.sim_cfg.sideband.basic_block_live_at_start.find(static_cast<int>(b));
      lit != view.sim_cfg.sideband.basic_block_live_at_start.end()) {
    cur_live = lit->second.contains(p_glob);
  }
  for (size_t i = 0; i < m; ++i) {
    const RtlPatternAndNotes& pn = blk_pns[i];
    const bool touches_g = pn.pattern.ContainsReg(p_glob);
    bool sets_g = false;
    NoteStores(pn.pattern, [&](const RtlExpr& dest, const RtlExpr& setter) {
      if (setter.op == RtlOp::kClobber) {
        return;
      }
      if (const RtlExpr* u = UnwrapNoteStoresDest(dest);
          u != nullptr && u->IsPseudoReg() && u->RegNo() == p_glob) {
        sets_g = true;
      }
    });
    const bool dead_g = HasRegDeadOrUnusedNoteForReg(pn, p_glob, /*include_unused=*/true);
    if (i >= l_birth && i <= l_death) {
      if (cur_live || touches_g ||
          (!caller_saves && IsCallUsedHardReg(hr) && ContainsCallOp(pn.pattern))) {
        return false;
      }
    }
    if (sets_g && !dead_g) {
      cur_live = true;
    } else if (dead_g) {
      cur_live = false;
    }
  }
  return true;
}

// Phase C helper for `CoalesceDisjointSameHardRegPseudosWithModel`
// (`global.c:614-1193`, `local-alloc.c:2122-2128`): when a multi-block global
// allocno `p_glob` targeting `hr` mismatches in `global_alloc_model` (e.g., a
// non-call-crossing web split off from a call-crossing callee-saved variable),
// attempts coalescing it with a disjoint-block single-block local pseudo `p_loc`
// targeting the same `(hr, mode, raw_mode, flags)` iff local alloc, global
// alloc, and `sched1` strictly improve without regressions.
bool TryCoalesceDisjointBlockGlobalWithLocal(
    const PreAlterModelEnv& env, const GlobalAllocModel& gm, const SimResult& base_gsim,
    const RtlControlFlowGraph& pre_global, const absl::btree_set<int>& blocked,
    const absl::btree_map<int, PseudoShapeInfo>& shapes,
    const std::function<bool(absl::Span<const size_t>)>& is_base_blocks_sched1_ok,
    std::vector<std::vector<RtlPatternAndNotes>>* all_parsed_blocks_ptr, RtlControlFlowGraph* out,
    PreReloadSimView* view) {
  if (base_gsim.primary_mismatches <= 0 || gm.max_allocno <= 0) {
    return false;
  }
  const auto& all_parsed_blocks = *all_parsed_blocks_ptr;
  std::vector<int> sorted_allocnos(gm.max_allocno);
  for (int a = 0; a < gm.max_allocno; ++a) {
    sorted_allocnos[a] = a;
  }
  std::sort(sorted_allocnos.begin(), sorted_allocnos.end(),
            [&](int a1, int a2) { return gm.allocno_reg[a1] < gm.allocno_reg[a2]; });

  std::vector<int> local_cands;
  for (const auto& [p_loc, loc_hr] : pre_global.sideband.reg_renumber) {
    if (p_loc < kFirstPseudoRegister || loc_hr < 2 || loc_hr >= kFirstPseudoRegister ||
        (out->sideband.frame_pointer_needed && loc_hr == kFramePointerRegno) ||
        view->synthetic_spill_pseudos.contains(p_loc) || view->equiv_pseudos.contains(p_loc) ||
        blocked.contains(p_loc) || view->summary.live_at_any_block_start.contains(p_loc)) {
      continue;
    }
    const auto sit = shapes.find(p_loc);
    if (sit == shapes.end() || !sit->second.uniform_shape || sit->second.blocks_ref.size() != 1) {
      continue;
    }
    local_cands.push_back(p_loc);
  }
  if (local_cands.empty()) {
    return false;
  }
  std::sort(local_cands.begin(), local_cands.end());

  for (int a1 : sorted_allocnos) {
    const int p_glob = gm.allocno_reg[a1];
    const int hr = gm.target_hr[a1];
    if (hr < 2 || hr >= kFirstPseudoRegister || base_gsim.allocno_hr[a1] == hr ||
        (out->sideband.frame_pointer_needed && hr == kFramePointerRegno) ||
        (hr == kFramePointerRegno && gm.allocno_single_block[a1] >= 0) ||
        view->synthetic_spill_pseudos.contains(p_glob) || view->equiv_pseudos.contains(p_glob) ||
        blocked.contains(p_glob) || pre_global.sideband.reg_renumber.contains(p_glob) ||
        gm.base_hard_reg_conflicts[a1].TestBit(hr)) {
      continue;
    }
    const auto g_it = shapes.find(p_glob);
    if (g_it == shapes.end() || !g_it->second.uniform_shape) {
      continue;
    }
    for (int p_loc : local_cands) {
      const auto rit = out->sideband.reg_renumber.find(p_loc);
      if (rit == out->sideband.reg_renumber.end() || rit->second != hr) {
        continue;
      }
      const PseudoShapeInfo& la = shapes.at(p_loc);
      const size_t b_loc = *la.blocks_ref.begin();
      if (g_it->second.blocks_ref.contains(b_loc) || la.mode != g_it->second.mode ||
          la.raw_mode != g_it->second.raw_mode || la.flags != g_it->second.flags) {
        continue;
      }
      if (!AreLocalAndGlobalDisjointInBlock(*view, b_loc, p_loc, p_glob, hr,
                                            env.mips_cfg.caller_saves) ||
          CoalesceWouldDropSelfSetRegDead(all_parsed_blocks, p_loc, p_glob)) {
        continue;
      }
      absl::btree_set<size_t> affected_set = g_it->second.blocks_ref;
      affected_set.insert(b_loc);
      std::vector<size_t> affected(affected_set.begin(), affected_set.end());
      int base_local_mis = 0;
      bool drop_mismatched = false;
      bool drop_in_matching_combine_chain = false;
      for (size_t b : affected) {
        const LocalBlockEvalResult ev = EvaluateLocalBlockWithModel(b, env.mips_cfg, view);
        base_local_mis += ev.total_mismatches;
        if (b == b_loc) {
          const auto lit = ev.sim_hr.find(p_loc);
          drop_mismatched = (lit == ev.sim_hr.end() || lit->second != hr);
          // Do not rip an already-matching local pseudo out of a matching
          // multi-pseudo `combine_regs` chain (`local-alloc.c:1211-1297`):
          // doing so breaks `reg_n_sets[p_loc] == 1` and disables
          // `birthing_insn_p` (`sched.c:2469-2501`, `L2490`) in `b_loc`.
          // A `combine_regs` qty is matching only when every member pseudo
          // matches its target hard register; a qty containing a mismatched
          // member is a false combine chain that coalescing `p_loc` out of
          // `b_loc` legitimately breaks.
          if (!drop_mismatched && ev.model.has_value()) {
            for (const LocalBlockQty& q : ev.model->qtys) {
              if (q.member_regs.size() > 1 && std::find(q.member_regs.begin(), q.member_regs.end(),
                                                        p_loc) != q.member_regs.end()) {
                const bool all_members_match = std::all_of(
                    q.member_regs.begin(), q.member_regs.end(),
                    [&](int member_reg) { return !ev.mismatched_pseudos.contains(member_reg); });
                if (all_members_match) {
                  drop_in_matching_combine_chain = true;
                  break;
                }
              }
            }
          }
        }
      }
      if (drop_in_matching_combine_chain) {
        continue;
      }
      const absl::btree_map<int, int> trial_coal = {{p_loc, p_glob}};
      PreReloadSimView trial_view;
      PreAlterTrialScore trial = EvaluateTrialPreAlterRewrite(
          env, all_parsed_blocks, *out, trial_coal, /*demote_to_hr=*/{}, affected,
          /*check_sched1=*/false, &trial_view, p_glob, hr);
      if (trial.local_mismatches > base_local_mis ||
          trial.global_primary_mismatches > base_gsim.primary_mismatches) {
        continue;
      }
      const bool base_sim_ok = !env.parsed_flags.RunsSched1() ||
                               IsSimViewBlocksSched1Achievable(*view, affected, env.profile);
      const bool base_sched1_ok = base_sim_ok || is_base_blocks_sched1_ok(affected);
      PreAlterTrialScore trial_if_true = trial;
      trial_if_true.sched1_achievable = true;
      PreAlterTrialScore trial_if_false = trial;
      trial_if_false.sched1_achievable = false;
      const bool ok_if_true =
          IsGenuineCoalesceImprovement(base_local_mis, base_gsim.primary_mismatches, base_sched1_ok,
                                       drop_mismatched, trial_if_true);
      const bool ok_if_false =
          IsGenuineCoalesceImprovement(base_local_mis, base_gsim.primary_mismatches, base_sched1_ok,
                                       drop_mismatched, trial_if_false);
      if (!ok_if_true && !ok_if_false) {
        continue;
      }
      // Mirrors `sched.c:2469-2501, 2538-2546` (`birthing_insn_p` +
      // `adjust_priority`): when `p_loc` already matches `hr` in `local_alloc`
      // (`!drop_mismatched`) and has `reg_n_sets[p_loc] == 1`, merging `p_loc`
      // into a disjoint-block global `p_glob` with `reg_n_sets[p_glob] >= 1`
      // raises `reg_n_sets` to `>= 2` and disables `LAUNCH_PRIORITY` on
      // `p_loc`'s birth in `b_loc`. Reject if `b_loc` is not `kSched1`-achievable
      // after coalescing and losing `reg_n_sets == 1` perturbs `b_loc`'s
      // `kSched1` schedule order.
      if (!drop_mismatched && env.parsed_flags.RunsSched1()) {
        const auto s_loc_it = view->sim_cfg.sideband.reg_n_sets.find(p_loc);
        const auto s_glob_it = view->sim_cfg.sideband.reg_n_sets.find(p_glob);
        const bool loses_birthing_single_set =
            s_loc_it != view->sim_cfg.sideband.reg_n_sets.end() && s_loc_it->second == 1 &&
            s_glob_it != view->sim_cfg.sideband.reg_n_sets.end() && s_glob_it->second >= 1;
        if (loses_birthing_single_set && b_loc < view->sim_cfg.rpo_blocks.size() &&
            b_loc < view->live_blocks.size()) {
          const sched_model::ParsedSchedRegion reg = sched_model::ParseBlockForSchedModelFromParsed(
              view->sim_cfg.rpo_blocks[b_loc], view->live_blocks[b_loc], b_loc,
              sched_model::Phase::kSched1);
          if (reg.valid && !reg.has_mid_block_loop_barrier && reg.sched_block.size() > 1) {
            const sched_model::MachineModel mm =
                sched_model::MachineModel::FromProfile(env.profile);
            sched_model::RegFacts f_base =
                sched_model::RegFacts::FromPrecomputedLiveness(view->sim_cfg, &view->live_blocks);
            const absl::btree_set<int> live_end = CollectBlockLiveAtEnd(view->sim_cfg, b_loc);
            const sched_model::DepGraph dg =
                sched_model::Analyze(reg.sched_block, f_base, mm, sched_model::Phase::kSched1);
            const std::vector<int> ord_base =
                sched_model::Schedule(reg.sched_block, dg, f_base, mm, sched_model::Phase::kSched1,
                                      live_end)
                    .order;
            f_base.reg_n_sets[p_loc] = 1 + s_glob_it->second;
            const std::vector<int> ord_merged =
                sched_model::Schedule(reg.sched_block, dg, f_base, mm, sched_model::Phase::kSched1,
                                      live_end)
                    .order;
            if (ord_merged != ord_base &&
                !IsSimViewBlocksSched1Achievable(trial_view, {b_loc}, env.profile) &&
                !ArePreAllocBlocksSched1Achievable(*out, {b_loc}, all_parsed_blocks, trial_coal,
                                                   env.profile)) {
              continue;
            }
          }
        }
      }
      bool improved = ok_if_true;
      if (ok_if_true != ok_if_false && env.parsed_flags.RunsSched1()) {
        trial.sched1_achievable =
            base_sim_ok ? IsSimViewBlocksSched1Achievable(trial_view, affected, env.profile)
                        : (IsSimViewBlocksSched1Achievable(trial_view, affected, env.profile) ||
                           ArePreAllocBlocksSched1Achievable(*out, affected, all_parsed_blocks,
                                                             trial_coal, env.profile));
        improved = IsGenuineCoalesceImprovement(base_local_mis, base_gsim.primary_mismatches,
                                                base_sched1_ok, drop_mismatched, trial);
      }
      if (improved) {
        ApplyLocalResolutionRewrites(trial_coal, /*demote_to_hr=*/{}, env.gp64,
                                     all_parsed_blocks_ptr, out, env.pun_n_sets);
        *view = std::move(trial_view);
        return true;
      }
    }
  }
  return false;
}

bool SameParsedInsnRegNotes(const RtlPatternAndNotes& a, const RtlPatternAndNotes& b) {
  if (a.reg_notes.size() != b.reg_notes.size() || a.bracketed_notes != b.bracketed_notes) {
    return false;
  }
  for (size_t i = 0; i < a.reg_notes.size(); ++i) {
    if (a.reg_notes[i].kind != b.reg_notes[i].kind ||
        !(a.reg_notes[i].datum == b.reg_notes[i].datum)) {
      return false;
    }
  }
  return true;
}

// Returns true iff `view.sim_cfg` / `view.live_blocks` produces the exact same
// `sched1` `DepGraph`, `RegFacts`, `ParsedSchedRegion`, and `live_at_end` on
// block `b` as `ArePreAllocBlocksSched1Achievable(*out, {b}, all_parsed_blocks,
// {}, profile)`, so a second `IsAchievable` call on raw `*out` would be an
// identical duplicate.
bool IsSimViewSched1EquivalentToRawBlock(
    const PreReloadSimView& view, size_t b,
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks) {
  if (!view.synthetic_spill_pseudos.empty() || view.sim_blocks.size() != all_parsed_blocks.size() ||
      b >= view.live_blocks.size() || b >= view.sim_blocks.size()) {
    return false;
  }
  for (size_t k = 0; k < all_parsed_blocks.size(); ++k) {
    if (view.sim_blocks[k].size() != all_parsed_blocks[k].size()) {
      return false;
    }
    for (size_t i = 0; i < all_parsed_blocks[k].size(); ++i) {
      if (!(view.sim_blocks[k][i].pattern == all_parsed_blocks[k][i].pattern)) {
        return false;
      }
    }
  }
  if (view.live_blocks[b].size() != all_parsed_blocks[b].size()) {
    return false;
  }
  for (size_t i = 0; i < all_parsed_blocks[b].size(); ++i) {
    const RtlPatternAndNotes& spn = view.sim_blocks[b][i];
    if (spn.pattern.op == RtlOp::kNote &&
        (spn.pattern.str_val == "NOTE_INSN_DELETED" ||
         (!spn.pattern.generic_items.empty() &&
          spn.pattern.generic_items[0].text == "NOTE_INSN_DELETED"))) {
      return false;
    }
    if (!(view.live_blocks[b][i].pattern == all_parsed_blocks[b][i].pattern) ||
        !SameParsedInsnRegNotes(view.live_blocks[b][i], all_parsed_blocks[b][i])) {
      return false;
    }
  }
  return true;
}

struct PhaseBSched1BlockView {
  std::vector<sched_model::Insn> sched_block;
  sched_model::RegFacts facts;
  absl::btree_set<int> live_end;
  Sched1BaseConflictProfile prof;

  bool MayResolve(int drop, int keep, const sched_model::MachineModel& mm,
                  const MipsTargetConfig& mips_cfg) const {
    if (prof.MustBypassForcedReplayFilter() || prof.known_value_pseudos.contains(drop) ||
        prof.known_value_pseudos.contains(keep) || prof.pseudos_with_reg_equal.contains(drop) ||
        prof.pseudos_with_reg_equal.contains(keep) ||
        !RewritePreservesSchedBlockRegDead(sched_block, live_end, drop, keep, keep, mips_cfg)) {
      return true;
    }
    std::vector<sched_model::Insn> local_blk = sched_block;
    auto local_rw = [drop, keep](RtlExpr& reg_expr) {
      if (reg_expr.IsPseudoReg() && reg_expr.RegNo() == drop) {
        reg_expr.int_val = keep;
      }
    };
    for (sched_model::Insn& insn : local_blk) {
      insn.pn.RewriteRegs(local_rw);
    }
    sched_model::RegFacts trial_facts = facts;
    auto lookup = [](const absl::btree_map<int, int>& m, int r) {
      const auto it = m.find(r);
      return (it != m.end()) ? it->second : 0;
    };
    const int keep_sets = lookup(facts.reg_n_sets, keep);
    const int drop_sets = lookup(facts.reg_n_sets, drop);
    const int keep_cc = lookup(facts.reg_n_calls_crossed, keep);
    const int drop_cc = lookup(facts.reg_n_calls_crossed, drop);
    trial_facts.reg_n_sets[keep] = keep_sets + drop_sets;
    trial_facts.reg_n_sets.erase(drop);
    trial_facts.reg_n_calls_crossed[keep] = keep_cc + drop_cc;
    trial_facts.reg_n_calls_crossed.erase(drop);
    UpdateTrialRegKnownFacts(&trial_facts, keep, keep_sets, drop);
    absl::btree_set<int> trial_live_end = live_end;
    if (trial_live_end.erase(drop) > 0) {
      trial_live_end.insert(keep);
    }
    return InBlockCandidateMayResolveSched1Conflict(prof, local_blk, trial_facts, mm,
                                                    trial_live_end);
  }
};

struct PhaseBSched1FilterContext {
  sched_model::MachineModel mm;
  MipsTargetConfig mips_cfg;
  absl::btree_set<int> spill_adjacent_pseudos;
  std::optional<PhaseBSched1BlockView> sim_view;
  std::optional<PhaseBSched1BlockView> raw_view;

  bool MayResolve(int p_loc, int p_glob) const {
    if (spill_adjacent_pseudos.contains(p_loc) || spill_adjacent_pseudos.contains(p_glob) ||
        (!sim_view.has_value() && !raw_view.has_value())) {
      return true;
    }
    if (sim_view.has_value() && sim_view->MayResolve(p_loc, p_glob, mm, mips_cfg)) {
      return true;
    }
    if (raw_view.has_value() && raw_view->MayResolve(p_loc, p_glob, mm, mips_cfg)) {
      return true;
    }
    return false;
  }
};

PhaseBSched1FilterContext BuildPhaseBSched1FilterContext(
    const PreAlterModelEnv& env, const PreReloadSimView& view, const RtlControlFlowGraph& out,
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks, size_t b) {
  PhaseBSched1FilterContext ctx;
  ctx.mm = sched_model::MachineModel::FromProfile(env.profile);
  ctx.mips_cfg = env.mips_cfg;
  // Conservatively bypass any pseudo that appears alongside a projected
  // `synthetic_spill_pseudo` or spill-slot `MEM` in block `b`, since
  // `ProjectReloadSpillSlotsInSimBlock` depends on mention counts of those
  // pseudos when coalescing alters block `b`.
  if (!view.synthetic_spill_pseudos.empty() && b < view.sim_blocks.size()) {
    for (const RtlPatternAndNotes& pn : view.sim_blocks[b]) {
      bool has_synth = false;
      pn.pattern.Visit([&](const RtlExpr& e) {
        if (e.IsPseudoReg() && view.synthetic_spill_pseudos.contains(e.RegNo())) {
          has_synth = true;
        }
      });
      if (!has_synth) continue;
      pn.pattern.Visit([&](const RtlExpr& e) {
        if (e.IsPseudoReg()) {
          ctx.spill_adjacent_pseudos.insert(e.RegNo());
        }
      });
    }
  }
  if (!env.reload_spill_offsets.empty() && b < all_parsed_blocks.size()) {
    const int spill_base =
        out.sideband.frame_pointer_needed ? kFramePointerRegno : kStackPointerRegno;
    for (const RtlPatternAndNotes& pn : all_parsed_blocks[b]) {
      bool has_spill_mem = false;
      pn.pattern.Visit([&](const RtlExpr& e) {
        if (has_spill_mem || e.op != RtlOp::kMem || e.children.empty()) return;
        if (const std::optional<int64_t> off =
                ExtractBaseRelativeConstOffset(e.children[0], spill_base);
            off.has_value() && env.reload_spill_offsets.contains(*off)) {
          has_spill_mem = true;
        }
      });
      if (!has_spill_mem) continue;
      pn.pattern.Visit([&](const RtlExpr& e) {
        if (e.IsPseudoReg()) {
          ctx.spill_adjacent_pseudos.insert(e.RegNo());
        }
      });
    }
  }
  auto build_one = [&](const RtlControlFlowGraph& probe,
                       const std::vector<std::vector<RtlPatternAndNotes>>* parsed_opt)
      -> std::optional<PhaseBSched1BlockView> {
    if (b >= probe.rpo_blocks.size()) return std::nullopt;
    const sched_model::ParsedSchedRegion reg =
        (parsed_opt != nullptr && b < parsed_opt->size() &&
         (*parsed_opt)[b].size() == probe.rpo_blocks[b].instructions.size())
            ? sched_model::ParseBlockForSchedModelFromParsed(probe.rpo_blocks[b], (*parsed_opt)[b],
                                                             b, sched_model::Phase::kSched1)
            : sched_model::ParseBlockForSchedModel(probe.rpo_blocks[b], b,
                                                   sched_model::Phase::kSched1);
    if (!reg.valid || reg.has_mid_block_loop_barrier || reg.sched_block.size() <= 1) {
      return std::nullopt;
    }
    PhaseBSched1BlockView bv;
    bv.sched_block = reg.sched_block;
    bv.facts = sched_model::RegFacts::FromPrecomputedLiveness(probe, parsed_opt);
    bv.live_end = CollectBlockLiveAtEnd(probe, b);
    bv.prof = BuildSched1BaseConflictProfile(bv.sched_block, bv.facts, ctx.mm, bv.live_end);
    return bv;
  };

  if (b < view.sim_blocks.size() && b < view.sim_cfg.rpo_blocks.size()) {
    const bool sim_b_has_deleted = std::any_of(
        view.sim_blocks[b].begin(), view.sim_blocks[b].end(), [](const RtlPatternAndNotes& pn) {
          return pn.pattern.op == RtlOp::kNote &&
                 (pn.pattern.str_val == "NOTE_INSN_DELETED" ||
                  (!pn.pattern.generic_items.empty() &&
                   pn.pattern.generic_items[0].text == "NOTE_INSN_DELETED"));
        });
    if (sim_b_has_deleted) {
      std::vector<std::vector<RtlPatternAndNotes>> sim_parsed;
      const RtlControlFlowGraph sim_probe = BuildPreAllocSched1ProbeCfg(
          view.sim_cfg, view.sim_blocks, {}, env.profile, /*update_reg_notes=*/true, &sim_parsed);
      ctx.sim_view = build_one(sim_probe, &sim_parsed);
    } else {
      ctx.sim_view = build_one(view.sim_cfg, &view.live_blocks);
    }
  }
  if (!IsSimViewSched1EquivalentToRawBlock(view, b, all_parsed_blocks)) {
    std::vector<std::vector<RtlPatternAndNotes>> raw_parsed;
    const RtlControlFlowGraph raw_probe = BuildPreAllocSched1ProbeCfg(
        out, all_parsed_blocks, {}, env.profile, /*update_reg_notes=*/false, &raw_parsed);
    ctx.raw_view = build_one(raw_probe, &raw_parsed);
  }
  return ctx;
}

// Mirrors `local-alloc.c:2103-2182` (`find_free_reg`) + `global.c:962-990`:
// a single-block non-call-crossing local `p_loc` targeting callee-saved `hr`
// that `local_alloc` assigns to a call-used register cannot independently
// obtain `hr` unless coalesced into a disjoint multi-block global `p_glob`
// targeting the same `hr`. Permit Phase B coalescing even when Stage 2's raw
// un-reconciled `global_alloc` simulation shows a transient priority shift,
// provided local mismatches strictly drop and the merged global allocno has
// zero hard-reg or same-`hr` allocno conflicts.
bool IsForcedCalleeSavedLocalIntoGlobalCoalesce(
    const PreAlterModelEnv& env, const PreReloadSimView& base_view, size_t b, int p_loc, int p_glob,
    int hr, const PseudoShapeInfo& la, const PseudoShapeInfo& ga,
    const LocalBlockEvalResult& base_local, const PreAlterTrialScore& trial,
    const PreReloadSimView& trial_view) {
  if (trial.local_mismatches >= base_local.total_mismatches || la.blocks_ref.size() != 1 ||
      ga.blocks_ref.size() <= 1 || IsCallUsedHardReg(hr) || b >= base_view.live_blocks.size()) {
    return false;
  }
  const auto lit = base_local.sim_hr.find(p_loc);
  if (lit == base_local.sim_hr.end() || lit->second == hr || !IsCallUsedHardReg(lit->second)) {
    return false;
  }
  if (!trial_view.cached_global_model.has_value()) {
    return false;
  }
  const GlobalAllocModel& trial_gm = *trial_view.cached_global_model;
  if (p_glob < 0 || p_glob >= static_cast<int>(trial_gm.reg_allocno.size())) {
    return false;
  }
  const int ta = trial_gm.reg_allocno[p_glob];
  if (ta < 0) {
    return false;
  }
  const int nw = std::max(1, MipsHardRegNregs(hr, ga.mode, env.gp64, env.fp64));
  for (int w = 0; w < nw && hr + w < kFirstPseudoRegister; ++w) {
    if (trial_gm.base_hard_reg_conflicts[ta].TestBit(hr + w)) {
      return false;
    }
  }
  for (int oa : trial_gm.sym_conflict_neighbors[ta]) {
    if (oa == ta) {
      continue;
    }
    const int ohr = trial_gm.target_hr[oa];
    if (ohr < 0 || ohr >= kFirstPseudoRegister) {
      continue;
    }
    const int onw = std::max(1, trial_gm.allocno_size[oa]);
    if (ohr < hr + nw && hr < ohr + onw) {
      return false;
    }
  }
  return true;
}

// Phase B helper for `CoalesceDisjointSameHardRegPseudosWithModel`
// (`local-alloc.c:470-478`, `global.c:594-607, 1060-1118`): merges a
// single-block local pseudo `p_loc` into a disjoint same-block global pseudo
// `p_glob` sharing `(hr, mode, raw_mode, flags)` when verified by
// `local_alloc_model`, `global_alloc_model`, and `sched_model`. When
// `require_local_mismatch` is true, restricts to `p_loc` webs that actively
// mismatch `local_alloc` (`sim_hr[p_loc] != hr`) and strictly reduce
// `local_mismatches`, clearing phantom `local_reg_n_refs[hr]` before Phase A.
template <typename BaseSimOkFn, typename BaseBlocksOkFn>
bool TryCoalesceSameBlockLocalWithGlobal(
    const PreAlterModelEnv& env, const SimResult& base_gsim, const RtlControlFlowGraph& pre_global,
    const absl::btree_set<int>& blocked,
    const absl::btree_set<std::pair<int, int>>& forbidden_self_dead_pairs,
    const absl::btree_map<int, PseudoShapeInfo>& shapes, bool require_local_mismatch,
    const BaseSimOkFn& is_base_sim_blocks_sched1_ok, const BaseBlocksOkFn& is_base_blocks_sched1_ok,
    std::vector<std::vector<RtlPatternAndNotes>>* all_parsed_blocks_ptr, RtlControlFlowGraph* out,
    PreReloadSimView* view) {
  auto& all_parsed_blocks = *all_parsed_blocks_ptr;
  for (size_t b = 0; b < all_parsed_blocks.size(); ++b) {
    if (all_parsed_blocks[b].size() < 2) {
      continue;
    }
    std::vector<int> locals_in_b;
    std::vector<int> globals_in_b;
    for (const auto& [p, info] : shapes) {
      if (!info.uniform_shape || !info.blocks_ref.contains(b) ||
          view->synthetic_spill_pseudos.contains(p) || view->equiv_pseudos.contains(p) ||
          blocked.contains(p)) {
        continue;
      }
      const auto rit = out->sideband.reg_renumber.find(p);
      if (rit == out->sideband.reg_renumber.end() || rit->second < 2 || rit->second >= 64 ||
          (out->sideband.frame_pointer_needed && rit->second == kFramePointerRegno)) {
        continue;
      }
      if (pre_global.sideband.reg_renumber.contains(p) ||
          (rit->second == kFramePointerRegno && info.blocks_ref.size() == 1 &&
           !view->summary.live_at_any_block_start.contains(p))) {
        locals_in_b.push_back(p);
      } else {
        globals_in_b.push_back(p);
      }
    }
    if (locals_in_b.empty() || globals_in_b.empty()) {
      continue;
    }
    std::vector<std::tuple<int, int, int>> valid_pairs;
    for (int p_glob : globals_in_b) {
      const int hr = out->sideband.reg_renumber.at(p_glob);
      const PseudoShapeInfo& ga = shapes.at(p_glob);
      for (int p_loc : locals_in_b) {
        if (out->sideband.reg_renumber.at(p_loc) != hr) {
          continue;
        }
        const PseudoShapeInfo& la = shapes.at(p_loc);
        if (la.mode != ga.mode || la.raw_mode != ga.raw_mode || la.flags != ga.flags) {
          continue;
        }
        if (!AreLocalAndGlobalDisjointInBlock(*view, b, p_loc, p_glob, hr,
                                              env.mips_cfg.caller_saves) ||
            forbidden_self_dead_pairs.contains(
                {std::min(p_loc, p_glob), std::max(p_loc, p_glob)})) {
          continue;
        }
        valid_pairs.emplace_back(p_glob, p_loc, hr);
      }
    }
    if (valid_pairs.empty()) {
      continue;
    }
    const LocalBlockEvalResult base_local = EvaluateLocalBlockWithModel(b, env.mips_cfg, view);
    if (require_local_mismatch && base_local.total_mismatches == 0) {
      continue;
    }
    std::optional<bool> lazy_base_sim_ok;
    std::optional<bool> lazy_base_sched1_ok;
    auto get_base_sim_ok = [&]() -> bool {
      if (!lazy_base_sim_ok.has_value()) {
        lazy_base_sim_ok = is_base_sim_blocks_sched1_ok({b});
      }
      return *lazy_base_sim_ok;
    };
    auto get_base_sched1_ok = [&]() -> bool {
      if (!lazy_base_sched1_ok.has_value()) {
        lazy_base_sched1_ok = get_base_sim_ok() || is_base_blocks_sched1_ok({b});
      }
      return *lazy_base_sched1_ok;
    };
    if (!require_local_mismatch && base_local.total_mismatches == 0 &&
        base_gsim.primary_mismatches == 0 && get_base_sched1_ok()) {
      continue;
    }
    // When both local and global allocation already have 0 mismatches,
    // `IsGenuineCoalesceImprovement` can succeed ONLY by repairing `sched1`
    // achievability on block `b`. Build the base conflict profile once per
    // block and pre-filter `(p_glob, p_loc)` pairs before invoking
    // `EvaluateTrialPreAlterRewrite` / `IsAchievable`.
    std::optional<PhaseBSched1FilterContext> sched1_filter;
    if (!require_local_mismatch && base_local.total_mismatches == 0 &&
        base_gsim.primary_mismatches == 0 && !get_base_sched1_ok() &&
        env.parsed_flags.RunsSched1()) {
      sched1_filter = BuildPhaseBSched1FilterContext(env, *view, *out, all_parsed_blocks, b);
    }
    for (const auto& [p_glob, p_loc, hr] : valid_pairs) {
      if (sched1_filter.has_value() && !sched1_filter->MayResolve(p_loc, p_glob)) {
        continue;
      }
      const auto lit = base_local.sim_hr.find(p_loc);
      const bool drop_mismatched = (lit == base_local.sim_hr.end() || lit->second != hr);
      if (require_local_mismatch && !drop_mismatched) {
        continue;
      }
      const absl::btree_map<int, int> trial_coal = {{p_loc, p_glob}};
      PreReloadSimView trial_view;
      PreAlterTrialScore trial = EvaluateTrialPreAlterRewrite(
          env, all_parsed_blocks, *out, trial_coal, /*demote_to_hr=*/{}, {b},
          /*check_sched1=*/false, &trial_view, p_glob, hr);
      if (require_local_mismatch && trial.local_mismatches >= base_local.total_mismatches) {
        continue;
      }
      const bool forced_cs_local_into_global =
          !require_local_mismatch && IsForcedCalleeSavedLocalIntoGlobalCoalesce(
                                         env, *view, b, p_loc, p_glob, hr, shapes.at(p_loc),
                                         shapes.at(p_glob), base_local, trial, trial_view);
      if (!forced_cs_local_into_global &&
          (trial.local_mismatches > base_local.total_mismatches ||
           trial.global_primary_mismatches > base_gsim.primary_mismatches)) {
        continue;
      }
      const bool base_sched1_ok = get_base_sched1_ok();
      const bool base_sim_ok = get_base_sim_ok();
      PreAlterTrialScore trial_if_true = trial;
      trial_if_true.sched1_achievable = true;
      PreAlterTrialScore trial_if_false = trial;
      trial_if_false.sched1_achievable = false;
      const bool ok_if_true =
          forced_cs_local_into_global ||
          IsGenuineCoalesceImprovement(base_local.total_mismatches, base_gsim.primary_mismatches,
                                       base_sched1_ok, drop_mismatched, trial_if_true);
      const bool ok_if_false =
          (forced_cs_local_into_global && !base_sched1_ok) ||
          IsGenuineCoalesceImprovement(base_local.total_mismatches, base_gsim.primary_mismatches,
                                       base_sched1_ok, drop_mismatched, trial_if_false);
      bool improved = ok_if_true;
      if (ok_if_true != ok_if_false && env.parsed_flags.RunsSched1()) {
        trial.sched1_achievable =
            base_sim_ok ? IsSimViewBlocksSched1Achievable(trial_view, {b}, env.profile)
                        : (IsSimViewBlocksSched1Achievable(trial_view, {b}, env.profile) ||
                           ArePreAllocBlocksSched1Achievable(*out, {b}, all_parsed_blocks,
                                                             trial_coal, env.profile));
        improved =
            (forced_cs_local_into_global && (!base_sched1_ok || trial.sched1_achievable)) ||
            IsGenuineCoalesceImprovement(base_local.total_mismatches, base_gsim.primary_mismatches,
                                         base_sched1_ok, drop_mismatched, trial);
      }
      if (improved) {
        ApplyLocalResolutionRewrites(trial_coal, /*demote_to_hr=*/{}, env.gp64,
                                     all_parsed_blocks_ptr, out, env.pun_n_sets);
        *view = std::move(trial_view);
        return true;
      }
    }
  }
  return false;
}

// Forward-verified model-driven coalescing of disjoint same-`reg_renumber`
// pseudos (retiring `CoalesceDisjointMultiBlockSameRegPseudos` and
// `CoalesceSameBlockDisjointGlobalChainPseudos`):
// - Phase B1: merges mismatching single-block local webs (`sim_hr[p_loc] != hr`)
//   into a disjoint same-block global partner `p_glob` first so phantom
//   `local_reg_n_refs[hr]` entries (`local-alloc.c:470-478`, `global.c:1060-1118`)
//   do not distort Phase A's global-only conflict picture.
// - Phase A: merges disjoint global allocnos sharing `(hr, mode, raw_mode,
//   flags)` iff `global_alloc_model::SimulateGlobalAlloc` strictly reduces
//   primary mismatches without regressing local alloc or `sched1`.
// - Phase C / Phase B2: disjoint-block and remaining same-block local + global
//   coalesces iff `local_alloc_model` / `global_alloc_model` / `sched_model`
//   strictly improve.
// Mirrors `function.c:3803-3835` (`assign_parms`),
// `local-alloc.c:1019-1022, 1049-1083` (`update_equiv_regs`), and
// `reload1.c:546-584, 853, 1918, 2331`: `assign_parms` unconditionally
// attaches `REG_EQUIV (mem [argp/sp/fp + off])` to incoming stack-parameter
// copies into `REG_USERVAR_P` (`/v`) pseudos even when the user variable is
// subsequently modified (`reg_n_sets != 1` causes `update_equiv_regs` at
// `local-alloc.c:1019-1022` to skip the pseudo, and `reload` at
// `reload1.c:546-584, 853, 1918, 2331` records `reg_equiv_memory_loc[i]`
// without checking `reg_n_sets` but ignores it whenever
// `reg_renumber[i] >= 0`).
bool IsIncomingArgMemRegEquivPseudo(
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks, int regno) {
  if (all_parsed_blocks.empty() || regno < kFirstPseudoRegister) {
    return false;
  }
  auto is_stack_or_argp_addr = [](const RtlExpr& addr) {
    auto is_base_reg = [](const RtlExpr& r) {
      return r.op == RtlOp::kReg && (r.IsArgPointerReg() || r.RegNo() == kStackPointerRegno ||
                                     r.RegNo() == kFramePointerRegno);
    };
    if (is_base_reg(addr)) {
      return true;
    }
    return addr.op == RtlOp::kPlus && addr.children.size() == 2 && is_base_reg(addr.children[0]) &&
           addr.children[1].IsConstInt();
  };
  for (const RtlPatternAndNotes& pn : all_parsed_blocks[0]) {
    if (!pn.pattern.IsSet() || !pn.pattern.SetDest().IsPseudoReg() ||
        pn.pattern.SetDest().RegNo() != regno || !pn.pattern.SetDest().flags.volatil ||
        pn.pattern.SetSrc().op != RtlOp::kMem || pn.pattern.SetSrc().children.size() != 1 ||
        !is_stack_or_argp_addr(pn.pattern.SetSrc().children[0])) {
      continue;
    }
    for (const RtlRegNote& note : pn.reg_notes) {
      if (note.kind == RtlMachineMode::kRegEquiv && note.datum.op == RtlOp::kMem &&
          note.datum.children.size() == 1 && is_stack_or_argp_addr(note.datum.children[0])) {
        return true;
      }
    }
  }
  return false;
}

// Mirrors `global.c:1535-1618` (`set_preference`): collects local-allocated
// pseudos `p_loc` (`pre_global.sideband.reg_renumber[p_loc] == poison_hr`)
// directly paired with any pseudo in `target_pseudos` via
// `VisitSetPreferenceEdges`, which seeds
// `hard_reg_preferences[allocno(target)] |= poison_hr`.
absl::btree_set<int> CollectDirectPreferencePoisoningLocalsForPseudos(
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks,
    const RtlControlFlowGraph& pre_global, absl::Span<const int> target_pseudos, int poison_hr) {
  absl::btree_set<int> result;
  if (pre_global.sideband.reg_renumber.empty() || target_pseudos.empty() || poison_hr < 0) {
    return result;
  }
  auto is_target = [&](int p) {
    return std::find(target_pseudos.begin(), target_pseudos.end(), p) != target_pseudos.end();
  };
  for (const auto& blk : all_parsed_blocks) {
    for (const RtlPatternAndNotes& pn : blk) {
      VisitSetPreferenceEdges(pn.pattern, [&](int d_p, int s_p) {
        auto maybe_add = [&](int p_loc, int p_glob) {
          if (!is_target(p_glob)) {
            return;
          }
          const auto lit = pre_global.sideband.reg_renumber.find(p_loc);
          if (lit != pre_global.sideband.reg_renumber.end() && lit->second == poison_hr) {
            result.insert(p_loc);
          }
        };
        maybe_add(s_p, d_p);
        maybe_add(d_p, s_p);
      });
    }
  }
  return result;
}

// Mirrors `global.c:1535-1618` (`set_preference`): collects local-allocated
// pseudos `p_loc` (`pre_global.sideband.reg_renumber[p_loc] = hr_loc >= 0`)
// paired via `VisitSetPreferenceEdges` with a mismatching global allocno `a`
// (`hr_loc != target_hr[a]`) whose handoff to `global_alloc` strictly improves
// `(primary_mismatches, secondary_mismatches)` in
// `global_alloc_model::SimulateGlobalAlloc`, matching Stage 4's downstream
// `ErasePreferencePoisoningLocalPseudos`.
absl::btree_set<int> CollectImprovingPreferencePoisoningLocals(
    const PreAlterModelEnv& env,
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks,
    const RtlControlFlowGraph& pre_global, PreReloadSimView* view) {
  absl::btree_set<int> selected;
  if (pre_global.sideband.reg_renumber.empty()) {
    return selected;
  }
  SimResult cur_sim = EnsureGlobalModelSimulated(env.mips_cfg, view, selected);
  GlobalAllocModel cur_m = *view->cached_global_model;
  if (cur_m.max_allocno == 0 || cur_sim.primary_mismatches == 0) {
    return selected;
  }
  auto score_of = [](const SimResult& s) {
    return std::make_pair(s.primary_mismatches, s.secondary_mismatches);
  };
  for (int iter = 0; iter < 8 && cur_sim.primary_mismatches > 0; ++iter) {
    absl::btree_set<int> candidates;
    absl::btree_map<std::pair<int, int>, absl::btree_set<int>> candidates_by_group;
    for (const auto& blk : all_parsed_blocks) {
      for (const RtlPatternAndNotes& pn : blk) {
        VisitSetPreferenceEdges(pn.pattern, [&](int d_p, int s_p) {
          auto maybe_add = [&](int p_loc, int p_glob) {
            if (selected.contains(p_loc)) {
              return;
            }
            const auto lit = pre_global.sideband.reg_renumber.find(p_loc);
            if (lit == pre_global.sideband.reg_renumber.end() || lit->second < 0) {
              return;
            }
            if (p_glob >= static_cast<int>(cur_m.reg_allocno.size())) {
              return;
            }
            const int a = cur_m.reg_allocno[p_glob];
            if (a < 0 || cur_m.target_hr[a] < 0 || cur_sim.allocno_hr[a] == cur_m.target_hr[a] ||
                cur_m.target_hr[a] == lit->second ||
                !HasSurvivingLocalPreference(cur_m, a, p_loc, lit->second)) {
              return;
            }
            candidates.insert(p_loc);
            candidates_by_group[{a, lit->second}].insert(p_loc);
          };
          maybe_add(s_p, d_p);
          maybe_add(d_p, s_p);
        });
      }
    }
    bool improved = false;
    auto try_select = [&](const absl::btree_set<int>& group) -> bool {
      absl::btree_set<int> trial = selected;
      trial.insert(group.begin(), group.end());
      if (trial.size() == selected.size()) {
        return false;
      }
      const SimResult& trial_sim = EnsureGlobalModelSimulated(env.mips_cfg, view, trial);
      if (score_of(trial_sim) < score_of(cur_sim)) {
        selected = std::move(trial);
        cur_sim = trial_sim;
        cur_m = *view->cached_global_model;
        improved = true;
        return true;
      }
      return false;
    };
    for (int p_loc : candidates) {
      if (try_select({p_loc})) {
        break;
      }
    }
    if (!improved) {
      for (const auto& [group_key, group_pseudos] : candidates_by_group) {
        if (group_pseudos.size() >= 2 && try_select(group_pseudos)) {
          break;
        }
      }
    }
    if (!improved) {
      break;
    }
  }
  EnsureGlobalModelSimulated(env.mips_cfg, view);
  return selected;
}

void CoalesceDisjointSameHardRegPseudosWithModel(
    const PreAlterModelEnv& env,
    std::vector<std::vector<RtlPatternAndNotes>>* all_parsed_blocks_ptr, RtlControlFlowGraph* out,
    PreReloadSimView* view) {
  auto& all_parsed_blocks = *all_parsed_blocks_ptr;

  for (int iter = 0; iter < 16; ++iter) {
    const absl::btree_set<int> blocked = CollectBlockedCoalescePseudos(all_parsed_blocks);
    const absl::btree_set<std::pair<int, int>> forbidden_self_dead_pairs =
        CollectSelfSetRegDeadForbiddenPairs(all_parsed_blocks);
    const absl::btree_map<int, PseudoShapeInfo> shapes = CollectPseudoShapes(all_parsed_blocks);
    const SimResult& base_gsim = EnsureGlobalModelSimulated(env.mips_cfg, view);
    const GlobalAllocModel& gm = *view->cached_global_model;
    const RtlControlFlowGraph pre_global = BuildPreGlobalInputCfg(
        view->sim_cfg, view->summary, view->synthetic_spill_pseudos, /*unalloc_local_pseudos=*/{});
    bool applied_any = false;

    absl::btree_map<size_t, bool> base_sim_cache;
    auto is_base_sim_blocks_sched1_ok = [&](std::initializer_list<size_t> blocks) -> bool {
      if (!env.parsed_flags.RunsSched1()) {
        return true;
      }
      for (size_t b : blocks) {
        auto [it, inserted] = base_sim_cache.emplace(b, false);
        if (inserted) {
          it->second = IsSimViewBlocksSched1Achievable(*view, {b}, env.profile);
        }
        if (!it->second) {
          return false;
        }
      }
      return true;
    };
    auto is_base_sim_span_sched1_ok = [&](absl::Span<const size_t> blocks) -> bool {
      if (!env.parsed_flags.RunsSched1()) {
        return true;
      }
      for (size_t b : blocks) {
        if (!is_base_sim_blocks_sched1_ok({b})) {
          return false;
        }
      }
      return true;
    };
    absl::btree_map<size_t, bool> base_sched1_cache;
    auto is_base_blocks_sched1_ok = [&](absl::Span<const size_t> blocks) -> bool {
      if (!env.parsed_flags.RunsSched1()) {
        return true;
      }
      std::vector<size_t> uncached;
      for (size_t b : blocks) {
        const auto it = base_sched1_cache.find(b);
        if (it != base_sched1_cache.end()) {
          if (!it->second) {
            return false;
          }
        } else {
          uncached.push_back(b);
        }
      }
      for (size_t b : uncached) {
        const bool ok =
            is_base_sim_blocks_sched1_ok({b}) ||
            (!IsSimViewSched1EquivalentToRawBlock(*view, b, all_parsed_blocks) &&
             ArePreAllocBlocksSched1Achievable(*out, {b}, all_parsed_blocks, {}, env.profile));
        base_sched1_cache[b] = ok;
        if (!ok) {
          return false;
        }
      }
      return true;
    };
    auto is_base_init_blocks_sched1_ok = [&](std::initializer_list<size_t> blocks) -> bool {
      return is_base_blocks_sched1_ok(absl::Span<const size_t>(blocks.begin(), blocks.size()));
    };

    // Phase B1: Resolve active `local_alloc`-mismatching same-block Local + Global webs first
    // when `base_gsim.primary_mismatches > 0` (when `primary_mismatches == 0`, both Phase A and
    // Phase C are no-ops so Phase B2 covers all same-block candidates in a single pass).
    if (base_gsim.primary_mismatches > 0 &&
        TryCoalesceSameBlockLocalWithGlobal(
            env, base_gsim, pre_global, blocked, forbidden_self_dead_pairs, shapes,
            /*require_local_mismatch=*/true, is_base_sim_blocks_sched1_ok,
            is_base_init_blocks_sched1_ok, all_parsed_blocks_ptr, out, view)) {
      continue;
    }

    // Phase A: Disjoint Global + Global same-hard-reg coalescing (`global.c:614-1193`).
    // Always try un-erased Phase A first (`unalloc_locals = {}`) so clean global
    // coalesces that resolve mismatches without erasing any local allocation
    // take precedence; only fall back to preference-poisoning local unallocation
    // when un-erased Phase A finds no improving pair.
    if (base_gsim.primary_mismatches > 0 && gm.max_allocno >= 2) {
      const absl::btree_set<int> non_equiv_blocked =
          CollectBlockedCoalescePseudos(all_parsed_blocks, /*include_reg_equiv=*/false);
      auto try_phase_a = [&](const absl::btree_set<int>& phase_unalloc,
                             bool allow_pair_poison) -> bool {
        const SimResult& phase_a_gsim =
            phase_unalloc.empty() ? EnsureGlobalModelSimulated(env.mips_cfg, view)
                                  : EnsureGlobalModelSimulated(env.mips_cfg, view, phase_unalloc);
        const GlobalAllocModel& phase_a_gm = *view->cached_global_model;
        if (phase_a_gsim.primary_mismatches <= 0 || phase_a_gm.max_allocno < 2) {
          return false;
        }
        std::vector<int> sorted_allocnos(phase_a_gm.max_allocno);
        for (int a = 0; a < phase_a_gm.max_allocno; ++a) {
          sorted_allocnos[a] = a;
        }
        std::sort(sorted_allocnos.begin(), sorted_allocnos.end(), [&](int a1, int a2) {
          return phase_a_gm.allocno_reg[a1] < phase_a_gm.allocno_reg[a2];
        });
        for (size_t i = 0; i < sorted_allocnos.size() && !applied_any; ++i) {
          const int a1 = sorted_allocnos[i];
          const int p1 = phase_a_gm.allocno_reg[a1];
          const int hr = phase_a_gm.target_hr[a1];
          const auto s1_it = shapes.find(p1);
          const bool p1_equiv_allowed =
              (view->equiv_pseudos.contains(p1) || blocked.contains(p1)) &&
              !non_equiv_blocked.contains(p1) &&
              IsIncomingArgMemRegEquivPseudo(all_parsed_blocks, p1);
          if (hr < 2 || hr >= kFirstPseudoRegister ||
              (out->sideband.frame_pointer_needed && hr == kFramePointerRegno) ||
              (hr == kFramePointerRegno && phase_a_gm.allocno_single_block[a1] >= 0) ||
              view->synthetic_spill_pseudos.contains(p1) ||
              ((view->equiv_pseudos.contains(p1) || blocked.contains(p1)) && !p1_equiv_allowed) ||
              pre_global.sideband.reg_renumber.contains(p1) || s1_it == shapes.end() ||
              !s1_it->second.uniform_shape || phase_a_gm.base_hard_reg_conflicts[a1].TestBit(hr)) {
            continue;
          }
          for (size_t j = i + 1; j < sorted_allocnos.size() && !applied_any; ++j) {
            const int a2 = sorted_allocnos[j];
            const int p2 = phase_a_gm.allocno_reg[a2];
            if (phase_a_gm.target_hr[a2] != hr ||
                (hr == kFramePointerRegno && phase_a_gm.allocno_single_block[a2] >= 0) ||
                view->synthetic_spill_pseudos.contains(p2) || view->equiv_pseudos.contains(p2) ||
                blocked.contains(p2) || pre_global.sideband.reg_renumber.contains(p2) ||
                phase_a_gm.ConflictP(a1, a2) || phase_a_gm.ConflictP(a2, a1) ||
                phase_a_gm.base_hard_reg_conflicts[a2].TestBit(hr) ||
                forbidden_self_dead_pairs.contains({std::min(p1, p2), std::max(p1, p2)})) {
              continue;
            }
            if (phase_a_gsim.allocno_hr[a1] == hr && phase_a_gsim.allocno_hr[a2] == hr) {
              continue;
            }
            const auto s2_it = shapes.find(p2);
            if (s2_it == shapes.end() || !s2_it->second.uniform_shape ||
                s2_it->second.mode != s1_it->second.mode ||
                s2_it->second.raw_mode != s1_it->second.raw_mode ||
                s2_it->second.flags != s1_it->second.flags) {
              continue;
            }
            absl::btree_set<size_t> affected_set = s1_it->second.blocks_ref;
            affected_set.insert(s2_it->second.blocks_ref.begin(), s2_it->second.blocks_ref.end());
            std::vector<size_t> affected(affected_set.begin(), affected_set.end());
            int base_local_mis = 0;
            for (size_t b : affected) {
              base_local_mis += EvaluateLocalBlockWithModel(b, env.mips_cfg, view).total_mismatches;
            }
            const int p_keep = p1;  // `sorted_allocnos` is ordered by `allocno_reg` ascending.
            const int p_drop = p2;
            const bool drop_mismatched = (phase_a_gsim.allocno_hr[a2] != hr);
            const absl::btree_map<int, int> trial_coal = {{p_drop, p_keep}};
            PreReloadSimView trial_view;
            PreAlterTrialScore trial = EvaluateTrialPreAlterRewrite(
                env, all_parsed_blocks, *out, trial_coal, /*demote_to_hr=*/{}, affected,
                /*check_sched1=*/false, &trial_view, p_keep, hr, phase_unalloc);
            if (trial.local_mismatches > base_local_mis ||
                trial.global_primary_mismatches > phase_a_gsim.primary_mismatches) {
              continue;
            }
            const bool base_sim_ok = is_base_sim_span_sched1_ok(affected);
            const bool base_sched1_ok = base_sim_ok || is_base_blocks_sched1_ok(affected);
            PreAlterTrialScore trial_if_true = trial;
            trial_if_true.sched1_achievable = true;
            PreAlterTrialScore trial_if_false = trial;
            trial_if_false.sched1_achievable = false;
            const bool ok_if_true =
                IsGenuineCoalesceImprovement(base_local_mis, phase_a_gsim.primary_mismatches,
                                             base_sched1_ok, drop_mismatched, trial_if_true);
            const bool ok_if_false =
                IsGenuineCoalesceImprovement(base_local_mis, phase_a_gsim.primary_mismatches,
                                             base_sched1_ok, drop_mismatched, trial_if_false);
            bool improved = ok_if_true;
            const bool fixes_impossible_cs =
                trial.local_mismatches <= base_local_mis &&
                trial.global_primary_mismatches <= phase_a_gsim.primary_mismatches &&
                trial_view.cached_global_model.has_value() &&
                trial_view.cached_global_sim.has_value() &&
                CountNonCallCrossingCalleeSavedMismatches(*trial_view.cached_global_model,
                                                          *trial_view.cached_global_sim) <
                    CountNonCallCrossingCalleeSavedMismatches(phase_a_gm, phase_a_gsim);
            if ((ok_if_true != ok_if_false || (fixes_impossible_cs && base_sched1_ok)) &&
                env.parsed_flags.RunsSched1()) {
              trial.sched1_achievable =
                  base_sim_ok
                      ? IsSimViewBlocksSched1Achievable(trial_view, affected, env.profile)
                      : (IsSimViewBlocksSched1Achievable(trial_view, affected, env.profile) ||
                         ArePreAllocBlocksSched1Achievable(*out, affected, all_parsed_blocks,
                                                           trial_coal, env.profile));
              improved =
                  IsGenuineCoalesceImprovement(base_local_mis, phase_a_gsim.primary_mismatches,
                                               base_sched1_ok, drop_mismatched, trial) ||
                  (fixes_impossible_cs && (!base_sched1_ok || trial.sched1_achievable));
            } else if (!improved && fixes_impossible_cs &&
                       (!base_sched1_ok || !env.parsed_flags.RunsSched1())) {
              improved = true;
            }
            if (!improved && allow_pair_poison && !trial.tracked_pseudo_matches &&
                trial_view.cached_global_model.has_value() &&
                trial_view.cached_global_sim.has_value() &&
                p_keep < static_cast<int>(trial_view.cached_global_model->reg_allocno.size())) {
              const int ta = trial_view.cached_global_model->reg_allocno[p_keep];
              const int got_hr =
                  (ta >= 0 &&
                   ta < static_cast<int>(trial_view.cached_global_sim->allocno_hr.size()))
                      ? trial_view.cached_global_sim->allocno_hr[ta]
                      : -1;
              if (got_hr >= 0 && got_hr != hr) {
                absl::btree_set<int> pair_poison = CollectDirectPreferencePoisoningLocalsForPseudos(
                    all_parsed_blocks, pre_global, std::array<int, 2>{p_keep, p_drop}, got_hr);
                pair_poison.insert(phase_unalloc.begin(), phase_unalloc.end());
                if (pair_poison.size() > phase_unalloc.size()) {
                  const ParsedGlobalAllocCfg& parsed_cfg =
                      EnsureParsedGlobalCfg(env.mips_cfg, view);
                  const RtlControlFlowGraph pre_global_poison = BuildPreGlobalSidebandOnlyCfg(
                      view->sim_cfg, view->summary, view->synthetic_spill_pseudos, pair_poison);
                  const GlobalAllocModel base_poison_m = BuildGlobalAllocModel(
                      pre_global_poison, view->sim_cfg, view->sim_cfg, env.mips_cfg,
                      view->summary.pseudo_summaries, view->summary.pseudo_modes,
                      view->summary.float_pseudo_reg_classes, view->summary.scratch_hard_regs,
                      &parsed_cfg);
                  const SimResult base_poison_sim =
                      SimulateGlobalAlloc(base_poison_m, SortAllocnoOrder(base_poison_m),
                                          /*simulate_reload_spills=*/true);
                  PreReloadSimView trial_poison_view;
                  PreAlterTrialScore trial_poison = EvaluateTrialPreAlterRewrite(
                      env, all_parsed_blocks, *out, trial_coal, /*demote_to_hr=*/{}, affected,
                      /*check_sched1=*/false, &trial_poison_view, p_keep, hr, pair_poison);
                  if (trial_poison.tracked_pseudo_matches &&
                      trial_poison.local_mismatches <= base_local_mis &&
                      trial_poison.global_primary_mismatches < phase_a_gsim.primary_mismatches &&
                      trial_poison.global_primary_mismatches < base_poison_sim.primary_mismatches) {
                    bool poison_sched1_ok = true;
                    if (base_sched1_ok && env.parsed_flags.RunsSched1()) {
                      poison_sched1_ok =
                          base_sim_ok
                              ? IsSimViewBlocksSched1Achievable(trial_poison_view, affected,
                                                                env.profile)
                              : (IsSimViewBlocksSched1Achievable(trial_poison_view, affected,
                                                                 env.profile) ||
                                 ArePreAllocBlocksSched1Achievable(
                                     *out, affected, all_parsed_blocks, trial_coal, env.profile));
                    }
                    if (poison_sched1_ok) {
                      trial_view = std::move(trial_poison_view);
                      improved = true;
                    }
                  }
                }
              }
            }
            if (improved) {
              ApplyLocalResolutionRewrites(trial_coal, /*demote_to_hr=*/{}, env.gp64,
                                           all_parsed_blocks_ptr, out, env.pun_n_sets);
              *view = std::move(trial_view);
              applied_any = true;
            }
          }
        }
        return applied_any;
      };
      if (!try_phase_a(/*phase_unalloc=*/{}, /*allow_pair_poison=*/false)) {
        const absl::btree_set<int> poisoning_unalloc =
            CollectImprovingPreferencePoisoningLocals(env, all_parsed_blocks, pre_global, view);
        if (!try_phase_a(poisoning_unalloc, /*allow_pair_poison=*/true) &&
            !poisoning_unalloc.empty()) {
          EnsureGlobalModelSimulated(env.mips_cfg, view);
        }
      }
    }
    if (applied_any) {
      continue;
    }

    // Phase C: Disjoint-block Global + Local same-hard-reg coalescing
    // (`global.c:614-1193`, `local-alloc.c:2122-2128`).
    const SimResult& post_a_gsim = EnsureGlobalModelSimulated(env.mips_cfg, view);
    const GlobalAllocModel& post_a_gm = *view->cached_global_model;
    const bool applied_c = TryCoalesceDisjointBlockGlobalWithLocal(
        env, post_a_gm, post_a_gsim, pre_global, blocked, shapes, is_base_blocks_sched1_ok,
        all_parsed_blocks_ptr, out, view);
    if (applied_c) {
      continue;
    }

    // Phase B2: Remaining same-block disjoint Local + Global coalescing.
    if (!TryCoalesceSameBlockLocalWithGlobal(
            env, post_a_gsim, pre_global, blocked, forbidden_self_dead_pairs, shapes,
            /*require_local_mismatch=*/false, is_base_sim_blocks_sched1_ok,
            is_base_init_blocks_sched1_ok, all_parsed_blocks_ptr, out, view)) {
      break;
    }
  }
}

// Forward-verified model-driven global preference-conflict resolution (retiring
// `DemoteFalsePreferenceConflictPseudos`): uses `global_alloc_model`'s exact
// `global.c:834-883` (`prune_preferences`) + `global.c:904-1193` (`find_reg`)
// and `sched.c:2469-2549` (`birthing_insn_p`) to demote a conflicting shield
// pseudo `q -> h_pref` whenever an unpruned preference `h_pref != target_hr`
// prevents `global_alloc` from assigning `(p_other -> h_other, q -> h_pref)`.
void ResolveGlobalPreferenceConflictsWithModel(
    const PreAlterModelEnv& env,
    std::vector<std::vector<RtlPatternAndNotes>>* all_parsed_blocks_ptr, RtlControlFlowGraph* out,
    PreReloadSimView* view) {
  auto& all_parsed_blocks = *all_parsed_blocks_ptr;
  for (int iter = 0; iter < 16; ++iter) {
    const SimResult& base_gsim = EnsureGlobalModelSimulated(env.mips_cfg, view);
    const GlobalAllocModel& gm = *view->cached_global_model;
    if (gm.max_allocno < 2 || base_gsim.primary_mismatches == 0) {
      break;
    }
    const absl::btree_map<int, PseudoShapeInfo> shapes = CollectPseudoShapes(all_parsed_blocks);
    absl::btree_set<int> live_at_b0_start;
    if (const auto b0_it = view->sim_cfg.sideband.basic_block_live_at_start.find(0);
        b0_it != view->sim_cfg.sideband.basic_block_live_at_start.end()) {
      for (int r : b0_it->second) {
        if (r >= kFirstPseudoRegister) {
          live_at_b0_start.insert(r);
        }
      }
    }

    std::vector<int> sorted_allocnos(gm.max_allocno);
    for (int a = 0; a < gm.max_allocno; ++a) {
      sorted_allocnos[a] = a;
    }
    std::sort(sorted_allocnos.begin(), sorted_allocnos.end(),
              [&](int a1, int a2) { return gm.allocno_reg[a1] < gm.allocno_reg[a2]; });

    bool applied_any = false;
    for (int a_other : sorted_allocnos) {
      if (applied_any) {
        break;
      }
      const int p_other = gm.allocno_reg[a_other];
      const int h_other = gm.target_hr[a_other];
      if (h_other < 2 || h_other >= kFirstPseudoRegister || gm.allocno_size[a_other] != 1 ||
          view->synthetic_spill_pseudos.contains(p_other)) {
        continue;
      }
      const HardRegSet prefs = PrunedGlobalPreferences(gm, a_other);
      if (prefs.IsEmpty() || prefs.TestBit(h_other)) {
        continue;
      }

      for (int h_pref = 2; h_pref < kFirstPseudoRegister && !applied_any; ++h_pref) {
        if (!prefs.TestBit(h_pref) || h_pref == h_other || h_pref == kFramePointerRegno) {
          continue;
        }
        bool already_shielded = false;
        bool any_pair_mismatch = (base_gsim.allocno_hr[a_other] != h_other);
        struct ShieldCand {
          int q = -1;
          bool hoisted = false;
          size_t n_blks = 0;
        };
        std::vector<ShieldCand> cands;
        for (int a_q : sorted_allocnos) {
          if (a_q == a_other || gm.target_hr[a_q] != h_pref ||
              (!gm.ConflictP(a_other, a_q) && !gm.ConflictP(a_q, a_other))) {
            continue;
          }
          if (base_gsim.allocno_hr[a_q] != h_pref) {
            any_pair_mismatch = true;
          }
          if (PrunedGlobalPreferences(gm, a_q).TestBit(h_pref)) {
            already_shielded = true;
            break;
          }
          const int q = gm.allocno_reg[a_q];
          const auto qs_it = shapes.find(q);
          if (gm.allocno_size[a_q] != 1 || view->synthetic_spill_pseudos.contains(q) ||
              qs_it == shapes.end() || qs_it->second.has_flags || live_at_b0_start.contains(q) ||
              (gm.allocno_calls_crossed[a_q] > 0 && IsCallUsedHardReg(h_pref))) {
            continue;
          }
          bool read_in_def_blk = false;
          for (size_t db : qs_it->second.def_blocks) {
            if (qs_it->second.read_blocks.contains(db)) {
              read_in_def_blk = true;
              break;
            }
          }
          const bool hoisted = !qs_it->second.def_blocks.empty() && !read_in_def_blk;
          cands.push_back(
              ShieldCand{.q = q, .hoisted = hoisted, .n_blks = qs_it->second.blocks_ref.size()});
        }
        if (already_shielded || !any_pair_mismatch || cands.empty()) {
          continue;
        }

        std::sort(cands.begin(), cands.end(), [](const ShieldCand& a, const ShieldCand& b) {
          if (a.hoisted != b.hoisted) {
            return a.hoisted;
          }
          if (a.n_blks != b.n_blks) {
            return a.n_blks < b.n_blks;
          }
          return a.q > b.q;
        });

        // Per `sched.c:2469-2549` (`birthing_insn_p`), demoting a pseudo to a
        // hard register with `reg_n_sets > 1` clears its `birthing_insn_p`
        // boost. When multiple candidates can shield `h_pref`, prioritize those
        // whose demotion keeps their blocks in `Im(F_sched1)`.
        if (env.parsed_flags.RunsSched1() && cands.size() > 1) {
          std::stable_partition(cands.begin(), cands.end(), [&](const ShieldCand& cand) {
            const auto& bref = shapes.at(cand.q).blocks_ref;
            std::vector<size_t> q_blocks(bref.begin(), bref.end());
            const absl::btree_map<int, int> trial_demote = {{cand.q, h_pref}};
            return ArePreAllocBlocksSched1Achievable(*out, q_blocks, all_parsed_blocks,
                                                     trial_demote, env.profile);
          });
        }

        for (const ShieldCand& cand : cands) {
          const auto& bref = shapes.at(cand.q).blocks_ref;
          std::vector<size_t> q_blocks(bref.begin(), bref.end());
          int base_local_mis = 0;
          for (size_t b : q_blocks) {
            base_local_mis += EvaluateLocalBlockWithModel(b, env.mips_cfg, view).total_mismatches;
          }
          const absl::btree_map<int, int> trial_demote = {{cand.q, h_pref}};
          PreReloadSimView trial_view;
          const PreAlterTrialScore trial = EvaluateTrialPreAlterRewrite(
              env, all_parsed_blocks, *out, /*coalesce_into=*/{}, trial_demote, q_blocks,
              /*check_sched1=*/false, &trial_view);
          bool pref_pruned = false;
          if (trial_view.cached_global_model.has_value() && p_other >= 0 &&
              p_other < static_cast<int>(trial_view.cached_global_model->reg_allocno.size())) {
            const int ta = trial_view.cached_global_model->reg_allocno[p_other];
            pref_pruned =
                (ta < 0) ||
                !PrunedGlobalPreferences(*trial_view.cached_global_model, ta).TestBit(h_pref);
          }
          if (trial.local_mismatches <= base_local_mis &&
              (trial.global_primary_mismatches < base_gsim.primary_mismatches ||
               (trial.global_primary_mismatches <= base_gsim.primary_mismatches && pref_pruned))) {
            ApplyLocalResolutionRewrites(/*coalesce_into=*/{}, trial_demote, env.gp64,
                                         all_parsed_blocks_ptr, out, env.pun_n_sets);
            *view = std::move(trial_view);
            applied_any = true;
            break;
          }
        }
      }
    }
    if (!applied_any) {
      break;
    }
  }
}

void PostProcessPreAlterCfg(
    const CompilationProfile& profile, const ParsedCompilerFlags& compiler_flags, bool gp64,
    bool fp64, const absl::flat_hash_set<int64_t>& reload_spill_offsets, int first_pseudo_regno,
    int input_max_regno, const std::vector<std::vector<int>>& cs_save_span,
    const std::vector<std::vector<int>>& cs_restore_span, absl::btree_map<int, int>* pun_n_sets,
    std::vector<std::vector<RtlPatternAndNotes>>* parsed_blocks, RtlControlFlowGraph* out) {
  absl::btree_set<int> pure_spill_hrs;
  absl::btree_set<int> orig_explicit_hrs;
  const std::vector<std::vector<uint64_t>> demoted_reload_scratch_masks =
      DemoteReloadAndCallerSaveHardScratches(compiler_flags, gp64, fp64, cs_save_span,
                                             parsed_blocks, out, pun_n_sets, &pure_spill_hrs,
                                             &orig_explicit_hrs);
  if (compiler_flags.opt_level == 0) {
    CoalesceO0SameRegRenumberRmwPseudos(gp64, out, parsed_blocks);
    CoalesceO0ExhaustedCalleeSavedFprPseudos(parsed_blocks, out);
    UnifyO0NoConflictBlockClobberAndSelfMove(parsed_blocks, out);
    PromoteNonConflictingSingleBlockMdPseudos(profile, compiler_flags, parsed_blocks, out);
  } else {
    const PreAlterModelEnv env{
        .profile = profile,
        .parsed_flags = compiler_flags,
        .mips_cfg = ExtractMipsTargetConfig(compiler_flags),
        .gp64 = gp64,
        .fp64 = fp64,
        .reload_spill_offsets = reload_spill_offsets,
        .demoted_reload_scratch_masks = demoted_reload_scratch_masks,
        .cs_save_span = cs_save_span,
        .cs_restore_span = cs_restore_span,
        .pun_n_sets = pun_n_sets,
    };
    PreReloadSimView sim_view = BuildPreReloadSimView(
        profile, env.mips_cfg, *out, *parsed_blocks, reload_spill_offsets,
        demoted_reload_scratch_masks, cs_save_span, cs_restore_span, gp64, fp64,
        /*skip_instruction_string_formatting=*/true);
    CoalesceRmwSameRegPseudosWithModel(env, parsed_blocks, out, &sim_view);
    CoalesceDisjointSameHardRegPseudosWithModel(env, parsed_blocks, out, &sim_view);
    ResolveGlobalPreferenceConflictsWithModel(env, parsed_blocks, out, &sim_view);
    const bool md_changed =
        PromoteNonConflictingSingleBlockMdPseudos(profile, compiler_flags, parsed_blocks, out);
    const bool deathless_changed =
        ResolveDeathlessLocalPseudos(profile, compiler_flags, gp64, out, parsed_blocks, pun_n_sets);
    ResolveLocalFalseCombineAndSuggPseudos(
        profile, compiler_flags, gp64, fp64, reload_spill_offsets, demoted_reload_scratch_masks,
        cs_save_span, cs_restore_span, out, parsed_blocks,
        (!md_changed && !deathless_changed) ? &sim_view : nullptr, pun_n_sets);
    (void)ResolveDeathlessLocalPseudos(profile, compiler_flags, gp64, out, parsed_blocks,
                                       pun_n_sets);
    if (!pure_spill_hrs.empty()) {
      const absl::flat_hash_map<int, ScratchCandStats> post_stats =
          CollectScratchCandStats(*parsed_blocks, *out);
      absl::flat_hash_map<int, int> late_clobber_demote;
      DemoteSpilledParallelClobberPseudos(gp64, fp64, post_stats, pure_spill_hrs, *parsed_blocks,
                                          *out, &late_clobber_demote, &orig_explicit_hrs);
      absl::erase_if(late_clobber_demote,
                     [](const auto& kv) { return kv.second == kFramePointerRegno; });
      if (!late_clobber_demote.empty()) {
        (void)ApplyDemotedReloadScratches(gp64, fp64, late_clobber_demote, parsed_blocks, out,
                                          pun_n_sets);
      }
    }
  }
  CompactAndRefreshPreAlterSideband(first_pseudo_regno, input_max_regno, compiler_flags.opt_level,
                                    *pun_n_sets, parsed_blocks, out);
}

// On R3000 (`!mem_move_cost_6 && !soft_float`), `MEMORY_MOVE_COST == 4` equals
// `REGISTER_MOVE_COST(GR_REGS, FP_REGS) == 4` (`config/mips/mips.h:2914-2929`), so `regclass.c`
// (`p->cost[GR_REGS] < p->mem_cost`) sets `reg_alternate_class = NO_REGS` for
// any float pseudo participating in an FP operation (`reg_preferred_class =
// FP_REGS`). Neither `local_alloc` nor `global_alloc` can ever assign such a
// pseudo to a GPR; any non-ABI-arg GPR float web feeding an FPR input reload
// into an FP operation is therefore a user-declared explicit hard register.
void PinNonMemMoveCost6GprFloatWebs(
    const ParsedCompilerFlags& compiler_flags,
    const std::vector<std::vector<RtlPatternAndNotes>>& parsed_blocks,
    const std::vector<RegOccurrence>& occs,
    const absl::flat_hash_map<const RtlExpr*, int>& expr_to_occ,
    const absl::flat_hash_map<int, std::vector<int>>& members_by_root, WebUnionFind* uf,
    std::vector<bool>* pinned_seed) {
  if (compiler_flags.opt_level <= 0) {
    return;
  }
  bool soft_float = false;
  int mips_isa = 1;
  std::string cpu_str;
  for (const std::string& tok : compiler_flags.raw_tokens) {
    if (tok == "-msoft-float") {
      soft_float = true;
    } else if (tok == "-mhard-float") {
      soft_float = false;
    } else if (tok == "-mips1") {
      mips_isa = 1;
    } else if (tok == "-mips2") {
      mips_isa = 2;
    } else if (tok == "-mips3") {
      mips_isa = 3;
    } else if (tok == "-mips4") {
      mips_isa = 4;
    } else if (tok == "-m4650") {
      cpu_str = "r4650";
    } else if (tok.compare(0, 6, "-mcpu=") == 0) {
      cpu_str = tok.substr(6);
    }
  }
  bool mem_move_cost_6 = false;
  if (cpu_str.empty() || cpu_str == "default" || cpu_str == "DEFAULT") {
    mem_move_cost_6 = (mips_isa == 2 || mips_isa == 3);
  } else {
    std::string p = cpu_str;
    if (!p.empty() && (p[0] == 'r' || p[0] == 'R')) {
      p.erase(0, 1);
    }
    mem_move_cost_6 = (p == "4000" || p == "4k" || p == "4K" || p == "4400" || p == "6000" ||
                       p == "6k" || p == "6K");
  }
  if (soft_float || mem_move_cost_6) {
    return;
  }

  for (const auto& blk : parsed_blocks) {
    for (size_t i = 0; i + 1 < blk.size(); ++i) {
      const RtlExpr& pat = blk[i].pattern;
      if (!pat.IsSet() || !pat.SetDest().IsHardReg() || pat.SetDest().flags.Any() ||
          !pat.SetSrc().IsHardReg() || pat.SetDest().mode != pat.SetSrc().mode ||
          (pat.SetDest().mode != RtlMachineMode::kSF &&
           pat.SetDest().mode != RtlMachineMode::kDF)) {
        continue;
      }
      const int fpr = pat.SetDest().RegNo();
      const int gpr = pat.SetSrc().RegNo();
      if (fpr < 32 || fpr >= 64 || ((gpr < 8 || gpr > 25) && gpr != kFramePointerRegno)) {
        continue;
      }
      bool feeds_fp_op = false;
      for (size_t k = i + 1; k < blk.size(); ++k) {
        const RtlExpr& kpat = blk[k].pattern;
        if (kpat.IsSet() && kpat.SetSrc().op != RtlOp::kReg && kpat.SetSrc().op != RtlOp::kMem &&
            kpat.SetSrc().op != RtlOp::kConstDouble && kpat.SetSrc().ContainsReg(fpr)) {
          feeds_fp_op = true;
          break;
        }
        if (ContainsCallOp(kpat) || kpat.op == RtlOp::kSequence ||
            (kpat.IsSet() && kpat.SetDest().op == RtlOp::kPc) || kpat.ContainsReg(fpr)) {
          break;
        }
      }
      if (!feeds_fp_op) {
        continue;
      }
      const int occ_id = LookupOccId(pat.SetSrc(), expr_to_occ);
      if (occ_id < 0) {
        continue;
      }
      const int root = uf->Find(occ_id);
      const auto mit = members_by_root.find(root);
      if (mit != members_by_root.end() &&
          std::any_of(mit->second.begin(), mit->second.end(),
                      [&](int m) { return occs[m].set_count > 0; })) {
        (*pinned_seed)[occ_id] = true;
      }
    }
  }
}

// Mirrors `local-alloc.c:700-839, 1004-1007` (`optimize_reg_copy_1`) +
// `reload1.c:5186-5257` (`choose_reload_regs` reload inheritance): returns true
// when `blk[i]` is a cross-class FP->GPR copy `(set (reg:SF/DF r_gpr)
// (reg:SF/DF r_fpr))` carrying `(REG_DEAD r_fpr)` followed in the same block by
// an FPR-only arithmetic consumer reading `r_fpr` with both `r_gpr` and `r_fpr`
// unmodified (and no call) in between. Suppressing the `REG_DEAD r_fpr` kill on
// `blk[i]` during web collection unifies the inherited read with `r_fpr`'s
// pseudo web so `invert_reload.cc` Pass D can reverse the reload inheritance.
bool HasLaterCrossClassReloadInheritedFprRead(const std::vector<RtlPatternAndNotes>& blk, size_t i,
                                              bool gp64, bool fp64) {
  const RtlPatternAndNotes& pn = blk[i];
  if (!pn.pattern.IsSet() || !pn.pattern.SetDest().IsHardReg() ||
      !pn.pattern.SetSrc().IsHardReg() || pn.pattern.SetDest().IsArgPointerReg() ||
      pn.pattern.SetSrc().IsArgPointerReg() ||
      pn.pattern.SetDest().mode != pn.pattern.SetSrc().mode ||
      (pn.pattern.SetDest().mode != RtlMachineMode::kSF &&
       pn.pattern.SetDest().mode != RtlMachineMode::kDF)) {
    return false;
  }
  const int r_gpr = pn.pattern.SetDest().RegNo();
  const int r_fpr = pn.pattern.SetSrc().RegNo();
  if (r_gpr < 0 || r_gpr >= 32 || r_fpr < 32 || r_fpr >= 64) {
    return false;
  }
  const bool has_dead_fpr =
      std::any_of(pn.reg_notes.begin(), pn.reg_notes.end(), [&](const RtlRegNote& n) {
        return n.kind == RtlMachineMode::kRegDead && n.datum.IsHardReg() &&
               n.datum.RegNo() == r_fpr;
      });
  if (!has_dead_fpr) {
    return false;
  }
  const int gpr_span = std::max(1, MipsHardRegNregs(r_gpr, pn.pattern.SetDest().mode, gp64, fp64));
  const int fpr_span = std::max(1, MipsHardRegNregs(r_fpr, pn.pattern.SetSrc().mode, gp64, fp64));
  for (size_t m = i + 1; m < blk.size(); ++m) {
    const RtlExpr& mpat = blk[m].pattern;
    if (ContainsCallOp(mpat) || mpat.op == RtlOp::kSequence ||
        (mpat.IsSet() && mpat.SetDest().op == RtlOp::kPc)) {
      return false;
    }
    if (mpat.IsSet() && mpat.SetSrc().op != RtlOp::kReg && mpat.SetSrc().op != RtlOp::kMem &&
        mpat.SetSrc().op != RtlOp::kConstDouble &&
        (mpat.SetSrc().mode == RtlMachineMode::kSF || mpat.SetSrc().mode == RtlMachineMode::kDF ||
         mpat.SetSrc().op == RtlOp::kFix || mpat.SetSrc().op == RtlOp::kUnsignedFix)) {
      for (int w = 0; w < fpr_span; ++w) {
        if (mpat.SetSrc().ContainsReg(r_fpr + w)) {
          return true;
        }
      }
    }
    std::array<bool, kFirstPseudoRegister> written{};
    CollectWrittenHardRegWordsInPattern(mpat, gp64, fp64, &written);
    for (int w = 0; w < gpr_span; ++w) {
      if (r_gpr + w < kFirstPseudoRegister && written[r_gpr + w]) {
        return false;
      }
    }
    for (int w = 0; w < fpr_span; ++w) {
      if (r_fpr + w < kFirstPseudoRegister && written[r_fpr + w]) {
        return false;
      }
    }
  }
  return false;
}

// Mirrors `reload.c:1010-1026` (`push_reload`), `reload1.c:2309-2326,
// 5704-5707` (`alter_reg` / `emit_reload_insns`), `final.c:2095-2107`
// (`alter_subreg`), and `config/mips/mips.md:2485-2575` (`fix_trunc*`
// `PARALLEL` FP consumers): returns true when `blk[i]` is a bare `mtc1`/`dmtc1`
// input reload `(set (reg:SF|DF fpr) (reg:SF|DF gpr))` of a union-punned
// `(subreg:SF|DF (reg:SI|DI p) 0)` carrying no float-mode `(REG_DEAD (reg:SF|DF
// gpr))` while either `blk[i]` or its first consuming insn in `blk` carries
// the matching integer-mode `(REG_DEAD (reg:SI|DI gpr))`.
bool IsMtc1SubregInputReloadWithIntDead(const std::vector<RtlPatternAndNotes>& blk, size_t i,
                                        bool gp64, bool fp64, bool fp_is_fixed) {
  const RtlPatternAndNotes& pn = blk[i];
  if (!pn.pattern.IsSet() || !pn.pattern.SetDest().IsHardReg() ||
      !pn.pattern.SetSrc().IsHardReg() || pn.pattern.SetDest().IsArgPointerReg() ||
      pn.pattern.SetSrc().IsArgPointerReg() ||
      pn.pattern.SetDest().mode != pn.pattern.SetSrc().mode ||
      (pn.pattern.SetDest().mode != RtlMachineMode::kSF &&
       pn.pattern.SetDest().mode != RtlMachineMode::kDF)) {
    return false;
  }
  const int r_fpr = pn.pattern.SetDest().RegNo();
  const int r_gpr = pn.pattern.SetSrc().RegNo();
  if (r_fpr < 32 || r_fpr >= 64 ||
      !((r_gpr >= 2 && r_gpr <= 25) || (!fp_is_fixed && r_gpr == kFramePointerRegno))) {
    return false;
  }
  const RtlMachineMode float_mode = pn.pattern.SetSrc().mode;
  const RtlMachineMode int_mode =
      (float_mode == RtlMachineMode::kSF) ? RtlMachineMode::kSI : RtlMachineMode::kDI;
  auto has_dead = [&](const RtlPatternAndNotes& insn, RtlMachineMode mode) {
    return std::any_of(insn.reg_notes.begin(), insn.reg_notes.end(), [&](const RtlRegNote& n) {
      return n.kind == RtlMachineMode::kRegDead && n.datum.IsHardReg() &&
             n.datum.RegNo() == r_gpr && n.datum.mode == mode;
    });
  };
  if (has_dead(pn, float_mode)) {
    return false;
  }
  if (has_dead(pn, int_mode)) {
    return true;
  }
  const int gpr_span = std::max(1, MipsHardRegNregs(r_gpr, float_mode, gp64, fp64));
  const int fpr_span = std::max(1, MipsHardRegNregs(r_fpr, float_mode, gp64, fp64));
  auto set_reads_fpr = [&](const RtlExpr& s) -> bool {
    if (!s.IsSet()) {
      return false;
    }
    for (int w = 0; w < fpr_span; ++w) {
      if (s.SetSrc().ContainsReg(r_fpr + w)) {
        return true;
      }
    }
    return false;
  };
  for (size_t m = i + 1; m < blk.size(); ++m) {
    const RtlExpr& mpat = blk[m].pattern;
    if (ContainsCallOp(mpat) || mpat.op == RtlOp::kSequence || mpat.op == RtlOp::kReturn ||
        (mpat.IsSet() && mpat.SetDest().op == RtlOp::kPc)) {
      return false;
    }
    bool reads_fpr = false;
    if (mpat.IsSet()) {
      reads_fpr = set_reads_fpr(mpat);
    } else if (mpat.op == RtlOp::kParallel) {
      for (const RtlExpr& sub : mpat.children) {
        if (sub.op == RtlOp::kReturn || (sub.IsSet() && sub.SetDest().op == RtlOp::kPc)) {
          return false;
        }
        if (set_reads_fpr(sub)) {
          reads_fpr = true;
        }
      }
    }
    if (reads_fpr) {
      return has_dead(blk[m], int_mode);
    }
    std::array<bool, kFirstPseudoRegister> written{};
    CollectWrittenHardRegWordsInPattern(mpat, gp64, fp64, &written);
    for (int w = 0; w < gpr_span; ++w) {
      if (r_gpr + w < kFirstPseudoRegister && written[r_gpr + w]) {
        return false;
      }
    }
    for (int w = 0; w < fpr_span; ++w) {
      if (r_fpr + w < kFirstPseudoRegister && written[r_fpr + w]) {
        return false;
      }
    }
  }
  return false;
}

// Mirrors `reload.c:1013-1025` (`push_reload`) + `reload1.c:2309-2326, 5641`
// (`alter_reg` / `emit_reload_insns`): returns true when `blk[i]` is a bare
// `mfc1`/`dmfc1` output reload `(set (reg:SF|DF gpr) (reg:SF|DF fpr))`
// immediately preceded in `blk` (ignoring notes) by a non-copy/non-mem FP ALU
// `(set (reg:SF|DF fpr) <fp_alu>)` defining `fpr`. Standalone `mfc1` copies
// from FP arguments/registers are NEVER output reloads and return false.
bool IsProvenFpAluMfc1OutputReload(const std::vector<RtlPatternAndNotes>& blk, size_t i, bool gp64,
                                   bool fp_is_fixed) {
  const RtlPatternAndNotes& pn = blk[i];
  if (!pn.pattern.IsSet() || !pn.pattern.SetDest().IsHardReg() ||
      !pn.pattern.SetSrc().IsHardReg() || pn.pattern.SetDest().IsArgPointerReg() ||
      pn.pattern.SetSrc().IsArgPointerReg() || pn.pattern.SetDest().flags.Any() ||
      pn.pattern.SetSrc().flags.integrated ||
      pn.pattern.SetDest().mode != pn.pattern.SetSrc().mode ||
      (pn.pattern.SetDest().mode != RtlMachineMode::kSF &&
       pn.pattern.SetDest().mode != RtlMachineMode::kDF)) {
    return false;
  }
  const int r_gpr = pn.pattern.SetDest().RegNo();
  const int r_fpr = pn.pattern.SetSrc().RegNo();
  const RtlMachineMode fmode = pn.pattern.SetDest().mode;
  if (r_fpr < kFirstFprRegnum || r_fpr > kLastFprRegnum) {
    return false;
  }
  const bool valid_gpr =
      (r_gpr >= 2 && r_gpr <= 25) || (!fp_is_fixed && r_gpr == kFramePointerRegno);
  if (!valid_gpr || (!gp64 && fmode == RtlMachineMode::kDF && ((r_gpr & 1) != 0 || r_gpr > 24))) {
    return false;
  }
  if (HasRegDeadOrUnusedNoteForReg(pn, r_gpr, /*include_unused=*/true)) {
    return false;
  }
  for (size_t rev = i; rev > 0; --rev) {
    const RtlExpr& prev_pat = blk[rev - 1].pattern;
    if (prev_pat.op == RtlOp::kNote) {
      continue;
    }
    if (!prev_pat.IsSet() || !prev_pat.SetDest().IsHardReg() ||
        prev_pat.SetDest().IsArgPointerReg() || prev_pat.SetDest().flags.integrated ||
        prev_pat.SetDest().RegNo() != r_fpr || prev_pat.SetDest().mode != fmode) {
      return false;
    }
    switch (prev_pat.SetSrc().op) {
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
        return true;
      default:
        return false;
    }
  }
  return false;
}

struct ParsedAlterRegInput {
  std::vector<std::vector<RtlPatternAndNotes>> parsed_blocks;
  std::optional<RtlPatternAndNotes> epilogue_delay_parsed;
  int max_existing_regno = kFirstPseudoRegister - 1;
  ParsedCompilerFlags compiler_flags;
  bool gp64 = false;
  bool fp64 = false;
  bool fp_is_fixed = false;
  bool can_check_stack_slots = false;
  RtlControlFlowGraph fusage_cfg;
  std::vector<std::vector<bool>> is_exit_tail;
};

bool ValidateAndParseInvertAlterRegInput(const RtlControlFlowGraph& allocated_cfg,
                                         const CompilationProfile& profile, int first_pseudo_regno,
                                         ParsedAlterRegInput* in) {
  if (allocated_cfg.rpo_blocks.empty() || first_pseudo_regno < kFirstPseudoRegister) {
    return false;
  }

  const size_t num_blocks = allocated_cfg.rpo_blocks.size();
  in->parsed_blocks.assign(num_blocks, {});
  in->max_existing_regno = first_pseudo_regno - 1;

  for (size_t b = 0; b < num_blocks; ++b) {
    const RtlBasicBlock& blk = allocated_cfg.rpo_blocks[b];
    if (blk.id != static_cast<uint32_t>(b)) {
      return false;
    }
    for (size_t succ : blk.successors) {
      if (succ >= num_blocks) {
        return false;
      }
    }
    for (size_t target : blk.addr_vec_targets) {
      if (target >= num_blocks) {
        return false;
      }
    }
    in->parsed_blocks[b].reserve(blk.instructions.size());
    for (size_t k = 0; k < blk.instructions.size(); ++k) {
      const std::string& pat = blk.instructions[k];
      if (pat.empty()) {
        return false;
      }
      auto parsed = ParsePatternAndNotes(pat);
      if (!parsed.ok()) {
        return false;
      }
      if (k < blk.rtl_insns.size() && blk.rtl_insns[k].has_explicit_call_fusage &&
          !parsed->has_explicit_call_fusage) {
        parsed->has_explicit_call_fusage = true;
        parsed->call_fusage = blk.rtl_insns[k].call_fusage;
      }
      if (!ValidateExprStructure(parsed->pattern, num_blocks)) {
        return false;
      }
      RecordMaxRegNo(parsed->pattern, &in->max_existing_regno);
      for (const RtlRegNote& note : parsed->reg_notes) {
        if (note.kind == RtlMachineMode::kUnknown ||
            (note.list_op == RtlOp::kExprList && !ValidateExprStructure(note.datum, num_blocks))) {
          return false;
        }
        if (note.list_op == RtlOp::kExprList) {
          RecordMaxRegNo(note.datum, &in->max_existing_regno);
        }
      }
      in->parsed_blocks[b].push_back(*std::move(parsed));
    }
  }

  if (allocated_cfg.sideband.epilogue_delay_pattern.has_value() &&
      !allocated_cfg.sideband.epilogue_delay_pattern->empty()) {
    auto ep_parsed = ParsePatternAndNotes(*allocated_cfg.sideband.epilogue_delay_pattern);
    if (!ep_parsed.ok() || !ValidateExprStructure(ep_parsed->pattern, num_blocks)) {
      return false;
    }
    RecordMaxRegNo(ep_parsed->pattern, &in->max_existing_regno);
    for (const RtlRegNote& note : ep_parsed->reg_notes) {
      if (note.kind == RtlMachineMode::kUnknown ||
          (note.list_op == RtlOp::kExprList && !ValidateExprStructure(note.datum, num_blocks))) {
        return false;
      }
      if (note.list_op == RtlOp::kExprList) {
        RecordMaxRegNo(note.datum, &in->max_existing_regno);
      }
    }
    in->epilogue_delay_parsed = *std::move(ep_parsed);
  }

  in->compiler_flags = ParseCompilationProfileFlags(profile);
  DetectMipsRegisterWidthFlags(allocated_cfg, &profile, &in->gp64, &in->fp64);
  in->fp_is_fixed =
      allocated_cfg.sideband.frame_pointer_needed || !in->compiler_flags.flag_omit_frame_pointer;
  const int frame_size_bytes = allocated_cfg.sideband.frame_size_bytes;
  const int outgoing_args_size = allocated_cfg.sideband.outgoing_args_size;
  in->can_check_stack_slots = in->compiler_flags.opt_level == 0 &&
                              allocated_cfg.sideband.frame_pointer_needed &&
                              !in->compiler_flags.flag_float_store && outgoing_args_size >= 0 &&
                              frame_size_bytes >= kStackSlotAlignmentBytes &&
                              (frame_size_bytes % kStackSlotAlignmentBytes) == 0;

  // Reconstruct missing `call_fusage` on a read-only analysis copy so synthetic
  // `CALL_INSN` inputs without explicit `call_fusage` still preserve outgoing
  // ABI argument registers without altering `has_explicit_call_fusage` on `out`.
  in->fusage_cfg = allocated_cfg;
  for (RtlBasicBlock& blk : in->fusage_cfg.rpo_blocks) {
    if (blk.rtl_insns.size() != blk.instructions.size()) {
      blk.SyncRtlInsnsFromInstructions();
    }
  }
  ReconstructMissingCallFusage(&in->fusage_cfg, profile);

  // Precompute which instructions sit in the exit tail of an exit block (for
  // recognizing unflagged `(use (reg:M 2 v0))` return uses in synthetic tests).
  in->is_exit_tail.assign(num_blocks, {});
  for (size_t b = 0; b < num_blocks; ++b) {
    const RtlBasicBlock& blk = allocated_cfg.rpo_blocks[b];
    const size_t n = in->parsed_blocks[b].size();
    in->is_exit_tail[b].assign(n, false);
    if (blk.successors.empty() && blk.addr_vec_targets.empty()) {
      for (size_t rev = n; rev > 0; --rev) {
        const size_t idx = rev - 1;
        if (!IsTrivialExitTailInsn(in->parsed_blocks[b][idx].pattern)) {
          break;
        }
        in->is_exit_tail[b][idx] = true;
      }
    }
  }
  return true;
}

struct AlterRegOccurrenceTables {
  std::vector<RegOccurrence> occs;
  absl::flat_hash_map<const RtlExpr*, int> expr_to_occ;
  absl::flat_hash_map<int, StackSlotStats> stack_slots;
  absl::flat_hash_set<int> invalidated_slots;
  std::vector<std::vector<int>> cs_save_span;
  std::vector<std::vector<int>> cs_restore_span;
  std::vector<std::vector<uint8_t>> is_o0_scope_start_use;
  std::vector<std::vector<bool>> suppress_exit_use_pin;
  std::vector<std::vector<bool>> is_paired_libcall;
  std::vector<std::vector<bool>> is_paired_retval;
  std::vector<std::vector<int>> insn_suids;
  int epilogue_delay_suid = -1;
};

// Pass 1: Register all candidate hard-register AST occurrences with loop-depth
// reference weights, precompute caller-save & libcall/scope markers, and
// analyze `$fp`-relative 8-byte `alter_reg` stack slots at `-O0`.
void CollectHardRegOccurrencesAndStackSlots(const RtlControlFlowGraph& allocated_cfg,
                                            const ParsedAlterRegInput& in,
                                            AlterRegOccurrenceTables* tbl) {
  const size_t num_blocks = allocated_cfg.rpo_blocks.size();
  const int frame_size_bytes = allocated_cfg.sideband.frame_size_bytes;
  const int outgoing_args_size = allocated_cfg.sideband.outgoing_args_size;
  std::array<bool, kFirstPseudoRegister> b0_written_hard_regs{};

  PrecomputeCallerSavePairs(allocated_cfg, in.compiler_flags, in.gp64, in.fp64, in.parsed_blocks,
                            &tbl->cs_save_span, &tbl->cs_restore_span);

  const bool is_o0 = (in.compiler_flags.opt_level == 0);
  std::vector<bool> block_needs_label;
  std::vector<int> trailing_suids;
  if (is_o0) {
    ComputeO0BlockSuidOffsets(allocated_cfg, in.parsed_blocks, &block_needs_label, &trailing_suids);
    tbl->insn_suids.resize(num_blocks);
  }
  int cur_suid = 0;

  int loop_depth = 1;
  for (size_t b = 0; b < num_blocks; ++b) {
    const RtlBasicBlock& blk = allocated_cfg.rpo_blocks[b];
    if (is_o0) {
      if (block_needs_label[b]) {
        ++cur_suid;
      }
      tbl->insn_suids[b].assign(in.parsed_blocks[b].size(), -1);
    }
    for (size_t i = 0; i < in.parsed_blocks[b].size(); ++i) {
      if (is_o0) {
        ++cur_suid;
        tbl->insn_suids[b][i] = cur_suid;
      }
      if (auto lk = ExtractLoopNoteKind(blk, i, in.parsed_blocks[b][i].pattern); lk.has_value()) {
        if (*lk == RtlLoopNoteKind::kLoopBeg) {
          ++loop_depth;
        } else if (*lk == RtlLoopNoteKind::kLoopEnd) {
          loop_depth = std::max(1, loop_depth - 1);
        }
      }
      const int ref_weight = (in.compiler_flags.opt_level > 0) ? loop_depth : 1;
      const RtlPatternAndNotes& pn = in.parsed_blocks[b][i];
      bool lift_di_clobber = (in.compiler_flags.opt_level == 0);
      if (!lift_di_clobber && !in.gp64 && pn.pattern.op == RtlOp::kParallel &&
          pn.pattern.children.size() == 2 && pn.pattern.children[0].IsSet() &&
          pn.pattern.children[1].op == RtlOp::kClobber &&
          pn.pattern.children[1].children.size() == 1 &&
          pn.pattern.children[1].children[0].IsHardReg()) {
        const int chr = pn.pattern.children[1].children[0].RegNo();
        const RtlExpr& sdst = pn.pattern.children[0].SetDest();
        const bool overlaps_dst =
            sdst.IsHardReg() && (chr == sdst.RegNo() || chr == sdst.RegNo() + 1);
        if (!overlaps_dst) {
          for (const RtlRegNote& n : pn.reg_notes) {
            if (n.kind == RtlMachineMode::kRegUnused && n.datum.IsHardReg() &&
                n.datum.RegNo() == chr) {
              lift_di_clobber = true;
              break;
            }
          }
        }
      }
      if (tbl->cs_save_span[b][i] > 0 || tbl->cs_restore_span[b][i] > 0) {
        continue;
      }
      const size_t occ_begin = tbl->occs.size();
      if (pn.pattern.op == RtlOp::kSequence) {
        for (const RtlExpr& sub : pn.pattern.children) {
          if (!sub.children.empty()) {
            RegisterPatternOccurrences(sub.children[0], /*in_set_dest=*/false,
                                       /*in_clobber=*/false, ref_weight, in.gp64, in.fp64,
                                       in.fp_is_fixed, lift_di_clobber, &tbl->occs,
                                       &tbl->expr_to_occ);
          }
        }
      } else if (IsStandaloneDeadHardClobberInsn(pn, in.gp64, in.fp64, in.fp_is_fixed)) {
        const RtlExpr& target = pn.pattern.children[0];
        const int occ_id = static_cast<int>(tbl->occs.size());
        const int span =
            std::max(1, MipsHardRegNregs(target.RegNo(), target.mode, in.gp64, in.fp64));
        tbl->occs.push_back(RegOccurrence{
            .sig = MakeRegWebSignature(target),
            .word_span = span,
            .ref_weight = ref_weight,
            .set_count = 1,
            .is_clobber_only = false,
            .is_clobber_dest = true,
        });
        tbl->expr_to_occ.emplace(&target, occ_id);
      } else {
        RegisterPatternOccurrences(pn.pattern, /*in_set_dest=*/false, /*in_clobber=*/false,
                                   ref_weight, in.gp64, in.fp64, in.fp_is_fixed, lift_di_clobber,
                                   &tbl->occs, &tbl->expr_to_occ);
        if (pn.pattern.op == RtlOp::kUse && pn.pattern.children.size() == 1) {
          const int u_occ = LookupOccId(pn.pattern.children[0], tbl->expr_to_occ);
          if (u_occ >= 0) {
            tbl->occs[u_occ].is_top_level_use = true;
          }
        }
      }
      for (size_t k = occ_begin; k < tbl->occs.size(); ++k) {
        tbl->occs[k].linear_suid = is_o0 ? cur_suid : -1;
        tbl->occs[k].block_idx = static_cast<int>(b);
        tbl->occs[k].insn_idx = static_cast<int>(i);
      }

      if (in.can_check_stack_slots) {
        AnalyzeFpStackSlots(pn.pattern, /*in_set_dest=*/false, /*in_note=*/false, ref_weight,
                            frame_size_bytes, outgoing_args_size, &tbl->stack_slots,
                            &tbl->invalidated_slots);
        InvalidateO0MdSecondarySpillFpSlot(in.parsed_blocks[b], i, in.gp64, frame_size_bytes,
                                           outgoing_args_size, &tbl->invalidated_slots);
        if (b == 0) {
          MarkEntryArgFpSlotAndStepB0Writes(pn.pattern, in.gp64, in.fp64, frame_size_bytes,
                                            outgoing_args_size, &b0_written_hard_regs,
                                            &tbl->stack_slots);
        }
        for (const RtlRegNote& note : pn.reg_notes) {
          if (note.list_op == RtlOp::kExprList) {
            AnalyzeFpStackSlots(note.datum, /*in_set_dest=*/false, /*in_note=*/true, ref_weight,
                                frame_size_bytes, outgoing_args_size, &tbl->stack_slots,
                                &tbl->invalidated_slots);
          }
        }
      }
    }
    if (is_o0) {
      cur_suid += trailing_suids[b];
    }
  }

  if (in.epilogue_delay_parsed.has_value()) {
    if (is_o0) {
      tbl->epilogue_delay_suid = ++cur_suid;
    }
    bool ep_lift_di_clobber = (in.compiler_flags.opt_level == 0);
    if (!ep_lift_di_clobber && !in.gp64 &&
        in.epilogue_delay_parsed->pattern.op == RtlOp::kParallel &&
        in.epilogue_delay_parsed->pattern.children.size() == 2 &&
        in.epilogue_delay_parsed->pattern.children[0].IsSet() &&
        in.epilogue_delay_parsed->pattern.children[1].op == RtlOp::kClobber &&
        in.epilogue_delay_parsed->pattern.children[1].children.size() == 1 &&
        in.epilogue_delay_parsed->pattern.children[1].children[0].IsHardReg()) {
      const int chr = in.epilogue_delay_parsed->pattern.children[1].children[0].RegNo();
      for (const RtlRegNote& n : in.epilogue_delay_parsed->reg_notes) {
        if (n.kind == RtlMachineMode::kRegUnused && n.datum.IsHardReg() && n.datum.RegNo() == chr) {
          ep_lift_di_clobber = true;
          break;
        }
      }
    }
    const size_t ep_occ_begin = tbl->occs.size();
    RegisterPatternOccurrences(in.epilogue_delay_parsed->pattern, /*in_set_dest=*/false,
                               /*in_clobber=*/false, /*ref_weight=*/1, in.gp64, in.fp64,
                               in.fp_is_fixed, ep_lift_di_clobber, &tbl->occs, &tbl->expr_to_occ);
    for (size_t k = ep_occ_begin; k < tbl->occs.size(); ++k) {
      tbl->occs[k].linear_suid = is_o0 ? tbl->epilogue_delay_suid : -1;
    }
    if (in.can_check_stack_slots) {
      AnalyzeFpStackSlots(in.epilogue_delay_parsed->pattern, /*in_set_dest=*/false,
                          /*in_note=*/false, /*ref_weight=*/1, frame_size_bytes, outgoing_args_size,
                          &tbl->stack_slots, &tbl->invalidated_slots);
    }
  }

  PrecomputeO0ScopeUseFlags(in.fusage_cfg, in.parsed_blocks, in.is_exit_tail,
                            in.compiler_flags.opt_level, in.gp64, in.fp64,
                            &tbl->is_o0_scope_start_use, &tbl->suppress_exit_use_pin);
  PrecomputePairedLibcallScopes(in.parsed_blocks, tbl->occs, tbl->expr_to_occ,
                                &tbl->is_paired_libcall, &tbl->is_paired_retval);
}

std::vector<RtlExpr> EffectiveCallFusageForAlterReg(const ParsedAlterRegInput& in, size_t b,
                                                    size_t i, const RtlPatternAndNotes& pn) {
  if (pn.has_explicit_call_fusage) {
    return pn.call_fusage;
  }
  if (pn.pattern.op == RtlOp::kSequence && !pn.pattern.children.empty() &&
      pn.pattern.children[0].op == RtlOp::kCallInsn) {
    auto sub = RtlPatternAndNotes::FromSequenceSubInsn(pn.pattern.children[0]);
    if (sub.ok() && sub->has_explicit_call_fusage) {
      return sub->call_fusage;
    }
  }
  if (i < in.fusage_cfg.rpo_blocks[b].rtl_insns.size() &&
      in.fusage_cfg.rpo_blocks[b].rtl_insns[i].has_explicit_call_fusage) {
    return in.fusage_cfg.rpo_blocks[b].rtl_insns[i].call_fusage;
  }
  return {};
}

void StepInsnOrSequenceForAlterReg(const ParsedAlterRegInput& in,
                                   const AlterRegOccurrenceTables& tbl, size_t b, size_t i,
                                   ReachState* state, ReachState* cs_saved,
                                   std::vector<int>* open_libcall_clobbers, WebCollector* collector,
                                   InsnNoteContext* top_note_ctx,
                                   std::vector<InsnNoteContext>* seq_sub_note_ctxs,
                                   ReachState* out_annulled_fallthrough_state,
                                   bool* out_has_annulled_split) {
  *out_has_annulled_split = false;
  const RtlPatternAndNotes& pn = in.parsed_blocks[b][i];
  const bool has_libcall_note = HasRegNoteKind(pn, RtlMachineMode::kRegLibcall);
  if (tbl.is_paired_libcall[b][i]) {
    open_libcall_clobbers->push_back(
        ExtractStandaloneClobberTargetOccId(pn.pattern, tbl.expr_to_occ));
  }
  auto pop_libcall_if_retval = [&]() {
    if (!tbl.is_paired_retval[b][i] || open_libcall_clobbers->empty()) {
      return;
    }
    auto pattern_sets_sig = [&](const RegWebSignature& clob_sig) {
      bool matched = false;
      auto check_set = [&](const RtlExpr& s) {
        if (s.op == RtlOp::kSet && !s.children.empty()) {
          const RtlExpr* dst_node =
              (s.children[0].op == RtlOp::kSubreg && !s.children[0].children.empty())
                  ? &s.children[0].children[0]
                  : &s.children[0];
          const int dst_occ = LookupOccId(*dst_node, tbl.expr_to_occ);
          if (dst_occ >= 0 && tbl.occs[dst_occ].sig.hard_regno == clob_sig.hard_regno &&
              tbl.occs[dst_occ].sig.mode == clob_sig.mode) {
            matched = true;
          }
        }
      };
      if (pn.pattern.op == RtlOp::kParallel) {
        for (const RtlExpr& sub : pn.pattern.children) {
          check_set(sub);
        }
      } else {
        check_set(pn.pattern);
      }
      return matched;
    };
    for (size_t rev = open_libcall_clobbers->size(); rev > 0; --rev) {
      const size_t idx = rev - 1;
      const int clob_occ = (*open_libcall_clobbers)[idx];
      if (clob_occ >= 0 && pattern_sets_sig(tbl.occs[clob_occ].sig)) {
        open_libcall_clobbers->erase(open_libcall_clobbers->begin() + static_cast<ptrdiff_t>(idx));
        return;
      }
    }
    open_libcall_clobbers->pop_back();
  };

  if (tbl.cs_save_span[b][i] > 0) {
    if (top_note_ctx != nullptr) {
      top_note_ctx->pre_reach = *state;
      top_note_ctx->post_reach = *state;
    }
    const int hr = pn.pattern.SetSrc().RegNo();
    for (int k = 0; k < tbl.cs_save_span[b][i] && hr + k < kFirstPseudoRegister; ++k) {
      cs_saved->defs[hr + k] = state->defs[hr + k];
      cs_saved->partial_overwriters[hr + k] = state->partial_overwriters[hr + k];
    }
    pop_libcall_if_retval();
    return;
  }
  if (tbl.cs_restore_span[b][i] > 0) {
    if (top_note_ctx != nullptr) {
      top_note_ctx->pre_reach = *state;
    }
    const int hr = pn.pattern.SetDest().RegNo();
    for (int k = 0; k < tbl.cs_restore_span[b][i] && hr + k < kFirstPseudoRegister; ++k) {
      state->defs[hr + k] = cs_saved->defs[hr + k];
      state->partial_overwriters[hr + k] = cs_saved->partial_overwriters[hr + k];
    }
    if (top_note_ctx != nullptr) {
      top_note_ctx->post_reach = *state;
    }
    pop_libcall_if_retval();
    return;
  }

  const std::vector<RtlExpr> fusage = EffectiveCallFusageForAlterReg(in, b, i, pn);
  const bool kill_dead_hard_regs =
      in.compiler_flags.opt_level > 0 && open_libcall_clobbers->empty() &&
      !tbl.is_paired_retval[b][i] &&
      !HasLaterCrossClassReloadInheritedFprRead(in.parsed_blocks[b], i, in.gp64, in.fp64);
  if (pn.pattern.op != RtlOp::kSequence) {
    // At `-O > 0`, a leading `(use (reg:M hr))` (e.g. from `stmt.c:3498-3499`
    // `expand_decl` scope-start `USE`s surviving into optimized allocation)
    // must unify with its subsequent same-block `SET` only when no live def or
    // ABI input reaches `hr`; otherwise `regclass.c:736-739` ignores `USE`
    // insns and leaves an isolated 0-def `USE` pseudo unallocatable/spilled.
    const uint8_t scope_use_flag = tbl.is_o0_scope_start_use[b][i];
    bool effective_scope_start_use = (scope_use_flag != 0);
    if (effective_scope_start_use && (in.compiler_flags.opt_level > 0 || scope_use_flag == 2) &&
        pn.pattern.op == RtlOp::kUse && !pn.pattern.children.empty() &&
        pn.pattern.children[0].IsHardReg()) {
      const RtlExpr& ureg = pn.pattern.children[0];
      const int r = ureg.RegNo();
      const int span = std::max(1, MipsHardRegNregs(r, ureg.mode, in.gp64, in.fp64));
      const int end_w = std::min(kFirstPseudoRegister, r + span);
      for (int w = r; w < end_w && effective_scope_start_use; ++w) {
        for (int tok : state->defs[w]) {
          if (in.compiler_flags.opt_level > 0 ? (tok != kUninitEntryToken) : (tok >= 0)) {
            effective_scope_start_use = false;
            break;
          }
        }
      }
    }
    const bool allow_mtc1_int_float_pun =
        in.compiler_flags.opt_level > 0 &&
        IsMtc1SubregInputReloadWithIntDead(in.parsed_blocks[b], i, in.gp64, in.fp64,
                                           in.fp_is_fixed);
    StepSinglePatternForward(pn.pattern, pn.reg_notes, kill_dead_hard_regs, fusage,
                             in.is_exit_tail[b][i], has_libcall_note, *open_libcall_clobbers,
                             in.gp64, in.fp64, state, tbl.occs, tbl.expr_to_occ, collector,
                             top_note_ctx, effective_scope_start_use,
                             tbl.suppress_exit_use_pin[b][i], allow_mtc1_int_float_pun);
    bool is_o0_di_self_move_after_init = false;
    if (in.compiler_flags.opt_level == 0 && i > 0 && pn.pattern.op == RtlOp::kSet &&
        pn.pattern.children.size() == 2 && pn.pattern.children[0].IsHardReg() &&
        pn.pattern.children[1].IsHardReg() && !pn.pattern.children[0].flags.integrated &&
        pn.pattern.children[0].mode == RtlMachineMode::kDi &&
        pn.pattern.children[0].RegNo() == pn.pattern.children[1].RegNo()) {
      const int hr = pn.pattern.children[0].RegNo();
      const RtlExpr& prev_pat = in.parsed_blocks[b][i - 1].pattern;
      if (prev_pat.op == RtlOp::kSet && prev_pat.children.size() == 2) {
        if (prev_pat.children[0].op == RtlOp::kSubreg && !prev_pat.children[0].children.empty() &&
            prev_pat.children[0].children[0].IsHardReg() &&
            prev_pat.children[0].children[0].RegNo() == hr) {
          is_o0_di_self_move_after_init = true;
        } else if (prev_pat.children[0].IsHardReg() && prev_pat.children[0].RegNo() == hr &&
                   prev_pat.children[1].IsHardReg() && prev_pat.children[1].RegNo() == 2 &&
                   prev_pat.children[1].mode == RtlMachineMode::kDi) {
          is_o0_di_self_move_after_init = true;
        }
      }
    }
    if (collector != nullptr && pn.pattern.op == RtlOp::kSet && pn.pattern.children.size() == 2 &&
        ((i > 0 && HasRegNoteKind(in.parsed_blocks[b][i - 1], RtlMachineMode::kRegRetval)) ||
         is_o0_di_self_move_after_init ||
         (in.compiler_flags.opt_level == 0 && HasRegNoteKind(pn, RtlMachineMode::kRegEqual) &&
          !HasRegNoteKind(pn, RtlMachineMode::kRegRetval)))) {
      const int dst_occ = LookupOccId(pn.pattern.children[0], tbl.expr_to_occ);
      const int src_occ = LookupOccId(pn.pattern.children[1], tbl.expr_to_occ);
      if (dst_occ >= 0 && src_occ >= 0 && tbl.occs[dst_occ].sig == tbl.occs[src_occ].sig) {
        collector->uf->Union(src_occ, dst_occ);
        collector->AddPinEdge(src_occ, dst_occ);
      }
    }
    pop_libcall_if_retval();
    return;
  }

  if (top_note_ctx != nullptr) {
    top_note_ctx->pre_reach = *state;
  }
  const size_t num_subs = pn.pattern.children.size();
  if (seq_sub_note_ctxs != nullptr) {
    seq_sub_note_ctxs->resize(num_subs);
  }

  if (pn.pattern.children[0].op == RtlOp::kCallInsn) {
    const RtlExpr& call_pat = pn.pattern.children[0].children[0];
    std::vector<int> call_reads;
    std::vector<int> call_writes;
    const ReachState pre_call_reach = *state;
    StepCallTargetReadsInPattern(call_pat, in.gp64, in.fp64, state, tbl.expr_to_occ, collector,
                                 &call_reads);
    for (size_t s = 1; s < num_subs; ++s) {
      InsnNoteContext* sub_ctx =
          (seq_sub_note_ctxs != nullptr) ? &(*seq_sub_note_ctxs)[s] : nullptr;
      StepSinglePatternForward(pn.pattern.children[s].children[0], {},
                               /*kill_dead_hard_regs=*/false, {}, /*is_exit_tail_use=*/false,
                               /*has_libcall_note=*/false, *open_libcall_clobbers, in.gp64, in.fp64,
                               state, tbl.occs, tbl.expr_to_occ, collector, sub_ctx);
    }
    ApplyCallFusageAndCallClobbers(fusage, in.gp64, in.fp64, state, collector);
    StepCallReturnWritesInPattern(call_pat, in.gp64, in.fp64, state, tbl.occs, tbl.expr_to_occ,
                                  collector, &call_writes);
    if (seq_sub_note_ctxs != nullptr) {
      (*seq_sub_note_ctxs)[0].pre_reach = pre_call_reach;
      (*seq_sub_note_ctxs)[0].post_reach = *state;
      (*seq_sub_note_ctxs)[0].read_occs.assign(call_reads.begin(), call_reads.end());
      (*seq_sub_note_ctxs)[0].write_occs.assign(call_writes.begin(), call_writes.end());
    }
  } else {
    const bool is_annulled_target =
        num_subs == 2 && pn.pattern.children[0].op == RtlOp::kJumpInsn &&
        pn.pattern.children[0].flags.unchanging && pn.pattern.children[1].flags.in_struct &&
        i + 1 == in.parsed_blocks[b].size();
    InsnNoteContext* head_ctx = (seq_sub_note_ctxs != nullptr) ? &(*seq_sub_note_ctxs)[0] : nullptr;
    StepSinglePatternForward(pn.pattern.children[0].children[0], {},
                             /*kill_dead_hard_regs=*/false, {}, /*is_exit_tail_use=*/false,
                             /*has_libcall_note=*/false, *open_libcall_clobbers, in.gp64, in.fp64,
                             state, tbl.occs, tbl.expr_to_occ, collector, head_ctx);
    if (is_annulled_target && out_annulled_fallthrough_state != nullptr) {
      *out_annulled_fallthrough_state = *state;
      *out_has_annulled_split = true;
    }
    for (size_t s = 1; s < num_subs; ++s) {
      InsnNoteContext* sub_ctx =
          (seq_sub_note_ctxs != nullptr) ? &(*seq_sub_note_ctxs)[s] : nullptr;
      StepSinglePatternForward(pn.pattern.children[s].children[0], {},
                               /*kill_dead_hard_regs=*/false, {}, /*is_exit_tail_use=*/false,
                               /*has_libcall_note=*/false, *open_libcall_clobbers, in.gp64, in.fp64,
                               state, tbl.occs, tbl.expr_to_occ, collector, sub_ctx);
    }
  }
  if (top_note_ctx != nullptr) {
    top_note_ctx->post_reach = *state;
  }
  pop_libcall_if_retval();
}

struct AlterRegWebAnalysis {
  explicit AlterRegWebAnalysis(size_t num_occs)
      : uf(num_occs),
        pinned_occ(num_occs, false),
        pun_output_reload_int_anchor(num_occs, -1),
        pun_output_reload_ambiguous(num_occs, false) {}

  absl::flat_hash_set<int64_t> reload_spill_offsets;
  WebUnionFind uf;
  std::vector<bool> pinned_occ;
  std::vector<int> pun_output_reload_int_anchor;
  std::vector<bool> pun_output_reload_ambiguous;
  std::vector<std::vector<InsnNoteContext>> block_note_ctxs;
  std::vector<std::vector<std::vector<InsnNoteContext>>> block_seq_note_ctxs;
  InsnNoteContext epilogue_delay_note_ctx;
  bool has_epilogue_delay_ctx = false;
};

// Mirrors `combine.c:10831-10846` (`distribute_notes`): when `combine` folds
// away the intermediate definition of a pseudo in block `b` (`b > 0`) and
// walks backward to the block's `CODE_LABEL`, it inserts a leading
// `(use (reg:M hr))` carrying `(REG_DEAD (reg:M hr))`. When no prior real
// definition reaches that block-head `USE` (only entry tokens or empty reach),
// unify it with the first non-pinned same-signature `SET` destination later in
// block `b` so both reconstruct as the same pseudo rather than an orphan/pinned
// register.
void UnifyCombineBlockHeadDeadUseWebs(const ParsedAlterRegInput& in,
                                      const AlterRegOccurrenceTables& tbl,
                                      const std::vector<std::vector<InsnNoteContext>>& note_ctxs,
                                      WebCollector* collector, WebUnionFind* uf,
                                      std::vector<bool>* pinned_seed) {
  if (in.compiler_flags.opt_level <= 0) {
    return;
  }
  auto find_matching_set_occ = [&](const RtlExpr& pat, const RegWebSignature& target_sig) -> int {
    auto check_elem = [&](const RtlExpr& elem) -> int {
      if (elem.op != RtlOp::kSet || elem.children.size() != 2) {
        return -1;
      }
      const RtlExpr* dst = &elem.children[0];
      if (dst->op == RtlOp::kSubreg && dst->children.size() == 1) {
        dst = &dst->children[0];
      }
      const int occ = LookupOccId(*dst, tbl.expr_to_occ);
      if (occ >= 0 && !(*pinned_seed)[occ] && tbl.occs[occ].sig == target_sig) {
        return occ;
      }
      return -1;
    };
    if (pat.op == RtlOp::kParallel) {
      for (const RtlExpr& ch : pat.children) {
        if (const int occ = check_elem(ch); occ >= 0) {
          return occ;
        }
      }
      return -1;
    }
    return check_elem(pat);
  };

  for (size_t b = 1; b < in.parsed_blocks.size(); ++b) {
    const auto& blk_insns = in.parsed_blocks[b];
    for (size_t i = 0; i < blk_insns.size(); ++i) {
      const RtlExpr& pat = blk_insns[i].pattern;
      if (pat.op == RtlOp::kNote) {
        continue;
      }
      if (pat.op != RtlOp::kUse) {
        break;
      }
      if (pat.children.size() != 1 || !pat.children[0].IsHardReg() ||
          pat.children[0].IsArgPointerReg() || pat.children[0].flags.integrated) {
        continue;
      }
      const RtlExpr& inner = pat.children[0];
      const int hr = inner.RegNo();
      bool has_dead_note = false;
      for (const RtlRegNote& note : blk_insns[i].reg_notes) {
        if (note.kind == RtlMachineMode::kRegDead && note.datum.IsHardReg() &&
            !note.datum.IsArgPointerReg() && note.datum.RegNo() == hr &&
            note.datum.mode == inner.mode) {
          has_dead_note = true;
          break;
        }
      }
      if (!has_dead_note) {
        continue;
      }
      const int use_occ = LookupOccId(inner, tbl.expr_to_occ);
      if (use_occ < 0) {
        continue;
      }
      const int span = std::max(1, MipsHardRegNregs(hr, inner.mode, in.gp64, in.fp64));
      const ReachState& pre_reach = note_ctxs[b][i].pre_reach;
      bool has_real_reaching_def = false;
      for (int w = hr; w < std::min(kFirstPseudoRegister, hr + span); ++w) {
        for (int tok : pre_reach.defs[w]) {
          if (tok >= 0 || (!IsIncomingArgumentHardReg(w) && tok == kPinnedAbiToken)) {
            has_real_reaching_def = true;
            break;
          }
        }
        if (has_real_reaching_def) {
          break;
        }
      }
      if (has_real_reaching_def) {
        continue;
      }
      int later_def_occ = -1;
      for (size_t j = i + 1; j < blk_insns.size(); ++j) {
        later_def_occ = find_matching_set_occ(blk_insns[j].pattern, tbl.occs[use_occ].sig);
        if (later_def_occ >= 0) {
          break;
        }
      }
      if (later_def_occ >= 0) {
        (*pinned_seed)[use_occ] = false;
        collector->AddPinEdge(use_occ, later_def_occ);
        uf->Union(use_occ, later_def_occ);
      }
    }
  }
}

struct O0BackEdgeWordEvent {
  int suid = -1;
  int occ_id = -1;
  bool is_write = false;
  bool is_clobber = false;
  bool reads_sig = false;
};

// Mirrors GCC 2.7.2 `stupid.c:287-306, 353-396` (`stupid_reg_compare` /
// `stupid_find_reg`): unoptimized allocation allocates longest-span pseudos
// first and scans hard registers in ascending order `0..FIRST_PSEUDO_REGISTER-1`
// (MIPS defines no `REG_ALLOC_ORDER`). Uniting `u_occ_id` and `d_occ_id` into
// a single pseudo of linear SUID span `[union_born, union_dead)` can only be
// assigned to `hr` if every legal lower same-class hard register `r < hr`
// (`HARD_REGNO_MODE_OK(r, mode)`) is blocked on at least one word inside
// `[union_born, union_dead)` by a call clobber, a pinned/non-pseudo hard-reg
// live range, or an overlapping pseudo web of length `>= union_dead - union_born`.
bool CanStupidFindRegAssignO0BackEdgeUnionToHardReg(
    const ParsedAlterRegInput& in, const AlterRegOccurrenceTables& tbl,
    const std::array<std::vector<O0BackEdgeWordEvent>, kFirstPseudoRegister>& word_events,
    const std::vector<int>& call_suids, const std::vector<bool>& pinned_seed, WebUnionFind* uf,
    int u_occ_id, int d_occ_id) {
  const RegOccurrence& u_occ = tbl.occs[u_occ_id];
  const int hr = u_occ.sig.hard_regno;
  const bool is_gpr = (hr >= 2 && hr <= 25);
  const bool is_fpr = (hr >= 32 && hr <= 63);
  if (!is_gpr && !is_fpr) {
    return true;
  }
  const int root_u = uf->Find(u_occ_id);
  const int root_d = uf->Find(d_occ_id);
  if (root_u == root_d) {
    return true;
  }

  struct WebInterval {
    int born = std::numeric_limits<int>::max();
    int dead = -1;
    RegWebSignature sig;
    int word_span = 1;
    bool has_non_clobber = false;
  };
  absl::btree_map<int, WebInterval> spans_by_root;
  for (size_t i = 0; i < tbl.occs.size(); ++i) {
    const RegOccurrence& occ = tbl.occs[i];
    if (pinned_seed[i] || occ.linear_suid < 0 || occ.is_clobber_only) {
      continue;
    }
    const int root = uf->Find(static_cast<int>(i));
    WebInterval& ws = spans_by_root[root];
    if (ws.dead < 0) {
      ws.sig = occ.sig;
      ws.word_span = std::max(1, occ.word_span);
    }
    const int s = occ.linear_suid;
    ws.born = std::min(ws.born, occ.is_clobber_dest ? s - 1 : s);
    ws.dead = std::max(ws.dead, occ.is_clobber_dest ? s + 1 : (occ.set_count > 0 ? s + 2 : s));
    ws.has_non_clobber |= !occ.is_clobber_dest;
  }
  const auto it_u = spans_by_root.find(root_u);
  const auto it_d = spans_by_root.find(root_d);
  if (it_u == spans_by_root.end() || it_d == spans_by_root.end()) {
    return true;
  }
  const int union_born = std::min(it_u->second.born, it_d->second.born);
  const int union_dead = std::max(it_u->second.dead, it_d->second.dead);
  const int union_len = union_dead - union_born;
  if (union_len <= 0) {
    return true;
  }

  // Merge overlapping same-signature unpinned intervals to match
  // `UnifyO0OverlappingLinearSuidWebs` (`stupid.c:353-395`), then index by word.
  absl::btree_map<RegWebSignature, std::vector<std::tuple<int, int, int>>> by_sig;
  for (const auto& [root, ws] : spans_by_root) {
    if (root == root_u || root == root_d || !ws.has_non_clobber || ws.born >= ws.dead) {
      continue;
    }
    by_sig[ws.sig].emplace_back(ws.born, ws.dead, ws.word_span);
  }
  std::array<std::vector<std::pair<int, int>>, kFirstPseudoRegister> web_intervals_by_word{};
  for (auto& [sig, intervals] : by_sig) {
    const int sig_hard_regno = sig.hard_regno;
    std::sort(intervals.begin(), intervals.end());
    int cur_born = std::get<0>(intervals[0]);
    int cur_dead = std::get<1>(intervals[0]);
    int cur_span = std::get<2>(intervals[0]);
    auto emit_merged = [&](int b_suid, int d_suid, int span) {
      const int base_w = std::max(0, sig_hard_regno);
      const int end_w = std::min(kFirstPseudoRegister, base_w + std::max(1, span));
      for (int w = base_w; w < end_w; ++w) {
        web_intervals_by_word[w].emplace_back(b_suid, d_suid);
      }
    };
    for (size_t k = 1; k < intervals.size(); ++k) {
      const auto [nb, nd, ns] = intervals[k];
      if (nb < cur_dead) {
        cur_dead = std::max(cur_dead, nd);
        cur_span = std::max(cur_span, ns);
      } else {
        emit_merged(cur_born, cur_dead, cur_span);
        cur_born = nb;
        cur_dead = nd;
        cur_span = ns;
      }
    }
    emit_merged(cur_born, cur_dead, cur_span);
  }

  const MipsTargetConfig mips_cfg = ExtractMipsTargetConfig(in.compiler_flags);
  const HardRegSet call_used_regs = CallUsedRegSet(mips_cfg);
  const auto cit_call = std::lower_bound(call_suids.begin(), call_suids.end(), union_born);
  const bool crosses_call = (cit_call != call_suids.end() && *cit_call < union_dead);

  auto word_is_blocked = [&](int w) -> bool {
    if (crosses_call && call_used_regs.TestBit(w)) {
      return true;
    }
    for (const auto& [wb, wd] : web_intervals_by_word[w]) {
      if (wb < union_dead && union_born < wd && (wd - wb) >= union_len) {
        return true;
      }
    }
    const auto& evs = word_events[w];
    const auto is_pinned_ev = [&](const O0BackEdgeWordEvent& ev) {
      return ev.occ_id < 0 || pinned_seed[ev.occ_id] || tbl.occs[ev.occ_id].is_clobber_only;
    };
    const auto next_call_after_dead =
        call_used_regs.TestBit(w)
            ? std::lower_bound(call_suids.begin(), call_suids.end(), union_dead)
            : call_suids.end();
    const int kill_call_suid = (next_call_after_dead != call_suids.end())
                                   ? *next_call_after_dead
                                   : std::numeric_limits<int>::max();
    auto it = std::lower_bound(evs.begin(), evs.end(), union_born,
                               [](const O0BackEdgeWordEvent& e, int s) { return e.suid < s; });
    while (it != evs.end()) {
      const int s = it->suid;
      bool has_pinned_write = false;
      bool has_pinned_clobber = false;
      bool has_pinned_read = false;
      while (it != evs.end() && it->suid == s) {
        if (is_pinned_ev(*it)) {
          if (it->is_clobber) {
            has_pinned_clobber = true;
          } else if (it->is_write) {
            has_pinned_write = true;
          } else {
            has_pinned_read = true;
          }
        }
        ++it;
      }
      if (!has_pinned_write && !has_pinned_clobber && !has_pinned_read) {
        continue;
      }
      if (s < union_dead) {
        if (has_pinned_write || has_pinned_clobber || (has_pinned_read && s > union_born)) {
          return true;
        }
        continue;
      }
      if (s == union_dead && (has_pinned_clobber || has_pinned_read)) {
        return true;
      }
      if (s > kill_call_suid) {
        return false;
      }
      if (has_pinned_read) {
        return true;
      }
      if (has_pinned_write || has_pinned_clobber) {
        return false;
      }
    }
    return false;
  };

  const RegModeInfo mode_info{u_occ.sig.mode, ""};
  const int class_start = is_gpr ? 2 : 32;
  for (int r = class_start; r < hr; ++r) {
    if (!IsAllocatableHardReg(r, /*fp_is_fixed=*/true) ||
        !HardRegnoModeOk(r, mode_info, mips_cfg)) {
      continue;
    }
    const int size1 = std::max(1, HardRegnoNregs(r, mode_info, mips_cfg));
    bool all_words_allocatable = true;
    for (int k = 0; k < size1; ++k) {
      if (!IsAllocatableHardReg(r + k, /*fp_is_fixed=*/true) || ((r + k) < 32) != is_gpr) {
        all_words_allocatable = false;
        break;
      }
    }
    if (!all_words_allocatable) {
      continue;
    }
    bool blocked = false;
    for (int k = 0; k < size1; ++k) {
      if (word_is_blocked(r + k)) {
        blocked = true;
        break;
      }
    }
    if (!blocked) {
      return false;
    }
  }
  return true;
}

// Mirrors GCC 2.7.2 `stupid.c:142-239, 287-306, 353-396` (`stupid_life_analysis` /
// `stupid_find_reg`): because unoptimized allocation assigns every pseudo a
// single linear SUID half-open interval `[reg_where_born, reg_where_dead)`, a
// CFG back-edge reaching def `def_tok` (`def_suid > use_suid`) cannot belong
// to the same pseudo as `occ_id` if a call clobber, incompatible/clobber/pinned
// hard-reg occurrence, intervening disconnected fresh overwrite, or unblocked
// lower allocatable hard register sits inside `[use_suid, def_suid)`.
void ResolvePendingO0BackEdgeUses(const ParsedAlterRegInput& in,
                                  const AlterRegOccurrenceTables& tbl,
                                  const std::vector<std::vector<InsnNoteContext>>& note_ctxs,
                                  absl::Span<const PendingO0BackEdgeUse> pending,
                                  WebCollector* collector, WebUnionFind* uf,
                                  std::vector<bool>* pinned_seed) {
  if (pending.empty()) return;
  auto insn_reads_sig = [&](int b, int i, const RegWebSignature& sig) {
    return b >= 0 && i >= 0 &&
           std::any_of(note_ctxs[b][i].read_occs.begin(), note_ctxs[b][i].read_occs.end(),
                       [&](int ro) { return ro >= 0 && tbl.occs[ro].sig == sig; });
  };
  std::vector<int> call_suids;
  std::array<std::vector<O0BackEdgeWordEvent>, kFirstPseudoRegister> word_events{};
  for (size_t b = 0; b < in.parsed_blocks.size(); ++b) {
    for (size_t i = 0; i < in.parsed_blocks[b].size(); ++i) {
      const RtlPatternAndNotes& pn = in.parsed_blocks[b][i];
      if (pn.pattern.op == RtlOp::kNote || pn.pattern.op == RtlOp::kAddrVec ||
          pn.pattern.op == RtlOp::kAddrDiffVec) {
        continue;
      }
      const int suid = tbl.insn_suids[b][i];
      if (ContainsCallOp(pn.pattern)) call_suids.push_back(suid);
      auto walk = [&](const auto& self, const RtlExpr& e, bool dst, bool clob) -> void {
        if (e.op == RtlOp::kReg) {
          if (!e.IsHardReg() || e.IsArgPointerReg() || e.RegNo() < 0 ||
              e.RegNo() >= kFirstPseudoRegister) {
            return;
          }
          const int r = e.RegNo(), occ_id = LookupOccId(e, tbl.expr_to_occ);
          const int span = std::max(1, MipsHardRegNregs(r, e.mode, in.gp64, in.fp64));
          const bool ec = clob || (occ_id >= 0 && tbl.occs[occ_id].is_clobber_dest);
          const bool ew = (dst && !clob) || (occ_id >= 0 && tbl.occs[occ_id].set_count > 0 && !ec);
          const bool rs = occ_id >= 0 && insn_reads_sig(static_cast<int>(b), static_cast<int>(i),
                                                        tbl.occs[occ_id].sig);
          for (int w = r; w < std::min(kFirstPseudoRegister, r + span); ++w) {
            word_events[w].push_back({suid, occ_id, ew, ec, rs});
          }
          return;
        }
        if (e.op == RtlOp::kSet && e.children.size() == 2) {
          self(self, e.children[0], true, false);
          self(self, e.children[1], false, false);
        } else if (e.op == RtlOp::kClobber && !e.children.empty()) {
          self(self, e.children[0], true, true);
        } else if (e.op == RtlOp::kMem) {
          for (const RtlExpr& ch : e.children) self(self, ch, false, false);
        } else {
          const bool pass_dst = dst && (e.op == RtlOp::kSubreg || e.op == RtlOp::kStrictLowPart ||
                                        e.op == RtlOp::kZeroExtract || e.op == RtlOp::kSignExtract);
          for (size_t k = 0; k < e.children.size(); ++k) {
            self(self, e.children[k], pass_dst && k == 0, clob);
          }
        }
      };
      walk(walk, pn.pattern, false, false);
      for (const RtlExpr& fu : EffectiveCallFusageForAlterReg(in, b, i, pn)) {
        walk(walk, fu, false, false);
      }
    }
  }
  // Process pending back-edge uses in ascending hard-register order matching
  // `stupid_find_reg`'s ascending scan (`stupid.c:364-396`) so lower-register
  // back-edge unions are reflected in `uf` before validating higher registers.
  std::vector<size_t> pending_order(pending.size());
  for (size_t idx = 0; idx < pending.size(); ++idx) {
    pending_order[idx] = idx;
  }
  std::stable_sort(pending_order.begin(), pending_order.end(), [&](size_t a, size_t b) {
    return tbl.occs[pending[a].occ_id].sig.hard_regno < tbl.occs[pending[b].occ_id].sig.hard_regno;
  });
  for (size_t pidx : pending_order) {
    const PendingO0BackEdgeUse& p = pending[pidx];
    const RegOccurrence& u_occ = tbl.occs[p.occ_id];
    const RegOccurrence& d_occ = tbl.occs[p.def_tok];
    if (d_occ.sig != u_occ.sig && p.has_fwd_same_sig) continue;
    const int hr = u_occ.sig.hard_regno, u_s = u_occ.linear_suid, d_s = d_occ.linear_suid;
    const int end_w = std::min(kFirstPseudoRegister, hr + std::max(1, u_occ.word_span));
    const bool tok_reads_sig = insn_reads_sig(d_occ.block_idx, d_occ.insn_idx, u_occ.sig);
    const WordReachList* u_pre =
        (u_occ.block_idx >= 0 && u_occ.insn_idx >= 0)
            ? &note_ctxs[u_occ.block_idx][u_occ.insn_idx].pre_reach.defs[p.word]
            : nullptr;
    const WordReachList* d_pre =
        (d_occ.block_idx >= 0 && d_occ.insn_idx >= 0)
            ? &note_ctxs[d_occ.block_idx][d_occ.insn_idx].pre_reach.defs[p.word]
            : nullptr;
    bool feasible = true;
    for (int hw = std::max(0, hr); hw < end_w && feasible; ++hw) {
      if (IsCallUsedHardReg(hw)) {
        // Mirrors `stupid.c:224-228, 353-354, 470-483`: a def at `d_s` sets
        // `reg_where_dead >= d_s + 2`, so any `CALL_INSN` in `[u_s, d_s]`
        // (including `c_suid == d_s`) marks `call_used_reg_set` live inside
        // `[born_insn, dead_insn)`.
        auto cit = std::lower_bound(call_suids.begin(), call_suids.end(), u_s);
        if (cit != call_suids.end() && *cit <= d_s) {
          feasible = false;
          break;
        }
      }
      const auto& evs = word_events[hw];
      auto it = std::lower_bound(evs.begin(), evs.end(), u_s,
                                 [](const O0BackEdgeWordEvent& e, int s) { return e.suid < s; });
      for (; it != evs.end() && it->suid < d_s; ++it) {
        if (it->occ_id == p.occ_id || it->occ_id == p.def_tok) continue;
        const bool bad_occ = it->occ_id < 0 || tbl.occs[it->occ_id].sig != u_occ.sig ||
                             it->is_clobber || tbl.occs[it->occ_id].is_clobber_only;
        if (it->suid == u_s) {
          if ((it->is_write || it->is_clobber) && bad_occ) {
            feasible = false;
            break;
          }
          continue;
        }
        if (bad_occ || (*pinned_seed)[it->occ_id]) {
          feasible = false;
          break;
        }
        if (p.has_fwd_same_sig && it->is_write && !it->reads_sig &&
            !(u_pre && std::binary_search(u_pre->begin(), u_pre->end(), it->occ_id)) &&
            !(tok_reads_sig && d_pre &&
              std::binary_search(d_pre->begin(), d_pre->end(), it->occ_id))) {
          feasible = false;
          break;
        }
      }
    }
    if (feasible && p.has_fwd_same_sig && d_occ.sig == u_occ.sig &&
        !CanStupidFindRegAssignO0BackEdgeUnionToHardReg(in, tbl, word_events, call_suids,
                                                        *pinned_seed, uf, p.occ_id, p.def_tok)) {
      feasible = false;
    }
    if (!feasible) {
      if (!(p.has_fwd_same_sig || (d_occ.sig == u_occ.sig && p.has_uninit_entry))) {
        collector->AddPinEdge(p.def_tok, p.occ_id);
        (*pinned_seed)[p.def_tok] = (*pinned_seed)[p.occ_id] = true;
      }
      continue;
    }
    collector->AddPinEdge(p.def_tok, p.occ_id);
    if (d_occ.sig == u_occ.sig) {
      uf->Union(p.def_tok, p.occ_id);
    } else {
      (*pinned_seed)[p.def_tok] = (*pinned_seed)[p.occ_id] = true;
    }
  }
}

// Mirrors `stupid.c:353-395, 462-540` (`stupid_find_reg`): unify unpinned
// same-signature webs with overlapping linear SUID `[born, dead)` intervals.
void UnifyO0OverlappingLinearSuidWebs(const std::vector<RegOccurrence>& occs,
                                      const std::vector<bool>& pinned_occ, WebUnionFind* uf) {
  struct WebSpan {
    int root = -1, born = std::numeric_limits<int>::max(), dead = -1;
    RegWebSignature sig;
    bool has_non_clobber = false;
  };
  absl::btree_map<int, WebSpan> spans_by_root;
  for (size_t i = 0; i < occs.size(); ++i) {
    if (pinned_occ[i] || occs[i].linear_suid < 0 || occs[i].is_clobber_only) continue;
    const int root = uf->Find(static_cast<int>(i));
    WebSpan& ws = spans_by_root[root];
    if (ws.root < 0) {
      ws.root = root;
      ws.sig = occs[i].sig;
    }
    const int s = occs[i].linear_suid;
    ws.born = std::min(ws.born, occs[i].is_clobber_dest ? s - 1 : s);
    ws.dead =
        std::max(ws.dead, occs[i].is_clobber_dest ? s + 1 : (occs[i].set_count > 0 ? s + 2 : s));
    ws.has_non_clobber |= !occs[i].is_clobber_dest;
  }
  absl::btree_map<RegWebSignature, std::vector<WebSpan>> by_sig;
  for (const auto& [root, ws] : spans_by_root) {
    if (ws.has_non_clobber && ws.born <= ws.dead) by_sig[ws.sig].push_back(ws);
  }
  for (auto& [sig, webs] : by_sig) {
    if (webs.size() < 2) continue;
    std::sort(webs.begin(), webs.end(), [](const WebSpan& a, const WebSpan& b) {
      return std::tie(a.born, a.dead, a.root) < std::tie(b.born, b.dead, b.root);
    });
    int active_root = -1, active_dead = -1;
    for (const WebSpan& w : webs) {
      if (active_root >= 0 && w.born < active_dead) {
        uf->Union(active_root, w.root);
        active_dead = std::max(active_dead, w.dead);
      } else {
        active_root = w.root;
        active_dead = w.dead;
      }
    }
  }
}

// Passes 2 & 3: Converges reaching definitions across `rpo_blocks`, collects
// def-use webs and per-instruction note contexts, and propagates ABI pin seeds.
AlterRegWebAnalysis RunReachingDefsAndCollectWebs(const RtlControlFlowGraph& allocated_cfg,
                                                  const ParsedAlterRegInput& in,
                                                  const AlterRegOccurrenceTables& tbl) {
  const size_t num_blocks = allocated_cfg.rpo_blocks.size();
  AlterRegWebAnalysis res(tbl.occs.size());

  // Pass 2: Forward reaching-definitions fixed-point dataflow across `rpo_blocks`.
  std::vector<ReachState> reach_in(num_blocks);
  for (int w = 0; w < kFirstPseudoRegister; ++w) {
    if (IsIncomingArgumentHardReg(w) || (!in.fp_is_fixed && w == kFramePointerRegno)) {
      reach_in[0].defs[w].push_back(kPinnedAbiToken);
    } else if (IsAllocatableHardReg(w, in.fp_is_fixed)) {
      reach_in[0].defs[w].push_back(kUninitEntryToken);
    }
  }

  bool changed = true;
  while (changed) {
    changed = false;
    for (size_t b = 0; b < num_blocks; ++b) {
      ReachState cur = reach_in[b];
      ReachState cs_saved{};
      std::vector<int> open_libcall_clobbers;
      ReachState ft_state{};
      bool has_annulled_split = false;
      for (size_t i = 0; i < in.parsed_blocks[b].size(); ++i) {
        StepInsnOrSequenceForAlterReg(in, tbl, b, i, &cur, &cs_saved, &open_libcall_clobbers,
                                      /*collector=*/nullptr, /*top_note_ctx=*/nullptr,
                                      /*seq_sub_note_ctxs=*/nullptr, &ft_state,
                                      &has_annulled_split);
      }
      const RtlBasicBlock& blk = allocated_cfg.rpo_blocks[b];
      for (size_t succ : blk.successors) {
        const ReachState& edge_state = (has_annulled_split && succ == b + 1) ? ft_state : cur;
        if (MergeReachState(edge_state, &reach_in[succ])) {
          changed = true;
        }
      }
      for (size_t target : blk.addr_vec_targets) {
        if (MergeReachState(cur, &reach_in[target])) {
          changed = true;
        }
      }
    }
  }

  // Pass 3: Single converged forward sweep collecting def-use web unifications,
  // ABI pin seeds, and per-instruction pre/post reaching states for `REG_NOTES`.
  const int spill_base_regno =
      allocated_cfg.sideband.frame_pointer_needed ? kFramePointerRegno : kStackPointerRegno;
  if (in.compiler_flags.opt_level > 0) {
    res.reload_spill_offsets =
        CollectReloadSpillSlotOffsets(in.parsed_blocks, tbl.cs_save_span, tbl.cs_restore_span,
                                      spill_base_regno, allocated_cfg.sideband.frame_size_bytes,
                                      allocated_cfg.sideband.outgoing_args_size, in.gp64);
  }
  std::vector<bool> pinned_seed(tbl.occs.size(), false);
  std::vector<bool> stored_to_spill_slot(tbl.occs.size(), false);
  std::vector<bool> pun_output_reload_def(tbl.occs.size(), false);
  if (in.compiler_flags.opt_level > 0) {
    for (size_t b = 0; b < num_blocks; ++b) {
      for (size_t i = 0; i < in.parsed_blocks[b].size(); ++i) {
        if (IsProvenFpAluMfc1OutputReload(in.parsed_blocks[b], i, in.gp64, in.fp_is_fixed)) {
          const int dst_occ =
              LookupOccId(in.parsed_blocks[b][i].pattern.SetDest(), tbl.expr_to_occ);
          if (dst_occ >= 0) {
            pun_output_reload_def[dst_occ] = true;
          }
        }
      }
    }
  }
  std::vector<absl::InlinedVector<int, 4>> pin_adj(tbl.occs.size());
  absl::flat_hash_map<RegWebSignature, int> uninit_anchors;
  absl::flat_hash_map<RegWebSignature, int> latest_set_occ_by_sig;
  absl::btree_map<RegWebSignature, int> o0_scope_start_occ_by_sig;
  std::vector<PendingO0BackEdgeUse> pending_o0_back_edge_uses;
  bool has_liveness_notes = false;
  for (size_t b = 0; b < num_blocks && !has_liveness_notes; ++b) {
    for (const auto& pi : in.parsed_blocks[b]) {
      for (const RtlRegNote& note : pi.reg_notes) {
        if (note.kind == RtlMachineMode::kRegDead || note.kind == RtlMachineMode::kRegUnused) {
          has_liveness_notes = true;
          break;
        }
      }
      if (has_liveness_notes) break;
    }
  }
  WebCollector collector{
      .occs = &tbl.occs,
      .expr_to_occ = &tbl.expr_to_occ,
      .uf = &res.uf,
      .pinned_seed = &pinned_seed,
      .pin_adj = &pin_adj,
      .uninit_anchors = &uninit_anchors,
      .latest_set_occ_by_sig =
          (in.compiler_flags.opt_level == 0) ? &latest_set_occ_by_sig : nullptr,
      .o0_scope_start_occ_by_sig =
          (in.compiler_flags.opt_level == 0) ? &o0_scope_start_occ_by_sig : nullptr,
      .stored_to_spill_slot = (in.compiler_flags.opt_level > 0) ? &stored_to_spill_slot : nullptr,
      .pun_output_reload_def = (in.compiler_flags.opt_level > 0) ? &pun_output_reload_def : nullptr,
      .pun_output_reload_int_anchor =
          (in.compiler_flags.opt_level > 0) ? &res.pun_output_reload_int_anchor : nullptr,
      .pun_output_reload_ambiguous =
          (in.compiler_flags.opt_level > 0) ? &res.pun_output_reload_ambiguous : nullptr,
      .reload_spill_offsets =
          (in.compiler_flags.opt_level > 0) ? &res.reload_spill_offsets : nullptr,
      .pending_o0_back_edge_uses =
          (in.compiler_flags.opt_level == 0) ? &pending_o0_back_edge_uses : nullptr,
      .spill_base_regno = spill_base_regno,
      .is_optimized = (in.compiler_flags.opt_level > 0),
      .has_liveness_notes = has_liveness_notes,
      .gp64 = in.gp64,
  };

  res.block_note_ctxs.resize(num_blocks);
  res.block_seq_note_ctxs.resize(num_blocks);
  for (size_t b = 0; b < num_blocks; ++b) {
    ReachState cur = reach_in[b];
    ReachState cs_saved{};
    std::vector<int> open_libcall_clobbers;
    const size_t n = in.parsed_blocks[b].size();
    res.block_note_ctxs[b].resize(n);
    res.block_seq_note_ctxs[b].resize(n);
    ReachState unused_ft{};
    bool unused_split = false;
    for (size_t i = 0; i < n; ++i) {
      StepInsnOrSequenceForAlterReg(in, tbl, b, i, &cur, &cs_saved, &open_libcall_clobbers,
                                    &collector, &res.block_note_ctxs[b][i],
                                    &res.block_seq_note_ctxs[b][i], &unused_ft, &unused_split);
    }
    const RtlBasicBlock& blk = allocated_cfg.rpo_blocks[b];
    if (in.epilogue_delay_parsed.has_value() && blk.successors.empty() &&
        blk.addr_vec_targets.empty()) {
      ReachState ep_state = cur;
      InsnNoteContext ep_ctx;
      StepSinglePatternForward(in.epilogue_delay_parsed->pattern,
                               in.epilogue_delay_parsed->reg_notes,
                               /*kill_dead_hard_regs=*/false, {}, /*is_exit_tail_use=*/false,
                               /*has_libcall_note=*/false, {}, in.gp64, in.fp64, &ep_state,
                               tbl.occs, tbl.expr_to_occ, &collector, &ep_ctx);
      if (!res.has_epilogue_delay_ctx) {
        res.epilogue_delay_note_ctx = std::move(ep_ctx);
        res.has_epilogue_delay_ctx = true;
      } else {
        MergeReachState(ep_ctx.pre_reach, &res.epilogue_delay_note_ctx.pre_reach);
        MergeReachState(ep_ctx.post_reach, &res.epilogue_delay_note_ctx.post_reach);
      }
    }
  }

  if (in.compiler_flags.opt_level == 0) {
    ResolvePendingO0BackEdgeUses(in, tbl, res.block_note_ctxs, pending_o0_back_edge_uses,
                                 &collector, &res.uf, &pinned_seed);
  }

  UnifyCombineBlockHeadDeadUseWebs(in, tbl, res.block_note_ctxs, &collector, &res.uf, &pinned_seed);

  // Propagate `pinned_occ` across all overlapping `(def, use)` pairs and
  // union-find equivalence classes so connected ABI webs stay hardware regs.
  absl::flat_hash_map<int, std::vector<int>> members_by_root;
  members_by_root.reserve(tbl.occs.size());
  for (size_t i = 0; i < tbl.occs.size(); ++i) {
    members_by_root[res.uf.Find(static_cast<int>(i))].push_back(static_cast<int>(i));
  }

  // At `-O0` (`obey_regdecls`), `expand_decl` (`stmt.c:3499`) always emits a
  // leading `(use (reg/v:M p))` before any `SET` of a normal `register`
  // `VAR_DECL`, whereas explicit `register ... asm("$reg")` `VAR_DECL`s bypass
  // `expand_decl` (`make_decl_rtl`) while still receiving `expand_end_bindings`
  // (`stmt.c:3271`) trailing `(use (reg/v:M hr))`. Pin any `reg/v` web whose
  // first occurrence is a `SET` and that later has a top-level `(use ...)`.
  if (in.compiler_flags.opt_level == 0) {
    for (const auto& [root, members] : members_by_root) {
      if (members.empty() || !tbl.occs[members[0]].sig.volatil) {
        continue;
      }
      if (tbl.occs[members[0]].set_count > 0 && !tbl.occs[members[0]].is_top_level_use) {
        const bool has_later_scope_use =
            std::any_of(members.begin() + 1, members.end(),
                        [&](int m) { return tbl.occs[m].is_top_level_use; });
        if (has_later_scope_use) {
          pinned_seed[members[0]] = true;
        }
      }
    }
  } else {
    PinNonMemMoveCost6GprFloatWebs(in.compiler_flags, in.parsed_blocks, tbl.occs, tbl.expr_to_occ,
                                   members_by_root, &res.uf, &pinned_seed);
  }

  res.pinned_occ = pinned_seed;
  std::vector<bool> visited_root(tbl.occs.size(), false);
  std::vector<int> bfs_queue;
  for (size_t i = 0; i < tbl.occs.size(); ++i) {
    if (res.pinned_occ[i]) {
      bfs_queue.push_back(static_cast<int>(i));
    }
  }
  for (size_t head = 0; head < bfs_queue.size(); ++head) {
    const int cur_occ = bfs_queue[head];
    const int root = res.uf.Find(cur_occ);
    if (!visited_root[root]) {
      visited_root[root] = true;
      for (int member : members_by_root[root]) {
        if (!res.pinned_occ[member]) {
          res.pinned_occ[member] = true;
          bfs_queue.push_back(member);
        }
      }
    }
    for (int neighbor : pin_adj[cur_occ]) {
      if (!res.pinned_occ[neighbor]) {
        res.pinned_occ[neighbor] = true;
        bfs_queue.push_back(neighbor);
      }
    }
  }
  if (in.compiler_flags.opt_level == 0) {
    UnifyO0OverlappingLinearSuidWebs(tbl.occs, res.pinned_occ, &res.uf);
  }
  return res;
}

// Reconciles `REG_NO_CONFLICT` note datums across `emit_no_conflict_block`
// `(subreg:SI (reg:DI target_p) 0|1)` siblings (`optabs.c:2485-2526`):
// `sched1` may hoist `(subreg target_p 0) = 0` before `src_p`'s definition or
// sink it past `src_p`'s death and hard-reg reuse, where local reaching defs
// lack `src_p` while the `(subreg target_p 1) = src_p` sibling names the exact
// `op0` pseudo. Per `reload1.c:2309-2326` (`alter_reg`), only rewrite a
// `REG_NO_CONFLICT` datum when it resolves under `reg_renumber` to the exact
// same hard register (and RTX flags / raw mode) as `src_p`, preserving unowned
// pre-existing unallocated pseudos (`reg_renumber[p] < 0`) and distinct hard
// registers untouched.
void ReconcileNoConflictBlockNotes(const absl::flat_hash_map<int, int>& reg_renumber,
                                   std::vector<RtlPatternAndNotes>* parsed_blk,
                                   RtlBasicBlock* blk) {
  auto resolve_post_alter_hard_reg = [&](const RtlExpr& reg) -> int {
    if (!reg.IsReg() || reg.IsArgPointerReg()) {
      return -1;
    }
    if (reg.IsHardReg()) {
      return reg.RegNo();
    }
    const auto it = reg_renumber.find(reg.RegNo());
    return (it != reg_renumber.end() && it->second >= 0) ? it->second : -1;
  };
  absl::btree_map<int, std::optional<RtlExpr>> nc_src_by_target;
  for (size_t i = 0; i < blk->instructions.size() && i < parsed_blk->size(); ++i) {
    const RtlPatternAndNotes& pn = (*parsed_blk)[i];
    if (!pn.pattern.IsSet() || pn.pattern.SetDest().op != RtlOp::kSubreg ||
        pn.pattern.SetDest().mode != RtlMachineMode::kSi || pn.pattern.SetDest().int_val != 1 ||
        pn.pattern.SetDest().children.size() != 1 ||
        !pn.pattern.SetDest().children[0].IsPseudoReg() ||
        pn.pattern.SetDest().children[0].mode != RtlMachineMode::kDi ||
        !pn.pattern.SetSrc().IsPseudoReg() || pn.pattern.SetSrc().mode != RtlMachineMode::kSi) {
      continue;
    }
    const int src_hr = resolve_post_alter_hard_reg(pn.pattern.SetSrc());
    if (src_hr < 0) {
      continue;
    }
    const size_t nc_count = static_cast<size_t>(std::count_if(
        pn.reg_notes.begin(), pn.reg_notes.end(),
        [](const RtlRegNote& note) { return note.kind == RtlMachineMode::kRegNoConflict; }));
    if (nc_count != 1) continue;
    const bool nc_matches_src_hr =
        std::any_of(pn.reg_notes.begin(), pn.reg_notes.end(), [&](const RtlRegNote& note) {
          return note.kind == RtlMachineMode::kRegNoConflict && note.datum.IsReg() &&
                 note.datum.mode == RtlMachineMode::kSi &&
                 resolve_post_alter_hard_reg(note.datum) == src_hr &&
                 note.datum.flags == pn.pattern.SetSrc().flags &&
                 note.datum.raw_mode == pn.pattern.SetSrc().raw_mode;
        });
    if (!nc_matches_src_hr) {
      continue;
    }
    const int target_p = pn.pattern.SetDest().children[0].RegNo();
    const RtlExpr& src_expr = pn.pattern.SetSrc();
    auto [it, inserted] = nc_src_by_target.emplace(target_p, src_expr);
    if (!inserted && it->second.has_value() && it->second->RegNo() != src_expr.RegNo()) {
      it->second.reset();
    }
  }
  if (nc_src_by_target.empty()) {
    return;
  }
  for (size_t i = 0; i < blk->instructions.size() && i < parsed_blk->size(); ++i) {
    RtlPatternAndNotes& pn = (*parsed_blk)[i];
    if (!pn.pattern.IsSet() || pn.pattern.SetDest().op != RtlOp::kSubreg ||
        pn.pattern.SetDest().mode != RtlMachineMode::kSi ||
        pn.pattern.SetDest().children.size() != 1 ||
        !pn.pattern.SetDest().children[0].IsPseudoReg() ||
        pn.pattern.SetDest().children[0].mode != RtlMachineMode::kDi) {
      continue;
    }
    const int target_p = pn.pattern.SetDest().children[0].RegNo();
    const auto it = nc_src_by_target.find(target_p);
    if (it == nc_src_by_target.end() || !it->second.has_value()) {
      continue;
    }
    const int src_hr = resolve_post_alter_hard_reg(*it->second);
    if (src_hr < 0) {
      continue;
    }
    // Guard against 2-operand `emit_no_conflict_block` insns carrying multiple
    // distinct `REG_NO_CONFLICT` datums (`optabs.c:2513-2524`): only reconcile
    // single-note `REG_NO_CONFLICT` siblings (e.g. unary extend blocks).
    const size_t nc_count = static_cast<size_t>(std::count_if(
        pn.reg_notes.begin(), pn.reg_notes.end(),
        [](const RtlRegNote& note) { return note.kind == RtlMachineMode::kRegNoConflict; }));
    if (nc_count != 1) {
      continue;
    }
    bool updated = false;
    for (RtlRegNote& note : pn.reg_notes) {
      if (note.kind == RtlMachineMode::kRegNoConflict && note.datum.IsReg() &&
          note.datum.mode == RtlMachineMode::kSi &&
          resolve_post_alter_hard_reg(note.datum) == src_hr &&
          note.datum.flags == it->second->flags && note.datum.raw_mode == it->second->raw_mode &&
          (!note.datum.IsPseudoReg() || note.datum.RegNo() != it->second->RegNo())) {
        note.datum = *it->second;
        updated = true;
      }
    }
    if (updated) {
      blk->instructions[i] = FormatGccPrintRtlPatternAndNotes(
          pn.pattern, pn.reg_notes, pn.bracketed_notes, /*call_fusage=*/{});
    }
  }
}

// Passes 4 & 5: Aggregates web statistics, assigns fresh pseudo numbers in RPO
// encounter order (or ascending hard-reg order at `-O0` per `stupid.c:287-306`),
// and rewrites all patterns, `SEQUENCE` sub-insns, `REG_NOTES`, and
// `epilogue_delay_pattern`.
RtlControlFlowGraph AssignPseudosAndRewriteCfg(const RtlControlFlowGraph& allocated_cfg,
                                               int first_pseudo_regno, ParsedAlterRegInput* in,
                                               const AlterRegOccurrenceTables& tbl,
                                               AlterRegWebAnalysis* webs,
                                               absl::btree_map<int, int>* pun_n_sets_out) {
  const size_t num_blocks = allocated_cfg.rpo_blocks.size();
  const int frame_size_bytes = allocated_cfg.sideband.frame_size_bytes;
  const int outgoing_args_size = allocated_cfg.sideband.outgoing_args_size;

  std::vector<int> root_order;
  absl::flat_hash_map<int, WebComponentStats> comp_stats;
  for (size_t i = 0; i < tbl.occs.size(); ++i) {
    if (webs->pinned_occ[i]) {
      continue;
    }
    const int root = webs->uf.Find(static_cast<int>(i));
    auto [it, inserted] = comp_stats.try_emplace(root, WebComponentStats{.sig = tbl.occs[i].sig});
    if (!tbl.occs[i].is_clobber_only) {
      if (!it->second.has_non_clobber_ref) {
        root_order.push_back(root);
      }
      it->second.has_non_clobber_ref = true;
      it->second.n_refs += tbl.occs[i].ref_weight;
      it->second.n_sets += tbl.occs[i].set_count;
    }
  }

  if (in->compiler_flags.opt_level == 0) {
    // At `-O0`, `stupid_reg_compare` (`stupid.c:287-306`) breaks equal
    // `(len, reg_n_refs)` ties in ascending `regno` order (`r1 - r2`), so
    // ordering lifted webs by ascending allocated `hard_regno` assigns lower
    // pseudo numbers to lower-numbered hardware registers.
    std::stable_sort(root_order.begin(), root_order.end(), [&](int a, int b) {
      return comp_stats.at(a).sig.hard_regno < comp_stats.at(b).sig.hard_regno;
    });
  }

  int next_pseudo = std::max(first_pseudo_regno, in->max_existing_regno + 1);

  RtlControlFlowGraph out = allocated_cfg;
  out.sideband.reg_renumber.clear();
  out.sideband.reg_n_refs.clear();
  out.sideband.reg_n_sets.clear();
  out.sideband.reg_n_deaths.clear();
  out.sideband.reg_live_length.clear();
  out.sideband.reg_n_calls_crossed.clear();

  for (int root : root_order) {
    auto it = comp_stats.find(root);
    if (it == comp_stats.end() || !it->second.has_non_clobber_ref) {
      continue;
    }
    const int pseudo = next_pseudo++;
    it->second.pseudo_regno = pseudo;
    out.sideband.reg_renumber[pseudo] = it->second.sig.hard_regno;
    out.sideband.reg_n_refs[pseudo] = std::max(1, it->second.n_refs);
    out.sideband.reg_n_sets[pseudo] = it->second.n_sets;
  }
  for (size_t tok = 0; tok < webs->pun_output_reload_int_anchor.size(); ++tok) {
    const int anchor = webs->pun_output_reload_int_anchor[tok];
    if (anchor < 0 || webs->pun_output_reload_ambiguous[tok]) {
      continue;
    }
    const int pseudo = LookupPseudoForOcc(anchor, &webs->uf, webs->pinned_occ, comp_stats);
    if (pseudo >= kFirstPseudoRegister) {
      out.sideband.reg_n_sets[pseudo] += 1;
      if (pun_n_sets_out != nullptr) {
        (*pun_n_sets_out)[pseudo] += 1;
      }
    }
  }

  // Identify contiguous 8-byte `$fp`-relative stack slots at the top of
  // `frame_size_bytes` allocated by `alter_reg(..., -1)` via
  // `assign_stack_local(mode, size, -1)`.
  absl::flat_hash_map<int, int> slot_to_pseudo;
  if (in->can_check_stack_slots) {
    AssignUnoptimizedStackSlotPseudos(allocated_cfg, tbl.occs, tbl.stack_slots,
                                      tbl.invalidated_slots, frame_size_bytes, &next_pseudo,
                                      &slot_to_pseudo, &out);
  }
  out.sideband.max_regno = std::max(out.sideband.max_regno, next_pseudo);

  // Pass 5: Rewrite lifted hard-register webs and stack-slot `MEM`s across all
  // instruction patterns, `SEQUENCE` sub-instructions, `REG_NOTES`, and any
  // `epilogue_delay_pattern`.
  absl::btree_set<int64_t> func_fp_mem_offsets;
  if (!in->fp_is_fixed) {
    for (const auto& blk_pns : in->parsed_blocks) {
      for (const RtlPatternAndNotes& bp : blk_pns) {
        bp.pattern.Visit([&](const RtlExpr& e) {
          if (e.op == RtlOp::kMem && e.children.size() == 1) {
            if (const std::optional<int64_t> fp_off = ExtractFpRelativeOffset(e.children[0]);
                fp_off.has_value()) {
              func_fp_mem_offsets.insert(*fp_off);
            }
          }
        });
      }
    }
  }
  std::vector<ActiveLibcallNoteScope> open_libcall_scopes;
  for (size_t b = 0; b < num_blocks; ++b) {
    RtlBasicBlock& blk = out.rpo_blocks[b];
    absl::btree_set<int64_t> unelim_fp_note_offsets;
    if (!in->fp_is_fixed) {
      for (const RtlPatternAndNotes& bp : in->parsed_blocks[b]) {
        bp.pattern.Visit([&](const RtlExpr& e) {
          if (e.op != RtlOp::kMem || e.children.size() != 1) {
            return;
          }
          if (const std::optional<int64_t> sp_off =
                  ExtractMipsStackSlotOffset(e.children[0], /*frame_pointer_needed=*/false,
                                             std::numeric_limits<int64_t>::min());
              sp_off.has_value() && !func_fp_mem_offsets.contains(*sp_off)) {
            unelim_fp_note_offsets.insert(*sp_off);
          }
        });
      }
    }
    const absl::btree_set<int64_t>* unelim_fp_ptr =
        unelim_fp_note_offsets.empty() ? nullptr : &unelim_fp_note_offsets;
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      RtlPatternAndNotes& parsed = in->parsed_blocks[b][i];
      const InsnNoteContext& note_ctx = webs->block_note_ctxs[b][i];

      auto pattern_sets_hard_sig = [&](const RtlExpr& pat, int hr, RtlMachineMode m) {
        if (hr < 0) {
          return false;
        }
        bool matched = false;
        auto check_set = [&](const RtlExpr& s) {
          if (s.op == RtlOp::kSet && !s.children.empty()) {
            const RtlExpr* dst_node =
                (s.children[0].op == RtlOp::kSubreg && !s.children[0].children.empty())
                    ? &s.children[0].children[0]
                    : &s.children[0];
            const int dst_occ = LookupOccId(*dst_node, tbl.expr_to_occ);
            if (dst_occ >= 0 && tbl.occs[dst_occ].sig.hard_regno == hr &&
                tbl.occs[dst_occ].sig.mode == m) {
              matched = true;
            }
          }
        };
        if (pat.op == RtlOp::kParallel) {
          for (const RtlExpr& sub : pat.children) {
            check_set(sub);
          }
        } else {
          check_set(pat);
        }
        return matched;
      };
      if (tbl.is_paired_libcall[b][i]) {
        const int clobber_occ =
            ExtractStandaloneClobberTargetOccId(parsed.pattern, tbl.expr_to_occ);
        const int target_pseudo =
            LookupPseudoForOcc(clobber_occ, &webs->uf, webs->pinned_occ, comp_stats);
        open_libcall_scopes.push_back(ActiveLibcallNoteScope{
            .pre_reach = note_ctx.pre_reach,
            .target_pseudo = target_pseudo,
            .clobber_hard_regno = (clobber_occ >= 0) ? tbl.occs[clobber_occ].sig.hard_regno : -1,
            .clobber_mode =
                (clobber_occ >= 0) ? tbl.occs[clobber_occ].sig.mode : RtlMachineMode::kNone,
        });
      }
      std::optional<ActiveLibcallNoteScope> popped_libcall_scope;
      if (tbl.is_paired_retval[b][i] && !open_libcall_scopes.empty()) {
        size_t match_idx = open_libcall_scopes.size() - 1;
        for (size_t rev = open_libcall_scopes.size(); rev > 0; --rev) {
          const size_t idx = rev - 1;
          if (pattern_sets_hard_sig(parsed.pattern, open_libcall_scopes[idx].clobber_hard_regno,
                                    open_libcall_scopes[idx].clobber_mode)) {
            match_idx = idx;
            break;
          }
        }
        popped_libcall_scope = std::move(open_libcall_scopes[match_idx]);
        open_libcall_scopes.erase(open_libcall_scopes.begin() + static_cast<ptrdiff_t>(match_idx));
      }
      const ActiveLibcallNoteScope* active_scope_ptr = nullptr;
      if (popped_libcall_scope.has_value()) {
        active_scope_ptr = &(*popped_libcall_scope);
      } else if (!open_libcall_scopes.empty()) {
        active_scope_ptr = &open_libcall_scopes.back();
        for (size_t rev = open_libcall_scopes.size(); rev > 0; --rev) {
          const size_t idx = rev - 1;
          if (pattern_sets_hard_sig(parsed.pattern, open_libcall_scopes[idx].clobber_hard_regno,
                                    open_libcall_scopes[idx].clobber_mode)) {
            active_scope_ptr = &open_libcall_scopes[idx];
            break;
          }
        }
      }
      const ReachState* retval_reach_ptr =
          popped_libcall_scope.has_value() ? &popped_libcall_scope->pre_reach : nullptr;

      if (parsed.pattern.op == RtlOp::kSequence) {
        for (size_t s = 0; s < parsed.pattern.children.size(); ++s) {
          RtlExpr& sub = parsed.pattern.children[s];
          if (!sub.children.empty()) {
            RewritePatternAst(&sub.children[0], outgoing_args_size, tbl.expr_to_occ, &webs->uf,
                              webs->pinned_occ, comp_stats, slot_to_pseudo);
          }
          if (s < webs->block_seq_note_ctxs[b][i].size()) {
            for (size_t extra_idx = 1; extra_idx < sub.children.size(); ++extra_idx) {
              RewriteSequenceSubInsnNotesChain(
                  &sub.children[extra_idx], in->gp64, in->fp64, in->fp_is_fixed, outgoing_args_size,
                  webs->block_seq_note_ctxs[b][i][s], tbl.occs, &webs->uf, webs->pinned_occ,
                  comp_stats, slot_to_pseudo, &webs->pun_output_reload_int_anchor,
                  &webs->pun_output_reload_ambiguous);
            }
          }
        }
      } else {
        RewritePatternAst(&parsed.pattern, outgoing_args_size, tbl.expr_to_occ, &webs->uf,
                          webs->pinned_occ, comp_stats, slot_to_pseudo);
      }

      for (RtlRegNote& note : parsed.reg_notes) {
        if (note.list_op == RtlOp::kExprList) {
          RewriteNoteDatumExpr(&note.datum, note.kind, in->gp64, in->fp64, in->fp_is_fixed,
                               outgoing_args_size, note_ctx, retval_reach_ptr, active_scope_ptr,
                               tbl.occs, &webs->uf, webs->pinned_occ, comp_stats, slot_to_pseudo,
                               unelim_fp_ptr, &webs->pun_output_reload_int_anchor,
                               &webs->pun_output_reload_ambiguous);
        }
      }
      CleanInvalidOrDuplicateRegDeadNotesOnInsn(&parsed, in->gp64);

      blk.instructions[i] = FormatGccPrintRtlPatternAndNotes(
          parsed.pattern, parsed.reg_notes, parsed.bracketed_notes, /*call_fusage=*/{});
    }
    ReconcileNoConflictBlockNotes(out.sideband.reg_renumber, &in->parsed_blocks[b], &blk);
    blk.SyncRtlInsnsFromInstructions();
    for (size_t i = 0; i < blk.rtl_insns.size() && i < in->parsed_blocks[b].size(); ++i) {
      if (in->parsed_blocks[b][i].has_explicit_call_fusage &&
          !blk.rtl_insns[i].has_explicit_call_fusage) {
        blk.rtl_insns[i].has_explicit_call_fusage = true;
        blk.rtl_insns[i].call_fusage = in->parsed_blocks[b][i].call_fusage;
      }
    }
  }

  if (in->epilogue_delay_parsed.has_value()) {
    RewritePatternAst(&in->epilogue_delay_parsed->pattern, outgoing_args_size, tbl.expr_to_occ,
                      &webs->uf, webs->pinned_occ, comp_stats, slot_to_pseudo);
    if (webs->has_epilogue_delay_ctx) {
      for (RtlRegNote& note : in->epilogue_delay_parsed->reg_notes) {
        if (note.list_op == RtlOp::kExprList) {
          RewriteNoteDatumExpr(&note.datum, note.kind, in->gp64, in->fp64, in->fp_is_fixed,
                               outgoing_args_size, webs->epilogue_delay_note_ctx,
                               /*retval_libcall_reach=*/nullptr,
                               /*active_libcall_scope=*/nullptr, tbl.occs, &webs->uf,
                               webs->pinned_occ, comp_stats, slot_to_pseudo,
                               /*unelim_fp_note_offsets=*/nullptr,
                               &webs->pun_output_reload_int_anchor,
                               &webs->pun_output_reload_ambiguous);
        }
      }
    }
    out.sideband.epilogue_delay_pattern = in->epilogue_delay_parsed->ToGccPrintRtlString();
  }
  return out;
}

}  // namespace

RtlControlFlowGraph InvertAlterReg(const RtlControlFlowGraph& allocated_cfg,
                                   int first_pseudo_regno) {
  const CompilationProfile default_profile{.optimize_level = 2, .c_flags = {"-O2"}};
  return InvertAlterReg(allocated_cfg, default_profile, first_pseudo_regno);
}

RtlControlFlowGraph InvertAlterReg(const RtlControlFlowGraph& allocated_cfg,
                                   const CompilationProfile& profile, int first_pseudo_regno) {
  ParsedAlterRegInput in;
  if (!ValidateAndParseInvertAlterRegInput(allocated_cfg, profile, first_pseudo_regno, &in)) {
    return RtlControlFlowGraph{};
  }

  AlterRegOccurrenceTables tbl;
  CollectHardRegOccurrencesAndStackSlots(allocated_cfg, in, &tbl);

  AlterRegWebAnalysis webs = RunReachingDefsAndCollectWebs(allocated_cfg, in, tbl);

  absl::btree_map<int, int> pun_n_sets;
  RtlControlFlowGraph out =
      AssignPseudosAndRewriteCfg(allocated_cfg, first_pseudo_regno, &in, tbl, &webs, &pun_n_sets);

  PostProcessPreAlterCfg(profile, in.compiler_flags, in.gp64, in.fp64, webs.reload_spill_offsets,
                         first_pseudo_regno, allocated_cfg.sideband.max_regno, tbl.cs_save_span,
                         tbl.cs_restore_span, &pun_n_sets, &in.parsed_blocks, &out);
  return out;
}

}  // namespace rom_nom_nom::lifter
