#include "lifter/invert_try_combine.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "lifter/combine_model.h"
#include "lifter/mips_reg_alloc_common.h"
#include "lifter/pipeline_search.h"
#include "lifter/rtl_cfg_utils.h"
#include "lifter/rtl_liveness.h"

namespace rom_nom_nom::lifter {
namespace {

using combine_model::CombineInsn;
using combine_model::CombineReplayResult;
using combine_model::CombineTargetConfig;
using combine_model::CombineValueState;
using combine_model::DispatchMode;
using combine_model::HostWideInt;
using combine_model::IsLargeInt;
using combine_model::IsSideEffectsP;
using combine_model::IsSmallInt;
using combine_model::IsVolatileInsnP;
using combine_model::IsVolatileRefsP;
using combine_model::ModeBitSize;
using combine_model::RecogMipsInsnForCombine;
using combine_model::RecognizedInsn;
using combine_model::RegOverlapMentionedP;
using combine_model::RegReferencedP;
using combine_model::RegSetP;
using combine_model::RtxEqualP;
using combine_model::UHostWideInt;
using combine_model::VerifyCombineReplay;

inline constexpr int kStackPointerRegnum = 29;
inline constexpr int kFramePointerRegnum = 30;
inline constexpr size_t kMaxOrderGuidancePerms = 8;

// Mirrors live GCC `recog(pat, insn, &num_clobbers) >= 0 && num_clobbers == 0`:
// every materialized pre-combine split instruction must be directly recognized
// without requiring `add_clobbers` or stripping `CLOBBER`s.
bool IsDirectlyRecognizableInsn(const RtlExpr& pat, const CombineTargetConfig& cfg) {
  const RecognizedInsn rec = RecogMipsInsnForCombine(pat, cfg);
  return rec.insn_code >= 0 && rec.added_clobbers.empty() && !rec.stripped_clobbers;
}

bool IsKnownUnknownRawOp(std::string_view op) {
  static constexpr std::string_view kAllowed[] = {
      "compare",   "sqrt",      "ffs",          "rotate",         "rotatert",     "smax",
      "smin",      "umax",      "umin",         "lo_sum",         "code_label",   "barrier",
      "expr_list", "insn_list", "nil",          "cond_exec",      "unsigned_fix", "unsigned_float",
      "clobber",   "use",       "set",          "high",           "const",        "truncate",
      "float",     "fix",       "float_extend", "float_truncate",
  };
  for (std::string_view ok : kAllowed) {
    if (op == ok) {
      return true;
    }
  }
  return false;
}

bool IsValidCombineExpr(const RtlExpr& root) {
  bool ok = true;
  root.Visit([&](const RtlExpr& node) {
    if (!ok) {
      return;
    }
    if (node.op == RtlOp::kUnknown && !IsKnownUnknownRawOp(node.raw_op)) {
      ok = false;
      return;
    }
    if (node.op == RtlOp::kSequence) {
      ok = false;
    }
  });
  return ok;
}

absl::Status ValidateCombineInputCfg(const RtlControlFlowGraph& cfg) {
  if (cfg.rpo_blocks.empty()) {
    return absl::InvalidArgumentError("InvertTryCombine: input CFG has no basic blocks");
  }
  const size_t n = cfg.rpo_blocks.size();
  bool has_any_insn = false;
  for (size_t b = 0; b < n; ++b) {
    const RtlBasicBlock& blk = cfg.rpo_blocks[b];
    for (size_t s : blk.successors) {
      if (s >= n) {
        return absl::InvalidArgumentError(
            absl::StrCat("InvertTryCombine: out-of-range successor ", s, " in block ", b));
      }
    }
    for (size_t t : blk.addr_vec_targets) {
      if (t >= n) {
        return absl::InvalidArgumentError(
            absl::StrCat("InvertTryCombine: out-of-range addr_vec target ", t, " in block ", b));
      }
    }
    const size_t m = std::max(blk.instructions.size(), blk.rtl_insns.size());
    for (size_t k = 0; k < m; ++k) {
      const std::string& raw =
          k < blk.instructions.size() ? blk.instructions[k] : blk.rtl_insns[k].canonical_pattern;
      if (ParseRtlLoopNoteKind(raw).has_value()) {
        has_any_insn = true;
        continue;
      }
      absl::StatusOr<RtlPatternAndNotes> pn = ParsePatternAndNotes(raw);
      if (!pn.ok()) {
        return absl::InvalidArgumentError(absl::StrCat("InvertTryCombine: malformed RTL in block ",
                                                       b, " insn ", k, ": ",
                                                       pn.status().message()));
      }
      if (!IsValidCombineExpr(pn->pattern)) {
        return absl::InvalidArgumentError(
            absl::StrCat("InvertTryCombine: unsupported/invalid RTL op in block ", b, " insn ", k));
      }
      for (const RtlRegNote& note : pn->reg_notes) {
        if (!IsValidCombineExpr(note.datum)) {
          return absl::InvalidArgumentError(
              absl::StrCat("InvertTryCombine: invalid REG_NOTES datum in block ", b, " insn ", k));
        }
      }
      has_any_insn = true;
    }
  }
  if (!has_any_insn) {
    return absl::InvalidArgumentError("InvertTryCombine: input CFG contains zero instructions");
  }
  return absl::OkStatus();
}

bool IsConstantDatum(const RtlExpr& expr) {
  return expr.op == RtlOp::kConstInt || expr.op == RtlOp::kConstDouble ||
         expr.op == RtlOp::kSymbolRef || expr.op == RtlOp::kLabelRef || expr.op == RtlOp::kConst ||
         expr.op == RtlOp::kHigh;
}

bool IsStackPointerReg(const RtlExpr& expr) {
  return expr.op == RtlOp::kReg && expr.RegNo() == kStackPointerRegnum;
}

struct ParsedBlockInsn {
  RtlInsn orig_insn;
  bool is_loop_note = false;
  RtlPatternAndNotes pn;
};

struct HeadUseSpillAnchor {
  size_t insn_idx = 0;
  int regno = -1;
  RtlMachineMode mode = RtlMachineMode::kSi;
};

struct CombineAnalysisContext {
  CombineTargetConfig cfg;
  int next_fresh_reg = kMipsFirstUserPseudoRegister;
  std::vector<int> phantom_pointer_pool;
  std::vector<int> phantom_spill_pool;
  absl::btree_map<size_t, HeadUseSpillAnchor> head_use_spill_anchor_by_block;
  absl::btree_map<int, int> ref_deficit_by_pseudo;
  absl::btree_set<int> spilled_pseudos;
  absl::btree_set<int> call_crossing_pseudos;
  absl::btree_set<int> single_set_equiv_candidates;
  int unaccessed_top_frame_bytes = 0;
  absl::btree_set<int> used_pseudos;
  std::vector<std::vector<ParsedBlockInsn>> parsed_blocks;
  std::vector<std::vector<CombineValueState>> insn_states;
  CombineReplayResult base_granular_replay;
  CombineReplayResult base_full_replay;
};

// Computes how many bytes at the top of `cfg.sideband.frame_size_bytes` are
// strictly unreferenced by any instruction/note (only when no `spill_slots`
// exist whose stack offsets could shift). Conservatively returns 0 whenever
// `$fp` escapes outside direct `(mem (reg fp))` / `(mem (plus (reg fp) C))`.
int ComputeUnaccessedTopFrameBytes(const RtlControlFlowGraph& cfg,
                                   const std::vector<std::vector<ParsedBlockInsn>>& parsed_blocks) {
  const int frame_bytes = cfg.sideband.frame_size_bytes;
  const bool has_struct_prologue_arg =
      std::any_of(cfg.sideband.prologue_args.begin(), cfg.sideband.prologue_args.end(),
                  [](const MipsPrologueArgSpec& arg) {
                    return arg.kind == MipsPrologueArgKind::kStructOrUnion;
                  });
  if (!cfg.sideband.spill_slots.empty() || cfg.sideband.returns_aggregate_in_memory ||
      has_struct_prologue_arg || frame_bytes < 4 || (frame_bytes % 4) != 0) {
    return 0;
  }
  int64_t max_accessed_end = 0;
  bool escaped = false;
  auto scan = [&](auto& self, const RtlExpr& expr, bool in_direct_mem_addr) -> void {
    if (escaped) return;
    if (expr.op == RtlOp::kMem && expr.children.size() == 1) {
      const RtlExpr& addr = expr.children[0];
      const int64_t access_bytes = std::max<int64_t>(1, ModeBitSize(expr.mode) / 8);
      if (addr.op == RtlOp::kReg && addr.RegNo() == kFramePointerRegnum) {
        max_accessed_end = std::max(max_accessed_end, access_bytes);
        return;
      }
      if (addr.op == RtlOp::kPlus && addr.children.size() == 2 &&
          addr.children[0].op == RtlOp::kReg && addr.children[0].RegNo() == kFramePointerRegnum &&
          addr.children[1].op == RtlOp::kConstInt) {
        const int64_t off = addr.children[1].int_val;
        if (off >= 0) {
          max_accessed_end = std::max(max_accessed_end, off + access_bytes);
        } else {
          escaped = true;
        }
        return;
      }
      self(self, addr, /*in_direct_mem_addr=*/false);
      return;
    }
    if (!in_direct_mem_addr && expr.op == RtlOp::kReg && expr.RegNo() == kFramePointerRegnum) {
      escaped = true;
      return;
    }
    for (const RtlExpr& ch : expr.children) {
      self(self, ch, /*in_direct_mem_addr=*/false);
    }
  };
  for (const auto& blk : parsed_blocks) {
    for (const ParsedBlockInsn& slot : blk) {
      if (slot.is_loop_note) continue;
      scan(scan, slot.pn.pattern, /*in_direct_mem_addr=*/false);
      for (const RtlRegNote& note : slot.pn.reg_notes) {
        scan(scan, note.datum, /*in_direct_mem_addr=*/false);
      }
      if (escaped) return 0;
    }
  }
  if (max_accessed_end >= frame_bytes) {
    return 0;
  }
  return static_cast<int>(frame_bytes - max_accessed_end);
}

CombineAnalysisContext AnalyzeCombineContext(const RtlControlFlowGraph& combine_cfg_x,
                                             const CompilationProfile& profile) {
  CombineAnalysisContext ctx;
  ctx.cfg = CombineTargetConfig::FromProfile(profile);
  int max_reg = std::max(kMipsFirstUserPseudoRegister, combine_cfg_x.sideband.max_regno);
  const size_t n = combine_cfg_x.rpo_blocks.size();
  ctx.parsed_blocks.resize(n);
  ctx.insn_states.resize(n);

  auto record_regs = [&](const RtlExpr& expr) {
    expr.Visit([&](const RtlExpr& node) {
      if (node.IsPseudoReg()) {
        ctx.used_pseudos.insert(node.RegNo());
        max_reg = std::max(max_reg, node.RegNo() + 1);
      }
    });
  };

  for (size_t b = 0; b < n; ++b) {
    const RtlBasicBlock& blk = combine_cfg_x.rpo_blocks[b];
    const size_t m = std::max(blk.instructions.size(), blk.rtl_insns.size());
    ctx.parsed_blocks[b].resize(m);
    for (size_t k = 0; k < m; ++k) {
      ParsedBlockInsn& slot = ctx.parsed_blocks[b][k];
      if (k < blk.rtl_insns.size()) {
        slot.orig_insn = blk.rtl_insns[k];
      } else {
        slot.orig_insn.canonical_pattern = blk.instructions[k];
        slot.orig_insn.loop_note_kind = ParseRtlLoopNoteKind(blk.instructions[k]);
      }
      slot.is_loop_note = slot.orig_insn.loop_note_kind.has_value();
      if (!slot.is_loop_note) {
        if (auto pn = slot.orig_insn.ParseExprAndNotes(); pn.ok()) {
          slot.pn = std::move(*pn);
          record_regs(slot.pn.pattern);
          for (const RtlRegNote& note : slot.pn.reg_notes) {
            record_regs(note.datum);
          }
          for (const RtlExpr& fu : slot.pn.call_fusage) {
            record_regs(fu);
          }
        }
      }
    }
  }

  for (int r : combine_cfg_x.sideband.pointer_regnos) {
    max_reg = std::max(max_reg, r + 1);
    if (r >= kMipsFirstUserPseudoRegister && !ctx.used_pseudos.contains(r)) {
      ctx.phantom_pointer_pool.push_back(r);
    }
  }
  std::sort(ctx.phantom_pointer_pool.begin(), ctx.phantom_pointer_pool.end());
  ctx.phantom_pointer_pool.erase(
      std::unique(ctx.phantom_pointer_pool.begin(), ctx.phantom_pointer_pool.end()),
      ctx.phantom_pointer_pool.end());
  const absl::btree_set<int> phantom_ptr_set(ctx.phantom_pointer_pool.begin(),
                                             ctx.phantom_pointer_pool.end());
  for (const auto& [r, refs] : combine_cfg_x.sideband.reg_n_refs) {
    max_reg = std::max(max_reg, r + 1);
    if (r < kMipsFirstUserPseudoRegister || refs <= 0 || ctx.used_pseudos.contains(r) ||
        phantom_ptr_set.contains(r)) {
      continue;
    }
    const auto sit = combine_cfg_x.sideband.reg_n_sets.find(r);
    const int sets = (sit != combine_cfg_x.sideband.reg_n_sets.end()) ? sit->second : 0;
    const auto lit = combine_cfg_x.sideband.reg_live_length.find(r);
    if (sets == 0 && lit != combine_cfg_x.sideband.reg_live_length.end() && lit->second < 0) {
      ctx.phantom_spill_pool.push_back(r);
    }
  }
  std::sort(ctx.phantom_spill_pool.begin(), ctx.phantom_spill_pool.end());
  ctx.phantom_spill_pool.erase(
      std::unique(ctx.phantom_spill_pool.begin(), ctx.phantom_spill_pool.end()),
      ctx.phantom_spill_pool.end());
  for (const RtlSpillSlotInfo& slot : combine_cfg_x.sideband.spill_slots) {
    if (slot.recovered_pseudo_regno >= kMipsFirstUserPseudoRegister) {
      ctx.spilled_pseudos.insert(slot.recovered_pseudo_regno);
    }
  }
  for (const auto& blk_parsed : ctx.parsed_blocks) {
    for (const ParsedBlockInsn& slot : blk_parsed) {
      if (slot.is_loop_note) continue;
      const RtlExpr& pat = slot.pn.pattern;
      if (!pat.IsSet() || pat.children.size() != 2 || !pat.SetDest().IsPseudoReg()) {
        continue;
      }
      const int p = pat.SetDest().RegNo();
      const auto sit = combine_cfg_x.sideband.reg_n_sets.find(p);
      if (sit != combine_cfg_x.sideband.reg_n_sets.end() && sit->second != 1) {
        continue;
      }
      const bool has_equiv_note =
          std::any_of(slot.pn.reg_notes.begin(), slot.pn.reg_notes.end(), [](const RtlRegNote& rn) {
            return rn.kind == RtlMachineMode::kRegEquiv || rn.kind == RtlMachineMode::kRegEqual;
          });
      if (has_equiv_note || pat.SetSrc().IsMem() || IsConstantDatum(pat.SetSrc())) {
        ctx.single_set_equiv_candidates.insert(p);
      }
    }
  }
  if (!combine_cfg_x.sideband.reg_n_refs.empty()) {
    RtlControlFlowGraph flow_probe = combine_cfg_x;
    ReconstructRtlLiveness(&flow_probe, profile,
                           {.reload_completed = false,
                            .update_reg_notes = false,
                            .preserve_phantom_pseudos = false,
                            .infer_natural_loop_depth_if_no_notes =
                                !combine_cfg_x.sideband.basic_block_live_at_start.empty()});
    for (const auto& [r, target_refs] : combine_cfg_x.sideband.reg_n_refs) {
      if (r < kMipsFirstUserPseudoRegister || !ctx.used_pseudos.contains(r)) {
        continue;
      }
      const auto fit = flow_probe.sideband.reg_n_refs.find(r);
      const int flow_refs = (fit != flow_probe.sideband.reg_n_refs.end()) ? fit->second : 0;
      if (target_refs > flow_refs) {
        ctx.ref_deficit_by_pseudo[r] = target_refs - flow_refs;
      }
    }
    for (const auto& [r, cc] : flow_probe.sideband.reg_n_calls_crossed) {
      if (r >= kMipsFirstUserPseudoRegister && cc > 0) {
        ctx.call_crossing_pseudos.insert(r);
      }
    }
  }
  ctx.unaccessed_top_frame_bytes = ComputeUnaccessedTopFrameBytes(combine_cfg_x, ctx.parsed_blocks);
  // Mirrors `combine.c:10836-10846`: detect block-head `(use (reg:M p))
  // (REG_DEAD (reg:M p))` anchors emitted by a 3-insn `try_combine` in `b > 0`
  // where `p` has no other occurrence in the CFG and `reg_n_refs[p] > 0`.
  absl::btree_map<int, int> pseudo_occ_count;
  for (const auto& blk_parsed : ctx.parsed_blocks) {
    for (const ParsedBlockInsn& slot : blk_parsed) {
      if (slot.is_loop_note) continue;
      slot.pn.pattern.Visit([&](const RtlExpr& node) {
        if (node.IsPseudoReg()) ++pseudo_occ_count[node.RegNo()];
      });
    }
  }
  for (size_t b = 1; b < ctx.parsed_blocks.size(); ++b) {
    const auto& blk_parsed = ctx.parsed_blocks[b];
    for (size_t u_idx = 0; u_idx < blk_parsed.size(); ++u_idx) {
      if (blk_parsed[u_idx].is_loop_note) continue;
      const RtlPatternAndNotes& pn = blk_parsed[u_idx].pn;
      if (pn.pattern.op == RtlOp::kUse && pn.pattern.children.size() == 1 &&
          pn.pattern.children[0].IsPseudoReg()) {
        const int p = pn.pattern.children[0].RegNo();
        const RtlMachineMode pm = pn.pattern.children[0].mode;
        const auto rit = combine_cfg_x.sideband.reg_n_refs.find(p);
        const bool has_dead =
            std::any_of(pn.reg_notes.begin(), pn.reg_notes.end(), [&](const RtlRegNote& n) {
              return n.kind == RtlMachineMode::kRegDead && n.datum.IsPseudoReg() &&
                     n.datum.RegNo() == p;
            });
        if (p >= kMipsFirstUserPseudoRegister && has_dead && pseudo_occ_count[p] == 1 &&
            rit != combine_cfg_x.sideband.reg_n_refs.end() && rit->second > 0) {
          ctx.head_use_spill_anchor_by_block[b] =
              HeadUseSpillAnchor{.insn_idx = u_idx, .regno = p, .mode = pm};
        }
      }
      break;
    }
  }
  ctx.next_fresh_reg = max_reg;

  // Compute per-instruction `CombineValueState` snapshots (`NonzeroBits` /
  // `NumSignBitCopies`) so split guards (`PLUS->IOR`, `sle 0`, `seq/sne 0`)
  // match `combine.c` accurately.
  CombineValueState st;
  st.InitFromCfg(combine_cfg_x, ctx.cfg);
  for (size_t b = 0; b < n; ++b) {
    for (const ParsedBlockInsn& slot : ctx.parsed_blocks[b]) {
      if (!slot.is_loop_note) {
        st.SetNonzeroBitsAndSignCopies(slot.pn.pattern, ctx.cfg);
      }
    }
  }
  st.ResetForMainPass();
  int cuid = 0;
  for (size_t b = 0; b < n; ++b) {
    if (b > 0) {
      st.AdvanceLabelTick();
    }
    ctx.insn_states[b].resize(ctx.parsed_blocks[b].size());
    for (size_t k = 0; k < ctx.parsed_blocks[b].size(); ++k) {
      st.subst_low_cuid = cuid + 1;
      ctx.insn_states[b][k] = st;
      const ParsedBlockInsn& slot = ctx.parsed_blocks[b][k];
      if (!slot.is_loop_note) {
        CombineInsn ci;
        ci.cuid = ++cuid;
        ci.block_idx = b;
        ci.pattern = slot.pn.pattern;
        ci.reg_notes = slot.pn.reg_notes;
        ci.is_call = ci.pattern.IsCallPattern();
        st.RecordDeadAndSetRegs(ci, ctx.cfg);
      }
    }
  }

  ctx.base_granular_replay =
      VerifyCombineReplay(combine_cfg_x, combine_cfg_x, profile, DispatchMode::kGranularPass);
  ctx.base_full_replay = VerifyCombineReplay(combine_cfg_x, combine_cfg_x, profile,
                                             DispatchMode::kGccCombineInstructions);
  return ctx;
}

// Universal non-splittability guards (`step38_design.md` §4.2).
bool CanSplitInstruction(const ParsedBlockInsn& slot) {
  if (slot.is_loop_note) {
    return false;
  }
  const RtlExpr& pat = slot.pn.pattern;
  if (pat.op == RtlOp::kUse || pat.op == RtlOp::kClobber || pat.op == RtlOp::kReturn ||
      pat.op == RtlOp::kAddrVec || pat.op == RtlOp::kAddrDiffVec || pat.IsCallPattern()) {
    return false;
  }
  if (IsVolatileInsnP(pat) || IsVolatileRefsP(pat)) {
    return false;
  }
  if (pat.IsSet() && IsStackPointerReg(pat.SetDest())) {
    return false;
  }
  for (const RtlRegNote& note : slot.pn.reg_notes) {
    if (note.kind == RtlMachineMode::kRegLibcall || note.kind == RtlMachineMode::kRegRetval ||
        note.kind == RtlMachineMode::kRegWas0) {
      return false;
    }
    if ((note.kind == RtlMachineMode::kRegEqual || note.kind == RtlMachineMode::kRegEquiv ||
         note.kind == RtlMachineMode::kRegNonneg) &&
        !note.datum.IsNil() && !IsConstantDatum(note.datum)) {
      return false;
    }
  }
  return true;
}

struct SplitCandidate {
  int tier = 1;
  uint8_t kind = 0;
  std::string label;
  bool is_i3_subst_into_i2 = false;
  std::vector<RtlExpr> patterns;
  std::vector<int> temp_pseudos;
  std::vector<int> used_phantom_ptrs;
  std::vector<int> used_phantom_spills;
  std::optional<size_t> hoist_first_after_idx;
  std::vector<size_t> drop_insn_indices;
  int frame_size_reduction_bytes = 0;
};

struct SplitTempAllocator {
  int next_fresh_reg = kMipsFirstUserPseudoRegister;
  const std::vector<int>* phantom_pool = nullptr;
  const absl::btree_set<int>* claimed_phantoms = nullptr;
  const std::vector<int>* phantom_spill_pool = nullptr;
  const absl::btree_set<int>* claimed_spill_phantoms = nullptr;
  int remaining_unaccessed_frame_bytes = 0;

  int PeekFresh(int offset) const { return next_fresh_reg + offset; }

  std::optional<int> PeekPhantom(size_t nth) const {
    if (phantom_pool == nullptr) {
      return std::nullopt;
    }
    size_t seen = 0;
    for (int r : *phantom_pool) {
      if (claimed_phantoms != nullptr && claimed_phantoms->contains(r)) {
        continue;
      }
      if (seen == nth) {
        return r;
      }
      ++seen;
    }
    return std::nullopt;
  }

  std::optional<int> PeekSpillPhantom(size_t nth) const {
    if (phantom_spill_pool == nullptr) {
      return std::nullopt;
    }
    size_t seen = 0;
    for (int r : *phantom_spill_pool) {
      if (claimed_spill_phantoms != nullptr && claimed_spill_phantoms->contains(r)) {
        continue;
      }
      if (seen == nth) {
        return r;
      }
      ++seen;
    }
    return std::nullopt;
  }
};

// Families 1A/1B (sign/zero-extended loads) & Family 2 (compound memory address folds).
void AddExtendAndMemSplits(const RtlExpr& dst, const RtlExpr& src, const CombineValueState& state,
                           const CombineTargetConfig& cfg, const SplitTempAllocator& alloc,
                           std::vector<SplitCandidate>* out) {
  // Family 1A: Sign-extended load (`mips.md:2297-2460`), Tier-1.
  // MIPS only defines `SI`/`DI` shifts (`mips.md:3750-3960`):
  // - `SI`/`DI` targets use the 3-insn `mov` + `ashl` + `ashr` expansion (`mips.md:2402-2460`).
  // - `extendqihi2_internal` (`HI <- QI`, `mips.md:2392`) cannot use `HImode` shifts (not in
  //   `mips.md`) nor 3-insn `SImode` shifts into `(subreg:SI (reg:HI ...) 0)` (which GCC 2.7.2's
  //   `combine.c:4870` expands via `HImode` shifts on the second `subst` and rejects); instead
  //   it splits into 2 `recog`-valid insns: `extendqisi2_insn` into `(subreg:SI (reg:HI t1) 0)`
  //   followed by `movhi` `(set dst (reg:HI t1))`, which `expand_field_assignment`
  //   (`combine.c:4959`) + `emit-rtl.c:605` folds directly to `(set dst (sign_extend:HI
  //   (mem:QI)))`.
  if (dst.op == RtlOp::kReg && src.op == RtlOp::kSignExtend && src.children.size() == 1 &&
      src.children[0].op == RtlOp::kMem && !src.children[0].flags.volatil) {
    const RtlMachineMode m = dst.mode;
    const RtlMachineMode n = src.children[0].mode;
    if (m == RtlMachineMode::kHi && n == RtlMachineMode::kQi) {
      const int t1 = alloc.PeekFresh(0);
      const RtlExpr t1_reg = RtlExpr::MakeReg(RtlMachineMode::kHi, t1);
      out->push_back(SplitCandidate{
          .tier = 1,
          .kind = 10,
          .label = "extendqihi2_from_extendqisi2",
          .patterns =
              {
                  RtlExpr::MakeSet(
                      RtlExpr::MakeSubreg(RtlMachineMode::kSi, t1_reg, 0),
                      RtlExpr::MakeUnary(RtlOp::kSignExtend, RtlMachineMode::kSi, src.children[0])),
                  RtlExpr::MakeSet(dst, t1_reg),
              },
          .temp_pseudos = {t1},
      });
    } else if ((m == RtlMachineMode::kSi || (m == RtlMachineMode::kDi && cfg.target_64bit)) &&
               (n == RtlMachineMode::kQi || n == RtlMachineMode::kHi || n == RtlMachineMode::kSi) &&
               ModeBitSize(n) < ModeBitSize(m)) {
      const int shift = ModeBitSize(m) - ModeBitSize(n);
      const int t1 = alloc.PeekFresh(0);
      const int t2 = alloc.PeekFresh(1);
      const RtlExpr t1_reg = RtlExpr::MakeReg(n, t1);
      const RtlExpr t2_reg = RtlExpr::MakeReg(m, t2);
      out->push_back(SplitCandidate{
          .tier = 1,
          .kind = 10,
          .label = "sign_extend_mem",
          .patterns =
              {
                  RtlExpr::MakeSet(t1_reg, src.children[0]),
                  RtlExpr::MakeSet(t2_reg, RtlExpr::MakeBinary(RtlOp::kAshift, m,
                                                               RtlExpr::MakeSubreg(m, t1_reg, 0),
                                                               RtlExpr::MakeConstInt(shift))),
                  RtlExpr::MakeSet(dst, RtlExpr::MakeBinary(RtlOp::kAshiftrt, m, t2_reg,
                                                            RtlExpr::MakeConstInt(shift))),
              },
          .temp_pseudos = {t1, t2},
      });
    }
  }

  // Family 1B: Zero-extended load (`mips.md:2169-2263`), Tier-1.
  if (dst.op == RtlOp::kReg && src.op == RtlOp::kZeroExtend && src.children.size() == 1 &&
      src.children[0].op == RtlOp::kMem && !src.children[0].flags.volatil) {
    const RtlMachineMode m = dst.mode;
    const RtlMachineMode n = src.children[0].mode;
    if (m == RtlMachineMode::kDi && n == RtlMachineMode::kSi && cfg.target_64bit) {
      const int t1 = alloc.PeekFresh(0);
      const int t2 = alloc.PeekFresh(1);
      const RtlExpr t1_reg = RtlExpr::MakeReg(RtlMachineMode::kSi, t1);
      const RtlExpr t2_reg = RtlExpr::MakeReg(RtlMachineMode::kDi, t2);
      out->push_back(SplitCandidate{
          .tier = 1,
          .kind = 11,
          .label = "zero_extendsidi2_mem",
          .patterns =
              {
                  RtlExpr::MakeSet(t1_reg, src.children[0]),
                  RtlExpr::MakeSet(t2_reg, RtlExpr::MakeBinary(
                                               RtlOp::kAshift, RtlMachineMode::kDi,
                                               RtlExpr::MakeSubreg(RtlMachineMode::kDi, t1_reg, 0),
                                               RtlExpr::MakeConstInt(32))),
                  RtlExpr::MakeSet(dst, RtlExpr::MakeBinary(RtlOp::kLshiftrt, RtlMachineMode::kDi,
                                                            t2_reg, RtlExpr::MakeConstInt(32))),
              },
          .temp_pseudos = {t1, t2},
      });
    } else if ((n == RtlMachineMode::kQi || n == RtlMachineMode::kHi) &&
               (m == RtlMachineMode::kHi || m == RtlMachineMode::kSi ||
                (m == RtlMachineMode::kDi && cfg.target_64bit)) &&
               ModeBitSize(n) < ModeBitSize(m)) {
      const int t1 = alloc.PeekFresh(0);
      const RtlExpr t1_reg = RtlExpr::MakeReg(n, t1);
      // Mirrors `config/mips/mips.md:2190-2263` (`zero_extend{hi,qi}{si,hi,di}2`)
      // + `toplev.c:3020-3030`: `zero_extend` directly accepts `memory_operand`
      // without `force_not_mem`, so at `-O1` (no `sched1` to rebuild
      // `reg_live_length`), speculative splitting bloats live lengths. Keep
      // `tier = 2` (unsplit by default) when `!cfg.mips_cfg.runs_sched1`.
      out->push_back(SplitCandidate{
          .tier = cfg.mips_cfg.runs_sched1 ? 1 : 2,
          .kind = 12,
          .label = "zero_extend_mem",
          .patterns =
              {
                  RtlExpr::MakeSet(t1_reg, src.children[0]),
                  RtlExpr::MakeSet(dst, RtlExpr::MakeUnary(RtlOp::kZeroExtend, m, t1_reg)),
              },
          .temp_pseudos = {t1},
      });
    }
  }

  // Family 2: Compound memory address fold (`mips.h:2284-2372`) on load or store.
  auto try_compound_mem_addr = [&](const RtlExpr& mem, bool is_store) {
    if (mem.op != RtlOp::kMem || mem.flags.volatil || mem.children.size() != 1) {
      return;
    }
    const RtlExpr& addr = mem.children[0];
    if (addr.op != RtlOp::kPlus || addr.children.size() != 2 || addr.mode != cfg.Pmode()) {
      return;
    }
    const RtlExpr& base = addr.children[0];
    const RtlExpr& rhs = addr.children[1];
    if (base.op != RtlOp::kReg) {
      return;
    }
    const RtlMachineMode pm = cfg.Pmode();
    auto make_i3 = [&](const RtlExpr& addr_reg) {
      RtlExpr new_mem = mem;
      new_mem.children[0] = addr_reg;
      return is_store ? RtlExpr::MakeSet(std::move(new_mem), src)
                      : RtlExpr::MakeSet(dst, std::move(new_mem));
    };

    if (rhs.op == RtlOp::kSymbolRef || rhs.op == RtlOp::kConst) {
      const std::optional<int> p0 = alloc.PeekPhantom(0);
      const std::optional<int> p1 = alloc.PeekPhantom(1);
      int t1 = 0;
      int t2 = 0;
      std::vector<int> used_phantoms;
      if (p0.has_value() && p1.has_value()) {
        t1 = *p0;
        t2 = *p1;
        used_phantoms = {*p0, *p1};
      } else if (p0.has_value()) {
        t1 = *p0;
        t2 = alloc.PeekFresh(0);
        used_phantoms = {*p0};
      } else {
        t1 = alloc.PeekFresh(0);
        t2 = alloc.PeekFresh(1);
      }
      const RtlExpr t1_reg = RtlExpr::MakeReg(pm, t1);
      const RtlExpr t2_reg = RtlExpr::MakeReg(pm, t2);
      out->push_back(SplitCandidate{
          .tier = 1,
          .kind = 20,
          .label = "mem_plus_sym",
          .patterns =
              {
                  RtlExpr::MakeSet(t1_reg, rhs),
                  RtlExpr::MakeSet(t2_reg, RtlExpr::MakeBinary(RtlOp::kPlus, pm, base, t1_reg)),
                  make_i3(t2_reg),
              },
          .temp_pseudos = {t1, t2},
          .used_phantom_ptrs = std::move(used_phantoms),
      });
      return;
    }

    if (rhs.op == RtlOp::kConstInt && rhs.int_val != 0) {
      if (ModeBitSize(pm) <= 32) {
        const UHostWideInt nz = state.NonzeroBits(base, pm, cfg);
        const UHostWideInt c = static_cast<UHostWideInt>(static_cast<HostWideInt>(rhs.int_val));
        if ((nz & c) == 0) {
          return;
        }
      }
      const std::optional<int> p0 = alloc.PeekPhantom(0);
      if (!IsSmallInt(rhs.int_val) || IsLargeInt(rhs.int_val)) {
        const int t1 = alloc.PeekFresh(0);
        const int t2 = p0.has_value() ? *p0 : alloc.PeekFresh(1);
        std::vector<int> used_phantoms;
        if (p0.has_value()) {
          used_phantoms.push_back(*p0);
        }
        const RtlExpr t1_reg = RtlExpr::MakeReg(pm, t1);
        const RtlExpr t2_reg = RtlExpr::MakeReg(pm, t2);
        out->push_back(SplitCandidate{
            .tier = 1,
            .kind = 21,
            .label = "mem_plus_large_int",
            .patterns =
                {
                    RtlExpr::MakeSet(t1_reg, rhs),
                    RtlExpr::MakeSet(t2_reg, RtlExpr::MakeBinary(RtlOp::kPlus, pm, base, t1_reg)),
                    make_i3(t2_reg),
                },
            .temp_pseudos = {t1, t2},
            .used_phantom_ptrs = std::move(used_phantoms),
        });
      } else if (rhs.int_val != -32768) {
        const int t1 = p0.has_value() ? *p0 : alloc.PeekFresh(0);
        std::vector<int> used_phantoms;
        if (p0.has_value()) {
          used_phantoms.push_back(*p0);
        }
        const RtlExpr t1_reg = RtlExpr::MakeReg(pm, t1);
        out->push_back(SplitCandidate{
            .tier = 2,
            .kind = 22,
            .label = "mem_plus_small_int",
            .patterns =
                {
                    RtlExpr::MakeSet(t1_reg, RtlExpr::MakeBinary(RtlOp::kPlus, pm, base, rhs)),
                    make_i3(t1_reg),
                },
            .temp_pseudos = {t1},
            .used_phantom_ptrs = std::move(used_phantoms),
        });
      }
    }
  };
  if (dst.op == RtlOp::kReg && src.op == RtlOp::kMem) {
    try_compound_mem_addr(src, /*is_store=*/false);
  } else if (dst.op == RtlOp::kMem && !IsSideEffectsP(src)) {
    try_compound_mem_addr(dst, /*is_store=*/true);
  }
}

// Authentic 3-insn GCC `alloca` 8-byte alignment fold (`((sp + C + 7) >> 3) << 3 -> sp + C`).
// Exposed as a Tier-2 choice (`alt == 0` unsplit, `alt == 1` expanded) decoupled from
// `pointer_regnos`, preferring a phantom pointer pseudo when available and falling back to
// fresh temporaries when the pool is empty. Gated on `ModeBitSize(m) <= 32`
// (`combine.c:6825-6828`: 32-bit `HOST_BITS_PER_WIDE_INT`).
void AddAllocaAlignSplit(const RtlExpr& dst, const RtlExpr& src, const SplitTempAllocator& alloc,
                         std::vector<SplitCandidate>* out) {
  if (!dst.IsPseudoReg() || dst.mode != RtlMachineMode::kSi || ModeBitSize(dst.mode) > 32) {
    return;
  }
  if (src.op != RtlOp::kPlus || src.children.size() != 2 || !IsStackPointerReg(src.children[0]) ||
      src.children[1].op != RtlOp::kConstInt) {
    return;
  }
  const int64_t offset = src.children[1].int_val;
  if ((offset & 7) != 0 || offset < -32768 || offset > 32760) {
    return;
  }
  const std::optional<int> p0 = alloc.PeekPhantom(0);
  const int t0 = p0.has_value() ? *p0 : alloc.PeekFresh(0);
  const int t1 = p0.has_value() ? alloc.PeekFresh(0) : alloc.PeekFresh(1);
  std::vector<int> used_phantoms;
  if (p0.has_value()) {
    used_phantoms.push_back(*p0);
  }
  const RtlMachineMode m = dst.mode;
  const RtlExpr t0_reg = RtlExpr::MakeReg(m, t0);
  const RtlExpr t1_reg = RtlExpr::MakeReg(m, t1);
  out->push_back(SplitCandidate{
      .tier = 2,
      .kind = 25,
      .label = "alloca_sp_align8_fold",
      .patterns =
          {
              RtlExpr::MakeSet(t0_reg, RtlExpr::MakeBinary(RtlOp::kPlus, m, src.children[0],
                                                           RtlExpr::MakeConstInt(offset + 7))),
              RtlExpr::MakeSet(t1_reg, RtlExpr::MakeBinary(RtlOp::kLshiftrt, m, t0_reg,
                                                           RtlExpr::MakeConstInt(3))),
              RtlExpr::MakeSet(
                  dst, RtlExpr::MakeBinary(RtlOp::kAshift, m, t1_reg, RtlExpr::MakeConstInt(3))),
          },
      .temp_pseudos = {t0, t1},
      .used_phantom_ptrs = std::move(used_phantoms),
  });
}

// Families 3 (`TARGET_64BIT`), 4a (`float(mem)`), & 5 (`fmadd`/`mad`).
void AddTarget64AndFpSplits(const RtlExpr& dst, const RtlExpr& src, const CombineTargetConfig& cfg,
                            const SplitTempAllocator& alloc, std::vector<SplitCandidate>* out) {
  // Family 3: `TARGET_64BIT` combiner-only idioms (`mips.md:558, 782, 2047-2148`).
  if (cfg.target_64bit && dst.op == RtlOp::kReg) {
    if (dst.mode == RtlMachineMode::kDi && src.op == RtlOp::kSignExtend &&
        src.children.size() == 1 &&
        (src.children[0].op == RtlOp::kPlus || src.children[0].op == RtlOp::kMinus) &&
        src.children[0].mode == RtlMachineMode::kSi) {
      // Verbatim `mips.md:2276-2304`: `extendsidi2_internal` accepts only
      // `memory_operand`, whereas register `extendsidi2` expands into
      // `ashift:DI (subreg:DI reg:SI 0) 32` + `ashiftrt:DI 32`. Emit that exact
      // 3-insn `recog`-valid sequence so `try_combine(i3, i2, i1)` folds it
      // back into `addsi3_internal_2`/`subsi3_internal_2`.
      const int t1 = alloc.PeekFresh(0);
      const int t2 = alloc.PeekFresh(1);
      const RtlExpr t1_reg = RtlExpr::MakeReg(RtlMachineMode::kSi, t1);
      const RtlExpr t2_reg = RtlExpr::MakeReg(RtlMachineMode::kDi, t2);
      out->push_back(SplitCandidate{
          .tier = 1,
          .kind = 30,
          .label = "addsubsi3_internal_2",
          .patterns =
              {
                  RtlExpr::MakeSet(t1_reg, src.children[0]),
                  RtlExpr::MakeSet(t2_reg, RtlExpr::MakeBinary(
                                               RtlOp::kAshift, RtlMachineMode::kDi,
                                               RtlExpr::MakeSubreg(RtlMachineMode::kDi, t1_reg, 0),
                                               RtlExpr::MakeConstInt(32))),
                  RtlExpr::MakeSet(dst, RtlExpr::MakeBinary(RtlOp::kAshiftrt, RtlMachineMode::kDi,
                                                            t2_reg, RtlExpr::MakeConstInt(32))),
              },
          .temp_pseudos = {t1, t2},
      });
    } else if (dst.mode == RtlMachineMode::kSi && src.op == RtlOp::kTruncate &&
               src.children.size() == 1 &&
               (src.children[0].op == RtlOp::kAshift || src.children[0].op == RtlOp::kAshiftrt ||
                src.children[0].op == RtlOp::kLshiftrt) &&
               src.children[0].mode == RtlMachineMode::kDi) {
      const int t1 = alloc.PeekFresh(0);
      const RtlExpr t1_reg = RtlExpr::MakeReg(RtlMachineMode::kDi, t1);
      out->push_back(SplitCandidate{
          .tier = 1,
          .kind = 31,
          .label = "truncate_shift_di",
          .patterns =
              {
                  RtlExpr::MakeSet(t1_reg, src.children[0]),
                  RtlExpr::MakeSet(
                      dst, RtlExpr::MakeUnary(RtlOp::kTruncate, RtlMachineMode::kSi, t1_reg)),
              },
          .temp_pseudos = {t1},
      });
    } else if (src.op == RtlOp::kZeroExtend && src.children.size() == 1 &&
               src.children[0].op == RtlOp::kTruncate && src.children[0].children.size() == 1) {
      const RtlMachineMode nm = src.children[0].mode;
      const int t1 = alloc.PeekFresh(0);
      const RtlExpr t1_reg = RtlExpr::MakeReg(nm, t1);
      out->push_back(SplitCandidate{
          .tier = 1,
          .kind = 32,
          .label = "zero_extend_truncate",
          .patterns =
              {
                  RtlExpr::MakeSet(t1_reg, src.children[0]),
                  RtlExpr::MakeSet(dst, RtlExpr::MakeUnary(RtlOp::kZeroExtend, dst.mode, t1_reg)),
              },
          .temp_pseudos = {t1},
      });
    }
  }

  // Family 4a: `float(mem)` (`mips.md:2595-2660`), Tier-1.
  if (dst.op == RtlOp::kReg && src.op == RtlOp::kFloat && src.children.size() == 1 &&
      src.children[0].op == RtlOp::kMem && !src.children[0].flags.volatil &&
      (dst.mode == RtlMachineMode::kSf || dst.mode == RtlMachineMode::kDf)) {
    const RtlMachineMode im = src.children[0].mode;
    if (im == RtlMachineMode::kSi || (im == RtlMachineMode::kDi && cfg.target_64bit)) {
      const int t1 = alloc.PeekFresh(0);
      const RtlExpr t1_reg = RtlExpr::MakeReg(im, t1);
      // Mirrors `config/mips/mips.md:2595-2660` (`float{si,di}{sf,df}2`) +
      // `toplev.c:3020-3030`: `float` directly accepts `memory_operand` without
      // `force_not_mem`, so keep `tier = 2` when `!cfg.mips_cfg.runs_sched1`.
      out->push_back(SplitCandidate{
          .tier = cfg.mips_cfg.runs_sched1 ? 1 : 2,
          .kind = 40,
          .label = "float_mem",
          .patterns =
              {
                  RtlExpr::MakeSet(t1_reg, src.children[0]),
                  RtlExpr::MakeSet(dst, RtlExpr::MakeUnary(RtlOp::kFloat, dst.mode, t1_reg)),
              },
          .temp_pseudos = {t1},
      });
    }
  }

  // Family 5: MIPS4 FP `madd`/`msub`/`nmadd`/`nmsub` (`mips.md:1155-1242`), Tier-1.
  // (R4650 `TARGET_MAD` `PARALLEL` insns are handled in `EnumerateInsnSplitCandidates`.)
  if (dst.op == RtlOp::kReg) {
    const bool fp_fmadd = cfg.mips_isa >= 4 && cfg.target_hard_float &&
                          (dst.mode == RtlMachineMode::kSf || dst.mode == RtlMachineMode::kDf);
    if (fp_fmadd && (src.op == RtlOp::kPlus || src.op == RtlOp::kMinus) &&
        src.children.size() == 2 && src.children[0].op == RtlOp::kMult) {
      const int t1 = alloc.PeekFresh(0);
      const RtlExpr t1_reg = RtlExpr::MakeReg(dst.mode, t1);
      out->push_back(SplitCandidate{
          .tier = 1,
          .kind = 50,
          .label = "fmadd_split",
          .patterns =
              {
                  RtlExpr::MakeSet(t1_reg, src.children[0]),
                  RtlExpr::MakeSet(dst,
                                   RtlExpr::MakeBinary(src.op, dst.mode, t1_reg, src.children[1])),
              },
          .temp_pseudos = {t1},
      });
    } else if (fp_fmadd && src.op == RtlOp::kMinus && src.children.size() == 2 &&
               src.children[1].op == RtlOp::kMult) {
      // MIPS4 `nmsub.s`/`nmsub.d` (`mips.md:1222-1242`): `a - b * c`.
      const int t1 = alloc.PeekFresh(0);
      const RtlExpr t1_reg = RtlExpr::MakeReg(dst.mode, t1);
      out->push_back(SplitCandidate{
          .tier = 1,
          .kind = 52,
          .label = "nmsub_split",
          .patterns =
              {
                  RtlExpr::MakeSet(t1_reg, src.children[1]),
                  RtlExpr::MakeSet(
                      dst, RtlExpr::MakeBinary(RtlOp::kMinus, dst.mode, src.children[0], t1_reg)),
              },
          .temp_pseudos = {t1},
      });
    } else if (fp_fmadd && src.op == RtlOp::kNeg && src.children.size() == 1 &&
               src.children[0].op == RtlOp::kPlus && src.children[0].children.size() == 2 &&
               src.children[0].children[0].op == RtlOp::kMult) {
      const int t1 = alloc.PeekFresh(0);
      const int t2 = alloc.PeekFresh(1);
      const RtlExpr t1_reg = RtlExpr::MakeReg(dst.mode, t1);
      const RtlExpr t2_reg = RtlExpr::MakeReg(dst.mode, t2);
      const RtlExpr& pm = src.children[0];
      out->push_back(SplitCandidate{
          .tier = 1,
          .kind = 51,
          .label = "nfmadd_split",
          .patterns =
              {
                  RtlExpr::MakeSet(t1_reg, pm.children[0]),
                  RtlExpr::MakeSet(t2_reg,
                                   RtlExpr::MakeBinary(pm.op, dst.mode, t1_reg, pm.children[1])),
                  RtlExpr::MakeSet(dst, RtlExpr::MakeUnary(RtlOp::kNeg, dst.mode, t2_reg)),
              },
          .temp_pseudos = {t1, t2},
      });
    }
  }
}

// Family 6 (SCC compare constant folds) & Family 7 (Tier-2 branch/algebraic folds).
void AddSccAndTier2Splits(const RtlExpr& dst, const RtlExpr& src, const CombineValueState& state,
                          const CombineTargetConfig& cfg, const SplitTempAllocator& alloc,
                          std::vector<SplitCandidate>* out) {
  // Family 6: SCC comparison constant folds (`mips.md:4880-5506`).
  if (dst.op == RtlOp::kReg &&
      (dst.mode == RtlMachineMode::kSi || (dst.mode == RtlMachineMode::kDi && cfg.target_64bit)) &&
      src.children.size() == 2 && src.children[0].op == RtlOp::kReg &&
      src.children[1].op == RtlOp::kConstInt) {
    const RtlMachineMode m = dst.mode;
    const RtlExpr& r = src.children[0];
    const int64_t c = src.children[1].int_val;
    if (src.op == RtlOp::kLe && c >= 0 && c < 32767) {
      bool ok = true;
      if (c == 0 && ModeBitSize(m) <= 32) {
        const UHostWideInt sign_bit = UHostWideInt{1} << (ModeBitSize(m) - 1);
        ok = (state.NonzeroBits(r, m, cfg) & sign_bit) != 0;
      }
      if (ok) {
        const int t1 = alloc.PeekFresh(0);
        const RtlExpr t1_reg = RtlExpr::MakeReg(m, t1);
        out->push_back(SplitCandidate{
            .tier = 1,
            .kind = 60,
            .label = "sle_const",
            .patterns =
                {
                    RtlExpr::MakeSet(t1_reg, RtlExpr::MakeConstInt(c + 1)),
                    RtlExpr::MakeSet(dst, RtlExpr::MakeBinary(RtlOp::kLt, m, r, t1_reg)),
                },
            .temp_pseudos = {t1},
        });
      }
    } else if (src.op == RtlOp::kLeu && c >= 1 && c < 32767) {
      const int t1 = alloc.PeekFresh(0);
      const RtlExpr t1_reg = RtlExpr::MakeReg(m, t1);
      out->push_back(SplitCandidate{
          .tier = 1,
          .kind = 61,
          .label = "sleu_const",
          .patterns =
              {
                  RtlExpr::MakeSet(t1_reg, RtlExpr::MakeConstInt(c + 1)),
                  RtlExpr::MakeSet(dst, RtlExpr::MakeBinary(RtlOp::kLtu, m, r, t1_reg)),
              },
          .temp_pseudos = {t1},
      });
    } else if ((src.op == RtlOp::kEq || src.op == RtlOp::kNe) && c == 0) {
      bool safe = true;
      if (ModeBitSize(m) <= 32) {
        if (state.NonzeroBits(r, m, cfg) == 1U ||
            state.NumSignBitCopies(r, m, cfg) == ModeBitSize(m)) {
          safe = false;
        }
      }
      if (safe) {
        const int t1 = alloc.PeekFresh(0);
        const RtlExpr t1_reg = RtlExpr::MakeReg(m, t1);
        if (src.op == RtlOp::kEq) {
          out->push_back(SplitCandidate{
              .tier = 2,
              .kind = 62,
              .label = "seq_zero_ltu1",
              .patterns =
                  {
                      RtlExpr::MakeSet(t1_reg, RtlExpr::MakeConstInt(1)),
                      RtlExpr::MakeSet(dst, RtlExpr::MakeBinary(RtlOp::kLtu, m, r, t1_reg)),
                  },
              .temp_pseudos = {t1},
          });
          out->push_back(SplitCandidate{
              .tier = 2,
              .kind = 63,
              .label = "seq_zero_xor1",
              .patterns =
                  {
                      RtlExpr::MakeSet(
                          t1_reg, RtlExpr::MakeBinary(RtlOp::kNe, m, r, RtlExpr::MakeConstInt(0))),
                      RtlExpr::MakeSet(dst, RtlExpr::MakeBinary(RtlOp::kXor, m, t1_reg,
                                                                RtlExpr::MakeConstInt(1))),
                  },
              .temp_pseudos = {t1},
          });
        } else {
          out->push_back(SplitCandidate{
              .tier = 2,
              .kind = 64,
              .label = "sne_zero_xor1",
              .patterns =
                  {
                      RtlExpr::MakeSet(
                          t1_reg, RtlExpr::MakeBinary(RtlOp::kEq, m, r, RtlExpr::MakeConstInt(0))),
                      RtlExpr::MakeSet(dst, RtlExpr::MakeBinary(RtlOp::kXor, m, t1_reg,
                                                                RtlExpr::MakeConstInt(1))),
                  },
              .temp_pseudos = {t1},
          });
        }
      }
    }
  }

  // Family 7: Tier-2 Branch & Algebraic Folds (unsplit at `alt == 0`).
  if (dst.op == RtlOp::kPc && src.op == RtlOp::kIfThenElse && src.children.size() == 3) {
    const RtlExpr& cond = src.children[0];
    if (cond.children.size() == 2 && (cond.mode == RtlMachineMode::kSi ||
                                      (cond.mode == RtlMachineMode::kDi && cfg.target_64bit))) {
      const RtlMachineMode cm = cond.mode;
      const int t1 = alloc.PeekFresh(0);
      const RtlExpr t1_reg = RtlExpr::MakeReg(cm, t1);
      if ((cond.op == RtlOp::kEq || cond.op == RtlOp::kNe) && cond.children[0].op == RtlOp::kReg &&
          cond.children[1].op == RtlOp::kReg) {
        RtlExpr new_ite = src;
        new_ite.children[0] = RtlExpr::MakeBinary(cond.op, cm, t1_reg, RtlExpr::MakeConstInt(0));
        out->push_back(SplitCandidate{
            .tier = 2,
            .kind = 70,
            .label = "branch_equality_xor",
            .patterns =
                {
                    RtlExpr::MakeSet(t1_reg, RtlExpr::MakeBinary(RtlOp::kXor, cm, cond.children[0],
                                                                 cond.children[1])),
                    RtlExpr::MakeSet(dst, std::move(new_ite)),
                },
            .temp_pseudos = {t1},
        });
      } else if (cond.IsComparison() && cond.children[0].op == RtlOp::kReg &&
                 cond.children[1].op == RtlOp::kConstInt && cond.children[1].int_val == 0) {
        RtlExpr new_ite = src;
        new_ite.children[0] = RtlExpr::MakeBinary(RtlOp::kNe, cm, t1_reg, RtlExpr::MakeConstInt(0));
        out->push_back(SplitCandidate{
            .tier = 2,
            .kind = 71,
            .label = "branch_zero_scc",
            .patterns =
                {
                    RtlExpr::MakeSet(t1_reg, cond),
                    RtlExpr::MakeSet(dst, std::move(new_ite)),
                },
            .temp_pseudos = {t1},
        });
      }
    }
  } else if (dst.op == RtlOp::kReg && (dst.mode == RtlMachineMode::kSi ||
                                       (dst.mode == RtlMachineMode::kDi && cfg.target_64bit))) {
    const RtlMachineMode m = dst.mode;
    const int t1 = alloc.PeekFresh(0);
    const RtlExpr t1_reg = RtlExpr::MakeReg(m, t1);
    if (src.op == RtlOp::kNeg && src.children.size() == 1 && src.children[0].op == RtlOp::kReg) {
      out->push_back(SplitCandidate{
          .tier = 2,
          .kind = 72,
          .label = "neg_plus_not",
          .patterns =
              {
                  RtlExpr::MakeSet(t1_reg, RtlExpr::MakeBinary(RtlOp::kPlus, m, src.children[0],
                                                               RtlExpr::MakeConstInt(-1))),
                  RtlExpr::MakeSet(dst, RtlExpr::MakeUnary(RtlOp::kNot, m, t1_reg)),
              },
          .temp_pseudos = {t1},
      });
    } else if (src.op == RtlOp::kNot && src.children.size() == 1 &&
               src.children[0].op == RtlOp::kReg) {
      if (ModeBitSize(m) > 32 || (state.NonzeroBits(src.children[0], m, cfg) & 1U) != 0) {
        out->push_back(SplitCandidate{
            .tier = 2,
            .kind = 73,
            .label = "one_cmpl_plus_neg",
            .patterns =
                {
                    RtlExpr::MakeSet(t1_reg, RtlExpr::MakeBinary(RtlOp::kPlus, m, src.children[0],
                                                                 RtlExpr::MakeConstInt(1))),
                    RtlExpr::MakeSet(dst, RtlExpr::MakeUnary(RtlOp::kNeg, m, t1_reg)),
                },
            .temp_pseudos = {t1},
        });
      }
    } else if ((src.op == RtlOp::kAshift || src.op == RtlOp::kLshiftrt ||
                src.op == RtlOp::kAshiftrt) &&
               src.children.size() == 2 && src.children[0].op == RtlOp::kReg &&
               src.children[1].op == RtlOp::kConstInt && src.children[1].int_val >= 2 &&
               src.children[1].int_val < ModeBitSize(m)) {
      out->push_back(SplitCandidate{
          .tier = 2,
          .kind = 74,
          .label = "const_shift_split",
          .patterns =
              {
                  RtlExpr::MakeSet(t1_reg, RtlExpr::MakeBinary(src.op, m, src.children[0],
                                                               RtlExpr::MakeConstInt(1))),
                  RtlExpr::MakeSet(
                      dst, RtlExpr::MakeBinary(src.op, m, t1_reg,
                                               RtlExpr::MakeConstInt(src.children[1].int_val - 1))),
              },
          .temp_pseudos = {t1},
      });
    } else if (src.op == RtlOp::kZeroExtend && src.children.size() == 1 &&
               src.children[0].op == RtlOp::kSubreg && src.children[0].children.size() == 1 &&
               src.children[0].children[0].op == RtlOp::kReg &&
               (src.children[0].mode == RtlMachineMode::kQi ||
                src.children[0].mode == RtlMachineMode::kHi)) {
      const UHostWideInt mask = (src.children[0].mode == RtlMachineMode::kQi) ? 255U : 65535U;
      const RtlExpr& r = src.children[0].children[0];
      if (r.mode == m && (ModeBitSize(m) > 32 || (state.NonzeroBits(r, m, cfg) & ~mask) != 0)) {
        out->push_back(SplitCandidate{
            .tier = 2,
            .kind = 75,
            .label = "zext_subreg_and",
            .patterns =
                {
                    RtlExpr::MakeSet(t1_reg, r),
                    RtlExpr::MakeSet(dst, RtlExpr::MakeBinary(
                                              RtlOp::kAnd, m, t1_reg,
                                              RtlExpr::MakeConstInt(static_cast<int64_t>(mask)))),
                },
            .temp_pseudos = {t1},
        });
      }
    } else if ((src.op == RtlOp::kPlus || src.op == RtlOp::kIor || src.op == RtlOp::kXor ||
                src.op == RtlOp::kAnd) &&
               src.children.size() == 2 && src.children[0].op == RtlOp::kReg &&
               src.children[1].op == RtlOp::kConstInt && src.children[1].int_val != 0) {
      bool ok = true;
      if (src.op == RtlOp::kPlus && ModeBitSize(m) <= 32) {
        const UHostWideInt nz = state.NonzeroBits(src.children[0], m, cfg);
        const UHostWideInt c =
            static_cast<UHostWideInt>(static_cast<HostWideInt>(src.children[1].int_val));
        ok = (nz & c) != 0;
      }
      if (ok) {
        out->push_back(SplitCandidate{
            .tier = 2,
            .kind = 76,
            .label = "imm_operand_const_split",
            .patterns =
                {
                    RtlExpr::MakeSet(t1_reg, src.children[1]),
                    RtlExpr::MakeSet(dst, RtlExpr::MakeBinary(src.op, m, src.children[0], t1_reg)),
                },
            .temp_pseudos = {t1},
        });
      }
    }
  }
}

// Mirrors `combine.c:724-732, 2345`: in `kGranularPass`, emitting
// `newi2pat = (set r_zero 0)` on a multi-set cross-block pseudo records
// `reg_sign_bit_copies[r_zero] = 32` for the remainder of the pass.
bool MultiDefZeroRegHasSignBitSensitiveUse(const CombineAnalysisContext& ctx,
                                           const RtlExpr& r_zero_reg,
                                           const std::vector<ParsedBlockInsn>* def_block) {
  auto is_sensitive = [](const RtlExpr& pat) {
    bool found = false;
    pat.Visit([&](const RtlExpr& n) {
      if (found) return;
      const RtlOp o = n.op;
      if (o == RtlOp::kAshiftrt || o == RtlOp::kLshiftrt || o == RtlOp::kSignExtend ||
          o == RtlOp::kZeroExtend) {
        found = true;
      }
    });
    return found;
  };
  bool set_other = false, sens = false;
  const int rz = r_zero_reg.RegNo();
  for (const auto& blk : ctx.parsed_blocks) {
    if (&blk == def_block) continue;
    absl::btree_set<int> tainted = {rz};
    for (const ParsedBlockInsn& slot : blk) {
      if (slot.is_loop_note) continue;
      const RtlExpr& pat = slot.pn.pattern;
      if (RegSetP(r_zero_reg, pat, ctx.cfg)) set_other = true;
      const RtlExpr& rhs = (pat.IsSet() && pat.children.size() == 2) ? pat.SetSrc() : pat;
      bool reads = false;
      rhs.Visit(
          [&](const RtlExpr& n) { reads |= (n.IsPseudoReg() && tainted.contains(n.RegNo())); });
      if (reads) {
        if (is_sensitive(rhs)) sens = true;
        if (pat.IsSet() && pat.children.size() == 2 && pat.SetDest().IsPseudoReg()) {
          tainted.insert(pat.SetDest().RegNo());
        }
      } else if (pat.IsSet() && pat.children.size() == 2 && pat.SetDest().IsPseudoReg()) {
        tainted.erase(pat.SetDest().RegNo());
      }
    }
  }
  return set_other && sens;
}

// Mirrors `combine.c:1994-2022, 2306` + `regclass.c:253, 931` + `reload1.c:2331`:
// when a conditional zero-comparison branch follows an earlier live
// `(set (reg r_zero) (const_int 0))` in the same block, GCC's `stmt.c` + `cse`
// emits `i2: (set t1 (lt/ltu r_zero X))` + `i3: (if_then_else (eq/ne t1 0))`
// which 3-insn `try_combine(i3, i2, i1)` folds with `newi2pat = (set r_zero 0)`
// (`added_sets_1 == 1`). Because `newi2pat != 0`, `combine.c:2306` leaves
// `reg_n_refs[t1] = 2` (causing `reload1.c:2331` to allocate an unused stack
// slot for `t1`), while `flow.c` authentically credits `r_zero` with `+loop_depth`
// references. Emit Tier-1 candidates whenever a phantom spill slot needs
// materialization or `r_zero` has a Stage-4 ref deficit backed by an unaccessed
// top frame slot.
void AddBranchZeroSccWithZeroInitSplits(size_t b, size_t k,
                                        const std::vector<ParsedBlockInsn>& parsed,
                                        const CombineAnalysisContext& ctx,
                                        const SplitTempAllocator& alloc,
                                        std::vector<SplitCandidate>* out) {
  if (k == 0 || k >= parsed.size() || !CanSplitInstruction(parsed[k])) {
    return;
  }
  const RtlExpr& pat = parsed[k].pn.pattern;
  if (!pat.IsSet() || pat.SetDest().op != RtlOp::kPc || pat.SetSrc().op != RtlOp::kIfThenElse ||
      pat.SetSrc().children.size() != 3) {
    return;
  }
  const RtlExpr& src = pat.SetSrc();
  const RtlExpr& cond = src.children[0];
  if (!cond.IsComparison() || cond.children.size() != 2 || cond.children[0].op != RtlOp::kReg ||
      cond.children[1].op != RtlOp::kConstInt || cond.children[1].int_val != 0) {
    return;
  }
  const RtlMachineMode cm = cond.mode;
  if (cm != RtlMachineMode::kSi && !(cm == RtlMachineMode::kDi && ctx.cfg.target_64bit)) {
    return;
  }
  RtlOp i2_cmp_op = RtlOp::kLt;
  bool rzero_on_lhs = true;
  RtlOp i3_branch_op = RtlOp::kEq;
  switch (cond.op) {
    case RtlOp::kLe:
      i2_cmp_op = RtlOp::kLt;
      rzero_on_lhs = true;
      i3_branch_op = RtlOp::kEq;
      break;
    case RtlOp::kGt:
      i2_cmp_op = RtlOp::kLt;
      rzero_on_lhs = true;
      i3_branch_op = RtlOp::kNe;
      break;
    case RtlOp::kLt:
      i2_cmp_op = RtlOp::kLt;
      rzero_on_lhs = false;
      i3_branch_op = RtlOp::kNe;
      break;
    case RtlOp::kGe:
      i2_cmp_op = RtlOp::kLt;
      rzero_on_lhs = false;
      i3_branch_op = RtlOp::kEq;
      break;
    case RtlOp::kEq:
    case RtlOp::kLeu:
      i2_cmp_op = RtlOp::kLtu;
      rzero_on_lhs = true;
      i3_branch_op = RtlOp::kEq;
      break;
    case RtlOp::kNe:
    case RtlOp::kGtu:
      i2_cmp_op = RtlOp::kLtu;
      rzero_on_lhs = true;
      i3_branch_op = RtlOp::kNe;
      break;
    default:
      return;
  }

  // Mirrors `reload1.c:2352`: `alter_reg` passes `align = -1`
  // (`BIGGEST_ALIGNMENT` = 8 bytes on MIPS) to `assign_stack_local`, so every
  // fresh `combine`-eliminated `t1` consumes an 8-byte aligned frame slot.
  const int slot_bytes = 8;
  std::optional<HeadUseSpillAnchor> use_anchor;
  if (const auto ait = ctx.head_use_spill_anchor_by_block.find(b);
      ait != ctx.head_use_spill_anchor_by_block.end() && ait->second.mode == cm &&
      ait->second.insn_idx < k) {
    use_anchor = ait->second;
  }
  const std::optional<int> p_spill =
      use_anchor.has_value() ? std::nullopt : alloc.PeekSpillPhantom(0);
  const bool can_use_fresh = !use_anchor.has_value() && !p_spill.has_value() &&
                             alloc.remaining_unaccessed_frame_bytes >= slot_bytes;
  if (!use_anchor.has_value() && !p_spill.has_value() && !can_use_fresh) {
    return;
  }

  const RtlExpr& cmp_reg = cond.children[0];
  const bool cmp_reg_dies_at_k = std::any_of(
      parsed[k].pn.reg_notes.begin(), parsed[k].pn.reg_notes.end(), [&](const RtlRegNote& note) {
        return note.kind == RtlMachineMode::kRegDead && note.datum.op == RtlOp::kReg &&
               note.datum.RegNo() == cmp_reg.RegNo();
      });

  auto is_compared_in_other_block = [&](int r_zero) -> bool {
    for (size_t ob = 0; ob < ctx.parsed_blocks.size(); ++ob) {
      if (ob == b) continue;
      for (const ParsedBlockInsn& slot : ctx.parsed_blocks[ob]) {
        if (slot.is_loop_note) continue;
        bool hit = false;
        slot.pn.pattern.Visit([&](const RtlExpr& n) {
          if (hit || !n.IsComparison() || n.children.size() != 2) return;
          if ((n.children[0].IsPseudoReg() && n.children[0].RegNo() == r_zero) ||
              (n.children[1].IsPseudoReg() && n.children[1].RegNo() == r_zero)) {
            hit = true;
          }
        });
        if (hit) return true;
      }
    }
    return false;
  };

  struct ZeroInitCand {
    int deficit = 0;
    bool is_loop_iv = false;
    size_t p1 = 0;
    RtlExpr r_zero_reg;
  };
  std::vector<ZeroInitCand> zero_cands;
  for (size_t rev = k; rev > 0; --rev) {
    const size_t p1 = rev - 1;
    if (parsed[p1].is_loop_note) {
      continue;
    }
    const RtlExpr& p1_pat = parsed[p1].pn.pattern;
    if (p1_pat.IsCallPattern() || IsVolatileInsnP(p1_pat)) {
      break;
    }
    if (!p1_pat.IsSet() || !p1_pat.SetDest().IsPseudoReg() || p1_pat.SetDest().mode != cm ||
        p1_pat.SetSrc().op != RtlOp::kConstInt || p1_pat.SetSrc().int_val != 0 ||
        !parsed[p1].pn.reg_notes.empty()) {
      continue;
    }
    const int r_zero = p1_pat.SetDest().RegNo();
    if (r_zero < kMipsFirstUserPseudoRegister || r_zero == cmp_reg.RegNo()) {
      continue;
    }
    const auto dit = ctx.ref_deficit_by_pseudo.find(r_zero);
    const int deficit = (dit != ctx.ref_deficit_by_pseudo.end()) ? dit->second : 0;
    if (!use_anchor.has_value() && !p_spill.has_value() && deficit <= 0) {
      continue;
    }
    const RtlExpr r_zero_reg = p1_pat.SetDest();
    bool intervening_ok = true;
    for (size_t mid = p1 + 1; mid < k; ++mid) {
      if (parsed[mid].is_loop_note) {
        continue;
      }
      const RtlExpr& mp = parsed[mid].pn.pattern;
      if (RegReferencedP(r_zero_reg, mp, ctx.cfg) || RegSetP(r_zero_reg, mp, ctx.cfg) ||
          RegSetP(cmp_reg, mp, ctx.cfg) ||
          (cmp_reg_dies_at_k && RegReferencedP(cmp_reg, mp, ctx.cfg))) {
        intervening_ok = false;
        break;
      }
    }
    if (!intervening_ok) {
      continue;
    }
    if (!use_anchor.has_value() &&
        MultiDefZeroRegHasSignBitSensitiveUse(ctx, r_zero_reg, &parsed)) {
      continue;
    }
    zero_cands.push_back(ZeroInitCand{.deficit = deficit,
                                      .is_loop_iv = is_compared_in_other_block(r_zero),
                                      .p1 = p1,
                                      .r_zero_reg = r_zero_reg});
  }
  if (zero_cands.empty()) {
    return;
  }
  std::sort(zero_cands.begin(), zero_cands.end(), [](const ZeroInitCand& a, const ZeroInitCand& b) {
    if (a.deficit != b.deficit) {
      return a.deficit > b.deficit;
    }
    if (a.is_loop_iv != b.is_loop_iv) {
      return a.is_loop_iv;
    }
    return a.p1 > b.p1;
  });

  constexpr size_t kMaxZeroInitCands = 3;
  const int t1 = use_anchor.has_value() ? use_anchor->regno
                                        : (p_spill.has_value() ? *p_spill : alloc.PeekFresh(0));
  const RtlExpr t1_reg = RtlExpr::MakeReg(cm, t1);
  for (size_t ci = 0; ci < std::min(zero_cands.size(), kMaxZeroInitCands); ++ci) {
    const ZeroInitCand& zc = zero_cands[ci];
    const RtlExpr i2_pat = RtlExpr::MakeSet(
        t1_reg, RtlExpr::MakeBinary(i2_cmp_op, cm, rzero_on_lhs ? zc.r_zero_reg : cmp_reg,
                                    rzero_on_lhs ? cmp_reg : zc.r_zero_reg));
    RtlExpr new_ite = src;
    new_ite.children[0] = RtlExpr::MakeBinary(i3_branch_op, cm, t1_reg, RtlExpr::MakeConstInt(0));
    const RtlExpr i3_pat = RtlExpr::MakeSet(pat.SetDest(), std::move(new_ite));
    if (!IsDirectlyRecognizableInsn(i2_pat, ctx.cfg) ||
        !IsDirectlyRecognizableInsn(i3_pat, ctx.cfg)) {
      continue;
    }
    SplitCandidate cand;
    cand.tier = 1;
    cand.kind = 76;
    cand.label = "branch_zero_scc_zero_reg";
    cand.patterns = {i2_pat, i3_pat};
    cand.temp_pseudos = {t1};
    if (use_anchor.has_value()) {
      cand.drop_insn_indices.push_back(use_anchor->insn_idx);
    } else if (p_spill.has_value()) {
      cand.used_phantom_spills.push_back(*p_spill);
    } else {
      cand.frame_size_reduction_bytes = slot_bytes;
    }
    if (zc.p1 + 1 < k) {
      cand.hoist_first_after_idx = zc.p1;
    }
    out->push_back(std::move(cand));
  }
}

// Mirrors `combine.c:1898-1987, 2306, 10836-10846` (`SIGN_EXTEND` `PARALLEL`
// split with `added_sets_1 == 1`): un-combines `i2' = (set (reg:SI r_ext)
// (sign_extend:SI (mem:QI/HI addr)))` + `i3' = (set (reg:QI/HI r_sub)
// (subreg:QI/HI (reg:SI r_ext) 0))` backed by a head `(use (reg:SI t1))` spill
// anchor (or phantom/unaccessed 8-byte spill slot in B0) back into the 3-insn
// pre-combine sequence `(set r_sub mem)`, `(set t1 (ashift (subreg r_sub) S))`,
// `(set r_ext (ashiftrt t1 S))`.
void AddSignExtendMemSubwordCopySplits(size_t b, size_t k,
                                       const std::vector<ParsedBlockInsn>& parsed,
                                       const CombineAnalysisContext& ctx,
                                       const SplitTempAllocator& alloc,
                                       std::vector<SplitCandidate>* out) {
  if (ctx.cfg.target_64bit || k >= parsed.size() || !CanSplitInstruction(parsed[k])) {
    return;
  }
  const RtlExpr& pat = parsed[k].pn.pattern;
  if (!pat.IsSet() || pat.children.size() != 2 || !pat.SetDest().IsPseudoReg() ||
      pat.SetDest().mode != RtlMachineMode::kSi || pat.SetSrc().op != RtlOp::kSignExtend ||
      pat.SetSrc().mode != RtlMachineMode::kSi || pat.SetSrc().children.size() != 1 ||
      !pat.SetSrc().children[0].IsMem() || pat.SetSrc().children[0].flags.volatil) {
    return;
  }
  const RtlExpr& mem = pat.SetSrc().children[0];
  const RtlMachineMode sub_mode = mem.mode;
  if (sub_mode != RtlMachineMode::kQi && sub_mode != RtlMachineMode::kHi) {
    return;
  }
  const int r_ext = pat.SetDest().RegNo();
  if (r_ext < kMipsFirstUserPseudoRegister) {
    return;
  }
  size_t k2 = k + 1;
  while (k2 < parsed.size() && parsed[k2].is_loop_note) {
    ++k2;
  }
  if (k2 >= parsed.size() || !parsed[k2].pn.reg_notes.empty()) {
    return;
  }
  const RtlExpr& p2 = parsed[k2].pn.pattern;
  if (!p2.IsSet() || p2.children.size() != 2 || !p2.SetDest().IsPseudoReg() ||
      p2.SetDest().mode != sub_mode || p2.SetDest().RegNo() == r_ext ||
      p2.SetDest().RegNo() < kMipsFirstUserPseudoRegister || p2.SetSrc().op != RtlOp::kSubreg ||
      p2.SetSrc().mode != sub_mode || p2.SetSrc().int_val != 0 ||
      p2.SetSrc().children.size() != 1 || !p2.SetSrc().children[0].IsPseudoReg() ||
      p2.SetSrc().children[0].mode != RtlMachineMode::kSi ||
      p2.SetSrc().children[0].RegNo() != r_ext) {
    return;
  }
  std::optional<HeadUseSpillAnchor> use_anchor;
  if (const auto ait = ctx.head_use_spill_anchor_by_block.find(b);
      ait != ctx.head_use_spill_anchor_by_block.end() && ait->second.mode == RtlMachineMode::kSi &&
      ait->second.insn_idx < k) {
    use_anchor = ait->second;
  }
  constexpr int kSlotBytes = 8;
  const std::optional<int> p_spill =
      use_anchor.has_value() ? std::nullopt : alloc.PeekSpillPhantom(0);
  const bool can_use_fresh = !use_anchor.has_value() && !p_spill.has_value() && b == 0 &&
                             alloc.remaining_unaccessed_frame_bytes >= kSlotBytes;
  if (!use_anchor.has_value() && !p_spill.has_value() && !can_use_fresh) {
    return;
  }
  const int t1 = use_anchor.has_value() ? use_anchor->regno
                                        : (p_spill.has_value() ? *p_spill : alloc.PeekFresh(0));
  const int64_t shift_amt = (sub_mode == RtlMachineMode::kQi) ? 24 : 16;
  const RtlExpr r_sub_reg = p2.SetDest();
  const RtlExpr t1_reg = RtlExpr::MakeReg(RtlMachineMode::kSi, t1);
  const RtlExpr i1_pat = RtlExpr::MakeSet(r_sub_reg, mem);
  const RtlExpr i2_pat = RtlExpr::MakeSet(
      t1_reg, RtlExpr::MakeBinary(RtlOp::kAshift, RtlMachineMode::kSi,
                                  RtlExpr::MakeSubreg(RtlMachineMode::kSi, r_sub_reg, /*word=*/0),
                                  RtlExpr::MakeConstInt(shift_amt)));
  const RtlExpr i3_pat = RtlExpr::MakeSet(
      pat.SetDest(), RtlExpr::MakeBinary(RtlOp::kAshiftrt, RtlMachineMode::kSi, t1_reg,
                                         RtlExpr::MakeConstInt(shift_amt)));
  if (!IsDirectlyRecognizableInsn(i1_pat, ctx.cfg) ||
      !IsDirectlyRecognizableInsn(i2_pat, ctx.cfg) ||
      !IsDirectlyRecognizableInsn(i3_pat, ctx.cfg)) {
    return;
  }
  SplitCandidate cand;
  cand.tier = 1;
  cand.kind = 77;
  cand.label = "sign_extend_mem_subword_copy_added_sets_1";
  cand.patterns = {i1_pat, i2_pat, i3_pat};
  cand.temp_pseudos = {t1};
  cand.drop_insn_indices.push_back(k2);
  if (use_anchor.has_value()) {
    cand.drop_insn_indices.push_back(use_anchor->insn_idx);
  } else if (p_spill.has_value()) {
    cand.used_phantom_spills.push_back(*p_spill);
  } else {
    cand.frame_size_reduction_bytes = kSlotBytes;
  }
  out->push_back(std::move(cand));
}

// Mirrors `flow.c:2504-2554, 2652-2675` (`mark_used_regs`): scans `e` right-to-left
// and prepends `REG_DEAD` on first encounter of each dying register. Recording
// visits in right-to-left order directly yields the exact reverse of `flow.c`'s
// head-to-tail `REG_NOTES` list, i.e., the order produced by `combine.c:2196-2278`
// (`distribute_notes`) when `i2`'s `REG_DEAD` notes are reversed onto `i3`.
void CollectFlowMarkUsedRegOrder(const RtlExpr& e, const absl::btree_set<int>& dead_regnos,
                                 absl::btree_set<int>* seen, std::vector<int>* rtl_first_visits) {
  if (e.op == RtlOp::kReg && !e.IsArgPointerReg()) {
    const int r = e.RegNo();
    if (dead_regnos.contains(r) && seen->insert(r).second) {
      rtl_first_visits->push_back(r);
    }
    return;
  }
  for (size_t i = e.children.size(); i-- > 0;) {
    CollectFlowMarkUsedRegOrder(e.children[i], dead_regnos, seen, rtl_first_visits);
  }
}

// Mirrors `combine.c:2196-2278` (`distribute_notes`) + `flow.c:2504-2554,
// 2652-2675` (`mark_used_regs`) + `reload.c:1578-1605` (`find_output_reload`):
// when `combine` merges `i2 = (set t1 src)` (`REG_DEAD` in `flow.c` order) with
// `i3 = (set dst t1)`, `distribute_notes` walks `i2`'s `REG_NOTES` head-to-tail
// and prepends onto `i3`, reversing `REG_DEAD` notes on `(set dst src)`. Under
// `-O1` (where `sched1` does not rebuild `REG_DEAD` notes), `reload.c:1578`
// selects the first `REG_DEAD` register in `REG_NOTES`, so recovering the
// pre-combine `(set t1 src); (set dst t1)` pair restores both exact `flow.c`
// note order and downstream output-reload register selection.
void AddReversedRegDeadDestCopySplit(const ParsedBlockInsn& slot, const CombineAnalysisContext& ctx,
                                     const SplitTempAllocator& alloc,
                                     std::vector<SplitCandidate>* out) {
  if (!CanSplitInstruction(slot) || ctx.cfg.mips_cfg.runs_sched1) return;
  const RtlExpr& pat = slot.pn.pattern;
  if (!pat.IsSet() || pat.children.size() != 2) return;
  const RtlExpr& dst = pat.SetDest();
  const RtlExpr& src = pat.SetSrc();
  int dst_regno = -1;
  bool dst_needs_reload_or_hard = false;
  if (dst.op == RtlOp::kReg && !dst.IsArgPointerReg() && !dst.flags.integrated) {
    dst_regno = dst.RegNo();
    dst_needs_reload_or_hard = dst.IsHardReg() || ctx.spilled_pseudos.contains(dst_regno);
  } else if (dst.op == RtlOp::kSubreg && dst.children.size() == 1 &&
             dst.children[0].op == RtlOp::kReg && !dst.children[0].IsArgPointerReg() &&
             !dst.children[0].flags.integrated) {
    dst_regno = dst.children[0].RegNo();
    dst_needs_reload_or_hard = true;
  } else {
    return;
  }
  const bool valid_data_mode =
      (dst.mode == RtlMachineMode::kQi || dst.mode == RtlMachineMode::kHi ||
       dst.mode == RtlMachineMode::kSi || dst.mode == RtlMachineMode::kDi ||
       dst.mode == RtlMachineMode::kSf || dst.mode == RtlMachineMode::kDf);
  if (!dst_needs_reload_or_hard || !valid_data_mode) {
    return;
  }
  if (src.op == RtlOp::kReg || IsConstantDatum(src) ||
      (src.op == RtlOp::kSubreg && src.children.size() == 1 && src.children[0].op == RtlOp::kReg)) {
    return;
  }
  bool dst_mentioned_in_src = false;
  src.Visit([&](const RtlExpr& n) {
    if (n.op == RtlOp::kReg && !n.IsArgPointerReg() && n.RegNo() == dst_regno) {
      dst_mentioned_in_src = true;
    }
  });
  if (dst_mentioned_in_src) return;

  std::vector<int> actual_dead;
  absl::btree_set<int> dead_set;
  for (const RtlRegNote& note : slot.pn.reg_notes) {
    if (note.kind != RtlMachineMode::kRegDead) continue;
    if (note.datum.op != RtlOp::kReg || note.datum.IsArgPointerReg()) return;
    const int r = note.datum.RegNo();
    if (!dead_set.insert(r).second) return;
    actual_dead.push_back(r);
  }
  if (actual_dead.size() < 2) return;

  absl::btree_set<int> seen;
  std::vector<int> rtl_first_visits;
  CollectFlowMarkUsedRegOrder(src, dead_set, &seen, &rtl_first_visits);
  if (rtl_first_visits.size() != actual_dead.size() || actual_dead != rtl_first_visits) {
    return;
  }
  std::vector<int> flow_order(rtl_first_visits.rbegin(), rtl_first_visits.rend());
  if (actual_dead == flow_order) return;

  const int t1 = alloc.PeekFresh(0);
  const RtlExpr t1_reg = RtlExpr::MakeReg(dst.mode, t1);
  const RtlExpr i2_pat = RtlExpr::MakeSet(t1_reg, src);
  const RtlExpr i3_pat = RtlExpr::MakeSet(dst, t1_reg);
  if (!IsDirectlyRecognizableInsn(i2_pat, ctx.cfg) ||
      !IsDirectlyRecognizableInsn(i3_pat, ctx.cfg)) {
    return;
  }
  out->push_back(SplitCandidate{
      .tier = 1,
      .kind = 82,
      .label = "reversed_reg_dead_dest_copy_split",
      .patterns = {i2_pat, i3_pat},
      .temp_pseudos = {t1},
  });
}

// Mirrors `combine.c:56, 2306-2314` + `flow.c:2063-2067, 2501` +
// `local-alloc.c:1031-1064` + `toplev.c:3020-3030`: at `-O1`
// (`!runs_sched1`), when `combine` folds an in-place RMW
// `i2 = (set (reg:M p) src)` (`i2dest_in_i2src == 1`) into
// `i3 = (set dst (reg:M p))` `(REG_DEAD (reg:M p))`, `combine` deletes `i2`
// without decrementing `reg_n_refs[p]` or `reg_n_sets[p]`. When the
// post-`combine` sideband carries a `reg_n_refs[p]` surplus above textual
// occurrences and `p` is not call-crossing or a single-set
// `REG_EQUIV`/`MEM`/`CONST` candidate (which `flow.c` turning into
// `reg_n_sets == 2` would disqualify in `update_equiv_regs`), split back into
// `(set p src); (set dst p)` without bumping `reg_n_sets[p]` so `combine`
// replays bit-exact and `flow.c` authentically restores `reg_n_refs[p]`.
void AddCombineRefPreservingRmwSplit(const ParsedBlockInsn& slot, const CombineAnalysisContext& ctx,
                                     std::vector<SplitCandidate>* out) {
  if (!CanSplitInstruction(slot) || ctx.cfg.mips_cfg.runs_sched1 ||
      ctx.ref_deficit_by_pseudo.empty()) {
    return;
  }
  const RtlExpr& pat = slot.pn.pattern;
  if (!pat.IsSet() || pat.children.size() != 2) {
    return;
  }
  const RtlExpr& dst = pat.SetDest();
  const RtlExpr& src = pat.SetSrc();
  if (dst.mode == RtlMachineMode::kNone || src.op == RtlOp::kReg || IsConstantDatum(src) ||
      (src.op == RtlOp::kSubreg && src.children.size() == 1 && src.children[0].op == RtlOp::kReg)) {
    return;
  }
  absl::btree_set<int> emitted_pseudos;
  for (const RtlRegNote& note : slot.pn.reg_notes) {
    if (note.kind != RtlMachineMode::kRegDead || !note.datum.IsPseudoReg() ||
        note.datum.mode != dst.mode) {
      continue;
    }
    const int p = note.datum.RegNo();
    if (p < kMipsFirstUserPseudoRegister || !emitted_pseudos.insert(p).second ||
        ctx.call_crossing_pseudos.contains(p) || ctx.single_set_equiv_candidates.contains(p)) {
      continue;
    }
    const auto dit = ctx.ref_deficit_by_pseudo.find(p);
    if (dit == ctx.ref_deficit_by_pseudo.end() || dit->second <= 0) {
      continue;
    }
    const RtlExpr p_reg = RtlExpr::MakeReg(dst.mode, p);
    if (!RegReferencedP(p_reg, src, ctx.cfg) || RegReferencedP(p_reg, dst, ctx.cfg) ||
        RegSetP(p_reg, dst, ctx.cfg)) {
      continue;
    }
    const RtlExpr i2_pat = RtlExpr::MakeSet(p_reg, src);
    const RtlExpr i3_pat = RtlExpr::MakeSet(dst, p_reg);
    if (!IsDirectlyRecognizableInsn(i2_pat, ctx.cfg) ||
        !IsDirectlyRecognizableInsn(i3_pat, ctx.cfg)) {
      continue;
    }
    out->push_back(SplitCandidate{
        .tier = 1,
        .kind = 83,
        .label = "combine_ref_preserving_rmw_split",
        .patterns = {i2_pat, i3_pat},
    });
  }
}

// Enumerates MIPS `mips.md` Tier-1 & Tier-2 split candidates (`step38_design.md` §4.2).
std::vector<SplitCandidate> EnumerateInsnSplitCandidates(const ParsedBlockInsn& slot,
                                                         const CombineValueState& state,
                                                         const CombineTargetConfig& cfg,
                                                         const SplitTempAllocator& alloc) {
  std::vector<SplitCandidate> out;
  if (!CanSplitInstruction(slot)) {
    return out;
  }
  const RtlExpr& pat = slot.pn.pattern;

  // Family 4b (`i3_subst_into_i2`): `fix -> mem` (`mips.md:2485-2592`) and
  // Family 5 (R4650 `TARGET_MAD` `PARALLEL`: `madsi`/`maddi`/`umaddi`, `mips.md:1082-1151`).
  if (pat.op == RtlOp::kParallel && pat.children.size() >= 2 && pat.children[0].IsSet()) {
    const RtlExpr& set0 = pat.children[0];
    bool all_rest_clobbers = true;
    for (size_t i = 1; i < pat.children.size(); ++i) {
      if (pat.children[i].op != RtlOp::kClobber) {
        all_rest_clobbers = false;
        break;
      }
    }
    std::vector<RtlMachineMode> arm_scratch_modes;
    for (size_t i = 1; i < pat.children.size(); ++i) {
      if (pat.children[i].op == RtlOp::kClobber && pat.children[i].children.size() == 1 &&
          pat.children[i].children[0].op == RtlOp::kScratch) {
        arm_scratch_modes.push_back(pat.children[i].children[0].mode);
      }
    }
    std::vector<RtlMachineMode> note_scratch_modes;
    bool seen_dead_note = false;
    bool has_dead_before_scratch_unused = false;
    for (const RtlRegNote& note : slot.pn.reg_notes) {
      if (note.kind == RtlMachineMode::kRegDead) {
        seen_dead_note = true;
      } else if (note.kind == RtlMachineMode::kRegUnused && note.datum.op == RtlOp::kScratch) {
        if (seen_dead_note) has_dead_before_scratch_unused = true;
        note_scratch_modes.push_back(note.datum.mode);
      }
    }
    std::vector<RtlMachineMode> reversed_arm_modes(arm_scratch_modes.rbegin(),
                                                   arm_scratch_modes.rend());
    const bool has_distinct_scratch_clobbers =
        arm_scratch_modes.size() >= 2 && reversed_arm_modes != arm_scratch_modes;
    const bool has_reversed_scratch_unused =
        has_distinct_scratch_clobbers && note_scratch_modes == reversed_arm_modes;
    const bool has_flow_order_scratch_unused = has_distinct_scratch_clobbers &&
                                               note_scratch_modes == arm_scratch_modes &&
                                               has_dead_before_scratch_unused;

    if (all_rest_clobbers && set0.SetDest().op == RtlOp::kMem && !set0.SetDest().flags.volatil &&
        set0.SetSrc().op == RtlOp::kFix && set0.SetSrc().children.size() == 1 &&
        set0.SetSrc().children[0].op == RtlOp::kReg && !has_flow_order_scratch_unused) {
      const RtlMachineMode im = set0.SetDest().mode;
      const RtlMachineMode fm = set0.SetSrc().children[0].mode;
      if ((im == RtlMachineMode::kSi || (im == RtlMachineMode::kDi && cfg.target_64bit)) &&
          (fm == RtlMachineMode::kSf || fm == RtlMachineMode::kDf)) {
        const int t1 = alloc.PeekFresh(0);
        const RtlExpr t1_reg = RtlExpr::MakeReg(im, t1);
        RtlExpr i2_pat = pat;
        i2_pat.children[0] = RtlExpr::MakeSet(t1_reg, set0.SetSrc());
        RtlExpr i3_pat = RtlExpr::MakeSet(set0.SetDest(), t1_reg);
        out.push_back(SplitCandidate{
            .tier = 1,
            .kind = 41,
            .label = "fix_trunc_mem_i3_subst_into_i2",
            .is_i3_subst_into_i2 = true,
            .patterns = {std::move(i2_pat), std::move(i3_pat)},
            .temp_pseudos = {t1},
        });
      }
    } else if (all_rest_clobbers && cfg.target_mad && set0.SetDest().op == RtlOp::kReg &&
               set0.SetSrc().op == RtlOp::kPlus && set0.SetSrc().children.size() == 2 &&
               set0.SetSrc().children[0].op == RtlOp::kMult &&
               RtxEqualP(set0.SetSrc().children[1], set0.SetDest()) &&
               (set0.SetDest().mode == RtlMachineMode::kSi ||
                set0.SetDest().mode == RtlMachineMode::kDi)) {
      const RtlMachineMode m = set0.SetDest().mode;
      const int t1 = alloc.PeekFresh(0);
      const RtlExpr t1_reg = RtlExpr::MakeReg(m, t1);
      RtlExpr i2_pat = pat;
      i2_pat.children[0] = RtlExpr::MakeSet(t1_reg, set0.SetSrc().children[0]);
      RtlExpr i3_pat = RtlExpr::MakeSet(
          set0.SetDest(), RtlExpr::MakeBinary(RtlOp::kPlus, m, t1_reg, set0.SetDest()));
      out.push_back(SplitCandidate{
          .tier = 1,
          .kind = 53,
          .label = "r4650_mad_parallel_split",
          .patterns = {std::move(i2_pat), std::move(i3_pat)},
          .temp_pseudos = {t1},
      });
    } else if (all_rest_clobbers && has_reversed_scratch_unused &&
               set0.SetDest().op == RtlOp::kReg && !set0.SetDest().IsArgPointerReg()) {
      // Mirrors `combine.c:2134-2160` (`i3_subst_into_i2`) & `2196-2278`
      // (`distribute_notes`) + `flow.c:1921-1927`: reversed distinct-mode
      // `REG_UNUSED (scratch:M)` notes on a `PARALLEL` arise either from
      // `i3_subst_into_i2` into a hard-reg dest (`i2 = PARALLEL(set t1 ...)` +
      // `i3 = (set dst_hr t1)`) or from combining a dying source copy
      // (`i2 = (set t1 src)` + `i3 = PARALLEL(... t1 ...)`).
      if (set0.SetDest().IsHardReg() && !has_dead_before_scratch_unused) {
        const int t1 = alloc.PeekFresh(0);
        const RtlExpr t1_reg = RtlExpr::MakeReg(set0.SetDest().mode, t1);
        RtlExpr i2_pat = pat;
        i2_pat.children[0] = RtlExpr::MakeSet(t1_reg, set0.SetSrc());
        RtlExpr i3_pat = RtlExpr::MakeSet(set0.SetDest(), t1_reg);
        out.push_back(SplitCandidate{
            .tier = 1,
            .kind = 55,
            .label = "parallel_hard_dest_i3_subst_into_i2",
            .is_i3_subst_into_i2 = true,
            .patterns = {std::move(i2_pat), std::move(i3_pat)},
            .temp_pseudos = {t1},
        });
      }
      if (set0.SetSrc().children.size() == 1 && set0.SetSrc().children[0].op == RtlOp::kReg &&
          !set0.SetSrc().children[0].IsArgPointerReg()) {
        const RtlExpr& src_op = set0.SetSrc().children[0];
        const bool has_dead_src = std::any_of(
            slot.pn.reg_notes.begin(), slot.pn.reg_notes.end(), [&](const RtlRegNote& note) {
              return note.kind == RtlMachineMode::kRegDead && note.datum.op == RtlOp::kReg &&
                     note.datum.RegNo() == src_op.RegNo() && note.datum.mode == src_op.mode;
            });
        if (has_dead_src) {
          const int t1 = alloc.PeekFresh(0);
          const RtlExpr t1_reg = RtlExpr::MakeReg(src_op.mode, t1);
          RtlExpr i2_pat = RtlExpr::MakeSet(t1_reg, src_op);
          RtlExpr i3_pat = pat;
          i3_pat.children[0].children[1].children[0] = t1_reg;
          out.push_back(SplitCandidate{
              .tier = 1,
              .kind = 54,
              .label = "fix_trunc_reversed_scratch_unused_split",
              .patterns = {std::move(i2_pat), std::move(i3_pat)},
              .temp_pseudos = {t1},
          });
        }
      }
    }
  } else if (pat.IsSet()) {
    const RtlExpr& dst = pat.SetDest();
    const RtlExpr& src = pat.SetSrc();

    AddExtendAndMemSplits(dst, src, state, cfg, alloc, &out);
    AddAllocaAlignSplit(dst, src, alloc, &out);
    AddTarget64AndFpSplits(dst, src, cfg, alloc, &out);
    AddSccAndTier2Splits(dst, src, state, cfg, alloc, &out);

    // Mirrors `flow.c:958-969` + `combine.c:1096` (`SMALL_REGISTER_CLASSES == 0`
    // on MIPS): `flow` unconditionally deletes any `(set (reg r) (reg r))`
    // lacking `REG_EQUAL`, so a bare allocatable hard-register self-move in
    // `.combine` (such as an entry argument copied into a pseudo and copied
    // straight back into the same call-argument register) must have been
    // produced by `combine` folding `(set t1 hr) (REG_DEAD hr); (set hr t1)
    // (REG_DEAD t1)`.
    if (dst.IsHardReg() && src.IsHardReg() && dst.RegNo() == src.RegNo() && dst.mode == src.mode &&
        !dst.flags.integrated && !src.flags.integrated && slot.pn.reg_notes.empty()) {
      const int hr = dst.RegNo();
      const bool is_allocatable_hr = (hr >= 2 && hr <= 25) || hr == 30 || (hr >= 32 && hr <= 63);
      if (is_allocatable_hr) {
        const int t1 = alloc.PeekFresh(0);
        const RtlExpr t1_reg = RtlExpr::MakeReg(dst.mode, t1);
        out.push_back(SplitCandidate{
            .tier = 1,
            .kind = 81,
            .label = "hard_reg_self_move_split",
            .patterns = {RtlExpr::MakeSet(t1_reg, src), RtlExpr::MakeSet(dst, t1_reg)},
            .temp_pseudos = {t1},
        });
      }
    }
  }

  // Unified pre-advertisement `recog` filter: retain a split candidate ONLY if
  // every generated sub-instruction passes direct MIPS `recog` with zero added
  // or stripped `CLOBBER`s, matching live GCC `ValidateMaterializedInsnsRecognizable`.
  out.erase(std::remove_if(out.begin(), out.end(),
                           [&](const SplitCandidate& cand) {
                             for (const RtlExpr& sub_pat : cand.patterns) {
                               if (!IsDirectlyRecognizableInsn(sub_pat, cfg)) {
                                 return true;
                               }
                             }
                             return false;
                           }),
            out.end());
  return out;
}

// Mirrors exact inverse of `combine.c:2130-2160, 2196-2278, 10584-10991`
// (`step38_design.md` §4.3).
std::optional<std::vector<std::vector<RtlRegNote>>> InvertDistributeNotes(
    const RtlPatternAndNotes& orig_pn, const SplitCandidate& cand, const CombineTargetConfig& cfg) {
  const size_t m = cand.patterns.size();
  if (m < 2 || m > 3) {
    return std::nullopt;
  }
  std::vector<std::vector<RtlRegNote>> groups(m);

  if (cand.is_i3_subst_into_i2) {
    if (m != 2) {
      return std::nullopt;
    }
    // `combine.c:2150-2159`: `[reverse(i2_notes)] ++ [reverse(i3_notes)]`.
    for (const RtlRegNote& note : orig_pn.reg_notes) {
      if (note.kind == RtlMachineMode::kRegUnused) {
        groups[0].push_back(note);
      } else if (note.kind == RtlMachineMode::kRegDead) {
        if (RegReferencedP(note.datum, cand.patterns[1], cfg)) {
          groups[1].push_back(note);
        } else if (RegReferencedP(note.datum, cand.patterns[0], cfg)) {
          groups[0].push_back(note);
        } else {
          return std::nullopt;
        }
      } else if (note.kind == RtlMachineMode::kRegEqual || note.kind == RtlMachineMode::kRegEquiv ||
                 note.kind == RtlMachineMode::kRegNonneg) {
        groups[1].push_back(note);
      } else {
        groups[1].push_back(note);
      }
    }
    std::reverse(groups[0].begin(), groups[0].end());
    std::reverse(groups[1].begin(), groups[1].end());
  } else {
    // Standard branch (`combine.c:2196-2278`):
    // `[reverse(i1_surviving)] ++ [reverse(i2_surviving)] ++ [reverse(i3_surviving)]`.
    // Per `combine.c:8445-8446` (`recog_for_combine`) and `flow.c:1575-1584,
    // 1921-1927`, `REG_UNUSED (scratch:M)` notes are freshly created on `i3`
    // in `PARALLEL` forward arm order (after `REG_DEAD` notes), never reversed
    // ahead of `REG_DEAD` notes on `i2`.
    std::vector<RtlRegNote> scratch_unused_i2;
    for (const RtlRegNote& note : orig_pn.reg_notes) {
      if (note.kind == RtlMachineMode::kRegDead) {
        int owner = -1;
        for (int j = static_cast<int>(m) - 1; j >= 0; --j) {
          if (RegReferencedP(note.datum, cand.patterns[static_cast<size_t>(j)], cfg)) {
            owner = j;
            break;
          }
        }
        if (owner < 0) {
          return std::nullopt;
        }
        groups[static_cast<size_t>(owner)].push_back(note);
      } else if (note.kind == RtlMachineMode::kRegUnused) {
        if (note.datum.op == RtlOp::kScratch) {
          if (cand.patterns[0].op == RtlOp::kParallel) {
            scratch_unused_i2.push_back(note);
          } else if (cand.patterns[m - 1].op == RtlOp::kParallel) {
            // `combine.c:2196-2278` reverses surviving `i3` `REG_UNUSED
            // (scratch:M)` notes when `i3` itself was already a `PARALLEL`;
            // pushing into `groups[m - 1]` lets `std::reverse` restore forward
            // `PARALLEL` arm order (`flow.c:1921-1927`).
            groups[m - 1].push_back(note);
          }
        } else if (RegSetP(note.datum, cand.patterns[m - 1], cfg)) {
          groups[m - 1].push_back(note);
        } else {
          return std::nullopt;
        }
      } else {
        groups[m - 1].push_back(note);
      }
    }
    for (auto& g : groups) {
      std::reverse(g.begin(), g.end());
    }
    for (RtlRegNote& sn : scratch_unused_i2) {
      groups[0].push_back(std::move(sn));
    }
  }

  // Attach `REG_DEAD` for every newly introduced temporary pseudo on its consumer.
  for (size_t ti = 0; ti < cand.temp_pseudos.size(); ++ti) {
    const int temp_r = cand.temp_pseudos[ti];
    // Find defining pattern and consuming pattern.
    int def_idx = -1;
    RtlMachineMode def_mode = RtlMachineMode::kSi;
    for (size_t j = 0; j < m; ++j) {
      const RtlExpr& p = cand.patterns[j];
      const RtlExpr* set_p =
          p.IsSet() ? &p
                    : ((p.op == RtlOp::kParallel && !p.children.empty() && p.children[0].IsSet())
                           ? &p.children[0]
                           : nullptr);
      if (set_p != nullptr) {
        const RtlExpr& d =
            (set_p->SetDest().op == RtlOp::kSubreg && !set_p->SetDest().children.empty())
                ? set_p->SetDest().children[0]
                : set_p->SetDest();
        if (d.op == RtlOp::kReg && d.RegNo() == temp_r) {
          def_idx = static_cast<int>(j);
          def_mode = d.mode;
          break;
        }
      }
    }
    if (def_idx < 0) {
      return std::nullopt;
    }
    const RtlExpr temp_reg = RtlExpr::MakeReg(def_mode, temp_r);
    int use_idx = -1;
    for (int j = static_cast<int>(m) - 1; j > def_idx; --j) {
      if (RegReferencedP(temp_reg, cand.patterns[static_cast<size_t>(j)], cfg)) {
        use_idx = j;
        break;
      }
    }
    if (use_idx < 0) {
      return std::nullopt;
    }
    std::vector<RtlRegNote>& use_notes = groups[static_cast<size_t>(use_idx)];
    auto insert_it = std::find_if(use_notes.begin(), use_notes.end(), [](const RtlRegNote& n) {
      return n.kind == RtlMachineMode::kRegUnused;
    });
    use_notes.insert(insert_it, RtlRegNote{
                                    .kind = RtlMachineMode::kRegDead,
                                    .list_op = RtlOp::kExprList,
                                    .datum = temp_reg,
                                });
  }
  // Mirrors `combine.c:10716-10790` (`distribute_notes`): when `combine` folds
  // `i2 = (set t1 hr) (REG_DEAD hr)` into `i3 = (set hr t1) (REG_DEAD t1)`,
  // `REG_DEAD hr` is dropped because `i3` sets `hr`. Restore it on `i2` so
  // `flow` replay matches `flow.c:1670-1710`.
  if (cand.kind == 81 && m == 2 && cand.patterns[0].IsSet() &&
      cand.patterns[0].SetSrc().IsHardReg()) {
    const RtlExpr& src_hr = cand.patterns[0].SetSrc();
    const bool already_has_dead =
        std::any_of(groups[0].begin(), groups[0].end(), [&](const RtlRegNote& n) {
          return n.kind == RtlMachineMode::kRegDead && RtxEqualP(n.datum, src_hr);
        });
    if (!already_has_dead) {
      groups[0].push_back(RtlRegNote{
          .kind = RtlMachineMode::kRegDead,
          .list_op = RtlOp::kExprList,
          .datum = src_hr,
      });
    }
  }
  return groups;
}

RtlInsn FormatSplitSubInsn(const RtlExpr& pat, const std::vector<RtlRegNote>& notes) {
  RtlInsn insn;
  insn.canonical_pattern = CanonicalizeRtlPattern(
      FormatGccPrintRtlPatternAndNotes(pat, notes, /*bracketed=*/false, /*call_fusage=*/{}));
  return insn;
}

struct BlockBuildResult {
  RtlBasicBlock block;
  std::vector<std::optional<size_t>> insn_prov;
  std::vector<std::pair<size_t, size_t>> must_precede;
  std::vector<int> added_temps;
  std::vector<int> used_phantoms;
  std::vector<int> used_spill_phantoms;
  std::vector<int> extra_set_regs;
  int frame_size_reduction_bytes = 0;
};

BlockBuildResult BuildBlockWithSplits(const RtlBasicBlock& orig_blk,
                                      const std::vector<ParsedBlockInsn>& parsed,
                                      const absl::btree_map<size_t, SplitCandidate>& active_splits,
                                      const CombineTargetConfig& cfg) {
  BlockBuildResult res;
  res.block = orig_blk;
  res.block.instructions.clear();
  res.block.rtl_insns.clear();
  struct HoistedSplitTail {
    RtlInsn tail_insn;
    const SplitCandidate* cand = nullptr;
  };
  absl::btree_map<size_t, std::vector<std::pair<size_t, RtlInsn>>> hoisted_after_idx;
  absl::btree_map<size_t, HoistedSplitTail> hoisted_tail_at_k;
  absl::btree_set<size_t> drop_indices;
  for (const auto& [k, cand] : active_splits) {
    for (size_t drop_idx : cand.drop_insn_indices) {
      drop_indices.insert(drop_idx);
    }
    if (!cand.hoist_first_after_idx.has_value() || cand.patterns.size() != 2 ||
        *cand.hoist_first_after_idx >= k || k >= parsed.size()) {
      continue;
    }
    if (auto notes = InvertDistributeNotes(parsed[k].pn, cand, cfg); notes.has_value()) {
      hoisted_after_idx[*cand.hoist_first_after_idx].emplace_back(
          k, FormatSplitSubInsn(cand.patterns[0], (*notes)[0]));
      hoisted_tail_at_k[k] = HoistedSplitTail{
          .tail_insn = FormatSplitSubInsn(cand.patterns[1], (*notes)[1]),
          .cand = &cand,
      };
    }
  }
  absl::btree_map<size_t, size_t> hoisted_out_pos_by_k;
  for (size_t k = 0; k < parsed.size(); ++k) {
    if (drop_indices.contains(k)) {
      continue;
    }
    if (const auto tit = hoisted_tail_at_k.find(k); tit != hoisted_tail_at_k.end()) {
      const size_t tail_out = res.block.instructions.size();
      res.block.AddInsn(tit->second.tail_insn);
      res.insn_prov.push_back(k);
      if (const auto hit = hoisted_out_pos_by_k.find(k); hit != hoisted_out_pos_by_k.end()) {
        res.must_precede.emplace_back(hit->second, tail_out);
      }
      const SplitCandidate& cand = *tit->second.cand;
      res.added_temps.insert(res.added_temps.end(), cand.temp_pseudos.begin(),
                             cand.temp_pseudos.end());
      res.used_phantoms.insert(res.used_phantoms.end(), cand.used_phantom_ptrs.begin(),
                               cand.used_phantom_ptrs.end());
      res.used_spill_phantoms.insert(res.used_spill_phantoms.end(),
                                     cand.used_phantom_spills.begin(),
                                     cand.used_phantom_spills.end());
      res.frame_size_reduction_bytes += cand.frame_size_reduction_bytes;
    } else if (const auto it = active_splits.find(k);
               it != active_splits.end() && !it->second.hoist_first_after_idx.has_value()) {
      const SplitCandidate& cand = it->second;
      if (auto notes = InvertDistributeNotes(parsed[k].pn, cand, cfg); notes.has_value()) {
        const size_t first_out = res.block.instructions.size();
        for (size_t j = 0; j < cand.patterns.size(); ++j) {
          res.block.AddInsn(FormatSplitSubInsn(cand.patterns[j], (*notes)[j]));
          res.insn_prov.push_back(k);
          if (j > 0) {
            res.must_precede.emplace_back(first_out + j - 1, first_out + j);
          }
        }
        res.added_temps.insert(res.added_temps.end(), cand.temp_pseudos.begin(),
                               cand.temp_pseudos.end());
        res.used_phantoms.insert(res.used_phantoms.end(), cand.used_phantom_ptrs.begin(),
                                 cand.used_phantom_ptrs.end());
        res.used_spill_phantoms.insert(res.used_spill_phantoms.end(),
                                       cand.used_phantom_spills.begin(),
                                       cand.used_phantom_spills.end());
        res.frame_size_reduction_bytes += cand.frame_size_reduction_bytes;
      } else {
        res.block.AddInsn(parsed[k].orig_insn);
        res.insn_prov.push_back(k);
      }
    } else {
      res.block.AddInsn(parsed[k].orig_insn);
      res.insn_prov.push_back(k);
    }
    if (const auto hit = hoisted_after_idx.find(k); hit != hoisted_after_idx.end()) {
      for (const auto& [src_k, i2_insn] : hit->second) {
        hoisted_out_pos_by_k[src_k] = res.block.instructions.size();
        res.block.AddInsn(i2_insn);
        res.insn_prov.push_back(src_k);
      }
    }
  }
  return res;
}

void ReconstructPreCombineSideband(const RtlControlFlowGraph& combine_cfg_x,
                                   const std::vector<int>& added_temps,
                                   const std::vector<int>& extra_set_regs, int next_fresh_reg,
                                   RtlControlFlowGraph* out_cfg,
                                   int frame_size_reduction_bytes = 0) {
  out_cfg->pass = RtlPassKind::kFlow;
  out_cfg->sideband = combine_cfg_x.sideband;
  if (frame_size_reduction_bytes > 0) {
    out_cfg->sideband.frame_size_bytes =
        std::max(0, out_cfg->sideband.frame_size_bytes - frame_size_reduction_bytes);
  }
  int max_reg = std::max(out_cfg->sideband.max_regno, next_fresh_reg);
  for (int t : added_temps) {
    max_reg = std::max(max_reg, t + 1);
    out_cfg->sideband.reg_n_sets[t] = 1;
    out_cfg->sideband.reg_n_deaths[t] = 1;
    out_cfg->sideband.reg_n_refs[t] = 2;
    out_cfg->sideband.reg_live_length[t] = 1;
  }
  for (int r : extra_set_regs) {
    max_reg = std::max(max_reg, r + 1);
    if (auto it = out_cfg->sideband.reg_n_sets.find(r); it != out_cfg->sideband.reg_n_sets.end()) {
      it->second += 1;
    }
  }
  out_cfg->sideband.max_regno = max_reg;
}

bool ReplayMatchesBothModes(const RtlControlFlowGraph& cand_cfg,
                            const RtlControlFlowGraph& expected_cfg,
                            const CompilationProfile& profile, bool require_full_mode) {
  const CombineReplayResult r_gran =
      VerifyCombineReplay(cand_cfg, expected_cfg, profile, DispatchMode::kGranularPass);
  if (!r_gran.exact_match) {
    return false;
  }
  if (!require_full_mode) {
    return true;
  }
  const CombineReplayResult r_full =
      VerifyCombineReplay(cand_cfg, expected_cfg, profile, DispatchMode::kGccCombineInstructions);
  return r_full.exact_match;
}

// Mirrors `combine.c:10839` (`distribute_notes` `emit_insn_after (...,
// basic_block_head[b])`): when an active split consumes a block-head `(use
// (reg:M p))` that Stage 0 placed after leading `NOTE_INSN_LOOP_*` notes
// (`u_idx > 0`), `combine` recreates `(use (reg:M p))` immediately after
// `CODE_LABEL` (index `0`, ahead of leading loop notes).
void SyncExpectedHeadUseBlock(size_t b, const RtlControlFlowGraph& combine_cfg_x,
                              const CombineAnalysisContext& ctx,
                              const absl::btree_map<size_t, SplitCandidate>& active_splits,
                              RtlControlFlowGraph* expected_cfg) {
  expected_cfg->rpo_blocks[b] = combine_cfg_x.rpo_blocks[b];
  const auto ait = ctx.head_use_spill_anchor_by_block.find(b);
  if (ait == ctx.head_use_spill_anchor_by_block.end() || ait->second.insn_idx == 0) {
    return;
  }
  const size_t u_idx = ait->second.insn_idx;
  bool drops_anchor = false;
  for (const auto& [k, cand] : active_splits) {
    if (cand.kind == 77 && std::find(cand.drop_insn_indices.begin(), cand.drop_insn_indices.end(),
                                     u_idx) != cand.drop_insn_indices.end()) {
      drops_anchor = true;
      break;
    }
  }
  if (!drops_anchor) {
    return;
  }
  RtlBasicBlock& blk = expected_cfg->rpo_blocks[b];
  if (u_idx < blk.instructions.size()) {
    std::rotate(blk.instructions.begin(), blk.instructions.begin() + static_cast<ptrdiff_t>(u_idx),
                blk.instructions.begin() + static_cast<ptrdiff_t>(u_idx + 1));
  }
  if (u_idx < blk.rtl_insns.size()) {
    std::rotate(blk.rtl_insns.begin(), blk.rtl_insns.begin() + static_cast<ptrdiff_t>(u_idx),
                blk.rtl_insns.begin() + static_cast<ptrdiff_t>(u_idx + 1));
  }
}

// Checks all 4 non-adjacent legality barriers (`step38_design.md` §4.3 Hazard #2)
// for hoisting separator `sep_pat` across `[insert_pos .. orig_pos)`.
bool CanHoistSeparatorAcross(const RtlExpr& sep_pat, size_t insert_pos, size_t orig_pos,
                             const std::vector<ParsedBlockInsn>& parsed,
                             const CombineTargetConfig& cfg) {
  if (!sep_pat.IsSet() || insert_pos >= orig_pos) {
    return false;
  }
  const RtlExpr& src = sep_pat.SetSrc();
  const bool src_is_const = IsConstantDatum(src);
  bool src_reads_mem = false;
  src.Visit([&](const RtlExpr& n) {
    if (n.op == RtlOp::kMem) {
      src_reads_mem = true;
    }
  });
  const bool src_has_vol = IsVolatileRefsP(src);

  for (size_t i = insert_pos; i < orig_pos; ++i) {
    if (parsed[i].is_loop_note) {
      continue;
    }
    const RtlExpr& p = parsed[i].pn.pattern;
    // Barrier 3: volatile barrier (`combine.c:977-989`).
    if (IsVolatileInsnP(p) || (src_has_vol && IsVolatileRefsP(p))) {
      return false;
    }
    // Barrier 1: call barrier (`combine.c:929`).
    if (p.IsCallPattern() && !src_is_const) {
      return false;
    }
    // Barrier 2: memory & def/use barrier (`combine.c:914-916`).
    if (!src_is_const) {
      if (src_reads_mem && (p.IsCallPattern() || (p.IsSet() && p.SetDest().op == RtlOp::kMem))) {
        return false;
      }
      bool def_clobbers_src = false;
      src.Visit([&](const RtlExpr& n) {
        if (!def_clobbers_src && n.op == RtlOp::kReg && RegSetP(n, p, cfg)) {
          def_clobbers_src = true;
        }
      });
      if (def_clobbers_src) {
        return false;
      }
    }
  }
  return true;
}

// If `actual_blk` and `expected_blk` are instruction-for-instruction identical
// except for the relative ordering of `REG_DEAD` notes within one or more
// instructions (same multiset of `REG_DEAD` notes), returns a map
// `insn_idx -> actual_reg_dead_regnos`. Otherwise returns an empty map.
absl::btree_map<size_t, std::vector<int>> ExtractDeadNoteOrderDiffForBlock(
    const RtlBasicBlock& actual_blk, const RtlBasicBlock& expected_blk) {
  absl::btree_map<size_t, std::vector<int>> diffs;
  if (actual_blk.instructions.size() != expected_blk.instructions.size()) {
    return diffs;
  }
  for (size_t i = 0; i < actual_blk.instructions.size(); ++i) {
    if (actual_blk.instructions[i] == expected_blk.instructions[i]) {
      continue;
    }
    auto pa = ParsePatternAndNotes(actual_blk.instructions[i]);
    auto pe = ParsePatternAndNotes(expected_blk.instructions[i]);
    if (!pa.ok() || !pe.ok() || pa->pattern != pe->pattern ||
        pa->bracketed_notes != pe->bracketed_notes ||
        pa->reg_notes.size() != pe->reg_notes.size()) {
      return {};
    }
    std::vector<int> act_dead;
    std::vector<int> exp_dead;
    for (size_t ni = 0; ni < pa->reg_notes.size(); ++ni) {
      const RtlRegNote& na = pa->reg_notes[ni];
      const RtlRegNote& ne = pe->reg_notes[ni];
      if (na.kind == RtlMachineMode::kRegDead && ne.kind == RtlMachineMode::kRegDead &&
          na.list_op == ne.list_op && na.datum.IsReg() && ne.datum.IsReg()) {
        act_dead.push_back(na.datum.RegNo());
        exp_dead.push_back(ne.datum.RegNo());
      } else if (na.kind != ne.kind || na.list_op != ne.list_op || na.datum != ne.datum) {
        return {};
      }
    }
    if (act_dead.size() < 2 || act_dead == exp_dead) {
      return {};
    }
    std::vector<int> sa = act_dead;
    std::vector<int> se = exp_dead;
    std::sort(sa.begin(), sa.end());
    std::sort(se.begin(), se.end());
    if (sa != se) {
      return {};
    }
    diffs[i] = std::move(act_dead);
  }
  return diffs;
}

struct DistributiveBitfieldMatch {
  size_t k = 0;  // M: T = R & low_mask (or zero_extend(subreg R))
  size_t u = 0;  // U: D = T | Y or T ^ Y (`combine.c:6752-6761`)
  RtlMachineMode mode = RtlMachineMode::kSi;
  RtlOp combine_op = RtlOp::kIor;
  RtlExpr t_reg;
  RtlExpr r_reg;
  RtlExpr d_reg;
  RtlExpr y_reg;
  UHostWideInt low_mask = 0;
  bool y_dies_at_u = false;
};

// Shared matcher for distributive bitfield-mask 2->3 `combine` output pairs
// (`combine.c:1737-1885, 6752-6761` `apply_distributive_law` + `find_split_point`):
//   M (`k`): `(set T (and R low_mask))` or `(set T (zero_extend (subreg R)))` with `REG_DEAD R`
//   U (`u`): `(set D (ior|xor T Y))` with `REG_DEAD T`
// Supports `SImode`, and `DImode` under `TARGET_64BIT`.
std::optional<DistributiveBitfieldMatch> MatchDistributiveBitfieldPair(
    size_t k, const std::vector<ParsedBlockInsn>& parsed, const CombineAnalysisContext& ctx) {
  const size_t m = parsed.size();
  if (k + 1 >= m || parsed[k].is_loop_note || !parsed[k].pn.pattern.IsSet()) {
    return std::nullopt;
  }
  const RtlExpr& p_m = parsed[k].pn.pattern;
  const RtlExpr& t_reg = p_m.SetDest();
  const RtlMachineMode mode = t_reg.mode;
  if (!t_reg.IsPseudoReg() ||
      !(mode == RtlMachineMode::kSi || (mode == RtlMachineMode::kDi && ctx.cfg.target_64bit))) {
    return std::nullopt;
  }
  const RtlExpr* r_ptr = nullptr;
  UHostWideInt low_mask = 0;
  const RtlExpr& m_src = p_m.SetSrc();
  if (m_src.op == RtlOp::kAnd && m_src.mode == mode && m_src.children.size() == 2 &&
      m_src.children[0].op == RtlOp::kReg && m_src.children[0].mode == mode &&
      m_src.children[1].op == RtlOp::kConstInt && m_src.children[1].int_val > 0 &&
      m_src.children[1].int_val <= 0xffff) {
    r_ptr = &m_src.children[0];
    low_mask = static_cast<UHostWideInt>(m_src.children[1].int_val);
  } else if (m_src.op == RtlOp::kZeroExtend && m_src.mode == mode && m_src.children.size() == 1 &&
             m_src.children[0].op == RtlOp::kSubreg && m_src.children[0].children.size() == 1 &&
             m_src.children[0].children[0].op == RtlOp::kReg &&
             m_src.children[0].children[0].mode == mode &&
             (m_src.children[0].mode == RtlMachineMode::kQi ||
              m_src.children[0].mode == RtlMachineMode::kHi)) {
    r_ptr = &m_src.children[0].children[0];
    low_mask = (m_src.children[0].mode == RtlMachineMode::kQi) ? 0xffU : 0xffffU;
  }
  if (r_ptr == nullptr || RtxEqualP(*r_ptr, t_reg)) {
    return std::nullopt;
  }
  const RtlExpr& r_reg = *r_ptr;
  bool r_dies_at_m = false;
  for (const RtlRegNote& n : parsed[k].pn.reg_notes) {
    if (n.kind == RtlMachineMode::kRegDead && RtxEqualP(n.datum, r_reg)) {
      r_dies_at_m = true;
      break;
    }
  }
  if (!r_dies_at_m) {
    return std::nullopt;
  }

  // Scan forward from `k + 1` to the unique consuming `U: D = T | Y` or `T ^ Y`
  // where `T` dies (`combine.c:1737-1885`: `newi2pat` lands at `i2`'s slot `k`,
  // `newi3pat` lands at `i3`'s slot `u`, preserving independent insns in `(k, u)`).
  std::optional<size_t> found_u;
  for (size_t cand_u = k + 1; cand_u < m; ++cand_u) {
    if (parsed[cand_u].is_loop_note) {
      continue;
    }
    const RtlExpr& pu = parsed[cand_u].pn.pattern;
    if (pu.op == RtlOp::kCodeLabel || pu.op == RtlOp::kReturn || pu.IsCallPattern() ||
        IsVolatileInsnP(pu) || (pu.IsSet() && pu.SetDest().op == RtlOp::kPc)) {
      break;
    }
    if (RegReferencedP(t_reg, pu, ctx.cfg)) {
      found_u = cand_u;
      break;
    }
    if (RegSetP(t_reg, pu, ctx.cfg) || RegSetP(r_reg, pu, ctx.cfg) ||
        RegReferencedP(r_reg, pu, ctx.cfg)) {
      break;
    }
  }
  if (!found_u.has_value()) {
    return std::nullopt;
  }
  const size_t u = *found_u;
  const RtlExpr& p_u = parsed[u].pn.pattern;
  if (!p_u.IsSet()) {
    return std::nullopt;
  }
  const RtlExpr& d_reg = p_u.SetDest();
  const RtlExpr& u_src = p_u.SetSrc();
  if (d_reg.op != RtlOp::kReg || d_reg.mode != mode ||
      (u_src.op != RtlOp::kIor && u_src.op != RtlOp::kXor) || u_src.mode != mode ||
      u_src.children.size() != 2) {
    return std::nullopt;
  }
  const RtlExpr* y_ptr = nullptr;
  if (RtxEqualP(u_src.children[0], t_reg) && u_src.children[1].op == RtlOp::kReg &&
      u_src.children[1].mode == mode) {
    y_ptr = &u_src.children[1];
  } else if (RtxEqualP(u_src.children[1], t_reg) && u_src.children[0].op == RtlOp::kReg &&
             u_src.children[0].mode == mode) {
    y_ptr = &u_src.children[0];
  }
  if (y_ptr == nullptr || RtxEqualP(*y_ptr, t_reg) || RtxEqualP(*y_ptr, r_reg)) {
    return std::nullopt;
  }
  const RtlExpr& y_reg = *y_ptr;
  bool t_dies_at_u = false;
  bool y_dies_at_u = false;
  for (const RtlRegNote& n : parsed[u].pn.reg_notes) {
    if (n.kind == RtlMachineMode::kRegDead && RtxEqualP(n.datum, t_reg)) {
      t_dies_at_u = true;
    } else if (n.kind == RtlMachineMode::kRegDead && RtxEqualP(n.datum, y_reg)) {
      y_dies_at_u = true;
    }
  }
  if (!t_dies_at_u) {
    return std::nullopt;
  }
  return DistributiveBitfieldMatch{
      .k = k,
      .u = u,
      .mode = mode,
      .combine_op = u_src.op,
      .t_reg = t_reg,
      .r_reg = r_reg,
      .d_reg = d_reg,
      .y_reg = y_reg,
      .low_mask = low_mask,
      .y_dies_at_u = y_dies_at_u,
  };
}

// Hazard #1 distributive bitfield-mask 2->3 inverse (`combine.c:apply_distributive_law`
// + `find_split_point` + `combine.c:6752-6761`): undoes a 3->2 split where
// `(R op Y) & (low_mask | high_mask)` (`op` in `{IOR, XOR}`) was split into
// `M: T = R & low_mask` (or `zero_extend(subreg R)`) followed by `U: D = T op Y`,
// exposing `R` directly to an earlier wider mask `(set R (and R K1))`.
bool TryResolveDistributiveBitfieldPair(
    size_t b, const RtlControlFlowGraph& combine_cfg_x, const CompilationProfile& profile,
    bool require_full_mode, const CombineAnalysisContext& ctx,
    const absl::btree_set<size_t>& before_bad_gran, const absl::btree_set<size_t>& before_bad_full,
    const std::vector<int>& other_blocks_temps, const std::vector<int>& other_blocks_extra_sets,
    int next_fresh_reg, RtlControlFlowGraph* working, BlockBuildResult* out_blk_res,
    absl::btree_map<size_t, std::vector<int>>* out_dead_note_orders = nullptr) {
  const std::vector<ParsedBlockInsn>& parsed = ctx.parsed_blocks[b];
  const size_t m = parsed.size();
  for (size_t k = 0; k + 1 < m; ++k) {
    const std::optional<DistributiveBitfieldMatch> match =
        MatchDistributiveBitfieldPair(k, parsed, ctx);
    if (!match.has_value()) {
      continue;
    }
    const size_t u = match->u;
    const RtlMachineMode mode = match->mode;
    const RtlExpr& t_reg = match->t_reg;
    const RtlExpr& r_reg = match->r_reg;
    const RtlExpr& d_reg = match->d_reg;
    const RtlExpr& y_reg = match->y_reg;
    const UHostWideInt low_mask = match->low_mask;
    const bool y_dies_at_u = match->y_dies_at_u;

    // `y_reg` must already be available at `k` (not defined/modified in `[k, u)`),
    // and if `y_reg` dies at `u`, no intervening insn in `(k, u)` may read `y_reg`.
    bool y_available_at_k = true;
    for (size_t mid = k + 1; mid < u; ++mid) {
      if (parsed[mid].is_loop_note) {
        continue;
      }
      const RtlExpr& pm = parsed[mid].pn.pattern;
      if (RegSetP(y_reg, pm, ctx.cfg) || (y_dies_at_u && RegReferencedP(y_reg, pm, ctx.cfg))) {
        y_available_at_k = false;
        break;
      }
    }
    if (!y_available_at_k) {
      continue;
    }

    const UHostWideInt mode_mask =
        (mode == RtlMachineMode::kDi) ? ~UHostWideInt{0} : UHostWideInt{0xffffffffU};
    const UHostWideInt nz_y = ctx.insn_states[b][k].NonzeroBits(y_reg, mode, ctx.cfg) & mode_mask;
    if (nz_y == 0 || (nz_y & low_mask) != 0) {
      continue;
    }
    const UHostWideInt comb_u = (low_mask | nz_y) & mode_mask;
    if (comb_u == mode_mask || comb_u <= 0xffffU) {
      continue;
    }
    const int64_t combined_mask = (mode == RtlMachineMode::kDi)
                                      ? static_cast<int64_t>(comb_u)
                                      : static_cast<int64_t>(static_cast<int32_t>(comb_u));

    const RtlExpr i1_pat =
        RtlExpr::MakeSet(r_reg, RtlExpr::MakeBinary(match->combine_op, mode, r_reg, y_reg));
    const RtlExpr i2_pat = RtlExpr::MakeSet(t_reg, RtlExpr::MakeConstInt(combined_mask));
    const RtlExpr i3_pat =
        RtlExpr::MakeSet(d_reg, RtlExpr::MakeBinary(RtlOp::kAnd, mode, r_reg, t_reg));

    std::vector<RtlRegNote> i1_notes;
    if (y_dies_at_u) {
      i1_notes.push_back(RtlRegNote{
          .kind = RtlMachineMode::kRegDead,
          .list_op = RtlOp::kExprList,
          .datum = y_reg,
      });
    }
    std::vector<RtlRegNote> i2_notes = {
        RtlRegNote{
            .kind = RtlMachineMode::kRegEqual,
            .list_op = RtlOp::kExprList,
            .datum = RtlExpr::MakeConstInt(combined_mask),
        },
    };
    std::vector<RtlRegNote> i3_notes;
    if (!RtxEqualP(d_reg, r_reg)) {
      i3_notes.push_back(RtlRegNote{
          .kind = RtlMachineMode::kRegDead,
          .list_op = RtlOp::kExprList,
          .datum = r_reg,
      });
    }
    i3_notes.push_back(RtlRegNote{
        .kind = RtlMachineMode::kRegDead,
        .list_op = RtlOp::kExprList,
        .datum = t_reg,
    });
    for (const RtlRegNote& n : parsed[u].pn.reg_notes) {
      if (n.kind == RtlMachineMode::kRegDead &&
          (RtxEqualP(n.datum, t_reg) || RtxEqualP(n.datum, y_reg))) {
        continue;
      }
      i3_notes.push_back(n);
    }

    // Find the defining insn `def_r` of `r_reg` before `k` so `I1` can be placed
    // immediately after `def_r` (required so `combine.c:10060-10072` `get_last_value`
    // sees `def_r`'s narrowed `nonzero_bits(r_reg)` when combining `(I1, I2, I3)`).
    size_t insert_i1_at = k;
    for (size_t i = k; i > 0; --i) {
      const ParsedBlockInsn& prev = parsed[i - 1];
      if (!prev.is_loop_note && prev.pn.pattern.IsSet() &&
          RtxEqualP(prev.pn.pattern.SetDest(), r_reg)) {
        insert_i1_at = i;
        break;
      }
    }
    // Verify `y_reg` is already defined before `insert_i1_at` and neither `r_reg` nor `y_reg`
    // is referenced/modified in `[insert_i1_at, k)`.
    bool hoist_ok = true;
    for (size_t i = insert_i1_at; i < k; ++i) {
      if (parsed[i].is_loop_note) {
        continue;
      }
      const RtlExpr& p = parsed[i].pn.pattern;
      if (RegSetP(r_reg, p, ctx.cfg) || RegReferencedP(r_reg, p, ctx.cfg) ||
          RegSetP(y_reg, p, ctx.cfg) || (y_dies_at_u && RegReferencedP(y_reg, p, ctx.cfg)) ||
          p.IsCallPattern() || IsVolatileInsnP(p)) {
        hoist_ok = false;
        break;
      }
    }
    if (!hoist_ok) {
      insert_i1_at = k;
    }

    BlockBuildResult br;
    br.block = combine_cfg_x.rpo_blocks[b];
    br.block.instructions.clear();
    br.block.rtl_insns.clear();
    size_t i1_idx = 0;
    size_t i2_idx = 0;
    for (size_t i = 0; i < m; ++i) {
      if (i == insert_i1_at) {
        i1_idx = br.block.instructions.size();
        br.block.AddInsn(FormatSplitSubInsn(i1_pat, i1_notes));
        br.insn_prov.push_back(k);
      }
      if (i == k) {
        i2_idx = br.block.instructions.size();
        br.block.AddInsn(FormatSplitSubInsn(i2_pat, i2_notes));
        br.insn_prov.push_back(k);
      } else if (i == u) {
        const size_t i3_idx = br.block.instructions.size();
        br.block.AddInsn(FormatSplitSubInsn(i3_pat, i3_notes));
        br.insn_prov.push_back(u);
        br.must_precede.emplace_back(i1_idx, i3_idx);
        br.must_precede.emplace_back(i2_idx, i3_idx);
      } else {
        br.block.AddInsn(parsed[i].orig_insn);
        br.insn_prov.push_back(i);
      }
    }

    if (r_reg.IsPseudoReg()) {
      br.extra_set_regs.push_back(r_reg.RegNo());
    }

    RtlControlFlowGraph trial = *working;
    trial.rpo_blocks[b] = br.block;
    std::vector<int> trial_extra_sets = other_blocks_extra_sets;
    trial_extra_sets.insert(trial_extra_sets.end(), br.extra_set_regs.begin(),
                            br.extra_set_regs.end());
    ReconstructPreCombineSideband(combine_cfg_x, other_blocks_temps, trial_extra_sets,
                                  next_fresh_reg, &trial);
    const CombineReplayResult rg =
        VerifyCombineReplay(trial, combine_cfg_x, profile, DispatchMode::kGranularPass);
    bool ok = !rg.mismatched_blocks.contains(b) && rg.pointer_regnos_match &&
              std::includes(before_bad_gran.begin(), before_bad_gran.end(),
                            rg.mismatched_blocks.begin(), rg.mismatched_blocks.end());
    if (ok && require_full_mode) {
      const CombineReplayResult rf =
          VerifyCombineReplay(trial, combine_cfg_x, profile, DispatchMode::kGccCombineInstructions);
      ok = !rf.mismatched_blocks.contains(b) && rf.pointer_regnos_match &&
           std::includes(before_bad_full.begin(), before_bad_full.end(),
                         rf.mismatched_blocks.begin(), rf.mismatched_blocks.end());
    }
    if (ok) {
      *working = std::move(trial);
      *out_blk_res = std::move(br);
      return true;
    }
    // Check whether replay matched block `b` identically except for `REG_DEAD`
    // note ordering (`combine.c:2165-2210` `distribute_notes` prepends `i1`
    // death notes ahead of `i3` death notes), so upstream Stage 6 can permute
    // the already-present `REG_DEAD` multiset without altering any note.
    if (out_dead_note_orders != nullptr && out_dead_note_orders->empty() &&
        rg.mismatched_blocks.contains(b) && rg.pointer_regnos_match &&
        std::includes(before_bad_gran.begin(), before_bad_gran.end(), rg.mismatched_blocks.begin(),
                      rg.mismatched_blocks.end())) {
      const combine_model::CombinePassResult pr_g =
          combine_model::RunCombinePass(trial, profile, DispatchMode::kGranularPass);
      if (b < pr_g.post_cfg.rpo_blocks.size()) {
        absl::btree_map<size_t, std::vector<int>> g_diffs = ExtractDeadNoteOrderDiffForBlock(
            pr_g.post_cfg.rpo_blocks[b], combine_cfg_x.rpo_blocks[b]);
        bool match_full = !g_diffs.empty();
        if (match_full && require_full_mode) {
          const combine_model::CombinePassResult pr_f =
              combine_model::RunCombinePass(trial, profile, DispatchMode::kGccCombineInstructions);
          if (b >= pr_f.post_cfg.rpo_blocks.size() ||
              ExtractDeadNoteOrderDiffForBlock(pr_f.post_cfg.rpo_blocks[b],
                                               combine_cfg_x.rpo_blocks[b]) != g_diffs) {
            match_full = false;
          }
        }
        if (match_full) {
          *out_dead_note_orders = std::move(g_diffs);
        }
      }
    }
  }
  return false;
}

struct PinnedJumpGuard {
  size_t insn_idx = 0;
  SplitCandidate split;
  size_t fallthrough_succ = 0;
};

void ApplyPinnedJumpMetadata(const PinnedJumpGuard& pg, RtlBasicBlock* blk) {
  blk->has_trailing_barrier = false;
  if (std::find(blk->successors.begin(), blk->successors.end(), pg.fallthrough_succ) ==
      blk->successors.end()) {
    blk->successors.push_back(pg.fallthrough_succ);
  }
}

// Hazard #1 / #2 resolver for a non-idempotent block `b`: tries single-insn
// splits (re-binding `LOG_LINK`s), adjacency-separator hoisting (`[A, M, B]`),
// and distributive bitfield-mask 2->3 un-splitting.
bool TryResolveNonIdempotentBlock(
    size_t b, const RtlControlFlowGraph& combine_cfg_x, const CompilationProfile& profile,
    bool require_full_mode, const CombineAnalysisContext& ctx,
    const std::vector<int>& other_blocks_temps, const std::vector<int>& other_blocks_extra_sets,
    const PinnedJumpGuard* pinned_jump, RtlControlFlowGraph* working, BlockBuildResult* out_blk_res,
    int* next_fresh_reg, absl::btree_set<int>* claimed_phantoms,
    absl::btree_map<size_t, std::vector<int>>* out_dead_note_orders = nullptr) {
  const std::vector<ParsedBlockInsn>& parsed = ctx.parsed_blocks[b];
  const size_t m = parsed.size();
  const SplitTempAllocator alloc{*next_fresh_reg, &ctx.phantom_pointer_pool, claimed_phantoms};

  const absl::btree_set<size_t> before_bad_gran =
      VerifyCombineReplay(*working, combine_cfg_x, profile, DispatchMode::kGranularPass)
          .mismatched_blocks;
  const absl::btree_set<size_t> before_bad_full =
      require_full_mode ? VerifyCombineReplay(*working, combine_cfg_x, profile,
                                              DispatchMode::kGccCombineInstructions)
                              .mismatched_blocks
                        : absl::btree_set<size_t>{};

  auto check_trial = [&](const RtlControlFlowGraph& trial) {
    const CombineReplayResult rg =
        VerifyCombineReplay(trial, combine_cfg_x, profile, DispatchMode::kGranularPass);
    if (rg.mismatched_blocks.contains(b) || !rg.pointer_regnos_match ||
        !std::includes(before_bad_gran.begin(), before_bad_gran.end(), rg.mismatched_blocks.begin(),
                       rg.mismatched_blocks.end())) {
      return false;
    }
    if (!require_full_mode) {
      return true;
    }
    const CombineReplayResult rf =
        VerifyCombineReplay(trial, combine_cfg_x, profile, DispatchMode::kGccCombineInstructions);
    return !rf.mismatched_blocks.contains(b) && rf.pointer_regnos_match &&
           std::includes(before_bad_full.begin(), before_bad_full.end(),
                         rf.mismatched_blocks.begin(), rf.mismatched_blocks.end());
  };

  // 1. Hazard #1: try splitting any single instruction in block `b` (Tier-1 or Tier-2)
  //    to break an unintended fresh `LOG_LINK` or force `combine` onto the target form.
  for (size_t k = 0; k < m; ++k) {
    if (pinned_jump != nullptr && k == pinned_jump->insn_idx) {
      continue;
    }
    const std::vector<SplitCandidate> cands =
        EnumerateInsnSplitCandidates(parsed[k], ctx.insn_states[b][k], ctx.cfg, alloc);
    for (const SplitCandidate& cand : cands) {
      absl::btree_map<size_t, SplitCandidate> split_map;
      if (pinned_jump != nullptr) {
        split_map[pinned_jump->insn_idx] = pinned_jump->split;
      }
      split_map[k] = cand;
      RtlControlFlowGraph trial = *working;
      BlockBuildResult br =
          BuildBlockWithSplits(combine_cfg_x.rpo_blocks[b], parsed, split_map, ctx.cfg);
      if (pinned_jump != nullptr) {
        ApplyPinnedJumpMetadata(*pinned_jump, &br.block);
      }
      trial.rpo_blocks[b] = br.block;
      int trial_next = *next_fresh_reg + static_cast<int>(cand.temp_pseudos.size());
      std::vector<int> trial_temps = other_blocks_temps;
      trial_temps.insert(trial_temps.end(), br.added_temps.begin(), br.added_temps.end());
      ReconstructPreCombineSideband(combine_cfg_x, trial_temps, other_blocks_extra_sets, trial_next,
                                    &trial);
      if (check_trial(trial)) {
        *working = std::move(trial);
        *out_blk_res = std::move(br);
        *next_fresh_reg = trial_next;
        claimed_phantoms->insert(cand.used_phantom_ptrs.begin(), cand.used_phantom_ptrs.end());
        return true;
      }
    }
  }

  if (pinned_jump != nullptr) {
    return false;
  }

  std::vector<combine_model::CombineSuccessEvent> fresh_events = ctx.base_granular_replay.successes;
  if (require_full_mode) {
    fresh_events.insert(fresh_events.end(), ctx.base_full_replay.successes.begin(),
                        ctx.base_full_replay.successes.end());
  }

  // 2. Hazard #2: adjacency-separator hoisting (`[..., A, M, B, ..., C', ...]`).
  absl::btree_set<std::pair<int, int>> tried_hoist_pairs;
  for (const auto& ev : fresh_events) {
    if (ev.block_idx != b || ev.i2_orig_idx < 0 || ev.i3_orig_idx < 0 ||
        ev.i2_orig_idx >= ev.i3_orig_idx) {
      continue;
    }
    if (!tried_hoist_pairs.insert({ev.i2_orig_idx, ev.i3_orig_idx}).second) {
      continue;
    }
    const size_t insert_pos = static_cast<size_t>(ev.i3_orig_idx);
    for (size_t c = insert_pos + 1; c < m; ++c) {
      const std::vector<SplitCandidate> cands =
          EnumerateInsnSplitCandidates(parsed[c], ctx.insn_states[b][c], ctx.cfg, alloc);
      for (const SplitCandidate& cand : cands) {
        if (cand.patterns.size() != 2 ||
            !CanHoistSeparatorAcross(cand.patterns[0], insert_pos, c, parsed, ctx.cfg)) {
          continue;
        }
        auto notes = InvertDistributeNotes(parsed[c].pn, cand, ctx.cfg);
        if (!notes.has_value()) {
          continue;
        }
        BlockBuildResult br;
        br.block = combine_cfg_x.rpo_blocks[b];
        br.block.instructions.clear();
        br.block.rtl_insns.clear();
        size_t hoisted_idx = 0;
        for (size_t k = 0; k < m; ++k) {
          if (k == insert_pos) {
            hoisted_idx = br.block.instructions.size();
            br.block.AddInsn(FormatSplitSubInsn(cand.patterns[0], (*notes)[0]));
            br.insn_prov.push_back(c);
          }
          if (k == c) {
            const size_t c_out = br.block.instructions.size();
            br.block.AddInsn(FormatSplitSubInsn(cand.patterns[1], (*notes)[1]));
            br.insn_prov.push_back(c);
            br.must_precede.emplace_back(hoisted_idx, c_out);
          } else {
            br.block.AddInsn(parsed[k].orig_insn);
            br.insn_prov.push_back(k);
          }
        }
        br.added_temps = cand.temp_pseudos;
        br.used_phantoms = cand.used_phantom_ptrs;

        RtlControlFlowGraph trial = *working;
        trial.rpo_blocks[b] = br.block;
        int trial_next = *next_fresh_reg + static_cast<int>(cand.temp_pseudos.size());
        std::vector<int> trial_temps = other_blocks_temps;
        trial_temps.insert(trial_temps.end(), br.added_temps.begin(), br.added_temps.end());
        ReconstructPreCombineSideband(combine_cfg_x, trial_temps, other_blocks_extra_sets,
                                      trial_next, &trial);
        if (check_trial(trial)) {
          *working = std::move(trial);
          *out_blk_res = std::move(br);
          *next_fresh_reg = trial_next;
          claimed_phantoms->insert(cand.used_phantom_ptrs.begin(), cand.used_phantom_ptrs.end());
          return true;
        }
      }
    }
  }

  // 3. Distributive bitfield-mask 2->3 inverse (`(M, U) -> (I1, I2, I3)`).
  if (TryResolveDistributiveBitfieldPair(b, combine_cfg_x, profile, require_full_mode, ctx,
                                         before_bad_gran, before_bad_full, other_blocks_temps,
                                         other_blocks_extra_sets, *next_fresh_reg, working,
                                         out_blk_res, out_dead_note_orders)) {
    return true;
  }

  // 4. Delayed-death XOR-cancellation guard (`combine.c:3143-3182, 10620`):
  //    When a later use of pseudo `X` folded away during pass 1, `distribute_notes`
  //    moved `REG_DEAD X` backward onto an earlier consumer `i3`, making `(i2, i3)`
  //    freshly combinable on replay. Extending `X`'s lifetime to a subsequent
  //    `(set Y rhs)` via `t1 = rhs; t2 = xor(t1, X); Y = xor(t2, X)` keeps `X` live
  //    at `i3` (blocking `(i2, i3)`) and cancels back to `(set Y rhs)` with
  //    `REG_DEAD X` restored onto `i3`.
  for (const combine_model::CombineSuccessEvent& ev : fresh_events) {
    if (ev.block_idx != b || ev.i2_orig_idx < 0 || ev.i3_orig_idx < 0 ||
        ev.i2_orig_idx >= ev.i3_orig_idx || static_cast<size_t>(ev.i3_orig_idx) >= m) {
      continue;
    }
    const size_t i2_pos = static_cast<size_t>(ev.i2_orig_idx);
    const size_t i3_pos = static_cast<size_t>(ev.i3_orig_idx);
    if (parsed[i2_pos].is_loop_note || !parsed[i2_pos].pn.pattern.IsSet()) {
      continue;
    }
    const RtlExpr& x_reg = parsed[i2_pos].pn.pattern.SetDest();
    if (!x_reg.IsPseudoReg() || (x_reg.mode != RtlMachineMode::kSi &&
                                 !(x_reg.mode == RtlMachineMode::kDi && ctx.cfg.target_64bit))) {
      continue;
    }
    bool x_dies_at_i3 = false;
    for (const RtlRegNote& note : parsed[i3_pos].pn.reg_notes) {
      if (note.kind == RtlMachineMode::kRegDead && note.datum.IsPseudoReg() &&
          note.datum.RegNo() == x_reg.RegNo()) {
        x_dies_at_i3 = true;
        break;
      }
    }
    if (!x_dies_at_i3) {
      continue;
    }

    for (size_t k = i3_pos + 1; k < m; ++k) {
      if (parsed[k].is_loop_note) {
        continue;
      }
      const RtlExpr& pat = parsed[k].pn.pattern;
      if (RegSetP(x_reg, pat, ctx.cfg) || RegReferencedP(x_reg, pat, ctx.cfg)) {
        break;
      }
      if (!CanSplitInstruction(parsed[k])) {
        continue;
      }
      const bool dest_is_matching_reg = pat.IsSet() && pat.SetDest().op == RtlOp::kReg &&
                                        pat.SetDest().mode == x_reg.mode &&
                                        pat.SetDest().RegNo() != x_reg.RegNo();
      const bool dest_is_matching_subreg =
          pat.IsSet() && pat.SetDest().IsSubreg() && !pat.SetDest().children.empty() &&
          pat.SetDest().children[0].op == RtlOp::kReg && pat.SetDest().mode == x_reg.mode &&
          pat.SetDest().children[0].RegNo() != x_reg.RegNo();
      if (!pat.IsSet() || (!dest_is_matching_reg && !dest_is_matching_subreg) ||
          pat.SetSrc().IsCallPattern() || IsVolatileInsnP(pat)) {
        continue;
      }
      bool has_nonconst_equal = false;
      for (const RtlRegNote& note : parsed[k].pn.reg_notes) {
        if ((note.kind == RtlMachineMode::kRegEqual || note.kind == RtlMachineMode::kRegEquiv) &&
            !IsConstantDatum(note.datum)) {
          has_nonconst_equal = true;
          break;
        }
      }
      if (has_nonconst_equal) {
        continue;
      }

      const int t1 = *next_fresh_reg;
      const int t2 = *next_fresh_reg + 1;
      const RtlExpr t1_reg = RtlExpr::MakeReg(x_reg.mode, t1);
      const RtlExpr t2_reg = RtlExpr::MakeReg(x_reg.mode, t2);
      const RtlExpr g1_pat = RtlExpr::MakeSet(t1_reg, pat.SetSrc());
      const RtlExpr g2_pat =
          RtlExpr::MakeSet(t2_reg, RtlExpr::MakeBinary(RtlOp::kXor, x_reg.mode, t1_reg, x_reg));
      const RtlExpr g3_pat = RtlExpr::MakeSet(
          pat.SetDest(), RtlExpr::MakeBinary(RtlOp::kXor, x_reg.mode, t2_reg, x_reg));
      if (!IsDirectlyRecognizableInsn(g1_pat, ctx.cfg) ||
          !IsDirectlyRecognizableInsn(g2_pat, ctx.cfg) ||
          !IsDirectlyRecognizableInsn(g3_pat, ctx.cfg)) {
        continue;
      }

      std::vector<RtlRegNote> i3_notes_no_x;
      for (const RtlRegNote& note : parsed[i3_pos].pn.reg_notes) {
        if (note.kind == RtlMachineMode::kRegDead && note.datum.IsPseudoReg() &&
            note.datum.RegNo() == x_reg.RegNo()) {
          continue;
        }
        i3_notes_no_x.push_back(note);
      }
      std::vector<RtlRegNote> g1_notes;
      std::vector<RtlRegNote> g2_notes;
      std::vector<RtlRegNote> g3_notes;
      for (const RtlRegNote& note : parsed[k].pn.reg_notes) {
        if (note.kind == RtlMachineMode::kRegDead) {
          g1_notes.push_back(note);
        } else {
          g3_notes.push_back(note);
        }
      }
      // Mirrors `InvertDistributeNotes` (`combine.c:2196-2278`): `distribute_notes`
      // prepends surviving notes onto `i3`, reversing each group on replay.
      std::reverse(g1_notes.begin(), g1_notes.end());
      std::reverse(g3_notes.begin(), g3_notes.end());
      g2_notes.push_back(RtlRegNote{
          .kind = RtlMachineMode::kRegDead,
          .list_op = RtlOp::kExprList,
          .datum = t1_reg,
      });
      g3_notes.push_back(RtlRegNote{
          .kind = RtlMachineMode::kRegDead,
          .list_op = RtlOp::kExprList,
          .datum = t2_reg,
      });
      g3_notes.push_back(RtlRegNote{
          .kind = RtlMachineMode::kRegDead,
          .list_op = RtlOp::kExprList,
          .datum = x_reg,
      });

      BlockBuildResult br;
      br.block = combine_cfg_x.rpo_blocks[b];
      br.block.instructions.clear();
      br.block.rtl_insns.clear();
      for (size_t i = 0; i < m; ++i) {
        if (i == i3_pos) {
          br.block.AddInsn(FormatSplitSubInsn(parsed[i3_pos].pn.pattern, i3_notes_no_x));
          br.insn_prov.push_back(i3_pos);
        } else if (i == k) {
          const size_t idx1 = br.block.instructions.size();
          br.block.AddInsn(FormatSplitSubInsn(g1_pat, g1_notes));
          br.insn_prov.push_back(k);
          const size_t idx2 = br.block.instructions.size();
          br.block.AddInsn(FormatSplitSubInsn(g2_pat, g2_notes));
          br.insn_prov.push_back(k);
          const size_t idx3 = br.block.instructions.size();
          br.block.AddInsn(FormatSplitSubInsn(g3_pat, g3_notes));
          br.insn_prov.push_back(k);
          br.must_precede.emplace_back(idx1, idx2);
          br.must_precede.emplace_back(idx2, idx3);
        } else {
          br.block.AddInsn(parsed[i].orig_insn);
          br.insn_prov.push_back(i);
        }
      }
      br.added_temps = {t1, t2};

      RtlControlFlowGraph trial = *working;
      trial.rpo_blocks[b] = br.block;
      const int trial_next = *next_fresh_reg + 2;
      std::vector<int> trial_temps = other_blocks_temps;
      trial_temps.insert(trial_temps.end(), br.added_temps.begin(), br.added_temps.end());
      ReconstructPreCombineSideband(combine_cfg_x, trial_temps, other_blocks_extra_sets, trial_next,
                                    &trial);
      if (check_trial(trial)) {
        *working = std::move(trial);
        *out_blk_res = std::move(br);
        *next_fresh_reg = trial_next;
        return true;
      }
    }
  }
  return false;
}

// Splices `repl_insns` in place of the contiguous provenance span of original
// instruction `orig_k` in `base_br` (whether un-split or previously split by
// Phase 2), remapping `insn_prov` and `must_precede` while preserving all
// other instructions and splits in the same block.
bool SpliceWidenedDefIntoBlock(const BlockBuildResult& base_br, size_t orig_k,
                               const std::vector<RtlInsn>& repl_insns,
                               const std::vector<int>& added_temps, int extra_set_reg,
                               BlockBuildResult* out_br) {
  if (repl_insns.empty() || base_br.insn_prov.size() != base_br.block.rtl_insns.size()) {
    return false;
  }
  const size_t n_cur = base_br.block.rtl_insns.size();
  size_t first_pos = n_cur;
  size_t last_pos = n_cur;
  size_t matches = 0;
  for (size_t i = 0; i < n_cur; ++i) {
    if (base_br.insn_prov[i].has_value() && *base_br.insn_prov[i] == orig_k) {
      if (first_pos == n_cur) {
        first_pos = i;
      }
      last_pos = i;
      ++matches;
    }
  }
  if (matches == 0 || first_pos >= n_cur || last_pos >= n_cur ||
      (last_pos - first_pos + 1) != matches) {
    return false;
  }
  BlockBuildResult br;
  br.block = base_br.block;
  br.block.instructions.clear();
  br.block.rtl_insns.clear();
  br.added_temps = base_br.added_temps;
  br.used_phantoms = base_br.used_phantoms;
  br.extra_set_regs = base_br.extra_set_regs;
  for (size_t i = 0; i < first_pos; ++i) {
    br.block.AddInsn(base_br.block.rtl_insns[i]);
    br.insn_prov.push_back(base_br.insn_prov[i]);
  }
  const size_t repl_start = br.block.rtl_insns.size();
  for (const RtlInsn& insn : repl_insns) {
    br.block.AddInsn(insn);
    br.insn_prov.push_back(orig_k);
  }
  const size_t repl_end = br.block.rtl_insns.size() - 1;
  for (size_t i = last_pos + 1; i < n_cur; ++i) {
    br.block.AddInsn(base_br.block.rtl_insns[i]);
    br.insn_prov.push_back(base_br.insn_prov[i]);
  }
  const ptrdiff_t delta =
      static_cast<ptrdiff_t>(repl_insns.size()) - static_cast<ptrdiff_t>(matches);
  for (const auto& [u, v] : base_br.must_precede) {
    const bool u_in = (u >= first_pos && u <= last_pos);
    const bool v_in = (v >= first_pos && v <= last_pos);
    if (u_in && v_in) {
      continue;
    }
    const size_t nu = (u > last_pos) ? static_cast<size_t>(static_cast<ptrdiff_t>(u) + delta)
                                     : (u_in ? repl_end : u);
    const size_t nv = (v > last_pos) ? static_cast<size_t>(static_cast<ptrdiff_t>(v) + delta)
                                     : (v_in ? repl_start : v);
    if (nu != nv) {
      br.must_precede.emplace_back(nu, nv);
    }
  }
  for (size_t i = repl_start; i < repl_end; ++i) {
    br.must_precede.emplace_back(i, i + 1);
  }
  br.added_temps.insert(br.added_temps.end(), added_temps.begin(), added_temps.end());
  br.extra_set_regs.push_back(extra_set_reg);
  *out_br = std::move(br);
  return true;
}

// Resolves cross-block `set_nonzero_bits_and_sign_copies` / `reg_n_sets == 1`
// (`combine.c:528-544, 718-789, 2302-2306, 7225-7238, 10032-10035, 10735`)
// non-monotonicity in two complementary ways:
//   1. Multi-set `(set R 0)` widening in another block `d != b`:
//      `(set R C_mask); (set T (and R 0)) [REG_DEAD R]; (set R T) [REG_DEAD T]`.
//   2. Dying cross-block consumer split inside failing block `b` itself: for
//      `(set D (op R ...)) [REG_DEAD R]` where cross-block pseudo `R` dies at
//      `k` (`R.mode == D.mode`), split into `(set R (op R ...)); (set D R)
//      [REG_DEAD R]`. Because `i2dest_in_i2src == true` (`combine.c:2306`),
//      re-combining `(s0, s1)` restores `(set D (op R ...)) [REG_DEAD R]`
//      while keeping `reg_n_sets[R] >= 2`, clearing `reg_last_set_value[R]`
//      (`combine.c:2302`), and widening `reg_sign_bit_copies[R]` in the
//      pre-pass (`combine.c:718-789`) without touching any other block or
//      emitting `(use R)`.
bool TryResolveCrossBlockNonzeroMasks(
    const RtlControlFlowGraph& combine_cfg_x, const CompilationProfile& profile,
    const CombineAnalysisContext& ctx,
    const std::vector<absl::btree_map<size_t, SplitCandidate>>& block_active_splits,
    const absl::btree_map<size_t, PinnedJumpGuard>& pinned_jump_insns, int* next_fresh_reg,
    RtlControlFlowGraph* cand_cfg, std::vector<BlockBuildResult>* built_blocks) {
  const size_t n = combine_cfg_x.rpo_blocks.size();
  const CombineReplayResult init_gran =
      VerifyCombineReplay(*cand_cfg, combine_cfg_x, profile, DispatchMode::kGranularPass);
  const CombineReplayResult init_full =
      VerifyCombineReplay(*cand_cfg, combine_cfg_x, profile, DispatchMode::kGccCombineInstructions);
  absl::btree_set<size_t> target_blocks = init_full.mismatched_blocks;
  target_blocks.insert(init_gran.mismatched_blocks.begin(), init_gran.mismatched_blocks.end());
  if (target_blocks.empty()) {
    return false;
  }

  auto rebuild_sideband = [&](const std::vector<BlockBuildResult>& blocks, int next_reg,
                              RtlControlFlowGraph* cfg) {
    std::vector<int> all_temps;
    std::vector<int> all_extras;
    int frame_reduction = 0;
    for (const BlockBuildResult& br : blocks) {
      all_temps.insert(all_temps.end(), br.added_temps.begin(), br.added_temps.end());
      all_extras.insert(all_extras.end(), br.extra_set_regs.begin(), br.extra_set_regs.end());
      frame_reduction += br.frame_size_reduction_bytes;
    }
    ReconstructPreCombineSideband(combine_cfg_x, all_temps, all_extras, next_reg, cfg,
                                  frame_reduction);
  };

  static constexpr int64_t kMaskConsts[] = {-2, -1, 0x55550000};
  bool any_changed = false;
  absl::btree_set<size_t> cur_bad_gran = init_gran.mismatched_blocks;
  absl::btree_set<size_t> cur_bad_full = init_full.mismatched_blocks;
  absl::btree_set<size_t> modified_def_blocks;

  // Compute cross-block pseudo definition counts directly from
  // `ctx.parsed_blocks` (`combine.c:725-727`), since lifted
  // `combine_cfg_x.sideband.reg_n_sets` may be sparse.
  absl::btree_map<int, int> pseudo_def_count;
  absl::btree_map<int, absl::btree_set<size_t>> pseudo_def_blocks;
  for (size_t u = 0; u < n; ++u) {
    for (const ParsedBlockInsn& slot : ctx.parsed_blocks[u]) {
      if (slot.is_loop_note) {
        continue;
      }
      const RtlExpr& p = slot.pn.pattern;
      auto record_def = [&](const RtlExpr& e) {
        if ((e.IsSet() || e.op == RtlOp::kClobber) && !e.children.empty()) {
          const RtlExpr* dst = &e.children[0];
          if (dst->op == RtlOp::kSubreg && !dst->children.empty()) {
            dst = &dst->children[0];
          }
          if (dst->IsPseudoReg()) {
            ++pseudo_def_count[dst->RegNo()];
            pseudo_def_blocks[dst->RegNo()].insert(u);
          }
        }
      };
      if (p.op == RtlOp::kParallel) {
        for (const RtlExpr& ch : p.children) {
          record_def(ch);
        }
      } else {
        record_def(p);
      }
    }
  }

  for (size_t b : target_blocks) {
    if (!cur_bad_full.contains(b) && !cur_bad_gran.contains(b)) {
      continue;
    }
    absl::btree_set<int> defined_in_b;
    absl::btree_set<int> used_in_b;
    for (const ParsedBlockInsn& slot : ctx.parsed_blocks[b]) {
      if (slot.is_loop_note) {
        continue;
      }
      const RtlExpr& p = slot.pn.pattern;
      auto collect_def = [&](const RtlExpr& e) {
        if (e.IsSet() && e.SetDest().IsPseudoReg()) {
          defined_in_b.insert(e.SetDest().RegNo());
        }
      };
      if (p.op == RtlOp::kParallel) {
        for (const RtlExpr& ch : p.children) {
          collect_def(ch);
        }
      } else {
        collect_def(p);
      }
      p.Visit([&](const RtlExpr& node) {
        if (node.IsPseudoReg() && RegReferencedP(node, p, ctx.cfg)) {
          used_in_b.insert(node.RegNo());
        }
      });
    }

    // Strategy 1: Multi-set cross-block `(set R 0)` widening in `d != b`.
    if (cur_bad_full.contains(b)) {
      absl::btree_set<int> cand_pseudos;
      for (int r : used_in_b) {
        if (defined_in_b.contains(r)) {
          continue;
        }
        const auto cnt_it = pseudo_def_count.find(r);
        const auto blk_it = pseudo_def_blocks.find(r);
        if (cnt_it != pseudo_def_count.end() && cnt_it->second > 1 &&
            blk_it != pseudo_def_blocks.end() && blk_it->second.size() > 1) {
          cand_pseudos.insert(r);
        }
      }

      RtlControlFlowGraph tent_cfg = *cand_cfg;
      std::vector<BlockBuildResult> tent_blocks = *built_blocks;
      int tent_next_reg = *next_fresh_reg;
      absl::btree_set<size_t> tent_modified_def_blocks = modified_def_blocks;
      bool resolved_b = false;

      for (int r : cand_pseudos) {
        bool widened_r = false;
        for (size_t d = 0; d < n && !widened_r; ++d) {
          if (d == b || !block_active_splits[d].empty() || tent_modified_def_blocks.contains(d) ||
              tent_blocks[d].block.instructions != combine_cfg_x.rpo_blocks[d].instructions) {
            continue;
          }
          const auto pj_it = pinned_jump_insns.find(d);
          const std::vector<ParsedBlockInsn>& d_parsed = ctx.parsed_blocks[d];
          for (size_t k = 0; k < d_parsed.size() && !widened_r; ++k) {
            if (pj_it != pinned_jump_insns.end() && k == pj_it->second.insn_idx) {
              continue;
            }
            if (!CanSplitInstruction(d_parsed[k])) {
              continue;
            }
            const RtlExpr& pat = d_parsed[k].pn.pattern;
            if (!pat.IsSet() || !pat.SetDest().IsPseudoReg() || pat.SetDest().RegNo() != r) {
              continue;
            }
            const RtlMachineMode mode = pat.SetDest().mode;
            if (!(mode == RtlMachineMode::kSi ||
                  (mode == RtlMachineMode::kDi && ctx.cfg.target_64bit))) {
              continue;
            }
            if (pat.SetSrc().op != RtlOp::kConstInt || pat.SetSrc().int_val != 0) {
              continue;
            }
            bool notes_ok = true;
            std::vector<RtlRegNote> s2_notes;
            for (const RtlRegNote& note : d_parsed[k].pn.reg_notes) {
              if ((note.kind == RtlMachineMode::kRegEqual ||
                   note.kind == RtlMachineMode::kRegEquiv) &&
                  IsConstantDatum(note.datum)) {
                s2_notes.push_back(note);
              } else {
                notes_ok = false;
                break;
              }
            }
            if (!notes_ok) {
              continue;
            }
            std::reverse(s2_notes.begin(), s2_notes.end());

            const int temp_regno = tent_next_reg;
            const RtlExpr r_expr = pat.SetDest();
            const RtlExpr t_expr = RtlExpr::MakeReg(mode, temp_regno);
            const RtlExpr s1_pat = RtlExpr::MakeSet(
                t_expr, RtlExpr::MakeBinary(RtlOp::kAnd, mode, r_expr, RtlExpr::MakeConstInt(0)));
            const RtlExpr s2_pat = RtlExpr::MakeSet(r_expr, t_expr);
            if (!IsDirectlyRecognizableInsn(s1_pat, ctx.cfg) ||
                !IsDirectlyRecognizableInsn(s2_pat, ctx.cfg)) {
              continue;
            }
            const std::vector<RtlRegNote> s1_notes = {RtlRegNote{
                .kind = RtlMachineMode::kRegDead,
                .list_op = RtlOp::kExprList,
                .datum = r_expr,
            }};
            s2_notes.push_back(RtlRegNote{
                .kind = RtlMachineMode::kRegDead,
                .list_op = RtlOp::kExprList,
                .datum = t_expr,
            });

            for (int64_t mask_val : kMaskConsts) {
              const RtlExpr s0_pat = RtlExpr::MakeSet(r_expr, RtlExpr::MakeConstInt(mask_val));
              if (!IsDirectlyRecognizableInsn(s0_pat, ctx.cfg)) {
                continue;
              }
              const std::vector<RtlInsn> repl_insns = {
                  FormatSplitSubInsn(s0_pat, /*notes=*/{}),
                  FormatSplitSubInsn(s1_pat, s1_notes),
                  FormatSplitSubInsn(s2_pat, s2_notes),
              };
              BlockBuildResult br;
              if (!SpliceWidenedDefIntoBlock(tent_blocks[d], k, repl_insns, {temp_regno}, r, &br)) {
                continue;
              }
              RtlControlFlowGraph trial = tent_cfg;
              std::vector<BlockBuildResult> trial_blocks = tent_blocks;
              trial_blocks[d] = std::move(br);
              trial.rpo_blocks[d] = trial_blocks[d].block;
              const int trial_next_reg = tent_next_reg + 1;
              rebuild_sideband(trial_blocks, trial_next_reg, &trial);

              const CombineReplayResult rg =
                  VerifyCombineReplay(trial, combine_cfg_x, profile, DispatchMode::kGranularPass);
              if (!rg.pointer_regnos_match || rg.mismatched_blocks.contains(d) ||
                  !std::includes(cur_bad_gran.begin(), cur_bad_gran.end(),
                                 rg.mismatched_blocks.begin(), rg.mismatched_blocks.end())) {
                continue;
              }
              const CombineReplayResult rf = VerifyCombineReplay(
                  trial, combine_cfg_x, profile, DispatchMode::kGccCombineInstructions);
              if (!rf.pointer_regnos_match || rf.mismatched_blocks.contains(d) ||
                  !std::includes(cur_bad_full.begin(), cur_bad_full.end(),
                                 rf.mismatched_blocks.begin(), rf.mismatched_blocks.end())) {
                continue;
              }

              tent_cfg = std::move(trial);
              tent_blocks = std::move(trial_blocks);
              tent_next_reg = trial_next_reg;
              tent_modified_def_blocks.insert(d);
              widened_r = true;
              if (!rf.mismatched_blocks.contains(b) && !rg.mismatched_blocks.contains(b)) {
                cur_bad_gran = rg.mismatched_blocks;
                cur_bad_full = rf.mismatched_blocks;
                resolved_b = true;
              }
              break;
            }
          }
        }
        if (resolved_b) {
          break;
        }
      }

      if (resolved_b) {
        *cand_cfg = std::move(tent_cfg);
        *built_blocks = std::move(tent_blocks);
        *next_fresh_reg = tent_next_reg;
        modified_def_blocks = std::move(tent_modified_def_blocks);
        any_changed = true;
        continue;
      }
    }

    // Strategy 2: In-block dying cross-block consumer split
    // (`(set D (op R ...)) [REG_DEAD R]` -> `(set R (op R ...)); (set D R) [REG_DEAD R]`,
    // or with hoisted constant `(set T C); (set R (op R T)) [REG_DEAD T]; (set D R) [REG_DEAD R]`
    // so `combine.c:2343` also widens `reg_sign_bit_copies[R]` under `kGranularPass`).
    // Because `i2dest_in_i2src == true` (`combine.c:2306`), re-combining `(s0, s1)` restores
    // `(set D (op R ...)) [REG_DEAD R]` while keeping `reg_n_sets[R] >= 2`, clearing
    // `reg_last_set_value[R]` (`combine.c:2302`), and widening `reg_sign_bit_copies[R]`
    // (`combine.c:718-789, 2343`) without altering any other block or emitting `(use R)`.
    const auto pj_b = pinned_jump_insns.find(b);
    const std::vector<ParsedBlockInsn>& b_parsed = ctx.parsed_blocks[b];
    RtlControlFlowGraph tent_cfg = *cand_cfg;
    std::vector<BlockBuildResult> tent_blocks = *built_blocks;
    int tent_next_reg = *next_fresh_reg;
    absl::btree_set<size_t> split_ks_in_b;
    bool resolved_b = false;

    for (size_t k = 0; k < b_parsed.size() && !resolved_b; ++k) {
      if (block_active_splits[b].contains(k) || split_ks_in_b.contains(k) ||
          (pj_b != pinned_jump_insns.end() && k == pj_b->second.insn_idx) ||
          !CanSplitInstruction(b_parsed[k])) {
        continue;
      }
      const RtlExpr& pat = b_parsed[k].pn.pattern;
      if (!pat.IsSet() || !pat.SetDest().IsPseudoReg()) {
        continue;
      }
      const RtlExpr d_expr = pat.SetDest();
      const RtlMachineMode mode = d_expr.mode;
      if (!(mode == RtlMachineMode::kSi || (mode == RtlMachineMode::kDi && ctx.cfg.target_64bit))) {
        continue;
      }
      for (const RtlRegNote& dn : b_parsed[k].pn.reg_notes) {
        if (dn.kind != RtlMachineMode::kRegDead || !dn.datum.IsPseudoReg() ||
            dn.datum.mode != mode || dn.datum.RegNo() == d_expr.RegNo()) {
          continue;
        }
        const int r = dn.datum.RegNo();
        if (defined_in_b.contains(r) || !RegReferencedP(dn.datum, pat.SetSrc(), ctx.cfg)) {
          continue;
        }
        const auto cnt_it = pseudo_def_count.find(r);
        if (cnt_it == pseudo_def_count.end() || cnt_it->second < 1) {
          continue;
        }
        std::vector<RtlRegNote> base_s0_notes;
        std::vector<RtlRegNote> s1_notes;
        bool notes_ok = true;
        for (const RtlRegNote& note : b_parsed[k].pn.reg_notes) {
          if (note.kind == RtlMachineMode::kRegDead) {
            if (note.datum.IsPseudoReg() && note.datum.RegNo() == r) {
              s1_notes.push_back(note);
            } else {
              base_s0_notes.push_back(note);
            }
          } else if ((note.kind == RtlMachineMode::kRegEqual ||
                      note.kind == RtlMachineMode::kRegEquiv) &&
                     IsConstantDatum(note.datum)) {
            s1_notes.push_back(note);
          } else {
            notes_ok = false;
            break;
          }
        }
        if (!notes_ok) {
          continue;
        }
        // Mirrors `combine.c:2196-2204, 10970-10974` (`distribute_notes`
        // prepends notes head-to-tail, reversing each distributed list once):
        //  - 3-insn `(t0, s0, s1)`: `base_s0_notes` is reversed twice (`t0+s0`
        //    then `s0'+s1`), so keep it unreversed; `s1_notes` is reversed once.
        //  - 2-insn `(s0, s1)`: both `base_s0_notes` and `s1_notes` are reversed
        //    once (`s0+s1`), so pre-reverse both.
        std::vector<RtlRegNote> s1_notes_rev = s1_notes;
        std::reverse(s1_notes_rev.begin(), s1_notes_rev.end());
        std::vector<RtlRegNote> s0_notes_rev = base_s0_notes;
        std::reverse(s0_notes_rev.begin(), s0_notes_rev.end());

        const RtlExpr s1_pat = RtlExpr::MakeSet(d_expr, dn.datum);
        if (!IsDirectlyRecognizableInsn(s1_pat, ctx.cfg)) {
          continue;
        }

        // Build candidate replacements: (a) 3-insn hoisted-constant form when
        // `SetSrc()` is `(op X (const_int C))` so `combine.c:2343` updates
        // `reg_sign_bit_copies[R]` even in `kGranularPass`; (b) 2-insn form.
        struct ConsumerSplitVariant {
          std::vector<RtlInsn> repl_insns;
          std::vector<int> added_temps;
        };
        std::vector<ConsumerSplitVariant> variants;
        const RtlExpr& src = pat.SetSrc();
        if (src.children.size() == 2 && src.children[1].op == RtlOp::kConstInt) {
          const int temp_regno = tent_next_reg;
          // Mirrors `config/mips/mips.md:3896-3910, 4121-4135, 4347-4361`:
          // 64-bit `DImode` shift instructions take an `SImode` shift count.
          const bool is_shift_op = (src.op == RtlOp::kAshift || src.op == RtlOp::kAshiftrt ||
                                    src.op == RtlOp::kLshiftrt);
          const RtlMachineMode t_mode = is_shift_op ? RtlMachineMode::kSi : mode;
          const RtlExpr t_expr = RtlExpr::MakeReg(t_mode, temp_regno);
          const RtlExpr t0_pat = RtlExpr::MakeSet(t_expr, src.children[1]);
          const RtlExpr s0_reg_pat = RtlExpr::MakeSet(
              dn.datum, RtlExpr::MakeBinary(src.op, src.mode, src.children[0], t_expr));
          if (IsDirectlyRecognizableInsn(t0_pat, ctx.cfg) &&
              IsDirectlyRecognizableInsn(s0_reg_pat, ctx.cfg)) {
            std::vector<RtlRegNote> s0_reg_notes = base_s0_notes;
            s0_reg_notes.push_back(RtlRegNote{
                .kind = RtlMachineMode::kRegDead,
                .list_op = RtlOp::kExprList,
                .datum = t_expr,
            });
            variants.push_back(ConsumerSplitVariant{
                .repl_insns =
                    {
                        FormatSplitSubInsn(t0_pat, /*notes=*/{}),
                        FormatSplitSubInsn(s0_reg_pat, s0_reg_notes),
                        FormatSplitSubInsn(s1_pat, s1_notes_rev),
                    },
                .added_temps = {temp_regno},
            });
          }
        }
        const RtlExpr s0_pat = RtlExpr::MakeSet(dn.datum, src);
        if (IsDirectlyRecognizableInsn(s0_pat, ctx.cfg)) {
          variants.push_back(ConsumerSplitVariant{
              .repl_insns =
                  {
                      FormatSplitSubInsn(s0_pat, s0_notes_rev),
                      FormatSplitSubInsn(s1_pat, s1_notes_rev),
                  },
              .added_temps = {},
          });
        }

        bool accepted_k = false;
        for (const ConsumerSplitVariant& var : variants) {
          BlockBuildResult br;
          if (!SpliceWidenedDefIntoBlock(tent_blocks[b], k, var.repl_insns, var.added_temps, r,
                                         &br)) {
            continue;
          }
          RtlControlFlowGraph trial = tent_cfg;
          std::vector<BlockBuildResult> trial_blocks = tent_blocks;
          trial_blocks[b] = std::move(br);
          trial.rpo_blocks[b] = trial_blocks[b].block;
          const int trial_next_reg = tent_next_reg + static_cast<int>(var.added_temps.size());
          rebuild_sideband(trial_blocks, trial_next_reg, &trial);

          const CombineReplayResult rg =
              VerifyCombineReplay(trial, combine_cfg_x, profile, DispatchMode::kGranularPass);
          if (!rg.pointer_regnos_match ||
              !std::includes(cur_bad_gran.begin(), cur_bad_gran.end(), rg.mismatched_blocks.begin(),
                             rg.mismatched_blocks.end())) {
            continue;
          }
          const CombineReplayResult rf = VerifyCombineReplay(trial, combine_cfg_x, profile,
                                                             DispatchMode::kGccCombineInstructions);
          if (!rf.pointer_regnos_match ||
              !std::includes(cur_bad_full.begin(), cur_bad_full.end(), rf.mismatched_blocks.begin(),
                             rf.mismatched_blocks.end())) {
            continue;
          }

          tent_cfg = std::move(trial);
          tent_blocks = std::move(trial_blocks);
          tent_next_reg = trial_next_reg;
          split_ks_in_b.insert(k);
          accepted_k = true;
          if (!rf.mismatched_blocks.contains(b) && !rg.mismatched_blocks.contains(b)) {
            cur_bad_gran = rg.mismatched_blocks;
            cur_bad_full = rf.mismatched_blocks;
            resolved_b = true;
          }
          break;
        }
        if (accepted_k) {
          break;
        }
      }
    }

    if (resolved_b) {
      *cand_cfg = std::move(tent_cfg);
      *built_blocks = std::move(tent_blocks);
      *next_fresh_reg = tent_next_reg;
      any_changed = true;
    }
  }
  return any_changed;
}

// Restores reachability of blocks orphaned when `combine` folded a conditional
// jump in block `u - 1` into an unconditional `(set (pc) (label_ref L))` with a
// trailing `BARRIER` (`combine.c:2357-2360`): expands the unconditional jump into
// a constant-folding conditional branch so `flow.c:638-688` keeps block `u` live.
void ExpandPredecessorsOfUnreachableBlocks(
    const RtlControlFlowGraph& combine_cfg_x, const CombineAnalysisContext& ctx,
    std::vector<absl::btree_map<size_t, SplitCandidate>>* block_active_splits,
    std::vector<BlockBuildResult>* built_blocks,
    absl::btree_map<size_t, PinnedJumpGuard>* pinned_jump_insns, int* next_fresh_reg) {
  const size_t n = combine_cfg_x.rpo_blocks.size();
  if (n < 2) {
    return;
  }
  for (size_t iter = 0; iter < n; ++iter) {
    std::vector<bool> reachable(n, false);
    std::vector<size_t> worklist = {0};
    reachable[0] = true;
    for (size_t wi = 0; wi < worklist.size(); ++wi) {
      const RtlBasicBlock& wb = (*built_blocks)[worklist[wi]].block;
      for (size_t s : wb.successors) {
        if (s < n && !reachable[s]) {
          reachable[s] = true;
          worklist.push_back(s);
        }
      }
      for (size_t s : wb.addr_vec_targets) {
        if (s < n && !reachable[s]) {
          reachable[s] = true;
          worklist.push_back(s);
        }
      }
    }

    bool expanded_any = false;
    for (size_t u = 1; u < n; ++u) {
      if (reachable[u] || !reachable[u - 1]) {
        continue;
      }
      const size_t prev_b = u - 1;
      const std::vector<ParsedBlockInsn>& parsed = ctx.parsed_blocks[prev_b];
      int last_real = -1;
      for (int k = static_cast<int>(parsed.size()) - 1; k >= 0; --k) {
        if (!parsed[static_cast<size_t>(k)].is_loop_note) {
          last_real = k;
          break;
        }
      }
      if (last_real < 0) {
        continue;
      }
      const RtlExpr& last_pat = parsed[static_cast<size_t>(last_real)].pn.pattern;
      if (!last_pat.IsSet() || last_pat.SetDest().op != RtlOp::kPc ||
          last_pat.SetSrc().op != RtlOp::kLabelRef ||
          !(*built_blocks)[prev_b].block.has_trailing_barrier) {
        continue;
      }
      const int t1 = (*next_fresh_reg)++;
      const RtlExpr t1_reg = RtlExpr::MakeReg(RtlMachineMode::kSi, t1);
      SplitCandidate guard_split{
          .tier = 1,
          .kind = 80,
          .label = "uncond_jump_reachability_guard",
          .patterns =
              {
                  RtlExpr::MakeSet(t1_reg, RtlExpr::MakeConstInt(1)),
                  RtlExpr::MakeSet(
                      RtlExpr::MakePc(),
                      RtlExpr::MakeIfThenElse(RtlExpr::MakeBinary(RtlOp::kNe, RtlMachineMode::kSi,
                                                                  t1_reg, RtlExpr::MakeConstInt(0)),
                                              last_pat.SetSrc(), RtlExpr::MakePc(),
                                              RtlMachineMode::kNone)),
              },
          .temp_pseudos = {t1},
      };
      PinnedJumpGuard pg{
          .insn_idx = static_cast<size_t>(last_real),
          .split = guard_split,
          .fallthrough_succ = u,
      };
      (*block_active_splits)[prev_b][pg.insn_idx] = std::move(guard_split);
      (*built_blocks)[prev_b] = BuildBlockWithSplits(combine_cfg_x.rpo_blocks[prev_b], parsed,
                                                     (*block_active_splits)[prev_b], ctx.cfg);
      ApplyPinnedJumpMetadata(pg, &(*built_blocks)[prev_b].block);
      if (std::find((*built_blocks)[u].block.predecessors.begin(),
                    (*built_blocks)[u].block.predecessors.end(),
                    prev_b) == (*built_blocks)[u].block.predecessors.end()) {
        (*built_blocks)[u].block.predecessors.push_back(prev_b);
      }
      (*pinned_jump_insns)[prev_b] = std::move(pg);
      expanded_any = true;
    }
    if (!expanded_any) {
      break;
    }
  }
}

// Identifies cross-block `reg_n_sets[r] == 1` pseudos referenced in block `b`
// that are defined in another block (Hazard #3 targeted `blamed_pseudos`).
absl::btree_set<int> FindCrossBlockSingleSetPseudosInBlock(size_t b, const RtlControlFlowGraph& cfg,
                                                           const CombineAnalysisContext& ctx) {
  absl::btree_set<int> defined_in_b;
  absl::btree_set<int> used_in_b;
  for (const ParsedBlockInsn& slot : ctx.parsed_blocks[b]) {
    if (slot.is_loop_note) {
      continue;
    }
    const RtlExpr& p = slot.pn.pattern;
    auto collect_def = [&](const RtlExpr& e) {
      if (e.IsSet() && e.SetDest().IsPseudoReg()) {
        defined_in_b.insert(e.SetDest().RegNo());
      }
    };
    if (p.op == RtlOp::kParallel) {
      for (const RtlExpr& ch : p.children) {
        collect_def(ch);
      }
    } else {
      collect_def(p);
    }
    p.Visit([&](const RtlExpr& n) {
      if (n.IsPseudoReg() && RegReferencedP(n, p, ctx.cfg)) {
        used_in_b.insert(n.RegNo());
      }
    });
  }
  absl::btree_set<int> blamed;
  for (int r : used_in_b) {
    if (defined_in_b.contains(r)) {
      continue;
    }
    const auto it = cfg.sideband.reg_n_sets.find(r);
    if (it != cfg.sideband.reg_n_sets.end() && it->second == 1) {
      blamed.insert(r);
    }
  }
  return blamed;
}

struct MemAccessSummary {
  bool known_base_offset = false;
  bool is_frame_or_sp = false;
  int base_regno = -1;
  bool known_symbol = false;
  std::string symbol_name;
  int64_t offset = 0;
  int64_t size = 0;
  RtlMachineMode mode = RtlMachineMode::kNone;
  bool is_unchanging = false;
  bool in_struct = false;
  bool is_volatile = false;
  bool addr_varies = true;
};

int64_t ByteSizeForReorderMemMode(RtlMachineMode mode) {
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

// Mirrors `rtlanal.c:76-116` (`rtx_varies_p`) for pre-reload memory addresses.
bool RtxVariesPForReorder(const RtlExpr& expr) {
  switch (expr.op) {
    case RtlOp::kMem:
      return true;
    case RtlOp::kConst:
    case RtlOp::kConstInt:
    case RtlOp::kConstDouble:
    case RtlOp::kSymbolRef:
    case RtlOp::kLabelRef:
      return false;
    case RtlOp::kReg:
      return !(expr.IsArgPointerReg() || expr.RegNo() == 30);
    case RtlOp::kLoSum:
      return expr.children.size() < 2 || RtxVariesPForReorder(expr.children[1]);
    default:
      for (const RtlExpr& ch : expr.children) {
        if (RtxVariesPForReorder(ch)) {
          return true;
        }
      }
      return false;
  }
}

constexpr int kArgPointerBaseKey = -2;

MemAccessSummary ExtractMemAccessSummary(const RtlExpr& mem_expr) {
  MemAccessSummary access;
  access.mode = mem_expr.mode;
  access.size = ByteSizeForReorderMemMode(mem_expr.mode);
  access.is_unchanging = mem_expr.flags.unchanging;
  access.in_struct = mem_expr.flags.in_struct;
  access.is_volatile = mem_expr.flags.volatil;
  if (mem_expr.children.size() != 1) {
    return access;
  }
  const RtlExpr& addr = mem_expr.children[0];
  // Mirrors `rtlanal.c:174-175` (`rtx_addr_varies_p`).
  access.addr_varies = (mem_expr.mode == RtlMachineMode::kBlk) || RtxVariesPForReorder(addr);

  const RtlExpr* unwrapped = &addr;
  // Mirrors `sched.c:621-628, 762-774`: unwrap `LO_SUM` operand 1 before `CONST`.
  if (unwrapped->op == RtlOp::kLoSum && unwrapped->children.size() == 2) {
    unwrapped = &unwrapped->children[1];
  }
  if (unwrapped->op == RtlOp::kConst && unwrapped->children.size() == 1) {
    unwrapped = &unwrapped->children[0];
  }
  auto set_base_reg = [&](const RtlExpr& reg, int64_t off) {
    access.known_base_offset = true;
    const bool is_argp = reg.IsArgPointerReg();
    access.base_regno = is_argp ? kArgPointerBaseKey : reg.RegNo();
    // Mirrors `sched.c:636-668`: only `$sp` (29) and `$fp` (30) are exempt
    // from aliasing constant symbols (`$argp` is excluded).
    access.is_frame_or_sp = !is_argp && (reg.RegNo() == 29 || reg.RegNo() == 30);
    access.offset = off;
  };
  if (unwrapped->IsSymbolRef()) {
    access.known_symbol = true;
    access.symbol_name = unwrapped->SymbolName();
    access.offset = 0;
  } else if (unwrapped->op == RtlOp::kPlus && unwrapped->children.size() == 2 &&
             unwrapped->children[0].IsSymbolRef() && unwrapped->children[1].IsConstInt()) {
    access.known_symbol = true;
    access.symbol_name = unwrapped->children[0].SymbolName();
    access.offset = unwrapped->children[1].int_val;
  } else if (addr.IsReg()) {
    set_base_reg(addr, /*off=*/0);
  } else if (addr.op == RtlOp::kPlus && addr.children.size() == 2 && addr.children[0].IsReg() &&
             addr.children[1].IsConstInt()) {
    set_base_reg(addr.children[0], addr.children[1].int_val);
  }
  return access;
}

bool ByteRangesOverlap(int64_t off_x, int64_t size_x, int64_t off_y, int64_t size_y) {
  if (size_x <= 0 || size_y <= 0) {
    return true;
  }
  return !(off_x + size_x <= off_y || off_y + size_y <= off_x);
}

// Memory disambiguation mirroring `sched.c:632-882` (`memrefs_conflict_p`,
// `read_dependence`, `true_dependence`, `anti_dependence`, `output_dependence`).
bool MemAccessPairMayConflict(const MemAccessSummary& first, bool first_is_write,
                              const MemAccessSummary& second, bool second_is_write) {
  if (!first_is_write && !second_is_write) {
    return first.is_volatile && second.is_volatile;
  }
  if (first_is_write && !second_is_write && second.is_unchanging && !first.is_unchanging) {
    return false;
  }
  if (!first_is_write && second_is_write && first.is_unchanging) {
    return false;
  }
  if (first.is_volatile && second.is_volatile) {
    return true;
  }
  // `sched.c:834-839, 858-863, 876-881`: varying non-`QImode` `MEM_IN_STRUCT`
  // cannot alias a fixed non-`MEM_IN_STRUCT` scalar.
  if (first.in_struct && first.addr_varies && first.mode != RtlMachineMode::kQi &&
      !second.in_struct && !second.addr_varies) {
    return false;
  }
  if (second.in_struct && second.addr_varies && second.mode != RtlMachineMode::kQi &&
      !first.in_struct && !first.addr_varies) {
    return false;
  }
  // `sched.c:636-668`: `$sp`/`$fp` never conflicts with a constant symbol
  // (`$argp` is excluded).
  if ((first.is_frame_or_sp && second.known_symbol) ||
      (second.is_frame_or_sp && first.known_symbol)) {
    return false;
  }
  // `sched.c:762-778`: distinct constant symbols never conflict; same symbol
  // conflicts iff constant offset ranges overlap.
  if (first.known_symbol && second.known_symbol) {
    if (first.symbol_name != second.symbol_name) {
      return false;
    }
    return ByteRangesOverlap(first.offset, first.size, second.offset, second.size);
  }
  // `sched.c:632-634, 653-661, 689-692`: same base reg with constant offsets.
  if (first.known_base_offset && second.known_base_offset &&
      first.base_regno == second.base_regno) {
    return ByteRangesOverlap(first.offset, first.size, second.offset, second.size);
  }
  return true;
}

struct InsnReorderSummary {
  bool movable = true;
  bool is_call = false;
  bool reads_mem = false;
  bool writes_mem = false;
  std::vector<MemAccessSummary> mem_reads;
  std::vector<MemAccessSummary> mem_writes;
  absl::btree_set<int> read_regs;
  absl::btree_set<int> write_regs;
};

void AddRegWordsForReorder(const RtlExpr& reg_expr, const CombineTargetConfig& cfg,
                           absl::btree_set<int>* out_regs) {
  if (!reg_expr.IsReg() || reg_expr.IsArgPointerReg()) {
    return;
  }
  const int r = reg_expr.RegNo();
  if (r < 0) {
    return;
  }
  if (r >= kMipsFirstPseudoRegister) {
    out_regs->insert(r);
    return;
  }
  const int nregs =
      std::max(1, MipsHardRegNregs(r, reg_expr.mode, cfg.target_64bit, cfg.target_float64));
  for (int k = 0; k < nregs; ++k) {
    out_regs->insert(r + k);
  }
}

InsnReorderSummary SummarizeInsnForReorder(const ParsedBlockInsn& insn,
                                           const CombineTargetConfig& cfg) {
  InsnReorderSummary sum;
  if (insn.is_loop_note) {
    sum.movable = false;
    return sum;
  }
  const RtlExpr& pat = insn.pn.pattern;
  sum.is_call = pat.IsCallPattern();
  bool has_asm_or_trap = false;
  pat.Visit([&](const RtlExpr& node) {
    if (node.op == RtlOp::kAsmInput || node.op == RtlOp::kAsmOperands ||
        (node.op == RtlOp::kUnknown && node.raw_op == "trap_if")) {
      has_asm_or_trap = true;
    }
  });
  // Mirrors `sched.c:1943-1971`: `ASM_INPUT`, `ASM_OPERANDS`, `UNSPEC_VOLATILE`
  // (via `IsVolatileInsnP`), and `TRAP_IF` act as scheduling barriers.
  if (sum.is_call || has_asm_or_trap || pat.op == RtlOp::kCodeLabel || pat.op == RtlOp::kBarrier ||
      pat.op == RtlOp::kUse || pat.op == RtlOp::kClobber || pat.op == RtlOp::kReturn ||
      pat.op == RtlOp::kNote || IsVolatileInsnP(pat) ||
      (pat.IsSet() && pat.SetDest().op == RtlOp::kPc)) {
    sum.movable = false;
  }
  for (const RtlRegNote& note : insn.pn.reg_notes) {
    if (note.kind == RtlMachineMode::kRegLibcall || note.kind == RtlMachineMode::kRegRetval ||
        note.kind == RtlMachineMode::kRegNoConflict) {
      sum.movable = false;
      break;
    }
  }
  auto collect_reads = [&](const auto& self, const RtlExpr& e) -> void {
    if (e.op == RtlOp::kMem) {
      sum.reads_mem = true;
      sum.mem_reads.push_back(ExtractMemAccessSummary(e));
      for (const RtlExpr& ch : e.children) {
        self(self, ch);
      }
      return;
    }
    if (e.IsReg()) {
      AddRegWordsForReorder(e, cfg, &sum.read_regs);
      return;
    }
    for (const RtlExpr& ch : e.children) {
      self(self, ch);
    }
  };
  auto collect_elem = [&](const RtlExpr& elem) {
    if (elem.op == RtlOp::kSet && elem.children.size() == 2) {
      const RtlExpr& dst = elem.children[0];
      if (dst.op == RtlOp::kMem) {
        sum.writes_mem = true;
        sum.mem_writes.push_back(ExtractMemAccessSummary(dst));
        for (const RtlExpr& ch : dst.children) {
          collect_reads(collect_reads, ch);
        }
      } else if (dst.IsReg()) {
        AddRegWordsForReorder(dst, cfg, &sum.write_regs);
      } else if (dst.op == RtlOp::kSubreg && !dst.children.empty() && dst.children[0].IsReg()) {
        AddRegWordsForReorder(dst.children[0], cfg, &sum.write_regs);
        AddRegWordsForReorder(dst.children[0], cfg, &sum.read_regs);
      } else {
        collect_reads(collect_reads, dst);
      }
      collect_reads(collect_reads, elem.children[1]);
    } else if (elem.op == RtlOp::kClobber && !elem.children.empty()) {
      if (elem.children[0].IsReg()) {
        AddRegWordsForReorder(elem.children[0], cfg, &sum.write_regs);
      } else if (elem.children[0].op == RtlOp::kMem) {
        sum.writes_mem = true;
        sum.mem_writes.push_back(ExtractMemAccessSummary(elem.children[0]));
        for (const RtlExpr& ch : elem.children[0].children) {
          collect_reads(collect_reads, ch);
        }
      }
    } else {
      collect_reads(collect_reads, elem);
    }
  };
  if (pat.op == RtlOp::kParallel) {
    for (const RtlExpr& ch : pat.children) {
      collect_elem(ch);
    }
  } else {
    collect_elem(pat);
  }
  for (const RtlExpr& fu : insn.pn.call_fusage) {
    if (fu.op == RtlOp::kUse && !fu.children.empty()) {
      collect_reads(collect_reads, fu.children[0]);
    } else if (fu.op == RtlOp::kClobber && !fu.children.empty() && fu.children[0].IsReg()) {
      AddRegWordsForReorder(fu.children[0], cfg, &sum.write_regs);
    }
  }
  return sum;
}

bool RegSetsOverlap(const absl::btree_set<int>& a, const absl::btree_set<int>& b) {
  auto it_a = a.begin();
  auto it_b = b.begin();
  while (it_a != a.end() && it_b != b.end()) {
    if (*it_a == *it_b) return true;
    if (*it_a < *it_b) {
      ++it_a;
    } else {
      ++it_b;
    }
  }
  return false;
}

bool TouchesAnyHardReg(const InsnReorderSummary& s) {
  auto has_hard = [](const absl::btree_set<int>& regs) {
    return !regs.empty() && *regs.begin() < kMipsFirstPseudoRegister;
  };
  return has_hard(s.read_regs) || has_hard(s.write_regs);
}

// Mirrors `sched.c:632-882, 1911, 2222-2258`: checks dataflow/memory/call
// dependence between an earlier instruction `a` and a later instruction `d`.
bool InsnsConflictForReorder(const InsnReorderSummary& a, const InsnReorderSummary& d) {
  if (a.is_call && d.is_call) {
    return true;
  }
  const bool reg_conflict = RegSetsOverlap(a.write_regs, d.read_regs) ||
                            RegSetsOverlap(a.write_regs, d.write_regs) ||
                            RegSetsOverlap(a.read_regs, d.write_regs);
  if (a.is_call) {
    // `sched.c:2222-2258`: a `CALL_INSN` conflicts with memory accesses,
    // hard-register uses/defs, and explicit pattern register dataflow
    // (`sched_analyze_insn` at `sched.c:2246`, e.g., indirect call target).
    return !d.movable || d.reads_mem || d.writes_mem || TouchesAnyHardReg(d) || reg_conflict;
  }
  if (d.is_call) {
    return !a.movable || a.reads_mem || a.writes_mem || TouchesAnyHardReg(a) || reg_conflict;
  }
  if (!a.movable || !d.movable) {
    return true;
  }
  for (const MemAccessSummary& w : a.mem_writes) {
    for (const MemAccessSummary& r : d.mem_reads) {
      if (MemAccessPairMayConflict(w, /*first_is_write=*/true, r, /*second_is_write=*/false)) {
        return true;
      }
    }
    for (const MemAccessSummary& w2 : d.mem_writes) {
      if (MemAccessPairMayConflict(w, /*first_is_write=*/true, w2, /*second_is_write=*/true)) {
        return true;
      }
    }
  }
  for (const MemAccessSummary& r : a.mem_reads) {
    // `sched.c:807-812, 1911` (`read_dependence`): volatile reads conflict.
    for (const MemAccessSummary& r2 : d.mem_reads) {
      if (MemAccessPairMayConflict(r, /*first_is_write=*/false, r2, /*second_is_write=*/false)) {
        return true;
      }
    }
    for (const MemAccessSummary& w : d.mem_writes) {
      if (MemAccessPairMayConflict(r, /*first_is_write=*/false, w, /*second_is_write=*/true)) {
        return true;
      }
    }
  }
  return reg_conflict;
}

bool CanMoveInsnBeforePos(const std::vector<InsnReorderSummary>& sums, size_t c,
                          size_t insert_before) {
  if (c >= sums.size() || insert_before > sums.size() || !sums[c].movable || sums[c].is_call) {
    return false;
  }
  if (c < insert_before) {
    for (size_t k = c + 1; k < insert_before; ++k) {
      if (InsnsConflictForReorder(sums[c], sums[k])) {
        return false;
      }
    }
    return true;
  }
  for (size_t k = insert_before; k < c; ++k) {
    if (InsnsConflictForReorder(sums[k], sums[c])) {
      return false;
    }
  }
  return true;
}

std::vector<size_t> BuildMoveBeforePermutation(size_t m, size_t c, size_t insert_before) {
  std::vector<size_t> order;
  order.reserve(m);
  for (size_t i = 0; i < m; ++i) {
    if (i == c) {
      continue;
    }
    if (i == insert_before) {
      order.push_back(c);
    }
    order.push_back(i);
  }
  return order;
}

// Emits a dataflow-legal permutation hoisting `def_y` before `k` (or `def_r` /
// `def_r`'s nearest dataflow producer) when a distributive bitfield
// `(M: T = R & low_mask, ..., def_y: Y = ..., U: D = T op Y)` pair
// (`combine.c:1737-1885, 6752-6761`) had `def_y` scheduled after `M` or `def_r`.
void CollectDistributiveHoistOrdersForBlock(size_t b, const std::vector<ParsedBlockInsn>& parsed,
                                            const std::vector<InsnReorderSummary>& sums,
                                            const CombineAnalysisContext& ctx,
                                            absl::btree_set<std::vector<size_t>>* seen_perms,
                                            std::vector<std::vector<size_t>>* perms) {
  const size_t m = parsed.size();
  for (size_t k = 0; k + 2 < m && perms->size() < kMaxOrderGuidancePerms; ++k) {
    const std::optional<DistributiveBitfieldMatch> match =
        MatchDistributiveBitfieldPair(k, parsed, ctx);
    if (!match.has_value()) {
      continue;
    }
    const size_t u = match->u;
    const RtlMachineMode mode = match->mode;
    const RtlExpr& r_reg = match->r_reg;
    const RtlExpr& y_reg = match->y_reg;
    const UHostWideInt low_mask = match->low_mask;
    const UHostWideInt mode_mask =
        (mode == RtlMachineMode::kDi) ? ~UHostWideInt{0} : UHostWideInt{0xffffffffU};
    const UHostWideInt nz_y = ctx.insn_states[b][u].NonzeroBits(y_reg, mode, ctx.cfg) & mode_mask;
    const UHostWideInt comb_u = (low_mask | nz_y) & mode_mask;
    if (nz_y == 0 || (nz_y & low_mask) != 0 || comb_u == mode_mask || comb_u <= 0xffffU) {
      continue;
    }
    auto emit_hoist = [&](size_t from_pos, size_t before_pos) {
      if (perms->size() >= kMaxOrderGuidancePerms || from_pos <= before_pos ||
          !CanMoveInsnBeforePos(sums, from_pos, before_pos)) {
        return;
      }
      std::vector<size_t> order = BuildMoveBeforePermutation(m, from_pos, before_pos);
      if (seen_perms->insert(order).second) {
        perms->push_back(std::move(order));
      }
    };
    if (u > k + 1) {
      std::optional<size_t> def_y;
      bool single_def_y = true;
      for (size_t mid = k + 1; mid < u; ++mid) {
        if (parsed[mid].is_loop_note) {
          continue;
        }
        if (RegSetP(y_reg, parsed[mid].pn.pattern, ctx.cfg)) {
          if (def_y.has_value()) {
            single_def_y = false;
            break;
          }
          def_y = mid;
        }
      }
      if (single_def_y && def_y.has_value()) {
        emit_hoist(*def_y, k);
      }
    }
    // Also hoist `def_y` ahead of `def_r` when `def_r < def_y < k` so
    // `TryResolveDistributiveBitfieldPair` can place `I1: R = R op Y`
    // immediately after `def_r` (`combine.c:10060-10072` `get_last_value`).
    std::optional<size_t> def_r;
    for (size_t i = k; i > 0; --i) {
      const ParsedBlockInsn& prev = parsed[i - 1];
      if (!prev.is_loop_note && prev.pn.pattern.IsSet() &&
          RtxEqualP(prev.pn.pattern.SetDest(), r_reg)) {
        def_r = i - 1;
        break;
      }
    }
    if (def_r.has_value() && *def_r + 1 < k) {
      std::optional<size_t> def_y_early;
      bool single_def_y = true;
      for (size_t mid = *def_r + 1; mid < k; ++mid) {
        if (parsed[mid].is_loop_note) {
          continue;
        }
        if (RegSetP(y_reg, parsed[mid].pn.pattern, ctx.cfg)) {
          if (def_y_early.has_value()) {
            single_def_y = false;
            break;
          }
          def_y_early = mid;
        }
      }
      if (single_def_y && def_y_early.has_value()) {
        // Derive hoist targets strictly from dataflow: the earliest slot
        // `<= *def_r` to which `def_y_early` can legally move (immediately
        // after `def_y_early`'s last in-block dataflow producer/conflict, where
        // `sched1` marks `def_y_early` ready), plus `*def_r` itself.
        std::vector<size_t> hoist_targets;
        size_t earliest_ready_y = *def_r;
        while (earliest_ready_y > 0 &&
               CanMoveInsnBeforePos(sums, *def_y_early, earliest_ready_y - 1)) {
          --earliest_ready_y;
        }
        if (earliest_ready_y < *def_r) {
          hoist_targets.push_back(earliest_ready_y);
        }
        hoist_targets.push_back(*def_r);

        // Check whether moving `def_y_early` before `def_r` leaves zero
        // intervening insns between `def_r` and `k`: if so, `combine.c:812,914`
        // (`all_adjacent`) would bypass `use_crosses_set_p` and collapse `def_r`
        // into `newi2pat`. Pair the hoist with a nearby independent separator
        // `sep > u` placed between `def_r` and `k` when legal.
        const bool would_be_adjacent = (*def_r + 2 == k);
        if (would_be_adjacent) {
          for (size_t sep = u + 1; sep < m && perms->size() < kMaxOrderGuidancePerms; ++sep) {
            if (parsed[sep].is_loop_note || !CanMoveInsnBeforePos(sums, sep, k)) {
              continue;
            }
            for (size_t target_y : hoist_targets) {
              if (perms->size() >= kMaxOrderGuidancePerms || *def_y_early <= target_y ||
                  !CanMoveInsnBeforePos(sums, *def_y_early, target_y)) {
                continue;
              }
              std::vector<size_t> order;
              order.reserve(m);
              for (size_t i = 0; i < m; ++i) {
                if (i == *def_y_early || i == sep) continue;
                if (i == target_y) order.push_back(*def_y_early);
                if (i == k) order.push_back(sep);
                order.push_back(i);
              }
              if (order.size() == m && seen_perms->insert(order).second) {
                perms->push_back(std::move(order));
              }
            }
            break;
          }
        }
        for (size_t target_y : hoist_targets) {
          emit_hoist(*def_y_early, target_y);
        }
      }
    }
  }
}

// Computes up to `kMaxOrderGuidancePerms` pass-agnostic dataflow-legal
// permutations of block `b` that eliminate an unintended adjacency combination
// `(A, B)` (`combine.c:1273-1292`) or hoist a late-scheduled `Y` definition
// ahead of a distributive bitfield split (`combine.c:1737-1885`).
std::vector<std::vector<size_t>> ComputePreferredOrdersForBlock(
    size_t b, const RtlControlFlowGraph& combine_cfg_x, const CompilationProfile& profile,
    bool require_full_mode, const CombineAnalysisContext& ctx) {
  std::vector<std::vector<size_t>> perms;
  const std::vector<ParsedBlockInsn>& parsed = ctx.parsed_blocks[b];
  const size_t m = parsed.size();
  if (m < 3) {
    return perms;
  }
  std::vector<InsnReorderSummary> sums;
  sums.reserve(m);
  for (size_t i = 0; i < m; ++i) {
    sums.push_back(SummarizeInsnForReorder(parsed[i], ctx.cfg));
  }
  absl::btree_set<std::vector<size_t>> seen_perms;
  CollectDistributiveHoistOrdersForBlock(b, parsed, sums, ctx, &seen_perms, &perms);

  std::vector<combine_model::CombineSuccessEvent> events = ctx.base_granular_replay.successes;
  if (require_full_mode) {
    events.insert(events.end(), ctx.base_full_replay.successes.begin(),
                  ctx.base_full_replay.successes.end());
  }
  auto try_add_order = [&](const std::vector<size_t>& order) {
    if (perms.size() >= kMaxOrderGuidancePerms || seen_perms.contains(order)) {
      return;
    }
    RtlControlFlowGraph trial = combine_cfg_x;
    trial.rpo_blocks[b].instructions.clear();
    trial.rpo_blocks[b].rtl_insns.clear();
    for (size_t idx : order) {
      trial.rpo_blocks[b].AddInsn(parsed[idx].orig_insn);
    }
    if (ReplayMatchesBothModes(trial, trial, profile, require_full_mode)) {
      seen_perms.insert(order);
      perms.push_back(order);
    }
  };

  absl::btree_set<std::tuple<int, int, int>> seen_triples;
  for (const auto& ev : events) {
    if (ev.block_idx != b || ev.i2_orig_idx < 0 || ev.i3_orig_idx < 0 ||
        ev.i2_orig_idx >= ev.i3_orig_idx) {
      continue;
    }
    if (!seen_triples.insert({ev.i1_orig_idx, ev.i2_orig_idx, ev.i3_orig_idx}).second) {
      continue;
    }
    const size_t pos_a = static_cast<size_t>(ev.i2_orig_idx);
    const size_t pos_b = static_cast<size_t>(ev.i3_orig_idx);
    // Scan outward by proximity from `pos_b` with intra-block dataflow checks
    // so valid separators near `(pos_a, pos_b)` are never starved by earlier
    // illegal cross-call/dependent instructions.
    std::vector<size_t> cand_cs;
    cand_cs.reserve(m);
    for (size_t dist = 1; dist < m; ++dist) {
      if (pos_b >= dist) {
        cand_cs.push_back(pos_b - dist);
      }
      if (pos_b + dist < m) {
        cand_cs.push_back(pos_b + dist);
      }
    }
    for (size_t c : cand_cs) {
      if (perms.size() >= kMaxOrderGuidancePerms) {
        break;
      }
      if (c == pos_a || c == pos_b ||
          (ev.i1_orig_idx >= 0 && c == static_cast<size_t>(ev.i1_orig_idx)) ||
          !CanMoveInsnBeforePos(sums, c, pos_b)) {
        continue;
      }
      try_add_order(BuildMoveBeforePermutation(m, c, pos_b));
    }
    // Try hoisting a `MEM`-reading `i1` or `i2` ahead of an earlier non-aliasing
    // `MEM` store `s` (`combine.c:917` `use_crosses_set_p` / `mem_last_set`),
    // OR hoisting a non-constant pure pseudo `i1`/`i2` ahead of an earlier
    // `CALL_INSN` `s` (`combine.c:929` `INSN_CUID(insn) < last_call_cuid`).
    std::vector<size_t> hoist_cands;
    if (ev.i1_orig_idx >= 0 && ev.i1_orig_idx < ev.i2_orig_idx) {
      hoist_cands.push_back(static_cast<size_t>(ev.i1_orig_idx));
    }
    hoist_cands.push_back(pos_a);
    for (size_t h_pos : hoist_cands) {
      if (!sums[h_pos].movable || perms.size() >= kMaxOrderGuidancePerms) {
        continue;
      }
      if (sums[h_pos].reads_mem && !sums[h_pos].writes_mem) {
        for (size_t s = h_pos; s-- > 0 && perms.size() < kMaxOrderGuidancePerms;) {
          if (sums[s].writes_mem && CanMoveInsnBeforePos(sums, h_pos, s)) {
            try_add_order(BuildMoveBeforePermutation(m, h_pos, s));
          }
        }
      } else if (!sums[h_pos].reads_mem && !sums[h_pos].writes_mem) {
        for (size_t s = h_pos; s-- > 0 && perms.size() < kMaxOrderGuidancePerms;) {
          if (sums[s].is_call && CanMoveInsnBeforePos(sums, h_pos, s)) {
            try_add_order(BuildMoveBeforePermutation(m, h_pos, s));
          }
        }
      }
    }
  }
  return perms;
}

}  // namespace

StageStepOutput InvertTryCombineWithChoices(const RtlControlFlowGraph& combine_cfg_x,
                                            const CompilationProfile& profile,
                                            const StageAssignments& assignments,
                                            const StageGuidance& guidance,
                                            bool require_both_dispatch_modes) {
  StageStepOutput out;
  if (const absl::Status valid = ValidateCombineInputCfg(combine_cfg_x); !valid.ok()) {
    out.ok = false;
    out.conflict.failing_stage = PipelineStage::kStage7Combine;
    out.conflict.is_global_conflict = true;
    out.conflict.reason = std::string(valid.message());
    return out;
  }

  const size_t n = combine_cfg_x.rpo_blocks.size();
  out.output_block_to_input_blocks = MakeIdentityBlockProvenance(n);
  out.output_insn_to_input_insn.resize(n);
  out.output_insn_must_precede.resize(n);

  const CombineTargetConfig cfg = CombineTargetConfig::FromProfile(profile);
  // `-O0` passthrough (`toplev.c:3003`): `combine` never runs when `optimize <= 0`.
  if (cfg.optimize_level <= 0) {
    out.ok = true;
    out.cfg = combine_cfg_x;
    out.cfg.pass = RtlPassKind::kFlow;
    for (size_t b = 0; b < n; ++b) {
      const size_t m = std::max(combine_cfg_x.rpo_blocks[b].instructions.size(),
                                combine_cfg_x.rpo_blocks[b].rtl_insns.size());
      out.output_insn_to_input_insn[b].reserve(m);
      for (size_t k = 0; k < m; ++k) {
        out.output_insn_to_input_insn[b].push_back(k);
      }
    }
    return out;
  }

  const CombineAnalysisContext ctx = AnalyzeCombineContext(combine_cfg_x, profile);
  const bool require_full_mode =
      require_both_dispatch_modes || ctx.base_full_replay.exact_match ||
      (!ctx.base_granular_replay.exact_match &&
       ctx.base_granular_replay.mismatched_blocks == ctx.base_full_replay.mismatched_blocks &&
       ctx.base_granular_replay.pointer_regnos_match == ctx.base_full_replay.pointer_regnos_match);
  int next_fresh_reg = ctx.next_fresh_reg;
  absl::btree_set<int> claimed_phantoms;
  absl::btree_set<int> claimed_spill_phantoms;
  int remaining_unaccessed_frame_bytes = ctx.unaccessed_top_frame_bytes;

  // Phase 1: Enumerate per-instruction split alternatives and pick active split
  // according to `assignments` (Tier-1 default at `alt == 0`, Tier-2 unsplit at `alt == 0`).
  std::vector<absl::btree_map<size_t, SplitCandidate>> block_active_splits(n);
  std::vector<BlockBuildResult> built_blocks(n);
  std::vector<int> all_added_temps;

  for (size_t b = 0; b < n; ++b) {
    const bool suppress_choices = guidance.suppress_choice_blocks.contains(b);
    const std::vector<ParsedBlockInsn>& parsed = ctx.parsed_blocks[b];
    for (size_t k = 0; k < parsed.size(); ++k) {
      const SplitTempAllocator alloc{next_fresh_reg,          &ctx.phantom_pointer_pool,
                                     &claimed_phantoms,       &ctx.phantom_spill_pool,
                                     &claimed_spill_phantoms, remaining_unaccessed_frame_bytes};
      std::vector<SplitCandidate> cands;
      AddSignExtendMemSubwordCopySplits(b, k, parsed, ctx, alloc, &cands);
      AddCombineRefPreservingRmwSplit(parsed[k], ctx, &cands);
      AddReversedRegDeadDestCopySplit(parsed[k], ctx, alloc, &cands);
      std::vector<SplitCandidate> insn_cands =
          EnumerateInsnSplitCandidates(parsed[k], ctx.insn_states[b][k], ctx.cfg, alloc);
      cands.insert(cands.end(), std::make_move_iterator(insn_cands.begin()),
                   std::make_move_iterator(insn_cands.end()));
      AddBranchZeroSccWithZeroInitSplits(b, k, parsed, ctx, alloc, &cands);
      if (cands.empty()) {
        continue;
      }
      std::vector<SplitCandidate> tier1;
      std::vector<SplitCandidate> tier2;
      for (SplitCandidate& c : cands) {
        if (c.tier == 1) {
          tier1.push_back(std::move(c));
        } else if (!suppress_choices) {
          tier2.push_back(std::move(c));
        }
      }
      if (tier1.empty() && tier2.empty()) {
        continue;
      }
      // Build ranked choice menu (`std::nullopt` represents unsplit).
      std::vector<std::optional<SplitCandidate>> menu;
      uint8_t choice_kind = 0;
      std::string choice_label;
      if (!tier1.empty()) {
        choice_kind = tier1[0].kind;
        choice_label = tier1[0].label;
        menu.push_back(std::move(tier1[0]));
        menu.push_back(std::nullopt);
        for (size_t i = 1; i < tier1.size(); ++i) {
          menu.push_back(std::move(tier1[i]));
        }
        for (SplitCandidate& c : tier2) {
          menu.push_back(std::move(c));
        }
      } else {
        choice_kind = tier2[0].kind;
        choice_label = tier2[0].label;
        menu.push_back(std::nullopt);
        for (SplitCandidate& c : tier2) {
          menu.push_back(std::move(c));
        }
      }
      const uint64_t choice_id =
          (static_cast<uint64_t>(b) << 32) | (static_cast<uint64_t>(k) << 8) | choice_kind;
      if (!suppress_choices && menu.size() > 1) {
        ChoicePoint cp;
        cp.stage = PipelineStage::kStage7Combine;
        cp.choice_id = choice_id;
        // Strict `pipeline_search.cc:229, 270` invariant: never put cross-block
        // pseudos into `ChoiceScope::pseudo_regs`.
        cp.scope.block_indices.insert(b);
        cp.num_alternatives = menu.size();
        cp.debug_label = absl::StrCat("b", b, "_i", k, "_", choice_label);
        out.choice_points.push_back(std::move(cp));
      }
      const size_t alt = std::min(LookupChoiceAssignment(assignments, choice_id), menu.size() - 1);
      if (menu[alt].has_value()) {
        const SplitCandidate& chosen = *menu[alt];
        next_fresh_reg += static_cast<int>(chosen.temp_pseudos.size());
        claimed_phantoms.insert(chosen.used_phantom_ptrs.begin(), chosen.used_phantom_ptrs.end());
        claimed_spill_phantoms.insert(chosen.used_phantom_spills.begin(),
                                      chosen.used_phantom_spills.end());
        remaining_unaccessed_frame_bytes =
            std::max(0, remaining_unaccessed_frame_bytes - chosen.frame_size_reduction_bytes);
        block_active_splits[b][k] = chosen;
      }
    }
    built_blocks[b] =
        BuildBlockWithSplits(combine_cfg_x.rpo_blocks[b], parsed, block_active_splits[b], ctx.cfg);
  }

  // Restore reachability of any block orphaned by a folded unconditional jump
  // (`combine.c:2357-2360` + `flow.c:638-688`).
  absl::btree_map<size_t, PinnedJumpGuard> pinned_jump_insns;
  ExpandPredecessorsOfUnreachableBlocks(combine_cfg_x, ctx, &block_active_splits, &built_blocks,
                                        &pinned_jump_insns, &next_fresh_reg);

  auto collect_temps_excluding = [&](std::optional<size_t> skip_b) {
    std::vector<int> temps;
    for (size_t bi = 0; bi < n; ++bi) {
      if (skip_b.has_value() && bi == *skip_b) {
        continue;
      }
      temps.insert(temps.end(), built_blocks[bi].added_temps.begin(),
                   built_blocks[bi].added_temps.end());
    }
    return temps;
  };
  auto collect_extra_sets_excluding = [&](std::optional<size_t> skip_b) {
    std::vector<int> extras;
    for (size_t bi = 0; bi < n; ++bi) {
      if (skip_b.has_value() && bi == *skip_b) {
        continue;
      }
      extras.insert(extras.end(), built_blocks[bi].extra_set_regs.begin(),
                    built_blocks[bi].extra_set_regs.end());
    }
    return extras;
  };
  auto collect_frame_reduction_excluding = [&](std::optional<size_t> skip_b) {
    int total = 0;
    for (size_t bi = 0; bi < n; ++bi) {
      if (skip_b.has_value() && bi == *skip_b) {
        continue;
      }
      total += built_blocks[bi].frame_size_reduction_bytes;
    }
    return total;
  };
  auto rebuild_claimed_phantoms = [&]() {
    claimed_phantoms.clear();
    claimed_spill_phantoms.clear();
    for (size_t bi = 0; bi < n; ++bi) {
      claimed_phantoms.insert(built_blocks[bi].used_phantoms.begin(),
                              built_blocks[bi].used_phantoms.end());
      claimed_spill_phantoms.insert(built_blocks[bi].used_spill_phantoms.begin(),
                                    built_blocks[bi].used_spill_phantoms.end());
    }
  };
  all_added_temps = collect_temps_excluding(std::nullopt);
  std::vector<int> all_extra_sets = collect_extra_sets_excluding(std::nullopt);

  // Phase 2: Assemble candidate CFG and run fast batch `combine_model` replay.
  RtlControlFlowGraph cand_cfg = combine_cfg_x;
  RtlControlFlowGraph expected_cfg = combine_cfg_x;
  for (size_t b = 0; b < n; ++b) {
    cand_cfg.rpo_blocks[b] = built_blocks[b].block;
    SyncExpectedHeadUseBlock(b, combine_cfg_x, ctx, block_active_splits[b], &expected_cfg);
  }
  ReconstructPreCombineSideband(combine_cfg_x, all_added_temps, all_extra_sets, next_fresh_reg,
                                &cand_cfg, collect_frame_reduction_excluding(std::nullopt));

  absl::btree_map<size_t, absl::btree_map<size_t, std::vector<int>>> dead_note_diffs_by_block;
  // Fast path: 1 replay call verifies the entire function!
  if (!ReplayMatchesBothModes(cand_cfg, expected_cfg, profile, require_full_mode)) {
    const CombineReplayResult batch_gran =
        VerifyCombineReplay(cand_cfg, expected_cfg, profile, DispatchMode::kGranularPass);
    const CombineReplayResult batch_full =
        require_full_mode ? VerifyCombineReplay(cand_cfg, expected_cfg, profile,
                                                DispatchMode::kGccCombineInstructions)
                          : CombineReplayResult{.exact_match = true, .pointer_regnos_match = true};
    absl::btree_set<size_t> bad_blocks = batch_gran.mismatched_blocks;
    bad_blocks.insert(batch_full.mismatched_blocks.begin(), batch_full.mismatched_blocks.end());
    if (!batch_gran.pointer_regnos_match || !batch_full.pointer_regnos_match) {
      for (size_t b = 0; b < n; ++b) {
        if (!block_active_splits[b].empty()) {
          bad_blocks.insert(b);
        }
      }
    }

    // Phase 3a: Per-bad-block rollback & individual split verification (Hazards #4-#6)
    // across all bad blocks AND any block whose active split defines a cross-block
    // pseudo referenced in `bad_blocks` (under `kGranularPass`, `try_combine` at
    // `combine.c:2345` populates `reg_nonzero_bits[r]` on the split block without
    // pre-pass global OR, which can poison a downstream consumer block).
    absl::btree_set<int> bad_referenced_pseudos;
    for (size_t b : bad_blocks) {
      for (const ParsedBlockInsn& slot : ctx.parsed_blocks[b]) {
        if (slot.is_loop_note) {
          continue;
        }
        slot.pn.pattern.Visit([&](const RtlExpr& node) {
          if (node.IsPseudoReg()) {
            bad_referenced_pseudos.insert(node.RegNo());
          }
        });
      }
    }
    absl::btree_set<size_t> rollback_blocks = bad_blocks;
    if (!bad_referenced_pseudos.empty()) {
      for (size_t b = 0; b < n; ++b) {
        if (rollback_blocks.contains(b) || block_active_splits[b].empty()) {
          continue;
        }
        const auto pj_it = pinned_jump_insns.find(b);
        for (const auto& [k, cand] : block_active_splits[b]) {
          if (pj_it != pinned_jump_insns.end() && k == pj_it->second.insn_idx) {
            continue;
          }
          if (k >= ctx.parsed_blocks[b].size() || ctx.parsed_blocks[b][k].is_loop_note) {
            continue;
          }
          const RtlExpr& pat = ctx.parsed_blocks[b][k].pn.pattern;
          bool sets_bad_pseudo = false;
          auto check_set = [&](const RtlExpr& s) {
            if (!s.IsSet()) {
              return;
            }
            const RtlExpr* dst = &s.SetDest();
            if (dst->op == RtlOp::kSubreg && !dst->children.empty()) {
              dst = &dst->children[0];
            }
            if (dst->IsPseudoReg() && bad_referenced_pseudos.contains(dst->RegNo())) {
              sets_bad_pseudo = true;
            }
          };
          if (pat.op == RtlOp::kParallel) {
            for (const RtlExpr& ch : pat.children) {
              check_set(ch);
            }
          } else {
            check_set(pat);
          }
          if (!sets_bad_pseudo && cand.kind == 76 && !cand.patterns.empty()) {
            cand.patterns[0].Visit([&](const RtlExpr& node) {
              if (node.IsPseudoReg() && bad_referenced_pseudos.contains(node.RegNo())) {
                sets_bad_pseudo = true;
              }
            });
          }
          if (sets_bad_pseudo) {
            rollback_blocks.insert(b);
            break;
          }
        }
      }
    }

    auto rebuild_temps = [&]() {
      all_added_temps = collect_temps_excluding(std::nullopt);
      all_extra_sets = collect_extra_sets_excluding(std::nullopt);
      ReconstructPreCombineSideband(combine_cfg_x, all_added_temps, all_extra_sets, next_fresh_reg,
                                    &cand_cfg, collect_frame_reduction_excluding(std::nullopt));
    };
    absl::btree_map<size_t, absl::btree_map<size_t, SplitCandidate>> orig_splits_by_block;
    for (size_t b : rollback_blocks) {
      const auto pj_it = pinned_jump_insns.find(b);
      const PinnedJumpGuard* pinned_jump =
          (pj_it != pinned_jump_insns.end()) ? &pj_it->second : nullptr;
      orig_splits_by_block[b] = block_active_splits[b];
      block_active_splits[b].clear();
      if (pinned_jump != nullptr) {
        block_active_splits[b][pinned_jump->insn_idx] = pinned_jump->split;
      }
      built_blocks[b] = BuildBlockWithSplits(combine_cfg_x.rpo_blocks[b], ctx.parsed_blocks[b],
                                             block_active_splits[b], ctx.cfg);
      if (pinned_jump != nullptr) {
        ApplyPinnedJumpMetadata(*pinned_jump, &built_blocks[b].block);
      }
      cand_cfg.rpo_blocks[b] = built_blocks[b].block;
      SyncExpectedHeadUseBlock(b, combine_cfg_x, ctx, block_active_splits[b], &expected_cfg);
    }
    rebuild_temps();
    rebuild_claimed_phantoms();

    const absl::btree_set<size_t> base_bad_gran =
        VerifyCombineReplay(cand_cfg, expected_cfg, profile, DispatchMode::kGranularPass)
            .mismatched_blocks;
    const absl::btree_set<size_t> base_bad_full =
        require_full_mode ? VerifyCombineReplay(cand_cfg, expected_cfg, profile,
                                                DispatchMode::kGccCombineInstructions)
                                .mismatched_blocks
                          : absl::btree_set<size_t>{};

    for (size_t b : rollback_blocks) {
      const auto pj_it = pinned_jump_insns.find(b);
      const PinnedJumpGuard* pinned_jump =
          (pj_it != pinned_jump_insns.end()) ? &pj_it->second : nullptr;
      for (const auto& [k, cand] : orig_splits_by_block[b]) {
        if (pinned_jump != nullptr && k == pinned_jump->insn_idx) {
          continue;
        }
        block_active_splits[b][k] = cand;
        BlockBuildResult trial_br = BuildBlockWithSplits(
            combine_cfg_x.rpo_blocks[b], ctx.parsed_blocks[b], block_active_splits[b], ctx.cfg);
        if (pinned_jump != nullptr) {
          ApplyPinnedJumpMetadata(*pinned_jump, &trial_br.block);
        }
        cand_cfg.rpo_blocks[b] = trial_br.block;
        SyncExpectedHeadUseBlock(b, combine_cfg_x, ctx, block_active_splits[b], &expected_cfg);
        std::vector<int> trial_temps = collect_temps_excluding(b);
        trial_temps.insert(trial_temps.end(), trial_br.added_temps.begin(),
                           trial_br.added_temps.end());
        std::vector<int> trial_extra_sets = collect_extra_sets_excluding(b);
        trial_extra_sets.insert(trial_extra_sets.end(), trial_br.extra_set_regs.begin(),
                                trial_br.extra_set_regs.end());
        ReconstructPreCombineSideband(
            combine_cfg_x, trial_temps, trial_extra_sets, next_fresh_reg, &cand_cfg,
            collect_frame_reduction_excluding(b) + trial_br.frame_size_reduction_bytes);
        const CombineReplayResult rg =
            VerifyCombineReplay(cand_cfg, expected_cfg, profile, DispatchMode::kGranularPass);
        const bool ok_g = !rg.mismatched_blocks.contains(b) && rg.pointer_regnos_match &&
                          std::includes(base_bad_gran.begin(), base_bad_gran.end(),
                                        rg.mismatched_blocks.begin(), rg.mismatched_blocks.end());
        bool ok_f = true;
        if (ok_g && require_full_mode) {
          const CombineReplayResult rf = VerifyCombineReplay(cand_cfg, expected_cfg, profile,
                                                             DispatchMode::kGccCombineInstructions);
          ok_f = !rf.mismatched_blocks.contains(b) && rf.pointer_regnos_match &&
                 std::includes(base_bad_full.begin(), base_bad_full.end(),
                               rf.mismatched_blocks.begin(), rf.mismatched_blocks.end());
        }
        if (ok_g && ok_f) {
          built_blocks[b] = std::move(trial_br);
          rebuild_temps();
        } else {
          block_active_splits[b].erase(k);
          cand_cfg.rpo_blocks[b] = built_blocks[b].block;
          SyncExpectedHeadUseBlock(b, combine_cfg_x, ctx, block_active_splits[b], &expected_cfg);
          rebuild_temps();
        }
      }
      rebuild_claimed_phantoms();
    }

    // Phase 3b: Non-idempotency Hazard #1 / #2 resolution for any block that still
    // mismatches (or leaks `pointer_regnos`) in either active dispatch mode.
    for (size_t b : bad_blocks) {
      const auto pj_it = pinned_jump_insns.find(b);
      const PinnedJumpGuard* pinned_jump =
          (pj_it != pinned_jump_insns.end()) ? &pj_it->second : nullptr;
      const CombineReplayResult after_b_gran =
          VerifyCombineReplay(cand_cfg, expected_cfg, profile, DispatchMode::kGranularPass);
      bool needs_resolve =
          after_b_gran.mismatched_blocks.contains(b) || !after_b_gran.pointer_regnos_match;
      if (!needs_resolve && require_full_mode) {
        const CombineReplayResult after_b_full = VerifyCombineReplay(
            cand_cfg, expected_cfg, profile, DispatchMode::kGccCombineInstructions);
        needs_resolve =
            after_b_full.mismatched_blocks.contains(b) || !after_b_full.pointer_regnos_match;
      }
      if (needs_resolve) {
        const std::vector<int> other_temps = collect_temps_excluding(b);
        const std::vector<int> other_extra_sets = collect_extra_sets_excluding(b);
        absl::btree_map<size_t, std::vector<int>> block_dead_diffs;
        if (TryResolveNonIdempotentBlock(b, expected_cfg, profile, require_full_mode, ctx,
                                         other_temps, other_extra_sets, pinned_jump, &cand_cfg,
                                         &built_blocks[b], &next_fresh_reg, &claimed_phantoms,
                                         &block_dead_diffs)) {
          rebuild_temps();
          rebuild_claimed_phantoms();
        } else if (!block_dead_diffs.empty()) {
          dead_note_diffs_by_block[b] = std::move(block_dead_diffs);
        }
      }
    }

    // Phase 3c: Cross-block `set_nonzero_bits_and_sign_copies` mask widening
    // (`combine.c:528-544, 718-789`) when a residual `kGccCombineInstructions`
    // mismatch is driven by a multi-set cross-block pseudo's pre-pass mask.
    if (require_full_mode && TryResolveCrossBlockNonzeroMasks(
                                 expected_cfg, profile, ctx, block_active_splits, pinned_jump_insns,
                                 &next_fresh_reg, &cand_cfg, &built_blocks)) {
      rebuild_temps();
      rebuild_claimed_phantoms();
    }
  }

  // Final verification & minimal 1-block `ConflictWitness` emission if still rejected.
  CombineReplayResult final_replay =
      VerifyCombineReplay(cand_cfg, expected_cfg, profile, DispatchMode::kGranularPass);
  if (final_replay.exact_match && require_full_mode) {
    final_replay =
        VerifyCombineReplay(cand_cfg, expected_cfg, profile, DispatchMode::kGccCombineInstructions);
  }
  if (!final_replay.exact_match) {
    const size_t first_bad =
        final_replay.mismatched_blocks.empty() ? 0 : *final_replay.mismatched_blocks.begin();
    out.ok = false;
    out.cfg = std::move(cand_cfg);
    out.cfg.pass = RtlPassKind::kFlow;
    out.conflict.failing_stage = PipelineStage::kStage7Combine;
    out.conflict.blamed_blocks.insert(first_bad);
    // Populate `blamed_pseudos` ONLY for genuinely cross-block Hazard #3 drift
    // (where `first_bad` itself had zero `combine_model` successes across all
    // required dispatch modes).
    auto has_block_success = [&](const CombineReplayResult& rep) {
      return std::any_of(
          rep.successes.begin(), rep.successes.end(),
          [&](const combine_model::CombineSuccessEvent& ev) { return ev.block_idx == first_bad; });
    };
    const bool block_had_success = has_block_success(ctx.base_granular_replay) ||
                                   (require_full_mode && has_block_success(ctx.base_full_replay));
    const bool base_mismatched =
        ctx.base_granular_replay.mismatched_blocks.contains(first_bad) ||
        (require_full_mode && ctx.base_full_replay.mismatched_blocks.contains(first_bad));
    if (base_mismatched && !block_had_success) {
      out.conflict.blamed_pseudos =
          FindCrossBlockSingleSetPseudosInBlock(first_bad, combine_cfg_x, ctx);
    }
    out.conflict.reason = absl::StrCat("combine_model replay mismatch in block ", first_bad, ": ",
                                       final_replay.first_diff_detail);
    if (const auto dit = dead_note_diffs_by_block.find(first_bad);
        dit != dead_note_diffs_by_block.end() && !dit->second.empty()) {
      out.conflict.preferred_block_dead_note_orders[first_bad] = dit->second;
    }
    if (!guidance.skip_order_guidance_blocks.contains(first_bad)) {
      std::vector<std::vector<size_t>> orders =
          ComputePreferredOrdersForBlock(first_bad, combine_cfg_x, profile, require_full_mode, ctx);
      if (!orders.empty()) {
        out.conflict.preferred_block_insn_orders[first_bad] = std::move(orders);
      }
    }
    return out;
  }

  for (size_t b = 0; b < n; ++b) {
    out.output_insn_to_input_insn[b] = std::move(built_blocks[b].insn_prov);
    out.output_insn_must_precede[b] = std::move(built_blocks[b].must_precede);
  }
  out.ok = true;
  out.cfg = std::move(cand_cfg);
  out.cfg.pass = RtlPassKind::kFlow;
  return out;
}

absl::StatusOr<RtlControlFlowGraph> InvertTryCombineCfg(const RtlControlFlowGraph& combine_cfg_x,
                                                        const CompilationProfile& profile) {
  const StageStepOutput step =
      InvertTryCombineWithChoices(combine_cfg_x, profile, /*assignments=*/{}, /*guidance=*/{});
  if (!step.ok) {
    return absl::InvalidArgumentError(step.conflict.reason);
  }
  return step.cfg;
}

RtlControlFlowGraph InvertTryCombine(const RtlControlFlowGraph& combine_cfg_x,
                                     const CompilationProfile& profile) {
  absl::StatusOr<RtlControlFlowGraph> res = InvertTryCombineCfg(combine_cfg_x, profile);
  if (!res.ok()) {
    return {};
  }
  return *std::move(res);
}

}  // namespace rom_nom_nom::lifter
