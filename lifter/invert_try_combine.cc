#include "lifter/invert_try_combine.h"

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
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "lifter/combine_model.h"
#include "lifter/mips_reg_alloc_common.h"
#include "lifter/pipeline_search.h"
#include "lifter/rtl_cfg_utils.h"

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

struct CombineAnalysisContext {
  CombineTargetConfig cfg;
  int next_fresh_reg = kMipsFirstUserPseudoRegister;
  std::vector<int> phantom_pointer_pool;
  absl::btree_set<int> target_pointer_regnos;
  absl::btree_set<int> used_pseudos;
  std::vector<std::vector<ParsedBlockInsn>> parsed_blocks;
  std::vector<std::vector<CombineValueState>> insn_states;
  CombineReplayResult base_granular_replay;
  CombineReplayResult base_full_replay;
};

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
    ctx.target_pointer_regnos.insert(r);
    max_reg = std::max(max_reg, r + 1);
    if (r >= kMipsFirstUserPseudoRegister && !ctx.used_pseudos.contains(r)) {
      ctx.phantom_pointer_pool.push_back(r);
    }
  }
  std::sort(ctx.phantom_pointer_pool.begin(), ctx.phantom_pointer_pool.end());
  ctx.phantom_pointer_pool.erase(
      std::unique(ctx.phantom_pointer_pool.begin(), ctx.phantom_pointer_pool.end()),
      ctx.phantom_pointer_pool.end());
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
};

struct SplitTempAllocator {
  int next_fresh_reg = kMipsFirstUserPseudoRegister;
  const std::vector<int>* phantom_pool = nullptr;
  const absl::btree_set<int>* claimed_phantoms = nullptr;
  const absl::btree_set<int>* target_pointer_regnos = nullptr;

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
};

bool IsPointerBaseReg(const RtlExpr& expr, const absl::btree_set<int>* ptr_regnos) {
  if (expr.op != RtlOp::kReg) {
    return false;
  }
  const int r = expr.RegNo();
  // Initial `REGNO_POINTER_FLAG` hard/virtual registers (`emit-rtl.c:3268-3276`).
  if (r == kStackPointerRegnum || r == kFramePointerRegnum || r == kArgPointerRegnum ||
      (r >= kFirstPseudoRegister && r < kMipsFirstUserPseudoRegister)) {
    return true;
  }
  return ptr_regnos != nullptr && ptr_regnos->contains(r);
}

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
      out->push_back(SplitCandidate{
          .tier = 1,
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
      if (p0.has_value() && p1.has_value()) {
        const RtlExpr t1_reg = RtlExpr::MakeReg(pm, *p0);
        const RtlExpr t2_reg = RtlExpr::MakeReg(pm, *p1);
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
            .temp_pseudos = {*p0, *p1},
            .used_phantom_ptrs = {*p0, *p1},
        });
      }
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
      if (!p0.has_value()) {
        return;
      }
      if (!IsSmallInt(rhs.int_val) || IsLargeInt(rhs.int_val)) {
        const int t1 = alloc.PeekFresh(0);
        const RtlExpr t1_reg = RtlExpr::MakeReg(pm, t1);
        const RtlExpr t2_reg = RtlExpr::MakeReg(pm, *p0);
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
            .temp_pseudos = {t1, *p0},
            .used_phantom_ptrs = {*p0},
        });
      } else if (rhs.int_val != -32768) {
        const RtlExpr t1_reg = RtlExpr::MakeReg(pm, *p0);
        out->push_back(SplitCandidate{
            .tier = 2,
            .kind = 22,
            .label = "mem_plus_small_int",
            .patterns =
                {
                    RtlExpr::MakeSet(t1_reg, RtlExpr::MakeBinary(RtlOp::kPlus, pm, base, rhs)),
                    make_i3(t1_reg),
                },
            .temp_pseudos = {*p0},
            .used_phantom_ptrs = {*p0},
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

// Non-pointer `reg_scan` guard (`regclass.c:1805-1832`): when `combine` folded an
// `alloca` alignment sequence `((sp + C + 7) >> 3) << 3` into `(set D (plus sp C))`
// (or a non-pointer expression into a `reg_scan_mark_refs` pointer-propagation form),
// `D` is NOT in `target_pointer_regnos`, so replaying directly would make `reg_scan`
// spuriously set `REGNO_POINTER_FLAG(D)`.
void AddPointerNonPropagationSplits(const RtlExpr& dst, const RtlExpr& src,
                                    const CombineTargetConfig& cfg, const SplitTempAllocator& alloc,
                                    std::vector<SplitCandidate>* out) {
  // Verbatim `regclass.c:1805-1808`: `REG_USERVAR_P` (`dst.flags.volatil`) is never
  // marked by `reg_scan_mark_refs`.
  if (!dst.IsPseudoReg() || dst.flags.volatil || alloc.target_pointer_regnos == nullptr ||
      alloc.target_pointer_regnos->contains(dst.RegNo())) {
    return;
  }
  const RtlMachineMode m = dst.mode;
  if (m != RtlMachineMode::kSi && !(m == RtlMachineMode::kDi && cfg.target_64bit)) {
    return;
  }
  auto is_sym_const_lbl = [](const RtlExpr& e) {
    return e.op == RtlOp::kConst || e.op == RtlOp::kSymbolRef || e.op == RtlOp::kLabelRef;
  };

  // Verbatim `regclass.c:1809-1815`: bare pointer `REG`, or `(plus|lo_sum ptr_reg const_int)`.
  const RtlExpr* ptr_reg = nullptr;
  const RtlExpr* offset_expr = nullptr;
  RtlOp arith_op = RtlOp::kUnknown;
  if (src.op == RtlOp::kReg && IsPointerBaseReg(src, alloc.target_pointer_regnos)) {
    ptr_reg = &src;
  } else if ((src.op == RtlOp::kPlus || src.op == RtlOp::kLoSum) && src.children.size() == 2 &&
             src.children[1].op == RtlOp::kConstInt &&
             IsPointerBaseReg(src.children[0], alloc.target_pointer_regnos)) {
    ptr_reg = &src.children[0];
    offset_expr = &src.children[1];
    arith_op = src.op;
  }

  if (ptr_reg == nullptr) {
    // Verbatim `regclass.c:1816-1827`: `CONST`/`SYMBOL_REF`/`LABEL_REF`, `HIGH(sym)`,
    // or `(plus|lo_sum x sym)` — emit a phantom-backed `(xor p0 0)` barrier only if
    // a phantom pointer is available in `target_pointer_regnos` (`xorsi3` /
    // `TARGET_64BIT` `xordi3_immed` both pass direct `recog`).
    const bool triggers_sym_ptr =
        is_sym_const_lbl(src) ||
        (src.op == RtlOp::kHigh && !src.children.empty() && is_sym_const_lbl(src.children[0])) ||
        ((src.op == RtlOp::kPlus || src.op == RtlOp::kLoSum) && src.children.size() == 2 &&
         is_sym_const_lbl(src.children[1]));
    if (triggers_sym_ptr) {
      if (const std::optional<int> p0 = alloc.PeekPhantom(0); p0.has_value()) {
        const RtlExpr p0_reg = RtlExpr::MakeReg(m, *p0);
        out->push_back(SplitCandidate{
            .tier = 1,
            .kind = 27,
            .label = "sym_ptr_nonprop_xor0_barrier",
            .patterns =
                {
                    RtlExpr::MakeSet(p0_reg, src),
                    RtlExpr::MakeSet(
                        dst, RtlExpr::MakeBinary(RtlOp::kXor, m, p0_reg, RtlExpr::MakeConstInt(0))),
                },
            .temp_pseudos = {*p0},
            .used_phantom_ptrs = {*p0},
        });
      }
    }
    return;
  }

  // Authentic 3-insn GCC `alloca` 8-byte alignment fold (`((sp + C + 7) >> 3) << 3`).
  // Gated on `ModeBitSize(m) <= 32` (`combine.c:6825-6828`: 32-bit `HOST_BITS_PER_WIDE_INT`).
  if (ModeBitSize(m) <= 32 && arith_op == RtlOp::kPlus && ptr_reg->RegNo() == kStackPointerRegnum &&
      offset_expr != nullptr && offset_expr->op == RtlOp::kConstInt &&
      (offset_expr->int_val & 7) == 0 && offset_expr->int_val >= -32768 &&
      offset_expr->int_val <= 32760) {
    if (const std::optional<int> p0 = alloc.PeekPhantom(0); p0.has_value()) {
      const int t1 = alloc.PeekFresh(0);
      const RtlExpr p0_reg = RtlExpr::MakeReg(m, *p0);
      const RtlExpr t1_reg = RtlExpr::MakeReg(m, t1);
      out->push_back(SplitCandidate{
          .tier = 1,
          .kind = 25,
          .label = "alloca_sp_align8_fold",
          .patterns =
              {
                  RtlExpr::MakeSet(
                      p0_reg, RtlExpr::MakeBinary(RtlOp::kPlus, m, *ptr_reg,
                                                  RtlExpr::MakeConstInt(offset_expr->int_val + 7))),
                  RtlExpr::MakeSet(t1_reg, RtlExpr::MakeBinary(RtlOp::kLshiftrt, m, p0_reg,
                                                               RtlExpr::MakeConstInt(3))),
                  RtlExpr::MakeSet(dst, RtlExpr::MakeBinary(RtlOp::kAshift, m, t1_reg,
                                                            RtlExpr::MakeConstInt(3))),
              },
          .temp_pseudos = {*p0, t1},
          .used_phantom_ptrs = {*p0},
      });
    }
  }

  // General 2-insn `reg_scan` non-propagation barrier: `(xor P 0)` is NOT propagated
  // by `reg_scan_mark_refs` (`regclass.c:1805`), passes direct `recog` for both
  // `SImode` (`xorsi3`) and `TARGET_64BIT` `DImode` (`xordi3_immed`), and folds
  // back to `P` in `combine`.
  const int t1 = alloc.PeekFresh(0);
  const RtlExpr t1_reg = RtlExpr::MakeReg(m, t1);
  RtlExpr i3_src =
      (offset_expr == nullptr) ? t1_reg : RtlExpr::MakeBinary(arith_op, m, t1_reg, *offset_expr);
  out->push_back(SplitCandidate{
      .tier = 1,
      .kind = 26,
      .label = "ptr_nonprop_xor0_barrier",
      .patterns =
          {
              RtlExpr::MakeSet(
                  t1_reg, RtlExpr::MakeBinary(RtlOp::kXor, m, *ptr_reg, RtlExpr::MakeConstInt(0))),
              RtlExpr::MakeSet(dst, std::move(i3_src)),
          },
      .temp_pseudos = {t1},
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
      out->push_back(SplitCandidate{
          .tier = 1,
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
    if (all_rest_clobbers && set0.SetDest().op == RtlOp::kMem && !set0.SetDest().flags.volatil &&
        set0.SetSrc().op == RtlOp::kFix && set0.SetSrc().children.size() == 1 &&
        set0.SetSrc().children[0].op == RtlOp::kReg) {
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
    }
  } else if (pat.IsSet()) {
    const RtlExpr& dst = pat.SetDest();
    const RtlExpr& src = pat.SetSrc();

    AddExtendAndMemSplits(dst, src, state, cfg, alloc, &out);
    AddPointerNonPropagationSplits(dst, src, cfg, alloc, &out);
    AddTarget64AndFpSplits(dst, src, cfg, alloc, &out);
    AddSccAndTier2Splits(dst, src, state, cfg, alloc, &out);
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
          // `recog_for_combine` (`combine.c:8445-8446`) recreates `REG_UNUSED (scratch)`
          // via `new_i3_notes`; mirror onto `i2` when `i2` is a `PARALLEL` with clobbers.
          if (cand.patterns[0].op == RtlOp::kParallel) {
            groups[0].push_back(note);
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
    groups[static_cast<size_t>(use_idx)].push_back(RtlRegNote{
        .kind = RtlMachineMode::kRegDead,
        .list_op = RtlOp::kExprList,
        .datum = temp_reg,
    });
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
  std::vector<int> extra_set_regs;
};

BlockBuildResult BuildBlockWithSplits(const RtlBasicBlock& orig_blk,
                                      const std::vector<ParsedBlockInsn>& parsed,
                                      const absl::btree_map<size_t, SplitCandidate>& active_splits,
                                      const CombineTargetConfig& cfg) {
  BlockBuildResult res;
  res.block = orig_blk;
  res.block.instructions.clear();
  res.block.rtl_insns.clear();
  for (size_t k = 0; k < parsed.size(); ++k) {
    const auto it = active_splits.find(k);
    if (it != active_splits.end()) {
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
        continue;
      }
    }
    res.block.AddInsn(parsed[k].orig_insn);
    res.insn_prov.push_back(k);
  }
  return res;
}

void ReconstructPreCombineSideband(const RtlControlFlowGraph& combine_cfg_x,
                                   const std::vector<int>& added_temps,
                                   const std::vector<int>& extra_set_regs, int next_fresh_reg,
                                   RtlControlFlowGraph* out_cfg) {
  out_cfg->pass = RtlPassKind::kFlow;
  out_cfg->sideband = combine_cfg_x.sideband;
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
    out_cfg->sideband.reg_n_sets[r] += 1;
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

// Hazard #1 distributive bitfield-mask 2->3 inverse (`combine.c:apply_distributive_law`
// + `find_split_point`): undoes a 3->2 split where `(R | Y) & (low_mask | high_mask)`
// was split into `M: T = R & low_mask` (or `zero_extend(subreg R)`) followed by
// `U: D = T | Y`, exposing `R` directly to an earlier wider mask `(set R (and R K1))`.
bool TryResolveDistributiveBitfieldPair(
    size_t b, const RtlControlFlowGraph& combine_cfg_x, const CompilationProfile& profile,
    bool require_full_mode, const CombineAnalysisContext& ctx,
    const absl::btree_set<size_t>& before_bad_gran, const absl::btree_set<size_t>& before_bad_full,
    const std::vector<int>& other_blocks_temps, const std::vector<int>& other_blocks_extra_sets,
    int next_fresh_reg, RtlControlFlowGraph* working, BlockBuildResult* out_blk_res) {
  const std::vector<ParsedBlockInsn>& parsed = ctx.parsed_blocks[b];
  const size_t m = parsed.size();
  for (size_t k = 0; k + 1 < m; ++k) {
    if (parsed[k].is_loop_note || parsed[k + 1].is_loop_note) {
      continue;
    }
    const RtlExpr& p_m = parsed[k].pn.pattern;
    const RtlExpr& p_u = parsed[k + 1].pn.pattern;
    if (!p_m.IsSet() || !p_u.IsSet()) {
      continue;
    }
    const RtlExpr& t_reg = p_m.SetDest();
    if (!t_reg.IsPseudoReg() || t_reg.mode != RtlMachineMode::kSi) {
      continue;
    }
    const RtlExpr* r_ptr = nullptr;
    UHostWideInt low_mask = 0;
    const RtlExpr& m_src = p_m.SetSrc();
    if (m_src.op == RtlOp::kAnd && m_src.mode == RtlMachineMode::kSi &&
        m_src.children.size() == 2 && m_src.children[0].op == RtlOp::kReg &&
        m_src.children[0].mode == RtlMachineMode::kSi && m_src.children[1].op == RtlOp::kConstInt &&
        m_src.children[1].int_val > 0 && m_src.children[1].int_val <= 0xffff) {
      r_ptr = &m_src.children[0];
      low_mask = static_cast<UHostWideInt>(m_src.children[1].int_val);
    } else if (m_src.op == RtlOp::kZeroExtend && m_src.mode == RtlMachineMode::kSi &&
               m_src.children.size() == 1 && m_src.children[0].op == RtlOp::kSubreg &&
               m_src.children[0].children.size() == 1 &&
               m_src.children[0].children[0].op == RtlOp::kReg &&
               m_src.children[0].children[0].mode == RtlMachineMode::kSi &&
               (m_src.children[0].mode == RtlMachineMode::kQi ||
                m_src.children[0].mode == RtlMachineMode::kHi)) {
      r_ptr = &m_src.children[0].children[0];
      low_mask = (m_src.children[0].mode == RtlMachineMode::kQi) ? 0xffU : 0xffffU;
    }
    if (r_ptr == nullptr || RtxEqualP(*r_ptr, t_reg)) {
      continue;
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
      continue;
    }

    const RtlExpr& d_reg = p_u.SetDest();
    const RtlExpr& u_src = p_u.SetSrc();
    if (d_reg.op != RtlOp::kReg || d_reg.mode != RtlMachineMode::kSi || u_src.op != RtlOp::kIor ||
        u_src.mode != RtlMachineMode::kSi || u_src.children.size() != 2) {
      continue;
    }
    const RtlExpr* y_ptr = nullptr;
    if (RtxEqualP(u_src.children[0], t_reg) && u_src.children[1].op == RtlOp::kReg &&
        u_src.children[1].mode == RtlMachineMode::kSi) {
      y_ptr = &u_src.children[1];
    } else if (RtxEqualP(u_src.children[1], t_reg) && u_src.children[0].op == RtlOp::kReg &&
               u_src.children[0].mode == RtlMachineMode::kSi) {
      y_ptr = &u_src.children[0];
    }
    if (y_ptr == nullptr || RtxEqualP(*y_ptr, t_reg) || RtxEqualP(*y_ptr, r_reg)) {
      continue;
    }
    const RtlExpr& y_reg = *y_ptr;
    bool t_dies_at_u = false;
    bool y_dies_at_u = false;
    for (const RtlRegNote& n : parsed[k + 1].pn.reg_notes) {
      if (n.kind == RtlMachineMode::kRegDead && RtxEqualP(n.datum, t_reg)) {
        t_dies_at_u = true;
      } else if (n.kind == RtlMachineMode::kRegDead && RtxEqualP(n.datum, y_reg)) {
        y_dies_at_u = true;
      }
    }
    if (!t_dies_at_u) {
      continue;
    }

    const UHostWideInt nz_y =
        ctx.insn_states[b][k].NonzeroBits(y_reg, RtlMachineMode::kSi, ctx.cfg);
    if (nz_y == 0 || (nz_y & low_mask) != 0) {
      continue;
    }
    const UHostWideInt comb_u = low_mask | nz_y;
    if (comb_u == 0xffffffffU || comb_u <= 0xffffU) {
      continue;
    }
    const int64_t combined_mask = static_cast<int64_t>(static_cast<HostWideInt>(comb_u));

    const RtlExpr i1_pat = RtlExpr::MakeSet(
        r_reg, RtlExpr::MakeBinary(RtlOp::kIor, RtlMachineMode::kSi, r_reg, y_reg));
    const RtlExpr i2_pat = RtlExpr::MakeSet(t_reg, RtlExpr::MakeConstInt(combined_mask));
    const RtlExpr i3_pat = RtlExpr::MakeSet(
        d_reg, RtlExpr::MakeBinary(RtlOp::kAnd, RtlMachineMode::kSi, r_reg, t_reg));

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
    for (const RtlRegNote& n : parsed[k + 1].pn.reg_notes) {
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
    for (size_t i = 0; i < m; ++i) {
      if (i == insert_i1_at) {
        i1_idx = br.block.instructions.size();
        br.block.AddInsn(FormatSplitSubInsn(i1_pat, i1_notes));
        br.insn_prov.push_back(k);
      }
      if (i == k) {
        const size_t i2_idx = br.block.instructions.size();
        br.block.AddInsn(FormatSplitSubInsn(i2_pat, i2_notes));
        br.insn_prov.push_back(k);
        const size_t i3_idx = br.block.instructions.size();
        br.block.AddInsn(FormatSplitSubInsn(i3_pat, i3_notes));
        br.insn_prov.push_back(k + 1);
        br.must_precede.emplace_back(i1_idx, i3_idx);
        br.must_precede.emplace_back(i2_idx, i3_idx);
        ++i;  // Skip `k + 1` (replaced by `i3`).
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
bool TryResolveNonIdempotentBlock(size_t b, const RtlControlFlowGraph& combine_cfg_x,
                                  const CompilationProfile& profile, bool require_full_mode,
                                  const CombineAnalysisContext& ctx,
                                  const std::vector<int>& other_blocks_temps,
                                  const std::vector<int>& other_blocks_extra_sets,
                                  const PinnedJumpGuard* pinned_jump, RtlControlFlowGraph* working,
                                  BlockBuildResult* out_blk_res, int* next_fresh_reg,
                                  absl::btree_set<int>* claimed_phantoms) {
  const std::vector<ParsedBlockInsn>& parsed = ctx.parsed_blocks[b];
  const size_t m = parsed.size();
  const SplitTempAllocator alloc{*next_fresh_reg, &ctx.phantom_pointer_pool, claimed_phantoms,
                                 &ctx.target_pointer_regnos};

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
  //    to break an unintended fresh `LOG_LINK` or `reg_scan` pointer propagation.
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

  // 2. Hazard #2: adjacency-separator hoisting (`[..., A, M, B, ..., C', ...]`).
  for (const auto& ev : ctx.base_granular_replay.successes) {
    if (ev.block_idx != b || ev.i2_orig_idx < 0 || ev.i3_orig_idx < 0 ||
        ev.i2_orig_idx >= ev.i3_orig_idx) {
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
  if (TryResolveDistributiveBitfieldPair(
          b, combine_cfg_x, profile, require_full_mode, ctx, before_bad_gran, before_bad_full,
          other_blocks_temps, other_blocks_extra_sets, *next_fresh_reg, working, out_blk_res)) {
    return true;
  }

  // 4. Delayed-death XOR-cancellation guard (`combine.c:3143-3182, 10620`):
  //    When a later use of pseudo `X` folded away during pass 1, `distribute_notes`
  //    moved `REG_DEAD X` backward onto an earlier consumer `i3`, making `(i2, i3)`
  //    freshly combinable on replay. Extending `X`'s lifetime to a subsequent
  //    `(set Y rhs)` via `t1 = rhs; t2 = xor(t1, X); Y = xor(t2, X)` keeps `X` live
  //    at `i3` (blocking `(i2, i3)`) and cancels back to `(set Y rhs)` with
  //    `REG_DEAD X` restored onto `i3`.
  std::vector<combine_model::CombineSuccessEvent> fresh_events = ctx.base_granular_replay.successes;
  if (require_full_mode) {
    fresh_events.insert(fresh_events.end(), ctx.base_full_replay.successes.begin(),
                        ctx.base_full_replay.successes.end());
  }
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
      if (!pat.IsSet() || pat.SetDest().op != RtlOp::kReg || pat.SetDest().mode != x_reg.mode ||
          pat.SetDest().RegNo() == x_reg.RegNo() || pat.SetSrc().IsCallPattern() ||
          IsVolatileInsnP(pat)) {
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

// Computes up to `kMaxOrderGuidancePerms` pass-agnostic valid permutations of
// block `b` that eliminate an unintended adjacency combination `(A, B)`.
std::vector<std::vector<size_t>> ComputePreferredOrdersForBlock(
    size_t b, const RtlControlFlowGraph& combine_cfg_x, const CompilationProfile& profile,
    const CombineAnalysisContext& ctx) {
  std::vector<std::vector<size_t>> perms;
  const std::vector<ParsedBlockInsn>& parsed = ctx.parsed_blocks[b];
  const size_t m = parsed.size();
  if (m < 3) {
    return perms;
  }
  for (const auto& ev : ctx.base_granular_replay.successes) {
    if (ev.block_idx != b || ev.i2_orig_idx < 0 || ev.i3_orig_idx < 0 ||
        ev.i2_orig_idx >= ev.i3_orig_idx) {
      continue;
    }
    const size_t pos_b = static_cast<size_t>(ev.i3_orig_idx);
    for (size_t c = 0; c < m && perms.size() < kMaxOrderGuidancePerms; ++c) {
      if (c == static_cast<size_t>(ev.i2_orig_idx) || c == pos_b || parsed[c].is_loop_note ||
          parsed[c].pn.pattern.IsCallPattern() || parsed[c].pn.pattern.op == RtlOp::kUse ||
          (parsed[c].pn.pattern.IsSet() && parsed[c].pn.pattern.SetDest().op == RtlOp::kPc)) {
        continue;
      }
      // Build permutation placing `c` immediately before `pos_b`.
      std::vector<size_t> order;
      order.reserve(m);
      for (size_t i = 0; i < m; ++i) {
        if (i == c) {
          continue;
        }
        if (i == pos_b) {
          order.push_back(c);
        }
        order.push_back(i);
      }
      RtlControlFlowGraph trial = combine_cfg_x;
      trial.rpo_blocks[b].instructions.clear();
      trial.rpo_blocks[b].rtl_insns.clear();
      for (size_t idx : order) {
        trial.rpo_blocks[b].AddInsn(parsed[idx].orig_insn);
      }
      const CombineReplayResult r =
          VerifyCombineReplay(trial, trial, profile, DispatchMode::kGranularPass);
      if (r.exact_match) {
        perms.push_back(std::move(order));
      }
    }
  }
  return perms;
}

}  // namespace

StageStepOutput InvertTryCombineWithChoices(const RtlControlFlowGraph& combine_cfg_x,
                                            const CompilationProfile& profile,
                                            const StageAssignments& assignments,
                                            const StageGuidance& guidance) {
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
      ctx.base_full_replay.exact_match ||
      (!ctx.base_granular_replay.exact_match &&
       ctx.base_granular_replay.mismatched_blocks == ctx.base_full_replay.mismatched_blocks &&
       ctx.base_granular_replay.pointer_regnos_match == ctx.base_full_replay.pointer_regnos_match);
  int next_fresh_reg = ctx.next_fresh_reg;
  absl::btree_set<int> claimed_phantoms;

  // Phase 1: Enumerate per-instruction split alternatives and pick active split
  // according to `assignments` (Tier-1 default at `alt == 0`, Tier-2 unsplit at `alt == 0`).
  std::vector<absl::btree_map<size_t, SplitCandidate>> block_active_splits(n);
  std::vector<BlockBuildResult> built_blocks(n);
  std::vector<int> all_added_temps;

  for (size_t b = 0; b < n; ++b) {
    const bool suppress_choices = guidance.suppress_choice_blocks.contains(b);
    const std::vector<ParsedBlockInsn>& parsed = ctx.parsed_blocks[b];
    for (size_t k = 0; k < parsed.size(); ++k) {
      const SplitTempAllocator alloc{next_fresh_reg, &ctx.phantom_pointer_pool, &claimed_phantoms,
                                     &ctx.target_pointer_regnos};
      std::vector<SplitCandidate> cands =
          EnumerateInsnSplitCandidates(parsed[k], ctx.insn_states[b][k], ctx.cfg, alloc);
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
  auto rebuild_claimed_phantoms = [&]() {
    claimed_phantoms.clear();
    for (size_t bi = 0; bi < n; ++bi) {
      claimed_phantoms.insert(built_blocks[bi].used_phantoms.begin(),
                              built_blocks[bi].used_phantoms.end());
    }
  };
  all_added_temps = collect_temps_excluding(std::nullopt);
  std::vector<int> all_extra_sets = collect_extra_sets_excluding(std::nullopt);

  // Phase 2: Assemble candidate CFG and run fast batch `combine_model` replay.
  RtlControlFlowGraph cand_cfg = combine_cfg_x;
  for (size_t b = 0; b < n; ++b) {
    cand_cfg.rpo_blocks[b] = built_blocks[b].block;
  }
  ReconstructPreCombineSideband(combine_cfg_x, all_added_temps, all_extra_sets, next_fresh_reg,
                                &cand_cfg);

  // Fast path: 1 replay call verifies the entire function!
  if (!ReplayMatchesBothModes(cand_cfg, combine_cfg_x, profile, require_full_mode)) {
    const CombineReplayResult batch_gran =
        VerifyCombineReplay(cand_cfg, combine_cfg_x, profile, DispatchMode::kGranularPass);
    const CombineReplayResult batch_full =
        require_full_mode ? VerifyCombineReplay(cand_cfg, combine_cfg_x, profile,
                                                DispatchMode::kGccCombineInstructions)
                          : CombineReplayResult{.exact_match = true, .pointer_regnos_match = true};
    absl::btree_set<size_t> bad_blocks = batch_gran.mismatched_blocks;
    bad_blocks.insert(batch_full.mismatched_blocks.begin(), batch_full.mismatched_blocks.end());
    if (!batch_gran.pointer_regnos_match || !batch_full.pointer_regnos_match) {
      for (size_t b = 0; b < n; ++b) {
        if (!block_active_splits[b].empty()) {
          bad_blocks.insert(b);
          continue;
        }
        for (const ParsedBlockInsn& slot : ctx.parsed_blocks[b]) {
          if (!slot.is_loop_note && slot.pn.pattern.IsSet() &&
              slot.pn.pattern.SetDest().IsPseudoReg() &&
              !ctx.target_pointer_regnos.contains(slot.pn.pattern.SetDest().RegNo())) {
            bad_blocks.insert(b);
            break;
          }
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
                                    &cand_cfg);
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
    }
    rebuild_temps();
    rebuild_claimed_phantoms();

    const absl::btree_set<size_t> base_bad_gran =
        VerifyCombineReplay(cand_cfg, combine_cfg_x, profile, DispatchMode::kGranularPass)
            .mismatched_blocks;
    const absl::btree_set<size_t> base_bad_full =
        require_full_mode ? VerifyCombineReplay(cand_cfg, combine_cfg_x, profile,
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
        std::vector<int> trial_temps = collect_temps_excluding(b);
        trial_temps.insert(trial_temps.end(), trial_br.added_temps.begin(),
                           trial_br.added_temps.end());
        std::vector<int> trial_extra_sets = collect_extra_sets_excluding(b);
        trial_extra_sets.insert(trial_extra_sets.end(), trial_br.extra_set_regs.begin(),
                                trial_br.extra_set_regs.end());
        ReconstructPreCombineSideband(combine_cfg_x, trial_temps, trial_extra_sets, next_fresh_reg,
                                      &cand_cfg);
        const CombineReplayResult rg =
            VerifyCombineReplay(cand_cfg, combine_cfg_x, profile, DispatchMode::kGranularPass);
        const bool ok_g = !rg.mismatched_blocks.contains(b) && rg.pointer_regnos_match &&
                          std::includes(base_bad_gran.begin(), base_bad_gran.end(),
                                        rg.mismatched_blocks.begin(), rg.mismatched_blocks.end());
        bool ok_f = true;
        if (ok_g && require_full_mode) {
          const CombineReplayResult rf = VerifyCombineReplay(cand_cfg, combine_cfg_x, profile,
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
          VerifyCombineReplay(cand_cfg, combine_cfg_x, profile, DispatchMode::kGranularPass);
      bool needs_resolve =
          after_b_gran.mismatched_blocks.contains(b) || !after_b_gran.pointer_regnos_match;
      if (!needs_resolve && require_full_mode) {
        const CombineReplayResult after_b_full = VerifyCombineReplay(
            cand_cfg, combine_cfg_x, profile, DispatchMode::kGccCombineInstructions);
        needs_resolve =
            after_b_full.mismatched_blocks.contains(b) || !after_b_full.pointer_regnos_match;
      }
      if (needs_resolve) {
        const std::vector<int> other_temps = collect_temps_excluding(b);
        const std::vector<int> other_extra_sets = collect_extra_sets_excluding(b);
        if (TryResolveNonIdempotentBlock(b, combine_cfg_x, profile, require_full_mode, ctx,
                                         other_temps, other_extra_sets, pinned_jump, &cand_cfg,
                                         &built_blocks[b], &next_fresh_reg, &claimed_phantoms)) {
          rebuild_temps();
          rebuild_claimed_phantoms();
        }
      }
    }
  }

  // Final verification & minimal 1-block `ConflictWitness` emission if still rejected.
  CombineReplayResult final_replay =
      VerifyCombineReplay(cand_cfg, combine_cfg_x, profile, DispatchMode::kGranularPass);
  if (final_replay.exact_match && require_full_mode) {
    final_replay = VerifyCombineReplay(cand_cfg, combine_cfg_x, profile,
                                       DispatchMode::kGccCombineInstructions);
  }
  if (!final_replay.exact_match) {
    const size_t first_bad =
        final_replay.mismatched_blocks.empty() ? 0 : *final_replay.mismatched_blocks.begin();
    out.ok = false;
    out.cfg = std::move(cand_cfg);
    out.conflict.failing_stage = PipelineStage::kStage7Combine;
    out.conflict.blamed_blocks.insert(first_bad);
    // Populate `blamed_pseudos` ONLY for genuinely cross-block Hazard #3 drift
    // (where `first_bad` itself had zero `combine_model` successes).
    const bool block_had_success = std::any_of(
        ctx.base_granular_replay.successes.begin(), ctx.base_granular_replay.successes.end(),
        [&](const combine_model::CombineSuccessEvent& ev) { return ev.block_idx == first_bad; });
    if (ctx.base_granular_replay.mismatched_blocks.contains(first_bad) && !block_had_success) {
      out.conflict.blamed_pseudos =
          FindCrossBlockSingleSetPseudosInBlock(first_bad, combine_cfg_x, ctx);
    }
    out.conflict.reason = absl::StrCat("combine_model replay mismatch in block ", first_bad, ": ",
                                       final_replay.first_diff_detail);
    if (!guidance.skip_order_guidance_blocks.contains(first_bad)) {
      std::vector<std::vector<size_t>> orders =
          ComputePreferredOrdersForBlock(first_bad, combine_cfg_x, profile, ctx);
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
