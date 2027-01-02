#include "lifter/post_reload_noop_move_model.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"
#include "core/compiler_flags.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "lifter/global_alloc_model.h"
#include "lifter/local_alloc_model.h"
#include "lifter/mips_idiom_utils.h"
#include "lifter/mips_reg_alloc_common.h"
#include "lifter/rtl_cfg_utils.h"
#include "lifter/rtl_liveness.h"
#include "lifter/sched_model.h"
#include "lifter/stack_frame_slot_classifier.h"

namespace rom_nom_nom::lifter::post_reload_noop_model {
namespace {

using sched_model::InsnType;
using sched_model::MachineModel;
using sched_model::Phase;

constexpr int kProbePseudoBase = kFirstPseudoRegister;
constexpr std::array<int, 8> kMipsAbiArgRegs = {4, 5, 6, 7, 44, 45, 46, 47};

// Mirrors `FUNCTION_VALUE_REGNO_P` (`config/mips/mips.h:1911`) for scalar
// MIPS return registers `$2 v0` (`SI`/`DI`) and `$32 $f0` (`SF`/`DF`).
bool IsMipsScalarReturnReg(int regno, RtlMachineMode mode) {
  return (regno == 2 && (mode == RtlMachineMode::kSi || mode == RtlMachineMode::kDi)) ||
         (regno == 32 && (mode == RtlMachineMode::kSf || mode == RtlMachineMode::kDf));
}

bool IsCallerSavedInClass(int hr, bool is_fpr, const MipsTargetConfig& mips_cfg) {
  if (hr <= 0 || hr >= kFirstPseudoRegister) {
    return false;
  }
  const HardRegSet fixed = FixedRegSet(mips_cfg);
  const HardRegSet call_used = CallUsedRegSet(mips_cfg);
  if (fixed.TestBit(hr) || !call_used.TestBit(hr)) {
    return false;
  }
  return is_fpr ? (hr >= kFirstFprRegnum && hr <= kLastFprRegnum) : (hr >= 2 && hr <= 25);
}

int LookupAbiArgCanonicalOrder(int hr) {
  for (size_t i = 0; i < kMipsAbiArgRegs.size(); ++i) {
    if (kMipsAbiArgRegs[i] == hr) {
      return static_cast<int>(i);
    }
  }
  return 100 + hr;
}

void MarkHardRegSpan(int regno, RtlMachineMode mode, const MipsTargetConfig& mips_cfg,
                     HardRegSet* mask) {
  if (regno <= 0 || regno >= kFirstPseudoRegister) {
    return;
  }
  const int nregs = std::max(1, HardRegnoNregs(regno, {mode, ""}, mips_cfg));
  for (int k = 0; k < nregs && regno + k < kFirstPseudoRegister; ++k) {
    mask->SetBit(regno + k);
  }
}

bool HardRegSetIntersectsSpan(const HardRegSet& mask, int base, int span) {
  for (int w = 0; w < span; ++w) {
    if (mask.TestBit(base + w)) {
      return true;
    }
  }
  return false;
}

void CollectReadRegsInSubtree(const RtlExpr& expr, const MipsTargetConfig& mips_cfg,
                              HardRegSet* read_regs) {
  expr.Visit([&](const RtlExpr& node) {
    if (node.op == RtlOp::kReg && !node.IsArgPointerReg()) {
      MarkHardRegSpan(node.RegNo(), node.mode, mips_cfg, read_regs);
    }
  });
}

struct InsnHardRegSummary {
  bool valid = false;
  bool is_call = false;
  HardRegSet read_regs;
  HardRegSet written_regs;
};

InsnHardRegSummary SummarizeInsnHardRegs(const RtlPatternAndNotes& parsed,
                                         const MipsTargetConfig& mips_cfg,
                                         const HardRegSet& call_used) {
  InsnHardRegSummary sum;
  const RtlExpr& expr = parsed.pattern;
  if (expr.op == RtlOp::kNote || expr.op == RtlOp::kAddrVec || expr.op == RtlOp::kAddrDiffVec ||
      expr.op == RtlOp::kSequence) {
    return sum;
  }
  sum.valid = true;
  sum.is_call = ContainsCallInExpr(expr);

  auto record_element = [&](const RtlExpr& elem) {
    if (elem.IsSet()) {
      const RtlExpr& dst = elem.SetDest();
      const int dreg = TrueRegnum(dst);
      if ((dst.op == RtlOp::kReg || dst.op == RtlOp::kSubreg) && dreg >= 0) {
        MarkHardRegSpan(dreg, dst.mode, mips_cfg, &sum.written_regs);
      } else {
        CollectReadRegsInSubtree(dst, mips_cfg, &sum.read_regs);
      }
      CollectReadRegsInSubtree(elem.SetSrc(), mips_cfg, &sum.read_regs);
    } else if (elem.op == RtlOp::kClobber && !elem.children.empty()) {
      const RtlExpr& dst = elem.children[0];
      const int dreg = TrueRegnum(dst);
      if ((dst.op == RtlOp::kReg || dst.op == RtlOp::kSubreg) && dreg >= 0) {
        MarkHardRegSpan(dreg, dst.mode, mips_cfg, &sum.written_regs);
      } else {
        CollectReadRegsInSubtree(dst, mips_cfg, &sum.read_regs);
      }
    } else {
      CollectReadRegsInSubtree(elem, mips_cfg, &sum.read_regs);
    }
  };

  if (expr.op == RtlOp::kParallel) {
    for (const RtlExpr& child : expr.children) {
      record_element(child);
    }
  } else {
    record_element(expr);
  }
  for (const RtlRegNote& note : parsed.reg_notes) {
    if (note.kind == RtlMachineMode::kRegDead && note.datum.IsHardReg()) {
      MarkHardRegSpan(note.datum.RegNo(), note.datum.mode, mips_cfg, &sum.read_regs);
    }
  }
  if (sum.is_call) {
    sum.written_regs.Ior(call_used);
  }
  return sum;
}

void RecomputePostReloadLiveAtStart(RtlControlFlowGraph* cfg, const CompilationProfile& profile) {
  if (cfg == nullptr || cfg->rpo_blocks.empty()) {
    return;
  }
  ReconstructRtlLiveness(cfg, profile, {.reload_completed = true, .update_reg_notes = false});
}

bool BlockLiveInContains(const RtlControlFlowGraph& cfg, size_t b, int regno) {
  const auto it = cfg.sideband.basic_block_live_at_start.find(static_cast<int>(b));
  return it != cfg.sideband.basic_block_live_at_start.end() && it->second.contains(regno);
}

std::optional<size_t> FindEntryBodyInsertPos(const RtlBasicBlock& b0, bool gp64, bool fp64) {
  std::vector<RtlPatternAndNotes> parsed;
  parsed.reserve(b0.instructions.size());
  for (const std::string& insn : b0.instructions) {
    auto p = ParsePatternAndNotes(insn);
    if (!p.ok()) {
      return std::nullopt;
    }
    parsed.push_back(std::move(*p));
  }
  const absl::btree_set<size_t> prologue_indices =
      CollectBlock0PrologueInsnIndices(parsed, gp64, fp64);
  size_t insert_pos = 0;
  for (size_t i = 0; i < parsed.size(); ++i) {
    if (parsed[i].pattern.op == RtlOp::kNote || prologue_indices.contains(i)) {
      insert_pos = i + 1;
      continue;
    }
    break;
  }
  return insert_pos;
}

bool IsLeadingNoopSelfMoveForReg(const RtlPatternAndNotes& pn, int* out_hr,
                                 RtlMachineMode* out_mode) {
  if (!pn.pattern.IsSet() || !pn.pattern.SetDest().IsHardReg() ||
      pn.pattern.SetDest().flags.integrated || !pn.pattern.SetSrc().IsHardReg() ||
      pn.pattern.SetDest().RegNo() != pn.pattern.SetSrc().RegNo() ||
      pn.pattern.SetDest().mode != pn.pattern.SetSrc().mode) {
    return false;
  }
  *out_hr = pn.pattern.SetDest().RegNo();
  *out_mode = pn.pattern.SetDest().mode;
  return IsMipsO32CallArgReg(*out_hr);
}

std::string MakeNoopSelfMoveInsn(int hr, RtlMachineMode mode, bool attach_reg_dead = true,
                                 bool attach_reg_retval = false) {
  RtlPatternAndNotes pn;
  pn.pattern = RtlExpr::MakeSet(MakeGccHardReg(mode, hr), MakeGccHardReg(mode, hr));
  if (attach_reg_dead) {
    pn.reg_notes.push_back(RtlRegNote{
        .kind = RtlMachineMode::kRegDead,
        .list_op = RtlOp::kExprList,
        .datum = MakeGccHardReg(mode, hr),
    });
  }
  if (attach_reg_retval) {
    pn.reg_notes.push_back(RtlRegNote{
        .kind = RtlMachineMode::kRegRetval,
        .list_op = RtlOp::kInsnList,
        .datum = RtlExpr::MakeNil(),
    });
  }
  return FormatInsnWithoutCallFusage(pn);
}

std::string MakePseudoFromHardRegMoveInsn(int pseudo_regno, int hr, RtlMachineMode mode,
                                          bool attach_reg_dead = true) {
  RtlPatternAndNotes pn;
  pn.pattern = RtlExpr::MakeSet(RtlExpr::MakeReg(mode, pseudo_regno), MakeGccHardReg(mode, hr));
  if (attach_reg_dead) {
    pn.reg_notes.push_back(RtlRegNote{
        .kind = RtlMachineMode::kRegDead,
        .list_op = RtlOp::kExprList,
        .datum = MakeGccHardReg(mode, hr),
    });
  }
  return FormatInsnWithoutCallFusage(pn);
}

std::string MakePseudoCopyInsn(int dst_pseudo, int src_pseudo, RtlMachineMode mode) {
  RtlPatternAndNotes pn;
  pn.pattern =
      RtlExpr::MakeSet(RtlExpr::MakeReg(mode, dst_pseudo), RtlExpr::MakeReg(mode, src_pseudo));
  pn.reg_notes.push_back(RtlRegNote{
      .kind = RtlMachineMode::kRegDead,
      .list_op = RtlOp::kExprList,
      .datum = RtlExpr::MakeReg(mode, src_pseudo),
  });
  return FormatInsnWithoutCallFusage(pn);
}

struct NaturalLoopInfo {
  size_t header = 0;
  std::vector<bool> members;
};

struct ParsedCfgContext {
  const RtlControlFlowGraph* cfg = nullptr;
  CompilationProfile profile;
  ParsedCompilerFlags flags;
  MipsTargetConfig mips_cfg;
  MachineModel mm;
  HardRegSet call_used;
  std::vector<std::vector<size_t>> preds;
  std::vector<std::vector<RtlPatternAndNotes>> parsed;
  std::vector<std::vector<InsnHardRegSummary>> sums;
  HardRegSet written_anywhere;
  std::vector<NaturalLoopInfo> loops;
  std::vector<bool> any_in_loop;
  bool valid = false;
};

std::vector<NaturalLoopInfo> ComputeNaturalLoops(const RtlControlFlowGraph& cfg,
                                                 const std::vector<std::vector<size_t>>& preds,
                                                 std::vector<bool>* any_in_loop) {
  const size_t n = cfg.rpo_blocks.size();
  any_in_loop->assign(n, false);
  absl::btree_map<size_t, size_t> header_to_idx;
  std::vector<NaturalLoopInfo> loops;
  for (size_t u = 0; u < n; ++u) {
    for (size_t h : cfg.rpo_blocks[u].successors) {
      if (h > u || h >= n) {
        continue;
      }
      auto [it, inserted] = header_to_idx.try_emplace(h, loops.size());
      if (inserted) {
        loops.push_back(NaturalLoopInfo{.header = h, .members = std::vector<bool>(n, false)});
      }
      auto& members = loops[it->second].members;
      members[h] = true;
      std::vector<size_t> stack;
      if (!members[u]) {
        members[u] = true;
        stack.push_back(u);
      }
      while (!stack.empty()) {
        const size_t cur = stack.back();
        stack.pop_back();
        for (size_t p : preds[cur]) {
          if (p >= h && p < n && !members[p]) {
            members[p] = true;
            stack.push_back(p);
          }
        }
      }
    }
  }
  for (const auto& loop : loops) {
    for (size_t b = 0; b < n; ++b) {
      if (loop.members[b]) {
        (*any_in_loop)[b] = true;
      }
    }
  }
  return loops;
}

ParsedCfgContext BuildParsedCfgContext(const RtlControlFlowGraph& cfg,
                                       const CompilationProfile& profile) {
  ParsedCfgContext ctx;
  ctx.cfg = &cfg;
  ctx.profile = profile;
  ctx.flags = ParseProfileFlags(profile);
  ctx.mips_cfg = ExtractMipsTargetConfig(ctx.flags);
  ctx.mm = MachineModel::FromProfile(profile);
  ctx.call_used = CallUsedRegSet(ctx.mips_cfg);
  const size_t n = cfg.rpo_blocks.size();
  if (n == 0) {
    return ctx;
  }
  ctx.preds = BuildPredecessors(cfg);
  ctx.parsed.resize(n);
  ctx.sums.resize(n);
  for (size_t b = 0; b < n; ++b) {
    const auto& insns = cfg.rpo_blocks[b].instructions;
    ctx.parsed[b].reserve(insns.size());
    ctx.sums[b].reserve(insns.size());
    for (const std::string& pat_s : insns) {
      auto p = ParsePatternAndNotes(pat_s);
      if (!p.ok()) {
        return ctx;
      }
      InsnHardRegSummary sum = SummarizeInsnHardRegs(*p, ctx.mips_cfg, ctx.call_used);
      ctx.written_anywhere.Ior(sum.written_regs);
      ctx.parsed[b].push_back(std::move(*p));
      ctx.sums[b].push_back(sum);
    }
  }
  ctx.loops = ComputeNaturalLoops(cfg, ctx.preds, &ctx.any_in_loop);
  ctx.valid = true;
  return ctx;
}

// Mirrors `sched.c:1382` (`result_ready_cost`) + `config/mips/mips.md:153-307`
// via `MachineModel::ResultReadyCost`: returns true if an instruction before
// the first touch of `[arg_hr, arg_hr + span)` in block `b` starting at
// `start_idx` has multi-cycle `sched2` ready latency.
bool HasPreTouchMultiCycleInBlock(const ParsedCfgContext& ctx, size_t b, size_t start_idx,
                                  int arg_hr, int span) {
  for (size_t i = start_idx; i < ctx.parsed[b].size(); ++i) {
    const RtlExpr& pat = ctx.parsed[b][i].pattern;
    if (pat.op == RtlOp::kNote) {
      continue;
    }
    if (IsAnyJumpOrReturnTopExpr(pat) || ctx.sums[b][i].is_call) {
      break;
    }
    if (HardRegSetIntersectsSpan(ctx.sums[b][i].read_regs, arg_hr, span) ||
        HardRegSetIntersectsSpan(ctx.sums[b][i].written_regs, arg_hr, span)) {
      break;
    }
    if (ctx.mm.ResultReadyCost(ctx.parsed[b][i], Phase::kSched2) > 1) {
      return true;
    }
  }
  return false;
}

// Pure-forward `local_alloc_model` (`local-alloc.c:1211-1297, 1435-1565,
// 2073-2217`) probe on block `b` of synthetic virtual-pseudo CFG `probe`.
struct LocalAllocProbeResult {
  LocalBlockAllocModel model;
  absl::btree_map<int, int> sim_hr;
  absl::btree_map<std::pair<size_t, size_t>, int> sim_scratch_hr;
};

std::optional<LocalAllocProbeResult> RunForwardLocalAllocProbe(
    RtlControlFlowGraph* probe, size_t b, const CompilationProfile& profile,
    const MipsTargetConfig& mips_cfg, bool include_scratch_only_blocks = false) {
  probe->pass = RtlPassKind::kSched;
  probe->sideband.reg_renumber.clear();
  ReconstructRtlLiveness(probe, profile, {.reload_completed = false, .update_reg_notes = true});
  const MipsCfgRegAllocSummary summary = AnalyzeCfgForMipsRegAlloc(*probe, *probe, mips_cfg);
  std::optional<LocalBlockAllocModel> model = BuildSingleBlockLocalAllocModel(
      b, probe, *probe, mips_cfg, summary.live_at_any_block_start, summary.pseudo_summaries,
      summary.pseudo_modes, summary.float_pseudo_reg_classes,
      /*bump_caller_saves_refs=*/false, include_scratch_only_blocks);
  if (!model.has_value()) {
    return std::nullopt;
  }
  LocalAllocProbeResult res;
  res.model = std::move(*model);
  SimulateLocalBlockAlloc(res.model, /*custom_pass2_order=*/nullptr, &res.sim_hr,
                          &res.sim_scratch_hr);
  return res;
}

// Pure-forward `global_alloc_model` (`global.c:614-775, 781-824, 834-883,
// 904-1193, 1535-1619`) probe on synthetic virtual-pseudo CFG `probe`.
struct GlobalAllocProbeResult {
  GlobalAllocModel model;
  SimResult sim;
};

GlobalAllocProbeResult RunForwardGlobalAllocProbe(RtlControlFlowGraph* probe,
                                                  const CompilationProfile& profile,
                                                  const MipsTargetConfig& mips_cfg,
                                                  const std::vector<int>* custom_order = nullptr) {
  probe->pass = RtlPassKind::kLreg;
  probe->sideband.reg_renumber.clear();
  ReconstructRtlLiveness(probe, profile, {.reload_completed = false, .update_reg_notes = true});
  const MipsCfgRegAllocSummary summary = AnalyzeCfgForMipsRegAlloc(*probe, *probe, mips_cfg);
  const RtlControlFlowGraph empty_greg;
  GlobalAllocProbeResult res;
  res.model = BuildGlobalAllocModel(*probe, *probe, empty_greg, mips_cfg, summary.pseudo_summaries,
                                    summary.pseudo_modes, summary.float_pseudo_reg_classes,
                                    summary.scratch_hard_regs);
  if (res.model.max_allocno > 0) {
    const std::vector<int> order =
        (custom_order != nullptr) ? *custom_order : SortAllocnoOrder(res.model);
    res.sim = SimulateGlobalAlloc(res.model, order, /*simulate_reload_spills=*/false);
  }
  return res;
}

// Rewrites all occurrences of hard register `hr` in `expr` to `(reg:M pseudo)`
// (preserving `/v` and matching subwords if `subword_di` is true), optionally
// skipping `(reg/i ...)` return anchors when `skip_integrated` is true.
void RewriteHardRegInExpr(RtlExpr* expr, int hr, int pseudo, bool skip_integrated) {
  if (expr == nullptr) {
    return;
  }
  if (expr->IsHardReg() && expr->RegNo() == hr) {
    if (skip_integrated && expr->flags.integrated) {
      return;
    }
    expr->int_val = pseudo;
    expr->str_val.clear();
    expr->flags.integrated = false;
    return;
  }
  for (RtlExpr& child : expr->children) {
    RewriteHardRegInExpr(&child, hr, pseudo, skip_integrated);
  }
}

void RewriteHardRegInInsn(RtlPatternAndNotes* pn, int hr, int pseudo, bool skip_integrated,
                          bool rewrite_dest = true, bool rewrite_src = true) {
  if (pn->pattern.IsSet() && (!rewrite_dest || !rewrite_src)) {
    if (rewrite_dest) {
      RewriteHardRegInExpr(&pn->pattern.children[0], hr, pseudo, skip_integrated);
    }
    if (rewrite_src) {
      RewriteHardRegInExpr(&pn->pattern.children[1], hr, pseudo, skip_integrated);
    }
  } else {
    RewriteHardRegInExpr(&pn->pattern, hr, pseudo, skip_integrated);
  }
  for (RtlRegNote& note : pn->reg_notes) {
    if (note.kind == RtlMachineMode::kRegDead || note.kind == RtlMachineMode::kRegUnused) {
      RewriteHardRegInExpr(&note.datum, hr, pseudo, skip_integrated);
    }
  }
}

void ReplaceBlockInsnString(RtlBasicBlock* blk, size_t idx, const RtlPatternAndNotes& pn) {
  const std::string s = pn.ToGccPrintRtlString();
  blk->instructions[idx] = s;
  if (idx < blk->rtl_insns.size()) {
    blk->rtl_insns[idx].canonical_pattern = s;
  }
}

// Rewrites hard register `hr` across every instruction in `web_blocks` while
// `hr` belongs to the live web starting at block entry (or defined inside the
// block for a single-block web).
struct MultiBlockWebSlice {
  int hr = -1;
  RtlMachineMode mode = RtlMachineMode::kNone;
  bool is_entry_live = false;
  bool has_any_def = false;
  // For each block `b`: pair `(entry_end_idx, def_start_idx)` where `[0, entry_end_idx)`
  // belongs to the entry-reaching prefix and `[def_start_idx, size)` belongs to
  // the exit-reaching suffix (if any).
  std::vector<std::pair<size_t, size_t>> block_ranges;
};

struct UnionFind {
  std::vector<size_t> parent;
  explicit UnionFind(size_t n) : parent(n) {
    for (size_t i = 0; i < n; ++i) {
      parent[i] = i;
    }
  }
  size_t Find(size_t x) {
    while (parent[x] != x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
    }
    return x;
  }
  void Union(size_t a, size_t b) {
    a = Find(a);
    b = Find(b);
    if (a != b) {
      parent[a] = b;
    }
  }
};

// Decomposes multi-block live webs of a hard register `hr` across the CFG via
// connected components over `(block_entry, block_exit)` liveness ports.
std::vector<MultiBlockWebSlice> ExtractMultiBlockWebsForHardReg(const ParsedCfgContext& ctx,
                                                                int hr) {
  const RtlControlFlowGraph& cfg = *ctx.cfg;
  const size_t n = cfg.rpo_blocks.size();
  std::vector<bool> live_in(n, false);
  std::vector<bool> live_out(n, false);
  bool any_live_in_nonzero = false;
  for (size_t b = 0; b < n; ++b) {
    live_in[b] = BlockLiveInContains(cfg, b, hr);
    if (b > 0 && live_in[b]) {
      any_live_in_nonzero = true;
    }
  }
  if (!any_live_in_nonzero) {
    return {};
  }
  for (size_t b = 0; b < n; ++b) {
    for (size_t succ : cfg.rpo_blocks[b].successors) {
      if (succ < n && live_in[succ]) {
        live_out[b] = true;
        break;
      }
    }
  }

  UnionFind uf(2 * n);
  std::vector<size_t> entry_kill(n, 0);
  std::vector<size_t> suffix_def(n, 0);
  for (size_t b = 0; b < n; ++b) {
    const size_t m = ctx.parsed[b].size();
    entry_kill[b] = m;
    suffix_def[b] = m;
    bool entry_alive = live_in[b];
    for (size_t i = 0; i < m && entry_alive; ++i) {
      const bool writes = ctx.sums[b][i].written_regs.TestBit(hr);
      const bool reads = ctx.sums[b][i].read_regs.TestBit(hr);
      if (writes && !reads) {
        entry_kill[b] = i;
        entry_alive = false;
      } else if (!writes && HasRegDeadForRegno(ctx.parsed[b][i], hr)) {
        entry_kill[b] = i + 1;
        entry_alive = false;
      }
    }
    if (entry_alive && live_out[b]) {
      uf.Union(2 * b, 2 * b + 1);
    }
    if (live_out[b]) {
      size_t start = 0;
      for (size_t rev = m; rev > 0; --rev) {
        const size_t i = rev - 1;
        if (ctx.sums[b][i].written_regs.TestBit(hr) && !ctx.sums[b][i].read_regs.TestBit(hr)) {
          start = i;
          break;
        }
      }
      suffix_def[b] = start;
    }
  }
  for (size_t u = 0; u < n; ++u) {
    if (!live_out[u]) {
      continue;
    }
    for (size_t v : cfg.rpo_blocks[u].successors) {
      if (v < n && live_in[v]) {
        uf.Union(2 * u + 1, 2 * v);
      }
    }
  }

  absl::btree_set<size_t> roots;
  for (size_t b = 1; b < n; ++b) {
    if (live_in[b]) {
      roots.insert(uf.Find(2 * b));
    }
  }

  std::vector<MultiBlockWebSlice> webs;
  for (size_t root : roots) {
    MultiBlockWebSlice w;
    w.hr = hr;
    w.is_entry_live = live_in[0] && uf.Find(0) == root;
    w.block_ranges.assign(n, {0, 0});
    int max_bytes = 0;
    for (size_t b = 0; b < n; ++b) {
      const size_t m = ctx.parsed[b].size();
      const bool in_entry = live_in[b] && uf.Find(2 * b) == root;
      const bool in_exit = live_out[b] && uf.Find(2 * b + 1) == root;
      const size_t p_end = in_entry ? entry_kill[b] : 0;
      const size_t s_start = in_exit ? (in_entry && entry_kill[b] == m ? m : suffix_def[b]) : m;
      w.block_ranges[b] = {p_end, s_start};

      auto scan_range = [&](size_t lo, size_t hi) {
        for (size_t i = lo; i < hi; ++i) {
          if (ctx.sums[b][i].written_regs.TestBit(hr) && !ctx.sums[b][i].is_call) {
            w.has_any_def = true;
          }
          ctx.parsed[b][i].pattern.Visit([&](const RtlExpr& node) {
            if (node.IsHardReg() && node.RegNo() == hr) {
              const int bytes = ModeByteSize({node.mode, node.raw_mode});
              if (bytes > max_bytes) {
                max_bytes = bytes;
                w.mode = node.mode;
              }
            }
          });
        }
      };
      scan_range(0, p_end);
      if (s_start < m) {
        scan_range(s_start, m);
      }
    }
    if (w.mode != RtlMachineMode::kNone) {
      webs.push_back(std::move(w));
    }
  }
  return webs;
}

void RewriteMultiBlockWebToPseudo(const ParsedCfgContext& ctx, const MultiBlockWebSlice& web,
                                  int pseudo, RtlControlFlowGraph* probe) {
  const size_t n = probe->rpo_blocks.size();
  for (size_t b = 0; b < n; ++b) {
    const size_t m = ctx.parsed[b].size();
    const auto [p_end, s_start] = web.block_ranges[b];
    for (size_t i = 0; i < m; ++i) {
      const bool in_prefix = (i < p_end);
      const bool in_suffix = (i >= s_start);
      if (!in_prefix && !in_suffix) {
        continue;
      }
      auto parsed = ParsePatternAndNotes(probe->rpo_blocks[b].instructions[i]);
      if (!parsed.ok()) {
        continue;
      }
      RewriteHardRegInInsn(&*parsed, web.hr, pseudo, /*skip_integrated=*/true);
      ReplaceBlockInsnString(&probe->rpo_blocks[b], i, *parsed);
    }
  }
}

// ============================================================================
// 1. Shared Return Move (`stmt.c:2505-2584`, `global.c:614-1193`,
//    `sched.c:4803-4821`): pure-forward `global_alloc_model` refutation of
//    direct `(reg/i:M ret_hr)` predecessor writes.
// ============================================================================

struct SharedReturnExitInfo {
  size_t exit_b = 0;
  size_t use_idx = 0;
  int ret_hr = -1;
  RtlMachineMode ret_mode = RtlMachineMode::kNone;
  bool all_preds_volatil = true;
  std::vector<std::pair<size_t, size_t>> pred_last_active;
};

std::optional<SharedReturnExitInfo> MatchSharedReturnExitStructure(const ParsedCfgContext& ctx) {
  const RtlControlFlowGraph& cfg = *ctx.cfg;
  const size_t n = cfg.rpo_blocks.size();
  if (n < 3) {
    return std::nullopt;
  }
  const size_t exit_b = n - 1;
  const RtlBasicBlock& exit_blk = cfg.rpo_blocks[exit_b];
  if (!exit_blk.successors.empty() || !exit_blk.addr_vec_targets.empty()) {
    return std::nullopt;
  }

  std::optional<size_t> use_idx;
  int ret_hr = -1;
  RtlMachineMode ret_mode = RtlMachineMode::kNone;
  for (size_t i = 0; i < ctx.parsed[exit_b].size(); ++i) {
    const RtlExpr& pat = ctx.parsed[exit_b][i].pattern;
    if (pat.op == RtlOp::kNote) {
      continue;
    }
    if (!use_idx.has_value() && pat.op == RtlOp::kUse && pat.children.size() == 1 &&
        pat.children[0].IsHardReg() && pat.children[0].flags.integrated &&
        IsMipsScalarReturnReg(pat.children[0].RegNo(), pat.children[0].mode)) {
      use_idx = i;
      ret_hr = pat.children[0].RegNo();
      ret_mode = pat.children[0].mode;
      continue;
    }
    return std::nullopt;
  }
  if (!use_idx.has_value()) {
    return std::nullopt;
  }

  std::vector<size_t> exit_preds;
  for (size_t b = 0; b + 1 < n; ++b) {
    for (size_t s : cfg.rpo_blocks[b].successors) {
      if (s == exit_b) {
        exit_preds.push_back(b);
      }
    }
  }
  if (exit_preds.size() < 2 || exit_preds.back() != exit_b - 1) {
    return std::nullopt;
  }

  bool all_preds_volatil = true;
  std::vector<std::pair<size_t, size_t>> pred_last_active;
  pred_last_active.reserve(exit_preds.size());
  for (size_t pb : exit_preds) {
    const RtlBasicBlock& pblk = cfg.rpo_blocks[pb];
    if (pblk.successors.size() != 1 || pblk.successors[0] != exit_b ||
        !pblk.addr_vec_targets.empty()) {
      return std::nullopt;
    }
    std::optional<size_t> last_active_idx;
    for (size_t rev = ctx.parsed[pb].size(); rev > 0; --rev) {
      const RtlPatternAndNotes& p = ctx.parsed[pb][rev - 1];
      if (p.pattern.op == RtlOp::kNote || IsSimpleUncondJumpExpr(p.pattern)) {
        continue;
      }
      last_active_idx = rev - 1;
      break;
    }
    if (!last_active_idx.has_value()) {
      return std::nullopt;
    }
    const RtlPatternAndNotes& last_active = ctx.parsed[pb][*last_active_idx];
    if (!last_active.pattern.IsSet() || !last_active.pattern.SetDest().IsHardReg()) {
      return std::nullopt;
    }
    const RtlExpr& dst = last_active.pattern.SetDest();
    if (dst.RegNo() != ret_hr || dst.mode != ret_mode || dst.flags.integrated) {
      return std::nullopt;
    }
    if (!dst.flags.volatil) {
      all_preds_volatil = false;
    }
    pred_last_active.emplace_back(pb, *last_active_idx);
  }
  return SharedReturnExitInfo{
      .exit_b = exit_b,
      .use_idx = *use_idx,
      .ret_hr = ret_hr,
      .ret_mode = ret_mode,
      .all_preds_volatil = all_preds_volatil,
      .pred_last_active = std::move(pred_last_active),
  };
}

bool CheckSharedReturnWitnessWithGlobalAllocModel(const ParsedCfgContext& ctx, int ret_hr,
                                                  RtlMachineMode ret_mode) {
  if (ctx.cfg->rpo_blocks.size() < 3 || !IsMipsScalarReturnReg(ret_hr, ret_mode)) {
    return false;
  }
  const bool is_fpr = (ret_hr >= kFirstFprRegnum);
  const int ret_span = std::max(1, HardRegnoNregs(ret_hr, {ret_mode, ""}, ctx.mips_cfg));
  const int class_hi = is_fpr ? 52 : 26;

  std::vector<MultiBlockWebSlice> defined_webs;
  // 1. Direct single-web refutation of Hypothesis H0 (predecessors write hard
  //    reg `ret_hr`, no shared-return pseudo `p_ret`): lift each non-entry
  //    defined multi-block caller-saved web `W` with `obs_hr > ret_hr` and
  //    check if `SimulateGlobalAlloc` assigns `p_W -> ret_hr`.
  for (int hr = ret_hr + ret_span; hr < class_hi; ++hr) {
    if (!IsCallerSavedInClass(hr, is_fpr, ctx.mips_cfg)) {
      continue;
    }
    const std::vector<MultiBlockWebSlice> webs = ExtractMultiBlockWebsForHardReg(ctx, hr);
    for (const MultiBlockWebSlice& web : webs) {
      if (web.is_entry_live || !web.has_any_def) {
        continue;
      }
      defined_webs.push_back(web);
      if (!HardRegnoModeOk(ret_hr, {web.mode, ""}, ctx.mips_cfg)) {
        continue;
      }
      RtlControlFlowGraph probe = *ctx.cfg;
      RewriteMultiBlockWebToPseudo(ctx, web, kProbePseudoBase, &probe);
      const GlobalAllocProbeResult res =
          RunForwardGlobalAllocProbe(&probe, ctx.profile, ctx.mips_cfg);
      if (kProbePseudoBase < static_cast<int>(res.sim.reg_renumber.size()) &&
          res.sim.reg_renumber[kProbePseudoBase] == ret_hr) {
        return true;
      }
    }
  }

  // 2. Joint multi-web H0-vs-H1 refutation (`global.c:781-824`
  //    `expand_preferences` + `global.c:834-883` `prune_preferences`): lifts
  //    all non-entry defined multi-block caller-saved webs together and checks
  //    whether lifting `p_ret` across the shared-return predecessors strictly
  //    resolves an observed hard-register mismatch that H0 cannot explain.
  if (defined_webs.size() < 2) {
    return false;
  }
  const std::optional<SharedReturnExitInfo> exit_info = MatchSharedReturnExitStructure(ctx);
  if (!exit_info.has_value() || exit_info->ret_hr != ret_hr || exit_info->ret_mode != ret_mode) {
    return false;
  }
  RtlControlFlowGraph probe_h0 = *ctx.cfg;
  for (size_t k = 0; k < defined_webs.size(); ++k) {
    RewriteMultiBlockWebToPseudo(ctx, defined_webs[k], kProbePseudoBase + static_cast<int>(k),
                                 &probe_h0);
  }
  const GlobalAllocProbeResult res_h0 =
      RunForwardGlobalAllocProbe(&probe_h0, ctx.profile, ctx.mips_cfg);
  int mismatches_h0 = 0;
  for (size_t k = 0; k < defined_webs.size(); ++k) {
    const int p = kProbePseudoBase + static_cast<int>(k);
    if (p >= static_cast<int>(res_h0.sim.reg_renumber.size()) ||
        res_h0.sim.reg_renumber[p] != defined_webs[k].hr) {
      ++mismatches_h0;
    }
  }
  if (mismatches_h0 == 0) {
    return false;
  }

  const int p_ret = kProbePseudoBase + static_cast<int>(defined_webs.size());
  RtlControlFlowGraph probe_h1 = *ctx.cfg;
  for (size_t k = 0; k < defined_webs.size(); ++k) {
    RewriteMultiBlockWebToPseudo(ctx, defined_webs[k], kProbePseudoBase + static_cast<int>(k),
                                 &probe_h1);
  }
  for (const auto& [pb, last_idx] : exit_info->pred_last_active) {
    auto parsed = ParsePatternAndNotes(probe_h1.rpo_blocks[pb].instructions[last_idx]);
    if (!parsed.ok()) {
      return false;
    }
    RewriteHardRegInInsn(&*parsed, ret_hr, p_ret, /*skip_integrated=*/true,
                         /*rewrite_dest=*/true, /*rewrite_src=*/false);
    ReplaceBlockInsnString(&probe_h1.rpo_blocks[pb], last_idx, *parsed);
    probe_h1.rpo_blocks[pb].SyncRtlInsnsFromInstructions();
  }
  RtlPatternAndNotes ret_copy;
  const RtlExpr p_ret_expr =
      RtlExpr::MakeReg(ret_mode, p_ret, RtlFlags{.volatil = exit_info->all_preds_volatil});
  ret_copy.pattern =
      RtlExpr::MakeSet(MakeGccHardReg(ret_mode, ret_hr, RtlFlags{.integrated = true}), p_ret_expr);
  ret_copy.reg_notes.push_back(RtlRegNote{
      .kind = RtlMachineMode::kRegDead,
      .list_op = RtlOp::kExprList,
      .datum = p_ret_expr,
  });
  RtlBasicBlock& exit_blk = probe_h1.rpo_blocks[exit_info->exit_b];
  exit_blk.instructions.insert(
      exit_blk.instructions.begin() + static_cast<ptrdiff_t>(exit_info->use_idx),
      ret_copy.ToGccPrintRtlString());
  exit_blk.SyncRtlInsnsFromInstructions();

  const GlobalAllocProbeResult res_h1 =
      RunForwardGlobalAllocProbe(&probe_h1, ctx.profile, ctx.mips_cfg);
  if (p_ret >= static_cast<int>(res_h1.sim.reg_renumber.size()) ||
      res_h1.sim.reg_renumber[p_ret] != ret_hr) {
    return false;
  }
  int mismatches_h1 = 0;
  for (size_t k = 0; k < defined_webs.size(); ++k) {
    const int p = kProbePseudoBase + static_cast<int>(k);
    if (p >= static_cast<int>(res_h1.sim.reg_renumber.size()) ||
        res_h1.sim.reg_renumber[p] != defined_webs[k].hr) {
      ++mismatches_h1;
    }
  }
  return mismatches_h1 < mismatches_h0;
}

void RestoreSharedReturnNoopMove(RtlControlFlowGraph* cfg, const CompilationProfile& profile) {
  const ParsedCfgContext ctx = BuildParsedCfgContext(*cfg, profile);
  if (!ctx.valid) {
    return;
  }
  const std::optional<SharedReturnExitInfo> exit_info = MatchSharedReturnExitStructure(ctx);
  if (!exit_info.has_value()) {
    return;
  }
  if (!CheckSharedReturnWitnessWithGlobalAllocModel(ctx, exit_info->ret_hr, exit_info->ret_mode)) {
    return;
  }
  RtlPatternAndNotes ret_move;
  const RtlExpr src_reg = RtlExpr::MakeReg(exit_info->ret_mode, exit_info->ret_hr,
                                           RtlFlags{.volatil = exit_info->all_preds_volatil});
  ret_move.pattern = RtlExpr::MakeSet(
      RtlExpr::MakeReg(exit_info->ret_mode, exit_info->ret_hr, RtlFlags{.integrated = true}),
      src_reg);
  ret_move.reg_notes.push_back(RtlRegNote{
      .kind = RtlMachineMode::kRegDead,
      .list_op = RtlOp::kExprList,
      .datum = src_reg,
  });
  RtlBasicBlock& exit_blk = cfg->rpo_blocks[exit_info->exit_b];
  exit_blk.instructions.insert(
      exit_blk.instructions.begin() + static_cast<ptrdiff_t>(exit_info->use_idx),
      ret_move.ToGccPrintRtlString());
  exit_blk.SyncRtlInsnsFromInstructions();
  RecomputePostReloadLiveAtStart(cfg, profile);
}

// ============================================================================
// 2. Early-Return Value Move (`stmt.c:2505-2584`, `local-alloc.c:1435-1565`,
//    `sched.c:4803-4821`): verified via `local_alloc_model`.
// ============================================================================

void RestoreEarlyReturnNoopMoves(RtlControlFlowGraph* cfg, const CompilationProfile& profile) {
  const ParsedCfgContext ctx = BuildParsedCfgContext(*cfg, profile);
  if (!ctx.valid || cfg->rpo_blocks.size() < 3) {
    return;
  }
  const size_t n = cfg->rpo_blocks.size();
  const size_t exit_b = n - 1;
  const RtlBasicBlock& exit_blk = cfg->rpo_blocks[exit_b];
  if (!exit_blk.successors.empty() || !exit_blk.addr_vec_targets.empty()) {
    return;
  }
  int ret_hr = -1;
  RtlMachineMode ret_mode = RtlMachineMode::kNone;
  for (const RtlPatternAndNotes& p : ctx.parsed[exit_b]) {
    if (p.pattern.op == RtlOp::kNote) {
      continue;
    }
    if (ret_hr < 0 && p.pattern.op == RtlOp::kUse && p.pattern.children.size() == 1 &&
        p.pattern.children[0].IsHardReg() && p.pattern.children[0].flags.integrated &&
        IsMipsScalarReturnReg(p.pattern.children[0].RegNo(), p.pattern.children[0].mode)) {
      ret_hr = p.pattern.children[0].RegNo();
      ret_mode = p.pattern.children[0].mode;
      continue;
    }
    return;
  }
  if (ret_hr < 0) {
    return;
  }
  const int ret_span = std::max(1, HardRegnoNregs(ret_hr, {ret_mode, ""}, ctx.mips_cfg));

  bool any_inserted = false;
  for (size_t b = 0; b < exit_b; ++b) {
    RtlBasicBlock& blk = cfg->rpo_blocks[b];
    if (blk.successors.size() != 2 || !blk.addr_vec_targets.empty()) {
      continue;
    }
    const size_t s0 = blk.successors[0];
    const size_t s1 = blk.successors[1];
    const size_t other_b = (s0 == exit_b) ? s1 : (s1 == exit_b ? s0 : n);
    if (other_b >= n || other_b == exit_b) {
      continue;
    }
    bool live_in_other = false;
    for (int w = 0; w < ret_span; ++w) {
      if (BlockLiveInContains(*cfg, other_b, ret_hr + w)) {
        live_in_other = true;
      }
    }
    if (live_in_other) {
      continue;
    }

    std::optional<size_t> jump_idx;
    for (size_t rev = ctx.parsed[b].size(); rev > 0; --rev) {
      const size_t i = rev - 1;
      if (ctx.parsed[b][i].pattern.op == RtlOp::kNote) {
        continue;
      }
      if (IsCondJumpExpr(ctx.parsed[b][i].pattern) &&
          !HardRegSetIntersectsSpan(ctx.sums[b][i].read_regs, ret_hr, ret_span)) {
        jump_idx = i;
      }
      break;
    }
    if (!jump_idx.has_value() || *jump_idx == 0) {
      continue;
    }

    bool saw_read = false;
    bool already_has_copy = false;
    bool def_is_volatil = false;
    std::optional<size_t> def_idx;
    for (size_t rev = *jump_idx; rev > 0; --rev) {
      const size_t i = rev - 1;
      const RtlPatternAndNotes& p = ctx.parsed[b][i];
      if (p.pattern.op == RtlOp::kNote) {
        continue;
      }
      if (p.pattern.IsSet() && p.pattern.SetDest().IsHardReg() && p.pattern.SetSrc().IsHardReg() &&
          p.pattern.SetDest().RegNo() == ret_hr && p.pattern.SetSrc().RegNo() == ret_hr &&
          p.pattern.SetDest().mode == ret_mode && p.pattern.SetSrc().mode == ret_mode &&
          p.pattern.SetDest().flags.integrated) {
        already_has_copy = true;
        break;
      }
      if (!ctx.sums[b][i].valid || ctx.sums[b][i].is_call) {
        break;
      }
      if (HardRegSetIntersectsSpan(ctx.sums[b][i].written_regs, ret_hr, ret_span)) {
        if (saw_read && p.pattern.IsSet() && p.pattern.SetDest().IsHardReg() &&
            p.pattern.SetDest().RegNo() == ret_hr && p.pattern.SetDest().mode == ret_mode &&
            !p.pattern.SetDest().flags.integrated && !p.pattern.SetSrc().IsReg()) {
          def_is_volatil = p.pattern.SetDest().flags.volatil;
          def_idx = i;
        }
        break;
      }
      if (p.pattern.op != RtlOp::kUse &&
          HardRegSetIntersectsSpan(ctx.sums[b][i].read_regs, ret_hr, ret_span)) {
        saw_read = true;
      }
    }
    if (already_has_copy || !def_idx.has_value()) {
      continue;
    }

    // Verify via `local_alloc_model` (`local-alloc.c:1211-1297, 1435-1565`)
    // that lifting `[def_idx, jump_idx)` to `p_ret` with
    // `(set (reg/i:M ret_hr) (reg:M p_ret))` before `jump_idx` allocates
    // `p_ret -> ret_hr`.
    RtlControlFlowGraph probe = *cfg;
    for (size_t i = *def_idx; i < *jump_idx; ++i) {
      RtlPatternAndNotes pn = ctx.parsed[b][i];
      RewriteHardRegInInsn(&pn, ret_hr, kProbePseudoBase, /*skip_integrated=*/true);
      ReplaceBlockInsnString(&probe.rpo_blocks[b], i, pn);
    }
    RtlPatternAndNotes probe_copy;
    probe_copy.pattern = RtlExpr::MakeSet(
        MakeGccHardReg(ret_mode, ret_hr, RtlFlags{.integrated = true}),
        RtlExpr::MakeReg(ret_mode, kProbePseudoBase, RtlFlags{.volatil = def_is_volatil}));
    probe.rpo_blocks[b].instructions.insert(
        probe.rpo_blocks[b].instructions.begin() + static_cast<ptrdiff_t>(*jump_idx),
        probe_copy.ToGccPrintRtlString());
    probe.rpo_blocks[b].SyncRtlInsnsFromInstructions();
    const std::optional<LocalAllocProbeResult> loc =
        RunForwardLocalAllocProbe(&probe, b, profile, ctx.mips_cfg);
    if (!loc.has_value() || !loc->sim_hr.contains(kProbePseudoBase) ||
        loc->sim_hr.at(kProbePseudoBase) != ret_hr) {
      continue;
    }

    RtlPatternAndNotes ret_move;
    const RtlExpr src_reg = MakeGccHardReg(ret_mode, ret_hr, RtlFlags{.volatil = def_is_volatil});
    ret_move.pattern =
        RtlExpr::MakeSet(MakeGccHardReg(ret_mode, ret_hr, RtlFlags{.integrated = true}), src_reg);
    ret_move.reg_notes.push_back(RtlRegNote{
        .kind = RtlMachineMode::kRegDead,
        .list_op = RtlOp::kExprList,
        .datum = src_reg,
    });
    blk.instructions.insert(blk.instructions.begin() + static_cast<ptrdiff_t>(*jump_idx),
                            ret_move.ToGccPrintRtlString());
    blk.SyncRtlInsnsFromInstructions();
    any_inserted = true;
  }
  if (any_inserted) {
    RecomputePostReloadLiveAtStart(cfg, profile);
  }
}

// ============================================================================
// 3. Unified Entry ABI Argument & Loop-Preheader Self-Move Forward Solver
//    (`function.c:3629-3641`, `local-alloc.c:1211-1297, 1435-1565, 2073-2217`,
//    `global.c:614-1193, 1535-1619`, `sched.c:2469-2493, 4803-4821`).
// ============================================================================

struct EntryArgWebInfo {
  int arg_hr = -1;
  RtlMachineMode arg_mode = RtlMachineMode::kNone;
  int span = 1;
  std::vector<bool> live_web;
  bool live_in_other = false;
  bool crosses_call = false;
  bool written_in_b0 = false;
  bool written_in_web = false;
  bool has_rmw_mutation = false;
};

std::optional<EntryArgWebInfo> TraceEntryArgWeb(const ParsedCfgContext& ctx, int arg_hr,
                                                bool b0_needs_new_preheader) {
  const RtlControlFlowGraph& cfg = *ctx.cfg;
  const size_t n = cfg.rpo_blocks.size();
  RtlMachineMode arg_mode = RtlMachineMode::kNone;
  bool mode_conflict = false;
  for (size_t b = 0; b < n && !mode_conflict; ++b) {
    if (!BlockLiveInContains(cfg, b, arg_hr)) {
      continue;
    }
    for (size_t i = 0; i < ctx.parsed[b].size(); ++i) {
      const bool writes = ctx.sums[b][i].written_regs.TestBit(arg_hr);
      const bool reads = ctx.sums[b][i].read_regs.TestBit(arg_hr);
      if (reads) {
        ctx.parsed[b][i].pattern.Visit([&](const RtlExpr& node) {
          if (node.IsHardReg() && node.RegNo() == arg_hr) {
            if (arg_mode == RtlMachineMode::kNone) {
              arg_mode = node.mode;
            } else if (arg_mode != node.mode) {
              mode_conflict = true;
            }
          }
        });
      }
      if (writes && !reads) {
        break;
      }
    }
  }
  if (mode_conflict || arg_mode == RtlMachineMode::kNone) {
    return std::nullopt;
  }
  const int span = std::max(1, HardRegnoNregs(arg_hr, {arg_mode, ""}, ctx.mips_cfg));
  if (span > 1 && (arg_hr % 2) != 0) {
    return std::nullopt;
  }
  for (int w = 0; w < span; ++w) {
    if (!BlockLiveInContains(cfg, 0, arg_hr + w)) {
      return std::nullopt;
    }
  }

  EntryArgWebInfo info;
  info.arg_hr = arg_hr;
  info.arg_mode = arg_mode;
  info.span = span;
  if (!b0_needs_new_preheader) {
    for (const InsnHardRegSummary& s : ctx.sums[0]) {
      if (HardRegSetIntersectsSpan(s.written_regs, arg_hr, span)) {
        info.written_in_b0 = true;
        break;
      }
    }
  }

  info.live_web.assign(n, false);
  std::vector<size_t> worklist = {0};
  info.live_web[0] = true;
  while (!worklist.empty()) {
    const size_t u = worklist.back();
    worklist.pop_back();
    bool live_at_end = true;
    for (size_t i = 0; i < ctx.sums[u].size(); ++i) {
      const bool reads = HardRegSetIntersectsSpan(ctx.sums[u][i].read_regs, arg_hr, span);
      const bool writes = HardRegSetIntersectsSpan(ctx.sums[u][i].written_regs, arg_hr, span);
      if (!live_at_end && writes) {
        break;
      }
      if (writes && !reads) {
        live_at_end = false;
        break;
      }
      if (!writes && HasRegDeadForRegno(ctx.parsed[u][i], arg_hr)) {
        live_at_end = false;
      }
    }
    if (!live_at_end) {
      continue;
    }
    for (size_t v : cfg.rpo_blocks[u].successors) {
      if (v < n && !info.live_web[v] && BlockLiveInContains(cfg, v, arg_hr)) {
        info.live_web[v] = true;
        worklist.push_back(v);
      }
    }
  }

  for (size_t b = 0; b < n && !info.crosses_call; ++b) {
    if (!info.live_web[b]) {
      continue;
    }
    if (b > 0 || b0_needs_new_preheader) {
      info.live_in_other = true;
    }
    bool cur_live = true;
    for (size_t i = 0; i < ctx.sums[b].size() && cur_live; ++i) {
      if (ctx.sums[b][i].is_call) {
        info.crosses_call = true;
        break;
      }
      const bool reads = HardRegSetIntersectsSpan(ctx.sums[b][i].read_regs, arg_hr, span);
      const bool writes = HardRegSetIntersectsSpan(ctx.sums[b][i].written_regs, arg_hr, span);
      if (writes) {
        info.written_in_web = true;
        if (reads && !HasRegDeadForRegno(ctx.parsed[b][i], arg_hr)) {
          info.has_rmw_mutation = true;
        } else {
          cur_live = false;
        }
      } else if (HasRegDeadForRegno(ctx.parsed[b][i], arg_hr)) {
        cur_live = false;
      }
    }
  }
  return info;
}

// Rewrites an entry ABI argument web `info` to virtual pseudo `p_arg` across
// `probe`, inserting `(set (reg:M p_arg) (reg:M arg_hr))` at `b0_pos` (or in a
// newly prepended preheader block 0 if `b0_needs_new_preheader` is true).
// Returns the block index offset added to existing block indices (`0` or `1`).
size_t LiftEntryArgWebToPseudo(const ParsedCfgContext& ctx, const EntryArgWebInfo& info,
                               size_t b0_pos, bool b0_needs_new_preheader, int p_arg,
                               RtlControlFlowGraph* probe,
                               const std::vector<bool>* skip_blocks = nullptr) {
  const size_t n = ctx.cfg->rpo_blocks.size();
  for (size_t b = 0; b < n; ++b) {
    if (!info.live_web[b] || (skip_blocks != nullptr && (*skip_blocks)[b])) {
      continue;
    }
    bool cur_live = true;
    for (size_t i = 0; i < ctx.parsed[b].size() && cur_live; ++i) {
      const bool reads = HardRegSetIntersectsSpan(ctx.sums[b][i].read_regs, info.arg_hr, info.span);
      const bool writes =
          HardRegSetIntersectsSpan(ctx.sums[b][i].written_regs, info.arg_hr, info.span);
      if (writes && !reads) {
        break;
      }
      if (reads || writes) {
        auto parsed = ParsePatternAndNotes(probe->rpo_blocks[b].instructions[i]);
        if (parsed.ok()) {
          RewriteHardRegInInsn(&*parsed, info.arg_hr, p_arg, /*skip_integrated=*/true);
          ReplaceBlockInsnString(&probe->rpo_blocks[b], i, *parsed);
        }
      }
      if ((!writes || reads) && HasRegDeadForRegno(ctx.parsed[b][i], info.arg_hr)) {
        cur_live = false;
      }
    }
  }
  const std::string copy_s = MakePseudoFromHardRegMoveInsn(p_arg, info.arg_hr, info.arg_mode);
  if (b0_needs_new_preheader) {
    RtlBasicBlock pre;
    pre.id = 0;
    pre.instructions.push_back(copy_s);
    pre.successors = {1};
    pre.SyncRtlInsnsFromInstructions();
    InsertBlockAt(probe, 0, std::move(pre));
    probe->rpo_blocks[1].has_label = true;
    const std::vector<std::vector<size_t>> preds = BuildPredecessors(*probe);
    for (size_t b = 0; b < probe->rpo_blocks.size(); ++b) {
      probe->rpo_blocks[b].id = static_cast<uint32_t>(b);
      probe->rpo_blocks[b].predecessors = preds[b];
    }
    SynchronizeCanonicalLabels(probe,
                               CanonicalLabelSyncOptions{.strip_call_fusage_on_rewrite = true});
    return 1;
  }
  probe->rpo_blocks[0].instructions.insert(
      probe->rpo_blocks[0].instructions.begin() + static_cast<ptrdiff_t>(b0_pos), copy_s);
  probe->rpo_blocks[0].SyncRtlInsnsFromInstructions();
  return 0;
}

// Single-block `!gp64` `DImode` pair check (`local-alloc.c:1435-1565`,
// `flow.c:2504-2511`, `sched.c:2872`): verifies via `local_alloc_model` that
// `(set (reg:DI p_arg) (reg:DI arg_hr))` allocates `p_arg -> arg_hr` and keeps
// the earlier-dying subword `w_early` occupied across a higher-order `SImode`
// destination `dst_hr > w_early` born at `w_early`'s death.
bool VerifySingleBlockDiPairSubwordArgSelfMove(const ParsedCfgContext& ctx, size_t b0_pos,
                                               int arg_hr) {
  const RtlControlFlowGraph& cfg = *ctx.cfg;
  if (ctx.mips_cfg.gp_64bit || cfg.rpo_blocks.size() != 1 || (arg_hr != 4 && arg_hr != 6) ||
      !BlockLiveInContains(cfg, 0, arg_hr) || !BlockLiveInContains(cfg, 0, arg_hr + 1)) {
    return false;
  }
  for (int early_off = 0; early_off < 2; ++early_off) {
    const int w_early = arg_hr + early_off;
    const int w_late = arg_hr + (1 - early_off);
    std::optional<size_t> death_i0;
    for (size_t i = b0_pos; i < ctx.parsed[0].size(); ++i) {
      if (ctx.sums[0][i].read_regs.TestBit(w_early) &&
          HasRegDeadForRegno(ctx.parsed[0][i], w_early)) {
        death_i0 = i;
        break;
      }
      if (ctx.sums[0][i].written_regs.TestBit(w_early)) {
        break;
      }
    }
    if (!death_i0.has_value() || HasRegDeadForRegno(ctx.parsed[0][*death_i0], w_late)) {
      continue;
    }
    const RtlExpr* s0 = SingleSet(ctx.parsed[0][*death_i0]);
    if (s0 == nullptr || !s0->SetDest().IsHardReg() || s0->SetDest().flags.integrated ||
        s0->SetDest().mode != RtlMachineMode::kSi) {
      continue;
    }
    const int dst_hr = s0->SetDest().RegNo();
    if (!IsCallerSavedInClass(dst_hr, /*is_fpr=*/false, ctx.mips_cfg) || dst_hr <= w_early ||
        ctx.sums[0][*death_i0].read_regs.TestBit(dst_hr)) {
      continue;
    }
    std::optional<size_t> death_i1;
    for (size_t i1 = *death_i0 + 1; i1 < ctx.parsed[0].size(); ++i1) {
      if (ctx.sums[0][i1].read_regs.TestBit(w_late) &&
          HasRegDeadForRegno(ctx.parsed[0][i1], w_late)) {
        death_i1 = i1;
        break;
      }
      if (ctx.sums[0][i1].written_regs.TestBit(w_late)) {
        break;
      }
    }
    if (!death_i1.has_value()) {
      continue;
    }
    bool clean_si_prefix = true;
    for (size_t i = 0; i <= *death_i1 && clean_si_prefix; ++i) {
      if (ctx.sums[0][i].is_call || ctx.sums[0][i].written_regs.TestBit(w_early) ||
          ctx.sums[0][i].written_regs.TestBit(w_late) ||
          (i > *death_i0 && ctx.sums[0][i].read_regs.TestBit(w_early))) {
        clean_si_prefix = false;
      }
      ctx.parsed[0][i].pattern.Visit([&](const RtlExpr& node) {
        if (node.IsHardReg() && (node.RegNo() == w_early || node.RegNo() == w_late) &&
            node.mode != RtlMachineMode::kSi) {
          clean_si_prefix = false;
        }
      });
    }
    if (!clean_si_prefix) {
      continue;
    }

    // Mirrors `local-alloc.c:1435-1565` (`find_free_reg`): keeping `w_early`
    // occupied across `[death_i0, death_i1]` can only explain `dst_hr > w_early`
    // if `w_early` would otherwise be free across `dst_hr`'s live range. If
    // `w_early` is already written or call-clobbered strictly before `dst_hr`
    // dies, `dst_hr` already conflicts with `w_early` under `H0`.
    size_t dst_end = *death_i0;
    for (size_t j = *death_i0 + 1; j < ctx.parsed[0].size(); ++j) {
      if (ctx.sums[0][j].read_regs.TestBit(dst_hr)) {
        dst_end = j;
        if (HasRegDeadForRegno(ctx.parsed[0][j], dst_hr)) {
          break;
        }
      } else if (ctx.sums[0][j].written_regs.TestBit(dst_hr)) {
        break;
      }
    }
    if (dst_end <= *death_i0) {
      continue;
    }
    bool w_early_conflicts_with_dst = false;
    for (size_t j = *death_i0 + 1; j < dst_end; ++j) {
      if (ctx.sums[0][j].is_call || ctx.sums[0][j].written_regs.TestBit(w_early)) {
        w_early_conflicts_with_dst = true;
        break;
      }
    }
    if (w_early_conflicts_with_dst) {
      continue;
    }

    // Build H1 probe: insert `(set (reg:DI p_arg) (reg:DI arg_hr))` at `b0_pos`
    // and replace `SImode` mentions of `arg_hr`/`arg_hr+1` with
    // `(subreg:SI (reg:DI p_arg) 0|1)`. Verify `local_alloc_model` assigns
    // `p_arg -> arg_hr` and keeps `p_arg` alive past `death_i0`.
    RtlControlFlowGraph probe = cfg;
    auto rewrite_di_subwords = [&](auto& self, RtlExpr* node) -> void {
      if (node->IsHardReg() && (node->RegNo() == arg_hr || node->RegNo() == arg_hr + 1) &&
          node->mode == RtlMachineMode::kSi) {
        const int word_off = node->RegNo() - arg_hr;
        RtlExpr sub;
        sub.op = RtlOp::kSubreg;
        sub.mode = RtlMachineMode::kSi;
        sub.int_val = word_off;
        sub.children.push_back(RtlExpr::MakeReg(RtlMachineMode::kDi, kProbePseudoBase));
        *node = std::move(sub);
        return;
      }
      for (RtlExpr& ch : node->children) {
        self(self, &ch);
      }
    };
    for (size_t i = b0_pos; i <= *death_i1; ++i) {
      RtlPatternAndNotes pn = ctx.parsed[0][i];
      rewrite_di_subwords(rewrite_di_subwords, &pn.pattern);
      ReplaceBlockInsnString(&probe.rpo_blocks[0], i, pn);
    }
    probe.rpo_blocks[0].instructions.insert(
        probe.rpo_blocks[0].instructions.begin() + static_cast<ptrdiff_t>(b0_pos),
        MakePseudoFromHardRegMoveInsn(kProbePseudoBase, arg_hr, RtlMachineMode::kDi,
                                      /*attach_reg_dead=*/false));
    probe.rpo_blocks[0].SyncRtlInsnsFromInstructions();

    const std::optional<LocalAllocProbeResult> loc =
        RunForwardLocalAllocProbe(&probe, 0, ctx.profile, ctx.mips_cfg);
    if (!loc.has_value() || !loc->sim_hr.contains(kProbePseudoBase) ||
        loc->sim_hr.at(kProbePseudoBase) != arg_hr) {
      continue;
    }
    const int death_i0_pos = 2 * static_cast<int>(*death_i0 + 2);
    for (const LocalBlockQty& q : loc->model.qtys) {
      if (q.first_reg == kProbePseudoBase && q.size == 2 && q.death > death_i0_pos) {
        return true;
      }
    }
  }
  return false;
}

// Single-block mutated entry arg check (`function.c:3629-3641`,
// `local-alloc.c:1211-1297, 1435-1565`): verifies via `local_alloc_model` that
// `(set (reg:M p_arg) (reg:M arg_hr))` allocates `p_arg -> arg_hr` AND every
// co-live lower-order local pseudo `p_early` (including its return-value use)
// matches its exact observed hard register `obs_hr`.
bool VerifySingleBlockMutatedArgSelfMove(const ParsedCfgContext& ctx, const EntryArgWebInfo& info,
                                         size_t b0_pos) {
  if (ctx.cfg->rpo_blocks.size() != 1 || info.span < 1 || info.span > 2) {
    return false;
  }
  for (const InsnHardRegSummary& s : ctx.sums[0]) {
    if (s.is_call) {
      return false;
    }
  }
  for (size_t k = 0; k < b0_pos && k < ctx.sums[0].size(); ++k) {
    if (HardRegSetIntersectsSpan(ctx.sums[0][k].written_regs, info.arg_hr, info.span)) {
      return false;
    }
  }
  const bool is_fpr = (info.arg_hr >= kFirstFprRegnum);
  if (!IsCallerSavedInClass(info.arg_hr, is_fpr, ctx.mips_cfg)) {
    return false;
  }

  // Locate first use of `arg_hr` producing a non-integrated caller-saved
  // `early_hr` (in the same register class and span) before `arg_hr` is
  // mutated and dies alongside `early_hr`.
  int early_hr = -1;
  RtlMachineMode early_mode = RtlMachineMode::kNone;
  size_t i0 = ctx.parsed[0].size();
  for (size_t i = b0_pos; i < ctx.parsed[0].size(); ++i) {
    const bool reads = HardRegSetIntersectsSpan(ctx.sums[0][i].read_regs, info.arg_hr, info.span);
    const bool writes =
        HardRegSetIntersectsSpan(ctx.sums[0][i].written_regs, info.arg_hr, info.span);
    if (!reads && !writes) {
      continue;
    }
    const RtlExpr* s0 = SingleSet(ctx.parsed[0][i]);
    if (writes || HasRegDeadForRegno(ctx.parsed[0][i], info.arg_hr) || s0 == nullptr ||
        !s0->SetDest().IsHardReg() || s0->SetDest().flags.integrated ||
        (s0->SetSrc().IsHardReg() && s0->SetSrc().RegNo() == info.arg_hr)) {
      return false;
    }
    const int d_hr = s0->SetDest().RegNo();
    const int d_span = std::max(1, HardRegnoNregs(d_hr, {s0->SetDest().mode, ""}, ctx.mips_cfg));
    if (!IsCallerSavedInClass(d_hr, is_fpr, ctx.mips_cfg) || d_hr == info.arg_hr ||
        d_span != info.span) {
      return false;
    }
    early_hr = d_hr;
    early_mode = s0->SetDest().mode;
    i0 = i;
    break;
  }
  if (early_hr < 0) {
    return false;
  }

  // Locate mutation of `arg_hr` (either direct RMW or `!gp64` `DI` earlyclobber
  // scratch-and-copy-back) and final consumer where `arg_hr` dies alongside
  // `early_hr`.
  std::optional<size_t> mutate_idx;
  std::optional<size_t> death_idx;
  for (size_t i = i0 + 1; i < ctx.parsed[0].size(); ++i) {
    const bool reads = HardRegSetIntersectsSpan(ctx.sums[0][i].read_regs, info.arg_hr, info.span);
    const bool writes =
        HardRegSetIntersectsSpan(ctx.sums[0][i].written_regs, info.arg_hr, info.span);
    if (!mutate_idx.has_value()) {
      if (writes) {
        const RtlExpr* s1 = SingleSet(ctx.parsed[0][i]);
        if (!reads || s1 == nullptr || !s1->SetDest().IsHardReg() ||
            s1->SetDest().flags.integrated || s1->SetDest().RegNo() != info.arg_hr) {
          return false;
        }
        mutate_idx = i;
      } else if (reads && HasRegDeadForRegno(ctx.parsed[0][i], info.arg_hr)) {
        const RtlExpr* s_ec = SingleSet(ctx.parsed[0][i]);
        if (s_ec == nullptr || !s_ec->SetDest().IsHardReg() || s_ec->SetDest().flags.integrated ||
            s_ec->SetSrc().IsHardReg()) {
          return false;
        }
        const int cand_scr = s_ec->SetDest().RegNo();
        if (cand_scr == info.arg_hr || cand_scr == early_hr ||
            HardRegnoNregs(cand_scr, {s_ec->SetDest().mode, ""}, ctx.mips_cfg) != info.span) {
          return false;
        }
        for (size_t m = i + 1; m < ctx.parsed[0].size(); ++m) {
          const RtlExpr* sm = SingleSet(ctx.parsed[0][m]);
          if (sm != nullptr && sm->SetDest().IsHardReg() && !sm->SetDest().flags.integrated &&
              sm->SetDest().RegNo() == info.arg_hr && sm->SetSrc().IsHardReg() &&
              sm->SetSrc().RegNo() == cand_scr && !HasRegDeadForRegno(ctx.parsed[0][m], cand_scr)) {
            mutate_idx = m;
            break;
          }
          if (HardRegSetIntersectsSpan(ctx.sums[0][m].read_regs, info.arg_hr, info.span) ||
              HardRegSetIntersectsSpan(ctx.sums[0][m].written_regs, info.arg_hr, info.span) ||
              HardRegSetIntersectsSpan(ctx.sums[0][m].read_regs, cand_scr, info.span) ||
              HardRegSetIntersectsSpan(ctx.sums[0][m].written_regs, cand_scr, info.span)) {
            break;
          }
        }
        if (!mutate_idx.has_value()) {
          return false;
        }
        i = *mutate_idx;
      }
      continue;
    }
    const RtlExpr* s2 = SingleSet(ctx.parsed[0][i]);
    if (s2 != nullptr && s2->SetDest().IsHardReg() && s2->SetDest().flags.integrated &&
        s2->SetDest().RegNo() == early_hr && HasRegDeadForRegno(ctx.parsed[0][i], info.arg_hr) &&
        HardRegSetIntersectsSpan(ctx.sums[0][i].read_regs, early_hr, info.span) &&
        HardRegSetIntersectsSpan(ctx.sums[0][i].read_regs, info.arg_hr, info.span)) {
      death_idx = i;
      break;
    }
    if (writes || HasRegDeadForRegno(ctx.parsed[0][i], info.arg_hr) ||
        HasRegDeadForRegno(ctx.parsed[0][i], early_hr)) {
      return false;
    }
  }
  if (!death_idx.has_value()) {
    return false;
  }

  // Verify via `local_alloc_model` (`local-alloc.c:1211-1297, 1435-1565`):
  // lift `arg_hr` -> `p_arg` (with entry copy `(set p_arg arg_hr)`) and
  // `early_hr` -> `p_early` (preserving ONLY valid MIPS return `(reg/i:M 2|32)`
  // destinations per `config/mips/mips.h:1911` `FUNCTION_VALUE_REGNO_P`!).
  const int p_arg = kProbePseudoBase;
  const int p_early = kProbePseudoBase + 1;
  const bool valid_ret_anchor = IsMipsScalarReturnReg(early_hr, early_mode);
  RtlControlFlowGraph probe = *ctx.cfg;
  for (size_t i = i0; i <= *death_idx; ++i) {
    RtlPatternAndNotes pn = ctx.parsed[0][i];
    RewriteHardRegInInsn(&pn, info.arg_hr, p_arg, /*skip_integrated=*/true);
    const bool keep_ret_dest = (i == *death_idx && valid_ret_anchor);
    RewriteHardRegInInsn(&pn, early_hr, p_early, /*skip_integrated=*/keep_ret_dest,
                         /*rewrite_dest=*/!keep_ret_dest, /*rewrite_src=*/true);
    if (i == *death_idx && !valid_ret_anchor) {
      // Non-return `/i` destination is not a valid MIPS return anchor; add a
      // dummy trailing read so `p_early` has a closed live range for simulation.
      probe.rpo_blocks[0].instructions.push_back(FormatInsnWithoutCallFusage(RtlPatternAndNotes{
          .pattern = RtlExpr::MakeUse(RtlExpr::MakeReg(early_mode, p_early)),
      }));
    }
    ReplaceBlockInsnString(&probe.rpo_blocks[0], i, pn);
  }
  probe.rpo_blocks[0].instructions.insert(
      probe.rpo_blocks[0].instructions.begin() + static_cast<ptrdiff_t>(b0_pos),
      MakePseudoFromHardRegMoveInsn(p_arg, info.arg_hr, info.arg_mode));
  probe.rpo_blocks[0].SyncRtlInsnsFromInstructions();

  const std::optional<LocalAllocProbeResult> loc =
      RunForwardLocalAllocProbe(&probe, 0, ctx.profile, ctx.mips_cfg);
  if (!loc.has_value() || !loc->sim_hr.contains(p_arg) || !loc->sim_hr.contains(p_early)) {
    return false;
  }
  return loc->sim_hr.at(p_arg) == info.arg_hr && loc->sim_hr.at(p_early) == early_hr &&
         early_hr < info.arg_hr;
}

// Single-block unmodified entry arg across first-insn `match_scratch`
// `PARALLEL` (`local-alloc.c:306-389, 1396-1401`, `function.c:3629-3641`):
// verifies via `local_alloc_model` (`include_scratch_only_blocks = true`) that
// `p_arg` spans strictly past `scratch_insn_idx` and allocates to `arg_hr`.
bool VerifySingleBlockFirstInsnMatchScratchArgSelfMove(const ParsedCfgContext& ctx,
                                                       const EntryArgWebInfo& info, size_t b0_pos) {
  const RtlControlFlowGraph& cfg = *ctx.cfg;
  if (cfg.rpo_blocks.size() != 1 || b0_pos >= ctx.parsed[0].size() || info.span != 1 ||
      info.arg_mode != RtlMachineMode::kSi || info.arg_hr < 4 || info.arg_hr > 7) {
    return false;
  }
  const RtlPatternAndNotes& first_pn = ctx.parsed[0][b0_pos];
  if (!IsMipsMatchScratchParallel(first_pn.pattern) ||
      !ctx.sums[0][b0_pos].read_regs.TestBit(info.arg_hr) ||
      HasRegDeadForRegno(first_pn, info.arg_hr)) {
    return false;
  }
  const std::vector<MipsMatchScratchSpec> scratch_specs =
      CollectMipsMatchScratchSpecs(first_pn.pattern, ctx.mips_cfg);
  const bool has_earlyclobber_gr_scratch =
      std::any_of(scratch_specs.begin(), scratch_specs.end(), [](const MipsMatchScratchSpec& s) {
        return s.reg_class == MipsRegClass::kGrRegs && s.earlyclobber;
      });
  if (!has_earlyclobber_gr_scratch) {
    return false;
  }
  bool has_other_dying_live_in_gpr = false;
  for (const RtlRegNote& n : first_pn.reg_notes) {
    if (n.kind == RtlMachineMode::kRegDead && n.datum.IsHardReg()) {
      const int dr = n.datum.RegNo();
      if (dr >= 2 && dr <= 25 && dr != info.arg_hr && BlockLiveInContains(cfg, 0, dr)) {
        has_other_dying_live_in_gpr = true;
        break;
      }
    }
  }
  if (!has_other_dying_live_in_gpr) {
    return false;
  }

  RtlControlFlowGraph probe = cfg;
  LiftEntryArgWebToPseudo(ctx, info, b0_pos, /*b0_needs_new_preheader=*/false, kProbePseudoBase,
                          &probe);
  // Restore `(clobber (reg:M hr))` back to `(clobber (scratch:M))` on the
  // `match_scratch` `PARALLEL` at `b0_pos + 1` so `local_alloc_model` models
  // `alloc_qty_for_scratch` alongside `p_arg`.
  if (auto p = ParsePatternAndNotes(probe.rpo_blocks[0].instructions[b0_pos + 1]); p.ok()) {
    for (RtlExpr& elem : p->pattern.children) {
      if (elem.op == RtlOp::kClobber && elem.children.size() == 1 && elem.children[0].IsHardReg()) {
        RtlExpr scr;
        scr.op = RtlOp::kScratch;
        scr.mode = elem.children[0].mode;
        elem.children[0] = std::move(scr);
      }
    }
    ReplaceBlockInsnString(&probe.rpo_blocks[0], b0_pos + 1, *p);
  }
  probe.rpo_blocks[0].SyncRtlInsnsFromInstructions();

  const std::optional<LocalAllocProbeResult> loc =
      RunForwardLocalAllocProbe(&probe, 0, ctx.profile, ctx.mips_cfg,
                                /*include_scratch_only_blocks=*/true);
  if (!loc.has_value()) {
    return false;
  }
  const int target_scratch_idx = static_cast<int>(b0_pos + 1);
  std::optional<int> scratch_birth;
  std::optional<int> scratch_death;
  for (const LocalBlockQty& q : loc->model.qtys) {
    if (q.first_reg == -1 && q.scratch_insn_idx == target_scratch_idx) {
      scratch_birth = q.birth;
      scratch_death = q.death;
      break;
    }
  }
  if (!scratch_birth.has_value() || !scratch_death.has_value()) {
    return false;
  }
  for (const LocalBlockQty& q : loc->model.qtys) {
    if (q.first_reg != kProbePseudoBase || !q.phys_copy_sugg.TestBit(info.arg_hr) ||
        q.birth >= *scratch_birth || q.death <= *scratch_death) {
      continue;
    }
    bool arg_free = true;
    const int hi = std::min(q.death, static_cast<int>(loc->model.base_regs_live_at.size()));
    for (int t = std::max(0, q.birth); t < hi; ++t) {
      if (loc->model.base_regs_live_at[t].TestBit(info.arg_hr)) {
        arg_free = false;
        break;
      }
    }
    if (arg_free) {
      return true;
    }
  }
  return false;
}

bool DirectOperandMentionsHardReg(const RtlExpr& expr, int regno) {
  auto is_reg_or_subreg = [regno](const RtlExpr& e) {
    if (e.IsHardReg() && e.RegNo() == regno) {
      return true;
    }
    return e.IsSubreg() && !e.children.empty() && e.children[0].IsHardReg() &&
           e.children[0].RegNo() == regno;
  };
  if (is_reg_or_subreg(expr)) {
    return true;
  }
  if (expr.op == RtlOp::kMem) {
    return false;
  }
  for (const RtlExpr& ch : expr.children) {
    if (is_reg_or_subreg(ch)) {
      return true;
    }
  }
  return false;
}

bool RegDeadCoversHardRegSpan(const RtlPatternAndNotes& pn, int base_hr, int span,
                              const MipsTargetConfig& mips_cfg) {
  if (span <= 1) {
    return HasRegDeadForRegno(pn, base_hr);
  }
  std::array<bool, 4> covered{};
  for (const RtlRegNote& note : pn.reg_notes) {
    if (note.kind == RtlMachineMode::kRegDead && note.datum.IsHardReg()) {
      const int nr = note.datum.RegNo();
      const int nw = std::max(1, HardRegnoNregs(nr, {note.datum.mode, ""}, mips_cfg));
      for (int w = 0; w < span && w < 4; ++w) {
        if (base_hr + w >= nr && base_hr + w < nr + nw) {
          covered[static_cast<size_t>(w)] = true;
        }
      }
    }
  }
  for (int w = 0; w < span && w < 4; ++w) {
    if (!covered[static_cast<size_t>(w)]) {
      return false;
    }
  }
  return true;
}

// Builds the base probe CFG for block `b` in `VerifyMultiBlockLocalAllocStealGuard`:
// lifts co-live non-integrated multi-block webs touching `b` (other than `arg_hr`
// and an unmodified entry ABI arg matching `dst_hr`) plus any earlier single-block
// local webs dying at `i`, so only genuinely hard-pinned registers emit `phys_sugg`
// during `local_alloc_model` simulation (`local-alloc.c:1211-1297, 1722-1875`).
void BuildBaseProbeForStealGuard(const ParsedCfgContext& ctx, const EntryArgWebInfo& info, size_t b,
                                 size_t i, size_t death_j, int dst_hr,
                                 RtlControlFlowGraph* base_probe) {
  const RtlControlFlowGraph& cfg = *ctx.cfg;
  const size_t n = cfg.rpo_blocks.size();
  const bool is_fpr = (info.arg_hr >= kFirstFprRegnum);
  const HardRegSet fixed = FixedRegSet(ctx.mips_cfg);
  int next_pseudo = kProbePseudoBase + 2;

  // 1. Lift other multi-block webs touching block `b`.
  for (int hr = 2; hr < kFirstPseudoRegister; ++hr) {
    if (fixed.TestBit(hr) || (hr >= info.arg_hr && hr < info.arg_hr + info.span)) {
      continue;
    }
    bool touches_b_boundary = BlockLiveInContains(cfg, b, hr);
    if (!touches_b_boundary) {
      for (size_t succ : cfg.rpo_blocks[b].successors) {
        if (succ < n && BlockLiveInContains(cfg, succ, hr)) {
          touches_b_boundary = true;
          break;
        }
      }
    }
    if (!touches_b_boundary) {
      continue;
    }
    const std::vector<MultiBlockWebSlice> webs = ExtractMultiBlockWebsForHardReg(ctx, hr);
    for (const MultiBlockWebSlice& web : webs) {
      const auto [p_end, s_start] = web.block_ranges[b];
      if (p_end == 0 && s_start >= ctx.parsed[b].size()) {
        continue;
      }
      if (web.is_entry_live && !web.has_any_def && IsMipsO32CallArgReg(hr) && hr == dst_hr) {
        continue;
      }
      const int p_other = next_pseudo++;
      for (size_t blk = 0; blk < n; ++blk) {
        const size_t m = ctx.parsed[blk].size();
        const auto [bp_end, bs_start] = web.block_ranges[blk];
        bool blk_modified = false;
        for (size_t k = 0; k < m; ++k) {
          const bool in_prefix = (k < bp_end);
          const bool in_suffix = (k >= bs_start);
          if (!in_prefix && !in_suffix) {
            continue;
          }
          bool rw_dst = true;
          bool rw_src = true;
          if (blk == b && hr == dst_hr) {
            if (k > i && k < death_j) {
              continue;
            }
            if (k == i) {
              rw_dst = false;
            }
            if (k == death_j) {
              rw_src = false;
            }
          }
          auto parsed = ParsePatternAndNotes(base_probe->rpo_blocks[blk].instructions[k]);
          if (!parsed.ok()) {
            continue;
          }
          RewriteHardRegInInsn(&*parsed, hr, p_other, /*skip_integrated=*/true, rw_dst, rw_src);
          ReplaceBlockInsnString(&base_probe->rpo_blocks[blk], k, *parsed);
          blk_modified = true;
        }
        if (blk_modified) {
          base_probe->rpo_blocks[blk].SyncRtlInsnsFromInstructions();
        }
      }
    }
  }

  // 2. Lift earlier single-block local webs in `b` defined by non-call `SET`s
  //    before `i` and dying at `i` (including an earlier web of `dst_hr`
  //    overwritten at `i`).
  const int class_lo = is_fpr ? kFirstFprRegnum : 2;
  const int class_hi = is_fpr ? 52 : 26;
  for (int hr2 = class_lo; hr2 < class_hi; ++hr2) {
    if (!IsCallerSavedInClass(hr2, is_fpr, ctx.mips_cfg) ||
        (hr2 >= info.arg_hr && hr2 < info.arg_hr + info.span) ||
        !ctx.sums[b][i].read_regs.TestBit(hr2) || BlockLiveInContains(cfg, b, hr2)) {
      continue;
    }
    const bool dies_at_i = HasRegDeadForRegno(ctx.parsed[b][i], hr2) || hr2 == dst_hr;
    if (!dies_at_i) {
      continue;
    }
    std::optional<size_t> def_k;
    for (size_t rev = i; rev > 0; --rev) {
      const size_t k = rev - 1;
      if (ctx.sums[b][k].is_call) {
        break;
      }
      const bool w = ctx.sums[b][k].written_regs.TestBit(hr2);
      const bool r = ctx.sums[b][k].read_regs.TestBit(hr2);
      if (w && !r) {
        const RtlExpr& pat = ctx.parsed[b][k].pattern;
        if (pat.IsSet() && pat.SetDest().IsHardReg() && pat.SetDest().RegNo() == hr2 &&
            !pat.SetDest().flags.integrated) {
          def_k = k;
        }
        break;
      }
    }
    if (!def_k.has_value()) {
      continue;
    }
    const int p_prev = next_pseudo++;
    for (size_t k = *def_k; k <= i; ++k) {
      auto parsed = ParsePatternAndNotes(base_probe->rpo_blocks[b].instructions[k]);
      if (!parsed.ok()) {
        continue;
      }
      const bool rw_dst = (k < i);
      const bool rw_src = (k > *def_k);
      RewriteHardRegInInsn(&*parsed, hr2, p_prev, /*skip_integrated=*/true, rw_dst, rw_src);
      ReplaceBlockInsnString(&base_probe->rpo_blocks[b], k, *parsed);
    }
    base_probe->rpo_blocks[b].SyncRtlInsnsFromInstructions();
  }
}

bool QtyForPseudoHasPhysSugg(const LocalBlockAllocModel& model, int pseudo, int hr) {
  for (const LocalBlockQty& q : model.qtys) {
    if (std::find(q.member_regs.begin(), q.member_regs.end(), pseudo) != q.member_regs.end()) {
      return q.phys_sugg.TestBit(hr) || q.phys_copy_sugg.TestBit(hr);
    }
  }
  return false;
}

// Multi-block `local_alloc_model` steal check (`local-alloc.c:1211-1297,
// 1435-1565, 2073-2217`): returns true iff keeping `arg_hr` as a hard register
// in some block `b >= 1` causes `SimulateLocalBlockAlloc(b)` to assign a
// single-block local pseudo `p_loc` (whose observed `obs_hr != arg_hr`) to
// `arg_hr` via `phys_sugg`, whereas lifting `W_arg` to multi-block pseudo
// `p_arg` eliminates that `arg_hr` suggestion.
bool VerifyMultiBlockLocalAllocStealGuard(const ParsedCfgContext& ctx, const EntryArgWebInfo& info,
                                          size_t b0_pos, bool b0_needs_new_preheader) {
  const RtlControlFlowGraph& cfg = *ctx.cfg;
  const size_t n = cfg.rpo_blocks.size();
  const bool is_fpr = (info.arg_hr >= kFirstFprRegnum);
  if (!IsCallerSavedInClass(info.arg_hr, is_fpr, ctx.mips_cfg)) {
    return false;
  }

  for (size_t b = 1; b < n; ++b) {
    if (!info.live_web[b] || !BlockLiveInContains(cfg, b, info.arg_hr)) {
      continue;
    }
    bool arg_still_entry = true;
    for (size_t i = 0; i < ctx.parsed[b].size() && arg_still_entry; ++i) {
      const RtlPatternAndNotes& pn = ctx.parsed[b][i];
      const bool writes_arg =
          HardRegSetIntersectsSpan(ctx.sums[b][i].written_regs, info.arg_hr, info.span);
      if (pn.pattern.IsSet() && pn.pattern.SetDest().IsHardReg() &&
          !pn.pattern.SetDest().flags.integrated && !writes_arg &&
          HasRegDeadForRegno(pn, info.arg_hr) &&
          DirectOperandMentionsHardReg(pn.pattern.SetSrc(), info.arg_hr)) {
        const int dst_hr = pn.pattern.SetDest().RegNo();
        const RtlMachineMode dst_mode = pn.pattern.SetDest().mode;
        const int dst_span = std::max(1, HardRegnoNregs(dst_hr, {dst_mode, ""}, ctx.mips_cfg));
        if (IsCallerSavedInClass(dst_hr, is_fpr, ctx.mips_cfg) && dst_hr != info.arg_hr &&
            HardRegnoModeOk(info.arg_hr, {dst_mode, ""}, ctx.mips_cfg)) {
          // Trace single-block local web of `dst_hr` starting at `i` in `b`.
          std::optional<size_t> death_j;
          for (size_t j = i + 1; j < ctx.parsed[b].size(); ++j) {
            if (ctx.sums[b][j].is_call) {
              break;
            }
            const bool w_dst =
                HardRegSetIntersectsSpan(ctx.sums[b][j].written_regs, dst_hr, dst_span);
            const bool r_dst = HardRegSetIntersectsSpan(ctx.sums[b][j].read_regs, dst_hr, dst_span);
            if (w_dst && !r_dst) {
              break;
            }
            if (r_dst && !w_dst &&
                RegDeadCoversHardRegSpan(ctx.parsed[b][j], dst_hr, dst_span, ctx.mips_cfg)) {
              death_j = j;
              break;
            }
            if (w_dst && r_dst && ctx.parsed[b][j].pattern.IsSet() &&
                (ctx.parsed[b][j].pattern.SetDest().flags.integrated ||
                 !DirectOperandMentionsHardReg(ctx.parsed[b][j].pattern.SetSrc(), dst_hr))) {
              death_j = j;
              break;
            }
          }
          if (death_j.has_value()) {
            // Confirm `dst_hr` is not live-out from `[i, death_j]` without
            // redefinition after `death_j`.
            bool escapes = false;
            for (size_t succ : cfg.rpo_blocks[b].successors) {
              for (int w = 0; w < dst_span && succ < n; ++w) {
                if (BlockLiveInContains(cfg, succ, dst_hr + w)) {
                  bool redefined_after = false;
                  for (size_t k = *death_j; k < ctx.parsed[b].size(); ++k) {
                    if (ctx.sums[b][k].written_regs.TestBit(dst_hr + w)) {
                      redefined_after = true;
                      break;
                    }
                  }
                  if (!redefined_after) {
                    escapes = true;
                  }
                }
              }
            }
            if (!escapes) {
              const int p_loc = kProbePseudoBase;
              const int p_arg = kProbePseudoBase + 1;
              auto build_b_probe_with_ploc = [&](RtlControlFlowGraph* probe, size_t blk_idx) {
                for (size_t k = i; k <= *death_j; ++k) {
                  auto kp = ParsePatternAndNotes(probe->rpo_blocks[blk_idx].instructions[k]);
                  if (!kp.ok()) {
                    continue;
                  }
                  const bool rewrite_dst = (k < *death_j);
                  const bool rewrite_src = (k > i);
                  RewriteHardRegInInsn(&*kp, dst_hr, p_loc, /*skip_integrated=*/true,
                                       /*rewrite_dest=*/k == i || rewrite_dst,
                                       /*rewrite_src=*/rewrite_src);
                  ReplaceBlockInsnString(&probe->rpo_blocks[blk_idx], k, *kp);
                }
                probe->rpo_blocks[blk_idx].SyncRtlInsnsFromInstructions();
              };

              RtlControlFlowGraph base_probe = cfg;
              BuildBaseProbeForStealGuard(ctx, info, b, i, *death_j, dst_hr, &base_probe);

              // H0: `arg_hr` remains a hard register in `b`.
              RtlControlFlowGraph probe_h0 = base_probe;
              build_b_probe_with_ploc(&probe_h0, b);
              const std::optional<LocalAllocProbeResult> loc_h0 =
                  RunForwardLocalAllocProbe(&probe_h0, b, ctx.profile, ctx.mips_cfg);
              if (loc_h0.has_value() && loc_h0->sim_hr.contains(p_loc) &&
                  loc_h0->sim_hr.at(p_loc) == info.arg_hr &&
                  QtyForPseudoHasPhysSugg(loc_h0->model, p_loc, info.arg_hr)) {
                // H1: lift `W_arg` to multi-block pseudo `p_arg` via entry
                // copy; verify `p_loc` loses its `arg_hr` suggestion.
                RtlControlFlowGraph probe_h1 = base_probe;
                const size_t shift = LiftEntryArgWebToPseudo(
                    ctx, info, b0_pos, b0_needs_new_preheader, p_arg, &probe_h1);
                build_b_probe_with_ploc(&probe_h1, b + shift);
                const std::optional<LocalAllocProbeResult> loc_h1 =
                    RunForwardLocalAllocProbe(&probe_h1, b + shift, ctx.profile, ctx.mips_cfg);
                if (!loc_h1.has_value() ||
                    !QtyForPseudoHasPhysSugg(loc_h1->model, p_loc, info.arg_hr)) {
                  return true;
                }
              }
            }
          }
        }
      }
      if (writes_arg || HasRegDeadForRegno(pn, info.arg_hr)) {
        arg_still_entry = false;
      }
    }
  }
  return false;
}

// Checks whether a hard register range `[pref_hr, pref_hr + span)` is unused
// throughout natural loop `loop` while a higher-order caller-saved web in the
// same class is live-in at `loop.header`.
bool LoopHasHigherLiveRegSkippingFreePref(const ParsedCfgContext& ctx, const NaturalLoopInfo& loop,
                                          int pref_hr, int arg_hr, int span, bool is_fpr) {
  const RtlControlFlowGraph& cfg = *ctx.cfg;
  const size_t n = cfg.rpo_blocks.size();
  if (!IsCallerSavedInClass(pref_hr, is_fpr, ctx.mips_cfg) || pref_hr == arg_hr ||
      (span > 1 && (pref_hr % 2) != 0)) {
    return false;
  }
  for (size_t b = 0; b < n; ++b) {
    if (!loop.members[b]) {
      continue;
    }
    for (int w = 0; w < span; ++w) {
      if (BlockLiveInContains(cfg, b, pref_hr + w)) {
        return false;
      }
    }
    for (const InsnHardRegSummary& s : ctx.sums[b]) {
      if (HardRegSetIntersectsSpan(s.read_regs, pref_hr, span) ||
          HardRegSetIntersectsSpan(s.written_regs, pref_hr, span)) {
        return false;
      }
    }
  }
  const int class_hi = is_fpr ? 52 : 26;
  for (int hr_w = pref_hr + span; hr_w < class_hi; ++hr_w) {
    if (!IsCallerSavedInClass(hr_w, is_fpr, ctx.mips_cfg) ||
        (hr_w >= arg_hr && hr_w < arg_hr + span) || !ctx.written_anywhere.TestBit(hr_w) ||
        !BlockLiveInContains(cfg, loop.header, hr_w)) {
      continue;
    }
    return true;
  }
  return false;
}

// Multi-block unmodified loop-argument preference verification
// (`global.c:834-883, 904-1193, 1535-1619`): lifts `W_arg` to `p_arg` via entry
// copy and simulates `global_alloc_model` to verify `p_arg -> arg_hr` and that
// `base_hard_reg_preferences[a_arg]` acquires a lower free caller-saved
// `pref_hr` explaining a higher-order loop-live web skipping `pref_hr`.
bool VerifyGlobalAllocUnmodifiedLoopArgPreference(const ParsedCfgContext& ctx,
                                                  const EntryArgWebInfo& info, size_t b0_pos,
                                                  bool b0_needs_new_preheader) {
  if (ctx.loops.empty() || info.written_in_web) {
    return false;
  }
  const bool is_fpr = (info.arg_hr >= kFirstFprRegnum);
  RtlControlFlowGraph probe = *ctx.cfg;
  LiftEntryArgWebToPseudo(ctx, info, b0_pos, b0_needs_new_preheader, kProbePseudoBase, &probe);
  const GlobalAllocProbeResult res = RunForwardGlobalAllocProbe(&probe, ctx.profile, ctx.mips_cfg);
  if (kProbePseudoBase >= static_cast<int>(res.sim.reg_renumber.size()) ||
      res.sim.reg_renumber[kProbePseudoBase] != info.arg_hr) {
    return false;
  }
  const int a_arg = res.model.reg_allocno[kProbePseudoBase];
  if (a_arg < 0) {
    return false;
  }
  const HardRegSet& prefs = res.model.base_hard_reg_preferences[a_arg];
  const int class_lo = is_fpr ? kFirstFprRegnum : 2;
  const int class_hi = is_fpr ? 52 : 26;
  for (int pref_hr = class_lo; pref_hr < class_hi; ++pref_hr) {
    if (!prefs.TestBit(pref_hr) || pref_hr == info.arg_hr ||
        !HardRegnoModeOk(pref_hr, {info.arg_mode, ""}, ctx.mips_cfg)) {
      continue;
    }
    for (const NaturalLoopInfo& loop : ctx.loops) {
      if (info.live_web[loop.header] && BlockLiveInContains(*ctx.cfg, loop.header, info.arg_hr) &&
          LoopHasHigherLiveRegSkippingFreePref(ctx, loop, pref_hr, info.arg_hr, info.span,
                                               is_fpr)) {
        return true;
      }
    }
  }
  return false;
}

// Multi-block sequential-loop preheader split verification
// (`global.c:781-824` `expand_preferences` + `global.c:614-775` `CONFLICTP` +
// `sched.c:1382` multi-cycle shadow): splits `W_arg` at unique non-entry
// preheader `pre_b` of `writer_loop` into `p_arg` (`B0..pre_b`) and `p_iv`
// (`pre_b..writer_loop`) and verifies via `global_alloc_model` that
// `!ConflictP(a_arg, a_iv)`, both allocate to `arg_hr`, and `expand_preferences`
// propagates a lower free caller-saved preference `pref_hr` into an earlier loop.
std::optional<size_t> FindGlobalAllocPreheaderSplit(const ParsedCfgContext& ctx,
                                                    const EntryArgWebInfo& info, size_t b0_pos,
                                                    bool b0_needs_new_preheader,
                                                    bool check_sched2_multi_cycle) {
  if (ctx.loops.empty() || !info.written_in_web) {
    return std::nullopt;
  }
  const RtlControlFlowGraph& cfg = *ctx.cfg;
  const size_t n = cfg.rpo_blocks.size();
  const NaturalLoopInfo* writer_loop = nullptr;
  for (size_t b = 1; b < n; ++b) {
    if (!info.live_web[b]) {
      continue;
    }
    bool writes_b = false;
    for (const InsnHardRegSummary& s : ctx.sums[b]) {
      if (HardRegSetIntersectsSpan(s.written_regs, info.arg_hr, info.span)) {
        writes_b = true;
        break;
      }
    }
    if (!writes_b) {
      continue;
    }
    const NaturalLoopInfo* found = nullptr;
    for (const NaturalLoopInfo& loop : ctx.loops) {
      if (loop.members[b]) {
        found = &loop;
        break;
      }
    }
    if (found == nullptr || (writer_loop != nullptr && writer_loop != found)) {
      return std::nullopt;
    }
    writer_loop = found;
  }
  if (writer_loop == nullptr || writer_loop->header < 2) {
    return std::nullopt;
  }

  std::optional<size_t> pre_b;
  for (size_t p : ctx.preds[writer_loop->header]) {
    if (writer_loop->members[p]) {
      continue;
    }
    if (pre_b.has_value()) {
      return std::nullopt;
    }
    pre_b = p;
  }
  if (!pre_b.has_value() || *pre_b == 0 || *pre_b >= writer_loop->header ||
      !info.live_web[*pre_b] || ctx.any_in_loop[*pre_b] ||
      cfg.rpo_blocks[*pre_b].successors.size() != 1 ||
      !BlockLiveInContains(cfg, *pre_b, info.arg_hr)) {
    return std::nullopt;
  }
  if (check_sched2_multi_cycle &&
      HasPreTouchMultiCycleInBlock(ctx, *pre_b, /*start_idx=*/0, info.arg_hr, info.span)) {
    return std::nullopt;
  }

  // Build H1 probe: `p_arg` in `B0..preds(pre_b)` + loop exits where `arg_hr`
  // is still live-in, `(set p_iv p_arg)` at `pre_pos` of `pre_b`, and `p_iv`
  // in `pre_b[pre_pos..]` and `writer_loop`.
  const int p_arg = kProbePseudoBase;
  const int p_iv = kProbePseudoBase + 1;
  RtlControlFlowGraph probe = cfg;
  std::vector<bool> skip_for_p_arg = writer_loop->members;
  skip_for_p_arg[*pre_b] = true;
  const size_t shift = LiftEntryArgWebToPseudo(ctx, info, b0_pos, b0_needs_new_preheader, p_arg,
                                               &probe, &skip_for_p_arg);
  for (size_t b = 0; b < n; ++b) {
    if (!writer_loop->members[b]) {
      continue;
    }
    for (size_t i = 0; i < ctx.parsed[b].size(); ++i) {
      auto parsed = ParsePatternAndNotes(probe.rpo_blocks[b + shift].instructions[i]);
      if (parsed.ok()) {
        RewriteHardRegInInsn(&*parsed, info.arg_hr, p_iv, /*skip_integrated=*/true);
        ReplaceBlockInsnString(&probe.rpo_blocks[b + shift], i, *parsed);
      }
    }
    probe.rpo_blocks[b + shift].SyncRtlInsnsFromInstructions();
    for (size_t succ : cfg.rpo_blocks[b].successors) {
      if (succ < n && !writer_loop->members[succ] && BlockLiveInContains(cfg, succ, info.arg_hr)) {
        probe.rpo_blocks[succ + shift].instructions.push_back(
            FormatInsnWithoutCallFusage(RtlPatternAndNotes{
                .pattern = RtlExpr::MakeUse(RtlExpr::MakeReg(info.arg_mode, p_arg)),
            }));
        probe.rpo_blocks[succ + shift].SyncRtlInsnsFromInstructions();
      }
    }
  }
  RtlBasicBlock& pre_blk = probe.rpo_blocks[*pre_b + shift];
  size_t pre_pos = 0;
  while (pre_pos < pre_blk.instructions.size()) {
    auto p = ParsePatternAndNotes(pre_blk.instructions[pre_pos]);
    if (!p.ok() || p->pattern.op != RtlOp::kNote) {
      break;
    }
    ++pre_pos;
  }
  for (size_t i = pre_pos; i < pre_blk.instructions.size(); ++i) {
    auto parsed = ParsePatternAndNotes(pre_blk.instructions[i]);
    if (parsed.ok()) {
      RewriteHardRegInInsn(&*parsed, info.arg_hr, p_iv, /*skip_integrated=*/true);
      ReplaceBlockInsnString(&pre_blk, i, *parsed);
    }
  }
  pre_blk.instructions.insert(pre_blk.instructions.begin() + static_cast<ptrdiff_t>(pre_pos),
                              MakePseudoCopyInsn(p_iv, p_arg, info.arg_mode));
  pre_blk.SyncRtlInsnsFromInstructions();

  const GlobalAllocProbeResult res = RunForwardGlobalAllocProbe(&probe, ctx.profile, ctx.mips_cfg);
  if (p_iv >= static_cast<int>(res.sim.reg_renumber.size())) {
    return std::nullopt;
  }
  const int a_arg = res.model.reg_allocno[p_arg];
  const int a_iv = res.model.reg_allocno[p_iv];
  if (a_arg < 0 || a_iv < 0 || res.model.ConflictP(a_arg, a_iv) ||
      res.model.ConflictP(a_iv, a_arg) || res.sim.reg_renumber[p_arg] != info.arg_hr ||
      res.sim.reg_renumber[p_iv] != info.arg_hr) {
    return std::nullopt;
  }

  // `global.c:781-824` (`expand_preferences`) propagated `a_iv`'s preferences
  // into `a_arg`; confirm a lower free caller-saved preference in an earlier
  // loop where `W_arg` and a higher caller-saved web are live-in.
  const bool is_fpr = (info.arg_hr >= kFirstFprRegnum);
  const HardRegSet& propagated_prefs = res.model.base_hard_reg_preferences[a_arg];
  const int class_lo = is_fpr ? kFirstFprRegnum : 2;
  const int class_hi = is_fpr ? 52 : 26;
  for (int pref_hr = class_lo; pref_hr < class_hi; ++pref_hr) {
    if (!propagated_prefs.TestBit(pref_hr) || pref_hr == info.arg_hr ||
        !HardRegnoModeOk(pref_hr, {info.arg_mode, ""}, ctx.mips_cfg)) {
      continue;
    }
    for (const NaturalLoopInfo& earlier_loop : ctx.loops) {
      if (earlier_loop.header < writer_loop->header && !earlier_loop.members[writer_loop->header] &&
          info.live_web[earlier_loop.header] &&
          BlockLiveInContains(cfg, earlier_loop.header, info.arg_hr) &&
          LoopHasHigherLiveRegSkippingFreePref(ctx, earlier_loop, pref_hr, info.arg_hr, info.span,
                                               is_fpr)) {
        return pre_b;
      }
    }
  }
  return std::nullopt;
}

// Verifies via `local_alloc_model` (`local-alloc.c:2073-2217` `find_free_reg`)
// that lifting `info`'s entry argument web to a multi-block pseudo `p_arg`
// causes no block-local pseudo in `W_arg`'s live blocks to steal `arg_hr` or
// contradict a higher-order observed local register.
bool VerifyEntryArgLiftSafeUnderLocalAlloc(const ParsedCfgContext& ctx, const EntryArgWebInfo& info,
                                           size_t b0_pos) {
  if (info.arg_mode != RtlMachineMode::kSi && info.arg_mode != RtlMachineMode::kDi &&
      info.arg_mode != RtlMachineMode::kSf && info.arg_mode != RtlMachineMode::kDf) {
    return false;
  }
  const bool is_fpr = (info.arg_hr >= kFirstFprRegnum);
  if (!IsCallerSavedInClass(info.arg_hr, is_fpr, ctx.mips_cfg)) {
    return false;
  }
  const RtlControlFlowGraph& cfg = *ctx.cfg;
  const size_t n = cfg.rpo_blocks.size();
  const int class_lo = is_fpr ? kFirstFprRegnum : 2;
  const int class_hi = is_fpr ? 64 : 26;

  // Lift `W_arg` to multi-block pseudo `p_arg` (unallocated during
  // `local_alloc`) and verify on every block `b` in `W_arg` that every
  // block-local non-integrated write in `arg_hr`'s class simulates cleanly
  // without stealing `arg_hr` or failing to reach a higher-order `obs_hr`.
  const int p_arg = kProbePseudoBase;
  RtlControlFlowGraph base_probe = cfg;
  LiftEntryArgWebToPseudo(ctx, info, b0_pos, /*b0_needs_new_preheader=*/false, p_arg, &base_probe);

  const absl::btree_set<size_t> b0_prologue_indices =
      ctx.parsed.empty() ? absl::btree_set<size_t>{}
                         : CollectBlock0PrologueInsnIndices(ctx.parsed[0], ctx.mips_cfg.gp_64bit,
                                                            ctx.mips_cfg.float_64bit);

  for (size_t b = 0; b < n; ++b) {
    if (!info.live_web[b]) {
      continue;
    }
    // Collect block-local single-block hard-reg writes in `arg_hr`'s class
    // during `W_arg`'s live prefix in block `b`. Skip block-0 prologue setup
    // insns (`toplev.c:3103`, `config/mips/mips.c:4614-4821`), which do not
    // exist during `local_alloc` (`toplev.c:3057`).
    bool cur_live = true;
    absl::btree_set<int> checked_local_hrs;
    for (size_t i = 0; i < ctx.parsed[b].size() && cur_live; ++i) {
      if (b == 0 && b0_prologue_indices.contains(i)) {
        continue;
      }
      const RtlPatternAndNotes& pn = ctx.parsed[b][i];
      const InsnHardRegSummary& s = ctx.sums[b][i];
      const int integrated_dst = (pn.pattern.IsSet() && pn.pattern.SetDest().IsHardReg() &&
                                  pn.pattern.SetDest().flags.integrated)
                                     ? pn.pattern.SetDest().RegNo()
                                     : -1;
      for (int hr = class_lo; hr < class_hi; ++hr) {
        if ((hr >= info.arg_hr && hr < info.arg_hr + info.span) || hr == integrated_dst ||
            !s.written_regs.TestBit(hr) || checked_local_hrs.contains(hr)) {
          continue;
        }
        bool is_global_hr = BlockLiveInContains(cfg, b, hr);
        if (!is_global_hr) {
          for (size_t succ : cfg.rpo_blocks[b].successors) {
            if (succ < n && BlockLiveInContains(cfg, succ, hr)) {
              is_global_hr = true;
              break;
            }
          }
        }
        if (is_global_hr) {
          continue;
        }
        checked_local_hrs.insert(hr);
        if (!IsCallerSavedInClass(hr, is_fpr, ctx.mips_cfg)) {
          return false;
        }
        // Probe `local_alloc_model` on block `b` with `hr` lifted to local
        // pseudo `p_loc` while `p_arg` is unallocated (`arg_hr` free!).
        const int p_loc = kProbePseudoBase + 1;
        RtlControlFlowGraph loc_probe = base_probe;
        for (size_t k = 0; k < ctx.parsed[b].size(); ++k) {
          if (b == 0 && b0_prologue_indices.contains(k)) {
            continue;
          }
          const size_t probe_idx = (b == 0 && k >= b0_pos) ? (k + 1) : k;
          auto kp = ParsePatternAndNotes(loc_probe.rpo_blocks[b].instructions[probe_idx]);
          if (kp.ok()) {
            RewriteHardRegInInsn(&*kp, hr, p_loc, /*skip_integrated=*/true);
            ReplaceBlockInsnString(&loc_probe.rpo_blocks[b], probe_idx, *kp);
          }
        }
        loc_probe.rpo_blocks[b].SyncRtlInsnsFromInstructions();
        const std::optional<LocalAllocProbeResult> loc =
            RunForwardLocalAllocProbe(&loc_probe, b, ctx.profile, ctx.mips_cfg);
        if (!loc.has_value() || !loc->sim_hr.contains(p_loc)) {
          if (hr > info.arg_hr) {
            return false;
          }
          continue;
        }
        const int sim = loc->sim_hr.at(p_loc);
        if (sim == info.arg_hr || (hr > info.arg_hr && sim != hr)) {
          return false;
        }
      }
      const bool reads = HardRegSetIntersectsSpan(s.read_regs, info.arg_hr, info.span);
      const bool writes = HardRegSetIntersectsSpan(s.written_regs, info.arg_hr, info.span);
      if (writes) {
        if (!reads || HasRegDeadForRegno(pn, info.arg_hr)) {
          cur_live = false;
        }
      } else if (HasRegDeadForRegno(pn, info.arg_hr)) {
        cur_live = false;
      }
    }
  }
  return true;
}

// Multi-block RMW-mutated entry argument check under `sched1`
// (`function.c:3629-3641`, `sched.c:2469-2493` `birthing_insn_p`,
// `local-alloc.c:2073-2217` `find_free_reg`): restores the entry self-move so
// `reg_n_sets[p_arg] >= 2` is reconstructed for `sched1`.
bool VerifySched1MutatedArgSafeUnderLocalAlloc(const ParsedCfgContext& ctx,
                                               const EntryArgWebInfo& info, size_t b0_pos,
                                               bool b0_needs_new_preheader) {
  if (!ctx.flags.RunsSched1() || b0_needs_new_preheader || !info.has_rmw_mutation) {
    return false;
  }
  return VerifyEntryArgLiftSafeUnderLocalAlloc(ctx, info, b0_pos);
}

// Mirrors `function.c:3629-3641` + `flow.c:2047` + `combine.c:6889, 10033`:
// when a multi-block incoming ABI argument `arg_hr` is overwritten by a single
// non-entry constant assignment `(set arg_hr (const_int|const_double ...))` in
// a conditional override block `b_write > 0` (`!info.live_web[b_write]`) whose
// value flows into `W_arg` and is read in a later block `b_use > b_write`,
// omitting the entry self-move leaves `reg_n_sets[arg_hr] == 1`, causing
// `combine.c`'s `get_last_value`/`nonzero_bits` to unsoundly treat the
// branch-local constant as globally invariant across labels. Restore the entry
// self-move when safe under `local_alloc_model`.
bool VerifySingleConditionalWriteArgCombineGuard(const ParsedCfgContext& ctx,
                                                 const EntryArgWebInfo& info, size_t b0_pos,
                                                 bool b0_needs_new_preheader) {
  if (!ctx.flags.RunsOptimizerPasses() || b0_needs_new_preheader || info.written_in_b0 ||
      info.written_in_web || info.crosses_call || !info.live_in_other) {
    return false;
  }
  const RtlControlFlowGraph& cfg = *ctx.cfg;
  const size_t n = cfg.rpo_blocks.size();
  int total_writes = 0;
  size_t b_write = n;
  size_t i_write = 0;
  for (size_t b = 0; b < n; ++b) {
    for (size_t i = 0; i < ctx.sums[b].size(); ++i) {
      if (HardRegSetIntersectsSpan(ctx.sums[b][i].written_regs, info.arg_hr, info.span)) {
        ++total_writes;
        b_write = b;
        i_write = i;
      }
    }
  }
  if (total_writes != 1 || b_write == 0 || b_write >= n || info.live_web[b_write]) {
    return false;
  }
  const RtlPatternAndNotes& wpn = ctx.parsed[b_write][i_write];
  if (!wpn.pattern.IsSet() || wpn.pattern.children.size() != 2 ||
      !(wpn.pattern.SetSrc().IsConstInt() || wpn.pattern.SetSrc().op == RtlOp::kConstDouble)) {
    return false;
  }
  for (size_t i = i_write + 1; i < ctx.sums[b_write].size(); ++i) {
    if (ctx.sums[b_write][i].is_call || HasRegDeadForRegno(ctx.parsed[b_write][i], info.arg_hr)) {
      return false;
    }
  }
  bool feeds_live_web = false;
  for (size_t succ : cfg.rpo_blocks[b_write].successors) {
    if (succ < n && info.live_web[succ]) {
      feeds_live_web = true;
      break;
    }
  }
  if (!feeds_live_web) {
    return false;
  }
  bool has_later_use = false;
  for (size_t b = b_write + 1; b < n; ++b) {
    for (size_t i = 0; i < ctx.sums[b].size(); ++i) {
      if (ctx.sums[b][i].is_call) {
        return false;
      }
      if (info.live_web[b] &&
          HardRegSetIntersectsSpan(ctx.sums[b][i].read_regs, info.arg_hr, info.span)) {
        has_later_use = true;
        break;
      }
    }
    if (has_later_use) {
      break;
    }
  }
  if (!has_later_use) {
    return false;
  }
  return VerifyEntryArgLiftSafeUnderLocalAlloc(ctx, info, b0_pos);
}

struct RestoredB0Arg {
  int hr = -1;
  RtlMachineMode mode = RtlMachineMode::kNone;
  bool attach_reg_dead = true;
};

struct ArgSelfMoveRestorePlan {
  bool b0_needs_new_preheader = false;
  size_t b0_pos = 0;
  std::vector<RestoredB0Arg> b0_restored_args;
  std::vector<std::tuple<size_t, int, RtlMachineMode>> preheader_restored_args;
};

// Mirrors `function.c:3803-3835` (`assign_parms`), `caller-save.c:261-340,
// 349-509, 646-770`, and `sched.c:4803-4821`: when an incoming register
// argument in `B0` is caller-saved to a stack slot before the first `CALL_INSN`
// without prior redefinition and restored into the same hard register after the
// call (with no `REG_DEAD (mem ...)` spill-slot note), `assign_parms` emitted a
// leading `(set (reg:M arg_hr) (reg:M arg_hr)) (REG_DEAD (reg:M arg_hr))` copy
// that post-reload `sched2`/`jump2` deleted.
bool VerifyCallerSavedEntryArgSelfMove(const ParsedCfgContext& ctx, const EntryArgWebInfo& info,
                                       size_t b0_pos) {
  if (!ctx.flags.flag_caller_saves || info.written_in_web || !info.crosses_call) {
    return false;
  }
  const int arg_bytes = ModeByteSize({info.arg_mode, ""});
  if (arg_bytes <= 0) return false;
  const int base_reg = ctx.cfg->sideband.frame_pointer_needed ? 30 : 29;
  auto extract_base_mem = [&](const RtlExpr& mem, int64_t* out_off, int64_t* out_bytes) -> bool {
    if (mem.op != RtlOp::kMem || mem.children.size() != 1 || mem.flags.volatil ||
        mem.flags.in_struct || mem.flags.unchanging) {
      return false;
    }
    const int bytes = ModeByteSize({mem.mode, mem.raw_mode});
    if (bytes <= 0) return false;
    const RtlExpr& addr = mem.children[0];
    if (addr.IsHardReg() && !addr.IsArgPointerReg() && addr.RegNo() == base_reg) {
      *out_off = 0;
      *out_bytes = bytes;
      return true;
    }
    if (addr.op == RtlOp::kPlus && addr.children.size() == 2 && addr.children[0].IsHardReg() &&
        !addr.children[0].IsArgPointerReg() && addr.children[0].RegNo() == base_reg &&
        addr.children[1].IsConstInt() && addr.children[1].int_val >= 0) {
      *out_off = addr.children[1].int_val;
      *out_bytes = bytes;
      return true;
    }
    return false;
  };
  auto has_any_reg_note_kind = [](const RtlPatternAndNotes& pn, bool reject_dead) {
    return std::any_of(pn.reg_notes.begin(), pn.reg_notes.end(), [&](const RtlRegNote& n) {
      return n.kind == RtlMachineMode::kRegEquiv || n.kind == RtlMachineMode::kRegEqual ||
             (reject_dead && n.kind == RtlMachineMode::kRegDead);
    });
  };
  auto has_arg_span_reg_dead = [&](const RtlPatternAndNotes& pn) {
    for (int w = 0; w < info.span; ++w) {
      if (HasRegDeadForRegno(pn, info.arg_hr + w)) return true;
    }
    return false;
  };
  const auto& b0 = ctx.parsed[0];
  const auto& s0 = ctx.sums[0];
  std::optional<int64_t> save_off;
  size_t save_idx = b0.size();
  size_t call_idx = b0.size();
  for (size_t i = b0_pos; i < b0.size(); ++i) {
    if (s0[i].is_call) {
      call_idx = i;
      break;
    }
    if (HardRegSetIntersectsSpan(s0[i].written_regs, info.arg_hr, info.span) ||
        has_arg_span_reg_dead(b0[i])) {
      return false;
    }
    const RtlExpr& pat = b0[i].pattern;
    int64_t off = 0, mbytes = 0;
    if (pat.IsSet() && pat.SetSrc().IsHardReg() && !pat.SetSrc().flags.integrated &&
        pat.SetSrc().RegNo() == info.arg_hr && pat.SetSrc().mode == info.arg_mode &&
        pat.SetDest().mode == info.arg_mode && extract_base_mem(pat.SetDest(), &off, &mbytes) &&
        !has_any_reg_note_kind(b0[i], true)) {
      save_off = off;
      save_idx = i;
    }
  }
  if (!save_off.has_value() || call_idx >= b0.size()) return false;
  auto overlaps_save_slot = [&](int64_t moff, int64_t mbytes) {
    return moff < *save_off + arg_bytes && *save_off < moff + mbytes;
  };
  auto insn_writes_overlapping_save_slot = [&](const RtlExpr& pat) {
    auto check_set = [&](const RtlExpr& elem) {
      int64_t moff = 0, mbytes = 0;
      return elem.IsSet() && extract_base_mem(elem.SetDest(), &moff, &mbytes) &&
             overlaps_save_slot(moff, mbytes);
    };
    if (pat.op == RtlOp::kParallel) {
      return std::any_of(pat.children.begin(), pat.children.end(), check_set);
    }
    return check_set(pat);
  };
  // Reject spill slots carrying `(REG_DEAD (mem ...))` overlapping the save slot
  // in any block of the CFG.
  for (size_t b = 0; b < ctx.parsed.size(); ++b) {
    const size_t start_i = (b == 0) ? b0_pos : 0;
    for (size_t i = start_i; i < ctx.parsed[b].size(); ++i) {
      for (const RtlRegNote& n : ctx.parsed[b][i].reg_notes) {
        int64_t doff = 0, dbytes = 0;
        if (n.kind == RtlMachineMode::kRegDead && extract_base_mem(n.datum, &doff, &dbytes) &&
            overlaps_save_slot(doff, dbytes)) {
          return false;
        }
      }
    }
  }
  for (size_t i = save_idx + 1; i < call_idx; ++i) {
    if (insn_writes_overlapping_save_slot(b0[i].pattern)) return false;
  }
  for (size_t j = call_idx + 1; j < b0.size(); ++j) {
    if (s0[j].is_call) continue;
    const RtlExpr& pat = b0[j].pattern;
    int64_t off = 0, mbytes = 0;
    if (pat.IsSet() && pat.SetDest().IsHardReg() && !pat.SetDest().flags.integrated &&
        pat.SetDest().RegNo() == info.arg_hr && pat.SetDest().mode == info.arg_mode &&
        pat.SetSrc().mode == info.arg_mode && extract_base_mem(pat.SetSrc(), &off, &mbytes) &&
        off == *save_off && !has_any_reg_note_kind(b0[j], false)) {
      for (size_t k = j + 1; k < b0.size(); ++k) {
        if (HardRegSetIntersectsSpan(s0[k].read_regs, info.arg_hr, info.span)) return true;
        if (s0[k].is_call || HardRegSetIntersectsSpan(s0[k].written_regs, info.arg_hr, info.span)) {
          return false;
        }
      }
      auto succ_live_in = [&](size_t succ) {
        for (int w = 0; w < info.span; ++w) {
          if (BlockLiveInContains(*ctx.cfg, succ, info.arg_hr + w)) return true;
        }
        return false;
      };
      for (size_t succ : ctx.cfg->rpo_blocks[0].successors) {
        if (succ_live_in(succ)) return true;
      }
      for (size_t succ : ctx.cfg->rpo_blocks[0].addr_vec_targets) {
        if (succ_live_in(succ)) return true;
      }
      return false;
    }
    if (HardRegSetIntersectsSpan(s0[j].written_regs, info.arg_hr, info.span)) return false;
    if (insn_writes_overlapping_save_slot(pat)) return false;
  }
  return false;
}

ArgSelfMoveRestorePlan PlanArgSelfMoveRestores(const ParsedCfgContext& ctx,
                                               bool check_sched2_multi_cycle) {
  ArgSelfMoveRestorePlan plan;
  if (!ctx.valid) {
    return plan;
  }
  const RtlControlFlowGraph& cfg = *ctx.cfg;
  const std::optional<size_t> b0_pos =
      FindEntryBodyInsertPos(cfg.rpo_blocks[0], ctx.mips_cfg.gp_64bit, ctx.mips_cfg.float_64bit);
  if (!b0_pos.has_value()) {
    return plan;
  }
  plan.b0_pos = *b0_pos;
  plan.b0_needs_new_preheader = !ctx.preds[0].empty();

  HardRegSet consumed_arg_words;
  if (!plan.b0_needs_new_preheader) {
    for (size_t i = plan.b0_pos; i < ctx.parsed[0].size(); ++i) {
      if (ctx.parsed[0][i].pattern.op == RtlOp::kNote) {
        continue;
      }
      int existing_hr = -1;
      RtlMachineMode existing_mode = RtlMachineMode::kNone;
      if (!IsLeadingNoopSelfMoveForReg(ctx.parsed[0][i], &existing_hr, &existing_mode)) {
        break;
      }
      MarkHardRegSpan(existing_hr, existing_mode, ctx.mips_cfg, &consumed_arg_words);
    }
  }

  for (int arg_hr : kMipsAbiArgRegs) {
    if (consumed_arg_words.TestBit(arg_hr) ||
        (!ctx.mips_cfg.float_64bit && arg_hr >= 44 && (arg_hr % 2) != 0) ||
        !BlockLiveInContains(cfg, 0, arg_hr)) {
      continue;
    }

    if (!ctx.mips_cfg.gp_64bit && cfg.rpo_blocks.size() == 1 && (arg_hr == 4 || arg_hr == 6) &&
        !consumed_arg_words.TestBit(arg_hr + 1) &&
        (!check_sched2_multi_cycle ||
         !HasPreTouchMultiCycleInBlock(ctx, 0, plan.b0_pos, arg_hr, /*span=*/2)) &&
        VerifySingleBlockDiPairSubwordArgSelfMove(ctx, plan.b0_pos, arg_hr)) {
      consumed_arg_words.SetBit(arg_hr);
      consumed_arg_words.SetBit(arg_hr + 1);
      // Omit `REG_DEAD` (`flow.c:2504-2511` / `sched.c:2872`): subword reads
      // are strictly `SImode`, keeping the self-set a hard-reg self-move.
      plan.b0_restored_args.push_back({arg_hr, RtlMachineMode::kDi, /*attach_reg_dead=*/false});
      continue;
    }

    const std::optional<EntryArgWebInfo> info =
        TraceEntryArgWeb(ctx, arg_hr, plan.b0_needs_new_preheader);
    if (!info.has_value()) {
      continue;
    }
    if (!plan.b0_needs_new_preheader && check_sched2_multi_cycle &&
        HasPreTouchMultiCycleInBlock(ctx, 0, plan.b0_pos, info->arg_hr, info->span)) {
      continue;
    }

    if (info->written_in_b0) {
      if (VerifySingleBlockMutatedArgSelfMove(ctx, *info, plan.b0_pos)) {
        MarkHardRegSpan(info->arg_hr, info->arg_mode, ctx.mips_cfg, &consumed_arg_words);
        plan.b0_restored_args.push_back({info->arg_hr, info->arg_mode, /*attach_reg_dead=*/true});
        continue;
      }
      if (!plan.b0_needs_new_preheader &&
          VerifyCallerSavedEntryArgSelfMove(ctx, *info, plan.b0_pos)) {
        MarkHardRegSpan(info->arg_hr, info->arg_mode, ctx.mips_cfg, &consumed_arg_words);
        plan.b0_restored_args.push_back({info->arg_hr, info->arg_mode, /*attach_reg_dead=*/true});
        continue;
      }
      // A write to `arg_hr` after the entry argument web has already died
      // sets `written_in_b0` while leaving `written_in_web` false; still check
      // whether a first-insn `match_scratch` `PARALLEL` needs the entry copy
      // (`local-alloc.c:1412-1417`).
      if (info->written_in_web || info->crosses_call || info->live_in_other) {
        continue;
      }
    }
    if (info->crosses_call) {
      continue;
    }
    if (!info->live_in_other) {
      if (VerifySingleBlockFirstInsnMatchScratchArgSelfMove(ctx, *info, plan.b0_pos)) {
        consumed_arg_words.SetBit(info->arg_hr);
        plan.b0_restored_args.push_back({info->arg_hr, info->arg_mode, /*attach_reg_dead=*/true});
      }
      continue;
    }

    MarkHardRegSpan(info->arg_hr, info->arg_mode, ctx.mips_cfg, &consumed_arg_words);

    if (VerifyMultiBlockLocalAllocStealGuard(ctx, *info, plan.b0_pos,
                                             plan.b0_needs_new_preheader)) {
      plan.b0_restored_args.push_back({info->arg_hr, info->arg_mode, /*attach_reg_dead=*/true});
      continue;
    }
    if (!info->written_in_web) {
      if (VerifySingleConditionalWriteArgCombineGuard(ctx, *info, plan.b0_pos,
                                                      plan.b0_needs_new_preheader) ||
          VerifyGlobalAllocUnmodifiedLoopArgPreference(ctx, *info, plan.b0_pos,
                                                       plan.b0_needs_new_preheader)) {
        plan.b0_restored_args.push_back({info->arg_hr, info->arg_mode, /*attach_reg_dead=*/true});
      }
      continue;
    }
    if (const std::optional<size_t> pre_b = FindGlobalAllocPreheaderSplit(
            ctx, *info, plan.b0_pos, plan.b0_needs_new_preheader, check_sched2_multi_cycle);
        pre_b.has_value()) {
      plan.b0_restored_args.push_back({info->arg_hr, info->arg_mode, /*attach_reg_dead=*/true});
      plan.preheader_restored_args.emplace_back(*pre_b, info->arg_hr, info->arg_mode);
      continue;
    }
    if (VerifySched1MutatedArgSafeUnderLocalAlloc(ctx, *info, plan.b0_pos,
                                                  plan.b0_needs_new_preheader)) {
      plan.b0_restored_args.push_back({info->arg_hr, info->arg_mode, /*attach_reg_dead=*/true});
    }
  }
  return plan;
}

void ApplyArgSelfMoveRestorePlan(RtlControlFlowGraph* cfg, const CompilationProfile& profile,
                                 ArgSelfMoveRestorePlan plan, bool skip_block_end,
                                 bool only_block_end) {
  if (plan.b0_restored_args.empty()) {
    return;
  }
  auto should_emit = [&](bool is_block_end) {
    if (skip_block_end && is_block_end) {
      return false;
    }
    if (only_block_end && !is_block_end) {
      return false;
    }
    return true;
  };
  bool any_inserted = false;
  if (plan.b0_needs_new_preheader) {
    std::vector<std::string> preheader_insns;
    for (size_t k = 0; k < plan.b0_restored_args.size(); ++k) {
      const bool is_block_end = (k + 1 == plan.b0_restored_args.size());
      if (!should_emit(is_block_end)) {
        continue;
      }
      preheader_insns.push_back(MakeNoopSelfMoveInsn(plan.b0_restored_args[k].hr,
                                                     plan.b0_restored_args[k].mode,
                                                     plan.b0_restored_args[k].attach_reg_dead));
    }
    if (!preheader_insns.empty()) {
      RtlBasicBlock entry_preheader;
      entry_preheader.id = 0;
      entry_preheader.has_label = false;
      entry_preheader.instructions = std::move(preheader_insns);
      entry_preheader.successors = {1};
      entry_preheader.SyncRtlInsnsFromInstructions();
      InsertBlockAt(cfg, 0, std::move(entry_preheader));
      cfg->rpo_blocks[1].has_label = true;
      const std::vector<std::vector<size_t>> preds = BuildPredecessors(*cfg);
      for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
        cfg->rpo_blocks[b].id = static_cast<uint32_t>(b);
        cfg->rpo_blocks[b].predecessors = preds[b];
      }
      for (auto& [pb, hr, mode] : plan.preheader_restored_args) {
        pb += 1;
      }
      SynchronizeCanonicalLabels(cfg,
                                 CanonicalLabelSyncOptions{.strip_call_fusage_on_rewrite = true});
      for (RtlBasicBlock& blk : cfg->rpo_blocks) {
        blk.SyncRtlInsnsFromInstructions();
      }
      any_inserted = true;
    }
  } else {
    RtlBasicBlock& b0 = cfg->rpo_blocks[0];
    bool b0_has_trailing_active = false;
    for (size_t idx = plan.b0_pos; idx < b0.instructions.size(); ++idx) {
      auto p = ParsePatternAndNotes(b0.instructions[idx]);
      if (p.ok() && p->pattern.op != RtlOp::kNote) {
        b0_has_trailing_active = true;
        break;
      }
    }
    bool b0_modified = false;
    for (size_t k = 0; k < plan.b0_restored_args.size(); ++k) {
      const bool is_block_end = !b0_has_trailing_active && (k + 1 == plan.b0_restored_args.size());
      if (!should_emit(is_block_end)) {
        continue;
      }
      const int target_order = LookupAbiArgCanonicalOrder(plan.b0_restored_args[k].hr);
      size_t ins_idx = plan.b0_pos;
      while (ins_idx < b0.instructions.size()) {
        auto p = ParsePatternAndNotes(b0.instructions[ins_idx]);
        if (!p.ok()) {
          break;
        }
        if (p->pattern.op == RtlOp::kNote) {
          ++ins_idx;
          continue;
        }
        int existing_hr = -1;
        RtlMachineMode existing_mode = RtlMachineMode::kNone;
        if (IsLeadingNoopSelfMoveForReg(*p, &existing_hr, &existing_mode) &&
            LookupAbiArgCanonicalOrder(existing_hr) < target_order) {
          ++ins_idx;
          continue;
        }
        break;
      }
      b0.instructions.insert(
          b0.instructions.begin() + static_cast<ptrdiff_t>(ins_idx),
          MakeNoopSelfMoveInsn(plan.b0_restored_args[k].hr, plan.b0_restored_args[k].mode,
                               plan.b0_restored_args[k].attach_reg_dead));
      b0_modified = true;
      any_inserted = true;
    }
    if (b0_modified) {
      b0.SyncRtlInsnsFromInstructions();
    }
  }

  for (size_t idx = 0; idx < plan.preheader_restored_args.size(); ++idx) {
    const auto& [pb, hr, mode] = plan.preheader_restored_args[idx];
    bool is_last_for_pb = true;
    for (size_t nxt = idx + 1; nxt < plan.preheader_restored_args.size(); ++nxt) {
      if (std::get<0>(plan.preheader_restored_args[nxt]) == pb) {
        is_last_for_pb = false;
        break;
      }
    }
    RtlBasicBlock& pblk = cfg->rpo_blocks[pb];
    size_t pos = 0;
    while (pos < pblk.instructions.size()) {
      auto p = ParsePatternAndNotes(pblk.instructions[pos]);
      if (!p.ok() || p->pattern.op != RtlOp::kNote) {
        break;
      }
      ++pos;
    }
    bool pb_has_trailing_active = false;
    for (size_t rem = pos; rem < pblk.instructions.size(); ++rem) {
      auto p = ParsePatternAndNotes(pblk.instructions[rem]);
      if (p.ok() && p->pattern.op != RtlOp::kNote) {
        pb_has_trailing_active = true;
        break;
      }
    }
    const bool is_block_end = !pb_has_trailing_active && is_last_for_pb;
    if (!should_emit(is_block_end)) {
      continue;
    }
    const int target_order = LookupAbiArgCanonicalOrder(hr);
    size_t ins_pos = pos;
    while (ins_pos < pblk.instructions.size()) {
      auto p = ParsePatternAndNotes(pblk.instructions[ins_pos]);
      if (!p.ok()) {
        break;
      }
      if (p->pattern.op == RtlOp::kNote) {
        ++ins_pos;
        continue;
      }
      int existing_hr = -1;
      RtlMachineMode existing_mode = RtlMachineMode::kNone;
      if (IsLeadingNoopSelfMoveForReg(*p, &existing_hr, &existing_mode) &&
          LookupAbiArgCanonicalOrder(existing_hr) < target_order) {
        ++ins_pos;
        continue;
      }
      break;
    }
    pblk.instructions.insert(pblk.instructions.begin() + static_cast<ptrdiff_t>(ins_pos),
                             MakeNoopSelfMoveInsn(hr, mode));
    pblk.SyncRtlInsnsFromInstructions();
    any_inserted = true;
  }
  if (any_inserted) {
    RecomputePostReloadLiveAtStart(cfg, profile);
  }
}

// ============================================================================
// 4. Pre-Schedule `sched2` Call-Arg, Call-Return, and `REG_NO_CONFLICT`
//    Self-Move Restoration (`calls.c:479`, `optabs.c:2485-2526, 2554`,
//    `local-alloc.c:1317-1352`, `sched.c:4803-4821`, `config/mips/mips.md:153-163`,
//    `config/mips/mips.h:2944-2946`).
// ============================================================================

void RestorePreScheduleCallArgNoopMoves(RtlControlFlowGraph* cfg, const CompilationProfile& profile,
                                        bool allow_interblock_def_and_read = false,
                                        bool interblock_fpr_only = false) {
  const ParsedCfgContext ctx = BuildParsedCfgContext(*cfg, profile);
  const size_t n = cfg->rpo_blocks.size();
  if (!ctx.valid || n == 0) {
    return;
  }
  std::vector<HardRegSet> entry_unmodified_in(n);
  for (int hr : kMipsAbiArgRegs) {
    if (BlockLiveInContains(*cfg, 0, hr)) {
      entry_unmodified_in[0].SetBit(hr);
    }
  }
  std::vector<HardRegSet> def_reaches_in(n);
  std::vector<HardRegSet> def_and_read_reaches_in(n);
  bool changed = true;
  while (changed) {
    changed = false;
    for (size_t b = 0; b < n; ++b) {
      HardRegSet cur_entry = entry_unmodified_in[b];
      HardRegSet cur_def = def_reaches_in[b];
      HardRegSet cur_def_and_read = def_and_read_reaches_in[b];
      for (size_t i = 0; i < ctx.parsed[b].size(); ++i) {
        const RtlPatternAndNotes& pn = ctx.parsed[b][i];
        const InsnHardRegSummary& s = ctx.sums[b][i];
        int self_hr = -1;
        RtlMachineMode self_mode = RtlMachineMode::kNone;
        if (!s.is_call && IsLeadingNoopSelfMoveForReg(pn, &self_hr, &self_mode)) {
          continue;
        }
        cur_entry.AndCompl(s.written_regs);
        if (s.is_call) {
          cur_def.Clear();
          cur_def_and_read.Clear();
        } else {
          if (pn.pattern.op != RtlOp::kNote && pn.pattern.op != RtlOp::kUse &&
              pn.pattern.op != RtlOp::kClobber) {
            HardRegSet newly_read = s.read_regs;
            newly_read.lo &= cur_def.lo;
            newly_read.hi &= cur_def.hi;
            cur_def_and_read.Ior(newly_read);
          }
          cur_def_and_read.AndCompl(s.written_regs);
          cur_def.Ior(s.written_regs);
        }
      }
      for (size_t succ : cfg->rpo_blocks[b].successors) {
        if (succ >= n) {
          continue;
        }
        for (int hr : kMipsAbiArgRegs) {
          if (!BlockLiveInContains(*cfg, succ, hr)) {
            continue;
          }
          if (cur_entry.TestBit(hr) && !entry_unmodified_in[succ].TestBit(hr)) {
            entry_unmodified_in[succ].SetBit(hr);
            changed = true;
          }
          if (cur_def.TestBit(hr) && !def_reaches_in[succ].TestBit(hr)) {
            def_reaches_in[succ].SetBit(hr);
            changed = true;
          }
          if (cur_def_and_read.TestBit(hr) && !def_and_read_reaches_in[succ].TestBit(hr)) {
            def_and_read_reaches_in[succ].SetBit(hr);
            changed = true;
          }
        }
      }
    }
  }

  bool any_inserted = false;
  for (size_t b = 0; b < n; ++b) {
    HardRegSet written_since_call;
    HardRegSet read_before_call_in_b;
    HardRegSet self_move_since_call;
    bool before_first_call_in_b = true;
    std::vector<std::string> new_insns;
    std::vector<RtlInsn> new_rtl_insns;
    RtlBasicBlock& blk = cfg->rpo_blocks[b];
    if (blk.rtl_insns.size() != blk.instructions.size()) {
      blk.SyncRtlInsnsFromInstructions();
    }
    bool blk_changed = false;
    for (size_t i = 0; i < ctx.parsed[b].size(); ++i) {
      const RtlPatternAndNotes& pn = ctx.parsed[b][i];
      const InsnHardRegSummary& s = ctx.sums[b][i];
      const bool has_fusage =
          pn.has_explicit_call_fusage ||
          (i < blk.rtl_insns.size() && blk.rtl_insns[i].has_explicit_call_fusage);
      const std::vector<RtlExpr>& fusage =
          pn.has_explicit_call_fusage ? pn.call_fusage : blk.rtl_insns[i].call_fusage;
      if (s.is_call && has_fusage) {
        struct PendingCallSelfMove {
          int hr = 0;
          RtlMachineMode mode = RtlMachineMode::kNone;
          bool attach_reg_dead = true;
        };
        std::vector<PendingCallSelfMove> call_self_moves;
        for (const RtlExpr& item : fusage) {
          if (item.op != RtlOp::kUse || item.children.empty() || !item.children[0].IsHardReg()) {
            continue;
          }
          const int hr = item.children[0].RegNo();
          const RtlMachineMode mode = item.children[0].mode;
          const int span = std::max(1, HardRegnoNregs(hr, {mode, ""}, ctx.mips_cfg));
          bool all_live_in = true;
          for (int w = 0; w < span; ++w) {
            if (!BlockLiveInContains(*cfg, b, hr + w)) {
              all_live_in = false;
              break;
            }
          }
          if (!IsMipsO32CallArgReg(hr) || HardRegSetIntersectsSpan(written_since_call, hr, span) ||
              HardRegSetIntersectsSpan(self_move_since_call, hr, span) || !all_live_in) {
            continue;
          }
          // Mirrors `function.c:assign_parms` + `calls.c:479` + `combine.c` +
          // `sched.c:4803-4821`: an incoming argument register passed straight
          // through to the first call in `b == 0` with no prior reads or writes
          // collapses in `combine` to `(set (reg:M hr) (reg:M hr))` (no
          // `REG_DEAD`) right before the call and is deleted by `sched2`.
          if (b == 0) {
            if (before_first_call_in_b &&
                !HardRegSetIntersectsSpan(read_before_call_in_b, hr, span)) {
              call_self_moves.push_back(
                  PendingCallSelfMove{.hr = hr, .mode = mode, .attach_reg_dead = false});
            }
            continue;
          }
          const bool allow_interblock_for_hr =
              allow_interblock_def_and_read && (!interblock_fpr_only || hr >= kFirstFprRegnum);
          const bool read_before_call =
              read_before_call_in_b.TestBit(hr) ||
              (allow_interblock_for_hr && def_and_read_reaches_in[b].TestBit(hr));
          if (!def_reaches_in[b].TestBit(hr) || entry_unmodified_in[b].TestBit(hr) ||
              !read_before_call) {
            continue;
          }
          call_self_moves.push_back(
              PendingCallSelfMove{.hr = hr, .mode = mode, .attach_reg_dead = true});
        }
        std::sort(call_self_moves.begin(), call_self_moves.end(),
                  [](const PendingCallSelfMove& a, const PendingCallSelfMove& b_item) {
                    return LookupAbiArgCanonicalOrder(a.hr) < LookupAbiArgCanonicalOrder(b_item.hr);
                  });
        // Mirrors `caller-save.c:436-463` (`save_call_clobbered_regs`):
        // `reload` inserts caller-save stack stores immediately before
        // `CALL_INSN`, AFTER `calls.c:479` argument-setup moves. Place restored
        // call-arg self-moves ahead of contiguous immediately-preceding
        // caller-save stack stores of disjoint call-clobbered registers.
        size_t insert_at = new_insns.size();
        if (!call_self_moves.empty()) {
          HardRegSet fusage_regs;
          for (const RtlExpr& item : fusage) {
            if (item.op == RtlOp::kUse && !item.children.empty() && item.children[0].IsHardReg()) {
              MarkHardRegSpan(item.children[0].RegNo(), item.children[0].mode, ctx.mips_cfg,
                              &fusage_regs);
            }
          }
          const int stack_base = cfg->sideband.frame_pointer_needed ? 30 : 29;
          auto is_plain_stack_slot = [&](const RtlExpr& mem) {
            if (!mem.IsMem() || mem.children.size() != 1 || mem.flags.volatil ||
                mem.flags.in_struct || mem.flags.unchanging) {
              return false;
            }
            const RtlExpr& a = mem.children[0];
            if (a.IsHardReg() && !a.IsArgPointerReg() && a.RegNo() == stack_base) {
              return true;
            }
            return a.op == RtlOp::kPlus && a.children.size() == 2 && a.children[0].IsHardReg() &&
                   !a.children[0].IsArgPointerReg() && a.children[0].RegNo() == stack_base &&
                   a.children[1].IsConstInt() && a.children[1].int_val >= 0;
          };
          while (insert_at > 0) {
            auto prev_pn = ParsePatternAndNotes(new_insns[insert_at - 1]);
            if (!prev_pn.ok() || !prev_pn->pattern.IsSet() ||
                prev_pn->pattern.children.size() != 2 || !prev_pn->pattern.SetSrc().IsHardReg() ||
                prev_pn->pattern.SetSrc().flags.integrated ||
                !is_plain_stack_slot(prev_pn->pattern.SetDest())) {
              break;
            }
            const int cs_hr = prev_pn->pattern.SetSrc().RegNo();
            const RtlMachineMode cs_mode = prev_pn->pattern.SetSrc().mode;
            const bool cs_is_fpr = (cs_hr >= kFirstFprRegnum);
            if (!IsCallerSavedInClass(cs_hr, cs_is_fpr, ctx.mips_cfg)) {
              break;
            }
            const int cs_span = std::max(1, HardRegnoNregs(cs_hr, {cs_mode, ""}, ctx.mips_cfg));
            if (HardRegSetIntersectsSpan(fusage_regs, cs_hr, cs_span)) {
              break;
            }
            bool bad_note = false;
            for (const RtlRegNote& n : prev_pn->reg_notes) {
              if (n.kind == RtlMachineMode::kRegEquiv || n.kind == RtlMachineMode::kRegEqual) {
                bad_note = true;
                break;
              }
              if (n.kind == RtlMachineMode::kRegDead && n.datum.IsHardReg()) {
                const int d_hr = n.datum.RegNo();
                const int d_span =
                    std::max(1, HardRegnoNregs(d_hr, {n.datum.mode, ""}, ctx.mips_cfg));
                if (d_hr < cs_hr + cs_span && cs_hr < d_hr + d_span) {
                  bad_note = true;
                  break;
                }
              }
            }
            if (bad_note) {
              break;
            }
            --insert_at;
          }
        }
        for (const PendingCallSelfMove& mv : call_self_moves) {
          std::string mv_s = MakeNoopSelfMoveInsn(mv.hr, mv.mode, mv.attach_reg_dead);
          RtlInsn rinsn;
          rinsn.canonical_pattern = mv_s;
          rinsn.is_synthetic_rtl_expansion = true;
          new_insns.insert(new_insns.begin() + static_cast<ptrdiff_t>(insert_at), std::move(mv_s));
          new_rtl_insns.insert(new_rtl_insns.begin() + static_cast<ptrdiff_t>(insert_at),
                               std::move(rinsn));
          ++insert_at;
          blk_changed = true;
          any_inserted = true;
        }
        before_first_call_in_b = false;
        written_since_call.Clear();
        read_before_call_in_b.Clear();
        self_move_since_call.Clear();
      } else {
        if (s.is_call) {
          before_first_call_in_b = false;
        }
        int self_hr = -1;
        RtlMachineMode self_mode = RtlMachineMode::kNone;
        if (IsLeadingNoopSelfMoveForReg(pn, &self_hr, &self_mode)) {
          MarkHardRegSpan(self_hr, self_mode, ctx.mips_cfg, &self_move_since_call);
        } else {
          HardRegSet unread_reads = s.read_regs;
          unread_reads.AndCompl(written_since_call);
          read_before_call_in_b.Ior(unread_reads);
          written_since_call.Ior(s.written_regs);
        }
      }
      new_insns.push_back(blk.instructions[i]);
      new_rtl_insns.push_back(blk.rtl_insns[i]);
    }
    if (blk_changed) {
      blk.instructions = std::move(new_insns);
      blk.rtl_insns = std::move(new_rtl_insns);
    }
  }
  if (any_inserted) {
    RecomputePostReloadLiveAtStart(cfg, profile);
  }
}

bool ExprHasDirectNonMemHardRegRead(const RtlExpr& expr, int hr, int span,
                                    const MipsTargetConfig& mips_cfg) {
  if (expr.op == RtlOp::kMem) {
    return false;
  }
  if (expr.IsHardReg()) {
    const int nr = std::max(1, HardRegnoNregs(expr.RegNo(), {expr.mode, ""}, mips_cfg));
    return expr.RegNo() < hr + span && hr < expr.RegNo() + nr;
  }
  for (const RtlExpr& ch : expr.children) {
    if (ExprHasDirectNonMemHardRegRead(ch, hr, span, mips_cfg)) {
      return true;
    }
  }
  return false;
}

void RestorePreScheduleCallReturnNoopMoves(RtlControlFlowGraph* cfg,
                                           const CompilationProfile& profile,
                                           bool libcalls_only = false) {
  const ParsedCfgContext ctx = BuildParsedCfgContext(*cfg, profile);
  if (!ctx.valid) {
    return;
  }
  const bool is_two_cycle_load_cpu =
      (ctx.mm.UnitOf(InsnType::kLoad, RtlMachineMode::kSi).ready == 2);
  bool any_inserted = false;
  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    RtlBasicBlock& blk = cfg->rpo_blocks[b];
    const size_t m = ctx.parsed[b].size();
    if (m < 2) {
      continue;
    }
    struct CallRetNoopInsert {
      size_t pos = 0;
      int hr = 2;
      RtlMachineMode mode = RtlMachineMode::kSi;
      bool is_libcall = false;
    };
    std::vector<CallRetNoopInsert> insertions;
    for (size_t call_i = 0; call_i + 1 < m; ++call_i) {
      if (!ctx.sums[b][call_i].is_call) {
        continue;
      }
      const RtlExpr* call_set = SingleSet(ctx.parsed[b][call_i]);
      if (call_set == nullptr || !call_set->SetDest().IsHardReg()) {
        continue;
      }
      const int ret_hr = call_set->SetDest().RegNo();
      const RtlMachineMode ret_mode = call_set->SetDest().mode;
      const bool valid_gpr_ret =
          (ret_hr == 2 && (ret_mode == RtlMachineMode::kSi || ret_mode == RtlMachineMode::kDi));
      const bool valid_fpr_ret =
          (ret_hr == 32 && (ret_mode == RtlMachineMode::kSf || ret_mode == RtlMachineMode::kDf));
      if (!valid_gpr_ret && !valid_fpr_ret) {
        continue;
      }
      const int ret_span = std::max(1, HardRegnoNregs(ret_hr, {ret_mode, ""}, ctx.mips_cfg));

      bool matched = false;
      bool matched_higher_copy_chain = false;
      bool saw_non_killing_other_read = false;
      bool already_has_self_move = false;
      std::optional<size_t> first_use_idx;
      for (size_t k = call_i + 1; k < m; ++k) {
        if (ctx.sums[b][k].is_call || IsAnyJumpOrReturnTopExpr(ctx.parsed[b][k].pattern)) {
          break;
        }
        const bool reads_ret = HardRegSetIntersectsSpan(ctx.sums[b][k].read_regs, ret_hr, ret_span);
        const bool writes_ret =
            HardRegSetIntersectsSpan(ctx.sums[b][k].written_regs, ret_hr, ret_span);
        if (!reads_ret && !writes_ret) {
          continue;
        }
        if (!reads_ret && writes_ret) {
          break;
        }
        const RtlExpr* ks = SingleSet(ctx.parsed[b][k]);
        if (ks != nullptr && ks->SetDest().IsHardReg() && !ks->SetDest().flags.integrated &&
            ks->SetSrc().IsHardReg() && ks->SetDest().RegNo() == ret_hr &&
            ks->SetSrc().RegNo() == ret_hr && ks->SetDest().mode == ret_mode &&
            ks->SetSrc().mode == ret_mode) {
          already_has_self_move = true;
          break;
        }
        const bool has_dead_ret = HasRegDeadForRegno(ctx.parsed[b][k], ret_hr);

        if (ks != nullptr && ks->SetDest().IsHardReg() && ks->SetDest().RegNo() == ret_hr &&
            ks->SetDest().mode == ret_mode) {
          if (ks->SetDest().flags.integrated) {
            if (ret_hr == 2 && !saw_non_killing_other_read && has_dead_ret) {
              if (!first_use_idx.has_value()) {
                first_use_idx = k;
              }
              matched = true;
            }
            break;
          }
          if (!has_dead_ret) {
            if (!first_use_idx.has_value()) {
              first_use_idx = k;
            }
            continue;
          }
          // Mirrors `calls.c:2031-2039, 2114` (`emit_move_insn`/`copy_to_reg`),
          // `config/mips/mips.h:1881-1884, 1915-1917` (`FUNCTION_ARG_REGNO_P`),
          // `local-alloc.c:1266-1300, 1798-1835, 2145-2195`
          // (`combine_regs`/`qty_phys_copy_sugg`/`find_free_reg`), and
          // `sched.c:4803-4821`: when a post-call dying-input direct-register
          // RMW chain on `ret_hr` (`$v0`/`$f0`) copies `ret_hr` into a MIPS
          // outgoing ABI call-arg register `dst_hr` (`$a0-$a3` / `$f12,$f14`)
          // feeding a downstream `CALL_INSN`, `local_alloc` prefers
          // `qty_phys_copy_sugg = dst_hr` over `qty_phys_sugg = ret_hr` unless
          // the deleted `(set ret_hr ret_hr) (REG_DEAD ret_hr)` self-move
          // supplies `qty_phys_copy_sugg = ret_hr`.
          bool has_higher_bank_copy_sugg = false;
          if (!ks->SetSrc().IsMem() &&
              ExprHasDirectNonMemHardRegRead(ks->SetSrc(), ret_hr, ret_span, ctx.mips_cfg)) {
            for (size_t k2 = k + 1; k2 < m; ++k2) {
              if (ctx.sums[b][k2].is_call || IsAnyJumpOrReturnTopExpr(ctx.parsed[b][k2].pattern)) {
                break;
              }
              const bool k2_reads =
                  HardRegSetIntersectsSpan(ctx.sums[b][k2].read_regs, ret_hr, ret_span);
              const bool k2_writes =
                  HardRegSetIntersectsSpan(ctx.sums[b][k2].written_regs, ret_hr, ret_span);
              if (!k2_reads && !k2_writes) {
                continue;
              }
              if (!k2_reads && k2_writes) {
                break;
              }
              const RtlExpr* k2s = SingleSet(ctx.parsed[b][k2]);
              if (k2s != nullptr && k2s->SetDest().IsHardReg() &&
                  !k2s->SetDest().flags.integrated && k2s->SetDest().mode == ret_mode &&
                  k2s->SetSrc().IsHardReg() && k2s->SetSrc().RegNo() == ret_hr &&
                  k2s->SetSrc().mode == ret_mode && HasRegDeadForRegno(ctx.parsed[b][k2], ret_hr)) {
                const int dst_hr = k2s->SetDest().RegNo();
                const bool valid_abi_arg_dst = (ret_hr == 2)
                                                   ? (dst_hr >= 4 && dst_hr <= 7 &&
                                                      (ret_mode != RtlMachineMode::kDi ||
                                                       ctx.mips_cfg.gp_64bit || (dst_hr % 2) == 0))
                                                   : (dst_hr == 44 || dst_hr == 46);
                bool feeds_downstream_call = false;
                if (valid_abi_arg_dst) {
                  for (size_t c_idx = k2 + 1; c_idx < m; ++c_idx) {
                    if (IsAnyJumpOrReturnTopExpr(ctx.parsed[b][c_idx].pattern)) {
                      break;
                    }
                    if (ctx.sums[b][c_idx].is_call) {
                      const bool parsed_has_fusage = ctx.parsed[b][c_idx].has_explicit_call_fusage;
                      const bool rtl_has_fusage = !parsed_has_fusage &&
                                                  c_idx < blk.rtl_insns.size() &&
                                                  blk.rtl_insns[c_idx].has_explicit_call_fusage;
                      if (parsed_has_fusage || rtl_has_fusage) {
                        const auto& fusage = parsed_has_fusage ? ctx.parsed[b][c_idx].call_fusage
                                                               : blk.rtl_insns[c_idx].call_fusage;
                        HardRegSet fusage_reads;
                        for (const RtlExpr& item : fusage) {
                          if (item.op == RtlOp::kUse && !item.children.empty() &&
                              item.children[0].IsHardReg()) {
                            MarkHardRegSpan(item.children[0].RegNo(), item.children[0].mode,
                                            ctx.mips_cfg, &fusage_reads);
                          }
                        }
                        feeds_downstream_call = true;
                        for (int w = 0; w < ret_span; ++w) {
                          if (!fusage_reads.TestBit(dst_hr + w)) {
                            feeds_downstream_call = false;
                            break;
                          }
                        }
                      } else {
                        feeds_downstream_call = true;
                      }
                      break;
                    }
                    if (HardRegSetIntersectsSpan(ctx.sums[b][c_idx].written_regs, dst_hr,
                                                 ret_span)) {
                      break;
                    }
                  }
                }
                bool dst_non_interfering = true;
                if (feeds_downstream_call && !saw_non_killing_other_read) {
                  if (HardRegSetIntersectsSpan(ctx.sums[b][k].written_regs, dst_hr, ret_span) ||
                      (HardRegSetIntersectsSpan(ctx.sums[b][k].read_regs, dst_hr, ret_span) &&
                       !RegDeadCoversHardRegSpan(ctx.parsed[b][k], dst_hr, ret_span,
                                                 ctx.mips_cfg))) {
                    dst_non_interfering = false;
                  }
                  for (size_t j = k + 1; j < k2 && dst_non_interfering; ++j) {
                    if (HardRegSetIntersectsSpan(ctx.sums[b][j].written_regs, dst_hr, ret_span) ||
                        HardRegSetIntersectsSpan(ctx.sums[b][j].read_regs, dst_hr, ret_span)) {
                      dst_non_interfering = false;
                    }
                  }
                }
                if (valid_abi_arg_dst && feeds_downstream_call && dst_non_interfering) {
                  has_higher_bank_copy_sugg = true;
                }
                break;
              }
              if (k2_writes) {
                if (k2s == nullptr || !k2s->SetDest().IsHardReg() ||
                    k2s->SetDest().RegNo() != ret_hr || k2s->SetDest().mode != ret_mode ||
                    k2s->SetDest().flags.integrated || k2s->SetSrc().IsMem() ||
                    !ExprHasDirectNonMemHardRegRead(k2s->SetSrc(), ret_hr, ret_span,
                                                    ctx.mips_cfg)) {
                  break;
                }
                continue;
              }
              if (HasRegDeadForRegno(ctx.parsed[b][k2], ret_hr)) {
                break;
              }
            }
          }
          if (has_higher_bank_copy_sugg) {
            if (!first_use_idx.has_value()) {
              first_use_idx = k;
            }
            matched_higher_copy_chain = true;
          }
          break;
        }

        if (!writes_ret && !has_dead_ret) {
          if (!first_use_idx.has_value()) {
            first_use_idx = k;
          }
          saw_non_killing_other_read = true;
          continue;
        }

        if (ret_hr == 2 && ret_mode == RtlMachineMode::kDi && has_dead_ret &&
            !first_use_idx.has_value() && ks != nullptr && ks->SetDest().IsHardReg() &&
            ctx.parsed[b][k].pattern.op == RtlOp::kParallel &&
            ks->SetDest().mode == RtlMachineMode::kDi && !ks->SetDest().flags.integrated &&
            ks->SetDest().RegNo() != 2 && k + 1 < m) {
          const RtlOp rop = ks->SetSrc().op;
          const bool is_di_op =
              (rop == RtlOp::kPlus || rop == RtlOp::kMinus || rop == RtlOp::kAshift ||
               rop == RtlOp::kAshiftrt || rop == RtlOp::kLshiftrt);
          const RtlExpr& mv = ctx.parsed[b][k + 1].pattern;
          bool mv_has_equiv_or_equal = false;
          for (const RtlRegNote& note : ctx.parsed[b][k + 1].reg_notes) {
            if (note.kind == RtlMachineMode::kRegEquiv || note.kind == RtlMachineMode::kRegEqual) {
              mv_has_equiv_or_equal = true;
              break;
            }
          }
          if (is_di_op && !mv_has_equiv_or_equal && mv.IsSet() && mv.children.size() == 2 &&
              mv.SetDest().IsHardReg() && mv.SetDest().flags.integrated &&
              mv.SetDest().RegNo() == 2 && mv.SetDest().mode == RtlMachineMode::kDi &&
              mv.SetSrc().IsHardReg() && mv.SetSrc().RegNo() == ks->SetDest().RegNo() &&
              mv.SetSrc().mode == RtlMachineMode::kDi) {
            first_use_idx = k;
            matched = true;
          }
        }
        break;
      }

      if (already_has_self_move) {
        continue;
      }
      const bool call_is_libcall = IsGcc272OptabsLibcallPattern(ctx.parsed[b][call_i].pattern);
      if (libcalls_only && !call_is_libcall) {
        continue;
      }
      if (matched_higher_copy_chain && first_use_idx.has_value()) {
        insertions.push_back(CallRetNoopInsert{
            .pos = *first_use_idx,
            .hr = ret_hr,
            .mode = ret_mode,
            .is_libcall = call_is_libcall,
        });
      } else if (matched) {
        size_t insert_pos = call_i + 1;
        if (first_use_idx.has_value() && *first_use_idx > call_i + 1) {
          const HardRegSet first_use_reads = ctx.sums[b][*first_use_idx].read_regs;
          for (size_t j = call_i + 1; j < *first_use_idx; ++j) {
            const bool is_non_mem_indep = !ExprHasMem(ctx.parsed[b][j].pattern);
            const bool writes_fed_reg =
                ((ctx.sums[b][j].written_regs.lo & first_use_reads.lo) != 0) ||
                ((ctx.sums[b][j].written_regs.hi & first_use_reads.hi) != 0);
            const bool is_two_cycle_feeding_load =
                is_two_cycle_load_cpu &&
                ctx.mm.ResultReadyCost(ctx.parsed[b][j], Phase::kSched1) == 2 && writes_fed_reg;
            if (is_non_mem_indep || is_two_cycle_feeding_load) {
              insert_pos = j + 1;
            }
          }
        }
        insertions.push_back(CallRetNoopInsert{
            .pos = insert_pos,
            .hr = ret_hr,
            .mode = ret_mode,
            .is_libcall = call_is_libcall,
        });
      }
    }
    if (insertions.empty()) {
      continue;
    }
    if (blk.rtl_insns.size() != blk.instructions.size()) {
      blk.SyncRtlInsnsFromInstructions();
    }
    std::vector<std::string> new_insns;
    std::vector<RtlInsn> new_rtl_insns;
    new_insns.reserve(m + insertions.size());
    new_rtl_insns.reserve(m + insertions.size());
    size_t ins_cur = 0;
    for (size_t i = 0; i < m; ++i) {
      while (ins_cur < insertions.size() && insertions[ins_cur].pos == i) {
        std::string mv_s =
            MakeNoopSelfMoveInsn(insertions[ins_cur].hr, insertions[ins_cur].mode,
                                 /*attach_reg_dead=*/true,
                                 /*attach_reg_retval=*/insertions[ins_cur].is_libcall);
        RtlInsn rinsn;
        rinsn.canonical_pattern = mv_s;
        rinsn.is_synthetic_rtl_expansion = true;
        new_insns.push_back(std::move(mv_s));
        new_rtl_insns.push_back(std::move(rinsn));
        any_inserted = true;
        ++ins_cur;
      }
      new_insns.push_back(blk.instructions[i]);
      new_rtl_insns.push_back(blk.rtl_insns[i]);
    }
    blk.instructions = std::move(new_insns);
    blk.rtl_insns = std::move(new_rtl_insns);
  }
  if (any_inserted) {
    RecomputePostReloadLiveAtStart(cfg, profile);
  }
}

void RestoreNoConflictSignExtendNoopMoves(RtlControlFlowGraph* cfg,
                                          const CompilationProfile& profile) {
  const ParsedCfgContext ctx = BuildParsedCfgContext(*cfg, profile);
  if (!ctx.valid || ctx.mips_cfg.gp_64bit) {
    return;
  }
  bool any_inserted = false;
  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    RtlBasicBlock& blk = cfg->rpo_blocks[b];
    const size_t m = ctx.parsed[b].size();
    if (m < 3) {
      continue;
    }
    struct PendingNoConflictRestore {
      size_t retval_insert_pos = 0;
      int dh = -1;
      int src_reg = -1;
      RtlMachineMode src_mode = RtlMachineMode::kSi;
      bool need_entry_copy = false;
      bool is_zero_extend = false;
    };
    std::vector<PendingNoConflictRestore> restores;

    for (size_t c = 0; c < m; ++c) {
      const RtlPatternAndNotes& cpn = ctx.parsed[b][c];
      if (cpn.pattern.op != RtlOp::kClobber || cpn.pattern.children.size() != 1 ||
          !cpn.pattern.children[0].IsHardReg() ||
          cpn.pattern.children[0].mode != RtlMachineMode::kDi) {
        continue;
      }
      const bool has_libcall =
          std::any_of(cpn.reg_notes.begin(), cpn.reg_notes.end(),
                      [](const RtlRegNote& n) { return n.kind == RtlMachineMode::kRegLibcall; });
      if (!has_libcall) {
        continue;
      }
      const int dh = cpn.pattern.children[0].RegNo();
      if (dh < 2 || dh > 24 || (dh % 2) != 0) {
        continue;
      }

      int src_reg = -1;
      RtlMachineMode src_mode = RtlMachineMode::kSi;
      std::optional<size_t> word1_idx;
      std::optional<size_t> word0_idx;
      bool is_zero_extend = false;
      bool already_has_retval = false;
      for (size_t k = c + 1; k < m; ++k) {
        const RtlPatternAndNotes& kpn = ctx.parsed[b][k];
        if (std::any_of(kpn.reg_notes.begin(), kpn.reg_notes.end(),
                        [](const RtlRegNote& n) { return n.kind == RtlMachineMode::kRegRetval; })) {
          already_has_retval = true;
          break;
        }
        // Per `optabs.c:2485-2525` (`emit_no_conflict_block`), a later
        // `(clobber (reg:DI dh))` begins a distinct block for `dh`; stop so
        // an earlier clobber never steals a later block's `REG_NO_CONFLICT`
        // subword writes and emits duplicate `REG_RETVAL` self-moves.
        if (kpn.pattern.op == RtlOp::kClobber && kpn.pattern.children.size() == 1 &&
            kpn.pattern.children[0].IsHardReg() &&
            kpn.pattern.children[0].mode == RtlMachineMode::kDi &&
            kpn.pattern.children[0].RegNo() == dh) {
          break;
        }
        if (kpn.pattern.IsSet() && kpn.pattern.SetDest().op == RtlOp::kSubreg &&
            kpn.pattern.SetDest().mode == RtlMachineMode::kSi &&
            !kpn.pattern.SetDest().children.empty() &&
            kpn.pattern.SetDest().children[0].IsHardReg() &&
            kpn.pattern.SetDest().children[0].mode == RtlMachineMode::kDi &&
            kpn.pattern.SetDest().children[0].RegNo() == dh) {
          int nc_reg = -1;
          RtlMachineMode nc_mode = RtlMachineMode::kSi;
          for (const RtlRegNote& n : kpn.reg_notes) {
            if (n.kind == RtlMachineMode::kRegNoConflict && n.datum.IsHardReg() &&
                (n.datum.mode == RtlMachineMode::kSi || n.datum.mode == RtlMachineMode::kQi ||
                 n.datum.mode == RtlMachineMode::kHi)) {
              nc_reg = n.datum.RegNo();
              nc_mode = n.datum.mode;
              break;
            }
          }
          if (nc_reg < 0 || (dh != nc_reg && dh + 1 != nc_reg)) {
            break;
          }
          if (nc_reg >= 0 && (dh == nc_reg || dh + 1 == nc_reg)) {
            const bool is_si_word1_copy = nc_mode == RtlMachineMode::kSi &&
                                          kpn.pattern.SetSrc().IsHardReg() &&
                                          kpn.pattern.SetSrc().mode == RtlMachineMode::kSi &&
                                          kpn.pattern.SetSrc().RegNo() == nc_reg;
            const bool is_subword_word1_zext = nc_mode != RtlMachineMode::kSi &&
                                               kpn.pattern.SetSrc().op == RtlOp::kZeroExtend &&
                                               kpn.pattern.SetSrc().mode == RtlMachineMode::kSi &&
                                               kpn.pattern.SetSrc().children.size() == 1 &&
                                               kpn.pattern.SetSrc().children[0].IsHardReg() &&
                                               kpn.pattern.SetSrc().children[0].mode == nc_mode &&
                                               kpn.pattern.SetSrc().children[0].RegNo() == nc_reg;
            if (kpn.pattern.SetDest().int_val == 1 && (is_si_word1_copy || is_subword_word1_zext) &&
                !word1_idx.has_value()) {
              word1_idx = k;
              src_reg = nc_reg;
              src_mode = nc_mode;
            } else if (kpn.pattern.SetDest().int_val == 0 && !word0_idx.has_value() &&
                       nc_mode == RtlMachineMode::kSi &&
                       kpn.pattern.SetSrc().op == RtlOp::kAshiftrt &&
                       kpn.pattern.SetSrc().children.size() == 2 &&
                       kpn.pattern.SetSrc().children[0].IsHardReg() &&
                       kpn.pattern.SetSrc().children[0].mode == RtlMachineMode::kSi &&
                       kpn.pattern.SetSrc().children[0].RegNo() == nc_reg &&
                       kpn.pattern.SetSrc().children[1].IsConstInt() &&
                       kpn.pattern.SetSrc().children[1].int_val == 31) {
              word0_idx = k;
              src_reg = nc_reg;
              src_mode = nc_mode;
              is_zero_extend = false;
            } else if (kpn.pattern.SetDest().int_val == 0 && !word0_idx.has_value() &&
                       kpn.pattern.SetSrc().IsConstInt() && kpn.pattern.SetSrc().int_val == 0) {
              word0_idx = k;
              src_reg = nc_reg;
              src_mode = nc_mode;
              is_zero_extend = true;
            }
          }
        }
        if (word1_idx.has_value() && word0_idx.has_value()) {
          break;
        }
      }
      if (already_has_retval || !word1_idx.has_value() || !word0_idx.has_value() || src_reg < 0) {
        continue;
      }
      const size_t last_ext = std::max(*word1_idx, *word0_idx);
      for (size_t k = last_ext + 1; k < m; ++k) {
        const RtlPatternAndNotes& kpn = ctx.parsed[b][k];
        if (std::any_of(kpn.reg_notes.begin(), kpn.reg_notes.end(),
                        [](const RtlRegNote& n) { return n.kind == RtlMachineMode::kRegRetval; })) {
          already_has_retval = true;
          break;
        }
        if (kpn.pattern.op != RtlOp::kNote) {
          break;
        }
      }
      if (already_has_retval) {
        continue;
      }
      bool need_entry_copy = false;
      if (b == 0 && src_reg >= 4 && src_reg <= 7) {
        bool read_before = false;
        bool def_before = false;
        for (size_t k = 0; k < c; ++k) {
          if (ctx.sums[b][k].written_regs.TestBit(src_reg)) {
            def_before = true;
            break;
          }
          if (ctx.sums[b][k].read_regs.TestBit(src_reg)) {
            read_before = true;
          }
        }
        need_entry_copy = read_before && !def_before;
      }
      restores.push_back(PendingNoConflictRestore{
          .retval_insert_pos = last_ext + 1,
          .dh = dh,
          .src_reg = src_reg,
          .src_mode = src_mode,
          .need_entry_copy = need_entry_copy,
          .is_zero_extend = is_zero_extend,
      });
    }
    if (restores.empty()) {
      continue;
    }

    const std::optional<size_t> b0_pos =
        (b == 0) ? FindEntryBodyInsertPos(blk, ctx.mips_cfg.gp_64bit, ctx.mips_cfg.float_64bit)
                 : std::nullopt;
    std::vector<std::pair<size_t, std::string>> insertions;
    for (const PendingNoConflictRestore& r : restores) {
      if (r.need_entry_copy && b0_pos.has_value()) {
        insertions.emplace_back(*b0_pos, MakeNoopSelfMoveInsn(r.src_reg, RtlMachineMode::kSi));
      }
      RtlPatternAndNotes retval_mv;
      retval_mv.pattern = RtlExpr::MakeSet(MakeGccHardReg(RtlMachineMode::kDi, r.dh),
                                           MakeGccHardReg(RtlMachineMode::kDi, r.dh));
      retval_mv.reg_notes.push_back(RtlRegNote{
          .kind = RtlMachineMode::kRegRetval,
          .list_op = RtlOp::kInsnList,
          .datum = RtlExpr::MakeNil(),
      });
      RtlExpr ext_expr;
      ext_expr.op = r.is_zero_extend ? RtlOp::kZeroExtend : RtlOp::kSignExtend;
      ext_expr.mode = RtlMachineMode::kDi;
      ext_expr.children.push_back(MakeGccHardReg(r.src_mode, r.src_reg));
      retval_mv.reg_notes.push_back(RtlRegNote{
          .kind = RtlMachineMode::kRegEqual,
          .list_op = RtlOp::kExprList,
          .datum = std::move(ext_expr),
      });
      insertions.emplace_back(r.retval_insert_pos, FormatInsnWithoutCallFusage(retval_mv));
    }
    std::stable_sort(insertions.begin(), insertions.end(),
                     [](const auto& a, const auto& b_i) { return a.first < b_i.first; });
    if (blk.rtl_insns.size() != blk.instructions.size()) {
      blk.SyncRtlInsnsFromInstructions();
    }
    std::vector<std::string> new_insns;
    std::vector<RtlInsn> new_rtl_insns;
    new_insns.reserve(m + insertions.size());
    new_rtl_insns.reserve(m + insertions.size());
    size_t ins_cur = 0;
    for (size_t i = 0; i <= m; ++i) {
      while (ins_cur < insertions.size() && insertions[ins_cur].first == i) {
        RtlInsn rinsn;
        rinsn.canonical_pattern = insertions[ins_cur].second;
        rinsn.is_synthetic_rtl_expansion = true;
        new_insns.push_back(insertions[ins_cur].second);
        new_rtl_insns.push_back(std::move(rinsn));
        any_inserted = true;
        ++ins_cur;
      }
      if (i < m) {
        new_insns.push_back(blk.instructions[i]);
        new_rtl_insns.push_back(blk.rtl_insns[i]);
      }
    }
    blk.instructions = std::move(new_insns);
    blk.rtl_insns = std::move(new_rtl_insns);
  }
  if (any_inserted) {
    RecomputePostReloadLiveAtStart(cfg, profile);
  }
}

}  // namespace

void RestoreDeletedNoopMoves(RtlControlFlowGraph* cfg, const CompilationProfile& profile,
                             DeletionStage stage) {
  if (cfg == nullptr || cfg->rpo_blocks.empty()) {
    return;
  }
  const ParsedCompilerFlags flags = ParseProfileFlags(profile);
  if (flags.opt_level <= 0) {
    return;
  }
  if (stage == DeletionStage::kJump2) {
    const bool runs_sched2 = flags.RunsSched2();
    if (!runs_sched2) {
      RestoreSharedReturnNoopMove(cfg, profile);
      RestoreEarlyReturnNoopMoves(cfg, profile);
    }
    const ParsedCfgContext ctx = BuildParsedCfgContext(*cfg, profile);
    ApplyArgSelfMoveRestorePlan(
        cfg, profile, PlanArgSelfMoveRestores(ctx, /*check_sched2_multi_cycle=*/runs_sched2),
        /*skip_block_end=*/false, /*only_block_end=*/runs_sched2);
    if (!runs_sched2) {
      RestorePreScheduleCallArgNoopMoves(cfg, profile, /*allow_interblock_def_and_read=*/true);
      RestorePreScheduleCallReturnNoopMoves(cfg, profile, /*libcalls_only=*/true);
      RestoreNoConflictSignExtendNoopMoves(cfg, profile);
    }
    return;
  }
  if (!flags.RunsSched2()) {
    return;
  }
  if (stage == DeletionStage::kSched2PostSchedule) {
    RestoreSharedReturnNoopMove(cfg, profile);
    RestoreEarlyReturnNoopMoves(cfg, profile);
    const ParsedCfgContext ctx = BuildParsedCfgContext(*cfg, profile);
    ApplyArgSelfMoveRestorePlan(cfg, profile,
                                PlanArgSelfMoveRestores(ctx, /*check_sched2_multi_cycle=*/true),
                                /*skip_block_end=*/true, /*only_block_end=*/false);
    return;
  }
  // `DeletionStage::kSched2PreSchedule`.
  {
    const ParsedCfgContext ctx = BuildParsedCfgContext(*cfg, profile);
    ApplyArgSelfMoveRestorePlan(cfg, profile,
                                PlanArgSelfMoveRestores(ctx, /*check_sched2_multi_cycle=*/false),
                                /*skip_block_end=*/true, /*only_block_end=*/false);
  }
  RestorePreScheduleCallArgNoopMoves(cfg, profile, /*allow_interblock_def_and_read=*/true,
                                     /*interblock_fpr_only=*/true);
  RestorePreScheduleCallReturnNoopMoves(cfg, profile);
  RestoreNoConflictSignExtendNoopMoves(cfg, profile);
}

std::vector<int> PredictRestoredEntryArgSelfMoveRegs(const RtlControlFlowGraph& cfg,
                                                     const CompilationProfile& profile) {
  std::vector<int> restored;
  if (cfg.rpo_blocks.empty()) {
    return restored;
  }
  const ParsedCompilerFlags flags = ParseProfileFlags(profile);
  if (flags.opt_level <= 0) {
    return restored;
  }
  RtlControlFlowGraph scratch = cfg;
  if (scratch.sideband.basic_block_live_at_start.empty()) {
    RecomputePostReloadLiveAtStart(&scratch, profile);
  }
  const ParsedCfgContext ctx = BuildParsedCfgContext(scratch, profile);
  ApplyArgSelfMoveRestorePlan(&scratch, profile,
                              PlanArgSelfMoveRestores(ctx, /*check_sched2_multi_cycle=*/false),
                              /*skip_block_end=*/false, /*only_block_end=*/false);
  if (scratch.rpo_blocks.size() != cfg.rpo_blocks.size()) {
    return restored;
  }
  const std::optional<size_t> b0_pos = FindEntryBodyInsertPos(
      scratch.rpo_blocks[0], ctx.mips_cfg.gp_64bit, ctx.mips_cfg.float_64bit);
  if (!b0_pos.has_value()) {
    return restored;
  }
  for (size_t i = *b0_pos; i < scratch.rpo_blocks[0].instructions.size(); ++i) {
    auto p = ParsePatternAndNotes(scratch.rpo_blocks[0].instructions[i]);
    if (!p.ok()) {
      break;
    }
    if (p->pattern.op == RtlOp::kNote) {
      continue;
    }
    int hr = -1;
    RtlMachineMode mode = RtlMachineMode::kNone;
    if (!IsLeadingNoopSelfMoveForReg(*p, &hr, &mode)) {
      break;
    }
    restored.push_back(hr);
  }
  return restored;
}

bool RequiresSharedReturnNoopMove(const RtlControlFlowGraph& cfg, const CompilationProfile& profile,
                                  int ret_hr, RtlMachineMode ret_mode) {
  if (cfg.rpo_blocks.size() < 3) {
    return false;
  }
  RtlControlFlowGraph scratch = cfg;
  if (scratch.sideband.basic_block_live_at_start.empty()) {
    RecomputePostReloadLiveAtStart(&scratch, profile);
  }
  const ParsedCfgContext ctx = BuildParsedCfgContext(scratch, profile);
  if (!ctx.valid) {
    return false;
  }
  return CheckSharedReturnWitnessWithGlobalAllocModel(ctx, ret_hr, ret_mode);
}

}  // namespace rom_nom_nom::lifter::post_reload_noop_model
