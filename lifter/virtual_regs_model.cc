#include "lifter/virtual_regs_model.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/container/btree_set.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/types/span.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "lifter/combine_model.h"
#include "lifter/mips_reg_alloc_common.h"
#include "lifter/rtl_cfg_utils.h"
#include "lifter/rtl_match.h"

namespace rom_nom_nom::lifter::virtual_regs_model {
namespace {

using combine_model::CombineTargetConfig;
using combine_model::HostWideInt;
using combine_model::IsArithOperand;
using combine_model::IsConstantAddressP;
using combine_model::IsConstantP;
using combine_model::IsConstZero;
using combine_model::IsGeneralOperand;
using combine_model::IsLegitimateAddress;
using combine_model::IsRegisterOperand;
using combine_model::IsRegOr0Operand;
using combine_model::IsSmallInt;
using combine_model::ModeBitSize;
using combine_model::ModeByteSizeForCombine;
using combine_model::PicAddressNeedsScratch;
using combine_model::UHostWideInt;
using combine_model::ValidateMipsInsnForChange;

inline constexpr int kStackPointerRegnum = 29;
inline constexpr int kFramePointerRegnum = 30;
inline constexpr int kMaxMultOps = 64;

HostWideInt Wrap32(int64_t val) {
  return static_cast<HostWideInt>(static_cast<UHostWideInt>(val));
}

HostWideInt AddWrap32(int64_t a, int64_t b) {
  return static_cast<HostWideInt>(static_cast<UHostWideInt>(a) + static_cast<UHostWideInt>(b));
}

HostWideInt NegateWrap32(int64_t val) {
  return static_cast<HostWideInt>(UHostWideInt{0} - static_cast<UHostWideInt>(val));
}

// Mirrors `expmed.c:184-200` (`negate_rtx` on `CONST_INT`).
RtlExpr NegateConstInt(RtlMachineMode mode, const RtlExpr& x) {
  HostWideInt val = NegateWrap32(x.int_val);
  const int bits = ModeBitSize(mode);
  if (bits > 0 && bits < combine_model::kHostBitsPerWideInt) {
    const UHostWideInt sign_bit = UHostWideInt{1} << (bits - 1);
    const UHostWideInt uval = static_cast<UHostWideInt>(val);
    if ((uval & sign_bit) != 0) {
      val = static_cast<HostWideInt>(uval | (~UHostWideInt{0} << bits));
    } else {
      val = static_cast<HostWideInt>(uval & ((UHostWideInt{1} << bits) - 1U));
    }
  }
  return RtlExpr::MakeConstInt(val);
}

// Mirrors `explow.c:162-195` (`eliminate_constant_term`).
RtlExpr EliminateConstantTerm(const RtlExpr& x, HostWideInt* const_term) {
  if (x.op != RtlOp::kPlus || x.children.size() != 2) {
    return x;
  }
  if (x.children[1].op == RtlOp::kConstInt) {
    *const_term = AddWrap32(*const_term, x.children[1].int_val);
    return EliminateConstantTerm(x.children[0], const_term);
  }
  HostWideInt tem = 0;
  const RtlExpr x0 = EliminateConstantTerm(x.children[0], &tem);
  const RtlExpr x1 = EliminateConstantTerm(x.children[1], &tem);
  if (!StrictRtxEqualP(x0, x.children[0]) || !StrictRtxEqualP(x1, x.children[1])) {
    *const_term = AddWrap32(*const_term, tem);
    return RtlExpr::MakeBinary(RtlOp::kPlus, x.mode, x0, x1);
  }
  return x;
}

// Mirrors `cse.c:680` (`#define COSTS_N_INSNS(N) ((N) * 4 - 2)`).
constexpr int CostsNInsns(int n) {
  return n * 4 - 2;
}

// Mirrors `cse.c:683-745` (`rtx_cost`) + `config/mips/mips.h:2669-2817`
// (`CONST_COSTS`/`RTX_COSTS`).
int RtxCost(const RtlExpr& x, const CombineTargetConfig& cfg) {
  switch (x.op) {
    case RtlOp::kConstInt:
      return 0;
    case RtlOp::kLabelRef:
      return CostsNInsns(2);
    case RtlOp::kSymbolRef:
      // `SYMBOL_REF_FLAG` is stored in `volatil` (`rtl.h:583`).
      return CostsNInsns(x.flags.volatil ? 1 : 2);
    case RtlOp::kConst: {
      if (x.children.empty()) {
        return CostsNInsns(4);
      }
      HostWideInt offset = 0;
      const RtlExpr symref = EliminateConstantTerm(x.children[0], &offset);
      if (symref.op == RtlOp::kLabelRef) {
        return CostsNInsns(2);
      }
      if (symref.op != RtlOp::kSymbolRef) {
        return CostsNInsns(4);
      }
      if (offset < -32768 || offset > 32767) {
        return CostsNInsns(2);
      }
      return CostsNInsns(symref.flags.volatil ? 1 : 2);
    }
    case RtlOp::kConstDouble: {
      const bool has_zero_half = (Wrap32(x.int_val) == 0 || Wrap32(x.int_val_high) == 0);
      return CostsNInsns(has_zero_half ? 2 : 4);
    }
    case RtlOp::kHigh:
      return 2 + (x.children.empty() ? 0 : RtxCost(x.children[0], cfg));
    case RtlOp::kReg:
      return 0;
    case RtlOp::kPlus:
    case RtlOp::kMinus:
      return CostsNInsns((x.mode == RtlMachineMode::kDi && !cfg.target_64bit) ? 4 : 1);
    case RtlOp::kNeg:
      return CostsNInsns((x.mode == RtlMachineMode::kDi && !cfg.target_64bit) ? 4 : 1);
    case RtlOp::kAshift:
      return CostsNInsns((x.mode == RtlMachineMode::kDi && !cfg.target_64bit) ? 4 : 1);
    case RtlOp::kMult:
      if (cfg.is_r4000 || cfg.is_r4650 || cfg.mips_isa >= 3) {
        return CostsNInsns(10);
      }
      return CostsNInsns(cfg.mips_isa == 2 ? 17 : 12);
    default:
      return 2;
  }
}

int FloorLog2U32(UHostWideInt x) {
  int log = -1;
  while (x != 0) {
    x >>= 1U;
    ++log;
  }
  return log;
}

// Verbatim `expmed.c:1866-2125` (`struct algorithm` + `synth_mult`).
enum class MultAlgOp {
  kZero,
  kM,
  kShift,
  kAddTM2,
  kSubTM2,
  kAddT2M,
  kSubT2M,
  kAddFactor,
  kSubFactor,
};

struct MultAlgorithm {
  int cost = 0;
  int ops = 0;
  std::array<MultAlgOp, kMaxMultOps> op{};
  std::array<int, kMaxMultOps> log{};
};

void SynthMult(MultAlgorithm* alg_out, UHostWideInt t, int cost_limit, int add_cost,
               int shift_cost) {
  alg_out->cost = cost_limit;
  if (cost_limit <= 0) {
    return;
  }
  if (t == 1) {
    alg_out->ops = 1;
    alg_out->cost = 0;
    alg_out->op[0] = MultAlgOp::kM;
    return;
  }
  if (t == 0) {
    alg_out->ops = 1;
    alg_out->cost = 0;
    alg_out->op[0] = MultAlgOp::kZero;
    return;
  }

  MultAlgorithm alg_in_buf;
  MultAlgorithm best_buf;
  MultAlgorithm* alg_in = &alg_in_buf;
  MultAlgorithm* best_alg = &best_buf;
  best_alg->cost = cost_limit;

  auto try_branch = [&](UHostWideInt sub_t, int op_cost, MultAlgOp kind, int log_val) {
    SynthMult(alg_in, sub_t, cost_limit - op_cost, add_cost, shift_cost);
    const int total = op_cost + alg_in->cost;
    if (total < cost_limit) {
      std::swap(alg_in, best_alg);
      best_alg->log[best_alg->ops] = log_val;
      best_alg->op[best_alg->ops] = kind;
      cost_limit = total;
    }
  };

  if ((t & 1U) == 0) {
    const int m = FloorLog2U32(t & (UHostWideInt{0} - t));
    try_branch(t >> m, shift_cost, MultAlgOp::kShift, m);
  }
  if ((t & 1U) != 0) {
    UHostWideInt w = 1;
    while ((w & t) != 0) {
      w <<= 1U;
    }
    if (w > 2 && t != 3) {
      try_branch(t + 1U, add_cost, MultAlgOp::kSubTM2, 0);
    } else {
      try_branch(t - 1U, add_cost, MultAlgOp::kAddTM2, 0);
    }
  }
  for (int m = FloorLog2U32(t - 1U); m >= 2; --m) {
    UHostWideInt d = (UHostWideInt{1} << m) + 1U;
    if (t % d == 0 && t > d) {
      try_branch(t / d, add_cost + shift_cost, MultAlgOp::kAddFactor, m);
      break;
    }
    d = (UHostWideInt{1} << m) - 1U;
    if (t % d == 0 && t > d) {
      try_branch(t / d, add_cost + shift_cost, MultAlgOp::kSubFactor, m);
      break;
    }
  }
  // Note: MIPS has no shift-and-add insn (`shiftadd_cost[m] == 32000` for `m >= 1`
  // per `expmed.c:122, 130`), so `expmed.c:2065-2104` never improves `cost_limit`.
  if (cost_limit == alg_out->cost || best_alg->ops >= kMaxMultOps) {
    return;
  }
  alg_out->ops = best_alg->ops + 1;
  alg_out->cost = cost_limit;
  for (int i = 0; i < alg_out->ops; ++i) {
    alg_out->op[i] = best_alg->op[i];
    alg_out->log[i] = best_alg->log[i];
  }
}

struct EmittedInsn {
  RtlExpr pattern;
  std::vector<RtlRegNote> reg_notes;
};

struct ObjectRef {
  enum class Kind { kNone, kMem, kInsn };
  Kind kind = Kind::kNone;
  std::vector<size_t> mem_path;
};

RtlExpr& ResolvePath(RtlExpr& root, absl::Span<const size_t> path) {
  RtlExpr* cur = &root;
  for (size_t idx : path) {
    cur = &cur->children[idx];
  }
  return *cur;
}

const RtlExpr& ResolvePathConst(const RtlExpr& root, absl::Span<const size_t> path) {
  const RtlExpr* cur = &root;
  for (size_t idx : path) {
    cur = &cur->children[idx];
  }
  return *cur;
}

// Tracks trailing-`CLOBBER` stripping mutations on `*root` performed by
// `ValidateMipsInsnForChange` (`recog.c:251-279`).
struct ParallelStripState {
  // True when a `PARALLEL` root collapsed down to its element 0 (`recog.c:257-258`).
  bool collapsed_to_elem0 = false;
  // True when `!collapsed_to_elem0` and a `>= 3`-element `PARALLEL` root shrank
  // by stripping trailing `CLOBBER`s down to `new_parallel_size >= 2` elements.
  bool shrank_parallel = false;
  size_t new_parallel_size = 0;

  bool AnyMutation() const { return collapsed_to_elem0 || shrank_parallel; }

  void Merge(const ParallelStripState& next) {
    if (next.collapsed_to_elem0) {
      collapsed_to_elem0 = true;
      shrank_parallel = false;
      new_parallel_size = 0;
    } else if (next.shrank_parallel && !collapsed_to_elem0) {
      if (!shrank_parallel) {
        shrank_parallel = true;
        new_parallel_size = next.new_parallel_size;
      } else {
        new_parallel_size = std::min(new_parallel_size, next.new_parallel_size);
      }
    }
  }
};

// Adjusts `*path` in-place after `ValidateMipsInsnForChange` stripped trailing
// `CLOBBER`(s) on `*root`. Returns `true` if `*path` remains valid, or `false`
// if `*path` lived inside a stripped trailing `CLOBBER` (either by 2-element
// `PARALLEL` collapse or `>= 3`-element `PARALLEL` shrink).
bool ApplyParallelStripToPath(std::vector<size_t>* path, const ParallelStripState& strip) {
  if (!strip.AnyMutation() || path->empty()) {
    return true;
  }
  if (strip.collapsed_to_elem0) {
    if ((*path)[0] != 0) {
      return false;
    }
    path->erase(path->begin());
    return true;
  }
  return (*path)[0] < strip.new_parallel_size;
}

struct MultiOutputAsmParallelInfo {
  size_t n_sets = 0;
  std::vector<size_t> in_starts;
  size_t in_count = 0;
};

// Detects multi-output `PARALLEL` `ASM_OPERANDS` patterns (`recog.c:1150-1185`),
// where GCC 2.7.2 shares a single `ASM_OPERANDS_INPUT_VEC` pointer across all
// `n_sets >= 2` leading `SET(_, ASM_OPERANDS)` arms (verified by full 3-way
// template + `argp`-aware input + constraint equivalence).
std::optional<MultiOutputAsmParallelInfo> GetMultiOutputAsmParallelInfo(const RtlExpr& root) {
  if (root.op != RtlOp::kParallel || root.children.size() < 2 || !root.children[0].IsSet() ||
      root.children[0].SetSrc().op != RtlOp::kAsmOperands) {
    return std::nullopt;
  }
  size_t i = root.children.size();
  for (; i > 0; --i) {
    if (root.children[i - 1].IsSet()) {
      break;
    }
    if (root.children[i - 1].op != RtlOp::kClobber) {
      return std::nullopt;
    }
  }
  const size_t n_sets = i;
  if (n_sets < 2) {
    return std::nullopt;
  }
  const RtlExpr& first_asm = root.children[0].SetSrc();
  const std::optional<combine_model::AsmOperandsParts> first_parts =
      combine_model::ExtractAsmOperandsParts(first_asm);
  if (!first_parts.has_value()) {
    return std::nullopt;
  }
  MultiOutputAsmParallelInfo info;
  info.n_sets = n_sets;
  info.in_count = first_parts->input_count;
  info.in_starts.reserve(n_sets);
  info.in_starts.push_back(first_parts->input_start);
  for (size_t k = 1; k < n_sets; ++k) {
    const RtlExpr& elt = root.children[k];
    if (!elt.IsSet() || elt.SetSrc().op != RtlOp::kAsmOperands ||
        !combine_model::SameSharedAsmOperands(elt.SetSrc(), first_asm)) {
      return std::nullopt;
    }
    const std::optional<combine_model::AsmOperandsParts> parts =
        combine_model::ExtractAsmOperandsParts(elt.SetSrc());
    if (!parts.has_value()) {
      return std::nullopt;
    }
    info.in_starts.push_back(parts->input_start);
  }
  return info;
}

// Expands `loc_path` to all sibling input-vector mirror paths when it targets
// inside a multi-output `PARALLEL` `ASM_OPERANDS` shared input vector.
std::vector<std::vector<size_t>> ExpandSharedAsmInputPaths(const RtlExpr& root,
                                                           absl::Span<const size_t> loc_path) {
  std::vector<std::vector<size_t>> paths;
  paths.emplace_back(loc_path.begin(), loc_path.end());
  if (loc_path.size() < 3 || loc_path[1] != 1) {
    return paths;
  }
  const std::optional<MultiOutputAsmParallelInfo> info = GetMultiOutputAsmParallelInfo(root);
  if (!info.has_value() || loc_path[0] >= info->n_sets) {
    return paths;
  }
  const size_t in_start = info->in_starts[loc_path[0]];
  const size_t c_idx = loc_path[2];
  if (c_idx < in_start || c_idx >= in_start + info->in_count) {
    return paths;
  }
  const size_t rel_in = c_idx - in_start;
  paths.clear();
  paths.reserve(info->n_sets);
  for (size_t k = 0; k < info->n_sets; ++k) {
    std::vector<size_t> p(loc_path.begin(), loc_path.end());
    p[0] = k;
    p[2] = info->in_starts[k] + rel_in;
    paths.push_back(std::move(p));
  }
  return paths;
}

void AssignSharedPath(RtlExpr* root, absl::Span<const size_t> loc_path, const RtlExpr& val) {
  const std::vector<std::vector<size_t>> paths = ExpandSharedAsmInputPaths(*root, loc_path);
  for (const std::vector<size_t>& p : paths) {
    ResolvePath(*root, p) = val;
  }
}

bool IsVirtualReg(const RtlExpr& expr, int* out_regno = nullptr) {
  if (expr.op == RtlOp::kReg && !expr.IsArgPointerReg() &&
      expr.RegNo() >= kVirtualIncomingArgsRegnum && expr.RegNo() <= kVirtualOutgoingArgsRegnum) {
    if (out_regno != nullptr) {
      *out_regno = expr.RegNo();
    }
    return true;
  }
  return false;
}

bool IsPlainFramePointer(const RtlExpr& expr, RtlMachineMode pmode) {
  return expr.IsHardReg() && expr.RegNo() == kFramePointerRegnum && expr.mode == pmode &&
         !expr.flags.Any();
}

bool IsPlainArgPointer(const RtlExpr& expr, RtlMachineMode pmode) {
  return expr.IsArgPointerReg() && expr.mode == pmode && !expr.flags.Any();
}

bool IsGenericBinaryForInstantiate(const RtlExpr& expr) {
  switch (expr.op) {
    case RtlOp::kPlus:
    case RtlOp::kExprList:
    case RtlOp::kCall:
    case RtlOp::kMinus:
    case RtlOp::kMult:
    case RtlOp::kDiv:
    case RtlOp::kUdiv:
    case RtlOp::kMod:
    case RtlOp::kUmod:
    case RtlOp::kAnd:
    case RtlOp::kIor:
    case RtlOp::kXor:
    case RtlOp::kRotatert:
    case RtlOp::kRotate:
    case RtlOp::kAshiftrt:
    case RtlOp::kLshiftrt:
    case RtlOp::kAshift:
    case RtlOp::kNe:
    case RtlOp::kEq:
    case RtlOp::kGe:
    case RtlOp::kGt:
    case RtlOp::kGeu:
    case RtlOp::kGtu:
    case RtlOp::kLe:
    case RtlOp::kLt:
    case RtlOp::kLeu:
    case RtlOp::kLtu:
      return true;
    case RtlOp::kUnknown:
      return expr.raw_op == "compare";
    default:
      return false;
  }
}

bool IsGenericUnaryForInstantiate(const RtlExpr& expr) {
  switch (expr.op) {
    case RtlOp::kUse:
    case RtlOp::kClobber:
    case RtlOp::kSubreg:
    case RtlOp::kStrictLowPart:
    case RtlOp::kNeg:
    case RtlOp::kNot:
    case RtlOp::kSignExtend:
    case RtlOp::kZeroExtend:
    case RtlOp::kTruncate:
    case RtlOp::kFloatExtend:
    case RtlOp::kFloatTruncate:
    case RtlOp::kFloat:
    case RtlOp::kFix:
    case RtlOp::kUnsignedFix:
    case RtlOp::kUnsignedFloat:
    case RtlOp::kAbs:
    case RtlOp::kSqrt:
    case RtlOp::kFfs:
      return true;
    case RtlOp::kUnknown:
      return expr.raw_op == "pre_dec" || expr.raw_op == "pre_inc" || expr.raw_op == "post_dec" ||
             expr.raw_op == "post_inc";
    default:
      return false;
  }
}

bool IsLeafForInstantiate(const RtlExpr& expr) {
  switch (expr.op) {
    case RtlOp::kConstInt:
    case RtlOp::kConstDouble:
    case RtlOp::kConst:
    case RtlOp::kSymbolRef:
    case RtlOp::kCodeLabel:
    case RtlOp::kPc:
    case RtlOp::kCc0:
    case RtlOp::kAsmInput:
    case RtlOp::kAddrVec:
    case RtlOp::kAddrDiffVec:
    case RtlOp::kReturn:
    case RtlOp::kNil:
    case RtlOp::kConstString:
    case RtlOp::kLabelRef:
    case RtlOp::kScratch:
    case RtlOp::kNote:
      return true;
    default:
      return false;
  }
}

void PrependRegEqualNote(std::vector<RtlRegNote>* notes, RtlExpr datum) {
  notes->insert(notes->begin(), RtlRegNote{
                                    .kind = RtlMachineMode::kRegEqual,
                                    .list_op = RtlOp::kExprList,
                                    .datum = std::move(datum),
                                });
}

void SetOrPrependRegEqualNote(std::vector<RtlRegNote>* notes, RtlExpr datum) {
  for (RtlRegNote& note : *notes) {
    if (note.list_op == RtlOp::kExprList && note.kind == RtlMachineMode::kRegEqual) {
      note.datum = std::move(datum);
      return;
    }
  }
  PrependRegEqualNote(notes, std::move(datum));
}

// Mirrors `recog.c:332-506` (`validate_replace_rtx_1`).
void ReplaceRtxInTree(RtlExpr* expr, const RtlExpr& from, const RtlExpr& to, int* num_changes,
                      const CombineTargetConfig& cfg) {
  if (StrictRtxEqualP(*expr, from) && expr->mode == from.mode) {
    if (!StrictRtxEqualP(*expr, to)) {
      *expr = to;
      ++(*num_changes);
    }
    return;
  }
  const bool is_comm_or_cmp =
      (expr->IsCommutative() || expr->IsComparison()) && expr->children.size() == 2;
  if (is_comm_or_cmp) {
    const int prev_changes = *num_changes;
    ReplaceRtxInTree(&expr->children[0], from, to, num_changes, cfg);
    ReplaceRtxInTree(&expr->children[1], from, to, num_changes, cfg);
    if (prev_changes != *num_changes && IsConstantP(expr->children[0])) {
      if (expr->IsComparison()) {
        expr->op = combine_model::SwapCondition(expr->op);
      }
      std::swap(expr->children[0], expr->children[1]);
      ++(*num_changes);
    }
  }
  switch (expr->op) {
    case RtlOp::kPlus:
      if (expr->children.size() == 2 && expr->children[1].op == RtlOp::kConstInt &&
          StrictRtxEqualP(expr->children[1], to)) {
        *expr = PlusConstant(expr->children[0], expr->children[1].int_val);
        ++(*num_changes);
      }
      return;

    case RtlOp::kZeroExtend:
    case RtlOp::kSignExtend:
      if ((to.mode == RtlMachineMode::kVoid || to.mode == RtlMachineMode::kNone) &&
          expr->children.size() == 1 && StrictRtxEqualP(expr->children[0], from) &&
          expr->children[0].mode == from.mode) {
        std::optional<RtlExpr> simp =
            combine_model::SimplifyUnaryOperation(expr->op, expr->mode, to, from.mode);
        if (simp.has_value()) {
          *expr = std::move(*simp);
        } else {
          RtlExpr clob = RtlExpr::MakeClobber(RtlExpr::MakeConstInt(0));
          clob.mode = expr->mode;
          *expr = std::move(clob);
        }
        ++(*num_changes);
        return;
      }
      break;

    case RtlOp::kSubreg:
      if (expr->children.size() == 1 && StrictRtxEqualP(expr->children[0], from) &&
          from.op == RtlOp::kReg && to.op == RtlOp::kMem && !to.children.empty() &&
          !to.flags.volatil &&
          ModeByteSizeForCombine(expr->mode) <= ModeByteSizeForCombine(to.mode)) {
        HostWideInt offset =
            static_cast<HostWideInt>(static_cast<UHostWideInt>(expr->int_val) *
                                     static_cast<UHostWideInt>(cfg.UnitsPerWord()));
        if (cfg.target_big_endian) {
          offset = AddWrap32(
              offset, std::min(cfg.UnitsPerWord(), ModeByteSizeForCombine(expr->children[0].mode)) -
                          std::min(cfg.UnitsPerWord(), ModeByteSizeForCombine(expr->mode)));
        }
        *expr = RtlExpr::MakeMem(expr->mode, PlusConstant(to.children[0], offset), to.flags);
        ++(*num_changes);
        return;
      }
      break;

    default:
      break;
  }
  if (is_comm_or_cmp) {
    return;
  }
  for (size_t i = expr->children.size(); i > 0; --i) {
    ReplaceRtxInTree(&expr->children[i - 1], from, to, num_changes, cfg);
  }
}

// Stateful deterministic simulator of `function.c:instantiate_virtual_regs`.
class VirtualRegsSimulator {
 public:
  VirtualRegsSimulator(CombineTargetConfig cfg, VirtualRegsOffsets offsets, int next_regno,
                       std::string function_name)
      : cfg_(std::move(cfg)),
        offsets_(offsets),
        next_regno_(next_regno),
        function_name_(std::move(function_name)) {
    // `function.c:2468` calls `init_recog()` which sets `volatile_ok = 1`.
    cfg_.volatile_ok = true;
  }

  int NextRegno() const { return next_regno_; }
  bool Ok() const { return ok_; }
  const std::string& ErrorDetail() const { return error_detail_; }
  const std::vector<EmittedInsn>& FunctionStartInsns() const { return function_start_insns_; }

  void InstantiatePattern(RtlExpr* pat, std::vector<EmittedInsn>* before_insns) {
    ObjectRef obj;
    obj.kind = ObjectRef::Kind::kInsn;
    std::vector<size_t> root_path;
    ParallelStripState strip;
    Instantiate1(pat, &root_path, obj, /*extra_insns=*/true, before_insns, &strip);
  }

  void InstantiateRegNotes(std::vector<RtlRegNote>* reg_notes) {
    ObjectRef obj;
    obj.kind = ObjectRef::Kind::kNone;
    std::vector<EmittedInsn> unused_seq;
    for (RtlRegNote& note : *reg_notes) {
      if (note.list_op != RtlOp::kExprList) {
        continue;
      }
      std::vector<size_t> root_path;
      ParallelStripState strip;
      Instantiate1(&note.datum, &root_path, obj, /*extra_insns=*/false, &unused_seq, &strip);
    }
  }

 private:
  RtlExpr GenRegRtx(RtlMachineMode mode) {
    if (next_regno_ >= std::numeric_limits<int>::max()) {
      ok_ = false;
      error_detail_ = "instantiate_virtual_regs: pseudo-register number overflow";
      return RtlExpr::MakeReg(mode, std::numeric_limits<int>::max());
    }
    return RtlExpr::MakeReg(mode, next_regno_++);
  }

  std::pair<RtlExpr, int> VirtualMapping(int vreg) const {
    switch (vreg) {
      case kVirtualIncomingArgsRegnum:
        return {RtlExpr::MakeArgPointerReg(offsets_.pmode), offsets_.in_arg_offset};
      case kVirtualStackVarsRegnum:
        return {MakeGccHardReg(offsets_.pmode, kFramePointerRegnum), offsets_.var_offset};
      case kVirtualStackDynamicRegnum:
        return {MakeGccHardReg(offsets_.pmode, kStackPointerRegnum), offsets_.dynamic_offset};
      case kVirtualOutgoingArgsRegnum:
      default:
        return {MakeGccHardReg(offsets_.pmode, kStackPointerRegnum), offsets_.out_arg_offset};
    }
  }

  bool ValidateChange(RtlExpr* root, const ObjectRef& obj, absl::Span<const size_t> loc_path,
                      const RtlExpr& new_val, ParallelStripState* strip_out) {
    *strip_out = {};
    const std::vector<std::vector<size_t>> paths = ExpandSharedAsmInputPaths(*root, loc_path);
    bool all_equal = true;
    for (const std::vector<size_t>& p : paths) {
      if (!StrictRtxEqualP(ResolvePathConst(*root, p), new_val)) {
        all_equal = false;
        break;
      }
    }
    if (all_equal) {
      return true;
    }
    if (obj.kind == ObjectRef::Kind::kNone) {
      for (const std::vector<size_t>& p : paths) {
        ResolvePath(*root, p) = new_val;
      }
      return true;
    }
    std::vector<RtlExpr> old_vals;
    old_vals.reserve(paths.size());
    for (const std::vector<size_t>& p : paths) {
      RtlExpr& slot = ResolvePath(*root, p);
      old_vals.push_back(std::move(slot));
      slot = new_val;
    }
    if (obj.kind == ObjectRef::Kind::kMem) {
      const RtlExpr& mem = ResolvePathConst(*root, obj.mem_path);
      if (mem.op == RtlOp::kMem && !mem.children.empty() &&
          IsLegitimateAddress(mem.mode, mem.children[0], cfg_)) {
        return true;
      }
      for (size_t i = 0; i < paths.size(); ++i) {
        ResolvePath(*root, paths[i]) = std::move(old_vals[i]);
      }
      return false;
    }
    const bool was_parallel = (root->op == RtlOp::kParallel);
    const size_t prev_size = root->children.size();
    if (ValidateMipsInsnForChange(root, cfg_)) {
      if (was_parallel) {
        if (root->op != RtlOp::kParallel) {
          strip_out->collapsed_to_elem0 = true;
        } else if (root->children.size() < prev_size) {
          strip_out->shrank_parallel = true;
          strip_out->new_parallel_size = root->children.size();
        }
      }
      return true;
    }
    for (size_t i = 0; i < paths.size(); ++i) {
      ResolvePath(*root, paths[i]) = std::move(old_vals[i]);
    }
    return false;
  }

  // Mirrors `recog.c:512-517` (`validate_replace_rtx`).
  bool ValidateReplaceRtx(RtlExpr* root, const ObjectRef& obj, const RtlExpr& from,
                          const RtlExpr& to, ParallelStripState* strip_out) {
    *strip_out = {};
    RtlExpr cand = *root;
    int num_changes = 0;
    ReplaceRtxInTree(&cand, from, to, &num_changes, cfg_);
    if (num_changes == 0) {
      return true;
    }
    if (obj.kind == ObjectRef::Kind::kNone) {
      *root = std::move(cand);
      return true;
    }
    if (obj.kind == ObjectRef::Kind::kMem) {
      const RtlExpr& mem = ResolvePathConst(cand, obj.mem_path);
      if (mem.op == RtlOp::kMem && !mem.children.empty() &&
          IsLegitimateAddress(mem.mode, mem.children[0], cfg_)) {
        *root = std::move(cand);
        return true;
      }
      return false;
    }
    const bool was_parallel = (root->op == RtlOp::kParallel);
    const size_t prev_size = root->children.size();
    if (ValidateMipsInsnForChange(&cand, cfg_)) {
      if (was_parallel) {
        if (cand.op != RtlOp::kParallel) {
          strip_out->collapsed_to_elem0 = true;
        } else if (cand.children.size() < prev_size) {
          strip_out->shrank_parallel = true;
          strip_out->new_parallel_size = cand.children.size();
        }
      }
      *root = std::move(cand);
      return true;
    }
    return false;
  }

  // Mirrors `config/mips/mips.c:867-897` (`embedded_pic_offset`).
  RtlExpr EmbeddedPicOffset(const RtlExpr& x) {
    const std::string sym_name = function_name_.empty() ? "harness_func" : function_name_;
    const RtlExpr fn_sym = RtlExpr::MakeSymbolRef(offsets_.pmode, sym_name);
    if (!embedded_pic_fnaddr_.has_value()) {
      embedded_pic_fnaddr_ = GenRegRtx(offsets_.pmode);
      RtlExpr unspec;
      unspec.op = RtlOp::kUnspec;
      unspec.mode = RtlMachineMode::kVoid;
      unspec.bracketed_children = true;
      unspec.int_val = 1;
      unspec.children.push_back(fn_sym);
      std::vector<RtlExpr> par;
      par.push_back(RtlExpr::MakeSet(*embedded_pic_fnaddr_, std::move(unspec)));
      par.push_back(RtlExpr::MakeClobber(MakeGccHardReg(RtlMachineMode::kSi, 31)));
      function_start_insns_.push_back(
          EmittedInsn{.pattern = RtlExpr::MakeParallel(std::move(par))});
    }
    return RtlExpr::MakeUnary(RtlOp::kConst, offsets_.pmode,
                              RtlExpr::MakeBinary(RtlOp::kMinus, offsets_.pmode, x, fn_sym));
  }

  // Mirrors `optabs.c:3264` (`gen_move_insn`) + `expr.c:1870-1921` (`emit_move_insn`)
  // + `config/mips/mips.md:2988-3035, 3227-3273` (`movdi` / `movsi`).
  void EmitMoveInsn(const RtlExpr& dst, const RtlExpr& src, std::vector<EmittedInsn>* seq) {
    const RtlMachineMode mode =
        (dst.mode != RtlMachineMode::kVoid && dst.mode != RtlMachineMode::kNone) ? dst.mode
                                                                                 : src.mode;
    if (mode == RtlMachineMode::kSi || mode == RtlMachineMode::kDi) {
      // Embedded PIC text symbol / label move (`mips.md:2997-3009, 3236-3248`).
      if (cfg_.target_embedded_pic &&
          (src.op == RtlOp::kLabelRef || (src.op == RtlOp::kSymbolRef && !src.flags.volatil))) {
        const RtlExpr off = EmbeddedPicOffset(src);
        const RtlExpr off_reg = ForceReg(mode, off, seq);
        const RtlExpr sum =
            RtlExpr::MakeBinary(RtlOp::kPlus, offsets_.pmode, *embedded_pic_fnaddr_, off_reg);
        const RtlExpr addr_reg = ForceReg(mode, sum, seq);
        EmitMoveInsn(dst, addr_reg, seq);
        return;
      }
      // PIC constant address needing scratch (`mips.md:3013-3023, 3252-3262`).
      if (cfg_.flag_pic && PicAddressNeedsScratch(src)) {
        const RtlExpr sym_reg = ForceReg(mode, src.children[0].children[0], seq);
        RtlExpr off = src.children[0].children[1];
        if (off.op != RtlOp::kConstInt || !IsSmallInt(off.int_val)) {
          off = ForceReg(mode, off, seq);
        }
        EmitMoveInsn(dst, RtlExpr::MakeBinary(RtlOp::kPlus, mode, sym_reg, off), seq);
        return;
      }
      if (!IsRegisterOperand(dst, mode, cfg_) && !IsRegisterOperand(src, mode, cfg_) &&
          !IsConstZero(src, mode)) {
        const RtlExpr tmp = ForceReg(mode, src, seq);
        EmitMoveInsn(dst, tmp, seq);
        return;
      }
    }
    seq->push_back(EmittedInsn{.pattern = RtlExpr::MakeSet(dst, src)});
  }

  // Mirrors `explow.c:632-658` (`force_reg`).
  RtlExpr ForceReg(RtlMachineMode mode, const RtlExpr& x, std::vector<EmittedInsn>* seq) {
    if (x.op == RtlOp::kReg) {
      return x;
    }
    const RtlExpr temp = GenRegRtx(mode);
    EmitMoveInsn(temp, x, seq);
    if (IsConstantP(x) && !seq->empty()) {
      const RtlExpr* set = SingleSetOfPattern(seq->back().pattern);
      if (set != nullptr && StrictRtxEqualP(set->SetDest(), temp)) {
        SetOrPrependRegEqualNote(&seq->back().reg_notes, x);
      }
    }
    return temp;
  }

  // Mirrors `explow.c:605-621` (`copy_to_mode_reg`).
  RtlExpr CopyToModeReg(RtlMachineMode mode, RtlExpr x, std::vector<EmittedInsn>* seq) {
    const RtlExpr temp = GenRegRtx(mode);
    if (!IsGeneralOperand(x, RtlMachineMode::kVoid, cfg_)) {
      x = ForceOperand(x, &temp, seq);
    }
    if (!StrictRtxEqualP(x, temp)) {
      EmitMoveInsn(temp, x, seq);
    }
    return temp;
  }

  // Mirrors `explow.c:664-673` (`force_not_mem`).
  RtlExpr ForceNotMem(const RtlExpr& x, std::vector<EmittedInsn>* seq) {
    if (x.op != RtlOp::kMem || x.mode == RtlMachineMode::kBlk) {
      return x;
    }
    const RtlExpr temp = GenRegRtx(x.mode);
    EmitMoveInsn(temp, x, seq);
    return temp;
  }

  // Mirrors `optabs.c:249-290` (`add_equal_note`).
  bool AddEqualNote(std::vector<EmittedInsn>* pat_seq, const RtlExpr& target, RtlOp code,
                    const RtlExpr& op0, const RtlExpr& op1) const {
    if (pat_seq->size() < 2) {
      return true;
    }
    const RtlExpr* set = SingleSetOfPattern(pat_seq->back().pattern);
    if (set == nullptr || target.op == RtlOp::kZeroExtract) {
      return true;
    }
    const RtlExpr& dest = set->SetDest();
    const bool dest_matches =
        StrictRtxEqualP(dest, target) ||
        (dest.op == RtlOp::kStrictLowPart && !dest.children.empty() &&
         dest.children[0].op == RtlOp::kSubreg && !dest.children[0].children.empty() &&
         StrictRtxEqualP(dest.children[0].children[0], target));
    if (!dest_matches) {
      return true;
    }
    if (combine_model::RegOverlapMentionedP(target, op0, cfg_) ||
        combine_model::RegOverlapMentionedP(target, op1, cfg_)) {
      for (size_t i = pat_seq->size() - 1; i > 0; --i) {
        if (combine_model::RegSetP(target, (*pat_seq)[i - 1].pattern, cfg_)) {
          return false;
        }
      }
    }
    PrependRegEqualNote(&pat_seq->back().reg_notes,
                        RtlExpr::MakeBinary(code, target.mode, op0, op1));
    return true;
  }

  // Mirrors `optabs.c:1812-1900` (`expand_unop` for `neg_optab` on `SI`/`DI`).
  RtlExpr ExpandNeg(RtlMachineMode mode, RtlExpr op0, const RtlExpr* target,
                    std::vector<EmittedInsn>* seq) {
    if (cfg_.flag_force_mem) {
      op0 = ForceNotMem(op0, seq);
    }
    RtlExpr temp = (target != nullptr) ? *target : GenRegRtx(mode);
    if (!IsRegisterOperand(op0, mode, cfg_)) {
      op0 = CopyToModeReg(mode, std::move(op0), seq);
    }
    if (!IsRegisterOperand(temp, mode, cfg_)) {
      temp = GenRegRtx(mode);
    }
    const RtlExpr neg_expr = RtlExpr::MakeUnary(RtlOp::kNeg, mode, op0);
    if (mode == RtlMachineMode::kDi && !cfg_.target_64bit) {
      const RtlExpr scratch = GenRegRtx(RtlMachineMode::kSi);
      seq->push_back(EmittedInsn{
          .pattern = RtlExpr::MakeParallel(
              {RtlExpr::MakeSet(temp, neg_expr), RtlExpr::MakeClobber(scratch)}),
      });
    } else {
      seq->push_back(EmittedInsn{.pattern = RtlExpr::MakeSet(temp, neg_expr)});
    }
    return temp;
  }

  // Mirrors `optabs.c:341-497` (`expand_binop`) + `mips.md` `add`/`sub`/`ashl`/`mul`.
  RtlExpr ExpandBinop(RtlMachineMode mode, RtlOp op, RtlExpr op0, RtlExpr op1,
                      const RtlExpr* target, std::vector<EmittedInsn>* seq) {
    if (cfg_.flag_force_mem) {
      op0 = ForceNotMem(op0, seq);
      op1 = ForceNotMem(op1, seq);
    }
    if (op == RtlOp::kMinus && op1.op == RtlOp::kConstInt) {
      op1 = NegateConstInt(mode, op1);
      op = RtlOp::kPlus;
    }
    const bool shift_op =
        (op == RtlOp::kAshift || op == RtlOp::kAshiftrt || op == RtlOp::kLshiftrt ||
         op == RtlOp::kRotate || op == RtlOp::kRotatert);
    // `optabs.c:388-394`: `preserve_subexpressions_p()` (`stmt.c:2435-2443`:
    // during `instantiate_virtual_regs`, `loop_stack == 0`, so equals
    // `flag_expensive_optimizations`).
    if (IsConstantP(op0) && cfg_.flag_expensive_optimizations && RtxCost(op0, cfg_) > 2) {
      op0 = ForceReg(mode, op0, seq);
    }
    if (IsConstantP(op1) && cfg_.flag_expensive_optimizations && !shift_op &&
        RtxCost(op1, cfg_) > 2) {
      op1 = ForceReg(mode, op1, seq);
    }

    const size_t last_seq_size = seq->size();
    const bool commutative = (op == RtlOp::kPlus || op == RtlOp::kMult);
    if (commutative) {
      const bool swap_for_target = (target == nullptr || target->op == RtlOp::kReg)
                                       ? ((op1.op == RtlOp::kReg && op0.op != RtlOp::kReg) ||
                                          (target != nullptr && StrictRtxEqualP(*target, op1)))
                                       : StrictRtxEqualP(op1, *target);
      if (swap_for_target || op0.op == RtlOp::kConstInt) {
        std::swap(op0, op1);
      }
    }

    RtlExpr xop0 = op0;
    RtlExpr xop1 = op1;
    // `optabs.c:435-438`: allocate `temp` BEFORE `copy_to_mode_reg`.
    RtlExpr temp = (target != nullptr) ? *target : GenRegRtx(mode);

    const RtlMachineMode mode0 = mode;
    const RtlMachineMode mode1 = (op == RtlOp::kAshift) ? RtlMachineMode::kSi : mode;
    const bool op0_allows_zero =
        (op == RtlOp::kPlus || op == RtlOp::kMinus) && mode == RtlMachineMode::kSi;
    const bool op1_allows_arith = (op == RtlOp::kPlus) ||
                                  (op == RtlOp::kMinus && mode == RtlMachineMode::kSi) ||
                                  (op == RtlOp::kAshift);

    if (!(op0_allows_zero ? IsRegOr0Operand(xop0, mode0, cfg_)
                          : IsRegisterOperand(xop0, mode0, cfg_))) {
      xop0 = CopyToModeReg(mode0, std::move(xop0), seq);
    }
    if (!(op1_allows_arith ? IsArithOperand(xop1, mode1, cfg_)
                           : IsRegisterOperand(xop1, mode1, cfg_))) {
      xop1 = CopyToModeReg(mode1, std::move(xop1), seq);
    }
    if (!IsRegisterOperand(temp, mode, cfg_)) {
      temp = GenRegRtx(mode);
    }

    // `GEN_FCN(icode)(temp, xop0, xop1)` (`mips.md:365-405, 602-639, 830-910, 3686-3719`).
    std::vector<EmittedInsn> pat_seq;
    RtlExpr emit_op1 = xop1;
    if ((op == RtlOp::kPlus || (op == RtlOp::kMinus && mode == RtlMachineMode::kSi)) &&
        emit_op1.op == RtlOp::kConstInt && emit_op1.int_val == -32768) {
      emit_op1 = ForceReg(mode, emit_op1, &pat_seq);
    }
    const RtlExpr rhs = RtlExpr::MakeBinary(op, mode, xop0, emit_op1);
    if (op == RtlOp::kMult) {
      std::vector<RtlExpr> par;
      par.push_back(RtlExpr::MakeSet(temp, rhs));
      const int num_scratches =
          (cfg_.is_r4000 || (mode == RtlMachineMode::kSi && cfg_.target_mad)) ? 3 : 2;
      for (int s = 0; s < num_scratches; ++s) {
        par.push_back(RtlExpr::MakeClobber(RtlExpr::MakeScratch(mode)));
      }
      pat_seq.push_back(EmittedInsn{.pattern = RtlExpr::MakeParallel(std::move(par))});
    } else if (mode == RtlMachineMode::kDi && !cfg_.target_64bit) {
      const RtlExpr scratch = GenRegRtx(RtlMachineMode::kSi);
      pat_seq.push_back(EmittedInsn{
          .pattern =
              RtlExpr::MakeParallel({RtlExpr::MakeSet(temp, rhs), RtlExpr::MakeClobber(scratch)}),
      });
    } else {
      pat_seq.push_back(EmittedInsn{.pattern = RtlExpr::MakeSet(temp, rhs)});
    }

    // `optabs.c:487-493`: when `GEN_FCN` returns a 2+ insn `SEQUENCE`, attach
    // `REG_EQUAL` using pre-`GEN_FCN` `xop0`/`xop1` (or retry without `target`).
    if (pat_seq.size() >= 2 && !AddEqualNote(&pat_seq, temp, op, xop0, xop1)) {
      seq->resize(last_seq_size);
      return ExpandBinop(mode, op, std::move(op0), std::move(op1), nullptr, seq);
    }
    for (EmittedInsn& insn : pat_seq) {
      seq->push_back(std::move(insn));
    }
    return temp;
  }

  // Mirrors `expmed.c:1721-1860` (`expand_shift` for `LSHIFT_EXPR` by constant).
  RtlExpr ExpandLshiftConst(RtlMachineMode mode, const RtlExpr& shifted, int log,
                            const RtlExpr* target, std::vector<EmittedInsn>* seq) {
    const int bits = ModeBitSize(mode);
    const int count = (bits > 0) ? (log % bits) : log;
    if (count == 0) {
      return shifted;
    }
    return ExpandBinop(mode, RtlOp::kAshift, shifted, RtlExpr::MakeConstInt(count), target, seq);
  }

  // Mirrors `expmed.c:2136-2339` (`expand_mult`).
  RtlExpr ExpandMult(RtlMachineMode mode, RtlExpr op0, RtlExpr op1, const RtlExpr* target,
                     std::vector<EmittedInsn>* seq) {
    const RtlExpr* const_op1 = nullptr;
    const int mode_bits = ModeBitSize(mode);
    if (op1.op == RtlOp::kConstInt &&
        (combine_model::kHostBitsPerWideInt >= mode_bits || op1.int_val >= 0)) {
      const_op1 = &op1;
    }
    if (const_op1 != nullptr) {
      // Mirrors `expmed.c:97, 126, 139`: `init_expmed` computes `add_cost`,
      // `shift_cost`, and `negate_cost` in `word_mode` (`COSTS_N_INSNS(1)` on MIPS).
      const int add_cost = CostsNInsns(1);
      const int shift_cost = CostsNInsns(1);
      const int negate_cost = CostsNInsns(1);
      const int raw_mult_cost = RtxCost(RtlExpr::MakeBinary(RtlOp::kMult, mode, op0, op1), cfg_);
      const int mult_cost = std::min(12 * add_cost, raw_mult_cost);
      const HostWideInt val = Wrap32(const_op1->int_val);
      const UHostWideInt uval = static_cast<UHostWideInt>(val);

      enum class Variant { kBasic, kNegate, kAdd };
      Variant variant = Variant::kBasic;
      MultAlgorithm alg;
      SynthMult(&alg, uval, mult_cost, add_cost, shift_cost);

      if (combine_model::kHostBitsPerWideInt >= mode_bits) {
        MultAlgorithm alg2;
        const int lim = std::min(alg.cost, mult_cost) - negate_cost;
        SynthMult(&alg2, UHostWideInt{0} - uval, lim, add_cost, shift_cost);
        if (alg2.cost + negate_cost < alg.cost) {
          alg = alg2;
          variant = Variant::kNegate;
        }
      }
      {
        MultAlgorithm alg2;
        const int lim = std::min(alg.cost, mult_cost) - add_cost;
        SynthMult(&alg2, uval - UHostWideInt{1}, lim, add_cost, shift_cost);
        if (alg2.cost + add_cost < alg.cost) {
          alg = alg2;
          variant = Variant::kAdd;
        }
      }
      if (alg.cost < mult_cost) {
        if (op0.op == RtlOp::kMem) {
          op0 = ForceReg(mode, op0, seq);
        }
        RtlExpr accum;
        UHostWideInt val_so_far = 0;
        if (alg.op[0] == MultAlgOp::kZero) {
          accum = CopyToModeReg(mode, RtlExpr::MakeConstInt(0), seq);
          val_so_far = 0;
        } else {
          accum = CopyToModeReg(mode, op0, seq);
          val_so_far = 1;
        }
        const bool preserve = cfg_.flag_expensive_optimizations;
        for (int opno = 1; opno < alg.ops; ++opno) {
          const int log = alg.log[opno];
          const RtlExpr* shift_subtarget = preserve ? nullptr : &accum;
          const RtlExpr* add_target =
              (opno == alg.ops - 1 && target != nullptr && variant != Variant::kAdd) ? target
                                                                                     : nullptr;
          const RtlExpr* accum_target = preserve ? nullptr : &accum;
          const RtlExpr* eff_target = add_target != nullptr ? add_target : accum_target;
          switch (alg.op[opno]) {
            case MultAlgOp::kShift:
              accum = ExpandLshiftConst(mode, accum, log, nullptr, seq);
              val_so_far <<= log;
              break;
            case MultAlgOp::kAddTM2: {
              const RtlExpr tem = ExpandLshiftConst(mode, op0, log, nullptr, seq);
              accum = ForceOperand(RtlExpr::MakeBinary(RtlOp::kPlus, mode, accum, tem), eff_target,
                                   seq);
              val_so_far += UHostWideInt{1} << log;
              break;
            }
            case MultAlgOp::kSubTM2: {
              const RtlExpr tem = ExpandLshiftConst(mode, op0, log, nullptr, seq);
              accum = ForceOperand(RtlExpr::MakeBinary(RtlOp::kMinus, mode, accum, tem), eff_target,
                                   seq);
              val_so_far -= UHostWideInt{1} << log;
              break;
            }
            case MultAlgOp::kAddT2M:
              accum = ExpandLshiftConst(mode, accum, log, shift_subtarget, seq);
              accum = ForceOperand(RtlExpr::MakeBinary(RtlOp::kPlus, mode, accum, op0), eff_target,
                                   seq);
              val_so_far = (val_so_far << log) + 1U;
              break;
            case MultAlgOp::kSubT2M:
              accum = ExpandLshiftConst(mode, accum, log, shift_subtarget, seq);
              accum = ForceOperand(RtlExpr::MakeBinary(RtlOp::kMinus, mode, accum, op0), eff_target,
                                   seq);
              val_so_far = (val_so_far << log) - 1U;
              break;
            case MultAlgOp::kAddFactor: {
              const RtlExpr tem = ExpandLshiftConst(mode, accum, log, nullptr, seq);
              accum = ForceOperand(RtlExpr::MakeBinary(RtlOp::kPlus, mode, accum, tem), eff_target,
                                   seq);
              val_so_far += val_so_far << log;
              break;
            }
            case MultAlgOp::kSubFactor: {
              const RtlExpr tem = ExpandLshiftConst(mode, accum, log, nullptr, seq);
              const RtlExpr* sub_tgt =
                  add_target != nullptr ? add_target : (preserve ? nullptr : &tem);
              accum =
                  ForceOperand(RtlExpr::MakeBinary(RtlOp::kMinus, mode, tem, accum), sub_tgt, seq);
              val_so_far = (val_so_far << log) - val_so_far;
              break;
            }
            default:
              break;
          }
          if (!seq->empty()) {
            PrependRegEqualNote(
                &seq->back().reg_notes,
                RtlExpr::MakeBinary(RtlOp::kMult, mode, op0,
                                    RtlExpr::MakeConstInt(static_cast<HostWideInt>(val_so_far))));
          }
        }
        if (variant == Variant::kNegate) {
          accum = ExpandNeg(mode, std::move(accum), target, seq);
        } else if (variant == Variant::kAdd) {
          accum = ForceOperand(RtlExpr::MakeBinary(RtlOp::kPlus, mode, accum, op0), target, seq);
        }
        return accum;
      }
    }
    return ExpandBinop(mode, RtlOp::kMult, std::move(op0), std::move(op1), target, seq);
  }

  // Mirrors `expr.c:3686-3753` (`force_operand`).
  RtlExpr ForceOperand(const RtlExpr& value, const RtlExpr* target, std::vector<EmittedInsn>* seq) {
    const RtlExpr* subtarget = (target != nullptr && target->op == RtlOp::kReg) ? target : nullptr;
    if (value.op == RtlOp::kMult && value.children.size() == 2) {
      const RtlExpr& op2 = value.children[1];
      if (!IsConstantP(op2) &&
          (op2.op != RtlOp::kReg || (subtarget != nullptr && StrictRtxEqualP(op2, *subtarget)))) {
        subtarget = nullptr;
      }
      RtlExpr tmp = ForceOperand(value.children[0], subtarget, seq);
      RtlExpr tmp2 = ForceOperand(op2, nullptr, seq);
      return ExpandMult(value.mode, std::move(tmp), std::move(tmp2), target, seq);
    }
    if ((value.op == RtlOp::kPlus || value.op == RtlOp::kMinus) && value.children.size() == 2) {
      RtlOp binop = value.op;
      RtlExpr op2 = value.children[1];
      if (!IsConstantP(op2) &&
          (op2.op != RtlOp::kReg || (subtarget != nullptr && StrictRtxEqualP(op2, *subtarget)))) {
        subtarget = nullptr;
      }
      if (binop == RtlOp::kMinus && op2.op == RtlOp::kConstInt) {
        binop = RtlOp::kPlus;
        op2 = NegateConstInt(value.mode, op2);
      }
      // `expr.c:3731-3743`: `(plus (plus VIRT foo) CONST_INT)` groups `VIRT + CONST_INT` first.
      if (binop == RtlOp::kPlus && op2.op == RtlOp::kConstInt &&
          value.children[0].op == RtlOp::kPlus && value.children[0].children.size() == 2 &&
          IsVirtualReg(value.children[0].children[0])) {
        RtlExpr temp = ExpandBinop(value.mode, RtlOp::kPlus, value.children[0].children[0],
                                   std::move(op2), subtarget, seq);
        RtlExpr rhs = ForceOperand(value.children[0].children[1], nullptr, seq);
        return ExpandBinop(value.mode, RtlOp::kPlus, std::move(temp), std::move(rhs), target, seq);
      }
      RtlExpr tmp = ForceOperand(value.children[0], subtarget, seq);
      RtlExpr tmp2 = ForceOperand(op2, nullptr, seq);
      return ExpandBinop(value.mode, binop, std::move(tmp), std::move(tmp2), target, seq);
    }
    return value;
  }

  // Mirrors `function.c:2668-2707` (`case SET` with virtual destination).
  bool HandleSetVirtualDest(RtlExpr* root, std::vector<size_t>* loc_path, const ObjectRef& obj,
                            bool extra_insns, int vreg, std::vector<EmittedInsn>* before_insns,
                            ParallelStripState* strip_out) {
    const auto [new_reg, raw_off] = VirtualMapping(vreg);
    const HostWideInt neg_offset = NegateWrap32(raw_off);
    const RtlExpr& set_expr = ResolvePathConst(*root, *loc_path);
    const RtlExpr& src = set_expr.SetSrc();
    if (src.op != RtlOp::kReg && src.op != RtlOp::kPlus) {
      ok_ = false;
      error_detail_ = "instantiate_virtual_regs: SET of virtual reg with non-REG/PLUS source";
      return false;
    }
    std::vector<EmittedInsn> seq;
    RtlExpr temp = (src.op != RtlOp::kReg) ? ForceOperand(src, nullptr, &seq) : src;
    temp = ForceOperand(PlusConstant(temp, neg_offset), nullptr, &seq);
    for (EmittedInsn& insn : seq) {
      before_insns->push_back(std::move(insn));
    }
    ResolvePath(*root, *loc_path).children[0] = new_reg;
    std::vector<size_t> src_path = *loc_path;
    src_path.push_back(1);
    ParallelStripState strip;
    if (!ValidateChange(root, obj, src_path, temp, &strip) || !extra_insns) {
      ok_ = false;
      error_detail_ = "instantiate_virtual_regs: SET of virtual reg failed validate_change";
      return false;
    }
    strip_out->Merge(strip);
    ApplyParallelStripToPath(loc_path, strip);
    return true;
  }

  // Mirrors `function.c:2715-2818` (`case PLUS` with `CONSTANT_P(XEXP(x, 1))`).
  // Returns `{handled, return_val}`. When `!handled`, caller tail-recurses on `*loc_path`.
  std::pair<bool, bool> HandlePlusWithConst(RtlExpr* root, std::vector<size_t>* loc_path,
                                            const ObjectRef& obj, bool extra_insns,
                                            std::vector<EmittedInsn>* before_insns,
                                            ParallelStripState* strip_out) {
    RtlExpr new_lhs;
    int offset = 0;
    const RtlExpr& x_init = ResolvePathConst(*root, *loc_path);
    if (x_init.children[0].op == RtlOp::kPlus && x_init.children[0].children.size() == 2) {
      int inner_vreg = -1;
      if (IsVirtualReg(x_init.children[0].children[0], &inner_vreg)) {
        const auto [hard_reg, off] = VirtualMapping(inner_vreg);
        offset = off;
        std::vector<size_t> foo_path = *loc_path;
        foo_path.push_back(0);
        foo_path.push_back(1);
        ParallelStripState inner_strip;
        Instantiate1(root, &foo_path, obj, extra_insns, before_insns, &inner_strip);
        strip_out->Merge(inner_strip);
        if (!ApplyParallelStripToPath(loc_path, inner_strip)) {
          return {true, true};
        }
        const RtlExpr& x_after = ResolvePathConst(*root, *loc_path);
        new_lhs = RtlExpr::MakeBinary(RtlOp::kPlus, offsets_.pmode, hard_reg,
                                      x_after.children[0].children[1]);
      } else {
        loc_path->push_back(0);
        return {false, true};
      }
    } else {
      int lhs_vreg = -1;
      if (IsVirtualReg(x_init.children[0], &lhs_vreg)) {
        std::tie(new_lhs, offset) = VirtualMapping(lhs_vreg);
      } else {
        if (x_init.children[0].op != RtlOp::kReg) {
          loc_path->push_back(0);
          return {false, true};
        }
        return {true, true};
      }
    }

    const RtlExpr new_offset = PlusConstant(ResolvePathConst(*root, *loc_path).children[1], offset);
    if (new_offset.op == RtlOp::kConstInt && new_offset.int_val == 0) {
      ParallelStripState strip;
      if (ValidateChange(root, obj, *loc_path, new_lhs, &strip)) {
        strip_out->Merge(strip);
        ApplyParallelStripToPath(loc_path, strip);
        return {true, true};
      }
    }

    RtlExpr old_lhs = ResolvePathConst(*root, *loc_path).children[0];
    std::vector<size_t> lhs_path = *loc_path;
    lhs_path.push_back(0);
    std::vector<size_t> rhs_path = *loc_path;
    rhs_path.push_back(1);

    ParallelStripState strip;
    bool valid = false;
    if (offset == 0) {
      valid = ValidateChange(root, obj, lhs_path, new_lhs, &strip);
    } else {
      AssignSharedPath(root, lhs_path, new_lhs);
      valid = ValidateChange(root, obj, rhs_path, new_offset, &strip);
    }
    if (valid) {
      strip_out->Merge(strip);
      ApplyParallelStripToPath(loc_path, strip);
      return {true, true};
    }

    if (!extra_insns) {
      AssignSharedPath(root, lhs_path, old_lhs);
      return {true, false};
    }

    // `function.c:2793-2796`: allocate `temp` (increments `next_regno_` even if S1 fails!).
    const RtlExpr temp = GenRegRtx(offsets_.pmode);
    AssignSharedPath(root, lhs_path, new_lhs);
    rhs_path = *loc_path;
    rhs_path.push_back(1);
    ParallelStripState s1_strip;
    if (ValidateChange(root, obj, rhs_path, temp, &s1_strip)) {
      strip_out->Merge(s1_strip);
      ApplyParallelStripToPath(loc_path, s1_strip);
      EmitMoveInsn(temp, new_offset, before_insns);
      return {true, true};
    }

    // `function.c:2797-2814` (Split S3).
    AssignSharedPath(root, lhs_path, old_lhs);
    const RtlExpr orig_x = ResolvePathConst(*root, *loc_path);
    const RtlExpr sum = RtlExpr::MakeBinary(RtlOp::kPlus, offsets_.pmode, new_lhs, new_offset);
    std::vector<EmittedInsn> seq;
    const RtlExpr forced = ForceOperand(sum, nullptr, &seq);
    for (EmittedInsn& insn : seq) {
      before_insns->push_back(std::move(insn));
    }
    ParallelStripState s3_strip;
    if (!ValidateChange(root, obj, *loc_path, forced, &s3_strip) &&
        !ValidateReplaceRtx(root, obj, orig_x, forced, &s3_strip)) {
      ok_ = false;
      error_detail_ = "instantiate_virtual_regs: PLUS fallback failed validate_change/replace";
      return {true, false};
    }
    strip_out->Merge(s3_strip);
    ApplyParallelStripToPath(loc_path, s3_strip);
    return {true, true};
  }

  // Mirrors `function.c:2628-2980` (`instantiate_virtual_regs_1`).
  bool Instantiate1(RtlExpr* root, std::vector<size_t>* loc_path, const ObjectRef& obj,
                    bool extra_insns, std::vector<EmittedInsn>* before_insns,
                    ParallelStripState* strip_out) {
    while (ok_) {
      const RtlExpr& x = ResolvePathConst(*root, *loc_path);
      if (IsLeafForInstantiate(x)) {
        return true;
      }
      if (x.op == RtlOp::kSet && x.children.size() == 2) {
        int dst_vreg = -1;
        if (IsVirtualReg(x.SetDest(), &dst_vreg)) {
          return HandleSetVirtualDest(root, loc_path, obj, extra_insns, dst_vreg, before_insns,
                                      strip_out);
        }
        std::vector<size_t> dst_path = *loc_path;
        dst_path.push_back(0);
        ParallelStripState dst_strip;
        Instantiate1(root, &dst_path, obj, extra_insns, before_insns, &dst_strip);
        strip_out->Merge(dst_strip);
        if (!ApplyParallelStripToPath(loc_path, dst_strip)) {
          return true;
        }
        loc_path->push_back(1);
        continue;
      }
      if (x.op == RtlOp::kPlus && x.children.size() == 2 && IsConstantP(x.children[1])) {
        const auto [handled, ret] =
            HandlePlusWithConst(root, loc_path, obj, extra_insns, before_insns, strip_out);
        if (handled) {
          return ret;
        }
        continue;
      }
      if (IsGenericBinaryForInstantiate(x)) {
        if (x.children.size() >= 2 && !x.children[1].IsNil() && !IsConstantP(x.children[1])) {
          std::vector<size_t> rhs_path = *loc_path;
          rhs_path.push_back(1);
          ParallelStripState rhs_strip;
          Instantiate1(root, &rhs_path, obj, extra_insns, before_insns, &rhs_strip);
          strip_out->Merge(rhs_strip);
          if (!ApplyParallelStripToPath(loc_path, rhs_strip)) {
            return true;
          }
        }
        if (ResolvePathConst(*root, *loc_path).children.empty()) {
          return true;
        }
        loc_path->push_back(0);
        continue;
      }
      if (x.op == RtlOp::kMem && !x.children.empty()) {
        const RtlExpr& addr = x.children[0];
        if (IsConstantAddressP(addr, cfg_) || IsPlainArgPointer(addr, offsets_.pmode) ||
            IsPlainFramePointer(addr, offsets_.pmode)) {
          return true;
        }
        if (addr.op == RtlOp::kPlus && addr.children.size() == 2 &&
            IsConstantAddressP(addr.children[1], cfg_) &&
            (IsPlainFramePointer(addr.children[0], offsets_.pmode) ||
             IsPlainArgPointer(addr.children[0], offsets_.pmode))) {
          return true;
        }
        auto is_vsv_or_via = [](const RtlExpr& e) {
          int r = -1;
          return IsVirtualReg(e, &r) &&
                 (r == kVirtualStackVarsRegnum || r == kVirtualIncomingArgsRegnum);
        };
        if (is_vsv_or_via(addr) ||
            (addr.op == RtlOp::kPlus && addr.children.size() == 2 &&
             IsConstantAddressP(addr.children[1], cfg_) && is_vsv_or_via(addr.children[0]))) {
          ObjectRef trial_obj = obj;
          if (trial_obj.kind == ObjectRef::Kind::kNone) {
            trial_obj.kind = ObjectRef::Kind::kMem;
            trial_obj.mem_path = *loc_path;
          }
          std::vector<size_t> addr_path = *loc_path;
          addr_path.push_back(0);
          ParallelStripState trial_strip;
          const bool trial_ok = Instantiate1(root, &addr_path, trial_obj, /*extra_insns=*/false,
                                             before_insns, &trial_strip);
          strip_out->Merge(trial_strip);
          if (!ApplyParallelStripToPath(loc_path, trial_strip) || trial_ok) {
            return true;
          }
        }
        loc_path->push_back(0);
        continue;
      }
      if (IsGenericUnaryForInstantiate(x)) {
        if (x.children.empty()) {
          return true;
        }
        loc_path->push_back(0);
        continue;
      }
      if (x.op == RtlOp::kReg) {
        int vreg = -1;
        if (IsVirtualReg(x, &vreg)) {
          const auto [hard_reg, off] = VirtualMapping(vreg);
          const RtlExpr temp = PlusConstant(hard_reg, off);
          ParallelStripState strip;
          if (!ValidateChange(root, obj, *loc_path, temp, &strip)) {
            if (!extra_insns) {
              return false;
            }
            const RtlExpr orig_x = ResolvePathConst(*root, *loc_path);
            std::vector<EmittedInsn> seq;
            const RtlExpr forced = ForceOperand(temp, nullptr, &seq);
            for (EmittedInsn& insn : seq) {
              before_insns->push_back(std::move(insn));
            }
            if (!ValidateChange(root, obj, *loc_path, forced, &strip) &&
                !ValidateReplaceRtx(root, obj, orig_x, forced, &strip)) {
              ok_ = false;
              error_detail_ = "instantiate_virtual_regs: REG fallback failed validate_change";
              return false;
            }
          }
          strip_out->Merge(strip);
          ApplyParallelStripToPath(loc_path, strip);
        }
        return true;
      }

      // Generic operand scan in forward index order (`function.c:2966-2979`).
      const std::optional<MultiOutputAsmParallelInfo> multi_asm =
          loc_path->empty() ? GetMultiOutputAsmParallelInfo(x) : std::nullopt;
      const size_t num_children = x.children.size();
      for (size_t i = 0; i < num_children; ++i) {
        if (i >= ResolvePathConst(*root, *loc_path).children.size()) {
          break;
        }
        std::vector<size_t> child_path = *loc_path;
        child_path.push_back(i);
        if (multi_asm.has_value() && i >= 1 && i < multi_asm->n_sets) {
          // Arm 0 already instantiated and atomically synced the shared
          // `ASM_OPERANDS_INPUT_VEC` (`recog.c:1179-1180`) into arms `1..n_sets-1`;
          // visit only `SET_DEST` on sibling arms to avoid double instantiation.
          child_path.push_back(0);
        }
        ParallelStripState child_strip;
        if (!Instantiate1(root, &child_path, obj, extra_insns, before_insns, &child_strip)) {
          strip_out->Merge(child_strip);
          ApplyParallelStripToPath(loc_path, child_strip);
          return false;
        }
        if (child_strip.AnyMutation()) {
          strip_out->Merge(child_strip);
          if (!ApplyParallelStripToPath(loc_path, child_strip)) {
            return true;
          }
          // If the `PARALLEL` we were scanning just collapsed to its element 0,
          // no further sibling elements remain to visit.
          if (child_strip.collapsed_to_elem0 && loc_path->empty()) {
            break;
          }
        }
      }
      return true;
    }
    return false;
  }

  CombineTargetConfig cfg_;
  VirtualRegsOffsets offsets_;
  int next_regno_ = kFirstUserPseudoRegnum;
  std::string function_name_;
  std::optional<RtlExpr> embedded_pic_fnaddr_;
  std::vector<EmittedInsn> function_start_insns_;
  bool ok_ = true;
  std::string error_detail_;
};

int SafeNextRegnoAfter(int current, int64_t r) {
  if (r < 0) {
    return current;
  }
  const int64_t cand =
      std::min<int64_t>(r + 1, static_cast<int64_t>(std::numeric_limits<int>::max()));
  return std::max(current, static_cast<int>(cand));
}

void CollectRegsAndPointerFlags(const RtlExpr& expr, int* max_regno,
                                absl::btree_set<int>* explicit_ptr_regnos) {
  expr.Visit([&](const RtlExpr& node) {
    if (node.op == RtlOp::kReg && !node.IsArgPointerReg()) {
      const int64_t raw_r = node.int_val;
      if (raw_r >= kFirstUserPseudoRegnum) {
        *max_regno = SafeNextRegnoAfter(*max_regno, raw_r);
        if (node.flags.frame_related && raw_r <= std::numeric_limits<int>::max()) {
          explicit_ptr_regnos->insert(static_cast<int>(raw_r));
        }
      }
    }
  });
}

// Mirrors `gcc_context.cc:4220-4250` initial `max_reg_num()` computation.
int ComputeInitialNextRegno(const RtlControlFlowGraph& pre_cfg,
                            absl::btree_set<int>* explicit_ptr_regnos) {
  int next_regno = std::max(kFirstUserPseudoRegnum, pre_cfg.sideband.max_regno);
  for (int r : pre_cfg.sideband.pointer_regnos) {
    next_regno = SafeNextRegnoAfter(next_regno, r);
    if (r >= kFirstUserPseudoRegnum) {
      explicit_ptr_regnos->insert(r);
    }
  }
  for (const auto& [r, _] : pre_cfg.sideband.reg_renumber) {
    next_regno = SafeNextRegnoAfter(next_regno, r);
  }
  for (const auto& [r, _] : pre_cfg.sideband.reg_n_refs) {
    next_regno = SafeNextRegnoAfter(next_regno, r);
  }
  for (const auto& [r, _] : pre_cfg.sideband.reg_n_sets) {
    next_regno = SafeNextRegnoAfter(next_regno, r);
  }
  for (const auto& [r, _] : pre_cfg.sideband.reg_n_deaths) {
    next_regno = SafeNextRegnoAfter(next_regno, r);
  }
  for (const auto& [r, _] : pre_cfg.sideband.reg_live_length) {
    next_regno = SafeNextRegnoAfter(next_regno, r);
  }
  for (const auto& [r, _] : pre_cfg.sideband.reg_n_calls_crossed) {
    next_regno = SafeNextRegnoAfter(next_regno, r);
  }
  for (const auto& [_, live_set] : pre_cfg.sideband.basic_block_live_at_start) {
    for (int r : live_set) {
      next_regno = SafeNextRegnoAfter(next_regno, r);
    }
  }
  for (const RtlBasicBlock& blk : pre_cfg.rpo_blocks) {
    for (size_t k = 0; k < blk.instructions.size(); ++k) {
      if (k < blk.rtl_insns.size() && blk.rtl_insns[k].loop_note_kind.has_value()) {
        continue;
      }
      if (ParseRtlLoopNoteKind(blk.instructions[k]).has_value()) {
        continue;
      }
      absl::StatusOr<RtlPatternAndNotes> pn = ParsePatternAndNotes(blk.instructions[k]);
      if (!pn.ok()) {
        continue;
      }
      CollectRegsAndPointerFlags(pn->pattern, &next_regno, explicit_ptr_regnos);
      for (const RtlRegNote& note : pn->reg_notes) {
        if (note.list_op == RtlOp::kExprList) {
          CollectRegsAndPointerFlags(note.datum, &next_regno, explicit_ptr_regnos);
        }
      }
      for (const RtlExpr& fu : pn->call_fusage) {
        CollectRegsAndPointerFlags(fu, &next_regno, explicit_ptr_regnos);
      }
      if (k < blk.rtl_insns.size() && blk.rtl_insns[k].has_explicit_call_fusage) {
        for (const RtlExpr& fu : blk.rtl_insns[k].call_fusage) {
          CollectRegsAndPointerFlags(fu, &next_regno, explicit_ptr_regnos);
        }
      }
    }
  }
  return next_regno;
}

bool NeedsExactBracketFormatting(const RtlExpr& expr) {
  bool found = false;
  expr.Visit([&](const RtlExpr& node) {
    if (node.op == RtlOp::kAsmOperands ||
        ((node.op == RtlOp::kUnspec || node.op == RtlOp::kUnspecVolatile) &&
         node.bracketed_children)) {
      found = true;
    }
  });
  return found;
}

bool HasOutOfBoundsGenericItem(const RtlExpr& expr) {
  bool oob = false;
  expr.Visit([&](const RtlExpr& node) {
    if (oob) {
      return;
    }
    for (const RtlExpr::GenericItem& item : node.generic_items) {
      if (item.kind == RtlExpr::GenericItem::Kind::kChildExpr) {
        if (item.child_index >= node.children.size()) {
          oob = true;
          return;
        }
      } else if (item.kind == RtlExpr::GenericItem::Kind::kBracketedChildSlice) {
        if (item.child_count > 0 && (item.child_index >= node.children.size() ||
                                     item.child_count > node.children.size() - item.child_index)) {
          oob = true;
          return;
        }
      }
    }
  });
  return oob;
}

void AppendEscapedString(std::string_view text, std::string* out) {
  out->push_back('"');
  for (char c : text) {
    if (c == '\\' || c == '"') {
      out->push_back('\\');
    }
    out->push_back(c);
  }
  out->push_back('"');
}

RtlExpr BuildRegNotesChainExpr(absl::Span<const RtlRegNote> notes) {
  RtlExpr tail = RtlExpr::MakeNil();
  for (size_t i = notes.size(); i > 0; --i) {
    const RtlRegNote& note = notes[i - 1];
    RtlExpr node;
    node.op = note.list_op;
    node.mode = note.kind;
    node.raw_mode = note.raw_kind;
    if (note.list_op == RtlOp::kInsnList) {
      node.int_val = note.insn_id;
      node.children.push_back(std::move(tail));
    } else {
      node.children.push_back(note.datum);
      node.children.push_back(std::move(tail));
    }
    tail = std::move(node);
  }
  return tail;
}

void AppendExprFlagsAndMode(const RtlExpr& expr, std::string* out) {
  if (expr.flags.in_struct) out->append("/s");
  if (expr.flags.volatil) out->append("/v");
  if (expr.flags.unchanging) out->append("/u");
  if (expr.flags.integrated) out->append("/i");
  if (expr.flags.frame_related) out->append("/f");
  if (expr.mode != RtlMachineMode::kNone && expr.mode != RtlMachineMode::kVoid) {
    out->push_back(':');
    out->append(expr.mode == RtlMachineMode::kUnknown ? expr.raw_mode
                                                      : RtlExpr::ModeToString(expr.mode));
  }
}

void AppendHeaderTokenExact(const RtlExpr& expr, std::string* out) {
  if (expr.op == RtlOp::kUnknown) {
    out->append(expr.raw_op);
  } else {
    out->append(RtlExpr::OpToString(expr.op));
  }
  AppendExprFlagsAndMode(expr, out);
}

// Formats an `RtlExpr` matching GCC 2.7.2 `print-rtl.c:133-158` (`case 'E'`)
// exact bracket spacing on `ASM_OPERANDS` (`0[ (elem) ] [ (asm_input ...) ]`)
// and `UNSPEC` / `UNSPEC_VOLATILE` (`(unspec[ (elem) ] 1)`), recursing through
// arbitrary containers and `REG_NOTES` with bounds-checked `GenericItem` access.
void FormatGccExprWithExactBrackets(const RtlExpr& expr, std::string* out) {
  if (expr.op == RtlOp::kAsmOperands) {
    out->append("(asm_operands");
    AppendExprFlagsAndMode(expr, out);
    bool saw_close = false;
    for (const RtlExpr::GenericItem& item : expr.generic_items) {
      switch (item.kind) {
        case RtlExpr::GenericItem::Kind::kBracketedChildSlice: {
          if (saw_close) {
            out->push_back(' ');
          }
          out->append("[ ");
          const size_t avail = (item.child_index < expr.children.size())
                                   ? (expr.children.size() - item.child_index)
                                   : 0;
          const size_t count = std::min(item.child_count, avail);
          for (size_t i = 0; i < count; ++i) {
            if (i > 0) {
              out->push_back(' ');
            }
            FormatGccExprWithExactBrackets(expr.children[item.child_index + i], out);
          }
          if (count > 0) {
            out->push_back(' ');
          }
          out->push_back(']');
          saw_close = true;
          break;
        }
        case RtlExpr::GenericItem::Kind::kChildExpr:
          if (item.child_index < expr.children.size()) {
            out->push_back(' ');
            FormatGccExprWithExactBrackets(expr.children[item.child_index], out);
            saw_close = true;
          }
          break;
        case RtlExpr::GenericItem::Kind::kInt:
          absl::StrAppend(out, " ", item.int_val);
          saw_close = false;
          break;
        case RtlExpr::GenericItem::Kind::kQuotedString:
          out->push_back(' ');
          AppendEscapedString(item.text, out);
          saw_close = false;
          break;
        case RtlExpr::GenericItem::Kind::kParenQuotedString:
          out->append(" (");
          AppendEscapedString(item.text, out);
          out->push_back(')');
          saw_close = false;
          break;
        case RtlExpr::GenericItem::Kind::kBareAtom:
        case RtlExpr::GenericItem::Kind::kBracketedRaw:
          absl::StrAppend(out, " ", item.text);
          saw_close = false;
          break;
      }
    }
    out->push_back(')');
    return;
  }
  if ((expr.op == RtlOp::kUnspec || expr.op == RtlOp::kUnspecVolatile) && expr.bracketed_children) {
    out->append(expr.op == RtlOp::kUnspec ? "(unspec" : "(unspec_volatile");
    AppendExprFlagsAndMode(expr, out);
    out->append("[ ");
    for (size_t i = 0; i < expr.children.size(); ++i) {
      if (i > 0) {
        out->push_back(' ');
      }
      FormatGccExprWithExactBrackets(expr.children[i], out);
    }
    if (!expr.children.empty()) {
      out->push_back(' ');
    }
    absl::StrAppend(out, "] ", expr.int_val, ")");
    return;
  }
  if (!NeedsExactBracketFormatting(expr) && !HasOutOfBoundsGenericItem(expr)) {
    out->append(expr.ToGccPrintRtlString());
    return;
  }
  if (!expr.generic_items.empty()) {
    out->push_back('(');
    AppendHeaderTokenExact(expr, out);
    for (const RtlExpr::GenericItem& item : expr.generic_items) {
      switch (item.kind) {
        case RtlExpr::GenericItem::Kind::kChildExpr:
          if (item.child_index < expr.children.size()) {
            out->push_back(' ');
            FormatGccExprWithExactBrackets(expr.children[item.child_index], out);
          }
          break;
        case RtlExpr::GenericItem::Kind::kBracketedChildSlice: {
          out->append(" [");
          const size_t avail = (item.child_index < expr.children.size())
                                   ? (expr.children.size() - item.child_index)
                                   : 0;
          const size_t count = std::min(item.child_count, avail);
          for (size_t i = 0; i < count; ++i) {
            if (i > 0) {
              out->push_back(' ');
            }
            FormatGccExprWithExactBrackets(expr.children[item.child_index + i], out);
          }
          out->push_back(']');
          break;
        }
        case RtlExpr::GenericItem::Kind::kInt:
          absl::StrAppend(out, " ", item.int_val);
          break;
        case RtlExpr::GenericItem::Kind::kQuotedString:
          out->push_back(' ');
          AppendEscapedString(item.text, out);
          break;
        case RtlExpr::GenericItem::Kind::kParenQuotedString:
          out->append(" (");
          AppendEscapedString(item.text, out);
          out->push_back(')');
          break;
        case RtlExpr::GenericItem::Kind::kBareAtom:
        case RtlExpr::GenericItem::Kind::kBracketedRaw:
          absl::StrAppend(out, " ", item.text);
          break;
      }
    }
    out->push_back(')');
    return;
  }

  out->push_back('(');
  AppendHeaderTokenExact(expr, out);
  switch (expr.op) {
    case RtlOp::kParallel:
      if (expr.bracketed_children) {
        out->append("[ ");
        for (size_t i = 0; i < expr.children.size(); ++i) {
          if (i > 0) {
            out->push_back(' ');
          }
          FormatGccExprWithExactBrackets(expr.children[i], out);
        }
        out->append(" ] )");
        return;
      }
      for (const RtlExpr& ch : expr.children) {
        out->push_back(' ');
        FormatGccExprWithExactBrackets(ch, out);
      }
      out->push_back(')');
      return;

    case RtlOp::kSequence:
    case RtlOp::kAddrVec:
      if (expr.bracketed_children) {
        out->append(" [");
        for (size_t i = 0; i < expr.children.size(); ++i) {
          if (i > 0) {
            out->push_back(' ');
          }
          FormatGccExprWithExactBrackets(expr.children[i], out);
        }
        out->append("])");
        return;
      }
      for (const RtlExpr& ch : expr.children) {
        out->push_back(' ');
        FormatGccExprWithExactBrackets(ch, out);
      }
      out->push_back(')');
      return;

    case RtlOp::kSubreg:
      if (!expr.children.empty()) {
        out->push_back(' ');
        FormatGccExprWithExactBrackets(expr.children[0], out);
      }
      absl::StrAppend(out, " ", expr.int_val, ")");
      return;

    case RtlOp::kInsnList:
      if (expr.children.size() == 2) {
        out->push_back(' ');
        FormatGccExprWithExactBrackets(expr.children[0], out);
        out->push_back(' ');
        FormatGccExprWithExactBrackets(expr.children[1], out);
      } else {
        if (expr.int_val >= 0) {
          absl::StrAppend(out, " ", expr.int_val);
        }
        if (!expr.children.empty()) {
          out->push_back(' ');
          FormatGccExprWithExactBrackets(expr.children[0], out);
        }
      }
      out->push_back(')');
      return;

    case RtlOp::kLabelRef:
      if (!expr.children.empty()) {
        out->push_back(' ');
        FormatGccExprWithExactBrackets(expr.children[0], out);
      } else if (!expr.str_val.empty()) {
        absl::StrAppend(out, " ", expr.str_val);
      } else {
        absl::StrAppend(out, " ", expr.int_val);
      }
      out->push_back(')');
      return;

    case RtlOp::kUnspec:
    case RtlOp::kUnspecVolatile:
      for (const RtlExpr& ch : expr.children) {
        out->push_back(' ');
        FormatGccExprWithExactBrackets(ch, out);
      }
      absl::StrAppend(out, " ", expr.int_val, ")");
      return;

    case RtlOp::kConstDouble:
      for (const RtlExpr& ch : expr.children) {
        out->push_back(' ');
        FormatGccExprWithExactBrackets(ch, out);
      }
      if (!expr.extra_ints.empty()) {
        for (int64_t val : expr.extra_ints) {
          absl::StrAppend(out, " ", val);
        }
      } else {
        absl::StrAppend(out, " ", expr.int_val, " ", expr.int_val_high);
      }
      out->push_back(')');
      return;

    default:
      for (const RtlExpr& ch : expr.children) {
        out->push_back(' ');
        FormatGccExprWithExactBrackets(ch, out);
      }
      out->push_back(')');
      return;
  }
}

RtlInsn FormatEmittedInsn(const EmittedInsn& emitted) {
  RtlInsn insn;
  insn.canonical_pattern = FormatPatternAndNotesExact(emitted.pattern, emitted.reg_notes);
  return insn;
}

// Mirrors `core/rtl_cfg.cc:81-103` (`ExtractEffectiveLoopNoteKind` and
// `ExtractEffectiveCallFusage`) so `VerifyInstantiateVirtualRegsReplay` blames
// the exact same blocks that `CompareAgainst` flags.
std::optional<RtlLoopNoteKind> ExtractEffectiveLoopNoteKind(const RtlBasicBlock& blk, size_t k) {
  if (k < blk.rtl_insns.size() && k < blk.instructions.size() &&
      blk.rtl_insns[k].canonical_pattern == blk.instructions[k]) {
    return blk.rtl_insns[k].loop_note_kind;
  }
  if (k < blk.instructions.size()) {
    return ParseRtlLoopNoteKind(blk.instructions[k]);
  }
  return std::nullopt;
}

std::pair<bool, std::string> ExtractEffectiveCallFusage(const RtlBasicBlock& blk, size_t k) {
  if (k < blk.rtl_insns.size() && blk.rtl_insns[k].has_explicit_call_fusage) {
    return {true, BuildCallFusageChainExpr(blk.rtl_insns[k].call_fusage).ToGccPrintRtlString()};
  }
  if (k < blk.instructions.size()) {
    if (auto parsed = ParsePatternAndNotes(blk.instructions[k]);
        parsed.ok() && parsed->has_explicit_call_fusage) {
      return {true, BuildCallFusageChainExpr(parsed->call_fusage).ToGccPrintRtlString()};
    }
  }
  return {false, ""};
}

}  // namespace

const RtlExpr* SingleSetOfPattern(const RtlExpr& pat) {
  if (pat.IsSet()) {
    return &pat;
  }
  if (pat.op != RtlOp::kParallel) {
    return nullptr;
  }
  const RtlExpr* found = nullptr;
  for (const RtlExpr& elem : pat.children) {
    if (elem.op == RtlOp::kUse || elem.op == RtlOp::kClobber) {
      continue;
    }
    if (!elem.IsSet() || found != nullptr) {
      return nullptr;
    }
    found = &elem;
  }
  return found;
}

bool StrictRtxEqualP(const RtlExpr& a, const RtlExpr& b) {
  return combine_model::StrictRtxEqualP(a, b);
}

std::string FormatPatternAndNotesExact(const RtlExpr& pattern, absl::Span<const RtlRegNote> notes) {
  bool need_exact = NeedsExactBracketFormatting(pattern) || HasOutOfBoundsGenericItem(pattern);
  if (!need_exact) {
    for (const RtlRegNote& note : notes) {
      if (note.list_op == RtlOp::kExprList &&
          (NeedsExactBracketFormatting(note.datum) || HasOutOfBoundsGenericItem(note.datum))) {
        need_exact = true;
        break;
      }
    }
  }
  if (!need_exact) {
    return CanonicalizeRtlPattern(FormatGccPrintRtlPatternAndNotes(pattern, notes,
                                                                   /*bracketed=*/false,
                                                                   /*call_fusage=*/{}));
  }
  std::string out;
  FormatGccExprWithExactBrackets(pattern, &out);
  if (!notes.empty()) {
    out.push_back(' ');
    FormatGccExprWithExactBrackets(BuildRegNotesChainExpr(notes), &out);
  }
  return CanonicalizeRtlPattern(out);
}

VirtualRegsOffsets ComputeVirtualRegsOffsets(const RtlSidebandState& sideband,
                                             const CombineTargetConfig& cfg) {
  // `config/mips/mips.h:1649-1651, 2061`: `MIPS_STACK_ALIGN(UNITS_PER_WORD)` is
  // `8` for both 32-bit (`UNITS_PER_WORD == 4`) and 64-bit (`UNITS_PER_WORD == 8`).
  const int64_t abicalls_slot = cfg.target_abicalls ? 8 : 0;
  const int64_t raw_var_offset = static_cast<int64_t>(sideband.outgoing_args_size) + abicalls_slot;
  const int clamped_var_offset = static_cast<int>(std::clamp<int64_t>(
      raw_var_offset, std::numeric_limits<int>::min(), std::numeric_limits<int>::max()));
  return VirtualRegsOffsets{
      .pmode = cfg.Pmode(),
      .in_arg_offset = 0,
      .var_offset = clamped_var_offset,
      .dynamic_offset = sideband.outgoing_args_size,
      .out_arg_offset = 0,
  };
}

RtlExpr PlusConstant(const RtlExpr& x_in, int64_t delta) {
  const HostWideInt c = Wrap32(delta);
  if (c == 0) {
    return x_in;
  }
  RtlExpr x = x_in;
  bool all_constant = false;
  while (true) {
    const RtlMachineMode mode = x.mode;
    switch (x.op) {
      case RtlOp::kConstInt:
        return RtlExpr::MakeConstInt(AddWrap32(x.int_val, c));

      case RtlOp::kConstDouble: {
        // Verbatim `explow.c:61-72` + `varasm.c:1857-1958` (`immed_double_const(..., VOIDmode)`).
        const uint64_t a =
            (static_cast<uint64_t>(static_cast<UHostWideInt>(Wrap32(x.int_val_high))) << 32) |
            static_cast<UHostWideInt>(Wrap32(x.int_val));
        const uint64_t b = static_cast<uint64_t>(static_cast<int64_t>(c));
        const uint64_t sum = a + b;
        const HostWideInt lv = static_cast<HostWideInt>(static_cast<UHostWideInt>(sum));
        const HostWideInt hv = static_cast<HostWideInt>(static_cast<UHostWideInt>(sum >> 32));
        RtlExpr out;
        out.op = RtlOp::kConstDouble;
        out.mode = RtlMachineMode::kNone;
        out.children.push_back(RtlExpr::MakeConstInt(0));
        out.int_val = lv;
        out.int_val_high = hv;
        out.extra_ints = {lv, hv};
        return out;
      }

      case RtlOp::kConst:
        if (!x.children.empty()) {
          RtlExpr inner = std::move(x.children[0]);
          x = std::move(inner);
          all_constant = true;
          continue;
        }
        break;

      case RtlOp::kSymbolRef:
      case RtlOp::kLabelRef:
        all_constant = true;
        break;

      case RtlOp::kPlus:
        if (x.children.size() == 2) {
          if (x.children[1].op == RtlOp::kConstInt) {
            return PlusConstant(x.children[0], AddWrap32(c, x.children[1].int_val));
          }
          if (IsConstantP(x.children[0])) {
            return RtlExpr::MakeBinary(RtlOp::kPlus, mode, PlusConstant(x.children[0], c),
                                       x.children[1]);
          }
          if (IsConstantP(x.children[1])) {
            return RtlExpr::MakeBinary(RtlOp::kPlus, mode, x.children[0],
                                       PlusConstant(x.children[1], c));
          }
        }
        break;

      default:
        break;
    }

    // Verbatim `explow.c:55, 125, 130`: preserve `GET_MODE(x)` (`VOIDmode` on
    // `LABEL_REF` stays `VOIDmode`/`kNone`).
    x = RtlExpr::MakeBinary(RtlOp::kPlus, mode, std::move(x), RtlExpr::MakeConstInt(c));
    if (all_constant) {
      return RtlExpr::MakeUnary(RtlOp::kConst, mode, std::move(x));
    }
    return x;
  }
}

VirtualRegsPassResult RunInstantiateVirtualRegsPass(const RtlControlFlowGraph& pre_cfg,
                                                    const CompilationProfile& profile,
                                                    std::string_view function_name) {
  VirtualRegsPassResult result;
  result.post_cfg = pre_cfg;
  result.emitted_insns_per_block.assign(pre_cfg.rpo_blocks.size(), 0);
  if (pre_cfg.rpo_blocks.empty()) {
    return result;
  }

  CombineTargetConfig cfg = CombineTargetConfig::FromProfile(profile);
  const VirtualRegsOffsets offsets = ComputeVirtualRegsOffsets(pre_cfg.sideband, cfg);
  absl::btree_set<int> ptr_regnos;
  const int init_next_regno = ComputeInitialNextRegno(pre_cfg, &ptr_regnos);
  const std::string resolved_fn_name =
      function_name.empty() ? std::string("harness_func") : std::string(function_name);

  VirtualRegsSimulator sim(cfg, offsets, init_next_regno, resolved_fn_name);

  for (size_t b = 0; b < pre_cfg.rpo_blocks.size(); ++b) {
    const RtlBasicBlock& pre_blk = pre_cfg.rpo_blocks[b];
    RtlBasicBlock& post_blk = result.post_cfg.rpo_blocks[b];
    post_blk.instructions.clear();
    post_blk.rtl_insns.clear();
    size_t extra_emitted = 0;

    for (size_t k = 0; k < pre_blk.instructions.size(); ++k) {
      const bool has_rtl_insn = k < pre_blk.rtl_insns.size();
      const bool is_loop_note = (has_rtl_insn && pre_blk.rtl_insns[k].loop_note_kind.has_value()) ||
                                ParseRtlLoopNoteKind(pre_blk.instructions[k]).has_value();
      if (is_loop_note) {
        if (has_rtl_insn) {
          post_blk.AddInsn(pre_blk.rtl_insns[k]);
        } else {
          post_blk.AddPatternOnly(pre_blk.instructions[k]);
        }
        continue;
      }

      absl::StatusOr<RtlPatternAndNotes> pn = ParsePatternAndNotes(pre_blk.instructions[k]);
      if (!pn.ok()) {
        result.ok = false;
        result.error_detail =
            absl::StrFormat("Block %zu insn %zu parse failure: %s", b, k, pn.status().message());
        return result;
      }
      if (!pn->has_explicit_call_fusage && has_rtl_insn &&
          pre_blk.rtl_insns[k].has_explicit_call_fusage) {
        pn->has_explicit_call_fusage = true;
        pn->call_fusage = pre_blk.rtl_insns[k].call_fusage;
      }

      const bool is_call = pn->pattern.IsCallPattern();
      std::vector<EmittedInsn> before_insns;
      sim.InstantiatePattern(&pn->pattern, &before_insns);
      if (!sim.Ok()) {
        result.ok = false;
        result.error_detail = absl::StrFormat("Block %zu insn %zu: %s", b, k, sim.ErrorDetail());
        return result;
      }
      for (const EmittedInsn& extra : before_insns) {
        post_blk.AddInsn(FormatEmittedInsn(extra));
        ++extra_emitted;
      }

      sim.InstantiateRegNotes(&pn->reg_notes);
      if (!sim.Ok()) {
        result.ok = false;
        result.error_detail =
            absl::StrFormat("Block %zu insn %zu REG_NOTES: %s", b, k, sim.ErrorDetail());
        return result;
      }

      RtlInsn out_insn = has_rtl_insn ? pre_blk.rtl_insns[k] : RtlInsn{};
      if (is_call) {
        // Mirrors `gcc_context.cc:4666, 4700`: `CALL_INSN` omits `REG_NOTES`
        // while preserving `call_fusage` verbatim.
        out_insn.canonical_pattern = CanonicalizeRtlPattern(pn->pattern.ToGccPrintRtlString());
        out_insn.has_explicit_call_fusage = true;
        out_insn.call_fusage = std::move(pn->call_fusage);
      } else {
        out_insn.canonical_pattern = FormatPatternAndNotesExact(pn->pattern, pn->reg_notes);
      }
      post_blk.AddInsn(std::move(out_insn));
    }
    result.emitted_insns_per_block[b] = extra_emitted;
  }

  if (!sim.FunctionStartInsns().empty() && !result.post_cfg.rpo_blocks.empty()) {
    if (result.post_cfg.rpo_blocks[0].has_label) {
      // Mirrors `config/mips/mips.c:890` (`emit_insn_after(seq, get_insns())`):
      // emits before `CODE_LABEL L0` of block 0, forming a new unlabeled entry
      // block 0 that falls through to shifted block 1.
      for (size_t b = 0; b < result.post_cfg.rpo_blocks.size(); ++b) {
        RtlBasicBlock& blk = result.post_cfg.rpo_blocks[b];
        blk.id = static_cast<uint32_t>(b + 1);
        for (size_t& succ : blk.successors) {
          ++succ;
        }
        for (size_t& pred : blk.predecessors) {
          ++pred;
        }
        for (size_t& target : blk.addr_vec_targets) {
          ++target;
        }
      }
      result.post_cfg.rpo_blocks[0].predecessors.insert(
          result.post_cfg.rpo_blocks[0].predecessors.begin(), 0);
      RtlBasicBlock new_entry;
      new_entry.id = 0;
      new_entry.has_label = false;
      new_entry.successors = {1};
      for (const EmittedInsn& fn_insn : sim.FunctionStartInsns()) {
        new_entry.AddInsn(FormatEmittedInsn(fn_insn));
      }
      result.post_cfg.rpo_blocks.insert(result.post_cfg.rpo_blocks.begin(), std::move(new_entry));
      result.emitted_insns_per_block.insert(result.emitted_insns_per_block.begin(),
                                            sim.FunctionStartInsns().size());
    } else {
      RtlBasicBlock& entry = result.post_cfg.rpo_blocks[0];
      std::vector<RtlInsn> prepended;
      prepended.reserve(sim.FunctionStartInsns().size() + entry.rtl_insns.size());
      for (const EmittedInsn& fn_insn : sim.FunctionStartInsns()) {
        prepended.push_back(FormatEmittedInsn(fn_insn));
      }
      for (RtlInsn& orig : entry.rtl_insns) {
        prepended.push_back(std::move(orig));
      }
      entry.instructions.clear();
      entry.rtl_insns.clear();
      for (RtlInsn& insn : prepended) {
        entry.AddInsn(std::move(insn));
      }
      result.emitted_insns_per_block[0] += sim.FunctionStartInsns().size();
    }
  }

  result.post_cfg.sideband.max_regno = sim.NextRegno();
  result.post_cfg.sideband.pointer_regnos.assign(ptr_regnos.begin(), ptr_regnos.end());
  return result;
}

VirtualRegsReplayResult VerifyInstantiateVirtualRegsReplay(
    const RtlControlFlowGraph& pre_cfg, const RtlControlFlowGraph& expected_post_cfg,
    const CompilationProfile& profile, std::string_view function_name) {
  VirtualRegsReplayResult out;
  const VirtualRegsPassResult pass_res =
      RunInstantiateVirtualRegsPass(pre_cfg, profile, function_name);
  if (!pass_res.ok) {
    out.exact_match = false;
    out.first_diff_detail = pass_res.error_detail;
    return out;
  }

  const RtlCfgPassComparison cmp = pass_res.post_cfg.CompareAgainst(expected_post_cfg);
  out.exact_match = cmp.MatchesExactly();
  out.pointer_regnos_match = cmp.pointer_regnos_match;
  out.first_diff_detail = cmp.mismatch_detail;
  if (out.exact_match) {
    return out;
  }
  if (pass_res.post_cfg.rpo_blocks.size() == expected_post_cfg.rpo_blocks.size()) {
    for (size_t b = 0; b < pass_res.post_cfg.rpo_blocks.size(); ++b) {
      const RtlBasicBlock& act = pass_res.post_cfg.rpo_blocks[b];
      const RtlBasicBlock& exp = expected_post_cfg.rpo_blocks[b];
      bool blk_ok =
          (act.successors == exp.successors && act.instructions.size() == exp.instructions.size() &&
           act.LoopNotes() == exp.LoopNotes());
      if (blk_ok) {
        for (size_t k = 0; k < act.instructions.size(); ++k) {
          if (CanonicalizeRtlPattern(act.instructions[k]) !=
              CanonicalizeRtlPattern(exp.instructions[k])) {
            blk_ok = false;
            break;
          }
          if (ExtractEffectiveLoopNoteKind(act, k) != ExtractEffectiveLoopNoteKind(exp, k)) {
            blk_ok = false;
            break;
          }
          if (ExtractEffectiveCallFusage(act, k) != ExtractEffectiveCallFusage(exp, k)) {
            blk_ok = false;
            break;
          }
        }
      }
      if (!blk_ok) {
        out.mismatched_blocks.insert(b);
      }
    }
  }
  return out;
}

}  // namespace rom_nom_nom::lifter::virtual_regs_model
