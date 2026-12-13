#include "lifter/rtl_cfg_utils.h"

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
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"

namespace rom_nom_nom::lifter {

bool IsValidRtlExprSubtree(const RtlExpr& root) {
  if (root.op == RtlOp::kReturn) {
    return false;
  }
  bool valid = true;
  root.Visit([&valid](const RtlExpr& node) {
    if (!valid) {
      return;
    }
    if (node.op == RtlOp::kUnknown) {
      valid = false;
      return;
    }
    for (const RtlExpr& child : node.children) {
      if (child.op == RtlOp::kReturn && node.op != RtlOp::kParallel) {
        valid = false;
        return;
      }
    }
    if (node.op == RtlOp::kSequence) {
      if (!node.bracketed_children || node.children.size() < 2) {
        valid = false;
        return;
      }
      for (const RtlExpr& child : node.children) {
        if ((child.op != RtlOp::kInsn && child.op != RtlOp::kJumpInsn &&
             child.op != RtlOp::kCallInsn) ||
            child.children.empty()) {
          valid = false;
          return;
        }
      }
    }
  });
  return valid;
}

bool IsValidRtlPatternSexpr(std::string_view sexpr) {
  auto parsed = ParsePatternAndNotes(sexpr);
  if (!parsed.ok()) {
    return false;
  }
  if (!IsValidRtlExprSubtree(parsed->pattern)) {
    return false;
  }
  for (const RtlRegNote& note : parsed->reg_notes) {
    if (!IsValidRtlExprSubtree(note.datum)) {
      return false;
    }
  }
  return true;
}

bool IsValidCfg(const RtlControlFlowGraph& cfg, CfgEmptyBlockPolicy empty_policy) {
  if (cfg.rpo_blocks.empty()) {
    return false;
  }
  const size_t num_blocks = cfg.rpo_blocks.size();
  bool has_any_instruction = false;
  for (size_t b = 0; b < num_blocks; ++b) {
    const auto& blk = cfg.rpo_blocks[b];
    if (blk.instructions.empty()) {
      switch (empty_policy) {
        case CfgEmptyBlockPolicy::kAllowAnyEmptyBlock:
          break;
        case CfgEmptyBlockPolicy::kAllowTrailingEmptyBlock:
          if (b + 1 < num_blocks || num_blocks == 1) {
            return false;
          }
          break;
        case CfgEmptyBlockPolicy::kAllowTrailingTerminalEmptyBlockOnly: {
          const bool is_trailing_end_label_block =
              (b + 1 == num_blocks && num_blocks > 1 && blk.successors.empty() &&
               blk.addr_vec_targets.empty());
          if (!is_trailing_end_label_block) {
            return false;
          }
          break;
        }
      }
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
    for (const std::string& pat : blk.instructions) {
      if (!IsValidRtlPatternSexpr(pat)) {
        return false;
      }
      has_any_instruction = true;
    }
  }
  return has_any_instruction;
}

void RewriteJumpTargetLabelRef(RtlExpr* expr, std::string_view new_label_tok) {
  expr->Mutate([new_label_tok](RtlExpr& node) {
    if (node.op == RtlOp::kLabelRef) {
      node = RtlExpr::MakeSymbolicLabelRef(std::string(new_label_tok), node.mode);
    }
  });
}

void RestoreImplicitUnreferencedBlockLabels(RtlControlFlowGraph* cfg,
                                            bool include_unreachable_blocks) {
  if (cfg == nullptr || cfg->rpo_blocks.empty() ||
      std::any_of(cfg->rpo_blocks.begin(), cfg->rpo_blocks.end(),
                  [](const RtlBasicBlock& blk) { return blk.has_label; })) {
    return;
  }
  const auto preds = BuildPredecessors(*cfg);
  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    RtlBasicBlock& blk = cfg->rpo_blocks[b];
    if (blk.instructions.empty()) {
      blk.has_label = true;
    } else if (b == 0) {
      continue;
    } else if (include_unreachable_blocks && preds[b].empty()) {
      blk.has_label =
          std::any_of(blk.instructions.begin(), blk.instructions.end(), [](const std::string& s) {
            auto pn = ParsePatternAndNotes(s);
            return !pn.ok() || pn->pattern.op != RtlOp::kNote;
          });
    } else if (const RtlBasicBlock& prev = cfg->rpo_blocks[b - 1]; !prev.has_trailing_barrier) {
      auto last = prev.instructions.empty()
                      ? absl::StatusOr<RtlPatternAndNotes>(absl::InvalidArgumentError(""))
                      : ParsePatternAndNotes(prev.instructions.back());
      if (!last.ok() || !IsAnyJumpOrReturnTopExpr(last->pattern)) blk.has_label = true;
    }
  }
}

void SynchronizeCanonicalLabels(RtlControlFlowGraph* cfg,
                                const CanonicalLabelSyncOptions& options) {
  const size_t num_blocks = cfg->rpo_blocks.size();
  if (num_blocks == 0) {
    return;
  }
  std::vector<bool> block_needs_label(num_blocks, false);
  std::vector<bool> block_has_tablejump(num_blocks, false);
  std::vector<std::string> old_tablejump_token(num_blocks);

  for (size_t b = 0; b < num_blocks; ++b) {
    const auto& blk = cfg->rpo_blocks[b];
    if (blk.has_label) {
      block_needs_label[b] = true;
    }
    bool ends_with_uncond = false;
    if (!blk.instructions.empty()) {
      auto parsed = ParsePatternAndNotes(blk.instructions.back());
      if (parsed.ok()) {
        ends_with_uncond = IsUncondJumpOrReturnOrTableJumpTopExpr(parsed->pattern);
        const RtlExpr* tbl_expr = nullptr;
        if (IsTableJumpExpr(parsed->pattern)) {
          tbl_expr = &parsed->pattern;
        } else if (parsed->pattern.op == RtlOp::kSequence && !parsed->pattern.children.empty() &&
                   parsed->pattern.children[0].op == RtlOp::kJumpInsn &&
                   !parsed->pattern.children[0].children.empty() &&
                   IsTableJumpExpr(parsed->pattern.children[0].children[0])) {
          tbl_expr = &parsed->pattern.children[0].children[0];
        }
        if (tbl_expr != nullptr) {
          block_has_tablejump[b] = true;
          const RtlExpr& lbl_ref = tbl_expr->children[1].children[0];
          old_tablejump_token[b] = lbl_ref.str_val;
          for (size_t t : blk.addr_vec_targets) {
            if (t < num_blocks) {
              block_needs_label[t] = true;
            }
          }
        }
      }
    }
    if (blk.successors.size() >= 2 && blk.addr_vec_targets.empty()) {
      size_t target_b = blk.successors[0];
      if (target_b == b + 1) {
        target_b = blk.successors[1];
      }
      if (target_b < num_blocks) {
        block_needs_label[target_b] = true;
      }
    }
    for (size_t succ : blk.successors) {
      if (succ < num_blocks && (succ != b + 1 || ends_with_uncond)) {
        block_needs_label[succ] = true;
      }
    }
  }

  std::vector<std::string> block_label_token(num_blocks);
  absl::btree_map<std::string, std::string> tablejump_token_remap;
  size_t next_lbl_idx = 0;
  for (size_t b = 0; b < num_blocks; ++b) {
    cfg->rpo_blocks[b].has_label = block_needs_label[b];
    if (block_needs_label[b]) {
      block_label_token[b] = absl::StrCat("L", next_lbl_idx++);
    }
    if (block_has_tablejump[b]) {
      std::string new_tbl_tok = absl::StrCat("L", next_lbl_idx++);
      if (!old_tablejump_token[b].empty()) {
        tablejump_token_remap[old_tablejump_token[b]] = std::move(new_tbl_tok);
      }
    }
  }

  for (size_t b = 0; b < num_blocks; ++b) {
    auto& blk = cfg->rpo_blocks[b];
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      auto parsed = ParsePatternAndNotes(blk.instructions[i]);
      if (!parsed.ok()) {
        continue;
      }
      bool modified = false;
      if (!tablejump_token_remap.empty()) {
        auto remap_fn = [&tablejump_token_remap, &modified](RtlExpr& node) {
          if (node.op == RtlOp::kLabelRef && !node.str_val.empty()) {
            auto it = tablejump_token_remap.find(node.str_val);
            if (it != tablejump_token_remap.end() && node.str_val != it->second) {
              node = RtlExpr::MakeSymbolicLabelRef(it->second, node.mode);
              modified = true;
            }
          }
        };
        parsed->pattern.Mutate(remap_fn);
        for (RtlRegNote& note : parsed->reg_notes) {
          note.datum.Mutate(remap_fn);
        }
      }
      if (i + 1 == blk.instructions.size() && !block_has_tablejump[b] && !blk.successors.empty() &&
          IsAnyJumpOrReturnTopExpr(parsed->pattern)) {
        if (options.normalize_cond_branch_successor_order && blk.successors.size() == 2 &&
            blk.successors[0] == b + 1 && blk.successors[1] != b + 1) {
          std::swap(blk.successors[0], blk.successors[1]);
        }
        size_t target_b = blk.successors[0];
        if (blk.successors.size() >= 2 && blk.successors[0] == b + 1) {
          target_b = blk.successors[1];
        }
        if (target_b < num_blocks && !block_label_token[target_b].empty()) {
          const std::string& target_tok = block_label_token[target_b];
          if (parsed->pattern.op == RtlOp::kSequence && parsed->pattern.children.size() >= 2 &&
              parsed->pattern.children[0].op == RtlOp::kJumpInsn) {
            auto sub_or = RtlPatternAndNotes::FromSequenceSubInsn(parsed->pattern.children[0]);
            auto slot_or = RtlPatternAndNotes::FromSequenceSubInsn(parsed->pattern.children[1]);
            if (sub_or.ok() && slot_or.ok()) {
              RewriteJumpTargetLabelRef(&sub_or->pattern, target_tok);
              blk.instructions[i] =
                  RtlExpr::MakeSequence(
                      {
                          RtlExpr::MakeInsnWrapper(parsed->pattern.children[0].op,
                                                   parsed->pattern.children[0].flags, *sub_or),
                          RtlExpr::MakeInsnWrapper(RtlOp::kInsn, parsed->pattern.children[1].flags,
                                                   *slot_or),
                      })
                      .ToGccPrintRtlString();
              continue;
            }
          } else {
            RewriteJumpTargetLabelRef(&parsed->pattern, target_tok);
            modified = true;
          }
        }
      }
      if (modified) {
        if (parsed->pattern.op == RtlOp::kSequence && parsed->pattern.children.size() == 2) {
          auto sub_or = RtlPatternAndNotes::FromSequenceSubInsn(parsed->pattern.children[0]);
          auto slot_or = RtlPatternAndNotes::FromSequenceSubInsn(parsed->pattern.children[1]);
          if (sub_or.ok() && slot_or.ok()) {
            blk.instructions[i] =
                RtlExpr::MakeSequence(
                    {
                        RtlExpr::MakeInsnWrapper(parsed->pattern.children[0].op,
                                                 parsed->pattern.children[0].flags, *sub_or),
                        RtlExpr::MakeInsnWrapper(RtlOp::kInsn, parsed->pattern.children[1].flags,
                                                 *slot_or),
                    })
                    .ToGccPrintRtlString();
            continue;
          }
        }
        blk.instructions[i] = options.strip_call_fusage_on_rewrite
                                  ? FormatInsnWithoutCallFusage(*parsed)
                                  : parsed->ToGccPrintRtlString();
      }
    }
  }
}

std::vector<std::vector<size_t>> BuildPredecessors(const RtlControlFlowGraph& cfg) {
  const size_t n = cfg.rpo_blocks.size();
  std::vector<std::vector<size_t>> preds(n);
  for (size_t b = 0; b < n; ++b) {
    for (size_t succ : cfg.rpo_blocks[b].successors) {
      if (succ < n) {
        preds[succ].push_back(b);
      }
    }
    for (size_t t : cfg.rpo_blocks[b].addr_vec_targets) {
      if (t < n && std::find(preds[t].begin(), preds[t].end(), b) == preds[t].end()) {
        preds[t].push_back(b);
      }
    }
  }
  return preds;
}

BlockProvenance MakeIdentityBlockProvenance(size_t num_blocks) {
  BlockProvenance prov(num_blocks);
  for (size_t b = 0; b < num_blocks; ++b) {
    prov[b].insert(b);
  }
  return prov;
}

BlockProvenance ComposeBlockProvenance(const BlockProvenance& prev, const BlockProvenance& next) {
  if (prev.empty()) {
    return next;
  }
  if (next.empty()) {
    return prev;
  }
  BlockProvenance composed(next.size());
  for (size_t out_b = 0; out_b < next.size(); ++out_b) {
    for (size_t mid_b : next[out_b]) {
      if (mid_b < prev.size()) {
        composed[out_b].insert(prev[mid_b].begin(), prev[mid_b].end());
      }
    }
  }
  return composed;
}

absl::btree_set<size_t> MapBlocksForward(const absl::btree_set<size_t>& in_blocks,
                                         const BlockProvenance& out_to_in) {
  if (out_to_in.empty() || in_blocks.empty()) {
    return in_blocks;
  }
  absl::btree_set<size_t> out_blocks;
  for (size_t out_b = 0; out_b < out_to_in.size(); ++out_b) {
    for (size_t src_b : out_to_in[out_b]) {
      if (in_blocks.contains(src_b)) {
        out_blocks.insert(out_b);
        break;
      }
    }
  }
  return out_blocks;
}

void InsertBlockAt(RtlControlFlowGraph* cfg, size_t insert_idx, RtlBasicBlock new_blk,
                   BlockProvenance* provenance, const absl::btree_set<size_t>& new_block_sources) {
  cfg->rpo_blocks.insert(cfg->rpo_blocks.begin() + static_cast<ptrdiff_t>(insert_idx),
                         std::move(new_blk));
  if (provenance != nullptr && insert_idx <= provenance->size()) {
    provenance->insert(provenance->begin() + static_cast<ptrdiff_t>(insert_idx), new_block_sources);
  }
  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    if (b == insert_idx) {
      continue;
    }
    for (size_t& succ : cfg->rpo_blocks[b].successors) {
      if (succ >= insert_idx) {
        ++succ;
      }
    }
    for (size_t& t : cfg->rpo_blocks[b].addr_vec_targets) {
      if (t >= insert_idx) {
        ++t;
      }
    }
  }
}

bool IsReturnExpr(const RtlExpr& expr) {
  return expr.op == RtlOp::kParallel && !expr.children.empty() &&
         expr.children[0].op == RtlOp::kReturn;
}

bool IsSimpleUncondJumpExpr(const RtlExpr& expr) {
  return expr.IsSet() && expr.SetDest().op == RtlOp::kPc && expr.SetSrc().op == RtlOp::kLabelRef;
}

bool IsSimpleUncondJumpInsn(std::string_view pat) {
  auto parsed = ParsePatternAndNotes(pat);
  return parsed.ok() && IsSimpleUncondJumpExpr(parsed->pattern);
}

bool IsTableJumpExpr(const RtlExpr& expr) {
  return expr.op == RtlOp::kParallel && expr.children.size() >= 2 && expr.children[0].IsSet() &&
         expr.children[0].SetDest().op == RtlOp::kPc && expr.children[0].SetSrc().IsReg() &&
         expr.children[1].op == RtlOp::kUse && !expr.children[1].children.empty() &&
         expr.children[1].children[0].op == RtlOp::kLabelRef;
}

const RtlExpr* GetCondJumpIfThenElse(const RtlExpr& expr) {
  const RtlExpr* set_expr = nullptr;
  if (expr.IsSet()) {
    set_expr = &expr;
  } else if (expr.op == RtlOp::kParallel && !expr.children.empty() && expr.children[0].IsSet()) {
    set_expr = &expr.children[0];
  }
  if (set_expr == nullptr || set_expr->SetDest().op != RtlOp::kPc) {
    return nullptr;
  }
  const RtlExpr& src = set_expr->SetSrc();
  if (src.op != RtlOp::kIfThenElse || src.children.size() != 3) {
    return nullptr;
  }
  return &src;
}

RtlExpr* GetMutableCondJumpIfThenElse(RtlExpr* expr) {
  RtlExpr* set_expr = nullptr;
  if (expr->IsSet()) {
    set_expr = expr;
  } else if (expr->op == RtlOp::kParallel && !expr->children.empty() && expr->children[0].IsSet()) {
    set_expr = &expr->children[0];
  }
  if (set_expr == nullptr || set_expr->SetDest().op != RtlOp::kPc) {
    return nullptr;
  }
  RtlExpr& src = set_expr->MutableSetSrc();
  if (src.op != RtlOp::kIfThenElse || src.children.size() != 3) {
    return nullptr;
  }
  return &src;
}

bool IsCondJumpExpr(const RtlExpr& expr) {
  const RtlExpr* ite = GetCondJumpIfThenElse(expr);
  if (ite == nullptr || !ite->children[0].IsComparison()) {
    return false;
  }
  const RtlExpr& arm1 = ite->children[1];
  const RtlExpr& arm2 = ite->children[2];
  return (arm1.op == RtlOp::kLabelRef && arm2.op == RtlOp::kPc) ||
         (arm1.op == RtlOp::kPc && arm2.op == RtlOp::kLabelRef);
}

RtlOp ReverseComparisonOp(RtlOp op) {
  switch (op) {
    case RtlOp::kEq:
      return RtlOp::kNe;
    case RtlOp::kNe:
      return RtlOp::kEq;
    case RtlOp::kLt:
      return RtlOp::kGe;
    case RtlOp::kGe:
      return RtlOp::kLt;
    case RtlOp::kLe:
      return RtlOp::kGt;
    case RtlOp::kGt:
      return RtlOp::kLe;
    case RtlOp::kLtu:
      return RtlOp::kGeu;
    case RtlOp::kGeu:
      return RtlOp::kLtu;
    case RtlOp::kLeu:
      return RtlOp::kGtu;
    case RtlOp::kGtu:
      return RtlOp::kLeu;
    default:
      return RtlOp::kUnknown;
  }
}

bool TryInvertCondJumpExpr(RtlExpr* jump_pat) {
  RtlExpr* ite = GetMutableCondJumpIfThenElse(jump_pat);
  if (ite == nullptr || !ite->children[0].IsComparison()) {
    return false;
  }
  const RtlOp rev = ReverseComparisonOp(ite->children[0].op);
  if (rev == RtlOp::kUnknown) {
    return false;
  }
  ite->children[0].op = rev;
  return true;
}

bool IsAnyJumpOrReturnTopExpr(const RtlExpr& expr) {
  if (expr.op == RtlOp::kSequence && !expr.children.empty()) {
    return expr.children[0].op == RtlOp::kJumpInsn;
  }
  if (expr.op == RtlOp::kParallel && !expr.children.empty()) {
    const RtlExpr& first = expr.children[0];
    if (first.op == RtlOp::kReturn || (first.IsSet() && first.SetDest().op == RtlOp::kPc)) {
      return true;
    }
  }
  return IsReturnExpr(expr) || IsSimpleUncondJumpExpr(expr) || IsCondJumpExpr(expr) ||
         IsTableJumpExpr(expr) || (expr.IsSet() && expr.SetDest().op == RtlOp::kPc);
}

bool IsUncondJumpOrReturnOrTableJumpTopExpr(const RtlExpr& expr) {
  if (expr.op == RtlOp::kSequence && !expr.children.empty()) {
    if (expr.children[0].op != RtlOp::kJumpInsn || expr.children[0].children.empty()) {
      return false;
    }
    const RtlExpr& inner = expr.children[0].children[0];
    return IsReturnExpr(inner) || IsSimpleUncondJumpExpr(inner) || IsTableJumpExpr(inner);
  }
  return IsReturnExpr(expr) || IsSimpleUncondJumpExpr(expr) || IsTableJumpExpr(expr);
}

bool IsEpilogueOrControlTopExpr(const RtlExpr& expr) {
  return expr.op == RtlOp::kUse || expr.op == RtlOp::kClobber || IsAnyJumpOrReturnTopExpr(expr);
}

bool IsLoopHeaderNote(const RtlExpr& pat) {
  if (pat.op != RtlOp::kNote) {
    return false;
  }
  for (const auto& item : pat.generic_items) {
    if (item.text == "NOTE_INSN_LOOP_CONT" || item.text == "NOTE_INSN_LOOP_VTOP") {
      return true;
    }
  }
  return pat.str_val == "NOTE_INSN_LOOP_CONT" || pat.str_val == "NOTE_INSN_LOOP_VTOP";
}

RtlExpr MakeGccHardReg(RtlMachineMode mode, int regno, RtlFlags flags) {
  RtlExpr reg = RtlExpr::MakeReg(mode, regno, flags);
  if (regno == 30) {
    reg.str_val = "$fp";
  }
  return reg;
}

std::string FormatInsnWithoutCallFusage(const RtlPatternAndNotes& pn) {
  return FormatGccPrintRtlPatternAndNotes(pn.pattern, pn.reg_notes, pn.bracketed_notes,
                                          /*call_fusage=*/{});
}

int TrueRegnum(const RtlExpr& expr) {
  if (expr.op == RtlOp::kReg) {
    return expr.RegNo();
  }
  if (expr.op == RtlOp::kSubreg && !expr.children.empty()) {
    const int base = TrueRegnum(expr.children[0]);
    if (base >= 0) {
      return base + static_cast<int>(expr.int_val);
    }
  }
  return -1;
}

bool ContainsCallInExpr(const RtlExpr& expr) {
  bool found = false;
  expr.Visit([&found](const RtlExpr& node) {
    if (node.op == RtlOp::kCall) {
      found = true;
    }
  });
  return found;
}

bool IsMipsO32CallArgReg(int regno) {
  return (regno >= 4 && regno <= 7) || (regno >= 44 && regno <= 47);
}

bool SubtreeReferencesHardReg(const RtlExpr& node, int regno) {
  if (node.IsSubreg() && !node.children.empty() && node.children[0].IsReg()) {
    if (!node.children[0].IsHardReg()) {
      return node.children[0].RegNo() == regno;
    }
    const int r = node.children[0].RegNo() + static_cast<int>(node.int_val);
    const int n = (node.mode == RtlMachineMode::kDi || node.mode == RtlMachineMode::kDf) ? 2 : 1;
    return regno >= r && regno < r + n;
  }
  if (node.IsReg()) {
    const int r = node.RegNo();
    const int n =
        (node.IsHardReg() && (node.mode == RtlMachineMode::kDi || node.mode == RtlMachineMode::kDf))
            ? 2
            : 1;
    return regno >= r && regno < r + n;
  }
  for (const RtlExpr& child : node.children) {
    if (SubtreeReferencesHardReg(child, regno)) {
      return true;
    }
  }
  return false;
}

void CollectDefinedRegs(const RtlExpr& expr, std::vector<int>* out) {
  expr.Visit([out](const RtlExpr& node) {
    if (node.IsSet() || node.op == RtlOp::kClobber) {
      const RtlExpr& dst = node.children[0];
      if (dst.IsReg()) {
        const int r = dst.RegNo();
        out->push_back(r);
        if (dst.mode == RtlMachineMode::kDi || dst.mode == RtlMachineMode::kDf) {
          out->push_back(r + 1);
        }
      } else if (dst.IsSubreg() && !dst.children.empty() && dst.children[0].IsReg()) {
        out->push_back(dst.children[0].RegNo() + static_cast<int>(dst.int_val));
      }
    }
  });
}

bool ExprReferencesRegInSrcOrMem(const RtlExpr& expr, int regno) {
  if (expr.op == RtlOp::kClobber) {
    return !expr.children.empty() && expr.children[0].IsMem() &&
           SubtreeReferencesHardReg(expr.children[0], regno);
  }
  if (expr.IsSet()) {
    if (SubtreeReferencesHardReg(expr.SetSrc(), regno)) {
      return true;
    }
    if (expr.SetDest().IsMem() && SubtreeReferencesHardReg(expr.SetDest(), regno)) {
      return true;
    }
    return false;
  }
  if (expr.op == RtlOp::kParallel) {
    for (const RtlExpr& child : expr.children) {
      if (ExprReferencesRegInSrcOrMem(child, regno)) {
        return true;
      }
    }
    return false;
  }
  return SubtreeReferencesHardReg(expr, regno);
}

bool ExprHasMem(const RtlExpr& expr) {
  bool has_mem = false;
  expr.Visit([&has_mem](const RtlExpr& node) {
    if (node.IsMem()) {
      has_mem = true;
    }
  });
  return has_mem;
}

bool ExpressionsConflict(const RtlExpr& a, const RtlExpr& b) {
  std::vector<int> a_defs;
  CollectDefinedRegs(a, &a_defs);
  for (int r : a_defs) {
    if (SubtreeReferencesHardReg(b, r)) {
      return true;
    }
  }
  std::vector<int> b_defs;
  CollectDefinedRegs(b, &b_defs);
  for (int r : b_defs) {
    if (SubtreeReferencesHardReg(a, r)) {
      return true;
    }
  }
  return false;
}

bool IsPrologueStackRegSave(const RtlExpr& expr, int* out_saved_reg, int64_t* out_sp_off) {
  if (!expr.IsSet() || expr.SetDest().op != RtlOp::kMem || expr.SetDest().children.size() != 1 ||
      expr.SetSrc().op != RtlOp::kReg) {
    return false;
  }
  const RtlExpr& addr = expr.SetDest().children[0];
  int64_t off = 0;
  if (addr.op == RtlOp::kReg && addr.RegNo() == 29) {
    off = 0;
  } else if (addr.op == RtlOp::kPlus && addr.children.size() == 2 &&
             addr.children[0].op == RtlOp::kReg && addr.children[0].RegNo() == 29 &&
             addr.children[1].op == RtlOp::kConstInt) {
    off = addr.children[1].int_val;
  } else {
    return false;
  }
  *out_saved_reg = expr.SetSrc().RegNo();
  *out_sp_off = off;
  return *out_saved_reg >= 0;
}

bool HasRegDeadForRegno(const RtlPatternAndNotes& parsed, int regno) {
  for (const RtlRegNote& note : parsed.reg_notes) {
    if (note.kind == RtlMachineMode::kRegDead && note.datum.op == RtlOp::kReg &&
        note.datum.RegNo() == regno) {
      return true;
    }
  }
  return false;
}

std::optional<size_t> FindPostClobberDiSubregConsumerIndex(const RtlBasicBlock& blk,
                                                           const RtlExpr& slot_pat) {
  if (!slot_pat.IsSet() || ExprHasMem(slot_pat)) {
    return std::nullopt;
  }
  const RtlExpr& dst = slot_pat.SetDest();
  if (!dst.IsSubreg() || dst.mode != RtlMachineMode::kSi || dst.children.empty() ||
      !dst.children[0].IsReg() || dst.children[0].mode != RtlMachineMode::kDi) {
    return std::nullopt;
  }
  const int di_base = dst.children[0].RegNo();
  const int word_idx = static_cast<int>(dst.int_val);
  if (di_base < 0 || (word_idx != 0 && word_idx != 1)) {
    return std::nullopt;
  }
  const int target_word = di_base + word_idx;

  std::vector<int> src_regs;
  slot_pat.SetSrc().Visit([&src_regs](const RtlExpr& node) {
    if (node.IsReg() && !node.IsArgPointerReg() && node.RegNo() >= 0) {
      const int r = node.RegNo();
      const int n = (node.mode == RtlMachineMode::kDi || node.mode == RtlMachineMode::kDf) ? 2 : 1;
      for (int k = 0; k < n; ++k) {
        src_regs.push_back(r + k);
      }
    }
  });

  bool seen_clobber = false;
  for (size_t i = 0; i < blk.instructions.size(); ++i) {
    auto parsed = ParsePatternAndNotes(blk.instructions[i]);
    if (!parsed.ok()) {
      return std::nullopt;
    }
    const RtlExpr& pat = parsed->pattern;
    if (pat.op == RtlOp::kNote || pat.op == RtlOp::kUse) {
      continue;
    }
    if (pat.op == RtlOp::kClobber) {
      if (!seen_clobber && !pat.children.empty() && pat.children[0].IsReg() &&
          pat.children[0].mode == RtlMachineMode::kDi && pat.children[0].RegNo() == di_base) {
        seen_clobber = true;
        continue;
      }
      std::vector<int> clob_defs;
      CollectDefinedRegs(pat, &clob_defs);
      for (int dr : clob_defs) {
        if (dr == target_word ||
            std::find(src_regs.begin(), src_regs.end(), dr) != src_regs.end()) {
          return std::nullopt;
        }
      }
      continue;
    }

    auto check_insn = [&](const RtlExpr& insn_pat, bool* reads_target, bool* conflicts) {
      if (ExprReferencesRegInSrcOrMem(insn_pat, target_word)) {
        *reads_target = true;
      }
      std::vector<int> defs;
      CollectDefinedRegs(insn_pat, &defs);
      for (int dr : defs) {
        if (dr == target_word ||
            std::find(src_regs.begin(), src_regs.end(), dr) != src_regs.end()) {
          *conflicts = true;
        }
      }
      // `reorg.c:1805, 3317` (`stop_search_p`): both `try_merge_delay_insns`
      // and `fill_slots_from_thread` terminate on any `CALL_INSN` (which also
      // implicitly clobbers call-used hard regs even when `src_regs.empty()`)
      // or `JUMP_INSN`.
      if (ContainsCallInExpr(insn_pat) || IsAnyJumpOrReturnTopExpr(insn_pat)) {
        *conflicts = true;
      }
    };

    bool reads_target = false;
    bool conflicts = false;
    if (pat.op == RtlOp::kSequence) {
      // A `SEQUENCE` is a `stop_search_p` boundary (`reorg.c:1805, 3317`): it
      // may be the consumer itself (`seen_clobber && reads_target`), but a
      // non-consumer `SEQUENCE` must terminate the scan.
      conflicts = true;
      for (const RtlExpr& sub : pat.children) {
        auto sp = RtlPatternAndNotes::FromSequenceSubInsn(sub);
        if (sp.ok()) {
          check_insn(sp->pattern, &reads_target, &conflicts);
        }
      }
    } else {
      check_insn(pat, &reads_target, &conflicts);
    }

    if (seen_clobber && reads_target) {
      return i;
    }
    if (reads_target || conflicts) {
      return std::nullopt;
    }
  }
  return std::nullopt;
}

bool RtlCfgsStructurallyEqual(const RtlControlFlowGraph& a, const RtlControlFlowGraph& b) {
  if (a.pass != b.pass || a.rpo_blocks.size() != b.rpo_blocks.size() ||
      a.has_explicit_trailing_void_return != b.has_explicit_trailing_void_return ||
      a.local_alloc_pseudo_reg_count != b.local_alloc_pseudo_reg_count ||
      a.global_alloc_pseudo_reg_count != b.global_alloc_pseudo_reg_count ||
      a.sideband != b.sideband) {
    return false;
  }
  for (size_t i = 0; i < a.rpo_blocks.size(); ++i) {
    const RtlBasicBlock& ba = a.rpo_blocks[i];
    const RtlBasicBlock& bb = b.rpo_blocks[i];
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
  }
  return true;
}

uint64_t FingerprintRtlCfg(const RtlControlFlowGraph& cfg, const CompilationProfile& profile,
                           uint64_t salt) {
  uint64_t h = 14695981039346656037ULL;
  auto mix = [&](uint64_t v) {
    h ^= v;
    h *= 1099511628211ULL;
  };
  auto mix_str = [&](std::string_view s) {
    mix(s.size());
    for (unsigned char c : s) {
      h ^= c;
      h *= 1099511628211ULL;
    }
  };
  mix(salt);
  mix(static_cast<uint64_t>(cfg.pass));
  mix(static_cast<uint64_t>(profile.optimize_level));
  for (const std::string& f : profile.c_flags) {
    mix_str(f);
  }
  mix(static_cast<uint64_t>(cfg.sideband.frame_pointer_needed));
  mix(cfg.rpo_blocks.size());
  for (const RtlBasicBlock& blk : cfg.rpo_blocks) {
    mix(static_cast<uint64_t>(blk.id));
    mix(static_cast<uint64_t>(blk.start_vram));
    mix(blk.instructions.size());
    for (const std::string& s : blk.instructions) {
      mix_str(s);
    }
    for (size_t succ : blk.successors) {
      mix(static_cast<uint64_t>(succ));
    }
  }
  return h;
}

}  // namespace rom_nom_nom::lifter
