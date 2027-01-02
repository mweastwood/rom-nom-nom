#ifndef ROM_NOM_NOM_LIFTER_EXPAND_FUNCTION_END_MODEL_H_
#define ROM_NOM_NOM_LIFTER_EXPAND_FUNCTION_END_MODEL_H_

#include <cstddef>
#include <string>
#include <vector>

#include "absl/container/btree_set.h"
#include "absl/types/span.h"
#include "core/c_ast.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "lifter/combine_model.h"

namespace rom_nom_nom::lifter::expand_function_end_model {

// Target and optimization flags governing GCC 2.7.2 `function.c:assign_parms`,
// `function.c:aggregate_value_p`, `stor-layout.c:layout_type`, and
// `function.c:expand_function_end` on MIPS.
struct ExpandFunctionEndTargetConfig {
  combine_model::CombineTargetConfig combine_cfg;
  bool obey_regdecls = false;
  bool flag_pcc_struct_return = true;
  bool flag_pack_struct = false;
  bool flag_float_store = false;
  bool target_int64 = false;
  bool target_name_regs = false;

  int BitsPerUnit() const { return 8; }
  int UnitsPerWord() const { return combine_cfg.UnitsPerWord(); }
  int BitsPerWord() const { return combine_cfg.BitsPerWord(); }
  int IntSizeBits() const { return target_int64 ? 64 : 32; }
  int PointerSizeBits() const { return combine_cfg.target_long64 ? 64 : 32; }
  int PointerBoundaryBits() const { return combine_cfg.target_long64 ? 64 : 32; }
  int EmptyFieldBoundaryBits() const { return combine_cfg.target_long64 ? 64 : 32; }
  int ParmBoundaryBits() const { return combine_cfg.target_64bit ? 64 : 32; }
  RtlMachineMode IntMode() const {
    return target_int64 ? RtlMachineMode::kDi : RtlMachineMode::kSi;
  }
  RtlMachineMode WordMode() const {
    return combine_cfg.target_64bit ? RtlMachineMode::kDi : RtlMachineMode::kSi;
  }
  RtlMachineMode Pmode() const { return combine_cfg.Pmode(); }

  static ExpandFunctionEndTargetConfig FromProfile(const CompilationProfile& profile);
};

// Pseudo-register slot allocated by `function.c:assign_parms` before
// `max_parm_reg = max_reg_num()` (`function.c:3912`).
struct AssignParmsPseudoSlot {
  int regno = kMipsFirstUserPseudoRegister;
  RtlMachineMode mode = RtlMachineMode::kSi;
  bool user_var = false;

  bool operator==(const AssignParmsPseudoSlot& other) const = default;
};

struct ExpandFunctionEndPassResult {
  RtlControlFlowGraph post_cfg;
  bool ok = true;
  std::string error_detail;
  bool returns_struct = false;
  int max_parm_reg = kMipsFirstUserPseudoRegister;
  int obey_regdecls_use_count = 0;
};

struct ExpandFunctionEndReplayResult {
  bool exact_match = false;
  absl::btree_set<size_t> mismatched_blocks;
  bool pointer_regnos_match = true;
  std::string first_diff_detail;
};

// Mirrors GCC 2.7.2 `function.c:3120-3144` (`aggregate_value_p`),
// `stor-layout.c:134-160, 208-285, 300-648, 741-925, 986-991`,
// `c-decl.c:5464-5615`, and `config/mips/mips.h:992-1109, 1937-1938`.
bool AggregateValueP(const CType& return_type, const ExpandFunctionEndTargetConfig& cfg);

// Computes the exact pseudo-register slots `[72, max_parm_reg)` allocated by
// `function.c:assign_parms` when `obey_regdecls == 1` (`-O0`) that
// `function.c:5320-5324` emits `(use regno_reg_rtx[i])` instructions for.
// Returns an empty vector when `!cfg.obey_regdecls`.
std::vector<AssignParmsPseudoSlot> ComputeAssignParmsObeyRegdeclsSlots(
    const FunctionDeclaration& func_decl, const ExpandFunctionEndTargetConfig& cfg);

// Deterministically models `BeginFunctionFromAst` +
// `MaterializeFromCfg(body_cfg, /*reset_function=*/false)` +
// `SyncReturnLabelFromMaterializedCfg()` +
// `function.c:expand_function_end(filename, line, /*end_bindings=*/0)` +
// `DematerializeToCfg(..., RtlPassKind::kRtl)`.
ExpandFunctionEndPassResult RunExpandFunctionEndPass(const RtlControlFlowGraph& body_cfg,
                                                     const FunctionDeclaration& func_decl,
                                                     const CompilationProfile& profile = {},
                                                     absl::Span<const int> save_expr_regnos = {},
                                                     size_t save_expr_birth_insn_index = 0);

// Runs `RunExpandFunctionEndPass` and verifies exact structural and RTL parity
// against `expected_post_cfg` (checking `CompareAgainst().MatchesExactly()` as
// well as per-block `has_label`, `has_trailing_barrier`, and `addr_vec_targets`).
ExpandFunctionEndReplayResult VerifyExpandFunctionEndReplay(
    const RtlControlFlowGraph& body_cfg, const FunctionDeclaration& func_decl,
    const RtlControlFlowGraph& expected_post_cfg, const CompilationProfile& profile = {},
    absl::Span<const int> save_expr_regnos = {}, size_t save_expr_birth_insn_index = 0);

}  // namespace rom_nom_nom::lifter::expand_function_end_model

#endif  // ROM_NOM_NOM_LIFTER_EXPAND_FUNCTION_END_MODEL_H_
