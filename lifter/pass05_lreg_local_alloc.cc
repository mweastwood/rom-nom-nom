#include "lifter/pass05_lreg_local_alloc.h"

#include <utility>

#include "absl/status/statusor.h"
#include "core/rtl_cfg.h"
#include "lifter/invert_block_alloc.h"
#include "lifter/invert_update_equiv_regs.h"

namespace rom_nom_nom::lifter {

RtlControlFlowGraph InvertPass05LregLocalAllocWithChoices(const RtlControlFlowGraph& lreg_cfg_x,
                                                          const CompilationProfile& profile,
                                                          const StageAssignments& assignments,
                                                          std::vector<ChoicePoint>* out_choices) {
  if (lreg_cfg_x.rpo_blocks.empty()) {
    return {};
  }
  absl::StatusOr<RtlControlFlowGraph> pre_block = InvertBlockAlloc(lreg_cfg_x, profile);
  if (!pre_block.ok() || pre_block->rpo_blocks.empty()) {
    return {};
  }
  absl::StatusOr<RtlControlFlowGraph> pre_equiv =
      InvertUpdateEquivRegsWithChoices(*pre_block, profile, assignments, out_choices);
  if (!pre_equiv.ok() || pre_equiv->rpo_blocks.empty()) {
    return {};
  }
  pre_equiv->pass = RtlPassKind::kSched;
  return *std::move(pre_equiv);
}

RtlControlFlowGraph InvertPass05LregLocalAlloc(const RtlControlFlowGraph& lreg_cfg_x,
                                               const CompilationProfile& profile) {
  return InvertPass05LregLocalAllocWithChoices(lreg_cfg_x, profile, {}, /*out_choices=*/nullptr);
}

}  // namespace rom_nom_nom::lifter
