#include "lifter/pass04_greg_reload.h"

#include <utility>

#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"
#include "absl/status/statusor.h"
#include "core/rtl_cfg.h"
#include "lifter/invert_alter_reg.h"
#include "lifter/invert_global_alloc.h"
#include "lifter/invert_reload.h"

namespace rom_nom_nom::lifter {

RtlControlFlowGraph InvertPass04GregReload(const RtlControlFlowGraph& greg_cfg_x,
                                           const CompilationProfile& profile,
                                           GlobalAllocReplayReport* replay_report) {
  if (replay_report != nullptr) {
    *replay_report = {};
  }
  if (greg_cfg_x.rpo_blocks.empty()) {
    return {};
  }
  RtlControlFlowGraph pre_alter = InvertAlterReg(greg_cfg_x, profile, /*first_pseudo_regno=*/72);
  if (pre_alter.rpo_blocks.empty()) {
    return {};
  }
  absl::btree_map<int, int> restored_md_post_reload_gprs;
  absl::StatusOr<RtlControlFlowGraph> pre_reload = InvertReload(
      pre_alter, profile, replay_report != nullptr ? &restored_md_post_reload_gprs : nullptr);
  if (!pre_reload.ok() || pre_reload->rpo_blocks.empty()) {
    return {};
  }
  absl::StatusOr<RtlControlFlowGraph> pre_global =
      InvertGlobalAlloc(*pre_reload, profile, replay_report);
  if (!pre_global.ok() || pre_global->rpo_blocks.empty()) {
    return {};
  }
  if (replay_report != nullptr && replay_report->primary_mismatches == 0 &&
      !restored_md_post_reload_gprs.empty()) {
    RtlControlFlowGraph post_reload_target = *pre_reload;
    absl::btree_set<int> checked_md_pseudos;
    for (const auto& [p, gpr] : restored_md_post_reload_gprs) {
      post_reload_target.sideband.reg_renumber[p] = gpr;
      checked_md_pseudos.insert(p);
    }
    for (const RtlSpillSlotInfo& slot : pre_reload->sideband.spill_slots) {
      if (slot.recovered_pseudo_regno >= 0) {
        post_reload_target.sideband.reg_renumber.erase(slot.recovered_pseudo_regno);
      }
    }
    VerifyGlobalAllocPostReloadReplay(*pre_global, post_reload_target, profile, replay_report,
                                      &checked_md_pseudos);
  }
  pre_global->pass = RtlPassKind::kLreg;
  return *std::move(pre_global);
}

}  // namespace rom_nom_nom::lifter
