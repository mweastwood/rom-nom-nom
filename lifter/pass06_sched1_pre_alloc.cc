#include "lifter/pass06_sched1_pre_alloc.h"

#include <string>
#include <vector>

#include "absl/strings/str_cat.h"
#include "core/compiler_flags.h"
#include "core/rtl_cfg.h"
#include "lifter/invert_schedule_block.h"
#include "lifter/invert_update_flow_info.h"

namespace rom_nom_nom::lifter {

RtlControlFlowGraph InvertPass06Sched1PreAllocWithChoices(const RtlControlFlowGraph& sched1_cfg_x,
                                                          const CompilationProfile& profile,
                                                          const StageAssignments& /*assignments*/,
                                                          std::vector<ChoicePoint>* /*out_choices*/,
                                                          const StageGuidance& guidance) {
  if (sched1_cfg_x.rpo_blocks.empty()) {
    return {};
  }
  std::vector<std::string> effective_flags;
  effective_flags.reserve(profile.c_flags.size() + 1);
  effective_flags.push_back(absl::StrCat("-O", profile.optimize_level));
  effective_flags.insert(effective_flags.end(), profile.c_flags.begin(), profile.c_flags.end());
  const ParsedCompilerFlags flags = ParsedCompilerFlags::Parse(effective_flags);

  RtlControlFlowGraph cfg = sched1_cfg_x;
  cfg.pass = RtlPassKind::kSched;
  // Validates structure; unschedules only when `flags.RunsSched1()` (`toplev.c:3028`).
  cfg = InvertScheduleBlockWithChoices(cfg, profile, /*assignments=*/{}, /*out_choices=*/nullptr,
                                       guidance);
  if (cfg.rpo_blocks.empty()) {
    return {};
  }
  if (flags.RunsSched1()) {
    // Exact reverse of `sched.c:4825-4854`: unschedule first, then invert
    // `try_split` + `update_flow_info` with verified `kSched1` replay and
    // restore pre-`sched1` `flow.c` liveness.
    cfg = InvertUpdateFlowInfoForSched1Replay(cfg, sched1_cfg_x, profile);
    if (cfg.rpo_blocks.empty()) {
      return {};
    }
  }
  cfg.pass = RtlPassKind::kCombine;
  return cfg;
}

RtlControlFlowGraph InvertPass06Sched1PreAlloc(const RtlControlFlowGraph& sched1_cfg_x,
                                               const CompilationProfile& profile,
                                               const StageGuidance& guidance) {
  return InvertPass06Sched1PreAllocWithChoices(sched1_cfg_x, profile, /*assignments=*/{},
                                               /*out_choices=*/nullptr, guidance);
}

}  // namespace rom_nom_nom::lifter
