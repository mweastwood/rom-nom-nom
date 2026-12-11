#ifndef ROM_NOM_NOM_LIFTER_STAGES_0_6_PIPELINE_H_
#define ROM_NOM_NOM_LIFTER_STAGES_0_6_PIPELINE_H_

#include "core/rtl_cfg.h"
#include "lifter/pipeline_search.h"

namespace rom_nom_nom::lifter {

// Builds a `PipelineSolver` wired across the production Stages 0..6 inverse
// passes (`pass00_final_and_gas` -> `pass01_dbr_schedule` ->
// `pass02_jump2_cross_jump` -> `pass03_sched2_post_reload` ->
// `pass04_greg_reload` -> `pass05_lreg_local_alloc` ->
// `pass06_sched1_pre_alloc`) using GCC 2.7.2 active-stage gating derived from
// `profile`.
PipelineSolver MakeStages0To6PipelineSolver(const CompilationProfile& profile);

}  // namespace rom_nom_nom::lifter

#endif  // ROM_NOM_NOM_LIFTER_STAGES_0_6_PIPELINE_H_
