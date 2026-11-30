#ifndef LIFTER_MIPS_MULTI_INSN_IDIOMS_H_
#define LIFTER_MIPS_MULTI_INSN_IDIOMS_H_

#include "core/rtl_cfg.h"
#include "lifter/mips_idiom_utils.h"

namespace rom_nom_nom::lifter {

// Stage-0 `.12.dbr` wrapper around `RestoreNoConflictExtendClobbersWithTailCheck`
// that additionally checks whether a trailing `(sequence ...)` or
// `epilogue_delay_pattern` consumes the `DImode` pair once unpacked and folded.
void RestoreStage0DbrNoConflictExtendClobbers(RtlControlFlowGraph* cfg, bool gp64, bool fp64,
                                              bool runs_sched2 = false,
                                              const CompilationProfile* profile = nullptr);

}  // namespace rom_nom_nom::lifter

#endif  // LIFTER_MIPS_MULTI_INSN_IDIOMS_H_
