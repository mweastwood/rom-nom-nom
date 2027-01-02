#ifndef LIFTER_INVERT_FINAL_SCAN_INSN_H_
#define LIFTER_INVERT_FINAL_SCAN_INSN_H_

#include <string>
#include <string_view>

#include "absl/types/span.h"
#include "core/rtl_cfg.h"

namespace rom_nom_nom::lifter {

// Right-inverse $g_{\text{final\_scan\_insn}}$ of GCC 2.7.2's
// `final.c:final_scan_insn` (plus `mips.c` / `mips.md` instruction output
// templates).
//
// Given a single emitted MIPS assembly instruction line `asm_line_x` (or a
// 2-line `mtc1`/`l.s` + `cvt.s.w`/`cvt.d.w` `floatsisf2`/`floatsidf2` pair),
// recovers a valid canonical GCC 2.7.2 RTL instruction pattern string $y$ such
// that `final_scan_insn(EmitPattern(y)) == asm_line_x`.
//
// Returns an empty string `""` if `asm_line_x` is empty, whitespace-only, a
// comment, an assembler directive, a label definition, or an unrecognized /
// malformed MIPS instruction.
std::string InvertFinalScanInsn(std::string_view asm_line_x);

// Whole-function stream inverse of `final.c:final_scan_insn`: converts the
// pre-`final_scan_insn` assembly lines `asm_lines` (after epilogue extraction),
// `sideband`, optional resolved `.rodata`/`.rdata` switch `jump_tables`,
// optional Stage 0 `constant_pool` entries, and optional `CompilationProfile`
// into a post-`dbr_schedule` `RtlControlFlowGraph` (`RtlPassKind::kDbr`).
RtlControlFlowGraph InvertFinalScanInsnLinesToCfg(
    absl::Span<const std::string> asm_lines, const RtlSidebandState& sideband,
    absl::Span<const Stage0ResolvedJumpTable> jump_tables = {},
    absl::Span<const Stage0ConstantPoolEntry> constant_pool = {},
    const CompilationProfile* profile = nullptr);

// Reverses GCC 2.7.2 `final.c:1928-1946, 2095-2107` (`final_scan_insn` ->
// `alter_subreg`): restores narrowing `(subreg:QI/HI (reg:SI r) 0)` and
// `(subreg:SI (reg:DI base) 0/1)` read operands over the CFG. When
// `di_compare_only` is true (used after Stage 1 delay-slot unfilling re-folds
// split `!gp64` `DImode` idioms), restricts rewriting to `DImode`
// `if_then_else` / `setcc` comparison operands.
bool RestoreAlterSubregNarrowingOperandsOnCfg(RtlControlFlowGraph* cfg,
                                              const CompilationProfile& profile,
                                              bool di_compare_only = false);

}  // namespace rom_nom_nom::lifter

namespace rom_nom_nom {
using lifter::InvertFinalScanInsn;
using lifter::InvertFinalScanInsnLinesToCfg;
}  // namespace rom_nom_nom

#endif  // LIFTER_INVERT_FINAL_SCAN_INSN_H_
