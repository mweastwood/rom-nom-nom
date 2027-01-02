#ifndef ROM_NOM_NOM_LIFTER_VIRTUAL_REGS_MODEL_H_
#define ROM_NOM_NOM_LIFTER_VIRTUAL_REGS_MODEL_H_

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "absl/container/btree_set.h"
#include "absl/types/span.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "lifter/combine_model.h"

namespace rom_nom_nom::lifter::virtual_regs_model {

// MIPS virtual register numbers (`config/mips/mips.h:1290-1305`,
// `rtl.h:884-918`, `emit-rtl.c:3378-3405`).
inline constexpr int kVirtualIncomingArgsRegnum = 68;
inline constexpr int kVirtualStackVarsRegnum = 69;
inline constexpr int kVirtualStackDynamicRegnum = 70;
inline constexpr int kVirtualOutgoingArgsRegnum = 71;
inline constexpr int kFirstUserPseudoRegnum = 72;

// Per-function virtual-register instantiation offsets (`function.c:2456-2459`,
// `config/mips/mips.h:1293, 1649-1651, 1809, 2061, 2641`).
struct VirtualRegsOffsets {
  RtlMachineMode pmode = RtlMachineMode::kSi;
  int in_arg_offset = 0;
  int var_offset = 0;
  int dynamic_offset = 0;
  int out_arg_offset = 0;
};

struct VirtualRegsPassResult {
  RtlControlFlowGraph post_cfg;
  bool ok = true;
  std::string error_detail;
  // Number of extra helper instructions emitted before existing insns in each
  // RPO block (parallel to `post_cfg.rpo_blocks`).
  std::vector<size_t> emitted_insns_per_block;
};

struct VirtualRegsReplayResult {
  bool exact_match = false;
  absl::btree_set<size_t> mismatched_blocks;
  bool pointer_regnos_match = true;
  std::string first_diff_detail;
};

// Computes exact MIPS virtual-register offsets for `sideband` and `cfg`
// (`function.c:2456-2459`, `config/mips/mips.h:1293, 1649-1651, 1809, 2061, 2641`).
VirtualRegsOffsets ComputeVirtualRegsOffsets(const RtlSidebandState& sideband,
                                             const combine_model::CombineTargetConfig& cfg);

// Verbatim `explow.c:40-133` (`plus_constant_wide`) with exact 32-bit
// `HOST_WIDE_INT` wrap, `CONST`, `SYMBOL_REF`, `LABEL_REF`, `PLUS`, and
// `CONST_DOUBLE` handling.
RtlExpr PlusConstant(const RtlExpr& x, int64_t delta);

// Mirrors `rtlanal.c:579-610` (`single_set`) on pattern ASTs.
const RtlExpr* SingleSetOfPattern(const RtlExpr& pat);

// Recursive semantic equality mirroring `rtlanal.c:rtx_equal_p` while also
// distinguishing `arg_pointer_rtx` (`argp`) from `$0` at every AST depth.
bool StrictRtxEqualP(const RtlExpr& a, const RtlExpr& b);

// Formats a pattern and `REG_NOTES` list into canonical GCC print-rtl text,
// preserving `print-rtl.c:133-158` exact bracket spacing on `ASM_OPERANDS` and
// `UNSPEC` / `UNSPEC_VOLATILE`.
std::string FormatPatternAndNotesExact(const RtlExpr& pattern, absl::Span<const RtlRegNote> notes);

// Executes the deterministic GCC 2.7.2 `function.c:instantiate_virtual_regs`
// forward pass (`function.c:2449-2980`, `explow.c:40-133, 605-673`,
// `recog.c:108-517`, `expr.c:3686-3753`, `optabs.c:249-497, 3264`,
// `expmed.c:1898-2339`, `config/mips/mips.md`) on `pre_cfg` under `profile`.
// When `function_name` is empty, defaults to `"harness_func"`.
VirtualRegsPassResult RunInstantiateVirtualRegsPass(const RtlControlFlowGraph& pre_cfg,
                                                    const CompilationProfile& profile = {},
                                                    std::string_view function_name = "");

// Runs `RunInstantiateVirtualRegsPass(pre_cfg, profile, function_name)` and
// compares the resulting CFG bit-for-bit against `expected_post_cfg` via
// `CompareAgainst().MatchesExactly()`.
VirtualRegsReplayResult VerifyInstantiateVirtualRegsReplay(
    const RtlControlFlowGraph& pre_cfg, const RtlControlFlowGraph& expected_post_cfg,
    const CompilationProfile& profile = {}, std::string_view function_name = "");

}  // namespace rom_nom_nom::lifter::virtual_regs_model

#endif  // ROM_NOM_NOM_LIFTER_VIRTUAL_REGS_MODEL_H_
