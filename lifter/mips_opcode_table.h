#ifndef ROM_NOM_NOM_LIFTER_MIPS_OPCODE_TABLE_H_
#define ROM_NOM_NOM_LIFTER_MIPS_OPCODE_TABLE_H_

#include <cstdint>
#include <string_view>

#include "absl/types/span.h"

namespace rom_nom_nom::lifter {

// Instruction property flags matching GNU Binutils 2.6
// `include/opcode/mips.h:181-237` verbatim.
inline constexpr uint32_t kInsnWriteGprD = 0x00000001u;
inline constexpr uint32_t kInsnWriteGprT = 0x00000002u;
inline constexpr uint32_t kInsnWriteGpr31 = 0x00000004u;
inline constexpr uint32_t kInsnWriteFprD = 0x00000008u;
inline constexpr uint32_t kInsnWriteFprS = 0x00000010u;
inline constexpr uint32_t kInsnWriteFprT = 0x00000020u;
inline constexpr uint32_t kInsnReadGprS = 0x00000040u;
inline constexpr uint32_t kInsnReadGprT = 0x00000080u;
inline constexpr uint32_t kInsnReadFprS = 0x00000100u;
inline constexpr uint32_t kInsnReadFprT = 0x00000200u;
inline constexpr uint32_t kInsnReadFprR = 0x00000400u;
inline constexpr uint32_t kInsnWriteCondCode = 0x00000800u;
inline constexpr uint32_t kInsnReadCondCode = 0x00001000u;
inline constexpr uint32_t kInsnTlb = 0x00002000u;
inline constexpr uint32_t kInsnCop = 0x00004000u;
inline constexpr uint32_t kInsnLoadMemoryDelay = 0x00008000u;
inline constexpr uint32_t kInsnLoadCoprocDelay = 0x00010000u;
inline constexpr uint32_t kInsnUncondBranchDelay = 0x00020000u;
inline constexpr uint32_t kInsnCondBranchDelay = 0x00040000u;
inline constexpr uint32_t kInsnCondBranchLikely = 0x00080000u;
inline constexpr uint32_t kInsnCoprocMoveDelay = 0x00100000u;
inline constexpr uint32_t kInsnCoprocMemoryDelay = 0x00200000u;
inline constexpr uint32_t kInsnReadHi = 0x00400000u;
inline constexpr uint32_t kInsnReadLo = 0x00800000u;
inline constexpr uint32_t kInsnWriteHi = 0x01000000u;
inline constexpr uint32_t kInsnWriteLo = 0x02000000u;
inline constexpr uint32_t kInsnTrap = 0x04000000u;
inline constexpr uint32_t kInsnStoreMemory = 0x08000000u;

// Operand formatting classes for non-macro MIPS I/II/III instructions decoded
// by `InvertGasMipsIp` (`opcodes/mips-opc.c:82-693`).
enum class MipsOperandFormat : uint8_t {
  kNone,           // e.g. `nop`, `sync`, `tlbr`, `eret`, `syscall`, `break`
  kRdRtSa,         // `sll $rd,$rt,sa`
  kRdRtRs,         // `sllv $rd,$rt,$rs`
  kRdRsRt,         // `addu $rd,$rs,$rt`
  kRs,             // `jr $rs`, `jalr $rs` (`rd == 31`), `mthi $rs`, `mtlo $rs`
  kRd,             // `mfhi $rd`, `mflo $rd`
  kRdRs,           // `jalr $rd,$rs` (`rd != 31`)
  kRsRt,           // `mult $rs,$rt`, `teq $rs,$rt`
  kZeroRsRt,       // `div $0,$rs,$rt`
  kSyscallCode,    // `syscall 0x<code>`
  kBreakCode,      // `break <code>`
  kJumpTarget,     // `j 0x<target>`, `jal 0x<target>`
  kRsRtSimm,       // `beq $rs,$rt,<simm>`
  kRsSimm,         // `blez $rs,<simm>`, `bltz $rs,<simm>`, `teqi $rs,<simm>`
  kRtRsSimm,       // `addiu $rt,$rs,<simm>`
  kRtRsUimm,       // `ori $rt,$rs,0x<uimm>`
  kRtUimm,         // `lui $rt,0x<uimm>`
  kRtSimmRs,       // `lw $rt,<simm>($rs)`
  kCacheOpSimmRs,  // `cache <op>,<simm>($rs)`
  kFtSimmRs,       // `lwc1 $f<rt>,<simm>($rs)`
  kRtRd,           // `mfc0 $rt,$rd`
  kRtFs,           // `mfc1 $rt,$f<fs>`
  kSimm,           // `bc1f <simm>`
  kFdFsFt,         // `add.s $f<fd>,$f<fs>,$f<ft>`
  kFdFs,           // `mov.s $f<fd>,$f<fs>`, `cvt.d.s $f<fd>,$f<fs>`
  kFsFt,           // `c.lt.s $f<fs>,$f<ft>`
};

struct MipsOpcodeEntry {
  std::string_view mnemonic;
  MipsOperandFormat format;
  uint32_t match;
  uint32_t mask;
  uint32_t pinfo;
};

// Returns the full canonical table of MIPS I/II/III non-macro instructions
// derived verbatim from Binutils 2.6 `opcodes/mips-opc.c:82-693`.
absl::Span<const MipsOpcodeEntry> GetMipsOpcodeTable();

// Looks up the canonical `MipsOpcodeEntry` whose `(word & mask) == match`
// matches `word`, or returns `nullptr` for reserved/unimplemented encodings.
const MipsOpcodeEntry* LookupMipsOpcode(uint32_t word);

// Returns the Binutils 2.6 `include/opcode/mips.h:181-237` `pinfo` bitmask for
// `word`, or `0u` for `nop` and unrecognized encodings.
uint32_t LookupMipsInsnPinfo(uint32_t word);

}  // namespace rom_nom_nom::lifter

#endif  // ROM_NOM_NOM_LIFTER_MIPS_OPCODE_TABLE_H_
