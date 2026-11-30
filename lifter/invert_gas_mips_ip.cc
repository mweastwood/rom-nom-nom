#include "lifter/invert_gas_mips_ip.h"

#include <cstdint>
#include <string>

#include "absl/strings/str_format.h"
#include "lifter/mips_opcode_table.h"

namespace rom_nom_nom {

std::string InvertGasMipsIp(uint32_t word_x) {
  const lifter::MipsOpcodeEntry* entry = lifter::LookupMipsOpcode(word_x);
  if (entry == nullptr) {
    return "";
  }

  const uint32_t rs = (word_x >> 21) & 0x1fu;
  const uint32_t rt = (word_x >> 16) & 0x1fu;
  const uint32_t rd = (word_x >> 11) & 0x1fu;
  const uint32_t sa = (word_x >> 6) & 0x1fu;
  const uint16_t uimm = static_cast<uint16_t>(word_x & 0xffffu);
  const int16_t simm = static_cast<int16_t>(uimm);

  switch (entry->format) {
    case lifter::MipsOperandFormat::kNone:
      return std::string(entry->mnemonic);
    case lifter::MipsOperandFormat::kRdRtSa:
      return absl::StrFormat("%s $%u,$%u,%u", entry->mnemonic, rd, rt, sa);
    case lifter::MipsOperandFormat::kRdRtRs:
      return absl::StrFormat("%s $%u,$%u,$%u", entry->mnemonic, rd, rt, rs);
    case lifter::MipsOperandFormat::kRdRsRt:
      return absl::StrFormat("%s $%u,$%u,$%u", entry->mnemonic, rd, rs, rt);
    case lifter::MipsOperandFormat::kRs:
      return absl::StrFormat("%s $%u", entry->mnemonic, rs);
    case lifter::MipsOperandFormat::kRd:
      return absl::StrFormat("%s $%u", entry->mnemonic, rd);
    case lifter::MipsOperandFormat::kRdRs:
      return absl::StrFormat("%s $%u,$%u", entry->mnemonic, rd, rs);
    case lifter::MipsOperandFormat::kRsRt:
      // Binutils 2.6 `opcodes/mips-opc.c:631-655` takes `"s,t"` (2 operands, bits 15..6 == 0).
      if ((word_x & 0x0000ffc0u) != 0u) {
        return "";
      }
      return absl::StrFormat("%s $%u,$%u", entry->mnemonic, rs, rt);
    case lifter::MipsOperandFormat::kZeroRsRt:
      return absl::StrFormat("%s $0,$%u,$%u", entry->mnemonic, rs, rt);
    case lifter::MipsOperandFormat::kSyscallCode:
      return absl::StrFormat("%s 0x%x", entry->mnemonic, (word_x >> 6) & 0xfffffu);
    case lifter::MipsOperandFormat::kBreakCode:
      // Binutils 2.6 `gas/config/tc-mips.c:5017-5026` (`case 'c'`) encodes `code << 16` only.
      if ((word_x & 0x0000ffc0u) != 0u) {
        return "";
      }
      return absl::StrFormat("%s %u", entry->mnemonic, (word_x >> 16) & 0x3ffu);
    case lifter::MipsOperandFormat::kJumpTarget:
      return absl::StrFormat("%s 0x%x", entry->mnemonic, (word_x & 0x03ffffffu) << 2);
    case lifter::MipsOperandFormat::kRsRtSimm:
      return absl::StrFormat("%s $%u,$%u,%d", entry->mnemonic, rs, rt, simm);
    case lifter::MipsOperandFormat::kRsSimm:
      return absl::StrFormat("%s $%u,%d", entry->mnemonic, rs, simm);
    case lifter::MipsOperandFormat::kRtRsSimm:
      return absl::StrFormat("%s $%u,$%u,%d", entry->mnemonic, rt, rs, simm);
    case lifter::MipsOperandFormat::kRtRsUimm:
      return absl::StrFormat("%s $%u,$%u,0x%x", entry->mnemonic, rt, rs, uimm);
    case lifter::MipsOperandFormat::kRtUimm:
      return absl::StrFormat("%s $%u,0x%x", entry->mnemonic, rt, uimm);
    case lifter::MipsOperandFormat::kRtSimmRs:
      return absl::StrFormat("%s $%u,%d($%u)", entry->mnemonic, rt, simm, rs);
    case lifter::MipsOperandFormat::kCacheOpSimmRs:
      return absl::StrFormat("%s %u,%d($%u)", entry->mnemonic, rt, simm, rs);
    case lifter::MipsOperandFormat::kFtSimmRs:
      return absl::StrFormat("%s $f%u,%d($%u)", entry->mnemonic, rt, simm, rs);
    case lifter::MipsOperandFormat::kRtRd:
      return absl::StrFormat("%s $%u,$%u", entry->mnemonic, rt, rd);
    case lifter::MipsOperandFormat::kRtFs:
      return absl::StrFormat("%s $%u,$f%u", entry->mnemonic, rt, rd);
    case lifter::MipsOperandFormat::kSimm:
      return absl::StrFormat("%s %d", entry->mnemonic, simm);
    case lifter::MipsOperandFormat::kFdFsFt:
      return absl::StrFormat("%s $f%u,$f%u,$f%u", entry->mnemonic, sa, rd, rt);
    case lifter::MipsOperandFormat::kFdFs:
      return absl::StrFormat("%s $f%u,$f%u", entry->mnemonic, sa, rd);
    case lifter::MipsOperandFormat::kFsFt:
      return absl::StrFormat("%s $f%u,$f%u", entry->mnemonic, rd, rt);
  }
  return "";
}

}  // namespace rom_nom_nom
