#include "lifter/mips_opcode_table.h"

#include <array>
#include <cstddef>
#include <cstdint>

#include "absl/types/span.h"

namespace rom_nom_nom::lifter {
namespace {

using Fmt = MipsOperandFormat;

// Shorthands mirroring Binutils 2.6 `opcodes/mips-opc.c:28-63`.
constexpr uint32_t kLdd = kInsnLoadMemoryDelay;
constexpr uint32_t kLcd = kInsnLoadCoprocDelay;
constexpr uint32_t kUbd = kInsnUncondBranchDelay;
constexpr uint32_t kCbd = kInsnCondBranchDelay;
constexpr uint32_t kCod = kInsnCoprocMoveDelay;
constexpr uint32_t kCld = kInsnCoprocMemoryDelay;
constexpr uint32_t kCbl = kInsnCondBranchLikely;
constexpr uint32_t kTrap = kInsnTrap;
constexpr uint32_t kSm = kInsnStoreMemory;
constexpr uint32_t kWrD = kInsnWriteGprD;
constexpr uint32_t kWrT = kInsnWriteGprT;
constexpr uint32_t kWr31 = kInsnWriteGpr31;
constexpr uint32_t kWrFd = kInsnWriteFprD;
constexpr uint32_t kWrFs = kInsnWriteFprS;
constexpr uint32_t kWrFt = kInsnWriteFprT;
constexpr uint32_t kRdS = kInsnReadGprS;
constexpr uint32_t kRdT = kInsnReadGprT;
constexpr uint32_t kRdFs = kInsnReadFprS;
constexpr uint32_t kRdFt = kInsnReadFprT;
constexpr uint32_t kWrCc = kInsnWriteCondCode;
constexpr uint32_t kRdCc = kInsnReadCondCode;
constexpr uint32_t kCop = kInsnCop;
constexpr uint32_t kTlb = kInsnTlb;
constexpr uint32_t kWrHi = kInsnWriteHi;
constexpr uint32_t kWrLo = kInsnWriteLo;
constexpr uint32_t kRdHi = kInsnReadHi;
constexpr uint32_t kRdLo = kInsnReadLo;

// Canonical MIPS I/II/III non-macro instruction table derived verbatim from
// GNU Binutils 2.6 `opcodes/mips-opc.c:86-682`.
// Ordering invariants:
// - `nop` (`0x00000000`) precedes `sll`.
// - `jalr $rs` (`rd == 31`) precedes `jalr $rd,$rs`.
// - Zero-code `syscall` / `break` precede immediate-code `syscall` / `break`.
constexpr MipsOpcodeEntry kMipsOpcodes[] = {
    // `nop` (`mips-opc.c:86`)
    {"nop", Fmt::kNone, 0x00000000u, 0xffffffffu, 0u},

    // SPECIAL (op = 0x00): shifts (`mips-opc.c:333-347, 577-595`)
    {"sll", Fmt::kRdRtSa, 0x00000000u, 0xffe0003fu, kWrD | kRdT},
    {"srl", Fmt::kRdRtSa, 0x00000002u, 0xffe0003fu, kWrD | kRdT},
    {"sra", Fmt::kRdRtSa, 0x00000003u, 0xffe0003fu, kWrD | kRdT},
    {"sllv", Fmt::kRdRtRs, 0x00000004u, 0xfc0007ffu, kWrD | kRdT | kRdS},
    {"srlv", Fmt::kRdRtRs, 0x00000006u, 0xfc0007ffu, kWrD | kRdT | kRdS},
    {"srav", Fmt::kRdRtRs, 0x00000007u, 0xfc0007ffu, kWrD | kRdT | kRdS},
    {"dsllv", Fmt::kRdRtRs, 0x00000014u, 0xfc0007ffu, kWrD | kRdT | kRdS},
    {"dsrlv", Fmt::kRdRtRs, 0x00000016u, 0xfc0007ffu, kWrD | kRdT | kRdS},
    {"dsrav", Fmt::kRdRtRs, 0x00000017u, 0xfc0007ffu, kWrD | kRdT | kRdS},
    {"dsll", Fmt::kRdRtSa, 0x00000038u, 0xffe0003fu, kWrD | kRdT},
    {"dsrl", Fmt::kRdRtSa, 0x0000003au, 0xffe0003fu, kWrD | kRdT},
    {"dsra", Fmt::kRdRtSa, 0x0000003bu, 0xffe0003fu, kWrD | kRdT},
    {"dsll32", Fmt::kRdRtSa, 0x0000003cu, 0xffe0003fu, kWrD | kRdT},
    {"dsrl32", Fmt::kRdRtSa, 0x0000003eu, 0xffe0003fu, kWrD | kRdT},
    {"dsra32", Fmt::kRdRtSa, 0x0000003fu, 0xffe0003fu, kWrD | kRdT},

    // SPECIAL: indirect jumps, system/sync (`mips-opc.c:189-190, 361, 370-371, 627-629`)
    {"jr", Fmt::kRs, 0x00000008u, 0xfc1fffffu, kUbd | kRdS},
    {"jalr", Fmt::kRs, 0x0000f809u, 0xfc1fffffu, kUbd | kRdS | kWrD},
    {"jalr", Fmt::kRdRs, 0x00000009u, 0xfc1f07ffu, kUbd | kRdS | kWrD},
    {"syscall", Fmt::kNone, 0x0000000cu, 0xffffffffu, kTrap},
    {"syscall", Fmt::kSyscallCode, 0x0000000cu, 0xfc00003fu, kTrap},
    {"break", Fmt::kNone, 0x0000000du, 0xffffffffu, kTrap},
    {"break", Fmt::kBreakCode, 0x0000000du, 0xfc00003fu, kTrap},
    {"sync", Fmt::kNone, 0x0000000fu, 0xffffffffu, 0u},

    // SPECIAL: HI/LO and multiply/divide (`mips-opc.c:288-305, 323-324, 457-458, 485-497`)
    {"mfhi", Fmt::kRd, 0x00000010u, 0xffff07ffu, kWrD | kRdHi},
    {"mthi", Fmt::kRs, 0x00000011u, 0xfc1fffffu, kRdS | kWrHi},
    {"mflo", Fmt::kRd, 0x00000012u, 0xffff07ffu, kWrD | kRdLo},
    {"mtlo", Fmt::kRs, 0x00000013u, 0xfc1fffffu, kRdS | kWrLo},
    {"mult", Fmt::kRsRt, 0x00000018u, 0xfc00ffffu, kRdS | kRdT | kWrHi | kWrLo},
    {"multu", Fmt::kRsRt, 0x00000019u, 0xfc00ffffu, kRdS | kRdT | kWrHi | kWrLo},
    {"div", Fmt::kZeroRsRt, 0x0000001au, 0xfc00ffffu, kRdS | kRdT | kWrHi | kWrLo},
    {"divu", Fmt::kZeroRsRt, 0x0000001bu, 0xfc00ffffu, kRdS | kRdT | kWrHi | kWrLo},
    {"dmult", Fmt::kRsRt, 0x0000001cu, 0xfc00ffffu, kRdS | kRdT | kWrHi | kWrLo},
    {"dmultu", Fmt::kRsRt, 0x0000001du, 0xfc00ffffu, kRdS | kRdT | kWrHi | kWrLo},
    {"ddiv", Fmt::kZeroRsRt, 0x0000001eu, 0xfc00ffffu, kRdS | kRdT | kWrHi | kWrLo},
    {"ddivu", Fmt::kZeroRsRt, 0x0000001fu, 0xfc00ffffu, kRdS | kRdT | kWrHi | kWrLo},

    // SPECIAL: 3-register ALU & traps (`mips-opc.c:100-108, 281-285, 348-350, 507-510, 580-601,
    // 631-655, 680`)
    {"add", Fmt::kRdRsRt, 0x00000020u, 0xfc0007ffu, kWrD | kRdS | kRdT},
    {"addu", Fmt::kRdRsRt, 0x00000021u, 0xfc0007ffu, kWrD | kRdS | kRdT},
    {"sub", Fmt::kRdRsRt, 0x00000022u, 0xfc0007ffu, kWrD | kRdS | kRdT},
    {"subu", Fmt::kRdRsRt, 0x00000023u, 0xfc0007ffu, kWrD | kRdS | kRdT},
    {"and", Fmt::kRdRsRt, 0x00000024u, 0xfc0007ffu, kWrD | kRdS | kRdT},
    {"or", Fmt::kRdRsRt, 0x00000025u, 0xfc0007ffu, kWrD | kRdS | kRdT},
    {"xor", Fmt::kRdRsRt, 0x00000026u, 0xfc0007ffu, kWrD | kRdS | kRdT},
    {"nor", Fmt::kRdRsRt, 0x00000027u, 0xfc0007ffu, kWrD | kRdS | kRdT},
    {"slt", Fmt::kRdRsRt, 0x0000002au, 0xfc0007ffu, kWrD | kRdS | kRdT},
    {"sltu", Fmt::kRdRsRt, 0x0000002bu, 0xfc0007ffu, kWrD | kRdS | kRdT},
    {"dadd", Fmt::kRdRsRt, 0x0000002cu, 0xfc0007ffu, kWrD | kRdS | kRdT},
    {"daddu", Fmt::kRdRsRt, 0x0000002du, 0xfc0007ffu, kWrD | kRdS | kRdT},
    {"dsub", Fmt::kRdRsRt, 0x0000002eu, 0xfc0007ffu, kWrD | kRdS | kRdT},
    {"dsubu", Fmt::kRdRsRt, 0x0000002fu, 0xfc0007ffu, kWrD | kRdS | kRdT},
    {"tge", Fmt::kRsRt, 0x00000030u, 0xfc00003fu, kTrap | kRdS | kRdT},
    {"tgeu", Fmt::kRsRt, 0x00000031u, 0xfc00003fu, kTrap | kRdS | kRdT},
    {"tlt", Fmt::kRsRt, 0x00000032u, 0xfc00003fu, kTrap | kRdS | kRdT},
    {"tltu", Fmt::kRsRt, 0x00000033u, 0xfc00003fu, kTrap | kRdS | kRdT},
    {"teq", Fmt::kRsRt, 0x00000034u, 0xfc00003fu, kTrap | kRdS | kRdT},
    {"tne", Fmt::kRsRt, 0x00000036u, 0xfc00003fu, kTrap | kRdS | kRdT},

    // REGIMM (op = 0x01): branches & trap-immediates (`mips-opc.c:147-182, 630-654`)
    {"bltz", Fmt::kRsSimm, 0x04000000u, 0xfc1f0000u, kCbd | kRdS},
    {"bgez", Fmt::kRsSimm, 0x04010000u, 0xfc1f0000u, kCbd | kRdS},
    {"bltzl", Fmt::kRsSimm, 0x04020000u, 0xfc1f0000u, kCbl | kRdS},
    {"bgezl", Fmt::kRsSimm, 0x04030000u, 0xfc1f0000u, kCbl | kRdS},
    {"tgei", Fmt::kRsSimm, 0x04080000u, 0xfc1f0000u, kTrap | kRdS},
    {"tgeiu", Fmt::kRsSimm, 0x04090000u, 0xfc1f0000u, kTrap | kRdS},
    {"tlti", Fmt::kRsSimm, 0x040a0000u, 0xfc1f0000u, kTrap | kRdS},
    {"tltiu", Fmt::kRsSimm, 0x040b0000u, 0xfc1f0000u, kTrap | kRdS},
    {"teqi", Fmt::kRsSimm, 0x040c0000u, 0xfc1f0000u, kTrap | kRdS},
    {"tnei", Fmt::kRsSimm, 0x040e0000u, 0xfc1f0000u, kTrap | kRdS},
    {"bltzal", Fmt::kRsSimm, 0x04100000u, 0xfc1f0000u, kCbd | kRdS | kWr31},
    {"bgezal", Fmt::kRsSimm, 0x04110000u, 0xfc1f0000u, kCbd | kRdS | kWr31},
    {"bltzall", Fmt::kRsSimm, 0x04120000u, 0xfc1f0000u, kCbl | kRdS},
    {"bgezall", Fmt::kRsSimm, 0x04130000u, 0xfc1f0000u, kCbl | kRdS},

    // Primary J/branch/ALU-imm (`mips-opc.c:104-110, 135-185, 369, 380, 418, 512, 582-583, 682`)
    {"j", Fmt::kJumpTarget, 0x08000000u, 0xfc000000u, kUbd},
    {"jal", Fmt::kJumpTarget, 0x0c000000u, 0xfc000000u, kUbd | kWr31},
    {"beq", Fmt::kRsRtSimm, 0x10000000u, 0xfc000000u, kCbd | kRdS | kRdT},
    {"bne", Fmt::kRsRtSimm, 0x14000000u, 0xfc000000u, kCbd | kRdS | kRdT},
    {"blez", Fmt::kRsSimm, 0x18000000u, 0xfc1f0000u, kCbd | kRdS},
    {"bgtz", Fmt::kRsSimm, 0x1c000000u, 0xfc1f0000u, kCbd | kRdS},
    {"addi", Fmt::kRtRsSimm, 0x20000000u, 0xfc000000u, kWrT | kRdS},
    {"addiu", Fmt::kRtRsSimm, 0x24000000u, 0xfc000000u, kWrT | kRdS},
    {"slti", Fmt::kRtRsSimm, 0x28000000u, 0xfc000000u, kWrT | kRdS},
    {"sltiu", Fmt::kRtRsSimm, 0x2c000000u, 0xfc000000u, kWrT | kRdS},
    {"andi", Fmt::kRtRsUimm, 0x30000000u, 0xfc000000u, kWrT | kRdS},
    {"ori", Fmt::kRtRsUimm, 0x34000000u, 0xfc000000u, kWrT | kRdS},
    {"xori", Fmt::kRtRsUimm, 0x38000000u, 0xfc000000u, kWrT | kRdS},
    {"lui", Fmt::kRtUimm, 0x3c000000u, 0xffe00000u, kWrT},

    // COP0 (op = 0x10): moves, branches, TLB/exception (`mips-opc.c:113-124, 260, 265, 313-314,
    // 352, 452, 480, 523, 642-645`)
    {"mfc0", Fmt::kRtRd, 0x40000000u, 0xffe007ffu, kLcd | kWrT | kCop},
    {"dmfc0", Fmt::kRtRd, 0x40200000u, 0xffe007ffu, kLcd | kWrT | kCop},
    {"cfc0", Fmt::kRtRd, 0x40400000u, 0xffe007ffu, kLcd | kWrT | kCop},
    {"mtc0", Fmt::kRtRd, 0x40800000u, 0xffe007ffu, kCod | kRdT | kCop | kWrCc},
    {"dmtc0", Fmt::kRtRd, 0x40a00000u, 0xffe007ffu, kCod | kRdT | kCop | kWrCc},
    {"ctc0", Fmt::kRtRd, 0x40c00000u, 0xffe007ffu, kCod | kRdT | kWrCc},
    {"bc0f", Fmt::kSimm, 0x41000000u, 0xffff0000u, kCbd | kRdCc},
    {"bc0t", Fmt::kSimm, 0x41010000u, 0xffff0000u, kCbd | kRdCc},
    {"bc0fl", Fmt::kSimm, 0x41020000u, 0xffff0000u, kCbl | kRdCc},
    {"bc0tl", Fmt::kSimm, 0x41030000u, 0xffff0000u, kCbl | kRdCc},
    {"tlbr", Fmt::kNone, 0x42000001u, 0xffffffffu, kTlb},
    {"tlbwi", Fmt::kNone, 0x42000002u, 0xffffffffu, kTlb},
    {"tlbwr", Fmt::kNone, 0x42000006u, 0xffffffffu, kTlb},
    {"tlbp", Fmt::kNone, 0x42000008u, 0xffffffffu, kTlb},
    {"rfe", Fmt::kNone, 0x42000010u, 0xffffffffu, 0u},
    {"eret", Fmt::kNone, 0x42000018u, 0xffffffffu, 0u},

    // COP1 (op = 0x11): moves & branches (`mips-opc.c:115-128, 261, 266, 315-316, 453, 481`)
    {"mfc1", Fmt::kRtFs, 0x44000000u, 0xffe007ffu, kLcd | kWrT | kRdFs},
    {"dmfc1", Fmt::kRtFs, 0x44200000u, 0xffe007ffu, kLcd | kWrT | kRdFs},
    {"cfc1", Fmt::kRtFs, 0x44400000u, 0xffe007ffu, kLcd | kWrT | kCop},
    {"mtc1", Fmt::kRtFs, 0x44800000u, 0xffe007ffu, kCod | kRdT | kWrFs},
    {"dmtc1", Fmt::kRtFs, 0x44a00000u, 0xffe007ffu, kCod | kRdT | kWrFs},
    {"ctc1", Fmt::kRtFs, 0x44c00000u, 0xffe007ffu, kCod | kRdT | kWrCc},
    {"bc1f", Fmt::kSimm, 0x45000000u, 0xffff0000u, kCbd | kRdCc},
    {"bc1t", Fmt::kSimm, 0x45010000u, 0xffff0000u, kCbd | kRdCc},
    {"bc1fl", Fmt::kSimm, 0x45020000u, 0xffff0000u, kCbl | kRdCc},
    {"bc1tl", Fmt::kSimm, 0x45030000u, 0xffff0000u, kCbl | kRdCc},

    // COP1 single-precision (fmt = 0x10) arithmetic, conversions, compares (`mips-opc.c:98-664`)
    {"add.s", Fmt::kFdFsFt, 0x46000000u, 0xffe0003fu, kWrFd | kRdFs | kRdFt},
    {"sub.s", Fmt::kFdFsFt, 0x46000001u, 0xffe0003fu, kWrFd | kRdFs | kRdFt},
    {"mul.s", Fmt::kFdFsFt, 0x46000002u, 0xffe0003fu, kWrFd | kRdFs | kRdFt},
    {"div.s", Fmt::kFdFsFt, 0x46000003u, 0xffe0003fu, kWrFd | kRdFs | kRdFt},
    {"sqrt.s", Fmt::kFdFs, 0x46000004u, 0xffff003fu, kWrFd | kRdFs},
    {"abs.s", Fmt::kFdFs, 0x46000005u, 0xffff003fu, kWrFd | kRdFs},
    {"mov.s", Fmt::kFdFs, 0x46000006u, 0xffff003fu, kWrFd | kRdFs},
    {"neg.s", Fmt::kFdFs, 0x46000007u, 0xffff003fu, kWrFd | kRdFs},
    {"round.l.s", Fmt::kFdFs, 0x46000008u, 0xffff003fu, kWrFd | kRdFs},
    {"trunc.l.s", Fmt::kFdFs, 0x46000009u, 0xffff003fu, kWrFd | kRdFs},
    {"ceil.l.s", Fmt::kFdFs, 0x4600000au, 0xffff003fu, kWrFd | kRdFs},
    {"floor.l.s", Fmt::kFdFs, 0x4600000bu, 0xffff003fu, kWrFd | kRdFs},
    {"round.w.s", Fmt::kFdFs, 0x4600000cu, 0xffff003fu, kWrFd | kRdFs},
    {"trunc.w.s", Fmt::kFdFs, 0x4600000du, 0xffff003fu, kWrFd | kRdFs},
    {"ceil.w.s", Fmt::kFdFs, 0x4600000eu, 0xffff003fu, kWrFd | kRdFs},
    {"floor.w.s", Fmt::kFdFs, 0x4600000fu, 0xffff003fu, kWrFd | kRdFs},
    {"cvt.d.s", Fmt::kFdFs, 0x46000021u, 0xffff003fu, kWrFd | kRdFs},
    {"cvt.w.s", Fmt::kFdFs, 0x46000024u, 0xffff003fu, kWrFd | kRdFs},
    {"cvt.l.s", Fmt::kFdFs, 0x46000025u, 0xffff003fu, kWrFd | kRdFs},
    {"c.f.s", Fmt::kFsFt, 0x46000030u, 0xffe007ffu, kRdFs | kRdFt | kWrCc},
    {"c.un.s", Fmt::kFsFt, 0x46000031u, 0xffe007ffu, kRdFs | kRdFt | kWrCc},
    {"c.eq.s", Fmt::kFsFt, 0x46000032u, 0xffe007ffu, kRdFs | kRdFt | kWrCc},
    {"c.ueq.s", Fmt::kFsFt, 0x46000033u, 0xffe007ffu, kRdFs | kRdFt | kWrCc},
    {"c.olt.s", Fmt::kFsFt, 0x46000034u, 0xffe007ffu, kRdFs | kRdFt | kWrCc},
    {"c.ult.s", Fmt::kFsFt, 0x46000035u, 0xffe007ffu, kRdFs | kRdFt | kWrCc},
    {"c.ole.s", Fmt::kFsFt, 0x46000036u, 0xffe007ffu, kRdFs | kRdFt | kWrCc},
    {"c.ule.s", Fmt::kFsFt, 0x46000037u, 0xffe007ffu, kRdFs | kRdFt | kWrCc},
    {"c.sf.s", Fmt::kFsFt, 0x46000038u, 0xffe007ffu, kRdFs | kRdFt | kWrCc},
    {"c.ngle.s", Fmt::kFsFt, 0x46000039u, 0xffe007ffu, kRdFs | kRdFt | kWrCc},
    {"c.seq.s", Fmt::kFsFt, 0x4600003au, 0xffe007ffu, kRdFs | kRdFt | kWrCc},
    {"c.ngl.s", Fmt::kFsFt, 0x4600003bu, 0xffe007ffu, kRdFs | kRdFt | kWrCc},
    {"c.lt.s", Fmt::kFsFt, 0x4600003cu, 0xffe007ffu, kRdFs | kRdFt | kWrCc},
    {"c.nge.s", Fmt::kFsFt, 0x4600003du, 0xffe007ffu, kRdFs | kRdFt | kWrCc},
    {"c.le.s", Fmt::kFsFt, 0x4600003eu, 0xffe007ffu, kRdFs | kRdFt | kWrCc},
    {"c.ngt.s", Fmt::kFsFt, 0x4600003fu, 0xffe007ffu, kRdFs | kRdFt | kWrCc},

    // COP1 double-precision (fmt = 0x11) arithmetic, conversions, compares (`mips-opc.c:99-661`)
    {"add.d", Fmt::kFdFsFt, 0x46200000u, 0xffe0003fu, kWrFd | kRdFs | kRdFt},
    {"sub.d", Fmt::kFdFsFt, 0x46200001u, 0xffe0003fu, kWrFd | kRdFs | kRdFt},
    {"mul.d", Fmt::kFdFsFt, 0x46200002u, 0xffe0003fu, kWrFd | kRdFs | kRdFt},
    {"div.d", Fmt::kFdFsFt, 0x46200003u, 0xffe0003fu, kWrFd | kRdFs | kRdFt},
    {"sqrt.d", Fmt::kFdFs, 0x46200004u, 0xffff003fu, kWrFd | kRdFs},
    {"abs.d", Fmt::kFdFs, 0x46200005u, 0xffff003fu, kWrFd | kRdFs},
    {"mov.d", Fmt::kFdFs, 0x46200006u, 0xffff003fu, kWrFd | kRdFs},
    {"neg.d", Fmt::kFdFs, 0x46200007u, 0xffff003fu, kWrFd | kRdFs},
    {"round.l.d", Fmt::kFdFs, 0x46200008u, 0xffff003fu, kWrFd | kRdFs},
    {"trunc.l.d", Fmt::kFdFs, 0x46200009u, 0xffff003fu, kWrFd | kRdFs},
    {"ceil.l.d", Fmt::kFdFs, 0x4620000au, 0xffff003fu, kWrFd | kRdFs},
    {"floor.l.d", Fmt::kFdFs, 0x4620000bu, 0xffff003fu, kWrFd | kRdFs},
    {"round.w.d", Fmt::kFdFs, 0x4620000cu, 0xffff003fu, kWrFd | kRdFs},
    {"trunc.w.d", Fmt::kFdFs, 0x4620000du, 0xffff003fu, kWrFd | kRdFs},
    {"ceil.w.d", Fmt::kFdFs, 0x4620000eu, 0xffff003fu, kWrFd | kRdFs},
    {"floor.w.d", Fmt::kFdFs, 0x4620000fu, 0xffff003fu, kWrFd | kRdFs},
    {"cvt.s.d", Fmt::kFdFs, 0x46200020u, 0xffff003fu, kWrFd | kRdFs},
    {"cvt.w.d", Fmt::kFdFs, 0x46200024u, 0xffff003fu, kWrFd | kRdFs},
    {"cvt.l.d", Fmt::kFdFs, 0x46200025u, 0xffff003fu, kWrFd | kRdFs},
    {"c.f.d", Fmt::kFsFt, 0x46200030u, 0xffe007ffu, kRdFs | kRdFt | kWrCc},
    {"c.un.d", Fmt::kFsFt, 0x46200031u, 0xffe007ffu, kRdFs | kRdFt | kWrCc},
    {"c.eq.d", Fmt::kFsFt, 0x46200032u, 0xffe007ffu, kRdFs | kRdFt | kWrCc},
    {"c.ueq.d", Fmt::kFsFt, 0x46200033u, 0xffe007ffu, kRdFs | kRdFt | kWrCc},
    {"c.olt.d", Fmt::kFsFt, 0x46200034u, 0xffe007ffu, kRdFs | kRdFt | kWrCc},
    {"c.ult.d", Fmt::kFsFt, 0x46200035u, 0xffe007ffu, kRdFs | kRdFt | kWrCc},
    {"c.ole.d", Fmt::kFsFt, 0x46200036u, 0xffe007ffu, kRdFs | kRdFt | kWrCc},
    {"c.ule.d", Fmt::kFsFt, 0x46200037u, 0xffe007ffu, kRdFs | kRdFt | kWrCc},
    {"c.sf.d", Fmt::kFsFt, 0x46200038u, 0xffe007ffu, kRdFs | kRdFt | kWrCc},
    {"c.ngle.d", Fmt::kFsFt, 0x46200039u, 0xffe007ffu, kRdFs | kRdFt | kWrCc},
    {"c.seq.d", Fmt::kFsFt, 0x4620003au, 0xffe007ffu, kRdFs | kRdFt | kWrCc},
    {"c.ngl.d", Fmt::kFsFt, 0x4620003bu, 0xffe007ffu, kRdFs | kRdFt | kWrCc},
    {"c.lt.d", Fmt::kFsFt, 0x4620003cu, 0xffe007ffu, kRdFs | kRdFt | kWrCc},
    {"c.nge.d", Fmt::kFsFt, 0x4620003du, 0xffe007ffu, kRdFs | kRdFt | kWrCc},
    {"c.le.d", Fmt::kFsFt, 0x4620003eu, 0xffe007ffu, kRdFs | kRdFt | kWrCc},
    {"c.ngt.d", Fmt::kFsFt, 0x4620003fu, 0xffe007ffu, kRdFs | kRdFt | kWrCc},

    // COP1 fixed-point (fmt = 0x14 word, 0x15 long) conversions (`mips-opc.c:270-277`)
    {"cvt.s.w", Fmt::kFdFs, 0x46800020u, 0xffff003fu, kWrFd | kRdFs},
    {"cvt.d.w", Fmt::kFdFs, 0x46800021u, 0xffff003fu, kWrFd | kRdFs},
    {"cvt.s.l", Fmt::kFdFs, 0x46a00020u, 0xffff003fu, kWrFd | kRdFs},
    {"cvt.d.l", Fmt::kFdFs, 0x46a00021u, 0xffff003fu, kWrFd | kRdFs},

    // Branch-likely & 64-bit imm ALU (`mips-opc.c:137-187, 283-284`)
    {"beql", Fmt::kRsRtSimm, 0x50000000u, 0xfc000000u, kCbl | kRdS | kRdT},
    {"bnel", Fmt::kRsRtSimm, 0x54000000u, 0xfc000000u, kCbl | kRdS | kRdT},
    {"blezl", Fmt::kRsSimm, 0x58000000u, 0xfc1f0000u, kCbl | kRdS},
    {"bgtzl", Fmt::kRsSimm, 0x5c000000u, 0xfc1f0000u, kCbl | kRdS},
    {"daddi", Fmt::kRtRsSimm, 0x60000000u, 0xfc000000u, kWrT | kRdS},
    {"daddiu", Fmt::kRtRsSimm, 0x64000000u, 0xfc000000u, kWrT | kRdS},

    // Loads, stores, cache (`mips-opc.c:255, 382-441, 534-622`)
    {"ldl", Fmt::kRtSimmRs, 0x68000000u, 0xfc000000u, kLdd | kWrT | kRdS},
    {"ldr", Fmt::kRtSimmRs, 0x6c000000u, 0xfc000000u, kLdd | kWrT | kRdS},
    {"lb", Fmt::kRtSimmRs, 0x80000000u, 0xfc000000u, kLdd | kRdS | kWrT},
    {"lh", Fmt::kRtSimmRs, 0x84000000u, 0xfc000000u, kLdd | kRdS | kWrT},
    {"lwl", Fmt::kRtSimmRs, 0x88000000u, 0xfc000000u, kLdd | kRdS | kWrT},
    {"lw", Fmt::kRtSimmRs, 0x8c000000u, 0xfc000000u, kLdd | kRdS | kWrT},
    {"lbu", Fmt::kRtSimmRs, 0x90000000u, 0xfc000000u, kLdd | kRdS | kWrT},
    {"lhu", Fmt::kRtSimmRs, 0x94000000u, 0xfc000000u, kLdd | kRdS | kWrT},
    {"lwr", Fmt::kRtSimmRs, 0x98000000u, 0xfc000000u, kLdd | kRdS | kWrT},
    {"lwu", Fmt::kRtSimmRs, 0x9c000000u, 0xfc000000u, kLdd | kRdS | kWrT},
    {"sb", Fmt::kRtSimmRs, 0xa0000000u, 0xfc000000u, kSm | kRdT | kRdS},
    {"sh", Fmt::kRtSimmRs, 0xa4000000u, 0xfc000000u, kSm | kRdT | kRdS},
    {"swl", Fmt::kRtSimmRs, 0xa8000000u, 0xfc000000u, kSm | kRdT | kRdS},
    {"sw", Fmt::kRtSimmRs, 0xac000000u, 0xfc000000u, kSm | kRdT | kRdS},
    {"sdl", Fmt::kRtSimmRs, 0xb0000000u, 0xfc000000u, kSm | kRdT | kRdS},
    {"sdr", Fmt::kRtSimmRs, 0xb4000000u, 0xfc000000u, kSm | kRdT | kRdS},
    {"swr", Fmt::kRtSimmRs, 0xb8000000u, 0xfc000000u, kSm | kRdT | kRdS},
    {"cache", Fmt::kCacheOpSimmRs, 0xbc000000u, 0xfc000000u, kRdS},
    {"ll", Fmt::kRtSimmRs, 0xc0000000u, 0xfc000000u, kLdd | kRdS | kWrT},
    {"lwc1", Fmt::kFtSimmRs, 0xc4000000u, 0xfc000000u, kCld | kRdS | kWrFt},
    {"lld", Fmt::kRtSimmRs, 0xd0000000u, 0xfc000000u, kLdd | kRdS | kWrT},
    {"ldc1", Fmt::kFtSimmRs, 0xd4000000u, 0xfc000000u, kCld | kRdS | kWrFt},
    {"ld", Fmt::kRtSimmRs, 0xdc000000u, 0xfc000000u, kWrT | kRdS},
    {"sc", Fmt::kRtSimmRs, 0xe0000000u, 0xfc000000u, kSm | kRdT | kWrT | kRdS},
    {"swc1", Fmt::kFtSimmRs, 0xe4000000u, 0xfc000000u, kSm | kRdFt | kRdS},
    {"scd", Fmt::kRtSimmRs, 0xf0000000u, 0xfc000000u, kSm | kRdT | kWrT | kRdS},
    {"sdc1", Fmt::kFtSimmRs, 0xf4000000u, 0xfc000000u, kSm | kRdFt | kRdS},
    {"sd", Fmt::kRtSimmRs, 0xfc000000u, 0xfc000000u, kSm | kRdT | kRdS},
};

struct PrimaryOpcodeBucket {
  uint16_t begin = 0;
  uint16_t end = 0;
};

constexpr std::array<PrimaryOpcodeBucket, 64> BuildPrimaryOpcodeIndex() {
  std::array<PrimaryOpcodeBucket, 64> buckets{};
  constexpr size_t kCount = sizeof(kMipsOpcodes) / sizeof(kMipsOpcodes[0]);
  for (size_t i = 0; i < kCount; ++i) {
    const uint32_t op = (kMipsOpcodes[i].match >> 26) & 0x3fu;
    if (buckets[op].end == 0) {
      buckets[op].begin = static_cast<uint16_t>(i);
    }
    buckets[op].end = static_cast<uint16_t>(i + 1);
  }
  return buckets;
}

constexpr std::array<PrimaryOpcodeBucket, 64> kPrimaryOpcodeBuckets = BuildPrimaryOpcodeIndex();

}  // namespace

absl::Span<const MipsOpcodeEntry> GetMipsOpcodeTable() {
  return absl::MakeConstSpan(kMipsOpcodes);
}

const MipsOpcodeEntry* LookupMipsOpcode(uint32_t word) {
  const uint32_t op = (word >> 26) & 0x3fu;
  const PrimaryOpcodeBucket bucket = kPrimaryOpcodeBuckets[op];
  for (uint16_t i = bucket.begin; i < bucket.end; ++i) {
    const MipsOpcodeEntry& entry = kMipsOpcodes[i];
    if ((word & entry.mask) == entry.match) {
      return &entry;
    }
  }
  return nullptr;
}

uint32_t LookupMipsInsnPinfo(uint32_t word) {
  const MipsOpcodeEntry* entry = LookupMipsOpcode(word);
  return entry != nullptr ? entry->pinfo : 0u;
}

}  // namespace rom_nom_nom::lifter
