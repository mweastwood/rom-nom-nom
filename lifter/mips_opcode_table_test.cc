#include "lifter/mips_opcode_table.h"

#include <cstdint>
#include <string_view>
#include <vector>

#include "gtest/gtest.h"

namespace rom_nom_nom::lifter {
namespace {

TEST(MipsOpcodeTableTest, TableIsGroupedByPrimaryOpcodeAndMatchesExpectedEntries) {
  const auto table = GetMipsOpcodeTable();
  ASSERT_GT(table.size(), 150u);

  // Entries must be non-decreasing by primary opcode `(match >> 26)` so
  // `kPrimaryOpcodeBuckets` covers contiguous ranges without gaps.
  uint32_t prev_op = 0u;
  for (const MipsOpcodeEntry& e : table) {
    const uint32_t op = (e.match >> 26) & 0x3fu;
    EXPECT_GE(op, prev_op) << "Out-of-order primary opcode for " << e.mnemonic;
    prev_op = op;
    EXPECT_EQ(e.match & ~e.mask, 0u) << "Unmasked bits set in match for " << e.mnemonic;
  }

  // `nop` precedes `sll`, and `jalr $rs` (`rd == 31`) precedes `jalr $rd,$rs`.
  const MipsOpcodeEntry* nop = LookupMipsOpcode(0x00000000u);
  ASSERT_NE(nop, nullptr);
  EXPECT_EQ(nop->mnemonic, "nop");
  EXPECT_EQ(nop->pinfo, 0u);

  const MipsOpcodeEntry* sll = LookupMipsOpcode(0x00041080u);  // sll $2,$4,2
  ASSERT_NE(sll, nullptr);
  EXPECT_EQ(sll->mnemonic, "sll");
  EXPECT_EQ(sll->pinfo, kInsnWriteGprD | kInsnReadGprT);

  const MipsOpcodeEntry* jalr_ra = LookupMipsOpcode(0x0320f809u);  // jalr $25
  ASSERT_NE(jalr_ra, nullptr);
  EXPECT_EQ(jalr_ra->mnemonic, "jalr");
  EXPECT_EQ(jalr_ra->format, MipsOperandFormat::kRs);
  EXPECT_EQ(jalr_ra->pinfo, kInsnUncondBranchDelay | kInsnReadGprS | kInsnWriteGprD);

  const MipsOpcodeEntry* jalr_rd = LookupMipsOpcode(0x03202009u);  // jalr $4,$25
  ASSERT_NE(jalr_rd, nullptr);
  EXPECT_EQ(jalr_rd->mnemonic, "jalr");
  EXPECT_EQ(jalr_rd->format, MipsOperandFormat::kRdRs);
  EXPECT_EQ(jalr_rd->pinfo, kInsnUncondBranchDelay | kInsnReadGprS | kInsnWriteGprD);
}

TEST(MipsOpcodeTableTest, VerbatimBinutilsPinfoFlagsForLoadsCoprocAndBranches) {
  // Verbatim Binutils 2.6 `include/opcode/mips.h:181-237` and `opcodes/mips-opc.c`.
  EXPECT_EQ(LookupMipsInsnPinfo(0x8fa40010u),  // lw $4,16($29)
            kInsnLoadMemoryDelay | kInsnReadGprS | kInsnWriteGprT);
  EXPECT_EQ(LookupMipsInsnPinfo(0x68a40000u),  // ldl $4,0($5)
            kInsnLoadMemoryDelay | kInsnReadGprS | kInsnWriteGprT);
  EXPECT_EQ(LookupMipsInsnPinfo(0xdca40000u),  // ld $4,0($5) (`mips-opc.c:386`: no LDD)
            kInsnReadGprS | kInsnWriteGprT);
  EXPECT_EQ(LookupMipsInsnPinfo(0xc4a00000u),  // lwc1 $f0,0($5)
            kInsnCoprocMemoryDelay | kInsnReadGprS | kInsnWriteFprT);
  EXPECT_EQ(LookupMipsInsnPinfo(0x44040000u),  // mfc1 $4,$f0
            kInsnLoadCoprocDelay | kInsnWriteGprT | kInsnReadFprS);
  EXPECT_EQ(LookupMipsInsnPinfo(0x4444f800u),  // cfc1 $4,$f31 (`mips-opc.c:261`: RD_C1 = INSN_COP)
            kInsnLoadCoprocDelay | kInsnWriteGprT | kInsnCop);
  EXPECT_EQ(LookupMipsInsnPinfo(0x44840000u),  // mtc1 $4,$f0
            kInsnCoprocMoveDelay | kInsnReadGprT | kInsnWriteFprS);
  EXPECT_EQ(LookupMipsInsnPinfo(0x44c4f800u),  // ctc1 $4,$f31 (`mips-opc.c:266`)
            kInsnCoprocMoveDelay | kInsnReadGprT | kInsnWriteCondCode);
  EXPECT_EQ(LookupMipsInsnPinfo(0x4604103cu),  // c.lt.s $f2,$f4
            kInsnReadFprS | kInsnReadFprT | kInsnWriteCondCode);
  EXPECT_EQ(LookupMipsInsnPinfo(0x45010002u),  // bc1t 2
            kInsnCondBranchDelay | kInsnReadCondCode);
  EXPECT_EQ(LookupMipsInsnPinfo(0x45030002u),  // bc1tl 2
            kInsnCondBranchLikely | kInsnReadCondCode);
  EXPECT_EQ(LookupMipsInsnPinfo(0x0c000040u),  // jal 0x100
            kInsnUncondBranchDelay | kInsnWriteGpr31);
  EXPECT_EQ(LookupMipsInsnPinfo(0x00001012u),  // mflo $2
            kInsnWriteGprD | kInsnReadLo);
  EXPECT_EQ(LookupMipsInsnPinfo(0x00001810u),  // mfhi $3
            kInsnWriteGprD | kInsnReadHi);
  EXPECT_EQ(LookupMipsInsnPinfo(0x00850018u),  // mult $4,$5
            kInsnReadGprS | kInsnReadGprT | kInsnWriteHi | kInsnWriteLo);

  // `break` (`mips-opc.c:190`) and register traps (`mips-opc.c:631-655`) use mask `0xfc00003f`
  // so non-zero 10-bit codes in bits `15..6` still resolve their entry and `pinfo`.
  const MipsOpcodeEntry* break_sub = LookupMipsOpcode(0x0007010du);  // break with bits 15..6 set
  ASSERT_NE(break_sub, nullptr);
  EXPECT_EQ(break_sub->mnemonic, "break");
  EXPECT_EQ(break_sub->pinfo, kInsnTrap);

  const MipsOpcodeEntry* teq_code7 = LookupMipsOpcode(0x008001f4u);  // teq $4,$0,7 (code=7)
  ASSERT_NE(teq_code7, nullptr);
  EXPECT_EQ(teq_code7->mnemonic, "teq");
  EXPECT_EQ(teq_code7->pinfo, kInsnTrap | kInsnReadGprS | kInsnReadGprT);
}

TEST(MipsOpcodeTableTest, ReservedAndMalformedEncodingsReturnNullptrAndZeroPinfo) {
  const std::vector<uint32_t> invalid_words = {
      0x00000001u,  // SPECIAL reserved funct=0x01
      0x00000028u,  // SPECIAL reserved funct=0x28
      0x04070000u,  // REGIMM reserved rt=0x07
      0x41040000u,  // COP0 bc0 reserved rt=0x04
      0x45040000u,  // COP1 bc1 reserved rt=0x04
      0x46000020u,  // COP1 invalid cvt.s.s
      0x46200021u,  // COP1 invalid cvt.d.d
      0x4680003bu,  // COP1 invalid c.*.w
      0x70000000u,  // Primary opcode 0x1c reserved
      0xd8000000u,  // Primary opcode 0x36 (ldc2) unimplemented
      0xec000000u,  // Primary opcode 0x3b (swc3) reserved
      0xf8000000u,  // Primary opcode 0x3e (sdc2) unimplemented
  };
  for (uint32_t w : invalid_words) {
    EXPECT_EQ(LookupMipsOpcode(w), nullptr) << "word=0x" << std::hex << w;
    EXPECT_EQ(LookupMipsInsnPinfo(w), 0u) << "word=0x" << std::hex << w;
  }
}

}  // namespace
}  // namespace rom_nom_nom::lifter
