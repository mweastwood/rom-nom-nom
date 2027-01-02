#include "lifter/invert_final_scan_insn.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <queue>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/base/casts.h"
#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/statusor.h"
#include "absl/strings/ascii.h"
#include "absl/strings/match.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/strings/str_split.h"
#include "absl/types/span.h"
#include "core/compiler_flags.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "lifter/hard_reg_dataflow.h"
#include "lifter/mips_idiom_utils.h"
#include "lifter/mips_multi_insn_idioms.h"
#include "lifter/reconstruct_hard_reg_liveness.h"
#include "lifter/reconstruct_o0_final_scan.h"
#include "lifter/reorg_model.h"
#include "lifter/rtl_cfg_utils.h"
#include "lifter/rtl_liveness.h"
#include "lifter/sched_model.h"
#include "lifter/sched_stage0_attribution.h"
#include "lifter/stack_frame_slot_classifier.h"

namespace rom_nom_nom::lifter {
namespace {

constexpr std::array<std::string_view, 32> kMipsGprRtlNames = {
    "$0", "at", "v0", "v1", "a0", "a1", "a2", "a3", "t0", "t1", "t2", "t3", "t4", "t5", "t6",  "t7",
    "s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "t8", "t9", "k0", "k1", "gp", "sp", "$fp", "ra",
};

int ParseGprNumber(std::string_view tok) {
  tok = absl::StripAsciiWhitespace(tok);
  if (!absl::StartsWith(tok, "$") || tok.size() < 2) {
    return -1;
  }
  const std::string_view body = tok.substr(1);
  if (body == "zero") {
    return 0;
  }
  if (body == "fp" || body == "s8") {
    return 30;
  }
  int regno = -1;
  if (absl::SimpleAtoi(body, &regno)) {
    for (char c : body) {
      if (!absl::ascii_isdigit(static_cast<unsigned char>(c))) {
        return -1;
      }
    }
    return (regno >= 0 && regno < 32) ? regno : -1;
  }
  for (size_t i = 1; i < kMipsGprRtlNames.size(); ++i) {
    if (body == kMipsGprRtlNames[i]) {
      return static_cast<int>(i);
    }
  }
  return -1;
}

int ParseFprNumber(std::string_view tok) {
  tok = absl::StripAsciiWhitespace(tok);
  if (!absl::StartsWith(tok, "$f") || tok.size() < 3) {
    return -1;
  }
  const std::string_view digits = tok.substr(2);
  for (char c : digits) {
    if (!absl::ascii_isdigit(static_cast<unsigned char>(c))) {
      return -1;
    }
  }
  int fno = -1;
  if (!absl::SimpleAtoi(digits, &fno) || fno < 0 || fno >= 32) {
    return -1;
  }
  return fno;
}

std::string FormatGprRtl(int regno, std::string_view mode = "SI") {
  return absl::StrFormat("(reg:%s %d %s)", mode, regno, kMipsGprRtlNames[regno]);
}

std::string FormatFprRtl(int fno, std::string_view mode = "SF") {
  return absl::StrFormat("(reg:%s %d $f%d)", mode, 32 + fno, fno);
}

std::optional<int64_t> ParseIntImmediate(std::string_view tok) {
  tok = absl::StripAsciiWhitespace(tok);
  if (tok.empty()) {
    return std::nullopt;
  }
  bool neg = false;
  if (tok.front() == '-' || tok.front() == '+') {
    neg = (tok.front() == '-');
    tok.remove_prefix(1);
  }
  if (tok.empty()) {
    return std::nullopt;
  }
  if (absl::StartsWith(tok, "0x") || absl::StartsWith(tok, "0X")) {
    const std::string_view hex_digits = tok.substr(2);
    if (hex_digits.empty()) {
      return std::nullopt;
    }
    for (char c : hex_digits) {
      if (!absl::ascii_isxdigit(static_cast<unsigned char>(c))) {
        return std::nullopt;
      }
    }
    uint64_t uval = 0;
    if (!absl::SimpleHexAtoi(hex_digits, &uval)) {
      return std::nullopt;
    }
    if (neg) {
      return -static_cast<int64_t>(uval);
    }
    return static_cast<int64_t>(static_cast<int32_t>(uval));
  }
  for (char c : tok) {
    if (!absl::ascii_isdigit(static_cast<unsigned char>(c))) {
      return std::nullopt;
    }
  }
  int64_t val = 0;
  if (!absl::SimpleAtoi(tok, &val)) {
    return std::nullopt;
  }
  return neg ? -val : val;
}

bool IsValidSymbolOrLabelIdentifier(std::string_view s) {
  if (s.empty()) {
    return false;
  }
  for (size_t i = 0; i < s.size(); ++i) {
    const char c = s[i];
    if (absl::ascii_isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '.' || c == '$') {
      continue;
    }
    return false;
  }
  return ParseGprNumber(s) < 0 && ParseFprNumber(s) < 0 && !ParseIntImmediate(s).has_value();
}

bool IsLocalLabelName(std::string_view s, std::string* out_label_token) {
  s = absl::StripAsciiWhitespace(s);
  if ((absl::StartsWith(s, "$L") || absl::StartsWith(s, ".L")) && s.size() >= 3) {
    const std::string_view rest = s.substr(2);
    for (char c : rest) {
      if (!absl::ascii_isdigit(static_cast<unsigned char>(c))) {
        return false;
      }
    }
    if (out_label_token != nullptr) {
      *out_label_token = std::string(s.substr(1));
    }
    return true;
  }
  if (absl::StartsWith(s, "L") && s.size() >= 2 &&
      absl::ascii_isdigit(static_cast<unsigned char>(s[1]))) {
    for (char c : s.substr(1)) {
      if (!absl::ascii_isdigit(static_cast<unsigned char>(c))) {
        return false;
      }
    }
    if (out_label_token != nullptr) {
      *out_label_token = std::string(s);
    }
    return true;
  }
  return false;
}

// Formats a symbolic or constant expression `<sym>`, `$L<n>`, `<sym>+<off>`, or `<sym>-<off>`.
std::string FormatSymbolicAddressExpr(std::string_view expr, std::string_view mode = "SI") {
  expr = absl::StripAsciiWhitespace(expr);
  if (expr.empty()) {
    return "";
  }
  if (absl::StartsWith(expr, "%hi(") && absl::EndsWith(expr, ")")) {
    const std::string inner = FormatSymbolicAddressExpr(expr.substr(4, expr.size() - 5), mode);
    if (inner.empty()) {
      return "";
    }
    return absl::StrFormat("(high:%s %s)", mode, inner);
  }
  std::string lbl_tok;
  if (IsLocalLabelName(expr, &lbl_tok)) {
    return absl::StrFormat("(label_ref %s)", lbl_tok);
  }
  size_t op_pos = std::string_view::npos;
  for (size_t i = 1; i < expr.size(); ++i) {
    if (expr[i] == '+' || expr[i] == '-') {
      op_pos = i;
      break;
    }
  }
  if (op_pos != std::string_view::npos) {
    const std::string_view sym_part = absl::StripAsciiWhitespace(expr.substr(0, op_pos));
    const std::string_view off_part = absl::StripAsciiWhitespace(expr.substr(op_pos));
    const auto off = ParseIntImmediate(off_part);
    if (!IsValidSymbolOrLabelIdentifier(sym_part) || !off.has_value()) {
      return "";
    }
    std::string base_rtx;
    if (IsLocalLabelName(sym_part, &lbl_tok)) {
      base_rtx = absl::StrFormat("(label_ref %s)", lbl_tok);
    } else {
      base_rtx = absl::StrFormat("(symbol_ref:%s (\"%s\"))", mode, sym_part);
    }
    if (*off == 0) {
      return base_rtx;
    }
    return absl::StrFormat("(const:%s (plus:%s %s (const_int %d)))", mode, mode, base_rtx,
                           static_cast<int32_t>(*off));
  }
  if (IsValidSymbolOrLabelIdentifier(expr)) {
    return absl::StrFormat("(symbol_ref:%s (\"%s\"))", mode, expr);
  }
  return "";
}

// Formats a memory address operand `<off>($base)`, `($base)`, `%lo(<sym>)($base)`,
// `<sym>($base)`, `<sym>+<off>($base)`, or direct `<sym>` / `<sym>+<off>`.
std::string FormatMemAddressRtl(std::string_view mem_arg, std::string_view addr_mode = "SI") {
  mem_arg = absl::StripAsciiWhitespace(mem_arg);
  if (mem_arg.empty()) {
    return "";
  }
  if (absl::StartsWith(mem_arg, "%lo(")) {
    const size_t close_lo = mem_arg.find(')');
    if (close_lo == std::string_view::npos || close_lo + 1 >= mem_arg.size()) {
      return "";
    }
    const std::string_view sym_expr = mem_arg.substr(4, close_lo - 4);
    const std::string_view rest = absl::StripAsciiWhitespace(mem_arg.substr(close_lo + 1));
    if (!absl::StartsWith(rest, "(") || !absl::EndsWith(rest, ")")) {
      return "";
    }
    const int base_reg = ParseGprNumber(rest.substr(1, rest.size() - 2));
    const std::string sym_rtx = FormatSymbolicAddressExpr(sym_expr, addr_mode);
    if (base_reg < 0 || sym_rtx.empty()) {
      return "";
    }
    return absl::StrFormat("(lo_sum:%s %s %s)", addr_mode, FormatGprRtl(base_reg, addr_mode),
                           sym_rtx);
  }

  const size_t lparen = mem_arg.rfind('(');
  if (lparen != std::string_view::npos) {
    if (!absl::EndsWith(mem_arg, ")")) {
      return "";
    }
    const std::string_view prefix = absl::StripAsciiWhitespace(mem_arg.substr(0, lparen));
    const std::string_view base_str =
        absl::StripAsciiWhitespace(mem_arg.substr(lparen + 1, mem_arg.size() - lparen - 2));
    const int base_reg = ParseGprNumber(base_str);
    if (base_reg < 0) {
      return "";
    }
    const std::string base_rtx = FormatGprRtl(base_reg, addr_mode);
    if (prefix.empty()) {
      return base_rtx;
    }
    if (const auto off = ParseIntImmediate(prefix); off.has_value()) {
      if (*off == 0) {
        return base_rtx;
      }
      return absl::StrFormat("(plus:%s %s (const_int %d))", addr_mode, base_rtx,
                             static_cast<int32_t>(*off));
    }
    const std::string sym_rtx = FormatSymbolicAddressExpr(prefix, addr_mode);
    if (!sym_rtx.empty()) {
      return absl::StrFormat("(plus:%s %s %s)", addr_mode, base_rtx, sym_rtx);
    }
    return "";
  }

  if (const auto abs_addr = ParseIntImmediate(mem_arg); abs_addr.has_value()) {
    return absl::StrFormat("(const_int %d)", static_cast<int32_t>(*abs_addr));
  }
  return FormatSymbolicAddressExpr(mem_arg, addr_mode);
}

std::vector<std::string_view> SplitOperands(std::string_view args_str) {
  args_str = absl::StripAsciiWhitespace(args_str);
  if (args_str.empty()) {
    return {};
  }
  std::vector<std::string_view> ops = absl::StrSplit(args_str, ',');
  for (std::string_view& op : ops) {
    op = absl::StripAsciiWhitespace(op);
  }
  return ops;
}

std::string InvertTwoLineFloatSi(std::string_view line0, std::string_view line1) {
  auto strip_comment = [](std::string_view s) {
    const size_t hash_pos = s.find('#');
    if (hash_pos != std::string_view::npos) {
      s = s.substr(0, hash_pos);
    }
    return absl::StripAsciiWhitespace(s);
  };
  line0 = strip_comment(line0);
  line1 = strip_comment(line1);
  if (line0.empty() || line1.empty()) {
    return "";
  }

  auto split_mnemonic = [](std::string_view line) -> std::pair<std::string_view, std::string_view> {
    size_t sp = 0;
    while (sp < line.size() && !absl::ascii_isspace(static_cast<unsigned char>(line[sp]))) {
      ++sp;
    }
    return {line.substr(0, sp), absl::StripAsciiWhitespace(line.substr(sp))};
  };

  const auto [m0, a0_str] = split_mnemonic(line0);
  const auto [m1, a1_str] = split_mnemonic(line1);
  if (m1 != "cvt.s.w" && m1 != "cvt.d.w") {
    return "";
  }
  const std::string_view target_mode = (m1 == "cvt.s.w") ? "SF" : "DF";
  const std::vector<std::string_view> ops0 = SplitOperands(a0_str);
  const std::vector<std::string_view> ops1 = SplitOperands(a1_str);
  if (ops0.size() != 2 || ops1.size() != 2) {
    return "";
  }
  const int dst_fpr = ParseFprNumber(ops1[0]);
  const int src_fpr = ParseFprNumber(ops1[1]);
  if (dst_fpr < 0 || src_fpr < 0 || dst_fpr != src_fpr) {
    return "";
  }
  if (m0 == "mtc1") {
    const int gpr = ParseGprNumber(ops0[0]);
    const int xfer_fpr = ParseFprNumber(ops0[1]);
    if (gpr < 0 || xfer_fpr != dst_fpr) {
      return "";
    }
    return absl::StrFormat("(set %s (float:%s %s))", FormatFprRtl(dst_fpr, target_mode),
                           target_mode, FormatGprRtl(gpr, "SI"));
  }
  if (m0 == "l.s" || m0 == "lwc1") {
    const int load_fpr = ParseFprNumber(ops0[0]);
    const std::string addr_rtx = FormatMemAddressRtl(ops0[1], "SI");
    if (load_fpr != dst_fpr || addr_rtx.empty()) {
      return "";
    }
    return absl::StrFormat("(set %s (float:%s (mem:SI %s)))", FormatFprRtl(dst_fpr, target_mode),
                           target_mode, addr_rtx);
  }
  return "";
}

std::string InvertTwoLineTruncW(std::string_view line0, std::string_view line1) {
  auto strip_comment = [](std::string_view s) {
    const size_t hash_pos = s.find('#');
    if (hash_pos != std::string_view::npos) {
      s = s.substr(0, hash_pos);
    }
    return absl::StripAsciiWhitespace(s);
  };
  line0 = strip_comment(line0);
  line1 = strip_comment(line1);
  if (line0.empty() || line1.empty()) {
    return "";
  }
  auto split_mnemonic = [](std::string_view line) -> std::pair<std::string_view, std::string_view> {
    size_t sp = 0;
    while (sp < line.size() && !absl::ascii_isspace(static_cast<unsigned char>(line[sp]))) {
      ++sp;
    }
    return {line.substr(0, sp), absl::StripAsciiWhitespace(line.substr(sp))};
  };

  const auto [m0, a0_str] = split_mnemonic(line0);
  if (m0 != "trunc.w.s" && m0 != "trunc.w.d") {
    return "";
  }
  const std::string_view src_mode = (m0 == "trunc.w.d") ? "DF" : "SF";
  const std::vector<std::string_view> ops0 = SplitOperands(a0_str);
  if (ops0.size() != 2 && ops0.size() != 3) {
    return "";
  }
  const int fscratch = ParseFprNumber(ops0[0]);
  const int fsrc = ParseFprNumber(ops0[1]);
  const int gscratch = (ops0.size() == 3) ? ParseGprNumber(ops0[2]) : 1;
  if (fscratch < 0 || fsrc < 0 || gscratch < 1) {
    return "";
  }
  if (src_mode == "DF" && ((fscratch % 2) != 0 || (fsrc % 2) != 0)) {
    return "";
  }

  bool is_volatile_mem = false;
  if (absl::StartsWith(line1, "%{") && absl::EndsWith(line1, "%}")) {
    line1 = absl::StripAsciiWhitespace(line1.substr(2, line1.size() - 4));
    is_volatile_mem = true;
  }
  const auto [m1, a1_str] = split_mnemonic(line1);
  const std::vector<std::string_view> ops1 = SplitOperands(a1_str);
  if (ops1.size() != 2) {
    return "";
  }
  if (!is_volatile_mem && m1 == "mfc1") {
    const int gdst = ParseGprNumber(ops1[0]);
    const int xfer_fpr = ParseFprNumber(ops1[1]);
    if (gdst < 1 || xfer_fpr != fscratch) {
      return "";
    }
    return absl::StrFormat("(parallel[ (set %s (fix:SI %s)) (clobber %s) (clobber %s) ] )",
                           FormatGprRtl(gdst, "SI"), FormatFprRtl(fsrc, src_mode),
                           FormatGprRtl(gscratch, "SI"), FormatFprRtl(fscratch, src_mode));
  }
  if (m1 == "s.s" || m1 == "swc1") {
    const int store_fpr = ParseFprNumber(ops1[0]);
    const std::string addr_rtx = FormatMemAddressRtl(ops1[1], "SI");
    if (store_fpr != fscratch || addr_rtx.empty()) {
      return "";
    }
    auto parsed_addr = RtlExpr::Parse(addr_rtx);
    if (!parsed_addr.ok()) {
      return "";
    }
    bool overlaps_earlyclobber = false;
    parsed_addr->Visit([&](const RtlExpr& node) {
      if (node.IsReg() && node.RegNo() == gscratch) {
        overlaps_earlyclobber = true;
      }
    });
    if (overlaps_earlyclobber) {
      return "";
    }
    const std::string_view mem_tag = is_volatile_mem ? "mem/v" : "mem";
    return absl::StrFormat("(parallel[ (set (%s:SI %s) (fix:SI %s)) (clobber %s) (clobber %s) ] )",
                           mem_tag, addr_rtx, FormatFprRtl(fsrc, src_mode),
                           FormatGprRtl(gscratch, "SI"), FormatFprRtl(fscratch, src_mode));
  }
  return "";
}

std::string InvertTwoLineDiConstLoad(std::string_view line0, std::string_view line1,
                                     bool require_nonneg_decimal) {
  auto strip_comment = [](std::string_view s) {
    const size_t hash_pos = s.find('#');
    if (hash_pos != std::string_view::npos) {
      s = s.substr(0, hash_pos);
    }
    return absl::StripAsciiWhitespace(s);
  };
  line0 = strip_comment(line0);
  line1 = strip_comment(line1);
  auto parse_decimal_li = [](std::string_view line, int* out_rd, int64_t* out_val) -> bool {
    size_t sp = 0;
    while (sp < line.size() && !absl::ascii_isspace(static_cast<unsigned char>(line[sp]))) {
      ++sp;
    }
    if (line.substr(0, sp) != "li") {
      return false;
    }
    const std::vector<std::string_view> ops = SplitOperands(line.substr(sp));
    if (ops.size() != 2 || absl::StrContains(ops[1], 'x') || absl::StrContains(ops[1], 'X')) {
      return false;
    }
    const int rd = ParseGprNumber(ops[0]);
    const auto val = ParseIntImmediate(ops[1]);
    if (rd < 2 || rd > 31 || !val.has_value()) {
      return false;
    }
    *out_rd = rd;
    *out_val = *val;
    return true;
  };

  int rd0 = -1;
  int rd1 = -1;
  int64_t hi = 0;
  int64_t lo = 0;
  if (!parse_decimal_li(line0, &rd0, &hi) || !parse_decimal_li(line1, &rd1, &lo)) {
    return "";
  }
  if ((rd0 % 2) != 0 || rd1 != rd0 + 1 || (hi == 0 && lo == 0)) {
    return "";
  }
  if (require_nonneg_decimal && hi < 0 && lo < 0) {
    return "";
  }
  const int32_t hi32 = static_cast<int32_t>(hi);
  const int32_t lo32 = static_cast<int32_t>(lo);
  if ((hi32 == 0 && lo32 > 0) || (hi32 == -1 && lo32 < 0)) {
    return absl::StrFormat("(set %s (const_int %d))", FormatGprRtl(rd0, "DI"), lo32);
  }
  // Mirrors `print-rtl.c:94-101`: `VOIDmode` omits the `:MODE` suffix.
  return absl::StrFormat("(set %s (const_double (cc0) %d %d))", FormatGprRtl(rd0, "DI"), lo32,
                         hi32);
}

std::string InvertTwoLineDfTransfer(std::string_view first_line, std::string_view second_line) {
  auto clean_line = [](std::string_view raw) {
    const size_t hash_pos = raw.find('#');
    if (hash_pos != std::string_view::npos) {
      raw = raw.substr(0, hash_pos);
    }
    return absl::StripAsciiWhitespace(raw);
  };
  first_line = clean_line(first_line);
  second_line = clean_line(second_line);
  if (first_line.empty() || second_line.empty()) {
    return "";
  }
  auto parse_cop1_xfer = [](std::string_view ln, std::string_view* out_mnem, int* out_gpr,
                            int* out_fpr) -> bool {
    size_t sp = 0;
    while (sp < ln.size() && !absl::ascii_isspace(static_cast<unsigned char>(ln[sp]))) {
      ++sp;
    }
    const std::string_view mnem = ln.substr(0, sp);
    if (mnem != "mtc1" && mnem != "mfc1") {
      return false;
    }
    const std::vector<std::string_view> ops = SplitOperands(ln.substr(sp));
    if (ops.size() != 2) {
      return false;
    }
    const int gpr = ParseGprNumber(ops[0]);
    const int fpr = ParseFprNumber(ops[1]);
    if (gpr < 0 || fpr < 0) {
      return false;
    }
    *out_mnem = mnem;
    *out_gpr = gpr;
    *out_fpr = fpr;
    return true;
  };
  std::string_view m0;
  std::string_view m1;
  int g0 = -1;
  int f0 = -1;
  int g1 = -1;
  int f1 = -1;
  if (!parse_cop1_xfer(first_line, &m0, &g0, &f0) || !parse_cop1_xfer(second_line, &m1, &g1, &f1) ||
      m0 != m1 || (f0 % 2) != 0 || f1 != f0 + 1) {
    return "";
  }
  if (m0 == "mtc1" && g0 == 0 && g1 == 0) {
    return absl::StrFormat("(set %s (const_double:DF (cc0) 0 0))", FormatFprRtl(f0, "DF"));
  }
  if (g1 >= 2 && (g1 % 2) == 0 && g0 == g1 + 1) {
    if (m0 == "mtc1") {
      return absl::StrFormat("(set %s %s)", FormatFprRtl(f0, "DF"), FormatGprRtl(g1, "DF"));
    }
    return absl::StrFormat("(set %s %s)", FormatGprRtl(g1, "DF"), FormatFprRtl(f0, "DF"));
  }
  return "";
}

std::string InvertMips1DiShift(std::string_view multi_line_asm) {
  std::vector<std::string_view> insns;
  for (std::string_view raw : absl::StrSplit(multi_line_asm, '\n')) {
    const size_t hash_pos = raw.find('#');
    if (hash_pos != std::string_view::npos) {
      raw = raw.substr(0, hash_pos);
    }
    raw = absl::StripAsciiWhitespace(raw);
    if (raw.empty() || absl::StartsWith(raw, ".set")) {
      continue;
    }
    insns.push_back(raw);
  }

  auto split_op = [](std::string_view line, std::string_view* out_mnem,
                     std::vector<std::string_view>* out_ops) {
    size_t sp = 0;
    while (sp < line.size() && !absl::ascii_isspace(static_cast<unsigned char>(line[sp]))) {
      ++sp;
    }
    *out_mnem = line.substr(0, sp);
    *out_ops = SplitOperands(line.substr(sp));
  };

  // 1. `*_internal2` (2-line constant shift by 32..63).
  if (insns.size() == 2) {
    std::string_view m0, m1;
    std::vector<std::string_view> o0, o1;
    split_op(insns[0], &m0, &o0);
    split_op(insns[1], &m1, &o1);
    if (o0.size() != 3 || (m1 == "move" ? o1.size() != 2 : o1.size() != 3)) {
      return "";
    }
    const int r0_dst = ParseGprNumber(o0[0]);
    const int r0_src = ParseGprNumber(o0[1]);
    const auto amt_mod32 = ParseIntImmediate(o0[2]);
    const int r1_dst = ParseGprNumber(o1[0]);
    if (r0_dst < 2 || r0_src < 2 || r1_dst < 2 || !amt_mod32.has_value() || *amt_mod32 < 0 ||
        *amt_mod32 > 31) {
      return "";
    }
    const int32_t full_amt = static_cast<int32_t>(32 + *amt_mod32);
    if (m0 == "sll" && m1 == "move" && (r0_dst % 2) == 0 && (r0_src % 2) == 1 &&
        r1_dst == r0_dst + 1 && ParseGprNumber(o1[1]) == 0) {
      return absl::StrFormat(
          "(parallel[ (set %s (ashift:DI %s (const_int %d))) (clobber (reg:SI 1 at)) ] )",
          FormatGprRtl(r0_dst, "DI"), FormatGprRtl(r0_src - 1, "DI"), full_amt);
    }
    if (m0 == "srl" && m1 == "move" && (r0_dst % 2) == 1 && (r0_src % 2) == 0 &&
        r1_dst == r0_dst - 1 && ParseGprNumber(o1[1]) == 0) {
      return absl::StrFormat(
          "(parallel[ (set %s (lshiftrt:DI %s (const_int %d))) (clobber (reg:SI 1 at)) ] )",
          FormatGprRtl(r1_dst, "DI"), FormatGprRtl(r0_src, "DI"), full_amt);
    }
    const auto sra_imm = (o1.size() == 3) ? ParseIntImmediate(o1[2]) : std::nullopt;
    if (m0 == "sra" && m1 == "sra" && (r0_dst % 2) == 1 && (r0_src % 2) == 0 &&
        r1_dst == r0_dst - 1 && ParseGprNumber(o1[1]) == r0_src && sra_imm.has_value() &&
        *sra_imm == 31) {
      return absl::StrFormat(
          "(parallel[ (set %s (ashiftrt:DI %s (const_int %d))) (clobber (reg:SI 1 at)) ] )",
          FormatGprRtl(r1_dst, "DI"), FormatGprRtl(r0_src, "DI"), full_amt);
    }
    return "";
  }

  // 2. `*_internal3` (4-line constant shift by 1..31).
  if (insns.size() == 4) {
    std::string_view m[4];
    std::vector<std::string_view> o[4];
    for (int k = 0; k < 4; ++k) {
      split_op(insns[k], &m[k], &o[k]);
      if (o[k].size() != 3) {
        return "";
      }
    }
    const auto amt0 = ParseIntImmediate(o[0][2]);
    const auto amt1 = ParseIntImmediate(o[1][2]);
    const auto amt3 = ParseIntImmediate(o[3][2]);
    if (!amt0.has_value() || !amt1.has_value() || !amt3.has_value() || *amt0 < 1 || *amt0 > 31 ||
        *amt0 != *amt3 || *amt1 != (32 - *amt0) || m[2] != "or") {
      return "";
    }
    const int r_scr = ParseGprNumber(o[1][0]);
    if (r_scr < 1 || ParseGprNumber(o[2][2]) != r_scr) {
      return "";
    }
    if (m[0] == "sll" && m[1] == "srl" && m[3] == "sll") {
      const int d0 = ParseGprNumber(o[0][0]);
      const int s1 = ParseGprNumber(o[0][1]);
      if (d0 >= 2 && (d0 % 2) == 0 && s1 >= 2 && (s1 % 2) == 0 &&
          ParseGprNumber(o[1][1]) == s1 + 1 && ParseGprNumber(o[2][0]) == d0 &&
          ParseGprNumber(o[2][1]) == d0 && ParseGprNumber(o[3][0]) == d0 + 1 &&
          ParseGprNumber(o[3][1]) == s1 + 1) {
        return absl::StrFormat("(parallel[ (set %s (ashift:DI %s (const_int %d))) (clobber %s) ] )",
                               FormatGprRtl(d0, "DI"), FormatGprRtl(s1, "DI"),
                               static_cast<int32_t>(*amt0), FormatGprRtl(r_scr, "SI"));
      }
    }
    if (m[0] == "srl" && m[1] == "sll" && (m[3] == "sra" || m[3] == "srl")) {
      const int d0_lo = ParseGprNumber(o[0][0]);
      const int s1_lo = ParseGprNumber(o[0][1]);
      const int d0 = d0_lo - 1;
      const int s1 = s1_lo - 1;
      if (d0 >= 2 && (d0_lo % 2) == 1 && s1 >= 2 && (s1_lo % 2) == 1 &&
          ParseGprNumber(o[1][1]) == s1 && ParseGprNumber(o[2][0]) == d0_lo &&
          ParseGprNumber(o[2][1]) == d0_lo && ParseGprNumber(o[3][0]) == d0 &&
          ParseGprNumber(o[3][1]) == s1) {
        const std::string_view rtl_op = (m[3] == "sra") ? "ashiftrt" : "lshiftrt";
        return absl::StrFormat("(parallel[ (set %s (%s:DI %s (const_int %d))) (clobber %s) ] )",
                               FormatGprRtl(d0, "DI"), rtl_op, FormatGprRtl(s1, "DI"),
                               static_cast<int32_t>(*amt0), FormatGprRtl(r_scr, "SI"));
      }
    }
    return "";
  }

  // 3. `*_internal` (14-item variable 64-bit shift with `1:`, `2:`, `3:` or
  // `.o`-disassembled `$L<a>:`, `$L<b>:`, `$L<c>:` labels).
  if (insns.size() == 15 && insns[2] == "nop") {
    insns.erase(insns.begin() + 2);
  }
  if (insns.size() == 14 && absl::EndsWith(insns[5], ":") && absl::EndsWith(insns[11], ":") &&
      absl::EndsWith(insns[13], ":")) {
    const bool is_numeric_local = (insns[5] == "1:" && insns[11] == "2:" && insns[13] == "3:");
    const std::string_view lbl_a = insns[5].substr(0, insns[5].size() - 1);
    const std::string_view lbl_b = insns[11].substr(0, insns[11].size() - 1);
    const std::string_view lbl_c = insns[13].substr(0, insns[13].size() - 1);
    auto is_local_sym_lbl = [](std::string_view s) {
      return (absl::StartsWith(s, "$L") || absl::StartsWith(s, ".L")) && s.size() > 2;
    };
    if (!is_numeric_local &&
        (!is_local_sym_lbl(lbl_a) || !is_local_sym_lbl(lbl_b) || !is_local_sym_lbl(lbl_c) ||
         lbl_a == lbl_b || lbl_b == lbl_c || lbl_a == lbl_c)) {
      return "";
    }
    const std::string_view exp_t_a = is_numeric_local ? std::string_view("1f") : lbl_a;
    const std::string_view exp_t_b = is_numeric_local ? std::string_view("2f") : lbl_b;
    const std::string_view exp_t_c = is_numeric_local ? std::string_view("3f") : lbl_c;

    std::string_view m0, m1, m2, m3, m4, m6, m7, m8, m9, m10, m12;
    std::vector<std::string_view> o0, o1, o2, o3, o4, o6, o7, o8, o9, o10, o12;
    split_op(insns[0], &m0, &o0);
    split_op(insns[1], &m1, &o1);
    split_op(insns[2], &m2, &o2);
    split_op(insns[3], &m3, &o3);
    split_op(insns[4], &m4, &o4);
    split_op(insns[6], &m6, &o6);
    split_op(insns[7], &m7, &o7);
    split_op(insns[8], &m8, &o8);
    split_op(insns[9], &m9, &o9);
    split_op(insns[10], &m10, &o10);
    split_op(insns[12], &m12, &o12);

    auto norm_var_shift = [](std::string_view m) -> std::string_view {
      if (m == "sllv") return "sll";
      if (m == "srlv") return "srl";
      if (m == "srav") return "sra";
      return m;
    };
    m2 = norm_var_shift(m2);
    m7 = norm_var_shift(m7);
    m9 = norm_var_shift(m9);
    m12 = norm_var_shift(m12);

    auto is_uncond_branch_to = [&](std::string_view m, absl::Span<const std::string_view> ops,
                                   std::string_view target) {
      if (m == "b" && ops.size() == 1 && ops[0] == target) {
        return true;
      }
      if (!is_numeric_local && m == "beq" && ops.size() == 3 && ParseGprNumber(ops[0]) == 0 &&
          ParseGprNumber(ops[1]) == 0 && ops[2] == target) {
        return true;
      }
      return false;
    };
    auto is_zero_move_to = [](std::string_view m, absl::Span<const std::string_view> ops,
                              int dst_reg) {
      if (m == "move" && ops.size() == 2) {
        return ParseGprNumber(ops[0]) == dst_reg && ParseGprNumber(ops[1]) == 0;
      }
      if ((m == "addu" || m == "or") && ops.size() == 3) {
        return ParseGprNumber(ops[0]) == dst_reg && ParseGprNumber(ops[1]) == 0 &&
               ParseGprNumber(ops[2]) == 0;
      }
      return false;
    };

    const auto c26 = (o0.size() == 3) ? ParseIntImmediate(o0[2]) : std::nullopt;
    if (m0 != "sll" || o0.size() != 3 || !c26.has_value() || *c26 != 26 || m1 != "bgez" ||
        o1.size() != 2 || o1[1] != exp_t_a || !is_uncond_branch_to(m3, o3, exp_t_c) ||
        m6 != "beq" || o6.size() != 3 || ParseGprNumber(o6[1]) != 0 || o6[2] != exp_t_b ||
        m8 != "subu" || o8.size() != 3 || ParseGprNumber(o8[1]) != 0 || m10 != "or" ||
        o10.size() != 3 || o2.size() != 3 || o7.size() != 3 || o9.size() != 3 || o12.size() != 3) {
      return "";
    }
    const int r3 = ParseGprNumber(o0[0]);
    const int r2 = ParseGprNumber(o0[1]);
    if (r3 < 1 || r2 < 1 || ParseGprNumber(o1[0]) != r3 || ParseGprNumber(o6[0]) != r3 ||
        ParseGprNumber(o8[0]) != r3 || ParseGprNumber(o8[2]) != r2 || ParseGprNumber(o9[0]) != r3 ||
        ParseGprNumber(o9[2]) != r3 || ParseGprNumber(o10[2]) != r3 ||
        ParseGprNumber(o2[2]) != r2 || ParseGprNumber(o7[2]) != r2 ||
        ParseGprNumber(o12[2]) != r2) {
      return "";
    }

    if (m2 == "sll" && m7 == "sll" && m9 == "srl" && m12 == "sll") {
      const int d0 = ParseGprNumber(o2[0]);
      const int s1_lo = ParseGprNumber(o2[1]);
      const int s1 = s1_lo - 1;
      if (d0 >= 2 && (d0 % 2) == 0 && s1 >= 2 && (s1_lo % 2) == 1 && d0 != s1 && r2 != d0 &&
          r2 != d0 + 1 && r3 != d0 && r3 != d0 + 1 && is_zero_move_to(m4, o4, d0 + 1) &&
          ParseGprNumber(o7[0]) == d0 && ParseGprNumber(o7[1]) == s1 &&
          ParseGprNumber(o9[1]) == s1_lo && ParseGprNumber(o10[0]) == d0 &&
          ParseGprNumber(o10[1]) == d0 && ParseGprNumber(o12[0]) == d0 + 1 &&
          ParseGprNumber(o12[1]) == s1_lo) {
        return absl::StrFormat("(parallel[ (set %s (ashift:DI %s %s)) (clobber %s) ] )",
                               FormatGprRtl(d0, "DI"), FormatGprRtl(s1, "DI"),
                               FormatGprRtl(r2, "SI"), FormatGprRtl(r3, "SI"));
      }
    }

    if ((m2 == "sra" || m2 == "srl") && m7 == "srl" && m9 == "sll" && m12 == m2) {
      const bool is_arith = (m2 == "sra");
      const int d0_lo = ParseGprNumber(o2[0]);
      const int s1 = ParseGprNumber(o2[1]);
      const int d0 = d0_lo - 1;
      bool fill_ok = false;
      if (is_arith) {
        const auto c31 = (o4.size() == 3) ? ParseIntImmediate(o4[2]) : std::nullopt;
        fill_ok = (m4 == "sra" && o4.size() == 3 && ParseGprNumber(o4[0]) == d0 &&
                   ParseGprNumber(o4[1]) == s1 && c31.has_value() && *c31 == 31);
      } else {
        fill_ok = is_zero_move_to(m4, o4, d0);
      }
      if (fill_ok && d0 >= 2 && (d0_lo % 2) == 1 && s1 >= 2 && (s1 % 2) == 0 && d0 != s1 &&
          r2 != d0 && r2 != d0 + 1 && r3 != d0 && r3 != d0 + 1 && ParseGprNumber(o7[0]) == d0_lo &&
          ParseGprNumber(o7[1]) == s1 + 1 && ParseGprNumber(o9[1]) == s1 &&
          ParseGprNumber(o10[0]) == d0_lo && ParseGprNumber(o10[1]) == d0_lo &&
          ParseGprNumber(o12[0]) == d0 && ParseGprNumber(o12[1]) == s1) {
        const std::string_view rtl_op = is_arith ? "ashiftrt" : "lshiftrt";
        return absl::StrFormat("(parallel[ (set %s (%s:DI %s %s)) (clobber %s) ] )",
                               FormatGprRtl(d0, "DI"), rtl_op, FormatGprRtl(s1, "DI"),
                               FormatGprRtl(r2, "SI"), FormatGprRtl(r3, "SI"));
      }
    }
  }
  return "";
}

bool ParseIntOffsetAndBaseReg(std::string_view mem_arg, int* out_base_reg, int32_t* out_offset) {
  mem_arg = absl::StripAsciiWhitespace(mem_arg);
  const size_t lparen = mem_arg.find('(');
  if (lparen == std::string_view::npos || !absl::EndsWith(mem_arg, ")")) {
    return false;
  }
  const std::string_view prefix = absl::StripAsciiWhitespace(mem_arg.substr(0, lparen));
  const std::string_view base_str =
      absl::StripAsciiWhitespace(mem_arg.substr(lparen + 1, mem_arg.size() - lparen - 2));
  const int base_reg = ParseGprNumber(base_str);
  if (base_reg < 0) {
    return false;
  }
  int32_t off = 0;
  if (!prefix.empty()) {
    const auto imm = ParseIntImmediate(prefix);
    if (!imm.has_value()) {
      return false;
    }
    off = static_cast<int32_t>(*imm);
  }
  *out_base_reg = base_reg;
  *out_offset = off;
  return true;
}

std::string InvertUnalignedBlockMove(std::string_view multi_line_asm) {
  std::vector<std::string_view> lines;
  for (std::string_view raw : absl::StrSplit(multi_line_asm, '\n')) {
    const size_t hash_pos = raw.find('#');
    if (hash_pos != std::string_view::npos) {
      raw = raw.substr(0, hash_pos);
    }
    raw = absl::StripAsciiWhitespace(raw);
    if (!raw.empty()) {
      lines.push_back(raw);
    }
  }
  if (lines.size() < 3) {
    return "";
  }

  auto parse_mem_insn = [](std::string_view expected_mnem, std::string_view line, int* out_reg,
                           int* out_base, int32_t* out_off) -> bool {
    size_t sp = 0;
    while (sp < line.size() && !absl::ascii_isspace(static_cast<unsigned char>(line[sp]))) {
      ++sp;
    }
    if (line.substr(0, sp) != expected_mnem) {
      return false;
    }
    const std::vector<std::string_view> ops = SplitOperands(line.substr(sp));
    if (ops.size() != 2) {
      return false;
    }
    const int reg = ParseGprNumber(ops[0]);
    if (reg < 0 || !ParseIntOffsetAndBaseReg(ops[1], out_base, out_off)) {
      return false;
    }
    *out_reg = reg;
    return true;
  };

  size_t idx = 0;
  int src_base = -1;
  int32_t src_off0 = 0;
  std::vector<int> word_regs;
  while (idx + 1 < lines.size() && word_regs.size() < 4) {
    int rl = -1;
    int bl = -1;
    int rr = -1;
    int br = -1;
    int32_t off_l = 0;
    int32_t off_r = 0;
    if (!parse_mem_insn("lwl", lines[idx], &rl, &bl, &off_l)) {
      break;
    }
    if (!parse_mem_insn("lwr", lines[idx + 1], &rr, &br, &off_r)) {
      return "";
    }
    if (word_regs.empty()) {
      src_base = bl;
      src_off0 = off_l;
    }
    const int32_t expected_off = src_off0 + 4 * static_cast<int32_t>(word_regs.size());
    if (rl != rr || bl != src_base || br != src_base || off_l != expected_off ||
        off_r != expected_off + 3) {
      return "";
    }
    word_regs.push_back(rl);
    idx += 2;
  }
  if (word_regs.empty()) {
    return "";
  }
  // Under `-mips1` (`config/mips/mips.c:2659-2664`), a `num == 1` unaligned
  // load batch emits `load_nop` (`lwl %0,%1\n\tlwr %0,%2%#`), appending a
  // single load-delay `nop` after `lwr`.
  const bool had_load_nop = (word_regs.size() == 1 && idx < lines.size() && lines[idx] == "nop");
  if (had_load_nop) {
    ++idx;
  }

  // `config/mips/mips.c:2617-2627`: halfword (`align == 2`) tail loads (`lh`).
  // Strictly excluded when `had_load_nop` is true (`mips.c:2659-2664` emits
  // `load_nop` only when `num == 1`).
  std::vector<int> half_regs;
  while (!had_load_nop && idx < lines.size() && word_regs.size() + half_regs.size() < 4) {
    int rh = -1;
    int bh = -1;
    int32_t off_h = 0;
    if (!parse_mem_insn("lh", lines[idx], &rh, &bh, &off_h)) {
      break;
    }
    const int32_t expected_off = src_off0 + 4 * static_cast<int32_t>(word_regs.size()) +
                                 2 * static_cast<int32_t>(half_regs.size());
    if (bh != src_base || off_h != expected_off) {
      return "";
    }
    half_regs.push_back(rh);
    ++idx;
  }

  // `config/mips/mips.c:2629-2639`: byte tail loads (`lb`).
  std::vector<int> byte_regs;
  while (!had_load_nop && idx < lines.size() &&
         word_regs.size() + half_regs.size() + byte_regs.size() < 4) {
    int rb = -1;
    int bb = -1;
    int32_t off_b = 0;
    if (!parse_mem_insn("lb", lines[idx], &rb, &bb, &off_b)) {
      break;
    }
    const int32_t expected_off = src_off0 + 4 * static_cast<int32_t>(word_regs.size()) +
                                 2 * static_cast<int32_t>(half_regs.size()) +
                                 static_cast<int32_t>(byte_regs.size());
    if (bb != src_base || off_b != expected_off) {
      return "";
    }
    byte_regs.push_back(rb);
    ++idx;
  }

  int dst_base = -1;
  int32_t dst_off0 = 0;
  int move_type = 0;  // 0 = BLOCK_MOVE_NORMAL, 1 = BLOCK_MOVE_NOT_LAST
  for (size_t i = 0; i < word_regs.size(); ++i) {
    if (idx >= lines.size()) {
      return "";
    }
    int r_swl = -1;
    int b_swl = -1;
    int32_t off_swl = 0;
    if (!parse_mem_insn("swl", lines[idx], &r_swl, &b_swl, &off_swl)) {
      return "";
    }
    if (i == 0) {
      dst_base = b_swl;
      dst_off0 = off_swl;
    }
    const int32_t expected_off = dst_off0 + 4 * static_cast<int32_t>(i);
    if (r_swl != word_regs[i] || b_swl != dst_base || off_swl != expected_off) {
      return "";
    }
    ++idx;
    if (i + 1 == word_regs.size() && half_regs.empty() && byte_regs.empty() &&
        idx == lines.size()) {
      move_type = 1;
      break;
    }
    if (idx >= lines.size()) {
      return "";
    }
    int r_swr = -1;
    int b_swr = -1;
    int32_t off_swr = 0;
    if (!parse_mem_insn("swr", lines[idx], &r_swr, &b_swr, &off_swr)) {
      return "";
    }
    if (r_swr != word_regs[i] || b_swr != dst_base || off_swr != expected_off + 3) {
      return "";
    }
    ++idx;
  }

  for (size_t j = 0; j < half_regs.size(); ++j) {
    if (j + 1 == half_regs.size() && byte_regs.empty() && idx == lines.size()) {
      move_type = 1;
      break;
    }
    if (idx >= lines.size()) {
      return "";
    }
    int r_sh = -1;
    int b_sh = -1;
    int32_t off_sh = 0;
    if (!parse_mem_insn("sh", lines[idx], &r_sh, &b_sh, &off_sh)) {
      return "";
    }
    const int32_t expected_off =
        dst_off0 + 4 * static_cast<int32_t>(word_regs.size()) + 2 * static_cast<int32_t>(j);
    if (r_sh != half_regs[j] || b_sh != dst_base || off_sh != expected_off) {
      return "";
    }
    ++idx;
  }

  for (size_t j = 0; j < byte_regs.size(); ++j) {
    if (j + 1 == byte_regs.size() && idx == lines.size()) {
      move_type = 1;
      break;
    }
    if (idx >= lines.size()) {
      return "";
    }
    int r_sb = -1;
    int b_sb = -1;
    int32_t off_sb = 0;
    if (!parse_mem_insn("sb", lines[idx], &r_sb, &b_sb, &off_sb)) {
      return "";
    }
    const int32_t expected_off = dst_off0 + 4 * static_cast<int32_t>(word_regs.size()) +
                                 2 * static_cast<int32_t>(half_regs.size()) +
                                 static_cast<int32_t>(j);
    if (r_sb != byte_regs[j] || b_sb != dst_base || off_sb != expected_off) {
      return "";
    }
    ++idx;
  }
  if (idx != lines.size()) {
    return "";
  }

  std::vector<int> clobber_regs = word_regs;
  clobber_regs.insert(clobber_regs.end(), half_regs.begin(), half_regs.end());
  clobber_regs.insert(clobber_regs.end(), byte_regs.begin(), byte_regs.end());
  for (int r : clobber_regs) {
    if (r == src_base || r == dst_base) {
      return "";
    }
  }
  constexpr std::array<int, 16> kCallerSavedAllocOrder = {2,  3,  4,  5,  6,  7,  8,  9,
                                                          10, 11, 12, 13, 14, 15, 24, 25};
  const int max_used_clobber = *std::max_element(clobber_regs.begin(), clobber_regs.end());
  for (int pass = 0; pass < 2 && clobber_regs.size() < 4; ++pass) {
    for (int cand : kCallerSavedAllocOrder) {
      if ((pass == 0 && cand <= max_used_clobber) || cand == src_base || cand == dst_base ||
          std::find(clobber_regs.begin(), clobber_regs.end(), cand) != clobber_regs.end()) {
        continue;
      }
      clobber_regs.push_back(cand);
      if (clobber_regs.size() == 4) {
        break;
      }
    }
  }

  const std::string dst_addr =
      (dst_off0 == 0)
          ? FormatGprRtl(dst_base, "SI")
          : absl::StrFormat("(plus:SI %s (const_int %d))", FormatGprRtl(dst_base, "SI"), dst_off0);
  const std::string src_addr =
      (src_off0 == 0)
          ? FormatGprRtl(src_base, "SI")
          : absl::StrFormat("(plus:SI %s (const_int %d))", FormatGprRtl(src_base, "SI"), src_off0);
  const int32_t total_bytes =
      static_cast<int32_t>(4 * word_regs.size() + 2 * half_regs.size() + byte_regs.size());
  const int align = half_regs.empty() ? 1 : 2;
  return absl::StrFormat(
      "(parallel[ (set (mem:BLK %s) (mem:BLK %s)) "
      "(clobber %s) (clobber %s) (clobber %s) (clobber %s) "
      "(use (const_int %d)) (use (const_int %d)) (use (const_int %d)) ] )",
      dst_addr, src_addr, FormatGprRtl(clobber_regs[0], "SI"), FormatGprRtl(clobber_regs[1], "SI"),
      FormatGprRtl(clobber_regs[2], "SI"), FormatGprRtl(clobber_regs[3], "SI"), total_bytes, align,
      move_type);
}

std::string InvertFloatingPointFinalScanInsn(std::string_view mnemonic,
                                             absl::Span<const std::string_view> ops) {
  if (mnemonic == "li.s" || mnemonic == "li.d") {
    if (ops.size() != 2) {
      return "";
    }
    const std::string_view mode = (mnemonic == "li.d") ? "DF" : "SF";
    const int fpr = ParseFprNumber(ops[0]);
    const int gpr = (fpr < 0) ? ParseGprNumber(ops[0]) : -1;
    if (fpr < 0 && gpr < 1) {
      return "";
    }
    const std::string dst_rtx = (fpr >= 0) ? FormatFprRtl(fpr, mode) : FormatGprRtl(gpr, mode);
    const std::string val_str(ops[1]);
    char* endptr = nullptr;
    const double d = std::strtod(val_str.c_str(), &endptr);
    if (endptr == val_str.c_str() || *endptr != '\0') {
      return "";
    }
    const uint64_t bits = absl::bit_cast<uint64_t>(d);
    const int32_t lo = static_cast<int32_t>(bits & 0xffffffffu);
    const int32_t hi = static_cast<int32_t>(bits >> 32);
    return absl::StrFormat("(set %s (const_double:%s (cc0) %d %d))", dst_rtx, mode, lo, hi);
  }

  if (mnemonic == "mov.s" || mnemonic == "mov.d") {
    if (ops.size() != 2) {
      return "";
    }
    const std::string_view mode = (mnemonic == "mov.d") ? "DF" : "SF";
    const int fd = ParseFprNumber(ops[0]);
    const int fs = ParseFprNumber(ops[1]);
    if (fd < 0 || fs < 0) {
      return "";
    }
    return absl::StrFormat("(set %s %s)", FormatFprRtl(fd, mode), FormatFprRtl(fs, mode));
  }

  if (mnemonic == "mfc1" || mnemonic == "dmfc1") {
    if (ops.size() != 2) {
      return "";
    }
    const std::string_view mode = (mnemonic == "dmfc1") ? "DF" : "SF";
    const int rt = ParseGprNumber(ops[0]);
    const int fs = ParseFprNumber(ops[1]);
    if (rt < 0 || fs < 0) {
      return "";
    }
    return absl::StrFormat("(set %s %s)", FormatGprRtl(rt, mode), FormatFprRtl(fs, mode));
  }

  if (mnemonic == "mtc1" || mnemonic == "dmtc1") {
    if (ops.size() != 2) {
      return "";
    }
    const std::string_view mode = (mnemonic == "dmtc1") ? "DF" : "SF";
    const int rt = ParseGprNumber(ops[0]);
    const int fs = ParseFprNumber(ops[1]);
    if (rt < 0 || fs < 0) {
      return "";
    }
    if (rt == 0 && mnemonic == "mtc1") {
      return absl::StrFormat("(set %s (const_double:SF (cc0) 0 0))", FormatFprRtl(fs, "SF"));
    }
    return absl::StrFormat("(set %s %s)", FormatFprRtl(fs, mode), FormatGprRtl(rt, mode));
  }

  if (mnemonic == "cfc1") {
    if (ops.size() != 2) {
      return "";
    }
    const int rt = ParseGprNumber(ops[0]);
    if (rt < 0 || (ops[1] != "$31" && ops[1] != "$fcr31")) {
      return "";
    }
    return absl::StrFormat("(set %s (reg:SI 67 $fcr31))", FormatGprRtl(rt, "SI"));
  }

  if (mnemonic == "ctc1") {
    if (ops.size() != 2) {
      return "";
    }
    const int rt = ParseGprNumber(ops[0]);
    if (rt < 0 || (ops[1] != "$31" && ops[1] != "$fcr31")) {
      return "";
    }
    return absl::StrFormat("(set (reg:SI 67 $fcr31) %s)", FormatGprRtl(rt, "SI"));
  }

  if (mnemonic == "add.s" || mnemonic == "add.d" || mnemonic == "sub.s" || mnemonic == "sub.d" ||
      mnemonic == "mul.s" || mnemonic == "mul.d" || mnemonic == "div.s" || mnemonic == "div.d") {
    if (ops.size() != 3) {
      return "";
    }
    const std::string_view mode = absl::EndsWith(mnemonic, ".d") ? "DF" : "SF";
    const int fd = ParseFprNumber(ops[0]);
    const int fs = ParseFprNumber(ops[1]);
    const int ft = ParseFprNumber(ops[2]);
    if (fd < 0 || fs < 0 || ft < 0) {
      return "";
    }
    const std::string_view rtl_op =
        absl::StartsWith(mnemonic, "add")
            ? "plus"
            : (absl::StartsWith(mnemonic, "sub")
                   ? "minus"
                   : (absl::StartsWith(mnemonic, "mul") ? "mult" : "div"));
    return absl::StrFormat("(set %s (%s:%s %s %s))", FormatFprRtl(fd, mode), rtl_op, mode,
                           FormatFprRtl(fs, mode), FormatFprRtl(ft, mode));
  }

  if (mnemonic == "abs.s" || mnemonic == "abs.d" || mnemonic == "neg.s" || mnemonic == "neg.d" ||
      mnemonic == "sqrt.s" || mnemonic == "sqrt.d") {
    if (ops.size() != 2) {
      return "";
    }
    const std::string_view mode = absl::EndsWith(mnemonic, ".d") ? "DF" : "SF";
    const int fd = ParseFprNumber(ops[0]);
    const int fs = ParseFprNumber(ops[1]);
    if (fd < 0 || fs < 0) {
      return "";
    }
    const std::string_view rtl_op = absl::StartsWith(mnemonic, "abs")
                                        ? "abs"
                                        : (absl::StartsWith(mnemonic, "neg") ? "neg" : "sqrt");
    return absl::StrFormat("(set %s (%s:%s %s))", FormatFprRtl(fd, mode), rtl_op, mode,
                           FormatFprRtl(fs, mode));
  }

  if (mnemonic == "cvt.d.s") {
    if (ops.size() != 2) {
      return "";
    }
    const int fd = ParseFprNumber(ops[0]);
    const int fs = ParseFprNumber(ops[1]);
    if (fd < 0 || fs < 0) {
      return "";
    }
    return absl::StrFormat("(set %s (float_extend:DF %s))", FormatFprRtl(fd, "DF"),
                           FormatFprRtl(fs, "SF"));
  }

  if (mnemonic == "cvt.s.d") {
    if (ops.size() != 2) {
      return "";
    }
    const int fd = ParseFprNumber(ops[0]);
    const int fs = ParseFprNumber(ops[1]);
    if (fd < 0 || fs < 0) {
      return "";
    }
    return absl::StrFormat("(set %s (float_truncate:SF %s))", FormatFprRtl(fd, "SF"),
                           FormatFprRtl(fs, "DF"));
  }

  if (mnemonic == "cvt.s.w" || mnemonic == "cvt.d.w") {
    if (ops.size() != 2) {
      return "";
    }
    const std::string_view mode = (mnemonic == "cvt.s.w") ? "SF" : "DF";
    const int fd = ParseFprNumber(ops[0]);
    const int fs = ParseFprNumber(ops[1]);
    if (fd < 0 || fs < 0) {
      return "";
    }
    return absl::StrFormat("(set %s (float:%s %s))", FormatFprRtl(fd, mode), mode,
                           FormatGprRtl(2, "SI"));
  }

  if (mnemonic == "trunc.w.s" || mnemonic == "trunc.w.d") {
    // `config/mips/mips.md:2485-2532` (`fix_truncdfsi2` / `fix_truncsfsi2`):
    // standalone 1-line `trunc.w.{s,d} %0,%1,%2` is `which_alternative == 1`
    // (`"=d,*f,R,o"` / `"=f,*X,f,f"`). Operand 3 carries constraint `*X`, so
    // `local-alloc.c:353-355` (`alloc_qty_for_scratch`, `case 'X': return;`)
    // never allocates a hard register for it — it remains `(scratch:SF/DF)`.
    if (ops.size() == 3) {
      const std::string_view src_mode = (mnemonic == "trunc.w.d") ? "DF" : "SF";
      const int fd = ParseFprNumber(ops[0]);
      const int fs = ParseFprNumber(ops[1]);
      const int scratch_gpr = ParseGprNumber(ops[2]);
      if (fd < 0 || fs < 0 || scratch_gpr < 0) {
        return "";
      }
      return absl::StrFormat(
          "(parallel[ (set %s (fix:SI %s)) (clobber %s) (clobber (scratch:%s)) ] )",
          FormatFprRtl(fd, "SI"), FormatFprRtl(fs, src_mode), FormatGprRtl(scratch_gpr, "SI"),
          src_mode);
    }
    if (ops.size() == 2) {
      const std::string_view src_mode = (mnemonic == "trunc.w.d") ? "DF" : "SF";
      const int fd = ParseFprNumber(ops[0]);
      const int fs = ParseFprNumber(ops[1]);
      if (fd < 0 || fs < 0) {
        return "";
      }
      return absl::StrFormat(
          "(parallel[ (set %s (fix:SI %s)) (clobber %s) (clobber (scratch:%s)) ] )",
          FormatFprRtl(fd, "SI"), FormatFprRtl(fs, src_mode), FormatGprRtl(1, "SI"), src_mode);
    }
    return "";
  }

  if (absl::StartsWith(mnemonic, "c.") &&
      (absl::EndsWith(mnemonic, ".s") || absl::EndsWith(mnemonic, ".d"))) {
    if (ops.size() != 2) {
      return "";
    }
    const std::string_view mode = absl::EndsWith(mnemonic, ".d") ? "DF" : "SF";
    const std::string_view cond = mnemonic.substr(2, mnemonic.size() - 4);
    const int fs = ParseFprNumber(ops[0]);
    const int ft = ParseFprNumber(ops[1]);
    if (fs < 0 || ft < 0) {
      return "";
    }
    std::string_view rtl_cmp;
    if (cond == "eq" || cond == "seq") {
      rtl_cmp = "eq";
    } else if (cond == "lt" || cond == "olt" || cond == "ult") {
      rtl_cmp = "lt";
    } else if (cond == "le" || cond == "ole" || cond == "ule") {
      rtl_cmp = "le";
    } else if (cond == "gt") {
      rtl_cmp = "gt";
    } else if (cond == "ge") {
      rtl_cmp = "ge";
    } else if (cond == "ne" || cond == "neq") {
      rtl_cmp = "ne";
    } else {
      return "";
    }
    return absl::StrFormat("(set (reg:CC_FP 67 $fcr31) (%s:CC_FP %s %s))", rtl_cmp,
                           FormatFprRtl(fs, mode), FormatFprRtl(ft, mode));
  }

  return "";
}

// Group 1–4: Unconditional jumps, returns, calls, integer branches, and FP branches.
std::optional<std::string> InvertFinalScanControlFlowInsn(std::string_view mnemonic,
                                                          absl::Span<const std::string_view> ops) {
  if (mnemonic == "j" || mnemonic == "jr" || mnemonic == "b") {
    if (ops.size() != 1) {
      return std::string();
    }
    const int reg = ParseGprNumber(ops[0]);
    if (reg >= 0) {
      if (mnemonic == "b") {
        return std::string();
      }
      if (reg == 31) {
        return std::string("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
      }
      return absl::StrFormat("(set (pc) %s)", FormatGprRtl(reg, "SI"));
    }
    if (mnemonic == "jr") {
      return std::string();
    }
    std::string lbl_tok;
    if (IsLocalLabelName(ops[0], &lbl_tok)) {
      return absl::StrFormat("(set (pc) (label_ref %s))", lbl_tok);
    }
    return std::string();
  }

  if (mnemonic == "jal" || mnemonic == "jalr") {
    std::string_view target_op;
    if (ops.size() == 1) {
      target_op = ops[0];
    } else if (ops.size() == 2) {
      if (ParseGprNumber(ops[0]) != 31) {
        return std::string();
      }
      target_op = ops[1];
    } else {
      return std::string();
    }
    const int reg = ParseGprNumber(target_op);
    if (reg >= 0) {
      return absl::StrFormat(
          "(parallel[ (call (mem:SI %s) (const_int 0)) (clobber (reg:SI 31 ra)) ] )",
          FormatGprRtl(reg, "SI"));
    }
    if (mnemonic == "jal" && IsValidSymbolOrLabelIdentifier(target_op)) {
      return absl::StrFormat(
          "(parallel[ (call (mem:SI (symbol_ref:SI (\"%s\"))) (const_int 0)) "
          "(clobber (reg:SI 31 ra)) ] )",
          target_op);
    }
    return std::string();
  }

  if (mnemonic == "beq" || mnemonic == "bne" || mnemonic == "beql" || mnemonic == "bnel" ||
      mnemonic == "beqz" || mnemonic == "bnez" || mnemonic == "beqzl" || mnemonic == "bnezl") {
    const bool likely = absl::EndsWith(mnemonic, "l");
    const bool zero_form = absl::StartsWith(mnemonic, "beqz") || absl::StartsWith(mnemonic, "bnez");
    const std::string_view cmp_code = absl::StartsWith(mnemonic, "beq") ? "eq" : "ne";
    int rs = -1;
    int rt = 0;
    std::string lbl_tok;
    if (zero_form) {
      if (ops.size() != 2) {
        return std::string();
      }
      rs = ParseGprNumber(ops[0]);
      if (!IsLocalLabelName(ops[1], &lbl_tok)) {
        return std::string();
      }
    } else {
      if (ops.size() != 3) {
        return std::string();
      }
      rs = ParseGprNumber(ops[0]);
      rt = ParseGprNumber(ops[1]);
      if (rt < 0) {
        if (const auto imm = ParseIntImmediate(ops[1]); imm.has_value() && *imm == 0) {
          rt = 0;
        }
      }
      if (!IsLocalLabelName(ops[2], &lbl_tok)) {
        return std::string();
      }
    }
    if (rs < 0 || rt < 0) {
      return std::string();
    }
    const std::string rhs = (rt == 0) ? "(const_int 0)" : FormatGprRtl(rt, "SI");
    const std::string core =
        absl::StrFormat("(set (pc) (if_then_else (%s:SI %s %s) (label_ref %s) (pc)))", cmp_code,
                        FormatGprRtl(rs, "SI"), rhs, lbl_tok);
    return likely ? absl::StrFormat("(jump_insn/u %s)", core) : core;
  }

  if (mnemonic == "bgtz" || mnemonic == "blez" || mnemonic == "bltz" || mnemonic == "bgez" ||
      mnemonic == "bgtzl" || mnemonic == "blezl" || mnemonic == "bltzl" || mnemonic == "bgezl") {
    if (ops.size() != 2) {
      return std::string();
    }
    const bool likely = absl::EndsWith(mnemonic, "l");
    const int rs = ParseGprNumber(ops[0]);
    std::string lbl_tok;
    if (rs < 0 || !IsLocalLabelName(ops[1], &lbl_tok)) {
      return std::string();
    }
    const std::string_view cmp_code =
        absl::StartsWith(mnemonic, "bgtz")
            ? "gt"
            : (absl::StartsWith(mnemonic, "blez")
                   ? "le"
                   : (absl::StartsWith(mnemonic, "bltz") ? "lt" : "ge"));
    const std::string core =
        absl::StrFormat("(set (pc) (if_then_else (%s:SI %s (const_int 0)) (label_ref %s) (pc)))",
                        cmp_code, FormatGprRtl(rs, "SI"), lbl_tok);
    return likely ? absl::StrFormat("(jump_insn/u %s)", core) : core;
  }

  if (mnemonic == "bc1t" || mnemonic == "bc1f" || mnemonic == "bc1tl" || mnemonic == "bc1fl") {
    if (ops.size() != 1) {
      return std::string();
    }
    std::string lbl_tok;
    if (!IsLocalLabelName(ops[0], &lbl_tok)) {
      return std::string();
    }
    const bool likely = absl::EndsWith(mnemonic, "l");
    const bool is_true = absl::StartsWith(mnemonic, "bc1t");
    const std::string_view cmp_code = is_true ? "ne" : "eq";
    const std::string core = absl::StrFormat(
        "(set (pc) (if_then_else (%s:CC_FP (reg:CC_FP 67 $fcr31) (const_int 0)) "
        "(label_ref %s) (pc)))",
        cmp_code, lbl_tok);
    return likely ? absl::StrFormat("(jump_insn/u %s)", core) : core;
  }

  return std::nullopt;
}

// Group 5: Moves, constant loads, and address loads (`move`, `li`, `dli`, `lui`, `la`, `dla`).
std::optional<std::string> InvertFinalScanMoveOrConstInsn(std::string_view mnemonic,
                                                          absl::Span<const std::string_view> ops) {
  if (mnemonic == "move") {
    if (ops.size() != 2) {
      return std::string();
    }
    const int rd = ParseGprNumber(ops[0]);
    const int rs = ParseGprNumber(ops[1]);
    if (rd < 0 || rs < 0) {
      return std::string();
    }
    if (rs == 0) {
      return absl::StrFormat("(set %s (const_int 0))", FormatGprRtl(rd, "SI"));
    }
    return absl::StrFormat("(set %s %s)", FormatGprRtl(rd, "SI"), FormatGprRtl(rs, "SI"));
  }

  if (mnemonic == "li" || mnemonic == "dli") {
    if (ops.size() != 2) {
      return std::string();
    }
    const std::string_view mode = (mnemonic == "dli") ? "DI" : "SI";
    const int rd = ParseGprNumber(ops[0]);
    const auto imm = ParseIntImmediate(ops[1]);
    if (rd < 0 || !imm.has_value()) {
      return std::string();
    }
    return absl::StrFormat("(set %s (const_int %d))", FormatGprRtl(rd, mode),
                           static_cast<int32_t>(*imm));
  }

  if (mnemonic == "lui") {
    if (ops.size() != 2) {
      return std::string();
    }
    const int rd = ParseGprNumber(ops[0]);
    if (rd < 0) {
      return std::string();
    }
    if (absl::StartsWith(ops[1], "%hi(") && absl::EndsWith(ops[1], ")")) {
      const std::string hi_rtx = FormatSymbolicAddressExpr(ops[1], "SI");
      if (hi_rtx.empty()) {
        return std::string();
      }
      return absl::StrFormat("(set %s %s)", FormatGprRtl(rd, "SI"), hi_rtx);
    }
    const auto imm = ParseIntImmediate(ops[1]);
    if (!imm.has_value()) {
      return std::string();
    }
    const int32_t shifted = static_cast<int32_t>(static_cast<uint32_t>(*imm) << 16);
    return absl::StrFormat("(set %s (const_int %d))", FormatGprRtl(rd, "SI"), shifted);
  }

  if (mnemonic == "la" || mnemonic == "dla") {
    if (ops.size() != 2) {
      return std::string();
    }
    const std::string_view mode = (mnemonic == "dla") ? "DI" : "SI";
    const int rd = ParseGprNumber(ops[0]);
    const std::string addr_rtx = FormatMemAddressRtl(ops[1], mode);
    if (rd < 0 || addr_rtx.empty()) {
      return std::string();
    }
    return absl::StrFormat("(set %s %s)", FormatGprRtl(rd, mode), addr_rtx);
  }

  return std::nullopt;
}

// Group 6: Integer ALU & comparisons (`add*`, `sub*`, `neg*`, `and*`, `or*`, `xor*`,
// `nor`, `not`, `slt*`).
std::optional<std::string> InvertFinalScanIntAluInsn(std::string_view mnemonic,
                                                     absl::Span<const std::string_view> ops) {
  if (mnemonic == "addu" || mnemonic == "addiu" || mnemonic == "add" || mnemonic == "addi" ||
      mnemonic == "daddu" || mnemonic == "daddiu" || mnemonic == "dadd" || mnemonic == "daddi") {
    if (ops.size() != 3) {
      return std::string();
    }
    const std::string_view mode = absl::StartsWith(mnemonic, "d") ? "DI" : "SI";
    const int rd = ParseGprNumber(ops[0]);
    const int rs = ParseGprNumber(ops[1]);
    if (rd < 0 || rs < 0) {
      return std::string();
    }
    if (rs == 0) {
      if (const auto imm = ParseIntImmediate(ops[2]); imm.has_value()) {
        return absl::StrFormat("(set %s (const_int %d))", FormatGprRtl(rd, mode),
                               static_cast<int32_t>(*imm));
      }
    }
    const int rt = ParseGprNumber(ops[2]);
    if (rt >= 0) {
      if (rt == 0 && (mnemonic == "addiu" || mnemonic == "addi" || mnemonic == "daddiu" ||
                      mnemonic == "daddi")) {
        return absl::StrFormat("(set %s (plus:%s %s (const_int 0)))", FormatGprRtl(rd, mode), mode,
                               FormatGprRtl(rs, mode));
      }
      return absl::StrFormat("(set %s (plus:%s %s %s))", FormatGprRtl(rd, mode), mode,
                             FormatGprRtl(rs, mode), FormatGprRtl(rt, mode));
    }
    if (const auto imm = ParseIntImmediate(ops[2]); imm.has_value()) {
      return absl::StrFormat("(set %s (plus:%s %s (const_int %d)))", FormatGprRtl(rd, mode), mode,
                             FormatGprRtl(rs, mode), static_cast<int32_t>(*imm));
    }
    if (absl::StartsWith(ops[2], "%lo(") && absl::EndsWith(ops[2], ")")) {
      const std::string sym_rtx =
          FormatSymbolicAddressExpr(ops[2].substr(4, ops[2].size() - 5), mode);
      if (sym_rtx.empty()) {
        return std::string();
      }
      return absl::StrFormat("(set %s (lo_sum:%s %s %s))", FormatGprRtl(rd, mode), mode,
                             FormatGprRtl(rs, mode), sym_rtx);
    }
    const std::string sym_rtx = FormatSymbolicAddressExpr(ops[2], mode);
    if (!sym_rtx.empty()) {
      return absl::StrFormat("(set %s (plus:%s %s %s))", FormatGprRtl(rd, mode), mode,
                             FormatGprRtl(rs, mode), sym_rtx);
    }
    return std::string();
  }

  if (mnemonic == "subu" || mnemonic == "sub" || mnemonic == "dsubu" || mnemonic == "dsub") {
    if (ops.size() != 3) {
      return std::string();
    }
    const std::string_view mode = absl::StartsWith(mnemonic, "d") ? "DI" : "SI";
    const int rd = ParseGprNumber(ops[0]);
    const int rs = ParseGprNumber(ops[1]);
    if (rd < 0 || rs < 0) {
      return std::string();
    }
    const int rt = ParseGprNumber(ops[2]);
    if (rt >= 0) {
      if (rs == 0) {
        return absl::StrFormat("(set %s (neg:%s %s))", FormatGprRtl(rd, mode), mode,
                               FormatGprRtl(rt, mode));
      }
      return absl::StrFormat("(set %s (minus:%s %s %s))", FormatGprRtl(rd, mode), mode,
                             FormatGprRtl(rs, mode), FormatGprRtl(rt, mode));
    }
    if (const auto imm = ParseIntImmediate(ops[2]); imm.has_value()) {
      return absl::StrFormat("(set %s (minus:%s %s (const_int %d)))", FormatGprRtl(rd, mode), mode,
                             FormatGprRtl(rs, mode), static_cast<int32_t>(*imm));
    }
    return std::string();
  }

  if (mnemonic == "negu" || mnemonic == "neg" || mnemonic == "dnegu" || mnemonic == "dneg") {
    if (ops.size() != 2) {
      return std::string();
    }
    const std::string_view mode = absl::StartsWith(mnemonic, "d") ? "DI" : "SI";
    const int rd = ParseGprNumber(ops[0]);
    const int rs = ParseGprNumber(ops[1]);
    if (rd < 0 || rs < 0) {
      return std::string();
    }
    return absl::StrFormat("(set %s (neg:%s %s))", FormatGprRtl(rd, mode), mode,
                           FormatGprRtl(rs, mode));
  }

  if (mnemonic == "and" || mnemonic == "andi" || mnemonic == "or" || mnemonic == "ori" ||
      mnemonic == "xor" || mnemonic == "xori") {
    if (ops.size() != 3) {
      return std::string();
    }
    const int rd = ParseGprNumber(ops[0]);
    const int rs = ParseGprNumber(ops[1]);
    if (rd < 0 || rs < 0) {
      return std::string();
    }
    const std::string_view rtl_op = absl::StartsWith(mnemonic, "and")
                                        ? "and"
                                        : (absl::StartsWith(mnemonic, "or") ? "ior" : "xor");
    const int rt = ParseGprNumber(ops[2]);
    if (rt >= 0) {
      return absl::StrFormat("(set %s (%s:SI %s %s))", FormatGprRtl(rd, "SI"), rtl_op,
                             FormatGprRtl(rs, "SI"), FormatGprRtl(rt, "SI"));
    }
    if (const auto imm = ParseIntImmediate(ops[2]); imm.has_value()) {
      return absl::StrFormat("(set %s (%s:SI %s (const_int %d)))", FormatGprRtl(rd, "SI"), rtl_op,
                             FormatGprRtl(rs, "SI"), static_cast<int32_t>(*imm));
    }
    return std::string();
  }

  if (mnemonic == "nor") {
    if (ops.size() != 3) {
      return std::string();
    }
    const int rd = ParseGprNumber(ops[0]);
    const int rs = ParseGprNumber(ops[1]);
    const int rt = ParseGprNumber(ops[2]);
    if (rd < 0 || rs < 0 || rt < 0) {
      return std::string();
    }
    if (rs == 0 && rt != 0) {
      return absl::StrFormat("(set %s (not:SI %s))", FormatGprRtl(rd, "SI"),
                             FormatGprRtl(rt, "SI"));
    }
    if (rt == 0 && rs != 0) {
      return absl::StrFormat("(set %s (not:SI %s))", FormatGprRtl(rd, "SI"),
                             FormatGprRtl(rs, "SI"));
    }
    return absl::StrFormat("(set %s (not:SI (ior:SI %s %s)))", FormatGprRtl(rd, "SI"),
                           FormatGprRtl(rs, "SI"), FormatGprRtl(rt, "SI"));
  }

  if (mnemonic == "not") {
    if (ops.size() != 2) {
      return std::string();
    }
    const int rd = ParseGprNumber(ops[0]);
    const int rs = ParseGprNumber(ops[1]);
    if (rd < 0 || rs < 0) {
      return std::string();
    }
    return absl::StrFormat("(set %s (not:SI %s))", FormatGprRtl(rd, "SI"), FormatGprRtl(rs, "SI"));
  }

  if (mnemonic == "slt" || mnemonic == "slti" || mnemonic == "sltu" || mnemonic == "sltiu") {
    if (ops.size() != 3) {
      return std::string();
    }
    const int rd = ParseGprNumber(ops[0]);
    const int rs = ParseGprNumber(ops[1]);
    if (rd < 0 || rs < 0) {
      return std::string();
    }
    const bool is_unsigned = absl::StartsWith(mnemonic, "sltu") || mnemonic == "sltiu";
    const int rt = ParseGprNumber(ops[2]);
    if (rt >= 0) {
      if (rs == 0) {
        const std::string_view zero_cmp = is_unsigned ? "ne" : "gt";
        return absl::StrFormat("(set %s (%s:SI %s (const_int 0)))", FormatGprRtl(rd, "SI"),
                               zero_cmp, FormatGprRtl(rt, "SI"));
      }
      const std::string_view rtl_op = is_unsigned ? "ltu" : "lt";
      return absl::StrFormat("(set %s (%s:SI %s %s))", FormatGprRtl(rd, "SI"), rtl_op,
                             FormatGprRtl(rs, "SI"), FormatGprRtl(rt, "SI"));
    }
    if (const auto imm = ParseIntImmediate(ops[2]); imm.has_value()) {
      if (is_unsigned && *imm == 1) {
        return absl::StrFormat("(set %s (eq:SI %s (const_int 0)))", FormatGprRtl(rd, "SI"),
                               FormatGprRtl(rs, "SI"));
      }
      const std::string_view rtl_op = is_unsigned ? "ltu" : "lt";
      return absl::StrFormat("(set %s (%s:SI %s (const_int %d)))", FormatGprRtl(rd, "SI"), rtl_op,
                             FormatGprRtl(rs, "SI"), static_cast<int32_t>(*imm));
    }
    return std::string();
  }

  return std::nullopt;
}

// Group 7: Shifts (`sll*`, `sra*`, `srl*`, `dsll*`, `dsra*`, `dsrl*`).
std::optional<std::string> InvertFinalScanShiftInsn(std::string_view mnemonic,
                                                    absl::Span<const std::string_view> ops) {
  if (mnemonic != "sll" && mnemonic != "sllv" && mnemonic != "sra" && mnemonic != "srav" &&
      mnemonic != "srl" && mnemonic != "srlv" && mnemonic != "dsll" && mnemonic != "dsll32" &&
      mnemonic != "dsllv" && mnemonic != "dsra" && mnemonic != "dsra32" && mnemonic != "dsrav" &&
      mnemonic != "dsrl" && mnemonic != "dsrl32" && mnemonic != "dsrlv") {
    return std::nullopt;
  }
  if (ops.size() != 3) {
    return std::string();
  }
  const bool is_64 = absl::StartsWith(mnemonic, "d");
  const bool plus_32 = absl::EndsWith(mnemonic, "32");
  const std::string_view mode = is_64 ? "DI" : "SI";
  const std::string_view base_mnem = is_64 ? mnemonic.substr(1) : mnemonic;
  const std::string_view rtl_op =
      absl::StartsWith(base_mnem, "sll")
          ? "ashift"
          : (absl::StartsWith(base_mnem, "sra") ? "ashiftrt" : "lshiftrt");
  const int rd = ParseGprNumber(ops[0]);
  const int rt = ParseGprNumber(ops[1]);
  if (rd < 0 || rt < 0) {
    return std::string();
  }
  const int rs = ParseGprNumber(ops[2]);
  if (rs >= 0 && !plus_32) {
    return absl::StrFormat("(set %s (%s:%s %s %s))", FormatGprRtl(rd, mode), rtl_op, mode,
                           FormatGprRtl(rt, mode), FormatGprRtl(rs, "SI"));
  }
  if (const auto sa = ParseIntImmediate(ops[2]); sa.has_value()) {
    const int32_t shift_amt = static_cast<int32_t>(*sa) + (plus_32 ? 32 : 0);
    return absl::StrFormat("(set %s (%s:%s %s (const_int %d)))", FormatGprRtl(rd, mode), rtl_op,
                           mode, FormatGprRtl(rt, mode), shift_amt);
  }
  return std::string();
}

// Group 8: Multiply, divide, and HI/LO transfers (`mult*`, `div*`, `rem*`, `mf*`, `mt*`).
std::optional<std::string> InvertFinalScanMulDivHiLoInsn(std::string_view mnemonic,
                                                         absl::Span<const std::string_view> ops) {
  if (mnemonic == "mult" || mnemonic == "multu" || mnemonic == "dmult" || mnemonic == "dmultu") {
    if (ops.size() != 2) {
      return std::string();
    }
    const int rs = ParseGprNumber(ops[0]);
    const int rt = ParseGprNumber(ops[1]);
    if (rs < 0 || rt < 0) {
      return std::string();
    }
    if (mnemonic == "mult" || mnemonic == "multu") {
      const std::string_view ext_op = (mnemonic == "multu") ? "zero_extend" : "sign_extend";
      return absl::StrFormat(
          "(parallel[ (set (reg:SI 64 hi) (truncate:SI (lshiftrt:DI "
          "(mult:DI (%s:DI %s) (%s:DI %s)) (const_int 32)))) "
          "(clobber (reg:SI 65 lo)) (clobber (reg:SI 66 accum)) ] )",
          ext_op, FormatGprRtl(rs, "SI"), ext_op, FormatGprRtl(rt, "SI"));
    }
    const std::string_view ext_op = (mnemonic == "dmultu") ? "zero_extend" : "sign_extend";
    return absl::StrFormat("(set (reg:TI 64 hi) (mult:TI (%s:TI %s) (%s:TI %s)))", ext_op,
                           FormatGprRtl(rs, "DI"), ext_op, FormatGprRtl(rt, "DI"));
  }

  if (mnemonic == "div" || mnemonic == "divu" || mnemonic == "rem" || mnemonic == "remu" ||
      mnemonic == "ddiv" || mnemonic == "ddivu" || mnemonic == "drem" || mnemonic == "dremu") {
    const bool is_64 = absl::StartsWith(mnemonic, "d") && mnemonic != "div" && mnemonic != "divu";
    const std::string_view mode = is_64 ? "DI" : "SI";
    const std::string_view base_mnem = is_64 ? mnemonic.substr(1) : mnemonic;
    if (ops.size() == 2 && (base_mnem == "div" || base_mnem == "divu")) {
      const int rs = ParseGprNumber(ops[0]);
      const int rt = ParseGprNumber(ops[1]);
      if (rs <= 0 || rt < 0) {
        return std::string();
      }
      const std::string_view div_op = (base_mnem == "divu") ? "udiv" : "div";
      const std::string_view mod_op = (base_mnem == "divu") ? "umod" : "mod";
      return absl::StrFormat(
          "(parallel[ (set (reg:%s 65 lo) (%s:%s %s %s)) "
          "(set (reg:%s 64 hi) (%s:%s %s %s)) (clobber (reg:%s 66 accum)) ] )",
          mode, div_op, mode, FormatGprRtl(rs, mode), FormatGprRtl(rt, mode), mode, mod_op, mode,
          FormatGprRtl(rs, mode), FormatGprRtl(rt, mode), mode);
    }
    if (ops.size() == 3) {
      const int rd = ParseGprNumber(ops[0]);
      const int rs = ParseGprNumber(ops[1]);
      const int rt = ParseGprNumber(ops[2]);
      if (rd < 0 || rs < 0 || rt < 0) {
        return std::string();
      }
      const std::string_view rtl_op =
          base_mnem == "div"
              ? "div"
              : (base_mnem == "divu" ? "udiv" : (base_mnem == "rem" ? "mod" : "umod"));
      return absl::StrFormat(
          "(parallel[ (set %s (%s:%s %s %s)) "
          "(clobber (reg:%s 65 lo)) (clobber (reg:%s 64 hi)) (clobber (reg:%s 66 accum)) ] )",
          FormatGprRtl(rd, mode), rtl_op, mode, FormatGprRtl(rs, mode), FormatGprRtl(rt, mode),
          mode, mode, mode);
    }
    return std::string();
  }

  if (mnemonic == "mflo" || mnemonic == "mfhi") {
    if (ops.size() != 1) {
      return std::string();
    }
    const int rd = ParseGprNumber(ops[0]);
    if (rd < 0) {
      return std::string();
    }
    const std::string_view hilo = (mnemonic == "mflo") ? "(reg:SI 65 lo)" : "(reg:SI 64 hi)";
    return absl::StrFormat("(set %s %s)", FormatGprRtl(rd, "SI"), hilo);
  }

  if (mnemonic == "mtlo" || mnemonic == "mthi") {
    if (ops.size() != 1) {
      return std::string();
    }
    const int rs = ParseGprNumber(ops[0]);
    if (rs < 0) {
      return std::string();
    }
    const std::string_view hilo = (mnemonic == "mtlo") ? "(reg:SI 65 lo)" : "(reg:SI 64 hi)";
    if (rs == 0) {
      return absl::StrFormat("(set %s (const_int 0))", hilo);
    }
    return absl::StrFormat("(set %s %s)", hilo, FormatGprRtl(rs, "SI"));
  }

  return std::nullopt;
}

// Group 9: Integer loads & stores (`lw`, `sw`, `lh`, `lhu`, `sh`, `lb`, `lbu`,
// `sb`, `lwu`, `ld`, `sd`, `ulw`, `usw`, `swr`).
std::optional<std::string> InvertFinalScanIntMemInsn(std::string_view mnemonic,
                                                     absl::Span<const std::string_view> ops,
                                                     std::string_view mem_tag) {
  if (mnemonic == "lw" || mnemonic == "lh" || mnemonic == "lhu" || mnemonic == "lb" ||
      mnemonic == "lbu" || mnemonic == "lwu" || mnemonic == "ld") {
    if (ops.size() != 2) {
      return std::string();
    }
    const int rt = ParseGprNumber(ops[0]);
    const std::string addr_rtx = FormatMemAddressRtl(ops[1], "SI");
    if (rt < 0 || addr_rtx.empty()) {
      return std::string();
    }
    if (mnemonic == "lw") {
      return absl::StrFormat("(set %s (%s:SI %s))", FormatGprRtl(rt, "SI"), mem_tag, addr_rtx);
    }
    if (mnemonic == "ld") {
      return absl::StrFormat("(set %s (%s:DI %s))", FormatGprRtl(rt, "DI"), mem_tag, addr_rtx);
    }
    if (mnemonic == "lwu") {
      return absl::StrFormat("(set %s (zero_extend:DI (%s:SI %s)))", FormatGprRtl(rt, "DI"),
                             mem_tag, addr_rtx);
    }
    const std::string_view mem_mode = (mnemonic == "lh" || mnemonic == "lhu") ? "HI" : "QI";
    const std::string_view ext_op =
        (mnemonic == "lhu" || mnemonic == "lbu") ? "zero_extend" : "sign_extend";
    return absl::StrFormat("(set %s (%s:SI (%s:%s %s)))", FormatGprRtl(rt, "SI"), ext_op, mem_tag,
                           mem_mode, addr_rtx);
  }

  if (mnemonic == "sw" || mnemonic == "sh" || mnemonic == "sb" || mnemonic == "sd") {
    if (ops.size() != 2) {
      return std::string();
    }
    const int rt = ParseGprNumber(ops[0]);
    const std::string addr_rtx = FormatMemAddressRtl(ops[1], "SI");
    if (rt < 0 || addr_rtx.empty()) {
      return std::string();
    }
    const std::string_view mode =
        mnemonic == "sw" ? "SI" : (mnemonic == "sh" ? "HI" : (mnemonic == "sb" ? "QI" : "DI"));
    const std::string src_rtx = (rt == 0) ? "(const_int 0)" : FormatGprRtl(rt, mode);
    return absl::StrFormat("(set (%s:%s %s) %s)", mem_tag, mode, addr_rtx, src_rtx);
  }

  if (mnemonic == "ulw") {
    if (ops.size() != 2) {
      return std::string();
    }
    const int rt = ParseGprNumber(ops[0]);
    const std::string addr_rtx = FormatMemAddressRtl(ops[1], "SI");
    if (rt < 0 || addr_rtx.empty()) {
      return std::string();
    }
    return absl::StrFormat("(set %s (unspec:SI [(%s:QI %s)] 0))", FormatGprRtl(rt, "SI"), mem_tag,
                           addr_rtx);
  }

  if (mnemonic == "usw") {
    if (ops.size() != 2) {
      return std::string();
    }
    const int rt = ParseGprNumber(ops[0]);
    const std::string addr_rtx = FormatMemAddressRtl(ops[1], "SI");
    if (rt < 0 || addr_rtx.empty()) {
      return std::string();
    }
    const std::string src_rtx = (rt == 0) ? "(const_int 0)" : FormatGprRtl(rt, "SI");
    return absl::StrFormat("(set (%s:QI %s) (unspec:QI [%s] 1))", mem_tag, addr_rtx, src_rtx);
  }

  if (mnemonic == "swr") {
    if (ops.size() != 2) {
      return std::string();
    }
    const int rt = ParseGprNumber(ops[0]);
    int base_reg = -1;
    int32_t off = 0;
    if (rt < 0 || !ParseIntOffsetAndBaseReg(ops[1], &base_reg, &off) || rt == base_reg) {
      return std::string();
    }
    const int32_t dst_off = off - 3;
    const std::string dst_addr =
        (dst_off == 0)
            ? FormatGprRtl(base_reg, "SI")
            : absl::StrFormat("(plus:SI %s (const_int %d))", FormatGprRtl(base_reg, "SI"), dst_off);
    const std::string base_rtx = FormatGprRtl(base_reg, "SI");
    return absl::StrFormat(
        "(parallel[ (set (%s:BLK %s) (%s:BLK %s)) "
        "(clobber %s) (clobber %s) (clobber %s) (clobber %s) "
        "(use (const_int 4)) (use (const_int 1)) (use (const_int 2)) ] )",
        mem_tag, dst_addr, mem_tag, base_rtx, FormatGprRtl(rt, "SI"), base_rtx, base_rtx, base_rtx);
  }

  return std::nullopt;
}

// Group 10: Floating-point loads & stores (`l.s`, `lwc1`, `l.d`, `ldc1`, `s.s`, `swc1`,
// `s.d`, `sdc1`).
std::optional<std::string> InvertFinalScanFpMemInsn(std::string_view mnemonic,
                                                    absl::Span<const std::string_view> ops,
                                                    std::string_view mem_tag) {
  if (mnemonic == "l.s" || mnemonic == "lwc1" || mnemonic == "l.d" || mnemonic == "ldc1") {
    if (ops.size() != 2) {
      return std::string();
    }
    const std::string_view mode = (mnemonic == "l.d" || mnemonic == "ldc1") ? "DF" : "SF";
    const int fpr = ParseFprNumber(ops[0]);
    const std::string addr_rtx = FormatMemAddressRtl(ops[1], "SI");
    if (fpr < 0 || addr_rtx.empty()) {
      return std::string();
    }
    return absl::StrFormat("(set %s (%s:%s %s))", FormatFprRtl(fpr, mode), mem_tag, mode, addr_rtx);
  }

  if (mnemonic == "s.s" || mnemonic == "swc1" || mnemonic == "s.d" || mnemonic == "sdc1") {
    if (ops.size() != 2) {
      return std::string();
    }
    const std::string_view mode = (mnemonic == "s.d" || mnemonic == "sdc1") ? "DF" : "SF";
    const int fpr = ParseFprNumber(ops[0]);
    const std::string addr_rtx = FormatMemAddressRtl(ops[1], "SI");
    if (fpr < 0 || addr_rtx.empty()) {
      return std::string();
    }
    return absl::StrFormat("(set (%s:%s %s) %s)", mem_tag, mode, addr_rtx, FormatFprRtl(fpr, mode));
  }

  return std::nullopt;
}

}  // namespace

std::string InvertFinalScanInsn(std::string_view asm_line_x) {
  std::string_view trimmed_full = absl::StripAsciiWhitespace(asm_line_x);
  if (trimmed_full.empty()) {
    return "";
  }

  // Check for multi-line instruction outputs (`floatsisf2`/`floatsidf2`, `fix_trunc*`,
  // `!TARGET_64BIT` `DImode` loads/shifts, or `movstrsi`).
  if (const size_t nl_pos = trimmed_full.find('\n'); nl_pos != std::string_view::npos) {
    const std::string_view first_line = trimmed_full.substr(0, nl_pos);
    const std::string_view second_line = trimmed_full.substr(nl_pos + 1);
    if (second_line.find('\n') == std::string_view::npos) {
      if (std::string float_si = InvertTwoLineFloatSi(first_line, second_line); !float_si.empty()) {
        return float_si;
      }
      if (std::string trunc_w = InvertTwoLineTruncW(first_line, second_line); !trunc_w.empty()) {
        return trunc_w;
      }
      if (std::string di_li =
              InvertTwoLineDiConstLoad(first_line, second_line, /*require_nonneg_decimal=*/false);
          !di_li.empty()) {
        return di_li;
      }
      if (std::string df_xfer = InvertTwoLineDfTransfer(first_line, second_line);
          !df_xfer.empty()) {
        return df_xfer;
      }
    }
    if (std::string di_shift = InvertMips1DiShift(trimmed_full); !di_shift.empty()) {
      return di_shift;
    }
    return InvertUnalignedBlockMove(trimmed_full);
  }

  std::string_view line = trimmed_full;
  const size_t comment_pos = line.find('#');
  if (comment_pos != std::string_view::npos) {
    line = absl::StripAsciiWhitespace(line.substr(0, comment_pos));
  }
  if (line.empty() || line.front() == '.' || line.back() == ':') {
    return "";
  }

  bool is_volatile_mem = false;
  if (absl::StartsWith(line, "%{") && absl::EndsWith(line, "%}")) {
    line = absl::StripAsciiWhitespace(line.substr(2, line.size() - 4));
    is_volatile_mem = true;
  }

  if (line == "nop") {
    return "(const_int 0)";
  }

  size_t sp = 0;
  while (sp < line.size() && !absl::ascii_isspace(static_cast<unsigned char>(line[sp]))) {
    ++sp;
  }
  const std::string_view mnemonic = line.substr(0, sp);
  const std::string_view args_str = absl::StripAsciiWhitespace(line.substr(sp));
  const std::vector<std::string_view> ops = SplitOperands(args_str);
  if (ops.empty()) {
    return "";
  }
  for (std::string_view op : ops) {
    if (op.empty()) {
      return "";
    }
  }

  const std::string_view mem_tag = is_volatile_mem ? "mem/v" : "mem";
  if (auto r = InvertFinalScanControlFlowInsn(mnemonic, ops); r.has_value()) {
    return std::move(*r);
  }
  if (auto r = InvertFinalScanMoveOrConstInsn(mnemonic, ops); r.has_value()) {
    return std::move(*r);
  }
  if (auto r = InvertFinalScanIntAluInsn(mnemonic, ops); r.has_value()) {
    return std::move(*r);
  }
  if (auto r = InvertFinalScanShiftInsn(mnemonic, ops); r.has_value()) {
    return std::move(*r);
  }
  if (auto r = InvertFinalScanMulDivHiLoInsn(mnemonic, ops); r.has_value()) {
    return std::move(*r);
  }
  if (auto r = InvertFinalScanIntMemInsn(mnemonic, ops, mem_tag); r.has_value()) {
    return std::move(*r);
  }
  if (auto r = InvertFinalScanFpMemInsn(mnemonic, ops, mem_tag); r.has_value()) {
    return std::move(*r);
  }
  return InvertFloatingPointFinalScanInsn(mnemonic, ops);
}

namespace {

bool ExprContainsCall(const RtlExpr& expr) {
  bool found = false;
  expr.Visit([&](const RtlExpr& node) {
    if (node.op == RtlOp::kCall || node.op == RtlOp::kCallInsn) {
      found = true;
    }
  });
  return found;
}

bool IsReturnOrJumpPattern(const RtlExpr& pat) {
  if (pat.op == RtlOp::kReturn || pat.op == RtlOp::kJumpInsn) {
    return true;
  }
  if (pat.IsSet() && pat.SetDest().op == RtlOp::kPc) {
    return true;
  }
  if (pat.op == RtlOp::kParallel && !pat.children.empty()) {
    return IsReturnOrJumpPattern(pat.children[0]);
  }
  return false;
}

const RtlExpr* UnwrapActiveControlPattern(const RtlExpr& pat) {
  const RtlExpr* cur = &pat;
  if (cur->op == RtlOp::kSequence && !cur->children.empty()) {
    cur = &cur->children[0];
  }
  if ((cur->op == RtlOp::kJumpInsn || cur->op == RtlOp::kCallInsn || cur->op == RtlOp::kInsn) &&
      !cur->children.empty()) {
    cur = &cur->children[0];
  }
  return cur;
}

bool IsTerminalReturnOrIndirectJump(const RtlExpr& pat) {
  const RtlExpr* core = UnwrapActiveControlPattern(pat);
  if (core->op == RtlOp::kParallel && !core->children.empty()) {
    core = &core->children[0];
  }
  if (core->op == RtlOp::kReturn) {
    return true;
  }
  if (core->IsSet() && core->SetDest().op == RtlOp::kPc && core->SetSrc().IsReg()) {
    return true;
  }
  return false;
}

std::optional<std::string> ExtractBranchTargetLabel(const RtlExpr& pat, bool* is_conditional) {
  *is_conditional = false;
  const RtlExpr* core = UnwrapActiveControlPattern(pat);
  if (core->op == RtlOp::kParallel && !core->children.empty()) {
    core = &core->children[0];
  }
  if (!core->IsSet() || core->SetDest().op != RtlOp::kPc) {
    return std::nullopt;
  }
  const RtlExpr& src = core->SetSrc();
  if (src.op == RtlOp::kLabelRef && !src.str_val.empty()) {
    return src.str_val;
  }
  if (src.op == RtlOp::kIfThenElse && src.children.size() == 3) {
    *is_conditional = true;
    if (src.children[1].op == RtlOp::kLabelRef && !src.children[1].str_val.empty()) {
      return src.children[1].str_val;
    }
    if (src.children[2].op == RtlOp::kLabelRef && !src.children[2].str_val.empty()) {
      return src.children[2].str_val;
    }
  }
  return std::nullopt;
}

void RewriteDataLabelRefsInAst(RtlExpr* expr,
                               const absl::btree_map<std::string, size_t>& label_to_block,
                               const absl::btree_set<std::string>& jt_tokens,
                               bool allow_direct_label_ref, bool* modified) {
  if (expr->op == RtlOp::kLabelRef && expr->children.empty() && allow_direct_label_ref) {
    auto it = label_to_block.find(expr->str_val);
    if (it != label_to_block.end()) {
      *modified = true;
      *expr = RtlExpr::MakeSymbolicLabelRef(absl::StrFormat("__blk_%zu", it->second), expr->mode);
      return;
    }
    if (!jt_tokens.contains(expr->str_val)) {
      std::string_view num_part = expr->str_val;
      if (absl::StartsWith(num_part, "L")) {
        num_part.remove_prefix(1);
        int32_t lbl_num = 0;
        if (absl::SimpleAtoi(num_part, &lbl_num) && lbl_num >= 0 && lbl_num < 100000) {
          *modified = true;
          *expr = RtlExpr::MakeSymbolicLabelRef(absl::StrCat("L", 100000 + lbl_num), expr->mode);
        }
      }
    }
    return;
  }

  const bool child_allow_direct = allow_direct_label_ref || expr->op == RtlOp::kHigh ||
                                  expr->op == RtlOp::kLoSum || expr->op == RtlOp::kInsn;

  for (size_t idx = 0; idx < expr->children.size(); ++idx) {
    const bool elem_allow = child_allow_direct || (expr->op == RtlOp::kSequence && idx > 0);
    RewriteDataLabelRefsInAst(&expr->children[idx], label_to_block, jt_tokens, elem_allow,
                              modified);
  }
}

void RewriteSpecificLabelRefInAst(RtlExpr* expr, std::string_view from_token,
                                  std::string_view to_token, bool* modified) {
  if (expr->op == RtlOp::kLabelRef && expr->children.empty() && expr->str_val == from_token) {
    *modified = true;
    *expr = RtlExpr::MakeSymbolicLabelRef(std::string(to_token), expr->mode);
    return;
  }
  for (RtlExpr& child : expr->children) {
    RewriteSpecificLabelRefInAst(&child, from_token, to_token, modified);
  }
}

bool IsTableJumpCoreExpr(const RtlExpr& core) {
  return core.IsParallel() && core.children.size() == 2 && core.children[0].IsSet() &&
         core.children[0].SetDest().op == RtlOp::kPc && core.children[0].SetSrc().IsReg() &&
         core.children[1].op == RtlOp::kUse && core.children[1].children.size() == 1 &&
         core.children[1].children[0].op == RtlOp::kLabelRef;
}

void RewriteBranchTargetLabelInAst(RtlExpr* pat, std::string_view new_label_tok, bool* modified) {
  RtlExpr* cur = pat;
  if (cur->op == RtlOp::kSequence && !cur->children.empty()) {
    cur = &cur->children[0];
  }
  if ((cur->op == RtlOp::kJumpInsn || cur->op == RtlOp::kInsn) && !cur->children.empty()) {
    cur = &cur->children[0];
  }
  if (cur->op == RtlOp::kParallel && !cur->children.empty()) {
    cur = &cur->children[0];
  }
  if (!cur->IsSet() || cur->SetDest().op != RtlOp::kPc) {
    return;
  }
  RtlExpr& src = cur->children[1];
  if (src.op == RtlOp::kLabelRef && !src.str_val.empty()) {
    if (src.str_val != new_label_tok) {
      src = RtlExpr::MakeSymbolicLabelRef(std::string(new_label_tok), src.mode);
      *modified = true;
    }
    return;
  }
  if (src.op == RtlOp::kIfThenElse && src.children.size() == 3) {
    for (size_t arm : {size_t{1}, size_t{2}}) {
      if (src.children[arm].op == RtlOp::kLabelRef && !src.children[arm].str_val.empty() &&
          src.children[arm].str_val != new_label_tok) {
        src.children[arm] =
            RtlExpr::MakeSymbolicLabelRef(std::string(new_label_tok), src.children[arm].mode);
        *modified = true;
      }
    }
  }
}

void CanonicalizeCfgLabels(RtlControlFlowGraph* cfg) {
  const size_t num_blocks = cfg->rpo_blocks.size();
  if (num_blocks == 0) {
    return;
  }
  std::vector<bool> block_needs_label(num_blocks, false);
  std::vector<bool> block_has_tablejump(num_blocks, false);
  std::vector<std::string> old_tablejump_token(num_blocks);

  for (size_t b = 0; b < num_blocks; ++b) {
    const auto& blk = cfg->rpo_blocks[b];
    if (blk.has_label) {
      block_needs_label[b] = true;
    }
    bool ends_with_uncond = false;
    if (!blk.instructions.empty()) {
      auto parsed = ParsePatternAndNotes(blk.instructions.back());
      if (parsed.ok()) {
        const RtlExpr* core = UnwrapActiveControlPattern(parsed->pattern);
        if (IsTableJumpCoreExpr(*core)) {
          ends_with_uncond = true;
          block_has_tablejump[b] = true;
          old_tablejump_token[b] = core->children[1].children[0].str_val;
          for (size_t t : blk.addr_vec_targets) {
            if (t < num_blocks) {
              block_needs_label[t] = true;
            }
          }
        } else {
          bool is_cond = false;
          if (ExtractBranchTargetLabel(parsed->pattern, &is_cond).has_value() && !is_cond) {
            ends_with_uncond = true;
          } else if (IsTerminalReturnOrIndirectJump(parsed->pattern)) {
            ends_with_uncond = true;
          }
        }
      }
    }
    if (blk.successors.size() >= 2 && blk.addr_vec_targets.empty()) {
      size_t target_b = blk.successors[0];
      if (target_b == b + 1) {
        target_b = blk.successors[1];
      }
      if (target_b < num_blocks) {
        block_needs_label[target_b] = true;
      }
    }
    for (size_t succ : blk.successors) {
      if (succ < num_blocks && (succ != b + 1 || ends_with_uncond)) {
        block_needs_label[succ] = true;
      }
    }
  }

  std::vector<std::string> block_label_token(num_blocks);
  absl::flat_hash_map<std::string, std::string> tablejump_token_remap;
  size_t next_lbl_idx = 0;
  for (size_t b = 0; b < num_blocks; ++b) {
    cfg->rpo_blocks[b].has_label = block_needs_label[b];
    if (block_needs_label[b]) {
      block_label_token[b] = absl::StrCat("L", next_lbl_idx++);
    }
    if (block_has_tablejump[b]) {
      std::string new_tbl_tok = absl::StrCat("L", next_lbl_idx++);
      if (!old_tablejump_token[b].empty()) {
        tablejump_token_remap[old_tablejump_token[b]] = std::move(new_tbl_tok);
      }
    }
  }

  for (size_t b = 0; b < num_blocks; ++b) {
    RtlBasicBlock& blk = cfg->rpo_blocks[b];
    bool modified_blk = false;
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      auto parsed = ParsePatternAndNotes(blk.instructions[i]);
      if (!parsed.ok()) {
        continue;
      }
      bool modified_insn = false;
      if (!tablejump_token_remap.empty()) {
        auto remap_fn = [&tablejump_token_remap, &modified_insn](RtlExpr& node) {
          if (node.op == RtlOp::kLabelRef && node.children.empty() && !node.str_val.empty()) {
            auto it = tablejump_token_remap.find(node.str_val);
            if (it != tablejump_token_remap.end() && node.str_val != it->second) {
              node = RtlExpr::MakeSymbolicLabelRef(it->second, node.mode);
              modified_insn = true;
            }
          }
        };
        parsed->pattern.Mutate(remap_fn);
        for (RtlRegNote& note : parsed->reg_notes) {
          note.datum.Mutate(remap_fn);
        }
      }
      if (i + 1 == blk.instructions.size() && !block_has_tablejump[b] && !blk.successors.empty()) {
        const size_t target_b = blk.successors[0];
        if (target_b < num_blocks && !block_label_token[target_b].empty()) {
          RewriteBranchTargetLabelInAst(&parsed->pattern, block_label_token[target_b],
                                        &modified_insn);
        }
      }
      if (modified_insn) {
        blk.instructions[i] = parsed->ToGccPrintRtlString();
        modified_blk = true;
      }
    }
    if (modified_blk) {
      blk.SyncRtlInsnsFromInstructions();
    }
  }
}

// Marks `SYMBOL_REF`s referencing constant-pool labels (`CONSTANT_POOL_ADDRESS_P`,
// `/u`) and any enclosing `MEM` (`RTX_UNCHANGING_P`, `/u`) on the structured
// `RtlExpr` AST.
bool MarkConstantPoolRefsInAst(RtlExpr* expr, const absl::btree_set<std::string>& pool_labels,
                               bool* modified) {
  if (expr->op == RtlOp::kSymbolRef && pool_labels.contains(expr->str_val)) {
    if (!expr->flags.unchanging) {
      expr->flags.unchanging = true;
      *modified = true;
    }
    return true;
  }
  bool child_has_pool_sym = false;
  for (RtlExpr& child : expr->children) {
    if (MarkConstantPoolRefsInAst(&child, pool_labels, modified)) {
      child_has_pool_sym = true;
    }
  }
  if (expr->op == RtlOp::kMem && child_has_pool_sym && !expr->flags.unchanging) {
    expr->flags.unchanging = true;
    *modified = true;
  }
  return child_has_pool_sym;
}

bool IsUnassignedIndirectJumpBlock(const RtlBasicBlock& blk) {
  if (blk.instructions.empty() || !blk.addr_vec_targets.empty()) {
    return false;
  }
  auto last_parsed = ParsePatternAndNotes(blk.instructions.back());
  if (!last_parsed.ok()) {
    return false;
  }
  const RtlExpr* core = UnwrapActiveControlPattern(last_parsed->pattern);
  return core->IsSet() && core->SetDest().op == RtlOp::kPc && core->SetSrc().IsReg();
}

using RegJtTaint = std::array<absl::flat_hash_set<size_t>, 32>;

absl::flat_hash_set<size_t> EvalExprJtTaint(
    const RtlExpr& expr, const RegJtTaint& state,
    const absl::btree_map<std::string, size_t>& token_to_jt_idx) {
  if (expr.op == RtlOp::kLabelRef && !expr.str_val.empty()) {
    if (const auto it = token_to_jt_idx.find(expr.str_val); it != token_to_jt_idx.end()) {
      return {it->second};
    }
    return {};
  }
  if (expr.IsReg()) {
    const int r = expr.RegNo();
    if (r > 0 && r < 32) {
      return state[r];
    }
    return {};
  }
  if (expr.op == RtlOp::kLoSum && expr.children.size() == 2) {
    return EvalExprJtTaint(expr.children[1], state, token_to_jt_idx);
  }
  absl::flat_hash_set<size_t> out;
  for (const RtlExpr& child : expr.children) {
    const absl::flat_hash_set<size_t> child_taint = EvalExprJtTaint(child, state, token_to_jt_idx);
    out.insert(child_taint.begin(), child_taint.end());
  }
  return out;
}

void ClobberCallerSavedJtTaint(RegJtTaint* state) {
  for (int r = 1; r <= 15; ++r) {
    (*state)[r].clear();
  }
  (*state)[24].clear();
  (*state)[25].clear();
  (*state)[31].clear();
}

void StepSinglePatternJtTaint(const RtlExpr& pat, RegJtTaint* state,
                              const absl::btree_map<std::string, size_t>& token_to_jt_idx) {
  if (ExprContainsCall(pat)) {
    ClobberCallerSavedJtTaint(state);
    if (pat.IsSet() && pat.SetDest().IsReg()) {
      const int dst = pat.SetDest().RegNo();
      if (dst > 0 && dst < 32) {
        (*state)[dst].clear();
      }
    }
    return;
  }
  if (pat.IsSet()) {
    if (pat.SetDest().IsReg()) {
      const int dst = pat.SetDest().RegNo();
      if (dst > 0 && dst < 32) {
        (*state)[dst] = EvalExprJtTaint(pat.SetSrc(), *state, token_to_jt_idx);
      }
    }
    return;
  }
  if (pat.IsParallel()) {
    const RegJtTaint pre = *state;
    for (const RtlExpr& elem : pat.children) {
      if (elem.op == RtlOp::kClobber && !elem.children.empty() && elem.children[0].IsReg()) {
        const int dst = elem.children[0].RegNo();
        if (dst > 0 && dst < 32) {
          (*state)[dst].clear();
        }
      }
    }
    for (const RtlExpr& elem : pat.children) {
      if (elem.IsSet() && elem.SetDest().IsReg()) {
        const int dst = elem.SetDest().RegNo();
        if (dst > 0 && dst < 32) {
          (*state)[dst] = EvalExprJtTaint(elem.SetSrc(), pre, token_to_jt_idx);
        }
      }
    }
    return;
  }
  if (pat.op == RtlOp::kClobber && !pat.children.empty() && pat.children[0].IsReg()) {
    const int dst = pat.children[0].RegNo();
    if (dst > 0 && dst < 32) {
      (*state)[dst].clear();
    }
  }
}

void DisambiguateAndAttachJumpTables(absl::Span<const Stage0ResolvedJumpTable> jump_tables,
                                     const absl::btree_map<std::string, size_t>& label_to_block,
                                     std::vector<RtlBasicBlock>* blocks_ptr) {
  std::vector<RtlBasicBlock>& blocks = *blocks_ptr;
  if (jump_tables.empty() || blocks.empty()) {
    return;
  }

  struct ValidJumpTable {
    std::string table_label_token;
    std::vector<size_t> resolved_targets;
  };
  std::vector<ValidJumpTable> valid_jts;
  absl::btree_map<std::string, size_t> token_to_jt_idx;
  for (const Stage0ResolvedJumpTable& jt : jump_tables) {
    if (jt.table_label_token.empty() || jt.target_labels.empty()) {
      continue;
    }
    std::vector<size_t> resolved_targets;
    resolved_targets.reserve(jt.target_labels.size());
    bool all_resolved = true;
    for (const std::string& raw_lbl : jt.target_labels) {
      std::string_view key = raw_lbl;
      if (absl::StartsWith(key, "$L")) {
        key.remove_prefix(1);
      }
      const auto it = label_to_block.find(key);
      if (it == label_to_block.end()) {
        all_resolved = false;
        break;
      }
      resolved_targets.push_back(it->second);
    }
    if (!all_resolved || resolved_targets.empty()) {
      continue;
    }
    const size_t idx = valid_jts.size();
    token_to_jt_idx[jt.table_label_token] = idx;
    valid_jts.push_back(ValidJumpTable{
        .table_label_token = jt.table_label_token,
        .resolved_targets = std::move(resolved_targets),
    });
  }
  if (valid_jts.empty()) {
    return;
  }

  const size_t num_blocks = blocks.size();
  std::vector<std::vector<std::optional<RtlExpr>>> parsed_blocks(num_blocks);
  std::vector<int> indirect_jump_reg(num_blocks, -1);
  for (size_t b = 0; b < num_blocks; ++b) {
    parsed_blocks[b].resize(blocks[b].instructions.size());
    for (size_t i = 0; i < blocks[b].instructions.size(); ++i) {
      auto parsed = ParsePatternAndNotes(blocks[b].instructions[i]);
      if (parsed.ok()) {
        parsed_blocks[b][i] = std::move(parsed->pattern);
      }
    }
    if (IsUnassignedIndirectJumpBlock(blocks[b]) && !parsed_blocks[b].empty() &&
        parsed_blocks[b].back().has_value()) {
      const RtlExpr* core = UnwrapActiveControlPattern(*parsed_blocks[b].back());
      if (core->IsSet() && core->SetDest().op == RtlOp::kPc && core->SetSrc().IsReg()) {
        const int r = core->SetSrc().RegNo();
        if (r > 0 && r < 32) {
          indirect_jump_reg[b] = r;
        }
      }
    }
  }

  std::vector<std::optional<size_t>> jt_bound_block(valid_jts.size());
  std::vector<bool> block_bound(num_blocks, false);

  auto bind_jt_to_block = [&](size_t jt_idx, size_t disp_b) {
    jt_bound_block[jt_idx] = disp_b;
    block_bound[disp_b] = true;
    blocks[disp_b].addr_vec_targets = valid_jts[jt_idx].resolved_targets;
    for (size_t target_k : blocks[disp_b].addr_vec_targets) {
      if (target_k < num_blocks &&
          std::find(blocks[disp_b].successors.begin(), blocks[disp_b].successors.end(), target_k) ==
              blocks[disp_b].successors.end()) {
        blocks[disp_b].successors.push_back(target_k);
      }
    }
  };

  auto run_dataflow_and_bind = [&](bool seed_all_blocks) -> bool {
    std::vector<bool> reachable(num_blocks, false);
    std::vector<RegJtTaint> in_taint(num_blocks);
    std::vector<RegJtTaint> pre_jump_taint(num_blocks);
    std::queue<size_t> worklist;
    std::vector<bool> in_queue(num_blocks, false);

    if (seed_all_blocks) {
      for (size_t b = 0; b < num_blocks; ++b) {
        reachable[b] = true;
        in_queue[b] = true;
        worklist.push(b);
      }
    } else {
      reachable[0] = true;
      in_queue[0] = true;
      worklist.push(0);
    }

    auto propagate = [&](size_t succ, const RegJtTaint& src) {
      if (succ >= num_blocks) {
        return;
      }
      bool changed = !reachable[succ];
      reachable[succ] = true;
      for (size_t r = 1; r < 32; ++r) {
        for (size_t jt_i : src[r]) {
          if (in_taint[succ][r].insert(jt_i).second) {
            changed = true;
          }
        }
      }
      if (changed && !in_queue[succ]) {
        in_queue[succ] = true;
        worklist.push(succ);
      }
    };

    while (!worklist.empty()) {
      const size_t b = worklist.front();
      worklist.pop();
      in_queue[b] = false;

      RegJtTaint cur_state = in_taint[b];
      const auto& p_insns = parsed_blocks[b];
      if (p_insns.empty()) {
        for (size_t succ : blocks[b].successors) {
          propagate(succ, cur_state);
        }
        continue;
      }

      for (size_t i = 0; i + 1 < p_insns.size(); ++i) {
        if (p_insns[i].has_value()) {
          StepSinglePatternJtTaint(*p_insns[i], &cur_state, token_to_jt_idx);
        }
      }

      if (!p_insns.back().has_value()) {
        pre_jump_taint[b] = cur_state;
        for (size_t succ : blocks[b].successors) {
          propagate(succ, cur_state);
        }
        continue;
      }

      const RtlExpr& last_pat = *p_insns.back();
      if (last_pat.op == RtlOp::kSequence && last_pat.children.size() == 2 &&
          !last_pat.children[0].children.empty() && !last_pat.children[1].children.empty()) {
        const RtlExpr& wrap0 = last_pat.children[0];
        const RtlExpr& wrap1 = last_pat.children[1];
        const RtlExpr& ctrl = wrap0.children[0];
        const RtlExpr& slot = wrap1.children[0];
        if (wrap0.op == RtlOp::kCallInsn) {
          StepSinglePatternJtTaint(slot, &cur_state, token_to_jt_idx);
          StepSinglePatternJtTaint(ctrl, &cur_state, token_to_jt_idx);
          pre_jump_taint[b] = cur_state;
          for (size_t succ : blocks[b].successors) {
            propagate(succ, cur_state);
          }
        } else {
          pre_jump_taint[b] = cur_state;
          StepSinglePatternJtTaint(ctrl, &cur_state, token_to_jt_idx);
          if (wrap1.flags.in_struct && blocks[b].successors.size() == 2) {
            RegJtTaint taken_state = cur_state;
            StepSinglePatternJtTaint(slot, &taken_state, token_to_jt_idx);
            propagate(blocks[b].successors[0], taken_state);
            propagate(blocks[b].successors[1], cur_state);
          } else {
            StepSinglePatternJtTaint(slot, &cur_state, token_to_jt_idx);
            for (size_t succ : blocks[b].successors) {
              propagate(succ, cur_state);
            }
          }
        }
      } else {
        pre_jump_taint[b] = cur_state;
        StepSinglePatternJtTaint(last_pat, &cur_state, token_to_jt_idx);
        for (size_t succ : blocks[b].successors) {
          propagate(succ, cur_state);
        }
      }
    }

    bool any_bound = false;
    for (size_t b = 0; b < num_blocks; ++b) {
      if (block_bound[b] || !reachable[b] || indirect_jump_reg[b] <= 0) {
        continue;
      }
      const int jreg = indirect_jump_reg[b];
      std::vector<size_t> cands;
      for (size_t jt_i : pre_jump_taint[b][jreg]) {
        if (!jt_bound_block[jt_i].has_value()) {
          cands.push_back(jt_i);
        }
      }
      if (cands.size() == 1) {
        bind_jt_to_block(cands[0], b);
        any_bound = true;
      }
    }
    return any_bound;
  };

  while (run_dataflow_and_bind(/*seed_all_blocks=*/false)) {
  }
  while (run_dataflow_and_bind(/*seed_all_blocks=*/true)) {
  }

  for (size_t jt_idx = 0; jt_idx < valid_jts.size(); ++jt_idx) {
    if (!jt_bound_block[jt_idx].has_value()) {
      continue;
    }
    const size_t disp_b = *jt_bound_block[jt_idx];
    const std::string tbl_lbl = absl::StrFormat("__tbl_%zu", disp_b);
    for (size_t b = 0; b < num_blocks; ++b) {
      bool modified_blk = false;
      for (std::string& pat : blocks[b].instructions) {
        auto parsed = ParsePatternAndNotes(pat);
        if (!parsed.ok()) {
          continue;
        }
        bool modified_insn = false;
        RewriteSpecificLabelRefInAst(&parsed->pattern, valid_jts[jt_idx].table_label_token, tbl_lbl,
                                     &modified_insn);
        if (modified_insn) {
          pat = parsed->ToGccPrintRtlString();
          modified_blk = true;
        }
      }
      if (modified_blk) {
        blocks[b].SyncRtlInsnsFromInstructions();
      }
    }
  }
}

// In KMC GCC 2.7.2 `mips.md`, 3-operand `divsi3`/`modsi3`/`udivsi3`/`umodsi3`
// (and `DI` counterparts) have condition `"!optimize"`, whereas `optimize > 0`
// exclusively uses `divmodsi4`/`udivmodsi4` (`divmoddi4`/`udivmoddi4`) with a
// `REG_UNUSED` note on the unused output (or fused with an adjacent `mfhi`).
// Per `config/mips/mips.md:1285-1369` (`"=d"`) and `local-alloc.c:2101-2182`
// (`find_free_reg`, natural order without `REG_ALLOC_ORDER`, excluding fixed
// regs and eliminable `$fp`), the unused output receives the lowest non-fixed
// GPR (`2..25`) dead after the insn and disjoint from the live output.
void UpgradeDivModInsnsForOptimize(RtlControlFlowGraph* cfg, const CompilationProfile& profile) {
  std::optional<HardRegDataflowResult> df_opt;
  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    RtlBasicBlock& blk = cfg->rpo_blocks[b];
    std::vector<std::string> upgraded;
    upgraded.reserve(blk.instructions.size());
    bool changed = false;
    std::vector<HardRegMask> live_after_insn;
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      auto parsed = ParsePatternAndNotes(blk.instructions[i]);
      if (!parsed.ok() || !parsed->pattern.IsParallel() || parsed->pattern.children.size() != 4 ||
          !parsed->pattern.children[0].IsSet()) {
        upgraded.push_back(blk.instructions[i]);
        continue;
      }
      const RtlExpr& set0 = parsed->pattern.children[0];
      const RtlExpr& dst = set0.SetDest();
      const RtlExpr& src = set0.SetSrc();
      const RtlOp op = src.op;
      const bool is_signed_divmod = (op == RtlOp::kDiv || op == RtlOp::kMod);
      const bool is_unsigned_divmod = (op == RtlOp::kUdiv || op == RtlOp::kUmod);
      if ((!is_signed_divmod && !is_unsigned_divmod) ||
          (src.mode != RtlMachineMode::kSi && src.mode != RtlMachineMode::kDi) ||
          src.children.size() != 2 || !dst.IsReg() || !src.children[0].IsReg() ||
          !src.children[1].IsReg()) {
        upgraded.push_back(blk.instructions[i]);
        continue;
      }

      const RtlMachineMode mode = src.mode;
      const RtlOp div_op = is_signed_divmod ? RtlOp::kDiv : RtlOp::kUdiv;
      const RtlOp mod_op = is_signed_divmod ? RtlOp::kMod : RtlOp::kUmod;
      const bool is_quotient = (op == RtlOp::kDiv || op == RtlOp::kUdiv);
      const RtlExpr& lhs = src.children[0];
      const RtlExpr& rhs = src.children[1];

      if (is_quotient && i + 1 < blk.instructions.size()) {
        auto next_parsed = ParsePatternAndNotes(blk.instructions[i + 1]);
        if (next_parsed.ok() && next_parsed->pattern.IsSet() &&
            next_parsed->pattern.SetDest().IsReg() && next_parsed->pattern.SetDest().mode == mode &&
            next_parsed->pattern.SetDest().RegNo() < 32 &&
            next_parsed->pattern.SetDest().RegNo() != dst.RegNo() &&
            next_parsed->pattern.SetSrc().IsReg() && next_parsed->pattern.SetSrc().RegNo() == 64) {
          const RtlExpr& rem_dst = next_parsed->pattern.SetDest();
          RtlExpr fused = RtlExpr::MakeParallel({
              RtlExpr::MakeSet(dst, RtlExpr::MakeBinary(div_op, mode, lhs, rhs)),
              RtlExpr::MakeSet(rem_dst, RtlExpr::MakeBinary(mod_op, mode, lhs, rhs)),
              RtlExpr::MakeClobber(RtlExpr::MakeReg(mode, 65)),
              RtlExpr::MakeClobber(RtlExpr::MakeReg(mode, 64)),
              RtlExpr::MakeClobber(RtlExpr::MakeReg(mode, 66)),
          });
          std::vector<RtlRegNote> notes = parsed->reg_notes;
          notes.insert(notes.end(), next_parsed->reg_notes.begin(), next_parsed->reg_notes.end());
          upgraded.push_back(FormatGccPrintRtlPatternAndNotes(fused, notes, parsed->bracketed_notes,
                                                              /*call_fusage=*/{}));
          changed = true;
          ++i;
          continue;
        }
      }

      if (!df_opt.has_value()) {
        df_opt = RunHardRegDataflow(*cfg, &profile);
      }
      if (live_after_insn.empty() && b < df_opt->block_summaries.size() &&
          df_opt->block_summaries[b].size() == blk.instructions.size()) {
        const size_t n = blk.instructions.size();
        live_after_insn.assign(n, HardRegMask{0});
        HardRegMask live = df_opt->live_out[b];
        if (df_opt->can_exit[b]) {
          live |= df_opt->live_at_exit;
        }
        for (size_t rev = n; rev > 0; --rev) {
          const size_t k = rev - 1;
          live_after_insn[k] = live;
          const HardRegInsnSummary& isum = df_opt->block_summaries[b][k];
          if (!isum.valid) continue;
          if (isum.is_sequence) {
            if (isum.is_call_seq) {
              live = (live & ~isum.head.defs) | isum.head.uses;
              live = (live & ~isum.slot.defs) | isum.slot.uses;
            } else if (isum.is_annulled_target_seq) {
              live = (live | ((live & ~isum.slot.defs) | isum.slot.uses)) | isum.head.uses;
            } else {
              live = (live & ~isum.slot.defs) | isum.slot.uses;
              live = (live & ~isum.head.defs) | isum.head.uses;
            }
          } else {
            live = (live & ~isum.single.defs) | isum.single.uses;
          }
        }
      }
      const HardRegMask live_after =
          (i < live_after_insn.size()) ? live_after_insn[i] : HardRegMask{0};
      const HardRegMask dst_mask = HardRegBitMask(dst.RegNo(), mode, df_opt->gp64, df_opt->fp64);
      const HardRegMask busy_mask = live_after | dst_mask;
      const int nregs = MipsHardRegNregs(2, mode, df_opt->gp64, df_opt->fp64);
      // Mirrors `config/mips/mips.c:compute_frame_size`: callee-saved GPRs
      // `16..23` (`$s0..$s7`) may only be allocated if saved in the prologue.
      auto is_abi_valid_cand = [&](int cand) -> bool {
        if (cand < 2 || cand + nregs > 26 ||
            (mode == RtlMachineMode::kDi && !df_opt->gp64 && (cand % 2) != 0)) {
          return false;
        }
        for (int w = 0; w < nregs; ++w) {
          const int r = cand + w;
          if (r >= 16 && r <= 23 &&
              std::find(cfg->sideband.saved_gpr_regnos.begin(),
                        cfg->sideband.saved_gpr_regnos.end(),
                        r) == cfg->sideband.saved_gpr_regnos.end()) {
            return false;
          }
        }
        return true;
      };
      int unused_regno = 1;
      // Mirrors `local-alloc.c:1240-1300, 1798-1864` (`block_alloc` + `combine_regs`)
      // for `divmod`/`udivmod` (`config/mips/mips.md:1285-1369`): `operands[0]` is
      // the quotient output, so when `!is_quotient` (`rem`/`remu`) its `REG_UNUSED`
      // arm ties to (or takes `qty_phys_sugg` from) the first dying local/entry-arg
      // input (`lhs`, then `rhs`) disjoint from `dst`.
      if (!is_quotient) {
        for (const RtlExpr* op_reg : {&lhs, &rhs}) {
          const int cand = op_reg->RegNo();
          if (!is_abi_valid_cand(cand)) {
            continue;
          }
          const HardRegMask cand_mask = HardRegBitMask(cand, mode, df_opt->gp64, df_opt->fp64);
          const bool local_or_entry_arg =
              (b < df_opt->live_in.size() && (df_opt->live_in[b] & cand_mask) == 0) ||
              (b == 0 && cand >= 4 && cand <= 7);
          if (local_or_entry_arg && (busy_mask & cand_mask) == 0) {
            unused_regno = cand;
            break;
          }
        }
      }
      if (unused_regno == 1) {
        for (int cand = 2; cand + nregs <= 26; ++cand) {
          if (!is_abi_valid_cand(cand)) {
            continue;
          }
          const HardRegMask cand_mask = HardRegBitMask(cand, mode, df_opt->gp64, df_opt->fp64);
          if ((busy_mask & cand_mask) == 0) {
            unused_regno = cand;
            break;
          }
        }
      }
      const RtlExpr unused_dst = RtlExpr::MakeReg(mode, unused_regno);
      const RtlExpr q_dst = is_quotient ? dst : unused_dst;
      const RtlExpr r_dst = is_quotient ? unused_dst : dst;
      RtlExpr divmod = RtlExpr::MakeParallel({
          RtlExpr::MakeSet(q_dst, RtlExpr::MakeBinary(div_op, mode, lhs, rhs)),
          RtlExpr::MakeSet(r_dst, RtlExpr::MakeBinary(mod_op, mode, lhs, rhs)),
          RtlExpr::MakeClobber(RtlExpr::MakeReg(mode, 65)),
          RtlExpr::MakeClobber(RtlExpr::MakeReg(mode, 64)),
          RtlExpr::MakeClobber(RtlExpr::MakeReg(mode, 66)),
      });
      std::vector<RtlRegNote> notes = parsed->reg_notes;
      notes.push_back(RtlRegNote{
          .kind = RtlMachineMode::kRegUnused,
          .list_op = RtlOp::kExprList,
          .datum = unused_dst,
      });
      upgraded.push_back(FormatGccPrintRtlPatternAndNotes(divmod, notes, parsed->bracketed_notes,
                                                          /*call_fusage=*/{}));
      changed = true;
    }
    if (changed) {
      blk.instructions = std::move(upgraded);
      blk.SyncRtlInsnsFromInstructions();
    }
  }
}

bool IsMipsCpuR4000(const CompilationProfile& profile) {
  int mips_isa = 3;
  std::string mcpu;
  for (size_t i = 0; i < profile.c_flags.size(); ++i) {
    const std::string& f = profile.c_flags[i];
    if (f == "-mips1") {
      mips_isa = 1;
    } else if (f == "-mips2") {
      mips_isa = 2;
    } else if (f == "-mips3") {
      mips_isa = 3;
    } else if (f == "-mips4") {
      mips_isa = 4;
    } else if (absl::StartsWith(f, "-mcpu=")) {
      mcpu = f.substr(6);
    } else if (f == "-mcpu" && i + 1 < profile.c_flags.size()) {
      mcpu = profile.c_flags[++i];
    }
  }
  if (mcpu.empty() || mcpu == "default" || mcpu == "DEFAULT") {
    return mips_isa == 3;
  }
  std::string_view p = mcpu;
  if (!p.empty() && (p[0] == 'r' || p[0] == 'R')) {
    p.remove_prefix(1);
  }
  return p == "4000" || p == "4k" || p == "4K" || p == "4400";
}

// On `mips_cpu == PROCESSOR_R4000` (`mips.md:860-881`), 32-bit signed/unsigned
// integer multiplication (`mulsi3`) is emitted as the single RTL instruction
// `mulsi3_r4000`, whose output template emits consecutive `mult $rs,$rt` +
// `mflo $rd`. Fuse consecutive `mult` + `mflo` pairs back into `mulsi3_r4000`
// whenever neither `hi` (`reg 64`) nor `lo` (`reg 65`) is read afterwards.
void UpgradeR4000Mulsi3Insns(RtlControlFlowGraph* cfg) {
  auto analyze_hilo_expr = [](const RtlExpr& expr, uint32_t* reads, uint32_t* kills) {
    *reads = 0u;
    *kills = 0u;
    auto hilo_bit = [](int r) -> uint32_t { return (r == 64) ? 1u : ((r == 65) ? 2u : 0u); };
    auto scan_reads = [&](const RtlExpr& sub) {
      sub.Visit([&](const RtlExpr& n) {
        if (n.IsReg()) {
          *reads |= hilo_bit(n.RegNo());
        }
      });
    };
    auto process_elem = [&](const RtlExpr& elem) {
      if (elem.IsSet()) {
        if (elem.SetDest().IsMem()) {
          scan_reads(elem.SetDest());
        }
        scan_reads(elem.SetSrc());
        if (elem.SetSrc().op == RtlOp::kCall) {
          *kills |= 3u;
        } else if (elem.SetDest().IsReg()) {
          *kills |= hilo_bit(elem.SetDest().RegNo());
          if (elem.SetDest().RegNo() == 64 && (elem.SetDest().mode == RtlMachineMode::kDi ||
                                               elem.SetDest().mode == RtlMachineMode::kTi)) {
            *kills |= 3u;
          }
        }
      } else if (elem.op == RtlOp::kCall) {
        scan_reads(elem);
        *kills |= 3u;
      } else if (elem.op == RtlOp::kClobber) {
        if (!elem.children.empty() && elem.children[0].IsReg()) {
          *kills |= hilo_bit(elem.children[0].RegNo());
        }
      } else {
        scan_reads(elem);
      }
    };
    if (expr.IsParallel()) {
      for (const RtlExpr& c : expr.children) {
        process_elem(c);
      }
    } else {
      process_elem(expr);
    }
  };

  auto hilo_read_after = [&](size_t start_b, size_t start_i) -> bool {
    using State = std::tuple<size_t, size_t, uint32_t>;
    std::queue<State> q;
    absl::flat_hash_set<State> visited;
    q.emplace(start_b, start_i, 3u);
    visited.emplace(start_b, start_i, 3u);
    while (!q.empty()) {
      auto [cb, ci, alive] = q.front();
      q.pop();
      if (alive == 0u || cb >= cfg->rpo_blocks.size()) {
        continue;
      }
      const auto& cblk = cfg->rpo_blocks[cb];
      for (size_t idx = ci; idx < cblk.instructions.size() && alive != 0u; ++idx) {
        auto cp = ParsePatternAndNotes(cblk.instructions[idx]);
        if (!cp.ok()) {
          continue;
        }
        if (cp->pattern.op == RtlOp::kSequence && cp->pattern.children.size() == 2 &&
            !cp->pattern.children[0].children.empty() &&
            !cp->pattern.children[1].children.empty()) {
          uint32_t r0 = 0, k0 = 0, r1 = 0, k1 = 0;
          analyze_hilo_expr(cp->pattern.children[0].children[0], &r0, &k0);
          analyze_hilo_expr(cp->pattern.children[1].children[0], &r1, &k1);
          if (cp->pattern.children[0].op == RtlOp::kCallInsn) {
            if ((r1 & alive) != 0u) return true;
            alive &= ~k1;
            if ((r0 & alive) != 0u) return true;
            alive = 0u;
          } else {
            if ((r0 & alive) != 0u) return true;
            alive &= ~k0;
            if ((r1 & alive) != 0u) return true;
            alive &= ~k1;
          }
        } else {
          uint32_t rm = 0, km = 0;
          analyze_hilo_expr(cp->pattern, &rm, &km);
          if ((rm & alive) != 0u) return true;
          alive &= ~km;
        }
      }
      if (alive == 0u) {
        continue;
      }
      for (size_t succ : cblk.successors) {
        if (visited.emplace(succ, 0, alive).second) {
          q.emplace(succ, 0, alive);
        }
      }
    }
    return false;
  };

  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    RtlBasicBlock& blk = cfg->rpo_blocks[b];
    std::vector<std::string> upgraded;
    upgraded.reserve(blk.instructions.size());
    bool changed = false;
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      if (i + 1 >= blk.instructions.size()) {
        upgraded.push_back(blk.instructions[i]);
        continue;
      }
      auto p0 = ParsePatternAndNotes(blk.instructions[i]);
      auto p1 = ParsePatternAndNotes(blk.instructions[i + 1]);
      int rs = -1;
      int rt = -1;
      int rd = -1;
      if (p0.ok() && p1.ok() && p0->pattern.IsParallel() && p0->pattern.children.size() == 3 &&
          p0->pattern.children[0].IsSet() && p0->pattern.children[0].SetDest().IsReg() &&
          p0->pattern.children[0].SetDest().RegNo() == 64 &&
          p0->pattern.children[0].SetDest().mode == RtlMachineMode::kSi &&
          p0->pattern.children[0].SetSrc().op == RtlOp::kTruncate &&
          p0->pattern.children[0].SetSrc().children.size() == 1 &&
          p0->pattern.children[0].SetSrc().children[0].op == RtlOp::kLshiftrt &&
          p0->pattern.children[0].SetSrc().children[0].children.size() == 2 &&
          p0->pattern.children[0].SetSrc().children[0].children[0].op == RtlOp::kMult &&
          p0->pattern.children[0].SetSrc().children[0].children[0].children.size() == 2) {
        const RtlExpr& ext0 = p0->pattern.children[0].SetSrc().children[0].children[0].children[0];
        const RtlExpr& ext1 = p0->pattern.children[0].SetSrc().children[0].children[0].children[1];
        if (ext0.op == RtlOp::kSignExtend && ext1.op == RtlOp::kSignExtend &&
            ext0.children.size() == 1 && ext1.children.size() == 1 && ext0.children[0].IsReg() &&
            ext1.children[0].IsReg() && ext0.children[0].mode == RtlMachineMode::kSi &&
            ext1.children[0].mode == RtlMachineMode::kSi) {
          rs = ext0.children[0].RegNo();
          rt = ext1.children[0].RegNo();
        }
      }
      if (p1.ok() && p1->pattern.IsSet() && p1->pattern.SetDest().IsReg() &&
          p1->pattern.SetDest().mode == RtlMachineMode::kSi && p1->pattern.SetDest().RegNo() >= 1 &&
          p1->pattern.SetDest().RegNo() < 32 && p1->pattern.SetSrc().IsReg() &&
          p1->pattern.SetSrc().RegNo() == 65 && p1->pattern.SetSrc().mode == RtlMachineMode::kSi) {
        rd = p1->pattern.SetDest().RegNo();
      }
      if (rs >= 0 && rs < 32 && rt >= 0 && rt < 32 && rd >= 1 && !hilo_read_after(b, i + 2)) {
        auto make_si_gpr = [](int r) {
          RtlExpr reg = RtlExpr::MakeReg(RtlMachineMode::kSi, r);
          if (r == 30) {
            reg.str_val = "$fp";
          }
          return reg;
        };
        RtlExpr fused = RtlExpr::MakeParallel({
            RtlExpr::MakeSet(make_si_gpr(rd),
                             RtlExpr::MakeBinary(RtlOp::kMult, RtlMachineMode::kSi, make_si_gpr(rs),
                                                 make_si_gpr(rt))),
            RtlExpr::MakeClobber(RtlExpr::MakeReg(RtlMachineMode::kSi, 64)),
            RtlExpr::MakeClobber(RtlExpr::MakeReg(RtlMachineMode::kSi, 65)),
            RtlExpr::MakeClobber(RtlExpr::MakeReg(RtlMachineMode::kSi, 66)),
        });
        std::vector<RtlRegNote> notes = p0->reg_notes;
        notes.insert(notes.end(), p1->reg_notes.begin(), p1->reg_notes.end());
        upgraded.push_back(FormatGccPrintRtlPatternAndNotes(fused, notes, p0->bracketed_notes,
                                                            /*call_fusage=*/{}));
        changed = true;
        ++i;
        continue;
      }
      upgraded.push_back(blk.instructions[i]);
    }
    if (changed) {
      blk.instructions = std::move(upgraded);
      blk.SyncRtlInsnsFromInstructions();
    }
  }
}

bool IsCallerSavedGpr(int r) {
  return (r >= 1 && r <= 15) || r == 24 || r == 25 || r == 31;
}

bool IsValidTwoSlotSequence(const RtlExpr& pat) {
  return pat.op == RtlOp::kSequence && pat.children.size() == 2 &&
         !pat.children[0].children.empty() && !pat.children[1].children.empty();
}

// Visits the 1 or 2 sub-patterns of `pat` in architectural execution order
// (`call_insn` delay slot before call; `jump_insn` head before delay slot).
template <typename Fn>
void ForEachExecOrderPattern(RtlExpr* pat, Fn&& fn) {
  if (IsValidTwoSlotSequence(*pat)) {
    if (pat->children[0].op == RtlOp::kCallInsn) {
      fn(&pat->children[1].children[0]);
      fn(&pat->children[0].children[0]);
    } else {
      fn(&pat->children[0].children[0]);
      fn(&pat->children[1].children[0]);
    }
    return;
  }
  fn(pat);
}

// Shared parsed-CFG cache and dirty-block flusher for Stage 0 narrowing,
// `alter_subreg`, and `SFmode`-GPR promotion passes.
struct Stage0ParsedCfg {
  std::vector<std::vector<RtlPatternAndNotes>> parsed;
  std::vector<std::vector<bool>> ok;
  std::vector<std::vector<size_t>> preds;
  std::vector<bool> dirty;

  static Stage0ParsedCfg Parse(const RtlControlFlowGraph& cfg, bool build_preds = false) {
    const size_t nb = cfg.rpo_blocks.size();
    Stage0ParsedCfg out;
    out.parsed.resize(nb);
    out.ok.resize(nb);
    out.dirty.assign(nb, false);
    if (build_preds) {
      out.preds.resize(nb);
    }
    for (size_t b = 0; b < nb; ++b) {
      if (build_preds) {
        for (size_t s : cfg.rpo_blocks[b].successors) {
          if (s < nb) {
            out.preds[s].push_back(b);
          }
        }
      }
      const size_t n = cfg.rpo_blocks[b].instructions.size();
      out.parsed[b].resize(n);
      out.ok[b].assign(n, false);
      for (size_t i = 0; i < n; ++i) {
        auto p = ParsePatternAndNotes(cfg.rpo_blocks[b].instructions[i]);
        if (p.ok()) {
          out.parsed[b][i] = std::move(*p);
          out.ok[b][i] = true;
        }
      }
    }
    return out;
  }

  bool AllParsed() const {
    for (const auto& blk_ok : ok) {
      if (std::any_of(blk_ok.begin(), blk_ok.end(), [](bool v) { return !v; })) {
        return false;
      }
    }
    return true;
  }

  void CommitInsn(size_t b, size_t i, RtlControlFlowGraph* cfg) {
    cfg->rpo_blocks[b].instructions[i] = parsed[b][i].ToGccPrintRtlString();
    dirty[b] = true;
  }

  void FlushDirtyBlocks(RtlControlFlowGraph* cfg) const {
    for (size_t b = 0; b < dirty.size(); ++b) {
      if (dirty[b]) {
        cfg->rpo_blocks[b].SyncRtlInsnsFromInstructions();
      }
    }
  }
};

// When a single basic block contains two `(set (reg:SI R) (const_int C))`
// instructions with the same register `R` and constant `C` without an
// intervening overwrite of `R`, `jump2` (`jump.c:delete_noop_moves`) only
// preserved the second load because their destination modes differed (`QI` vs
// `HI` vs `SI`). Recover the narrower `QI`/`HI` destination mode on each such
// load when all reads before `R`'s next overwrite in the block use that mode.
void NarrowDuplicateConstLoadsInBlocks(RtlControlFlowGraph* cfg) {
  auto analyze_reg_in_expr = [](const RtlExpr& expr, int target_r,
                                std::vector<RtlMachineMode>* read_modes, bool* killed) {
    auto scan_reads = [&](const RtlExpr& sub) {
      sub.Visit([&](const RtlExpr& n) {
        if (n.IsReg() && n.RegNo() == target_r) {
          read_modes->push_back(n.mode);
        }
      });
    };
    auto process_elem = [&](const RtlExpr& elem) {
      if (elem.IsSet()) {
        if (elem.SetDest().IsMem()) {
          scan_reads(elem.SetDest());
        }
        scan_reads(elem.SetSrc());
        if (elem.SetSrc().op == RtlOp::kCall && IsCallerSavedGpr(target_r)) {
          *killed = true;
        }
        if (elem.SetDest().IsReg()) {
          const int dr = elem.SetDest().RegNo();
          if (dr == target_r ||
              (elem.SetDest().mode == RtlMachineMode::kDi && dr + 1 == target_r)) {
            *killed = true;
          }
        }
      } else if (elem.op == RtlOp::kCall) {
        scan_reads(elem);
        if (IsCallerSavedGpr(target_r)) {
          *killed = true;
        }
      } else if (elem.op == RtlOp::kClobber) {
        if (!elem.children.empty() && elem.children[0].IsReg() &&
            elem.children[0].RegNo() == target_r) {
          *killed = true;
        }
      } else {
        scan_reads(elem);
      }
    };
    auto process_pat = [&](const RtlExpr& p) {
      if (p.IsParallel()) {
        for (const RtlExpr& c : p.children) {
          process_elem(c);
        }
      } else {
        process_elem(p);
      }
    };
    if (IsValidTwoSlotSequence(expr)) {
      const bool call_head = (expr.children[0].op == RtlOp::kCallInsn);
      process_pat(call_head ? expr.children[1].children[0] : expr.children[0].children[0]);
      if (!*killed) {
        process_pat(call_head ? expr.children[0].children[0] : expr.children[1].children[0]);
      }
    } else {
      process_pat(expr);
    }
  };

  Stage0ParsedCfg parsed_cfg = Stage0ParsedCfg::Parse(*cfg);
  for (size_t b = 0; b < parsed_cfg.parsed.size(); ++b) {
    auto& parsed = parsed_cfg.parsed[b];
    const auto& ok = parsed_cfg.ok[b];
    const size_t n = parsed.size();
    auto is_si_const_load = [&](size_t idx, int* out_r, int64_t* out_c) -> bool {
      if (!ok[idx] || !parsed[idx].pattern.IsSet() || !parsed[idx].pattern.SetDest().IsReg() ||
          parsed[idx].pattern.SetDest().mode != RtlMachineMode::kSi ||
          !parsed[idx].pattern.SetSrc().IsConstInt()) {
        return false;
      }
      const int r = parsed[idx].pattern.SetDest().RegNo();
      if (r < 1 || r >= 32) {
        return false;
      }
      *out_r = r;
      *out_c = parsed[idx].pattern.SetSrc().int_val;
      return true;
    };

    std::vector<bool> is_dup_candidate(n, false);
    for (size_t i = 0; i < n; ++i) {
      int r_i = -1;
      int64_t c_i = 0;
      if (!is_si_const_load(i, &r_i, &c_i)) {
        continue;
      }
      for (size_t j = i + 1; j < n; ++j) {
        if (!ok[j]) {
          continue;
        }
        int r_j = -1;
        int64_t c_j = 0;
        if (is_si_const_load(j, &r_j, &c_j) && r_j == r_i && c_j == c_i) {
          is_dup_candidate[i] = true;
          is_dup_candidate[j] = true;
          break;
        }
        std::vector<RtlMachineMode> dummy_reads;
        bool killed = false;
        analyze_reg_in_expr(parsed[j].pattern, r_i, &dummy_reads, &killed);
        if (killed) {
          break;
        }
      }
    }

    for (size_t i = 0; i < n; ++i) {
      if (!is_dup_candidate[i]) {
        continue;
      }
      int r_i = -1;
      int64_t c_i = 0;
      if (!is_si_const_load(i, &r_i, &c_i)) {
        continue;
      }
      std::vector<RtlMachineMode> read_modes;
      for (size_t j = i + 1; j < n; ++j) {
        if (!ok[j]) {
          continue;
        }
        bool killed = false;
        analyze_reg_in_expr(parsed[j].pattern, r_i, &read_modes, &killed);
        if (killed) {
          break;
        }
      }
      if (read_modes.empty()) {
        continue;
      }
      const RtlMachineMode m0 = read_modes[0];
      const bool all_same = std::all_of(read_modes.begin(), read_modes.end(),
                                        [&](RtlMachineMode m) { return m == m0; });
      if (!all_same) {
        continue;
      }
      if ((m0 == RtlMachineMode::kQi && c_i >= -128 && c_i <= 255) ||
          (m0 == RtlMachineMode::kHi && c_i >= -32768 && c_i <= 65535)) {
        parsed[i].pattern.MutableSetDest().mode = m0;
        parsed_cfg.CommitInsn(b, i, cfg);
      }
    }
  }
  parsed_cfg.FlushDirtyBlocks(cfg);
}

void StepSubwordZeroExtendWebElem(RtlExpr* elem, int r, RtlMachineMode mem_mode, int64_t full_mask,
                                  bool mutate, bool* reads_r, bool* kills_r, bool* invalid) {
  auto check_bad_sub = [&](const RtlExpr& sub, bool in_mem) {
    sub.Visit([&](const RtlExpr& n) {
      if (n.op == RtlOp::kUnspecVolatile || n.op == RtlOp::kAsmInput) {
        *invalid = true;
      }
      if (n.IsReg()) {
        const int nr = n.RegNo();
        if ((n.mode == RtlMachineMode::kDi || n.mode == RtlMachineMode::kDf) &&
            (nr == r || nr + 1 == r)) {
          *invalid = true;
        } else if (nr == r) {
          if (in_mem || n.flags.volatil || n.flags.integrated ||
              (n.mode != RtlMachineMode::kSi && n.mode != mem_mode)) {
            *invalid = true;
          }
        }
      }
    });
  };
  auto check_all_mems = [&](const RtlExpr& sub) {
    sub.Visit([&](const RtlExpr& n) {
      if (n.IsMem()) {
        check_bad_sub(n, /*in_mem=*/true);
      }
    });
  };
  auto rewrite_reads = [&](const auto& self, RtlExpr* node) -> void {
    if (node->IsMem()) {
      return;
    }
    if (node->IsReg()) {
      if (node->RegNo() == r) {
        *reads_r = true;
        if (mutate && node->mode == RtlMachineMode::kSi) {
          RtlExpr narrow = *node;
          narrow.mode = mem_mode;
          *node = RtlExpr::MakeSubreg(RtlMachineMode::kSi, std::move(narrow), 0);
        }
      }
      return;
    }
    if (node->IsSubreg() && !node->children.empty() && node->children[0].IsReg() &&
        node->children[0].RegNo() == r) {
      *reads_r = true;
      if (node->children[0].mode != mem_mode) {
        *invalid = true;
      }
      return;
    }
    for (RtlExpr& ch : node->children) {
      self(self, &ch);
    }
  };

  check_bad_sub(*elem, /*in_mem=*/false);
  check_all_mems(*elem);
  if (*invalid) {
    return;
  }
  if (elem->op == RtlOp::kCall || (elem->IsSet() && elem->SetSrc().op == RtlOp::kCall)) {
    elem->Visit([&](const RtlExpr& n) {
      if (n.IsReg() && n.RegNo() == r) {
        *invalid = true;
      }
    });
    if (IsCallerSavedGpr(r)) {
      *kills_r = true;
    }
    return;
  }
  if (elem->IsSet()) {
    if (elem->SetDest().op == RtlOp::kPc && elem->SetSrc().IsReg() && elem->SetSrc().RegNo() == r) {
      *invalid = true;
      return;
    }
    RtlExpr& src = elem->MutableSetSrc();
    if (src.op == RtlOp::kAnd && src.mode == RtlMachineMode::kSi && src.children.size() == 2 &&
        src.children[0].IsReg() && src.children[0].RegNo() == r &&
        src.children[0].mode == RtlMachineMode::kSi && src.children[1].IsConstInt() &&
        src.children[1].int_val == full_mask) {
      *reads_r = true;
      if (mutate) {
        RtlExpr narrow = src.children[0];
        narrow.mode = mem_mode;
        src = RtlExpr::MakeUnary(RtlOp::kZeroExtend, RtlMachineMode::kSi, std::move(narrow));
      }
    } else {
      rewrite_reads(rewrite_reads, &src);
    }
    if (elem->SetDest().IsReg() && elem->SetDest().RegNo() == r) {
      *kills_r = true;
    }
    return;
  }
  if (elem->op == RtlOp::kClobber) {
    if (!elem->children.empty() && elem->children[0].IsReg() && elem->children[0].RegNo() == r) {
      *kills_r = true;
    }
    return;
  }
  rewrite_reads(rewrite_reads, elem);
}

void StepSubwordZeroExtendWebInsn(RtlExpr* pat, int r, RtlMachineMode mem_mode, int64_t full_mask,
                                  bool mutate, bool* reads_before_kill, bool* kills_all_paths,
                                  bool* invalid) {
  *reads_before_kill = false;
  *kills_all_paths = false;
  *invalid = false;
  auto run_one = [&](RtlExpr* e, bool* rd, bool* kl) {
    *rd = false;
    *kl = false;
    if (e->IsParallel()) {
      for (RtlExpr& ch : e->children) {
        bool cr = false;
        bool ck = false;
        StepSubwordZeroExtendWebElem(&ch, r, mem_mode, full_mask, mutate, &cr, &ck, invalid);
        if (cr && !*kl) {
          *rd = true;
        }
        if (ck) {
          *kl = true;
        }
      }
    } else {
      StepSubwordZeroExtendWebElem(e, r, mem_mode, full_mask, mutate, rd, kl, invalid);
    }
  };
  if (IsValidTwoSlotSequence(*pat)) {
    const bool call_head = (pat->children[0].op == RtlOp::kCallInsn);
    const bool annulled_untaken =
        !call_head && pat->children[0].flags.unchanging && pat->children[1].flags.in_struct;
    RtlExpr* first_e = call_head ? &pat->children[1].children[0] : &pat->children[0].children[0];
    RtlExpr* second_e = call_head ? &pat->children[0].children[0] : &pat->children[1].children[0];
    bool r1 = false;
    bool k1 = false;
    run_one(first_e, &r1, &k1);
    if (r1) {
      *reads_before_kill = true;
    }
    if (k1) {
      *kills_all_paths = true;
      return;
    }
    bool r2 = false;
    bool k2 = false;
    run_one(second_e, &r2, &k2);
    if (r2) {
      *reads_before_kill = true;
    }
    if (k2) {
      if (annulled_untaken) {
        *invalid = true;
      } else {
        *kills_all_paths = true;
      }
    }
    return;
  }
  run_one(pat, reads_before_kill, kills_all_paths);
}

// Reverses `final.c:1933, 2095` (`alter_subreg`) on multi-use sub-word register
// webs loaded by `movqi_internal2`/`movhi_internal2` (`(set (reg:QI/HI r)
// (mem:QI/HI addr))`), either zero-extended into another register via
// `zero_extendqisi2`/`zero_extendhisi2` (`(set (reg:SI d) (zero_extend:SI
// (reg:QI/HI r)))`, assembled as `andi $d, $r, 0xff|0xffff`) or loaded once in
// `B0` from a non-aggregate, unmodified incoming caller stack parameter
// (`function.c:3342-3343, 3644-3678, 4127, 4173-4185` `assign_parms` /
// `locate_and_pad_parm`, where `combine.c:289, 498-519` eliminates redundant
// `zero_extend` via `LOAD_EXTEND_OP`), and consumed via `(subreg:SI (reg:QI/HI
// r) 0)` in downstream instructions.
void NarrowMultiUseSubwordZeroExtendWebs(RtlControlFlowGraph* cfg,
                                         const CompilationProfile& profile) {
  const size_t nb = cfg->rpo_blocks.size();
  if (nb == 0) {
    return;
  }
  bool gp64 = false;
  bool fp64 = false;
  DetectMipsRegisterWidthFlags(*cfg, &profile, &gp64, &fp64);
  const bool fp_needed = cfg->sideband.frame_pointer_needed;
  const int elim_reg = fp_needed ? 30 : 29;
  int64_t post_reload_tsize = DetectStackFrameSize(*cfg);
  if (post_reload_tsize == 0) {
    const ParsedCompilerFlags flags = ParseCompilationProfileFlags(profile);
    const int64_t units_per_word = gp64 ? 8 : 4;
    const int64_t units_per_fpreg = fp64 ? 8 : 4;
    const int64_t var_size =
        (std::max<int64_t>(0, cfg->sideband.frame_size_bytes) + 7) & ~int64_t{7};
    const int64_t args_size =
        (std::max<int64_t>(0, cfg->sideband.outgoing_args_size) + 7) & ~int64_t{7};
    std::array<bool, 64> saved_live{};
    for (int gpr : cfg->sideband.saved_gpr_regnos) {
      if (gpr >= 0 && gpr < 32) saved_live[gpr] = true;
    }
    for (int fpr : cfg->sideband.saved_fpr_regnos) {
      if (fpr >= 32 && fpr < 64) saved_live[fpr] = true;
    }
    if (!cfg->sideband.is_leaf_function) saved_live[31] = true;
    int64_t gp_reg_size = 0;
    for (int gr = 0; gr < 32; ++gr) {
      const bool callee_saved = (gr >= 16 && gr <= 23) || gr == 30;
      if ((saved_live[gr] && callee_saved) || (gr == 30 && fp_needed) ||
          (gr == 31 && saved_live[31])) {
        gp_reg_size += units_per_word;
      }
    }
    const int fp_inc = (fp64 || flags.flag_single_float) ? 1 : 2;
    int64_t fp_reg_size = 0;
    for (int fr = 52; fr < 64; fr += fp_inc) {
      if (saved_live[fr]) fp_reg_size += int64_t{fp_inc} * units_per_fpreg;
    }
    post_reload_tsize = var_size + args_size + ((gp_reg_size + 7) & ~int64_t{7}) +
                        ((fp_reg_size + 7) & ~int64_t{7});
  }
  const int64_t min_incoming_arg_off = post_reload_tsize + (gp64 ? 32 : 16);
  const int64_t arg_word_bytes = gp64 ? 8 : 4;

  Stage0ParsedCfg parsed_cfg = Stage0ParsedCfg::Parse(*cfg, /*build_preds=*/true);
  auto& parsed = parsed_cfg.parsed;
  const auto& ok = parsed_cfg.ok;
  const auto& preds = parsed_cfg.preds;
  if (!parsed_cfg.AllParsed()) {
    return;
  }

  absl::btree_set<int64_t> written_incoming_offs;
  absl::btree_map<int64_t, int> incoming_load_counts;
  for (size_t b = 0; b < nb; ++b) {
    for (size_t i = 0; i < parsed[b].size(); ++i) {
      auto walk = [&](const auto& self, const RtlExpr& expr, bool in_mem_addr,
                      bool is_set_dest) -> void {
        if (expr.IsSet() && expr.children.size() == 2) {
          self(self, expr.children[0], false, true);
          self(self, expr.children[1], false, false);
          return;
        }
        if (expr.IsMem() && expr.children.size() == 1) {
          const auto off = ExtractStackBaseOffset(expr.children[0], elim_reg);
          if (off.has_value() && *off >= min_incoming_arg_off) {
            if (is_set_dest || expr.flags.volatil) {
              written_incoming_offs.insert(*off);
            } else {
              ++incoming_load_counts[*off];
            }
          }
          self(self, expr.children[0], true, false);
          return;
        }
        if (!in_mem_addr && expr.op == RtlOp::kPlus && expr.children.size() == 2 &&
            expr.children[0].IsHardReg() && !expr.children[0].IsArgPointerReg() &&
            expr.children[0].RegNo() == elim_reg && expr.children[1].IsConstInt() &&
            expr.children[1].int_val >= min_incoming_arg_off) {
          written_incoming_offs.insert(expr.children[1].int_val);
          return;
        }
        for (const RtlExpr& ch : expr.children) self(self, ch, in_mem_addr, false);
      };
      walk(walk, parsed[b][i].pattern, false, false);
    }
  }

  for (size_t b0 = 0; b0 < nb; ++b0) {
    const size_t n0 = parsed[b0].size();
    for (size_t i0 = 0; i0 + 1 < n0; ++i0) {
      if (!ok[b0][i0] || !parsed[b0][i0].pattern.IsSet()) {
        continue;
      }
      const RtlExpr& dst_i = parsed[b0][i0].pattern.SetDest();
      const RtlExpr& src_i = parsed[b0][i0].pattern.SetSrc();
      if (!dst_i.IsReg() || dst_i.mode != RtlMachineMode::kSi || dst_i.flags.volatil ||
          dst_i.flags.integrated || src_i.op != RtlOp::kZeroExtend ||
          src_i.mode != RtlMachineMode::kSi || src_i.children.size() != 1 ||
          !src_i.children[0].IsMem() || src_i.children[0].flags.volatil) {
        continue;
      }
      const int r = dst_i.RegNo();
      const RtlMachineMode mem_mode = src_i.children[0].mode;
      const bool allocatable_r = (r >= 2 && r <= 25) || (r == 30 && !fp_needed);
      if (!allocatable_r || (mem_mode != RtlMachineMode::kQi && mem_mode != RtlMachineMode::kHi)) {
        continue;
      }
      const int64_t full_mask = (mem_mode == RtlMachineMode::kQi) ? 255 : 65535;
      const int64_t mem_sz = (mem_mode == RtlMachineMode::kQi) ? 1 : 2;
      bool is_b0_incoming_subword_param = false;
      if (b0 == 0 && !src_i.children[0].flags.in_struct && src_i.children[0].children.size() == 1) {
        const auto ioff = ExtractStackBaseOffset(src_i.children[0].children[0], elim_reg);
        if (ioff.has_value() && *ioff >= min_incoming_arg_off &&
            (*ioff % arg_word_bytes) == (arg_word_bytes - mem_sz) &&
            !written_incoming_offs.contains(*ioff) && incoming_load_counts[*ioff] == 1) {
          is_b0_incoming_subword_param = true;
        }
      }

      bool found_zext_copy = false;
      for (size_t j = i0 + 1; j < n0; ++j) {
        if (!ok[b0][j]) {
          break;
        }
        const RtlExpr& pj = parsed[b0][j].pattern;
        if (pj.IsSet() && pj.SetDest().IsReg() && !pj.SetDest().flags.volatil &&
            pj.SetDest().mode == RtlMachineMode::kSi && pj.SetDest().RegNo() != r &&
            pj.SetSrc().op == RtlOp::kAnd && pj.SetSrc().mode == RtlMachineMode::kSi &&
            pj.SetSrc().children.size() == 2 && pj.SetSrc().children[0].IsReg() &&
            pj.SetSrc().children[0].RegNo() == r &&
            pj.SetSrc().children[0].mode == RtlMachineMode::kSi &&
            pj.SetSrc().children[1].IsConstInt() && pj.SetSrc().children[1].int_val == full_mask) {
          const int d = pj.SetDest().RegNo();
          if ((d >= 2 && d <= 25) || (d == 30 && !fp_needed)) {
            found_zext_copy = true;
            break;
          }
        }
        bool rd = false;
        bool kl = false;
        bool inv = false;
        RtlExpr probe = pj;
        StepSubwordZeroExtendWebInsn(&probe, r, mem_mode, full_mask, /*mutate=*/false, &rd, &kl,
                                     &inv);
        if (kl || inv) {
          break;
        }
      }
      if (!found_zext_copy && !is_b0_incoming_subword_param) {
        continue;
      }

      std::vector<bool> blk_gen(nb, false);
      std::vector<bool> blk_kill(nb, false);
      for (size_t b = 0; b < nb; ++b) {
        bool killed_so_far = false;
        for (size_t i = 0; i < parsed[b].size(); ++i) {
          bool rd = false;
          bool kl = false;
          bool inv = false;
          RtlExpr probe = parsed[b][i].pattern;
          StepSubwordZeroExtendWebInsn(&probe, r, mem_mode, full_mask, /*mutate=*/false, &rd, &kl,
                                       &inv);
          if (!killed_so_far && rd) {
            blk_gen[b] = true;
          }
          if (kl) {
            killed_so_far = true;
          }
        }
        blk_kill[b] = killed_so_far;
      }

      std::vector<bool> live_in(nb, false);
      bool changed_df = true;
      while (changed_df) {
        changed_df = false;
        for (size_t rev_b = nb; rev_b > 0; --rev_b) {
          const size_t b = rev_b - 1;
          bool live_out = false;
          for (size_t s : cfg->rpo_blocks[b].successors) {
            if (s < nb && live_in[s]) {
              live_out = true;
            }
          }
          const bool new_in = blk_gen[b] || (!blk_kill[b] && live_out);
          if (new_in != live_in[b]) {
            live_in[b] = new_in;
            changed_df = true;
          }
        }
      }

      bool valid_web = true;
      bool killed_in_b0_tail = false;
      int other_subreg_reads = 0;
      auto check_other_reads = [&](const RtlExpr& pat) {
        pat.Visit([&](const RtlExpr& n) {
          if (n.IsSubreg() && !n.children.empty() && n.children[0].IsReg() &&
              n.children[0].RegNo() == r && n.children[0].mode == mem_mode) {
            ++other_subreg_reads;
          }
        });
      };
      for (size_t j = i0 + 1; j < n0; ++j) {
        bool rd = false;
        bool kl = false;
        bool inv = false;
        RtlExpr probe = parsed[b0][j].pattern;
        StepSubwordZeroExtendWebInsn(&probe, r, mem_mode, full_mask, /*mutate=*/true, &rd, &kl,
                                     &inv);
        if (inv) {
          valid_web = false;
          break;
        }
        check_other_reads(probe);
        if (kl) {
          killed_in_b0_tail = true;
          break;
        }
      }
      if (!valid_web) {
        continue;
      }

      std::vector<bool> in_web(nb, false);
      std::vector<bool> live_out_of_web_blk(nb, false);
      std::vector<size_t> q;
      auto enqueue_live_succs = [&](size_t from_b) {
        live_out_of_web_blk[from_b] = true;
        for (size_t s : cfg->rpo_blocks[from_b].successors) {
          if (s < nb && live_in[s]) {
            if (s == b0) {
              valid_web = false;
              break;
            }
            if (!in_web[s]) {
              in_web[s] = true;
              q.push_back(s);
            }
          }
        }
      };
      if (!killed_in_b0_tail) {
        enqueue_live_succs(b0);
      }
      for (size_t qi = 0; valid_web && qi < q.size(); ++qi) {
        const size_t wb = q[qi];
        bool killed_wb = false;
        for (size_t j = 0; j < parsed[wb].size(); ++j) {
          bool rd = false;
          bool kl = false;
          bool inv = false;
          RtlExpr probe = parsed[wb][j].pattern;
          StepSubwordZeroExtendWebInsn(&probe, r, mem_mode, full_mask, /*mutate=*/true, &rd, &kl,
                                       &inv);
          if (inv) {
            valid_web = false;
            break;
          }
          check_other_reads(probe);
          if (kl) {
            killed_wb = true;
            break;
          }
        }
        if (valid_web && !killed_wb) {
          enqueue_live_succs(wb);
        }
      }
      for (size_t wb : q) {
        for (size_t p : preds[wb]) {
          if ((p != b0 && !in_web[p]) || !live_out_of_web_blk[p]) {
            valid_web = false;
          }
        }
      }
      // Per `combine.c:510-585` (`combine_instructions` resetting `reg_last_set`
      // at basic-block boundaries), a `B0` incoming subword stack-parameter load
      // without an in-`B0` `zero_extend` copy survives `combine` unmerged only
      // when its live web crosses out of `B0` into at least one successor block
      // (`!q.empty()`).
      if (!valid_web || other_subreg_reads < (found_zext_copy ? 1 : 2) ||
          (!found_zext_copy && q.empty())) {
        continue;
      }

      RtlExpr mem_expr = parsed[b0][i0].pattern.SetSrc().children[0];
      parsed[b0][i0].pattern.MutableSetDest().mode = mem_mode;
      parsed[b0][i0].pattern.MutableSetSrc() = std::move(mem_expr);
      parsed_cfg.CommitInsn(b0, i0, cfg);

      auto mutate_span = [&](size_t blk_idx, size_t start_j) {
        for (size_t j = start_j; j < parsed[blk_idx].size(); ++j) {
          bool rd = false;
          bool kl = false;
          bool inv = false;
          StepSubwordZeroExtendWebInsn(&parsed[blk_idx][j].pattern, r, mem_mode, full_mask,
                                       /*mutate=*/true, &rd, &kl, &inv);
          if (rd) {
            parsed_cfg.CommitInsn(blk_idx, j, cfg);
          }
          if (kl) {
            break;
          }
        }
      };
      mutate_span(b0, i0 + 1);
      for (size_t wb : q) {
        mutate_span(wb, 0);
      }
    }
  }
  parsed_cfg.FlushDirtyBlocks(cfg);
}

// Reverses `final.c:1933, 2095` (`alter_subreg`) on single-use non-volatile
// sub-word loads `(set (reg:QI/HI r) (mem:QI/HI addr))` feeding
// `(set (reg:SI d) (and:SI (subreg:SI (reg:QI/HI r) 0) (const_int C)))` with
// `0 < C < (QI ? 255 : 65535)` produced by `combine.c` (`force_to_mode`).
void NarrowSubwordMaskedLoadsInBlocks(RtlControlFlowGraph* cfg) {
  auto touches_gpr = [](const RtlExpr& expr, int target_r, int* read_cnt, bool* pure_kill,
                        bool* bad_ctrl_or_call) {
    *read_cnt = 0;
    *pure_kill = false;
    *bad_ctrl_or_call = false;
    if (expr.op == RtlOp::kSequence || IsReturnOrJumpPattern(expr)) {
      *bad_ctrl_or_call = true;
      return;
    }
    expr.Visit([&](const RtlExpr& n) {
      if (n.op == RtlOp::kCall || n.op == RtlOp::kUnspecVolatile || n.op == RtlOp::kAsmInput) {
        *bad_ctrl_or_call = true;
      }
    });
    if (*bad_ctrl_or_call) {
      return;
    }
    auto count_reads = [&](const RtlExpr& sub) {
      sub.Visit([&](const RtlExpr& n) {
        if (n.IsReg()) {
          const int nr = n.RegNo();
          if (nr == target_r || ((n.mode == RtlMachineMode::kDi || n.mode == RtlMachineMode::kDf) &&
                                 nr + 1 == target_r)) {
            ++(*read_cnt);
          }
        }
      });
    };
    auto check_elem = [&](const RtlExpr& elem) {
      if (elem.IsSet()) {
        if (!elem.SetDest().IsReg()) {
          count_reads(elem.SetDest());
        }
        count_reads(elem.SetSrc());
        if (elem.SetDest().IsReg()) {
          const int dr = elem.SetDest().RegNo();
          if (dr == target_r || ((elem.SetDest().mode == RtlMachineMode::kDi ||
                                  elem.SetDest().mode == RtlMachineMode::kDf) &&
                                 dr + 1 == target_r)) {
            *pure_kill = (*read_cnt == 0);
          }
        }
      } else if (elem.op == RtlOp::kClobber && !elem.children.empty() && elem.children[0].IsReg()) {
        if (elem.children[0].RegNo() == target_r) {
          *pure_kill = (*read_cnt == 0);
        }
      } else {
        count_reads(elem);
      }
    };
    if (expr.IsParallel()) {
      for (const RtlExpr& c : expr.children) {
        check_elem(c);
      }
    } else {
      check_elem(expr);
    }
  };

  Stage0ParsedCfg parsed_cfg = Stage0ParsedCfg::Parse(*cfg);
  for (size_t b = 0; b < parsed_cfg.parsed.size(); ++b) {
    auto& parsed = parsed_cfg.parsed[b];
    const auto& ok = parsed_cfg.ok[b];
    const size_t n = parsed.size();
    if (n < 2) {
      continue;
    }
    for (size_t i = 0; i + 1 < n; ++i) {
      if (!ok[i] || !parsed[i].pattern.IsSet()) {
        continue;
      }
      const RtlExpr& dst_i = parsed[i].pattern.SetDest();
      const RtlExpr& src_i = parsed[i].pattern.SetSrc();
      if (!dst_i.IsReg() || dst_i.mode != RtlMachineMode::kSi || dst_i.flags.volatil ||
          dst_i.flags.integrated || src_i.op != RtlOp::kZeroExtend ||
          src_i.mode != RtlMachineMode::kSi || src_i.children.size() != 1 ||
          !src_i.children[0].IsMem() || src_i.children[0].flags.volatil) {
        continue;
      }
      const int r = dst_i.RegNo();
      const RtlMachineMode mem_mode = src_i.children[0].mode;
      if (r < 2 || r > 25 || (mem_mode != RtlMachineMode::kQi && mem_mode != RtlMachineMode::kHi)) {
        continue;
      }
      const int64_t max_mask = (mem_mode == RtlMachineMode::kQi) ? 255 : 65535;

      for (size_t j = i + 1; j < n; ++j) {
        if (!ok[j]) {
          break;
        }
        int read_cnt = 0;
        bool pure_kill = false;
        bool bad = false;
        touches_gpr(parsed[j].pattern, r, &read_cnt, &pure_kill, &bad);
        if (bad || pure_kill) {
          break;
        }
        bool writes_r = false;
        if (parsed[j].pattern.IsSet() && parsed[j].pattern.SetDest().IsReg()) {
          const int dr = parsed[j].pattern.SetDest().RegNo();
          if (dr == r || ((parsed[j].pattern.SetDest().mode == RtlMachineMode::kDi ||
                           parsed[j].pattern.SetDest().mode == RtlMachineMode::kDf) &&
                          dr + 1 == r)) {
            writes_r = true;
          }
        }
        if (read_cnt == 0 && !writes_r) {
          continue;
        }
        if (!parsed[j].pattern.IsSet() || read_cnt != 1) {
          break;
        }
        const RtlExpr& dst_j = parsed[j].pattern.SetDest();
        const RtlExpr& src_j = parsed[j].pattern.SetSrc();
        const int d = dst_j.IsReg() ? dst_j.RegNo() : -1;
        const bool valid_d =
            (d >= 2 && d <= 25) || (d == 30 && !cfg->sideband.frame_pointer_needed);
        if (!dst_j.IsReg() || !valid_d || dst_j.mode != RtlMachineMode::kSi ||
            dst_j.flags.volatil || src_j.op != RtlOp::kAnd || src_j.mode != RtlMachineMode::kSi ||
            src_j.children.size() != 2 || !src_j.children[0].IsReg() ||
            src_j.children[0].RegNo() != r || src_j.children[0].mode != RtlMachineMode::kSi ||
            src_j.children[0].flags.volatil || src_j.children[0].flags.integrated ||
            !src_j.children[1].IsConstInt() || src_j.children[1].int_val <= 0 ||
            src_j.children[1].int_val >= max_mask) {
          break;
        }
        bool proven_dead_after_j = (d == r);
        for (size_t m = j + 1; !proven_dead_after_j && m < n; ++m) {
          if (!ok[m]) {
            break;
          }
          int m_reads = 0;
          bool m_kill = false;
          bool m_bad = false;
          touches_gpr(parsed[m].pattern, r, &m_reads, &m_kill, &m_bad);
          if (m_bad || m_reads > 0) {
            break;
          }
          if (m_kill) {
            proven_dead_after_j = true;
          }
        }
        if (proven_dead_after_j) {
          RtlExpr mem_expr = src_i.children[0];
          parsed[i].pattern.MutableSetDest().mode = mem_mode;
          parsed[i].pattern.MutableSetSrc() = std::move(mem_expr);
          RtlExpr narrow_reg = src_j.children[0];
          narrow_reg.mode = mem_mode;
          parsed[j].pattern.MutableSetSrc().children[0] =
              RtlExpr::MakeSubreg(RtlMachineMode::kSi, std::move(narrow_reg), 0);
          parsed_cfg.CommitInsn(b, i, cfg);
          parsed_cfg.CommitInsn(b, j, cfg);
        }
        break;
      }
    }
  }
  parsed_cfg.FlushDirtyBlocks(cfg);
}

constexpr uint8_t kGprReachNone = 0;
constexpr uint8_t kGprReachQi = 1u << 0;
constexpr uint8_t kGprReachHi = 1u << 1;
constexpr uint8_t kGprReachSi = 1u << 2;
constexpr uint8_t kGprReachSiConstInt = 1u << 3;
constexpr uint8_t kGprReachDiWord0 = 1u << 4;
constexpr uint8_t kGprReachDiWord1 = 1u << 5;
constexpr uint8_t kGprReachEntry = 1u << 6;
constexpr uint8_t kGprReachOther = 1u << 7;

using GprModeReachState = std::array<uint8_t, 32>;

bool IsAllocatableSubregGpr(int r, bool frame_pointer_needed) {
  if (r < 2 || r > 30) {
    return false;
  }
  if (r >= 26 && r <= 29) {
    return false;
  }
  if (frame_pointer_needed && r == 30) {
    return false;
  }
  return true;
}

bool ExprHasCallOp(const RtlExpr& expr) {
  if (expr.op == RtlOp::kCall || expr.op == RtlOp::kCallInsn) {
    return true;
  }
  for (const RtlExpr& ch : expr.children) {
    if (ExprHasCallOp(ch)) {
      return true;
    }
  }
  return false;
}

bool ExtractNarrowableConstInt(const RtlExpr& src, int64_t* out_c) {
  if (src.IsConstInt() && src.int_val >= -32768 && src.int_val <= 65535) {
    *out_c = src.int_val;
    return true;
  }
  if (src.op == RtlOp::kIor && src.mode == RtlMachineMode::kSi && src.children.size() == 2 &&
      src.children[0].IsHardReg() && !src.children[0].IsArgPointerReg() &&
      src.children[0].RegNo() == 0 && src.children[1].IsConstInt() &&
      src.children[1].int_val >= 32768 && src.children[1].int_val <= 65535) {
    *out_c = src.children[1].int_val;
    return true;
  }
  return false;
}

// Returns true iff every reference to `r` in `expr` appears as `(reg:SI r)`
// strictly inside low-bit-preserving `SImode` integer arithmetic.
bool IsLowBitPreservingSiOp(const RtlExpr& expr, int r) {
  if (expr.IsHardReg() && !expr.IsArgPointerReg() && expr.RegNo() == r) {
    return expr.mode == RtlMachineMode::kSi;
  }
  if (!expr.ContainsReg(r)) return true;
  if (expr.mode != RtlMachineMode::kSi) return false;
  switch (expr.op) {
    case RtlOp::kPlus:
    case RtlOp::kMinus:
    case RtlOp::kAnd:
    case RtlOp::kIor:
    case RtlOp::kXor:
    case RtlOp::kMult:
    case RtlOp::kNeg:
    case RtlOp::kNot:
      return std::all_of(expr.children.begin(), expr.children.end(),
                         [r](const RtlExpr& ch) { return IsLowBitPreservingSiOp(ch, r); });
    case RtlOp::kAshift:
      return expr.children.size() == 2 && IsLowBitPreservingSiOp(expr.children[0], r) &&
             !expr.children[1].ContainsReg(r);
    default:
      return false;
  }
}

// Returns the exclusive narrow read mode (`QI` or `HI`) across all reachable
// reads of `r` from `(start_b, start_j)` (or successors only when
// `start_at_succs_only`), or `kNone` if any read uses another mode or fails.
// When `out_rmw_sites != nullptr` and `allow_low_bit_preserving_rmw` is true,
// records every reached low-bit-preserving `SImode` RMW `(blk_i, insn_j,
// in_seq_slot)` and (if `out_exits_live != nullptr`) the blocks from which `r`
// exits live (`valid && !lifetime_ended`, including `start_b` when
// `!start_at_succs_only`) so callers can verify single-source dominance before
// wrapping those RMWs in `(subreg:SI (reg:M r) 0)`.
RtlMachineMode FindExclusiveSubwordReadMode(
    const RtlControlFlowGraph& cfg, const Stage0ParsedCfg& parsed_cfg, int r, size_t start_b,
    size_t start_j, bool start_at_succs_only, bool annulled_branch_taken_only,
    bool allow_low_bit_preserving_rmw = false,
    std::vector<std::tuple<size_t, size_t, bool>>* out_rmw_sites = nullptr,
    std::vector<bool>* out_exits_live = nullptr) {
  const size_t num_blocks = cfg.rpo_blocks.size();
  bool found_mode = false;
  RtlMachineMode narrow_mode = RtlMachineMode::kNone;
  bool valid = true;

  auto scan_reads = [&](const RtlExpr& sub) {
    sub.Visit([&](const RtlExpr& nd) {
      if (nd.IsHardReg() && !nd.IsArgPointerReg() && nd.RegNo() == r) {
        if (nd.mode != RtlMachineMode::kQi && nd.mode != RtlMachineMode::kHi) {
          valid = false;
        } else if (!found_mode) {
          found_mode = true;
          narrow_mode = nd.mode;
        } else if (narrow_mode != nd.mode) {
          valid = false;
        }
      }
    });
  };

  auto scan_pattern_and_notes = [&](size_t blk_i, size_t insn_j, const RtlPatternAndNotes& pnj,
                                    bool* lifetime_ended) {
    const RtlExpr& pj = pnj.pattern;
    if (pj.op == RtlOp::kUse) {
      scan_reads(pj);
      return;
    }
    if (pj.op == RtlOp::kReturn) {
      *lifetime_ended = true;
      return;
    }
    auto check_elem = [&](const RtlExpr& elem, bool in_seq_slot) {
      if (elem.op == RtlOp::kReturn) {
        *lifetime_ended = true;
        return;
      }
      if (elem.IsSet()) {
        if (allow_low_bit_preserving_rmw && elem.SetDest().IsHardReg() &&
            !elem.SetDest().IsArgPointerReg() && !elem.SetDest().flags.integrated &&
            !elem.SetDest().flags.volatil && elem.SetDest().RegNo() == r &&
            elem.SetDest().mode == RtlMachineMode::kSi && elem.SetSrc().ContainsReg(r) &&
            IsLowBitPreservingSiOp(elem.SetSrc(), r)) {
          if (out_rmw_sites != nullptr) {
            out_rmw_sites->emplace_back(blk_i, insn_j, in_seq_slot);
          }
          return;
        }
        if (elem.SetDest().IsMem()) {
          scan_reads(elem.SetDest());
        }
        scan_reads(elem.SetSrc());
        if (ExprHasCallOp(elem)) {
          if (r >= 4 && r <= 7) {
            valid = false;
          } else if (IsCallerSavedGpr(r)) {
            *lifetime_ended = true;
          }
        }
        if (elem.SetDest().IsHardReg() && !elem.SetDest().IsArgPointerReg()) {
          const int dr = elem.SetDest().RegNo();
          if (dr == r || (elem.SetDest().mode == RtlMachineMode::kDi && dr + 1 == r)) {
            *lifetime_ended = true;
          }
        }
      } else if (ExprHasCallOp(elem)) {
        scan_reads(elem);
        if (r >= 4 && r <= 7) {
          valid = false;
        } else if (IsCallerSavedGpr(r)) {
          *lifetime_ended = true;
        }
      } else if (elem.op == RtlOp::kClobber) {
        if (!elem.children.empty() && elem.children[0].IsHardReg() &&
            elem.children[0].RegNo() == r) {
          *lifetime_ended = true;
        }
      } else {
        scan_reads(elem);
      }
    };
    auto check_pat = [&](const RtlExpr& p, bool in_seq_slot) {
      if (p.IsParallel()) {
        for (const RtlExpr& ch : p.children) {
          check_elem(ch, in_seq_slot);
        }
      } else {
        check_elem(p, in_seq_slot);
      }
    };
    if (pj.op == RtlOp::kSequence) {
      if (pj.children.size() != 2) {
        valid = false;
        return;
      }
      auto head_pn = RtlPatternAndNotes::FromSequenceSubInsn(pj.children[0]);
      auto slot_pn = RtlPatternAndNotes::FromSequenceSubInsn(pj.children[1]);
      if (!head_pn.ok() || !slot_pn.ok()) {
        valid = false;
        return;
      }
      const bool head_is_call = (pj.children[0].op == RtlOp::kCallInsn);
      const bool head_is_annulled = pj.children[0].flags.unchanging;
      if (head_is_call) {
        scan_reads(slot_pn->pattern);
        if (slot_pn->pattern.IsSet() && slot_pn->pattern.SetDest().IsHardReg() &&
            slot_pn->pattern.SetDest().RegNo() == r) {
          *lifetime_ended = true;
        }
        if (!*lifetime_ended && valid) {
          check_pat(head_pn->pattern, /*in_seq_slot=*/false);
        }
      } else {
        check_pat(head_pn->pattern, /*in_seq_slot=*/false);
        if (!*lifetime_ended && valid && !head_is_annulled) {
          check_pat(slot_pn->pattern, /*in_seq_slot=*/true);
        }
      }
      return;
    }
    check_pat(pj, /*in_seq_slot=*/false);
    if (!*lifetime_ended) {
      for (const RtlRegNote& note : pnj.reg_notes) {
        if (note.kind == RtlMachineMode::kRegDead && note.datum.IsHardReg() &&
            !note.datum.IsArgPointerReg() && note.datum.RegNo() == r) {
          *lifetime_ended = true;
          break;
        }
      }
    }
  };

  std::vector<size_t> worklist;
  std::vector<bool> visited(num_blocks, false);
  std::vector<bool> exits_live(num_blocks, false);
  auto enqueue_succs = [&](size_t cur_b, bool taken_only) {
    for (size_t succ : cfg.rpo_blocks[cur_b].successors) {
      if (taken_only && succ == cur_b + 1) {
        continue;
      }
      if (succ < num_blocks && !visited[succ]) {
        visited[succ] = true;
        worklist.push_back(succ);
      }
    }
  };

  auto handle_block_exit = [&](size_t blk_i) {
    if (cfg.rpo_blocks[blk_i].successors.empty() &&
        cfg.rpo_blocks[blk_i].addr_vec_targets.empty()) {
      if (allow_low_bit_preserving_rmw && (r == 2 || r == 3)) valid = false;
    } else {
      enqueue_succs(blk_i, /*taken_only=*/false);
    }
  };

  if (start_at_succs_only) {
    enqueue_succs(start_b, annulled_branch_taken_only);
  } else {
    bool lifetime_ended = false;
    for (size_t j = start_j; j < parsed_cfg.parsed[start_b].size() && valid && !lifetime_ended;
         ++j) {
      if (!parsed_cfg.ok[start_b][j]) {
        valid = false;
        break;
      }
      scan_pattern_and_notes(start_b, j, parsed_cfg.parsed[start_b][j], &lifetime_ended);
    }
    if (valid && !lifetime_ended) {
      exits_live[start_b] = true;
      handle_block_exit(start_b);
    }
  }

  for (size_t wi = 0; wi < worklist.size() && valid; ++wi) {
    const size_t cur_b = worklist[wi];
    bool lifetime_ended = false;
    for (size_t j = 0; j < parsed_cfg.parsed[cur_b].size() && valid && !lifetime_ended; ++j) {
      if (!parsed_cfg.ok[cur_b][j]) {
        valid = false;
        break;
      }
      scan_pattern_and_notes(cur_b, j, parsed_cfg.parsed[cur_b][j], &lifetime_ended);
    }
    if (valid && !lifetime_ended) {
      exits_live[cur_b] = true;
      handle_block_exit(cur_b);
    }
  }

  if (out_exits_live != nullptr) {
    *out_exits_live = std::move(exits_live);
  }
  return (valid && found_mode) ? narrow_mode : RtlMachineMode::kNone;
}

// Wraps `SetDest()` and every `(reg:SI d)` read inside `SetSrc()` of a reached
// low-bit-preserving `SImode` RMW (single `SET` or `PARALLEL` element) in
// `(subreg:SI (reg:nm d) 0)`, reversing `final.c:1928-1946` (`alter_subreg`).
bool WrapLowBitRmwInParadoxicalSubreg(RtlExpr* pat, int d, RtlMachineMode nm) {
  auto wrap_set = [d, nm](RtlExpr* set_pat) -> bool {
    if (set_pat == nullptr || !set_pat->IsSet() || !set_pat->SetDest().IsHardReg() ||
        set_pat->SetDest().IsArgPointerReg() || set_pat->SetDest().RegNo() != d ||
        set_pat->SetDest().mode != RtlMachineMode::kSi) {
      return false;
    }
    RtlExpr narrow_dst = set_pat->SetDest();
    narrow_dst.mode = nm;
    set_pat->MutableSetDest() = RtlExpr::MakeSubreg(RtlMachineMode::kSi, std::move(narrow_dst), 0);
    set_pat->MutableSetSrc().Mutate([d, nm](RtlExpr& n) {
      if (n.IsHardReg() && !n.IsArgPointerReg() && n.RegNo() == d &&
          n.mode == RtlMachineMode::kSi) {
        RtlExpr narrow_use = n;
        narrow_use.mode = nm;
        n = RtlExpr::MakeSubreg(RtlMachineMode::kSi, std::move(narrow_use), 0);
      }
    });
    return true;
  };
  if (pat == nullptr) return false;
  if (pat->IsParallel()) {
    bool wrapped = false;
    for (RtlExpr& ch : pat->children) {
      if (wrap_set(&ch)) wrapped = true;
    }
    return wrapped;
  }
  return wrap_set(pat);
}

// Mirrors `final.c:1928-1946` (`alter_subreg`) + `local-alloc.c:714-755, 1076`
// (`optimize_reg_copy_1`): under `flag_expensive_optimizations`, a surviving
// `(set (reg:SI d) (reg:SI s))` whose `s` dies later in the same block whose
// reachable downstream uses of `d` (through low-bit-preserving `SImode` RMWs)
// exclusively observe one subword mode `M` (`QI`/`HI`) is narrowed to
// `(set (reg:M d) (reg:M s))` so `RestoreAlterSubregNarrowingOperands` restores
// `(subreg:M (reg:SI s) 0)`, and reached single-source low-bit-preserving RMWs
// on `d` are wrapped in `(subreg:SI (reg:M d) 0)`.
bool NarrowCopy1BlockedSubwordCopiesInBlocks(RtlControlFlowGraph* cfg,
                                             const CompilationProfile& profile) {
  if (!ParseCompilationProfileFlags(profile).flag_expensive_optimizations ||
      cfg->rpo_blocks.empty()) {
    return false;
  }
  bool gp64 = false, fp64 = false;
  DetectMipsRegisterWidthFlags(*cfg, &profile, &gp64, &fp64);
  const bool fp_needed = cfg->sideband.frame_pointer_needed;
  Stage0ParsedCfg parsed_cfg = Stage0ParsedCfg::Parse(*cfg, /*build_preds=*/true);
  auto has_reg_dead = [](const RtlPatternAndNotes& pn, int r, bool require_si) {
    return std::any_of(pn.reg_notes.begin(), pn.reg_notes.end(), [=](const RtlRegNote& n) {
      return n.kind == RtlMachineMode::kRegDead && n.datum.IsHardReg() &&
             !n.datum.IsArgPointerReg() && n.datum.RegNo() == r &&
             (!require_si || n.datum.mode == RtlMachineMode::kSi);
    });
  };
  bool changed = false;
  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    for (size_t i = 0; i < parsed_cfg.parsed[b].size(); ++i) {
      if (!parsed_cfg.ok[b][i]) continue;
      RtlPatternAndNotes& pn = parsed_cfg.parsed[b][i];
      RtlExpr& pat = pn.pattern;
      if (!pat.IsSet() || !pat.SetDest().IsHardReg() || !pat.SetSrc().IsHardReg() ||
          pat.SetDest().IsArgPointerReg() || pat.SetSrc().IsArgPointerReg() ||
          pat.SetDest().flags.integrated || pat.SetDest().flags.volatil ||
          pat.SetDest().flags.frame_related || pat.SetDest().mode != RtlMachineMode::kSi ||
          pat.SetSrc().mode != RtlMachineMode::kSi) {
        continue;
      }
      const int d = pat.SetDest().RegNo(), s = pat.SetSrc().RegNo();
      if (d == s || !IsAllocatableSubregGpr(d, fp_needed) ||
          !IsAllocatableSubregGpr(s, fp_needed) || has_reg_dead(pn, s, /*require_si=*/false)) {
        continue;
      }
      bool s_dies_later = false;
      for (size_t k = i + 1; k < parsed_cfg.parsed[b].size(); ++k) {
        if (!parsed_cfg.ok[b][k]) break;
        const RtlPatternAndNotes& kpn = parsed_cfg.parsed[b][k];
        const RtlExpr& kpat = kpn.pattern;
        if (kpat.op == RtlOp::kNote) {
          if (ParseRtlLoopNoteKind(kpat.str_val).has_value()) break;
          continue;
        }
        if (kpat.op == RtlOp::kCodeLabel || kpat.op == RtlOp::kBarrier ||
            kpat.op == RtlOp::kSequence || kpat.op == RtlOp::kUse || kpat.op == RtlOp::kClobber ||
            ExprHasCallOp(kpat) || IsAnyControlTransferPattern(kpat)) {
          break;
        }
        MipsHardRegSet kdefs, kuses;
        CollectHardRegDefsAndUses(kpat, gp64, fp64, &kdefs, &kuses);
        if (kdefs.Test(d)) break;
        if (kuses.Test(s) && has_reg_dead(kpn, s, /*require_si=*/true)) {
          s_dies_later = true;
          break;
        }
        if (kdefs.Test(s)) break;
      }
      if (!s_dies_later) continue;
      std::vector<std::tuple<size_t, size_t, bool>> rmw_sites;
      std::vector<bool> exits_live;
      const RtlMachineMode nm = FindExclusiveSubwordReadMode(
          *cfg, parsed_cfg, d, b, i + 1, /*start_at_succs_only=*/false,
          /*annulled_branch_taken_only=*/false,
          /*allow_low_bit_preserving_rmw=*/true, &rmw_sites, &exits_live);
      if (nm != RtlMachineMode::kQi && nm != RtlMachineMode::kHi) continue;
      pat.MutableSetDest().mode = nm;
      pat.MutableSetSrc().mode = nm;
      parsed_cfg.CommitInsn(b, i, cfg);
      auto is_dominated_by_copy_live_exit = [&](size_t rmw_b) -> bool {
        if (rmw_b == b) return true;
        if (b >= exits_live.size() || !exits_live[b]) return false;
        std::vector<bool> bvis(cfg->rpo_blocks.size(), false);
        std::vector<size_t> bq = {rmw_b};
        bvis[rmw_b] = true;
        for (size_t bi = 0; bi < bq.size(); ++bi) {
          const size_t u = bq[bi];
          if (u == 0 && b != 0) return false;
          const auto& upreds = parsed_cfg.preds[u];
          if (upreds.empty()) return false;
          for (size_t pb : upreds) {
            if (pb == b) continue;
            if (pb >= exits_live.size() || !exits_live[pb]) return false;
            if (!bvis[pb]) {
              bvis[pb] = true;
              bq.push_back(pb);
            }
          }
        }
        return true;
      };
      for (const auto& [rmw_b, rmw_j, in_seq_slot] : rmw_sites) {
        if (!is_dominated_by_copy_live_exit(rmw_b)) {
          continue;
        }
        RtlExpr& rpat = parsed_cfg.parsed[rmw_b][rmw_j].pattern;
        if (in_seq_slot) {
          if (rpat.op == RtlOp::kSequence && rpat.children.size() == 2 &&
              rpat.children[1].op == RtlOp::kInsn && !rpat.children[1].children.empty() &&
              WrapLowBitRmwInParadoxicalSubreg(&rpat.children[1].children[0], d, nm)) {
            parsed_cfg.CommitInsn(rmw_b, rmw_j, cfg);
          }
        } else if (WrapLowBitRmwInParadoxicalSubreg(&rpat, d, nm)) {
          parsed_cfg.CommitInsn(rmw_b, rmw_j, cfg);
        }
      }
      changed = true;
    }
  }
  parsed_cfg.FlushDirtyBlocks(cfg);
  return changed;
}

bool HasHardRegDeadNote(const RtlPatternAndNotes& pn, int regno) {
  return std::any_of(pn.reg_notes.begin(), pn.reg_notes.end(), [regno](const RtlRegNote& n) {
    return n.kind == RtlMachineMode::kRegDead && n.datum.IsHardReg() &&
           !n.datum.IsArgPointerReg() && n.datum.RegNo() == regno;
  });
}

bool MatchSextAshiftPair(const std::vector<RtlPatternAndNotes>& blk, size_t j, int src_reg,
                         int64_t shift_amt) {
  if (j + 1 >= blk.size()) return false;
  const RtlExpr& p0 = blk[j].pattern;
  const RtlExpr& p1 = blk[j + 1].pattern;
  if (!p0.IsSet() || !p1.IsSet() || !p0.SetDest().IsHardReg() || p0.SetDest().IsArgPointerReg() ||
      p0.SetDest().mode != RtlMachineMode::kSi || !p1.SetDest().IsHardReg() ||
      p1.SetDest().IsArgPointerReg() || p1.SetDest().mode != RtlMachineMode::kSi) {
    return false;
  }
  const int t = p0.SetDest().RegNo();
  if (p1.SetDest().RegNo() != t) return false;
  const RtlExpr& s0 = p0.SetSrc();
  const RtlExpr& s1 = p1.SetSrc();
  return s0.op == RtlOp::kAshift && s0.mode == RtlMachineMode::kSi && s0.children.size() == 2 &&
         s0.children[0].IsHardReg() && !s0.children[0].IsArgPointerReg() &&
         s0.children[0].mode == RtlMachineMode::kSi && s0.children[0].RegNo() == src_reg &&
         s0.children[1].IsConstInt() && s0.children[1].int_val == shift_amt &&
         s1.op == RtlOp::kAshiftrt && s1.mode == RtlMachineMode::kSi && s1.children.size() == 2 &&
         s1.children[0].IsHardReg() && !s1.children[0].IsArgPointerReg() &&
         s1.children[0].mode == RtlMachineMode::kSi && s1.children[0].RegNo() == t &&
         s1.children[1].IsConstInt() && s1.children[1].int_val == shift_amt;
}

// Mirrors `optabs.c:expand_binop` widening `HImode`/`QImode` arithmetic on
// MIPS (no `addhi3`/`subhi3`) to `SImode` over a paradoxical `(subreg:SI
// (reg:HI/QI d) 0)` whose destination `t` is immediately sign-extended back
// from `sub_mode` via `sll shift_amt; sra shift_amt` (`MatchSextAshiftPair`).
bool MatchLowBitsArithRhs(const RtlExpr& p0, int d, bool fp_needed, int* out_dst) {
  if (!p0.IsSet() || !p0.SetDest().IsHardReg() || p0.SetDest().IsArgPointerReg() ||
      p0.SetDest().mode != RtlMachineMode::kSi) {
    return false;
  }
  const int t = p0.SetDest().RegNo();
  if (!IsAllocatableSubregGpr(t, fp_needed)) return false;
  const RtlExpr& rhs = p0.SetSrc();
  if (rhs.mode != RtlMachineMode::kSi) return false;
  const bool low_bits_op = rhs.op == RtlOp::kPlus || rhs.op == RtlOp::kMinus ||
                           rhs.op == RtlOp::kAnd || rhs.op == RtlOp::kIor ||
                           rhs.op == RtlOp::kXor || rhs.op == RtlOp::kAshift ||
                           rhs.op == RtlOp::kMult || rhs.op == RtlOp::kNeg || rhs.op == RtlOp::kNot;
  if (!low_bits_op || rhs.children.empty()) return false;
  bool has_direct_d = false;
  bool bad_nested_d = false;
  for (const RtlExpr& ch : rhs.children) {
    if (ch.IsHardReg() && !ch.IsArgPointerReg() && ch.mode == RtlMachineMode::kSi &&
        ch.RegNo() == d) {
      has_direct_d = true;
    } else {
      ch.Visit([&](const RtlExpr& n) {
        if (n.IsHardReg() && !n.IsArgPointerReg() && n.RegNo() == d) {
          bad_nested_d = true;
        }
      });
    }
  }
  if (!has_direct_d || bad_nested_d) return false;
  *out_dst = t;
  return true;
}

bool MatchSextAshiftPairKillingSrc(const std::vector<RtlPatternAndNotes>& blk, size_t j,
                                   int src_reg, int64_t shift_amt) {
  if (!MatchSextAshiftPair(blk, j, src_reg, shift_amt)) return false;
  return blk[j].pattern.SetDest().RegNo() == src_reg || HasHardRegDeadNote(blk[j], src_reg);
}

bool ParseEpilogueDelayUses(const RtlControlFlowGraph& cfg, bool gp64, bool fp64,
                            MipsHardRegSet* epilogue_uses) {
  if (cfg.sideband.epilogue_delay_pattern.has_value() &&
      !cfg.sideband.epilogue_delay_pattern->empty()) {
    if (auto ep_pn = ParsePatternAndNotes(*cfg.sideband.epilogue_delay_pattern); ep_pn.ok()) {
      MipsHardRegSet ep_defs;
      CollectHardRegDefsAndUses(ep_pn->pattern, gp64, fp64, &ep_defs, epilogue_uses);
      return false;
    }
    return true;
  }
  return false;
}

// Reverses `final.c:1933, 2095` (`alter_subreg`) + `config/mips/mips.md:2340-2368,
// 2402-2430, 3364-3385, 3416-3437` (`extend{hi,qi}si2`, `extendhisi2_internal`,
// `extendqisi2_insn`, `mov{hi,qi}_internal2`) for narrowed subword copies
// `(set (reg:QI/HI d) (subreg:QI/HI (reg:SI s) 0))` fed by a sign-extending
// load `(set (reg:SI s) (sign_extend:SI (mem:QI/HI ...)))` whose sole reachable
// uses are redundant-looking `ashift` + `ashiftrt` by `24`/`16`
// (`(ashift:SI (subreg:SI (reg:QI/HI d) 0) 24|16)`). Preserving `QImode`/`HImode`
// on `d` prevents `combine.c:7258-7294` (`num_sign_bit_copies`) from eliminating
// the downstream sign-extension pair.
// Matches a subword memory store `(set (mem:sub_mode addr) (reg:sub_mode d))`
// or `(set (mem:sub_mode addr) (subreg:sub_mode (reg:SI d) 0))` whose address
// does not read `d` (`final.c` + `mips.md` `sb`/`sh`).
bool MatchNarrowSubwordStoreUse(const RtlExpr& pat, int d, RtlMachineMode sub_mode) {
  if (!pat.IsSet() || pat.children.size() != 2 || !pat.SetDest().IsMem() ||
      pat.SetDest().mode != sub_mode || pat.SetDest().children.size() != 1 ||
      pat.SetDest().children[0].ContainsReg(d)) {
    return false;
  }
  const RtlExpr& rhs = pat.SetSrc();
  if (rhs.IsHardReg() && !rhs.IsArgPointerReg() && rhs.mode == sub_mode && rhs.RegNo() == d) {
    return true;
  }
  return rhs.op == RtlOp::kSubreg && rhs.mode == sub_mode && rhs.int_val == 0 &&
         rhs.children.size() == 1 && rhs.children[0].IsHardReg() &&
         !rhs.children[0].IsArgPointerReg() && rhs.children[0].mode == RtlMachineMode::kSi &&
         rhs.children[0].RegNo() == d;
}

bool NarrowSignExtendedSubwordCopiesInBlocks(RtlControlFlowGraph* cfg,
                                             const CompilationProfile& profile) {
  const size_t nb = cfg->rpo_blocks.size();
  if (nb == 0 || profile.optimize_level <= 0) return false;
  bool gp64 = false, fp64 = false;
  DetectMipsRegisterWidthFlags(*cfg, &profile, &gp64, &fp64);
  if (gp64) return false;
  const bool fp_needed = cfg->sideband.frame_pointer_needed;
  Stage0ParsedCfg parsed_cfg = Stage0ParsedCfg::Parse(*cfg, /*build_preds=*/true);
  if (!parsed_cfg.AllParsed()) return false;

  MipsHardRegSet epilogue_uses;
  const bool epilogue_parse_failed = ParseEpilogueDelayUses(*cfg, gp64, fp64, &epilogue_uses);

  auto call_uses_arg_d = [&](size_t cur_b, size_t j, int d,
                             const RtlPatternAndNotes* sub_call_pn) -> bool {
    if (sub_call_pn != nullptr && sub_call_pn->has_explicit_call_fusage) {
      return std::any_of(sub_call_pn->call_fusage.begin(), sub_call_pn->call_fusage.end(),
                         [d](const RtlExpr& fu) { return fu.ContainsReg(d); });
    }
    if (j < cfg->rpo_blocks[cur_b].rtl_insns.size() &&
        cfg->rpo_blocks[cur_b].rtl_insns[j].has_explicit_call_fusage) {
      const auto& fusage = cfg->rpo_blocks[cur_b].rtl_insns[j].call_fusage;
      return std::any_of(fusage.begin(), fusage.end(),
                         [d](const RtlExpr& fu) { return fu.ContainsReg(d); });
    }
    // Mirrors `ApplyCallClobbersAndUses` (`mips_idiom_utils.cc:2901-2909`):
    // without explicit `CALL_INSN_FUNCTION_USAGE`, conservatively treat `$a0..$a3`
    // as potential call argument uses.
    return d >= 4 && d <= 7;
  };

  auto is_plain_si_copy = [&](const RtlExpr& pat, int* out_d, int* out_s) -> bool {
    if (!pat.IsSet() || !pat.SetDest().IsHardReg() || !pat.SetSrc().IsHardReg() ||
        pat.SetDest().IsArgPointerReg() || pat.SetSrc().IsArgPointerReg() ||
        pat.SetDest().flags.integrated || pat.SetDest().flags.volatil ||
        pat.SetDest().flags.frame_related || pat.SetDest().mode != RtlMachineMode::kSi ||
        pat.SetSrc().mode != RtlMachineMode::kSi) {
      return false;
    }
    const int d = pat.SetDest().RegNo();
    const int s = pat.SetSrc().RegNo();
    if (d == s || !IsAllocatableSubregGpr(d, fp_needed) || !IsAllocatableSubregGpr(s, fp_needed)) {
      return false;
    }
    *out_d = d;
    *out_s = s;
    return true;
  };

  auto match_low_bits_arith_then_sext = [&](const std::vector<RtlPatternAndNotes>& blk, size_t j,
                                            int d, int64_t shift_amt, int* out_dst) -> bool {
    if (j + 2 >= blk.size()) return false;
    int t = -1;
    if (!MatchLowBitsArithRhs(blk[j].pattern, d, fp_needed, &t)) return false;
    if (!MatchSextAshiftPairKillingSrc(blk, j + 1, t, shift_amt)) return false;
    *out_dst = t;
    return true;
  };

  bool changed = false;
  for (size_t b0 = 0; b0 < nb; ++b0) {
    const auto& blk0 = parsed_cfg.parsed[b0];
    for (size_t i0 = 0; i0 < blk0.size(); ++i0) {
      bool in_seq_slot = false;
      const RtlExpr* copy_pat = &blk0[i0].pattern;
      if (copy_pat->op == RtlOp::kSequence && copy_pat->children.size() == 2 &&
          copy_pat->children[0].op == RtlOp::kJumpInsn && !copy_pat->children[0].flags.unchanging &&
          copy_pat->children[1].op == RtlOp::kInsn && !copy_pat->children[1].children.empty()) {
        in_seq_slot = true;
        copy_pat = &copy_pat->children[1].children[0];
      }
      int d = -1, s = -1;
      if (!is_plain_si_copy(*copy_pat, &d, &s)) continue;

      // Require `s` to be defined earlier in `b0` by `(set (reg:SI s) (sign_extend:SI
      // (mem:QI/HI)))`.
      RtlMachineMode sub_mode = RtlMachineMode::kNone;
      for (size_t rev = i0; rev > 0; --rev) {
        const RtlExpr& pp = blk0[rev - 1].pattern;
        if (pp.op == RtlOp::kNote || pp.op == RtlOp::kUse || pp.op == RtlOp::kClobber) continue;
        if (pp.op == RtlOp::kSequence || pp.op == RtlOp::kCodeLabel || ExprHasCallOp(pp) ||
            IsAnyControlTransferPattern(pp)) {
          break;
        }
        MipsHardRegSet pdefs, puses;
        CollectHardRegDefsAndUses(pp, gp64, fp64, &pdefs, &puses);
        if (pdefs.Test(s)) {
          if (pp.IsSet() && pp.SetDest().IsHardReg() && pp.SetDest().RegNo() == s &&
              pp.SetDest().mode == RtlMachineMode::kSi && pp.SetSrc().op == RtlOp::kSignExtend &&
              pp.SetSrc().mode == RtlMachineMode::kSi && pp.SetSrc().children.size() == 1 &&
              pp.SetSrc().children[0].IsMem() &&
              (pp.SetSrc().children[0].mode == RtlMachineMode::kQi ||
               pp.SetSrc().children[0].mode == RtlMachineMode::kHi)) {
            sub_mode = pp.SetSrc().children[0].mode;
          }
          break;
        }
      }
      if (sub_mode == RtlMachineMode::kNone) continue;
      const int64_t shift_amt = (sub_mode == RtlMachineMode::kQi) ? 24 : 16;

      // Forward BFS over reachable uses of `d` before `d` is overwritten,
      // recording per-edge live exits so backward dominance checks are exact
      // across multi-hop joins, killed predecessors, and annulled branches.
      std::vector<bool> visited_entry(nb, false);
      absl::btree_set<std::pair<size_t, size_t>> live_edges;
      std::vector<std::pair<size_t, size_t>> queue;
      absl::btree_set<std::pair<size_t, size_t>> ashift_sites;
      absl::btree_set<std::pair<size_t, size_t>> arith_sites;
      absl::btree_set<std::pair<size_t, size_t>> seq_slot_arith_sites;
      absl::btree_set<std::pair<size_t, size_t>> store_sites;
      absl::btree_set<std::pair<size_t, size_t>> seq_slot_store_sites;
      bool valid = true;
      const auto& live_at_start = cfg->sideband.basic_block_live_at_start;
      auto enqueue_live_edge = [&](size_t from_b, size_t succ) {
        if (succ >= nb) return;
        // If Stage-0 backward hard-reg liveness (`ReconstructPostDbrHardRegLivenessAndReturnUse`)
        // proved `d` is dead entering `succ`, `from_b -> succ` carries no live use of `d`.
        if (!live_at_start.empty()) {
          if (const auto lit = live_at_start.find(static_cast<int>(succ));
              lit != live_at_start.end() && !lit->second.contains(d)) {
            return;
          }
        }
        live_edges.insert({from_b, succ});
        if (!visited_entry[succ]) {
          visited_entry[succ] = true;
          queue.emplace_back(succ, 0);
        }
      };
      if (in_seq_slot) {
        for (size_t succ : cfg->rpo_blocks[b0].successors) enqueue_live_edge(b0, succ);
        for (size_t target : cfg->rpo_blocks[b0].addr_vec_targets) enqueue_live_edge(b0, target);
      } else {
        queue.emplace_back(b0, i0 + 1);
      }

      for (size_t qi = 0; qi < queue.size() && valid; ++qi) {
        const auto [cur_b, start_j] = queue[qi];
        const auto& cur_blk = parsed_cfg.parsed[cur_b];
        bool killed = false;
        bool killed_taken_only = false;
        for (size_t j = start_j; j < cur_blk.size(); ++j) {
          const RtlExpr& jp = cur_blk[j].pattern;
          if (jp.op == RtlOp::kNote || jp.op == RtlOp::kCodeLabel || jp.op == RtlOp::kBarrier) {
            continue;
          }
          if (MatchSextAshiftPair(cur_blk, j, d, shift_amt)) {
            ashift_sites.insert({cur_b, j});
            if (jp.SetDest().RegNo() == d || HasHardRegDeadNote(cur_blk[j], d)) {
              killed = true;
              break;
            }
            continue;
          }
          int arith_dst = -1;
          if (match_low_bits_arith_then_sext(cur_blk, j, d, shift_amt, &arith_dst)) {
            arith_sites.insert({cur_b, j});
            if (arith_dst == d || HasHardRegDeadNote(cur_blk[j], d)) {
              killed = true;
              break;
            }
            continue;
          }
          if (MatchNarrowSubwordStoreUse(jp, d, sub_mode)) {
            store_sites.insert({cur_b, j});
            if (HasHardRegDeadNote(cur_blk[j], d)) {
              killed = true;
              break;
            }
            continue;
          }
          if (jp.op == RtlOp::kSequence) {
            if (jp.children.size() != 2) {
              valid = false;
              break;
            }
            auto head_pn = RtlPatternAndNotes::FromSequenceSubInsn(jp.children[0]);
            auto slot_pn = RtlPatternAndNotes::FromSequenceSubInsn(jp.children[1]);
            if (!head_pn.ok() || !slot_pn.ok()) {
              valid = false;
              break;
            }
            if (jp.children[0].op == RtlOp::kCallInsn) {
              MipsHardRegSet sdefs, suses, cdefs, cuses;
              CollectHardRegDefsAndUses(slot_pn->pattern, gp64, fp64, &sdefs, &suses);
              if (suses.Test(d)) {
                valid = false;
                break;
              }
              if (sdefs.Test(d)) {
                killed = true;
                break;
              }
              CollectHardRegDefsAndUses(head_pn->pattern, gp64, fp64, &cdefs, &cuses);
              if (cuses.Test(d) || call_uses_arg_d(cur_b, j, d, &*head_pn)) {
                valid = false;
                break;
              }
              if (cdefs.Test(d) || d < 16 || d == 24 || d == 25) {
                killed = true;
                break;
              }
            } else if (jp.children[0].op == RtlOp::kJumpInsn && jp.children[1].op == RtlOp::kInsn) {
              MipsHardRegSet hdefs, huses, sdefs, suses;
              CollectHardRegDefsAndUses(head_pn->pattern, gp64, fp64, &hdefs, &huses);
              if (huses.Test(d)) {
                valid = false;
                break;
              }
              if (hdefs.Test(d)) {
                killed = true;
                break;
              }
              CollectHardRegDefsAndUses(slot_pn->pattern, gp64, fp64, &sdefs, &suses);
              if (suses.Test(d)) {
                if (MatchNarrowSubwordStoreUse(slot_pn->pattern, d, sub_mode)) {
                  seq_slot_store_sites.insert({cur_b, j});
                } else {
                  // `dbr_schedule` (`reorg.c:2950-3250`) may hoist a low-bits
                  // widened subword op `(set (reg:SI t) (op:SI (subreg:SI
                  // (reg:HI/QI d) 0) ...))` into the branch delay slot when `t`
                  // is immediately sign-extended at every live successor entry.
                  int slot_t = -1;
                  const bool is_annulled = jp.children[0].flags.unchanging;
                  bool slot_sext_ok = false;
                  if (j + 1 == cur_blk.size() && cfg->rpo_blocks[cur_b].addr_vec_targets.empty() &&
                      !cfg->rpo_blocks[cur_b].successors.empty() &&
                      MatchLowBitsArithRhs(slot_pn->pattern, d, fp_needed, &slot_t)) {
                    const bool has_non_fallthrough_succ = std::any_of(
                        cfg->rpo_blocks[cur_b].successors.begin(),
                        cfg->rpo_blocks[cur_b].successors.end(),
                        [fallthrough_b = cur_b + 1](size_t s) { return s != fallthrough_b; });
                    bool saw_sext_succ = false;
                    bool all_succs_ok = true;
                    for (size_t succ : cfg->rpo_blocks[cur_b].successors) {
                      if (is_annulled && has_non_fallthrough_succ && succ == cur_b + 1) continue;
                      if (succ >= nb) {
                        all_succs_ok = false;
                        break;
                      }
                      if (!live_at_start.empty()) {
                        if (const auto lit = live_at_start.find(static_cast<int>(succ));
                            lit != live_at_start.end() && !lit->second.contains(slot_t)) {
                          continue;
                        }
                      }
                      const auto& sblk = parsed_cfg.parsed[succ];
                      size_t first_idx = 0;
                      while (first_idx < sblk.size() &&
                             (sblk[first_idx].pattern.op == RtlOp::kNote ||
                              sblk[first_idx].pattern.op == RtlOp::kCodeLabel)) {
                        ++first_idx;
                      }
                      if (MatchSextAshiftPairKillingSrc(sblk, first_idx, slot_t, shift_amt)) {
                        saw_sext_succ = true;
                      } else {
                        all_succs_ok = false;
                        break;
                      }
                    }
                    slot_sext_ok = all_succs_ok && saw_sext_succ;
                  }
                  if (!slot_sext_ok) {
                    valid = false;
                    break;
                  }
                  seq_slot_arith_sites.insert({cur_b, j});
                }
              }
              if (sdefs.Test(d)) {
                // Annulled branch (`INSN_ANNULLED_BRANCH_P`, `/u`): delay slot
                // only executes on the taken edge, leaving fallthrough live.
                if (jp.children[0].flags.unchanging) {
                  killed_taken_only = true;
                } else {
                  killed = true;
                  break;
                }
              }
            } else {
              valid = false;
              break;
            }
            continue;
          }
          MipsHardRegSet jdefs, juses;
          CollectHardRegDefsAndUses(jp, gp64, fp64, &jdefs, &juses);
          if (juses.Test(d)) {
            valid = false;
            break;
          }
          if (jp.op == RtlOp::kReturn) {
            if (d == 2 || d == 3 || epilogue_parse_failed || epilogue_uses.Test(d)) {
              valid = false;
              break;
            }
          }
          if (ExprHasCallOp(jp)) {
            if (call_uses_arg_d(cur_b, j, d, /*sub_call_pn=*/nullptr)) {
              valid = false;
              break;
            }
            if (d < 16 || d == 24 || d == 25) {
              killed = true;
              break;
            }
          }
          if (jdefs.Test(d) || HasHardRegDeadNote(cur_blk[j], d)) {
            killed = true;
            break;
          }
        }
        if (!valid || killed) continue;
        if (cfg->rpo_blocks[cur_b].successors.empty() &&
            cfg->rpo_blocks[cur_b].addr_vec_targets.empty()) {
          if (d == 2 || d == 3 || epilogue_parse_failed || epilogue_uses.Test(d)) {
            valid = false;
          }
          continue;
        }
        for (size_t succ : cfg->rpo_blocks[cur_b].successors) {
          if (killed_taken_only && succ != cur_b + 1) continue;
          enqueue_live_edge(cur_b, succ);
        }
        if (!killed_taken_only) {
          for (size_t target : cfg->rpo_blocks[cur_b].addr_vec_targets) {
            enqueue_live_edge(cur_b, target);
          }
        }
      }
      if (!valid || (ashift_sites.empty() && store_sites.empty() && seq_slot_store_sites.empty())) {
        continue;
      }

      // Require every use site not strictly after `i0` in `b0` to be transitively
      // dominated by live exits from `b0` (mirrors `is_dominated_by_copy_live_exit`),
      // rejecting multi-hop un-narrowed predecessors, killed predecessors, and
      // un-narrowed loop entries into `b0` before `i0`.
      auto is_dominated_by_def_live_exit = [&](size_t ub, size_t uj) -> bool {
        if (!in_seq_slot && ub == b0 && uj > i0) return true;
        if (ub == 0) return false;
        std::vector<bool> bvis(nb, false);
        std::vector<size_t> bq = {ub};
        bvis[ub] = true;
        for (size_t bi = 0; bi < bq.size(); ++bi) {
          const size_t u = bq[bi];
          if (u == 0) return false;
          const auto& upreds = parsed_cfg.preds[u];
          if (upreds.empty()) return false;
          for (size_t pb : upreds) {
            if (!live_edges.contains({pb, u})) return false;
            if (pb == b0) continue;
            if (!bvis[pb]) {
              bvis[pb] = true;
              bq.push_back(pb);
            }
          }
        }
        return true;
      };
      for (const auto& [ub, uj] : ashift_sites) {
        if (!is_dominated_by_def_live_exit(ub, uj)) {
          valid = false;
          break;
        }
      }
      for (const auto& [ub, uj] : arith_sites) {
        if (!valid || !is_dominated_by_def_live_exit(ub, uj)) {
          valid = false;
          break;
        }
      }
      for (const auto& [ub, uj] : seq_slot_arith_sites) {
        if (!valid || !is_dominated_by_def_live_exit(ub, uj)) {
          valid = false;
          break;
        }
      }
      for (const auto& [ub, uj] : store_sites) {
        if (!valid || !is_dominated_by_def_live_exit(ub, uj)) {
          valid = false;
          break;
        }
      }
      for (const auto& [ub, uj] : seq_slot_store_sites) {
        if (!valid || !is_dominated_by_def_live_exit(ub, uj)) {
          valid = false;
          break;
        }
      }
      if (!valid) continue;

      RtlExpr* mut_copy = in_seq_slot ? &parsed_cfg.parsed[b0][i0].pattern.children[1].children[0]
                                      : &parsed_cfg.parsed[b0][i0].pattern;
      mut_copy->MutableSetDest().mode = sub_mode;
      RtlExpr orig_src = mut_copy->SetSrc();
      mut_copy->MutableSetSrc() = RtlExpr::MakeSubreg(sub_mode, std::move(orig_src), /*word=*/0);
      parsed_cfg.CommitInsn(b0, i0, cfg);

      for (const auto& [ub, uj] : ashift_sites) {
        RtlExpr& shift_pat = parsed_cfg.parsed[ub][uj].pattern;
        RtlExpr d_narrow = shift_pat.SetSrc().children[0];
        d_narrow.mode = sub_mode;
        shift_pat.MutableSetSrc().children[0] =
            RtlExpr::MakeSubreg(RtlMachineMode::kSi, std::move(d_narrow), /*word=*/0);
        parsed_cfg.CommitInsn(ub, uj, cfg);
      }
      auto rewrite_arith_pat = [&](RtlExpr& arith_pat) {
        for (RtlExpr& ch : arith_pat.MutableSetSrc().children) {
          if (ch.IsHardReg() && !ch.IsArgPointerReg() && ch.mode == RtlMachineMode::kSi &&
              ch.RegNo() == d) {
            RtlExpr d_narrow = ch;
            d_narrow.mode = sub_mode;
            ch = RtlExpr::MakeSubreg(RtlMachineMode::kSi, std::move(d_narrow), /*word=*/0);
          }
        }
      };
      for (const auto& [ub, uj] : arith_sites) {
        rewrite_arith_pat(parsed_cfg.parsed[ub][uj].pattern);
        parsed_cfg.CommitInsn(ub, uj, cfg);
      }
      for (const auto& [ub, uj] : seq_slot_arith_sites) {
        rewrite_arith_pat(parsed_cfg.parsed[ub][uj].pattern.children[1].children[0]);
        parsed_cfg.CommitInsn(ub, uj, cfg);
      }
      auto rewrite_store_pat = [&](RtlExpr& store_pat) {
        if (store_pat.SetSrc().op == RtlOp::kSubreg && !store_pat.SetSrc().children.empty()) {
          RtlExpr d_narrow = store_pat.SetSrc().children[0];
          d_narrow.mode = sub_mode;
          store_pat.MutableSetSrc() = std::move(d_narrow);
        }
      };
      for (const auto& [ub, uj] : store_sites) {
        rewrite_store_pat(parsed_cfg.parsed[ub][uj].pattern);
        parsed_cfg.CommitInsn(ub, uj, cfg);
      }
      for (const auto& [ub, uj] : seq_slot_store_sites) {
        rewrite_store_pat(parsed_cfg.parsed[ub][uj].pattern.children[1].children[0]);
        parsed_cfg.CommitInsn(ub, uj, cfg);
      }
      changed = true;
    }
  }
  parsed_cfg.FlushDirtyBlocks(cfg);
  return changed;
}

// Mirrors `reorg.c:1953-2141, 3349` (`redundant_insn`): checks whether an
// identical prior `(set (reg:SI r) (const_int c_val))` reaches `(b, i)` across
// `CODE_LABEL`-free fallthrough without an intervening definition of `r`.
bool HasRedundantPriorSiConstLoad(const RtlControlFlowGraph& cfg, const Stage0ParsedCfg& parsed_cfg,
                                  size_t b, size_t i, int r, int64_t c_val) {
  auto is_identical_si_const_set = [&](const RtlExpr& p) -> bool {
    int64_t prior_val = 0;
    return p.IsSet() && p.SetDest().IsHardReg() && !p.SetDest().IsArgPointerReg() &&
           p.SetDest().mode == RtlMachineMode::kSi && p.SetDest().RegNo() == r &&
           ExtractNarrowableConstInt(p.SetSrc(), &prior_val) && prior_val == c_val;
  };
  auto pattern_defs_r = [&](const RtlExpr& p) -> bool {
    MipsHardRegSet defs, uses;
    CollectHardRegDefsAndUses(p, /*gp64=*/false, /*fp64=*/false, &defs, &uses);
    return defs.Test(r);
  };
  size_t scan_b = b;
  size_t scan_end = i;
  while (true) {
    for (size_t rev = scan_end; rev > 0; --rev) {
      const size_t k = rev - 1;
      if (!parsed_cfg.ok[scan_b][k]) {
        return false;
      }
      const RtlExpr& kp = parsed_cfg.parsed[scan_b][k].pattern;
      if (kp.op == RtlOp::kNote || kp.op == RtlOp::kUse || kp.op == RtlOp::kClobber) {
        continue;
      }
      if (kp.op == RtlOp::kSequence && kp.children.size() == 2) {
        if (kp.children[0].op == RtlOp::kCallInsn) {
          return false;
        }
        const bool seq_annulled = kp.children[0].flags.unchanging;
        if (!seq_annulled && kp.children[1].op == RtlOp::kInsn &&
            !kp.children[1].children.empty()) {
          const RtlExpr& sp = kp.children[1].children[0];
          if (is_identical_si_const_set(sp)) {
            return true;
          }
          if (pattern_defs_r(sp)) {
            return false;
          }
        }
        if (!kp.children[0].children.empty() && pattern_defs_r(kp.children[0].children[0])) {
          return false;
        }
        continue;
      }
      if (ExprHasCallOp(kp)) {
        return false;
      }
      if (is_identical_si_const_set(kp)) {
        return true;
      }
      if (pattern_defs_r(kp)) {
        return false;
      }
    }
    if (cfg.rpo_blocks[scan_b].has_label || scan_b == 0) {
      return false;
    }
    const auto& prev_succs = cfg.rpo_blocks[scan_b - 1].successors;
    if (std::find(prev_succs.begin(), prev_succs.end(), scan_b) == prev_succs.end()) {
      return false;
    }
    --scan_b;
    scan_end = parsed_cfg.parsed[scan_b].size();
  }
}

// Reverses GCC 2.7.2 `config/mips/mips.md:3364, 3416` (`movhi_internal2` /
// `movqi_internal2`) + `config/mips/mips.c:902-1120` (`mips_move_1word`), where
// constant loads into `QI`/`HI` pseudos (`li $r, C` / `ori $r, $0, C`) are
// indistinguishable in assembly from `SImode` loads. Narrows any `SImode`
// constant load (including branch delay-slot constant loads and cross-block
// constant loads feeding shared store tails) whose entire reachable lifetime
// across the CFG is read exclusively in a single narrow mode `QI`/`HI` fitting `C`.
bool NarrowDeadSubwordConstLoadsInBlocks(RtlControlFlowGraph* cfg) {
  const bool fp_needed = cfg->sideband.frame_pointer_needed;
  Stage0ParsedCfg parsed_cfg = Stage0ParsedCfg::Parse(*cfg);
  auto& all_parsed = parsed_cfg.parsed;
  const auto& all_ok = parsed_cfg.ok;

  bool any_changed = false;
  for (size_t b = 0; b < all_parsed.size(); ++b) {
    const size_t n = all_parsed[b].size();
    for (size_t i = 0; i < n; ++i) {
      if (!all_ok[b][i]) {
        continue;
      }
      // Case 1: top-level `(set (reg:SI r) (const_int c_val))`.
      if (all_parsed[b][i].pattern.IsSet() && all_parsed[b][i].pattern.SetDest().IsHardReg() &&
          !all_parsed[b][i].pattern.SetDest().IsArgPointerReg() &&
          all_parsed[b][i].pattern.SetDest().mode == RtlMachineMode::kSi &&
          !all_parsed[b][i].pattern.SetDest().flags.volatil &&
          !all_parsed[b][i].pattern.SetDest().flags.integrated) {
        const int r = all_parsed[b][i].pattern.SetDest().RegNo();
        int64_t c_val = 0;
        if (!IsAllocatableSubregGpr(r, fp_needed) ||
            !ExtractNarrowableConstInt(all_parsed[b][i].pattern.SetSrc(), &c_val)) {
          continue;
        }
        const RtlMachineMode narrow_mode = FindExclusiveSubwordReadMode(
            *cfg, parsed_cfg, r, b, i + 1, /*start_at_succs_only=*/false,
            /*annulled_branch_taken_only=*/false);
        const bool fits = (narrow_mode == RtlMachineMode::kQi && c_val >= -128 && c_val <= 255) ||
                          (narrow_mode == RtlMachineMode::kHi && c_val >= -32768 && c_val <= 65535);
        if (!fits) {
          continue;
        }
        all_parsed[b][i].pattern.MutableSetDest().mode = narrow_mode;
        if (!all_parsed[b][i].pattern.SetSrc().IsConstInt()) {
          all_parsed[b][i].pattern.MutableSetSrc() = RtlExpr::MakeConstInt(c_val);
        }
        parsed_cfg.CommitInsn(b, i, cfg);
        any_changed = true;
        continue;
      }
      // Case 2: branch delay-slot `(sequence [(jump_insn ...) (insn (set (reg:SI r) (const_int
      // c_val)))])` whose consumer sits at the entry of successor block(s).
      if (i + 1 == n && all_parsed[b][i].pattern.op == RtlOp::kSequence &&
          all_parsed[b][i].pattern.children.size() == 2 &&
          all_parsed[b][i].pattern.children[0].op == RtlOp::kJumpInsn &&
          all_parsed[b][i].pattern.children[1].op == RtlOp::kInsn &&
          !all_parsed[b][i].pattern.children[1].children.empty()) {
        RtlExpr& slot_pat = all_parsed[b][i].pattern.children[1].children[0];
        if (!slot_pat.IsSet() || !slot_pat.SetDest().IsHardReg() ||
            slot_pat.SetDest().IsArgPointerReg() ||
            slot_pat.SetDest().mode != RtlMachineMode::kSi || slot_pat.SetDest().flags.volatil ||
            slot_pat.SetDest().flags.integrated) {
          continue;
        }
        const int r = slot_pat.SetDest().RegNo();
        int64_t c_val = 0;
        if (!IsAllocatableSubregGpr(r, fp_needed) ||
            !ExtractNarrowableConstInt(slot_pat.SetSrc(), &c_val)) {
          continue;
        }
        if (all_parsed[b][i].pattern.children[1].flags.in_struct &&
            all_parsed[b][i].pattern.children[0].ContainsReg(r) &&
            !HasRedundantPriorSiConstLoad(*cfg, parsed_cfg, b, i, r, c_val)) {
          continue;
        }
        const bool annulled = all_parsed[b][i].pattern.children[0].flags.unchanging;
        const RtlMachineMode narrow_mode =
            FindExclusiveSubwordReadMode(*cfg, parsed_cfg, r, b, n, /*start_at_succs_only=*/true,
                                         /*annulled_branch_taken_only=*/annulled);
        const bool fits = (narrow_mode == RtlMachineMode::kQi && c_val >= -128 && c_val <= 255) ||
                          (narrow_mode == RtlMachineMode::kHi && c_val >= -32768 && c_val <= 65535);
        if (!fits) {
          continue;
        }
        slot_pat.MutableSetDest().mode = narrow_mode;
        if (!slot_pat.SetSrc().IsConstInt()) {
          slot_pat.MutableSetSrc() = RtlExpr::MakeConstInt(c_val);
        }
        parsed_cfg.CommitInsn(b, i, cfg);
        any_changed = true;
      }
    }
  }
  parsed_cfg.FlushDirtyBlocks(cfg);
  return any_changed;
}

bool ExtractNarrowableSubwordZextLoad(const RtlExpr& pat, bool fp_needed, int* out_r,
                                      RtlMachineMode* out_mode) {
  if (!pat.IsSet() || !pat.SetDest().IsHardReg() || pat.SetDest().IsArgPointerReg() ||
      pat.SetDest().mode != RtlMachineMode::kSi || pat.SetDest().flags.volatil ||
      pat.SetDest().flags.integrated) {
    return false;
  }
  const RtlExpr& src = pat.SetSrc();
  if (src.op != RtlOp::kZeroExtend || src.mode != RtlMachineMode::kSi || src.children.size() != 1 ||
      !src.children[0].IsMem() || src.children[0].flags.volatil) {
    return false;
  }
  const RtlMachineMode mem_mode = src.children[0].mode;
  if ((mem_mode != RtlMachineMode::kQi && mem_mode != RtlMachineMode::kHi) ||
      !IsAllocatableSubregGpr(pat.SetDest().RegNo(), fp_needed)) {
    return false;
  }
  *out_r = pat.SetDest().RegNo();
  *out_mode = mem_mode;
  return true;
}

struct Stage0OwnThreadTarget {
  size_t thread_b = 0;
  size_t opposite_b = 0;
  bool check_opposite = false;
  bool can_annul_false = false;
};

std::vector<size_t> CountStage0CfgPreds(const RtlControlFlowGraph& cfg) {
  std::vector<size_t> pred_count(cfg.rpo_blocks.size(), 0);
  for (const RtlBasicBlock& blk : cfg.rpo_blocks) {
    for (size_t s : blk.successors) {
      if (s < pred_count.size()) ++pred_count[s];
    }
    for (size_t t : blk.addr_vec_targets) {
      if (t < pred_count.size()) ++pred_count[t];
    }
  }
  return pred_count;
}

bool Stage0BlockEndsWithReorgBarrier(const RtlControlFlowGraph& cfg,
                                     const Stage0ParsedCfg& parsed_cfg, size_t b) {
  if (b >= cfg.rpo_blocks.size()) return false;
  if (!cfg.rpo_blocks[b].addr_vec_targets.empty()) return true;
  if (parsed_cfg.parsed[b].empty() || !parsed_cfg.ok[b].back()) return false;
  const RtlExpr& last = parsed_cfg.parsed[b].back().pattern;
  if (IsTerminalReturnOrIndirectJump(last)) return true;
  const RtlExpr* core = UnwrapActiveControlPattern(last);
  return core->IsSet() && core->SetDest().op == RtlOp::kPc &&
         core->SetSrc().op != RtlOp::kIfThenElse;
}

// Mirrors `reorg.c:2152-2187, 3671-3730` (`own_thread_p` +
// `fill_eager_delay_slots`): for an unfilled conditional branch or
// unconditional jump at the end of block `b`, collects its `own_fallthrough`
// and/or `own_target` successor threads.
std::vector<Stage0OwnThreadTarget> CollectStage0OwnThreadTargets(
    const RtlControlFlowGraph& cfg, const Stage0ParsedCfg& parsed_cfg,
    const std::vector<size_t>& pred_count, size_t b, bool mips2_plus_annul, bool* out_is_cond) {
  std::vector<Stage0OwnThreadTarget> out;
  const size_t n_blocks = cfg.rpo_blocks.size();
  const RtlBasicBlock& blk = cfg.rpo_blocks[b];
  if (parsed_cfg.parsed[b].empty() || !parsed_cfg.ok[b].back()) return out;
  const RtlExpr& b_last = parsed_cfg.parsed[b].back().pattern;
  if (b_last.op == RtlOp::kSequence || !b_last.IsSet() || b_last.SetDest().op != RtlOp::kPc) {
    return out;
  }
  const bool is_cond = (b_last.SetSrc().op == RtlOp::kIfThenElse && blk.successors.size() == 2);
  const bool is_uncond = (b_last.SetSrc().op == RtlOp::kLabelRef && blk.successors.size() == 1);
  if (!is_cond && !is_uncond) return out;
  if (out_is_cond != nullptr) *out_is_cond = is_cond;
  auto is_own_target = [&](size_t t, size_t forbidden) {
    return t > 0 && t < n_blocks && t != b && t != forbidden && cfg.rpo_blocks[t].has_label &&
           pred_count[t] == 1 && Stage0BlockEndsWithReorgBarrier(cfg, parsed_cfg, t - 1);
  };
  if (is_cond) {
    const size_t ft_b = b + 1;
    if (ft_b < n_blocks && (blk.successors[0] == ft_b || blk.successors[1] == ft_b)) {
      const size_t target_b = (blk.successors[0] == ft_b) ? blk.successors[1] : blk.successors[0];
      if (!cfg.rpo_blocks[ft_b].has_label && pred_count[ft_b] == 1 && target_b < n_blocks) {
        out.push_back({ft_b, target_b, /*check_opposite=*/true, /*can_annul_false=*/false});
      }
      if (is_own_target(target_b, ft_b)) {
        out.push_back({target_b, ft_b, /*check_opposite=*/true, mips2_plus_annul});
      }
    }
  } else if (is_own_target(blk.successors[0], n_blocks)) {
    out.push_back({blk.successors[0], 0, /*check_opposite=*/false, /*can_annul_false=*/false});
  }
  return out;
}

// Mirrors `config/mips/mips.md:3364, 3416` (`movhi_internal2`,
// `movqi_internal2`) + `config/mips/mips.c:1024-1029` (`mips_move_1word(...,
// TRUE)`): unsigned sub-word loads (`lbu`/`lhu`) emitted for `QI`/`HI` moves
// are assembly-identical to `zero_extendqisi2`/`zero_extendhisi2`. Narrow any
// `(set (reg:SI r) (zero_extend:SI (mem:QI/HI addr)))` whose entire reachable
// lifetime across the CFG is read exclusively in that exact narrow mode.
bool NarrowExclusiveSubwordZeroExtendLoadsInBlocks(RtlControlFlowGraph* cfg,
                                                   const CompilationProfile& profile) {
  const bool fp_needed = cfg->sideband.frame_pointer_needed;
  Stage0ParsedCfg parsed_cfg = Stage0ParsedCfg::Parse(*cfg);
  auto& all_parsed = parsed_cfg.parsed;
  const auto& all_ok = parsed_cfg.ok;
  bool any_changed = false;
  for (size_t b = 0; b < all_parsed.size(); ++b) {
    const size_t n = all_parsed[b].size();
    for (size_t i = 0; i < n; ++i) {
      if (!all_ok[b][i]) continue;
      int r = -1;
      RtlMachineMode mem_mode = RtlMachineMode::kNone;
      RtlExpr* target_pat = &all_parsed[b][i].pattern;
      bool start_succs = false;
      bool annulled = false;
      if (!ExtractNarrowableSubwordZextLoad(*target_pat, fp_needed, &r, &mem_mode)) {
        if (i + 1 != n || target_pat->op != RtlOp::kSequence || target_pat->children.size() != 2 ||
            target_pat->children[0].op != RtlOp::kJumpInsn ||
            target_pat->children[1].op != RtlOp::kInsn ||
            target_pat->children[1].children.empty()) {
          continue;
        }
        RtlExpr& seq = *target_pat;
        target_pat = &seq.children[1].children[0];
        if (!ExtractNarrowableSubwordZextLoad(*target_pat, fp_needed, &r, &mem_mode) ||
            (seq.children[1].flags.in_struct && seq.children[0].ContainsReg(r))) {
          continue;
        }
        start_succs = true;
        annulled = seq.children[0].flags.unchanging;
      }
      if (FindExclusiveSubwordReadMode(*cfg, parsed_cfg, r, b, start_succs ? n : i + 1, start_succs,
                                       annulled) == mem_mode) {
        RtlExpr mem_expr = target_pat->SetSrc().children[0];
        target_pat->MutableSetDest().mode = mem_mode;
        target_pat->MutableSetSrc() = std::move(mem_expr);
        parsed_cfg.CommitInsn(b, i, cfg);
        any_changed = true;
      }
    }
  }
  // Mirrors `reorg.c:2010, 2018-2038, 2050-2120, 3349-3361, 3675-3730`
  // (`redundant_insn` inside `fill_slots_from_thread`, `own_thread == 1`) +
  // `config/mips/mips.md:3364, 3416` (`movhi_internal2`/`movqi_internal2`):
  // under `RunsDbrSchedule(profile)`, if an unfilled conditional branch or
  // unconditional jump `b` owns a successor thread (`own_fallthrough` or
  // `own_target`) whose first active insn is a non-volatile, non-self-clobbering
  // `zero_extend:SI (mem:QI/HI)` identical to an unclobbered load earlier in
  // `b`, GCC's `redundant_insn` (`rtx_equal_p`) would have deleted the
  // successor's load unless it was originally emitted in narrow
  // `(set (reg:QI/HI r) (mem:QI/HI addr))` form.
  if (RunsDbrSchedule(profile)) {
    const std::vector<size_t> pred_count = CountStage0CfgPreds(*cfg);
    for (size_t b = 0; b < all_parsed.size(); ++b) {
      const auto own_targets = CollectStage0OwnThreadTargets(*cfg, parsed_cfg, pred_count, b,
                                                             /*mips2_plus_annul=*/false, nullptr);
      for (const Stage0OwnThreadTarget& own : own_targets) {
        const size_t thread_b = own.thread_b;
        size_t first_idx = all_parsed[thread_b].size();
        for (size_t fi = 0; fi < all_parsed[thread_b].size(); ++fi) {
          if (!all_ok[thread_b][fi]) {
            first_idx = all_parsed[thread_b].size();
            break;
          }
          const RtlOp op = all_parsed[thread_b][fi].pattern.op;
          if (op == RtlOp::kNote || op == RtlOp::kUse || op == RtlOp::kClobber) continue;
          first_idx = fi;
          break;
        }
        if (first_idx >= all_parsed[thread_b].size()) continue;
        int r = -1;
        RtlMachineMode mem_mode = RtlMachineMode::kNone;
        RtlExpr& thread_pat = all_parsed[thread_b][first_idx].pattern;
        // `reorg.c:2018-2038` (`resource_conflicts_p(&needed, &set)`):
        // self-clobbering loads like `lbu $8, 0($8)` are never redundant.
        if (!ExtractNarrowableSubwordZextLoad(thread_pat, fp_needed, &r, &mem_mode) ||
            thread_pat.SetSrc().ContainsReg(r)) {
          continue;
        }
        bool has_identical_prior = false;
        for (size_t rev = all_parsed[b].size() - 1; rev > 0; --rev) {
          const size_t bi = rev - 1;
          if (!all_ok[b][bi]) break;
          const RtlExpr& p = all_parsed[b][bi].pattern;
          if (p.op == RtlOp::kNote || p.op == RtlOp::kUse || p.op == RtlOp::kClobber) continue;
          if (p == thread_pat) {
            has_identical_prior = true;
            break;
          }
          if (IsReorgStopSearchPattern(p) || IsCallPattern(p) ||
              PatternsConflictForReorg(p, thread_pat)) {
            break;
          }
        }
        if (has_identical_prior) {
          RtlExpr mem_expr = thread_pat.SetSrc().children[0];
          thread_pat.MutableSetDest().mode = mem_mode;
          thread_pat.MutableSetSrc() = std::move(mem_expr);
          parsed_cfg.CommitInsn(thread_b, first_idx, cfg);
          any_changed = true;
        }
      }
    }
  }
  parsed_cfg.FlushDirtyBlocks(cfg);
  return any_changed;
}

// Mirrors `reload1.c:2309-2420` (`alter_reg`), `combine.c:5682-5900`
// (`force_to_mode`), and `config/mips/mips.md:3364-3426` (`movhi_internal2`/
// `movqi_internal2`): an inherent `QI`/`HI` spill slot stored at big-endian
// `sp + bk + (8 - sz)` and reloaded via `lbu`/`lhu` for a paradoxical
// `(subreg:SI (reg:QI/HI r) 0)` operand whose sole consumer chain demands only
struct SubwordSpillSlotClassification {
  absl::btree_map<int64_t, RtlMachineMode> stored_slots;
  absl::btree_set<int64_t> loaded_slots;
  absl::btree_set<int64_t> conflicted_slots;

  bool IsCleanSlot(int64_t off, RtlMachineMode mmode) const {
    const auto it = stored_slots.find(off);
    return it != stored_slots.end() && it->second == mmode && loaded_slots.contains(off) &&
           !conflicted_slots.contains(off);
  }
};

bool ExtractSpSubwordSpillMem(const RtlExpr& m, int sp_reg, int64_t* off_out,
                              RtlMachineMode* mode_out) {
  if (!m.IsMem() || m.flags.volatil || m.flags.in_struct || m.children.size() != 1 ||
      (m.mode != RtlMachineMode::kQi && m.mode != RtlMachineMode::kHi)) {
    return false;
  }
  const int64_t sz = (m.mode == RtlMachineMode::kQi) ? 1 : 2;
  const auto off = ExtractStackBaseOffset(m.children[0], sp_reg);
  if (!off.has_value() || *off < 0 || (*off % 8) != (8 - sz)) return false;
  *off_out = *off;
  *mode_out = m.mode;
  return true;
}

SubwordSpillSlotClassification ClassifySubwordSpillSlots(const Stage0ParsedCfg& parsed_cfg,
                                                         int sp_reg) {
  SubwordSpillSlotClassification out;
  const auto& all_parsed = parsed_cfg.parsed;
  const auto& all_ok = parsed_cfg.ok;
  for (size_t b = 0; b < all_parsed.size(); ++b) {
    for (size_t i = 0; i < all_parsed[b].size(); ++i) {
      int64_t off = 0;
      RtlMachineMode m = RtlMachineMode::kNone;
      if (!all_ok[b][i] || !all_parsed[b][i].pattern.IsSet() ||
          !ExtractSpSubwordSpillMem(all_parsed[b][i].pattern.SetDest(), sp_reg, &off, &m)) {
        continue;
      }
      const RtlExpr& s = all_parsed[b][i].pattern.SetSrc();
      const bool valid_src = (s.IsHardReg() && s.mode == m) ||
                             (s.IsSubreg() && s.int_val == 0 && s.children.size() == 1 &&
                              s.children[0].IsHardReg() && s.mode == m);
      if (valid_src) {
        out.stored_slots[off] = m;
      }
    }
  }
  if (out.stored_slots.empty()) return out;

  auto mem_byte_size = [](RtlMachineMode mode) -> int64_t {
    switch (mode) {
      case RtlMachineMode::kQi:
        return 1;
      case RtlMachineMode::kHi:
        return 2;
      case RtlMachineMode::kSi:
      case RtlMachineMode::kSf:
        return 4;
      default:
        return 8;
    }
  };
  for (size_t b = 0; b < all_parsed.size(); ++b) {
    for (size_t i = 0; i < all_parsed[b].size(); ++i) {
      if (!all_ok[b][i]) continue;
      const RtlExpr& pat = all_parsed[b][i].pattern;
      const RtlExpr* direct_store_dest =
          (pat.IsSet() && !pat.children.empty() && pat.SetDest().IsMem()) ? &pat.SetDest()
                                                                          : nullptr;
      pat.Visit([&](const RtlExpr& node) {
        if (!node.IsMem() || node.children.empty()) return;
        const auto acc_off = ExtractStackBaseOffset(node.children[0], sp_reg);
        if (!acc_off.has_value()) return;
        const int64_t acc_sz = mem_byte_size(node.mode);
        for (const auto& [slot_off, slot_mode] : out.stored_slots) {
          const int64_t slot_sz = (slot_mode == RtlMachineMode::kQi) ? 1 : 2;
          if (*acc_off < slot_off + slot_sz && slot_off < *acc_off + acc_sz) {
            const bool exact_slot_acc = (*acc_off == slot_off && node.mode == slot_mode &&
                                         !node.flags.volatil && !node.flags.in_struct);
            // Per `reload.c:916-972` and `reload1.c:2309-2420` (`BYTES_BIG_ENDIAN`),
            // reloading a paradoxical `(subreg:SI (mem:QI|HI [sp+slot_off]) 0)` reads
            // `(mem:SI [sp + slot_off - (4 - slot_sz)])`.
            const bool paradoxical_si_read =
                (&node != direct_store_dest && *acc_off == slot_off - (4 - slot_sz) &&
                 node.mode == RtlMachineMode::kSi && !node.flags.volatil && !node.flags.in_struct);
            if (exact_slot_acc) {
              if (&node != direct_store_dest) {
                out.loaded_slots.insert(slot_off);
              }
            } else if (paradoxical_si_read) {
              out.loaded_slots.insert(slot_off);
            } else {
              out.conflicted_slots.insert(slot_off);
            }
          }
        }
      });
    }
  }
  return out;
}

// Returns {reads, writes, bad}; `bad` flags calls/sequences/returns or
// non-`SI`/wider overlapping reads of `r`.
std::tuple<int, bool, bool> ScanSubwordHardRegAccess(const RtlExpr& pat, int r,
                                                     bool allow_narrow_reg_read) {
  if (IsCallPattern(pat) || pat.op == RtlOp::kSequence || pat.op == RtlOp::kReturn) {
    return {0, false, true};
  }
  int reads = 0;
  bool writes = false, bad = false;
  auto overlaps = [r](const RtlExpr& n) {
    const int nw = (n.mode == RtlMachineMode::kDi || n.mode == RtlMachineMode::kDf) ? 2 : 1;
    return n.IsHardReg() && !n.IsArgPointerReg() && n.RegNo() <= r && r < n.RegNo() + nw;
  };
  auto scan_rds = [&](const RtlExpr& sub) {
    sub.Visit([&](const RtlExpr& n) {
      if (!overlaps(n)) return;
      const bool ok_mode = n.mode == RtlMachineMode::kSi ||
                           (allow_narrow_reg_read &&
                            (n.mode == RtlMachineMode::kQi || n.mode == RtlMachineMode::kHi));
      if (n.RegNo() == r && ok_mode && !n.flags.integrated && !n.flags.volatil) {
        ++reads;
      } else {
        bad = true;
      }
    });
  };
  const size_t n_el = (pat.op == RtlOp::kParallel) ? pat.children.size() : 1;
  for (size_t e = 0; e < n_el; ++e) {
    const RtlExpr& el = (pat.op == RtlOp::kParallel) ? pat.children[e] : pat;
    if (el.IsSet()) {
      scan_rds(el.SetSrc());
      if (el.SetDest().IsHardReg()) {
        writes |= overlaps(el.SetDest());
      } else if (el.SetDest().IsSubreg() && !el.SetDest().children.empty() &&
                 el.SetDest().children[0].IsHardReg()) {
        writes |= overlaps(el.SetDest().children[0]);
      } else {
        scan_rds(el.SetDest());
      }
    } else if (el.op == RtlOp::kClobber && !el.children.empty() && el.children[0].IsHardReg()) {
      writes |= overlaps(el.children[0]);
    } else {
      scan_rds(el);
    }
  }
  return {reads, writes, bad};
}

bool CallTouchesSubwordHardReg(const RtlControlFlowGraph& cfg, size_t b_idx, size_t k,
                               const RtlPatternAndNotes& pn, const RtlExpr& call_pat, int cur_r,
                               bool gp64, bool fp64) {
  auto fusage_touches_reg = [&](const RtlExpr& fu, int regno) {
    bool touched = false;
    fu.Visit([&](const RtlExpr& e) {
      if (!touched && e.IsHardReg() && !e.IsArgPointerReg()) {
        const int er = e.RegNo();
        const int enr = std::max(1, MipsHardRegNregs(er, e.mode, gp64, fp64));
        if (regno >= er && regno < er + enr) touched = true;
      }
    });
    return touched;
  };
  MipsHardRegSet call_defs, call_uses;
  CollectHardRegDefsAndUses(call_pat, gp64, fp64, &call_defs, &call_uses);
  if (call_uses.Test(cur_r)) return true;
  if (std::any_of(pn.call_fusage.begin(), pn.call_fusage.end(),
                  [&](const RtlExpr& fu) { return fusage_touches_reg(fu, cur_r); })) {
    return true;
  }
  const bool has_fusage_on_cfg = b_idx < cfg.rpo_blocks.size() &&
                                 k < cfg.rpo_blocks[b_idx].rtl_insns.size() &&
                                 cfg.rpo_blocks[b_idx].rtl_insns[k].has_explicit_call_fusage;
  if (has_fusage_on_cfg) {
    const auto& fusage = cfg.rpo_blocks[b_idx].rtl_insns[k].call_fusage;
    if (std::any_of(fusage.begin(), fusage.end(),
                    [&](const RtlExpr& fu) { return fusage_touches_reg(fu, cur_r); })) {
      return true;
    }
  } else if (!pn.has_explicit_call_fusage && cur_r >= 4 && cur_r <= 7) {
    return true;
  }
  return false;
}

// Mirrors `reload.c:830-838`, `reload1.c:2944-2956` (`LOAD_EXTEND_OP`), and
// `combine.c:289, 5682-5900, 6920-6945` (`force_to_mode` / `nonzero_bits`):
// verifies that every in-block consumer of `cur_r` starting at `start_j` (up to
// overwrite, call-clobber, exit death, or live-out when `allow_live_out` is
// true) observes only the low `low_bits` (8 or 16) bits of `cur_r` (or, at
// `depth == 0` when `allow_direct_si_mem_store` is true for a proven
// zero-extended subword load/slot, stores `(subreg:SI (reg:QI|HI cur_r) 0)`
// directly to `SImode` memory).
bool AllInBlockSubwordUsesLowOnly(const RtlControlFlowGraph& cfg, size_t b_idx,
                                  const std::vector<RtlPatternAndNotes>& blk,
                                  const std::vector<bool>& ok_b, size_t start_j, int cur_r,
                                  int low_bits, int depth, bool fp_needed, bool gp64, bool fp64,
                                  bool epilogue_parse_failed, const MipsHardRegSet& epilogue_uses,
                                  bool allow_direct_si_mem_store, bool allow_live_out,
                                  std::vector<size_t>* direct_si_uses,
                                  std::vector<size_t>* direct_narrow_stores, bool* out_saw_read,
                                  bool* out_exits_live, bool* out_saw_strict_low_use = nullptr) {
  if (out_saw_read != nullptr) *out_saw_read = false;
  if (out_exits_live != nullptr) *out_exits_live = false;
  if (out_saw_strict_low_use != nullptr) *out_saw_strict_low_use = false;
  if (depth > 6) return false;
  const bool cs = (cur_r >= 2 && cur_r <= 15) || cur_r == 24 || cur_r == 25;
  const bool is_exit_blk =
      cfg.rpo_blocks[b_idx].successors.empty() && cfg.rpo_blocks[b_idx].addr_vec_targets.empty();
  const auto exit_dead_ok = [&](bool saw_rd) {
    return (saw_rd || allow_live_out) && is_exit_blk && cs &&
           IsAllocatableSubregGpr(cur_r, fp_needed) && cur_r != 2 && cur_r != 3 &&
           !epilogue_parse_failed && !epilogue_uses.Test(cur_r);
  };
  bool saw_read = false;
  bool saw_strict_low = false;
  auto finish = [&](bool res) {
    if (out_saw_read != nullptr) *out_saw_read = saw_read;
    if (out_saw_strict_low_use != nullptr) *out_saw_strict_low_use = saw_strict_low;
    return res;
  };
  for (size_t k = start_j; k < blk.size(); ++k) {
    if (!ok_b[k]) return false;
    const RtlExpr& pat = blk[k].pattern;
    if (pat.op == RtlOp::kNote || pat.op == RtlOp::kCodeLabel || pat.op == RtlOp::kBarrier) {
      continue;
    }
    const bool call_seq = pat.op == RtlOp::kSequence && pat.children.size() == 2 &&
                          pat.children[0].op == RtlOp::kCallInsn;
    if (IsCallPattern(pat) || call_seq) {
      if (call_seq && pat.children[1].op == RtlOp::kInsn && !pat.children[1].children.empty()) {
        const auto [sr, sw, sb] = ScanSubwordHardRegAccess(pat.children[1].children[0], cur_r,
                                                           /*allow_narrow_reg_read=*/false);
        if (sb || sr > 0) return false;
        if (sw) {
          return finish(saw_read || allow_live_out);
        }
      }
      if (CallTouchesSubwordHardReg(cfg, b_idx, k, blk[k], call_seq ? pat.children[0] : pat, cur_r,
                                    gp64, fp64)) {
        return false;
      }
      if (cs) {
        return finish(saw_read || allow_live_out);
      }
      if (!allow_live_out) return false;
      continue;
    }
    if (pat.op == RtlOp::kSequence) {
      if (!allow_live_out || pat.children.size() != 2 || pat.children[0].op != RtlOp::kJumpInsn ||
          pat.children[1].op != RtlOp::kInsn || pat.children[0].children.empty() ||
          pat.children[1].children.empty()) {
        return false;
      }
      if (pat.children[0].ContainsReg(cur_r)) return false;
      const auto [sr, sw, sb] = ScanSubwordHardRegAccess(pat.children[1].children[0], cur_r,
                                                         /*allow_narrow_reg_read=*/false);
      if (sb || sr > 0) return false;
      if (sw) {
        if (pat.children[0].flags.unchanging) return false;
        return finish(true);
      }
      continue;
    }
    if (pat.op == RtlOp::kReturn) {
      return finish(exit_dead_ok(saw_read));
    }
    const auto [rds, wr, bad] =
        ScanSubwordHardRegAccess(pat, cur_r, /*allow_narrow_reg_read=*/true);
    if (bad) return false;
    if (rds == 0) {
      if (wr) {
        return finish(saw_read || allow_live_out);
      }
      continue;
    }
    if (!pat.IsSet()) return false;
    saw_read = true;
    const RtlExpr& dst = pat.SetDest();
    const RtlExpr& src = pat.SetSrc();
    const bool narrow_store_src =
        (src.IsHardReg() && src.RegNo() == cur_r && src.mode == dst.mode) ||
        (src.IsSubreg() && src.int_val == 0 && src.children.size() == 1 &&
         src.children[0].IsHardReg() && src.children[0].RegNo() == cur_r && src.mode == dst.mode);
    if (dst.IsMem() && !dst.ContainsReg(cur_r) &&
        (dst.mode == RtlMachineMode::kQi || (low_bits == 16 && dst.mode == RtlMachineMode::kHi)) &&
        narrow_store_src) {
      saw_strict_low = true;
      if (direct_narrow_stores != nullptr && src.IsSubreg()) {
        direct_narrow_stores->push_back(k);
      }
      continue;
    }
    if (depth == 0 && allow_direct_si_mem_store && dst.IsMem() && dst.mode == RtlMachineMode::kSi &&
        !dst.ContainsReg(cur_r) && src.IsHardReg() && !src.IsArgPointerReg() &&
        src.RegNo() == cur_r && src.mode == RtlMachineMode::kSi) {
      if (direct_si_uses != nullptr) {
        direct_si_uses->push_back(k);
      }
      continue;
    }
    if (!dst.IsHardReg() || dst.mode != RtlMachineMode::kSi || dst.flags.integrated ||
        src.mode != RtlMachineMode::kSi || rds != 1) {
      return false;
    }
    const int d = dst.RegNo();
    const RtlMachineMode req_sub_mode = (low_bits == 8) ? RtlMachineMode::kQi : RtlMachineMode::kHi;
    const bool is_pre_folded_ext =
        (src.op == RtlOp::kZeroExtend || src.op == RtlOp::kSignExtend) &&
        src.children.size() == 1 && src.children[0].IsSubreg() && src.children[0].int_val == 0 &&
        src.children[0].mode == req_sub_mode && src.children[0].children.size() == 1 &&
        src.children[0].children[0].IsHardReg() && src.children[0].children[0].RegNo() == cur_r &&
        src.children[0].children[0].mode == RtlMachineMode::kSi;
    if (is_pre_folded_ext) {
      saw_strict_low = true;
      if (direct_narrow_stores != nullptr) {
        direct_narrow_stores->push_back(k);
      }
      if (d == cur_r) {
        return finish(true);
      }
      continue;
    }
    if (src.children.size() != 2) return false;
    if (direct_si_uses != nullptr) {
      direct_si_uses->push_back(k);
    }
    const bool is_shift_trunc =
        src.op == RtlOp::kAshift && src.children[0].IsHardReg() &&
        src.children[0].RegNo() == cur_r && src.children[0].mode == RtlMachineMode::kSi &&
        src.children[1].IsConstInt() && src.children[1].int_val >= 32 - low_bits;
    const int64_t low_mask = (int64_t{1} << low_bits) - 1;
    const bool is_and_mask =
        src.op == RtlOp::kAnd && src.children[0].IsHardReg() && src.children[0].RegNo() == cur_r &&
        src.children[0].mode == RtlMachineMode::kSi && src.children[1].IsConstInt() &&
        src.children[1].int_val >= 0 && src.children[1].int_val <= low_mask;
    if (is_shift_trunc || is_and_mask) {
      saw_strict_low = true;
      if (d == cur_r) {
        return finish(true);
      }
      continue;
    }
    const bool low_pres =
        (src.op == RtlOp::kPlus || src.op == RtlOp::kMinus || src.op == RtlOp::kXor ||
         src.op == RtlOp::kIor || src.op == RtlOp::kAnd || src.op == RtlOp::kMult) &&
        ((src.children[0].IsHardReg() && src.children[0].RegNo() == cur_r &&
          src.children[0].mode == RtlMachineMode::kSi) ||
         (src.children[1].IsHardReg() && src.children[1].RegNo() == cur_r &&
          src.children[1].mode == RtlMachineMode::kSi));
    if (!low_pres) return false;
    if (!AllInBlockSubwordUsesLowOnly(cfg, b_idx, blk, ok_b, k + 1, d, low_bits, depth + 1,
                                      fp_needed, gp64, fp64, epilogue_parse_failed, epilogue_uses,
                                      /*allow_direct_si_mem_store=*/false,
                                      /*allow_live_out=*/false, nullptr, nullptr, nullptr,
                                      nullptr)) {
      return false;
    }
    saw_strict_low = true;
    if (d == cur_r) {
      return finish(true);
    }
  }
  if (is_exit_blk) {
    return finish(exit_dead_ok(saw_read));
  }
  if (allow_live_out) {
    if (out_exits_live != nullptr) *out_exits_live = true;
    return finish(true);
  }
  return false;
}

void RewriteNarrowedSubwordInsnReads(RtlExpr* pat, int r, RtlMachineMode mmode) {
  const int64_t full_mask = (mmode == RtlMachineMode::kQi) ? 255 : 65535;
  if (pat->IsSet()) {
    RtlExpr& src = pat->MutableSetSrc();
    if (src.op == RtlOp::kAnd && src.mode == RtlMachineMode::kSi && src.children.size() == 2 &&
        src.children[0].IsHardReg() && !src.children[0].IsArgPointerReg() &&
        src.children[0].RegNo() == r && src.children[0].mode == RtlMachineMode::kSi &&
        !src.children[0].flags.integrated && src.children[1].IsConstInt() &&
        src.children[1].int_val == full_mask) {
      RtlExpr narrow = src.children[0];
      narrow.mode = mmode;
      src = RtlExpr::MakeUnary(RtlOp::kZeroExtend, RtlMachineMode::kSi, std::move(narrow));
      return;
    }
    if ((src.op == RtlOp::kZeroExtend || src.op == RtlOp::kSignExtend) &&
        src.children.size() == 1 && src.children[0].IsSubreg() && src.children[0].int_val == 0 &&
        src.children[0].mode == mmode && src.children[0].children.size() == 1 &&
        src.children[0].children[0].IsHardReg() && src.children[0].children[0].RegNo() == r &&
        src.children[0].children[0].mode == RtlMachineMode::kSi) {
      RtlExpr narrow = src.children[0].children[0];
      narrow.mode = mmode;
      src.children[0] = std::move(narrow);
      return;
    }
  }
  pat->MutableSetSrc().Mutate([&](RtlExpr& n) {
    if (n.IsHardReg() && !n.IsArgPointerReg() && n.RegNo() == r && n.mode == RtlMachineMode::kSi &&
        !n.flags.integrated) {
      RtlExpr narrow = n;
      narrow.mode = mmode;
      n = RtlExpr::MakeSubreg(RtlMachineMode::kSi, std::move(narrow), 0);
    }
  });
}

// Restores subword `movqi_internal2`/`movhi_internal2` loads and paradoxical
// ALU output reloads feeding clean subword spill slots (`reload.c:916-972`,
// `reload1.c:5186-5258, 6237-6315`, `final.c:1928-1946`), including when
// `sched2` separates the `lbu`/`lhu` load from its `sb`/`sh` output-reload
// spill store or `choose_reload_regs` inherits `r` after the spill store.
bool NarrowSubwordSpillOutputReloadDefs(RtlControlFlowGraph* cfg, Stage0ParsedCfg* parsed_cfg,
                                        const SubwordSpillSlotClassification& slots,
                                        const absl::btree_set<int64_t>& all_reloads_narrowed_slots,
                                        int sp_reg, bool fp_needed, bool gp64, bool fp64,
                                        bool expensive_optimizations, bool epilogue_parse_failed,
                                        const MipsHardRegSet& epilogue_uses) {
  auto& all_parsed = parsed_cfg->parsed;
  const auto& all_ok = parsed_cfg->ok;
  bool any_changed = false;
  for (size_t b = 0; b < all_parsed.size(); ++b) {
    auto& blk = all_parsed[b];
    const auto& ok_b = all_ok[b];
    for (size_t i = 0; i + 1 < blk.size(); ++i) {
      if (!ok_b[i] || !blk[i].pattern.IsSet()) continue;
      const RtlExpr& def_pat = blk[i].pattern;
      if (!def_pat.SetDest().IsHardReg() || def_pat.SetDest().IsArgPointerReg() ||
          def_pat.SetDest().flags.integrated || def_pat.SetDest().mode != RtlMachineMode::kSi) {
        continue;
      }

      // Case 1: `(set (reg:SI r) (zero_extend:SI (mem:QI|HI addr)))` flowing
      // unclobbered (possibly across `sched2`-interleaved insns) to a clean
      // subword spill store `(set (mem:QI|HI [sp+off]) (reg:QI|HI r))`.
      int zext_r = -1;
      RtlMachineMode load_mmode = RtlMachineMode::kNone;
      if (expensive_optimizations &&
          ExtractNarrowableSubwordZextLoad(def_pat, fp_needed, &zext_r, &load_mmode)) {
        bool reaches_clean_spill_store = false;
        int64_t spill_off = 0;
        for (size_t k = i + 1; k < blk.size(); ++k) {
          if (!ok_b[k]) break;
          const RtlExpr& kpat = blk[k].pattern;
          int64_t koff = 0;
          RtlMachineMode kmode = RtlMachineMode::kNone;
          if (kpat.IsSet() && ExtractSpSubwordSpillMem(kpat.SetDest(), sp_reg, &koff, &kmode) &&
              kmode == load_mmode && slots.IsCleanSlot(koff, kmode) && kpat.SetSrc().IsHardReg() &&
              !kpat.SetSrc().IsArgPointerReg() && kpat.SetSrc().RegNo() == zext_r &&
              kpat.SetSrc().mode == load_mmode) {
            reaches_clean_spill_store = true;
            spill_off = koff;
            break;
          }
          const auto [rds, wr, bad] =
              ScanSubwordHardRegAccess(kpat, zext_r, /*allow_narrow_reg_read=*/true);
          if (bad || wr) break;
        }
        if (reaches_clean_spill_store && all_reloads_narrowed_slots.contains(spill_off)) {
          const int low_bits = (load_mmode == RtlMachineMode::kQi) ? 8 : 16;
          std::vector<size_t> direct_si_uses;
          std::vector<size_t> direct_narrow_stores;
          if (AllInBlockSubwordUsesLowOnly(*cfg, b, blk, ok_b, i + 1, zext_r, low_bits, 0,
                                           fp_needed, gp64, fp64, epilogue_parse_failed,
                                           epilogue_uses, /*allow_direct_si_mem_store=*/true,
                                           /*allow_live_out=*/false, &direct_si_uses,
                                           &direct_narrow_stores, nullptr, nullptr)) {
            RtlExpr mem_expr = blk[i].pattern.SetSrc().children[0];
            blk[i].pattern.MutableSetDest().mode = load_mmode;
            blk[i].pattern.MutableSetSrc() = std::move(mem_expr);
            parsed_cfg->CommitInsn(b, i, cfg);
            for (size_t u_idx : direct_si_uses) {
              RewriteNarrowedSubwordInsnReads(&blk[u_idx].pattern, zext_r, load_mmode);
              parsed_cfg->CommitInsn(b, u_idx, cfg);
            }
            for (size_t s_idx : direct_narrow_stores) {
              if (blk[s_idx].pattern.SetDest().IsMem()) {
                if (blk[s_idx].pattern.SetDest().mode == load_mmode) {
                  RtlExpr narrow_src = blk[s_idx].pattern.SetSrc().children[0];
                  narrow_src.mode = load_mmode;
                  blk[s_idx].pattern.MutableSetSrc() = std::move(narrow_src);
                } else {
                  blk[s_idx].pattern.MutableSetSrc().children[0].mode = load_mmode;
                }
              } else {
                RewriteNarrowedSubwordInsnReads(&blk[s_idx].pattern, zext_r, load_mmode);
              }
              parsed_cfg->CommitInsn(b, s_idx, cfg);
            }
            any_changed = true;
            continue;
          }
        }
      }

      // Case 2: Adjacent paradoxical ALU output reload `(set (subreg:SI (reg:M r) 0) <alu_op>)`
      // followed immediately by `(set (mem:M [sp+off]) (reg:M r))`.
      if (!ok_b[i + 1] || !blk[i + 1].pattern.IsSet()) continue;
      const RtlExpr& st_pat = blk[i + 1].pattern;
      const RtlExpr& def_src = def_pat.SetSrc();
      if (def_src.op == RtlOp::kReg || def_src.op == RtlOp::kMem ||
          def_src.op == RtlOp::kConstInt || def_src.op == RtlOp::kConstDouble ||
          IsCallPattern(def_src)) {
        continue;
      }
      const int r = def_pat.SetDest().RegNo();
      int64_t off = 0;
      RtlMachineMode mmode = RtlMachineMode::kNone;
      if (!ExtractSpSubwordSpillMem(st_pat.SetDest(), sp_reg, &off, &mmode) ||
          !slots.IsCleanSlot(off, mmode) || !st_pat.SetSrc().IsHardReg() ||
          st_pat.SetSrc().IsArgPointerReg() || st_pat.SetSrc().RegNo() != r ||
          st_pat.SetSrc().mode != mmode) {
        continue;
      }
      bool r_dies_at_store = std::any_of(
          blk[i + 1].reg_notes.begin(), blk[i + 1].reg_notes.end(), [r](const RtlRegNote& n) {
            return n.kind == RtlMachineMode::kRegDead && n.datum.IsHardReg() &&
                   !n.datum.IsArgPointerReg() && n.datum.RegNo() == r;
          });
      if (!r_dies_at_store) {
        for (size_t k = i + 2; k < blk.size(); ++k) {
          if (!ok_b[k]) break;
          const auto [reads, writes, bad] =
              ScanSubwordHardRegAccess(blk[k].pattern, r, /*allow_narrow_reg_read=*/true);
          if (reads > 0) break;
          if (writes) {
            r_dies_at_store = true;
            break;
          }
          if (IsCallPattern(blk[k].pattern)) {
            const bool is_call_clobbered_gpr = (r >= 2 && r <= 15) || r == 24 || r == 25;
            if (is_call_clobbered_gpr &&
                !CallTouchesSubwordHardReg(*cfg, b, k, blk[k], blk[k].pattern, r, gp64, fp64)) {
              r_dies_at_store = true;
            }
            break;
          }
          if (bad) break;
        }
      }
      std::vector<size_t> inherited_si_uses;
      std::vector<size_t> inherited_narrow_stores;
      if (!r_dies_at_store) {
        const int low_bits = (mmode == RtlMachineMode::kQi) ? 8 : 16;
        if (AllInBlockSubwordUsesLowOnly(*cfg, b, blk, ok_b, i + 2, r, low_bits, 0, fp_needed, gp64,
                                         fp64, epilogue_parse_failed, epilogue_uses,
                                         /*allow_direct_si_mem_store=*/false,
                                         /*allow_live_out=*/false, &inherited_si_uses,
                                         &inherited_narrow_stores, nullptr, nullptr) &&
            (!inherited_si_uses.empty() || !inherited_narrow_stores.empty())) {
          r_dies_at_store = true;
        }
      }
      if (!r_dies_at_store) continue;
      RtlExpr narrow_dst = blk[i].pattern.SetDest();
      narrow_dst.mode = mmode;
      blk[i].pattern.MutableSetDest() =
          RtlExpr::MakeSubreg(RtlMachineMode::kSi, std::move(narrow_dst), 0);
      parsed_cfg->CommitInsn(b, i, cfg);
      for (size_t u_idx : inherited_si_uses) {
        RewriteNarrowedSubwordInsnReads(&blk[u_idx].pattern, r, mmode);
        parsed_cfg->CommitInsn(b, u_idx, cfg);
      }
      for (size_t s_idx : inherited_narrow_stores) {
        if (blk[s_idx].pattern.SetDest().IsMem()) {
          if (blk[s_idx].pattern.SetDest().mode == mmode) {
            RtlExpr narrow_src = blk[s_idx].pattern.SetSrc().children[0];
            narrow_src.mode = mmode;
            blk[s_idx].pattern.MutableSetSrc() = std::move(narrow_src);
          } else {
            blk[s_idx].pattern.MutableSetSrc().children[0].mode = mmode;
          }
        } else {
          RewriteNarrowedSubwordInsnReads(&blk[s_idx].pattern, r, mmode);
        }
        parsed_cfg->CommitInsn(b, s_idx, cfg);
      }
      any_changed = true;
    }
  }
  return any_changed;
}

// Mirrors `reload1.c:2309-2420` (`alter_reg`), `combine.c:289, 5682-5900,
// 6920-6945` (`LOAD_EXTEND_OP` / `force_to_mode`), and
// `config/mips/mips.md:3364-3426` (`movhi_internal2` / `movqi_internal2`):
// narrows `QI`/`HI` spill-slot output-reload defs and input reloads back to
// `(set (reg:QI/HI r) (mem:QI/HI ...))` and wraps `SImode` reads in
// `(subreg:SI (reg:QI/HI r) 0)`.
bool NarrowSubwordSpillReloadZeroExtendLoads(RtlControlFlowGraph* cfg,
                                             const CompilationProfile& profile) {
  const ParsedCompilerFlags flags = ParseCompilationProfileFlags(profile);
  const MipsDelaySlotOptions dslot_opts =
      MakeMipsDelaySlotOptions(profile, MipsDelaySlotKind::kBranch);
  const bool gp64 = dslot_opts.gp64;
  const bool fp64 = dslot_opts.fp64;
  const bool fp_needed = cfg->sideband.frame_pointer_needed;
  MipsHardRegSet epilogue_uses;
  const bool epilogue_parse_failed = ParseEpilogueDelayUses(*cfg, gp64, fp64, &epilogue_uses);
  Stage0ParsedCfg parsed_cfg = Stage0ParsedCfg::Parse(*cfg);
  auto& all_parsed = parsed_cfg.parsed;
  const auto& all_ok = parsed_cfg.ok;

  const int sp_reg = fp_needed ? 30 : 29;
  const SubwordSpillSlotClassification slots = ClassifySubwordSpillSlots(parsed_cfg, sp_reg);
  if (slots.stored_slots.empty()) return false;

  bool any_changed = false;

  // Identify clean subword spill slots whose all defining stores come from
  // `LOAD_EXTEND_OP == ZERO_EXTEND` memory loads or non-negative subword
  // constants (`combine.c:289, 498-519, 1500-1517, 6920-6945`), permitting
  // direct `(set (mem:SI ...) (subreg:SI (reg:QI|HI r) 0))` input-reload
  // consumers under `flag_expensive_optimizations`.
  absl::btree_set<int64_t> zero_ext_clean_slots;
  if (flags.flag_expensive_optimizations) {
    for (const auto& [slot_off, slot_mode] : slots.stored_slots) {
      if (!slots.IsCleanSlot(slot_off, slot_mode)) continue;
      const int64_t full_mask = (slot_mode == RtlMachineMode::kQi) ? 255 : 65535;
      bool all_stores_zero_ext = true;
      bool saw_store = false;
      for (size_t sb = 0; sb < all_parsed.size() && all_stores_zero_ext; ++sb) {
        for (size_t si = 0; si < all_parsed[sb].size(); ++si) {
          int64_t woff = 0;
          RtlMachineMode wmode = RtlMachineMode::kNone;
          if (!all_ok[sb][si] || !all_parsed[sb][si].pattern.IsSet() ||
              !ExtractSpSubwordSpillMem(all_parsed[sb][si].pattern.SetDest(), sp_reg, &woff,
                                        &wmode) ||
              woff != slot_off) {
            continue;
          }
          saw_store = true;
          const RtlExpr& ssrc = all_parsed[sb][si].pattern.SetSrc();
          if (!ssrc.IsHardReg() || ssrc.IsArgPointerReg() || ssrc.mode != slot_mode) {
            all_stores_zero_ext = false;
            break;
          }
          const int sr = ssrc.RegNo();
          bool found_zero_ext_def = false;
          for (size_t rev = si; rev > 0; --rev) {
            const size_t k = rev - 1;
            if (!all_ok[sb][k]) break;
            const RtlExpr& kp = all_parsed[sb][k].pattern;
            const auto [rds, wr, bad] =
                ScanSubwordHardRegAccess(kp, sr, /*allow_narrow_reg_read=*/true);
            if (wr) {
              if (kp.IsSet() && kp.SetDest().IsHardReg() && kp.SetDest().RegNo() == sr) {
                const RtlExpr& dsrc = kp.SetSrc();
                int64_t cval = 0;
                const bool is_zext_mem =
                    (kp.SetDest().mode == slot_mode && dsrc.IsMem() && dsrc.mode == slot_mode) ||
                    (kp.SetDest().mode == RtlMachineMode::kSi && dsrc.op == RtlOp::kZeroExtend &&
                     dsrc.children.size() == 1 && dsrc.children[0].IsMem() &&
                     dsrc.children[0].mode == slot_mode);
                const bool is_nonneg_const =
                    ExtractNarrowableConstInt(dsrc, &cval) && cval >= 0 && cval <= full_mask;
                found_zero_ext_def = is_zext_mem || is_nonneg_const;
              }
              break;
            }
            if (bad) break;
          }
          if (!found_zero_ext_def) {
            all_stores_zero_ext = false;
            break;
          }
        }
      }
      if (saw_store && all_stores_zero_ext) {
        zero_ext_clean_slots.insert(slot_off);
      }
    }
  }

  auto find_sole_si_use = [&](const auto& blk, const auto& ok_b, size_t start_j,
                              int r) -> std::optional<size_t> {
    for (size_t k = start_j; k < blk.size(); ++k) {
      if (!ok_b[k]) return std::nullopt;
      const auto [rds, wr, bad] =
          ScanSubwordHardRegAccess(blk[k].pattern, r, /*allow_narrow_reg_read=*/false);
      if (bad || (rds == 0 && wr)) return std::nullopt;
      if (rds > 0) return (rds == 1) ? std::optional<size_t>(k) : std::nullopt;
    }
    return std::nullopt;
  };

  for (size_t b = 0; b < all_parsed.size(); ++b) {
    auto& blk = all_parsed[b];
    const auto& ok_b = all_ok[b];
    for (size_t i = 0; i + 1 < blk.size(); ++i) {
      int r = -1;
      int64_t off = 0;
      RtlMachineMode mmode = RtlMachineMode::kNone;
      if (!ok_b[i] || !ExtractNarrowableSubwordZextLoad(blk[i].pattern, fp_needed, &r, &mmode) ||
          !ExtractSpSubwordSpillMem(blk[i].pattern.SetSrc().children[0], sp_reg, &off, &mmode)) {
        continue;
      }
      const auto sit = slots.stored_slots.find(off);
      if (sit == slots.stored_slots.end() || sit->second != mmode) continue;
      const auto u = find_sole_si_use(blk, ok_b, i + 1, r);
      if (!u.has_value()) continue;
      const int low_bits = (mmode == RtlMachineMode::kQi) ? 8 : 16;
      const bool allow_si_store = zero_ext_clean_slots.contains(off);
      std::vector<size_t> direct_si_uses;
      std::vector<size_t> direct_narrow_stores;
      if (!AllInBlockSubwordUsesLowOnly(*cfg, b, blk, ok_b, *u, r, low_bits, 0, fp_needed, gp64,
                                        fp64, epilogue_parse_failed, epilogue_uses, allow_si_store,
                                        /*allow_live_out=*/false, &direct_si_uses,
                                        &direct_narrow_stores, nullptr, nullptr) ||
          (direct_si_uses.empty() && direct_narrow_stores.empty())) {
        continue;
      }
      RtlExpr mem_expr = blk[i].pattern.SetSrc().children[0];
      blk[i].pattern.MutableSetDest().mode = mmode;
      blk[i].pattern.MutableSetSrc() = std::move(mem_expr);
      parsed_cfg.CommitInsn(b, i, cfg);
      for (size_t u_idx : direct_si_uses) {
        RewriteNarrowedSubwordInsnReads(&blk[u_idx].pattern, r, mmode);
        if (blk[u_idx].pattern.IsSet() && blk[u_idx].pattern.SetDest().IsHardReg() &&
            blk[u_idx].pattern.SetDest().RegNo() == r &&
            blk[u_idx].pattern.SetDest().mode == RtlMachineMode::kSi && u_idx + 1 < blk.size() &&
            ok_b[u_idx + 1] && blk[u_idx + 1].pattern.IsSet()) {
          int64_t woff = 0;
          RtlMachineMode wmode = RtlMachineMode::kNone;
          const RtlExpr& wsrc = blk[u_idx + 1].pattern.SetSrc();
          if (ExtractSpSubwordSpillMem(blk[u_idx + 1].pattern.SetDest(), sp_reg, &woff, &wmode) &&
              woff == off && wmode == mmode && wsrc.IsHardReg() && wsrc.RegNo() == r &&
              wsrc.mode == mmode) {
            RtlExpr narrow_dst = blk[u_idx].pattern.SetDest();
            narrow_dst.mode = mmode;
            blk[u_idx].pattern.MutableSetDest() =
                RtlExpr::MakeSubreg(RtlMachineMode::kSi, std::move(narrow_dst), 0);
          }
        }
        parsed_cfg.CommitInsn(b, u_idx, cfg);
      }
      for (size_t s_idx : direct_narrow_stores) {
        if (blk[s_idx].pattern.SetDest().IsMem()) {
          if (blk[s_idx].pattern.SetDest().mode == mmode) {
            RtlExpr narrow_src = blk[s_idx].pattern.SetSrc().children[0];
            narrow_src.mode = mmode;
            blk[s_idx].pattern.MutableSetSrc() = std::move(narrow_src);
          } else {
            blk[s_idx].pattern.MutableSetSrc().children[0].mode = mmode;
          }
        } else {
          RewriteNarrowedSubwordInsnReads(&blk[s_idx].pattern, r, mmode);
        }
        parsed_cfg.CommitInsn(b, s_idx, cfg);
      }
      any_changed = true;
    }
  }

  // Only narrow output-reload loads feeding clean subword spill slots whose
  // input reloads across the CFG are all mode-consistent `QI`/`HI` reloads
  // without remaining `zero_extend:SI`/`sign_extend:SI` reads
  // (`reload1.c:2309-2420, 5641-6130`).
  absl::btree_set<int64_t> all_reloads_narrowed_slots;
  for (const auto& [slot_off, slot_mode] : slots.stored_slots) {
    if (slots.IsCleanSlot(slot_off, slot_mode)) {
      all_reloads_narrowed_slots.insert(slot_off);
    }
  }
  for (size_t sb = 0; sb < all_parsed.size() && !all_reloads_narrowed_slots.empty(); ++sb) {
    for (size_t si = 0; si < all_parsed[sb].size(); ++si) {
      if (!all_ok[sb][si]) continue;
      all_parsed[sb][si].pattern.Visit([&](const RtlExpr& n) {
        if ((n.op == RtlOp::kZeroExtend || n.op == RtlOp::kSignExtend) && n.children.size() == 1) {
          int64_t roff = 0;
          RtlMachineMode rmode = RtlMachineMode::kNone;
          if (ExtractSpSubwordSpillMem(n.children[0], sp_reg, &roff, &rmode)) {
            all_reloads_narrowed_slots.erase(roff);
          }
        }
      });
    }
  }
  if (NarrowSubwordSpillOutputReloadDefs(
          cfg, &parsed_cfg, slots, all_reloads_narrowed_slots, sp_reg, fp_needed, gp64, fp64,
          flags.flag_expensive_optimizations, epilogue_parse_failed, epilogue_uses)) {
    any_changed = true;
  }

  parsed_cfg.FlushDirtyBlocks(cfg);
  return any_changed;
}

// Mirrors `c-typeck.c:1740-1745` (`PROMOTE_PROTOTYPES`), `expr.c:1103,
// 1354-1382, 5134-5157` (`convert_move` / `convert_to_mode`), `calls.c:1141,
// 1618-1644, 1850-1907, 2005-2025, 3076-3088`, and
// `config/mips/mips.md:2190-2248` (`zero_extendhisi2` / `zero_extendqisi2`):
// when an `SImode` binary ALU definition `blk[i]` `(set (reg:SI r) (OP:SI lhs
// rhs))` takes a paradoxical `(subreg:SI (reg:M ...) 0)` (`M in {QI, HI}`)
// operand and its sole consumer in the block is `blk[*mask_idx]`
// `(set (reg:SI d) (and:SI (reg:SI r) full_mask))` (`255` or `65535`) with `r`
// dead thereafter and `d` feeding only a promoted outgoing stack-argument
// store or `$a0..$a3` register call argument, `blk[i]` stays
// `(set (reg:SI r) (OP:SI lhs rhs))` and `blk[*mask_idx]` restores
// `(set (reg:SI d) (zero_extend:SI (subreg:M (reg:SI r) 0)))`.
bool NarrowParadoxicalSubwordAluZeroExtendPairs(RtlControlFlowGraph* cfg,
                                                const CompilationProfile& profile) {
  const size_t nb = cfg->rpo_blocks.size();
  if (nb == 0 || profile.optimize_level <= 0) return false;
  bool gp64 = false;
  bool fp64 = false;
  DetectMipsRegisterWidthFlags(*cfg, &profile, &gp64, &fp64);
  if (gp64) return false;
  const bool fp_needed = cfg->sideband.frame_pointer_needed;
  MipsHardRegSet epilogue_uses;
  const bool epilogue_parse_failed = ParseEpilogueDelayUses(*cfg, gp64, fp64, &epilogue_uses);
  Stage0ParsedCfg parsed_cfg = Stage0ParsedCfg::Parse(*cfg);
  if (!parsed_cfg.AllParsed()) return false;
  auto& all_parsed = parsed_cfg.parsed;
  const auto& all_ok = parsed_cfg.ok;
  const auto& live_at_start = cfg->sideband.basic_block_live_at_start;
  int64_t eff_outgoing_args_size = cfg->sideband.outgoing_args_size;
  if (eff_outgoing_args_size == 0) {
    for (const auto& blk_c : all_parsed) {
      for (const RtlPatternAndNotes& pn : blk_c) {
        pn.pattern.Visit([&eff_outgoing_args_size](const RtlExpr& n) {
          if (n.op == RtlOp::kCall && n.children.size() >= 2 && n.children[1].IsConstInt()) {
            eff_outgoing_args_size = std::max(eff_outgoing_args_size, n.children[1].int_val);
          }
        });
      }
    }
  }

  auto extract_paradoxical_subword_mode = [](const RtlExpr& opnd) -> RtlMachineMode {
    if (opnd.IsSubreg() && opnd.mode == RtlMachineMode::kSi && opnd.int_val == 0 &&
        opnd.children.size() == 1 && opnd.children[0].IsHardReg() &&
        !opnd.children[0].IsArgPointerReg() &&
        (opnd.children[0].mode == RtlMachineMode::kQi ||
         opnd.children[0].mode == RtlMachineMode::kHi)) {
      return opnd.children[0].mode;
    }
    return RtlMachineMode::kNone;
  };

  bool any_changed = false;
  for (size_t b = 0; b < nb; ++b) {
    auto& blk = all_parsed[b];
    const auto& ok_b = all_ok[b];
    for (size_t i = 0; i + 1 < blk.size(); ++i) {
      if (!ok_b[i] || !blk[i].pattern.IsSet()) continue;
      const RtlExpr& dst = blk[i].pattern.SetDest();
      const RtlExpr& src = blk[i].pattern.SetSrc();
      if (!dst.IsHardReg() || dst.IsArgPointerReg() || dst.flags.integrated || dst.flags.volatil ||
          dst.mode != RtlMachineMode::kSi || src.mode != RtlMachineMode::kSi ||
          src.children.size() != 2 ||
          (src.op != RtlOp::kPlus && src.op != RtlOp::kMinus && src.op != RtlOp::kXor &&
           src.op != RtlOp::kIor && src.op != RtlOp::kAnd && src.op != RtlOp::kMult)) {
        continue;
      }
      const int r = dst.RegNo();
      if (!IsAllocatableSubregGpr(r, fp_needed)) continue;
      const RtlMachineMode m0 = extract_paradoxical_subword_mode(src.children[0]);
      const RtlMachineMode m1 = extract_paradoxical_subword_mode(src.children[1]);
      if ((m0 == RtlMachineMode::kNone && m1 == RtlMachineMode::kNone) ||
          (m0 != RtlMachineMode::kNone && m1 != RtlMachineMode::kNone && m0 != m1)) {
        continue;
      }
      const RtlMachineMode mmode = (m0 != RtlMachineMode::kNone) ? m0 : m1;
      const int64_t full_mask = (mmode == RtlMachineMode::kQi) ? 255 : 65535;

      std::optional<size_t> mask_idx;
      for (size_t k = i + 1; k < blk.size(); ++k) {
        if (!ok_b[k]) break;
        const RtlExpr& kp = blk[k].pattern;
        if (kp.op == RtlOp::kNote || kp.op == RtlOp::kCodeLabel) continue;
        const auto [rds, wr, bad] = ScanSubwordHardRegAccess(kp, r, /*allow_narrow_reg_read=*/true);
        if (bad) break;
        if (rds == 0) {
          if (wr) break;
          continue;
        }
        if (rds == 1 && kp.IsSet() && kp.SetDest().IsHardReg() && !kp.SetDest().IsArgPointerReg() &&
            !kp.SetDest().flags.integrated && !kp.SetDest().flags.volatil &&
            kp.SetDest().mode == RtlMachineMode::kSi && kp.SetSrc().op == RtlOp::kAnd &&
            kp.SetSrc().mode == RtlMachineMode::kSi && kp.SetSrc().children.size() == 2 &&
            kp.SetSrc().children[0].IsHardReg() && kp.SetSrc().children[0].RegNo() == r &&
            kp.SetSrc().children[0].mode == RtlMachineMode::kSi &&
            kp.SetSrc().children[1].IsConstInt() && kp.SetSrc().children[1].int_val == full_mask &&
            IsAllocatableSubregGpr(kp.SetDest().RegNo(), fp_needed)) {
          mask_idx = k;
        }
        break;
      }
      if (!mask_idx.has_value()) continue;

      const int d = blk[*mask_idx].pattern.SetDest().RegNo();
      auto reg_dead_after_idx = [&](int reg, size_t start_idx) -> bool {
        const bool reg_caller_saved = (reg >= 2 && reg <= 15) || reg == 24 || reg == 25;
        bool killed_or_dead = false;
        bool read_after = false;
        for (size_t k = start_idx + 1; k < blk.size(); ++k) {
          if (!ok_b[k]) {
            read_after = true;
            break;
          }
          const RtlExpr& kp = blk[k].pattern;
          if (kp.op == RtlOp::kNote || kp.op == RtlOp::kCodeLabel || kp.op == RtlOp::kBarrier) {
            continue;
          }
          const bool call_seq = kp.op == RtlOp::kSequence && kp.children.size() == 2 &&
                                kp.children[0].op == RtlOp::kCallInsn;
          if (IsCallPattern(kp) || call_seq) {
            if (call_seq && kp.children[1].op == RtlOp::kInsn && !kp.children[1].children.empty()) {
              const auto [sr, sw, sb] =
                  ScanSubwordHardRegAccess(kp.children[1].children[0], reg, true);
              if (sb || sr > 0) {
                read_after = true;
                break;
              }
              if (sw) {
                killed_or_dead = true;
                break;
              }
            }
            if (CallTouchesSubwordHardReg(*cfg, b, k, blk[k], call_seq ? kp.children[0] : kp, reg,
                                          gp64, fp64)) {
              read_after = true;
            } else if (reg_caller_saved) {
              killed_or_dead = true;
            }
            if (read_after || killed_or_dead) break;
            continue;
          }
          if (kp.op == RtlOp::kSequence && kp.children.size() == 2 &&
              kp.children[0].op == RtlOp::kJumpInsn && kp.children[1].op == RtlOp::kInsn &&
              !kp.children[0].children.empty() && !kp.children[1].children.empty()) {
            if (kp.children[0].ContainsReg(reg)) {
              read_after = true;
              break;
            }
            const auto [sr, sw, sb] =
                ScanSubwordHardRegAccess(kp.children[1].children[0], reg, true);
            if (sb || sr > 0) {
              read_after = true;
              break;
            }
            if (sw && !kp.children[0].flags.unchanging) {
              killed_or_dead = true;
              break;
            }
            continue;
          }
          const auto [rds, wr, bad] = ScanSubwordHardRegAccess(kp, reg, true);
          if (rds > 0 || bad) {
            read_after = true;
            break;
          }
          if (wr) {
            killed_or_dead = true;
            break;
          }
        }
        if (!read_after && !killed_or_dead) {
          const bool is_exit_blk =
              cfg->rpo_blocks[b].successors.empty() && cfg->rpo_blocks[b].addr_vec_targets.empty();
          if (is_exit_blk) {
            killed_or_dead =
                reg != 2 && reg != 3 && !epilogue_parse_failed && !epilogue_uses.Test(reg);
          } else if (!live_at_start.empty()) {
            killed_or_dead = true;
            for (size_t succ : cfg->rpo_blocks[b].successors) {
              const auto lit = live_at_start.find(static_cast<int>(succ));
              if (lit == live_at_start.end() || lit->second.contains(reg)) {
                killed_or_dead = false;
                break;
              }
            }
          }
        }
        return !read_after && killed_or_dead;
      };

      const bool r_dead_after_mask = (d == r) || reg_dead_after_idx(r, *mask_idx);
      if (!r_dead_after_mask) continue;

      // Match `calls.c:1141, 1618-1644, 1850-1907, 2005-2025, 3076-3088`
      // (`PROMOTE_PROTOTYPES` / `FUNCTION_ARG`) promoted call-argument
      // evaluations `(u8|u16)(expr)` whose sole consumer is either an outgoing
      // stack-argument store `(set (mem:SI [sp + off]) (reg:SI d))`
      // (`0 <= off < eff_outgoing_args_size`) or a `CALL_INSN` reading
      // `$a0..$a3` (`4 <= d && d <= 7`): GCC evaluates those rvalues in `SImode`
      // and zero-extends `(subreg:M (reg:SI r) 0)` via
      // `zero_extendqisi2`/`zero_extendhisi2` (`config/mips/mips.md:2190-2248`,
      // `expr.c:1103, 1354-1382, 5134-5157`).
      bool sole_use_is_promoted_call_arg = false;
      for (size_t k = *mask_idx + 1; k < blk.size(); ++k) {
        if (!ok_b[k]) break;
        const RtlExpr& kp = blk[k].pattern;
        if (kp.op == RtlOp::kNote || kp.op == RtlOp::kCodeLabel) continue;
        const bool call_seq = kp.op == RtlOp::kSequence && kp.children.size() == 2 &&
                              kp.children[0].op == RtlOp::kCallInsn;
        if (IsCallPattern(kp) || call_seq) {
          bool slot_touches_d = false;
          if (call_seq && kp.children[1].op == RtlOp::kInsn && !kp.children[1].children.empty()) {
            const auto [sr, sw, sb] = ScanSubwordHardRegAccess(kp.children[1].children[0], d, true);
            slot_touches_d = (sr > 0 || sw || sb);
          }
          const RtlExpr& call_pat = call_seq ? kp.children[0] : kp;
          MipsHardRegSet direct_call_defs, direct_call_uses;
          CollectHardRegDefsAndUses(call_pat, gp64, fp64, &direct_call_defs, &direct_call_uses);
          if (!slot_touches_d && d >= 4 && d <= 7 && !direct_call_uses.Test(d) &&
              CallTouchesSubwordHardReg(*cfg, b, k, blk[k], call_pat, d, gp64, fp64)) {
            sole_use_is_promoted_call_arg = true;
          }
          break;
        }
        const auto [rds, wr, bad] = ScanSubwordHardRegAccess(kp, d, true);
        if (rds == 0 && !wr && !bad) continue;
        if (rds == 1 && !wr && !bad && kp.IsSet() && kp.SetDest().op == RtlOp::kMem &&
            kp.SetDest().mode == RtlMachineMode::kSi && kp.SetDest().children.size() == 1 &&
            kp.SetSrc().IsHardReg() && kp.SetSrc().RegNo() == d &&
            kp.SetSrc().mode == RtlMachineMode::kSi) {
          const auto sp_off =
              ExtractMipsStackSlotOffset(kp.SetDest().children[0], /*frame_pointer_needed=*/false,
                                         /*min_offset=*/0);
          if (sp_off.has_value() && *sp_off >= 0 && *sp_off < eff_outgoing_args_size &&
              reg_dead_after_idx(d, k)) {
            sole_use_is_promoted_call_arg = true;
          }
        }
        break;
      }
      if (!sole_use_is_promoted_call_arg) continue;
      RtlExpr sub_src = RtlExpr::MakeSubreg(mmode, blk[*mask_idx].pattern.SetSrc().children[0], 0);
      blk[*mask_idx].pattern.MutableSetSrc() =
          RtlExpr::MakeUnary(RtlOp::kZeroExtend, RtlMachineMode::kSi, std::move(sub_src));
      parsed_cfg.CommitInsn(b, *mask_idx, cfg);
      any_changed = true;
    }
  }
  parsed_cfg.FlushDirtyBlocks(cfg);
  return any_changed;
}

void ApplyGprModeWrite(const RtlExpr& dst, const RtlExpr* src, bool gp64, bool fp64,
                       GprModeReachState* state) {
  if (dst.op == RtlOp::kMem || dst.op == RtlOp::kPc || dst.op == RtlOp::kStrictLowPart ||
      dst.op == RtlOp::kZeroExtract || dst.op == RtlOp::kSignExtract) {
    return;
  }
  if (dst.IsSubreg() && !dst.children.empty() && dst.children[0].IsHardReg() &&
      !dst.children[0].IsArgPointerReg()) {
    const RtlExpr& inner = dst.children[0];
    const int base = inner.RegNo();
    const int word = static_cast<int>(dst.int_val);
    if (!gp64 && inner.mode == RtlMachineMode::kDi && dst.mode == RtlMachineMode::kSi &&
        (word == 0 || word == 1) && base >= 0 && base + 1 < 32) {
      (*state)[base + word] = (word == 0) ? kGprReachDiWord0 : kGprReachDiWord1;
    } else if (base >= 0 && base < 32 && inner.mode == RtlMachineMode::kSi && word == 0) {
      (*state)[base] = kGprReachSi;
    } else if (base >= 0 && base < 32 && word == 0 &&
               (inner.mode == RtlMachineMode::kQi || inner.mode == RtlMachineMode::kHi)) {
      (*state)[base] = (inner.mode == RtlMachineMode::kQi) ? kGprReachQi : kGprReachHi;
    } else if (base + word >= 0 && base + word < 32) {
      (*state)[base + word] = kGprReachOther;
    }
    return;
  }
  if (!dst.IsHardReg() || dst.IsArgPointerReg()) {
    return;
  }
  const int r = dst.RegNo();
  if (r < 0 || r >= 32) {
    return;
  }
  if (dst.mode == RtlMachineMode::kQi) {
    (*state)[r] = kGprReachQi;
  } else if (dst.mode == RtlMachineMode::kHi) {
    (*state)[r] = kGprReachHi;
  } else if (dst.mode == RtlMachineMode::kSi) {
    int64_t dummy_c = 0;
    if (src != nullptr && ExtractNarrowableConstInt(*src, &dummy_c)) {
      (*state)[r] = kGprReachSiConstInt;
    } else {
      (*state)[r] = kGprReachSi;
    }
  } else if (!gp64 && dst.mode == RtlMachineMode::kDi && r + 1 < 32) {
    (*state)[r] = kGprReachDiWord0;
    (*state)[r + 1] = kGprReachDiWord1;
  } else {
    const int span = std::max(1, MipsHardRegNregs(r, dst.mode, gp64, fp64));
    for (int w = r; w < std::min(32, r + span); ++w) {
      (*state)[w] = kGprReachOther;
    }
  }
}

void StepGprModeReachSinglePattern(const RtlExpr& pat, bool gp64, bool fp64,
                                   GprModeReachState* state) {
  if (pat.op == RtlOp::kNote || pat.op == RtlOp::kCodeLabel || pat.op == RtlOp::kBarrier ||
      pat.op == RtlOp::kUse || pat.op == RtlOp::kReturn || pat.op == RtlOp::kAddrVec ||
      pat.op == RtlOp::kAddrDiffVec) {
    return;
  }
  if (ExprHasCallOp(pat)) {
    for (int r : {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 31}) {
      (*state)[r] = kGprReachOther;
    }
    if (pat.IsSet()) {
      ApplyGprModeWrite(pat.SetDest(), &pat.SetSrc(), gp64, fp64, state);
    } else if (pat.IsParallel()) {
      for (const RtlExpr& elem : pat.children) {
        if (elem.IsSet()) {
          ApplyGprModeWrite(elem.SetDest(), &elem.SetSrc(), gp64, fp64, state);
        }
      }
    }
    return;
  }
  if (pat.op == RtlOp::kClobber && !pat.children.empty()) {
    const RtlExpr& target = pat.children[0];
    if (!gp64 && target.IsHardReg() && !target.IsArgPointerReg() &&
        target.mode == RtlMachineMode::kDi && target.RegNo() >= 0 && target.RegNo() + 1 < 32) {
      (*state)[target.RegNo()] = kGprReachDiWord0;
      (*state)[target.RegNo() + 1] = kGprReachDiWord1;
    } else if (target.IsHardReg() && !target.IsArgPointerReg() && target.RegNo() >= 0 &&
               target.RegNo() < 32) {
      const int span = std::max(1, MipsHardRegNregs(target.RegNo(), target.mode, gp64, fp64));
      for (int w = target.RegNo(); w < std::min(32, target.RegNo() + span); ++w) {
        (*state)[w] = kGprReachOther;
      }
    }
    return;
  }
  if (pat.IsSet()) {
    ApplyGprModeWrite(pat.SetDest(), &pat.SetSrc(), gp64, fp64, state);
    return;
  }
  if (pat.IsParallel()) {
    for (const RtlExpr& elem : pat.children) {
      if (elem.op == RtlOp::kClobber && !elem.children.empty() && elem.children[0].IsHardReg() &&
          !elem.children[0].IsArgPointerReg()) {
        const int r = elem.children[0].RegNo();
        if (r >= 0 && r < 32) {
          const int span = std::max(1, MipsHardRegNregs(r, elem.children[0].mode, gp64, fp64));
          for (int w = r; w < std::min(32, r + span); ++w) {
            (*state)[w] = kGprReachOther;
          }
        }
      }
    }
    for (const RtlExpr& elem : pat.children) {
      if (elem.IsSet()) {
        ApplyGprModeWrite(elem.SetDest(), &elem.SetSrc(), gp64, fp64, state);
      }
    }
  }
}

void CollectEntryArgSiReadsInExpr(const RtlExpr& expr, const GprModeReachState& state,
                                  std::array<bool, 32>* entry_arg_read_as_si) {
  if (expr.op == RtlOp::kNote || expr.op == RtlOp::kCodeLabel || expr.op == RtlOp::kBarrier ||
      expr.op == RtlOp::kUse || expr.op == RtlOp::kClobber || expr.op == RtlOp::kReturn) {
    return;
  }
  if (expr.IsSet()) {
    if (expr.SetDest().IsMem()) {
      CollectEntryArgSiReadsInExpr(expr.SetDest(), state, entry_arg_read_as_si);
    }
    CollectEntryArgSiReadsInExpr(expr.SetSrc(), state, entry_arg_read_as_si);
    return;
  }
  if (expr.IsSubreg()) {
    return;
  }
  if (expr.IsHardReg() && !expr.IsArgPointerReg() && expr.mode == RtlMachineMode::kSi) {
    const int r = expr.RegNo();
    if (r >= 4 && r <= 7 && (state[r] & kGprReachEntry) != 0) {
      (*entry_arg_read_as_si)[r] = true;
    }
    return;
  }
  for (const RtlExpr& ch : expr.children) {
    CollectEntryArgSiReadsInExpr(ch, state, entry_arg_read_as_si);
  }
}

void RewriteAlterSubregReadsInExpr(RtlExpr* expr, bool in_mem, bool allow_di_subreg, bool gp64,
                                   bool frame_pointer_needed, const GprModeReachState& state,
                                   const std::array<bool, 32>& entry_arg_read_as_si, bool* changed,
                                   bool di_compare_only = false) {
  if (expr->op == RtlOp::kNote || expr->op == RtlOp::kCodeLabel || expr->op == RtlOp::kBarrier ||
      expr->op == RtlOp::kUse || expr->op == RtlOp::kClobber || expr->op == RtlOp::kReturn ||
      expr->op == RtlOp::kAsmOperands || expr->op == RtlOp::kAsmInput ||
      expr->op == RtlOp::kUnspecVolatile || expr->IsSubreg()) {
    return;
  }
  if (expr->IsSet()) {
    if (!di_compare_only) {
      if (expr->SetDest().IsMem()) {
        RewriteAlterSubregReadsInExpr(&expr->MutableSetDest(), /*in_mem=*/true,
                                      /*allow_di_subreg=*/false, gp64, frame_pointer_needed, state,
                                      entry_arg_read_as_si, changed, di_compare_only);
      } else if (expr->SetDest().op == RtlOp::kStrictLowPart ||
                 expr->SetDest().op == RtlOp::kZeroExtract ||
                 expr->SetDest().op == RtlOp::kSignExtract) {
        for (size_t i = 1; i < expr->SetDest().children.size(); ++i) {
          RewriteAlterSubregReadsInExpr(&expr->MutableSetDest().children[i], /*in_mem=*/false,
                                        allow_di_subreg, gp64, frame_pointer_needed, state,
                                        entry_arg_read_as_si, changed, di_compare_only);
        }
      }
    }
    // GCC 2.7.2 `mips.md` has no `cmpdi` instruction, so `DImode` conditional
    // branches always test `(subreg:SI (reg:DI base) 0/1)` (collapsed by
    // `final.c:1933, 2095-2107` `alter_subreg`), both directly in `if_then_else`
    // and in `slt`/`sltu` comparison instructions feeding a branch. Restricting
    // `DImode` word `SUBREG` restoration to `if_then_else` and caller-verified
    // `DImode` comparison `setcc` instructions avoids wrapping unfolded
    // multi-insn `DImode` ALU/shift/copy templates before Stage 1 delay-slot
    // unfilling folds them.
    const bool is_di_cmp_set =
        expr->SetDest().IsHardReg() && expr->SetDest().mode == RtlMachineMode::kSi &&
        (expr->SetSrc().op == RtlOp::kLt || expr->SetSrc().op == RtlOp::kLtu ||
         expr->SetSrc().op == RtlOp::kLe || expr->SetSrc().op == RtlOp::kLeu ||
         expr->SetSrc().op == RtlOp::kGt || expr->SetSrc().op == RtlOp::kGtu ||
         expr->SetSrc().op == RtlOp::kGe || expr->SetSrc().op == RtlOp::kGeu) &&
        expr->SetSrc().children.size() == 2 && expr->SetSrc().children[0].IsHardReg() &&
        expr->SetSrc().children[1].IsHardReg() && expr->SetSrc().children[0].RegNo() >= 0 &&
        expr->SetSrc().children[0].RegNo() < 32 && expr->SetSrc().children[1].RegNo() >= 0 &&
        expr->SetSrc().children[1].RegNo() < 32 &&
        ((state[expr->SetSrc().children[0].RegNo()] == kGprReachDiWord0 &&
          state[expr->SetSrc().children[1].RegNo()] == kGprReachDiWord0) ||
         (state[expr->SetSrc().children[0].RegNo()] == kGprReachDiWord1 &&
          state[expr->SetSrc().children[1].RegNo()] == kGprReachDiWord1));
    const bool is_di_subword_alu_set =
        !gp64 && expr->SetDest().IsHardReg() && expr->SetDest().mode == RtlMachineMode::kSi &&
        (expr->SetSrc().op == RtlOp::kPlus || expr->SetSrc().op == RtlOp::kMinus ||
         expr->SetSrc().op == RtlOp::kXor || expr->SetSrc().op == RtlOp::kIor ||
         expr->SetSrc().op == RtlOp::kAnd) &&
        expr->SetSrc().children.size() == 2 && expr->SetSrc().children[0].IsHardReg() &&
        expr->SetSrc().children[0].mode == RtlMachineMode::kSi &&
        expr->SetSrc().children[0].RegNo() >= 0 && expr->SetSrc().children[0].RegNo() < 32 &&
        state[expr->SetSrc().children[0].RegNo()] != kGprReachDiWord0 &&
        ((expr->SetSrc().children[1].IsHardReg() &&
          expr->SetSrc().children[1].mode == RtlMachineMode::kSi &&
          expr->SetSrc().children[1].RegNo() >= 0 && expr->SetSrc().children[1].RegNo() < 32 &&
          state[expr->SetSrc().children[1].RegNo()] != kGprReachDiWord0 &&
          ((expr->SetSrc().children[0].RegNo() >= 3 &&
            state[expr->SetSrc().children[0].RegNo()] == kGprReachDiWord1 &&
            state[expr->SetSrc().children[0].RegNo() - 1] == kGprReachDiWord0) ||
           (expr->SetSrc().children[1].RegNo() >= 3 &&
            state[expr->SetSrc().children[1].RegNo()] == kGprReachDiWord1 &&
            state[expr->SetSrc().children[1].RegNo() - 1] == kGprReachDiWord0))) ||
         (expr->SetSrc().children[1].IsConstInt() && expr->SetSrc().children[0].RegNo() >= 3 &&
          state[expr->SetSrc().children[0].RegNo()] == kGprReachDiWord1 &&
          state[expr->SetSrc().children[0].RegNo() - 1] == kGprReachDiWord0));
    const bool is_di_subword_copy_set =
        !gp64 && expr->SetDest().IsHardReg() && expr->SetDest().mode == RtlMachineMode::kSi &&
        !expr->SetDest().IsArgPointerReg() && expr->SetSrc().IsHardReg() &&
        expr->SetSrc().mode == RtlMachineMode::kSi && !expr->SetSrc().IsArgPointerReg() &&
        expr->SetSrc().RegNo() >= 3 && expr->SetSrc().RegNo() < 32 &&
        state[expr->SetSrc().RegNo()] == kGprReachDiWord1 &&
        state[expr->SetSrc().RegNo() - 1] == kGprReachDiWord0;
    const bool src_allow_di =
        allow_di_subreg &&
        ((expr->SetDest().op == RtlOp::kPc && expr->SetSrc().op == RtlOp::kIfThenElse) ||
         is_di_cmp_set || (!di_compare_only && (is_di_subword_alu_set || is_di_subword_copy_set)));
    RewriteAlterSubregReadsInExpr(&expr->MutableSetSrc(), /*in_mem=*/false, src_allow_di, gp64,
                                  frame_pointer_needed, state, entry_arg_read_as_si, changed,
                                  di_compare_only);
    return;
  }
  if (expr->IsMem()) {
    for (RtlExpr& ch : expr->children) {
      RewriteAlterSubregReadsInExpr(&ch, /*in_mem=*/true, /*allow_di_subreg=*/false, gp64,
                                    frame_pointer_needed, state, entry_arg_read_as_si, changed,
                                    di_compare_only);
    }
    return;
  }
  if (!in_mem && expr->IsHardReg() && !expr->IsArgPointerReg() && !expr->flags.volatil &&
      !expr->flags.integrated) {
    const int r = expr->RegNo();
    if (IsAllocatableSubregGpr(r, frame_pointer_needed)) {
      const uint8_t reach = state[r];
      if (!di_compare_only &&
          (expr->mode == RtlMachineMode::kQi || expr->mode == RtlMachineMode::kHi)) {
        const bool from_si_def =
            ((reach & kGprReachSi) != 0) &&
            ((reach & static_cast<uint8_t>(~(kGprReachSi | kGprReachSiConstInt))) == 0);
        const bool from_si_entry_arg =
            (r >= 4 && r <= 7) && entry_arg_read_as_si[r] && reach != kGprReachNone &&
            ((reach &
              static_cast<uint8_t>(~(kGprReachSi | kGprReachSiConstInt | kGprReachEntry))) == 0);
        if (from_si_def || from_si_entry_arg) {
          const RtlMachineMode narrow_mode = expr->mode;
          RtlExpr inner = MakeGccHardReg(RtlMachineMode::kSi, r, expr->flags);
          *expr = RtlExpr::MakeSubreg(narrow_mode, std::move(inner), 0);
          *changed = true;
          return;
        }
      } else if (allow_di_subreg && !gp64 && expr->mode == RtlMachineMode::kSi) {
        if (reach == kGprReachDiWord0 && (r % 2 == 0) && r + 1 < 32) {
          RtlExpr inner = MakeGccHardReg(RtlMachineMode::kDi, r, expr->flags);
          *expr = RtlExpr::MakeSubreg(RtlMachineMode::kSi, std::move(inner), 0);
          *changed = true;
          return;
        }
        if (reach == kGprReachDiWord1 && (r % 2 == 1) && r >= 3) {
          RtlExpr inner = MakeGccHardReg(RtlMachineMode::kDi, r - 1, expr->flags);
          *expr = RtlExpr::MakeSubreg(RtlMachineMode::kSi, std::move(inner), 1);
          *changed = true;
          return;
        }
      }
    }
    return;
  }
  for (RtlExpr& ch : expr->children) {
    RewriteAlterSubregReadsInExpr(&ch, in_mem, allow_di_subreg, gp64, frame_pointer_needed, state,
                                  entry_arg_read_as_si, changed, di_compare_only);
  }
}

// Reverses GCC 2.7.2 `final.c:1928-1946, 2095-2107` (`final_scan_insn` ->
// `alter_subreg`), where GCC collapses `(subreg:M (reg:W base) word)` into a
// direct narrow hard register `(reg:M (base + word))` immediately before
// assembly output. Using forward reaching-definition modes over the `.12.dbr`
// CFG, restores narrowing `(subreg:QI/HI (reg:SI r) 0)` and
// `(subreg:SI (reg:DI base) 0/1)` read operands so downstream `InvertAlterReg`
// (`reload1.c:2309-2326`) sees uniform register-mode webs.
bool RestoreLiveDiPairSubregOperands(RtlControlFlowGraph* cfg, const CompilationProfile& profile,
                                     bool fp_needed, bool gp64, bool fp64,
                                     Stage0ParsedCfg* parsed_cfg);

bool RestoreAlterSubregNarrowingOperands(RtlControlFlowGraph* cfg,
                                         const CompilationProfile& profile,
                                         bool di_compare_only = false) {
  const size_t nb = cfg->rpo_blocks.size();
  if (nb == 0) {
    return false;
  }
  bool gp64 = false;
  bool fp64 = false;
  DetectMipsRegisterWidthFlags(*cfg, &profile, &gp64, &fp64);
  const bool fp_needed = cfg->sideband.frame_pointer_needed;

  Stage0ParsedCfg parsed_cfg = Stage0ParsedCfg::Parse(*cfg, /*build_preds=*/!gp64);
  auto& parsed = parsed_cfg.parsed;
  const auto& ok = parsed_cfg.ok;

  std::vector<GprModeReachState> in_state(nb);
  for (auto& st : in_state) {
    st.fill(kGprReachNone);
  }
  for (int r = 4; r <= 7; ++r) {
    in_state[0][r] = kGprReachEntry;
  }

  std::queue<size_t> worklist;
  std::vector<bool> in_queue(nb, false);
  worklist.push(0);
  in_queue[0] = true;

  auto propagate = [&](size_t succ, const GprModeReachState& out_st) {
    if (succ >= nb) {
      return;
    }
    bool diff = false;
    for (int r = 0; r < 32; ++r) {
      const uint8_t merged = static_cast<uint8_t>(in_state[succ][r] | out_st[r]);
      if (merged != in_state[succ][r]) {
        in_state[succ][r] = merged;
        diff = true;
      }
    }
    if (diff && !in_queue[succ]) {
      in_queue[succ] = true;
      worklist.push(succ);
    }
  };

  while (!worklist.empty()) {
    const size_t b = worklist.front();
    worklist.pop();
    in_queue[b] = false;

    GprModeReachState cur = in_state[b];
    const size_t n = parsed[b].size();
    bool propagated_annulled = false;
    for (size_t i = 0; i < n; ++i) {
      if (!ok[b][i]) {
        continue;
      }
      RtlExpr& pat = parsed[b][i].pattern;
      if (IsValidTwoSlotSequence(pat) && pat.children[0].op != RtlOp::kCallInsn && i + 1 == n &&
          pat.children[1].flags.in_struct && cfg->rpo_blocks[b].successors.size() == 2) {
        StepGprModeReachSinglePattern(pat.children[0].children[0], gp64, fp64, &cur);
        GprModeReachState taken_st = cur;
        StepGprModeReachSinglePattern(pat.children[1].children[0], gp64, fp64, &taken_st);
        const size_t s0 = cfg->rpo_blocks[b].successors[0];
        const size_t s1 = cfg->rpo_blocks[b].successors[1];
        const size_t ft_succ = (s0 == b + 1) ? s0 : ((s1 == b + 1) ? s1 : s1);
        const size_t taken_succ = (ft_succ == s0) ? s1 : s0;
        propagate(taken_succ, taken_st);
        propagate(ft_succ, cur);
        propagated_annulled = true;
      } else {
        ForEachExecOrderPattern(
            &pat, [&](RtlExpr* sub) { StepGprModeReachSinglePattern(*sub, gp64, fp64, &cur); });
      }
    }
    if (!propagated_annulled) {
      for (size_t succ : cfg->rpo_blocks[b].successors) {
        propagate(succ, cur);
      }
    }
  }

  std::array<bool, 32> entry_arg_read_as_si{};
  for (size_t b = 0; b < nb; ++b) {
    GprModeReachState cur = in_state[b];
    for (size_t i = 0; i < parsed[b].size(); ++i) {
      if (!ok[b][i]) {
        continue;
      }
      ForEachExecOrderPattern(&parsed[b][i].pattern, [&](RtlExpr* sub) {
        CollectEntryArgSiReadsInExpr(*sub, cur, &entry_arg_read_as_si);
        StepGprModeReachSinglePattern(*sub, gp64, fp64, &cur);
      });
    }
  }

  bool any_changed = false;
  for (size_t b = 0; b < nb; ++b) {
    GprModeReachState cur = in_state[b];
    for (size_t i = 0; i < parsed[b].size(); ++i) {
      if (!ok[b][i]) {
        continue;
      }
      bool insn_changed = false;
      RtlExpr& pat = parsed[b][i].pattern;
      if (IsValidTwoSlotSequence(pat)) {
        ForEachExecOrderPattern(&pat, [&](RtlExpr* sub) {
          const bool allow_di_seq =
              !(sub->IsSet() &&
                (sub->SetSrc().IsHardReg() || sub->SetSrc().op == RtlOp::kPlus ||
                 sub->SetSrc().op == RtlOp::kMinus || sub->SetSrc().op == RtlOp::kXor ||
                 sub->SetSrc().op == RtlOp::kIor || sub->SetSrc().op == RtlOp::kAnd));
          RewriteAlterSubregReadsInExpr(sub, /*in_mem=*/false, allow_di_seq, gp64, fp_needed, cur,
                                        entry_arg_read_as_si, &insn_changed);
          StepGprModeReachSinglePattern(*sub, gp64, fp64, &cur);
        });
      } else {
        bool allow_di = true;
        if (pat.IsSet() && pat.SetDest().IsHardReg() && pat.SetSrc().op == RtlOp::kLtu &&
            i + 1 < parsed[b].size() && ok[b][i + 1]) {
          const RtlExpr& next_p = parsed[b][i + 1].pattern;
          const RtlExpr* next_op = &next_p;
          if (IsValidTwoSlotSequence(next_p)) {
            next_op = &next_p.children[1].children[0];
          }
          if (next_op->IsSet() &&
              (next_op->SetSrc().op == RtlOp::kMinus || next_op->SetSrc().op == RtlOp::kPlus)) {
            allow_di = false;
          }
        }
        const bool is_di_word1_copy =
            allow_di && !gp64 && pat.IsSet() && pat.SetDest().IsHardReg() &&
            pat.SetDest().mode == RtlMachineMode::kSi && !pat.SetDest().IsArgPointerReg() &&
            pat.SetSrc().IsHardReg() && pat.SetSrc().mode == RtlMachineMode::kSi &&
            !pat.SetSrc().IsArgPointerReg() && pat.SetSrc().RegNo() >= 3 &&
            pat.SetSrc().RegNo() < 32 && cur[pat.SetSrc().RegNo()] == kGprReachDiWord1 &&
            cur[pat.SetSrc().RegNo() - 1] == kGprReachDiWord0;
        if (allow_di && !gp64 && pat.IsSet() && pat.SetDest().IsHardReg() &&
            pat.SetDest().mode == RtlMachineMode::kSi &&
            (is_di_word1_copy ||
             ((pat.SetSrc().op == RtlOp::kPlus || pat.SetSrc().op == RtlOp::kMinus ||
               pat.SetSrc().op == RtlOp::kXor || pat.SetSrc().op == RtlOp::kIor ||
               pat.SetSrc().op == RtlOp::kAnd) &&
              pat.SetSrc().children.size() == 2 && pat.SetSrc().children[0].IsHardReg() &&
              (pat.SetSrc().children[1].IsHardReg() || pat.SetSrc().children[1].IsConstInt())))) {
          // Verify no operand's `DImode` high word (`r - 1`) is read as a bare
          // non-`DImode` register before being killed/overwritten (or dead at
          // function exit), so unfolded multi-insn `DImode` ALU/copy templates are
          // never misclassified as standalone `(subreg:SI (reg:DI base) 1)` ops
          // (`final.c:1928-1946, 2095-2107`).
          const int dst_r = pat.SetDest().RegNo();
          const bool is_exit_block =
              cfg->rpo_blocks[b].successors.empty() && cfg->rpo_blocks[b].addr_vec_targets.empty();
          auto hi_word_safe_for_di_subreg = [&](int r_lo) -> bool {
            if (r_lo < 3 || r_lo >= 32 || cur[r_lo] != kGprReachDiWord1 ||
                cur[r_lo - 1] != kGprReachDiWord0) {
              return true;
            }
            const int hi_r = r_lo - 1;
            if (dst_r == hi_r) {
              return true;
            }
            const bool call_clob = (hi_r >= 2 && hi_r <= 15) || hi_r == 24 || hi_r == 25;
            auto uses_hi_as_non_di = [&](const RtlExpr& root) -> bool {
              bool found = false;
              auto walk = [&](const auto& self, const RtlExpr& nd, bool in_dst) -> void {
                if (found) return;
                if (nd.IsSet()) {
                  if (nd.SetDest().IsMem()) {
                    self(self, nd.SetDest(), false);
                  } else if (nd.SetDest().op == RtlOp::kStrictLowPart ||
                             nd.SetDest().op == RtlOp::kZeroExtract ||
                             nd.SetDest().op == RtlOp::kSignExtract) {
                    for (size_t ci = 1; ci < nd.SetDest().children.size(); ++ci) {
                      self(self, nd.SetDest().children[ci], false);
                    }
                  }
                  self(self, nd.SetSrc(), false);
                  return;
                }
                if (nd.op == RtlOp::kClobber) return;
                if (nd.IsHardReg() && !nd.IsArgPointerReg() && !in_dst) {
                  if (nd.mode == RtlMachineMode::kDi && nd.RegNo() == hi_r) {
                    return;
                  }
                  if (nd.RegNo() == hi_r) {
                    found = true;
                  }
                  return;
                }
                for (const RtlExpr& ch : nd.children) {
                  self(self, ch, false);
                }
              };
              walk(walk, root, false);
              return found;
            };
            for (size_t k = i + 1; k < parsed[b].size(); ++k) {
              if (!ok[b][k]) return false;
              MipsHardRegSet defs, uses;
              CollectHardRegDefsAndUses(parsed[b][k].pattern, gp64, fp64, &defs, &uses);
              if (uses.Test(hi_r) && (dst_r == r_lo || uses_hi_as_non_di(parsed[b][k].pattern))) {
                return false;
              }
              if (defs.Test(hi_r)) return true;
              if (ExprHasCallOp(parsed[b][k].pattern) && call_clob) return true;
            }
            return is_exit_block;
          };
          if (is_di_word1_copy) {
            // Also verify `dst_r` is not half of a split `movdi` feeding a
            // wide `DI`/`DF` read (or outgoing `DI` call argument) before
            // `dst_r` is locally overwritten/killed.
            const int dst_pair = dst_r & ~1;
            bool dst_safe = hi_word_safe_for_di_subreg(pat.SetSrc().RegNo());
            if (dst_safe) {
              bool killed_without_wide_use = false;
              for (size_t k = i + 1; k < parsed[b].size(); ++k) {
                if (!ok[b][k]) {
                  dst_safe = false;
                  break;
                }
                bool reads_dst_pair_wide = false;
                parsed[b][k].pattern.Visit([&](const RtlExpr& nd) {
                  if (!reads_dst_pair_wide && nd.IsHardReg() && !nd.IsArgPointerReg() &&
                      (nd.mode == RtlMachineMode::kDi || nd.mode == RtlMachineMode::kDf) &&
                      nd.RegNo() == dst_pair) {
                    reads_dst_pair_wide = true;
                  }
                });
                if (reads_dst_pair_wide) {
                  dst_safe = false;
                  break;
                }
                if (ExprHasCallOp(parsed[b][k].pattern)) {
                  if (dst_r >= 4 && dst_r <= 7) {
                    dst_safe = false;
                    break;
                  }
                  if ((dst_r >= 2 && dst_r <= 15) || dst_r == 24 || dst_r == 25) {
                    killed_without_wide_use = true;
                    break;
                  }
                }
                MipsHardRegSet defs, uses;
                CollectHardRegDefsAndUses(parsed[b][k].pattern, gp64, fp64, &defs, &uses);
                if (defs.Test(dst_r)) {
                  killed_without_wide_use = true;
                  break;
                }
              }
              if (!killed_without_wide_use && !is_exit_block) {
                dst_safe = false;
              }
            }
            if (!dst_safe) {
              allow_di = false;
            }
          } else {
            const int r0 = pat.SetSrc().children[0].RegNo();
            const bool r1_ok = !pat.SetSrc().children[1].IsHardReg() ||
                               hi_word_safe_for_di_subreg(pat.SetSrc().children[1].RegNo());
            if (!hi_word_safe_for_di_subreg(r0) || !r1_ok) {
              allow_di = false;
            }
          }
        }
        RewriteAlterSubregReadsInExpr(&pat, /*in_mem=*/false, allow_di, gp64, fp_needed, cur,
                                      entry_arg_read_as_si, &insn_changed, di_compare_only);
        StepGprModeReachSinglePattern(pat, gp64, fp64, &cur);
      }
      if (insn_changed) {
        parsed_cfg.CommitInsn(b, i, cfg);
        any_changed = true;
      }
    }
  }
  parsed_cfg.FlushDirtyBlocks(cfg);
  if (!di_compare_only && !gp64 &&
      RestoreLiveDiPairSubregOperands(cfg, profile, fp_needed, gp64, fp64, &parsed_cfg)) {
    any_changed = true;
  }
  return any_changed;
}

constexpr uint16_t kCallUsedDiPairMask =
    (1u << 1) | (1u << 2) | (1u << 3) | (1u << 4) | (1u << 5) | (1u << 6) | (1u << 7) | (1u << 12);

bool IsDiSubregPairBase(int base) {
  return base >= 2 && base <= 24 && (base % 2 == 0);
}

bool ExtractStackSiSlot(const RtlExpr& mem, bool fp_needed, int* base_reg, int64_t* off) {
  if (!mem.IsMem() || mem.mode != RtlMachineMode::kSi || mem.children.size() != 1) return false;
  const RtlExpr& a = mem.children[0];
  auto is_sp_fp = [fp_needed](const RtlExpr& r) {
    return r.IsHardReg() && !r.IsArgPointerReg() &&
           (r.RegNo() == 29 || (fp_needed && r.RegNo() == 30));
  };
  if (is_sp_fp(a)) {
    *base_reg = a.RegNo();
    *off = 0;
    return true;
  }
  if (a.op == RtlOp::kPlus && a.children.size() == 2 && is_sp_fp(a.children[0]) &&
      a.children[1].IsConstInt()) {
    *base_reg = a.children[0].RegNo();
    *off = a.children[1].int_val;
    return true;
  }
  return false;
}

struct DiSubregStep {
  size_t insn_idx = 0;
  RtlExpr* expr = nullptr;
  bool is_annulled_slot = false;
  bool allow_di = true;
  bool is_cs_store = false;
  bool is_cs_restore = false;
  int cs_hr = -1;
  uint8_t seq_elem_kind = 0;  // 0 = single, 1 = sequence head, 2 = sequence slot.
};

uint16_t HardRegMaskToDiPairMask(HardRegMask m) {
  uint16_t pairs = 0;
  for (int p = 1; p <= 12; ++p) {
    const HardRegMask pair_bits = (HardRegMask{1} << (2 * p)) | (HardRegMask{1} << (2 * p + 1));
    if ((m & pair_bits) != 0) {
      pairs = static_cast<uint16_t>(pairs | (1u << p));
    }
  }
  return pairs;
}

uint16_t CsArrayToDiPairMask(const std::array<bool, 32>& cs_flags) {
  uint16_t pairs = 0;
  for (int p = 1; p <= 12; ++p) {
    if (cs_flags[2 * p] || cs_flags[2 * p + 1]) {
      pairs = static_cast<uint16_t>(pairs | (1u << p));
    }
  }
  return pairs;
}

template <typename Fn>
void ForEachDiPatternWrite(const RtlExpr& e, Fn&& fn) {
  if (e.IsSet()) {
    fn(e.SetDest(), /*is_clobber=*/false, /*standalone=*/false);
  } else if (e.op == RtlOp::kClobber && !e.children.empty()) {
    fn(e.children[0], /*is_clobber=*/true, /*standalone=*/true);
  } else if (e.IsParallel()) {
    for (const RtlExpr& ch : e.children) {
      if (ch.op == RtlOp::kClobber && !ch.children.empty()) fn(ch.children[0], true, false);
    }
    for (const RtlExpr& ch : e.children) {
      if (ch.IsSet()) fn(ch.SetDest(), false, false);
    }
  }
}

void ClearOverlappingDiPairs(int r, RtlMachineMode mode, bool gp64, bool fp64, uint16_t* mask) {
  const int span = std::max(1, MipsHardRegNregs(r, mode, gp64, fp64));
  for (int w = std::max(2, r); w < std::min(26, r + span); ++w) {
    *mask = static_cast<uint16_t>(*mask & ~(1u << (w / 2)));
  }
}

void StepDiPairBwd(const DiSubregStep& st, bool gp64, bool fp64, uint16_t* bwd,
                   std::array<bool, 32>* cs_restored) {
  if (st.is_cs_restore) {
    if (st.cs_hr >= 2 && st.cs_hr <= 25 && (*bwd & (1u << (st.cs_hr / 2))) != 0) {
      (*cs_restored)[st.cs_hr] = true;
    }
    return;
  }
  if (st.is_cs_store) {
    if (st.cs_hr >= 2 && st.cs_hr <= 25 && (*cs_restored)[st.cs_hr]) {
      *bwd = static_cast<uint16_t>(*bwd | (1u << (st.cs_hr / 2)));
      (*cs_restored)[st.cs_hr] = false;
    }
    return;
  }
  const RtlExpr& e = *st.expr;
  ForEachDiPatternWrite(e, [&](const RtlExpr& dst, bool is_clobber, bool) {
    if (dst.IsSubreg() || !dst.IsHardReg() || dst.IsArgPointerReg()) return;
    const int r = dst.RegNo();
    if (r < 0 || r >= 32) return;
    if (dst.mode == RtlMachineMode::kDi && IsDiSubregPairBase(r)) {
      *bwd = static_cast<uint16_t>(*bwd & ~(1u << (r / 2)));
      (*cs_restored)[r] = false;
      if (r + 1 < 32) (*cs_restored)[r + 1] = false;
    } else if (is_clobber || (dst.mode != RtlMachineMode::kSi && dst.mode != RtlMachineMode::kSf) ||
               !st.allow_di) {
      ClearOverlappingDiPairs(r, dst.mode, gp64, fp64, bwd);
      const int span = std::max(1, MipsHardRegNregs(r, dst.mode, gp64, fp64));
      for (int w = r; w < std::min(32, r + span); ++w) (*cs_restored)[w] = false;
    }
  });
  // Mirrors `caller-save.c:455-467`: a caller-saved `DImode` pair saved once
  // before call #1 and restored after both call #1 and call #2 without being
  // re-saved before call #2 remains live backward across call #2 whenever both
  // words carry pending caller-save restores (`cs_restored[2*p] && cs_restored[2*p+1]`).
  if (ExprHasCallOp(e)) {
    uint16_t keep = 0;
    for (int p = 1; p <= 12; ++p) {
      if ((*cs_restored)[2 * p] && (*cs_restored)[2 * p + 1]) {
        keep = static_cast<uint16_t>(keep | (1u << p));
      }
    }
    *bwd = static_cast<uint16_t>(*bwd & (~kCallUsedDiPairMask | keep));
  }
  auto gen_reads = [&](const auto& self, const RtlExpr& nd, bool in_dst) -> void {
    if (nd.op == RtlOp::kNote || nd.op == RtlOp::kCodeLabel || nd.op == RtlOp::kBarrier ||
        nd.op == RtlOp::kClobber || nd.op == RtlOp::kReturn) {
      return;
    }
    if (nd.IsSubreg() && !nd.children.empty() && nd.children[0].IsHardReg() &&
        !nd.children[0].IsArgPointerReg() && nd.children[0].mode == RtlMachineMode::kDi &&
        IsDiSubregPairBase(nd.children[0].RegNo())) {
      *bwd = static_cast<uint16_t>(*bwd | (1u << (nd.children[0].RegNo() / 2)));
      return;
    }
    if (nd.IsSet()) {
      self(self, nd.SetDest(), true);
      self(self, nd.SetSrc(), false);
      return;
    }
    if (in_dst) {
      if (nd.IsMem()) {
        for (const RtlExpr& ch : nd.children) self(self, ch, false);
      }
      return;
    }
    if (nd.IsHardReg() && !nd.IsArgPointerReg() && nd.mode == RtlMachineMode::kDi &&
        IsDiSubregPairBase(nd.RegNo())) {
      *bwd = static_cast<uint16_t>(*bwd | (1u << (nd.RegNo() / 2)));
      return;
    }
    for (const RtlExpr& ch : nd.children) self(self, ch, false);
  };
  gen_reads(gen_reads, e, false);
}

void StepDiPairFwd(const DiSubregStep& st, bool gp64, bool fp64, uint16_t* fwd,
                   std::array<bool, 32>* cs_saved) {
  if (st.is_cs_store) {
    if (st.cs_hr >= 2 && st.cs_hr <= 25) {
      (*cs_saved)[st.cs_hr] = ((*fwd & (1u << (st.cs_hr / 2))) != 0);
    }
    return;
  }
  if (st.is_cs_restore) {
    if (st.cs_hr >= 2 && st.cs_hr <= 25 && (*cs_saved)[st.cs_hr]) {
      *fwd = static_cast<uint16_t>(*fwd | (1u << (st.cs_hr / 2)));
    }
    return;
  }
  const RtlExpr& e = *st.expr;
  const bool is_call = ExprHasCallOp(e);
  if (is_call) *fwd = static_cast<uint16_t>(*fwd & ~kCallUsedDiPairMask);
  ForEachDiPatternWrite(e, [&](const RtlExpr& dst, bool is_clobber, bool standalone) {
    if (is_call && is_clobber) return;
    if (dst.IsSubreg() && !dst.children.empty() && dst.children[0].IsHardReg() &&
        !dst.children[0].IsArgPointerReg() && dst.children[0].mode == RtlMachineMode::kDi &&
        IsDiSubregPairBase(dst.children[0].RegNo())) {
      *fwd = static_cast<uint16_t>(*fwd | (1u << (dst.children[0].RegNo() / 2)));
      return;
    }
    if (!dst.IsHardReg() || dst.IsArgPointerReg()) return;
    const int r = dst.RegNo();
    if (r < 0 || r >= 32) return;
    if (dst.mode == RtlMachineMode::kDi && IsDiSubregPairBase(r) && (!is_clobber || standalone)) {
      *fwd = static_cast<uint16_t>(*fwd | (1u << (r / 2)));
    } else if (is_clobber || (dst.mode != RtlMachineMode::kSi && dst.mode != RtlMachineMode::kSf) ||
               !st.allow_di) {
      ClearOverlappingDiPairs(r, dst.mode, gp64, fp64, fwd);
    }
  });
}

void RewriteLiveDiSubregExpr(RtlExpr* nd, bool in_mem, uint16_t read_mask, uint16_t write_mask,
                             bool* changed) {
  if (nd->op == RtlOp::kNote || nd->op == RtlOp::kCodeLabel || nd->op == RtlOp::kBarrier ||
      nd->op == RtlOp::kUse || nd->op == RtlOp::kClobber || nd->op == RtlOp::kReturn ||
      nd->op == RtlOp::kAsmOperands || nd->op == RtlOp::kAsmInput ||
      nd->op == RtlOp::kUnspecVolatile || nd->IsSubreg()) {
    return;
  }
  auto try_wrap = [&](RtlExpr* r_nd, uint16_t mask) {
    if (!r_nd->IsHardReg() || r_nd->IsArgPointerReg() || r_nd->mode != RtlMachineMode::kSi ||
        r_nd->flags.volatil || r_nd->flags.integrated) {
      return;
    }
    const int r = r_nd->RegNo();
    if (r < 2 || r > 25 || (mask & (1u << (r / 2))) == 0) return;
    RtlExpr inner = RtlExpr::MakeReg(RtlMachineMode::kDi, (r / 2) * 2, r_nd->flags);
    *r_nd = RtlExpr::MakeSubreg(RtlMachineMode::kSi, std::move(inner), r % 2);
    *changed = true;
  };
  if (nd->IsSet()) {
    if (nd->SetDest().IsMem()) {
      RewriteLiveDiSubregExpr(&nd->MutableSetDest(), true, read_mask, write_mask, changed);
    } else if (nd->SetDest().op == RtlOp::kZeroExtract || nd->SetDest().op == RtlOp::kSignExtract) {
      for (size_t k = 1; k < nd->SetDest().children.size(); ++k) {
        RewriteLiveDiSubregExpr(&nd->MutableSetDest().children[k], false, read_mask, write_mask,
                                changed);
      }
    } else if (nd->SetDest().IsHardReg()) {
      try_wrap(&nd->MutableSetDest(), write_mask);
    }
    RewriteLiveDiSubregExpr(&nd->MutableSetSrc(), false, read_mask, write_mask, changed);
    return;
  }
  if (nd->IsMem()) {
    for (RtlExpr& ch : nd->children) {
      RewriteLiveDiSubregExpr(&ch, true, read_mask, write_mask, changed);
    }
    return;
  }
  if (!in_mem && nd->IsHardReg()) {
    try_wrap(nd, read_mask);
    return;
  }
  for (RtlExpr& ch : nd->children) {
    RewriteLiveDiSubregExpr(&ch, in_mem, read_mask, write_mask, changed);
  }
}

// Reverses `final.c:1928-1946, 2094-2120` (`alter_subreg`) for 32-bit GPR
// `DImode` pairs updated via `SImode` subwords while preserving bare `SImode`
// `caller-save` stack saves/restores (`caller-save.c:645-760`) and intersecting
// `DImode` pair webs with exact hard-register liveness (`flow.c:965-1150`) so
// dead pairs never leak across block boundaries or dead points onto unrelated
// `SImode` temporaries.
bool RestoreLiveDiPairSubregOperands(RtlControlFlowGraph* cfg, const CompilationProfile& profile,
                                     bool fp_needed, bool gp64, bool fp64,
                                     Stage0ParsedCfg* parsed_cfg) {
  const size_t nb = cfg->rpo_blocks.size();
  if (nb == 0) return false;
  std::vector<std::vector<DiSubregStep>> steps(nb);
  std::vector<uint16_t> block_cs_pair_mask(nb, 0);
  bool has_di_gpr = false;
  auto is_call_used_gpr = [](int r) { return (r >= 2 && r <= 15) || r == 24 || r == 25; };
  for (size_t b = 0; b < nb; ++b) {
    auto& blk_p = parsed_cfg->parsed[b];
    const auto& blk_ok = parsed_cfg->ok[b];
    for (size_t i = 0; i < blk_p.size(); ++i) {
      if (!blk_ok[i]) continue;
      RtlExpr& pat = blk_p[i].pattern;
      // Mirrors `optabs.c:emit_cmp_insn` / `expmed.c:emit_store_flag` and
      // `config/mips/mips.md:4520-5050` (`slt`/`sltu`/`seq`/`sne`): integer
      // comparison `SET`s always target a fresh `SImode` boolean register,
      // never a `(subreg:SI (reg:DI ...) ...)` word of a `DImode` pair (whether
      // standalone or moved into a delay slot by `reorg.c`).
      auto is_si_cmp_set = [](const RtlExpr& expr) {
        if (!expr.IsSet() || !expr.SetDest().IsHardReg() ||
            expr.SetDest().mode != RtlMachineMode::kSi) {
          return false;
        }
        const RtlOp op = expr.SetSrc().op;
        return op == RtlOp::kEq || op == RtlOp::kNe || op == RtlOp::kLt || op == RtlOp::kLe ||
               op == RtlOp::kGt || op == RtlOp::kGe || op == RtlOp::kLtu || op == RtlOp::kLeu ||
               op == RtlOp::kGtu || op == RtlOp::kGeu;
      };
      if (IsValidTwoSlotSequence(pat)) {
        if (pat.children[0].op == RtlOp::kCallInsn) {
          steps[b].push_back({i, &pat.children[1].children[0], false,
                              !is_si_cmp_set(pat.children[1].children[0]), false, false, -1, 2});
          steps[b].push_back({i, &pat.children[0].children[0], false, true, false, false, -1, 1});
        } else {
          const bool ann = (i + 1 == blk_p.size()) && pat.children[1].flags.in_struct &&
                           cfg->rpo_blocks[b].successors.size() == 2;
          steps[b].push_back({i, &pat.children[0].children[0], false,
                              !is_si_cmp_set(pat.children[0].children[0]), false, false, -1, 1});
          steps[b].push_back({i, &pat.children[1].children[0], ann,
                              !is_si_cmp_set(pat.children[1].children[0]), false, false, -1, 2});
        }
      } else {
        steps[b].push_back({i, &pat, false, !is_si_cmp_set(pat), false, false, -1, 0});
      }
    }
    struct SavedSlot {
      int base = -1;
      int64_t off = 0;
      size_t store_step = 0;
      bool valid = false;
      bool saw_call = false;
    };
    std::array<SavedSlot, 32> saved{};
    for (size_t s = 0; s < steps[b].size(); ++s) {
      const RtlExpr& e = *steps[b][s].expr;
      if (!has_di_gpr) {
        e.Visit([&](const RtlExpr& nd) {
          if (nd.IsHardReg() && !nd.IsArgPointerReg() && nd.mode == RtlMachineMode::kDi &&
              IsDiSubregPairBase(nd.RegNo())) {
            has_di_gpr = true;
          }
        });
      }
      int base = -1;
      int64_t off = 0;
      if (e.IsSet() && ExtractStackSiSlot(e.SetDest(), fp_needed, &base, &off) &&
          e.SetSrc().IsHardReg() && !e.SetSrc().IsArgPointerReg() &&
          e.SetSrc().mode == RtlMachineMode::kSi && is_call_used_gpr(e.SetSrc().RegNo())) {
        for (auto& sl : saved) {
          if (sl.valid && sl.base == base && sl.off == off) sl.valid = false;
        }
        saved[e.SetSrc().RegNo()] = {base, off, s, true, false};
        continue;
      }
      if (e.IsSet() && e.SetDest().IsHardReg() && !e.SetDest().IsArgPointerReg() &&
          e.SetDest().mode == RtlMachineMode::kSi && is_call_used_gpr(e.SetDest().RegNo()) &&
          ExtractStackSiSlot(e.SetSrc(), fp_needed, &base, &off)) {
        const int hr = e.SetDest().RegNo();
        if (saved[hr].valid && saved[hr].saw_call && saved[hr].base == base &&
            saved[hr].off == off) {
          steps[b][saved[hr].store_step].is_cs_store = true;
          steps[b][saved[hr].store_step].cs_hr = hr;
          steps[b][s].is_cs_restore = true;
          steps[b][s].cs_hr = hr;
          saved[hr].saw_call = false;
          continue;
        }
      }
      if (ExprHasCallOp(e)) {
        for (auto& sl : saved) sl.saw_call = sl.saw_call || sl.valid;
      }
      if (e.IsSet() && ExtractStackSiSlot(e.SetDest(), fp_needed, &base, &off)) {
        for (auto& sl : saved) {
          if (sl.valid && sl.base == base && sl.off == off) sl.valid = false;
        }
      }
      ForEachDiPatternWrite(e, [&](const RtlExpr& dst, bool, bool) {
        const RtlExpr* d = (dst.IsSubreg() && !dst.children.empty()) ? &dst.children[0] : &dst;
        if (d->IsHardReg() && !d->IsArgPointerReg() && d->RegNo() >= 0 && d->RegNo() < 32) {
          const int span = std::max(1, MipsHardRegNregs(d->RegNo(), d->mode, gp64, fp64));
          for (int w = d->RegNo(); w < std::min(32, d->RegNo() + span); ++w) saved[w].valid = false;
        }
      });
    }
    uint32_t cs_hr_mask = 0;
    for (const DiSubregStep& st : steps[b]) {
      if (st.is_cs_restore && st.cs_hr >= 2 && st.cs_hr <= 25) {
        cs_hr_mask |= (1u << st.cs_hr);
      }
    }
    for (int p = 1; p <= 12; ++p) {
      if ((cs_hr_mask & (1u << (2 * p))) != 0 && (cs_hr_mask & (1u << (2 * p + 1))) != 0) {
        block_cs_pair_mask[b] = static_cast<uint16_t>(block_cs_pair_mask[b] | (1u << p));
      }
    }
  }
  if (!has_di_gpr) return false;

  const HardRegDataflowResult df = RunHardRegDataflow(*cfg, &profile);
  std::vector<uint16_t> live_in_pairs(nb, 0);
  for (size_t b = 0; b < nb; ++b) {
    if (b < df.live_in.size()) {
      live_in_pairs[b] = HardRegMaskToDiPairMask(df.live_in[b]);
    }
  }
  auto split_annulled = [&](size_t b) -> std::pair<size_t, size_t> {
    const size_t s0 = cfg->rpo_blocks[b].successors[0];
    const size_t s1 = cfg->rpo_blocks[b].successors[1];
    const size_t ft = (s0 == b + 1) ? s0 : ((s1 == b + 1) ? s1 : s1);
    return {ft, (ft == s0) ? s1 : s0};
  };
  auto step_live_back = [&](size_t b, const DiSubregStep& st, HardRegMask live_after,
                            uint32_t* live_di_pairs) {
    HardRegElemSummary fallback;
    const HardRegElemSummary* esum = nullptr;
    const RtlPatternAndNotes* step_pn = nullptr;
    RtlPatternAndNotes fallback_pn;
    if (b < df.block_summaries.size() && st.insn_idx < df.block_summaries[b].size() &&
        df.block_summaries[b][st.insn_idx].valid) {
      const HardRegInsnSummary& isum = df.block_summaries[b][st.insn_idx];
      if (isum.is_sequence && st.seq_elem_kind == 1) {
        esum = &isum.head;
        step_pn = &isum.head_pn;
      } else if (isum.is_sequence && st.seq_elem_kind == 2) {
        esum = &isum.slot;
        step_pn = &isum.slot_pn;
      } else if (!isum.is_sequence && st.seq_elem_kind == 0) {
        esum = &isum.single;
        step_pn = &isum.top_pn;
      }
    }
    if (esum == nullptr) {
      AnalyzeHardRegPatternAst(*st.expr, gp64, fp64, &fallback);
      fallback.is_call = ExprHasCallOp(*st.expr);
      esum = &fallback;
    }
    if (step_pn == nullptr) {
      const RtlPatternAndNotes& outer_pn = parsed_cfg->parsed[b][st.insn_idx];
      if (st.seq_elem_kind == 0) {
        step_pn = &outer_pn;
      } else if (outer_pn.pattern.op == RtlOp::kSequence &&
                 static_cast<size_t>(st.seq_elem_kind) <= outer_pn.pattern.children.size()) {
        auto sub = RtlPatternAndNotes::FromSequenceSubInsn(
            outer_pn.pattern.children[static_cast<size_t>(st.seq_elem_kind - 1)]);
        if (sub.ok()) {
          fallback_pn = std::move(*sub);
          step_pn = &fallback_pn;
        }
      }
    }
    HardRegMask live_before = live_after;
    if (esum->is_call) {
      live_before &= ~kCallClobberedMask;
    }
    HardRegMask defs_to_kill = esum->defs;
    if (step_pn != nullptr) {
      defs_to_kill &=
          ~NonKillPartialMultiWordWriteMask(*step_pn, gp64, fp64, *live_di_pairs, live_after);
    }
    live_before &= ~defs_to_kill;
    live_before |= esum->uses | esum->arg_fusage_uses;
    if (step_pn != nullptr) {
      *live_di_pairs = StepDiPairsBackward(
          *step_pn, gp64, defs_to_kill | (esum->is_call ? kCallClobberedMask : HardRegMask{0}),
          live_before, *live_di_pairs);
    } else {
      *live_di_pairs &= DiPairMaskFromLiveHardRegs(live_before);
    }
    return live_before;
  };
  std::vector<std::vector<uint16_t>> step_live_before_pairs(nb);
  for (size_t b = 0; b < nb; ++b) {
    const size_t ns = steps[b].size();
    step_live_before_pairs[b].assign(ns, 0);
    if (ns == 0) continue;
    const bool ann = steps[b].back().is_annulled_slot && cfg->rpo_blocks[b].successors.size() == 2;
    HardRegMask cur_live = 0;
    uint32_t cur_di = 0;
    size_t end_s = ns;
    if (ann) {
      auto [ft, taken] = split_annulled(b);
      const HardRegMask t_after = (taken < df.live_in.size()) ? df.live_in[taken] : 0;
      const HardRegMask f_after = (ft < df.live_in.size()) ? df.live_in[ft] : 0;
      uint32_t t_di = (taken < df.live_di_pairs_in.size()) ? df.live_di_pairs_in[taken] : 0;
      const uint32_t f_di = (ft < df.live_di_pairs_in.size()) ? df.live_di_pairs_in[ft] : 0;
      const HardRegMask t_before = step_live_back(b, steps[b].back(), t_after, &t_di);
      step_live_before_pairs[b][ns - 1] = HardRegMaskToDiPairMask(t_before);
      cur_live = t_before | f_after;
      cur_di = t_di | f_di;
      --end_s;
    } else {
      cur_live = (b < df.live_out.size()) ? df.live_out[b] : 0;
      cur_di = (b < df.live_di_pairs_out.size()) ? df.live_di_pairs_out[b] : 0;
    }
    for (size_t s = end_s; s > 0; --s) {
      cur_live = step_live_back(b, steps[b][s - 1], cur_live, &cur_di);
      step_live_before_pairs[b][s - 1] = HardRegMaskToDiPairMask(cur_live);
    }
  }

  std::vector<uint16_t> bwd_in(nb, 0), bwd_out(nb, 0);
  std::queue<size_t> q;
  std::vector<bool> in_q(nb, true);
  for (size_t b = nb; b > 0; --b) q.push(b - 1);
  auto sweep_bwd_block = [&](size_t b, std::vector<uint16_t>* bwd_a,
                             std::vector<uint16_t>* bwd_b) -> uint16_t {
    const size_t ns = steps[b].size();
    const bool ann =
        ns > 0 && steps[b].back().is_annulled_slot && cfg->rpo_blocks[b].successors.size() == 2;
    uint16_t cur = 0;
    std::array<bool, 32> cs_rest{};
    size_t end_s = ns;
    if (ann) {
      auto [ft, taken] = split_annulled(b);
      uint16_t tb = (taken < nb) ? static_cast<uint16_t>(bwd_in[taken] & live_in_pairs[taken]) : 0;
      const uint16_t fb = (ft < nb) ? static_cast<uint16_t>(bwd_in[ft] & live_in_pairs[ft]) : 0;
      bwd_out[b] = static_cast<uint16_t>(tb | fb);
      if (bwd_a != nullptr) (*bwd_a)[ns - 1] = tb;
      StepDiPairBwd(steps[b].back(), gp64, fp64, &tb, &cs_rest);
      tb = static_cast<uint16_t>(
          tb & (step_live_before_pairs[b][ns - 1] | CsArrayToDiPairMask(cs_rest)));
      if (bwd_b != nullptr) (*bwd_b)[ns - 1] = tb;
      cur = static_cast<uint16_t>(tb | fb);
      --end_s;
    } else {
      for (size_t sc : cfg->rpo_blocks[b].successors) {
        if (sc < nb) {
          cur = static_cast<uint16_t>(cur | (bwd_in[sc] & live_in_pairs[sc]));
        }
      }
      bwd_out[b] = cur;
    }
    for (size_t s = end_s; s > 0; --s) {
      if (bwd_a != nullptr) (*bwd_a)[s - 1] = cur;
      StepDiPairBwd(steps[b][s - 1], gp64, fp64, &cur, &cs_rest);
      cur = static_cast<uint16_t>(
          cur & (step_live_before_pairs[b][s - 1] | CsArrayToDiPairMask(cs_rest)));
      if (bwd_b != nullptr) (*bwd_b)[s - 1] = cur;
    }
    return cur;
  };
  while (!q.empty()) {
    const size_t b = q.front();
    q.pop();
    in_q[b] = false;
    const uint16_t cur = sweep_bwd_block(b, nullptr, nullptr);
    if (cur != bwd_in[b]) {
      bwd_in[b] = cur;
      for (size_t p : parsed_cfg->preds[b]) {
        if (!in_q[p]) {
          in_q[p] = true;
          q.push(p);
        }
      }
    }
  }

  std::vector<uint16_t> fwd_in(nb, 0);
  in_q.assign(nb, false);
  q.push(0);
  in_q[0] = true;
  auto prop_fwd = [&](size_t sc, uint16_t m) {
    if (sc >= nb) return;
    const uint16_t masked = static_cast<uint16_t>(m & live_in_pairs[sc]);
    if ((fwd_in[sc] | masked) != fwd_in[sc]) {
      fwd_in[sc] = static_cast<uint16_t>(fwd_in[sc] | masked);
      if (!in_q[sc]) {
        in_q[sc] = true;
        q.push(sc);
      }
    }
  };
  while (!q.empty()) {
    const size_t b = q.front();
    q.pop();
    in_q[b] = false;
    uint16_t cur = fwd_in[b];
    std::array<bool, 32> cs_sav{};
    const bool ann = !steps[b].empty() && steps[b].back().is_annulled_slot &&
                     cfg->rpo_blocks[b].successors.size() == 2;
    const size_t end_s = ann ? (steps[b].size() - 1) : steps[b].size();
    for (size_t s = 0; s < end_s; ++s) {
      StepDiPairFwd(steps[b][s], gp64, fp64, &cur, &cs_sav);
    }
    if (ann) {
      auto [ft, taken] = split_annulled(b);
      uint16_t tf = cur;
      StepDiPairFwd(steps[b].back(), gp64, fp64, &tf, &cs_sav);
      prop_fwd(taken, tf);
      prop_fwd(ft, cur);
    } else {
      for (size_t sc : cfg->rpo_blocks[b].successors) prop_fwd(sc, cur);
    }
  }

  bool any_changed = false;
  for (size_t b = 0; b < nb; ++b) {
    const size_t ns = steps[b].size();
    const uint16_t eligible_mask =
        static_cast<uint16_t>((fwd_in[b] & (bwd_in[b] | bwd_out[b])) | block_cs_pair_mask[b]);
    if (ns == 0 || eligible_mask == 0) continue;
    std::vector<uint16_t> fwd_b(ns, 0), bwd_a(ns, 0), bwd_b(ns, 0);
    uint16_t fcur = fwd_in[b];
    std::array<bool, 32> cs_sav{};
    for (size_t s = 0; s < ns; ++s) {
      fwd_b[s] = fcur;
      StepDiPairFwd(steps[b][s], gp64, fp64, &fcur, &cs_sav);
    }
    sweep_bwd_block(b, &bwd_a, &bwd_b);
    for (size_t s = 0; s < ns; ++s) {
      const DiSubregStep& st = steps[b][s];
      if (st.is_cs_store || st.is_cs_restore || ExprHasCallOp(*st.expr)) continue;
      const uint16_t rmask = static_cast<uint16_t>(fwd_b[s] & bwd_b[s] & eligible_mask);
      const uint16_t wmask =
          st.allow_di ? static_cast<uint16_t>(fwd_b[s] & bwd_a[s] & eligible_mask) : 0;
      bool chg = false;
      if (rmask != 0 || wmask != 0) {
        RewriteLiveDiSubregExpr(st.expr, false, rmask, wmask, &chg);
      }
      // `flow.c:1943-1958, 2599-2625` (`mark_set_1`/`mark_used_regs`) and
      // `sched.c:2293-2325, 3764` (`sched_note_set`, `!reload_completed`):
      // while a 32-bit `DImode` pair remains live across step `s` and `s` does
      // not perform a full `DImode` overwrite, subsequent partial-word
      // (`SImode`/`SFmode`) writes (including cross-bank `SFmode` output
      // reloads) do not kill either word, so strip stale pre-`subreg`
      // `REG_DEAD` / `REG_UNUSED` notes on that pair.
      const uint16_t live_after_di = static_cast<uint16_t>(fwd_b[s] & bwd_a[s] & eligible_mask);
      if (live_after_di != 0 && st.seq_elem_kind == 0) {
        uint16_t full_di_write = 0;
        ForEachDiPatternWrite(*st.expr, [&](const RtlExpr& dst, bool, bool) {
          if (!dst.IsSubreg() && dst.IsHardReg() && !dst.IsArgPointerReg() &&
              dst.mode == RtlMachineMode::kDi && IsDiSubregPairBase(dst.RegNo())) {
            full_di_write = static_cast<uint16_t>(full_di_write | (1u << (dst.RegNo() / 2)));
          }
        });
        const uint16_t strip_pairs = static_cast<uint16_t>(live_after_di & ~full_di_write);
        if (strip_pairs != 0) {
          auto& notes = parsed_cfg->parsed[b][st.insn_idx].reg_notes;
          const size_t before_sz = notes.size();
          notes.erase(std::remove_if(notes.begin(), notes.end(),
                                     [strip_pairs](const RtlRegNote& n) {
                                       if ((n.kind != RtlMachineMode::kRegDead &&
                                            n.kind != RtlMachineMode::kRegUnused) ||
                                           !n.datum.IsHardReg() || n.datum.IsArgPointerReg()) {
                                         return false;
                                       }
                                       const int r = n.datum.RegNo();
                                       if (r < 2 || r > 25) return false;
                                       if ((strip_pairs & (1u << (r / 2))) == 0) return false;
                                       return n.datum.mode == RtlMachineMode::kSi ||
                                              n.datum.mode == RtlMachineMode::kSf ||
                                              (n.datum.mode == RtlMachineMode::kDi && (r % 2) == 0);
                                     }),
                      notes.end());
          if (notes.size() != before_sz) {
            chg = true;
          }
        }
      }
      if (chg) {
        parsed_cfg->CommitInsn(b, st.insn_idx, cfg);
        any_changed = true;
      }
    }
  }
  parsed_cfg->FlushDirtyBlocks(cfg);
  return any_changed;
}

// Mirrors `config/mips/mips.md:3449-3460` (`movsf_internal1`, alternatives
// `=d <- *R/*m` and `=d <- *F*m`): when callee-saved FPRs (`$f20..$f30`) are
// exhausted, GCC allocates `SFmode` pseudos into callee-saved GPRs
// (`$16..$23`, `$30`), using `lw` for memory loads and `lui`/`ori` for
// `const_double:SF` immediates. When every non-prologue/epilogue occurrence of
// a callee-saved GPR `r` is either an `SFmode` op (`mtc1`/`mfc1`) or an `SImode`
// load/immediate def (never read in `SImode`), promote those defs back to
// `SFmode` so downstream passes (`InvertAlterReg`, `InvertReload`) recognize `r`
// as a single `SFmode` pseudo web.
bool PromoteGprAllocatedSfModeRegs(RtlControlFlowGraph* cfg, const CompilationProfile& profile) {
  if (cfg == nullptr || cfg->rpo_blocks.empty() || profile.optimize_level <= 0) {
    return false;
  }
  bool gp64 = false;
  bool fp64 = false;
  DetectMipsRegisterWidthFlags(*cfg, &profile, &gp64, &fp64);

  Stage0ParsedCfg parsed_cfg = Stage0ParsedCfg::Parse(*cfg);
  if (!parsed_cfg.AllParsed()) {
    return false;
  }

  const size_t nblocks = cfg->rpo_blocks.size();
  struct SfStep {
    size_t insn_idx = 0;
    int seq_slot = -1;
    RtlExpr* pat = nullptr;
    MipsHardRegSet defs;
    MipsHardRegSet uses;
  };
  std::vector<std::vector<SfStep>> all_steps(nblocks);
  for (size_t b = 0; b < nblocks; ++b) {
    for (size_t i = 0; i < parsed_cfg.parsed[b].size(); ++i) {
      RtlExpr& top = parsed_cfg.parsed[b][i].pattern;
      auto push_step = [&](RtlExpr* p, int seq_slot) {
        SfStep st{.insn_idx = i, .seq_slot = seq_slot, .pat = p};
        CollectHardRegDefsAndUses(*p, gp64, fp64, &st.defs, &st.uses);
        all_steps[b].push_back(st);
      };
      if (IsValidTwoSlotSequence(top)) {
        if (!top.children[1].flags.in_struct) {
          push_step(&top.children[1].children[0], 1);
        }
        push_step(&top.children[0].children[0], 0);
      } else {
        push_step(&top, -1);
      }
    }
  }

  auto is_sp_stack_mem = [](const RtlExpr& expr) {
    return expr.IsMem() && !expr.children.empty() && StackSlotModeByteSize(expr.mode) > 0 &&
           ExtractStackBaseOffset(expr.children[0], 29).has_value();
  };
  auto is_candidate_gpr = [&](int r) {
    return (r >= 16 && r <= 23) || (r == 30 && !cfg->sideband.frame_pointer_needed);
  };

  // Identify prologue save steps in `B0` and epilogue restore steps in exit
  // blocks for each candidate GPR so they stay `SImode`.
  std::array<bool, 32> has_sf_use{};
  std::array<bool, 32> disqualified{};
  std::array<bool, 32> seen_b0_write{};
  std::vector<std::vector<bool>> is_pro_epi(nblocks);
  for (size_t b = 0; b < nblocks; ++b) {
    const auto& steps = all_steps[b];
    is_pro_epi[b].assign(steps.size(), false);
    const bool is_exit_blk = cfg->rpo_blocks[b].successors.empty();
    for (size_t s = 0; s < steps.size(); ++s) {
      const RtlExpr& pat = *steps[s].pat;
      if (b == 0 && pat.IsSet() && pat.SetDest().IsMem() && pat.SetSrc().IsHardReg() &&
          pat.SetSrc().mode == RtlMachineMode::kSi && is_candidate_gpr(pat.SetSrc().RegNo()) &&
          !seen_b0_write[pat.SetSrc().RegNo()] && is_sp_stack_mem(pat.SetDest())) {
        is_pro_epi[b][s] = true;
        continue;
      }
      if (is_exit_blk && pat.IsSet() && pat.SetDest().IsHardReg() &&
          pat.SetDest().mode == RtlMachineMode::kSi && is_candidate_gpr(pat.SetDest().RegNo()) &&
          pat.SetSrc().IsMem() && is_sp_stack_mem(pat.SetSrc())) {
        const int r = pat.SetDest().RegNo();
        bool read_later = false;
        for (size_t m = s + 1; m < steps.size(); ++m) {
          if (steps[m].uses.Test(r)) {
            read_later = true;
            break;
          }
        }
        if (!read_later) {
          is_pro_epi[b][s] = true;
          continue;
        }
      }
      if (b == 0) {
        for (int r = 0; r < 32; ++r) {
          if (steps[s].defs.Test(r)) {
            seen_b0_write[r] = true;
          }
        }
      }
      bool is_promotable_def = false;
      int promotable_r = -1;
      if (pat.IsSet() && pat.SetDest().IsHardReg() && pat.SetDest().mode == RtlMachineMode::kSi &&
          is_candidate_gpr(pat.SetDest().RegNo())) {
        const int r = pat.SetDest().RegNo();
        const RtlExpr& src = pat.SetSrc();
        if (src.IsMem() && src.mode == RtlMachineMode::kSi && !src.ContainsReg(r)) {
          is_promotable_def = true;
          promotable_r = r;
        } else if (src.op == RtlOp::kConstInt) {
          const uint32_t u32 = static_cast<uint32_t>(src.int_val);
          const float fv = absl::bit_cast<float>(u32);
          if (std::isfinite(fv) && (u32 == 0 || (u32 & 0x7f800000u) != 0)) {
            is_promotable_def = true;
            promotable_r = r;
          }
        }
      }
      pat.Visit([&](const RtlExpr& node) {
        if (!node.IsHardReg() || node.IsArgPointerReg() || !is_candidate_gpr(node.RegNo())) {
          return;
        }
        const int r = node.RegNo();
        if (node.mode == RtlMachineMode::kSf) {
          has_sf_use[r] = true;
        } else if (node.mode == RtlMachineMode::kSi && is_promotable_def && r == promotable_r &&
                   &node == &pat.SetDest()) {
          // Promotable `lw` or `lui`/`const_int` def of `r`.
        } else {
          disqualified[r] = true;
        }
      });
    }
  }

  std::array<bool, 32> promote{};
  bool any_promote = false;
  for (int r = 0; r < 32; ++r) {
    if (is_candidate_gpr(r) && has_sf_use[r] && !disqualified[r]) {
      promote[r] = true;
      any_promote = true;
    }
  }
  if (!any_promote) {
    return false;
  }

  auto update_promoted_equiv_notes = [&](size_t b, const SfStep& st, const RtlExpr& old_src,
                                         const RtlExpr& new_src) {
    auto patch = [&](std::vector<RtlRegNote>* notes) {
      bool changed = false;
      for (RtlRegNote& n : *notes) {
        if (n.kind != RtlMachineMode::kRegEquiv && n.kind != RtlMachineMode::kRegEqual) continue;
        if (n.datum == old_src) {
          n.datum = new_src;
          changed = true;
        } else if (old_src.IsMem() && n.datum.IsMem() && n.datum.mode == RtlMachineMode::kSi) {
          n.datum.mode = RtlMachineMode::kSf;
          changed = true;
        }
      }
      return changed;
    };
    if (st.seq_slot < 0) {
      patch(&parsed_cfg.parsed[b][st.insn_idx].reg_notes);
    } else {
      RtlExpr& wrap = parsed_cfg.parsed[b][st.insn_idx].pattern.children[st.seq_slot];
      if (auto sub = RtlPatternAndNotes::FromSequenceSubInsn(wrap);
          sub.ok() && patch(&sub->reg_notes)) {
        wrap = RtlExpr::MakeInsnWrapper(wrap.op, wrap.flags, *sub);
      }
    }
  };

  bool any_changed = false;
  for (size_t b = 0; b < nblocks; ++b) {
    auto& steps = all_steps[b];
    for (size_t s = 0; s < steps.size(); ++s) {
      if (is_pro_epi[b][s]) {
        continue;
      }
      RtlExpr& pat = *steps[s].pat;
      if (!pat.IsSet() || !pat.SetDest().IsHardReg() || pat.SetDest().mode != RtlMachineMode::kSi) {
        continue;
      }
      const int r = pat.SetDest().RegNo();
      if (r < 0 || r >= 32 || !promote[r]) {
        continue;
      }
      if (pat.SetSrc().IsMem() && pat.SetSrc().mode == RtlMachineMode::kSi) {
        const RtlExpr old_src = pat.children[1];
        pat.children[0].mode = RtlMachineMode::kSf;
        pat.children[1].mode = RtlMachineMode::kSf;
        update_promoted_equiv_notes(b, steps[s], old_src, pat.children[1]);
        parsed_cfg.CommitInsn(b, steps[s].insn_idx, cfg);
        any_changed = true;
      } else if (pat.SetSrc().op == RtlOp::kConstInt) {
        const uint32_t u32 = static_cast<uint32_t>(pat.SetSrc().int_val);
        const double dv = static_cast<double>(absl::bit_cast<float>(u32));
        const uint64_t bits = absl::bit_cast<uint64_t>(dv);
        const int32_t lo = static_cast<int32_t>(bits & 0xffffffffu);
        const int32_t hi = static_cast<int32_t>(bits >> 32);
        auto cd_or = ParsePatternAndNotes(absl::StrFormat("(const_double:SF (cc0) %d %d)", lo, hi));
        if (cd_or.ok()) {
          const RtlExpr old_src = pat.children[1];
          pat.children[0].mode = RtlMachineMode::kSf;
          pat.children[1] = std::move(cd_or->pattern);
          update_promoted_equiv_notes(b, steps[s], old_src, pat.children[1]);
          parsed_cfg.CommitInsn(b, steps[s].insn_idx, cfg);
          any_changed = true;
        }
      }
    }
  }
  parsed_cfg.FlushDirtyBlocks(cfg);
  return any_changed;
}

// Infers MIPS O32 `call_value` (`(set <ret_reg> (call ...))`) vs void `call`
// (`(call ...)`) from post-call register uses across `cfg`.
void UpgradeCallReturnValues(RtlControlFlowGraph* cfg) {
  auto ret_reg_bit = [](int regno) -> uint32_t {
    if (regno == 2) return 1u;
    if (regno == 3) return 2u;
    if (regno == 32) return 4u;
    if (regno == 33) return 8u;
    return 0u;
  };

  auto analyze_single_expr = [&](const RtlExpr& expr, uint32_t* read_mask, bool* read_r2_di,
                                 bool* read_f0_df, uint32_t* kill_mask, uint32_t* pure_set_mask) {
    *read_mask = 0u;
    *kill_mask = 0u;
    *pure_set_mask = 0u;
    auto scan_reads = [&](const RtlExpr& sub) {
      sub.Visit([&](const RtlExpr& node) {
        if (node.IsReg()) {
          const int r = node.RegNo();
          *read_mask |= ret_reg_bit(r);
          if (r == 2 && node.mode == RtlMachineMode::kDi) {
            *read_r2_di = true;
          } else if (r == 32 && node.mode == RtlMachineMode::kDf) {
            *read_f0_df = true;
          }
        }
      });
    };
    auto mark_def = [&](const RtlExpr& dst) {
      if (!dst.IsReg()) {
        return;
      }
      const int r = dst.RegNo();
      *kill_mask |= ret_reg_bit(r);
      if (dst.mode == RtlMachineMode::kDi || dst.mode == RtlMachineMode::kDf) {
        *kill_mask |= ret_reg_bit(r + 1);
      }
    };
    auto process_elem = [&](const RtlExpr& elem) {
      if (elem.IsSet()) {
        if (elem.SetDest().IsMem()) {
          scan_reads(elem.SetDest());
        }
        scan_reads(elem.SetSrc());
        if (elem.SetSrc().op == RtlOp::kCall) {
          *kill_mask |= 0xfu;
        } else {
          mark_def(elem.SetDest());
          if (elem.SetDest().IsReg()) {
            const int r = elem.SetDest().RegNo();
            *pure_set_mask |= ret_reg_bit(r);
            if (elem.SetDest().mode == RtlMachineMode::kDi ||
                elem.SetDest().mode == RtlMachineMode::kDf) {
              *pure_set_mask |= ret_reg_bit(r + 1);
            }
          }
        }
      } else if (elem.op == RtlOp::kCall) {
        scan_reads(elem);
        *kill_mask |= 0xfu;
      } else if (elem.op == RtlOp::kClobber) {
        if (!elem.children.empty()) {
          mark_def(elem.children[0]);
        }
      } else {
        scan_reads(elem);
      }
    };
    if (expr.IsParallel()) {
      for (const RtlExpr& child : expr.children) {
        process_elem(child);
      }
    } else {
      process_elem(expr);
    }
  };

  uint32_t fn_exit_ret_mask = 0u;
  bool fn_exit_r2_di = false;
  bool fn_exit_f0_df = false;
  bool saw_scalar_r2_exit = false;
  bool saw_scalar_f0_exit = false;
  if (cfg->sideband.epilogue_delay_pattern.has_value()) {
    auto ep = ParsePatternAndNotes(*cfg->sideband.epilogue_delay_pattern);
    if (ep.ok()) {
      uint32_t rm = 0, km = 0, pm = 0;
      bool r2_di = false, f0_df = false;
      analyze_single_expr(ep->pattern, &rm, &r2_di, &f0_df, &km, &pm);
      fn_exit_ret_mask |= pm;
      if ((pm & 2u) != 0u) fn_exit_r2_di = true;
      if ((pm & 8u) != 0u) fn_exit_f0_df = true;
      if ((pm & 1u) != 0u && (pm & 2u) == 0u && !r2_di) saw_scalar_r2_exit = true;
      if ((pm & 4u) != 0u && (pm & 8u) == 0u && !f0_df) saw_scalar_f0_exit = true;
    }
  }
  auto is_empty_exit_block = [&](size_t sb) {
    return sb < cfg->rpo_blocks.size() && cfg->rpo_blocks[sb].instructions.empty() &&
           cfg->rpo_blocks[sb].successors.empty();
  };
  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    const auto& blk = cfg->rpo_blocks[b];
    bool reaches_exit_directly = blk.successors.empty();
    bool reaches_exit_on_ft = false;
    bool reaches_exit_on_taken = false;
    for (size_t sb : blk.successors) {
      if (is_empty_exit_block(sb)) {
        if (blk.successors.size() == 1) {
          reaches_exit_directly = true;
        } else if (sb == b + 1) {
          reaches_exit_on_ft = true;
        } else {
          reaches_exit_on_taken = true;
        }
      }
    }
    if ((!reaches_exit_directly && !reaches_exit_on_ft && !reaches_exit_on_taken) ||
        blk.instructions.empty()) {
      continue;
    }
    uint32_t unread_set = 0u;
    for (size_t idx = 0; idx < blk.instructions.size(); ++idx) {
      const std::string& s = blk.instructions[idx];
      auto p = ParsePatternAndNotes(s);
      if (!p.ok()) continue;
      if (p->pattern.op == RtlOp::kSequence && p->pattern.children.size() == 2 &&
          !p->pattern.children[0].children.empty() && !p->pattern.children[1].children.empty()) {
        uint32_t r0 = 0, k0 = 0, p0 = 0, r1 = 0, k1 = 0, p1 = 0;
        bool d0 = false, f0 = false, d1 = false, f1 = false;
        analyze_single_expr(p->pattern.children[0].children[0], &r0, &d0, &f0, &k0, &p0);
        analyze_single_expr(p->pattern.children[1].children[0], &r1, &d1, &f1, &k1, &p1);
        if (p->pattern.children[0].op == RtlOp::kCallInsn) {
          unread_set = 0u;
        } else {
          const uint32_t after_head = (unread_set & ~(r0 | k0)) | p0;
          const uint32_t after_slot = (after_head & ~(r1 | k1)) | p1;
          if (!reaches_exit_directly && idx + 1 == blk.instructions.size()) {
            uint32_t exit_unread = 0u;
            if (reaches_exit_on_taken) {
              exit_unread |= after_slot;
            }
            if (reaches_exit_on_ft) {
              const bool annulled_target =
                  p->pattern.children[0].flags.unchanging && p->pattern.children[1].flags.in_struct;
              exit_unread |= annulled_target ? after_head : after_slot;
            }
            unread_set = exit_unread;
          } else {
            unread_set = after_slot;
          }
        }
      } else {
        uint32_t rm = 0, km = 0, pm = 0;
        bool rd = false, fd = false;
        analyze_single_expr(p->pattern, &rm, &rd, &fd, &km, &pm);
        unread_set = (unread_set & ~(rm | km)) | pm;
      }
    }
    fn_exit_ret_mask |= unread_set;
    if ((unread_set & 2u) != 0u) fn_exit_r2_di = true;
    if ((unread_set & 8u) != 0u) fn_exit_f0_df = true;
    if ((unread_set & 1u) != 0u && (unread_set & 2u) == 0u) saw_scalar_r2_exit = true;
    if ((unread_set & 4u) != 0u && (unread_set & 8u) == 0u) saw_scalar_f0_exit = true;
  }
  if (saw_scalar_r2_exit) {
    fn_exit_ret_mask &= ~2u;
    fn_exit_r2_di = false;
  }
  if (saw_scalar_f0_exit) {
    fn_exit_ret_mask &= ~8u;
    fn_exit_f0_df = false;
  }

  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    RtlBasicBlock& blk = cfg->rpo_blocks[b];
    bool blk_changed = false;
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      auto parsed = ParsePatternAndNotes(blk.instructions[i]);
      if (!parsed.ok()) {
        continue;
      }
      RtlExpr* call_par = nullptr;
      if (parsed->pattern.IsParallel() && parsed->pattern.children.size() == 2 &&
          parsed->pattern.children[0].op == RtlOp::kCall) {
        call_par = &parsed->pattern;
      } else if (parsed->pattern.op == RtlOp::kSequence && parsed->pattern.children.size() == 2 &&
                 parsed->pattern.children[0].op == RtlOp::kCallInsn &&
                 parsed->pattern.children[0].children.size() == 1 &&
                 parsed->pattern.children[0].children[0].IsParallel() &&
                 parsed->pattern.children[0].children[0].children.size() == 2 &&
                 parsed->pattern.children[0].children[0].children[0].op == RtlOp::kCall) {
        call_par = &parsed->pattern.children[0].children[0];
      }
      if (call_par == nullptr) {
        continue;
      }

      uint32_t used_ret_mask = 0u;
      bool used_r2_di = false;
      bool used_f0_df = false;

      using State = std::tuple<size_t, size_t, uint32_t>;
      std::queue<State> q;
      absl::flat_hash_set<State> visited;
      q.emplace(b, i + 1, 0xfu);
      visited.emplace(b, i + 1, 0xfu);

      while (!q.empty()) {
        auto [cb, ci, alive] = q.front();
        q.pop();
        if (alive == 0u || cb >= cfg->rpo_blocks.size()) {
          continue;
        }
        const auto& cblk = cfg->rpo_blocks[cb];
        bool advanced_via_seq = false;
        for (size_t idx = ci; idx < cblk.instructions.size() && alive != 0u; ++idx) {
          auto cp = ParsePatternAndNotes(cblk.instructions[idx]);
          if (!cp.ok()) {
            continue;
          }
          if (cp->pattern.op == RtlOp::kSequence && cp->pattern.children.size() == 2 &&
              !cp->pattern.children[0].children.empty() &&
              !cp->pattern.children[1].children.empty()) {
            const RtlExpr& h_wrap = cp->pattern.children[0];
            const RtlExpr& s_wrap = cp->pattern.children[1];
            uint32_t r0 = 0, k0 = 0, p0 = 0, r1 = 0, k1 = 0, p1 = 0;
            bool d0 = false, f0 = false, d1 = false, f1 = false;
            analyze_single_expr(h_wrap.children[0], &r0, &d0, &f0, &k0, &p0);
            analyze_single_expr(s_wrap.children[0], &r1, &d1, &f1, &k1, &p1);
            if (h_wrap.op == RtlOp::kCallInsn) {
              used_ret_mask |= (r1 & alive);
              if (d1 && (alive & 1u) != 0u) used_r2_di = true;
              if (f1 && (alive & 4u) != 0u) used_f0_df = true;
              alive &= ~k1;
              used_ret_mask |= (r0 & alive);
              alive = 0u;
              break;
            }
            used_ret_mask |= (r0 & alive);
            if (d0 && (alive & 1u) != 0u) used_r2_di = true;
            if (f0 && (alive & 4u) != 0u) used_f0_df = true;
            alive &= ~k0;
            if (idx + 1 == cblk.instructions.size() && h_wrap.flags.unchanging &&
                s_wrap.flags.in_struct) {
              for (size_t succ : cblk.successors) {
                uint32_t next_alive = alive;
                if (succ != cb + 1) {
                  used_ret_mask |= (r1 & next_alive);
                  if (d1 && (next_alive & 1u) != 0u) used_r2_di = true;
                  if (f1 && (next_alive & 4u) != 0u) used_f0_df = true;
                  next_alive &= ~k1;
                }
                if (next_alive != 0u && visited.emplace(succ, 0, next_alive).second) {
                  q.emplace(succ, 0, next_alive);
                }
              }
              advanced_via_seq = true;
              break;
            }
            used_ret_mask |= (r1 & alive);
            if (d1 && (alive & 1u) != 0u) used_r2_di = true;
            if (f1 && (alive & 4u) != 0u) used_f0_df = true;
            alive &= ~k1;
            continue;
          }

          uint32_t rm = 0, km = 0, pm = 0;
          bool rd = false, fd = false;
          analyze_single_expr(cp->pattern, &rm, &rd, &fd, &km, &pm);
          used_ret_mask |= (rm & alive);
          if (rd && (alive & 1u) != 0u) used_r2_di = true;
          if (fd && (alive & 4u) != 0u) used_f0_df = true;
          alive &= ~km;
        }
        if (advanced_via_seq || alive == 0u) {
          continue;
        }
        if (cblk.successors.empty()) {
          if (cfg->sideband.epilogue_delay_pattern.has_value()) {
            auto ep = ParsePatternAndNotes(*cfg->sideband.epilogue_delay_pattern);
            if (ep.ok()) {
              uint32_t rm = 0, km = 0, pm = 0;
              bool rd = false, fd = false;
              analyze_single_expr(ep->pattern, &rm, &rd, &fd, &km, &pm);
              used_ret_mask |= (rm & alive);
              if (rd && (alive & 1u) != 0u) used_r2_di = true;
              if (fd && (alive & 4u) != 0u) used_f0_df = true;
              alive &= ~km;
            }
          }
          used_ret_mask |= (alive & fn_exit_ret_mask);
          if (fn_exit_r2_di && (alive & 2u) != 0u) used_r2_di = true;
          if (fn_exit_f0_df && (alive & 8u) != 0u) used_f0_df = true;
          continue;
        }
        for (size_t succ : cblk.successors) {
          if (visited.emplace(succ, 0, alive).second) {
            q.emplace(succ, 0, alive);
          }
        }
      }

      int ret_regno = -1;
      RtlMachineMode ret_mode = RtlMachineMode::kSi;
      if ((used_ret_mask & 2u) != 0u || ((used_ret_mask & 1u) != 0u && used_r2_di)) {
        ret_regno = 2;
        ret_mode = RtlMachineMode::kDi;
      } else if ((used_ret_mask & 1u) != 0u) {
        ret_regno = 2;
        ret_mode = RtlMachineMode::kSi;
      } else if ((used_ret_mask & 8u) != 0u || ((used_ret_mask & 4u) != 0u && used_f0_df)) {
        ret_regno = 32;
        ret_mode = RtlMachineMode::kDf;
      } else if ((used_ret_mask & 4u) != 0u) {
        ret_regno = 32;
        ret_mode = RtlMachineMode::kSf;
      }

      if (ret_regno >= 0) {
        call_par->children[0] =
            RtlExpr::MakeSet(RtlExpr::MakeReg(ret_mode, ret_regno), call_par->children[0]);
        blk.instructions[i] = parsed->ToGccPrintRtlString();
        blk_changed = true;
      }
    }
    if (blk_changed) {
      blk.SyncRtlInsnsFromInstructions();
    }
  }
}

void AttachReferencedConstantPoolEntries(absl::Span<const RtlBasicBlock> blocks,
                                         absl::Span<const Stage0ConstantPoolEntry> constant_pool,
                                         RtlSidebandState* sideband) {
  if (constant_pool.empty()) {
    return;
  }
  absl::flat_hash_set<std::string> referenced_symbols;
  auto collect_syms = [&](std::string_view pat) {
    auto parsed = ParsePatternAndNotes(pat);
    if (!parsed.ok()) {
      return;
    }
    parsed->pattern.Visit([&](const RtlExpr& node) {
      if (node.op == RtlOp::kSymbolRef && !node.str_val.empty()) {
        referenced_symbols.insert(node.str_val);
      }
    });
  };
  if (sideband->epilogue_delay_pattern.has_value()) {
    collect_syms(*sideband->epilogue_delay_pattern);
  }
  for (const RtlBasicBlock& blk : blocks) {
    for (const std::string& pat : blk.instructions) {
      collect_syms(pat);
    }
  }
  absl::flat_hash_set<std::string> existing_labels;
  for (const Stage0ConstantPoolEntry& cp : sideband->constant_pool) {
    existing_labels.insert(cp.label_name);
  }
  for (const Stage0ConstantPoolEntry& cp : constant_pool) {
    if (cp.section_name == ".lit4" || cp.section_name == ".lit8") {
      continue;
    }
    if (referenced_symbols.contains(cp.label_name) &&
        existing_labels.insert(cp.label_name).second) {
      sideband->constant_pool.push_back(cp);
    }
  }
}

void NormalizeSingleAdduZeroSet(RtlExpr* expr, bool* changed) {
  if (!expr->IsSet() || !expr->SetDest().IsReg() || expr->SetDest().mode != RtlMachineMode::kSi) {
    return;
  }
  const int rd = expr->SetDest().RegNo();
  if (rd <= 0 || rd >= 32) {
    return;
  }
  const RtlExpr& src = expr->SetSrc();
  if (src.op != RtlOp::kPlus || src.mode != RtlMachineMode::kSi || src.children.size() != 2 ||
      !src.children[0].IsReg() || src.children[0].mode != RtlMachineMode::kSi ||
      !src.children[1].IsReg() || src.children[1].mode != RtlMachineMode::kSi) {
    return;
  }
  const int rs = src.children[0].RegNo();
  const int rt = src.children[1].RegNo();
  if (rs == 0 && rt == 0) {
    expr->MutableSetSrc() = RtlExpr::MakeConstInt(0);
    *changed = true;
  } else if (rt == 0 && rs > 0 && rs < 32) {
    RtlExpr replacement = src.children[0];
    expr->MutableSetSrc() = std::move(replacement);
    *changed = true;
  } else if (rs == 0 && rt > 0 && rt < 32) {
    RtlExpr replacement = src.children[1];
    expr->MutableSetSrc() = std::move(replacement);
    *changed = true;
  }
}

void NormalizeMips12AdduZeroMoves(RtlControlFlowGraph* cfg) {
  auto normalize_pat_str = [](std::string* pat_str) -> bool {
    auto parsed = ParsePatternAndNotes(*pat_str);
    if (!parsed.ok()) {
      return false;
    }
    bool changed = false;
    if (parsed->pattern.op == RtlOp::kSequence && parsed->pattern.children.size() == 2) {
      if (!parsed->pattern.children[0].children.empty()) {
        NormalizeSingleAdduZeroSet(&parsed->pattern.children[0].children[0], &changed);
      }
      if (!parsed->pattern.children[1].children.empty()) {
        NormalizeSingleAdduZeroSet(&parsed->pattern.children[1].children[0], &changed);
      }
    } else {
      NormalizeSingleAdduZeroSet(&parsed->pattern, &changed);
    }
    if (changed) {
      *pat_str = parsed->ToGccPrintRtlString();
    }
    return changed;
  };
  if (cfg->sideband.epilogue_delay_pattern.has_value()) {
    normalize_pat_str(&*cfg->sideband.epilogue_delay_pattern);
  }
  for (auto& blk : cfg->rpo_blocks) {
    bool blk_changed = false;
    for (std::string& pat : blk.instructions) {
      if (normalize_pat_str(&pat)) {
        blk_changed = true;
      }
    }
    if (blk_changed) {
      blk.SyncRtlInsnsFromInstructions();
    }
  }
}

// Mirrors `expmed.c:2556-2593` (`expand_mult_highpart`), `varasm.c:1857-1922`
// (`immed_double_const`), `config/mips/mips.md:1037-1049, 3208-3221`, and
// `config/mips/mips.c:1047-1079` (`mips_move_1word`): for 32-bit `SImode`
// unsigned constant division whose magic multiplier has bit 31 set
// (`>= 0x80000000U`), GCC emits `(set (reg:SI r) (const_double (cc0) <neg32> 0))`
// which stays unsplit through `movsi` and lowers via `li` into consecutive
// `lui $r, hi16; ori $r, $r, lo16` feeding `umulsi3_highpart`.
bool TryFoldUmulsi3HighpartConstDoubleInBlock(bool frame_pointer_needed,
                                              std::vector<RtlPatternAndNotes>* insns) {
  if (insns == nullptr || insns->size() < 3) {
    return false;
  }
  auto is_plain_si_gpr = [frame_pointer_needed](const RtlExpr& e, int* out_r) {
    if (!e.IsHardReg() || e.IsArgPointerReg() || e.mode != RtlMachineMode::kSi || e.flags.volatil ||
        e.flags.integrated) {
      return false;
    }
    const int r = e.RegNo();
    if (!((r >= 2 && r <= 25) || (r == 30 && !frame_pointer_needed))) return false;
    *out_r = r;
    return true;
  };
  auto is_umulsi3_highpart_reading = [](const RtlExpr& pat, int r) {
    if (!pat.IsParallel() || pat.children.size() != 3 || !pat.children[0].IsSet() ||
        pat.children[0].children.size() != 2) {
      return false;
    }
    const RtlExpr& dst = pat.children[0].SetDest();
    const RtlExpr& src = pat.children[0].SetSrc();
    if (!dst.IsHardReg() || dst.RegNo() != 64 || dst.mode != RtlMachineMode::kSi ||
        src.op != RtlOp::kTruncate || src.mode != RtlMachineMode::kSi || src.children.size() != 1) {
      return false;
    }
    const RtlExpr& lshr = src.children[0];
    if (lshr.op != RtlOp::kLshiftrt || lshr.mode != RtlMachineMode::kDi ||
        lshr.children.size() != 2 || !lshr.children[1].IsConstInt() ||
        lshr.children[1].int_val != 32) {
      return false;
    }
    const RtlExpr& mul = lshr.children[0];
    if (mul.op != RtlOp::kMult || mul.mode != RtlMachineMode::kDi || mul.children.size() != 2) {
      return false;
    }
    const RtlExpr& e0 = mul.children[0];
    const RtlExpr& e1 = mul.children[1];
    if (e0.op != RtlOp::kZeroExtend || e0.mode != RtlMachineMode::kDi || e0.children.size() != 1 ||
        e1.op != RtlOp::kZeroExtend || e1.mode != RtlMachineMode::kDi || e1.children.size() != 1) {
      return false;
    }
    auto reads_r = [r](const RtlExpr& op) {
      return op.IsHardReg() && op.mode == RtlMachineMode::kSi && op.RegNo() == r;
    };
    return reads_r(e0.children[0]) || reads_r(e1.children[0]);
  };
  auto has_reg_unused = [](const RtlPatternAndNotes& pn) {
    return std::any_of(pn.reg_notes.begin(), pn.reg_notes.end(),
                       [](const RtlRegNote& n) { return n.kind == RtlMachineMode::kRegUnused; });
  };
  auto is_call_clobbered_gpr = [](int r) { return (r >= 2 && r <= 15) || r == 24 || r == 25; };

  bool folded = false;
  for (size_t i = 0; i + 1 < insns->size(); ++i) {
    const RtlPatternAndNotes& pn0 = (*insns)[i];
    const RtlPatternAndNotes& pn1 = (*insns)[i + 1];
    const RtlExpr& p0 = pn0.pattern;
    const RtlExpr& p1 = pn1.pattern;
    int r0 = -1;
    int r1 = -1;
    if (!p0.IsSet() || p0.children.size() != 2 || !p1.IsSet() || p1.children.size() != 2 ||
        !is_plain_si_gpr(p0.SetDest(), &r0) || !is_plain_si_gpr(p1.SetDest(), &r1) || r1 != r0 ||
        !p0.SetSrc().IsConstInt() || p1.SetSrc().op != RtlOp::kIor ||
        p1.SetSrc().mode != RtlMachineMode::kSi || p1.SetSrc().children.size() != 2 ||
        !p1.SetSrc().children[0].IsHardReg() ||
        p1.SetSrc().children[0].mode != RtlMachineMode::kSi ||
        p1.SetSrc().children[0].RegNo() != r0 || !p1.SetSrc().children[1].IsConstInt() ||
        has_reg_unused(pn0) || has_reg_unused(pn1)) {
      continue;
    }
    const int64_t hi = p0.SetSrc().int_val;
    const int64_t lo = p1.SetSrc().children[1].int_val;
    if (hi >= 0 || (hi & 0xffff) != 0 || lo <= 0 || lo > 0xffff) {
      continue;
    }
    const int32_t combined =
        static_cast<int32_t>(static_cast<uint32_t>(hi) | static_cast<uint32_t>(lo));
    if (combined >= 0) {
      continue;
    }

    const HardRegMask rm = HardRegBitMask(r0, RtlMachineMode::kSi, /*gp64=*/false, /*fp64=*/false);
    bool saw_umul_use = false;
    bool bad_use = false;
    bool stopped = false;
    auto inspect_step = [&](const RtlExpr& step_pat) {
      HardRegElemSummary es;
      AnalyzeHardRegPatternAst(step_pat, /*gp64=*/false, /*fp64=*/false, &es);
      if ((es.uses & rm) != 0) {
        if (is_umulsi3_highpart_reading(step_pat, r0)) {
          saw_umul_use = true;
        } else {
          bad_use = true;
          stopped = true;
          return;
        }
      }
      if ((es.defs & rm) != 0 || (es.is_call && is_call_clobbered_gpr(r0))) {
        stopped = true;
      }
    };
    for (size_t k = i + 2; k < insns->size() && !stopped; ++k) {
      const RtlExpr& kp = (*insns)[k].pattern;
      if (kp.op == RtlOp::kSequence && kp.children.size() == 2) {
        auto sub_head = RtlPatternAndNotes::FromSequenceSubInsn(kp.children[0]);
        auto sub_slot = RtlPatternAndNotes::FromSequenceSubInsn(kp.children[1]);
        if (kp.children[0].op == RtlOp::kCallInsn) {
          // Calls execute the delay slot before transferring control and
          // clobbering call-used registers (`reorg.c:fill_simple_delay_slots`).
          if (sub_slot.ok()) inspect_step(sub_slot->pattern);
          if (!stopped && sub_head.ok()) {
            for (const RtlExpr& fu : sub_head->call_fusage) {
              if (fu.ContainsReg(r0)) {
                bad_use = true;
                stopped = true;
                break;
              }
            }
            if (!stopped) inspect_step(sub_head->pattern);
          }
          continue;
        }
        // Branches evaluate their condition before executing the delay slot
        // (`reorg.c:fill_simple_delay_slots`), so a branch reading `r0` before
        // the delay slot clobbers `r0` is a non-umul use of `r0`.
        if (sub_head.ok()) inspect_step(sub_head->pattern);
        if (!stopped && sub_slot.ok()) inspect_step(sub_slot->pattern);
        break;
      }
      inspect_step(kp);
    }
    if (!saw_umul_use || bad_use) {
      continue;
    }

    RtlExpr cd;
    cd.op = RtlOp::kConstDouble;
    cd.mode = RtlMachineMode::kNone;
    cd.children = {RtlExpr::MakeCc0()};
    cd.int_val = combined;
    cd.int_val_high = 0;
    RtlPatternAndNotes merged;
    merged.pattern = RtlExpr::MakeSet(RtlExpr::MakeReg(RtlMachineMode::kSi, r0), std::move(cd));
    (*insns)[i] = std::move(merged);
    insns->erase(insns->begin() + static_cast<ptrdiff_t>(i + 1));
    folded = true;
  }
  return folded;
}

bool FoldFinalScanMultiInsnTemplates(RtlControlFlowGraph* cfg, const CompilationProfile& profile) {
  if (cfg == nullptr || cfg->rpo_blocks.empty()) {
    return false;
  }
  const ParsedCompilerFlags flags = ParseCompilationProfileFlags(profile);
  bool gp64 = false;
  bool fp64 = false;
  DetectMipsRegisterWidthFlags(*cfg, &profile, &gp64, &fp64);

  std::vector<std::vector<RtlPatternAndNotes>> parsed_blocks(cfg->rpo_blocks.size());
  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    parsed_blocks[b].reserve(cfg->rpo_blocks[b].instructions.size());
    for (size_t i = 0; i < cfg->rpo_blocks[b].instructions.size(); ++i) {
      auto parsed = ParsePatternAndNotes(cfg->rpo_blocks[b].instructions[i]);
      if (!parsed.ok()) {
        return false;
      }
      if (i < cfg->rpo_blocks[b].rtl_insns.size() &&
          cfg->rpo_blocks[b].rtl_insns[i].has_explicit_call_fusage &&
          !parsed->has_explicit_call_fusage) {
        parsed->has_explicit_call_fusage = true;
        parsed->call_fusage = cfg->rpo_blocks[b].rtl_insns[i].call_fusage;
      }
      parsed_blocks[b].push_back(std::move(*parsed));
    }
  }
  std::optional<RtlPatternAndNotes> epilogue_delay_pn;
  if (cfg->sideband.epilogue_delay_pattern.has_value() &&
      !cfg->sideband.epilogue_delay_pattern->empty()) {
    auto parsed = ParsePatternAndNotes(*cfg->sideband.epilogue_delay_pattern);
    if (!parsed.ok()) {
      return false;
    }
    epilogue_delay_pn = std::move(*parsed);
  }

  bool folded_any = false;
  absl::btree_set<int> compare_di_pairs;
  absl::btree_set<int> existing_di_regs;
  bool has_di_witness = false;
  if (!gp64) {
    const std::vector<MipsHardRegSet> scratch_live_in = ComputeHardRegLiveInFromParsedBlocks(
        *cfg, parsed_blocks, /*gp64=*/false, fp64, /*include_call_arg_uses=*/false);
    for (size_t b = 0; b < parsed_blocks.size(); ++b) {
      if (TryFoldGp32DiMultiInsnIdiomsInBlock(*cfg, b, /*mark_newly_folded_sentinel=*/false,
                                              &parsed_blocks[b],
                                              /*compute_live_in_when_sideband_empty=*/
                                              flags.opt_level <= 0,
                                              /*require_explicit_di_subreg=*/false,
                                              /*out_folded_bare_si=*/nullptr, &scratch_live_in)) {
        folded_any = true;
      }
    }
    CollectCompareDiamondDiPairs(parsed_blocks, &compare_di_pairs);
    bool has_any_di = false;
    CollectExistingDiEvenRegs(parsed_blocks, &existing_di_regs, &has_any_di);
    has_di_witness = has_any_di || !compare_di_pairs.empty();
  }

  const MipsMovstrsiFoldOptions movstrsi_opts{
      .gp64 = gp64,
      .fp64 = fp64,
      .has_di_witness = has_di_witness,
      .skip_unfilled_dbr_jump_tail = flags.flag_delayed_branch,
      .allow_delay_slot_split_movstrsi = (flags.opt_level > 0),
      .mark_newly_folded_sentinel = false,
      .compute_live_in_when_sideband_empty = (flags.opt_level <= 0),
      .allow_speculative_call_arg_clobber = true,
      .allow_constant_addr_movstrsi = (flags.opt_level > 0),
  };
  for (size_t b = 0; b < parsed_blocks.size(); ++b) {
    std::optional<RtlPatternAndNotes>* ep_ptr =
        (b + 1 == parsed_blocks.size()) ? &epilogue_delay_pn : nullptr;
    if (TryFoldMovstrsiBlockMovesInBlock(*cfg, b, movstrsi_opts, &parsed_blocks[b], ep_ptr)) {
      folded_any = true;
    }
  }

  if (!gp64) {
    const int frame_size = DetectStackFrameSize(*cfg);
    if (has_di_witness) {
      const MipsWitnessedDiFoldOptions witnessed_opts{
          .allow_noncontiguous_reg_move = false,
          .mark_newly_folded_sentinel = false,
      };
      if (TryFoldGp32DiWitnessedIdioms(*cfg, frame_size, compare_di_pairs, existing_di_regs,
                                       witnessed_opts, &parsed_blocks)) {
        folded_any = true;
      }
    }
    if (!fp64 &&
        TryFoldGp32DfInGprPairMoves(*cfg, frame_size, compare_di_pairs, existing_di_regs,
                                    /*mark_newly_folded_sentinel=*/false, &parsed_blocks)) {
      folded_any = true;
    }
    for (size_t b = 0; b < parsed_blocks.size(); ++b) {
      if (TryFoldUmulsi3HighpartConstDoubleInBlock(cfg->sideband.frame_pointer_needed,
                                                   &parsed_blocks[b])) {
        folded_any = true;
      }
    }
  }

  if (!folded_any) {
    return false;
  }

  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    cfg->rpo_blocks[b].instructions.clear();
    cfg->rpo_blocks[b].instructions.reserve(parsed_blocks[b].size());
    for (const auto& pn : parsed_blocks[b]) {
      cfg->rpo_blocks[b].instructions.push_back(FormatGccPrintRtlPatternAndNotes(
          pn.pattern, pn.reg_notes, pn.bracketed_notes, /*call_fusage=*/{}));
    }
    cfg->rpo_blocks[b].SyncRtlInsnsFromInstructions();
    for (size_t i = 0; i < cfg->rpo_blocks[b].rtl_insns.size() && i < parsed_blocks[b].size();
         ++i) {
      if (parsed_blocks[b][i].has_explicit_call_fusage &&
          !cfg->rpo_blocks[b].rtl_insns[i].has_explicit_call_fusage) {
        cfg->rpo_blocks[b].rtl_insns[i].has_explicit_call_fusage = true;
        cfg->rpo_blocks[b].rtl_insns[i].call_fusage = parsed_blocks[b][i].call_fusage;
      }
    }
  }
  if (epilogue_delay_pn.has_value()) {
    cfg->sideband.epilogue_delay_pattern =
        FormatGccPrintRtlPatternAndNotes(epilogue_delay_pn->pattern, epilogue_delay_pn->reg_notes,
                                         epilogue_delay_pn->bracketed_notes, /*call_fusage=*/{});
  }
  return true;
}

void StripRegDeadAndUnusedNotesOnCfg(RtlControlFlowGraph* cfg) {
  auto strip_notes = [](std::vector<RtlRegNote>* notes) -> bool {
    const size_t before = notes->size();
    notes->erase(std::remove_if(notes->begin(), notes->end(),
                                [](const RtlRegNote& n) {
                                  return n.kind == RtlMachineMode::kRegDead ||
                                         n.kind == RtlMachineMode::kRegUnused;
                                }),
                 notes->end());
    return notes->size() != before;
  };
  auto strip_str = [&](std::string* s) -> bool {
    auto p = ParsePatternAndNotes(*s);
    if (!p.ok() || p->pattern.op == RtlOp::kUse) {
      return false;
    }
    bool changed = strip_notes(&p->reg_notes);
    if (p->pattern.op == RtlOp::kSequence && p->pattern.children.size() == 2) {
      auto sub0 = RtlPatternAndNotes::FromSequenceSubInsn(p->pattern.children[0]);
      auto sub1 = RtlPatternAndNotes::FromSequenceSubInsn(p->pattern.children[1]);
      if (sub0.ok() && sub1.ok()) {
        const bool c0 = strip_notes(&sub0->reg_notes);
        const bool c1 = strip_notes(&sub1->reg_notes);
        if (c0 || c1) {
          p->pattern = RtlExpr::MakeSequence({
              RtlExpr::MakeInsnWrapper(p->pattern.children[0].op, p->pattern.children[0].flags,
                                       *sub0),
              RtlExpr::MakeInsnWrapper(p->pattern.children[1].op, p->pattern.children[1].flags,
                                       *sub1),
          });
          changed = true;
        }
      }
    }
    if (changed) {
      *s = p->ToGccPrintRtlString();
    }
    return changed;
  };
  if (cfg->sideband.epilogue_delay_pattern.has_value() &&
      !cfg->sideband.epilogue_delay_pattern->empty()) {
    strip_str(&*cfg->sideband.epilogue_delay_pattern);
  }
  for (auto& blk : cfg->rpo_blocks) {
    bool blk_changed = false;
    for (std::string& s : blk.instructions) {
      if (strip_str(&s)) {
        blk_changed = true;
      }
    }
    if (blk_changed) {
      blk.SyncRtlInsnsFromInstructions();
    }
  }
}

bool IsGccSynthesizedLibcallSymbol(std::string_view sym, bool is_void_call) {
  if (sym == "bcopy" || sym == "__gcc_bcmp" || sym == "cacheflush") {
    return true;
  }
  if (is_void_call && sym == "memcpy") {
    return true;
  }
  static constexpr std::string_view kLibcallPrefixes[] = {
      "__add",    "__sub",  "__mul",    "__div",   "__udiv", "__mod",      "__umod",
      "__ftrunc", "__and",  "__ior",    "__xor",   "__ashl", "__ashr",     "__lshr",
      "__min",    "__max",  "__umin",   "__umax",  "__neg",  "__one_cmpl", "__ffs",
      "__cmp",    "__ucmp", "__extend", "__trunc", "__eq",   "__ne",       "__gt",
      "__ge",     "__lt",   "__le",     "__float", "__fix",
  };
  for (std::string_view pfx : kLibcallPrefixes) {
    if (absl::StartsWith(sym, pfx) && sym.size() > pfx.size()) {
      const char tail = sym.back();
      if (tail == '2' || tail == '3' || tail == '4' || tail == 'i' || tail == 'f') {
        return true;
      }
    }
  }
  return false;
}

int DetectNonRegFrameSizeForCalls(const RtlControlFlowGraph& cfg,
                                  const std::vector<std::vector<RtlPatternAndNotes>>& blocks) {
  const int sideband_sum = cfg.sideband.outgoing_args_size + cfg.sideband.frame_size_bytes;
  if (sideband_sum > 0) {
    return sideband_sum;
  }
  const int tsize = DetectStackFrameSize(cfg);
  if (tsize <= 0) {
    return 0;
  }
  int min_save_off = tsize;
  for (const auto& pn : blocks[0]) {
    const RtlExpr& pat = pn.pattern;
    int breg = -1;
    int64_t off = 0;
    if (pat.IsSet() && pat.SetDest().IsMem() && pat.SetDest().children.size() == 1 &&
        pat.SetSrc().IsReg() && ExtractBasePlusConstAddr(pat.SetDest().children[0], &breg, &off) &&
        breg == 29 && off >= 0 && off < tsize) {
      const int sr = pat.SetSrc().RegNo();
      if (IsSavedGprOrRaRegno(sr) || (sr >= 52 && sr <= 63)) {
        min_save_off = std::min(min_save_off, static_cast<int>(off));
      }
    }
  }
  return min_save_off;
}

std::vector<bool> CollectLocalStackBytesForOutgoingArgs(
    const RtlControlFlowGraph& cfg, const std::vector<std::vector<RtlPatternAndNotes>>& blocks,
    int non_reg_size, int min_reg_parm_bytes, bool gp64, bool fp64) {
  std::vector<bool> is_local_byte(static_cast<size_t>(std::max(0, non_reg_size)), false);
  if (non_reg_size <= min_reg_parm_bytes) {
    return is_local_byte;
  }
  auto mark_local = [&](int64_t off, int bytes) {
    for (int k = 0; k < bytes; ++k) {
      const int64_t idx = off + k;
      if (idx >= 0 && idx < non_reg_size) {
        is_local_byte[static_cast<size_t>(idx)] = true;
      }
    }
  };

  // Identify which blocks can reach at least one `CALL` along CFG edges.
  const size_t nb = blocks.size();
  std::vector<std::vector<size_t>> preds(nb);
  std::vector<bool> block_reaches_call(nb, false);
  std::queue<size_t> q;
  for (size_t b = 0; b < nb; ++b) {
    for (size_t s : cfg.rpo_blocks[b].successors) {
      if (s < nb) {
        preds[s].push_back(b);
      }
    }
    for (const auto& pn : blocks[b]) {
      if (ExprContainsCall(pn.pattern)) {
        block_reaches_call[b] = true;
        q.push(b);
        break;
      }
    }
  }
  while (!q.empty()) {
    const size_t cur = q.front();
    q.pop();
    for (size_t p : preds[cur]) {
      if (!block_reaches_call[p]) {
        block_reaches_call[p] = true;
        q.push(p);
      }
    }
  }

  auto check_single_pat_locals = [&](const RtlExpr& pat, bool after_last_call_without_succ_call,
                                     std::array<int, 32>* sp_ptr_off) {
    int movstr_dst = -1;
    int64_t movstr_dst_off = 0;
    int movstr_src = -1;
    int64_t movstr_src_off = 0;
    int movstr_bytes = 0;
    if (ExtractMovstrsiAddrsAndBytes(pat, &movstr_dst, &movstr_dst_off, &movstr_src,
                                     &movstr_src_off, &movstr_bytes)) {
      const bool src_is_fp = cfg.sideband.frame_pointer_needed && movstr_src == 30;
      if ((movstr_src == 29 || src_is_fp) && movstr_src_off >= min_reg_parm_bytes &&
          movstr_src_off < non_reg_size) {
        mark_local(movstr_src_off, movstr_bytes);
      } else if (movstr_src >= 1 && movstr_src < 32 &&
                 (*sp_ptr_off)[movstr_src] >= min_reg_parm_bytes) {
        const int64_t eff_src = (*sp_ptr_off)[movstr_src] + movstr_src_off;
        if (eff_src >= min_reg_parm_bytes && eff_src < non_reg_size) {
          mark_local(eff_src, non_reg_size - static_cast<int>(eff_src));
        }
      }
      const bool dst_is_fp = cfg.sideband.frame_pointer_needed && movstr_dst == 30;
      if ((movstr_dst == 29 || dst_is_fp) && (dst_is_fp || after_last_call_without_succ_call) &&
          movstr_dst_off >= min_reg_parm_bytes && movstr_dst_off < non_reg_size) {
        mark_local(movstr_dst_off, movstr_bytes);
      } else if (movstr_dst >= 1 && movstr_dst < 32 &&
                 (*sp_ptr_off)[movstr_dst] >= min_reg_parm_bytes &&
                 after_last_call_without_succ_call) {
        const int64_t eff_dst = (*sp_ptr_off)[movstr_dst] + movstr_dst_off;
        if (eff_dst >= min_reg_parm_bytes && eff_dst < non_reg_size) {
          mark_local(eff_dst, movstr_bytes);
        }
      }
      for (size_t c = 1; c <= 4; ++c) {
        if (pat.children[c].op == RtlOp::kClobber && !pat.children[c].children.empty() &&
            pat.children[c].children[0].IsReg()) {
          const int cr = pat.children[c].children[0].RegNo();
          if (cr >= 1 && cr < 32) {
            (*sp_ptr_off)[cr] = -1;
          }
        }
      }
      return;
    }

    int dreg = -1;
    int breg = -1;
    int64_t off = 0;
    if (pat.IsSet() && IsPlainSiGpr(pat.SetDest(), &dreg) &&
        ExtractBasePlusConstAddr(pat.SetSrc(), &breg, &off) && off != 0) {
      if (cfg.sideband.frame_pointer_needed && breg == 30 && off >= min_reg_parm_bytes &&
          off < non_reg_size) {
        mark_local(off, non_reg_size - static_cast<int>(off));
        (*sp_ptr_off)[dreg] = -1;
        return;
      }
      if (breg == 29 && dreg != 29 && (!cfg.sideband.frame_pointer_needed || dreg != 30) &&
          off >= min_reg_parm_bytes && off < non_reg_size) {
        (*sp_ptr_off)[dreg] = static_cast<int>(off);
        return;
      }
    }

    MipsHardRegSet defs, uses;
    CollectHardRegDefsAndUses(pat, gp64, fp64, &defs, &uses);
    if (ExprContainsCall(pat)) {
      for (int ar = 4; ar <= 7; ++ar) {
        if ((*sp_ptr_off)[ar] >= min_reg_parm_bytes) {
          mark_local((*sp_ptr_off)[ar], non_reg_size - (*sp_ptr_off)[ar]);
        }
      }
      static constexpr int kCallClobberedGprs[] = {
          1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 31,
      };
      for (int cr : kCallClobberedGprs) {
        (*sp_ptr_off)[cr] = -1;
      }
    }
    for (int r = 1; r < 32; ++r) {
      if (uses.Test(r) && (*sp_ptr_off)[r] >= min_reg_parm_bytes) {
        mark_local((*sp_ptr_off)[r], non_reg_size - (*sp_ptr_off)[r]);
      }
    }

    auto mark_mem_reads = [&](const RtlExpr& sub) {
      sub.Visit([&](const RtlExpr& n) {
        if (n.IsMem() && n.children.size() == 1) {
          int lb = -1;
          int64_t loff = 0;
          const int lsz = std::max(1, ModeAccessByteSize(n.mode));
          if (ExtractBasePlusConstAddr(n.children[0], &lb, &loff) &&
              (lb == 29 || (cfg.sideband.frame_pointer_needed && lb == 30)) &&
              loff >= min_reg_parm_bytes && loff < non_reg_size) {
            mark_local(loff, lsz);
          }
        }
      });
    };
    auto inspect_stmt_mems = [&](const RtlExpr& stmt) {
      if (stmt.IsSet() && stmt.SetDest().IsMem() && stmt.SetDest().children.size() == 1) {
        int mb = -1;
        int64_t moff = 0;
        const int sz = ModeAccessByteSize(stmt.SetDest().mode);
        if (sz > 0 && ExtractBasePlusConstAddr(stmt.SetDest().children[0], &mb, &moff)) {
          const bool is_fp = cfg.sideband.frame_pointer_needed && mb == 30;
          if ((is_fp || stmt.SetDest().flags.volatil || after_last_call_without_succ_call) &&
              (mb == 29 || is_fp) && moff >= min_reg_parm_bytes && moff < non_reg_size) {
            mark_local(moff, sz);
          }
        }
        mark_mem_reads(stmt.SetSrc());
        return;
      }
      mark_mem_reads(stmt);
    };
    if (pat.IsParallel()) {
      for (const RtlExpr& el : pat.children) {
        inspect_stmt_mems(el);
      }
    } else {
      inspect_stmt_mems(pat);
    }

    for (int r = 1; r < 32; ++r) {
      if (defs.Test(r)) {
        (*sp_ptr_off)[r] = -1;
      }
    }
  };

  for (size_t b = 0; b < nb; ++b) {
    bool succ_reaches_call = false;
    for (size_t s : cfg.rpo_blocks[b].successors) {
      if (s < nb && block_reaches_call[s]) {
        succ_reaches_call = true;
        break;
      }
    }
    size_t last_call_idx = blocks[b].size();
    for (size_t i = 0; i < blocks[b].size(); ++i) {
      if (ExprContainsCall(blocks[b][i].pattern)) {
        last_call_idx = i;
      }
    }
    std::array<int, 32> sp_ptr_off;
    sp_ptr_off.fill(-1);
    for (size_t i = 0; i < blocks[b].size(); ++i) {
      const bool cannot_reach_call =
          !block_reaches_call[b] ||
          (!succ_reaches_call && (last_call_idx == blocks[b].size() || i > last_call_idx));
      const RtlExpr& pat = blocks[b][i].pattern;
      if (IsValidTwoSlotSequence(pat)) {
        const bool is_call_seq =
            pat.children[0].op == RtlOp::kCallInsn || ExprContainsCall(pat.children[0].children[0]);
        if (is_call_seq) {
          check_single_pat_locals(pat.children[1].children[0], false, &sp_ptr_off);
          check_single_pat_locals(pat.children[0].children[0], false, &sp_ptr_off);
        } else {
          check_single_pat_locals(pat.children[0].children[0], cannot_reach_call, &sp_ptr_off);
          check_single_pat_locals(pat.children[1].children[0], cannot_reach_call, &sp_ptr_off);
        }
      } else {
        check_single_pat_locals(pat, cannot_reach_call, &sp_ptr_off);
      }
    }
    for (int r = 1; r < 32; ++r) {
      if (sp_ptr_off[r] >= min_reg_parm_bytes) {
        bool live_in_succ = false;
        for (size_t s : cfg.rpo_blocks[b].successors) {
          auto it = cfg.sideband.basic_block_live_at_start.find(static_cast<int>(s));
          if (it != cfg.sideband.basic_block_live_at_start.end() && it->second.contains(r)) {
            live_in_succ = true;
            break;
          }
        }
        if (live_in_succ) {
          mark_local(sp_ptr_off[r], non_reg_size - sp_ptr_off[r]);
        }
      }
    }
  }
  return is_local_byte;
}

RtlExpr* FindMutableCallNode(RtlExpr* pat, bool* out_is_void_call) {
  *out_is_void_call = false;
  if (pat->op == RtlOp::kCall) {
    *out_is_void_call = true;
    return pat;
  }
  if (pat->IsSet() && pat->MutableSetSrc().op == RtlOp::kCall) {
    return &pat->MutableSetSrc();
  }
  if (pat->IsParallel() && !pat->children.empty()) {
    if (pat->children[0].op == RtlOp::kCall) {
      *out_is_void_call = true;
      return &pat->children[0];
    }
    if (pat->children[0].IsSet() && pat->children[0].MutableSetSrc().op == RtlOp::kCall) {
      return &pat->children[0].MutableSetSrc();
    }
  }
  return nullptr;
}

void UpgradeSingleCallArgBytes(RtlExpr* call_pat, int cur_end, bool gp64, int non_reg_size,
                               bool apply_rewrite, int* max_call_bytes_seen, bool* block_mutated) {
  bool is_void = false;
  RtlExpr* call_node = FindMutableCallNode(call_pat, &is_void);
  if (call_node == nullptr || call_node->children.size() < 2 ||
      !call_node->children[1].IsConstInt()) {
    return;
  }
  std::string_view callee_sym;
  if (call_node->children[0].IsMem() && !call_node->children[0].children.empty() &&
      call_node->children[0].children[0].op == RtlOp::kSymbolRef) {
    callee_sym = call_node->children[0].children[0].str_val;
  }
  const bool is_libcall = !callee_sym.empty() && IsGccSynthesizedLibcallSymbol(callee_sym, is_void);
  const int call_bytes = ComputeMipsOutgoingArgsBytes(cur_end, gp64, non_reg_size);
  if (max_call_bytes_seen != nullptr) {
    *max_call_bytes_seen = std::max(*max_call_bytes_seen, call_bytes);
  }
  if (apply_rewrite && !is_libcall && call_node->children[1].int_val == 0) {
    call_node->children[1].int_val = call_bytes;
    if (block_mutated != nullptr) {
      *block_mutated = true;
    }
  }
}

void UpgradeCallOutgoingArgBytes(RtlControlFlowGraph* cfg, const CompilationProfile& profile) {
  if (cfg == nullptr || cfg->rpo_blocks.empty()) {
    return;
  }
  bool gp64 = false;
  bool fp64 = false;
  DetectMipsRegisterWidthFlags(*cfg, &profile, &gp64, &fp64);
  const int min_reg_parm_bytes = gp64 ? 32 : 16;

  std::vector<std::vector<RtlPatternAndNotes>> blocks(cfg->rpo_blocks.size());
  bool any_call = false;
  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    blocks[b].reserve(cfg->rpo_blocks[b].instructions.size());
    for (const std::string& s : cfg->rpo_blocks[b].instructions) {
      auto p = ParsePatternAndNotes(s);
      if (!p.ok()) {
        return;
      }
      if (ExprContainsCall(p->pattern)) {
        any_call = true;
      }
      blocks[b].push_back(std::move(*p));
    }
  }
  if (!any_call) {
    return;
  }

  const int non_reg_size = DetectNonRegFrameSizeForCalls(*cfg, blocks);
  const std::vector<bool> is_local_byte = CollectLocalStackBytesForOutgoingArgs(
      *cfg, blocks, non_reg_size, min_reg_parm_bytes, gp64, fp64);

  auto record_arg_store_end = [&](const RtlExpr& pat, std::array<int, 32>* sp_ptr_off,
                                  int* cur_end) {
    if (non_reg_size <= min_reg_parm_bytes) {
      return;
    }
    int movstr_dst = -1;
    int64_t movstr_dst_off = 0;
    int movstr_src = -1;
    int64_t movstr_src_off = 0;
    int movstr_bytes = 0;
    if (ExtractMovstrsiAddrsAndBytes(pat, &movstr_dst, &movstr_dst_off, &movstr_src,
                                     &movstr_src_off, &movstr_bytes)) {
      int64_t start = -1;
      if (movstr_dst == 29) {
        start = movstr_dst_off;
      } else if (movstr_dst >= 1 && movstr_dst < 32 &&
                 (*sp_ptr_off)[movstr_dst] >= min_reg_parm_bytes) {
        start = (*sp_ptr_off)[movstr_dst] + movstr_dst_off;
      }
      if (start >= min_reg_parm_bytes && start + movstr_bytes <= non_reg_size) {
        bool overlaps_local = false;
        for (int k = 0; k < movstr_bytes; ++k) {
          if (is_local_byte[static_cast<size_t>(start + k)]) {
            overlaps_local = true;
            break;
          }
        }
        if (!overlaps_local) {
          *cur_end = std::max(*cur_end, static_cast<int>(start) + movstr_bytes);
        }
      }
      for (size_t c = 1; c <= 4; ++c) {
        if (pat.children[c].op == RtlOp::kClobber && !pat.children[c].children.empty() &&
            pat.children[c].children[0].IsReg()) {
          const int cr = pat.children[c].children[0].RegNo();
          if (cr >= 1 && cr < 32) {
            (*sp_ptr_off)[cr] = -1;
          }
        }
      }
      return;
    }

    int dreg = -1;
    int breg = -1;
    int64_t off = 0;
    if (pat.IsSet() && IsPlainSiGpr(pat.SetDest(), &dreg) &&
        ExtractBasePlusConstAddr(pat.SetSrc(), &breg, &off) && breg == 29 && dreg != 29 &&
        (!cfg->sideband.frame_pointer_needed || dreg != 30) && off >= min_reg_parm_bytes &&
        off < non_reg_size) {
      (*sp_ptr_off)[dreg] = static_cast<int>(off);
      return;
    }

    auto check_store = [&](const RtlExpr& stmt) {
      if (!stmt.IsSet() || !stmt.SetDest().IsMem() || stmt.SetDest().flags.volatil ||
          stmt.SetDest().children.size() != 1) {
        return;
      }
      int mb = -1;
      int64_t moff = 0;
      const int sz = ModeAccessByteSize(stmt.SetDest().mode);
      if (sz > 0 && ExtractBasePlusConstAddr(stmt.SetDest().children[0], &mb, &moff) && mb == 29 &&
          moff >= min_reg_parm_bytes && moff + sz <= non_reg_size) {
        bool overlaps_local = false;
        for (int k = 0; k < sz; ++k) {
          if (is_local_byte[static_cast<size_t>(moff + k)]) {
            overlaps_local = true;
            break;
          }
        }
        if (!overlaps_local) {
          *cur_end = std::max(*cur_end, static_cast<int>(moff) + sz);
        }
      }
    };
    if (pat.IsParallel()) {
      for (const RtlExpr& el : pat.children) {
        check_store(el);
      }
    } else {
      check_store(pat);
    }

    MipsHardRegSet defs, uses;
    CollectHardRegDefsAndUses(pat, gp64, fp64, &defs, &uses);
    for (int r = 1; r < 32; ++r) {
      if (defs.Test(r)) {
        (*sp_ptr_off)[r] = -1;
      }
    }
  };

  // Fixed-point forward propagation of `in_arg_end[b]` across basic blocks.
  const size_t nb = blocks.size();
  std::vector<int> in_arg_end(nb, 0);
  auto simulate_block = [&](size_t b, int start_end, bool apply_rewrite, int* max_call_bytes_seen,
                            bool* block_mutated) -> int {
    int cur_end = start_end;
    std::array<int, 32> sp_ptr_off;
    sp_ptr_off.fill(-1);
    for (size_t i = 0; i < blocks[b].size(); ++i) {
      RtlExpr& pat = blocks[b][i].pattern;
      if (IsValidTwoSlotSequence(pat)) {
        const bool is_call_seq =
            pat.children[0].op == RtlOp::kCallInsn || ExprContainsCall(pat.children[0].children[0]);
        if (is_call_seq) {
          record_arg_store_end(pat.children[1].children[0], &sp_ptr_off, &cur_end);
          UpgradeSingleCallArgBytes(&pat.children[0].children[0], cur_end, gp64, non_reg_size,
                                    apply_rewrite, max_call_bytes_seen, block_mutated);
          cur_end = 0;
          sp_ptr_off.fill(-1);
        } else {
          record_arg_store_end(pat.children[0].children[0], &sp_ptr_off, &cur_end);
          record_arg_store_end(pat.children[1].children[0], &sp_ptr_off, &cur_end);
        }
        continue;
      }
      if (ExprContainsCall(pat)) {
        UpgradeSingleCallArgBytes(&pat, cur_end, gp64, non_reg_size, apply_rewrite,
                                  max_call_bytes_seen, block_mutated);
        cur_end = 0;
        sp_ptr_off.fill(-1);
        continue;
      }
      record_arg_store_end(pat, &sp_ptr_off, &cur_end);
    }
    return cur_end;
  };

  bool prop_changed = true;
  while (prop_changed) {
    prop_changed = false;
    for (size_t b = 0; b < nb; ++b) {
      const int out_end =
          simulate_block(b, in_arg_end[b], /*apply_rewrite=*/false, nullptr, nullptr);
      for (size_t s : cfg->rpo_blocks[b].successors) {
        if (s < nb && out_end > in_arg_end[s]) {
          in_arg_end[s] = out_end;
          prop_changed = true;
        }
      }
    }
  }

  int max_call_bytes_seen = 0;
  for (size_t b = 0; b < nb; ++b) {
    bool block_mutated = false;
    simulate_block(b, in_arg_end[b], /*apply_rewrite=*/true, &max_call_bytes_seen, &block_mutated);
    if (block_mutated) {
      for (size_t i = 0; i < blocks[b].size(); ++i) {
        cfg->rpo_blocks[b].instructions[i] = blocks[b][i].ToGccPrintRtlString();
      }
      cfg->rpo_blocks[b].SyncRtlInsnsFromInstructions();
    }
  }

  if (non_reg_size >= min_reg_parm_bytes &&
      max_call_bytes_seen > cfg->sideband.outgoing_args_size &&
      cfg->sideband.outgoing_args_size + cfg->sideband.frame_size_bytes == non_reg_size) {
    SplitMipsNonRegFrameSize(non_reg_size, max_call_bytes_seen, gp64,
                             &cfg->sideband.outgoing_args_size, &cfg->sideband.frame_size_bytes);
  }
}

bool TryParseZeroPairBeforeUnfilledJump(absl::Span<const std::string> asm_lines, size_t i,
                                        std::string* out_pat) {
  if (i + 2 >= asm_lines.size()) {
    return false;
  }
  auto parse_zero_clear_dest = [](std::string_view ln) -> int {
    if (absl::StartsWith(ln, "move\t") || absl::StartsWith(ln, "move ")) {
      const auto ops = SplitOperands(ln.substr(4));
      if (ops.size() == 2 && ParseGprNumber(ops[1]) == 0) {
        return ParseGprNumber(ops[0]);
      }
    } else if (absl::StartsWith(ln, "addu\t") || absl::StartsWith(ln, "addu ") ||
               absl::StartsWith(ln, "or\t") || absl::StartsWith(ln, "or ")) {
      const size_t sp = ln.find_first_of(" \t");
      const auto ops = SplitOperands(ln.substr(sp));
      if (ops.size() == 3 && ParseGprNumber(ops[1]) == 0 && ParseGprNumber(ops[2]) == 0) {
        return ParseGprNumber(ops[0]);
      }
    }
    return -1;
  };
  const int rd0 = parse_zero_clear_dest(asm_lines[i]);
  const int rd1 = parse_zero_clear_dest(asm_lines[i + 1]);
  if (rd0 < 2 || (rd0 % 2) != 0 || rd1 != rd0 + 1) {
    return false;
  }
  const std::string_view jln = asm_lines[i + 2];
  bool unfilled_jump = absl::StartsWith(jln, "j\t") || absl::StartsWith(jln, "j ") ||
                       absl::StartsWith(jln, "b\t") || absl::StartsWith(jln, "b ");
  if (!unfilled_jump && (jln == ".set\tnoreorder" || jln == ".set noreorder")) {
    size_t k = i + 3;
    if (k < asm_lines.size() &&
        (asm_lines[k] == ".set\tnomacro" || asm_lines[k] == ".set nomacro")) {
      ++k;
    }
    if (k + 1 < asm_lines.size() &&
        (absl::StartsWith(asm_lines[k], "j\t") || absl::StartsWith(asm_lines[k], "j ") ||
         absl::StartsWith(asm_lines[k], "b\t") || absl::StartsWith(asm_lines[k], "b ")) &&
        asm_lines[k + 1] == "nop") {
      unfilled_jump = true;
    }
  }
  if (!unfilled_jump) {
    return false;
  }
  *out_pat = absl::StrFormat("(set %s (const_int 0))", FormatGprRtl(rd0, "DI"));
  return true;
}

bool TryParseMips1DiShiftSpan(absl::Span<const std::string> asm_lines,
                              absl::Span<const Stage0ResolvedJumpTable> jump_tables, size_t* idx,
                              std::string* out_pat) {
  const size_t i = *idx;
  const std::string& line = asm_lines[i];
  if ((!absl::StartsWith(line, "sll\t") && !absl::StartsWith(line, "sll ")) ||
      !absl::EndsWith(line, ",26") || i + 13 >= asm_lines.size()) {
    return false;
  }
  const size_t bgez_idx =
      (asm_lines[i + 1] == ".set\tnoreorder" || asm_lines[i + 1] == ".set noreorder") ? (i + 2)
                                                                                      : (i + 1);
  if (bgez_idx >= asm_lines.size() || (!absl::StartsWith(asm_lines[bgez_idx], "bgez\t") &&
                                       !absl::StartsWith(asm_lines[bgez_idx], "bgez "))) {
    return false;
  }
  auto strip_lbl_prefix = [](std::string_view s) {
    if (absl::StartsWith(s, "$L") || absl::StartsWith(s, ".L")) {
      s.remove_prefix(1);
    }
    return s;
  };
  auto label_ref_outside_span = [&](size_t span_begin, size_t span_end, std::string_view raw_lbl) {
    const std::string_view core_lbl = strip_lbl_prefix(raw_lbl);
    if (core_lbl.empty()) {
      return false;
    }
    for (const Stage0ResolvedJumpTable& jt : jump_tables) {
      for (const std::string& t : jt.target_labels) {
        if (strip_lbl_prefix(t) == core_lbl) {
          return true;
        }
      }
    }
    for (size_t k = 0; k < asm_lines.size(); ++k) {
      if (k >= span_begin && k <= span_end) {
        continue;
      }
      const std::string_view ln = asm_lines[k];
      if (absl::EndsWith(ln, ":")) {
        continue;
      }
      for (size_t pos = 0; (pos = ln.find(core_lbl, pos)) != std::string_view::npos;
           pos += core_lbl.size()) {
        if (pos == 0 || (ln[pos - 1] != '$' && ln[pos - 1] != '.')) {
          continue;
        }
        const size_t after = pos + core_lbl.size();
        if (after == ln.size() ||
            (!absl::ascii_isalnum(static_cast<unsigned char>(ln[after])) && ln[after] != '_')) {
          return true;
        }
      }
    }
    return false;
  };

  const size_t max_end = std::min<size_t>(asm_lines.size() - 1, i + 22);
  for (size_t end_idx = i + 13; end_idx <= max_end; ++end_idx) {
    if (!absl::EndsWith(asm_lines[end_idx], ":")) {
      continue;
    }
    const std::string cand = absl::StrJoin(asm_lines.subspan(i, end_idx - i + 1), "\n");
    std::string di_shift = InvertMips1DiShift(cand);
    if (di_shift.empty()) {
      continue;
    }
    if (asm_lines[end_idx] == "3:") {
      *out_pat = std::move(di_shift);
      *idx = end_idx;
      return true;
    }
    std::vector<std::string_view> span_labels;
    for (size_t k = i; k <= end_idx; ++k) {
      if (absl::EndsWith(asm_lines[k], ":")) {
        span_labels.emplace_back(asm_lines[k].data(), asm_lines[k].size() - 1);
      }
    }
    if (span_labels.size() == 3 && !label_ref_outside_span(i, end_idx, span_labels[0]) &&
        !label_ref_outside_span(i, end_idx, span_labels[1])) {
      *out_pat = std::move(di_shift);
      const bool c_ref_outside = label_ref_outside_span(i, end_idx, span_labels[2]);
      *idx = c_ref_outside ? (end_idx - 1) : end_idx;
      return true;
    }
  }
  return false;
}

bool ParseAsmLinesIntoStage0Blocks(absl::Span<const std::string> asm_lines,
                                   absl::Span<const Stage0ResolvedJumpTable> jump_tables, bool fp64,
                                   std::vector<RtlBasicBlock>* blocks,
                                   absl::btree_map<std::string, size_t>* label_to_block) {
  RtlBasicBlock cur_blk;
  cur_blk.id = 0;

  for (size_t i = 0; i < asm_lines.size(); ++i) {
    const std::string& line = asm_lines[i];
    if (line == ".set\treorder" || line == ".set reorder") {
      continue;
    }
    if (line == ".set\tnoreorder" || line == ".set noreorder") {
      if (i + 2 < asm_lines.size() && asm_lines[i + 1] == "nop" &&
          (asm_lines[i + 2] == ".set\treorder" || asm_lines[i + 2] == ".set reorder")) {
        const std::string pat = InvertFinalScanInsn(asm_lines[i + 1]);
        if (pat.empty()) {
          return false;
        }
        cur_blk.AddPatternOnly(pat);
        i += 2;
        continue;
      }
      if (i + 3 < asm_lines.size() &&
          (asm_lines[i + 3] == ".set\treorder" || asm_lines[i + 3] == ".set reorder")) {
        const std::string pat0 = InvertFinalScanInsn(asm_lines[i + 1]);
        const std::string pat1 = InvertFinalScanInsn(asm_lines[i + 2]);
        if (pat0.empty() || pat1.empty()) {
          return false;
        }
        auto parsed0 = ParsePatternAndNotes(pat0);
        auto parsed1 = ParsePatternAndNotes(pat1);
        if (!parsed0.ok() || !parsed1.ok()) {
          return false;
        }
        const bool is_call_seq = ExprContainsCall(parsed0->pattern);
        RtlExpr seq_first = is_call_seq
                                ? RtlExpr::MakeInsnWrapper(RtlOp::kCallInsn, {}, parsed0->pattern)
                            : parsed0->pattern.op == RtlOp::kJumpInsn
                                ? parsed0->pattern
                                : RtlExpr::MakeInsnWrapper(RtlOp::kJumpInsn, {}, parsed0->pattern);
        RtlFlags slot_flags;
        slot_flags.in_struct =
            (parsed0->pattern.op == RtlOp::kJumpInsn && parsed0->pattern.flags.unchanging);
        RtlExpr seq_second = RtlExpr::MakeInsnWrapper(RtlOp::kInsn, slot_flags, parsed1->pattern);
        RtlExpr seq_expr = RtlExpr::MakeSequence({std::move(seq_first), std::move(seq_second)});
        cur_blk.AddPatternOnly(seq_expr.ToGccPrintRtlString());
        i += 3;
        if (!is_call_seq && i + 1 < asm_lines.size() && !absl::EndsWith(asm_lines[i + 1], ":")) {
          blocks->push_back(std::move(cur_blk));
          cur_blk = RtlBasicBlock{};
          cur_blk.id = blocks->size();
        }
        continue;
      }
      return false;
    }

    if (absl::EndsWith(line, ":")) {
      std::string_view lbl(line.data(), line.size() - 1);
      if (absl::StartsWith(lbl, "$L")) {
        lbl.remove_prefix(1);
      }
      if (!cur_blk.instructions.empty() || cur_blk.has_label) {
        blocks->push_back(std::move(cur_blk));
        cur_blk = RtlBasicBlock{};
        cur_blk.id = blocks->size();
      }
      cur_blk.has_label = true;
      (*label_to_block)[std::string(lbl)] = cur_blk.id;
      continue;
    }

    std::string combined_line = line;
    std::string precomputed_pat;
    if (i + 1 < asm_lines.size() &&
        (absl::StartsWith(line, "mtc1\t") || absl::StartsWith(line, "mtc1 ") ||
         absl::StartsWith(line, "l.s\t") || absl::StartsWith(line, "l.s ")) &&
        (absl::StartsWith(asm_lines[i + 1], "cvt.s.w\t") ||
         absl::StartsWith(asm_lines[i + 1], "cvt.s.w ") ||
         absl::StartsWith(asm_lines[i + 1], "cvt.d.w\t") ||
         absl::StartsWith(asm_lines[i + 1], "cvt.d.w "))) {
      combined_line = absl::StrCat(line, "\n", asm_lines[i + 1]);
      ++i;
    } else if (i + 1 < asm_lines.size() &&
               (absl::StartsWith(line, "trunc.w.s\t") || absl::StartsWith(line, "trunc.w.s ") ||
                absl::StartsWith(line, "trunc.w.d\t") || absl::StartsWith(line, "trunc.w.d "))) {
      if (std::string trunc_w = InvertTwoLineTruncW(line, asm_lines[i + 1]); !trunc_w.empty()) {
        precomputed_pat = std::move(trunc_w);
        ++i;
      }
    } else if (!fp64 && i + 1 < asm_lines.size() &&
               (absl::StartsWith(line, "mtc1\t") || absl::StartsWith(line, "mtc1 ") ||
                absl::StartsWith(line, "mfc1\t") || absl::StartsWith(line, "mfc1 ")) &&
               (absl::StartsWith(asm_lines[i + 1], "mtc1\t") ||
                absl::StartsWith(asm_lines[i + 1], "mtc1 ") ||
                absl::StartsWith(asm_lines[i + 1], "mfc1\t") ||
                absl::StartsWith(asm_lines[i + 1], "mfc1 "))) {
      if (std::string df_xfer = InvertTwoLineDfTransfer(line, asm_lines[i + 1]); !df_xfer.empty()) {
        precomputed_pat = std::move(df_xfer);
        ++i;
      }
    } else if (i + 1 < asm_lines.size() &&
               (absl::StartsWith(line, "li\t") || absl::StartsWith(line, "li ")) &&
               (absl::StartsWith(asm_lines[i + 1], "li\t") ||
                absl::StartsWith(asm_lines[i + 1], "li "))) {
      if (std::string di_li =
              InvertTwoLineDiConstLoad(line, asm_lines[i + 1], /*require_nonneg_decimal=*/true);
          !di_li.empty()) {
        precomputed_pat = std::move(di_li);
        ++i;
      }
    } else if (TryParseZeroPairBeforeUnfilledJump(asm_lines, i, &precomputed_pat)) {
      ++i;
    } else if (TryParseMips1DiShiftSpan(asm_lines, jump_tables, &i, &precomputed_pat)) {
      // `*idx` already advanced by `TryParseMips1DiShiftSpan`.
    } else if (absl::StartsWith(line, "lwl\t") || absl::StartsWith(line, "lwl ")) {
      const size_t max_len = std::min<size_t>(16, asm_lines.size() - i);
      for (size_t len = max_len; len >= 3; --len) {
        const std::string cand = absl::StrJoin(asm_lines.subspan(i, len), "\n");
        if (!InvertFinalScanInsn(cand).empty()) {
          combined_line = cand;
          i += len - 1;
          break;
        }
      }
    }

    const std::string pat =
        !precomputed_pat.empty() ? std::move(precomputed_pat) : InvertFinalScanInsn(combined_line);
    if (pat.empty()) {
      return false;
    }
    auto parsed_pat = ParsePatternAndNotes(pat);
    if (!parsed_pat.ok()) {
      return false;
    }
    cur_blk.AddPatternOnly(pat);
    if (IsReturnOrJumpPattern(parsed_pat->pattern) && i + 1 < asm_lines.size() &&
        !absl::EndsWith(asm_lines[i + 1], ":")) {
      blocks->push_back(std::move(cur_blk));
      cur_blk = RtlBasicBlock{};
      cur_blk.id = blocks->size();
    }
  }

  if (!cur_blk.instructions.empty() || cur_blk.has_label || blocks->empty()) {
    blocks->push_back(std::move(cur_blk));
  }
  return true;
}

void ResolveBlockLabelsSuccessorsAndJumpTables(
    absl::Span<const Stage0ResolvedJumpTable> jump_tables,
    absl::Span<const Stage0ConstantPoolEntry> constant_pool,
    const absl::btree_map<std::string, size_t>& label_to_block, std::vector<RtlBasicBlock>* blocks,
    RtlSidebandState* sideband) {
  AttachReferencedConstantPoolEntries(*blocks, constant_pool, sideband);

  absl::btree_set<std::string> jt_tokens;
  for (const Stage0ResolvedJumpTable& jt : jump_tables) {
    if (!jt.table_label_token.empty()) {
      jt_tokens.insert(jt.table_label_token);
    }
  }

  absl::btree_set<std::string> pool_labels;
  for (const Stage0ConstantPoolEntry& cp : sideband->constant_pool) {
    pool_labels.insert(cp.label_name);
  }
  if (sideband->epilogue_delay_pattern.has_value()) {
    auto delay_parsed = ParsePatternAndNotes(*sideband->epilogue_delay_pattern);
    if (delay_parsed.ok()) {
      bool modified_delay = false;
      RewriteDataLabelRefsInAst(&delay_parsed->pattern, label_to_block, jt_tokens,
                                /*allow_direct_label_ref=*/true, &modified_delay);
      if (!pool_labels.empty()) {
        MarkConstantPoolRefsInAst(&delay_parsed->pattern, pool_labels, &modified_delay);
      }
      if (modified_delay) {
        sideband->epilogue_delay_pattern = delay_parsed->ToGccPrintRtlString();
      }
    }
  }

  for (size_t b = 0; b < blocks->size(); ++b) {
    bool modified_block = false;
    for (size_t insn_idx = 0; insn_idx < (*blocks)[b].instructions.size(); ++insn_idx) {
      auto parsed = ParsePatternAndNotes((*blocks)[b].instructions[insn_idx]);
      if (!parsed.ok()) {
        continue;
      }
      const RtlExpr* active_ctrl = UnwrapActiveControlPattern(parsed->pattern);
      const bool is_jump_or_branch_insn = IsReturnOrJumpPattern(*active_ctrl);
      const bool allow_direct =
          (insn_idx + 1 < (*blocks)[b].instructions.size()) || !is_jump_or_branch_insn;
      bool modified_insn = false;
      RewriteDataLabelRefsInAst(&parsed->pattern, label_to_block, jt_tokens, allow_direct,
                                &modified_insn);
      if (!pool_labels.empty()) {
        MarkConstantPoolRefsInAst(&parsed->pattern, pool_labels, &modified_insn);
      }
      if (modified_insn) {
        (*blocks)[b].instructions[insn_idx] = parsed->ToGccPrintRtlString();
        modified_block = true;
      }
    }
    if (modified_block) {
      (*blocks)[b].SyncRtlInsnsFromInstructions();
    }

    if ((*blocks)[b].instructions.empty()) {
      if (b + 1 < blocks->size()) {
        (*blocks)[b].successors = {b + 1};
      }
      continue;
    }
    auto last_parsed = ParsePatternAndNotes((*blocks)[b].instructions.back());
    if (!last_parsed.ok()) {
      continue;
    }
    const RtlExpr& last_expr = last_parsed->pattern;
    if (IsTerminalReturnOrIndirectJump(last_expr)) {
      (*blocks)[b].successors.clear();
      continue;
    }
    bool is_conditional = false;
    if (auto target_lbl = ExtractBranchTargetLabel(last_expr, &is_conditional);
        target_lbl.has_value()) {
      auto it = label_to_block.find(*target_lbl);
      if (it != label_to_block.end()) {
        if (is_conditional) {
          if (b + 1 < blocks->size()) {
            (*blocks)[b].successors = {it->second, b + 1};
          } else {
            (*blocks)[b].successors = {it->second};
          }
        } else {
          (*blocks)[b].successors = {it->second};
        }
        continue;
      }
    }
    if (b + 1 < blocks->size()) {
      (*blocks)[b].successors = {b + 1};
    }
  }

  DisambiguateAndAttachJumpTables(jump_tables, label_to_block, blocks);

  // Reconstruct switch `tablejump` `(parallel[ (set (pc) (reg:SI R)) (use (label_ref L)) ] )`
  // only when `addr_vec_targets` are explicitly populated on the block.
  for (size_t b = 0; b < blocks->size(); ++b) {
    if ((*blocks)[b].instructions.empty() || (*blocks)[b].addr_vec_targets.empty()) {
      continue;
    }
    auto last_parsed = ParsePatternAndNotes((*blocks)[b].instructions.back());
    if (!last_parsed.ok()) {
      continue;
    }
    const RtlExpr* core = UnwrapActiveControlPattern(last_parsed->pattern);
    if (!core->IsSet() || core->SetDest().op != RtlOp::kPc || !core->SetSrc().IsReg()) {
      continue;
    }
    const std::string tbl_lbl = absl::StrFormat("__tbl_%zu", b);
    RtlExpr tablejump_par =
        RtlExpr::MakeParallel({*core, RtlExpr::MakeUse(RtlExpr::MakeSymbolicLabelRef(tbl_lbl))});
    if (last_parsed->pattern.op == RtlOp::kSequence && last_parsed->pattern.children.size() == 2) {
      RtlExpr seq = RtlExpr::MakeSequence({
          RtlExpr::MakeInsnWrapper(RtlOp::kJumpInsn, last_parsed->pattern.children[0].flags,
                                   std::move(tablejump_par)),
          last_parsed->pattern.children[1],
      });
      (*blocks)[b].instructions.back() = seq.ToGccPrintRtlString();
    } else {
      (*blocks)[b].instructions.back() = tablejump_par.ToGccPrintRtlString();
    }
    (*blocks)[b].SyncRtlInsnsFromInstructions();
    for (size_t target_k : (*blocks)[b].addr_vec_targets) {
      if (target_k < blocks->size()) {
        (*blocks)[target_k].has_label = true;
        if (std::find((*blocks)[b].successors.begin(), (*blocks)[b].successors.end(), target_k) ==
            (*blocks)[b].successors.end()) {
          (*blocks)[b].successors.push_back(target_k);
        }
      }
    }
  }
}

bool IsStage0StackFrameAddr(const RtlExpr& addr, bool fp_needed) {
  if (addr.IsHardReg()) {
    return addr.RegNo() == 29 || (fp_needed && addr.RegNo() == 30);
  }
  if (addr.op == RtlOp::kPlus && addr.children.size() == 2 && addr.children[0].IsHardReg() &&
      addr.children[1].IsConstInt()) {
    const int base = addr.children[0].RegNo();
    return base == 29 || (fp_needed && base == 30);
  }
  return false;
}

bool IsStage0StackAddrWithAliases(const RtlExpr& addr, bool fp_needed,
                                  const absl::btree_set<int>* sp_regs) {
  if (IsStage0StackFrameAddr(addr, fp_needed)) {
    return true;
  }
  if (sp_regs == nullptr) {
    return false;
  }
  if (addr.IsHardReg() && !addr.IsArgPointerReg() && sp_regs->contains(addr.RegNo())) {
    return true;
  }
  if ((addr.op == RtlOp::kPlus || addr.op == RtlOp::kMinus) && addr.children.size() == 2 &&
      addr.children[0].IsHardReg() && !addr.children[0].IsArgPointerReg() &&
      sp_regs->contains(addr.children[0].RegNo()) && addr.children[1].op == RtlOp::kConstInt) {
    return true;
  }
  return false;
}

bool MarkFirstNonStackMemVolatile(RtlExpr* node, bool fp_needed,
                                  const absl::btree_set<int>* sp_regs = nullptr) {
  if (node->op == RtlOp::kMem && !node->children.empty() &&
      !IsStage0StackAddrWithAliases(node->children[0], fp_needed, sp_regs)) {
    node->flags.volatil = true;
    return true;
  }
  for (RtlExpr& ch : node->children) {
    if (MarkFirstNonStackMemVolatile(&ch, fp_needed, sp_regs)) {
      return true;
    }
  }
  return false;
}

bool IsStage0MetaOp(RtlOp op) {
  return op == RtlOp::kNote || op == RtlOp::kUse || op == RtlOp::kClobber;
}

bool ExprHasMemOrVolatile(const RtlExpr& expr) {
  bool found = false;
  expr.Visit([&](const RtlExpr& n) {
    if (n.op == RtlOp::kMem || n.op == RtlOp::kUnspecVolatile || n.op == RtlOp::kAsmOperands ||
        n.op == RtlOp::kAsmInput) {
      found = true;
    }
  });
  return found;
}

void AccumulateStage0NonStackMem(const RtlExpr& pat, bool fp_needed,
                                 const absl::btree_set<int>* sp_regs, size_t idx,
                                 bool* already_has_volatile, size_t* non_stack_mem_count,
                                 size_t* unique_mem_insn_idx) {
  pat.Visit([&](const RtlExpr& n) {
    if (n.op == RtlOp::kUnspecVolatile ||
        ((n.op == RtlOp::kMem || n.op == RtlOp::kAsmOperands) && n.flags.volatil)) {
      *already_has_volatile = true;
    } else if (n.op == RtlOp::kMem && !n.children.empty() &&
               !IsStage0StackAddrWithAliases(n.children[0], fp_needed, sp_regs)) {
      ++(*non_stack_mem_count);
      *unique_mem_insn_idx = idx;
    }
  });
}

bool ExtractStage0HardRegSpan(const RtlExpr& e, bool gp64, bool fp64, int* r, int* n) {
  if (e.IsHardReg() && !e.IsArgPointerReg()) {
    *r = e.RegNo();
  } else if (e.IsSubreg() && e.children.size() == 1 && e.children[0].IsHardReg() &&
             !e.children[0].IsArgPointerReg()) {
    *r = e.children[0].RegNo() + static_cast<int>(e.int_val);
  } else {
    return false;
  }
  *n = MipsHardRegNregs(*r, e.mode, gp64, fp64);
  return *r > 0;
}

bool Stage0SpanCoversReg(const RtlExpr& e, bool gp64, bool fp64, int r) {
  int dr = -1, ds = 1;
  return ExtractStage0HardRegSpan(e, gp64, fp64, &dr, &ds) && r >= dr && r < dr + ds;
}

bool IsMipsCallClobberedReg(int r, bool abicalls) {
  return !(r >= 16 && r <= 23) && r != 29 && r != 30 && !(r >= 52 && r <= 63) &&
         !(r == 28 && abicalls);
}

// Mirrors `reorg.c:2040-2136` (`redundant_insn`): scans backward along the
// label-free fallthrough run, stopping only when a trial SETS a resource of
// `target_pat` (`insn_sets_resource_p`), skipping annulled-from-target slots
// (`reorg.c:2104-2118`) and bare `CALL_INSN`s for callee-saved non-mem targets.
bool HasEarlierMatchingNonAnnulledInsnForReorg(const RtlControlFlowGraph& cfg,
                                               const Stage0ParsedCfg& parsed_cfg, size_t b,
                                               const RtlExpr& target_pat, bool gp64, bool fp64,
                                               bool abicalls) {
  const std::string target_str = target_pat.ToGccPrintRtlString();
  absl::btree_set<int> target_regs;
  bool target_mem = false;
  target_pat.Visit([&](const RtlExpr& n) {
    if (n.op == RtlOp::kMem) target_mem = true;
    int r = -1, span = 1;
    if (ExtractStage0HardRegSpan(n, gp64, fp64, &r, &span)) {
      for (int k = 0; k < span; ++k) target_regs.insert(r + k);
    }
  });
  auto sets_target_res = [&](const RtlExpr& trial) {
    if (IsCallPattern(trial) &&
        (target_mem || std::any_of(target_regs.begin(), target_regs.end(),
                                   [&](int r) { return IsMipsCallClobberedReg(r, abicalls); }))) {
      return true;
    }
    bool hit = false;
    trial.Visit([&](const RtlExpr& n) {
      if (hit) return;
      if (n.op == RtlOp::kUnspecVolatile || n.op == RtlOp::kAsmOperands ||
          n.op == RtlOp::kAsmInput || (n.op == RtlOp::kMem && n.flags.volatil)) {
        hit = true;
        return;
      }
      if ((!n.IsSet() && n.op != RtlOp::kClobber) || n.children.empty()) return;
      const RtlExpr& dst = n.children[0];
      if (target_mem &&
          (dst.IsMem() || (dst.IsSubreg() && !dst.children.empty() && dst.children[0].IsMem()))) {
        hit = true;
        return;
      }
      int r = -1, span = 1;
      if (ExtractStage0HardRegSpan(dst, gp64, fp64, &r, &span)) {
        for (int k = 0; k < span; ++k) hit = hit || target_regs.contains(r + k);
      }
    });
    return hit;
  };
  auto check_pat = [&](const RtlExpr& p) {
    return p.ToGccPrintRtlString() == target_str ? 1 : (sets_target_res(p) ? -1 : 0);
  };
  for (size_t cur_b = b;; --cur_b) {
    const size_t lim =
        parsed_cfg.parsed[cur_b].size() - (cur_b == b && !parsed_cfg.parsed[cur_b].empty() ? 1 : 0);
    for (size_t rev = lim; rev > 0; --rev) {
      if (!parsed_cfg.ok[cur_b][rev - 1]) return false;
      const RtlExpr& pat = parsed_cfg.parsed[cur_b][rev - 1].pattern;
      if (IsStage0MetaOp(pat.op)) continue;
      if (pat.op != RtlOp::kSequence) {
        if (int r = check_pat(pat); r != 0) return r > 0;
        continue;
      }
      if (pat.children.size() < 2 || pat.children[0].op == RtlOp::kCallInsn) return false;
      for (size_t si = pat.children.size(); si > 1; --si) {
        const RtlExpr& sw = pat.children[si - 1];
        if ((pat.children[0].flags.unchanging && sw.flags.in_struct) || sw.children.empty()) {
          continue;
        }
        if (int r = check_pat(sw.children[0]); r != 0) return r > 0;
      }
      if (!pat.children[0].children.empty() && sets_target_res(pat.children[0].children[0])) {
        return false;
      }
    }
    if (cur_b == 0 || cfg.rpo_blocks[cur_b].has_label ||
        Stage0BlockEndsWithReorgBarrier(cfg, parsed_cfg, cur_b - 1)) {
      return false;
    }
  }
}

// Mirrors `reorg.c:631-640, 715-718, 3316-3460, 3675-3730`: when an unfilled
// branch or jump `b` owns a successor thread containing an eligible non-memory
// reg-`SET` (`REG` or `SUBREG`) satisfying `opposite_needed`/`may_trap_p`/
// `annul_false`, GCC 2.7.2 would have filled `b` unless either (1) a unique
// skipped non-stack `MEM` carried `/v` (`MEM_VOLATILE_P`), or (2) with zero
// non-stack mems and no earlier matching redundant insn (`reorg.c:3865`), an
// explicit RTL `(const_int 0)` `nop` filled `b` before Stage 0 dropped it.
void AttributeUnfilledBranchOwnThreadVolatileBarrierMems(RtlControlFlowGraph* cfg,
                                                         const CompilationProfile& profile,
                                                         bool gp64, bool fp64) {
  if (cfg == nullptr || cfg->rpo_blocks.size() < 2 || !RunsDbrSchedule(profile)) return;
  const bool fp_needed = cfg->sideband.frame_pointer_needed;
  const MipsDelaySlotOptions branch_opts = MakeMipsDelaySlotOptions(
      profile, MipsDelaySlotKind::kBranch, MipsDelaySlotAnnulMode::kNormal, gp64, fp64);
  const MipsDelaySlotOptions branch_annul_opts = MakeMipsDelaySlotOptions(
      profile, MipsDelaySlotKind::kBranch, MipsDelaySlotAnnulMode::kAnnulFalse, gp64, fp64);
  const MipsDelaySlotOptions jump_opts = MakeMipsDelaySlotOptions(
      profile, MipsDelaySlotKind::kJump, MipsDelaySlotAnnulMode::kNormal, gp64, fp64);
  const std::vector<size_t> pred_count = CountStage0CfgPreds(*cfg);
  std::optional<RtlControlFlowGraph> live_cfg;
  auto is_live_at_block = [&](size_t opp_b, int dst_r, int span) {
    if (!live_cfg.has_value()) {
      live_cfg = *cfg;
      ReconstructRtlLiveness(&*live_cfg, profile,
                             {.reload_completed = true,
                              .include_epilogue_delay_slot = true,
                              .update_reg_notes = false});
    }
    const auto it = live_cfg->sideband.basic_block_live_at_start.find(static_cast<int>(opp_b));
    if (it == live_cfg->sideband.basic_block_live_at_start.end()) return true;
    for (int k = 0; k < span; ++k) {
      if (it->second.contains(dst_r + k)) return true;
    }
    return false;
  };
  Stage0ParsedCfg parsed_cfg = Stage0ParsedCfg::Parse(*cfg);
  // Mirrors `reorg.c:2193-2220, 2356-2375, 2545-2645, 2681-2748`
  // (`find_basic_block` + `update_live_status` + `mark_target_live_regs`).
  auto is_live_at_reorg_opposite = [&](size_t opp_b, int dst_r, int span) {
    if (is_live_at_block(opp_b, dst_r, span)) return true;
    if (opp_b == 0 || Stage0BlockEndsWithReorgBarrier(*cfg, parsed_cfg, opp_b - 1)) return false;
    size_t anchor = opp_b;
    while (anchor > 0 && !Stage0BlockEndsWithReorgBarrier(*cfg, parsed_cfg, anchor - 1)) --anchor;
    auto covers = [&](const RtlExpr& e, int r) { return Stage0SpanCoversReg(e, gp64, fp64, r); };
    auto has_note = [&](const RtlPatternAndNotes& pn, RtlMachineMode kind, int r) {
      return std::any_of(pn.reg_notes.begin(), pn.reg_notes.end(),
                         [&](const RtlRegNote& n) { return n.kind == kind && covers(n.datum, r); });
    };
    auto reads_r = [&](const RtlExpr& expr, int r) {
      bool hit = false;
      auto scan = [&](auto& self, const RtlExpr& e, bool dst) -> void {
        if (hit || e.op == RtlOp::kClobber) return;
        if (e.IsSet()) {
          self(self, e.SetDest(), true);
          self(self, e.SetSrc(), false);
          return;
        }
        if (!dst && covers(e, r)) {
          hit = true;
          return;
        }
        for (const RtlExpr& c : e.children) self(self, c, dst && !e.IsMem());
      };
      scan(scan, expr, false);
      return hit;
    };
    for (int r = dst_r; r < dst_r + span; ++r) {
      bool live = is_live_at_block(anchor, r, 1), pending_dead = false;
      auto step = [&](const RtlPatternAndNotes& pn) {
        if (IsStage0MetaOp(pn.pattern.op)) return;
        if (IsCallPattern(pn.pattern) && IsMipsCallClobberedReg(r, branch_opts.abicalls)) {
          live = false;
        }
        if (has_note(pn, RtlMachineMode::kRegDead, r)) pending_dead = true;
        pn.pattern.Visit([&](const RtlExpr& n) {
          if (n.IsSet() && covers(n.SetDest(), r)) {
            live = true;
            pending_dead = false;
          } else if (n.op == RtlOp::kClobber && !n.children.empty() && covers(n.children[0], r)) {
            live = false;
          }
        });
        if (has_note(pn, RtlMachineMode::kRegUnused, r)) live = pending_dead = false;
      };
      for (size_t k = anchor; k < opp_b; ++k) {
        if (k > anchor && cfg->rpo_blocks[k].has_label && pending_dead) live = pending_dead = false;
        for (size_t i = 0; i < parsed_cfg.parsed[k].size(); ++i) {
          if (!parsed_cfg.ok[k][i]) continue;
          const RtlPatternAndNotes& pn = parsed_cfg.parsed[k][i];
          if (pn.pattern.op != RtlOp::kSequence) {
            step(pn);
          } else {
            for (const RtlExpr& sub : pn.pattern.children) {
              if (!sub.flags.in_struct) {
                if (auto sp = RtlPatternAndNotes::FromSequenceSubInsn(sub); sp.ok()) step(*sp);
              }
            }
          }
        }
      }
      if (cfg->rpo_blocks[opp_b].has_label) {
        if (pending_dead) live = false;
      } else if (live) {
        // Loop 2 (`reorg.c:2681-2748`): kill `r` on overwrite-before-use at unlabeled `opp_b`.
        for (size_t b2 = opp_b, jumps = 0; b2 < cfg->rpo_blocks.size();) {
          if (b2 != opp_b && cfg->rpo_blocks[b2].has_label && pending_dead) {
            live = false;
            break;
          }
          bool stop = false, jumped = false;
          for (size_t i = 0; i < parsed_cfg.parsed[b2].size() && !stop; ++i) {
            if (!parsed_cfg.ok[b2][i]) {
              stop = true;
              break;
            }
            const RtlExpr& p = parsed_cfg.parsed[b2][i].pattern;
            if (IsStage0MetaOp(p.op)) continue;
            const RtlExpr* core = UnwrapActiveControlPattern(p);
            const bool is_simple = core->IsSet() && core->SetDest().op == RtlOp::kPc &&
                                   core->SetSrc().op == RtlOp::kLabelRef;
            if ((IsReturnOrJumpPattern(*core) && !is_simple) || IsCallPattern(p) || reads_r(p, r)) {
              stop = true;
              break;
            }
            p.Visit([&](const RtlExpr& n) {
              if ((n.IsSet() || n.op == RtlOp::kClobber) && !n.children.empty() &&
                  Stage0SpanCoversReg(n.children[0], gp64, fp64, r)) {
                live = false;
                stop = true;
              }
            });
            if (!stop && is_simple) {
              if (jumps++ < 10 && cfg->rpo_blocks[b2].successors.size() == 1) {
                b2 = cfg->rpo_blocks[b2].successors[0];
                jumped = true;
              }
              break;
            }
          }
          if (stop || (!jumped && Stage0BlockEndsWithReorgBarrier(*cfg, parsed_cfg, b2))) break;
          if (!jumped) ++b2;
        }
      }
      if (live) return true;
    }
    return false;
  };

  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    bool is_cond = false;
    const auto candidates = CollectStage0OwnThreadTargets(
        *cfg, parsed_cfg, pred_count, b, branch_annul_opts.mips_isa >= 2, &is_cond);
    if (candidates.empty() ||
        HasBackwardSimpleDelaySlotCandidate(cfg->rpo_blocks[b], parsed_cfg.parsed[b].back().pattern,
                                            is_cond ? branch_opts : jump_opts)) {
      continue;
    }
    // `stmt.c:547-560` (`!optimize` `emit_nop()` or explicit `nop` RTL) +
    // `reorg.c:2901-2955`: `(const_int 0)` only originates at function entry or
    // after a `CODE_LABEL` with no intervening call/sequence and conflicting prior insn.
    const bool b_allows_nop_slot = [&]() {
      const size_t n = parsed_cfg.parsed[b].size();
      if (b != 0 && !cfg->rpo_blocks[b].has_label) return false;
      for (size_t i = 0; i + 1 < n; ++i) {
        if (!parsed_cfg.ok[b][i] || IsCallPattern(parsed_cfg.parsed[b][i].pattern) ||
            parsed_cfg.parsed[b][i].pattern.op == RtlOp::kSequence) {
          return false;
        }
      }
      return n == 1 || PatternsConflictForReorg(parsed_cfg.parsed[b][n - 2].pattern,
                                                parsed_cfg.parsed[b].back().pattern);
    }();
    bool needs_explicit_nop_slot = false;
    for (const Stage0OwnThreadTarget& cand : candidates) {
      std::vector<size_t> skipped_indices;
      size_t non_stack_mem_count = 0, unique_mem_insn_idx = 0;
      bool already_has_volatile = false, found_blocked_candidate = false;
      for (size_t fi = 0; fi < parsed_cfg.parsed[cand.thread_b].size(); ++fi) {
        if (!parsed_cfg.ok[cand.thread_b][fi]) break;
        const RtlExpr& pat = parsed_cfg.parsed[cand.thread_b][fi].pattern;
        if (IsStage0MetaOp(pat.op)) continue;
        if (IsReorgStopSearchPattern(pat) || IsCallPattern(pat)) break;
        const bool conflicts =
            std::any_of(skipped_indices.begin(), skipped_indices.end(), [&](size_t si) {
              return PatternsConflictForReorg(parsed_cfg.parsed[cand.thread_b][si].pattern, pat);
            });
        int dst_r = -1, span = 1;
        if (!conflicts && !already_has_volatile && !ExprHasMemOrVolatile(pat) && pat.IsSet() &&
            ExtractStage0HardRegSpan(pat.SetDest(), gp64, fp64, &dst_r, &span) &&
            (non_stack_mem_count == 1 || (b_allows_nop_slot && non_stack_mem_count == 0))) {
          const bool eligible =
              !cand.check_opposite
                  ? IsEligibleForMipsDelaySlot(pat, jump_opts)
                  : (cand.can_annul_false
                         ? IsEligibleForMipsDelaySlot(pat, branch_annul_opts)
                         : (IsEligibleForMipsDelaySlot(pat, branch_opts) &&
                            !PatternMayTrapForReorg(pat) &&
                            !is_live_at_reorg_opposite(cand.opposite_b, dst_r, span)));
          if (eligible) {
            if (non_stack_mem_count == 1) {
              found_blocked_candidate = true;
            } else if (!HasEarlierMatchingNonAnnulledInsnForReorg(*cfg, parsed_cfg, b, pat, gp64,
                                                                  fp64, branch_opts.abicalls)) {
              needs_explicit_nop_slot = true;
            }
            break;
          }
        }
        AccumulateStage0NonStackMem(pat, fp_needed, nullptr, fi, &already_has_volatile,
                                    &non_stack_mem_count, &unique_mem_insn_idx);
        if (already_has_volatile || non_stack_mem_count > 1) break;
        skipped_indices.push_back(fi);
      }
      if (found_blocked_candidate && !already_has_volatile && non_stack_mem_count == 1 &&
          MarkFirstNonStackMemVolatile(
              &parsed_cfg.parsed[cand.thread_b][unique_mem_insn_idx].pattern, fp_needed)) {
        parsed_cfg.CommitInsn(cand.thread_b, unique_mem_insn_idx, cfg);
      }
    }
    if (needs_explicit_nop_slot && !parsed_cfg.parsed[b].empty()) {
      RtlPatternAndNotes& jump_pn = parsed_cfg.parsed[b].back();
      jump_pn = {RtlExpr::MakeSequence(
          {RtlExpr::MakeInsnWrapper(RtlOp::kJumpInsn, RtlFlags{}, jump_pn),
           RtlExpr::MakeInsnWrapper(RtlOp::kInsn, RtlFlags{},
                                    RtlPatternAndNotes{.pattern = RtlExpr::MakeConstInt(0)})})};
      parsed_cfg.CommitInsn(b, parsed_cfg.parsed[b].size() - 1, cfg);
    }
  }
  parsed_cfg.FlushDirtyBlocks(cfg);
}

// Mirrors `reorg.c:320, 625, 712-718, 2901-2955` (`fill_simple_delay_slots`
// backward scan across `MEM_VOLATILE_P`) + `toplev.c:3140-3142, 3165-3167`
// (`jump2` before `reorg`) + `jump.c:1978, 2371-2534` (`find_cross_jump`) +
// `config/mips/mips.md:79-82, 125-138`:
// For every delay-slot bearer in block `b` whose slot was NOT filled from `b`'s
// own prefix — (1) a trailing `JUMP_INSN` `SEQUENCE` with target-stolen `insn/s`
// or a head-conflicting slot, (2) a non-annulled unconditional-jump `SEQUENCE`
// whose single delay slot matches `target_b - 1`'s last real insn (with no
// earlier matching insn refuting maximal `jump2` cross-jumping), (3) an unfilled
// trailing `JUMP_INSN` / `(return)` / `return_internal`, or (4) an unfilled
// `CALL_INSN` under `!abicalls` — simulate `fill_simple_delay_slots`'s backward
// scan over `b[0 .. bearer_idx - 1]`. If it skips a unique non-stack `MEM` insn
// (tracking stack-pointer register aliases such as `move $24, $sp`) and reaches
// an eligible non-memory non-conflicting candidate, that unique non-stack `MEM`
// must have carried `MEM_VOLATILE_P` (`/v`).
void AttributeBackwardScanVolatileBarrierMems(RtlControlFlowGraph* cfg,
                                              const CompilationProfile& profile, bool gp64,
                                              bool fp64) {
  if (cfg == nullptr || cfg->rpo_blocks.empty() || !RunsDbrSchedule(profile)) {
    return;
  }
  const bool fp_needed = cfg->sideband.frame_pointer_needed;
  const MipsDelaySlotOptions jump_opts = MakeMipsDelaySlotOptions(
      profile, MipsDelaySlotKind::kJump, MipsDelaySlotAnnulMode::kNormal, gp64, fp64);
  const MipsDelaySlotOptions branch_opts = MakeMipsDelaySlotOptions(
      profile, MipsDelaySlotKind::kBranch, MipsDelaySlotAnnulMode::kNormal, gp64, fp64);
  const MipsDelaySlotOptions call_opts = MakeMipsDelaySlotOptions(
      profile, MipsDelaySlotKind::kCall, MipsDelaySlotAnnulMode::kNormal, gp64, fp64);
  auto prev_real_idx = [](const Stage0ParsedCfg& pcfg, size_t blk_b,
                          size_t exclusive_end) -> std::optional<size_t> {
    for (size_t i = exclusive_end; i > 0; --i) {
      const size_t idx = i - 1;
      if (!pcfg.ok[blk_b][idx]) return std::nullopt;
      const RtlExpr& pat = pcfg.parsed[blk_b][idx].pattern;
      if (IsStage0MetaOp(pat.op)) continue;
      if (IsReorgStopSearchPattern(pat) || IsCallPattern(pat)) return std::nullopt;
      return idx;
    }
    return std::nullopt;
  };
  auto compute_sp_regs_before = [fp_needed](const Stage0ParsedCfg& pcfg, size_t b, size_t n_insns) {
    std::vector<absl::btree_set<int>> sp_regs_before(n_insns);
    absl::btree_set<int> sp_regs = {29};
    if (fp_needed) {
      sp_regs.insert(30);
    }
    auto update_sp_for_stmt = [&](const RtlExpr& stmt) {
      if (stmt.IsSet() && stmt.SetDest().IsHardReg() && !stmt.SetDest().IsArgPointerReg()) {
        const int dst_r = stmt.SetDest().RegNo();
        if (IsStage0StackAddrWithAliases(stmt.SetSrc(), fp_needed, &sp_regs)) {
          sp_regs.insert(dst_r);
        } else if (dst_r != 29 && !(fp_needed && dst_r == 30)) {
          sp_regs.erase(dst_r);
        }
      } else if (stmt.op == RtlOp::kClobber && !stmt.children.empty() &&
                 stmt.children[0].IsHardReg() && !stmt.children[0].IsArgPointerReg()) {
        const int dst_r = stmt.children[0].RegNo();
        if (dst_r != 29 && !(fp_needed && dst_r == 30)) {
          sp_regs.erase(dst_r);
        }
      }
    };
    for (size_t i = 0; i < n_insns; ++i) {
      sp_regs_before[i] = sp_regs;
      if (!pcfg.ok[b][i]) {
        continue;
      }
      const RtlExpr& pat = pcfg.parsed[b][i].pattern;
      if (IsCallPattern(pat) || pat.op == RtlOp::kSequence) {
        sp_regs = {29};
        if (fp_needed) {
          sp_regs.insert(30);
        }
        continue;
      }
      if (pat.op == RtlOp::kParallel) {
        for (const RtlExpr& ch : pat.children) {
          update_sp_for_stmt(ch);
        }
      } else {
        update_sp_for_stmt(pat);
      }
    }
    return sp_regs_before;
  };

  Stage0ParsedCfg parsed_cfg = Stage0ParsedCfg::Parse(*cfg);
  const size_t num_blocks = cfg->rpo_blocks.size();

  auto scan_backward_before = [&](size_t b, size_t bearer_idx, const RtlExpr& bearer_pat,
                                  const MipsDelaySlotOptions& scan_opts,
                                  const std::vector<absl::btree_set<int>>& sp_regs_before) {
    if (bearer_idx < 2) {
      return;
    }
    std::vector<const RtlExpr*> skipped_pats;
    size_t non_stack_mem_count = 0;
    size_t unique_mem_insn_idx = 0;
    bool already_has_volatile = false;
    bool found_blocked_candidate = false;
    for (size_t rev = bearer_idx; rev > 0; --rev) {
      const size_t i = rev - 1;
      if (!parsed_cfg.ok[b][i]) break;
      const RtlExpr& pat = parsed_cfg.parsed[b][i].pattern;
      if (IsStage0MetaOp(pat.op)) continue;
      if (IsReorgStopSearchPattern(pat) || IsCallPattern(pat)) break;
      // `reorg.c:2905-2906`: check `bearer_pat` with `include_delayed_effects = 0`
      // and skipped intervening insns with `include_delayed_effects = 1`.
      bool conflicts = PatternsConflictWithDelayBearer(pat, bearer_pat);
      if (!conflicts) {
        for (const RtlExpr* sp : skipped_pats) {
          if (PatternsConflictForReorg(*sp, pat)) {
            conflicts = true;
            break;
          }
        }
      }
      if (!conflicts && IsEligibleForMipsDelaySlot(pat, scan_opts)) {
        if (non_stack_mem_count == 1 && !already_has_volatile && !ExprHasMemOrVolatile(pat)) {
          found_blocked_candidate = true;
        }
        break;
      }
      AccumulateStage0NonStackMem(pat, fp_needed, &sp_regs_before[i], i, &already_has_volatile,
                                  &non_stack_mem_count, &unique_mem_insn_idx);
      if (already_has_volatile || non_stack_mem_count > 1) break;
      skipped_pats.push_back(&pat);
    }

    if (found_blocked_candidate && !already_has_volatile && non_stack_mem_count == 1) {
      RtlPatternAndNotes& mem_pn = parsed_cfg.parsed[b][unique_mem_insn_idx];
      if (MarkFirstNonStackMemVolatile(&mem_pn.pattern, fp_needed,
                                       &sp_regs_before[unique_mem_insn_idx])) {
        mem_pn.reg_notes.erase(std::remove_if(mem_pn.reg_notes.begin(), mem_pn.reg_notes.end(),
                                              [](const RtlRegNote& note) {
                                                return (note.kind == RtlMachineMode::kRegEquiv ||
                                                        note.kind == RtlMachineMode::kRegEqual) &&
                                                       note.datum.op == RtlOp::kMem;
                                              }),
                               mem_pn.reg_notes.end());
        parsed_cfg.CommitInsn(b, unique_mem_insn_idx, cfg);
      }
    }
  };

  for (size_t b = 0; b < num_blocks; ++b) {
    const RtlBasicBlock& blk = cfg->rpo_blocks[b];
    if (blk.instructions.size() < 3) {
      continue;
    }
    struct BearerSite {
      size_t idx = 0;
      const RtlExpr* bearer_pat = nullptr;
      const MipsDelaySlotOptions* scan_opts = nullptr;
    };
    std::vector<BearerSite> sites;
    std::optional<RtlPatternAndNotes> seq_head_storage;

    // 1. Unfilled mid-block (or trailing) `CALL_INSN` (`config/mips/mips.md:135-138`).
    if (!call_opts.abicalls) {
      for (size_t i = 2; i < blk.instructions.size(); ++i) {
        if (!parsed_cfg.ok[b][i]) {
          continue;
        }
        const RtlExpr& pat = parsed_cfg.parsed[b][i].pattern;
        if (pat.op != RtlOp::kSequence && IsCallPattern(pat)) {
          sites.push_back({i, &pat, &call_opts});
        }
      }
    }

    // 2. Trailing `JUMP_INSN` / `(return)` (filled `SEQUENCE` or unfilled).
    const size_t last_idx = blk.instructions.size() - 1;
    if (parsed_cfg.ok[b][last_idx]) {
      const RtlExpr& last_pat = parsed_cfg.parsed[b][last_idx].pattern;
      if (last_pat.op == RtlOp::kSequence && last_pat.children.size() == 2 &&
          last_pat.children[0].op == RtlOp::kJumpInsn && last_pat.children[1].op == RtlOp::kInsn) {
        const auto head_pn = RtlPatternAndNotes::FromSequenceSubInsn(last_pat.children[0]);
        const auto slot_pn = RtlPatternAndNotes::FromSequenceSubInsn(last_pat.children[1]);
        if (head_pn.ok() && slot_pn.ok() && head_pn->pattern.IsSet() &&
            head_pn->pattern.SetDest().op == RtlOp::kPc) {
          const bool is_uncond = (head_pn->pattern.SetSrc().op == RtlOp::kLabelRef);
          const bool is_cond = (head_pn->pattern.SetSrc().op == RtlOp::kIfThenElse);
          if (is_uncond || is_cond) {
            bool accept_seq = false;
            if (last_pat.children[1].flags.in_struct ||
                (is_cond && PatternsConflictForReorg(head_pn->pattern, slot_pn->pattern))) {
              // Case 1: target-stolen `insn/s` or a slot conflicting with `head_pn`
              // (`reorg.c:2905-2924` forbids filling a branch from `b`'s prefix with
              // an insn conflicting with `head_pn`).
              accept_seq = true;
            } else if (is_uncond && !last_pat.children[0].flags.unchanging &&
                       blk.successors.size() == 1 &&
                       IsEligibleForMipsDelaySlot(slot_pn->pattern, jump_opts)) {
              // Case 2: cross-jumped unconditional jump matching `target_b - 1`'s
              // single trailing insn. Since `jump2` (`toplev.c:3140-3142`) runs
              // before `reorg` (`toplev.c:3165-3167`) and MIPS has only 1 delay
              // slot, reject if `b`'s last real insn before `last_idx` also
              // matches `ft_b`'s insn before `*ft_last`.
              const size_t target_b = blk.successors[0];
              if (target_b > 0 && target_b < num_blocks && target_b - 1 != b) {
                const size_t ft_b = target_b - 1;
                const RtlBasicBlock& ft_blk = cfg->rpo_blocks[ft_b];
                if (!ft_blk.instructions.empty() && !ft_blk.has_trailing_barrier &&
                    ft_blk.successors.size() == 1 && ft_blk.successors[0] == target_b) {
                  const std::optional<size_t> ft_last =
                      prev_real_idx(parsed_cfg, ft_b, ft_blk.instructions.size());
                  if (ft_last.has_value() &&
                      parsed_cfg.parsed[ft_b][*ft_last].pattern == slot_pn->pattern) {
                    const std::optional<size_t> b_prev = prev_real_idx(parsed_cfg, b, last_idx);
                    const std::optional<size_t> ft_prev = prev_real_idx(parsed_cfg, ft_b, *ft_last);
                    const bool extra_match = b_prev.has_value() && ft_prev.has_value() &&
                                             parsed_cfg.parsed[b][*b_prev].pattern ==
                                                 parsed_cfg.parsed[ft_b][*ft_prev].pattern;
                    accept_seq = !extra_match;
                  }
                }
              }
            }
            if (accept_seq) {
              seq_head_storage = *head_pn;
              sites.push_back(
                  {last_idx, &seq_head_storage->pattern, is_cond ? &branch_opts : &jump_opts});
            }
          }
        }
      } else if (last_pat.op != RtlOp::kSequence && !IsCallPattern(last_pat) &&
                 !IsTableJumpCoreExpr(last_pat)) {
        const bool is_return = last_pat.op == RtlOp::kReturn ||
                               (last_pat.op == RtlOp::kParallel && !last_pat.children.empty() &&
                                last_pat.children[0].op == RtlOp::kReturn);
        if (last_pat.IsSet() && last_pat.SetDest().op == RtlOp::kPc &&
            last_pat.SetSrc().op == RtlOp::kIfThenElse) {
          sites.push_back({last_idx, &last_pat, &branch_opts});
        } else if (is_return ||
                   (last_pat.IsSet() && last_pat.SetDest().op == RtlOp::kPc &&
                    (last_pat.SetSrc().op == RtlOp::kLabelRef || last_pat.SetSrc().IsReg()))) {
          sites.push_back({last_idx, &last_pat, &jump_opts});
        }
      }
    }

    if (sites.empty()) {
      continue;
    }
    const std::vector<absl::btree_set<int>> sp_regs_before =
        compute_sp_regs_before(parsed_cfg, b, blk.instructions.size());
    for (const BearerSite& site : sites) {
      scan_backward_before(b, site.idx, *site.bearer_pat, *site.scan_opts, sp_regs_before);
    }
  }
  parsed_cfg.FlushDirtyBlocks(cfg);
}

// Mirrors `reload.c:1578-1605` (`combine_reloads`, before `reload1.c:4903`
// `choose_reload_regs`) + `combine.c:10700` (`distribute_notes`) at `-O1`
// (`!RunsSched1() && !RunsSched2()`): when an FPR binary op `(set (reg:M r_fpr)
// (binop:M op0 r_fpr))` with both FPR inputs dying is immediately followed by a
// cross-bank output-reload copy `(set (reg:M gpr_dst) (reg:M r_fpr))` (no
// `REG_DEAD r_fpr` on the copy), `reload` only chose dying operand 1 (`r_fpr`)
// over dying operand 0 (`op0`) because `REG_DEAD r_fpr` preceded `REG_DEAD op0`
// in `REG_NOTES` (preserved verbatim in `.09.greg`). Restore that exact
// `REG_DEAD` head priority after `CanonicalizeCfgLivenessNoteOrder`.
void RestoreO1FprOutputReloadDeadInputPriority(RtlControlFlowGraph* cfg) {
  if (cfg == nullptr) {
    return;
  }
  auto is_cross_bank_fpr_to_gpr_copy = [](const RtlPatternAndNotes& pn, int r_fpr,
                                          RtlMachineMode mode) -> bool {
    if (!pn.pattern.IsSet() || pn.pattern.children.size() < 2) {
      return false;
    }
    const RtlExpr& dst = pn.pattern.SetDest();
    const RtlExpr& src = pn.pattern.SetSrc();
    if (!dst.IsHardReg() || dst.IsArgPointerReg() || dst.RegNo() >= 32 || dst.mode != mode ||
        !src.IsHardReg() || src.IsArgPointerReg() || src.RegNo() != r_fpr || src.mode != mode) {
      return false;
    }
    return !HasRegNote(pn.reg_notes, RtlMachineMode::kRegDead, r_fpr);
  };
  for (RtlBasicBlock& blk : cfg->rpo_blocks) {
    bool blk_changed = false;
    for (size_t i = 0; i + 1 < blk.instructions.size(); ++i) {
      auto pn = ParsePatternAndNotes(blk.instructions[i]);
      if (!pn.ok() || !pn->pattern.IsSet() || pn->pattern.children.size() < 2) {
        continue;
      }
      const RtlExpr& dst = pn->pattern.SetDest();
      const RtlExpr& rhs = pn->pattern.SetSrc();
      if (!dst.IsHardReg() || dst.IsArgPointerReg() || dst.RegNo() < 32 || dst.RegNo() >= 64 ||
          (dst.mode != RtlMachineMode::kSf && dst.mode != RtlMachineMode::kDf) ||
          rhs.children.size() != 2 || !rhs.children[0].IsHardReg() ||
          rhs.children[0].IsArgPointerReg() || !rhs.children[1].IsHardReg() ||
          rhs.children[1].IsArgPointerReg()) {
        continue;
      }
      const int r_fpr = dst.RegNo();
      const int op0_reg = rhs.children[0].RegNo();
      const int op1_reg = rhs.children[1].RegNo();
      if (op1_reg != r_fpr || op0_reg == r_fpr || op0_reg < 32 || op0_reg >= 64) {
        continue;
      }
      // Check immediately following instruction (bare or inside a `SEQUENCE`).
      auto next_pn = ParsePatternAndNotes(blk.instructions[i + 1]);
      if (!next_pn.ok()) {
        continue;
      }
      bool next_is_out_reload = is_cross_bank_fpr_to_gpr_copy(*next_pn, r_fpr, dst.mode);
      if (!next_is_out_reload && next_pn->pattern.op == RtlOp::kSequence &&
          next_pn->pattern.children.size() >= 2) {
        auto slot_pn = RtlPatternAndNotes::FromSequenceSubInsn(next_pn->pattern.children[1]);
        if (slot_pn.ok() && !next_pn->pattern.children[1].flags.in_struct) {
          next_is_out_reload = is_cross_bank_fpr_to_gpr_copy(*slot_pn, r_fpr, dst.mode);
        }
      }
      if (!next_is_out_reload) {
        continue;
      }
      size_t op0_note_idx = pn->reg_notes.size();
      size_t op1_note_idx = pn->reg_notes.size();
      for (size_t n = 0; n < pn->reg_notes.size(); ++n) {
        const RtlRegNote& note = pn->reg_notes[n];
        if (note.kind != RtlMachineMode::kRegDead || !note.datum.IsHardReg() ||
            note.datum.IsArgPointerReg()) {
          continue;
        }
        if (note.datum.RegNo() == op0_reg && op0_note_idx == pn->reg_notes.size()) {
          op0_note_idx = n;
        } else if (note.datum.RegNo() == r_fpr && op1_note_idx == pn->reg_notes.size()) {
          op1_note_idx = n;
        }
      }
      if (op0_note_idx < op1_note_idx && op1_note_idx < pn->reg_notes.size()) {
        RtlRegNote prio = std::move(pn->reg_notes[op1_note_idx]);
        pn->reg_notes.erase(pn->reg_notes.begin() + static_cast<ptrdiff_t>(op1_note_idx));
        pn->reg_notes.insert(pn->reg_notes.begin() + static_cast<ptrdiff_t>(op0_note_idx),
                             std::move(prio));
        blk.instructions[i] = FormatGccPrintRtlPatternAndNotes(
            pn->pattern, pn->reg_notes, pn->bracketed_notes, /*call_fusage=*/{});
        if (blk.rtl_insns.size() == blk.instructions.size()) {
          blk.rtl_insns[i].canonical_pattern = blk.instructions[i];
        } else {
          blk_changed = true;
        }
      }
    }
    if (blk_changed) {
      blk.SyncRtlInsnsFromInstructions();
    }
  }
}

// Mirrors `final.c:1283-1295` erasing `NOTE_INSN_LOOP_BEG`/`NOTE_INSN_LOOP_END`
// (`flow.c:438-444, 1400-1454`, `local-alloc.c:725, 888, 972`,
// `sched.c:2265, 3048, 3113`, `reorg.c:1356-1362`): restores balanced natural
// loop notes on well-nested dominator-back-edge intervals whenever no loop
// notes are already present.
void RestoreStage0NaturalLoopNotes(RtlControlFlowGraph* cfg) {
  if (cfg == nullptr || cfg->rpo_blocks.size() < 2) {
    return;
  }
  for (const RtlBasicBlock& blk : cfg->rpo_blocks) {
    for (const std::string& insn : blk.instructions) {
      if (ParseRtlLoopNoteKind(insn).has_value()) {
        return;
      }
    }
  }
  const size_t n_blocks = cfg->rpo_blocks.size();
  auto is_safe_loop_header = [&](size_t h) {
    for (const std::string& insn : cfg->rpo_blocks[h].instructions) {
      if (ParseRtlLoopNoteKind(insn).has_value()) {
        continue;
      }
      const absl::StatusOr<RtlPatternAndNotes> pn = ParsePatternAndNotes(insn);
      if (!pn.ok()) {
        return false;
      }
      const RtlExpr& pat = pn->pattern;
      if (pat.op == RtlOp::kNote || pat.op == RtlOp::kUse || pat.op == RtlOp::kClobber) {
        continue;
      }
      // Guard `jump.c:589` (avoid `NOTE_INSN_LOOP_BEG` before bare uncond jump).
      auto is_uncond_jump_pat = [](const RtlExpr& e) {
        return e.IsSet() && e.SetDest().op == RtlOp::kPc && e.SetSrc().op == RtlOp::kLabelRef;
      };
      if (is_uncond_jump_pat(pat)) {
        return false;
      }
      if (pat.op == RtlOp::kSequence && !pat.children.empty() &&
          pat.children[0].op == RtlOp::kJumpInsn) {
        if (auto j0 = RtlPatternAndNotes::FromSequenceSubInsn(pat.children[0]);
            j0.ok() && is_uncond_jump_pat(j0->pattern)) {
          return false;
        }
      }
      return true;
    }
    return false;
  };
  std::vector<std::pair<size_t, size_t>> accepted;
  for (const auto& [h, max_b] : ComputeNaturalLoopBlockIntervals(*cfg)) {
    if (max_b + 1 >= n_blocks || !is_safe_loop_header(h)) {
      continue;
    }
    bool nested_ok = true;
    for (const auto& [ah, am] : accepted) {
      const bool disjoint = (max_b < ah || am < h);
      const bool a_in_b = (h <= ah && am <= max_b);
      const bool b_in_a = (ah <= h && max_b <= am);
      if (!disjoint && !a_in_b && !b_in_a) {
        nested_ok = false;
        break;
      }
    }
    if (nested_ok) {
      accepted.emplace_back(h, max_b);
    }
  }
  // Mirrors `stmt.c:2342` (`expand_end_loop`) + `jump.c:2371-2563`
  // (`do_cross_jump`): when a rotated loop's peeled pre-loop iteration was
  // cross-jumped into the intra-loop latch `max_b` (leaving an external
  // unconditional-jump predecessor `p < h` targeting `max_b`), the straight-line
  // fallthrough `break` payload block `e = max_b + 1` (unique pred `max_b`,
  // falling through into loop-exit target `e + 1` that also has another exit
  // predecessor in `[h, max_b]`) sits inside `NOTE_INSN_LOOP_END`.
  std::vector<std::vector<size_t>> preds(n_blocks);
  for (size_t b = 0; b < n_blocks; ++b) {
    for (size_t s : cfg->rpo_blocks[b].successors) {
      if (s < n_blocks) {
        preds[s].push_back(b);
      }
    }
  }
  for (size_t idx = 0; idx < accepted.size(); ++idx) {
    const size_t h = accepted[idx].first;
    const size_t max_b = accepted[idx].second;
    const size_t e = max_b + 1;
    if (e + 1 >= n_blocks || preds[e].size() != 1 || preds[e][0] != max_b) {
      continue;
    }
    const RtlBasicBlock& exit_blk = cfg->rpo_blocks[e];
    if (exit_blk.instructions.empty() || exit_blk.has_trailing_barrier ||
        !exit_blk.addr_vec_targets.empty() || exit_blk.successors.size() != 1 ||
        exit_blk.successors[0] != e + 1) {
      continue;
    }
    const bool has_pre_loop_uncond_entry =
        std::any_of(preds[max_b].begin(), preds[max_b].end(), [&](size_t p) {
          return p < h && cfg->rpo_blocks[p].successors.size() == 1 &&
                 cfg->rpo_blocks[p].successors[0] == max_b;
        });
    const bool has_other_loop_exit_to_after =
        std::any_of(preds[e + 1].begin(), preds[e + 1].end(),
                    [&](size_t q) { return q != e && q >= h && q <= max_b; });
    if (!has_pre_loop_uncond_entry || !has_other_loop_exit_to_after) {
      continue;
    }
    bool straight_line_exit = true;
    for (const std::string& insn : exit_blk.instructions) {
      if (ParseRtlLoopNoteKind(insn).has_value()) {
        straight_line_exit = false;
        break;
      }
      const absl::StatusOr<RtlPatternAndNotes> pn = ParsePatternAndNotes(insn);
      if (!pn.ok() || pn->pattern.op == RtlOp::kSequence || pn->pattern.op == RtlOp::kNote ||
          pn->pattern.op == RtlOp::kUse ||
          (pn->pattern.IsSet() && pn->pattern.SetDest().IsHardReg() &&
           pn->pattern.SetDest().flags.integrated) ||
          IsAnyJumpOrReturnTopExpr(pn->pattern) || ContainsCallInExpr(pn->pattern)) {
        straight_line_exit = false;
        break;
      }
    }
    if (!straight_line_exit) {
      continue;
    }
    bool nested_ok = true;
    for (size_t j = 0; j < accepted.size(); ++j) {
      if (j == idx) continue;
      const auto [ah, am] = accepted[j];
      if (ah == e) {
        nested_ok = false;
        break;
      }
      const bool disjoint = (e < ah || am < h);
      const bool a_in_b = (h <= ah && am <= e);
      const bool b_in_a = (ah <= h && e <= am);
      if (!disjoint && !a_in_b && !b_in_a) {
        nested_ok = false;
        break;
      }
    }
    if (nested_ok) {
      accepted[idx].second = e;
    }
  }
  auto prepend_loop_note = [](RtlBasicBlock* blk, RtlLoopNoteKind kind) {
    const std::string sexpr(RtlLoopNoteKindToSexpr(kind));
    const bool synced = (blk->rtl_insns.size() == blk->instructions.size());
    blk->instructions.insert(blk->instructions.begin(), sexpr);
    if (synced) {
      RtlInsn note_insn;
      note_insn.canonical_pattern = sexpr;
      note_insn.loop_note_kind = kind;
      blk->rtl_insns.insert(blk->rtl_insns.begin(), std::move(note_insn));
    }
  };
  // Insert in reverse outer-to-inner order so outer `LOOP_BEG` precedes inner
  // `LOOP_BEG` at shared headers and inner `LOOP_END` precedes outer `LOOP_END`
  // at shared exit blocks.
  for (auto it = accepted.rbegin(); it != accepted.rend(); ++it) {
    prepend_loop_note(&cfg->rpo_blocks[it->first], RtlLoopNoteKind::kLoopBeg);
  }
  for (const auto& [h, max_b] : accepted) {
    prepend_loop_note(&cfg->rpo_blocks[max_b + 1], RtlLoopNoteKind::kLoopEnd);
  }
}

bool RunStage0PostParseCanonicalizations(RtlControlFlowGraph* cfg,
                                         const CompilationProfile& profile) {
  NormalizeMips12AdduZeroMoves(cfg);
  UpgradeCallReturnValues(cfg);

  const bool has_non_empty_frame =
      cfg->sideband.frame_size_bytes > 0 || !cfg->sideband.saved_gpr_regnos.empty() ||
      !cfg->sideband.saved_fpr_regnos.empty() || cfg->sideband.outgoing_args_size > 0 ||
      !cfg->sideband.is_leaf_function;
  if (has_non_empty_frame) {
    for (const auto& blk : cfg->rpo_blocks) {
      for (const std::string& pat : blk.instructions) {
        auto parsed = ParsePatternAndNotes(pat);
        if (!parsed.ok()) {
          continue;
        }
        const RtlExpr* core = UnwrapActiveControlPattern(parsed->pattern);
        if (core->op == RtlOp::kReturn ||
            (core->op == RtlOp::kParallel && !core->children.empty() &&
             core->children[0].op == RtlOp::kReturn)) {
          return false;
        }
      }
    }
  }
  if (IsMipsCpuR4000(profile)) {
    UpgradeR4000Mulsi3Insns(cfg);
  }
  UpgradeCallOutgoingArgBytes(cfg, profile);
  if (profile.optimize_level > 0) {
    UpgradeDivModInsnsForOptimize(cfg, profile);
    NarrowDuplicateConstLoadsInBlocks(cfg);
    NarrowSubwordMaskedLoadsInBlocks(cfg);
    NarrowMultiUseSubwordZeroExtendWebs(cfg, profile);
    MarkSelfLoopSpinWaitLoadsVolatile(cfg);
  }
  ReconstructPostDbrHardRegLivenessAndReturnUse(cfg, profile,
                                                /*strip_jump2_consumed_deaths=*/false,
                                                /*rewrite_at_fix_clobbers=*/false);
  if (FoldFinalScanMultiInsnTemplates(cfg, profile)) {
    StripRegDeadAndUnusedNotesOnCfg(cfg);
    for (RtlBasicBlock& blk : cfg->rpo_blocks) {
      for (RtlInsn& rinsn : blk.rtl_insns) {
        rinsn.has_explicit_call_fusage = false;
        rinsn.call_fusage.clear();
      }
    }
    ReconstructPostDbrHardRegLivenessAndReturnUse(cfg, profile,
                                                  /*strip_jump2_consumed_deaths=*/false,
                                                  /*rewrite_at_fix_clobbers=*/false);
  }
  if (profile.optimize_level > 0) {
    const bool narrowed_const = NarrowDeadSubwordConstLoadsInBlocks(cfg);
    const bool narrowed_zext = NarrowExclusiveSubwordZeroExtendLoadsInBlocks(cfg, profile);
    const bool narrowed_spill_zext = NarrowSubwordSpillReloadZeroExtendLoads(cfg, profile);
    bool narrowed_subword_alu = NarrowParadoxicalSubwordAluZeroExtendPairs(cfg, profile);
    const bool narrowed_copy1_subword = NarrowCopy1BlockedSubwordCopiesInBlocks(cfg, profile);
    const bool narrowed_sext_copy = NarrowSignExtendedSubwordCopiesInBlocks(cfg, profile);
    bool restored_subreg = RestoreAlterSubregNarrowingOperands(cfg, profile);
    if (restored_subreg && NarrowParadoxicalSubwordAluZeroExtendPairs(cfg, profile)) {
      narrowed_subword_alu = true;
      restored_subreg = RestoreAlterSubregNarrowingOperands(cfg, profile) || restored_subreg;
    }
    const bool promoted_sf_gprs = PromoteGprAllocatedSfModeRegs(cfg, profile);
    if (narrowed_const || narrowed_zext || narrowed_spill_zext || narrowed_subword_alu ||
        narrowed_copy1_subword || narrowed_sext_copy || restored_subreg || promoted_sf_gprs) {
      StripRegDeadAndUnusedNotesOnCfg(cfg);
      ReconstructPostDbrHardRegLivenessAndReturnUse(cfg, profile,
                                                    /*strip_jump2_consumed_deaths=*/false,
                                                    /*rewrite_at_fix_clobbers=*/false);
    }
  }
  if (profile.optimize_level > 0) {
    auto count_mem_u_or_v_flags = [](const RtlControlFlowGraph& c) -> size_t {
      size_t count = 0;
      for (const RtlBasicBlock& blk : c.rpo_blocks) {
        for (const std::string& pat_str : blk.instructions) {
          auto parsed = ParsePatternAndNotes(pat_str);
          if (!parsed.ok()) continue;
          parsed->pattern.Visit([&](const RtlExpr& n) {
            if (n.op == RtlOp::kMem && (n.flags.unchanging || n.flags.volatil)) {
              ++count;
            }
          });
        }
      }
      return count;
    };
    const size_t mem_uv_before = count_mem_u_or_v_flags(*cfg);
    sched_model::AttributeStage0PreEquivMemAliasAndVolatileFlags(cfg, profile);
    if (count_mem_u_or_v_flags(*cfg) != mem_uv_before) {
      StripRegDeadAndUnusedNotesOnCfg(cfg);
      ReconstructPostDbrHardRegLivenessAndReturnUse(cfg, profile,
                                                    /*strip_jump2_consumed_deaths=*/false,
                                                    /*rewrite_at_fix_clobbers=*/false);
    }
    bool gp64 = false;
    bool fp64 = false;
    DetectMipsRegisterWidthFlags(*cfg, &profile, &gp64, &fp64);
    RestoreStage0DbrNoConflictExtendClobbers(
        cfg, gp64, fp64, ParseCompilationProfileFlags(profile).RunsSched2(), &profile);
    if (!gp64) {
      // `RestoreStage0DbrNoConflictExtendClobbers` can introduce new `(subreg:SI
      // (reg:DI ...) ...)` witnesses (e.g. `rotldi3`/`rotrdi3` via `optabs.c:
      // 746-855`) ahead of a full `DImode` overwrite; re-run live `DI`-pair
      // subreg restoration (`final.c:1928-1946`) so preceding subword accesses
      // in the same live web receive matching `(subreg:SI (reg:DI ...) 0/1)`.
      Stage0ParsedCfg post_nc_parsed = Stage0ParsedCfg::Parse(*cfg, /*build_preds=*/true);
      RestoreLiveDiPairSubregOperands(cfg, profile, cfg->sideband.frame_pointer_needed, gp64, fp64,
                                      &post_nc_parsed);
    }
    RewriteStage0AtFixScratchClobbers(cfg, profile);
    SynthesizePostReloadMemRegEquivNotes(cfg, profile);
  }
  ReconstructMissingCallFusage(cfg, profile);
  if (profile.optimize_level == 0) {
    RewriteStage0AtFixScratchClobbers(cfg, profile);
    ReconstructO0FinalScanDeletions(cfg, profile);
  } else if (const ParsedCompilerFlags sched_flags = ParseCompilationProfileFlags(profile);
             sched_flags.RunsSched1()) {
    sched_model::ReconstructStage0ReloadSubregSpillMemUses(cfg, profile);
    // Mirrors `toplev.c:3117` -> `toplev.c:3140-3142`: `jump2` strips
    // move-consumed `REG_DEAD` notes (`jump.c:427-463`) strictly once after
    // `sched2` completes.
    StripJump2NoopMoveConsumedDeaths(cfg, profile);
    CanonicalizeCfgLivenessNoteOrder(cfg, profile, /*sched_note_order=*/true,
                                     /*reload_completed=*/true);
  } else {
    sched_model::ReconstructStage0ReloadSubregSpillMemUses(cfg, profile);
    StripJump2NoopMoveConsumedDeaths(cfg, profile);
    // At `-O1` (`!RunsSched1()`), `flow.c:1907-2676` produced every `REG_DEAD`/
    // `REG_UNUSED` note; canonicalize to `flow.c` operand order, preserving
    // `reload.c:1578-1605` (`combine_reloads`) FPR output-reload dead-input-reuse priority.
    CanonicalizeCfgLivenessNoteOrder(cfg, profile, /*sched_note_order=*/false,
                                     /*reload_completed=*/true);
    RestoreO1FprOutputReloadDeadInputPriority(cfg);
  }
  if (profile.optimize_level > 0) {
    bool gp64 = false;
    bool fp64 = false;
    DetectMipsRegisterWidthFlags(*cfg, &profile, &gp64, &fp64);
    AttributeUnfilledBranchOwnThreadVolatileBarrierMems(cfg, profile, gp64, fp64);
    AttributeBackwardScanVolatileBarrierMems(cfg, profile, gp64, fp64);
    // Align invisible `NO_CONFLICT` `(clobber (reg:DI ...))` and reload
    // `(clobber/use (mem:DI ...))` markers synthesized by Stage 0 above on
    // blocks without remaining `SEQUENCE`s to post-`sched2` order (`sched.c`).
    if (ParseCompilationProfileFlags(profile).RunsSched2() && !gp64) {
      RealignNoConflictClobbersForSched2(cfg, gp64, fp64, &profile);
    }
    // Mirrors `final.c:1283-1295` erasing `NOTE_INSN_LOOP_BEG`/`NOTE_INSN_LOOP_END`
    // (`flow.c:438-444, 1400-1454`, `local-alloc.c:725, 888, 972`).
    RestoreStage0NaturalLoopNotes(cfg);
  }
  return true;
}

}  // namespace

RtlControlFlowGraph InvertFinalScanInsnLinesToCfg(
    absl::Span<const std::string> asm_lines, const RtlSidebandState& sideband,
    absl::Span<const Stage0ResolvedJumpTable> jump_tables,
    absl::Span<const Stage0ConstantPoolEntry> constant_pool, const CompilationProfile* profile) {
  if (asm_lines.empty()) {
    return {};
  }

  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kDbr;
  cfg.sideband = sideband;

  bool gp64 = false;
  bool fp64 = false;
  if (profile != nullptr) {
    DetectMipsRegisterWidthFlags(cfg, profile, &gp64, &fp64);
  } else {
    for (const std::string& ln : asm_lines) {
      if (absl::StartsWith(ln, "dadd") || absl::StartsWith(ln, "dsll") ||
          absl::StartsWith(ln, "dsrl") || absl::StartsWith(ln, "dsra") ||
          absl::StartsWith(ln, "dmtc1") || absl::StartsWith(ln, "dmfc1") ||
          absl::StartsWith(ln, "ld\t") || absl::StartsWith(ln, "ld ") ||
          absl::StartsWith(ln, "sd\t") || absl::StartsWith(ln, "sd ")) {
        fp64 = true;
        break;
      }
    }
  }

  std::vector<RtlBasicBlock> blocks;
  absl::btree_map<std::string, size_t> label_to_block;
  if (!ParseAsmLinesIntoStage0Blocks(asm_lines, jump_tables, fp64, &blocks, &label_to_block)) {
    return {};
  }
  ResolveBlockLabelsSuccessorsAndJumpTables(jump_tables, constant_pool, label_to_block, &blocks,
                                            &cfg.sideband);
  cfg.rpo_blocks = std::move(blocks);

  if (profile != nullptr) {
    if (!RunStage0PostParseCanonicalizations(&cfg, *profile)) {
      return {};
    }
  } else {
    UpgradeCallReturnValues(&cfg);
  }
  CanonicalizeCfgLabels(&cfg);
  return cfg;
}

bool RestoreAlterSubregNarrowingOperandsOnCfg(RtlControlFlowGraph* cfg,
                                              const CompilationProfile& profile,
                                              bool di_compare_only) {
  return cfg != nullptr && RestoreAlterSubregNarrowingOperands(cfg, profile, di_compare_only);
}

}  // namespace rom_nom_nom::lifter
