#include "lifter/expand_function_end_model.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"
#include "absl/status/statusor.h"
#include "absl/strings/ascii.h"
#include "absl/strings/match.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/types/span.h"
#include "core/c_ast.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "lifter/combine_model.h"
#include "lifter/virtual_regs_model.h"

namespace rom_nom_nom::lifter::expand_function_end_model {
namespace {

constexpr int kBiggestAlignmentBits = 64;
constexpr int kBiggestFieldAlignmentBits = 64;
constexpr int kStructureSizeBoundaryBits = 8;
constexpr int kMaxFixedModeSizeBits = 64;
constexpr int kMaxArgsInRegisters = 4;

// -----------------------------------------------------------------------------
// GCC 2.7.2 MIPS Type Layout & ABI Helpers (`stor-layout.c`, `c-decl.c`,
// `function.c`, `expr.c`, `config/mips/mips.{h,c}`)
// -----------------------------------------------------------------------------

struct GccTypeLayout {
  enum class Kind {
    kVoid,
    kInteger,
    kReal,
    kPointer,
    kArray,
    kRecord,
    kUnion,
    kFunction,
  };
  Kind kind = Kind::kInteger;
  RtlMachineMode mode = RtlMachineMode::kSi;
  int64_t size_bits = 32;
  int align_bits = 32;
  int precision_bits = 32;
  bool is_unsigned = false;
  bool no_force_blk = false;
  bool has_volatile_field = false;
};

struct LoweredTypeLayout {
  GccTypeLayout layout;
  bool top_const = false;
  bool top_volatile = false;
};

struct LayoutCache {
  absl::btree_map<std::string, GccTypeLayout> by_tag;
  absl::btree_map<const CRecordType*, GccTypeLayout> by_anon_ptr;
  absl::btree_set<const CRecordType*> active_stack;
  absl::btree_set<const CFunctionType*> active_func_stack;
};

std::string NormalizeRecordTag(std::string_view raw_tag) {
  std::string_view s = absl::StripAsciiWhitespace(raw_tag);
  if (absl::StartsWith(s, "struct ")) {
    s = absl::StripAsciiWhitespace(s.substr(7));
  } else if (absl::StartsWith(s, "union ")) {
    s = absl::StripAsciiWhitespace(s.substr(6));
  }
  return std::string(s);
}

bool IsVoidParamType(const CType& type) {
  return type.pointer_depth == 0 && type.record_type == nullptr && type.function_type == nullptr &&
         type.array_dimensions.empty() && absl::StripAsciiWhitespace(type.name) == "void";
}

// Mirrors `stor-layout.c:142-160` (`mode_for_size(..., MODE_INT, limit)`).
RtlMachineMode ModeForSizeInt(int64_t size_bits, bool limit) {
  if (limit && size_bits > kMaxFixedModeSizeBits) {
    return RtlMachineMode::kBlk;
  }
  switch (size_bits) {
    case 8:
      return RtlMachineMode::kQi;
    case 16:
      return RtlMachineMode::kHi;
    case 32:
      return RtlMachineMode::kSi;
    case 64:
      return RtlMachineMode::kDi;
    case 128:
      return RtlMachineMode::kTi;
    default:
      return RtlMachineMode::kBlk;
  }
}

int ModeBitSize(RtlMachineMode mode) {
  switch (mode) {
    case RtlMachineMode::kQi:
      return 8;
    case RtlMachineMode::kHi:
      return 16;
    case RtlMachineMode::kSi:
    case RtlMachineMode::kSf:
      return 32;
    case RtlMachineMode::kDi:
    case RtlMachineMode::kDf:
      return 64;
    case RtlMachineMode::kTi:
    case RtlMachineMode::kTf:
      return 128;
    default:
      return 0;
  }
}

int ModeAlignmentBits(RtlMachineMode mode) {
  const int bits = ModeBitSize(mode);
  return bits > 0 ? std::min(kBiggestAlignmentBits, bits) : 8;
}

int64_t SaturatingAddInt64(int64_t a, int64_t b) {
  if (b > 0 && a > std::numeric_limits<int64_t>::max() - b) {
    return std::numeric_limits<int64_t>::max();
  }
  if (b < 0 && a < std::numeric_limits<int64_t>::min() - b) {
    return std::numeric_limits<int64_t>::min();
  }
  return a + b;
}

int64_t SaturatingMulInt64(int64_t a, size_t b) {
  if (a <= 0 || b == 0) {
    return 0;
  }
  const uint64_t max_i64 = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
  if (b > max_i64 / static_cast<uint64_t>(a)) {
    return std::numeric_limits<int64_t>::max();
  }
  return static_cast<int64_t>(static_cast<uint64_t>(a) * b);
}

int64_t RoundUpBits(int64_t value, int align_bits) {
  if (align_bits <= 1 || value <= 0) {
    return value;
  }
  const int64_t rem = value % align_bits;
  if (rem == 0) {
    return value;
  }
  return SaturatingAddInt64(value, align_bits - rem);
}

GccTypeLayout ApplyArrayDimensions(GccTypeLayout elem, absl::Span<const size_t> dims) {
  for (auto it = dims.rbegin(); it != dims.rend(); ++it) {
    if (*it == 0) {
      continue;
    }
    GccTypeLayout arr;
    arr.kind = GccTypeLayout::Kind::kArray;
    arr.size_bits = SaturatingMulInt64(elem.size_bits, *it);
    arr.align_bits = std::max(elem.align_bits, 8);
    arr.mode = RtlMachineMode::kBlk;
    arr.no_force_blk = false;
    // `C_TYPE_FIELDS_VOLATILE` (`c-decl.c:5486-5487`, `c-tree.h:77`) is only set
    // on `RECORD_TYPE`/`UNION_TYPE`, never propagated onto `ARRAY_TYPE`.
    arr.has_volatile_field = false;
    // Mirrors `stor-layout.c:804-823`.
    if (elem.mode != RtlMachineMode::kBlk || elem.no_force_blk) {
      arr.mode = ModeForSizeInt(arr.size_bits, /*limit=*/true);
      if (arr.align_bits < kBiggestAlignmentBits && arr.align_bits < arr.size_bits &&
          arr.mode != RtlMachineMode::kBlk) {
        arr.no_force_blk = true;
        arr.mode = RtlMachineMode::kBlk;
      }
    }
    if (arr.mode != RtlMachineMode::kBlk && arr.mode != RtlMachineMode::kVoid) {
      arr.align_bits = ModeAlignmentBits(arr.mode);
    }
    elem = arr;
  }
  return elem;
}

GccTypeLayout MakePointerLayout(const ExpandFunctionEndTargetConfig& cfg) {
  GccTypeLayout ptr;
  ptr.kind = GccTypeLayout::Kind::kPointer;
  ptr.mode = cfg.Pmode();
  ptr.size_bits = cfg.PointerSizeBits();
  ptr.align_bits = cfg.PointerBoundaryBits();
  ptr.precision_bits = cfg.PointerSizeBits();
  ptr.is_unsigned = true;
  return ptr;
}

LoweredTypeLayout LowerCTypeLayout(const CType& c_type, const ExpandFunctionEndTargetConfig& cfg,
                                   LayoutCache* cache);

struct FieldLayoutState {
  std::string name;
  GccTypeLayout type;
  bool decl_packed = false;
  bool decl_bit_field = false;
  bool decl_bit_field_type = false;
  int decl_field_size = 0;
  int decl_align = 1;
  bool has_decl_size = false;
  int64_t decl_size = 0;
  RtlMachineMode decl_mode = RtlMachineMode::kSi;
  int64_t bitpos = 0;
};

// Mirrors `stor-layout.c:208-285` (`layout_decl` on `FIELD_DECL`).
void LayoutFieldDecl(FieldLayoutState* f, int64_t known_align,
                     const ExpandFunctionEndTargetConfig& cfg) {
  f->decl_mode = f->type.mode;
  if (!f->has_decl_size) {
    f->decl_size = f->type.size_bits;
    f->has_decl_size = true;
  }
  if (f->decl_bit_field) {
    f->decl_size = f->decl_field_size;
  } else if (f->decl_align == 0 || (!f->decl_packed && f->type.align_bits > f->decl_align)) {
    f->decl_align = f->type.align_bits;
  }
  f->decl_bit_field_type = f->decl_bit_field;
  if (cfg.flag_pack_struct) {
    f->decl_align = std::min(f->decl_align, cfg.BitsPerUnit());
  }
  if (f->decl_bit_field) {
    const RtlMachineMode xmode = ModeForSizeInt(f->decl_size, /*limit=*/true);
    if (xmode != RtlMachineMode::kBlk && (known_align % ModeAlignmentBits(xmode)) == 0) {
      f->decl_align = std::max(ModeAlignmentBits(xmode), f->decl_align);
      f->decl_mode = xmode;
      f->decl_size = ModeBitSize(xmode);
      f->decl_bit_field = false;
    }
  }
}

// Mirrors `c-decl.c:5464-5615` and `stor-layout.c:300-647, 827-925, 986-991`.
GccTypeLayout LayoutRecordOrUnion(const CRecordType& record,
                                  const ExpandFunctionEndTargetConfig& cfg, LayoutCache* cache) {
  const std::string tag_key = record.tag.empty() ? std::string() : NormalizeRecordTag(record.tag);
  if (!tag_key.empty()) {
    if (auto it = cache->by_tag.find(tag_key); it != cache->by_tag.end()) {
      return it->second;
    }
  } else if (auto it = cache->by_anon_ptr.find(&record); it != cache->by_anon_ptr.end()) {
    return it->second;
  }

  GccTypeLayout result;
  result.kind = record.is_union ? GccTypeLayout::Kind::kUnion : GccTypeLayout::Kind::kRecord;
  result.mode = RtlMachineMode::kBlk;
  result.size_bits = 0;
  result.align_bits = kStructureSizeBoundaryBits;

  if (!cache->active_stack.insert(&record).second) {
    return result;
  }

  // Prepare deduplicated field list matching `c-decl.c:5464-5608`.
  std::vector<FieldLayoutState> fields;
  absl::btree_set<std::string> seen_names;
  for (const CRecordField& raw_field : record.fields) {
    LoweredTypeLayout lowered = LowerCTypeLayout(raw_field.type, cfg, cache);
    if (lowered.top_volatile) {
      result.has_volatile_field = true;
    }
    if (!raw_field.name.empty() && !seen_names.insert(raw_field.name).second) {
      continue;
    }
    GccTypeLayout ftype = lowered.layout;
    if (raw_field.type.array_dimensions.empty() && !raw_field.array_dimensions.empty()) {
      ftype = ApplyArrayDimensions(ftype, raw_field.array_dimensions);
    }

    FieldLayoutState st;
    st.name = raw_field.name;
    st.type = ftype;
    st.decl_packed = record.is_packed;
    st.decl_align = 1;  // `tree.c:1062` (`make_node(FIELD_DECL)`).

    bool valid_bitfield = false;
    int bf_width = 0;
    if (raw_field.bitfield_width.has_value()) {
      bf_width = *raw_field.bitfield_width;
      if (ftype.kind == GccTypeLayout::Kind::kInteger && bf_width >= 0 &&
          bf_width <= ftype.precision_bits && (bf_width != 0 || raw_field.name.empty())) {
        valid_bitfield = true;
      }
    }
    if (valid_bitfield) {
      st.decl_field_size = bf_width;
      st.decl_bit_field = true;
      if (bf_width == 0) {
        st.decl_align = std::max(st.decl_align, cfg.EmptyFieldBoundaryBits());
        st.decl_align = std::max(st.decl_align, ftype.align_bits);
      }
    } else {
      const int min_align = st.decl_packed ? cfg.BitsPerUnit() : ftype.align_bits;
      st.decl_align = std::max(st.decl_align, min_align);
    }
    fields.push_back(std::move(st));
  }

  if (!record.is_union) {
    // `stor-layout.c:300-549` (`layout_record`).
    int record_align = kStructureSizeBoundaryBits;
    int64_t const_size = 0;
    for (FieldLayoutState& f : fields) {
      const int64_t known_align = const_size;
      int desired_align = f.decl_packed ? f.decl_align : 0;
      LayoutFieldDecl(&f, known_align, cfg);
      if (!f.decl_packed) {
        desired_align = f.decl_align;
      }
      desired_align = std::min(desired_align, kBiggestFieldAlignmentBits);

      // `stor-layout.c:365-392` (`PCC_BITFIELD_TYPE_MATTERS == 1`).
      if (f.decl_bit_field_type && f.type.size_bits != 0) {
        if (f.decl_size != 0) {
          record_align = std::max(record_align, desired_align);
        } else if (!f.decl_packed) {
          desired_align = f.type.align_bits;
        }
        if (!f.name.empty()) {
          int type_align = f.type.align_bits;
          if (cfg.flag_pack_struct) {
            type_align = std::min(type_align, cfg.BitsPerUnit());
          }
          record_align = std::max(record_align, type_align);
        }
      } else {
        record_align = std::max(record_align, desired_align);
      }

      if (desired_align > 0 && (const_size % desired_align) != 0) {
        const_size = RoundUpBits(const_size, desired_align);
      }

      // `stor-layout.c:420-445`: non-packed bitfield cannot span its type's alignment unit.
      if (f.decl_bit_field_type && !f.decl_packed && !cfg.flag_pack_struct && f.decl_size != 0) {
        const int type_align = f.type.align_bits;
        if (type_align > 0 && (const_size / type_align) !=
                                  (SaturatingAddInt64(const_size, f.decl_size - 1) / type_align)) {
          const_size = RoundUpBits(const_size, type_align);
        }
      }

      f.bitpos = const_size;
      if (known_align != const_size) {
        LayoutFieldDecl(&f, const_size, cfg);
      }
      const_size = SaturatingAddInt64(const_size, f.decl_size);
    }

    result.align_bits = std::max(1, record_align);
    result.size_bits = RoundUpBits(const_size, result.align_bits);

    // `stor-layout.c:829-882` (`RECORD_TYPE` mode & `TYPE_NO_FORCE_BLK`).
    result.mode = RtlMachineMode::kBlk;
    result.no_force_blk = false;
    bool record_lost = false;
    const int64_t bpw = cfg.BitsPerWord();
    for (const FieldLayoutState& f : fields) {
      if (f.type.mode == RtlMachineMode::kBlk && !f.type.no_force_blk) {
        record_lost = true;
        break;
      }
      const int64_t end_bit = SaturatingAddInt64(SaturatingAddInt64(f.bitpos, f.decl_size), -1);
      if ((f.bitpos / bpw) != (end_bit / bpw) && (f.decl_size % bpw) == 0) {
        record_lost = true;
        break;
      }
    }
    if (!record_lost) {
      result.mode = ModeForSizeInt(result.size_bits, /*limit=*/true);
      if (result.align_bits < kBiggestAlignmentBits && result.align_bits < result.size_bits) {
        if (result.mode != RtlMachineMode::kBlk) {
          result.no_force_blk = true;
        }
        result.mode = RtlMachineMode::kBlk;
      }
    }
  } else {
    // `stor-layout.c:558-647` (`layout_union`).
    int union_align = kStructureSizeBoundaryBits;
    int64_t const_size = 0;
    for (FieldLayoutState& f : fields) {
      LayoutFieldDecl(&f, /*known_align=*/0, cfg);
      f.bitpos = 0;
      union_align = std::max(union_align, f.decl_align);
      // `stor-layout.c:596-597`: `PCC_BITFIELD_TYPE_MATTERS` applies unconditionally in unions.
      if (f.decl_bit_field_type) {
        union_align = std::max(union_align, f.type.align_bits);
      }
      const_size = std::max(const_size, f.decl_size);
    }

    result.align_bits = std::max(1, union_align);
    result.size_bits = RoundUpBits(RoundUpBits(const_size, cfg.BitsPerUnit()), result.align_bits);

    // `stor-layout.c:893-925` (`UNION_TYPE` mode: checks `STRICT_ALIGNMENT` upfront,
    // NEVER sets `TYPE_NO_FORCE_BLK = 1`, no word-crossing check).
    result.mode = RtlMachineMode::kBlk;
    result.no_force_blk = false;
    if (result.align_bits >= kBiggestAlignmentBits || result.align_bits >= result.size_bits) {
      bool union_lost = false;
      for (const FieldLayoutState& f : fields) {
        if (f.type.mode == RtlMachineMode::kBlk && !f.type.no_force_blk) {
          union_lost = true;
          break;
        }
      }
      if (!union_lost) {
        result.mode = ModeForSizeInt(result.size_bits, /*limit=*/true);
      }
    }
  }

  // `stor-layout.c:986-991`.
  if (result.mode != RtlMachineMode::kBlk && result.mode != RtlMachineMode::kVoid) {
    result.align_bits = ModeAlignmentBits(result.mode);
  }

  cache->active_stack.erase(&record);
  if (!tag_key.empty()) {
    cache->by_tag[tag_key] = result;
  } else {
    cache->by_anon_ptr[&record] = result;
  }
  return result;
}

void RegisterFunctionTypeLayouts(const CFunctionType& fn_type,
                                 const ExpandFunctionEndTargetConfig& cfg, LayoutCache* cache) {
  if (!cache->active_func_stack.insert(&fn_type).second) {
    return;
  }
  (void)LowerCTypeLayout(fn_type.return_type, cfg, cache);
  if (fn_type.is_prototyped) {
    const bool lone_void_param = !fn_type.is_variadic && fn_type.parameter_types.size() == 1 &&
                                 IsVoidParamType(fn_type.parameter_types[0]);
    if (!lone_void_param) {
      for (auto it = fn_type.parameter_types.rbegin(); it != fn_type.parameter_types.rend(); ++it) {
        (void)LowerCTypeLayout(*it, cfg, cache);
      }
    }
  }
  cache->active_func_stack.erase(&fn_type);
}

LoweredTypeLayout LowerCTypeLayout(const CType& c_type, const ExpandFunctionEndTargetConfig& cfg,
                                   LayoutCache* cache) {
  bool cur_const = c_type.is_const;
  bool cur_volatile = c_type.is_volatile;
  std::string_view base = absl::StripAsciiWhitespace(c_type.name);
  while (true) {
    if (absl::StartsWith(base, "const ")) {
      cur_const = true;
      base = absl::StripAsciiWhitespace(base.substr(6));
    } else if (absl::StartsWith(base, "volatile ")) {
      cur_volatile = true;
      base = absl::StripAsciiWhitespace(base.substr(9));
    } else {
      break;
    }
  }

  GccTypeLayout t;
  if (c_type.pointer_depth > 0) {
    // Still register any non-active nested record or function signature types in `cache`
    // so sibling fields and later tag-only references find their layouts
    // (`gcc_context.cc:1284-1287`), without recursing into self-referential pointer fields.
    if (c_type.record_type != nullptr && !cache->active_stack.contains(c_type.record_type.get())) {
      LayoutRecordOrUnion(*c_type.record_type, cfg, cache);
    } else if (c_type.function_type != nullptr) {
      RegisterFunctionTypeLayouts(*c_type.function_type, cfg, cache);
    }
    t = MakePointerLayout(cfg);
    if (c_type.pointer_depth - 1 < static_cast<int>(c_type.pointer_qualifiers.size())) {
      cur_const = c_type.pointer_qualifiers[c_type.pointer_depth - 1].is_const;
      cur_volatile = c_type.pointer_qualifiers[c_type.pointer_depth - 1].is_volatile;
    } else {
      cur_const = false;
      cur_volatile = false;
    }
  } else if (c_type.record_type != nullptr) {
    t = LayoutRecordOrUnion(*c_type.record_type, cfg, cache);
  } else if (c_type.function_type != nullptr) {
    RegisterFunctionTypeLayouts(*c_type.function_type, cfg, cache);
    t.kind = GccTypeLayout::Kind::kFunction;
    t.size_bits = 2 * cfg.PointerSizeBits();
    t.mode = ModeForSizeInt(t.size_bits, /*limit=*/false);
    t.align_bits = ModeAlignmentBits(t.mode);
    t.precision_bits = 0;
  } else if (base == "void") {
    t.kind = GccTypeLayout::Kind::kVoid;
    t.mode = RtlMachineMode::kVoid;
    t.size_bits = 0;
    t.align_bits = 8;
    t.precision_bits = 0;
  } else if (base == "char") {
    t = {GccTypeLayout::Kind::kInteger, RtlMachineMode::kQi, 8, 8, 8, false, false, false};
  } else if (base == "va_list" || base == "__gnuc_va_list") {
    t = MakePointerLayout(cfg);
  } else if (base == "s8" || base == "signed char" || base == "int8_t") {
    t = {GccTypeLayout::Kind::kInteger, RtlMachineMode::kQi, 8, 8, 8, false, false, false};
  } else if (base == "u8" || base == "unsigned char" || base == "uint8_t") {
    t = {GccTypeLayout::Kind::kInteger, RtlMachineMode::kQi, 8, 8, 8, true, false, false};
  } else if (base == "s16" || base == "short" || base == "short int" || base == "signed short" ||
             base == "int16_t") {
    t = {GccTypeLayout::Kind::kInteger, RtlMachineMode::kHi, 16, 16, 16, false, false, false};
  } else if (base == "u16" || base == "unsigned short" || base == "short unsigned int" ||
             base == "uint16_t") {
    t = {GccTypeLayout::Kind::kInteger, RtlMachineMode::kHi, 16, 16, 16, true, false, false};
  } else if (base == "s32" || base == "int" || base == "signed int" || base == "int32_t") {
    const int bits = cfg.IntSizeBits();
    t = {GccTypeLayout::Kind::kInteger, cfg.IntMode(), bits, bits, bits, false, false, false};
  } else if (base == "u32" || base == "unsigned int" || base == "unsigned" || base == "uint32_t") {
    const int bits = cfg.IntSizeBits();
    t = {GccTypeLayout::Kind::kInteger, cfg.IntMode(), bits, bits, bits, true, false, false};
  } else if (base == "long" || base == "long int" || base == "signed long") {
    const int bits = cfg.combine_cfg.target_long64 ? 64 : 32;
    const RtlMachineMode mode =
        cfg.combine_cfg.target_long64 ? RtlMachineMode::kDi : RtlMachineMode::kSi;
    t = {GccTypeLayout::Kind::kInteger, mode, bits, bits, bits, false, false, false};
  } else if (base == "unsigned long" || base == "long unsigned int") {
    const int bits = cfg.combine_cfg.target_long64 ? 64 : 32;
    const RtlMachineMode mode =
        cfg.combine_cfg.target_long64 ? RtlMachineMode::kDi : RtlMachineMode::kSi;
    t = {GccTypeLayout::Kind::kInteger, mode, bits, bits, bits, true, false, false};
  } else if (base == "s64" || base == "long long" || base == "long long int" || base == "int64_t") {
    t = {GccTypeLayout::Kind::kInteger, RtlMachineMode::kDi, 64, 64, 64, false, false, false};
  } else if (base == "u64" || base == "unsigned long long" || base == "long long unsigned int" ||
             base == "uint64_t") {
    t = {GccTypeLayout::Kind::kInteger, RtlMachineMode::kDi, 64, 64, 64, true, false, false};
  } else if (base == "f32" || base == "float") {
    t = {GccTypeLayout::Kind::kReal, RtlMachineMode::kSf, 32, 32, 32, false, false, false};
  } else if (base == "f64" || base == "double") {
    t = {GccTypeLayout::Kind::kReal, RtlMachineMode::kDf, 64, 64, 64, false, false, false};
  } else {
    const std::string tag_key = NormalizeRecordTag(base);
    if (auto it = cache->by_tag.find(tag_key); it != cache->by_tag.end()) {
      t = it->second;
    } else {
      const int bits = cfg.IntSizeBits();
      t = {GccTypeLayout::Kind::kInteger, cfg.IntMode(), bits, bits, bits, false, false, false};
    }
  }

  if (!c_type.array_dimensions.empty()) {
    t = ApplyArrayDimensions(t, c_type.array_dimensions);
  }
  return LoweredTypeLayout{.layout = t, .top_const = cur_const, .top_volatile = cur_volatile};
}

// Mirrors `gcc_context.cc:1218-1238` (`DecayParamType`).
void DecayParamLayout(LoweredTypeLayout* lowered, const ExpandFunctionEndTargetConfig& cfg) {
  if (lowered->layout.kind == GccTypeLayout::Kind::kArray ||
      lowered->layout.kind == GccTypeLayout::Kind::kFunction) {
    lowered->layout = MakePointerLayout(cfg);
    lowered->top_const = false;
    lowered->top_volatile = false;
  }
}

bool AggregateValuePFromLayout(const GccTypeLayout& layout,
                               const ExpandFunctionEndTargetConfig& cfg) {
  if (layout.mode == RtlMachineMode::kBlk) {
    return true;
  }
  const bool is_aggregate =
      (layout.kind == GccTypeLayout::Kind::kRecord || layout.kind == GccTypeLayout::Kind::kUnion ||
       layout.kind == GccTypeLayout::Kind::kArray);
  return cfg.flag_pcc_struct_return && is_aggregate;
}

// Mirrors `function.c:3158-3912`, `expr.c:1743-1768`, `expr.h:180-223`, and
// `config/mips/mips.c:2747-3027` for all optimization levels (`-O0` and `-O1+`).
std::vector<AssignParmsPseudoSlot> ComputeAssignParmsAllSlots(
    const FunctionDeclaration& func_decl, const ExpandFunctionEndTargetConfig& cfg,
    bool* out_returns_struct, bool* out_has_small_struct_arg, LayoutCache* cache) {
  const LoweredTypeLayout ret_lowered = LowerCTypeLayout(func_decl.ReturnType(), cfg, cache);
  const bool returns_struct = AggregateValuePFromLayout(ret_lowered.layout, cfg);
  if (out_returns_struct != nullptr) {
    *out_returns_struct = returns_struct;
  }
  if (out_has_small_struct_arg != nullptr) {
    *out_has_small_struct_arg = false;
  }

  struct ParmSpec {
    GccTypeLayout nominal;
    GccTypeLayout passed;
    bool top_volatile = false;
    bool is_register = false;
    bool is_result_decl = false;
  };
  std::vector<ParmSpec> parms;
  if (returns_struct) {
    const GccTypeLayout ptr_layout = MakePointerLayout(cfg);
    parms.push_back(ParmSpec{
        .nominal = ptr_layout,
        .passed = ptr_layout,
        .top_volatile = false,
        .is_register = false,
        .is_result_decl = true,
    });
  }

  const int int_bits = cfg.IntSizeBits();
  const RtlMachineMode int_mode = cfg.IntMode();
  const bool has_lone_void = !func_decl.IsVariadic() && func_decl.Parameters().size() == 1 &&
                             IsVoidParamType(func_decl.Parameters()[0].type);
  if (!has_lone_void) {
    for (const CParameter& p : func_decl.Parameters()) {
      LoweredTypeLayout lowered = LowerCTypeLayout(p.type, cfg, cache);
      DecayParamLayout(&lowered, cfg);
      GccTypeLayout passed = lowered.layout;
      // Mirrors `gcc_context.cc:1684-1690` (`PROMOTE_PROTOTYPES`).
      if (passed.kind == GccTypeLayout::Kind::kInteger && passed.precision_bits < int_bits) {
        passed = {GccTypeLayout::Kind::kInteger,
                  int_mode,
                  int_bits,
                  int_bits,
                  int_bits,
                  false,
                  false,
                  false};
      }
      if (out_has_small_struct_arg != nullptr && (passed.kind == GccTypeLayout::Kind::kRecord ||
                                                  passed.kind == GccTypeLayout::Kind::kUnion)) {
        const int64_t tsz = passed.size_bits / 8;
        if (tsz > 0 && tsz < 4) {
          *out_has_small_struct_arg = true;
        }
      }
      parms.push_back(ParmSpec{
          .nominal = lowered.layout,
          .passed = passed,
          .top_volatile = lowered.top_volatile,
          .is_register = p.is_register,
          .is_result_decl = false,
      });
    }
  }

  std::vector<AssignParmsPseudoSlot> slots;
  int next_regno = kMipsFirstUserPseudoRegister;
  int arg_words = 0;
  const int units_per_word = cfg.UnitsPerWord();
  const int parm_boundary_bytes = cfg.ParmBoundaryBits() / 8;

  for (const ParmSpec& parm : parms) {
    const RtlMachineMode nominal_mode = parm.nominal.mode;
    const RtlMachineMode passed_mode = parm.passed.mode;
    if (nominal_mode == RtlMachineMode::kVoid) {
      continue;
    }
    const RtlMachineMode promoted_mode = passed_mode;
    const int64_t byte_size = parm.passed.size_bits / 8;

    // `mips.c:2850-2944` (`function_arg` alignment).
    if (!cfg.combine_cfg.target_64bit) {
      if (promoted_mode == RtlMachineMode::kDf || promoted_mode == RtlMachineMode::kDi) {
        arg_words += (arg_words & 1);
      } else if (promoted_mode == RtlMachineMode::kBlk &&
                 parm.passed.align_bits > cfg.BitsPerWord()) {
        arg_words += (arg_words & 1);
      }
    }
    bool entry_parm_in_reg = (arg_words < kMaxArgsInRegisters);

    // `expr.h:180-223` (`MUST_PASS_IN_STACK`) & `function.c:3413`.
    if (promoted_mode == RtlMachineMode::kBlk && (byte_size % parm_boundary_bytes) != 0) {
      const bool pad_downward =
          cfg.combine_cfg.target_big_endian && (byte_size < parm_boundary_bytes);
      const bool must_pass_in_stack = cfg.combine_cfg.target_big_endian ? !pad_downward : false;
      if (must_pass_in_stack) {
        entry_parm_in_reg = false;
      }
    }

    // `mips.c:2989-3027` (`function_arg_partial_nregs`) & `function.c:3425-3443`.
    if (entry_parm_in_reg) {
      const int64_t words =
          (promoted_mode == RtlMachineMode::kBlk)
              ? ((byte_size + units_per_word - 1) / units_per_word)
              : ((ModeBitSize(promoted_mode) / 8 + units_per_word - 1) / units_per_word);
      if (words + arg_words > kMaxArgsInRegisters) {
        entry_parm_in_reg = false;
      }
    }

    // `mips.c:2791-2844` (`function_arg_advance`).
    switch (promoted_mode) {
      case RtlMachineMode::kBlk:
        arg_words += static_cast<int>((byte_size + units_per_word - 1) / units_per_word);
        break;
      case RtlMachineMode::kSf:
      case RtlMachineMode::kQi:
      case RtlMachineMode::kHi:
      case RtlMachineMode::kSi:
        arg_words += 1;
        break;
      case RtlMachineMode::kDf:
      case RtlMachineMode::kDi:
        arg_words += (cfg.combine_cfg.target_64bit ? 1 : 2);
        break;
      default:
        break;
    }

    // `function.c:3564-3887`.
    if (nominal_mode == RtlMachineMode::kBlk) {
      if (entry_parm_in_reg && byte_size > 0 && byte_size < units_per_word &&
          cfg.combine_cfg.target_big_endian) {
        // `expr.c:1754-1768`: `move_block_from_reg` -> `expand_shift(LSHIFT_EXPR, word_mode, ...)`.
        slots.push_back(AssignParmsPseudoSlot{
            .regno = next_regno++,
            .mode = cfg.WordMode(),
            .user_var = false,
        });
      }
      continue;
    }

    const bool needs_trunc_temp =
        cfg.combine_cfg.target_64bit && promoted_mode == RtlMachineMode::kDi &&
        (nominal_mode == RtlMachineMode::kQi || nominal_mode == RtlMachineMode::kHi ||
         nominal_mode == RtlMachineMode::kSi);
    const bool forced_to_stack =
        (cfg.obey_regdecls && !parm.is_register) || parm.top_volatile ||
        parm.nominal.has_volatile_field ||
        (cfg.flag_float_store && parm.nominal.kind == GccTypeLayout::Kind::kReal);
    if (!forced_to_stack || parm.is_result_decl) {
      slots.push_back(AssignParmsPseudoSlot{
          .regno = next_regno++,
          .mode = nominal_mode,
          .user_var = true,
      });
      if (nominal_mode != passed_mode) {
        slots.push_back(AssignParmsPseudoSlot{
            .regno = next_regno++,
            .mode = promoted_mode,
            .user_var = false,
        });
        if (needs_trunc_temp) {
          slots.push_back(AssignParmsPseudoSlot{
              .regno = next_regno++,
              .mode = nominal_mode,
              .user_var = false,
          });
        }
      }
    } else if (promoted_mode != nominal_mode) {
      slots.push_back(AssignParmsPseudoSlot{
          .regno = next_regno++,
          .mode = promoted_mode,
          .user_var = false,
      });
      if (needs_trunc_temp) {
        slots.push_back(AssignParmsPseudoSlot{
            .regno = next_regno++,
            .mode = nominal_mode,
            .user_var = false,
        });
      }
    }
  }
  return slots;
}

// Mirrors GCC 2.7.2 `varasm.c:379-445` (`decode_reg_name`) on MIPS
// (`config/mips/mips.c:239-265, 3351-3352` `mips_reg_names` / `mips_sw_reg_names`,
// `config/mips/mips.h:3162-3232` `ADDITIONAL_REGISTER_NAMES`).
bool IsValidMipsDecodeRegName(std::string_view spec, bool target_name_regs) {
  if (spec.empty()) {
    return false;
  }
  if (spec.front() == '%' || spec.front() == '#') {
    spec.remove_prefix(1);
  }
  if (spec.empty()) {
    return false;
  }
  // `varasm.c:411-421`: bare decimal digits matching `[0, FIRST_PSEUDO_REGISTER)`,
  // clamped to avoid signed overflow UB.
  bool all_digits = true;
  int numeric = 0;
  for (char c : spec) {
    if (c < '0' || c > '9') {
      all_digits = false;
      break;
    }
    if (numeric < kMipsFirstVirtualRegister) {
      numeric = numeric * 10 + (c - '0');
    }
  }
  if (all_digits) {
    return numeric >= 0 && numeric < kMipsFirstVirtualRegister;
  }
  // Exact union of default `mips_reg_names` (`mips.c:239-250`) and
  // `ADDITIONAL_REGISTER_NAMES` (`mips.h:3162-3232`).
  static constexpr std::string_view kValidMipsRegNames[] = {
      // `$0`..`$31` (`mips_reg_names` `$0`..`$28`, `$31` + `ADDITIONAL_REGISTER_NAMES` `$0`..`$31`)
      "$0", "$1", "$2", "$3", "$4", "$5", "$6", "$7", "$8", "$9", "$10", "$11", "$12", "$13", "$14",
      "$15", "$16", "$17", "$18", "$19", "$20", "$21", "$22", "$23", "$24", "$25", "$26", "$27",
      "$28", "$29", "$30", "$31",
      // `$f0`..`$f31` (`mips_reg_names`)
      "$f0", "$f1", "$f2", "$f3", "$f4", "$f5", "$f6", "$f7", "$f8", "$f9", "$f10", "$f11", "$f12",
      "$f13", "$f14", "$f15", "$f16", "$f17", "$f18", "$f19", "$f20", "$f21", "$f22", "$f23",
      "$f24", "$f25", "$f26", "$f27", "$f28", "$f29", "$f30", "$f31",
      // Named entries in `mips_reg_names`
      "$sp", "$fp", "hi", "lo", "accum", "$fcr31",
      // Named entries in `ADDITIONAL_REGISTER_NAMES`
      "at", "v0", "v1", "a0", "a1", "a2", "a3", "t0", "t1", "t2", "t3", "t4", "t5", "t6", "t7",
      "s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "t8", "t9", "k0", "k1", "gp", "sp", "fp",
      "ra", "cc"};
  for (std::string_view valid : kValidMipsRegNames) {
    if (spec == valid) {
      return true;
    }
  }
  if (target_name_regs) {
    // Under `-mrnames`, `mips.c:3352` overwrites `mips_reg_names` with `mips_sw_reg_names`.
    static constexpr std::string_view kMipsSwRegNames[] = {
        "$zero", "$at", "$v0", "$v1", "$a0", "$a1", "$a2", "$a3", "$t0", "$t1",
        "$t2",   "$t3", "$t4", "$t5", "$t6", "$t7", "$s0", "$s1", "$s2", "$s3",
        "$s4",   "$s5", "$s6", "$s7", "$t8", "$t9", "$k0", "$k1", "$gp", "$ra"};
    for (std::string_view valid : kMipsSwRegNames) {
      if (spec == valid) {
        return true;
      }
    }
  }
  return false;
}

// Collects pseudo registers allocated by `BeginFunctionFromAst(..., declare_body_locals=true)`
// (`gcc_context.cc:1520-1556, 1741-1751`, `stmt.c:3357-3391`), each marked `REG_USERVAR_P = 1`.
std::vector<AssignParmsPseudoSlot> CollectBodyLocalPseudoSlots(
    const FunctionDeclaration& func_decl, const ExpandFunctionEndTargetConfig& cfg, int first_regno,
    LayoutCache* cache) {
  std::vector<AssignParmsPseudoSlot> slots;
  if (!func_decl.HasBody()) {
    return slots;
  }
  int next_regno = first_regno;
  for (const auto& stmt : func_decl.Body().Statements()) {
    if (stmt == nullptr || stmt->Kind() != CStatementKind::kVariableDeclarationStatement) {
      continue;
    }
    const auto& vdecl = static_cast<const VariableDeclarationStatement&>(*stmt);
    LoweredTypeLayout lowered = LowerCTypeLayout(vdecl.Type(), cfg, cache);
    // Mirrors `gcc_context.cc:1526-1536`: apply legacy `ArraySize()` only when
    // `Type().array_dimensions` is empty and `*ArraySize() > 0`.
    if (vdecl.Type().array_dimensions.empty() && vdecl.ArraySize().has_value() &&
        *vdecl.ArraySize() > 0) {
      lowered.layout =
          ApplyArrayDimensions(lowered.layout, {static_cast<size_t>(*vdecl.ArraySize())});
    }
    const bool is_array = (lowered.layout.kind == GccTypeLayout::Kind::kArray);
    const bool is_register = (!is_array && vdecl.RegisterAnnotation().has_value());
    // Mirrors `gcc_context.cc:1549-1556`: pinned valid hard reg skips `expand_decl`.
    if (is_register && !vdecl.RegisterAnnotation()->empty() &&
        IsValidMipsDecodeRegName(*vdecl.RegisterAnnotation(), cfg.target_name_regs)) {
      continue;
    }
    // Mirrors `stmt.c:3357-3391`: `DECL_MODE != BLKmode`, not `-ffloat-store` real,
    // not volatile/addressable, and `(DECL_REGISTER || !obey_regdecls)`.
    if (lowered.layout.mode == RtlMachineMode::kBlk ||
        lowered.layout.mode == RtlMachineMode::kVoid || lowered.top_volatile ||
        lowered.layout.has_volatile_field ||
        (cfg.flag_float_store && lowered.layout.kind == GccTypeLayout::Kind::kReal) ||
        (!is_register && cfg.obey_regdecls)) {
      continue;
    }
    slots.push_back(AssignParmsPseudoSlot{
        .regno = next_regno++,
        .mode = lowered.layout.mode,
        .user_var = true,
    });
  }
  return slots;
}

// -----------------------------------------------------------------------------
// Structured RTL AST Helpers (Zero Raw String Surgery)
// -----------------------------------------------------------------------------

bool IsJumpPatternAst(const RtlExpr& pat) {
  if (pat.op == RtlOp::kReturn) {
    return true;
  }
  if (pat.IsSet() && pat.SetDest().op == RtlOp::kPc) {
    return true;
  }
  if (pat.op == RtlOp::kParallel && !pat.children.empty()) {
    const RtlExpr& first = pat.children[0];
    return first.op == RtlOp::kReturn || (first.IsSet() && first.SetDest().op == RtlOp::kPc);
  }
  return false;
}

bool IsTableJumpPatternAst(const RtlExpr& pat) {
  if (pat.op != RtlOp::kParallel) {
    return false;
  }
  bool has_pc_reg = false;
  bool has_use_label = false;
  for (const RtlExpr& child : pat.children) {
    if (child.IsSet() && child.SetDest().op == RtlOp::kPc && child.SetSrc().op == RtlOp::kReg) {
      has_pc_reg = true;
    } else if (child.op == RtlOp::kUse && !child.children.empty() &&
               child.children[0].op == RtlOp::kLabelRef) {
      has_use_label = true;
    }
  }
  return has_pc_reg && has_use_label;
}

std::string LabelRefTokenOf(const RtlExpr& label_ref) {
  if (!label_ref.str_val.empty()) {
    return label_ref.str_val;
  }
  return absl::StrCat(label_ref.int_val);
}

std::string ExtractTableJumpLabelTokenAst(const RtlExpr& pat) {
  if (pat.op != RtlOp::kParallel) {
    return "";
  }
  for (const RtlExpr& child : pat.children) {
    if (child.op == RtlOp::kUse && !child.children.empty() &&
        child.children[0].op == RtlOp::kLabelRef) {
      return LabelRefTokenOf(child.children[0]);
    }
  }
  return "";
}

bool IsUncondJumpOrReturnAst(const RtlExpr& pat) {
  if (pat.op == RtlOp::kReturn) {
    return true;
  }
  if (pat.IsSet() && pat.SetDest().op == RtlOp::kPc && pat.SetSrc().op == RtlOp::kLabelRef) {
    return true;
  }
  if (pat.op == RtlOp::kParallel && !pat.children.empty()) {
    const RtlExpr& first = pat.children[0];
    if (first.op == RtlOp::kReturn) {
      return true;
    }
    if (first.IsSet() && first.SetDest().op == RtlOp::kPc && first.SetSrc().op == RtlOp::kReg) {
      return true;
    }
  }
  return IsTableJumpPatternAst(pat);
}

bool ContainsReturnAst(const RtlExpr& pat) {
  bool found = false;
  pat.Visit([&](const RtlExpr& node) {
    if (node.op == RtlOp::kReturn) {
      found = true;
    }
  });
  return found;
}

void CollectLabelRefTokensAst(const RtlExpr& expr, std::vector<std::string>* out) {
  expr.Visit([&](const RtlExpr& node) {
    if (node.op == RtlOp::kLabelRef) {
      out->push_back(LabelRefTokenOf(node));
    }
  });
}

void CollectLabelRefTokensInNotes(absl::Span<const RtlRegNote> notes,
                                  std::vector<std::string>* out) {
  for (const RtlRegNote& note : notes) {
    if (note.list_op == RtlOp::kExprList) {
      CollectLabelRefTokensAst(note.datum, out);
    }
  }
}

void CollectLabelRefUidsAst(const RtlExpr& expr, std::vector<int>* out) {
  expr.Visit([&](const RtlExpr& node) {
    if (node.op == RtlOp::kLabelRef && node.int_val > 0) {
      out->push_back(static_cast<int>(node.int_val));
    }
  });
}

template <typename Fn>
void VisitExprMutable(RtlExpr* expr, Fn&& fn) {
  fn(expr);
  for (RtlExpr& child : expr->children) {
    VisitExprMutable(&child, fn);
  }
}

void RewriteNonTableJumpLabelRefsAst(RtlExpr* expr,
                                     const absl::btree_set<std::string>& table_tokens,
                                     std::string_view new_tok) {
  VisitExprMutable(expr, [&](RtlExpr* node) {
    if (node->op != RtlOp::kLabelRef) {
      return;
    }
    const std::string cur = LabelRefTokenOf(*node);
    if (table_tokens.contains(cur) || absl::StartsWith(cur, "__blk_")) {
      return;
    }
    node->str_val = std::string(new_tok);
    node->int_val = 0;
  });
}

struct CanonPseudoReg {
  RtlMachineMode mode = RtlMachineMode::kSi;
  std::string raw_mode;
  RtlFlags flags;
};

int SafeNextRegnoAfter(int current, int64_t r) {
  if (r < 0) {
    return current;
  }
  const int64_t cand =
      std::min<int64_t>(r + 1, static_cast<int64_t>(std::numeric_limits<int>::max()));
  return std::max(current, static_cast<int>(cand));
}

struct PseudoGapFill {
  int lo = 0;  // inclusive
  int hi = 0;  // exclusive
  RtlMachineMode mode = RtlMachineMode::kSi;
  std::string raw_mode;
};

// Mirrors `gcc_context.cc:2705-2720`: every occurrence of pseudo `r >= 68`
// ensures `[max_regno, r]` exists with `node.mode` and updates the shared
// canonical `regno_reg_rtx[r]` mode and sticky-ORs flags.
void UpdateCanonPseudoRegsFromExpr(const RtlExpr& expr,
                                   absl::btree_map<int, CanonPseudoReg>* canon_regs, int* max_regno,
                                   absl::btree_set<int>* ptr_regnos,
                                   std::vector<PseudoGapFill>* gap_fills) {
  expr.Visit([&](const RtlExpr& node) {
    if (node.op != RtlOp::kReg || node.IsArgPointerReg()) {
      return;
    }
    const int64_t raw_r = node.int_val;
    if (raw_r < kMipsFirstPseudoRegister || raw_r > std::numeric_limits<int>::max()) {
      return;
    }
    const int r = static_cast<int>(raw_r);
    if (r >= kMipsFirstUserPseudoRegister) {
      if (gap_fills != nullptr && r >= *max_regno) {
        gap_fills->push_back(PseudoGapFill{
            .lo = *max_regno,
            .hi = r,
            .mode = node.mode,
            .raw_mode = node.raw_mode,
        });
      }
      *max_regno = SafeNextRegnoAfter(*max_regno, r);
      if (node.flags.frame_related) {
        ptr_regnos->insert(r);
      }
    }
    CanonPseudoReg& entry = (*canon_regs)[r];
    entry.mode = node.mode;
    entry.raw_mode = node.raw_mode;
    entry.flags.in_struct |= node.flags.in_struct;
    entry.flags.volatil |= node.flags.volatil;
    entry.flags.unchanging |= node.flags.unchanging;
    entry.flags.integrated |= node.flags.integrated;
  });
}

void ApplyCanonPseudoRegsAndLabelsAst(RtlExpr* expr,
                                      const absl::btree_map<int, CanonPseudoReg>& canon_regs,
                                      const absl::btree_map<int, std::string>& uid_to_canon_label) {
  VisitExprMutable(expr, [&](RtlExpr* node) {
    if (node->op == RtlOp::kReg && !node->IsArgPointerReg() &&
        node->int_val >= kMipsFirstPseudoRegister &&
        node->int_val <= std::numeric_limits<int>::max()) {
      auto it = canon_regs.find(static_cast<int>(node->int_val));
      if (it != canon_regs.end()) {
        node->mode = it->second.mode;
        node->raw_mode = it->second.raw_mode;
        node->flags = it->second.flags;
        node->flags.frame_related = false;
      }
    } else if (node->op == RtlOp::kLabelRef && node->int_val > 0) {
      auto it = uid_to_canon_label.find(static_cast<int>(node->int_val));
      if (it != uid_to_canon_label.end()) {
        node->str_val = it->second;
        node->int_val = 0;
      }
    }
  });
}

// -----------------------------------------------------------------------------
// Simulated GCC Insn Chain (`MaterializeFromCfg` + `expand_function_end` +
// `DematerializeToCfg`)
// -----------------------------------------------------------------------------

struct ParsedBodyInsn {
  bool is_loop_note = false;
  RtlLoopNoteKind loop_note_kind = RtlLoopNoteKind::kLoopBeg;
  RtlPatternAndNotes pn;
};

struct SimChainNode {
  enum class Kind {
    kCodeLabel,
    kBarrier,
    kLoopNote,
    kInsn,
    kJumpInsn,
    kCallInsn,
    kAddrVecJump,
  };
  Kind kind = Kind::kInsn;
  int uid = 0;
  RtlLoopNoteKind loop_note_kind = RtlLoopNoteKind::kLoopBeg;
  RtlExpr pattern;
  std::vector<RtlRegNote> reg_notes;
  bool has_explicit_call_fusage = false;
  std::vector<RtlExpr> call_fusage;
  std::vector<int> addr_vec_label_uids;
};

bool ParseBodyCfgInstructions(const RtlControlFlowGraph& body_cfg,
                              std::vector<std::vector<ParsedBodyInsn>>* out_blocks,
                              std::string* error_detail) {
  out_blocks->assign(body_cfg.rpo_blocks.size(), {});
  for (size_t b = 0; b < body_cfg.rpo_blocks.size(); ++b) {
    const RtlBasicBlock& blk = body_cfg.rpo_blocks[b];
    (*out_blocks)[b].reserve(blk.instructions.size());
    for (size_t k = 0; k < blk.instructions.size(); ++k) {
      const bool has_rtl_insn = k < blk.rtl_insns.size();
      std::optional<RtlLoopNoteKind> loop_kind;
      if (has_rtl_insn && blk.rtl_insns[k].loop_note_kind.has_value()) {
        loop_kind = blk.rtl_insns[k].loop_note_kind;
      } else {
        loop_kind = ParseRtlLoopNoteKind(blk.instructions[k]);
      }
      if (loop_kind.has_value()) {
        (*out_blocks)[b].push_back(ParsedBodyInsn{
            .is_loop_note = true,
            .loop_note_kind = *loop_kind,
        });
        continue;
      }
      absl::StatusOr<RtlPatternAndNotes> pn = ParsePatternAndNotes(blk.instructions[k]);
      if (!pn.ok()) {
        *error_detail =
            absl::StrFormat("Block %zu insn %zu parse failure: %s", b, k, pn.status().message());
        return false;
      }
      if (has_rtl_insn && blk.rtl_insns[k].has_explicit_call_fusage) {
        pn->has_explicit_call_fusage = true;
        pn->call_fusage = blk.rtl_insns[k].call_fusage;
      }
      (*out_blocks)[b].push_back(ParsedBodyInsn{
          .is_loop_note = false,
          .pn = std::move(*pn),
      });
    }
  }
  return true;
}

// Mirrors `gcc_context.cc:3237-3535` (`ReconstructCallInsnFunctionUsage`) using
// pure `RtlExpr` ASTs and deterministic `absl::btree_*` containers when any
// `CALL_INSN` in `body_cfg` lacks explicit `call_fusage`.
void ReconstructImplicitCallFusage(const RtlControlFlowGraph& body_cfg,
                                   std::vector<std::vector<ParsedBodyInsn>>* parsed_blocks) {
  constexpr std::array<int, 8> kMipsArgRegnos = {4, 5, 6, 7, 44, 45, 46, 47};
  auto arg_reg_index = [](int regno) -> int {
    if (regno >= 4 && regno <= 7) {
      return regno - 4;
    }
    if (regno >= 44 && regno <= 47) {
      return 4 + (regno - 44);
    }
    return -1;
  };

  const size_t num_blocks = parsed_blocks->size();
  bool has_unpopulated_call = false;
  for (size_t b = 0; b < num_blocks && !has_unpopulated_call; ++b) {
    for (const ParsedBodyInsn& insn : (*parsed_blocks)[b]) {
      if (!insn.is_loop_note && !IsJumpPatternAst(insn.pn.pattern) &&
          insn.pn.pattern.IsCallPattern() && !insn.pn.has_explicit_call_fusage) {
        has_unpopulated_call = true;
        break;
      }
    }
  }
  if (!has_unpopulated_call) {
    return;
  }

  using ArgState = std::array<std::optional<RtlMachineMode>, 8>;
  const ArgState empty_state{};

  auto kill_arg_reg = [&](ArgState* st, int regno, RtlMachineMode mode) {
    const int idx = arg_reg_index(regno);
    if (idx >= 0) {
      (*st)[idx].reset();
      if ((mode == RtlMachineMode::kDi || mode == RtlMachineMode::kDf) && (regno % 2 == 0) &&
          idx + 1 < 8) {
        (*st)[idx + 1].reset();
      }
    }
    if ((regno % 2 == 1) && idx > 0 &&
        ((*st)[idx - 1] == RtlMachineMode::kDi || (*st)[idx - 1] == RtlMachineMode::kDf)) {
      (*st)[idx - 1] = (regno >= 44) ? RtlMachineMode::kSf : RtlMachineMode::kSi;
    }
  };

  auto def_arg_reg = [&](ArgState* st, int regno, RtlMachineMode mode) {
    const int idx = arg_reg_index(regno);
    if (idx < 0) {
      return;
    }
    if ((regno % 2 == 1) && idx > 0 &&
        ((*st)[idx - 1] == RtlMachineMode::kDi || (*st)[idx - 1] == RtlMachineMode::kDf)) {
      (*st)[idx - 1] = (regno >= 44) ? RtlMachineMode::kSf : RtlMachineMode::kSi;
    }
    (*st)[idx] = mode;
    if ((mode == RtlMachineMode::kDi || mode == RtlMachineMode::kDf) && (regno % 2 == 0) &&
        idx + 1 < 8) {
      (*st)[idx + 1].reset();
    }
  };

  auto step_non_call = [&](const ParsedBodyInsn& insn, ArgState* st) {
    if (insn.is_loop_note) {
      return;
    }
    for (const RtlRegNote& note : insn.pn.reg_notes) {
      if (note.kind == RtlMachineMode::kRegDead && note.datum.op == RtlOp::kReg &&
          !note.datum.IsArgPointerReg()) {
        kill_arg_reg(st, static_cast<int>(note.datum.int_val), note.datum.mode);
      }
    }
    if (!IsJumpPatternAst(insn.pn.pattern)) {
      auto apply_elem = [&](const RtlExpr& x) {
        if (x.op == RtlOp::kClobber && !x.children.empty()) {
          const RtlExpr* dst = &x.children[0];
          if (dst->op == RtlOp::kSubreg && !dst->children.empty()) {
            dst = &dst->children[0];
          }
          if (dst->op == RtlOp::kReg && !dst->IsArgPointerReg()) {
            kill_arg_reg(st, static_cast<int>(dst->int_val), dst->mode);
          }
        } else if (x.IsSet()) {
          const RtlExpr& dst = x.SetDest();
          if (dst.op == RtlOp::kReg && !dst.IsArgPointerReg()) {
            def_arg_reg(st, static_cast<int>(dst.int_val), dst.mode);
          } else if (dst.op == RtlOp::kSubreg && !dst.children.empty() &&
                     dst.children[0].op == RtlOp::kReg && !dst.children[0].IsArgPointerReg()) {
            const int base_regno =
                static_cast<int>(dst.children[0].int_val) + static_cast<int>(dst.int_val);
            def_arg_reg(st, base_regno, dst.mode);
          }
        }
      };
      if (insn.pn.pattern.op == RtlOp::kParallel) {
        for (const RtlExpr& elem : insn.pn.pattern.children) {
          apply_elem(elem);
        }
      } else {
        apply_elem(insn.pn.pattern);
      }
    }
    for (const RtlRegNote& note : insn.pn.reg_notes) {
      if (note.kind == RtlMachineMode::kRegUnused && note.datum.op == RtlOp::kReg &&
          !note.datum.IsArgPointerReg()) {
        kill_arg_reg(st, static_cast<int>(note.datum.int_val), note.datum.mode);
      }
    }
  };

  std::vector<ArgState> seed_in(num_blocks, empty_state);
  std::vector<bool> has_explicit_seed(num_blocks, false);
  for (size_t b = 0; b < num_blocks; ++b) {
    auto live_it = body_cfg.sideband.basic_block_live_at_start.find(static_cast<int>(b));
    if (live_it == body_cfg.sideband.basic_block_live_at_start.end()) {
      continue;
    }
    has_explicit_seed[b] = true;
    absl::btree_set<int> eff_live;
    for (int raw_r : live_it->second) {
      if (raw_r < kMipsFirstVirtualRegister) {
        eff_live.insert(raw_r);
      }
    }
    for (int r : eff_live) {
      const int idx = arg_reg_index(r);
      if (idx < 0) {
        continue;
      }
      if (r >= 44) {
        if ((r % 2 == 1) && eff_live.contains(r - 1)) {
          continue;
        }
        seed_in[b][idx] =
            (eff_live.contains(r + 1) && (r % 2 == 0)) ? RtlMachineMode::kDf : RtlMachineMode::kSf;
      } else {
        seed_in[b][idx] = RtlMachineMode::kSi;
      }
    }
  }

  auto join_states = [](const ArgState& a, const ArgState& b_st) -> ArgState {
    ArgState joined = a;
    for (size_t i = 0; i < 8; ++i) {
      if (!b_st[i].has_value()) {
        continue;
      }
      if (!joined[i].has_value() || *b_st[i] == RtlMachineMode::kDi ||
          *b_st[i] == RtlMachineMode::kDf) {
        joined[i] = b_st[i];
        if ((*b_st[i] == RtlMachineMode::kDi || *b_st[i] == RtlMachineMode::kDf) && (i % 2 == 0) &&
            i + 1 < 8) {
          joined[i + 1].reset();
        }
      }
    }
    for (size_t i = 0; i < 8; i += 2) {
      if (joined[i] == RtlMachineMode::kDi || joined[i] == RtlMachineMode::kDf) {
        joined[i + 1].reset();
      }
    }
    return joined;
  };

  std::vector<std::vector<size_t>> preds(num_blocks);
  for (size_t p = 0; p < num_blocks; ++p) {
    for (size_t succ : body_cfg.rpo_blocks[p].successors) {
      if (succ < num_blocks) {
        preds[succ].push_back(p);
      }
    }
  }

  std::vector<ArgState> in_state = seed_in;
  std::vector<ArgState> out_state(num_blocks, empty_state);
  bool changed = true;
  while (changed) {
    changed = false;
    for (size_t b = 0; b < num_blocks; ++b) {
      ArgState cur_in = seed_in[b];
      if (!has_explicit_seed[b]) {
        for (size_t pred_b : preds[b]) {
          cur_in = join_states(cur_in, out_state[pred_b]);
        }
      }
      if (cur_in != in_state[b]) {
        in_state[b] = cur_in;
        changed = true;
      }
      ArgState cur = cur_in;
      for (const ParsedBodyInsn& insn : (*parsed_blocks)[b]) {
        if (!insn.is_loop_note && !IsJumpPatternAst(insn.pn.pattern) &&
            insn.pn.pattern.IsCallPattern()) {
          cur = empty_state;
        } else {
          step_non_call(insn, &cur);
        }
      }
      if (cur != out_state[b]) {
        out_state[b] = cur;
        changed = true;
      }
    }
  }

  for (size_t b = 0; b < num_blocks; ++b) {
    ArgState cur = in_state[b];
    for (ParsedBodyInsn& insn : (*parsed_blocks)[b]) {
      if (!insn.is_loop_note && !IsJumpPatternAst(insn.pn.pattern) &&
          insn.pn.pattern.IsCallPattern()) {
        if (!insn.pn.has_explicit_call_fusage) {
          absl::btree_map<int, RtlMachineMode> arg_regs;
          for (size_t i = 0; i < 8; ++i) {
            if (cur[i].has_value()) {
              arg_regs.emplace(kMipsArgRegnos[i], *cur[i]);
            }
          }
          for (const RtlRegNote& note : insn.pn.reg_notes) {
            if (note.kind == RtlMachineMode::kRegDead && note.datum.op == RtlOp::kReg &&
                !note.datum.IsArgPointerReg()) {
              const int r = static_cast<int>(note.datum.int_val);
              if (arg_reg_index(r) >= 0) {
                arg_regs.emplace(r, note.datum.mode);
              }
            }
          }
          insn.pn.call_fusage.clear();
          insn.pn.call_fusage.reserve(arg_regs.size());
          // Matches `gcc_context.cc:3522-3527`: prepending in ascending regno order
          // yields descending regno order in `CALL_INSN_FUNCTION_USAGE`.
          for (auto it = arg_regs.rbegin(); it != arg_regs.rend(); ++it) {
            insn.pn.call_fusage.push_back(RtlExpr::MakeUnary(
                RtlOp::kUse, RtlMachineMode::kNone, RtlExpr::MakeReg(it->second, it->first)));
          }
          insn.pn.has_explicit_call_fusage = true;
        }
        cur = empty_state;
      } else {
        step_non_call(insn, &cur);
      }
    }
  }
}

// Mirrors `gcc_context.cc:3821-4160` (`MaterializeFromCfg(..., false)`) and
// `gcc_context.cc:2267-2278` (`SyncReturnLabelFromMaterializedCfg()`).
void BuildMaterializedChain(const RtlControlFlowGraph& body_cfg,
                            const std::vector<std::vector<ParsedBodyInsn>>& parsed_blocks,
                            std::vector<SimChainNode>* chain,
                            absl::btree_map<int, CanonPseudoReg>* canon_regs, int* max_regno,
                            absl::btree_set<int>* ptr_regnos, std::vector<PseudoGapFill>* gap_fills,
                            int* out_return_label_uid) {
  const size_t num_blocks = body_cfg.rpo_blocks.size();
  std::vector<int> block_label_uids(num_blocks, 0);
  std::vector<bool> block_needs_label(num_blocks, false);
  std::vector<std::string> block_tablejump_tokens(num_blocks);
  absl::btree_set<std::string> tablejump_label_tokens;
  absl::btree_map<std::string, size_t> token_to_block;

  // First pass: jump targets & block label needs (`gcc_context.cc:3849-3894`).
  for (size_t b = 0; b < num_blocks; ++b) {
    const RtlBasicBlock& blk = body_cfg.rpo_blocks[b];
    if (blk.has_label) {
      block_needs_label[b] = true;
    }
    bool ends_with_uncond = false;
    if (!parsed_blocks[b].empty() && !parsed_blocks[b].back().is_loop_note) {
      const RtlPatternAndNotes& last_pn = parsed_blocks[b].back().pn;
      const RtlExpr& last_pat = last_pn.pattern;
      ends_with_uncond = IsUncondJumpOrReturnAst(last_pat);
      if (IsTableJumpPatternAst(last_pat)) {
        std::string tbl_tok = ExtractTableJumpLabelTokenAst(last_pat);
        if (!tbl_tok.empty()) {
          block_tablejump_tokens[b] = tbl_tok;
          tablejump_label_tokens.insert(tbl_tok);
        }
        for (size_t succ : blk.addr_vec_targets) {
          if (succ < num_blocks) {
            block_needs_label[succ] = true;
          }
        }
      } else if (IsJumpPatternAst(last_pat)) {
        std::vector<std::string> refs;
        CollectLabelRefTokensAst(last_pat, &refs);
        CollectLabelRefTokensInNotes(last_pn.reg_notes, &refs);
        if (!refs.empty() && !blk.successors.empty()) {
          size_t target_b = blk.successors[0];
          if (blk.successors.size() >= 2 && blk.successors[0] == b + 1) {
            target_b = blk.successors[1];
          }
          if (target_b < num_blocks) {
            block_needs_label[target_b] = true;
            if (!absl::StartsWith(refs[0], "__blk_") && !token_to_block.contains(refs[0])) {
              token_to_block.emplace(refs[0], target_b);
            }
          }
        }
      }
    }
    for (size_t succ : blk.successors) {
      if (succ < num_blocks && (succ != b + 1 || ends_with_uncond)) {
        block_needs_label[succ] = true;
      }
    }
  }

  // Non-final instruction and `REG_NOTES` label_refs (`gcc_context.cc:3896-3925`).
  for (size_t b = 0; b < num_blocks; ++b) {
    const RtlBasicBlock& blk = body_cfg.rpo_blocks[b];
    for (size_t k = 0; k < parsed_blocks[b].size(); ++k) {
      if (parsed_blocks[b][k].is_loop_note) {
        continue;
      }
      const RtlPatternAndNotes& pn = parsed_blocks[b][k].pn;
      if (k + 1 == parsed_blocks[b].size() && blk.successors.empty() &&
          IsJumpPatternAst(pn.pattern)) {
        continue;
      }
      std::vector<std::string> refs;
      CollectLabelRefTokensAst(pn.pattern, &refs);
      CollectLabelRefTokensInNotes(pn.reg_notes, &refs);
      for (const std::string& tok : refs) {
        if (tablejump_label_tokens.contains(tok) || token_to_block.contains(tok)) {
          continue;
        }
        size_t idx = 0;
        std::string_view num_part = tok;
        if (absl::StartsWith(num_part, "L")) {
          num_part.remove_prefix(1);
        }
        if (absl::SimpleAtoi(num_part, &idx) && idx < num_blocks) {
          const size_t target_b = (idx + 1 < num_blocks && !block_needs_label[idx]) ? idx + 1 : idx;
          block_needs_label[target_b] = true;
          token_to_block.emplace(tok, target_b);
        }
      }
    }
  }

  int next_label_uid = 1;
  absl::btree_map<std::string, int> label_map;
  absl::btree_set<int> emitted_label_uids;
  auto get_or_create_label = [&](std::string_view tok) -> int {
    const std::string key = tok.empty() ? std::string("__anon_lbl") : std::string(tok);
    auto it = label_map.find(key);
    if (it != label_map.end()) {
      return it->second;
    }
    const int uid = next_label_uid++;
    label_map.emplace(key, uid);
    return uid;
  };

  for (size_t b = 0; b < num_blocks; ++b) {
    if (block_needs_label[b]) {
      block_label_uids[b] = next_label_uid++;
      label_map[absl::StrFormat("__blk_%zu", b)] = block_label_uids[b];
    }
    if (!block_tablejump_tokens[b].empty() && !label_map.contains(block_tablejump_tokens[b])) {
      label_map[block_tablejump_tokens[b]] = next_label_uid++;
    }
  }
  for (const auto& [tok, target_b] : token_to_block) {
    if (target_b < num_blocks && block_label_uids[target_b] != 0) {
      label_map[tok] = block_label_uids[target_b];
    }
  }

  auto resolve_label_refs = [&](RtlExpr* expr) {
    VisitExprMutable(expr, [&](RtlExpr* node) {
      if (node->op != RtlOp::kLabelRef) {
        return;
      }
      const int uid = get_or_create_label(LabelRefTokenOf(*node));
      node->int_val = uid;
      node->str_val.clear();
    });
  };

  // Second pass: emit blocks in linear order (`gcc_context.cc:3944-4159`).
  for (size_t b = 0; b < num_blocks; ++b) {
    const RtlBasicBlock& blk = body_cfg.rpo_blocks[b];
    if (block_label_uids[b] != 0) {
      chain->push_back(
          SimChainNode{.kind = SimChainNode::Kind::kCodeLabel, .uid = block_label_uids[b]});
      emitted_label_uids.insert(block_label_uids[b]);
    } else if (blk.has_unreachable_entry_label) {
      const int ul = next_label_uid++;
      chain->push_back(SimChainNode{.kind = SimChainNode::Kind::kCodeLabel, .uid = ul});
      emitted_label_uids.insert(ul);
    }

    bool emitted_uncond_jump_or_return = false;
    bool emitted_any_jump = false;
    for (size_t k = 0; k < parsed_blocks[b].size(); ++k) {
      const ParsedBodyInsn& p_insn = parsed_blocks[b][k];
      if (p_insn.is_loop_note) {
        chain->push_back(SimChainNode{.kind = SimChainNode::Kind::kLoopNote,
                                      .loop_note_kind = p_insn.loop_note_kind});
        continue;
      }
      RtlExpr pat = p_insn.pn.pattern;
      std::vector<RtlRegNote> notes = p_insn.pn.reg_notes;
      std::vector<RtlExpr> fusage = p_insn.pn.call_fusage;

      if (k + 1 == parsed_blocks[b].size() && IsJumpPatternAst(pat) &&
          !IsTableJumpPatternAst(pat) && !blk.successors.empty()) {
        size_t target_b = blk.successors[0];
        if (blk.successors.size() >= 2 && blk.successors[0] == b + 1) {
          target_b = blk.successors[1];
        }
        const std::string blk_tok = absl::StrFormat("__blk_%zu", target_b);
        RewriteNonTableJumpLabelRefsAst(&pat, tablejump_label_tokens, blk_tok);
        for (RtlRegNote& note : notes) {
          if (note.list_op == RtlOp::kExprList) {
            RewriteNonTableJumpLabelRefsAst(&note.datum, tablejump_label_tokens, blk_tok);
          }
        }
      }

      resolve_label_refs(&pat);
      UpdateCanonPseudoRegsFromExpr(pat, canon_regs, max_regno, ptr_regnos, gap_fills);
      for (RtlRegNote& note : notes) {
        if (note.list_op == RtlOp::kExprList) {
          resolve_label_refs(&note.datum);
          UpdateCanonPseudoRegsFromExpr(note.datum, canon_regs, max_regno, ptr_regnos, gap_fills);
        }
      }
      for (RtlExpr& fu : fusage) {
        resolve_label_refs(&fu);
        UpdateCanonPseudoRegsFromExpr(fu, canon_regs, max_regno, ptr_regnos, gap_fills);
      }

      SimChainNode node;
      if (IsJumpPatternAst(pat)) {
        node.kind = SimChainNode::Kind::kJumpInsn;
        emitted_any_jump = true;
        if (IsUncondJumpOrReturnAst(pat)) {
          emitted_uncond_jump_or_return = true;
        }
      } else if (pat.IsCallPattern()) {
        node.kind = SimChainNode::Kind::kCallInsn;
        node.has_explicit_call_fusage = true;
        node.call_fusage = std::move(fusage);
      } else {
        node.kind = SimChainNode::Kind::kInsn;
      }
      node.pattern = std::move(pat);
      node.reg_notes = std::move(notes);
      chain->push_back(std::move(node));
    }

    // Synthetic unconditional jump (`gcc_context.cc:4114-4123`).
    if (!emitted_uncond_jump_or_return && !emitted_any_jump && blk.successors.size() == 1 &&
        blk.successors[0] != b + 1 && blk.successors[0] < num_blocks &&
        block_label_uids[blk.successors[0]] != 0) {
      RtlExpr lref;
      lref.op = RtlOp::kLabelRef;
      lref.int_val = block_label_uids[blk.successors[0]];
      SimChainNode jmp;
      jmp.kind = SimChainNode::Kind::kJumpInsn;
      jmp.pattern = RtlExpr::MakeSet(RtlExpr::MakePc(), std::move(lref));
      chain->push_back(std::move(jmp));
      emitted_uncond_jump_or_return = true;
    }

    // Automatic trailing `BARRIER` (`gcc_context.cc:4124-4126`).
    if (emitted_uncond_jump_or_return || blk.has_trailing_barrier) {
      chain->push_back(SimChainNode{.kind = SimChainNode::Kind::kBarrier});
    }

    // Tablejump `tbl_lbl` + `ADDR_VEC` + `BARRIER` (`gcc_context.cc:4143-4158`).
    if (!block_tablejump_tokens[b].empty()) {
      const int tbl_uid = get_or_create_label(block_tablejump_tokens[b]);
      chain->push_back(SimChainNode{.kind = SimChainNode::Kind::kCodeLabel, .uid = tbl_uid});
      emitted_label_uids.insert(tbl_uid);
      const std::vector<size_t>& targets =
          !blk.addr_vec_targets.empty() ? blk.addr_vec_targets : blk.successors;
      SimChainNode av;
      av.kind = SimChainNode::Kind::kAddrVecJump;
      av.addr_vec_label_uids.reserve(targets.size());
      for (size_t t : targets) {
        av.addr_vec_label_uids.push_back(
            (t < num_blocks && block_label_uids[t] != 0) ? block_label_uids[t] : tbl_uid);
      }
      chain->push_back(std::move(av));
      chain->push_back(SimChainNode{.kind = SimChainNode::Kind::kBarrier});
    }
  }

  // `SyncReturnLabelFromMaterializedCfg()` (`gcc_context.cc:2267-2278`).
  int ret_uid = 0;
  for (const auto& [key, uid] : label_map) {
    if (!absl::StartsWith(key, "__blk_") && !emitted_label_uids.contains(uid)) {
      ret_uid = uid;
      break;
    }
  }
  if (ret_uid == 0) {
    ret_uid = next_label_uid++;
  }
  *out_return_label_uid = ret_uid;
}

// Mirrors `gcc_context.cc:4525-4773` (`DematerializeToCfg`) +
// `core/rtl_sexpr_utils.cc:918-1099` (`BuildCanonicalCfgFromFlatRtlItems`).
RtlControlFlowGraph DematerializeSimChainToCfg(
    std::vector<SimChainNode>* chain, const absl::btree_map<int, CanonPseudoReg>& canon_regs) {
  // First pass: sequential `L0, L1, ...` canonical label renumbering with exact
  // consecutive-label coalescing and `tablejump` label index consumption
  // (`gcc_context.cc:4525-4582`).
  absl::btree_map<int, std::string> uid_to_canon_label;
  size_t next_lbl_idx = 0;
  std::string current_group_label;
  for (size_t i = 0; i < chain->size(); ++i) {
    const SimChainNode& node = (*chain)[i];
    if (node.kind == SimChainNode::Kind::kCodeLabel && node.uid > 0) {
      const bool is_tablejump_label =
          (i + 1 < chain->size() && (*chain)[i + 1].kind == SimChainNode::Kind::kAddrVecJump);
      if (is_tablejump_label || current_group_label.empty()) {
        current_group_label = absl::StrCat("L", next_lbl_idx++);
      }
      if (!uid_to_canon_label.contains(node.uid)) {
        uid_to_canon_label.emplace(node.uid, current_group_label);
      }
      if (is_tablejump_label) {
        current_group_label.clear();
      }
    } else if (node.kind == SimChainNode::Kind::kInsn ||
               node.kind == SimChainNode::Kind::kJumpInsn ||
               node.kind == SimChainNode::Kind::kCallInsn ||
               node.kind == SimChainNode::Kind::kAddrVecJump ||
               node.kind == SimChainNode::Kind::kBarrier ||
               node.kind == SimChainNode::Kind::kLoopNote) {
      current_group_label.clear();
    }
  }
  for (const SimChainNode& node : *chain) {
    if (node.kind != SimChainNode::Kind::kInsn && node.kind != SimChainNode::Kind::kJumpInsn &&
        node.kind != SimChainNode::Kind::kCallInsn) {
      continue;
    }
    std::vector<int> refs;
    CollectLabelRefUidsAst(node.pattern, &refs);
    for (const RtlRegNote& note : node.reg_notes) {
      if (note.list_op == RtlOp::kExprList) {
        CollectLabelRefUidsAst(note.datum, &refs);
      }
    }
    for (int uid : refs) {
      if (!uid_to_canon_label.contains(uid)) {
        uid_to_canon_label.emplace(uid, absl::StrCat("L", next_lbl_idx++));
      }
    }
  }

  // Extract `tablejump` `tbl_uid -> addr_vec_targets` and filter flat stream
  // (`gcc_context.cc:4649-4675`).
  absl::btree_map<int, std::vector<int>> tablejump_targets;
  std::vector<size_t> kept_indices;
  kept_indices.reserve(chain->size());
  for (size_t i = 0; i < chain->size(); ++i) {
    const SimChainNode& node = (*chain)[i];
    if (node.kind == SimChainNode::Kind::kCodeLabel && i + 1 < chain->size() &&
        (*chain)[i + 1].kind == SimChainNode::Kind::kAddrVecJump) {
      tablejump_targets[node.uid] = (*chain)[i + 1].addr_vec_label_uids;
      ++i;  // Consume `ADDR_VEC`.
      while (i + 1 < chain->size() && (*chain)[i + 1].kind == SimChainNode::Kind::kBarrier) {
        ++i;  // Consume trailing barrier(s) after `ADDR_VEC`.
      }
      continue;
    }
    if (node.kind == SimChainNode::Kind::kAddrVecJump) {
      continue;
    }
    kept_indices.push_back(i);
  }

  // Group into `RawRtlBlock`s (`core/rtl_sexpr_utils.cc:955-1099`).
  struct RawBlock {
    std::vector<int> label_uids;
    std::vector<RtlInsn> rtl_insns;
    std::vector<int> jump_target_uids;
    std::vector<int> addr_vec_target_uids;
    bool ends_with_uncond_jump = false;
    bool ends_with_return = false;
    bool followed_by_barrier = false;
  };
  std::vector<RawBlock> raw_blocks;
  size_t pos = 0;
  while (pos < kept_indices.size()) {
    while (pos < kept_indices.size() &&
           (*chain)[kept_indices[pos]].kind == SimChainNode::Kind::kBarrier) {
      if (!raw_blocks.empty()) {
        raw_blocks.back().followed_by_barrier = true;
      }
      ++pos;
    }
    if (pos >= kept_indices.size()) {
      break;
    }
    RawBlock blk;
    while (pos < kept_indices.size() &&
           (*chain)[kept_indices[pos]].kind == SimChainNode::Kind::kCodeLabel) {
      blk.label_uids.push_back((*chain)[kept_indices[pos]].uid);
      ++pos;
    }
    while (pos < kept_indices.size()) {
      SimChainNode& node = (*chain)[kept_indices[pos]];
      if (node.kind == SimChainNode::Kind::kCodeLabel ||
          node.kind == SimChainNode::Kind::kBarrier) {
        break;
      }
      if (node.kind == SimChainNode::Kind::kLoopNote) {
        RtlInsn rinsn;
        rinsn.canonical_pattern = std::string(RtlLoopNoteKindToSexpr(node.loop_note_kind));
        rinsn.is_synthetic_rtl_expansion = true;
        rinsn.loop_note_kind = node.loop_note_kind;
        blk.rtl_insns.push_back(std::move(rinsn));
        ++pos;
        continue;
      }

      // Extract raw target label UIDs BEFORE rewriting `(label_ref <uid>)` -> `L<k>`.
      std::vector<int> raw_jump_uids;
      if (node.kind == SimChainNode::Kind::kJumpInsn) {
        CollectLabelRefUidsAst(node.pattern, &raw_jump_uids);
      }

      ApplyCanonPseudoRegsAndLabelsAst(&node.pattern, canon_regs, uid_to_canon_label);
      for (RtlRegNote& note : node.reg_notes) {
        if (note.list_op == RtlOp::kExprList) {
          ApplyCanonPseudoRegsAndLabelsAst(&note.datum, canon_regs, uid_to_canon_label);
        }
      }
      for (RtlExpr& fu : node.call_fusage) {
        ApplyCanonPseudoRegsAndLabelsAst(&fu, canon_regs, uid_to_canon_label);
      }

      RtlInsn rinsn;
      rinsn.is_synthetic_rtl_expansion = true;
      if (node.kind == SimChainNode::Kind::kCallInsn) {
        // `gcc_context.cc:4746-4761`: drop `REG_NOTES` on `CALL_INSN`, preserve `call_fusage`.
        rinsn.canonical_pattern = CanonicalizeRtlPattern(
            virtual_regs_model::FormatPatternAndNotesExact(node.pattern, {}));
        rinsn.has_explicit_call_fusage = true;
        rinsn.call_fusage = std::move(node.call_fusage);
      } else {
        rinsn.canonical_pattern = CanonicalizeRtlPattern(
            virtual_regs_model::FormatPatternAndNotesExact(node.pattern, node.reg_notes));
      }
      blk.rtl_insns.push_back(std::move(rinsn));

      if (node.kind == SimChainNode::Kind::kJumpInsn) {
        if (ContainsReturnAst(node.pattern)) {
          blk.ends_with_return = true;
        } else if (node.pattern.IsSet() && node.pattern.SetDest().op == RtlOp::kPc &&
                   node.pattern.SetSrc().op == RtlOp::kLabelRef) {
          blk.ends_with_uncond_jump = true;
          blk.jump_target_uids = std::move(raw_jump_uids);
        } else if (IsTableJumpPatternAst(node.pattern)) {
          blk.ends_with_uncond_jump = true;
          if (!raw_jump_uids.empty()) {
            auto tv_it = tablejump_targets.find(raw_jump_uids[0]);
            if (tv_it != tablejump_targets.end()) {
              for (int t_uid : tv_it->second) {
                blk.addr_vec_target_uids.push_back(t_uid);
                if (std::find(blk.jump_target_uids.begin(), blk.jump_target_uids.end(), t_uid) ==
                    blk.jump_target_uids.end()) {
                  blk.jump_target_uids.push_back(t_uid);
                }
              }
            } else {
              blk.jump_target_uids = std::move(raw_jump_uids);
            }
          }
        } else {
          blk.jump_target_uids = std::move(raw_jump_uids);
        }
        ++pos;
        break;
      }
      ++pos;
    }
    while (pos < kept_indices.size() &&
           (*chain)[kept_indices[pos]].kind == SimChainNode::Kind::kBarrier) {
      blk.followed_by_barrier = true;
      ++pos;
    }
    if (blk.rtl_insns.empty() && blk.label_uids.empty() && !blk.ends_with_return) {
      continue;
    }
    raw_blocks.push_back(std::move(blk));
  }

  RtlControlFlowGraph out;
  out.pass = RtlPassKind::kRtl;
  if (raw_blocks.empty()) {
    out.rpo_blocks.push_back(RtlBasicBlock{});
    return out;
  }

  absl::btree_map<int, size_t> label_uid_to_block;
  for (size_t b = 0; b < raw_blocks.size(); ++b) {
    for (int uid : raw_blocks[b].label_uids) {
      label_uid_to_block[uid] = b;
    }
  }

  out.rpo_blocks.reserve(raw_blocks.size());
  for (size_t b = 0; b < raw_blocks.size(); ++b) {
    RawBlock& rb = raw_blocks[b];
    RtlBasicBlock blk;
    blk.id = static_cast<uint32_t>(b);
    blk.has_label = !rb.label_uids.empty();
    blk.has_trailing_barrier = rb.followed_by_barrier;
    for (RtlInsn& rinsn : rb.rtl_insns) {
      blk.AddInsn(std::move(rinsn));
    }
    if (!rb.ends_with_return) {
      for (int t_uid : rb.jump_target_uids) {
        auto it = label_uid_to_block.find(t_uid);
        if (it != label_uid_to_block.end()) {
          if (!rb.addr_vec_target_uids.empty() &&
              std::find(blk.successors.begin(), blk.successors.end(), it->second) !=
                  blk.successors.end()) {
            continue;
          }
          blk.successors.push_back(it->second);
        }
      }
      const bool has_fallthrough =
          !rb.followed_by_barrier && !rb.ends_with_uncond_jump && !rb.ends_with_return;
      if (has_fallthrough && b + 1 < raw_blocks.size()) {
        blk.successors.push_back(b + 1);
      }
    }
    for (int t_uid : rb.addr_vec_target_uids) {
      auto it = label_uid_to_block.find(t_uid);
      if (it != label_uid_to_block.end()) {
        blk.addr_vec_targets.push_back(it->second);
      }
    }
    out.rpo_blocks.push_back(std::move(blk));
  }
  for (size_t b = 0; b < out.rpo_blocks.size(); ++b) {
    for (size_t s : out.rpo_blocks[b].successors) {
      if (s < out.rpo_blocks.size()) {
        out.rpo_blocks[s].predecessors.push_back(b);
      }
    }
  }
  return out;
}

std::optional<RtlLoopNoteKind> ExtractEffectiveLoopNoteKind(const RtlBasicBlock& blk, size_t k) {
  if (k < blk.rtl_insns.size() && blk.rtl_insns[k].loop_note_kind.has_value()) {
    return blk.rtl_insns[k].loop_note_kind;
  }
  return ParseRtlLoopNoteKind(blk.instructions[k]);
}

std::pair<bool, std::vector<RtlExpr>> ExtractEffectiveCallFusage(const RtlBasicBlock& blk,
                                                                 size_t k) {
  if (k < blk.rtl_insns.size() && blk.rtl_insns[k].has_explicit_call_fusage) {
    return {true, blk.rtl_insns[k].call_fusage};
  }
  absl::StatusOr<RtlPatternAndNotes> pn = ParsePatternAndNotes(blk.instructions[k]);
  if (pn.ok() && pn->has_explicit_call_fusage) {
    return {true, std::move(pn->call_fusage)};
  }
  return {false, {}};
}

}  // namespace

ExpandFunctionEndTargetConfig ExpandFunctionEndTargetConfig::FromProfile(
    const CompilationProfile& profile) {
  ExpandFunctionEndTargetConfig cfg;
  cfg.combine_cfg = combine_model::CombineTargetConfig::FromProfile(profile);
  cfg.obey_regdecls = (cfg.combine_cfg.optimize_level <= 0);
  cfg.flag_pcc_struct_return = true;
  cfg.flag_pack_struct = false;
  cfg.flag_float_store = false;
  cfg.target_int64 = false;
  cfg.target_name_regs = false;

  for (std::string_view flag : profile.c_flags) {
    if (flag == "-fpcc-struct-return" || flag == "-fno-reg-struct-return") {
      cfg.flag_pcc_struct_return = true;
    } else if (flag == "-fno-pcc-struct-return" || flag == "-freg-struct-return") {
      cfg.flag_pcc_struct_return = false;
    } else if (flag == "-fpack-struct") {
      cfg.flag_pack_struct = true;
    } else if (flag == "-fno-pack-struct") {
      cfg.flag_pack_struct = false;
    } else if (flag == "-ffloat-store") {
      cfg.flag_float_store = true;
    } else if (flag == "-fno-float-store") {
      cfg.flag_float_store = false;
    } else if (flag == "-mint64") {
      cfg.target_int64 = true;
      cfg.combine_cfg.target_long64 = true;
    } else if (flag == "-mrnames") {
      cfg.target_name_regs = true;
    } else if (flag == "-mno-rnames") {
      cfg.target_name_regs = false;
    }
  }
  return cfg;
}

bool AggregateValueP(const CType& return_type, const ExpandFunctionEndTargetConfig& cfg) {
  LayoutCache cache;
  const LoweredTypeLayout lowered = LowerCTypeLayout(return_type, cfg, &cache);
  return AggregateValuePFromLayout(lowered.layout, cfg);
}

std::vector<AssignParmsPseudoSlot> ComputeAssignParmsObeyRegdeclsSlots(
    const FunctionDeclaration& func_decl, const ExpandFunctionEndTargetConfig& cfg) {
  if (!cfg.obey_regdecls) {
    return {};
  }
  LayoutCache cache;
  return ComputeAssignParmsAllSlots(func_decl, cfg, /*out_returns_struct=*/nullptr,
                                    /*out_has_small_struct_arg=*/nullptr, &cache);
}

ExpandFunctionEndPassResult RunExpandFunctionEndPass(const RtlControlFlowGraph& body_cfg,
                                                     const FunctionDeclaration& func_decl,
                                                     const CompilationProfile& profile,
                                                     absl::Span<const int> save_expr_regnos,
                                                     size_t save_expr_birth_insn_index) {
  ExpandFunctionEndPassResult result;
  const ExpandFunctionEndTargetConfig cfg = ExpandFunctionEndTargetConfig::FromProfile(profile);

  std::vector<std::vector<ParsedBodyInsn>> parsed_blocks;
  if (!ParseBodyCfgInstructions(body_cfg, &parsed_blocks, &result.error_detail)) {
    result.ok = false;
    return result;
  }
  ReconstructImplicitCallFusage(body_cfg, &parsed_blocks);

  LayoutCache layout_cache;
  bool returns_struct = false;
  bool has_small_struct_arg = false;
  const std::vector<AssignParmsPseudoSlot> assign_slots = ComputeAssignParmsAllSlots(
      func_decl, cfg, &returns_struct, &has_small_struct_arg, &layout_cache);
  // Mirrors `gcc_context.cc:1623-1634`: register record layouts referenced by
  // `ExternalDeclarations()` before lowering body locals so tag-only local
  // structs match `GccContext::record_type_map_`.
  for (const auto& [_, ext_type] : func_decl.ExternalDeclarations()) {
    (void)LowerCTypeLayout(ext_type, cfg, &layout_cache);
  }
  const int max_parm_reg = kMipsFirstUserPseudoRegister + static_cast<int>(assign_slots.size());
  const std::vector<AssignParmsPseudoSlot> body_local_slots =
      CollectBodyLocalPseudoSlots(func_decl, cfg, max_parm_reg, &layout_cache);

  int max_regno = max_parm_reg + static_cast<int>(body_local_slots.size());
  absl::btree_set<int> ptr_regnos;

  // Seed canonical pseudo-register table with virtual registers `68..71`,
  // `assign_parms` slots `[72, max_parm_reg)`, and `stmt.c:expand_decl` body
  // local slots `[max_parm_reg, max_parm_reg + body_local_slots.size())`.
  absl::btree_map<int, CanonPseudoReg> canon_regs;
  for (int vr = kMipsFirstVirtualRegister; vr <= kMipsLastVirtualRegister; ++vr) {
    canon_regs[vr] = CanonPseudoReg{.mode = cfg.Pmode(), .flags = {}};
  }
  for (const AssignParmsPseudoSlot& slot : assign_slots) {
    canon_regs[slot.regno] =
        CanonPseudoReg{.mode = slot.mode, .flags = RtlFlags{.volatil = slot.user_var}};
  }
  for (const AssignParmsPseudoSlot& slot : body_local_slots) {
    canon_regs[slot.regno] =
        CanonPseudoReg{.mode = slot.mode, .flags = RtlFlags{.volatil = slot.user_var}};
  }

  std::vector<SimChainNode> chain;
  std::vector<PseudoGapFill> gap_fills;
  int return_label_uid = 0;
  BuildMaterializedChain(body_cfg, parsed_blocks, &chain, &canon_regs, &max_regno, &ptr_regnos,
                         &gap_fills, &return_label_uid);

  // Merge sideband `max_regno` and `pointer_regnos` after instruction parsing
  // (`gcc_context.cc:4285-4315`, where remaining pseudos default to `SImode`).
  max_regno = std::max(max_regno, body_cfg.sideband.max_regno);
  for (int r : body_cfg.sideband.pointer_regnos) {
    max_regno = SafeNextRegnoAfter(max_regno, r);
    if (r >= kMipsFirstUserPseudoRegister) {
      ptr_regnos.insert(r);
    }
  }
  for (const auto& [r, _] : body_cfg.sideband.reg_renumber) {
    max_regno = SafeNextRegnoAfter(max_regno, r);
  }
  for (const auto& [r, _] : body_cfg.sideband.reg_n_refs) {
    max_regno = SafeNextRegnoAfter(max_regno, r);
  }
  for (const auto& [r, _] : body_cfg.sideband.reg_n_sets) {
    max_regno = SafeNextRegnoAfter(max_regno, r);
  }
  for (const auto& [r, _] : body_cfg.sideband.reg_n_deaths) {
    max_regno = SafeNextRegnoAfter(max_regno, r);
  }
  for (const auto& [r, _] : body_cfg.sideband.reg_live_length) {
    max_regno = SafeNextRegnoAfter(max_regno, r);
  }
  for (const auto& [r, _] : body_cfg.sideband.reg_n_calls_crossed) {
    max_regno = SafeNextRegnoAfter(max_regno, r);
  }
  for (const auto& [_, live_set] : body_cfg.sideband.basic_block_live_at_start) {
    for (int r : live_set) {
      max_regno = SafeNextRegnoAfter(max_regno, r);
    }
  }

  // Locate block 0 `parm_birth_insn` insertion slot before appending end-of-body
  // `obey_regdecls` USEs (`function.c:5331`).
  size_t birth_chain_pos = 0;
  if (cfg.obey_regdecls && !save_expr_regnos.empty()) {
    size_t idx = 0;
    if (idx < chain.size() && chain[idx].kind == SimChainNode::Kind::kCodeLabel) {
      ++idx;
    }
    size_t seen = 0;
    while (idx < chain.size() && seen < save_expr_birth_insn_index) {
      const SimChainNode::Kind k = chain[idx].kind;
      if (k == SimChainNode::Kind::kCodeLabel || k == SimChainNode::Kind::kBarrier) {
        break;
      }
      if (k == SimChainNode::Kind::kInsn || k == SimChainNode::Kind::kJumpInsn ||
          k == SimChainNode::Kind::kCallInsn || k == SimChainNode::Kind::kLoopNote) {
        ++seen;
      }
      ++idx;
    }
    birth_chain_pos = idx;
  }

  // `function.c:5320-5336`: `if (obey_regdecls)` emit `(use regno_reg_rtx[i])`
  // for `72..max_parm_reg-1` and then `save_expr_regs` (`use_variable` +
  // `use_variable_after(..., parm_birth_insn)`).
  int obey_uses = 0;
  if (cfg.obey_regdecls) {
    auto resolve_canon_reg = [&](int r) -> CanonPseudoReg {
      if (auto it = canon_regs.find(r); it != canon_regs.end()) {
        return it->second;
      }
      for (const PseudoGapFill& g : gap_fills) {
        if (r >= g.lo && r < g.hi) {
          return CanonPseudoReg{.mode = g.mode, .raw_mode = g.raw_mode};
        }
      }
      // Mirrors `GccContext::EnsurePseudoRegsUpTo(target_max_regno - 1)` default `kSiMode`.
      return CanonPseudoReg{.mode = RtlMachineMode::kSi};
    };
    auto make_use_node = [&](int r) {
      const CanonPseudoReg creg = resolve_canon_reg(r);
      RtlExpr reg = RtlExpr::MakeReg(creg.mode, r, creg.flags);
      reg.raw_mode = creg.raw_mode;
      reg.flags.frame_related = false;
      return SimChainNode{
          .kind = SimChainNode::Kind::kInsn,
          .pattern = RtlExpr::MakeUnary(RtlOp::kUse, RtlMachineMode::kNone, std::move(reg)),
      };
    };
    for (int r = kMipsFirstUserPseudoRegister; r < max_parm_reg; ++r) {
      chain.push_back(make_use_node(r));
      ++obey_uses;
    }
    std::vector<SimChainNode> birth_uses;
    for (int r : save_expr_regnos) {
      if (r < kMipsFirstVirtualRegister || r >= max_regno) {
        continue;
      }
      chain.push_back(make_use_node(r));
      birth_uses.push_back(make_use_node(r));
    }
    if (!birth_uses.empty()) {
      std::reverse(birth_uses.begin(), birth_uses.end());
      chain.insert(chain.begin() + static_cast<ptrdiff_t>(birth_chain_pos),
                   std::make_move_iterator(birth_uses.begin()),
                   std::make_move_iterator(birth_uses.end()));
    }
  }

  // `function.c:5356-5357`: `emit_label(return_label)` (always non-null on Stage 13 MIPS).
  chain.push_back(SimChainNode{.kind = SimChainNode::Kind::kCodeLabel, .uid = return_label_uid});

  // `function.c:5407-5428`: aggregate memory return address copy + USE.
  if (returns_struct) {
    const RtlMachineMode pmode = cfg.Pmode();
    const CanonPseudoReg& ret_ptr_canon = canon_regs[kMipsFirstUserPseudoRegister];
    RtlExpr v0 = RtlExpr::MakeReg(pmode, 2, RtlFlags{.integrated = true});
    RtlExpr ret_ptr =
        RtlExpr::MakeReg(ret_ptr_canon.mode, kMipsFirstUserPseudoRegister, ret_ptr_canon.flags);
    ret_ptr.raw_mode = ret_ptr_canon.raw_mode;
    ret_ptr.flags.frame_related = false;

    chain.push_back(SimChainNode{
        .kind = SimChainNode::Kind::kInsn,
        .pattern = RtlExpr::MakeSet(v0, std::move(ret_ptr)),
    });
    chain.push_back(SimChainNode{
        .kind = SimChainNode::Kind::kInsn,
        .pattern = RtlExpr::MakeUnary(RtlOp::kUse, RtlMachineMode::kNone, std::move(v0)),
    });
  }

  result.post_cfg = DematerializeSimChainToCfg(&chain, canon_regs);
  result.post_cfg.sideband.max_regno = max_regno;
  result.post_cfg.sideband.pointer_regnos.assign(ptr_regnos.begin(), ptr_regnos.end());
  result.post_cfg.sideband.frame_size_bytes = body_cfg.sideband.frame_size_bytes;
  result.post_cfg.sideband.outgoing_args_size = body_cfg.sideband.outgoing_args_size;
  result.post_cfg.sideband.frame_pointer_needed = body_cfg.sideband.frame_pointer_needed;
  result.post_cfg.sideband.constant_pool = body_cfg.sideband.constant_pool;
  // Mirrors `gcc_context.cc:1513-1517, 4951-4952`: only populated when
  // `is_variadic || has_small_struct_arg`.
  const bool populate_prologue_sideband = func_decl.IsVariadic() || has_small_struct_arg;
  result.post_cfg.sideband.is_variadic = populate_prologue_sideband && func_decl.IsVariadic();
  result.post_cfg.sideband.returns_aggregate_in_memory =
      populate_prologue_sideband && returns_struct;

  result.returns_struct = returns_struct;
  result.max_parm_reg = max_parm_reg;
  result.obey_regdecls_use_count = obey_uses;
  return result;
}

ExpandFunctionEndReplayResult VerifyExpandFunctionEndReplay(
    const RtlControlFlowGraph& body_cfg, const FunctionDeclaration& func_decl,
    const RtlControlFlowGraph& expected_post_cfg, const CompilationProfile& profile,
    absl::Span<const int> save_expr_regnos, size_t save_expr_birth_insn_index) {
  ExpandFunctionEndReplayResult out;
  const ExpandFunctionEndPassResult pass_res = RunExpandFunctionEndPass(
      body_cfg, func_decl, profile, save_expr_regnos, save_expr_birth_insn_index);
  if (!pass_res.ok) {
    out.exact_match = false;
    out.first_diff_detail = pass_res.error_detail;
    return out;
  }

  const RtlCfgPassComparison cmp = pass_res.post_cfg.CompareAgainst(expected_post_cfg);
  out.exact_match = cmp.MatchesExactly();
  out.pointer_regnos_match = cmp.pointer_regnos_match;
  out.first_diff_detail = cmp.mismatch_detail;

  const size_t act_n = pass_res.post_cfg.rpo_blocks.size();
  const size_t exp_n = expected_post_cfg.rpo_blocks.size();
  const size_t common_n = std::min(act_n, exp_n);
  const bool size_mismatch = (act_n != exp_n);
  if (size_mismatch) {
    out.exact_match = false;
    if (out.first_diff_detail.empty()) {
      out.first_diff_detail =
          absl::StrFormat("Block count mismatch: actual=%zu exp=%zu", act_n, exp_n);
    }
  }

  for (size_t b = 0; b < common_n; ++b) {
    const RtlBasicBlock& act = pass_res.post_cfg.rpo_blocks[b];
    const RtlBasicBlock& exp = expected_post_cfg.rpo_blocks[b];
    bool blk_ok =
        (act.successors == exp.successors && act.instructions.size() == exp.instructions.size() &&
         act.LoopNotes() == exp.LoopNotes());
    if (act.has_label != exp.has_label) {
      blk_ok = false;
      out.exact_match = false;
      if (out.first_diff_detail.empty()) {
        out.first_diff_detail = absl::StrFormat("Block %zu has_label mismatch: actual=%d exp=%d", b,
                                                act.has_label ? 1 : 0, exp.has_label ? 1 : 0);
      }
    }
    if (act.has_trailing_barrier != exp.has_trailing_barrier) {
      blk_ok = false;
      out.exact_match = false;
      if (out.first_diff_detail.empty()) {
        out.first_diff_detail =
            absl::StrFormat("Block %zu has_trailing_barrier mismatch: actual=%d exp=%d", b,
                            act.has_trailing_barrier ? 1 : 0, exp.has_trailing_barrier ? 1 : 0);
      }
    }
    if (act.addr_vec_targets != exp.addr_vec_targets) {
      blk_ok = false;
      out.exact_match = false;
      if (out.first_diff_detail.empty()) {
        out.first_diff_detail = absl::StrFormat("Block %zu addr_vec_targets mismatch", b);
      }
    }
    if (blk_ok) {
      for (size_t k = 0; k < act.instructions.size(); ++k) {
        if (CanonicalizeRtlPattern(act.instructions[k]) !=
                CanonicalizeRtlPattern(exp.instructions[k]) ||
            ExtractEffectiveLoopNoteKind(act, k) != ExtractEffectiveLoopNoteKind(exp, k) ||
            ExtractEffectiveCallFusage(act, k) != ExtractEffectiveCallFusage(exp, k)) {
          blk_ok = false;
          out.exact_match = false;
          if (out.first_diff_detail.empty()) {
            out.first_diff_detail = absl::StrFormat("Block %zu instruction %zu mismatch", b, k);
          }
          break;
        }
      }
    }
    if (!blk_ok) {
      out.mismatched_blocks.insert(b);
      if (size_mismatch) {
        break;
      }
    }
  }

  if (size_mismatch && out.mismatched_blocks.empty() && exp_n > 0) {
    out.mismatched_blocks.insert(exp_n > act_n ? common_n : (exp_n - 1));
  }
  return out;
}

}  // namespace rom_nom_nom::lifter::expand_function_end_model
