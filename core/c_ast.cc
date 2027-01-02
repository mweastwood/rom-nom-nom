#include "core/c_ast.h"

#include <cctype>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_set.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"

namespace rom_nom_nom {

namespace {

std::string Indent(int level) {
  return std::string(level * 4, ' ');
}

std::string FormatPointerSuffix(int pointer_depth,
                                const std::vector<CPointerQualifier>& pointer_qualifiers) {
  std::string out;
  for (int i = 0; i < pointer_depth; ++i) {
    out += "*";
    if (i < static_cast<int>(pointer_qualifiers.size())) {
      const CPointerQualifier& q = pointer_qualifiers[i];
      if (q.is_const) {
        out += " const";
      }
      if (q.is_volatile) {
        out += " volatile";
      }
    }
  }
  return out;
}

std::string FormatArraySuffix(const std::vector<size_t>& dimensions) {
  std::string out;
  for (size_t dim : dimensions) {
    absl::StrAppend(&out, "[", dim, "]");
  }
  return out;
}

std::string FormatRecordBase(const CRecordType& record) {
  const std::string_view keyword = record.is_union ? "union" : "struct";
  if (!record.tag.empty()) {
    return absl::StrCat(keyword, " ", record.tag);
  }
  std::vector<std::string> field_strs;
  field_strs.reserve(record.fields.size());
  for (const CRecordField& field : record.fields) {
    CType effective_type = field.type;
    if (effective_type.array_dimensions.empty() && !field.array_dimensions.empty()) {
      effective_type.array_dimensions = field.array_dimensions;
    }
    std::string decl = effective_type.FormatDeclarator(field.name);
    if (field.bitfield_width.has_value()) {
      absl::StrAppend(&decl, " : ", *field.bitfield_width);
    }
    absl::StrAppend(&decl, ";");
    field_strs.push_back(std::move(decl));
  }
  const std::string_view packed_suffix = record.is_packed ? " __attribute__((packed))" : "";
  if (field_strs.empty()) {
    return absl::StrCat(keyword, " {}", packed_suffix);
  }
  return absl::StrCat(keyword, " { ", absl::StrJoin(field_strs, " "), " }", packed_suffix);
}

std::string FormatFunctionParams(const CFunctionType& fn_type) {
  if (!fn_type.is_prototyped) {
    return "";
  }
  std::vector<std::string> parts;
  parts.reserve(fn_type.parameter_types.size() + (fn_type.is_variadic ? 1 : 0));
  for (const CType& param : fn_type.parameter_types) {
    parts.push_back(param.ToString());
  }
  if (fn_type.is_variadic) {
    parts.push_back("...");
  } else if (parts.empty()) {
    return "void";
  }
  return absl::StrJoin(parts, ", ");
}

}  // namespace

std::string CType::FormatDeclarator(std::string_view declarator_name) const {
  const std::string array_suffix = FormatArraySuffix(array_dimensions);
  if (function_type != nullptr) {
    const std::string params_str = FormatFunctionParams(*function_type);
    const bool returns_fn_ptr = function_type->return_type.function_type != nullptr &&
                                function_type->return_type.pointer_depth > 0;
    if (pointer_depth > 0) {
      const std::string ptr_str = FormatPointerSuffix(pointer_depth, pointer_qualifiers);
      std::string inner = ptr_str;
      if (!declarator_name.empty()) {
        if (!inner.empty() && inner.back() != '*') {
          inner += " ";
        }
        absl::StrAppend(&inner, declarator_name);
      }
      absl::StrAppend(&inner, array_suffix);
      if (returns_fn_ptr) {
        return function_type->return_type.FormatDeclarator(
            absl::StrFormat("(%s)(%s)", inner, params_str));
      }
      return absl::StrFormat("%s (%s)(%s)", function_type->return_type.ToString(), inner,
                             params_str);
    }
    if (returns_fn_ptr) {
      return function_type->return_type.FormatDeclarator(
          absl::StrFormat("%s(%s)", declarator_name, params_str));
    }
    if (!declarator_name.empty()) {
      return absl::StrFormat("%s %s(%s)", function_type->return_type.ToString(), declarator_name,
                             params_str);
    }
    return absl::StrFormat("%s (%s)", function_type->return_type.ToString(), params_str);
  }

  std::string base = (record_type != nullptr) ? FormatRecordBase(*record_type) : name;
  bool has_leading_const = false;
  bool has_leading_volatile = false;
  std::string_view rem = base;
  while (true) {
    if (absl::StartsWith(rem, "const ")) {
      has_leading_const = true;
      rem.remove_prefix(6);
    } else if (absl::StartsWith(rem, "volatile ")) {
      has_leading_volatile = true;
      rem.remove_prefix(9);
    } else {
      break;
    }
  }
  std::string result;
  if (is_const && !has_leading_const) {
    result += "const ";
  }
  if (is_volatile && !has_leading_volatile) {
    result += "volatile ";
  }
  result += base;
  result += FormatPointerSuffix(pointer_depth, pointer_qualifiers);
  if (!declarator_name.empty()) {
    absl::StrAppend(&result, " ", declarator_name);
  }
  result += array_suffix;
  return result;
}

std::string CType::ToString() const {
  return FormatDeclarator("");
}

CType CType::MakeConst() const {
  CType copy = *this;
  if (copy.pointer_depth > 0) {
    if (static_cast<int>(copy.pointer_qualifiers.size()) < copy.pointer_depth) {
      copy.pointer_qualifiers.resize(copy.pointer_depth);
    }
    copy.pointer_qualifiers[copy.pointer_depth - 1].is_const = true;
  } else {
    copy.is_const = true;
  }
  return copy;
}

CType CType::MakeVolatile() const {
  CType copy = *this;
  if (copy.pointer_depth > 0) {
    if (static_cast<int>(copy.pointer_qualifiers.size()) < copy.pointer_depth) {
      copy.pointer_qualifiers.resize(copy.pointer_depth);
    }
    copy.pointer_qualifiers[copy.pointer_depth - 1].is_volatile = true;
  } else {
    copy.is_volatile = true;
  }
  return copy;
}

CType CType::MakePointer(bool ptr_const, bool ptr_volatile) const {
  CType ptr = *this;
  if (ptr_const || ptr_volatile || !ptr.pointer_qualifiers.empty()) {
    if (static_cast<int>(ptr.pointer_qualifiers.size()) < ptr.pointer_depth) {
      ptr.pointer_qualifiers.resize(ptr.pointer_depth);
    }
    ptr.pointer_qualifiers.push_back(
        CPointerQualifier{.is_const = ptr_const, .is_volatile = ptr_volatile});
  }
  ptr.pointer_depth += 1;
  return ptr;
}

CType CType::Void() {
  return CType{.name = "void", .is_const = false, .pointer_depth = 0};
}

CType CType::S8() {
  return CType{.name = "s8", .is_const = false, .pointer_depth = 0};
}

CType CType::U8() {
  return CType{.name = "u8", .is_const = false, .pointer_depth = 0};
}

CType CType::S16() {
  return CType{.name = "s16", .is_const = false, .pointer_depth = 0};
}

CType CType::U16() {
  return CType{.name = "u16", .is_const = false, .pointer_depth = 0};
}

CType CType::S32() {
  return CType{.name = "s32", .is_const = false, .pointer_depth = 0};
}

CType CType::U32() {
  return CType{.name = "u32", .is_const = false, .pointer_depth = 0};
}

CType CType::S64() {
  return CType{.name = "s64", .is_const = false, .pointer_depth = 0};
}

CType CType::U64() {
  return CType{.name = "u64", .is_const = false, .pointer_depth = 0};
}

CType CType::F32() {
  return CType{.name = "f32", .is_const = false, .pointer_depth = 0};
}

CType CType::F64() {
  return CType{.name = "f64", .is_const = false, .pointer_depth = 0};
}

CType CType::Named(std::string type_name) {
  return CType{.name = std::move(type_name), .is_const = false, .pointer_depth = 0};
}

CType CType::Record(std::shared_ptr<const CRecordType> record, int pointer_depth) {
  CType result;
  if (record != nullptr) {
    result.name = record->tag.empty()
                      ? (record->is_union ? "union" : "struct")
                      : absl::StrCat(record->is_union ? "union " : "struct ", record->tag);
  }
  result.pointer_depth = pointer_depth;
  result.record_type = std::move(record);
  return result;
}

CType CType::Function(CType return_type, std::vector<CType> parameter_types, bool is_variadic,
                      bool is_prototyped) {
  auto fn = std::make_shared<CFunctionType>();
  fn->return_type = std::move(return_type);
  fn->parameter_types = std::move(parameter_types);
  fn->is_prototyped = is_prototyped;
  fn->is_variadic = is_variadic;
  CType result;
  result.name.clear();
  result.pointer_depth = 0;
  result.function_type = std::move(fn);
  return result;
}

CType CType::FunctionPointer(CType return_type, std::vector<CType> parameter_types,
                             bool is_variadic, bool is_prototyped) {
  CType result =
      Function(std::move(return_type), std::move(parameter_types), is_variadic, is_prototyped);
  result.pointer_depth = 1;
  return result;
}

// --- CExpression Factory Implementations ---

std::unique_ptr<CExpression> CExpression::Integer(int64_t value, bool is_hex, bool is_unsigned,
                                                  bool is_long_long) {
  return std::make_unique<IntegerLiteralExpression>(value, is_hex, is_unsigned, is_long_long);
}

std::unique_ptr<CExpression> CExpression::Float(double value, bool is_float) {
  return std::make_unique<FloatLiteralExpression>(value, is_float);
}

std::unique_ptr<CExpression> CExpression::String(std::string value) {
  return std::make_unique<StringLiteralExpression>(std::move(value));
}

std::unique_ptr<CExpression> CExpression::Identifier(std::string name,
                                                     std::optional<CType> symbol_type,
                                                     bool is_array_symbol) {
  return std::make_unique<IdentifierExpression>(std::move(name), std::move(symbol_type),
                                                is_array_symbol);
}

std::unique_ptr<CExpression> CExpression::Unary(std::string op,
                                                std::unique_ptr<CExpression> operand,
                                                bool is_prefix) {
  return std::make_unique<UnaryExpression>(std::move(op), std::move(operand), is_prefix);
}

std::unique_ptr<CExpression> CExpression::Binary(std::string op, std::unique_ptr<CExpression> lhs,
                                                 std::unique_ptr<CExpression> rhs) {
  return std::make_unique<BinaryExpression>(std::move(op), std::move(lhs), std::move(rhs));
}

std::unique_ptr<CExpression> CExpression::Assignment(std::string op,
                                                     std::unique_ptr<CExpression> lhs,
                                                     std::unique_ptr<CExpression> rhs) {
  return std::make_unique<AssignmentExpression>(std::move(op), std::move(lhs), std::move(rhs));
}

std::unique_ptr<CExpression> CExpression::Call(
    std::unique_ptr<CExpression> callee, std::vector<std::unique_ptr<CExpression>> arguments) {
  return std::make_unique<CallExpression>(std::move(callee), std::move(arguments));
}

std::unique_ptr<CExpression> CExpression::Cast(CType target_type,
                                               std::unique_ptr<CExpression> operand) {
  return std::make_unique<CastExpression>(std::move(target_type), std::move(operand));
}

std::unique_ptr<CExpression> CExpression::MemberAccess(std::unique_ptr<CExpression> object,
                                                       std::string member_name, bool is_arrow) {
  return std::make_unique<MemberAccessExpression>(std::move(object), std::move(member_name),
                                                  is_arrow);
}

std::unique_ptr<CExpression> CExpression::ArrayIndex(std::unique_ptr<CExpression> array,
                                                     std::unique_ptr<CExpression> index) {
  return std::make_unique<ArrayIndexExpression>(std::move(array), std::move(index));
}

std::unique_ptr<CExpression> CExpression::Ternary(std::unique_ptr<CExpression> condition,
                                                  std::unique_ptr<CExpression> true_expression,
                                                  std::unique_ptr<CExpression> false_expression) {
  return std::make_unique<TernaryExpression>(std::move(condition), std::move(true_expression),
                                             std::move(false_expression));
}

// --- IntegerLiteralExpression ---

std::string IntegerLiteralExpression::ToString() const {
  if (is_long_long_) {
    const std::string_view suffix = is_unsigned_ ? "ULL" : "LL";
    if (is_hex_) {
      return absl::StrFormat("0x%X%s", static_cast<uint64_t>(value_), suffix);
    }
    if (is_unsigned_) {
      return absl::StrFormat("%u%s", static_cast<uint64_t>(value_), suffix);
    }
    if (value_ == std::numeric_limits<int64_t>::min()) {
      return "(-9223372036854775807LL - 1)";
    }
    return absl::StrFormat("%d%s", value_, suffix);
  }
  std::string suffix = is_unsigned_ ? "U" : "";
  if (is_hex_ || static_cast<uint64_t>(value_) >= 0x80000000ULL) {
    return absl::StrFormat("0x%X%s", static_cast<uint64_t>(value_), suffix);
  }
  return absl::StrFormat("%d%s", value_, suffix);
}

std::unique_ptr<CExpression> IntegerLiteralExpression::Clone() const {
  return std::make_unique<IntegerLiteralExpression>(value_, is_hex_, is_unsigned_, is_long_long_);
}

// --- FloatLiteralExpression ---

std::string FloatLiteralExpression::ToString() const {
  std::string base = absl::StrFormat("%g", value_);
  if (base.find('.') == std::string::npos && base.find('e') == std::string::npos) {
    base += ".0";
  }
  if (is_float_) {
    base += "f";
  }
  return base;
}

std::unique_ptr<CExpression> FloatLiteralExpression::Clone() const {
  return std::make_unique<FloatLiteralExpression>(value_, is_float_);
}

// --- StringLiteralExpression ---

std::string StringLiteralExpression::ToString() const {
  return absl::StrFormat("\"%s\"", value_);
}

std::unique_ptr<CExpression> StringLiteralExpression::Clone() const {
  return std::make_unique<StringLiteralExpression>(value_);
}

// --- IdentifierExpression ---

std::string IdentifierExpression::ToString() const {
  return name_;
}

std::unique_ptr<CExpression> IdentifierExpression::Clone() const {
  return std::make_unique<IdentifierExpression>(name_, symbol_type_, is_array_symbol_);
}

// --- UnaryExpression ---

std::string UnaryExpression::ToString() const {
  if (is_prefix_) {
    return absl::StrFormat("%s%s", op_, operand_->ToString());
  }
  if (operand_->Kind() == CExpressionKind::kCastExpression ||
      operand_->Kind() == CExpressionKind::kUnaryExpression ||
      operand_->Kind() == CExpressionKind::kBinaryExpression ||
      operand_->Kind() == CExpressionKind::kAssignmentExpression) {
    return absl::StrFormat("(%s)%s", operand_->ToString(), op_);
  }
  return absl::StrFormat("%s%s", operand_->ToString(), op_);
}

std::unique_ptr<CExpression> UnaryExpression::Clone() const {
  return std::make_unique<UnaryExpression>(op_, operand_->Clone(), is_prefix_);
}

// --- BinaryExpression ---

std::string BinaryExpression::ToString() const {
  return absl::StrFormat("(%s %s %s)", lhs_->ToString(), op_, rhs_->ToString());
}

std::unique_ptr<CExpression> BinaryExpression::Clone() const {
  return std::make_unique<BinaryExpression>(op_, lhs_->Clone(), rhs_->Clone());
}

// --- AssignmentExpression ---

std::string AssignmentExpression::ToString() const {
  return absl::StrFormat("%s %s %s", lhs_->ToString(), op_, rhs_->ToString());
}

std::unique_ptr<CExpression> AssignmentExpression::Clone() const {
  return std::make_unique<AssignmentExpression>(op_, lhs_->Clone(), rhs_->Clone());
}

// --- CallExpression ---

std::string CallExpression::ToString() const {
  std::vector<std::string> arg_strs;
  arg_strs.reserve(arguments_.size());
  for (const auto& arg : arguments_) {
    arg_strs.push_back(arg->ToString());
  }
  const CExpressionKind callee_kind = callee_->Kind();
  if (callee_kind == CExpressionKind::kCastExpression ||
      callee_kind == CExpressionKind::kUnaryExpression ||
      callee_kind == CExpressionKind::kAssignmentExpression) {
    return absl::StrFormat("(%s)(%s)", callee_->ToString(), absl::StrJoin(arg_strs, ", "));
  }
  return absl::StrFormat("%s(%s)", callee_->ToString(), absl::StrJoin(arg_strs, ", "));
}

std::unique_ptr<CExpression> CallExpression::Clone() const {
  std::vector<std::unique_ptr<CExpression>> cloned_args;
  cloned_args.reserve(arguments_.size());
  for (const auto& arg : arguments_) {
    cloned_args.push_back(arg->Clone());
  }
  return std::make_unique<CallExpression>(callee_->Clone(), std::move(cloned_args));
}

// --- CastExpression ---

std::string CastExpression::ToString() const {
  return absl::StrFormat("(%s)%s", target_type_.ToString(), operand_->ToString());
}

std::unique_ptr<CExpression> CastExpression::Clone() const {
  return std::make_unique<CastExpression>(target_type_, operand_->Clone());
}

// --- MemberAccessExpression ---

std::string MemberAccessExpression::ToString() const {
  if (object_->Kind() == CExpressionKind::kCastExpression ||
      object_->Kind() == CExpressionKind::kUnaryExpression ||
      object_->Kind() == CExpressionKind::kBinaryExpression ||
      object_->Kind() == CExpressionKind::kAssignmentExpression) {
    return absl::StrFormat("(%s)%s%s", object_->ToString(), is_arrow_ ? "->" : ".", member_name_);
  }
  return absl::StrFormat("%s%s%s", object_->ToString(), is_arrow_ ? "->" : ".", member_name_);
}

std::unique_ptr<CExpression> MemberAccessExpression::Clone() const {
  return std::make_unique<MemberAccessExpression>(object_->Clone(), member_name_, is_arrow_);
}

// --- ArrayIndexExpression ---

std::string ArrayIndexExpression::ToString() const {
  if (array_->Kind() == CExpressionKind::kCastExpression ||
      array_->Kind() == CExpressionKind::kUnaryExpression ||
      array_->Kind() == CExpressionKind::kAssignmentExpression) {
    return absl::StrFormat("(%s)[%s]", array_->ToString(), index_->ToString());
  }
  return absl::StrFormat("%s[%s]", array_->ToString(), index_->ToString());
}

std::unique_ptr<CExpression> ArrayIndexExpression::Clone() const {
  return std::make_unique<ArrayIndexExpression>(array_->Clone(), index_->Clone());
}

// --- TernaryExpression ---

std::string TernaryExpression::ToString() const {
  return absl::StrFormat("(%s ? %s : %s)", condition_->ToString(), true_expression_->ToString(),
                         false_expression_->ToString());
}

std::unique_ptr<CExpression> TernaryExpression::Clone() const {
  return std::make_unique<TernaryExpression>(condition_->Clone(), true_expression_->Clone(),
                                             false_expression_->Clone());
}

// --- CStatement Factory Implementations ---

std::unique_ptr<CStatement> CStatement::Expression(std::unique_ptr<CExpression> expression) {
  return std::make_unique<ExpressionStatement>(std::move(expression));
}

std::unique_ptr<CStatement> CStatement::VariableDeclaration(
    CType type, std::string name, std::unique_ptr<CExpression> initializer,
    std::optional<size_t> array_size, std::optional<std::string> register_annotation) {
  return std::make_unique<VariableDeclarationStatement>(std::move(type), std::move(name),
                                                        std::move(initializer), array_size,
                                                        std::move(register_annotation));
}

std::unique_ptr<CStatement> CStatement::If(std::unique_ptr<CExpression> condition,
                                           std::unique_ptr<CStatement> then_branch,
                                           std::unique_ptr<CStatement> else_branch) {
  return std::make_unique<IfStatement>(std::move(condition), std::move(then_branch),
                                       std::move(else_branch));
}

std::unique_ptr<CStatement> CStatement::While(std::unique_ptr<CExpression> condition,
                                              std::unique_ptr<CStatement> body) {
  return std::make_unique<WhileStatement>(std::move(condition), std::move(body));
}

std::unique_ptr<CStatement> CStatement::DoWhile(std::unique_ptr<CStatement> body,
                                                std::unique_ptr<CExpression> condition) {
  return std::make_unique<DoWhileStatement>(std::move(body), std::move(condition));
}

std::unique_ptr<CStatement> CStatement::For(std::unique_ptr<CStatement> init,
                                            std::unique_ptr<CExpression> condition,
                                            std::unique_ptr<CExpression> step,
                                            std::unique_ptr<CStatement> body) {
  return std::make_unique<ForStatement>(std::move(init), std::move(condition), std::move(step),
                                        std::move(body));
}

std::unique_ptr<CStatement> CStatement::Return(std::unique_ptr<CExpression> return_value) {
  return std::make_unique<ReturnStatement>(std::move(return_value));
}

std::unique_ptr<CStatement> CStatement::Break() {
  return std::make_unique<BreakStatement>();
}

std::unique_ptr<CStatement> CStatement::Continue() {
  return std::make_unique<ContinueStatement>();
}

std::unique_ptr<CStatement> CStatement::Goto(std::string label) {
  return std::make_unique<GotoStatement>(std::move(label));
}

std::unique_ptr<CStatement> CStatement::Label(std::string label) {
  return std::make_unique<LabelStatement>(std::move(label));
}

std::unique_ptr<CStatement> CStatement::Switch(std::unique_ptr<CExpression> condition,
                                               std::vector<SwitchCase> cases) {
  return std::make_unique<SwitchStatement>(std::move(condition), std::move(cases));
}

std::unique_ptr<CStatement> CStatement::Case(int64_t value) {
  return std::make_unique<CaseStatement>(value);
}

std::unique_ptr<CStatement> CStatement::Default() {
  return std::make_unique<CaseStatement>(0, /*is_default=*/true);
}

std::unique_ptr<CStatement> CStatement::Comment(std::string text) {
  return std::make_unique<CommentStatement>(std::move(text));
}

// --- CompoundStatement ---

void CompoundStatement::AddStatement(std::unique_ptr<CStatement> statement) {
  if (statement == nullptr) return;
  // Prune unreachable dead statements within this compound block.  If the
  // preceding statement unconditionally transfers control (return, break,
  // continue, goto), any subsequent statement in the same lexical block is
  // dead and can never execute, unless it is a jump target (a label or case
  // label).  Eliminating dead code prevents compiler unreachable-code
  // warnings, avoids polluting decompiled C output, and prevents the compiler
  // from generating spurious instructions or altered basic block layouts that
  // break binary equivalence.
  if (!statements_.empty()) {
    CStatementKind last_kind = statements_.back()->Kind();
    if (last_kind == CStatementKind::kReturnStatement ||
        last_kind == CStatementKind::kBreakStatement ||
        last_kind == CStatementKind::kContinueStatement ||
        last_kind == CStatementKind::kGotoStatement) {
      if (statement->Kind() != CStatementKind::kLabelStatement &&
          statement->Kind() != CStatementKind::kCaseStatement) {
        return;
      }
    }
  }
  statements_.push_back(std::move(statement));
}

void CompoundStatement::RemoveStatementIf(std::function<bool(const CStatement&)> predicate) {
  statements_.erase(
      std::remove_if(statements_.begin(), statements_.end(),
                     [&](const std::unique_ptr<CStatement>& s) { return predicate(*s); }),
      statements_.end());
}

std::string CompoundStatement::ToString(int indent_level) const {
  std::string result = Indent(indent_level) + "{\n";
  for (const auto& stmt : statements_) {
    result += stmt->ToString(indent_level + 1);
  }
  result += Indent(indent_level) + "}\n";
  return result;
}

std::unique_ptr<CStatement> CompoundStatement::Clone() const {
  std::vector<std::unique_ptr<CStatement>> cloned;
  cloned.reserve(statements_.size());
  for (const auto& stmt : statements_) {
    cloned.push_back(stmt->Clone());
  }
  return std::make_unique<CompoundStatement>(std::move(cloned));
}

// --- ExpressionStatement ---

std::string ExpressionStatement::ToString(int indent_level) const {
  return Indent(indent_level) + expression_->ToString() + ";\n";
}

std::unique_ptr<CStatement> ExpressionStatement::Clone() const {
  return std::make_unique<ExpressionStatement>(expression_->Clone());
}

// --- VariableDeclarationStatement ---

std::string VariableDeclarationStatement::ToString(int indent_level) const {
  std::string result = Indent(indent_level);
  const bool has_array_dims = array_size_.has_value() || !type_.array_dimensions.empty();
  if (register_annotation_.has_value() && !has_array_dims) {
    result += "register ";
  }
  CType effective_type = type_;
  if (effective_type.array_dimensions.empty() && array_size_.has_value()) {
    effective_type.array_dimensions.push_back(*array_size_);
  }
  result += effective_type.FormatDeclarator(name_);
  if (register_annotation_.has_value() && !register_annotation_->empty() && !has_array_dims) {
    absl::StrAppend(&result, " asm(\"", *register_annotation_, "\")");
  }
  if (initializer_ != nullptr) {
    result += " = " + initializer_->ToString();
  }
  result += ";\n";
  return result;
}

std::unique_ptr<CStatement> VariableDeclarationStatement::Clone() const {
  return std::make_unique<VariableDeclarationStatement>(
      type_, name_, initializer_ ? initializer_->Clone() : nullptr, array_size_,
      register_annotation_);
}

// --- IfStatement ---

std::string IfStatement::ToString(int indent_level) const {
  std::string result = Indent(indent_level) + "if (" + condition_->ToString() + ") ";
  if (then_branch_->Kind() == CStatementKind::kCompoundStatement) {
    // Trim leading indent from compound statement
    std::string then_str = then_branch_->ToString(indent_level);
    size_t first_brace = then_str.find('{');
    result += then_str.substr(first_brace);
  } else {
    result += "\n" + then_branch_->ToString(indent_level + 1);
  }

  if (else_branch_ != nullptr) {
    // If then_branch ended with newline, remove it to put else on same line or next line
    if (!result.empty() && result.back() == '\n') {
      result.pop_back();
      result += " ";
    }
    result += "else ";
    if (else_branch_->Kind() == CStatementKind::kCompoundStatement ||
        else_branch_->Kind() == CStatementKind::kIfStatement) {
      std::string else_str = else_branch_->ToString(indent_level);
      size_t first_char = else_str.find_first_not_of(' ');
      result += else_str.substr(first_char);
    } else {
      result += "\n" + else_branch_->ToString(indent_level + 1);
    }
  }
  return result;
}

std::unique_ptr<CStatement> IfStatement::Clone() const {
  return std::make_unique<IfStatement>(condition_->Clone(), then_branch_->Clone(),
                                       else_branch_ ? else_branch_->Clone() : nullptr);
}

// --- WhileStatement ---

std::string WhileStatement::ToString(int indent_level) const {
  std::string result = Indent(indent_level) + "while (" + condition_->ToString() + ") ";
  if (body_->Kind() == CStatementKind::kCompoundStatement) {
    std::string body_str = body_->ToString(indent_level);
    size_t first_brace = body_str.find('{');
    result += body_str.substr(first_brace);
  } else {
    result += "\n" + body_->ToString(indent_level + 1);
  }
  return result;
}

std::unique_ptr<CStatement> WhileStatement::Clone() const {
  return std::make_unique<WhileStatement>(condition_->Clone(), body_->Clone());
}

// --- DoWhileStatement ---

std::string DoWhileStatement::ToString(int indent_level) const {
  std::string result = Indent(indent_level) + "do ";
  if (body_->Kind() == CStatementKind::kCompoundStatement) {
    std::string body_str = body_->ToString(indent_level);
    size_t first_brace = body_str.find('{');
    result += body_str.substr(first_brace);
  } else {
    result += "\n" + body_->ToString(indent_level + 1);
  }
  if (!result.empty() && result.back() == '\n') {
    result.pop_back();
    result += " ";
  }
  result += "while (" + condition_->ToString() + ");\n";
  return result;
}

std::unique_ptr<CStatement> DoWhileStatement::Clone() const {
  return std::make_unique<DoWhileStatement>(body_->Clone(), condition_->Clone());
}

// --- ForStatement ---

std::string ForStatement::ToString(int indent_level) const {
  std::string init_str;
  if (init_ != nullptr) {
    init_str = init_->ToString(0);
    // Remove newline and trailing semicolon if present
    while (!init_str.empty() && (init_str.back() == '\n' || init_str.back() == ';')) {
      init_str.pop_back();
    }
  }
  std::string cond_str = condition_ ? condition_->ToString() : "";
  std::string step_str = step_ ? step_->ToString() : "";

  std::string result =
      Indent(indent_level) + absl::StrFormat("for (%s; %s; %s) ", init_str, cond_str, step_str);
  if (body_->Kind() == CStatementKind::kCompoundStatement) {
    std::string body_str = body_->ToString(indent_level);
    size_t first_brace = body_str.find('{');
    result += body_str.substr(first_brace);
  } else {
    result += "\n" + body_->ToString(indent_level + 1);
  }
  return result;
}

std::unique_ptr<CStatement> ForStatement::Clone() const {
  return std::make_unique<ForStatement>(init_ ? init_->Clone() : nullptr,
                                        condition_ ? condition_->Clone() : nullptr,
                                        step_ ? step_->Clone() : nullptr, body_->Clone());
}

// --- ReturnStatement ---

std::string ReturnStatement::ToString(int indent_level) const {
  if (return_value_ != nullptr) {
    return Indent(indent_level) + "return " + return_value_->ToString() + ";\n";
  }
  return Indent(indent_level) + "return;\n";
}

std::unique_ptr<CStatement> ReturnStatement::Clone() const {
  return std::make_unique<ReturnStatement>(return_value_ ? return_value_->Clone() : nullptr);
}

// --- BreakStatement ---

std::string BreakStatement::ToString(int indent_level) const {
  return Indent(indent_level) + "break;\n";
}

std::unique_ptr<CStatement> BreakStatement::Clone() const {
  return std::make_unique<BreakStatement>();
}

// --- ContinueStatement ---

std::string ContinueStatement::ToString(int indent_level) const {
  return Indent(indent_level) + "continue;\n";
}

std::unique_ptr<CStatement> ContinueStatement::Clone() const {
  return std::make_unique<ContinueStatement>();
}

// --- GotoStatement ---

std::string GotoStatement::ToString(int indent_level) const {
  return Indent(indent_level) + "goto " + label_ + ";\n";
}

std::unique_ptr<CStatement> GotoStatement::Clone() const {
  return std::make_unique<GotoStatement>(label_);
}

// --- LabelStatement ---

std::string LabelStatement::ToString(int /*indent_level*/) const {
  return label_ + ":\n";
}

std::unique_ptr<CStatement> LabelStatement::Clone() const {
  return std::make_unique<LabelStatement>(label_);
}

// --- SwitchCase ---

SwitchCase SwitchCase::Clone() const {
  SwitchCase copy;
  copy.case_values = case_values;
  copy.is_default = is_default;
  if (body != nullptr) {
    copy.body = std::unique_ptr<CompoundStatement>(
        static_cast<CompoundStatement*>(body->Clone().release()));
  }
  return copy;
}

// --- CaseStatement ---

std::string CaseStatement::ToString(int indent_level) const {
  if (is_default_) {
    return Indent(indent_level) + "default:\n";
  }
  return Indent(indent_level) + "case " + std::to_string(value_) + ":\n";
}

std::unique_ptr<CStatement> CaseStatement::Clone() const {
  return std::make_unique<CaseStatement>(value_, is_default_);
}

// --- SwitchStatement ---

std::string SwitchStatement::ToString(int indent_level) const {
  std::string result = Indent(indent_level) + "switch (" + condition_->ToString() + ") {\n";
  for (const auto& switch_case : cases_) {
    for (int64_t val : switch_case.case_values) {
      result += Indent(indent_level + 1) + "case " + std::to_string(val) + ":\n";
    }
    if (switch_case.is_default) {
      result += Indent(indent_level + 1) + "default:\n";
    }
    if (switch_case.body != nullptr && !switch_case.body->IsEmpty()) {
      for (const auto& stmt : switch_case.body->Statements()) {
        result += stmt->ToString(indent_level + 2);
      }
    }
  }
  result += Indent(indent_level) + "}\n";
  return result;
}

std::unique_ptr<CStatement> SwitchStatement::Clone() const {
  std::vector<SwitchCase> cloned_cases;
  cloned_cases.reserve(cases_.size());
  for (const auto& c : cases_) {
    cloned_cases.push_back(c.Clone());
  }
  return std::make_unique<SwitchStatement>(condition_->Clone(), std::move(cloned_cases));
}

// --- CommentStatement ---

std::string CommentStatement::ToString(int indent_level) const {
  return Indent(indent_level) + "/* " + text_ + " */\n";
}

std::unique_ptr<CStatement> CommentStatement::Clone() const {
  return std::make_unique<CommentStatement>(text_);
}

// --- CParameter ---

std::string CParameter::ToString() const {
  return is_register ? absl::StrCat("register ", type.FormatDeclarator(name))
                     : type.FormatDeclarator(name);
}

// --- FunctionDeclaration ---

namespace {

std::string FormatFunctionSignatureHeader(const CType& return_type, std::string_view name,
                                          const std::vector<CParameter>& parameters, bool is_static,
                                          bool is_variadic) {
  std::vector<std::string> parameter_strings;
  parameter_strings.reserve(parameters.size() + (is_variadic ? 1 : 0));
  for (const auto& parameter : parameters) {
    parameter_strings.push_back(parameter.ToString());
  }
  if (is_variadic) {
    parameter_strings.push_back("...");
  }
  const std::string_view prefix = is_static ? "static " : "";
  const std::string parameters_joined =
      parameter_strings.empty() ? "void" : absl::StrJoin(parameter_strings, ", ");
  if (return_type.function_type != nullptr && return_type.pointer_depth > 0) {
    return absl::StrCat(
        prefix, return_type.FormatDeclarator(absl::StrFormat("%s(%s)", name, parameters_joined)));
  }
  return absl::StrFormat("%s%s %s(%s)", prefix, return_type.ToString(), name, parameters_joined);
}

}  // namespace

std::string FunctionDeclaration::Prototype() const {
  return absl::StrCat(
      FormatFunctionSignatureHeader(return_type_, name_, parameters_, is_static_, is_variadic_),
      ";\n");
}

std::string FunctionDeclaration::ToString() const {
  return absl::StrCat(
      FormatFunctionSignatureHeader(return_type_, name_, parameters_, is_static_, is_variadic_),
      " ", body_->ToString(0));
}

FunctionDeclaration FunctionDeclaration::Clone() const {
  std::unique_ptr<CompoundStatement> cloned_body;
  if (body_ != nullptr) {
    cloned_body = std::unique_ptr<CompoundStatement>(
        static_cast<CompoundStatement*>(body_->Clone().release()));
  }
  FunctionDeclaration cloned(return_type_, name_, parameters_, std::move(cloned_body), is_static_,
                             optimization_mode_, is_variadic_);
  cloned.MutableExternalDeclarations() = external_declarations_;
  cloned.SetSuppressAllCseBarriers(suppress_all_cse_barriers_);
  cloned.MutableSuppressedCseBarrierVars() = suppressed_cse_barrier_vars_;
  return cloned;
}

namespace {

bool IsValidCIdentifier(std::string_view name) {
  if (name.empty()) return false;
  if (!isalpha(name.front()) && name.front() != '_') return false;
  for (char c : name) {
    if (!isalnum(c) && c != '_') return false;
  }
  return true;
}

bool IsKeywordOrBuiltin(std::string_view name) {
  if (absl::StartsWith(name, "__builtin_")) {
    return true;
  }
  static const absl::flat_hash_set<std::string_view> k_builtins = {
      "sizeof", "NULL", "TRUE",   "FALSE",  "true",  "false",    "void", "s8",   "u8",
      "s16",    "u16",  "s32",    "u32",    "s64",   "u64",      "f32",  "f64",  "if",
      "while",  "for",  "switch", "return", "break", "continue", "goto", "case", "default"};
  return k_builtins.contains(name);
}

void CollectLocalVariablesFromStatement(const CStatement& stmt,
                                        std::map<std::string, CType>& local_vars) {
  switch (stmt.Kind()) {
    case CStatementKind::kCompoundStatement: {
      const auto& comp = static_cast<const CompoundStatement&>(stmt);
      for (const auto& s : comp.Statements()) {
        if (s != nullptr) {
          CollectLocalVariablesFromStatement(*s, local_vars);
        }
      }
      break;
    }
    case CStatementKind::kVariableDeclarationStatement: {
      const auto& var_decl = static_cast<const VariableDeclarationStatement&>(stmt);
      local_vars[var_decl.Name()] = var_decl.Type();
      break;
    }
    case CStatementKind::kIfStatement: {
      const auto& if_stmt = static_cast<const IfStatement&>(stmt);
      CollectLocalVariablesFromStatement(if_stmt.ThenBranch(), local_vars);
      if (if_stmt.ElseBranch() != nullptr) {
        CollectLocalVariablesFromStatement(*if_stmt.ElseBranch(), local_vars);
      }
      break;
    }
    case CStatementKind::kWhileStatement: {
      const auto& while_stmt = static_cast<const WhileStatement&>(stmt);
      CollectLocalVariablesFromStatement(while_stmt.Body(), local_vars);
      break;
    }
    case CStatementKind::kDoWhileStatement: {
      const auto& do_while = static_cast<const DoWhileStatement&>(stmt);
      CollectLocalVariablesFromStatement(do_while.Body(), local_vars);
      break;
    }
    case CStatementKind::kForStatement: {
      const auto& for_stmt = static_cast<const ForStatement&>(stmt);
      if (for_stmt.Init() != nullptr) {
        CollectLocalVariablesFromStatement(*for_stmt.Init(), local_vars);
      }
      CollectLocalVariablesFromStatement(for_stmt.Body(), local_vars);
      break;
    }
    case CStatementKind::kSwitchStatement: {
      const auto& switch_stmt = static_cast<const SwitchStatement&>(stmt);
      for (const auto& c : switch_stmt.Cases()) {
        if (c.body != nullptr) {
          CollectLocalVariablesFromStatement(*c.body, local_vars);
        }
      }
      break;
    }
    default:
      break;
  }
}

bool IsDeclaredFunctionPointer(const std::string& name, const std::optional<CType>& symbol_type,
                               const std::map<std::string, CType>& external_decls) {
  auto is_fn_ptr = [](const CType& t) { return t.function_type != nullptr && t.pointer_depth > 0; };
  if (symbol_type.has_value() && is_fn_ptr(*symbol_type)) {
    return true;
  }
  auto it = external_decls.find(name);
  return it != external_decls.end() && is_fn_ptr(it->second);
}

bool IsDeclaredDirectFunction(const std::string& name, const std::optional<CType>& symbol_type,
                              const std::map<std::string, CType>& external_decls) {
  auto is_direct_fn = [](const CType& t) {
    return t.function_type != nullptr && t.pointer_depth == 0;
  };
  if (symbol_type.has_value() && is_direct_fn(*symbol_type)) {
    return true;
  }
  auto it = external_decls.find(name);
  return it != external_decls.end() && is_direct_fn(it->second);
}

void VisitExpression(const CExpression& expr, ReferencedSymbols& symbols,
                     const std::map<std::string, CType>& local_vars,
                     const std::map<std::string, CType>& external_decls);
void VisitStatement(const CStatement& stmt, ReferencedSymbols& symbols,
                    const std::map<std::string, CType>& local_vars,
                    const std::map<std::string, CType>& external_decls);

void VisitExpression(const CExpression& expr, ReferencedSymbols& symbols,
                     const std::map<std::string, CType>& local_vars,
                     const std::map<std::string, CType>& external_decls) {
  switch (expr.Kind()) {
    case CExpressionKind::kIdentifier: {
      const auto& id = static_cast<const IdentifierExpression&>(expr);
      const std::string& name = id.Name();
      if (IsValidCIdentifier(name) && !IsKeywordOrBuiltin(name) &&
          symbols.local_variables.count(name) == 0) {
        if (IsDeclaredDirectFunction(name, id.SymbolType(), external_decls)) {
          symbols.external_functions.insert(name);
          symbols.external_data.erase(name);
        } else if (symbols.external_functions.count(name) == 0) {
          symbols.external_data.insert(name);
          if (id.SymbolType().has_value()) {
            auto existing_it = symbols.inferred_data_types.find(name);
            std::string new_type_str = id.SymbolType()->ToString();
            if (existing_it == symbols.inferred_data_types.end() ||
                existing_it->second.ToString() != absl::StrCat("volatile ", new_type_str)) {
              symbols.inferred_data_types[name] = *id.SymbolType();
            }
          }
          if (id.IsArraySymbol()) {
            symbols.array_data_symbols.insert(name);
          }
        }
      }
      break;
    }
    case CExpressionKind::kCallExpression: {
      const auto& call = static_cast<const CallExpression&>(expr);
      if (call.Callee().Kind() == CExpressionKind::kIdentifier) {
        const auto& id = static_cast<const IdentifierExpression&>(call.Callee());
        const std::string& callee_name = id.Name();
        if (IsValidCIdentifier(callee_name) && !IsKeywordOrBuiltin(callee_name) &&
            symbols.local_variables.count(callee_name) == 0) {
          if (IsDeclaredFunctionPointer(callee_name, id.SymbolType(), external_decls)) {
            VisitExpression(call.Callee(), symbols, local_vars, external_decls);
          } else {
            symbols.external_functions.insert(callee_name);
            symbols.external_data.erase(callee_name);
          }
        } else if (absl::StartsWith(callee_name, "((") && absl::EndsWith(callee_name, ")")) {
          size_t cast_end = callee_name.find("(*)())");
          if (cast_end != std::string::npos) {
            std::string inner_name =
                callee_name.substr(cast_end + 6, callee_name.size() - (cast_end + 6) - 1);
            if (IsValidCIdentifier(inner_name) && !IsKeywordOrBuiltin(inner_name) &&
                symbols.local_variables.count(inner_name) == 0) {
              if (absl::StartsWith(inner_name, "func_")) {
                symbols.external_functions.insert(inner_name);
                symbols.external_data.erase(inner_name);
              } else if (symbols.external_functions.count(inner_name) == 0) {
                symbols.external_data.insert(inner_name);
              }
            }
          } else {
            size_t proto_end = callee_name.find("))");
            if (proto_end != std::string::npos) {
              std::string inner_name =
                  callee_name.substr(proto_end + 2, callee_name.size() - (proto_end + 2) - 1);
              if (IsValidCIdentifier(inner_name) && !IsKeywordOrBuiltin(inner_name) &&
                  symbols.local_variables.count(inner_name) == 0) {
                symbols.external_functions.insert(inner_name);
                symbols.external_data.erase(inner_name);
              }
            }
          }
        }
      } else {
        VisitExpression(call.Callee(), symbols, local_vars, external_decls);
      }
      for (const auto& arg : call.Arguments()) {
        if (arg != nullptr) {
          VisitExpression(*arg, symbols, local_vars, external_decls);
        }
      }
      break;
    }
    case CExpressionKind::kUnaryExpression: {
      const auto& unary = static_cast<const UnaryExpression&>(expr);
      VisitExpression(unary.Operand(), symbols, local_vars, external_decls);
      break;
    }
    case CExpressionKind::kBinaryExpression: {
      const auto& binary = static_cast<const BinaryExpression&>(expr);
      VisitExpression(binary.Lhs(), symbols, local_vars, external_decls);
      VisitExpression(binary.Rhs(), symbols, local_vars, external_decls);
      break;
    }
    case CExpressionKind::kAssignmentExpression: {
      const auto& assign = static_cast<const AssignmentExpression&>(expr);
      const CExpression* rhs = &assign.Rhs();
      if (rhs->Kind() == CExpressionKind::kCastExpression) {
        rhs = &static_cast<const CastExpression*>(rhs)->Operand();
      }
      if (rhs->Kind() == CExpressionKind::kCallExpression) {
        const auto& call = static_cast<const CallExpression&>(*rhs);
        if (call.Callee().Kind() == CExpressionKind::kIdentifier) {
          const auto& callee_id = static_cast<const IdentifierExpression&>(call.Callee());
          const std::string& callee_name = callee_id.Name();
          if (IsValidCIdentifier(callee_name) && !IsKeywordOrBuiltin(callee_name) &&
              symbols.local_variables.count(callee_name) == 0 &&
              !IsDeclaredFunctionPointer(callee_name, callee_id.SymbolType(), external_decls) &&
              assign.Lhs().Kind() == CExpressionKind::kIdentifier) {
            const auto& lhs_id = static_cast<const IdentifierExpression&>(assign.Lhs());
            auto it = local_vars.find(lhs_id.Name());
            if (it != local_vars.end()) {
              symbols.inferred_function_return_types[callee_name] = it->second;
            } else if (lhs_id.Name() == "f0_d" || absl::EndsWith(lhs_id.Name(), "_d")) {
              symbols.inferred_function_return_types[callee_name] = CType::F64();
            } else if (lhs_id.Name() == "f0" ||
                       (lhs_id.Name().size() >= 2 && lhs_id.Name()[0] == 'f' &&
                        std::isdigit(static_cast<unsigned char>(lhs_id.Name()[1])))) {
              symbols.inferred_function_return_types[callee_name] = CType::F32();
            } else if (lhs_id.Name() == "v0") {
              symbols.inferred_function_return_types[callee_name] = CType::S32();
            }
          }
        }
      }
      VisitExpression(assign.Lhs(), symbols, local_vars, external_decls);
      VisitExpression(assign.Rhs(), symbols, local_vars, external_decls);
      break;
    }
    case CExpressionKind::kCastExpression: {
      const auto& cast = static_cast<const CastExpression&>(expr);
      VisitExpression(cast.Operand(), symbols, local_vars, external_decls);
      break;
    }
    case CExpressionKind::kMemberAccessExpression: {
      const auto& member = static_cast<const MemberAccessExpression&>(expr);
      VisitExpression(member.Object(), symbols, local_vars, external_decls);
      break;
    }
    case CExpressionKind::kArrayIndexExpression: {
      const auto& arr = static_cast<const ArrayIndexExpression&>(expr);
      if (arr.Array().Kind() == CExpressionKind::kIdentifier) {
        const auto& id = static_cast<const IdentifierExpression&>(arr.Array());
        const std::string& name = id.Name();
        if (IsValidCIdentifier(name) && !IsKeywordOrBuiltin(name) &&
            symbols.local_variables.count(name) == 0 &&
            symbols.external_functions.count(name) == 0) {
          symbols.array_data_symbols.insert(name);
        }
      }
      VisitExpression(arr.Array(), symbols, local_vars, external_decls);
      VisitExpression(arr.Index(), symbols, local_vars, external_decls);
      break;
    }
    case CExpressionKind::kTernaryExpression: {
      const auto& ternary = static_cast<const TernaryExpression&>(expr);
      VisitExpression(ternary.Condition(), symbols, local_vars, external_decls);
      VisitExpression(ternary.TrueExpression(), symbols, local_vars, external_decls);
      VisitExpression(ternary.FalseExpression(), symbols, local_vars, external_decls);
      break;
    }
    case CExpressionKind::kIntegerLiteral:
    case CExpressionKind::kFloatLiteral:
    case CExpressionKind::kStringLiteral:
      break;
  }
}

void VisitStatement(const CStatement& stmt, ReferencedSymbols& symbols,
                    const std::map<std::string, CType>& local_vars,
                    const std::map<std::string, CType>& external_decls) {
  switch (stmt.Kind()) {
    case CStatementKind::kCompoundStatement: {
      const auto& comp = static_cast<const CompoundStatement&>(stmt);
      for (const auto& s : comp.Statements()) {
        if (s != nullptr) {
          VisitStatement(*s, symbols, local_vars, external_decls);
        }
      }
      break;
    }
    case CStatementKind::kExpressionStatement: {
      const auto& expr_stmt = static_cast<const ExpressionStatement&>(stmt);
      VisitExpression(expr_stmt.Expression(), symbols, local_vars, external_decls);
      break;
    }
    case CStatementKind::kVariableDeclarationStatement: {
      const auto& var_decl = static_cast<const VariableDeclarationStatement&>(stmt);
      if (var_decl.Initializer() != nullptr) {
        const CExpression* init = var_decl.Initializer();
        if (init->Kind() == CExpressionKind::kCastExpression) {
          init = &static_cast<const CastExpression*>(init)->Operand();
        }
        if (init->Kind() == CExpressionKind::kCallExpression) {
          const auto& call = static_cast<const CallExpression&>(*init);
          if (call.Callee().Kind() == CExpressionKind::kIdentifier) {
            const auto& callee_id = static_cast<const IdentifierExpression&>(call.Callee());
            const std::string& callee_name = callee_id.Name();
            if (IsValidCIdentifier(callee_name) && !IsKeywordOrBuiltin(callee_name) &&
                symbols.local_variables.count(callee_name) == 0 &&
                !IsDeclaredFunctionPointer(callee_name, callee_id.SymbolType(), external_decls)) {
              symbols.inferred_function_return_types[callee_name] = var_decl.Type();
            }
          }
        }
        VisitExpression(*var_decl.Initializer(), symbols, local_vars, external_decls);
      }
      break;
    }
    case CStatementKind::kReturnStatement: {
      const auto& ret = static_cast<const ReturnStatement&>(stmt);
      if (ret.ReturnValue() != nullptr) {
        VisitExpression(*ret.ReturnValue(), symbols, local_vars, external_decls);
      }
      break;
    }
    case CStatementKind::kIfStatement: {
      const auto& if_stmt = static_cast<const IfStatement&>(stmt);
      VisitExpression(if_stmt.Condition(), symbols, local_vars, external_decls);
      VisitStatement(if_stmt.ThenBranch(), symbols, local_vars, external_decls);
      if (if_stmt.ElseBranch() != nullptr) {
        VisitStatement(*if_stmt.ElseBranch(), symbols, local_vars, external_decls);
      }
      break;
    }
    case CStatementKind::kWhileStatement: {
      const auto& while_stmt = static_cast<const WhileStatement&>(stmt);
      VisitExpression(while_stmt.Condition(), symbols, local_vars, external_decls);
      VisitStatement(while_stmt.Body(), symbols, local_vars, external_decls);
      break;
    }
    case CStatementKind::kDoWhileStatement: {
      const auto& do_while = static_cast<const DoWhileStatement&>(stmt);
      VisitStatement(do_while.Body(), symbols, local_vars, external_decls);
      VisitExpression(do_while.Condition(), symbols, local_vars, external_decls);
      break;
    }
    case CStatementKind::kForStatement: {
      const auto& for_stmt = static_cast<const ForStatement&>(stmt);
      if (for_stmt.Init() != nullptr) {
        VisitStatement(*for_stmt.Init(), symbols, local_vars, external_decls);
      }
      if (for_stmt.Condition() != nullptr) {
        VisitExpression(*for_stmt.Condition(), symbols, local_vars, external_decls);
      }
      if (for_stmt.Step() != nullptr) {
        VisitExpression(*for_stmt.Step(), symbols, local_vars, external_decls);
      }
      VisitStatement(for_stmt.Body(), symbols, local_vars, external_decls);
      break;
    }
    case CStatementKind::kSwitchStatement: {
      const auto& switch_stmt = static_cast<const SwitchStatement&>(stmt);
      VisitExpression(switch_stmt.Condition(), symbols, local_vars, external_decls);
      for (const auto& c : switch_stmt.Cases()) {
        if (c.body != nullptr) {
          VisitStatement(*c.body, symbols, local_vars, external_decls);
        }
      }
      break;
    }
    case CStatementKind::kBreakStatement:
    case CStatementKind::kContinueStatement:
    case CStatementKind::kGotoStatement:
    case CStatementKind::kLabelStatement:
    case CStatementKind::kCaseStatement:
    case CStatementKind::kCommentStatement:
      break;
  }
}

}  // namespace

ReferencedSymbols CollectReferencedSymbols(const FunctionDeclaration& function) {
  ReferencedSymbols symbols;
  std::map<std::string, CType> local_var_types;

  // 1. Collect function parameters
  for (const auto& param : function.Parameters()) {
    symbols.local_variables.insert(param.name);
    local_var_types[param.name] = param.type;
  }

  // 2. Collect declared local variables
  if (function.HasBody()) {
    CollectLocalVariablesFromStatement(function.Body(), local_var_types);
  }
  for (const auto& [name, type] : local_var_types) {
    symbols.local_variables.insert(name);
  }

  // 3. Traverse body expressions and statements to collect referenced external symbols and infer
  // types
  if (function.HasBody()) {
    VisitStatement(function.Body(), symbols, local_var_types, function.ExternalDeclarations());
  }

  return symbols;
}

}  // namespace rom_nom_nom
