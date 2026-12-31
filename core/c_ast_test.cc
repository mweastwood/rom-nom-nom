#include "core/c_ast.h"

#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"

namespace rom_nom_nom {
namespace {

using ::testing::HasSubstr;
using ::testing::NotNull;

TEST(CAstTest, CTypeBasic) {
  CType void_type = CType::Void();
  EXPECT_EQ(void_type.ToString(), "void");

  CType s32_type = CType::S32();
  EXPECT_EQ(s32_type.ToString(), "s32");

  CType s32_ptr = s32_type.MakePointer();
  EXPECT_EQ(s32_ptr.ToString(), "s32*");

  CType s32_ptr_ptr = s32_ptr.MakePointer();
  EXPECT_EQ(s32_ptr_ptr.ToString(), "s32**");

  CType custom = CType::Named("Gfx");
  EXPECT_EQ(custom.ToString(), "Gfx");
  EXPECT_EQ(custom.MakePointer().ToString(), "Gfx*");
}

TEST(CAstTest, IntegerLiteralExpressions) {
  auto lit1 = CExpression::Integer(42);
  EXPECT_EQ(lit1->Kind(), CExpressionKind::kIntegerLiteral);
  EXPECT_EQ(lit1->ToString(), "42");

  auto lit_hex = CExpression::Integer(0x801F0000, /*is_hex=*/true);
  EXPECT_EQ(lit_hex->ToString(), "0x801F0000");

  auto lit_unsigned = CExpression::Integer(100, /*is_hex=*/false, /*is_unsigned=*/true);
  EXPECT_EQ(lit_unsigned->ToString(), "100U");

  auto clone = lit_hex->Clone();
  ASSERT_THAT(clone, NotNull());
  EXPECT_EQ(clone->ToString(), "0x801F0000");
}

TEST(CAstTest, FloatLiteralExpressions) {
  auto f1 = CExpression::Float(3.14, /*is_float=*/true);
  EXPECT_EQ(f1->Kind(), CExpressionKind::kFloatLiteral);
  EXPECT_EQ(f1->ToString(), "3.14f");

  auto f_int = CExpression::Float(5.0, /*is_float=*/true);
  EXPECT_EQ(f_int->ToString(), "5.0f");

  auto d1 = CExpression::Float(2.5, /*is_float=*/false);
  EXPECT_EQ(d1->ToString(), "2.5");
}

TEST(CAstTest, IdentifierAndStringExpressions) {
  auto id = CExpression::Identifier("g_counter");
  EXPECT_EQ(id->Kind(), CExpressionKind::kIdentifier);
  EXPECT_EQ(id->ToString(), "g_counter");

  auto str = CExpression::String("Hello, World!");
  EXPECT_EQ(str->Kind(), CExpressionKind::kStringLiteral);
  EXPECT_EQ(str->ToString(), "\"Hello, World!\"");
}

TEST(CAstTest, UnaryAndBinaryExpressions) {
  auto var_x = CExpression::Identifier("x");
  auto neg_x = CExpression::Unary("-", std::move(var_x));
  EXPECT_EQ(neg_x->Kind(), CExpressionKind::kUnaryExpression);
  EXPECT_EQ(neg_x->ToString(), "-x");

  auto add = CExpression::Binary("+", CExpression::Identifier("a"), CExpression::Identifier("b"));
  EXPECT_EQ(add->Kind(), CExpressionKind::kBinaryExpression);
  EXPECT_EQ(add->ToString(), "(a + b)");

  auto deref = CExpression::Unary("*", CExpression::Identifier("ptr"));
  EXPECT_EQ(deref->ToString(), "*ptr");

  auto address_of = CExpression::Unary("&", CExpression::Identifier("val"));
  EXPECT_EQ(address_of->ToString(), "&val");
}

TEST(CAstTest, AssignmentAndCallExpressions) {
  auto assign =
      CExpression::Assignment("=", CExpression::Identifier("result"), CExpression::Integer(10));
  EXPECT_EQ(assign->Kind(), CExpressionKind::kAssignmentExpression);
  EXPECT_EQ(assign->ToString(), "result = 10");

  std::vector<std::unique_ptr<CExpression>> args;
  args.push_back(CExpression::Identifier("a0"));
  args.push_back(CExpression::Integer(4));
  auto call = CExpression::Call(CExpression::Identifier("osWritebackDCache"), std::move(args));
  EXPECT_EQ(call->Kind(), CExpressionKind::kCallExpression);
  EXPECT_EQ(call->ToString(), "osWritebackDCache(a0, 4)");
}

TEST(CAstTest, CastMemberAndArrayIndexExpressions) {
  auto cast = CExpression::Cast(CType::U32(), CExpression::Identifier("reg"));
  EXPECT_EQ(cast->Kind(), CExpressionKind::kCastExpression);
  EXPECT_EQ(cast->ToString(), "(u32)reg");

  auto member_dot = CExpression::MemberAccess(CExpression::Identifier("obj"), "field");
  EXPECT_EQ(member_dot->ToString(), "obj.field");

  auto member_arrow = CExpression::MemberAccess(CExpression::Identifier("ptr"), "field",
                                                /*is_arrow=*/true);
  EXPECT_EQ(member_arrow->ToString(), "ptr->field");

  auto arr_idx = CExpression::ArrayIndex(CExpression::Identifier("table"), CExpression::Integer(3));
  EXPECT_EQ(arr_idx->ToString(), "table[3]");

  auto ternary = CExpression::Ternary(CExpression::Identifier("cond"), CExpression::Integer(1),
                                      CExpression::Integer(0));
  EXPECT_EQ(ternary->ToString(), "(cond ? 1 : 0)");
}

TEST(CAstTest, VariableDeclarationAndExpressionStatements) {
  auto var_decl = CStatement::VariableDeclaration(CType::S32(), "counter", CExpression::Integer(0));
  EXPECT_EQ(var_decl->Kind(), CStatementKind::kVariableDeclarationStatement);
  EXPECT_EQ(var_decl->ToString(0), "s32 counter = 0;\n");

  auto expr_stmt = CStatement::Expression(
      CExpression::Assignment("+=", CExpression::Identifier("counter"), CExpression::Integer(1)));
  EXPECT_EQ(expr_stmt->Kind(), CStatementKind::kExpressionStatement);
  EXPECT_EQ(expr_stmt->ToString(1), "    counter += 1;\n");
}

TEST(CAstTest, VariableDeclarationArray) {
  auto arr_decl = CStatement::VariableDeclaration(CType::U8(), "buffer", nullptr, 128);
  EXPECT_EQ(arr_decl->Kind(), CStatementKind::kVariableDeclarationStatement);
  EXPECT_EQ(arr_decl->ToString(0), "u8 buffer[128];\n");

  const auto* var_stmt = static_cast<const VariableDeclarationStatement*>(arr_decl.get());
  ASSERT_TRUE(var_stmt->ArraySize().has_value());
  EXPECT_EQ(*var_stmt->ArraySize(), 128u);

  auto cloned = arr_decl->Clone();
  EXPECT_EQ(cloned->ToString(0), "u8 buffer[128];\n");
}

TEST(CAstTest, ControlFlowStatements) {
  // if (x < 10) { x = 10; } else { x = 0; }
  auto cond = CExpression::Binary("<", CExpression::Identifier("x"), CExpression::Integer(10));
  auto then_body = std::make_unique<CompoundStatement>();
  then_body->AddStatement(CStatement::Expression(
      CExpression::Assignment("=", CExpression::Identifier("x"), CExpression::Integer(10))));
  auto else_body = std::make_unique<CompoundStatement>();
  else_body->AddStatement(CStatement::Expression(
      CExpression::Assignment("=", CExpression::Identifier("x"), CExpression::Integer(0))));

  auto if_stmt = CStatement::If(std::move(cond), std::move(then_body), std::move(else_body));
  EXPECT_EQ(if_stmt->Kind(), CStatementKind::kIfStatement);
  std::string if_str = if_stmt->ToString(0);
  EXPECT_THAT(if_str, HasSubstr("if ((x < 10)) {"));
  EXPECT_THAT(if_str, HasSubstr("else {"));

  // while (i < 5) { i = i + 1; }
  auto while_body = std::make_unique<CompoundStatement>();
  while_body->AddStatement(CStatement::Expression(CExpression::Assignment(
      "=", CExpression::Identifier("i"),
      CExpression::Binary("+", CExpression::Identifier("i"), CExpression::Integer(1)))));
  auto while_stmt = CStatement::While(
      CExpression::Binary("<", CExpression::Identifier("i"), CExpression::Integer(5)),
      std::move(while_body));
  EXPECT_EQ(while_stmt->Kind(), CStatementKind::kWhileStatement);
  EXPECT_THAT(while_stmt->ToString(0), HasSubstr("while ((i < 5)) {"));

  // return x;
  auto ret = CStatement::Return(CExpression::Identifier("x"));
  EXPECT_EQ(ret->Kind(), CStatementKind::kReturnStatement);
  EXPECT_EQ(ret->ToString(0), "return x;\n");

  // break; continue;
  EXPECT_EQ(CStatement::Break()->ToString(0), "break;\n");
  EXPECT_EQ(CStatement::Continue()->ToString(0), "continue;\n");
}

TEST(CAstTest, SwitchAndCaseStatements) {
  auto case_zero = CStatement::Case(0);
  EXPECT_EQ(case_zero->Kind(), CStatementKind::kCaseStatement);
  EXPECT_EQ(case_zero->ToString(1), "    case 0:\n");

  auto case_def = CStatement::Default();
  EXPECT_EQ(case_def->Kind(), CStatementKind::kCaseStatement);
  EXPECT_EQ(case_def->ToString(1), "    default:\n");

  std::vector<SwitchCase> cases;

  SwitchCase case_0_1;
  case_0_1.case_values = {0, 1};
  case_0_1.body = std::make_unique<CompoundStatement>();
  case_0_1.body->AddStatement(CStatement::Expression(
      CExpression::Assignment("=", CExpression::Identifier("y"), CExpression::Integer(10))));
  case_0_1.body->AddStatement(CStatement::Break());
  cases.push_back(std::move(case_0_1));

  SwitchCase default_case;
  default_case.is_default = true;
  default_case.body = std::make_unique<CompoundStatement>();
  default_case.body->AddStatement(CStatement::Expression(
      CExpression::Assignment("=", CExpression::Identifier("y"), CExpression::Integer(0))));
  default_case.body->AddStatement(CStatement::Break());
  cases.push_back(std::move(default_case));

  auto switch_stmt = CStatement::Switch(CExpression::Identifier("x"), std::move(cases));
  EXPECT_EQ(switch_stmt->Kind(), CStatementKind::kSwitchStatement);
  std::string switch_str = switch_stmt->ToString(0);
  EXPECT_THAT(switch_str, HasSubstr("switch (x) {"));
  EXPECT_THAT(switch_str, HasSubstr("case 0:\n"));
  EXPECT_THAT(switch_str, HasSubstr("case 1:\n"));
  EXPECT_THAT(switch_str, HasSubstr("y = 10;\n"));
  EXPECT_THAT(switch_str, HasSubstr("default:\n"));
  EXPECT_THAT(switch_str, HasSubstr("y = 0;\n"));

  auto cloned = switch_stmt->Clone();
  ASSERT_THAT(cloned, NotNull());
  EXPECT_EQ(cloned->Kind(), CStatementKind::kSwitchStatement);
  EXPECT_EQ(cloned->ToString(0), switch_str);
}

TEST(CAstTest, FunctionDeclarationToString) {
  std::vector<CParameter> params;
  params.push_back(CParameter{.type = CType::S32(), .name = "arg0"});
  params.push_back(CParameter{.type = CType::S32(), .name = "arg1"});

  auto body = std::make_unique<CompoundStatement>();
  body->AddStatement(CStatement::VariableDeclaration(
      CType::S32(), "result",
      CExpression::Binary("+", CExpression::Identifier("arg0"), CExpression::Identifier("arg1"))));
  body->AddStatement(CStatement::Return(CExpression::Identifier("result")));

  FunctionDeclaration func(CType::S32(), "AddNumbers", std::move(params), std::move(body));

  EXPECT_EQ(func.Name(), "AddNumbers");
  EXPECT_EQ(func.ReturnType().ToString(), "s32");
  EXPECT_EQ(func.Parameters().size(), 2u);

  std::string code = func.ToString();
  EXPECT_THAT(code, HasSubstr("s32 AddNumbers(s32 arg0, s32 arg1) {"));
  EXPECT_THAT(code, HasSubstr("s32 result = (arg0 + arg1);"));
  EXPECT_THAT(code, HasSubstr("return result;"));
}

TEST(CAstTest, FunctionDeclarationPrototype) {
  std::vector<CParameter> parameters;
  parameters.push_back(CParameter{.type = CType::S32(), .name = "arg0"});
  parameters.push_back(CParameter{.type = CType::S32(), .name = "arg1"});

  FunctionDeclaration function_with_parameters(CType::S32(), "AddNumbers", std::move(parameters),
                                               std::make_unique<CompoundStatement>());
  EXPECT_EQ(function_with_parameters.Prototype(), "s32 AddNumbers(s32 arg0, s32 arg1);\n");

  FunctionDeclaration function_without_parameters(CType::Void(), "ClearCache", /*parameters=*/{},
                                                  std::make_unique<CompoundStatement>());
  EXPECT_EQ(function_without_parameters.Prototype(), "void ClearCache(void);\n");

  std::vector<CParameter> static_parameters;
  static_parameters.push_back(CParameter{.type = CType::S32(), .name = "size"});
  FunctionDeclaration static_function_with_parameters(
      CType::U8().MakePointer(), "AllocateBlock", std::move(static_parameters),
      std::make_unique<CompoundStatement>(), /*is_static=*/true);
  EXPECT_EQ(static_function_with_parameters.Prototype(), "static u8* AllocateBlock(s32 size);\n");

  FunctionDeclaration static_function_without_parameters(
      CType::Void(), "ResetState", /*parameters=*/{}, std::make_unique<CompoundStatement>(),
      /*is_static=*/true);
  EXPECT_EQ(static_function_without_parameters.Prototype(), "static void ResetState(void);\n");
}

TEST(CAstTest, CollectReferencedSymbolsLocalOnly) {
  std::vector<CParameter> parameters;
  parameters.push_back(CParameter{.type = CType::S32(), .name = "arg0"});
  parameters.push_back(CParameter{.type = CType::S32(), .name = "arg1"});

  auto body = std::make_unique<CompoundStatement>();
  body->AddStatement(CStatement::VariableDeclaration(
      CType::S32(), "result",
      CExpression::Binary("+", CExpression::Identifier("arg0"), CExpression::Identifier("arg1"))));
  body->AddStatement(CStatement::Return(CExpression::Identifier("result")));

  FunctionDeclaration func(CType::S32(), "AddNumbers", std::move(parameters), std::move(body));

  ReferencedSymbols symbols = CollectReferencedSymbols(func);

  EXPECT_EQ(symbols.local_variables, (std::set<std::string>{"arg0", "arg1", "result"}));
  EXPECT_TRUE(symbols.external_functions.empty());
  EXPECT_TRUE(symbols.external_data.empty());
}

TEST(CAstTest, CollectReferencedSymbolsExternalCallsAndData) {
  std::vector<CParameter> parameters;
  parameters.push_back(CParameter{.type = CType::S32(), .name = "arg0"});

  auto body = std::make_unique<CompoundStatement>();
  body->AddStatement(CStatement::VariableDeclaration(CType::S32(), "local_var"));

  // Call external function: AlphaHelper(arg0, g_audio_status)
  std::vector<std::unique_ptr<CExpression>> alpha_args;
  alpha_args.push_back(CExpression::Identifier("arg0"));
  alpha_args.push_back(CExpression::Identifier("g_audio_status"));
  body->AddStatement(CStatement::Expression(
      CExpression::Call(CExpression::Identifier("AlphaHelper"), std::move(alpha_args))));

  // Assignment: local_var = kAudioMinPitch
  body->AddStatement(CStatement::Expression(CExpression::Assignment(
      "=", CExpression::Identifier("local_var"), CExpression::Identifier("kAudioMinPitch"))));

  // Assignment: D_80100000 = sizeof(u32)
  std::vector<std::unique_ptr<CExpression>> sizeof_args;
  sizeof_args.push_back(CExpression::Identifier("u32"));
  body->AddStatement(CStatement::Expression(CExpression::Assignment(
      "=", CExpression::Identifier("D_80100000"),
      CExpression::Call(CExpression::Identifier("sizeof"), std::move(sizeof_args)))));

  // Member access: player->flags (member 'flags' should not be recorded as external symbol)
  body->AddStatement(CStatement::Expression(
      CExpression::MemberAccess(CExpression::Identifier("player"), "flags", /*is_arrow=*/true)));

  FunctionDeclaration func(CType::Void(), "ProcessAudio", std::move(parameters), std::move(body));

  ReferencedSymbols symbols = CollectReferencedSymbols(func);

  EXPECT_EQ(symbols.local_variables, (std::set<std::string>{"arg0", "local_var"}));
  EXPECT_EQ(symbols.external_functions, (std::set<std::string>{"AlphaHelper"}));
  EXPECT_EQ(symbols.external_data,
            (std::set<std::string>{"D_80100000", "g_audio_status", "kAudioMinPitch", "player"}));
  EXPECT_EQ(symbols.external_data.count("flags"), 0u);
  EXPECT_EQ(symbols.external_functions.count("sizeof"), 0u);
}

TEST(CAstTest, CollectReferencedSymbolsNestedStructures) {
  auto body = std::make_unique<CompoundStatement>();
  body->AddStatement(CStatement::VariableDeclaration(CType::S32(), "i"));

  // If statement with external condition and branch
  auto then_branch = std::make_unique<CompoundStatement>();
  std::vector<std::unique_ptr<CExpression>> call_args;
  then_branch->AddStatement(CStatement::Expression(
      CExpression::Call(CExpression::Identifier("ExternalAction"), std::move(call_args))));
  body->AddStatement(CStatement::If(
      CExpression::Binary("<", CExpression::Identifier("i"), CExpression::Identifier("g_limit")),
      std::move(then_branch)));

  // While loop
  auto while_body = std::make_unique<CompoundStatement>();
  while_body->AddStatement(CStatement::Expression(CExpression::Assignment(
      "+=", CExpression::Identifier("i"), CExpression::Identifier("kStepSize"))));
  body->AddStatement(CStatement::While(
      CExpression::Binary("!=", CExpression::Identifier("g_status"), CExpression::Integer(0)),
      std::move(while_body)));

  FunctionDeclaration func(CType::Void(), "LoopHandler", /*parameters=*/{}, std::move(body));

  ReferencedSymbols symbols = CollectReferencedSymbols(func);

  EXPECT_EQ(symbols.local_variables, (std::set<std::string>{"i"}));
  EXPECT_EQ(symbols.external_functions, (std::set<std::string>{"ExternalAction"}));
  EXPECT_EQ(symbols.external_data, (std::set<std::string>{"g_limit", "g_status", "kStepSize"}));
}

TEST(CAstTest, CollectReferencedSymbolsFiltersNonIdentifiers) {
  auto body = std::make_unique<CompoundStatement>();

  // Expressions containing invalid identifiers (e.g. starting with digits or containing symbols)
  body->AddStatement(CStatement::Expression(CExpression::Assignment(
      "=", CExpression::Identifier("123bad"), CExpression::Identifier("&D_80100000"))));

  // Call with non-identifier callee
  std::vector<std::unique_ptr<CExpression>> call_args;
  body->AddStatement(CStatement::Expression(
      CExpression::Call(CExpression::Identifier("0invalid_call"), std::move(call_args))));

  // Valid identifier to verify collection still works
  body->AddStatement(CStatement::Expression(CExpression::Assignment(
      "=", CExpression::Identifier("valid_data"), CExpression::Integer(42))));

  FunctionDeclaration func(CType::Void(), "InvalidIdentTest", /*parameters=*/{}, std::move(body));

  ReferencedSymbols symbols = CollectReferencedSymbols(func);

  EXPECT_TRUE(symbols.external_functions.empty());
  EXPECT_EQ(symbols.external_data, (std::set<std::string>{"valid_data"}));
  EXPECT_EQ(symbols.external_data.count("123bad"), 0u);
  EXPECT_EQ(symbols.external_data.count("&D_80100000"), 0u);
}

TEST(CAstTest, LargeIntegerLiteralFormattedAsHex) {
  // Values >= 0x80000000 should automatically format as hex even when is_hex is false.
  auto lit_rom_addr = CExpression::Integer(0x800266C0, /*is_hex=*/false);
  EXPECT_EQ(lit_rom_addr->ToString(), "0x800266C0");

  auto lit_neg_as_u32 = CExpression::Integer(0xFFFFFFFF, /*is_hex=*/false, /*is_unsigned=*/true);
  EXPECT_EQ(lit_neg_as_u32->ToString(), "0xFFFFFFFFU");

  // Standard values < 0x80000000 format as decimal unless is_hex is true.
  auto lit_dec = CExpression::Integer(12345, /*is_hex=*/false);
  EXPECT_EQ(lit_dec->ToString(), "12345");

  auto lit_hex_explicit = CExpression::Integer(0x100, /*is_hex=*/true);
  EXPECT_EQ(lit_hex_explicit->ToString(), "0x100");
}

TEST(CAstTest, CompoundStatementPrunesDeadCodeAfterReturn) {
  CompoundStatement compound;
  compound.AddStatement(CStatement::Expression(
      CExpression::Assignment("=", CExpression::Identifier("x"), CExpression::Integer(1))));
  compound.AddStatement(CStatement::Return(CExpression::Identifier("x")));

  // Unreachable statements following return should be pruned.
  compound.AddStatement(CStatement::Expression(
      CExpression::Assignment("=", CExpression::Identifier("x"), CExpression::Integer(2))));
  compound.AddStatement(CStatement::Return(CExpression::Integer(0)));

  std::string code = compound.ToString(0);
  EXPECT_THAT(code, HasSubstr("x = 1;"));
  EXPECT_THAT(code, HasSubstr("return x;"));
  EXPECT_THAT(code, Not(HasSubstr("x = 2;")));
  EXPECT_THAT(code, Not(HasSubstr("return 0;")));
}

TEST(CAstTest, CompoundStatementPreservesLabelsAfterReturn) {
  CompoundStatement compound;
  compound.AddStatement(CStatement::Return(CExpression::Identifier("x")));

  // A label creates a new entry point, so it and subsequent statements must be kept.
  compound.AddStatement(CStatement::Label(".L_resume"));
  compound.AddStatement(CStatement::Expression(
      CExpression::Assignment("=", CExpression::Identifier("x"), CExpression::Integer(42))));

  std::string code = compound.ToString(0);
  EXPECT_THAT(code, HasSubstr("return x;"));
  EXPECT_THAT(code, HasSubstr(".L_resume:"));
  EXPECT_THAT(code, HasSubstr("x = 42;"));
}

TEST(CAstTest, CompoundStatementPrunesDeadCodeAfterBreakAndPreservesCase) {
  CompoundStatement compound;
  compound.AddStatement(CStatement::Break());

  // Dead statement after break is pruned.
  compound.AddStatement(CStatement::Expression(
      CExpression::Assignment("=", CExpression::Identifier("y"), CExpression::Integer(10))));

  // Case label is preserved along with statements following it.
  compound.AddStatement(CStatement::Case(1));
  compound.AddStatement(CStatement::Expression(
      CExpression::Assignment("=", CExpression::Identifier("y"), CExpression::Integer(20))));

  std::string code = compound.ToString(0);
  EXPECT_THAT(code, HasSubstr("break;"));
  EXPECT_THAT(code, Not(HasSubstr("y = 10;")));
  EXPECT_THAT(code, HasSubstr("case 1:"));
  EXPECT_THAT(code, HasSubstr("y = 20;"));
}

TEST(CAstTest, CompoundStatementPrunesDeadCodeAfterContinueAndGoto) {
  CompoundStatement compound;
  compound.AddStatement(CStatement::Continue());
  compound.AddStatement(CStatement::Expression(
      CExpression::Assignment("=", CExpression::Identifier("a"), CExpression::Integer(1))));

  compound.AddStatement(CStatement::Label(".L_loop_end"));
  compound.AddStatement(CStatement::Goto(".L_top"));
  compound.AddStatement(CStatement::Expression(
      CExpression::Assignment("=", CExpression::Identifier("b"), CExpression::Integer(2))));

  std::string code = compound.ToString(0);
  EXPECT_THAT(code, HasSubstr("continue;"));
  EXPECT_THAT(code, Not(HasSubstr("a = 1;")));
  EXPECT_THAT(code, HasSubstr(".L_loop_end:"));
  EXPECT_THAT(code, HasSubstr("goto .L_top;"));
  EXPECT_THAT(code, Not(HasSubstr("b = 2;")));
}

TEST(CAstTest, CompoundStatementIgnoresNullStatement) {
  CompoundStatement compound;
  compound.AddStatement(nullptr);
  EXPECT_EQ(compound.ToString(0), "{\n}\n");
}

TEST(CAstTest, CollectReferencedSymbolsInfersFunctionReturnTypes) {
  auto body = std::make_unique<CompoundStatement>();
  body->AddStatement(CStatement::VariableDeclaration(CType::F32(), "my_float"));
  body->AddStatement(CStatement::VariableDeclaration(CType::F64(), "my_double"));

  // my_float = GetFloat();
  body->AddStatement(CStatement::Expression(
      CExpression::Assignment("=", CExpression::Identifier("my_float"),
                              CExpression::Call(CExpression::Identifier("GetFloat"), {}))));

  // my_double = GetDouble();
  body->AddStatement(CStatement::Expression(
      CExpression::Assignment("=", CExpression::Identifier("my_double"),
                              CExpression::Call(CExpression::Identifier("GetDouble"), {}))));

  // f0 = GetF0();
  body->AddStatement(CStatement::Expression(
      CExpression::Assignment("=", CExpression::Identifier("f0"),
                              CExpression::Call(CExpression::Identifier("GetF0"), {}))));

  // f0_d = GetF0D();
  body->AddStatement(CStatement::Expression(
      CExpression::Assignment("=", CExpression::Identifier("f0_d"),
                              CExpression::Call(CExpression::Identifier("GetF0D"), {}))));

  // Initializer with call: s32 count = GetCount();
  body->AddStatement(CStatement::VariableDeclaration(
      CType::S32(), "count", CExpression::Call(CExpression::Identifier("GetCount"), {})));

  // NormalAction();
  body->AddStatement(
      CStatement::Expression(CExpression::Call(CExpression::Identifier("NormalAction"), {})));

  FunctionDeclaration func(CType::Void(), "TestInference", {}, std::move(body));
  ReferencedSymbols symbols = CollectReferencedSymbols(func);

  EXPECT_EQ(symbols.inferred_function_return_types.at("GetFloat").ToString(), "f32");
  EXPECT_EQ(symbols.inferred_function_return_types.at("GetDouble").ToString(), "f64");
  EXPECT_EQ(symbols.inferred_function_return_types.at("GetF0").ToString(), "f32");
  EXPECT_EQ(symbols.inferred_function_return_types.at("GetF0D").ToString(), "f64");
  EXPECT_EQ(symbols.inferred_function_return_types.at("GetCount").ToString(), "s32");
  EXPECT_EQ(symbols.inferred_function_return_types.count("NormalAction"), 0u);
}

TEST(CAstTest, ArrayIndexParenthesizesCastAndUnaryBases) {
  auto cast_base = CExpression::ArrayIndex(
      CExpression::Cast(CType::S32().MakePointer(), CExpression::Identifier("arg0")),
      CExpression::Integer(2));
  EXPECT_EQ(cast_base->ToString(), "((s32*)arg0)[2]");

  auto unary_base = CExpression::ArrayIndex(
      CExpression::Unary("*", CExpression::Identifier("ptr_table")), CExpression::Integer(1));
  EXPECT_EQ(unary_base->ToString(), "(*ptr_table)[1]");
}

TEST(CAstTest, IdentifierSymbolMetadataAndFuncPtrCastCollection) {
  auto typed_id = std::make_unique<IdentifierExpression>("g_short_val", CType::S16());
  EXPECT_TRUE(typed_id->SymbolType().has_value());
  EXPECT_EQ(typed_id->SymbolType()->ToString(), "s16");
  EXPECT_FALSE(typed_id->IsArraySymbol());

  auto arr_id = std::make_unique<IdentifierExpression>("g_arr_val", CType::S32(),
                                                       /*is_array_symbol=*/true);
  auto cloned_arr = arr_id->Clone();
  const auto& cloned_id = static_cast<const IdentifierExpression&>(*cloned_arr);
  ASSERT_TRUE(cloned_id.SymbolType().has_value());
  EXPECT_EQ(cloned_id.SymbolType()->ToString(), "s32");
  EXPECT_TRUE(cloned_id.IsArraySymbol());

  auto body = std::make_unique<CompoundStatement>();
  body->AddStatement(CStatement::Expression(
      CExpression::Assignment("=", std::move(typed_id), CExpression::Integer(5))));
  body->AddStatement(CStatement::Expression(CExpression::Assignment(
      "=", CExpression::ArrayIndex(std::move(cloned_arr), CExpression::Integer(0)),
      CExpression::Integer(9))));
  body->AddStatement(CStatement::Expression(
      CExpression::Call(CExpression::Identifier("((void (*)())g_callback_ptr)"), {})));
  body->AddStatement(CStatement::Expression(
      CExpression::Call(CExpression::Identifier("((s64 (*)())func_801075E0)"), {})));

  FunctionDeclaration func(CType::Void(), "UseTypedGlobals", {}, std::move(body));
  ReferencedSymbols refs = CollectReferencedSymbols(func);

  EXPECT_TRUE(refs.external_data.count("g_short_val") > 0);
  EXPECT_TRUE(refs.external_data.count("g_arr_val") > 0);
  EXPECT_TRUE(refs.external_data.count("g_callback_ptr") > 0);
  EXPECT_TRUE(refs.external_functions.count("func_801075E0") > 0);
  EXPECT_EQ(refs.external_data.count("func_801075E0"), 0u);
  ASSERT_TRUE(refs.inferred_data_types.count("g_short_val") > 0);
  EXPECT_EQ(refs.inferred_data_types.at("g_short_val").ToString(), "s16");
  EXPECT_TRUE(refs.array_data_symbols.count("g_arr_val") > 0);
}

TEST(CAstTest, CompoundStatementMutableStatementsAllowsInPlaceModification) {
  CompoundStatement comp;
  comp.AddStatement(CStatement::VariableDeclaration(CType::S32(), "x", CExpression::Integer(10)));
  comp.AddStatement(CStatement::Expression(
      CExpression::Assignment("=", CExpression::Identifier("x"), CExpression::Integer(20))));

  ASSERT_EQ(comp.Statements().size(), 2u);
  EXPECT_THAT(comp.Statements()[1]->ToString(), HasSubstr("x = 20;"));

  auto& mutable_stmts = comp.MutableStatements();
  mutable_stmts[1] = CStatement::Expression(
      CExpression::Assignment("=", CExpression::Identifier("x"), CExpression::Integer(99)));

  EXPECT_THAT(comp.Statements()[1]->ToString(), HasSubstr("x = 99;"));
  EXPECT_EQ(comp.Statements().size(), 2u);
}

TEST(CAstTest, CompoundStatementRemoveStatementIfFiltersMatchingStatements) {
  CompoundStatement comp;
  comp.AddStatement(CStatement::Expression(
      CExpression::Assignment("=", CExpression::Identifier("x"), CExpression::Integer(1))));
  comp.AddStatement(CStatement::Comment("temporary note"));
  comp.AddStatement(CStatement::Expression(
      CExpression::Assignment("=", CExpression::Identifier("x"), CExpression::Integer(2))));
  comp.AddStatement(CStatement::Return(CExpression::Identifier("x")));

  ASSERT_EQ(comp.Statements().size(), 4u);

  comp.RemoveStatementIf([](const CStatement& s) {
    return s.Kind() == CStatementKind::kCommentStatement ||
           s.Kind() == CStatementKind::kReturnStatement;
  });

  ASSERT_EQ(comp.Statements().size(), 2u);
  EXPECT_THAT(comp.Statements()[0]->ToString(), HasSubstr("x = 1;"));
  EXPECT_THAT(comp.Statements()[1]->ToString(), HasSubstr("x = 2;"));
}

TEST(CAstTest, VariableDeclarationWithRegisterAnnotation) {
  auto decl =
      CStatement::VariableDeclaration(CType::S32(), "temp_s0", nullptr, std::nullopt, "$16");
  EXPECT_EQ(decl->ToString(1), "    register s32 temp_s0 asm(\"$16\");\n");

  auto cloned = decl->Clone();
  EXPECT_EQ(cloned->ToString(1), "    register s32 temp_s0 asm(\"$16\");\n");
}

TEST(CAstTest, CTypePreservesAggregateInitAndFormatsQualifiers) {
  // Verify positional and designated aggregate initialization remain valid.
  CType positional{"s32", false, 1};
  EXPECT_EQ(positional.ToString(), "s32*");
  EXPECT_FALSE(positional.is_volatile);
  EXPECT_TRUE(positional.pointer_qualifiers.empty());
  EXPECT_TRUE(positional.array_dimensions.empty());
  EXPECT_EQ(positional.record_type, nullptr);
  EXPECT_EQ(positional.function_type, nullptr);

  CType designated{.name = "f32", .pointer_depth = 1};
  EXPECT_EQ(designated.ToString(), "f32*");

  EXPECT_EQ(CType::S64().ToString(), "s64");
  EXPECT_EQ(CType::U64().ToString(), "u64");

  CType cv_ptr = CType::U32().MakeConst().MakeVolatile().MakePointer();
  EXPECT_EQ(cv_ptr.ToString(), "const volatile u32*");
  EXPECT_EQ(cv_ptr.FormatDeclarator("reg"), "const volatile u32* reg");

  CType const_ptr = CType::U32().MakePointer().MakeConst();
  EXPECT_EQ(const_ptr.ToString(), "u32* const");
  EXPECT_EQ(const_ptr.FormatDeclarator("p"), "u32* const p");

  CType multi_ptr = CType::U32()
                        .MakeConst()
                        .MakePointer(/*ptr_const=*/true, /*ptr_volatile=*/false)
                        .MakePointer(/*ptr_const=*/false, /*ptr_volatile=*/true);
  EXPECT_EQ(multi_ptr.ToString(), "const u32* const* volatile");
  EXPECT_EQ(multi_ptr.FormatDeclarator("pp"), "const u32* const* volatile pp");

  // Legacy `"volatile "` and `"const volatile "` prefixes should not duplicate qualifiers.
  CType legacy_vol = CType::Named("volatile u32").MakeVolatile().MakePointer();
  EXPECT_EQ(legacy_vol.ToString(), "volatile u32*");
  CType legacy_cv = CType::Named("const volatile u32").MakeConst().MakeVolatile().MakePointer();
  EXPECT_EQ(legacy_cv.ToString(), "const volatile u32*");
}

TEST(CAstTest, CTypeFormatsRecordsUnionsBitfieldsAndSelfReferentialStructs) {
  auto inner_struct = std::make_shared<CRecordType>(CRecordType{
      .tag = "",
      .is_union = false,
      .fields =
          {
              CRecordField{.name = "hi", .type = CType::U32()},
              CRecordField{.name = "lo", .type = CType::U32()},
          },
  });
  auto dbl_union = std::make_shared<CRecordType>(CRecordType{
      .tag = "DoubleWords",
      .is_union = true,
      .fields =
          {
              CRecordField{.name = "d", .type = CType::F64()},
              CRecordField{.name = "w", .type = CType::Record(inner_struct)},
          },
  });
  EXPECT_EQ(CType::Record(inner_struct).ToString(), "struct { u32 hi; u32 lo; }");
  EXPECT_EQ(CType::Record(dbl_union).ToString(), "union DoubleWords");
  EXPECT_EQ(CType::Record(dbl_union, /*pointer_depth=*/1).ToString(), "union DoubleWords*");

  auto bitfield_rec = std::make_shared<CRecordType>(CRecordType{
      .tag = "",
      .is_union = false,
      .is_packed = true,
      .fields =
          {
              CRecordField{.name = "opcode", .type = CType::U32(), .bitfield_width = 6},
              CRecordField{.name = "", .type = CType::U32(), .bitfield_width = 0},
              CRecordField{.name = "half", .type = CType::U16(), .array_dimensions = {2}},
              CRecordField{.name = "cb",
                           .type = CType::FunctionPointer(CType::S32(), {CType::S32()}),
                           .array_dimensions = {4}},
          },
  });
  EXPECT_EQ(CType::Record(bitfield_rec).ToString(),
            "struct { u32 opcode : 6; u32 : 0; u16 half[2]; s32 (*cb[4])(s32); } "
            "__attribute__((packed))");

  // Self-referential struct via tag name (no shared_ptr cycle) plus function-pointer field.
  auto cb_node = std::make_shared<CRecordType>(CRecordType{
      .tag = "CallbackNode",
      .is_union = false,
      .fields =
          {
              CRecordField{.name = "next",
                           .type = CType{.name = "struct CallbackNode", .pointer_depth = 1}},
              CRecordField{.name = "callback",
                           .type = CType::FunctionPointer(CType::S32(), {CType::S32()})},
          },
  });
  EXPECT_EQ(CType::Record(cb_node, 1).FormatDeclarator("node"), "struct CallbackNode* node");
  EXPECT_EQ(cb_node->fields[1].type.FormatDeclarator("callback"), "s32 (*callback)(s32)");
}

TEST(CAstTest, CTypeFunctionPointersAndArrayDeclarators) {
  CType bin_op = CType::FunctionPointer(CType::S32(), {CType::S32(), CType::S32()});
  EXPECT_EQ(bin_op.ToString(), "s32 (*)(s32, s32)");
  EXPECT_EQ(bin_op.FormatDeclarator("fn"), "s32 (*fn)(s32, s32)");

  CType zero_arg = CType::FunctionPointer(CType::Void(), {});
  EXPECT_EQ(zero_arg.ToString(), "void (*)(void)");

  CType kr_unproto =
      CType::FunctionPointer(CType::Void(), {}, /*is_variadic=*/false, /*is_prototyped=*/false);
  EXPECT_EQ(kr_unproto.ToString(), "void (*)()");

  CType variadic_fn = CType::Function(CType::S32(), {CType::S32()}, /*is_variadic=*/true);
  EXPECT_EQ(variadic_fn.ToString(), "s32 (s32, ...)");
  EXPECT_EQ(variadic_fn.FormatDeclarator("FormatSink"), "s32 FormatSink(s32, ...)");

  // Nested function pointer returning a function pointer.
  CType fn_returning_fp = CType::FunctionPointer(bin_op, {CType::S32()});
  EXPECT_EQ(fn_returning_fp.ToString(), "s32 (*(*)(s32))(s32, s32)");
  EXPECT_EQ(fn_returning_fp.FormatDeclarator("factory"), "s32 (*(*factory)(s32))(s32, s32)");
  CType direct_returning_fp = CType::Function(bin_op, {CType::S32()});
  EXPECT_EQ(direct_returning_fp.FormatDeclarator("ResolveOp"), "s32 (*ResolveOp(s32))(s32, s32)");

  CType const_fn_ptr = bin_op.MakeConst();
  EXPECT_EQ(const_fn_ptr.FormatDeclarator("cb"), "s32 (* const cb)(s32, s32)");

  CType fn_table = bin_op;
  fn_table.array_dimensions = {4};
  EXPECT_EQ(fn_table.ToString(), "s32 (*[4])(s32, s32)");
  EXPECT_EQ(fn_table.FormatDeclarator("table"), "s32 (*table[4])(s32, s32)");

  // VariableDeclarationStatement with legacy array_size_ on a function pointer formats validly.
  auto fn_arr_decl = CStatement::VariableDeclaration(
      CType::FunctionPointer(CType::S32(), {CType::S32()}), "cb", nullptr, /*array_size=*/4);
  EXPECT_EQ(fn_arr_decl->ToString(0), "s32 (*cb[4])(s32);\n");

  CType ptr_array = CType::S32().MakePointer();
  ptr_array.array_dimensions = {4};
  EXPECT_EQ(ptr_array.ToString(), "s32*[4]");
  auto decl = CStatement::VariableDeclaration(ptr_array, "ptrs", nullptr, /*array_size=*/4);
  EXPECT_EQ(decl->ToString(0), "s32* ptrs[4];\n");
}

TEST(CAstTest, IntegerLiteralLongLongFormattingAndCloning) {
  auto zero_ll = CExpression::Integer(0, /*is_hex=*/false, /*is_unsigned=*/false,
                                      /*is_long_long=*/true);
  EXPECT_EQ(zero_ll->ToString(), "0LL");
  EXPECT_TRUE(static_cast<const IntegerLiteralExpression&>(*zero_ll).IsLongLong());

  auto zero_ull = CExpression::Integer(0, /*is_hex=*/false, /*is_unsigned=*/true,
                                       /*is_long_long=*/true);
  EXPECT_EQ(zero_ull->ToString(), "0ULL");

  auto neg_ll = CExpression::Integer(-10000000000LL, /*is_hex=*/false, /*is_unsigned=*/false,
                                     /*is_long_long=*/true);
  EXPECT_EQ(neg_ll->ToString(), "-10000000000LL");

  auto min_ll = CExpression::Integer(std::numeric_limits<int64_t>::min(), /*is_hex=*/false,
                                     /*is_unsigned=*/false, /*is_long_long=*/true);
  EXPECT_EQ(min_ll->ToString(), "(-9223372036854775807LL - 1)");

  auto hex_ll = CExpression::Integer(0x100000005LL, /*is_hex=*/true, /*is_unsigned=*/false,
                                     /*is_long_long=*/true);
  EXPECT_EQ(hex_ll->ToString(), "0x100000005LL");

  auto hex_ull = CExpression::Integer(static_cast<int64_t>(0x00ff00ff55aa55aaULL), /*is_hex=*/true,
                                      /*is_unsigned=*/true, /*is_long_long=*/true);
  EXPECT_EQ(hex_ull->ToString(), "0xFF00FF55AA55AAULL");

  auto cloned = neg_ll->Clone();
  const auto& cloned_int = static_cast<const IntegerLiteralExpression&>(*cloned);
  EXPECT_EQ(cloned_int.Value(), -10000000000LL);
  EXPECT_TRUE(cloned_int.IsLongLong());
  EXPECT_FALSE(cloned_int.IsUnsigned());
  EXPECT_FALSE(cloned_int.IsHex());
  EXPECT_EQ(cloned->ToString(), "-10000000000LL");

  // Existing non-LL negative literal formatting remains unchanged for lifter compatibility.
  EXPECT_EQ(CExpression::Integer(-1)->ToString(), "0xFFFFFFFFFFFFFFFF");
}

TEST(CAstTest, FunctionDeclarationVariadicAndExternalDeclarations) {
  auto body = std::make_unique<CompoundStatement>();
  body->AddStatement(CStatement::Return(CExpression::Identifier("count")));
  FunctionDeclaration func(CType::S32(), "SumVarargs", {CParameter{CType::S32(), "count"}},
                           std::move(body), /*is_static=*/false, FunctionOptimizationMode::kAuto,
                           /*is_variadic=*/true);
  func.AddExternalDeclaration(
      "FormatPacketSink",
      CType::Function(CType::S32(), {CType::S32(), CType::S32()}, /*is_variadic=*/true));
  func.AddExternalDeclaration("g_ready_flag", CType::S32().MakeVolatile());

  EXPECT_TRUE(func.IsVariadic());
  EXPECT_EQ(func.Prototype(), "s32 SumVarargs(s32 count, ...);\n");
  EXPECT_THAT(func.ToString(), HasSubstr("s32 SumVarargs(s32 count, ...) {"));

  FunctionDeclaration cloned = func.Clone();
  EXPECT_TRUE(cloned.IsVariadic());
  ASSERT_EQ(cloned.ExternalDeclarations().size(), 2u);
  EXPECT_EQ(
      cloned.ExternalDeclarations().at("FormatPacketSink").FormatDeclarator("FormatPacketSink"),
      "s32 FormatPacketSink(s32, s32, ...)");
  EXPECT_EQ(cloned.ExternalDeclarations().at("g_ready_flag").ToString(), "volatile s32");

  // Function returning a function pointer formats valid C89 declarator.
  auto ret_fn_body = std::make_unique<CompoundStatement>();
  FunctionDeclaration resolver(CType::FunctionPointer(CType::S32(), {CType::S32(), CType::S32()}),
                               "ResolveKernelOp", {CParameter{CType::S32(), "op"}},
                               std::move(ret_fn_body));
  EXPECT_EQ(resolver.Prototype(), "s32 (*ResolveKernelOp(s32 op))(s32, s32);\n");
}

TEST(CAstTest, CollectReferencedSymbolsExcludesBuiltinsAndLocalFunctionPointers) {
  auto body = std::make_unique<CompoundStatement>();
  std::vector<std::unique_ptr<CExpression>> next_arg_args;
  next_arg_args.push_back(CExpression::Identifier("count"));
  body->AddStatement(CStatement::VariableDeclaration(
      CType::Named("char").MakePointer(), "ap",
      CExpression::Cast(CType::Named("char").MakePointer(),
                        CExpression::Call(CExpression::Identifier("__builtin_next_arg"),
                                          std::move(next_arg_args)))));

  std::vector<std::unique_ptr<CExpression>> alloca_args;
  alloca_args.push_back(CExpression::Integer(16));
  body->AddStatement(CStatement::VariableDeclaration(
      CType::Void().MakePointer(), "scratch",
      CExpression::Call(CExpression::Identifier("__builtin_alloca"), std::move(alloca_args))));

  // Local function-pointer parameter invocation should not be classified as an external function.
  std::vector<std::unique_ptr<CExpression>> cb_args;
  cb_args.push_back(CExpression::Identifier("count"));
  body->AddStatement(CStatement::VariableDeclaration(
      CType::S32(), "local_res",
      CExpression::Call(CExpression::Identifier("fn"), std::move(cb_args))));

  std::vector<std::unique_ptr<CExpression>> cb_args2;
  cb_args2.push_back(CExpression::Identifier("local_res"));
  body->AddStatement(CStatement::Expression(CExpression::Assignment(
      "=", CExpression::Identifier("local_res"),
      CExpression::Call(CExpression::Identifier("fn"), std::move(cb_args2)))));

  // Real external function call should still be collected.
  std::vector<std::unique_ptr<CExpression>> ext_args;
  ext_args.push_back(CExpression::Identifier("local_res"));
  body->AddStatement(CStatement::Expression(CExpression::Assignment(
      "=", CExpression::Identifier("local_res"),
      CExpression::Call(CExpression::Identifier("FormatPacketSink"), std::move(ext_args)))));

  FunctionDeclaration func(CType::S32(), "Dispatch",
                           {CParameter{CType::S32(), "count"},
                            CParameter{CType::FunctionPointer(CType::S32(), {CType::S32()}), "fn"}},
                           std::move(body), /*is_static=*/false, FunctionOptimizationMode::kAuto,
                           /*is_variadic=*/true);

  ReferencedSymbols refs = CollectReferencedSymbols(func);
  EXPECT_EQ(refs.external_functions, (std::set<std::string>{"FormatPacketSink"}));
  EXPECT_TRUE(refs.external_data.empty());
  EXPECT_EQ(refs.inferred_function_return_types.count("__builtin_next_arg"), 0u);
  EXPECT_EQ(refs.inferred_function_return_types.count("__builtin_alloca"), 0u);
  EXPECT_EQ(refs.inferred_function_return_types.count("fn"), 0u);
  ASSERT_EQ(refs.inferred_function_return_types.count("FormatPacketSink"), 1u);
  EXPECT_EQ(refs.inferred_function_return_types.at("FormatPacketSink").ToString(), "s32");
}

TEST(CAstTest, CallExpressionParenthesizesLowerPrecedenceCallees) {
  std::vector<std::unique_ptr<CExpression>> deref_args;
  deref_args.push_back(CExpression::Identifier("m1"));
  deref_args.push_back(CExpression::Identifier("d"));
  auto deref_call = CExpression::Call(
      CExpression::Unary("*", CExpression::MemberAccess(CExpression::Identifier("vt"), "mix",
                                                        /*is_arrow=*/true)),
      std::move(deref_args));
  EXPECT_EQ(deref_call->ToString(), "(*vt->mix)(m1, d)");

  std::vector<std::unique_ptr<CExpression>> cast_args;
  cast_args.push_back(CExpression::Identifier("k"));
  cast_args.push_back(CExpression::Integer(7));
  auto cast_call = CExpression::Call(
      CExpression::Cast(CType::FunctionPointer(CType::S32(), {CType::S32(), CType::S32()}),
                        CExpression::Identifier("raw")),
      std::move(cast_args));
  EXPECT_EQ(cast_call->ToString(), "((s32 (*)(s32, s32))raw)(k, 7)");

  std::vector<std::unique_ptr<CExpression>> assign_args;
  assign_args.push_back(CExpression::Identifier("x"));
  auto assign_call = CExpression::Call(CExpression::Assignment("=", CExpression::Identifier("fp"),
                                                               CExpression::Identifier("target")),
                                       std::move(assign_args));
  EXPECT_EQ(assign_call->ToString(), "(fp = target)(x)");
}

TEST(CAstTest, CollectReferencedSymbolsClassifiesExternFnPtrsAndCallbackValues) {
  CType cb_ptr_type = CType::FunctionPointer(CType::S32(), {CType::S32()});
  CType cb_fn_type = CType::Function(CType::S32(), {CType::S32()});

  auto body = std::make_unique<CompoundStatement>();
  // 1. External global function pointer declared via ExternalDeclarations().
  std::vector<std::unique_ptr<CExpression>> args1;
  args1.push_back(CExpression::Identifier("x"));
  body->AddStatement(CStatement::VariableDeclaration(
      CType::S32(), "r1",
      CExpression::Call(CExpression::Identifier("g_cb_decl"), std::move(args1))));

  // 2. External global function pointer tagged via IdentifierExpression::SymbolType().
  std::vector<std::unique_ptr<CExpression>> args2;
  args2.push_back(CExpression::Identifier("r1"));
  body->AddStatement(CStatement::Expression(CExpression::Assignment(
      "=", CExpression::Identifier("r1"),
      CExpression::Call(CExpression::Identifier("g_cb_sym", cb_ptr_type), std::move(args2)))));

  // 3. External direct function passed as a callback argument (non-call reference).
  std::vector<std::unique_ptr<CExpression>> reg_args;
  reg_args.push_back(CExpression::Identifier("MyCallback", cb_fn_type));
  body->AddStatement(CStatement::Expression(
      CExpression::Call(CExpression::Identifier("RegisterHook"), std::move(reg_args))));

  body->AddStatement(CStatement::Return(CExpression::Identifier("r1")));

  FunctionDeclaration func(CType::S32(), "DispatchGlobal", {{CType::S32(), "x"}}, std::move(body));
  func.AddExternalDeclaration("g_cb_decl", cb_ptr_type);
  EXPECT_TRUE(func.HasBody());

  ReferencedSymbols refs = CollectReferencedSymbols(func);
  EXPECT_EQ(refs.external_data, (std::set<std::string>{"g_cb_decl", "g_cb_sym"}));
  EXPECT_EQ(refs.external_functions, (std::set<std::string>{"MyCallback", "RegisterHook"}));
  EXPECT_EQ(refs.inferred_function_return_types.count("g_cb_decl"), 0u);
  EXPECT_EQ(refs.inferred_function_return_types.count("g_cb_sym"), 0u);
}

}  // namespace
}  // namespace rom_nom_nom
