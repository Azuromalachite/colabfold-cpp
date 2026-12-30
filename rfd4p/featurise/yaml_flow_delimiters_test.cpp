// Offline regression test for YAML flow delimiter balance and splitTopLevel in rfd4p/featurise/yaml.h.
// g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined rfd4p/featurise/yaml_flow_delimiters_test.cpp -o /tmp/opencode/yaml_flow_delimiters_test && /tmp/opencode/yaml_flow_delimiters_test
#include "yaml.h"
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

using namespace rfd4p::yaml;

static void require(bool cond, const char* what) {
  if (!cond) throw std::runtime_error(std::string("check failed: ") + what);
}

template <class Fn>
static void expectThrows(Fn&& fn, const char* label) {
  try {
    fn();
  } catch (const std::runtime_error&) {
    return;
  }
  throw std::runtime_error(std::string(label) + ": expected std::runtime_error");
}

int main() {
  // 1. Valid nested flow YAML (including quoted delimiters and escaped single quotes) parses cleanly.
  {
    const auto j = parseSpec(R"({a: [1, {b: [2, 3], c: "x}y]z", d: 'it''s } [ ok'}], e: {}})");
    require(j.isObject(), "root object");
    const auto* a = j.get("a");
    require(a && a->isArray() && a->a.size() == 2, "a array size");
    require(a->a[0].isNumber() && a->a[0].n == 1.0, "a[0]");
    const auto& obj = a->a[1];
    require(obj.get("b") && obj.get("b")->isArray() && obj.get("b")->a.size() == 2, "b array");
    require(obj.get("c") && obj.get("c")->s == "x}y]z", "double-quoted brackets");
    require(obj.get("d") && obj.get("d")->s == "it's } [ ok", "escaped single-quoted brackets");
    require(j.get("e") && j.get("e")->isObject() && j.get("e")->o.empty(), "empty nested object");
  }
  {
    const auto j = parseSpec(
        "items: [{a: 1}, {b: [2, 3]}]\n"
        "multiline: {\n"
        "  k1: [10, 20],\n"
        "  k2: {nested: true}\n"
        "}\n"
        "note: don't break plain apostrophes\n");
    require(j.get("items") && j.get("items")->isArray() && j.get("items")->a.size() == 2, "list of two flow objects");
    require(j.get("items")->a[0].get("a")->n == 1.0, "items[0].a");
    require(j.get("items")->a[1].get("b")->a.size() == 2, "items[1].b");
    require(j.get("multiline") && j.get("multiline")->get("k2")->get("nested")->b == true, "multiline flow");
    require(j.get("note") && j.get("note")->s == "don't break plain apostrophes", "plain apostrophe");
  }
  {
    // Multi-line nested flow closing multiple delimiters on one line must stop cleanly before the next key.
    const auto j = parseSpec(
        "nested: {a: [\n"
        "  1,\n"
        "  2\n"
        "]}\n"
        "after: 42\n");
    require(j.get("nested") && j.get("nested")->get("a") && j.get("nested")->get("a")->a.size() == 2,
            "multiline nested close");
    require(j.get("after") && j.get("after")->isNumber() && j.get("after")->n == 42.0, "key after multiline close");
  }
  expectThrows([] {
    (void)parseSpec("nested: {a: [\n  1,\n  2\n}]\nafter: 42\n");
  }, "multiline mismatched close }]");

  // 2. Malformed flow containers must throw cleanly (both top-level and as mapping values).
  expectThrows([] { (void)parseSpec("{a: 1}, {b: 2}"); }, "top-level {a: 1}, {b: 2}");
  expectThrows([] { (void)parseSpec("x: {a: 1}, {b: 2}\n"); }, "mapping {a: 1}, {b: 2}");
  expectThrows([] { (void)flow("{a: 1}, {b: 2}"); }, "flow {a: 1}, {b: 2}");

  expectThrows([] { (void)parseSpec("[1], [2]"); }, "top-level [1], [2]");
  expectThrows([] { (void)parseSpec("x: [1], [2]\n"); }, "mapping [1], [2]");
  expectThrows([] { (void)flow("[1], [2]"); }, "flow [1], [2]");

  expectThrows([] { (void)parseSpec("[1}, {2]"); }, "top-level [1}, {2]");
  expectThrows([] { (void)parseSpec("x: [1}, {2]\n"); }, "mapping [1}, {2]");
  expectThrows([] { (void)flow("[1}, {2]"); }, "flow [1}, {2]");
  expectThrows([] { (void)parseSpec("x: {a: [1, 2}\n"); }, "nested mismatch {a: [1, 2}");

  expectThrows([] { (void)parseSpec("{a: 1} trailing {b: 2}"); }, "top-level {a: 1} trailing {b: 2}");
  expectThrows([] { (void)parseSpec("x: {a: 1} trailing {b: 2}\n"); }, "mapping {a: 1} trailing {b: 2}");
  expectThrows([] { (void)flow("{a: 1} trailing {b: 2}"); }, "flow {a: 1} trailing {b: 2}");
  expectThrows([] { (void)flow("[{a: 1} {b: 2}]"); }, "nested premature close [{a: 1} {b: 2}]");

  // 3. Direct flowBalance checks (including leading/trailing whitespace).
  require(flowBalance("{a: [1, 2]}") == 0, "flowBalance balanced");
  require(flowBalance("{a: 1} ") == 0, "flowBalance trailing space");
  require(flowBalance("[1, 2]\n") == 0, "flowBalance trailing newline");
  require(flowBalance("{a: 1}, {b: 2}") == -1, "flowBalance premature close");
  require(flowBalance(" {a: 1}, {b: 2}") == -1, "flowBalance leading space premature close");
  require(flowBalance("[1], [2]") == -1, "flowBalance premature close list");
  require(flowBalance(" [1], [2]") == -1, "flowBalance leading space premature close list");
  require(flowBalance("[1}, {2]") == -1, "flowBalance mismatched brackets");
  require(flowBalance("{a: 1} trailing {b: 2}") == -1, "flowBalance trailing");
  require(flowBalance("{a: [1, 2") > 0, "flowBalance unclosed");

  // 4. Plain scalars with unmatched parentheses or mid-token apostrophes/primes inside flow.
  {
    const auto j1 = parseSpec("a: [1) first]\n");
    require(j1.get("a")->a.size() == 1 && j1.get("a")->a[0].s == "1) first", "plain ) in flow list");
    const auto j2 = parseSpec("a: [a(b]\n");
    require(j2.get("a")->a.size() == 1 && j2.get("a")->a[0].s == "a(b", "plain ( in flow list");
    const auto j3 = parseSpec("{a: 1)}\n");
    require(j3.get("a")->s == "1)", "plain ) in flow map");
    const auto j4 = parseSpec("a: [{x: (}, {y: 1)}]\n");
    require(j4.get("a")->a.size() == 2 && j4.get("a")->a[0].get("x")->s == "(" && j4.get("a")->a[1].get("y")->s == "1)",
            "plain parens in nested flow maps");
    const auto j5 = parseSpec("atoms: [C3', O2', O5']\n");
    require(j5.get("atoms")->a.size() == 3 && j5.get("atoms")->a[0].s == "C3'" && j5.get("atoms")->a[1].s == "O2'" &&
            j5.get("atoms")->a[2].s == "O5'", "nucleic acid prime atom names in flow");
    const auto j6 = parseSpec("a: [\n  don't,\n  ok\n]\n");
    require(j6.get("a")->a.size() == 2 && j6.get("a")->a[0].s == "don't" && j6.get("a")->a[1].s == "ok",
            "plain apostrophe in multiline flow");
    const auto j7 = parseSpec("a: [\n  \"hello\n  # keep\n  world\"\n]\n");
    require(j7.get("a")->a.size() == 1 && j7.get("a")->a[0].s == "hello # keep world",
            "hash inside multiline quoted flow string preserved");
    const auto j8 = parseSpec(
        "note: the '90s # trailing comment\n"
        "id: chain:'A\n"
        "a(b: 1\n"
        "list:\n"
        "  - 'quoted'\n"
        "  - \"double # keep\"\n"
        "  - the '90s # strip\n"
        "flow_paren: [a(b, c]\n"
        "flow_wrap: [\n"
        "  the\n"
        "  '90s\n"
        "]\n"
        "flow_quoted: [\n"
        "  the,\n"
        "  '90s'\n"
        "]\n");
    require(j8.get("note") && j8.get("note")->s == "the '90s", "plain scalar '90s with comment");
    require(j8.get("id") && j8.get("id")->s == "chain:'A", "plain scalar colon-apostrophe");
    require(j8.get("a(b") && j8.get("a(b")->isNumber() && j8.get("a(b")->n == 1.0, "unmatched ( in mapping key");
    require(j8.get("list") && j8.get("list")->a.size() == 3 &&
            j8.get("list")->a[0].s == "quoted" &&
            j8.get("list")->a[1].s == "double # keep" &&
            j8.get("list")->a[2].s == "the '90s", "block list quoted and plain '90s");
    require(j8.get("flow_paren") && j8.get("flow_paren")->a.size() == 2 &&
            j8.get("flow_paren")->a[0].s == "a(b" && j8.get("flow_paren")->a[1].s == "c",
            "unmatched ( in flow list does not swallow comma");
    require(j8.get("flow_wrap") && j8.get("flow_wrap")->a.size() == 1 &&
            j8.get("flow_wrap")->a[0].s == "the '90s",
            "multiline plain scalar continuation starting with '90s");
    require(j8.get("flow_quoted") && j8.get("flow_quoted")->a.size() == 2 &&
            j8.get("flow_quoted")->a[0].s == "the" && j8.get("flow_quoted")->a[1].s == "90s",
            "multiline flow quoted scalar after comma");
    const auto j9 = parseSpec(
        "note: 1980s, '90s, 2000s\n"
        "note_c: 1980s, '90s # trailing comment\n"
        "desc: alpha, \"unclosed quote in plain scalar\n"
        "items:\n"
        "  - foo, 'bar # comment\n"
        "foo, '90s: 1\n"
        "flow_c: [1, 'x # y'] # z\n");
    require(j9.get("note") && j9.get("note")->s == "1980s, '90s, 2000s",
            "block plain scalar comma before apostrophe");
    require(j9.get("note_c") && j9.get("note_c")->s == "1980s, '90s",
            "block plain scalar comma before apostrophe with trailing comment");
    require(j9.get("desc") && j9.get("desc")->s == "alpha, \"unclosed quote in plain scalar",
            "block plain scalar comma before double quote");
    require(j9.get("items") && j9.get("items")->a.size() == 1 && j9.get("items")->a[0].s == "foo, 'bar",
            "block list item comma before apostrophe with trailing comment");
    require(j9.get("foo, '90s") && j9.get("foo, '90s")->isNumber() && j9.get("foo, '90s")->n == 1.0,
            "block mapping key comma before apostrophe");
    require(j9.get("flow_c") && j9.get("flow_c")->a.size() == 2 &&
            j9.get("flow_c")->a[0].n == 1.0 && j9.get("flow_c")->a[1].s == "x # y",
            "single-line flow value with hash inside quoted element and trailing comment");
    require(topLevelColon("foo, '90s: 1") == 9, "topLevelColon block key comma before apostrophe");
    require(flowBalance("{\"a\":\"b}c\"}") == 0, "compact JSON colon after quoted key");
    const auto compactParts = splitTopLevel("{\"a\":\"b,c\"}, {\"d\":\"e\"}", ',');
    require(compactParts.size() == 2, "splitTopLevel compact JSON colon after quoted key");
    const auto compactFlow = flow("{\"a\":\"b}c\",\"d\":[1,2]}");
    require(compactFlow.isObject() && compactFlow.get("a") && compactFlow.get("a")->s == "b}c" &&
            compactFlow.get("d") && compactFlow.get("d")->a.size() == 2,
            "flow compact JSON mapping");
    const auto compactDoc = parseSpec("cfg: {\"a\":\"b,c\",\"n\":3}\n");
    require(compactDoc.get("cfg") && compactDoc.get("cfg")->get("a")->s == "b,c" &&
            compactDoc.get("cfg")->get("n")->n == 3.0,
            "parseSpec compact JSON flow mapping value");
    expectThrows([] { (void)flow("[\"hello\\\"]"); }, "flow escaped quote before closing bracket");
    expectThrows([] { (void)flow("[''']"); }, "flow escaped single quote before closing bracket");
    expectThrows([] { (void)flow("[ [1, 2] trailing ]"); }, "flow trailing tokens after nested container");
  }
  expectThrows([] { (void)parseSpec("a: [\n  1\n] \"unclosed\n"); }, "trailing unclosed quote after rooted multiline flow");
  expectThrows([] { (void)parseSpec("a: [1, \"unclosed]\n"); }, "Reader unclosed quote inside flow");
  expectThrows([] { (void)parseSpec("a: [\n  1,\n  \"unclosed\n]\n"); }, "Reader unclosed quote inside multiline flow");
  expectThrows([] { (void)parseSpec("a: \"foo [1, 2\nb: 3\n"); }, "Reader unclosed quote hiding flow opener");

  // 5. Direct splitTopLevel, topLevelColon, and >64 DelimStack overflow checks.
  {
    const auto parts = splitTopLevel("a: [1, 2], b: {c: 3, d: (4, 5)}", ',');
    require(parts.size() == 2, "splitTopLevel valid nested");
    const auto parenParts = splitTopLevel("a(b, c", ',');
    require(parenParts.size() == 2 && parenParts[0] == "a(b" && trimmed(parenParts[1]) == "c",
            "splitTopLevel unmatched paren does not suppress comma");
    const auto ap = splitTopLevel("don't, the '90s, chain:'A", ',');
    require(ap.size() == 3 && ap[0] == "don't" && trimmed(ap[1]) == "the '90s" && trimmed(ap[2]) == "chain:'A",
            "splitTopLevel mid-token and plain-scalar apostrophes");
    require(topLevelColon("a(b: 1") == 3, "topLevelColon unmatched ( in key");
    require(topLevelColon("[1, 2]: 3") == 6, "topLevelColon flow key");
    require(topLevelColon("{a: [1, 2]}: 3") == 11, "topLevelColon nested flow key");
    // Exercise DelimStack heap overflow (>64 nested mixed delimiters) and null-data stripCommentView.
    require(rfd4p::yaml::detail::stripCommentView(std::string_view{}).empty(),
            "stripCommentView default-constructed empty view");
    constexpr int kDeep = 80;
    std::string deepBalanced;
    for (int i = 0; i < kDeep; ++i) deepBalanced.push_back((i & 1) ? '{' : '[');
    deepBalanced.append("1");
    for (int i = kDeep - 1; i >= 0; --i) deepBalanced.push_back((i & 1) ? '}' : ']');
    require(flowBalance(deepBalanced) == 0, "flowBalance >64 nested mixed balanced");
    std::string deepMismatch = deepBalanced;
    deepMismatch.back() = '}';
    require(flowBalance(deepMismatch) == -1, "flowBalance >64 nested mixed mismatched");
    const auto deepSplit = splitTopLevel(deepBalanced + ", 2", ',');
    require(deepSplit.size() == 2 && deepSplit[0] == deepBalanced && trimmed(deepSplit[1]) == "2",
            "splitTopLevel >64 nested mixed balanced");
    expectThrows([&] { (void)splitTopLevel(deepMismatch + ", 2", ','); }, "splitTopLevel >64 nested mixed mismatched");
    require(topLevelColon(deepBalanced + ": ok") == (long)deepBalanced.size(), "topLevelColon >64 nested mixed");
  }
  expectThrows([] { (void)splitTopLevel("1], [2", ','); }, "splitTopLevel negative depth");
  expectThrows([] { (void)splitTopLevel("a: [1}, b: {2]", ','); }, "splitTopLevel mismatched brackets");
  expectThrows([] { (void)splitTopLevel("a: [1, 2", ','); }, "splitTopLevel unclosed bracket");
  expectThrows([] { (void)splitTopLevel("a: \"unterminated", ','); }, "splitTopLevel unclosed quote");

  expectThrows([] { (void)parseSpec("x: [\n  {a: 1]\n}\n"); }, "cross-line mixed delimiters");
  const auto continued = parseSpec("x: [\n  {a: 1},\n  2]\ny: ok\n");
  require(continued.get("x") && continued.get("x")->a.size() == 2 &&
          continued.get("y") && continued.get("y")->s == "ok", "continue after multiline flow");

  std::printf("yaml_flow_delimiters_test: ok\n");
  return 0;
}
