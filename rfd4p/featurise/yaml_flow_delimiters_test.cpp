// Offline regression test for YAML flow delimiter balance and splitTopLevel in rfd4p/featurise/yaml.h.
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

  // 3. Direct flowBalance checks.
  require(flowBalance("{a: [1, 2]}") == 0, "flowBalance balanced");
  require(flowBalance("{a: 1}, {b: 2}") == -1, "flowBalance premature close");
  require(flowBalance("[1], [2]") == -1, "flowBalance premature close list");
  require(flowBalance("[1}, {2]") == -1, "flowBalance mismatched brackets");
  require(flowBalance("{a: 1} trailing {b: 2}") == -1, "flowBalance trailing");
  require(flowBalance("{a: [1, 2") > 0, "flowBalance unclosed");

  // 4. Direct splitTopLevel checks for matching brackets and negative-depth failure.
  {
    const auto parts = splitTopLevel("a: [1, 2], b: {c: 3, d: (4, 5)}", ',');
    require(parts.size() == 2, "splitTopLevel valid nested");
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
