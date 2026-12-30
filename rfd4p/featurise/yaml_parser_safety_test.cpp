/* Regression tests for YAML parser correctness fixes in rfd4p/featurise/yaml.h:
 *   1. parseSpec() '{'-prefix fallback routes through Reader (strips comments,
 *      handles top-level flow containers and block mappings starting with '{').
 *   2. Reader::block() list-item continuation rejects nested list items ('- b: 2')
 *      instead of swallowing them as mapping keys.
 *   3. scalarView() preserves large integer precision (> LLONG_MAX) via strtodView.
 *   4. scalarView() rejects unclosed escaped quotes and adjacent quoted tokens.
 *
 * Compile & run:
 *   c++ -std=c++17 -O1 -Wall -Wextra -Werror -ffp-contract=off \
 *     -D_LIBCPP_HARDENING_MODE=_LIBCPP_HARDENING_MODE_EXTENSIVE \
 *     -fsanitize=undefined -fno-sanitize-recover=all -Ifeaturise -Irfd4p/featurise \
 *     rfd4p/featurise/yaml_parser_safety_test.cpp -o /tmp/yaml_ps && /tmp/yaml_ps
 */
#include "yaml.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

using namespace rfd4p::yaml;

void require(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

template <class F>
void expectThrows(F&& fn, const char* msg) {
  try {
    fn();
  } catch (const std::exception&) {
    return;
  }
  require(false, msg);
}

}  // namespace

int main() {
  // 1. parseSpec '{'-prefix fallback with comments and block keys
  {
    const auto j1 = parseSpec("{\n  # a comment\n  a: 1\n}\n");
    require(j1.isObject() && j1.o.size() == 1 && j1.get("a") && j1.get("a")->n == 1.0,
            "multiline flow mapping with full-line comment");

    const auto j2 = parseSpec("{\n  a: 1, # inline comment\n  b: 2\n}\n");
    require(j2.isObject() && j2.o.size() == 2 && j2.get("a")->n == 1.0 && j2.get("b")->n == 2.0,
            "multiline flow mapping with inline comment");

    const auto j3 = parseSpec("{a: 1} # trailing comment\n");
    require(j3.isObject() && j3.o.size() == 1 && j3.get("a")->n == 1.0,
            "single-line flow mapping with trailing comment");

    const auto j4 = parseSpec("{a: 1}: 2\n");
    require(j4.isObject() && j4.o.size() == 1 && j4.get("{a: 1}") && j4.get("{a: 1}")->n == 2.0,
            "block mapping whose key starts with '{'");
  }
  std::printf("PASS parseSpec '{'-prefix comment & block-key fallback\n");

  // 2. Reader::block() list-item continuation must not swallow nested '- b: 2' as a key
  {
    expectThrows([] { (void)parseSpec("items:\n  - a: 1\n    - b: 2\n"); },
                 "nested list item under mapping list item must throw, not create key '- b'");
  }
  std::printf("PASS list-item continuation !isItem guard\n");

  // 3. Large integer scalars exceeding LLONG_MAX / LLONG_MIN must not clamp to LLONG_MAX
  {
    const auto bigPos = scalar("100000000000000000000");
    const auto bigNeg = scalar("-100000000000000000000");
    require(bigPos.isNumber() && bigPos.n == 1e20, "1e20 integer scalar must not clamp to LLONG_MAX");
    require(bigNeg.isNumber() && bigNeg.n == -1e20, "-1e20 integer scalar must not clamp to LLONG_MIN");
  }
  std::printf("PASS large integer scalar precision\n");

  // 4. Unclosed escaped quotes & adjacent quoted tokens in scalarView / parseSpec
  {
    expectThrows([] { (void)scalar("\"abc\\\""); }, "unclosed escaped quote must throw");
    expectThrows([] { (void)flow("\"abc\\\""); }, "flow unclosed escaped quote must throw");
    expectThrows([] { (void)parseSpec("k: \"a\" \"b\"\n"); }, "adjacent double-quoted scalars must throw");
    expectThrows([] { (void)parseSpec("k: 'a' 'b'\n"); }, "adjacent single-quoted scalars must throw");
    // Controls: valid escaped quotes & empty quotes continue to pass cleanly.
    require(scalar("\"\"").s == "", "empty double-quoted string");
    require(scalar("''").s == "", "empty single-quoted string");
    require(scalar("\"say \\\"hi\\\"\"").s == "say \"hi\"", "valid escaped double quotes");
    require(scalar("'it''s ok'").s == "it's ok", "valid escaped single quotes");
  }
  std::printf("PASS quoted scalar boundary checks\n");
  return 0;
}
