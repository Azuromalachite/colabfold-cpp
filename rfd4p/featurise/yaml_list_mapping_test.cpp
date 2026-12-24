// Offline regression for rfd4p::yaml escaped quotes in stripComment, empty first key in list-of-mappings, and PyYAML nested lists.
// c++ -std=c++17 -O2 rfd4p/featurise/yaml_list_mapping_test.cpp -o /tmp/yaml_list_mapping_test && /tmp/yaml_list_mapping_test
#include "yaml.h"
#include <cassert>
#include <iostream>
#include <string>

int main() {
  // 1. Escaped quote before '#' inside double-quoted scalar must not be stripped as a comment.
  {
    const auto j = rfd4p::yaml::parseSpec("msg: \"say \\\" # keep\" # drop\n");
    assert(j.get("msg") && j.get("msg")->s == "say \" # keep");
  }

  // 2. Empty first key in a list-item mapping must stay null and not swallow sibling keys.
  {
    const auto j = rfd4p::yaml::parseSpec(
        "items:\n"
        "  - a:\n"
        "    b: 2\n");
    const auto* items = j.get("items");
    assert(items && items->isArray() && items->a.size() == 1);
    const auto& it = items->a[0];
    assert(it.get("a") && it.get("a")->isNull());
    assert(it.get("b") && it.get("b")->n == 2);
  }

  // 3. Nested mapping under first key still nests properly, while sibling key remains sibling.
  {
    const auto j = rfd4p::yaml::parseSpec(
        "items:\n"
        "  - a:\n"
        "      x: 1\n"
        "    b: 2\n");
    const auto& it = j.get("items")->a[0];
    assert(it.get("a") && it.get("a")->get("x") && it.get("a")->get("x")->n == 1);
    assert(it.get("b") && it.get("b")->n == 2);
  }

  // 4. PyYAML-style list at its key's own indent inside a list-item mapping.
  {
    const auto j = rfd4p::yaml::parseSpec(
        "items:\n"
        "  - name: foo\n"
        "    tags:\n"
        "    - x\n"
        "    - y\n");
    const auto& it = j.get("items")->a[0];
    assert(it.get("name") && it.get("name")->s == "foo");
    const auto* tags = it.get("tags");
    assert(tags && tags->isArray() && tags->a.size() == 2);
    assert(tags->a[0].s == "x" && tags->a[1].s == "y");
  }

  std::cout << "rfd4p::yaml list-mapping and escaped-quote tests passed\n";
  return 0;
}
