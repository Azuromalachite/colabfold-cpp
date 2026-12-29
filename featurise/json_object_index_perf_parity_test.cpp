// Standalone parity & edge-case test for JsonReader::object() open-addressed key index.
// Compile & run:
//   g++ -std=c++17 -O1 -g -Wall -Wextra -ffp-contract=off -fsanitize=address,undefined -fno-omit-frame-pointer
//       -I. -Ifeaturise featurise/json_object_index_perf_parity_test.cpp -o /tmp/json_obj_idx_test && /tmp/json_obj_idx_test
#include "json.h"
#include <cassert>
#include <iostream>
#include <stdexcept>
#include <string>

static std::string makeObj(int n, int dupFrom = -1, int dupVal = -1) {
  std::string s = "{";
  for (int i = 0; i < n; ++i) {
    if (i) s += ",";
    s += "\"k" + std::to_string(i) + "\":" + std::to_string(i);
  }
  if (dupFrom >= 0) {
    if (n) s += ",";
    s += "\"k" + std::to_string(dupFrom) + "\":" + std::to_string(dupVal);
  }
  s += "}";
  return s;
}

static void expectDupError(const std::string& raw, const std::string& expectedKey) {
  try {
    (void)lf::JsonReader(raw, true).parse();
  } catch (const std::runtime_error& e) {
    const std::string msg = e.what();
    // std::runtime_error::what() is a C-string, so embedded NUL truncates after the prefix.
    const std::string needle = std::string("Duplicate JSON key: ") + expectedKey.c_str();
    assert(msg.find(needle) != std::string::npos);
    return;
  }
  assert(false && "expected duplicate key error");
}

int main() {
  // Cross linear/index threshold (32) and multiple rehash boundaries.
  for (int n : {0, 1, 31, 32, 33, 64, 127, 128, 1000}) {
    const std::string raw = makeObj(n);
    const lf::Json jStrict = lf::JsonReader(raw, true).parse();
    const lf::Json jLoose = lf::JsonReader(raw, false).parse();
    assert(jStrict.isObject() && jStrict.o.size() == (size_t)n);
    assert(jLoose.isObject() && jLoose.o.size() == (size_t)n);
    for (int i = 0; i < n; ++i) {
      assert(jStrict.o[i].first == "k" + std::to_string(i));
      assert(jStrict.o[i].second.n == (double)i);
      assert(jLoose.o[i].first == jStrict.o[i].first);
      assert(jLoose.o[i].second.n == jStrict.o[i].second.n);
    }
  }
  // Duplicate keys across threshold: non-strict keeps FIRST position and LAST value; strict throws.
  for (int n : {31, 32, 33, 128}) {
    for (int dupIdx : {0, 15, n - 1}) {
      const std::string raw = makeObj(n, dupIdx, 999999);
      const lf::Json j = lf::JsonReader(raw, false).parse();
      assert(j.o.size() == (size_t)n);
      assert(j.o[dupIdx].first == "k" + std::to_string(dupIdx));
      assert(j.o[dupIdx].second.n == 999999.0);
      expectDupError(raw, "k" + std::to_string(dupIdx));
    }
  }
  // Duplicate key appearing right at the 32nd entry (index 32 before triggering rehash).
  {
    const std::string raw = makeObj(32, 0, -42);
    const lf::Json j = lf::JsonReader(raw, false).parse();
    assert(j.o.size() == 32 && j.o[0].first == "k0" && j.o[0].second.n == -42.0);
    expectDupError(raw, "k0");
  }
  // Embedded NUL keys in objects crossing the index threshold.
  {
    std::string raw = "{";
    for (int i = 0; i < 40; ++i) {
      if (i) raw += ",";
      raw += "\"\\u0000k" + std::to_string(i) + "\":" + std::to_string(i);
    }
    raw += ",\"\\u0000\":7,\"\\u0000\":9}";
    const lf::Json j = lf::JsonReader(raw, false).parse();
    assert(j.o.size() == 41);
    assert(j.o[40].first.size() == 1 && j.o[40].first[0] == '\0');
    assert(j.o[40].second.n == 9.0);
    expectDupError(raw, std::string(1, '\0'));
  }
  std::cout << "json_object_index_perf_parity_test: ok\n";
  return 0;
}
