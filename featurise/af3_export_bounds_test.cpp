// g++ -std=c++17 -O1 -g -fsanitize=address,undefined,float-cast-overflow -fno-sanitize-recover=all -Ifeaturise featurise/af3_export_bounds_test.cpp -o /tmp/af3_export_bounds_test && /tmp/af3_export_bounds_test
#include "af3_export.h"
#include <cassert>
#include <cstdio>
#include <stdexcept>
#include <string>

static void expectThrows(void (*fn)(), const char* what) {
  bool threw = false;
  try {
    fn();
  } catch (const std::exception&) {
    threw = true;
  }
  if (!threw) {
    std::fprintf(stderr, "expected throw for %s\n", what);
    assert(false);
  }
}

int main() {
  // 1. modelResidueNumbering with 1e20 previously cast (int)value.n BEFORE checking range -> float-cast-overflow UB.
  expectThrows([]() {
    auto j = lf::parseJson(
        R"({"sequences":[{"protein":{"id":"A","sequence":"AC"}}],"modelResidueNumbering":{"A":[1,1e20]}})");
    (void)lf::residueNumbers(j, "modelResidueNumbering");
  }, "modelResidueNumbering 1e20");

  // 2. Unknown chain ID in modelResidueNumbering must throw instead of silently being ignored.
  expectThrows([]() {
    auto j = lf::parseJson(
        R"({"sequences":[{"protein":{"id":"A","sequence":"AC"}}],"modelResidueNumbering":{"Z":[1,2]}})");
    (void)lf::residueNumbers(j, "modelResidueNumbering");
  }, "modelResidueNumbering unknown chain");

  // 3. templateQueryChain(INT32_MAX) must be rejected (p.queryChain + 1 would overflow int32).
  expectThrows([]() { (void)lf::templateQueryChain("2147483647"); }, "templateQueryChain INT32_MAX");

  // 4. Non-finite --seed or out-of-range --max-msa / --atomize must throw cleanly.
  expectThrows([]() {
    lf::Args a({"--sequence=ACDE", "--seed=nan"});
    (void)lf::exportAf3(a);
  }, "exportAf3 --seed=nan");
  expectThrows([]() {
    lf::Args a({"--sequence=ACDE", "--max-msa=1e20"});
    (void)lf::exportAf3(a);
  }, "exportAf3 --max-msa=1e20");
  expectThrows([]() {
    lf::Args a({"--sequence=ACDE", "--model=rf3", "--atomize=1e20@0"});
    (void)lf::exportAf3(a);
  }, "exportAf3 --atomize=1e20@0");

  // 5. --template-slots is a whole number: atoi read "abc" and "0x8" as 0 (four slots kept) and "8x" as 8.
  for (const char* bad : {"abc", "8x", "-3", "0", "1.5", "nan", "2147483648", "1e20"}) {
    bool threw = false;
    try { (void)lf::templateSlots(lf::Args({std::string("--template-slots=") + bad})); }
    catch (const std::exception&) { threw = true; }
    if (!threw) { std::fprintf(stderr, "expected throw for --template-slots=%s\n", bad); assert(false); }
  }
  expectThrows([]() {
    lf::Args a({"--sequence=ACDE", "--template-slots=abc"});
    (void)lf::exportAf3(a);
  }, "exportAf3 --template-slots=abc");
  assert(lf::templateSlots(lf::Args(std::vector<std::string>{})) == 4);
  assert(lf::templateSlots(lf::Args({"--template-slots=2"})) == 4);     // (never fewer than a fold reads)
  assert(lf::templateSlots(lf::Args({"--template-slots=20"})) == 20);
  assert(lf::templateSlots(lf::Args({"--template-slots=0x8"})) == 8);   // (as --max-msa=0x8)

  std::printf("af3_export_bounds_test: ok\n");
  return 0;
}
