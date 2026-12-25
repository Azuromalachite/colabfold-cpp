// Standalone regression test for unbounded string-array reserve() OOM in featurise/input_files.h::estimateDumpSize().
// Build and run from repository root:
//   g++ -O2 -std=c++20 -fsanitize=address,undefined -Ifeaturise featurise/json_dump_reserve_oom_test.cpp -o json_dump_reserve_oom_test && ./json_dump_reserve_oom_test
#include <input_files.h>
#include <cassert>
#include <cstdio>
#include <string>

int main() {
  // Valid ~1.4 MB JSON array: one 1 MB string followed by 100,000 1-byte strings.
  // Extrapolating j.a[0].s.size() across all n elements requests ~100 GB in out.reserve(), throwing std::bad_alloc.
  lf::Json arr = lf::input::array();
  arr.a.reserve(100001);
  arr.a.push_back(lf::input::value(std::string(1000000, 'x')));
  for (int i = 0; i < 100000; ++i) arr.a.push_back(lf::input::value("A"));

  const size_t est = lf::input::estimateDumpSize(arr);
  assert(est < 5000000ULL);

  const std::string dumped = lf::input::dump(arr);
  assert(dumped.size() > 1400000 && dumped.size() < 2000000);
  const lf::Json reparsed = lf::parseJson(dumped);
  assert(reparsed.isArray() && reparsed.a.size() == 100001);
  assert(reparsed.a[0].isString() && reparsed.a[0].s.size() == 1000000);
  assert(reparsed.a[100000].isString() && reparsed.a[100000].s == "A");

  // Also test heterogeneous array starting with a large string followed by numbers/objects.
  lf::Json mixed = lf::input::array();
  mixed.a.push_back(lf::input::value(std::string(500000, 'y')));
  for (int i = 0; i < 50000; ++i) mixed.a.push_back(lf::input::number((double)i));
  assert(lf::input::estimateDumpSize(mixed) < 5000000ULL);
  const std::string mixedDump = lf::input::dump(mixed);
  const lf::Json mixedParsed = lf::parseJson(mixedDump);
  assert(mixedParsed.isArray() && mixedParsed.a.size() == 50001);
  assert(mixedParsed.a[50000].isNumber() && mixedParsed.a[50000].n == 49999.0);

  std::printf("json_dump_reserve_oom_test: ok\n");
  return 0;
}
