// Parity and benchmark test for search.h::queryBlock and blob.h::halfToFloat / blobFloats.
// c++ -std=c++17 -O2 -ffp-contract=off -Ifeaturise featurise/search_blob_perf_parity_test.cpp -o /tmp/search_blob_test
// Run without arguments for parity/edge-case regressions; pass --bench for before/after timings.
#include "blob.h"
#include "search.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using std::string;

void check(bool ok, const char* label) {
  if (!ok) throw std::runtime_error(label);
}

template <class F>
void refused(F f, const char* msg) {
  try { f(); } catch (const std::runtime_error&) { return; }
  throw std::runtime_error(msg);
}

void testQueryBlocks() {
  using lf::search::queryBlock;
  const string text = string(">1010\nAA") + string(2, '\0') + " \r>1\r01\tq\r\nAC\rD \n" + '\0' + ">102";
  check(queryBlock(text, 101) == ">101\tq\nACD", "query prefix, trim or CR removal");
  check(queryBlock(text, 102) == ">102", "final query without newline");
  check(queryBlock(string(">1\r\nA\r\n"), 1) == ">1\nA", "CRLF header match");
  check(queryBlock(string(">1\r"), 1) == ">1", "trailing CR header match");
  refused([&] { queryBlock(string(">1\r2\nA"), 1); }, "CR inside query id matched prefix");
  refused([&] { queryBlock(text, 10); }, "partial identifier matched");
}

uint32_t expectedHalfBits(unsigned h) {
  const unsigned e = (h >> 10) & 31, m = h & 1023, sign = (h & 32768u) << 16;
  if (e == 31) return sign | 0x7f800000u | (m << 13);
  const float v = std::ldexp(float(e ? 1024 + m : m), e ? int(e) - 25 : -24);
  uint32_t b;
  std::memcpy(&b, &v, 4);
  return sign | b;
}

template <class F, class Verify>
void measure(const string& label, int reps, F run, Verify verify) {
  using Clock = std::chrono::steady_clock;
  double us = 0;
  for (int i = 0; i <= reps; ++i) {
    const auto t0 = Clock::now();
    const auto got = run();
    const auto t1 = Clock::now();
    verify(got);
    if (i) us += std::chrono::duration<double, std::micro>(t1 - t0).count();
  }
  if (reps) std::printf("%s %.4f us\n", label.c_str(), us / reps);
}

void testFloats(int side, int reps, bool exhaustive) {
  const int n = side * side;
  const lf::BlobRecord r{"layer", "w", "float16", {side, side}, size_t(n) * 2};
  string p(r.bytes, '\0');
  std::vector<uint32_t> expected(n);
  uint32_t state = 17;
  for (int i = 0; i < n; ++i) {
    state = state * 1664525u + 1013904223u;
    const uint16_t finite = uint16_t(((state >> 16) & 0x8000) | (state % 0x3c00));
    const uint16_t h = exhaustive ? uint16_t(i) : (i % 29 == 0 ? 0 : finite);
    std::memcpy(p.data() + 2 * i, &h, 2);
    expected[i] = expectedHalfBits(h);
  }
  measure("half-" + std::to_string(side), reps, [&] { return lf::blobFloats(r, p, "weights"); },
          [&](const auto& got) {
            check(got.size() == expected.size() && std::memcmp(got.data(), expected.data(), size_t(n) * 4) == 0,
                  "float16 bit mismatch");
          });
}

void testQueryWorkload(bool crlf, int reps) {
  const string suffix = crlf ? "-crlf" : "-lf";
  std::vector<string> expected;
  string combined, single;
  for (int k = 0; k < 4; ++k) {
    string text = ">" + std::to_string(101 + k) + "\n";
    for (int row = 0; row < 1024; ++row) {
      if (row) text += ">hit_" + std::to_string(row) + "\n";
      for (int j = 0; j < 384; ++j)
        text += "ACDEFGHIKLMNPQRSTVWY-"[(k + row + j + j * row % 13) % (row ? 21 : 20)];
      text += '\n';
    }
    expected.push_back(text.substr(0, text.size() - 1));
    if (k) combined += '\0';
    for (char c : text) {
      if (crlf && c == '\n') combined += '\r';
      combined += c;
    }
    if (!k) single = combined;
  }
  measure("query-one" + suffix, reps, [&] { return lf::search::queryBlock(single, 101); },
          [&](const auto& x) { check(x == expected.front(), "single query bytes"); });
  measure("query-four" + suffix, reps, [&] {
    std::vector<string> result;
    for (int k = 0; k < 4; ++k) result.push_back(lf::search::queryBlock(combined, 101 + k));
    return result;
  }, [&](const auto& x) { check(x == expected, "four-query bytes"); });
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && string(argv[1]) == "--bench") {
    testQueryWorkload(false, 12);
    testQueryWorkload(true, 12);
    testFloats(128, 512, false);
    testFloats(512, 32, false);
    return 0;
  }
  if (argc != 1) return 2;
  testQueryBlocks();
  testFloats(256, 0, true);
  testQueryWorkload(false, 0);
  testQueryWorkload(true, 0);
  std::cout << "search_blob_perf_parity_test: ok\n";
  return 0;
}
