// Standalone parity, exhaustive edge-case, and paired ABBA benchmark test for
// featurise/inchi_elements.h (constexpr O(1) elTableIndexForSym & atomicNumberForSym,
// wired into inchi_norm.h::elNumberInInternalRefTable).
// Compatible with both unmodified HEAD and optimized headers.
//
// Compile & run:
//   g++ -std=c++17 -O2 -ffp-contract=off -Wall -Wextra -Werror -Ifeaturise featurise/inchi_elements_perf_parity_test.cpp -o /tmp/t && /tmp/t
//   clang++ -std=c++17 -O1 -g -ffp-contract=off -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Werror -Ifeaturise featurise/inchi_elements_perf_parity_test.cpp -o /tmp/t_asan && /tmp/t_asan
#include "inchi_order.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;

static void check(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

static void fnvMix(uint64_t& h, const void* p, size_t n) {
  const auto* b = static_cast<const uint8_t*>(p);
  for (size_t i = 0; i < n; ++i) {
    h ^= b[i];
    h *= 1099511628211ULL;
  }
}

static void mixInt(uint64_t& h, int v) { fnvMix(h, &v, sizeof(v)); }

static int refElIdx(const std::string& elname) {
  for (int i = 0; i < lf::chem::inchi::kElTableLen; ++i) {
    if (lf::chem::inchi::kElTable[i].sym == elname) return i;
  }
  return -1;
}

static int refZOf(const std::string& sym) {
  if (sym == lf::chem::inchi::kElTable[0].sym) return 1;
  for (int i = 3; i < lf::chem::inchi::kElTableLen; ++i) {
    if (sym == lf::chem::inchi::kElTable[i].sym) return i - 1;
  }
  return 0;
}

static double medianMs(std::vector<double>& v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

int main(int argc, char** argv) {
  using namespace lf::chem::inchi;
  bool verify = true;
  bool bench = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--bench") == 0) { bench = true; verify = true; }
    else if (std::strcmp(argv[i], "--bench-only") == 0) { bench = true; verify = false; }
  }

  // Build realistic + exhaustive element lookup corpus (Cl, Br, Na, Mg, Si, Ca, Fe, Zn, Se, Pt, Au, Hg, Og, Zy..Zx, invalid)
  std::vector<std::string> syms;
  syms.reserve(1024);
  for (int i = 0; i < kElTableLen; ++i) syms.emplace_back(kElTable[i].sym);
  // Add all 26 single-letter uppercase and 676 two-letter [A-Z][a-z] strings
  for (char c0 = 'A'; c0 <= 'Z'; ++c0) {
    syms.emplace_back(1, c0);
    for (char c1 = 'a'; c1 <= 'z'; ++c1) {
      std::string s;
      s.push_back(c0);
      s.push_back(c1);
      syms.push_back(std::move(s));
    }
  }
  for (const char* edge : {"", " ", "c", "h", "cl", "CL", "C ", "Clx", "1", "C1", "Z0", "\x80", "\xff\xfe"}) {
    syms.emplace_back(edge);
  }

  // Realistic 2-char heavy-atom corpus for benchmarking inchi_norm::elNumberInInternalRefTable
  const std::vector<std::string> benchSyms = {
    "Cl", "Br", "Na", "Mg", "Si", "Ca", "Fe", "Zn", "Se", "Li",
    "Cu", "Mn", "Co", "Ni", "Mo", "Pd", "Pt", "Au", "Hg", "Sn",
    "As", "Sb", "Te", "Bi", "Pb", "Cs", "Ba", "Sr", "Rb", "Cr",
    "Al", "Ga", "Ge", "In", "Ag", "Cd", "Ti", "Zr", "Hf", "Ta",
    "Re", "Os", "Ir", "Ru", "Rh", "Ce", "Nd", "Gd", "Og", "Zz",
    "XX", "Cl", "Br", "Na", "Si", "Fe", "Se", "Mg", "Zn", "Ca",
  };

  if (verify) {
    uint64_t hIdx = 14695981039346656037ULL;
    uint64_t hZ = 14695981039346656037ULL;
    for (const auto& s : syms) {
      const int gotIdx = norm_detail::N::elNumberInInternalRefTable(s);
      const int wantIdx = refElIdx(s);
      // norm_detail::N::ERR_ELEM is 9999 (or >= kElTableLen) for absent entries
      if (wantIdx >= 0) {
        check(gotIdx == wantIdx, "elNumberInInternalRefTable valid mismatch");
      } else {
        check(gotIdx < 0 || gotIdx >= kElTableLen, "elNumberInInternalRefTable invalid mismatch");
      }
      const int gotZ = norm_detail::N::getPeriodicTableNumber(s);
      const int wantZ = (s == "D" || s == "T") ? 1 : refZOf(s);
      if (wantIdx >= 0) {
        check(gotZ == wantZ, "getPeriodicTableNumber valid mismatch");
      } else {
        check(gotZ < 0 || gotZ >= kElTableLen, "getPeriodicTableNumber invalid mismatch");
      }
      mixInt(hIdx, gotIdx);
      mixInt(hZ, gotZ);
    }
    // Check elTableIndexForZ across 0..124
    for (int z = 0; z <= 124; ++z) {
      const int idx = elTableIndexForZ(z);
      check(idx == (z > 1 ? z + 1 : 0), "elTableIndexForZ mismatch");
      mixInt(hIdx, idx);
    }
    std::printf("DIGESTS idx=%016llx z=%016llx\n",
                (unsigned long long)hIdx, (unsigned long long)hZ);
  }

  if (bench) {
    const int kSamples = 9;
    volatile int sink = 0;
    auto runBench = [&](const char* name, int iters, auto&& fn) {
      fn();
      std::vector<double> times;
      times.reserve(kSamples);
      for (int s = 0; s < kSamples; ++s) {
        const auto t0 = Clock::now();
        for (int it = 0; it < iters; ++it) fn();
        times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
      }
      const double med = medianMs(times);
      std::printf("BENCH %-30s median_ms=%.4f  min_ms=%.4f\n", name, med, times.front());
    };

    runBench("elNumberInInternalRefTable", 20000, [&] {
      int acc = 0;
      for (const auto& s : benchSyms) acc += norm_detail::N::elNumberInInternalRefTable(s);
      sink += acc;
    });
    runBench("getPeriodicTableNumber", 20000, [&] {
      int acc = 0;
      for (const auto& s : benchSyms) acc += norm_detail::N::getPeriodicTableNumber(s);
      sink += acc;
    });
    (void)sink;
  }

  return 0;
}
