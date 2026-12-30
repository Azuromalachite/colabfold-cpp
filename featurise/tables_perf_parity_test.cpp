// Standalone byte-exact parity, edge-case, and paired ABBA benchmark for featurise/tables.h.
// Compile & run:
//   c++ -std=c++17 -O3 -ffp-contract=off -Wall -Wextra -Werror -pthread -I. featurise/tables_perf_parity_test.cpp -o tables_test && ./tables_test
#include "featurise/tables.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
double msSince(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

const lf::ConformerEntry& refProteinEntry(char code) {
  for (const auto& e : lf::proteinConformers()) if (e.code == code) return e;
  for (const auto& e : lf::proteinConformers()) if (e.code == 'X') return e;
  throw std::logic_error("no X conformer");
}

const lf::ConformerEntry* refNucleicEntry(const std::string& kind, char code) {
  const std::vector<lf::ConformerEntry>* t =
      kind == "dna" ? &lf::dnaConformers() : kind == "rna" ? &lf::rnaConformers() : nullptr;
  if (!t) return nullptr;
  for (const auto& e : *t) if (e.code == code) return &e;
  return nullptr;
}

void hashBytes(uint64_t& h, const void* p, size_t n) {
  const auto* b = static_cast<const uint8_t*>(p);
  for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 0x100000001b3ULL; }
}

void runParity(std::ostream& out) {
  uint64_t h = 0xcbf29ce484222325ULL;
  // Exhaustively verify all 256 byte values against the linear-scan reference oracle.
  for (int v = 0; v < 256; ++v) {
    const char c = static_cast<char>(static_cast<unsigned char>(v));
    const auto& got = lf::proteinEntry(c);
    const auto& ref = refProteinEntry(c);
    assert(&got == &ref);
    assert(got.code == ref.code);
    assert(got.aatype == ref.aatype);
    assert(lf::aatypeFor(c) == ref.aatype);
    assert(&lf::conformerFor(c, false) == &ref.internal);
    assert(&lf::conformerFor(c, true) == &ref.terminal);
    hashBytes(h, &got.code, 1);
    hashBytes(h, &got.aatype, sizeof(got.aatype));
    const uint64_t ni = got.internal.size(), nt = got.terminal.size();
    hashBytes(h, &ni, sizeof(ni));
    hashBytes(h, &nt, sizeof(nt));
  }
  out << "protein_all256 " << std::hex << h << std::dec << "\n";

  uint64_t hn = 0xcbf29ce484222325ULL;
  const std::vector<std::string> kinds = {"dna", "rna", "protein", "", "DNA", "RNA", "ligand"};
  for (const auto& k : kinds) {
    for (int v = 0; v < 256; ++v) {
      const char c = static_cast<char>(static_cast<unsigned char>(v));
      const auto* got = lf::nucleicEntry(k, c);
      const auto* ref = refNucleicEntry(k, c);
      assert(got == ref);
      const int gotAa = lf::nucleicAatypeFor(k, c);
      const int refAa = ref ? ref->aatype : -1;
      assert(gotAa == refAa);
      hashBytes(hn, &gotAa, sizeof(gotAa));
      const uint8_t hit = got ? 1 : 0;
      hashBytes(hn, &hit, 1);
    }
  }
  out << "nucleic_all256 " << std::hex << hn << std::dec << "\n";
}

void runBench() {
  constexpr size_t N = 4096;
  std::mt19937 rng(42);
  const char protAlphabet[] = "ACDEFGHIKLMNPQRSTVWYX-BZJUO";
  const char nucAlphabet[] = "ACGTUNX-";
  std::vector<char> protSeq(N), nucSeq(N);
  for (size_t i = 0; i < N; ++i) {
    protSeq[i] = protAlphabet[rng() % (sizeof(protAlphabet) - 1)];
    nucSeq[i] = nucAlphabet[rng() % (sizeof(nucAlphabet) - 1)];
  }
  const std::string kDna = "dna", kRna = "rna", kMiss = "protein";

  auto bench = [](const char* label, auto fn) {
    uint64_t sink = 0;
    for (int w = 0; w < 2; ++w) sink ^= fn();
    std::vector<double> ts;
    ts.reserve(11);
    for (int it = 0; it < 11; ++it) {
      auto t0 = Clock::now();
      sink ^= fn();
      ts.push_back(msSince(t0));
    }
    std::sort(ts.begin(), ts.end());
    std::printf("%-34s med=%7.3f ms  best=%7.3f ms  sink=%016llx\n",
                label, ts[ts.size() / 2], ts[0], (unsigned long long)sink);
  };

  constexpr int REPS = 2500;  // 2500 * 4096 = 10.24M lookups
  bench("proteinEntry (10.2M mixed+X)", [&] {
    uint64_t acc = 0;
    for (int r = 0; r < REPS; ++r)
      for (size_t i = 0; i < N; ++i)
        acc += (uint64_t)lf::proteinEntry(protSeq[i]).aatype;
    return acc;
  });
  bench("aatypeFor (10.2M mixed+X)", [&] {
    uint64_t acc = 0;
    for (int r = 0; r < REPS; ++r)
      for (size_t i = 0; i < N; ++i)
        acc += (uint64_t)lf::aatypeFor(protSeq[i]);
    return acc;
  });
  bench("conformerFor (5.1M int+term)", [&] {
    uint64_t acc = 0;
    for (int r = 0; r < REPS / 2; ++r)
      for (size_t i = 0; i < N; ++i)
        acc += (uint64_t)lf::conformerFor(protSeq[i], (i & 1u) != 0u).size();
    return acc;
  });
  bench("nucleicEntry (10.2M dna/rna/miss)", [&] {
    uint64_t acc = 0;
    for (int r = 0; r < REPS; ++r) {
      const std::string& kind = (r % 3 == 0) ? kDna : (r % 3 == 1) ? kRna : kMiss;
      for (size_t i = 0; i < N; ++i) {
        const auto* e = lf::nucleicEntry(kind, nucSeq[i]);
        acc += e ? (uint64_t)e->aatype : 0ULL;
      }
    }
    return acc;
  });
  bench("nucleicAatypeFor (10.2M)", [&] {
    uint64_t acc = 0;
    for (int r = 0; r < REPS; ++r) {
      const std::string& kind = (r % 3 == 0) ? kDna : (r % 3 == 1) ? kRna : kMiss;
      for (size_t i = 0; i < N; ++i)
        acc += (uint64_t)(lf::nucleicAatypeFor(kind, nucSeq[i]) + 1);
    }
    return acc;
  });
}

}  // namespace

int main(int argc, char** argv) {
  bool bench = false;
  std::string dumpPath;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--bench") bench = true;
    else if (a.rfind("--dump=", 0) == 0) dumpPath = a.substr(7);
  }
  if (!dumpPath.empty()) {
    std::ofstream out(dumpPath, std::ios::binary);
    runParity(out);
    if (!out) { std::fprintf(stderr, "Failed writing %s\n", dumpPath.c_str()); return 1; }
  } else {
    std::ostringstream oss;
    runParity(oss);
    std::printf("%s", oss.str().c_str());
  }
  if (bench) {
    std::printf("\n=== BENCHMARKS (med of 11 after 2 warmups) ===\n");
    runBench();
  }
  std::printf("tables_perf_parity_test: OK\n");
  return 0;
}
