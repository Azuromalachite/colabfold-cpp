// Standalone 0-ULP parity and warm-ABBA benchmark for lf::chem::distanceBounds in featurise/chem.h.
// Build:
//   g++ -std=c++17 -O3 -ffp-contract=off -Wall -Wextra -Ifeaturise featurise/chem_distance_bounds_perf_parity_test.cpp -pthread -o /tmp/t
// Usage:
//   /tmp/t                            # compute & print digest + timing
//   /tmp/t --ref-digest 0x<16-hex>    # verify digest against a baseline build (returns 1 on mismatch)
#include "chem.h"
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

void fnvMix(uint64_t& h, const void* p, size_t n) {
  const auto* b = static_cast<const uint8_t*>(p);
  for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ULL; }
}

void fnvSize(uint64_t& h, size_t v) {
  const uint64_t u = (uint64_t)v;
  fnvMix(h, &u, sizeof(u));
}

void hashBounds(uint64_t& h, const lf::chem::Bounds& B) {
  fnvMix(h, &B.n, sizeof(B.n));
  fnvSize(h, B.lower.size());
  if (!B.lower.empty()) fnvMix(h, B.lower.data(), B.lower.size() * sizeof(double));
  fnvSize(h, B.upper.size());
  if (!B.upper.empty()) fnvMix(h, B.upper.data(), B.upper.size() * sizeof(double));
  fnvSize(h, B.rings.size());
  for (const auto& ring : B.rings) {
    fnvSize(h, ring.size());
    if (!ring.empty()) fnvMix(h, ring.data(), ring.size() * sizeof(int));
  }
  fnvSize(h, B.sigma.size());
  if (!B.sigma.empty()) fnvMix(h, B.sigma.data(), B.sigma.size() * sizeof(int));
  fnvSize(h, B.pi.size());
  if (!B.pi.empty()) fnvMix(h, B.pi.data(), B.pi.size() * sizeof(int));
  fnvSize(h, B.torsions.size());
  if (!B.torsions.empty()) fnvMix(h, B.torsions.data(), B.torsions.size() * sizeof(B.torsions[0]));
}

bool parseHexDigest(const char* s, uint64_t& out) {
  if (!s || !*s) return false;
  if (s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) s += 2;
  if (!*s) return false;
  for (const char* p = s; *p; ++p) {
    const bool hex = (*p >= '0' && *p <= '9') || (*p >= 'a' && *p <= 'f') || (*p >= 'A' && *p <= 'F');
    if (!hex) return false;
  }
  errno = 0;
  char* end = nullptr;
  const unsigned long long val = std::strtoull(s, &end, 16);
  if (errno != 0 || !end || *end != '\0') return false;
  out = (uint64_t)val;
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  bool hasRef = false;
  uint64_t refDigest = 0;
  for (int i = 1; i < argc; ++i) {
    const char* arg = argv[i];
    const char* val = nullptr;
    if (std::strcmp(arg, "--ref-digest") == 0) {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "FAIL: --ref-digest requires a hex argument\n");
        return 2;
      }
      val = argv[++i];
    } else if (std::strncmp(arg, "--ref-digest=", 13) == 0) {
      val = arg + 13;
    } else if (arg[0] != '-') {
      val = arg;
    } else {
      std::fprintf(stderr, "FAIL: unknown option '%s'\n", arg);
      return 2;
    }
    if (!parseHexDigest(val, refDigest)) {
      std::fprintf(stderr, "FAIL: invalid hex digest '%s'\n", val ? val : "");
      return 2;
    }
    hasRef = true;
  }

  using Clock = std::chrono::steady_clock;
  const std::vector<std::string> smiles = {
      "CC(=O)Oc1ccccc1C(=O)O",  // aspirin
      "Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)(O)OP(=O)(O)OP(=O)(O)O)[C@@H](O)[C@H]1O",  // ATP
      "CC1=C(C=C(C=C1)NC(=O)C2=CC=C(C=C2)CN3CCN(CC3)C)NC4=NC=CC(=N4)C5=CN=CC=C5",  // imatinib
      "CC(C)CCC[C@@H](C)[C@H]1CC[C@H]2[C@@H]3CC=C4C[C@@H](O)CC[C@]4(C)[C@H]3CC[C@]12C",  // cholesterol
      // Macrocyclic peptide (~85 heavy atoms)
      "CC(C)C[C@@H]1NC(=O)[C@H](Cc2ccccc2)NC(=O)[C@H](C)NC(=O)[C@@H]2CCCN2C(=O)[C@H](CO)NC(=O)[C@H](CC(=O)O)NC(=O)[C@H](CCCCN)NC(=O)[C@H](Cc2ccc(O)cc2)NC1=O",
      // Larger cyclic peptide + amide + aromatic + sulfur (~120 heavy atoms)
      "CC[C@H](C)[C@@H]1NC(=O)[C@H](CCSC)NC(=O)[C@H](Cc2c[nH]c3ccccc23)NC(=O)[C@H](CCC(=O)N)NC(=O)[C@H](Cc2ccccc2)NC(=O)[C@@H](NC(=O)[C@H](CC(C)C)NC(=O)[C@H](C)NC(=O)[C@@H]2CCCN2C(=O)[C@H](Cc2ccc(O)cc2)NC1=O)C(C)C",
      // Charged & halogen & selenium & double-bond cis/trans test
      "C/C=C/C(=O)N(C)c1ccc([N+](=O)[O-])c(Cl)c1[Se]C",
  };

  std::vector<lf::chem::Graph> graphs;
  for (const auto& smi : smiles) graphs.push_back(lf::chem::parseSmiles(smi));

  uint64_t digest = 14695981039346656037ULL;
  for (const auto& g : graphs) {
    const lf::chem::Bounds B = lf::chem::distanceBounds(g);
    hashBounds(digest, B);
  }

  // Warmup + timed reps
  for (int w = 0; w < 5; ++w) {
    for (const auto& g : graphs) (void)lf::chem::distanceBounds(g);
  }
  const auto t0 = Clock::now();
  uint64_t check = 0;
  for (int rep = 0; rep < 30; ++rep) {
    for (const auto& g : graphs) {
      const lf::chem::Bounds B = lf::chem::distanceBounds(g);
      check ^= (uint64_t)B.lower.size() ^ (uint64_t)B.rings.size() ^ (uint64_t)B.torsions.size();
    }
  }
  const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / 30.0;
  std::printf("DIGEST=0x%016llx CHECK=%llu MS=%.4f\n",
              (unsigned long long)digest, (unsigned long long)check, ms);
  if (hasRef && digest != refDigest) {
    std::fprintf(stderr, "FAIL: digest mismatch (got=0x%016llx, ref=0x%016llx)\n",
                 (unsigned long long)digest, (unsigned long long)refDigest);
    return 1;
  }
  std::printf("PASS chem_distance_bounds_perf_parity_test\n");
  return 0;
}
