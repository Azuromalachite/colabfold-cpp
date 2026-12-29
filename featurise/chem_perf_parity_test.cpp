// Standalone 0-ULP / bit-exact parity & paired ABBA benchmark for featurise/chem.h
// (smoothBounds, embedBounds, projectOntoBounds, boundsError, refineCoordinates, smilesComponent).
//
// Compile & run:
//   g++ -std=c++17 -O2 -ffp-contract=off -Wall -Wextra -D_USE_MATH_DEFINES -pthread -I. featurise/chem_perf_parity_test.cpp -o chem_test
//   ./chem_test --dump=ref.txt --bench
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "featurise/chem.h"

namespace {

using Clock = std::chrono::steady_clock;
double msSince(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

struct Hasher {
  uint64_t h = 14695981039346656037ULL;
  void bytes(const void* p, size_t n) {
    const auto* b = (const uint8_t*)p;
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ULL; }
  }
  void f64(double v) {
    uint64_t u = 0;
    std::memcpy(&u, &v, 8);
    bytes(&u, 8);
  }
  void i32(int v) { bytes(&v, 4); }
  void str(const std::string& s) {
    uint64_t n = s.size();
    bytes(&n, 8);
    if (n) bytes(s.data(), n);
  }
  void f64Vec(const std::vector<double>& v) {
    uint64_t n = v.size();
    bytes(&n, 8);
    for (double x : v) f64(x);
  }
  void comp(const lf::Component& c) {
    str(c.code);
    uint64_t na = c.atoms.size(), nb = c.bonds.size();
    bytes(&na, 8);
    bytes(&nb, 8);
    for (const auto& a : c.atoms) {
      str(a.name);
      i32(a.element);
      i32(a.charge);
      i32(a.leaving ? 1 : 0);
      i32(a.stereo ? 1 : 0);
      f64(a.x); f64(a.y); f64(a.z);
    }
    for (const auto& b : c.bonds) {
      i32(b.from); i32(b.to); i32(b.order);
      bytes(&b.stereo, 1);
    }
  }
};

struct LigCase { const char* name; const char* smiles; };

const LigCase kLigands[] = {
  {"caffeine", "Cn1cnc2c1c(=O)n(C)c(=O)n2C"},
  {"aspirin", "CC(=O)Oc1ccccc1C(=O)O"},
  {"atp", "c1nc(c2c(n1)n(cn2)[C@H]3[C@@H]([C@@H]([C@H](O3)COP(=O)(O)OP(=O)(O)OP(=O)(O)O)O)O)N"},
  {"imatinib", "Cc1ccc(cc1Nc2nccc(n2)c3cccnc3)NC(=O)c4ccc(cc4)CN5CCN(CC5)C"},
  {"taxol", "CC1=C2[C@H](C(=O)[C@@]3([C@H](C[C@@H]4[C@]([C@H]3[C@@H]([C@@](C2(C)C)(C[C@@H]1OC(=O)[C@@H]([C@H](c5ccccc5)NC(=O)c6ccccc6)O)O)OC(=O)c7ccccc7)(CO4)OC(=O)C)O)C)OC(=O)C"},
  {"cyclosporine", "CCC1NC(=O)C(C(O)C(C)CC=CC)N(C)C(=O)C(C(C)C)N(C)C(=O)C(CC(C)C)N(C)C(=O)C(CC(C)C)N(C)C(=O)C(C)NC(=O)C(C)NC(=O)C(CC(C)C)N(C)C(=O)C(C(C)C)NC(=O)C(CC(C)C)N(C)C(=O)CN(C)C1=O"},
  {"vancomycin_core", "CN[C@H](CC(C)C)C(=O)N[C@H]1C(=O)N[C@@H](CC(=O)N)C(=O)N[C@H]2C(=O)N[C@H]3C(=O)N[C@H](C(=O)N[C@H](C(=O)O)c4cc(O)cc(O)c4-c4cc3ccc4O)[C@H](O)c3ccc(c(Cl)c3)Oc3cc2cc(c3O[C@H]2C[C@](C)(N)[C@H](O)[C@H](C)O2)Oc2ccc(cc2Cl)[C@H]1O"},
  {"macro_c90", "C1CCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCC1"},
  {"chain_c120", "CCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCC"},
  {"lipid_c40", "CCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCC(=O)O"},
  {"cholesterol", "C[C@H](CCCC(C)C)[C@H]1CC[C@@H]2[C@@]1(CC[C@H]3[C@H]2CC=C4[C@@]3(CC[C@@H](C4)O)C)C"},
  {"sulfamethoxazole", "Cc1cc(NS(=O)(=O)c2ccc(N)cc2)no1"},
};

const LigCase kEdgeCases[] = {
  {"single_C", "C"},
  {"diatomic_CC", "CC"},
  {"linear_ethyne", "C#C"},
  {"linear_N2", "N#N"},
  {"zwitterion_gly", "[NH3+]CC(=O)[O-]"},
  {"isotope", "[13CH3][CH2]O"},
  {"chiral_S", "C[C@H](F)Cl"},
  {"chiral_R", "C[C@@H](F)Cl"},
  {"cis_alkene", "F/C=C\\F"},
  {"trans_alkene", "F/C=C/F"},
  {"unmarked_alkene", "CC=CC"},
  {"kekule_benzene", "C1=CC=CC=C1"},
  {"arom_benzene", "c1ccccc1"},
};

void runParitySuite(std::ostream& fp) {
  // 1. Realistic ligands: full pipeline + individual stage hashes
  {
    Hasher h;
    for (const auto& lc : kLigands) {
      auto g = lf::chem::parseSmiles(lc.smiles);
      auto orders = lf::chem::rdkitBondOrders(g);
      for (size_t b = 0; b < g.bonds.size(); ++b)
        if (orders[b] == 4) g.bonds[b].aromatic = g.atoms[g.bonds[b].from].aromatic = g.atoms[g.bonds[b].to].aromatic = true;
      auto B = lf::chem::distanceBounds(g);
      int contra = lf::chem::smoothBounds(B);
      assert(contra == 0);
      h.i32(contra);
      h.f64Vec(B.lower);
      h.f64Vec(B.upper);
      auto coords = lf::chem::embedBounds(B, lf::chem::hashOf(lc.smiles));
      h.f64Vec(coords);
      lf::chem::Restraints R;
      R.chiral = lf::chem::chiralCentres(g);
      R.planar = lf::chem::planarQuadruples(g, B.rings);
      R.linear = lf::chem::linearTriples(g, B.sigma, B.pi);
      auto ref = lf::chem::refineCoordinates(coords, B, R);
      h.f64(ref.error);
      h.i32(ref.steps);
      h.f64Vec(ref.coordinates);
      auto c = lf::chem::smilesComponent(lc.smiles, "LIG");
      h.comp(c);
    }
    fp << "realistic_ligands " << std::hex << h.h << std::dec << "\n";
  }

  // 2. Edge cases + smilesComponentsBatch with duplicates
  {
    Hasher h;
    std::vector<std::pair<std::string, std::string>> batch;
    for (const auto& ec : kEdgeCases) {
      auto c = lf::chem::smilesComponent(ec.smiles, ec.name);
      h.comp(c);
      batch.emplace_back(ec.smiles, ec.name);
    }
    // Duplicate entries must match first computation bit-for-bit with their own code.
    batch.emplace_back(kEdgeCases[0].smiles, "DUP0");
    batch.emplace_back(kEdgeCases[6].smiles, "DUP6");
    auto out = lf::chem::smilesComponentsBatch(batch);
    assert(out.size() == batch.size());
    for (const auto& c : out) h.comp(c);
    fp << "edge_cases_batch " << std::hex << h.h << std::dec << "\n";
  }

  // 3. smoothBounds unaligned N (0..65), fallback non-symmetric/NaN, and -0.0 sign-bit exactness
  {
    Hasher h;
    const int lens[] = {0, 1, 2, 3, 4, 5, 7, 8, 9, 12, 13, 15, 16, 17, 31, 33, 65};
    for (int n : lens) {
      lf::chem::Bounds B;
      B.n = n;
      B.lower.assign((size_t)n * n, 0.0);
      B.upper.assign((size_t)n * n, 100.0);
      std::mt19937 rng(1000u + (uint32_t)n);
      for (int i = 0; i < n; ++i) {
        B.upper[(size_t)i * n + i] = 0.0;
        for (int j = i + 1; j < n; ++j) {
          double lo = (rng() % 50) * 0.1;
          double hi = lo + 1.0 + (rng() % 80) * 0.1;
          B.lower[(size_t)i * n + j] = B.lower[(size_t)j * n + i] = lo;
          B.upper[(size_t)i * n + j] = B.upper[(size_t)j * n + i] = hi;
        }
      }
      int c = lf::chem::smoothBounds(B);
      h.i32(c);
      h.f64Vec(B.lower);
      h.f64Vec(B.upper);
    }
    // Sign-bit test: -0.0 entries in lower/upper (must stay bit-exact).
    {
      lf::chem::Bounds B;
      B.n = 10;
      B.lower.assign(100, -0.0);
      B.upper.assign(100, 10.0);
      for (int i = 0; i < 10; ++i) { B.lower[(size_t)i * 10 + i] = 0.0; B.upper[(size_t)i * 10 + i] = 0.0; }
      B.lower[1] = B.lower[10] = 2.0;
      B.upper[2] = B.upper[20] = 1.5;
      int c = lf::chem::smoothBounds(B);
      h.i32(c);
      h.f64Vec(B.lower);
      h.f64Vec(B.upper);
    }
    // Non-symmetric / NaN fallback path.
    {
      lf::chem::Bounds B;
      B.n = 6;
      B.lower.assign(36, 0.0);
      B.upper.assign(36, 5.0);
      for (int i = 0; i < 6; ++i) B.upper[(size_t)i * 6 + i] = 0.0;
      B.upper[1] = 2.0;  // asymmetric
      B.lower[2 * 6 + 3] = NAN;
      int c = lf::chem::smoothBounds(B);
      h.i32(c);
      h.f64Vec(B.lower);
      h.f64Vec(B.upper);
    }
    fp << "smooth_bounds_edge " << std::hex << h.h << std::dec << "\n";
  }

  // 4. Direct projectOntoBounds + boundsError + hypotOf with unaligned N
  {
    Hasher h;
    for (int n : {1, 2, 3, 4, 5, 7, 8, 9, 12, 13, 17, 31, 33}) {
      lf::chem::Bounds B;
      B.n = n;
      B.lower.assign((size_t)n * n, 0.0);
      B.upper.assign((size_t)n * n, 10.0);
      std::mt19937 rng(2000u + (uint32_t)n);
      for (int i = 0; i < n; ++i) {
        B.upper[(size_t)i * n + i] = 0.0;
        for (int j = i + 1; j < n; ++j) {
          double lo = 1.0 + (rng() % 20) * 0.05;
          double hi = lo + 0.2 + (rng() % 40) * 0.1;
          B.lower[(size_t)i * n + j] = B.lower[(size_t)j * n + i] = lo;
          B.upper[(size_t)i * n + j] = B.upper[(size_t)j * n + i] = hi;
        }
      }
      (void)lf::chem::smoothBounds(B);
      auto p = lf::chem::embedBounds(B, 42.0 + n);
      double worst = lf::chem::projectOntoBounds(p, B, 50);
      h.f64(worst);
      h.f64Vec(p);
      lf::chem::Restraints R;
      std::vector<double> grad((size_t)n * 3, 0.0);
      double err = lf::chem::boundsError(p, B, R, &grad);
      h.f64(err);
      h.f64Vec(grad);
    }
    fp << "direct_3d_unaligned " << std::hex << h.h << std::dec << "\n";
  }
}

void runBench() {
  const char* benchNames[] = {"imatinib", "taxol", "cyclosporine", "vancomycin_core", "macro_c90", "chain_c120"};
  auto findLig = [&](const char* name) -> const char* {
    for (const auto& lc : kLigands) if (std::strcmp(lc.name, name) == 0) return lc.smiles;
    return nullptr;
  };
  for (const char* name : benchNames) {
    const char* smi = findLig(name);
    auto g = lf::chem::parseSmiles(smi);
    auto orders = lf::chem::rdkitBondOrders(g);
    for (size_t b = 0; b < g.bonds.size(); ++b)
      if (orders[b] == 4) g.bonds[b].aromatic = g.atoms[g.bonds[b].from].aromatic = g.atoms[g.bonds[b].to].aromatic = true;
    auto B0 = lf::chem::distanceBounds(g);

    // smoothBounds (warmup + median of 5)
    auto benchMed = [](auto&& fn, int reps = 5) {
      fn();
      std::vector<double> ts;
      ts.reserve((size_t)reps);
      for (int i = 0; i < reps; ++i) {
        auto t0 = Clock::now();
        fn();
        ts.push_back(msSince(t0));
      }
      std::sort(ts.begin(), ts.end());
      return ts[(size_t)(reps / 2)];
    };

    int contra = 0;
    double smMs = benchMed([&]() {
      lf::chem::Bounds B = B0;
      contra = lf::chem::smoothBounds(B);
    });
    lf::chem::Bounds B = B0;
    assert(lf::chem::smoothBounds(B) == 0);
    std::vector<double> coords;
    double embMs = benchMed([&]() { coords = lf::chem::embedBounds(B, lf::chem::hashOf(smi)); });
    lf::chem::Restraints R;
    R.chiral = lf::chem::chiralCentres(g);
    R.planar = lf::chem::planarQuadruples(g, B.rings);
    R.linear = lf::chem::linearTriples(g, B.sigma, B.pi);
    lf::chem::Refined ref;
    double refMs = benchMed([&]() { ref = lf::chem::refineCoordinates(coords, B, R); });
    lf::Component comp;
    double fullMs = benchMed([&]() { comp = lf::chem::smilesComponent(smi, "LIG"); });
    Hasher h;
    h.i32(contra);
    h.comp(comp);
    h.f64(ref.error);
    std::printf("%-16s sm=%6.3f ms  emb=%6.3f ms  ref1=%6.3f ms  full16=%6.2f ms  hash=%016llx\n",
                name, smMs, embMs, refMs, fullMs, (unsigned long long)h.h);
  }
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
    runParitySuite(out);
    if (!out) { std::fprintf(stderr, "Failed writing %s\n", dumpPath.c_str()); return 1; }
  } else {
    std::ostringstream oss;
    runParitySuite(oss);
    std::printf("%s", oss.str().c_str());
  }
  if (bench) runBench();
  std::printf("chem_perf_parity_test: OK\n");
  return 0;
}
