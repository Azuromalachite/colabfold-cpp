// Standalone parity, deduplication, error-precedence, and boundary regression test for
// featurise/chem.h 3D conformer kernels (dot3x4Avx2, 4-wide planar restraints, 64B-aligned
// Strip8 embedding, Verlet active lists, and smilesComponentsBatch deduplication + counts[128]).
//
// Compile & run:
//   g++ -std=c++17 -O2 -ffp-contract=off -Wall -Wextra -pthread -D_USE_MATH_DEFINES featurise/chem_batch_perf_parity_test.cpp -o /tmp/chem_batch_test && /tmp/chem_batch_test
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "chem.h"

static void check(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

static bool componentsBitEqual(const lf::Component& a, const lf::Component& b) {
  if (a.code != b.code || a.smiles != b.smiles || a.smilesText != b.smilesText) return false;
  if (a.atoms.size() != b.atoms.size() || a.bonds.size() != b.bonds.size()) return false;
  for (size_t i = 0; i < a.atoms.size(); ++i) {
    const auto& x = a.atoms[i];
    const auto& y = b.atoms[i];
    if (x.name != y.name || x.element != y.element || x.charge != y.charge ||
        x.leaving != y.leaving || x.stereo != y.stereo) return false;
    uint64_t ax, ay, az, bx, by, bz;
    std::memcpy(&ax, &x.x, 8); std::memcpy(&ay, &x.y, 8); std::memcpy(&az, &x.z, 8);
    std::memcpy(&bx, &y.x, 8); std::memcpy(&by, &y.y, 8); std::memcpy(&bz, &y.z, 8);
    if (ax != bx || ay != by || az != bz) return false;
  }
  for (size_t i = 0; i < a.bonds.size(); ++i) {
    if (a.bonds[i].from != b.bonds[i].from || a.bonds[i].to != b.bonds[i].to ||
        a.bonds[i].order != b.bonds[i].order) return false;
  }
  return true;
}

int main() {
  // 1. Empty batch
  {
    auto out = lf::chem::smilesComponentsBatch({});
    check(out.empty(), "empty batch must return empty vector");
  }

  // 2. Duplicate-SMILES deduplication with distinct codes & interleaved unique molecules
  {
    const char* sImatinib = "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1";
    const char* sAtp = "Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)(O)OP(=O)(O)OP(=O)(O)O)[C@@H](O)[C@H]1O";
    const char* sChol = "CC(C)CCC[C@@H](C)[C@H]1CC[C@@H]2[C@@]1(CC[C@H]3[C@H]2CC=C4[C@@]3(CC[C@@H](C4)O)C)C";
    const char* sAspirin = "CC(=O)Oc1ccccc1C(=O)O";
    const char* sFe = "[Fe+3]";
    const std::vector<std::pair<std::string, std::string>> items = {
      {sImatinib, "IM0"}, {sAtp, "AT0"}, {sImatinib, "IM1"}, {sFe, "FE0"},
      {sChol, "CH0"}, {sAtp, "AT1"}, {sAspirin, "AS0"}, {sImatinib, "IM2"},
      {sFe, "FE1"}, {sChol, "CH1"}, {sAtp, "AT2"}, {sImatinib, "IM3"},
    };
    auto batch = lf::chem::smilesComponentsBatch(items);
    check(batch.size() == items.size(), "batch output size mismatch");
    for (size_t k = 0; k < items.size(); ++k) {
      auto single = lf::chem::smilesComponent(items[k].first, items[k].second);
      check(componentsBitEqual(batch[k], single), "dedup batch component must be bit-exact with smilesComponent");
    }
    // All-same duplicate batch
    const std::vector<std::pair<std::string, std::string>> allSame = {
      {sAspirin, "A0"}, {sAspirin, "A1"}, {sAspirin, "A2"}, {sAspirin, "A3"}
    };
    auto sameOut = lf::chem::smilesComponentsBatch(allSame);
    auto refAsp = lf::chem::smilesComponent(sAspirin, "A0");
    for (size_t k = 0; k < allSame.size(); ++k) {
      lf::Component expected = refAsp;
      expected.code = allSame[k].second;
      check(componentsBitEqual(sameOut[k], expected), "all-same dedup batch mismatch");
    }
  }

  // 3. Error precedence with duplicates before/between/after invalid SMILES
  {
    auto catchMsg = [](const std::vector<std::pair<std::string, std::string>>& items) -> std::string {
      try {
        (void)lf::chem::smilesComponentsBatch(items);
        return "";
      } catch (const std::exception& e) {
        return e.what();
      }
    };
    const std::string m1 = catchMsg({{"CCO", "L0"}, {"C(((", "BAD1"}, {"CCO", "L2"}, {"C[[[", "BAD2"}});
    const std::string m2 = catchMsg({{"C(((", "BAD1"}});
    check(!m1.empty() && m1 == m2, "error precedence: first failing index after valid item");

    const std::string m3 = catchMsg({{"CCO", "L0"}, {"CCO", "L1"}, {"C1CCC", "BAD_RING"}, {"C(((", "BAD_PAREN"}});
    const std::string m4 = catchMsg({{"C1CCC", "BAD_RING"}});
    check(!m3.empty() && m3 == m4, "error precedence: failing index after duplicate valid items");
  }

  // 4. Modulo-4 atom-count & planar-restraint tail coverage (n=1..20 + polyaromatics)
  {
    const char* tailCases[] = {
      "C", "CC", "CCC", "CCCC", "CCCCC", "CCCCCC",
      "CCCCCCCCCCC", "CCCCCCCCCCCC", "CCCCCCCCCCCCC", "CCCCCCCCCCCCCC",
      "CCCCCCCCCCCCCCC", "CCCCCCCCCCCCCCCC", "CCCCCCCCCCCCCCCCC",
      "c1ccccc1",                           // 6-ring (planar tail)
      "c1ccc2ccccc2c1",                     // naphthalene
      "c1ccc2c(c1)ccc1ccccc12",             // phenanthrene
      "c1ccc2cc3ccccc3cc2c1",               // anthracene
      "C1=CC=C(C=C1)c1ccccc1",              // biphenyl
      "CC(C)C[C@@H]1NC(=O)[C@H](Cc2ccccc2)NC(=O)[C@@H](NC(=O)[C@H](C)NC1=O)C(C)C",
    };
    for (const char* smi : tailCases) {
      auto g = lf::chem::parseSmiles(smi);
      auto orders = lf::chem::rdkitBondOrders(g);
      for (size_t b = 0; b < g.bonds.size(); ++b)
        if (orders[b] == 4) g.bonds[b].aromatic = g.atoms[g.bonds[b].from].aromatic = g.atoms[g.bonds[b].to].aromatic = true;
      auto B = lf::chem::distanceBounds(g);
      check(lf::chem::smoothBounds(B) == 0, "tail case smoothBounds");
      lf::chem::Restraints R;
      R.chiral = lf::chem::chiralCentres(g);
      R.planar = lf::chem::planarQuadruples(g, B.rings);
      R.linear = lf::chem::linearTriples(g, B.sigma, B.pi);
      auto st = lf::chem::embedBounds(B, 777.0);
      auto ref = lf::chem::refineCoordinates(st, B, R);
      std::vector<double> grad(ref.coordinates.size(), 0.0);
      const double eNoGrad = lf::chem::boundsError(ref.coordinates, B, R, nullptr);
      const double eGrad = lf::chem::boundsError(ref.coordinates, B, R, &grad);
      check(eNoGrad == eGrad && eNoGrad == ref.error, "tail case boundsError exact parity with refineCoordinates");
    }
  }

  // 5. Degenerate geometry edge cases: coincident atoms (distance < 1e-9), NaN/Inf/inverted bounds
  {
    // Coincident atoms exercising distance < 1e-9 bump across >12 atoms (active Verlet path)
    const int n = 16;
    lf::chem::Bounds B;
    B.n = n;
    B.lower.assign((size_t)n * n, 1.5);
    B.upper.assign((size_t)n * n, 3.0);
    for (int i = 0; i < n; ++i) B.lower[(size_t)i * n + i] = B.upper[(size_t)i * n + i] = 0.0;
    std::vector<double> coords((size_t)n * 3, 0.0);
    double w = lf::chem::projectOntoBounds(coords, B, 20);
    check(std::isfinite(w) && w >= 0.0, "coincident 16-atom projectOntoBounds must stay finite");

    // NaN / +Inf / inverted bounds (low > high) across >12 atoms
    lf::chem::Bounds bEdge = B;
    bEdge.lower[0 * n + 5] = bEdge.lower[5 * n + 0] = NAN;
    bEdge.upper[0 * n + 6] = bEdge.upper[6 * n + 0] = INFINITY;
    bEdge.lower[1 * n + 7] = bEdge.lower[7 * n + 1] = 4.0;  // inverted: low > high
    bEdge.upper[1 * n + 7] = bEdge.upper[7 * n + 1] = 2.0;
    std::vector<double> cEdge((size_t)n * 3, 0.0);
    for (int i = 0; i < n; ++i) { cEdge[(size_t)i * 3] = 0.5 * i; cEdge[(size_t)i * 3 + 1] = 0.25 * (i & 3); }
    lf::chem::Restraints R;
    auto ref = lf::chem::refineCoordinates(cEdge, bEdge, R);
    std::vector<double> grad(ref.coordinates.size(), 0.0);
    const double e1 = lf::chem::boundsError(ref.coordinates, bEdge, R, nullptr);
    const double e2 = lf::chem::boundsError(ref.coordinates, bEdge, R, &grad);
    const bool eq12 = (e1 == e2) || (std::isnan(e1) && std::isnan(e2));
    const bool eqRef = (e1 == ref.error) || (std::isnan(e1) && std::isnan(ref.error));
    check(eq12 && eqRef, "NaN/Inf/inverted bounds parity between refineCoordinates and boundsError");
  }

  // 6. Concurrent batch calls (zero cross-job mutable static state)
  {
    const std::vector<std::pair<std::string, std::string>> items = {
      {"Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1", "L0"},
      {"Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)(O)OP(=O)(O)OP(=O)(O)O)[C@@H](O)[C@H]1O", "L1"},
      {"Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1", "L2"},
    };
    const auto ref = lf::chem::smilesComponentsBatch(items);
    std::vector<std::vector<lf::Component>> outs(4);
    std::vector<std::thread> ths;
    for (int t = 0; t < 4; ++t) {
      ths.emplace_back([&, t]() { outs[(size_t)t] = lf::chem::smilesComponentsBatch(items); });
    }
    for (auto& th : ths) th.join();
    for (int t = 0; t < 4; ++t) {
      check(outs[(size_t)t].size() == ref.size(), "concurrent batch size");
      for (size_t k = 0; k < ref.size(); ++k)
        check(componentsBitEqual(outs[(size_t)t][k], ref[k]), "concurrent batch bit-exact parity");
    }
  }

  std::printf("chem_batch_perf_parity_test: ALL DEDUP, PRECEDENCE, TAIL, DEGENERATE & CONCURRENT CHECKS PASSED\n");
  return 0;
}
