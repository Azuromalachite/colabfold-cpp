// Standalone parity and edge-case regression test for 3D conformer generation
// in featurise/chem.h (smoothBounds, embedBounds, projectOntoBounds, boundsError,
// refineCoordinates, smilesComponent).
//
// Compile & run:
//   g++ -O2 -std=c++20 -Wall -Wextra -D_USE_MATH_DEFINES -D_GLIBCXX_DEBUG featurise/conformer_3d_parity_test.cpp -o /tmp/conf_dbg && /tmp/conf_dbg
//   g++ -O3 -std=c++20 -Wall -Wextra -D_USE_MATH_DEFINES featurise/conformer_3d_parity_test.cpp -o /tmp/conf_opt && /tmp/conf_opt
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "chem.h"

static void check(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

static void fnvMix(uint64_t& h, const void* p, size_t n) {
  const auto* b = (const uint8_t*)p;
  for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ULL; }
}
template <typename T>
static void mixVal(uint64_t& h, const T& v) { fnvMix(h, &v, sizeof(T)); }
static void mixStr(uint64_t& h, const std::string& s) {
  size_t n = s.size();
  mixVal(h, n);
  fnvMix(h, s.data(), n);
}

static uint64_t hashComponent(const lf::Component& c) {
  uint64_t h = 14695981039346656037ULL;
  mixStr(h, c.code); mixVal(h, c.smiles); mixStr(h, c.smilesText);
  mixVal(h, c.atoms.size());
  for (const auto& a : c.atoms) {
    mixStr(h, a.name); mixVal(h, a.element); mixVal(h, a.charge);
    mixVal(h, a.leaving); mixVal(h, a.stereo);
    uint64_t bx, by, bz;
    std::memcpy(&bx, &a.x, 8); std::memcpy(&by, &a.y, 8); std::memcpy(&bz, &a.z, 8);
    mixVal(h, bx); mixVal(h, by); mixVal(h, bz);
  }
  mixVal(h, c.bonds.size());
  for (const auto& b : c.bonds) { mixVal(h, b.from); mixVal(h, b.to); mixVal(h, b.order); }
  return h;
}

struct GoldenCase {
  const char* label;
  const char* smiles;
  uint64_t expectedHash;
};

static const GoldenCase CASES[] = {
  // Single atoms & ions
  {"single_C", "C", 0x98fdf8ace00b6d9cULL},
  {"single_Fe3", "[Fe+3]", 0xe78363be847e3926ULL},
  {"single_Mg2", "[Mg+2]", 0x15b53578c691a88dULL},
  // Diatomics & linear systems
  {"ethane", "CC", 0x607fc6f3d25108f8ULL},
  {"cyanide", "C#N", 0xc4caff8233805086ULL},
  {"butyne", "CC#CC", 0x92939c444249c480ULL},
  {"allene", "CC=C=CC", 0x438f0e06ccd7de54ULL},
  // Disconnected salts & multi-fragment
  {"acetate_salt", "CC(=O)[O-].[Na+]", 0x1a6bd24313d20564ULL},
  {"multi_frag", "c1ccccc1.O.Cl", 0x46eec9976235ad8aULL},
  // Chiral centers (tetrahedral + sulfoxide + steroid)
  {"chiral_R", "[C@@H](F)(Cl)Br", 0x01649e40571e2f71ULL},
  {"chiral_S", "[C@H](F)(Cl)Br", 0x00cf91f82cd4c25dULL},
  {"sulfoxide", "C[S@@](=O)CC", 0x4acda0cf684f91aaULL},
  {"cholesterol", "CC(C)CCC[C@@H](C)[C@H]1CC[C@@H]2[C@@]1(CC[C@H]3[C@H]2CC=C4[C@@]3(CC[C@@H](C4)O)C)C", 0x121f69caae7119efULL},
  // Cis/trans alkenes & polyenes
  {"trans_alkene", "F/C=C/F", 0x5c428fc5ed0f67adULL},
  {"cis_alkene", "F/C=C\\F", 0x3d4fd14ecb54752bULL},
  {"retinoic_acid", "CC1=C(C(CCC1)(C)C)/C=C/C(=C/C=C/C(=C/C(=O)O)/C)/C", 0xb3b4abae1a5ff052ULL},
  // Bridged polycycles
  {"adamantane", "C1C2CC3CC1CC(C2)C3", 0x0fa2ae09a445ea3cULL},
  {"cubane", "C12C3C4C1C5C2C3C45", 0xc98edcd55bcec3d6ULL},
  // Drug-like & amide/aromatic heterocycles
  {"imatinib", "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1", 0xad053b8859606766ULL},
  {"atp", "Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)(O)OP(=O)(O)OP(=O)(O)O)[C@@H](O)[C@H]1O", 0x0a559c18a0253104ULL},
  // Macrocycle / large peptide-like ligand
  {"erythromycin_like", "CC[C@@H]1OC(=O)[C@H](C)[C@@H](O[C@H]2C[C@@](C)(OC)[C@@H](O)[C@H](C)O2)[C@H](C)[C@@H](O[C@@H]2O[C@H](C)C[C@H]([C@H]2O)N(C)C)[C@](C)(O)C[C@@H](C)C(=O)[C@H](C)[C@@H](O)[C@]1(C)O", 0x53a45a316dd08991ULL},
  {"cyclic_peptide", "CC(C)C[C@@H]1NC(=O)[C@H](Cc2ccccc2)NC(=O)[C@@H](NC(=O)[C@H](C)NC(=O)[C@H](CCC(=O)O)NC(=O)[C@H](CCCCN)NC1=O)C(C)C", 0xc665a910c38ba818ULL},
};

int main(int argc, char** argv) {
  const bool dump = (argc > 1 && std::string(argv[1]) == "--dump");

  for (const auto& tc : CASES) {
    lf::Component c = lf::chem::smilesComponent(tc.smiles, "LIG");
    uint64_t h = hashComponent(c);
    if (dump) {
      std::printf("  {\"%s\", \"%s\", 0x%016llxULL},\n", tc.label, tc.smiles, (unsigned long long)h);
    } else {
      if (h != tc.expectedHash) {
        std::cerr << "FAIL: bit-exact hash mismatch for " << tc.label
                  << " got=0x" << std::hex << h << " expected=0x" << tc.expectedHash << std::dec << "\n";
        return 1;
      }
    }
  }

  // Direct API edge-case tests: smoothBounds fallbacks (NaN & asymmetric), embedBounds(n=0/1),
  // projectOntoBounds(rounds=0 & n=0/1), refineCoordinates(n=0), boundsError(grad vs nograd)
  {
    lf::chem::Bounds b0;
    b0.n = 0;
    lf::chem::Restraints r0;
    std::vector<double> coords0;
    check(lf::chem::projectOntoBounds(coords0, b0, 10) == 0.0, "projectOntoBounds n=0");
    auto ref0 = lf::chem::refineCoordinates(coords0, b0, r0);
    check(ref0.coordinates.empty() && ref0.error == 0.0 && ref0.steps == 0, "refineCoordinates n=0");
  }
  {
    lf::chem::Bounds b1;
    b1.n = 1;
    b1.lower = {0.0};
    b1.upper = {0.0};
    check(lf::chem::smoothBounds(b1) == 0, "smoothBounds n=1");
    auto coords1 = lf::chem::embedBounds(b1, 12345.0);
    check(coords1.size() == 3 && coords1[0] == 0.0 && coords1[1] == 0.0 && coords1[2] == 0.0, "embedBounds n=1");
    check(lf::chem::projectOntoBounds(coords1, b1, 10) == 0.0, "projectOntoBounds n=1");
    check(lf::chem::projectOntoBounds(coords1, b1, 0) == 0.0, "projectOntoBounds rounds=0");
  }
  {
    // Non-finite entry exercises smoothBounds fallback path cleanly.
    lf::chem::Bounds bNan;
    bNan.n = 2;
    bNan.lower = {0.0, NAN, NAN, 0.0};
    bNan.upper = {0.0, 2.0, 2.0, 0.0};
    check(lf::chem::smoothBounds(bNan) == 0, "smoothBounds NaN fallback");
  }
  {
    // Asymmetric entry exercises smoothBounds fallback path cleanly.
    lf::chem::Bounds bAsym;
    bAsym.n = 3;
    bAsym.lower = {0.0, 1.0, 1.0,  1.0, 0.0, 1.0,  1.0, 1.0, 0.0};
    bAsym.upper = {0.0, 2.0, 5.0,  2.0, 0.0, 2.0,  9.0, 2.0, 0.0};
    check(lf::chem::smoothBounds(bAsym) == 0, "smoothBounds asymmetric fallback");
    check(bAsym.upper[0 * 3 + 2] == 4.0 && bAsym.upper[2 * 3 + 0] == 4.0, "smoothBounds asymmetric triangle");
  }
  {
    // Verify direct refineCoordinates / boundsError API parity on a chiral ring molecule.
    auto g = lf::chem::parseSmiles("Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1");
    auto orders = lf::chem::rdkitBondOrders(g);
    for (size_t k = 0; k < g.bonds.size(); ++k)
      if (orders[k] == 4) g.bonds[k].aromatic = g.atoms[g.bonds[k].from].aromatic = g.atoms[g.bonds[k].to].aromatic = true;
    auto B = lf::chem::distanceBounds(g);
    check(lf::chem::smoothBounds(B) == 0, "imatinib smoothBounds == 0");
    lf::chem::Restraints R;
    R.chiral = lf::chem::chiralCentres(g);
    R.planar = lf::chem::planarQuadruples(g, B.rings);
    R.linear = lf::chem::linearTriples(g, B.sigma, B.pi);
    auto st = lf::chem::embedBounds(B, 42.0);
    auto ref = lf::chem::refineCoordinates(st, B, R);
    std::vector<double> grad(ref.coordinates.size(), 0.0);
    double eNoGrad = lf::chem::boundsError(ref.coordinates, B, R, nullptr);
    double eGrad = lf::chem::boundsError(ref.coordinates, B, R, &grad);
    check(eNoGrad == eGrad && eNoGrad == ref.error, "boundsError exact match with refineCoordinates.error");
  }

  if (!dump) std::printf("conformer_3d_parity_test: ALL %zu GOLDEN CASES + API EDGE CASES PASSED (100%% BIT-EXACT)\n",
                         sizeof(CASES) / sizeof(CASES[0]));
  return 0;
}
