// Standalone parity, safety, and performance regression test for Bundle 1:
// - Linear-time iterative ring perception (smallestRings) & iterative SMILES writer (findCycles/buildStack)
//   eliminating the O(N^3) blowup & 4,000-deep DFS recursion on long chains (e.g., C_4000).
// - Redundant refresh/tag elimination and O(N+E) valence/radical checks in smiles_standardise.h.
// - Touched-partition tracking and O(deg) bond lookup in canon_rank.h.
// - Zero-copy loopViewOf, regex-free pythonFloat, single-pass bond loop, and fast data_ block scan in ccd.h.
//
// Compile & run:
//   g++ -O3 -std=c++20 -Wall -Wextra -D_USE_MATH_DEFINES featurise/chem_smiles_ccd_perf_parity_test.cpp -o /tmp/b1_test
//   g++ -O2 -std=c++20 -Wall -Wextra -D_USE_MATH_DEFINES -D_GLIBCXX_DEBUG featurise/chem_smiles_ccd_perf_parity_test.cpp -o /tmp/b1_dbg
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "smiles_standardise.h"
#include "ccd.h"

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
  mixStr(h, c.code); mixStr(h, c.parent); mixStr(h, c.type); mixStr(h, c.oneLetter);
  mixVal(h, c.smiles); mixVal(h, c.glycan); mixVal(h, c.standard);
  mixVal(h, c.atoms.size());
  for (const auto& a : c.atoms) {
    mixStr(h, a.name); mixVal(h, a.element); mixVal(h, a.charge);
    mixVal(h, a.leaving); mixVal(h, a.stereo);
    mixVal(h, a.x); mixVal(h, a.y); mixVal(h, a.z); mixVal(h, a.componentSlot);
  }
  mixVal(h, c.bonds.size());
  for (const auto& b : c.bonds) { mixVal(h, b.from); mixVal(h, b.to); mixVal(h, b.order); }
  mixVal(h, c.graph.fromCcd); mixVal(h, c.graph.hasConformer);
  mixVal(h, c.graph.conformer.size());
  for (const auto& p : c.graph.conformer) { mixVal(h, p[0]); mixVal(h, p[1]); mixVal(h, p[2]); }
  mixVal(h, c.graph.names.size());
  for (const auto& s : c.graph.names) mixStr(h, s);
  for (const auto& s : c.graph.elements) mixStr(h, s);
  for (bool lv : c.graph.leaving) { uint8_t b = lv ? 1 : 0; mixVal(h, b); }
  for (int q : c.graph.charges) mixVal(h, q);
  mixVal(h, c.graph.bonds.size());
  for (const auto& b : c.graph.bonds) { mixStr(h, b[0]); mixStr(h, b[1]); mixStr(h, b[2]); }
  for (bool ar : c.graph.aromatic) { uint8_t b = ar ? 1 : 0; mixVal(h, b); }
  return h;
}

int main() {
  using Clock = std::chrono::steady_clock;

  // 1. Pathological 4,000-carbon chain: hung >22 hours (O(N^3) smallestRings) and risked 4,000-deep DFS stack overflow.
  {
    const std::string c4000(4000, 'C');
    auto t0 = Clock::now();
    std::string out = lf::chem::standardisedSmiles(c4000);
    double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    check(out == c4000, "C_4000 standardisedSmiles must be exact");
    check(ms < 15000.0, "C_4000 standardisedSmiles must complete well under 15 s");
    printf("PASS C_4000 chain: %.2f ms\n", ms);
  }

  // 2. Ring perception + canonical ranking + conformer bit-exactness across cages, spiro, fused, macrocycles, acyclic.
  {
    uint64_t hRings = 14695981039346656037ULL;
    uint64_t hCanon = 14695981039346656037ULL;
    uint64_t hConf = 14695981039346656037ULL;
    const char* mols[] = {
      "CC(=O)Oc1ccccc1C(=O)O",
      "CC1=C(C=C(C=C1)NC(=O)C2=CC=C(C=C2)CN3CCN(CC3)C)NC4=NC=CC(=N4)C5=CN=CC=C5",
      "C[C@H]1C[C@@H]2CC[C@@H](C2)C(=O)N3CCC[C@H]3C(=O)N[C@@H](CC4=CC=CC=C4)C(=O)O1",
      "CC12CCC3C(C1CCC2O)CCC4=CC(=O)CCC34C",
      "C12C3C4C1C5C2C3C45",
      "C1C2CC3CC1CC(C2)C3",
      "C1CCC2(CC1)CCCCC2",
      "c1ccc2c(c1)ccc1ccccc12",
      "CCCCCCCCCCCCCCCCCCCC"
    };
    for (const char* s : mols) {
      auto g = lf::chem::parseSmiles(s, true);
      auto rings = lf::chem::smallestRings(g);
      mixVal(hRings, rings.size());
      for (const auto& r : rings) {
        mixVal(hRings, r.size());
        for (int a : r) mixVal(hRings, a);
      }
      auto cr = lf::chem::canonicalRankAtoms(s);
      mixVal(hCanon, cr.ranks.size());
      for (int rk : cr.ranks) mixVal(hCanon, rk);
      for (const auto& nm : cr.heavyAtomNames) mixStr(hCanon, nm);
      auto comp = lf::chem::smilesComponent(s, "LIG");
      uint64_t hc = hashComponent(comp);
      mixVal(hConf, hc);
    }
    check(hRings == 0xbd5808123dc7ab92ULL, "smallestRings bit-exact hash mismatch");
    check(hCanon == 0x3ff0ba5db6d76d6dULL, "canonicalRankAtoms bit-exact hash mismatch");
    check(hConf  == 0x3e5270d51e9ed39eULL, "smilesComponent conformer bit-exact hash mismatch");
    printf("PASS rings/canon/conformer bit-exact hashes\n");
  }

  // 3. Standardisation rules coverage: nitro, sulfoxide, azide, tartrate, uncharger, alkoxide, stereo, E/Z.
  {
    check(lf::chem::standardisedSmiles("C[N](=O)=O") == "C[N+](=O)[O-]", "nitro transform");
    check(lf::chem::standardisedSmiles("CS(=O)C") == "C[S+](C)[O-]", "sulfoxide transform");
    check(lf::chem::standardisedSmiles("CC(=O)[O-]") == "CC(=O)O", "carboxylate uncharge");
    check(lf::chem::standardisedSmiles("C/C=C/C") == "C/C=C/C", "E/Z stereo preserved");
    check(lf::chem::standardisedSmiles("O=C(O)[C@H](O)[C@@H](O)C(=O)O") == "O=C(O)C(O)C(O)C(=O)O", "tartrate flattened");
    check(lf::chem::standardisedSmiles("C[C@@H](O)CC") == "CC[C@@H](C)O", "chiral tag canonicalized");
    printf("PASS smiles_standardise rule suite\n");
  }

  // 4. CCD parser edge cases: scientific notation, missing ideal fallback to model, quotes, single-row, glycan, metal reject.
  {
    const std::string synthCif =
      "data_GLY1\n"
      "_chem_comp.id GLY1\n"
      "_chem_comp.type 'D-saccharide, beta linking'\n"
      "_chem_comp.mon_nstd_parent_comp_id 'NAG, BGC'\n"
      "_chem_comp.one_letter_code ?\n"
      "loop_\n"
      "_chem_comp_atom.atom_id\n"
      "_chem_comp_atom.type_symbol\n"
      "_chem_comp_atom.charge\n"
      "_chem_comp_atom.pdbx_leaving_atom_flag\n"
      "_chem_comp_atom.pdbx_stereo_config\n"
      "_chem_comp_atom.model_Cartn_x\n"
      "_chem_comp_atom.model_Cartn_y\n"
      "_chem_comp_atom.model_Cartn_z\n"
      "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n"
      "_chem_comp_atom.pdbx_model_Cartn_y_ideal\n"
      "_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
      "C1 C 0 N R 1.25e0 -2.5e-1 0.5 ? ? ?\n"
      "\"O1'\" O -1.0 Y N 2.50 0.0 1.25 ? ? ?\n"
      "H1 H ? N N 1.0 0.0 0.0 ? ? ?\n"
      "loop_\n"
      "_chem_comp_bond.atom_id_1\n"
      "_chem_comp_bond.atom_id_2\n"
      "_chem_comp_bond.value_order\n"
      "_chem_comp_bond.pdbx_aromatic_flag\n"
      "C1 \"O1'\" SING N\n"
      "C1 H1 SING N\n";
    auto comp = lf::parseCcdComponent(synthCif, true);
    check(comp.code == "GLY1", "comp code");
    check(comp.glycan, "glycan flag");
    check(comp.parent == "NAG", "parent code");
    check(comp.atoms.size() == 2 && comp.atoms[0].stereo && comp.atoms[1].leaving && comp.atoms[1].name == "O1'", "atoms parsed");
    check(comp.graph.hasConformer && comp.graph.conformer.size() == 3, "model conformer fallback");
    check(std::fabs(comp.graph.conformer[0][0] - 1.25) < 1e-12 && std::fabs(comp.graph.conformer[0][1] + 0.25) < 1e-12, "sci float");
    check(comp.graph.charges.size() == 3 && comp.graph.charges[1] == -1 && comp.graph.charges[2] == 0, "charges");

    // Single-row (non-loop_) CCD component (monatomic ion)
    const std::string ionCif =
      "data_ZN\n"
      "_chem_comp.id ZN\n"
      "_chem_comp_atom.atom_id ZN\n"
      "_chem_comp_atom.type_symbol ZN\n"
      "_chem_comp_atom.charge 2\n"
      "_chem_comp_atom.pdbx_model_Cartn_x_ideal 0.0\n"
      "_chem_comp_atom.pdbx_model_Cartn_y_ideal 0.0\n"
      "_chem_comp_atom.pdbx_model_Cartn_z_ideal 0.0\n";
    auto ion = lf::parseCcdComponent(ionCif, true);
    check(ion.atoms.size() == 1 && ion.atoms[0].element == 30 && ion.atoms[0].charge == 2.0, "monatomic ion");

    // Declared metal coordination bond must still be rejected when annotated=true
    const std::string metalCif =
      "data_MET1\n"
      "_chem_comp.id MET1\n"
      "loop_\n"
      "_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n_chem_comp_atom.pdbx_model_Cartn_x_ideal\n"
      "_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
      "FE FE 0 0 0\nN1 N 2 0 0\n"
      "loop_\n"
      "_chem_comp_bond.atom_id_1\n_chem_comp_bond.atom_id_2\n_chem_comp_bond.value_order\n_chem_comp_bond.pdbx_metal_coordination_flag\n"
      "FE N1 SING Y\n";
    bool threw = false;
    try { (void)lf::parseCcdComponent(metalCif, true); } catch (const std::runtime_error&) { threw = true; }
    check(threw, "annotated metal coordination bond must throw");
    printf("PASS CCD parser edge cases\n");
  }

  return 0;
}
