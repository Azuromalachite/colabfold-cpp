// Standalone bit-exact parity, edge-case, and performance test for featurise/ccd.h.
// Compile & run:
//   g++ -O3 -std=c++20 -Wall -Wextra -D_USE_MATH_DEFINES -Ifeaturise featurise/ccd_perf_parity_test.cpp -o ccd_perf && ./ccd_perf --bench
//   g++ -O2 -std=c++17 -Wall -Wextra -D_USE_MATH_DEFINES -D_GLIBCXX_DEBUG -Ifeaturise featurise/ccd_perf_parity_test.cpp -o ccd_dbg17 && ./ccd_dbg17
//   g++ -O2 -std=c++20 -Wall -Wextra -D_USE_MATH_DEFINES -D_GLIBCXX_DEBUG -Ifeaturise featurise/ccd_perf_parity_test.cpp -o ccd_dbg20 && ./ccd_dbg20
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "ccd.h"
#include "tables.h"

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
  template <typename T>
  void val(const T& v) { bytes(&v, sizeof(T)); }
  void dbl(double d) {
    uint64_t bits = 0;
    std::memcpy(&bits, &d, sizeof(bits));
    val(bits);
  }
  void str(const std::string& s) {
    const size_t n = s.size();
    val(n);
    bytes(s.data(), n);
  }
  void bl(bool b) { uint8_t v = b ? 1 : 0; val(v); }
  void component(const lf::Component& c) {
    str(c.code); str(c.parent); str(c.type); str(c.oneLetter);
    bl(c.smiles); str(c.smilesText); bl(c.glycan); bl(c.standard);
    val(c.atoms.size());
    for (const auto& a : c.atoms) {
      str(a.name); val(a.element); dbl(a.charge);
      bl(a.leaving); bl(a.stereo);
      dbl(a.x); dbl(a.y); dbl(a.z); val(a.componentSlot);
    }
    val(c.bonds.size());
    for (const auto& b : c.bonds) { val(b.from); val(b.to); val(b.order); }
    bl(c.graph.fromCcd); bl(c.graph.hasConformer);
    val(c.graph.conformer.size());
    for (const auto& p : c.graph.conformer) { dbl(p[0]); dbl(p[1]); dbl(p[2]); }
    val(c.graph.names.size());
    for (const auto& s : c.graph.names) str(s);
    for (const auto& s : c.graph.elements) str(s);
    for (bool lv : c.graph.leaving) bl(lv);
    for (int q : c.graph.charges) val(q);
    val(c.graph.bonds.size());
    for (const auto& b : c.graph.bonds) { str(b[0]); str(b[1]); str(b[2]); }
    for (bool ar : c.graph.aromatic) bl(ar);
  }
  void loop(const lf::CifLoop& l) {
    val(l.columns.size());
    for (const auto& c : l.columns) str(c);
    val(l.rows.size());
    for (const auto& r : l.rows) {
      val(r.size());
      for (const auto& v : r) str(v);
    }
  }
};

void check(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

std::string makeLigandCif(const std::string& id, int nHeavy, int nH) {
  std::string s;
  s.reserve((size_t)(nHeavy + nH) * 140);
  s += "data_" + id + "\n#\n";
  s += "_chem_comp.id                                    " + id + "\n";
  s += "_chem_comp.name                                  \"SYNTHETIC LIGAND\"\n";
  s += "_chem_comp.type                                  NON-POLYMER\n";
  s += "_chem_comp.mon_nstd_parent_comp_id               ?\n";
  s += "_chem_comp.one_letter_code                       ?\n";
  s += "#\nloop_\n";
  s += "_chem_comp_atom.comp_id\n";
  s += "_chem_comp_atom.atom_id\n";
  s += "_chem_comp_atom.alt_atom_id\n";
  s += "_chem_comp_atom.type_symbol\n";
  s += "_chem_comp_atom.charge\n";
  s += "_chem_comp_atom.pdbx_align\n";
  s += "_chem_comp_atom.pdbx_aromatic_flag\n";
  s += "_chem_comp_atom.pdbx_leaving_atom_flag\n";
  s += "_chem_comp_atom.pdbx_stereo_config\n";
  s += "_chem_comp_atom.model_Cartn_x\n";
  s += "_chem_comp_atom.model_Cartn_y\n";
  s += "_chem_comp_atom.model_Cartn_z\n";
  s += "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n";
  s += "_chem_comp_atom.pdbx_model_Cartn_y_ideal\n";
  s += "_chem_comp_atom.pdbx_model_Cartn_z_ideal\n";
  const char* elems[] = {"C", "N", "O", "S", "C", "C", "C", "C"};
  char buf[256];
  for (int i = 0; i < nHeavy; ++i) {
    const char* el = elems[i % 8];
    double x = (i % 10) * 1.42 + (i / 10) * 0.25;
    double y = (i / 10) * 1.38;
    double z = (i % 3) * 0.55;
    int q = (i == 0) ? 1 : (i == nHeavy - 1 ? -1 : 0);
    int n = std::snprintf(buf, sizeof(buf),
      "%s %s%d %s%d %s %d 1 %c %c %c %.3f %.3f %.3f %.3f %.3f %.3f\n",
      id.c_str(), el, i + 1, el, i + 1, el, q,
      (i % 6 < 3) ? 'Y' : 'N', (i == nHeavy - 1) ? 'Y' : 'N', (i % 7 == 0) ? 'R' : 'N',
      x + 0.1, y - 0.1, z + 0.05, x, y, z);
    s.append(buf, (size_t)n);
  }
  for (int i = 0; i < nH; ++i) {
    int p = i % nHeavy;
    double x = (p % 10) * 1.42 + 0.9;
    double y = (p / 10) * 1.38 + 0.4;
    double z = (p % 3) * 0.55 + 0.2;
    int n = std::snprintf(buf, sizeof(buf),
      "%s H%d H%d H 0 1 N N N %.3f %.3f %.3f %.3f %.3f %.3f\n",
      id.c_str(), i + 1, i + 1, x + 0.1, y - 0.1, z + 0.05, x, y, z);
    s.append(buf, (size_t)n);
  }
  s += "#\nloop_\n";
  s += "_chem_comp_bond.comp_id\n";
  s += "_chem_comp_bond.atom_id_1\n";
  s += "_chem_comp_bond.atom_id_2\n";
  s += "_chem_comp_bond.value_order\n";
  s += "_chem_comp_bond.pdbx_aromatic_flag\n";
  s += "_chem_comp_bond.pdbx_stereo_config\n";
  s += "_chem_comp_bond.pdbx_ordinal\n";
  int ord = 1;
  for (int i = 1; i < nHeavy; ++i) {
    const char* e1 = elems[(i - 1) % 8];
    const char* e2 = elems[i % 8];
    const char* bo = (i % 5 == 0) ? "DOUB" : "SING";
    char ar = (i % 6 < 3) ? 'Y' : 'N';
    int n = std::snprintf(buf, sizeof(buf), "%s %s%d %s%d %s %c N %d\n",
      id.c_str(), e1, i, e2, i + 1, bo, ar, ord++);
    s.append(buf, (size_t)n);
  }
  for (int i = 0; i < nH; ++i) {
    int p = i % nHeavy;
    const char* el = elems[p % 8];
    int n = std::snprintf(buf, sizeof(buf), "%s %s%d H%d SING N N %d\n",
      id.c_str(), el, p + 1, i + 1, ord++);
    s.append(buf, (size_t)n);
  }
  s += "#\n";
  return s;
}

void runParitySuite(std::ostream& out) {
  // 1. All 28 standard components (CentredRounded & RawIdeal, annotated false & true)
  const auto& stdTexts = lf::standardComponentTexts();
  check(stdTexts.size() == 28, "expected 28 standard components");
  for (const auto& [code, text] : stdTexts) {
    for (int ann = 0; ann < 2; ++ann) {
      for (int mode = 0; mode < 2; ++mode) {
        auto cm = mode == 0 ? lf::CcdCoordinates::CentredRounded : lf::CcdCoordinates::RawIdeal;
        lf::Component c = lf::parseCcdComponent(text, ann != 0, cm);
        Hasher h; h.component(c);
        out << "std " << code << " " << ann << " " << mode << " " << std::hex << h.h << std::dec << "\n";
      }
    }
    lf::CifLoop al = lf::loopOf(text, "_chem_comp_atom");
    lf::CifLoop bl = lf::loopOf(text, "_chem_comp_bond");
    Hasher hl; hl.loop(al); hl.loop(bl);
    out << "stdloop " << code << " " << std::hex << hl.h << std::dec << "\n";
  }

  // 2. Comprehensive synthetic edge-case CCDs
  struct Case { const char* name; std::string cif; bool annotated; };
  std::vector<Case> cases;

  // Quoted/multiline/comments/CRLF/lowercase loop_/data_/parent list/glycan/scientific floats
  cases.push_back({"quoted_crlf_glycan",
    "DATA_GLY1\r\n"
    "# leading comment\r\n"
    "_chem_comp.id GLY1\r\n"
    "_chem_comp.type 'D-saccharide, beta linking'\r\n"
    "_chem_comp.mon_nstd_parent_comp_id 'NAG, BGC'\r\n"
    "_chem_comp.one_letter_code ?\r\n"
    "Loop_\r\n"
    "# header comment\r\n"
    "\r\n"
    "_chem_comp_atom.atom_id\r\n"
    "_chem_comp_atom.type_symbol\r\n"
    "_chem_comp_atom.charge\r\n"
    "_chem_comp_atom.pdbx_leaving_atom_flag\r\n"
    "_chem_comp_atom.pdbx_stereo_config\r\n"
    "_chem_comp_atom.model_Cartn_x\r\n"
    "_chem_comp_atom.model_Cartn_y\r\n"
    "_chem_comp_atom.model_Cartn_z\r\n"
    "_chem_comp_atom.pdbx_model_Cartn_x_ideal\r\n"
    "_chem_comp_atom.pdbx_model_Cartn_y_ideal\r\n"
    "_chem_comp_atom.pdbx_model_Cartn_z_ideal\r\n"
    "# body comment\r\n"
    "C1 c +0 n r 1.25e0 -2.5e-1 0.5 ? ? ? # trailing comment\r\n"
    "\"O1'\" O -1.0 Y s 2.50 -0.0 1.25 ? ? ?\r\n"
    "'C2'' C 2.9 y R 1.234567890123456789e-5 1e-22 1e22 ? ? ?\r\n"
    "N1 n -0.9 N N .5 5. 1e-320 ? ? ?\r\n"
    "S1 s bad N S 1e-400 1E+2 -0 ? ? ?\r\n"
    "H1 h ? N N 1.0 0.0 0.0 ? ? ?\r\n"
    "D1 d 1e300 N N 0.0 1.0 0.0 ? ? ?\r\n"
    "loop_\r\n"
    "_chem_comp_bond.atom_id_1\r\n"
    "_chem_comp_bond.atom_id_2\r\n"
    "_chem_comp_bond.value_order\r\n"
    "_chem_comp_bond.pdbx_aromatic_flag\r\n"
    "C1 \"O1'\" doub n\r\n"
    "\"O1'\" 'C2'' trip N\r\n"
    "'C2'' N1 quad n\r\n"
    "N1 S1 sing y\r\n"
    "C1 H1 arom n\r\n"
    "C1 D1 SING N\r\n", false});

  // Ideal valid on heavy atoms, '?' on hydrogen -> atoms use ideal, conformer falls back to model
  cases.push_back({"ideal_heavy_model_h",
    "data_MIX\n_chem_comp.id MIX\n_chem_comp.type 'L-PEPTIDE LINKING'\n_chem_comp.one_letter_code x\n"
    "loop_\n"
    "_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n_chem_comp_atom.charge\n"
    "_chem_comp_atom.model_Cartn_x\n_chem_comp_atom.model_Cartn_y\n_chem_comp_atom.model_Cartn_z\n"
    "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
    "C1 C 1 10.0 20.0 30.0 1.0 2.0 3.0\n"
    "O1 O -1 11.0 21.0 31.0 2.0 3.0 4.0\n"
    "H1 H 0 12.0 22.0 32.0 ? ? ?\n"
    "loop_\n_chem_comp_bond.atom_id_1\n_chem_comp_bond.atom_id_2\n"
    "C1 O1\nC1 H1\n", true});

  // Ideal has JS parseFloat prefix "1.5abc" on heavy atom -> atoms parse 1.5, conformer falls back to model
  cases.push_back({"ideal_prefix_fallback",
    "data_PFX\n_chem_comp.id PFX\n"
    "loop_\n"
    "_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n_chem_comp_atom.charge\n"
    "_chem_comp_atom.model_Cartn_x\n_chem_comp_atom.model_Cartn_y\n_chem_comp_atom.model_Cartn_z\n"
    "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
    "C1 C 1.5abc 10.0 20.0 30.0 1.5abc 2.0 3.0\n"
    "C2 C --1 11.0 21.0 31.0 2.0 3.0 4.0\n"
    "C3 C 1e2 12.0 22.0 32.0 3.0 4.0 5.0\n"
    "C4 C . 13.0 23.0 33.0 4.0 5.0 6.0\n", false});

  // Ideal present, model absent, missing H ideal -> conformer absent
  cases.push_back({"no_conformer",
    "data_NOC\n_chem_comp.id NOC\n"
    "loop_\n"
    "_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n"
    "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
    "C1 C 0.0 0.0 0.0\n"
    "C2 C 1.5 0.0 0.0\n"
    "H1 H ? ? ?\n", false});

  // Single-row (non-loop_) monatomic ion (with & without X)
  cases.push_back({"ion_zn",
    "data_ZN\n_chem_comp.id ZN\n_chem_comp.type 'NON-POLYMER'\n"
    "_chem_comp_atom.atom_id ZN\n_chem_comp_atom.type_symbol ZN\n"
    "_chem_comp_atom.charge 2\n"
    "_chem_comp_atom.pdbx_model_Cartn_x_ideal 1e308\n"
    "_chem_comp_atom.pdbx_model_Cartn_y_ideal ?\n"
    "_chem_comp_atom.pdbx_model_Cartn_z_ideal bad\n", true});

  cases.push_back({"ion_x",
    "data_UNX\n_chem_comp.id UNX\n"
    "_chem_comp_atom.atom_id X\n_chem_comp_atom.type_symbol X\n"
    "_chem_comp_atom.charge 0\n", true});

  // Single-row with multi-word quoted value
  cases.push_back({"single_row_quoted",
    "data_SRQ\n_chem_comp.id SRQ\n"
    "_chem_comp_atom.atom_id 'C1 A'\n_chem_comp_atom.type_symbol C\n"
    "_chem_comp_atom.pdbx_model_Cartn_x_ideal 0\n"
    "_chem_comp_atom.pdbx_model_Cartn_y_ideal 0\n"
    "_chem_comp_atom.pdbx_model_Cartn_z_ideal 0\n", true});

  // Monatomic heavy + hydrogens
  cases.push_back({"mono_with_h",
    "data_METH\n_chem_comp.id METH\nloop_\n"
    "_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n"
    "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
    "C1 C 1.0 2.0 3.0\nH1 H 1.0 2.0 4.0\nH2 H 1.0 3.0 3.0\n", true});

  // Metadata after loops, duplicate atom_id (last wins), bond loop before atom loop
  cases.push_back({"meta_after_loops_dup_atom",
    "data_ORD\n"
    "loop_\n_chem_comp_bond.atom_id_1\n_chem_comp_bond.atom_id_2\n_chem_comp_bond.value_order\n_chem_comp_bond.pdbx_aromatic_flag\n"
    "C1 C2 DOUB N\n"
    "loop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n_chem_comp_atom.charge\n"
    "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
    "C1 C 0 0 0 0\n"
    "C2 C 0 1.5 0 0\n"
    "C1 C 1 0.1 0 0\n"
    "_chem_comp.id ORD\n"
    "_chem_comp.type 'non-saccharide polymer'\n"
    "_chem_comp.mon_nstd_parent_comp_id .\n"
    "_chem_comp.one_letter_code A\n", true});

  // Glycan edge cases: word boundary checks & unclosed quote
  cases.push_back({"glycan_polysaccharide",
    "data_PS\n_chem_comp.id PS\n_chem_comp.type polysaccharide\n"
    "_chem_comp_atom.atom_id C1\n_chem_comp_atom.type_symbol C\n", false});
  cases.push_back({"glycan_unclosed_quote",
    "data_UQ\n_chem_comp.id UQ\n_chem_comp.type 'saccharide\n"
    "_chem_comp_atom.atom_id C1\n_chem_comp_atom.type_symbol C\n", false});
  cases.push_back({"glycan_dash_saccharide",
    "data_DS\n_chem_comp.id DS\n_chem_comp.type 'L-SACCHARIDE, alpha linking'\n"
    "_chem_comp_atom.atom_id C1\n_chem_comp_atom.type_symbol C\n", false});

  // Long numeric string (>64 bytes)
  std::string longNum = "1." + std::string(80, '0') + "5";
  std::string longNeg = "-0." + std::string(70, '0') + "25";
  cases.push_back({"long_numeric_64plus",
    "data_LNG\n_chem_comp.id LNG\nloop_\n"
    "_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n_chem_comp_atom.charge\n"
    "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
    "C1 C 0 " + longNum + " " + longNeg + " 0.0\n"
    "C2 C " + std::string(70, '0') + "1 1.0 0.0 0.0\n", false});

  // Realistic 200-atom ligand
  std::string lig200 = makeLigandCif("LIG", 100, 100);
  cases.push_back({"lig_200_ann", lig200, true});
  cases.push_back({"lig_200_unann", lig200, false});

  // Metal flags ignored when annotated=false
  cases.push_back({"metal_unann",
    "data_MET\n_chem_comp.id MET\nloop_\n"
    "_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n"
    "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
    "FE FE 0 0 0\nN1 N 2 0 0\nloop_\n"
    "_chem_comp_bond.atom_id_1\n_chem_comp_bond.atom_id_2\n_chem_comp_bond.value_order\n"
    "_chem_comp_bond.pdbx_metal_coordination_flag\n_chem_comp_bond.pdbx_metal_pi_flag\n"
    "FE N1 SING Y bad\n", false});

  // Key substring without whitespace followed by real key
  cases.push_back({"key_substring",
    "data_KS\n_chem_comp.id_dummy=1\n_chem_comp.id KS\n"
    "_chem_comp.type_extra foo\n_chem_comp.type 'NON-POLYMER'\n"
    "_chem_comp_atom.atom_id C1\n_chem_comp_atom.type_symbol C\n", false});

  for (const auto& tc : cases) {
    for (int mode = 0; mode < 2; ++mode) {
      auto cm = mode == 0 ? lf::CcdCoordinates::CentredRounded : lf::CcdCoordinates::RawIdeal;
      lf::Component c = lf::parseCcdComponent(tc.cif, tc.annotated, cm);
      Hasher h; h.component(c);
      out << "case " << tc.name << " " << mode << " " << std::hex << h.h << std::dec << "\n";
    }
  }

  // 3. Multiline / edge-case loopOf
  {
    const std::string ml =
      "loop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n_chem_comp_atom.charge\n"
      "C1\n  C 0\nC2 C\n  -1\n"
      "data_NEXT\nC3 C 0\n";
    Hasher h; h.loop(lf::loopOf(ml, "_chem_comp_atom"));
    out << "loop_multiline " << std::hex << h.h << std::dec << "\n";
  }

  // 4. Error / throw parity cases
  const std::vector<Case> badCases = {
    {"missing_id", "data_NOID\n_chem_comp_atom.atom_id C1\n_chem_comp_atom.type_symbol C\n", false},
    {"empty", "", false},
    {"no_heavy", "data_H\n_chem_comp.id H\n_chem_comp_atom.atom_id H1\n_chem_comp_atom.type_symbol H\n", false},
    {"bad_cols", "data_BC\n_chem_comp.id BC\nloop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\nC1\n", false},
    {"charge_1e300", "data_Q1\n_chem_comp.id Q1\nloop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n_chem_comp_atom.charge\n_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\nC1 C 1e300 0 0 0\nC2 C 0 1 0 0\n", false},
    {"charge_inf", "data_Q2\n_chem_comp.id Q2\nloop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n_chem_comp_atom.charge\n_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\nC1 C Infinity 0 0 0\nC2 C 0 1 0 0\n", false},
    {"charge_101", "data_Q3\n_chem_comp.id Q3\nloop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n_chem_comp_atom.charge\n_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\nC1 C 101 0 0 0\nC2 C 0 1 0 0\n", false},
    {"coord_1e308", "data_X1\n_chem_comp.id X1\nloop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\nC1 C 1e308 0 0\nC2 C 0 1 0\n", false},
    {"coord_1e40", "data_X2\n_chem_comp.id X2\nloop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\nC1 C 1e40 0 0\nC2 C -1e40 1 0\n", false},
    {"unknown_elem_ann", "data_UE\n_chem_comp.id UE\n_chem_comp_atom.atom_id Z1\n_chem_comp_atom.type_symbol QZ\n", true},
    {"metal_coord_ann", "data_MC\n_chem_comp.id MC\nloop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\nFE FE\nN1 N\nloop_\n_chem_comp_bond.atom_id_1\n_chem_comp_bond.atom_id_2\n_chem_comp_bond.pdbx_metal_coordination_flag\nFE N1 Y\n", true},
    {"metal_pi_ann", "data_MP\n_chem_comp.id MP\nloop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\nFE FE\nC1 C\nloop_\n_chem_comp_bond.atom_id_1\n_chem_comp_bond.atom_id_2\n_chem_comp_bond.pdbx_metal_pi_flag\nFE C1 Y\n", true},
    {"metal_bad_ann", "data_MB\n_chem_comp.id MB\nloop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\nFE FE\nC1 C\nloop_\n_chem_comp_bond.atom_id_1\n_chem_comp_bond.atom_id_2\n_chem_comp_bond.pdbx_metal_pi_flag\nFE C1 bad\n", true},
    {"metal_no_id_ann", "data_MN\nloop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\nFE FE\nC1 C\nloop_\n_chem_comp_bond.atom_id_1\n_chem_comp_bond.atom_id_2\n_chem_comp_bond.pdbx_metal_coordination_flag\nFE C1 Y\n", true},
  };
  for (const auto& bc : badCases) {
    std::string msg = "NO_THROW";
    try { (void)lf::parseCcdComponent(bc.cif, bc.annotated); }
    catch (const std::exception& e) { msg = e.what(); }
    out << "err " << bc.name << " | " << msg << "\n";
  }

  // 5. parseFloatView direct edge-case sweep
  const char* floats[] = {
    "", "   ", "0", "-0", "+0", "0.0", "-0.0", "1", "-1", "+1", ".5", "-.5", "5.", "1.25e0",
    "-2.5e-1", "1E+2", "1e22", "1e-22", "1e23", "1e-23", "9007199254740991", "9007199254740992",
    "9007199254740993", "1.7976931348623157e308", "2.2250738585072014e-308", "5e-324", "1e-400",
    "1e400", "-1e400", "1.5abc", "1e", "1e+", "1e-", ".", "+", "-", "Infinity", "-Infinity",
    "+Infinity", "inf", "NaN", "bad", "  -12.345e+2xyz",
    "0.00000000000000000000123456789012345", "12345678901234567890.123456789"
  };
  Hasher hf;
  for (const char* s : floats) {
    double v = lf::parseFloatView(s);
    if (std::isnan(v)) hf.val((uint64_t)0x7ff8000000000000ULL);
    else hf.dbl(v);
  }
  out << "parseFloatView " << std::hex << hf.h << std::dec << "\n";

  // 6. polymerResidue / ligandChain / parentLetter quick parity
  {
    auto ala = lf::parseCcdComponent(stdTexts.at("ALA"));
    auto gly = lf::parseCcdComponent(stdTexts.at("GLY"));
    auto pAla = lf::polymerResidue(ala, false, "OXT");
    auto pAlaT = lf::polymerResidue(ala, true, "OXT");
    auto lc = lf::ligandChain({ala, gly});
    Hasher h; h.component(pAla); h.component(pAlaT); h.component(lc);
    h.val(lf::parentLetter("ALA", "protein"));
    h.val(lf::parentLetter("DA", "dna"));
    h.val(lf::parentLetter("U", "rna"));
    out << "reshape " << std::hex << h.h << std::dec << "\n";
  }
}

void runBench() {
  const auto& stdTexts = lf::standardComponentTexts();
  std::vector<const std::string*> texts;
  for (const auto& kv : stdTexts) texts.push_back(&kv.second);
  std::string lig = makeLigandCif("LIG", 100, 100);

  size_t sink = 0;
  for (auto* t : texts) sink += lf::parseCcdComponent(*t).atoms.size();
  sink += lf::parseCcdComponent(lig, true).atoms.size();

  auto bestOf = [](auto&& fn) {
    double best = 1e30;
    for (int r = 0; r < 5; ++r) {
      auto t0 = Clock::now();
      fn();
      double ms = msSince(t0);
      if (ms < best) best = ms;
    }
    return best;
  };

  double tStd = bestOf([&] {
    for (int it = 0; it < 50; ++it)
      for (auto* t : texts) sink += lf::parseCcdComponent(*t).atoms.size();
  });
  double tLigAnn = bestOf([&] {
    for (int it = 0; it < 200; ++it) sink += lf::parseCcdComponent(lig, true).atoms.size();
  });
  double tLigUnann = bestOf([&] {
    for (int it = 0; it < 200; ++it) sink += lf::parseCcdComponent(lig, false).atoms.size();
  });
  double tLoop = bestOf([&] {
    for (int it = 0; it < 200; ++it) {
      sink += lf::loopOf(lig, "_chem_comp_atom").rows.size();
      sink += lf::loopOf(lig, "_chem_comp_bond").rows.size();
    }
  });
  printf("BENCH std_50x28:        %7.2f ms\n", tStd);
  printf("BENCH lig_200x200_ann:  %7.2f ms\n", tLigAnn);
  printf("BENCH lig_200x200_raw:  %7.2f ms\n", tLigUnann);
  printf("BENCH loopOf_200x200:   %7.2f ms\n", tLoop);
  printf("sink=%zu\n", sink);
}

}  // namespace

int main(int argc, char** argv) {
  bool bench = false;
  std::string dumpPath, comparePath;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--bench") bench = true;
    else if (a.rfind("--dump=", 0) == 0) dumpPath = a.substr(7);
    else if (a.rfind("--compare=", 0) == 0) comparePath = a.substr(10);
  }
  std::ostringstream oss;
  runParitySuite(oss);
  const std::string got = oss.str();
  if (!dumpPath.empty()) {
    std::ofstream out(dumpPath, std::ios::binary);
    out << got;
    check(bool(out), "failed writing dump file");
    printf("WROTE %zu bytes to %s\n", got.size(), dumpPath.c_str());
  }
  if (!comparePath.empty()) {
    std::ifstream in(comparePath, std::ios::binary);
    check(bool(in), "failed opening compare file");
    std::ostringstream ref;
    ref << in.rdbuf();
    if (ref.str() != got) {
      std::istringstream rs(ref.str()), gs(got);
      std::string rl, gl;
      int line = 0;
      while (true) {
        bool hr = bool(std::getline(rs, rl)), hg = bool(std::getline(gs, gl));
        if (!hr && !hg) break;
        ++line;
        if (rl != gl || hr != hg) {
          std::cerr << "MISMATCH at line " << line << ":\n  ref: " << (hr ? rl : "<EOF>")
                    << "\n  got: " << (hg ? gl : "<EOF>") << "\n";
          return 1;
        }
      }
      std::cerr << "MISMATCH\n";
      return 1;
    }
    printf("PARITY BYTE-IDENTICAL (%zu bytes)\n", got.size());
  }
  if (dumpPath.empty() && comparePath.empty()) {
    printf("PARITY SUITE OK (%zu bytes)\n", got.size());
  }
  if (bench) runBench();
  return 0;
}
