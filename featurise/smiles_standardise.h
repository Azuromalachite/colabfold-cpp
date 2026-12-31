#pragma once
// Boltz-2's SMILES standardisation of an affinity binder (boltz/data/parse/schema.py standardize): the ChEMBL structure
// pipeline's standardize_mol (chembl_structure_pipeline 1.2.2, MIT) over RDKit Release 2026_03_6 (BSD), then RDKit's
// canonical isomeric SMILES. Genuine Boltz-2 rewrites the binder's SMILES this way before it featurises either pass, so
// its charges, hydrogens and atom order - and the names, which are canonical ranks of the rewritten molecule - are
// those of the standardised string. Each step is RDKit's or ChEMBL's in its order:
//   MolFromSmiles(sanitize=False), exclude_flag, LargestFragmentChooser (sanitises), update_mol_valences,
//   kekulize_mol, remove_hs_from_mol, normalize_mol (the alkoxide split, then ChEMBL's ten transforms through
//   rdMolStandardize.Normalizer), uncharge_mol (Uncharger(canonicalOrder=True)), flatten_tartrate_mol,
//   cleanup_drawing_mol (nothing without a conformer), SanitizeMol, MolToSmiles.
// What this port cannot follow exactly it refuses by name: a SMILES of more than one fragment with an atom outside
// brackets (genuine Boltz-2 cannot standardise one either: LargestFragmentChooser reads hydrogens off the unsanitised
// molecule and RDKit throws), a transform matching on an aromatic atom, a change to a stereocentre's hydrogens (but for
// a protonated acyclic amine, whose tag RDKit drops), a radical written with a stereo tag, two largest fragments that tie.
// Held to genuine Boltz-2's standardize() string for string by smiles_standardise_test.cpp: 11,418 of 11,560 SMILES
// exactly, 139 refused by both, 3 refused by this port's SMILES reader alone, none wrong.

// This file is a port of three projects' code, and keeps their notices:
//   - Boltz's standardize() (boltz/data/parse/schema.py, Boltz 2.2.1), MIT;
//   - the ChEMBL structure pipeline's standardize_mol, exclude_flag and their rules (chembl_structure_pipeline 1.2.2), MIT;
//   - RDKit's MolStandardize (Uncharger, Normalizer, LargestFragmentChooser), its SMILES writer (SmilesWrite.cpp,
//     Canon.cpp) and the valence rules it relies on (Release 2026_03_6), BSD 3-Clause.
//
// Boltz - Copyright (c) 2024 Jeremy Wohlwend, Gabriele Corso, Saro Passaro
//
// Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
// documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
// rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
// persons to whom the Software is furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
// Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
// WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
// COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
// OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
//
// ChEMBL structure pipeline - Copyright (c) 2019 Greg Landrum
//
// Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
// documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
// rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
// persons to whom the Software is furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
// Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
// WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
// COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
// OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
//
// RDKit - BSD 3-Clause License
//
// Copyright (c) 2006-2015, Rational Discovery LLC, Greg Landrum, and Julie Penzotti and others
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// 1. Redistributions of source code must retain the above copyright notice, this
//    list of conditions and the following disclaimer.
//
// 2. Redistributions in binary form must reproduce the above copyright notice,
//    this list of conditions and the following disclaimer in the documentation
//    and/or other materials provided with the distribution.
//
// 3. Neither the name of the copyright holder nor the names of its
//    contributors may be used to endorse or promote products derived from
//    this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
// DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
// FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
// DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
// SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
// CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
// OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#include <array>
#include <functional>
#include "chem.h"

namespace lf::chem {
namespace standardise {
using namespace canon;

// ---------------------------------------------------------------- the periodic table's parts this needs
inline const std::string& symbolRef(int z) {   // RDKit's symbol, "Cl" (cached)
  static const std::vector<std::string> syms = [] {
    const auto& s = elementSymbols();
    std::vector<std::string> t(s.size());
    for (size_t k = 0; k < s.size(); ++k) {
      std::string out = s[k];
      for (size_t i = 1; i < out.size(); ++i) out[i] = (char)std::tolower((unsigned char)out[i]);
      t[k] = std::move(out);
    }
    return t;
  }();
  if (z < 1 || z > (int)syms.size()) throw std::runtime_error("standardise: no element " + std::to_string(z));
  return syms[z - 1];
}
inline std::string symbolOf(int z) { return symbolRef(z); }
// atomic_data.cpp's valence lists, Z 1..56; {-1} takes any valence
inline const std::vector<int>& valenceList(int z) {
  static const std::vector<std::vector<int>> v = {
      {-1}, {1}, {0}, {1, -1}, {2}, {3}, {4}, {3}, {2}, {1}, {0},                       // 0..10
      {1, -1}, {2, -1}, {3}, {4}, {3, 5}, {2, 4, 6}, {1}, {0}, {1, -1}, {2, -1},        // 11..20
      {-1}, {-1}, {-1}, {-1}, {-1}, {-1}, {-1}, {-1}, {-1}, {-1},                         // 21..30
      {3}, {4}, {3, 5}, {2, 4, 6}, {1}, {0}, {1, -1}, {2, -1},                            // 31..38
      {-1}, {-1}, {-1}, {-1}, {-1}, {-1}, {-1}, {-1}, {-1}, {-1},                         // 39..48
      {3}, {2, 4}, {3, 5}, {2, 4, 6}, {1, 3, 5}, {0, 2, 4, 6}, {1}, {2, -1}};             // 49..56
  if (z < 0 || z >= (int)v.size())
    throw std::runtime_error("standardise: element " + std::to_string(z) + " is past this port's valence table");
  return v[z];
}
inline bool isEarlyAtom(int z) {   // Atom.cpp: to the left of carbon
  static const std::array<uint8_t, 104> early = [] {
    std::array<uint8_t, 104> t{};
    for (int e : {3, 4, 5, 11, 12, 13, 19, 20, 21, 22, 30, 31, 32, 37, 38, 39, 40, 41, 48, 49, 50, 51,
                  55, 56, 57, 58, 59, 60, 61, 72, 73, 80, 81, 82, 83, 87, 88, 89, 90, 91, 92, 93}) t[e] = 1;
    return t;
  }();
  return z >= 104 || (z >= 0 && early[z] != 0);
}
inline bool isMetal(int z) {   // QueryOps makeMAtomQuery
  static const std::array<uint8_t, 87> nonMetals = [] {
    std::array<uint8_t, 87> t{};
    for (int e : {0, 1, 2, 5, 6, 7, 8, 9, 10, 14, 15, 16, 17, 18, 33, 34, 35, 36, 52, 53, 54, 85, 86}) t[e] = 1;
    return t;
  }();
  return z < 0 || z >= 87 || nonMetals[z] == 0;
}
// chembl_structure_pipeline/exclude_flag.py METAL_LIST
inline bool excludedMetal(int z) {
  static const std::array<uint8_t, 104> m = [] {
    std::array<uint8_t, 104> t{};
    for (int e : {21, 22, 23, 24, 25, 26, 27, 28, 29, 31, 39, 40, 41, 42, 43, 44, 45, 46, 48, 49, 50, 57,
                  72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 89, 58, 59, 60, 61, 62, 63, 64, 65,
                  66, 67, 68, 69, 70, 71, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 32, 51}) t[e] = 1;
    return t;
  }();
  return z >= 0 && z < 104 && m[z] != 0;
}

inline int ctz64(uint64_t x) noexcept {
#if defined(__GNUC__) || defined(__clang__)
  return __builtin_ctzll(x);
#else
  int n = 0;
  while ((x & 1ULL) == 0ULL) { x >>= 1; ++n; }
  return n;
#endif
}

// Flat zero-heap (for n,m <= 128) undirected adjacency over Graph.
struct RawAdj {
  int n = 0;
  int headBuf[128], degBuf[128];
  int nextBuf[256], toBuf[256], bondBuf[256];
  std::vector<int> headVec, degVec, nextVec, toVec, bondVec;
  int* head = headBuf;
  int* deg = degBuf;
  int* next = nextBuf;
  int* to = toBuf;
  int* bond = bondBuf;

  RawAdj(const RawAdj&) = delete;
  RawAdj& operator=(const RawAdj&) = delete;
  explicit RawAdj(const Graph& g) : n((int)g.atoms.size()) {
    const int e2 = (int)g.bonds.size() * 2;
    if (n > 128) { headVec.resize((size_t)n); degVec.resize((size_t)n); head = headVec.data(); deg = degVec.data(); }
    if (e2 > 256) {
      nextVec.resize((size_t)e2); toVec.resize((size_t)e2); bondVec.resize((size_t)e2);
      next = nextVec.data(); to = toVec.data(); bond = bondVec.data();
    }
    std::fill_n(head, n, -1);
    std::fill_n(deg, n, 0);
    int pos = 0;
    for (int k = 0; k < (int)g.bonds.size(); ++k) {
      const Bond& b = g.bonds[k];
      if (b.from < 0 || b.from >= n || b.to < 0 || b.to >= n)
        throw std::out_of_range("standardise: bond atom index out of range");
      to[pos] = b.to; bond[pos] = k; next[pos] = head[b.from]; head[b.from] = pos++; ++deg[b.from];
      to[pos] = b.from; bond[pos] = k; next[pos] = head[b.to]; head[b.to] = pos++; ++deg[b.to];
    }
  }
};

// ---------------------------------------------------------------- the molecule, as a Graph RDKit's view is read from
inline int hsOf(const Atom& a) { return a.hasHydrogens ? a.hydrogens : 0; }
inline void fillBondOrderSums(const Graph& g, double* sums) {
  const int n = (int)g.atoms.size();
  std::fill_n(sums, g.atoms.size(), 0.0);
  for (const auto& b : g.bonds) {
    if (b.from < 0 || b.from >= n || b.to < 0 || b.to >= n)
      throw std::out_of_range("standardise: bond atom index out of range");
    sums[b.from] += b.order;
    sums[b.to] += b.order;
  }
}
inline std::vector<double> bondOrderSums(const Graph& g) {
  const int n = (int)g.atoms.size();
  std::vector<double> sums(g.atoms.size(), 0.0);
  for (const auto& b : g.bonds) {
    if (b.from < 0 || b.from >= n || b.to < 0 || b.to >= n)
      throw std::out_of_range("standardise: bond atom index out of range");
    sums[b.from] += b.order;
    sums[b.to] += b.order;
  }
  return sums;
}
inline int kekuleValence(const Graph& g, int i) {
  double v = hsOf(g.atoms[i]);
  for (auto& b : g.bonds) if (b.from == i || b.to == i) v += b.order;
  return (int)std::lround(v);
}
// SanitizeMol's strict valence check (Atom.cpp calculateExplicitValence), over the Kekule orders
inline void checkValences(const Graph& g) {
  const int n = (int)g.atoms.size();
  double sumsBuf[128];
  std::vector<double> sumsVec;
  double* sums = sumsBuf;
  if (n > 128) { sumsVec.resize((size_t)n); sums = sumsVec.data(); }
  fillBondOrderSums(g, sums);
  for (int i = 0; i < n; ++i) {
    const Atom& a = g.atoms[i];
    double accum = (a.bracket ? hsOf(a) : 0) + sums[i];
    const auto& ovalens = valenceList(a.element);
    int effective = a.element;
    if (ovalens.size() > 1 || ovalens[0] != -1) effective = a.element - a.charge;
    if (effective < 0) throw std::runtime_error("Effective atomic number out of range");
    const auto& valens = valenceList(effective);
    int res = (int)std::round(accum + 0.1);
    int maxValence = valens.back(), offset = 0;
    bool hyper = (effective > 16 && (a.element == 15 || a.element == 16)) || (effective > 34 && (a.element == 33 || a.element == 34));
    if (hyper) { maxValence = ovalens.back(); offset -= a.charge; }
    if (a.element == 1 && a.charge == -1) maxValence = 2;
    if (maxValence >= 0 && ovalens.back() >= 0 && res + offset > maxValence)
      throw std::runtime_error("Explicit valence for atom # " + std::to_string(i) + " " + symbolOf(a.element) + ", " +
                               std::to_string(res) + ", is greater than permitted");
  }
}
// a bracketed atom whose valence its element, at its charge, does not take is a radical to RDKit (assignRadicals): it
// is written in brackets, [S], and is not a stereocentre - one written with a tag is refused, this port having no rule
// for which tags RDKit keeps on a radical
inline bool isRadicalWithValence(const Atom& a, int kval) {
  if (!a.bracket || valenceList(a.element)[0] == -1) return false;
  const auto& valens = valenceList(a.element - a.charge);
  if (valens[0] == -1) return false;
  return std::find(valens.begin(), valens.end(), kval) == valens.end();
}
inline bool isRadical(const Graph& g, int i) {
  return isRadicalWithValence(g.atoms[i], kekuleValence(g, i));
}
inline void refuseChiralRadicals(const Graph& g, const std::string& smiles) {
  bool any = false;
  for (const auto& a : g.atoms) if (a.chirality) { any = true; break; }
  if (!any) return;
  const std::vector<double> sums = bondOrderSums(g);
  for (int i = 0; i < (int)g.atoms.size(); ++i)
    if (g.atoms[i].chirality && isRadicalWithValence(g.atoms[i], (int)std::lround(hsOf(g.atoms[i]) + sums[i])))
      throw std::runtime_error("standardise: atom " + std::to_string(i) + " (" + symbolOf(g.atoms[i].element) + ") of \"" +
                               smiles + "\" is a radical with a stereo tag, which this port does not follow");
}
// an implicit-hydrogen atom's count after its charge or bonds changed (calculateImplicitValence, the plain case)
inline void refillImplicit(Graph& g, int i) {
  Atom& a = g.atoms[i];
  if (a.bracket) return;
  double ev = 0;
  for (auto& b : g.bonds) if (b.from == i || b.to == i) ev += b.order;
  int explicitValence = (int)std::lround(ev);
  const auto& valens = valenceList(a.element - a.charge);
  int h = 0;
  for (int v : valens) {
    if (v < 0) { h = 0; break; }
    if (v >= explicitValence) { h = v - explicitValence; break; }
  }
  a.hasHydrogens = true;
  a.hydrogens = h;
}

struct Working {
  Graph g;
  bool sanitized = false;   // a Normalizer transform has run, so bond types are AROMATIC; before it, kekulized with flags
  bool fresh = false;
  RMolecule m;              // RDKit's aromaticity over g
  std::vector<std::vector<Step>> nb;
  void refresh() {
    m = rdkitMolecule(g);
    nb = adjacency(g);
    fresh = true;
  }
  void ensureFresh() { if (!fresh) refresh(); }
  void markDirty() { fresh = false; }
  int kekuleValenceOf(int i) const {
    double v = hsOf(g.atoms[i]);
    for (const auto& s : nb[i]) v += s.order;
    return (int)std::lround(v);
  }
  int z(int i) const { return g.atoms[i].element; }
  int charge(int i) const { return g.atoms[i].charge; }
  int hs(int i) const { return hsOf(g.atoms[i]); }
  int degree(int i) const { return (int)nb[i].size(); }
  bool aromaticAtom(int i) const { return m.atoms[i].aromatic; }
  bool aromaticBond(int k) const { return m.bonds[m.rdOf[k]].aromatic; }
  bool aliphatic(int i, int element) const { return z(i) == element && !aromaticAtom(i); }
  int type(int k) const {   // the bond's RDKit type at this point of the pipeline
    if (sanitized && aromaticBond(k)) return AROMATIC;
    double o = g.bonds[k].order;
    return o == 1 ? SINGLE : o == 2 ? DOUBLE : o == 3 ? TRIPLE : 0;
  }
  bool singleOrAromatic(int k) const { int t = type(k); return t == SINGLE || t == AROMATIC; }   // a SMARTS bond left unwritten
};

inline std::vector<int> fragmentsOf(const Graph& g) {
  int n = (int)g.atoms.size();
  std::vector<int> parent(n);
  for (int i = 0; i < n; ++i) parent[i] = i;
  auto find = [&](int x) {
    int r = x;
    while (parent[r] != r) r = parent[r];
    while (parent[x] != r) { int nxt = parent[x]; parent[x] = r; x = nxt; }
    return r;
  };
  for (const auto& b : g.bonds) {
    int ra = find(b.from), rb = find(b.to);
    if (ra != rb) parent[rb] = ra;
  }
  std::vector<int> rootId(n, -1), comp(n);
  int next = 0;
  for (int i = 0; i < n; ++i) {
    int r = find(i);
    if (rootId[r] < 0) rootId[r] = next++;
    comp[i] = rootId[r];
  }
  return comp;
}
// the atoms of one fragment as a molecule of their own (getMolFrags): relative order kept, bonds and written orders remapped
inline Graph subGraph(const Graph& g, const std::vector<int>& atoms) {
  std::vector<int> at(g.atoms.size(), -1), bondAt(g.bonds.size(), -1);
  Graph s;
  for (int a : atoms) { at[a] = (int)s.atoms.size(); s.atoms.push_back(g.atoms[a]); }
  for (size_t k = 0; k < g.bonds.size(); ++k) {
    const Bond& b = g.bonds[k];
    if (at[b.from] < 0 || at[b.to] < 0) continue;
    bondAt[k] = (int)s.bonds.size();
    Bond c = b; c.from = at[b.from]; c.to = at[b.to];
    s.bonds.push_back(c);
  }
  for (int a : atoms) {
    std::vector<int> w;
    for (int e : g.writtenNeighbours[a]) w.push_back(e >= 0 ? bondAt[e] : e);
    s.writtenNeighbours.push_back(w);
  }
  s.components.assign(s.atoms.size(), 0);
  return s;
}
inline void removeBond(Graph& g, int k) {
  g.bonds.erase(g.bonds.begin() + k);
  for (auto& w : g.writtenNeighbours) {
    std::vector<int> kept;
    for (int e : w) { if (e == k) continue; kept.push_back(e > k ? e - 1 : e); }
    w = kept;
  }
}

// ---------------------------------------------------------------- normalize_mol
// the alkoxide split: [Li,Na,K;+0]-[#7,#8;+0] -> the bond removed, the metal +1 and its partner -1
inline void splitAlkoxides(Working& w) {
  bool hasAlkali = false;
  for (const auto& a : w.g.atoms) {
    if (a.charge == 0 && (a.element == 3 || a.element == 11 || a.element == 19)) { hasAlkali = true; break; }
  }
  if (!hasAlkali) return;
  w.ensureFresh();
  std::vector<std::pair<int, int>> pairs;
  for (size_t k = 0; k < w.g.bonds.size(); ++k) {
    const Bond& b = w.g.bonds[k];
    if (w.type((int)k) != SINGLE) continue;
    for (auto [metal, other] : {std::make_pair(b.from, b.to), std::make_pair(b.to, b.from)}) {
      int zm = w.z(metal), zo = w.z(other);
      if ((zm == 3 || zm == 11 || zm == 19) && w.charge(metal) == 0 && (zo == 7 || zo == 8) && w.charge(other) == 0)
        pairs.push_back({metal, other});
    }
  }
  for (auto [metal, other] : pairs) {
    int k = -1;
    for (size_t j = 0; j < w.g.bonds.size(); ++j)
      if ((w.g.bonds[j].from == metal && w.g.bonds[j].to == other) || (w.g.bonds[j].from == other && w.g.bonds[j].to == metal)) k = (int)j;
    if (k < 0) continue;
    if (w.g.atoms[metal].chirality || w.g.atoms[other].chirality)
      throw std::runtime_error("standardise: an alkoxide split at a stereocentre is not supported");
    removeBond(w.g, k);
    w.g.atoms[metal].charge = 1;
    w.g.atoms[other].charge = -1;
    refillImplicit(w.g, metal);
    refillImplicit(w.g, other);
    w.markDirty();
  }
}

// one Normalizer transform at one site; false when it matches nowhere. `noop` says it matched and changed nothing (the
// Normalizer still takes its sanitised product, and with it AROMATIC bond types).
struct Rule { const char* name; std::function<bool(Working&, bool&)> apply; };
inline int bondBetween(const Working& w, int a, int b) {
  for (auto& s : w.nb[a]) if (s.atom == b) return s.bond;
  return -1;
}
inline void refuseAromatic(const Working& w, std::initializer_list<int> atoms, const char* rule) {
  for (int a : atoms)
    if (w.aromaticAtom(a)) throw std::runtime_error(std::string("standardise: the transform '") + rule + "' on an aromatic atom is not supported");
}
inline std::vector<Rule> normalizerRules() {
  std::vector<Rule> r;
  // Nitro to N+(O-)=O  [N;X3:1](=[O:2])=[O:3]>>[*+1:1]([*-1:2])=[*:3]
  r.push_back({"Nitro to N+(O-)=O", [](Working& w, bool&) {
    for (int n = 0; n < (int)w.g.atoms.size(); ++n) {
      if (!w.aliphatic(n, 7) || w.degree(n) + w.hs(n) != 3) continue;
      std::vector<int> oxygens;
      for (auto& s : w.nb[n]) if (w.aliphatic(s.atom, 8) && w.type(s.bond) == DOUBLE) oxygens.push_back(s.bond);
      if (oxygens.size() < 2) continue;
      w.g.atoms[n].charge = 1;
      int o = w.g.bonds[oxygens[0]].from == n ? w.g.bonds[oxygens[0]].to : w.g.bonds[oxygens[0]].from;
      w.g.atoms[o].charge = -1;
      w.g.bonds[oxygens[0]].order = 1;
      refillImplicit(w.g, n); refillImplicit(w.g, o);
      return true;
    }
    return false;
  }});
  // Diazonium N  [*:1]-[N;X2:2]#[N;X1:3]>>[*:1]-[*+1:2]#[*:3]
  r.push_back({"Diazonium N", [](Working& w, bool& noop) {
    for (int n = 0; n < (int)w.g.atoms.size(); ++n) {
      if (!w.aliphatic(n, 7) || w.degree(n) + w.hs(n) != 2) continue;
      bool single = false, triple = false;
      for (auto& s : w.nb[n]) {
        if (w.type(s.bond) == SINGLE) single = true;
        if (w.type(s.bond) == TRIPLE && w.aliphatic(s.atom, 7) && w.degree(s.atom) + w.hs(s.atom) == 1) triple = true;
      }
      if (!single || !triple) continue;
      if (w.charge(n) == 1) { noop = true; return true; }
      throw std::runtime_error("standardise: an uncharged diazonium is not supported");
    }
    return false;
  }});
  // Quaternary N  [N;X4;v4;+0:1]>>[*+1:1]  and  Trivalent O  [*:1]=[O;X2;v3;+0:2]-[#6:3]: both over-valent, refused by
  // the sanitisation before them; checked so that a change to that order cannot pass silently
  r.push_back({"Quaternary N", [](Working& w, bool&) {
    for (int n = 0; n < (int)w.g.atoms.size(); ++n)
      if (w.aliphatic(n, 7) && w.charge(n) == 0 && w.degree(n) + w.hs(n) == 4 && w.kekuleValenceOf(n) == 4)
        throw std::runtime_error("standardise: a neutral four-valent nitrogen reached the Normalizer");
    return false;
  }});
  r.push_back({"Trivalent O", [](Working& w, bool&) {
    for (int o = 0; o < (int)w.g.atoms.size(); ++o)
      if (w.aliphatic(o, 8) && w.charge(o) == 0 && w.kekuleValenceOf(o) == 3)
        throw std::runtime_error("standardise: a neutral three-valent oxygen reached the Normalizer");
    return false;
  }});
  // Sulfoxide to -S+(O-)  [!O:1][S+0;D3:2](=[O:3])[!O:4]  and the 2nd, [SH1+1;D3]
  for (int variant = 0; variant < 2; ++variant) {
    r.push_back({variant ? "Sulfoxide to -S+(O-) 2" : "Sulfoxide to -S+(O-)", [variant](Working& w, bool&) {
      for (int s = 0; s < (int)w.g.atoms.size(); ++s) {
        if (!w.aliphatic(s, 16) || w.degree(s) != 3) continue;
        if (variant == 0 ? w.charge(s) != 0 : (w.charge(s) != 1 || w.hs(s) != 1)) continue;
        int oxo = -1, others = 0;
        for (auto& st : w.nb[s]) {
          if (oxo < 0 && w.type(st.bond) == DOUBLE && w.aliphatic(st.atom, 8)) { oxo = st.bond; continue; }
          if (w.singleOrAromatic(st.bond) && !w.aliphatic(st.atom, 8)) ++others;
        }
        if (oxo < 0 || others != 2) continue;
        int o = w.g.bonds[oxo].from == s ? w.g.bonds[oxo].to : w.g.bonds[oxo].from;
        w.g.atoms[s].charge = 1;
        w.g.atoms[o].charge = -1;
        w.g.bonds[oxo].order = 1;
        refillImplicit(w.g, s); refillImplicit(w.g, o);
        return true;
      }
      return false;
    }});
  }
  // Trivalent S  [O:1]=[S;D2;+0:2]-[#6:3]>>[*:1]=[*+1:2]-[*:3]
  r.push_back({"Trivalent S", [](Working& w, bool&) {
    for (int s = 0; s < (int)w.g.atoms.size(); ++s) {
      if (!w.aliphatic(s, 16) || w.charge(s) != 0 || w.degree(s) != 2) continue;
      bool oxo = false, carbon = false;
      for (auto& st : w.nb[s]) {
        if (w.type(st.bond) == DOUBLE && w.aliphatic(st.atom, 8)) oxo = true;
        else if (w.type(st.bond) == SINGLE && w.z(st.atom) == 6) carbon = true;
      }
      if (!oxo || !carbon) continue;
      w.g.atoms[s].charge = 1;
      refillImplicit(w.g, s);
      return true;
    }
    return false;
  }});
  // Bad amide tautomer1/2  [C:1]([OH1;D1:2])=;!@[NH1:3]>>[C:1](=[OH0:2])-[NH2:3]  (and [NH0] -> [NH1])
  for (int variant = 0; variant < 2; ++variant) {
    r.push_back({variant ? "Bad amide tautomer2" : "Bad amide tautomer1", [variant](Working& w, bool&) {
      for (size_t k = 0; k < w.g.bonds.size(); ++k) {
        if (w.type((int)k) != DOUBLE || w.g.bonds[k].ring || w.m.bondRingCount[w.m.rdOf[k]] > 0) continue;
        for (auto [c, n] : {std::make_pair(w.g.bonds[k].from, w.g.bonds[k].to), std::make_pair(w.g.bonds[k].to, w.g.bonds[k].from)}) {
          if (!w.aliphatic(c, 6) || !w.aliphatic(n, 7) || w.hs(n) != (variant ? 0 : 1)) continue;
          int ok = -1;
          for (auto& st : w.nb[c])
            if (st.bond != (int)k && w.singleOrAromatic(st.bond) && w.aliphatic(st.atom, 8) && w.hs(st.atom) == 1 && w.degree(st.atom) == 1) ok = st.bond;
          if (ok < 0) continue;
          int o = w.g.bonds[ok].from == c ? w.g.bonds[ok].to : w.g.bonds[ok].from;
          if (w.g.atoms[n].chirality || w.g.atoms[c].chirality) throw std::runtime_error("standardise: a tautomer change at a stereocentre is not supported");
          w.g.bonds[ok].order = 2;
          w.g.bonds[k].order = 1;
          w.g.atoms[o].hydrogens = 0; w.g.atoms[o].hasHydrogens = true;
          w.g.atoms[n].hydrogens = variant ? 1 : 2; w.g.atoms[n].hasHydrogens = true;
          return true;
        }
      }
      return false;
    }});
  }
  // Halogen with no neighbors  [F,Cl,Br,I;X0;+0:1]>>[*-1:1]
  r.push_back({"Halogen with no neighbors", [](Working& w, bool&) {
    for (int i = 0; i < (int)w.g.atoms.size(); ++i) {
      int zz = w.z(i);
      if ((zz == 9 || zz == 17 || zz == 35 || zz == 53) && w.charge(i) == 0 && w.degree(i) + w.hs(i) == 0) {
        w.g.atoms[i].charge = -1;
        return true;
      }
    }
    return false;
  }});
  // Odd pyridine/pyridazine oxide structure  [C,N;-;D2,D3:1]-[N+2;D3:2]-[O-;D1:3]>>[*-0:1]=[*+1:2]-[*-:3]
  r.push_back({"Odd pyridine/pyridazine oxide structure", [](Working& w, bool&) {
    for (int n = 0; n < (int)w.g.atoms.size(); ++n) {
      if (!w.aliphatic(n, 7) || w.charge(n) != 2 || w.degree(n) != 3) continue;
      int a = -1, ab = -1, o = -1;
      for (auto& st : w.nb[n]) {
        if (w.type(st.bond) != SINGLE) continue;
        if (o < 0 && w.aliphatic(st.atom, 8) && w.charge(st.atom) == -1 && w.degree(st.atom) == 1) { o = st.atom; continue; }
        if (a < 0 && (w.aliphatic(st.atom, 6) || w.aliphatic(st.atom, 7)) && w.charge(st.atom) == -1 &&
            (w.degree(st.atom) == 2 || w.degree(st.atom) == 3)) { a = st.atom; ab = st.bond; }
      }
      if (a < 0 || o < 0) continue;
      w.g.atoms[a].charge = 0;
      w.g.atoms[n].charge = 1;
      w.g.bonds[ab].order = 2;
      refillImplicit(w.g, a);
      return true;
    }
    return false;
  }});
  // Odd azide  [*:1][N-:2][N+:3]#[N:4]>>[*:1][N+0:2]=[N+:3]=[N-:4]
  r.push_back({"Odd azide", [](Working& w, bool&) {
    for (int n2 = 0; n2 < (int)w.g.atoms.size(); ++n2) {
      if (!w.aliphatic(n2, 7) || w.charge(n2) != -1) continue;
      for (auto& st : w.nb[n2]) {
        int n3 = st.atom;
        if (!w.singleOrAromatic(st.bond) || !w.aliphatic(n3, 7) || w.charge(n3) != 1) continue;
        int t = -1, n4 = -1;
        for (auto& s3 : w.nb[n3]) if (w.type(s3.bond) == TRIPLE && w.aliphatic(s3.atom, 7)) { t = s3.bond; n4 = s3.atom; }
        bool other = false;
        for (auto& s2 : w.nb[n2]) if (s2.atom != n3 && w.singleOrAromatic(s2.bond)) other = true;
        if (t < 0 || !other) continue;
        w.g.atoms[n2].charge = 0;
        w.g.atoms[n4].charge = -1;
        w.g.bonds[st.bond].order = 2;
        w.g.bonds[t].order = 2;
        refillImplicit(w.g, n2); refillImplicit(w.g, n4);
        return true;
      }
    }
    return false;
  }});
  return r;
}

// a transform's product is RDKit's reaction product, which keeps the atoms' chiral tags and not the bonds' directions:
// an E/Z double bond written with / and \ is plain after any transform fires, anywhere in the molecule
inline void dropBondDirections(Working& w) {
  for (auto& b : w.g.bonds) b.direction = 0;
}
// RDKit holds each atom's tag relative to its own bond list, and a transform leaves that tag where it was; this graph
// holds the tag as WRITTEN, which RDKit reads through a rule that depends on the atom's saturation (a three-coordinate
// centre opening a ring is inverted only when saturated). So after a transform the written tag of any atom whose
// reading changed is flipped back to the same RDKit tag: C[S@@]1=O charge-separated is C[S@+]1[O-].
inline std::vector<int> rdkitTagsFromWorking(const Working& w) {
  const Graph& g = w.g;
  const RMolecule& m = w.m;
  const int n = (int)g.atoms.size();
  std::vector<int> t(n, CHI_UNSPECIFIED);
  std::vector<int> written, ref;
  for (int index = 0; index < n; ++index) {
    const Atom& atom = g.atoms[index];
    if (atom.chirality != 1 && atom.chirality != 2) continue;
    written.clear();
    if (!writtenNeighbourOrder(g, w.nb, index, written)) continue;
    int hydrogens = 0;
    for (int e : written) if (e == -1) ++hydrogens;
    if (hydrogens != m.atoms[index].hs || hydrogens > 1) continue;
    ref.clear();
    for (int b : m.atomBonds[index]) ref.push_back(m.other(b, index));
    if (hydrogens == 1) ref.push_back(-1);
    if (ref.size() != written.size() || ref.size() < 3) continue;
    int swaps = countSwaps(ref, written);
    int degree = 0, merged = 0, closures = 0;
    bool unsaturated = false;
    for (int e : g.writtenNeighbours[index]) {
      if (e == -2) { ++degree; ++merged; continue; }
      if (e < 0) continue;
      ++degree;
      if (g.bonds[e].ring) ++closures;
      if (g.bonds[e].order > 1 || g.bonds[e].aromatic) unsaturated = true;
    }
    int bracketHs = (atom.hasHydrogens ? atom.hydrogens : 0) - merged;
    if (degree == 2 && bracketHs == 1 && (atom.element == 15 || atom.element == 33) && written[1] == -1) ++swaps;
    if (degree == 3 && bracketHs != 1 && closures == 1 && !unsaturated) ++swaps;
    int tag = atom.chirality == 1 ? CHI_CCW : CHI_CW;
    if (swaps % 2) tag = tag == CHI_CCW ? CHI_CW : CHI_CCW;
    t[index] = tag;
  }
  return t;
}
inline std::vector<int> rdkitTags(const Graph& g) {
  View v = rdkitViewOfGraph(g, nullptr, false, false);
  std::vector<int> t(g.atoms.size());
  for (size_t i = 0; i < t.size(); ++i) t[i] = v.m.atoms[i].tag;
  return t;
}
inline void restoreRdkitTags(Graph& g, const std::vector<int>& before) {
  std::vector<int> now = rdkitTags(g);
  for (size_t i = 0; i < now.size(); ++i)
    if (now[i] != before[i]) {
      if (!g.atoms[i].chirality || now[i] == CHI_UNSPECIFIED || before[i] == CHI_UNSPECIFIED)
        throw std::runtime_error("standardise: a transform made or removed a stereocentre");
      g.atoms[i].chirality = 3 - g.atoms[i].chirality;
    }
}
// Necessary-condition pre-filter across all 10 ChEMBL Normalizer transforms:
// uses only raw element, charge, degree, and Kekule bond orders (zero ring/aromaticity perception).
inline bool mayMatchNormalizer(const Graph& g) {
  const int n = (int)g.atoms.size();
  int degBuf[128];
  double boBuf[128];
  uint8_t dblOBuf[128], oh1Buf[128];
  std::vector<int> degVec;
  std::vector<double> boVec;
  std::vector<uint8_t> dblOVec, oh1Vec;
  int* deg = degBuf;
  double* boSum = boBuf;
  uint8_t* hasDblO = dblOBuf;
  uint8_t* hasOH1 = oh1Buf;
  if (n > 128) {
    degVec.resize((size_t)n); boVec.resize((size_t)n);
    dblOVec.resize((size_t)n); oh1Vec.resize((size_t)n);
    deg = degVec.data(); boSum = boVec.data();
    hasDblO = dblOVec.data(); hasOH1 = oh1Vec.data();
  }
  std::fill_n(deg, n, 0);
  std::fill_n(boSum, n, 0.0);
  std::fill_n(hasDblO, n, (uint8_t)0);
  std::fill_n(hasOH1, n, (uint8_t)0);
  for (const auto& b : g.bonds) {
    ++deg[b.from]; ++deg[b.to];
    boSum[b.from] += b.order; boSum[b.to] += b.order;
  }
  for (const auto& b : g.bonds) {
    const Atom& a = g.atoms[b.from];
    const Atom& c = g.atoms[b.to];
    if (b.order == 2) {
      if (c.element == 8) ++hasDblO[b.from];
      if (a.element == 8) ++hasDblO[b.to];
    } else if (b.order == 3) {
      // Diazonium N or Odd azide: N#N
      if (a.element == 7 && c.element == 7) return true;
    } else if (b.order == 1) {
      if (a.element == 6 && c.element == 8 && deg[b.to] == 1 && hsOf(c) == 1) hasOH1[b.from] = 1;
      if (c.element == 6 && a.element == 8 && deg[b.from] == 1 && hsOf(a) == 1) hasOH1[b.to] = 1;
    }
  }
  for (const auto& b : g.bonds) {
    if (b.order == 2 && !b.ring) {
      const Atom& a = g.atoms[b.from];
      const Atom& c = g.atoms[b.to];
      if (a.element == 6 && c.element == 7 && (hsOf(c) == 0 || hsOf(c) == 1) && hasOH1[b.from]) return true;
      if (c.element == 6 && a.element == 7 && (hsOf(a) == 0 || hsOf(a) == 1) && hasOH1[b.to]) return true;
    }
  }
  for (int i = 0; i < n; ++i) {
    const Atom& a = g.atoms[i];
    const int z = a.element, ch = a.charge, d = deg[i], h = hsOf(a);
    if (z == 7) {
      if (d + h == 3 && hasDblO[i] >= 2) return true;                                  // Nitro
      if (ch == 0 && d + h == 4 && (int)std::lround(h + boSum[i]) == 4) return true;   // Quaternary N
      if (ch == 2 && d == 3) return true;                                              // Odd pyridine oxide
    } else if (z == 8) {
      if (ch == 0 && (int)std::lround(h + boSum[i]) == 3) return true;                 // Trivalent O
    } else if (z == 16) {
      if (hasDblO[i] >= 1) {
        if (d == 3 && (ch == 0 || (ch == 1 && h == 1))) return true;                   // Sulfoxide 1/2
        if (d == 2 && ch == 0) return true;                                            // Trivalent S
      }
    } else if (z == 9 || z == 17 || z == 35 || z == 53) {
      if (ch == 0 && d + h == 0) return true;                                          // Halogen with no neighbors
    }
  }
  return false;
}
inline void normalize(Working& w) {
  if (!mayMatchNormalizer(w.g)) return;
  static const std::vector<Rule> rules = normalizerRules();
  bool hasChiral = false;
  for (const auto& a : w.g.atoms) if (a.chirality) { hasChiral = true; break; }
  std::set<std::string> noops;
  std::vector<int> tags;
  bool tagsFresh = false;
  for (int restart = 0; restart < 200; ++restart) {   // MAX_RESTARTS
    bool applied = false;
    w.ensureFresh();
    if (hasChiral && !tagsFresh) { tags = rdkitTagsFromWorking(w); tagsFresh = true; }
    for (const auto& rule : rules) {
      bool noop = false;
      if (!rule.apply(w, noop)) continue;
      if (hasChiral) restoreRdkitTags(w.g, tags);
      if (noop) {
        if (noops.count(rule.name)) continue;
        noops.insert(rule.name);
        w.sanitized = true;
        dropBondDirections(w);
        w.markDirty();
        tagsFresh = false;
        applied = true;
        break;
      }
      w.markDirty();
      tagsFresh = false;
      // applyTransform: the rule again until it matches nowhere, at most twenty sites
      int sites = 1;
      for (;;) {
        w.refresh();
        if (hasChiral) tags = rdkitTagsFromWorking(w);
        bool again = false;
        if (!rule.apply(w, again) || again) break;
        if (hasChiral) restoreRdkitTags(w.g, tags);
        w.markDirty();
        if (++sites > 20) throw std::runtime_error(std::string("standardise: '") + rule.name + "' at more than twenty sites");
      }
      w.sanitized = true;
      dropBondDirections(w);
      w.markDirty();
      applied = true;
      break;
    }
    if (!applied) return;
  }
}

// Iterative O(V+E) bridge finder: inRing[v] is 1 iff atom v lies on at least one cycle.
// Any atom with inRing[v] == 0 cannot be aromatic in RDKit and has no aromatic incident bonds.
inline void computeAtomsInRing(const RawAdj& adj, uint8_t* inRing) {
  const int n = adj.n;
  std::fill_n(inRing, n, (uint8_t)0);
  int tinBuf[128], lowBuf[128];
  std::vector<int> tinVec, lowVec;
  int* tin = tinBuf;
  int* low = lowBuf;
  if (n > 128) { tinVec.resize((size_t)n); lowVec.resize((size_t)n); tin = tinVec.data(); low = lowVec.data(); }
  std::fill_n(tin, n, 0);
  std::fill_n(low, n, 0);
  struct DfsFrame { int u, pEdge, ei; };
  DfsFrame stkBuf[128];
  std::vector<DfsFrame> stkVec;
  DfsFrame* stk = stkBuf;
  if (n > 128) { stkVec.resize((size_t)n); stk = stkVec.data(); }
  int top = 0;
  int timer = 0;
  for (int start = 0; start < n; ++start) {
    if (tin[start] || adj.deg[start] < 2) continue;
    tin[start] = low[start] = ++timer;
    stk[top++] = {start, -1, adj.head[start]};
    while (top > 0) {
      DfsFrame& f = stk[top - 1];
      if (f.ei < 0) {
        const int u = f.u, pEdge = f.pEdge;
        --top;
        if (top > 0) {
          const int p = stk[top - 1].u;
          if (low[u] < low[p]) low[p] = low[u];
          if (low[u] <= tin[p] && pEdge >= 0) { inRing[u] = 1; inRing[p] = 1; }
        }
        continue;
      }
      const int ei = f.ei;
      f.ei = adj.next[ei];
      if (adj.bond[ei] == f.pEdge) continue;
      const int v = adj.to[ei];
      if (!tin[v]) {
        tin[v] = low[v] = ++timer;
        stk[top++] = {v, adj.bond[ei], adj.head[v]};
      } else {
        if (tin[v] < low[f.u]) low[f.u] = tin[v];
        inRing[f.u] = 1;
        inRing[v] = 1;
      }
    }
  }
}

// ---------------------------------------------------------------- uncharge_mol (MolStandardize/Charge.cpp Uncharger)
inline void uncharge(Working& w) {
  bool anyCharged = false, anyNeg = false;
  for (const auto& a : w.g.atoms) {
    if (a.charge != 0) { anyCharged = true; if (a.charge == -1) anyNeg = true; }
  }
  if (!anyCharged) return;
  const int n = (int)w.g.atoms.size();
  // Fast path: when w is not yet fresh, avoid expensive rdkitMolecule() (ring/aromaticity perception)
  // if no atom whose aromaticity uncharge queries lies on a cycle.
  if (!w.fresh) {
    RawAdj rawAdj(w.g);
    uint8_t inRingBuf[128];
    std::vector<uint8_t> inRingVec;
    uint8_t* inRing = inRingBuf;
    if (n > 128) { inRingVec.resize((size_t)n); inRing = inRingVec.data(); }
    if (anyNeg) computeAtomsInRing(rawAdj, inRing);
    else std::fill_n(inRing, n, (uint8_t)0);
    bool inRingComputed = anyNeg;
    bool needPerception = false;
    auto zOf = [&](int i) { return w.g.atoms[i].element; };
    auto chOf = [&](int i) { return w.g.atoms[i].charge; };
    auto rawType = [&](int k) {
      double o = w.g.bonds[k].order;
      return o == 1 ? SINGLE : o == 2 ? DOUBLE : o == 3 ? TRIPLE : 0;
    };
    auto rawSingle = [&](int k) { return rawType(k) == SINGLE; };
    if (anyNeg) {
      for (int i = 0; i < n && !needPerception; ++i) {
        const int c = chOf(i), zi = zOf(i);
        if (c != -1) continue;
        if (zi == 7 && w.sanitized && inRing[i]) { needPerception = true; break; }
        if (zi == 8 || zi == 16) {
          if (inRing[i]) { needPerception = true; break; }
          for (int ei = rawAdj.head[i]; ei >= 0; ei = rawAdj.next[ei]) {
            const int x = rawAdj.to[ei], zx = zOf(x);
            if (zx == 6 || zx == 16 || zx == 7 || zx == 15 || (zi == 8 && (zx == 17 || zx == 35 || zx == 53))) {
              if (inRing[x]) { needPerception = true; break; }
              for (int ej = rawAdj.head[x]; ej >= 0; ej = rawAdj.next[ej]) {
                const int xt = rawAdj.to[ej];
                if (xt == i) continue;
                const int zt = zOf(xt);
                if ((zt == 8 || zt == 16) && inRing[xt]) { needPerception = true; break; }
              }
              if (needPerception) break;
            }
          }
        }
      }
    }
    if (!needPerception) {
      auto negNbr = [&](int i) {
        int c = 0;
        for (int ei = rawAdj.head[i]; ei >= 0; ei = rawAdj.next[ei]) if (chOf(rawAdj.to[ei]) == -1) ++c;
        return c;
      };
      auto posNbr = [&](int i) {
        for (int ei = rawAdj.head[i]; ei >= 0; ei = rawAdj.next[ei]) {
          const int fc = chOf(rawAdj.to[ei]);
          if (fc >= 1 && fc <= 4) return true;
        }
        return false;
      };
      auto os = [&](int a) { int za = zOf(a); return za == 8 || za == 16; };
      int pBuf[16], qBuf[16], negBuf[16], acidBuf[16];
      int nP = 0, nQ = 0, nNeg = 0, nAcid = 0;
      std::vector<int> pEx, qEx, negEx, acidEx;
      auto push = [](int v, int* buf, int& cnt, std::vector<int>& ex) {
        if (cnt < 16) buf[cnt++] = v;
        else ex.push_back(v);
      };
      for (int i = 0; i < n; ++i) {
        const int c = chOf(i);
        if (c == 0) continue;
        const bool positive = c >= 1 && c <= 4;
        if (positive) {
          const int nn = negNbr(i);
          if (hsOf(w.g.atoms[i]) > 0 && (nn == 0 || nn >= 2)) push(i, pBuf, nP, pEx);
          if (hsOf(w.g.atoms[i]) == 0 && nn == 0) push(i, qBuf, nQ, qEx);
          continue;
        }
        if (c != -1) continue;
        if (!posNbr(i)) push(i, negBuf, nNeg, negEx);
        bool isAcid = false;
        if (os(i)) {
          for (int ei = rawAdj.head[i]; ei >= 0; ei = rawAdj.next[ei]) {
            const int x = rawAdj.to[ei], zx = zOf(x), sb = rawAdj.bond[ei];
            if (rawSingle(sb) && (zx == 6 || zx == 16) && chOf(x) == 0) {
              for (int ej = rawAdj.head[x]; ej >= 0; ej = rawAdj.next[ej]) {
                const int xt = rawAdj.to[ej];
                if (xt != i && rawType(rawAdj.bond[ej]) == DOUBLE && os(xt)) isAcid = true;
              }
            }
            if (rawSingle(sb) && (zx == 7 || zx == 15) && chOf(x) == 1) {
              bool dbl = false, other = false;
              for (int ej = rawAdj.head[x]; ej >= 0; ej = rawAdj.next[ej]) {
                const int xt = rawAdj.to[ej], tb = rawAdj.bond[ej];
                if (xt == i) continue;
                if (rawType(tb) == DOUBLE && os(xt)) dbl = true;
                else if (rawSingle(tb) && os(xt) && chOf(xt) == -1) other = true;
              }
              if (dbl && other) isAcid = true;
            }
          }
        }
        if (zOf(i) == 8) {
          for (int ei = rawAdj.head[i]; ei >= 0; ei = rawAdj.next[ei]) {
            const int x = rawAdj.to[ei], zx = zOf(x), sb = rawAdj.bond[ei];
            if (!rawSingle(sb) || !(zx == 17 || zx == 35 || zx == 53) || chOf(x) < 1 || chOf(x) > 3) continue;
            for (int ej = rawAdj.head[x]; ej >= 0; ej = rawAdj.next[ej]) {
              const int xt = rawAdj.to[ej];
              if (xt != i && rawSingle(rawAdj.bond[ej]) && zOf(xt) == 8 && chOf(xt) == -1) isAcid = true;
            }
          }
        }
        if (isAcid) push(i, acidBuf, nAcid, acidEx);
      }
      auto canRemovePos = [&](int i) {
        bool carbonOrEarly = zOf(i) == 6 || isEarlyAtom(zOf(i));
        if (!carbonOrEarly && hsOf(w.g.atoms[i]) == 0) return 0;
        return carbonOrEarly ? 1 : -1;
      };
      auto hDeltaNeg = [&](int i) {
        bool early = isEarlyAtom(zOf(i));
        if (early && hsOf(w.g.atoms[i]) == 0) return 0;
        return early ? -1 : 1;
      };
      auto forEach = [](int* buf, int cnt, const std::vector<int>& ex, auto&& fn) {
        for (int i = 0; i < cnt; ++i) fn(buf[i]);
        for (int v : ex) fn(v);
      };
      int qMatched = 0;
      forEach(qBuf, nQ, qEx, [&](int i) { qMatched += chOf(i); });
      forEach(pBuf, nP, pEx, [&](int i) { if (!canRemovePos(i)) qMatched += chOf(i); });
      const int totalNeg = nNeg + (int)negEx.size();
      const int totalAcid = nAcid + (int)acidEx.size();
      const bool needsRank = qMatched > 0 && (totalNeg > 0 || totalAcid > 0);
      bool multiPosAcidNbr = false;
      forEach(acidBuf, nAcid, acidEx, [&](int idx) {
        int pc = 0;
        for (int ei = rawAdj.head[idx]; ei >= 0; ei = rawAdj.next[ei]) if (chOf(rawAdj.to[ei]) > 0) ++pc;
        if (pc >= 2) multiPosAcidNbr = true;
      });
      if (!needsRank && !multiPosAcidNbr) {
        uint8_t isAcidBuf[128];
        int skipBuf[128];
        std::vector<uint8_t> isAcidVec;
        std::vector<int> skipVec;
        uint8_t* isAcidAtom = isAcidBuf;
        int* skip = skipBuf;
        if (n > 128) {
          isAcidVec.resize((size_t)n); skipVec.resize((size_t)n);
          isAcidAtom = isAcidVec.data(); skip = skipVec.data();
        }
        std::fill_n(isAcidAtom, n, (uint8_t)0);
        std::fill_n(skip, n, 0);
        forEach(acidBuf, nAcid, acidEx, [&](int i) { isAcidAtom[i] = 1; });
        int negAtomsBuf[16];
        int nNegAtoms = 0;
        std::vector<int> negAtomsEx;
        forEach(negBuf, nNeg, negEx, [&](int i) { if (!isAcidAtom[i]) push(i, negAtomsBuf, nNegAtoms, negAtomsEx); });
        forEach(acidBuf, nAcid, acidEx, [&](int idx) {
          for (int ei = rawAdj.head[idx]; ei >= 0; ei = rawAdj.next[ei]) {
            const int nbr = rawAdj.to[ei], fc = chOf(nbr);
            if (fc > 0) {
              if (skip[nbr] < fc) { skip[nbr] += 1; skip[idx] = 1; }
              break;
            }
          }
        });
        forEach(acidBuf, nAcid, acidEx, [&](int i) { if (!skip[i]) push(i, negAtomsBuf, nNegAtoms, negAtomsEx); });
        auto setHsFast = [&](int i, int h) {
          if (w.g.atoms[i].chirality && h != hsOf(w.g.atoms[i])) {
            if (!inRingComputed) { computeAtomsInRing(rawAdj, inRing); inRingComputed = true; }
            if (zOf(i) == 7 && h == 0 && rawAdj.deg[i] == 3 && !inRing[i]) w.g.atoms[i].chirality = 0;
            else throw std::runtime_error("standardise: uncharging a stereocentre changes its hydrogens, which this port does not follow");
          }
          w.g.atoms[i].hydrogens = h; w.g.atoms[i].hasHydrogens = true; w.g.atoms[i].bracket = true;
        };
        bool changed = false;
        int surplus = (nNegAtoms + (int)negAtomsEx.size()) - qMatched;
        // Intentional `surplus != 0` (including negative surplus when 0 < negAtoms < qMatched):
        // matches RDKit Charge.cpp (`unsigned int neg_surplus`) and genuine Boltz-2 standardize()
        // on multi-[n+] / single-phosphate flavins in fixtures/boltz2_standardise.tsv.gz.
        if (surplus) {
          forEach(negAtomsBuf, nNegAtoms, negAtomsEx, [&](int i) {
            if (!surplus) return;
            int d = hDeltaNeg(i);
            if (d != 0) {
              setHsFast(i, hsOf(w.g.atoms[i]) + d);
              w.g.atoms[i].charge += 1;
              changed = true;
              --surplus;
            }
          });
        }
        int net = 0;
        for (const auto& a : w.g.atoms) net += a.charge;
        if (net > 0) {
          forEach(pBuf, nP, pEx, [&](int i) {
            while (chOf(i) > 0 && net > 0) {
              int d = canRemovePos(i);
              if (!d) break;
              setHsFast(i, hsOf(w.g.atoms[i]) + d);
              w.g.atoms[i].charge -= 1;
              changed = true;
              --net;
            }
          });
        }
        if (changed) w.markDirty();
        return;
      }
    }
  }
  w.ensureFresh();
  auto negNbr = [&](int i) { int c = 0; for (auto& s : w.nb[i]) if (w.charge(s.atom) == -1) ++c; return c; };
  auto posNbr = [&](int i) { for (auto& s : w.nb[i]) if (w.charge(s.atom) >= 1 && w.charge(s.atom) <= 4) return true; return false; };
  std::vector<int> p, q, neg, acid;
  for (int i = 0; i < n; ++i) {
    int c = w.charge(i);
    bool positive = c >= 1 && c <= 4;
    if (positive && w.hs(i) > 0 && (negNbr(i) == 0 || negNbr(i) >= 2)) p.push_back(i);
    if (positive && w.hs(i) == 0 && negNbr(i) == 0) q.push_back(i);
    if (c == -1 && !posNbr(i)) neg.push_back(i);
    // neg_acid
    bool isAcid = false;
    auto os = [&](int a) { return w.aliphatic(a, 8) || w.aliphatic(a, 16); };
    if (c == -1 && os(i)) {
      for (auto& s : w.nb[i]) {
        int x = s.atom;
        if (w.singleOrAromatic(s.bond) && (w.aliphatic(x, 6) || w.aliphatic(x, 16)) && w.charge(x) == 0)
          for (auto& t : w.nb[x]) if (t.atom != i && w.type(t.bond) == DOUBLE && os(t.atom)) isAcid = true;
        if (w.singleOrAromatic(s.bond) && (w.aliphatic(x, 7) || w.aliphatic(x, 15)) && w.charge(x) == 1) {
          bool dbl = false, other = false;
          for (auto& t : w.nb[x]) {
            if (t.atom == i) continue;
            if (w.type(t.bond) == DOUBLE && os(t.atom)) dbl = true;
            else if (w.singleOrAromatic(t.bond) && os(t.atom) && w.charge(t.atom) == -1) other = true;
          }
          if (dbl && other) isAcid = true;
        }
      }
    }
    if (c == -1 && w.aliphatic(i, 8)) {
      for (auto& s : w.nb[i]) {
        int x = s.atom, zx = w.z(x);
        if (!w.singleOrAromatic(s.bond) || w.aromaticAtom(x) || !(zx == 17 || zx == 35 || zx == 53) || w.charge(x) < 1 || w.charge(x) > 3) continue;
        for (auto& t : w.nb[x]) if (t.atom != i && w.singleOrAromatic(t.bond) && w.aliphatic(t.atom, 8) && w.charge(t.atom) == -1) isAcid = true;
      }
    }
    if (c == -1 && w.z(i) == 7 && w.aromaticAtom(i) && w.sanitized) {   // $([n-]1nnnc1),$([n-]1ncnn1) (needs AROMATIC bonds)
      for (size_t r = 0; r < w.m.rings.size(); ++r) {
        const auto& ring = w.m.rings[r];
        if (ring.size() != 5) continue;
        auto at = std::find(ring.begin(), ring.end(), i);
        if (at == ring.end()) continue;
        bool allAromatic = true;
        for (int b : w.m.bondRings[r]) if (!w.m.bonds[b].aromatic) allAromatic = false;
        if (!allAromatic) continue;
        int k = (int)(at - ring.begin());
        for (int dir : {1, 4}) {
          std::string seq;
          for (int s = 1; s < 5; ++s) {
            int a = ring[(k + dir * s) % 5];
            seq += !w.aromaticAtom(a) ? '?' : w.z(a) == 7 ? 'n' : w.z(a) == 6 ? 'c' : '?';
          }
          if (seq == "nnnc" || seq == "ncnn") isAcid = true;
        }
      }
    }
    if (isAcid) acid.push_back(i);
  }
  auto canRemovePos = [&](int i) {
    bool carbonOrEarly = w.z(i) == 6 || isEarlyAtom(w.z(i));
    if (!carbonOrEarly && w.hs(i) == 0) return 0;
    return carbonOrEarly ? 1 : -1;
  };
  auto hDeltaNeg = [&](int i) {
    bool early = isEarlyAtom(w.z(i));
    if (early && w.hs(i) == 0) return 0;
    return early ? -1 : 1;
  };
  int qMatched = 0;
  for (int i : q) qMatched += w.charge(i);
  for (int i : p) if (!canRemovePos(i)) qMatched += w.charge(i);
  bool needs = qMatched > 0 && (!neg.empty() || !acid.empty());
  std::vector<int> ranks(n);
  for (int i = 0; i < n; ++i) ranks[i] = i;
  if (needs) {   // Canon::rankMolAtoms over the molecule as it stands: its tags as written, no stereo perceived
    View v = rdkitViewOfGraph(w.g, nullptr, false, false);
    ranks = rankMolAtoms(v);
  }
  std::vector<std::pair<int, int>> nAtoms, aAtoms;
  for (int i : neg) nAtoms.push_back({ranks[i], i});
  for (int i : acid) aAtoms.push_back({ranks[i], i});
  std::sort(nAtoms.begin(), nAtoms.end());
  std::sort(aAtoms.begin(), aAtoms.end());
  std::vector<char> isAcidAtom(n, 0);
  for (auto& pr : aAtoms) isAcidAtom[pr.second] = 1;
  std::vector<std::pair<int, int>> negAtoms;
  for (auto& pr : nAtoms) if (!isAcidAtom[pr.second]) negAtoms.push_back(pr);
  std::vector<int> skip(n, 0);
  for (auto& pr : aAtoms) {
    int idx = pr.second;
    std::vector<int> order;   // (RDKit visits the neighbours in its own bond order)
    for (int b : w.m.atomBonds[idx]) order.push_back(w.m.other(b, idx));
    for (int nbr : order) {
      int fc = w.charge(nbr);
      if (fc > 0) {
        if (skip[nbr] < fc) { skip[nbr] += 1; skip[idx] = 1; }
        break;
      }
    }
  }
  for (auto& pr : aAtoms) if (!skip[pr.second]) negAtoms.push_back(pr);
  auto setHs = [&](int i, int h) {
    if (w.g.atoms[i].chirality && h != w.hs(i)) {
      // a protonated amine written with a tag, [N@H+], is uncharged to a pyramidal amine, which RDKit's perception does
      // not keep as a stereocentre outside a ring: its tag is gone from the output either way
      bool ringAtom = false;
      for (auto& st : w.nb[i]) if (w.m.bondRingCount[w.m.rdOf[st.bond]] > 0) ringAtom = true;
      if (w.z(i) == 7 && h == 0 && w.degree(i) == 3 && !ringAtom) w.g.atoms[i].chirality = 0;
      else throw std::runtime_error("standardise: uncharging a stereocentre changes its hydrogens, which this port does not follow");
    }
    w.g.atoms[i].hydrogens = h; w.g.atoms[i].hasHydrogens = true; w.g.atoms[i].bracket = true;
  };
  bool changed = false;
  int surplus = (int)negAtoms.size() - qMatched;
  // Intentional `surplus != 0` (matching RDKit Charge.cpp unsigned `neg_surplus` and Boltz-2).
  if (surplus) {
    for (auto& pr : negAtoms) {
      int i = pr.second, d = hDeltaNeg(i);
      if (d != 0) {
        setHs(i, w.hs(i) + d);
        w.g.atoms[i].charge += 1;
        changed = true;
        if (!--surplus) break;
      }
    }
  }
  int net = 0;
  for (auto& a : w.g.atoms) net += a.charge;
  if (net > 0) {
    for (int i : p) {
      while (w.charge(i) > 0 && net > 0) {
        int d = canRemovePos(i);
        if (!d) break;
        setHs(i, w.hs(i) + d);
        w.g.atoms[i].charge -= 1;
        changed = true;
        --net;
      }
      if (!net) break;
    }
  }
  if (changed) w.markDirty();
}

// flatten_tartrate_mol: a free tartaric acid fragment (OC(=O)C(O)C(O)C(=O)O, every degree as written) loses its tags
inline void flattenTartrate(Working& w) {
  const int n = (int)w.g.atoms.size();
  if (n < 10) return;
  bool anyChiralC = false;
  int nO = 0;
  for (const auto& a : w.g.atoms) {
    if (a.element == 6 && a.chirality) anyChiralC = true;
    else if (a.element == 8) ++nO;
  }
  if (!anyChiralC || nO < 6) return;
  int degBuf[128];
  std::vector<int> degVec;
  int* deg = degBuf;
  if (n > 128) { degVec.resize((size_t)n); deg = degVec.data(); }
  std::fill_n(deg, n, 0);
  for (const auto& b : w.g.bonds) { ++deg[b.from]; ++deg[b.to]; }
  int deg1O = 0;
  for (int i = 0; i < n; ++i) if (w.g.atoms[i].element == 8 && deg[i] == 1) ++deg1O;
  if (deg1O < 6) return;
  bool cand = false;
  for (const auto& b : w.g.bonds) {
    if (b.order != 1 && !b.aromatic) continue;
    const Atom& a = w.g.atoms[b.from];
    const Atom& c = w.g.atoms[b.to];
    if (a.element == 6 && c.element == 6 && deg[b.from] == 3 && deg[b.to] == 3 && (a.chirality || c.chirality)) {
      cand = true;
      break;
    }
  }
  if (!cand) return;
  // Exact raw-graph necessary condition before invoking expensive rdkitMolecule() perception.
  if (!w.fresh) {
    RawAdj rawAdj(w.g);
    auto rawSingleOrArom = [&](int k) { return w.g.bonds[k].order == 1 || w.g.bonds[k].aromatic; };
    auto rawDouble = [&](int k) { return w.g.bonds[k].order == 2; };
    auto halfRaw = [&](int c, int other) {
      if (w.g.atoms[c].element != 6 || rawAdj.deg[c] != 3) return false;
      bool hydroxy = false, carboxyl = false;
      for (int ei = rawAdj.head[c]; ei >= 0; ei = rawAdj.next[ei]) {
        const int sa = rawAdj.to[ei], sb = rawAdj.bond[ei];
        if (sa == other) {
          if (!rawSingleOrArom(sb)) return false;
          continue;
        }
        if (w.g.atoms[sa].element == 8 && rawAdj.deg[sa] == 1 && rawSingleOrArom(sb)) { hydroxy = true; continue; }
        if (w.g.atoms[sa].element == 6 && rawAdj.deg[sa] == 3 && rawSingleOrArom(sb)) {
          int dbl = 0, sgl = 0;
          for (int ej = rawAdj.head[sa]; ej >= 0; ej = rawAdj.next[ej]) {
            const int ta = rawAdj.to[ej], tb = rawAdj.bond[ej];
            if (ta == c) continue;
            if (w.g.atoms[ta].element == 8 && rawAdj.deg[ta] == 1) {
              if (rawDouble(tb)) ++dbl;
              else if (rawSingleOrArom(tb)) ++sgl;
            }
          }
          if (dbl == 1 && sgl == 1) carboxyl = true;
        }
      }
      return hydroxy && carboxyl;
    };
    bool matchedRaw = false;
    for (const auto& b : w.g.bonds) {
      if (b.order != 1 && !b.aromatic) continue;
      if (halfRaw(b.from, b.to) && halfRaw(b.to, b.from)) { matchedRaw = true; break; }
    }
    if (!matchedRaw) return;
  }
  w.ensureFresh();
  for (int c3 = 0; c3 < (int)w.g.atoms.size(); ++c3) {
    for (auto& mid : w.nb[c3]) {
      int c5 = mid.atom;
      auto half = [&](int c, int other) {   // C(O)(C(=O)O) with degrees 3, 1, 3, 1, 1
        if (!w.aliphatic(c, 6) || w.degree(c) != 3 || !w.singleOrAromatic(bondBetween(w, c, other))) return false;
        bool hydroxy = false, carboxyl = false;
        for (auto& s : w.nb[c]) {
          if (s.atom == other) continue;
          if (w.aliphatic(s.atom, 8) && w.degree(s.atom) == 1 && w.singleOrAromatic(s.bond)) { hydroxy = true; continue; }
          if (w.aliphatic(s.atom, 6) && w.degree(s.atom) == 3 && w.singleOrAromatic(s.bond)) {
            int dbl = 0, sgl = 0;
            for (auto& t : w.nb[s.atom]) {
              if (t.atom == c) continue;
              if (w.aliphatic(t.atom, 8) && w.degree(t.atom) == 1) { if (w.type(t.bond) == DOUBLE) ++dbl; else if (w.singleOrAromatic(t.bond)) ++sgl; }
            }
            if (dbl == 1 && sgl == 1) carboxyl = true;
          }
        }
        return hydroxy && carboxyl;
      };
      if (c3 < c5 && half(c3, c5) && half(c5, c3)) { w.g.atoms[c3].chirality = 0; w.g.atoms[c5].chirality = 0; }
    }
  }
}

// ---------------------------------------------------------------- MolToSmiles (SmilesWrite.cpp, Canon.cpp)
namespace writer {
enum { WHITE = 0, GREY = 1, BLACK = 2 };
enum { S_ATOM, S_BOND, S_RING, S_OPEN, S_CLOSE };
enum { DIR_NONE = 0, UPRIGHT = 1, DOWNRIGHT = 2 };
struct Elem { int kind; int obj; int number; };
constexpr long long MAX_NATOMS = 5000, MAX_BONDTYPE = 32;

struct Poss { long long rank; int o, b; };
inline void sortPoss(Poss* data, size_t n) {
  if (n <= 1) return;
  if (n <= 16) {
    // Stable insertion sort avoids std::stable_sort scratch allocations for typical atom degrees (<= 6).
    for (size_t i = 1; i < n; ++i) {
      Poss key = data[i];
      size_t j = i;
      while (j > 0 && key.rank < data[j - 1].rank) { data[j] = data[j - 1]; --j; }
      data[j] = key;
    }
    return;
  }
  std::stable_sort(data, data + n, [](const Poss& x, const Poss& y) { return x.rank < y.rank; });
}

struct Fragment {
  RMolecule m;
  std::vector<int> ranks;
  std::vector<int> type, dir, ringClosureIdx, stereo;   // per bond
  std::vector<std::array<int, 2>> stereoAtoms;          // inline pair (-1, -1) when absent
  std::vector<int> tag;                                   // per atom
  std::vector<Elem> stack;
  // Flat order-preserving singly-linked pools (zero per-atom heap allocations).
  std::vector<int> rcHead, rcTail, rcBond, rcNext;
  std::vector<int> travHead, travTail, travBond, travNext;
  int other(int b, int a) const { return m.other(b, a); }
  int degree(int a) const { return (int)m.atomBonds[a].size(); }
  bool inRing(int b) const { return m.bondRingCount[b] > 0; }
  void appendRc(int a, int b) {
    const int id = (int)rcBond.size();
    rcBond.push_back(b);
    rcNext.push_back(-1);
    if (rcTail[a] < 0) rcHead[a] = id;
    else rcNext[rcTail[a]] = id;
    rcTail[a] = id;
  }
  void appendTrav(int a, int b) {
    const int id = (int)travBond.size();
    travBond.push_back(b);
    travNext.push_back(-1);
    if (travTail[a] < 0) travHead[a] = id;
    else travNext[travTail[a]] = id;
    travTail[a] = id;
  }

  void findCycles(int startAtom, int startInBond, std::vector<int>& colors) {
    struct Frame { int atom; size_t off, len, idx; };
    const size_t na = m.atoms.size();
    std::vector<Poss> pool;
    pool.reserve(m.bonds.size() * 2 + 8);
    std::vector<Frame> frames;
    frames.reserve(std::min<size_t>(na, 64));
    auto pushAtom = [&](int atom, int inBond) {
      colors[atom] = GREY;
      const size_t off = pool.size();
      for (int b : m.atomBonds[atom]) {
        if (b == inBond) continue;
        int o = other(b, atom);
        long long rank = ranks[o];
        if (colors[o] == GREY) rank = rank - (MAX_BONDTYPE + 1) * MAX_NATOMS * MAX_NATOMS + (MAX_BONDTYPE - type[b]) * MAX_NATOMS;
        else if (inRing(b)) rank += (MAX_BONDTYPE - type[b]) * MAX_NATOMS * MAX_NATOMS;
        pool.push_back({rank, o, b});
      }
      const size_t len = pool.size() - off;
      sortPoss(pool.data() + off, len);
      frames.push_back({atom, off, len, 0});
    };
    pushAtom(startAtom, startInBond);
    while (!frames.empty()) {
      auto& f = frames.back();
      if (f.idx == f.len) {
        colors[f.atom] = BLACK;
        pool.resize(f.off);
        frames.pop_back();
        continue;
      }
      const Poss p = pool[f.off + f.idx++];
      if (colors[p.o] == WHITE) pushAtom(p.o, p.b);
      else if (colors[p.o] == GREY) { appendRc(p.o, p.b); appendRc(f.atom, p.b); }
    }
  }
  void buildStack(int startAtom, int startInBond, std::vector<int>& colors, bool needTrav) {
    struct Frame {
      int atom;
      size_t off, len, k;
      bool pendingClose;
      int closeK;
    };
    const size_t na = m.atoms.size();
    std::vector<int> seenStamp(na, 0);
    int stamp = 0;
    uint64_t availWords[16];
    std::fill_n(availWords, 16, ~0ULL);
    std::vector<Poss> pool;
    pool.reserve(m.bonds.size() * 2 + 8);
    std::vector<Frame> frames;
    frames.reserve(std::min<size_t>(na, 64));
    stack.reserve(na * 2 + m.bonds.size() + 8);
    int closedBuf[16];
    std::vector<int> closedExtra;
    auto pushAtom = [&](int atom, int inBond) {
      ++stamp;
      seenStamp[atom] = stamp;
      stack.push_back({S_ATOM, atom, -1});
      colors[atom] = GREY;
      if (needTrav && inBond >= 0) appendTrav(atom, inBond);
      if (rcHead[atom] >= 0) {
        int nClosed = 0;
        closedExtra.clear();
        for (int ni = rcHead[atom]; ni >= 0; ni = rcNext[ni]) {
          const int b = rcBond[ni];
          if (needTrav) appendTrav(atom, b);
          seenStamp[other(b, atom)] = stamp;
          if (ringClosureIdx[b] > 0) {
            stack.push_back({S_BOND, b, atom});
            stack.push_back({S_RING, -1, ringClosureIdx[b]});
            const int cid = ringClosureIdx[b] - 1;
            if (nClosed < 16) closedBuf[nClosed++] = cid;
            else closedExtra.push_back(cid);
          } else {
            int lowest = -1;
            for (int wi = 0; wi < 16; ++wi) {
              if (availWords[wi]) { lowest = wi * 64 + ctz64(availWords[wi]); break; }
            }
            if (lowest < 0) throw std::runtime_error("Too many rings open at once. SMILES cannot be generated.");
            availWords[lowest >> 6] &= ~(1ULL << (lowest & 63));
            ringClosureIdx[b] = lowest + 1;
            stack.push_back({S_RING, -1, lowest + 1});
          }
        }
        for (int i = 0; i < nClosed; ++i) availWords[closedBuf[i] >> 6] |= (1ULL << (closedBuf[i] & 63));
        for (int cid : closedExtra) availWords[cid >> 6] |= (1ULL << (cid & 63));
      }
      const size_t off = pool.size();
      for (int b : m.atomBonds[atom]) {
        if (b == inBond) continue;
        int o = other(b, atom);
        if (colors[o] != WHITE || seenStamp[o] == stamp) continue;
        long long rank = ranks[o];
        if (inRing(b)) rank += (MAX_BONDTYPE - type[b]) * MAX_NATOMS * MAX_NATOMS;
        pool.push_back({rank, o, b});
      }
      const size_t len = pool.size() - off;
      sortPoss(pool.data() + off, len);
      frames.push_back({atom, off, len, 0, false, 0});
    };
    pushAtom(startAtom, startInBond);
    while (!frames.empty()) {
      auto& f = frames.back();
      if (f.pendingClose) {
        stack.push_back({S_CLOSE, -1, f.closeK});
        f.pendingClose = false;
      }
      bool descended = false;
      while (f.k < f.len) {
        const size_t k = f.k++;
        const Poss p = pool[f.off + k];
        if (colors[p.o] != WHITE) continue;
        if (needTrav) appendTrav(f.atom, p.b);
        const bool branch = k + 1 != f.len;
        if (branch) {
          stack.push_back({S_OPEN, -1, (int)k});
          f.pendingClose = true;
          f.closeK = (int)k;
        }
        stack.push_back({S_BOND, p.b, f.atom});
        pushAtom(p.o, p.b);
        descended = true;
        break;
      }
      if (!descended) {
        colors[f.atom] = BLACK;
        pool.resize(f.off);
        frames.pop_back();
      }
    }
  }

  // ---- Canon.cpp's double bond canonicalisation
  bool canonicalizable(int b) const { return type[b] == DOUBLE && stereo[b] >= STEREOZ && stereo[b] <= STEREOE + 2 && stereoAtoms[b][0] >= 0; }
  bool canHaveDirection(int b) const { return type[b] == SINGLE || type[b] == AROMATIC; }
  static int flip(int d) { return d == UPRIGHT ? DOWNRIGHT : d == DOWNRIGHT ? UPRIGHT : d; }
  void setFromNeighbor(int source, bool sourceFlipped, int target, bool targetFlipped) {
    int d = dir[source];
    if (sourceFlipped == targetFlipped) d = flip(d);
    dir[target] = d;
  }
  int referenceDirection(int dbl, int refAtom, int targetAtom, int refControlling, bool refFlipped, int targetBond, bool targetFlipped) {
    int d = DIR_NONE;
    if (stereo[dbl] == STEREOE) d = dir[refControlling];
    else if (stereo[dbl] == STEREOZ) d = flip(dir[refControlling]);
    if (d == DIR_NONE) throw std::runtime_error("standardise: stereo not set");
    auto has = [&](int a) { return stereoAtoms[dbl][0] == a || stereoAtoms[dbl][1] == a; };
    if (degree(refAtom) == 3 && !has(other(refControlling, refAtom))) d = flip(d);
    if (degree(targetAtom) == 3 && !has(other(targetBond, targetAtom))) d = flip(d);
    if (refFlipped != targetFlipped) d = flip(d);
    return d;
  }
  static void refuseConflict() { throw std::runtime_error("standardise: conflicting single bond directions around a double bond"); }
  bool sameSideCompatible(int first, int second, bool firstFlipped, bool secondFlipped) {
    return (dir[first] == dir[second]) == (firstFlipped != secondFlipped);
  }
  void canonicalizeDoubleBond(int dbl, const std::vector<int>& bondVisit, const std::vector<int>& atomVisit,
                              std::vector<int>& bondDirCounts, std::vector<int>& atomDirCounts) {
    int atom1 = m.bonds[dbl].a, atom2 = m.bonds[dbl].b;
    if ((degree(atom1) != 2 && degree(atom1) != 3) || (degree(atom2) != 2 && degree(atom2) != 3)) return;
    if (atomVisit[m.bonds[dbl].a] >= atomVisit[m.bonds[dbl].b]) std::swap(atom1, atom2);
    int first1 = -1, second1 = -1, first2 = -1, second2 = -1;
    bool dir1Set = false, dir2Set = false;
    auto find = [&](int atom, int& first, int& second, bool& set) {
      long long firstVisit = (long long)m.bonds.size() + 1;
      for (int b : m.atomBonds[atom]) {
        if (b == dbl || !canHaveDirection(b)) continue;   // canSetDoubleBondStereo: SINGLE, AROMATIC (no dative here)
        if (bondDirCounts[b] > 0) set = true;
        if (first < 0 || bondVisit[b] < firstVisit) {
          if (first >= 0) second = first;
          first = b;
          firstVisit = bondVisit[b];
        } else {
          second = b;
        }
      }
    };
    find(atom1, first1, second1, dir1Set);
    find(atom2, first2, second2, dir2Set);
    if (first1 < 0 || first2 < 0) return;
    auto flipped1 = [&](int b) {
      if (b < 0) return false;
      int anchor = other(b, atom1);
      return (atomVisit[atom1] < atomVisit[anchor]) != (ringClosureIdx[b] > 0);
    };
    auto flipped2 = [&](int b) {
      if (b < 0) return false;
      int anchor = other(b, atom2);
      return (atomVisit[anchor] < atomVisit[atom2]) != (ringClosureIdx[b] > 0);
    };
    bool f1 = flipped1(first1), s1 = flipped1(second1), f2 = flipped2(first2), s2 = flipped2(second2);
    if (dir1Set && dir2Set) {
      bool consistent1 = true;
      if (second1 >= 0) {
        if (!bondDirCounts[first1]) setFromNeighbor(second1, s1, first1, f1);
        else if (!bondDirCounts[second1]) setFromNeighbor(first1, f1, second1, s1);
        else consistent1 = sameSideCompatible(first1, second1, f1, s1);
        bondDirCounts[second1] += 1; atomDirCounts[atom1] += 1;
      }
      bondDirCounts[first1] += 1; atomDirCounts[atom1] += 1;
      bool consistent2 = true;
      if (second2 >= 0) {
        if (!bondDirCounts[first2]) setFromNeighbor(second2, s2, first2, f2);
        else if (!bondDirCounts[second2]) setFromNeighbor(first2, f2, second2, s2);
        else consistent2 = sameSideCompatible(first2, second2, f2, s2);
        bondDirCounts[second2] += 1; atomDirCounts[atom2] += 1;
      }
      bondDirCounts[first2] += 1; atomDirCounts[atom2] += 1;
      if (!consistent1 || !consistent2) throw std::runtime_error("standardise: a ring of conjugated stereo double bonds is not supported");
      if (referenceDirection(dbl, atom1, atom2, first1, f1, first2, f2) != dir[first2]) refuseConflict();
      return;
    }
    bool setFromBond1 = true;
    int control1 = first1, control2 = first2;
    if (!dir1Set && !dir2Set) {
      dir[first1] = UPRIGHT;
      bondDirCounts[first1] += 1; atomDirCounts[atom1] += 1;
    } else if (!dir2Set) {
      if (bondDirCounts[first1] > 0) {
        bondDirCounts[first1] += 1; atomDirCounts[atom1] += 1;
        if (second1 >= 0 && bondDirCounts[second1]) {
          if (!sameSideCompatible(first1, second1, f1, s1)) refuseConflict();
          bondDirCounts[second1] += 1; atomDirCounts[atom1] += 1;
        }
      } else {
        if (second1 < 0 || bondDirCounts[second1] <= 0) throw std::runtime_error("standardise: inconsistent state");
        setFromNeighbor(second1, s1, first1, f1);
        bondDirCounts[second1] += 1;
        bondDirCounts[first1] += 1; atomDirCounts[atom1] += 2;
        control1 = second1;
      }
    } else {
      setFromBond1 = false;
      if (bondDirCounts[first2] > 0) {
        bondDirCounts[first2] += 1; atomDirCounts[atom2] += 1;
        if (second2 >= 0 && bondDirCounts[second2]) {
          if (!sameSideCompatible(first2, second2, f2, s2)) refuseConflict();
          bondDirCounts[second2] += 1; atomDirCounts[atom2] += 1;
        }
      } else {
        if (second2 < 0 || bondDirCounts[second2] <= 0) throw std::runtime_error("standardise: inconsistent state");
        setFromNeighbor(second2, s2, first2, f2);
        bondDirCounts[second2] += 1;
        bondDirCounts[first2] += 1; atomDirCounts[atom2] += 2;
        control2 = second2;
      }
    }
    if (setFromBond1) {
      bool cf = control1 == first1 ? f1 : s1;
      dir[first2] = referenceDirection(dbl, atom1, atom2, control1, cf, first2, f2);
      bondDirCounts[first2] += 1; atomDirCounts[atom2] += 1;
    } else {
      bool cf = control2 == first2 ? f2 : s2;
      dir[first1] = referenceDirection(dbl, atom2, atom1, control2, cf, first1, f1);
      bondDirCounts[first1] += 1; atomDirCounts[atom1] += 1;
    }
    if (degree(atom1) == 3 && second1 >= 0 && !bondDirCounts[second1]) {
      setFromNeighbor(first1, f1, second1, s1);
      bondDirCounts[second1] += 1; atomDirCounts[atom1] += 1;
    }
    if (degree(atom2) == 3 && second2 >= 0 && !bondDirCounts[second2]) {
      setFromNeighbor(first2, f2, second2, s2);
      bondDirCounts[second2] += 1; atomDirCounts[atom2] += 1;
    }
  }
  bool canonicalizeDoubleBonds(const std::vector<int>& bondVisit, const std::vector<int>& atomVisit,
                               std::vector<int>& bondDirCounts, std::vector<int>& atomDirCounts) {
    bool anyCanon = false;
    for (size_t b = 0; b < m.bonds.size(); ++b) {
      if (canonicalizable((int)b)) { anyCanon = true; break; }
    }
    if (!anyCanon) {
      for (auto& e : stack) {
        if (e.kind != S_BOND) continue;
        int b = e.obj;
        if (dir[b] != DIR_NONE) dir[b] = DIR_NONE;
        if (stereo[b] != STEREONONE) { stereo[b] = STEREONONE; stereoAtoms[b] = {-1, -1}; }
      }
      return false;
    }
    auto neighbouringStereoBond = [&](int dblAtom, int nbrBond) {
      int o = other(nbrBond, dblAtom);
      for (int b : m.atomBonds[o]) if (b != nbrBond && canonicalizable(b)) return b;
      return -1;
    };
    std::vector<std::vector<int>> nbrs(m.bonds.size());
    std::vector<int> queue;
    for (auto& e : stack) {
      if (e.kind != S_BOND) continue;
      int b = e.obj;
      if (dir[b] != DIR_NONE) dir[b] = DIR_NONE;
      bool unvisited = stereoAtoms[b][0] >= 0 && (!atomVisit[stereoAtoms[b][0]] || !atomVisit[stereoAtoms[b][1]]);
      if (!canonicalizable(b) || unvisited) { stereo[b] = STEREONONE; stereoAtoms[b] = {-1, -1}; continue; }
      auto& cur = nbrs[b];
      for (int end : {m.bonds[b].a, m.bonds[b].b})
        for (int nb : m.atomBonds[end]) {
          if (!canHaveDirection(nb)) continue;
          int d = neighbouringStereoBond(end, nb);
          if (d >= 0) cur.push_back(d);
        }
      std::sort(cur.begin(), cur.end(), [&](int x, int y) { return bondVisit[x] < bondVisit[y]; });
      queue.push_back(b);
    }
    if (queue.empty()) return false;
    std::sort(queue.begin(), queue.end(), [&](int x, int y) {   // the priority queue's order: most neighbours, then earliest
      if (nbrs[x].size() != nbrs[y].size()) return nbrs[x].size() > nbrs[y].size();
      return bondVisit[x] < bondVisit[y];
    });
    std::vector<char> seen(m.bonds.size(), 0);
    for (int b : queue) {
      if (seen[b]) continue;
      std::deque<int> connected = {b};
      while (!connected.empty()) {
        int cur = connected.front();
        connected.pop_front();
        if (seen[cur] || !bondVisit[cur]) continue;
        if (!canonicalizable(cur)) { stereo[cur] = STEREONONE; stereoAtoms[cur] = {-1, -1}; seen[cur] = 1; continue; }
        canonicalizeDoubleBond(cur, bondVisit, atomVisit, bondDirCounts, atomDirCounts);
        seen[cur] = 1;
        for (int nb : nbrs[cur]) if (!seen[nb]) connected.push_back(nb);
      }
    }
    return true;
  }
  void clearBondDirs(int refBond, int fromAtom, std::vector<int>& bondDirCounts, std::vector<int>& atomDirCounts) {
    auto clearDirection = [&](int b, int from) {
      --bondDirCounts[b];
      if (!bondDirCounts[b]) {
        dir[b] = DIR_NONE;
        --atomDirCounts[from];
        int o = other(b, from);
        if (atomDirCounts[o]) --atomDirCounts[o];
      }
    };
    for (int ob : m.atomBonds[fromAtom]) {
      if (ob != refBond && canHaveDirection(ob)) {
        if (bondDirCounts[ob] >= bondDirCounts[refBond] && atomDirCounts[m.bonds[ob].a] != 1 && atomDirCounts[m.bonds[ob].b] != 1)
          clearDirection(ob, fromAtom);
        else if (atomDirCounts[m.bonds[refBond].a] != 1 && atomDirCounts[m.bonds[refBond].b] != 1)
          clearDirection(refBond, fromAtom);
        break;
      }
    }
  }
  void removeUnwanted(std::vector<int>& bondDirCounts, std::vector<int>& atomDirCounts, const std::vector<int>& bondVisit) {
    for (auto& e : stack) {
      if (e.kind != S_BOND) continue;
      int b = e.obj;
      if (type[b] != DOUBLE || stereo[b] > STEREOANY) continue;
      int firstAtom = m.bonds[b].a, secondAtom = m.bonds[b].b;
      if (degree(firstAtom) == 1 || degree(secondAtom) == 1) continue;
      std::vector<int> candidates;
      for (int x : m.atomBonds[firstAtom]) if (bondDirCounts[x]) candidates.push_back(x);
      if (candidates.empty()) continue;
      if (atomDirCounts[firstAtom]) candidates.clear();
      int onSecond = 0;
      for (int x : m.atomBonds[secondAtom]) if (bondDirCounts[x]) { candidates.push_back(x); ++onSecond; }
      if (onSecond == 0) continue;
      if (atomDirCounts[secondAtom]) continue;
      std::sort(candidates.begin(), candidates.end(), [&](int x, int y) { return bondVisit[x] < bondVisit[y]; });
      for (int c : candidates) {
        int o = (m.bonds[c].a == firstAtom || m.bonds[c].b == firstAtom) ? other(c, firstAtom) : other(c, secondAtom);
        if (atomDirCounts[o] == 2) { bondDirCounts[c] = 0; dir[c] = DIR_NONE; atomDirCounts[o] -= 1; break; }
      }
    }
  }
  void removeRedundant(std::vector<int>& bondDirCounts, std::vector<int>& atomDirCounts) {
    auto clearFromAtom = [&](int tb, int atom) {
      if (atomDirCounts[atom] < 2) return;
      for (int b : m.atomBonds[atom])
        if (b != tb && type[b] == DOUBLE && stereo[b] > STEREOANY) { clearBondDirs(tb, atom, bondDirCounts, atomDirCounts); return; }
    };
    for (auto& e : stack) {
      if (e.kind != S_BOND) continue;
      int tb = e.obj, begin = e.number, end = other(tb, e.number);
      if (canHaveDirection(tb) && bondDirCounts[tb]) { clearFromAtom(tb, begin); clearFromAtom(tb, end); }
      else if (dir[tb] != DIR_NONE) dir[tb] = DIR_NONE;
    }
  }

  // ---- canonicalizeFragment
  void canonicalize(int start) {
    int na = (int)m.atoms.size(), nb = (int)m.bonds.size();
    bool hasChiral = false;
    for (int a = 0; a < na; ++a) if (tag[a] != CHI_UNSPECIFIED) { hasChiral = true; break; }
    bool anyCanonDbl = false;
    for (int b = 0; b < nb; ++b) if (canonicalizable(b)) { anyCanonDbl = true; break; }
    rcHead.assign((size_t)na, -1);
    rcTail.assign((size_t)na, -1);
    rcBond.clear(); rcNext.clear();
    if (hasChiral) {
      travHead.assign((size_t)na, -1);
      travTail.assign((size_t)na, -1);
      travBond.clear(); travNext.clear();
      travBond.reserve((size_t)nb * 2 + 8);
      travNext.reserve((size_t)nb * 2 + 8);
    }
    std::vector<int> colors(na, WHITE);
    std::vector<int> tcolors(na, WHITE);
    findCycles(start, -1, tcolors);
    buildStack(start, -1, colors, hasChiral);
    // chiral atoms: the parity of the traversal's neighbour order against the atom's own
    std::vector<char> swaps(hasChiral ? (size_t)na : 0, 0);
    int firstAtom = stack.front().obj;
    if (hasChiral) {
      std::vector<int> order;
      for (int a = 0; a < na; ++a) {
        if (tag[a] == CHI_UNSPECIFIED) continue;
        order.clear();
        for (int ni = travHead[a]; ni >= 0; ni = travNext[ni]) order.push_back(travBond[ni]);
        for (int b : m.atomBonds[a]) if (std::find(order.begin(), order.end(), b) == order.end()) order.push_back(b);
        int n = countSwaps(m.atomBonds[a], order);
        bool unsaturated = false;
        for (int b : m.atomBonds[a]) if (m.bonds[b].aromatic || m.bonds[b].type == DOUBLE || m.bonds[b].type == TRIPLE) unsaturated = true;
        int explicitHs = m.atoms[a].explicitHs;
        bool fourth = explicitHs == 1 || m.atoms[a].hs == 1;
        int rcCount = 0;
        for (int ni = rcHead[a]; ni >= 0; ni = rcNext[ni]) ++rcCount;
        if (degree(a) == 3 && ((a == firstAtom && explicitHs == 1) || (!fourth && rcCount == 1 && !unsaturated))) ++n;
        swaps[a] = n % 2;
      }
    }
    if (!hasChiral && !anyCanonDbl) {
      for (auto& e : stack) {
        if (e.kind != S_BOND) continue;
        int b = e.obj;
        dir[b] = DIR_NONE;
        if (stereo[b] != STEREONONE) { stereo[b] = STEREONONE; stereoAtoms[b] = {-1, -1}; }
      }
      return;
    }
    std::vector<int> atomVisit(na, 0), bondVisit(nb, 0);
    int pos = 1;
    for (auto& e : stack) {
      if (e.kind == S_ATOM) atomVisit[e.obj] = pos;
      else if (e.kind == S_BOND) { bondVisit[e.obj] = pos; dir[e.obj] = DIR_NONE; }
      ++pos;
    }
    std::vector<int> bondDirCounts(anyCanonDbl ? (size_t)nb : 0, 0);
    std::vector<int> atomDirCounts(anyCanonDbl ? (size_t)na : 0, 0);
    bool hasStereoDbl = canonicalizeDoubleBonds(bondVisit, atomVisit, bondDirCounts, atomDirCounts);
    if (hasChiral) {
      std::vector<char> adjusted(na, 0);
      auto invert = [&](int a) { tag[a] = tag[a] == CHI_CW ? CHI_CCW : tag[a] == CHI_CCW ? CHI_CW : tag[a]; };
      for (auto& e : stack) {
        if (e.kind != S_ATOM || tag[e.obj] == CHI_UNSPECIFIED) continue;
        int a = e.obj;
        if (!m.ringStereo[a].empty()) {
          if (!adjusted[a]) { tag[a] = CHI_CCW; adjusted[a] = 1; }
          for (int v : m.ringStereo[a]) {
            int nbr = std::abs(v) - 1;
            if (adjusted[nbr] || atomVisit[nbr] <= atomVisit[a]) continue;
            tag[nbr] = tag[a];
            if (v < 0) invert(nbr);
            if (swaps[a]) { if (!swaps[nbr]) invert(nbr); }
            else if (swaps[nbr]) invert(nbr);
            adjusted[nbr] = 1;
          }
        } else if (swaps[a]) {
          invert(a);
        }
      }
    }
    if (hasStereoDbl) {
      removeUnwanted(bondDirCounts, atomDirCounts, bondVisit);
      removeRedundant(bondDirCounts, atomDirCounts);
    }
  }

  static void appendInt(std::string& res, int v) {
    uint32_t u = (uint32_t)v;
    if (v < 0) { res += '-'; u = 0u - u; }
    if (u < 10u) { res += (char)('0' + u); return; }
    char buf[16];
    int k = 0;
    while (u > 0u) { buf[k++] = (char)('0' + (u % 10u)); u /= 10u; }
    while (k > 0) res += buf[--k];
  }
  void appendAtomSmiles(std::string& res, int a) const {
    const RAtom& at = m.atoms[a];
    int zz = at.element;
    const std::string& sym = symbolRef(zz);
    static const std::array<uint8_t, 54> organic = [] {
      std::array<uint8_t, 54> t{};
      for (int e : {5, 6, 7, 8, 9, 15, 16, 17, 35, 53}) t[e] = 1;
      return t;
    }();
    static const std::array<uint8_t, 54> lowercase = [] {
      std::array<uint8_t, 54> t{};
      for (int e : {5, 6, 7, 8, 14, 15, 16, 33, 34, 52}) t[e] = 1;
      return t;
    }();
    static const std::array<int, 54> defaultValence = [] {
      std::array<int, 54> t{};
      t[5] = 3; t[6] = 4; t[7] = 3; t[8] = 2; t[9] = 1;
      t[15] = 3; t[16] = 2; t[17] = 1; t[35] = 1; t[53] = 1;
      return t;
    }();
    const bool isOrg = zz >= 0 && zz < 54 && organic[zz] != 0;
    const int tg = tag[a];
    const bool hasChir = tg == CHI_CW || tg == CHI_CCW;
    bool bracket = !isOrg || at.charge || at.isotope || hasChir || at.map || radical[a];
    if (!bracket) {
      if ((zz == 7 || zz == 15) && at.aromatic && at.hs > 0) bracket = true;
      else if (totalValence[a] != defaultValence[zz] && at.hs > 0) bracket = true;
    }
    if (!bracket) for (int b : m.atomBonds[a]) if (isMetal(m.atoms[other(b, a)].element)) { bracket = true; break; }
    if (bracket) res += '[';
    if (at.isotope) appendInt(res, at.isotope);
    if (at.aromatic && sym[0] >= 'A' && sym[0] <= 'Z' && zz >= 0 && zz < 54 && lowercase[zz]) {
      res += (char)std::tolower((unsigned char)sym[0]);
      if (sym.size() > 1) res.append(sym.data() + 1, sym.size() - 1);
    } else {
      res.append(sym);
    }
    if (tg == CHI_CW) res.append("@@", 2);
    else if (tg == CHI_CCW) res += '@';
    if (bracket) {
      if (at.hs > 0) { res += 'H'; if (at.hs > 1) appendInt(res, at.hs); }
      if (at.charge > 0) { res += '+'; if (at.charge > 1) appendInt(res, at.charge); }
      else if (at.charge < 0) { if (at.charge < -1) appendInt(res, at.charge); else res += '-'; }
      if (at.map) { res += ':'; appendInt(res, at.map); }
      res += ']';
    }
  }
  void appendBondSmiles(std::string& res, int b, int left) const {
    int right = other(b, left);
    bool aromaticPair = m.atoms[left].aromatic && m.atoms[right].aromatic;
    switch (type[b]) {
      case SINGLE:
        if (dir[b] == DOWNRIGHT) { res += '\\'; return; }
        if (dir[b] == UPRIGHT) { res += '/'; return; }
        if (aromaticPair && !m.bonds[b].aromatic) res += '-';
        return;
      case DOUBLE:
        if (!aromaticPair || !m.bonds[b].aromatic) res += '=';
        return;
      case TRIPLE:
        res += '#';
        return;
      case AROMATIC:
        if (dir[b] == DOWNRIGHT) { res += '\\'; return; }
        if (dir[b] == UPRIGHT) { res += '/'; return; }
        if (!aromaticPair) res += ':';
        return;
    }
    throw std::runtime_error("standardise: a bond of no SMILES type");
  }
  std::vector<int> totalValence;
  std::vector<char> radical;

  std::string write() {
    std::string res;
    res.reserve(stack.size() * 2);
    // ringClosureIdx values are in 1..1024; track active ring labels in flat arrays
    int closureVal[1025] = {};
    uint8_t usedVal[1026] = {};
    int toErase[32];
    int nErase = 0;
    std::vector<int> toEraseExtra;
    for (auto& e : stack) {
      switch (e.kind) {
        case S_ATOM:
          if (nErase > 0) {
            for (int k = 0; k < nErase; ++k) {
              int r = toErase[k];
              if (closureVal[r]) { usedVal[closureVal[r]] = 0; closureVal[r] = 0; }
            }
            nErase = 0;
            if (!toEraseExtra.empty()) {
              for (int r : toEraseExtra) {
                if (closureVal[r]) { usedVal[closureVal[r]] = 0; closureVal[r] = 0; }
              }
              toEraseExtra.clear();
            }
          }
          appendAtomSmiles(res, e.obj);
          break;
        case S_BOND: appendBondSmiles(res, e.obj, e.number); break;
        case S_RING: {
          int key = e.number;
          int value = closureVal[key];
          if (value > 0) {
            if (nErase < 32) toErase[nErase++] = key;
            else toEraseExtra.push_back(key);
          } else {
            value = 1;
            while (usedVal[value]) ++value;
            closureVal[key] = value;
            usedVal[value] = 1;
          }
          if (value < 10) res += (char)('0' + value);
          else if (value < 100) { res += '%'; appendInt(res, value); }
          else { res += "%("; appendInt(res, value); res += ')'; }
          break;
        }
        case S_OPEN: res += '('; break;
        case S_CLOSE: res += ')'; break;
      }
    }
    return res;
  }
};

inline std::string fragmentSmiles(const Graph& g) {
  if (g.atoms.empty()) return "";
  View v = rdkitViewOfGraph(g, nullptr, false, true);   // assignStereochemistry(cleanIt=true), hydrogens as counts
  Fragment f;
  f.ranks = rankMolAtoms(v);
  f.m = std::move(v.m);
  int nb = (int)f.m.bonds.size(), na = (int)f.m.atoms.size();
  f.type.resize(nb); f.dir.assign(nb, DIR_NONE); f.ringClosureIdx.assign(nb, 0); f.stereo.resize(nb); f.stereoAtoms.assign(nb, {-1, -1});
  for (int b = 0; b < nb; ++b) {
    const RBond& r = f.m.bonds[b];
    f.type[b] = r.aromatic ? (int)AROMATIC : r.type;
    if (!r.aromatic && r.type == 0) throw std::runtime_error("standardise: a bond of no RDKit type");
    f.stereo[b] = r.stereo;
    if (r.stereoAtoms[0] >= 0) f.stereoAtoms[b] = {r.stereoAtoms[0], r.stereoAtoms[1]};
  }
  f.tag.resize(na);
  f.totalValence.resize(na);
  f.radical.resize(na);
  f.m.ringStereo.resize(na);
  double sumsBuf[128];
  std::vector<double> sumsVec;
  double* sums = sumsBuf;
  if (na > 128) { sumsVec.resize((size_t)na); sums = sumsVec.data(); }
  fillBondOrderSums(g, sums);
  for (int a = 0; a < na; ++a) {
    f.tag[a] = f.m.atoms[a].tag;
    const int kval = (int)std::lround(hsOf(g.atoms[a]) + sums[a]);
    f.totalValence[a] = kval;
    f.radical[a] = isRadicalWithValence(g.atoms[a], kval);
  }
  int start = 0;
  for (int a = 1; a < na; ++a) if (f.ranks[a] < f.ranks[start]) start = a;
  f.canonicalize(start);
  return f.write();
}
}  // namespace writer

// MolToSmiles(mol): each fragment canonical on its own, the fragments sorted
inline std::string canonicalSmiles(const Graph& g) {
  std::vector<int> comp = fragmentsOf(g);
  int frags = 0;
  for (int c : comp) frags = std::max(frags, c + 1);
  std::vector<std::string> parts;
  for (int f = 0; f < frags; ++f) {
    std::vector<int> atoms;
    for (size_t a = 0; a < comp.size(); ++a) if (comp[a] == f) atoms.push_back((int)a);
    parts.push_back(writer::fragmentSmiles(frags == 1 ? g : subGraph(g, atoms)));
  }
  std::sort(parts.begin(), parts.end());
  std::string out;
  for (size_t i = 0; i < parts.size(); ++i) out += (i ? "." : "") + parts[i];
  return out;
}


// LargestFragmentChooser (Fragment.cpp, its defaults: atoms counted with their hydrogens, then RDKit's rough weight,
// then the fragment's SMILES). It writes each fragment's SMILES from the unsanitised molecule, which RDKit can do only
// when every atom's hydrogens are stated - bracketed - so genuine Boltz-2 throws on any other multi-fragment SMILES.
inline void chooseLargestFragment(Graph& g, const std::string& smiles) {
  std::vector<int> comp = fragmentsOf(g);
  int frags = 0;
  for (int c : comp) frags = std::max(frags, c + 1);
  if (frags == 1) return;
  for (auto& a : g.atoms)
    if (!a.bracket)
      throw std::runtime_error("\"" + smiles + "\" is more than one fragment with an atom outside brackets, which genuine "
                               "Boltz-2 cannot standardise for an affinity binder (its LargestFragmentChooser reads "
                               "hydrogens off the unsanitised molecule and RDKit refuses)");
  int best = -1, bestAtoms = 0;
  double bestWeight = 0;
  bool tie = false;
  for (int f = 0; f < frags; ++f) {
    int atoms = 0;
    double weight = 0;
    for (size_t i = 0; i < g.atoms.size(); ++i) {
      if (comp[i] != f) continue;
      const Atom& a = g.atoms[i];
      atoms += 1 + hsOf(a);
      weight += 100.0 * a.element + a.isotope - a.charge * .1 + hsOf(a);
    }
    if (best >= 0 && atoms < bestAtoms) continue;
    if (best >= 0 && atoms == bestAtoms && weight < bestWeight) continue;
    tie = best >= 0 && atoms == bestAtoms && weight == bestWeight;
    if (tie) continue;
    best = f; bestAtoms = atoms; bestWeight = weight;
  }
  if (tie)
    throw std::runtime_error("standardise: two fragments of \"" + smiles + "\" tie on size and weight, which RDKit breaks on "
                             "their SMILES; this port does not follow it");
  std::vector<int> keep;
  for (size_t i = 0; i < g.atoms.size(); ++i) if (comp[i] == best) keep.push_back((int)i);
  g = subGraph(g, keep);
}
}  // namespace standardise

// standardisedSmiles: genuine Boltz-2's standardize(smiles) - the string Boltz-2 featurises an affinity binder from
inline std::string standardisedSmiles(const std::string& smiles) {
  using namespace standardise;
  Working w;
  w.g = parseSmiles(smiles, true);
  int borons = 0;
  bool metallic = false;
  for (auto& a : w.g.atoms) { if (a.element == 5) ++borons; if (excludedMetal(a.element)) metallic = true; }
  if (metallic || borons > 7) throw std::runtime_error("Molecule is excluded");
  chooseLargestFragment(w.g, smiles);
  checkValences(w.g);   // LargestFragmentChooser's sanitisation
  refuseChiralRadicals(w.g, smiles);
  splitAlkoxides(w);
  normalize(w);
  uncharge(w);
  flattenTartrate(w);
  checkValences(w.g);   // SanitizeMol
  std::string out = canonicalSmiles(w.g);
  try {
    parseSmiles(out, true);
  } catch (const std::exception&) {
    throw std::runtime_error("Molecule is broken");
  }
  return out;
}

}  // namespace lf::chem
