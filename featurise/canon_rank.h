// RDKit's CanonicalRankAtoms without RDKit: LocalFold's shared/chem/rdkit-view.js (the molecule RDKit builds from a
// SMILES - its perceived aromaticity, the chiral tags its legacy stereo perception keeps, its E/Z labels, its ring
// counts, AddHs) and shared/chem/canon-rank.js (Canon::rankMolAtoms, GraphMol/new_canon.h/.cpp of RDKit Release
// 2026_03_6, BSD), line for line. Boltz-2, IntelliFold-2, ESMFold2 and BioEmu2 name a SMILES ligand's heavy atoms
// SYMBOL + (rank + 1) over Chem.AddHs(Chem.MolFromSmiles(smiles)), and the names are a model input.
// Held to RDKit by LocalFold's tools/check-canon-rank.mjs, and to the JavaScript by its --native=<chem-probe> arm.
// Included by chem.h (its Graph, parseSmiles, smallestRings and writtenNeighbourOrder), before smilesComponent.
#pragma once
#include <climits>
#include <cstdint>
#include <cstring>
#include <memory>
#include "chem.h"

namespace lf::chem {
namespace canon {

// RDKit's periodic table (atomic_data.cpp), by atomic number 0..118
static const int DEFAULT_VALENCE[] = {-1, 1, 0, 1, 2, 3, 4, 3, 2, 1, 0, 1, 2, 3, 4, 3, 2, 1, 0, 1, 2,
  -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 3, 4, 3, 2, 1, 0, 1, 2, -1, -1, -1, -1, -1,
  -1, -1, -1, -1, -1, 3, 2, 3, 2, 1, 0, 1, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
  -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 2, 3, 2, 1, 0, 1, 2, -1,
  -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
  -1, -1, -1, -1, -1, -1, -1, -1};
static const int OUTER_ELECTRONS[] = {0, 1, 2, 1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5, 6, 7, 8, 1, 2,
  3, 4, 5, 6, 7, 8, 9, 10, 11, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
  2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 4, 5,
  6, 7, 8, 9, 10, 11, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
  13, 14, 15, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2};
static const int COMMON_ISOTOPE[] = {0, 1, 4, 7, 9, 11, 12, 14, 16, 19, 20, 23, 24, 27, 28, 31, 32,
  35, 40, 39, 40, 45, 48, 51, 52, 55, 56, 59, 58, 63, 64, 69, 74, 75, 80, 79, 84, 85,
  88, 89, 90, 93, 98, 97, 102, 103, 106, 107, 114, 115, 120, 121, 130, 127, 132, 133,
  138, 139, 140, 141, 142, 145, 152, 153, 158, 159, 164, 165, 166, 169, 174, 175, 180,
  181, 184, 187, 192, 193, 195, 197, 202, 205, 208, 209, 209, 210, 222, 223, 226, 227,
  232, 231, 238, 236, 238, 241, 243, 247, 249, 252, 257, 258, 259, 262, 267, 268, 271,
  270, 269, 278, 281, 281, 285, 284, 289, 288, 293, 292, 294};
inline int tableAt(const int* table, int size, int z) { return z >= 0 && z < size ? table[z] : -1; }
inline int defaultValence(int z) { return tableAt(DEFAULT_VALENCE, (int)(sizeof(DEFAULT_VALENCE) / sizeof(DEFAULT_VALENCE[0])), z); }
inline int outerElectrons(int z) { return tableAt(OUTER_ELECTRONS, (int)(sizeof(OUTER_ELECTRONS) / sizeof(OUTER_ELECTRONS[0])), z); }
inline int commonIsotope(int z) { return tableAt(COMMON_ISOTOPE, (int)(sizeof(COMMON_ISOTOPE) / sizeof(COMMON_ISOTOPE[0])), z); }

enum { SINGLE = 1, DOUBLE = 2, TRIPLE = 3, AROMATIC = 12 };
enum { STEREONONE = 0, STEREOANY = 1, STEREOZ = 2, STEREOE = 3 };
enum { CHI_UNSPECIFIED = 0, CHI_CW = 1, CHI_CCW = 2 };

// countSwapsToInterconvert(ref, probe) (RDGeneral/utils.h)
inline int countSwapsChecked(const int* ref, int* probe, int n) {
  int swaps = 0;
  for (int i = 0; i < n; ++i) {
    if (probe[i] != ref[i]) {
      int j = i;
      while (j < n && probe[j] != ref[i]) ++j;
      if (j == n) throw std::runtime_error("countSwaps: could not find probe element");
      std::swap(probe[i], probe[j]);
      ++swaps;
    }
  }
  return swaps;
}

inline int countSwaps(const std::vector<int>& ref, std::vector<int> probe) {
  if (probe.size() != ref.size()) throw std::runtime_error("countSwaps: size mismatch");
  int swaps = 0;
  for (size_t i = 0; i < ref.size(); ++i) {
    if (probe[i] != ref[i]) {
      size_t j = i;
      while (j < probe.size() && probe[j] != ref[i]) ++j;
      if (j == probe.size()) throw std::runtime_error("countSwaps: could not find probe element");
      std::swap(probe[i], probe[j]);
      ++swaps;
    }
  }
  return swaps;
}

struct RAtom {
  int element = 0, isotope = 0, charge = 0, map = 0, hs = 0, explicitHs = 0, tag = CHI_UNSPECIFIED, rings = 0;
  bool aromatic = false;
};
struct RBond {
  int ours = -1, a = 0, b = 0;
  double order = 0;
  int type = 0;
  bool aromatic = false;
  int stereo = STEREONONE;
  int stereoAtoms[2] = {-1, -1};   // a perceived E/Z bond's controlling neighbours (RDKit's getStereoAtoms)
};
struct RMolecule {
  std::vector<RAtom> atoms;
  std::vector<RBond> bonds;
  std::vector<std::vector<int>> atomBonds;
  std::vector<std::vector<int>> rings, bondRings;
  std::vector<int> bondRingCount, bondMinRing, rdOf;
  std::vector<std::vector<int>> ringStereo;   // per atom, RDKit's _ringStereoAtoms (signed, one-based); empty when absent
  int other(int bond, int atom) const { return bonds[bond].a == atom ? bonds[bond].b : bonds[bond].a; }
  bool inRingOfSize(int atom, int size) const {
    for (auto& r : rings) if ((int)r.size() == size && std::find(r.begin(), r.end(), atom) != r.end()) return true;
    return false;
  }
};

// a stable insertion sort (libstdc++'s std::sort below 17 elements), `less(value, earlier)` moving value forward
template <typename Vec, typename Less>
inline void stableInsertion(Vec& list, Less less) {
  for (size_t i = 1; i < list.size(); ++i) {
    auto value = list[i];
    size_t j = i;
    while (j > 0 && less(value, list[j - 1])) { list[j] = list[j - 1]; --j; }
    list[j] = value;
  }
}

// ---------------------------------------------------------------- Aromaticity.cpp
enum { VACANT = 0, ONE = 1, TWO = 2, ONE_OR_TWO = 3, ANY = 4, NONE = 5 };

inline bool moreElectroNegative(int z1, int z2) {
  int ne1 = outerElectrons(z1), ne2 = outerElectrons(z2);
  if (ne1 > ne2) return true;
  if (ne1 == ne2 && z1 < z2) return true;
  return false;
}

inline void perceiveAromaticity(RMolecule& m) {
  auto& atoms = m.atoms;
  auto& bonds = m.bonds;
  auto& atomBonds = m.atomBonds;
  auto degree = [&](int i) { return (int)atomBonds[i].size(); };
  auto sumOrders = [&](int i) { double t = 0; for (int b : atomBonds[i]) t += bonds[b].order; return t; };
  auto explicitValence = [&](int i) { return sumOrders(i) + atoms[i].explicitHs; };
  auto incidentNonCyclicMultiple = [&](int i) {
    for (int b : atomBonds[i]) if (m.bondRingCount[b] == 0 && bonds[b].order >= 2) return m.other(b, i);
    return -1;
  };
  auto incidentCyclicMultiple = [&](int i) {
    for (int b : atomBonds[i]) if (m.bondRingCount[b] > 0 && bonds[b].order >= 2) return true;
    return false;
  };
  auto incidentMultiple = [&](int i) { return sumOrders(i) != degree(i); };
  auto countAtomElec = [&](int i) -> int64_t {
    int z = atoms[i].element;
    int dv = defaultValence(z);
    if (dv <= 1) return -1;
    int deg = degree(i) + atoms[i].hs;
    if (deg > 3) return -1;
    int64_t nlp = (int64_t)outerElectrons(z) - dv;
    nlp = std::max<int64_t>(nlp - (int64_t)atoms[i].charge, 0);
    int64_t res = ((int64_t)dv - deg) + nlp;
    if (res > 1) {
      double unsaturations = explicitValence(i) - degree(i);
      if (unsaturations > 1) res = 1;
    }
    return res;
  };
  auto donorType = [&](int i) {
    int64_t nelec = countAtomElec(i);
    if (nelec < 0) return (int)NONE;
    if (nelec == 0) {
      if (incidentNonCyclicMultiple(i) >= 0) return (int)VACANT;
      if (incidentCyclicMultiple(i)) return (int)ONE;
      return (int)NONE;
    }
    if (nelec == 1) {
      int who = incidentNonCyclicMultiple(i);
      if (who >= 0) return moreElectroNegative(atoms[who].element, atoms[i].element) ? (int)VACANT : (int)ONE;
      if (incidentMultiple(i)) return (int)ONE;
      if (atoms[i].charge == 1) return (int)VACANT;
      return (int)NONE;
    }
    int who = incidentNonCyclicMultiple(i);
    if (who >= 0 && moreElectroNegative(atoms[who].element, atoms[i].element)) --nelec;
    return nelec % 2 == 1 ? (int)ONE : (int)TWO;
  };
  auto candidate = [&](int i, int edon) {
    int z = atoms[i].element;
    if (z > 18 && z != 34 && z != 52) return false;
    if (edon == NONE) return false;
    int dv = defaultValence(z);
    double totalValence = sumOrders(i) + atoms[i].hs;
    const int64_t zEff = (int64_t)z - (int64_t)atoms[i].charge;
    const int dvEff = (zEff >= INT_MIN && zEff <= INT_MAX) ? defaultValence((int)zEff) : 0;
    if (dv > 0 && totalValence > dvEff) return false;
    double unsaturations = explicitValence(i) - degree(i);
    if (unsaturations > 1) {
      int multiple = 0;
      for (int b : atomBonds[i]) {
        if (bonds[b].type == DOUBLE || bonds[b].type == TRIPLE) ++multiple;
        if (multiple > 1) break;
      }
      if (multiple > 1) return false;
    }
    return true;
  };

  if (m.rings.empty()) return;
  int natoms = (int)atoms.size();
  std::vector<char> acands(natoms, 0), aseen(natoms, 0);
  std::vector<int> edon(natoms, NONE);
  std::vector<int> cRingIdx;
  cRingIdx.reserve(m.rings.size());
  for (size_t r = 0; r < m.rings.size(); ++r) {
    const auto& ring = m.rings[r];
    bool allAromatic = true;
    for (int i : ring) {
      if (aseen[i]) { if (!acands[i]) allAromatic = false; continue; }
      aseen[i] = 1;
      int type = donorType(i);
      if (type == TWO && ring.size() >= 9) {
        int z = atoms[i].element;
        bool multiple = false;
        for (int b : atomBonds[i]) if (bonds[b].type == DOUBLE || bonds[b].type == TRIPLE) multiple = true;
        if ((z == 8 || z == 16) && degree(i) == 2 && atoms[i].charge == 0 && !multiple) type = NONE;
      }
      edon[i] = type;
      acands[i] = candidate(i, type);
      if (!acands[i]) allAromatic = false;
    }
    if (allAromatic) cRingIdx.push_back((int)r);
  }

  int nc = (int)cRingIdx.size();
  if (nc == 0) return;
  const size_t nbonds = bonds.size();
  std::vector<std::vector<int>> neighMap(nc);
  if (nc > 1) {
    std::vector<int> bCnt(nbonds, 0);
    for (int i = 0; i < nc; ++i) {
      const auto& bri = m.bondRings[cRingIdx[i]];
      if (bri.size() > 24) continue;
      for (int b : bri) ++bCnt[b];
    }
    std::vector<int> bOff(nbonds + 1, 0);
    for (size_t b = 0; b < nbonds; ++b) bOff[b + 1] = bOff[b] + bCnt[b];
    std::vector<int> bFlat(bOff[nbonds]);
    std::vector<int> bCur(bOff.begin(), bOff.begin() + (ptrdiff_t)nbonds);
    for (int i = 0; i < nc; ++i) {
      const auto& bri = m.bondRings[cRingIdx[i]];
      if (bri.size() > 24) continue;
      for (int b : bri) bFlat[bCur[b]++] = i;
    }
    std::vector<int> sharedCnt(nc, 0), touchedR;
    touchedR.reserve(16);
    for (int i = 0; i < nc; ++i) {
      const auto& bri = m.bondRings[cRingIdx[i]];
      if (bri.size() > 24) continue;
      touchedR.clear();
      for (int b : bri) {
        for (int p = bOff[b], pe = bOff[b + 1]; p < pe; ++p) {
          const int j = bFlat[p];
          if (j <= i) continue;
          if (sharedCnt[j] == 0) touchedR.push_back(j);
          ++sharedCnt[j];
        }
      }
      if (touchedR.size() > 1) std::sort(touchedR.begin(), touchedR.end());
      for (int j : touchedR) {
        if (sharedCnt[j] == 1) { neighMap[i].push_back(j); neighMap[j].push_back(i); }
        sharedCnt[j] = 0;
      }
    }
  }
  auto pickFused = [&](int start, std::vector<int>& res, std::vector<char>& done) {
    res.clear();
    done[start] = 1;
    res.push_back(start);
    for (size_t qi = 0; qi < res.size(); ++qi) {
      for (int neigh : neighMap[res[qi]]) {
        if (!done[neigh]) { done[neigh] = 1; res.push_back(neigh); }
      }
    }
  };
  std::vector<char> chkDone(nc, 1);
  std::vector<int> chkStack;
  chkStack.reserve(nc);
  auto checkFused = [&](const std::vector<int>& rids) {
    if (rids.size() <= 1) return true;
    for (int r : rids) chkDone[r] = 0;
    pickFused(rids[0], chkStack, chkDone);
    for (int r : rids) chkDone[r] = 1;
    return chkStack.size() == rids.size();
  };
  auto applyHuckel = [&](const std::vector<int>& ring) {
    int rlw = 0, rup = 0, anyCount = 0;
    for (int i : ring) {
      const int type = edon[i];
      if (type == ANY) { if (++anyCount > 1) return false; }
      int lw = 0, up = 0;
      if (type == ANY || type == ONE_OR_TWO) { lw = 1; up = 2; }
      else if (type == ONE) { lw = 1; up = 1; }
      else if (type == TWO) { lw = 2; up = 2; }
      rlw += lw; rup += up;
    }
    if (rup >= 6) {
      for (int rie = rlw; rie <= rup; ++rie) if ((rie - 2) % 4 == 0) return true;
      return false;
    }
    return rup == 2;
  };
  std::vector<int> bondCount(nbonds, 0), touchedBonds;
  std::vector<uint8_t> fusedBondMark(nbonds, 0), doneBondMark(nbonds, 0);
  std::vector<int> fusedBondList, doneBondList;
  std::vector<int> inSystem(natoms, 0), touchedAtoms, unon, curRs, comb;
  auto markAromatic = [&](const std::vector<int>& ringIds) {
    touchedBonds.clear();
    for (int r : ringIds) {
      for (int b : m.bondRings[cRingIdx[r]]) {
        if (bondCount[b] == 0) touchedBonds.push_back(b);
        ++bondCount[b];
      }
    }
    for (int b : touchedBonds) {
      if (bondCount[b] == 1) {
        bonds[b].aromatic = true;
        if (bonds[b].type == SINGLE || bonds[b].type == DOUBLE) {
          bonds[b].type = AROMATIC;
          atoms[bonds[b].a].aromatic = true;
          atoms[bonds[b].b].aromatic = true;
        }
        if (!doneBondMark[b]) { doneBondMark[b] = 1; doneBondList.push_back(b); }
      }
      bondCount[b] = 0;
    }
  };
  auto nextCombination = [](std::vector<int>& comb, int tot) {
    int nelem = (int)comb.size();
    int celem = nelem - 1;
    while (comb[celem] == tot - nelem + celem) {
      --celem;
      if (celem < 0) return -1;
    }
    comb[celem] += 1;
    for (int i = celem + 1; i < nelem; ++i) comb[i] = comb[i - 1] + 1;
    return celem;
  };
  auto applyHuckelToFused = [&](const std::vector<int>& fused) {
    const int nrings = (int)fused.size();
    fusedBondList.clear();
    for (int r : fused)
      for (int b : m.bondRings[cRingIdx[r]])
        if (!fusedBondMark[b]) { fusedBondMark[b] = 1; fusedBondList.push_back(b); }
    const size_t nRingBonds = fusedBondList.size();
    for (int b : fusedBondList) fusedBondMark[b] = 0;
    doneBondList.clear();
    int pos = -1, curSize = 0;
    for (;;) {
      if (pos == -1) {
        ++curSize;
        if (curSize > std::min(nrings, 6) || doneBondList.size() >= nRingBonds) break;
        comb.resize(curSize);
        for (int k = 0; k < curSize; ++k) comb[k] = k;
        pos = 0;
      } else {
        pos = nextCombination(comb, nrings);
      }
      if (pos == -1) continue;
      curRs.clear();
      for (int k : comb) curRs.push_back(fused[k]);
      if (!neighMap.empty() && !checkFused(curRs)) continue;
      touchedAtoms.clear();
      for (int r : curRs)
        for (int i : m.rings[cRingIdx[r]]) {
          if (inSystem[i] == 0) touchedAtoms.push_back(i);
          ++inSystem[i];
        }
      unon.clear();
      for (int i : touchedAtoms) {
        if (inSystem[i] == 1 || inSystem[i] == 2) unon.push_back(i);
        inSystem[i] = 0;
      }
      if (applyHuckel(unon)) markAromatic(curRs);
    }
    for (int b : doneBondList) doneBondMark[b] = 0;
  };
  std::vector<char> fusDone(nc, 0);
  std::vector<int> fused;
  fused.reserve(nc);
  int curr = 0;
  while (curr < nc) {
    pickFused(curr, fused, fusDone);
    applyHuckelToFused(fused);
    int rix = 0;
    for (; rix < nc; ++rix) if (!fusDone[rix]) { curr = rix; break; }
    if (rix == nc) break;
  }
}

// rdkitMolecule (rdkit-view.js): RDKit's bond order, ring information and perceived aromaticity
inline RMolecule rdkitMolecule(const Graph& g) {
  RMolecule m;
  int n = (int)g.atoms.size();
  std::vector<int> rdOrder = rdkitBondOrder(g.bonds);
  m.rdOf.assign(g.bonds.size(), 0);
  for (size_t rd = 0; rd < rdOrder.size(); ++rd) m.rdOf[rdOrder[rd]] = (int)rd;
  m.bonds.reserve(rdOrder.size());
  m.atoms.reserve(n);
  for (int ours : rdOrder) {
    const Bond& b = g.bonds[ours];
    RBond r;
    r.ours = ours;
    bool closer = b.ring && !b.fromOpener;
    r.a = closer ? b.to : b.from;
    r.b = closer ? b.from : b.to;
    r.order = b.order;
    r.type = b.order == 1 ? SINGLE : b.order == 2 ? DOUBLE : b.order == 3 ? TRIPLE : b.order == 1.5 ? AROMATIC : 0;
    r.aromatic = b.order == 1.5;
    m.bonds.push_back(r);
  }
  std::vector<int> deg(n, 0);
  for (const auto& r : m.bonds) { ++deg[r.a]; ++deg[r.b]; }
  m.atomBonds.resize(n);
  for (int i = 0; i < n; ++i) m.atomBonds[i].reserve(deg[i]);
  for (size_t k = 0; k < m.bonds.size(); ++k) { m.atomBonds[m.bonds[k].a].push_back((int)k); m.atomBonds[m.bonds[k].b].push_back((int)k); }
  for (auto& a : g.atoms) {
    RAtom r;
    r.element = a.element; r.isotope = a.isotope; r.charge = a.charge; r.map = a.mapClass;
    r.hs = a.hasHydrogens ? a.hydrogens : 0;
    r.explicitHs = a.bracket ? r.hs : 0;
    m.atoms.push_back(r);
  }
  for (const auto& r : m.bonds) if (r.aromatic) { m.atoms[r.a].aromatic = true; m.atoms[r.b].aromatic = true; }
  m.rings = smallestRings(g);
  m.bondRings.reserve(m.rings.size());
  for (auto& ring : m.rings) {
    std::vector<int> br;
    br.reserve(ring.size());
    for (size_t k = 0; k < ring.size(); ++k) {
      const int u = ring[k], v = ring[(k + 1) % ring.size()];
      int foundBond = -1;
      for (int bi : m.atomBonds[u]) if (m.other(bi, u) == v) { foundBond = bi; break; }
      if (foundBond < 0) throw std::out_of_range("rdkitMolecule: ring bond not found");
      br.push_back(foundBond);
    }
    m.bondRings.push_back(std::move(br));
  }
  m.bondRingCount.assign(m.bonds.size(), 0);
  m.bondMinRing.assign(m.bonds.size(), 0);
  if (!m.rings.empty()) {
    for (size_t r = 0; r < m.rings.size(); ++r) {
      for (int atom : m.rings[r]) ++m.atoms[atom].rings;
      for (int b : m.bondRings[r]) {
        ++m.bondRingCount[b];
        if (m.bondMinRing[b] == 0 || (int)m.rings[r].size() < m.bondMinRing[b]) m.bondMinRing[b] = (int)m.rings[r].size();
      }
    }
    perceiveAromaticity(m);
  }
  return m;
}

// ---------------------------------------------------------------- Chirality.cpp (legacy)
inline int twiceBondType(int type) {
  return type == SINGLE ? 2 : type == DOUBLE ? 4 : type == TRIPLE ? 6 : type == AROMATIC ? 3 : 0;
}

inline void iterateCIPRanks(const RMolecule& m, const std::vector<long long>& invars, std::vector<int>& ranks, bool seedWithInvars) {
  int numAtoms = (int)m.atoms.size();
  if (numAtoms == 0) { ranks.clear(); return; }
  // Flat fixed-stride entry buffer (zero per-atom vector heap allocations, no redundant zero-fill)
  constexpr size_t INLINE_CAP = 16;
  std::unique_ptr<long long[]> flatEntries(new long long[(size_t)numAtoms * INLINE_CAP]);
  std::vector<uint32_t> entryLen(numAtoms, 1);
  std::vector<std::vector<long long>> overflowEntries;
  auto ensureOverflow = [&]() {
    if (!overflowEntries.empty()) return;
    overflowEntries.resize(numAtoms);
    for (int i = 0; i < numAtoms; ++i) {
      const long long* p = &flatEntries[(size_t)i * INLINE_CAP];
      overflowEntries[i].assign(p, p + entryLen[i]);
    }
  };
  for (int i = 0; i < numAtoms; ++i) flatEntries[(size_t)i * INLINE_CAP] = invars[i];
  struct Sortable { int atom; int rank; };
  std::vector<Sortable> sortable(numAtoms);
  for (int i = 0; i < numAtoms; ++i) sortable[i] = {i, -1};
  auto entryEq = [&](int a, int b) -> bool {
    if (!overflowEntries.empty()) return overflowEntries[a] == overflowEntries[b];
    const uint32_t la = entryLen[a];
    if (la != entryLen[b]) return false;
    const long long* pa = &flatEntries[(size_t)a * INLINE_CAP];
    const long long* pb = &flatEntries[(size_t)b * INLINE_CAP];
    for (uint32_t k = 0; k < la; ++k) if (pa[k] != pb[k]) return false;
    return true;
  };
  const size_t cipRankIndex = seedWithInvars ? 1 : 2;
  int numIts = 0, lastNumRanks = -1;
  auto lessSeg = [&](const Sortable& p, const Sortable& q) -> bool {
    // After iter 0, equal prior rank guarantees identical [0..cipRankIndex] prefix (unlike RDKit's off-by-one segment end).
    const uint32_t start = (numIts > 0 && p.rank == q.rank) ? (uint32_t)(cipRankIndex + 1) : 0u;
    if (!overflowEntries.empty()) {
      const auto& ea = overflowEntries[p.atom];
      const auto& eb = overflowEntries[q.atom];
      const size_t la = ea.size(), lb = eb.size();
      const size_t n = la < lb ? la : lb;
      for (size_t k = start; k < n; ++k) if (ea[k] != eb[k]) return ea[k] < eb[k];
      return la < lb;
    }
    const uint32_t la = entryLen[p.atom], lb = entryLen[q.atom];
    const long long* pa = &flatEntries[(size_t)p.atom * INLINE_CAP];
    const long long* pb = &flatEntries[(size_t)q.atom * INLINE_CAP];
    const uint32_t n = la < lb ? la : lb;
    for (uint32_t k = start; k < n; ++k) if (pa[k] != pb[k]) return pa[k] < pb[k];
    return la < lb;
  };
  std::vector<std::pair<int, int>> segments;
  segments.reserve(numAtoms / 2 + 1);
  auto findSegments = [&]() {
    segments.clear();
    int numIndependent = numAtoms;
    int current = 0, running = 0;
    sortable[0].rank = running;
    bool inEqual = false;
    for (int i = 1; i < numAtoms; ++i) {
      if (entryEq(sortable[current].atom, sortable[i].atom)) {
        sortable[i].rank = running;
        --numIndependent;
        if (!inEqual) { inEqual = true; segments.push_back({i - 1, -1}); }
      } else {
        ++running;
        sortable[i].rank = running;
        current = i;
        if (inEqual) { segments.back().second = i; inEqual = false; }
      }
    }
    if (inEqual) segments.back().second = numAtoms - 1;
    return numIndependent;
  };
  auto recompute = [&]() { for (const auto& e : sortable) ranks[e.atom] = e.rank; };
  std::stable_sort(sortable.begin(), sortable.end(), [&](const Sortable& p, const Sortable& q) {
    return invars[p.atom] < invars[q.atom];
  });
  int numRanks = findSegments();
  recompute();
  if (segments.empty()) return;
  for (int i = 0; i < numAtoms; ++i) {
    long long* p = &flatEntries[(size_t)i * INLINE_CAP];
    if (seedWithInvars) { p[0] = invars[i]; entryLen[i] = 1; }
    else { p[0] = m.atoms[i].element; p[1] = ranks[i]; entryLen[i] = 2; }
  }
  const int maxIts = numAtoms / 2 + 1;
  struct Feature { int count; int idx; };
  // Flat CSR storage for features (1 allocation instead of numAtoms allocations)
  std::vector<int> featOff(numAtoms + 1, 0);
  for (int i = 0; i < numAtoms; ++i) featOff[i + 1] = featOff[i] + (int)m.atomBonds[i].size() + 1;
  std::vector<Feature> featData(featOff[numAtoms]);
  for (int i = 0; i < numAtoms; ++i) {
    int pos = featOff[i];
    for (int b : m.atomBonds[i]) {
      const int nbr = m.other(b, i);
      const int nd = (int)m.atomBonds[nbr].size();
      const int count = (m.bonds[b].type == DOUBLE && m.atoms[nbr].element == 15 && (nd == 3 || nd == 4))
                            ? 1 : twiceBondType(m.bonds[b].type);
      featData[pos++] = {count, nbr};
    }
    featData[pos] = {0, 0};
  }
  while (!segments.empty() && numIts < maxIts && (lastNumRanks < 0 || lastNumRanks < numRanks)) {
    for (int index = 0; index < numAtoms; ++index) {
      Feature* fBegin = featData.data() + featOff[index];
      const int fLen = featOff[index + 1] - featOff[index];
      if (fLen - 1 > 1) {
        for (int i = 1; i < fLen; ++i) {
          Feature val = fBegin[i];
          int j = i;
          while (j > 0 && ranks[fBegin[j - 1].idx] - ranks[val.idx] < 0) { fBegin[j] = fBegin[j - 1]; --j; }
          fBegin[j] = val;
        }
      }
      int add = m.atoms[index].hs;
      for (int k = 0; k < fLen; ++k) add += fBegin[k].count;
      if (overflowEntries.empty() && entryLen[index] + (uint32_t)add > INLINE_CAP) ensureOverflow();
      if (overflowEntries.empty()) {
        long long* p = &flatEntries[(size_t)index * INLINE_CAP];
        uint32_t len = entryLen[index];
        for (int k = 0; k < fLen; ++k) {
          const long long rv = ranks[fBegin[k].idx] + 1;
          for (int c = 0; c < fBegin[k].count; ++c) p[len++] = rv;
        }
        for (int h = 0; h < m.atoms[index].hs; ++h) p[len++] = 0;
        entryLen[index] = len;
      } else {
        auto& entry = overflowEntries[index];
        for (int k = 0; k < fLen; ++k) {
          const long long rv = ranks[fBegin[k].idx] + 1;
          for (int c = 0; c < fBegin[k].count; ++c) entry.push_back(rv);
        }
        for (int h = 0; h < m.atoms[index].hs; ++h) entry.push_back(0);
      }
    }
    lastNumRanks = numRanks;
    for (auto& [first, last] : segments) {
      if (last - first == 1) {
        if (lessSeg(sortable[last], sortable[first])) std::swap(sortable[first], sortable[last]);
      } else if (last - first < 16) {
        for (int p = first + 1; p <= last; ++p) {
          Sortable val = sortable[p];
          int q = p;
          while (q > first && lessSeg(val, sortable[q - 1])) { sortable[q] = sortable[q - 1]; --q; }
          sortable[q] = val;
        }
      } else {
        std::stable_sort(sortable.begin() + first, sortable.begin() + last + 1, lessSeg);
      }
    }
    numRanks = findSegments();
    recompute();
    if (lastNumRanks != numRanks) {
      if (overflowEntries.empty()) {
        for (int i = 0; i < numAtoms; ++i) {
          long long* p = &flatEntries[(size_t)i * INLINE_CAP];
          for (uint32_t k = entryLen[i]; k <= cipRankIndex; ++k) p[k] = 0;
          entryLen[i] = (uint32_t)(cipRankIndex + 1);
          p[cipRankIndex] = ranks[i];
        }
      } else {
        for (int i = 0; i < numAtoms; ++i) {
          overflowEntries[i].resize(cipRankIndex + 1, 0);
          overflowEntries[i][cipRankIndex] = ranks[i];
        }
      }
    }
    ++numIts;
  }
}

inline std::vector<int> assignAtomCIPRanks(const RMolecule& m) {
  std::vector<long long> invars;
  for (auto& atom : m.atoms) {
    long long num = (long long)atom.element % 128;
    long long mass = 0;
    if (atom.isotope) {
      mass = (long long)atom.isotope - (long long)commonIsotope(atom.element);
      if (mass >= 0) mass += 1;
    }
    mass += 512;
    mass = mass < 0 ? 0 : mass % 1024;
    long long mapnum = atom.map ? (long long)atom.map : -1LL;
    mapnum = (mapnum + 1LL) % 1024LL;
    if (mapnum < 0) mapnum += 1024LL;
    invars.push_back(((num * 1024LL) + mass) * 1024LL + mapnum);
  }
  std::vector<int> ranks(m.atoms.size(), 0);
  iterateCIPRanks(m, invars, ranks, false);
  return ranks;
}

// (flagPossible, when given: each atom RDKit's legacy perception would mark _ChiralityPossible - a legal tetrahedral
// centre whose neighbours' CIP ranks all differ; FindMolChiralCenters(includeUnassigned=True) - possibleStereoCentres)
// (cipOut, when given: each atom's CIP code, 0 where none - conformerStereoCentres)
inline void legacyStereoPerception(const Graph& g, RMolecule& m, std::vector<char>* flagPossible = nullptr,
                                   std::vector<char>* cipOut = nullptr) {
  auto& atoms = m.atoms;
  auto& bonds = m.bonds;
  auto& atomBonds = m.atomBonds;
  int na = (int)atoms.size();
  auto degree = [&](int i) { return (int)atomBonds[i].size(); };
  auto explicitValence = [&](int i) {
    double t = atoms[i].explicitHs;
    for (int b : atomBonds[i]) t += bonds[b].type == AROMATIC ? 1.5 : bonds[b].order;
    return t;
  };
  std::vector<char> cip(na, 0);              // 0 none, 'R', 'S'
  auto shouldDetect = [&](int b) { return m.bondRingCount[b] == 0 || m.bondMinRing[b] >= 8; };
  auto direction = [&](int b, int atom) -> char {
    if (bonds[b].ours < 0) return 0;
    const Bond& ours = g.bonds[bonds[b].ours];
    if (ours.direction == 0) return 0;
    if (ours.from == atom) return ours.direction;
    return ours.direction == '/' ? '\\' : '/';
  };
  auto isBridgehead = [&](int i) {
    if (degree(i) < 3) return false;
    std::vector<int> ringBonds;
    for (int b : atomBonds[i]) if (m.bondRingCount[b] > 0) ringBonds.push_back(b);
    if (ringBonds.size() < 3) return false;
    auto has = [](const std::vector<int>& v, int x) { return std::find(v.begin(), v.end(), x) != v.end(); };
    const auto& br = m.bondRings;
    std::vector<char> overlap(br.size(), 0);
    for (size_t r = 0; r < br.size(); ++r) {
      bool atomInR = false;
      for (int b : br[r]) if (has(ringBonds, b)) atomInR = true;
      if (!atomInR) continue;
      for (size_t s = r + 1; s < br.size(); ++s) {
        int shared = 0;
        bool inS = false;
        for (int b : br[s]) {
          if (has(ringBonds, b)) inS = true;
          if (has(br[r], b)) ++shared;
          if (shared >= 2 && inS) { overlap[r] = 1; overlap[s] = 1; break; }
        }
      }
      if (!overlap[r]) return false;
    }
    return true;
  };
  auto nConjugated = [&](int i) {
    for (int b : atomBonds[i]) {
      if (bonds[b].type != SINGLE) return true;
      for (int c : atomBonds[m.other(b, i)]) if (bonds[c].type != SINGLE) return true;
    }
    return false;
  };
  struct Potential { bool legal, dupes; };
  auto potentialCentre = [&](int i, const std::vector<int>* ranks) {
    bool legal = true, dupes = false;
    int nz = degree(i), tnz = nz + atoms[i].hs, z = atoms[i].element;
    if (tnz > 4) legal = false;
    else {
      if (tnz < 3) legal = false;
      else if (nz < 3 && z != 15 && z != 33) legal = false;
      else if (nz == 3) {
        if (atoms[i].hs == 1) {
          for (int b : atomBonds[i]) {
            int o = m.other(b, i);
            if (atoms[o].element == 1 && atoms[o].isotope == 0) legal = false;
          }
        } else {
          legal = false;
          if (z == 7) {
            if (!nConjugated(i) && (m.inRingOfSize(i, 3) || isBridgehead(i))) legal = true;
          } else if (z == 15 || z == 33) {
            legal = true;
          } else if (z == 16 || z == 34) {
            double ev = explicitValence(i);
            if (ev == 4 || (ev == 3 && atoms[i].charge == 1)) legal = true;
          }
        }
      }
      if (legal && ranks) {
        int seen[4];
        int nseen = 0;
        for (int b : atomBonds[i]) {
          int r = (*ranks)[m.other(b, i)];
          for (int s = 0; s < nseen; ++s) if (seen[s] == r) { dupes = true; break; }
          if (dupes) break;
          seen[nseen++] = r;
        }
      }
    }
    return Potential{legal, dupes};
  };

  for (auto& b : bonds) b.stereo = STEREONONE;
  bool hasStereoAtoms = false, hasPotentialStereoAtoms = false;
  for (int i = 0; i < na; ++i) {
    if (!hasStereoAtoms && atoms[i].tag != CHI_UNSPECIFIED) hasStereoAtoms = true;
    else if (!hasPotentialStereoAtoms) hasPotentialStereoAtoms = potentialCentre(i, nullptr).legal;
  }
  bool hasStereoBonds = false, hasPotentialStereoBonds = false;
  for (int b = 0; b < (int)bonds.size(); ++b) {
    if (bonds[b].type != DOUBLE || hasStereoBonds) continue;
    bool specified = false;
    for (int end : {bonds[b].a, bonds[b].b}) {
      bool any = false;
      for (int c : atomBonds[end]) if (direction(c, end) != 0) any = true;
      if (any) { hasStereoBonds = true; specified = true; break; }
    }
    if (!hasPotentialStereoBonds && !specified && shouldDetect(b)) hasPotentialStereoBonds = true;
  }
  std::vector<int> ranks;
  bool haveRanks = false;
  auto getRanks = [&]() { if (!haveRanks) { ranks = assignAtomCIPRanks(m); haveRanks = true; } };

  auto assignAtomCodes = [&](bool& changed) {
    changed = false;
    int unassigned = 0;
    for (int i = 0; i < na; ++i) {
      int tag = atoms[i].tag;
      if (tag == CHI_UNSPECIFIED) {
        // (flagPossibleStereoCenters: an untagged atom is marked _ChiralityPossible on the ranks of this round)
        if (flagPossible && !cip[i]) {
          getRanks();
          Potential q = potentialCentre(i, &ranks);
          if (q.legal && !q.dupes) (*flagPossible)[i] = 1;
        }
        continue;
      }
      if (cip[i]) continue;
      getRanks();
      Potential p = potentialCentre(i, &ranks);
      if (p.legal) ++unassigned;
      if (p.legal && !p.dupes) {
        changed = true;
        --unassigned;
        struct Nbr { int rank, bond; };
        const auto& ab = atomBonds[i];
        const int deg = (int)ab.size();
        int swaps = 0;
        if (deg <= 8) {
          Nbr nbrs[8];
          for (int k = 0; k < deg; ++k) nbrs[k] = {ranks[m.other(ab[k], i)], ab[k]};
          for (int k = 1; k < deg; ++k) {
            Nbr v = nbrs[k];
            int j = k;
            while (j > 0 && v.rank < nbrs[j - 1].rank) { nbrs[j] = nbrs[j - 1]; --j; }
            nbrs[j] = v;
          }
          int refBuf[8], probeBuf[8];
          for (int k = 0; k < deg; ++k) { refBuf[k] = nbrs[k].bond; probeBuf[k] = ab[k]; }
          swaps = countSwapsChecked(refBuf, probeBuf, deg);
        } else {
          std::vector<Nbr> nbrs;
          nbrs.reserve(deg);
          for (int b : ab) nbrs.push_back({ranks[m.other(b, i)], b});
          stableInsertion(nbrs, [](const Nbr& p, const Nbr& q) { return p.rank - q.rank < 0; });
          std::vector<int> probe;
          probe.reserve(deg);
          for (auto& x : nbrs) probe.push_back(x.bond);
          swaps = countSwaps(probe, ab);
        }
        if (deg == 3 && atoms[i].hs == 1) ++swaps;
        int t = tag;
        if (swaps % 2) t = t == CHI_CCW ? CHI_CW : CHI_CCW;
        cip[i] = t == CHI_CCW ? 'S' : 'R';
      }
    }
    return unassigned > 0;
  };
  struct Dir { int atom; char dir; };
  struct DirList { Dir d[4]; int n = 0; };
  auto neighbourDirs = [&](int atom, int ref) -> DirList {
    bool seenDir = false;
    DirList list;
    for (int b : atomBonds[atom]) {
      if (b == ref) continue;
      char dir = direction(b, atom);
      if (dir != 0) seenDir = true;
      if (list.n < 4) list.d[list.n++] = {m.other(b, atom), dir};
    }
    if (!seenDir) { list.n = 0; return list; }
    if (list.n == 2 && ranks[list.d[0].atom] == ranks[list.d[1].atom]) { list.n = 0; return list; }
    if (list.d[0].dir == 0) list.d[0].dir = list.d[1].dir == '\\' ? '/' : '\\';
    else if (list.n > 1 && list.d[1].dir == 0) list.d[1].dir = list.d[0].dir == '\\' ? '/' : '\\';
    return list;
  };
  auto assignBondCodes = [&](bool& assigned) {
    assigned = false;
    int unassigned = 0;
    for (int b = 0; b < (int)bonds.size(); ++b) {
      RBond& bond = bonds[b];
      if (bond.type != DOUBLE || bond.stereo != STEREONONE) continue;
      getRanks();
      if (!shouldDetect(b)) continue;
      int da = degree(bond.a), db = degree(bond.b);
      if (!((da == 2 || da == 3) && (db == 2 || db == 3))) continue;
      ++unassigned;
      const DirList begin = neighbourDirs(bond.a, b);
      const DirList end = neighbourDirs(bond.b, b);
      if (begin.n == 0 || end.n == 0) continue;
      auto pick = [&](const DirList& list) {
        return list.n == 1 || ranks[list.d[0].atom] > ranks[list.d[1].atom] ? list.d[0] : list.d[1];
      };
      auto conflicting = [](const DirList& list) { return list.n == 2 && list.d[0].dir == list.d[1].dir; };
      if (conflicting(begin) || conflicting(end)) {
        bond.stereo = STEREONONE;   // (not a change: every round meets this bond again)
      } else {
        const Dir pb = pick(begin), pe = pick(end);
        bond.stereo = pb.dir == pe.dir ? STEREOZ : STEREOE;
        bond.stereoAtoms[0] = pb.atom;
        bond.stereoAtoms[1] = pe.atom;
        assigned = true;
      }
      --unassigned;
    }
    return unassigned > 0;
  };

  bool keepGoing = hasStereoAtoms || hasStereoBonds;
  while (keepGoing) {
    bool changedAtoms = false, changedBonds = false;
    if (hasStereoAtoms || hasPotentialStereoAtoms) hasStereoAtoms = assignAtomCodes(changedAtoms);
    if (hasStereoBonds || hasPotentialStereoBonds) hasStereoBonds = assignBondCodes(changedBonds);
    keepGoing = (hasStereoAtoms || hasStereoBonds) && (changedAtoms || changedBonds);
    if (keepGoing) {
      long long factor = 100;
      while (factor < na) factor *= 10;
      std::vector<long long> invars;
      for (int i = 0; i < na; ++i) {
        long long value = ranks[i] * factor;
        if (cip[i] == 'S') value += 10;
        else if (cip[i] == 'R') value += 20;
        for (int c : atomBonds[i]) {
          if (bonds[c].type == DOUBLE) {
            if (bonds[c].stereo == STEREOE) value += 1;
            else if (bonds[c].stereo == STEREOZ) value += 2;
          }
        }
        invars.push_back(value);
      }
      iterateCIPRanks(m, invars, ranks, true);
    }
  }

  if (flagPossible) {
    getRanks();
    for (int i = 0; i < na; ++i) { Potential p = potentialCentre(i, &ranks); if (p.legal && !p.dupes) (*flagPossible)[i] = 1; }
  }
  m.ringStereo.assign(na, {});
  bool anyUnresolvedRingTagged = false;
  for (int i = 0; i < na; ++i) {
    if (atoms[i].tag != CHI_UNSPECIFIED && !cip[i] && atoms[i].rings > 0) {
      anyUnresolvedRingTagged = true;
      break;
    }
  }
  if (!anyUnresolvedRingTagged) {
    for (int i = 0; i < na; ++i)
      if (atoms[i].tag != CHI_UNSPECIFIED && !cip[i]) atoms[i].tag = CHI_UNSPECIFIED;
    if (cipOut) { cipOut->assign(na, 0); for (int i = 0; i < na; ++i) (*cipOut)[i] = cip[i]; }
    return;
  }
  std::vector<signed char> ringCandidate(na, -1);
  auto candidateForRing = [&](int i) {
    if (ringCandidate[i] >= 0) return ringCandidate[i] != 0;
    bool res = false;
    if (atoms[i].rings > 0) {
      if (atoms[i].element == 7 && degree(i) + atoms[i].hs == 3 && !m.inRingOfSize(i, 3) && !isBridgehead(i)) return false;
      int nonRing[8], nNonRing = 0, nRingNbrs = 0, uniqRingRanks[8], nUniq = 0;
      std::vector<int> extraNonRing, extraUniq;
      for (int b : atomBonds[i]) {
        const int o = m.other(b, i);
        if (m.bondRingCount[b] == 0) {
          if (nNonRing < 8) nonRing[nNonRing] = o;
          else extraNonRing.push_back(o);
          ++nNonRing;
        } else {
          ++nRingNbrs;
          const int rk = ranks[o];
          bool dup = false;
          for (int k = 0; k < nUniq && k < 8; ++k) if (uniqRingRanks[k] == rk) { dup = true; break; }
          if (!dup) for (int v : extraUniq) if (v == rk) { dup = true; break; }
          if (!dup) {
            if (nUniq < 8) uniqRingRanks[nUniq] = rk;
            else extraUniq.push_back(rk);
            ++nUniq;
          }
        }
      }
      if (nNonRing == 2) res = ranks[nonRing[0]] != ranks[nonRing[1]] && nRingNbrs != nUniq;
      else if (nNonRing == 1) res = nRingNbrs > nUniq;
      else if (nNonRing == 0)
        res = (nRingNbrs == 4 && nUniq == 3) || (nRingNbrs == 3 && nUniq == 2);
    }
    ringCandidate[i] = res ? 1 : 0;
    return res;
  };
  std::vector<char> possible(na, 0), hasRingProp(na, 0), atomsSeen(na, 0), atomsUsed(na, 0), bondsSeen(bonds.size(), 0);
  std::vector<int> bfsQ;
  bfsQ.reserve(na);
  for (int i = 0; i < na; ++i) {
    if (atomsSeen[i]) continue;
    if (atoms[i].tag == CHI_UNSPECIFIED || cip[i] || atoms[i].rings == 0 || !candidateForRing(i)) continue;
    bfsQ.clear();
    size_t head = 0;
    for (int b : atomBonds[i]) {
      if (bondsSeen[b]) continue;
      bondsSeen[b] = 1;
      if (m.bondRingCount[b] > 0) {
        int o = m.other(b, i);
        if (!atomsSeen[o]) { bfsQ.push_back(o); atomsUsed[o] = 1; }
      }
    }
    int partners = 0;
    std::vector<int> list;
    while (head < bfsQ.size()) {
      int r = bfsQ[head++];
      atomsSeen[r] = 1;
      if (atoms[r].tag != CHI_UNSPECIFIED && !cip[r] && candidateForRing(r)) {
        ++partners;
        hasRingProp[r] = 1; possible[r] = 1; possible[i] = 1;
        int same = atoms[r].tag == atoms[i].tag ? 1 : -1;
        list.push_back(same * (r + 1));
        m.ringStereo[r].push_back(same * (i + 1));
      }
      for (int b : atomBonds[r]) {
        if (bondsSeen[b]) continue;
        bondsSeen[b] = 1;
        if (m.bondRingCount[b] > 0) {
          int o = m.other(b, r);
          if (!atomsSeen[o] && !atomsUsed[o]) { bfsQ.push_back(o); atomsUsed[o] = 1; }
        }
      }
    }
    if (partners > 0) {
      hasRingProp[i] = 1;
      // findChiralAtomSpecialCases: the first atom lists every partner and each partner only it, so every pair is
      // entered both ways, the sign whether their tags agree
      m.ringStereo[i] = list;
      for (size_t k = 0; k < list.size(); ++k) {
        int ra = std::abs(list[k]) - 1;
        auto& l = m.ringStereo[ra];
        for (size_t o = k + 1; o < list.size(); ++o) {
          int oa = std::abs(list[o]) - 1;
          bool different = (list[k] < 0) != (list[o] < 0);
          l.push_back(different ? -(oa + 1) : oa + 1);
          m.ringStereo[oa].push_back(different ? -(ra + 1) : ra + 1);
        }
      }
    } else {
      possible[i] = 0;
    }
    atomsSeen[i] = 1;
  }
  for (int i = 0; i < na; ++i) {
    if (atoms[i].tag != CHI_UNSPECIFIED && !cip[i] && (!possible[i] || !hasRingProp[i])) atoms[i].tag = CHI_UNSPECIFIED;
    if (flagPossible && possible[i] && hasRingProp[i]) (*flagPossible)[i] = 1;   // (a ring-stereo atom is possible too)
  }
  if (cipOut) { cipOut->assign(na, 0); for (int i = 0; i < na; ++i) (*cipOut)[i] = cip[i]; }
}

// possibleStereoCentres: each heavy atom of `g` (its hydrogens as counts) that RDKit's legacy stereo perception calls
// a possible tetrahedral centre - legal, its neighbours' CIP ranks all distinct (rdkit-view.js possibleStereoCentres).
// (a component with no hydrogens or no usable conformer: featurise.h componentStereoCentres)
inline std::vector<char> possibleStereoCentres(const Graph& g) {
  RMolecule m = rdkitMolecule(g);
  std::vector<char> out(m.atoms.size(), 0);
  legacyStereoPerception(g, m, &out);
  return out;
}

// conformerStereoCentres: a CCD component's stereocentres as colabfold-jax's _cif_centres finds them (FindMolChiralCenters,
// legacy, after AssignStereochemistryFrom3D): `handed[i]` - the chiral tag its conformer gives atom i (CHI_CW, CHI_CCW,
// or CHI_UNSPECIFIED for none) relative to `orders[i]`, its neighbours in the component's bond order (heavy-atom
// indices, -1 for a hydrogen). Every atom given a CIP code, and with `includeUnassigned` every atom marked
// _ChiralityPossible (rdkit-view.js conformerStereoCentres)
inline std::vector<char> conformerStereoCentres(const Graph& g, const std::vector<int>& handed,
                                                const std::vector<std::vector<int>>& orders, bool includeUnassigned) {
  RMolecule m = rdkitMolecule(g);
  for (size_t i = 0; i < handed.size() && i < orders.size() && i < m.atoms.size(); ++i) {
    if (handed[i] == CHI_UNSPECIFIED) continue;
    std::vector<int> ref;
    for (int b : m.atomBonds[i]) ref.push_back(m.other(b, (int)i));
    for (int k = 0; k < m.atoms[i].hs; ++k) ref.push_back(-1);
    if (ref.size() != orders[i].size()) continue;
    int tag = handed[i];
    if (countSwaps(ref, orders[i]) % 2) tag = tag == CHI_CCW ? CHI_CW : CHI_CCW;
    m.atoms[i].tag = tag;
  }
  std::vector<char> flag(m.atoms.size(), 0), cip;
  legacyStereoPerception(g, m, includeUnassigned ? &flag : nullptr, &cip);
  std::vector<char> out(m.atoms.size(), 0);
  // (every atom whose tag the perception keeps - a CIP-coded centre, and a ring cis/trans atom, which keeps its tag
  // and gets no code - as stock atomworks' get_chiral_centers takes every stereogenic tag; colabfold-jax's
  // FindMolChiralCenters reports the CIP-coded ones alone)
  for (size_t i = 0; i < out.size(); ++i) out[i] = cip[i] || m.atoms[i].tag != CHI_UNSPECIFIED || (includeUnassigned && flag[i]);
  return out;
}

// rdkitView: Chem.AddHs(Chem.MolFromSmiles(smiles)), as rdkit-view.js builds it
struct View { RMolecule m; int heavyCount = 0; };
// rdkitViewOfGraph: the same for a molecule that did not come from a SMILES (`g` in parseSmiles's shape, its bonds
// in RDKit's order); `presetTags`, when given, are RDKit's chiral tags per heavy atom (CHI_*) in place of tags read off
// `@`/`@@`, which the legacy stereo perception then keeps or removes. inchi_restore.h builds the InChI round trip's
// molecule this way.
// `addHs` false keeps the hydrogens as counts (the molecule MolToSmiles and the Uncharger rank); `perceive` false keeps
// every tag as written, the molecule MolFromSmiles(sanitize=False) returns before any stereo perception.
inline View rdkitViewOfGraph(const Graph& g, const std::vector<int>* presetTags = nullptr, bool addHs = true, bool perceive = true) {
  int n = (int)g.atoms.size();
  View v;
  v.m = rdkitMolecule(g);
  RMolecule& m = v.m;
  if (presetTags) {
    const size_t nTags = std::min(presetTags->size(), m.atoms.size());
    for (size_t index = 0; index < nTags; ++index) m.atoms[index].tag = (*presetTags)[index];
  } else {
    bool hasChiral = false;
    for (int index = 0; index < n; ++index) {
      if (g.atoms[index].chirality == 1 || g.atoms[index].chirality == 2) { hasChiral = true; break; }
    }
    if (hasChiral) {
      auto lists = adjacency(g);
      std::vector<int> written;
      written.reserve(8);
      for (int index = 0; index < n; ++index) {
        const Atom& atom = g.atoms[index];
        if (atom.chirality != 1 && atom.chirality != 2) continue;
        written.clear();
        if (!writtenNeighbourOrder(g, lists, index, written)) continue;
        int hydrogens = 0;
        for (int e : written) if (e == -1) ++hydrogens;
        if (hydrogens != m.atoms[index].hs || hydrogens > 1) continue;
        const size_t refSz = m.atomBonds[index].size() + (hydrogens == 1 ? 1 : 0);
        if (refSz != written.size() || refSz < 3) continue;
        int swaps = 0;
        if (refSz <= 8) {
          int refBuf[8], probeBuf[8];
          int k = 0;
          for (int b : m.atomBonds[index]) refBuf[k++] = m.other(b, index);
          if (hydrogens == 1) refBuf[k++] = -1;
          for (int j = 0; j < k; ++j) probeBuf[j] = written[j];
          swaps = countSwapsChecked(refBuf, probeBuf, k);
        } else {
          std::vector<int> ref;
          ref.reserve(refSz);
          for (int b : m.atomBonds[index]) ref.push_back(m.other(b, index));
          if (hydrogens == 1) ref.push_back(-1);
          swaps = countSwaps(ref, written);
        }
        // RDKit's chiralAtomNeedsTagInversion: degree three, no bracket H, one ring-closure digit, no multiple bond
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
        // Secondary phosphines and arsines have two bonds in the permutation. A bracket H
        // placed between them by writtenNeighbourOrder adds one spurious swap against H-last.
        // A leading H costs two swaps, and an explicit [H] retains its written position.
        if (degree == 2 && bracketHs == 1 && (atom.element == 15 || atom.element == 33) && written[1] == -1) ++swaps;
        if (degree == 3 && bracketHs != 1 && closures == 1 && !unsaturated) ++swaps;
        int tag = atom.chirality == 1 ? CHI_CCW : CHI_CW;
        if (swaps % 2) tag = tag == CHI_CCW ? CHI_CW : CHI_CCW;
        m.atoms[index].tag = tag;
      }
    }
  }
  if (perceive) legacyStereoPerception(g, m);
  v.heavyCount = n;
  if (!addHs) return v;
  // AddHs
  int totalHs = 0;
  for (int i = 0; i < n; ++i) if (m.atoms[i].hs > 0) totalHs += m.atoms[i].hs;
  if (totalHs > 0) {
    m.atoms.reserve((size_t)n + (size_t)totalHs);
    m.atomBonds.reserve((size_t)n + (size_t)totalHs);
    m.bonds.reserve(m.bonds.size() + (size_t)totalHs);
    for (int i = 0; i < n; ++i) {
      const int hs = m.atoms[i].hs;
      if (hs <= 0) continue;
      m.atomBonds[i].reserve(m.atomBonds[i].size() + (size_t)hs);
      for (int k = 0; k < hs; ++k) {
        int h = (int)m.atoms.size();
        RAtom ha;
        ha.element = 1;
        m.atoms.push_back(ha);
        int bIdx = (int)m.bonds.size();
        m.atomBonds.push_back({bIdx});
        RBond hb;
        hb.a = i; hb.b = h; hb.order = 1; hb.type = SINGLE;
        m.bonds.push_back(hb);
        m.atomBonds[i].push_back(bIdx);
      }
    }
  }
  for (auto& a : m.atoms) a.hs = 0;
  v.heavyCount = n;
  return v;
}
inline View rdkitView(const std::string& smiles) { return rdkitViewOfGraph(parseSmiles(smiles, true)); }

// ---------------------------------------------------------------- new_canon.h / new_canon.cpp
struct BondHolder {
  uint64_t sortKey;  // (bondType << 40) | (bondStereo << 32) | (uint32_t)nbrSymClass
  int nbrIdx;
  uint8_t bondType, bondStereo, stype;
  int nbrSymClass() const { return (int)(sortKey & 0xFFFFFFFFu); }
};
inline uint64_t makeBondSortKey(int bondType, int bondStereo, uint32_t nbrSymClass) {
  return ((uint64_t)(uint8_t)bondType << 40) | ((uint64_t)(uint8_t)bondStereo << 32) | (uint64_t)nbrSymClass;
}
template <class T, size_t N>
struct SmallVec {
  T buf[N];
  size_t len = 0;
  std::vector<T> heap;
  bool useHeap = false;
  void reserve(size_t c) {
    if (c > N) {
      if (!useHeap) {
        heap.reserve(c);
        heap.assign(buf, buf + len);
        useHeap = true;
      } else {
        heap.reserve(c);
      }
    }
  }
  void push_back(const T& v) {
    if (!useHeap) {
      if (len < N) { buf[len++] = v; return; }
      useHeap = true;
      heap.reserve(N * 2);
      heap.assign(buf, buf + len);
    }
    heap.push_back(v);
  }
  size_t size() const { return useHeap ? heap.size() : len; }
  bool empty() const { return size() == 0; }
  T* data() { return useHeap ? heap.data() : buf; }
  const T* data() const { return useHeap ? heap.data() : buf; }
  T* begin() { return data(); }
  T* end() { return data() + size(); }
  const T* begin() const { return data(); }
  const T* end() const { return data() + size(); }
  T& operator[](size_t i) { return data()[i]; }
  const T& operator[](size_t i) const { return data()[i]; }
};
struct CanonAtom {
  int index, degree, totalNumHs;
  int map, element, isotope, ctag;
  unsigned int ucharge;
  int8_t chiralCache = -1;  // -1 = dirty, else 0/1/2
  SmallVec<int, 4> nbrIds;
  SmallVec<BondHolder, 4> bonds;
  std::vector<int> neighborNum, revistedNeighbors;
};

inline int compareStereo(const BondHolder& x, const BondHolder& y) {
  int st1 = x.stype, st2 = y.stype;
  if (st1 == STEREONONE) return st2 == STEREONONE ? 0 : -1;
  if (st2 == STEREONONE) return 1;
  if (st1 == STEREOANY) return st2 == STEREOANY ? 0 : -1;
  if (st2 == STEREOANY) return 1;
  if ((st1 == STEREOE || st1 == STEREOZ) && (st2 == STEREOE || st2 == STEREOZ)) return st1 < st2 ? -1 : st1 > st2 ? 1 : 0;
  throw std::runtime_error("canonicalRankAtoms: cis/trans bond stereo is not implemented");
}
inline int compareBonds(const BondHolder& x, const BondHolder& y) {
  if (x.sortKey != y.sortKey) return x.sortKey < y.sortKey ? -1 : 1;
  if (x.bondStereo && y.bondStereo) {
    int cs = compareStereo(x, y);
    if (cs) return cs;
  }
  return 0;
}
inline bool greater(const BondHolder& x, const BondHolder& y) { return compareBonds(x, y) > 0; }

template <class Vec>
inline void updateAtomNeighborIndex(std::vector<CanonAtom>& atoms, Vec& nbrs) {
  const size_t n = nbrs.size();
  BondHolder* p = nbrs.data();
  for (size_t i = 0; i < n; ++i) {
    p[i].sortKey = (p[i].sortKey & ~0xFFFFFFFFULL) | (uint32_t)atoms[p[i].nbrIdx].index;
  }
  if (n <= 1) return;
  for (size_t i = 1; i < n; ++i) {
    if (!greater(p[i], p[i - 1])) continue;
    BondHolder value = p[i];
    size_t j = i;
    do {
      p[j] = p[j - 1];
      --j;
    } while (j && greater(value, p[j - 1]));
    p[j] = value;
  }
}

template <class InRing>
inline void compareRingAtomsConcerningNumNeighbors(std::vector<CanonAtom>& atoms, int nAtoms, const InRing& inRing) {
  std::vector<uint32_t> visited(nAtoms, 0), lastLevel(nAtoms, 0), currentLevel(nAtoms, 0);
  std::vector<int> revisited(nAtoms, 0);
  std::vector<int> neighbors, nextLevel, modified, tmp;
  neighbors.reserve(nAtoms);
  nextLevel.reserve(nAtoms);
  modified.reserve(nAtoms);
  tmp.reserve(32);
  uint32_t visitGen = 0, lastGen = 0, curGen = 0;
  auto bump = [](uint32_t& g, std::vector<uint32_t>& arr) {
    if (++g == 0) { std::fill(arr.begin(), arr.end(), 0u); g = 1; }
  };

  for (int idx = 0; idx < nAtoms; ++idx) {
    if (!inRing(idx)) continue;
    bump(visitGen, visited);
    bump(lastGen, lastLevel);
    bump(curGen, currentLevel);
    auto& neighborNum = atoms[idx].neighborNum;
    auto& revistedNeighbors = atoms[idx].revistedNeighbors;
    neighborNum.clear();
    revistedNeighbors.clear();
    neighbors.clear();
    neighbors.push_back(idx);
    while (!neighbors.empty()) {
      int numLevelNbrs = 0;
      nextLevel.clear();
      for (int nidx : neighbors) {
        if (!inRing(nidx)) continue;
        lastLevel[nidx] = lastGen;
        visited[nidx] = visitGen;
        for (int iidx : atoms[nidx].nbrIds) {
          if (visited[iidx] != visitGen) {
            currentLevel[iidx] = curGen;
            ++numLevelNbrs;
            visited[iidx] = visitGen;
            nextLevel.push_back(iidx);
          }
        }
      }
      modified.clear();
      for (int i : nextLevel) {
        for (int jidx : atoms[i].nbrIds) {
          if (currentLevel[jidx] == curGen || lastLevel[jidx] == lastGen) {
            if (revisited[jidx] == 0) modified.push_back(jidx);
            revisited[jidx] += 1;
          }
        }
      }
      bump(lastGen, lastLevel);
      for (int i : nextLevel) lastLevel[i] = lastGen;
      bump(curGen, currentLevel);
      tmp.clear();
      tmp.reserve(modified.size() + 1);
      for (int i : modified) { tmp.push_back(revisited[i]); revisited[i] = 0; }
      if (tmp.size() > 1) {
        if (tmp.size() <= 16) {
          for (size_t a = 1; a < tmp.size(); ++a) {
            int val = tmp[a];
            size_t b = a;
            while (b > 0 && val < tmp[b - 1]) { tmp[b] = tmp[b - 1]; --b; }
            tmp[b] = val;
          }
        } else {
          std::sort(tmp.begin(), tmp.end());
        }
      }
      revistedNeighbors.insert(revistedNeighbors.end(), tmp.begin(), tmp.end());
      revistedNeighbors.push_back(-1);
      neighborNum.push_back(numLevelNbrs);
      neighborNum.push_back(-1);
      neighbors.swap(nextLevel);
    }
  }
}

// Canon::rankMolAtoms over a View, at the Python defaults
struct HanoiRunner {
  int* mem;
  int* count;
  const int* changed;
  void mv(int dst, int src, int len) {
    if (len == 1) mem[dst] = mem[src];
    else if (len == 2) { const int a = mem[src], b = mem[src + 1]; mem[dst] = a; mem[dst + 1] = b; }
    else if (len > 0) std::memmove(&mem[dst], &mem[src], (size_t)len * sizeof(int));
  }
  template <class Comp>
  bool run(int base, int nel, int temp, Comp& compar) {
    if (nel == 1) { count[mem[base]] = 1; return false; }
    if (nel == 2) {
      const int n1 = mem[base], n2 = mem[base + 1];
      const int stat = (changed[n1] || changed[n2]) ? compar(n1, n2) : 0;
      if (stat == 0) { count[n1] = 2; count[n2] = 0; return false; }
      count[n1] = 1; count[n2] = 1;
      if (stat > 0) { mem[base] = n2; mem[base + 1] = n1; }
      return false;
    }
    int n1 = nel / 2, n2 = nel - n1;
    const int b1 = base, t1 = temp, b2 = base + n1, t2 = temp + n1;
    int s1, s2, ptr;
    bool result;
    if (run(b1, n1, t1, compar)) {
      s2 = run(b2, n2, t2, compar) ? t2 : b2;
      result = false; ptr = base; s1 = t1;
    } else {
      s2 = run(b2, n2, t2, compar) ? t2 : b2;
      result = true; ptr = temp; s1 = b1;
    }
    for (;;) {
      const int a = mem[s1], b = mem[s2];
      const int stat = (changed[a] || changed[b]) ? compar(a, b) : 0;
      const int len1 = count[a], len2 = count[b];
      if (stat == 0) {
        count[a] = len1 + len2;
        count[b] = 0;
        mv(ptr, s1, len1);
        ptr += len1; n1 -= len1;
        if (n1 == 0) { if (ptr != s2) mv(ptr, s2, n2); return result; }
        s1 += len1;
        mv(ptr, s2, len2);
        ptr += len2; n2 -= len2;
        if (n2 == 0) { mv(ptr, s1, n1); return result; }
        s2 += len2;
      } else if (stat < 0 && len1 > 0) {
        mv(ptr, s1, len1);
        ptr += len1; n1 -= len1;
        if (n1 == 0) { if (ptr != s2) mv(ptr, s2, n2); return result; }
        s1 += len1;
      } else if (stat > 0 && len2 > 0) {
        mv(ptr, s2, len2);
        ptr += len2; n2 -= len2;
        if (n2 == 0) { mv(ptr, s1, n1); return result; }
        s2 += len2;
      } else {
        throw std::runtime_error("canonicalRankAtoms: hanoi reached an impossible state");
      }
    }
  }
};

inline std::vector<int> rankMolAtoms(const View& view) {
  const RMolecule& m = view.m;
  const int nAts = (int)m.atoms.size();
  if (nAts == 0) return {};
  auto inRing = [&](int i) { return m.atoms[i].rings > 0; };
  std::vector<CanonAtom> atoms(nAts);
  for (int i = 0; i < nAts; ++i) {
    CanonAtom& ca = atoms[i];
    const RAtom& ra = m.atoms[i];
    ca.index = i;
    ca.map = ra.map;
    ca.element = ra.element;
    ca.isotope = ra.isotope;
    ca.ucharge = (unsigned int)ra.charge;
    ca.ctag = ra.tag;
    const auto& ab = m.atomBonds[i];
    ca.degree = (int)ab.size();
    ca.totalNumHs = ra.hs;
    ca.nbrIds.reserve(ab.size());
    ca.bonds.reserve(ab.size());
    for (int b : ab) {
      const int o = m.other(b, i);
      ca.nbrIds.push_back(o);
      const RBond& bond = m.bonds[b];
      const int bt = bond.aromatic ? (int)AROMATIC : bond.type;
      ca.bonds.push_back({makeBondSortKey(bt, bond.stereo, 0u), o, (uint8_t)bt, (uint8_t)bond.stereo, (uint8_t)bond.stereo});
    }
    if (ca.bonds.size() > 1) {
      stableInsertion(ca.bonds, [](const BondHolder& v, const BondHolder& e) { return greater(v, e); });
    }
  }

  // Track which atoms need updateAtomNeighborIndex (exact lazy cache synced with neighbor index changes)
  std::vector<uint8_t> bondsDirty(nAts, 1);
  auto ensureBonds = [&](int i) {
    if (bondsDirty[i]) {
      updateAtomNeighborIndex(atoms, atoms[i].bonds);
      bondsDirty[i] = 0;
    }
  };

  auto getChiralRank = [&](int i) -> int {
    CanonAtom& ai = atoms[i];
    if (ai.chiralCache >= 0) return ai.chiralCache;
    const int deg = ai.degree;
    const auto& nbrs = ai.nbrIds;
    int res = 0;
    const int ctag = ai.ctag;
    if (ctag == CHI_CW || ctag == CHI_CCW) {
      if (deg == 4) {
        const int r0 = atoms[nbrs[0]].index, r1 = atoms[nbrs[1]].index;
        const int r2 = atoms[nbrs[2]].index, r3 = atoms[nbrs[3]].index;
        if (r0 != r1 && r0 != r2 && r0 != r3 && r1 != r2 && r1 != r3 && r2 != r3) {
          const int inv = (r0 > r1) + (r0 > r2) + (r0 > r3) + (r1 > r2) + (r1 > r3) + (r2 > r3);
          res = ctag == CHI_CW ? 2 : 1;
          if (inv & 1) res = res == 2 ? 1 : 2;
        }
      } else if (deg == 3) {
        const int r0 = atoms[nbrs[0]].index, r1 = atoms[nbrs[1]].index, r2 = atoms[nbrs[2]].index;
        if (r0 != r1 && r0 != r2 && r1 != r2) {
          const int inv = (r0 > r1) + (r0 > r2) + (r1 > r2);
          res = ctag == CHI_CW ? 2 : 1;
          if (inv & 1) res = res == 2 ? 1 : 2;
        }
      } else if (deg <= 8) {
        int perm[8], np = 0;
        for (int k = 0; k < deg; ++k) {
          const int rnk = atoms[nbrs[k]].index;
          bool dup = false;
          for (int p = 0; p < np; ++p) if (perm[p] == rnk) { dup = true; break; }
          if (dup) break;
          perm[np++] = rnk;
        }
        if (np == deg) {
          int sorted[8];
          for (int k = 0; k < deg; ++k) sorted[k] = perm[k];
          std::sort(sorted, sorted + deg);
          const int nswaps = countSwapsChecked(perm, sorted, deg);
          res = ctag == CHI_CW ? 2 : 1;
          if (nswaps % 2) res = res == 2 ? 1 : 2;
        }
      } else {
        std::vector<int> perm;
        perm.reserve(deg);
        for (int nbr : nbrs) {
          int rnk = atoms[nbr].index;
          if (std::find(perm.begin(), perm.end(), rnk) != perm.end()) break;
          perm.push_back(rnk);
        }
        if ((int)perm.size() == deg) {
          std::vector<int> sorted = perm;
          std::sort(sorted.begin(), sorted.end());
          int nswaps = countSwaps(perm, sorted);
          res = ctag == CHI_CW ? 2 : 1;
          if (nswaps % 2) res = res == 2 ? 1 : 2;
        }
      }
    }
    ai.chiralCache = (int8_t)res;
    return res;
  };
  auto cmpInts = [](long long a, long long b) { return a < b ? -1 : 1; };
  bool hasAnyBondStereo = false;
  for (const auto& b : m.bonds) if (b.stereo != STEREONONE) { hasAnyBondStereo = true; break; }
  bool useNbrs = false;
  auto compareNbrLists = [&](int i, int j, bool sizes) {
    ensureBonds(i);
    ensureBonds(j);
    const auto& bi = atoms[i].bonds;
    const auto& bj = atoms[j].bonds;
    const size_t si = bi.size(), sj = bj.size();
    const size_t n = si < sj ? si : sj;
    const BondHolder* pi = bi.data();
    const BondHolder* pj = bj.data();
    if (!hasAnyBondStereo) {
      for (size_t k = 0; k < n; ++k) {
        if (pi[k].sortKey != pj[k].sortKey) return pi[k].sortKey < pj[k].sortKey ? -1 : 1;
      }
    } else {
      for (size_t k = 0; k < n; ++k) {
        int c = compareBonds(pi[k], pj[k]);
        if (c) return c;
      }
    }
    if (sizes && si != sj) return si < sj ? -1 : 1;
    return 0;
  };
  auto ftor = [&](int i, int j) -> int {
    const CanonAtom& ai = atoms[i], &aj = atoms[j];
    if (ai.index != aj.index) return ai.index < aj.index ? -1 : 1;
    if (ai.map != aj.map) return ai.map < aj.map ? -1 : 1;
    if (ai.degree != aj.degree) return ai.degree < aj.degree ? -1 : 1;
    if (ai.element != aj.element) return ai.element < aj.element ? -1 : 1;
    if (ai.isotope != aj.isotope) return ai.isotope < aj.isotope ? -1 : 1;
    if (ai.totalNumHs != aj.totalNumHs) return ai.totalNumHs < aj.totalNumHs ? -1 : 1;
    // RDKit compares the charge as an unsigned int: a negative one is above every positive one
    if (ai.ucharge != aj.ucharge) return ai.ucharge < aj.ucharge ? -1 : 1;
    const int ti = ai.ctag != CHI_UNSPECIFIED ? 1 : 0, tj = aj.ctag != CHI_UNSPECIFIED ? 1 : 0;
    if (ti != tj) return ti < tj ? -1 : 1;
    if (ti && tj) {
      const int ri = getChiralRank(i), rj = getChiralRank(j);
      if (ri != rj) return cmpInts(ri, rj);
    }
    if (useNbrs) return compareNbrLists(i, j, true);
    return 0;
  };
  auto numSwaps = [&](const auto& nbrs, int atomIdx, std::vector<std::pair<int, int>>& result) {
    result.clear();
    const bool isRingAtom = inRing(atomIdx);
    for (const auto& nbr : nbrs) {
      const int nbrIdx = nbr.nbrIdx;
      const int nbrSym = nbr.nbrSymClass();
      if (isRingAtom && atoms[nbrIdx].ctag != CHI_UNSPECIFIED) {
        ensureBonds(nbrIdx);
        const int deg = atoms[nbrIdx].degree;
        bool tooMany = false;
        if (deg <= 8) {
          int seen[8], nSeen = 0, ref[8], probe[8], nProbe = 1;
          probe[0] = atomIdx;
          for (int k = 0; k < deg; ++k) {
            const int nn = atoms[nbrIdx].nbrIds[k];
            ref[k] = nn;
            if (atomIdx != nn) {
              const int idxVal = atoms[nn].index;
              bool dup = false;
              for (int s = 0; s < nSeen; ++s) if (seen[s] == idxVal) { dup = true; break; }
              if (dup) tooMany = true; else seen[nSeen++] = idxVal;
            }
          }
          for (const auto& bond : atoms[nbrIdx].bonds) {
            if (bond.nbrIdx != atomIdx) {
              if (nProbe < deg) probe[nProbe++] = bond.nbrIdx;
              else { tooMany = true; break; }
            }
          }
          if (nProbe != deg) tooMany = true;
          if (tooMany) result.push_back({nbrSym, 0});
          else {
            const int nSwaps = countSwapsChecked(ref, probe, deg);
            const int tag = atoms[nbrIdx].ctag;
            if (tag == CHI_CW) result.push_back({nbrSym, nSwaps % 2 ? 2 : 1});
            else if (tag == CHI_CCW) result.push_back({nbrSym, nSwaps % 2 ? 1 : 2});
          }
        } else {
          std::vector<int> seen, ref, probe = {atomIdx};
          for (int k = 0; k < deg; ++k) {
            int nn = atoms[nbrIdx].nbrIds[k];
            ref.push_back(nn);
            if (atomIdx != nn) {
              if (std::find(seen.begin(), seen.end(), atoms[nn].index) != seen.end()) tooMany = true;
              else seen.push_back(atoms[nn].index);
            }
          }
          for (const auto& bond : atoms[nbrIdx].bonds) if (bond.nbrIdx != atomIdx) probe.push_back(bond.nbrIdx);
          if (probe.size() != ref.size()) tooMany = true;
          if (tooMany) result.push_back({nbrSym, 0});
          else {
            int nSwaps = countSwaps(ref, probe);
            int tag = atoms[nbrIdx].ctag;
            if (tag == CHI_CW) result.push_back({nbrSym, nSwaps % 2 ? 2 : 1});
            else if (tag == CHI_CCW) result.push_back({nbrSym, nSwaps % 2 ? 1 : 2});
          }
        }
      } else {
        result.push_back({nbrSym, 0});
      }
    }
    std::sort(result.begin(), result.end());
  };
  std::vector<std::pair<int, int>> siScratch, sjScratch;
  auto chiralityFtor = [&](int i, int j) -> int {
    int c = compareNbrLists(i, j, false);
    if (c) return c;
    numSwaps(atoms[i].bonds, i, siScratch);
    numSwaps(atoms[j].bonds, j, sjScratch);
    const size_t n = siScratch.size() < sjScratch.size() ? siScratch.size() : sjScratch.size();
    for (size_t k = 0; k < n; ++k) {
      int d = siScratch[k].second - sjScratch[k].second;
      if (d) return d;
    }
    return 0;
  };
  auto symmetryFtor = [&](int i, int j) -> int {
    if (atoms[i].neighborNum < atoms[j].neighborNum) return -1;
    if (atoms[j].neighborNum < atoms[i].neighborNum) return 1;
    if (atoms[i].revistedNeighbors < atoms[j].revistedNeighbors) return -1;
    if (atoms[j].revistedNeighbors < atoms[i].revistedNeighbors) return 1;
    return compareNbrLists(i, j, true);
  };

  // order at [0, n), the hanoi scratch at [n, 2n): a C pointer is an offset, memmove is std::memmove
  std::vector<int> mem(2 * nAts, 0);
  const int T = nAts;
  std::vector<int> count(nAts, 0), next(nAts, 0), changed(nAts, 1);
  std::vector<char> touched(nAts, 0);
  std::vector<int> touchedList;
  touchedList.reserve(nAts);
  int activeset = -1;
  auto move = [&](int dst, int src, int len) { if (len > 0) std::memmove(&mem[dst], &mem[src], (size_t)len * sizeof(int)); };
  HanoiRunner hanoi{mem.data(), count.data(), changed.data()};
  auto refinePartitions = [&](auto& compar) {
    int symclass = 0;
    while (activeset != -1) {
      int partition = activeset;
      activeset = next[partition];
      next[partition] = -2;
      const int len = count[partition];
      const int offset = atoms[partition].index;
      if (hanoi.run(offset, len, T, compar)) move(offset, T, len);
      for (int k = 0; k < len; ++k) changed[mem[offset + k]] = 0;
      int index = mem[offset];
      for (int i = count[index]; i < len; ++i) {
        index = mem[offset + i];
        if (count[index]) symclass = offset + i;
        atoms[index].index = symclass;
        for (int nbor : atoms[index].nbrIds) { changed[nbor] = 1; bondsDirty[nbor] = 1; atoms[nbor].chiralCache = -1; }
      }
      index = mem[offset];
      for (int i = count[index]; i < len; ++i) {
        index = mem[offset + i];
        for (int nbor : atoms[index].nbrIds) {
          const int cls = atoms[nbor].index;
          if (!touched[cls]) { touched[cls] = 1; touchedList.push_back(cls); }
        }
      }
      if (touchedList.size() > 1) std::sort(touchedList.begin(), touchedList.end());
      for (int ii : touchedList) {
        partition = mem[ii];
        if (count[partition] > 1 && next[partition] == -2) { next[partition] = activeset; activeset = partition; }
        touched[ii] = 0;
      }
      touchedList.clear();
    }
  };
  auto activatePartitions = [&]() {
    activeset = -1;
    std::fill(next.begin(), next.end(), -2);
    int i = 0;
    do {
      int j = mem[i];
      if (count[j] > 1) { next[j] = activeset; activeset = j; i += count[j]; }
      else ++i;
    } while (i < nAts);
    for (int k = 0; k < nAts; ++k) { changed[mem[k]] = 1; atoms[k].chiralCache = -1; }
    std::fill(bondsDirty.begin(), bondsDirty.end(), 1);
  };
  auto breakTies = [&](auto& compar) {
    for (int i = 0; i < nAts; ++i) {
      const int partition = mem[i];
      const int oldPart = atoms[partition].index;
      while (count[partition] > 1) {
        const int len = count[partition];
        const int offset = atoms[partition].index + len - 1;
        const int index = mem[offset];
        atoms[index].index = offset;
        count[partition] = len - 1;
        count[index] = 1;
        if (atoms[index].degree < 1) continue;
        for (int nbor : atoms[index].nbrIds) {
          const int cls = atoms[nbor].index;
          if (!touched[cls]) { touched[cls] = 1; touchedList.push_back(cls); }
          changed[nbor] = 1;
          bondsDirty[nbor] = 1;
          atoms[nbor].chiralCache = -1;
        }
        if (touchedList.size() > 1) std::sort(touchedList.begin(), touchedList.end());
        for (int ii : touchedList) {
          const int npart = mem[ii];
          if (count[npart] > 1 && next[npart] == -2) { next[npart] = activeset; activeset = npart; }
          touched[ii] = 0;
        }
        touchedList.clear();
        refinePartitions(compar);
      }
      if (atoms[partition].index != oldPart) --i;
    }
  };

  for (int i = 0; i < nAts; ++i) { atoms[i].index = 0; mem[i] = i; count[i] = 0; }
  count[0] = nAts;
  useNbrs = true;
  activatePartitions();
  refinePartitions(ftor);
  bool ties = false;
  for (int i = 0; i < nAts; ++i) if (!count[i]) ties = true;
  if (ties) { activatePartitions(); refinePartitions(chiralityFtor); }
  ties = false;
  int symRingAtoms = 0, ringAtoms = 0;
  bool branchingRingAtom = false;
  for (int i = 0; i < nAts; ++i) {
    int oi = mem[i];
    if (m.atoms[oi].rings) {
      if (count[oi] > 2) symRingAtoms += count[oi];
      ++ringAtoms;
      if (m.atoms[oi].rings > 1 && count[oi] > 1) branchingRingAtom = true;
    }
    if (!count[i]) ties = true;
  }
  if (ties && ringAtoms > 0 && static_cast<float>(symRingAtoms) / ringAtoms > 0.5 && branchingRingAtom) {
    compareRingAtomsConcerningNumNeighbors(atoms, nAts, inRing);
    activatePartitions();
    refinePartitions(symmetryFtor);
  }
  breakTies(ftor);
  std::vector<int> res(nAts);
  for (int i = 0; i < nAts; ++i) res[mem[i]] = atoms[mem[i]].index;
  return res;
}

}  // namespace canon

struct CanonRanks { std::vector<int> ranks; std::vector<std::string> heavyAtomNames; int heavyCount = 0; };
// canonicalRankAtoms (canon-rank.js): every atom's rank over Chem.AddHs(Chem.MolFromSmiles(smiles)), and each heavy
// atom's name SYMBOL + (rank + 1) in SMILES order
inline CanonRanks canonicalRankAtoms(const std::string& smiles) {
  canon::View view = canon::rdkitView(smiles);
  CanonRanks out;
  out.ranks = canon::rankMolAtoms(view);
  out.heavyCount = view.heavyCount;
  const auto& symbols = elementSymbols();
  out.heavyAtomNames.reserve(view.heavyCount);
  for (size_t i = 0; i < view.m.atoms.size(); ++i) {
    int e = view.m.atoms[i].element;
    if (e == 1) continue;
    out.heavyAtomNames.push_back(upper(e >= 1 && e <= (int)symbols.size() ? symbols[e - 1] : "X") + std::to_string(out.ranks[i] + 1));
  }
  return out;
}

// rdkitBondOrders (rdkit-view.js): each bond 4 where RDKit's aromaticity makes it AROMATIC, else its Kekule order
inline std::vector<int> rdkitBondOrders(const Graph& g) {
  canon::RMolecule m = canon::rdkitMolecule(g);
  std::vector<int> out;
  for (size_t k = 0; k < g.bonds.size(); ++k)
    out.push_back(m.bonds[m.rdOf[k]].type == canon::AROMATIC ? 4 : (int)jsmath::round(g.bonds[k].order));
  return out;
}

}  // namespace lf::chem
