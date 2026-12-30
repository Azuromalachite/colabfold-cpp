// Standalone bit-exact parity and paired benchmark test for rfd4p/featurise/atoms.h.
// Compile (works against both unmodified and optimized atoms.h):
//   c++ -std=c++17 -O2 -ffp-contract=off -Wall -Wextra -Werror -Irfd4p/featurise rfd4p/featurise/atoms_perf_parity_test.cpp -o atoms_perf_parity_test
#include "atoms.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

using namespace rfd4p::atoms;
using std::string;
using std::vector;

static uint64_t gFails = 0;

static void check(bool ok, const char* msg) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++gFails;
  }
}

struct Hasher {
  uint64_t h = 14695981039346656037ULL;
  void bytes(const void* p, size_t n) {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    for (size_t i = 0; i < n; ++i) {
      h ^= b[i];
      h *= 1099511628211ULL;
    }
  }
  template <typename T>
  void pod(const T& v) {
    bytes(&v, sizeof(T));
  }
  void str(const string& s) {
    uint64_t len = s.size();
    pod(len);
    if (len) bytes(s.data(), len);
  }
  template <typename T>
  void vecPod(const vector<T>& v) {
    uint64_t len = v.size();
    pod(len);
    if (len) bytes(v.data(), len * sizeof(T));
  }
  void vecStr(const vector<string>& v) {
    uint64_t len = v.size();
    pod(len);
    for (const auto& s : v) str(s);
  }
};

static uint64_t digestAtomArray(const AtomArray& a) {
  Hasher H;
  H.pod(a.site.n);
  H.pod(a.site.noBFactorColumn);
  H.vecPod(a.site.resId);
  H.vecPod(a.site.hetero);
  H.vecPod(a.site.isPolymer);
  H.vecPod(a.site.isAromatic);
  H.vecPod(a.site.isLeavingAtom);
  H.vecPod(a.site.labelEntityId);
  H.vecPod(a.site.authSeqId);
  H.vecPod(a.site.atomId);
  H.vecPod(a.site.charge);
  H.vecPod(a.site.atomicNumber);
  H.vecPod(a.site.chainType);
  H.vecPod(a.site.x);
  H.vecPod(a.site.y);
  H.vecPod(a.site.z);
  H.vecPod(a.site.bFactor);
  H.vecPod(a.site.occupancy);
  H.vecStr(a.site.chainId);
  H.vecStr(a.site.resName);
  H.vecStr(a.site.atomName);
  H.vecStr(a.site.element);
  H.vecStr(a.site.insCode);
  H.vecStr(a.site.labelAltId);
  H.vecStr(a.site.chemCompType);
  H.vecPod(a.ids.moleculeId);
  H.vecPod(a.ids.chainEntity);
  H.vecPod(a.ids.pnUnitEntity);
  H.vecPod(a.ids.moleculeEntity);
  H.vecPod(a.ids.moleculeIid);
  H.vecStr(a.ids.pnUnitId);
  H.vecStr(a.ids.chainIid);
  H.vecStr(a.ids.pnUnitIid);
  H.vecPod(a.stereo.chiralType);
  H.vecPod(a.stereo.stereogenicBondAtoms);
  H.vecPod(a.isProtein);
  H.vecPod(a.isRna);
  H.vecPod(a.isDna);
  H.vecPod(a.isNucleicAcid);
  H.vecPod(a.isProteinBackbone);
  H.vecPod(a.isRnaBackbone);
  H.vecPod(a.isDnaBackbone);
  H.vecPod(a.isNucleicAcidBackbone);
  H.vecPod(a.isStandardAa);
  H.vecPod(a.isStandardOrUnknownAa);
  H.vecPod(a.isStandardUnknownOrMaskedAa);
  H.vecPod(a.isStandardRna);
  H.vecPod(a.isStandardOrUnknownRna);
  H.vecPod(a.isStandardUnknownOrMaskedRna);
  H.vecPod(a.isStandardDna);
  H.vecPod(a.isStandardOrUnknownDna);
  H.vecPod(a.isStandardUnknownOrMaskedDna);
  H.vecPod(a.atomize);
  H.vecPod(a.isCovalentModification);
  H.vecPod(a.tokenId);
  H.vecPod(a.atomId);
  H.vecPod(a.insertionSourceIdx);
  H.vecPod(a.isUnindexedSource);
  H.vecPod(a.supportsLocalLatent);
  H.vecPod(a.coordToBeNoisedX);
  H.vecPod(a.coordToBeNoisedY);
  H.vecPod(a.coordToBeNoisedZ);
  H.vecPod(a.withinChainSourceResIdx);
  H.pod(a.bonds.size());
  for (const auto& b : a.bonds) {
    H.pod(b.u);
    H.pod(b.v);
    H.pod(b.type);
  }
  H.pod(a.ann.ints.size());
  for (const auto& [k, v] : a.ann.ints) {
    H.str(k);
    H.vecPod(v);
  }
  H.pod(a.ann.strings.size());
  for (const auto& [k, v] : a.ann.strings) {
    H.str(k);
    H.vecStr(v);
  }
  H.pod(a.ann.floats.size());
  for (const auto& [k, v] : a.ann.floats) {
    H.str(k);
    H.vecPod(v);
  }
  return H.h;
}

static uint64_t digestTbf(const TokenBondFeatures& tbf) {
  Hasher H;
  H.pod(tbf.n);
  H.vecPod(tbf.bondMask);
  H.vecPod(tbf.isAromatic);
  H.vecPod(tbf.bondOrder);
  H.vecPod(tbf.pathLength);
  H.vecPod(tbf.canonical);
  return H.h;
}

static void pushAtom(AtomArray& a, const char* chain, int chainType, int isPoly,
                     int resId, const char* resName, const char* atomName,
                     const char* elem, double x, double y, double z,
                     int isHetero = 0, int isLeaving = 0,
                     const char* entityId = "1", const char* entityType = "polymer") {
  const int ent = entityId[0] - '0';
  a.site.chainId.push_back(chain);
  a.site.resId.push_back(resId);
  a.site.authSeqId.push_back(resId);
  a.site.atomId.push_back((int)a.site.n + 1);
  a.site.labelEntityId.push_back(ent);
  a.site.charge.push_back(0);
  a.site.atomicNumber.push_back(elem[0] == 'N' ? 7 : elem[0] == 'O' ? 8 : elem[0] == 'P' ? 15 : elem[0] == 'S' ? 16 : (elem[0] == 'H' || elem[0] == 'h' || elem[0] == 'D' || elem[0] == 'd') ? 1 : 6);
  a.site.resName.push_back(resName);
  a.site.atomName.push_back(atomName);
  a.site.element.push_back(elem);
  a.site.insCode.push_back("");
  a.site.labelAltId.push_back("");
  a.site.chemCompType.push_back(entityType);
  a.site.hetero.push_back((uint8_t)isHetero);
  a.site.isPolymer.push_back((uint8_t)isPoly);
  a.site.isAromatic.push_back(0);
  a.site.isLeavingAtom.push_back((uint8_t)isLeaving);
  a.site.chainType.push_back(chainType);
  a.site.x.push_back(x);
  a.site.y.push_back(y);
  a.site.z.push_back(z);
  a.site.bFactor.push_back(20.0 + (double)(resId % 17) * 0.25);
  a.site.occupancy.push_back(1.0);
  a.ids.chainIid.push_back(chain);
  a.ids.pnUnitId.push_back(chain);
  a.ids.pnUnitIid.push_back(chain);
  a.ids.moleculeId.push_back(ent);
  a.ids.chainEntity.push_back(ent);
  a.ids.pnUnitEntity.push_back(ent);
  a.ids.moleculeEntity.push_back(ent);
  a.ids.moleculeIid.push_back(ent);
  a.stereo.chiralType.push_back(0);
  a.stereo.stereogenicBondAtoms.push_back(0);
  ++a.site.n;
}

static AtomArray buildComplex(int nProtRes, int nRnaRes, int nDnaRes, int nLigAtoms,
                              bool withConds, bool withGaps, bool withStrangeNames) {
  static const char* kAa[23] = {
      "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS",
      "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL", "UNK", "<M>", "MSE"};
  static const char* kProtAtoms[10] = {"N", "CA", "C", "O", "CB", "CG", "CD", "OD1", "H", "d"};
  static const char* kRna[6] = {"A", "C", "G", "U", "N", "<M>"};
  static const char* kDna[6] = {"DA", "DC", "DG", "DT", "DN", "<M>"};
  static const char* kNaAtoms[14] = {
      "P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "O2'", "C1'", "OP3", "H"};

  AtomArray a;
  auto addBond = [&](int u, int v, int t) {
    if (u >= 0 && v >= 0 && u != v) a.bonds.push_back({std::min(u, v), std::max(u, v), t});
  };

  int prevC = -1;
  int resId = 1;
  for (int r = 0; r < nProtRes; ++r) {
    if (withGaps && r > 0 && r % 19 == 0) {
      resId += 5;
      prevC = -1;
    }
    const char* rn = kAa[r % 23];
    const int ct = (r % 11 == 0) ? rfd4p::tables::CT_POLYPEPTIDE_D : rfd4p::tables::CT_POLYPEPTIDE_L;
    const char* ch = (r < nProtRes / 2) ? "A" : "B";
    if (r == nProtRes / 2) {
      resId = 1;
      prevC = -1;
    }
    int base = (int)a.n();
    int nAt = (r % 3 == 0) ? 10 : 8;
    for (int k = 0; k < nAt; ++k) {
      const char* an = (withStrangeNames && r % 17 == 0 && k == 7) ? "  LONGATOMNAME  " : kProtAtoms[k];
      const char* el = (k == 8) ? "H" : (k == 9) ? "d" : (k == 0) ? "N" : (k == 3 || k == 7) ? "O" : "C";
      if (withStrangeNames && r % 13 == 0 && k == 5) an = " CA ";
      double px = (double)r * 3.8 + (double)k * 0.65;
      double py = std::sin((double)r * 0.13 + (double)k * 0.37) * 8.0;
      double pz = std::cos((double)r * 0.09 - (double)k * 0.21) * 6.0;
      pushAtom(a, ch, ct, 1, resId, rn, an, el, px, py, pz, (r % 23 == 22) ? 1 : 0, 0,
               (r < nProtRes / 2) ? "1" : "2", "polymer");
    }
    if (r == nProtRes - 1) {
      pushAtom(a, ch, ct, 1, resId, rn, "OXT", "O", (double)r * 3.8 + 7.0, 0.0, 0.0, 0, 1, "2", "polymer");
    }
    // Backbone + sidechain bonds
    addBond(base, base + 1, 1);
    addBond(base + 1, base + 2, 1);
    addBond(base + 2, base + 3, 2);
    addBond(base + 1, base + 4, 1);
    addBond(base + 4, base + 5, 1);
    addBond(base + 5, base + 6, 1);
    addBond(base + 6, base + 7, 1);
    if (prevC >= 0) addBond(prevC, base, 1);
    // Occasional disulfide/crosslink
    if (r > 6 && r % 29 == 0) addBond(base + 4, base - 24, 1);
    prevC = base + 2;
    ++resId;
  }

  int prevO3 = -1;
  resId = 1;
  for (int r = 0; r < nRnaRes; ++r) {
    if (withGaps && r > 0 && r % 15 == 0) {
      resId += 3;
      prevO3 = -1;
    }
    const char* rn = kRna[r % 6];
    const int ct = (r % 9 == 0) ? rfd4p::tables::CT_DNA_RNA_HYBRID : rfd4p::tables::CT_RNA;
    int base = (int)a.n();
    for (int k = 0; k < 14; ++k) {
      const char* el = (k == 0) ? "P" : (k == 13) ? "h" : (k == 1 || k == 2 || k == 3 || k == 6 || k == 8 || k == 10 || k == 12) ? "O" : "C";
      pushAtom(a, "C", ct, 1, resId, rn, kNaAtoms[k], el,
               12.0 + (double)r * 5.1, (double)k * 0.45, std::sin((double)r * 0.25) * 3.0,
               0, 0, "3", "polymer");
    }
    addBond(base, base + 3, 1);
    addBond(base + 3, base + 4, 1);
    addBond(base + 4, base + 5, 1);
    addBond(base + 5, base + 7, 1);
    addBond(base + 7, base + 8, 1);
    if (prevO3 >= 0) addBond(prevO3, base, 1);
    prevO3 = base + 8;
    ++resId;
  }

  prevO3 = -1;
  resId = 1;
  for (int r = 0; r < nDnaRes; ++r) {
    const char* rn = kDna[r % 6];
    int base = (int)a.n();
    for (int k = 0; k < 12; ++k) {
      const char* el = (k == 0) ? "P" : (k == 1 || k == 2 || k == 3 || k == 6 || k == 8 || k == 10) ? "O" : "C";
      pushAtom(a, "D", rfd4p::tables::CT_DNA, 1, resId, rn, kNaAtoms[k], el,
               -15.0 + (double)r * 5.2, -6.0 + (double)k * 0.4, std::cos((double)r * 0.2) * 3.0,
               0, 0, "4", "polymer");
    }
    addBond(base, base + 3, 1);
    addBond(base + 3, base + 4, 1);
    addBond(base + 4, base + 5, 1);
    addBond(base + 5, base + 7, 1);
    addBond(base + 7, base + 8, 1);
    if (prevO3 >= 0) addBond(prevO3, base, 1);
    prevO3 = base + 8;
    ++resId;
  }

  int ligBase = (int)a.n();
  for (int k = 0; k < nLigAtoms; ++k) {
    static const char* kLigEl[4] = {"C", "N", "O", "S"};
    char an[8];
    std::snprintf(an, sizeof(an), "%s%d", kLigEl[k % 4], k % 30);
    pushAtom(a, "L", rfd4p::tables::CT_NON_POLYMER, 0, 1, "LIG", an, kLigEl[k % 4],
             30.0 + (double)k * 0.5, 12.0 + std::sin((double)k) * 2.0, -5.0,
             1, 0, "5", "non-polymer");
    if (k > 0) addBond(ligBase + k - 1, ligBase + k, (k % 5 == 0) ? 5 : 1);
  }
  if (nLigAtoms >= 6 && nProtRes >= 2) {
    // Covalent link between ligand and protein residue 1
    addBond(ligBase, 1, 1);
  }

  const size_t n = a.n();
  a.coordToBeNoisedX.resize(n);
  a.coordToBeNoisedY.resize(n);
  a.coordToBeNoisedZ.resize(n);
  for (size_t i = 0; i < n; ++i) {
    a.coordToBeNoisedX[i] = a.site.x[i];
    a.coordToBeNoisedY[i] = a.site.y[i];
    a.coordToBeNoisedZ[i] = a.site.z[i];
  }
  if (withConds) {
    vector<double> crd(n * 3, std::numeric_limits<double>::quiet_NaN());
    vector<string> seq(n, "<M>");
    vector<int> grp(n, 0);
    vector<double> probA(n, std::numeric_limits<double>::quiet_NaN());
    vector<double> probG(n, std::numeric_limits<double>::quiet_NaN());
    for (size_t i = 0; i < n; ++i) {
      const bool hasCoordHere = (i % 23 < 5);
      if (hasCoordHere) {
        crd[i * 3] = a.site.x[i] + 0.125;
        crd[i * 3 + 1] = a.site.y[i] - 0.25;
        crd[i * 3 + 2] = a.site.z[i] + 0.5;
      }
      if (a.site.resId[i] % 7 == 0) seq[i] = a.site.resName[i];
      grp[i] = (a.site.resId[i] % 3 == 0) ? 1 : 0;
    }
    // Set non-conflicting sequence probabilities on residues that are pure polymer & unconditioned.
    for (size_t i = 0; i < n; ) {
      size_t j = i + 1;
      while (j < n && a.ids.chainIid[j] == a.ids.chainIid[i] && a.site.resId[j] == a.site.resId[i]) ++j;
      bool anyCrd = false, anySeq = false, allPoly = true;
      for (size_t k = i; k < j; ++k) {
        if (std::isfinite(crd[k * 3])) anyCrd = true;
        if (seq[k] != "<M>") anySeq = true;
        if (!a.site.isPolymer[k]) allPoly = false;
      }
      const string& rn = a.site.resName[i];
      const bool okRes = allPoly && conditionableResidues().count(rn) > 0;
      if (okRes && !anyCrd && !anySeq) {
        if (a.site.resId[i] % 11 == 0) for (size_t k = i; k < j; ++k) probA[k] = 0.25;
        else if (a.site.resId[i] % 13 == 0) for (size_t k = i; k < j; ++k) probG[k] = 0.5;
      }
      i = j;
    }
    a.ann.floats["condition_coordinate_1_atom"] = std::move(crd);
    a.ann.strings["condition_sequence_1_residue"] = std::move(seq);
    a.ann.ints["condition_index-group_1_token"] = std::move(grp);
    a.ann.floats["condition_sequence-probability-ALA_1_residue"] = std::move(probA);
    a.ann.floats["condition_sequence-probability-GLY_1_residue"] = std::move(probG);
  }
  // Extra 3-wide float annotation to exercise slice(indices)
  vector<double> extra3(n * 3);
  for (size_t i = 0; i < n * 3; ++i) extra3[i] = (double)i * 0.03125;
  a.ann.floats["condition_extra_coord_1_atom"] = std::move(extra3);
  return a;
}

static void buildGraph(int nNodes, int nDupSources, vector<int>& tok1, vector<int>& tok2, vector<int>& sources) {
  tok1.clear();
  tok2.clear();
  sources.clear();
  // 3 disconnected components with chains, rings, and cross-links.
  int c1 = nNodes / 2;
  int c2 = (nNodes * 3) / 4;
  for (int i = 0; i + 1 < c1; ++i) {
    tok1.push_back(i);
    tok2.push_back(i + 1);
    if (i % 13 == 0 && i + 7 < c1) {
      tok1.push_back(i);
      tok2.push_back(i + 7);
    }
  }
  for (int i = c1; i + 1 < c2; ++i) {
    tok1.push_back(i);
    tok2.push_back(i + 1);
    if (i % 9 == 0 && i + 5 < c2) {
      tok1.push_back(i);
      tok2.push_back(i + 5);
    }
  }
  // Third component has no edges (isolated nodes via sources) plus a few short edges.
  for (int i = c2; i + 1 < nNodes; i += 4) {
    tok1.push_back(i);
    tok2.push_back(i + 1);
  }
  for (int i = 0; i < nNodes; i += 2) sources.push_back(i);
  for (int d = 0; d < nDupSources; ++d) sources.push_back((d * 7) % nNodes);
}

static void runParity() {
  // 1. Empty array edge cases
  {
    AtomArray empty;
    ensureChemicalFlags(empty);
    filterUnwantedAtoms(empty);
    annotateCovalentModificationsAndAtomize(empty);
    addSupportsLocalLatentAnnotation(empty);
    finalizeAndCanonicalizeSequenceConditioning(empty);
    auto slots = buildAtom37Slots(empty);
    auto pl = computeTokenPathLengths({}, {}, {}, 64);
    auto tbf = computeTokenBondFeatures(empty, 64, true);
    check(empty.n() == 0 && slots.empty() && pl.empty() && tbf.n == 0, "empty array");
  }

  // 2. Full realistic complex pipeline parity digests
  AtomArray a = buildComplex(80, 24, 20, 18, true, true, true);
  ensureChemicalFlags(a);
  std::printf("DIG ensureChemicalFlags=%016llx\n", (unsigned long long)digestAtomArray(a));

  // Verify embedded NUL & >4-char atom names stay safe in buildAtom37Slots
  {
    AtomArray edge = buildComplex(4, 2, 2, 2, false, false, true);
    string nulName("CA\0X", 4);
    edge.site.atomName[1] = nulName;
    ensureChemicalFlags(edge);
    auto sEdge = buildAtom37Slots(edge);
    Hasher H;
    H.vecPod(sEdge);
    std::printf("DIG buildAtom37Slots_edge=%016llx\n", (unsigned long long)H.h);
  }

  filterUnwantedAtoms(a);
  ensureChemicalFlags(a);
  std::printf("DIG filterUnwantedAtoms=%016llx\n", (unsigned long long)digestAtomArray(a));

  // slice(indices) & slice(from, to) & concat
  {
    vector<int> idx;
    idx.reserve(a.n());
    for (int i = (int)a.n() - 1; i >= 0; i -= 2) idx.push_back(i);
    AtomArray s1 = slice(a, idx);
    AtomArray s2 = slice(a, 5, (int)a.n() / 2);
    AtomArray cat = concat({s1, s2});
    std::printf("DIG slice_indices=%016llx\n", (unsigned long long)digestAtomArray(s1));
    std::printf("DIG slice_range=%016llx\n", (unsigned long long)digestAtomArray(s2));
    std::printf("DIG concat=%016llx\n", (unsigned long long)digestAtomArray(cat));
  }

  annotateCovalentModificationsAndAtomize(a);
  std::printf("DIG annotateCovMod=%016llx\n", (unsigned long long)digestAtomArray(a));

  addGlobalTokenIdAnnotation(a);
  addGlobalAtomIdAnnotation(a);
  finalizeAndCanonicalizeSequenceConditioning(a);
  std::printf("DIG finalizeSeqCond=%016llx\n", (unsigned long long)digestAtomArray(a));

  addSupportsLocalLatentAnnotation(a);
  std::printf("DIG addSupportsLocalLatent=%016llx\n", (unsigned long long)digestAtomArray(a));

  // centerAndFeaturizeCentroid with & without coord conditioning
  {
    AtomArray c1 = a;
    auto cen1 = centerAndFeaturizeCentroid(c1);
    Hasher H1;
    H1.pod(cen1.v[0]); H1.pod(cen1.v[1]); H1.pod(cen1.v[2]);
    H1.pod(cen1.shift[0]); H1.pod(cen1.shift[1]); H1.pod(cen1.shift[2]);
    H1.pod(digestAtomArray(c1));
    std::printf("DIG centroid_cond=%016llx\n", (unsigned long long)H1.h);

    AtomArray c2 = buildComplex(30, 8, 6, 4, false, false, false);
    ensureChemicalFlags(c2);
    auto cen2 = centerAndFeaturizeCentroid(c2);
    Hasher H2;
    H2.pod(cen2.v[0]); H2.pod(cen2.v[1]); H2.pod(cen2.v[2]);
    H2.pod(cen2.shift[0]); H2.pod(cen2.shift[1]); H2.pod(cen2.shift[2]);
    H2.pod(digestAtomArray(c2));
    std::printf("DIG centroid_nocond=%016llx\n", (unsigned long long)H2.h);
  }

  // buildAtom37Slots
  {
    auto slots = buildAtom37Slots(a);
    Hasher H;
    H.vecPod(slots);
    std::printf("DIG buildAtom37Slots=%016llx\n", (unsigned long long)H.h);
  }

  // computeTokenPathLengths (cutoff=0, 8, 64, duplicate sources, isolated nodes)
  {
    vector<int> t1, t2, src;
    buildGraph(180, 25, t1, t2, src);
    for (int cutoff : {0, 8, 64}) {
      auto d = computeTokenPathLengths(t1, t2, src, cutoff);
      Hasher H;
      H.vecPod(d);
      std::printf("DIG pathLen_c%d=%016llx\n", cutoff, (unsigned long long)H.h);
    }
  }

  // computeTokenBondFeatures: direct path (fillResIdGaps=false/true) + borrower path
  {
    a.insertionSourceIdx.assign(a.n(), -1);
    auto tbf0 = computeTokenBondFeatures(a, 64, false);
    auto tbf1 = computeTokenBondFeatures(a, 64, true);
    std::printf("DIG tbf_nogap=%016llx\n", (unsigned long long)digestTbf(tbf0));
    std::printf("DIG tbf_gap=%016llx\n", (unsigned long long)digestTbf(tbf1));

    // Borrower path (virtual tokens copying rows from direct tokens)
    AtomArray b = a;
    auto bounds = tokenStarts(b);
    size_t nTok = bounds.size() - 1;
    b.insertionSourceIdx.assign(b.n(), -1);
    if (nTok > 12) {
      for (size_t t = nTok - 6; t < nTok; ++t) {
        int srcTok = (int)(t - (nTok - 6));
        for (int i = bounds[t]; i < bounds[t + 1]; ++i) b.insertionSourceIdx[i] = srcTok;
      }
    }
    auto tbfB = computeTokenBondFeatures(b, 64, true);
    std::printf("DIG tbf_borrow=%016llx\n", (unsigned long long)digestTbf(tbfB));
  }

  if (gFails != 0) {
    std::fprintf(stderr, "PARITY FAILED: %llu failures\n", (unsigned long long)gFails);
    std::exit(1);
  }
  std::printf("PARITY OK (0 failures)\n");
}

template <typename Fn>
static double benchUs(int warmup, int iters, Fn&& fn, volatile uint64_t& sink) {
  for (int i = 0; i < warmup; ++i) sink ^= fn();
  vector<double> samples;
  samples.reserve(iters);
  for (int i = 0; i < iters; ++i) {
    auto t0 = std::chrono::steady_clock::now();
    uint64_t v = fn();
    auto t1 = std::chrono::steady_clock::now();
    sink ^= v;
    samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
  }
  std::sort(samples.begin(), samples.end());
  return samples[samples.size() / 2];
}

template <typename Setup, typename Fn>
static double benchMutUs(int warmup, int iters, Setup&& setup, Fn&& fn, volatile uint64_t& sink) {
  for (int i = 0; i < warmup; ++i) {
    auto state = setup();
    sink ^= fn(state);
  }
  vector<double> samples;
  samples.reserve(iters);
  for (int i = 0; i < iters; ++i) {
    auto state = setup();
    auto t0 = std::chrono::steady_clock::now();
    uint64_t v = fn(state);
    auto t1 = std::chrono::steady_clock::now();
    sink ^= v;
    samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
  }
  std::sort(samples.begin(), samples.end());
  return samples[samples.size() / 2];
}

static void runBench() {
  volatile uint64_t sink = 0;
  AtomArray raw = buildComplex(800, 120, 100, 64, true, true, true);
  AtomArray rawFlagged = raw;
  ensureChemicalFlags(rawFlagged);
  AtomArray clean = rawFlagged;
  filterUnwantedAtoms(clean);
  ensureChemicalFlags(clean);
  annotateCovalentModificationsAndAtomize(clean);
  addGlobalTokenIdAnnotation(clean);
  addGlobalAtomIdAnnotation(clean);

  AtomArray noCond = buildComplex(800, 120, 100, 64, false, false, false);
  ensureChemicalFlags(noCond);

  vector<int> revIdx;
  revIdx.reserve(clean.n());
  for (int i = (int)clean.n() - 1; i >= 0; --i) revIdx.push_back(i);

  vector<int> t1, t2, src;
  buildGraph(600, 40, t1, t2, src);

  AtomArray seqReady = clean;
  // Clear synthetic probabilities on residues that became atomized after covalent-mod annotation.
  {
    auto clearAtomized = [&](const char* key) {
      auto it = seqReady.ann.floats.find(key);
      if (it == seqReady.ann.floats.end()) return;
      for (size_t i = 0; i < seqReady.n(); ++i) {
        if (seqReady.atomize[i] || seqReady.isCovalentModification[i]) {
          it->second[i] = std::numeric_limits<double>::quiet_NaN();
        }
      }
    };
    clearAtomized("condition_sequence-probability-ALA_1_residue");
    clearAtomized("condition_sequence-probability-GLY_1_residue");
  }

  auto printRow = [](const char* name, double us) {
    std::printf("BENCH %-28s %10.2f us\n", name, us);
  };

  printRow("ensureChemicalFlags", benchUs(5, 31, [&] {
    ensureChemicalFlags(clean);
    return (uint64_t)clean.isStandardUnknownOrMaskedAa.back() + clean.isNucleicAcidBackbone[100];
  }, sink));

  printRow("buildAtom37Slots", benchUs(5, 31, [&] {
    auto s = buildAtom37Slots(clean);
    return (uint64_t)(s.front() + s[s.size() / 2] + s.back());
  }, sink));

  printRow("computeTokenPathLengths", benchUs(3, 15, [&] {
    auto d = computeTokenPathLengths(t1, t2, src, 64);
    return (uint64_t)d[d.size() / 3] + (uint64_t)d.back();
  }, sink));

  printRow("computeTokenBondFeatures", benchUs(2, 9, [&] {
    auto tbf = computeTokenBondFeatures(clean, 64, true);
    return (uint64_t)tbf.pathLength[tbf.pathLength.size() / 2] + tbf.bondMask.back();
  }, sink));

  printRow("slice_indices", benchUs(3, 15, [&] {
    auto s = slice(clean, revIdx);
    return (uint64_t)s.n() + (uint64_t)s.bonds.size();
  }, sink));

  printRow("filterUnwantedAtoms", benchMutUs(3, 15, [&] { return rawFlagged; }, [&](AtomArray& tmp) {
    filterUnwantedAtoms(tmp);
    return (uint64_t)tmp.n();
  }, sink));

  printRow("centroid_nocond", benchMutUs(5, 31, [&] { return noCond; }, [&](AtomArray& tmp) {
    auto c = centerAndFeaturizeCentroid(tmp);
    uint64_t b = 0;
    std::memcpy(&b, &c.shift[0], sizeof(double));
    return b;
  }, sink));

  printRow("finalizeSeqCond", benchMutUs(3, 15, [&] { return seqReady; }, [&](AtomArray& tmp) {
    finalizeAndCanonicalizeSequenceConditioning(tmp);
    return (uint64_t)tmp.ann.strings["condition_sequence_1_residue"].back().size();
  }, sink));

  printRow("annotateCovMod", benchMutUs(5, 31, [&] { return clean; }, [&](AtomArray& tmp) {
    annotateCovalentModificationsAndAtomize(tmp);
    return (uint64_t)tmp.atomize.back();
  }, sink));

  (void)sink;
}

}  // namespace

int main(int argc, char** argv) {
  bool benchOnly = false;
  bool parityOnly = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--bench-only") == 0) benchOnly = true;
    else if (std::strcmp(argv[i], "--parity-only") == 0) parityOnly = true;
  }
  if (!benchOnly) runParity();
  if (!parityOnly) runBench();
  return 0;
}
