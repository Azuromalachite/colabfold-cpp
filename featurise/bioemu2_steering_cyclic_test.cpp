// Offline regression test for cyclic peptide and cyclic DNA/RNA head-to-tail
// ring-closure bond and cross-ring angle recognition in BioEmu2 steering tables.
#include "bioemu2_physicality.h"
#include "bioemu2_steering.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

using namespace lf::bioemu2;

namespace {

int gFail = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++gFail;
  }
}

bool near(double a, double b, double eps = 1e-9) {
  return std::fabs(a - b) <= eps;
}

Stereo makeStereo() {
  Stereo s;
  // Distinct link references for PEPTIDE, GLY, PRO_TRANS, PRO_CIS, and NA.
  s.linkBonds["PEPTIDE"]["C_N"] = {1.331, 0.014};
  s.linkBonds["GLY"]["C_N"] = {1.326, 0.013};
  s.linkBonds["PRO_TRANS"]["C_N"] = {1.341, 0.016};
  s.linkBonds["PRO_CIS"]["C_N"] = {1.345, 0.018};
  s.linkBonds["NA"]["O3'_P"] = {1.607, 0.012};

  s.linkAngles["PEPTIDE"]["CA_C_N"] = {116.2, 2.0};
  s.linkAngles["PEPTIDE"]["N_C_O"] = {123.0, 1.6};
  s.linkAngles["PEPTIDE"]["C_N_CA"] = {121.7, 1.8};

  s.linkAngles["GLY"]["CA_C_N"] = {116.4, 2.1};
  s.linkAngles["GLY"]["N_C_O"] = {122.6, 1.5};
  s.linkAngles["GLY"]["C_N_CA"] = {120.6, 1.7};

  s.linkAngles["PRO_TRANS"]["CA_C_N"] = {116.9, 1.9};
  s.linkAngles["PRO_TRANS"]["N_C_O"] = {121.9, 1.5};
  s.linkAngles["PRO_TRANS"]["C_N_CA"] = {120.9, 1.6};
  s.linkAngles["PRO_TRANS"]["C_N_CD"] = {126.8, 1.8};

  s.linkAngles["PRO_CIS"]["CA_C_N"] = {117.5, 2.2};
  s.linkAngles["PRO_CIS"]["N_C_O"] = {121.4, 1.7};
  s.linkAngles["PRO_CIS"]["C_N_CA"] = {126.0, 2.0};

  s.linkAngles["NA"]["C3'_O3'_P"] = {119.7, 2.4};
  s.linkAngles["NA"]["O3'_P_O5'"] = {104.0, 1.9};
  s.linkAngles["NA"]["O3'_P_OP1"] = {108.1, 1.7};
  s.linkAngles["NA"]["O3'_P_OP2"] = {108.3, 1.7};

  for (const char* res : {"ALA", "GLY", "PRO", "ASP", "LYS"}) {
    s.bonds[res]["CA_N"] = {1.458, 0.019};
    s.bonds[res]["C_CA"] = {1.525, 0.021};
    s.bonds[res]["C_O"] = {1.231, 0.020};
    s.angles[res]["C_CA_N"] = {111.2, 2.8};
    s.angles[res]["CA_C_O"] = {120.8, 1.7};
  }
  s.bonds["PRO"]["CD_N"] = {1.473, 0.018};
  s.angles["PRO"]["CA_N_CD"] = {112.0, 1.5};
  for (const char* na : {"A", "DA"}) {
    s.bonds[na]["O5'_P"] = {1.593, 0.015};
    s.bonds[na]["OP1_P"] = {1.485, 0.012};
    s.bonds[na]["OP2_P"] = {1.485, 0.012};
    s.bonds[na]["C3'_O3'"] = {1.422, 0.014};
  }
  return s;
}

int protRestype(const std::string& res) {
  if (res == "ALA") return 2;
  if (res == "ASP") return 5;
  if (res == "GLY") return 9;
  if (res == "LYS") return 13;
  if (res == "PRO") return 16;
  return UNK_PROT;
}

int addProteinResidue(Features& F, int asym, int entity, int resIdx, const std::string& label, int tokIdx) {
  const int base = (int)F.names.size();
  std::vector<std::pair<std::string, int>> atoms = {{"N", 7}, {"CA", 6}, {"C", 6}, {"O", 8}};
  if (label == "PRO") atoms.push_back({"CD", 6});
  if (label == "ASP") atoms.push_back({"CG", 6});
  if (label == "LYS") atoms.push_back({"NZ", 7});
  const int rt = protRestype(label);
  for (const auto& [nm, el] : atoms) {
    F.names.push_back(nm);
    F.labels.push_back(label);
    F.residueIdx.push_back(resIdx);
    F.atomAsym.push_back(asym);
    F.molType.push_back(PROTEIN);
    F.residueType.push_back(rt);
    F.tokenIdxAtAtom.push_back(tokIdx);
    F.element.push_back(el);
  }
  F.ints["asym_id"].push_back(asym);
  F.ints["entity_id"].push_back(entity);
  F.ints["residue_index"].push_back(resIdx);
  return base;
}

int addNucleicResidue(Features& F, int asym, int entity, int resIdx, int mol, int tokIdx) {
  const int base = (int)F.names.size();
  const int rt = (mol == RNA) ? 23 : 28;  // A or DA
  const std::string lbl = (mol == RNA) ? "A" : "DA";
  const std::vector<std::pair<std::string, int>> atoms = {
      {"P", 15}, {"OP1", 8}, {"OP2", 8}, {"O5'", 8}, {"C5'", 6}, {"C4'", 6}, {"C3'", 6}, {"O3'", 8}};
  for (const auto& [nm, el] : atoms) {
    F.names.push_back(nm);
    F.labels.push_back(lbl);
    F.residueIdx.push_back(resIdx);
    F.atomAsym.push_back(asym);
    F.molType.push_back(mol);
    F.residueType.push_back(rt);
    F.tokenIdxAtAtom.push_back(tokIdx);
    F.element.push_back(el);
  }
  F.ints["asym_id"].push_back(asym);
  F.ints["entity_id"].push_back(entity);
  F.ints["residue_index"].push_back(resIdx);
  return base;
}

void finalizeFeatures(Features& F) {
  F.atoms = (int)F.names.size();
  F.atomsPadded = F.atoms;
  F.tokens = (int)F.ints["asym_id"].size();
}

int findAtom(const Features& F, int resIdx, const std::string& name) {
  for (size_t i = 0; i < F.names.size(); ++i)
    if (F.residueIdx[i] == resIdx && F.names[i] == name) return (int)i;
  return -1;
}

bool findBondRef(const SteeringTables& T, int a, int b, Ref3& out, float& lo, float& hi) {
  const auto& idx = T.ints.at("bond_index");
  const auto& ref = T.doubles.at("bond_ref");
  const auto& blo = T.floats.at("bond_lower");
  const auto& bhi = T.floats.at("bond_upper");
  const size_t nb = idx.size() / 2;
  const int u = std::min(a, b), v = std::max(a, b);
  int hits = 0;
  for (size_t k = 0; k < nb; ++k) {
    if (idx[k] == u && idx[nb + k] == v) {
      out = {ref[3 * k], ref[3 * k + 1], ref[3 * k + 2]};
      lo = blo[k];
      hi = bhi[k];
      ++hits;
    }
  }
  check(hits <= 1, "bond_index has no duplicate entry for queried pair");
  return hits == 1;
}

bool findAngleRef(const SteeringTables& T, int i, int c, int k, Ref3& out, float& lo, float& hi) {
  const auto& idx = T.ints.at("angle_index");
  const auto& ref = T.doubles.at("angle_ref");
  const auto& alo = T.floats.at("angle_lower");
  const auto& ahi = T.floats.at("angle_upper");
  const size_t na = idx.size() / 3;
  const int u = std::min(i, k), v = std::max(i, k);
  int hits = 0;
  for (size_t a = 0; a < na; ++a) {
    if (idx[a] == u && idx[na + a] == v && idx[2 * na + a] == c) {
      out = {ref[3 * a], ref[3 * a + 1], ref[3 * a + 2]};
      lo = alo[a];
      hi = ahi[a];
      ++hits;
    }
  }
  check(hits <= 1, "angle_index has no duplicate entry for queried triple");
  return hits == 1;
}

void testCyclicPeptide(const Stereo& stereo, const std::string& firstRes, const std::string& bucket) {
  Features F;
  const int L = 6;
  for (int r = 0; r < L; ++r)
    addProteinResidue(F, 0, 0, r, r == 0 ? firstRes : "ALA", r);
  finalizeFeatures(F);

  const int firstN = findAtom(F, 0, "N");
  const int firstCA = findAtom(F, 0, "CA");
  const int lastCA = findAtom(F, L - 1, "CA");
  const int lastC = findAtom(F, L - 1, "C");
  const int lastO = findAtom(F, L - 1, "O");
  F.bondIndex.push_back({lastC, firstN});

  SteeringTables T = steeringTables(F, stereo, nullptr);
  Ref3 r;
  float lo = 0.f, hi = 0.f;
  const Reference& expBond = stereo.linkBonds.at(bucket).at("C_N");
  check(findBondRef(T, lastC, firstN, r, lo, hi), "cyclic peptide: ring-closure C-N bond present");
  check(near(r[0], expBond[0]) && near(r[1], expBond[0]) && near(r[2], expBond[1]),
        "cyclic peptide: ring-closure C-N bond uses link bucket reference");
  auto [expLo, expHi] = geometryBounds({expBond[0], expBond[0], expBond[1]}, 10.0, false);
  check(lo == expLo && hi == expHi, "cyclic peptide: ring-closure C-N bounds match link reference");

  const struct { int i, c, k; const char* key; } crossAngles[] = {
      {lastCA, lastC, firstN, "CA_C_N"},
      {lastO, lastC, firstN, "N_C_O"},
      {lastC, firstN, firstCA, "C_N_CA"},
  };
  for (const auto& ca : crossAngles) {
    const Reference& expAng = stereo.linkAngles.at(bucket).at(ca.key);
    float alo = 0.f, ahi = 0.f;
    check(findAngleRef(T, ca.i, ca.c, ca.k, r, alo, ahi), "cyclic peptide: cross-ring angle present");
    check(near(r[0], expAng[0]) && near(r[1], expAng[0]) && near(r[2], expAng[1]),
          "cyclic peptide: cross-ring angle uses link bucket reference");
    auto [expALo, expAHi] = geometryBounds({expAng[0], expAng[0], expAng[1]}, 10.0, true);
    check(alo == expALo && ahi == expAHi, "cyclic peptide: cross-ring angle bounds match link reference");
  }
  if (firstRes == "PRO") {
    const int firstCD = findAtom(F, 0, "CD");
    const Reference& expCd = stereo.linkAngles.at("PRO_TRANS").at("C_N_CD");
    float alo = 0.f, ahi = 0.f;
    check(findAngleRef(T, lastC, firstN, firstCD, r, alo, ahi), "cyclic peptide PRO: C-N-CD angle present");
    check(near(r[0], expCd[0]) && near(r[1], expCd[0]) && near(r[2], expCd[1]),
          "cyclic peptide PRO: C-N-CD uses PRO_TRANS reference");
    auto [expALo, expAHi] = geometryBounds({expCd[0], expCd[0], expCd[1]}, 10.0, true);
    check(alo == expALo && ahi == expAHi, "cyclic peptide PRO: C-N-CD angle bounds match PRO_TRANS");
  }

  // Verify cross-ring 1-2/1-3/1-4 exclusions and local clash index.
  const auto& pbKey = T.ints.at("polymer_bonded_pair_key");
  auto hasPbKey = [&](int a, int b) {
    const int u = std::min(a, b), v = std::max(a, b);
    const int key = u * F.atomsPadded + v;
    return std::find(pbKey.begin(), pbKey.end(), key) != pbKey.end();
  };
  check(hasPbKey(lastC, firstN) && hasPbKey(lastCA, firstN) && hasPbKey(lastCA, firstCA),
        "cyclic peptide: cross-ring 1-2/1-3/1-4 pairs in polymer_bonded_pair_key");
  const auto& clash = T.ints.at("polymer_local_clash_index");
  const size_t nc = clash.size() / 2;
  auto hasClash = [&](int a, int b) {
    const int u = std::min(a, b), v = std::max(a, b);
    for (size_t k = 0; k < nc; ++k) if (clash[k] == u && clash[nc + k] == v) return true;
    return false;
  };
  check(!hasClash(lastC, firstN) && hasClash(lastCA, firstN) && hasClash(lastCA, firstCA),
        "cyclic peptide: 1-2 excluded and 1-3/1-4 included in polymer_local_clash_index");

  // Also verify Graph(F, populateSets=true) + bondReference / angleReference parity.
  Graph g(F, /*populateSets=*/true);
  check(g.isPeptidePair(lastC, firstN) && g.isPeptidePair(firstN, lastC), "cyclic peptide: isPeptidePair true");
  check(g.peptideEdges.count({std::min(lastC, firstN), std::max(lastC, firstN)}) == 1,
        "cyclic peptide: ring-closure edge in peptideEdges");
  std::map<std::string, std::pair<bool, Ref3>> pooled;
  Ref3 br = bondReference(g, lastC, firstN, stereo, pooled);
  check(near(br[0], expBond[0]) && near(br[2], expBond[1]), "cyclic peptide: bondReference matches link bucket");
  Ref3 ar = angleReference(g, lastCA, lastC, firstN, stereo, pooled);
  const Reference& expCaCN = stereo.linkAngles.at(bucket).at("CA_C_N");
  check(near(ar[0], expCaCN[0]) && near(ar[2], expCaCN[1]), "cyclic peptide: angleReference matches link bucket");
}

void testCyclicPeptideOrdinaryX(const Stereo& stereo) {
  Features F;
  const int L = 6;
  for (int r = 0; r < L; ++r)
    addProteinResidue(F, 0, 0, r, r == 0 ? "UNK" : "ALA", r);
  finalizeFeatures(F);
  const int firstN = findAtom(F, 0, "N");
  const int lastCA = findAtom(F, L - 1, "CA");
  const int lastC = findAtom(F, L - 1, "C");
  F.bondIndex.push_back({lastC, firstN});

  SteeringTables T = steeringTables(F, stereo, nullptr);
  Ref3 r;
  float lo = 0.f, hi = 0.f;
  check(findBondRef(T, lastC, firstN, r, lo, hi), "cyclic UNK: ring-closure bond present");
  // Pooled across PEPTIDE (1.331), GLY (1.326), PRO_TRANS (1.341), PRO_CIS (1.345), max sigma 0.018.
  check(near(r[0], 1.326) && near(r[1], 1.345) && near(r[2], 0.018),
        "cyclic UNK: ring-closure bond uses pooled linkBonds");
  check(findAngleRef(T, lastCA, lastC, firstN, r, lo, hi), "cyclic UNK: CA-C-N angle present");
  check(near(r[0], 116.2) && near(r[1], 117.5) && near(r[2], 2.2),
        "cyclic UNK: CA-C-N angle uses pooled linkAngles");
  auto [expALo, expAHi] = geometryBounds(r, 10.0, true);
  check(lo == expALo && hi == expAHi, "cyclic UNK: CA-C-N angle bounds match pooled reference");
}

void testCyclicNucleic(const Stereo& stereo, int mol, const char* tag) {
  Features F;
  const int L = 6;
  for (int r = 0; r < L; ++r) addNucleicResidue(F, 0, 0, r, mol, r);
  finalizeFeatures(F);

  const int firstP = findAtom(F, 0, "P");
  const int firstO5 = findAtom(F, 0, "O5'");
  const int firstOP1 = findAtom(F, 0, "OP1");
  const int firstOP2 = findAtom(F, 0, "OP2");
  const int lastC3 = findAtom(F, L - 1, "C3'");
  const int lastO3 = findAtom(F, L - 1, "O3'");
  F.bondIndex.push_back({lastO3, firstP});

  SteeringTables T = steeringTables(F, stereo, nullptr);
  const auto& stericMask = T.ints.at("polymer_steric_atom_mask");
  check((int)stericMask.size() == F.atoms, "cyclic NA: polymer_steric_atom_mask size");
  bool allEligible = true;
  for (int m : stericMask) if (m != 1) allEligible = false;
  check(allEligible, "cyclic NA: all canonical RNA/DNA atoms are steric-eligible");
  Ref3 r;
  float lo = 0.f, hi = 0.f;
  const Reference& expBond = stereo.linkBonds.at("NA").at("O3'_P");
  check(findBondRef(T, lastO3, firstP, r, lo, hi), tag);
  check(near(r[0], expBond[0]) && near(r[1], expBond[0]) && near(r[2], expBond[1]),
        "cyclic NA: ring-closure O3'-P bond uses NA link reference");

  const struct { int i, c, k; const char* key; } crossAngles[] = {
      {lastC3, lastO3, firstP, "C3'_O3'_P"},
      {lastO3, firstP, firstO5, "O3'_P_O5'"},
      {lastO3, firstP, firstOP1, "O3'_P_OP1"},
      {lastO3, firstP, firstOP2, "O3'_P_OP2"},
  };
  for (const auto& ca : crossAngles) {
    const Reference& expAng = stereo.linkAngles.at("NA").at(ca.key);
    float alo = 0.f, ahi = 0.f;
    check(findAngleRef(T, ca.i, ca.c, ca.k, r, alo, ahi), "cyclic NA: cross-ring angle present");
    check(near(r[0], expAng[0]) && near(r[1], expAng[0]) && near(r[2], expAng[1]),
          "cyclic NA: cross-ring angle uses NA link reference");
    auto [expALo, expAHi] = geometryBounds({expAng[0], expAng[0], expAng[1]}, 10.0, true);
    check(alo == expALo && ahi == expAHi, "cyclic NA: cross-ring angle bounds match NA link reference");
  }

  Graph g(F, /*populateSets=*/true);
  check(g.isNaLinkBond(lastO3, firstP) && g.isNaLinkBond(firstP, lastO3), "cyclic NA: isNaLinkBond true");
  std::map<std::string, std::pair<bool, Ref3>> pooled;
  Ref3 br = bondReference(g, lastO3, firstP, stereo, pooled);
  check(near(br[0], expBond[0]) && near(br[2], expBond[1]), "cyclic NA: bondReference matches NA link");
  Ref3 ar = angleReference(g, lastC3, lastO3, firstP, stereo, pooled);
  const Reference& expC3O3P = stereo.linkAngles.at("NA").at("C3'_O3'_P");
  check(near(ar[0], expC3O3P[0]) && near(ar[2], expC3O3P[1]), "cyclic NA: angleReference matches NA link");
}

void testNonCyclicAndEdgeCases(const Stereo& stereo) {
  // 1. Multi-chain: chain 0 linear L=6 (res 0..5), chain 1 cyclic L=6 (res 6..11).
  {
    Features F;
    for (int r = 0; r < 6; ++r) addProteinResidue(F, 0, 0, r, "ALA", r);
    for (int r = 6; r < 12; ++r) addProteinResidue(F, 1, 1, r, r == 6 ? "GLY" : "ALA", r);
    finalizeFeatures(F);
    const int c0FirstN = findAtom(F, 0, "N"), c0LastC = findAtom(F, 5, "C");
    const int c1FirstN = findAtom(F, 6, "N"), c1LastC = findAtom(F, 11, "C");
    F.bondIndex.push_back({c1LastC, c1FirstN});

    Graph g(F, /*populateSets=*/true);
    check(!g.isPeptidePair(c0LastC, c0FirstN), "linear chain 0: isPeptidePair false without ring-closure bond");
    check(g.isPeptidePair(c1LastC, c1FirstN), "cyclic chain 1: isPeptidePair true with ring-closure bond");
    SteeringTables T = steeringTables(F, stereo, nullptr);
    Ref3 r;
    float lo = 0.f, hi = 0.f;
    check(!findBondRef(T, c0LastC, c0FirstN, r, lo, hi), "linear chain 0: no ring-closure bond");
    check(findBondRef(T, c1LastC, c1FirstN, r, lo, hi), "cyclic chain 1: ring-closure bond present");
    check(near(r[0], 1.326) && near(r[2], 0.013), "cyclic chain 1: uses GLY link reference");
  }

  // 2. Linear RNA L=6 without ring-closure bond: isNaLinkBond false.
  {
    Features F;
    for (int r = 0; r < 6; ++r) addNucleicResidue(F, 0, 0, r, RNA, r);
    finalizeFeatures(F);
    Graph g(F, true);
    check(!g.isNaLinkBond(findAtom(F, 5, "O3'"), findAtom(F, 0, "P")),
          "linear RNA: isNaLinkBond false without ring-closure bond");
  }

  // 3. L == 2 linear and cyclic dipeptides stay clean.
  {
    Features F;
    addProteinResidue(F, 0, 0, 0, "GLY", 0);
    addProteinResidue(F, 0, 0, 1, "ALA", 1);
    finalizeFeatures(F);
    Graph gLin(F, true);
    check(gLin.peptideEdges.size() == 1, "L==2 linear: 1 peptide edge");
    F.bondIndex.push_back({findAtom(F, 1, "C"), findAtom(F, 0, "N")});
    Graph gCyc(F, true);
    check(gCyc.peptideEdges.size() == 2, "L==2 cyclic: 2 peptide edges");
  }

  // 4. Non-cyclic isopeptide bond (6, CG)-(1, NZ) must use fallback, not PEPTIDE.
  {
    Features F;
    for (int r = 0; r < 6; ++r)
      addProteinResidue(F, 0, 0, r, r == 0 ? "LYS" : (r == 5 ? "ASP" : "ALA"), r);
    finalizeFeatures(F);
    const int nz = findAtom(F, 0, "NZ"), cg = findAtom(F, 5, "CG");
    F.bondIndex.push_back({cg, nz});
    SteeringTables T = steeringTables(F, stereo, nullptr);
    Ref3 r;
    float lo = 0.f, hi = 0.f;
    check(findBondRef(T, cg, nz, r, lo, hi), "isopeptide: bond present");
    check(near(r[0], 1.1) && near(r[1], 2.2) && near(r[2], 0.03), "isopeptide: uses fallback reference");
  }

  // 5. Wrong-direction bond (1, C)-(6, N) on L=6 must NOT be treated as cyclic peptide link.
  {
    Features F;
    for (int r = 0; r < 6; ++r) addProteinResidue(F, 0, 0, r, "ALA", r);
    finalizeFeatures(F);
    const int firstC = findAtom(F, 0, "C"), lastN = findAtom(F, 5, "N");
    F.bondIndex.push_back({firstC, lastN});
    SteeringTables T = steeringTables(F, stereo, nullptr);
    Ref3 r;
    float lo = 0.f, hi = 0.f;
    check(findBondRef(T, firstC, lastN, r, lo, hi), "wrong-direction protein: bond present");
    check(near(r[0], 1.1) && near(r[1], 2.2) && near(r[2], 0.03), "wrong-direction protein: uses fallback");
  }

  // 6. Wrong-direction RNA bond (1, O3')-(6, P) on L=6 must NOT be treated as NA link.
  {
    Features F;
    for (int r = 0; r < 6; ++r) addNucleicResidue(F, 0, 0, r, RNA, r);
    finalizeFeatures(F);
    const int firstO3 = findAtom(F, 0, "O3'"), lastP = findAtom(F, 5, "P");
    F.bondIndex.push_back({firstO3, lastP});
    SteeringTables T = steeringTables(F, stereo, nullptr);
    Ref3 r;
    float lo = 0.f, hi = 0.f;
    check(findBondRef(T, firstO3, lastP, r, lo, hi), "wrong-direction RNA: bond present");
    check(near(r[0], 1.1) && near(r[1], 2.2) && near(r[2], 0.03), "wrong-direction RNA: uses fallback");
  }

  // 7. Non-terminal shortcut (4, C)-(1, N) and inter-chain (A:6, C)-(B:1, N) must use fallback.
  {
    Features F;
    for (int r = 0; r < 6; ++r) addProteinResidue(F, 0, 0, r, "ALA", r);
    for (int r = 6; r < 12; ++r) addProteinResidue(F, 1, 0, r, "ALA", r);
    finalizeFeatures(F);
    const int aFirstN = findAtom(F, 0, "N"), aMidC = findAtom(F, 3, "C"), aLastC = findAtom(F, 5, "C");
    const int bFirstN = findAtom(F, 6, "N");
    F.bondIndex.push_back({aMidC, aFirstN});
    F.bondIndex.push_back({aLastC, bFirstN});
    SteeringTables T = steeringTables(F, stereo, nullptr);
    Ref3 r;
    float lo = 0.f, hi = 0.f;
    check(findBondRef(T, aMidC, aFirstN, r, lo, hi) && near(r[0], 1.1) && near(r[1], 2.2),
          "non-terminal shortcut: uses fallback");
    check(findBondRef(T, aLastC, bFirstN, r, lo, hi) && near(r[0], 1.1) && near(r[1], 2.2),
          "inter-chain C-N: uses fallback");
  }

  // 8. L == 1 single-residue chain must never trigger isCyclicRingPair.
  {
    Features F;
    addProteinResidue(F, 0, 0, 0, "ALA", 0);
    finalizeFeatures(F);
    Graph g(F, true);
    check(g.peptideEdges.empty(), "L==1: no peptide edges");
    check(!g.isCyclicRingPair(findAtom(F, 0, "C"), findAtom(F, 0, "N")), "L==1: isCyclicRingPair false");
  }

  // 9. L == 3 cyclic peptide exercises isCyclicRingPair (|diff| == 2 != 1).
  {
    Features F;
    for (int r = 0; r < 3; ++r) addProteinResidue(F, 0, 0, r, r == 0 ? "GLY" : "ALA", r);
    finalizeFeatures(F);
    const int firstN = findAtom(F, 0, "N"), lastC = findAtom(F, 2, "C");
    F.bondIndex.push_back({lastC, firstN});
    Graph g(F, true);
    check(g.isPeptidePair(lastC, firstN), "L==3 cyclic: isPeptidePair true via isCyclicRingPair");
    check(g.peptideEdges.size() == 3, "L==3 cyclic: 3 peptide edges");
  }

  // 10. Atomised D-amino-acid termini (DPR at res 0, DAL at res L-1) map to PRO/ALA link buckets.
  {
    Features F;
    const int L = 5;
    int tok = 0;
    for (int r = 0; r < L; ++r) {
      if (r == 0 || r == L - 1) {
        const std::string lbl = (r == 0) ? "DPR" : "DAL";
        const std::vector<std::pair<std::string, int>> atoms =
            (r == 0) ? std::vector<std::pair<std::string, int>>{{"N", 7}, {"CA", 6}, {"C", 6}, {"O", 8}, {"CD", 6}}
                     : std::vector<std::pair<std::string, int>>{{"N", 7}, {"CA", 6}, {"C", 6}, {"O", 8}};
        for (const auto& [nm, el] : atoms) {
          F.names.push_back(nm);
          F.labels.push_back(lbl);
          F.residueIdx.push_back(r);
          F.atomAsym.push_back(0);
          F.molType.push_back(PROTEIN);
          F.residueType.push_back(UNK_PROT);
          F.tokenIdxAtAtom.push_back(tok);
          F.element.push_back(el);
          F.ints["asym_id"].push_back(0);
          F.ints["entity_id"].push_back(0);
          F.ints["residue_index"].push_back(r);
          ++tok;
        }
      } else {
        addProteinResidue(F, 0, 0, r, "ALA", tok++);
      }
    }
    finalizeFeatures(F);
    const int firstN = findAtom(F, 0, "N"), lastC = findAtom(F, L - 1, "C");
    F.bondIndex.push_back({lastC, firstN});
    SteeringTables T = steeringTables(F, stereo, nullptr);
    Ref3 r;
    float lo = 0.f, hi = 0.f;
    check(findBondRef(T, lastC, firstN, r, lo, hi) && near(r[0], 1.341) && near(r[2], 0.016),
          "cyclic D-amino-acid termini (DPR/DAL): uses PRO_TRANS link reference");
  }

  // 11. Sparse/large atomAsym must not trigger dense OOM allocation.
  {
    Features F;
    const int bigAsym = 100000000;
    const int L = 4;
    for (int r = 0; r < L; ++r) addProteinResidue(F, bigAsym, 0, r, r == 0 ? "GLY" : "ALA", r);
    finalizeFeatures(F);
    const int firstN = findAtom(F, 0, "N"), lastC = findAtom(F, L - 1, "C");
    F.bondIndex.push_back({lastC, firstN});
    Graph g(F, true);
    check(g.isPeptidePair(lastC, firstN), "sparse large atomAsym: cyclic ring pair recognized without OOM");
  }

  // 12. Negative atomAsym (-1 sentinel) must not trigger cyclic ring pair.
  {
    Features F;
    for (int r = 0; r < 4; ++r) addProteinResidue(F, -1, 0, r, "ALA", r);
    finalizeFeatures(F);
    const int firstN = findAtom(F, 0, "N"), lastC = findAtom(F, 3, "C");
    F.bondIndex.push_back({lastC, firstN});
    Graph g(F, true);
    check(!g.isPeptidePair(lastC, firstN), "negative atomAsym: skipped by cyclic ring span");
  }

  // 13. Graph::bondsOnly(F) and physicality::topology stay consistent (bonds_mismatch == 0)
  // when ringBonds(job) declares the head-to-tail cyclic bond.
  {
    Features F;
    const int L = 4;
    for (int r = 0; r < L; ++r) {
      addProteinResidue(F, 0, 0, r, "GLY", r);
      for (const char* nm : {"N", "CA", "C", "O"}) F.atomKeys.push_back({"A", r + 1, nm});
    }
    finalizeFeatures(F);
    const int firstN = findAtom(F, 0, "N"), lastC = findAtom(F, L - 1, "C");
    F.bondIndex.push_back({lastC, firstN});
    Job job;
    Chain ch;
    ch.id = "A";
    ch.kind = "protein";
    ch.sequence = "GGGG";
    ch.cyclic = true;
    job.chains.push_back(ch);
    const auto meta = lf::bioemu2::physicality::metadata(F, job, [](const std::string&, int r) { return r; });
    const lf::bioemu2::physicality::Protein prot(meta);
    const auto topoStats = lf::bioemu2::physicality::topology(prot);
    check(topoStats.at("bonds_mismatch") == 0,
          "physicality::topology: bonds_mismatch == 0 for cyclic protein with ringBonds");
  }

  // 14. NONPOLYMER residue sharing atomAsym with a cyclic polymer must not corrupt polymer termFlag,
  // and a multi-residue NONPOLYMER ring must not trigger isCyclicRingPair.
  {
    Features F;
    const int L = 5;
    for (int r = 0; r < L; ++r) addProteinResidue(F, 0, 0, r, r == 0 ? "GLY" : "ALA", r);
    // Append a NONPOLYMER residue on the SAME atomAsym == 0 with residueIdx == L.
    F.names.push_back("ZN");
    F.labels.push_back("ZN");
    F.residueIdx.push_back(L);
    F.atomAsym.push_back(0);
    F.molType.push_back(NONPOLYMER);
    F.residueType.push_back(UNK_PROT);
    F.tokenIdxAtAtom.push_back(L);
    F.element.push_back(30);
    F.ints["asym_id"].push_back(0);
    F.ints["entity_id"].push_back(1);
    F.ints["residue_index"].push_back(L);
    // Also add a 3-residue NONPOLYMER chain on atomAsym == 1 with a closing bond.
    int npFirst = -1, npLast = -1;
    for (int r = 0; r < 3; ++r) {
      const int idx = (int)F.names.size();
      if (r == 0) npFirst = idx;
      if (r == 2) npLast = idx;
      F.names.push_back("C1");
      F.labels.push_back("NAG");
      F.residueIdx.push_back(r);
      F.atomAsym.push_back(1);
      F.molType.push_back(NONPOLYMER);
      F.residueType.push_back(UNK_PROT);
      F.tokenIdxAtAtom.push_back(L + 1 + r);
      F.element.push_back(6);
      F.ints["asym_id"].push_back(1);
      F.ints["entity_id"].push_back(2);
      F.ints["residue_index"].push_back(r);
    }
    finalizeFeatures(F);
    const int firstN = findAtom(F, 0, "N"), lastC = findAtom(F, L - 1, "C");
    F.bondIndex.push_back({lastC, firstN});
    F.bondIndex.push_back({npLast, npFirst});
    Graph g(F, true);
    check(g.isPeptidePair(lastC, firstN),
          "NONPOLYMER on same atomAsym: cyclic polymer ring-closure C-N still recognized");
    check(!g.isCyclicRingPair(npLast, npFirst),
          "multi-residue NONPOLYMER ring: isCyclicRingPair stays false");
    SteeringTables T = steeringTables(F, stereo, nullptr);
    Ref3 r;
    float lo = 0.f, hi = 0.f;
    check(findBondRef(T, lastC, firstN, r, lo, hi) && near(r[0], 1.326) && near(r[2], 0.013),
          "NONPOLYMER on same atomAsym: uses GLY link reference");
  }

  // 15. Many single-residue ion chains alongside cyclic polymers stay O(N) and accurate.
  {
    Features F;
    int tok = 0;
    for (int r = 0; r < 6; ++r) addProteinResidue(F, 0, 0, r, "ALA", tok++);
    for (int c = 1; c <= 2000; ++c) {
      F.names.push_back("MG");
      F.labels.push_back("MG");
      F.residueIdx.push_back(0);
      F.atomAsym.push_back(c);
      F.molType.push_back(NONPOLYMER);
      F.residueType.push_back(UNK_PROT);
      F.tokenIdxAtAtom.push_back(tok++);
      F.element.push_back(12);
      F.ints["asym_id"].push_back(c);
      F.ints["entity_id"].push_back(1);
      F.ints["residue_index"].push_back(0);
    }
    finalizeFeatures(F);
    const int firstN = findAtom(F, 0, "N"), lastC = findAtom(F, 5, "C");
    F.bondIndex.push_back({lastC, firstN});
    Graph g(F, false);
    check(g.isPeptidePair(lastC, firstN), "2000 ion chains + cyclic protein: isPeptidePair true");
  }
}

}  // namespace

int main() {
  const Stereo stereo = makeStereo();
  testCyclicPeptide(stereo, "ALA", "PEPTIDE");
  testCyclicPeptide(stereo, "GLY", "GLY");
  testCyclicPeptide(stereo, "PRO", "PRO_TRANS");
  testCyclicPeptideOrdinaryX(stereo);
  testCyclicNucleic(stereo, RNA, "cyclic RNA: ring-closure O3'-P bond present");
  testCyclicNucleic(stereo, DNA, "cyclic DNA: ring-closure O3'-P bond present");
  testNonCyclicAndEdgeCases(stereo);
  if (gFail != 0) {
    std::fprintf(stderr, "bioemu2_steering_cyclic_test: %d failure(s)\n", gFail);
    return 1;
  }
  std::printf("bioemu2_steering_cyclic_test: PASS\n");
  return 0;
}
