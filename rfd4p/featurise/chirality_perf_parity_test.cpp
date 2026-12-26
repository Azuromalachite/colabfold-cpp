// Bit-exact parity, edge-case, and WL-equivalence regression test for rfd4p/featurise/chirality.h.
// c++ -std=c++17 -O1 -g -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all rfd4p/featurise/chirality_perf_parity_test.cpp -o /tmp/chirality_perf_parity_test && /tmp/chirality_perf_parity_test
#include "chirality.h"
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <map>
#include <string>
#include <vector>

using namespace rfd4p;
using std::string;
using std::vector;

namespace {

void check(bool ok, const char* msg) {
  if (!ok) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

void mix(uint64_t& h, uint64_t v) { h ^= v; h *= 1099511628211ULL; }

struct Builder {
  cif::AtomSite a;
  vector<cif::Bond> bonds;

  int addAtom(const string& name, const string& elem, int z, const string& resName,
              const string& chain, int resId, int charge, uint8_t arom,
              double x, double y, double zv) {
    int id = (int)a.n++;
    a.atomName.push_back(name);
    a.element.push_back(elem);
    a.atomicNumber.push_back(z);
    a.resName.push_back(resName);
    a.chainId.push_back(chain);
    a.insCode.push_back("");
    a.resId.push_back(resId);
    a.authSeqId.push_back(resId);
    a.charge.push_back(charge);
    a.isPolymer.push_back(0);
    a.isAromatic.push_back(arom);
    a.chainType.push_back(tables::CT_NON_POLYMER);
    a.x.push_back(x);
    a.y.push_back(y);
    a.z.push_back(zv);
    return id;
  }

  void addBond(int u, int v, int type) {
    bonds.push_back({u, v, type});
  }
};

// Verify that wlIntClasses induces the EXACT same equivalence relation as string wlClasses.
template <class T = chirality::WlResidueGraph>
void verifyWlBijection(const cif::AtomSite& a, const vector<cif::Bond>& bonds) {
  const int n = (int)a.n;
  vector<vector<chirality::Edge>> adj(n);
  for (const cif::Bond& b : bonds) {
    if (b.type == tables::BT_COORDINATION) continue;
    adj[b.u].push_back({b.v, b.type});
    adj[b.v].push_back({b.u, b.type});
  }
  const vector<int> starts = cif::residueSegments(a);
  chirality::WlResidueGraph g;
  chirality::WlScratch ws;
  for (size_t r = 0; r + 1 < starts.size(); ++r) {
    const int s = starts[r], e = starts[r + 1];
    vector<int> subset;
    for (int i = s; i < e; ++i) subset.push_back(i);
    g.build(s, e, adj);

    auto checkExcl = [&](int excl) {
      const std::map<int, string> ref = chirality::wlClasses(a, subset, adj, excl);
      const vector<int>& fast = chirality::wlIntClasses(a, g, excl, ws);
      check((int)fast.size() == e - s, "wlIntClasses size mismatch");
      for (int i = s; i < e; ++i) {
        if (i == excl) {
          check(fast[i - s] == -1, "excluded atom must have class -1");
          continue;
        }
        check(fast[i - s] >= 0, "active atom must have non-negative class");
        const string& si = ref.at(i);
        for (int j = i + 1; j < e; ++j) {
          if (j == excl) continue;
          const bool eqRef = (si == ref.at(j));
          const bool eqFast = (fast[i - s] == fast[j - s]);
          check(eqRef == eqFast, "wlIntClasses partition disagrees with wlClasses");
        }
      }
    };

    checkExcl(-1);
    // Check excluding several candidate vertices (avoid huge O(d^6) strings on dense high-degree hubs).
    int checked = 0;
    for (int c = s; c < e && checked < 6; ++c) {
      if (adj[c].size() == 3 || adj[c].size() == 4) {
        checkExcl(c);
        ++checked;
      }
    }
  }
}

// 1. Steroid-like 4-ring fused 38-atom ligand with multiple sp3 stereocentres + E/Z double bond.
Builder makeSteroidLikeLigand() {
  Builder b;
  auto addC = [&](int idx, double x, double y, double z, int elemZ = 6, const char* el = "C", int q = 0, uint8_t ar = 0) {
    return b.addAtom(string(el) + std::to_string(idx), el, elemZ, "STR", "L", 1, q, ar, x, y, z);
  };
  // Four fused rings (6-6-6-5) = 17 core atoms + substituents + acyclic alkene tail.
  const double coords[17][3] = {
      {0.0, 0.0, 0.2}, {1.4, 0.0, -0.2}, {2.1, 1.2, 0.3}, {1.4, 2.4, -0.1}, {0.0, 2.4, 0.2}, {-0.7, 1.2, -0.3},
      {3.5, 1.2, -0.2}, {4.2, 2.4, 0.3}, {3.5, 3.6, -0.2}, {2.1, 3.6, 0.3},
      {5.6, 2.4, -0.2}, {6.3, 3.6, 0.3}, {5.6, 4.8, -0.2}, {4.2, 4.8, 0.3},
      {7.7, 3.3, -0.1}, {7.9, 4.7, 0.4}, {6.6, 5.5, -0.2},
  };
  for (int i = 0; i < 17; ++i) addC(i, coords[i][0], coords[i][1], coords[i][2]);
  const int ringBonds[][2] = {
      {0,1},{1,2},{2,3},{3,4},{4,5},{5,0},
      {2,6},{6,7},{7,8},{8,9},{9,3},
      {7,10},{10,11},{11,12},{12,13},{13,8},
      {11,14},{14,15},{15,16},{16,12}
  };
  for (const auto& e : ringBonds) b.addBond(e[0], e[1], tables::BT_SINGLE);
  // Substituents to create chiral centres and asymmetry.
  int o1 = addC(17, -1.2, -0.8, 1.1, 8, "O"); b.addBond(0, o1, tables::BT_SINGLE);
  int m1 = addC(18, 1.4, 2.6, 1.4);          b.addBond(3, m1, tables::BT_SINGLE);
  int m2 = addC(19, 4.2, 4.9, 1.8);          b.addBond(13, m2, tables::BT_SINGLE);
  int f1 = addC(20, 3.5, 0.1, -1.2, 9, "F"); b.addBond(6, f1, tables::BT_SINGLE);
  int n1 = addC(21, 5.6, 1.2, -1.1, 7, "N"); b.addBond(10, n1, tables::BT_SINGLE);
  // Acyclic E/Z double bond tail off atom 15.
  int t0 = addC(22, 9.2, 5.1, 0.5);          b.addBond(15, t0, tables::BT_SINGLE);
  int t1 = addC(23, 10.4, 4.4, 0.6);         b.addBond(t0, t1, tables::BT_DOUBLE);
  int t2 = addC(24, 9.3, 6.5, 0.4, 17, "CL");b.addBond(t0, t2, tables::BT_SINGLE);
  int t3 = addC(25, 11.7, 5.1, 0.7);         b.addBond(t1, t3, tables::BT_SINGLE);
  int t4 = addC(26, 10.5, 3.0, 0.6, 8, "O"); b.addBond(t1, t4, tables::BT_SINGLE);
  // Symmetric branch off atom 25 (non-chiral gem-dimethyl).
  int s0 = addC(27, 12.8, 4.5, 1.4);         b.addBond(t3, s0, tables::BT_SINGLE);
  int s1 = addC(28, 12.8, 4.5, -0.1);        b.addBond(t3, s1, tables::BT_SINGLE);
  // Extra ring-like side chain for ~38 atoms total.
  int prev = n1;
  for (int k = 0; k < 9; ++k) {
    int id = addC(29 + k, 6.0 + k * 0.8, 0.2 - (k % 2) * 0.9, -1.0 + (k % 3) * 0.5);
    b.addBond(prev, id, tables::BT_SINGLE);
    prev = id;
  }
  b.addBond(prev, n1, tables::BT_SINGLE);
  return b;
}

// 2. Ring-size boundary test for double bonds: 7-ring (not stereogenic) vs 8-ring (stereogenic).
Builder makeRingDoubleBondCase(int ringSize) {
  Builder b;
  for (int i = 0; i < ringSize; ++i) {
    double ang = 2.0 * 3.14159265358979323846 * i / ringSize;
    double z = (i % 2 == 0) ? 0.15 : -0.15;
    int elemZ = (i == 2) ? 7 : 6;
    const char* el = (i == 2) ? "N" : "C";
    b.addAtom("A" + std::to_string(i), el, elemZ, "RNG", "R", 1, 0, 0,
              2.0 * std::cos(ang), 2.0 * std::sin(ang), z);
  }
  for (int i = 0; i < ringSize; ++i) {
    b.addBond(i, (i + 1) % ringSize, i == 0 ? tables::BT_DOUBLE : tables::BT_SINGLE);
  }
  // Add distinct exocyclic substituents on atoms 0 and 1.
  int x0 = b.addAtom("F0", "F", 9, "RNG", "R", 1, 0, 0, 3.2, 0.1, 0.2);
  int x1 = b.addAtom("O1", "O", 8, "RNG", "R", 1, 0, 0, 2.5, 2.5, -0.2);
  b.addBond(0, x0, tables::BT_SINGLE);
  b.addBond(1, x1, tables::BT_SINGLE);
  return b;
}

// 3. Deep-branching symmetry test: two chains identical up to depth `diffDepth` from central carbon.
Builder makeDepthSymmetryCase(int diffDepth) {
  Builder b;
  int c = b.addAtom("C0", "C", 6, "DEP", "D", 1, 0, 0, 0.0, 0.0, 0.0);
  int f = b.addAtom("F0", "F", 9, "DEP", "D", 1, 0, 0, 0.0, 0.0, 1.4);
  int o = b.addAtom("O0", "O", 8, "DEP", "D", 1, 0, 0, 0.0, 1.4, -0.4);
  b.addBond(c, f, tables::BT_SINGLE);
  b.addBond(c, o, tables::BT_SINGLE);
  for (int arm = 0; arm < 2; ++arm) {
    int prev = c;
    double sign = arm == 0 ? 1.0 : -1.0;
    for (int d = 1; d <= diffDepth; ++d) {
      bool isDiff = (arm == 1 && d == diffDepth);
      int z = isDiff ? 7 : 6;
      const char* el = isDiff ? "N" : "C";
      int id = b.addAtom("B" + std::to_string(arm) + "_" + std::to_string(d), el, z,
                         "DEP", "D", 1, 0, 0, sign * (1.2 * d), -0.5 * d, (d % 2) * 0.3);
      b.addBond(prev, id, tables::BT_SINGLE);
      prev = id;
    }
  }
  return b;
}

// 4. Multi-residue covalent link test: inter-residue neighbors map to sentinel outside residue.
Builder makeCrossResidueCase(bool twoExternal) {
  Builder b;
  // Residue 1: central C with internal O, F and 1 or 2 links to Residue 2.
  int c = b.addAtom("C1", "C", 6, "LG1", "L", 1, 0, 0, 0.0, 0.0, 0.0);
  int o = b.addAtom("O1", "O", 8, "LG1", "L", 1, 0, 0, 1.3, 0.0, 0.0);
  int f = b.addAtom("F1", "F", 9, "LG1", "L", 1, 0, 0, 0.0, 1.3, 0.0);
  b.addBond(c, o, tables::BT_SINGLE);
  b.addBond(c, f, tables::BT_SINGLE);
  if (!twoExternal) {
    int e1 = b.addAtom("E1", "C", 6, "LG2", "L", 2, 0, 0, 0.0, 0.0, 1.3);
    b.addBond(c, e1, tables::BT_SINGLE);
  } else {
    int e1 = b.addAtom("E1", "C", 6, "LG2", "L", 2, 0, 0, 0.0, 0.0, 1.3);
    int e2 = b.addAtom("E2", "N", 7, "LG2", "L", 2, 0, 0, -1.0, -1.0, -1.0);
    b.addBond(c, e1, tables::BT_SINGLE);
    b.addBond(c, e2, tables::BT_SINGLE);
  }
  return b;
}

// 5. High-degree hub (> 8 neighbors) to exercise std::sort branch in wlIntClasses.
Builder makeHighDegreeHub() {
  Builder b;
  int hub = b.addAtom("M0", "C", 6, "HUB", "H", 1, 0, 0, 0.0, 0.0, 0.0);
  for (int i = 0; i < 12; ++i) {
    int z = (i % 3 == 0) ? 7 : ((i % 3 == 1) ? 8 : 6);
    const char* el = (z == 7) ? "N" : ((z == 8) ? "O" : "C");
    int nb = b.addAtom("N" + std::to_string(i), el, z, "HUB", "H", 1, 0, 0,
                       std::cos(i * 0.5), std::sin(i * 0.5), 0.1 * i);
    b.addBond(hub, nb, tables::BT_SINGLE);
  }
  // Attach a chiral carbon to neighbor 0 so annotate() runs wlIntClasses on this residue.
  int c = b.addAtom("CX", "C", 6, "HUB", "H", 1, 0, 0, 2.5, 0.0, 0.0);
  int f = b.addAtom("FX", "F", 9, "HUB", "H", 1, 0, 0, 3.5, 0.8, 0.2);
  int cl = b.addAtom("CLX", "CL", 17, "HUB", "H", 1, 0, 0, 3.2, -0.9, 1.1);
  b.addBond(1, c, tables::BT_SINGLE);
  b.addBond(c, f, tables::BT_SINGLE);
  b.addBond(c, cl, tables::BT_SINGLE);
  return b;
}

// 6. Randomized ringed/branched ligands for exhaustive WL-bijection and digest checking.
Builder makeRandomLigand(uint32_t seed, int nAtoms) {
  auto next = [&]() {
    seed = seed * 1664525u + 1013904223u;
    return seed;
  };
  Builder b;
  const int zs[] = {6, 6, 6, 6, 7, 8, 9, 15, 16, 17};
  const char* els[] = {"C", "C", "C", "C", "N", "O", "F", "P", "S", "CL"};
  for (int i = 0; i < nAtoms; ++i) {
    int pick = (int)(next() % 10);
    int q = (next() % 11 == 0) ? 1 : ((next() % 11 == 1) ? -1 : 0);
    uint8_t ar = (next() % 9 == 0) ? 1 : 0;
    double x = ((int32_t)(next() >> 16) - 32768) * 0.001;
    double y = ((int32_t)(next() >> 16) - 32768) * 0.001;
    double z = ((int32_t)(next() >> 16) - 32768) * 0.001;
    b.addAtom("A" + std::to_string(i), els[pick], zs[pick], "RND", "L", 1, q, ar, x, y, z);
  }
  vector<int> deg(nAtoms, 0);
  // Spanning tree
  for (int i = 1; i < nAtoms; ++i) {
    int p = (int)(next() % (uint32_t)i);
    for (int tries = 0; tries < 8 && deg[p] >= 4; ++tries) p = (int)(next() % (uint32_t)i);
    int bt = (next() % 7 == 0) ? tables::BT_DOUBLE : tables::BT_SINGLE;
    b.addBond(p, i, bt);
    ++deg[p];
    ++deg[i];
  }
  // Extra ring closures (keep degrees <= 4 so string wlClasses stays fast on small graphs)
  int extra = nAtoms / 3;
  for (int e = 0; e < extra; ++e) {
    int u = (int)(next() % (uint32_t)nAtoms);
    int v = (int)(next() % (uint32_t)nAtoms);
    if (u == v || deg[u] >= 4 || deg[v] >= 4) continue;
    bool dup = false;
    for (const auto& bd : b.bonds) {
      if ((bd.u == u && bd.v == v) || (bd.u == v && bd.v == u)) { dup = true; break; }
    }
    if (dup) continue;
    int bt = (next() % 6 == 0) ? tables::BT_DOUBLE : tables::BT_SINGLE;
    b.addBond(u, v, bt);
    ++deg[u];
    ++deg[v];
  }
  return b;
}

void hashCase(uint64_t& stereoDigest, const Builder& b, bool checkBijection) {
  if (checkBijection) verifyWlBijection(b.a, b.bonds);
  const cif::Annotations ann;
  const chirality::Stereo st = chirality::annotate(b.a, b.bonds, ann, {});
  mix(stereoDigest, st.chiralType.size());
  for (int x : st.chiralType) mix(stereoDigest, (uint64_t)(uint32_t)x);
  for (uint8_t x : st.stereogenicBondAtoms) mix(stereoDigest, x);
  const chirality::Features f = chirality::features(b.a, b.bonds, ann, st, {}, {});
  check(f.isChiralCenter.size() == b.a.n, "isChiralCenter size mismatch");
  for (float v : f.chirality) check(std::isfinite(v), "non-finite chirality feature");
  for (uint8_t v : f.isChiralCenter) mix(stereoDigest, v);
}

}  // namespace

int main() {
  uint64_t digest = 14695981039346656037ULL;

  // 1. Steroid-like 38-atom 4-ring ligand: verify chiral centres and stereogenic double bond.
  {
    const Builder st = makeSteroidLikeLigand();
    hashCase(digest, st, false);
    const cif::Annotations ann;
    const chirality::Stereo res = chirality::annotate(st.a, st.bonds, ann, {});
    check(res.stereogenicBondAtoms[22] == 1 && res.stereogenicBondAtoms[23] == 1,
          "acyclic E/Z double bond on steroid tail must be stereogenic");
    check(res.chiralType[25] == 0, "symmetric gem-dimethyl carbon must not be chiral");
    int chiralCount = 0;
    for (int v : res.chiralType) chiralCount += (v != 0);
    check(chiralCount >= 5, "steroid core must detect multiple sp3 stereocentres");
  }

  // 2. Ring-size threshold for E/Z double bonds: 5,6,7 -> not stereogenic; 8,9 -> stereogenic.
  for (int ring : {5, 6, 7, 8, 9}) {
    const Builder rb = makeRingDoubleBondCase(ring);
    hashCase(digest, rb, true);
    const chirality::Stereo res = chirality::annotate(rb.a, rb.bonds, {}, {});
    const bool expectStereo = (ring >= 8);
    check((res.stereogenicBondAtoms[0] != 0) == expectStereo &&
              (res.stereogenicBondAtoms[1] != 0) == expectStereo,
          "ring double-bond stereogenicity threshold mismatch");
  }

  // 3. Depth symmetry: 6 WL rounds distinguish differences at distance <= 6 from neighbors (depth 7),
  //    and do not distinguish beyond depth 7.
  for (int d = 1; d <= 9; ++d) {
    const Builder db = makeDepthSymmetryCase(d);
    hashCase(digest, db, true);
    const chirality::Stereo res = chirality::annotate(db.a, db.bonds, {}, {});
    const bool expectChiral = (d <= 7);
    check((res.chiralType[0] != 0) == expectChiral, "WL 6-round depth cutoff mismatch");
  }

  // 4. Cross-residue bonds: 1 external neighbor -> chiral; 2 external neighbors -> both sentinel -> not chiral.
  {
    const Builder c1 = makeCrossResidueCase(false);
    hashCase(digest, c1, true);
    check(chirality::annotate(c1.a, c1.bonds, {}, {}).chiralType[0] != 0,
          "single external neighbor should remain distinct from internal neighbors");

    const Builder c2 = makeCrossResidueCase(true);
    hashCase(digest, c2, true);
    check(chirality::annotate(c2.a, c2.bonds, {}, {}).chiralType[0] == 0,
          "two external neighbors share out-of-residue sentinel and must not be chiral");
  }

  // 5. High-degree hub (> 8 neighbors) exercises std::sort neighbor sorting path.
  {
    const Builder hub = makeHighDegreeHub();
    hashCase(digest, hub, false);
    const chirality::Stereo res = chirality::annotate(hub.a, hub.bonds, {}, {});
    check(res.chiralType[13] != 0, "chiral carbon attached to high-degree hub must be detected");
  }

  // 6. 80 randomized ringed/branched ligands: exact WL-bijection against string wlClasses + full digest.
  for (uint32_t seed = 1; seed <= 80; ++seed) {
    const int nAtoms = 6 + (int)(seed % 11);  // 6..16 atoms so string wlClasses stays fast under ASan
    const Builder rl = makeRandomLigand(seed * 7919u + 17u, nAtoms);
    hashCase(digest, rl, true);
  }

  check(digest == 0x5b5cba6bf680851bULL, "golden chirality stereo digest mismatch");
  printf("rfd4p chirality perf-parity passed | DIGEST=%016llx\n", (unsigned long long)digest);
  return 0;
}
