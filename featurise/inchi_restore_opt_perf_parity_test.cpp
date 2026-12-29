// Standalone parity, edge-case, and paired-benchmark test for inchi_restore.h
// optimizations (BnsEdgeList inline degree<=8 edges, O(1) Z_OF dispatch, O(1)
// C-group/tautomeric-group lookups & stack buffers in buildRestoreNetwork/
// restoreBonds/atomsFromComponent, string_view parseInchi, CSR inchiCleanUp +
// exact element/neighbor pre-filters).
//
// Compatible with both unmodified HEAD and optimized inchi_restore.h for ABBA.
// Compile & run:
//   g++ -O2 -std=c++17 -ffp-contract=off featurise/inchi_restore_opt_perf_parity_test.cpp -o /tmp/t && /tmp/t
//   clang++ -O1 -g -std=c++17 -ffp-contract=off -fsanitize=address,undefined featurise/inchi_restore_opt_perf_parity_test.cpp -o /tmp/t_asan && /tmp/t_asan
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "inchi_order.h"

using Clock = std::chrono::steady_clock;

static void check(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

static void fnvMix(uint64_t& h, const void* p, size_t n) {
  const auto* b = static_cast<const uint8_t*>(p);
  for (size_t i = 0; i < n; ++i) {
    h ^= b[i];
    h *= 1099511628211ULL;
  }
}

static void mixInt(uint64_t& h, int v) { fnvMix(h, &v, sizeof(v)); }

static void mixStr(uint64_t& h, const std::string& s) {
  const size_t n = s.size();
  fnvMix(h, &n, sizeof(n));
  fnvMix(h, s.data(), n);
}

static uint64_t hashParsed(const lf::chem::inchi::Parsed& p) {
  uint64_t h = 14695981039346656037ULL;
  mixInt(h, p.protons);
  mixStr(h, p.stereoS);
  mixInt(h, (int)p.layers.size());
  for (const auto& kv : p.layers) {
    fnvMix(h, &kv.first, 1);
    mixStr(h, kv.second);
  }
  mixInt(h, (int)p.components.size());
  for (const auto& c : p.components) {
    mixInt(h, (int)c.atoms.size());
    for (const auto& a : c.atoms) mixStr(h, a);
    mixInt(h, c.hydrogens);
    mixInt(h, (int)c.bonds.size());
    for (const auto& b : c.bonds) { mixInt(h, b.first); mixInt(h, b.second); }
    mixInt(h, (int)c.fixedH.size());
    for (int fh : c.fixedH) mixInt(h, fh);
    mixInt(h, (int)c.groups.size());
    for (const auto& g : c.groups) {
      mixInt(h, g.hydrogens);
      mixInt(h, g.minus);
      mixInt(h, (int)g.endpoints.size());
      for (int e : g.endpoints) mixInt(h, e);
    }
    mixInt(h, c.charge);
    mixStr(h, c.stereoB);
    mixStr(h, c.stereoT);
    mixStr(h, c.stereoM);
    mixInt(h, c.inverted ? 1 : 0);
    mixInt(h, (int)c.stereoBonds.size());
    for (const auto& sb : c.stereoBonds) { mixInt(h, sb.a); mixInt(h, sb.b); mixStr(h, sb.parity); }
    mixInt(h, (int)c.stereoCentres.size());
    for (const auto& sc : c.stereoCentres) { mixInt(h, sc.atom); mixStr(h, sc.parity); }
  }
  return h;
}

static void mixBuiltAndAtoms(uint64_t& h, const lf::chem::inchi::Built& b,
                             const std::vector<lf::chem::inchi::RestoreAtom>& at) {
  mixInt(h, b.numTGroups);
  mixInt(h, b.addedCharge);
  mixInt(h, b.chargeOnAtoms);
  mixInt(h, b.tgroupCharge);
  mixInt(h, b.net.edgePlus);
  mixInt(h, b.net.edgeMinus);
  mixInt(h, (int)b.nGroup.size());
  for (int x : b.nGroup) mixInt(h, x);
  mixInt(h, (int)b.net.vertices.size());
  for (const auto& v : b.net.vertices) {
    mixInt(h, v.cap); mixInt(h, v.flow); mixInt(h, v.cap0); mixInt(h, v.flow0); mixInt(h, v.type);
    mixInt(h, (int)v.edges.size());
    for (int e : v.edges) mixInt(h, e);
  }
  mixInt(h, (int)b.net.edges.size());
  for (const auto& e : b.net.edges) {
    mixInt(h, e.n1); mixInt(h, e.n12); mixInt(h, e.cap); mixInt(h, e.flow);
    mixInt(h, e.cap0); mixInt(h, e.flow0); mixInt(h, e.forbidden);
  }
  mixInt(h, (int)b.pVA.size());
  for (const auto& v : b.pVA) {
    mixInt(h, v.cNumValenceElectrons); mixInt(h, v.cPeriodicRowNumber);
    mixInt(h, v.cPeriodicNumber); mixInt(h, v.cMetal); mixInt(h, v.cMinRingSize);
    mixInt(h, v.cInitFreeValences); mixInt(h, v.cnListIndex); mixInt(h, v.cInitCharge);
    mixInt(h, v.cNumBondsToMetal); mixInt(h, v.nCMinusGroupEdge); mixInt(h, v.nCPlusGroupEdge);
    mixInt(h, v.nTautGroupEdge); mixInt(h, v.cInitFlowToMetal); mixInt(h, v.cInitValenceToMetal);
    mixInt(h, v.cInitOrigValenceToMetal); mixInt(h, v.cDoNotAddH);
  }
  mixInt(h, (int)b.pTCG.size());
  for (const auto& g : b.pTCG) {
    mixInt(h, g.type); mixInt(h, g.ordNum); mixInt(h, g.numEdges); mixInt(h, g.stCap);
    mixInt(h, g.stFlow); mixInt(h, g.edgesCap); mixInt(h, g.edgesFlow); mixInt(h, g.vertex);
    mixInt(h, g.forwardEdge); mixInt(h, g.backwardEdge); mixInt(h, g.tgNumH); mixInt(h, g.tgNumMinus);
    mixInt(h, g.restoreFlags); mixInt(h, g.setMinus);
  }
  mixInt(h, (int)at.size());
  for (const auto& a : at) {
    mixInt(h, a.z); mixStr(h, a.symbol); mixInt(h, a.valence);
    mixInt(h, (int)a.neighbor.size());
    for (int nb : a.neighbor) mixInt(h, nb);
    mixInt(h, (int)a.bondType.size());
    for (int bt : a.bondType) mixInt(h, bt);
    mixInt(h, a.chemBondsValence); mixInt(h, a.numH); mixInt(h, a.endpoint);
    mixInt(h, (int)a.sbOrd.size());
    for (int sb : a.sbOrd) mixInt(h, sb);
    mixInt(h, a.sbCount); mixInt(h, a.pParity); mixInt(h, a.charge); mixInt(h, a.radical);
  }
}

static void mixMol(uint64_t& h, const lf::chem::inchi::Mol& m) {
  mixInt(h, (int)m.atoms.size());
  for (const auto& a : m.atoms) {
    mixInt(h, a.z); mixInt(h, a.charge); mixInt(h, a.hs); mixInt(h, a.radical);
  }
  mixInt(h, (int)m.bonds.size());
  for (const auto& b : m.bonds) {
    mixInt(h, b.a); mixInt(h, b.b); mixInt(h, b.type);
  }
}

static double medianMs(std::vector<double>& v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

int main(int argc, char** argv) {
  using namespace lf::chem::inchi;
  bool verify = true;
  bool bench = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--bench") == 0) { bench = true; verify = true; }
    else if (std::strcmp(argv[i], "--bench-only") == 0) { bench = true; verify = false; }
  }

  const std::vector<std::string> smilesCorpus = {
    "CC(=O)Oc1ccccc1C(=O)O",
    "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "CC1=C(C=C(C=C1)NC(=O)C2=CC=C(C=C2)CN3CCN(CC3)C)NC4=NC=CC(=N4)C5=CN=CC=C5",
    "C[C@H]1C[C@@H]2CC[C@@H](C2)C(=O)N3CCC[C@H]3C(=O)N[C@@H](CC4=CC=CC=C4)C(=O)O1",
    "CC12CCC3C(C1CCC2O)CCC4=CC(=O)CCC34C",
    "C12C3C4C1C5C2C3C45",
    "C1C2CC3CC1CC(C2)C3",
    "c1ccc([N+](=O)[O-])cc1",
    "CN=[N+]=[N-]",
    "c1nnn[nH]1",
    "CS(=O)C",
    "C/C=C/C=C\\C",
    "c1ccc2c(c1)[nH]c1ccccc12",
    "O=C(O)[C@H](O)[C@@H](O)C(=O)O",
    "CC(=O)[O-].[Na+]",
    "c1cc2cc3ccc(cc4ccc(cc5ccc(cc1[nH]2)[nH]5)n4)n3",
    "Cc1ncc([N+](=O)[O-])n1CCO",
    "O=c1[nH]c(=O)n([C@H]2C[C@H](O)[C@@H](CO)O2)cc1F",
  };

  const std::vector<std::string> inchiCorpus = {
    "InChI=1S/C9H8O4/c1-6(10)13-8-5-3-2-4-7(8)9(11)12/h2-5H,1H3,(H,11,12)",
    "InChI=1S/C8H10N4O2/c1-10-4-9-6-5(10)7(13)12(3)8(14)11(6)2/h4H,1-3H3",
    "InChI=1S/C29H31N7O/c1-21-5-10-25(18-27(21)34-29-31-13-11-26(33-29)24-4-3-12-30-19-24)32-28(37)23-8-6-22(7-9-23)20-36-16-14-35(2)15-17-36/h3-13,18-19H,14-17,20H2,1-2H3,(H,32,37)(H,31,33,34)",
    "InChI=1S/C6H6/c1-2-4-6-5-3-1/h1-6H",
    "InChI=1S/C6H5NO2/c8-7(9)6-4-2-1-3-5-6/h1-5H",
    "InChI=1S/C19H28O2/c1-18-9-7-13(20)11-12(18)3-4-14-15-5-6-17(21)19(15,2)10-8-16(14)18/h11,14-17,21H,3-10H2,1-2H3",
    "InChI=1S/C4H6O6/c5-1(3(7)8)2(6)4(9)10/h1-2,5-6H,(H,7,8)(H,9,10)/t1-,2+/m0/s1",
    "InChI=1S/C2H4O2.Na/c1-2(3)4;/h1H3,(H,3,4);/q;+1/p-1",
    "InChI=1S/2C2H4O2.Ca/c2*1-2(3)4;/h2*1H3,(H,3,4);/q;;+2/p-2",
    "InChI=1S/C10H13FN2O4/c11-4-2-13(10(16)12-9(4)15)8-1-5(14)6(3-12-8)17-8/h2,5-6,8,14H,1,3H2",
    "InChI=1S/C6H10/c1-3-5-6-4-2/h3-6H,1-2H3/b5-3+,6-4-",
    "InChI=1S/C4H8/c1-3-4-2/h3-4H,1-2H3/b4-3?",
    "InChI=1S/p+1",
    "InChI=1S/H2/h1H",
    "InChI=1S/C6H6N2O2/c1-2-3-4-5-6/h1-6H/q-1/p+1",
    "InChI=1/C2H6O/c1-2-3/h3H,2H2,1H3",
  };

  std::string bigSmi282 = "C1=";
  for (int i = 0; i < 140; ++i) bigSmi282 += "CC=";
  bigSmi282 += "C1";
  std::string bigSmi600 = "C1=";
  for (int i = 0; i < 299; ++i) bigSmi600 += "CC=";
  bigSmi600 += "C1";

  // Precompute parsed components
  std::vector<Parsed> parsedCorpus;
  parsedCorpus.reserve(smilesCorpus.size());
  for (const auto& s : smilesCorpus) parsedCorpus.push_back(roundtrip_detail::parsedOfLayersMove(inchiLayers(s)));
  const Parsed bigParsed282 = roundtrip_detail::parsedOfLayersMove(inchiLayers(bigSmi282));
  const Parsed bigParsed600 = roundtrip_detail::parsedOfLayersMove(inchiLayers(bigSmi600));
  auto hooks = nativeRestoreHooks();

  // Precompute restored molecules for inchiCleanUp benchmark (pre-cleanup!)
  std::vector<Mol> preCleanMols;
  preCleanMols.reserve(smilesCorpus.size());
  for (const auto& p : parsedCorpus) preCleanMols.push_back(restoreParsed(p, hooks));
  // Add extra nitro/azide/heterocycle molecules to exercise valence4/5N cleanup
  for (const char* smi : {"O=[N+]([O-])c1ccc([N+](=O)[O-])cc1",
                          "Cc1ncc([N+](=O)[O-])n1CC(O)CCl",
                          "c1ccc2c(c1)[nH]nn2",
                          "CN=[N+]=[N-]",
                          "O=[N+]([O-])c1cccc([N+](=O)[O-])c1[N+](=O)[O-]"}) {
    const Parsed p = roundtrip_detail::parsedOfLayersMove(inchiLayers(smi));
    preCleanMols.push_back(restoreParsed(p, hooks));
  }

  uint64_t hZ = 14695981039346656037ULL;
  uint64_t hParse = 14695981039346656037ULL;
  uint64_t hBuild = 14695981039346656037ULL;
  uint64_t hClean = 14695981039346656037ULL;
  uint64_t hRT = 14695981039346656037ULL;
  uint64_t hBig = 14695981039346656037ULL;
  uint64_t hEdge = 14695981039346656037ULL;

  if (verify) {
    // 1. elementNumber exactness across all 126 kElTable symbols + invalid inputs
    for (int i = 0; i < kElTableLen; ++i) {
      mixInt(hZ, elementNumber(kElTable[i].sym));
    }
    for (const char* bad : {"", "X", "Zz", "Cx", "CCC", "1", "h", "c", "cl", "D", "T", "Zy"}) {
      mixInt(hZ, elementNumber(bad));
    }
    check(elementNumber("D") == 0 && elementNumber("T") == 0, "D/T must return 0");
    check(elementNumber("H") == 1 && elementNumber("C") == 6 && elementNumber("Cl") == 17 &&
          elementNumber("Br") == 35 && elementNumber("Og") == 118, "core Z values");

    // 2. parseInchi exactness (including malformed error throws)
    for (const auto& s : inchiCorpus) {
      uint64_t hp = hashParsed(parseInchi(s));
      fnvMix(hParse, &hp, sizeof(hp));
    }
    bool threwBad = false;
    try { (void)parseInchi("InChI=1S/C2H6/c1-,2"); } catch (const std::runtime_error&) { threwBad = true; }
    check(threwBad, "malformed ',' outside branch throws");
    threwBad = false;
    try { (void)parseInchi("InChI=1S/C2H6/c1-2/b1-2x"); } catch (const std::runtime_error&) { threwBad = true; }
    check(threwBad, "malformed /b throws");
    threwBad = false;
    try { (void)parseInchi("InChI=1S/C2H6/c1-2/t1x"); } catch (const std::runtime_error&) { threwBad = true; }
    check(threwBad, "malformed /t throws");

    // 3. buildRestoreNetwork + restoreBonds + copyBnsToAtom exactness on corpus
    for (const auto& p : parsedCorpus) {
      for (const auto& comp : p.components) {
        if (comp.atoms.size() <= 1) continue;
        auto at = atomsFromComponent(comp);
        auto built = buildRestoreNetwork(at, comp.groups, comp.charge);
        restoreBonds(built, at);
        copyBnsToAtom(built, at);
        mixBuiltAndAtoms(hBuild, built, at);
      }
    }

    // 4. Big conjugated rings (282 & 600 atoms)
    for (const Parsed* bp : {&bigParsed282, &bigParsed600}) {
      auto at = atomsFromComponent(bp->components[0]);
      auto built = buildRestoreNetwork(at, bp->components[0].groups, bp->components[0].charge);
      restoreBonds(built, at);
      copyBnsToAtom(built, at);
      mixBuiltAndAtoms(hBig, built, at);
    }

    // 5. High-degree BnsEdgeList heap fallback (>8 edges per vertex), copy/move/assign
    {
      Network net;
      const int hub = net.addVertex(2, 0, VT_TGROUP);
      for (int k = 0; k < 20; ++k) {
        const int v = net.addVertex(1, 0, VT_ATOM);
        net.addEdge(hub, v, 2, k & 1);
      }
      Network netCopy = net;
      Network netAssigned;
      netAssigned = netCopy;
      Network netMoved = std::move(netCopy);
      Network netMoveAssigned;
      netMoveAssigned = std::move(netAssigned);
      check(netMoved.vertices[hub].edges.size() == 20, "hub degree 20 after move");
      check(netMoveAssigned.vertices[hub].edges.size() == 20, "hub degree 20 after move-assign");
      for (int k = 0; k < 20; ++k) {
        check(netMoved.vertices[hub].edges[k] == netMoveAssigned.vertices[hub].edges[k], "edge idx match");
        mixInt(hEdge, netMoved.vertices[hub].edges[k]);
      }
      // Small inline copy/move
      Network smallNet;
      const int s0 = smallNet.addVertex(1, 0, VT_ATOM);
      const int s1 = smallNet.addVertex(1, 0, VT_ATOM);
      smallNet.addEdge(s0, s1, 2, 0);
      Network sCopy = smallNet;
      Network sMove = std::move(sCopy);
      check(sMove.vertices[s0].edges.size() == 1 && sMove.vertices[s1].edges.size() == 1, "inline copy/move");
      mixInt(hEdge, sMove.vertices[s0].edges[0]);
      // Push from inline (<=8) across boundary to heap (>8)
      Network growNet;
      const int g0 = growNet.addVertex(1, 0, VT_ATOM);
      for (int k = 1; k <= 12; ++k) {
        const int gk = growNet.addVertex(1, 0, VT_ATOM);
        growNet.addEdge(g0, gk, 1, 0);
      }
      check(growNet.vertices[g0].edges.size() == 12, "grow inline->heap");
      mixInt(hEdge, runBalancedNetworkSearch(growNet, true));
    }

    // 6. inchiCleanUp including organotin (Sn, Z=50) + nitro + azide edge cases
    for (const auto& pm : preCleanMols) {
      Mol mc = pm;
      inchiCleanUp(mc);
      mixMol(hClean, mc);
    }
    // Synthetic organotin + N5 atom (verifies hasOtherZ(50) safety guard)
    {
      Mol snMol;
      snMol.atoms = {{50, 0, 0, 0}, {7, 0, 0, 0}, {8, 0, 0, 0}, {8, 0, 0, 0}, {6, 0, 3, 0}};
      snMol.bonds = {{1, 2, 2}, {1, 3, 2}, {1, 4, 1}, {0, 4, 1}};
      inchiCleanUp(snMol);
      mixMol(hClean, snMol);
    }
    // Synthetic >256-atom molecule in substructMatches (usedHeap fallback)
    {
      Mol bigMol;
      bigMol.atoms.resize(270, {6, 0, 2, 0});
      bigMol.atoms[0] = {7, 0, 0, 0};
      bigMol.atoms[1] = {8, 0, 0, 0};
      bigMol.atoms[2] = {8, 0, 0, 0};
      bigMol.bonds.push_back({0, 1, 2});
      bigMol.bonds.push_back({0, 2, 2});
      bigMol.bonds.push_back({0, 3, 1});
      for (int i = 3; i + 1 < 270; ++i) bigMol.bonds.push_back({i, i + 1, 1});
      inchiCleanUp(bigMol);
      mixMol(hClean, bigMol);
    }

    // 7. End-to-end inchiRoundTrip
    for (const auto& s : smilesCorpus) {
      auto rt = inchiRoundTrip(s);
      mixStr(hRT, roundTripSummaryJson(rt));
    }
    // High-endpoint mobile-H component (>8 endpoints on single tautomeric group)
    {
      std::string inchiBigTG = "InChI=1S/C10H10N10/c1-2-3-4-5-6-7-8-9-10-11-12-13-14-15-16-17-18-19-20-1/h(H10,11,12,13,14,15,16,17,18,19,20)";
      Parsed ptg = parseInchi(inchiBigTG);
      auto at = atomsFromComponent(ptg.components[0]);
      auto built = buildRestoreNetwork(at, ptg.components[0].groups, ptg.components[0].charge);
      restoreBonds(built, at);
      mixBuiltAndAtoms(hEdge, built, at);
    }

    // Regression: 2-byte NUL-padded 1-char element symbols must return 0 without reading s[2].
    for (const char ch : {'H', 'B', 'C', 'N', 'O', 'F', 'P', 'S', 'K', 'V', 'Y', 'I', 'W', 'U'}) {
      const char buf[2] = {ch, '\0'};
      if (elementNumber(std::string(buf, 2)) != 0) {
        std::fprintf(stderr, "FAIL: Z_OF('%c\\0') != 0\n", ch);
        return 1;
      }
    }
    // Regression: negative endpoint must throw "endpoint of no tautomeric group".
    {
      std::vector<RestoreAtom> at(2);
      for (int i = 0; i < 2; ++i) {
        at[i].z = 6;
        at[i].symbol = "C";
        at[i].numH = 3;
        at[i].neighbor = {1 - i};
        at[i].bondType = {restore_detail::BOND_SINGLE};
        at[i].valence = 1;
        at[i].chemBondsValence = 1;
      }
      at[0].endpoint = -1;
      bool threw = false;
      try {
        (void)buildRestoreNetwork(at, {}, 0);
      } catch (const std::runtime_error& e) {
        threw = std::string(e.what()).find("endpoint of no tautomeric group") != std::string::npos;
      }
      if (!threw) {
        std::fprintf(stderr, "FAIL: negative endpoint did not throw expected error\n");
        return 1;
      }
    }

    std::printf("DIGESTS z=%016llx parse=%016llx build=%016llx big=%016llx edge=%016llx clean=%016llx rt=%016llx\n",
                (unsigned long long)hZ, (unsigned long long)hParse, (unsigned long long)hBuild,
                (unsigned long long)hBig, (unsigned long long)hEdge, (unsigned long long)hClean,
                (unsigned long long)hRT);
  }

  if (bench) {
    const int kSamples = 7;
    volatile size_t sink = 0;
    auto runBench = [&](const char* name, int iters, auto&& fn) {
      // Warmup
      fn();
      std::vector<double> times;
      times.reserve(kSamples);
      for (int s = 0; s < kSamples; ++s) {
        auto t0 = Clock::now();
        for (int it = 0; it < iters; ++it) fn();
        times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
      }
      const double med = medianMs(times);
      std::printf("BENCH %-22s median_ms=%.4f  min_ms=%.4f\n", name, med, times.front());
    };

    runBench("parseInchi", 200, [&] {
      size_t acc = 0;
      for (const auto& s : inchiCorpus) acc += parseInchi(s).components.size();
      sink += acc;
    });

    runBench("atomsFromComponent", 200, [&] {
      size_t acc = 0;
      for (const auto& p : parsedCorpus)
        for (const auto& c : p.components)
          if (c.atoms.size() > 1) acc += atomsFromComponent(c).size();
      sink += acc;
    });

    // Pre-build RestoreAtoms once for pure buildRestoreNetwork benchmark
    std::vector<std::pair<std::vector<RestoreAtom>, const ParsedComponent*>> preAtoms;
    for (const auto& p : parsedCorpus)
      for (const auto& c : p.components)
        if (c.atoms.size() > 1) preAtoms.emplace_back(atomsFromComponent(c), &c);

    runBench("buildRestoreNetwork", 200, [&] {
      size_t acc = 0;
      for (const auto& pa : preAtoms) {
        auto at = pa.first;
        auto built = buildRestoreNetwork(at, pa.second->groups, pa.second->charge);
        acc += built.net.vertices.size();
      }
      sink += acc;
    });

    runBench("buildAndRestore", 100, [&] {
      size_t acc = 0;
      for (const auto& p : parsedCorpus) {
        for (const auto& c : p.components) {
          if (c.atoms.size() <= 1) continue;
          auto at = atomsFromComponent(c);
          auto built = buildRestoreNetwork(at, c.groups, c.charge);
          restoreBonds(built, at);
          acc += built.net.edges.size();
        }
      }
      sink += acc;
    });

    runBench("bigRing282", 20, [&] {
      auto at = atomsFromComponent(bigParsed282.components[0]);
      auto built = buildRestoreNetwork(at, bigParsed282.components[0].groups, bigParsed282.components[0].charge);
      restoreBonds(built, at);
      sink += built.net.edges.size();
    });

    runBench("bigRing600", 5, [&] {
      auto at = atomsFromComponent(bigParsed600.components[0]);
      auto built = buildRestoreNetwork(at, bigParsed600.components[0].groups, bigParsed600.components[0].charge);
      restoreBonds(built, at);
      sink += built.net.edges.size();
    });

    runBench("inchiCleanUp", 200, [&] {
      size_t acc = 0;
      for (const auto& pm : preCleanMols) {
        Mol mc = pm;
        inchiCleanUp(mc);
        acc += mc.bonds.size();
      }
      sink += acc;
    });

    runBench("restoreParsed", 100, [&] {
      size_t acc = 0;
      for (const auto& p : parsedCorpus) acc += restoreParsed(p, hooks).atoms.size();
      sink += acc;
    });

    runBench("inchiRoundTrip", 25, [&] {
      size_t acc = 0;
      for (const auto& s : smilesCorpus) acc += inchiRoundTrip(s).atoms.size();
      sink += acc;
    });
    (void)sink;
  }

  return 0;
}
