// Standalone bit-exact parity, edge-case, and performance test for rf3_link_chemistry.h:
//   - Graph adjacency-list + flat bond records (replacing O(E log E) std::map scan per neighbour/degree call
//     and O(V * E log E) degrees() inside resolveOvervalent)
//   - Stamp-based flat-BFS leavingGroups & lazy per-linked-atom leaving-group computation
//   - Fast inferLinkOrder (single leaving-group pass per partner, zero std::set/std::deque overhead)
//   - Full parity across real standardComponentTexts() disulfide complexes, covalent ATP/Lys, N-glycosylation,
//     cacodylate bond-order restoration, amide neutralisation, overvalent carbon/P/S/N/O/SE repairs,
//     leaving-group edge cases, duplicate bond deduplication, self-loops, and exact throw paths.
//
// Compile & run:
//   g++ -O2 -std=c++20 -Wall -Wextra -D_USE_MATH_DEFINES -D_GLIBCXX_DEBUG featurise/rf3_link_chemistry_perf_parity_test.cpp -o /tmp/rf3_lc_dbg && /tmp/rf3_lc_dbg
//   g++ -O3 -std=c++20 -Wall -Wextra -D_USE_MATH_DEFINES featurise/rf3_link_chemistry_perf_parity_test.cpp -o /tmp/rf3_lc_opt && /tmp/rf3_lc_opt
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "featurise.h"

static void check(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

template <class F>
static std::string expectThrows(F fn, const char* msg) {
  try {
    fn();
  } catch (const std::exception& ex) {
    return ex.what();
  }
  std::cerr << "FAIL (did not throw): " << msg << "\n";
  std::exit(1);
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

static uint64_t hashCharges(const std::vector<std::tuple<int, std::string, int>>& ch) {
  uint64_t h = 14695981039346656037ULL;
  mixVal(h, ch.size());
  for (const auto& [r, name, q] : ch) {
    mixVal(h, r);
    mixStr(h, name);
    mixVal(h, q);
  }
  return h;
}

static lf::LinkResidue fromComponent(const lf::Component& c, bool finite) {
  lf::LinkResidue lr;
  lr.code = c.code;
  lr.names = c.graph.names;
  lr.leaving = c.graph.leaving;
  lr.finite = finite;
  for (const auto& e : c.graph.elements) lr.elements.push_back(lf::upper(e));
  lr.charges = c.graph.charges.size() == c.graph.names.size() ? c.graph.charges : std::vector<int>(c.graph.names.size(), 0);
  for (size_t k = 0; k < c.graph.bonds.size(); ++k) {
    const auto& [x, y, order] = c.graph.bonds[k];
    int ix = -1, iy = -1;
    for (size_t i = 0; i < lr.names.size(); ++i) {
      if (lr.names[i] == x) ix = (int)i;
      if (lr.names[i] == y) iy = (int)i;
    }
    if (ix < 0 || iy < 0) continue;
    int o = order == "SING" ? 1 : order == "DOUB" ? 2 : order == "TRIP" ? 3 : order == "QUAD" ? 4 : 1;
    lr.bonds.push_back({ix, iy, o, k < c.graph.aromatic.size() && c.graph.aromatic[k]});
  }
  return lr;
}

static int findAtom(const lf::LinkResidue& r, const char* name) {
  for (size_t i = 0; i < r.names.size(); ++i) if (r.names[i] == name) return (int)i;
  return -1;
}

static lf::Component makeLigand(const char* code, int natoms) {
  lf::Component c;
  c.code = code;
  c.type = "NON-POLYMER";
  c.graph.fromCcd = true;
  c.graph.hasConformer = true;
  for (int i = 0; i < natoms; ++i) {
    lf::CompAtom a;
    a.name = "C" + std::to_string(i + 1);
    a.element = (i == 0) ? 6 : (i % 7 == 0) ? 7 : (i % 5 == 0) ? 8 : (i % 17 == 0) ? 16 : 6;
    a.charge = 0;
    a.x = 1.5 * std::cos(i * 0.4);
    a.y = 1.5 * std::sin(i * 0.4);
    a.z = 0.25 * (i % 9);
    c.atoms.push_back(a);
    c.graph.names.push_back(a.name);
    c.graph.elements.push_back(a.element == 6 ? "C" : a.element == 7 ? "N" : a.element == 8 ? "O" : "S");
    c.graph.leaving.push_back(false);
    c.graph.charges.push_back(0);
    c.graph.conformer.push_back({a.x, a.y, a.z});
  }
  for (int i = 0; i + 1 < natoms; ++i) {
    c.bonds.push_back({i, i + 1, 1});
    c.graph.bonds.push_back({c.atoms[i].name, c.atoms[i + 1].name, "SING"});
    c.graph.aromatic.push_back(false);
  }
  for (int i = 8; i + 3 < natoms; i += 8) {
    c.bonds.push_back({i, i + 2, 1});
    c.graph.bonds.push_back({c.atoms[i].name, c.atoms[i + 2].name, "SING"});
    c.graph.aromatic.push_back(false);
    c.bonds.push_back({i, i + 3, 1});
    c.graph.bonds.push_back({c.atoms[i].name, c.atoms[i + 3].name, "SING"});
    c.graph.aromatic.push_back(false);
  }
  return c;
}

static lf::LinkResidue makeSimpleRes(const char* code, bool finite,
                                     std::vector<std::tuple<const char*, const char*, int, bool>> atoms,
                                     std::vector<std::tuple<int, int, int, bool>> bonds) {
  lf::LinkResidue r;
  r.code = code;
  r.finite = finite;
  for (auto& [n, el, q, lv] : atoms) {
    r.names.emplace_back(n);
    r.elements.emplace_back(el);
    r.charges.push_back(q);
    r.leaving.push_back(lv);
  }
  for (auto& [i, j, o, ar] : bonds) r.bonds.push_back({i, j, o, ar});
  return r;
}

int main(int argc, char** argv) {
  using Clock = std::chrono::steady_clock;
  const bool dumpOnly = argc > 1 && std::string(argv[1]) == "--dump";
  uint64_t totalHash = 14695981039346656037ULL;

  auto mixRes = [&](const char* label, const std::vector<std::tuple<int, std::string, int>>& res) {
    uint64_t h = hashCharges(res);
    mixVal(totalHash, h);
    if (dumpOnly) printf("HASH %-36s %016llx (n=%zu)\n", label, (unsigned long long)h, res.size());
  };
  auto mixInt = [&](const char* label, int v) {
    mixVal(totalHash, v);
    if (dumpOnly) printf("INT  %-36s %d\n", label, v);
  };
  auto mixErr = [&](const char* label, const std::string& e) {
    mixStr(totalHash, e);
    if (dumpOnly) printf("ERR  %-36s %s\n", label, e.c_str());
  };

  // 1. Real terminal P=O -> P-O(-) (Lys NZ + phosphate/ATP PG)
  {
    auto lys = makeSimpleRes("LYS", false,
        {{"CE", "C", 0, false}, {"NZ", "N", 0, false}, {"HZ1", "H", 0, false}, {"HZ2", "H", 0, false}, {"HZ3", "H", 0, false}},
        {{0, 1, 1, false}, {1, 2, 1, false}, {1, 3, 1, false}, {1, 4, 1, false}});
    auto atp = makeSimpleRes("ATP", true,
        {{"O3B", "O", 0, false}, {"PG", "P", 0, false}, {"O1G", "O", 0, false}, {"O2G", "O", -1, false}, {"O3G", "O", 0, false}, {"HO3G", "H", 0, false}},
        {{0, 1, 1, false}, {1, 2, 2, false}, {1, 3, 1, false}, {1, 4, 1, false}, {4, 5, 1, false}});
    mixRes("lys_atp_pg", lf::linkProductCharges({lys, atp}, {{0, 1, 1, 1, 1}}));
    // Double bond Lys NZ (with no displaceable H) = ATP PG must throw
    auto lysNoH = makeSimpleRes("LY0", false,
        {{"CE", "C", 0, false}, {"C1", "C", 0, false}, {"C2", "C", 0, false}, {"NZ", "N", 0, false}},
        {{0, 3, 1, false}, {1, 3, 1, false}, {2, 3, 1, false}});
    mixErr("lys_atp_double_err", expectThrows([&] {
      lf::linkProductCharges({lysNoH, atp}, {{0, 3, 1, 1, 2}});
    }, "double bond Lys NZ = ATP PG should throw"));
    // inferLinkOrder single
    mixInt("infer_lys_atp", lf::inferLinkOrder(lys, "NZ", atp, "PG"));
  }

  // 2. Cacodylate-like leaving double bond restoration (terminal O/S/N with H and with charge -1)
  {
    auto resA = makeSimpleRes("CAC", true,
        {{"AS", "C", 0, false}, {"O1", "O", 0, true}, {"O2", "O", -1, false}, {"N3", "N", 0, false}, {"H31", "H", 0, false}, {"H32", "H", 0, false}},
        {{0, 1, 2, false}, {0, 2, 1, false}, {0, 3, 1, false}, {3, 4, 1, false}, {3, 5, 1, false}});
    auto resB = makeSimpleRes("CYS", false,
        {{"CB", "C", 0, false}, {"SG", "S", 0, false}, {"HG", "H", 0, true}},
        {{0, 1, 1, false}, {1, 2, 1, false}});
    mixErr("cac_ambiguous_restore", expectThrows([&] {
      lf::linkProductCharges({resA, resB}, {{0, 0, 1, 1, 1}});
    }, "ambiguous bond-order restore should throw"));
    // Unambiguous: only O2(-1)
    auto resA2 = makeSimpleRes("CA2", true,
        {{"C1", "C", 0, false}, {"O1", "O", 0, true}, {"O2", "O", -1, false}, {"C2", "C", 0, false}},
        {{0, 1, 2, false}, {0, 2, 1, false}, {0, 3, 1, false}});
    mixRes("cac_restore_o_minus", lf::linkProductCharges({resA2, resB}, {{0, 0, 1, 1, 1}}));
    mixInt("infer_ca2_cys", lf::inferLinkOrder(resA2, "C1", resB, "SG"));
    // Unambiguous: only O3-H
    auto resA3 = makeSimpleRes("CA3", true,
        {{"C1", "C", 0, false}, {"O1", "O", 0, true}, {"O3", "O", 0, false}, {"H3", "H", 0, false}},
        {{0, 1, 2, false}, {0, 2, 1, false}, {2, 3, 1, false}});
    mixRes("cac_restore_oh", lf::linkProductCharges({resA3, resB}, {{0, 0, 1, 1, 1}}));
  }

  // 3. Overvalent carbon: displace H, carbonyl+foreign remove N+H, C=O->C-O(-), lowerMultipleBond
  {
    auto cH = makeSimpleRes("CHX", true,
        {{"C1", "C", 0, false}, {"C2", "C", 0, false}, {"H1", "H", 0, false}, {"H2", "H", 0, false}, {"H3", "H", 0, false}},
        {{0, 1, 1, false}, {0, 2, 1, false}, {0, 3, 1, false}, {0, 4, 1, false}});
    auto lig = makeSimpleRes("LG1", true,
        {{"C1", "C", 0, false}, {"C2", "C", 0, false}},
        {{0, 1, 1, false}});
    mixRes("overval_c_displace_h", lf::linkProductCharges({cH, lig}, {{0, 0, 1, 0, 1}}));

    // Carbonyl + foreign + unresolved N leaving group
    auto amide = makeSimpleRes("AMD", false,
        {{"CA", "C", 0, false}, {"C", "C", 0, false}, {"O", "O", 0, false}, {"N", "N", 0, false}, {"HN", "H", 0, false}},
        {{0, 1, 1, false}, {1, 2, 2, false}, {1, 3, 1, false}, {3, 4, 1, false}});
    mixRes("overval_c_amide_drop_n", lf::linkProductCharges({amide, lig}, {{0, 1, 1, 0, 1}}));

    // Carbonyl + foreign, no unresolved N -> C=O becomes C-O(-)
    auto keto = makeSimpleRes("KTO", true,
        {{"C1", "C", 0, false}, {"C2", "C", 0, false}, {"C3", "C", 0, false}, {"O1", "O", 0, false}},
        {{0, 1, 1, false}, {0, 2, 1, false}, {0, 3, 2, false}});
    mixRes("overval_c_to_o_minus", lf::linkProductCharges({keto, lig}, {{0, 0, 1, 0, 1}}));
  }

  // 4. All applyCharges transitions + normaliseAmides + isolated-atom error + leaving group edge case (non-leaving H on leaving heavy)
  {
    // Non-leaving H attached to leaving heavy atom O1 (leavingGroups must still remove {O1, H1}!)
    auto rLvH = makeSimpleRes("LVH", true,
        {{"C1", "C", 0, false}, {"O1", "O", 0, true}, {"H1", "H", 0, false}, {"C2", "C", 0, false}},
        {{0, 1, 1, false}, {1, 2, 1, false}, {0, 3, 1, false}});
    auto rB = makeSimpleRes("B1", true,
        {{"C1", "C", 0, false}, {"O1", "O", 0, false}},
        {{0, 1, 1, false}});
    mixRes("nonleaving_h_on_leaving_heavy", lf::linkProductCharges({rLvH, rB}, {{0, 0, 1, 0, 1}}));

    // Boron 0 deg4 -> -1, Carbon +1 deg4 -> 0, O -1 deg2 -> 0, O 0 deg3 -> +1, Se 0 deg3 -> +1
    auto bRes = makeSimpleRes("BOR", true, {{"B1", "B", 0, false}, {"C1", "C", 0, false}, {"C2", "C", 0, false}, {"C3", "C", 0, false}},
                              {{0, 1, 1, false}, {0, 2, 1, false}, {0, 3, 1, false}});
    auto oRes = makeSimpleRes("OXY", true, {{"O1", "O", -1, false}, {"C1", "C", 0, false}}, {{0, 1, 1, false}});
    mixRes("charge_b_and_o_minus", lf::linkProductCharges({bRes, oRes}, {{0, 0, 1, 0, 1}}));

    auto o3Res = makeSimpleRes("OX3", true, {{"O1", "O", 0, false}, {"C1", "C", 0, false}, {"C2", "C", 0, false}},
                               {{0, 1, 1, false}, {0, 2, 1, false}});
    auto sRes = makeSimpleRes("SUL", true, {{"S1", "S", 0, false}, {"C1", "C", 0, false}, {"C2", "C", 0, false}},
                              {{0, 1, 1, false}, {0, 2, 1, false}});
    mixRes("charge_o3_and_s3", lf::linkProductCharges({o3Res, sRes}, {{0, 0, 1, 0, 1}}));

    auto seRes = makeSimpleRes("SEL", true, {{"SE1", "SE", 0, false}, {"C1", "C", 0, false}, {"C2", "C", 0, false}},
                               {{0, 1, 1, false}, {0, 2, 1, false}});
    auto cPos = makeSimpleRes("CPOS", true, {{"C1", "C", 1, false}, {"C2", "C", 0, false}, {"C3", "C", 0, false}, {"C4", "C", 0, false}},
                              {{0, 1, 1, false}, {0, 2, 1, false}, {0, 3, 1, false}});
    mixRes("charge_se3_and_cpos", lf::linkProductCharges({seRes, cPos}, {{0, 0, 1, 0, 1}}));

    // Duplicate inter-residue bond deduplication (only first order=1 kept)
    mixRes("dup_inter_bond", lf::linkProductCharges({bRes, oRes}, {{0, 0, 1, 0, 1}, {1, 0, 0, 0, 2}}));

    // Isolated linked atom error
    auto iso = makeSimpleRes("ISO", true, {{"C1", "C", 0, false}, {"C2", "C", 0, false}}, {});
    mixErr("isolated_linked_err", expectThrows([&] {
      lf::linkProductCharges({iso, rB}, {{0, 0, 1, 0, 1}});
    }, "isolated linked atom should throw"));

    // Amide N neutralisation (with H -> neutralised; without H -> throws)
    auto asn = makeSimpleRes("ASN", false,
        {{"CG", "C", 0, false}, {"OD1", "O", 0, false}, {"ND2", "N", 0, false}, {"HD21", "H", 0, false}, {"HD22", "H", 0, false}},
        {{0, 1, 2, false}, {0, 2, 1, false}, {2, 3, 1, false}, {2, 4, 1, false}});
    auto nag = makeSimpleRes("NAG", true,
        {{"C1", "C", 0, false}, {"C2", "C", 0, false}, {"O5", "O", 0, false}, {"O1", "O", 0, true}, {"HO1", "H", 0, true}},
        {{0, 1, 1, false}, {0, 2, 1, false}, {0, 3, 1, false}, {3, 4, 1, false}});
    mixRes("asn_nag_nglyco", lf::linkProductCharges({asn, nag}, {{0, 2, 1, 0, 1}}));

    auto asnNoH = makeSimpleRes("AS0", false,
        {{"CG", "C", 0, false}, {"OD1", "O", 0, false}, {"ND2", "N", 0, false}, {"C1", "C", 0, false}, {"C2", "C", 0, false}},
        {{0, 1, 2, false}, {0, 2, 1, false}, {2, 3, 1, false}, {2, 4, 1, false}});
    mixErr("amide_no_h_err", expectThrows([&] {
      lf::linkProductCharges({asnNoH, nag}, {{0, 2, 1, 0, 1}});
    }, "amide without H should throw"));

    // Rebalance terminal N=C-N
    auto termN = makeSimpleRes("TMN", true,
        {{"N1", "N", 0, false}, {"C1", "C", 0, false}, {"N2", "N", 0, false}, {"HN2", "H", 0, false}, {"C2", "C", 0, false}},
        {{0, 1, 2, false}, {1, 2, 1, false}, {2, 3, 1, false}, {1, 4, 1, false}});
    mixRes("rebalance_terminal_n", lf::linkProductCharges({termN, rB}, {{0, 0, 1, 0, 1}}));

    // S degree 3 displace H
    auto sH = makeSimpleRes("SH3", true,
        {{"S1", "S", 0, false}, {"C1", "C", 0, false}, {"HS", "H", 0, false}},
        {{0, 1, 1, false}, {0, 2, 1, false}});
    mixRes("s_deg3_displace_h", lf::linkProductCharges({sH, rB}, {{0, 0, 1, 0, 1}}));

    // Aromatic inferLinkOrder & missing atom & zero capacity
    auto arom = makeSimpleRes("ARM", true,
        {{"C1", "C", 0, false}, {"O1", "O", 0, true}},
        {{0, 1, 1, true}});
    mixInt("infer_arom", lf::inferLinkOrder(arom, "C1", rB, "C1"));
    mixErr("infer_missing_err", expectThrows([&] {
      lf::inferLinkOrder(arom, "NOPE", rB, "C1");
    }, "missing atom should throw"));
    auto fullC = makeSimpleRes("FLC", true,
        {{"C1", "C", 0, false}, {"C2", "C", 0, false}, {"C3", "C", 0, false}, {"C4", "C", 0, false}, {"C5", "C", 0, false}},
        {{0, 1, 1, false}, {0, 2, 1, false}, {0, 3, 1, false}, {0, 4, 1, false}});
    mixErr("infer_zero_cap_err", expectThrows([&] {
      lf::inferLinkOrder(arom, "C1", fullC, "C1");
    }, "zero capacity should throw"));
  }

  // 5. Real multi-disulfide protein benchmark (20 disulfides = 40 CYS + flanking residues from standardComponentTexts!)
  double msDisulf = 0;
  {
    const auto& texts = lf::standardComponentTexts();
    lf::LinkResidue cysLr = fromComponent(lf::parseCcdComponent(texts.at("CYS")), false);
    lf::LinkResidue alaLr = fromComponent(lf::parseCcdComponent(texts.at("ALA")), false);
    const int cysN = findAtom(cysLr, "N"), cysC = findAtom(cysLr, "C"), cysSG = findAtom(cysLr, "SG");
    const int alaN = findAtom(alaLr, "N"), alaC = findAtom(alaLr, "C");
    const int NPAIR = 20;
    std::vector<lf::LinkResidue> rs;
    std::vector<lf::LinkBond> links;
    // Each CYS has flanking ALA(prev) and ALA(next): 60 * 2 = 120 residues total
    for (int i = 0; i < NPAIR * 2; ++i) {
      int rPrev = (int)rs.size(); rs.push_back(alaLr);
      int rCys = (int)rs.size(); rs.push_back(cysLr);
      int rNext = (int)rs.size(); rs.push_back(alaLr);
      links.push_back({rPrev, alaC, rCys, cysN, 1});
      links.push_back({rCys, cysC, rNext, alaN, 1});
    }
    for (int i = 0; i < NPAIR; ++i) {
      int c1 = (i * 2) * 3 + 1;
      int c2 = (i * 2 + 1) * 3 + 1;
      links.push_back({c1, cysSG, c2, cysSG, 1});
    }
    auto t0 = Clock::now();
    auto out = lf::linkProductCharges(rs, links);
    msDisulf = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    mixRes("real_20_disulfides_120res", out);
  }

  // 6. Real end-to-end RF3 featuriseProtein (20 ligands x 40 atoms + 20 covalent links + declaredBondCharge)
  double msRf3 = 0;
  {
    static const char AA[] = "ARNDCQEGHILKMFPSTWYV";
    std::string seqA(350, 'A'), seqB(150, 'A');
    for (int i = 0; i < 350; ++i) seqA[i] = AA[(i * 7 + 3) % 20];
    for (int i = 0; i < 150; ++i) seqB[i] = AA[(i * 7 + 8) % 20];
    lf::FeaturiseOptions o;
    o.chainKinds = {"protein", "protein"};
    for (int i = 0; i < 20; ++i) o.ligands.push_back(makeLigand(("L" + std::to_string(i)).c_str(), 40));
    o.centreRefConformers = true;
    o.translateConformers = 2;
    o.conformerSeed = 42;
    o.declaredBondCharge = true;
    o.atomizeLigandBonded = true;
    o.declaredPolymerBonds = 3;
    for (int i = 0; i < 20; ++i) {
      lf::DeclaredBond d;
      d.from = {0, 10 + i * 5, true, "CA"};
      d.to = {2 + i, 1, true, "C1"};
      d.linkOrder = 1;
      o.bonds.push_back(d);
    }
    auto t0 = Clock::now();
    lf::Batch b = lf::featuriseProtein(seqA + ":" + seqB, o);
    msRf3 = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    uint64_t bh = 14695981039346656037ULL;
    fnvMix(bh, b.refCharge.data(), b.refCharge.size() * sizeof(float));
    fnvMix(bh, b.refPos.data(), b.refPos.size() * sizeof(float));
    fnvMix(bh, b.refElement.data(), b.refElement.size() * sizeof(int));
    fnvMix(bh, b.chiralKeys.data(), b.chiralKeys.size() * sizeof(int));
    mixVal(totalHash, bh);
    if (dumpOnly) printf("HASH %-36s %016llx (T=%d)\n", "e2e_rf3_20lig_20bond", (unsigned long long)bh, b.tokens);
  }

  printf("TOTAL_HASH %016llx\n", (unsigned long long)totalHash);
  printf("TIME real_20_disulfides_120res: %.2f ms\n", msDisulf);
  printf("TIME e2e_rf3_20lig_20bond     : %.2f ms\n", msRf3);
  if (!dumpOnly) {
    check(totalHash == 0x67367bbf0edc03f3ULL, "bit-exact parity hash mismatch vs upstream/faster 8e21306");
    check(msDisulf < 20.0, "real_20_disulfides_120res must complete well under 20 ms");
    check(msRf3 < 100.0, "e2e_rf3_20lig_20bond must complete well under 100 ms");
  }
  printf("PASS rf3_link_chemistry_perf_parity_test\n");
  return 0;
}
