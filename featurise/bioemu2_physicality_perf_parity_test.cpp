// Standalone parity + benchmark suite for lf::bioemu2::physicality (W74).
// Verifies exact parity of topology(), geometry() and check() with the plain reference below (every pair of
// atoms, no cell list; sorted edge sets, no hash table) across realistic multi-chain proteins, disulfide
// ambiguity, ligands, extreme coordinates (1e100), non-finite atoms, and all filter presets, plus timed
// microbenchmarks under --bench. The digest that is printed is a fingerprint to compare across builds by hand:
// nothing here reads it, which is why the reference is what the exit status stands on.
#include "bioemu2_physicality.h"
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <vector>

namespace be = lf::bioemu2;
namespace ph = be::physicality;

namespace {

constexpr uint64_t kFnvOffset = 14695981039346656037ULL;
constexpr uint64_t kFnvPrime = 1099511628211ULL;

void fnvByte(uint64_t& h, uint8_t b) {
  h ^= b;
  h *= kFnvPrime;
}
void fnvStr(uint64_t& h, const std::string& s) {
  for (unsigned char ch : s) fnvByte(h, ch);
  fnvByte(h, 0xff);
}
void fnvStats(uint64_t& h, const ph::Stats& st) {
  for (const auto& kv : st) {
    fnvStr(h, kv.first);
    const uint64_t v = static_cast<uint64_t>(static_cast<int64_t>(kv.second));
    for (int i = 0; i < 8; ++i) fnvByte(h, static_cast<uint8_t>((v >> (i * 8)) & 0xff));
  }
}

struct CaseData {
  std::string name;
  lf::Json meta;
  ph::Protein protein;
  std::vector<ph::Point> coords;
};

std::string makeSeq(int n, int seed) {
  static constexpr const char* kAA = "ACDEFGHIKLMNPQRSTVWY";
  std::string s;
  s.reserve(n);
  uint32_t x = static_cast<uint32_t>(seed * 2654435761u + 12345u);
  for (int i = 0; i < n; ++i) {
    x = x * 1664525u + 1013904223u;
    s.push_back(kAA[(x >> 24) % 20]);
  }
  return s;
}

std::vector<ph::Point> makeCoords(const ph::Protein& p, int nAll, int seed, double scale, bool compress = false) {
  std::vector<ph::Point> xyz(nAll, {0.0, 0.0, 0.0});
  uint32_t x = static_cast<uint32_t>(seed * 2246822519u + 98765u);
  auto next = [&]() -> double {
    x = x * 1664525u + 1013904223u;
    return static_cast<double>(x) / 4294967296.0;
  };
  for (size_t k = 0; k < p.spans.size(); ++k) {
    const int lo = p.spans[k].first, hi = p.spans[k].second;
    const int ch = p.chain[lo];
    const double baseX = compress ? (static_cast<double>(k % 12) * 1.6 + ch * 1.1)
                                  : (static_cast<double>(k) * 3.8 * scale + ch * 4.5);
    const double baseY = compress ? (static_cast<double>((k / 12) % 12) * 1.6)
                                  : (ch * 12.0 + std::sin(static_cast<double>(k) * 0.4) * 3.0);
    const double baseZ = compress ? (static_cast<double>(k / 144) * 1.6)
                                  : (std::cos(static_cast<double>(k) * 0.3) * 3.0);
    for (int a = lo; a < hi; ++a) {
      const int orig = p.idx[a];
      const int off = a - lo;
      const double rx = (next() - 0.5) * (compress ? 1.8 : 2.8);
      const double ry = (next() - 0.5) * (compress ? 1.8 : 2.8);
      const double rz = (next() - 0.5) * (compress ? 1.8 : 2.8);
      xyz[orig] = {baseX + (off % 4) * 1.45 * (compress ? 0.55 : 1.0) + rx * 0.35,
                   baseY + ((off / 4) % 4) * 1.45 * (compress ? 0.55 : 1.0) + ry * 0.35,
                   baseZ + (off / 16) * 1.45 * (compress ? 0.55 : 1.0) + rz * 0.35};
    }
  }
  return xyz;
}

std::vector<ph::Point> makeSelectedCoords(const ph::Protein& p, const std::vector<ph::Point>& all) {
  std::vector<ph::Point> out;
  out.reserve(p.idx.size());
  for (int i : p.idx) out.push_back(all[i]);
  return out;
}

CaseData makeProteinCase(const std::string& name, const std::vector<int>& chainLens, int seed,
                         double scale = 1.0, bool compress = false, bool forceCys = false) {
  be::Job job;
  for (size_t ci = 0; ci < chainLens.size(); ++ci) {
    be::Chain ch;
    ch.id = std::string(1, static_cast<char>('A' + ci));
    ch.kind = "protein";
    ch.sequence = forceCys ? std::string(chainLens[ci], 'C') : makeSeq(chainLens[ci], seed + static_cast<int>(ci) * 17);
    job.chains.push_back(std::move(ch));
  }
  const auto f = be::featurise(job, {}, "structure", nullptr, {});
  lf::Json meta = ph::metadata(f, job, [](const auto&, int r) { return r; });
  ph::Protein p(meta);
  auto all = makeCoords(p, f.atoms, seed, scale, compress);
  if (forceCys) {
    // Arrange SGs into a mix of unique disulfides (2.0 A), ambiguous triples (2.0 + 2.15 A), and clashes (1.4 A).
    std::vector<int> sgs;
    for (int a = 0; a < static_cast<int>(p.idx.size()); ++a)
      if (p.labels[a] == "CYS" && p.names[a] == "SG") sgs.push_back(p.idx[a]);
    for (size_t i = 0; i + 1 < sgs.size(); i += 5) {
      const double x = static_cast<double>(i) * 10.0;
      all[sgs[i]] = {x, 0.0, 0.0};
      all[sgs[i + 1]] = {x + 2.0, 0.0, 0.0};
      if (i + 2 < sgs.size() && (i / 5) % 2 == 0) all[sgs[i + 2]] = {x - 2.15, 0.0, 0.0};
      if (i + 3 < sgs.size() && (i / 5) % 3 == 0) all[sgs[i + 3]] = {x + 1.4, 0.0, 0.0};
    }
  }
  return CaseData{name, std::move(meta), std::move(p), std::move(all)};
}

lf::Json makeLigandJson() {
  return lf::input::json(R"({
    "names": ["N","CA","C","O","CB","SG","N","CA","C","O","CB","SG","C1","C2","O1","N","CA","C","O"],
    "labels": ["CYS","CYS","CYS","CYS","CYS","CYS","CYS","CYS","CYS","CYS","CYS","CYS","LIG","LIG","LIG","GLY","GLY","GLY","GLY"],
    "residueIdx": [0,0,0,0,0,0,1,1,1,1,1,1,2,2,2,3,3,3,3],
    "atomAsym": [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1],
    "element": [7,6,6,8,6,16,7,6,6,8,6,16,6,6,8,7,6,6,8],
    "bonds": [[0,1],[1,2],[2,3],[1,4],[4,5],[2,6],[6,7],[7,8],[8,9],[7,10],[10,11],[5,11],[12,13],[13,14],[15,16],[16,17],[17,18]],
    "declared": [[5,11]]
  })");
}

// ---- Reference: the report as it was before the integer half-shell cell list and the O(B) edge table (f5164f8),
// with #554's per-atom labels. Every unordered pair of atoms is visited; nothing is shared with the header's
// neighbour search, edge table, element codes or chain cache, only its Protein and its two lookup tables
// (window, maxValence), which that change left alone.
namespace ref {

ph::Stats topology(const ph::Protein& p) {
  using Edge = std::tuple<int, std::string, int, std::string>;
  auto edge = [](int r1, std::string a1, int r2, std::string a2) -> Edge {
    return (r1 > r2 || (r1 == r2 && a1 > a2)) ? Edge{r2, a2, r1, a1} : Edge{r1, a1, r2, a2};
  };
  int duplicates = 0, mismatch = 0;
  std::set<Edge> expected, current;
  std::map<int, int> previous;
  const auto& refs = ph::references();
  for (size_t k = 0; k < p.spans.size(); ++k) {
    const int lo = p.spans[k].first, hi = p.spans[k].second, c = p.chain[lo];
    if (p.isLigand[k]) { previous.erase(c); continue; }
    std::set<std::string> have(p.names.begin() + lo, p.names.begin() + hi);
    duplicates += (int)have.size() != hi - lo;
    const int si = p.stdIdx[k];
    if (si >= 0) mismatch += !std::equal(have.begin(), have.end(), refs[si].atoms.begin(), refs[si].atoms.end());
    if (p.hasBackbone[k]) {
      const int rk = (int)k;
      expected.insert(edge(rk, "N", rk, "CA"));
      expected.insert(edge(rk, "CA", rk, "C"));
      expected.insert(edge(rk, "C", rk, "O"));
      if (si >= 0)
        for (const auto& [a, b] : refs[si].side) expected.insert(edge(rk, a, rk, b));
      auto pit = previous.find(c);
      if (pit != previous.end() && p.position[lo] == p.position[p.spans[pit->second].first] + 1LL)
        expected.insert(edge(pit->second, "C", rk, "N"));
      previous[c] = rk;
    } else previous.erase(c);
  }
  for (auto [a, b] : p.declared)
    if (p.atomStdIdx[a] >= 0 && p.atomStdIdx[b] >= 0)
      expected.insert(edge(p.resOf[a], p.names[a], p.resOf[b], p.names[b]));
  for (auto [a, b] : p.bonds) {
    const Edge e = edge(p.resOf[a], p.names[a], p.resOf[b], p.names[b]);
    if ((p.atomStdIdx[a] >= 0 && p.atomStdIdx[b] >= 0 && !p.atomIsLigand[a] && !p.atomIsLigand[b]) || expected.count(e))
      current.insert(e);
  }
  int different = 0;
  for (const auto& e : expected) different += !current.count(e);
  for (const auto& e : current) different += !expected.count(e);
  return {{"duplicate_atoms", duplicates}, {"atoms_mismatch", mismatch}, {"bonds_mismatch", different}};
}

ph::Stats geometry(const ph::Protein& p, const std::vector<ph::Point>& c) {
  int badBackbone = 0, badSidechain = 0, badSulfur = 0, withinClashes = 0, valenceExceeded = 0;
  int isolatedAtoms = 0, sameChainClashes = 0, crossChainClashes = 0, nonFinite = 0;
  auto stats = [&]() -> ph::Stats {
    return {{"bad_bonds_backbone", badBackbone}, {"bad_bonds_sidechain", badSidechain},
            {"bad_bonds_sulfur", badSulfur}, {"within_residue_clashes", withinClashes},
            {"valence_exceeded", valenceExceeded}, {"isolated_atoms", isolatedAtoms},
            {"same_chain_residue_clashes", sameChainClashes},
            {"cross_chain_residue_clashes", crossChainClashes}, {"non_finite_atoms", nonFinite}};
  };
  for (const auto& xyz : c)
    if (!std::isfinite(xyz[0]) || !std::isfinite(xyz[1]) || !std::isfinite(xyz[2])) ++nonFinite;
  if (nonFinite) return stats();

  auto dist2 = [&](int a, int b) {
    const double dx = c[a][0] - c[b][0], dy = c[a][1] - c[b][1], dz = c[a][2] - c[b][2];
    return dx * dx + dy * dy + dz * dz;
  };
  auto outside = [&](int a, int b, ph::Window w) {
    const double d = std::sqrt(dist2(a, b));
    return d < w.first || d > w.second;
  };
  const auto& refs = ph::references();
  std::vector<uint8_t> bad(p.spans.size(), 0);
  std::set<ph::Pair> covered;
  std::map<int, int> previous;
  for (size_t k = 0; k < p.spans.size(); ++k) {
    const int lo = p.spans[k].first, hi = p.spans[k].second, ch = p.chain[lo];
    if (p.isLigand[k]) { previous.erase(ch); continue; }
    std::vector<std::pair<std::string, int>> by;  // first-seen order, the last atom of a repeated name
    for (int a = lo; a < hi; ++a) {
      bool found = false;
      for (auto& kv : by) if (kv.first == p.names[a]) { kv.second = a; found = true; break; }
      if (!found) by.push_back({p.names[a], a});
    }
    auto findBy = [&](const std::string& name) -> int {
      for (const auto& kv : by) if (kv.first == name) return kv.second;
      return -1;
    };
    const int si = p.stdIdx[k];
    if (si >= 0) {
      bad[k] = ((int)by.size() != hi - lo) ? 1 : 0;
      for (const auto& name : refs[si].atoms)
        if (!ph::isBackboneAtom(name) && findBy(name) < 0) bad[k] = 1;
    }
    if (p.hasBackbone[k]) {
      auto add = [&](int a, int b, ph::Window w) { badBackbone += outside(a, b, w); covered.insert(ph::pair(a, b)); };
      const int iN = findBy("N"), iCA = findBy("CA"), iC = findBy("C"), iO = findBy("O"), iOXT = findBy("OXT");
      if (iN >= 0 && iCA >= 0) add(iN, iCA, {1.25, 1.70});
      if (iCA >= 0 && iC >= 0) add(iCA, iC, {1.35, 1.70});
      if (iC >= 0 && iO >= 0) add(iC, iO, {0.95, 1.5});
      if (iC >= 0 && iOXT >= 0) add(iC, iOXT, {0.95, 1.5});
      auto pit = previous.find(ch);
      if (pit != previous.end() && iN >= 0 && p.position[lo] == p.position[pit->second] + 1LL)
        add(pit->second, iN, {1.05, 1.65});
      if (iC >= 0) previous[ch] = iC;
      else previous.erase(ch);
    } else previous.erase(ch);
    if (si < 0) continue;
    for (const auto& [na, nb] : refs[si].side) {
      const int ia = findBy(na), ib = findBy(nb);
      if (ia >= 0 && ib >= 0) {
        if (!bad[k] && outside(ia, ib, ph::window(p, ia, ib))) bad[k] = 1;
        covered.insert(ph::pair(ia, ib));
      }
    }
    for (size_t i = 0; !bad[k] && i < by.size(); ++i)
      for (size_t j = i + 1; j < by.size(); ++j)
        if (dist2(by[i].second, by[j].second) < 0.25) { bad[k] = 1; break; }
  }
  for (auto [a, b] : p.bonds) {
    if (p.elements[a] == "S" && p.elements[b] == "S") badSulfur += outside(a, b, {1.8, 2.25});
    if (p.isLigand[p.resOf[a]] || p.isLigand[p.resOf[b]] || covered.count(ph::Pair{a, b})) continue;
    if (outside(a, b, ph::window(p, a, b))) bad[p.resOf[a]] = bad[p.resOf[b]] = 1;
  }
  for (size_t k = 0; k < p.spans.size(); ++k) if (!p.isLigand[k]) badSidechain += bad[k];

  const int n = (int)c.size();
  const std::set<ph::Pair> bonded(p.bonds.begin(), p.bonds.end());
  std::vector<uint8_t> protein(n), eligible(n), cys(n);
  std::vector<int> inferred(n, 0), neighbors(n, 0), partners(n, 0);
  for (int a = 0; a < n; ++a) {
    const int si = p.atomStdIdx[a];
    protein[a] = !p.atomIsLigand[a];
    eligible[a] = protein[a] && !ph::isBackboneAtom(p.names[a]) && p.names[a] != "OXT" &&
                  (si < 0 || refs[si].hasAtom(p.names[a]));
    cys[a] = p.labels[a] == "CYS" && p.names[a] == "SG" && p.elements[a] == "S";
  }
  const double reach = 2.25 * 2.25;
  for (int u = 0; u < n; ++u)
    for (int v = u + 1; v < n; ++v) {
      const double d = dist2(u, v);
      if (d <= reach && cys[u] && cys[v] && p.resOf[u] != p.resOf[v] && d >= 1.8 * 1.8) { ++partners[u]; ++partners[v]; }
    }
  for (int u = 0; u < n; ++u)
    for (int v = u + 1; v < n; ++v) {
      const double d = dist2(u, v);
      if (!(d <= reach)) continue;
      const bool bond = bonded.count({u, v}) > 0, pp = protein[u] && protein[v];
      if (pp && d < 1.0) ++withinClashes;
      if (pp && d <= 1.9 * 1.9) { ++inferred[u]; ++inferred[v]; }
      if (pp) {
        const double maxNeighbor = bond ? std::max(2.0, ph::window(p, u, v).second) : 2.0;
        if (d <= maxNeighbor * maxNeighbor) { ++neighbors[u]; ++neighbors[v]; }
      }
      bool clash = d < 4.0;
      if (clash && cys[u] && cys[v] && p.resOf[u] != p.resOf[v] && d >= 1.8 * 1.8 && partners[u] == 1 && partners[v] == 1)
        clash = false;
      if (p.resOf[u] != p.resOf[v] && !bond && clash) {
        if (p.chain[u] == p.chain[v]) { if (eligible[u] && eligible[v]) ++sameChainClashes; }
        else ++crossChainClashes;
      }
    }
  for (int a = 0; a < n; ++a) {
    valenceExceeded += inferred[a] > ph::maxValence(p.elements[a]);
    isolatedAtoms += protein[a] && neighbors[a] == 0;
  }
  return stats();
}

}  // namespace ref

int gChecks = 0;
ph::Stats gSeen;  // the largest value the reference gave each statistic, over every case

std::string statsText(const ph::Stats& st) {
  std::string out;
  for (const auto& kv : st) out += kv.first + "=" + std::to_string(kv.second) + " ";
  return out;
}
void expectStats(const std::string& what, const ph::Stats& got, const ph::Stats& want) {
  ++gChecks;
  for (const auto& kv : want) gSeen[kv.first] = std::max(gSeen[kv.first], kv.second);
  if (got == want) return;
  std::fprintf(stderr, "FAIL: %s\n  header:    %s\n  reference: %s\n", what.c_str(), statsText(got).c_str(),
               statsText(want).c_str());
  std::exit(1);
}
void expect(bool ok, const std::string& what) {
  ++gChecks;
  if (ok) return;
  std::fprintf(stderr, "FAIL: %s\n", what.c_str());
  std::exit(1);
}

// topology(), geometry() and each preset's check() of one case against the reference. Returns nothing: it exits.
void expectCase(const std::string& name, const lf::Json* meta, const std::vector<ph::Point>* all,
                const ph::Protein& p, const std::vector<ph::Point>& sel) {
  const ph::Stats wantTopology = ref::topology(p), wantGeometry = ref::geometry(p, sel);
  expectStats(name + " topology", ph::topology(p), wantTopology);
  expectStats(name + " geometry", ph::geometry(p, sel), wantGeometry);
  if (!meta) return;
  ph::Stats want = wantGeometry;
  want.insert(wantTopology.begin(), wantTopology.end());
  static const char* const kChecks[11] = {
      "bad_bonds_backbone", "bad_bonds_sidechain", "bad_bonds_sulfur", "within_residue_clashes",
      "valence_exceeded", "isolated_atoms", "same_chain_residue_clashes", "cross_chain_residue_clashes",
      "duplicate_atoms", "atoms_mismatch", "bonds_mismatch"};
  static const std::map<std::string, std::array<double, 11>> kLimits = {
      {"no_violations", {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}},
      {"high_quality", {5, 10, 0, 5, 10, 1, 10, 5, 0, 0, 0}},
      {"high_quality_per_residue", {.05, .1, 0, .05, .1, .01, .1, .05, 0, 0, 0}}};
  for (const auto& [mode, limits] : kLimits) {
    const lf::Json r = ph::check(*meta, *all, mode);
    ph::Stats got;
    for (const auto& kv : r.get("stats")->o) got[kv.first] = (int)kv.second.n;
    expectStats(name + " check(" + mode + ") stats", got, want);
    std::string reason = want.at("non_finite_atoms") ? "non_finite_atoms" : "";
    for (size_t i = 0; reason.empty() && i < 11; ++i) {
      double v = want.at(kChecks[i]);
      if (mode == "high_quality_per_residue") v /= (double)p.spans.size();
      if (v > limits[i]) reason = kChecks[i];
    }
    expect(r.get("status")->s == (reason.empty() ? "passed" : "rejected"),
           name + " check(" + mode + ") status " + r.get("status")->s + ", reference reason '" + reason + "'");
    expect(reason.empty() ? r.get("reason")->isNull() : r.get("reason")->s == reason,
           name + " check(" + mode + ") reason, reference '" + reason + "'");
  }
  expect(ph::check(*meta, *all, "no_filter").get("status")->s == "not_checked", name + " check(no_filter)");
}

template <class Fn>
double timeMs(Fn&& fn, int iters) {
  fn();  // warmup
  const auto t0 = std::chrono::steady_clock::now();
  uint64_t sink = 0;
  for (int i = 0; i < iters; ++i) sink += fn();
  const auto t1 = std::chrono::steady_clock::now();
  if (sink == 0xdeadbeefULL) std::cerr << sink;
  return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

}  // namespace

int main(int argc, char** argv) {
  const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;

  CaseData small = makeProteinCase("small40", {40}, 1);
  CaseData complex480 = makeProteinCase("complex480", {120, 120, 120, 120}, 2);
  CaseData large1200 = makeProteinCase("large1200", {200, 200, 200, 200, 200, 200}, 3);
  CaseData cysRich = makeProteinCase("cysRich180", {90, 90}, 4, 1.0, false, true);
  CaseData dense = makeProteinCase("dense240", {120, 120}, 5, 1.0, true, false);

  uint64_t h = kFnvOffset;
  const char* modes[4] = {"no_filter", "no_violations", "high_quality", "high_quality_per_residue"};

  for (const CaseData* cd : {&small, &complex480, &large1200, &cysRich, &dense}) {
    fnvStr(h, cd->name);
    const auto sel = makeSelectedCoords(cd->protein, cd->coords);
    expectCase(cd->name, &cd->meta, &cd->coords, cd->protein, sel);
    fnvStats(h, ph::topology(cd->protein));
    fnvStats(h, ph::geometry(cd->protein, sel));
    for (const char* m : modes) {
      fnvStr(h, lf::input::dump(ph::check(cd->meta, cd->coords, m)));
    }
  }

  // Ligand + disulfide + single-residue chain filter case.
  {
    const lf::Json lig = makeLigandJson();
    const ph::Protein p(lig);
    std::vector<ph::Point> coords = {
        {0.0, 0.0, 0.0}, {1.45, 0.0, 0.0}, {2.8, 0.5, 0.0}, {3.0, 1.7, 0.0}, {1.5, 1.5, 0.0}, {2.0, 2.5, 0.0},
        {3.9, 0.0, 0.0}, {5.3, 0.2, 0.0}, {6.6, 0.0, 0.0}, {6.8, 1.2, 0.0}, {5.0, 1.5, 0.0}, {4.0, 2.5, 0.0},
        {2.1, 2.5, 0.0}, {3.5, 2.5, 0.0}, {4.0, 3.6, 0.0},
        {9.0, 9.0, 9.0}, {10.4, 9.0, 9.0}, {11.8, 9.0, 9.0}, {12.0, 10.2, 9.0}};
    expectCase("ligand", &lig, &coords, p, makeSelectedCoords(p, coords));
    // The declared SG-SG bond above is 2.0 A long, inside its window, and no other case has a sulfur-sulfur bond:
    // stretched to 2.6 A it is the one bad_bonds_sulfur here. (Not in the digest, which stays as it was.)
    std::vector<ph::Point> stretched = coords;
    stretched[11] = {4.6, 2.5, 0.0};
    expectCase("ligand_stretched_disulfide", &lig, &stretched, p, makeSelectedCoords(p, stretched));
    fnvStr(h, "ligand");
    fnvStats(h, ph::topology(p));
    fnvStats(h, ph::geometry(p, makeSelectedCoords(p, coords)));
    for (const char* m : modes) fnvStr(h, lf::input::dump(ph::check(lig, coords, m)));
  }

  // Extreme coordinates fallback (|xyz| > 1e14 -> double-key cell list) + negative zero boundaries.
  {
    const auto sel = makeSelectedCoords(small.protein, small.coords);
    std::vector<ph::Point> ext(sel.size(), {1e100, -1e100, 1e100});
    for (size_t i = 0; i < ext.size(); i += 3) ext[i] = {1e100 + 2.0, -1e100, 1e100};
    expectCase("extreme1e100", nullptr, nullptr, small.protein, ext);
    fnvStr(h, "extreme1e100");
    fnvStats(h, ph::geometry(small.protein, ext));

    std::vector<ph::Point> neg0 = sel;
    for (size_t i = 0; i < neg0.size(); ++i)
      neg0[i] = {(i % 2 ? -0.0 : 0.0) + (i % 5) * 0.45, -0.01 * static_cast<double>(i % 7), 0.0};
    expectCase("neg0", nullptr, nullptr, small.protein, neg0);
    fnvStr(h, "neg0");
    fnvStats(h, ph::geometry(small.protein, neg0));

    // Boundary just above 1e14 triggers fallback path too.
    std::vector<ph::Point> edge15 = sel;
    for (auto& pt : edge15) { pt[0] += 1.0001e14; pt[1] -= 1.0001e14; }
    expectCase("edge1e14", nullptr, nullptr, small.protein, edge15);
    fnvStr(h, "edge1e14");
    fnvStats(h, ph::geometry(small.protein, edge15));

    // Non-finite early exit.
    std::vector<ph::Point> nanC = sel;
    nanC[nanC.size() / 2][1] = std::numeric_limits<double>::quiet_NaN();
    expectCase("nan", nullptr, nullptr, small.protein, nanC);
    fnvStr(h, "nan");
    fnvStats(h, ph::geometry(small.protein, nanC));
  }

  // Exact topology/geometry edge case: modelResidueIdx override + duplicate atom + SE/P/S/O valence.
  {
    const lf::Json sev = lf::input::json(R"({
      "names": ["N","CA","C","O","SE","CB","CA","P","O","N","CA","C","O"],
      "labels": ["ALA","ALA","ALA","ALA","ALA","ALA","ALA","ALA","ALA","GLY","GLY","GLY","GLY"],
      "residueIdx": [0,0,0,0,0,0,0,0,0,1,1,1,1],
      "modelResidueIdx": [10,10,10,10,10,10,10,10,10,11,11,11,11],
      "atomAsym": [0,0,0,0,0,0,0,0,0,0,0,0,0],
      "element": [7,6,6,8,34,6,6,15,8,7,6,6,8],
      "bonds": [[0,1],[1,2],[2,3],[1,5],[5,4],[4,7],[7,8],[2,9],[9,10],[10,11],[11,12]],
      "declared": [[4,7]]
    })");
    const ph::Protein p(sev);
    std::vector<ph::Point> coords = {
        {0.0, 0.0, 0.0}, {1.45, 0.0, 0.0}, {2.9, 0.0, 0.0}, {3.1, 1.2, 0.0},
        {2.5, 2.0, 0.0}, {1.5, 1.5, 0.0}, {1.45, 0.01, 0.0}, {4.0, 2.0, 0.0}, {4.5, 3.0, 0.0},
        {4.2, 0.0, 0.0}, {5.6, 0.0, 0.0}, {7.0, 0.0, 0.0}, {7.2, 1.2, 0.0}};
    expectCase("modelResIdx_SE_P_dup", &sev, &coords, p, makeSelectedCoords(p, coords));
    fnvStr(h, "modelResIdx_SE_P_dup");
    fnvStats(h, ph::topology(p));
    fnvStats(h, ph::geometry(p, makeSelectedCoords(p, coords)));
    for (const char* m : modes) fnvStr(h, lf::input::dump(ph::check(sev, coords, m)));
  }

  // Agreement on a statistic that no case ever raises is agreement on nothing: 0 == 0 for any neighbour search.
  for (const auto& kv : gSeen)
    expect(kv.second > 0, "no case raises " + kv.first + " (reference: " + statsText(gSeen) + ")");
  expect(gSeen.size() == 12, "the reference reports 12 statistics, saw " + std::to_string(gSeen.size()));

  if (!bench) {
    std::printf("bioemu2_physicality_perf_parity_test: OK (%d checks against the reference) h=%016llx\n", gChecks,
                static_cast<unsigned long long>(h));
    return 0;
  }

  const auto sel480 = makeSelectedCoords(complex480.protein, complex480.coords);
  const auto sel1200 = makeSelectedCoords(large1200.protein, large1200.coords);
  const auto selCys = makeSelectedCoords(cysRich.protein, cysRich.coords);
  const auto selDense = makeSelectedCoords(dense.protein, dense.coords);

  auto run = [](const char* label, double ms) {
    std::printf("%-30s %8.3f ms\n", label, ms);
  };
  run("protein_parse_1200_60x", timeMs([&]() -> uint64_t {
        ph::Protein p(large1200.meta);
        return static_cast<uint64_t>(p.idx.size() + p.bonds.size());
      }, 60));
  run("topology_1200_200x", timeMs([&]() -> uint64_t {
        auto st = ph::topology(large1200.protein);
        return static_cast<uint64_t>(st["bonds_mismatch"] + st["atoms_mismatch"]);
      }, 200));
  run("geometry_complex480_200x", timeMs([&]() -> uint64_t {
        auto st = ph::geometry(complex480.protein, sel480);
        return static_cast<uint64_t>(st["same_chain_residue_clashes"] + st["isolated_atoms"]);
      }, 200));
  run("geometry_large1200_60x", timeMs([&]() -> uint64_t {
        auto st = ph::geometry(large1200.protein, sel1200);
        return static_cast<uint64_t>(st["same_chain_residue_clashes"] + st["isolated_atoms"]);
      }, 60));
  run("geometry_cys_rich180_200x", timeMs([&]() -> uint64_t {
        auto st = ph::geometry(cysRich.protein, selCys);
        return static_cast<uint64_t>(st["same_chain_residue_clashes"] + st["bad_bonds_sulfur"]);
      }, 200));
  run("geometry_dense240_100x", timeMs([&]() -> uint64_t {
        auto st = ph::geometry(dense.protein, selDense);
        return static_cast<uint64_t>(st["within_residue_clashes"] + st["cross_chain_residue_clashes"]);
      }, 100));
  run("check_e2e_480_40x", timeMs([&]() -> uint64_t {
        auto r = ph::check(complex480.meta, complex480.coords, "high_quality_per_residue");
        return static_cast<uint64_t>(r.get("status")->s.size());
      }, 40));
  return 0;
}
