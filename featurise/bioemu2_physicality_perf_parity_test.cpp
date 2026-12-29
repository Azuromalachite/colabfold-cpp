// Standalone parity + benchmark suite for lf::bioemu2::physicality (W74).
// Verifies exact output digest parity across realistic multi-chain proteins,
// disulfide ambiguity, ligands, extreme coordinates (1e100), non-finite atoms,
// and all filter presets, plus timed microbenchmarks under --bench.
#include "bioemu2_physicality.h"
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>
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
    fnvStr(h, "extreme1e100");
    fnvStats(h, ph::geometry(small.protein, ext));

    std::vector<ph::Point> neg0 = sel;
    for (size_t i = 0; i < neg0.size(); ++i)
      neg0[i] = {(i % 2 ? -0.0 : 0.0) + (i % 5) * 0.45, -0.01 * static_cast<double>(i % 7), 0.0};
    fnvStr(h, "neg0");
    fnvStats(h, ph::geometry(small.protein, neg0));

    // Boundary just above 1e14 triggers fallback path too.
    std::vector<ph::Point> edge15 = sel;
    for (auto& pt : edge15) { pt[0] += 1.0001e14; pt[1] -= 1.0001e14; }
    fnvStr(h, "edge1e14");
    fnvStats(h, ph::geometry(small.protein, edge15));

    // Non-finite early exit.
    std::vector<ph::Point> nanC = sel;
    nanC[nanC.size() / 2][1] = std::numeric_limits<double>::quiet_NaN();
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
    fnvStr(h, "modelResIdx_SE_P_dup");
    fnvStats(h, ph::topology(p));
    fnvStats(h, ph::geometry(p, makeSelectedCoords(p, coords)));
    for (const char* m : modes) fnvStr(h, lf::input::dump(ph::check(sev, coords, m)));
  }

  if (!bench) {
    std::printf("bioemu2_physicality_perf_parity_test: OK h=%016llx\n",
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
