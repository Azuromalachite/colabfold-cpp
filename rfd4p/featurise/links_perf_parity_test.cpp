// Standalone parity and paired ABBA benchmark for rfd4p/featurise/links.h.
// Compile with: c++ -std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off -fsanitize=address,undefined -fno-omit-frame-pointer -Irfd4p/featurise -I. rfd4p/featurise/links_perf_parity_test.cpp
#include "links.h"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
using Block = std::map<std::string, std::map<std::string, std::vector<std::string>>>;

void require(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

uint64_t fnv1a(uint64_t h, const void* data, size_t n) {
  const auto* p = (const unsigned char*)data;
  for (size_t i = 0; i < n; ++i) {
    h ^= p[i];
    h *= 1099511628211ULL;
  }
  return h;
}

uint64_t fnv1aStr(uint64_t h, const std::string& s) {
  const size_t n = s.size();
  h = fnv1a(h, &n, sizeof(n));
  return fnv1a(h, s.data(), n);
}

struct MockSite {
  size_t n = 0;
  std::vector<std::string> element, atomName, resName, chainId, insCode;
  std::vector<int> resId, charge, chainType;
  std::vector<double> x, y, z;
};

rfd4p::links::Comp makeLargeComp(int n) {
  rfd4p::links::Comp c;
  c.names.reserve((size_t)n);
  c.element.reserve((size_t)n);
  c.charge.assign((size_t)n, 0);
  c.leaving.assign((size_t)n, false);
  for (int i = 0; i < n; ++i) {
    c.names.push_back("A" + std::to_string(i));
    c.element.push_back(i % 5 == 0 ? "O" : (i % 7 == 0 ? "N" : (i % 11 == 0 ? "H" : "C")));
    if (i % 9 == 0) c.leaving[(size_t)i] = true;
  }
  // Ring backbone + crosslinks + leaving side branches.
  for (int i = 0; i < n; ++i) {
    if (i > 0) c.bonds.push_back({i - 1, i, rfd4p::links::SINGLE});
    if (i >= 10 && i % 10 == 0) c.bonds.push_back({i - 6, i, rfd4p::links::SINGLE});
  }
  // Add a 2-atom leaving branch off atom 2.
  const int b0 = (int)c.names.size();
  c.names.push_back("LV1"); c.element.push_back("O"); c.charge.push_back(0); c.leaving.push_back(true);
  c.names.push_back("LV2"); c.element.push_back("H"); c.charge.push_back(0); c.leaving.push_back(true);
  c.bonds.push_back({2, b0, rfd4p::links::SINGLE});
  c.bonds.push_back({b0, b0 + 1, rfd4p::links::SINGLE});
  // Add a mixed branch (leaving O attached to non-leaving C -> must NOT be leaving).
  const int m0 = (int)c.names.size();
  c.names.push_back("MX1"); c.element.push_back("C"); c.charge.push_back(0); c.leaving.push_back(false);
  c.names.push_back("MX2"); c.element.push_back("O"); c.charge.push_back(0); c.leaving.push_back(true);
  c.bonds.push_back({3, m0, rfd4p::links::SINGLE});
  c.bonds.push_back({m0, m0 + 1, rfd4p::links::SINGLE});
  return c;
}

std::pair<MockSite, std::vector<std::array<int, 3>>> makePolypeptide(int nRes) {
  MockSite s;
  std::vector<std::array<int, 3>> bonds;
  const char* names[5] = {"N", "CA", "C", "O", "OXT"};
  const char* els[5]   = {"N", "C",  "C", "O", "O"};
  for (int r = 1; r <= nRes; ++r) {
    const int base = (int)s.n;
    const int na = (r == nRes) ? 5 : 4;
    for (int a = 0; a < na; ++a) {
      s.atomName.push_back(names[a]);
      s.element.push_back(els[a]);
      s.resName.push_back("ALA");
      s.chainId.push_back("A");
      s.insCode.push_back("");
      s.resId.push_back(r);
      s.charge.push_back(0);
      s.chainType.push_back(rfd4p::tables::CT_POLYPEPTIDE_L);
      s.x.push_back(r * 3.8 + a * 0.5);
      s.y.push_back(a * 1.2);
      s.z.push_back(0.0);
      ++s.n;
    }
    bonds.push_back({base + 0, base + 1, rfd4p::links::SINGLE});
    bonds.push_back({base + 1, base + 2, rfd4p::links::SINGLE});
    bonds.push_back({base + 2, base + 3, rfd4p::links::DOUBLE});
    if (r == nRes) bonds.push_back({base + 2, base + 4, rfd4p::links::SINGLE});
    if (r > 1) {
      const int prevC = base - 2;
      bonds.push_back({prevC, base + 0, rfd4p::links::SINGLE});
    }
  }
  return {s, bonds};
}

Block makeCustomBlock(int nAtoms) {
  Block b;
  auto& ac = b["chem_comp_atom"];
  auto& bc = b["chem_comp_bond"];
  for (int i = 0; i < nAtoms; ++i) {
    ac["comp_id"].push_back("XYZ");
    ac["atom_id"].push_back("C" + std::to_string(i));
    ac["type_symbol"].push_back(i % 5 == 0 ? "o" : "c");
    ac["charge"].push_back(i == 0 ? "-1" : "?");
    ac["pdbx_leaving_atom_flag"].push_back(i == nAtoms - 1 ? "Y" : "N");
  }
  for (int i = 1; i < nAtoms; ++i) {
    bc["comp_id"].push_back("XYZ");
    bc["atom_id_1"].push_back("C" + std::to_string(i - 1));
    bc["atom_id_2"].push_back("C" + std::to_string(i));
    bc["value_order"].push_back(i % 4 == 0 ? "DOUB" : "SING");
    bc["pdbx_aromatic_flag"].push_back("N");
  }
  return b;
}

uint64_t hashGroups(const rfd4p::links::Groups& g) {
  uint64_t h = 14695981039346656037ULL;
  for (const auto& [k, grps] : g) {
    h = fnv1aStr(h, k);
    for (const auto& grp : grps) {
      const size_t n = grp.size();
      h = fnv1a(h, &n, sizeof(n));
      for (const auto& nm : grp) h = fnv1aStr(h, nm);
    }
  }
  return h;
}

uint64_t hashProduct(const rfd4p::links::Product& p) {
  uint64_t h = 14695981039346656037ULL;
  for (bool a : p.alive) { uint8_t b = a ? 1 : 0; h = fnv1a(h, &b, 1); }
  h = fnv1a(h, p.charge.data(), p.charge.size() * sizeof(int));
  h = fnv1a(h, p.bonds.data(), p.bonds.size() * sizeof(std::array<int, 3>));
  return h;
}

void testUnits() {
  using namespace rfd4p::links;
  require(defaultValence("H") == 1 && defaultValence("C") == 4 && defaultValence("N") == 3 &&
          defaultValence("O") == 2 && defaultValence("F") == 1 && defaultValence("B") == 3, "defaultValence hits");
  require(!defaultValence("Cl").has_value() && !defaultValence("Br").has_value() &&
          !defaultValence("S").has_value() && !defaultValence("").has_value(), "defaultValence misses");
  require(isHydrogen("H") && isHydrogen("H2") && isHydrogen("D") && isHydrogen("T"), "isHydrogen true");
  require(!isHydrogen("He") && !isHydrogen("HD") && !isHydrogen("C") && !isHydrogen(""), "isHydrogen false");

  // Leaving groups checks.
  const Comp large = makeLargeComp(40);
  const Groups lg = leavingGroups(&large);
  require(lg.count("A2") && !lg.at("A2").empty(), "LV1/LV2 leaving branch detected");
  bool foundLv = false;
  for (const auto& grp : lg.at("A2")) {
    if (grp.size() == 2 && grp[0] == "LV1" && grp[1] == "LV2") foundLv = true;
  }
  require(foundLv, "LV1/LV2 pair preserved");
  require(lg.count("A3") == 0 || lg.at("A3").empty(), "mixed MX1/MX2 branch excluded");

  // Custom block parsing check.
  const Block blk = makeCustomBlock(25);
  auto optC = rfd4p::links::Dictionary<Block>::fromBlock(blk, "XYZ");
  require(optC.has_value() && optC->names.size() == 25 && optC->bonds.size() == 24, "fromBlock sizes");
  require(optC->element[0] == "O" && optC->charge[0] == -1 && optC->leaving[24] && !optC->leaving[0], "fromBlock fields");

  // resolveLinkChemistry check on polypeptide.
  rfd4p::links::Dictionary<Block> dict;
  dict.polymerizationAtoms = [](const std::string&, int) { return std::make_pair(std::string("N"), std::string("C")); };
  auto [site, bonds] = makePolypeptide(40);
  const Product prod = resolveLinkChemistry(site, dict, bonds);
  require(prod.alive.size() == site.n && prod.charge.size() == site.n && !prod.bonds.empty(), "resolveLinkChemistry ok");
}

void runBench() {
  const auto large = makeLargeComp(120);
  const auto blk = makeCustomBlock(40);
  const auto poly = makePolypeptide(400);
  const auto& site = poly.first;
  const auto& bonds = poly.second;
  rfd4p::links::Dictionary<Block> dict;
  dict.polymerizationAtoms = [](const std::string&, int) { return std::make_pair(std::string("N"), std::string("C")); };

  auto bench = [](const char* name, int reps, uint64_t hash, auto&& fn) {
    fn();
    std::vector<double> t;
    for (int i = 0; i < reps; ++i) {
      auto t0 = Clock::now();
      fn();
      auto t1 = Clock::now();
      t.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(t.begin(), t.end());
    std::printf("BENCH %-30s median=%.4f ms hash=%016llx\n",
                name, t[reps / 2], (unsigned long long)hash);
  };

  {
    const auto g = rfd4p::links::leavingGroups(&large);
    bench("leavingGroups_120_x50", 11, hashGroups(g), [&] {
      volatile size_t sz = 0;
      for (int i = 0; i < 50; ++i) sz += rfd4p::links::leavingGroups(&large).size();
      (void)sz;
    });
  }
  {
    const std::string els[10] = {"H", "C", "N", "O", "F", "B", "Cl", "Br", "S", "P"};
    int acc = 0;
    for (int i = 0; i < 100000; ++i) acc += rfd4p::links::defaultValence(els[i % 10]).value_or(0);
    bench("defaultValence_1M", 11, fnv1a(14695981039346656037ULL, &acc, 4), [&] {
      volatile int s = 0;
      for (int i = 0; i < 1000000; ++i) s += rfd4p::links::defaultValence(els[i % 10]).value_or(0);
      (void)s;
    });
  }
  {
    const auto c = rfd4p::links::Dictionary<Block>::fromBlock(blk, "XYZ").value();
    uint64_t h = fnv1a(14695981039346656037ULL, c.charge.data(), c.charge.size() * 4);
    h = fnv1a(h, c.bonds.data(), c.bonds.size() * sizeof(std::array<int, 3>));
    bench("fromBlock_40_x200", 11, h, [&] {
      volatile size_t sz = 0;
      for (int i = 0; i < 200; ++i) sz += rfd4p::links::Dictionary<Block>::fromBlock(blk, "XYZ")->names.size();
      (void)sz;
    });
  }
  {
    const auto p = rfd4p::links::resolveLinkChemistry(site, dict, bonds);
    bench("resolveLinkChem_400res", 11, hashProduct(p), [&] {
      volatile size_t sz = rfd4p::links::resolveLinkChemistry(site, dict, bonds).bonds.size();
      (void)sz;
    });
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
    runBench();
    return 0;
  }
  testUnits();
  std::printf("links_perf_parity_test: ok\n");
  return 0;
}
