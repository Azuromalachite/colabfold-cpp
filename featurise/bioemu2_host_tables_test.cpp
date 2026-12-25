// Standalone C++17 CPU regression. No external data or weights required.
#include "bioemu2_physicality.h"
#include <iostream>
#include <stdexcept>

namespace be = lf::bioemu2;
namespace ph = be::physicality;

static void require(bool ok, const char* why) {
  if (!ok) throw std::runtime_error(why);
}

static be::Features features(const std::string& kind, const std::string& sequence) {
  be::Job job;
  be::Chain chain;
  chain.id = "A";
  chain.kind = kind;
  chain.sequence = sequence;
  job.chains.push_back(chain);
  return be::featurise(job, {}, "structure", nullptr, {});
}

static void checkGraph() {
  auto f = features("protein", "CACAC");
  // Give the second Cys a different atom order and close a cycle with a disulfide.
  auto atom = [&](int r, const std::string& name) {
    for (int i = 0; i < f.atoms; ++i)
      if (f.residueIdx[i] == r && f.names[i] == name) return i;
    throw std::runtime_error("missing test atom");
  };
  const int cb = atom(2, "CB"), sg = atom(2, "SG");
  std::swap(f.names[cb], f.names[sg]);
  std::swap(f.element[cb], f.element[sg]);
  f.bondIndex.emplace_back(atom(4, "SG"), atom(0, "SG"));
  be::Graph g(f);
  require(g.bondSet.count(ph::pair(atom(2, "CA"), atom(2, "CB"))), "cached the wrong atom index");
  require(g.bondSet.count(ph::pair(atom(4, "SG"), atom(0, "SG"))), "missing declared link");

  // Independent shortest paths on this small cyclic graph.
  const int n = f.atoms;
  std::vector<std::vector<int>> d(n, std::vector<int>(n, n));
  for (int i = 0; i < n; ++i) d[i][i] = 0;
  for (auto [a, b] : g.bonds) d[a][b] = d[b][a] = 1;
  for (int k = 0; k < n; ++k)
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j) d[i][j] = std::min(d[i][j], d[i][k] + d[k][j]);
  for (int limit : {-1, 0, 1, 2, 3, 4}) {
    std::vector<ph::Pair> expected;
    for (int i = 0; i < n; ++i)
      for (int j = i + 1; j < n; ++j) if (d[i][j] <= limit) expected.emplace_back(i, j);
    require(g.nonbondedExclusions(limit) == expected, "wrong exclusion pairs or order");
  }
}

static void checkCells() {
  auto f = features("protein", "CCC");
  ph::Protein p(ph::metadata(f, {}, [](const auto&, int r) { return r; }));
  std::vector<ph::Point> xyz;
  std::vector<int> sulfur;
  for (int i = 0; i < f.atoms; ++i) {
    xyz.push_back({10.0 * (i + 1), 0, 0});
    if (f.names[i] == "SG") sulfur.push_back(i);
  }
  xyz.at(sulfur.at(0)) = {0, 0, 0};
  xyz.at(sulfur.at(1)) = {-1.875, 0, 0};
  require(ph::geometry(p, xyz).at("same_chain_residue_clashes") == 0, "unique sulfur pair counted as clash");
  xyz.at(sulfur.at(2)) = {2.25, 0, 0};
  require(ph::geometry(p, xyz).at("same_chain_residue_clashes") == 1, "ambiguous sulfur pair was suppressed");
  std::fill(xyz.begin(), xyz.end(), ph::Point{1e100, -1e100, 1e100});
  require(ph::geometry(p, xyz).at("within_residue_clashes") == f.atoms * (f.atoms - 1) / 2,
          "rounded cell offsets counted a pair more than once");
}

static void checkPackedKeys() {
  std::string sequence;
  for (int i = 0; i < 545; ++i) sequence += "ACGU";
  {
    auto f = features("rna", sequence);
    const auto tables = be::steeringTables(f, {}, nullptr);
    const auto& keys = tables.ints.at("polymer_bonded_pair_key");
    auto pairs = be::Graph(f).nonbondedExclusions();
    require(!pairs.empty() && pairs.size() == keys.size(), "lost representable keys");
    for (size_t i = 0; i < pairs.size(); ++i)
      require(keys[i] == int64_t(pairs[i].first) * f.atomsPadded + pairs[i].second, "incorrect packed key");
  }
  // One more nucleotide gives 46,347 atoms padded to 46,368. The excluded
  // pair (46313,46314) now needs 2147487498, outside the signed 32-bit table.
  auto f = features("rna", sequence + "A");
  try {
    (void)be::steeringTables(f, {}, nullptr);
  } catch (const std::runtime_error& error) {
    if (std::string(error.what()).find("bonded pair key") != std::string::npos) return;
    throw;
  }
  throw std::runtime_error("accepted unrepresentable bonded pair keys");
}

int main() {
  try {
    checkGraph();
    checkCells();
    checkPackedKeys();
    std::cout << "Host graph, geometry and packed key checks passed\n";
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
