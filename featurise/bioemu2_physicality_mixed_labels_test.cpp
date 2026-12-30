// g++ -std=c++17 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -Ifeaturise featurise/bioemu2_physicality_mixed_labels_test.cpp -o /tmp/bioemu2_physicality_mixed_labels_test && /tmp/bioemu2_physicality_mixed_labels_test
#include "bioemu2_physicality.h"
#include <cassert>
#include <cstdio>
#include <string>
#include <vector>

static lf::Json makeTopologyJson(const std::vector<std::string>& names,
                                 const std::vector<std::string>& labels,
                                 const std::vector<int>& resIdx,
                                 const std::vector<int>& asym,
                                 const std::vector<int>& elem,
                                 const std::vector<std::pair<int, int>>& bonds,
                                 const std::vector<std::pair<int, int>>& declared) {
  using namespace lf::input;
  lf::Json out = object();
  lf::Json jNames = array(), jLabels = array(), jRes = array(), jAsym = array(), jElem = array();
  for (size_t i = 0; i < names.size(); ++i) {
    jNames.a.push_back(value(names[i]));
    jLabels.a.push_back(value(labels[i]));
    jRes.a.push_back(number(resIdx[i]));
    jAsym.a.push_back(number(asym[i]));
    jElem.a.push_back(number(elem[i]));
  }
  auto toPairs = [](const std::vector<std::pair<int, int>>& ps) {
    lf::Json arr = array();
    for (auto [a, b] : ps) {
      lf::Json p = array();
      p.a = {number(a), number(b)};
      arr.a.push_back(std::move(p));
    }
    return arr;
  };
  field(out, "names") = std::move(jNames);
  field(out, "labels") = std::move(jLabels);
  field(out, "residueIdx") = std::move(jRes);
  field(out, "atomAsym") = std::move(jAsym);
  field(out, "element") = std::move(jElem);
  field(out, "bonds") = toPairs(bonds);
  field(out, "declared") = toPairs(declared);
  return out;
}

int main() {
  using namespace lf::bioemu2::physicality;

  // 1. Clean uniform 2-residue ALA-ALA control: 0 topology mismatches, 0 clashes.
  {
    std::vector<std::string> names = {"N", "CA", "C", "O", "CB", "N", "CA", "C", "O", "CB"};
    std::vector<std::string> labels(10, "ALA");
    std::vector<int> resIdx = {0, 0, 0, 0, 0, 1, 1, 1, 1, 1};
    std::vector<int> asym(10, 0);
    std::vector<int> elem = {7, 6, 6, 8, 6, 7, 6, 6, 8, 6};
    std::vector<std::pair<int, int>> bonds = {
        {0, 1}, {1, 2}, {2, 3}, {1, 4}, {2, 5}, {5, 6}, {6, 7}, {7, 8}, {6, 9}};
    auto data = makeTopologyJson(names, labels, resIdx, asym, elem, bonds, {});
    Protein p(data);
    auto top = topology(p);
    assert(top.at("bonds_mismatch") == 0);
    assert(top.at("atoms_mismatch") == 0);

    std::vector<Point> coords = {
        {0.0, 0.0, 0.0}, {1.45, 0.0, 0.0}, {2.95, 0.0, 0.0}, {2.95, 1.23, 0.0}, {1.45, -1.52, 0.0},
        {4.28, 0.0, 0.0}, {5.73, 0.0, 0.0}, {7.23, 0.0, 0.0}, {7.23, 1.23, 0.0}, {5.73, -1.52, 0.0},
    };
    auto geom = geometry(p, coords);
    assert(geom.at("same_chain_residue_clashes") == 0);
  }

  // 2. Mixed-label residue span: residue 0 has standard ALA atoms plus an extra non-standard UNK atom "X1".
  //    - In topology(): bond (CA[ALA], X1[UNK]) must NOT be counted as an extra standard-standard bond,
  //      and a declared bond touching X1[UNK] must NOT be added to expected.
  //    - In geometry(): X1[UNK] has per-atom non-standard label, so it must be clash-eligible
  //      against residue 1's CB at 1.4 A -> same_chain_residue_clashes == 1.
  {
    std::vector<std::string> names = {"N", "CA", "C", "O", "CB", "X1", "N", "CA", "C", "O", "CB"};
    std::vector<std::string> labels = {"ALA", "ALA", "ALA", "ALA", "ALA", "UNK", "ALA", "ALA", "ALA", "ALA", "ALA"};
    std::vector<int> resIdx = {0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1};
    std::vector<int> asym(11, 0);
    std::vector<int> elem = {7, 6, 6, 8, 6, 6, 7, 6, 6, 8, 6};
    std::vector<std::pair<int, int>> bonds = {
        {0, 1}, {1, 2}, {2, 3}, {1, 4}, {1, 5}, {2, 6}, {6, 7}, {7, 8}, {8, 9}, {7, 10}};
    std::vector<std::pair<int, int>> declared = {{4, 5}};
    auto data = makeTopologyJson(names, labels, resIdx, asym, elem, bonds, declared);
    Protein p(data);
    auto top = topology(p);
    assert(top.at("bonds_mismatch") == 0);

    std::vector<Point> coords = {
        {0.0, 0.0, 0.0}, {1.45, 0.0, 0.0}, {2.95, 0.0, 0.0}, {2.95, 1.23, 0.0}, {1.45, -1.52, 0.0},
        {5.73, -2.90, 0.0},  // X1 (UNK): 1.38 A from residue 1's CB (5.73, -1.52, 0.0)
        {4.28, 0.0, 0.0}, {5.73, 0.0, 0.0}, {7.23, 0.0, 0.0}, {7.23, 1.23, 0.0}, {5.73, -1.52, 0.0},
    };
    auto geom = geometry(p, coords);
    assert(geom.at("same_chain_residue_clashes") == 1);
  }

  // 3. Mixed-label residue span with a LIG atom inside an ALA span: the LIG atom must not be
  //    classified as protein[a] in geometry().
  {
    std::vector<std::string> names = {"N", "CA", "C", "O", "CB", "L1", "N", "CA", "C", "O", "CB"};
    std::vector<std::string> labels = {"ALA", "ALA", "ALA", "ALA", "ALA", "LIG", "ALA", "ALA", "ALA", "ALA", "ALA"};
    std::vector<int> resIdx = {0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1};
    std::vector<int> asym(11, 0);
    std::vector<int> elem = {7, 6, 6, 8, 6, 6, 7, 6, 6, 8, 6};
    std::vector<std::pair<int, int>> bonds = {
        {0, 1}, {1, 2}, {2, 3}, {1, 4}, {2, 6}, {6, 7}, {7, 8}, {8, 9}, {7, 10}};
    auto data = makeTopologyJson(names, labels, resIdx, asym, elem, bonds, {});
    Protein p(data);
    std::vector<Point> coords = {
        {0.0, 0.0, 0.0}, {1.45, 0.0, 0.0}, {2.95, 0.0, 0.0}, {2.95, 1.23, 0.0}, {1.45, -1.52, 0.0},
        {5.73, -2.90, 0.0},
        {4.28, 0.0, 0.0}, {5.73, 0.0, 0.0}, {7.23, 0.0, 0.0}, {7.23, 1.23, 0.0}, {5.73, -1.52, 0.0},
    };
    auto geom = geometry(p, coords);
    assert(geom.at("same_chain_residue_clashes") == 0);
  }

  std::printf("bioemu2_physicality_mixed_labels_test: ok\n");
  return 0;
}
