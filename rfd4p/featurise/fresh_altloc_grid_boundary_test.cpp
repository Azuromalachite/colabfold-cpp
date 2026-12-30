// Offline regression test for rfd4p::fresh::detail::selectAltlocsClashAwareMask spatial grid boundary:
// Pairs with IEEE-754 fl(b - a) <= 5.0 (e.g. a = -1e-16, b = 5.0) satisfy within5Exact(a, b)
// == true, yet floor(a / 5.0) = -1 and floor(b / 5.0) = +1 have cell delta 2 and were silently
// skipped by the +/-1 neighbor probe.
//
// CPU-only:
//   g++ -std=c++17 -O2 -g -fsanitize=address,undefined -fno-sanitize-recover=all -Wall -Wextra -Irfd4p/featurise -Ifeaturise rfd4p/featurise/fresh_altloc_grid_boundary_test.cpp -o /tmp/fresh_altloc_grid_boundary_test && /tmp/fresh_altloc_grid_boundary_test
#include "fresh.h"

#include <algorithm>
#include <cstdio>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using rfd4p::fresh::PyRandom;
using rfd4p::fresh::Row;
using rfd4p::fresh::detail::isDefaultAlt;
using rfd4p::fresh::detail::selectAltlocsClashAwareMask;
using rfd4p::fresh::detail::within5Exact;

int gFail = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++gFail;
  }
}

Row makeAltRow(const std::string& chain, int seq, const std::string& alt,
               double x, double y, double z) {
  Row r;
  r.group = "ATOM";
  r.element = "C";
  r.atom = "CA";
  r.alt = alt;
  r.comp = "ALA";
  r.chain = chain;
  r.entity = "1";
  r.seq = seq;
  r.labelled = true;
  r.xyz[0] = x;
  r.xyz[1] = y;
  r.xyz[2] = z;
  return r;
}

// Exact O(N^2) reference matching fresh.h's selectAltlocsClashAwareMask pick logic,
// differing only by exact all-pairs within5Exact DSU instead of the spatial grid.
std::vector<char> bruteMask(const std::vector<Row>& rows) {
  struct Group {
    std::vector<std::string_view> letterOrder;
    std::vector<std::vector<size_t>> letterRows;
  };
  std::vector<char> isAlt(rows.size(), 0);
  std::vector<Group> residues;
  std::map<std::pair<std::string_view, int>, size_t> index;
  for (size_t i = 0; i < rows.size(); ++i) {
    if (isDefaultAlt(rows[i].alt)) continue;
    isAlt[i] = 1;
    auto key = std::make_pair(std::string_view(rows[i].chain), rows[i].seq);
    auto [it, ins] = index.emplace(key, residues.size());
    if (ins) residues.emplace_back();
    Group& g = residues[it->second];
    size_t li = g.letterOrder.size();
    for (size_t q = 0; q < g.letterOrder.size(); ++q) {
      if (g.letterOrder[q] == rows[i].alt) { li = q; break; }
    }
    if (li == g.letterOrder.size()) {
      g.letterOrder.push_back(rows[i].alt);
      g.letterRows.emplace_back();
    }
    g.letterRows[li].push_back(i);
  }
  const size_t G = residues.size();
  std::vector<uint32_t> parent(G);
  for (size_t g = 0; g < G; ++g) parent[g] = (uint32_t)g;
  auto dsuFind = [&](uint32_t x) {
    while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; }
    return x;
  };
  for (size_t g1 = 0; g1 < G; ++g1) {
    for (size_t g2 = g1 + 1; g2 < G; ++g2) {
      bool near = false;
      for (const auto& lr1 : residues[g1].letterRows) {
        for (size_t i : lr1) {
          for (const auto& lr2 : residues[g2].letterRows) {
            for (size_t j : lr2) {
              if (within5Exact(rows[i].xyz, rows[j].xyz)) { near = true; break; }
            }
            if (near) break;
          }
          if (near) break;
        }
        if (near) break;
      }
      if (near) parent[dsuFind((uint32_t)g2)] = dsuFind((uint32_t)g1);
    }
  }
  PyRandom rng(0);
  std::vector<std::vector<uint32_t>> optIdx(G);
  for (size_t g = 0; g < G; ++g) {
    const size_t m = residues[g].letterOrder.size();
    optIdx[g].resize(m);
    for (size_t q = 0; q < m; ++q) optIdx[g][q] = (uint32_t)q;
    rng.shuffle(optIdx[g]);
  }
  std::vector<int> rootToUnion(G, -1);
  std::vector<std::vector<size_t>> unions;
  for (size_t g = 0; g < G; ++g) {
    const uint32_t r = dsuFind((uint32_t)g);
    int ui = rootToUnion[r];
    if (ui < 0) {
      ui = (int)unions.size();
      rootToUnion[r] = ui;
      unions.emplace_back();
    }
    unions[(size_t)ui].push_back(g);
  }
  rng.shuffle(unions);
  std::vector<int> chosenLetter(G, -1);
  for (auto& group : unions) {
    rng.shuffle(group);
    if (group.size() == 1) {
      chosenLetter[group[0]] = (int)optIdx[group[0]][0];
    } else {
      std::vector<std::string_view> raw;
      for (size_t g : group) for (std::string_view l : residues[g].letterOrder) raw.push_back(l);
      std::sort(raw.begin(), raw.end());
      std::vector<std::pair<std::string_view, int>> cand;
      for (size_t i = 0; i < raw.size();) {
        size_t j = i + 1;
        while (j < raw.size() && raw[j] == raw[i]) ++j;
        cand.push_back({raw[i], (int)(j - i)});
        i = j;
      }
      rng.shuffle(cand);
      size_t bestIdx = 0;
      int bestSupp = cand[0].second;
      for (size_t q = 1; q < cand.size(); ++q) {
        if (cand[q].second > bestSupp) { bestSupp = cand[q].second; bestIdx = q; }
      }
      const std::string_view best = cand[bestIdx].first;
      for (size_t g : group) {
        for (size_t li = 0; li < residues[g].letterOrder.size(); ++li) {
          if (residues[g].letterOrder[li] == best) { chosenLetter[g] = (int)li; break; }
        }
      }
    }
  }
  std::vector<char> keep(rows.size(), 0);
  for (size_t i = 0; i < rows.size(); ++i) keep[i] = !isAlt[i];
  for (size_t g = 0; g < G; ++g) {
    if (chosenLetter[g] >= 0) {
      for (size_t i : residues[g].letterRows[(size_t)chosenLetter[g]]) keep[i] = 1;
    }
  }
  return keep;
}

void verifyBoundaryCase(int axis, double aVal, double bVal, const char* label) {
  double p1[3] = {0.0, 0.0, 0.0};
  double p2[3] = {0.0, 0.0, 0.0};
  p1[axis] = aVal;
  p2[axis] = bVal;
  check(within5Exact(p1, p2), "sanity: test pair must satisfy within5Exact");

  std::vector<Row> rows;
  const char* alts[4] = {"A", "B", "C", "D"};
  for (int k = 0; k < 4; ++k) rows.push_back(makeAltRow("A", 1, alts[k], p1[0], p1[1], p1[2]));
  for (int k = 0; k < 4; ++k) rows.push_back(makeAltRow("A", 2, alts[k], p2[0], p2[1], p2[2]));
  for (int k = 0; k < 4; ++k) rows.push_back(makeAltRow("A", 3, alts[k], 100.0, 0.0, 0.0));

  std::vector<char> got;
  const bool hasAlt = selectAltlocsClashAwareMask(rows, got);
  const std::vector<char> exp = bruteMask(rows);
  check(hasAlt && got == exp, label);
}

}  // namespace

int main() {
  verifyBoundaryCase(0, -1e-16, 5.0, "X-axis (-1e-16 vs 5.0)");
  verifyBoundaryCase(1, -1e-16, 5.0, "Y-axis (-1e-16 vs 5.0)");
  verifyBoundaryCase(2, -1e-16, 5.0, "Z-axis (-1e-16 vs 5.0)");
  verifyBoundaryCase(0, -1e-20, 5.0, "X-axis (-1e-20 vs 5.0)");
  verifyBoundaryCase(0, -5.0, 1e-16, "X-axis (-5.0 vs +1e-16)");
  if (gFail) {
    std::fprintf(stderr, "FAILED (%d checks)\n", gFail);
    return 1;
  }
  std::printf("PASS fresh_altloc_grid_boundary_test\n");
  return 0;
}
