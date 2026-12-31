// Standalone collecting-assertion regression test for non-simple graph WL/self-loop handling
// and extractSubunitGroups() View column bounds in rfd4p/src/symmetry.h.
// Build:
//   g++ -std=c++20 -O1 -g -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all -Irfd4p/src rfd4p/src/symmetry_nonsimple_bounds_test.cpp -o /tmp/symmetry_nonsimple_bounds_test
#include "symmetry.h"

#include <cmath>
#include <cstdio>
#include <functional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int gFails = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++gFails;
  }
}

void checkThrowsInvalidArg(const char* label, const std::function<void()>& fn) {
  try {
    fn();
    std::fprintf(stderr, "FAIL: %s did not throw std::invalid_argument\n", label);
    ++gFails;
  } catch (const std::invalid_argument&) {
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s threw unexpected exception: %s\n", label, e.what());
    ++gFails;
  }
}

bool preservesMatrix(const std::vector<int>& perm, int n, const std::vector<double>& mat) {
  for (int u = 0; u < n; ++u) {
    for (int v = 0; v < n; ++v) {
      const double a = mat[(size_t)u * (size_t)n + (size_t)v];
      const double b = mat[(size_t)perm[(size_t)u] * (size_t)n + (size_t)perm[(size_t)v]];
      if (std::isnan(a) || std::isnan(b)) return false;
      if (a != b) return false;
    }
  }
  return true;
}

rfd4p::symmetry::View makeTwoCopyView() {
  rfd4p::symmetry::View v;
  v.n = 4;
  v.element = {"C", "N", "C", "N"};
  v.chainId = {"A", "A", "B", "B"};
  v.chainIid = {"A_1", "A_1", "B_1", "B_1"};
  v.insCode = {"", "", "", ""};
  v.resName = {"ALA", "ALA", "ALA", "ALA"};
  v.atomName = {"CA", "N", "CA", "N"};
  v.pnUnit = {"A_1", "A_1", "B_1", "B_1"};
  v.charge = {0, 0, 0, 0};
  v.resId = {1, 1, 1, 1};
  v.molIid = {0, 0, 1, 1};
  v.molEntity = {1, 1, 1, 1};
  v.isPolymer = {1, 1, 1, 1};
  return v;
}

}  // namespace

int main() {
  using namespace rfd4p::symmetry;

  // 1. Duplicate edges must not split WL degree classes of identical components.
  {
    const std::vector<std::string> col = {"C", "C", "C", "C"};
    const std::vector<Bond> edges = {{0, 1, 1}, {0, 1, 1}, {2, 3, 1}};
    const std::vector<double> labels = {1.0, 1.0, 1.0};
    const auto auts = automorphisms(col, edges, labels);
    check(auts.size() == 8, "duplicate edges K2+K2 must yield all 8 automorphisms");
  }

  // 2. Duplicate edge overwrite (last write wins) must match edgeId32 in WL refinement.
  {
    const std::vector<std::string> col = {"C", "C", "C", "C"};
    const std::vector<Bond> edges = {{0, 1, 1}, {0, 1, 2}, {2, 3, 2}};
    const std::vector<double> labels = {1.0, 2.0, 2.0};
    const auto auts = automorphisms(col, edges, labels);
    check(auts.size() == 8, "overwritten duplicate edge K2+K2 must yield all 8 automorphisms");
  }

  // 3. Self-loops + duplicate edges: WL and compatible() must preserve diagonal self-loop labels.
  {
    const int n = 4;
    const std::vector<std::string> col = {"C", "C", "C", "C"};
    const std::vector<Bond> edges = {
        {0, 0, 1}, {2, 2, 1}, {0, 2, 1},
        {1, 3, 1}, {1, 3, 1}, {1, 3, 1},
    };
    const std::vector<double> labels(edges.size(), 1.0);
    std::vector<double> mat((size_t)n * (size_t)n, 0.0);
    for (size_t k = 0; k < edges.size(); ++k) {
      mat[(size_t)edges[k].i * (size_t)n + (size_t)edges[k].j] = labels[k];
      mat[(size_t)edges[k].j * (size_t)n + (size_t)edges[k].i] = labels[k];
    }
    const auto auts = automorphisms(col, edges, labels);
    check(auts.size() == 4, "self-loop + duplicate-edge graph must yield exactly 4 automorphisms");
    std::set<std::vector<int>> uniq(auts.begin(), auts.end());
    check(uniq.size() == auts.size(), "automorphisms must be unique");
    for (const auto& p : auts) {
      check(preservesMatrix(p, n, mat), "every automorphism must preserve diagonal and off-diagonal edges");
    }
  }

  // 4. Self-loop-only graph (zero off-diagonal edges after dedup): vertex 0 != vertex 1.
  {
    const std::vector<std::string> col = {"C", "C"};
    const std::vector<Bond> edges = {{0, 0, 1}};
    const std::vector<double> labels = {1.0};
    const auto auts = automorphisms(col, edges, labels);
    check(auts.size() == 1 && auts[0] == std::vector<int>({0, 1}),
          "single self-loop on 2 vertices must only return identity");
  }

  // 5. NaN self-loop must not permit swapping a vertex with a NaN self-loop.
  {
    const std::vector<std::string> col = {"C", "C"};
    const std::vector<Bond> edges = {{0, 0, 1}, {1, 1, 1}};
    const std::vector<double> labels = {NAN, NAN};
    const auto auts = automorphisms(col, edges, labels);
    check(auts.size() == 1 && auts[0] == std::vector<int>({0, 1}),
          "NaN self-loops must only return identity");
  }

  // 6. extractSubunitGroups() must reject Views with truncated element/chainId/chainIid/resId/insCode.
  {
    const std::vector<int> classes = {1, 1, 1, 1};
    {
      View v = makeTwoCopyView();
      const auto cands = subunitCandidates(v, classes, 100);
      check(cands.size() == 2, "valid two-copy View must produce 2 subunit candidates");
    }
    {
      View v = makeTwoCopyView();
      v.element.pop_back();
      checkThrowsInvalidArg("truncated element", [&] { (void)subunitCandidates(v, classes, 100); });
    }
    {
      View v = makeTwoCopyView();
      v.chainIid.pop_back();
      checkThrowsInvalidArg("truncated chainIid", [&] { (void)subunitCandidates(v, classes, 100); });
    }
    {
      View v = makeTwoCopyView();
      v.chainId.pop_back();
      checkThrowsInvalidArg("truncated chainId", [&] { (void)subunitCandidates(v, classes, 100); });
    }
    {
      View v = makeTwoCopyView();
      v.resId.pop_back();
      checkThrowsInvalidArg("truncated resId", [&] { (void)subunitCandidates(v, classes, 100); });
    }
    {
      View v = makeTwoCopyView();
      v.insCode.pop_back();
      checkThrowsInvalidArg("truncated insCode", [&] { (void)subunitCandidates(v, classes, 100); });
    }
  }

  if (gFails != 0) {
    std::fprintf(stderr, "symmetry_nonsimple_bounds_test: %d failure(s)\n", gFails);
    return 1;
  }
  std::printf("symmetry_nonsimple_bounds_test: PASS\n");
  return 0;
}
