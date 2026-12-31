// Standalone ASan/UBSan regression test for fitOnto(), stageGroup(), sliceView(),
// motifRmsd(), and hotspotObedience() bounds in rfd4p/src/metrics.h.
// Build:
//   g++ -std=c++20 -O1 -g -Wall -Wextra -D_USE_MATH_DEFINES -fsanitize=address,undefined -fno-omit-frame-pointer -Irfd4p/src rfd4p/src/metrics_view_fit_bounds_test.cpp -o /tmp/metrics_view_fit_bounds_test
#include "../featurise/tables.inc"
#include "../../featurise/jsnum.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>
#ifndef _WIN32
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace rfd4p {
using lf::jsNumber;
inline std::string inferElement(const std::string& atomName) {
  return atomName.empty() ? "C" : atomName.substr(0, 1);
}
inline bool tokenIsUnindexed(const int* condIndex, int tk) {
  if (!condIndex) return false;
  for (int s = 0; s < 37; ++s) if (condIndex[(size_t)tk * 37 + s]) return false;
  return true;
}
inline std::string unpackString(const int* w, int words) {
  std::string out;
  for (int k = 0; k < words * 4; ++k) {
    const char c = (char)(((uint32_t)w[k / 4] >> (8 * (k % 4))) & 0xffu);
    if (!c) break;
    out += c;
  }
  return out;
}
struct Insertion {
  std::vector<int> target;
  std::vector<int> source;
};
struct AtomRecord {
  bool het = false, unindexedInsertion = false;
  std::string atomName, resName, chain, insCode, element, srcComp;
  int resId = 0, entity = 0, charge = 0;
  float b = 0, occ = 1, x = 0, y = 0, z = 0;
  int token = 0, inAt = -1, condAt = -1, resTok = 0;
  bool atomized = false, crd = false, internal = false, grafted = false;
  int group = -1, crdAt = -1, intAt = -1;
  std::string ownSrc = ".";
};
}  // namespace rfd4p

#define RFD4P_GENERATE_STUB_INCLUDED
#include "metrics.h"

namespace {

int gFails = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++gFails;
  }
}

template <class Ex, class Fn>
void checkThrowsIsolated(Fn&& fn, const char* msg) {
#ifndef _WIN32
  std::fflush(nullptr);
  const pid_t pid = fork();
  if (pid == 0) {
    try {
      fn();
    } catch (const Ex&) {
      _exit(0);
    } catch (...) {
      _exit(3);
    }
    _exit(2);
  }
  int status = 0;
  if (pid < 0 || waitpid(pid, &status, 0) != pid) {
    check(false, msg);
    return;
  }
  if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
    std::fprintf(stderr, "FAIL: %s (child status=%d exited=%d code=%d sig=%d)\n",
                 msg, status, (int)WIFEXITED(status),
                 WIFEXITED(status) ? WEXITSTATUS(status) : -1,
                 WIFSIGNALED(status) ? WTERMSIG(status) : 0);
    ++gFails;
  }
#else
  bool caught = false;
  try {
    fn();
  } catch (const Ex&) {
    caught = true;
  }
  check(caught, msg);
#endif
}

rfd4p::metrics::Array makeValidArray() {
  rfd4p::metrics::Array a;
  a.n = 3;
  a.coord = {0.f, 0.f, 0.f, 1.5f, 0.f, 0.f, 0.f, 1.5f, 0.f};
  a.intCrd = {{0.0, 0.0, 0.0}, {1.5, 0.0, 0.0}, {0.0, 1.5, 0.0}};
  a.element = {"N", "C", "C"};
  a.charge = {0, 0, 0};
  a.isPolymer = {1, 1, 1};
  a.chainId = {"A", "A", "B"};
  a.chainIid = {"A_1", "A_1", "B_1"};
  a.resId = {1, 1, 1};
  a.insCode = {"", "", ""};
  a.resName = {"ALA", "ALA", "GLY"};
  a.atomName = {"N", "CA", "CA"};
  a.pnUnit = {"A_1", "A_1", "B_1"};
  a.molIid = {0, 0, 1};
  a.molEntity = {1, 1, 2};
  a.coordGroup = {1, 1, 1};
  a.hot = {1, 0, 0};
  a.crd = {1, 1, 0};
  a.bonds = {{0, 1}};
  a.bondType = {1};
  return a;
}

}  // namespace

int main() {
  using namespace rfd4p::metrics;

  // 1. fitOnto bounds and size mismatch checks.
  {
    const std::vector<double> fixed = {0, 0, 0, 1, 0, 0, 0, 1, 0};
    const std::vector<double> mobile = {0, 0, 0, 1, 0, 0, 0, 1, 0};
    checkThrowsIsolated<std::out_of_range>(
        [&] { (void)fitOnto(fixed, mobile, {0, 1}, {0}); },
        "fitOnto rejects mismatched index vector lengths");
    checkThrowsIsolated<std::out_of_range>(
        [&] { (void)fitOnto(fixed, mobile, {-1}, {0}); },
        "fitOnto rejects negative fixedIdx");
    checkThrowsIsolated<std::out_of_range>(
        [&] { (void)fitOnto(fixed, mobile, {0}, {-1}); },
        "fitOnto rejects negative mobileIdx");
    checkThrowsIsolated<std::out_of_range>(
        [&] { (void)fitOnto(fixed, mobile, {3}, {0}); },
        "fitOnto rejects out-of-range fixedIdx");
    checkThrowsIsolated<std::out_of_range>(
        [&] { (void)fitOnto(fixed, mobile, {0}, {3}); },
        "fitOnto rejects out-of-range mobileIdx");
    const std::vector<double> shortFixed = {0, 0, 0, 1, 0};
    checkThrowsIsolated<std::out_of_range>(
        [&] { (void)fitOnto(shortFixed, mobile, {1}, {1}); },
        "fitOnto rejects truncated fixed triple");
    const FitMap fm = fitOnto(fixed, mobile, {0, 1, 2}, {0, 1, 2});
    const auto p = fm(1.0, 0.0, 0.0);
    check(std::fabs(p[0] - 1.0) < 1e-9 && std::fabs(p[1]) < 1e-9 && std::fabs(p[2]) < 1e-9,
          "fitOnto valid identity fit preserved");
  }

  // 2. stageGroup bounds checks.
  {
    const Array base = makeValidArray();
    std::vector<double> cwi(9, 0.0);
    {
      Array neg = base; neg.n = -1;
      checkThrowsIsolated<std::out_of_range>(
          [&] { stageGroup(neg, cwi, {0}); },
          "stageGroup rejects negative a.n");
    }
    checkThrowsIsolated<std::out_of_range>(
        [&] { stageGroup(base, cwi, {-1}); },
        "stageGroup rejects negative atom index");
    checkThrowsIsolated<std::out_of_range>(
        [&] { stageGroup(base, cwi, {3}); },
        "stageGroup rejects atom index >= a.n");
    {
      Array bad = base; bad.coord.resize(5);
      checkThrowsIsolated<std::out_of_range>(
          [&] { stageGroup(bad, cwi, {1}); },
          "stageGroup rejects short a.coord");
    }
    {
      Array bad = base; bad.intCrd.resize(1);
      checkThrowsIsolated<std::out_of_range>(
          [&] { stageGroup(bad, cwi, {1}); },
          "stageGroup rejects short a.intCrd");
    }
    {
      std::vector<double> shortCwi(5, 0.0);
      checkThrowsIsolated<std::out_of_range>(
          [&] { stageGroup(base, shortCwi, {1}); },
          "stageGroup rejects short cwi");
    }
    stageGroup(base, cwi, {0, 1, 2});
    check(std::fabs(cwi[3] - 1.5) < 1e-6 && std::fabs(cwi[7] - 1.5) < 1e-6,
          "stageGroup valid staging preserved");
  }

  // 3. sliceView bounds checks.
  {
    const Array base = makeValidArray();
    {
      Array neg = base; neg.n = -2;
      checkThrowsIsolated<std::out_of_range>(
          [&] { (void)sliceView(neg, {0}); },
          "sliceView rejects negative a.n");
    }
    checkThrowsIsolated<std::out_of_range>(
        [&] { (void)sliceView(base, {-1}); },
        "sliceView rejects negative atom index");
    checkThrowsIsolated<std::out_of_range>(
        [&] { (void)sliceView(base, {3}); },
        "sliceView rejects atom index >= a.n");
    {
      Array bad = base; bad.bondType.clear();
      checkThrowsIsolated<std::out_of_range>(
          [&] { (void)sliceView(bad, {0, 1}); },
          "sliceView rejects short bondType");
    }
    {
      Array bad = base; bad.element.pop_back();
      checkThrowsIsolated<std::out_of_range>(
          [&] { (void)sliceView(bad, {0, 1}); },
          "sliceView rejects short element");
    }
    {
      Array bad = base; bad.molEntity.pop_back();
      checkThrowsIsolated<std::out_of_range>(
          [&] { (void)sliceView(bad, {0, 1}); },
          "sliceView rejects short molEntity");
    }
    const auto v = sliceView(base, {0, 1});
    check(v.n == 2 && v.bonds.size() == 1 && v.bonds[0].type == 1,
          "sliceView valid slice preserved");
  }

  // 4. motifRmsd bounds checks.
  {
    const Array base = makeValidArray();
    const std::vector<double> cwi = {0, 0, 0, 1.5, 0, 0, 0, 1.5, 0};
    auto allSel = [](int) { return true; };
    {
      Array neg = base; neg.n = -1;
      checkThrowsIsolated<std::out_of_range>(
          [&] { (void)motifRmsd(neg, cwi, allSel); },
          "motifRmsd rejects negative a.n");
    }
    {
      Array bad = base; bad.coordGroup.pop_back();
      checkThrowsIsolated<std::out_of_range>(
          [&] { (void)motifRmsd(bad, cwi, allSel); },
          "motifRmsd rejects short coordGroup");
    }
    {
      Array bad = base; bad.bondType.clear();
      checkThrowsIsolated<std::out_of_range>(
          [&] { (void)motifRmsd(bad, cwi, allSel); },
          "motifRmsd rejects short bondType");
    }
    {
      Array bad = base; bad.coord.resize(5);
      checkThrowsIsolated<std::out_of_range>(
          [&] { (void)motifRmsd(bad, cwi, allSel); },
          "motifRmsd rejects short coord");
    }
    {
      const std::vector<double> shortCwi(5, 0.0);
      checkThrowsIsolated<std::out_of_range>(
          [&] { (void)motifRmsd(base, shortCwi, allSel); },
          "motifRmsd rejects short cwi");
    }
    {
      Array bad = base; bad.pnUnit.pop_back();
      checkThrowsIsolated<std::out_of_range>(
          [&] { (void)motifRmsd(bad, cwi, allSel); },
          "motifRmsd rejects short pnUnit");
    }
    const Values res = motifRmsd(base, cwi, allSel);
    check(res.size() == 1 && res[0].second < 1e-6,
          "motifRmsd valid RMSD preserved");
  }

  // 5. hotspotObedience bounds checks.
  {
    const Array base = makeValidArray();
    {
      Array neg = base; neg.n = -1;
      checkThrowsIsolated<std::out_of_range>(
          [&] { (void)hotspotObedience(neg); },
          "hotspotObedience rejects negative a.n");
    }
    {
      Array bad = base; bad.hot.pop_back();
      checkThrowsIsolated<std::out_of_range>(
          [&] { (void)hotspotObedience(bad); },
          "hotspotObedience rejects short hot");
    }
    {
      Array bad = base; bad.chainIid.pop_back();
      checkThrowsIsolated<std::out_of_range>(
          [&] { (void)hotspotObedience(bad); },
          "hotspotObedience rejects short chainIid");
    }
    {
      Array bad = base; bad.crd.pop_back();
      checkThrowsIsolated<std::out_of_range>(
          [&] { (void)hotspotObedience(bad); },
          "hotspotObedience rejects short crd");
    }
    {
      Array bad = base; bad.coord.resize(5);
      checkThrowsIsolated<std::out_of_range>(
          [&] { (void)hotspotObedience(bad); },
          "hotspotObedience rejects short coord");
    }
    const Values ho = hotspotObedience(base, 4.5);
    check(ho.size() == 1 && ho[0].second == 1.0,
          "hotspotObedience valid score preserved");
  }

  if (gFails != 0) {
    std::fprintf(stderr, "metrics_view_fit_bounds_test: FAILED (%d failures)\n", gFails);
    return 1;
  }
  std::printf("PASS metrics_view_fit_bounds_test\n");
  return 0;
}
