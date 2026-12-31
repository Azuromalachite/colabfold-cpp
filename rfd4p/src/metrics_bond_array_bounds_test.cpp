// Standalone collecting-assertion ASan/UBSan regression test for bondLengthMetrics(),
// clashMetrics(), and secondaryStructure() bounds in rfd4p/src/metrics.h.
// Build:
//   g++ -std=c++20 -O1 -g -Wall -Wextra -D_USE_MATH_DEFINES -fsanitize=address,undefined -fno-sanitize-recover=all -Irfd4p/src rfd4p/src/metrics_bond_array_bounds_test.cpp -o /tmp/metrics_bond_array_bounds_test
#include "../featurise/tables.inc"
#include "../../featurise/jsnum.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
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

template <class Fn>
void checkOkIsolated(Fn&& fn, const char* msg) {
#ifndef _WIN32
  std::fflush(nullptr);
  const pid_t pid = fork();
  if (pid == 0) {
    try {
      const bool ok = fn();
      _exit(ok ? 0 : 2);
    } catch (...) {
      _exit(3);
    }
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
  bool ok = false;
  try {
    ok = fn();
  } catch (...) {
    ok = false;
  }
  check(ok, msg);
#endif
}

rfd4p::metrics::Array makeValidTwoAtoms(float dist) {
  rfd4p::metrics::Array a;
  a.n = 2;
  a.coord = {0.f, 0.f, 0.f, dist, 0.f, 0.f};
  a.element = {"C", "C"};
  a.chainId = {"A", "A"};
  a.chainIid = {"A_1", "A_1"};
  a.insCode = {"", ""};
  a.resId = {1, 1};
  a.resName = {"ALA", "ALA"};
  a.atomName = {"CA", "CB"};
  a.compType = {"L-PEPTIDE LINKING", "L-PEPTIDE LINKING"};
  a.isPolymer = {1, 1};
  a.crd = {0, 0};
  return a;
}

}  // namespace

int main() {
  using namespace rfd4p::metrics;

  // 1. bondLengthMetrics bounds checks.
  {
    Array neg;
    neg.n = -1;
    checkThrowsIsolated<std::out_of_range>([&] { (void)bondLengthMetrics(neg); },
                                           "bondLengthMetrics rejects negative a.n");

    Array emptyWithBond;
    emptyWithBond.n = 0;
    emptyWithBond.bonds = {{0, 0}};
    checkThrowsIsolated<std::out_of_range>([&] { (void)bondLengthMetrics(emptyWithBond); },
                                           "bondLengthMetrics rejects bond when a.n == 0");

    Array base = makeValidTwoAtoms(1.5f);
    base.bonds = {{0, 1}};

    {
      Array bad = base; bad.element.pop_back();
      checkThrowsIsolated<std::out_of_range>([&] { (void)bondLengthMetrics(bad); },
                                             "bondLengthMetrics rejects short element");
    }
    {
      Array bad = base; bad.chainIid.pop_back();
      checkThrowsIsolated<std::out_of_range>([&] { (void)bondLengthMetrics(bad); },
                                             "bondLengthMetrics rejects short chainIid");
    }
    {
      Array bad = base; bad.resId.pop_back();
      checkThrowsIsolated<std::out_of_range>([&] { (void)bondLengthMetrics(bad); },
                                             "bondLengthMetrics rejects short resId");
    }
    {
      Array bad = base; bad.isPolymer.pop_back();
      checkThrowsIsolated<std::out_of_range>([&] { (void)bondLengthMetrics(bad); },
                                             "bondLengthMetrics rejects short isPolymer");
    }
    {
      Array bad = base; bad.coord.resize(5);
      checkThrowsIsolated<std::out_of_range>([&] { (void)bondLengthMetrics(bad); },
                                             "bondLengthMetrics rejects short coord");
    }
    {
      Array bad = base; bad.bonds = {{-1, 1}};
      checkThrowsIsolated<std::out_of_range>([&] { (void)bondLengthMetrics(bad); },
                                             "bondLengthMetrics rejects negative bond.first");
    }
    {
      Array bad = base; bad.bonds = {{0, -1}};
      checkThrowsIsolated<std::out_of_range>([&] { (void)bondLengthMetrics(bad); },
                                             "bondLengthMetrics rejects negative bond.second");
    }
    {
      Array bad = base; bad.bonds = {{2, 0}};
      checkThrowsIsolated<std::out_of_range>([&] { (void)bondLengthMetrics(bad); },
                                             "bondLengthMetrics rejects bond.first >= a.n");
    }
    {
      Array bad = base; bad.bonds = {{0, 2}};
      checkThrowsIsolated<std::out_of_range>([&] { (void)bondLengthMetrics(bad); },
                                             "bondLengthMetrics rejects bond.second >= a.n");
    }

    // Valid bondLengthMetrics controls.
    Array noBonds = makeValidTwoAtoms(1.5f);
    check(bondLengthMetrics(noBonds).empty(), "bondLengthMetrics returns {} when no bonds");
    const Values good = bondLengthMetrics(base);
    check(good.size() == 5 && good[0].second == 0.0, "bondLengthMetrics 1.5A C-C reasonable");
    Array stretched = makeValidTwoAtoms(3.0f);
    stretched.bonds = {{0, 1}};
    const Values badLen = bondLengthMetrics(stretched);
    check(badLen.size() == 5 && badLen[0].second == 1.0, "bondLengthMetrics 3.0A C-C unreasonable");
  }

  // 2. clashMetrics negative a.n and short column guards.
  {
    checkOkIsolated([] {
      Array neg;
      neg.n = -5;
      const Values v = clashMetrics(neg);
      return v.size() == 6 && std::isnan(v[0].second);
    }, "clashMetrics(a.n < 0) returns NaN fractions without crash");

    Array base = makeValidTwoAtoms(0.5f);
    {
      Array bad = base; bad.coord.resize(5);
      checkThrowsIsolated<std::out_of_range>([&] { (void)clashMetrics(bad); },
                                             "clashMetrics rejects short coord");
    }
    {
      Array bad = base; bad.chainIid.pop_back();
      checkThrowsIsolated<std::out_of_range>([&] { (void)clashMetrics(bad); },
                                             "clashMetrics rejects short chainIid");
    }
    {
      Array bad = base; bad.crd.pop_back();
      checkThrowsIsolated<std::out_of_range>([&] { (void)clashMetrics(bad); },
                                             "clashMetrics rejects short crd");
    }
    {
      Array bad = base; bad.isPolymer.pop_back();
      checkThrowsIsolated<std::out_of_range>([&] { (void)clashMetrics(bad); },
                                             "clashMetrics rejects short isPolymer");
    }
    {
      Array bad = base; bad.resId.pop_back();
      checkThrowsIsolated<std::out_of_range>([&] { (void)clashMetrics(bad); },
                                             "clashMetrics rejects short resId");
    }

    const Values cl = clashMetrics(base);
    check(cl.size() == 6 && cl[0].second == 1.0, "clashMetrics valid clash detected");
  }

  // 3. secondaryStructure negative a.n guard.
  {
    checkOkIsolated([] {
      Array neg;
      neg.n = -3;
      const Secondary s = secondaryStructure(neg);
      return s.sse.empty() && s.valid.empty();
    }, "secondaryStructure(a.n < 0) returns empty without crash");

    Array empty;
    empty.n = 0;
    const Secondary s0 = secondaryStructure(empty);
    check(s0.sse.empty() && s0.valid.empty(), "secondaryStructure(a.n == 0) returns empty");

    Array one = makeValidTwoAtoms(1.5f);
    const Secondary s1 = secondaryStructure(one);
    check(s1.sse.size() == 2 && s1.valid.size() == 2 && s1.valid[0] && s1.sse[0] == SSE_LOOP,
          "secondaryStructure valid small residue preserved");
  }

  if (gFails != 0) {
    std::fprintf(stderr, "metrics_bond_array_bounds_test: FAILED (%d failures)\n", gFails);
    return 1;
  }
  std::printf("PASS metrics_bond_array_bounds_test\n");
  return 0;
}
