// Standalone ASan/UBSan regression test for coordsWithInsertion() and groupsBy() bounds
// and overflow guards in rfd4p/src/metrics.h.
// Build & run:
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -D_USE_MATH_DEFINES -fsanitize=address,undefined -fno-sanitize-recover=all -Irfd4p/src rfd4p/src/metrics_coords_insertion_bounds_test.cpp -o /tmp/metrics_coords_insertion_bounds_test && /tmp/metrics_coords_insertion_bounds_test
#include "../featurise/tables.inc"
#include "../../featurise/jsnum.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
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
void checkThrowsWithNeedle(Fn&& fn, const char* needle, const char* msg) {
#ifndef _WIN32
  std::fflush(nullptr);
  const pid_t pid = fork();
  if (pid == 0) {
    try {
      fn();
    } catch (const Ex& e) {
      const char* w = e.what();
      if (w && w[0] != '\0' && (!needle || std::strstr(w, needle) != nullptr)) _exit(0);
      _exit(4);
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
    std::fprintf(stderr, "FAIL: %s (status=%d exited=%d code=%d sig=%d)\n",
                 msg, status, (int)WIFEXITED(status),
                 WIFEXITED(status) ? WEXITSTATUS(status) : -1,
                 WIFSIGNALED(status) ? WTERMSIG(status) : 0);
    ++gFails;
  }
#else
  bool ok = false;
  try {
    fn();
  } catch (const Ex& e) {
    const char* w = e.what();
    ok = (w && w[0] != '\0' && (!needle || std::strstr(w, needle) != nullptr));
  }
  check(ok, msg);
#endif
}

rfd4p::metrics::Array makeIndexedArray() {
  rfd4p::metrics::Array a;
  a.n = 3;
  a.coord = {0.f, 0.f, 0.f, 1.5f, 0.f, 0.f, 0.f, 1.5f, 0.f};
  a.grafted = {0, 0, 0};
  a.crd = {1, 0, 0};
  a.internal = {0, 1, 1};
  a.crdValue = {{10.0, 20.0, 30.0}, {NAN, NAN, NAN}, {NAN, NAN, NAN}};
  a.intCrd = {{NAN, NAN, NAN}, {1.5, 0.0, 0.0}, {0.0, 1.5, 0.0}};
  a.uii = {0, 0, 0};
  a.condAt = {-1, -1, -1};
  a.crdsrc = {0, 0, 0};
  a.coordGroup = {0, 1, 1};
  return a;
}

rfd4p::metrics::Inputs makeUnindexedInputs() {
  rfd4p::metrics::Inputs in;
  in.nTokens = 1;
  in.inAtom.assign(rfd4p::metrics::IN_ATOM_WORDS, 0);
  in.inAtom[0] = 0;
  in.inAtom[1] = 16;  // unindexed (bit 1 == 0) + has coordinate (bit 16 == 1)
  return in;
}

rfd4p::metrics::Array makeUnindexedArray() {
  rfd4p::metrics::Array a;
  a.n = 2;
  a.coord = {0.f, 0.f, 0.f, 2.f, 3.f, 4.f};
  a.grafted = {1, 1};
  a.crd = {0, 0};
  a.internal = {0, 0};
  a.crdValue = {{NAN, NAN, NAN}, {1.0, 2.0, 3.0}};
  a.intCrd = {{NAN, NAN, NAN}, {NAN, NAN, NAN}};
  a.uii = {1, 1};
  a.condAt = {-1, 0};
  a.crdsrc = {0, 0};
  a.coordGroup = {-1, -1};
  return a;
}

}  // namespace

int main() {
  using namespace rfd4p::metrics;
  const rfd4p::Insertion emptyProp;
  const Inputs emptyIn;
  const Inputs unidxIn = makeUnindexedInputs();

  // 1. Negative a.n must throw std::out_of_range (instead of skipping loops or casting negative n to huge size_t).
  {
    Array neg = makeIndexedArray();
    neg.n = -1;
    std::vector<double> cwi;
    checkThrowsWithNeedle<std::out_of_range>(
        [&] { (void)coordsWithInsertion(neg, unidxIn, emptyProp, cwi); },
        "coordsWithInsertion: negative atom count",
        "coordsWithInsertion rejects negative a.n with unindexed input");
    checkThrowsWithNeedle<std::out_of_range>(
        [&] { (void)coordsWithInsertion(neg, emptyIn, emptyProp, cwi); },
        "coordsWithInsertion: negative atom count",
        "coordsWithInsertion rejects negative a.n with empty input");
    checkThrowsWithNeedle<std::out_of_range>(
        [&] { (void)groupsBy(neg, [](int) { return true; }); },
        "groupsBy: negative atom count",
        "groupsBy rejects negative a.n");
  }

  // 2. Indexed-path column length validation (grafted, crd, internal, coord, crdValue, intCrd, coordGroup).
  {
    const Array base = makeIndexedArray();
    std::vector<double> cwi;
    {
      Array bad = base; bad.grafted.pop_back();
      checkThrowsWithNeedle<std::out_of_range>(
          [&] { (void)coordsWithInsertion(bad, emptyIn, emptyProp, cwi); },
          "coordsWithInsertion: grafted shorter than a.n",
          "coordsWithInsertion rejects short a.grafted");
    }
    {
      Array bad = base; bad.crd.pop_back();
      checkThrowsWithNeedle<std::out_of_range>(
          [&] { (void)coordsWithInsertion(bad, emptyIn, emptyProp, cwi); },
          "coordsWithInsertion: crd or internal shorter than a.n",
          "coordsWithInsertion rejects short a.crd");
    }
    {
      Array bad = base; bad.internal.pop_back();
      checkThrowsWithNeedle<std::out_of_range>(
          [&] { (void)coordsWithInsertion(bad, emptyIn, emptyProp, cwi); },
          "coordsWithInsertion: crd or internal shorter than a.n",
          "coordsWithInsertion rejects short a.internal");
    }
    {
      Array bad = base; bad.coord.resize(8);  // 3 * 3 - 1
      checkThrowsWithNeedle<std::out_of_range>(
          [&] { (void)coordsWithInsertion(bad, emptyIn, emptyProp, cwi); },
          "coordsWithInsertion: coord shorter than 3 * a.n",
          "coordsWithInsertion rejects truncated a.coord");
    }
    {
      Array bad = base; bad.crdValue.pop_back();
      checkThrowsWithNeedle<std::out_of_range>(
          [&] { (void)coordsWithInsertion(bad, emptyIn, emptyProp, cwi); },
          "coordsWithInsertion: array column shorter than a.n",
          "coordsWithInsertion rejects short a.crdValue on indexed path");
    }
    {
      Array bad = base; bad.intCrd.pop_back();
      checkThrowsWithNeedle<std::out_of_range>(
          [&] { (void)coordsWithInsertion(bad, emptyIn, emptyProp, cwi); },
          "coordsWithInsertion: array column shorter than a.n",
          "coordsWithInsertion rejects short a.intCrd on indexed path");
    }
    {
      Array bad = base; bad.coordGroup.pop_back();
      checkThrowsWithNeedle<std::out_of_range>(
          [&] { (void)coordsWithInsertion(bad, emptyIn, emptyProp, cwi); },
          "coordsWithInsertion: array column shorter than a.n",
          "coordsWithInsertion rejects short a.coordGroup on indexed path");
    }
    {
      Array bad = base; bad.coordGroup.pop_back();
      checkThrowsWithNeedle<std::out_of_range>(
          [&] { (void)groupsBy(bad, [](int) { return true; }); },
          "groupsBy: coordGroup shorter than a.n",
          "groupsBy rejects short a.coordGroup");
    }
    {
      Array huge = base; huge.n = std::numeric_limits<int>::max();
      checkThrowsWithNeedle<std::out_of_range>(
          [&] { (void)coordsWithInsertion(huge, emptyIn, emptyProp, cwi); },
          "coordsWithInsertion:",
          "coordsWithInsertion rejects huge a.n > INT_MAX / 3 with short columns");
    }

    // Valid indexed array succeeds and preserves exact values.
    check(coordsWithInsertion(base, emptyIn, emptyProp, cwi), "valid indexed coordsWithInsertion succeeds");
    check(cwi.size() == 9 && cwi[0] == 10.0 && cwi[1] == 20.0 && cwi[2] == 30.0 &&
          std::fabs(cwi[3] - 1.5) < 1e-6 && std::fabs(cwi[7] - 1.5) < 1e-6,
          "valid indexed coordsWithInsertion output mismatch");
  }

  // 3. Unindexed-path column length validation (uii, condAt, crdValue, crdsrc, coordGroup, intCrd).
  {
    const Array base = makeUnindexedArray();
    rfd4p::Insertion prop;
    prop.source = {0};
    prop.target = {0};
    std::vector<double> cwi;

    {
      Array bad = base; bad.uii.pop_back();
      checkThrowsWithNeedle<std::out_of_range>(
          [&] { (void)coordsWithInsertion(bad, unidxIn, prop, cwi); },
          "coordsWithInsertion: uii shorter than a.n",
          "coordsWithInsertion rejects short a.uii");
    }
    {
      Array bad = base; bad.condAt.pop_back();
      checkThrowsWithNeedle<std::out_of_range>(
          [&] { (void)coordsWithInsertion(bad, unidxIn, prop, cwi); },
          "coordsWithInsertion: array column shorter than a.n",
          "coordsWithInsertion rejects short a.condAt");
    }
    {
      Array bad = base; bad.crdValue.pop_back();
      checkThrowsWithNeedle<std::out_of_range>(
          [&] { (void)coordsWithInsertion(bad, unidxIn, prop, cwi); },
          "coordsWithInsertion: array column shorter than a.n",
          "coordsWithInsertion rejects short a.crdValue on unindexed path");
    }
    {
      Array bad = base; bad.crdsrc.pop_back();
      checkThrowsWithNeedle<std::out_of_range>(
          [&] { (void)coordsWithInsertion(bad, unidxIn, prop, cwi); },
          "coordsWithInsertion: array column shorter than a.n",
          "coordsWithInsertion rejects short a.crdsrc");
    }
    {
      Array bad = base; bad.coordGroup.pop_back();
      checkThrowsWithNeedle<std::out_of_range>(
          [&] { (void)coordsWithInsertion(bad, unidxIn, prop, cwi); },
          "coordsWithInsertion: array column shorter than a.n",
          "coordsWithInsertion rejects short a.coordGroup on unindexed path");
    }
    {
      Array bad = base; bad.intCrd.pop_back();
      checkThrowsWithNeedle<std::out_of_range>(
          [&] { (void)coordsWithInsertion(bad, unidxIn, prop, cwi); },
          "coordsWithInsertion: array column shorter than a.n",
          "coordsWithInsertion rejects short a.intCrd on unindexed path");
    }

    // All-grafted array with empty crd/internal (matching metrics_bounds_safety_test.cpp) stays valid.
    {
      Array allGrafted = base;
      allGrafted.crd.clear();
      allGrafted.internal.clear();
      check(coordsWithInsertion(allGrafted, unidxIn, prop, cwi),
            "all-grafted unindexed coordsWithInsertion with empty crd/internal preserved");
      check(cwi.size() == 6 && cwi[3] == 1.0 && cwi[4] == 2.0 && cwi[5] == 3.0,
            "all-grafted unindexed coordsWithInsertion values preserved");
    }

    // Empty a.n == 0 returns false on empty input and true with empty cwi on unindexed input.
    {
      Array emptyArr;
      emptyArr.n = 0;
      check(!coordsWithInsertion(emptyArr, emptyIn, emptyProp, cwi), "a.n == 0 empty input returns false");
      check(coordsWithInsertion(emptyArr, unidxIn, emptyProp, cwi) && cwi.empty(),
            "a.n == 0 unindexed input returns true with empty cwi");
    }
  }

  if (gFails != 0) {
    std::fprintf(stderr, "metrics_coords_insertion_bounds_test: %d failure(s)\n", gFails);
    return 1;
  }
  std::printf("PASS metrics_coords_insertion_bounds_test\n");
  return 0;
}
