// Standalone ASan/UBSan regression test for comparator signed-overflow safety,
// inchiSortKey() overflow/index checks, and canonicalNumbering() graph/MAX_ATOMS/t-group
// validation in featurise/inchi_canon.h.
// Build:
//   g++ -std=c++20 -O1 -g -Wall -Wextra -fsanitize=address,undefined -fno-omit-frame-pointer -Ifeaturise featurise/inchi_canon_overflow_bounds_test.cpp -o /tmp/inchi_canon_overflow_bounds_test
#include "inchi_canon.h"

#include <climits>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>
#ifndef _WIN32
#include <sys/wait.h>
#include <unistd.h>
#endif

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

}  // namespace

int main() {
  using namespace lf::chem::inchi;
  using namespace lf::chem::inchi::detail;

  // 1. Overflow-safe comparators: compareHillFormulasNoH, compareInchiStereo, compINChI2.
  {
    checkOkIsolated([] {
      const std::vector<HillTerm> t1 = {{"A", -1}};
      const std::vector<HillTerm> t2 = {{"A", INT_MAX}};
      const HillCompare hc = compareHillFormulasNoH(t1, t2);
      // e2.second (INT_MAX) > e1.second (-1) -> positive.
      return hc.ret > 0;
    }, "compareHillFormulasNoH handles INT_MAX vs -1 without signed overflow");

    checkOkIsolated([] {
      SortStereo s1, s2;
      s1.nBondAtom1 = {-1}; s1.nBondAtom2 = {1}; s1.b_parity = {1};
      s2.nBondAtom1 = {INT_MAX}; s2.nBondAtom2 = {1}; s2.b_parity = {1};
      return compareInchiStereo(s1, s2) > 0 && compareInchiStereo(s2, s1) < 0;
    }, "compareInchiStereo handles extreme bond atom numbers without signed overflow");

    checkOkIsolated([] {
      OrderComponent c1, c2;
      c1.atoms = {"C"}; c1.fixedH = {4}; c1.charge = INT_MAX;
      c2.atoms = {"C"}; c2.fixedH = {4}; c2.charge = -1;
      // In compINChI2, charge compares (i1.charge, i2.charge), so c2 (-1) < c1 (INT_MAX).
      const auto ord = orderComponents({c1, c2});
      return ord.size() == 2 && ord[0] == 1 && ord[1] == 0;
    }, "compINChI2 charge comparison handles INT_MAX vs -1 without signed overflow");

    checkOkIsolated([] {
      SortKey k1, k2;
      k1.n = 1; k1.z = {6}; k1.ct = {1}; k1.hill = {{"A", 1}}; k1.numHPerAtom = {-1};
      k2.n = 1; k2.z = {6}; k2.ct = {1}; k2.hill = {{"A", 1}}; k2.numHPerAtom = {INT_MAX};
      // numHPerAtom compares (h2, h1) -> INT_MAX > -1 -> positive.
      return compINChI2(k1, k2) > 0 && compINChI2(k2, k1) < 0;
    }, "compINChI2 numHPerAtom comparison handles INT_MAX vs -1 without signed overflow");
  }

  // 2. inchiSortKey overflow and negative/INT_MAX index guards.
  {
    {
      OrderComponent bad;
      bad.atoms = {"C", "C"};
      bad.fixedH = {INT_MAX, 1};
      checkThrowsIsolated<std::runtime_error>(
          [&] { (void)inchiSortKey(bad); },
          "inchiSortKey rejects fixedH sum overflowing int");
    }
    {
      OrderComponent bad;
      bad.atoms = {"H"};
      bad.fixedH = {INT_MAX};
      checkThrowsIsolated<std::runtime_error>(
          [&] { (void)inchiSortKey(bad); },
          "inchiSortKey/hillTerms rejects totalH overflowing int");
    }
    {
      OrderComponent bad;
      bad.atoms = {"C"};
      bad.fixedH = {0};
      bad.groups.push_back({{INT_MAX}, 1, 0});
      checkThrowsIsolated<std::runtime_error>(
          [&] { (void)inchiSortKey(bad); },
          "inchiSortKey rejects INT_MAX tautomer endpoint before +1");
    }
    {
      OrderComponent bad;
      bad.atoms = {"C"};
      bad.fixedH = {0};
      bad.groups.push_back({{-1}, 1, 0});
      checkThrowsIsolated<std::runtime_error>(
          [&] { (void)inchiSortKey(bad); },
          "inchiSortKey rejects negative tautomer endpoint");
    }
    {
      OrderComponent bad;
      bad.atoms = {"C"};
      bad.fixedH = {0};
      bad.stereoCentres.push_back({INT_MAX, "+"});
      checkThrowsIsolated<std::runtime_error>(
          [&] { (void)inchiSortKey(bad); },
          "inchiSortKey rejects INT_MAX stereoCentre atom before +1");
    }
    {
      OrderComponent bad;
      bad.atoms = {"C"};
      bad.fixedH = {0};
      bad.stereoCentres.push_back({-1, "+"});
      checkThrowsIsolated<std::runtime_error>(
          [&] { (void)inchiSortKey(bad); },
          "inchiSortKey rejects negative stereoCentre atom");
    }
    {
      OrderComponent bad;
      bad.atoms = {"C", "C"};
      bad.fixedH = {0, 0};
      bad.stereoBonds.push_back({0, INT_MAX, "+"});
      checkThrowsIsolated<std::runtime_error>(
          [&] { (void)inchiSortKey(bad); },
          "inchiSortKey rejects INT_MAX stereoBond atom before +1");
    }
    {
      OrderComponent bad;
      bad.atoms = {"C", "C"};
      bad.fixedH = {0, 0};
      bad.stereoBonds.push_back({-1, 0, "+"});
      checkThrowsIsolated<std::runtime_error>(
          [&] { (void)inchiSortKey(bad); },
          "inchiSortKey rejects negative stereoBond atom");
    }
  }

  // 3. canonicalNumbering: MAX_ATOMS, tgroup endpoint bounds, duplicate & asymmetric neighbors.
  {
    {
      Comp big;
      big.atoms.resize((size_t)MAX_ATOMS + 1);
      checkThrowsIsolated<std::runtime_error>(
          [&] { (void)canonicalNumbering(big); },
          "canonicalNumbering rejects atoms.size() > MAX_ATOMS");
    }
    {
      Comp bigTg;
      bigTg.atoms.resize((size_t)MAX_ATOMS);
      bigTg.tgroups.resize(1);
      checkThrowsIsolated<std::runtime_error>(
          [&] { (void)canonicalNumbering(bigTg); },
          "canonicalNumbering rejects atoms.size() + tgroups.size() > MAX_ATOMS");
    }
    {
      Comp badTg;
      badTg.atoms.resize(2);
      badTg.atoms[0].z = 6; badTg.atoms[0].neighbors = {1}; badTg.atoms[0].endpoint = 1;
      badTg.atoms[1].z = 8; badTg.atoms[1].neighbors = {0}; badTg.atoms[1].endpoint = 0;
      CompTGroup tg;
      tg.numH = 1;
      tg.endpoints = std::vector<int>{5};
      badTg.tgroups.push_back(tg);
      checkThrowsIsolated<std::runtime_error>(
          [&] { (void)canonicalNumbering(badTg); },
          "canonicalNumbering rejects tgroup endpoint >= numAtoms");
    }
    {
      Comp badTgNeg;
      badTgNeg.atoms.resize(2);
      badTgNeg.atoms[0].z = 6; badTgNeg.atoms[0].neighbors = {1}; badTgNeg.atoms[0].endpoint = 1;
      badTgNeg.atoms[1].z = 8; badTgNeg.atoms[1].neighbors = {0}; badTgNeg.atoms[1].endpoint = 0;
      CompTGroup tg;
      tg.numH = 1;
      tg.endpoints = std::vector<int>{-1};
      badTgNeg.tgroups.push_back(tg);
      checkThrowsIsolated<std::runtime_error>(
          [&] { (void)canonicalNumbering(badTgNeg); },
          "canonicalNumbering rejects negative tgroup endpoint");
    }
    {
      Comp dup;
      dup.atoms.resize(2);
      dup.atoms[0].z = 6; dup.atoms[0].neighbors = {1, 1};
      dup.atoms[1].z = 6; dup.atoms[1].neighbors = {0, 0};
      checkThrowsIsolated<std::runtime_error>(
          [&] { (void)canonicalNumbering(dup); },
          "canonicalNumbering rejects duplicate neighbors");
    }
    {
      Comp asym;
      asym.atoms.resize(2);
      asym.atoms[0].z = 6; asym.atoms[0].neighbors = {1};
      asym.atoms[1].z = 6; asym.atoms[1].neighbors = {};
      checkThrowsIsolated<std::runtime_error>(
          [&] { (void)canonicalNumbering(asym); },
          "canonicalNumbering rejects asymmetric neighbor lists");
    }

    // Valid positive control: ethanol-like 3-atom component.
    Comp valid;
    valid.atoms.resize(3);
    valid.atoms[0].z = 6; valid.atoms[0].numH = 3; valid.atoms[0].neighbors = {1};
    valid.atoms[1].z = 6; valid.atoms[1].numH = 2; valid.atoms[1].neighbors = {0, 2};
    valid.atoms[2].z = 8; valid.atoms[2].numH = 1; valid.atoms[2].neighbors = {1};
    const Numbering num = canonicalNumbering(valid);
    check(num.rank.size() == 3, "canonicalNumbering valid component preserved");
  }

  if (gFails != 0) {
    std::fprintf(stderr, "inchi_canon_overflow_bounds_test: FAILED (%d failures)\n", gFails);
    return 1;
  }
  std::printf("PASS inchi_canon_overflow_bounds_test\n");
  return 0;
}
