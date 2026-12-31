// Standalone collecting-assertion ASan/UBSan regression test for normalizedBondOrders(),
// residueIndex(), and detail::buildUnitPartition() bounds in rfd4p/src/symmetry.h.
// Build:
//   g++ -std=c++20 -O1 -g -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all -Irfd4p/src rfd4p/src/symmetry_view_nheavy_bounds_test.cpp -o /tmp/symmetry_view_nheavy_bounds_test
#include "symmetry.h"

#include <cstdio>
#include <functional>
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

rfd4p::symmetry::View makeValidView() {
  using namespace rfd4p::symmetry;
  View v;
  v.n = 3;
  v.element = {"C", "O", "O"};
  v.charge = {0, 0, -1};
  v.chainId = {"A", "A", "A"};
  v.resId = {1, 1, 2};
  v.insCode = {"", "", ""};
  v.pnUnit = {"A_1", "A_1", "A_1"};
  v.isPolymer = {0, 0, 0};
  v.bonds = {{0, 1, DOUBLE}, {0, 2, SINGLE}};
  return v;
}

}  // namespace

int main() {
  using namespace rfd4p::symmetry;

  // 1. normalizedBondOrders: nHeavy.size() < element.size() must throw std::invalid_argument.
  {
    const std::vector<std::string> el = {"C", "O", "O"};
    const std::vector<int> chg = {0, 0, -1};
    const std::vector<Bond> bonds = {{0, 1, DOUBLE}, {0, 2, SINGLE}};

    checkThrowsIsolated<std::invalid_argument>([&] {
      (void)normalizedBondOrders(el, chg, bonds, {2, 1});
    }, "normalizedBondOrders rejects short nHeavy with bonds");
    checkThrowsIsolated<std::invalid_argument>([&] {
      (void)normalizedBondOrders(el, chg, {}, {});
    }, "normalizedBondOrders rejects short nHeavy even when bonds empty");

    const auto orders = normalizedBondOrders(el, chg, bonds, {2, 1, 1});
    check(orders.size() == 2 && orders[0] == RESONANT && orders[1] == RESONANT,
          "normalizedBondOrders valid carboxylate normalized to RESONANT");
  }

  // 2. residueIndex: negative v.n and short chainId / resId / insCode must throw std::invalid_argument.
  {
    View vNeg;
    vNeg.n = -2;
    checkThrowsIsolated<std::invalid_argument>([&] { (void)residueIndex(vNeg); },
                                               "residueIndex rejects negative v.n");

    const View base = makeValidView();
    {
      View bad = base; bad.chainId.pop_back();
      checkThrowsIsolated<std::invalid_argument>([&] { (void)residueIndex(bad); },
                                                 "residueIndex rejects short chainId");
    }
    {
      View bad = base; bad.resId.pop_back();
      checkThrowsIsolated<std::invalid_argument>([&] { (void)residueIndex(bad); },
                                                 "residueIndex rejects short resId");
    }
    {
      View bad = base; bad.insCode.pop_back();
      checkThrowsIsolated<std::invalid_argument>([&] { (void)residueIndex(bad); },
                                                 "residueIndex rejects short insCode");
    }

    View empty;
    empty.n = 0;
    check(residueIndex(empty).empty(), "residueIndex(v.n == 0) returns empty");
    check(residueIndex(base) == (std::vector<int>{0, 0, 1}), "residueIndex valid grouping");
  }

  // 3. detail::buildUnitPartition & automorphismUnits: negative n and short pnUnit / isPolymer / charge.
  {
    View vNeg;
    vNeg.n = -1;
    checkThrowsIsolated<std::invalid_argument>([&] { (void)detail::buildUnitPartition(vNeg); },
                                               "buildUnitPartition rejects negative v.n");
    checkThrowsIsolated<std::invalid_argument>([&] { (void)automorphismUnits(vNeg); },
                                               "automorphismUnits rejects negative v.n");

    const View base = makeValidView();
    {
      View bad = base; bad.pnUnit.pop_back();
      checkThrowsIsolated<std::invalid_argument>([&] { (void)detail::buildUnitPartition(bad); },
                                                 "buildUnitPartition rejects short pnUnit");
    }
    {
      View bad = base; bad.isPolymer.pop_back();
      checkThrowsIsolated<std::invalid_argument>([&] { (void)detail::buildUnitPartition(bad); },
                                                 "buildUnitPartition rejects short isPolymer");
    }
    {
      View bad = base; bad.charge.pop_back();
      checkThrowsIsolated<std::invalid_argument>([&] { (void)detail::buildUnitPartition(bad); },
                                                 "buildUnitPartition rejects short charge");
    }

    View empty;
    empty.n = 0;
    const auto upEmpty = detail::buildUnitPartition(empty);
    check(upEmpty.numUnits() == 0, "buildUnitPartition(v.n == 0) returns empty");

    const auto units = automorphismUnits(base);
    check(units.size() == 1 && units[0].size() == 2,
          "valid carboxylate automorphismUnits finds 2 permutations (identity + O swap)");
  }

  if (gFails != 0) {
    std::fprintf(stderr, "symmetry_view_nheavy_bounds_test: FAILED (%d failures)\n", gFails);
    return 1;
  }
  std::printf("PASS symmetry_view_nheavy_bounds_test\n");
  return 0;
}
