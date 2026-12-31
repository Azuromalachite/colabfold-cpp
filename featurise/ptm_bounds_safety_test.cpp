// Standalone ASan/UBSan regression test for tables(), interfaceTerm(), reduceRows(),
// rowSums(), and chainScores() bounds, null-pointer, and overflow checks in featurise/ptm.h.
// Build:
//   g++ -std=c++20 -O1 -g -Wall -Wextra -fsanitize=address,undefined -fno-omit-frame-pointer -Ifeaturise featurise/ptm_bounds_safety_test.cpp -o /tmp/ptm_bounds_safety_test
#include "ptm.h"

#include <climits>
#include <cmath>
#include <cstdio>
#include <stdexcept>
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

}  // namespace

int main() {
  using namespace ptm;

  // 1. tables() bounds, null pointer, and int64 overflow checks.
  {
    const float centres[4] = {0.5f, 1.5f, 2.5f, 3.5f};
    const Layout valid{{10, 20}, {0, 1}, {10, 20}};

    checkThrowsIsolated<std::out_of_range>(
        [&] { (void)tables(valid, centres, -1); },
        "tables rejects negative bins");

    {
      Layout badCount = valid;
      badCount.count.pop_back();
      checkThrowsIsolated<std::out_of_range>(
          [&] { (void)tables(badCount, centres, 4); },
          "tables rejects L.count.size() != L.nc()");
    }
    {
      Layout negCount = valid;
      negCount.count[0] = -5;
      checkThrowsIsolated<std::out_of_range>(
          [&] { (void)tables(negCount, centres, 4); },
          "tables rejects negative chain token count");
    }
    checkThrowsIsolated<std::invalid_argument>(
        [&] { (void)tables(valid, nullptr, 4); },
        "tables rejects null centres when nc > 0 and bins > 0");
    {
      Layout bigCounts{{1, 2}, {0, 1}, {INT_MAX, 1}};
      checkThrowsIsolated<std::overflow_error>(
          [&] { (void)tables(bigCounts, centres, 4, false); },
          "tables rejects L.count[a] + L.count[b] signed int overflow");
      Layout bigCounts3{{1, 2, 3}, {0, 1, 2}, {INT_MAX, INT_MAX, 1}};
      checkThrowsIsolated<std::overflow_error>(
          [&] { (void)tables(bigCounts3, centres, 4, true); },
          "tables rejects otherChains pair token overflow cleanly");
    }

    const auto tab = tables(valid, centres, 4);
    check(tab.size() == 16 && std::isfinite(tab[0]), "tables valid call preserved");
  }

  // 2. interfaceTerm() bounds and null checks.
  {
    const float centres[4] = {0.5f, 1.5f, 2.5f, 3.5f};
    const Layout valid{{1, 2}, {0, 1}, {10, 10}};
    const auto tab = tables(valid, centres, 4);
    const std::vector<float> logits(2 * 2 * 4, 0.f);

    checkThrowsIsolated<std::out_of_range>(
        [&] { (void)interfaceTerm(logits.data(), -1, 4, valid, tab); },
        "interfaceTerm rejects negative n");
    checkThrowsIsolated<std::out_of_range>(
        [&] { (void)interfaceTerm(logits.data(), 2, -1, valid, tab); },
        "interfaceTerm rejects negative bins");
    checkThrowsIsolated<std::out_of_range>(
        [&] { (void)interfaceTerm(logits.data(), 2, 0, valid, tab); },
        "interfaceTerm rejects zero bins when nc > 0 and n > 0");
    {
      Layout shortOf = valid;
      shortOf.of.resize(1);
      checkThrowsIsolated<std::out_of_range>(
          [&] { (void)interfaceTerm(logits.data(), 2, 4, shortOf, tab); },
          "interfaceTerm rejects L.of shorter than n");
    }
    {
      std::vector<float> shortTab(tab.size() - 1, 0.f);
      checkThrowsIsolated<std::out_of_range>(
          [&] { (void)interfaceTerm(logits.data(), 2, 4, valid, shortTab); },
          "interfaceTerm rejects short tab");
    }
    checkThrowsIsolated<std::invalid_argument>(
        [&] { (void)interfaceTerm(nullptr, 2, 4, valid, tab); },
        "interfaceTerm rejects null logits when n > 0 and nc > 0");

    const auto out = interfaceTerm(logits.data(), 2, 4, valid, tab);
    check(out.size() == 4 && std::isfinite(out[0]), "interfaceTerm valid call preserved");
  }

  // 3. reduceRows() bounds, null checks, and n == 0 / nc > 0 NaN contract.
  {
    const Layout valid{{7, 9}, {0, 1}, {2, 1}};
    const std::vector<double> rows = {0.5, 0.25, 0.25, 0.5};

    checkThrowsIsolated<std::out_of_range>(
        [&] { (void)reduceRows(rows.data(), -1, valid, nullptr); },
        "reduceRows rejects negative n");
    {
      Layout shortCount = valid;
      shortCount.count.pop_back();
      checkThrowsIsolated<std::out_of_range>(
          [&] { (void)reduceRows(rows.data(), 2, shortCount, nullptr); },
          "reduceRows rejects L.count shorter than L.nc()");
    }
    {
      Layout shortOf = valid;
      shortOf.of.resize(1);
      checkThrowsIsolated<std::out_of_range>(
          [&] { (void)reduceRows(rows.data(), 2, shortOf, nullptr); },
          "reduceRows rejects L.of shorter than n");
    }
    checkThrowsIsolated<std::invalid_argument>(
        [&] { (void)reduceRows(nullptr, 2, valid, nullptr); },
        "reduceRows rejects null rowSum when n > 0 and nc > 0");

    // Preserve ptm_reduce_rows_test contract: n == 0 with nc > 0, empty L.of, nullptr rowSum -> NaN scores.
    const Layout emptyTokens{{7, 9}, {}, {2, 1}};
    const Chains c0 = reduceRows(nullptr, 0, emptyTokens, nullptr);
    check(c0.pair.size() == 4 && std::isnan(c0.pair[0]) && c0.ptm.size() == 2 && std::isnan(c0.ptm[0]) &&
          c0.iptm.size() == 2 && std::isnan(c0.iptm[0]),
          "reduceRows preserves n == 0 with nc > 0 NaN contract");
  }

  // 4. rowSums() and chainScores() bounds & null checks.
  {
    const Layout valid{{7, 9}, {0, 1}, {1, 1}};
    const std::vector<float> term = {0.8f, 0.3f, 0.3f, 0.7f};

    checkThrowsIsolated<std::out_of_range>(
        [&] { (void)rowSums(term.data(), -1, valid); },
        "rowSums rejects negative n");
    {
      Layout shortOf = valid;
      shortOf.of.resize(1);
      checkThrowsIsolated<std::out_of_range>(
          [&] { (void)rowSums(term.data(), 2, shortOf); },
          "rowSums rejects L.of shorter than n");
    }
    checkThrowsIsolated<std::invalid_argument>(
        [&] { (void)rowSums(nullptr, 2, valid); },
        "rowSums rejects null term when n > 0 and nc > 0");

    checkThrowsIsolated<std::out_of_range>(
        [&] { (void)chainScores(term.data(), -1, valid, nullptr); },
        "chainScores rejects negative n");
    {
      Layout shortCount = valid;
      shortCount.count.pop_back();
      checkThrowsIsolated<std::out_of_range>(
          [&] { (void)chainScores(term.data(), 2, shortCount, nullptr); },
          "chainScores rejects L.count shorter than L.nc()");
    }
    {
      Layout shortOf = valid;
      shortOf.of.resize(1);
      checkThrowsIsolated<std::out_of_range>(
          [&] { (void)chainScores(term.data(), 2, shortOf, nullptr); },
          "chainScores rejects L.of shorter than n");
    }
    checkThrowsIsolated<std::invalid_argument>(
        [&] { (void)chainScores(nullptr, 2, valid, nullptr); },
        "chainScores rejects null term when n > 0 and nc > 0");

    const Layout emptyTokens{{7, 9}, {}, {2, 1}};
    const Chains cs0 = chainScores(nullptr, 0, emptyTokens, nullptr);
    check(cs0.pair.size() == 4 && std::isnan(cs0.pair[0]),
          "chainScores preserves n == 0 with nc > 0 NaN contract");

    const auto rs = rowSums(term.data(), 2, valid);
    const auto cs = chainScores(term.data(), 2, valid, nullptr);
    check(rs.size() == 4 && cs.ptm.size() == 2 && std::fabs(cs.ptm[0] - 0.8) < 1e-6,
          "rowSums and chainScores valid calls preserved");
  }

  if (gFails != 0) {
    std::fprintf(stderr, "ptm_bounds_safety_test: FAILED (%d failures)\n", gFails);
    return 1;
  }
  std::printf("PASS ptm_bounds_safety_test\n");
  return 0;
}
