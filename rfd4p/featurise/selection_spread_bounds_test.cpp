// Standalone ASan/UBSan regression test for spreadSegments(), spreadMinDouble(),
// spreadNumericSegments(), and spreadNumericGroups() bounds and empty-segment guards
// in rfd4p/featurise/selection.h.
// Build:
//   g++ -std=c++20 -O1 -g -Wall -Wextra -D_USE_MATH_DEFINES -fsanitize=address,undefined -fno-omit-frame-pointer -Ifeaturise rfd4p/featurise/selection_spread_bounds_test.cpp -o /tmp/selection_spread_bounds_test
#include "selection.h"

#include <cmath>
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
  using namespace rfd4p::selection::query;
  using namespace rfd4p::selection::query::detail;
  const auto* meanRed = reduction("mean");
  const auto* sumRed = reduction("sum");
  check(meanRed != nullptr && sumRed != nullptr, "mean and sum reductions exist");

  // 1. spreadSegments bounds & empty-segment mean guard.
  {
    const std::vector<Q> vals = {Q::num(1.0), Q::num(3.0), Q::num(5.0)};
    checkThrowsIsolated<std::out_of_range>(
        [&] { (void)spreadSegments({-1, 1}, 3, vals, *sumRed); },
        "spreadSegments rejects negative start");
    checkThrowsIsolated<std::out_of_range>(
        [&] { (void)spreadSegments({0, 4}, 3, vals, *sumRed); },
        "spreadSegments rejects start > n");
    checkThrowsIsolated<std::out_of_range>(
        [&] { (void)spreadSegments({2, 1}, 3, vals, *sumRed); },
        "spreadSegments rejects decreasing starts");
    checkThrowsIsolated<std::out_of_range>(
        [&] { (void)spreadSegments({0, 2}, 4, vals, *sumRed); },
        "spreadSegments rejects n > values.size()");

    // Empty segment [2, 2) with mean reduction must not divide by zero.
    checkOkIsolated([&] {
      const auto out = spreadSegments({0, 2, 2}, 3, vals, *meanRed);
      return out.size() == 3 && out[0].d == 2.0 && out[1].d == 2.0 && out[2].d == 5.0;
    }, "spreadSegments handles empty segment under mean reduction");
  }

  // 2. spreadMinDouble bounds & empty-segment guard.
  {
    const std::vector<double> vals = {4.0, 2.0, 5.0};
    checkThrowsIsolated<std::out_of_range>(
        [&] { (void)spreadMinDouble({-1}, 3, vals); },
        "spreadMinDouble rejects negative start");
    checkThrowsIsolated<std::out_of_range>(
        [&] { (void)spreadMinDouble({0, 5}, 3, vals); },
        "spreadMinDouble rejects start > n");
    checkThrowsIsolated<std::out_of_range>(
        [&] { (void)spreadMinDouble({2, 0}, 3, vals); },
        "spreadMinDouble rejects decreasing starts");
    checkThrowsIsolated<std::out_of_range>(
        [&] { (void)spreadMinDouble({0}, 4, vals); },
        "spreadMinDouble rejects n > v.size()");

    const auto out = spreadMinDouble({0, 2, 2}, 3, vals);
    check(out.size() == 3 && out[0] == 2.0 && out[1] == 2.0 && out[2] == 5.0,
          "spreadMinDouble valid segments preserved");
  }

  // 3. spreadNumericSegments bounds & empty-segment mean guard.
  {
    const FastVal fv = FastVal::dblArr({1.0, 3.0, 5.0});
    checkThrowsIsolated<std::out_of_range>(
        [&] { (void)spreadNumericSegments({-1}, 3, fv, "mean"); },
        "spreadNumericSegments rejects negative start");
    checkThrowsIsolated<std::out_of_range>(
        [&] { (void)spreadNumericSegments({0, 4}, 3, fv, "mean"); },
        "spreadNumericSegments rejects start > n");
    checkThrowsIsolated<std::out_of_range>(
        [&] { (void)spreadNumericSegments({2, 1}, 3, fv, "all"); },
        "spreadNumericSegments rejects decreasing starts");
    checkThrowsIsolated<std::out_of_range>(
        [&] { (void)spreadNumericSegments({0}, 4, fv, "sum"); },
        "spreadNumericSegments rejects n > dataSize");

    checkOkIsolated([&] {
      const FastVal out = spreadNumericSegments({0, 2, 2}, 3, fv, "mean");
      return out.k == FastVal::DBL_ARR && out.dArr.size() == 3 &&
             out.dArr[0] == 2.0 && out.dArr[1] == 2.0 && out.dArr[2] == 5.0;
    }, "spreadNumericSegments skips empty segment cleanly under mean");
  }

  // 4. spreadNumericGroups bounds & empty-group mean guard.
  {
    const FastVal fv = FastVal::dblArr({10.0, 20.0, 30.0});
    checkThrowsIsolated<std::out_of_range>(
        [&] { (void)spreadNumericGroups({{0, 3}}, 3, fv, "mean"); },
        "spreadNumericGroups rejects index >= n");
    checkThrowsIsolated<std::out_of_range>(
        [&] { (void)spreadNumericGroups({{0, 2}}, 4, fv, "mean"); },
        "spreadNumericGroups rejects n > dataSize");
    checkThrowsIsolated<std::out_of_range>(
        [&] { (void)spreadNumericGroups({{0, 5}}, 3, fv, "all"); },
        "spreadNumericGroups rejects index >= dataSize");

    checkOkIsolated([&] {
      const FastVal out = spreadNumericGroups({{}, {0, 2}, {1}}, 3, fv, "mean");
      return out.k == FastVal::DBL_ARR && out.dArr.size() == 3 &&
             out.dArr[0] == 20.0 && out.dArr[1] == 20.0 && out.dArr[2] == 20.0;
    }, "spreadNumericGroups skips empty group cleanly under mean");
  }

  if (gFails != 0) {
    std::fprintf(stderr, "selection_spread_bounds_test: FAILED (%d failures)\n", gFails);
    return 1;
  }
  std::printf("PASS selection_spread_bounds_test\n");
  return 0;
}
