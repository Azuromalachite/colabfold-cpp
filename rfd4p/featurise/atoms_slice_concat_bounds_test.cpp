// Standalone collecting-assertion ASan/UBSan regression test for slice() and concat() bounds
// in rfd4p/featurise/atoms.h.
// Build:
//   g++ -std=c++20 -O1 -g -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all -Irfd4p/featurise rfd4p/featurise/atoms_slice_concat_bounds_test.cpp -o /tmp/atoms_slice_concat_bounds_test
#include "atoms.h"

#include <climits>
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

namespace {

using rfd4p::atoms::AtomArray;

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

AtomArray makeBaseArray(size_t n, int baseRes = 1) {
  AtomArray a;
  a.site.n = n;
  a.site.element.assign(n, "C");
  a.site.atomName.assign(n, "CA");
  a.site.resName.assign(n, "ALA");
  a.site.chainId.assign(n, "A");
  a.site.insCode.assign(n, "");
  a.site.resId.resize(n);
  a.site.authSeqId.resize(n);
  a.site.x.resize(n);
  a.site.y.assign(n, 0.0);
  a.site.z.assign(n, 0.0);
  a.site.isPolymer.assign(n, 1);
  for (size_t i = 0; i < n; ++i) {
    a.site.resId[i] = baseRes + (int)i;
    a.site.authSeqId[i] = baseRes + (int)i;
    a.site.x[i] = (double)(baseRes + (int)i);
  }
  return a;
}

}  // namespace

int main() {
  // 1. slice(a, indices) out-of-range index guards.
  {
    AtomArray a = makeBaseArray(3, 10);
    a.ann.ints["tag"] = {100, 200, 300};
    a.ann.floats["vec3"] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0};
    a.bonds = {{0, 1, 1}, {1, 2, 2}};

    checkThrowsIsolated<std::out_of_range>([&] { (void)rfd4p::atoms::slice(a, std::vector<int>{-1}); },
                                           "slice rejects negative index -1");
    checkThrowsIsolated<std::out_of_range>([&] { (void)rfd4p::atoms::slice(a, std::vector<int>{INT_MIN}); },
                                           "slice rejects INT_MIN index");
    checkThrowsIsolated<std::out_of_range>([&] { (void)rfd4p::atoms::slice(a, std::vector<int>{0, 3}); },
                                           "slice rejects index == nOrig");
    checkThrowsIsolated<std::out_of_range>([&] { (void)rfd4p::atoms::slice(a, std::vector<int>{INT_MAX}); },
                                           "slice rejects INT_MAX index");

    AtomArray empty;
    checkThrowsIsolated<std::out_of_range>([&] { (void)rfd4p::atoms::slice(empty, std::vector<int>{0}); },
                                           "slice rejects index 0 on empty AtomArray");

    // Valid slice positive control.
    const AtomArray s = rfd4p::atoms::slice(a, std::vector<int>{2, 1});
    check(s.n() == 2, "valid slice preserves n");
    check(s.site.resId == (std::vector<int>{12, 11}), "valid slice reorders resId");
    check(s.ann.ints.at("tag") == (std::vector<int>{300, 200}), "valid slice reorders int ann");
    check(s.ann.floats.at("vec3") == (std::vector<double>{7.0, 8.0, 9.0, 4.0, 5.0, 6.0}),
          "valid slice reorders 3-wide float ann");
    check(s.bonds.size() == 1 && s.bonds[0].u == 0 && s.bonds[0].v == 1 && s.bonds[0].type == 2,
          "valid slice re-indexes surviving bond");

    const AtomArray sEmpty = rfd4p::atoms::slice(a, std::vector<int>{});
    check(sEmpty.n() == 0 && sEmpty.bonds.empty(), "empty indices returns empty AtomArray");
  }

  // 2. concat(parts) total > INT32_MAX guard (no allocation, no signed overflow).
  {
    AtomArray big0, big1;
    big0.site.n = (size_t)INT32_MAX;
    big1.site.n = 1;
    big1.bonds.push_back({0, 0, 1});
    checkThrowsIsolated<std::runtime_error>([&] { (void)rfd4p::atoms::concat({big0, big1}); },
                                            "concat rejects total > INT32_MAX across parts");

    AtomArray singleTooBig;
    singleTooBig.site.n = (size_t)INT32_MAX + 1u;
    checkThrowsIsolated<std::runtime_error>([&] { (void)rfd4p::atoms::concat({singleTooBig}); },
                                            "concat rejects single part with n > INT32_MAX");
  }

  // 3. concat(parts) column size validation and optional-column backfill.
  {
    AtomArray bad = makeBaseArray(2, 1);
    bad.site.x = {1.0};  // wrong length 1 != 2
    checkThrowsIsolated<std::runtime_error>([&] { (void)rfd4p::atoms::concat({bad}); },
                                            "concat rejects mismatched non-empty column length");

    AtomArray badZero;
    badZero.site.n = 0;
    badZero.atomId = {7};
    checkThrowsIsolated<std::runtime_error>([&] { (void)rfd4p::atoms::concat({badZero}); },
                                            "concat rejects non-empty column when part.n() == 0");

    AtomArray p0 = makeBaseArray(2, 1);
    AtomArray p1 = makeBaseArray(2, 3);
    AtomArray p2 = makeBaseArray(1, 5);
    // Populate optional columns only in p1 to verify backfill in both p0 and p2.
    p1.insertionSourceIdx = {5, -1};
    p1.atomId = {10, 11};
    p1.isProtein = {1, 1};
    p1.coordToBeNoisedX = {1.5, 2.5};
    p1.ids.chainIid = {"B_1", "B_1"};

    const AtomArray merged = rfd4p::atoms::concat({p0, p1, p2});
    check(merged.n() == 5, "concat optional backfill total n == 5");
    check(merged.insertionSourceIdx == (std::vector<int>{-1, -1, 5, -1, -1}),
          "concat backfills insertionSourceIdx with -1");
    check(merged.atomId == (std::vector<int>{0, 0, 10, 11, 0}),
          "concat backfills int column with 0");
    check(merged.isProtein == (std::vector<uint8_t>{0, 0, 1, 1, 0}),
          "concat backfills uint8_t column with 0");
    check(merged.coordToBeNoisedX == (std::vector<double>{0.0, 0.0, 1.5, 2.5, 0.0}),
          "concat backfills double column with 0.0");
    check(merged.ids.chainIid == (std::vector<std::string>{"", "", "B_1", "B_1", ""}),
          "concat backfills string column with empty string");
    check(merged.coordToBeNoisedY.empty(), "concat keeps absent optional column empty");
  }

  // 4. concat(parts) OOB bond endpoint guards.
  {
    AtomArray p0 = makeBaseArray(2, 1);
    AtomArray p1 = makeBaseArray(2, 3);
    p0.bonds = {{-1, 1, 1}};
    checkThrowsIsolated<std::out_of_range>([&] { (void)rfd4p::atoms::concat({p0, p1}); },
                                           "concat rejects negative bond.u");
    p0.bonds = {{0, 2, 1}};
    checkThrowsIsolated<std::out_of_range>([&] { (void)rfd4p::atoms::concat({p0, p1}); },
                                           "concat rejects bond.v >= part.n()");
    p0.bonds = {{0, 1, 1}};
    p1.bonds = {{2, 0, 1}};
    checkThrowsIsolated<std::out_of_range>([&] { (void)rfd4p::atoms::concat({p0, p1}); },
                                           "concat rejects second-part bond.u >= part.n()");
    p1.bonds = {{0, -2, 1}};
    checkThrowsIsolated<std::out_of_range>([&] { (void)rfd4p::atoms::concat({p0, p1}); },
                                           "concat rejects second-part negative bond.v");

    p1.bonds = {{0, 1, 2}};
    const AtomArray ok = rfd4p::atoms::concat({p0, p1});
    check(ok.bonds.size() == 2 && ok.bonds[0].u == 0 && ok.bonds[0].v == 1 &&
              ok.bonds[1].u == 2 && ok.bonds[1].v == 3 && ok.bonds[1].type == 2,
          "concat shifts valid bonds by atom offset");
  }

  if (gFails != 0) {
    std::fprintf(stderr, "atoms_slice_concat_bounds_test: FAILED (%d failures)\n", gFails);
    return 1;
  }
  std::printf("PASS atoms_slice_concat_bounds_test\n");
  return 0;
}
