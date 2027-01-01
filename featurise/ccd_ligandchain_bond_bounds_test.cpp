// Standalone ASan/UBSan regression test for bond-endpoint bounds and index
// offset overflow in lf::ligandChain() (featurise/ccd.h).
//
// Compile & run:
//   g++ -std=c++17 -O2 -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all -Ifeaturise featurise/ccd_ligandchain_bond_bounds_test.cpp -o /tmp/ccd_ligandchain_bond_bounds_test && /tmp/ccd_ligandchain_bond_bounds_test
#include "ccd.h"

#include <climits>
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

lf::Component makeComp(const char* code, int nAtoms) {
  lf::Component c;
  c.code = code;
  c.atoms.resize((size_t)nAtoms);
  for (int i = 0; i < nAtoms; ++i) {
    c.atoms[(size_t)i].name = "C" + std::to_string(i + 1);
    c.atoms[(size_t)i].element = 6;
  }
  return c;
}

}  // namespace

int main() {
  // 1. Multi-component ligandChain: out-of-range endpoints (< 0, >= comp.atoms.size())
  //    and INT_MAX + from signed integer overflow UB must throw std::out_of_range.
  for (lf::CompBond bad : {
           lf::CompBond{-1, 0, 1, 0},
           lf::CompBond{0, -1, 1, 0},
           lf::CompBond{2, 0, 1, 0},
           lf::CompBond{0, 2, 1, 0},
           lf::CompBond{INT_MAX, 0, 1, 0},
           lf::CompBond{0, INT_MAX, 1, 0},
           lf::CompBond{INT_MIN, 0, 1, 0},
       }) {
    // Bad bond in second component (from == 2): negative index would corrupt into comp0,
    // INT_MAX + 2 triggers signed integer overflow UB.
    lf::Component c0 = makeComp("GLC", 2);
    c0.bonds.push_back({0, 1, 1, 0});
    lf::Component c1 = makeComp("NAG", 2);
    c1.bonds.push_back(bad);
    checkThrowsIsolated<std::out_of_range>(
        [&] { (void)lf::ligandChain({c0, c1}); },
        "ligandChain rejects OOB/overflow bond in second component");

    // Bad bond in first component (from == 0): out-of-range endpoint would point into comp1 or past end.
    lf::Component b0 = makeComp("GLC", 2);
    b0.bonds.push_back(bad);
    lf::Component b1 = makeComp("NAG", 2);
    b1.bonds.push_back({0, 1, 1, 0});
    checkThrowsIsolated<std::out_of_range>(
        [&] { (void)lf::ligandChain({b0, b1}); },
        "ligandChain rejects OOB/overflow bond in first component");
  }

  // 2. Single-component fast path must also reject OOB bond endpoints.
  for (lf::CompBond bad : {lf::CompBond{-1, 0, 1, 0}, lf::CompBond{0, 2, 1, 0}, lf::CompBond{INT_MAX, 0, 1, 0}}) {
    lf::Component single = makeComp("ONE", 2);
    single.bonds.push_back(bad);
    checkThrowsIsolated<std::out_of_range>(
        [&] { (void)lf::ligandChain({single}); },
        "ligandChain single-component path rejects OOB bond endpoint");
  }

  // 3. Positive controls: valid multi-component and single-component chains succeed intact.
  {
    lf::Component c0 = makeComp("GLC", 2);
    c0.bonds.push_back({0, 1, 1, 0});
    lf::Component c1 = makeComp("NAG", 3);
    c1.bonds.push_back({0, 1, 1, 0});
    c1.bonds.push_back({1, 2, 2, 'E'});
    const lf::Component out = lf::ligandChain({c0, c1});
    check(out.code == "GLC-NAG", "merged ligandChain code");
    check(out.atoms.size() == 5, "merged atom count");
    check(out.residues.size() == 2 && out.residues[0].from == 0 && out.residues[0].count == 2 &&
              out.residues[1].from == 2 && out.residues[1].count == 3,
          "merged residue spans");
    check(out.bonds.size() == 3 &&
              out.bonds[0].from == 0 && out.bonds[0].to == 1 &&
              out.bonds[1].from == 2 && out.bonds[1].to == 3 &&
              out.bonds[2].from == 3 && out.bonds[2].to == 4 && out.bonds[2].stereo == 'E',
          "merged bond endpoints shifted cleanly");

    const lf::Component one = lf::ligandChain({c1});
    check(one.code == "NAG" && one.atoms.size() == 3 && one.bonds.size() == 2,
          "valid single-component ligandChain preserved");
  }

  if (gFails != 0) {
    std::fprintf(stderr, "ccd_ligandchain_bond_bounds_test: FAILED (%d failures)\n", gFails);
    return 1;
  }
  std::printf("PASS ccd_ligandchain_bond_bounds_test\n");
  return 0;
}
