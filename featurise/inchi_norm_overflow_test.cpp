// Standalone ASan/UBSan regression test for isotope and charge signed-integer
// overflow and negative isotopic proton index OOB in featurise/inchi_norm.h.
//
// Compile & run:
//   g++ -std=c++17 -O2 -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all -Ifeaturise featurise/inchi_norm_overflow_test.cpp -o /tmp/inchi_norm_overflow_test && /tmp/inchi_norm_overflow_test
#include "inchi_norm.h"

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

  // 1. Isotope mass / shift signed-integer overflow in isotopicMassOf & extractStructure.
  {
    NormInputMol m1;
    NormInputAtom a;
    a.z = 6;
    a.isotope = INT_MAX;
    m1.atoms = {a};
    checkThrowsIsolated<std::runtime_error>(
        [&] { (void)inchiNormalize(m1); },
        "isotopicMassOf rejects INT_MAX isotope without signed overflow UB");

    NormInputMol m2;
    NormInputAtom b;
    b.z = 6;
    b.isoMass = INT_MIN;
    m2.atoms = {b};
    checkThrowsIsolated<std::runtime_error>(
        [&] { (void)inchiNormalize(m2); },
        "extractStructure rejects INT_MIN isoMass without signed overflow UB");

    NormInputMol m3;
    NormInputAtom c;
    c.symbol = "Zy";
    c.isoMass = INT_MAX;
    m3.atoms = {c};
    checkThrowsIsolated<std::runtime_error>(
        [&] { (void)inchiNormalize(m3); },
        "extractStructure rejects INT_MAX isoMass on zero-mass element without signed overflow UB");
  }

  // 2. Negative iso_atw_diff on a removed single proton must not index nNumRemovedProtonsIsotopic negatively.
  for (int badIso : {-1, -100000, INT_MIN}) {
    std::vector<NormInpAtom> proton(1);
    proton[0].z = 1;
    proton[0].elname = "H";
    proton[0].charge = 1;
    proton[0].numH = 0;
    proton[0].isoAtwDiff = badIso;
    checkOkIsolated([&] {
      const NormComponentResult r = inchiNormalizeComponent(proton, 0);
      return r.deleted && r.protons == 1;
    }, "single proton with negative isoAtwDiff does not OOB-index nNumRemovedProtonsIsotopic");
  }

  // 3. removeTerminalHDT comparator must not overflow on extreme terminal-H iso_atw_diff values.
  {
    std::vector<NormInpAtom> atoms(3);
    atoms[0].z = 6;
    atoms[0].elname = "C";
    atoms[0].neighbors = {1, 2};
    atoms[0].bondTypes = {1, 1};
    atoms[0].numH = 2;
    atoms[1].z = 1;
    atoms[1].elname = "H";
    atoms[1].neighbors = {0};
    atoms[1].bondTypes = {1};
    atoms[1].isoAtwDiff = INT_MIN;
    atoms[2].z = 1;
    atoms[2].elname = "H";
    atoms[2].neighbors = {0};
    atoms[2].bondTypes = {1};
    atoms[2].isoAtwDiff = 1;
    checkOkIsolated([&] {
      const NormResult r = inchiNormalizeInp(atoms);
      return r.components.size() == 1 && r.components[0].comp.atoms.size() == 1;
    }, "removeTerminalHDT sorts extreme iso_atw_diff values without signed overflow UB");
  }

  // 4. Charge std::abs(INT_MIN) UB in bNumHeterAtomHasIsotopicH, fixOddThings, and getChargeType.
  {
    NormInputMol singleMin;
    NormInputAtom a;
    a.z = 6;
    a.charge = INT_MIN;
    a.implicitH = 0;
    singleMin.atoms = {a};
    checkOkIsolated([&] {
      const NormResult r = inchiNormalize(singleMin);
      return r.components.size() == 1 && r.components[0].charge == INT_MIN;
    }, "single atom with INT_MIN charge avoids std::abs(INT_MIN) UB");

    // Terminal atom with INT_MIN charge exercises fixOddThings valence==1 path and getChargeType neighbor check.
    NormInputMol pairMin;
    NormInputAtom nPlus;
    nPlus.z = 7;
    nPlus.charge = 1;
    nPlus.implicitH = 3;
    NormInputAtom cMin;
    cMin.z = 6;
    cMin.charge = INT_MIN;
    cMin.implicitH = 0;
    pairMin.atoms = {nPlus, cMin};
    pairMin.bonds = {NormInputBond{0, 1, 1}};
    checkOkIsolated([&] {
      const NormResult r = inchiNormalize(pairMin);
      return r.components.size() == 1;
    }, "bonded INT_MIN charge avoids std::abs(INT_MIN) and neighbor sum/diff UB");
  }

  // 5. Charge accumulation / transfer signed overflow in fixOddThings, removeTerminalHDT, and componentView.
  {
    // fixOddThings: H+ bonded to C with charge INT_MAX -> at[i2].charge += 1 would overflow.
    NormInputMol mFix;
    NormInputAtom cMax;
    cMax.z = 6;
    cMax.charge = INT_MAX;
    cMax.implicitH = 0;
    NormInputAtom hPlus;
    hPlus.z = 1;
    hPlus.charge = 1;
    hPlus.implicitH = 0;
    mFix.atoms = {cMax, hPlus};
    mFix.bonds = {NormInputBond{0, 1, 1}};
    checkThrowsIsolated<std::runtime_error>(
        [&] { (void)inchiNormalize(mFix); },
        "fixOddThings rejects terminal H charge transfer overflowing int");

    // removeTerminalHDT: H(charge=+2) bonded to C(charge=INT_MAX) -> skips fixOddThings, overflows in removeTerminalHDT.
    NormInputMol mRemH;
    NormInputAtom cMax2;
    cMax2.z = 6;
    cMax2.charge = INT_MAX;
    cMax2.implicitH = 0;
    NormInputAtom hPlus2;
    hPlus2.z = 1;
    hPlus2.charge = 2;
    hPlus2.implicitH = 0;
    mRemH.atoms = {cMax2, hPlus2};
    mRemH.bonds = {NormInputBond{0, 1, 1}};
    checkThrowsIsolated<std::runtime_error>(
        [&] { (void)inchiNormalize(mRemH); },
        "removeTerminalHDT rejects terminal H charge transfer overflowing int");

    // componentView: two bonded C atoms with INT_MAX charge -> total component charge overflows int.
    NormInputMol mComp;
    NormInputAtom x;
    x.z = 6;
    x.charge = INT_MAX;
    x.implicitH = 0;
    mComp.atoms = {x, x};
    mComp.bonds = {NormInputBond{0, 1, 1}};
    checkThrowsIsolated<std::runtime_error>(
        [&] { (void)inchiNormalize(mComp); },
        "componentView rejects component total charge overflowing int");
  }

  // 6. Positive controls: valid isotopic & charged molecules normalize intact.
  {
    NormInputMol deuteratedEthanol;
    NormInputAtom c0; c0.z = 6; c0.isotope = 13;
    NormInputAtom c1; c1.z = 6;
    NormInputAtom o2; o2.z = 8; o2.charge = -1; o2.implicitH = 0;
    NormInputAtom d3; d3.z = 1; d3.isotope = 2; d3.implicitH = 0;
    deuteratedEthanol.atoms = {c0, c1, o2, d3};
    deuteratedEthanol.bonds = {NormInputBond{0, 1, 1}, NormInputBond{1, 2, 1}, NormInputBond{0, 3, 1}};
    const NormResult r = inchiNormalize(deuteratedEthanol);
    check(r.components.size() == 1 && r.components[0].charge == -1 &&
              r.components[0].comp.atoms.size() == 3,
          "valid isotopic & charged ethoxide normalizes cleanly");

    std::vector<NormInpAtom> deuteron(1);
    deuteron[0].z = 1;
    deuteron[0].elname = "H";
    deuteron[0].charge = 1;
    deuteron[0].isoAtwDiff = 2;
    const NormComponentResult rd = inchiNormalizeComponent(deuteron, 0);
    check(rd.deleted && rd.protons == 1, "valid deuteron normalizes cleanly");
  }

  if (gFails != 0) {
    std::fprintf(stderr, "inchi_norm_overflow_test: FAILED (%d failures)\n", gFails);
    return 1;
  }
  std::printf("PASS inchi_norm_overflow_test\n");
  return 0;
}
