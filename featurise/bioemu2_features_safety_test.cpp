// Regression tests for formal-charge, finiteNumber, and nPad safety guards in
// featurise/bioemu2_features.h:
//   1. ccdTemplate(): reject NaN, Inf, out-of-float32-range (1e40), non-numeric,
//      and embedded-NUL formal charges.
//   2. featurise(): int64 padded-atom arithmetic guarding nAtoms > INT32_MAX - (WINDOW - 1).
//
// Compile & run:
//   c++ -std=c++17 -O1 -Wall -Wextra -ffp-contract=off \
//     -D_LIBCPP_HARDENING_MODE=_LIBCPP_HARDENING_MODE_EXTENSIVE \
//     -fsanitize=undefined -fno-sanitize-recover=all -I. -Ifeaturise \
//     featurise/bioemu2_features_safety_test.cpp -o /tmp/b2f_safety && /tmp/b2f_safety
#include "bioemu2_features.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

using namespace lf::bioemu2;

void require(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

template <class F>
void expectThrows(F&& fn, const char* msg) {
  try {
    fn();
  } catch (const std::runtime_error&) {
    return;
  }
  require(false, msg);
}

std::string makeCcdWithCharge(const std::string& chg) {
  return "data_CHG\n"
         "_chem_comp.id CHG\n"
         "loop_\n"
         "_chem_comp_atom.atom_id\n"
         "_chem_comp_atom.type_symbol\n"
         "_chem_comp_atom.charge\n"
         "_chem_comp_atom.model_Cartn_x\n"
         "_chem_comp_atom.model_Cartn_y\n"
         "_chem_comp_atom.model_Cartn_z\n"
         "C1 C " + chg + " 0.0 0.0 0.0\n"
         "C2 C 0 1.5 0.0 0.0\n";
}

}  // namespace

int main() {
  // 1. ccdTemplate() formal charge validation
  {
    const auto ok1 = ccdTemplate(makeCcdWithCharge("-1"), "CHG");
    require(ok1.charge.size() == 2 && ok1.charge[0] == -1.0 && ok1.charge[1] == 0.0, "valid integer charge");
    const auto ok2 = ccdTemplate(makeCcdWithCharge("?"), "CHG");
    require(ok2.charge.size() == 2 && ok2.charge[0] == 0.0, "'?' charge defaults to 0");
    const auto ok3 = ccdTemplate(makeCcdWithCharge("."), "CHG");
    require(ok3.charge.size() == 2 && ok3.charge[0] == 0.0, "'.' charge defaults to 0");

    for (const char* bad : {"NaN", "Inf", "-Inf", "1e40", "-1e40", "bad", "1.0xyz"}) {
      expectThrows([&] { (void)ccdTemplate(makeCcdWithCharge(bad), "CHG"); },
                   "ccdTemplate must reject invalid/non-finite/overflow charge");
    }
    for (const std::string& badNul : {std::string("\0NaN", 4), std::string("1\0bad", 5)}) {
      expectThrows([&] { (void)ccdTemplate(makeCcdWithCharge(badNul), "CHG"); },
                   "ccdTemplate must reject embedded-NUL charge");
    }
  }
  std::printf("PASS ccdTemplate charge validation\n");

  // 2. paddedAtomCount int64 overflow guard
  {
    require(paddedAtomCount(0) == 0, "paddedAtomCount(0)");
    require(paddedAtomCount(1) == WINDOW, "paddedAtomCount(1)");
    require(paddedAtomCount(WINDOW) == WINDOW, "paddedAtomCount(WINDOW)");
    const int64_t maxSafe = ((int64_t)INT32_MAX / WINDOW) * WINDOW;
    require(paddedAtomCount(maxSafe) == (int)maxSafe, "paddedAtomCount(maxSafe)");
    expectThrows([&] { (void)paddedAtomCount(maxSafe + 1); }, "paddedAtomCount overflow past max multiple must throw");
    expectThrows([&] { (void)paddedAtomCount(INT32_MAX); }, "paddedAtomCount(INT32_MAX) must throw");
    expectThrows([&] { (void)paddedAtomCount(-1); }, "paddedAtomCount(-1) must throw");
  }
  std::printf("PASS paddedAtomCount overflow guards\n");
  return 0;
}
