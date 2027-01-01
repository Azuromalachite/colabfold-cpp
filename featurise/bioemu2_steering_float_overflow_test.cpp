// Offline regression for float-cast-overflow guards in featurise/bioemu2_steering.h.
// Compile & run:
//   g++ -std=c++20 -O0 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-omit-frame-pointer -Ifeaturise featurise/bioemu2_steering_float_overflow_test.cpp -o /tmp/b2s_float_test && /tmp/b2s_float_test
#include "bioemu2_steering.h"

#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int gFails = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++gFails;
  }
}

void expectThrow(const char* msg, const std::function<void()>& fn) {
  try {
    fn();
  } catch (const std::runtime_error&) {
    return;
  }
  std::fprintf(stderr, "FAIL (expected throw): %s\n", msg);
  ++gFails;
}

std::string escapeJson(const std::string& s) {
  std::string out;
  for (char ch : s) {
    if (ch == '\n') out += "\\n";
    else out += ch;
  }
  return out;
}

}  // namespace

int main() {
  using namespace lf::bioemu2;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();

  // 1. geometryBounds: direct input overflow (> FLT_MAX / non-finite) and intermediate arithmetic overflow.
  expectThrow("geometryBounds rejects sigma > FLT_MAX", [&] {
    (void)geometryBounds({1.5, 1.5, 1.0e40}, 1.0, false);
  });
  expectThrow("geometryBounds rejects tolerance > FLT_MAX", [&] {
    (void)geometryBounds({1.5, 1.5, 0.1}, 1.0e40, false);
  });
  expectThrow("geometryBounds rejects lo > FLT_MAX", [&] {
    (void)geometryBounds({1.0e40, 1.5, 0.1}, 1.0, false);
  });
  expectThrow("geometryBounds rejects hi > FLT_MAX", [&] {
    (void)geometryBounds({1.5, 1.0e40, 0.1}, 1.0, false);
  });
  expectThrow("geometryBounds rejects width product > FLT_MAX", [&] {
    (void)geometryBounds({1.5, 1.5, 1.0e20}, 1.0e20, false);
  });
  expectThrow("geometryBounds rejects lo - width < -FLT_MAX", [&] {
    (void)geometryBounds({-3.0e38, 1.5, 2.0e38}, 1.0, false);
  });
  expectThrow("geometryBounds rejects hi + width > FLT_MAX", [&] {
    (void)geometryBounds({1.5, 3.0e38, 2.0e38}, 1.0, false);
  });
  expectThrow("geometryBounds rejects NaN / Inf inputs", [&] {
    (void)geometryBounds({nan, 1.5, 0.1}, 1.0, false);
  });
  expectThrow("geometryBounds rejects Inf tolerance", [&] {
    (void)geometryBounds({1.5, 1.5, 0.1}, inf, true);
  });

  // Positive control: bit-exact arithmetic on valid bond and angle inputs.
  {
    const auto [lo, hi] = geometryBounds({1.5, 1.5, 0.02}, 10.0, false);
    const float expectedWidth = (float)((double)(float)0.02 * (double)(float)10.0);
    const float expectedLo = (float)((double)(float)1.5 - (double)expectedWidth);
    const float expectedHi = (float)((double)(float)1.5 + (double)expectedWidth);
    check(lo == expectedLo && hi == expectedHi, "geometryBounds bond bit-exact parity");

    const auto [alo, ahi] = geometryBounds({110.0, 110.0, 2.5}, 4.0, true);
    check(alo > 0.0f && ahi <= (float)M_PI && alo < ahi, "geometryBounds angle valid range");
  }

  // 2. ligandTables: huge userCCD coordinates (1e40) causing > FLT_MAX upper/lower bounds.
  {
    const std::string validCcd =
        "data_HUG\n"
        "_chem_comp.id HUG\n"
        "loop_\n"
        "_chem_comp_atom.atom_id\n"
        "_chem_comp_atom.type_symbol\n"
        "_chem_comp_atom.charge\n"
        "_chem_comp_atom.pdbx_stereo_config\n"
        "_chem_comp_atom.model_Cartn_x\n"
        "_chem_comp_atom.model_Cartn_y\n"
        "_chem_comp_atom.model_Cartn_z\n"
        "C1 C 0 N 0.0 0.0 0.0\n"
        "C2 C 0 N 1.5 0.0 0.0\n"
        "loop_\n"
        "_chem_comp_bond.atom_id_1\n"
        "_chem_comp_bond.atom_id_2\n"
        "_chem_comp_bond.value_order\n"
        "_chem_comp_bond.pdbx_aromatic_flag\n"
        "_chem_comp_bond.pdbx_stereo_config\n"
        "C1 C2 SING N N\n";
    const std::string hugeCcd =
        "data_HUG\n"
        "_chem_comp.id HUG\n"
        "loop_\n"
        "_chem_comp_atom.atom_id\n"
        "_chem_comp_atom.type_symbol\n"
        "_chem_comp_atom.charge\n"
        "_chem_comp_atom.pdbx_stereo_config\n"
        "_chem_comp_atom.model_Cartn_x\n"
        "_chem_comp_atom.model_Cartn_y\n"
        "_chem_comp_atom.model_Cartn_z\n"
        "C1 C 0 N 0.0 0.0 0.0\n"
        "C2 C 0 N 1e40 0.0 0.0\n"
        "loop_\n"
        "_chem_comp_bond.atom_id_1\n"
        "_chem_comp_bond.atom_id_2\n"
        "_chem_comp_bond.value_order\n"
        "_chem_comp_bond.pdbx_aromatic_flag\n"
        "_chem_comp_bond.pdbx_stereo_config\n"
        "C1 C2 SING N N\n";
    const std::string jobJson =
        R"({"name":"huge_ccd","dialect":"alphafold3","version":4,"modelSeeds":[1],)"
        R"("sequences":[{"ligand":{"id":"A","ccdCodes":["HUG"]}}],)"
        R"("userCCD":")" + escapeJson(validCcd) + R"("})";
    const auto job = jobFromAf3Json(lf::parseJson(jobJson));
    CcdReader emptyCcd;
    const auto F = featurise(job, emptyCcd, "structure", nullptr, {});
    const auto okLig = ligandTables(F, nullptr, &job.userCcd);
    check(okLig.upper.size() == 1 && okLig.lower.size() == 1, "valid ligandTables succeeds");

    const std::map<std::string, std::string> hugeUserCcd = {{"HUG", hugeCcd}};
    expectThrow("ligandTables rejects userCCD coords producing >FLT_MAX bounds", [&] {
      (void)ligandTables(F, nullptr, &hugeUserCcd);
    });
  }

  if (gFails != 0) return 1;
  std::printf("PASS bioemu2_steering_float_overflow_test\n");
  return 0;
}
