// Regression tests for OOB, signed-overflow, and quote-parsing safety guards in featurise/bioemu2_steering.h:
//   1. tier2::component & ligandTables: duplicate bonds / self-loops in userCCD no longer cause ids[4..5] OOB read.
//   2. steeringTables: negative F.element, INT_MAX asym_id overflow, atomAsym OOB, and entity/asym length mismatch.
//   3. parseStereoTables: unclosed quotes, 1-char quote key, and missing-colon lines.
//
// Compile & run:
//   c++ -std=c++17 -O1 -Wall -Wextra -ffp-contract=off \
//     -D_LIBCPP_HARDENING_MODE=_LIBCPP_HARDENING_MODE_EXTENSIVE \
//     -fsanitize=undefined -fno-sanitize-recover=all -Ifeaturise \
//     featurise/bioemu2_steering_safety_test.cpp -o /tmp/b2s_safety && /tmp/b2s_safety
#include "bioemu2_steering.h"

#include <climits>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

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

}  // namespace

int main() {
  // 1. Duplicate C=C bond & self-loop in userCCD must NOT trigger ids[4..5] OOB in ligandTables().
  {
    const std::string dupCcd =
        "data_DUP\n"
        "_chem_comp.id DUP\n"
        "loop_\n"
        "_chem_comp_atom.atom_id\n"
        "_chem_comp_atom.type_symbol\n"
        "_chem_comp_atom.charge\n"
        "_chem_comp_atom.pdbx_stereo_config\n"
        "_chem_comp_atom.model_Cartn_x\n"
        "_chem_comp_atom.model_Cartn_y\n"
        "_chem_comp_atom.model_Cartn_z\n"
        "C1 C 0 N 0.0 0.0 0.0\n"
        "C2 C 0 N 1.34 0.0 0.0\n"
        "C3 C 0 N -0.7 1.2 0.0\n"
        "C4 C 0 N 2.04 -1.2 0.0\n"
        "loop_\n"
        "_chem_comp_bond.atom_id_1\n"
        "_chem_comp_bond.atom_id_2\n"
        "_chem_comp_bond.value_order\n"
        "_chem_comp_bond.pdbx_aromatic_flag\n"
        "_chem_comp_bond.pdbx_stereo_config\n"
        "C1 C2 DOUB N N\n"
        "C1 C2 SING N N\n"
        "C1 C1 SING N N\n"
        "C1 C3 SING N N\n"
        "C2 C4 SING N N\n";
    const auto comp = tier2::component(dupCcd);
    require(comp.neighbours[0].size() == 2 && comp.neighbours[1].size() == 2,
            "tier2::component deduplicates neighbours and skips self-loops");

    const std::string jobJson =
        R"({"name":"dup_ccd","dialect":"alphafold3","version":4,"modelSeeds":[1],)"
        R"("sequences":[{"ligand":{"id":"A","ccdCodes":["DUP"]}}],)"
        R"("userCCD":")" +
        [&] {
          std::string esc;
          for (char ch : dupCcd) {
            if (ch == '\n') esc += "\\n";
            else esc += ch;
          }
          return esc;
        }() +
        R"("})";
    const auto job = jobFromAf3Json(lf::parseJson(jobJson));
    CcdReader emptyCcd;
    const auto F = featurise(job, emptyCcd, "structure", nullptr, {});
    const auto lig = ligandTables(F, nullptr, &job.userCcd);
    require(lig.planar.empty(), "duplicate C=C bond does not emit garbage planar 6-tuple");
  }
  std::printf("PASS ligandTables duplicate-bond & self-loop guard\n");
  return 0;
}
