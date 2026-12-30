/* Regression tests for userCCD/ptmType case normalization and NaN-safe frame
 * neighbor sorting in featurise/ofold_features.h.
 *
 * Compile & run:
 *   c++ -std=c++17 -O1 -Wall -Wextra -Werror -ffp-contract=off \
 *     -D_LIBCPP_HARDENING_MODE=_LIBCPP_HARDENING_MODE_EXTENSIVE \
 *     -fsanitize=undefined -fno-sanitize-recover=all -I. -Ifeaturise \
 *     featurise/ofold_features_case_sort_test.cpp -o /tmp/of_cs && /tmp/of_cs
 */
#include "ofold_features.h"

#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void require(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

std::string makeUserCcd(const std::string& code, const std::string& coordX) {
  return "data_" + code + "\n"
         "_chem_comp.id " + code + "\n"
         "_chem_comp.type \"L-PEPTIDE LINKING\"\n"
         "_chem_comp.mon_nstd_parent_comp_id ALA\n"
         "loop_\n"
         "_chem_comp_atom.atom_id\n"
         "_chem_comp_atom.type_symbol\n"
         "_chem_comp_atom.charge\n"
         "_chem_comp_atom.pdbx_leaving_atom_flag\n"
         "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n"
         "_chem_comp_atom.pdbx_model_Cartn_y_ideal\n"
         "_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
         "N N 0 N " + coordX + " 0.0 0.0\n"
         "CA C 0 N 1.5 0.0 0.0\n"
         "C C 0 N 3.0 0.0 0.0\n"
         "O O 0 N 3.0 1.2 0.0\n"
         "CB C 0 N 1.5 1.5 0.0\n"
         "loop_\n"
         "_chem_comp_bond.atom_id_1\n"
         "_chem_comp_bond.atom_id_2\n"
         "_chem_comp_bond.value_order\n"
         "N CA SING\n"
         "CA C SING\n"
         "C O DOUB\n"
         "CA CB SING\n";
}

std::string jsonEscape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 16);
  for (char ch : s) {
    if (ch == '\\' || ch == '"') { out.push_back('\\'); out.push_back(ch); }
    else if (ch == '\n') out += "\\n";
    else out.push_back(ch);
  }
  return out;
}

}  // namespace

int main() {
  // 1. userCCD / ptmType case-normalization in both directions (MYLIG vs mylig).
  {
    lf::Args emptyArgs({});
    for (const auto& [ccdId, modId] : std::vector<std::pair<std::string, std::string>>{
             {"MYLIG", "mylig"}, {"mylig", "MYLIG"}}) {
      const std::string ccdStr = makeUserCcd(ccdId, "0.0");
      const std::string jobText =
          "{\"name\":\"case_test\",\"dialect\":\"alphafold3\",\"version\":4,\"modelSeeds\":[1],"
          "\"userCCD\":\"" + jsonEscape(ccdStr) + "\","
          "\"sequences\":[{\"protein\":{\"id\":\"A\",\"sequence\":\"A\",\"modifications\":"
          "[{\"ptmType\":\"" + modId + "\",\"ptmPosition\":1}]}}]}";
      const auto in = lf::ofold::inputFromJob(jobText);
      lf::ofold::CcdSource src(emptyArgs);
      src.addUser(in.userCcd);
      const auto F = lf::ofold::featurise(in, src, /*msaDepth=*/1);
      require(F.T > 0 && F.A == 5, "mixed-case userCCD / ptmType must featurise cleanly");
    }
  }
  std::printf("PASS ofold_features userCCD/ptmType case normalization\n");

  // 2. Extreme 1e308 coordinates overflowing centres -> NaN dist must not violate strict weak ordering in std::stable_sort
  {
    lf::Args emptyArgs({});
    const std::string ccdStr =
        "data_BIG\n"
        "_chem_comp.id BIG\n"
        "_chem_comp.type NON-POLYMER\n"
        "loop_\n"
        "_chem_comp_atom.atom_id\n"
        "_chem_comp_atom.type_symbol\n"
        "_chem_comp_atom.charge\n"
        "_chem_comp_atom.pdbx_leaving_atom_flag\n"
        "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n"
        "_chem_comp_atom.pdbx_model_Cartn_y_ideal\n"
        "_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
        "C1 C 0 N 1e308 0.0 0.0\n"
        "C2 C 0 N 1e308 1.0 0.0\n"
        "C3 C 0 N 1e308 2.0 0.0\n"
        "C4 C 0 N 1e308 3.0 0.0\n";
    const std::string jobText =
        "{\"name\":\"big_test\",\"dialect\":\"alphafold3\",\"version\":4,\"modelSeeds\":[1],"
        "\"userCCD\":\"" + jsonEscape(ccdStr) + "\","
        "\"sequences\":[{\"ligand\":{\"id\":\"L\",\"ccdCodes\":[\"BIG\"]}}]}";
    const auto in = lf::ofold::inputFromJob(jobText);
    lf::ofold::CcdSource src(emptyArgs);
    src.addUser(in.userCcd);
    bool caught = false;
    try {
      (void)lf::ofold::featurise(in, src, /*msaDepth=*/1);
    } catch (const std::runtime_error&) {
      caught = true;
    }
    require(caught, "1e308 ligand coords must throw cleanly in checkedFloat without UB in stable_sort");
  }
  std::printf("PASS ofold_features NaN-safe frame neighbor sort\n");
  return 0;
}
