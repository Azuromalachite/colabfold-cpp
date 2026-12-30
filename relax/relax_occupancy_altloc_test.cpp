// Regression test for occupancy validation and overflow-safe altloc selection in relax/relax.h.
// g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined relax/relax_occupancy_altloc_test.cpp -o /tmp/opencode/relax_occupancy_altloc_test && /tmp/opencode/relax_occupancy_altloc_test
#include "relax.h"
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace omm_relax;

static void require(bool cond, const char* what) {
  if (!cond) throw std::runtime_error(std::string("check failed: ") + what);
}

template <class Fn>
static void expectThrows(Fn&& fn, const std::string& needle, const char* label) {
  try {
    fn();
  } catch (const std::exception& e) {
    const std::string msg = e.what();
    if (msg.find(needle) == std::string::npos)
      throw std::runtime_error(std::string(label) + ": expected '" + needle + "' in '" + msg + "'");
    return;
  }
  throw std::runtime_error(std::string(label) + ": expected exception containing '" + needle + "'");
}

static std::string cifWithOcc(const std::string& occA1, const std::string& occA2,
                              const std::string& occB1, const std::string& occB2) {
  return "data_occ\nloop_\n"
         "_atom_site.group_PDB\n_atom_site.label_atom_id\n_atom_site.label_alt_id\n"
         "_atom_site.label_comp_id\n_atom_site.label_asym_id\n_atom_site.label_seq_id\n"
         "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n_atom_site.occupancy\n"
         "ATOM N  . ALA A 1 0.0 0.0 0.0 1.0\n"
         "ATOM CA A ALA A 1 1.0 0.0 0.0 " + occA1 + "\n"
         "ATOM CB A ALA A 1 2.0 0.0 0.0 " + occA2 + "\n"
         "ATOM CA B VAL A 1 3.0 0.0 0.0 " + occB1 + "\n"
         "ATOM CB B VAL A 1 4.0 0.0 0.0 " + occB2 + "\n";
}

int main() {
  // 1. Missing occupancy in PDB (blank) and mmCIF ('.' / '?') defaults to 1.0.
  {
    const Structure pdbBlank = readPdb(
        "ATOM      1  CA AALA A   1       1.000   2.000   3.000        50.00           C\n"
        "ATOM      2  CA BVAL A   1       4.000   5.000   6.000  0.50  50.00           C\n");
    require(pdbBlank.chains.size() == 1 && pdbBlank.chains[0].size() == 1, "pdb blank occ structure");
    require(pdbBlank.chains[0][0].name == "ALA" && pdbBlank.chains[0][0].atoms.size() == 1,
            "pdb blank occupancy should default to 1.0 and beat 0.50");

    const Structure cifMissing = readCif(cifWithOcc(".", "?", "0.5", "0.5"));
    require(cifMissing.chains.size() == 1 && cifMissing.chains[0].size() == 1, "cif missing occ structure");
    require(cifMissing.chains[0][0].name == "ALA" && cifMissing.chains[0][0].atoms.size() == 3,
            "mmCIF '.'/'?' occupancy should default to 1.0 and beat 0.5");
  }

  // 2. Non-finite and malformed occupancy rejected in PDB and mmCIF.
  expectThrows([] { (void)readPdb("ATOM      1  CA AALA A   1       1.000   2.000   3.000   nan 50.00           C\n"); },
               "non-finite PDB occupancy", "pdb nan");
  expectThrows([] { (void)readPdb("ATOM      1  CA AALA A   1       1.000   2.000   3.000   inf 50.00           C\n"); },
               "non-finite PDB occupancy", "pdb inf");
  expectThrows([] { (void)readPdb("ATOM      1  CA AALA A   1       1.000   2.000   3.000  -inf 50.00           C\n"); },
               "non-finite PDB occupancy", "pdb -inf");
  expectThrows([] { (void)readPdb("ATOM      1  CA AALA A   1       1.000   2.000   3.000  junk 50.00           C\n"); },
               "non-finite PDB occupancy", "pdb junk");
  expectThrows([] { (void)readCif(cifWithOcc("nan", "0.5", "0.5", "0.5")); },
               "non-finite mmCIF occupancy", "cif nan");
  expectThrows([] { (void)readCif(cifWithOcc("inf", "0.5", "0.5", "0.5")); },
               "non-finite mmCIF occupancy", "cif inf");
  expectThrows([] { (void)readCif(cifWithOcc("-inf", "0.5", "0.5", "0.5")); },
               "non-finite mmCIF occupancy", "cif -inf");
  expectThrows([] { (void)readCif(cifWithOcc("nope", "0.5", "0.5", "0.5")); },
               "non-finite mmCIF occupancy", "cif junk");

  // 3. Extreme finite occupancies must not overflow sum in keepOneAltLoc to -inf (deleting all altloc atoms)
  //    or +inf (picking the wrong conformer).
  {
    const Structure negOverflow = readCif(
        "data_neg\nloop_\n"
        "_atom_site.group_PDB\n_atom_site.label_atom_id\n_atom_site.label_alt_id\n"
        "_atom_site.label_comp_id\n_atom_site.label_asym_id\n_atom_site.label_seq_id\n"
        "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n_atom_site.occupancy\n"
        "ATOM N  . ALA A 1 0.0 0.0 0.0 1.0\n"
        "ATOM CA A ALA A 1 1.0 0.0 0.0 -1e308\n"
        "ATOM CB A ALA A 1 2.0 0.0 0.0 -1e308\n");
    require(negOverflow.chains[0][0].atoms.size() == 3,
            "negative sum overflow in keepOneAltLoc must not delete all altloc atoms");

    const Structure posOverflow = readCif(cifWithOcc("1e308", "1e308", "1.5e308", "1.5e308"));
    require(posOverflow.chains[0][0].name == "VAL" && posOverflow.chains[0][0].atoms.size() == 3,
            "positive sum overflow in keepOneAltLoc must still choose conformer B (1.5e308 > 1e308)");
  }

  // 4. Direct keepOneAltLoc callers passing non-finite occupancy fail loudly instead of dropping all altloc atoms.
  {
    auto makeDirect = [] {
      Structure s;
      Residue r;
      r.name = "ALA"; r.chain = "A"; r.id = "   1 ";
      r.atoms.push_back({"CA", "C", {0.1, 0.2, 0.3}, 50.0});
      r.atoms.push_back({"CA", "C", {0.4, 0.5, 0.6}, 50.0});
      s.chains.push_back({r});
      return s;
    };
    const double nanV = std::numeric_limits<double>::quiet_NaN();
    const double infV = std::numeric_limits<double>::infinity();
    expectThrows([&] {
      Structure s = makeDirect();
      keepOneAltLoc(s, {{"A", "ALA", nanV}, {"B", "VAL", 0.5}});
    }, "non-finite", "keepOneAltLoc NaN");
    expectThrows([&] {
      Structure s = makeDirect();
      keepOneAltLoc(s, {{"A", "ALA", -infV}, {"B", "VAL", -infV}});
    }, "non-finite", "keepOneAltLoc -Inf");
  }

  std::printf("relax_occupancy_altloc_test: ok\n");
  return 0;
}
